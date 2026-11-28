/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 * A3: flush/restore/check/stream/schedule encode (Batch cluster).
 *
 * Formerly mgl_batch_flush_restore_encode.m.  The loops and ops callbacks are
 * C now; the renderer operations they drive go through mgl_renderer_ports.h,
 * and the one ObjC-only frame (the @try/@finally that must tear the replay
 * workspace down even when a draw raises) stays in the shim as
 * mglRendererFlushDrawBufferLocked.
 */
#include "mgl_ports_batch_flush.h"
#include "mgl_renderer_state_areas.h"   /* C port surface (T4) */
#include "mgl_render_pass_public.h" /* mglRenderPassProcessGLStateLocked */
#include "mgl_draw_issue.h"       /* mglDrawHost{BindContext,RasterizationIsEmpty,...} */
#include "mgl_render_pass_sync_ops.h"
#include "mgl_batch_restore.h"
#include "mgl_batch_rt_mark.h"
#include "mgl_frame_activity.h"
#include "mgl_env_flag.h"
#include "mgl_env_flags.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_query.h"
#include "mgl_batch_path.h"
#include "mgl_batch_replay.h"
#include "mgl_state_replay.h"
#include "mgl_batch_issue.h"
#include "mgl_batch_flush_classify.h"
#include "mgl_batch_planner.h"
#include "mgl_batch_executor.h"
#include "mgl_batch_mtl_encode.h"
#include "mgl_batch_binding_plan.h" /* mglBatchPsoKeyCacheStore */
#include "mgl_pso_build_ops.h"      /* mglRenderPassLastPipelineKeyWords */
#include "mgl_batch_simple.h"       /* mglBatchSimpleFullyCulled */
#include "mgl_render_pass_ops_shared.h" /* mglRenderPassGetPersistentState */
#include "mgl_draw_command_shared.h"
#include "mgl_types_state.h"
#include <assert.h>
#include <string.h>
#include "mgl_buffer_backend.h"

typedef struct {
    void *r; GLMContext ctx;
    MGLStateReplaySession *session; /* owns workspace/error slot */
    uint64_t hit; GLenum err; uint32_t *skipped; MGLStateKey key;
    MGLBatchFlushLoopState *st; MGLEncodeContext enc;
    /* Batches already issued by the workspace-free pass before a
     * mid-flush degrade to the replay workspace: fCmds reports 0 for
     * them so the generic loop skips re-issuing. */
    const uint8_t *wsfree_done;
} FCtx;
static MGLDrawBatch *FB(FCtx *c, uint32_t b) { return &c->ctx->draw_command_buffer.batches[b]; }
static uint32_t fCount(void *v) { return ((FCtx *)v)->ctx->draw_command_buffer.batch_count; }
static uint32_t fCmds(void *v, uint32_t b)
{
    FCtx *c = (FCtx *)v;
    if (c->wsfree_done && b < MGL_MAX_BATCHES &&
        (c->wsfree_done[b >> 3] & (uint8_t)(1u << (b & 7u)))) {
        return 0;
    }
    return FB(c, b)->command_count;
}
static void fSkipIn(void *v, uint32_t b, MGLBatchSameKeySkipIn *in, int *wa)
{
    FCtx *c = v; MGLDrawBatch *batch = FB(c, b);
    int want = batch->has_dynamic_vertex_bindings ? 1 : 0; if (wa) *wa = want;
    in->has_encoder = mglRenderEncoderOwnerHasCurrent(
        mglRendererCommandStateFor(c->r)->currentRenderEncoderOwner) ? 1u : 0u;
    MGLRendererStateView areas; mglRendererFillStateView(c->r, &areas);
    in->bind_valid =
        (areas.binding_state_owner && mglBatchBindingStateIsValid(*areas.binding_state_owner)) ? 1u : 0u;
    in->keys_equal = mglStateKeysEqual(&batch->key, &c->key) ? 1u : 0u;
    MGLRendererStateView bsareas; mglRendererFillStateView(c->r, &bsareas);
    const MGLBatchingState *bs = bsareas.batching;
    in->absolute_offsets_match =
        (want == (bs && bs->absoluteVertexBindingOffsets ? 1 : 0)) ? 1u : 0u;
    in->pass_matches = mglRenderPassMatchesCurrentFramebuffer(c->r) ? 1u : 0u;
}
static void fNote(void *v, int d) { (void)v; mgl_batch_mtl_restore_note_skip_fail_perf(d); }
static int fOracleEq(void *v, uint32_t b) { return mglStateKeysEqual(&FB(v, b)->key, &((FCtx *)v)->key); }
static void fOracle(void *v) { (void)v; MGL_PERF_INC(g_mglSameKeyOracleWouldSkipSinceSwap); }
static void fApplySkip(void *v, uint32_t b)
{ (void)b; FCtx *c = v;
  mglStateReplayEnsureActive(c->session);
  mglStateReplayClearDirty(c->session);
  /* State key omits VBO content_version; keep buffer/VAO dirty so
   * processGLState still uploads Metal when SubData landed without a key
   * change (and without a hazard flush). */
  mglStateReplayMarkDirty(c->session, DIRTY_BUFFER | DIRTY_VAO);
  MGL_PERF_INC(g_mglSameKeyRestoreSkipsSinceSwap); }
static void fSetAbs(void *v, int w)
{ MGLRendererStateView areas; mglRendererFillStateView(((FCtx *)v)->r, &areas);
  MGLBatchingState *bs = areas.batching;
  if (bs) bs->absoluteVertexBindingOffsets = w ? 1u : 0u; }
static void fRestore(void *v, uint32_t b, uint32_t forced)
{ FCtx *c = v; mglBatchRestoreStateForBatch(c->r, FB(c, b), c->ctx, c->session,
      (c->st->last_key_valid ? &c->key : NULL), forced); }
static void mglBatchFlushSetIcbPipelineHint(void *r, int want)
{
    MGLCommandState *cs = mglRendererMutableCommandStateFor(r);
    if (cs) cs->pipeline_wants_icb = want;
}

static int fCheck(void *v, uint32_t b)
{ FCtx *c = v; c->err = (GLenum)mglRenderErrorNone();
  /* The scheduled path is a pure function of recorded batch fields, so it
   * can be computed before processGLState (inside check_execute) builds
   * the pipeline: ICB-bound batches need the icb-enabled pipeline variant,
   * everything else must keep the plain one (Metal rejects the flag on
   * ICB-incompatible shaders).  fTryWsFree clears it for ws-free batches
   * and the flush tail resets it so post-flush syncs never see a stale 1. */
  mglBatchFlushSetIcbPipelineHint(
      c->r, mglBatchScheduleDrawBatch(c->r, FB(c, b), c->ctx) ==
                MGL_BATCH_PATH_ICB ? 1 : 0);
  const int rc = mglBatchCheckShouldExecute(c->r, FB(c, b), c->ctx, c->hit, b,
      &c->err, c->skipped);
  mglStateReplayNoteError(c->session, c->err);
  return rc; }
static void fMark(void *v, uint32_t b)
{ ((FCtx *)v)->key = FB(v, b)->key; MGL_PERF_INC(g_mglBatchesReplayedSinceSwap); }
static int fSched(void *v, uint32_t b)
{ return (int)mglBatchScheduleDrawBatch(((FCtx *)v)->r, FB(v, b), ((FCtx *)v)->ctx); }
static void fTrace(void *v, uint32_t b, const char *ph)
{ FCtx *c = v; mglBatchTraceReplayBatch(c->r, FB(c, b), c->ctx, c->hit, b, ph); }
static void fPerfS(void *v, uint32_t n)
{ (void)v; MGL_PERF_INC(g_mglBatchesStreamMergedSinceSwap); MGL_PERF_ADD(g_mglDrawStreamMergedSinceSwap, n); }
static void fPerfD(void *v, uint32_t n)
{ (void)v; MGL_PERF_INC(g_mglBatchesDirectSinceSwap); MGL_PERF_ADD(g_mglDrawDirectSinceSwap, n); }
static void fEnc(FCtx *c)
{
    c->enc.render_encoder_owner =
        mglRendererCommandStateFor(c->r)->currentRenderEncoderOwner;
    c->enc.state = mglStateReplayWorkspace(c->session); /* T0-1: explicit workspace */
}
static void fIssS(void *v, uint32_t b)
{ FCtx *c = v; fEnc(c); mglBatchFlushSetIcbPipelineHint(c->r, 0);
  mglBatchIssueStreamMergedBatch(c->r, FB(c, b), c->ctx, &c->enc); }
static void fIssM(void *v, uint32_t b)
{ FCtx *c = v; fEnc(c); mglBatchFlushSetIcbPipelineHint(c->r, 0);
  mglBatchIssueMDIBatch(c->r, FB(c, b), c->ctx, &c->enc); }
static void fIssI(void *v, uint32_t b)
{ FCtx *c = v; fEnc(c); mglBatchFlushSetIcbPipelineHint(c->r, 1);
  mglBatchIssueIndirectCommandBufferBatch(c->r, FB(c, b), c->ctx, &c->enc); }
static void fIssD(void *v, uint32_t b)
{ FCtx *c = v; fEnc(c); mglBatchFlushSetIcbPipelineHint(c->r, 0);
  /* P1: prefer the recorded op stream; any resolution failure falls
   * back to the legacy per-command issue inside the same workspace. */
  int opsDone = !mglEnvFlagIsEnabled(MGL_ENV_DISABLE_OPS_REPLAY) &&
                mglBatchIssueDirectBatchOps(c->r, FB(c, b), c->ctx,
                                            &c->enc);
  if (!opsDone) {
      mglBatchIssueDirectBatch(c->r, FB(c, b), c->ctx, &c->enc);
  }
}
static void fRec(void *v, uint32_t b)
{ mglBatchRecordCommandStats(((FCtx *)v)->r, FB(v, b), ((FCtx *)v)->ctx); }

typedef struct {
    void *r; MGLDrawBatch *batch; GLMContext ctx;
    uint64_t hit; uint32_t bi; GLenum *err; uint32_t *skipped; GLenum mode;
} CCtx;
static void cBegin(void *v)
{ CCtx *c = v; MGLRendererStateView areas; mglRendererFillStateView(c->r, &areas);
  mglRendererSetTraceReplayIdentity(c->r, c->hit, c->bi);
  mglBatchTraceReplayBatch(c->r, c->batch, c->ctx, c->hit, c->bi, "RESTORE"); }
static int cFbo(void *v)
{ CCtx *c = v; return mglRenderPassPrepareIfFBOChanged(c->r, c->batch, c->ctx,
      c->err); }
static int cProc(void *v)
{ CCtx *c = v; /* The pipeline topology class comes from the draw mode. */
  mglDrawHostSetLastPrimitiveMode(c->r, c->mode);
  const int rc = mglRenderPassProcessGLStateLocked(c->r, 1);
  /* Capture the PSO cache key the sync just computed for this batch's
   * state — free (the words were already produced) and feeds the
   * workspace-free op path's key->words cache for later flushes. */
  if (rc) {
      uint64_t words[MGL_RENDER_PIPELINE_CACHE_KEY_WORDS];
      if (mglRenderPassLastPipelineKeyWords(words)) {
          MGLBatchPsoActivation activation;
          const int have_act =
              mglBatchPsoCaptureActivation(c->r, &activation);
          mglBatchPsoKeyCacheStore(c->ctx, &c->batch->key,
                                   c->batch->has_dynamic_vertex_bindings ? 1 : 0,
                                   c->batch->path_sampler_reduction,
                                   words, have_act ? &activation : NULL);
      }
  }
  return rc; }
static void cErr(void *v)
{ CCtx *c = v; /* Errors always land on live state (T0-2). */
  if (!mglRenderErrorIsNone((uint32_t)c->ctx->state.error))
      *c->err = c->ctx->state.error; }
static int cShouldS(void *v)
{ CCtx *c = v; return mgl_batch_issue_should_apply_stable_sampler(
      c->batch->sampler_snapshots_mixed ? 1 : 0, c->batch->sampler_snapshot_id,
      MGL_INVALID_SAMPLER_SNAPSHOT_ID); }
static int cApplyS(void *v)
{ CCtx *c = v; MGLEncodeContext e = {.render_encoder_owner =
      mglRendererCommandStateFor(c->r)->currentRenderEncoderOwner};
  return mglBatchApplySamplerSnapshot(c->r, &c->batch->commands[0], c->ctx, &e) ? 1 : 0; }
static void cReady(void *v)
{ CCtx *c = v; mglBatchTraceReplayBatch(c->r, c->batch, c->ctx, c->hit, c->bi, "READY"); }
static int cEmpty(void *v) { return mglDrawHostRasterizationIsEmpty(((CCtx *)v)->r) ? 1 : 0; }
static int cCull(void *v)
{ CCtx *c = v; c->mode = c->batch->commands[0].mode;
  return mglDrawHostModeFullyCulled(c->r, c->mode) ? 1 : 0; }
static void cPoly(void *v)
{ CCtx *c = v; mglDrawHostApplyPolygonOffset(c->r, c->mode); }
static int cSkip(void *v, const char *ph, const char *rs)
{ CCtx *c = v; return mglBatchTraceSkipCommands(c->r, c->batch, c->ctx, c->hit, c->bi,
      ph, rs, c->skipped); }

typedef struct {
    void *r; MGLDrawBatch *batch; GLMContext ctx;
    const MGLEncodeContext *enc;
} SCtx;
static void sTr0(void *v, const char *ph, const char *rs)
{ SCtx *c = v; mglBatchTraceStreamCmd0(c->r, c->batch, c->ctx, ph, rs); }
static int sMdi(void *v)
{ SCtx *c = v; return mglBatchIssueStreamMergedMDIBatch(c->r, c->batch, c->ctx, c->enc) ? 1 : 0; }
static void sDir(void *v)
{ SCtx *c = v; mglBatchIssueDirectBatch(c->r, c->batch, c->ctx, c->enc); }
static int sIdx(void *v, void **mtl)
{
    SCtx *c = v; Buffer *ib = (Buffer *)c->batch->stream_index_buffer;
    int pok = ib ? mglRendererProcessBuffer(c->r, ib) : 0;
    void *m = ib ? mglBufferMtl(ib) : NULL;
    int ready = mgl_batch_issue_stream_index_ready(ib ? 1 : 0, pok, m ? 1 : 0);
    if (ready != MGL_BATCH_STREAM_INDEX_OK) {
        mglBatchTraceStreamCmd0(c->r, c->batch, c->ctx, "FALLBACK",
                               mgl_batch_issue_stream_index_reason(ready));
        if (mtl) *mtl = NULL; return 0;
    }
    if (mtl) *mtl = m; return 1;
}
static void sDraw(void *v, void *mtl)
{
    SCtx *c = v; MGLDrawCommand *cmd = &c->batch->commands[0];
    /* Not (void): a NULL encoder makes mglRenderEncodeDraw return -1 and the
     * draw is then dropped with no trace anywhere. */
    if (mgl_batch_mtl_draw_indexed(c->enc->render_encoder_owner,
            (uint32_t)c->batch->key.primitive_type, (uint64_t)c->batch->stream_index_count,
            MGL_DRAW_INDEX_UINT32, mtl, 0, 1, 0, (uint64_t)cmd->baseInstance) < 0) {
        static unsigned long long s_streamDrawDrop = 0;
        unsigned long long hit = ++s_streamDrawDrop;
        if (hit <= 8ull || (hit % 512ull) == 0ull) {
            fprintf(stderr,
                    "MGL WARNING: stream-merged draw rejected (no encoder?) hit=%llu\n",
                    hit);
        }
    }
    mglBatchTraceStreamCmd0(c->r, c->batch, c->ctx, "SUBMIT",
                            mgl_batch_issue_stream_index_reason(MGL_BATCH_STREAM_INDEX_OK));
}

typedef struct {
    void *r; MGLDrawBatch *batch; GLMContext ctx;
    uint64_t hit; uint32_t bi; const char *reason;
} SkipCtx;
static void skipTraceCmd(void *v, uint32_t i)
{ SkipCtx *c = v; mglBatchTraceReplayCommand(c->r, c->batch,
      &c->batch->commands[i], c->ctx, c->hit, c->bi, i, "SKIP", c->reason); }


/* ==== P1 workspace-free flush ==========================================
 * When every pending batch is planner-simple AND the consume-side
 * preflight below passes, the flush skips the replay workspace entirely:
 * no GLMState copy, no active_state switch, no per-batch restore.  The
 * op streams carry everything the draws need; the live encoder/pass
 * must already match every batch (all batches share one pass — FBO
 * rotation is a legacy-path concern until a workspace-free encoder
 * creation variant exists). */

static int mglBatchFlushWsFreeBatchEligibleEx(void *renderer,
                                              GLMContext glm_ctx,
                                              MGLDrawBatch *batch,
                                              const char **why,
                                              int check_pass_match,
                                              int allow_pso_build)
{
#define WSFREE_NO(c) do { if (why) *why = (c); return 0; } while (0)
    {
        const MGLBatchWsFreeInputs shape = {
            .ops_eligible = batch->ops_eligible ? 1u : 0u,
            .has_ops = batch->ops.ops ? 1u : 0u,
            .ops_count = batch->ops.count,
        };
        if (!mglBatchWsFreeShapeOk(&shape)) {
            WSFREE_NO("ops");
        }
    }
    /* An ICB-selected batch must keep its indirect-command-buffer issue:
     * ws-free op replay would silently bypass the opt-in encode strategy
     * (N immediate draws instead of one submission).  Path selection is
     * pure, so recompute the same path the scheduler will pick. */
    if (mglBatchScheduleDrawBatch(renderer, batch, glm_ctx) ==
        MGL_BATCH_PATH_ICB) {
        WSFREE_NO("icb_path");
    }
    if (check_pass_match && !mglBatchOpsPassMatches(renderer, glm_ctx, batch)) {
        WSFREE_NO("pass_match");
    }
    /* rt_mark needs the FBO object for named targets; an unresolvable
     * name would silently drop hazard marks, so reject it here. */
    if (batch->key.fbo_name != 0 &&
        !mglBatchKeyFramebuffer(glm_ctx, &batch->key)) {
        WSFREE_NO("fbo_resolve");
    }
    void *pipeline = NULL;
    if ((!mglBatchPsoLookupPipeline(renderer, glm_ctx, batch, &pipeline) ||
         !pipeline) &&
        !(allow_pso_build && batch->state_snapshot)) {
        /* PSO miss is only survivable where a legacy fallback exists:
         * the issue stage then builds the pipeline under the merged
         * batch-state view, or returns 0 so the batch takes the normal
         * restore+check path (hybrid loop) / the done_map degrade
         * (all-ws-free flush).  Batches without a state snapshot cannot
         * build — the merged view needs the recorded hot fields. */
        WSFREE_NO("pso");
    }
    MGLBatchBindResolveCtx rc;
    if (!mglBatchOpsPreflightBinds(renderer, glm_ctx, batch, &rc)) {
        WSFREE_NO("binds");
    }
    /* A scissor-disabled batch needs a full-extent scissor reset at
     * consume time (the encoder keeps the previous batch's rect);
     * without a derivable pass size we cannot compute it. */
    if (!batch->key.scissor_enabled) {
        uint32_t w = 0, h = 0;
        if (!mglBatchOpsPassSize(renderer, glm_ctx, batch, &w, &h)) {
            WSFREE_NO("pass_size");
        }
    }
    return 1;
#undef WSFREE_NO
}

static int mglBatchFlushWsFreeEligible(void *renderer, GLMContext glm_ctx,
                                       MGLCommandBuffer *cb)
{
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    MGLCommandState *command = areas.command;
    /* Neither an encoder owner nor an open encoder is disqualifying:
     * the issue stage runs the same render-pass sync legacy cFbo runs,
     * and that sync creates the encoder (and its owner) for the batch's
     * FBO when none is open.  A sync failure degrades the batch to the
     * replay-workspace fallback via done_map. */
    MGLRenderPassState passState;
    if (!command ||
        !mglRenderPassGetPersistentState(command, &passState)) {
        return 0;
    }
    void *bindingOwner =
        areas.binding_state_owner ? *areas.binding_state_owner : NULL;
    if (!bindingOwner) {
        return 0;
    }
    for (uint32_t b = 0; b < cb->batch_count; b++) {
        MGLDrawBatch *batch = &cb->batches[b];
        if (batch->command_count == 0u) {
            continue;
        }
        /* Pass mismatches no longer disqualify the flush: the issue
         * stage rotates the render pass per batch under the merged
         * batch-state view (same sync legacy cFbo runs).  PSO misses are
         * likewise survivable: the issue stage builds the pipeline under
         * the merged view, and a failed build degrades just that batch
         * to the workspace fallback via done_map. */
        const char *why = NULL;
        if (!mglBatchFlushWsFreeBatchEligibleEx(renderer, glm_ctx, batch,
                                                &why, 0, 1)) {
            return 0;
        }
    }
    return 1;
}

/* Issue one batch through the workspace-free path: skip predicates,
 * PSO activation, scissor reset, depth-stencil values, op replay, frame
 * stats and rt_mark — everything the legacy check+issue stages would
 * have done, sourced from recorded batch inputs instead of the replay
 * workspace.  enc->state must already point at the caller's state view
 * (live state for the all-ws-free flush, replay workspace for the
 * per-batch hybrid); render_encoder_owner is refreshed per call because
 * an encoder ended mid-flush rotates the owner.  Returns 1 when the
 * batch was issued or legitimately skipped, 0 on hard failure (caller
 * decides between drop and legacy fallback). */
/* Merged batch-state view for ws-free consumers that must read
 * ctx->active_state (slot rebind, PSO build): the snapshot carries only
 * hot fields — its embedded object HashTables are uninitialized — so
 * start from the current state (cold tables are the live global
 * registries) and overlay the batch's hot fields.  Returns the saved
 * active_state to restore, or NULL when the batch has no snapshot.
 * Writes during use land in tmp_out and are discarded by the caller. */
static GLMState *mglBatchFlushWsFreeStateView(GLMContext ctx,
                                              MGLDrawBatch *batch,
                                              GLMState *tmp_out)
{
    if (!batch->state_snapshot) {
        return NULL;
    }
    GLMState *saved = ctx->active_state;
    memcpy(tmp_out, saved, sizeof(GLMState));
    mglCopyHotStateFields(tmp_out, (GLMState *)batch->state_snapshot);
    ctx->active_state = tmp_out;
    return saved;
}

/* PSO key/pipeline-cache miss under ws-free: run the regular pipeline
 * sync against the merged batch-state view — descriptor generation and
 * cache lookup see exactly the state legacy processGLState would —
 * then record the resulting key words + activation so sibling batches
 * with the same key take the fast path.  Returns 0 on any failure; the
 * caller falls back to the legacy path which redoes the same work
 * inside the workspace. */
static int mglBatchFlushWsFreeBuildPso(void *renderer, GLMContext glm_ctx,
                                       MGLDrawBatch *batch,
                                       void **pipeline_out)
{
    static int s_wsPsoBuild = -1;
    if (s_wsPsoBuild < 0) {
        s_wsPsoBuild =
            mglEnvFlagIsEnabled(MGL_ENV_DISABLE_WS_PSO_BUILD) ? 0 : 1;
    }
    if (pipeline_out) {
        *pipeline_out = NULL;
    }
    if (!s_wsPsoBuild || !batch->state_snapshot) {
        return 0;
    }
    GLMState tmp;
    GLMState *saved_state =
        mglBatchFlushWsFreeStateView(glm_ctx, batch, &tmp);
    if (!saved_state) {
        return 0;
    }
    const int ok = mglRenderPassSyncPipelineState(renderer, 0);
    void *pipeline = ok ? mglRenderPassResolvedPipelineState(renderer) : NULL;
    uint64_t words[MGL_RENDER_PIPELINE_CACHE_KEY_WORDS];
    MGLBatchPsoActivation activation;
    const int have_words = ok && mglRenderPassLastPipelineKeyWords(words);
    const int have_activation =
        ok && mglBatchPsoCaptureActivation(renderer, &activation);
    glm_ctx->active_state = saved_state;
    if (!pipeline) {
        return 0;
    }
    if (have_words) {
        mglBatchPsoKeyCacheStore(glm_ctx, &batch->key,
                                 batch->has_dynamic_vertex_bindings ? 1 : 0,
                                 batch->path_sampler_reduction,
                                 words,
                                 have_activation ? &activation : NULL);
    }
    if (pipeline_out) {
        *pipeline_out = pipeline;
    }
    return 1;
}

static int mglBatchFlushWsFreeIssueBatch(void *renderer, GLMContext glm_ctx,
                                         uint64_t hit, uint32_t batch_index,
                                         MGLDrawBatch *batch,
                                         uint32_t *skipped_io,
                                         MGLBatchFlushLoopState *loop_st,
                                         MGLEncodeContext *enc)
{
    const uint32_t cmd_count = batch->command_count;
    MGLRendererStateView bareas;
    mglRendererFillStateView(renderer, &bareas);
    void *bindingOwner =
        bareas.binding_state_owner ? *bareas.binding_state_owner : NULL;
    MGLRenderEncoderOwner *encOwner =
        mglRendererCommandStateFor(renderer)->currentRenderEncoderOwner;
    enc->render_encoder_owner = encOwner;
    /* encOwner may be NULL (no encoder open): the pass sync below
     * creates the encoder + owner for the batch's FBO. */
    if (!bindingOwner) {
        return 0;
    }
    if (mglBatchOpsRasterizationEmpty(renderer, glm_ctx, batch)) {
        mglBatchTraceSkipCommands(renderer, batch, glm_ctx, hit, batch_index,
                                  "SKIP_EMPTY_RASTER",
                                  "empty_rasterization", skipped_io);
        return 1;
    }
    if (mglBatchSimpleFullyCulled(batch->path_cull_face,
                                  batch->path_cull_face_mode,
                                  batch->commands[0].mode)) {
        mglBatchTraceSkipCommands(renderer, batch, glm_ctx, hit, batch_index,
                                  "SKIP_FULLY_CULLED",
                                  "front_and_back_culled", skipped_io);
        return 1;
    }
    /* P5: per-batch pass rotation without GLMState copy or state_snapshot.
     * Batches in one flush may target different FBOs / draw-buffer sets;
     * sync/rotate using only the batch's recorded pass-identity fields.
     * Encoder rotation refreshes encOwner; failure degrades this batch. */
    if (!encOwner || !mglRenderEncoderOwnerHasCurrent(encOwner) ||
        !mglBatchOpsPassMatches(renderer, glm_ctx, batch)) {
        MGLRenderPassBatchSyncView pview;
        memset(&pview, 0, sizeof(pview));
        pview.framebuffer = mglBatchKeyFramebuffer(glm_ctx, &batch->key);
        pview.draw_buffer = batch->path_draw_buffer;
        pview.draw_buffer_count = batch->path_draw_buffer_count;
        pview.draw_buffers = batch->path_draw_buffers;
        pview.depth_test = batch->path_depth_test;
        pview.stencil_test = batch->path_stencil_test;
        pview.blend = batch->path_blend;
        pview.framebuffer_srgb = batch->path_framebuffer_srgb;
        if (!mglRenderPassSyncRenderPassForBatchView(renderer, glm_ctx,
                                                     &pview)) {
            return 0;
        }
        encOwner =
            mglRendererCommandStateFor(renderer)->currentRenderEncoderOwner;
        enc->render_encoder_owner = encOwner;
        if (!encOwner) {
            return 0;
        }
    }
    /* Match legacy fSetAbs: dynamic-vertex-binding batches require a
     * pipeline whose vertex descriptor carries relative attribute
     * offsets only, so per-draw setVertexBuffer offsets do not double-
     * count the base binding offset. */
    if (bareas.batching) {
        ((MGLBatchingState *)bareas.batching)->absoluteVertexBindingOffsets =
            batch->has_dynamic_vertex_bindings ? 1u : 0u;
    }
    void *pipeline = NULL;
    if (!mglBatchPsoActivateForBatch(renderer, glm_ctx, batch, &pipeline) ||
        !pipeline) {
        /* PSO key/pipeline-cache miss: build under the merged
         * batch-state view; failure falls through to the legacy path. */
        (void)mglBatchFlushWsFreeBuildPso(renderer, glm_ctx, batch,
                                          &pipeline);
    }
    if (!pipeline ||
        mglRenderBindingSetPipelineIfNeededForOwner(
            bindingOwner, encOwner, pipeline) < 0) {
        return 0;
    }
    if (!batch->key.scissor_enabled) {
        uint32_t w = 0, h = 0;
        if (mglBatchOpsPassSize(renderer, glm_ctx, batch, &w, &h)) {
            mglRenderBindingSetScissorForOwner(
                bindingOwner, encOwner, 0, 0,
                (uint64_t)w, (uint64_t)h);
        }
    }
    /* Encoder depth-stencil state + blend color are not in the PSO
     * and not recorded as ops — apply the batch's captured GL values
     * so consecutive batches cannot pollute each other's
     * MTLDepthStencilState.  repair_state NULL: the batch owns its
     * copy; invalid enums fall back inside the descriptor build. */
    {
        Framebuffer *dsFbo =
            mglBatchKeyFramebuffer(glm_ctx, &batch->key);
        mglRenderPassApplyDepthStencilValues(
            renderer, &batch->ds_values, batch->path_draw_buffer,
            batch->key.fbo_name,
            dsFbo ? (dsFbo->stencil.layered ? 1 : 0) : 0,
            NULL);
    }
    /* Built-in shader slots (fragCoord params, LOD-bias packs,
     * sampler-wrap table, sparse residency, post-depth coverage) are
     * encoder bytes — not PSO state and not op-stream payload.  Build
     * the explicit MGLDrawBuiltinSlotsView directly from recorded batch
     * fields and the op stream's prefix SET_TEXTURE/SET_SAMPLER ops so
     * steady-state ws-free batches avoid copying GLMState entirely. */
    static int s_wsSlots = -1;
    if (s_wsSlots < 0) {
        s_wsSlots =
            mglEnvFlagIsEnabled(MGL_ENV_DISABLE_WS_SLOTS) ? 0 : 1;
    }
    if (s_wsSlots) {
        Program *vs_prog = mglBatchKeyProgramForStage(
            glm_ctx, &batch->key, _VERTEX_SHADER);
        Program *fs_prog = mglBatchKeyProgramForStage(
            glm_ctx, &batch->key, _FRAGMENT_SHADER);
        Texture *unit_textures[TEXTURE_UNITS];
        Sampler *unit_samplers[TEXTURE_UNITS];
        const int need_units =
            (vs_prog && mglProgramStageHasSamplers(vs_prog, _VERTEX_SHADER)) ||
            (fs_prog && mglProgramStageHasSamplers(fs_prog, _FRAGMENT_SHADER));
        if (need_units) {
            memset(unit_textures, 0, sizeof(unit_textures));
            memset(unit_samplers, 0, sizeof(unit_samplers));
            for (uint32_t oi = 0; oi < batch->ops.count; oi++) {
                const MGLBatchOp *op = &batch->ops.ops[oi];
                if (op->kind == MGL_BATCH_OP_DRAW ||
                    op->kind == MGL_BATCH_OP_DRAW_INDEXED ||
                    op->kind == MGL_BATCH_OP_DRAW_INDIRECT) {
                    break;
                }
                if (op->kind == MGL_BATCH_OP_SET_TEXTURE &&
                    op->slot < TEXTURE_UNITS) {
                    unit_textures[op->slot] = (Texture *)op->u.bind.object;
                } else if (op->kind == MGL_BATCH_OP_SET_SAMPLER &&
                           op->slot < TEXTURE_UNITS) {
                    unit_samplers[op->slot] = (Sampler *)op->u.bind.object;
                }
            }
        }
        Framebuffer *slotFbo = mglBatchKeyFramebuffer(glm_ctx, &batch->key);
        MGLDrawBuiltinSlotsView sview;
        memset(&sview, 0, sizeof(sview));
        sview.vertex_program = vs_prog;
        sview.fragment_program = fs_prog;
        sview.framebuffer = slotFbo;
        sview.ds_values = &batch->ds_values;
        sview.viewport = batch->key.viewport;
        sview.max_texture_lod_bias = glm_ctx->state.var.max_texture_lod_bias;
        sview.clip_origin = batch->path_clip_origin;
        sview.point_sprite_coord_origin = batch->path_point_sprite_coord_origin;
        sview.target_gl_order = slotFbo ? 1 : 0;
        sview.use_unit_tables = 1;
        sview.unit_textures = need_units ? unit_textures : NULL;
        sview.unit_samplers = need_units ? unit_samplers : NULL;
        (void)mglRenderPassBindDrawBuiltinSlotsWithView(renderer, glm_ctx,
                                                        &sview, 1);
    }
    mglRendererSetTraceReplayIdentity(renderer, hit, batch_index);
    mglBatchTraceReplayBatch(renderer, batch, glm_ctx, hit, batch_index,
                             "ISSUE_DIRECT");
    if (!mglBatchIssueDirectBatchOps(renderer, batch, glm_ctx, enc)) {
        return 0;
    }
    /* Mark this state key as ws-free verified so steady-state stream-merged
     * batches with the same key can skip allocating/copying the 61KB
     * GLMState snapshot at record time. */
    if (!batch->path_has_geometry_shader &&
        !batch->retained_geometry_program &&
        !batch->path_is_patches &&
        !batch->path_uses_cull_distance &&
        !batch->has_dynamic_texture_bindings &&
        !batch->sampler_snapshots_mixed) {
        mglBatchPsoKeyCacheMarkWsFreeVerified(
            glm_ctx, &batch->key,
            batch->has_dynamic_vertex_bindings ? 1 : 0,
            batch->path_sampler_reduction);
    }
    /* g_mglBatchOpsReplaySinceSwap is incremented inside
     * mglBatchIssueDirectBatchOps on success — do not double-count.
     * wsIssue counts the batch-level ws-free issue itself (all-ws-free
     * loop, hybrid try_wsfree and pass-rotation tier share this
     * helper), which replay= cannot distinguish from legacy fIssD. */
    MGL_PERF_INC(g_mglBatchWsFreeIssueSinceSwap);
    MGL_PERF_INC(g_mglBatchesDirectSinceSwap);
    MGL_PERF_ADD(g_mglDrawDirectSinceSwap, cmd_count);
    if (loop_st) {
        mgl_batch_flush_accum_path(&loop_st->path_stats,
                                   MGL_BATCH_SELECT_DIRECT, cmd_count);
    }
    MGLBatchCmdFrameStats fst;
    mgl_batch_flush_accum_cmd_frame_stats(batch, &fst);
    MGL_FRAME_ADD(g_mglDrawArraysSinceSwap, fst.array_draws);
    MGL_FRAME_ADD(g_mglDrawArrayVerticesSinceSwap, fst.array_vertices);
    MGL_FRAME_ADD(g_mglDrawElementsSinceSwap, fst.element_draws);
    MGL_FRAME_ADD(g_mglDrawElementIndicesSinceSwap, fst.element_indices);
    mglBatchRtMarkDrawAttachmentsForBatch(renderer, glm_ctx, batch);
    return 1;
}

/* Per-batch workspace-free fast path inside an active replay
 * workspace: an op-replay-eligible batch skips restore + processGLState
 * and draws straight through its recorded op stream.  Pass-match is
 * re-evaluated against the CURRENT encoder pass on every call, so a
 * batch following a pass-rotating legacy sibling is judged correctly.
 * enc->state is the replay workspace (fEnc) — the op consume path reads
 * batch-recorded values and shared object tables only, never
 * active_state, so the workspace contents do not matter here.
 *
 * Safety bridge: the batch bypasses restore, so the workspace still
 * holds the previous batch's state and encoder-only dimensions the op
 * stream does not cover (anything outside PSO + ops + depth-stencil
 * values) may be stale relative to this batch's key.  The next legacy
 * batch's delta dirty-bit plan assumes encoder == last executed key;
 * reporting last_key_valid=0 forces canDelta to fail, which leaves
 * replayDirtyBits at kFull — a full state re-sync — and disables the
 * same-key skip for exactly one batch.  Self-clears on the next
 * mark_execute_ok. */
static int fTryWsFree(void *v, uint32_t b)
{
    FCtx *c = v;
    MGLDrawBatch *batch = FB(c, b);
    /* ws-free batches never take the ICB path (excluded in eligibility);
     * keep the pipeline hint clear so their PSO build sees a plain
     * pipeline request even right after an ICB batch in the same flush. */
    mglBatchFlushSetIcbPipelineHint(c->r, 0);
    if (!batch || batch->command_count == 0u) {
        return 0;
    }
    /* Core eligibility first (everything except pass-match) so a
     * pass-mismatched batch reaches the rotation tier below without a
     * second preflight pass. */
    const char *why = NULL;
    if (!mglBatchFlushWsFreeBatchEligibleEx(c->r, c->ctx, batch, &why, 0, 1)) {
        return 0;
    }
    if (!mglBatchOpsPassMatches(c->r, c->ctx, batch)) {
        if (mglEnvFlagIsEnabled(MGL_ENV_DISABLE_TIER1) ||
            !batch->state_snapshot) {
            return 0;
        }
        /* Pass-rotation tier: the encoder creation chain reads the
         * replay workspace (framebuffer, draw buffers, caps, clear
         * masks), so install the batch's recorded snapshot — a full
         * GLMState, exact fidelity — then run processGLState with the
         * same dirty set a non-delta legacy restore would produce
         * (kFull | DIRTY_FBO).  The dirty domains re-validate shared
         * objects and the FBO domain rotates the encoder; the
         * unconditional after-plan tail then re-publishes the encoder
         * built-in slots (fragCoord / lodBias / samplerWrap bytes),
         * pipeline state, and resource sync that a freshly created
         * encoder needs and the op stream does not carry.  Batches
         * without a snapshot fall back: key-restore does not cover
         * every field the encoder chain reads. */
        mglStateReplayApplySnapshot(
            c->session, (const GLMState *)batch->state_snapshot, 0);
        mglStateReplayEnsureActive(c->session);
        mglStateReplayClearDirty(c->session);
        mglStateReplayMarkDirty(
            c->session,
            mgl_batch_restore_full_dirty_bits() | DIRTY_FBO);
        if (!mglRenderPassProcessGLStateLocked(c->r, 1)) {
            MGL_PERF_INC(g_mglBatchOpsReplayFallbackSinceSwap);
            return 0;
        }
    }
    fEnc(c);
    const uint32_t skipped_before = *c->skipped;
    if (!mglBatchFlushWsFreeIssueBatch(c->r, c->ctx, c->hit, b, batch,
                                       c->skipped, c->st, &c->enc)) {
        /* PSO activate / bind resolve / encode failure: the workspace is
         * live, so the normal restore+check+issue path can still run. */
        MGL_PERF_INC(g_mglBatchOpsReplayFallbackSinceSwap);
        return 0;
    }
    if (*c->skipped != skipped_before) {
        /* Legitimately skipped (empty raster / fully culled): mirror
         * the legacy check_execute-fail bookkeeping — encoder state was
         * not advanced, so last_key_valid is left alone. */
        c->st->last_execute_ok = 0;
        return 1;
    }
    /* Issued: mirror mark_execute_ok, but invalidate last_key_valid so
     * the following batch re-syncs fully (see comment above). */
    c->key = batch->key;
    MGL_PERF_INC(g_mglBatchesReplayedSinceSwap);
    c->st->last_execute_ok = 1;
    c->st->last_key_valid = 0;
    c->st->last_was_stream = 0;
    return 1;
}

/* Workspace-free flush loop: every batch replays its op stream against
 * the live encoder.  Skip predicates mirror the legacy check stage;
 * PSO activation mirrors what processGLState would have left in the
 * pipeline cache; raster state comes from the recorded ops. */
/* Returns the number of batches whose op issue failed.  Issued batches
 * are marked in done_map (MGL_MAX_BATCHES bits) so a degrade to the
 * replay workspace can skip them instead of double-issuing. */
static int mglBatchFlushRunBatchesWsFree(void *renderer,
                                         GLMContext glm_ctx,
                                         MGLBatchFlushPass *pass,
                                         uint8_t *done_map)
{
    MGLCommandBuffer *cb = &glm_ctx->draw_command_buffer;
    MGLBatchFlushLoopState st;
    memset(&st, 0, sizeof(st));
    MGLEncodeContext enc;
    memset(&enc, 0, sizeof(enc));
    enc.state = glm_ctx->active_state;
    uint32_t skipped = pass->skipped;
    int fails = 0;
    for (uint32_t b = 0; b < cb->batch_count; b++) {
        MGLDrawBatch *batch = &cb->batches[b];
        if (batch->command_count == 0u) {
            continue;
        }
        if (!mglBatchFlushWsFreeIssueBatch(renderer, glm_ctx, pass->hit, b,
                                           batch, &skipped, &st, &enc)) {
            static uint64_t s_wsfreeIssueDrop = 0;
            const uint64_t hitn = ++s_wsfreeIssueDrop;
            if (hitn <= 8ull || (hitn % 512ull) == 0ull) {
                fprintf(stderr,
                        "MGL WARNING: ws-free flush deferred batch %u "
                        "(op replay failed, legacy fallback) hit=%llu\n",
                        (unsigned)b, (unsigned long long)pass->hit);
            }
            MGL_PERF_INC(g_mglBatchOpsReplayFallbackSinceSwap);
            fails++;
            continue;
        }
        if (done_map && b < MGL_MAX_BATCHES) {
            done_map[b >> 3] |= (uint8_t)(1u << (b & 7u));
        }
    }
    pass->skipped = skipped;
    MGL_FRAME_STORE(g_mglLastDrawArraysSeconds, mglTraceNowSeconds());
    if (fails == 0 &&
        mgl_batch_flush_should_trace_log(
            pass->hit, cb->total_commands, kMGLDiagnosticStateLogs ? 1 : 0,
            skipped, 0)) {
        mglTraceLog(
            "MGL TRACE flushDrawBuffer hit=%llu batches=%u totalCommands=%u "
            "arrays=%u elements=%u streamMergedBatches=%u streamMergedCommands=%u "
            "mdiBatches=%u mdiCommands=%u icbBatches=%u icbCommands=%u "
            "directBatches=%u directCommands=%u skippedCommands=%u "
            "workspaceFree=1",
            (unsigned long long)pass->hit, cb->batch_count, cb->total_commands,
            cb->array_cmd_count, cb->element_cmd_count,
            st.path_stats.stream_batches, st.path_stats.stream_commands,
            st.path_stats.mdi_batches, st.path_stats.mdi_commands,
            st.path_stats.icb_batches, st.path_stats.icb_commands,
            st.path_stats.direct_batches, st.path_stats.direct_commands,
            skipped);
    }
    return fails;
}

/* Body of the former flushDrawBufferLocked: up to (not including) the @try --
 * bind the context, take the batch snapshot and switch to the replay workspace.
 * Returns 0 when there is nothing to replay. */
int mglBatchFlushBegin(void *renderer, GLMContext glm_ctx, MGLBatchFlushPass *pass)
{
    if (!renderer || !glm_ctx || !pass) return 0;
    if (!mglDrawHostBindContext(renderer, glm_ctx)) return 0;
    MGLRendererStateView areas; mglRendererFillStateView(renderer, &areas);
    mglCoreAssertDualProxy(areas.core, glm_ctx);
    MGLCommandBuffer *cb = &glm_ctx->draw_command_buffer;
    if (cb->batch_count == 0) return 0;
    MGLBatchingState *bs = areas.batching;
    if (bs) bs->currentCommandBufferHasWork = 1u;
    static uint64_t s_hit = 0;
    pass->hit = ++s_hit;
    pass->skipped = 0;

    /* P1 staging: classify the pending batches.  All-simple flushes whose
     * consume-side preflight also passes skip the replay workspace
     * entirely (workspace_free below); the rest still copy GLMState into
     * the replay workspace.
     * uses_shader_draw_params is read per batch from
     * path_uses_shader_draw_params inside the planner (the inputs field
     * is unused ABI). */
    int all_simple = 0;
    {
        MGLBatchFlushClassifyInputs classify_in;
        classify_in.draw_defer_enabled = glm_ctx->draw_defer_enabled ? 1u : 0u;
        classify_in.uses_shader_draw_params = 0u;
        MGLBatchFlushClassifyResult classify_out;
        mglBatchFlushClassify(cb->batches, cb->batch_count, &classify_in,
                              &classify_out);
        MGL_PERF_ADD(g_mglFlushSimpleBatchesSinceSwap,
                     classify_out.simple_batches);
        MGL_PERF_ADD(g_mglFlushLegacyBatchesSinceSwap,
                     classify_out.legacy_batches);
        all_simple = classify_out.all_simple;
        if (all_simple) {
            MGL_PERF_INC(g_mglFlushAllSimpleSinceSwap);
        }
    }

    pass->workspace_free = 0;
    /* P5: the gate is consume-side eligibility, not planner simplicity —
     * op-eligible non-simple batches (GS/TES expansion, cull-distance,
     * draw-params) issue through the same op stream + host hook, which
     * builds its own merged batch-state view and never touches the
     * replay workspace.  WsFreeEligible fails fast on the first
     * ineligible batch, so legacy flushes pay only the shape check. */
    /* OPS_REPLAY gates this too: the ws-free flush IS op replay, so the
     * diagnostic flag must suppress it exactly like the hybrid
     * try_wsfree hook and fIssD do. */
    if (!mglEnvFlagIsEnabled(MGL_ENV_DISABLE_WSFREE) &&
        !mglEnvFlagIsEnabled(MGL_ENV_DISABLE_OPS_REPLAY) &&
        mglBatchFlushWsFreeEligible(renderer, glm_ctx, cb)) {
        pass->workspace_free = 1;
        MGL_PERF_INC(g_mglFlushWorkspaceFreeSinceSwap);
        return 1;
    }

    /* The session owns the workspace copy, saved/live pointers, error slots
     * and the active_state switch (was pass->saved + mglCoreActivateReplayState). */
    if (!mglStateReplayBegin(&pass->replay, glm_ctx)) {
        return 0;
    }
    mglCoreAssertDualProxy(areas.core, glm_ctx);
    return 1;
}

/* Shadow plan: run the planner + executor over the same batches the real
 * loop just handled, and compare its predicted path with
 * mglBatchScheduleDrawBatch().  Dry run only — restore/issue are stubs — so
 * the flush output is unchanged. */
typedef struct { uint32_t restore_calls; uint32_t issue_calls; } ShadowCtx;

static int mglBatchShadowRestore(void *ctx, const MGLBatchPlanStep *step)
{
    (void)step;
    ((ShadowCtx *)ctx)->restore_calls++;
    return 1;
}

static int mglBatchShadowIssue(void *ctx, const MGLBatchPlanStep *step)
{
    (void)step;
    ((ShadowCtx *)ctx)->issue_calls++;
    return 1;
}

static void mglBatchShadowPlan(void *renderer, GLMContext glm_ctx,
                               MGLCommandBuffer *cb, int skip_enabled)
{
    static MGLBatchPlanStep s_steps[MGL_MAX_BATCHES];
    if (!mglEnvFlagIsEnabled(MGL_ENV_SHADOW_PLAN)) {
        return;
    }
    if (!renderer || !glm_ctx || !cb || !cb->batches || cb->batch_count == 0u ||
        cb->batch_count > (uint32_t)MGL_MAX_BATCHES) {
        return;
    }
    MGLBatchIcbConfig icb = mgl_batch_icb_config();
    MGLBatchPlanInputs in;
    in.draw_defer_enabled = glm_ctx->draw_defer_enabled ? 1u : 0u;
    in.disable_mdi = mglEnvFlagIsEnabled(MGL_ENV_DISABLE_MDI) ? 1u : 0u;
    in.icb_enable = icb.enable;
    in.icb_disable = icb.disable;
    if (__builtin_available(macOS 10.14, *)) in.icb_os_supported = 1u;
    in.skip_enabled = skip_enabled ? 1u : 0u;

    MGLBatchPlan plan;
    if (!mglBatchPlanFlush(cb->batches, cb->batch_count, &in, s_steps,
                           MGL_MAX_BATCHES, &plan)) {
        MGL_PERF_INC(g_mglShadowPlanFailSinceSwap);
        return;
    }
    ShadowCtx sc = {0, 0};
    MGLBatchExecuteOps eops;
    eops.ctx = &sc;
    eops.restore = mglBatchShadowRestore;
    eops.issue = mglBatchShadowIssue;
    eops.count = NULL;
    MGLBatchExecuteResult res;
    if (!mglBatchExecutePlan(&plan, &eops, &res) ||
        res.executed + res.skipped != plan.step_count) {
        MGL_PERF_INC(g_mglShadowPlanFailSinceSwap);
    }

    uint32_t path_bad = 0;
    for (uint32_t i = 0; i < plan.step_count; i++) {
        const int actual = (int)mglBatchScheduleDrawBatch(
            renderer, &cb->batches[i], glm_ctx);
        if ((uint8_t)actual != s_steps[i].path) {
            path_bad++;
        }
    }
    MGL_PERF_ADD(g_mglShadowPlanBatchesSinceSwap, plan.step_count);
    MGL_PERF_ADD(g_mglShadowPathMismatchSinceSwap, path_bad);
}

/* The @try body: run the flush loop and log the per-flush summary. */
void mglBatchFlushRunBatches(void *renderer, GLMContext glm_ctx, MGLBatchFlushPass *pass)
{
    MGLCommandBuffer *cb = &glm_ctx->draw_command_buffer;
    uint8_t wsfree_done[MGL_MAX_BATCHES / 8u];
    const uint8_t *done_map = NULL;
    if (pass->workspace_free) {
        memset(wsfree_done, 0, sizeof(wsfree_done));
        const int wsfree_fails =
            mglBatchFlushRunBatchesWsFree(renderer, glm_ctx, pass,
                                          wsfree_done);
        if (wsfree_fails == 0) {
            mglBatchShadowPlan(renderer, glm_ctx, cb, 0);
            return;
        }
        /* Degrade: start the replay workspace now and let the generic
         * loop re-issue only the failed batches — done_map makes
         * fCmds report 0 for the ones ws-free already issued.  The
         * generic loop's fresh loop state has last_key_valid=0, so the
         * first legacy batch takes a full dirty re-sync, which also
         * covers encoder state the op stream never wrote.  If the
         * workspace cannot start, the failed batches stay dropped
         * (pre-fallback behaviour) and workspace_free keeps teardown
         * on the bookkeeping-only path. */
        if (mglStateReplayBegin(&pass->replay, glm_ctx)) {
            pass->workspace_free = 0;
            done_map = wsfree_done;
        } else {
            fprintf(stderr,
                    "MGL WARNING: ws-free flush could not start replay "
                    "workspace; %d batch(es) dropped hit=%llu\n",
                    wsfree_fails, (unsigned long long)pass->hit);
            mglBatchShadowPlan(renderer, glm_ctx, cb, 0);
            return;
        }
    }
    uint64_t hit = pass->hit;
    uint32_t skipped = pass->skipped;
    MGLRendererStateView areas; mglRendererFillStateView(renderer, &areas);
    MGLBatchingState *bs = areas.batching;
    MGLStateReplaySession *session = &pass->replay;
    MGLBatchFlushLoopState st; memset(&st, 0, sizeof(st));
    FCtx fc = {.r = renderer, .ctx = glm_ctx, .session = session,
               .hit = hit, .skipped = &skipped, .st = &st,
               .wsfree_done = done_map};
    memset(&fc.key, 0, sizeof(fc.key));
    memset(&fc.enc, 0, sizeof(fc.enc));
    assert(mglStateReplayWorkspace(session) == glm_ctx->active_state);
    MGLBatchFlushLoopOps ops = {
        .ctx = &fc, .batch_count = fCount, .command_count = fCmds,
        .fill_skip_in = fSkipIn, .note_skip_perf = fNote,
        .oracle_keys_equal = fOracleEq, .on_oracle_would_skip = fOracle,
        .apply_same_key_skip = fApplySkip, .set_absolute_offsets = fSetAbs,
        .restore = fRestore, .check_execute = fCheck, .mark_execute_ok = fMark,
        .schedule = fSched, .trace_phase = fTrace, .perf_stream = fPerfS,
        .perf_direct = fPerfD, .issue_stream = fIssS, .issue_mdi = fIssM,
        .issue_icb = fIssI, .issue_direct = fIssD, .record_stats = fRec,
        .try_wsfree =
            (mglEnvFlagIsEnabled(MGL_ENV_DISABLE_WSFREE) ||
             mglEnvFlagIsEnabled(MGL_ENV_DISABLE_OPS_REPLAY))
                ? NULL
                : fTryWsFree,
        .vao_buffer_dirty_mask = (DIRTY_VAO | DIRTY_BUFFER),
        .skip_enabled = bs && bs->skipSameKeyRestoreEnabled ? 1u : 0u,
        .oracle_env_enabled = mglEnvFlagIsEnabled(MGL_ENV_SKIP_SAME_KEY_ORACLE) ? 1u : 0u,
    };
    mgl_batch_flush_run_batches(&st, &ops);
    /* No batch is mid-issue after the loop: clear the ICB pipeline hint so
     * later non-batch pipeline syncs (immediate draws, blits, next flush's
     * early syncs) never request the icb variant spuriously. */
    mglBatchFlushSetIcbPipelineHint(renderer, 0);
    mglBatchShadowPlan(renderer, glm_ctx, cb,
                       bs && bs->skipSameKeyRestoreEnabled ? 1 : 0);
    pass->skipped = skipped;
    MGL_FRAME_STORE(g_mglLastDrawArraysSeconds, mglTraceNowSeconds());
    if (mgl_batch_flush_should_trace_log(
            hit, cb->total_commands, kMGLDiagnosticStateLogs ? 1 : 0, skipped,
            mglRenderErrorIsNone((uint32_t)mglStateReplayReplayError(&pass->replay)) ? 0 : 1)) {
        mglTraceLog(
            "MGL TRACE flushDrawBuffer hit=%llu batches=%u totalCommands=%u "
            "arrays=%u elements=%u streamMergedBatches=%u streamMergedCommands=%u "
            "mdiBatches=%u mdiCommands=%u icbBatches=%u icbCommands=%u "
            "directBatches=%u directCommands=%u skippedCommands=%u",
            (unsigned long long)hit, cb->batch_count, cb->total_commands,
            cb->array_cmd_count, cb->element_cmd_count,
            st.path_stats.stream_batches, st.path_stats.stream_commands,
            st.path_stats.mdi_batches, st.path_stats.mdi_commands,
            st.path_stats.icb_batches, st.path_stats.icb_commands,
            st.path_stats.direct_batches, st.path_stats.direct_commands, skipped);
    }
}

MGLBatchPath mglBatchScheduleDrawBatch(void *renderer, MGLDrawBatch *batch,
                                      GLMContext glm_ctx)
{
    MGLBatchSelectInputs in = {0};
    if (!batch) return (MGLBatchPath)mgl_batch_select_path(&in);
    mgl_batch_fill_select_inputs_from_batch_flags(
        batch->command_count, batch->sampler_snapshots_mixed ? 1 : 0,
        batch->stream_merged ? 1 : 0, batch->has_dynamic_uniform_bindings ? 1 : 0,
        batch->has_dynamic_vertex_bindings ? 1 : 0,
        batch->has_dynamic_texture_bindings ? 1 : 0, batch->mdi_compatible ? 1 : 0,
        batch->uses_elements ? 1 : 0, batch->key.primitive_type, &in);
    in.uses_shader_draw_params =
        batch->path_uses_shader_draw_params ? 1u : 0u;
    in.uses_geometry_shader =
        (batch->path_has_geometry_shader ||
         batch->retained_geometry_program) ? 1u : 0u;
    in.uses_tessellation = batch->path_is_patches ? 1u : 0u;
    in.uses_images = batch->path_uses_images ? 1u : 0u;
    MGLBatchIcbConfig icb = mgl_batch_icb_config();
    in.enable_icb = icb.enable; in.disable_icb = icb.disable;
    in.disable_mdi = mglEnvFlagIsEnabled(MGL_ENV_DISABLE_MDI) ? 1u : 0u;
    if (__builtin_available(macOS 10.14, *)) in.icb_os_supported = 1u;
    /* Path inputs were captured at record time (mglBatchCapturePathInputs)
     * from the same state the legacy restore replays, so the scheduler no
     * longer depends on which batch's state happens to be live — the
     * all-simple flush has no replay workspace at all, and the shadow-plan
     * comparison no longer depends on loop ordering. */
    (void)glm_ctx;
    in.uses_cull_distance = batch->path_uses_cull_distance ? 1u : 0u;
    in.polygon_mode_point = batch->path_polygon_mode_point ? 1u : 0u;
    in.primitive_restart = batch->path_primitive_restart ? 1u : 0u;
    MGLBatchPath path = (MGLBatchPath)mgl_batch_select_path(&in);
    /* Programs whose icb pipeline variant Metal refused are denylisted in
     * the command state (marked at pipeline-build time in
     * mgl_pso_build_ops): keep them on DIRECT so their pipelines are built
     * without supportIndirectCommandBuffers. */
    if (path == MGL_BATCH_PATH_ICB) {
        const MGLCommandState *cmdState = mglRendererCommandStateFor(renderer);
        const GLuint denied[2] = {batch->key.program_name,
                                  batch->key.fragment_program_name};
        for (int d = 0; d < 2; d++) {
            if (denied[d] == 0 || !cmdState) continue;
            for (uint32_t i = 0; i < cmdState->icbDeniedCount; i++) {
                if (cmdState->icbDeniedPrograms[i] == denied[d]) {
                    return MGL_BATCH_PATH_DIRECT;
                }
            }
        }
    }
    return path;
}

/* Batch-owned half of the teardown protocol: drop the absolute-offsets
 * latch, release every recorded batch (object refs first, then memory, so
 * equal-key shared snapshots stay valid), and rewind the batch arena.
 * Runs after the session has pointed active_state back at live state but
 * before FinishTeardown's conditional saved-state restore — the release
 * path must observe the same live-state view the pre-session teardown did. */
static void mglBatchResetFlushState(void *renderer, GLMContext glm_ctx)
{
    MGLRendererStateView areas; mglRendererFillStateView(renderer, &areas);
    MGLBatchingState *bs = areas.batching;
    if (bs) bs->absoluteVertexBindingOffsets = 0u;
    mglResetCommandBufferForContext(glm_ctx, &glm_ctx->draw_command_buffer);
    if (bs && bs->arenaSnapshotEnabled) mglResetBatchArena(&bs->batchArena);
}

void mglBatchTeardownReplay(void *renderer, GLMContext glm_ctx, MGLBatchFlushPass *pass)
{
    MGLRendererStateView areas; mglRendererFillStateView(renderer, &areas);
    mglCoreAssertDualProxy(areas.core, glm_ctx);
    if (pass->workspace_free) {
        /* No replay workspace was ever activated: only the batch-side
         * bookkeeping teardown applies. */
        mglBatchResetFlushState(renderer, glm_ctx);
        return;
    }
    /* Phase 1: sync hash tables back onto live state and point active_state
     * at &ctx->state again (was the inline T11-1 teardown block). */
    mglStateReplayPrepareTeardown(&pass->replay);
    mglCoreAssertDualProxy(areas.core, glm_ctx);
    mglBatchResetFlushState(renderer, glm_ctx);
    /* Phase 2: restore the saved snapshot when no replay workspace was active,
     * clear dirty bits preserving hash-cache invalidation, restore the
     * program/pipeline pair, and propagate a replay error onto live state. */
    mglStateReplayFinishTeardown(&pass->replay);
}

int mglBatchTraceSkipCommands(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
                             uint64_t flushId, uint32_t batchIndex, const char *phase,
                             const char *reason, uint32_t *skippedCommands)
{
    mglBatchTraceReplayBatch(renderer, batch, glm_ctx, flushId, batchIndex, phase);
    SkipCtx sc = {.r = renderer, .batch = batch, .ctx = glm_ctx, .hit = flushId,
                  .bi = batchIndex, .reason = reason};
    mgl_batch_flush_trace_skip_commands(batch->command_count, skipTraceCmd, &sc,
                                        skippedCommands);
    MGL_PERF_INC(g_mglDrawSkippedSinceSwap);
    return 0;
}

int mglBatchCheckShouldExecute(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
                              uint64_t flushId, uint32_t batchIndex,
                              GLenum *replayError, uint32_t *skippedCommands)
{
    CCtx c = {.r = renderer, .batch = batch, .ctx = glm_ctx, .hit = flushId,
              .bi = batchIndex, .err = replayError, .skipped = skippedCommands,
              .mode = batch && batch->command_count ? batch->commands[0].mode : 0};
    MGLBatchCheckExecOps ops = {
        .ctx = &c, .begin_trace = cBegin, .prepare_fbo = cFbo, .process_gl_state = cProc,
        .capture_error_if_any = cErr, .should_apply_sampler = cShouldS,
        .apply_sampler = cApplyS, .trace_ready = cReady, .empty_raster = cEmpty,
        .fully_culled = cCull, .apply_polygon_offset = cPoly, .trace_skip = cSkip,
    };
    return mgl_batch_check_should_execute(&ops) ? 1 : 0;
}

void mglBatchRecordCommandStats(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx)
{
    MGLBatchCmdFrameStats st; mgl_batch_flush_accum_cmd_frame_stats(batch, &st);
    MGL_FRAME_ADD(g_mglDrawArraysSinceSwap, st.array_draws);
    MGL_FRAME_ADD(g_mglDrawArrayVerticesSinceSwap, st.array_vertices);
    MGL_FRAME_ADD(g_mglDrawElementsSinceSwap, st.element_draws);
    MGL_FRAME_ADD(g_mglDrawElementIndicesSinceSwap, st.element_indices);
    mglBatchRtMarkCurrentFramebufferDrawAttachments(renderer, glm_ctx);
}

void mglBatchTraceStreamCmd0(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
                            const char *phase, const char *reason)
{
    if (!batch || batch->command_count == 0) return;
    mglBatchTraceReplayCommand(renderer, batch, &batch->commands[0], glm_ctx,
                              mglRendererCommandStateFor(renderer)->traceReplayFlushId,
                              mglRendererCommandStateFor(renderer)->traceReplayBatchIndex,
                              0, phase, reason);
}

void mglBatchIssueStreamMergedBatch(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
                                   const MGLEncodeContext *encCtx)
{
    mglEncodeContextRequireReplayState(encCtx, glm_ctx);
    SCtx c = {.r = renderer, .batch = batch, .ctx = glm_ctx, .enc = encCtx};
    MGLBatchStreamMergedOps ops = {
        .ctx = &c, .trace_cmd0 = sTr0, .try_stream_mdi = sMdi, .issue_direct = sDir,
        .resolve_stream_index = sIdx, .draw_stream_indexed = sDraw,
    };
    mgl_batch_issue_stream_merged(batch, mglEnvFlagIsEnabled(MGL_ENV_DISABLE_MDI) ? 1 : 0, &ops);
}
