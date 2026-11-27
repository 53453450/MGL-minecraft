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
} FCtx;
static MGLDrawBatch *FB(FCtx *c, uint32_t b) { return &c->ctx->draw_command_buffer.batches[b]; }
static uint32_t fCount(void *v) { return ((FCtx *)v)->ctx->draw_command_buffer.batch_count; }
static uint32_t fCmds(void *v, uint32_t b) { return FB(v, b)->command_count; }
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
static int fCheck(void *v, uint32_t b)
{ FCtx *c = v; c->err = (GLenum)mglRenderErrorNone();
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
{ FCtx *c = v; fEnc(c); mglBatchIssueStreamMergedBatch(c->r, FB(c, b), c->ctx, &c->enc); }
static void fIssM(void *v, uint32_t b)
{ FCtx *c = v; fEnc(c); mglBatchIssueMDIBatch(c->r, FB(c, b), c->ctx, &c->enc); }
static void fIssI(void *v, uint32_t b)
{ FCtx *c = v; fEnc(c); mglBatchIssueIndirectCommandBufferBatch(c->r, FB(c, b), c->ctx, &c->enc); }
static void fIssD(void *v, uint32_t b)
{ FCtx *c = v; fEnc(c);
  /* P1: prefer the recorded op stream; any resolution failure falls
   * back to the legacy per-command issue inside the same workspace. */
  if (!mglBatchIssueDirectBatchOps(c->r, FB(c, b), c->ctx, &c->enc)) {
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
          mglBatchPsoKeyCacheStore(&c->batch->key, words);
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

    /* P1 staging: classify the pending batches.  Counter-only today — the
     * flush still runs through the replay workspace.  All-simple flushes are
     * the population that can later skip the GLMState copy and the
     * active_state switch once the record side emits op streams.
     * uses_shader_draw_params is approximated from 0 here; the record side
     * does not carry it per batch yet (P2). */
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
        if (classify_out.all_simple) {
            MGL_PERF_INC(g_mglFlushAllSimpleSinceSwap);
        }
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
    uint64_t hit = pass->hit;
    uint32_t skipped = pass->skipped;
    MGLRendererStateView areas; mglRendererFillStateView(renderer, &areas);
    MGLBatchingState *bs = areas.batching;
    MGLStateReplaySession *session = &pass->replay;
    MGLBatchFlushLoopState st; memset(&st, 0, sizeof(st));
    FCtx fc = {.r = renderer, .ctx = glm_ctx, .session = session,
               .hit = hit, .skipped = &skipped, .st = &st};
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
        .vao_buffer_dirty_mask = (DIRTY_VAO | DIRTY_BUFFER),
        .skip_enabled = bs && bs->skipSameKeyRestoreEnabled ? 1u : 0u,
        .oracle_env_enabled = mglEnvFlagIsEnabled(MGL_ENV_SKIP_SAME_KEY_ORACLE) ? 1u : 0u,
    };
    mgl_batch_flush_run_batches(&st, &ops);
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
    (void)renderer;
    MGLBatchSelectInputs in = {0};
    if (!batch) return (MGLBatchPath)mgl_batch_select_path(&in);
    mgl_batch_fill_select_inputs_from_batch_flags(
        batch->command_count, batch->sampler_snapshots_mixed ? 1 : 0,
        batch->stream_merged ? 1 : 0, batch->has_dynamic_uniform_bindings ? 1 : 0,
        batch->has_dynamic_vertex_bindings ? 1 : 0,
        batch->has_dynamic_texture_bindings ? 1 : 0, batch->mdi_compatible ? 1 : 0,
        batch->uses_elements ? 1 : 0, batch->key.primitive_type, &in);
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
    return (MGLBatchPath)mgl_batch_select_path(&in);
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
