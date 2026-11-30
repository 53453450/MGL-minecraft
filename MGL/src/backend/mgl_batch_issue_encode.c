/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 * A3: MDI/direct issue — loops in mgl_batch_mtl_issue_mdi_batch / issue_direct_batch.
 */
#include "mgl_ports_batch_flush.h"
#include "mgl_renderer_state_areas.h"  /* C port surface (T4) */
#include "mgl_render_pass_public.h" /* mglRenderPassProcessGLStateLocked */
#include "mgl_types_program.h"    /* Program */
#include "mgl_draw_issue.h"       /* draw host ports: device / cull-distance */
#include "mgl_env_flag.h"
#include "mgl_env_flags.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_draw.h"
#include "mgl_draw_encode.h"
#include "mgl_batch_replay.h"
#include "mgl_batch_issue.h"
#include "mgl_batch_binding_plan.h"
#include "mgl_batch_mtl_encode.h"
#include "mgl_batch_rt_mark.h"    /* mglBatchTraceReplayCommand */
#include "mgl_batch_encode_shared.h"
#include "mgl_frame_activity.h"
#include "mgl_raster_orientation_plan.h"
#include "mgl_pso_format_class.h"


typedef struct {
    void *r; MGLDrawBatch *batch; GLMContext ctx;
    MGLEncodeContext *enc; const MGLEncodeContext *cenc;
} MGLIssueEncCtx;

static int mglBatchHasEnc(const MGLEncodeContext *e)
{ return e && mglRenderEncoderOwnerHasCurrent(e->render_encoder_owner) != 0; }
static void mglIssueTrace(void *v, uint32_t i, const char *phase, const char *reason)
{
    MGLIssueEncCtx *c = v;
    if (!c->batch || i >= c->batch->command_count) return;
    mglBatchTraceReplayCommand(
        c->r, c->batch, &c->batch->commands[i], c->ctx,
        mglRendererCommandStateFor(c->r)->traceReplayFlushId,
        mglRendererCommandStateFor(c->r)->traceReplayBatchIndex, i, phase, reason);
}
static void mglMdiDirect(void *v)
{ MGLIssueEncCtx *c = v; mglBatchIssueDirectBatch(c->r, c->batch, c->ctx, c->cenc); }
static void *mglMdiScratch(void *v, uint64_t len, uint64_t *off)
{
    uint64_t o = 0;
    void *b = mglRendererMdiScratchBuffer(((MGLIssueEncCtx *)v)->r, len, &o);
    if (off) *off = o; return b;
}
static int mglMdiMap(void *v, void *buf, uint64_t off, uint64_t need, void **out)
{ (void)v; return mgl_batch_encode_map_scratch(buf, off, need, out); }
static int mglMdiResolve(void *v, uint32_t i, uint32_t gl_itype, void **mtl,
                         uint64_t *ioff, uint32_t *mtype)
{
    MGLIssueEncCtx *c = v; MGLDrawCommand *cmd = &c->batch->commands[i];
    Buffer *glBuf = NULL; void *idxBuf = NULL;
    if (!mglRendererResolveElementBufferForCommand(c->r, cmd, "mdiBatch", c->ctx,
                                             &glBuf, &idxBuf))
        return 0;
    size_t drawOff = ioff ? (size_t)*ioff : (size_t)cmd->indexBufferOffset;
    uint64_t drawType = mglRenderMTLIndexTypeForGLType((uint32_t)gl_itype);
    void *prepared = mglPreparedElementIndexBuffer(mglDrawHostDevice(c->r), glBuf, idxBuf, (GLenum)gl_itype,
                                                &drawOff, &drawType);
    if (ioff) *ioff = drawOff; if (mtype) *mtype = (uint32_t)drawType;
    if (mtl) *mtl = prepared; return 1;
}
static void mglDirRefresh(void *v)
{ MGLIssueEncCtx *c = v; c->enc->render_encoder_owner =
      mglRendererCommandStateFor(c->r)->currentRenderEncoderOwner; }
static uint32_t mglDirCount(void *v) { return ((MGLIssueEncCtx *)v)->batch->command_count; }
static void mglDirFill(void *v, uint32_t i, MGLBatchDirectCmdView *out)
{
    MGLDrawCommand *cmd = &((MGLIssueEncCtx *)v)->batch->commands[i];
    out->type = (uint32_t)cmd->type; out->mode = (uint32_t)cmd->mode;
    out->count = cmd->count; out->first = cmd->first;
    out->instance_count = cmd->instanceCount; out->base_instance = cmd->baseInstance;
    out->draw_id = cmd->draw_id; out->shader_base_vertex = cmd->shader_base_vertex;
}
static int mglDirCullUse(void *v)
{ Program *p = mglResolveProgramForStageFromState(((MGLIssueEncCtx *)v)->ctx, _VERTEX_SHADER);
  return (p && p->uses_cull_distance) ? 1 : 0; }
static uint32_t mglDirPrim(void *v)
{ return (uint32_t)((MGLIssueEncCtx *)v)->batch->key.primitive_type; }
static int mglDirSnapMix(void *v)
{ return ((MGLIssueEncCtx *)v)->batch->sampler_snapshots_mixed ? 1 : 0; }
static void mglDirPrepareDraw(void *v, uint32_t i,
                              const MGLBatchDirectCmdView *cmd)
{
    (void)i;
    MGLIssueEncCtx *c = v;
    /* The stage-encode drivers emit the reserved draw-params vertex
     * block from these ctx slots; deferred commands carry their own
     * gl_DrawID / gl_BaseVertex (multidraw sub-draw index, original
     * baseVertex preserved across stream-merge). */
    c->ctx->shader_draw_id = cmd->draw_id;
    c->ctx->shader_base_vertex = cmd->shader_base_vertex;
    /* This legacy path encodes primitives directly — the per-draw vertex
     * binding pass that immediate draws run (and that emits the
     * draw-params block) already happened once per batch, so stamp the
     * block explicitly.  Self-gates on uses_shader_draw_params; gated
     * here too so ordinary batches pay nothing. */
    if (c->batch->path_uses_shader_draw_params) {
        mglIssueStampShaderDrawParams(c->ctx, c->r);
    }
}
static int mglDirDynTex(void *v)
{ return ((MGLIssueEncCtx *)v)->batch->has_dynamic_texture_bindings ? 1 : 0; }
static int mglDirCullCap(void *v, uint32_t i, int cullPath)
{
    MGLIssueEncCtx *c = v; MGLDrawCommand *cmd = &c->batch->commands[i];
    if (cullPath == MGL_BATCH_CULL_CAPTURE_ARRAYS)
        return mglDrawHostCaptureCullDistanceArray(c->r, c->ctx, cmd->first,
            cmd->count, cmd->instanceCount, cmd->baseInstance) ? 1 : 0;
    if (cullPath != MGL_BATCH_CULL_CAPTURE_ELEMENTS) return 0;
    Buffer *eb = NULL; void *meb = NULL;
    if (!mglRendererResolveElementBufferForCommand(c->r, cmd, "cullDistanceCapture", c->ctx,
                                             &eb, &meb))
        return 0;
    const uint8_t *src = mglElementIndexSourceForDraw(eb, meb, cmd->indexType,
                                                      cmd->indexBufferOffset, cmd->count);
    return mglDrawHostCaptureCullDistanceElement(c->r, c->ctx, src,
        cmd->indexType, cmd->count, cmd->baseVertex, cmd->instanceCount,
        cmd->baseInstance) ? 1 : 0;
}
static int mglDirAfterCull(void *v)
{ MGLIssueEncCtx *c = v; return (mglRenderPassProcessGLStateLocked(c->r, 1) &&
      mglRenderEncoderOwnerHasCurrent(mglRendererCommandStateFor(c->r)->currentRenderEncoderOwner))
      ? 1 : 0; }
static int mglDirDyn(void *v, uint32_t i)
{ MGLIssueEncCtx *c = v;
  /* Replay must re-stamp the primitive mode the immediate path publishes
   * before it issues, and it has to happen before the first step that can
   * build a pipeline.  A deferred draw never reaches
   * mglDrawHostSetLastPrimitiveMode, so the descriptor stayed at the
   * zero-initialised value -- which is GL_POINTS (0x0), not "unset".
   * mglRenderNeedsExplicitTopology then forced
   * MTLPrimitiveTopologyClassPoint on a triangle draw; Metal rejects that and
   * silently drops every fragment of the batch, leaving an empty render
   * target without a GL error.  Applying the dynamic bindings below already
   * runs processGLState, so the stamp has to precede it. */
  mglDrawHostSetLastPrimitiveMode(c->r, (GLenum)c->batch->commands[i].mode);
  return mglBatchApplyDynamicBindings(
      c->r, &c->batch->commands[i], c->ctx, c->enc) ? 1 : 0; }
static int mglDirSamp(void *v, uint32_t i)
{ MGLIssueEncCtx *c = v; return mglBatchApplySamplerSnapshot(
      c->r, &c->batch->commands[i], c->ctx, c->enc) ? 1 : 0; }
static int mglDirPolyPt(void *v, uint32_t mode)
{ return mglPolygonModePointForDrawMode(((MGLIssueEncCtx *)v)->ctx, (GLenum)mode) ? 1 : 0; }
static void mglDirSkip(void *v, uint32_t i, const char *reason) { mglIssueTrace(v, i, "SKIP", reason); }

static int mglDirTryCullArr(void *v, uint32_t i, uint32_t mode, int32_t first, int32_t count,
                            int32_t ic, uint32_t bi)
{
    (void)i; MGLIssueEncCtx *c = v;
    if (!mglBatchHasEnc(c->enc)) return 0;
    Program *p = mglResolveProgramForStageFromState(c->ctx, _VERTEX_SHADER);
    if (!p || !p->uses_cull_distance) return 0;
    return mglEncodeCullDistanceArraySplitForRenderEncoderOwner(
        c->enc->render_encoder_owner, mglDrawHostDevice(c->r), (GLenum)mode, first, count, (size_t)ic,
        (size_t)bi, c->r, c->enc, mglRendererBindCullDistanceEmu) ? 1 : 0;
}
static void mglDirBindCullEmu(void *v, uint32_t mode, int32_t first)
{
    MGLIssueEncCtx *c = v;
    Program *p = mglResolveProgramForStageFromState(c->ctx, _VERTEX_SHADER);
    if (p && p->uses_cull_distance)
        mglRendererBindCullDistanceEmu(c->r, c->enc, (GLenum)mode, (GLuint)first,
                                       NULL, 0u);
}
static int mglDirEncArr(void *v, uint32_t mode, int32_t first, int32_t count, int32_t ic,
                        uint32_t bi)
{
    MGLIssueEncCtx *c = v;
    return mglEncodeDrawArraysForRenderEncoderOwner(
        c->enc->render_encoder_owner, c->ctx, mglDrawHostDevice(c->r), (GLenum)mode, first, count,
        (size_t)ic, (size_t)bi, "batch") ? 1 : 0;
}
static int mglDirPrepEl(void *v, uint32_t i, MGLBatchDirectElementPrep *out)
{
    MGLIssueEncCtx *c = v; MGLDrawCommand *cmd = &c->batch->commands[i];
    Buffer *glBuf = NULL; void *idxBuf = NULL;
    if (!mglRendererResolveElementBufferForCommand(c->r, cmd, "directBatch", c->ctx,
                                             &glBuf, &idxBuf))
        return 0;
    uint64_t idxOffset = cmd->indexBufferOffset;
    uint64_t mtlIdxType = mglRenderMTLIndexTypeForGLType((uint32_t)cmd->indexType);
    out->gl_buffer = glBuf; out->mtl_buffer = idxBuf;
    out->index_offset = (uint64_t)idxOffset; out->gl_index_type = (uint32_t)cmd->indexType;
    out->mtl_index_type = (uint32_t)mtlIdxType; out->base_vertex = cmd->baseVertex;
    out->base_instance = cmd->baseInstance;
    out->cull_index_bytes = mglElementIndexSourceForDraw(glBuf, idxBuf, cmd->indexType,
                                                         idxOffset, cmd->count);
    return 1;
}
static int mglDirPolyLine(void *v, uint32_t mode)
{ return mglPolygonModeLineForDrawMode(((MGLIssueEncCtx *)v)->ctx, (GLenum)mode) ? 1 : 0; }
static int mglDirTryCullEl(void *v, uint32_t i, uint32_t mode, const MGLBatchDirectElementPrep *prep,
                           int32_t count, int32_t ic, int poly_line)
{
    (void)i; MGLIssueEncCtx *c = v;
    return mglDrawHostEncodeCullDistanceElementBytes(
        c->r, (GLenum)mode, prep->cull_index_bytes, (GLenum)prep->gl_index_type,
        count, prep->base_vertex, ic, prep->base_instance, poly_line ? 1 : 0,
        c->enc) ? 1 : 0;
}
static int mglDirEncEl(void *v, uint32_t mode, const MGLBatchDirectElementPrep *prep,
                       int32_t count, int32_t ic)
{
    MGLIssueEncCtx *c = v;
    return mglEncodeDrawElementsForRenderEncoderOwner(
        c->enc->render_encoder_owner, c->ctx, mglDrawHostDevice(c->r), (Buffer *)prep->gl_buffer,
        prep->mtl_buffer, (GLenum)mode, (GLenum)prep->gl_index_type,
        (size_t)prep->index_offset, count, ic, prep->base_vertex, prep->base_instance,
        "directBatch") ? 1 : 0;
}


void mglBatchIssueMDIBatch(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
                           const MGLEncodeContext *encCtx)
{
    mglEncodeContextRequireReplayState(encCtx, glm_ctx);
    MGLIssueEncCtx ctx = {.r = renderer, .batch = batch, .ctx = glm_ctx, .cenc = encCtx};
    MGLBatchMdiIssueOps ops = {
        .ctx = &ctx, .on_trace = mglIssueTrace, .issue_direct = mglMdiDirect,
        .alloc_scratch = mglMdiScratch, .map_scratch = mglMdiMap, .resolve_index = mglMdiResolve,
    };
    mgl_batch_mtl_issue_mdi_batch(batch, mglEnvFlagIsEnabled(MGL_ENV_DISABLE_MDI),
                                  encCtx ? encCtx->render_encoder_owner : NULL, &ops);
}

/* Expansion batches (GS program or GL_PATCHES tessellation) bypass the
 * encode-fold loop: expansion runs through the same mglIssueDraw*
 * entries immediate draws use (tess/GS/XFB ordering, encoder rotation,
 * element-buffer resolution all preserved).  Only per-command dynamic
 * bindings and sampler snapshots are applied first — everything else
 * mglIssueDraw* re-derives from the restored state. */
static void mglBatchIssueDirectBatchExpansion(void *renderer, MGLDrawBatch *batch,
                                       GLMContext glm_ctx,
                                       const MGLEncodeContext *encCtx)
{
    MGLEncodeContext live = *encCtx;
    live.render_encoder_owner =
        mglRendererCommandStateFor(renderer)->currentRenderEncoderOwner;
    live.state = encCtx->state;
    const int snap_mixed = batch->sampler_snapshots_mixed ? 1 : 0;
    const int dyn_tex = batch->has_dynamic_texture_bindings ? 1 : 0;
    for (uint32_t i = 0; i < batch->command_count; i++) {
        MGLDrawCommand *cmd = &batch->commands[i];
        if (mglBatchApplyDynamicBindings(renderer, cmd, glm_ctx, &live) != 1) {
            continue;
        }
        if (mgl_batch_issue_should_apply_cmd_sampler(snap_mixed, dyn_tex) &&
            mglBatchApplySamplerSnapshot(renderer, cmd, glm_ctx, &live) != 1) {
            continue;
        }
        /* mglIssueDraw* stamps the draw-params block from these ctx slots
         * per call — feed each command's own values (multidraw sub-draw
         * index, original baseVertex). */
        glm_ctx->shader_draw_id = cmd->draw_id;
        glm_ctx->shader_base_vertex = cmd->shader_base_vertex;
        if (mgl_batch_replay_cmd_is_array_draw((uint32_t)cmd->type)) {
            int32_t ic = 0;
            uint32_t bi = 0u;
            const char *reason = NULL;
            const char *cullReason = NULL;
            mgl_batch_issue_direct_arrays_params(cmd->type, cmd->instanceCount,
                                                 cmd->baseInstance, &ic, &bi,
                                                 &reason, &cullReason);
            (void)reason; (void)cullReason;
            mglIssueDrawArrays(glm_ctx, renderer, cmd->mode, cmd->first,
                               cmd->count, ic, bi, "batchExpansion");
        } else {
            mglIssueDrawElements(glm_ctx, renderer, cmd->mode, cmd->count,
                                 cmd->indexType,
                                 (const void *)(uintptr_t)cmd->indexBufferOffset,
                                 cmd->instanceCount, cmd->baseVertex,
                                 cmd->baseInstance, "batchExpansion");
        }
    }
    /* Same reset as the ordinary direct path below: single immediate
     * draws do not re-stamp the slots, so leave the GL default. */
    glm_ctx->shader_draw_id = 0;
    glm_ctx->shader_base_vertex = 0;
}

void mglBatchIssueDirectBatch(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
                              const MGLEncodeContext *encCtx)
{
    mglEncodeContextRequireReplayState(encCtx, glm_ctx);
    if (batch->path_has_geometry_shader || batch->retained_geometry_program ||
        batch->path_is_patches) {
        mglBatchIssueDirectBatchExpansion(renderer, batch, glm_ctx, encCtx);
        return;
    }
    MGLEncodeContext live = *encCtx;
    live.render_encoder_owner = mglRendererCommandStateFor(renderer)->currentRenderEncoderOwner;
    live.state = encCtx->state;
    MGLIssueEncCtx ctx = {.r = renderer, .batch = batch, .ctx = glm_ctx, .enc = &live};
    MGLBatchDirectIssueOps ops = {
        .ctx = &ctx, .refresh_encoder = mglDirRefresh,
        .command_count = mglDirCount, .fill_cmd = mglDirFill, .uses_cull_distance = mglDirCullUse,
        .batch_primitive_type = mglDirPrim, .snapshots_mixed = mglDirSnapMix,
        .has_dyn_texture = mglDirDynTex, .cull_capture = mglDirCullCap,
        .after_cull_ok = mglDirAfterCull, .apply_dyn_bindings = mglDirDyn,
        .apply_cmd_sampler = mglDirSamp, .prepare_draw = mglDirPrepareDraw,
        .polygon_mode_point = mglDirPolyPt,
        .trace_skip = mglDirSkip,
        .array_submit = {.ctx = &ctx, .try_cull_array_split = mglDirTryCullArr,
                         .bind_cull_emu_arrays = mglDirBindCullEmu,
                         .encode_arrays = mglDirEncArr, .on_trace = mglIssueTrace},
        .element_submit = {.ctx = &ctx, .prepare_element = mglDirPrepEl,
                           .polygon_mode_line = mglDirPolyLine,
                           .try_cull_element_split = mglDirTryCullEl,
                           .encode_elements = mglDirEncEl, .on_trace = mglIssueTrace},
    };
    mgl_batch_issue_direct_batch(&ops);
    /* prepare_draw leaves the last command's params in ctx; single
     * immediate draws re-stamp them per call, but reset to the GL
     * default anyway (multidraw loops restore 0 the same way). */
    glm_ctx->shader_draw_id = 0;
    glm_ctx->shader_base_vertex = 0;
}


/* ---- P1: op-stream issue ----
 *
 * Replay the batch's recorded MGLBatchOpStream through
 * mgl_batch_mtl_replay_ops instead of the per-command legacy issue.
 * Runs inside the replay workspace like the legacy issue (P1a keeps the
 * workspace; the binds/draws themselves come from the op stream, so the
 * buffer-map rebuild and per-command bind diffing are skipped).
 * Returns 1 when the stream was replayed; 0 means the caller must run
 * mglBatchIssueDirectBatch (ineligible batch, failed binding plan, or
 * any unresolvable bind). */

/* Shared bind-op preflight for the op replay path: builds the vertex
 * binding plan and resolves every bind op exactly as the issue path
 * does before encoding.  mglBatchIssueDirectBatchOps uses it so a
 * resolve failure cannot leave half-encoded draws behind a legacy
 * re-issue; the op-stream flush preflight uses it because no
 * legacy fallback exists there.  Returns 1 when every bind op
 * resolves; rc_out (optional) receives the built context. */
int mglBatchOpsPreflightBinds(void *renderer, GLMContext glm_ctx,
                              MGLDrawBatch *batch,
                              MGLBatchBindResolveCtx *rc_out)
{
    if (!renderer || !glm_ctx || !batch || batch->ops.count == 0u ||
        !batch->ops.ops) {
        return 0;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    void *bindingOwner =
        areas.binding_state_owner ? *areas.binding_state_owner : NULL;
    if (!bindingOwner) {
        g_mglBatchOpsFailWhy = "binds:no_owner";
        return 0;
    }
    MGLBatchBindResolveCtx rc;
    memset(&rc, 0, sizeof(rc));
    rc.ctx = glm_ctx;
    rc.batch = batch;
    rc.renderer = renderer;
    if (!mglBatchBuildVertexBindingPlan(glm_ctx, batch, &rc.vplan) ||
        rc.vplan.state != 1) {
        return 0;
    }
    /* First pass (prefix only — stops at the first draw op): collect
     * per-unit sampler objects so texture completeness checks see the
     * effective filters, plus prefix UBO and vertex-buffer bindings for
     * native per-command PAYLOAD_DYN_BINDS resolution and restoration. */
    for (uint32_t i = 0; i < batch->ops.count; i++) {
        const MGLBatchOp *op = &batch->ops.ops[i];
        if (op->kind == MGL_BATCH_OP_DRAW ||
            op->kind == MGL_BATCH_OP_DRAW_INDEXED ||
            op->kind == MGL_BATCH_OP_DRAW_INDIRECT) {
            break;
        }
        if (op->kind == MGL_BATCH_OP_SET_SAMPLER &&
            op->slot < TEXTURE_UNITS) {
            rc.unit_samplers[op->slot] = (Sampler *)op->u.bind.object;
        } else if (op->kind == MGL_BATCH_OP_SET_UNIFORM_BUFFER &&
                   (op->flags & MGL_BATCH_OP_BIND_PLAIN_UNIFORM) == 0u &&
                   op->slot < MAX_BINDABLE_BUFFERS) {
            rc.base_ubo_buf[op->slot] = (Buffer *)op->u.bind.object;
            rc.base_ubo_off[op->slot] = op->u.bind.offset;
        } else if (op->kind == MGL_BATCH_OP_SET_VERTEX_BUFFER &&
                   op->slot < MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
            rc.base_vb_buf[op->slot] = (Buffer *)op->u.bind.object;
            rc.base_vb_off[op->slot] = op->u.bind.offset;
        }
    }
    for (uint32_t i = 0; i < batch->ops.count; i++) {
        const MGLBatchOp *op = &batch->ops.ops[i];
        switch (op->kind) {
        case MGL_BATCH_OP_SET_VERTEX_BUFFER:
        case MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER:
        case MGL_BATCH_OP_SET_FRAGMENT_BUFFER:
        case MGL_BATCH_OP_SET_INDEX_BUFFER:
        case MGL_BATCH_OP_SET_TEXTURE:
        case MGL_BATCH_OP_SET_SAMPLER:
        case MGL_BATCH_OP_SET_UNIFORM_BUFFER: {
            MGLBatchOpBindResolution rs[8];
            g_mglBatchOpsFailWhy = NULL;
            const int n = mglBatchOpResolveBind(&rc, op, rs,
                                      (uint32_t)(sizeof(rs) /
                                                 sizeof(rs[0])));
            if (n < 0) {
                if (!g_mglBatchOpsFailWhy) {
                    static const char *const kKindWhy[] = {
                        [MGL_BATCH_OP_SET_VERTEX_BUFFER] = "binds:vb",
                        [MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER] = "binds:attrib",
                        [MGL_BATCH_OP_SET_FRAGMENT_BUFFER] = "binds:fb",
                        [MGL_BATCH_OP_SET_INDEX_BUFFER] = "binds:ib",
                        [MGL_BATCH_OP_SET_TEXTURE] = "binds:tex",
                        [MGL_BATCH_OP_SET_SAMPLER] = "binds:smp",
                        [MGL_BATCH_OP_SET_UNIFORM_BUFFER] = "binds:ubo",
                    };
                    const unsigned k = (unsigned)op->kind;
                    g_mglBatchOpsFailWhy =
                        (k < sizeof(kKindWhy) / sizeof(kKindWhy[0]) &&
                         kKindWhy[k]) ? kKindWhy[k] : "binds:other";
                }
                return 0;
            }
            break;
        }
        default:
            break;
        }
    }
    if (rc_out) {
        *rc_out = rc;
    }
    return 1;
}

/* Transform a recorded GL-space viewport/scissor rect into Metal
 * encoder space for this batch: clamp to the render-pass extent, then
 * apply the raster-orientation plan's Y mapping (FBO attachments store
 * GL row order; the window target uses Metal order).  Mirrors the
 * viewport-0 path of mglRsUpdateViewportAndScissor; the batch key only
 * models viewport 0, so per-viewport arrays are out of scope here just
 * as they are for the key.  Returns 1 on success; 0 when the pass size
 * is not derivable — the caller falls back to the legacy issue. */
static int mglBatchOpsXformRect(void *vctx, const MGLBatchOp *op,
                                MGLBatchOp *out_op)
{
    MGLBatchBindResolveCtx *rc = (MGLBatchBindResolveCtx *)vctx;
    if (!rc || !rc->batch || !op || !out_op ||
        (op->kind != MGL_BATCH_OP_SET_VIEWPORT &&
         op->kind != MGL_BATCH_OP_SET_SCISSOR)) {
        return 0;
    }
    uint32_t pass_w = 0, pass_h = 0;
    if (!mglBatchOpsPassSize(rc->renderer, rc->ctx, rc->batch,
                             &pass_w, &pass_h) ||
        pass_w == 0u || pass_h == 0u) {
        return 0;
    }
    MGLRasterOrientationInput in;
    in.clip_origin = rc->batch->path_clip_origin;
    in.target_gl_order = rc->batch->key.fbo_name != 0u;
    MGLRasterOrientationPlan plan;
    if (mglRasterOrientationPlanBuild(&in, &plan) != 0) {
        return 0;
    }
    *out_op = *op;
    if (op->kind == MGL_BATCH_OP_SET_VIEWPORT) {
        double x = (double)op->u.rect.x;
        double y = (double)op->u.rect.y;
        double w = (double)op->u.rect.w;
        double h = (double)op->u.rect.h;
        mglRenderClampViewport(&x, &y, &w, &h, pass_w, pass_h);
        mglRasterPlanViewportY(&plan, &y, &h, pass_h);
        out_op->u.rect.x = (int32_t)x;
        out_op->u.rect.y = (int32_t)y;
        out_op->u.rect.w = (int32_t)w;
        out_op->u.rect.h = (int32_t)h;
    } else {
        int32_t sx = op->u.rect.x;
        int32_t sy = op->u.rect.y;
        int32_t sw = op->u.rect.w;
        int32_t sh = op->u.rect.h;
        mglRenderClampScissorRect(&sx, &sy, &sw, &sh, pass_w, pass_h);
        if (sw <= 0 || sh <= 0) {
            /* Legacy maps an empty scissor to the full pass extent. */
            sx = 0;
            sy = 0;
            sw = (int32_t)pass_w;
            sh = (int32_t)pass_h;
        }
        out_op->u.rect.x = sx;
        out_op->u.rect.y = mglRasterPlanScissorY(&plan, sy, sh, pass_h);
        out_op->u.rect.w = sw;
        out_op->u.rect.h = sh;
    }
    return 1;
}

/* Expansion-batch draw hook for the op walker: runs the same host issue
 * path the legacy expansion loop uses (mglIssueDrawArrays/Elements →
 * tess/GS/XFB handlers → processGLStateLocked per draw).  That path
 * reads ctx->active_state, which under op replay is NOT the batch state
 * (op-stream leaves live state intact), so install the merged view —
 * live state + the batch snapshot's hot fields — for the duration of
 * the call, exactly like the PSO-build and builtin-slot helpers. */
static void *mglOpsIssueExpansionDraw(void *v, const MGLBatchOp *op,
                                      int32_t draw_id, int32_t draw_base_vertex,
                                      int have_draw_params,
                                      int32_t cmd_index)
{
    MGLBatchBindResolveCtx *rc = (MGLBatchBindResolveCtx *)v;
    if (!rc || !rc->ctx || !rc->renderer || !rc->batch || !op ||
        !rc->batch->state_snapshot) {
        return NULL;
    }
    if (cmd_index >= 0 && (uint32_t)cmd_index >= rc->batch->command_count) {
        /* Out-of-range payload index means a corrupt stream; validate
         * before installing the stack-allocated merged view so we never
         * leave ctx->active_state dangling on failure. */
        return NULL;
    }
    GLMContext glm_ctx = rc->ctx;
    void *renderer = rc->renderer;

    GLMState tmp;
    memcpy(&tmp, glm_ctx->active_state, sizeof(GLMState));
    mglCopyHotStateFields(&tmp, (GLMState *)rc->batch->state_snapshot);
    GLMState *saved_state = glm_ctx->active_state;
    mglCoreActivateReplayState(NULL, glm_ctx, &tmp);

    /* mglIssueDraw* refreshes shader_base_vertex from its baseVertex
     * argument internally; only the draw id needs stamping here (the
     * payload carries the per-command values). */
    glm_ctx->shader_draw_id = have_draw_params ? draw_id : 0;

    /* PAYLOAD_DYN_BINDS: cmd_index indexes batch->commands.  Apply the
     * command's dynamic overrides to the merged state view itself —
     * vertex bindings via a transient VAO copy, UBO ranges via
     * buffer_base offsets, and the per-command element buffer via a
     * transient VAO element_array swap — so mglIssueDraw* binds the
     * overridden values like any other state (the encoder-apply variant
     * used by the legacy per-command issue would be overwritten by the
     * host path's per-draw state re-derivation).  tmp is rebuilt fresh
     * per draw, so no restore is needed; the transient VAOs only need
     * to outlive this synchronous call.  A failed apply skips this draw
     * only (legacy `continue`), not the batch. */
    int skip_draw = 0;
    VertexArray dyn_vao;
    VertexArray elem_vao;
    memset(&dyn_vao, 0, sizeof(dyn_vao));
    memset(&elem_vao, 0, sizeof(elem_vao));
    if (cmd_index >= 0 && rc->batch->command_count > 0 &&
        (uint32_t)cmd_index < rc->batch->command_count) {
        const MGLDrawCommand *cmd = &rc->batch->commands[cmd_index];
        if (cmd->dynamic_vertex_binding_count > 0) {
            if (!tmp.vao ||
                !mgl_batch_replay_build_dynamic_vertex_array(
                    glm_ctx, tmp.vao, cmd, &dyn_vao)) {
                skip_draw = 1;
            } else {
                dyn_vao.transient_batch_vao = 1u;
                tmp.vao = &dyn_vao;
            }
        }
        if (!skip_draw && cmd->dynamic_uniform_binding_count > 0 &&
            !mgl_batch_replay_apply_uniform_range_overrides(glm_ctx,
                                                            cmd)) {
            skip_draw = 1;
        }
        /* The element buffer is a per-command field
         * (element_buffer_name); the merged view only carries the
         * batch-base VAO binding, so swap in this command's buffer on a
         * transient VAO copy (preserving any dyn vertex bindings). */
        if (!skip_draw && op->kind == MGL_BATCH_OP_DRAW_INDEXED &&
            cmd->element_buffer_name != 0u) {
            Buffer *eb = mglDrawCommandElementBuffer(glm_ctx, cmd);
            VertexArray *cur = tmp.vao;
            if (!eb || !cur) {
                skip_draw = 1;
            } else if (cur->element_array.buffer != eb) {
                elem_vao = *cur;
                elem_vao.element_array.buffer = eb;
                elem_vao.transient_batch_vao = 1u;
                tmp.vao = &elem_vao;
            }
        }
    }

    if (!skip_draw) {
        if (op->kind == MGL_BATCH_OP_DRAW) {
            mglIssueDrawArrays(glm_ctx, renderer,
                               (GLenum)op->u.draw.primitive,
                               (GLint)op->u.draw.vertex_start,
                               (GLsizei)op->u.draw.vertex_count,
                               (GLsizei)op->u.draw.instance_count,
                               (GLuint)op->u.draw.base_instance,
                               "batchOpsExpansion");
        } else {
            mglIssueDrawElements(glm_ctx, renderer,
                                 (GLenum)op->u.draw_indexed.primitive,
                                 (GLsizei)op->u.draw_indexed.index_count,
                                 (GLenum)op->u.draw_indexed.index_type,
                                 (const void *)(uintptr_t)
                                     op->u.draw_indexed.index_offset,
                                 (GLsizei)op->u.draw_indexed.instance_count,
                                 (GLint)op->u.draw_indexed.base_vertex,
                                 (GLuint)op->u.draw_indexed.base_instance,
                                 "batchOpsExpansion");
        }
    }
    (void)draw_base_vertex;

    mglCoreActivateReplayState(NULL, glm_ctx, saved_state);
    glm_ctx->shader_draw_id = 0;
    /* Expansion rotates the render encoder (compute passes, pipeline
     * switches); hand the walker's current owner back. */
    return mglRendererCommandStateFor(renderer)->currentRenderEncoderOwner;
}

int mglBatchIssueDirectBatchOpsWithResolveCtx(
    void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
    const MGLEncodeContext *encCtx, MGLBatchBindResolveCtx *preflight_rc)
{
    if (!renderer || !batch || !glm_ctx || !encCtx ||
        !batch->ops_eligible || batch->ops.count == 0u || !batch->ops.ops) {
        return 0;
    }
    /* Past the eligibility guard the batch counts as an op-replay
     * attempt: every remaining early-out is a fallback. */
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    void *bindingOwner =
        areas.binding_state_owner ? *areas.binding_state_owner : NULL;
    if (!bindingOwner || !encCtx->render_encoder_owner) {
        MGL_PERF_INC(g_mglBatchOpsReplayFallbackSinceSwap);
        return 0;
    }

    MGLBatchBindResolveCtx local_rc;
    MGLBatchBindResolveCtx *rc = preflight_rc;
    if (!rc) {
        /* Preflight: resolve every bind op before the walker encodes
         * anything.  A resolve failure mid-stream would leave already
         * encoded draws behind while the caller falls back to the legacy
         * issue (which re-encodes every command) — resolving up front keeps
         * the fallback clean and doubles as the buffer/texture
         * materialization pass (mglBufferMtl, sampler/texture facts). */
        if (!mglBatchOpsPreflightBinds(renderer, glm_ctx, batch, &local_rc)) {
            MGL_PERF_INC(g_mglBatchOpsReplayFallbackSinceSwap);
            return 0;
        }
        rc = &local_rc;
    }

    MGLDrawEncodeState dst;
    memset(&dst, 0, sizeof(dst));
    dst.polygon_mode = (GLenum)batch->draw_polygon_mode;
    dst.primitive_restart = batch->draw_primitive_restart ? 1 : 0;
    dst.primitive_restart_fixed =
        batch->draw_primitive_restart_fixed ? 1 : 0;
    dst.primitive_restart_index = batch->draw_primitive_restart_index;

    MGLEncodeContext live = *encCtx;
    live.render_encoder_owner =
        mglRendererCommandStateFor(renderer)->currentRenderEncoderOwner;

    MGLBatchOpReplayOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.ctx = rc;
    ops.binding_state_owner = bindingOwner;
    ops.render_encoder_owner = live.render_encoder_owner;
    ops.device = mglDrawHostDevice(renderer);
    ops.draw_state = &dst;
    ops.resolve_bind = mglBatchOpResolveBind;
    ops.xform_rect = mglBatchOpsXformRect;
    ops.issue_expansion_draw = mglOpsIssueExpansionDraw;
    ops.resolve_dyn_binds = mglBatchOpResolveDynBinds;
    ops.dyn_vertex_direct_ok = rc->vplan.dyn_vertex_direct_ok;
    if (mgl_batch_mtl_replay_ops(batch, &ops)) {
        MGL_PERF_INC(g_mglBatchOpsReplaySinceSwap);
        return 1;
    }
    MGL_PERF_INC(g_mglBatchOpsReplayFallbackSinceSwap);
    return 0;
}

int mglBatchIssueDirectBatchOps(void *renderer, MGLDrawBatch *batch,
                                GLMContext glm_ctx,
                                const MGLEncodeContext *encCtx)
{
    return mglBatchIssueDirectBatchOpsWithResolveCtx(renderer, batch, glm_ctx,
                                                     encCtx, NULL);
}
