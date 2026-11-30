/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 * A3: ICB + stream-MDI — whole loops via mgl_batch_mtl_issue_*_batch.
 *
 * Formerly mgl_batch_icb_mdi_encode.m.  The two issue entry points are C
 * drivers now; the one piece that has to stay ObjC -- the @try/@catch around
 * the Metal indirect-command-buffer allocation -- lives behind
 * mglRendererCreateIndirectCommandBuffer in MGLPlatformRendererShell.m.
 */
#include "mgl_ports_batch_flush.h"
#include "mgl_renderer_state_areas.h"   /* C port surface (T4) */
#include "mgl_draw_issue.h"       /* mglDrawHostDevice */
#include "mgl_types_program.h"
#include "mgl_env_flag.h"
#include "mgl_env_flags.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_draw.h"
#include "mgl_batch_path.h"
#include "mgl_batch_replay.h"
#include "mgl_draw_encode.h"
#include "mgl_batch_issue.h"
#include "mgl_batch_mtl_encode.h"
#include "mgl_batch_rt_mark.h"    /* mglBatchTraceReplayCommand */
#include "mgl_batch_encode_shared.h"
#include <CoreFoundation/CoreFoundation.h>
#include "mgl_buffer_backend.h"
#include "mgl_render_api_lifecycle.h"   /* mglRenderReleaseMetalObject */

typedef struct {
    void *r;
    MGLDrawBatch *batch;
    GLMContext ctx;
    const MGLEncodeContext *enc;
    /* Only used when no MGLCommandState is reachable (early init): the
     * created ICB is then owned per-call and released at issue end. */
    void *sticky_icb;
} MGLIcbMdiCtx;

static void mglIcbTrace(void *v, uint32_t i, const char *phase, const char *reason)
{
    MGLIcbMdiCtx *c = (MGLIcbMdiCtx *)v;
    if (!c->batch || i >= c->batch->command_count) return;
    mglBatchTraceReplayCommand(c->r, c->batch, &c->batch->commands[i],
                               c->ctx,
                               mglRendererCommandStateFor(c->r)->traceReplayFlushId,
                               mglRendererCommandStateFor(c->r)->traceReplayBatchIndex,
                               i, phase, reason);
}

static void *mglIcbScratch(void *v, uint64_t len, uint64_t *off)
{
    /* The ops table passes ITS ctx (MGLIcbMdiCtx*), not the renderer handle --
     * the port takes the renderer, so unwrap here. */
    return mglRendererMdiScratchBuffer(((MGLIcbMdiCtx *)v)->r, len, off);
}

static int mglIcbMap(void *v, void *buf, uint64_t off, uint64_t need, void **out)
{
    (void)v;
    return mgl_batch_encode_map_scratch(buf, off, need, out);
}

static int mglIcbResolve(void *v, uint32_t i, uint32_t gl_itype, void **mtl,
                         uint64_t *ioff, uint32_t *mtype)
{
    MGLIcbMdiCtx *c = (MGLIcbMdiCtx *)v;
    MGLDrawCommand *cmd = &c->batch->commands[i];
    Buffer *glBuf = NULL;
    void *idxBuf = NULL;
    if (!mglRendererResolveElementBufferForCommand(c->r, cmd, "icbBatch", c->ctx,
                                             &glBuf, &idxBuf))
        return 0;
    size_t drawOff = ioff ? (size_t)*ioff : (size_t)cmd->indexBufferOffset;
    uint64_t drawType = mglRenderMTLIndexTypeForGLType((uint32_t)gl_itype);
    void *prepared = mglPreparedElementIndexBuffer(
        mglDrawHostDevice(c->r), glBuf, idxBuf, (GLenum)gl_itype, &drawOff, &drawType);
    if (ioff) *ioff = (uint64_t)drawOff;
    if (mtype) *mtype = (uint32_t)drawType;
    if (mtl) *mtl = prepared;
    return 1;
}

static void *mglIcbCreate(void *v, int indexed, uint64_t count,
                          uint64_t *base_out)
{
    MGLIcbMdiCtx *c = (MGLIcbMdiCtx *)v;
    if (base_out) {
        *base_out = 0;
    }
    MGLCommandState *cs = mglRendererMutableCommandStateFor(c->r);
    if (cs) {
        if (!cs->icbOwner &&
            mglRenderCreateICBOwner(&cs->icbOwner) != 0) {
            cs->icbOwner = NULL;
        }
        if (cs->icbOwner) {
            void *icb = mglRenderAcquireICBRange(cs->icbOwner, indexed, count,
                                                 base_out);
            if (icb) {
                return icb;
            }
            mglIcbTrace(v, 0, "FALLBACK", "icb_acquire_nil");
        }
    }
    /* No command state / owner unavailable: per-call creation, released at
     * issue end via the sticky slot (pre-CODING-F3 behaviour). */
    int failed = 0;
    void *icb = mglRendererCreateIndirectCommandBuffer(c->r, indexed, count,
                                                           &failed);
    if (failed) {
        mglIcbTrace(v, 0, "FALLBACK", "icb_create_exception");
        return NULL;
    }
    if (!icb) {
        mglIcbTrace(v, 0, "FALLBACK", "icb_create_nil");
        return NULL;
    }
    c->sticky_icb = icb;
    return icb;
}

static void *mglStreamIdx(void *v)
{
    MGLIcbMdiCtx *c = (MGLIcbMdiCtx *)v;
    Buffer *indexBuffer = (Buffer *)c->batch->stream_index_buffer;
    if (!indexBuffer || !mglRendererProcessBuffer(c->r, indexBuffer)) {
        mglIcbTrace(v, 0, "FALLBACK", "stream_mdi_index_buffer");
        return NULL;
    }
    void *mtl = mglBufferMtl(indexBuffer);
    if (!mtl) {
        mglIcbTrace(v, 0, "FALLBACK", "stream_mdi_no_mtl_index");
        return NULL;
    }
    return mtl;
}


int mglBatchIssueStreamMergedMDIBatch(void *renderer, MGLDrawBatch *batch,
                                      GLMContext glm_ctx,
                                      const MGLEncodeContext *encCtx)
{
    mglEncodeContextRequireReplayState(encCtx, glm_ctx);
    MGLIcbMdiCtx ctx = {.r = renderer, .batch = batch, .ctx = glm_ctx, .enc = encCtx};
    MGLBatchStreamMdiIssueOps ops = {
        .ctx = &ctx,
        .on_trace = mglIcbTrace,
        .resolve_stream_index = mglStreamIdx,
        .alloc_scratch = mglIcbScratch,
        .map_scratch = mglIcbMap,
    };
    return mgl_batch_mtl_issue_stream_mdi_batch(
               batch, mglEnvFlagIsEnabled(MGL_ENV_DISABLE_MDI),
               encCtx ? encCtx->render_encoder_owner : NULL, &ops)
               ? 1
               : 0;
}

int mglBatchIssueIndirectCommandBufferBatch(void *renderer, MGLDrawBatch *batch,
                                            GLMContext glm_ctx,
                                            const MGLEncodeContext *encCtx)
{
    mglEncodeContextRequireReplayState(encCtx, glm_ctx);
    MGLBatchIcbConfig icbCfg = mgl_batch_icb_config();
    MGLIcbMdiCtx ctx = {.r = renderer, .batch = batch, .ctx = glm_ctx, .enc = encCtx,
                       .sticky_icb = NULL};
    MGLBatchIcbIssueOps ops = {
        .ctx = &ctx,
        .on_trace = mglIcbTrace,
        .create_icb = mglIcbCreate,
        .resolve_index = mglIcbResolve,
    };
    int os_ok = 0;
    if (__builtin_available(macOS 10.14, *)) {
        os_ok = 1;
    }
    const int ok = mgl_batch_mtl_issue_icb_batch(
        batch, mglDrawHostDevice(renderer) ? 1 : 0,
        (encCtx &&
         mglRenderEncoderOwnerHasCurrent(encCtx->render_encoder_owner))
            ? 1
            : 0,
        (int)icbCfg.enable, (int)icbCfg.disable, os_ok,
        encCtx ? encCtx->render_encoder_owner : NULL, &ops);
    if (ctx.sticky_icb) {
        mglRenderReleaseMetalObject(ctx.sticky_icb);
        ctx.sticky_icb = NULL;
    }
    return ok ? 1 : 0;
}
