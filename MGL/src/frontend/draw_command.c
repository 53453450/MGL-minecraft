/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * draw_command.c — v2 packet flush/drain entry points and draw-command helpers.
 *
 * The legacy deferred draw batcher, state-key cache, op-stream recorder,
 * stream-merge, ICB, and replay paths have been deleted; all normal draws run
 * through the v2 packet engine (frontend/recorder -> lowering -> backend/executor).
 */

#include "draw_command.h"
#include "glm_context.h"
#include "mgl_env_flags.h"
#include "mgl_render_api_engine.h"
#include "mgl_render_pass_sync_ops.h"
#include "mgl_renderer_state_areas.h"
#include "recorder.h"

extern int mglRendererBackendBeginContext(GLMContext ctx,
                                          MGLRendererBackendLease *lease);
extern void mglRendererBackendEnd(MGLRendererBackendLease *lease);

static void mglDrainPacketStream(GLMContext ctx)
{
    if (!ctx || !ctx->fe_recorder) {
        return;
    }
    mglRecorderFlush(ctx->fe_recorder);
    mglRenderDrain();
}

void mglFlushCommandBuffer(GLMContext ctx)
{
    mglDrainPacketStream(ctx);
}

void mglFlushPendingDraws(GLMContext ctx)
{
    mglDrainPacketStream(ctx);
}

void mglFlushCommitEncodedWork(GLMContext ctx)
{
    if (!ctx || !mglEnvFlagIsEnabled(MGL_ENV_EAGER_COMMIT)) {
        return;
    }
    MGLRendererBackendLease backend_lease = {0};
    if (mglRendererBackendBeginContext(ctx, &backend_lease) != 0) {
        return;
    }
    void *renderer = ctx->platform_renderer_shell;
    if (renderer) {
        MGLRendererStateView areas;
        mglRendererFillStateView(renderer, &areas);
        if (areas.batching && areas.batching->currentCommandBufferHasWork) {
            mglRenderPassFlushCommandBuffer(renderer, 0);
        }
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglFlushPendingDrawsForBufferRange(GLMContext ctx, void *buffer,
                                        int64_t offset, int64_t size)
{
    (void)buffer;
    (void)offset;
    (void)size;
    mglDrainPacketStream(ctx);
}

void mglFlushPendingDrawsBeforeTextureWrite(GLMContext ctx, void *texture)
{
    (void)texture;
    mglDrainPacketStream(ctx);
}
