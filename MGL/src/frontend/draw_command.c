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
#include "mgl_render_api_v2.h"
#include "mgl_render_pass_sync_ops.h"
#include "mgl_renderer_state_areas.h"
#include "recorder.h"

extern int mglRendererBackendBeginContext(GLMContext ctx,
                                          MGLRendererBackendLease *lease);
extern void mglRendererBackendEnd(MGLRendererBackendLease *lease);

static void mglDrainV2PacketStream(GLMContext ctx)
{
    if (!ctx || !ctx->fe_recorder) {
        return;
    }
    mglRecorderFlush(ctx->fe_recorder);
    mglRenderV2Drain();
}

void mglFlushCommandBuffer(GLMContext ctx)
{
    mglDrainV2PacketStream(ctx);
}

void mglFlushPendingDraws(GLMContext ctx)
{
    mglDrainV2PacketStream(ctx);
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

void mglFlushPendingDrawsForBuffer(GLMContext ctx, void *buffer)
{
    (void)ctx;
    (void)buffer;
}

void mglFlushPendingDrawsForBufferRange(GLMContext ctx, void *buffer,
                                        int64_t offset, int64_t size)
{
    (void)buffer;
    (void)offset;
    (void)size;
    mglDrainV2PacketStream(ctx);
}

void mglFlushPendingDrawsForTexture(GLMContext ctx, void *texture)
{
    (void)ctx;
    (void)texture;
}

void mglFlushPendingDrawsBeforeTextureWrite(GLMContext ctx, void *texture)
{
    (void)texture;
    mglDrainV2PacketStream(ctx);
}

void mglFlushPendingDrawsForVertexArray(GLMContext ctx, void *vao)
{
    (void)ctx;
    (void)vao;
}

bool mglPendingDrawsReadBufferRange(GLMContext ctx, void *buffer,
                                    int64_t offset, int64_t size)
{
    (void)ctx;
    (void)buffer;
    (void)offset;
    (void)size;
    return false;
}

bool mglPendingDrawsWriteTexture(GLMContext ctx, void *texture)
{
    (void)ctx;
    (void)texture;
    return false;
}

bool mglBindNoFlushEnabled(void)
{
    return true;
}

bool mglSamplerSnapshotCanDeferParameter(GLMContext ctx, GLenum pname)
{
    if (!ctx) {
        return false;
    }
    switch (pname) {
        case GL_TEXTURE_MIN_FILTER:
        case GL_TEXTURE_MAG_FILTER:
        case GL_TEXTURE_WRAP_S:
        case GL_TEXTURE_WRAP_T:
        case GL_TEXTURE_WRAP_R:
        case GL_TEXTURE_MIN_LOD:
        case GL_TEXTURE_MAX_LOD:
        case GL_TEXTURE_COMPARE_MODE:
        case GL_TEXTURE_COMPARE_FUNC:
        case GL_TEXTURE_BORDER_COLOR:
        case GL_TEXTURE_MAX_ANISOTROPY:
            return true;
        default:
            return false;
    }
}

const char *mglDrawCommandTypeName(MGLDrawCommandType type)
{
    switch (type) {
        case MGL_CMD_DRAW_ARRAYS: return "draw_arrays";
        case MGL_CMD_DRAW_ELEMENTS: return "draw_elements";
        case MGL_CMD_DRAW_ARRAYS_INSTANCED: return "draw_arrays_instanced";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED: return "draw_elements_instanced";
        case MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX: return "draw_elements_base_vertex";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX: return "draw_elements_instanced_base_vertex";
        case MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE: return "draw_arrays_instanced_base_instance";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE: return "draw_elements_instanced_base_instance";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE: return "draw_elements_instanced_base_vertex_base_instance";
        default: return "draw_unknown";
    }
}

bool mglDrawCommandUsesElements(const MGLDrawCommand *cmd)
{
    if (!cmd) return false;
    switch (cmd->type) {
        case MGL_CMD_DRAW_ELEMENTS:
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED:
        case MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX:
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX:
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE:
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE:
            return true;
        default:
            return false;
    }
}
