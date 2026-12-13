/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Live MGLFrontendGlState accessors for backend/lowering TUs that must not name
 * active_state. C/D: always read/write the embedded ctx->state.
 */

#include "glm_context.h"
#include "mgl_render_pass_ops_shared.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_render_pass_public.h"
#include "mgl_pso_build_ops.h"

#include <string.h>

void mglContextMarkFeDirty(GLMContext ctx, uint32_t fe_dirty_mask)
{
    if (ctx) {
        mglFeMarkDirty(&ctx->state, fe_dirty_mask);
    }
}

TransformFeedback *mglContextTransformFeedback(GLMContext ctx)
{
    return ctx ? ctx->state.transform_feedback : NULL;
}

int mglContextRasterizerDiscardEnabled(GLMContext ctx)
{
    return (ctx && ctx->caps.rasterizer_discard) ? 1 : 0;
}

BufferBaseTarget *mglContextXFBBufferBinding(GLMContext ctx, unsigned index)
{
    if (!ctx || index >= MAX_BINDABLE_BUFFERS) {
        return NULL;
    }
    return &ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[index];
}

Framebuffer *mglContextFramebuffer(GLMContext ctx)
{
    return ctx ? ctx->state.framebuffer : NULL;
}

Framebuffer *mglContextReadFramebuffer(GLMContext ctx)
{
    return ctx ? ctx->state.readbuffer : NULL;
}

GLenum mglContextDrawBuffer(GLMContext ctx)
{
    return ctx ? ctx->state.draw_buffer : 0u;
}

GLenum mglContextReadBuffer(GLMContext ctx)
{
    return ctx ? ctx->state.read_buffer : 0u;
}

ImageUnit *mglContextImageUnit(GLMContext ctx, unsigned unit)
{
    if (!ctx || unit >= ctx->state.var.max_image_units) {
        return NULL;
    }
    return &ctx->state.image_units[unit];
}

GLuint mglContextMaxImageUnits(GLMContext ctx)
{
    return ctx ? ctx->state.var.max_image_units : 0u;
}

GLuint mglContextMaxColorAttachments(GLMContext ctx)
{
    return ctx ? ctx->state.max_color_attachments : 0u;
}

GLsizei mglContextDrawBufferCount(GLMContext ctx)
{
    return ctx ? ctx->state.draw_buffer_count : 0;
}

GLenum mglContextDrawBufferAt(GLMContext ctx, unsigned slot)
{
    if (!ctx || slot >= (unsigned)ctx->state.draw_buffer_count ||
        slot >= MAX_COLOR_ATTACHMENTS) {
        return 0u;
    }
    return ctx->state.draw_buffers[slot];
}

void mglContextFillRtWriteMarkView(GLMContext ctx, MGLRtWriteMarkView *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!ctx) {
        return;
    }
    const MGLFrontendGlState *st = &ctx->state;
    out->framebuffer = st->framebuffer;
    out->depth_test = ctx->caps.depth_test ? 1u : 0u;
    out->depth_writemask = st->var.depth_writemask ? 1u : 0u;
    out->stencil_test = ctx->caps.stencil_test ? 1u : 0u;
    out->stencil_writemask = st->var.stencil_writemask;
    out->stencil_back_writemask = st->var.stencil_back_writemask;
}
