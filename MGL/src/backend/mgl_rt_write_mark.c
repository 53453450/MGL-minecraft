/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_rt_write_mark.c — render-target write marking for draws and clears.
 */

#include "mgl_rt_write_mark.h"
#include "glm_context.h"
#include "mgl_draw_buffer.h"
#include "mgl_frame_activity.h"
#include "mgl_ports_batch_flush.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_command.h"
#include "mgl_renderer_attachment.h"
#include "mgl_texture_backend.h"
#include "mgl_trace_log.h"
#include "mgl_trace_strategy.h"

#include <limits.h>
#include <string.h>

extern void mglMarkTextureLevelRenderTargetWrittenImpl(Texture *tex,
                                                       GLuint level,
                                                       const char *caller,
                                                       int line);

static int mglRtAttachmentActive(uint32_t bitfield, uint32_t index)
{
    return index < MAX_COLOR_ATTACHMENTS && ((bitfield & (1u << index)) != 0u);
}

void mglBatchRtMarkColorAttachmentWritten(void *renderer, GLMContext ctx,
                                          uint32_t attachment_index)
{
    (void)renderer;
    Framebuffer *fbo =
        (ctx && ctx->active_state) ? ctx->active_state->framebuffer : NULL;
    if (!fbo || !mglRtAttachmentActive(fbo->color_attachment_bitfield,
                                       attachment_index)) {
        return;
    }
    FBOAttachment *attachment = &fbo->color_attachments[attachment_index];
    Texture *tex = mglRendererAttachmentTextureFor(ctx, attachment);
    mglMarkTextureLevelRenderTargetWrittenImpl(tex, attachment->level,
                                               __func__, __LINE__);
}

void mglBatchRtMarkCurrentFramebufferDrawAttachments(void *renderer,
                                                     GLMContext ctx)
{
    Framebuffer *fbo =
        (ctx && ctx->active_state) ? ctx->active_state->framebuffer : NULL;
    if (!fbo) {
        return;
    }
    uint8_t marked[MAX_COLOR_ATTACHMENTS];
    memset(marked, 0, sizeof(marked));

    const uint32_t draw_buffer_count = (uint32_t)mglMetalDrawBufferCount(ctx);
    for (uint32_t slot = 0u; slot < draw_buffer_count; slot++) {
        GLuint att = 0u;
        if (!mglMetalResolveFboDrawAttachmentIndex(
                ctx, mglMetalDrawBufferAt(ctx, slot), &att)) {
            continue;
        }
        mglBatchRtMarkColorAttachmentWritten(renderer, ctx, att);
        if (att < MAX_COLOR_ATTACHMENTS) {
            marked[att] = 1u;
        }
    }

    const MGLCommandState *cs =
        renderer ? mglRendererCommandStateFor(renderer) : NULL;
    void *rp_owner = cs ? cs->renderPassStateOwner : NULL;
    if (rp_owner) {
        for (uint32_t att = 0u; att < MAX_COLOR_ATTACHMENTS; att++) {
            if (marked[att] ||
                !mglRtAttachmentActive(fbo->color_attachment_bitfield, att)) {
                continue;
            }
            Texture *tex =
                mglRendererAttachmentTextureFor(ctx, &fbo->color_attachments[att]);
            void *mtl = (tex && mglTextureMtl(tex)) ? mglTextureMtl(tex) : NULL;
            if (!mtl) {
                continue;
            }
            for (GLuint slot = 0u; slot < MAX_COLOR_ATTACHMENTS; slot++) {
                MGLRenderPassAttachmentState att_state;
                memset(&att_state, 0, sizeof(att_state));
                if (mglRenderGetRenderPassAttachmentStateOwner(
                        rp_owner, MGL_RENDER_RENDER_PASS_ATTACHMENT_COLOR,
                        slot, &att_state) == 0 &&
                    att_state.texture == mtl) {
                    mglBatchRtMarkColorAttachmentWritten(renderer, ctx, att);
                    break;
                }
            }
        }
    }

    GLMState *state = ctx->active_state;
    Texture *depth = NULL;
    if (fbo->depth.texture && state->caps.depth_test &&
        state->var.depth_writemask) {
        depth = mglRendererAttachmentTextureFor(ctx, &fbo->depth);
        mglMarkTextureLevelRenderTargetWrittenImpl(depth, fbo->depth.level,
                                                   __func__, __LINE__);
    }
    if (fbo->stencil.texture && state->caps.stencil_test &&
        (state->var.stencil_writemask || state->var.stencil_back_writemask)) {
        Texture *stencil = mglRendererAttachmentTextureFor(ctx, &fbo->stencil);
        if (stencil != depth) {
            mglMarkTextureLevelRenderTargetWrittenImpl(
                stencil, fbo->stencil.level, __func__, __LINE__);
        }
    }
}

void mglBatchRecordArrayDrawSubmitted(void *renderer, GLMContext ctx,
                                      GLenum mode, uint64_t vertex_count)
{
    MGL_FRAME_STORE(g_mglLastDrawArraysSeconds, mglTraceNowSeconds());
    MGL_FRAME_STORE(g_mglLastDrawArraysProgram, mglCurrentRenderProgramKey(ctx));
    MGL_FRAME_STORE(g_mglLastDrawArraysMode, mode);
    MGL_FRAME_STORE(g_mglLastDrawArraysCount,
                    (vertex_count > (uint64_t)INT_MAX) ? INT_MAX
                                                       : (GLsizei)vertex_count);
    MGL_FRAME_INC(g_mglDrawArraysSinceSwap);
    MGL_FRAME_ADD(g_mglDrawArrayVerticesSinceSwap, vertex_count);
    mglBatchRtMarkCurrentFramebufferDrawAttachments(renderer, ctx);
}

void mglBatchRecordElementDrawSubmitted(void *renderer, GLMContext ctx,
                                        GLenum mode, uint64_t index_count)
{
    MGL_FRAME_STORE(g_mglLastDrawElementsSeconds, mglTraceNowSeconds());
    MGL_FRAME_STORE(g_mglLastDrawElementsProgram,
                    mglCurrentRenderProgramKey(ctx));
    MGL_FRAME_STORE(g_mglLastDrawElementsMode, mode);
    MGL_FRAME_STORE(g_mglLastDrawElementsCount,
                    (index_count > (uint64_t)INT_MAX) ? INT_MAX
                                                      : (GLsizei)index_count);
    MGL_FRAME_INC(g_mglDrawElementsSinceSwap);
    MGL_FRAME_ADD(g_mglDrawElementIndicesSinceSwap, index_count);
    mglBatchRtMarkCurrentFramebufferDrawAttachments(renderer, ctx);
}
