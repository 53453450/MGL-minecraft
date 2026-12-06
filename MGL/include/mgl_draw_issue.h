/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

#ifndef MGL_DRAW_ISSUE_H
#define MGL_DRAW_ISSUE_H

#include "glcorearb.h"
#include "glm_context.h"
#include "mgl_draw_validate.h"

#include <stdbool.h>
#include <stdint.h>
#include "mgl_types_buffer.h"
#include "mgl_encode_context.h"
#include "mgl_render_api_lifecycle.h"


#ifdef __cplusplus
extern "C" {
#endif

/* Host utility ports (implemented in mgl_draw_host_util.c). */
void *mglDrawHostDevice(void *renderer);

typedef void (*MGLDrawErrorDispatcher)(GLMContext ctx, const char *where, GLenum err);
void mglDrawHostSetErrorDispatcher(MGLDrawErrorDispatcher fn);
void mglDrawHostReportError(GLMContext ctx, const char *where, GLenum err);

/* --- Merged from mgl_draw_support.h --- */
/* KHR_blend_equation_advanced equation index the current draw applies to
 * color output 0 (mglAdvancedBlendEquationIndex), or -1 when draw buffer 0
 * blends with a fixed-function equation or not at all. */
int mglDrawAdvancedBlendEquation(GLMContext ctx);

/* True when the current fragment program needs per-sample MS values. */
int mglDrawFragmentNeedsPerSampleMSValues(GLMContext ctx);

/* Shift the viewport by the current sample position so coverage, depth and
 * varyings evaluate at that location: SAMPLE_SHADING with min>0 when the FS
 * has no SampleID, and every post_depth_coverage draw. */
int mglDrawShouldOffsetViewportForSampleShading(GLMContext ctx);

/* The color attachment 0 of the bound FBO when it is an emulated-MS texture
 * (used by the per-sample draw loop), else NULL. */
Texture *mglDrawEmulatedMSColor0Texture(GLMContext ctx);

/* `att`'s texture when it is an emulated-MS texture, else NULL. */
Texture *mglDrawEmulatedMSAttachmentTexture(GLMContext ctx, FBOAttachment *att);

/* True when SAMPLE_MASK is enabled and clears any of the first `samples`
 * bits. */
int mglDrawSampleMaskExcludesSamples(GLMContext ctx, GLint samples);

/* --- Merged from mgl_draw_buffer.h --- */
#ifdef __OBJC__
#endif



/* The GL-side vocabulary for draw/read buffers, as small inline helpers: the
 * backend asks "which attachment is this?" and "is this the default buffer?"
 * without doing GL enum arithmetic of its own. */
static inline bool mglDrawBufferIsNone(uint32_t e) { return e == GL_NONE; }
static inline bool mglDrawBufferIsFrontAndBack(uint32_t e)
{
    return e == GL_FRONT_AND_BACK;
}
static inline uint32_t mglDrawBufferNoneEnum(void) { return GL_NONE; }
static inline uint32_t mglDrawBufferFrontEnum(void) { return GL_FRONT; }
static inline uint32_t mglDrawBufferColorAttachmentEnum(uint32_t index)
{
    return GL_COLOR_ATTACHMENT0 + index;
}
/* Index of a GL_COLOR_ATTACHMENTi enum; false when `e` is below the base. */
static inline bool mglDrawBufferColorAttachmentIndex(uint32_t e, uint32_t *index)
{
    if (e < GL_COLOR_ATTACHMENT0) {
        return false;
    }
    if (index) {
        *index = e - GL_COLOR_ATTACHMENT0;
    }
    return true;
}
/* Read buffer of the default framebuffer -> canonical slot: FRONT/BACK -> 0,
 * *LEFT -> 2, *RIGHT -> 3.  False for anything else. */
static inline bool mglDrawBufferDefaultSlot(uint32_t e, uint32_t *out)
{
    switch (e) {
        case GL_FRONT:
        case GL_BACK: *out = 0u; return true;
        case GL_FRONT_LEFT:
        case GL_BACK_LEFT:
        case GL_LEFT: *out = 2u; return true;
        case GL_FRONT_RIGHT:
        case GL_BACK_RIGHT:
        case GL_RIGHT: *out = 3u; return true;
        default: *out = 0u; return false;
    }
}
GLuint mglDefaultDrawBufferIndexForGL(GLenum drawBuffer);
GLsizei mglMetalDrawBufferCount(GLMContext drawCtx);
GLenum mglMetalDrawBufferAt(GLMContext drawCtx, GLuint slot);
bool mglMetalResolveFboDrawAttachmentIndex(GLMContext drawCtx,
                                           GLenum drawBuffer,
                                           GLuint *attachmentIndex);
GLuint mglMetalColorSlotForDrawBuffer(GLMContext drawCtx, GLuint drawBufferSlot);

/* --- Merged from mgl_ms_sample_loop.h --- */
/* Runs `draw_once(draw_ctx)` once per emulated sample plane.  Returns 1 when the
 * loop ran (the caller must not issue the plain draw), 0 when it did not apply. */
int mglRendererRunEmulatedMSSampleDrawLoopIfNeeded(
    void *renderer, GLMContext ctx, void (*draw_once)(void *), void *draw_ctx);

/* Binds the depth/stencil sample-plane copies and test state a
 * post_depth_coverage fragment program reads (1 also when the program needs
 * none); 0 when the active render encoder could not take them. */
int mglRendererBindPostDepthCoverageInputsValues(
    void *renderer, Program *fragment_program,
    const MGLRenderDepthStencilValues *ds, int target_gl_order);
int mglRendererBindPostDepthCoverageInputs(void *renderer, GLMContext ctx,
                                           Program *fragment_program);

/* Copies plane 0 to every other plane when per-sample draws did not fill them. */
void mglRendererBroadcastEmulatedMSSamplePlanesAfterDrawIfNeeded(void *renderer,
                                                                 GLMContext ctx);

#ifdef __cplusplus
}
#endif

#endif /* MGL_DRAW_ISSUE_H */
