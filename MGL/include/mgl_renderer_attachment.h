/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Narrow attachment→Texture lookup (ARCH-010 / Phase 5).
 * Prefer this over mgl_renderer_ports.h when only FBO attachment textures
 * are needed.
 */

#ifndef MGL_RENDERER_ATTACHMENT_H
#define MGL_RENDERER_ATTACHMENT_H

#include "glm_context.h"
#include "mgl_types_framebuffer.h"
#include "mgl_types_texture.h"
#include <stdint.h>
#include "glcorearb.h"


#ifdef __cplusplus
extern "C" {
#endif

Texture *mglRendererAttachmentTextureFor(GLMContext ctx, FBOAttachment *att);


/* --- Merged from mgl_rt_write_mark.h --- */
struct GLMContextRec_t;
typedef struct GLMContextRec_t *GLMContext;


void mglBatchRtMarkColorAttachmentWritten(void *renderer, GLMContext ctx,
                                          uint32_t attachment_index);
void mglBatchRtMarkCurrentFramebufferDrawAttachments(void *renderer,
                                                     GLMContext ctx);
void mglBatchRecordArrayDrawSubmitted(void *renderer, GLMContext ctx,
                                      GLenum mode, uint64_t vertex_count);
void mglBatchRecordElementDrawSubmitted(void *renderer, GLMContext ctx,
                                        GLenum mode, uint64_t index_count);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDERER_ATTACHMENT_H */
