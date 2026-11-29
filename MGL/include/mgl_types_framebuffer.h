/*
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * mgl_types_framebuffer.h
 * MGL
 *
 * Framebuffer / renderbuffer domain type definitions split from glm_context.h.
 */

#ifndef mgl_types_framebuffer_h
#define mgl_types_framebuffer_h

#include "mgl_types_texture.h"

#define DIRTY_FBO_BINDING   0x1
#define DIRTY_FBO_TEX      (DIRTY_FBO_BINDING << 1)

#define DIRTY_RENDBUF       0x1
#define DIRTY_RENDBUF_TEX   (DIRTY_RENDBUF << 1)

typedef struct Renderbuffer_t {
    GLuint dirty_bits;
    GLuint  name;
    GLboolean is_draw_buffer;
    Texture *tex;
    char *debug_label;  /* ObjectLabel, GL 4.6 §20.7; NULL = empty */
} Renderbuffer;

typedef struct FBOAttachment_t {
    GLuint dirty_bits;
    GLuint textarget;   // GL_RENDERBUFFER for renderbuffers
    GLuint texture;
    GLuint level;
    GLuint layer;
    GLboolean layered;
    GLbitfield clear_bitmask;
    /* Pending clear value, handed to Metal as MTLClearColor (double).  Kept
     * as double so 32-bit integer values from glClearBuffer{i,ui}v reach an
     * integer attachment exactly; a float rounds them (0x0F0F0F0F would
     * clear to 0x0F0F0F10). */
    GLdouble clear_color[4];
    union {
        Texture *tex;
        Renderbuffer *rbo;
    } buf;
} FBOAttachment;

typedef struct Framebuffer_t {
    GLuint dirty_bits;
    GLuint  name;
    GLbitfield color_attachment_bitfield;
    GLuint draw_buffer;
    GLsizei draw_buffer_count;
    GLenum draw_buffers[MAX_COLOR_ATTACHMENTS];
    GLuint read_buffer;
    FBOAttachment color_attachments[MAX_COLOR_ATTACHMENTS];
    FBOAttachment depth;
    FBOAttachment stencil;
    // Default framebuffer parameters (for FBOs with no attachments)
    GLint default_width;
    GLint default_height;
    GLint default_layers;
    GLint default_samples;
    GLboolean default_fixed_sample_locations;
    /* Incremented whenever FBO attachment configuration changes
     * (texture attach/detach, renderbuffer attach/detach, draw buffers
     * reconfiguration).  Used by currentRenderPassMatchesCurrentFramebuffer
     * as a cache key to skip the O(attachments) texture-by-texture
     * comparison when neither the FBO nor the render pass has changed.
     * Starts at 0 (bzero in newFramebuffer); 0 is a valid generation. */
    uint64_t fbo_attachment_generation;
    /* glInvalidateFramebuffer / glInvalidateNamedFramebufferData hints valid
     * while invalidated_epoch == ctx->tex_write_epoch. */
    uint32_t invalidated_color_mask;
    uint8_t  invalidated_depth;
    uint8_t  invalidated_stencil;
    uint64_t invalidated_epoch;
    char *debug_label;
} Framebuffer;

/* The framebuffer's attachment binding changed since the render pass last
 * looked (DIRTY_FBO_BINDING).  A predicate rather than the flag so the Metal
 * side need not know the dirty-bit layout. */
static inline int mglFramebufferBindingDirty(const Framebuffer *fbo)
{
    return fbo && (fbo->dirty_bits & DIRTY_FBO_BINDING) ? 1 : 0;
}

static inline void mglFramebufferClearBindingDirty(Framebuffer *fbo)
{
    if (fbo) {
        fbo->dirty_bits &= ~DIRTY_FBO_BINDING;
    }
}

/* Slices per GL layer when a layered attachment of the framebuffer is an
 * emulated multisample array (a fixed plane stride), else 1.  NULL = 1. */
#ifdef __cplusplus
extern "C" {
#endif
uint32_t mglFramebufferMultisampleLayerStride(const Framebuffer *fbo);
#ifdef __cplusplus
}
#endif

#endif /* mgl_types_framebuffer_h */
