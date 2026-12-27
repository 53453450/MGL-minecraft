/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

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
 * framebuffers.c
 * MGL
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "mgl_env_flags.h"

#include "glm_context.h"
#include "mgl_ports_present.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_rt_sync.h"
#include "mgl_texture_compat.h"
#include "mgl_render_api_texture.h"  /* mglRenderTextureDropBacking */
#include "mgl_render_api_query.h"    /* mglRenderIsEmulatedMSColorTexture */
#include "mgl_texture_plan.h"        /* MGL_TEXTURE_MS_PLANE_STRIDE */
#include "mgl_render_api_engine.h"
#include "frontend/fe_validate.h"
#include "frontend/recorder.h"

static void mglFboFeErrorSink(void *user, uint32_t gl_error, const char *func)
{
    mglDispatchError((GLMContext)user, func, (GLenum)gl_error);
}
#include "draw_command.h"
#include "mgl_safety.h"
#include "mgl_pixel_format.h"
#include "pixel_utils.h"
#include "utils.h"

#define RENDBUF_STATE(_val_)    (ctx->state.renderbuffer)->_val_

#ifndef MGL_VERBOSE_FBO_LOGS
#define MGL_VERBOSE_FBO_LOGS 0
#endif

/* GL 4.6 §9.2.1: DEFAULT_LAYERS and DEFAULT_SAMPLES must not exceed
 * implementation limits. */
static GLboolean mglDefaultFramebufferParamValid(GLMContext ctx, GLenum pname,
                                                 GLint param)
{
    if (param < 0)
        return GL_FALSE;
    switch (pname) {
    case GL_FRAMEBUFFER_DEFAULT_LAYERS:
        return (GLuint)param <= (ctx->state.var).max_framebuffer_layers;
    case GL_FRAMEBUFFER_DEFAULT_SAMPLES:
        return (GLuint)param <= (ctx->state.var).max_framebuffer_samples;
    default:
        return GL_TRUE;
    }
}

extern GLuint textureIndexFromTarget(GLMContext ctx, GLenum target);
extern Texture *newTexObj(GLMContext ctx, GLenum target);
extern Texture *findTexture(GLMContext ctx, GLuint texture);
extern void invalidateTexture(GLMContext ctx, Texture *tex);
bool isCubeMapTarget(GLMContext ctx, GLuint textarget);
void mglNamedFramebufferDrawBuffers(GLMContext ctx, GLuint framebuffer, GLsizei n, const GLenum *bufs);
extern void mglClearBufferiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLint *value);
extern void mglClearBufferuiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLuint *value);
extern void mglClearBufferfv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLfloat *value);
extern void mglClearBufferfi(GLMContext ctx, GLenum buffer, GLint drawbuffer, GLfloat depth, GLint stencil);
#include "mgl_trace_log.h"
#include "mgl_readback_policy.h" /* mglRenderMSAAArrayLayerStride */
#include "mgl_frame_activity.h"  /* MGL_PERF_INC invalidate counter */

/* GLES defines this legacy completeness status; GL core headers do not. */
#ifndef GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS
#define GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS 0x8CD9
#endif
extern void mglBlitStencilShadow(GLMContext ctx,
                                 GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
                                 GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1);
extern void mglBlitDepthShadow(GLMContext ctx,
                               GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
                               GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1);
extern void mglBlitRGB10A2Shadow(GLMContext ctx,
                                 GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1,
                                 GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1);

static GLubyte mglClampClearComponentToByte(GLfloat value)
{
    if (value != value || value <= 0.0f) {
        return 0;
    }
    if (value >= 1.0f) {
        return 255;
    }
    return (GLubyte)lround((double)value * 255.0);
}

static GLuint mglTraceSafeFramebufferName(GLMContext ctx, Framebuffer *fbo)
{
    /* Trace-only helper: NULL means "no FBO bound", which is a legitimate
     * state, not corruption.  Live FBOs are hash-table members by
     * construction, so no kernel-backed readability probe is needed. */
    if (!ctx || !fbo) {
        return 0u;
    }
    return fbo->name;
}

static Texture *mglTraceAttachmentTexture(GLMContext ctx, FBOAttachment *att)
{
    if (!ctx || !att) {
        return NULL;
    }
    if (att->textarget == GL_RENDERBUFFER) {
        return (att->buf.rbo && att->buf.rbo->tex) ? att->buf.rbo->tex : NULL;
    }
    if (att->buf.tex) {
        return att->buf.tex;
    }
    if (att->texture != 0u) {
        return findTexture(ctx, att->texture);
    }
    return NULL;
}

static void mglTraceTextureInitSummary(Texture *tex,
                                       GLuint level,
                                       GLuint *ever,
                                       GLuint *full,
                                       GLuint *source)
{
    TextureLevel *tex_level = NULL;
    if (tex && tex->num_levels > 0u && tex->faces[0].levels && level < tex->num_levels) {
        tex_level = &tex->faces[0].levels[level];
    }
    if (ever) {
        *ever = tex_level ? (GLuint)tex_level->ever_written : 0u;
    }
    if (full) {
        *full = tex_level ? (GLuint)tex_level->has_initialized_data : 0u;
    }
    if (source) {
        *source = tex_level ? (GLuint)tex_level->last_init_source : 0u;
    }
}

static Texture *mglPendingClearAttachmentTexture(FBOAttachment *att)
{
    if (!att) {
        return NULL;
    }
    if (att->textarget == GL_RENDERBUFFER) {
        return (att->buf.rbo && att->buf.rbo->tex) ? att->buf.rbo->tex : NULL;
    }
    return att->buf.tex;
}

static GLboolean mglAttachmentChangeNeedsPendingClearFlush(FBOAttachment *att,
                                                           GLuint texture,
                                                           GLenum textarget,
                                                           GLint level,
                                                           GLint layer,
                                                           GLboolean layered)
{
    if (!att ||
        !(att->clear_bitmask & (GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) ||
        !mglPendingClearAttachmentTexture(att)) {
        return GL_FALSE;
    }

    return att->texture != texture ||
           att->textarget != textarget ||
           att->level != (GLuint)level ||
           att->layer != (GLuint)layer ||
           att->layered != layered;
}

static GLboolean mglFramebufferAttachmentFaceRange(
    const FBOAttachment *att,
    GLuint *first_face,
    GLuint *face_count)
{
    if (!att || !first_face || !face_count) {
        return GL_FALSE;
    }

    *first_face = 0u;
    *face_count = 1u;
    if (att->textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X &&
        att->textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) {
        *first_face = att->textarget - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
        return GL_TRUE;
    }

    if (att->textarget == GL_TEXTURE_CUBE_MAP) {
        if (att->layered) {
            *face_count = _CUBE_MAP_MAX_FACE;
            return GL_TRUE;
        }
        if (att->layer >= _CUBE_MAP_MAX_FACE) {
            *face_count = 0u;
            return GL_FALSE;
        }
        *first_face = att->layer;
    }

    return GL_TRUE;
}

static GLboolean mglEnsureTextureLevelStorage(TextureLevel *level, size_t required_size, size_t row_pitch)
{
    if (!level || required_size == 0u || row_pitch == 0u) {
        return GL_FALSE;
    }

    if (level->data && level->data_size >= required_size && level->pitch >= row_pitch) {
        return GL_TRUE;
    }

    void *storage = calloc(1u, required_size);
    if (!storage) {
        return GL_FALSE;
    }

    if (level->data) {
        free((void *)level->data);
    }

    level->data = (vm_address_t)storage;
    level->data_size = required_size;
    level->pitch = row_pitch;
    return GL_TRUE;
}

static GLboolean mglFlushPendingColorClearToTexture(GLMContext ctx, FBOAttachment *att, const char *reason)
{
    Texture *tex;
    TextureLevel *level;
    GLuint first_face;
    GLuint face_count;
    size_t row_bytes;
    size_t row_pitch;
    size_t required_size;
    uint32_t pixel_format;
    GLubyte r, g, b, a;
    GLubyte pixel[4];
    GLboolean bgra;

    GLbitfield pendingMask =
        att ? (att->clear_bitmask & (GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) : 0u;
    Texture *attachedTexture = mglPendingClearAttachmentTexture(att);
    if (!ctx || !att || pendingMask == 0u || !attachedTexture) {
        return GL_FALSE;
    }

    if (!(att->clear_bitmask & GL_COLOR_BUFFER_BIT)) {
        return GL_FALSE;
    }

    tex = attachedTexture;
    if (!mglFramebufferAttachmentFaceRange(att, &first_face, &face_count) ||
        att->level >= tex->mipmap_levels ||
        att->level >= tex->num_levels) {
        fprintf(stderr,
                "MGL WARNING: fbo.clear.flush skipped invalid target tex=%u firstFace=%u faceCount=%u level=%u mipLevels=%u reason=%s\n",
                tex->name,
                first_face,
                face_count,
                att->level,
                tex->mipmap_levels,
                reason ? reason : "unknown");
        return GL_FALSE;
    }

    for (GLuint face_offset = 0u; face_offset < face_count; ++face_offset) {
        GLuint face = first_face + face_offset;
        if (face >= _CUBE_MAP_MAX_FACE || !tex->faces[face].levels) {
            fprintf(stderr,
                    "MGL WARNING: fbo.clear.flush skipped missing face tex=%u face=%u level=%u reason=%s\n",
                    tex->name,
                    face,
                    att->level,
                    reason ? reason : "unknown");
            return GL_FALSE;
        }

        level = &tex->faces[face].levels[att->level];
        if (!level->complete || level->width == 0u || level->height == 0u) {
            fprintf(stderr,
                    "MGL WARNING: fbo.clear.flush skipped incomplete level tex=%u face=%u level=%u complete=%d size=%ux%u reason=%s\n",
                    tex->name,
                    face,
                    att->level,
                    level->complete,
                    level->width,
                    level->height,
                    reason ? reason : "unknown");
            return GL_FALSE;
        }

        row_bytes = (size_t)level->width * 4u;
        row_pitch = level->pitch >= row_bytes ? level->pitch : row_bytes;
        required_size = row_pitch * (size_t)level->height;
        if (!mglEnsureTextureLevelStorage(level, required_size, row_pitch)) {
            fprintf(stderr,
                    "MGL WARNING: fbo.clear.flush could not allocate tex=%u face=%u level=%u bytes=%zu reason=%s\n",
                    tex->name,
                    face,
                    att->level,
                    required_size,
                    reason ? reason : "unknown");
            return GL_FALSE;
        }
    }

    r = mglClampClearComponentToByte(att->clear_color[0]);
    g = mglClampClearComponentToByte(att->clear_color[1]);
    b = mglClampClearComponentToByte(att->clear_color[2]);
    a = mglClampClearComponentToByte(att->clear_color[3]);

    pixel_format = mtlFormatForGLInternalFormat(tex->internalformat);
    bgra = (pixel_format == MGLPixelFormatBGRA8Unorm ||
            pixel_format == MGLPixelFormatBGRA8Unorm_sRGB);

    pixel[0] = bgra ? b : r;
    pixel[1] = g;
    pixel[2] = bgra ? r : b;
    pixel[3] = a;

    for (GLuint face_offset = 0u; face_offset < face_count; ++face_offset) {
        GLuint face = first_face + face_offset;
        level = &tex->faces[face].levels[att->level];
        row_bytes = (size_t)level->width * 4u;
        row_pitch = level->pitch >= row_bytes ? level->pitch : row_bytes;
        required_size = row_pitch * (size_t)level->height;

        for (GLuint y = 0; y < level->height; y++) {
            GLubyte *row = (GLubyte *)level->data + ((size_t)y * level->pitch);
            for (GLuint x = 0; x < level->width; x++) {
                memcpy(row + ((size_t)x * 4u), pixel, sizeof(pixel));
            }
        }

        level->has_initialized_data = GL_TRUE;
        level->ever_written = GL_TRUE;
        level->suspicious_zero_upload = GL_FALSE;
        level->last_init_source = kTexMetalFill;
        level->last_upload_size = required_size;
        level->last_src_ptr = NULL;
        level->last_src_hash = 0ull;

        static unsigned s_flush_logs = 0u;
        if (s_flush_logs < 64u) {
            fprintf(stderr,
                    "MGL TRACE fbo.clear.flush tex=%u face=%u level=%u size=%ux%u rgba=(%.3f,%.3f,%.3f,%.3f) byteOrder=%s reason=%s\n",
                    tex->name,
                    face,
                    att->level,
                    level->width,
                    level->height,
                    att->clear_color[0],
                    att->clear_color[1],
                    att->clear_color[2],
                    att->clear_color[3],
                    bgra ? "BGRA" : "RGBA",
                    reason ? reason : "unknown");
            s_flush_logs++;
        }
    }

    tex->dirty_bits |= DIRTY_TEXTURE_DATA;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES | MGL_FE_DIRTY_FRAMEBUFFER);
    att->clear_bitmask &= ~GL_COLOR_BUFFER_BIT;

    return GL_TRUE;
}

#pragma mark renderbuffer logic

static Renderbuffer *newRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)malloc(sizeof(Renderbuffer));
    if (!ptr) {
        if (ctx)
            mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        fprintf(stderr, "MGL ERROR: failed to allocate renderbuffer %u\n", renderbuffer);
        return NULL;
    }

    bzero(ptr, sizeof(Renderbuffer));

    ptr->name = renderbuffer;

    return ptr;
}

static Renderbuffer *getRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)searchHashTable(&(ctx->objects.renderbuffer_table), renderbuffer);

    if (!ptr)
    {
        ptr = newRenderbuffer(ctx, renderbuffer);
        if (!ptr)
            return NULL;

        insertHashElement(&(ctx->objects.renderbuffer_table), renderbuffer, ptr);
    }

    return ptr;
}

static int isRenderBuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)searchHashTable(&(ctx->objects.renderbuffer_table), renderbuffer);

    if (ptr)
        return 1;

    return 0;
}

Renderbuffer *findRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)searchHashTable(&(ctx->objects.renderbuffer_table), renderbuffer);

    return ptr;
}

Framebuffer *currentFBOForType(GLMContext ctx, GLenum target)
{
    switch(target)
    {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
            return (ctx->state.framebuffer);
            break;

        case GL_READ_FRAMEBUFFER:
            return (ctx->state.readbuffer);
            break;

        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
    }
}

#pragma mark framebuffer logic
static Framebuffer *newFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)malloc(sizeof(Framebuffer));
    if (!ptr) {
        if (ctx)
            mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        fprintf(stderr, "MGL ERROR: failed to allocate framebuffer %u\n", framebuffer);
        return NULL;
    }

    bzero(ptr, sizeof(Framebuffer));

    ptr->name = framebuffer;
    ptr->draw_buffer = GL_COLOR_ATTACHMENT0;
    ptr->draw_buffer_count = 1;
    ptr->draw_buffers[0] = GL_COLOR_ATTACHMENT0;
    for (GLuint i = 1; i < MAX_COLOR_ATTACHMENTS; ++i) {
        ptr->draw_buffers[i] = GL_NONE;
    }
    ptr->read_buffer = GL_COLOR_ATTACHMENT0;

    return ptr;
}

static Framebuffer *getFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)searchHashTable(&(ctx->objects.framebuffer_table), framebuffer);

    if (!ptr)
    {
        ptr = newFramebuffer(ctx, framebuffer);
        if (!ptr)
            return NULL;

        insertHashElement(&(ctx->objects.framebuffer_table), framebuffer, ptr);
    }

    return ptr;
}

static int isFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)searchHashTable(&(ctx->objects.framebuffer_table), framebuffer);

    if (ptr)
        return 1;

    return 0;
}

Framebuffer *findFrameBuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)searchHashTable(&(ctx->objects.framebuffer_table), framebuffer);

    return ptr;
}

GLboolean mglFramebufferPrimaryColorSize(GLMContext ctx, Framebuffer *fbo, GLuint *outWidth, GLuint *outHeight)
{
    FBOAttachment *color0;
    Texture *tex;

    if (outWidth) {
        *outWidth = 0u;
    }
    if (outHeight) {
        *outHeight = 0u;
    }
    if (!ctx || !fbo || !outWidth || !outHeight) {
        return GL_FALSE;
    }

    if ((fbo->color_attachment_bitfield & 1u) == 0u) {
        return GL_FALSE;
    }

    color0 = &fbo->color_attachments[0];
    tex = NULL;
    if (color0->textarget == GL_RENDERBUFFER && color0->buf.rbo) {
        tex = color0->buf.rbo->tex;
    } else {
        tex = color0->buf.tex;
        if (!tex && color0->texture != 0u) {
            tex = findTexture(ctx, color0->texture);
        }
    }

    if (!tex || tex->width == 0u || tex->height == 0u) {
        return GL_FALSE;
    }

    *outWidth = tex->width;
    *outHeight = tex->height;
    return GL_TRUE;
}


static GLboolean mglFramebufferBufferIsColorAttachment(GLMContext ctx, GLenum buffer)
{
    return ctx &&
           buffer >= GL_COLOR_ATTACHMENT0 &&
           buffer < (GL_COLOR_ATTACHMENT0 + (ctx->state.max_color_attachments)) &&
           buffer < (GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS);
}

/* GL 4.6 tables 17.4 / 17.5 — default-FB color buffer tokens. */
static GLboolean mglIsDefaultFramebufferColorBuffer(GLenum buffer)
{
    switch (buffer) {
        case GL_NONE:
        case GL_FRONT_LEFT:
        case GL_FRONT_RIGHT:
        case GL_BACK_LEFT:
        case GL_BACK_RIGHT:
        case GL_FRONT:
        case GL_BACK:
        case GL_LEFT:
        case GL_RIGHT:
        case GL_FRONT_AND_BACK:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

/* DrawBuffers forbids these because each names multiple buffers (§17.4.1). */
static GLboolean mglIsDrawBuffersMultiBufferToken(GLenum buffer)
{
    return buffer == GL_FRONT || buffer == GL_LEFT || buffer == GL_RIGHT ||
           buffer == GL_FRONT_AND_BACK;
}

static GLuint mglFramebufferMaxDrawBuffers(GLMContext ctx)
{
    GLuint maxDrawBuffers = ctx ? (ctx->state.var).max_draw_buffers : 0u;
    if (maxDrawBuffers == 0u || maxDrawBuffers > MAX_COLOR_ATTACHMENTS) {
        maxDrawBuffers = MAX_COLOR_ATTACHMENTS;
    }
    return maxDrawBuffers;
}

static GLboolean mglFramebufferStatusTraceEnabled(void)
{
    static int initialized = 0;
    static GLboolean enabled = GL_FALSE;
    if (!initialized) {
        enabled = mgl_env_flag_enabled("MGL_TRACE_FBO_STATUS") ? GL_TRUE : GL_FALSE;
        initialized = 1;
    }
    return enabled;
}

static void mglFramebufferSetSingleDrawBuffer(GLMContext ctx, GLenum buffer)
{
    (ctx->state.draw_buffer) = buffer;
    (ctx->state.draw_buffer_count) = 1;
    (ctx->state.draw_buffers)[0] = buffer;
    for (GLuint i = 1; i < MAX_COLOR_ATTACHMENTS; ++i) {
        (ctx->state.draw_buffers)[i] = GL_NONE;
    }
}

static void mglFramebufferStoreCurrentDrawBuffer(GLMContext ctx, Framebuffer *fbo)
{
    if (!ctx) {
        return;
    }

    GLenum *drawBuffers = fbo ? fbo->draw_buffers : (ctx->state.default_draw_buffers);
    GLsizei *drawBufferCount = fbo ? &fbo->draw_buffer_count : &(ctx->state.default_draw_buffer_count);
    GLuint *drawBuffer = fbo ? &fbo->draw_buffer : &(ctx->state.default_draw_buffer);

    *drawBuffer = (ctx->state.draw_buffer);
    *drawBufferCount = (ctx->state.draw_buffer_count);
    for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; ++i) {
        drawBuffers[i] = (ctx->state.draw_buffers)[i];
    }
}

static void mglFramebufferStoreCurrentReadBuffer(GLMContext ctx, Framebuffer *fbo)
{
    if (!ctx) {
        return;
    }

    if (fbo) {
        fbo->read_buffer = (ctx->state.read_buffer);
    } else {
        (ctx->state.default_read_buffer) = (ctx->state.read_buffer);
    }
}

static void mglFramebufferLoadDrawBuffer(GLMContext ctx, Framebuffer *fbo)
{
    if (!ctx) {
        return;
    }

    const GLenum *drawBuffers = fbo ? fbo->draw_buffers : (ctx->state.default_draw_buffers);
    GLsizei drawBufferCount = fbo ? fbo->draw_buffer_count : (ctx->state.default_draw_buffer_count);
    GLenum drawBuffer = fbo ? fbo->draw_buffer : (ctx->state.default_draw_buffer);

    if (drawBufferCount <= 0 || drawBufferCount > (GLsizei)MAX_COLOR_ATTACHMENTS) {
        drawBufferCount = 1;
        drawBuffer = fbo ? GL_COLOR_ATTACHMENT0 : GL_FRONT;
    }

    (ctx->state.draw_buffer) = drawBuffer;
    (ctx->state.draw_buffer_count) = drawBufferCount;
    for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; ++i) {
        (ctx->state.draw_buffers)[i] = (i < (GLuint)drawBufferCount) ? drawBuffers[i] : GL_NONE;
    }
}

static void mglFramebufferLoadReadBuffer(GLMContext ctx, Framebuffer *fbo)
{
    if (!ctx) {
        return;
    }

    GLenum readBuffer = fbo ? fbo->read_buffer : (ctx->state.default_read_buffer);
    if (readBuffer == 0u) {
        readBuffer = fbo ? GL_COLOR_ATTACHMENT0 : GL_FRONT;
    }
    (ctx->state.read_buffer) = readBuffer;
}

static void mglFramebufferSyncBindingNames(GLMContext ctx)
{
    if (!ctx) {
        return;
    }

    (ctx->state.var).draw_framebuffer_binding =
        (ctx->state.framebuffer) ? (ctx->state.framebuffer)->name : 0u;
    (ctx->state.var).read_framebuffer_binding =
        (ctx->state.readbuffer) ? (ctx->state.readbuffer)->name : 0u;
}

static void mglFramebufferUseTemporaryDrawBinding(GLMContext ctx, Framebuffer *fbo)
{
    if (!ctx) {
        return;
    }

    (ctx->state.framebuffer) = fbo;
    mglFramebufferSyncBindingNames(ctx);
    mglFramebufferLoadDrawBuffer(ctx, fbo);
}

static void mglFramebufferUseTemporaryReadDrawBinding(GLMContext ctx,
                                                      Framebuffer *readFbo,
                                                      Framebuffer *drawFbo)
{
    if (!ctx) {
        return;
    }

    (ctx->state.readbuffer) = readFbo;
    (ctx->state.framebuffer) = drawFbo;
    mglFramebufferSyncBindingNames(ctx);
    mglFramebufferLoadReadBuffer(ctx, readFbo);
    mglFramebufferLoadDrawBuffer(ctx, drawFbo);
}


typedef struct MGLFramebufferBindingSnapshot_t {
    Framebuffer *draw_fbo;
    Framebuffer *read_fbo;
    GLuint draw_buffer;
    GLsizei draw_buffer_count;
    GLenum draw_buffers[MAX_COLOR_ATTACHMENTS];
    GLuint read_buffer;
} MGLFramebufferBindingSnapshot;

static void mglFramebufferCaptureBindingSnapshot(GLMContext ctx, MGLFramebufferBindingSnapshot *snapshot)
{
    if (!ctx || !snapshot) {
        return;
    }

    snapshot->draw_fbo = (ctx->state.framebuffer);
    snapshot->read_fbo = (ctx->state.readbuffer);
    snapshot->draw_buffer = (ctx->state.draw_buffer);
    snapshot->draw_buffer_count = (ctx->state.draw_buffer_count);
    snapshot->read_buffer = (ctx->state.read_buffer);
    for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; ++i) {
        snapshot->draw_buffers[i] = (ctx->state.draw_buffers)[i];
    }
}

static void mglFramebufferRestoreBindingSnapshot(GLMContext ctx, const MGLFramebufferBindingSnapshot *snapshot)
{
    if (!ctx || !snapshot) {
        return;
    }

    (ctx->state.framebuffer) = snapshot->draw_fbo;
    (ctx->state.readbuffer) = snapshot->read_fbo;
    mglFramebufferSyncBindingNames(ctx);
    (ctx->state.draw_buffer) = snapshot->draw_buffer;
    (ctx->state.draw_buffer_count) = snapshot->draw_buffer_count;
    (ctx->state.read_buffer) = snapshot->read_buffer;
    for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; ++i) {
        (ctx->state.draw_buffers)[i] = snapshot->draw_buffers[i];
    }
    if ((ctx->state.framebuffer)) {
        (ctx->state.framebuffer)->dirty_bits |= DIRTY_FBO_BINDING;
    }
    if ((ctx->state.readbuffer)) {
        (ctx->state.readbuffer)->dirty_bits |= DIRTY_FBO_BINDING;
    }
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER | MGL_FE_DIRTY_RENDER_STATE);
}

static void mglNormalizeDrawBufferForFramebufferBinding(GLMContext ctx, Framebuffer *fbo)
{
    GLboolean drawBufferIsColorAttachment =
        mglFramebufferBufferIsColorAttachment(ctx, (ctx->state.draw_buffer));

    if (fbo && !drawBufferIsColorAttachment && (ctx->state.draw_buffer) != GL_NONE) {
        mglFramebufferSetSingleDrawBuffer(ctx, GL_COLOR_ATTACHMENT0);
    } else if (!fbo && drawBufferIsColorAttachment) {
        mglFramebufferSetSingleDrawBuffer(ctx, GL_FRONT);
    }

    mglFramebufferStoreCurrentDrawBuffer(ctx, fbo);
}

static void mglNormalizeReadBufferForFramebufferBinding(GLMContext ctx, Framebuffer *fbo)
{
    GLboolean readBufferIsColorAttachment =
        mglFramebufferBufferIsColorAttachment(ctx, (ctx->state.read_buffer));

    if (fbo && !readBufferIsColorAttachment && (ctx->state.read_buffer) != GL_NONE) {
        (ctx->state.read_buffer) = GL_COLOR_ATTACHMENT0;
    } else if (!fbo && readBufferIsColorAttachment) {
        (ctx->state.read_buffer) = GL_FRONT;
    }

    mglFramebufferStoreCurrentReadBuffer(ctx, fbo);
}

#pragma mark Framebuffer calls
GLboolean mglIsFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    return isFramebuffer(ctx, framebuffer);
}

void mglGenFramebuffers(GLMContext ctx, GLsizei n, GLuint *framebuffers)
{
    if (!ctx)
        return;

    if (n < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (n == 0)
        return;

    if (!framebuffers) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    while(n--)
    {
        *framebuffers++ = getNewName(&(ctx->objects.framebuffer_table));
    }
}

void mglBindFramebuffer(GLMContext ctx, GLenum target, GLuint framebuffer)
{
    Framebuffer *ptr;
    Framebuffer *oldDrawFbo;
    Framebuffer *oldReadFbo;
    GLboolean drawTargetChanged = GL_FALSE;
    GLboolean readTargetChanged = GL_FALSE;

    if (!ctx)
        return;

    switch(target) {
        case GL_DRAW_FRAMEBUFFER:
        case GL_READ_FRAMEBUFFER:
        case GL_FRAMEBUFFER:
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    oldDrawFbo = (ctx->state.framebuffer);
    oldReadFbo = (ctx->state.readbuffer);

    if ((target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER) &&
        oldDrawFbo && framebuffer != oldDrawFbo->name) {
        mglDebugFboStatsOnDrawFramebufferChange(ctx, oldDrawFbo);
    }

    VertexArray *currentVAO = (ctx->state.vao);
    /* Table membership implies live memory (VAOs leave the table before
     * free), so no readability probe is needed on the hit path. */
    if (currentVAO &&
        (!mglObjectPointerLooksPlausible(currentVAO) ||
         !mglHashTableContainsData(&(ctx->objects.vao_table), currentVAO)))
    {
        fprintf(stderr, "MGL WARNING: VAO pointer polluted before BindFramebuffer: vao=%p not in sane VAO table, resetting\n",
                (void *)currentVAO);
        (ctx->state.vao) = NULL;
        (ctx->state.buffers)[_ELEMENT_ARRAY_BUFFER] = (ctx->state.default_vao_element_array_buffer);
        (ctx->state.var).element_array_buffer_binding =
            (ctx->state.default_vao_element_array_buffer) ? (ctx->state.default_vao_element_array_buffer)->name : 0;
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
        currentVAO = NULL;
    }
    else if (currentVAO && currentVAO->magic != MGL_VAO_MAGIC)
    {
        fprintf(stderr, "MGL WARNING: VAO pointer polluted before BindFramebuffer: vao=%p magic=0x%x, resetting\n",
                (void *)currentVAO,
                currentVAO->magic);
        (ctx->state.vao) = NULL;
        (ctx->state.buffers)[_ELEMENT_ARRAY_BUFFER] = (ctx->state.default_vao_element_array_buffer);
        (ctx->state.var).element_array_buffer_binding =
            (ctx->state.default_vao_element_array_buffer) ? (ctx->state.default_vao_element_array_buffer)->name : 0;
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    }

    if(framebuffer)
    {
        /* §9.2: the name must come from GenFramebuffers (core profile). */
        if (!mglHashTableNameIsKnown(&(ctx->objects.framebuffer_table), framebuffer)) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
        ptr = getFramebuffer(ctx, framebuffer);
        if (!ptr)
            return;
        if (MGL_VERBOSE_FBO_LOGS) {
            fprintf(stderr, "MGL: glBindFramebuffer target=%x fbo=%u ptr=%p\n", target, framebuffer, ptr);
        }
    }
    else
    {
        ptr = NULL;
        if (MGL_VERBOSE_FBO_LOGS) {
            fprintf(stderr, "MGL: glBindFramebuffer target=%x fbo=0 (default framebuffer)\n", target);
        }
    }

    switch(target) {
        case GL_DRAW_FRAMEBUFFER:
            mglFramebufferStoreCurrentDrawBuffer(ctx, oldDrawFbo);
            (ctx->state.framebuffer) = ptr;
            mglFramebufferSyncBindingNames(ctx);
            mglFramebufferLoadDrawBuffer(ctx, ptr);
            drawTargetChanged = GL_TRUE;
            break;

        case GL_READ_FRAMEBUFFER:
            mglFramebufferStoreCurrentReadBuffer(ctx, oldReadFbo);
            (ctx->state.readbuffer) = ptr;
            mglFramebufferSyncBindingNames(ctx);
            mglFramebufferLoadReadBuffer(ctx, ptr);
            readTargetChanged = GL_TRUE;
            break;

        case GL_FRAMEBUFFER:
            mglFramebufferStoreCurrentDrawBuffer(ctx, oldDrawFbo);
            mglFramebufferStoreCurrentReadBuffer(ctx, oldReadFbo);
            (ctx->state.framebuffer) = ptr;
            (ctx->state.readbuffer) = ptr;
            mglFramebufferSyncBindingNames(ctx);
            mglFramebufferLoadDrawBuffer(ctx, ptr);
            mglFramebufferLoadReadBuffer(ctx, ptr);
            drawTargetChanged = GL_TRUE;
            readTargetChanged = GL_TRUE;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    if (drawTargetChanged)
    {
        mglNormalizeDrawBufferForFramebufferBinding(ctx, ptr);
    }

    if (readTargetChanged)
    {
        mglNormalizeReadBufferForFramebufferBinding(ctx, ptr);
    }

    if (drawTargetChanged || readTargetChanged)
    {
        static uint64_t s_fbindTraceCount = 0;
        uint64_t hit = ++s_fbindTraceCount;
        FBOAttachment *color0 = ((ctx->state.framebuffer) &&
                                 ((ctx->state.framebuffer)->color_attachment_bitfield & 1u))
            ? &(ctx->state.framebuffer)->color_attachments[0]
            : NULL;
        FBOAttachment *depth = (ctx->state.framebuffer) ? &(ctx->state.framebuffer)->depth : NULL;
        Texture *color_tex = mglTraceAttachmentTexture(ctx, color0);
        Texture *depth_tex = mglTraceAttachmentTexture(ctx, depth);
        GLuint c_ever = 0u, c_full = 0u, c_source = 0u;
        GLuint d_ever = 0u, d_full = 0u, d_source = 0u;
        mglTraceTextureInitSummary(color_tex,
                                   color0 ? color0->level : 0u,
                                   &c_ever,
                                   &c_full,
                                   &c_source);
        mglTraceTextureInitSummary(depth_tex,
                                   depth ? depth->level : 0u,
                                   &d_ever,
                                   &d_full,
                                   &d_source);
        GLboolean small_box = (ctx->state.var).scissor_box[2] > 0 &&
                              (ctx->state.var).scissor_box[3] > 0 &&
                              (ctx->state.var).scissor_box[2] <= 128 &&
                              (ctx->state.var).scissor_box[3] <= 128;
        if (hit <= 256ull ||
            (hit % 512ull) == 0ull ||
            small_box ||
            (color_tex && color_tex->width <= 1024u && color_tex->height <= 1024u)) {
            mglTraceLogExternal("FBIND_GL hit=%llu target=0x%x new=%u oldDraw=%u oldRead=%u "
                                "drawChanged=%d readChanged=%d state(draw=%u read=%u drawBuf=0x%x readBuf=0x%x drawCount=%d pendingBatches=%u pendingCmds=%u dirty=0x%x) "
                                "color0(tex=%u target=0x%x level=%u ptr=%p size=%ux%u isRT=%d init=%u/%u/%u rtVer=%u sampledVer=%u clearMask=0x%x) "
                                "depth(tex=%u target=0x%x level=%u ptr=%p size=%ux%u isRT=%d init=%u/%u/%u rtVer=%u sampledVer=%u clearMask=0x%x) "
                                "viewport=%d,%d,%d,%d scissor(test=%d box=%d,%d,%d,%d)",
                                (unsigned long long)hit,
                                (unsigned)target,
                                (unsigned)framebuffer,
                                (unsigned)mglTraceSafeFramebufferName(ctx, oldDrawFbo),
                                (unsigned)mglTraceSafeFramebufferName(ctx, oldReadFbo),
                                drawTargetChanged ? 1 : 0,
                                readTargetChanged ? 1 : 0,
                                (unsigned)mglTraceSafeFramebufferName(ctx, (ctx->state.framebuffer)),
                                (unsigned)mglTraceSafeFramebufferName(ctx, (ctx->state.readbuffer)),
                                (unsigned)(ctx->state.draw_buffer),
                                (unsigned)(ctx->state.read_buffer),
                                (int)(ctx->state.draw_buffer_count),
                                0u,
                                0u,
                                0u,
                                color0 ? (unsigned)color0->texture : 0u,
                                color0 ? (unsigned)color0->textarget : 0u,
                                color0 ? (unsigned)color0->level : 0u,
                                color_tex,
                                color_tex ? (unsigned)color_tex->width : 0u,
                                color_tex ? (unsigned)color_tex->height : 0u,
                                color_tex ? (int)color_tex->is_render_target : 0,
                                (unsigned)c_ever,
                                (unsigned)c_full,
                                (unsigned)c_source,
                                color_tex ? (unsigned)mglRenderTextureWriteVersion(color_tex) : 0u,
                                0u,
                                color0 ? (unsigned)color0->clear_bitmask : 0u,
                                depth ? (unsigned)depth->texture : 0u,
                                depth ? (unsigned)depth->textarget : 0u,
                                depth ? (unsigned)depth->level : 0u,
                                depth_tex,
                                depth_tex ? (unsigned)depth_tex->width : 0u,
                                depth_tex ? (unsigned)depth_tex->height : 0u,
                                depth_tex ? (int)depth_tex->is_render_target : 0,
                                (unsigned)d_ever,
                                (unsigned)d_full,
                                (unsigned)d_source,
                                depth_tex ? (unsigned)mglRenderTextureWriteVersion(depth_tex) : 0u,
                                0u,
                                depth ? (unsigned)depth->clear_bitmask : 0u,
                                (int)(ctx->state.viewport)[0],
                                (int)(ctx->state.viewport)[1],
                                (int)(ctx->state.viewport)[2],
                                (int)(ctx->state.viewport)[3],
                                (ctx->caps).scissor_test ? 1 : 0,
                                (int)(ctx->state.var).scissor_box[0],
                                (int)(ctx->state.var).scissor_box[1],
                                (int)(ctx->state.var).scissor_box[2],
                                (int)(ctx->state.var).scissor_box[3]);
        }
    }
    
    if (drawTargetChanged)
    {
        if (ptr)
        {
            ptr->dirty_bits |= DIRTY_FBO_BINDING;
        }
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER | MGL_FE_DIRTY_RENDER_STATE | MGL_FE_DIRTY_PROGRAM | MGL_FE_DIRTY_RESOURCES);
        if (ptr != NULL) {
            mglContextSyncFeBlocks(ctx, 1u << 8 /* MGL_BLK_FRAMEBUFFER */);
        } else {
            ctx->fe_synced_fbo_has_drawable = false;
            ctx->fe_synced_def_fb_epoch = 0ull;
        }
    }
    /* T3-1: read-only target changes intentionally omit dirty bits.
     * Deferred encode / batch keys consume draw FBO only; readbuffer is for
     * ReadPixels and similar host paths that do not go through the deferred
     * encoder (see rendering.c comments on read vs draw). Marking DIRTY_FBO
     * here would force needless pass invalidation with no consumer today. */
}

void mglDeleteFramebuffers(GLMContext ctx, GLsizei n, const GLuint *framebuffers)
{
    mglFlushPendingDraws(ctx);
    mglFlushPendingFBOClears(ctx, NULL);

    for (GLsizei i = 0; i < n; i++)
    {
        if (framebuffers[i] == 0)
            continue;
            
        Framebuffer *fbo = findFrameBuffer(ctx, framebuffers[i]);
        if (!fbo)
            continue;

        // Unbind if currently bound; restore default draw/read buffer state.
        // Without Load*Buffer, read_buffer stays GL_COLOR_ATTACHMENT0 and
        // subsequent default-framebuffer ReadPixels returns zeros (CTS load-ms).
        if ((ctx->state.framebuffer) == fbo) {
            (ctx->state.framebuffer) = NULL;
            mglFramebufferLoadDrawBuffer(ctx, NULL);
        }
        if ((ctx->state.readbuffer) == fbo) {
            (ctx->state.readbuffer) = NULL;
            mglFramebufferLoadReadBuffer(ctx, NULL);
        }
        mglFramebufferSyncBindingNames(ctx);
            
        // Remove from hash table
        deleteHashElement(&(ctx->objects.framebuffer_table), framebuffers[i]);
        
        // Free the framebuffer
        free(fbo->debug_label);
        free(fbo);
    }
    
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
    if ((ctx->state.framebuffer) != NULL) {
        mglContextSyncFeBlocks(ctx, 1u << 8 /* MGL_BLK_FRAMEBUFFER */);
    } else {
        ctx->fe_synced_fbo_has_drawable = false;
        ctx->fe_synced_def_fb_epoch = 0ull;
    }
}

static GLboolean mglRenderbufferInternalFormatRenderable(GLint internalformat)
{
    if (mglIsColorRenderableInternalFormat(internalformat)) {
        return GL_TRUE;
    }

    /* Legacy sized formats: not required CR in Table 8.12 for texture
     * attachments, but RenderbufferStorage + CopyImage CTS (and common
     * drivers) accept them.  Metal already maps these in
     * mtlFormatForGLInternalFormat.  RGB9_E5 stays non-CR for texture FBO
     * attachments (Table 8.11) but EXT_texture_shared_exponent CTS expects
     * RenderbufferStorage to accept it. */
    switch (internalformat) {
    case GL_R3_G3_B2:
    case GL_RGB4:
    case GL_RGB5:
    case GL_RGB8:
    case GL_RGB10:
    case GL_RGB12:
    case GL_RGBA2:
    case GL_RGBA12:
    case GL_RGB9_E5:
    case GL_DEPTH_STENCIL:
        return GL_TRUE;
    default:
        break;
    }

    return bitcountForInternalFormat(internalformat, GL_DEPTH) > 0 ||
           bitcountForInternalFormat(internalformat, GL_STENCIL) > 0;
}

static Texture *mglFramebufferAttachmentTextureObject(GLMContext ctx, FBOAttachment *att)
{
    if (!ctx || !att || att->texture == 0u) {
        return NULL;
    }

    if (att->textarget == GL_RENDERBUFFER) {
        return (att->buf.rbo != NULL) ? att->buf.rbo->tex : NULL;
    }

    if (!att->buf.tex) {
        att->buf.tex = findTexture(ctx, att->texture);
    }
    return att->buf.tex;
}

static GLboolean mglFramebufferAttachmentLayerHasStorage(const Texture *tex,
                                                         const FBOAttachment *att,
                                                         const TextureLevel *level)
{
    if (!tex || !att || !level || att->layered || att->textarget == GL_RENDERBUFFER) {
        return GL_TRUE;
    }

    switch (tex->target) {
        case GL_TEXTURE_1D_ARRAY:
            return att->layer < level->height;
        case GL_TEXTURE_3D:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            return att->layer < level->depth;
        default:
            return GL_TRUE;
    }
}

static GLboolean mglFramebufferAttachmentHasStorage(GLMContext ctx, FBOAttachment *att)
{
    Texture *tex = mglFramebufferAttachmentTextureObject(ctx, att);
    GLuint first_face = 0u;
    GLuint face_count = 0u;
    GLuint reference_width = 0u;
    GLuint reference_height = 0u;

    if (!tex ||
        !mglFramebufferAttachmentFaceRange(att, &first_face, &face_count) ||
        att->level >= tex->mipmap_levels ||
        att->level >= tex->num_levels) {
        return GL_FALSE;
    }

    for (GLuint face_offset = 0u; face_offset < face_count; ++face_offset) {
        GLuint face = first_face + face_offset;
        if (face >= _CUBE_MAP_MAX_FACE || !tex->faces[face].levels) {
            return GL_FALSE;
        }
        TextureLevel *level = &tex->faces[face].levels[att->level];
        if (!level->complete ||
            level->width == 0u ||
            level->height == 0u ||
            level->depth == 0u ||
            !mglFramebufferAttachmentLayerHasStorage(tex, att, level)) {
            return GL_FALSE;
        }

        if (face_count > 1u) {
            if (level->width != level->height) {
                return GL_FALSE;
            }
            if (face_offset == 0u) {
                reference_width = level->width;
                reference_height = level->height;
            } else if (level->width != reference_width ||
                       level->height != reference_height) {
                return GL_FALSE;
            }
        }
    }

    return GL_TRUE;
}

/* Returns the GL internalformat of the texture level backing `att`, or 0 if
 * the attachment has no backing texture.  Used for renderability checks. */
static GLint mglFramebufferAttachmentInternalFormat(GLMContext ctx, FBOAttachment *att)
{
    Texture *tex = mglFramebufferAttachmentTextureObject(ctx, att);

    if (!tex || !mglFramebufferAttachmentHasStorage(ctx, att)) {
        return 0;
    }

    return (GLint)tex->internalformat;
}

static GLboolean mglFramebufferHasAnyAttachment(Framebuffer *fbo)
{
    if (!fbo) {
        return GL_FALSE;
    }

    if (fbo->color_attachment_bitfield != 0u ||
        fbo->depth.texture != 0u ||
        fbo->stencil.texture != 0u) {
        return GL_TRUE;
    }

    return GL_FALSE;
}

#ifndef MGL_GL_CORE
static GLboolean mglFramebufferDrawBufferReferencesMissingAttachment(GLMContext ctx, Framebuffer *fbo)
{
    if (!ctx || !fbo) {
        return GL_FALSE;
    }

    GLsizei count = fbo->draw_buffer_count;
    if (count < 0 || count > (GLsizei)MAX_COLOR_ATTACHMENTS) {
        return GL_TRUE;
    }

    for (GLsizei i = 0; i < count; ++i) {
        GLenum draw_buffer = fbo->draw_buffers[i];
        if (draw_buffer == GL_NONE) {
            continue;
        }
        if (!mglFramebufferBufferIsColorAttachment(ctx, draw_buffer)) {
            return GL_TRUE;
        }

        GLuint attachment_index = (GLuint)(draw_buffer - GL_COLOR_ATTACHMENT0);
        if (((fbo->color_attachment_bitfield >> attachment_index) & 1u) == 0u) {
            return GL_TRUE;
        }
    }

    return GL_FALSE;
}

static GLboolean mglFramebufferReadBufferReferencesMissingAttachment(GLMContext ctx, Framebuffer *fbo)
{
    if (!ctx || !fbo || fbo->read_buffer == GL_NONE) {
        return GL_FALSE;
    }
    if (!mglFramebufferBufferIsColorAttachment(ctx, (GLenum)fbo->read_buffer)) {
        return GL_TRUE;
    }

    GLuint attachment_index = (GLuint)(fbo->read_buffer - GL_COLOR_ATTACHMENT0);
    return ((fbo->color_attachment_bitfield >> attachment_index) & 1u) == 0u;
}
#endif

/* Returns the sample count of the backing texture for an attachment, or 0
 * for single-sample.  Used for GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE. */
static GLuint mglFramebufferAttachmentSamples(GLMContext ctx, FBOAttachment *att)
{
    Texture *tex = mglFramebufferAttachmentTextureObject(ctx, att);
    return tex ? tex->samples : 0u;
}

static GLuint mglRenderbufferStorageSamples(GLMContext ctx, GLsizei samples)
{
    GLuint sample_count = samples > 0 ? (GLuint)samples : 0u;
    GLuint sample_limit = MGL_GL_MIN_SAMPLES;

    if (ctx) {
        GLuint fb_limit = (ctx->state.var).max_framebuffer_samples;
        GLuint render_limit = (ctx->state.var).max_samples;
        if (fb_limit == 0u) fb_limit = sample_limit;
        if (render_limit == 0u) render_limit = sample_limit;
        sample_limit = fb_limit < render_limit ? fb_limit : render_limit;
        if (sample_limit == 0u) sample_limit = 1u;
    }

    return sample_count > sample_limit ? sample_limit : sample_count;
}

static GLenum mglRenderbufferStorageValidationError(GLMContext ctx, GLsizei samples, GLenum internalformat)
{
    if (!mglRenderbufferInternalFormatRenderable((GLint)internalformat)) {
        return GL_INVALID_ENUM;
    }

    if (samples > 0 && ctx) {
        GLuint max_samples = (ctx->state.var).max_samples ? (ctx->state.var).max_samples : MGL_GL_MIN_SAMPLES;
        if ((GLuint)samples > max_samples) {
            return GL_INVALID_OPERATION;
        }

        if (mglInternalFormatIsInteger((GLint)internalformat)) {
            GLuint max_integer_samples = (ctx->state.var).max_integer_samples ? (ctx->state.var).max_integer_samples : max_samples;
            if ((GLuint)samples > max_integer_samples) {
                return GL_INVALID_OPERATION;
            }
        }
    }

    return GL_NO_ERROR;
}

static GLenum mglFramebufferStatusReturn(GLMContext ctx,
                                         Framebuffer *fbo,
                                         GLenum status,
                                         const char *reason,
                                         GLuint attachment_index,
                                         FBOAttachment *att)
{
    if (mglFramebufferStatusTraceEnabled()) {
        Texture *tex = att ? mglFramebufferAttachmentTextureObject(ctx, att) : NULL;
        TextureLevel *level = NULL;
        if (tex && tex->faces[0].levels && att && att->level < tex->num_levels) {
            level = &tex->faces[0].levels[att->level];
        }
        fprintf(stderr,
                "MGL TRACE FBO_STATUS fbo=%u status=0x%x reason=%s attachment=%u bitfield=0x%x draw=0x%x drawCount=%d read=0x%x attTex=%u textarget=0x%x level=%u rbo=%p tex=%p ifmt=0x%x texLevels=%u mipLevels=%u complete=%d size=%ux%ux%u samples=%u\n",
                fbo ? fbo->name : 0u,
                status,
                reason ? reason : "",
                attachment_index,
                fbo ? fbo->color_attachment_bitfield : 0u,
                fbo ? fbo->draw_buffer : 0u,
                fbo ? (int)fbo->draw_buffer_count : 0,
                fbo ? fbo->read_buffer : 0u,
                att ? att->texture : 0u,
                att ? att->textarget : 0u,
                att ? att->level : 0u,
                att ? (void *)att->buf.rbo : NULL,
                tex,
                tex ? tex->internalformat : 0u,
                tex ? tex->num_levels : 0u,
                tex ? tex->mipmap_levels : 0u,
                level ? (int)level->complete : -1,
                level ? level->width : 0u,
                level ? level->height : 0u,
                level ? level->depth : 0u,
                tex ? tex->samples : 0u);
    }
    return status;
}

#ifdef MGL_GL_CORE
static GLboolean mglFramebufferAttachmentIsPopulated(FBOAttachment *att)
{
    return att && att->texture != 0u;
}

static GLenum mglFramebufferAttachmentLayerTargetClass(const FBOAttachment *att)
{
    if (!att || att->textarget == GL_RENDERBUFFER) {
        return GL_NONE;
    }
    switch (att->textarget) {
        case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
            return GL_TEXTURE_CUBE_MAP;
        default:
            return att->textarget;
    }
}

static GLboolean mglFramebufferHasLayerTargetMismatch(Framebuffer *fbo)
{
    GLboolean any_layered = GL_FALSE;
    GLboolean any_non_layered = GL_FALSE;
    GLboolean non_layered_3d = GL_FALSE;
    GLboolean non_layered_other_texture = GL_FALSE;
    GLenum layered_target = GL_NONE;

    if (!fbo) {
        return GL_FALSE;
    }

    FBOAttachment *attachments[MAX_COLOR_ATTACHMENTS + 2];
    for (GLuint i = 0u; i < MAX_COLOR_ATTACHMENTS; ++i) {
        attachments[i] = ((fbo->color_attachment_bitfield >> i) & 1u)
            ? &fbo->color_attachments[i] : NULL;
    }
    attachments[MAX_COLOR_ATTACHMENTS] = &fbo->depth;
    attachments[MAX_COLOR_ATTACHMENTS + 1] = &fbo->stencil;

    for (GLuint i = 0u; i < MAX_COLOR_ATTACHMENTS + 2u; ++i) {
        FBOAttachment *att = attachments[i];
        if (!mglFramebufferAttachmentIsPopulated(att)) {
            continue;
        }
        GLenum target = mglFramebufferAttachmentLayerTargetClass(att);
        if (att->layered) {
            any_layered = GL_TRUE;
            if (target != GL_NONE) {
                if (layered_target == GL_NONE) {
                    layered_target = target;
                } else if (target != layered_target) {
                    return GL_TRUE;
                }
            }
        } else {
            any_non_layered = GL_TRUE;
            if (target == GL_TEXTURE_3D) {
                non_layered_3d = GL_TRUE;
            } else if (target != GL_NONE) {
                non_layered_other_texture = GL_TRUE;
            }
        }
    }

    return (any_layered && any_non_layered) ||
           (non_layered_3d && non_layered_other_texture);
}
#else
/* Returns the (width, height) of the backing texture for an attachment, or
 * (0,0) if the attachment has no backing storage.  Used for the GLES
 * GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS check. */
static void mglFramebufferAttachmentDimensions(GLMContext ctx, FBOAttachment *att,
                                               GLuint *out_w, GLuint *out_h)
{
    *out_w = 0u;
    *out_h = 0u;
    Texture *tex = mglFramebufferAttachmentTextureObject(ctx, att);
    if (!tex) {
        return;
    }

    GLuint face = 0u;
    GLuint face_count = 0u;
    if (!mglFramebufferAttachmentFaceRange(att, &face, &face_count)) return;
    if (face >= _CUBE_MAP_MAX_FACE ||
        !tex->faces[face].levels ||
        att->level >= tex->mipmap_levels ||
        att->level >= tex->num_levels) {
        return;
    }

    TextureLevel *level = &tex->faces[face].levels[att->level];
    *out_w = level->width;
    *out_h = level->height;
}
#endif

static GLenum mglCheckFramebufferStatusForObject(GLMContext ctx, Framebuffer *fbo)
{
    if (!fbo) {
        return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_COMPLETE, "default", 0u, NULL);
    }

    if (fbo == (ctx->state.framebuffer)) {
        fbo->draw_buffer = (ctx->state.draw_buffer);
        fbo->draw_buffer_count = (ctx->state.draw_buffer_count);
        for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
            fbo->draw_buffers[i] = (ctx->state.draw_buffers)[i];
        }
    }
    if (fbo == (ctx->state.readbuffer)) {
        fbo->read_buffer = (ctx->state.read_buffer);
    }

    if (!mglFramebufferHasAnyAttachment(fbo)) {
        if (fbo->default_width > 0 && fbo->default_height > 0) {
            return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_COMPLETE, "no-attachments-default-size", 0u, NULL);
        }
        return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT, "missing-attachment", 0u, NULL);
    }

    for (GLuint i = 0; i < (ctx->state.max_color_attachments) && i < MAX_COLOR_ATTACHMENTS; ++i) {
        if (((fbo->color_attachment_bitfield >> i) & 1u) == 0u) {
            continue;
        }
        if (!mglFramebufferAttachmentHasStorage(ctx, &fbo->color_attachments[i])) {
            return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT, "color-no-storage", i, &fbo->color_attachments[i]);
        }
        /* Color attachments must use a color-renderable internal format
         * (GL 4.6 §9.4.1).  Non-CR → INCOMPLETE_ATTACHMENT.
         *
         * Multisample + non-CR is also an implementation-dependent
         * restriction (§9.4.2 FRAMEBUFFER_UNSUPPORTED).  Prefer
         * UNSUPPORTED for samples>1 so clients that probe MS renderability
         * (including CTS texture_swizzle fillMSTexture, which only soft-
         * fails on UNSUPPORTED) can skip the combo without treating a
         * non-CR format as "supported but incomplete". */
        GLint ifmt = mglFramebufferAttachmentInternalFormat(ctx, &fbo->color_attachments[i]);
        Texture *tex = mglFramebufferAttachmentTextureObject(ctx, &fbo->color_attachments[i]);
        {
            GLboolean color_ok =
                (fbo->color_attachments[i].textarget == GL_RENDERBUFFER)
                    ? mglRenderbufferInternalFormatRenderable(ifmt)
                    : mglIsColorRenderableInternalFormat(ifmt);
            if (ifmt != 0 && !color_ok) {
                if (tex && tex->samples > 1u) {
                    return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_UNSUPPORTED, "color-not-renderable-ms", i, &fbo->color_attachments[i]);
                }
                return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT, "color-not-renderable", i, &fbo->color_attachments[i]);
            }
        }
        /* SNORM / RGB16 / RGB16F stay CR as MSAA: Metal accepts *Snorm and
         * RGBA16{Float,Unorm} multisample render targets on this device. */
    }

    if (fbo->depth.texture != 0u &&
        !mglFramebufferAttachmentHasStorage(ctx, &fbo->depth)) {
        return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT, "depth-no-storage", 0u, &fbo->depth);
    }

    if (fbo->stencil.texture != 0u &&
        !mglFramebufferAttachmentHasStorage(ctx, &fbo->stencil)) {
        return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT, "stencil-no-storage", 0u, &fbo->stencil);
    }

#ifdef MGL_GL_CORE
    if (mglFramebufferHasLayerTargetMismatch(fbo)) {
        return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS, "layer-target-mismatch", 0u, NULL);
    }
#else
    if (mglFramebufferDrawBufferReferencesMissingAttachment(ctx, fbo)) {
        return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_DRAW_BUFFER, "draw-buffer-missing", 0u, NULL);
    }

    if (mglFramebufferReadBufferReferencesMissingAttachment(ctx, fbo)) {
        return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_READ_BUFFER, "read-buffer-missing", 0u, NULL);
    }

    /* GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS: all attached images must have
     * the same width and height. */
    {
        GLuint ref_w = 0u, ref_h = 0u;
        GLboolean have_ref = GL_FALSE;
        for (GLuint i = 0u; i < MAX_COLOR_ATTACHMENTS; ++i) {
            if (((fbo->color_attachment_bitfield >> i) & 1u) == 0u) continue;
            GLuint w = 0u, h = 0u;
            mglFramebufferAttachmentDimensions(ctx, &fbo->color_attachments[i], &w, &h);
            if (w == 0u || h == 0u) continue;
            if (!have_ref) { ref_w = w; ref_h = h; have_ref = GL_TRUE; }
            else if (w != ref_w || h != ref_h) {
                return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS, "dimension-mismatch-color", i, &fbo->color_attachments[i]);
            }
        }
        if (fbo->depth.texture != 0u) {
            GLuint w = 0u, h = 0u;
            mglFramebufferAttachmentDimensions(ctx, &fbo->depth, &w, &h);
            if (w != 0u && h != 0u && have_ref && (w != ref_w || h != ref_h)) {
                return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS, "dimension-mismatch-depth", 0u, &fbo->depth);
            }
        }
        if (fbo->stencil.texture != 0u) {
            GLuint w = 0u, h = 0u;
            mglFramebufferAttachmentDimensions(ctx, &fbo->stencil, &w, &h);
            if (w != 0u && h != 0u && have_ref && (w != ref_w || h != ref_h)) {
                return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS, "dimension-mismatch-stencil", 0u, &fbo->stencil);
            }
        }
    }
#endif

    /* GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE: all attached images must have
     * the same sample count. */
    {
        GLuint ref_samples = 0u;
        GLboolean have_ref = GL_FALSE;
        for (GLuint i = 0u; i < MAX_COLOR_ATTACHMENTS; ++i) {
            if (((fbo->color_attachment_bitfield >> i) & 1u) == 0u) continue;
            GLuint s = mglFramebufferAttachmentSamples(ctx, &fbo->color_attachments[i]);
            if (!have_ref) { ref_samples = s; have_ref = GL_TRUE; }
            else if (s != ref_samples) {
                return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE, "sample-mismatch-color", i, &fbo->color_attachments[i]);
            }
        }
        if (fbo->depth.texture != 0u) {
            GLuint s = mglFramebufferAttachmentSamples(ctx, &fbo->depth);
            if (have_ref && s != ref_samples) {
                return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE, "sample-mismatch-depth", 0u, &fbo->depth);
            }
        }
        if (fbo->stencil.texture != 0u) {
            GLuint s = mglFramebufferAttachmentSamples(ctx, &fbo->stencil);
            if (have_ref && s != ref_samples) {
                return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE, "sample-mismatch-stencil", 0u, &fbo->stencil);
            }
        }
    }

    /* GL 4.6 §9.4.3: depth and stencil may be different images, but
     * implementations need not support that combination. Metal rejects a
     * packed depth-stencil texture as only one of the two attachments when
     * the other attachment is a different image. */
    if (fbo->depth.texture != 0u && fbo->stencil.texture != 0u &&
        (fbo->depth.texture != fbo->stencil.texture ||
         fbo->depth.textarget != fbo->stencil.textarget ||
         fbo->depth.level != fbo->stencil.level ||
         fbo->depth.layer != fbo->stencil.layer)) {
        GLint depth_fmt = mglFramebufferAttachmentInternalFormat(ctx, &fbo->depth);
        GLint stencil_fmt = mglFramebufferAttachmentInternalFormat(ctx, &fbo->stencil);
        if (mglInternalFormatIsCombinedDepthStencil(depth_fmt) ||
            mglInternalFormatIsCombinedDepthStencil(stencil_fmt)) {
            return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_UNSUPPORTED,
                                              "packed-ds-mixed-images", 0u, NULL);
        }
    }

    return mglFramebufferStatusReturn(ctx, fbo, GL_FRAMEBUFFER_COMPLETE, "complete", 0u, NULL);
}

GLenum  mglCheckFramebufferStatus(GLMContext ctx, GLenum target)
{
    Framebuffer *fbo = NULL;

    switch (target) {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
            fbo = (ctx->state.framebuffer);
            break;

        case GL_READ_FRAMEBUFFER:
            fbo = (ctx->state.readbuffer);
            break;

        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, 0);
    }

    return mglCheckFramebufferStatusForObject(ctx, fbo);
}

#pragma mark Renderbuffer calls
GLboolean mglIsRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    return isRenderBuffer(ctx, renderbuffer);
}

void mglGenRenderbuffers(GLMContext ctx, GLsizei n, GLuint *renderbuffers)
{
    if (!ctx)
        return;

    if (n < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (n == 0)
        return;

    if (!renderbuffers) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    while(n--)
    {
        *renderbuffers++ = getNewName(&(ctx->objects.renderbuffer_table));
    }
}

void mglBindRenderbuffer(GLMContext ctx, GLenum target, GLuint renderbuffer)
{
    Renderbuffer    *ptr;
    GLuint index;

    if (target != GL_RENDERBUFFER) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    if (renderbuffer)
    {
        ptr = getRenderbuffer(ctx, renderbuffer);
        if (!ptr)
            return;
    }
    else
    {
        ptr = NULL;
    }

    index = textureIndexFromTarget(ctx, target);
    if (index == _MAX_TEXTURE_TYPES)
    {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    (ctx->state.renderbuffer) = ptr;
    // no dirty state
}

/* Detach a deleted renderbuffer from every FBO attachment that still holds a
 * raw Renderbuffer*.  GL 4.6 §9.2.7 requires this for currently-bound FBOs
 * (as if FramebufferRenderbuffer(..., 0)); clearing unbound FBOs as well
 * matches DeleteTextures and prevents use-after-free on later attachment
 * walks (buf.rbo->tex).  Must run before free(rbo). */
static void mglDetachRenderbufferFromFramebuffers(GLuint name, void *data, void *user)
{
    (void)name;
    Framebuffer *fbo = (Framebuffer *)data;
    Renderbuffer *deleted = (Renderbuffer *)user;
    GLboolean changed = GL_FALSE;

    if (!fbo || !deleted) {
        return;
    }

    for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
        FBOAttachment *att = &fbo->color_attachments[i];
        if (att->textarget == GL_RENDERBUFFER && att->buf.rbo == deleted) {
            att->buf.rbo = NULL;
            att->texture = 0u;
            att->textarget = 0u;
            fbo->color_attachment_bitfield &= ~(0x1u << i);
            changed = GL_TRUE;
        }
    }
    if (fbo->depth.textarget == GL_RENDERBUFFER && fbo->depth.buf.rbo == deleted) {
        fbo->depth.buf.rbo = NULL;
        fbo->depth.texture = 0u;
        fbo->depth.textarget = 0u;
        changed = GL_TRUE;
    }
    if (fbo->stencil.textarget == GL_RENDERBUFFER && fbo->stencil.buf.rbo == deleted) {
        fbo->stencil.buf.rbo = NULL;
        fbo->stencil.texture = 0u;
        fbo->stencil.textarget = 0u;
        changed = GL_TRUE;
    }

    if (changed) {
        fbo->dirty_bits |= DIRTY_FBO_BINDING;
        fbo->fbo_attachment_generation++;
    }
}

void mglDeleteRenderbuffers(GLMContext ctx, GLsizei n, const GLuint *renderbuffers)
{
    if (n < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (n > 0 && !renderbuffers) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglFlushPendingDraws(ctx);

    for (GLsizei i = 0; i < n; ++i) {
        GLuint name = renderbuffers[i];
        if (name == 0u) {
            continue;
        }

        Renderbuffer *rbo = findRenderbuffer(ctx, name);
        if (!rbo) {
            continue;
        }

        if ((ctx->state.renderbuffer) == rbo) {
            (ctx->state.renderbuffer) = NULL;
        }

        mglHashTableForEach(&(ctx->objects.framebuffer_table),
                            mglDetachRenderbufferFromFramebuffers, rbo);

        if (rbo->tex) {
            invalidateTexture(ctx, rbo->tex);
            mglRenderTextureReleaseBackend(ctx, rbo->tex);
            free(rbo->tex);
            rbo->tex = NULL;
        }

        deleteHashElement(&(ctx->objects.renderbuffer_table), name);
        free(rbo->debug_label);
        free(rbo);
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

void mglRenderbufferStorage(GLMContext ctx, GLenum target, GLenum internalformat, GLsizei width, GLsizei height)
{
    Texture *tex;

    if (target != GL_RENDERBUFFER) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (width < 0 || height < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    GLenum validation_error = mglRenderbufferStorageValidationError(ctx, 0, internalformat);
    if (validation_error != GL_NO_ERROR) {
        ERROR_RETURN(validation_error);
        return;
    }

    if((ctx->state.renderbuffer) == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    tex = newTexObj(ctx, target);
    if (!tex) {
        ERROR_RETURN(GL_OUT_OF_MEMORY);
        return;
    }

    //bool createTextureLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLboolean is_array, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, void *pixels, GLboolean proxy)
    if (!createTextureLevel(ctx, tex, 0, 0, false, internalformat, width, height, 1, 0, 0, NULL, false))
        return;

    tex->access = GL_READ_WRITE;
    tex->is_render_target = true;
    tex->num_levels = 1u;
    tex->mipmap_levels = 1u;

    (ctx->state.renderbuffer)->tex = tex;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

void mglGetRenderbufferParameteriv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
    if (target != GL_RENDERBUFFER) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (!params) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (!(ctx->state.renderbuffer)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    switch(pname)
    {
        case GL_RENDERBUFFER_WIDTH:
            *params = RENDBUF_STATE(tex) ? (GLint)RENDBUF_STATE(tex->width) : 0; break;

        case GL_RENDERBUFFER_HEIGHT:
            *params = RENDBUF_STATE(tex) ? (GLint)RENDBUF_STATE(tex->height) : 0; break;

        case GL_RENDERBUFFER_INTERNAL_FORMAT:
            *params = RENDBUF_STATE(tex) ? (GLint)RENDBUF_STATE(tex->internalformat) : GL_RGBA; break;

        case GL_RENDERBUFFER_RED_SIZE:
            *params = RENDBUF_STATE(tex) ? (GLint)bitcountForInternalFormat(RENDBUF_STATE(tex->internalformat), GL_RED) : 0; break;

        case GL_RENDERBUFFER_GREEN_SIZE:
            *params = RENDBUF_STATE(tex) ? (GLint)bitcountForInternalFormat(RENDBUF_STATE(tex->internalformat), GL_GREEN) : 0; break;

        case GL_RENDERBUFFER_BLUE_SIZE:
            *params = RENDBUF_STATE(tex) ? (GLint)bitcountForInternalFormat(RENDBUF_STATE(tex->internalformat), GL_BLUE) : 0; break;

        case GL_RENDERBUFFER_ALPHA_SIZE:
            *params = RENDBUF_STATE(tex) ? (GLint)bitcountForInternalFormat(RENDBUF_STATE(tex->internalformat), GL_ALPHA) : 0; break;

        case GL_RENDERBUFFER_DEPTH_SIZE:
            *params = RENDBUF_STATE(tex) ? (GLint)bitcountForInternalFormat(RENDBUF_STATE(tex->internalformat), GL_DEPTH) : 0; break;

        case GL_RENDERBUFFER_STENCIL_SIZE:
            *params = RENDBUF_STATE(tex) ? (GLint)bitcountForInternalFormat(RENDBUF_STATE(tex->internalformat), GL_STENCIL) : 0; break;

        case GL_RENDERBUFFER_SAMPLES:
            *params = RENDBUF_STATE(tex) ? (GLint)RENDBUF_STATE(tex->samples) : 0; break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            break;
    }

}

#pragma mark Framebuffer Texture Bind calls
static bool mglColorAttachmentIndex(GLMContext ctx, GLenum attachment, GLuint *index_out);

FBOAttachment *getFBOAttachment(GLMContext ctx, Framebuffer *fbo, GLenum attachment)
{
    if (!ctx || !fbo) {
        return NULL;
    }

    switch(attachment)
    {
        case GL_DEPTH_ATTACHMENT:
        case GL_DEPTH_STENCIL_ATTACHMENT:
            return &fbo->depth;
            break;

        case GL_STENCIL_ATTACHMENT:
            return &fbo->stencil;
            break;

        default:
        {
            GLuint index;
            if (!mglColorAttachmentIndex(ctx, attachment, &index)) {
                return NULL;
            }
            return &fbo->color_attachments[index];
        }
    }
}

bool isColorAttachment(GLMContext ctx, GLuint attachment)
{
    return ((attachment >= GL_COLOR_ATTACHMENT0) &&
            (attachment < (GL_COLOR_ATTACHMENT0 + (ctx->state.max_color_attachments))));
}

static bool mglColorAttachmentIndex(GLMContext ctx, GLenum attachment, GLuint *index_out)
{
    if (!ctx || attachment < GL_COLOR_ATTACHMENT0) {
        return false;
    }

    GLuint index = attachment - GL_COLOR_ATTACHMENT0;
    if (index >= (ctx->state.max_color_attachments) || index >= MAX_COLOR_ATTACHMENTS) {
        return false;
    }

    if (index_out) {
        *index_out = index;
    }
    return true;
}

bool isCubeMapTarget(GLMContext ctx, GLuint textarget)
{
    return ((textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X) &&
            (textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z));
}

static GLuint mglFramebufferTextureMaxMipLevel(GLMContext ctx,
                                               GLenum textarget)
{
    GLuint max_size = (ctx->state.var.max_texture_size);

    if (textarget == GL_TEXTURE_3D) {
        max_size = (ctx->state.var.max_3d_texture_size);
    } else if (textarget == GL_TEXTURE_CUBE_MAP ||
               textarget == GL_TEXTURE_CUBE_MAP_ARRAY ||
               isCubeMapTarget(ctx, textarget)) {
        max_size = (ctx->state.var.max_cube_map_texture_size);
    }

    return max_size > 0u ? ilog2(max_size) : 0u;
}

static GLboolean mglFramebufferWholeTextureAttachmentIsLayered(GLenum textarget)
{
    switch (textarget) {
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_3D:
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLenum mglFramebufferTextureLayerBoundTargetError(GLMContext ctx,
                                                         GLenum target)
{
    Framebuffer *fbo = NULL;

    switch (target) {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
            fbo = ctx ? (ctx->state.framebuffer) : NULL;
            break;
        case GL_READ_FRAMEBUFFER:
            fbo = ctx ? (ctx->state.readbuffer) : NULL;
            break;
        default:
            return GL_INVALID_ENUM;
    }

    return fbo ? GL_NO_ERROR : GL_INVALID_OPERATION;
}

static GLenum mglFramebufferTextureLayerObjectError(GLMContext ctx,
                                                    GLuint texture,
                                                    GLint level,
                                                    GLint layer,
                                                    Texture **out_texture)
{
    Texture *tex = NULL;

    if (out_texture) {
        *out_texture = NULL;
    }
    if (texture == 0u) {
        return GL_NO_ERROR;
    }

    tex = findTexture(ctx, texture);
    if (!tex) {
        return GL_INVALID_OPERATION;
    }

    switch (tex->target) {
        case GL_TEXTURE_3D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            break;
        default:
            return GL_INVALID_OPERATION;
    }

    if (layer < 0) {
        return GL_INVALID_VALUE;
    }

    if (level < 0 ||
        (tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY && level != 0) ||
        (tex->target != GL_TEXTURE_2D_MULTISAMPLE_ARRAY &&
         (GLuint)level > mglFramebufferTextureMaxMipLevel(ctx, tex->target))) {
        return GL_INVALID_VALUE;
    }

    switch (tex->target) {
        case GL_TEXTURE_3D:
            if ((GLuint)layer >= (ctx->state.var.max_3d_texture_size)) {
                return GL_INVALID_VALUE;
            }
            break;
        case GL_TEXTURE_CUBE_MAP:
            if ((GLuint)layer >= _CUBE_MAP_MAX_FACE) {
                return GL_INVALID_VALUE;
            }
            break;
        default:
            if ((GLuint)layer >= (ctx->state.var.max_array_texture_layers)) {
                return GL_INVALID_VALUE;
            }
            break;
    }

    if (out_texture) {
        *out_texture = tex;
    }
    return GL_NO_ERROR;
}

void framebufferTexture(GLMContext ctx, GLenum target, GLenum attachment_type, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLint layer)
{
    Framebuffer *fbo;
    Texture *tex;
    FBOAttachment *fbo_attachment_ptr;
    GLenum effective_textarget = textarget;
    GLboolean new_layered = GL_FALSE;
    GLboolean is_color_attachment = GL_FALSE;
    GLuint color_attachment_index = 0u;

    fbo = currentFBOForType(ctx, target);

    // Log FBO texture attachments for large textures (framebuffer size)
    if (MGL_VERBOSE_FBO_LOGS && texture != 0) {
        Texture *t = findTexture(ctx, texture);
        if (t && t->width >= 640 && t->height >= 400) {
            fprintf(stderr, "MGL DEBUG: FBO attach tex %u (%dx%d) to FBO %u attachment 0x%x\n",
                    texture, t->width, t->height, fbo ? fbo->name : 0, attachment);
        }
    }

    switch(attachment)
    {
        case GL_DEPTH_ATTACHMENT:
        case GL_STENCIL_ATTACHMENT:
        case GL_DEPTH_STENCIL_ATTACHMENT:
            break;

        default:
        {
            GLuint index;
            if (mglColorAttachmentIndex(ctx, attachment, &index))
            {
                is_color_attachment = GL_TRUE;
                color_attachment_index = index;
                break;
            }

            /* GL_COLOR_ATTACHMENTi spellings beyond the implementation
             * limit raise INVALID_OPERATION on this entry point (GL 4.6
             * 9.2); non-color enums stay INVALID_ENUM. */
            if (attachment >= GL_COLOR_ATTACHMENT0)
            {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
            fprintf(stderr,
                    "MGL ERROR: framebufferTexture invalid attachment=0x%x maxColor=%u target=0x%x texture=%u textarget=0x%x level=%d\n",
                    attachment,
                    (ctx->state.max_color_attachments),
                    target,
                    texture,
                    textarget,
                    level);
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
        }
    }

    if (texture)
    {
        tex = findTexture(ctx, texture);

        if (!tex)
        {
            /* GL 4.6 §9.2.8: a nonzero name that is not an existing texture
             * object is INVALID_VALUE for FramebufferTexture and
             * INVALID_OPERATION for FramebufferTexture{1D,2D,3D}. */
            mglDispatchError(ctx, __FUNCTION__,
                             textarget == GL_NONE ? GL_INVALID_VALUE
                                                  : GL_INVALID_OPERATION);
            return;
        }

        if (effective_textarget == GL_NONE)
        {
            effective_textarget = tex->target;
        }

        if (effective_textarget == GL_TEXTURE_BUFFER ||
            (tex && tex->target == GL_TEXTURE_BUFFER))
        {
            mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            return;
        }

        switch(effective_textarget)
        {
            case GL_TEXTURE_1D:
            case GL_TEXTURE_2D:
            case GL_TEXTURE_3D:
            case GL_TEXTURE_RECTANGLE:
            case GL_TEXTURE_1D_ARRAY:
            case GL_TEXTURE_2D_ARRAY:
            case GL_TEXTURE_2D_MULTISAMPLE:
            case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            case GL_TEXTURE_CUBE_MAP_ARRAY:
                break;

            default:
                if (!tex)
                {
                    // Keep attachment name and defer completeness validation.
                    break;
                }

                if (tex->target == GL_TEXTURE_CUBE_MAP)
                {
                    if (isCubeMapTarget(ctx, effective_textarget) ||
                        effective_textarget == GL_TEXTURE_CUBE_MAP)
                    {
                        break;
                    }
                }

                mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
                return;

                break;
        }

        if (level < 0)
        {
            mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
            return;
        }

        // A texture may legally be attached before it has storage allocated; that should
        // make the FBO incomplete, not raise GL_INVALID_VALUE.
        if (tex && tex->mipmap_levels != 0 && level >= (GLint)tex->mipmap_levels)
        {
            mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
            return;
        }

        if (level > 0)
        {
            switch(effective_textarget)
            {
                // If textarget is GL_TEXTURE_RECTANGLE, GL_TEXTURE_2D_MULTISAMPLE, or GL_TEXTURE_2D_MULTISAMPLE_ARRAY, then level must be zero.
                case GL_TEXTURE_RECTANGLE:
                case GL_TEXTURE_2D_MULTISAMPLE:
                case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
                    mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
                    return;

                // if textarget is GL_TEXTURE_3D, then level must be greater than or equal to zero and less than or equal to $log_2$ of the value of GL_MAX_3D_TEXTURE_SIZE.
                case GL_TEXTURE_3D:
                    if ((GLuint)level > mglFramebufferTextureMaxMipLevel(ctx,
                                                                        effective_textarget))
                    {
                        fprintf(stderr,
                                "MGL ERROR: framebufferTexture invalid 3D mip level=%d maxTex=%u target=0x%x attachment=0x%x texture=%u textarget=0x%x\n",
                                level,
                                (ctx->state.var.max_3d_texture_size),
                                target,
                                attachment,
                                texture,
                                effective_textarget);
                        mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
                        return;
                    }
                    break;

                default:
                    if (tex && tex->target == GL_TEXTURE_CUBE_MAP)
                    {
                        // if textarget is one of GL_TEXTURE_CUBE_MAP_POSITIVE_X, GL_TEXTURE_CUBE_MAP_POSITIVE_Y, GL_TEXTURE_CUBE_MAP_POSITIVE_Z, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y, or GL_TEXTURE_CUBE_MAP_NEGATIVE_Z, then level must be greater than or equal to zero and less than or equal to $log_2$ of the value of GL_MAX_CUBE_MAP_TEXTURE_SIZE.

                        if (isCubeMapTarget(ctx, effective_textarget) ||
                            effective_textarget == GL_TEXTURE_CUBE_MAP)
                        {
                            if ((GLuint)level <= mglFramebufferTextureMaxMipLevel(ctx,
                                                                                effective_textarget))
                            {
                                break;
                            }

                            fprintf(stderr,
                                    "MGL ERROR: framebufferTexture invalid cube mip level=%d maxTex=%u target=0x%x attachment=0x%x texture=%u textarget=0x%x\n",
                                    level,
                                    (ctx->state.var.max_cube_map_texture_size),
                                    target,
                                    attachment,
                                    texture,
                                    effective_textarget);
                            mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
                            return;
                        }
                    }
                    else if ((GLuint)level >
                             mglFramebufferTextureMaxMipLevel(ctx,
                                                             effective_textarget))
                    {
                        // For all other values of textarget, level must be greater than or equal to zero and less than or equal to $log_2$ of the value of GL_MAX_TEXTURE_SIZE.


                        fprintf(stderr,
                                "MGL ERROR: framebufferTexture invalid mip level=%d maxTex=%u target=0x%x attachment=0x%x texture=%u textarget=0x%x texTarget=0x%x texLevels=%u\n",
                                level,
                                (ctx->state.var.max_texture_size),
                                target,
                                attachment,
                                texture,
                                effective_textarget,
                                tex ? tex->target : 0u,
                                tex ? tex->mipmap_levels : 0u);
                        mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
                        return;
                    }
                    break;
            }
        }
    }
    else
    {
        // ignore all error checking
        tex = NULL;
    }

    fbo_attachment_ptr = getFBOAttachment(ctx, fbo, attachment);
    if (!fbo_attachment_ptr) {
        fprintf(stderr,
                "MGL ERROR: framebufferTexture could not resolve attachment=0x%x fbo=%p\n",
                attachment,
                fbo);
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    new_layered = (texture != 0u &&
                   attachment_type == GL_NONE &&
                   mglFramebufferWholeTextureAttachmentIsLayered(effective_textarget));

    /* Flush any deferred texture clears before detaching or replacing the attachment. */
    if (ctx->pending_tex_clear.active &&
        (fbo_attachment_ptr->texture != texture ||
         fbo_attachment_ptr->textarget != effective_textarget ||
         fbo_attachment_ptr->level != (GLuint)level ||
         fbo_attachment_ptr->layer != (GLuint)layer ||
         fbo_attachment_ptr->layered != new_layered ||
         fbo_attachment_ptr->clear_bitmask != 0u)) {
        mglFlushPendingFBOClears(ctx, NULL);
    }

    if (mglAttachmentChangeNeedsPendingClearFlush(fbo_attachment_ptr,
                                                  texture,
                                                  effective_textarget,
                                                  level,
                                                  layer,
                                                  new_layered)) {
        mglFlushPendingColorClearToTexture(ctx, fbo_attachment_ptr, "framebufferTexture attachment change");
    }

    if (is_color_attachment) {
        if (texture) {
            fbo->color_attachment_bitfield |= (0x1u << color_attachment_index);
        } else {
            fbo->color_attachment_bitfield &= ~(0x1u << color_attachment_index);
        }
    }

    fbo_attachment_ptr->texture = texture;
    fbo_attachment_ptr->textarget = effective_textarget;
    fbo_attachment_ptr->level = level;
    fbo_attachment_ptr->layer = layer;
    fbo_attachment_ptr->layered = new_layered;
    fbo_attachment_ptr->clear_bitmask = 0;
    fbo_attachment_ptr->clear_color[0] = 0.f;
    fbo_attachment_ptr->clear_color[1] = 0.f;
    fbo_attachment_ptr->clear_color[2] = 0.f;
    fbo_attachment_ptr->clear_color[3] = 0.f;
    fbo_attachment_ptr->buf.tex = tex;

    /* GL_DEPTH_STENCIL_ATTACHMENT binds the same image to both the depth and
     * stencil attachment points.  Set stencil's fields independently (field
     * by field) rather than copying the entire struct, so that subsequent
     * independent modifications to depth or stencil do not diverge from the
     * actual attachment state.  (Per GL spec, the depth and stencil
     * attachment points are independent after this call — each can be
     * re-bound or detached without affecting the other.) */
    if (attachment == GL_DEPTH_STENCIL_ATTACHMENT)
    {
        FBOAttachment *stencil_att = &fbo->stencil;
        stencil_att->texture = texture;
        stencil_att->textarget = effective_textarget;
        stencil_att->level = level;
        stencil_att->layer = layer;
        stencil_att->layered = fbo_attachment_ptr->layered;
        stencil_att->clear_bitmask = 0;
        stencil_att->clear_color[0] = 0.f;
        stencil_att->clear_color[1] = 0.f;
        stencil_att->clear_color[2] = 0.f;
        stencil_att->clear_color[3] = 0.f;
        stencil_att->buf.tex = tex;
    }

    fbo->dirty_bits |= DIRTY_FBO_BINDING;
    fbo->fbo_attachment_generation++;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

/*
 target
 Specifies the target to which the framebuffer is bound for all commands except glNamedFramebufferTexture.

 framebuffer
 Specifies the name of the framebuffer object for glNamedFramebufferTexture.

 attachment
 Specifies the attachment point of the framebuffer.

 textarget
 For glFramebufferTexture1D, glFramebufferTexture2D and glFramebufferTexture3D, specifies what type of texture is expected in the texture parameter, or for cube map textures, which face is to be attached.

 texture
 Specifies the name of an existing texture object to attach.

 level
 Specifies the mipmap level of the texture object to attach.
 */

void mglFramebufferTexture(GLMContext ctx, GLenum target, GLenum attachment, GLuint texture, GLint level)
{
    framebufferTexture(ctx, target, GL_NONE, attachment, GL_NONE, texture, level, 0);
}


void mglFramebufferTexture1D(GLMContext ctx, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level)
{
    if (textarget != GL_TEXTURE_1D) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    framebufferTexture(ctx, target, GL_TEXTURE_1D, attachment, textarget, texture, level, 0);
}

void mglFramebufferTexture2D(GLMContext ctx, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level)
{
    switch(textarget)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_RECTANGLE:
        case GL_TEXTURE_2D_MULTISAMPLE:
            break;

        default:
            if (isCubeMapTarget(ctx, textarget))
            {
                break;
            }

            fprintf(stderr,
                    "MGL ERROR: mglFramebufferTexture2D invalid textarget=0x%x texture=%u attachment=0x%x level=%d\n",
                    textarget,
                    texture,
                    attachment,
                    level);
            ERROR_RETURN(GL_INVALID_ENUM);

            return;
    }

    framebufferTexture(ctx, target, GL_TEXTURE_2D, attachment, textarget, texture, level, 0);
}

void mglFramebufferTexture3D(GLMContext ctx, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLint zoffset)
{
    if (textarget != GL_TEXTURE_3D) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    framebufferTexture(ctx, target, GL_TEXTURE_3D, attachment, textarget, texture, level, zoffset);
}

void mglFramebufferTextureLayer(GLMContext ctx, GLenum target, GLenum attachment, GLuint texture, GLint level, GLint layer)
{
    GLenum validation_error = mglFramebufferTextureLayerBoundTargetError(ctx, target);
    if (validation_error != GL_NO_ERROR) {
        ERROR_RETURN(validation_error);
        return;
    }

    Texture *tex = NULL;
    validation_error = mglFramebufferTextureLayerObjectError(ctx, texture, level,
                                                             layer, &tex);
    if (validation_error != GL_NO_ERROR) {
        ERROR_RETURN(validation_error);
        return;
    }

    GLenum textarget = tex ? tex->target : GL_TEXTURE_3D;
    framebufferTexture(ctx, target, GL_TEXTURE_3D, attachment, textarget, texture, level, layer);
}


void mglFramebufferRenderbuffer(GLMContext ctx, GLenum target, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer)
{
    Framebuffer *fbo;
    Renderbuffer *rbo;
    FBOAttachment *fbo_attachment_ptr;

    fbo = currentFBOForType(ctx, target);

    if (renderbuffertarget != GL_RENDERBUFFER) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    switch(attachment)
    {
        case GL_DEPTH_ATTACHMENT:
        case GL_DEPTH_STENCIL_ATTACHMENT:
        case GL_STENCIL_ATTACHMENT:
            break;

        default:
        {
            GLuint index;
            if (mglColorAttachmentIndex(ctx, attachment, &index))
            {
                if (renderbuffer)
                {
                    fbo->color_attachment_bitfield |= (0x1 << index);
                }
                else
                {
                    fbo->color_attachment_bitfield &= ~(0x1 << index);
                }
                break;
            }

            /* COLOR_ATTACHMENTm beyond MAX → OPERATION; else ENUM. */
            if (attachment >= GL_COLOR_ATTACHMENT0 &&
                attachment <= GL_COLOR_ATTACHMENT31) {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
        }
    }

    if (renderbuffer)
    {
        rbo = findRenderbuffer(ctx, renderbuffer);
        if (!rbo) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
    }
    else
    {
        rbo = NULL;
    }

    fbo_attachment_ptr = getFBOAttachment(ctx, fbo, attachment);

    if (ctx->pending_tex_clear.active) {
        mglFlushPendingFBOClears(ctx, NULL);
    }

    fbo_attachment_ptr->textarget = GL_RENDERBUFFER;
    fbo_attachment_ptr->texture = renderbuffer;
    fbo_attachment_ptr->level = 0;
    fbo_attachment_ptr->layer = 0;
    fbo_attachment_ptr->layered = GL_FALSE;
    fbo_attachment_ptr->clear_bitmask = 0;
    fbo_attachment_ptr->clear_color[0] = 0.f;
    fbo_attachment_ptr->clear_color[1] = 0.f;
    fbo_attachment_ptr->clear_color[2] = 0.f;
    fbo_attachment_ptr->clear_color[3] = 0.f;
    fbo_attachment_ptr->buf.rbo = rbo;
    if (fbo_attachment_ptr->buf.rbo)
    {
        fbo_attachment_ptr->buf.rbo->is_draw_buffer = GL_FALSE;
    }

    /* GL_DEPTH_STENCIL_ATTACHMENT binds the same renderbuffer to both the
     * depth and stencil attachment points.  Set stencil's fields
     * independently rather than copying the entire struct, so that
     * subsequent independent modifications to depth or stencil do not
     * diverge. */
    if (attachment == GL_DEPTH_STENCIL_ATTACHMENT)
    {
        FBOAttachment *stencil_att = &fbo->stencil;
        stencil_att->textarget = GL_RENDERBUFFER;
        stencil_att->texture = renderbuffer;
        stencil_att->level = 0;
        stencil_att->layer = 0;
        stencil_att->layered = GL_FALSE;
        stencil_att->clear_bitmask = 0;
        stencil_att->clear_color[0] = 0.f;
        stencil_att->clear_color[1] = 0.f;
        stencil_att->clear_color[2] = 0.f;
        stencil_att->clear_color[3] = 0.f;
        stencil_att->buf.rbo = rbo;
        if (stencil_att->buf.rbo)
        {
            stencil_att->buf.rbo->is_draw_buffer = GL_FALSE;
        }
    }

    fbo->dirty_bits |= DIRTY_FBO_BINDING;
    fbo->fbo_attachment_generation++;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

#pragma mark =====

static GLuint mglFramebufferAttachmentBits(GLenum internalformat, GLenum component)
{
    if (internalformat == 0u) {
        return 0u;
    }

    switch (internalformat) {
        case GL_R8:
        case GL_R8_SNORM:
        case GL_R8I:
        case GL_R8UI:
            return component == GL_RED ? 8u : 0u;
        case GL_R16:
        case GL_R16_SNORM:
        case GL_R16F:
        case GL_R16I:
        case GL_R16UI:
            return component == GL_RED ? 16u : 0u;
        case GL_R32F:
        case GL_R32I:
        case GL_R32UI:
            return component == GL_RED ? 32u : 0u;

        case GL_RG8:
        case GL_RG8_SNORM:
        case GL_RG8I:
        case GL_RG8UI:
            return (component == GL_RED || component == GL_GREEN) ? 8u : 0u;
        case GL_RG16:
        case GL_RG16_SNORM:
        case GL_RG16F:
        case GL_RG16I:
        case GL_RG16UI:
            return (component == GL_RED || component == GL_GREEN) ? 16u : 0u;
        case GL_RG32F:
        case GL_RG32I:
        case GL_RG32UI:
            return (component == GL_RED || component == GL_GREEN) ? 32u : 0u;

        case GL_RGB8:
        case GL_SRGB8:
        case GL_RGB8_SNORM:
        case GL_RGB8I:
        case GL_RGB8UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 8u : 0u;
        case GL_RGB16:
        case GL_RGB16_SNORM:
        case GL_RGB16F:
        case GL_RGB16I:
        case GL_RGB16UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 16u : 0u;
        case GL_RGB32F:
        case GL_RGB32I:
        case GL_RGB32UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 32u : 0u;

        case GL_RGBA8:
        case GL_SRGB8_ALPHA8:
        case GL_RGBA8_SNORM:
        case GL_RGBA8I:
        case GL_RGBA8UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 8u : 0u;
        case GL_RGBA16:
        case GL_RGBA16_SNORM:
        case GL_RGBA16F:
        case GL_RGBA16I:
        case GL_RGBA16UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 16u : 0u;
        case GL_RGBA32F:
        case GL_RGBA32I:
        case GL_RGBA32UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 32u : 0u;

        case GL_RGB565:
            switch (component) {
                case GL_RED: return 5u;
                case GL_GREEN: return 6u;
                case GL_BLUE: return 5u;
                default: return 0u;
            }
        case GL_RGB5_A1:
            switch (component) {
                case GL_RED:
                case GL_GREEN:
                case GL_BLUE: return 5u;
                case GL_ALPHA: return 1u;
                default: return 0u;
            }
        case GL_RGB10_A2:
        case GL_RGB10_A2UI:
            switch (component) {
                case GL_RED:
                case GL_GREEN:
                case GL_BLUE: return 10u;
                case GL_ALPHA: return 2u;
                default: return 0u;
            }

        case GL_DEPTH_COMPONENT16:
            return component == GL_DEPTH ? 16u : 0u;
        case GL_DEPTH_COMPONENT24:
            return component == GL_DEPTH ? 24u : 0u;
        case GL_DEPTH_COMPONENT32:
        case GL_DEPTH_COMPONENT32F:
            return component == GL_DEPTH ? 32u : 0u;
        case GL_DEPTH24_STENCIL8:
            return component == GL_DEPTH ? 24u : (component == GL_STENCIL ? 8u : 0u);
        case GL_DEPTH32F_STENCIL8:
            return component == GL_DEPTH ? 32u : (component == GL_STENCIL ? 8u : 0u);
        case GL_STENCIL_INDEX1:
            return component == GL_STENCIL ? 1u : 0u;
        case GL_STENCIL_INDEX4:
            return component == GL_STENCIL ? 4u : 0u;
        case GL_STENCIL_INDEX8:
            return component == GL_STENCIL ? 8u : 0u;
        case GL_STENCIL_INDEX16:
            return component == GL_STENCIL ? 16u : 0u;

        default:
            return bitcountForInternalFormat(internalformat, component);
    }
}

static GLenum mglFramebufferAttachmentComponentType(GLenum internalformat)
{
    switch (internalformat) {
        case GL_R8I:
        case GL_R16I:
        case GL_R32I:
        case GL_RG8I:
        case GL_RG16I:
        case GL_RG32I:
        case GL_RGB8I:
        case GL_RGB16I:
        case GL_RGB32I:
        case GL_RGBA8I:
        case GL_RGBA16I:
        case GL_RGBA32I:
        case GL_STENCIL_INDEX1:
        case GL_STENCIL_INDEX4:
        case GL_STENCIL_INDEX8:
        case GL_STENCIL_INDEX16:
            return GL_INT;

        case GL_R8UI:
        case GL_R16UI:
        case GL_R32UI:
        case GL_RG8UI:
        case GL_RG16UI:
        case GL_RG32UI:
        case GL_RGB8UI:
        case GL_RGB16UI:
        case GL_RGB32UI:
        case GL_RGBA8UI:
        case GL_RGBA16UI:
        case GL_RGBA32UI:
        case GL_RGB10_A2UI:
            return GL_UNSIGNED_INT;

        case GL_R16F:
        case GL_R32F:
        case GL_RG16F:
        case GL_RG32F:
        case GL_RGB16F:
        case GL_RGB32F:
        case GL_RGBA16F:
        case GL_RGBA32F:
        case GL_R11F_G11F_B10F:
        case GL_RGB9_E5:
        case GL_DEPTH_COMPONENT32F:
        case GL_DEPTH32F_STENCIL8:
            return GL_FLOAT;

        case GL_R8_SNORM:
        case GL_R16_SNORM:
        case GL_RG8_SNORM:
        case GL_RG16_SNORM:
        case GL_RGB8_SNORM:
        case GL_RGB16_SNORM:
        case GL_RGBA8_SNORM:
        case GL_RGBA16_SNORM:
            return GL_SIGNED_NORMALIZED;

        default:
            return GL_UNSIGNED_NORMALIZED;
    }
}

static GLenum mglFramebufferAttachmentColorEncoding(GLenum internalformat)
{
    switch (internalformat) {
        case GL_SRGB:
        case GL_SRGB8:
        case GL_SRGB_ALPHA:
        case GL_SRGB8_ALPHA8:
        case GL_COMPRESSED_SRGB:
        case GL_COMPRESSED_SRGB_ALPHA:
        case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
        case GL_COMPRESSED_SRGB8_ETC2:
        case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
            return GL_SRGB;
        default:
            return GL_LINEAR;
    }
}

static GLboolean mglDefaultFramebufferAttachmentIsColor(GLenum attachment)
{
    switch (attachment) {
        case GL_FRONT:
        case GL_BACK:
        case GL_FRONT_LEFT:
        case GL_FRONT_RIGHT:
        case GL_BACK_LEFT:
        case GL_BACK_RIGHT:
        case GL_LEFT:
        case GL_RIGHT:
        case GL_COLOR:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLboolean mglDefaultFramebufferAttachmentIsValid(GLenum attachment)
{
    return mglDefaultFramebufferAttachmentIsColor(attachment) ||
           attachment == GL_DEPTH ||
           attachment == GL_STENCIL ||
           attachment == GL_DEPTH_ATTACHMENT ||
           attachment == GL_STENCIL_ATTACHMENT;
}

static GLuint mglDefaultFramebufferColorBits(GLMContext ctx, GLenum component)
{
    GLenum format = ctx ? ctx->pixel_format.format : GL_RGBA;
    GLenum type = ctx ? ctx->pixel_format.type : GL_UNSIGNED_BYTE;

    switch (format) {
        case GL_RED:
            if (component != GL_RED) return 0u;
            break;
        case GL_RG:
            if (component != GL_RED && component != GL_GREEN) return 0u;
            break;
        case GL_RGB:
        case GL_BGR:
            if (component == GL_ALPHA) return 0u;
            break;
        default:
            break;
    }

    return bicountForFormatType(format, type, component);
}

static void mglGetDefaultFramebufferAttachmentParameteriv(GLMContext ctx, GLenum attachment, GLenum pname, GLint *params)
{
    if (!mglDefaultFramebufferAttachmentIsValid(attachment)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    GLboolean colorAttachment = mglDefaultFramebufferAttachmentIsColor(attachment);
    GLboolean depthAttachment = (attachment == GL_DEPTH || attachment == GL_DEPTH_ATTACHMENT);
    GLboolean stencilAttachment = (attachment == GL_STENCIL || attachment == GL_STENCIL_ATTACHMENT);
    GLboolean hasDepth = glmDefaultFramebufferHasDepth(ctx);
    GLboolean hasStencil = glmDefaultFramebufferHasStencil(ctx);

    if ((depthAttachment && !hasDepth) || (stencilAttachment && !hasStencil)) {
        switch (pname) {
            case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE:
            case GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE:
                *params = GL_NONE;
                return;
            case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME:
            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL:
            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER:
            case GL_FRAMEBUFFER_ATTACHMENT_LAYERED:
            case GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE:
            case GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE:
            case GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE:
            case GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE:
            case GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE:
            case GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE:
                *params = 0;
                return;
            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE:
                *params = GL_NONE;
                return;
            case GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING:
                *params = GL_LINEAR;
                return;
            default:
                ERROR_RETURN(GL_INVALID_ENUM);
                return;
        }
    }

    switch (pname) {
        case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE:
            *params = GL_FRAMEBUFFER_DEFAULT;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME:
        case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL:
        case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER:
        case GL_FRAMEBUFFER_ATTACHMENT_LAYERED:
            *params = 0;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE:
            *params = GL_NONE;
            return;

        case GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE:
            *params = colorAttachment ? (GLint)(ctx ? ctx->default_fb_color_bits[0] : 8) : 0;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE:
            *params = colorAttachment ? (GLint)(ctx ? ctx->default_fb_color_bits[1] : 8) : 0;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE:
            *params = colorAttachment ? (GLint)(ctx ? ctx->default_fb_color_bits[2] : 8) : 0;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE:
            *params = colorAttachment ? (GLint)(ctx ? ctx->default_fb_color_bits[3] : 8) : 0;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE:
            *params = depthAttachment ? (GLint)(ctx ? ctx->default_fb_depth_bits : 0) : 0;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE:
            *params = stencilAttachment ? (GLint)(ctx ? ctx->default_fb_stencil_bits : 0) : 0;
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE:
            if (colorAttachment) {
                *params = (ctx && (ctx->pixel_format.type == GL_HALF_FLOAT ||
                                   ctx->pixel_format.type == GL_FLOAT))
                              ? GL_FLOAT
                              : GL_UNSIGNED_NORMALIZED;
            } else if (depthAttachment) {
                *params = mglFramebufferAttachmentComponentType(ctx->depth_format.format);
            } else if (stencilAttachment) {
                *params = GL_INT;
            } else {
                *params = GL_NONE;
            }
            return;
        case GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING:
            *params = (colorAttachment && ctx && ctx->default_framebuffer_srgb_capable)
                ? GL_SRGB
                : GL_LINEAR;
            return;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
}

void getFramebufferAttachmentParameteriv(GLMContext ctx, GLuint framebuffer, GLenum target, GLenum attachment, GLenum pname, GLint *params)
{
    Framebuffer *fbo = NULL;
    FBOAttachment *fbo_attachment_ptr = NULL;

    if (!params) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    switch(target)
    {
        case GL_DRAW_FRAMEBUFFER:
        case GL_FRAMEBUFFER:
            fbo = (ctx->state.framebuffer);
            break;

        case GL_READ_FRAMEBUFFER:
            fbo = (ctx->state.readbuffer);
            break;

        default:
            if (target != 0u) {
                ERROR_RETURN(GL_INVALID_ENUM);
                return;
            }
            if (framebuffer != 0u) {
                fbo = findFrameBuffer(ctx, framebuffer);
                if (!fbo) {
                    ERROR_RETURN(GL_INVALID_OPERATION);
                    return;
                }
            }
            break;
    }

    if (fbo)
    {
        Texture *tex = NULL;
        GLenum object_type = GL_NONE;
        GLenum attachment_target;

        /* COLOR_ATTACHMENTm with m >= MAX_COLOR_ATTACHMENTS → OPERATION;
         * other unknown attachment points → ENUM. */
        if (attachment >= GL_COLOR_ATTACHMENT0 &&
            attachment <= GL_COLOR_ATTACHMENT31 &&
            !mglColorAttachmentIndex(ctx, attachment, NULL)) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }

        fbo_attachment_ptr = getFBOAttachment(ctx, fbo, attachment);

        if (fbo_attachment_ptr == NULL)
        {
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
        }

        /* Per the GL 4.6 spec, querying GL_DEPTH_STENCIL_ATTACHMENT requires
         * the same image to be attached to both the depth and stencil
         * attachment points. If different images are attached (including
         * the case where only one is attached), generate INVALID_OPERATION. */
        if (attachment == GL_DEPTH_STENCIL_ATTACHMENT)
        {
            FBOAttachment *depth_att = &fbo->depth;
            FBOAttachment *stencil_att = &fbo->stencil;
            GLboolean depth_attached = (depth_att->texture != 0u);
            GLboolean stencil_attached = (stencil_att->texture != 0u);

            if (depth_attached != stencil_attached)
            {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
            if (depth_attached &&
                (depth_att->texture != stencil_att->texture ||
                 depth_att->textarget != stencil_att->textarget ||
                 depth_att->level != stencil_att->level ||
                 depth_att->layer != stencil_att->layer))
            {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
        }

        attachment_target = fbo_attachment_ptr->textarget;
        if (fbo_attachment_ptr->texture != 0u) {
            if (attachment_target == GL_RENDERBUFFER) {
                object_type = GL_RENDERBUFFER;
                tex = (fbo_attachment_ptr->buf.rbo != NULL) ? fbo_attachment_ptr->buf.rbo->tex : NULL;
            } else {
                object_type = GL_TEXTURE;
                tex = fbo_attachment_ptr->buf.tex;
                if (!tex) {
                    tex = findTexture(ctx, fbo_attachment_ptr->texture);
                    fbo_attachment_ptr->buf.tex = tex;
                }
            }
        }

        GLenum internalformat = tex ? tex->internalformat : 0u;

        /* GL 4.6 §9.2.3: with OBJECT_TYPE NONE only TYPE/NAME are legal;
         * texture-level queries are invalid for RENDERBUFFER attachments. */
        if (object_type == GL_NONE &&
            pname != GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE &&
            pname != GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
        if (object_type == GL_RENDERBUFFER &&
            (pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL ||
             pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE ||
             pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER ||
             pname == GL_FRAMEBUFFER_ATTACHMENT_LAYERED)) {
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
        }

        switch(pname)
        {
            case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE:
                *params = object_type;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME:
                *params = (GLint)fbo_attachment_ptr->texture;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE:
                *params = (GLint)mglFramebufferAttachmentBits(internalformat, GL_RED);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE:
                *params = (GLint)mglFramebufferAttachmentBits(internalformat, GL_GREEN);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE:
                *params = (GLint)mglFramebufferAttachmentBits(internalformat, GL_BLUE);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE:
                *params = (GLint)mglFramebufferAttachmentBits(internalformat, GL_ALPHA);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE:
                *params = (GLint)mglFramebufferAttachmentBits(internalformat, GL_DEPTH);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE:
                *params = (GLint)mglFramebufferAttachmentBits(internalformat, GL_STENCIL);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE:
                /* GL 4.6 §9.2.3: DEPTH_STENCIL_ATTACHMENT has two component
                 * types, so this query is INVALID_OPERATION. */
                if (attachment == GL_DEPTH_STENCIL_ATTACHMENT) {
                    ERROR_RETURN(GL_INVALID_OPERATION);
                    return;
                }
                *params = (object_type == GL_NONE) ? GL_NONE : mglFramebufferAttachmentComponentType(internalformat);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING:
                *params = (object_type == GL_NONE) ? GL_LINEAR : mglFramebufferAttachmentColorEncoding(internalformat);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL:
                *params = (object_type == GL_TEXTURE) ? (GLint)fbo_attachment_ptr->level : 0;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE:
                *params = (object_type == GL_TEXTURE && isCubeMapTarget(ctx, attachment_target)) ? (GLint)attachment_target : GL_NONE;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER:
                *params = (object_type == GL_TEXTURE &&
                           (fbo_attachment_ptr->layered ||
                            attachment_target == GL_TEXTURE_3D ||
                            attachment_target == GL_TEXTURE_1D_ARRAY ||
                            attachment_target == GL_TEXTURE_2D_ARRAY ||
                            attachment_target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY ||
                            attachment_target == GL_TEXTURE_CUBE_MAP_ARRAY))
                    ? (GLint)fbo_attachment_ptr->layer
                    : 0;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_LAYERED:
                *params = (object_type == GL_TEXTURE && fbo_attachment_ptr->layered) ? GL_TRUE : GL_FALSE;
                return;

            default:
                ERROR_RETURN(GL_INVALID_ENUM);
                return;
        }
    }
    else
    {
        mglGetDefaultFramebufferAttachmentParameteriv(ctx, attachment, pname, params);
    }
}

void mglGetFramebufferAttachmentParameteriv(GLMContext ctx, GLenum target, GLenum attachment, GLenum pname, GLint *params)
{
    getFramebufferAttachmentParameteriv(ctx, 0, target, attachment, pname, params);
}

void mglGetNamedFramebufferAttachmentParameteriv(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLenum pname, GLint *params)
{
    getFramebufferAttachmentParameteriv(ctx, framebuffer, 0, attachment, pname, params);
}


static GLuint mglFramebufferSamples(Framebuffer *fbo);

void mglBlitFramebuffer(GLMContext ctx, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter)
{
    static uint64_t s_blitTraceCount = 0;
    uint64_t blitHit = ++s_blitTraceCount;
    if (blitHit <= 128ull ||
        (mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) != 0u ||
        (blitHit % 512ull) == 0ull) {
        Framebuffer *drawFbo = ctx ? (ctx->state.framebuffer) : NULL;
        Framebuffer *readFbo = ctx ? (ctx->state.readbuffer) : NULL;
        mglTraceLogExternal("BLIT_FRAMEBUFFER call=%llu src=(%d,%d)-(%d,%d) dst=(%d,%d)-(%d,%d) mask=0x%x filter=0x%x drawFbo=%u readFbo=%u drawBuf=0x%x readBuf=0x%x depthStencil=%d",
                            (unsigned long long)blitHit,
                            srcX0, srcY0, srcX1, srcY1,
                            dstX0, dstY0, dstX1, dstY1,
                            (unsigned)mask,
                            (unsigned)filter,
                            (unsigned)mglTraceSafeFramebufferName(ctx, drawFbo),
                            (unsigned)mglTraceSafeFramebufferName(ctx, readFbo),
                            (unsigned)(ctx ? (ctx->state.draw_buffer) : 0u),
                            (unsigned)(ctx ? (ctx->state.read_buffer) : 0u),
                            (mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) != 0u ? 1 : 0);
    }

    if (MGL_VERBOSE_FBO_LOGS) {
        fprintf(stderr, "MGL: glBlitFramebuffer src(%d,%d)-(%d,%d) dst(%d,%d)-(%d,%d) mask=0x%x\n",
                srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask);
    }

    if (!mglFeValidateBlitParams(ctx ? ctx->fe_state : NULL,
                                 (uint32_t)mask, (uint32_t)filter,
                                 0u, 0u, 0, 0, 0, 0,
                                 mglFboFeErrorSink, ctx)) {
        return;
    }
    mglFlushPendingFBOClears(ctx, NULL);
    ctx->tex_write_epoch++;
    if (mglCheckFramebufferStatus(ctx, GL_READ_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE ||
        mglCheckFramebufferStatus(ctx, GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        ERROR_RETURN(GL_INVALID_FRAMEBUFFER_OPERATION);
        return;
    }
    {
        GLuint read_samples = mglFramebufferSamples((ctx->state.readbuffer));
        GLuint draw_samples = mglFramebufferSamples((ctx->state.framebuffer));
        if (!mglFeValidateBlitParams(ctx ? ctx->fe_state : NULL,
                                     (uint32_t)mask, (uint32_t)filter,
                                     read_samples, draw_samples,
                                     abs(srcX1 - srcX0), abs(srcY1 - srcY0),
                                     abs(dstX1 - dstX0), abs(dstY1 - dstY0),
                                     mglFboFeErrorSink, ctx)) {
            return;
        }
    }

    /* GL 4.6 §18.3.1: LINEAR is invalid for an integer read buffer, and the
     * read buffer and every draw buffer must agree on fixed/float vs
     * unsigned vs signed integer.  Other format differences are converted. */
    if ((mask & GL_COLOR_BUFFER_BIT) != 0u) {
        Framebuffer *srcFbo = ctx ? (ctx->state.readbuffer) : NULL;
        Framebuffer *dstFbo = ctx ? (ctx->state.framebuffer) : NULL;
        GLint srcFmt = 0;
        if (srcFbo && mglFramebufferBufferIsColorAttachment(ctx, (ctx->state.read_buffer))) {
            srcFmt = mglFramebufferAttachmentInternalFormat(
                ctx, &srcFbo->color_attachments[(ctx->state.read_buffer) - GL_COLOR_ATTACHMENT0]);
        }
        if (srcFmt != 0 && filter == GL_LINEAR && mglInternalFormatIsInteger(srcFmt)) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
        if (srcFmt != 0 && dstFbo) {
            bool srcInt = mglInternalFormatIsInteger(srcFmt);
            bool srcUint = mglInternalFormatIsUnsignedInteger(srcFmt);
            for (GLsizei i = 0; i < (ctx->state.draw_buffer_count); ++i) {
                GLenum buf = (ctx->state.draw_buffers)[i];
                if (!mglFramebufferBufferIsColorAttachment(ctx, buf)) {
                    continue;
                }
                GLint dstFmt = mglFramebufferAttachmentInternalFormat(
                    ctx, &dstFbo->color_attachments[buf - GL_COLOR_ATTACHMENT0]);
                if (dstFmt != 0 &&
                    (mglInternalFormatIsInteger(dstFmt) != srcInt ||
                     mglInternalFormatIsUnsignedInteger(dstFmt) != srcUint)) {
                    ERROR_RETURN(GL_INVALID_OPERATION);
                    return;
                }
            }
        }
    }
    if (mask & GL_STENCIL_BUFFER_BIT) {
        mglBlitStencilShadow(ctx, srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1);
    }
    if (mask & GL_DEPTH_BUFFER_BIT) {
        mglBlitDepthShadow(ctx, srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1);
    }
    if (mask & GL_COLOR_BUFFER_BIT) {
        mglBlitRGB10A2Shadow(ctx, srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1);
    }
    /* Unified single-path v2 BlitFramebuffer: all color (including MRT broadcast,
     * integer, MSAA native/emulated resolve, mip/slice/cube/3D, self-blit),
     * depth, stencil, and scissored blits execute strictly in-order on packetQueue. */
    if (!ctx->fe_recorder || !ctx->fe_state ||
        srcX1 == srcX0 || srcY1 == srcY0 || dstX1 == dstX0 || dstY1 == dstY0 ||
        mask == 0u) {
        return;
    }

    Framebuffer *readFbo = ctx->state.readbuffer;
    Framebuffer *drawFbo = ctx->state.framebuffer;

    MGLPayloadBlit bl;
    memset(&bl, 0, sizeof(bl));
    bl.src_x0 = srcX0;
    bl.src_y0 = srcY0;
    bl.src_x1 = srcX1;
    bl.src_y1 = srcY1;
    bl.dst_x0 = dstX0;
    bl.dst_y0 = dstY0;
    bl.dst_x1 = dstX1;
    bl.dst_y1 = dstY1;
    bl.mask = (uint32_t)mask;
    bl.filter = (uint32_t)filter;
    bl.color_src.tex_id = MGL_RESOURCE_ID_INVALID;
    for (int i = 0; i < 8; ++i) bl.color_dst[i].tex_id = MGL_RESOURCE_ID_INVALID;
    bl.depth_src.tex_id = MGL_RESOURCE_ID_INVALID;
    bl.depth_dst.tex_id = MGL_RESOURCE_ID_INVALID;
    bl.stencil_src.tex_id = MGL_RESOURCE_ID_INVALID;
    bl.stencil_dst.tex_id = MGL_RESOURCE_ID_INVALID;

    if (readFbo == NULL) {
        bl.flags |= MGL_BLIT_FLAG_SRC_DEFAULT;
        bl.mask |= (1u << 24);
    }
    if (drawFbo == NULL) {
        bl.flags |= MGL_BLIT_FLAG_DST_DEFAULT;
        bl.mask |= (1u << 25);
    }
    if (ctx->caps.scissor_test) {
        bl.flags |= MGL_BLIT_FLAG_SCISSORED;
        bl.scissor[0] = ctx->state.var.scissor_box[0];
        bl.scissor[1] = ctx->state.var.scissor_box[1];
        bl.scissor[2] = ctx->state.var.scissor_box[2];
        bl.scissor[3] = ctx->state.var.scissor_box[3];
        if (drawFbo == NULL && ctx->state.var.clip_origin != GL_UPPER_LEFT) {
            bl.flags |= MGL_BLIT_FLAG_SCISSOR_FROM_TOP;
        }
    }

    /* Helper macro to materialize an FBO attachment texture and fill MGLBlitSubres. */
    #define MGL_FILL_BLIT_SUBRES(att_ptr, out_sub, out_tex_var, is_dst_flag, emul_flag_bit) \
        do { \
            Texture *_t = mglAttachmentBackingTexture(att_ptr); \
            if (_t) { \
                if (is_dst_flag) _t->is_render_target = GL_TRUE; \
                if (!mglRenderTextureHandle(_t) || \
                    (_t->dirty_bits & (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA)) != 0u) { \
                    mglRendererBindTexture(ctx, _t); \
                } \
                uint32_t _rid = mglRenderTextureResourceId(_t); \
                if (_rid != MGL_RESOURCE_ID_INVALID) { \
                    (out_sub).tex_id = (MGLResourceId)_rid; \
                    (out_sub).level = (uint16_t)(att_ptr)->level; \
                    uint32_t _layer = (att_ptr)->layer; \
                    if ((att_ptr)->textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && \
                        (att_ptr)->textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) { \
                        _layer = (uint32_t)((att_ptr)->textarget - GL_TEXTURE_CUBE_MAP_POSITIVE_X); \
                    } \
                    if (_t->target == GL_TEXTURE_3D) { \
                        (out_sub).slice = 0u; \
                        (out_sub).depth_plane = (uint16_t)_layer; \
                    } else if (mglTextureTargetIsMultisample(_t->target) && _t->samples > 1u) { \
                        (out_sub).slice = (uint16_t)(_layer * MGL_TEXTURE_MS_PLANE_STRIDE); \
                        (out_sub).depth_plane = 0u; \
                    } else { \
                        (out_sub).slice = (uint16_t)_layer; \
                        (out_sub).depth_plane = 0u; \
                    } \
                    (out_sub).samples = (uint16_t)(_t->samples > 1u ? _t->samples : 1u); \
                    if (_t->samples > 1u && \
                        mglRenderIsEmulatedMSColorTexture((uint32_t)_t->target, (int32_t)_t->samples)) { \
                        bl.flags |= (emul_flag_bit); \
                    } \
                    (out_tex_var) = _t; \
                } \
            } \
        } while (0)

    Texture *dstColorTexes[8] = {NULL};
    uint16_t dstColorLevels[8] = {0};
    Texture *dstDepthTex = NULL;
    uint16_t dstDepthLevel = 0u;
    Texture *dstStencilTex = NULL;
    uint16_t dstStencilLevel = 0u;
    MGLResourceId pkt_src_rid = MGL_RESOURCE_ID_INVALID;
    MGLResourceId pkt_dst_rid = MGL_RESOURCE_ID_INVALID;
    bool wrote_default_color = false;

    if (mask & GL_COLOR_BUFFER_BIT) {
        if (readFbo != NULL) {
            const GLenum rbuf = ctx->state.read_buffer;
            if (mglFramebufferBufferIsColorAttachment(ctx, rbuf)) {
                Texture *srcTex = NULL;
                const FBOAttachment *ra = &readFbo->color_attachments[rbuf - GL_COLOR_ATTACHMENT0];
                MGL_FILL_BLIT_SUBRES(ra, bl.color_src, srcTex, 0, MGL_BLIT_FLAG_SRC_EMUL_MS);
                pkt_src_rid = bl.color_src.tex_id;
                (void)srcTex;
            }
        } else if (ctx->platform_renderer_shell) {
            void *tex = mglRendererDrawableTexture(ctx->platform_renderer_shell);
            if (tex) {
                if (mglRenderTextureIsFramebufferOnly(tex)) {
                    mglRendererDisableFramebufferOnly(ctx->platform_renderer_shell);
                }
                mglRenderSetDefaultFramebufferColorTexture(tex);
                bl.color_src.tex_id = (MGLResourceId)mglRenderGetDrawableResourceId(tex);
                pkt_src_rid = bl.color_src.tex_id;
            }
        }

        if (drawFbo != NULL) {
            for (GLsizei i = 0; i < ctx->state.draw_buffer_count && bl.color_dst_count < 8u; ++i) {
                const GLenum dbuf = ctx->state.draw_buffers[i];
                if (!mglFramebufferBufferIsColorAttachment(ctx, dbuf)) continue;
                const FBOAttachment *da = &drawFbo->color_attachments[dbuf - GL_COLOR_ATTACHMENT0];
                Texture *dtex = NULL;
                MGLBlitSubres sub;
                memset(&sub, 0, sizeof(sub));
                sub.tex_id = MGL_RESOURCE_ID_INVALID;
                MGL_FILL_BLIT_SUBRES(da, sub, dtex, 1, MGL_BLIT_FLAG_DST_EMUL_MS);
                if (sub.tex_id != MGL_RESOURCE_ID_INVALID) {
                    const uint32_t idx = bl.color_dst_count++;
                    bl.color_dst[idx] = sub;
                    dstColorTexes[idx] = dtex;
                    dstColorLevels[idx] = sub.level;
                    if (pkt_dst_rid == MGL_RESOURCE_ID_INVALID) {
                        pkt_dst_rid = sub.tex_id;
                    }
                }
            }
        } else {
            int active_draw_bufs = 0;
            for (GLsizei i = 0; i < ctx->state.draw_buffer_count; ++i) {
                if (ctx->state.draw_buffers[i] != GL_NONE) active_draw_bufs++;
            }
            if (active_draw_bufs > 0 && ctx->platform_renderer_shell) {
                void *renderer = ctx->platform_renderer_shell;
                const int max_dst_x = dstX0 > dstX1 ? dstX0 : dstX1;
                const int max_dst_y = dstY0 > dstY1 ? dstY0 : dstY1;
                const size_t req_w = (size_t)(max_dst_x > 0 ? max_dst_x : 0);
                const size_t req_h = (size_t)(max_dst_y > 0 ? max_dst_y : 0);
                const int resized = mglRendererEnsureLayerDrawableSizeAtLeastWidth(
                    renderer, req_w, req_h, "blitFramebuffer.defaultDraw");
                if (resized) {
                    mglRecorderFlush(ctx->fe_recorder);
                    (void)mglRenderFlushCpuAndGetTimeline();
                    mglRendererNextDrawable(renderer);
                }
                void *tex = mglRendererDrawableTexture(renderer);
                if (!tex) {
                    mglRendererNextDrawable(renderer);
                    tex = mglRendererDrawableTexture(renderer);
                }
                if (tex) {
                    mglRenderSetDefaultFramebufferColorTexture(tex);
                    MGLResourceId drid = (MGLResourceId)mglRenderGetDrawableResourceId(tex);
                    bl.color_dst_count = 1u;
                    bl.color_dst[0].tex_id = drid;
                    bl.color_dst[0].samples = 1u;
                    pkt_dst_rid = drid;
                    wrote_default_color = true;
                }
            }
        }
    }

    if (mask & GL_DEPTH_BUFFER_BIT) {
        if (readFbo != NULL && readFbo->depth.texture != 0u) {
            Texture *tmp = NULL;
            MGL_FILL_BLIT_SUBRES(&readFbo->depth, bl.depth_src, tmp, 0, MGL_BLIT_FLAG_SRC_EMUL_MS);
            if (pkt_src_rid == MGL_RESOURCE_ID_INVALID) pkt_src_rid = bl.depth_src.tex_id;
            (void)tmp;
        }
        if (drawFbo != NULL && drawFbo->depth.texture != 0u) {
            MGL_FILL_BLIT_SUBRES(&drawFbo->depth, bl.depth_dst, dstDepthTex, 1, MGL_BLIT_FLAG_DST_EMUL_MS);
            dstDepthLevel = bl.depth_dst.level;
            if (pkt_dst_rid == MGL_RESOURCE_ID_INVALID) pkt_dst_rid = bl.depth_dst.tex_id;
        }
    }

    if (mask & GL_STENCIL_BUFFER_BIT) {
        if (readFbo != NULL && readFbo->stencil.texture != 0u) {
            Texture *tmp = NULL;
            MGL_FILL_BLIT_SUBRES(&readFbo->stencil, bl.stencil_src, tmp, 0, MGL_BLIT_FLAG_SRC_EMUL_MS);
            if (pkt_src_rid == MGL_RESOURCE_ID_INVALID) pkt_src_rid = bl.stencil_src.tex_id;
            (void)tmp;
        }
        if (drawFbo != NULL && drawFbo->stencil.texture != 0u) {
            MGL_FILL_BLIT_SUBRES(&drawFbo->stencil, bl.stencil_dst, dstStencilTex, 1, MGL_BLIT_FLAG_DST_EMUL_MS);
            dstStencilLevel = bl.stencil_dst.level;
            if (pkt_dst_rid == MGL_RESOURCE_ID_INVALID) pkt_dst_rid = bl.stencil_dst.tex_id;
        }
    }

    #undef MGL_FILL_BLIT_SUBRES

    if (mglRecPushBlitFramebuffer(ctx->fe_recorder, ctx->fe_state,
                                  pkt_src_rid, pkt_dst_rid, &bl) == 0) {
        if (wrote_default_color && ctx->platform_renderer_shell) {
            mglRendererSetDefaultDrawableWritten(ctx->platform_renderer_shell, 1);
        }
        for (uint32_t i = 0u; i < bl.color_dst_count; ++i) {
            if (dstColorTexes[i]) {
                mglRenderTargetMarkGPUAuthoritative(dstColorTexes[i]);
                mglMarkTextureLevelRenderTargetWrittenImpl(
                    dstColorTexes[i], dstColorLevels[i], __func__, __LINE__);
            }
        }
        if (dstDepthTex) {
            mglRenderTargetMarkGPUAuthoritative(dstDepthTex);
            mglMarkTextureLevelRenderTargetWrittenImpl(
                dstDepthTex, dstDepthLevel, __func__, __LINE__);
        }
        if (dstStencilTex) {
            mglRenderTargetMarkGPUAuthoritative(dstStencilTex);
            mglMarkTextureLevelRenderTargetWrittenImpl(
                dstStencilTex, dstStencilLevel, __func__, __LINE__);
        }
    }
}

void mglRenderbufferStorageMultisample(GLMContext ctx, GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height)
{
    if (target != GL_RENDERBUFFER) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (samples < 0 || width < 0 || height < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    GLenum validation_error = mglRenderbufferStorageValidationError(ctx, samples, internalformat);
    if (validation_error != GL_NO_ERROR) {
        ERROR_RETURN(validation_error);
        return;
    }
    if((ctx->state.renderbuffer) == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    /* Allocate storage and retain the requested sample count on the backing
     * texture so the Metal layer creates a multisample render target. */
    mglRenderbufferStorage(ctx, target, internalformat, width, height);

    /* Apply the requested sample count BEFORE any Metal texture is materialized
     * from this GL Texture.  mglRenderbufferStorage leaves samples at 0, so
     * createMTLTextureFromGLTexture would otherwise plan a single-sample 2D
     * backing; later blit resolve then sees type=2DArray/2D without
     * sample_count>1 and skips (ARCHITECTURE_AUDIT / air_msaa_resolve). */
    if ((ctx->state.renderbuffer) && (ctx->state.renderbuffer)->tex)
    {
        Texture *tex = (ctx->state.renderbuffer)->tex;
        tex->samples = mglRenderbufferStorageSamples(ctx, samples);
        /* Drop any premature single-sample Metal texture so the next FBO bind
         * recreates with Multisample → array-emulated planes. */
        mglRenderTextureDropBacking(tex);
        tex->dirty_bits |= DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA;
    }
}

void mglFramebufferParameteri(GLMContext ctx, GLenum target, GLenum pname, GLint param)
{
    Framebuffer *fbo = NULL;
    
    // Get the appropriate framebuffer based on target
    switch(target) {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
            fbo = (ctx->state.framebuffer);
            break;
        case GL_READ_FRAMEBUFFER:
            fbo = (ctx->state.readbuffer);
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
    
    if (!fbo) {
        // Default framebuffer - these parameters don't apply
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    
    switch(pname) {
        case GL_FRAMEBUFFER_DEFAULT_WIDTH:
            if (param < 0) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            fbo->default_width = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_HEIGHT:
            if (param < 0) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            fbo->default_height = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_LAYERS:
        case GL_FRAMEBUFFER_DEFAULT_SAMPLES:
            if (!mglDefaultFramebufferParamValid(ctx, pname, param)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            if (pname == GL_FRAMEBUFFER_DEFAULT_LAYERS)
                fbo->default_layers = param;
            else
                fbo->default_samples = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS:
            fbo->default_fixed_sample_locations = param ? GL_TRUE : GL_FALSE;
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

/* Resolve the Texture backing an FBO attachment.  Returns NULL if the
 * attachment is empty.  Handles both texture-backed and renderbuffer-backed
 * attachments — the latter stores the backing Texture via buf.rbo->tex. */
Texture *mglAttachmentBackingTexture(const FBOAttachment *a)
{
    if (!a || a->texture == 0u)
        return NULL;
    if (a->textarget == GL_RENDERBUFFER)
        return a->buf.rbo ? a->buf.rbo->tex : NULL;
    return a->buf.tex;
}

/* Compute the actual sample count of a framebuffer by inspecting its
 * attachments.  Returns 0 for single-sample, or the number of samples
 * (1, 2, 4, ...) for multisample.  For framebuffers with no attachments,
 * falls back to default_samples. */
static GLuint mglFramebufferSamples(Framebuffer *fbo)
{
    if (!fbo)
        return 0u;

    GLuint max_samples = 0u;
    for (GLuint i = 0u; i < MAX_COLOR_ATTACHMENTS; i++) {
        if (((fbo->color_attachment_bitfield >> i) & 1u) == 0u)
            continue;
        Texture *tex = mglAttachmentBackingTexture(&fbo->color_attachments[i]);
        if (tex && tex->samples > max_samples)
            max_samples = tex->samples;
    }
    {
        Texture *depth_tex = mglAttachmentBackingTexture(&fbo->depth);
        if (depth_tex && depth_tex->samples > max_samples)
            max_samples = depth_tex->samples;
    }
    {
        Texture *stencil_tex = mglAttachmentBackingTexture(&fbo->stencil);
        if (stencil_tex && stencil_tex->samples > max_samples)
            max_samples = stencil_tex->samples;
    }
    if (max_samples == 0u)
        max_samples = (GLuint)(fbo->default_samples > 0 ? fbo->default_samples : 0);
    return max_samples;
}

/* GL 4.6 §8.6 / §18.2.1: shared read-framebuffer errors of ReadPixels and
 * CopyTex*. */
bool mglValidateReadFramebuffer(GLMContext ctx)
{
    if (!(ctx->state.readbuffer))
        return true;
    if (mglCheckFramebufferStatus(ctx, GL_READ_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        ERROR_RETURN_VALUE(GL_INVALID_FRAMEBUFFER_OPERATION, false);
    if (mglFramebufferSamples((ctx->state.readbuffer)) > 0u)
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    return true;
}

/* GL 4.6 §9.4.4 / §10.4 / §17.4.3: Draw* and Clear* on the draw framebuffer. */
bool mglValidateDrawFramebuffer(GLMContext ctx)
{
    if (!(ctx->state.framebuffer))
        return true;
    if (ctx->fe_state && ctx->fe_state->no_error_context)
        return true;
    if (mglCheckFramebufferStatus(ctx, GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        ERROR_RETURN_VALUE(GL_INVALID_FRAMEBUFFER_OPERATION, false);
    return true;
}

/* GL 4.6 §18.2.2: preferred ReadPixels format/type for the selected read
 * buffer of the read framebuffer. */
bool mglImplementationColorRead(GLMContext ctx, GLenum pname, GLint *value)
{
    Framebuffer *fbo = (ctx->state.readbuffer);
    GLenum readBuffer = (ctx->state.read_buffer);
    if (mglCheckFramebufferStatus(ctx, GL_READ_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE ||
        readBuffer == GL_NONE)
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);

    GLint internalformat = 0;
    if (fbo) {
        GLuint index = (GLuint)(readBuffer - GL_COLOR_ATTACHMENT0);
        if (!mglFramebufferBufferIsColorAttachment(ctx, readBuffer) ||
            ((fbo->color_attachment_bitfield >> index) & 1u) == 0u)
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
        Texture *tex = mglAttachmentBackingTexture(&fbo->color_attachments[index]);
        internalformat = tex ? (GLint)tex->internalformat : 0;
    }

    if (mglInternalFormatIsInteger(internalformat)) {
        *value = pname == GL_IMPLEMENTATION_COLOR_READ_FORMAT
            ? GL_RGBA_INTEGER
            : (mglInternalFormatIsUnsignedInteger(internalformat) ? GL_UNSIGNED_INT : GL_INT);
    } else {
        *value = pname == GL_IMPLEMENTATION_COLOR_READ_FORMAT ? GL_BGRA : GL_UNSIGNED_BYTE;
    }
    return true;
}

void mglGetFramebufferParameteriv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
    Framebuffer *fbo = NULL;

    if (!params) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    switch(target) {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
            fbo = (ctx->state.framebuffer);
            break;
        case GL_READ_FRAMEBUFFER:
            fbo = (ctx->state.readbuffer);
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch (pname) {
        case GL_FRAMEBUFFER_DEFAULT_WIDTH:
            *params = fbo ? fbo->default_width : 0;
            break;
        case GL_FRAMEBUFFER_DEFAULT_HEIGHT:
            *params = fbo ? fbo->default_height : 0;
            break;
        case GL_FRAMEBUFFER_DEFAULT_LAYERS:
            *params = fbo ? fbo->default_layers : 0;
            break;
        case GL_FRAMEBUFFER_DEFAULT_SAMPLES:
            *params = fbo ? fbo->default_samples : 0;
            break;
        case GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS:
            *params = fbo ? fbo->default_fixed_sample_locations : GL_TRUE;
            break;
        case GL_DOUBLEBUFFER:
            *params = fbo ? GL_FALSE : GL_TRUE;
            break;
        case GL_STEREO:
            *params = GL_FALSE;
            break;
        case GL_SAMPLE_BUFFERS:
        {
            GLuint samples = mglFramebufferSamples(fbo);
            *params = samples > 0u ? 1 : 0;
            break;
        }
        case GL_SAMPLES:
            *params = (GLint)mglFramebufferSamples(fbo);
            break;
        case GL_IMPLEMENTATION_COLOR_READ_FORMAT:
            *params = GL_BGRA;
            break;
        case GL_IMPLEMENTATION_COLOR_READ_TYPE:
            *params = GL_UNSIGNED_BYTE;
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
}

static GLboolean mglInvalidateFramebufferAttachmentIsValid(GLMContext ctx, Framebuffer *fbo, GLenum attachment)
{
    if (!fbo) {
        return mglDefaultFramebufferAttachmentIsValid(attachment);
    }

    switch (attachment) {
        case GL_DEPTH_ATTACHMENT:
        case GL_STENCIL_ATTACHMENT:
        case GL_DEPTH_STENCIL_ATTACHMENT:
            return GL_TRUE;
        default:
            return mglColorAttachmentIndex(ctx, attachment, NULL) ? GL_TRUE : GL_FALSE;
    }
}

static GLboolean mglValidateInvalidateFramebufferAttachments(GLMContext ctx,
                                                            GLenum target,
                                                            GLsizei numAttachments,
                                                            const GLenum *attachments)
{
    Framebuffer *fbo = currentFBOForType(ctx, target);

    for (GLsizei i = 0; i < numAttachments; ++i) {
        if (!mglInvalidateFramebufferAttachmentIsValid(ctx, fbo, attachments[i])) {
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, GL_FALSE);
        }
    }

    return GL_TRUE;
}

/* Invalidate is a hint. Keep draw ordering, but do not carry a discard
 * decision to a later pass: uploads, copies, or writes through texture
 * views can redefine the invalidated image before that pass begins. */
static void mglRecordFramebufferInvalidateHints(GLMContext ctx,
                                                Framebuffer *fbo,
                                                GLsizei numAttachments,
                                                const GLenum *attachments)
{
    if (!ctx || numAttachments <= 0 || !attachments) {
        return;
    }
    if (fbo && ctx->pending_tex_clear.active) {
        mglFlushPendingFBOClears(ctx, fbo);
    }
    if (fbo && fbo->invalidated_epoch != ctx->tex_write_epoch) {
        fbo->invalidated_color_mask = 0u;
        fbo->invalidated_depth = 0u;
        fbo->invalidated_stencil = 0u;
    }
    MGLPayloadInvalidate inv;
    memset(&inv, 0, sizeof(inv));
    bool any_inv = false;
    if (!fbo || fbo->name == 0u) {
        inv.is_default_fbo = 1u;
        for (GLsizei i = 0; i < numAttachments; ++i) {
            GLenum att = attachments[i];
            if (att == GL_COLOR) {
                inv.color_mask |= 1u;
                any_inv = true;
            } else if (att == GL_DEPTH) {
                inv.depth_invalidate = 1u;
                any_inv = true;
            } else if (att == GL_STENCIL) {
                inv.stencil_invalidate = 1u;
                any_inv = true;
            }
        }
    } else {
        for (GLsizei i = 0; i < numAttachments; ++i) {
            GLenum att = attachments[i];
            if (att >= GL_COLOR_ATTACHMENT0 &&
                att < (GLenum)(GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)) {
                GLuint idx = (GLuint)(att - GL_COLOR_ATTACHMENT0);
                fbo->invalidated_color_mask |= (1u << idx);
                fbo->color_attachments[idx].clear_bitmask &= ~GL_COLOR_BUFFER_BIT;
                if (idx < 8u) {
                    Texture *t = mglAttachmentBackingTexture(&fbo->color_attachments[idx]);
                    uint32_t rid = t ? mglRenderTextureResourceId(t) : 0u;
                    if (rid != MGL_RESOURCE_ID_INVALID &&
                        !(fbo->color_attachments[idx].textarget == GL_TEXTURE_3D ||
                          (t && t->target == GL_TEXTURE_3D))) {
                        inv.color_mask |= (1u << idx);
                        inv.color[idx].tex_id = (MGLResourceId)rid;
                        inv.color[idx].level = (uint32_t)fbo->color_attachments[idx].level;
                        uint32_t layer = (uint32_t)fbo->color_attachments[idx].layer;
                        if (fbo->color_attachments[idx].textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X &&
                            fbo->color_attachments[idx].textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) {
                            layer = (uint32_t)(fbo->color_attachments[idx].textarget -
                                               GL_TEXTURE_CUBE_MAP_POSITIVE_X);
                        }
                        inv.color[idx].layer = layer;
                        any_inv = true;
                    }
                }
            } else if (att == GL_DEPTH_ATTACHMENT) {
                fbo->invalidated_depth = 1u;
                fbo->depth.clear_bitmask &= ~GL_DEPTH_BUFFER_BIT;
                Texture *t = mglAttachmentBackingTexture(&fbo->depth);
                uint32_t rid = t ? mglRenderTextureResourceId(t) : 0u;
                if (rid != MGL_RESOURCE_ID_INVALID) {
                    inv.depth_invalidate = 1u;
                    inv.depth.tex_id = (MGLResourceId)rid;
                    inv.depth.level = (uint32_t)fbo->depth.level;
                    inv.depth.layer = (uint32_t)fbo->depth.layer;
                    any_inv = true;
                }
            } else if (att == GL_STENCIL_ATTACHMENT) {
                fbo->invalidated_stencil = 1u;
                fbo->stencil.clear_bitmask &= ~GL_STENCIL_BUFFER_BIT;
                Texture *t = mglAttachmentBackingTexture(&fbo->stencil);
                uint32_t rid = t ? mglRenderTextureResourceId(t) : 0u;
                if (rid != MGL_RESOURCE_ID_INVALID) {
                    inv.stencil_invalidate = 1u;
                    inv.stencil.tex_id = (MGLResourceId)rid;
                    inv.stencil.level = (uint32_t)fbo->stencil.level;
                    inv.stencil.layer = (uint32_t)fbo->stencil.layer;
                    any_inv = true;
                }
            } else if (att == GL_DEPTH_STENCIL_ATTACHMENT) {
                fbo->invalidated_depth = 1u;
                fbo->invalidated_stencil = 1u;
                fbo->depth.clear_bitmask &= ~GL_DEPTH_BUFFER_BIT;
                fbo->stencil.clear_bitmask &= ~GL_STENCIL_BUFFER_BIT;
                Texture *td = mglAttachmentBackingTexture(&fbo->depth);
                uint32_t ridd = td ? mglRenderTextureResourceId(td) : 0u;
                if (ridd != MGL_RESOURCE_ID_INVALID) {
                    inv.depth_invalidate = 1u;
                    inv.depth.tex_id = (MGLResourceId)ridd;
                    inv.depth.level = (uint32_t)fbo->depth.level;
                    inv.depth.layer = (uint32_t)fbo->depth.layer;
                    any_inv = true;
                }
                Texture *ts = mglAttachmentBackingTexture(&fbo->stencil);
                uint32_t rids = ts ? mglRenderTextureResourceId(ts) : 0u;
                if (rids != MGL_RESOURCE_ID_INVALID) {
                    inv.stencil_invalidate = 1u;
                    inv.stencil.tex_id = (MGLResourceId)rids;
                    inv.stencil.level = (uint32_t)fbo->stencil.level;
                    inv.stencil.layer = (uint32_t)fbo->stencil.layer;
                    any_inv = true;
                }
            }
        }
        fbo->invalidated_epoch = ctx->tex_write_epoch;
    }
    if (any_inv && ctx->fe_recorder) {
        (void)mglRecPushInvalidateFramebuffer(ctx->fe_recorder, &inv);
    }
}

static void mglFlushForFramebufferInvalidate(GLMContext ctx,
                                             GLsizei numAttachments)
{
    (void)ctx;
    if (numAttachments == 0) {
        return;
    }
    MGL_PERF_INC(g_mglInvalidateFramebufferSinceSwap);
}

void mglInvalidateFramebuffer(GLMContext ctx, GLenum target, GLsizei numAttachments, const GLenum *attachments)
{
    switch (target) {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
        case GL_READ_FRAMEBUFFER:
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    if (numAttachments < 0 || (numAttachments > 0 && !attachments)) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (!mglValidateInvalidateFramebufferAttachments(ctx, target, numAttachments, attachments)) {
        return;
    }

    mglFlushForFramebufferInvalidate(ctx, numAttachments);
    mglRecordFramebufferInvalidateHints(ctx, currentFBOForType(ctx, target),
                                        numAttachments, attachments);
}

void mglInvalidateSubFramebuffer(GLMContext ctx, GLenum target, GLsizei numAttachments, const GLenum *attachments, GLint x, GLint y, GLsizei width, GLsizei height)
{
    switch (target) {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
        case GL_READ_FRAMEBUFFER:
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    if (numAttachments < 0 || (numAttachments > 0 && !attachments) || width < 0 || height < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (!mglValidateInvalidateFramebufferAttachments(ctx, target, numAttachments, attachments)) {
        return;
    }

    (void)x;
    (void)y;
    (void)width;
    (void)height;
    mglFlushForFramebufferInvalidate(ctx, numAttachments);
}

void mglCreateFramebuffers(GLMContext ctx, GLsizei n, GLuint *framebuffers)
{
    if (n < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (n > 0 && !framebuffers) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    for (GLsizei i = 0; i < n; ++i) {
        GLuint name = getNewName(&(ctx->objects.framebuffer_table));
        Framebuffer *fbo = newFramebuffer(ctx, name);
        insertHashElement(&(ctx->objects.framebuffer_table), name, fbo);
        framebuffers[i] = name;
    }
}

void mglNamedFramebufferRenderbuffer(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer)
{
    Framebuffer *fbo = findFrameBuffer(ctx, framebuffer);

    if (framebuffer == 0u || !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryDrawBinding(ctx, fbo);
    mglFramebufferRenderbuffer(ctx, GL_DRAW_FRAMEBUFFER, attachment, renderbuffertarget, renderbuffer);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

void mglNamedFramebufferParameteri(GLMContext ctx, GLuint framebuffer, GLenum pname, GLint param)
{
    Framebuffer *fbo = findFrameBuffer(ctx, framebuffer);

    if (framebuffer == 0u || !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    switch(pname) {
        case GL_FRAMEBUFFER_DEFAULT_WIDTH:
            if (param < 0) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            fbo->default_width = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_HEIGHT:
            if (param < 0) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            fbo->default_height = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_LAYERS:
        case GL_FRAMEBUFFER_DEFAULT_SAMPLES:
            if (!mglDefaultFramebufferParamValid(ctx, pname, param)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            if (pname == GL_FRAMEBUFFER_DEFAULT_LAYERS)
                fbo->default_layers = param;
            else
                fbo->default_samples = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS:
            fbo->default_fixed_sample_locations = param ? GL_TRUE : GL_FALSE;
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    fbo->dirty_bits |= DIRTY_FBO_BINDING;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

void mglNamedFramebufferTexture(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLuint texture, GLint level)
{
    Framebuffer *fbo = findFrameBuffer(ctx, framebuffer);

    if (framebuffer == 0u || !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryDrawBinding(ctx, fbo);
    framebufferTexture(ctx, GL_DRAW_FRAMEBUFFER, GL_NONE, attachment, GL_NONE, texture, level, 0);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

void mglNamedFramebufferTextureLayer(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLuint texture, GLint level, GLint layer)
{
    Framebuffer *fbo = findFrameBuffer(ctx, framebuffer);

    if (framebuffer == 0u || !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    GLenum validation_error = mglFramebufferTextureLayerObjectError(ctx, texture,
                                                                    level, layer,
                                                                    NULL);
    if (validation_error != GL_NO_ERROR) {
        ERROR_RETURN(validation_error);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryDrawBinding(ctx, fbo);
    framebufferTexture(ctx, GL_DRAW_FRAMEBUFFER, GL_TEXTURE_3D, attachment, GL_NONE, texture, level, layer);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

void mglNamedFramebufferDrawBuffer(GLMContext ctx, GLuint framebuffer, GLenum buf)
{
    mglNamedFramebufferDrawBuffers(ctx, framebuffer, 1, &buf);
}

void mglNamedFramebufferDrawBuffers(GLMContext ctx, GLuint framebuffer, GLsizei n, const GLenum *bufs)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;

    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (n < 0 || n > (GLsizei)mglFramebufferMaxDrawBuffers(ctx)) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (n > 0 && !bufs) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    GLbitfield seenColorAttachments = 0u;
    for (GLsizei i = 0; i < n; ++i) {
        GLenum buf = bufs[i];
        if (buf == GL_NONE) {
            continue;
        }

        /* FRONT/LEFT/RIGHT/FRONT_AND_BACK: INVALID_ENUM on both FBO and
         * default FB (they expand to multiple buffers). */
        if (mglIsDrawBuffersMultiBufferToken(buf)) {
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
        }

        if (fbo) {
            if (mglFramebufferBufferIsColorAttachment(ctx, buf)) {
                GLuint attachmentIndex = (GLuint)(buf - GL_COLOR_ATTACHMENT0);
                GLbitfield attachmentBit = (GLbitfield)(1u << attachmentIndex);
                if (seenColorAttachments & attachmentBit) {
                    ERROR_RETURN(GL_INVALID_OPERATION);
                    return;
                }
                seenColorAttachments |= attachmentBit;
                continue;
            }
            /* Known default-FB tokens on an FBO → INVALID_OPERATION;
             * anything else → INVALID_ENUM (CTS draw_read_buffers_errors). */
            ERROR_RETURN(mglIsDefaultFramebufferColorBuffer(buf)
                             ? GL_INVALID_OPERATION
                             : GL_INVALID_ENUM);
            return;
        }

        if (mglFramebufferBufferIsColorAttachment(ctx, buf)) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
        if (buf == GL_BACK) {
            if (n != 1) {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
            continue;
        }
        switch (buf) {
            case GL_FRONT_LEFT:
            case GL_FRONT_RIGHT:
            case GL_BACK_LEFT:
            case GL_BACK_RIGHT:
                break;
            default:
                ERROR_RETURN(GL_INVALID_ENUM);
                return;
        }
    }

    GLenum *drawBuffers = fbo ? fbo->draw_buffers : (ctx->state.default_draw_buffers);
    GLsizei *drawBufferCount = fbo ? &fbo->draw_buffer_count : &(ctx->state.default_draw_buffer_count);
    GLuint *drawBuffer = fbo ? &fbo->draw_buffer : &(ctx->state.default_draw_buffer);
    GLboolean changed = (*drawBufferCount != n);

    for (GLsizei i = 0; !changed && i < n; ++i) {
        if (drawBuffers[i] != bufs[i]) {
            changed = GL_TRUE;
        }
    }
    for (GLsizei i = n; !changed && i < (GLsizei)MAX_COLOR_ATTACHMENTS; ++i) {
        if (drawBuffers[i] != GL_NONE) {
            changed = GL_TRUE;
        }
    }

    (void)changed;
    for (GLsizei i = 0; i < n; ++i) {
        drawBuffers[i] = bufs[i];
    }
    for (GLsizei i = n; i < (GLsizei)MAX_COLOR_ATTACHMENTS; ++i) {
        drawBuffers[i] = GL_NONE;
    }
    *drawBufferCount = n;
    *drawBuffer = (n > 0) ? bufs[0] : GL_NONE;

    if (fbo == (ctx->state.framebuffer)) {
        (ctx->state.draw_buffer) = *drawBuffer;
        (ctx->state.draw_buffer_count) = *drawBufferCount;
        for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; ++i) {
            (ctx->state.draw_buffers)[i] = drawBuffers[i];
        }
    }

    if (fbo) {
        fbo->dirty_bits |= DIRTY_FBO_BINDING;
        fbo->fbo_attachment_generation++;
    }
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER | MGL_FE_DIRTY_RENDER_STATE);
    if ((ctx->state.framebuffer) != NULL) {
        mglContextSyncFeBlocks(ctx, 1u << 8 /* MGL_BLK_FRAMEBUFFER */);
    } else {
        ctx->fe_synced_fbo_has_drawable = false;
        ctx->fe_synced_def_fb_epoch = 0ull;
    }
}

void mglNamedFramebufferReadBuffer(GLMContext ctx, GLuint framebuffer, GLenum src)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;
    GLenum *readBuffer = NULL;

    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (fbo) {
        if (src == GL_NONE || mglFramebufferBufferIsColorAttachment(ctx, src)) {
            readBuffer = &fbo->read_buffer;
        } else if (mglIsDefaultFramebufferColorBuffer(src) ||
                   (src >= GL_COLOR_ATTACHMENT0 &&
                    src <= GL_COLOR_ATTACHMENT31)) {
            /* Table-17.4 token, or COLOR_ATTACHMENTm past MAX → OPERATION. */
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        } else {
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
        }
    } else {
        if (src >= GL_COLOR_ATTACHMENT0 && src <= GL_COLOR_ATTACHMENT31) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
        if (!mglIsDefaultFramebufferColorBuffer(src)) {
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
        }
        readBuffer = &(ctx->state.default_read_buffer);
    }

    if (readBuffer && *readBuffer != src) {
        *readBuffer = src;
    }

    if (fbo == (ctx->state.readbuffer)) {
        (ctx->state.read_buffer) = src;
    } else if (!fbo && !(ctx->state.readbuffer)) {
        (ctx->state.read_buffer) = src;
    }

}

static GLboolean mglValidateInvalidateAttachments(GLMContext ctx, GLboolean isFbo,
                                                  GLsizei numAttachments,
                                                  const GLenum *attachments)
{
    GLuint maxColor = ctx ? (ctx->state.max_color_attachments) : MAX_COLOR_ATTACHMENTS;
    if (maxColor > MAX_COLOR_ATTACHMENTS)
        maxColor = MAX_COLOR_ATTACHMENTS;

    for (GLsizei i = 0; i < numAttachments; ++i) {
        GLenum a = attachments[i];
        if (isFbo) {
            if (a == GL_DEPTH_ATTACHMENT || a == GL_STENCIL_ATTACHMENT ||
                a == GL_DEPTH_STENCIL_ATTACHMENT) {
                continue;
            }
            if (a >= GL_COLOR_ATTACHMENT0 && a <= GL_COLOR_ATTACHMENT31) {
                if (a >= (GL_COLOR_ATTACHMENT0 + maxColor)) {
                    ERROR_RETURN_VALUE(GL_INVALID_OPERATION, GL_FALSE);
                }
                continue;
            }
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, GL_FALSE);
        } else {
            switch (a) {
                case GL_FRONT_LEFT:
                case GL_FRONT_RIGHT:
                case GL_BACK_LEFT:
                case GL_BACK_RIGHT:
                case GL_COLOR:
                case GL_DEPTH:
                case GL_STENCIL:
                    break;
                default:
                    ERROR_RETURN_VALUE(GL_INVALID_ENUM, GL_FALSE);
            }
        }
    }
    return GL_TRUE;
}

void mglInvalidateNamedFramebufferData(GLMContext ctx, GLuint framebuffer, GLsizei numAttachments, const GLenum *attachments)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;
    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (numAttachments < 0 || (numAttachments > 0 && !attachments)) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (numAttachments > 0 &&
        !mglValidateInvalidateAttachments(ctx, fbo != NULL, numAttachments,
                                          attachments)) {
        return;
    }
    mglFlushForFramebufferInvalidate(ctx, numAttachments);
    mglRecordFramebufferInvalidateHints(ctx, fbo, numAttachments, attachments);
}

void mglInvalidateNamedFramebufferSubData(GLMContext ctx, GLuint framebuffer, GLsizei numAttachments, const GLenum *attachments, GLint x, GLint y, GLsizei width, GLsizei height)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;
    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (numAttachments < 0 || (numAttachments > 0 && !attachments) || width < 0 || height < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (numAttachments > 0 &&
        !mglValidateInvalidateAttachments(ctx, fbo != NULL, numAttachments,
                                          attachments)) {
        return;
    }

    (void)x;
    (void)y;
    (void)width;
    (void)height;
    mglFlushForFramebufferInvalidate(ctx, numAttachments);
}

void mglClearNamedFramebufferiv(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, const GLint *value)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;
    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryDrawBinding(ctx, fbo);
    mglClearBufferiv(ctx, buffer, drawbuffer, value);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

void mglClearNamedFramebufferuiv(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, const GLuint *value)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;
    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryDrawBinding(ctx, fbo);
    mglClearBufferuiv(ctx, buffer, drawbuffer, value);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

void mglClearNamedFramebufferfv(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, const GLfloat *value)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;
    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryDrawBinding(ctx, fbo);
    mglClearBufferfv(ctx, buffer, drawbuffer, value);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

void mglClearNamedFramebufferfi(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, GLfloat depth, GLint stencil)
{
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;
    if (framebuffer != 0u && !fbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryDrawBinding(ctx, fbo);
    mglClearBufferfi(ctx, buffer, drawbuffer, depth, stencil);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

void mglBlitNamedFramebuffer(GLMContext ctx, GLuint readFramebuffer, GLuint drawFramebuffer, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter)
{
    Framebuffer *readFbo = readFramebuffer ? findFrameBuffer(ctx, readFramebuffer) : NULL;
    Framebuffer *drawFbo = drawFramebuffer ? findFrameBuffer(ctx, drawFramebuffer) : NULL;

    if ((readFramebuffer != 0u && !readFbo) ||
        (drawFramebuffer != 0u && !drawFbo)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    MGLFramebufferBindingSnapshot snapshot;
    mglFramebufferCaptureBindingSnapshot(ctx, &snapshot);
    mglFramebufferUseTemporaryReadDrawBinding(ctx, readFbo, drawFbo);
    mglBlitFramebuffer(ctx, srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask, filter);
    mglFramebufferRestoreBindingSnapshot(ctx, &snapshot);
}

GLenum  mglCheckNamedFramebufferStatus(GLMContext ctx, GLuint framebuffer, GLenum target)
{
    Framebuffer *fbo = NULL;

    switch (target) {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
        case GL_READ_FRAMEBUFFER:
            break;
        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, 0);
    }

    if (framebuffer != 0u) {
        fbo = findFrameBuffer(ctx, framebuffer);
        if (!fbo) {
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, 0);
        }
    }

    return mglCheckFramebufferStatusForObject(ctx, fbo);
}

void mglGetNamedFramebufferParameteriv(GLMContext ctx, GLuint framebuffer, GLenum pname, GLint *param)
{
    Framebuffer *fbo = NULL;

    if (!param) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (framebuffer != 0u) {
        fbo = findFrameBuffer(ctx, framebuffer);
        if (!fbo) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
    }

    switch (pname) {
        case GL_FRAMEBUFFER_DEFAULT_WIDTH:
        case GL_FRAMEBUFFER_DEFAULT_HEIGHT:
        case GL_FRAMEBUFFER_DEFAULT_LAYERS:
        case GL_FRAMEBUFFER_DEFAULT_SAMPLES:
        case GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS:
            /* Default FB only allows DOUBLEBUFFER / STEREO / SAMPLES /
             * SAMPLE_BUFFERS / IMPLEMENTATION_COLOR_READ_*. */
            if (!fbo) {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
            if (pname == GL_FRAMEBUFFER_DEFAULT_WIDTH)
                *param = fbo->default_width;
            else if (pname == GL_FRAMEBUFFER_DEFAULT_HEIGHT)
                *param = fbo->default_height;
            else if (pname == GL_FRAMEBUFFER_DEFAULT_LAYERS)
                *param = fbo->default_layers;
            else if (pname == GL_FRAMEBUFFER_DEFAULT_SAMPLES)
                *param = fbo->default_samples;
            else
                *param = fbo->default_fixed_sample_locations;
            break;
        case GL_DOUBLEBUFFER:
            *param = fbo ? GL_FALSE : GL_TRUE;
            break;
        case GL_STEREO:
            *param = GL_FALSE;
            break;
        case GL_SAMPLE_BUFFERS:
        {
            GLuint samples = mglFramebufferSamples(fbo);
            *param = samples > 0u ? 1 : 0;
            break;
        }
        case GL_SAMPLES:
            *param = (GLint)mglFramebufferSamples(fbo);
            break;
        case GL_IMPLEMENTATION_COLOR_READ_FORMAT:
            *param = GL_BGRA;
            break;
        case GL_IMPLEMENTATION_COLOR_READ_TYPE:
            *param = GL_UNSIGNED_BYTE;
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
}

void mglCreateRenderbuffers(GLMContext ctx, GLsizei n, GLuint *renderbuffers)
{
    if (n < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (n > 0 && !renderbuffers) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    for (GLsizei i = 0; i < n; ++i) {
        GLuint name = getNewName(&(ctx->objects.renderbuffer_table));
        Renderbuffer *rbo = newRenderbuffer(ctx, name);
        insertHashElement(&(ctx->objects.renderbuffer_table), name, rbo);
        renderbuffers[i] = name;
    }
}

void mglNamedRenderbufferStorage(GLMContext ctx, GLuint renderbuffer, GLenum internalformat, GLsizei width, GLsizei height)
{
    Renderbuffer *rbo = findRenderbuffer(ctx, renderbuffer);
    if (renderbuffer == 0u || !rbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (width < 0 || height < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    GLenum validation_error = mglRenderbufferStorageValidationError(ctx, 0, internalformat);
    if (validation_error != GL_NO_ERROR) {
        ERROR_RETURN(validation_error);
        return;
    }

    Texture *tex = newTexObj(ctx, GL_RENDERBUFFER);
    if (!tex) {
        ERROR_RETURN(GL_OUT_OF_MEMORY);
        return;
    }

    createTextureLevel(ctx, tex, 0, 0, false, internalformat, width, height, 1, 0, 0, NULL, false);
    tex->access = GL_READ_WRITE;
    tex->is_render_target = true;
    tex->num_levels = 1u;
    tex->mipmap_levels = 1u;
    rbo->tex = tex;
    rbo->dirty_bits |= DIRTY_RENDBUF_TEX;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

void mglNamedRenderbufferStorageMultisample(GLMContext ctx, GLuint renderbuffer, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height)
{
    if (samples < 0 || width < 0 || height < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    GLenum validation_error = mglRenderbufferStorageValidationError(ctx, samples, internalformat);
    if (validation_error != GL_NO_ERROR) {
        ERROR_RETURN(validation_error);
        return;
    }
    Renderbuffer *rbo = findRenderbuffer(ctx, renderbuffer);
    if (renderbuffer == 0u || !rbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    /* Same sequence as mglRenderbufferStorageMultisample: allocate, stamp
     * samples, drop any single-sample Metal backing so the next FBO bind
     * rebuilds as Multisample / array-emulated planes. */
    mglNamedRenderbufferStorage(ctx, renderbuffer, internalformat, width, height);
    if (rbo->tex) {
        Texture *tex = rbo->tex;
        tex->samples = mglRenderbufferStorageSamples(ctx, samples);
        mglRenderTextureDropBacking(tex);
        tex->dirty_bits |= DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA;
    }
}

void mglGetNamedRenderbufferParameteriv(GLMContext ctx, GLuint renderbuffer, GLenum pname, GLint *params)
{
    Renderbuffer *saved = (ctx->state.renderbuffer);
    Renderbuffer *rbo = findRenderbuffer(ctx, renderbuffer);

    if (!params) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (renderbuffer == 0u || !rbo) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    (ctx->state.renderbuffer) = rbo;
    mglGetRenderbufferParameteriv(ctx, GL_RENDERBUFFER, pname, params);
    (ctx->state.renderbuffer) = saved;
}

uint32_t mglFramebufferMultisampleLayerStride(const Framebuffer *fbo)
{
    if (!fbo) {
        return 1u;
    }
    for (GLuint i = 0u; i < MAX_COLOR_ATTACHMENTS; i++) {
        const FBOAttachment *attachment = &fbo->color_attachments[i];
        const uint32_t stride = mglRenderMSAAArrayLayerStride(
            attachment->layered ? 1 : 0, (uint32_t)attachment->textarget);
        if (stride > 1u) {
            return stride;
        }
    }
    const uint32_t depth_stride = mglRenderMSAAArrayLayerStride(
        fbo->depth.layered ? 1 : 0, (uint32_t)fbo->depth.textarget);
    if (depth_stride > 1u) {
        return depth_stride;
    }
    return mglRenderMSAAArrayLayerStride(
        fbo->stencil.layered ? 1 : 0, (uint32_t)fbo->stencil.textarget);
}

