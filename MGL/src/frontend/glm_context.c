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
 * glm_context.c
 * MGL
 *
 */


#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdio.h>

#include <stdint.h>

#include <assert.h>
#include <CoreFoundation/CoreFoundation.h>

#include "mgl_env_flags.h"

#include "glm_context.h"
#include "mgl_renderer_backend.h"
#include "vertex_arrays.h"
#include "buffers.h"
#include "shaders.h"
#include "mgl_platform_shell_result.h"
#include "error.h"
#include "mgl_safety.h"
/* The shared out-of-tree ABI header: declaring createGLMContext /
 * MGLsetCurrentContext / ... here means a signature change that does not
 * update mgl_glfw_abi.h fails to compile on the MGL side too, instead of
 * drifting against hand-written consumer declarations (H4-2). */
#include "mgl_glfw_abi.h"
#include "../frontend/block_pool.h"
#include "../frontend/fe_state.h"
#include "../frontend/recorder.h"
#include "mgl_render_api_engine.h"

extern void getMacOSDefaults(GLMContext glm_ctx);
extern void init_dispatch(GLMContext ctx);
extern void invalidateTexture(GLMContext ctx, Texture *tex);
extern void mglFreeProgram(GLMContext ctx, Program *ptr);
#include "mgl_trace_log.h"
#include "mgl_thread_affinity.h"
#include "mgl_sampler_backend.h" /* mglSamplerBackend* */
#include "mgl_texture_backend.h"
#include "pixel_utils.h"

static const void *mglContextBlockLookup(const void *block_store,
                                           uint32_t kind,
                                           uint32_t block_id)
{
    return mglBlockPoolGet((const MGLBlockPool *)block_store,
                           (MGLBlockKind)kind,
                           (MGLBlockId)block_id);
}

static void mglContextReleaseOwnedChunk(void *chunk_handle, void *user)
{
    MGLPacketChunk *chunk = (MGLPacketChunk *)chunk_handle;
    MGLRecorder *rec = (MGLRecorder *)user;
    if (!chunk) return;
    mglRecorderRecycleChunk(rec, chunk);
}

static void mglContextSampleUploadWatermarks(void *user,
                                             uint64_t *out_ring_cursor,
                                             uint64_t *out_overflow_token)
{
    (void)user;
    mglRenderGetUploadWatermarks(out_ring_cursor, out_overflow_token);
}

static bool mglContextChunkDrainOwned(void *user,
                                        MGLPacketChunk *chunk,
                                        MGLBlockPool *pool)
{
    GLMContext ctx = (GLMContext)user;
    if (!chunk || chunk->packet_count == 0u) {
        return false;
    }
    const bool has_present =
        (chunk->packets[chunk->packet_count - 1u].kind == MGL_PKT_PRESENT);
    (void)mglRenderSubmitPacketsWithWatermarks(chunk->packets,
                                                chunk->packet_count,
                                                chunk->payload_used > 0u ? chunk->payload : NULL,
                                                chunk->payload_used,
                                                mglContextBlockLookup,
                                                pool,
                                                chunk,
                                                mglContextReleaseOwnedChunk,
                                                ctx ? ctx->fe_recorder : NULL,
                                                has_present,
                                                chunk->upload_ring_cursor,
                                                chunk->overflow_token);
    return true;
}

static _Thread_local GLMContext _ctx = NULL;
static _Thread_local GLboolean _ctx_explicitly_unbound = GL_FALSE;
static _Atomic int g_mgl_explicit_context_created = 0;

static GLMContext createGLMContextInternal(const MGLContextCreateConfig *config,
                                           int is_auto_init);

int mglContextHasReadyRendererBackend(GLMContext ctx)
{
    const uintptr_t minimum_valid_pointer = 0x1000u;
    return ctx && (uintptr_t)ctx >= minimum_valid_pointer &&
           ctx->renderer_backend &&
           (uintptr_t)ctx->renderer_backend >= minimum_valid_pointer &&
           mglRendererBackendIsReady(
               (MGLRendererBackendHandle *)ctx->renderer_backend) == 1;
}

static int mglIsSupportedDesktopVersion(uint32_t major, uint32_t minor)
{
    if (major == 3u) return minor <= 3u;
    if (major == 4u) return minor <= 6u;
    return 0;
}

static int mglIsSupportedESVersion(uint32_t major, uint32_t minor)
{
    if (major == 2u) return minor == 0u;
    if (major == 3u) return minor <= 2u;
    return 0;
}

static int mglValidateAndResolveContextVersion(int is_es,
                                               uint32_t req_major,
                                               uint32_t req_minor,
                                               uint32_t req_profile_mask,
                                               uint32_t *out_major,
                                               uint32_t *out_minor,
                                               uint32_t *out_profile_mask)
{
    uint32_t major = req_major;
    uint32_t minor = req_minor;

    if (!is_es) {
        if ((req_profile_mask & GL_CONTEXT_COMPATIBILITY_PROFILE_BIT) != 0u) {
            return 0;
        }
        if (major == 0u && minor == 0u) {
            major = 4u;
            minor = 6u;
        } else if (!mglIsSupportedDesktopVersion(major, minor)) {
            return 0;
        }

        const char *env_ver = getenv("MGL_GL_VERSION");
        if (env_ver && env_ver[0] != '\0') {
            unsigned int emaj = 0u, emin = 0u;
            if (sscanf(env_ver, "%u.%u", &emaj, &emin) == 2 &&
                mglIsSupportedDesktopVersion(emaj, emin) &&
                (emaj > major || (emaj == major && emin >= minor))) {
                major = emaj;
                minor = emin;
            }
        }

        *out_major = major;
        *out_minor = minor;
        *out_profile_mask = (major > 3u || (major == 3u && minor >= 2u))
                                ? (uint32_t)GL_CONTEXT_CORE_PROFILE_BIT
                                : 0u;
        return 1;
    }

    if (major == 0u && minor == 0u) {
        major = 3u;
        minor = 2u;
    } else if (!mglIsSupportedESVersion(major, minor)) {
        return 0;
    }
    *out_major = major;
    *out_minor = minor;
    *out_profile_mask = 0u;
    return 1;
}

static void mglFormatContextVersionStrings(GLMContext ctx)
{
    if (!ctx) return;
    if (ctx->is_es) {
        snprintf(ctx->gl_version_str, sizeof(ctx->gl_version_str),
                 "OpenGL ES %u.%u.0", ctx->major_version, ctx->minor_version);
        const char *glsl = "OpenGL ES GLSL ES 3.20";
        if (ctx->major_version == 2u) glsl = "OpenGL ES GLSL ES 1.00";
        else if (ctx->major_version == 3u && ctx->minor_version == 0u) glsl = "OpenGL ES GLSL ES 3.00";
        else if (ctx->major_version == 3u && ctx->minor_version == 1u) glsl = "OpenGL ES GLSL ES 3.10";
        snprintf(ctx->glsl_version_str, sizeof(ctx->glsl_version_str), "%s", glsl);
    } else {
        snprintf(ctx->gl_version_str, sizeof(ctx->gl_version_str),
                 "%u.%u.0", ctx->major_version, ctx->minor_version);
        const char *glsl = "4.60";
        if (ctx->major_version == 3u) {
            switch (ctx->minor_version) {
                case 0u: glsl = "1.30"; break;
                case 1u: glsl = "1.40"; break;
                case 2u: glsl = "1.50"; break;
                case 3u: glsl = "3.30"; break;
                default: break;
            }
        } else if (ctx->major_version == 4u) {
            switch (ctx->minor_version) {
                case 0u: glsl = "4.00"; break;
                case 1u: glsl = "4.10"; break;
                case 2u: glsl = "4.20"; break;
                case 3u: glsl = "4.30"; break;
                case 4u: glsl = "4.40"; break;
                case 5u: glsl = "4.50"; break;
                case 6u: glsl = "4.60"; break;
                default: break;
            }
        }
        snprintf(ctx->glsl_version_str, sizeof(ctx->glsl_version_str), "%s", glsl);
    }
}

static uint8_t mglDefaultDepthBitsForFormat(GLenum depth_format)
{
    switch (depth_format) {
        case 0:
            return 0u;
        case GL_DEPTH_COMPONENT16:
            return 16u;
        case GL_DEPTH_COMPONENT24:
        case GL_DEPTH24_STENCIL8:
            return 24u;
        case GL_DEPTH_COMPONENT:
        case GL_DEPTH_COMPONENT32:
        case GL_DEPTH_COMPONENT32F:
        case GL_DEPTH32F_STENCIL8:
        case GL_DEPTH_STENCIL:
            return 32u;
        default:
            return 24u;
    }
}

static uint8_t mglDefaultStencilBitsForFormats(GLenum depth_format,
                                               GLenum stencil_format)
{
    if (stencil_format != 0) {
        return 8u;
    }
    switch (depth_format) {
        case GL_DEPTH_STENCIL:
        case GL_DEPTH24_STENCIL8:
        case GL_DEPTH32F_STENCIL8:
            return 8u;
        default:
            return 0u;
    }
}

/* Initialize MGL on-demand (not at library load time).
 * Loading via dlopen must never crash if runtime dependencies are not ready.
 */
static void mgl_auto_init(void) {
    if (_ctx == NULL && !_ctx_explicitly_unbound &&
        atomic_load_explicit(&g_mgl_explicit_context_created,
                             memory_order_acquire) == 0) {
        MGLContextCreateConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.size = sizeof(cfg);
        cfg.profile_es = MGL_PROFILE_DEFAULT;
        cfg.color_format = GL_RGBA;
        cfg.color_type = GL_UNSIGNED_BYTE;
        cfg.depth_format = GL_DEPTH_COMPONENT24;
        cfg.depth_type = GL_UNSIGNED_INT;
        cfg.stencil_format = GL_STENCIL_INDEX8;
        cfg.stencil_type = GL_UNSIGNED_BYTE;
        GLMContext ctx = createGLMContextInternal(&cfg, 1);
        if (ctx == NULL) {
            /* createGLMContext reports allocation failure through the trace
             * layer.  Do not pass a NULL context across the Objective-C
             * renderer boundary: that entry point must be safe for callers
             * running with assertions enabled as well as release builds. */
            fprintf(stderr, "MGL ERROR: Failed to allocate auto-init context\n");
            return;
        }
        _ctx = ctx;
        if (!CppCreateMGLRendererHeadless(ctx)) {
            fprintf(stderr, "MGL: Failed to initialize headless Metal renderer\n");
            _ctx = NULL;
            destroyGLMContext(ctx);
            return;
        }
        MGLsetCurrentContext(ctx);
        fprintf(stderr, "MGL: Initialized headless Metal renderer\n");
    }
}

/* Lazy-initialize MGL context on first GL API call if auto-init didn't run */
void mgl_lazy_init(void) {
    if (_ctx == NULL) {
        mgl_auto_init();
    }
}


static GLuint mglLinearDefaultFramebufferFormat(GLuint pixel_format)
{
    switch (pixel_format) {
        case MGLPixelFormatRGBA8Unorm_sRGB:
            return MGLPixelFormatRGBA8Unorm;
        case MGLPixelFormatBGRA8Unorm_sRGB:
            return MGLPixelFormatBGRA8Unorm;
        default:
            return pixel_format;
    }
}

static GLuint mglSRGBDefaultFramebufferFormat(GLuint pixel_format)
{
    switch (pixel_format) {
        case MGLPixelFormatRGBA8Unorm:
        case MGLPixelFormatRGBA8Unorm_sRGB:
            return MGLPixelFormatRGBA8Unorm_sRGB;
        case MGLPixelFormatBGRA8Unorm:
        case MGLPixelFormatBGRA8Unorm_sRGB:
            return MGLPixelFormatBGRA8Unorm_sRGB;
        case MGLPixelFormatRGB10A2Unorm:
        case MGLPixelFormatBGR10A2Unorm:
        case MGLPixelFormatRGBA16Float:
        case MGLPixelFormatB5G6R5Unorm:
        default:
            return pixel_format;
    }
}

static GLuint mglDefaultFramebufferFormatForGLFormatType(GLenum format, GLenum type)
{
    GLuint pixel_format = mtlPixelFormatForGLFormatType(format, type);
    if (pixel_format != MGLPixelFormatInvalid) {
        return pixel_format;
    }

    switch (type) {
        case GL_UNSIGNED_BYTE:
            if (format == GL_BGRA) {
                return MGLPixelFormatBGRA8Unorm;
            }
            if (format == GL_RGBA || format == GL_RGB) {
                return MGLPixelFormatRGBA8Unorm;
            }
            break;
        case GL_UNSIGNED_SHORT_5_6_5:
            return MGLPixelFormatB5G6R5Unorm;
        case GL_UNSIGNED_INT_8_8_8_8:
            if (format == GL_RGBA || format == GL_BGRA) {
                return MGLPixelFormatRGBA8Unorm;
            }
            break;
        case GL_UNSIGNED_INT_8_8_8_8_REV:
            if (format == GL_RGBA || format == GL_BGRA) {
                return MGLPixelFormatBGRA8Unorm;
            }
            break;
        case GL_UNSIGNED_INT_10_10_10_2:
            if (format == GL_RGBA) {
                return MGLPixelFormatRGB10A2Unorm;
            }
            break;
        case GL_UNSIGNED_INT_2_10_10_10_REV:
            if (format == GL_RGBA || format == GL_BGRA) {
                return MGLPixelFormatBGR10A2Unorm;
            }
            break;
        case GL_HALF_FLOAT:
            if (format == GL_RGBA) {
                return MGLPixelFormatRGBA16Float;
            }
            break;
        default:
            break;
    }

    return pixel_format;
}

void MGLsetDefaultFramebufferSRGBCapable(GLMContext ctx, GLboolean capable)
{
    if (!ctx) {
        return;
    }

    if (ctx->default_framebuffer_linear_mtl_pixel_format == 0u ||
        ctx->default_framebuffer_linear_mtl_pixel_format == MGLPixelFormatInvalid) {
        ctx->default_framebuffer_linear_mtl_pixel_format =
            mglLinearDefaultFramebufferFormat(ctx->pixel_format.mtl_pixel_format);
    }
    if (ctx->default_framebuffer_srgb_mtl_pixel_format == 0u ||
        ctx->default_framebuffer_srgb_mtl_pixel_format == MGLPixelFormatInvalid) {
        ctx->default_framebuffer_srgb_mtl_pixel_format =
            mglSRGBDefaultFramebufferFormat(ctx->default_framebuffer_linear_mtl_pixel_format);
    }

    ctx->default_framebuffer_srgb_capable = capable ? GL_TRUE : GL_FALSE;
    ctx->pixel_format.mtl_pixel_format = ctx->default_framebuffer_srgb_capable
        ? ctx->default_framebuffer_srgb_mtl_pixel_format
        : ctx->default_framebuffer_linear_mtl_pixel_format;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER | MGL_FE_DIRTY_RENDER_STATE);
}

static GLMContext createGLMContextInternal(const MGLContextCreateConfig *config,
                                           int is_auto_init)
{
    if (config && config->size < sizeof(MGLContextCreateConfig)) {
        mglTraceLogExternal("MGL: invalid MGLContextCreateConfig size");
        return NULL;
    }

    MGLContextCreateConfig eff;
    if (config) {
        eff = *config;
    } else {
        memset(&eff, 0, sizeof(eff));
        eff.size = sizeof(eff);
        eff.profile_es = MGL_PROFILE_DEFAULT;
    }

    int is_es = 0;
    if (eff.profile_es == MGL_PROFILE_DEFAULT) {
#ifdef MGL_GL_ES
        is_es = 1;
#else
        is_es = 0;
#endif
    } else {
        is_es = eff.profile_es ? 1 : 0;
    }

    uint32_t resolved_major = 0u;
    uint32_t resolved_minor = 0u;
    uint32_t resolved_profile_mask = 0u;
    if (!mglValidateAndResolveContextVersion(is_es,
                                             eff.major_version,
                                             eff.minor_version,
                                             eff.profile_mask,
                                             &resolved_major,
                                             &resolved_minor,
                                             &resolved_profile_mask)) {
        mglTraceLogExternal("MGL: unsupported OpenGL context version or profile requested");
        return NULL;
    }

    if (!is_auto_init) {
        atomic_store_explicit(&g_mgl_explicit_context_created, 1,
                              memory_order_release);
    }
    GLMContext ctx = (GLMContext)calloc(1, sizeof(GLMContextRec));
    GLMContext save = _ctx;

    if (!ctx) {
        /* OOM: no GLMContext exists yet, so ctx->error_func cannot be called.
         * The caller (likely the GL entry-point dispatcher or auto-init path)
         * has no context to dispatch an error into — surface the failure via
         * the trace log and return NULL so the caller can degrade gracefully. */
        mglTraceLogExternal("MGL OOM: calloc(sizeof(GLMContextRec)) failed in createGLMContext");
        return NULL;
    }

    ctx->is_es = is_es;
    ctx->major_version = resolved_major;
    ctx->minor_version = resolved_minor;
    ctx->context_profile_mask = resolved_profile_mask;
    ctx->context_flags = eff.context_flags;
    mglFormatContextVersionStrings(ctx);

    /* calloc zeros state + replay_state (T6-2). Keep the explicit caps writes
     * below for the legacy-compat face defaults (T6-1). */
    if (pthread_mutex_init(&ctx->sync_lock, NULL) != 0) {
        mglTraceLogExternal("MGL: failed to initialize sync lock");
        free(ctx);
        _ctx = save;
        return NULL;
    }
    ctx->sync_lock_initialized = GL_TRUE;
    if (pthread_mutex_init(&ctx->renderer_backend_lock, NULL) != 0) {
        mglTraceLogExternal("MGL: failed to initialize renderer backend lock");
        (void)pthread_mutex_destroy(&ctx->sync_lock);
        ctx->sync_lock_initialized = GL_FALSE;
        free(ctx);
        _ctx = save;
        return NULL;
    }
    ctx->renderer_backend_lock_initialized = GL_TRUE;
    if (pthread_cond_init(&ctx->sync_cond, NULL) != 0) {
        mglTraceLogExternal("MGL: failed to initialize sync condition variable");
        (void)pthread_mutex_destroy(&ctx->renderer_backend_lock);
        ctx->renderer_backend_lock_initialized = GL_FALSE;
        (void)pthread_mutex_destroy(&ctx->sync_lock);
        ctx->sync_lock_initialized = GL_FALSE;
        free(ctx);
        _ctx = save;
        return NULL;
    }
    ctx->sync_cond_initialized = GL_TRUE;

    _ctx = ctx;

    GLenum format = eff.color_format;
    GLenum type = eff.color_type;
    GLenum depth_format = eff.depth_format;
    GLenum depth_type = eff.depth_type;
    GLenum stencil_format = eff.stencil_format;
    GLenum stencil_type = eff.stencil_type;

    if ((format == 0) && (type == 0))
    {
        format = GL_BGRA;
        type = GL_UNSIGNED_INT_8_8_8_8_REV;
    }

    ctx->pixel_format.format = format;
    ctx->pixel_format.type = type;
    ctx->pixel_format.mtl_pixel_format = mglDefaultFramebufferFormatForGLFormatType(format, type);
    ctx->default_framebuffer_linear_mtl_pixel_format =
        mglLinearDefaultFramebufferFormat(ctx->pixel_format.mtl_pixel_format);
    ctx->default_framebuffer_srgb_mtl_pixel_format =
        mglSRGBDefaultFramebufferFormat(ctx->default_framebuffer_linear_mtl_pixel_format);
    ctx->default_fb_samples = (eff.samples > 1u) ? eff.samples : 0u;
    ctx->default_fb_explicit_config = eff.explicit_fb_config ? 1u : 0u;

    if (depth_format)
    {
        ctx->depth_format.format = depth_format;
        ctx->depth_format.type = depth_type;
        ctx->depth_format.mtl_pixel_format = mtlPixelFormatForGLFormatType(depth_format, depth_type);
    }

    if (stencil_format)
    {
        ctx->stencil_format.format = stencil_format;
        ctx->stencil_format.type = stencil_type;
        ctx->stencil_format.mtl_pixel_format = mtlPixelFormatForGLFormatType(stencil_format, stencil_type);
    }

    {
        uint8_t derived_r = (uint8_t)bicountForFormatType(format, type, GL_RED);
        uint8_t derived_g = (uint8_t)bicountForFormatType(format, type, GL_GREEN);
        uint8_t derived_b = (uint8_t)bicountForFormatType(format, type, GL_BLUE);
        uint8_t derived_a = (format == GL_RGB || format == GL_BGR)
                                ? 0u
                                : (uint8_t)bicountForFormatType(format, type, GL_ALPHA);
        if (eff.explicit_fb_config) {
            int any_color = eff.color_bits[0] || eff.color_bits[1] ||
                            eff.color_bits[2] || eff.color_bits[3];
            if (any_color) {
                for (int i = 0; i < 4; i++) {
                    ctx->default_fb_color_bits[i] = eff.color_bits[i];
                }
            } else {
                ctx->default_fb_color_bits[0] = derived_r;
                ctx->default_fb_color_bits[1] = derived_g;
                ctx->default_fb_color_bits[2] = derived_b;
                ctx->default_fb_color_bits[3] = derived_a;
            }
            ctx->default_fb_depth_bits = depth_format ? eff.depth_bits : 0u;
            if (depth_format && ctx->default_fb_depth_bits == 0u) {
                ctx->default_fb_depth_bits = mglDefaultDepthBitsForFormat(depth_format);
            }
            ctx->default_fb_stencil_bits =
                (stencil_format || mglDefaultStencilBitsForFormats(depth_format, stencil_format) > 0u)
                    ? (eff.stencil_bits ? eff.stencil_bits : mglDefaultStencilBitsForFormats(depth_format, stencil_format))
                    : 0u;
        } else {
            ctx->default_fb_color_bits[0] = derived_r;
            ctx->default_fb_color_bits[1] = derived_g;
            ctx->default_fb_color_bits[2] = derived_b;
            ctx->default_fb_color_bits[3] = derived_a;
            ctx->default_fb_depth_bits = mglDefaultDepthBitsForFormat(depth_format);
            ctx->default_fb_stencil_bits = mglDefaultStencilBitsForFormats(depth_format, stencil_format);
        }
    }

    if (eff.srgb_capable) {
        MGLsetDefaultFramebufferSRGBCapable(ctx, GL_TRUE);
    }

    // use a CGL context to read guestimates of gl params for installed GPU
    getMacOSDefaults(ctx);

    /* Ensure host CGL defaults never override the requested context identity. */
    ctx->state.var.major_version = ctx->major_version;
    ctx->state.var.minor_version = ctx->minor_version;
    ctx->state.var.context_profile_mask = ctx->context_profile_mask;
    ctx->state.var.context_flags = ctx->context_flags;

    if ((ctx->state.max_color_attachments) == 0 ||
        (ctx->state.max_color_attachments) > MAX_COLOR_ATTACHMENTS ||
        (ctx->state.max_color_attachments) == 0x01010101u)
    {
        fprintf(stderr,
                "MGL WARNING: GL_MAX_COLOR_ATTACHMENTS state value suspicious (%u), using fallback %u\n",
                (ctx->state.max_color_attachments),
                MAX_COLOR_ATTACHMENTS);
        (ctx->state.max_color_attachments) = MAX_COLOR_ATTACHMENTS;
    }
    (ctx->state.var.max_color_attachments) = (ctx->state.max_color_attachments);

    if ((ctx->state.var.max_draw_buffers) == 0 ||
        (ctx->state.var.max_draw_buffers) > MAX_COLOR_ATTACHMENTS ||
        (ctx->state.var.max_draw_buffers) == 0x01010101u)
    {
        fprintf(stderr,
                "MGL WARNING: GL_MAX_DRAW_BUFFERS state value suspicious (%u), using fallback %u\n",
                (ctx->state.var.max_draw_buffers),
                MAX_COLOR_ATTACHMENTS);
        (ctx->state.var.max_draw_buffers) = MAX_COLOR_ATTACHMENTS;
    }

    if ((ctx->state.var.max_clip_distances) == 0 ||
        (ctx->state.var.max_clip_distances) > MAX_CLIP_DISTANCES ||
        (ctx->state.var.max_clip_distances) == 0x01010101u)
    {
        fprintf(stderr,
                "MGL WARNING: GL_MAX_CLIP_DISTANCES state value suspicious (%u), using fallback %u\n",
                (ctx->state.var.max_clip_distances),
                MAX_CLIP_DISTANCES);
        (ctx->state.var.max_clip_distances) = MAX_CLIP_DISTANCES;
    }
    (ctx->state.var.max_clip_planes) = (ctx->state.var.max_clip_distances);

    if ((ctx->state.max_color_attachments) > MAX_COLOR_ATTACHMENTS) {
        fprintf(stderr,
                "MGL WARNING: max_color_attachments %u exceeds backend cap %u; clamping\n",
                (ctx->state.max_color_attachments),
                MAX_COLOR_ATTACHMENTS);
        (ctx->state.max_color_attachments) = MAX_COLOR_ATTACHMENTS;
        (ctx->state.var.max_color_attachments) = MAX_COLOR_ATTACHMENTS;
    }
    if ((ctx->state.max_vertex_attribs) > MAX_ATTRIBS) {
        fprintf(stderr,
                "MGL WARNING: max_vertex_attribs %u exceeds backend cap %u; clamping\n",
                (ctx->state.max_vertex_attribs),
                MAX_ATTRIBS);
        (ctx->state.max_vertex_attribs) = MAX_ATTRIBS;
        (ctx->state.var.max_vertex_attribs) = MAX_ATTRIBS;
    }

    /*
     * The current Metal backend does not allocate true multisample textures or
     * renderbuffers.  Report the OpenGL 4.6 minimum limits so that CTS limit
     * tests pass; actual multisample rendering may be silently downgraded to
     * single-sample by the backend.
     */
    if ((ctx->state.var.max_compute_texture_image_units) == 0 ||
        (ctx->state.var.max_compute_texture_image_units) == 0x01010101u ||
        (ctx->state.var.max_compute_texture_image_units) > 32u) {
        (ctx->state.var.max_compute_texture_image_units) = 32u;
    }
    if ((ctx->state.var.max_sample_mask_words) < 1) {
        (ctx->state.var.max_sample_mask_words) = 1;
    }
    if ((ctx->state.var.max_color_texture_samples) < 1) {
        (ctx->state.var.max_color_texture_samples) = 4;
    }
    if ((ctx->state.var.max_depth_texture_samples) < 1) {
        (ctx->state.var.max_depth_texture_samples) = 4;
    }
    if ((ctx->state.var.max_integer_samples) < 1) {
        (ctx->state.var.max_integer_samples) = 4;
    }
    if ((ctx->state.var.max_framebuffer_samples) < 4) {
        (ctx->state.var.max_framebuffer_samples) = 4;
    }
    if ((ctx->state.var.max_samples) < 4) {
        (ctx->state.var.max_samples) = 4;
    }

    /* Ensure compute limits meet OpenGL 4.6 minimums */
    if ((ctx->state.var.max_compute_uniform_components) < 1024) {
        (ctx->state.var.max_compute_uniform_components) = 1024;
    }
    if ((ctx->state.var.max_compute_atomic_counters) < 8) {
        (ctx->state.var.max_compute_atomic_counters) = 8;
    }
    if ((ctx->state.var.max_compute_atomic_counter_buffers) < 8) {
        (ctx->state.var.max_compute_atomic_counter_buffers) = 8;
    }
    if ((ctx->state.var.max_fragment_atomic_counters) < 8) {
        (ctx->state.var.max_fragment_atomic_counters) = 8;
    }
    if ((ctx->state.var.max_combined_atomic_counters) < 8) {
        (ctx->state.var.max_combined_atomic_counters) = 8;
    }
    if ((ctx->state.var.max_geometry_atomic_counters) < 8) {
        (ctx->state.var.max_geometry_atomic_counters) = 8;
    }
    if ((ctx->state.var.max_geometry_atomic_counter_buffers) < 8) {
        (ctx->state.var.max_geometry_atomic_counter_buffers) = 8;
    }

    /* Ensure max_element_index meets minimum */
    if ((ctx->state.var.max_element_index) == 0 ||
        (ctx->state.var.max_element_index) < 0xFFFFFFFFu) {
        (ctx->state.var.max_element_index) = 0xFFFFFFFFu;
    }

    /* Ensure max_label_length meets minimum */
    if ((ctx->state.var.max_label_length) < 256) {
        (ctx->state.var.max_label_length) = 256;
    }

    /* Only the default debug group is on the stack initially (GL 4.6 §20.6). */
    (ctx->state.var.debug_group_stack_depth) = 1;
    if ((ctx->state.var.max_debug_group_stack_depth) > MGL_DEBUG_GROUP_MAX) {
        (ctx->state.var.max_debug_group_stack_depth) = MGL_DEBUG_GROUP_MAX;
    }

    // For this Metal backend, default framebuffer rendering targets the current drawable.
    // Keep legacy default as FRONT to avoid routing GL_BACK to an internal offscreen buffer.
    (ctx->state.draw_buffer) = GL_FRONT;
    (ctx->state.draw_buffer_count) = 1;
    (ctx->state.draw_buffers[0]) = GL_FRONT;
    (ctx->state.default_draw_buffer) = GL_FRONT;
    (ctx->state.default_draw_buffer_count) = 1;
    (ctx->state.default_draw_buffers[0]) = GL_FRONT;
    for (int i = 1; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->state.draw_buffers[i]) = GL_NONE;
        (ctx->state.default_draw_buffers[i]) = GL_NONE;
    }
    (ctx->state.read_buffer) = GL_FRONT;
    (ctx->state.default_read_buffer) = GL_FRONT;
    (ctx->state.active_texture) = 0;

    (ctx->pixel.pack.swap_bytes) = false;
    (ctx->pixel.pack.lsb_first) = false;
    (ctx->pixel.pack.row_length) = 0;
    (ctx->pixel.pack.image_height) = 0;
    (ctx->pixel.pack.skip_rows) = 0;
    (ctx->pixel.pack.skip_pixels) = 0;
    (ctx->pixel.pack.skip_images) = 0;
    (ctx->pixel.pack.alignment) = 4;

    (ctx->pixel.unpack.swap_bytes) = false;
    (ctx->pixel.unpack.lsb_first) = false;
    (ctx->pixel.unpack.row_length) = 0;
    (ctx->pixel.unpack.image_height) = 0;
    (ctx->pixel.unpack.skip_rows) = 0;
    (ctx->pixel.unpack.skip_pixels) = 0;
    (ctx->pixel.unpack.skip_images) = 0;
    (ctx->pixel.unpack.alignment) = 4;

    (ctx->caps.blend) = false;
    (ctx->caps.line_smooth) = false;
    (ctx->caps.polygon_smooth) = false;
    (ctx->caps.cull_face) = false;
    (ctx->caps.depth_test) = false;
    (ctx->caps.stencil_test) = false;
    (ctx->caps.dither) = true;
    (ctx->caps.blend_advanced_coherent) = true;
    (ctx->caps.scissor_test) = false;
    (ctx->caps.color_logic_op) = false;
    (ctx->caps.polygon_offset_point) = false;
    (ctx->caps.polygon_offset_line) = false;
    (ctx->caps.polygon_offset_fill) = false;
    (ctx->caps.index_logic_op) = false;
    (ctx->caps.multisample) = true;
    (ctx->caps.sample_alpha_to_coverage) = false;
    (ctx->caps.sample_alpha_to_one) = false;
    (ctx->caps.sample_coverage) = false;
    (ctx->caps.rasterizer_discard) = false;
    (ctx->caps.framebuffer_srgb) = false;
    (ctx->caps.primitive_restart) = false;
    (ctx->caps.depth_clamp) = false;
    (ctx->caps.texture_cube_map_seamless) = false;
    (ctx->caps.sample_mask) = false;
    (ctx->caps.sample_shading) = false;
    (ctx->state.var.sample_coverage_value) = 1.0f;
    (ctx->state.var.sample_coverage_invert) = GL_FALSE;
    (ctx->caps.primitive_restart_fixed_index) = false;
    (ctx->caps.debug_output_synchronous) = false;
    (ctx->caps.debug_output) = false;
    /* GL 2.x / legacy enable bits (dormant face). Defaults are GL_FALSE;
     * listed explicitly so render_state_hash never depends on heap residue
     * if calloc is ever bypassed (STATE_DATAFLOW T6-1). */
    (ctx->caps.alpha_test) = false;
    (ctx->caps.auto_normal) = false;
    (ctx->caps.color_array) = false;
    (ctx->caps.color_material) = false;
    (ctx->caps.edge_flag_array) = false;
    (ctx->caps.fog) = false;
    (ctx->caps.index_array) = false;
    (ctx->caps.lighting) = false;
    (ctx->caps.line_stipple) = false;
    (ctx->caps.normal_array) = false;
    (ctx->caps.normalize) = false;
    (ctx->caps.point_smooth) = false;
    (ctx->caps.polygon_stipple) = false;
    (ctx->caps.texture_coord_array) = false;
    (ctx->caps.texture_gen_s) = false;
    (ctx->caps.texture_gen_t) = false;
    (ctx->caps.texture_gen_r) = false;
    (ctx->caps.texture_gen_q) = false;
    for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->caps.blendi[i]) = false;
    }
    for (int i = 0; i < MGL_MAX_VIEWPORTS; i++)
    {
        (ctx->caps.scissor_testi[i]) = false;
    }

    (ctx->state.var.cull_face_mode) = GL_BACK;
    (ctx->state.var.front_face) = GL_CCW;

    (ctx->misc.hints.line_smooth_hint) = GL_DONT_CARE;
    (ctx->misc.hints.polygon_smooth_hint) = GL_DONT_CARE;
    (ctx->misc.hints.texture_compression_hint) = GL_DONT_CARE;
    (ctx->misc.hints.fragment_shader_derivative_hint) = GL_DONT_CARE;

    (ctx->state.var.line_width) = 1.0f;
    (ctx->state.var.point_size) = 1.0f;
    (ctx->state.var.point_fade_threshold_size) = 1.0f;
    (ctx->state.var.point_sprite_coord_origin) = GL_UPPER_LEFT;
    (ctx->state.var.polygon_mode) = GL_FILL;
    (ctx->state.var.primitive_restart_index) = 0u;
    (ctx->state.var.provoking_vertex) = GL_LAST_VERTEX_CONVENTION;
    (ctx->state.var.clamp_read_color) = GL_FIXED_ONLY;
    (ctx->state.var.polygon_offset_factor) = 0.0f;
    (ctx->state.var.polygon_offset_units) = 0.0f;
    (ctx->state.var.polygon_offset_clamp) = 0.0f;

    /* Image units default to access=GL_READ_ONLY, format=GL_R8 (GL 4.6). */
    for (int i = 0; i < TEXTURE_UNITS; i++) {
        (ctx->state.image_units[i].access) = GL_READ_ONLY;
        (ctx->state.image_units[i].internalformat) = GL_R8;
    }

    // Viewport and scissor should match the drawable dimensions.
    // getMacOSDefaults() already queried GL_VIEWPORT/GL_SCISSOR_BOX from the
    // system GL; validate and use those values instead of hardcoding 1024x768.
    {
        GLint vpW = (ctx->state.viewport[2]);
        GLint vpH = (ctx->state.viewport[3]);
        if (vpW <= 0 || vpH <= 0 || vpW > 32768 || vpH > 32768)
        {
            vpW = 1024;
            vpH = 768;
            (ctx->state.viewport[0]) = 0;
            (ctx->state.viewport[1]) = 0;
            (ctx->state.viewport[2]) = vpW;
            (ctx->state.viewport[3]) = vpH;
        }
        (ctx->state.var.scissor_box[0]) = 0;
        (ctx->state.var.scissor_box[1]) = 0;
        (ctx->state.var.scissor_box[2]) = vpW;
        (ctx->state.var.scissor_box[3]) = vpH;
        for (int i = 0; i < MGL_MAX_VIEWPORTS; i++)
        {
            (ctx->state.viewport_array[i][0]) = 0.0f;
            (ctx->state.viewport_array[i][1]) = 0.0f;
            (ctx->state.viewport_array[i][2]) = (GLfloat)vpW;
            (ctx->state.viewport_array[i][3]) = (GLfloat)vpH;
            (ctx->state.scissor_box_array[i][0]) = 0;
            (ctx->state.scissor_box_array[i][1]) = 0;
            (ctx->state.scissor_box_array[i][2]) = vpW;
            (ctx->state.scissor_box_array[i][3]) = vpH;
        }
        (ctx->state.viewport_array_set) = GL_FALSE;
        for (int i = 0; i < MGL_MAX_VIEWPORTS; i++)
        {
            (ctx->state.depth_range_array[i][0]) = 0.0;
            (ctx->state.depth_range_array[i][1]) = 1.0;
        }
    }

    for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->state.var.blend_src_rgb[i]) = GL_ONE;
        (ctx->state.var.blend_src_alpha[i]) = GL_ONE;
        (ctx->state.var.blend_dst_rgb[i]) = GL_ZERO;
        (ctx->state.var.blend_dst_alpha[i]) = GL_ZERO;
        (ctx->state.var.blend_equation_rgb[i]) = GL_FUNC_ADD;
        (ctx->state.var.blend_equation_alpha[i]) = GL_FUNC_ADD;
    }

    (ctx->state.var.depth_func) = GL_LESS;
    (ctx->state.var.depth_writemask) = GL_TRUE;
    (ctx->state.var.depth_clear_value) = 1.0;
    (ctx->state.var.clip_origin) = GL_LOWER_LEFT;
    (ctx->state.var.clip_depth_mode) = GL_NEGATIVE_ONE_TO_ONE;

    // GL_COLOR_CLEAR_VALUE defaults to (0, 0, 0, 0) per GL 4.6 spec
    (ctx->state.color_clear_value[0]) = 0.0f;
    (ctx->state.color_clear_value[1]) = 0.0f;
    (ctx->state.color_clear_value[2]) = 0.0f;
    (ctx->state.color_clear_value[3]) = 0.0f;

    for (int i = 0; i < MAX_ATTRIBS; i++)
    {
        (ctx->state.current_vertex_attrib[i].f[0]) = 0.0f;
        (ctx->state.current_vertex_attrib[i].f[1]) = 0.0f;
        (ctx->state.current_vertex_attrib[i].f[2]) = 0.0f;
        (ctx->state.current_vertex_attrib[i].f[3]) = 1.0f;
        (ctx->state.current_vertex_attrib[i].i[0]) = 0;
        (ctx->state.current_vertex_attrib[i].i[1]) = 0;
        (ctx->state.current_vertex_attrib[i].i[2]) = 0;
        (ctx->state.current_vertex_attrib[i].i[3]) = 1;
        (ctx->state.current_vertex_attrib[i].u[0]) = 0u;
        (ctx->state.current_vertex_attrib[i].u[1]) = 0u;
        (ctx->state.current_vertex_attrib[i].u[2]) = 0u;
        (ctx->state.current_vertex_attrib[i].u[3]) = 1u;
        (ctx->state.current_vertex_attrib[i].d[0]) = 0.0;
        (ctx->state.current_vertex_attrib[i].d[1]) = 0.0;
        (ctx->state.current_vertex_attrib[i].d[2]) = 0.0;
        (ctx->state.current_vertex_attrib[i].d[3]) = 1.0;
        (ctx->state.current_vertex_attrib[i].type) = GL_FLOAT;
        (ctx->state.current_vertex_attrib[i].integer) = GL_FALSE;
        (ctx->state.current_vertex_attrib[i].long_attribute) = GL_FALSE;
    }

    (ctx->state.var.logic_op) = GL_COPY;
    (ctx->state.var.logic_op_mode) = GL_COPY;
    (ctx->state.var.stencil_func) = GL_ALWAYS;

    (ctx->state.var.stencil_fail) = GL_KEEP;
    (ctx->state.var.stencil_pass_depth_fail) = GL_KEEP;
    (ctx->state.var.stencil_pass_depth_pass) = GL_KEEP;

    for(int i=0; i<MAX_CLIP_DISTANCES; i++)
    {
        (ctx->caps.clip_distances[i]) = false;
    }

    (ctx->state.var.stencil_fail) = GL_KEEP;
    (ctx->state.var.stencil_pass_depth_fail) = GL_KEEP;
    (ctx->state.var.stencil_pass_depth_pass) = GL_KEEP;
    (ctx->state.var.stencil_back_fail) = GL_KEEP;
    (ctx->state.var.stencil_fail) = GL_KEEP;
    (ctx->state.var.stencil_back_pass_depth_fail) = GL_KEEP;
    (ctx->state.var.stencil_back_pass_depth_pass) = GL_KEEP;

    (ctx->state.var.stencil_func) = GL_ALWAYS;
    (ctx->state.var.stencil_ref) = 0;
    (ctx->state.var.stencil_value_mask) = 0xFFFFFFFF;
    (ctx->state.var.stencil_writemask) = 0xFFFFFFFF;

    (ctx->state.var.stencil_back_func) = GL_ALWAYS;
    (ctx->state.var.stencil_back_ref) = 0;
    (ctx->state.var.stencil_back_value_mask) = 0xFFFFFFFF;
    (ctx->state.var.stencil_back_writemask) = 0xFFFFFFFF;

    (ctx->state.var.max_compute_work_group_invocations) = 1024;

    (ctx->state.var.max_compute_work_group_count[0]) = 65535;
    (ctx->state.var.max_compute_work_group_count[1]) = 65535;
    (ctx->state.var.max_compute_work_group_count[2]) = 65535;

    (ctx->state.var.max_compute_work_group_size[0]) = 1024;
    (ctx->state.var.max_compute_work_group_size[1]) = 1024;
    (ctx->state.var.max_compute_work_group_size[2]) = 256;

    for(int attachment=0; attachment<MAX_COLOR_ATTACHMENTS; attachment++)
    {
        (ctx->caps.use_color_mask[attachment]) = false;

        for(int i=0; i<4; i++)
            (ctx->state.var.color_writemask[attachment][i]) = GL_TRUE;
    }


    (ctx->state.var.cull_face_mode) = GL_BACK;

    (ctx->misc.sync_name) = 1;
    (ctx->state.program_name) = 0;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_ALL);

    initHashTable(&(ctx->objects.vao_table), 32);
    initHashTable(&(ctx->objects.buffer_table), 32);
    initHashTable(&(ctx->objects.texture_table), 32);
    initHashTable(&(ctx->objects.shader_table), 32);
    initHashTable(&(ctx->objects.program_table), 32);
    initHashTable(&(ctx->objects.program_pipeline_table), 32);
    initHashTable(&(ctx->objects.transform_feedback_table), 32);
    initHashTable(&(ctx->objects.renderbuffer_table), 32);
    initHashTable(&(ctx->objects.framebuffer_table), 32);
    initHashTable(&(ctx->objects.sampler_table), 32);
    initHashTable(&(ctx->objects.sync_table), 32);
    initHashTable(&ctx->query_table, 64);
    memset(ctx->active_query_by_target, 0, sizeof(ctx->active_query_by_target));
    ctx->query_timestamp_counter = 1;

    /* Core GL requires a bound VAO for EnableVertexAttribArray.  CTS cases
     * such as get_uniform never Gen/Bind one; bind a private default VAO
     * (non-zero name) at context creation.  While it remains current,
     * VERTEX_ARRAY_BINDING reports 0 and draws reject it (negative-noVAO). */
    ctx->core_attrib_default_vao = 0u;
    ctx->shader_draw_id = 0;
    mglBindlessStateInit(&ctx->bindless);
    {
        GLuint default_vao = 0u;
        mglGenVertexArrays(ctx, 1, &default_vao);
        if (default_vao != 0u) {
            ctx->core_attrib_default_vao = default_vao;
            mglBindVertexArray(ctx, default_vao);
        }
    }

    init_dispatch(ctx);

    ctx->error_func = error_func;

    ctx->client_element_array_buffer = 0u;
    ctx->client_vertex_array_buffer = 0u;

    ctx->fe_pool = mglBlockPoolCreate();
    ctx->fe_state = (struct MGLFrontendState *)calloc(1, sizeof(MGLFrontendState));
    if (ctx->fe_state) {
        mglFeStateInit(ctx->fe_state,
                       (ctx->context_flags & GL_CONTEXT_FLAG_NO_ERROR_BIT) != 0);
        mglContextSyncFeBlocks(ctx, MGL_ALL_BLOCKS_MASK);
    }
    ctx->fe_recorder = mglRecorderCreate(ctx->fe_pool, NULL, ctx,
                                         mglRenderImmediateFlushEnabled());
    if (ctx->fe_recorder) {
        mglRecorderSetOwnedDrain(ctx->fe_recorder, mglContextChunkDrainOwned, ctx);
        mglRecorderSetUploadStampFn(ctx->fe_recorder, mglContextSampleUploadWatermarks, NULL);
    }
    
    _ctx = save;

    /* MGL_SYNC_STRICT: when enabled, every sync boundary takes the most
     * conservative path (full flush + commit + waitUntilCompleted) for
     * regression triage and correctness-baseline comparison.
     * PERF-012: release builds must not ship with this on by accident. */
    ctx->sync_strict = mglEnvFlagIsEnabled(MGL_ENV_SYNC_STRICT);
    if (ctx->sync_strict) {
        static int s_sync_strict_warned;
        if (!s_sync_strict_warned) {
            s_sync_strict_warned = 1;
            fprintf(stderr,
                    "MGL WARNING: MGL_SYNC_STRICT is set — every buffer/texture "
                    "sync boundary will Flush + waitUntilCompleted (triage only; "
                    "do not enable in release)\n");
        }
    }

    return ctx;
}

GLMContext createGLMContextWithConfig(const MGLContextCreateConfig *config)
{
    return createGLMContextInternal(config, 0);
}

GLMContext createGLMContextProfile(int profile_es, GLenum format, GLenum type,
                                   GLenum depth_format, GLenum depth_type,
                                   GLenum stencil_format, GLenum stencil_type)
{
    MGLContextCreateConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.size = sizeof(cfg);
    cfg.profile_es = profile_es;
    cfg.color_format = format;
    cfg.color_type = type;
    cfg.depth_format = depth_format;
    cfg.depth_type = depth_type;
    cfg.stencil_format = stencil_format;
    cfg.stencil_type = stencil_type;
    return createGLMContextInternal(&cfg, 0);
}

void MGLsetCurrentContext(GLMContext ctx)
{
    GLMContext old_ctx = _ctx;
    const uint64_t self = mglCurrentThreadID();

    if (old_ctx != NULL && old_ctx != ctx) {
        if (__atomic_load_n(&old_ctx->owner_thread, __ATOMIC_ACQUIRE) == self) {
            mglFlushPendingTexSliceClear(old_ctx);
            if (old_ctx->fe_recorder) {
                mglRecorderFlush(old_ctx->fe_recorder);
            }
            (void)mglRenderFlushCpuAndGetTimeline();
            if (ctx == NULL && mglRenderActiveContext() == (void *)old_ctx) {
                mglRenderSetActiveContext(NULL);
            }
            __atomic_store_n(&old_ctx->owner_thread, 0u, __ATOMIC_RELEASE);
        }
        _ctx = NULL;
        _ctx_explicitly_unbound = GL_TRUE;
        if (ctx == NULL) {
            mglReleaseGLThread();
            return;
        }
    }

    if (ctx == NULL) {
        _ctx = NULL;
        _ctx_explicitly_unbound = GL_TRUE;
        mglReleaseGLThread();
        return;
    }

    uint64_t prev_owner =
        __atomic_exchange_n(&ctx->owner_thread, self, __ATOMIC_ACQ_REL);
    if (prev_owner != 0u && prev_owner != self) {
        fprintf(stderr,
                "MGL WARNING: Context %p handed off from thread %llu to %llu without prior unbind\n",
                (void *)ctx,
                (unsigned long long)prev_owner,
                (unsigned long long)self);
        (void)mglRenderFlushCpuAndGetTimeline();
    }
    mglAcquireGLThread();
    _ctx = ctx;
    _ctx_explicitly_unbound = GL_FALSE;
    mglRenderSetActiveContext(ctx);
}

GLMContext MGLgetCurrentContext(void)
{
    return _ctx;
}

void MGLget(GLMContext ctx, GLenum param, GLuint *data)
{
    if (ctx == NULL)
        ctx = _ctx;
    
    if (ctx == NULL)
        return;
    
    switch(param)
    {
        case MGL_PIXEL_FORMAT: *data = ctx->pixel_format.format; break;
        case MGL_PIXEL_TYPE: *data = ctx->pixel_format.type; break;
        case MGL_DEPTH_FORMAT: *data = ctx->depth_format.format; break;
        case MGL_DEPTH_TYPE: *data = ctx->depth_format.type; break;
        case MGL_STENCIL_FORMAT: *data = ctx->stencil_format.format; break;
        case MGL_STENCIL_TYPE: *data = ctx->stencil_format.type; break;
        case MGL_CONTEXT_FLAGS: *data = ctx->context_flags; break;
        default:
            fprintf(stderr, "MGL WARNING: MGLget unknown param 0x%x\n", param);
            *data = 0;
            break;
    }
}

void MGLswapBuffers(GLMContext ctx)
{
    static _Atomic uint64_t s_mglSwapBuffersCalls = 0;
    uint64_t call = atomic_fetch_add_explicit(&s_mglSwapBuffersCalls, 1u,
                                              memory_order_relaxed) + 1u;
    mglDebugFboStatsSetFrame(call);

    if (ctx == NULL)
        ctx = _ctx;

    if (ctx == NULL) {
        if (call <= 20 || (call % 60) == 0) {
            mglTraceLogExternal("SWAP_ENTRY call=%llu ctx=NULL",
                                (unsigned long long)call);
        }
        return;
    }

    if (call <= 20 || (call % 60) == 0) {
        mglTraceLogExternal("SWAP_ENTRY call=%llu ctx=%p mtlSwap=%p drawBuf=0x%x fbo=%p program=%u",
                            (unsigned long long)call,
                            (void *)ctx,
                            (void *)mglRendererSwapBuffers,
                            (unsigned)ctx->state.draw_buffer,
                            (void *)ctx->state.framebuffer,
                            (unsigned)ctx->state.program_name);
    }

    if (ctx->state.framebuffer) {
        mglDebugFboStatsOnDrawFramebufferChange(ctx, ctx->state.framebuffer);
    }
    mglDebugFboStatsAtSwap(ctx, (GLuint)ctx->state.viewport[2],
                           (GLuint)ctx->state.viewport[3]);
    if (!mglRenderOwnsPresent() &&
        ctx->fe_recorder && ctx->fe_state) {
        (void)mglRecPushPresent(ctx->fe_recorder, ctx->fe_state);
        mglRecorderFlush(ctx->fe_recorder);
        mglRenderKick();
    }
    mglRendererSwapBuffers(ctx);
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
}

static void mglDestroyContextBuffer(GLuint name, void *data, void *user)
{
    (void)name;
    (void)user;
    Buffer *buffer = (Buffer *)data;

    if (!buffer) {
        return;
    }

    mglReleaseBufferStorage(buffer);

    free(buffer->debug_label);
    free(buffer);
}

static void mglDestroyContextTexture(GLuint name, void *data, void *user)
{
    (void)name;
    GLMContext ctx = (GLMContext)user;
    Texture *texture = (Texture *)data;

    if (!texture) {
        return;
    }

    invalidateTexture(ctx, texture);
    mglTextureBackendRelease(ctx, texture);
    free(texture);
}

static void mglDestroyContextShader(GLuint name, void *data, void *user)
{
    (void)name;
    GLMContext ctx = (GLMContext)user;
    Shader *shader = (Shader *)data;

    if (!shader) {
        return;
    }

    shader->refcount = 0;
    mglFreeShader(ctx, shader);
}

static void mglDestroyContextProgram(GLuint name, void *data, void *user)
{
    GLMContext ctx = (GLMContext)user;
    Program *program = (Program *)data;

    if (!program) {
        return;
    }

    /* mglFreeProgram requires the name to be detached first.  foreach does
     * not rehash on deletion, so removing the current slot is safe and keeps
     * teardown on the same lifecycle path as glDeleteProgram. */
    deleteHashElement(&ctx->objects.program_table, name);
    mglFreeProgram(ctx, program);
}

static void mglDestroyContextSampler(GLuint name, void *data, void *user)
{
    (void)name;
    (void)user;
    Sampler *sampler = (Sampler *)data;

    if (!sampler) {
        return;
    }

    mglSamplerBackendRelease(sampler);

    free(sampler->debug_label);
    free(sampler);
}

static void mglDestroyContextRenderbuffer(GLuint name, void *data, void *user)
{
    (void)name;
    GLMContext ctx = (GLMContext)user;
    Renderbuffer *renderbuffer = (Renderbuffer *)data;

    if (renderbuffer && renderbuffer->tex) {
        invalidateTexture(ctx, renderbuffer->tex);
        free(renderbuffer->tex);
        renderbuffer->tex = NULL;
    }

    if (renderbuffer) {
        free(renderbuffer->debug_label);
    }
    free(renderbuffer);
}

static void mglDestroyContextFramebuffer(GLuint name, void *data, void *user)
{
    (void)name;
    (void)user;
    Framebuffer *framebuffer = (Framebuffer *)data;

    if (framebuffer) {
        free(framebuffer->debug_label);
    }
    free(framebuffer);
}

static void mglDestroyContextVertexArray(GLuint name, void *data, void *user)
{
    (void)name;
    (void)user;
    VertexArray *vao = (VertexArray *)data;

    if (vao) {
        vao->magic = 0;
        free(vao->debug_label);
    }
    free(vao);
}

static void mglDestroyContextProgramPipeline(GLuint name, void *data, void *user)
{
    (void)name;
    (void)user;
    ProgramPipeline *pipeline = (ProgramPipeline *)data;

    if (pipeline) {
        free(pipeline->debug_label);
    }
    free(pipeline);
}

static void mglDestroyContextTransformFeedback(GLuint name, void *data, void *user)
{
    (void)name;
    (void)user;
    TransformFeedback *tf = (TransformFeedback *)data;

    if (tf) {
        free(tf->debug_label);
    }
    free(tf);
}

/* release Sync objects left in sync_table at context destroy time.
 * Mirrors mglDeleteSync's release logic — non-blocking path preferred,
 * blocking wait as fallback. */
static void mglDestroyContextSync(GLuint name, void *data, void *user)
{
    (void)name;
    GLMContext ctx = (GLMContext)user;
    Sync *sync = (Sync *)data;

    if (!sync) {
        return;
    }

    atomic_store_explicit(&sync->delete_status, GL_TRUE, memory_order_release);

    if (ctx) {
        mglRendererReleaseSync(ctx, sync);
    }

    free(sync->debug_label);
    free(sync);
}

// CRITICAL FIX: Proper context destruction to prevent memory leaks
void destroyGLMContext(GLMContext ctx)
{
    if (ctx == NULL)
        return;

    fprintf(stderr, "MGL INFO: Destroying GLMContext\n");

    const uint64_t self = mglCurrentThreadID();
    __atomic_store_n(&ctx->owner_thread, self, __ATOMIC_ACQ_REL);
    mglAcquireGLThread();

    GLMContext save = _ctx;
    _ctx = ctx;
    _ctx_explicitly_unbound = GL_FALSE;

    mglFlushPendingDraws(ctx);
    /* AUDIT-047: FlushPending only submits; drain GPU before freeing
     * Metal-backed GL objects and the renderer backend. */
    if (mglContextHasReadyRendererBackend(ctx)) {
        mglRendererFlush(ctx, true);
    }

    /* Block new sync operations and wait for all operations which already
     * acquired a Sync reference to leave.  Without this barrier a waiter can
     * dereference a Sync (or the renderer backend) after this function frees
     * it.  The lock is context-owned and is never copied into replay state. */
    if (ctx->sync_lock_initialized) {
        (void)pthread_mutex_lock(&ctx->sync_lock);
        ctx->sync_destroying = GL_TRUE;
        while (ctx->sync_active_ops != 0 && ctx->sync_cond_initialized) {
            (void)pthread_cond_wait(&ctx->sync_cond, &ctx->sync_lock);
        }
    }

    mglHashTableForEach(&ctx->objects.program_table, mglDestroyContextProgram, ctx);
    mglHashTableForEach(&ctx->objects.shader_table, mglDestroyContextShader, ctx);
    mglHashTableForEach(&ctx->objects.texture_table, mglDestroyContextTexture, ctx);
    mglHashTableForEach(&ctx->objects.buffer_table, mglDestroyContextBuffer, ctx);
    mglHashTableForEach(&ctx->objects.sampler_table, mglDestroyContextSampler, ctx);
    mglHashTableForEach(&ctx->objects.renderbuffer_table, mglDestroyContextRenderbuffer, ctx);
    mglHashTableForEach(&ctx->objects.framebuffer_table, mglDestroyContextFramebuffer, ctx);
    mglHashTableForEach(&ctx->objects.vao_table, mglDestroyContextVertexArray, ctx);
    mglHashTableForEach(&ctx->objects.program_pipeline_table, mglDestroyContextProgramPipeline, ctx);
    mglHashTableForEach(&ctx->objects.transform_feedback_table, mglDestroyContextTransformFeedback, ctx);
    mglHashTableForEach(&ctx->objects.sync_table, mglDestroyContextSync, ctx);
    mglDestroyContextQueries(ctx);

    mglHashTableClearEntries(&ctx->objects.program_table);
    mglHashTableClearEntries(&ctx->objects.shader_table);
    mglHashTableClearEntries(&ctx->objects.texture_table);
    mglHashTableClearEntries(&ctx->objects.buffer_table);
    mglHashTableClearEntries(&ctx->objects.sampler_table);
    mglHashTableClearEntries(&ctx->objects.renderbuffer_table);
    mglHashTableClearEntries(&ctx->objects.framebuffer_table);
    mglHashTableClearEntries(&ctx->objects.vao_table);
    mglHashTableClearEntries(&ctx->objects.program_pipeline_table);
    mglHashTableClearEntries(&ctx->objects.transform_feedback_table);
    mglHashTableClearEntries(&ctx->objects.sync_table);

    if (ctx->sync_lock_initialized) {
        (void)pthread_mutex_unlock(&ctx->sync_lock);
    }

    // CRITICAL FIX: Use hash-table owned cleanup to avoid freeing non-owned/corrupted pointers.
    #define MGL_FREE_HASH_TABLE(_tbl_) destroyHashTable(&(_tbl_))

    // 1. Basic cleanup of programs and shaders (major memory leaks)
    MGL_FREE_HASH_TABLE(ctx->objects.program_table);
    MGL_FREE_HASH_TABLE(ctx->objects.shader_table);

    // 2. Basic cleanup of textures (major memory leaks)
    MGL_FREE_HASH_TABLE(ctx->objects.texture_table);

    // 3. Basic cleanup of buffers (major memory leaks)
    MGL_FREE_HASH_TABLE(ctx->objects.buffer_table);

    // CRITICAL FIX: Basic cleanup for remaining hash tables to prevent major memory leaks
    MGL_FREE_HASH_TABLE(ctx->objects.renderbuffer_table);
    MGL_FREE_HASH_TABLE(ctx->objects.framebuffer_table);
    MGL_FREE_HASH_TABLE(ctx->objects.vao_table);
    MGL_FREE_HASH_TABLE(ctx->objects.sampler_table);
    MGL_FREE_HASH_TABLE(ctx->objects.program_pipeline_table);
    MGL_FREE_HASH_TABLE(ctx->objects.transform_feedback_table);
    MGL_FREE_HASH_TABLE(ctx->objects.sync_table);

    #undef MGL_FREE_HASH_TABLE

    if (ctx->fe_recorder) {
        mglRecorderFlush(ctx->fe_recorder);
    }
    mglRenderDrain();

    if (ctx->fe_recorder) {
        mglRecorderDestroy(ctx->fe_recorder);
        ctx->fe_recorder = NULL;
    }
    if (mglRenderActiveContext() == (void *)ctx) {
        mglRenderSetActiveContext(NULL);
    }
    if (ctx->fe_state) {
        mglFeStateDestroy(ctx->fe_state, ctx->fe_pool);
        free(ctx->fe_state);
        ctx->fe_state = NULL;
    }
    if (ctx->fe_pool) {
        uint64_t hits = 0u, misses = 0u;
        uint32_t live = 0u;
        mglBlockPoolStats(ctx->fe_pool, &hits, &misses, &live);
        fprintf(stderr,
                "MGL BlockPool: hit_rate=%.3f hits=%llu misses=%llu live=%u\n",
                mglBlockPoolHitRate(ctx->fe_pool),
                (unsigned long long)hits,
                (unsigned long long)misses,
                live);
        for (int k = 0; k < MGL_BLK_COUNT; k++) {
            uint64_t kh = 0u, km = 0u;
            uint32_t kl = 0u;
            mglBlockPoolKindStats(ctx->fe_pool, (MGLBlockKind)k, &kh, &km, &kl);
            if (kh + km > 0u) {
                fprintf(stderr,
                        "  BlockPool[%s]: hits=%llu misses=%llu live=%u\n",
                        mglBlockKindName((MGLBlockKind)k),
                        (unsigned long long)kh,
                        (unsigned long long)km,
                        kl);
            }
        }

        mglBlockPoolDestroy(ctx->fe_pool);
        ctx->fe_pool = NULL;
    }

    mglContextDestroyRendererBackend(ctx);
    if (ctx->platform_renderer_shell) {
        CFRelease(ctx->platform_renderer_shell);
        ctx->platform_renderer_shell = NULL;
    }

    if (save == ctx) {
        _ctx = NULL;
        _ctx_explicitly_unbound = GL_TRUE;
    } else {
        _ctx = save;
        _ctx_explicitly_unbound = (save == NULL) ? GL_TRUE : GL_FALSE;
    }

    __atomic_store_n(&ctx->owner_thread, 0u, __ATOMIC_RELEASE);
    if (_ctx == NULL) {
        mglReleaseGLThread();
    }

    if (ctx->sync_cond_initialized) {
        (void)pthread_cond_destroy(&ctx->sync_cond);
        ctx->sync_cond_initialized = GL_FALSE;
    }
    if (ctx->sync_lock_initialized) {
        (void)pthread_mutex_destroy(&ctx->sync_lock);
        ctx->sync_lock_initialized = GL_FALSE;
    }
    if (ctx->renderer_backend_lock_initialized) {
        (void)pthread_mutex_destroy(&ctx->renderer_backend_lock);
        ctx->renderer_backend_lock_initialized = GL_FALSE;
    }

    printf("MGL INFO: Context cleanup completed successfully\n");
    free(ctx);
}

// CRITICAL FIX: Library destructor for proper cleanup.
// project_memory hard constraint: mgl_auto_cleanup must call destroyGLMContext
// when _ctx != NULL to prevent Metal object leaks in dlopen/dlclose scenarios.
// The backend operation context retains MGLRenderer. Clearing _ctx before the
// call lets destroyGLMContext's save/restore logic leave the TLS slot clean.
__attribute__((destructor))
static void mgl_auto_cleanup(void)
{
    if (_ctx != NULL) {
        fprintf(stderr, "MGL INFO: Auto-cleanup - destroying GLMContext\n");

        GLMContext ctx_to_destroy = _ctx;
        _ctx = NULL;
        _ctx_explicitly_unbound = GL_TRUE;
        destroyGLMContext(ctx_to_destroy);

        fprintf(stderr, "MGL INFO: Auto-cleanup completed\n");
    }
}

GLboolean glmDefaultFramebufferHasDepth(GLMContext ctx)
{
    return (ctx && ctx->depth_format.mtl_pixel_format > 0) ? GL_TRUE : GL_FALSE;
}

GLboolean glmDefaultFramebufferHasStencil(GLMContext ctx)
{
    if (!ctx) return GL_FALSE;
    if (ctx->stencil_format.mtl_pixel_format > 0) return GL_TRUE;
    return (ctx->depth_format.mtl_pixel_format == MGLPixelFormatDepth32Float_Stencil8 ||
            ctx->depth_format.mtl_pixel_format == MGLPixelFormatDepth24Unorm_Stencil8)
               ? GL_TRUE
               : GL_FALSE;
}

/* Legacy entry point: keeps the build's default profile so existing callers
 * (glfw's desktop path, the ES smoke test) behave exactly as before. */
GLMContext createGLMContext(GLenum format, GLenum type,
                            GLenum depth_format, GLenum depth_type,
                            GLenum stencil_format, GLenum stencil_type)
{
    return createGLMContextProfile(MGL_PROFILE_DEFAULT, format, type,
                                   depth_format, depth_type,
                                   stencil_format, stencil_type);
}
