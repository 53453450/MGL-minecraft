/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_renderer_host.c — the exported C symbols moved out of MGLRenderer.m
 * (P0-1, log 160).  Mechanical translation: `__bridge` casts become plain
 * pointer conversions and BOOL/NSUInteger/nil become int/size_t/NULL.
 */

#include <stdint.h>
#include "mgl_render_pass_manager_ops.h" /* mglRenderPassNewCommandBufferLocked */
#include <stdio.h>
#include <string.h>

#include "mgl_renderer_host.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_texture.h"
#include "mgl_texture_compat.h"
#include "mgl_rt_sync.h"
#include "mgl_trace_log.h"
#include "pixel_utils.h"     /* mtlFormatForGLInternalFormat */
#include "mgl_frame_activity.h" /* MGL_FRAME_LOAD / draw-since-swap */
#include "mgl_index_buffer.h"    /* mglGLIndexElementSize */
#include "mgl_sync.h"            /* mglCommandBufferStatusName */
#include "mgl_texture_backend.h"

/* Restated from the ObjC private headers (rules 7 / 26). */
extern signed char mglEnvFlagEnabled(const char *name);

/* The .m's file-local constants this TU needs (values copied verbatim). */
enum {
    MGL_RENDERER_PIXEL_FORMAT_INVALID = 0u,
    MGL_RENDERER_CB_NOT_ENQUEUED = 0u,
    MGL_RENDERER_LOAD_DONT_CARE = 0u,
    MGL_RENDERER_STORE_DONT_CARE = 0u,
};

/* The .m's texture-info statics this TU needs. */

void mglMarkTextureLevelRenderTargetWrittenImpl(Texture *tex,
                                                 GLuint level,
                                                 const char *caller,
                                                 int line)
{
    TextureLevel *texLevel = mglTextureAttachmentLevel(tex, level);
    if (!texLevel) {
        return;
    }

    GLuint oldRenderTargetWriteVersion = mglTextureWriteVersion(tex);

    mglRenderMarkTextureLevelWritten(&texLevel->ever_written,
                                     &texLevel->has_initialized_data,
                                     &texLevel->suspicious_zero_upload);
    texLevel->last_init_source = kTexRenderTargetWrite;
    texLevel->last_upload_size = 0u;
    texLevel->last_src_ptr = NULL;
    texLevel->last_src_hash = 0ull;

    mglTextureBumpWriteVersion(tex);

    if (tex->name == 8u && mglEnvFlagEnabled("MGL_TRACE_RT_WRITE_MARKS")) {
        void *mtlTexture = mglTextureMtl(tex) ? (mglTextureMtl(tex)) : NULL;
        mglTraceLog("RT_WRITE_MARK tex=%u level=%u oldRtVer=%u newRtVer=%u caller=%s:%d mtl=%p fmt=%lu size=%lux%lu dirty=0x%x",
                    (unsigned)tex->name,
                    (unsigned)level,
                    (unsigned)oldRenderTargetWriteVersion,
                    (unsigned)mglTextureWriteVersion(tex),
                    caller ? caller : "(unknown)",
                    line,
                    mtlTexture,
                    (unsigned long)(mtlTexture ? mglRenderTexturePixelFormat(mtlTexture) : MGL_RENDERER_PIXEL_FORMAT_INVALID),
                    (unsigned long)(mtlTexture ? mglRenderTextureWidth(mtlTexture) : 0),
                    (unsigned long)(mtlTexture ? mglRenderTextureHeight(mtlTexture) : 0),
                    (unsigned)tex->dirty_bits);
    }

    /*
     * Once Metal has rendered into a texture, the CPU-side backing copy is stale.
     * Keeping DIRTY_TEXTURE_DATA set lets a later sampler bind recreate the Metal
     * texture and upload old all-zero or placeholder bytes over the rendered
     * contents. Minecraft 1.21.8's item atlas and post-chain render targets hit
     * this path frequently.
     */
    tex->dirty_bits &= ~DIRTY_TEXTURE_DATA;
    mglTextureViewFamilyWritten(tex);
}

/* - (int)mglEnsureNewCommandBuffer — the shell's mglPlatformShellNewCommandBuffer
 * forwards here now (P0-1, log 163). */
int mglRendererEnsureNewCommandBuffer(void *renderer)
{
    return mglRenderPassNewCommandBufferLocked(renderer) != 0 ? 1 : 0;
}
