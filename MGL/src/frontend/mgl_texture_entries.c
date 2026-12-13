/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_texture_entries.c - the GL-API entry surface of the former
 * MGLRenderer+Texture.m (P0-1, log 200).  Every one of these functions was
 * already plain C except for the renderer lookup and the backend lease, which
 * the Objective-C file spelled with mglRendererForContext() and
 * mglRendererEnterBackendLease(); C uses glm_ctx->platform_renderer_shell and
 * mglRendererBackendBeginContext() directly, the same way
 * mgl_blit_drivers.c's BlitFramebuffer entry does.
 *
 * With them re-homed the .m had nothing left but an empty @implementation, so
 * the file is deleted (file count 3 -> 2).
 */

#include "glm_context.h"
#include "mgl_blit_drivers.h"
#include "mgl_env_flags.h"
#include "mgl_gpu_recovery.h"
#include "mgl_pixel_format.h"
#include "mgl_region_value.h"
#include "mgl_render_pass_manager_ops.h"
#include "mgl_render_pass_sync_ops.h"
#include "mgl_render_api_engine.h"
#include "mgl_renderer_backend.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_sampler_backend.h"
#include "mgl_texture_upload_ops.h"
#include "mgl_texture_plan.h"


static MGLRegionValue mglRendererCompatRegion(int32_t x, int32_t y,
                                         int32_t width, int32_t height)
{
    return (MGLRegionValue){
        .origin = {(int64_t)x, (int64_t)y, 0},
        .size = {(uint64_t)width, (uint64_t)height, 1u},
    };
}

void mglRendererReadDrawable(GLMContext glm_ctx, void *pixel_bytes,
    uint32_t bytes_per_row, uint32_t bytes_per_image,
    int32_t x, int32_t y, int32_t width, int32_t height)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        mglTextureReadDrawable(renderer, glm_ctx,
                               pixel_bytes, bytes_per_row, bytes_per_image,
                               mglRendererCompatRegion(x, y, width, height));
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererReadIntegerPixels(GLMContext glm_ctx, void *pixel_bytes,
    uint32_t bytes_per_row, uint32_t bytes_per_image,
    int32_t x, int32_t y, int32_t width, int32_t height,
    uint32_t format, uint32_t type)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        mglTextureReadIntegerPixels(renderer, glm_ctx,
                                    pixel_bytes, bytes_per_row,
                                    bytes_per_image,
                                    mglRendererCompatRegion(x, y, width, height),
                                    format, type);
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererReadDepthPixels(GLMContext glm_ctx, void *pixel_bytes,
    uint32_t bytes_per_row, uint32_t bytes_per_image,
    int32_t x, int32_t y, int32_t width, int32_t height)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        mglTextureReadDepthPixels(renderer, glm_ctx,
                                  pixel_bytes, bytes_per_row, bytes_per_image,
                                  mglRendererCompatRegion(x, y, width, height));
    }
    mglRendererBackendEnd(&backend_lease);
}

int mglRendererReadStencilPixels(GLMContext glm_ctx, uint8_t *pixel_bytes,
    uint32_t bytes_per_row, int32_t x, int32_t y, int32_t width,
    int32_t height)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return 0;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    int result = 0;
    if (renderer && glm_ctx) {
        result = mglTextureReadStencilPixels(
            renderer, glm_ctx, pixel_bytes, bytes_per_row,
            mglRendererCompatRegion(x, y, width, height));
    }
    mglRendererBackendEnd(&backend_lease);
    return result;
}

void mglRendererGetTexImage(GLMContext glm_ctx, Texture *texture,
    void *pixel_bytes, uint32_t bytes_per_row, uint32_t bytes_per_image,
    int32_t x, int32_t y, int32_t width, int32_t height,
    uint32_t format, uint32_t type, uint32_t level, uint32_t slice)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        mglTextureGetTexImage(renderer, glm_ctx, texture,
                              pixel_bytes, bytes_per_row, bytes_per_image,
                              mglRendererCompatRegion(x, y, width, height),
                              format, type, level, slice);
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererGenerateMipmaps(GLMContext glm_ctx, Texture *texture)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        uint32_t err = mglTextureGenerateMipmaps(renderer, glm_ctx, texture);
        if (err != 0u) {
            mglDispatchError(glm_ctx, "mglTextureGenerateMipmaps", (GLenum)err);
        }
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererSyncTextureBufferFromImage(GLMContext glm_ctx, Texture *texture)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx && texture) {
        mglTextureSyncBufferFromImage(renderer, glm_ctx, texture);
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererPrepareImageUnitSlice(GLMContext glm_ctx, uint32_t unit)
{
    if (!glm_ctx || unit >= TEXTURE_UNITS) {
        return;
    }
    ImageUnit *iu = &glm_ctx->state.image_units[unit];
    if (!iu->tex || iu->layered || iu->tex->target != GL_TEXTURE_3D) {
        return;
    }
    mglFlushCommandBuffer(glm_ctx);
    mglRendererFlush(glm_ctx, true);
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx->platform_renderer_shell;
    if (renderer) {
        mglTexturePrepareImageUnitSlice(renderer, glm_ctx, unit);
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererFlushImageUnitSlice(GLMContext glm_ctx, uint32_t unit)
{
    if (!glm_ctx || unit >= TEXTURE_UNITS) {
        return;
    }
    ImageUnit *iu = &glm_ctx->state.image_units[unit];
    if (!iu->tex || iu->layered || iu->tex->target != GL_TEXTURE_3D ||
        iu->access == GL_READ_ONLY) {
        return;
    }
    mglFlushCommandBuffer(glm_ctx);
    mglRendererFlush(glm_ctx, true);
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx->platform_renderer_shell;
    if (renderer) {
        mglTextureFlushImageUnitSlice(renderer, glm_ctx, unit);
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererTexSubImage(GLMContext glm_ctx, Texture *texture, Buffer *buffer,
    size_t source_offset, size_t source_pitch, size_t source_image_size,
    size_t source_size, uint32_t slice, uint32_t level,
    size_t width, size_t height, size_t depth,
    size_t x_offset, size_t y_offset, size_t z_offset)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        mglTextureSubImage(renderer, glm_ctx, texture, buffer,
                              source_offset, source_pitch, source_image_size,
                              source_size, slice, level, width, height, depth,
                              x_offset, y_offset, z_offset);
    }
    mglRendererBackendEnd(&backend_lease);
}

bool mglRendererTexSubImageBytes(GLMContext glm_ctx, Texture *texture,
    const void *bytes, size_t bytes_size,
    size_t source_offset, size_t source_pitch, size_t source_image_size,
    uint32_t slice, uint32_t level,
    size_t width, size_t height, size_t depth,
    size_t x_offset, size_t y_offset, size_t z_offset)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return false;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    bool result = false;
    if (renderer && glm_ctx) {
        result = mglTextureSubImageBytes(renderer, glm_ctx, texture, bytes,
                                   bytes_size, source_offset, source_pitch,
                                   source_image_size, slice, level, width,
                                   height, depth, x_offset, y_offset,
                                   z_offset) != 0;
    }
    mglRendererBackendEnd(&backend_lease);
    return result;
}

void mglRendererCopyTexSubImage(GLMContext glm_ctx, Texture *texture,
    uint32_t slice, int32_t level, int32_t x_offset, int32_t y_offset,
    int32_t x, int32_t y, int32_t width, int32_t height)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        mglBlitCopyTexSubImage(renderer, glm_ctx, texture,
                               slice, level, x_offset, y_offset, x, y, width,
                               height);
    }
    mglRendererBackendEnd(&backend_lease);
}

void mglRendererCopyImageSubData(GLMContext glm_ctx, Texture *source_texture,
    int32_t source_level, int32_t source_x, int32_t source_y, int32_t source_z,
    Texture *destination_texture, int32_t destination_level,
    int32_t destination_x, int32_t destination_y, int32_t destination_z,
    int32_t width, int32_t height, int32_t depth)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) return;
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    if (renderer && glm_ctx) {
        mglBlitCopyImageSubData(
            renderer, glm_ctx, source_texture, source_level,
            source_x, source_y, source_z, destination_texture,
            destination_level, destination_x, destination_y, destination_z,
            width, height, depth);
    }
    mglRendererBackendEnd(&backend_lease);
}

bool mglRendererBufferSubDataGPUOrdered(GLMContext glm_ctx, Buffer *buffer,
                                        size_t offset, size_t size,
                                        const void *bytes)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) {
        return false;
    }
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    bool result = false;
    if (renderer && glm_ctx && buffer && bytes && size > 0u) {
        result = mglBufferSubDataGPUOrdered(renderer, glm_ctx, buffer,
                                            (uint64_t)offset, (uint64_t)size,
                                            bytes) != 0;
    }
    mglRendererBackendEnd(&backend_lease);
    return result;
}

bool mglRendererClearTextureSlicesGPU(GLMContext glm_ctx, Texture *texture,
                                      uint32_t level, uint32_t slice_start,
                                      uint32_t slice_count, int is_3d,
                                      int is_depth, int is_stencil,
                                      double clear_r, double clear_g,
                                      double clear_b, double clear_a,
                                      double clear_depth,
                                      uint32_t clear_stencil)
{
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(glm_ctx, &backend_lease) != 0) {
        return false;
    }
    void *renderer = glm_ctx ? glm_ctx->platform_renderer_shell : NULL;
    bool result = false;
    if (renderer && glm_ctx && texture && slice_count > 0u) {
        result = mglTextureClearSlicesGPU(renderer, glm_ctx, texture, level,
                                          slice_start, slice_count, is_3d,
                                          is_depth, is_stencil, clear_r,
                                          clear_g, clear_b, clear_a,
                                          clear_depth, clear_stencil) != 0;
    }
    mglRendererBackendEnd(&backend_lease);
    return result;
}










/* Owner-first adapter for work that is encoded on the renderer's current
 * command buffer. Dedicated command buffers continue to use the raw helper
 * above because they are not owned by MGLRenderPassManager. */





/* AGX replaceRegion/copyFromBuffer require 256-byte row alignment for many
 * depth/stencil pixel formats even when the logical row is smaller. */
/* kMGLDepthStencilUploadRowAlignment moved to the C twin (log 198). */


/* CPU shadow storage uses five bytes per texel for GL_DEPTH32F_STENCIL8
 * (float depth plus one stencil byte), while Metal's packed depth/stencil
 * upload layout uses an eight-byte texel with stencil at byte 4. */




