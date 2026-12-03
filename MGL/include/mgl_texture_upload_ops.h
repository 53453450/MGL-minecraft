/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_texture_upload_ops.h - C homes of the texture upload leaves (P0-1,
 * log 183): the slice upload (replaceRegion / blit routes) and the dedicated
 * command-buffer copy.  The Objective-C callers keep calling the C entries.
 */

#ifndef MGL_TEXTURE_UPLOAD_OPS_H
#define MGL_TEXTURE_UPLOAD_OPS_H

#include "mgl_render_fwd.h"
#include "glm_context.h"
#include "mgl_region_value.h"

#include <stdbool.h>
#include <stdint.h>
#include "mgl_types_framebuffer.h"
#include "mgl_types_texture.h"


#ifdef __cplusplus
extern "C" {
#endif

/* -copyTextureUploadWithDedicatedCommandBuffer:… */
int mglTextureCopyUploadWithDedicatedCommandBuffer(
    void *renderer, void *sourceBuffer, uint64_t sourceOffset,
    uint64_t sourceBytesPerRow, uint64_t sourceBytesPerImage,
    uint64_t sourceLayerStride, uint64_t layerCount, MGLSizeValue sourceSize,
    void *texture, uint64_t destinationSlice, uint64_t destinationLevel,
    MGLOriginValue destinationOrigin, int flipY, const char *reason,
    /* Optional.  When non-NULL the callee consumes the staging owner: the
     * dedicated-command-buffer path hands it to that buffer's completion (the
     * blit reads the bytes until the GPU is done), the in-frame path returns it
     * at once and relies on the generation guard. */
    MGLTextureStagingOwner **staging_owner_io);

/* -uploadTextureSliceViaBlit:… */
int mglTextureUploadSliceViaBlit(void *renderer, void *texture,
                                 unsigned int texName, GLenum texTarget,
                                 const void *bytes, uint64_t bytesPerRow,
                                 uint64_t bytesPerImage, uint64_t width,
                                 uint64_t height, uint64_t depth, uint64_t level,
                                 uint64_t slice, int flipY);


/* The upload tree moved in log 195. */
int mglTextureUploadFullCPUData(void *renderer, Texture *tex, void *texture,
                                const char *reason);
int mglTextureEncodeBytesUpload(void *renderer, Texture *tex, void *buffer,
                                uint64_t source_offset,
                                uint64_t source_bytes_per_row,
                                uint64_t source_bytes_per_image, uint64_t width,
                                uint64_t height, uint64_t depth, uint64_t slice,
                                uint64_t level, uint64_t xoffset,
                                uint64_t yoffset, uint64_t zoffset,
                                const char *reason);
void mglTextureReUploadExisting(void *renderer, Texture *tex, void *texture,
                                uint32_t pixel_format, uint32_t num_faces,
                                uint32_t upload_level_count, int is_array,
                                int texture1DBackedBy2D,
                                int texture1DArrayBackedBy2DArray,
                                uint32_t tex_type);
void mglTextureReUploadArrayLevel(void *renderer, Texture *tex, void *texture,
                                  uint32_t pixel_format, int face, int level,
                                  int texture1DArrayBackedBy2DArray,
                                  uint32_t tex_type);
void mglTextureFillSafeInitialContents(void *renderer, void *texture,
                                       Texture *tex, uint32_t pixel_format);


/* The dirty-CPU-data upload tree moved in log 196. */
int mglTextureUploadDirty(void *renderer, Texture *tex, void *texture,
                          uint32_t pixel_format, uint32_t num_faces,
                          uint32_t upload_level_count, int is_array,
                          int texture1DBackedBy2D,
                          int texture1DArrayBackedBy2DArray, uint32_t tex_type,
                          int *out_all_levels_uploaded);
int mglTextureUploadDirty3DLevel(void *renderer, Texture *tex, void *texture,
                                 uint32_t pixel_format, int face, int level,
                                 uint64_t width, uint64_t height, uint64_t depth,
                                 int *out_skipped);
int mglTextureUploadDirtyNon3DLevel(void *renderer, Texture *tex, void *texture,
                                    uint32_t pixel_format, int face, int level,
                                    uint64_t width, uint64_t height,
                                    uint64_t depth, int is_array,
                                    int texture1DArrayBackedBy2DArray,
                                    uint32_t tex_type, int *out_skipped);


/* -createMTLTextureFromGLTexture: moved in log 197. */
void *mglTextureCreateFromGLTexture(void *renderer, Texture *tex,
                                    bool *out_contents_undefined);


/* The texSubImage trio moved in log 198. */
struct Buffer_t;
int mglTextureSubImage(void *renderer, GLMContext glm_ctx, Texture *tex,
                       struct Buffer_t *buf, uint64_t src_offset,
                       uint64_t src_pitch, uint64_t src_image_size,
                       uint64_t src_size, uint32_t slice, uint32_t level,
                       uint64_t width, uint64_t height, uint64_t depth,
                       uint64_t xoffset, uint64_t yoffset, uint64_t zoffset);
int mglTextureSubImageBytes(void *renderer, GLMContext glm_ctx, Texture *tex,
                            const void *bytes, uint64_t bytes_size,
                            uint64_t src_offset, uint64_t src_pitch,
                            uint64_t src_image_size, uint32_t slice,
                            uint32_t level, uint64_t width, uint64_t height,
                            uint64_t depth, uint64_t xoffset, uint64_t yoffset,
                            uint64_t zoffset);


/* The last two methods of MGLRenderer+Texture.m moved in log 199. */
struct TextureLevel_t;
void mglTextureTraceSampledReadback(void *renderer, void *texture, Texture *gl_tex,
                                    struct TextureLevel_t *level0,
                                    uint32_t program, uint32_t binding,
                                    const char *stage, const char *reason,
                                    uint64_t hit);
void *mglTextureCreateFallback(void *renderer, Texture *tex);

/* PERF-009/017: process-local upload scratch (expand + 256B align rows). */
uint8_t *mglUploadExpandScratchAcquire(size_t size);
void mglUploadExpandScratchRelease(uint8_t *ptr);
void *mglUploadAlignScratchAcquire(size_t alignment, size_t size);
void mglUploadAlignScratchRelease(void *ptr);

/* GPU-ordered blit subdata for gpu_write_target buffers (avoids CPU-GPU sync). */
int mglBufferSubDataGPUOrdered(void *renderer, GLMContext glm_ctx,
                               struct Buffer_t *buf, uint64_t offset,
                               uint64_t size, const void *bytes);

/* GPU-ordered LoadActionClear of full slices for glClearTexSubImage. */
int mglTextureClearSlicesGPU(void *renderer, GLMContext glm_ctx, Texture *tex,
                             uint32_t level, uint32_t slice_start,
                             uint32_t slice_count, int is_3d, int is_depth,
                             int is_stencil, double clear_r, double clear_g,
                             double clear_b, double clear_a,
                             double clear_depth, uint32_t clear_stencil);


/* --- Merged from mgl_texture_create_ops.h --- */
/* Twin of the .m's mglTextureReplaceRegion (log 183); returns 1 on success
 * instead of raising.  It is also the C home of the region write path. */
int mglTextureReplaceRegionValue(void *texture, MGLRegionValue region,
                                 uint64_t level, uint64_t slice,
                                 const void *bytes, uint64_t bytesPerRow,
                                 uint64_t bytesPerImage, int useSlice);

/* -checkTextureCompleteness:texType:numFaces:effectiveMipmapLevels:
 *  storageMipmapped: */
int mglTextureCheckCompleteness(void *tex, uint32_t tex_type, unsigned num_faces,
                                unsigned int *outEffectiveMipmapLevels,
                                int *outStorageMipmapped);

/* -createMTLTexelBufferTexture:.  Returns the new Metal texture (+1, the
 * caller releases it) or NULL. */
void *mglTextureCreateMTLTexelBufferTexture(void *renderer, void *tex);

/* --- Merged from mgl_texture_mip_ops.h --- */
struct Texture_t;

uint32_t mglTextureGenerateMipmaps(void *renderer, GLMContext glm_ctx,
                                   struct Texture_t *tex);
void mglTextureSyncBufferFromImage(void *renderer, GLMContext glm_ctx,
                                   struct Texture_t *tex);
void mglTexturePrepareImageUnitSlice(void *renderer, GLMContext glm_ctx,
                                     uint32_t unit);
void mglTextureFlushImageUnitSlice(void *renderer, GLMContext glm_ctx,
                                   uint32_t unit);
void mglTextureLogMipDiagnostics(void *renderer, struct Texture_t *tex,
                                 void *texture, uint32_t effective_mip_levels);

/* --- Merged from mgl_texture_readback_clear.h --- */
/* Apply the attachment's pending depth clear (and mark the level written). */
void mglTextureApplyPendingFBODepthClearForReadback(void *renderer,
                                                    Framebuffer *fbo,
                                                    FBOAttachment *attachment,
                                                    Texture *texture_obj,
                                                    void *mtl_texture);

/* Same for colour; attachmentEnum is kept for call-site symmetry. */
void mglTextureApplyPendingFBOColorClearForReadback(void *renderer,
                                                    Framebuffer *fbo,
                                                    FBOAttachment *attachment,
                                                    Texture *texture_obj,
                                                    void *mtl_texture,
                                                    uint32_t attachment_enum);

/* Apply the default framebuffer's pending depth clear. */
void mglTextureApplyPendingDefaultDepthClear(void *renderer, void *mtl_texture);

/* Apply the default framebuffer's pending colour clear. */
void mglTextureApplyPendingDefaultColorClear(void *renderer, void *mtl_texture);

/* --- Merged from mgl_texture_readback_ops.h --- */
/* -readbackStageAndWaitTexture:sourceLevel:sourceSlice:sourceDepthPlane:
 *  copyOrigin:copySize:stagingBytesPerRow:stagingSize:reason:logKind:success:
 *  Returns the staging buffer on success (ownership passes to the caller, which
 *  releases it with mglReleaseMetalObjNoNull once it has read the contents). */
void *mglTextureReadbackStageAndWait(void *renderer, void *sourceTexture,
                                     uint64_t sourceLevel, uint64_t sourceSlice,
                                     uint64_t sourceDepthPlane,
                                     MGLOriginValue copyOrigin,
                                     MGLSizeValue copySize,
                                     uint64_t stagingBytesPerRow,
                                     uint64_t stagingSize, const char *reason,
                                     const char *logKind, int *outSuccess);

int mglTextureReadColorAsBGRA8(void *renderer, void *sourceTexture,
                               uint64_t sourceLevel, uint64_t sourceSlice,
                               uint64_t sourceDepthPlane, void *pixelBytes,
                               uint64_t bytesPerRow, uint64_t bytesPerImage,
                               MGLRegionValue region, int flipY,
                               const char *reason);

int mglTextureReadDepthAsFloat(void *renderer, void *sourceTexture,
                               uint64_t sourceLevel, uint64_t sourceSlice,
                               uint64_t sourceDepthPlane, void *pixelBytes,
                               uint64_t bytesPerRow, uint64_t bytesPerImage,
                               MGLRegionValue region, int storageGLRows,
                               const char *reason);

/* -mtlReadDepthPixels:pixelBytes:bytesPerRow:bytesPerImage:fromRegion: */
void mglTextureReadDepthPixels(void *renderer, GLMContext glm_ctx,
                               void *pixelBytes, uint64_t bytesPerRow,
                               uint64_t bytesPerImage, MGLRegionValue region);

/* Reads GL-ordered stencil bytes of the read framebuffer's packed
 * depth-stencil attachment from the GPU (storage must be Y-flipped, i.e.
 * draw-written).  Returns 0 when that attachment is unsupported here
 * (stencil-only, multisample), leaving the caller's CPU path in charge. */
int mglTextureReadStencilPixels(void *renderer, GLMContext glm_ctx,
                                uint8_t *pixelBytes, uint64_t bytesPerRow,
                                MGLRegionValue region);

/* -mtlReadIntegerPixels:pixelBytes:bytesPerRow:bytesPerImage:fromRegion:
 *  format:type: */
void mglTextureReadIntegerPixels(void *renderer, GLMContext glm_ctx,
                                 void *pixelBytes, uint64_t bytesPerRow,
                                 uint64_t bytesPerImage, MGLRegionValue region,
                                 GLenum format, GLenum type);

/* -mtlGetTexImage:tex:pixelBytes:bytesPerRow:bytesPerImage:fromRegion:format:
 *  type:mipmapLevel:slice: */
void mglTextureGetTexImage(void *renderer, GLMContext glm_ctx, Texture *tex,
                           void *pixelBytes, uint64_t bytesPerRow,
                           uint64_t bytesPerImage, MGLRegionValue region,
                           GLenum format, GLenum type, uint64_t level,
                           uint64_t slice);

/* -mtlReadDrawable:pixelBytes:bytesPerRow:bytesPerImage:fromRegion: */
void mglTextureReadDrawable(void *renderer, GLMContext glm_ctx,
                            void *pixelBytes, uint64_t bytesPerRow,
                            uint64_t bytesPerImage, MGLRegionValue region);

int mglTextureReadIntegerAsRGBA32(void *renderer, void *sourceTexture,
                                  void *pixelBytes, uint64_t bytesPerRow,
                                  uint64_t bytesPerImage, MGLRegionValue region,
                                  uint64_t outputComponents,
                                  uint64_t outputComponentBytes,
                                  const int *componentMap, GLenum packedType,
                                  uint64_t mipmapLevel, uint64_t mtlSlice,
                                  int flipRows);

#ifdef __cplusplus
}
#endif

#endif /* MGL_TEXTURE_UPLOAD_OPS_H */
