/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_blit_drivers.h — two self-contained blit paths moved out of
 * MGLRenderer+Blit.m (P0-1, log 135).
 *
 *   -blitFramebufferResolveMsaaSource:…  -> mglBlitResolveMsaaSource
 *   -copyImageSubDataCpuToCpu:…          -> mglBlitCopyImageSubDataCpuToCpu
 *
 * Both are leaves of the blit family (they call no other Objective-C method of
 * the file), so their only callers switch to these C entries without adding a
 * port.
 */

#ifndef MGL_BLIT_DRIVERS_H
#define MGL_BLIT_DRIVERS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "glm_context.h"        /* GLMContext, GLint/GLsizei */
#include "mgl_region_value.h"    /* MGLRegionValue */
#include "mgl_sync.h"           /* MGLMetalAttachmentSubresource */
#include "mgl_types_texture.h"  /* Texture */
#include <simd/simd.h>
#include "mgl_types_framebuffer.h" /* Framebuffer, FBOAttachment */


#ifdef __cplusplus
extern "C" {
#endif

/* --- Merged from mgl_blit_color_state.h --- */
/* Shared state for mtlBlitFramebuffer color blit helpers.
 * Filled after attachment resolution and clip computation, then passed to the
 * integer / scaled / direct-copy helpers. */
typedef struct MGLBlitColorState {
    GLMContext glm_ctx;
    Framebuffer *readfbo;
    Framebuffer *drawfbo;
    GLenum filter;
    FBOAttachment *readFBOAttachment;
    FBOAttachment *drawFBOAttachment;
    Texture *readTextureObject;
    Texture *drawTextureObject;
    MGLMetalAttachmentSubresource readSubresource;
    MGLMetalAttachmentSubresource drawSubresource;
    void *readtexid;
    void *drawtexid;
    size_t srcTexW, srcTexH, dstTexW, dstTexH;
    int needsFormatConversionBlit;
    int needsRenderTargetSyncBlit;
    int didMsaaResolve;
    int blitNeedsFlip;
    int needsScaledBlit;
    int srcXForward, srcYForward, dstXForward, dstYForward;
    double srcMinX, srcMaxX, srcMinY, srcMaxY;
    double dstMinX, dstMaxX, dstMinY, dstMaxY;
    double srcW, srcH, dstW, dstH;
    int64_t copySrcX, copySrcY, copyDstX, copyDstY, copyW, copyH;
    int64_t srcMetalY, dstMetalY;
    double scaledDstMetalY;
    int srcGLOrder, dstGLOrder;
} MGLBlitColorState;

/* -resolveIntegerMultisampleTexture:toTexture:srcOrigin:dstOrigin:size:reason: */
bool mglBlitResolveIntegerMultisampleTexture(void *renderer, void *source_texture,
                                             void *dest_texture,
                                             MGLOriginValue src_origin,
                                             MGLOriginValue dst_origin,
                                             MGLSizeValue size,
                                             const char *reason);

/* Readback helpers: both return a uniform +1 handle (created or retained), so
 * the Objective-C callers adopt the result with __bridge_transfer. */
void *mglBlitResolvedReadbackTexture(void *renderer, void *source_texture,
                                     size_t source_level, size_t source_slice,
                                     size_t source_depth_plane,
                                     const char *reason);
void *mglBlitDepthFloatTextureForReadback(void *renderer, void *source_texture,
                                          const char *reason);

/* -blitFramebufferDepthStencil:srcX0:… (returns the remaining clear mask). */
GLbitfield mglBlitDepthStencil(void *renderer, GLMContext glm_ctx, GLint src_x0,
                               GLint src_y0, GLint src_x1, GLint src_y1,
                               GLint dst_x0, GLint dst_y0, GLint dst_x1,
                               GLint dst_y1, GLbitfield mask, GLenum filter);

/* -blitFramebufferIntegerColorWithState: */
bool mglBlitIntegerColorWithState(void *renderer,
                                  const MGLBlitColorState *state);

/* -blitFramebufferDirectColorCopyWithState: */
void mglBlitDirectColorWithState(void *renderer,
                                 const MGLBlitColorState *state);


/* Resolve a multisample (native or emulated) source into a fresh single-sample
 * texture and rewrite *read_texid_ptr / *read_subresource_ptr.  Returns false
 * when no resolve could be encoded (the method's NO). */
bool mglBlitResolveMsaaSource(void *renderer, void **read_texid_ptr,
                              void *draw_texid,
                              MGLMetalAttachmentSubresource *read_subresource_ptr,
                              size_t src_tex_w, size_t src_tex_h,
                              Texture *read_texture_object,
                              int *out_did_msaa_resolve);

/* Read a texture region back through a blit encoder into `bytes`.
 * Was -readTextureRegionViaBlit:region:slice:level:bytes:bytesPerRow:
 * bytesPerImage:reason:.  Returns true when the readback landed. */
bool mglBlitReadTextureRegion(void *renderer, void *texture,
                              MGLRegionValue region, size_t slice, size_t level,
                              void *bytes, size_t bytes_per_row,
                              size_t bytes_per_image, const char *reason);

/* Texture-to-texture copyTexSubImage blit (source = the current read
 * framebuffer attachment).  Was -mtlCopyTexSubImageViaTextureBlit:tex:… */
bool mglBlitCopyTexSubImageViaTextureBlit(
    void *renderer, GLMContext glm_ctx, Texture *tex, void *dest_texture,
    size_t slice, size_t level, int64_t xoffset, int64_t yoffset, int64_t x,
    int64_t y, size_t width, size_t height);

/* Raw CPU-to-CPU copy between matching-format textures that both have CPU
 * data.  Returns true when the copy succeeded (the caller then returns). */
bool mglBlitCopyImageSubDataCpuToCpu(
    void *renderer, GLMContext glm_ctx, Texture *src_tex, void *src_texture,
    uint32_t src_type, GLint src_level, GLint src_x, GLint src_y, GLint src_z,
    Texture *dst_tex, void *dst_texture, uint32_t dst_type, GLint dst_level,
    GLint dst_x, GLint dst_y, GLint dst_z, GLsizei width, GLsizei height,
    GLsizei depth);

/* Metal-to-Metal format-conversion copy for copyImageSubData (source and
 * destination have different Metal pixel formats: read the source through
 * getBytes, write the destination through replaceRegion).  Was
 * -copyImageSubDataFormatConversion:….  Returns true when the path was taken
 * (the caller then returns) — the method's YES/NO. */
bool mglBlitCopyImageSubDataFormatConversion(
    void *renderer, GLMContext glm_ctx, Texture *src_tex, void *src_texture,
    uint32_t src_type, GLint src_level, GLint src_x, GLint src_y, GLint src_z,
    Texture *dst_tex, void *dst_texture, uint32_t dst_type, GLint dst_level,
    GLint dst_x, GLint dst_y, GLint dst_z, GLsizei width, GLsizei height,
    GLsizei depth);
/* Post-blit CPU readback for copyImageSubData: read the blitted region back
 * from the destination Metal texture so the CPU data stays authoritative.
 * Was -copyImageSubDataPostBlitReadback:dstTexture:….  Returns true when the
 * readback landed (the method's YES). */
bool mglBlitCopyImageSubDataPostBlitReadback(
    void *renderer, Texture *dst_tex, void *dst_texture, uint32_t dst_type,
    GLint dst_level, GLint dst_x, GLint dst_y, GLint dst_z, GLsizei width,
    GLsizei height, GLsizei depth);

/* The whole glCopyImageSubData dispatch: 3D-destination workaround, CPU-to-CPU,
 * format conversion, then the blit encoder path plus the post-blit readback.
 * Was -(void)mtlCopyImageSubData:srcTexture:… (the caller in
 * MGLRenderer+Texture.m used to send it as a message). */
void mglBlitCopyImageSubData(void *renderer, GLMContext glm_ctx,
                             Texture *src_tex, GLint src_level, GLint src_x,
                             GLint src_y, GLint src_z, Texture *dst_tex,
                             GLint dst_level, GLint dst_x, GLint dst_y,
                             GLint dst_z, GLsizei width, GLsizei height,
                             GLsizei depth);

/* Resolve the read/draw framebuffer attachments for the blitFramebuffer path
 * (drawable fallback included) and publish them into `st`.  Was
 * -resolveBlitFramebufferAttachments:srcX0:…:outState:outReadAttachment:.
 * Returns false when the caller must abandon the blit (the method's NO). */
bool mglBlitResolveFramebufferAttachments(
    void *renderer, GLMContext glm_ctx, GLint src_x0, GLint src_y0, GLint src_x1,
    GLint src_y1, GLint dst_x0, GLint dst_y0, GLint dst_x1, GLint dst_y1,
    MGLBlitColorState *st, GLenum *out_read_attachment);

/* glCopyTexSubImage CPU path: read the framebuffer region back as BGRA8, flip /
 * convert it for the destination Metal format and upload it.  Was
 * -(void)mtlCopyTexSubImage:tex:slice:mipmapLevel:xoffset:yoffset:x:y:width:
 * height:. */
void mglBlitCopyTexSubImage(void *renderer, GLMContext glm_ctx, Texture *tex,
                            size_t slice, size_t level, int64_t xoffset,
                            int64_t yoffset, int64_t x, int64_t y, size_t width,
                            size_t height);

/* The whole glBlitFramebuffer dispatch: depth/stencil pre-pass, attachment
 * resolve, pending read clear, MSAA resolve, the blit plan, then the integer /
 * scaled / direct color paths.  Was -(void)mtlBlitFramebuffer:srcX0:…. */
void mglBlitFramebufferDispatch(void *renderer, GLMContext glm_ctx, GLint src_x0,
                                GLint src_y0, GLint src_x1, GLint src_y1,
                                GLint dst_x0, GLint dst_y0, GLint dst_x1,
                                GLint dst_y1, GLbitfield mask, GLenum filter);

/* Scaled color blit for the blitFramebuffer path (render-pass shader draw).
 * Was -blitFramebufferScaledColorWithState:.  Returns true when the scaled
 * blit was performed (the caller then returns) — the method's YES/NO. */
bool mglBlitFramebufferScaledColorWithState(void *renderer,
                                            MGLBlitColorState *st);


/* --- Merged from mgl_blit_pipelines.h --- */
/* glm_context.h must precede the mgl_types_* headers: they expect the GL base
 * types and size_t to be declared already. */



/* Scaled-blit uniform block.  Lived in the Objective-C
 * MGLRenderer+Blit_Private.h until the C swap-diagnostics copy path needed the
 * same layout; the Metal shader mirrors it (MGL/aux_shaders/scaled_blit.metal),
 * so keep the field order in sync. */
typedef struct MGLScaledBlitParams_t {
    vector_float4 uvRect; /* xy=min, zw=max in normalized Metal texture coordinates. */
    float forceOpaqueAlpha;
    vector_float3 _padding;
} MGLScaledBlitParams;

/* Diagnostic switch for the swap/present trace-and-copy paths (formerly
 * kMGLSwapPresentDiagnostics in MGLRenderer+Blit_Private.h, which the C swap
 * diagnostics cannot include).  An enum, so includers that never read it do not
 * warn; 0 keeps the diagnostics off, which is how MGL has always been built.
 * The ObjC branches that test it fold away exactly as they did before. */
enum { kMglSwapPresentDiagnostics = 0 };

/* Scaled-blit pipeline for a colour pixel format (BGRA-substituted). */
void *mglBlitScaledPipelineForPixelFormat(void *renderer, uint32_t pixel_format);

/* Scaled depth(-stencil) blit pipeline for a depth pixel format. */
void *mglBlitScaledDepthPipelineForPixelFormat(void *renderer, uint32_t pixel_format);


/* MSAA integer resolve compute pipeline. */
void *mglBlitMsaaIntegerResolvePipeline(void *renderer, int signed_integer);

/* Emulated MS (texture2d_array planes) float average-resolve pipeline. */
void *mglBlitEmulatedMsResolvePipeline(void *renderer);

/* Clear-rect pipeline for the given colour/depth/stencil formats and write
 * masks (color_write_mask in MGLColorWriteMask bits, None = no colour); a
 * valid stencil format means the clear writes stencil. */
void *mglBlitClearRectPipeline(void *renderer, uint32_t color_format,
                               uint32_t depth_format, uint32_t stencil_format,
                               uint32_t color_write_mask, int writes_depth);

/* Integer-format clear: the scaled-blit integer fragment entry reading a 1x1
 * texture that holds the clear value, with the given write mask. */
void *mglBlitClearIntegerPipeline(void *renderer, uint32_t color_format,
                                  uint32_t color_write_mask);

/* Nearest/linear scaled-blit sampler (cached in the backend blit cache). */
void *mglBlitScaledSamplerForFilter(void *renderer, uint32_t filter);

/* Depth-stencil state used by the scissored clear (always-compare, write on). */
void *mglBlitClearRectDepthState(void *renderer);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BLIT_DRIVERS_H */
