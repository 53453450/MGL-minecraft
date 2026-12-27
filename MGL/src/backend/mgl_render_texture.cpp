/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_metal.h"
#include "mgl_texture_compat.h"
#include "mgl_vertex_format.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_pixel.h"
#include "mgl_render_api_readback.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_render_pixel.h"
#include "mgl_sampler_plan.h"
#include "mgl_pixel_format.h"
extern "C" {
#include "pixel_utils.h"
void mglExecutorNoteExternalTextureWrite(const void *mtl_tex);
}
#include "mgl_renderer_backend.h"
#include "mgl_air_loader.h"
#include "mgl_air_tess_abi.h"
#include "mgl_aux_assets.h"
#include "mgl_pipeline_cache_state.h"
#include "mgl_env_flags.h"
#include "mgl_program_reflection.h"
#include "mgl_types_buffer.h"
#include "mgl_types_texture.h"
#include "mgl_types_program.h"
#include "mgl_types_sync.h"
#include "mgl_render_internal.h"
#include "mgl_render_values.h"
#include "mgl_capability.h"
#include "mgl_sync.h"
#include "glm_limits.h"
#include "mgl_shader_abi.h"
#include "mgl_buffer_slots.h"
#include "mgl_buffer_plan.h"
#include "mgl_tess_domain.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <chrono>
#include <tuple>
#include <utility>
#include <vector>

#include <mach/mach.h>
#include <Block.h>
#include <objc/runtime.h>
#include "mgl_texture_backend.h"
#include "mgl_metal_ref.h"

int mglRenderGetTextureInfo(const void *texture,
                               MGLRenderTextureInfo *info_out) {
    if (info_out) *info_out = {};
    const MTL::Texture *object = static_cast<const MTL::Texture *>(texture);
    if (!object || !info_out) return -1;
    info_out->pixel_format = static_cast<uint32_t>(object->pixelFormat());
    info_out->texture_type = static_cast<uint32_t>(object->textureType());
    info_out->width = object->width();
    info_out->height = object->height();
    info_out->depth = object->depth();
    info_out->mipmap_level_count = object->mipmapLevelCount();
    info_out->array_length = object->arrayLength();
    info_out->usage = static_cast<uint64_t>(object->usage());
    info_out->storage_mode = static_cast<uint32_t>(object->storageMode());
    info_out->sample_count = object->sampleCount();
    return 0;
}

int mglRenderTextureIsFramebufferOnly(const void *texture) {
    const MTL::Texture *object = static_cast<const MTL::Texture *>(texture);
    return object && object->isFramebufferOnly() ? 1 : 0;
}

int mglRenderCreateTextureView(void* texture,
                                  uint32_t pixel_format,
                                  void** texture_view_out) {
    if (texture_view_out) *texture_view_out = nullptr;
    MTL::Texture* source = static_cast<MTL::Texture*>(texture);
    if (!source || !texture_view_out) return -1;
    const uint32_t src_pf = static_cast<uint32_t>(source->pixelFormat());
    if (src_pf != pixel_format) {
        const int src_ds = mglRenderMetalPixelFormatIsDepthOrStencil(src_pf);
        const int dst_ds = mglRenderMetalPixelFormatIsDepthOrStencil(pixel_format);
        if (src_ds != dst_ds)
            return -1;
    }
    MTL::Texture* view = source->newTextureView(
        static_cast<MTL::PixelFormat>(pixel_format));
    if (!view) return -1;
    *texture_view_out = view;
    return 0;
}

uint32_t mglRenderSampledViewPixelFormat(uint32_t depth_stencil_mode,
                                         uint32_t pixel_format) {
    /* GL 4.6 §8.23.1: STENCIL_INDEX mode samples the stencil aspect. */
    if (!mglDepthStencilModeIsStencil(depth_stencil_mode)) return pixel_format;
    switch (static_cast<MTL::PixelFormat>(pixel_format)) {
    case MTL::PixelFormatDepth32Float_Stencil8:
        return static_cast<uint32_t>(MTL::PixelFormatX32_Stencil8);
    case MTL::PixelFormatDepth24Unorm_Stencil8:
        return static_cast<uint32_t>(MTL::PixelFormatX24_Stencil8);
    default:
        return pixel_format;
    }
}

int mglRenderSampledTextureViewForBaseLevel(
    Texture *texture_object,
    void *source_texture,
    void **view_out) {
    if (view_out) *view_out = nullptr;
    MTL::Texture *source = static_cast<MTL::Texture *>(source_texture);
    if (!texture_object || !source || !view_out || texture_object->mipmap_levels == 0u) {
        if (view_out) *view_out = source_texture;
        return 0;
    }
    const uint32_t base = texture_object->params.base_level;
    if (base >= texture_object->mipmap_levels || base >= source->mipmapLevelCount()) {
        *view_out = source_texture;
        return 0;
    }
    uint32_t max_level = texture_object->params.max_level == 1000u
        ? texture_object->mipmap_levels - 1u : texture_object->params.max_level;
    if (max_level < base) max_level = base;
    if (max_level >= texture_object->mipmap_levels) max_level = texture_object->mipmap_levels - 1u;
    if (max_level >= source->mipmapLevelCount()) max_level = source->mipmapLevelCount() - 1u;
    const uint64_t level_count = static_cast<uint64_t>(max_level - base + 1u);
    uint64_t slice_count = source->arrayLength();
    const auto type = source->textureType();
    if (type == MTL::TextureTypeCube || type == MTL::TextureTypeCubeArray) {
        slice_count *= 6u;
    }
    const uint32_t source_format = static_cast<uint32_t>(source->pixelFormat());
    uint32_t view_format = mglRenderSampledViewPixelFormat(
        texture_object->params.depth_stencil_mode, source_format);
    if (texture_object->internalformat == GL_R32F &&
        source_format == 53u /* MTL::PixelFormatR32Uint */) {
        view_format = 55u /* MTL::PixelFormatR32Float */;
    }
    /* GL 4.6 §11.1.3.5: depth lookups return (D, 0, 0, 1). */
    const uint32_t components =
        mglRenderTextureDataKindForPixelFormat(source_format) ==
                MGL_RENDER_TEXTURE_DATA_KIND_DEPTH
            ? 1u
            : mglRenderStoredColorComponents(texture_object->internalformat);
    uint32_t swizzle_red = mglRenderMTLSwizzleForGLSwizzle(
        texture_object->params.swizzle_r, components);
    uint32_t swizzle_green = mglRenderMTLSwizzleForGLSwizzle(
        texture_object->params.swizzle_g, components);
    uint32_t swizzle_blue = mglRenderMTLSwizzleForGLSwizzle(
        texture_object->params.swizzle_b, components);
    uint32_t swizzle_alpha = mglRenderMTLSwizzleForGLSwizzle(
        texture_object->params.swizzle_a, components);
    /* Formats expanded/baked at upload must not get Metal view swizzle. */
    const bool upload_swizzle_baked =
        texture_object->params.swizzled &&
        !mglTextureIsRenderTarget(texture_object) &&
        mglRenderTextureSwizzleUsesUploadBake(
            texture_object->internalformat, 1,
            static_cast<uint32_t>(source->pixelFormat())) != 0;
    if (upload_swizzle_baked) {
        swizzle_red = static_cast<uint32_t>(MTL::TextureSwizzleRed);
        swizzle_green = static_cast<uint32_t>(MTL::TextureSwizzleGreen);
        swizzle_blue = static_cast<uint32_t>(MTL::TextureSwizzleBlue);
        swizzle_alpha = static_cast<uint32_t>(MTL::TextureSwizzleAlpha);
    }
    const bool identity =
        swizzle_red == static_cast<uint32_t>(MTL::TextureSwizzleRed) &&
        swizzle_green == static_cast<uint32_t>(MTL::TextureSwizzleGreen) &&
        swizzle_blue == static_cast<uint32_t>(MTL::TextureSwizzleBlue) &&
        swizzle_alpha == static_cast<uint32_t>(MTL::TextureSwizzleAlpha);
    if (level_count == 0u ||
        (base == 0u && level_count >= source->mipmapLevelCount() &&
         identity && view_format == source_format)) {
        *view_out = source_texture;
        return 0;
    }
    MGLBaseLevelViewCache &cache =
        mglTextureBackendEnsure(texture_object)->base_level_view;
    if (cache.view &&
        cache.source == source_texture &&
        static_cast<uint32_t>(static_cast<MTL::Texture *>(
            cache.view)->pixelFormat()) == view_format &&
        cache.base == base &&
        cache.max == max_level &&
        cache.swizzle_r ==
            (GLuint)texture_object->params.swizzle_r &&
        cache.swizzle_g ==
            (GLuint)texture_object->params.swizzle_g &&
        cache.swizzle_b ==
            (GLuint)texture_object->params.swizzle_b &&
        cache.swizzle_a ==
            (GLuint)texture_object->params.swizzle_a) {
        *view_out = cache.view;
        return 0;
    }

    void *view_handle = nullptr;
    if (mglRenderCreateTextureViewRange(
            source_texture, view_format,
            static_cast<uint32_t>(type), base, level_count, 0u, slice_count,
            identity ? 0 : 1, swizzle_red, swizzle_green, swizzle_blue,
            swizzle_alpha, &view_handle) != 0 || !view_handle) {
        *view_out = source_texture;
        return 0;
    }
    if (cache.view) {
        static_cast<NS::Object *>(cache.view)->release();
    }
    static_cast<NS::Object *>(view_handle)->retain();
    cache.view = view_handle;
    cache.source = source_texture;
    cache.base = base;
    cache.max = max_level;
    cache.swizzle_r =
        (GLuint)texture_object->params.swizzle_r;
    cache.swizzle_g =
        (GLuint)texture_object->params.swizzle_g;
    cache.swizzle_b =
        (GLuint)texture_object->params.swizzle_b;
    cache.swizzle_a =
        (GLuint)texture_object->params.swizzle_a;
    static_cast<NS::Object *>(view_handle)->release();
    *view_out = cache.view;
    return 0;
}


extern "C"
uint32_t mglRenderTextureTypeForShaderResource(
    uint32_t has_resource,
    uint32_t image_dim,
    uint32_t image_arrayed,
    uint32_t image_multisampled) {
    if (!has_resource) return 0u;
    switch (image_dim) {
        case MGL_IMAGE_DIM_1D:
            /* GL 1D/1D-array textures are backed by Metal 2D/2D-array storage
             * (see mglRenderTextureTargetPlan); AIR lowers sampler1DArray the same way. */
            return static_cast<uint32_t>(
                image_arrayed ? MTL::TextureType2DArray : MTL::TextureType2D);
        case MGL_IMAGE_DIM_2D:
            if (image_multisampled) {
                /* Metal cannot shader-write texture2d_ms. Non-RT MS images and
                 * sampler2DMS* are backed as texture2d_array sample planes, and
                 * AIR always declares texture2d_array for MS. Match that type
                 * here so binding does not replace the real texture with a
                 * Multisample fallback (CTS shader_image_load_store WriteMS). */
                (void)image_arrayed;
                return static_cast<uint32_t>(MTL::TextureType2DArray);
            }
            return static_cast<uint32_t>(
                image_arrayed ? MTL::TextureType2DArray : MTL::TextureType2D);
        case MGL_IMAGE_DIM_3D:
            return static_cast<uint32_t>(MTL::TextureType3D);
        case MGL_IMAGE_DIM_CUBE:
            return static_cast<uint32_t>(
                image_arrayed ? MTL::TextureTypeCubeArray
                              : MTL::TextureTypeCube);
        case MGL_IMAGE_DIM_RECT:
            return static_cast<uint32_t>(MTL::TextureType2D);
        case MGL_IMAGE_DIM_BUFFER:
            return static_cast<uint32_t>(MTL::TextureTypeTextureBuffer);
        default:
            return 0u;
    }
}

extern "C"
int32_t mglRenderTextureIndexForMetalType(uint32_t texture_type) {
    switch (static_cast<MTL::TextureType>(texture_type)) {
        case MTL::TextureType1D:
            return _TEXTURE_1D;
        case MTL::TextureType1DArray:
            return _TEXTURE_1D_ARRAY;
        case MTL::TextureType2D:
            return _TEXTURE_2D;
        case MTL::TextureType2DMultisample:
            return _TEXTURE_2D_MULTISAMPLE;
        case MTL::TextureType2DArray:
            return _TEXTURE_2D_ARRAY;
        case MTL::TextureType2DMultisampleArray:
            return _TEXTURE_2D_MULTISAMPLE_ARRAY;
        case MTL::TextureType3D:
            return _TEXTURE_3D;
        case MTL::TextureTypeCube:
            return _TEXTURE_CUBE_MAP;
        case MTL::TextureTypeCubeArray:
            return _TEXTURE_CUBE_MAP_ARRAY;
        case MTL::TextureTypeTextureBuffer:
            return _TEXTURE_BUFFER;
        default:
            return -1;
    }
}

extern "C"
uint32_t mglRenderTextureDataKindForPixelFormat(uint32_t pixel_format) {
    switch (static_cast<MTL::PixelFormat>(pixel_format)) {
        case MTL::PixelFormatR8Sint:
        case MTL::PixelFormatRG8Sint:
        case MTL::PixelFormatRGBA8Sint:
        case MTL::PixelFormatR16Sint:
        case MTL::PixelFormatRG16Sint:
        case MTL::PixelFormatRGBA16Sint:
        case MTL::PixelFormatR32Sint:
        case MTL::PixelFormatRG32Sint:
        case MTL::PixelFormatRGBA32Sint:
            return MGL_RENDER_TEXTURE_DATA_KIND_SINT;

        case MTL::PixelFormatR8Uint:
        case MTL::PixelFormatRG8Uint:
        case MTL::PixelFormatRGBA8Uint:
        case MTL::PixelFormatR16Uint:
        case MTL::PixelFormatRG16Uint:
        case MTL::PixelFormatRGBA16Uint:
        case MTL::PixelFormatR32Uint:
        case MTL::PixelFormatRG32Uint:
        case MTL::PixelFormatRGBA32Uint:
        case MTL::PixelFormatRGB10A2Uint:
        case MTL::PixelFormatStencil8:
        case MTL::PixelFormatX32_Stencil8:
        case MTL::PixelFormatX24_Stencil8:
            return MGL_RENDER_TEXTURE_DATA_KIND_UINT;

        case MTL::PixelFormatInvalid:
            return MGL_RENDER_TEXTURE_DATA_KIND_UNKNOWN;

        case MTL::PixelFormatDepth16Unorm:
        case MTL::PixelFormatDepth32Float:
        case MTL::PixelFormatDepth24Unorm_Stencil8:
        case MTL::PixelFormatDepth32Float_Stencil8:
            return MGL_RENDER_TEXTURE_DATA_KIND_DEPTH;

        default:
            return MGL_RENDER_TEXTURE_DATA_KIND_FLOAT;
    }
}

extern "C"
const char* mglRenderTextureDataKindName(uint32_t kind) {
    switch (kind) {
        case MGL_RENDER_TEXTURE_DATA_KIND_FLOAT:
            return "float";
        case MGL_RENDER_TEXTURE_DATA_KIND_SINT:
            return "sint";
        case MGL_RENDER_TEXTURE_DATA_KIND_UINT:
            return "uint";
        case MGL_RENDER_TEXTURE_DATA_KIND_DEPTH:
            return "depth";
        default:
            return "unknown";
    }
}

extern "C"
int mglRenderMetalLayerPixelFormatIsSupported(uint32_t pixel_format) {
    switch (static_cast<MTL::PixelFormat>(pixel_format)) {
        case MTL::PixelFormatBGRA8Unorm:
        case MTL::PixelFormatBGRA8Unorm_sRGB:
        case MTL::PixelFormatRGBA16Float:
        case MTL::PixelFormatRGB10A2Unorm:
        case MTL::PixelFormatBGR10A2Unorm:
            return 1;
        default:
            return 0;
    }
}

extern "C"
int mglRenderTextureUploadRoute(uint32_t texture_type,
                                   uint32_t storage_mode,
                                   int has_agx_3d_copy_bug) {

    const uint32_t kMTLTextureType1D = 0u;
    const uint32_t kMTLTextureType1DArray = 1u;
    const uint32_t kMTLTextureType3D = 7u;
    const uint32_t kMTLStorageModePrivate = 2u;


    if ((texture_type == kMTLTextureType1D ||
         texture_type == kMTLTextureType1DArray) &&
        storage_mode != kMTLStorageModePrivate) {
        return MGL_RENDER_TEXTURE_UPLOAD_ROUTE_REPLACE_1D;
    }


    if (texture_type == kMTLTextureType3D && has_agx_3d_copy_bug) {
        if (storage_mode == kMTLStorageModePrivate) {
            return MGL_RENDER_TEXTURE_UPLOAD_ROUTE_REJECT;
        }
        return MGL_RENDER_TEXTURE_UPLOAD_ROUTE_REPLACE_3D;
    }

    return MGL_RENDER_TEXTURE_UPLOAD_ROUTE_BLIT;
}

extern "C"
void mglRenderCopyTextureBytesToBGRA8(
    const void* src, uint64_t src_bytes_per_row,
    void* dst, uint64_t dst_bytes_per_row,
    uint64_t width, uint64_t height,
    uint32_t pixel_format, int flip_y) {
    if (!src || !dst || width == 0u || height == 0u) {
        return;
    }

    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    bool sourceIsRGBA =
        (pf == MTL::PixelFormatRGBA8Unorm ||
         pf == MTL::PixelFormatRGBA8Unorm_sRGB);
    bool sourceIsRGBA32Float = (pf == MTL::PixelFormatRGBA32Float);
    bool sourceIsR8 = (pf == MTL::PixelFormatR8Unorm);
    bool sourceIsRG8 = (pf == MTL::PixelFormatRG8Unorm);
    bool sourceIsR16Unorm = (pf == MTL::PixelFormatR16Unorm);
    bool sourceIsRG16Unorm = (pf == MTL::PixelFormatRG16Unorm);
    bool sourceIsRGBA16Unorm = (pf == MTL::PixelFormatRGBA16Unorm);
    bool sourceIsR16Snorm = (pf == MTL::PixelFormatR16Snorm);
    bool sourceIsRG16Snorm = (pf == MTL::PixelFormatRG16Snorm);
    bool sourceIsRGBA16Snorm = (pf == MTL::PixelFormatRGBA16Snorm);
    bool sourceIsBGR5A1 = (pf == MTL::PixelFormatBGR5A1Unorm);
    bool sourceIsABGR4 = (pf == MTL::PixelFormatABGR4Unorm);
    bool sourceIsRG11B10Float = (pf == MTL::PixelFormatRG11B10Float);
    bool sourceIsR32Float = (pf == MTL::PixelFormatR32Float);
    bool sourceIsRG32Float = (pf == MTL::PixelFormatRG32Float);
    bool sourceIsRG16Float = (pf == MTL::PixelFormatRG16Float);
    bool sourceIsR16Float = (pf == MTL::PixelFormatR16Float);
    bool sourceIsRGBA16Float = (pf == MTL::PixelFormatRGBA16Float);
    bool sourceIsBGR10A2 = (pf == MTL::PixelFormatBGR10A2Unorm);
    bool sourceIsRGB10A2 = (pf == MTL::PixelFormatRGB10A2Unorm);
    bool sourceIsR8Snorm = (pf == MTL::PixelFormatR8Snorm);
    bool sourceIsRG8Snorm = (pf == MTL::PixelFormatRG8Snorm);
    bool sourceIsRGBA8Snorm = (pf == MTL::PixelFormatRGBA8Snorm);
    bool sourceIsR8Uint = (pf == MTL::PixelFormatR8Uint);
    bool sourceIsR8Sint = (pf == MTL::PixelFormatR8Sint);
    bool sourceIsRG8Uint = (pf == MTL::PixelFormatRG8Uint);
    bool sourceIsRG8Sint = (pf == MTL::PixelFormatRG8Sint);
    bool sourceIsRGBA8Uint = (pf == MTL::PixelFormatRGBA8Uint);
    bool sourceIsRGBA8Sint = (pf == MTL::PixelFormatRGBA8Sint);
    bool sourceIsRGB9E5 = (pf == MTL::PixelFormatRGB9E5Float);

    const uint8_t* srcBytes = static_cast<const uint8_t*>(src);
    uint8_t* dstBytes = static_cast<uint8_t*>(dst);
    for (uint64_t y = 0; y < height; y++) {
        const uint8_t* srcRow = srcBytes + (y * src_bytes_per_row);
        uint64_t dstY = flip_y ? (height - 1u - y) : y;
        uint8_t* dstRow = dstBytes + (dstY * dst_bytes_per_row);

        if (!sourceIsRGBA && !sourceIsRGBA32Float && !sourceIsR8 && !sourceIsRG8 &&
            !sourceIsR16Unorm && !sourceIsRG16Unorm && !sourceIsRGBA16Unorm &&
            !sourceIsR16Snorm && !sourceIsRG16Snorm && !sourceIsRGBA16Snorm &&
            !sourceIsBGR5A1 && !sourceIsABGR4 && !sourceIsRG11B10Float &&
            !sourceIsR32Float && !sourceIsRG32Float && !sourceIsRG16Float &&
            !sourceIsR16Float && !sourceIsRGBA16Float && !sourceIsBGR10A2 &&
            !sourceIsRGB10A2 &&
            !sourceIsR8Snorm && !sourceIsRG8Snorm && !sourceIsRGBA8Snorm &&
            !sourceIsR8Uint && !sourceIsR8Sint && !sourceIsRG8Uint && !sourceIsRG8Sint &&
            !sourceIsRGBA8Uint && !sourceIsRGBA8Sint && !sourceIsRGB9E5) {
            memcpy(dstRow, srcRow, width * 4u);
            continue;
        }

        for (uint64_t x = 0; x < width; x++) {
            uint8_t* d = dstRow + (x * 4u);
            if (sourceIsRGBA32Float) {
                const float* s = reinterpret_cast<const float*>(
                    srcRow + (x * sizeof(float) * 4u));
                d[0] = mglRenderFloatToUnorm8(s[2]);
                d[1] = mglRenderFloatToUnorm8(s[1]);
                d[2] = mglRenderFloatToUnorm8(s[0]);
                d[3] = mglRenderFloatToUnorm8(s[3]);
            } else if (sourceIsRGBA16Float) {
                uint16_t components[4] = {0u, 0u, 0u, 0u};
                memcpy(components, srcRow + x * sizeof(components),
                       sizeof(components));
                d[0] = mglRenderFloatToUnorm8(
                    mglHalfToFloat(components[2]));
                d[1] = mglRenderFloatToUnorm8(
                    mglHalfToFloat(components[1]));
                d[2] = mglRenderFloatToUnorm8(
                    mglHalfToFloat(components[0]));
                d[3] = mglRenderFloatToUnorm8(
                    mglHalfToFloat(components[3]));
            } else if (sourceIsRG11B10Float) {
                uint32_t packed = 0u;
                memcpy(&packed, srcRow + x * sizeof(packed), sizeof(packed));
                d[0] = mglRenderFloatToUnorm8(
                    mglUnpackUnsignedFloatComponent(packed >> 22u, 5u));
                d[1] = mglRenderFloatToUnorm8(
                    mglUnpackUnsignedFloatComponent(packed >> 11u, 6u));
                d[2] = mglRenderFloatToUnorm8(
                    mglUnpackUnsignedFloatComponent(packed, 6u));
                d[3] = 255u;
            } else if (sourceIsRG32Float) {
                const float* s = reinterpret_cast<const float*>(
                    srcRow + (x * sizeof(float) * 2u));
                d[0] = 0u;
                d[1] = mglRenderFloatToUnorm8(s[1]);
                d[2] = mglRenderFloatToUnorm8(s[0]);
                d[3] = 255u;
            } else if (sourceIsR32Float) {
                float component = 0.0f;
                memcpy(&component, srcRow + x * sizeof(component),
                       sizeof(component));
                d[0] = 0u;
                d[1] = 0u;
                d[2] = mglRenderFloatToUnorm8(component);
                d[3] = 255u;
            } else if (sourceIsRG16Float) {
                uint16_t components[2] = {0u, 0u};
                memcpy(components, srcRow + x * sizeof(components),
                       sizeof(components));
                d[0] = 0u;
                d[1] = mglRenderFloatToUnorm8(
                    mglHalfToFloat(components[1]));
                d[2] = mglRenderFloatToUnorm8(
                    mglHalfToFloat(components[0]));
                d[3] = 255u;
            } else if (sourceIsR16Float) {
                uint16_t component = 0u;
                memcpy(&component, srcRow + x * sizeof(component),
                       sizeof(component));
                d[0] = 0u;
                d[1] = 0u;
                d[2] = mglRenderFloatToUnorm8(mglHalfToFloat(component));
                d[3] = 255u;
            } else if (sourceIsRGBA16Unorm) {
                uint16_t components[4] = {0u, 0u, 0u, 0u};
                memcpy(components, srcRow + x * sizeof(components),
                       sizeof(components));
                d[0] = (uint8_t)((components[2] * 255u + 32767u) / 65535u);
                d[1] = (uint8_t)((components[1] * 255u + 32767u) / 65535u);
                d[2] = (uint8_t)((components[0] * 255u + 32767u) / 65535u);
                d[3] = (uint8_t)((components[3] * 255u + 32767u) / 65535u);
            } else if (sourceIsRG16Unorm) {
                uint16_t components[2] = {0u, 0u};
                memcpy(components, srcRow + x * sizeof(components),
                       sizeof(components));
                d[0] = 0u;
                d[1] = (uint8_t)((components[1] * 255u + 32767u) / 65535u);
                d[2] = (uint8_t)((components[0] * 255u + 32767u) / 65535u);
                d[3] = 255u;
            } else if (sourceIsR16Unorm) {
                uint16_t component = 0u;
                memcpy(&component, srcRow + x * sizeof(component),
                       sizeof(component));
                d[0] = 0u;
                d[1] = 0u;
                d[2] = (uint8_t)((component * 255u + 32767u) / 65535u);
                d[3] = 255u;
            } else if (sourceIsRGBA16Snorm) {
                int16_t components[4] = {0, 0, 0, 0};
                memcpy(components, srcRow + x * sizeof(components),
                       sizeof(components));
                d[0] = mglRenderFloatToUnorm8(
                    mglRenderSnorm16ToFloat(components[2]));
                d[1] = mglRenderFloatToUnorm8(
                    mglRenderSnorm16ToFloat(components[1]));
                d[2] = mglRenderFloatToUnorm8(
                    mglRenderSnorm16ToFloat(components[0]));
                d[3] = mglRenderFloatToUnorm8(
                    mglRenderSnorm16ToFloat(components[3]));
            } else if (sourceIsRG16Snorm) {
                int16_t components[2] = {0, 0};
                memcpy(components, srcRow + x * sizeof(components),
                       sizeof(components));
                d[0] = 0u;
                d[1] = mglRenderFloatToUnorm8(
                    mglRenderSnorm16ToFloat(components[1]));
                d[2] = mglRenderFloatToUnorm8(
                    mglRenderSnorm16ToFloat(components[0]));
                d[3] = 255u;
            } else if (sourceIsR16Snorm) {
                int16_t component = 0;
                memcpy(&component, srcRow + x * sizeof(component),
                       sizeof(component));
                d[0] = 0u;
                d[1] = 0u;
                d[2] = mglRenderFloatToUnorm8(
                    mglRenderSnorm16ToFloat(component));
                d[3] = 255u;
            } else if (sourceIsBGR10A2) {
                uint32_t packed = 0u;
                memcpy(&packed, srcRow + x * sizeof(packed), sizeof(packed));
                d[0] = (uint8_t)(((packed & 1023u) * 255u) / 1023u);
                d[1] = (uint8_t)((((packed >> 10u) & 1023u) * 255u) / 1023u);
                d[2] = (uint8_t)((((packed >> 20u) & 1023u) * 255u) / 1023u);
                d[3] = (uint8_t)((((packed >> 30u) & 3u) * 255u) / 3u);
            } else if (sourceIsRGB10A2) {
                /* MTLPixelFormatRGB10A2Unorm: R[0:9], G[10:19], B[20:29],
                 * A[30:31] (LSB-first).  BGRA8: d[0]=B, d[1]=G, d[2]=R,
                 * d[3]=A. */
                uint32_t packed = 0u;
                memcpy(&packed, srcRow + x * sizeof(packed), sizeof(packed));
                d[0] = (uint8_t)((((packed >> 20u) & 1023u) * 255u) / 1023u);
                d[1] = (uint8_t)((((packed >> 10u) & 1023u) * 255u) / 1023u);
                d[2] = (uint8_t)(((packed & 1023u) * 255u) / 1023u);
                d[3] = (uint8_t)((((packed >> 30u) & 3u) * 255u) / 3u);
            } else if (sourceIsR8) {
                d[0] = 0u;
                d[1] = 0u;
                d[2] = srcRow[x];
                d[3] = 255u;
            } else if (sourceIsRG8) {
                const uint8_t* s = srcRow + x * 2u;
                d[0] = 0u;
                d[1] = s[1];
                d[2] = s[0];
                d[3] = 255u;
            } else if (sourceIsBGR5A1) {
                /* MTLPixelFormatBGR5A1Unorm: B[0:4], G[5:9], R[10:14], A[15].
                 * Output BGRA8: d[0]=B, d[1]=G, d[2]=R, d[3]=A. */
                uint16_t packed = 0u;
                memcpy(&packed, srcRow + x * sizeof(packed), sizeof(packed));
                d[0] = (uint8_t)(((packed & 31u) * 255u) / 31u);
                d[1] = (uint8_t)((((packed >> 5u) & 31u) * 255u) / 31u);
                d[2] = (uint8_t)((((packed >> 10u) & 31u) * 255u) / 31u);
                d[3] = ((packed >> 15u) & 1u) ? 255u : 0u;
            } else if (sourceIsABGR4) {
                /* MTLPixelFormatABGR4Unorm: A[0:3], B[4:7], G[8:11], R[12:15].
                 * Output BGRA8: d[0]=B, d[1]=G, d[2]=R, d[3]=A. */
                uint16_t packed = 0u;
                memcpy(&packed, srcRow + x * sizeof(packed), sizeof(packed));
                d[0] = (uint8_t)((((packed >> 4u) & 15u) * 255u) / 15u);
                d[1] = (uint8_t)((((packed >> 8u) & 15u) * 255u) / 15u);
                d[2] = (uint8_t)((((packed >> 12u) & 15u) * 255u) / 15u);
                d[3] = (uint8_t)(((packed & 15u) * 255u) / 15u);
            } else if (sourceIsR8Snorm || sourceIsR8Sint) {
                int8_t s = (int8_t)srcRow[x];
                d[0] = 0u;
                d[1] = 0u;
                d[2] = mglRenderFloatToUnorm8(mglRenderSnorm8ToFloat(s));
                d[3] = 255u;
            } else if (sourceIsRG8Snorm || sourceIsRG8Sint) {
                const int8_t* s = reinterpret_cast<const int8_t*>(
                    srcRow + x * 2u);
                d[0] = 0u;
                d[1] = mglRenderFloatToUnorm8(
                    mglRenderSnorm8ToFloat(s[1]));
                d[2] = mglRenderFloatToUnorm8(
                    mglRenderSnorm8ToFloat(s[0]));
                d[3] = 255u;
            } else if (sourceIsRGBA8Snorm || sourceIsRGBA8Sint) {
                const int8_t* s = reinterpret_cast<const int8_t*>(
                    srcRow + x * 4u);
                d[0] = mglRenderFloatToUnorm8(
                    mglRenderSnorm8ToFloat(s[2]));
                d[1] = mglRenderFloatToUnorm8(
                    mglRenderSnorm8ToFloat(s[1]));
                d[2] = mglRenderFloatToUnorm8(
                    mglRenderSnorm8ToFloat(s[0]));
                d[3] = mglRenderFloatToUnorm8(
                    mglRenderSnorm8ToFloat(s[3]));
            } else if (sourceIsR8Uint) {
                d[0] = 0u;
                d[1] = 0u;
                d[2] = srcRow[x];
                d[3] = 255u;
            } else if (sourceIsRG8Uint) {
                const uint8_t* s = srcRow + x * 2u;
                d[0] = 0u;
                d[1] = s[1];
                d[2] = s[0];
                d[3] = 255u;
            } else if (sourceIsRGBA8Uint) {
                const uint8_t* s = srcRow + x * 4u;
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = s[3];
            } else if (sourceIsRGB9E5) {
                /* MTLPixelFormatRGB9E5Float: 4 bytes/pixel, shared exponent.
                 * Unpack to float R,G,B then convert to BGRA8 UNORM. */
                uint32_t packed = 0u;
                memcpy(&packed, srcRow + x * 4u, sizeof(packed));
                uint32_t exp = (packed >> 27u) & 31u;
                uint32_t mant_r = packed & 511u;
                uint32_t mant_g = (packed >> 9u) & 511u;
                uint32_t mant_b = (packed >> 18u) & 511u;
                float scale = ldexpf(1.0f, (int)exp - 24);
                float rf = (float)mant_r * scale;
                float gf = (float)mant_g * scale;
                float bf = (float)mant_b * scale;
                d[0] = mglRenderFloatToUnorm8(bf);
                d[1] = mglRenderFloatToUnorm8(gf);
                d[2] = mglRenderFloatToUnorm8(rf);
                d[3] = 255u;
            } else {
                const uint8_t* s = srcRow + (x * 4u);
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = s[3];
            }
        }
    }
}

extern "C"
int mglRenderTextureInternalFormatNeedsRGBA8Expansion(
    uint32_t internal_format, uint32_t pixel_format) {
    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    const bool is_rgba8_variant =
        (pf == MTL::PixelFormatRGBA8Unorm ||
         pf == MTL::PixelFormatRGBA8Unorm_sRGB ||
         pf == MTL::PixelFormatRGBA8Snorm ||
         pf == MTL::PixelFormatRGBA8Sint ||
         pf == MTL::PixelFormatRGBA8Uint);
    if (!is_rgba8_variant) {
        return 0;
    }
    return mglInternalFormatNeedsRGBA8Expansion(internal_format) ? 1 : 0;
}

extern "C"
int mglRenderTextureNeedsChannelExpansion(uint32_t internal_format,
                                             uint32_t pixel_format) {
    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    const bool is_rgba16_variant =
        (pf == MTL::PixelFormatRGBA16Unorm ||
         pf == MTL::PixelFormatRGBA16Snorm ||
         pf == MTL::PixelFormatRGBA16Float ||
         pf == MTL::PixelFormatRGBA16Sint ||
         pf == MTL::PixelFormatRGBA16Uint);
    const bool is_rgba32_variant =
        (pf == MTL::PixelFormatRGBA32Float ||
         pf == MTL::PixelFormatRGBA32Sint ||
         pf == MTL::PixelFormatRGBA32Uint);
    if (!is_rgba16_variant && !is_rgba32_variant) {
        return 0;
    }
    return mglInternalFormatNeedsWideChannelExpansion(internal_format) ? 1 : 0;
}

int mglRenderTextureBufferNeedsDirty(int is_tbo, int has_buf, uint32_t buf_dirty) {
    return is_tbo && has_buf && buf_dirty != 0u ? 1 : 0;
}

int mglRenderExpectedTypeIsTextureBuffer(uint32_t expected_type) {
    return expected_type == MGLTextureTypeTextureBuffer ? 1 : 0;
}

uint32_t mglRenderFallbackSampledTextureType(uint32_t expected_type) {
    return expected_type ? expected_type : MGLTextureType2D;
}

uint32_t mglRenderFallbackSampledPixelFormat(uint32_t data_kind) {
    switch (data_kind) {
    case 3u: /* MGLTextureDataKindUint */
        return 73u; /* MGLPixelFormatRGBA8Uint */
    case 2u: /* MGLTextureDataKindSint */
        return 74u; /* MGLPixelFormatRGBA8Sint */
    case 4u: /* MGLTextureDataKindDepth */
        return 252u; /* MGLPixelFormatDepth32Float */
    default:
        return 70u; /* MGLPixelFormatRGBA8Unorm */
    }
}





int mglRenderImageUnitSliceNeedsFlush(int has_tex, int has_view, int layered,
                                      uint32_t target, uint32_t access) {
    return has_tex && has_view && !layered &&
                   mglRenderTextureTargetIs3D(target) &&
                   !mglRenderImageAccessIsReadOnly(access)
               ? 1
               : 0;
}

uint32_t mglRenderMetalPixelFormatBytesPerPixel(uint32_t pixel_format) {
    /* Linear bytes per pixel for the uncompressed Metal formats.
     *
     * 0 means "this format has no per-pixel row stride": block-compressed
     * formats are sized in blocks, and an unrecognised value has no defensible
     * answer.  Callers must treat 0 as "cannot be used as a stride" and skip
     * the work.  The previous `default: return 4u` claimed 4 bytes/pixel for
     * Depth32Float_Stencil8 (really 8) and for every compressed format, which
     * made the initial-contents fill compute a row stride that is wrong for
     * the first and invalid for the second. */
    switch (pixel_format) {
    /* 1 byte per pixel: 8 bit single channel, and stencil-only. */
    case 1u:   /* MGLPixelFormatA8Unorm */
    case 10u:  /* MGLPixelFormatR8Unorm */
    case 11u:  /* MGLPixelFormatR8Unorm_sRGB */
    case 12u:  /* MGLPixelFormatR8Snorm */
    case 13u:  /* MGLPixelFormatR8Uint */
    case 14u:  /* MGLPixelFormatR8Sint */
    case 253u: /* MGLPixelFormatStencil8 */
        return 1u;
    /* 2 bytes per pixel. */
    case 20u:  /* MGLPixelFormatR16Unorm */
    case 22u:  /* MGLPixelFormatR16Snorm */
    case 23u:  /* MGLPixelFormatR16Uint */
    case 24u:  /* MGLPixelFormatR16Sint */
    case 25u:  /* MGLPixelFormatR16Float */
    case 30u:  /* MGLPixelFormatRG8Unorm */
    case 31u:  /* MGLPixelFormatRG8Unorm_sRGB */
    case 32u:  /* MGLPixelFormatRG8Snorm */
    case 33u:  /* MGLPixelFormatRG8Uint */
    case 34u:  /* MGLPixelFormatRG8Sint */
    case 40u:  /* MGLPixelFormatB5G6R5Unorm */
    case 41u:  /* MGLPixelFormatA1BGR5Unorm */
    case 42u:  /* MGLPixelFormatABGR4Unorm */
    case 43u:  /* MGLPixelFormatBGR5A1Unorm */
    case 250u: /* MGLPixelFormatDepth16Unorm */
        return 2u;
    /* 4 bytes per pixel. */
    case 53u:  /* MGLPixelFormatR32Uint */
    case 54u:  /* MGLPixelFormatR32Sint */
    case 55u:  /* MGLPixelFormatR32Float */
    case 60u:  /* MGLPixelFormatRG16Unorm */
    case 62u:  /* MGLPixelFormatRG16Snorm */
    case 63u:  /* MGLPixelFormatRG16Uint */
    case 64u:  /* MGLPixelFormatRG16Sint */
    case 65u:  /* MGLPixelFormatRG16Float */
    case 70u:  /* MGLPixelFormatRGBA8Unorm */
    case 71u:  /* MGLPixelFormatRGBA8Unorm_sRGB */
    case 72u:  /* MGLPixelFormatRGBA8Snorm */
    case 73u:  /* MGLPixelFormatRGBA8Uint */
    case 74u:  /* MGLPixelFormatRGBA8Sint */
    case 80u:  /* MGLPixelFormatBGRA8Unorm */
    case 81u:  /* MGLPixelFormatBGRA8Unorm_sRGB */
    case 90u:  /* MGLPixelFormatRGB10A2Unorm */
    case 91u:  /* MGLPixelFormatRGB10A2Uint */
    case 92u:  /* MGLPixelFormatRG11B10Float */
    case 93u:  /* MGLPixelFormatRGB9E5Float */
    case 94u:  /* MGLPixelFormatBGR10A2Unorm */
    case 252u: /* MGLPixelFormatDepth32Float */
    case 255u: /* MGLPixelFormatDepth24Unorm_Stencil8 */
    case 261u: /* MGLPixelFormatX32_Stencil8 */
    case 262u: /* MGLPixelFormatX24_Stencil8 */
    case 552u: /* MGLPixelFormatBGRA10_XR */
    case 553u: /* MGLPixelFormatBGRA10_XR_sRGB */
    case 554u: /* MGLPixelFormatBGR10_XR */
    case 555u: /* MGLPixelFormatBGR10_XR_sRGB */
        return 4u;
    /* 8 bytes per pixel. */
    case 103u: /* MGLPixelFormatRG32Uint */
    case 104u: /* MGLPixelFormatRG32Sint */
    case 105u: /* MGLPixelFormatRG32Float */
    case 110u: /* MGLPixelFormatRGBA16Unorm */
    case 112u: /* MGLPixelFormatRGBA16Snorm */
    case 113u: /* MGLPixelFormatRGBA16Uint */
    case 114u: /* MGLPixelFormatRGBA16Sint */
    case 115u: /* MGLPixelFormatRGBA16Float */
    case 260u: /* MGLPixelFormatDepth32Float_Stencil8: 4 depth + 4 stencil */
        return 8u;
    /* 16 bytes per pixel. */
    case 123u: /* MGLPixelFormatRGBA32Uint */
    case 124u: /* MGLPixelFormatRGBA32Sint */
    case 125u: /* MGLPixelFormatRGBA32Float */
        return 16u;
    /* 4:2:2 subsampled video: two pixels per 32 bits, so 2 bytes each. */
    case 240u: /* MGLPixelFormatGBGR422 */
    case 241u: /* MGLPixelFormatBGRG422 */
        return 2u;
    default:
        /* MGLPixelFormatInvalid, and every block-compressed format (BC1-7,
         * RGTC, BPTC, PVRTC, EAC, ETC2, ASTC) whose storage is a block, not a
         * pixel.  No guess: the caller must not use this as a row stride. */
        return 0u;
    }
}

uint32_t mglRenderMetalPixelFormatValueClass(uint32_t pixel_format) {
    switch (pixel_format) {
    case 14u:  /* MGLPixelFormatR8Sint */
    case 24u:  /* MGLPixelFormatR16Sint */
    case 34u:  /* MGLPixelFormatRG8Sint */
    case 54u:  /* MGLPixelFormatR32Sint */
    case 64u:  /* MGLPixelFormatRG16Sint */
    case 74u:  /* MGLPixelFormatRGBA8Sint */
    case 104u: /* MGLPixelFormatRG32Sint */
    case 114u: /* MGLPixelFormatRGBA16Sint */
    case 124u: /* MGLPixelFormatRGBA32Sint */
        return 1u; /* int */
    case 13u:  /* MGLPixelFormatR8Uint */
    case 23u:  /* MGLPixelFormatR16Uint */
    case 33u:  /* MGLPixelFormatRG8Uint */
    case 53u:  /* MGLPixelFormatR32Uint */
    case 63u:  /* MGLPixelFormatRG16Uint */
    case 73u:  /* MGLPixelFormatRGBA8Uint */
    case 91u:  /* MGLPixelFormatRGB10A2Uint */
    case 103u: /* MGLPixelFormatRG32Uint */
    case 113u: /* MGLPixelFormatRGBA16Uint */
    case 123u: /* MGLPixelFormatRGBA32Uint */
        return 2u; /* uint */
    default:
        return 0u; /* float */
    }
}

int mglRenderPixelFormatIsDepthOrStencil(uint32_t pixel_format) {
    switch (pixel_format) {
    case 250u: /* Depth16Unorm */
    case 252u: /* Depth32Float */
    case 253u: /* Stencil8 */
    case 255u: /* Depth24Unorm_Stencil8 */
    case 260u: /* Depth32Float_Stencil8 */
    case 261u: /* X32_Stencil8 */
    case 262u: /* X24_Stencil8 */
        return 1;
    default:
        return 0;
    }
}

int mglRenderPixelFormatIsUnorm8Color(uint32_t pixel_format) {
    return mglRenderReadbackPixelFormatIsRGBA8(pixel_format) ||
           mglRenderReadbackPixelFormatIsBGRA8(pixel_format);
}

int mglRenderTextureTargetIsLayeredUpload(uint32_t target) {
    return mglRenderAttachmentUsesArrayLayer(target) ||
                   mglRenderTextureTargetIsCubeMap(target) ||
                   mglRenderTextureTargetIs3D(target)
               ? 1
               : 0;
}

extern "C"
int mglRenderReadTextureRegionClip(
    int64_t region_x, int64_t region_y,
    int64_t region_w, int64_t region_h,
    int64_t level_width, int64_t level_h,
    MGLRenderReadTextureRegionClip* out) {
    if (!out) return -1;
    const int64_t max_x = region_x + region_w;
    const int64_t max_y = region_y + region_h;
    const int64_t min_x = region_x > 0 ? region_x : 0;
    const int64_t min_y = region_y > 0 ? region_y : 0;
    const int64_t clip_x = max_x < level_width ? max_x : level_width;
    const int64_t clip_y = max_y < level_h ? max_y : level_h;
    const int64_t copy_w = clip_x - min_x;
    const int64_t copy_h = clip_y - min_y;
    out->copy_w = copy_w;
    out->copy_h = copy_h;
    out->dst_x = min_x - region_x;
    out->dst_y = min_y - region_y;
    out->metal_src_x = min_x;
    out->metal_src_y = level_h - clip_y;
    out->empty = (copy_w <= 0 || copy_h <= 0) ? 1 : 0;
    return 0;
}

extern "C"
uint64_t mglRenderMetalTextureLevelDimension(uint64_t base, uint64_t level) {
    const uint64_t one = 1u;
    uint64_t value = base > one ? base : one;
    while (level-- > 0u && value > one) {
        value >>= 1u;
    }
    return value > one ? value : one;
}


int mglRenderCreateDefaultSampler(void** sampler_out) {
    if (sampler_out) *sampler_out = nullptr;
    if (!sampler_out) return -1;
    MTL::SamplerDescriptor* descriptor = MTL::SamplerDescriptor::alloc()->init();
    if (!descriptor) return -1;
    int result = mglRenderCreateSampler(descriptor, sampler_out);
    descriptor->release();
    return result;
}

int mglRenderCreateFilterSampler(uint32_t nearest, void** sampler_out) {
    if (sampler_out) *sampler_out = nullptr;
    if (!sampler_out) return -1;
    MTL::SamplerDescriptor* descriptor = MTL::SamplerDescriptor::alloc()->init();
    if (!descriptor) return -1;
    const MTL::SamplerMinMagFilter filter =
        nearest ? MTL::SamplerMinMagFilterNearest
                : MTL::SamplerMinMagFilterLinear;
    descriptor->setMinFilter(filter);
    descriptor->setMagFilter(filter);
    descriptor->setMipFilter(MTL::SamplerMipFilterNotMipmapped);
    descriptor->setSAddressMode(MTL::SamplerAddressModeClampToEdge);
    descriptor->setTAddressMode(MTL::SamplerAddressModeClampToEdge);
    descriptor->setRAddressMode(MTL::SamplerAddressModeClampToEdge);
    int result = mglRenderCreateSampler(descriptor, sampler_out);
    descriptor->release();
    return result;
}

int mglRenderSetComputeTexture(void* compute_encoder,
                                  void* texture,
                                  uint32_t index) {
    MTL::ComputeCommandEncoder* encoder =
        static_cast<MTL::ComputeCommandEncoder*>(compute_encoder);
    if (!encoder) return -1;
    encoder->setTexture(static_cast<MTL::Texture*>(texture), index);
    return 0;
}

int mglRenderSetComputeSampler(void* compute_encoder,
                                  void* sampler,
                                  uint32_t index) {
    MTL::ComputeCommandEncoder* encoder =
        static_cast<MTL::ComputeCommandEncoder*>(compute_encoder);
    if (!encoder) return -1;
    encoder->setSamplerState(static_cast<MTL::SamplerState*>(sampler), index);
    return 0;
}

int mglRenderSetRenderTexture(void* render_encoder,
                                 void* texture,
                                 uint32_t stage,
                                 uint32_t index) {
    MTL::RenderCommandEncoder* encoder =
        static_cast<MTL::RenderCommandEncoder*>(render_encoder);
    if (!encoder || stage > MGL_RENDER_BINDING_STAGE_FRAGMENT) return -1;
    MTL::Texture* resource = static_cast<MTL::Texture*>(texture);
    if (stage == MGL_RENDER_BINDING_STAGE_VERTEX) {
        encoder->setVertexTexture(resource, index);
    } else {
        encoder->setFragmentTexture(resource, index);
    }
    return 0;
}

int mglRenderSetRenderSampler(void* render_encoder,
                                 void* sampler,
                                 uint32_t stage,
                                 uint32_t index) {
    MTL::RenderCommandEncoder* encoder =
        static_cast<MTL::RenderCommandEncoder*>(render_encoder);
    if (!encoder || stage > MGL_RENDER_BINDING_STAGE_FRAGMENT) return -1;
    MTL::SamplerState* resource = static_cast<MTL::SamplerState*>(sampler);
    if (stage == MGL_RENDER_BINDING_STAGE_VERTEX) {
        encoder->setVertexSamplerState(resource, index);
    } else {
        encoder->setFragmentSamplerState(resource, index);
    }
    return 0;
}

/* === texture staging pool ==============================================
 * Upload staging MTLBuffers are recycled across uploads once the command
 * buffer that last read them completed.  Destroy tags a returned slot with
 * the currently-accumulating generation, which is always >= the generation
 * of the command buffer the upload was encoded into (a dedicated upload
 * buffer commits and mints the next generation before Destroy runs), so a
 * slot is conservatively held until that generation completes. */
namespace {
constexpr size_t kTextureStagingPoolMaxSlots = 16;
constexpr uint64_t kTextureStagingPoolMaxBytes = 64ull << 20;
/* PERF-034 accepted: pool mutex may nest with renderer.mutex; lock order is
 * always gTextureStagingPoolMutex alone here — never held while taking
 * renderer.mutex (create/destroy staging below take only the pool lock). */
/* The lock intentionally outlives static destruction: context auto-cleanup may
 * call the pool shutdown from process finalization. */
std::mutex& textureStagingPoolMutex() {
    static std::mutex* mutex = new std::mutex();
    return *mutex;
}
MTL::Buffer* gTextureStagingPoolBuffers[kTextureStagingPoolMaxSlots] = {};
uint64_t gTextureStagingPoolGenerations[kTextureStagingPoolMaxSlots] = {};
uint64_t gTextureStagingPoolOptions[kTextureStagingPoolMaxSlots] = {};
uint64_t gTextureStagingPoolBytes = 0;
MTL::Device* gTextureStagingPoolDevice = nullptr;

void mglTextureStagingPoolReleaseLocked(size_t index) {
    MTL::Buffer* buffer = gTextureStagingPoolBuffers[index];
    if (!buffer) return;
    gTextureStagingPoolBytes -= static_cast<uint64_t>(buffer->length());
    gTextureStagingPoolBuffers[index] = nullptr;
    gTextureStagingPoolGenerations[index] = 0;
    gTextureStagingPoolOptions[index] = 0;
    buffer->release();
}
}  // namespace

void mglRenderTextureStagingPoolShutdown() {
    std::lock_guard<std::mutex> lock(textureStagingPoolMutex());
    for (size_t i = 0; i < kTextureStagingPoolMaxSlots; ++i) {
        mglTextureStagingPoolReleaseLocked(i);
    }
    gTextureStagingPoolDevice = nullptr;
}

int mglRenderCreateTextureStagingOwner(const void* bytes, uint64_t length, uint64_t resource_options, MGLTextureStagingOwner ** owner_out, void** buffer_out) {
    if (owner_out) *owner_out = nullptr;
    if (buffer_out) *buffer_out = nullptr;
    if (!owner_out || !buffer_out || !bytes || length == 0) return -1;
    MTL::Device* device = nullptr;
    {
        mgl::Renderer& renderer = mgl::renderer();
        std::lock_guard<std::mutex> lock(renderer.mutex);
        device = renderer.device;
    }
    if (!device) return -1;
    MTL::Buffer* pooled = nullptr;
    {
        std::lock_guard<std::mutex> lock(textureStagingPoolMutex());
        if (gTextureStagingPoolDevice != device) {
            for (size_t i = 0; i < kTextureStagingPoolMaxSlots; ++i) {
                mglTextureStagingPoolReleaseLocked(i);
            }
            gTextureStagingPoolDevice = device;
        }
        const uint64_t completed = mglRenderCompletedBufferGeneration();
        size_t best = SIZE_MAX;
        NS::UInteger bestLength = 0;
        for (size_t i = 0; i < kTextureStagingPoolMaxSlots; ++i) {
            MTL::Buffer* candidate = gTextureStagingPoolBuffers[i];
            if (!candidate) continue;
            if (completed < gTextureStagingPoolGenerations[i]) continue;
            if (gTextureStagingPoolOptions[i] != resource_options) continue;
            const NS::UInteger candidateLength = candidate->length();
            if (static_cast<NS::UInteger>(length) > candidateLength) continue;
            if (best == SIZE_MAX || candidateLength < bestLength) {
                best = i;
                bestLength = candidateLength;
            }
        }
        if (best != SIZE_MAX &&
            !mglEnvFlagIsEnabled(MGL_ENV_NO_STAGING_POOL)) {
            pooled = gTextureStagingPoolBuffers[best];
            gTextureStagingPoolBytes -= static_cast<uint64_t>(pooled->length());
            gTextureStagingPoolBuffers[best] = nullptr;
        }
    }
    MTL::Buffer* buffer = pooled;
    if (buffer) {
        std::memcpy(buffer->contents(), bytes, static_cast<size_t>(length));
    } else {
        void* rawBuffer = nullptr;
        if (mglRenderCreateBufferWithBytes(
                bytes, length, resource_options, "MGL.texture_staging",
                &rawBuffer) != 0 || !rawBuffer) {
            return -1;
        }
        buffer = static_cast<MTL::Buffer*>(rawBuffer);
    }
    mgl::TextureStagingOwner* owner =
        new (std::nothrow) mgl::TextureStagingOwner();
    if (!owner) {
        buffer->release();
        return -1;
    }
    owner->device = device;
    owner->buffer = buffer;
    owner->options = resource_options;
    *owner_out = reinterpret_cast<decltype(*owner_out)>(owner);
    *buffer_out = owner->buffer;
    return 0;
}

/* Return a staging buffer to the pool.  `generation` is the frame generation
 * that must have completed before the bytes may be handed out again; the pool
 * refuses a slot until mglRenderCompletedBufferGeneration() reaches it. */
static void mglTextureStagingOwnerReturn(mgl::TextureStagingOwner* owner,
                                         uint64_t generation) {
    if (!owner) return;
    MTL::Buffer* buffer = owner->buffer;
    MTL::Device* device = owner->device;
    const uint64_t options = owner->options;
    owner->buffer = nullptr;
    delete owner;
    if (!buffer) return;
    std::lock_guard<std::mutex> lock(textureStagingPoolMutex());
    if (gTextureStagingPoolDevice != device) {
        buffer->release();
        return;
    }
    const uint64_t length = static_cast<uint64_t>(buffer->length());
    if (length > kTextureStagingPoolMaxBytes) {
        buffer->release();
        return;
    }
    /* Make room: free slots first, then evict completed slots, then the
     * oldest, while the byte budget would overflow. */
    while (gTextureStagingPoolBytes + length > kTextureStagingPoolMaxBytes) {
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < kTextureStagingPoolMaxSlots; ++i) {
            if (gTextureStagingPoolBuffers[i] &&
                (victim == SIZE_MAX)) {
                victim = i;
                break;
            }
        }
        if (victim == SIZE_MAX) break;
        mglTextureStagingPoolReleaseLocked(victim);
    }
    size_t slot = SIZE_MAX;
    for (size_t i = 0; i < kTextureStagingPoolMaxSlots; ++i) {
        if (!gTextureStagingPoolBuffers[i]) {
            slot = i;
            break;
        }
    }
    if (slot == SIZE_MAX) {
        /* All slots live: evict a completed one (or the oldest) for this
         * buffer; if nothing is evictable, drop the incoming buffer. */
        const uint64_t completed = mglRenderCompletedBufferGeneration();
        for (size_t i = 0; i < kTextureStagingPoolMaxSlots && slot == SIZE_MAX; ++i) {
            if (completed >= gTextureStagingPoolGenerations[i]) {
                mglTextureStagingPoolReleaseLocked(i);
                slot = i;
            }
        }
        if (slot == SIZE_MAX) {
            buffer->release();
            return;
        }
    }
    gTextureStagingPoolBuffers[slot] = buffer;
    gTextureStagingPoolGenerations[slot] = generation;
    gTextureStagingPoolOptions[slot] = options;
    gTextureStagingPoolBytes += length;
}

void mglRenderDestroyTextureStagingOwner(MGLTextureStagingOwner ** owner_handle) {
    if (!owner_handle || !*owner_handle) return;
    mgl::TextureStagingOwner* owner =
        reinterpret_cast<mgl::TextureStagingOwner*>(*owner_handle);
    *owner_handle = nullptr;
    /* The stamp names the accumulating command buffer; its completion (paired
     * in mglRegisterBufferGenerationCompletion) releases the slot only after the
     * blit that reads these bytes has finished. */
    mglTextureStagingOwnerReturn(owner, mglRenderCurrentBufferGeneration());
}

/* Deferred return: the upload that read these bytes rides in its own command
 * buffer, which is committed without waiting, so the pool must not hand the
 * buffer out again until that buffer completes.  At completion time the blit is
 * done, so the slot may be reused immediately — stamping it with the *completed*
 * generation says exactly that, instead of burning a whole frame (which is what
 * an unconditional "current + 1" would do). */
namespace {
struct MglStagingDeferredRelease {
    mgl::TextureStagingOwner* owner;
};
void mglStagingDeferredReleaseBody(void* ctx,
                                   const MGLRenderCommandBufferState* state) {
    (void)state;
    MglStagingDeferredRelease* release =
        static_cast<MglStagingDeferredRelease*>(ctx);
    if (!release) return;
    mgl::TextureStagingOwner* owner = release->owner;
    release->owner = nullptr;
    mglTextureStagingOwnerReturn(owner, mglRenderCompletedBufferGeneration());
}
void mglStagingDeferredReleaseDestroy(void* ctx) {
    delete static_cast<MglStagingDeferredRelease*>(ctx);
}
}  /* namespace */

extern "C" int mglRenderDestroyTextureStagingOwnerAfterCommandBuffer(
    MGLTextureStagingOwner ** owner_handle, void * command_buffer) {
    if (!owner_handle || !*owner_handle || !command_buffer) return -1;
    MglStagingDeferredRelease* release = new (std::nothrow) MglStagingDeferredRelease();
    if (!release) return -1;
    release->owner = reinterpret_cast<mgl::TextureStagingOwner*>(*owner_handle);
    *owner_handle = nullptr;
    if (mglRenderAddCommandBufferCompletion(
            command_buffer, mglStagingDeferredReleaseBody, release,
            mglStagingDeferredReleaseDestroy) != 0) {
        /* No completion slot: fall back to the conservative path (the pool's
         * generation guard keeps the bytes alive for the frame). */
        mglTextureStagingOwnerReturn(release->owner,
                                     mglRenderCurrentBufferGeneration());
        release->owner = nullptr;
        delete release;
        return -1;
    }
    return 0;
}

int mglRenderCreateTextureFromState(
    const MGLRenderTextureDescriptorState* texture_descriptor,
    const char* label,
    void** texture_out) {
    if (texture_out) *texture_out = nullptr;
    if (!texture_descriptor || !texture_out) return -1;
    MTL::TextureDescriptor* descriptor =
        mgl::newTextureDescriptor(texture_descriptor);
    if (!descriptor) return -1;
    /* Regular Private/Shared Metal textures default to GPU-optimized contents
     * (enabling Apple Silicon lossless framebuffer compression and optimal
     * tiled storage). MGLRenderTextureDescriptorState is zero-initialized by C
     * callers, so only linear buffer-backed textures keep this false. */
    descriptor->setAllowGPUOptimizedContents(true);
    mgl::Renderer& renderer = mgl::renderer();
    MTL::Device* device = nullptr;
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        if (!renderer.device) {
            descriptor->release();
            return -1;
        }
        device = renderer.device;
    }
    MTL::Texture* texture = device->newTexture(descriptor);
    descriptor->release();
    if (!texture) return -1;
    if (label && label[0]) {
        texture->setLabel(
            NS::String::string(label, NS::UTF8StringEncoding));
    }
    *texture_out = texture;
    return 0;
}

static constexpr uint64_t kMGLSparsePlacementTileBytes = 65536ull;

static inline bool mglDeviceSupportsPlacementSparse(MTL::Device* device) {
    return mgl::mglObjRespondsToSelector(device, "newMTL4CommandQueue");
}

/* Placement-sparse textures use MTL::SparsePageSize64 (64 KiB tiles) on
 * macOS 26+ (Metal 4).  On macOS 15 (Metal 3.2), fall back cleanly to the
 * 3-arg sparseTileSize() query without calling macOS 26 selectors. */
static MTL::Size mglSparseTileSize64(MTL::Device* device,
                                     MTL::TextureType type,
                                     MTL::PixelFormat pf,
                                     NS::UInteger sample_count) {
    if (!device) return MTL::Size::Make(64, 64, 1);
    MTL::Size sz = MTL::Size::Make(0, 0, 0);
    if (mgl::mglObjRespondsToSelector(
            device,
            "sparseTileSizeWithTextureType:pixelFormat:sampleCount:sparsePageSize:")) {
        sz = device->sparseTileSize(type, pf, sample_count,
                                    MTL::SparsePageSize64);
    }
    if (sz.width == 0 || sz.height == 0) {
        sz = device->sparseTileSize(type, pf, sample_count);
    }
    if (sz.width == 0) sz.width = 64;
    if (sz.height == 0) sz.height = 64;
    if (sz.depth == 0) sz.depth = 1;
    return sz;
}

/* Sparse textures: a placement heap plus a placement-sparse texture.
 * GL_VIRTUAL_PAGE_SIZE_* = 64 texels → MTLSparsePageSize64.  Each Map must
 * use a unique heap_offset (caller tracks sparse_heap_next_tile); reusing 0
 * aliases every mip onto the same physical tiles. */
extern "C" int mglRenderCreateSparseTextureFromState(
    const MGLRenderTextureDescriptorState* texture_descriptor,
    const char* label,
    void** heap_out,
    void** texture_out) {
    if (heap_out) *heap_out = nullptr;
    if (texture_out) *texture_out = nullptr;
    if (!texture_descriptor || !heap_out || !texture_out) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    MTL::Device* device = nullptr;
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        if (!renderer.device) return -1;
        device = renderer.device;
    }

    MTL::TextureDescriptor* descriptor =
        mgl::newTextureDescriptor(texture_descriptor);
    if (!descriptor) return -1;
    descriptor->setAllowGPUOptimizedContents(true);
    const bool use_placement_sparse =
        mglDeviceSupportsPlacementSparse(device) &&
        mgl::mglObjRespondsToSelector(descriptor, "setPlacementSparsePageSize:");
    if (use_placement_sparse) {
        /* Force the Metal enum; callers may pass the texel count (64) by mistake. */
        descriptor->setPlacementSparsePageSize(MTL::SparsePageSize64);
    }

    MTL::Size tileSz = mglSparseTileSize64(
        device, descriptor->textureType(), descriptor->pixelFormat(),
        descriptor->sampleCount());
    const uint64_t tile_x = static_cast<uint64_t>(tileSz.width);
    const uint64_t tile_y = static_cast<uint64_t>(tileSz.height);
    const uint64_t tile_z = static_cast<uint64_t>(tileSz.depth);
    const bool is_3d = descriptor->textureType() == MTL::TextureType3D;
    const uint64_t faces =
        (descriptor->textureType() == MTL::TextureTypeCube ||
         descriptor->textureType() == MTL::TextureTypeCubeArray)
            ? 6u
            : 1u;
    const uint64_t layers =
        descriptor->arrayLength()
            ? static_cast<uint64_t>(descriptor->arrayLength())
            : 1u;
    uint64_t mip_w = texture_descriptor->width ? texture_descriptor->width : 1u;
    uint64_t mip_h = texture_descriptor->height ? texture_descriptor->height : 1u;
    uint64_t mip_d = texture_descriptor->depth ? texture_descriptor->depth : 1u;
    const uint32_t mip_count = texture_descriptor->mipmap_level_count
                                   ? (uint32_t)texture_descriptor->mipmap_level_count
                                   : 1u;

    /* Count exact 64 KiB placement tiles across all mips/slices/faces.
     * Frontend commits deduplicate by Metal tile (level, slice, tx, ty, tz),
     * so live heap usage can never exceed metal_tiles. */
    uint64_t metal_tiles = 0u;
    for (uint32_t mip = 0; mip < mip_count; mip++) {
        const uint64_t tx = (mip_w + tile_x - 1u) / tile_x;
        const uint64_t ty = (mip_h + tile_y - 1u) / tile_y;
        const uint64_t tz =
            is_3d ? ((mip_d + tile_z - 1u) / tile_z) : (layers * faces);
        metal_tiles += tx * ty * tz;

        mip_w = mip_w > 1u ? mip_w / 2u : 1u;
        mip_h = mip_h > 1u ? mip_h / 2u : 1u;
        if (is_3d)
            mip_d = mip_d > 1u ? mip_d / 2u : 1u;
    }
    if (metal_tiles == 0u)
        metal_tiles = 1u;

    /* heapTextureSizeAndAlign is the placement size Metal accepts for this
     * descriptor.  A mip chain can need more bytes than the sum of 64 KiB
     * tiles (a 2-mip 2D array counted 80 tiles and was rejected until the
     * heap grew to the 86 tiles the query reports).  Mapping can also need
     * more tiles than that query, so keep the larger of the two. */
    MTL::SizeAndAlign placement = device->heapTextureSizeAndAlign(descriptor);
    uint64_t heap_bytes = metal_tiles * kMGLSparsePlacementTileBytes;
    if (placement.size > heap_bytes)
        heap_bytes = placement.size;
    NS::UInteger heap_align = placement.align ? (NS::UInteger)placement.align
                                              : (NS::UInteger)kMGLSparsePlacementTileBytes;
    NS::UInteger page256 = device->sparseTileSizeInBytes(MTL::SparsePageSize256);
    if (page256 > heap_align)
        heap_align = page256;
    heap_bytes = (heap_bytes + heap_align - 1u) / heap_align * heap_align;

    MTL::HeapDescriptor* heap_descriptor = MTL::HeapDescriptor::alloc()->init();
    if (use_placement_sparse &&
        mgl::mglObjRespondsToSelector(
            heap_descriptor, "setMaxCompatiblePlacementSparsePageSize:")) {
        heap_descriptor->setType(MTL::HeapTypePlacement);
        heap_descriptor->setMaxCompatiblePlacementSparsePageSize(
            MTL::SparsePageSize64);
    } else {
        heap_descriptor->setType(MTL::HeapTypeSparse);
        if (mgl::mglObjRespondsToSelector(heap_descriptor,
                                          "setSparsePageSize:")) {
            heap_descriptor->setSparsePageSize(MTL::SparsePageSize64);
        }
    }
    heap_descriptor->setSize(static_cast<NS::UInteger>(heap_bytes));
    heap_descriptor->setStorageMode(descriptor->storageMode());
    heap_descriptor->setCpuCacheMode(descriptor->cpuCacheMode());
    MTL::Heap* heap = device->newHeap(heap_descriptor);
    heap_descriptor->release();
    if (!heap) {
        descriptor->release();
        return -1;
    }

    MTL::Texture* texture =
        use_placement_sparse ? heap->newTexture(descriptor, 0)
                             : device->newTexture(descriptor);
    descriptor->release();
    if (!texture) {
        heap->release();
        return -1;
    }
    if (label && label[0]) {
        texture->setLabel(NS::String::string(label, NS::UTF8StringEncoding));
    }
    *heap_out = heap;
    *texture_out = texture;
    return 0;
}

static MTL::CommandQueue* mglSparseQueueLocked(mgl::Renderer& renderer) {
    if (!renderer.sparseQueue && renderer.device)
        renderer.sparseQueue = renderer.device->newCommandQueue();
    return renderer.sparseQueue;
}

static MTL4::CommandQueue* mglSparseMtl4QueueLocked(mgl::Renderer& renderer) {
    if (!renderer.sparseMtl4Queue && renderer.device &&
        mglDeviceSupportsPlacementSparse(renderer.device)) {
        renderer.sparseMtl4Queue = renderer.device->newMTL4CommandQueue();
    }
    return renderer.sparseMtl4Queue;
}

static int mglSparseWaitCommandBuffer(MTL::CommandBuffer* cb) {
    if (!cb) return -1;
    cb->commit();
    cb->waitUntilCompleted();
    const MTL::CommandBufferStatus st = cb->status();
    cb->release();
    if (st != MTL::CommandBufferStatusCompleted) {
        fprintf(stderr,
                "MGL WARNING: sparse command buffer status=%d (not Completed)\n",
                (int)st);
        return -1;
    }
    return 0;
}

extern "C" int mglRenderSparseTextureGetTileSize(void* texture,
                                                  uint32_t* width,
                                                  uint32_t* height,
                                                  uint32_t* depth) {
    MTL::Texture* target = static_cast<MTL::Texture*>(texture);
    if (!target || !width || !height) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) return -1;
    MTL::Size size = mglSparseTileSize64(
        renderer.device, target->textureType(), target->pixelFormat(),
        target->sampleCount());
    if (size.width == 0 || size.height == 0 ||
        size.width > UINT32_MAX || size.height > UINT32_MAX ||
        size.depth > UINT32_MAX) return -1;
    *width = static_cast<uint32_t>(size.width);
    *height = static_cast<uint32_t>(size.height);
    if (depth)
        *depth = size.depth > 0 ? static_cast<uint32_t>(size.depth) : 1u;
    return 0;
}

extern "C" uint64_t mglRenderSparseTextureGetHeapTileCapacity(void* heap) {
    MTL::Heap* source_heap = static_cast<MTL::Heap*>(heap);
    if (!source_heap) return 0u;
    return static_cast<uint64_t>(source_heap->size()) /
           kMGLSparsePlacementTileBytes;
}

/* Commit or decommit a texel-space region.  heap_offset is the starting
 * placement-heap tile index for Map (ignored on Unmap). */
extern "C" int mglRenderSparseTextureCommit(void* heap, void* texture,
                                            uint32_t x, uint32_t y, uint32_t z,
                                            uint32_t width, uint32_t height,
                                            uint32_t depth, uint32_t level,
                                            int commit, uint64_t heap_offset) {
    MTL::Heap* source_heap = static_cast<MTL::Heap*>(heap);
    MTL::Texture* target = static_cast<MTL::Texture*>(texture);
    if (!source_heap || !target || width == 0 || height == 0) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) return -1;

    /* Use the 64 KiB placement tile size for this texture type/format/sampleCount. */
    MTL::Size tileSz = mglSparseTileSize64(
        renderer.device, target->textureType(), target->pixelFormat(),
        target->sampleCount());
    const uint32_t tile_x = static_cast<uint32_t>(tileSz.width);
    const uint32_t tile_y = static_cast<uint32_t>(tileSz.height);
    const uint32_t tile_z = static_cast<uint32_t>(tileSz.depth);
    const bool is_3d = target->textureType() == MTL::TextureType3D;
    const uint32_t depth_ext = depth > 0u ? depth : 1u;
    const NS::UInteger tiles_x =
        static_cast<NS::UInteger>((width + tile_x - 1u) / tile_x);
    const NS::UInteger tiles_y =
        static_cast<NS::UInteger>((height + tile_y - 1u) / tile_y);
    const NS::UInteger tiles_z =
        is_3d ? static_cast<NS::UInteger>((depth_ext + tile_z - 1u) / tile_z)
              : static_cast<NS::UInteger>(1u);

    /* Prefer ResourceStateCommandEncoder on the shared sparse queue: MTL4
     * updateTextureMappings Unmap has been observed to leave prior
     * imageStore contents readable on AGX (MS / r11f UncommittedReads). */
    MTL::CommandQueue* queue = mglSparseQueueLocked(renderer);
    if (!queue) return -1;

    const MTL::SparseTextureMappingMode mode =
        commit ? MTL::SparseTextureMappingModeMap
               : MTL::SparseTextureMappingModeUnmap;

    if (commit) {
        MTL4::CommandQueue* q4 = mglSparseMtl4QueueLocked(renderer);
        if (q4) {
            const uint64_t tiles_per_slice =
                static_cast<uint64_t>(tiles_x) * static_cast<uint64_t>(tiles_y);
            const uint64_t depth_tiles =
                is_3d ? static_cast<uint64_t>(tiles_z)
                      : static_cast<uint64_t>(depth_ext);
            const uint64_t heap_tile_cap =
                static_cast<uint64_t>(source_heap->size()) /
                kMGLSparsePlacementTileBytes;
            if (tiles_per_slice == 0u || depth_tiles == 0u ||
                tiles_per_slice > UINT64_MAX / depth_tiles) {
                return -1;
            }
            const uint64_t total_tiles = tiles_per_slice * depth_tiles;
            if (heap_offset > heap_tile_cap ||
                total_tiles > heap_tile_cap - heap_offset) {
                fprintf(stderr,
                        "MGL ERROR: sparse texture heap tile overflow (offset=%llu need=%llu cap=%llu)\n",
                        (unsigned long long)heap_offset,
                        (unsigned long long)total_tiles,
                        (unsigned long long)heap_tile_cap);
                return -1;
            }
            /* Map needs the placement heap offset — MTL4 updateTextureMappings.
             * Emit deterministic 1x1x1 tile ops in (z/slice, ty, tx) order so
             * partial decommits can safely reclaim individual heap slots. */
            std::vector<MTL4::UpdateSparseTextureMappingOperation> ops;
            ops.reserve(static_cast<size_t>(total_tiles));
            uint64_t slot = heap_offset;
            const NS::UInteger base_tx = static_cast<NS::UInteger>(x / tile_x);
            const NS::UInteger base_ty = static_cast<NS::UInteger>(y / tile_y);
            if (is_3d) {
                const NS::UInteger base_tz = static_cast<NS::UInteger>(z / tile_z);
                for (NS::UInteger iz = 0; iz < tiles_z; iz++) {
                    for (NS::UInteger iy = 0; iy < tiles_y; iy++) {
                        for (NS::UInteger ix = 0; ix < tiles_x; ix++) {
                            MTL4::UpdateSparseTextureMappingOperation op = {};
                            op.mode = MTL::SparseTextureMappingModeMap;
                            op.textureRegion = MTL::Region::Make3D(
                                base_tx + ix, base_ty + iy, base_tz + iz, 1, 1, 1);
                            op.textureSlice = 0;
                            op.textureLevel = level;
                            op.heapOffset = static_cast<NS::UInteger>(slot++ * kMGLSparsePlacementTileBytes);
                            ops.push_back(op);
                        }
                    }
                }
            } else {
                for (uint32_t s = 0; s < depth_ext; s++) {
                    for (NS::UInteger iy = 0; iy < tiles_y; iy++) {
                        for (NS::UInteger ix = 0; ix < tiles_x; ix++) {
                            MTL4::UpdateSparseTextureMappingOperation op = {};
                            op.mode = MTL::SparseTextureMappingModeMap;
                            op.textureRegion = MTL::Region::Make3D(
                                base_tx + ix, base_ty + iy, 0, 1, 1, 1);
                            op.textureSlice = z + s;
                            op.textureLevel = level;
                            op.heapOffset = static_cast<NS::UInteger>(slot++ * kMGLSparsePlacementTileBytes);
                            ops.push_back(op);
                        }
                    }
                }
            }
            q4->updateTextureMappings(target, source_heap, ops.data(),
                                      static_cast<NS::UInteger>(ops.size()));
            MTL::SharedEvent* ev = renderer.device->newSharedEvent();
            if (!ev) return -1;
            q4->signalEvent(ev, 1);
            const bool signaled = ev->waitUntilSignaledValue(1, 5000ull);
            ev->release();
            return signaled ? 0 : -1;
        }
        /* macOS 15 (Metal 3.2) fallback: fall through to ResourceStateCommandEncoder. */
    }

    MTL::CommandBuffer* cb = queue->commandBuffer();
    if (!cb) return -1;
    /* commandBuffer() is +0 autoreleased; the release paths below (and
     * mglSparseWaitCommandBuffer) must balance an explicit retain. */
    cb->retain();
    MTL::ResourceStateCommandEncoder* enc = cb->resourceStateCommandEncoder();
    if (!enc) {
        cb->release();
        return -1;
    }
    if (is_3d) {
        enc->updateTextureMapping(
            target, mode,
            MTL::Region::Make3D(
                static_cast<NS::UInteger>(x / tile_x),
                static_cast<NS::UInteger>(y / tile_y),
                static_cast<NS::UInteger>(z / tile_z), tiles_x, tiles_y,
                tiles_z),
            level, 0);
    } else {
        for (uint32_t s = 0; s < depth_ext; s++) {
            enc->updateTextureMapping(
                target, mode,
                MTL::Region::Make3D(
                    static_cast<NS::UInteger>(x / tile_x),
                    static_cast<NS::UInteger>(y / tile_y),
                    static_cast<NS::UInteger>(0), tiles_x, tiles_y,
                    static_cast<NS::UInteger>(1)),
                level, z + s);
        }
    }
    enc->endEncoding();
    return mglSparseWaitCommandBuffer(cb);
}

extern "C" int mglRenderSparseTextureClearRegion(
    void* texture, uint32_t x, uint32_t y, uint32_t z, uint32_t width,
    uint32_t height, uint32_t depth, uint32_t level) {
    MTL::Texture* target = static_cast<MTL::Texture*>(texture);
    if (!target || width == 0 || height == 0)
        return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device)
        return -1;
    const uint32_t bpp = mglRenderMetalPixelFormatBytesPerPixel(
        static_cast<uint32_t>(target->pixelFormat()));
    if (bpp == 0)
        return -1;
    const bool is_3d = target->textureType() == MTL::TextureType3D;
    const uint32_t slices = is_3d ? 1u : (depth > 0u ? depth : 1u);
    const uint32_t depth_ext = is_3d ? (depth > 0u ? depth : 1u) : 1u;
    const NS::UInteger row_bytes =
        static_cast<NS::UInteger>(width) * bpp;
    const NS::UInteger img_bytes =
        row_bytes * height * (is_3d ? depth_ext : 1u);
    if (img_bytes == 0 || img_bytes > (32u * 1024u * 1024u))
        return -1;

    MTL::CommandQueue* queue = mglSparseQueueLocked(renderer);
    if (!queue)
        return -1;
    MTL::Buffer* zeros = renderer.device->newBuffer(
        img_bytes, MTL::ResourceStorageModeShared);
    if (!zeros)
        return -1;
    memset(zeros->contents(), 0, img_bytes);

    MTL::CommandBuffer* cb = queue->commandBuffer();
    /* commandBuffer() is +0 autoreleased; balance the release below. */
    if (cb)
        cb->retain();
    MTL::BlitCommandEncoder* blit =
        cb ? cb->blitCommandEncoder() : nullptr;
    if (!cb || !blit) {
        zeros->release();
        if (cb)
            cb->release();
        return -1;
    }
    if (is_3d) {
        blit->copyFromBuffer(
            zeros, 0, row_bytes, row_bytes * height,
            MTL::Size(width, height, depth_ext), target,
            0, level, MTL::Origin(x, y, z));
    } else {
        for (uint32_t s = 0; s < slices; s++) {
            blit->copyFromBuffer(
                zeros, 0, row_bytes, img_bytes,
                MTL::Size(width, height, 1), target,
                static_cast<NS::UInteger>(z + s), level,
                MTL::Origin(x, y, 0));
        }
    }
    blit->endEncoding();
    zeros->release();
    mglExecutorNoteExternalTextureWrite(target);
    return mglSparseWaitCommandBuffer(cb);
}

extern "C" int mglRenderSparseTextureMapTiles(
    void* heap, void* texture, const MGLSparseMapTileOp* ops, uint32_t count) {
    MTL::Heap* source_heap = static_cast<MTL::Heap*>(heap);
    MTL::Texture* target = static_cast<MTL::Texture*>(texture);
    if (!source_heap || !target || !ops || count == 0u)
        return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device)
        return -1;
    const uint64_t heap_tile_cap =
        static_cast<uint64_t>(source_heap->size()) /
        kMGLSparsePlacementTileBytes;
    MTL4::CommandQueue* q4 = mglSparseMtl4QueueLocked(renderer);
    if (!q4) {
        /* macOS 15 (Metal 3.2) fallback: map tiles via ResourceStateCommandEncoder. */
        MTL::CommandQueue* queue = mglSparseQueueLocked(renderer);
        if (!queue) return -1;
        MTL::CommandBuffer* cb = queue->commandBuffer();
        if (!cb) return -1;
        cb->retain();
        MTL::ResourceStateCommandEncoder* enc = cb->resourceStateCommandEncoder();
        if (!enc) {
            cb->release();
            return -1;
        }
        for (uint32_t i = 0; i < count; i++) {
            enc->updateTextureMapping(
                target, MTL::SparseTextureMappingModeMap,
                MTL::Region::Make3D(ops[i].tile_x, ops[i].tile_y, ops[i].tile_z,
                                    1, 1, 1),
                ops[i].level, ops[i].slice);
        }
        enc->endEncoding();
        return mglSparseWaitCommandBuffer(cb);
    }
    std::vector<MTL4::UpdateSparseTextureMappingOperation> mtl_ops;
    mtl_ops.reserve(count);
    for (uint32_t i = 0; i < count; i++) {
        if (ops[i].heap_offset >= heap_tile_cap) {
            fprintf(stderr,
                    "MGL ERROR: sparse tile map offset overflow (offset=%llu cap=%llu)\n",
                    (unsigned long long)ops[i].heap_offset,
                    (unsigned long long)heap_tile_cap);
            return -1;
        }
        MTL4::UpdateSparseTextureMappingOperation op = {};
        op.mode = MTL::SparseTextureMappingModeMap;
        op.textureRegion = MTL::Region::Make3D(
            ops[i].tile_x, ops[i].tile_y, ops[i].tile_z, 1, 1, 1);
        op.textureSlice = ops[i].slice;
        op.textureLevel = ops[i].level;
        /* heapOffset is bytes, and must be a multiple of the 64 KiB page. */
        op.heapOffset = static_cast<NS::UInteger>(ops[i].heap_offset) *
                        kMGLSparsePlacementTileBytes;
        mtl_ops.push_back(op);
    }
    q4->updateTextureMappings(target, source_heap, mtl_ops.data(),
                              static_cast<NS::UInteger>(mtl_ops.size()));
    MTL::SharedEvent* ev = renderer.device->newSharedEvent();
    if (!ev)
        return -1;
    q4->signalEvent(ev, 1);
    const bool signaled = ev->waitUntilSignaledValue(1, 5000ull);
    ev->release();
    return signaled ? 0 : -1;
}

extern "C" int mglRenderSparseTextureUnmapRegions(
    void* heap, void* texture, const MGLSparseUnmapRegion* regions,
    uint32_t count) {
    MTL::Heap* source_heap = static_cast<MTL::Heap*>(heap);
    MTL::Texture* target = static_cast<MTL::Texture*>(texture);
    (void)source_heap;
    if (!target || !regions || count == 0u)
        return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device)
        return -1;

    MTL::Size tileSz = mglSparseTileSize64(
        renderer.device, target->textureType(), target->pixelFormat(),
        target->sampleCount());
    const uint32_t tile_x = static_cast<uint32_t>(tileSz.width);
    const uint32_t tile_y = static_cast<uint32_t>(tileSz.height);
    const uint32_t tile_z = static_cast<uint32_t>(tileSz.depth);
    const bool is_3d = target->textureType() == MTL::TextureType3D;

    MTL::CommandQueue* queue = mglSparseQueueLocked(renderer);
    if (!queue)
        return -1;
    MTL::CommandBuffer* cb = queue->commandBuffer();
    if (!cb)
        return -1;
    /* commandBuffer() is +0 autoreleased; balance the release below. */
    cb->retain();
    MTL::ResourceStateCommandEncoder* enc = cb->resourceStateCommandEncoder();
    if (!enc) {
        cb->release();
        return -1;
    }

    for (uint32_t i = 0; i < count; i++) {
        const MGLSparseUnmapRegion* r = &regions[i];
        if (r->width == 0u || r->height == 0u)
            continue;
        const NS::UInteger tiles_x = static_cast<NS::UInteger>(
            (r->width + tile_x - 1u) / tile_x);
        const NS::UInteger tiles_y = static_cast<NS::UInteger>(
            (r->height + tile_y - 1u) / tile_y);
        if (is_3d) {
            const uint32_t depth_ext = r->depth > 0u ? r->depth : 1u;
            const NS::UInteger tiles_z = static_cast<NS::UInteger>(
                (depth_ext + tile_z - 1u) / tile_z);
            enc->updateTextureMapping(
                target, MTL::SparseTextureMappingModeUnmap,
                MTL::Region::Make3D(
                    static_cast<NS::UInteger>(r->x / tile_x),
                    static_cast<NS::UInteger>(r->y / tile_y),
                    static_cast<NS::UInteger>(r->z / tile_z), tiles_x, tiles_y,
                    tiles_z),
                r->level, 0);
        } else {
            const uint32_t slices = r->depth > 0u ? r->depth : 1u;
            for (uint32_t s = 0; s < slices; s++) {
                enc->updateTextureMapping(
                    target, MTL::SparseTextureMappingModeUnmap,
                    MTL::Region::Make3D(
                        static_cast<NS::UInteger>(r->x / tile_x),
                        static_cast<NS::UInteger>(r->y / tile_y),
                        static_cast<NS::UInteger>(0), tiles_x, tiles_y,
                        static_cast<NS::UInteger>(1)),
                    r->level, r->z + s);
            }
        }
    }
    enc->endEncoding();
    return mglSparseWaitCommandBuffer(cb);
}

int mglRenderCreateTextureBufferFormatView(
    void* base_texture,
    uint32_t pixel_format,
    void** view_out) {
    if (view_out) *view_out = nullptr;
    MTL::Texture* base = static_cast<MTL::Texture*>(base_texture);
    if (!base || !view_out || base->textureType() != MTL::TextureTypeTextureBuffer) {
        return -1;
    }
    MTL::Buffer* buffer = base->buffer();
    const NS::UInteger row_bytes = base->bufferBytesPerRow();
    if (!buffer || row_bytes == 0) {
        return -1;
    }
    MTL::TextureUsage usage =
        MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite;
    if (pixel_format == 53u /* R32Uint */ ||
        pixel_format == 54u /* R32Sint */) {
        usage |= MTL::TextureUsageShaderAtomic;
    }
    MTL::TextureDescriptor* descriptor = MTL::TextureDescriptor::alloc()->init();
    if (!descriptor) {
        return -1;
    }
    descriptor->setTextureType(MTL::TextureTypeTextureBuffer);
    descriptor->setPixelFormat(static_cast<MTL::PixelFormat>(pixel_format));
    descriptor->setWidth(base->width());
    descriptor->setHeight(1);
    descriptor->setDepth(1);
    descriptor->setMipmapLevelCount(1);
    descriptor->setSampleCount(1);
    descriptor->setArrayLength(1);
    descriptor->setUsage(usage);
    MTL::Texture* view = buffer->newTexture(
        descriptor, base->bufferOffset(), row_bytes);
    descriptor->release();
    if (!view) {
        return -1;
    }
    *view_out = view;
    return 0;
}

int mglRenderCreateBufferTextureFromState(
    void* buffer,
    const MGLRenderTextureDescriptorState* texture_descriptor,
    uint64_t offset,
    uint64_t bytes_per_row,
    void** texture_out) {
    if (texture_out) *texture_out = nullptr;
    MTL::Buffer* source = static_cast<MTL::Buffer*>(buffer);
    if (!source || !texture_descriptor || !texture_out ||
        bytes_per_row == 0) {
        return -1;
    }
    MTL::TextureDescriptor* descriptor =
        mgl::newTextureDescriptor(texture_descriptor);
    if (!descriptor) return -1;
    MTL::Texture* texture = source->newTexture(
        descriptor, static_cast<NS::UInteger>(offset),
        static_cast<NS::UInteger>(bytes_per_row));
    descriptor->release();
    if (!texture) return -1;
    *texture_out = texture;
    return 0;
}

int mglRenderCreateSampler(void* sampler_descriptor,
                              void** sampler_out) {
    if (sampler_out) *sampler_out = nullptr;
    MTL::SamplerDescriptor* descriptor =
        static_cast<MTL::SamplerDescriptor*>(sampler_descriptor);
    if (!descriptor || !sampler_out) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) return -1;
    descriptor->setSupportArgumentBuffers(true);
    MTL::SamplerState* sampler = renderer.device->newSamplerState(descriptor);
    if (!sampler) return -1;
    *sampler_out = sampler;
    return 0;
}

extern "C"
void mglRenderTextureDropBacking(Texture* texture) {
    if (!texture) {
        return;
    }
    struct MGLTextureBackend* backend = mglTextureBackendEnsure(texture);
    if (backend->resource_id != 0u) {
        mglRenderUnregisterResource(backend->resource_id);
        backend->resource_id = 0u;
    }
    if (backend->mtl_data) {
        mglSafeReleaseMetalObj(&backend->mtl_data);
    }
}

int mglRenderCreateSamplerForGL(const TextureParameter* params,
                                   uint32_t target,
                                   void** sampler_out,
                                   char* err,
                                   size_t errcap) {
    if (sampler_out) *sampler_out = nullptr;
    if (err && errcap) err[0] = '\0';
    mglMetalCountCreate(MGLMetalKindSampler);
    if (!params || !sampler_out) {
        if (err && errcap) snprintf(err, errcap, "invalid sampler parameters");
        return -1;
    }

    /* GL state is resolved by the L1 plan; this function only maps MGL values
     * to Metal enums (docs/AUDIT_LAYERING_2026-10-17.md §5.1). */
    MGLSamplerPlan plan;
    if (mglSamplerPlanBuild(params, target, &plan) < 0) {
        if (err && errcap) snprintf(err, errcap, "invalid sampler parameters");
        return -1;
    }

    const MTL::SamplerMinMagFilter minFilter =
        plan.min_filter == MGL_SAMPLER_FILTER_LINEAR
            ? MTL::SamplerMinMagFilterLinear
            : MTL::SamplerMinMagFilterNearest;
    const MTL::SamplerMinMagFilter magFilter =
        plan.mag_filter == MGL_SAMPLER_FILTER_LINEAR
            ? MTL::SamplerMinMagFilterLinear
            : MTL::SamplerMinMagFilterNearest;
    MTL::SamplerMipFilter mipFilter = MTL::SamplerMipFilterNotMipmapped;
    if (plan.mip_filter == MGL_SAMPLER_MIP_NEAREST) {
        mipFilter = MTL::SamplerMipFilterNearest;
    } else if (plan.mip_filter == MGL_SAMPLER_MIP_LINEAR) {
        mipFilter = MTL::SamplerMipFilterLinear;
    }

    auto addressMode = [](uint8_t value) -> MTL::SamplerAddressMode {
        switch (value) {
            case MGL_SAMPLER_WRAP_CLAMP_TO_BORDER:
                return MTL::SamplerAddressModeClampToBorderColor;
            case MGL_SAMPLER_WRAP_MIRRORED_REPEAT:
                return MTL::SamplerAddressModeMirrorRepeat;
            case MGL_SAMPLER_WRAP_CLAMP_TO_EDGE:
                return MTL::SamplerAddressModeClampToEdge;
            case MGL_SAMPLER_WRAP_MIRROR_CLAMP_TO_EDGE:
                return MTL::SamplerAddressModeMirrorClampToEdge;
            default:
                return MTL::SamplerAddressModeRepeat;
        }
    };
    const MTL::SamplerAddressMode sAddress = addressMode(plan.wrap_s);
    const MTL::SamplerAddressMode tAddress = addressMode(plan.wrap_t);
    const MTL::SamplerAddressMode rAddress = addressMode(plan.wrap_r);

    MTL::SamplerBorderColor borderColor =
        MTL::SamplerBorderColorTransparentBlack;
    if (plan.any_wrap_border) {
        const float* color = plan.border_color;
        if (color[0] == 0.0f && color[1] == 0.0f &&
            color[2] == 0.0f && color[3] == 1.0f) {
            borderColor = MTL::SamplerBorderColorOpaqueBlack;
        } else if (color[0] == 1.0f && color[1] == 1.0f &&
                   color[2] == 1.0f && color[3] == 1.0f) {
            borderColor = MTL::SamplerBorderColorOpaqueWhite;
        } else if (!(color[0] == 0.0f && color[1] == 0.0f &&
                     color[2] == 0.0f && color[3] == 0.0f)) {
            /* Metal exposes only three named border colors. Match the ObjC
             * fallback for arbitrary GL colors. */
            borderColor = color[3] < 0.5f
                ? MTL::SamplerBorderColorTransparentBlack
                : (color[0] >= 0.5f && color[1] >= 0.5f && color[2] >= 0.5f
                       ? MTL::SamplerBorderColorOpaqueWhite
                       : MTL::SamplerBorderColorOpaqueBlack);
        }
    }

    /* MGL compare values are Metal's order shifted by one (NONE = 0). */
    const MTL::CompareFunction compare =
        plan.compare == MGL_SAMPLER_COMPARE_NONE
            ? MTL::CompareFunctionNever
            : (MTL::CompareFunction)(plan.compare - 1);

    const NS::UInteger maxAniso =
        plan.max_anisotropy > 1.0f
            ? std::min<NS::UInteger>(16u,
                                     std::max<NS::UInteger>(
                                         1u, static_cast<NS::UInteger>(
                                                 plan.max_anisotropy)))
            : 1u;
    const float lodMinClamp = plan.min_lod < 0.0f ? 0.0f : plan.min_lod;
    const float lodMaxClamp = plan.max_lod >= 1000.0f ? 1e9f : plan.max_lod;
    const MTL::SamplerReductionMode reductionMode =
        static_cast<MTL::SamplerReductionMode>(plan.reduction_mode);
    const bool normCoords = plan.normalized_coordinates != 0;
    const MTL::SamplerAddressMode effS =
        (!normCoords && !plan.all_wrap_clamp_to_edge) ? MTL::SamplerAddressModeClampToEdge : sAddress;
    const MTL::SamplerAddressMode effT =
        (!normCoords && !plan.all_wrap_clamp_to_edge) ? MTL::SamplerAddressModeClampToEdge : tAddress;
    const MTL::SamplerAddressMode effR =
        (!normCoords && !plan.all_wrap_clamp_to_edge) ? MTL::SamplerAddressModeClampToEdge : rAddress;

    struct SamplerCacheKey {
        uint8_t minF, magF, mipF, sA, tA, rA, borderC, cmpF, redM, normC;
        uint16_t aniso;
        uint32_t lodMinBits;
        uint32_t lodMaxBits;
        bool operator==(const SamplerCacheKey& o) const noexcept {
            return minF == o.minF && magF == o.magF && mipF == o.mipF &&
                   sA == o.sA && tA == o.tA && rA == o.rA &&
                   borderC == o.borderC && cmpF == o.cmpF && redM == o.redM &&
                   normC == o.normC && aniso == o.aniso &&
                   lodMinBits == o.lodMinBits && lodMaxBits == o.lodMaxBits;
        }
    };
    struct SamplerCacheKeyHash {
        size_t operator()(const SamplerCacheKey& k) const noexcept {
            uint64_t h = 14695981039346656037ull;
            const auto* p = reinterpret_cast<const uint8_t*>(&k);
            for (size_t i = 0; i < sizeof(k); ++i) {
                h ^= p[i];
                h *= 1099511628211ull;
            }
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };
    struct GlobalSamplerCache {
        std::mutex mu;
        MTL::Device* device = nullptr;
        std::unordered_map<SamplerCacheKey, MTL::SamplerState*, SamplerCacheKeyHash> map;
    };
    static GlobalSamplerCache* s_samplerCache = new GlobalSamplerCache();

    uint32_t lodMinBits = 0u, lodMaxBits = 0u;
    memcpy(&lodMinBits, &lodMinClamp, sizeof(lodMinBits));
    memcpy(&lodMaxBits, &lodMaxClamp, sizeof(lodMaxBits));
    const SamplerCacheKey skey{
        static_cast<uint8_t>(minFilter),
        static_cast<uint8_t>(magFilter),
        static_cast<uint8_t>(mipFilter),
        static_cast<uint8_t>(effS),
        static_cast<uint8_t>(effT),
        static_cast<uint8_t>(effR),
        static_cast<uint8_t>(borderColor),
        static_cast<uint8_t>(compare),
        static_cast<uint8_t>(reductionMode),
        static_cast<uint8_t>(normCoords ? 1u : 0u),
        static_cast<uint16_t>(maxAniso),
        lodMinBits,
        lodMaxBits,
    };

    MTL::Device* dev = nullptr;
    {
        mgl::Renderer& renderer = mgl::renderer();
        std::lock_guard<std::mutex> lock(renderer.mutex);
        dev = renderer.device;
    }
    if (!dev) {
        if (err && errcap) snprintf(err, errcap,
                                    "renderer is not initialized");
        return -1;
    }
    {
        std::lock_guard<std::mutex> lk(s_samplerCache->mu);
        if (s_samplerCache->device != dev) {
            for (auto& kv : s_samplerCache->map) {
                if (kv.second) kv.second->release();
            }
            s_samplerCache->map.clear();
            s_samplerCache->device = dev;
        } else {
            auto it = s_samplerCache->map.find(skey);
            if (it != s_samplerCache->map.end() && it->second) {
                it->second->retain();
                *sampler_out = it->second;
                return 0;
            }
        }
    }

    MTL::SamplerDescriptor* descriptor =
        MTL::SamplerDescriptor::alloc()->init();
    if (!descriptor) {
        if (err && errcap) snprintf(err, errcap,
                                    "sampler descriptor allocation failed");
        return -1;
    }
    descriptor->setMinFilter(minFilter);
    descriptor->setMagFilter(magFilter);
    descriptor->setMipFilter(mipFilter);
    descriptor->setSAddressMode(effS);
    descriptor->setTAddressMode(effT);
    descriptor->setRAddressMode(effR);
    descriptor->setBorderColor(borderColor);
    descriptor->setCompareFunction(compare);
    descriptor->setMaxAnisotropy(maxAniso);
    descriptor->setLodMinClamp(lodMinClamp);
    descriptor->setLodMaxClamp(lodMaxClamp);
    descriptor->setReductionMode(reductionMode);
    if (!normCoords) {
        descriptor->setNormalizedCoordinates(false);
    }

    descriptor->setSupportArgumentBuffers(true);
    MTL::SamplerState* sampler = dev->newSamplerState(descriptor);
    descriptor->release();
    if (!sampler) {
        if (err && errcap) snprintf(err, errcap,
                                    "Metal sampler creation failed");
        return -1;
    }
    {
        std::lock_guard<std::mutex> lk(s_samplerCache->mu);
        if (s_samplerCache->device == dev && s_samplerCache->map.size() < 1024u) {
            auto [it, inserted] = s_samplerCache->map.emplace(skey, sampler);
            if (inserted) {
                sampler->retain();
            } else if (it->second) {
                sampler->release();
                sampler = it->second;
                sampler->retain();
            }
        }
    }
    *sampler_out = sampler;
    return 0;
}

int mglRenderBindingSetTexture(MGLBindingState * binding_state, void* render_encoder, void* texture, uint32_t stage, uint32_t index) {
    mgl::BindingState* state = reinterpret_cast<mgl::BindingState*>(static_cast<void*>(binding_state));
    MTL::RenderCommandEncoder* encoder =
        static_cast<MTL::RenderCommandEncoder*>(render_encoder);
    if (!state || !encoder || stage > MGL_RENDER_BINDING_STAGE_FRAGMENT ||
        index >= state->vertexTextures.size()) {
        return -1;
    }
    if (index < 64u) {
        state->textureSlotMask[0] |= 1ull << index;
    } else {
        state->textureSlotMask[1] |= 1ull << (index - 64u);
    }
    std::vector<MTL::Texture*>& slots =
        stage == MGL_RENDER_BINDING_STAGE_VERTEX
            ? state->vertexTextures : state->fragmentTextures;
    MTL::Texture* newTexture = static_cast<MTL::Texture*>(texture);
    const bool emitted = !state->valid || slots[index] != newTexture;
    const uint32_t setter = stage == MGL_RENDER_BINDING_STAGE_VERTEX
        ? MGL_RENDER_BINDING_VERTEX_TEXTURE
        : MGL_RENDER_BINDING_FRAGMENT_TEXTURE;
    if (emitted) {
        if (stage == MGL_RENDER_BINDING_STAGE_VERTEX) {
            encoder->setVertexTexture(newTexture, index);
        } else {
            encoder->setFragmentTexture(newTexture, index);
        }
        mgl::BindingState::replaceObject(slots[index], newTexture);
    }
    mgl::recordBindingResult(*state, setter, emitted);
    return emitted ? 1 : 0;
}

int mglRenderBindingSetSampler(MGLBindingState * binding_state, void* render_encoder, void* sampler, uint32_t stage, uint32_t index) {
    mgl::BindingState* state = reinterpret_cast<mgl::BindingState*>(static_cast<void*>(binding_state));
    MTL::RenderCommandEncoder* encoder =
        static_cast<MTL::RenderCommandEncoder*>(render_encoder);
    if (!state || !encoder || stage > MGL_RENDER_BINDING_STAGE_FRAGMENT ||
        index >= state->vertexSamplers.size()) {
        return -1;
    }
    if (index < 64u) {
        state->textureSlotMask[0] |= 1ull << index;
    } else {
        state->textureSlotMask[1] |= 1ull << (index - 64u);
    }
    std::vector<MTL::SamplerState*>& slots =
        stage == MGL_RENDER_BINDING_STAGE_VERTEX
            ? state->vertexSamplers : state->fragmentSamplers;
    MTL::SamplerState* newSampler = static_cast<MTL::SamplerState*>(sampler);
    const bool emitted = !state->valid || slots[index] != newSampler;
    const uint32_t setter = stage == MGL_RENDER_BINDING_STAGE_VERTEX
        ? MGL_RENDER_BINDING_VERTEX_SAMPLER
        : MGL_RENDER_BINDING_FRAGMENT_SAMPLER;
    if (emitted) {
        if (stage == MGL_RENDER_BINDING_STAGE_VERTEX) {
            encoder->setVertexSamplerState(newSampler, index);
        } else {
            encoder->setFragmentSamplerState(newSampler, index);
        }
        mgl::BindingState::replaceObject(slots[index], newSampler);
    }
    mgl::recordBindingResult(*state, setter, emitted);
    return emitted ? 1 : 0;
}

int mglRenderBindingGetTexture(MGLBindingState * binding_state, uint32_t stage, uint32_t index, void** texture_out) {
    if (texture_out) *texture_out = nullptr;
    mgl::BindingState* state = reinterpret_cast<mgl::BindingState*>(static_cast<void*>(binding_state));
    if (!state || !texture_out ||
        stage > MGL_RENDER_BINDING_STAGE_FRAGMENT ||
        index >= state->vertexTextures.size()) {
        return -1;
    }
    const std::vector<MTL::Texture*>& slots =
        stage == MGL_RENDER_BINDING_STAGE_VERTEX
            ? state->vertexTextures : state->fragmentTextures;
    *texture_out = slots[index];
    return 0;
}

int mglRenderBindingGetSampler(MGLBindingState * binding_state, uint32_t stage, uint32_t index, void** sampler_out) {
    if (sampler_out) *sampler_out = nullptr;
    mgl::BindingState* state = reinterpret_cast<mgl::BindingState*>(static_cast<void*>(binding_state));
    if (!state || !sampler_out ||
        stage > MGL_RENDER_BINDING_STAGE_FRAGMENT ||
        index >= state->vertexSamplers.size()) {
        return -1;
    }
    const std::vector<MTL::SamplerState*>& slots =
        stage == MGL_RENDER_BINDING_STAGE_VERTEX
            ? state->vertexSamplers : state->fragmentSamplers;
    *sampler_out = slots[index];
    return 0;
}

int mglRenderCopyMatchingTextureSubresourcesForCommandBufferOwner(MGLCommandBufferOwner * command_buffer_owner, void* source_texture, void* destination_texture) {
    mgl::CommandBufferOwner* owner =
        reinterpret_cast<mgl::CommandBufferOwner*>(static_cast<void*>(command_buffer_owner));
    MTL::Texture* source = static_cast<MTL::Texture*>(source_texture);
    MTL::Texture* destination =
        static_cast<MTL::Texture*>(destination_texture);
    if (!owner || !owner->current || !source || !destination ||
        source->width() != destination->width() ||
        source->height() != destination->height() ||
        source->depth() != destination->depth()) {
        return -1;
    }
    const uint32_t src_bpp = mglRenderMetalPixelFormatBytesPerPixel(
        static_cast<uint32_t>(source->pixelFormat()));
    const uint32_t dst_bpp = mglRenderMetalPixelFormatBytesPerPixel(
        static_cast<uint32_t>(destination->pixelFormat()));
    if (src_bpp == 0u || src_bpp != dst_bpp) {
        return -1;
    }

    NS::UInteger slice_count =
        std::min(source->arrayLength(), destination->arrayLength());
    const auto type = source->textureType();
    if (type == MTL::TextureTypeCube || type == MTL::TextureTypeCubeArray) {
        slice_count *= 6u;
    }
    const NS::UInteger level_count = std::min(
        source->mipmapLevelCount(), destination->mipmapLevelCount());
    if (slice_count == 0 || level_count == 0) return -1;

    MTL::BlitCommandEncoder* encoder =
        owner->current->blitCommandEncoder();
    if (!encoder) return -1;
    owner->has_encoded_work = true;
    for (NS::UInteger slice = 0; slice < slice_count; ++slice) {
        for (NS::UInteger level = 0; level < level_count; ++level) {
            const NS::UInteger width =
                std::max<NS::UInteger>(1u, source->width() >> level);
            const NS::UInteger height =
                std::max<NS::UInteger>(1u, source->height() >> level);
            const NS::UInteger depth =
                std::max<NS::UInteger>(1u, source->depth() >> level);
            encoder->copyFromTexture(
                source, slice, level, MTL::Origin(0, 0, 0),
                MTL::Size(width, height, depth), destination, slice, level,
                MTL::Origin(0, 0, 0));
        }
    }
    encoder->endEncoding();
    mglExecutorNoteExternalTextureWrite(destination);
    return 0;
}



extern "C"
int mglRenderMetalPixelFormatIsDepthOrStencil(uint32_t pixel_format) {
    switch (static_cast<MTL::PixelFormat>(pixel_format)) {
        case MTL::PixelFormatDepth16Unorm:
        case MTL::PixelFormatDepth32Float:
        case MTL::PixelFormatDepth24Unorm_Stencil8:
        case MTL::PixelFormatDepth32Float_Stencil8:
        case MTL::PixelFormatStencil8:
        /* Stencil-aspect views of packed depth-stencil (DEPTH_STENCIL_TEXTURE_MODE
         * = STENCIL_INDEX).  Must count as DS so CreateTextureViewRange does not
         * refuse Depth*Stencil8 → X*_Stencil8 as a depth↔color cast. */
        case MTL::PixelFormatX32_Stencil8:
        case MTL::PixelFormatX24_Stencil8:
            return 1;
        default:
            return 0;
    }
}

extern "C"
int mglRenderMetalPixelFormatIsPackedDepthStencil(uint32_t pixel_format) {
    switch (static_cast<MTL::PixelFormat>(pixel_format)) {
        case MTL::PixelFormatDepth24Unorm_Stencil8:
        case MTL::PixelFormatDepth32Float_Stencil8:
            return 1;
        default:
            return 0;
    }
}

extern "C"
int mglRenderTexturePixelFormatCompatibleWithExpectedDataKind(
    uint32_t pixel_format, uint32_t expected_kind) {
    if (expected_kind == MGL_RENDER_TEXTURE_DATA_KIND_UNKNOWN) {
        return 1;
    }
    const uint32_t kind = mglRenderTextureDataKindForPixelFormat(pixel_format);
    /* GL 4.6 §8.23: a non-shadow float sampler reads a depth texture's D as R. */
    if (expected_kind == MGL_RENDER_TEXTURE_DATA_KIND_FLOAT &&
        kind == MGL_RENDER_TEXTURE_DATA_KIND_DEPTH) {
        return 1;
    }
    return kind == expected_kind;
}


int mglRenderEncodeTextureUploadLayersForCommandBufferOwner(MGLCommandBufferOwner * command_buffer_owner, void* source_buffer, uint64_t source_offset, uint64_t source_bytes_per_row, uint64_t source_bytes_per_image, uint64_t source_layer_stride, uint64_t source_width, uint64_t source_height, uint64_t source_depth, void* destination_texture, uint64_t destination_base_slice, uint64_t layer_count, uint64_t destination_level, uint64_t destination_x, uint64_t destination_y, uint64_t destination_z, int flip_y) {
    mgl::CommandBufferOwner* owner =
        reinterpret_cast<mgl::CommandBufferOwner*>(static_cast<void*>(command_buffer_owner));
    if (!owner || !owner->current) return -1;
    mgl::bumpGpuEncodeEpoch();
    int rc = mglRenderEncodeTextureUploadLayers(
        owner->current, source_buffer, source_offset, source_bytes_per_row,
        source_bytes_per_image, source_layer_stride, source_width,
        source_height, source_depth, destination_texture,
        destination_base_slice, layer_count, destination_level,
        destination_x, destination_y, destination_z, flip_y);
    if (rc == 0) owner->has_encoded_work = true;
    return rc;
}

int mglRenderEncodePackedDepthStencilUploadForCommandBufferOwner(MGLCommandBufferOwner * command_buffer_owner, void* source_buffer, uint64_t width, uint64_t height, void* destination_texture, uint64_t destination_slice, uint64_t destination_level, uint64_t destination_x, uint64_t destination_y, int flip_y) {
    mgl::CommandBufferOwner* owner =
        reinterpret_cast<mgl::CommandBufferOwner*>(static_cast<void*>(command_buffer_owner));
    MTL::Buffer* source = static_cast<MTL::Buffer*>(source_buffer);
    MTL::Texture* destination = static_cast<MTL::Texture*>(destination_texture);
    if (!owner || !owner->current || !source || !destination || width == 0 ||
        height == 0 || destination_level >= destination->mipmapLevelCount()) {
        return -1;
    }
    const uint64_t mip_width =
        std::max<uint64_t>(1u, destination->width() >> destination_level);
    const uint64_t mip_height =
        std::max<uint64_t>(1u, destination->height() >> destination_level);
    if (destination_x > mip_width || width > mip_width - destination_x ||
        destination_y > mip_height || height > mip_height - destination_y ||
        source->length() < width * height * 5u) {
        return -1;
    }

    /* Source holds a 4-byte depth plane followed by a 1-byte stencil plane. */
    const struct {
        uint64_t offset;
        uint64_t bytes_per_row;
        MTL::BlitOption option;
    } planes[2] = {
        {0u, width * 4u, MTL::BlitOptionDepthFromDepthStencil},
        {width * height * 4u, width, MTL::BlitOptionStencilFromDepthStencil},
    };
    MTL::BlitCommandEncoder* encoder = owner->current->blitCommandEncoder();
    if (!encoder) return -1;
    owner->has_encoded_work = true;
    for (const auto& plane : planes) {
        if (!flip_y) {
            encoder->copyFromBuffer(
                source, static_cast<NS::UInteger>(plane.offset),
                static_cast<NS::UInteger>(plane.bytes_per_row),
                static_cast<NS::UInteger>(plane.bytes_per_row * height),
                MTL::Size(width, height, 1), destination,
                static_cast<NS::UInteger>(destination_slice),
                static_cast<NS::UInteger>(destination_level),
                MTL::Origin(destination_x, destination_y, 0), plane.option);
            continue;
        }
        for (uint64_t row = 0u; row < height; ++row) {
            encoder->copyFromBuffer(
                source,
                static_cast<NS::UInteger>(plane.offset +
                                          row * plane.bytes_per_row),
                static_cast<NS::UInteger>(plane.bytes_per_row),
                static_cast<NS::UInteger>(plane.bytes_per_row),
                MTL::Size(width, 1, 1), destination,
                static_cast<NS::UInteger>(destination_slice),
                static_cast<NS::UInteger>(destination_level),
                MTL::Origin(destination_x,
                            mip_height - 1u - (destination_y + row), 0),
                plane.option);
        }
    }
    encoder->endEncoding();
    mglExecutorNoteExternalTextureWrite(destination);
    return 0;
}

extern "C"
int mglRenderTexturePrepareLevelUpload(
    const TextureLevel* level, uint32_t texture_type,
    uint32_t internal_format, uint32_t pixel_format,
    MGLRenderLevelUploadPrep* out) {
    if (out) {
        memset(out, 0, sizeof(*out));
    }
    if (!level || !out) {
        return -1;
    }
    const uint64_t width = level->width;
    const uint64_t height = level->height ? level->height : 1;
    const uint64_t depth = level->depth ? level->depth : 1;
    const uint64_t bytes_per_row = level->pitch;
    const void* src_data = (const void*)(uintptr_t)level->data;
    if (!src_data || width == 0 || height == 0 || bytes_per_row == 0) {
        return -1;
    }
    const uint64_t copy_depth =
        ((MTL::TextureType)texture_type == MTL::TextureType3D) ? depth : 1;
    const uint64_t available_bytes = level->data_size;
    const uint64_t bytes_per_image =
        MIN(available_bytes / copy_depth, bytes_per_row * height);
    out->bytes_per_row = bytes_per_row;
    out->bytes_per_image = bytes_per_image;
    out->copy_depth = copy_depth;
    out->available_bytes = available_bytes;
    if (available_bytes < bytes_per_image * copy_depth) {
        return -2;
    }

    const void* data = src_data;
    uint64_t bpr = bytes_per_row;
    uint64_t bpi = bytes_per_image;
    void* expanded = nullptr;
    if (mglRenderTextureInternalFormatNeedsRGBA8Expansion(
            internal_format, pixel_format)) {
        size_t ebpr = 0;
        size_t ebpi = 0;
        expanded = mglRenderCreateRGBA8ExpandedUpload(
            src_data, (size_t)width, (size_t)height,
            (size_t)bytes_per_row, internal_format, &ebpr, &ebpi);
        if (expanded) {
            data = expanded;
            bpr = ebpr;
            bpi = ebpi;
        }
    } else if (mglRenderTextureNeedsChannelExpansion(
                   internal_format, pixel_format)) {
        size_t ebpr = 0;
        size_t ebpi = 0;
        expanded = mglRenderCreateChannelExpandedUpload(
            internal_format, pixel_format, src_data, (size_t)width,
            (size_t)height, (size_t)bytes_per_row, &ebpr, &ebpi);
        if (expanded) {
            data = expanded;
            bpr = ebpr;
            bpi = ebpi;
        }
    }
    out->data = data;
    out->bytes_per_row = bpr;
    out->bytes_per_image = bpi;
    out->owns_data = expanded ? 1 : 0;
    return 0;
}

extern "C"
int mglRenderCopySnorm8TextureBytesToGL(
    const void* src, uint64_t src_bytes_per_row,
    void* dst, uint64_t dst_bytes_per_row,
    uint64_t width, uint64_t height,
    uint32_t pixel_format, uint32_t format, uint32_t type, int flip_y) {
    if (!src || !dst || width == 0u || height == 0u) {
        return 0;
    }
    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    if (pf != MTL::PixelFormatR8Snorm &&
        pf != MTL::PixelFormatRG8Snorm &&
        pf != MTL::PixelFormatRGBA8Snorm) {
        return 0;
    }
    /* Packed outputs need the BGRA8→pack path; this helper is scalar-only. */
    if (mglPixelTypeIsPacked(type)) {
        return 0;
    }

    int slots = 0;
    int src_idx[4] = {0, 0, 0, 0};
    if (!mglReadbackFormatChannelMap(format, &slots, src_idx)) {
        return 0;
    }

    uint64_t src_bpp = mglRenderReadbackBytesPerPixel(pixel_format);
    uint32_t comp_bytes = mglSizeForType(type);
    uint64_t dst_pixel_bytes = (uint64_t)comp_bytes * (uint64_t)slots;
    if (dst_pixel_bytes == 0u || dst_bytes_per_row < width * dst_pixel_bytes) {
        return 0;
    }

    int src_channels = (int)src_bpp;
    const MGLVertexFetchKind kind = mglVertexFetchKindForGLType(type);
    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
    for (uint64_t y = 0; y < height; y++) {
        const uint8_t* src_row = src_bytes + (y * src_bytes_per_row);
        uint64_t dst_y = flip_y ? (height - 1u - y) : y;
        uint8_t* dst_row = dst_bytes + (dst_y * dst_bytes_per_row);
        for (uint64_t x = 0; x < width; x++) {
            const int8_t* s = reinterpret_cast<const int8_t*>(
                src_row + (x * src_bpp));
            uint8_t* dp = dst_row + (x * dst_pixel_bytes);
            for (int c = 0; c < slots; ++c) {
                int idx = src_idx[c];
                float fv;
                if (idx >= src_channels) {
                    fv = mglReadbackMissingChannelFloat(idx);
                } else {
                    fv = mglRenderSnorm8ToFloat(s[idx]);
                }
                uint8_t* out = dp + (uint64_t)c * (uint64_t)comp_bytes;
                if (kind == MGL_VFETCH_KIND_S8) {
                    int32_t iv = (int32_t)lroundf(fv * 127.0f);
                    if (iv > 127) iv = 127;
                    if (iv < -128) iv = -128;
                    int8_t biv = (int8_t)iv;
                    memcpy(out, &biv, sizeof(biv));
                } else if (kind == MGL_VFETCH_KIND_U8) {
                    float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                    uint8_t iv = (uint8_t)lroundf(cv * 255.0f);
                    memcpy(out, &iv, sizeof(iv));
                } else if (kind == MGL_VFETCH_KIND_F32) {
                    memcpy(out, &fv, sizeof(fv));
                } else if (kind == MGL_VFETCH_KIND_F16) {
                    uint16_t iv = mglFloatToHalf(fv);
                    memcpy(out, &iv, sizeof(iv));
                } else if (kind == MGL_VFETCH_KIND_S16) {
                    int32_t iv = (int32_t)lroundf(fv * 32767.0f);
                    if (iv > 32767) iv = 32767;
                    if (iv < -32768) iv = -32768;
                    int16_t siv = (int16_t)iv;
                    memcpy(out, &siv, sizeof(siv));
                } else if (kind == MGL_VFETCH_KIND_U16) {
                    float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                    uint16_t iv = (uint16_t)lroundf(cv * 65535.0f);
                    memcpy(out, &iv, sizeof(iv));
                } else if (kind == MGL_VFETCH_KIND_S32) {
                    /* Scale in double: 2147483647.0f rounds up to 2^31, so the
                     * float product loses the low bits of a 31-bit result. */
                    int64_t iv = (int64_t)llround((double)fv * 2147483647.0);
                    if (iv > 2147483647LL) iv = 2147483647LL;
                    if (iv < -2147483648LL) iv = -2147483648LL;
                    int32_t iiv = (int32_t)iv;
                    memcpy(out, &iiv, sizeof(iiv));
                } else if (kind == MGL_VFETCH_KIND_U32) {
                    float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                    uint32_t iv = (uint32_t)llround(cv * 4294967295.0);
                    memcpy(out, &iv, sizeof(iv));
                }
            }
        }
    }
    return 1;
}

extern "C"
int mglRenderCopyRG11B10TextureBytesToGL(
    const void* src, uint64_t src_bytes_per_row,
    void* dst, uint64_t dst_bytes_per_row,
    uint64_t width, uint64_t height,
    uint32_t pixel_format, uint32_t format, uint32_t type, int flip_y) {
    if (!src || !dst || width == 0u || height == 0u) {
        return 0;
    }
    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    if (pf != MTL::PixelFormatRG11B10Float ||
        !mglReadbackRG11B10TypeAccepted(type)) {
        return 0;
    }

    const uint64_t src_bpp = 4u;
    uint32_t comp_bytes = mglSizeForType(type);
    const MGLPackedOutputKind pack_kind = mglPackedOutputKind(type);
    const MGLVertexFetchKind kind = mglVertexFetchKindForGLType(type);
    if (pack_kind == MGL_PACKED_R11FG11FB10F_REV && mglReadFormatIsRGB(format)) {
        if (dst_bytes_per_row < width * src_bpp) {
            return 0;
        }
        const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
        uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
        for (uint64_t y = 0; y < height; y++) {
            const uint8_t* src_row = src_bytes + (y * src_bytes_per_row);
            uint64_t dst_y = flip_y ? (height - 1u - y) : y;
            uint8_t* dst_row = dst_bytes + (dst_y * dst_bytes_per_row);
            memcpy(dst_row, src_row, width * src_bpp);
        }
        return 1;
    }

    int slots = 0;
    int src_idx[4] = {0, 0, 0, 0};
    if (!mglReadbackFormatChannelMap(format, &slots, src_idx)) {
        return 0;
    }

    uint64_t dst_pixel_bytes = mglPixelTypeIsPacked(type)
        ? (uint64_t)comp_bytes
        : (uint64_t)comp_bytes * (uint64_t)slots;
    if (dst_pixel_bytes == 0u || dst_bytes_per_row < width * dst_pixel_bytes) {
        return 0;
    }

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
    for (uint64_t y = 0; y < height; y++) {
        const uint8_t* src_row = src_bytes + (y * src_bytes_per_row);
        uint64_t dst_y = flip_y ? (height - 1u - y) : y;
        uint8_t* dst_row = dst_bytes + (dst_y * dst_bytes_per_row);
        for (uint64_t x = 0; x < width; x++) {
            uint32_t packed = 0u;
            memcpy(&packed, src_row + (x * src_bpp), sizeof(packed));
            float float_vals[4] = {
                mglUnpackUnsignedFloatComponent(packed, 6u),
                mglUnpackUnsignedFloatComponent(packed >> 11u, 6u),
                mglUnpackUnsignedFloatComponent(packed >> 22u, 5u),
                1.0f
            };

            if (pack_kind == MGL_PACKED_R11FG11FB10F_REV) {
                float r = float_vals[src_idx[0]];
                float g = (slots > 1) ? float_vals[src_idx[1]] : 0.0f;
                float b = (slots > 2) ? float_vals[src_idx[2]] : 0.0f;
                uint32_t out = (mglFloatToFloat11(r) & 0x7ffu) |
                               ((mglFloatToFloat11(g) & 0x7ffu) << 11u) |
                               ((mglFloatToFloat10(b) & 0x3ffu) << 22u);
                memcpy(dst_row + (x * dst_pixel_bytes), &out, sizeof(out));
            } else if (pack_kind == MGL_PACKED_RGB9E5_REV) {
                float r = float_vals[src_idx[0]];
                float g = (slots > 1) ? float_vals[src_idx[1]] : 0.0f;
                float b = (slots > 2) ? float_vals[src_idx[2]] : 0.0f;
                uint32_t out = mglPackRGBToSharedExp(r, g, b);
                memcpy(dst_row + (x * dst_pixel_bytes), &out, sizeof(out));
            } else if (pack_kind == MGL_PACKED_RGBA8888) {
                uint8_t r8 = mglRenderFloatToUnorm8(float_vals[src_idx[0]]);
                uint8_t g8 = (slots > 1)
                    ? mglRenderFloatToUnorm8(float_vals[src_idx[1]]) : 0u;
                uint8_t b8 = (slots > 2)
                    ? mglRenderFloatToUnorm8(float_vals[src_idx[2]]) : 0u;
                uint8_t a8 = (slots > 3)
                    ? mglRenderFloatToUnorm8(float_vals[src_idx[3]]) : 0u;
                uint32_t out = ((uint32_t)r8 << 24u) | ((uint32_t)g8 << 16u) |
                               ((uint32_t)b8 << 8u) | a8;
                memcpy(dst_row + (x * dst_pixel_bytes), &out, sizeof(out));
            } else if (pack_kind == MGL_PACKED_ABGR8888_REV) {
                uint8_t r8 = mglRenderFloatToUnorm8(float_vals[src_idx[0]]);
                uint8_t g8 = (slots > 1)
                    ? mglRenderFloatToUnorm8(float_vals[src_idx[1]]) : 0u;
                uint8_t b8 = (slots > 2)
                    ? mglRenderFloatToUnorm8(float_vals[src_idx[2]]) : 0u;
                uint8_t a8 = (slots > 3)
                    ? mglRenderFloatToUnorm8(float_vals[src_idx[3]]) : 0u;
                uint32_t out = r8 | ((uint32_t)g8 << 8u) |
                               ((uint32_t)b8 << 16u) | ((uint32_t)a8 << 24u);
                memcpy(dst_row + (x * dst_pixel_bytes), &out, sizeof(out));
            } else {
                for (int c = 0; c < slots; ++c) {
                    float fv = float_vals[src_idx[c]];
                    uint8_t* out = dst_row + (x * dst_pixel_bytes) +
                                   (uint64_t)c * (uint64_t)comp_bytes;
                    if (kind == MGL_VFETCH_KIND_U8) {
                        float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                        uint8_t iv = (uint8_t)lroundf(cv * 255.0f);
                        memcpy(out, &iv, sizeof(iv));
                    } else if (kind == MGL_VFETCH_KIND_S8) {
                        float cv = fv > 1.0f ? 1.0f : (fv < -1.0f ? -1.0f : fv);
                        int8_t iv = (int8_t)lroundf(cv * 127.0f);
                        memcpy(out, &iv, sizeof(iv));
                    } else if (kind == MGL_VFETCH_KIND_U16) {
                        float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                        uint16_t iv = (uint16_t)lroundf(cv * 65535.0f);
                        memcpy(out, &iv, sizeof(iv));
                    } else if (kind == MGL_VFETCH_KIND_S16) {
                        float cv = fv > 1.0f ? 1.0f : (fv < -1.0f ? -1.0f : fv);
                        int16_t iv = (int16_t)lroundf(cv * 32767.0f);
                        memcpy(out, &iv, sizeof(iv));
                    } else if (kind == MGL_VFETCH_KIND_U32) {
                        float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                        uint32_t iv = (uint32_t)llround(cv * 4294967295.0);
                        memcpy(out, &iv, sizeof(iv));
                    } else if (kind == MGL_VFETCH_KIND_S32) {
                        float cv = fv > 1.0f ? 1.0f : (fv < -1.0f ? -1.0f : fv);
                        int32_t iv = (int32_t)llround(cv * 2147483647.0);
                        memcpy(out, &iv, sizeof(iv));
                    } else if (kind == MGL_VFETCH_KIND_F32) {
                        memcpy(out, &fv, sizeof(fv));
                    } else {
                        uint16_t iv = mglFloatToHalf(fv);
                        memcpy(out, &iv, sizeof(iv));
                    }
                }
            }
        }
    }
    return 1;
}

extern "C"
int mglRenderCopy16or32TextureBytesToGL(
    const void* src, uint64_t src_bytes_per_row,
    void* dst, uint64_t dst_bytes_per_row,
    uint64_t width, uint64_t height,
    uint32_t pixel_format, uint32_t format, uint32_t type, int flip_y) {
    if (!src || !dst || width == 0u || height == 0u) {
        return 0;
    }
    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    const int is16u =
        (pf == MTL::PixelFormatR16Unorm ||
         pf == MTL::PixelFormatRG16Unorm ||
         pf == MTL::PixelFormatRGBA16Unorm);
    const int is16s =
        (pf == MTL::PixelFormatR16Snorm ||
         pf == MTL::PixelFormatRG16Snorm ||
         pf == MTL::PixelFormatRGBA16Snorm);
    const int is16f =
        (pf == MTL::PixelFormatR16Float ||
         pf == MTL::PixelFormatRG16Float ||
         pf == MTL::PixelFormatRGBA16Float);
    const int is32f =
        (pf == MTL::PixelFormatR32Float ||
         pf == MTL::PixelFormatRG32Float ||
         pf == MTL::PixelFormatRGBA32Float);
    if (!(is16u || is16s || is16f || is32f) ||
        !mglReadback16or32TypeAccepted(type)) {
        return 0;
    }

    const uint64_t src_bpp = mglRenderReadbackBytesPerPixel(pixel_format);
    int src_channels = mglWideSrcChannelCount(pf);
    if (src_bpp == 0u || src_channels == 0) {
        return 0;
    }

    int slots = 0;
    int src_idx[4] = {0, 0, 0, 0};
    if (!mglReadbackFormatChannelMap(format, &slots, src_idx)) {
        return 0;
    }

    uint32_t comp_bytes = mglSizeForType(type);
    uint64_t dst_pixel_bytes = mglPixelTypeIsPacked(type)
        ? (uint64_t)comp_bytes
        : (uint64_t)comp_bytes * (uint64_t)slots;
    if (dst_pixel_bytes == 0u || dst_bytes_per_row < width * dst_pixel_bytes) {
        return 0;
    }

    const int output_is_packed = mglPixelTypeIsPacked(type);
    const MGLPackedOutputKind pack_kind = mglPackedOutputKind(type);
    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
    for (uint64_t y = 0; y < height; y++) {
        const uint8_t* src_row = src_bytes + (y * src_bytes_per_row);
        uint64_t dst_y = flip_y ? (height - 1u - y) : y;
        uint8_t* dst_row = dst_bytes + (dst_y * dst_bytes_per_row);
        for (uint64_t x = 0; x < width; x++) {
            const uint8_t* s = src_row + (x * src_bpp);
            uint8_t* dp = dst_row + (x * dst_pixel_bytes);

            if (output_is_packed) {
                float fvals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int c = 0; c < slots; ++c) {
                    int idx = src_idx[c];
                    if (idx >= src_channels) {
                        fvals[c] = mglReadbackMissingChannelFloat(idx);
                    } else {
                        fvals[c] = mglRead16or32SourceFloat(
                            s, idx, is16u, is16s, is16f);
                    }
                }
                if (slots < 4 && mglReadbackTypeCarriesAlpha(type)) {
                    fvals[3] = 1.0f;
                }

                if (pack_kind == MGL_PACKED_RGB332) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    dp[0] = (uint8_t)(((uint32_t)lroundf(r * 7.0f) << 5) |
                                      ((uint32_t)lroundf(g * 7.0f) << 2) |
                                      (uint32_t)lroundf(b * 3.0f));
                } else if (pack_kind == MGL_PACKED_BGR233_REV) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    dp[0] = (uint8_t)((uint32_t)lroundf(r * 7.0f) |
                                      ((uint32_t)lroundf(g * 7.0f) << 3) |
                                      ((uint32_t)lroundf(b * 3.0f) << 6));
                } else if (pack_kind == MGL_PACKED_RGB565) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    uint16_t packed = (uint16_t)(((uint32_t)lroundf(r * 31.0f) << 11) |
                                                 ((uint32_t)lroundf(g * 63.0f) << 5) |
                                                 (uint32_t)lroundf(b * 31.0f));
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_BGR565_REV) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    uint16_t packed = (uint16_t)((uint32_t)lroundf(r * 31.0f) |
                                                 ((uint32_t)lroundf(g * 63.0f) << 5) |
                                                 ((uint32_t)lroundf(b * 31.0f) << 11));
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_RGBA4444) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint16_t packed = (uint16_t)(((uint32_t)lroundf(r * 15.0f) << 12) |
                                                 ((uint32_t)lroundf(g * 15.0f) << 8) |
                                                 ((uint32_t)lroundf(b * 15.0f) << 4) |
                                                 (uint32_t)lroundf(a * 15.0f));
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_ABGR4444_REV) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint16_t packed = (uint16_t)((uint32_t)lroundf(r * 15.0f) |
                                                 ((uint32_t)lroundf(g * 15.0f) << 4) |
                                                 ((uint32_t)lroundf(b * 15.0f) << 8) |
                                                 ((uint32_t)lroundf(a * 15.0f) << 12));
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_RGBA5551) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint16_t packed = (uint16_t)(((uint32_t)lroundf(r * 31.0f) << 11) |
                                                 ((uint32_t)lroundf(g * 31.0f) << 6) |
                                                 ((uint32_t)lroundf(b * 31.0f) << 1) |
                                                 (a >= 0.5f ? 1u : 0u));
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_ABGR1555_REV) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint16_t packed = (uint16_t)((uint32_t)lroundf(r * 31.0f) |
                                                 ((uint32_t)lroundf(g * 31.0f) << 5) |
                                                 ((uint32_t)lroundf(b * 31.0f) << 10) |
                                                 ((a >= 0.5f ? 1u : 0u) << 15));
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_RGBA8888) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint32_t packed = ((uint32_t)lroundf(r * 255.0f) << 24) |
                                      ((uint32_t)lroundf(g * 255.0f) << 16) |
                                      ((uint32_t)lroundf(b * 255.0f) << 8) |
                                      (uint32_t)lroundf(a * 255.0f);
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_ABGR8888_REV) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint32_t packed = (uint32_t)lroundf(r * 255.0f) |
                                      ((uint32_t)lroundf(g * 255.0f) << 8) |
                                      ((uint32_t)lroundf(b * 255.0f) << 16) |
                                      ((uint32_t)lroundf(a * 255.0f) << 24);
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_RGB10A2) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint32_t packed = ((uint32_t)lroundf(r * 1023.0f) << 22) |
                                      ((uint32_t)lroundf(g * 1023.0f) << 12) |
                                      ((uint32_t)lroundf(b * 1023.0f) << 2) |
                                      (uint32_t)lroundf(a * 3.0f);
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_A2BGR10_REV) {
                    float r = fvals[0] > 1.0f ? 1.0f : (fvals[0] < 0.0f ? 0.0f : fvals[0]);
                    float g = (slots > 1) ? (fvals[1] > 1.0f ? 1.0f : (fvals[1] < 0.0f ? 0.0f : fvals[1])) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] > 1.0f ? 1.0f : (fvals[2] < 0.0f ? 0.0f : fvals[2])) : 0.0f;
                    float a = (slots > 3) ? (fvals[3] > 1.0f ? 1.0f : (fvals[3] < 0.0f ? 0.0f : fvals[3])) : 1.0f;
                    uint32_t packed = (uint32_t)lroundf(r * 1023.0f) |
                                      ((uint32_t)lroundf(g * 1023.0f) << 10) |
                                      ((uint32_t)lroundf(b * 1023.0f) << 20) |
                                      ((uint32_t)lroundf(a * 3.0f) << 30);
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_R11FG11FB10F_REV) {
                    float r = fvals[0] < 0.0f ? 0.0f : fvals[0];
                    float g = (slots > 1) ? (fvals[1] < 0.0f ? 0.0f : fvals[1]) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] < 0.0f ? 0.0f : fvals[2]) : 0.0f;
                    uint32_t packed = mglFloatToFloat11(r) |
                                      (mglFloatToFloat11(g) << 11) |
                                      (mglFloatToFloat10(b) << 22);
                    memcpy(dp, &packed, sizeof(packed));
                } else if (pack_kind == MGL_PACKED_RGB9E5_REV) {
                    float r = fvals[0] < 0.0f ? 0.0f : fvals[0];
                    float g = (slots > 1) ? (fvals[1] < 0.0f ? 0.0f : fvals[1]) : 0.0f;
                    float b = (slots > 2) ? (fvals[2] < 0.0f ? 0.0f : fvals[2]) : 0.0f;
                    uint32_t packed = mglPackRGBToSharedExp(r, g, b);
                    memcpy(dp, &packed, sizeof(packed));
                }
                continue;
            }

            for (int c = 0; c < slots; ++c) {
                int idx = src_idx[c];
                float fv;
                if (idx >= src_channels) {
                    fv = mglReadbackMissingChannelFloat(idx);
                } else {
                    fv = mglRead16or32SourceFloat(
                        s, idx, is16u, is16s, is16f);
                }
                uint8_t* out = dp + (uint64_t)c * (uint64_t)comp_bytes;
                const MGLVertexFetchKind kind =
                    mglVertexFetchKindForGLType(type);
                switch (kind) {
                    case MGL_VFETCH_KIND_U8: {
                        const float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                        const uint8_t iv = (uint8_t)lroundf(cv * 255.0f);
                        memcpy(out, &iv, sizeof(iv));
                        break;
                    }
                    case MGL_VFETCH_KIND_S8: {
                        const float cv = fv > 1.0f ? 1.0f : (fv < -1.0f ? -1.0f : fv);
                        const int8_t iv = (int8_t)lroundf(cv * 127.0f);
                        memcpy(out, &iv, sizeof(iv));
                        break;
                    }
                    case MGL_VFETCH_KIND_U16: {
                        const float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                        const uint16_t iv = (uint16_t)lroundf(cv * 65535.0f);
                        memcpy(out, &iv, sizeof(iv));
                        break;
                    }
                    case MGL_VFETCH_KIND_S16: {
                        const float cv = fv > 1.0f ? 1.0f : (fv < -1.0f ? -1.0f : fv);
                        const int16_t iv = (int16_t)lroundf(cv * 32767.0f);
                        memcpy(out, &iv, sizeof(iv));
                        break;
                    }
                    case MGL_VFETCH_KIND_U32: {
                        const float cv = fv > 1.0f ? 1.0f : (fv < 0.0f ? 0.0f : fv);
                        const uint32_t iv = (uint32_t)llround(cv * 4294967295.0);
                        memcpy(out, &iv, sizeof(iv));
                        break;
                    }
                    case MGL_VFETCH_KIND_S32: {
                        const float cv = fv > 1.0f ? 1.0f : (fv < -1.0f ? -1.0f : fv);
                        const int32_t iv = (int32_t)llround(cv * 2147483647.0);
                        memcpy(out, &iv, sizeof(iv));
                        break;
                    }
                    case MGL_VFETCH_KIND_F32:
                        memcpy(out, &fv, sizeof(fv));
                        break;
                    default: {
                        const uint16_t iv = mglFloatToHalf(fv);
                        memcpy(out, &iv, sizeof(iv));
                        break;
                    }
                }
            }
        }
    }
    return 1;
}

extern "C"
int mglRenderCopyUnorm8ScalarTextureBytesToGL(
    const void* src, uint64_t src_bytes_per_row,
    void* dst, uint64_t dst_bytes_per_row,
    uint64_t width, uint64_t height,
    uint32_t pixel_format, uint32_t format, uint32_t type, int flip_y) {
    if (!src || !dst || width == 0u || height == 0u) {
        return 0;
    }
    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    const int source_is_rgba =
        (pf == MTL::PixelFormatRGBA8Unorm ||
         pf == MTL::PixelFormatRGBA8Unorm_sRGB);
    const int source_is_bgra =
        (pf == MTL::PixelFormatBGRA8Unorm ||
         pf == MTL::PixelFormatBGRA8Unorm_sRGB);
    if ((!source_is_rgba && !source_is_bgra) ||
        !mglReadbackUnorm8ScalarTypeAccepted(type)) {
        return 0;
    }

    int slots = 0;
    int src_idx[4] = {0, 0, 0, 0};
    if (!mglReadbackFormatChannelMap(format, &slots, src_idx)) {
        return 0;
    }

    uint32_t comp_bytes = mglSizeForType(type);
    const MGLVertexFetchKind kind = mglVertexFetchKindForGLType(type);
    uint64_t dst_pixel_bytes = (uint64_t)comp_bytes * (uint64_t)slots;
    if (dst_pixel_bytes == 0u || dst_bytes_per_row < width * dst_pixel_bytes) {
        return 0;
    }

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
    for (uint64_t y = 0; y < height; y++) {
        const uint8_t* src_row = src_bytes + (y * src_bytes_per_row);
        uint64_t dst_y = flip_y ? (height - 1u - y) : y;
        uint8_t* dst_row = dst_bytes + (dst_y * dst_bytes_per_row);
        for (uint64_t x = 0; x < width; x++) {
            const uint8_t* s = src_row + (x * 4u);
            const unsigned cv[4] = {
                source_is_rgba ? s[0] : s[2],
                s[1],
                source_is_rgba ? s[2] : s[0],
                s[3]
            };
            uint8_t* dp = dst_row + (x * dst_pixel_bytes);
            for (int c = 0; c < slots; ++c) {
                unsigned v = cv[src_idx[c]];
                uint8_t* out = dp + (uint64_t)c * (uint64_t)comp_bytes;
                if (kind == MGL_VFETCH_KIND_S8) {
                    float fv = (float)v / 255.0f;
                    int32_t iv = (int32_t)lroundf(fv * 127.0f);
                    if (iv > 127) iv = 127;
                    if (iv < -128) iv = -128;
                    int8_t biv = (int8_t)iv;
                    memcpy(out, &biv, sizeof(biv));
                } else if (kind == MGL_VFETCH_KIND_U16) {
                    uint16_t iv = (uint16_t)((uint32_t)v * 257u);
                    memcpy(out, &iv, sizeof(iv));
                } else if (kind == MGL_VFETCH_KIND_S16) {
                    int32_t scaled = (int32_t)((uint32_t)v * 32767u / 255u);
                    if (scaled > 32767) scaled = 32767;
                    int16_t iv = (int16_t)scaled;
                    memcpy(out, &iv, sizeof(iv));
                } else if (kind == MGL_VFETCH_KIND_U32) {
                    uint32_t iv = (uint32_t)v * 16843009u;
                    memcpy(out, &iv, sizeof(iv));
                } else if (kind == MGL_VFETCH_KIND_S32) {
                    int32_t scaled =
                        (int32_t)((uint64_t)v * 2147483647ULL / 255u);
                    if (scaled > 2147483647) scaled = 2147483647;
                    memcpy(out, &scaled, sizeof(scaled));
                } else if (kind == MGL_VFETCH_KIND_F32) {
                    float fv = (float)v / 255.0f;
                    memcpy(out, &fv, sizeof(fv));
                } else {
                    uint16_t iv = mglFloatToHalf((float)v / 255.0f);
                    memcpy(out, &iv, sizeof(iv));
                }
            }
        }
    }
    return 1;
}

extern "C"
int mglRenderCopyUnorm8PackedTextureBytesToGL(
    const void* src, uint64_t src_bytes_per_row,
    void* dst, uint64_t dst_bytes_per_row,
    uint64_t width, uint64_t height,
    uint32_t pixel_format, uint32_t format, uint32_t type, int flip_y) {
    if (!src || !dst || width == 0u || height == 0u) {
        return 0;
    }
    const MTL::PixelFormat pf = static_cast<MTL::PixelFormat>(pixel_format);
    const int source_is_rgba =
        (pf == MTL::PixelFormatRGBA8Unorm ||
         pf == MTL::PixelFormatRGBA8Unorm_sRGB);
    const int source_is_bgra =
        (pf == MTL::PixelFormatBGRA8Unorm ||
         pf == MTL::PixelFormatBGRA8Unorm_sRGB);
    if ((!source_is_rgba && !source_is_bgra) ||
        !mglReadbackUnorm8PackedTypeAccepted(type)) {
        return 0;
    }

    uint64_t dst_pixel_bytes = (uint64_t)mglSizeForType(type);
    if (dst_pixel_bytes == 0u || dst_bytes_per_row < width * dst_pixel_bytes) {
        return 0;
    }

    const MGLPackedOutputKind pack_kind = mglPackedOutputKind(type);
    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
    for (uint64_t y = 0; y < height; y++) {
        const uint8_t* src_row = src_bytes + (y * src_bytes_per_row);
        uint64_t dst_y = flip_y ? (height - 1u - y) : y;
        uint8_t* dst_row = dst_bytes + (dst_y * dst_bytes_per_row);
        for (uint64_t x = 0; x < width; x++) {
            const uint8_t* s = src_row + (x * 4u);
            uint32_t r = source_is_rgba ? s[0] : s[2];
            uint32_t g = s[1];
            uint32_t b = source_is_rgba ? s[2] : s[0];
            uint32_t a = s[3];
            uint32_t rr = r, gg = g, bb = b, aa = a;
            if (mglReadFormatIsBGRFamily(format)) {
                uint32_t tmp = rr;
                rr = bb;
                bb = tmp;
            }
            uint8_t* d = dst_row + (x * dst_pixel_bytes);
            if (pack_kind == MGL_PACKED_RGB332) {
                d[0] = (uint8_t)(((rr >> 5u) << 5u) | ((gg >> 5u) << 2u) | (bb >> 6u));
            } else if (pack_kind == MGL_PACKED_BGR233_REV) {
                d[0] = (uint8_t)((rr >> 5u) | ((gg >> 5u) << 3u) | ((bb >> 6u) << 6u));
            } else if (pack_kind == MGL_PACKED_RGB565) {
                uint16_t packed = (uint16_t)(((rr >> 3u) << 11u) | ((gg >> 2u) << 5u) | (bb >> 3u));
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_BGR565_REV) {
                uint16_t packed = (uint16_t)((rr >> 3u) | ((gg >> 2u) << 5u) | ((bb >> 3u) << 11u));
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_RGBA4444) {
                uint16_t packed = (uint16_t)(((rr >> 4u) << 12u) | ((gg >> 4u) << 8u) |
                                             ((bb >> 4u) << 4u) | (aa >> 4u));
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_ABGR4444_REV) {
                uint16_t packed = (uint16_t)((rr >> 4u) | ((gg >> 4u) << 4u) |
                                             ((bb >> 4u) << 8u) | ((aa >> 4u) << 12u));
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_RGBA5551) {
                uint16_t packed = (uint16_t)(((rr >> 3u) << 11u) | ((gg >> 3u) << 6u) |
                                             ((bb >> 3u) << 1u) | (aa >= 128u ? 1u : 0u));
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_ABGR1555_REV) {
                uint16_t packed = (uint16_t)((rr >> 3u) | ((gg >> 3u) << 5u) |
                                             ((bb >> 3u) << 10u) |
                                             ((aa >= 128u ? 1u : 0u) << 15u));
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_RGBA8888) {
                uint32_t packed = ((uint32_t)rr << 24u) | ((uint32_t)gg << 16u) |
                                  ((uint32_t)bb << 8u) | aa;
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_ABGR8888_REV) {
                uint32_t packed = rr | ((uint32_t)gg << 8u) |
                                  ((uint32_t)bb << 16u) | ((uint32_t)aa << 24u);
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_RGB10A2) {
                uint32_t r10 = rr * 1023u / 255u;
                uint32_t g10 = gg * 1023u / 255u;
                uint32_t b10 = bb * 1023u / 255u;
                uint32_t a2 = aa * 3u / 255u;
                uint32_t packed = (r10 << 22u) | (g10 << 12u) | (b10 << 2u) | a2;
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_A2BGR10_REV) {
                uint32_t r10 = rr * 1023u / 255u;
                uint32_t g10 = gg * 1023u / 255u;
                uint32_t b10 = bb * 1023u / 255u;
                uint32_t a2 = aa * 3u / 255u;
                uint32_t packed = r10 | (g10 << 10u) | (b10 << 20u) | (a2 << 30u);
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_R11FG11FB10F_REV) {
                uint32_t packed = mglPackUnsignedFloatFromUNorm8(rr, 6u) |
                                  (mglPackUnsignedFloatFromUNorm8(gg, 6u) << 11u) |
                                  (mglPackUnsignedFloatFromUNorm8(bb, 5u) << 22u);
                memcpy(d, &packed, sizeof(packed));
            } else if (pack_kind == MGL_PACKED_RGB9E5_REV) {
                uint32_t packed = mglPackRGBToSharedExp(
                    (double)rr / 255.0, (double)gg / 255.0, (double)bb / 255.0);
                memcpy(d, &packed, sizeof(packed));
            }
        }
    }
    return 1;
}

void* mglRenderGetRenderPassAttachmentTextureOwner(MGLRenderPassStateOwner * owner_handle, uint32_t attachment_kind, uint32_t color_index) {
    auto* owner = reinterpret_cast<mgl::RenderPassStateOwner*>(static_cast<void*>(owner_handle));
    auto* attachment = mglRenderAttachmentForOwner(
        owner, attachment_kind, color_index);
    return attachment ? attachment->texture : nullptr;
}

int mglRenderClearTextureSlicesForCommandBufferOwner(
    MGLCommandBufferOwner * command_buffer_owner,
    void *texture,
    uint32_t level,
    uint32_t slice_start,
    uint32_t slice_count,
    int is_3d,
    int is_depth,
    int is_stencil,
    double clear_r,
    double clear_g,
    double clear_b,
    double clear_a,
    double clear_depth,
    uint32_t clear_stencil) {
    mgl::CommandBufferOwner* owner =
        reinterpret_cast<mgl::CommandBufferOwner*>(
            static_cast<void*>(command_buffer_owner));
    MTL::Texture* tex = static_cast<MTL::Texture*>(texture);
    if (!owner || !owner->current || !tex || slice_count == 0u) {
        return -1;
    }
    if ((tex->usage() & MTL::TextureUsageRenderTarget) == 0) {
        return -1;
    }
    if (level >= tex->mipmapLevelCount()) {
        return -1;
    }
    const auto texType = tex->textureType();
    if (texType == MTL::TextureType1D || texType == MTL::TextureType1DArray) {
        return -1;
    }
    uint64_t totalSlices = 1u;
    if (is_3d) {
        uint64_t d = tex->depth() >> level;
        totalSlices = d > 0u ? d : 1u;
    } else if (texType == MTL::TextureTypeCube) {
        totalSlices = 6u;
    } else if (texType == MTL::TextureTypeCubeArray) {
        totalSlices = static_cast<uint64_t>(tex->arrayLength()) * 6u;
    } else {
        totalSlices = static_cast<uint64_t>(tex->arrayLength());
    }
    if (static_cast<uint64_t>(slice_start) + static_cast<uint64_t>(slice_count) >
        totalSlices) {
        return -1;
    }
    const auto pf = tex->pixelFormat();
    const bool pfHasDepth =
        pf == MTL::PixelFormatDepth16Unorm ||
        pf == MTL::PixelFormatDepth32Float ||
        pf == MTL::PixelFormatDepth24Unorm_Stencil8 ||
        pf == MTL::PixelFormatDepth32Float_Stencil8;
    const bool pfHasStencil =
        pf == MTL::PixelFormatStencil8 ||
        pf == MTL::PixelFormatDepth24Unorm_Stencil8 ||
        pf == MTL::PixelFormatDepth32Float_Stencil8 ||
        pf == MTL::PixelFormatX24_Stencil8 ||
        pf == MTL::PixelFormatX32_Stencil8;
    if ((is_depth && !pfHasDepth) || (is_stencil && !pfHasStencil)) {
        return -1;
    }
    if (!is_depth && !is_stencil && (pfHasDepth || pfHasStencil)) {
        return -1;
    }

    MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
    if (!rpd) return -1;

    /* Layered clear: clear all faces/slices of a Cube/2DArray/CubeArray in a
     * single render pass (renderTargetArrayLength = slice_count) instead of N
     * separate tile passes + barriers (e.g. 6 cubemap faces -> 1 encoder). */
    const bool canLayeredClear =
        !is_3d && slice_start == 0u && slice_count > 1u &&
        (texType == MTL::TextureTypeCube ||
         texType == MTL::TextureType2DArray ||
         texType == MTL::TextureTypeCubeArray);
    const uint32_t passCount = canLayeredClear ? 1u : slice_count;
    if (canLayeredClear) {
        rpd->setRenderTargetArrayLength(static_cast<NS::UInteger>(slice_count));
    }

    for (uint32_t i = 0; i < passCount; ++i) {
        const NS::UInteger targetSlice =
            (is_3d || canLayeredClear) ? 0u
                                       : static_cast<NS::UInteger>(slice_start + i);
        const NS::UInteger targetDepthPlane =
            is_3d ? static_cast<NS::UInteger>(slice_start + i) : 0u;

        if (is_depth || is_stencil) {
            if (is_depth) {
                MTL::RenderPassDepthAttachmentDescriptor* da =
                    rpd->depthAttachment();
                da->setTexture(tex);
                da->setLevel(level);
                da->setSlice(targetSlice);
                da->setDepthPlane(targetDepthPlane);
                da->setLoadAction(MTL::LoadActionClear);
                da->setStoreAction(MTL::StoreActionStore);
                da->setClearDepth(clear_depth);
            } else if (pfHasDepth) {
                rpd->depthAttachment()->setTexture(nullptr);
            }
            if (is_stencil) {
                MTL::RenderPassStencilAttachmentDescriptor* sa =
                    rpd->stencilAttachment();
                sa->setTexture(tex);
                sa->setLevel(level);
                sa->setSlice(targetSlice);
                sa->setDepthPlane(targetDepthPlane);
                sa->setLoadAction(MTL::LoadActionClear);
                sa->setStoreAction(MTL::StoreActionStore);
                sa->setClearStencil(clear_stencil);
            } else if (pfHasStencil) {
                rpd->stencilAttachment()->setTexture(nullptr);
            }
        } else {
            MTL::RenderPassColorAttachmentDescriptor* ca =
                rpd->colorAttachments()->object(0);
            ca->setTexture(tex);
            ca->setLevel(level);
            ca->setSlice(targetSlice);
            ca->setDepthPlane(targetDepthPlane);
            ca->setLoadAction(MTL::LoadActionClear);
            ca->setStoreAction(MTL::StoreActionStore);
            ca->setClearColor(MTL::ClearColor::Make(
                clear_r, clear_g, clear_b, clear_a));
        }

        MTL::RenderCommandEncoder* enc =
            owner->current->renderCommandEncoder(rpd);
        if (!enc) {
            rpd->release();
            return -1;
        }
        owner->has_encoded_work = true;
        enc->endEncoding();
    }

    rpd->release();
    mglExecutorNoteExternalTextureWrite(tex);
    return 0;
}
