/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_metal.h"
#include "mgl_pixel_format.h"
#include "mgl_rgba8_expand.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_pixel.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_render_api_command.h"
#include "mgl_render_pixel.h"
extern "C" {
#include "pixel_utils.h"
}
#include "mgl_program_resource.h"
#include "mgl_renderer_backend.h"
#include "mgl_air_loader.h"
#include "mgl_air_tess_abi.h"
#include "mgl_aux_assets.h"
#include "mgl_compute_pipeline_cache.h"
#include "mgl_env_flag.h"
#include "mgl_program_reflection.h"
#include "mgl_types_buffer.h"
#include "mgl_types_texture.h"
#include "mgl_types_program.h"
#include "mgl_types_state.h"
#include "mgl_types_sync.h"
#include "glm_context_fwd.h"
#include "mgl_render_internal.h"
#include "mgl_capability.h"
#include "mgl_sync.h"
#include "mgl_texture_upload_ops.h"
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

void mglRenderReleaseMetalObject(void* object) {
    if (object) {
        static_cast<NS::Object*>(object)->release();
    }
}

extern "C"
uint8_t* mglRenderCreateChannelExpandedUpload(
    uint32_t internal_format, uint32_t pixel_format, const void* src_data,
    size_t width, size_t height, size_t src_bytes_per_row,
    size_t* out_bytes_per_row, size_t* out_bytes_per_image) {
    if (out_bytes_per_row) *out_bytes_per_row = 0;
    if (out_bytes_per_image) *out_bytes_per_image = 0;
    if (!src_data || width == 0 || height == 0 || src_bytes_per_row == 0 ||
        !out_bytes_per_row || !out_bytes_per_image) {
        return nullptr;
    }

    /* Source and destination parameters (bytes per component / pixel). */
    uint32_t src_comp_u = 0u;
    uint32_t dst_comp_u = 0u;
    uint64_t alpha_default = 0;
    if (!mglRenderRGBExpandParams(pixel_format, &src_comp_u, &dst_comp_u,
                                  &alpha_default)) {
        return nullptr;
    }
    size_t src_comp_bytes = src_comp_u;
    size_t dst_comp_bytes = dst_comp_u;
    size_t src_pixel_bytes = src_comp_bytes * 3u;
    size_t dst_pixel_bytes = dst_comp_bytes * 4u;

    /* Verify source pixel bytes match the internal format. */
    size_t expected_src_bytes =
        sizeForInternalFormat((GLenum)internal_format, 0, 0);
    if (expected_src_bytes > 0 && expected_src_bytes != src_pixel_bytes) {
        /* GL_RGB12: sizeForInternalFormat may differ; stored as 3x16-bit. */
        if (!mglInternalFormatIsRGB12(internal_format) || expected_src_bytes != 6) {
            return nullptr;
        }
    }

    if (src_bytes_per_row < width * src_pixel_bytes) {
        return nullptr;
    }

    const size_t dst_bytes_per_row = width * dst_pixel_bytes;
    const size_t dst_bytes_per_image = dst_bytes_per_row * height;
    if (dst_bytes_per_image == 0 ||
        dst_bytes_per_image > (512 * 1024 * 1024)) {
        return nullptr;
    }

    uint8_t* dst = (uint8_t*)malloc(dst_bytes_per_image);
    if (!dst) {
        return nullptr;
    }

    for (size_t row = 0; row < height; row++) {
        const uint8_t* src_row =
            (const uint8_t*)src_data + row * src_bytes_per_row;
        uint8_t* dst_row = dst + row * dst_bytes_per_row;
        for (size_t x = 0; x < width; x++) {
            const uint8_t* src_pixel = src_row + x * src_pixel_bytes;
            uint8_t* dst_pixel = dst_row + x * dst_pixel_bytes;
            memcpy(dst_pixel, src_pixel, src_pixel_bytes);
            memcpy(dst_pixel + src_pixel_bytes, &alpha_default,
                   dst_comp_bytes);
        }
    }

    *out_bytes_per_row = dst_bytes_per_row;
    *out_bytes_per_image = dst_bytes_per_image;
    return dst;
}

extern "C"
uint8_t* mglRenderCreateStencilSwizzledUpload(
    uint32_t internal_format,
    uint32_t swizzle_r, uint32_t swizzle_g,
    uint32_t swizzle_b, uint32_t swizzle_a,
    const void* src_data, size_t width, size_t height,
    size_t src_bytes_per_row,
    size_t* out_bytes_per_row, size_t* out_bytes_per_image) {
    if (out_bytes_per_row) *out_bytes_per_row = 0;
    if (out_bytes_per_image) *out_bytes_per_image = 0;
    if (!src_data || width == 0 || height == 0 ||
        !out_bytes_per_row || !out_bytes_per_image) {
        return NULL;
    }
    const size_t src_pixel_bytes =
        mglSizedPackedDepthStencilBytes(internal_format);
    if (src_pixel_bytes == 0u) {
        return NULL;
    }
    const size_t dst_pixel_bytes = 4u;
    const size_t dst_bytes_per_row = width * dst_pixel_bytes;
    const size_t dst_bytes_per_image = dst_bytes_per_row * height;
    if (dst_bytes_per_image == 0 ||
        dst_bytes_per_image > (512u * 1024u * 1024u) ||
        src_bytes_per_row < width * src_pixel_bytes) {
        return NULL;
    }
    uint8_t* dst = (uint8_t*)malloc(dst_bytes_per_image);
    if (!dst) {
        return NULL;
    }
    const MGLUploadResolverKind resolver =
        mglSingleChannelUploadResolver(internal_format);
    const uint8_t* src = static_cast<const uint8_t*>(src_data);
    for (size_t row = 0; row < height; row++) {
        const uint8_t* src_row = src + row * src_bytes_per_row;
        uint8_t* dst_row = dst + row * dst_bytes_per_row;
        for (size_t x = 0; x < width; x++) {
            const uint8_t* in = src_row + x * src_pixel_bytes;
            uint8_t* out = dst_row + x * dst_pixel_bytes;
            uint8_t stencil = 0u;
            if (resolver == MGL_UPLOAD_RESOLVER_DEPTH24_8) {
                uint32_t packed = 0u;
                memcpy(&packed, in, sizeof(uint32_t));
                stencil = (uint8_t)(packed & 0xffu);
            } else {
                stencil = in[4u];
            }
            const int64_t red = (int64_t)stencil;
            const int64_t outv[4] = {
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_r, red, 0, 0, 1, 1u),
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_g, red, 0, 0, 1, 1u),
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_b, red, 0, 0, 1, 1u),
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_a, red, 0, 0, 1, 1u),
            };
            for (uint32_t c = 0; c < 4u; c++) {
                mglRenderWriteIntegerTexelComponent(
                    out, c, 1u, 0, outv[c]);
            }
        }
    }
    *out_bytes_per_row = dst_bytes_per_row;
    *out_bytes_per_image = dst_bytes_per_image;
    return dst;
}

extern "C"
uint8_t* mglRenderCreateSingleChannelSwizzledUpload(
    uint32_t internal_format,
    uint32_t swizzle_r, uint32_t swizzle_g,
    uint32_t swizzle_b, uint32_t swizzle_a,
    const void* src_data, size_t width, size_t height,
    size_t src_bytes_per_row,
    size_t* out_bytes_per_row, size_t* out_bytes_per_image) {
    if (out_bytes_per_row) *out_bytes_per_row = 0;
    if (out_bytes_per_image) *out_bytes_per_image = 0;
    if (!src_data || width == 0 || height == 0 ||
        !out_bytes_per_row || !out_bytes_per_image) {
        return NULL;
    }
    if (mglRenderTextureUploadNeedsSingleChannelSwizzle(internal_format, 1) == 0 &&
        mglRenderTextureUploadNeedsDepthStencilDepthSwizzleBake(
            internal_format, 1, mglDepthStencilModeDepthValue()) == 0) {
        return NULL;
    }
    if (mglRenderTextureUploadNeedsSingleChannelSwizzleBake(internal_format, 1) == 0 &&
        mglRenderTextureUploadNeedsDepthStencilDepthSwizzleBake(
            internal_format, 1, mglDepthStencilModeDepthValue()) == 0) {
        return NULL;
    }

    const MGLSingleChannelUploadLayout layout =
        mglSingleChannelSwizzleUploadLayout(internal_format);
    const MGLUploadResolverKind resolver =
        mglSingleChannelUploadResolver(internal_format);
    if (!layout.valid) {
        return NULL;
    }
    const uint32_t dst_component_bytes = layout.dst_component_bytes;
    const uint32_t src_component_bytes = layout.src_component_bytes;
    const int dst_signed = layout.dst_signed;
    const int src_signed = layout.src_signed;
    (void)dst_signed;

    const size_t dst_pixel_bytes = 4u * dst_component_bytes;
    const size_t src_pixel_bytes = src_component_bytes;
    const size_t dst_bytes_per_row = width * dst_pixel_bytes;
    const size_t dst_bytes_per_image = dst_bytes_per_row * height;
    if (dst_bytes_per_image == 0 ||
        dst_bytes_per_image > (512u * 1024u * 1024u) ||
        src_bytes_per_row < width * src_pixel_bytes) {
        return NULL;
    }

    uint8_t* dst = (uint8_t*)malloc(dst_bytes_per_image);
    if (!dst) {
        return NULL;
    }

    const uint8_t* src = static_cast<const uint8_t*>(src_data);
    for (size_t row = 0; row < height; row++) {
        uint8_t* dst_row = dst + row * dst_bytes_per_row;
        const uint8_t* src_row = src + row * src_bytes_per_row;
        for (size_t x = 0; x < width; x++) {
            uint8_t* out = dst_row + x * dst_pixel_bytes;
            if (resolver == MGL_UPLOAD_RESOLVER_UNORM8) {
                const uint8_t red = src_row[x * src_pixel_bytes];
                out[0] = mglRenderResolveR8SwizzledComponent(swizzle_r, red);
                out[1] = mglRenderResolveR8SwizzledComponent(swizzle_g, red);
                out[2] = mglRenderResolveR8SwizzledComponent(swizzle_b, red);
                out[3] = mglRenderResolveR8SwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_SNORM8) {
                const uint8_t red = src_row[x * src_pixel_bytes];
                out[0] = mglRenderResolveR8SnormSwizzledComponent(swizzle_r, red);
                out[1] = mglRenderResolveR8SnormSwizzledComponent(swizzle_g, red);
                out[2] = mglRenderResolveR8SnormSwizzledComponent(swizzle_b, red);
                out[3] = mglRenderResolveR8SnormSwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_UNORM16) {
                const uint16_t red =
                    *(const uint16_t*)(const void*)(src_row + x * src_pixel_bytes);
                *(uint16_t*)(void*)(out + 0) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_r, red);
                *(uint16_t*)(void*)(out + 2) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_g, red);
                *(uint16_t*)(void*)(out + 4) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_b, red);
                *(uint16_t*)(void*)(out + 6) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_SNORM16) {
                const int16_t red =
                    *(const int16_t*)(const void*)(src_row + x * src_pixel_bytes);
                *(uint16_t*)(void*)(out + 0) =
                    mglRenderResolveR16SnormSwizzledComponent(swizzle_r, red);
                *(uint16_t*)(void*)(out + 2) =
                    mglRenderResolveR16SnormSwizzledComponent(swizzle_g, red);
                *(uint16_t*)(void*)(out + 4) =
                    mglRenderResolveR16SnormSwizzledComponent(swizzle_b, red);
                *(uint16_t*)(void*)(out + 6) =
                    mglRenderResolveR16SnormSwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_HALF) {
                const uint16_t red =
                    *(const uint16_t*)(const void*)(src_row + x * src_pixel_bytes);
                *(uint16_t*)(void*)(out + 0) =
                    mglRenderResolveR16FloatSwizzledComponent(swizzle_r, red);
                *(uint16_t*)(void*)(out + 2) =
                    mglRenderResolveR16FloatSwizzledComponent(swizzle_g, red);
                *(uint16_t*)(void*)(out + 4) =
                    mglRenderResolveR16FloatSwizzledComponent(swizzle_b, red);
                *(uint16_t*)(void*)(out + 6) =
                    mglRenderResolveR16FloatSwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_FLOAT32) {
                const uint32_t red =
                    *(const uint32_t*)(const void*)(src_row + x * src_pixel_bytes);
                *(uint32_t*)(void*)(out + 0) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_r, red);
                *(uint32_t*)(void*)(out + 4) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_g, red);
                *(uint32_t*)(void*)(out + 8) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_b, red);
                *(uint32_t*)(void*)(out + 12) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_DEPTH16) {
                const uint16_t red =
                    *(const uint16_t*)(const void*)(src_row + x * src_pixel_bytes);
                *(uint16_t*)(void*)(out + 0) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_r, red);
                *(uint16_t*)(void*)(out + 2) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_g, red);
                *(uint16_t*)(void*)(out + 4) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_b, red);
                *(uint16_t*)(void*)(out + 6) =
                    mglRenderResolveR16UnormSwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_DEPTH24_8) {
                const uint32_t red =
                    mglRenderDepth24Stencil8ToFloatBits(src_row + x * src_pixel_bytes);
                *(uint32_t*)(void*)(out + 0) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_r, red);
                *(uint32_t*)(void*)(out + 4) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_g, red);
                *(uint32_t*)(void*)(out + 8) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_b, red);
                *(uint32_t*)(void*)(out + 12) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_a, red);
                continue;
            }
            if (resolver == MGL_UPLOAD_RESOLVER_DEPTH32F_8) {
                const uint32_t red =
                    *(const uint32_t*)(const void*)(src_row + x * src_pixel_bytes);
                *(uint32_t*)(void*)(out + 0) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_r, red);
                *(uint32_t*)(void*)(out + 4) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_g, red);
                *(uint32_t*)(void*)(out + 8) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_b, red);
                *(uint32_t*)(void*)(out + 12) =
                    mglRenderResolveR32FloatSwizzledComponent(swizzle_a, red);
                continue;
            }
            const int64_t red = mglRenderReadIntegerTexelComponent(
                src_row + x * src_pixel_bytes, 0u, src_component_bytes,
                src_signed);
            const int64_t outv[4] = {
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_r, red, 0, 0, 1, 1u),
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_g, red, 0, 0, 1, 1u),
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_b, red, 0, 0, 1, 1u),
                mglRenderResolveIntegerSwizzledComponent(
                    swizzle_a, red, 0, 0, 1, 1u),
            };
            for (uint32_t c = 0; c < 4u; c++) {
                mglRenderWriteIntegerTexelComponent(
                    out, c, dst_component_bytes, dst_signed, outv[c]);
            }
        }
    }

    *out_bytes_per_row = dst_bytes_per_row;
    *out_bytes_per_image = dst_bytes_per_image;
    return dst;
}

const char *mglRenderLoadActionName(uint32_t action) {
    switch (static_cast<MTL::LoadAction>(action)) {
        case MTL::LoadActionDontCare: return "DontCare";
        case MTL::LoadActionLoad: return "Load";
        case MTL::LoadActionClear: return "Clear";
        default: return "Unknown";
    }
}

int mglRenderLoadAIRMainFunction(const unsigned char* bytes,
                                    size_t size,
                                    void** library_out,
                                    void** function_out,
                                    char* err,
                                    size_t errcap) {
    if (library_out) *library_out = nullptr;
    if (function_out) *function_out = nullptr;
    if (!bytes || size == 0 || !library_out || !function_out) {
        if (err && errcap) snprintf(err, errcap, "bad args");
        return -1;
    }
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) {
        if (err && errcap) snprintf(err, errcap, "renderer not initialized");
        return -1;
    }
    return mgl::loadAIRMainFunction(
        renderer.device, bytes, size, library_out, function_out, err, errcap);
}

void mglRenderReleaseSync(GLMContext glm_ctx, Sync* sync) {
    (void)glm_ctx;
    if (!sync || !sync->backend) return;
    mgl::releaseBridgedObject(&sync->backend->command_buffer);
    delete sync->backend;
    sync->backend = nullptr;
}

int mglRenderCreateDepthStencilState(void* depth_stencil_descriptor,
                                        void** depth_stencil_state_out) {
    if (depth_stencil_state_out) *depth_stencil_state_out = nullptr;
    MTL::DepthStencilDescriptor* descriptor =
        static_cast<MTL::DepthStencilDescriptor*>(depth_stencil_descriptor);
    if (!descriptor || !depth_stencil_state_out) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) return -1;
    MTL::DepthStencilState* state =
        renderer.device->newDepthStencilState(descriptor);
    if (!state) return -1;
    *depth_stencil_state_out = state;
    return 0;
}

int mglRenderCreatePendingEventOwner(MGLPendingEventOwner ** owner_out) {
    if (owner_out) *owner_out = nullptr;
    if (!owner_out) return -1;
    mgl::PendingEventOwner* owner = new (std::nothrow) mgl::PendingEventOwner();
    if (!owner) return -1;
    *owner_out = reinterpret_cast<decltype(*owner_out)>(owner);
    return 0;
}

void mglRenderDestroyPendingEventOwner(MGLPendingEventOwner ** owner_handle) {
    if (!owner_handle || !*owner_handle) return;
    mgl::PendingEventOwner* owner =
        reinterpret_cast<mgl::PendingEventOwner*>(*owner_handle);
    *owner_handle = nullptr;
    delete owner;
}

int mglRenderCreateEvent(void** event_out) {
    if (event_out) *event_out = nullptr;
    if (!event_out) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) return -1;
    MTL::Event* event = renderer.device->newEvent();
    if (!event) return -1;
    *event_out = event;
    return 0;
}

int mglRenderCreateFunction(void* library,
                               const char* name,
                               void* function_constant_values,
                               void** function_out,
                               char* err,
                               size_t errcap) {
    if (function_out) *function_out = nullptr;
    if (err && errcap) err[0] = '\0';
    MTL::Library* source = static_cast<MTL::Library*>(library);
    if (!source || !name || !name[0] || !function_out) return -1;

    NS::String* functionName =
        NS::String::string(name, NS::UTF8StringEncoding);
    MTL::Function* function = nullptr;
    if (function_constant_values) {
        NS::Error* nsError = nullptr;
        function = source->newFunction(
            functionName,
            static_cast<MTL::FunctionConstantValues*>(
                function_constant_values),
            &nsError);
        if (!function) mgl::copyError(nsError, err, errcap);
    } else {
        function = source->newFunction(functionName);
        if (!function && err && errcap) {
            snprintf(err, errcap, "function '%s' not found", name);
        }
    }
    if (!function) return -1;
    *function_out = function;
    return 0;
}

int mglRenderCreateBinaryArchive(void* binary_archive_descriptor,
                                    const char* label,
                                    void** binary_archive_out,
                                    char* err,
                                    size_t errcap) {
    if (binary_archive_out) *binary_archive_out = nullptr;
    if (err && errcap) err[0] = '\0';
    MTL::BinaryArchiveDescriptor* descriptor =
        static_cast<MTL::BinaryArchiveDescriptor*>(binary_archive_descriptor);
    if (!descriptor || !binary_archive_out) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) return -1;

    NS::Error* nsError = nullptr;
    MTL::BinaryArchive* archive =
        renderer.device->newBinaryArchive(descriptor, &nsError);
    if (!archive) {
        mgl::copyError(nsError, err, errcap);
        return -1;
    }
    if (label && label[0]) {
        archive->setLabel(
            NS::String::string(label, NS::UTF8StringEncoding));
    }
    *binary_archive_out = archive;
    return 0;
}

int mglRenderCreateMDIScratchOwner(MGLMDIScratchOwner ** owner_out) {
    if (owner_out) *owner_out = nullptr;
    if (!owner_out) return -1;
    mgl::MDIScratchOwner* owner =
        new (std::nothrow) mgl::MDIScratchOwner();
    if (!owner) return -1;
    *owner_out = reinterpret_cast<decltype(*owner_out)>(owner);
    return 0;
}

void mglRenderResetMDIScratchOwner(MGLMDIScratchOwner * owner_handle) {
    mgl::MDIScratchOwner* owner =
        reinterpret_cast<mgl::MDIScratchOwner*>(static_cast<void*>(owner_handle));
    if (!owner) return;
    /* AUDIT-037: at a CB boundary the prior buffer may still be referenced by
     * an in-flight encode. Retire it; only drop the oldest once the ring is
     * deep enough that those CBs are almost certainly done.
     * PERF-026: keep capacity as a peak hint so the next allocate does not
     * restart from the 64KiB floor every pass. */
    if (owner->buffer) {
        owner->retire(owner->buffer);
        owner->buffer = nullptr;
    }
    owner->offset = 0;
    constexpr size_t kMaxRetiredMDI = 8u;
    while (owner->retired.size() > kMaxRetiredMDI) {
        MTL::Buffer* oldest = owner->retired.front();
        owner->retired.erase(owner->retired.begin());
        if (oldest) oldest->release();
    }
}

void mglRenderDestroyMDIScratchOwner(MGLMDIScratchOwner ** owner_handle) {
    if (!owner_handle || !*owner_handle) return;
    mgl::MDIScratchOwner* owner =
        reinterpret_cast<mgl::MDIScratchOwner*>(*owner_handle);
    *owner_handle = nullptr;
    delete owner;
}

int mglRenderCreateICBOwner(MGLICBOwner ** owner_out) {
    if (owner_out) *owner_out = nullptr;
    if (!owner_out) return -1;
    mgl::ICBOwner* owner = new (std::nothrow) mgl::ICBOwner();
    if (!owner) return -1;
    *owner_out = reinterpret_cast<decltype(*owner_out)>(owner);
    return 0;
}

void *mglRenderAcquireICBRange(MGLICBOwner * owner_handle, int indexed,
                               uint64_t command_count, uint64_t * base_out) {
    if (base_out) *base_out = 0;
    mgl::ICBOwner* owner =
        reinterpret_cast<mgl::ICBOwner*>(static_cast<void*>(owner_handle));
    if (!owner || command_count == 0 || indexed < 0 || indexed > 1) {
        return nullptr;
    }
    const int slot = indexed ? 1 : 0;
    const bool need_alloc =
        !owner->slots[slot] ||
        owner->used[slot] >
            std::numeric_limits<uint64_t>::max() - command_count ||
        owner->used[slot] + command_count > owner->capacity[slot];
    if (need_alloc) {
        /* Out of room (or fresh slot): allocate a bigger segment.  The old
         * segment moves to the retired ring — earlier batches in this CB
         * already encoded executeCommandsInBuffer ranges against it, and
         * useResource keeps it alive on the command buffer regardless.
         * Capacity doubles geometrically so a growing CB does not segment
         * per batch. */
        uint64_t newcap = owner->capacity[slot]
                              ? owner->capacity[slot] * 2u
                              : 128u;
        while (newcap < command_count) {
            if (newcap > std::numeric_limits<uint64_t>::max() / 2u) {
                newcap = command_count;
                break;
            }
            newcap *= 2u;
        }
        const uint32_t command_types = indexed ? 2u : 1u;
        void* buffer = nullptr;
        if (mglRenderCreateIndirectCommandBuffer(
                command_types, 1, 1, 0, 0, newcap, 32u, &buffer) != 0 ||
            !buffer) {
            return nullptr;
        }
        if (owner->slots[slot]) {
            owner->retired.push_back(owner->slots[slot]);
        }
        constexpr size_t kMaxRetiredICB = 8u;
        while (owner->retired.size() > kMaxRetiredICB) {
            void* oldest = owner->retired.front();
            owner->retired.erase(owner->retired.begin());
            if (oldest) {
                static_cast<NS::Object*>(oldest)->release();
            }
        }
        owner->slots[slot] = buffer;
        owner->capacity[slot] = newcap;
        owner->used[slot] = 0;
    }
    const uint64_t base = owner->used[slot];
    owner->used[slot] += command_count;
    if (base_out) *base_out = base;
    return owner->slots[slot];
}

void mglRenderResetICBOwner(MGLICBOwner * owner_handle) {
    mgl::ICBOwner* owner =
        reinterpret_cast<mgl::ICBOwner*>(static_cast<void*>(owner_handle));
    if (!owner) return;
    /* CB boundary: retire the live segments (same deferred-release ring as
     * MDIScratchOwner — earlier CBs may still be in flight). */
    for (int i = 0; i < 2; i++) {
        if (owner->slots[i]) {
            owner->retired.push_back(owner->slots[i]);
            owner->slots[i] = nullptr;
        }
        owner->capacity[i] = 0;
        owner->used[i] = 0;
    }
    constexpr size_t kMaxRetiredICB = 8u;
    while (owner->retired.size() > kMaxRetiredICB) {
        void* oldest = owner->retired.front();
        owner->retired.erase(owner->retired.begin());
        if (oldest) {
            static_cast<NS::Object*>(oldest)->release();
        }
    }
}

void mglRenderDestroyICBOwner(MGLICBOwner ** owner_handle) {
    if (!owner_handle || !*owner_handle) return;
    mgl::ICBOwner* owner =
        reinterpret_cast<mgl::ICBOwner*>(*owner_handle);
    *owner_handle = nullptr;
    delete owner;
}

namespace mgl {

MTL::Device* wrapDevice(void* objcDevice) {
    MTL::Device* device = static_cast<MTL::Device*>(objcDevice);
    if (device) {
        device->retain();
    }
    return device;
}

} // namespace mgl

int mglRenderInit(void* objc_device) {
    if (!objc_device) {
        return -1;
    }
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (renderer.device) {
        /* A process may own more than one GL context. They must share the
         * same Metal device, but each renderer balances its init/shutdown. */
        if (renderer.device !=
            static_cast<MTL::Device*>(objc_device)) {
            return -1;
        }
        renderer.users++;
        return 0;
    }
    renderer.device = mgl::wrapDevice(objc_device);
    if (!renderer.device) return -1;
    if (!renderer.timeline) {
        renderer.timeline = mglTimelineCreate(renderer.device, nullptr, nullptr);
    }
    if (!renderer.retireQueue) {
        renderer.retireQueue = mglRetireQueueCreate();
    }
    mglRenderV2InitLocked(renderer);
    renderer.users = 1;
    return 0;
}

uint32_t mglReadPackedUploadLE(const uint8_t* src, size_t bytes) {
    uint32_t value = 0u;
    if (!src) return 0u;
    if (bytes > sizeof(value)) bytes = sizeof(value);
    for (size_t i = 0; i < bytes; i++) {
        value |= ((uint32_t)src[i]) << (i * 8u);
    }
    return value;
}

uint8_t* mglRenderCreateRGBA8ExpandedUpload(
    const void* src_data, size_t width, size_t height,
    size_t src_bytes_per_row, uint32_t internal_format,
    size_t* out_bytes_per_row, size_t* out_bytes_per_image) {
    if (out_bytes_per_row) *out_bytes_per_row = 0;
    if (out_bytes_per_image) *out_bytes_per_image = 0;
    if (!src_data || width == 0 || height == 0 ||
        src_bytes_per_row == 0 || !out_bytes_per_row || !out_bytes_per_image) {
        return NULL;
    }

    const size_t src_pixel_bytes =
        mglExpandedSourcePixelBytes(internal_format);
    if (src_pixel_bytes == 0u) {
        return NULL;
    }
    if (src_bytes_per_row < width * src_pixel_bytes) {
        return NULL;
    }

    size_t dst_bytes_per_row = width * 4u;
    size_t dst_bytes_per_image = dst_bytes_per_row * height;
    if (dst_bytes_per_image == 0 ||
        dst_bytes_per_image > (512u * 1024u * 1024u)) {
        return NULL;
    }

    uint8_t* dst = mglUploadExpandScratchAcquire(dst_bytes_per_image);
    if (!dst) {
        return NULL;
    }

    const uint8_t* src = (const uint8_t*)src_data;
    for (size_t row = 0; row < height; row++) {
        const uint8_t* src_row = src + row * src_bytes_per_row;
        uint8_t* dst_row = dst + row * dst_bytes_per_row;
        for (size_t x = 0; x < width; x++) {
            const uint8_t* src_pixel = src_row + x * src_pixel_bytes;
            uint8_t rgba[4];
            mglExpandInternalFormatToRGBA8(internal_format, src_pixel,
                                           (uint32_t)src_pixel_bytes, rgba);
            uint8_t* out = dst_row + x * 4u;
            out[0] = rgba[0];
            out[1] = rgba[1];
            out[2] = rgba[2];
            out[3] = rgba[3];
        }
    }

    *out_bytes_per_row = dst_bytes_per_row;
    *out_bytes_per_image = dst_bytes_per_image;
    return dst;
}

MGLRenderStencilDescriptorState
mglRenderDescribeStencilDescriptor(const MTL::StencilDescriptor *descriptor) {
    MGLRenderStencilDescriptorState state = {};
    if (!descriptor) return state;
    state.present = 1u;
    state.compare_function = static_cast<uint32_t>(descriptor->stencilCompareFunction());
    state.read_mask = descriptor->readMask();
    state.write_mask = descriptor->writeMask();
    state.stencil_failure_operation =
        static_cast<uint32_t>(descriptor->stencilFailureOperation());
    state.depth_failure_operation =
        static_cast<uint32_t>(descriptor->depthFailureOperation());
    state.depth_stencil_pass_operation =
        static_cast<uint32_t>(descriptor->depthStencilPassOperation());
    return state;
}

MTL::StencilDescriptor* mglRenderBuildStencilDescriptor(
    const MGLRenderStencilDescriptorState& state) {
    if (!state.present) return nullptr;
    MTL::StencilDescriptor* descriptor =
        MTL::StencilDescriptor::alloc()->init();
    if (!descriptor) return nullptr;
    descriptor->setStencilCompareFunction(
        static_cast<MTL::CompareFunction>(state.compare_function));
    descriptor->setReadMask(state.read_mask);
    descriptor->setWriteMask(state.write_mask);
    descriptor->setStencilFailureOperation(
        static_cast<MTL::StencilOperation>(
            state.stencil_failure_operation));
    descriptor->setDepthFailureOperation(
        static_cast<MTL::StencilOperation>(state.depth_failure_operation));
    descriptor->setDepthStencilPassOperation(
        static_cast<MTL::StencilOperation>(
            state.depth_stencil_pass_operation));
    return descriptor;
}

MTL::DepthStencilState* mglRenderCreateDepthStencilFromStateLocked(
    mgl::Renderer& renderer,
    const MGLRenderDepthStencilDescriptorState& state) {
    if (!renderer.device) return nullptr;
    MTL::DepthStencilDescriptor* descriptor =
        MTL::DepthStencilDescriptor::alloc()->init();
    if (!descriptor) return nullptr;
    descriptor->setDepthCompareFunction(
        static_cast<MTL::CompareFunction>(state.depth_compare_function));
    descriptor->setDepthWriteEnabled(state.depth_write_enabled != 0);
    MTL::StencilDescriptor* front =
        mglRenderBuildStencilDescriptor(state.front);
    MTL::StencilDescriptor* back =
        mglRenderBuildStencilDescriptor(state.back);
    if (state.front.present && !front) {
        descriptor->release();
        if (back) back->release();
        return nullptr;
    }
    if (state.back.present && !back) {
        descriptor->release();
        if (front) front->release();
        return nullptr;
    }
    descriptor->setFrontFaceStencil(front);
    descriptor->setBackFaceStencil(back);
    if (front) front->release();
    if (back) back->release();
    MTL::DepthStencilState* result =
        renderer.device->newDepthStencilState(descriptor);
    descriptor->release();
    return result;
}

int mglRenderCreateDepthStencilStateFromState(
    const MGLRenderDepthStencilDescriptorState* descriptor,
    void** depth_stencil_state_out) {
    if (depth_stencil_state_out) *depth_stencil_state_out = nullptr;
    if (!descriptor || !depth_stencil_state_out) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    MTL::DepthStencilState* state =
        mglRenderCreateDepthStencilFromStateLocked(renderer, *descriptor);
    if (!state) return -1;
    *depth_stencil_state_out = state;
    return 0;
}

int mglRenderCreateAuxFunctions(
    const unsigned char* bytes,
    size_t size,
    uint64_t asset_hash,
    const char* vertex_entry,
    const char* fragment_entry,
    void** vertex_out,
    void** fragment_out,
    char* err,
    size_t errcap) {
    if (vertex_out) *vertex_out = nullptr;
    if (fragment_out) *fragment_out = nullptr;
    if (!vertex_out) {
        if (err && errcap) snprintf(err, errcap, "bad args");
        return -1;
    }
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) {
        if (err && errcap) snprintf(err, errcap, "Metal-cpp renderer is not initialized");
        return -1;
    }
    MTL::Library* library = loadAuxLibraryLocked(
        renderer, bytes, size, asset_hash, err, errcap);
    if (!library) return -1;
    /* vertex_entry may be NULL for fragment-only blobs (e.g. stub FS
     * metallibs compiled at runtime). */
    MTL::Function* vertexFunction = nullptr;
    if (vertex_entry) {
        vertexFunction = newAuxEntryFunction(library, vertex_entry, err, errcap);
        if (!vertexFunction) return -1;
    }
    MTL::Function* fragmentFunction =
        newAuxEntryFunction(library, fragment_entry, err, errcap);
    if (fragment_entry && !fragmentFunction) {
        vertexFunction->release();
        if (err && errcap && !err[0]) {
            snprintf(err, errcap, "aux shader entry function '%s' not found",
                     fragment_entry);
        }
        return -1;
    }
    *vertex_out = vertexFunction;
    if (fragment_out) *fragment_out = fragmentFunction;
    return 0;
}
