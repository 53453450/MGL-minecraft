/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_metal.h"
#include "mgl_vertex_format.h"
#include "mgl_draw_issue.h"
#include "mgl_metal_ref.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_buffer.h"
#include "mgl_pso_format_class.h"
#include "mgl_render_pixel.h"
extern "C" {
#include "pixel_utils.h"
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
#include "glm_context_fwd.h"
#include "mgl_render_internal.h"
#include "mgl_frame_activity.h"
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
#include <deque>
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
#include "mgl_buffer_backend.h"

/* PERF7 CoW attribution: call site of the next snapshot (render thread). */
extern "C" int mglPerfSummaryEnabled(void);
extern "C" void mglPerfTallyBufferCow(unsigned name, const char* site,
                                      uint64_t bytes, int64_t size,
                                      unsigned target, unsigned usage,
                                      unsigned storage_flags,
                                      unsigned access_flags,
                                      unsigned attr_bits);
static const char* s_mglCowSite = "?";

static void mglTallyBufferCow(const Buffer* buffer, uint64_t bytes) {
    if (!buffer || !mglPerfSummaryEnabled()) return;
    unsigned attr = 0;
    if (buffer->mapped) attr |= 1u;
    if (mglBufferStorageIsPersistent(buffer->access_flags)) attr |= 2u;
    if (mglBufferMapIsCoherent(buffer->access_flags)) attr |= 4u;
    if (buffer->plain_uniform_slot) attr |= 8u;
    if (buffer->gpu_write_target) attr |= 16u;
    if (buffer->transient_batch_buffer) attr |= 32u;
    mglPerfTallyBufferCow(buffer->name, s_mglCowSite, bytes,
                          static_cast<int64_t>(buffer->size),
                          0u, 0u,
                          buffer->storage_flags, buffer->access_flags, attr);
}

int mglRenderBufferSubDataStorage(Buffer* buffer,
                                     size_t offset,
                                     size_t size,
                                     const void* bytes,
                                     char* err,
                                     size_t errcap) {
    if (err && errcap) err[0] = '\0';
    if (!buffer) {
        if (err && errcap) snprintf(err, errcap, "null buffer");
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }
    if (size == 0) return MGL_RENDER_BUFFER_OPERATION_HANDLED;
    if (!bytes) {
        if (err && errcap) snprintf(err, errcap, "null source bytes");
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }

    uint8_t* cpuBase = buffer->data.buffer_data >= 0x1000u
        ? reinterpret_cast<uint8_t*>(
              static_cast<uintptr_t>(buffer->data.buffer_data))
        : nullptr;
    if (!mglBufferMtl(buffer)) {
        int bindResult = mglRenderBindBufferStorage(buffer, err, errcap);
        if (bindResult == MGL_RENDER_BUFFER_NOT_APPLICABLE) {
            return MGL_RENDER_BUFFER_OPERATION_NOT_APPLICABLE;
        }
        if (bindResult != MGL_RENDER_BUFFER_BOUND) {
            return MGL_RENDER_BUFFER_OPERATION_ERROR;
        }
    }

    MTL::Buffer* metalBuffer =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    uint8_t* metalBase = static_cast<uint8_t*>(metalBuffer->contents());
    const size_t metalLength = static_cast<size_t>(metalBuffer->length());
    if (offset > metalLength || size > metalLength - offset) {
        if (err && errcap) {
            snprintf(err, errcap,
                     "range offset=%zu size=%zu exceeds Metal length=%zu",
                     offset, size, metalLength);
        }
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }
    if (!metalBase) {
        if (err && errcap) snprintf(err, errcap, "Metal buffer has no contents");
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }

    MTL::Buffer* bufferBeforeSnapshot = metalBuffer;
    const uint64_t encodeEpoch = mgl::currentGpuEncodeEpoch();
    const bool freshCowWritableInPlace =
        buffer->backend &&
        !buffer->pending_blit_write &&
        buffer->backend->cow_fresh_epoch == encodeEpoch &&
        encodeEpoch != 0u &&
        !mglBufferMapIsCoherent(buffer->access_flags);
    if (cpuBase && cpuBase != metalBase) {
        if (bytes != cpuBase + offset) {
            memmove(cpuBase + offset, bytes, size);
        }
        if (!freshCowWritableInPlace) {
            void* snapshotBuffer = nullptr;
            s_mglCowSite = "subdata";
            if (mglRenderSnapshotSharedDirtyBuffer(
                    buffer, &snapshotBuffer, err, errcap) != 0) {
                return MGL_RENDER_BUFFER_OPERATION_ERROR;
            }
            metalBuffer = static_cast<MTL::Buffer*>(snapshotBuffer);
            metalBase = metalBuffer
                ? static_cast<uint8_t*>(metalBuffer->contents())
                : nullptr;
            if (!metalBuffer || !metalBase) {
                if (err && errcap) snprintf(err, errcap, "snapshot has no contents");
                return MGL_RENDER_BUFFER_OPERATION_ERROR;
            }
            if (metalBuffer != bufferBeforeSnapshot &&
                !mglBufferMapIsCoherent(buffer->access_flags)) {
                /* Snapshot already holds the full up-to-date CPU shadow; clear
                 * dirty_bits + written range so the next draw flush does not
                 * CoW-clone the exact same buffer a second time. */
                mglBufferMarkSyncedToMetal(buffer);
                mglBufferBackendEnsure(buffer)->cow_fresh_epoch =
                    mgl::currentGpuEncodeEpoch();
            }
        } else {
            mglBufferMarkSyncedToMetal(buffer);
        }
    }

    if (metalBuffer == bufferBeforeSnapshot) {
        memcpy(metalBase + offset, bytes, size);
        mglRenderInvalidateIndexRangeCacheForMtlBuffer(metalBuffer);
    }
    return MGL_RENDER_BUFFER_OPERATION_HANDLED;
}

void mglRenderBufferSubData(GLMContext glm_ctx,
                               Buffer* buffer,
                               size_t offset,
                               size_t size,
                               const void* bytes) {
    char error[256] = {};
    int result = mglRenderBufferSubDataStorage(
        buffer, offset, size, bytes, error, sizeof(error));
    if (result == MGL_RENDER_BUFFER_OPERATION_HANDLED) return;
    fprintf(stderr,
            "MGL ERROR: Metal-cpp buffer subdata failed buffer=%u: %s\n",
            buffer ? (unsigned)buffer->name : 0u,
            error[0] ? error : "unknown error");
}

int mglRenderMapBufferStorage(Buffer* buffer,
                                 size_t offset,
                                 size_t size,
                                 unsigned int access,
                                 bool map,
                                 void** mapped_out,
                                 char* err,
                                 size_t errcap) {
    if (mapped_out) *mapped_out = nullptr;
    if (err && errcap) err[0] = '\0';
    if (!buffer || !mapped_out) {
        if (err && errcap) snprintf(err, errcap, "bad arguments");
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }

    if (!mglBufferMtl(buffer)) {
        int bindResult = mglRenderBindBufferStorage(buffer, err, errcap);
        if (bindResult == MGL_RENDER_BUFFER_NOT_APPLICABLE) {
            return MGL_RENDER_BUFFER_OPERATION_NOT_APPLICABLE;
        }
        if (bindResult != MGL_RENDER_BUFFER_BOUND) {
            return MGL_RENDER_BUFFER_OPERATION_ERROR;
        }
    }

    MTL::Buffer* metalBuffer =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    const size_t metalLength = static_cast<size_t>(metalBuffer->length());
    if (offset > metalLength) {
        if (err && errcap) {
            snprintf(err, errcap, "offset=%zu beyond Metal length=%zu",
                     offset, metalLength);
        }
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }
    const size_t safeLength = std::min(size, metalLength - offset);
    uint8_t* metalBase = static_cast<uint8_t*>(metalBuffer->contents());
    uint8_t* cpuBase = nullptr;
    if (buffer->data.buffer_data >= 0x1000u) {
        cpuBase = reinterpret_cast<uint8_t*>(
            static_cast<uintptr_t>(buffer->data.buffer_data));
    }

    if (map) {
        const bool reads = mglBufferAccessIsReadable(access);
        if (cpuBase) {
            uint8_t* cpuPointer = cpuBase + offset;
            if (reads && metalBase && metalBase != cpuBase && safeLength > 0 &&
                !buffer->cpu_shadow_pending) {
                memcpy(cpuPointer, metalBase + offset, safeLength);
            }
            *mapped_out = cpuPointer;
        } else {
            *mapped_out = metalBase ? metalBase + offset : nullptr;
        }
        return MGL_RENDER_BUFFER_OPERATION_HANDLED;
    }

    /* AUDIT-056: writable unmap must publish the CPU shadow before the next
     * GPU use.  Do not memcpy into the live Shared store here — that raced
     * in-flight vertex fetch on MC.  Mark dirty so SnapshotSharedDirtyBuffer
     * CoW's a fresh Metal buffer on the next encode. */
    const bool writes = mglBufferAccessIsWritable(access);
    if (writes && metalBuffer && (!cpuBase || metalBase == cpuBase) &&
        safeLength > 0) {
        mglRenderInvalidateIndexRangeCacheForMtlBuffer(metalBuffer);
    }
    if (writes && cpuBase && metalBase && metalBase != cpuBase &&
        safeLength > 0) {
        mglBufferSetDirtyBitsOf(buffer, DIRTY_BUFFER_DATA);
        if (buffer->written_min < 0 ||
            (size_t)buffer->written_min > offset) {
            buffer->written_min = (GLintptr)offset;
        }
        const GLintptr end = (GLintptr)(offset + safeLength);
        if (buffer->written_max < end) {
            buffer->written_max = end;
        }
        buffer->cpu_shadow_pending = 1;
    }
    return MGL_RENDER_BUFFER_OPERATION_HANDLED;
}

void* mglRenderMapUnmapBuffer(GLMContext glm_ctx,
                                 Buffer* buffer,
                                 size_t offset,
                                 size_t size,
                                 unsigned int access,
                                 bool map) {
    void* mapped = nullptr;
    char error[256] = {};
    int result = mglRenderMapBufferStorage(
        buffer, offset, size, access, map, &mapped, error, sizeof(error));
    if (result == MGL_RENDER_BUFFER_OPERATION_HANDLED) return mapped;
    fprintf(stderr,
            "MGL ERROR: Metal-cpp buffer map failed buffer=%u: %s\n",
            buffer ? (unsigned)buffer->name : 0u,
            error[0] ? error : "unknown error");
    return nullptr;
}

void mglRenderReadBackBuffer(GLMContext glm_ctx,
                                Buffer* buffer,
                                size_t offset,
                                size_t size) {
    (void)glm_ctx;
    if (!buffer || size == 0 || buffer->cpu_shadow_pending ||
        !mglBufferMtl(buffer)) {
        return;
    }
    MTL::Buffer* metalBuffer =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    if (metalBuffer->storageMode() != MTL::StorageModeShared) return;

    uint8_t* metalBase = static_cast<uint8_t*>(metalBuffer->contents());
    uint8_t* cpuBase = buffer->data.buffer_data >= 0x1000u
        ? reinterpret_cast<uint8_t*>(
              static_cast<uintptr_t>(buffer->data.buffer_data))
        : nullptr;
    if (!metalBase || !cpuBase || metalBase == cpuBase) return;

    const size_t metalLength = static_cast<size_t>(metalBuffer->length());
    if (offset >= metalLength) return;
    size_t safeLength = std::min(size, metalLength - offset);
    const size_t shadowLength = buffer->data.buffer_size;
    if (shadowLength > 0) {
        if (offset >= shadowLength) return;
        safeLength = std::min(safeLength, shadowLength - offset);
    }
    memcpy(cpuBase + offset, metalBase + offset, safeLength);
}

int mglRenderFlushBufferRangeStorage(Buffer* buffer,
                                         intptr_t offset,
                                         intptr_t length,
                                         char* err,
                                         size_t errcap) {
    if (err && errcap) err[0] = '\0';
    if (!buffer || offset < 0 || length < 0) {
        if (err && errcap) snprintf(err, errcap, "bad buffer or signed range");
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }
    if (length == 0) return MGL_RENDER_BUFFER_OPERATION_HANDLED;

    bool created = false;
    if (!mglBufferMtl(buffer)) {
        int bindResult = mglRenderBindBufferStorage(buffer, err, errcap);
        if (bindResult == MGL_RENDER_BUFFER_NOT_APPLICABLE) {
            return MGL_RENDER_BUFFER_OPERATION_NOT_APPLICABLE;
        }
        if (bindResult != MGL_RENDER_BUFFER_BOUND) {
            return MGL_RENDER_BUFFER_OPERATION_ERROR;
        }
        created = true;
    }

    MTL::Buffer* metalBuffer =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    const size_t safeOffset = static_cast<size_t>(offset);
    const size_t safeLength = static_cast<size_t>(length);
    const size_t metalLength = static_cast<size_t>(metalBuffer->length());
    if (safeOffset > metalLength || safeLength > metalLength - safeOffset) {
        if (err && errcap) {
            snprintf(err, errcap,
                     "range offset=%zu length=%zu exceeds Metal length=%zu",
                     safeOffset, safeLength, metalLength);
        }
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }

    if (!created) {
        void* snapshotBuffer = nullptr;
        if (mglRenderSnapshotSharedBufferRange(
                buffer, safeOffset, safeLength, &snapshotBuffer,
                err, errcap) != 0) {
            return MGL_RENDER_BUFFER_OPERATION_ERROR;
        }
        metalBuffer = static_cast<MTL::Buffer*>(snapshotBuffer);
    }
    return MGL_RENDER_BUFFER_OPERATION_HANDLED;
}

void mglRenderFlushBufferRange(GLMContext glm_ctx,
                                  Buffer* buffer,
                                  intptr_t offset,
                                  intptr_t length) {
    char error[256] = {};
    int result = mglRenderFlushBufferRangeStorage(
        buffer, offset, length, error, sizeof(error));
    if (result == MGL_RENDER_BUFFER_OPERATION_HANDLED) return;
    fprintf(stderr,
            "MGL ERROR: Metal-cpp buffer range flush failed buffer=%u: %s\n",
            buffer ? (unsigned)buffer->name : 0u,
            error[0] ? error : "unknown error");
}

int mglRenderGetBufferContents(void *buffer,
                                  void **contents_out,
                                  uint64_t *length_out) {
    if (contents_out) *contents_out = nullptr;
    if (length_out) *length_out = 0;
    MTL::Buffer *object = static_cast<MTL::Buffer *>(buffer);
    if (!object || !contents_out || !length_out) return -1;
    *contents_out = object->contents();
    *length_out = static_cast<uint64_t>(object->length());
    return *contents_out ? 0 : -1;
}

int mglRenderGetBufferInfo(const void *buffer,
                              MGLRenderBufferInfo *info_out) {
    if (info_out) *info_out = {};
    const MTL::Buffer *object = static_cast<const MTL::Buffer *>(buffer);
    if (!object || !info_out) return -1;
    info_out->length = static_cast<uint64_t>(object->length());
    return 0;
}

int mglRenderAddBufferDebugMarker(void *buffer,
                                     const char *marker,
                                     uint64_t location,
                                     uint64_t length) {
    MTL::Buffer *object = static_cast<MTL::Buffer *>(buffer);
    if (!object || !marker || location > object->length() ||
        length > object->length() - location) {
        return -1;
    }
    object->addDebugMarker(
        NS::String::string(marker, NS::UTF8StringEncoding),
        NS::Range(location, length));
    return 0;
}

extern "C"
int mglRenderFillDefaultTessFactorBuffer(
    void* dst, uint64_t dst_bytes,
    const float* outer_levels, const float* inner_levels,
    uint32_t patch_count) {
    const uint64_t stride = MGL_AIR_TESS_FACTOR_RECORD_BYTES;
    if (!dst || !outer_levels || !inner_levels || patch_count == 0u ||
        dst_bytes < (uint64_t)patch_count * stride) {
        return -1;
    }
    uint8_t* base = (uint8_t*)dst;
    for (uint32_t patch = 0u; patch < patch_count; patch++) {
        __fp16* halfs = (__fp16*)(base + (uint64_t)patch * stride);
        float* exact = (float*)(base + (uint64_t)patch * stride +
                                MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET);
        for (uint32_t i = 0u; i < 4u; i++) {
            halfs[i] = (__fp16)outer_levels[i];
            exact[i] = outer_levels[i];
        }
        for (uint32_t i = 0u; i < 2u; i++) {
            halfs[4u + i] = (__fp16)inner_levels[i];
            exact[4u + i] = inner_levels[i];
        }
    }
    return 0;
}

int mglRenderDefaultReadBufferIndex(uint32_t read_buffer, uint32_t *out) {
    uint32_t idx = 0u;
    const int known = mglDrawBufferDefaultSlot(read_buffer, &idx) ? 1 : 0;
    if (out) {
        *out = idx;
    }
    return known;
}

int mglRenderFBOReadBufferValid(uint32_t read_buffer, uint32_t max_color,
                                uint32_t max_attach) {
    if (mglDrawBufferIsNone(read_buffer)) {
        return 0;
    }
    uint32_t index = 0u;
    if (!mglDrawBufferColorAttachmentIndex(read_buffer, &index)) {
        return 0;
    }
    if (index >= max_color) {
        return 0;
    }
    if (index >= max_attach) {
        return 0;
    }
    return 1;
}

int mglRenderDefaultDrawBufferIndex(uint32_t draw_buffer, uint32_t *out) {
    uint32_t idx = 0u;
    if (mglDrawBufferDefaultSlot(draw_buffer, &idx)) {
        if (out) {
            *out = idx;
        }
        return 1;
    }
    uint32_t attach = 0u;
    const int known =
        (mglDrawBufferIsFrontAndBack(draw_buffer) ||
         (mglDrawBufferColorAttachmentIndex(draw_buffer, &attach) && attach == 0u) ||
         mglDrawBufferIsNone(draw_buffer))
            ? 1
            : 0;
    if (out) {
        *out = 0u;
    }
    return known;
}

uint32_t mglRenderEmptyDrawBuffer(void) {
    return mglDrawBufferNoneEnum();
}

uint32_t mglRenderDefaultFrontBuffer(void) {
    return mglDrawBufferFrontEnum();
}

int mglRenderShouldPresentDrawBuffer(uint32_t draw_buffer) {
    return !mglRenderDrawBufferIsNone(draw_buffer);
}

int mglRenderDrawBufferIsColorAttachment(uint32_t draw_buffer, uint32_t max,
                                         uint32_t *out_index) {
    uint32_t index = 0u;
    if (!mglDrawBufferColorAttachmentIndex(draw_buffer, &index)) {
        return 0;
    }
    if (index >= max || index >= MAX_COLOR_ATTACHMENTS) {
        return 0;
    }
    if (out_index) {
        *out_index = index;
    }
    return 1;
}

int mglRenderDrawBufferIsDefaultFBOCompat(uint32_t draw_buffer) {
    uint32_t idx = 0u;
    if (mglRenderDefaultReadBufferIndex(draw_buffer, &idx)) {
        return 1;
    }
    return mglDrawBufferIsFrontAndBack(draw_buffer) ? 1 : 0;
}

int mglRenderDefaultDrawBufferIsFront(uint32_t mgl_drawbuffer) {
    return mgl_drawbuffer == 0u /* _FRONT */ ? 1 : 0;
}

int mglRenderDefaultDrawBufferIsOffscreen(uint32_t mgl_drawbuffer,
                                          uint32_t max_draw_buffers) {
    return !mglRenderDefaultDrawBufferIsFront(mgl_drawbuffer) &&
                   mgl_drawbuffer < max_draw_buffers
               ? 1
               : 0;
}

int mglRenderBufferHasCPUDirty(uint32_t dirty_mask) {
    return (dirty_mask & (DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR)) ? 1 : 0;
}

int mglRenderBufferSlotInRange(int32_t slot, uint32_t max_slots) {
    return slot >= 0 && (uint32_t)slot < max_slots ? 1 : 0;
}




extern "C"
int mglRenderBufferShadowUploadRange(
    int gpu_write_target, int64_t written_min, int64_t written_max,
    uint64_t limit, uint64_t* out_offset, uint64_t* out_length) {
    if (!out_offset || !out_length) return -1;
    uint64_t offset = 0;
    uint64_t length = limit;
    if (gpu_write_target) {
        if (written_min < 0 || written_max <= written_min) {
            return -1;
        }
        const uint64_t min = (uint64_t)written_min;
        const uint64_t max = (uint64_t)written_max;
        offset = min < limit ? min : limit;
        const uint64_t clampedMax = max < limit ? max : limit;
        length = clampedMax - offset;
    }
    if (length == 0) {
        return -1;
    }
    *out_offset = offset;
    *out_length = length;
    return 0;
}

int mglRenderSetComputeBuffer(void* compute_encoder,
                                 void* buffer,
                                 uint64_t offset,
                                 uint32_t index) {
    MTL::ComputeCommandEncoder* encoder =
        static_cast<MTL::ComputeCommandEncoder*>(compute_encoder);
    if (!encoder) return -1;
    encoder->setBuffer(static_cast<MTL::Buffer*>(buffer),
                       static_cast<NS::UInteger>(offset), index);
    return 0;
}

void mglRenderMarkBufferCPUWrite(Buffer *buf, int64_t offset, int64_t size) {
    if (!buf) {
        return;
    }
    buf->ever_written = 1;
    buf->has_initialized_data = 1;
    buf->cpu_shadow_pending = 1;
    buf->gpu_write_target = 0;
    mglBufferSetDirtyBitsOf(buf, DIRTY_BUFFER_DATA);
    buf->last_init_source = kInitMapWrite;
    buf->last_write_offset = (GLintptr)offset;
    buf->last_write_size = (GLsizeiptr)size;
    if (size > 0 && offset >= 0) {
        const GLintptr write_end = (GLintptr)(offset + size);
        if (buf->written_min < 0 || (GLintptr)offset < buf->written_min) {
            buf->written_min = (GLintptr)offset;
        }
        if (buf->written_max < 0 || write_end > buf->written_max) {
            buf->written_max = write_end;
        }
    }
}

int mglRenderSetRenderBuffer(void* render_encoder,
                                void* buffer,
                                uint64_t offset,
                                uint32_t stage,
                                uint32_t index) {
    MTL::RenderCommandEncoder* encoder =
        static_cast<MTL::RenderCommandEncoder*>(render_encoder);
    if (!encoder || stage > MGL_RENDER_BINDING_STAGE_FRAGMENT) return -1;
    mgl::bumpGpuEncodeEpoch();
    MTL::Buffer* resource = static_cast<MTL::Buffer*>(buffer);
    if (stage == MGL_RENDER_BINDING_STAGE_VERTEX) {
        encoder->setVertexBuffer(resource, static_cast<NS::UInteger>(offset),
                                 index);
    } else {
        encoder->setFragmentBuffer(resource,
                                   static_cast<NS::UInteger>(offset), index);
    }
    return 0;
}

int mglRenderSetTessellationFactorBuffer(void* render_encoder,
                                            void* buffer,
                                            uint64_t offset,
                                            uint64_t instance_stride) {
    MTL::RenderCommandEncoder* encoder =
        static_cast<MTL::RenderCommandEncoder*>(render_encoder);
    MTL::Buffer* factors = static_cast<MTL::Buffer*>(buffer);
    if (!encoder || !factors) return -1;
    encoder->setTessellationFactorBuffer(
        factors, static_cast<NS::UInteger>(offset),
        static_cast<NS::UInteger>(instance_stride));
    return 0;
}

namespace mgl {
namespace {

constexpr size_t kSharedPoolMinShift = 8;   /* 256 B */
constexpr size_t kSharedPoolMaxShift = 21;  /* 2 MiB */
constexpr size_t kSharedPoolBucketCount =
    (kSharedPoolMaxShift - kSharedPoolMinShift) + 1;
constexpr size_t kSharedPoolCacheModes = 2; /* 0 = Default, 1 = WriteCombined */
constexpr uint64_t kSharedPoolMaxBytes = 128ull << 20;
constexpr size_t kSharedPoolMaxPerBucket = 8192;

struct PooledSharedBuffer {
    MTL::Buffer* buffer = nullptr;
    uint64_t retiredGeneration = 0;
};

/* Heap-allocated immortal pool state so __attribute__((destructor)) / atexit
 * GLMContext teardown can safely call mglRenderReleaseBufferBackend() even
 * after C++ static destructors have run.  mglRenderSharedBufferPoolShutdown()
 * drains all retained MTL::Buffers at renderer shutdown.
 * Lock order: never acquire renderer.mutex while holding pool.mutex. */
struct SharedBufferPoolState {
    std::mutex mutex;
    std::deque<PooledSharedBuffer>
        buckets[kSharedPoolCacheModes][kSharedPoolBucketCount];
    uint64_t bytes = 0;
    MTL::Device* device = nullptr;
};

inline SharedBufferPoolState& sharedBufferPool() {
    static SharedBufferPoolState* s_pool = new SharedBufferPoolState();
    return *s_pool;
}

inline bool sharedPoolBucketForAcquire(size_t minLength,
                                       size_t* bucketOut,
                                       size_t* bucketSizeOut) {
    if (minLength == 0 || minLength > (size_t{1} << kSharedPoolMaxShift)) {
        return false;
    }
    size_t shift = kSharedPoolMinShift;
    size_t size = size_t{1} << shift;
    while (size < minLength) {
        ++shift;
        size <<= 1;
    }
    *bucketOut = shift - kSharedPoolMinShift;
    *bucketSizeOut = size;
    return true;
}

inline bool sharedPoolBucketForExactLength(size_t length, size_t* bucketOut) {
    if (length < (size_t{1} << kSharedPoolMinShift) ||
        length > (size_t{1} << kSharedPoolMaxShift) ||
        (length & (length - 1u)) != 0u) {
        return false;
    }
    size_t shift = kSharedPoolMinShift;
    size_t size = size_t{1} << shift;
    while (size < length) {
        ++shift;
        size <<= 1;
    }
    *bucketOut = shift - kSharedPoolMinShift;
    return true;
}

void sharedPoolDrainLocked(SharedBufferPoolState& pool) {
    for (size_t m = 0; m < kSharedPoolCacheModes; ++m) {
        for (size_t b = 0; b < kSharedPoolBucketCount; ++b) {
            auto& q = pool.buckets[m][b];
            for (const PooledSharedBuffer& entry : q) {
                if (entry.buffer) {
                    mglMetalCountRelease(kMetalKindBuffer);
                    entry.buffer->release();
                }
            }
            q.clear();
        }
    }
    pool.bytes = 0;
}

} // namespace

MTL::Buffer* mglRenderSharedBufferPoolAcquire(MTL::Device* device,
                                              size_t minLength,
                                              MTL::ResourceOptions options) {
    if (!device) return nullptr;
    const uint64_t rawOpts = static_cast<uint64_t>(options);
    const uint64_t allowedMask =
        static_cast<uint64_t>(MTL::ResourceStorageModeShared |
                              MTL::ResourceCPUCacheModeWriteCombined);
    if ((rawOpts & ~allowedMask) != 0u) {
        return nullptr;
    }
    size_t bucket = 0;
    size_t bucketSize = 0;
    if (!sharedPoolBucketForAcquire(minLength, &bucket, &bucketSize)) {
        return nullptr;
    }
    const size_t modeIdx =
        (rawOpts & static_cast<uint64_t>(MTL::ResourceCPUCacheModeWriteCombined))
            ? 1u
            : 0u;
    const uint64_t completed =
        gBufferCompletedGeneration.load(std::memory_order_acquire);

    SharedBufferPoolState& pool = sharedBufferPool();
    MTL::Buffer* reused = nullptr;
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (pool.device != device) {
            sharedPoolDrainLocked(pool);
            pool.device = device;
        }
        auto& q = pool.buckets[modeIdx][bucket];
        if (!q.empty() && completed >= q.front().retiredGeneration) {
            reused = q.front().buffer;
            q.pop_front();
            pool.bytes -= static_cast<uint64_t>(bucketSize);
        }
    }
    if (reused) {
        mglRenderInvalidateIndexRangeCacheForMtlBuffer(reused);
        return reused;
    }

    MTL::Buffer* created =
        device->newBuffer(static_cast<NS::UInteger>(bucketSize), options);
    if (created) {
        mglMetalCountCreate(kMetalKindBuffer);
    }
    return created;
}

static bool sharedBufferPoolRecycleWithGen(MTL::Buffer* buffer, uint64_t retiredGen) {
    if (!buffer) return false;
    if (buffer->storageMode() != MTL::StorageModeShared) return false;
    const size_t length = static_cast<size_t>(buffer->length());
    size_t bucket = 0;
    if (!sharedPoolBucketForExactLength(length, &bucket)) {
        return false;
    }
    const size_t modeIdx =
        (buffer->cpuCacheMode() == MTL::CPUCacheModeWriteCombined) ? 1u : 0u;
    const uint64_t completed =
        gBufferCompletedGeneration.load(std::memory_order_acquire);

    mglRenderInvalidateIndexRangeCacheForMtlBuffer(buffer);
    SharedBufferPoolState& pool = sharedBufferPool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    if (!pool.device || buffer->device() != pool.device) {
        return false;
    }
    auto& q = pool.buckets[modeIdx][bucket];
    if (q.size() >= kSharedPoolMaxPerBucket) {
        if (completed >= q.front().retiredGeneration) {
            MTL::Buffer* victim = q.front().buffer;
            q.pop_front();
            pool.bytes -= static_cast<uint64_t>(length);
            mglMetalCountRelease(kMetalKindBuffer);
            victim->release();
        } else {
            return false;
        }
    }
    /* Evict oldest completed entry from largest non-empty bucket if over cap. */
    while (pool.bytes + static_cast<uint64_t>(length) > kSharedPoolMaxBytes) {
        bool evicted = false;
        for (size_t b = kSharedPoolBucketCount; b-- > 0 && !evicted;) {
            for (size_t m = 0; m < kSharedPoolCacheModes; ++m) {
                auto& cand = pool.buckets[m][b];
                if (!cand.empty() && completed >= cand.front().retiredGeneration) {
                    MTL::Buffer* victim = cand.front().buffer;
                    const uint64_t vlen = static_cast<uint64_t>(victim->length());
                    cand.pop_front();
                    pool.bytes -= vlen;
                    mglMetalCountRelease(kMetalKindBuffer);
                    victim->release();
                    evicted = true;
                    break;
                }
            }
        }
        if (!evicted) {
            return false;
        }
    }
    if (retiredGen == 0u) {
        q.push_front({buffer, 0u});
    } else {
        q.push_back({buffer, retiredGen});
        gBufferWindowTagged.store(true, std::memory_order_release);
    }
    pool.bytes += static_cast<uint64_t>(length);
    return true;
}

bool mglRenderSharedBufferPoolRecycleWithGen(MTL::Buffer* buffer,
                                             uint64_t retiredGen) {
    return sharedBufferPoolRecycleWithGen(buffer, retiredGen);
}

bool mglRenderSharedBufferPoolRecycle(MTL::Buffer* buffer) {
    return sharedBufferPoolRecycleWithGen(
        buffer, gBufferFrameGeneration.load(std::memory_order_acquire));
}

bool mglRenderSharedBufferPoolRecycleImmediate(MTL::Buffer* buffer) {
    return sharedBufferPoolRecycleWithGen(buffer, 0u);
}

void mglRenderSharedBufferPoolShutdown(void) {
    SharedBufferPoolState& pool = sharedBufferPool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    sharedPoolDrainLocked(pool);
    pool.device = nullptr;
}

} // namespace mgl

void mglRenderReleaseBufferMetalData(GLMContext glm_ctx, Buffer* buffer) {
    if (!buffer || !mglBufferMtl(buffer)) return;
    (void)glm_ctx;
    MGLBufferBackend* backend = mglBufferBackendEnsure(buffer);
    const bool oldOwnedByCowPool = mgl::retireBufferCowStore(backend);
    if (backend->mtl_data && !oldOwnedByCowPool && !backend->owns_cpu_storage) {
        auto* oldMtl = static_cast<MTL::Buffer*>(backend->mtl_data);
        if ((buffer->transient_batch_buffer || oldMtl->length() >= 4096u) &&
            mgl::mglRenderSharedBufferPoolRecycle(oldMtl)) {
            backend->mtl_data = nullptr;
        }
    }
    if (backend->resource_id != 0u) {
        if (!backend->resource_id_is_pooled) {
            mglRenderRetireResource(backend->resource_id);
        }
        backend->resource_id = 0u;
        backend->resource_id_is_pooled = 0u;
        backend->synced_epoch = 0u;
        backend->synced_mtl = nullptr;
        backend->synced_size = 0u;
    }
    if (backend->tbo_view_mtl) {
        mglSafeReleaseMetalObj(&backend->tbo_view_mtl);
    }
    backend->tbo_view_src_mtl = nullptr;
    backend->tbo_view_fmt = 0u;
    backend->tbo_view_off = 0u;
    backend->tbo_view_size = 0u;
    if (backend->mtl_data) {
        if (oldOwnedByCowPool) {
            /* Drop the borrowed retain; ~BufferCowPool() owns the counted release. */
            static_cast<NS::Object*>(backend->mtl_data)->release();
            backend->mtl_data = nullptr;
        } else {
            mgl::releaseBridgedObject(&backend->mtl_data);
        }
    }
    backend->mtl_last_use_generation = 0;
}

static void mglReleaseConvertedSlotLocked(mgl::Renderer& renderer,
                                          mgl::ConvertedVertexBufferEntry& entry,
                                          int slot,
                                          std::vector<uint32_t>& retiredRids);

struct StreamingConvertSliceKey {
    mgl::ConvertedVertexBufferKey planKey = {};
    uint64_t sourceHash = 0u;
    bool wantTight = false;

    bool operator==(const StreamingConvertSliceKey& o) const {
        return sourceHash == o.sourceHash &&
               wantTight == o.wantTight &&
               planKey.sourceName == o.planKey.sourceName &&
               planKey.kind == o.planKey.kind &&
               planKey.componentCount == o.planKey.componentCount &&
               planKey.sourceType == o.planKey.sourceType &&
               planKey.normalized == o.planKey.normalized &&
               planKey.destinationSigned == o.planKey.destinationSigned &&
               planKey.bindingOffset == o.planKey.bindingOffset &&
               planKey.relativeOffset == o.planKey.relativeOffset &&
               planKey.originalStride == o.planKey.originalStride &&
               planKey.convertedStride == o.planKey.convertedStride &&
               planKey.copyLength == o.planKey.copyLength;
    }
};

struct StreamingConvertSliceCache {
    static constexpr size_t kSets = 32u;
    static constexpr size_t kWays = 2u;

    struct Slot {
        bool valid = false;
        uint32_t runtimeEpoch = 0u;
        uint64_t cacheEpoch = 0u;
        uint64_t stamp = 0u;
        StreamingConvertSliceKey key{};
        uint32_t resId = 0u;
        uint32_t offset = 0u;
        uint32_t stride = 0u;
    };

    std::mutex mutex;
    Slot slots[kSets][kWays]{};
    uint64_t clock = 0u;

    static size_t setIndex(const StreamingConvertSliceKey& k) {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(k.planKey.sourceName);
        mix(k.sourceHash);
        mix((static_cast<uint64_t>(k.planKey.kind) << 32) |
            (static_cast<uint64_t>(k.planKey.componentCount) << 16) |
            (static_cast<uint64_t>(k.wantTight ? 1u : 0u)));
        mix(k.planKey.sourceType);
        mix(static_cast<uint64_t>(k.planKey.bindingOffset));
        mix(static_cast<uint64_t>(k.planKey.relativeOffset));
        mix(static_cast<uint64_t>(k.planKey.originalStride));
        mix(static_cast<uint64_t>(k.planKey.copyLength));
        return static_cast<size_t>((h ^ (h >> 33)) & (kSets - 1u));
    }

    bool lookup(const StreamingConvertSliceKey& key,
                uint64_t cacheEpoch,
                uint32_t runtimeEpoch,
                uint32_t* outResId,
                uint32_t* outOffset,
                uint32_t* outStride) {
        const size_t set = setIndex(key);
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t w = 0; w < kWays; ++w) {
            Slot& s = slots[set][w];
            if (s.valid &&
                s.cacheEpoch == cacheEpoch &&
                s.runtimeEpoch == runtimeEpoch &&
                s.key == key) {
                s.stamp = ++clock;
                *outResId = s.resId;
                *outOffset = s.offset;
                *outStride = s.stride;
                return true;
            }
        }
        return false;
    }

    void insert(const StreamingConvertSliceKey& key,
                uint64_t cacheEpoch,
                uint32_t runtimeEpoch,
                uint32_t resId,
                uint32_t offset,
                uint32_t stride) {
        const size_t set = setIndex(key);
        std::lock_guard<std::mutex> lock(mutex);
        size_t victim = 0u;
        uint64_t oldest = UINT64_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            Slot& s = slots[set][w];
            if (s.valid && s.key == key) {
                victim = w;
                break;
            }
            if (!s.valid || s.cacheEpoch != cacheEpoch ||
                s.runtimeEpoch != runtimeEpoch) {
                victim = w;
                break;
            }
            if (s.stamp < oldest) {
                oldest = s.stamp;
                victim = w;
            }
        }
        Slot& dst = slots[set][victim];
        dst.valid = true;
        dst.runtimeEpoch = runtimeEpoch;
        dst.cacheEpoch = cacheEpoch;
        dst.stamp = ++clock;
        dst.key = key;
        dst.resId = resId;
        dst.offset = offset;
        dst.stride = stride;
    }

    void invalidateBuffer(uint32_t bufferName) {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t set = 0; set < kSets; ++set) {
            for (size_t w = 0; w < kWays; ++w) {
                if (slots[set][w].valid &&
                    slots[set][w].key.planKey.sourceName == bufferName) {
                    slots[set][w].valid = false;
                }
            }
        }
    }
};

static StreamingConvertSliceCache& streamingConvertSliceCache() {
    static StreamingConvertSliceCache* instance = new StreamingConvertSliceCache();
    return *instance;
}

void mglRenderInvalidateConvertedVertexBuffersForName(uint32_t buffer_name) {
    if (buffer_name == 0u) return;
    std::vector<uint32_t> retiredRids;
    {
        mgl::Renderer& renderer = mgl::renderer();
        std::lock_guard<std::mutex> lock(renderer.mutex);
        if (!renderer.convertedVertexBuffers.empty()) {
            mgl::ConvertedVertexBufferKey lo = {};
            lo.sourceName = buffer_name;
            auto it = renderer.convertedVertexBuffers.lower_bound(lo);
            while (it != renderer.convertedVertexBuffers.end() &&
                   it->first.sourceName == buffer_name) {
                for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                    mglReleaseConvertedSlotLocked(renderer, it->second, i, retiredRids);
                }
                it = renderer.convertedVertexBuffers.erase(it);
            }
        }
    }
    streamingConvertSliceCache().invalidateBuffer(buffer_name);
    mglRenderInvalidateRepackVertexSlicesForName(buffer_name);
    for (uint32_t rid : retiredRids) {
        mglRenderRetireResource(rid);
    }
}

void mglRenderReleaseBufferBackend(Buffer* buffer) {
    if (!buffer || !buffer->backend) return;
    MGLBufferBackend* backend = buffer->backend;
    buffer->backend = nullptr;
    if (buffer->name != 0u) {
        mglRenderInvalidateConvertedVertexBuffersForName(buffer->name);
    }
    if (backend->resource_id != 0u) {
        if (!backend->resource_id_is_pooled) {
            mglRenderRetireResource(backend->resource_id);
        }
        backend->resource_id = 0u;
        backend->resource_id_is_pooled = 0u;
        backend->synced_epoch = 0u;
        backend->synced_mtl = nullptr;
        backend->synced_size = 0u;
    }
    if (backend->tbo_view_mtl) {
        mglSafeReleaseMetalObj(&backend->tbo_view_mtl);
    }
    backend->tbo_view_src_mtl = nullptr;
    backend->tbo_view_fmt = 0u;
    backend->tbo_view_off = 0u;
    backend->tbo_view_size = 0u;
    if (backend->mtl_data) {
        if (mgl::bufferCowPoolOwnsBuffer(backend, backend->mtl_data)) {
            /* Drop the borrowed retain; ~BufferCowPool() owns the counted release. */
            static_cast<NS::Object*>(backend->mtl_data)->release();
            backend->mtl_data = nullptr;
        } else {
            auto* oldMtl = static_cast<MTL::Buffer*>(backend->mtl_data);
            if (!backend->owns_cpu_storage &&
                (buffer->transient_batch_buffer || oldMtl->length() >= 4096u) &&
                mgl::mglRenderSharedBufferPoolRecycle(oldMtl)) {
                backend->mtl_data = nullptr;
            } else {
                mglSafeReleaseMetalObj(&backend->mtl_data);
            }
        }
    }
    delete static_cast<mgl::BufferCowPool*>(backend->cow_pool);
    free(backend);
}

extern "C" int mglRenderBufferOwnsCPUStorage(const Buffer* buffer) {
    return mglBufferBackendOwnsCPUStorage(buffer);
}

extern "C" void* mglRenderBufferAcquireCachedTboView(Buffer* buffer,
                                                     void* metal_buffer,
                                                     uint32_t mtl_pixel_format,
                                                     uint64_t offset,
                                                     uint64_t bytes_per_row) {
    if (!buffer || !buffer->backend || !metal_buffer) return nullptr;
    MGLBufferBackend* backend = buffer->backend;
    if (backend->tbo_view_mtl &&
        backend->tbo_view_src_mtl == metal_buffer &&
        backend->tbo_view_fmt == mtl_pixel_format &&
        backend->tbo_view_off == offset &&
        backend->tbo_view_size == bytes_per_row) {
        static_cast<MTL::Texture*>(backend->tbo_view_mtl)->retain();
        return backend->tbo_view_mtl;
    }
    return nullptr;
}

extern "C" void mglRenderBufferStoreCachedTboView(Buffer* buffer,
                                                  void* metal_buffer,
                                                  uint32_t mtl_pixel_format,
                                                  uint64_t offset,
                                                  uint64_t bytes_per_row,
                                                  void* view_texture) {
    if (!buffer || !metal_buffer || !view_texture) return;
    MGLBufferBackend* backend = mglBufferBackendEnsure(buffer);
    if (backend->tbo_view_mtl == view_texture) {
        backend->tbo_view_src_mtl = metal_buffer;
        backend->tbo_view_fmt = mtl_pixel_format;
        backend->tbo_view_off = offset;
        backend->tbo_view_size = bytes_per_row;
        return;
    }
    static_cast<MTL::Texture*>(view_texture)->retain();
    if (backend->tbo_view_mtl) {
        mglSafeReleaseMetalObj(&backend->tbo_view_mtl);
    }
    backend->tbo_view_mtl = view_texture;
    backend->tbo_view_src_mtl = metal_buffer;
    backend->tbo_view_fmt = mtl_pixel_format;
    backend->tbo_view_off = offset;
    backend->tbo_view_size = bytes_per_row;
}

extern "C" void* mglRenderBufferHandle(const Buffer* buffer) {
    return mglBufferMtl(buffer);
}

extern "C" uint32_t mglRenderBufferResourceId(const Buffer* buffer) {
    return (buffer && buffer->backend) ? buffer->backend->resource_id : 0u;
}

extern "C" uint32_t mglRenderBufferEnsureResourceId(Buffer* buffer) {
    if (!buffer) return 0u;
    if (buffer->size <= 0) {
        return (buffer->backend) ? buffer->backend->resource_id : 0u;
    }
    void* mtl = mglBufferMtl(buffer);
    if (!mtl) {
        char err[128] = {};
        if (mglRenderBindBufferStorage(buffer, err, sizeof(err)) !=
            MGL_RENDER_BUFFER_BOUND) {
            return 0u;
        }
        if (mglBufferMapIsCoherent(buffer->access_flags)) {
            mglBufferAssignDirtyBitsOf(buffer, DIRTY_BUFFER_DATA);
        } else {
            mglBufferMarkSyncedToMetal(buffer);
        }
        mtl = mglBufferMtl(buffer);
        if (!mtl) return 0u;
    } else if ((mglBufferDirtyBitsOf(buffer) & (DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR)) != 0u) {
        char err[128] = {};
        (void)mglRenderUpdateDirtyBuffer(buffer, err, sizeof(err));
        mtl = mglBufferMtl(buffer);
        if (!mtl) return 0u;
    }
    MGLBufferBackend* backend = mglBufferBackendEnsure(buffer);
    /* Any draw/op referencing this buffer ends the fresh-CoW in-place window
     * so a subsequent SubData rotates to a distinct CoW slot without racing
     * packets already queued in the async v2 ring. */
    backend->cow_fresh_epoch = 0u;
    const uint64_t sz = static_cast<uint64_t>(buffer->size);
    const uint32_t epoch = mglRenderRuntimeEpoch();
    if (backend->resource_id != 0u &&
        backend->synced_epoch == epoch &&
        backend->synced_mtl == mtl &&
        backend->synced_size == sz) {
        return backend->resource_id;
    }
    if (backend->resource_id != 0u && backend->resource_id_is_pooled) {
        backend->resource_id = 0u;
        backend->resource_id_is_pooled = 0u;
    }
    backend->resource_id = mglRenderSyncResource(
        backend->resource_id, MGL_RENDER_RES_BUFFER, mtl, sz,
        mglBufferStorageIsPersistent(buffer->storage_flags) ||
            mglBufferStorageIsClient(buffer->storage_flags));
    backend->resource_id_is_pooled = 0u;
    if (backend->resource_id != 0u) {
        backend->synced_epoch = mglRenderRuntimeEpoch();
        backend->synced_mtl = mtl;
        backend->synced_size = sz;
    } else {
        backend->synced_epoch = 0u;
        backend->synced_mtl = nullptr;
        backend->synced_size = 0u;
    }
    return backend->resource_id;
}

Buffer* mglRenderAcquirePackedStructBuffer(const void* data,
                                               size_t size,
                                               char* err,
                                               size_t errcap) {
    if (err && errcap) err[0] = '\0';
    if (!data || size == 0) {
        if (err && errcap) snprintf(err, errcap, "invalid packed struct data");
        return nullptr;
    }

    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) {
        if (err && errcap) snprintf(err, errcap, "renderer is not initialized");
        return nullptr;
    }

    const size_t paddedSize =
        std::max(size, mgl::kMinimumStageBindingSize);

    /* Must not exceed the stage-binding byte scratch (4096) so the uniform
     * constant inline plan binds these with set*Bytes instead of a buffer. */
    constexpr size_t kPackedStructInlineMax = 4096u;
    if (paddedSize <= kPackedStructInlineMax) {
        const size_t index = renderer.packedStructBufferIndex;
        Buffer*& slot = renderer.packedStructBuffers[index];
        if (!slot) {
            slot = mglBufferTransientCreate(0xF0000000u |
                                            static_cast<GLuint>(index));
        }
        void*& cpu = renderer.packedStructCpu[index];
        if (!cpu) {
            cpu = std::malloc(kPackedStructInlineMax);
        }
        if (!slot || !cpu) {
            if (err && errcap) {
                snprintf(err, errcap,
                         "packed struct CPU storage allocation failed");
            }
            return nullptr;
        }
        std::memcpy(cpu, data, size);
        if (paddedSize > size) {
            std::memset(static_cast<uint8_t*>(cpu) + size, 0,
                        paddedSize - size);
        }
        void* previousStore =
            mglBufferTransientAdopt(slot, nullptr, paddedSize);
        mgl::releaseBridgedObject(&previousStore);
        slot->data.buffer_data = reinterpret_cast<vm_address_t>(cpu);
        renderer.packedStructBufferIndex =
            (index + 1) % mgl::kPackedStructBufferCapacity;
        return slot;
    }

    MTL::Buffer* metalBuffer = renderer.device->newBuffer(
        static_cast<NS::UInteger>(paddedSize),
        MTL::ResourceStorageModeShared);
    if (!metalBuffer || !metalBuffer->contents()) {
        if (metalBuffer) metalBuffer->release();
        if (err && errcap) {
            snprintf(err, errcap,
                     "packed struct Metal buffer creation failed size=%zu",
                     paddedSize);
        }
        return nullptr;
    }
    std::memcpy(metalBuffer->contents(), data, size);
    if (paddedSize > size) {
        std::memset(static_cast<uint8_t*>(metalBuffer->contents()) + size,
                    0, paddedSize - size);
    }

    const size_t index = renderer.packedStructBufferIndex;
    Buffer*& slot = renderer.packedStructBuffers[index];
    if (!slot) {
        slot = mglBufferTransientCreate(0xF0000000u | static_cast<GLuint>(index));
        if (!slot) {
            metalBuffer->release();
            if (err && errcap) {
                snprintf(err, errcap,
                         "packed struct Buffer allocation failed");
            }
            return nullptr;
        }
    }

    void* previousStore = mglBufferTransientAdopt(slot, metalBuffer, paddedSize);
    mgl::releaseBridgedObject(&previousStore);
    mglMetalCountCreate(mgl::kMetalKindBuffer);

    renderer.packedStructBufferIndex =
        (index + 1) % mgl::kPackedStructBufferCapacity;
    return slot;
}

uint64_t mglRenderAdvanceBufferGeneration(void) {
    mgl::bumpGpuEncodeEpoch();
    return mgl::gBufferFrameGeneration.fetch_add(
               1, std::memory_order_acq_rel) + 1;
}

void mglRenderRecordBufferGenerationCompleted(uint64_t generation) {
    uint64_t completed =
        mgl::gBufferCompletedGeneration.load(std::memory_order_relaxed);
    while (generation > completed &&
           !mgl::gBufferCompletedGeneration.compare_exchange_weak(
               completed, generation, std::memory_order_release,
               std::memory_order_relaxed)) {
    }
}

uint64_t mglRenderCompletedBufferGeneration(void) {
    return mgl::gBufferCompletedGeneration.load(std::memory_order_acquire);
}

uint64_t mglRenderCurrentBufferGeneration(void) {
    return mgl::gBufferFrameGeneration.load(std::memory_order_acquire);
}

void mglRenderNoteBufferEncoded(Buffer* buffer) {
    if (!buffer || !mglBufferMtl(buffer)) return;
    /* The generation belongs to the command buffer that is accumulating right
     * now: the commit which submits it records exactly this value as completed,
     * and that commit is the only thing that mints the next one.  Tagging with
     * a frame-boundary counter could not pair the two -- draws encoded before
     * and after the boundary land in the same command buffer but would read two
     * different generations, and only one of them is ever recorded. */
    const uint64_t generation =
        mgl::gBufferFrameGeneration.load(std::memory_order_acquire);
    MGLBufferBackend* backend = mglBufferBackendEnsure(buffer);
    backend->mtl_last_use_generation = generation;
    backend->cow_fresh_epoch = 0u;
    mgl::gBufferWindowTagged.store(true, std::memory_order_release);

    mgl::BufferCowPool* pool = mgl::bufferCowPool(buffer, false);
    if (!pool) return;
    MTL::Buffer* current =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    for (mgl::BufferCowSlot& slot : pool->slots) {
        if (slot.buffer == current) {
            slot.lastUseGeneration = generation;
            return;
        }
    }
}

int mglRenderSnapshotSharedDirtyBuffer(Buffer* buffer,
                                          void** metal_buffer_out,
                                          char* err,
                                          size_t errcap) {
    if (metal_buffer_out) *metal_buffer_out = nullptr;
    if (err && errcap) err[0] = '\0';
    MTL::Device* device = mgl::renderer().device;
    if (!buffer || !metal_buffer_out || !device) {
        if (err && errcap) snprintf(err, errcap, "bad arguments or renderer");
        return -1;
    }

    MTL::Buffer* current =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    *metal_buffer_out = current;
    uint8_t* cpuData = buffer->data.buffer_data >= 0x1000u
        ? reinterpret_cast<uint8_t*>(
              static_cast<uintptr_t>(buffer->data.buffer_data))
        : nullptr;
    if (!current ||
        current->storageMode() != MTL::StorageModeShared || !cpuData ||
        mglBufferStorageIsClient(buffer->storage_flags) ||
        cpuData == current->contents()) {
        if (current) {
            mglRenderInvalidateIndexRangeCacheForMtlBuffer(current);
        }
        return 0;
    }

    const size_t metalLength = static_cast<size_t>(current->length());
    size_t snapshotLength = metalLength;
    if (buffer->data.buffer_size > 0) {
        snapshotLength = std::min(snapshotLength, buffer->data.buffer_size);
    }
    if (snapshotLength == 0) return 0;

    /* Indexed GPU-write targets (SSBO / atomic / XFB) share one Metal store
     * across VS and FS.  Cloning the CPU shadow per stage bind left the
     * fragment shader on a copy that never saw the vertex stores
     * (KHR-GL46.shader_storage_buffer_object.advanced-matrix). */
    if (buffer->gpu_write_target) {
        size_t uploadOffset = 0;
        size_t uploadLength = 0;
        if (cpuData && current->contents() &&
            mgl::bufferShadowUploadRange(
                buffer, snapshotLength, &uploadOffset, &uploadLength)) {
            memcpy(static_cast<uint8_t*>(current->contents()) + uploadOffset,
                   cpuData + uploadOffset, uploadLength);
            mglRenderInvalidateIndexRangeCacheForMtlBuffer(current);
        }
        buffer->written_min = -1;
        buffer->written_max = -1;
        *metal_buffer_out = current;
        return 0;
    }

    /* No idle in-place fold.  completedGen / mtl_last_use_generation can
     * claim the live Shared store is free while a prior CB still vertex-
     * fetches it (skip-matched binds do not re-stamp; other commits advance
     * completed).  MC sun/sky BufferData then memcpy's a half-updated quad
     * → stretched triangles.  Always CoW a fresh Metal store below. */

    MTL::ResourceOptions options = MTL::ResourceStorageModeShared;
    if (current->cpuCacheMode() == MTL::CPUCacheModeWriteCombined) {
        options = static_cast<MTL::ResourceOptions>(
            options | MTL::ResourceCPUCacheModeWriteCombined);
    }
    mgl::BufferCowSnapshot snapshot = mgl::takeBufferCowSnapshot(
        device, current, metalLength, options, buffer);
    if (!snapshot.buffer || !snapshot.buffer->contents() ||
        !current->contents()) {
        if (snapshot.buffer && !snapshot.poolOwnsReference) {
            snapshot.buffer->release();
        }
        if (err && errcap) snprintf(err, errcap, "snapshot allocation failed");
        return -1;
    }

    uint8_t* snapshotData =
        static_cast<uint8_t*>(snapshot.buffer->contents());
    uint64_t cowBytes = metalLength;
    if (buffer->gpu_write_target) {
        memcpy(snapshotData, current->contents(), metalLength);
        size_t uploadOffset = 0;
        size_t uploadLength = 0;
        if (mgl::bufferShadowUploadRange(
                buffer, snapshotLength, &uploadOffset, &uploadLength)) {
            memcpy(snapshotData + uploadOffset, cpuData + uploadOffset,
                   uploadLength);
        }
    } else if (buffer->transient_batch_buffer && cpuData && buffer->size > 0) {
        /* Transient stream-merge batch buffers live in pooled oversized Metal
         * allocations (e.g. 64 KB for a 24-byte draw). Only [0, buffer->size)
         * is read by the draw — skip copying current->contents() and skip
         * zeroing the unused tail (eliminates ~1.2 GB/30s of CoW memcpy). */
        const size_t liveLength =
            std::min(static_cast<size_t>(buffer->size), snapshotLength);
        memcpy(snapshotData, cpuData, liveLength);
        cowBytes = liveLength;
    } else {
        if (cpuData) {
            /* Non-gpu_write_target buffers always maintain an authoritative
             * cached CPU shadow in buffer_data. Copy only the live GL size
             * (plus <= 256 B alignment padding) instead of the page-rounded
             * Metal allocation to avoid redundant CoW memcpy/memset traffic. */
            const size_t liveLength = (buffer->size > 0)
                ? std::min(snapshotLength, static_cast<size_t>(buffer->size))
                : snapshotLength;
            memcpy(snapshotData, cpuData, liveLength);
            cowBytes = liveLength;
            const size_t padEnd = std::min(metalLength, (liveLength + 255u) & ~255u);
            if (padEnd > liveLength) {
                memset(snapshotData + liveLength, 0, padEnd - liveLength);
            }
        } else {
            memcpy(snapshotData, current->contents(), metalLength);
            if (snapshotLength < metalLength) {
                memset(snapshotData + snapshotLength, 0,
                       metalLength - snapshotLength);
            }
        }
    }

    mglRenderInvalidateIndexRangeCacheForMtlBuffer(snapshot.buffer);
    mgl::installBufferCowSnapshot(buffer, snapshot);
    mglRenderNoteBufferEncoded(buffer);
    mglRecordBufferCowSnapshot(cowBytes);
    mglTallyBufferCow(buffer, cowBytes);
    *metal_buffer_out = mglBufferMtl(buffer);
    return 0;
}

int mglRenderSnapshotSharedBufferRange(Buffer* buffer,
                                          size_t offset,
                                          size_t length,
                                          void** metal_buffer_out,
                                          char* err,
                                          size_t errcap) {
    if (metal_buffer_out) *metal_buffer_out = nullptr;
    if (err && errcap) err[0] = '\0';
    MTL::Device* device = mgl::renderer().device;
    if (!buffer || !metal_buffer_out || !device) {
        if (err && errcap) snprintf(err, errcap, "bad arguments or renderer");
        return -1;
    }

    MTL::Buffer* current =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    *metal_buffer_out = current;
    uint8_t* cpuData = buffer->data.buffer_data >= 0x1000u
        ? reinterpret_cast<uint8_t*>(
              static_cast<uintptr_t>(buffer->data.buffer_data))
        : nullptr;
    if (!current) return 0;
    const size_t metalLength = static_cast<size_t>(current->length());
    if (offset > metalLength || length > metalLength - offset) {
        if (err && errcap) {
            snprintf(err, errcap,
                     "range offset=%zu length=%zu exceeds Metal length=%zu",
                     offset, length, metalLength);
        }
        return -1;
    }
    if (current->storageMode() != MTL::StorageModeShared || !cpuData ||
        mglBufferStorageIsClient(buffer->storage_flags) ||
        cpuData == current->contents()) {
        mglRenderInvalidateIndexRangeCacheForMtlBuffer(current);
        return 0;
    }

    MTL::ResourceOptions options = MTL::ResourceStorageModeShared;
    if (current->cpuCacheMode() == MTL::CPUCacheModeWriteCombined) {
        options = static_cast<MTL::ResourceOptions>(
            options | MTL::ResourceCPUCacheModeWriteCombined);
    }
    mgl::BufferCowSnapshot snapshot = mgl::takeBufferCowSnapshot(
        device, current, metalLength, options, buffer);
    if (!snapshot.buffer || !snapshot.buffer->contents() ||
        !current->contents()) {
        if (snapshot.buffer && !snapshot.poolOwnsReference) {
            snapshot.buffer->release();
        }
        if (err && errcap) snprintf(err, errcap, "snapshot allocation failed");
        return -1;
    }

    memcpy(snapshot.buffer->contents(), current->contents(), metalLength);
    memcpy(static_cast<uint8_t*>(snapshot.buffer->contents()) + offset,
           cpuData + offset, length);
    mglRenderInvalidateIndexRangeCacheForMtlBuffer(snapshot.buffer);
    mgl::installBufferCowSnapshot(buffer, snapshot);
    mglRenderNoteBufferEncoded(buffer);
    mglRecordBufferCowSnapshot(metalLength);
    s_mglCowSite = "range";
    mglTallyBufferCow(buffer, metalLength);
    *metal_buffer_out = mglBufferMtl(buffer);
    return 0;
}

int mglRenderUpdateDirtyBuffer(Buffer* buffer,
                                  char* err,
                                  size_t errcap) {
    if (err && errcap) err[0] = '\0';
    if (!buffer) {
        if (err && errcap) snprintf(err, errcap, "null buffer");
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }

    bool freshlyBound = false;
    auto ensureMetalBuffer = [&]() -> int {
        if (mglBufferMtl(buffer)) {
            return MGL_RENDER_BUFFER_OPERATION_HANDLED;
        }
        const int bindResult =
            mglRenderBindBufferStorage(buffer, err, errcap);
        if (bindResult == MGL_RENDER_BUFFER_BOUND) {
            freshlyBound = (buffer->data.buffer_data != 0);
            return MGL_RENDER_BUFFER_OPERATION_HANDLED;
        }
        if (bindResult == MGL_RENDER_BUFFER_NOT_APPLICABLE) {
            return MGL_RENDER_BUFFER_OPERATION_NOT_APPLICABLE;
        }
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    };

    if (buffer->plain_uniform_slot && !mglBufferMtl(buffer) &&
        buffer->data.buffer_data && buffer->size > 0 &&
        buffer->size <= 4096) {
        mglBufferClearDirtyBitsOf(buffer,
                                  DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);
        return MGL_RENDER_BUFFER_OPERATION_HANDLED;
    }

    if (buffer->size < 4096) {
        if ((mglBufferDirtyBitsOf(buffer) & DIRTY_BUFFER_ADDR) &&
            !mglBufferMtl(buffer)) {
            const int result = ensureMetalBuffer();
            if (result != MGL_RENDER_BUFFER_OPERATION_HANDLED) {
                return result;
            }
        }

        if ((mglBufferDirtyBitsOf(buffer) & DIRTY_BUFFER_DATA) == 0) {
            mglBufferClearDirtyBitsOf(buffer, DIRTY_BUFFER_ADDR);
            return MGL_RENDER_BUFFER_OPERATION_HANDLED;
        }

        const int bindResult = ensureMetalBuffer();
        if (bindResult != MGL_RENDER_BUFFER_OPERATION_HANDLED) {
            return bindResult;
        }
        if (freshlyBound) {
            /* mglRenderBindBufferStorage just created and initialized the
             * Metal store from cpuData — skip redundant CoW + memmove. */
            mglBufferMarkAbsorbedByMetal(
                buffer, mglBufferMapIsCoherent(buffer->access_flags));
            return MGL_RENDER_BUFFER_OPERATION_HANDLED;
        }

        MTL::Buffer* metalBuffer =
            static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
        MTL::Buffer* bufferBeforeSnapshot = metalBuffer;
        void* snapshotBuffer = nullptr;
        s_mglCowSite = "upd_small";
        if (mglRenderSnapshotSharedDirtyBuffer(
                buffer, &snapshotBuffer, err, errcap) != 0) {
            return MGL_RENDER_BUFFER_OPERATION_ERROR;
        }
        metalBuffer = static_cast<MTL::Buffer*>(snapshotBuffer);
        if (!metalBuffer) {
            if (err && errcap) snprintf(err, errcap, "missing Metal buffer");
            return MGL_RENDER_BUFFER_OPERATION_ERROR;
        }

        const size_t metalLength = static_cast<size_t>(metalBuffer->length());
        size_t copyLength = buffer->size > 0
            ? std::min(static_cast<size_t>(buffer->size), metalLength)
            : 0;
        if (buffer->data.buffer_size > 0) {
            copyLength = std::min(copyLength, buffer->data.buffer_size);
        }
        uint8_t* cpuData = buffer->data.buffer_data >= 0x1000u
            ? reinterpret_cast<uint8_t*>(
                  static_cast<uintptr_t>(buffer->data.buffer_data))
            : nullptr;
        uint8_t* metalData =
            static_cast<uint8_t*>(metalBuffer->contents());

        if (metalBuffer == bufferBeforeSnapshot && cpuData && metalData &&
            copyLength > 0) {
            size_t uploadOffset = 0;
            size_t uploadLength = 0;
            if (mgl::bufferShadowUploadRange(
                    buffer, copyLength, &uploadOffset, &uploadLength)) {
                if (cpuData != metalData) {
                    memmove(metalData + uploadOffset,
                            cpuData + uploadOffset, uploadLength);
                    mglRenderInvalidateIndexRangeCacheForMtlBuffer(metalBuffer);
                }
            }
        }

        mglBufferMarkAbsorbedByMetal(
            buffer, mglBufferMapIsCoherent(buffer->access_flags));
        return MGL_RENDER_BUFFER_OPERATION_HANDLED;
    }

    if ((mglBufferDirtyBitsOf(buffer) & DIRTY_BUFFER_ADDR) != 0) {
        const int bindResult = ensureMetalBuffer();
        if (bindResult != MGL_RENDER_BUFFER_OPERATION_HANDLED) {
            return bindResult;
        }
        if ((mglBufferDirtyBitsOf(buffer) & DIRTY_BUFFER_DATA) == 0) {
            mglBufferClearDirtyBitsOf(buffer, DIRTY_BUFFER_ADDR);
            return MGL_RENDER_BUFFER_OPERATION_HANDLED;
        }
    }

    if ((mglBufferDirtyBitsOf(buffer) & DIRTY_BUFFER_DATA) == 0) {
        if (err && errcap) {
            snprintf(err, errcap,
                     "buffer %u has no dirty CPU or Metal backing",
                     static_cast<unsigned>(buffer->name));
        }
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }

    const int bindResult = ensureMetalBuffer();
    if (bindResult != MGL_RENDER_BUFFER_OPERATION_HANDLED) {
        return bindResult;
    }
    if (freshlyBound) {
        const bool coherentMapped =
            mglBufferMapIsCoherent(buffer->access_flags);
        if (coherentMapped) {
            mglBufferAssignDirtyBitsOf(buffer, DIRTY_BUFFER_DATA);
        } else {
            mglBufferMarkSyncedToMetal(buffer);
        }
        return MGL_RENDER_BUFFER_OPERATION_HANDLED;
    }
    MTL::Buffer* bufferBeforeSnapshot =
        static_cast<MTL::Buffer*>(mglBufferMtl(buffer));
    void* snapshotBuffer = nullptr;
    s_mglCowSite = "upd_large";
    if (mglRenderSnapshotSharedDirtyBuffer(
            buffer, &snapshotBuffer, err, errcap) != 0) {
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }
    MTL::Buffer* metalBuffer = static_cast<MTL::Buffer*>(snapshotBuffer);
    if (!metalBuffer) {
        if (err && errcap) snprintf(err, errcap, "missing Metal buffer");
        return MGL_RENDER_BUFFER_OPERATION_ERROR;
    }

    const size_t metalLength = static_cast<size_t>(metalBuffer->length());
    const bool coherentMapped =
        mglBufferMapIsCoherent(buffer->access_flags);
    if (coherentMapped) {
        size_t modifyOffset = 0;
        size_t modifyLength = metalLength;
        if (buffer->mapped_length > 0 && buffer->mapped_offset >= 0 &&
            static_cast<size_t>(buffer->mapped_offset) < metalLength) {
            modifyOffset = static_cast<size_t>(buffer->mapped_offset);
            modifyLength = std::min(
                static_cast<size_t>(buffer->mapped_length),
                metalLength - modifyOffset);
        }
        (void)modifyOffset;
        (void)modifyLength;
        mglRenderInvalidateIndexRangeCacheForMtlBuffer(metalBuffer);
        mglBufferAssignDirtyBitsOf(buffer, DIRTY_BUFFER_DATA);
    } else {
        size_t modifyLength = metalLength;
        if (buffer->data.buffer_size > 0) {
            modifyLength = std::min(modifyLength, buffer->data.buffer_size);
        }
        if (buffer->transient_batch_buffer && buffer->size > 0) {
            modifyLength = std::min(modifyLength, static_cast<size_t>(buffer->size));
        }
        uint8_t* cpuData = buffer->data.buffer_data >= 0x1000u
            ? reinterpret_cast<uint8_t*>(
                  static_cast<uintptr_t>(buffer->data.buffer_data))
            : nullptr;
        uint8_t* metalData =
            static_cast<uint8_t*>(metalBuffer->contents());
        /* Only upload in-place when CoW did NOT replace the Metal store;
         * mglRenderSnapshotSharedDirtyBuffer already populated the new
         * snapshot (matching the < 4096 path above). */
        if (metalBuffer == bufferBeforeSnapshot && cpuData && metalData &&
            cpuData != metalData && modifyLength > 0) {
            size_t uploadOffset = 0;
            size_t uploadLength = 0;
            if (mgl::bufferShadowUploadRange(
                    buffer, modifyLength, &uploadOffset, &uploadLength)) {
                memmove(metalData + uploadOffset, cpuData + uploadOffset,
                        uploadLength);
                mglRenderInvalidateIndexRangeCacheForMtlBuffer(metalBuffer);
            }
        }
        mglBufferMarkSyncedToMetal(buffer);
    }
    return MGL_RENDER_BUFFER_OPERATION_HANDLED;
}

static float mglSnormBitsToFloat(int32_t c, int nbits)
{
    const int32_t maxp = (1 << (nbits - 1)) - 1;
    if (c < -maxp) {
        return -1.0f;
    }
    return static_cast<float>(c) / static_cast<float>(maxp);
}

static void mglUnpackPacked1010102ToFloat(uint32_t packed, uint32_t sourceType,
                                          uint32_t normalized, uint32_t bgra,
                                          float values[4])
{
    uint32_t ur;
    uint32_t ug;
    uint32_t ub;
    uint32_t ua;
    if (mglVertexTypeIs1010102(sourceType)) {
        ur = (packed >> 22) & 0x3ffu;
        ug = (packed >> 12) & 0x3ffu;
        ub = (packed >> 2) & 0x3ffu;
        ua = packed & 0x3u;
    } else {
        ur = packed & 0x3ffu;
        ug = (packed >> 10) & 0x3ffu;
        ub = (packed >> 20) & 0x3ffu;
        ua = (packed >> 30) & 0x3u;
    }
    if (mglVertexTypeIs1010102Signed(sourceType)) {
        const int32_t r = static_cast<int32_t>(ur << 22) >> 22;
        const int32_t g = static_cast<int32_t>(ug << 22) >> 22;
        const int32_t b = static_cast<int32_t>(ub << 22) >> 22;
        const int32_t a = static_cast<int32_t>(ua << 30) >> 30;
        if (normalized) {
            values[0] = mglSnormBitsToFloat(r, 10);
            values[1] = mglSnormBitsToFloat(g, 10);
            values[2] = mglSnormBitsToFloat(b, 10);
            values[3] = mglSnormBitsToFloat(a, 2);
        } else {
            values[0] = static_cast<float>(r);
            values[1] = static_cast<float>(g);
            values[2] = static_cast<float>(b);
            values[3] = static_cast<float>(a);
        }
    } else if (normalized) {
        values[0] = static_cast<float>(ur) / 1023.0f;
        values[1] = static_cast<float>(ug) / 1023.0f;
        values[2] = static_cast<float>(ub) / 1023.0f;
        values[3] = static_cast<float>(ua) / 3.0f;
    } else {
        values[0] = static_cast<float>(ur);
        values[1] = static_cast<float>(ug);
        values[2] = static_cast<float>(ub);
        values[3] = static_cast<float>(ua);
    }
    if (bgra) {
        const float tmp = values[0];
        values[0] = values[2];
        values[2] = tmp;
    }
}

/* Caller must hold renderer.mutex.  Takes ownership of b (+0 → release).
 * Shared freelist recycle is disabled: completing-generation idle is not a
 * strong enough fence against GPU vertex fetch on MC (residual sun flash). */
static void mglConvertedFreelistPut(mgl::Renderer& renderer, MTL::Buffer* b)
{
    (void)renderer;
    if (b) b->release();
}

static void mglReleaseConvertedSlotLocked(mgl::Renderer& renderer,
                                          mgl::ConvertedVertexBufferEntry& entry,
                                          int slot,
                                          std::vector<uint32_t>& retiredRids)
{
    if (entry.buffers[slot]) {
        mglConvertedFreelistPut(renderer, entry.buffers[slot]);
        entry.buffers[slot] = nullptr;
    }
    entry.hashes[slot] = 0u;
    entry.lastUseGeneration[slot] = 0u;
    if (entry.resourceIds[slot] != 0u) {
        retiredRids.push_back(entry.resourceIds[slot]);
        entry.resourceIds[slot] = 0u;
        entry.resourceEpochs[slot] = 0u;
    }
    if (entry.tightBuffers[slot]) {
        mglConvertedFreelistPut(renderer, entry.tightBuffers[slot]);
        entry.tightBuffers[slot] = nullptr;
    }
    if (entry.tightResourceIds[slot] != 0u) {
        retiredRids.push_back(entry.tightResourceIds[slot]);
        entry.tightResourceIds[slot] = 0u;
        entry.tightResourceEpochs[slot] = 0u;
    }
}

struct ConvertedVertexPlan {
    const uint8_t* sourceBase = nullptr;
    size_t bindingOffset = 0;
    size_t relativeOffset = 0;
    uint32_t kind = 0;
    uint32_t componentCount = 0;
    size_t sourceComponentSize = 0;
    size_t originalStride = 0;
    size_t convertedStride = 0;
    size_t copyLength = 0;
    size_t vertexCount = 0;
    size_t convertedLength = 0;
    uint64_t sourceHash = 0;
    bool preservesVertexBytes = false;
    bool canTightRepack = false;
    size_t tightElemBytes = 0;
    size_t tightLength = 0;
    mgl::ConvertedVertexBufferKey key = {};
};

static bool mglPrepareConvertedVertexPlan(
    Buffer* sourceBuffer,
    const MGLRenderVertexConversion* conversion,
    ConvertedVertexPlan* planOut,
    char* err,
    size_t errcap)
{
    if (err && errcap) err[0] = '\0';
    if (!sourceBuffer || !conversion || !planOut) {
        if (err && errcap) snprintf(err, errcap, "bad arguments");
        return false;
    }
    if (conversion->kind > MGL_RENDER_VERTEX_INTEGER_TO_32) {
        if (err && errcap) {
            snprintf(err, errcap, "unknown conversion kind=%u",
                     conversion->kind);
        }
        return false;
    }
    if (conversion->binding_offset < 0 ||
        conversion->relative_offset < 0) {
        if (err && errcap) snprintf(err, errcap, "negative vertex offset");
        return false;
    }

    const uint8_t* sourceBytes = nullptr;
    size_t sourceSize = 0;
    if (!mgl::vertexConversionSource(
            sourceBuffer, &sourceBytes, &sourceSize) ||
        !sourceBytes || sourceSize == 0) {
        if (err && errcap) snprintf(err, errcap, "missing source bytes");
        return false;
    }
    const size_t bindingOffset =
        static_cast<size_t>(conversion->binding_offset);
    const size_t relativeOffset =
        static_cast<size_t>(conversion->relative_offset);
    if (bindingOffset >= sourceSize) {
        if (err && errcap) {
            snprintf(err, errcap,
                     "binding offset=%zu exceeds source size=%zu",
                     bindingOffset, sourceSize);
        }
        return false;
    }

    const uint32_t kind = conversion->kind;
    uint32_t componentCount = conversion->component_count;
    size_t sourceComponentSize = 0;
    size_t defaultStride = 0;
    size_t minimumConvertedStride = 0;
    switch (kind) {
        case MGL_RENDER_VERTEX_DOUBLE_TO_FLOAT:
            if (componentCount == 0 || componentCount > 4) {
                if (err && errcap) snprintf(err, errcap, "invalid component count=%u", conversion->component_count);
                return false;
            }
            sourceComponentSize = sizeof(double);
            defaultStride = componentCount * sizeof(double);
            minimumConvertedStride = componentCount * sizeof(float);
            break;
        case MGL_RENDER_VERTEX_INT_TO_FLOAT:
            if (componentCount == 0 || componentCount > 4) {
                if (err && errcap) snprintf(err, errcap, "invalid component count=%u", conversion->component_count);
                return false;
            }
            if (mglVertexFetchKindForGLType(conversion->source_type) !=
                    MGL_VFETCH_KIND_S32 &&
                mglVertexFetchKindForGLType(conversion->source_type) !=
                    MGL_VFETCH_KIND_U32) {
                if (err && errcap) snprintf(err, errcap, "invalid int source type");
                return false;
            }
            sourceComponentSize = sizeof(uint32_t);
            defaultStride = componentCount * sizeof(uint32_t);
            minimumConvertedStride = 0;
            break;
        case MGL_RENDER_VERTEX_FIXED_TO_FLOAT:
            if (componentCount == 0 || componentCount > 4) {
                if (err && errcap) snprintf(err, errcap, "invalid component count=%u", conversion->component_count);
                return false;
            }
            sourceComponentSize = sizeof(int32_t);
            defaultStride = componentCount * sizeof(int32_t);
            minimumConvertedStride = componentCount * sizeof(float);
            break;
        case MGL_RENDER_VERTEX_PACKED_1010102_TO_FLOAT:
            componentCount = 4;
            sourceComponentSize = sizeof(uint32_t);
            defaultStride = sizeof(uint32_t);
            minimumConvertedStride = 4u * sizeof(float);
            break;
        case MGL_RENDER_VERTEX_PACKED_10F11F11F_TO_FLOAT:
            componentCount = 3;
            sourceComponentSize = sizeof(uint32_t);
            defaultStride = sizeof(uint32_t);
            minimumConvertedStride = 3u * sizeof(float);
            break;
        case MGL_RENDER_VERTEX_INTEGER_TO_32:
            if (componentCount == 0 || componentCount > 4) {
                if (err && errcap) snprintf(err, errcap, "invalid component count=%u", conversion->component_count);
                return false;
            }
            sourceComponentSize =
                mgl::vertexComponentSize(conversion->source_type);
            if (sourceComponentSize == 0 || sourceComponentSize > 4) {
                if (err && errcap) {
                    snprintf(err, errcap, "invalid integer source type");
                }
                return false;
            }
            defaultStride = componentCount * sourceComponentSize;
            minimumConvertedStride = componentCount * sizeof(uint32_t);
            break;
        default:
            return false;
    }

    if (conversion->stride >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        if (err && errcap) snprintf(err, errcap, "vertex stride overflow");
        return false;
    }
    const size_t originalStride = conversion->stride > 0
        ? static_cast<size_t>(conversion->stride)
        : defaultStride;
    if (originalStride == 0) {
        if (err && errcap) snprintf(err, errcap, "zero vertex stride");
        return false;
    }

    size_t convertedStrideBase = originalStride;
    if (kind == MGL_RENDER_VERTEX_INTEGER_TO_32 ||
        kind == MGL_RENDER_VERTEX_PACKED_1010102_TO_FLOAT ||
        kind == MGL_RENDER_VERTEX_PACKED_10F11F11F_TO_FLOAT) {
        convertedStrideBase = minimumConvertedStride;
    } else if (minimumConvertedStride > convertedStrideBase) {
        convertedStrideBase = minimumConvertedStride;
    }
    /* Keep source relativeoffset; grow pitch so floatN fits (PSO mirrors). */
    if ((kind == MGL_RENDER_VERTEX_DOUBLE_TO_FLOAT ||
         kind == MGL_RENDER_VERTEX_FIXED_TO_FLOAT) &&
        relativeOffset <= std::numeric_limits<size_t>::max() -
                              minimumConvertedStride) {
        const size_t need = relativeOffset + minimumConvertedStride;
        if (need > convertedStrideBase)
            convertedStrideBase = need;
    }
    size_t convertedStride = 0;
    if (!mgl::alignVertexStride(convertedStrideBase, &convertedStride)) {
        if (err && errcap) snprintf(err, errcap, "converted stride overflow");
        return false;
    }

    const size_t copyLength = sourceSize - bindingOffset;
    const size_t vertexCount =
        copyLength / originalStride +
        ((copyLength % originalStride) != 0 ? 1u : 0u);
    if (vertexCount == 0 ||
        vertexCount > std::numeric_limits<size_t>::max() /
                          convertedStride) {
        if (err && errcap) snprintf(err, errcap, "converted size overflow");
        return false;
    }
    const size_t convertedLength = vertexCount * convertedStride;
    const uint8_t* sourceBase = sourceBytes + bindingOffset;
    const bool versionEligible =
        sourceBuffer->data.buffer_data != 0 &&
        mglRenderBufferOwnsCPUStorage(sourceBuffer) == 0 &&
        !(mglBufferStorageIsPersistent(sourceBuffer->storage_flags) &&
          sourceBuffer->mapped) &&
        !sourceBuffer->gpu_write_target;
    uint64_t sourceHash = 0;
    if (versionEligible) {
        sourceHash = sourceBuffer->content_version;
    } else {
        sourceHash = mgl::hashVertexBytes(sourceBase, copyLength);
    }

    ConvertedVertexPlan plan = {};
    plan.sourceBase = sourceBase;
    plan.bindingOffset = bindingOffset;
    plan.relativeOffset = relativeOffset;
    plan.kind = kind;
    plan.componentCount = componentCount;
    plan.sourceComponentSize = sourceComponentSize;
    plan.originalStride = originalStride;
    plan.convertedStride = convertedStride;
    plan.copyLength = copyLength;
    plan.vertexCount = vertexCount;
    plan.convertedLength = convertedLength;
    plan.sourceHash = sourceHash;
    plan.preservesVertexBytes =
        kind == MGL_RENDER_VERTEX_DOUBLE_TO_FLOAT ||
        kind == MGL_RENDER_VERTEX_INT_TO_FLOAT ||
        kind == MGL_RENDER_VERTEX_FIXED_TO_FLOAT;
    plan.tightElemBytes = static_cast<size_t>(componentCount) * sizeof(float);
    plan.canTightRepack =
        plan.preservesVertexBytes &&
        plan.tightElemBytes > 0u &&
        relativeOffset <= convertedStride &&
        plan.tightElemBytes <= convertedStride - relativeOffset &&
        vertexCount <= std::numeric_limits<size_t>::max() / plan.tightElemBytes;
    plan.tightLength = plan.canTightRepack ? (vertexCount * plan.tightElemBytes) : 0u;

    plan.key.copyLength = copyLength;
    plan.key.originalStride = originalStride;
    plan.key.convertedStride = convertedStride;
    plan.key.bindingOffset = conversion->binding_offset;
    plan.key.relativeOffset = conversion->relative_offset;
    plan.key.sourceName = sourceBuffer->name;
    plan.key.kind = kind;
    plan.key.componentCount = componentCount;
    plan.key.sourceType = conversion->source_type;
    plan.key.normalized = conversion->normalized;
    plan.key.destinationSigned = conversion->destination_signed;
    *planOut = plan;
    return true;
}

static void mglWriteConvertedVertexData(
    const ConvertedVertexPlan& plan,
    const MGLRenderVertexConversion* conversion,
    bool tightOutput,
    uint8_t* convertedData,
    bool dstAlreadyZeroed) {
    const uint8_t* sourceBase = plan.sourceBase;
    const size_t relativeOffset = plan.relativeOffset;
    const uint32_t kind = plan.kind;
    const uint32_t componentCount = plan.componentCount;
    const size_t sourceComponentSize = plan.sourceComponentSize;
    const size_t originalStride = plan.originalStride;
    const size_t convertedStride = plan.convertedStride;
    const size_t copyLength = plan.copyLength;
    const size_t vertexCount = plan.vertexCount;
    const bool preservesVertexBytes = plan.preservesVertexBytes;
    const bool copySourceBytes = preservesVertexBytes && !tightOutput;
    const size_t outStride =
        (tightOutput && preservesVertexBytes) ? plan.tightElemBytes : convertedStride;
    const size_t dstAttribOffset = tightOutput ? 0u : relativeOffset;

    for (size_t vertex = 0; vertex < vertexCount; ++vertex) {
        const size_t sourceOffset = vertex * originalStride;
        const size_t destinationOffset = vertex * outStride;
        const size_t remaining = sourceOffset < copyLength
            ? copyLength - sourceOffset
            : 0;
        const size_t copyBytes = std::min(originalStride, remaining);
        if (copySourceBytes && copyBytes > 0) {
            memcpy(convertedData + destinationOffset,
                   sourceBase + sourceOffset, copyBytes);
        }

        if (kind == MGL_RENDER_VERTEX_DOUBLE_TO_FLOAT ||
            kind == MGL_RENDER_VERTEX_INT_TO_FLOAT ||
            kind == MGL_RENDER_VERTEX_FIXED_TO_FLOAT) {
            const size_t inputBytes =
                componentCount * sourceComponentSize;
            const size_t outputBytes = componentCount * sizeof(float);
            /* GL stride is the pitch between vertex bases, not a clamp on
             * attribute extent: relativeoffset+sizeof(attrib) may reach
             * past the next base (CTS VAB inputL binds stride 16 with a
             * 3×double at relativeoffset 8).  Bound the source read by
             * the remaining buffer, not by originalStride. */
            const size_t srcAbs = sourceOffset + relativeOffset;
            if (srcAbs > copyLength ||
                inputBytes > copyLength - srcAbs ||
                dstAttribOffset > outStride ||
                outputBytes > outStride - dstAttribOffset) {
                if (tightOutput && !dstAlreadyZeroed) {
                    std::memset(convertedData + destinationOffset, 0, outStride);
                }
                continue;
            }
            float values[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            for (uint32_t component = 0;
                 component < componentCount; ++component) {
                const uint8_t* componentBytes =
                    sourceBase + sourceOffset + relativeOffset +
                    component * sourceComponentSize;
                if (kind == MGL_RENDER_VERTEX_DOUBLE_TO_FLOAT) {
                    double value = 0.0;
                    memcpy(&value, componentBytes, sizeof(value));
                    values[component] = static_cast<float>(value);
                } else if (kind == MGL_RENDER_VERTEX_FIXED_TO_FLOAT) {
                    int32_t value = 0;
                    memcpy(&value, componentBytes, sizeof(value));
                    values[component] = static_cast<float>(
                        static_cast<double>(value) / 65536.0);
                } else if (mglVertexFetchKindForGLType(conversion->source_type) == MGL_VFETCH_KIND_S32) {
                    int32_t value = 0;
                    memcpy(&value, componentBytes, sizeof(value));
                    if (conversion->normalized) {
                        double normalized =
                            static_cast<double>(value) / 2147483647.0;
                        if (normalized < -1.0) normalized = -1.0;
                        values[component] = static_cast<float>(normalized);
                    } else {
                        values[component] = static_cast<float>(value);
                    }
                } else {
                    uint32_t value = 0;
                    memcpy(&value, componentBytes, sizeof(value));
                    values[component] = conversion->normalized
                        ? static_cast<float>(
                              static_cast<double>(value) / 4294967295.0)
                        : static_cast<float>(value);
                }
            }
            memcpy(convertedData + destinationOffset + dstAttribOffset,
                   values, outputBytes);
            if (tightOutput && !dstAlreadyZeroed &&
                outStride > dstAttribOffset + outputBytes) {
                std::memset(convertedData + destinationOffset + dstAttribOffset + outputBytes,
                            0, outStride - dstAttribOffset - outputBytes);
            }
            continue;
        }

        if (kind == MGL_RENDER_VERTEX_PACKED_1010102_TO_FLOAT ||
            kind == MGL_RENDER_VERTEX_PACKED_10F11F11F_TO_FLOAT) {
            const size_t outputBytes = componentCount * sizeof(float);
            if (relativeOffset > remaining ||
                sizeof(uint32_t) > remaining - relativeOffset ||
                outputBytes > outStride) {
                if (tightOutput && !dstAlreadyZeroed) {
                    std::memset(convertedData + destinationOffset, 0, outStride);
                }
                continue;
            }
            uint32_t packed = 0;
            memcpy(&packed,
                   sourceBase + sourceOffset + relativeOffset,
                   sizeof(packed));
            float values[4] = {};
            if (kind == MGL_RENDER_VERTEX_PACKED_1010102_TO_FLOAT) {
                mglUnpackPacked1010102ToFloat(
                    packed, conversion->source_type,
                    conversion->normalized,
                    conversion->destination_signed, values);
            } else {
                values[0] = mgl::decodeUnsignedFloatComponent(
                    (packed >> 0) & 0x7ffu, 6);
                values[1] = mgl::decodeUnsignedFloatComponent(
                    (packed >> 11) & 0x7ffu, 6);
                values[2] = mgl::decodeUnsignedFloatComponent(
                    (packed >> 22) & 0x3ffu, 5);
            }
            memcpy(convertedData + destinationOffset, values,
                   outputBytes);
            if (tightOutput && !dstAlreadyZeroed && outStride > outputBytes) {
                std::memset(convertedData + destinationOffset + outputBytes,
                            0, outStride - outputBytes);
            }
            continue;
        }

        const MGLVertexFetchKind source_kind =
            mglVertexFetchKindForGLType(conversion->source_type);
        uint8_t* destination = convertedData + destinationOffset;
        uint32_t component = 0;
        for (; component < componentCount; ++component) {
            const size_t componentOffset =
                sourceOffset + relativeOffset +
                component * sourceComponentSize;
            if (componentOffset > copyLength ||
                sourceComponentSize > copyLength - componentOffset) {
                break;
            }
            const uint8_t* source = sourceBase + componentOffset;
            uint32_t value = 0;
            switch (source_kind) {
                case MGL_VFETCH_KIND_S8: {
                    int8_t v = 0;
                    memcpy(&v, source, sizeof(v));
                    value = static_cast<uint32_t>(static_cast<int32_t>(v));
                    break;
                }
                case MGL_VFETCH_KIND_U8: {
                    uint8_t v = 0;
                    memcpy(&v, source, sizeof(v));
                    value = v;
                    break;
                }
                case MGL_VFETCH_KIND_S16: {
                    int16_t v = 0;
                    memcpy(&v, source, sizeof(v));
                    value = static_cast<uint32_t>(static_cast<int32_t>(v));
                    break;
                }
                case MGL_VFETCH_KIND_U16: {
                    uint16_t v = 0;
                    memcpy(&v, source, sizeof(v));
                    value = v;
                    break;
                }
                case MGL_VFETCH_KIND_S32: {
                    int32_t v = 0;
                    memcpy(&v, source, sizeof(v));
                    value = static_cast<uint32_t>(v);
                    break;
                }
                case MGL_VFETCH_KIND_U32:
                    memcpy(&value, source, sizeof(value));
                    break;
                default:
                    break;
            }
            memcpy(destination + component * sizeof(uint32_t),
                   &value, sizeof(value));
        }
        if (tightOutput && !dstAlreadyZeroed) {
            const size_t written = static_cast<size_t>(component) * sizeof(uint32_t);
            if (written < outStride) {
                std::memset(destination + written, 0, outStride - written);
            }
        }
    }
}

int mglRenderConvertVertexBuffer(
    Buffer* sourceBuffer,
    const MGLRenderVertexConversion* conversion,
    uint64_t* convertedStrideOut,
    void** convertedBufferOut,
    char* err,
    size_t errcap) {
    if (convertedStrideOut) *convertedStrideOut = 0;
    if (convertedBufferOut) *convertedBufferOut = nullptr;
    if (err && errcap) err[0] = '\0';
    if (!sourceBuffer || !conversion || !convertedStrideOut ||
        !convertedBufferOut) {
        if (err && errcap) snprintf(err, errcap, "bad arguments");
        return -1;
    }

    ConvertedVertexPlan plan;
    if (!mglPrepareConvertedVertexPlan(
            sourceBuffer, conversion, &plan, err, errcap)) {
        return -1;
    }

    const size_t convertedStride = plan.convertedStride;
    const size_t convertedLength = plan.convertedLength;
    const uint64_t sourceHash = plan.sourceHash;
    const mgl::ConvertedVertexBufferKey& key = plan.key;

    {
        mgl::Renderer& renderer = mgl::renderer();
        const uint64_t encodeGen =
            mgl::gBufferFrameGeneration.load(std::memory_order_acquire);
        const uint64_t completedGen =
            mgl::gBufferCompletedGeneration.load(std::memory_order_acquire);
        {
            std::lock_guard<std::mutex> lock(renderer.mutex);
            if (!renderer.device) {
                if (err && errcap) snprintf(err, errcap, "renderer is not initialized");
                return -1;
            }
            auto found = renderer.convertedVertexBuffers.find(key);
            if (found != renderer.convertedVertexBuffers.end()) {
                auto& entry = found->second;
                for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots;
                     ++i) {
                    if (entry.buffers[i] && entry.hashes[i] == sourceHash) {
                        entry.lastUseGeneration[i] = encodeGen;
                        entry.buffers[i]->retain();
                        *convertedStrideOut = convertedStride;
                        *convertedBufferOut = entry.buffers[i];
                        MGL_PERF_INC(g_mglConvertCacheHitSinceSwap);
                        return 0;
                    }
                }
            }
        }

        /* Allocate the Shared MTL::Buffer directly and convert in-place into
         * its zero-initialized contents (no temporary vector + full memcpy). */
        MTL::Buffer* created = nullptr;
        uint8_t* convertedData = nullptr;
        {
            void* createdObject = nullptr;
            if (mglRenderCreateBuffer(
                    convertedLength,
                    static_cast<uint64_t>(MTL::ResourceStorageModeShared),
                    nullptr, &createdObject) != 0 || !createdObject) {
                if (err && errcap)
                    snprintf(err, errcap, "Metal buffer creation failed");
                return -1;
            }
            created = static_cast<MTL::Buffer*>(createdObject);
            convertedData = static_cast<uint8_t*>(created->contents());
            if (!convertedData) {
                created->release();
                if (err && errcap)
                    snprintf(err, errcap, "Metal buffer has no contents");
                return -1;
            }
            MGL_PERF_INC(g_mglConvertCacheCreateSinceSwap);
        }

        mglWriteConvertedVertexData(plan, conversion, /*tightOutput=*/false,
                                    convertedData, /*dstAlreadyZeroed=*/true);

        std::vector<uint32_t> retiredRids;
        {
            std::lock_guard<std::mutex> lock(renderer.mutex);
            auto found = renderer.convertedVertexBuffers.find(key);
            if (found != renderer.convertedVertexBuffers.end()) {
                auto& entry = found->second;
                for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots;
                     ++i) {
                    if (entry.buffers[i] && entry.hashes[i] == sourceHash) {
                        mglConvertedFreelistPut(renderer, created);
                        entry.lastUseGeneration[i] = encodeGen;
                        entry.buffers[i]->retain();
                        *convertedBufferOut = entry.buffers[i];
                        *convertedStrideOut = convertedStride;
                        MGL_PERF_INC(g_mglConvertCacheHitSinceSwap);
                        return 0;
                    }
                }
                int dest = -1;
                for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots;
                     ++i) {
                    if (!entry.buffers[i]) {
                        dest = i;
                        break;
                    }
                }
                if (dest < 0) {
                    for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots;
                         ++i) {
                        if (entry.lastUseGeneration[i] <= completedGen) {
                            dest = i;
                            break;
                        }
                    }
                }
                if (dest < 0) {
                    /* Both slots still in-flight: install the *new* `created`
                     * buffer into the LRU slot and drop the cache retain on the
                     * old MTLBuffer (encoder setVertexBuffer retains it).  This
                     * is not an in-place rewrite of GPU-visible contents. */
                    dest = 0;
                    for (int i = 1; i < mgl::ConvertedVertexBufferEntry::kSlots;
                         ++i) {
                        if (entry.lastUseGeneration[i] <
                            entry.lastUseGeneration[dest]) {
                            dest = i;
                        }
                    }
                }
                try {
                    mglReleaseConvertedSlotLocked(renderer, entry, dest, retiredRids);
                    entry.buffers[dest] = created;
                    entry.hashes[dest] = sourceHash;
                    entry.lastUseGeneration[dest] = encodeGen;
                    created->retain();
                    *convertedBufferOut = created;
                } catch (const std::bad_alloc&) {
                    *convertedBufferOut = created;
                }
            } else {
                try {
                    mgl::ConvertedVertexBufferEntry entry;
                    entry.buffers[0] = created;
                    entry.hashes[0] = sourceHash;
                    entry.lastUseGeneration[0] = encodeGen;
                    renderer.convertedVertexBuffers.emplace(key, entry);
                    created->retain();
                    *convertedBufferOut = created;
                    constexpr size_t kConvertedVertexCacheMax = 512u;
                    constexpr size_t kConvertedVertexCacheKeep = 384u;
                    if (renderer.convertedVertexBuffers.size() >
                        kConvertedVertexCacheMax) {
                        while (renderer.convertedVertexBuffers.size() >
                                   kConvertedVertexCacheKeep &&
                               !renderer.convertedVertexBuffers.empty()) {
                            /* Evict LRU by min lastUseGeneration, but only when
                             * *every* occupied slot has completed.  Using the
                             * min gen alone let an idle slot drag an in-flight
                             * sibling onto the freelist; freelistTake+memcpy
                             * then raced GPU vertex fetch → MC terrain flash/
                             * shred (录屏 2026-11-05). */
                            const uint64_t completedEvict =
                                mgl::gBufferCompletedGeneration.load(
                                    std::memory_order_acquire);
                            auto evict = renderer.convertedVertexBuffers.end();
                            uint64_t oldest = UINT64_MAX;
                            for (auto it = renderer.convertedVertexBuffers.begin();
                                 it != renderer.convertedVertexBuffers.end();
                                 ++it) {
                                uint64_t gen = UINT64_MAX;
                                bool any = false;
                                bool all_idle = true;
                                for (int i = 0;
                                     i < mgl::ConvertedVertexBufferEntry::kSlots;
                                     ++i) {
                                    if (it->second.buffers[i]) {
                                        any = true;
                                        const uint64_t slotGen =
                                            it->second.lastUseGeneration[i];
                                        if (slotGen > completedEvict) {
                                            all_idle = false;
                                        }
                                        if (slotGen < gen) {
                                            gen = slotGen;
                                        }
                                    }
                                }
                                if (!any) {
                                    gen = 0;
                                    all_idle = true;
                                }
                                if (all_idle && gen < oldest) {
                                    oldest = gen;
                                    evict = it;
                                }
                            }
                            if (evict == renderer.convertedVertexBuffers.end()) {
                                break;
                            }
                            for (int i = 0;
                                 i < mgl::ConvertedVertexBufferEntry::kSlots;
                                 ++i) {
                                mglReleaseConvertedSlotLocked(
                                    renderer, evict->second, i, retiredRids);
                            }
                            renderer.convertedVertexBuffers.erase(evict);
                        }
                    }
                } catch (const std::bad_alloc&) {
                    *convertedBufferOut = created;
                }
            }
        }
        for (uint32_t rid : retiredRids) {
            mglRenderRetireResource(rid);
        }
        *convertedStrideOut = convertedStride;
        return 0;
    }
}

bool mglRenderConvertVertexBufferCachedResource(
    Buffer* sourceBuffer,
    const MGLRenderVertexConversion* conversion,
    bool tightRepackPreserved,
    uint32_t* outResId,
    uint32_t* outStride) {
    if (outResId) *outResId = 0u;
    if (outStride) *outStride = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!sourceBuffer || !conversion || !outResId || !outStride) {
        return false;
    }
    ConvertedVertexPlan plan;
    char err[256] = {0};
    if (!mglPrepareConvertedVertexPlan(
            sourceBuffer, conversion, &plan, err, sizeof(err))) {
        return false;
    }
    const bool wantTight = tightRepackPreserved && plan.canTightRepack;
    const uint32_t curEpoch = mglRenderRuntimeEpoch();
    const uint64_t encodeGen =
        mgl::gBufferFrameGeneration.load(std::memory_order_acquire);

    mgl::Renderer& renderer = mgl::renderer();
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        auto found = renderer.convertedVertexBuffers.find(plan.key);
        if (found != renderer.convertedVertexBuffers.end()) {
            auto& entry = found->second;
            for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                if (entry.buffers[i] && entry.hashes[i] == plan.sourceHash) {
                    entry.lastUseGeneration[i] = encodeGen;
                    if (!wantTight && entry.resourceIds[i] != 0u &&
                        entry.resourceEpochs[i] == curEpoch) {
                        *outResId = entry.resourceIds[i];
                        *outStride = static_cast<uint32_t>(plan.convertedStride);
                        MGL_PERF_INC(g_mglConvertCacheHitSinceSwap);
                        return true;
                    }
                    if (wantTight && entry.tightBuffers[i] &&
                        entry.tightResourceIds[i] != 0u &&
                        entry.tightResourceEpochs[i] == curEpoch) {
                        *outResId = entry.tightResourceIds[i];
                        *outStride = static_cast<uint32_t>(plan.tightElemBytes);
                        MGL_PERF_INC(g_mglConvertCacheHitSinceSwap);
                        return true;
                    }
                    break;
                }
            }
        }
    }

    uint64_t convStride = 0u;
    void* convMtl = nullptr;
    if (mglRenderConvertVertexBuffer(
            sourceBuffer, conversion, &convStride, &convMtl,
            err, sizeof(err)) != 0 || !convMtl || convStride == 0u) {
        return false;
    }
    MTL::Buffer* baseBuf = static_cast<MTL::Buffer*>(convMtl);

    if (!wantTight) {
        uint32_t existingRid = 0u;
        {
            std::lock_guard<std::mutex> lock(renderer.mutex);
            auto found = renderer.convertedVertexBuffers.find(plan.key);
            if (found != renderer.convertedVertexBuffers.end()) {
                auto& entry = found->second;
                for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                    if (entry.buffers[i] == baseBuf &&
                        entry.resourceIds[i] != 0u &&
                        entry.resourceEpochs[i] == curEpoch) {
                        entry.lastUseGeneration[i] = encodeGen;
                        existingRid = entry.resourceIds[i];
                        break;
                    }
                }
            }
        }
        if (existingRid != 0u) {
            baseBuf->release();
            *outResId = existingRid;
            *outStride = static_cast<uint32_t>(convStride);
            return true;
        }
        const uint32_t rid =
            mglRenderPublishDistinctResource(0u, MGL_RENDER_RES_BUFFER, baseBuf);
        if (rid == 0u) {
            baseBuf->release();
            return false;
        }
        uint32_t retireRid = 0u;
        uint32_t finalRid = rid;
        {
            std::lock_guard<std::mutex> lock(renderer.mutex);
            auto found = renderer.convertedVertexBuffers.find(plan.key);
            bool installed = false;
            if (found != renderer.convertedVertexBuffers.end()) {
                auto& entry = found->second;
                for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                    if (entry.buffers[i] == baseBuf) {
                        entry.lastUseGeneration[i] = encodeGen;
                        if (entry.resourceIds[i] != 0u &&
                            entry.resourceEpochs[i] == curEpoch) {
                            retireRid = rid;
                            finalRid = entry.resourceIds[i];
                        } else {
                            if (entry.resourceIds[i] != 0u) {
                                retireRid = entry.resourceIds[i];
                            }
                            entry.resourceIds[i] = rid;
                            entry.resourceEpochs[i] = curEpoch;
                        }
                        installed = true;
                        break;
                    }
                }
            }
            if (!installed) {
                retireRid = rid;
            }
        }
        if (retireRid != 0u) {
            mglRenderRetireResource(retireRid);
        }
        baseBuf->release();
        *outResId = finalRid;
        *outStride = static_cast<uint32_t>(convStride);
        return finalRid != 0u;
    }

    MTL::Buffer* tightBuf = nullptr;
    uint32_t existingTightRid = 0u;
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        auto found = renderer.convertedVertexBuffers.find(plan.key);
        if (found != renderer.convertedVertexBuffers.end()) {
            auto& entry = found->second;
            for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                if (entry.buffers[i] == baseBuf && entry.tightBuffers[i]) {
                    entry.lastUseGeneration[i] = encodeGen;
                    if (entry.tightResourceIds[i] != 0u &&
                        entry.tightResourceEpochs[i] == curEpoch) {
                        existingTightRid = entry.tightResourceIds[i];
                    } else {
                        tightBuf = entry.tightBuffers[i];
                        tightBuf->retain();
                    }
                    break;
                }
            }
        }
    }
    if (existingTightRid != 0u) {
        baseBuf->release();
        *outResId = existingTightRid;
        *outStride = static_cast<uint32_t>(plan.tightElemBytes);
        return true;
    }
    if (!tightBuf) {
        const uint8_t* src = static_cast<const uint8_t*>(baseBuf->contents());
        const size_t baseLen = static_cast<size_t>(baseBuf->length());
        if (!src || convStride == 0u || plan.tightLength == 0u) {
            baseBuf->release();
            return false;
        }
        const size_t vcount = baseLen / static_cast<size_t>(convStride);
        const size_t outLen = vcount * plan.tightElemBytes;
        if (outLen == 0u || outLen > 0xffffffffu) {
            baseBuf->release();
            return false;
        }
        void* createdObj = nullptr;
        if (mglRenderCreateBuffer(
                outLen, static_cast<uint64_t>(MTL::ResourceStorageModeShared),
                nullptr, &createdObj) != 0 || !createdObj) {
            baseBuf->release();
            return false;
        }
        tightBuf = static_cast<MTL::Buffer*>(createdObj);
        uint8_t* dst = static_cast<uint8_t*>(tightBuf->contents());
        if (!dst) {
            tightBuf->release();
            baseBuf->release();
            return false;
        }
        const size_t relOff = plan.relativeOffset;
        const size_t elemBytes = plan.tightElemBytes;
        for (size_t v = 0; v < vcount; ++v) {
            std::memcpy(dst + v * elemBytes,
                        src + v * static_cast<size_t>(convStride) + relOff,
                        elemBytes);
        }
    }

    const uint32_t rid =
        mglRenderPublishDistinctResource(0u, MGL_RENDER_RES_BUFFER, tightBuf);
    if (rid == 0u) {
        tightBuf->release();
        baseBuf->release();
        return false;
    }
    uint32_t retireRid = 0u;
    uint32_t finalRid = rid;
    MTL::Buffer* dropBuf = nullptr;
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        auto found = renderer.convertedVertexBuffers.find(plan.key);
        bool installed = false;
        if (found != renderer.convertedVertexBuffers.end()) {
            auto& entry = found->second;
            for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                if (entry.buffers[i] == baseBuf) {
                    entry.lastUseGeneration[i] = encodeGen;
                    if (entry.tightBuffers[i] && entry.tightBuffers[i] != tightBuf) {
                        if (entry.tightResourceIds[i] != 0u &&
                            entry.tightResourceEpochs[i] == curEpoch) {
                            retireRid = rid;
                            finalRid = entry.tightResourceIds[i];
                            dropBuf = tightBuf;
                        } else {
                            if (entry.tightResourceIds[i] != 0u) {
                                retireRid = entry.tightResourceIds[i];
                            }
                            dropBuf = entry.tightBuffers[i];
                            tightBuf->retain();
                            entry.tightBuffers[i] = tightBuf;
                            entry.tightResourceIds[i] = rid;
                            entry.tightResourceEpochs[i] = curEpoch;
                        }
                    } else {
                        if (!entry.tightBuffers[i]) {
                            tightBuf->retain();
                            entry.tightBuffers[i] = tightBuf;
                        }
                        if (entry.tightResourceIds[i] != 0u &&
                            entry.tightResourceEpochs[i] == curEpoch) {
                            retireRid = rid;
                            finalRid = entry.tightResourceIds[i];
                        } else {
                            if (entry.tightResourceIds[i] != 0u) {
                                retireRid = entry.tightResourceIds[i];
                            }
                            entry.tightResourceIds[i] = rid;
                            entry.tightResourceEpochs[i] = curEpoch;
                        }
                    }
                    installed = true;
                    break;
                }
            }
        }
        if (!installed) {
            retireRid = rid;
        }
    }
    if (retireRid != 0u) {
        mglRenderRetireResource(retireRid);
    }
    if (dropBuf) {
        dropBuf->release();
    }
    tightBuf->release();
    baseBuf->release();
    *outResId = finalRid;
    *outStride = static_cast<uint32_t>(plan.tightElemBytes);
    return finalRid != 0u;
#else
    (void)sourceBuffer;
    (void)conversion;
    (void)tightRepackPreserved;
    return false;
#endif
}

bool mglRenderConvertVertexBufferResourceOrSlice(
    Buffer* sourceBuffer,
    const MGLRenderVertexConversion* conversion,
    bool tightRepackPreserved,
    uint32_t* outResId,
    uint32_t* outOffset,
    uint32_t* outStride) {
    if (outResId) *outResId = 0u;
    if (outOffset) *outOffset = 0u;
    if (outStride) *outStride = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!sourceBuffer || !conversion || !outResId || !outOffset || !outStride) {
        return false;
    }
    ConvertedVertexPlan plan;
    char err[256] = {0};
    if (!mglPrepareConvertedVertexPlan(
            sourceBuffer, conversion, &plan, err, sizeof(err))) {
        return false;
    }
    const bool wantTight = tightRepackPreserved && plan.canTightRepack;
    const bool canWriteTight = !plan.preservesVertexBytes || wantTight;
    const size_t streamOutStride = wantTight ? plan.tightElemBytes : plan.convertedStride;
    const size_t streamOutLen =
        (streamOutStride > 0u &&
         plan.vertexCount <= std::numeric_limits<size_t>::max() / streamOutStride)
            ? (plan.vertexCount * streamOutStride)
            : 0u;
    constexpr size_t kStreamConvertRingMaxBytes = 2u * 1024u * 1024u;
    const bool ringEligible =
        canWriteTight && streamOutLen > 0u &&
        streamOutLen <= kStreamConvertRingMaxBytes &&
        streamOutLen <= 0xffffffffu;

    const bool isExplicitStreamUsage =
        sourceBuffer->transient_batch_buffer ||
        sourceBuffer->usage == GL_STREAM_DRAW ||
        sourceBuffer->usage == GL_STREAM_COPY ||
        sourceBuffer->usage == GL_STREAM_READ;
    const bool hasCowPool =
        sourceBuffer->backend && sourceBuffer->backend->cow_pool &&
        !static_cast<const mgl::BufferCowPool*>(
             sourceBuffer->backend->cow_pool)->slots.empty();

    const uint32_t curEpoch = mglRenderRuntimeEpoch();
    const uint64_t curCommitEpoch = mglRenderCommitEpoch();
    const uint64_t encodeGen =
        mgl::gBufferFrameGeneration.load(std::memory_order_acquire);

    bool useStreaming = ringEligible && (isExplicitStreamUsage || hasCowPool);
    std::vector<uint32_t> retiredRids;
    {
        mgl::Renderer& renderer = mgl::renderer();
        std::lock_guard<std::mutex> lock(renderer.mutex);
        auto found = renderer.convertedVertexBuffers.find(plan.key);
        if (found != renderer.convertedVertexBuffers.end()) {
            auto& entry = found->second;
            if (!entry.streamingMode) {
                bool staticHit = false;
                if (!isExplicitStreamUsage && !hasCowPool) {
                    for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                        if (entry.buffers[i] && entry.hashes[i] == plan.sourceHash) {
                            entry.lastUseGeneration[i] = encodeGen;
                            if (!wantTight && entry.resourceIds[i] != 0u &&
                                entry.resourceEpochs[i] == curEpoch) {
                                *outResId = entry.resourceIds[i];
                                *outOffset = 0u;
                                *outStride = static_cast<uint32_t>(plan.convertedStride);
                                MGL_PERF_INC(g_mglConvertCacheHitSinceSwap);
                                return true;
                            }
                            if (wantTight && entry.tightBuffers[i] &&
                                entry.tightResourceIds[i] != 0u &&
                                entry.tightResourceEpochs[i] == curEpoch) {
                                *outResId = entry.tightResourceIds[i];
                                *outOffset = 0u;
                                *outStride = static_cast<uint32_t>(plan.tightElemBytes);
                                MGL_PERF_INC(g_mglConvertCacheHitSinceSwap);
                                return true;
                            }
                            staticHit = true;
                            break;
                        }
                    }
                }
                if (!staticHit && ringEligible) {
                    ++entry.hashMissCount;
                    if (entry.hashMissCount >= 2u || isExplicitStreamUsage || hasCowPool) {
                        entry.streamingMode = true;
                        entry.lastStreamHash = plan.sourceHash;
                        entry.lastStreamCommitEpoch = curCommitEpoch;
                        entry.stableStreamFrames = 0u;
                        for (int i = 0; i < mgl::ConvertedVertexBufferEntry::kSlots; ++i) {
                            mglReleaseConvertedSlotLocked(renderer, entry, i, retiredRids);
                        }
                        useStreaming = true;
                    }
                }
            } else {
                if (!isExplicitStreamUsage && !hasCowPool) {
                    if (plan.sourceHash == entry.lastStreamHash) {
                        if (curCommitEpoch != entry.lastStreamCommitEpoch) {
                            entry.lastStreamCommitEpoch = curCommitEpoch;
                            ++entry.stableStreamFrames;
                        }
                        if (entry.stableStreamFrames >= 8u) {
                            entry.streamingMode = false;
                            entry.hashMissCount = 0u;
                            entry.stableStreamFrames = 0u;
                            useStreaming = false;
                        } else {
                            useStreaming = ringEligible;
                        }
                    } else {
                        entry.lastStreamHash = plan.sourceHash;
                        entry.lastStreamCommitEpoch = curCommitEpoch;
                        entry.stableStreamFrames = 0u;
                        useStreaming = ringEligible;
                    }
                } else {
                    entry.lastStreamHash = plan.sourceHash;
                    entry.lastStreamCommitEpoch = curCommitEpoch;
                    entry.stableStreamFrames = 0u;
                    useStreaming = ringEligible;
                }
            }
        }
    }
    for (uint32_t rid : retiredRids) {
        mglRenderRetireResource(rid);
    }

    if (useStreaming) {
        StreamingConvertSliceKey sKey{};
        sKey.planKey = plan.key;
        sKey.sourceHash = plan.sourceHash;
        sKey.wantTight = wantTight;
        const uint64_t curUploadEpoch = mglRenderUploadSliceCacheEpoch();
        if (streamingConvertSliceCache().lookup(
                sKey, curUploadEpoch, curEpoch,
                outResId, outOffset, outStride)) {
            MGL_PERF_INC(g_mglConvertCacheHitSinceSwap);
            return true;
        }
        uint32_t resId = 0u, sliceOff = 0u, allocRtEpoch = 0u;
        uint64_t allocEpoch = 0u;
        bool isOverflow = false;
        void* cpuPtr = nullptr;
        if (mglRenderAllocUploadSliceEx(
                static_cast<uint32_t>(streamOutLen), 16u,
                &resId, &sliceOff, &cpuPtr,
                &isOverflow, &allocEpoch, &allocRtEpoch) &&
            cpuPtr && resId != 0u) {
            mglWriteConvertedVertexData(
                plan, conversion, /*tightOutput=*/true,
                static_cast<uint8_t*>(cpuPtr), /*dstAlreadyZeroed=*/false);
            if (!isOverflow) {
                streamingConvertSliceCache().insert(
                    sKey, allocEpoch, allocRtEpoch,
                    resId, sliceOff, static_cast<uint32_t>(streamOutStride));
            }
            *outResId = resId;
            *outOffset = sliceOff;
            *outStride = static_cast<uint32_t>(streamOutStride);
            return true;
        }
    }

    if (mglRenderConvertVertexBufferCachedResource(
            sourceBuffer, conversion, tightRepackPreserved,
            outResId, outStride)) {
        *outOffset = 0u;
        return true;
    }
    return false;
#else
    (void)sourceBuffer;
    (void)conversion;
    (void)tightRepackPreserved;
    return false;
#endif
}

int mglRenderCreateBuffer(uint64_t length,
                             uint64_t resource_options,
                             const char* label,
                             void** buffer_out) {
    if (buffer_out) *buffer_out = nullptr;
    if (!buffer_out || length == 0) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    MTL::Device* device = nullptr;
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        if (!renderer.device) return -1;
        device = renderer.device;
    }
    MTL::Buffer* buffer = device->newBuffer(
        static_cast<NS::UInteger>(length),
        static_cast<MTL::ResourceOptions>(resource_options));
    if (!buffer) return -1;
    if (label && label[0]) {
        buffer->setLabel(
            NS::String::string(label, NS::UTF8StringEncoding));
    }
    *buffer_out = buffer;
    return 0;
}

int mglRenderAcquireSharedStagingBuffer(uint64_t length,
                                        uint64_t resource_options,
                                        void** buffer_out) {
    if (buffer_out) *buffer_out = nullptr;
    if (!buffer_out || length == 0) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    MTL::Device* device = nullptr;
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        if (!renderer.device) return -1;
        device = renderer.device;
    }
    const auto opts = static_cast<MTL::ResourceOptions>(resource_options);
    if (MTL::Buffer* pooled = mgl::mglRenderSharedBufferPoolAcquire(
            device, static_cast<size_t>(length), opts)) {
        *buffer_out = pooled;
        return 0;
    }
    return mglRenderCreateBuffer(length, resource_options, nullptr, buffer_out);
}

void mglRenderRecycleSharedStagingBuffer(void* buffer) {
    if (!buffer) return;
    auto* mtl = static_cast<MTL::Buffer*>(buffer);
    if (!mgl::mglRenderSharedBufferPoolRecycleImmediate(mtl)) {
        mtl->release();
    }
}

int mglRenderCreateBufferWithBytes(const void* bytes,
                                      uint64_t length,
                                      uint64_t resource_options,
                                      const char* label,
                                      void** buffer_out) {
    if (buffer_out) *buffer_out = nullptr;
    if (!buffer_out || !bytes || length == 0) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    MTL::Device* device = nullptr;
    {
        std::lock_guard<std::mutex> lock(renderer.mutex);
        if (!renderer.device) return -1;
        device = renderer.device;
    }
    MTL::Buffer* buffer = device->newBuffer(
        bytes, static_cast<NS::UInteger>(length),
        static_cast<MTL::ResourceOptions>(resource_options));
    if (!buffer) return -1;
    if (label && label[0]) {
        buffer->setLabel(
            NS::String::string(label, NS::UTF8StringEncoding));
    }
    *buffer_out = buffer;
    return 0;
}

int mglRenderCreateBufferWithBytesNoCopy(const void* bytes,
                                            uint64_t length,
                                            uint64_t resource_options,
                                            const char* label,
                                            int deallocate_vm,
                                            void** buffer_out) {
    if (buffer_out) *buffer_out = nullptr;
    if (!buffer_out || !bytes || length == 0) return -1;
    mgl::Renderer& renderer = mgl::renderer();
    std::lock_guard<std::mutex> lock(renderer.mutex);
    if (!renderer.device) return -1;

    /* Keep the deallocator in the Metal object rather than releasing the
     * backing VM range when the GL Buffer shell disappears.  Command buffers
     * may retain this MTLBuffer past the GL-side unbind/delete. */
    void (^deallocator)(void*, NS::UInteger) = nil;
    if (deallocate_vm) {
        deallocator = ^(void* pointer, NS::UInteger size) {
            if (!pointer || size == 0) return;
            kern_return_t result = vm_deallocate(
                (vm_map_t)mach_task_self(),
                (vm_address_t)pointer, (vm_size_t)size);
            if (result != KERN_SUCCESS) {
                fprintf(stderr,
                        "MGL WARNING: Metal-cpp no-copy vm_deallocate "
                        "failed err=%d ptr=%p len=%llu\\n",
                        result, pointer,
                        (unsigned long long)size);
            }
        };
    }
    MTL::Buffer* buffer = renderer.device->newBuffer(
        bytes, static_cast<NS::UInteger>(length),
        static_cast<MTL::ResourceOptions>(resource_options), deallocator);
    if (!buffer) return -1;
    if (label && label[0]) {
        buffer->setLabel(
            NS::String::string(label, NS::UTF8StringEncoding));
    }
    *buffer_out = buffer;
    return 0;
}

int mglRenderGetQueryVisibilityBuffer(MGLQueryStateOwner * owner_handle, void** visibility_buffer_out) {
    if (visibility_buffer_out) *visibility_buffer_out = nullptr;
    mgl::QueryStateOwner* owner =
        reinterpret_cast<mgl::QueryStateOwner*>(static_cast<void*>(owner_handle));
    if (!owner || !visibility_buffer_out || !owner->visibilityBuffer) {
        return -1;
    }
    *visibility_buffer_out = owner->visibilityBuffer;
    return 0;
}

int mglRenderSetRenderBufferForOwner(MGLRenderEncoderOwner * render_encoder_owner, void* buffer, uint64_t offset, uint32_t stage, uint32_t index) {
    return mglRenderSetRenderBuffer(
        mglRenderActiveRenderEncoder(render_encoder_owner),
        buffer, offset, stage, index);
}

int mglRenderEncodeBufferBlitSubDataForCommandBufferOwner(
    MGLCommandBufferOwner * command_buffer_owner,
    void *dst_metal_buffer,
    uint64_t dst_offset,
    uint64_t length,
    const void *bytes) {
    mgl::CommandBufferOwner* owner =
        reinterpret_cast<mgl::CommandBufferOwner*>(
            static_cast<void*>(command_buffer_owner));
    MTL::Buffer* dst = static_cast<MTL::Buffer*>(dst_metal_buffer);
    if (!owner || !owner->current || !dst || !bytes || length == 0u) {
        return -1;
    }
    const uint64_t dstLength = static_cast<uint64_t>(dst->length());
    if (dst_offset > dstLength || length > dstLength - dst_offset) {
        return -1;
    }
    MTL::Device* device = dst->device();
    if (!device) {
        mgl::Renderer& renderer = mgl::renderer();
        std::lock_guard<std::mutex> lock(renderer.mutex);
        device = renderer.device;
    }
    if (!device) return -1;

    bool fromPool = false;
    MTL::Buffer* staging = mgl::mglRenderSharedBufferPoolAcquire(
        device, static_cast<size_t>(length), MTL::ResourceStorageModeShared);
    if (staging) {
        fromPool = true;
    } else {
        staging = device->newBuffer(static_cast<NS::UInteger>(length),
                                    MTL::ResourceStorageModeShared);
        if (!staging) return -1;
        mglMetalCountCreate(mgl::kMetalKindBuffer);
    }
    std::memcpy(staging->contents(), bytes, static_cast<size_t>(length));

    MTL::BlitCommandEncoder* encoder = owner->current->blitCommandEncoder();
    if (!encoder) {
        if (!fromPool || !mgl::mglRenderSharedBufferPoolRecycle(staging)) {
            mglMetalCountRelease(mgl::kMetalKindBuffer);
            staging->release();
        }
        return -1;
    }
    encoder->copyFromBuffer(staging, 0, dst,
                            static_cast<NS::UInteger>(dst_offset),
                            static_cast<NS::UInteger>(length));
    encoder->endEncoding();
    owner->has_encoded_work = true;

    /* Generation-fenced pool keeps staging alive until the current CB finishes.
     * If unpooled (>256KB or pool full), hold staging via CB completion handler. */
    if (!mgl::mglRenderSharedBufferPoolRecycle(staging)) {
        MTL::Buffer* captured = staging;
        MTL::CommandBufferHandler stackHandler = ^(MTL::CommandBuffer*) {
            mglMetalCountRelease(mgl::kMetalKindBuffer);
            captured->release();
        };
#ifdef __OBJC__
        MTL::CommandBufferHandler handler = [stackHandler copy];
#else
        MTL::CommandBufferHandler handler = Block_copy(stackHandler);
#endif
        if (handler) {
            owner->current->addCompletedHandler(handler);
#ifndef __OBJC__
            Block_release(handler);
#endif
        } else {
            owner->current->waitUntilCompleted();
            mglMetalCountRelease(mgl::kMetalKindBuffer);
            captured->release();
        }
    }
    return 0;
}

