/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

// mgl_index_buffer.cpp - C++ owner for primitive-emulation index buffers.
//
// The GL-facing ABI intentionally carries only opaque handles and scalar
// values. All MTL::Buffer creation, contents access, cache ownership, and
// release operations live in this translation unit.

#include "mgl_backend_objects.h"
#include "mgl_metal.h"
#include "mgl_index_buffer.h"
#include "mgl_render_api_buffer.h" /* mglRenderNoteBufferEncoded */
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_pixel.h"
#include "mgl_render_api_draw.h"
#include "mgl_types_buffer.h"
#include "mgl_safety.h"

#include <cstring>
#include <cstdlib>
#include <limits>
#include <os/lock.h>


namespace {

/* Ring of retired index-cache buffers: delay release so in-flight draws
 * that still reference a replaced cache entry cannot UAF (AUDIT-004). */
constexpr size_t kRetiredIndexSlots = 16u;
struct ArrayCacheEntry {
    void *buffer = nullptr;
    size_t count = 0;
};
os_unfair_lock g_cache_lock = OS_UNFAIR_LOCK_INIT;
ArrayCacheEntry g_fan;
struct AdjacencyArrayCacheEntry {
    void *buffer = nullptr;
    GLenum mode = 0;
    size_t vertex_count = 0;
    size_t index_count = 0;
};
AdjacencyArrayCacheEntry g_adjacency_array;
void *g_retired_index_buffers[kRetiredIndexSlots] = {};
size_t g_retired_index_count = 0;

void releaseObject(void *object) {
    if (object) static_cast<NS::Object *>(object)->release();
}

void deferReleaseObject(void *object) {
    if (!object) return;
    if (g_retired_index_count == kRetiredIndexSlots) {
        releaseObject(g_retired_index_buffers[0]);
        for (size_t i = 1; i < kRetiredIndexSlots; ++i) {
            g_retired_index_buffers[i - 1u] = g_retired_index_buffers[i];
        }
        g_retired_index_count = kRetiredIndexSlots - 1u;
    }
    g_retired_index_buffers[g_retired_index_count++] = object;
}

void *newBuffer(void *device, size_t bytes, void **contents_out) {
    if (contents_out) *contents_out = nullptr;
    if (!device || bytes == 0u) return nullptr;
    void *buffer = nullptr;
    if (mglRenderCreateBuffer(
            static_cast<uint64_t>(bytes),
            static_cast<uint64_t>(MTL::ResourceStorageModeShared),
            "MGL.index_emulation", &buffer) != 0 || !buffer) {
        return nullptr;
    }
    if (contents_out) {
        void *contents = nullptr;
        uint64_t length = 0;
        if (mglRenderGetBufferContents(buffer, &contents, &length) != 0 ||
            !contents || length < bytes) {
            releaseObject(buffer);
            return nullptr;
        }
        *contents_out = contents;
    }
    return buffer;
}

void *copyIndices(void *device, const uint32_t *indices, size_t count) {
    if (!indices || count == 0u || count > SIZE_MAX / sizeof(uint32_t)) return nullptr;
    void *contents = nullptr;
    void *buffer = newBuffer(device, count * sizeof(uint32_t), &contents);
    if (!buffer) return nullptr;
    std::memcpy(contents, indices, count * sizeof(uint32_t));
    return buffer;
}

void *cachedPrefix(void *device, ArrayCacheEntry &entry, size_t requested,
                   size_t index_count, int (*expand)(uint32_t, uint32_t **, uint64_t *),
                   uint32_t argument, size_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!device || requested == 0u || index_count == 0u) return nullptr;
    {
        os_unfair_lock_lock(&g_cache_lock);
        if (entry.buffer && requested <= entry.count) {
            if (out_count) *out_count = index_count;
            void *cached = entry.buffer;
            os_unfair_lock_unlock(&g_cache_lock);
            return cached;
        }
        os_unfair_lock_unlock(&g_cache_lock);
    }
    uint32_t *expanded = nullptr;
    uint64_t expanded_count = 0;
    if (expand(argument, &expanded, &expanded_count) != 0 ||
        expanded_count != index_count) {
        std::free(expanded);
        return nullptr;
    }
    void *buffer = copyIndices(device, expanded, static_cast<size_t>(expanded_count));
    std::free(expanded);
    if (!buffer) return nullptr;
    os_unfair_lock_lock(&g_cache_lock);
    if (entry.buffer) deferReleaseObject(entry.buffer);
    entry.buffer = buffer;
    entry.count = requested;
    if (out_count) *out_count = index_count;
    void *prepared = entry.buffer;
    os_unfair_lock_unlock(&g_cache_lock);
    return prepared;
}

} // namespace

extern "C" {

MGLIndexMetalHandle mglNewTriangleFanArrayIndexBuffer(
    MGLIndexMetalHandle device, size_t vertex_count, size_t *out_count) {
    if (vertex_count < 3u || vertex_count > UINT32_MAX) {
        if (out_count) *out_count = 0u;
        return nullptr;
    }
    const size_t count = (vertex_count - 2u) * 3u;
    return cachedPrefix(device, g_fan, vertex_count, count,
                        mglRenderExpandTriangleFanArrayIndices,
                        static_cast<uint32_t>(vertex_count), out_count);
}

MGLIndexMetalHandle mglNewAdjacencyArrayIndexBuffer(
    MGLIndexMetalHandle device, GLenum mode, size_t vertex_count,
    size_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!device || vertex_count > UINT32_MAX ||
        !mglRenderEmulateAdjacency((uint32_t)mode)) {
        return nullptr;
    }
    {
        os_unfair_lock_lock(&g_cache_lock);
        if (g_adjacency_array.buffer && g_adjacency_array.mode == mode &&
            g_adjacency_array.vertex_count == vertex_count) {
            if (out_count) {
                *out_count = g_adjacency_array.index_count;
            }
            void *cached = g_adjacency_array.buffer;
            os_unfair_lock_unlock(&g_cache_lock);
            return cached;
        }
        os_unfair_lock_unlock(&g_cache_lock);
    }
    uint32_t *expanded = nullptr;
    uint64_t count = 0;
    if (mglRenderExpandAdjacencyArrayIndices(
            (uint32_t)mode, (uint32_t)vertex_count, &expanded, &count) != 0) {
        std::free(expanded);
        return nullptr;
    }
    if (count == 0u) {
        std::free(expanded);
        return nullptr;
    }
    void *buffer = copyIndices(device, expanded, static_cast<size_t>(count));
    std::free(expanded);
    if (!buffer) {
        return nullptr;
    }
    os_unfair_lock_lock(&g_cache_lock);
    if (g_adjacency_array.buffer) {
        deferReleaseObject(g_adjacency_array.buffer);
    }
    g_adjacency_array.buffer = buffer;
    g_adjacency_array.mode = mode;
    g_adjacency_array.vertex_count = vertex_count;
    g_adjacency_array.index_count = static_cast<size_t>(count);
    if (out_count) *out_count = g_adjacency_array.index_count;
    void *prepared = g_adjacency_array.buffer;
    os_unfair_lock_unlock(&g_cache_lock);
    return prepared;
}

} // extern "C"
