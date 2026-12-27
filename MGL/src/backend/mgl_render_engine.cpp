/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_metal.h"
#include "mgl_air_loader.h"
#include "mgl_env_flags.h"
#include "mgl_render_internal.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_draw.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_render_api_pixel.h"
#include "mgl_aux_assets.h"
#include "mgl_blit_plan.h"
#include "mgl_pso_build_ops.h"
#include "mgl_pipeline_cache_state.h"
#include "mgl_buffer_slots.h"
#include "mgl_index_buffer.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_texture.h"
#include "mgl_vertex_format.h"
#include "mgl_draw_tess.h"
#include "mgl_shader_abi.h"
#include "encoder_shadow.h"

extern "C" void* mglRenderBindBindlessHeap(void* renderer, void* encoder);
extern "C" void mglExecutorNoteExternalTextureWrite(const void* mtl_tex);

static int s_ForceSafeFallbackForTest = 0;

extern "C" void mglRenderPassForceSafeFallbackForTest(int enabled) {
    s_ForceSafeFallbackForTest = enabled ? 1 : 0;
}

extern "C" int mglRenderPassSafeFallbackForcedForTest(void) {
    return s_ForceSafeFallbackForTest;
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dispatch/dispatch.h>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

bool envFlagTrueDefault(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    if (v[0] == '0' && v[1] == '\0') return false;
    return true;
}

#ifndef MGL_PLATFORM_SHELL_SMOKE

static_assert(static_cast<uint32_t>(MGL_RENDER_RES_BUFFER) == static_cast<uint32_t>(MGL_RES_BUFFER),
              "MGLRenderResourceKind buffer mismatch");
static_assert(static_cast<uint32_t>(MGL_RENDER_RES_TEXTURE) == static_cast<uint32_t>(MGL_RES_TEXTURE),
              "MGLRenderResourceKind texture mismatch");
static_assert(static_cast<uint32_t>(MGL_RENDER_RES_SAMPLER) == static_cast<uint32_t>(MGL_RES_SAMPLER),
              "MGLRenderResourceKind sampler mismatch");

static std::atomic<bool> g_uma_zero_blit{true};

struct EngineIndexRangeCache {
    static constexpr uint32_t kBlockIndices = 256u;
    static constexpr size_t kMaxEntries = 4096u;

    struct Key {
        const void* ibo_mtl = nullptr;
        uint64_t gpu_address = 0u;
        uint64_t length = 0u;
        uint32_t index_bytes = 0u;
        uint32_t restart_enabled = 0u;
        uint32_t restart_index = 0u;

        bool operator==(const Key& o) const noexcept {
            return ibo_mtl == o.ibo_mtl && gpu_address == o.gpu_address &&
                   length == o.length && index_bytes == o.index_bytes &&
                   restart_enabled == o.restart_enabled &&
                   restart_index == o.restart_index;
        }
    };

    struct KeyHash {
        static uint64_t mix64(uint64_t x) noexcept {
            x += 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            return x ^ (x >> 31);
        }

        size_t operator()(const Key& k) const noexcept {
            uint64_t h = mix64(reinterpret_cast<uintptr_t>(k.ibo_mtl));
            h ^= mix64(k.gpu_address + 0x9e3779b97f4a7c15ull);
            h ^= mix64(k.length + 0xbf58476d1ce4e5b9ull);
            const uint64_t packed =
                (static_cast<uint64_t>(k.index_bytes) << 33) |
                (static_cast<uint64_t>(k.restart_enabled) << 32) |
                static_cast<uint64_t>(k.restart_index);
            h ^= mix64(packed);
            return static_cast<size_t>(h);
        }
    };

    struct BlockMinMax {
        uint32_t min_idx = 0u;
        uint32_t max_idx = 0u;
        uint8_t state = 0u; /* 0 = unscanned, 1 = empty (all restart), 2 = valid */
    };

    struct Entry {
        Key key{};
        std::vector<BlockMinMax> blocks;
        uint64_t last_start = 0u;
        uint32_t last_count = 0u;
        uint32_t last_min = 0u;
        uint32_t last_max = 0u;
        uint8_t last_state = 0u; /* 0 = unset, 1 = empty, 2 = valid */
        uint32_t full_min = 0u;
        uint32_t full_max = 0u;
        uint8_t full_state = 0u; /* 0 = unset, 1 = empty, 2 = valid */
    };

    std::mutex mutex;
    std::atomic<uint64_t> epoch{1u};
    std::list<Entry> entries;
    std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> by_key;
    std::unordered_map<const void*, std::vector<Key>> by_buf;

    template <typename T>
    static bool scanSliceTyped(const uint8_t* base,
                               uint64_t start_idx,
                               uint64_t count,
                               bool restart_enabled,
                               uint32_t restart_index,
                               uint32_t* out_min,
                               uint32_t* out_max) {
        if (count == 0u) return false;
        const bool aligned = (reinterpret_cast<uintptr_t>(base) % alignof(T)) == 0u;
        if (aligned) {
            const T* p = reinterpret_cast<const T*>(base) + start_idx;
            if (!restart_enabled) {
                T mn = p[0];
                T mx = p[0];
                for (uint64_t i = 1u; i < count; ++i) {
                    const T v = p[i];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                *out_min = static_cast<uint32_t>(mn);
                *out_max = static_cast<uint32_t>(mx);
                return true;
            }
            bool found = false;
            uint32_t mn = std::numeric_limits<uint32_t>::max();
            uint32_t mx = 0u;
            const uint32_t rst = restart_index;
            for (uint64_t i = 0u; i < count; ++i) {
                const uint32_t v = static_cast<uint32_t>(p[i]);
                if (v == rst) continue;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                found = true;
            }
            if (!found) return false;
            *out_min = mn;
            *out_max = mx;
            return true;
        }
        const uint8_t* raw = base + start_idx * sizeof(T);
        if (!restart_enabled) {
            T mn{};
            std::memcpy(&mn, raw, sizeof(T));
            T mx = mn;
            for (uint64_t i = 1u; i < count; ++i) {
                T v{};
                std::memcpy(&v, raw + i * sizeof(T), sizeof(T));
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            *out_min = static_cast<uint32_t>(mn);
            *out_max = static_cast<uint32_t>(mx);
            return true;
        }
        bool found = false;
        uint32_t mn = std::numeric_limits<uint32_t>::max();
        uint32_t mx = 0u;
        const uint32_t rst = restart_index;
        for (uint64_t i = 0u; i < count; ++i) {
            T raw_v{};
            std::memcpy(&raw_v, raw + i * sizeof(T), sizeof(T));
            const uint32_t v = static_cast<uint32_t>(raw_v);
            if (v == rst) continue;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            found = true;
        }
        if (!found) return false;
        *out_min = mn;
        *out_max = mx;
        return true;
    }

    static bool scanSlice(const uint8_t* base,
                          uint32_t index_bytes,
                          uint64_t start_idx,
                          uint64_t count,
                          bool restart_enabled,
                          uint32_t restart_index,
                          uint32_t* out_min,
                          uint32_t* out_max) {
        if (index_bytes == 2u) {
            return scanSliceTyped<uint16_t>(base, start_idx, count,
                                            restart_enabled, restart_index,
                                            out_min, out_max);
        }
        if (index_bytes == 4u) {
            return scanSliceTyped<uint32_t>(base, start_idx, count,
                                            restart_enabled, restart_index,
                                            out_min, out_max);
        }
        return scanSliceTyped<uint8_t>(base, start_idx, count,
                                       restart_enabled, restart_index,
                                       out_min, out_max);
    }

    void removeFromByBufLocked(const Key& key) {
        auto bit = by_buf.find(key.ibo_mtl);
        if (bit == by_buf.end()) return;
        auto& keys = bit->second;
        for (size_t i = 0u; i < keys.size(); ++i) {
            if (keys[i] == key) {
                keys[i] = keys.back();
                keys.pop_back();
                break;
            }
        }
        if (keys.empty()) {
            by_buf.erase(bit);
        }
    }

    bool query(const void* ibo_mtl,
               uint32_t index_bytes,
               uint64_t index_offset,
               uint32_t index_count,
               bool restart_enabled,
               uint32_t restart_index,
               uint32_t* out_min,
               uint32_t* out_max) {
        if (!ibo_mtl || index_count == 0u || !out_min || !out_max) return false;
        if (index_bytes != 1u && index_bytes != 2u && index_bytes != 4u) return false;
        if ((index_offset % index_bytes) != 0u) return false;
        const auto* ibo = static_cast<const MTL::Buffer*>(ibo_mtl);
        if (ibo->storageMode() != MTL::StorageModeShared) return false;
        const uint8_t* base = static_cast<const uint8_t*>(
            const_cast<MTL::Buffer*>(ibo)->contents());
        if (!base) return false;
        const uint64_t len = static_cast<uint64_t>(ibo->length());
        const uint64_t byte_span = static_cast<uint64_t>(index_count) * index_bytes;
        if (index_offset > len || byte_span > len - index_offset) return false;

        const uint64_t start_idx = index_offset / index_bytes;
        const uint64_t total_indices = len / index_bytes;
        const uint32_t eff_restart = restart_enabled ? restart_index : 0u;

        const Key want{
            ibo_mtl,
            static_cast<uint64_t>(const_cast<MTL::Buffer*>(ibo)->gpuAddress()),
            len,
            index_bytes,
            restart_enabled ? 1u : 0u,
            eff_restart
        };

        std::lock_guard<std::mutex> lock(mutex);
        auto mit = by_key.find(want);
        std::list<Entry>::iterator it;
        if (mit == by_key.end()) {
            if (entries.size() >= kMaxEntries) {
                const Key victim_key = entries.back().key;
                by_key.erase(victim_key);
                removeFromByBufLocked(victim_key);
                entries.pop_back();
            }
            Entry e{};
            e.key = want;
            const uint64_t num_blocks = (total_indices + kBlockIndices - 1u) / kBlockIndices;
            e.blocks.resize(static_cast<size_t>(num_blocks));
            entries.push_front(std::move(e));
            it = entries.begin();
            by_key.emplace(want, it);
            by_buf[want.ibo_mtl].push_back(want);
        } else {
            it = mit->second;
            if (it != entries.begin()) {
                entries.splice(entries.begin(), entries, it);
            }
        }

        if (it->last_state != 0u && it->last_start == start_idx &&
            it->last_count == index_count) {
            if (it->last_state == 2u) {
                *out_min = it->last_min;
                *out_max = it->last_max;
                return true;
            }
            return false;
        }
        const bool is_full = (start_idx == 0u && index_count == total_indices);
        if (is_full && it->full_state != 0u) {
            if (it->full_state == 2u) {
                *out_min = it->full_min;
                *out_max = it->full_max;
                return true;
            }
            return false;
        }

        const uint64_t end_idx = start_idx + index_count;
        const uint64_t first_block = start_idx / kBlockIndices;
        const uint64_t last_block = (end_idx - 1u) / kBlockIndices;
        bool found = false;
        uint32_t mn = std::numeric_limits<uint32_t>::max();
        uint32_t mx = 0u;
        auto merge = [&](uint32_t bmn, uint32_t bmx) {
            if (bmn < mn) mn = bmn;
            if (bmx > mx) mx = bmx;
            found = true;
        };

        for (uint64_t b = first_block; b <= last_block; ++b) {
            const uint64_t b_start = b * kBlockIndices;
            const uint64_t b_end = std::min<uint64_t>(b_start + kBlockIndices, total_indices);
            if (start_idx <= b_start && end_idx >= b_end &&
                static_cast<size_t>(b) < it->blocks.size()) {
                BlockMinMax& bm = it->blocks[static_cast<size_t>(b)];
                if (bm.state == 0u) {
                    uint32_t bmn = 0u, bmx = 0u;
                    if (scanSlice(base, index_bytes, b_start, b_end - b_start,
                                  restart_enabled, eff_restart, &bmn, &bmx)) {
                        bm.min_idx = bmn;
                        bm.max_idx = bmx;
                        bm.state = 2u;
                    } else {
                        bm.state = 1u;
                    }
                }
                if (bm.state == 2u) merge(bm.min_idx, bm.max_idx);
            } else {
                const uint64_t s = std::max<uint64_t>(start_idx, b_start);
                const uint64_t e = std::min<uint64_t>(end_idx, b_end);
                uint32_t smn = 0u, smx = 0u;
                if (e > s && scanSlice(base, index_bytes, s, e - s,
                                       restart_enabled, eff_restart, &smn, &smx)) {
                    merge(smn, smx);
                }
            }
        }

        it->last_start = start_idx;
        it->last_count = index_count;
        it->last_state = found ? 2u : 1u;
        it->last_min = mn;
        it->last_max = mx;
        if (is_full) {
            it->full_state = it->last_state;
            it->full_min = mn;
            it->full_max = mx;
        }
        if (!found) return false;
        *out_min = mn;
        *out_max = mx;
        return true;
    }

    void invalidate(const void* mtl_buf) {
        if (!mtl_buf) return;
        std::lock_guard<std::mutex> lock(mutex);
        auto bit = by_buf.find(mtl_buf);
        if (bit == by_buf.end()) return;
        for (const Key& k : bit->second) {
            auto mit = by_key.find(k);
            if (mit != by_key.end()) {
                entries.erase(mit->second);
                by_key.erase(mit);
            }
        }
        by_buf.erase(bit);
        epoch.fetch_add(1u, std::memory_order_release);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        by_key.clear();
        by_buf.clear();
        entries.clear();
        epoch.fetch_add(1u, std::memory_order_release);
    }
};

static EngineIndexRangeCache& engIndexRangeCache() {
    static EngineIndexRangeCache* inst = new EngineIndexRangeCache();
    return *inst;
}

/* LRU cache of rotated whole-buffer IBOs for GL_LAST_VERTEX_CONVENTION
 * draws on GL_TRIANGLES / GL_LINES with Shared UInt16/UInt32 index buffers
 * and no active primitive restart. Eliminates per-draw CPU index rebuilds
 * on static/reused chunk buffers (e.g. Minecraft/Sodium). */
struct EngineProvokingLastIboCache {
    struct Key {
        const void* ibo_mtl = nullptr;
        uint64_t gpu_address = 0u;
        uint64_t length_bytes = 0u;
        uint32_t gl_mode = 0u;
        uint32_t elem_width = 0u;

        bool operator==(const Key& o) const {
            return ibo_mtl == o.ibo_mtl &&
                   gpu_address == o.gpu_address &&
                   length_bytes == o.length_bytes &&
                   gl_mode == o.gl_mode &&
                   elem_width == o.elem_width;
        }
    };

    struct KeyHash {
        size_t operator()(const Key& k) const {
            uint64_t h = 14695981039346656037ull;
            auto mix = [&](uint64_t v) {
                h ^= v;
                h *= 1099511628211ull;
            };
            mix(reinterpret_cast<uintptr_t>(k.ibo_mtl));
            mix(k.gpu_address);
            mix(k.length_bytes);
            mix((static_cast<uint64_t>(k.gl_mode) << 32) | k.elem_width);
            return static_cast<size_t>(h);
        }
    };

    struct Entry {
        Key key;
        MTL::Buffer* rotated = nullptr;
        uint64_t alloc_bytes = 0u;
        bool from_pool = false;
    };

    static constexpr size_t kMaxEntries = 512u;
    static constexpr uint64_t kMaxTotalBytes = 128ull * 1024ull * 1024ull;
    std::mutex mutex;
    std::list<Entry> entries;
    std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> index;
    std::unordered_map<const void*, std::vector<Key>> by_buf;
    uint64_t total_bytes = 0u;
    Key last_key{};
    MTL::Buffer* last_rotated = nullptr;
    bool has_last = false;

    void removeFromByBufLocked(const Key& key) {
        auto bit = by_buf.find(key.ibo_mtl);
        if (bit == by_buf.end()) return;
        auto& keys = bit->second;
        for (size_t i = 0u; i < keys.size(); ++i) {
            if (keys[i] == key) {
                keys[i] = keys.back();
                keys.pop_back();
                break;
            }
        }
        if (keys.empty()) {
            by_buf.erase(bit);
        }
    }

    static void releaseOrRecycle(MTL::Buffer* buf, bool from_pool) {
        if (!buf) return;
        if (from_pool && mgl::mglRenderSharedBufferPoolRecycle(buf)) {
            return;
        }
        buf->release();
    }

    void invalidate(const void* ibo_mtl) {
        if (!ibo_mtl) return;
        std::vector<std::pair<MTL::Buffer*, bool>> retired;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto bit = by_buf.find(ibo_mtl);
            if (bit == by_buf.end()) {
                return;
            }
            for (const Key& k : bit->second) {
                auto mit = index.find(k);
                if (mit != index.end()) {
                    auto it = mit->second;
                    if (has_last && it->key == last_key) {
                        has_last = false;
                        last_rotated = nullptr;
                    }
                    if (it->rotated) {
                        retired.emplace_back(it->rotated, it->from_pool);
                    }
                    total_bytes -= std::min(total_bytes, it->alloc_bytes);
                    entries.erase(it);
                    index.erase(mit);
                }
            }
            by_buf.erase(bit);
            if (has_last && last_key.ibo_mtl == ibo_mtl) {
                has_last = false;
                last_rotated = nullptr;
            }
        }
        for (const auto& r : retired) {
            releaseOrRecycle(r.first, r.second);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& e : entries) {
            if (e.rotated) e.rotated->release();
        }
        index.clear();
        by_buf.clear();
        entries.clear();
        total_bytes = 0u;
        has_last = false;
        last_rotated = nullptr;
    }

    MTL::Buffer* getOrBuild(MTL::Device* device,
                            MTL::Buffer* src_ibo,
                            uint32_t gl_mode,
                            uint32_t elem_width) {
        if (!device || !src_ibo) return nullptr;
        if (src_ibo->storageMode() != MTL::StorageModeShared) return nullptr;
        const uint8_t* src_bytes = static_cast<const uint8_t*>(src_ibo->contents());
        const uint64_t len = static_cast<uint64_t>(src_ibo->length());
        if (!src_bytes || len == 0u) return nullptr;
        const uint32_t prim_verts = (gl_mode == 0x0004u) ? 3u : 2u;
        const uint64_t prim_bytes = static_cast<uint64_t>(prim_verts) * elem_width;
        if (prim_bytes == 0u || len < prim_bytes) return nullptr;

        const Key want{
            src_ibo,
            static_cast<uint64_t>(src_ibo->gpuAddress()),
            len,
            gl_mode,
            elem_width
        };

        {
            std::lock_guard<std::mutex> lock(mutex);
            if (has_last && want == last_key && last_rotated) {
                last_rotated->retain();
                return last_rotated;
            }
            auto hit = index.find(want);
            if (hit != index.end()) {
                auto it = hit->second;
                if (it != entries.begin()) {
                    entries.splice(entries.begin(), entries, it);
                }
                if (it->rotated) {
                    last_key = want;
                    last_rotated = it->rotated;
                    has_last = true;
                    it->rotated->retain();
                }
                return it->rotated;
            }
        }

        const uint64_t full_len = (len / prim_bytes) * prim_bytes;
        bool from_pool = false;
        MTL::Buffer* rotated = mgl::mglRenderSharedBufferPoolAcquire(
            device, static_cast<size_t>(full_len), MTL::ResourceStorageModeShared);
        if (rotated) {
            from_pool = true;
        } else {
            rotated = device->newBuffer(
                static_cast<NS::UInteger>(full_len), MTL::ResourceStorageModeShared);
        }
        if (!rotated) return nullptr;
        const uint64_t alloc_bytes = static_cast<uint64_t>(rotated->length());
        uint8_t* dst_bytes = static_cast<uint8_t*>(rotated->contents());
        if (!dst_bytes) {
            releaseOrRecycle(rotated, from_pool);
            return nullptr;
        }
        const uint64_t num_prims = full_len / prim_bytes;
        if (prim_verts == 3u) {
            if (elem_width == 2u) {
                const auto* s = reinterpret_cast<const uint16_t*>(src_bytes);
                auto* d = reinterpret_cast<uint16_t*>(dst_bytes);
                for (uint64_t t = 0u; t < num_prims; ++t) {
                    const uint64_t b = t * 3u;
                    d[b + 0u] = s[b + 2u];
                    d[b + 1u] = s[b + 0u];
                    d[b + 2u] = s[b + 1u];
                }
            } else {
                const auto* s = reinterpret_cast<const uint32_t*>(src_bytes);
                auto* d = reinterpret_cast<uint32_t*>(dst_bytes);
                for (uint64_t t = 0u; t < num_prims; ++t) {
                    const uint64_t b = t * 3u;
                    d[b + 0u] = s[b + 2u];
                    d[b + 1u] = s[b + 0u];
                    d[b + 2u] = s[b + 1u];
                }
            }
        } else {
            if (elem_width == 2u) {
                const auto* s = reinterpret_cast<const uint16_t*>(src_bytes);
                auto* d = reinterpret_cast<uint16_t*>(dst_bytes);
                for (uint64_t l = 0u; l < num_prims; ++l) {
                    const uint64_t b = l * 2u;
                    d[b + 0u] = s[b + 1u];
                    d[b + 1u] = s[b + 0u];
                }
            } else {
                const auto* s = reinterpret_cast<const uint32_t*>(src_bytes);
                auto* d = reinterpret_cast<uint32_t*>(dst_bytes);
                for (uint64_t l = 0u; l < num_prims; ++l) {
                    const uint64_t b = l * 2u;
                    d[b + 0u] = s[b + 1u];
                    d[b + 1u] = s[b + 0u];
                }
            }
        }

        std::vector<std::pair<MTL::Buffer*, bool>> evicted;
        MTL::Buffer* ret = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto hit = index.find(want);
            if (hit != index.end()) {
                auto it = hit->second;
                if (it != entries.begin()) {
                    entries.splice(entries.begin(), entries, it);
                }
                if (it->rotated) {
                    last_key = want;
                    last_rotated = it->rotated;
                    has_last = true;
                    it->rotated->retain();
                }
                ret = it->rotated;
                evicted.emplace_back(rotated, from_pool);
            } else {
                while (!entries.empty() &&
                       (entries.size() >= kMaxEntries ||
                        total_bytes + alloc_bytes > kMaxTotalBytes)) {
                    Entry& back = entries.back();
                    if (has_last && back.key == last_key) {
                        has_last = false;
                        last_rotated = nullptr;
                    }
                    if (back.rotated) {
                        evicted.emplace_back(back.rotated, back.from_pool);
                    }
                    total_bytes -= std::min(total_bytes, back.alloc_bytes);
                    removeFromByBufLocked(back.key);
                    index.erase(back.key);
                    entries.pop_back();
                }
                entries.push_front(Entry{want, rotated, alloc_bytes, from_pool});
                index.emplace(want, entries.begin());
                by_buf[want.ibo_mtl].push_back(want);
                total_bytes += alloc_bytes;
                last_key = want;
                last_rotated = rotated;
                has_last = true;
                rotated->retain();
                ret = rotated;
            }
        }
        for (const auto& e : evicted) {
            releaseOrRecycle(e.first, e.second);
        }
        return ret;
    }
};

static EngineProvokingLastIboCache& engProvokingLastIboCache() {
    static EngineProvokingLastIboCache* inst = new EngineProvokingLastIboCache();
    return *inst;
}

static bool engUmaCpuCopyBuffer(void* /*user*/,
                                const void* src_mtl,
                                uint64_t src_off,
                                const void* dst_mtl,
                                uint64_t dst_off,
                                uint64_t size) {
    if (!g_uma_zero_blit.load(std::memory_order_relaxed)) return false;
    if (!dst_mtl || size == 0u) return false;
    auto* dst = const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(dst_mtl));
    if (dst->storageMode() != MTL::StorageModeShared) return false;
    uint8_t* dst_base = static_cast<uint8_t*>(dst->contents());
    if (!dst_base) return false;
    const uint64_t dst_len = static_cast<uint64_t>(dst->length());
    if (dst_off > dst_len || size > dst_len - dst_off) return false;
    if (!src_mtl) {
        std::memset(dst_base + dst_off,
                    static_cast<uint8_t>(src_off & 0xFFu),
                    static_cast<size_t>(size));
        engIndexRangeCache().invalidate(dst_mtl);
        engProvokingLastIboCache().invalidate(dst_mtl);
        return true;
    }
    auto* src = const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(src_mtl));
    if (src->storageMode() != MTL::StorageModeShared) return false;
    const uint8_t* src_base = static_cast<const uint8_t*>(src->contents());
    if (!src_base) return false;
    const uint64_t src_len = static_cast<uint64_t>(src->length());
    if (src_off > src_len || size > src_len - src_off) return false;
    std::memmove(dst_base + dst_off, src_base + src_off, static_cast<size_t>(size));
    engIndexRangeCache().invalidate(dst_mtl);
    engProvokingLastIboCache().invalidate(dst_mtl);
    return true;
}

static void* engTextureBackingBuffer(void* /*user*/, const void* tex_mtl) {
    if (!tex_mtl) return nullptr;
    return const_cast<MTL::Buffer*>(
        static_cast<const MTL::Texture*>(tex_mtl)->buffer());
}

static bool engEncoderLabelsEnabled() {
    static const bool enabled = envFlagTrueDefault("MGL_ENCODER_LABELS", true);
    return enabled;
}

static bool engQueryIndexRange(void* /*user*/,
                               const void* ibo_mtl,
                               uint32_t index_bytes,
                               uint64_t index_offset,
                               uint32_t index_count,
                               bool restart_enabled,
                               uint32_t restart_index,
                               uint32_t* out_min_index,
                               uint32_t* out_max_index) {
    if (!ibo_mtl || index_count == 0u || !out_min_index || !out_max_index) return false;
    EngineIndexRangeCache& cache = engIndexRangeCache();
    struct FastIdxCacheSlot {
        const void* ibo_mtl = nullptr;
        uint64_t index_offset = 0u;
        uint64_t epoch = 0u;
        uint32_t index_count = 0u;
        uint32_t restart_index = 0u;
        uint32_t min_idx = 0u;
        uint32_t max_idx = 0u;
        uint8_t index_bytes = 0u;
        uint8_t restart_enabled = 0u;
        uint8_t found = 0u;
    };
    static constexpr size_t kFastIdxSlots = 64u;
    thread_local FastIdxCacheSlot tl_fast[kFastIdxSlots];
    const uint32_t eff_restart = restart_enabled ? restart_index : 0u;
    const uint8_t eff_rst_en = restart_enabled ? 1u : 0u;
    const uint64_t cur_epoch = cache.epoch.load(std::memory_order_acquire);
    const size_t slot_idx =
        ((reinterpret_cast<uintptr_t>(ibo_mtl) >> 4) ^
         (index_offset * 0x9e3779b1u) ^
         (static_cast<uint64_t>(index_count) * 0x85ebca77u)) &
        (kFastIdxSlots - 1u);
    FastIdxCacheSlot& slot = tl_fast[slot_idx];
    if (slot.epoch == cur_epoch &&
        slot.ibo_mtl == ibo_mtl &&
        slot.index_offset == index_offset &&
        slot.index_count == index_count &&
        slot.index_bytes == static_cast<uint8_t>(index_bytes) &&
        slot.restart_enabled == eff_rst_en &&
        slot.restart_index == eff_restart) {
        if (slot.found) {
            *out_min_index = slot.min_idx;
            *out_max_index = slot.max_idx;
            return true;
        }
        return false;
    }
    uint32_t mn = 0u, mx = 0u;
    const bool ok = cache.query(ibo_mtl, index_bytes, index_offset,
                                index_count, restart_enabled,
                                restart_index, &mn, &mx);
    if (ok && cache.epoch.load(std::memory_order_acquire) == cur_epoch) {
        slot.ibo_mtl = ibo_mtl;
        slot.index_offset = index_offset;
        slot.epoch = cur_epoch;
        slot.index_count = index_count;
        slot.restart_index = eff_restart;
        slot.min_idx = mn;
        slot.max_idx = mx;
        slot.index_bytes = static_cast<uint8_t>(index_bytes);
        slot.restart_enabled = eff_rst_en;
        slot.found = 1u;
    }
    if (!ok) return false;
    *out_min_index = mn;
    *out_max_index = mx;
    return true;
}

static void engInvalidateIndexRange(void* /*user*/, const void* buf_mtl) {
    engIndexRangeCache().invalidate(buf_mtl);
    engProvokingLastIboCache().invalidate(buf_mtl);
}

struct EngineDepthStencilFaceKey {
    uint32_t compare_func = 0u;
    uint32_t fail_op = 0u;
    uint32_t depth_fail_op = 0u;
    uint32_t pass_op = 0u;
    uint32_t read_mask = 0u;
    uint32_t write_mask = 0u;

    bool operator==(const EngineDepthStencilFaceKey& o) const noexcept {
        return compare_func == o.compare_func && fail_op == o.fail_op &&
               depth_fail_op == o.depth_fail_op && pass_op == o.pass_op &&
               read_mask == o.read_mask && write_mask == o.write_mask;
    }
};

struct EngineDepthStencilCacheKey {
    uint32_t depth_test_enable = 0u;
    uint32_t depth_write_enable = 0u;
    uint32_t depth_func = 0x0207u;
    uint32_t stencil_test_enable = 0u;
    EngineDepthStencilFaceKey front{};
    EngineDepthStencilFaceKey back{};

    bool operator==(const EngineDepthStencilCacheKey& o) const noexcept {
        return depth_test_enable == o.depth_test_enable &&
               depth_write_enable == o.depth_write_enable &&
               depth_func == o.depth_func &&
               stencil_test_enable == o.stencil_test_enable &&
               (!stencil_test_enable || (front == o.front && back == o.back));
    }
};

struct EngineDepthStencilCacheKeyHash {
    size_t operator()(const EngineDepthStencilCacheKey& k) const noexcept {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
            h ^= h >> 33;
        };
        mix((static_cast<uint64_t>(k.depth_func) << 16) |
            (static_cast<uint64_t>(k.depth_test_enable) << 2) |
            (static_cast<uint64_t>(k.depth_write_enable) << 1) |
            k.stencil_test_enable);
        if (k.stencil_test_enable) {
            mix((static_cast<uint64_t>(k.front.compare_func) << 32) | k.front.fail_op);
            mix((static_cast<uint64_t>(k.front.depth_fail_op) << 32) | k.front.pass_op);
            mix((static_cast<uint64_t>(k.front.read_mask) << 32) | k.front.write_mask);
            mix((static_cast<uint64_t>(k.back.compare_func) << 32) | k.back.fail_op);
            mix((static_cast<uint64_t>(k.back.depth_fail_op) << 32) | k.back.pass_op);
            mix((static_cast<uint64_t>(k.back.read_mask) << 32) | k.back.write_mask);
        }
        return static_cast<size_t>(h);
    }
};

struct EngineDepthStencilCache {
    static constexpr size_t kMaxStates = 512u;
    struct Entry {
        MTL::DepthStencilState* state = nullptr;
        std::list<EngineDepthStencilCacheKey>::iterator lru_it;
    };
    std::mutex mutex;
    std::unordered_map<EngineDepthStencilCacheKey, Entry, EngineDepthStencilCacheKeyHash> states;
    std::list<EngineDepthStencilCacheKey> lru;
    std::deque<std::pair<uint64_t, MTL::DepthStencilState*>> deferred_releases;

    void drainDeferred(uint64_t completed_tl) {
        std::vector<MTL::DepthStencilState*> to_release;
        {
            std::lock_guard<std::mutex> lock(mutex);
            while (!deferred_releases.empty() &&
                   deferred_releases.front().first <= completed_tl) {
                to_release.push_back(deferred_releases.front().second);
                deferred_releases.pop_front();
            }
        }
        for (auto* s : to_release) {
            if (s) s->release();
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& kv : states) {
            if (kv.second.state) kv.second.state->release();
        }
        states.clear();
        lru.clear();
        for (auto& item : deferred_releases) {
            if (item.second) item.second->release();
        }
        deferred_releases.clear();
    }
};

EngineDepthStencilCache& engDepthStencilCache() {
    static EngineDepthStencilCache* instance = new EngineDepthStencilCache();
    return *instance;
}

struct EngineProgramFunctions {
    MTL::Function* vs = nullptr;
    MTL::Function* fs = nullptr;
    MTL::Function* vs_lod_bias = nullptr;
    MTL::Function* fs_lod_bias = nullptr;
    MTL::Function* vs_reduction[2] = {};
    MTL::Function* fs_reduction[2] = {};
    MTL::Function* vs_point_size[4] = {};
    MTL::Function* fs_fp16[8] = {};
    MTL::Function* fs_adv_blend[2][15] = {};
    MTL::Function* fs_no_depth = nullptr;
    MTL::Function* fs_a2c[2] = {};
    std::unordered_map<uint64_t, MTL::Function*> fs_logic_op;
    MTL::Function* cs = nullptr;
    uint32_t local_size_x = 1u;
    uint32_t local_size_y = 1u;
    uint32_t local_size_z = 1u;
    uint32_t threadgroup_memory_length = 0u;
    uint32_t tess_attrib_index[32] = {};
    uint32_t tess_attrib_format[32] = {};
    uint32_t tess_attrib_offset[32] = {};
};

struct ProgramRegistry {
    std::mutex mutex;
    std::unordered_map<uint64_t, EngineProgramFunctions> entries;

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& kv : entries) {
            if (kv.second.vs) kv.second.vs->release();
            if (kv.second.fs) kv.second.fs->release();
            if (kv.second.vs_lod_bias) kv.second.vs_lod_bias->release();
            if (kv.second.fs_lod_bias) kv.second.fs_lod_bias->release();
            for (uint32_t lb = 0u; lb < 2u; ++lb) {
                if (kv.second.vs_reduction[lb]) kv.second.vs_reduction[lb]->release();
                if (kv.second.fs_reduction[lb]) kv.second.fs_reduction[lb]->release();
            }
            for (uint32_t ps = 0u; ps < 4u; ++ps) {
                if (kv.second.vs_point_size[ps]) kv.second.vs_point_size[ps]->release();
            }
            for (uint32_t fp = 0u; fp < 8u; ++fp) {
                if (kv.second.fs_fp16[fp]) kv.second.fs_fp16[fp]->release();
            }
            for (uint32_t nd = 0u; nd < 2u; ++nd) {
                for (uint32_t ab = 0u; ab < 15u; ++ab) {
                    if (kv.second.fs_adv_blend[nd][ab]) kv.second.fs_adv_blend[nd][ab]->release();
                }
                if (kv.second.fs_a2c[nd]) kv.second.fs_a2c[nd]->release();
            }
            if (kv.second.fs_no_depth) kv.second.fs_no_depth->release();
            for (auto& lk : kv.second.fs_logic_op) {
                if (lk.second) lk.second->release();
            }
            if (kv.second.cs) kv.second.cs->release();
        }
        entries.clear();
    }
};

ProgramRegistry& engProgramRegistry() {
    static ProgramRegistry* instance = new ProgramRegistry();
    return *instance;
}

struct EngineRenderPsoCacheKey {
    uint64_t program_hash = 0u;
    uint64_t vertex_hash = 0u;
    uint64_t framebuffer_hash = 0u;
    uint64_t blend_hash = 0u;
    uint32_t raster_flags = 0u;
    uint32_t samples = 1u;
    uint32_t default_color_pf = 0u;
    uint8_t  is_mesh_gs = 0u;
    uint8_t  is_depth_only = 0u;
    uint8_t  input_topology = 0u;
    uint8_t  ds_omit_mask = 0u;

    bool operator==(const EngineRenderPsoCacheKey& o) const noexcept {
        return program_hash == o.program_hash &&
               vertex_hash == o.vertex_hash &&
               framebuffer_hash == o.framebuffer_hash &&
               blend_hash == o.blend_hash &&
               raster_flags == o.raster_flags &&
               samples == o.samples &&
               default_color_pf == o.default_color_pf &&
               is_mesh_gs == o.is_mesh_gs &&
               is_depth_only == o.is_depth_only &&
               input_topology == o.input_topology &&
               ds_omit_mask == o.ds_omit_mask;
    }
};

struct EngineRenderPsoCacheKeyHash {
    size_t operator()(const EngineRenderPsoCacheKey& k) const noexcept {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
            h ^= h >> 33;
        };
        mix(k.program_hash);
        mix(k.vertex_hash);
        mix(k.framebuffer_hash);
        mix(k.blend_hash);
        mix((static_cast<uint64_t>(k.raster_flags) << 32) | k.samples);
        mix((static_cast<uint64_t>(k.default_color_pf) << 32) |
            (static_cast<uint64_t>(k.ds_omit_mask) << 24) |
            (static_cast<uint64_t>(k.input_topology) << 16) |
            (static_cast<uint64_t>(k.is_mesh_gs) << 8) | k.is_depth_only);
        return static_cast<size_t>(h);
    }
};

struct EnginePipelineCache {
    static constexpr size_t kMaxRenderPsos = 2048u;
    static constexpr size_t kMaxExtraRenderPsos = 512u;
    struct RenderPsoEntry {
        MTL::RenderPipelineState* pso = nullptr;
        uint64_t prog_key = 0u;
        uint64_t fs_key = 0u;
        std::list<EngineRenderPsoCacheKey>::iterator lru_it;
    };
    struct ExtraPsoEntry {
        MTL::RenderPipelineState* pso = nullptr;
        uint64_t prog_key = 0u;
        uint64_t fs_key = 0u;
        std::list<uint64_t>::iterator lru_it;
    };

    std::mutex mutex;
    std::unordered_map<EngineRenderPsoCacheKey, RenderPsoEntry, EngineRenderPsoCacheKeyHash> render_psos;
    std::list<EngineRenderPsoCacheKey> render_lru;
    std::unordered_map<uint64_t, ExtraPsoEntry> extra_render_psos;
    std::list<uint64_t> extra_lru;
    std::unordered_map<uint64_t, MTL::ComputePipelineState*> compute_psos;
    std::deque<std::pair<uint64_t, NS::Object*>> deferred_releases;
    MTL::RenderPipelineState* safe_fallback_pso = nullptr;
    MTL::Library* scaled_blit_lib = nullptr;
    std::unordered_map<uint32_t, MTL::RenderPipelineState*> scaled_blit_psos;
    MTL::SamplerState* scaled_blit_samplers[2] = {nullptr, nullptr};
    MTL::Library* clear_lib = nullptr;
    std::unordered_map<uint64_t, MTL::RenderPipelineState*> clear_psos;
    std::unordered_map<uint32_t, MTL::DepthStencilState*> clear_ds_states;
    MTL::Library* blit_lib = nullptr;
    std::unordered_map<uint64_t, MTL::RenderPipelineState*> blit_psos;

    void drainDeferred(uint64_t completed_tl) {
        std::vector<NS::Object*> to_release;
        {
            std::lock_guard<std::mutex> lock(mutex);
            while (!deferred_releases.empty() &&
                   deferred_releases.front().first <= completed_tl) {
                to_release.push_back(deferred_releases.front().second);
                deferred_releases.pop_front();
            }
        }
        for (auto* obj : to_release) {
            if (obj) obj->release();
        }
    }

    void purgeProgram(uint64_t prog_key, uint64_t retire_after) {
        if (prog_key == 0u) return;
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = render_psos.begin(); it != render_psos.end(); ) {
            if (it->second.prog_key == prog_key || it->second.fs_key == prog_key) {
                if (it->second.pso) deferred_releases.emplace_back(retire_after, it->second.pso);
                render_lru.erase(it->second.lru_it);
                it = render_psos.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = extra_render_psos.begin(); it != extra_render_psos.end(); ) {
            if (it->second.prog_key == prog_key || it->second.fs_key == prog_key) {
                if (it->second.pso) deferred_releases.emplace_back(retire_after, it->second.pso);
                extra_lru.erase(it->second.lru_it);
                it = extra_render_psos.erase(it);
            } else {
                ++it;
            }
        }
        auto cit = compute_psos.find(prog_key);
        if (cit != compute_psos.end()) {
            if (cit->second) deferred_releases.emplace_back(retire_after, cit->second);
            compute_psos.erase(cit);
        }
    }

    MTL::RenderPipelineState* findExtraLocked(uint64_t key) {
        auto it = extra_render_psos.find(key);
        if (it == extra_render_psos.end()) return nullptr;
        extra_lru.splice(extra_lru.begin(), extra_lru, it->second.lru_it);
        return it->second.pso;
    }

    MTL::RenderPipelineState* insertExtraLocked(uint64_t key,
                                                MTL::RenderPipelineState* pso,
                                                uint64_t prog_key,
                                                uint64_t fs_key,
                                                uint64_t retire_after) {
        auto it = extra_render_psos.find(key);
        if (it != extra_render_psos.end()) {
            pso->release();
            extra_lru.splice(extra_lru.begin(), extra_lru, it->second.lru_it);
            return it->second.pso;
        }
        extra_lru.push_front(key);
        extra_render_psos.emplace(key, ExtraPsoEntry{pso, prog_key, fs_key, extra_lru.begin()});
        while (extra_render_psos.size() > kMaxExtraRenderPsos && !extra_lru.empty()) {
            const uint64_t victim = extra_lru.back();
            extra_lru.pop_back();
            auto vit = extra_render_psos.find(victim);
            if (vit != extra_render_psos.end()) {
                if (vit->second.pso) deferred_releases.emplace_back(retire_after, vit->second.pso);
                extra_render_psos.erase(vit);
            }
        }
        return pso;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& kv : render_psos) {
            if (kv.second.pso) kv.second.pso->release();
        }
        render_psos.clear();
        render_lru.clear();
        for (auto& kv : extra_render_psos) {
            if (kv.second.pso) kv.second.pso->release();
        }
        extra_render_psos.clear();
        extra_lru.clear();
        for (auto& item : deferred_releases) {
            if (item.second) item.second->release();
        }
        deferred_releases.clear();
        if (safe_fallback_pso) {
            safe_fallback_pso->release();
            safe_fallback_pso = nullptr;
        }
        for (auto& kv : compute_psos) {
            if (kv.second) kv.second->release();
        }
        compute_psos.clear();
        for (auto& kv : scaled_blit_psos) {
            if (kv.second) kv.second->release();
        }
        scaled_blit_psos.clear();
        for (int i = 0; i < 2; ++i) {
            if (scaled_blit_samplers[i]) {
                scaled_blit_samplers[i]->release();
                scaled_blit_samplers[i] = nullptr;
            }
        }
        if (scaled_blit_lib) {
            scaled_blit_lib->release();
            scaled_blit_lib = nullptr;
        }
        for (auto& kv : clear_psos) {
            if (kv.second) kv.second->release();
        }
        clear_psos.clear();
        for (auto& kv : clear_ds_states) {
            if (kv.second) kv.second->release();
        }
        clear_ds_states.clear();
        if (clear_lib) {
            clear_lib->release();
            clear_lib = nullptr;
        }
        for (auto& kv : blit_psos) {
            if (kv.second) kv.second->release();
        }
        blit_psos.clear();
        if (blit_lib) {
            blit_lib->release();
            blit_lib = nullptr;
        }
    }
};

EnginePipelineCache& engPipelineCache() {
    static EnginePipelineCache* instance = new EnginePipelineCache();
    return *instance;
}

struct BinaryArchiveCache {
    /* The archive is reserialized in full on exit, so its size is the exit
     * latency. An oversized file is discarded at load and rebuilt. */
    static constexpr uint64_t kMaxArchiveBytes = 16ull * 1024 * 1024;
    static constexpr uint32_t kMaxSessionAdds = 2048u;

    std::mutex mutex;
    MTL::BinaryArchive* archive = nullptr;
    std::string path;
    bool has_entries = false;
    uint32_t session_adds = 0u;
    bool dirty = false;

    void init(MTL::Device* device) {
        if (!device || !envFlagTrueDefault("MGL_PSO_CACHE", true)) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (archive) return;
        char schema[64];
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
        std::snprintf(schema, sizeof(schema), "pso-asan-air%u",
                      static_cast<unsigned>(MGL_AIR_CODEGEN_EPOCH));
#elif __has_feature(thread_sanitizer)
        std::snprintf(schema, sizeof(schema), "pso-tsan-air%u",
                      static_cast<unsigned>(MGL_AIR_CODEGEN_EPOCH));
#else
        std::snprintf(schema, sizeof(schema), "pso-air%u",
                      static_cast<unsigned>(MGL_AIR_CODEGEN_EPOCH));
#endif
#else
        std::snprintf(schema, sizeof(schema), "pso-air%u",
                      static_cast<unsigned>(MGL_AIR_CODEGEN_EPOCH));
#endif
        char archive_path[PATH_MAX];
        if (mglPipelineCacheArchiveKey(device, schema, archive_path, sizeof(archive_path)) != 0 ||
            archive_path[0] == '\0') {
            return;
        }
        path = archive_path;

        MTL::BinaryArchiveDescriptor* desc = MTL::BinaryArchiveDescriptor::alloc()->init();
        if (!desc) return;
        struct stat st {};
        bool exists = (::stat(path.c_str(), &st) == 0 && st.st_size > 0);
        if (exists && static_cast<uint64_t>(st.st_size) > kMaxArchiveBytes) {
            (void)mglPipelineCacheArchiveRemove(path.c_str());
            exists = false;
        }
        bool loaded_from_disk = false;
        NS::Error* err = nullptr;
        if (exists) {
            NS::URL* url = NS::URL::fileURLWithPath(
                NS::String::string(path.c_str(), NS::UTF8StringEncoding));
            desc->setUrl(url);
            archive = device->newBinaryArchive(desc, &err);
            if (archive) loaded_from_disk = true;
        }
        if (!archive) {
            desc->setUrl(nullptr);
            err = nullptr;
            archive = device->newBinaryArchive(desc, &err);
        }
        desc->release();
        has_entries = loaded_from_disk;
        session_adds = 0u;
        dirty = false;
    }

    MTL::BinaryArchive* retainArchive() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive) return nullptr;
        archive->retain();
        return archive;
    }

    void addRender(const MTL::RenderPipelineDescriptor* desc) {
        if (!desc) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive || session_adds >= kMaxSessionAdds) return;
        NS::Error* err = nullptr;
        if (archive->addRenderPipelineFunctions(desc, &err)) {
            session_adds++;
            has_entries = true;
            dirty = true;
        }
    }

    void addMesh(const MTL::MeshRenderPipelineDescriptor* desc) {
        if (!desc) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive || session_adds >= kMaxSessionAdds) return;
        NS::Error* err = nullptr;
        if (archive->addMeshRenderPipelineFunctions(desc, &err)) {
            session_adds++;
            has_entries = true;
            dirty = true;
        }
    }

    void addCompute(const MTL::ComputePipelineDescriptor* desc) {
        if (!desc) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive || session_adds >= kMaxSessionAdds) return;
        NS::Error* err = nullptr;
        if (archive->addComputePipelineFunctions(desc, &err)) {
            session_adds++;
            has_entries = true;
            dirty = true;
        }
    }

    MTL::RenderPipelineState* createRenderPSO(MTL::Device* device,
                                              MTL::RenderPipelineDescriptor* desc,
                                              bool allow_archive,
                                              NS::Error** err_out) {
        if (!device || !desc) return nullptr;
        MTL::BinaryArchive* arch = nullptr;
        bool can_add = false;
        if (allow_archive) {
            std::lock_guard<std::mutex> lock(mutex);
            if (archive) {
                can_add = (session_adds < kMaxSessionAdds);
                if (has_entries) {
                    archive->retain();
                    arch = archive;
                }
            }
        }
        MTL::RenderPipelineState* pso = nullptr;
        NS::Error* err = nullptr;
        if (arch) {
            desc->setBinaryArchives(NS::Array::array(arch));
            pso = device->newRenderPipelineState(
                desc, MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
            desc->setBinaryArchives(nullptr);
            arch->release();
        }
        if (!pso) {
            err = nullptr;
            pso = device->newRenderPipelineState(desc, &err);
            if (pso && can_add) {
                addRender(desc);
            }
        }
        if (err_out) *err_out = err;
        return pso;
    }

    MTL::RenderPipelineState* createMeshPSO(MTL::Device* device,
                                            MTL::MeshRenderPipelineDescriptor* desc,
                                            NS::Error** err_out) {
        if (!device || !desc) return nullptr;
        MTL::BinaryArchive* arch = nullptr;
        bool can_add = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (archive) {
                can_add = (session_adds < kMaxSessionAdds);
                if (has_entries) {
                    archive->retain();
                    arch = archive;
                }
            }
        }
        MTL::RenderPipelineState* pso = nullptr;
        NS::Error* err = nullptr;
        if (arch) {
            desc->setBinaryArchives(NS::Array::array(arch));
            pso = device->newRenderPipelineState(
                desc, MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
            desc->setBinaryArchives(nullptr);
            arch->release();
        }
        if (!pso) {
            err = nullptr;
            pso = device->newRenderPipelineState(
                desc, MTL::PipelineOptionNone, nullptr, &err);
            if (pso && can_add) {
                addMesh(desc);
            }
        }
        if (err_out) *err_out = err;
        return pso;
    }

    MTL::ComputePipelineState* createComputePSO(MTL::Device* device,
                                                MTL::ComputePipelineDescriptor* desc,
                                                NS::Error** err_out) {
        if (!device || !desc) return nullptr;
        MTL::BinaryArchive* arch = nullptr;
        bool can_add = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (archive) {
                can_add = (session_adds < kMaxSessionAdds);
                if (has_entries) {
                    archive->retain();
                    arch = archive;
                }
            }
        }
        MTL::ComputePipelineState* pso = nullptr;
        NS::Error* err = nullptr;
        if (arch) {
            desc->setBinaryArchives(NS::Array::array(arch));
            pso = device->newComputePipelineState(
                desc, MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
            desc->setBinaryArchives(nullptr);
            arch->release();
        }
        if (!pso) {
            err = nullptr;
            pso = device->newComputePipelineState(
                desc, MTL::PipelineOptionNone, nullptr, &err);
            if (pso && can_add) {
                addCompute(desc);
            }
        }
        if (err_out) *err_out = err;
        return pso;
    }

    void flushAndClear() {
        std::lock_guard<std::mutex> lock(mutex);
        if (archive) {
            if (dirty && !path.empty()) {
                NS::URL* url = NS::URL::fileURLWithPath(
                    NS::String::string(path.c_str(), NS::UTF8StringEncoding));
                NS::Error* err = nullptr;
                (void)archive->serializeToURL(url, &err);
            }
            archive->release();
            archive = nullptr;
        }
        has_entries = false;
        session_adds = 0u;
        dirty = false;
    }
};

BinaryArchiveCache& engBinaryArchiveCache() {
    static BinaryArchiveCache* instance = new BinaryArchiveCache();
    return *instance;
}

struct EnginePresentState {
    std::mutex mutex;
    std::deque<MTL::Drawable*> queue;

    void set(MTL::Drawable* d) {
        if (!d) return;
        d->retain();
        std::lock_guard<std::mutex> lock(mutex);
        queue.push_back(d);
    }

    MTL::Drawable* take() {
        std::lock_guard<std::mutex> lock(mutex);
        if (queue.empty()) return nullptr;
        MTL::Drawable* d = queue.front();
        queue.pop_front();
        return d;
    }

    void clear() {
        std::deque<MTL::Drawable*> old;
        {
            std::lock_guard<std::mutex> lock(mutex);
            old.swap(queue);
        }
        for (MTL::Drawable* d : old) {
            if (d) d->release();
        }
    }
};

EnginePresentState& engPresentState() {
    static EnginePresentState* instance = new EnginePresentState();
    return *instance;
}

struct EngineDefaultFBState {
    std::mutex mutex;
    MTL::Texture* color = nullptr;
    MTL::Texture* depth = nullptr;
    MTL::Texture* stencil = nullptr;
    uint32_t cached_width = 0u;
    uint32_t cached_height = 0u;
    MTL::PixelFormat cached_color_format = MTL::PixelFormatBGRA8Unorm;
    MTL::PixelFormat configured_depth_format = MTL::PixelFormatDepth32Float_Stencil8;
    MTL::PixelFormat configured_stencil_format = MTL::PixelFormatStencil8;
    std::atomic<uint64_t> epoch{1u};

    void setFormats(MTL::PixelFormat color_pf,
                    MTL::PixelFormat depth_pf,
                    MTL::PixelFormat stencil_pf) {
        MTL::Texture* old_d = nullptr;
        MTL::Texture* old_s = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (color_pf != MTL::PixelFormatInvalid) {
                cached_color_format = color_pf;
            }
            if (configured_depth_format != depth_pf ||
                configured_stencil_format != stencil_pf) {
                configured_depth_format = depth_pf;
                configured_stencil_format = stencil_pf;
                old_d = depth;
                old_s = stencil;
                depth = nullptr;
                stencil = nullptr;
                epoch.fetch_add(1u, std::memory_order_release);
            }
        }
        if (old_d) old_d->release();
        if (old_s) old_s->release();
    }

    void set(MTL::Texture* c, MTL::Texture* d, MTL::Texture* s) {
        if (c) c->retain();
        if (d) d->retain();
        if (s) s->retain();
        MTL::Texture* old_c = nullptr;
        MTL::Texture* old_d = nullptr;
        MTL::Texture* old_s = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            old_c = color; color = c;
            old_d = depth; depth = d;
            old_s = stencil; stencil = s;
            if (c) {
                cached_width = static_cast<uint32_t>(c->width());
                cached_height = static_cast<uint32_t>(c->height());
                cached_color_format = c->pixelFormat();
            } else if (!d && !s) {
                cached_width = 0u;
                cached_height = 0u;
            }
            epoch.fetch_add(1u, std::memory_order_release);
        }
        if (old_c) old_c->release();
        if (old_d) old_d->release();
        if (old_s) old_s->release();
    }

    void setColor(MTL::Texture* c) {
        MTL::Texture* old_c = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (color == c) return;
            if (c) {
                c->retain();
                cached_width = static_cast<uint32_t>(c->width());
                cached_height = static_cast<uint32_t>(c->height());
                cached_color_format = c->pixelFormat();
            }
            old_c = color;
            color = c;
            epoch.fetch_add(1u, std::memory_order_release);
        }
        if (old_c) old_c->release();
    }

    void ensureDepthStencil(MTL::Device* device, uint32_t w, uint32_t h,
                            bool need_depth = true, bool need_stencil = true) {
        if (!device || w == 0u || h == 0u) return;
        if (!need_depth && !need_stencil) return;

        MTL::PixelFormat want_d = MTL::PixelFormatInvalid;
        MTL::PixelFormat want_s = MTL::PixelFormatInvalid;
        {
            std::lock_guard<std::mutex> lock(mutex);
            const bool have_d = (!need_depth) ||
                                (depth &&
                                 static_cast<uint32_t>(depth->width()) == w &&
                                 static_cast<uint32_t>(depth->height()) == h);
            const bool have_s = (!need_stencil) ||
                                (stencil &&
                                 static_cast<uint32_t>(stencil->width()) == w &&
                                 static_cast<uint32_t>(stencil->height()) == h);
            if (have_d && have_s) {
                return;
            }
            want_d = configured_depth_format;
            want_s = configured_stencil_format;
        }

        const bool packed_want =
            (want_d == MTL::PixelFormatDepth32Float_Stencil8 ||
             want_d == MTL::PixelFormatDepth24Unorm_Stencil8);
        MTL::PixelFormat target_pf = MTL::PixelFormatInvalid;
        bool target_is_depth = false;
        bool target_is_stencil = false;
        if (need_depth && need_stencil) {
            target_pf = packed_want ? want_d : MTL::PixelFormatDepth32Float_Stencil8;
            target_is_depth = true;
            target_is_stencil = true;
        } else if (need_depth) {
            target_pf = (want_d != MTL::PixelFormatInvalid)
                            ? want_d
                            : MTL::PixelFormatDepth32Float;
            target_is_depth = true;
            target_is_stencil = (target_pf == MTL::PixelFormatDepth32Float_Stencil8 ||
                                 target_pf == MTL::PixelFormatDepth24Unorm_Stencil8);
        } else {
            target_pf = (want_s == MTL::PixelFormatStencil8)
                            ? want_s
                            : MTL::PixelFormatStencil8;
            target_is_stencil = true;
        }

        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(
            target_pf,
            static_cast<NS::UInteger>(w),
            static_cast<NS::UInteger>(h),
            false);
        if (!td) return;
        td->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModePrivate);
        MTL::Texture* ds = device->newTexture(td);
        if (!ds) return;
        MTL::Texture* old_d = nullptr;
        MTL::Texture* old_s = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            const bool have_d = (!need_depth) ||
                                (depth &&
                                 static_cast<uint32_t>(depth->width()) == w &&
                                 static_cast<uint32_t>(depth->height()) == h);
            const bool have_s = (!need_stencil) ||
                                (stencil &&
                                 static_cast<uint32_t>(stencil->width()) == w &&
                                 static_cast<uint32_t>(stencil->height()) == h);
            if (have_d && have_s) {
                ds->release();
                return;
            }
            if (target_is_depth) {
                old_d = depth;
                depth = ds;
                depth->retain();
            }
            if (target_is_stencil) {
                old_s = stencil;
                stencil = ds;
                stencil->retain();
            }
            ds->release();
            epoch.fetch_add(1u, std::memory_order_release);
        }
        if (old_d) old_d->release();
        if (old_s) old_s->release();
    }

    void snapshot(MTL::Texture*& c, MTL::Texture*& d, MTL::Texture*& s) {
        std::lock_guard<std::mutex> lock(mutex);
        c = color; if (c) c->retain();
        d = depth; if (d) d->retain();
        s = stencil; if (s) s->retain();
    }

    MTL::PixelFormat colorPixelFormat() {
        std::lock_guard<std::mutex> lock(mutex);
        return color ? color->pixelFormat() : cached_color_format;
    }

    void getSize(uint32_t* out_w, uint32_t* out_h) {
        std::lock_guard<std::mutex> lock(mutex);
        if (out_w) *out_w = color ? static_cast<uint32_t>(color->width()) : cached_width;
        if (out_h) *out_h = color ? static_cast<uint32_t>(color->height()) : cached_height;
    }

    void clear() { set(nullptr, nullptr, nullptr); }
};

EngineDefaultFBState& engDefaultFBState() {
    static EngineDefaultFBState* instance = new EngineDefaultFBState();
    return *instance;
}

struct EngineUploadRingRegistry {
    std::mutex mutex;
    std::unordered_map<void*, uint32_t> buf_to_id;

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        buf_to_id.clear();
    }
};

EngineUploadRingRegistry& engUploadRingRegistry() {
    static EngineUploadRingRegistry* instance = new EngineUploadRingRegistry();
    return *instance;
}

std::atomic<uint64_t> g_last_committed_tl{0u};
std::atomic<uint64_t> g_last_submitted_seq{0u};
std::atomic<uint64_t> g_upload_ring_cursor{0u};
std::atomic<uint64_t> g_commit_epoch{1u};
std::atomic<uint64_t> g_upload_slice_cache_epoch{1u};
std::atomic<uint64_t> g_gpu_time_us{0u};
std::atomic<uint64_t> g_gpu_cb_count{0u};
std::atomic<bool> g_async_encode{true};

struct EngineRepackSliceKey {
    uint32_t buffer_name = 0u;
    uint32_t relative_offset = 0u;
    uint32_t src_stride = 0u;
    uint32_t elem_bytes = 0u;
    uint64_t content_version = 0u;
    uint64_t binding_offset = 0u;
    uint64_t src_len = 0u;

    bool operator==(const EngineRepackSliceKey& o) const {
        return buffer_name == o.buffer_name &&
               relative_offset == o.relative_offset &&
               src_stride == o.src_stride &&
               elem_bytes == o.elem_bytes &&
               content_version == o.content_version &&
               binding_offset == o.binding_offset &&
               src_len == o.src_len;
    }
};

struct EngineRepackSliceCache {
    static constexpr size_t kSets = 32u;
    static constexpr size_t kWays = 2u;

    struct Slot {
        bool valid = false;
        uint32_t runtime_epoch = 0u;
        uint64_t cache_epoch = 0u;
        uint64_t stamp = 0u;
        EngineRepackSliceKey key{};
        uint32_t res_id = 0u;
        uint32_t offset = 0u;
        uint32_t stride = 0u;
    };

    std::mutex mutex;
    Slot slots[kSets][kWays]{};
    uint64_t clock = 0u;

    static size_t setIndex(const EngineRepackSliceKey& k) {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(k.buffer_name);
        mix(k.content_version);
        mix(k.binding_offset);
        mix((static_cast<uint64_t>(k.relative_offset) << 32) | k.src_stride);
        mix((static_cast<uint64_t>(k.elem_bytes) << 32) ^ k.src_len);
        return static_cast<size_t>((h ^ (h >> 33)) & (kSets - 1u));
    }

    bool lookup(const EngineRepackSliceKey& key,
                uint64_t cache_epoch,
                uint32_t runtime_epoch,
                uint32_t* out_res_id,
                uint32_t* out_offset,
                uint32_t* out_stride) {
        const size_t set = setIndex(key);
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t w = 0; w < kWays; ++w) {
            Slot& s = slots[set][w];
            if (s.valid &&
                s.cache_epoch == cache_epoch &&
                s.runtime_epoch == runtime_epoch &&
                s.key == key) {
                s.stamp = ++clock;
                *out_res_id = s.res_id;
                *out_offset = s.offset;
                *out_stride = s.stride;
                return true;
            }
        }
        return false;
    }

    void insert(const EngineRepackSliceKey& key,
                uint64_t cache_epoch,
                uint32_t runtime_epoch,
                uint32_t res_id,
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
            if (!s.valid || s.cache_epoch != cache_epoch ||
                s.runtime_epoch != runtime_epoch) {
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
        dst.runtime_epoch = runtime_epoch;
        dst.cache_epoch = cache_epoch;
        dst.stamp = ++clock;
        dst.key = key;
        dst.res_id = res_id;
        dst.offset = offset;
        dst.stride = stride;
    }

    void invalidateBuffer(uint32_t buffer_name) {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t set = 0; set < kSets; ++set) {
            for (size_t w = 0; w < kWays; ++w) {
                if (slots[set][w].valid &&
                    slots[set][w].key.buffer_name == buffer_name) {
                    slots[set][w].valid = false;
                }
            }
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t set = 0; set < kSets; ++set) {
            for (size_t w = 0; w < kWays; ++w) {
                slots[set][w].valid = false;
            }
        }
    }
};

EngineRepackSliceCache& engRepackSliceCache() {
    static EngineRepackSliceCache* instance = new EngineRepackSliceCache();
    return *instance;
}

struct DeferredRetireQueue {
    std::mutex mutex;
    std::vector<std::pair<uint64_t, uint32_t>> pending;

    void push(uint64_t retire_after_seq, uint32_t res_id) {
        if (res_id == MGL_RESOURCE_ID_INVALID) return;
        std::lock_guard<std::mutex> lock(mutex);
        pending.emplace_back(retire_after_seq, res_id);
    }

    void drain(MGLResourceTable* tbl, uint64_t completed_seq, bool drain_all) {
        if (!tbl) return;
        std::vector<uint32_t> ready;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (pending.empty()) return;
            size_t write = 0u;
            for (size_t i = 0u; i < pending.size(); ++i) {
                if (drain_all || pending[i].first <= completed_seq) {
                    ready.push_back(pending[i].second);
                } else {
                    if (write != i) pending[write] = pending[i];
                    ++write;
                }
            }
            pending.resize(write);
        }
        for (uint32_t rid : ready) {
            (void)mglResourceTableFreeImmediate(tbl, rid);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        pending.clear();
    }
};

DeferredRetireQueue& engDeferredRetireQueue() {
    static DeferredRetireQueue* instance = new DeferredRetireQueue();
    return *instance;
}

/* Overflow upload ResourceIds allocated before their referencing packet chunk
 * has been submitted to the encode thread. Promoted into DeferredRetireQueue
 * with the exact chunk seq once mglRenderSubmitPacketsWithWatermarks submits
 * the chunk stamped with their token. */
struct PendingOverflowRetireQueue {
    std::mutex mutex;
    std::atomic<uint64_t> next_token{0u};
    std::vector<std::pair<uint64_t, uint32_t>> pending;

    uint64_t push(uint32_t res_id) {
        if (res_id == MGL_RESOURCE_ID_INVALID) return 0u;
        std::lock_guard<std::mutex> lock(mutex);
        const uint64_t token = next_token.fetch_add(1u, std::memory_order_relaxed) + 1u;
        pending.emplace_back(token, res_id);
        return token;
    }

    uint64_t currentToken() const {
        return next_token.load(std::memory_order_acquire);
    }

    void promoteUpTo(uint64_t max_token, uint64_t retire_seq, DeferredRetireQueue& dst) {
        if (max_token == 0u) return;
        std::vector<uint32_t> ready;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (pending.empty()) return;
            size_t write = 0u;
            for (size_t i = 0u; i < pending.size(); ++i) {
                if (pending[i].first <= max_token) {
                    ready.push_back(pending[i].second);
                } else {
                    if (write != i) pending[write] = pending[i];
                    ++write;
                }
            }
            pending.resize(write);
        }
        for (uint32_t rid : ready) {
            dst.push(retire_seq, rid);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        pending.clear();
        next_token.store(0u, std::memory_order_release);
    }
};

PendingOverflowRetireQueue& engPendingOverflowRetireQueue() {
    static PendingOverflowRetireQueue* instance = new PendingOverflowRetireQueue();
    return *instance;
}

struct EngineGenFenceEntry {
    uint64_t gen = 0u;
    uint64_t need_seq = 0u;
};

static void engBufferGenCompletedHandler(void* context,
                                        const MGLRenderCommandBufferState* state) {
    if (state && state->gpu_duration_ms > 0.0) {
        g_gpu_time_us.fetch_add(
            static_cast<uint64_t>(state->gpu_duration_ms * 1000.0 + 0.5),
            std::memory_order_relaxed);
        g_gpu_cb_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const uint64_t gen = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(context));
    if (gen > 0u) {
        mglRenderRecordBufferGenerationCompleted(gen);
    }
}

struct EngineGenFenceQueue {
    std::mutex mutex;
    std::vector<EngineGenFenceEntry> entries;

    void noteMainThreadCommitSubmitted(uint64_t commit_seq) {
        if (commit_seq == 0u) return;
        const uint64_t prev_gen = mglRenderCurrentBufferGeneration();
        (void)mglRenderAdvanceBufferGeneration();
        std::lock_guard<std::mutex> lock(mutex);
        entries.push_back(EngineGenFenceEntry{prev_gen, commit_seq});
    }

    uint64_t prepareForCommit(uint64_t submitted_seq,
                              uint64_t encoded_seq,
                              bool async_mode) {
        if (!async_mode) {
            const uint64_t prev_gen = mglRenderCurrentBufferGeneration();
            (void)mglRenderAdvanceBufferGeneration();
            std::lock_guard<std::mutex> lock(mutex);
            uint64_t ready_gen = prev_gen;
            for (const EngineGenFenceEntry& e : entries) {
                if (e.gen > ready_gen) ready_gen = e.gen;
            }
            entries.clear();
            return ready_gen;
        }
        uint64_t ready_gen = 0u;
        std::lock_guard<std::mutex> lock(mutex);
        size_t write = 0u;
        for (size_t i = 0u; i < entries.size(); ++i) {
            const EngineGenFenceEntry& e = entries[i];
            if (e.need_seq <= encoded_seq) {
                if (e.gen > ready_gen) ready_gen = e.gen;
            } else {
                if (write != i) entries[write] = e;
                ++write;
            }
        }
        entries.resize(write);
        if (ready_gen == 0u) {
            const uint64_t prev_gen = mglRenderCurrentBufferGeneration();
            (void)mglRenderAdvanceBufferGeneration();
            entries.push_back(EngineGenFenceEntry{prev_gen, submitted_seq + 1u});
        }
        return ready_gen;
    }

    void onDrainIdle() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            entries.clear();
        }
        /* Maintain the strict invariant completed < currentFrameGen so slots
         * retired after this drain cannot appear already-completed before
         * their command buffer commits and finishes on GPU. */
        const uint64_t finished_gen = mglRenderCurrentBufferGeneration();
        (void)mglRenderAdvanceBufferGeneration();
        mglRenderRecordBufferGenerationCompleted(finished_gen);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        entries.clear();
    }
};

EngineGenFenceQueue& engGenFenceQueue() {
    static EngineGenFenceQueue* instance = new EngineGenFenceQueue();
    return *instance;
}

struct EngineDrawableRidCache {
    std::mutex mutex;
    void* last_tex = nullptr;
    uint32_t last_epoch = 0u;
    uint32_t last_rid = 0u;

    void retireAtSeq(uint64_t exact_seq) {
        uint32_t old_rid = 0u;
        const uint32_t cur_epoch = mglRenderRuntimeEpoch();
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (last_epoch == cur_epoch && last_rid != 0u) {
                old_rid = last_rid;
            }
            last_tex = nullptr;
            last_rid = 0u;
        }
        if (old_rid != 0u) {
            engDeferredRetireQueue().push(exact_seq, old_rid);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        last_tex = nullptr;
        last_epoch = 0u;
        last_rid = 0u;
    }
};

EngineDrawableRidCache& engDrawableRidCache() {
    static EngineDrawableRidCache* instance = new EngineDrawableRidCache();
    return *instance;
}

MTL::CompareFunction glCompareToMtl(uint32_t gl_func) {
    switch (gl_func) {
    case 0x0200: return MTL::CompareFunctionNever;
    case 0x0201: return MTL::CompareFunctionLess;
    case 0x0202: return MTL::CompareFunctionEqual;
    case 0x0203: return MTL::CompareFunctionLessEqual;
    case 0x0204: return MTL::CompareFunctionGreater;
    case 0x0205: return MTL::CompareFunctionNotEqual;
    case 0x0206: return MTL::CompareFunctionGreaterEqual;
    case 0x0207:
    default:     return MTL::CompareFunctionAlways;
    }
}

MTL::StencilOperation glStencilOpToMtl(uint32_t gl_op) {
    switch (gl_op) {
    case 0x0000: return MTL::StencilOperationZero;
    case 0x1E01: return MTL::StencilOperationReplace;
    case 0x1E02: return MTL::StencilOperationIncrementClamp;
    case 0x1E03: return MTL::StencilOperationDecrementClamp;
    case 0x150A: return MTL::StencilOperationInvert;
    case 0x8507: return MTL::StencilOperationIncrementWrap;
    case 0x8508: return MTL::StencilOperationDecrementWrap;
    case 0x1E00:
    default:     return MTL::StencilOperationKeep;
    }
}

MTL::BlendFactor glBlendFactorToMtl(uint32_t f) {
    switch (f) {
    case 0x0000: return MTL::BlendFactorZero;
    case 0x0001: return MTL::BlendFactorOne;
    case 0x0300: return MTL::BlendFactorSourceColor;
    case 0x0301: return MTL::BlendFactorOneMinusSourceColor;
    case 0x0302: return MTL::BlendFactorSourceAlpha;
    case 0x0303: return MTL::BlendFactorOneMinusSourceAlpha;
    case 0x0304: return MTL::BlendFactorDestinationAlpha;
    case 0x0305: return MTL::BlendFactorOneMinusDestinationAlpha;
    case 0x0306: return MTL::BlendFactorDestinationColor;
    case 0x0307: return MTL::BlendFactorOneMinusDestinationColor;
    case 0x0308: return MTL::BlendFactorSourceAlphaSaturated;
    case 0x8001: return MTL::BlendFactorBlendColor;
    case 0x8002: return MTL::BlendFactorOneMinusBlendColor;
    case 0x8003: return MTL::BlendFactorBlendAlpha;
    case 0x8004: return MTL::BlendFactorOneMinusBlendAlpha;
    case 0x88F9: return MTL::BlendFactorSource1Color;          /* GL_SRC1_COLOR */
    case 0x88FA: return MTL::BlendFactorOneMinusSource1Color;  /* GL_ONE_MINUS_SRC1_COLOR */
    case 0x8589: return MTL::BlendFactorSource1Alpha;          /* GL_SRC1_ALPHA */
    case 0x88FB: return MTL::BlendFactorOneMinusSource1Alpha;  /* GL_ONE_MINUS_SRC1_ALPHA */
    default:     return MTL::BlendFactorOne;
    }
}

MTL::BlendOperation glBlendOpToMtl(uint32_t op) {
    switch (op) {
    case 0x800A: return MTL::BlendOperationSubtract;
    case 0x800B: return MTL::BlendOperationReverseSubtract;
    case 0x8007: return MTL::BlendOperationMin;
    case 0x8008: return MTL::BlendOperationMax;
    case 0x8006:
    default:     return MTL::BlendOperationAdd;
    }
}

uint32_t glVertexAttribTightStride(uint32_t gl_type, uint8_t size) {
    const uint32_t comps = (size >= 1u && size <= 4u) ? static_cast<uint32_t>(size) : 4u;
    switch (gl_type) {
    case 0x1400: /* GL_BYTE */
    case 0x1401: /* GL_UNSIGNED_BYTE */
        return comps * 1u;
    case 0x1402: /* GL_SHORT */
    case 0x1403: /* GL_UNSIGNED_SHORT */
    case 0x140B: /* GL_HALF_FLOAT */
        return comps * 2u;
    case 0x1404: /* GL_INT */
    case 0x1405: /* GL_UNSIGNED_INT */
    case 0x1406: /* GL_FLOAT */
    case 0x140C: /* GL_FIXED */
        return comps * 4u;
    case 0x140A: /* GL_DOUBLE */
        return comps * 8u;
    case 0x8368: /* GL_UNSIGNED_INT_2_10_10_10_REV */
    case 0x8D9F: /* GL_INT_2_10_10_10_REV */
    case 0x8C3B: /* GL_UNSIGNED_INT_10F_11F_11F_REV */
        return 4u;
    default:
        return comps * 4u;
    }
}

MTL::VertexFormat glVertexFormatToMtl(uint32_t gl_type, uint8_t size, uint8_t flags) {
    const bool normalized = (flags & (1u << 1)) != 0u;
    switch (gl_type) {
    case 0x1406: /* GL_FLOAT */
        switch (size) {
        case 1: return MTL::VertexFormatFloat;
        case 2: return MTL::VertexFormatFloat2;
        case 3: return MTL::VertexFormatFloat3;
        default: return MTL::VertexFormatFloat4;
        }
    case 0x140B: /* GL_HALF_FLOAT */
        switch (size) {
        case 1: return MTL::VertexFormatHalf;
        case 2: return MTL::VertexFormatHalf2;
        case 3: return MTL::VertexFormatHalf3;
        default: return MTL::VertexFormatHalf4;
        }
    case 0x1400: /* GL_BYTE */
        if (normalized) {
            switch (size) {
            case 1: return MTL::VertexFormatCharNormalized;
            case 2: return MTL::VertexFormatChar2Normalized;
            case 3: return MTL::VertexFormatChar3Normalized;
            default: return MTL::VertexFormatChar4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatChar;
        case 2: return MTL::VertexFormatChar2;
        case 3: return MTL::VertexFormatChar3;
        default: return MTL::VertexFormatChar4;
        }
    case 0x1401: /* GL_UNSIGNED_BYTE */
        if (normalized) {
            if ((flags & (1u << 3)) != 0u) {
                return MTL::VertexFormatUChar4Normalized_BGRA;
            }
            switch (size) {
            case 1: return MTL::VertexFormatUCharNormalized;
            case 2: return MTL::VertexFormatUChar2Normalized;
            case 3: return MTL::VertexFormatUChar3Normalized;
            default: return MTL::VertexFormatUChar4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatUChar;
        case 2: return MTL::VertexFormatUChar2;
        case 3: return MTL::VertexFormatUChar3;
        default: return MTL::VertexFormatUChar4;
        }
    case 0x1402: /* GL_SHORT */
        if (normalized) {
            switch (size) {
            case 1: return MTL::VertexFormatShortNormalized;
            case 2: return MTL::VertexFormatShort2Normalized;
            case 3: return MTL::VertexFormatShort3Normalized;
            default: return MTL::VertexFormatShort4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatShort;
        case 2: return MTL::VertexFormatShort2;
        case 3: return MTL::VertexFormatShort3;
        default: return MTL::VertexFormatShort4;
        }
    case 0x1403: /* GL_UNSIGNED_SHORT */
        if (normalized) {
            switch (size) {
            case 1: return MTL::VertexFormatUShortNormalized;
            case 2: return MTL::VertexFormatUShort2Normalized;
            case 3: return MTL::VertexFormatUShort3Normalized;
            default: return MTL::VertexFormatUShort4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatUShort;
        case 2: return MTL::VertexFormatUShort2;
        case 3: return MTL::VertexFormatUShort3;
        default: return MTL::VertexFormatUShort4;
        }
    case 0x1404: /* GL_INT */
        switch (size) {
        case 1: return MTL::VertexFormatInt;
        case 2: return MTL::VertexFormatInt2;
        case 3: return MTL::VertexFormatInt3;
        default: return MTL::VertexFormatInt4;
        }
    case 0x1405: /* GL_UNSIGNED_INT */
        switch (size) {
        case 1: return MTL::VertexFormatUInt;
        case 2: return MTL::VertexFormatUInt2;
        case 3: return MTL::VertexFormatUInt3;
        default: return MTL::VertexFormatUInt4;
        }
    case 0x8368: /* GL_UNSIGNED_INT_2_10_10_10_REV */
        return MTL::VertexFormatUInt1010102Normalized;
    case 0x8D9F: /* GL_INT_2_10_10_10_REV */
        return MTL::VertexFormatInt1010102Normalized;
    case 0x8C3B: /* GL_UNSIGNED_INT_10F_11F_11F_REV */
        return MTL::VertexFormatFloatRG11B10;
    default:
        return MTL::VertexFormatFloat4;
    }
}

enum class EngineShaderAttribKind : uint8_t {
    Unknown = 0,
    Float = 1,
    SInt = 2,
    UInt = 3,
};

EngineShaderAttribKind engClassifyShaderAttribType(MTL::DataType dt) {
    switch (dt) {
    case MTL::DataTypeInt:
    case MTL::DataTypeInt2:
    case MTL::DataTypeInt3:
    case MTL::DataTypeInt4:
    case MTL::DataTypeShort:
    case MTL::DataTypeShort2:
    case MTL::DataTypeShort3:
    case MTL::DataTypeShort4:
    case MTL::DataTypeChar:
    case MTL::DataTypeChar2:
    case MTL::DataTypeChar3:
    case MTL::DataTypeChar4:
        return EngineShaderAttribKind::SInt;
    case MTL::DataTypeUInt:
    case MTL::DataTypeUInt2:
    case MTL::DataTypeUInt3:
    case MTL::DataTypeUInt4:
    case MTL::DataTypeUShort:
    case MTL::DataTypeUShort2:
    case MTL::DataTypeUShort3:
    case MTL::DataTypeUShort4:
    case MTL::DataTypeUChar:
    case MTL::DataTypeUChar2:
    case MTL::DataTypeUChar3:
    case MTL::DataTypeUChar4:
        return EngineShaderAttribKind::UInt;
    case MTL::DataTypeFloat:
    case MTL::DataTypeFloat2:
    case MTL::DataTypeFloat3:
    case MTL::DataTypeFloat4:
    case MTL::DataTypeHalf:
    case MTL::DataTypeHalf2:
    case MTL::DataTypeHalf3:
    case MTL::DataTypeHalf4:
        return EngineShaderAttribKind::Float;
    default:
        return EngineShaderAttribKind::Unknown;
    }
}

/* OpenGL 4.6 §10.2.1 permits reading unsigned integer vertex buffers into
 * signed integer shader inputs (e.g. GL_UNSIGNED_SHORT -> ivec3 in Iris) and
 * vice versa, as well as stale float formats on integer attribute slots.
 * Metal strictly requires vertex-descriptor format signedness and integer
 * class to match the vertex function's [[attribute(i)]] DataType. */
MTL::VertexFormat engCoerceVertexFormatForShader(MTL::VertexFormat fmt,
                                                EngineShaderAttribKind kind) {
    if (kind == EngineShaderAttribKind::SInt) {
        switch (fmt) {
        case MTL::VertexFormatUChar:
        case MTL::VertexFormatUCharNormalized:
        case MTL::VertexFormatCharNormalized:
            return MTL::VertexFormatChar;
        case MTL::VertexFormatUChar2:
        case MTL::VertexFormatUChar2Normalized:
        case MTL::VertexFormatChar2Normalized:
            return MTL::VertexFormatChar2;
        case MTL::VertexFormatUChar3:
        case MTL::VertexFormatUChar3Normalized:
        case MTL::VertexFormatChar3Normalized:
            return MTL::VertexFormatChar3;
        case MTL::VertexFormatUChar4:
        case MTL::VertexFormatUChar4Normalized:
        case MTL::VertexFormatChar4Normalized:
        case MTL::VertexFormatUChar4Normalized_BGRA:
            return MTL::VertexFormatChar4;
        case MTL::VertexFormatUShort:
        case MTL::VertexFormatUShortNormalized:
        case MTL::VertexFormatShortNormalized:
        case MTL::VertexFormatHalf:
            return MTL::VertexFormatShort;
        case MTL::VertexFormatUShort2:
        case MTL::VertexFormatUShort2Normalized:
        case MTL::VertexFormatShort2Normalized:
        case MTL::VertexFormatHalf2:
            return MTL::VertexFormatShort2;
        case MTL::VertexFormatUShort3:
        case MTL::VertexFormatUShort3Normalized:
        case MTL::VertexFormatShort3Normalized:
        case MTL::VertexFormatHalf3:
            return MTL::VertexFormatShort3;
        case MTL::VertexFormatUShort4:
        case MTL::VertexFormatUShort4Normalized:
        case MTL::VertexFormatShort4Normalized:
        case MTL::VertexFormatHalf4:
            return MTL::VertexFormatShort4;
        case MTL::VertexFormatUInt:
        case MTL::VertexFormatFloat:
            return MTL::VertexFormatInt;
        case MTL::VertexFormatUInt2:
        case MTL::VertexFormatFloat2:
            return MTL::VertexFormatInt2;
        case MTL::VertexFormatUInt3:
        case MTL::VertexFormatFloat3:
            return MTL::VertexFormatInt3;
        case MTL::VertexFormatUInt4:
        case MTL::VertexFormatFloat4:
            return MTL::VertexFormatInt4;
        default:
            return fmt;
        }
    }
    if (kind == EngineShaderAttribKind::UInt) {
        switch (fmt) {
        case MTL::VertexFormatChar:
        case MTL::VertexFormatCharNormalized:
        case MTL::VertexFormatUCharNormalized:
            return MTL::VertexFormatUChar;
        case MTL::VertexFormatChar2:
        case MTL::VertexFormatChar2Normalized:
        case MTL::VertexFormatUChar2Normalized:
            return MTL::VertexFormatUChar2;
        case MTL::VertexFormatChar3:
        case MTL::VertexFormatChar3Normalized:
        case MTL::VertexFormatUChar3Normalized:
            return MTL::VertexFormatUChar3;
        case MTL::VertexFormatChar4:
        case MTL::VertexFormatChar4Normalized:
        case MTL::VertexFormatUChar4Normalized:
        case MTL::VertexFormatUChar4Normalized_BGRA:
            return MTL::VertexFormatUChar4;
        case MTL::VertexFormatShort:
        case MTL::VertexFormatShortNormalized:
        case MTL::VertexFormatUShortNormalized:
        case MTL::VertexFormatHalf:
            return MTL::VertexFormatUShort;
        case MTL::VertexFormatShort2:
        case MTL::VertexFormatShort2Normalized:
        case MTL::VertexFormatUShort2Normalized:
        case MTL::VertexFormatHalf2:
            return MTL::VertexFormatUShort2;
        case MTL::VertexFormatShort3:
        case MTL::VertexFormatShort3Normalized:
        case MTL::VertexFormatUShort3Normalized:
        case MTL::VertexFormatHalf3:
            return MTL::VertexFormatUShort3;
        case MTL::VertexFormatShort4:
        case MTL::VertexFormatShort4Normalized:
        case MTL::VertexFormatUShort4Normalized:
        case MTL::VertexFormatHalf4:
            return MTL::VertexFormatUShort4;
        case MTL::VertexFormatInt:
        case MTL::VertexFormatFloat:
            return MTL::VertexFormatUInt;
        case MTL::VertexFormatInt2:
        case MTL::VertexFormatFloat2:
            return MTL::VertexFormatUInt2;
        case MTL::VertexFormatInt3:
        case MTL::VertexFormatFloat3:
            return MTL::VertexFormatUInt3;
        case MTL::VertexFormatInt4:
        case MTL::VertexFormatFloat4:
            return MTL::VertexFormatUInt4;
        default:
            return fmt;
        }
    }
    return fmt;
}

struct EngineAutoreleaseScope {
    NS::AutoreleasePool* pool = nullptr;
    EngineAutoreleaseScope() : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~EngineAutoreleaseScope() {
        if (pool) pool->release();
    }
};

MTL::Texture* engDepthOnlyColor(MTL::Device* device,
                                 uint32_t width,
                                 uint32_t height,
                                 uint32_t layers,
                                 uint32_t samples) {
    struct Key {
        MTL::Device* dev;
        uint32_t w, h, l, s;
        bool operator==(const Key& o) const noexcept {
            return dev == o.dev && w == o.w && h == o.h && l == o.l && s == o.s;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = reinterpret_cast<uintptr_t>(k.dev);
            h ^= (static_cast<uint64_t>(k.w) << 32) | k.h;
            h *= 1099511628211ull;
            h ^= (static_cast<uint64_t>(k.l) << 16) | k.s;
            return static_cast<size_t>(h ^ (h >> 33));
        }
    };
    struct Entry {
        MTL::Texture* tex = nullptr;
        std::list<Key>::iterator lru_it;
    };
    static constexpr size_t kMaxDepthOnlyEntries = 16u;
    struct Pool {
        std::mutex mu;
        std::unordered_map<Key, Entry, KeyHash> map;
        std::list<Key> lru;
    };
    static Pool* s_pool = new Pool();

    if (!device || width == 0u || height == 0u) return nullptr;
    if (layers == 0u) layers = 1u;
    if (samples == 0u) samples = 1u;
    const Key key{device, width, height, layers, samples};
    std::lock_guard<std::mutex> lk(s_pool->mu);
    auto it = s_pool->map.find(key);
    if (it != s_pool->map.end() && it->second.tex) {
        s_pool->lru.splice(s_pool->lru.begin(), s_pool->lru, it->second.lru_it);
        return it->second.tex;
    }
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
    if (!desc) return nullptr;
    if (samples > 1u) {
        desc->setTextureType(layers > 1u ? MTL::TextureType2DMultisampleArray
                                         : MTL::TextureType2DMultisample);
        desc->setSampleCount(samples);
    } else {
        desc->setTextureType(layers > 1u ? MTL::TextureType2DArray
                                         : MTL::TextureType2D);
    }
    if (layers > 1u) desc->setArrayLength(layers);
    desc->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
    desc->setWidth(width);
    desc->setHeight(height);
    desc->setStorageMode(MTL::StorageModeMemoryless);
    desc->setUsage(MTL::TextureUsageRenderTarget);
    MTL::Texture* tex = device->newTexture(desc);
    desc->release();
    if (!tex) return nullptr;
    s_pool->lru.push_front(key);
    s_pool->map.emplace(key, Entry{tex, s_pool->lru.begin()});
    while (s_pool->map.size() > kMaxDepthOnlyEntries && !s_pool->lru.empty()) {
        const Key victim = s_pool->lru.back();
        s_pool->lru.pop_back();
        auto vit = s_pool->map.find(victim);
        if (vit != s_pool->map.end()) {
            if (vit->second.tex) vit->second.tex->release();
            s_pool->map.erase(vit);
        }
    }
    return tex;
}

struct EngineScratchTexturePool {
    struct Key {
        MTL::Device* device = nullptr;
        MTL::TextureType type = MTL::TextureType2D;
        MTL::PixelFormat format = MTL::PixelFormatInvalid;
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint32_t depth = 1u;
        uint32_t mipmap_level_count = 1u;
        uint32_t array_length = 1u;
        uint32_t sample_count = 1u;
        MTL::TextureUsage usage = MTL::TextureUsageUnknown;

        bool operator==(const Key& o) const noexcept {
            return device == o.device && type == o.type && format == o.format &&
                   width == o.width && height == o.height &&
                   depth == o.depth &&
                   mipmap_level_count == o.mipmap_level_count &&
                   array_length == o.array_length &&
                   sample_count == o.sample_count && usage == o.usage;
        }
    };
    struct Entry {
        Key key{};
        MTL::Texture* tex = nullptr;
        uint64_t last_use = 0u;
    };

    static constexpr size_t kMaxEntries = 24u;
    std::mutex mu;
    std::vector<Entry> free_list;
    uint64_t use_clock = 0u;

    MTL::Texture* acquire(MTL::Device* device,
                          MTL::TextureType type,
                          MTL::PixelFormat format,
                          uint32_t width,
                          uint32_t height,
                          uint32_t array_length,
                          uint32_t sample_count,
                          MTL::TextureUsage usage,
                          uint32_t depth = 1u,
                          uint32_t mipmap_level_count = 1u) {
        if (!device || width == 0u || height == 0u) return nullptr;
        if (depth == 0u) depth = 1u;
        if (mipmap_level_count == 0u) mipmap_level_count = 1u;
        if (array_length == 0u) array_length = 1u;
        if (sample_count == 0u) sample_count = 1u;
        const Key want{device, type, format, width, height, depth,
                       mipmap_level_count, array_length, sample_count, usage};
        {
            std::lock_guard<std::mutex> lk(mu);
            for (size_t i = free_list.size(); i > 0u; --i) {
                if (free_list[i - 1u].key == want) {
                    MTL::Texture* tex = free_list[i - 1u].tex;
                    free_list[i - 1u] = free_list.back();
                    free_list.pop_back();
                    return tex;
                }
            }
        }
        MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
        if (!desc) return nullptr;
        desc->setTextureType(type);
        desc->setPixelFormat(format);
        desc->setWidth(width);
        desc->setHeight(height);
        desc->setDepth(depth);
        desc->setMipmapLevelCount(mipmap_level_count);
        desc->setArrayLength(array_length);
        desc->setSampleCount(sample_count);
        desc->setStorageMode(MTL::StorageModePrivate);
        desc->setUsage(usage);
        MTL::Texture* tex = device->newTexture(desc);
        desc->release();
        return tex;
    }

    void recycle(MTL::Texture* tex) {
        if (!tex) return;
        Key k{};
        k.device = tex->device();
        k.type = tex->textureType();
        k.format = tex->pixelFormat();
        k.width = static_cast<uint32_t>(tex->width());
        k.height = static_cast<uint32_t>(tex->height());
        k.depth = static_cast<uint32_t>(tex->depth());
        k.mipmap_level_count = static_cast<uint32_t>(tex->mipmapLevelCount());
        k.array_length = static_cast<uint32_t>(tex->arrayLength());
        k.sample_count = static_cast<uint32_t>(tex->sampleCount());
        k.usage = tex->usage();
        std::lock_guard<std::mutex> lk(mu);
        if (free_list.size() >= kMaxEntries) {
            size_t victim = 0u;
            uint64_t oldest = free_list[0u].last_use;
            for (size_t i = 1u; i < free_list.size(); ++i) {
                if (free_list[i].last_use < oldest) {
                    oldest = free_list[i].last_use;
                    victim = i;
                }
            }
            if (free_list[victim].tex) free_list[victim].tex->release();
            free_list[victim] = Entry{k, tex, ++use_clock};
            return;
        }
        free_list.push_back(Entry{k, tex, ++use_clock});
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : free_list) {
            if (e.tex) e.tex->release();
        }
        free_list.clear();
    }
};

static EngineScratchTexturePool& engScratchTexturePool() {
    static EngineScratchTexturePool* instance = new EngineScratchTexturePool();
    return *instance;
}

struct EngineZeroDummy64State {
    std::mutex mu;
    MTL::Device* device = nullptr;
    MTL::Buffer* buf = nullptr;

    MTL::Buffer* get(MTL::Device* dev) {
        if (!dev) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (buf && device == dev) return buf;
        if (buf) {
            buf->release();
            buf = nullptr;
        }
        device = dev;
        buf = dev->newBuffer(64u, MTL::ResourceStorageModeShared);
        if (buf && buf->contents()) {
            std::memset(buf->contents(), 0, 64u);
        }
        return buf;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        if (buf) {
            buf->release();
            buf = nullptr;
        }
        device = nullptr;
    }
};

static EngineZeroDummy64State& engZeroDummy64State() {
    static EngineZeroDummy64State* instance = new EngineZeroDummy64State();
    return *instance;
}

static void engQueryPoolOnCommandBufferCommitted(uint64_t sig_val);

struct EngineFramePaceState {
    struct CommitPoint {
        uint64_t encoded_seq = 0u;
        uint64_t tl_val = 0u;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<uint64_t> frame_seqs;
    std::deque<CommitPoint> recent_commits;
};
static EngineFramePaceState& engFramePaceState() {
    static EngineFramePaceState* inst = new EngineFramePaceState();
    return *inst;
}

void* engBeginCommandBuffer(void* user) {
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->packetQueue) return nullptr;
    EngineAutoreleaseScope arp;
    MTL::CommandBuffer* cb = r->packetQueue->commandBuffer();
    if (cb) {
        cb->retain();
    }
    return cb;
}

void engCommitCommandBuffer(void* user, void* mtl_cb) {
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!cb) return;
    EngineAutoreleaseScope arp;
    {
        auto* r = static_cast<mgl::Renderer*>(user);
        MGLTimeline* tl = (r && r->runtime) ? mglRuntimeTimeline(r->runtime) : nullptr;
        MGLTimelineValue sig_val = 0u;
        if (tl) {
            sig_val = mglTimelineAllocValue(tl);
            if (!mglTimelineEncodeSignal(tl, cb, sig_val)) {
                sig_val = 0u;
            }
        }
        MGLEncodeThread* et = (r && r->runtime) ? mglRuntimeEncodeThread(r->runtime) : nullptr;
        const MGLEncodeThreadStats et_stats = et ? mglEncodeThreadGetStats(et) : MGLEncodeThreadStats{};
        MGLMemoryPool* pool = (r && r->runtime) ? mglRuntimeMemoryPool(r->runtime) : nullptr;
        if (pool && sig_val > 0u) {
            mglMemoryPoolMarkRingFenceAt(pool, sig_val, et_stats.encoded_ring_cursor);
            mglMemoryPoolMarkEncodeRingFence(pool, sig_val);
        }
        const uint64_t ready_gen = engGenFenceQueue().prepareForCommit(
            et_stats.chunks_submitted, et_stats.chunks_encoded,
            g_async_encode.load(std::memory_order_acquire));
        (void)mglRenderAddCommandBufferCompletion(
            cb, engBufferGenCompletedHandler,
            reinterpret_cast<void*>(static_cast<uintptr_t>(ready_gen)),
            nullptr);
        engQueryPoolOnCommandBufferCommitted(sig_val);
        cb->commit();
        const MGLTimelineValue completed_tl = tl ? mglTimelineCompletedValue(tl) : 0u;
        if (tl && sig_val > 0u) {
            mglTimelineMarkSubmitted(tl, sig_val);
            g_last_committed_tl.store(sig_val, std::memory_order_release);
            {
                EngineFramePaceState& fp = engFramePaceState();
                std::lock_guard<std::mutex> flk(fp.mu);
                fp.recent_commits.push_back(
                    EngineFramePaceState::CommitPoint{et_stats.chunks_encoded, sig_val});
                while (fp.recent_commits.size() > 64u) {
                    fp.recent_commits.pop_front();
                }
                fp.cv.notify_all();
            }
            mglRuntimeReclaim(r->runtime, completed_tl);
        }
        if (r && r->runtime) {
            engDeferredRetireQueue().drain(
                mglRuntimeResources(r->runtime), et_stats.chunks_encoded, false);
        }
        engPipelineCache().drainDeferred(completed_tl);
        engDepthStencilCache().drainDeferred(completed_tl);
    }
    cb->release();
}

const void* engResolveDSBlock(void* user,
                             const MGLDepthStencilKey* key,
                             const MGLBlockDepthStencil* ds_blk) {
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->device || !key) return nullptr;
    EngineAutoreleaseScope arp;
    EngineDepthStencilCacheKey ckey{};
    ckey.depth_test_enable = key->depth_test_enable ? 1u : 0u;
    ckey.depth_write_enable = (key->depth_test_enable && key->depth_write_enable) ? 1u : 0u;
    ckey.depth_func = key->depth_test_enable ? key->depth_func : 0x0207u;
    ckey.stencil_test_enable = (key->stencil_test_enable && ds_blk) ? 1u : 0u;
    if (ckey.stencil_test_enable) {
        ckey.front = {ds_blk->front.compare_func, ds_blk->front.fail_op,
                      ds_blk->front.depth_fail_op, ds_blk->front.pass_op,
                      ds_blk->front.read_mask, ds_blk->front.write_mask};
        ckey.back = {ds_blk->back.compare_func, ds_blk->back.fail_op,
                     ds_blk->back.depth_fail_op, ds_blk->back.pass_op,
                     ds_blk->back.read_mask, ds_blk->back.write_mask};
    }
    EngineDepthStencilCache& cache = engDepthStencilCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.states.find(ckey);
        if (it != cache.states.end()) {
            cache.lru.splice(cache.lru.begin(), cache.lru, it->second.lru_it);
            return it->second.state;
        }
    }
    MTL::DepthStencilDescriptor* desc = MTL::DepthStencilDescriptor::alloc()->init();
    if (!desc) return nullptr;
    desc->setDepthCompareFunction(ckey.depth_test_enable
                                      ? glCompareToMtl(ckey.depth_func)
                                      : MTL::CompareFunctionAlways);
    desc->setDepthWriteEnabled(ckey.depth_write_enable != 0u);
    if (ckey.stencil_test_enable && ds_blk) {
        auto fillFace = [](const MGLStencilFaceDesc& f) -> MTL::StencilDescriptor* {
            MTL::StencilDescriptor* sd = MTL::StencilDescriptor::alloc()->init();
            if (!sd) return nullptr;
            sd->setStencilCompareFunction(glCompareToMtl(f.compare_func));
            sd->setStencilFailureOperation(glStencilOpToMtl(f.fail_op));
            sd->setDepthFailureOperation(glStencilOpToMtl(f.depth_fail_op));
            sd->setDepthStencilPassOperation(glStencilOpToMtl(f.pass_op));
            sd->setReadMask(f.read_mask);
            sd->setWriteMask(f.write_mask);
            return sd;
        };
        MTL::StencilDescriptor* front = fillFace(ds_blk->front);
        MTL::StencilDescriptor* back = fillFace(ds_blk->back);
        if (front) {
            desc->setFrontFaceStencil(front);
            front->release();
        }
        if (back) {
            desc->setBackFaceStencil(back);
            back->release();
        }
    }
    MTL::DepthStencilState* state = r->device->newDepthStencilState(desc);
    desc->release();
    if (!state) return nullptr;
    MGLTimeline* tl = (r->runtime) ? mglRuntimeTimeline(r->runtime) : nullptr;
    const uint64_t retire_after = (tl ? mglTimelineCurrentValue(tl) : 0u) + 2u;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.states.find(ckey);
    if (it != cache.states.end()) {
        state->release();
        cache.lru.splice(cache.lru.begin(), cache.lru, it->second.lru_it);
        return it->second.state;
    }
    cache.lru.push_front(ckey);
    cache.states.emplace(ckey, EngineDepthStencilCache::Entry{state, cache.lru.begin()});
    while (cache.states.size() > EngineDepthStencilCache::kMaxStates && !cache.lru.empty()) {
        EngineDepthStencilCacheKey victim = cache.lru.back();
        cache.lru.pop_back();
        auto vit = cache.states.find(victim);
        if (vit != cache.states.end()) {
            if (vit->second.state)
                cache.deferred_releases.emplace_back(retire_after, vit->second.state);
            cache.states.erase(vit);
        }
    }
    return state;
}

static void engSetAttachmentTexture(MTL::RenderPassAttachmentDescriptor* att,
                             MTL::Texture* tex,
                             uint32_t level,
                             uint32_t layer) {
    att->setTexture(tex);
    att->setLevel(level);
    /* glFramebufferTextureLayer's layer is an array slice, except on a 3D
     * texture where Metal selects the plane with depthPlane. */
    if (tex->textureType() == MTL::TextureType3D)
        att->setDepthPlane(layer);
    else
        att->setSlice(layer);
}

extern "C" int mglRenderQueryVisibility(void **buffer_out,
                                         uint32_t *mode_out,
                                         uint64_t *offset_out);

struct EngineVisibilityBind {
    MTL::Buffer *buf = nullptr;
    uint32_t mode = 0u;
    uint64_t offset = 0u;
    bool active = false;
};

struct EngineQueryRecord {
    uint32_t target = 0u;
    bool is_sample = false;
    bool ended = false;
    bool committed = false;
    bool value_ready = false;
    uint64_t cached_result = 0u;
    uint64_t done_tl = 0u;
    std::vector<uint32_t> slots;
};

struct EngineQueryPool {
    /* Slot 0 is permanently reserved as a throwaway sink for
     * setVisibilityResultMode(Disabled, 0) mid-encoder on Apple Silicon so
     * QUERY_END / consecutive queries do not need to split the RenderPass. */
    static constexpr uint32_t kMaxVisSlots = 8192u;
    std::mutex mutex;
    MTL::Buffer* vis_buf = nullptr;
    uint32_t next_slot = 1u;

    /* Encode-thread active sample query state. */
    bool active_sample = false;
    bool pass_has_vis_buffer = false;
    bool pass_armed_visibility = false;
    uint32_t active_sample_ticket = 0u;
    uint32_t active_sample_target = 0u;
    uint32_t active_sample_mode = 0u;
    std::vector<uint32_t> active_sample_slots;

    /* Encode-thread active timer query state. */
    bool active_timer = false;
    uint32_t active_timer_ticket = 0u;
    uint64_t active_timer_start_ns = 0u;

    /* Tickets ended in the current open CB awaiting commit sig_val. */
    std::vector<uint32_t> pending_commit_tickets;
    std::unordered_map<uint32_t, EngineQueryRecord> records;

    static bool isSampleTarget(uint32_t target) {
        return target == 0x8914u /* GL_SAMPLES_PASSED */ ||
               target == 0x8C2Fu /* GL_ANY_SAMPLES_PASSED */ ||
               target == 0x8D6Au /* GL_ANY_SAMPLES_PASSED_CONSERVATIVE */;
    }

    uint32_t allocSlotLocked() {
        if (next_slot == 0u || next_slot >= kMaxVisSlots) next_slot = 1u;
        const uint32_t slot = next_slot;
        next_slot = (next_slot + 1u >= kMaxVisSlots) ? 1u : (next_slot + 1u);
        if (vis_buf) {
            auto* words = static_cast<uint64_t*>(vis_buf->contents());
            if (words) words[slot] = 0u;
        }
        return slot;
    }

    bool hasPassVisBuffer() {
        std::lock_guard<std::mutex> lock(mutex);
        return pass_has_vis_buffer;
    }

    EngineVisibilityBind takeForRenderPass(MTL::Device* device) {
        EngineVisibilityBind v;
        std::lock_guard<std::mutex> lock(mutex);
        pass_has_vis_buffer = false;
        pass_armed_visibility = false;
        if (!active_sample || !device) return v;
        if (!vis_buf) {
            vis_buf = device->newBuffer(static_cast<NS::UInteger>(kMaxVisSlots) * sizeof(uint64_t),
                                        MTL::ResourceStorageModeShared);
            if (!vis_buf) return v;
            std::memset(vis_buf->contents(), 0,
                        static_cast<size_t>(kMaxVisSlots) * sizeof(uint64_t));
        }
        const uint32_t slot = allocSlotLocked();
        active_sample_slots.push_back(slot);
        pass_has_vis_buffer = true;
        pass_armed_visibility = true;
        v.buf = vis_buf;
        v.mode = active_sample_mode;
        v.offset = static_cast<uint64_t>(slot) * sizeof(uint64_t);
        v.active = true;
        return v;
    }

    void onRenderPassEnded() {
        std::lock_guard<std::mutex> lock(mutex);
        pass_has_vis_buffer = false;
        pass_armed_visibility = false;
    }

    void onCommandBufferCommitted(uint64_t sig_val) {
        std::lock_guard<std::mutex> lock(mutex);
        for (uint32_t ticket : pending_commit_tickets) {
            auto it = records.find(ticket);
            if (it != records.end()) {
                it->second.committed = true;
                it->second.done_tl = sig_val;
            }
        }
        pending_commit_tickets.clear();
    }

    void releaseTicket(uint32_t ticket) {
        if (ticket == 0u) return;
        std::lock_guard<std::mutex> lock(mutex);
        records.erase(ticket);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        if (vis_buf) {
            vis_buf->release();
            vis_buf = nullptr;
        }
        next_slot = 1u;
        active_sample = false;
        pass_has_vis_buffer = false;
        pass_armed_visibility = false;
        active_sample_ticket = 0u;
        active_sample_target = 0u;
        active_sample_mode = 0u;
        active_sample_slots.clear();
        active_timer = false;
        active_timer_ticket = 0u;
        active_timer_start_ns = 0u;
        pending_commit_tickets.clear();
        records.clear();
    }
};

EngineQueryPool& engQueryPool() {
    static EngineQueryPool* instance = new EngineQueryPool();
    return *instance;
}

static void engQueryPoolOnCommandBufferCommitted(uint64_t sig_val) {
    engQueryPool().onCommandBufferCommitted(sig_val);
}

struct EngineXfbControlState {
    std::mutex mutex;
    bool active = false;
    bool paused = false;
    uint32_t prim_mode = 0u;
};

EngineXfbControlState& engXfbControlState() {
    static EngineXfbControlState* instance = new EngineXfbControlState();
    return *instance;
}

void engQueryControl(void* user,
                    MGLLoweredOpKind kind,
                    void* mtl_cb,
                    void* mtl_encoder,
                    uint32_t query_id,
                    uint32_t target,
                    uint32_t /*index*/) {
    auto* r = static_cast<mgl::Renderer*>(user);
    EngineQueryPool& pool = engQueryPool();

    if (EngineQueryPool::isSampleTarget(target)) {
        if (kind == MGL_OP_QUERY_BEGIN) {
            bool arm_now = false;
            uint32_t arm_mode = 0u;
            uint64_t arm_offset = 0u;
            {
                std::lock_guard<std::mutex> lock(pool.mutex);
                pool.active_sample = true;
                pool.active_sample_ticket = query_id;
                pool.active_sample_target = target;
                pool.active_sample_mode =
                    (target == 0x8914u /* GL_SAMPLES_PASSED */)
                        ? static_cast<uint32_t>(MTL::VisibilityResultModeCounting)
                        : static_cast<uint32_t>(MTL::VisibilityResultModeBoolean);
                pool.active_sample_slots.clear();
                EngineQueryRecord& rec = pool.records[query_id];
                rec = EngineQueryRecord{};
                rec.target = target;
                rec.is_sample = true;
                if (pool.pass_has_vis_buffer && mtl_encoder != nullptr && pool.vis_buf != nullptr) {
                    const uint32_t slot = pool.allocSlotLocked();
                    pool.active_sample_slots.push_back(slot);
                    pool.pass_armed_visibility = true;
                    arm_now = true;
                    arm_mode = pool.active_sample_mode;
                    arm_offset = static_cast<uint64_t>(slot) * sizeof(uint64_t);
                }
            }
            if (arm_now) {
                static_cast<MTL::RenderCommandEncoder*>(mtl_encoder)
                    ->setVisibilityResultMode(
                        static_cast<MTL::VisibilityResultMode>(arm_mode), arm_offset);
            }
        } else if (kind == MGL_OP_QUERY_END) {
            bool disable_enc = false;
            {
                std::lock_guard<std::mutex> lock(pool.mutex);
                disable_enc = pool.pass_armed_visibility && (mtl_encoder != nullptr);
                pool.pass_armed_visibility = false;
                EngineQueryRecord& rec = pool.records[query_id];
                rec.target = target;
                rec.is_sample = true;
                rec.ended = true;
                if (pool.active_sample && pool.active_sample_ticket == query_id) {
                    rec.slots = std::move(pool.active_sample_slots);
                    pool.active_sample_slots.clear();
                    pool.active_sample = false;
                    pool.active_sample_ticket = 0u;
                }
                if (rec.slots.empty()) {
                    rec.value_ready = true;
                    rec.cached_result = 0u;
                    rec.committed = true;
                    rec.done_tl = 0u;
                } else if (!mtl_cb) {
                    rec.committed = true;
                    rec.done_tl = 0u;
                } else {
                    pool.pending_commit_tickets.push_back(query_id);
                }
            }
            if (disable_enc) {
                static_cast<MTL::RenderCommandEncoder*>(mtl_encoder)
                    ->setVisibilityResultMode(MTL::VisibilityResultModeDisabled, 0u);
            }
        }
        return;
    }

    if (target == 0x88BFu /* GL_TIME_ELAPSED */) {
        uint64_t cpu_ts = 0u, gpu_ts = 0u;
        if (r && r->device) {
            r->device->sampleTimestamps(&cpu_ts, &gpu_ts);
        }
        std::lock_guard<std::mutex> lock(pool.mutex);
        if (kind == MGL_OP_QUERY_BEGIN) {
            pool.active_timer = true;
            pool.active_timer_ticket = query_id;
            pool.active_timer_start_ns = gpu_ts;
            EngineQueryRecord& rec = pool.records[query_id];
            rec = EngineQueryRecord{};
            rec.target = target;
        } else if (kind == MGL_OP_QUERY_END) {
            EngineQueryRecord& rec = pool.records[query_id];
            rec.target = target;
            rec.ended = true;
            rec.committed = true;
            rec.value_ready = true;
            if (pool.active_timer && pool.active_timer_ticket == query_id &&
                gpu_ts >= pool.active_timer_start_ns) {
                rec.cached_result = gpu_ts - pool.active_timer_start_ns;
            } else {
                rec.cached_result = 0u;
            }
            pool.active_timer = false;
            pool.active_timer_ticket = 0u;
        }
        return;
    }

    if (kind == MGL_OP_QUERY_COUNTER && target == 0x8E28u /* GL_TIMESTAMP */) {
        uint64_t cpu_ts = 0u, gpu_ts = 0u;
        if (r && r->device) {
            r->device->sampleTimestamps(&cpu_ts, &gpu_ts);
        }
        std::lock_guard<std::mutex> lock(pool.mutex);
        EngineQueryRecord& rec = pool.records[query_id];
        rec = EngineQueryRecord{};
        rec.target = target;
        rec.ended = true;
        rec.committed = true;
        rec.value_ready = true;
        rec.cached_result = gpu_ts;
    }
}

void engXfbControl(void* /*user*/, uint32_t pkt_kind, uint32_t prim_mode) {
    EngineXfbControlState& st = engXfbControlState();
    std::lock_guard<std::mutex> lock(st.mutex);
    switch (static_cast<MGLPacketKind>(pkt_kind)) {
    case MGL_PKT_XFB_BEGIN:
        st.active = true;
        st.paused = false;
        st.prim_mode = prim_mode;
        break;
    case MGL_PKT_XFB_PAUSE:
        if (st.active) st.paused = true;
        break;
    case MGL_PKT_XFB_RESUME:
        if (st.active) st.paused = false;
        break;
    case MGL_PKT_XFB_END:
        st.active = false;
        st.paused = false;
        st.prim_mode = 0u;
        break;
    default:
        break;
    }
}

static EngineVisibilityBind engTakeVisibility(MTL::Device* device) {
    EngineVisibilityBind v = engQueryPool().takeForRenderPass(device);
    if (v.active) return v;
    void *buf = nullptr;
    if (mglRenderQueryVisibility(&buf, &v.mode, &v.offset) == 0 && buf) {
        v.buf = static_cast<MTL::Buffer *>(buf);
        v.active = true;
    }
    return v;
}

static void engAttachVisibility(MTL::RenderPassDescriptor *rp,
                               const EngineVisibilityBind &v) {
    if (v.active && rp)
        rp->setVisibilityResultBuffer(v.buf);
}

static void engArmVisibility(MTL::RenderCommandEncoder *enc,
                            const EngineVisibilityBind &v) {
    if (v.active && enc) {
        enc->setVisibilityResultMode(
            static_cast<MTL::VisibilityResultMode>(v.mode), v.offset);
    }
}

static uint8_t engPixelFormatColorKind(MTL::PixelFormat fmt) {
    switch (fmt) {
    case MTL::PixelFormatR8Sint:
    case MTL::PixelFormatRG8Sint:
    case MTL::PixelFormatRGBA8Sint:
    case MTL::PixelFormatR16Sint:
    case MTL::PixelFormatRG16Sint:
    case MTL::PixelFormatRGBA16Sint:
    case MTL::PixelFormatR32Sint:
    case MTL::PixelFormatRG32Sint:
    case MTL::PixelFormatRGBA32Sint:
        return 1u;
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
        return 2u;
    default:
        return 0u;
    }
}

static MTL::ClearColor engClearColorFromPayload(const MGLPayloadClear* clr, uint32_t idx) {
    if (!clr || idx >= 8u) return MTL::ClearColor::Make(0.0, 0.0, 0.0, 0.0);
    if (clr->color_value_kind[idx] == 1u) {
        return MTL::ClearColor::Make(static_cast<double>(clr->icolor[idx][0]),
                                     static_cast<double>(clr->icolor[idx][1]),
                                     static_cast<double>(clr->icolor[idx][2]),
                                     static_cast<double>(clr->icolor[idx][3]));
    }
    if (clr->color_value_kind[idx] == 2u) {
        return MTL::ClearColor::Make(static_cast<double>(clr->ucolor[idx][0]),
                                     static_cast<double>(clr->ucolor[idx][1]),
                                     static_cast<double>(clr->ucolor[idx][2]),
                                     static_cast<double>(clr->ucolor[idx][3]));
    }
    return MTL::ClearColor::Make(clr->color[idx][0], clr->color[idx][1],
                                 clr->color[idx][2], clr->color[idx][3]);
}

static int engColorAttForDrawSlot(const MGLBlockFramebuffer* fb, uint32_t slot) {
    if (!fb) return -1;
    if (fb->is_default_fbo) return (slot == 0u) ? 0 : -1;
    if (fb->draw_buffer_count > 0u) {
        if (slot >= fb->draw_buffer_count || slot >= MGL_ABI_MAX_COLOR_ATTACHMENTS)
            return -1;
        const uint8_t att = fb->draw_buffers[slot];
        if (att >= MGL_ABI_MAX_COLOR_ATTACHMENTS) return -1;
        if ((fb->color_attachment_mask & (1u << att)) == 0u) return -1;
        return static_cast<int>(att);
    }
    if (slot >= MGL_ABI_MAX_COLOR_ATTACHMENTS) return -1;
    return ((fb->color_attachment_mask & (1u << slot)) != 0u)
        ? static_cast<int>(slot) : -1;
}

static MTL::PixelFormat engLinearPixelFormat(MTL::PixelFormat pf) {
    switch (pf) {
        case MTL::PixelFormatRGBA8Unorm_sRGB: return MTL::PixelFormatRGBA8Unorm;
        case MTL::PixelFormatBGRA8Unorm_sRGB: return MTL::PixelFormatBGRA8Unorm;
        case MTL::PixelFormatR8Unorm_sRGB:    return MTL::PixelFormatR8Unorm;
        case MTL::PixelFormatRG8Unorm_sRGB:   return MTL::PixelFormatRG8Unorm;
        default:                              return pf;
    }
}

static MTL::Texture* engRetainedColorAttachmentView(MTL::Texture* tex, bool force_linear) {
    if (!tex) return nullptr;
    if (force_linear) {
        const MTL::PixelFormat pf = tex->pixelFormat();
        const MTL::PixelFormat lin = engLinearPixelFormat(pf);
        if (lin != pf) {
            if (MTL::Texture* view = tex->newTextureView(lin)) {
                return view;
            }
        }
    }
    tex->retain();
    return tex;
}

static uint32_t engMetalSlotForVertexBinding(uint32_t bidx, bool is_capture) {
    if (bidx < 12u) return 16u + bidx;
    if (is_capture) return 10u + (bidx - 12u); /* 10, 11, 12, 13 */
    if (bidx < 14u) return 16u + bidx;         /* 28, 29 */
    return (bidx == 14u) ? 13u : 12u;          /* 14->13, 15->12 */
}

static uint32_t engLayeredLengthForTexture(MTL::Texture* tex, uint32_t level = 0u) {
    if (!tex) return 1u;
    if (tex->textureType() == MTL::TextureType3D) {
        uint32_t d = static_cast<uint32_t>(tex->depth()) >> level;
        return d > 0u ? d : 1u;
    }
    uint32_t n = static_cast<uint32_t>(tex->arrayLength());
    if (tex->textureType() == MTL::TextureTypeCube) n = 6u;
    else if (tex->textureType() == MTL::TextureTypeCubeArray) n *= 6u;
    return n > 0u ? n : 1u;
}

struct EngUnknownStoreRecord {
    uint8_t color_slot_mask = 0u;
    uint8_t color_att_for_slot[MGL_ABI_MAX_COLOR_ATTACHMENTS] = {};
    bool depth = false;
    bool stencil = false;
};

static std::mutex g_unknown_store_mutex;
static std::unordered_map<void*, EngUnknownStoreRecord> g_unknown_store_map;

static void engRecordUnknownStores(MTL::RenderCommandEncoder* enc,
                                   const EngUnknownStoreRecord& rec) {
    if (!enc) return;
    if (rec.color_slot_mask == 0u && !rec.depth && !rec.stencil) return;
    std::lock_guard<std::mutex> lock(g_unknown_store_mutex);
    g_unknown_store_map[enc] = rec;
}

void engResolveRenderPassStores(void* /*user*/,
                                void* mtl_encoder,
                                uint8_t dc_color_att_mask,
                                bool dc_depth,
                                bool dc_stencil) {
    if (!mtl_encoder) return;
    EngUnknownStoreRecord rec{};
    {
        std::lock_guard<std::mutex> lock(g_unknown_store_mutex);
        auto it = g_unknown_store_map.find(mtl_encoder);
        if (it == g_unknown_store_map.end()) return;
        rec = it->second;
        g_unknown_store_map.erase(it);
    }
    auto* enc = static_cast<MTL::RenderCommandEncoder*>(mtl_encoder);
    for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
        if ((rec.color_slot_mask & (1u << slot)) == 0u) continue;
        const uint8_t att_idx = rec.color_att_for_slot[slot];
        const bool dc = (dc_color_att_mask & (1u << att_idx)) != 0u;
        enc->setColorStoreAction(
            dc ? MTL::StoreActionDontCare : MTL::StoreActionStore, slot);
    }
    if (rec.depth) {
        enc->setDepthStoreAction(
            dc_depth ? MTL::StoreActionDontCare : MTL::StoreActionStore);
    }
    if (rec.stencil) {
        enc->setStencilStoreAction(
            dc_stencil ? MTL::StoreActionDontCare : MTL::StoreActionStore);
    }
}

static thread_local const char* tls_pass_split_reason = nullptr;

void engNotePassSplitReason(void* /*user*/, const char* reason) {
    tls_pass_split_reason = reason;
}

void* engBeginRenderPassFB(void* user,
                          void* mtl_cb,
                          const MGLBlockFramebuffer* fb,
                          bool has_clear,
                          const MGLPayloadClear* clear_data) {
    const char* split_reason = tls_pass_split_reason;
    tls_pass_split_reason = nullptr;
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!r || !r->runtime || !cb || !fb) return nullptr;
    EngineAutoreleaseScope arp;
    MGLResourceTable* res_tbl = mglRuntimeResources(r->runtime);
    if (!res_tbl) return nullptr;

    MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
    if (!rp) return nullptr;

    bool has_any_attachment = false;
    bool any_layered = false;
    uint32_t layered_len = UINT32_MAX;
    uint32_t pass_samples = 1u;
    const uint32_t clr_mask = (has_clear && clear_data) ? clear_data->clear_mask : 0u;
    EngUnknownStoreRecord unknown_stores{};

    if (fb->is_default_fbo) {
        const bool omit_def_d = (fb->is_default_fbo & 2u) != 0u;
        const bool omit_def_s = (fb->is_default_fbo & 4u) != 0u;
        MTL::Texture* def_c = nullptr;
        MTL::Texture* def_d = nullptr;
        MTL::Texture* def_s = nullptr;
        engDefaultFBState().snapshot(def_c, def_d, def_s);
        if (fb->color[0].texture_id != MGL_RESOURCE_ID_INVALID) {
            void* obj = mglResourceTableGetObject(res_tbl, fb->color[0].texture_id);
            if (obj) {
                if (def_c) def_c->release();
                def_c = static_cast<MTL::Texture*>(obj);
                def_c->retain();
            }
        }
        const bool need_def_d = !omit_def_d;
        const bool need_def_s = !omit_def_s;
        const bool miss_def_d = need_def_d && (!def_d ||
                                               def_d->width() != def_c->width() ||
                                               def_d->height() != def_c->height());
        const bool miss_def_s = need_def_s && (!def_s ||
                                               def_s->width() != def_c->width() ||
                                               def_s->height() != def_c->height());
        if (def_c && (miss_def_d || miss_def_s)) {
            engDefaultFBState().ensureDepthStencil(
                r->device,
                static_cast<uint32_t>(def_c->width()),
                static_cast<uint32_t>(def_c->height()),
                need_def_d,
                need_def_s);
            MTL::Texture* nc = nullptr;
            MTL::Texture* nd = nullptr;
            MTL::Texture* ns = nullptr;
            engDefaultFBState().snapshot(nc, nd, ns);
            if (nc) nc->release();
            if (def_d) def_d->release();
            if (def_s) def_s->release();
            def_d = nd;
            def_s = ns;
        }
        if (def_c) {
            auto* att = rp->colorAttachments()->object(0);
            att->setTexture(def_c);
            if ((clr_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) &&
                (clear_data->color_buf_mask & 1u)) {
                att->setLoadAction(MTL::LoadActionClear);
                att->setClearColor(MTL::ClearColor::Make(
                    clear_data->color[0][0], clear_data->color[0][1],
                    clear_data->color[0][2], clear_data->color[0][3]));
            } else if ((fb->color[0].pad[0] & 2u) != 0u) {
                att->setLoadAction(MTL::LoadActionDontCare);
            } else {
                att->setLoadAction(MTL::LoadActionLoad);
            }
            if ((fb->color[0].pad[0] & 1u) != 0u) {
                att->setStoreAction(MTL::StoreActionDontCare);
            } else if ((fb->color[0].pad[0] & 4u) != 0u && def_c->sampleCount() <= 1u) {
                att->setStoreAction(MTL::StoreActionUnknown);
                unknown_stores.color_slot_mask |= 1u;
                unknown_stores.color_att_for_slot[0] = 0u;
            } else {
                att->setStoreAction(MTL::StoreActionStore);
            }
            has_any_attachment = true;
        }
        if (def_d && !omit_def_d) {
            auto* datt = rp->depthAttachment();
            datt->setTexture(def_d);
            if (clr_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) {
                datt->setLoadAction(MTL::LoadActionClear);
                datt->setClearDepth(clear_data->depth);
            } else if ((fb->depth.pad[0] & 2u) != 0u) {
                datt->setLoadAction(MTL::LoadActionDontCare);
            } else {
                datt->setLoadAction(MTL::LoadActionLoad);
            }
            if ((fb->depth.pad[0] & 1u) != 0u) {
                datt->setStoreAction(MTL::StoreActionDontCare);
            } else if ((fb->depth.pad[0] & 4u) != 0u && def_d->sampleCount() <= 1u) {
                datt->setStoreAction(MTL::StoreActionUnknown);
                unknown_stores.depth = true;
            } else {
                datt->setStoreAction(MTL::StoreActionStore);
            }
            has_any_attachment = true;
        }
        if (def_s && !omit_def_s) {
            auto* satt = rp->stencilAttachment();
            satt->setTexture(def_s);
            if (clr_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) {
                satt->setLoadAction(MTL::LoadActionClear);
                satt->setClearStencil(clear_data->stencil);
            } else if ((fb->stencil.pad[0] & 2u) != 0u) {
                satt->setLoadAction(MTL::LoadActionDontCare);
            } else {
                satt->setLoadAction(MTL::LoadActionLoad);
            }
            if ((fb->stencil.pad[0] & 1u) != 0u) {
                satt->setStoreAction(MTL::StoreActionDontCare);
            } else if ((fb->stencil.pad[0] & 4u) != 0u && def_s->sampleCount() <= 1u) {
                satt->setStoreAction(MTL::StoreActionUnknown);
                unknown_stores.stencil = true;
            } else {
                satt->setStoreAction(MTL::StoreActionStore);
            }
            has_any_attachment = true;
        }
        EngineVisibilityBind vis;
        if (has_any_attachment) vis = engTakeVisibility(r->device);
        engAttachVisibility(rp, vis);
        MTL::RenderCommandEncoder* enc = has_any_attachment ? cb->renderCommandEncoder(rp) : nullptr;
        if (enc) {
            enc->retain();
            engRecordUnknownStores(enc, unknown_stores);
            if (engEncoderLabelsEnabled()) {
                char lbl[128];
                const uint32_t w = def_c ? static_cast<uint32_t>(def_c->width()) : fb->width;
                const uint32_t h = def_c ? static_cast<uint32_t>(def_c->height()) : fb->height;
                if (split_reason && split_reason[0]) {
                    std::snprintf(lbl, sizeof(lbl), "MGL RP default %ux%u clr=0x%x%s%s r=%s",
                                  w, h, clr_mask,
                                  omit_def_d ? " noD" : "",
                                  omit_def_s ? " noS" : "",
                                  split_reason);
                } else {
                    std::snprintf(lbl, sizeof(lbl), "MGL RP default %ux%u clr=0x%x%s%s",
                                  w, h, clr_mask,
                                  omit_def_d ? " noD" : "",
                                  omit_def_s ? " noS" : "");
                }
                enc->setLabel(NS::String::string(lbl, NS::UTF8StringEncoding));
            }
            engArmVisibility(enc, vis);
        }
        rp->release();
        if (def_c) def_c->release();
        if (def_d) def_d->release();
        if (def_s) def_s->release();
        return enc;
    }

    bool has_any_color_slot = false;
    for (uint32_t slot = 0; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
        const int att_idx = engColorAttForDrawSlot(fb, slot);
        if (att_idx < 0) continue;
        MGLResourceId tex_id = fb->color[att_idx].texture_id;
        if (tex_id == MGL_RESOURCE_ID_INVALID) continue;
        void* obj = mglResourceTableGetObject(res_tbl, tex_id);
        if (!obj) continue;
        auto* att = rp->colorAttachments()->object(slot);
        auto* raw_tex = static_cast<MTL::Texture*>(obj);
        const bool force_linear = (fb->color[att_idx].pad[1] & (1u << 1)) != 0u;
        MTL::Texture* tex = engRetainedColorAttachmentView(raw_tex, force_linear);
        engSetAttachmentTexture(att, tex, fb->color[att_idx].level,
                               fb->color[att_idx].layered ? 0u : fb->color[att_idx].layer);
        if (tex->sampleCount() > pass_samples) pass_samples = static_cast<uint32_t>(tex->sampleCount());
        if (fb->color[att_idx].layered) {
            const uint32_t n = engLayeredLengthForTexture(tex, fb->color[att_idx].level);
            if (n < layered_len) layered_len = n;
            any_layered = true;
        }
        if ((clr_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) &&
            (clear_data->color_buf_mask & (1u << att_idx))) {
            att->setLoadAction(MTL::LoadActionClear);
            att->setClearColor(engClearColorFromPayload(clear_data, static_cast<uint32_t>(att_idx)));
        } else if ((fb->color[att_idx].pad[0] & 2u) != 0u) {
            att->setLoadAction(MTL::LoadActionDontCare);
        } else {
            att->setLoadAction(MTL::LoadActionLoad);
        }
        if ((fb->color[att_idx].pad[0] & 1u) != 0u) {
            att->setStoreAction(MTL::StoreActionDontCare);
        } else if ((fb->color[att_idx].pad[0] & 4u) != 0u && tex->sampleCount() <= 1u) {
            att->setStoreAction(MTL::StoreActionUnknown);
            unknown_stores.color_slot_mask |= static_cast<uint8_t>(1u << slot);
            unknown_stores.color_att_for_slot[slot] = static_cast<uint8_t>(att_idx);
        } else {
            att->setStoreAction(MTL::StoreActionStore);
        }
        tex->release();
        has_any_attachment = true;
        has_any_color_slot = true;
    }

    if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id);
        if (obj) {
            auto* datt = rp->depthAttachment();
            auto* tex = static_cast<MTL::Texture*>(obj);
            engSetAttachmentTexture(datt, tex, fb->depth.level,
                                   fb->depth.layered ? 0u : fb->depth.layer);
            if (tex->sampleCount() > pass_samples) pass_samples = static_cast<uint32_t>(tex->sampleCount());
            if (fb->depth.layered) {
                const uint32_t n = engLayeredLengthForTexture(tex, fb->depth.level);
                if (n < layered_len) layered_len = n;
                any_layered = true;
            }
            if (clr_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) {
                datt->setLoadAction(MTL::LoadActionClear);
                datt->setClearDepth(clear_data->depth);
            } else if ((fb->depth.pad[0] & 2u) != 0u) {
                datt->setLoadAction(MTL::LoadActionDontCare);
            } else {
                datt->setLoadAction(MTL::LoadActionLoad);
            }
            if ((fb->depth.pad[0] & 1u) != 0u) {
                datt->setStoreAction(MTL::StoreActionDontCare);
            } else if ((fb->depth.pad[0] & 4u) != 0u && tex->sampleCount() <= 1u) {
                datt->setStoreAction(MTL::StoreActionUnknown);
                unknown_stores.depth = true;
            } else {
                datt->setStoreAction(MTL::StoreActionStore);
            }
            has_any_attachment = true;
        }
    }

    if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id);
        if (obj) {
            auto* satt = rp->stencilAttachment();
            auto* tex = static_cast<MTL::Texture*>(obj);
            engSetAttachmentTexture(satt, tex, fb->stencil.level,
                                   fb->stencil.layered ? 0u : fb->stencil.layer);
            if (tex->sampleCount() > pass_samples) pass_samples = static_cast<uint32_t>(tex->sampleCount());
            if (fb->stencil.layered) {
                const uint32_t n = engLayeredLengthForTexture(tex, fb->stencil.level);
                if (n < layered_len) layered_len = n;
                any_layered = true;
            }
            if (clr_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) {
                satt->setLoadAction(MTL::LoadActionClear);
                satt->setClearStencil(clear_data->stencil);
            } else if ((fb->stencil.pad[0] & 2u) != 0u) {
                satt->setLoadAction(MTL::LoadActionDontCare);
            } else {
                satt->setLoadAction(MTL::LoadActionLoad);
            }
            if ((fb->stencil.pad[0] & 1u) != 0u) {
                satt->setStoreAction(MTL::StoreActionDontCare);
            } else if ((fb->stencil.pad[0] & 4u) != 0u && tex->sampleCount() <= 1u) {
                satt->setStoreAction(MTL::StoreActionUnknown);
                unknown_stores.stencil = true;
            } else {
                satt->setStoreAction(MTL::StoreActionStore);
            }
            has_any_attachment = true;
        }
    }

    if (!any_layered) {
        layered_len = (!has_any_attachment && fb->default_layers > 1u)
            ? fb->default_layers : 1u;
    } else if (layered_len == UINT32_MAX || layered_len == 0u) {
        layered_len = 1u;
    }

    if ((has_any_attachment || (fb->width > 0u && fb->height > 0u)) &&
        !has_any_color_slot && r->device) {
        if (!has_any_attachment && (*fb).samples > 1u) {
            uint32_t s = (*fb).samples;
            while (s > 1u && !r->device->supportsTextureSampleCount(s)) s >>= 1u;
            pass_samples = s > 0u ? s : 1u;
        }
        MTL::Texture* dummy = engDepthOnlyColor(
            r->device, fb->width, fb->height, layered_len, pass_samples);
        if (dummy) {
            auto* att = rp->colorAttachments()->object(0);
            att->setTexture(dummy);
            att->setLoadAction(MTL::LoadActionDontCare);
            att->setStoreAction(MTL::StoreActionDontCare);
            has_any_attachment = true;
        }
    }

    if (layered_len > 1u)
        rp->setRenderTargetArrayLength(layered_len);

    EngineVisibilityBind vis;
    if (has_any_attachment) vis = engTakeVisibility(r->device);
    engAttachVisibility(rp, vis);

    MTL::RenderCommandEncoder* enc = nullptr;
    if (has_any_attachment) {
        enc = cb->renderCommandEncoder(rp);
        if (enc) {
            enc->retain();
            engRecordUnknownStores(enc, unknown_stores);
            if (engEncoderLabelsEnabled()) {
                uint32_t c0_id = 0u;
                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                    if ((fb->color_attachment_mask & (1u << ci)) != 0u &&
                        fb->color[ci].texture_id != MGL_RESOURCE_ID_INVALID) {
                        c0_id = fb->color[ci].texture_id;
                        break;
                    }
                }
                char lbl[128];
                if (split_reason && split_reason[0]) {
                    std::snprintf(lbl, sizeof(lbl), "MGL RP fbo %ux%u c0=%u cm=0x%x d=%u s=%u clr=0x%x r=%s",
                                  fb->width, fb->height,
                                  c0_id,
                                  static_cast<unsigned>(fb->color_attachment_mask),
                                  fb->depth.texture_id != MGL_RESOURCE_ID_INVALID ? 1u : 0u,
                                  fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID ? 1u : 0u,
                                  clr_mask,
                                  split_reason);
                } else {
                    std::snprintf(lbl, sizeof(lbl), "MGL RP fbo %ux%u c0=%u cm=0x%x d=%u s=%u clr=0x%x",
                                  fb->width, fb->height,
                                  c0_id,
                                  static_cast<unsigned>(fb->color_attachment_mask),
                                  fb->depth.texture_id != MGL_RESOURCE_ID_INVALID ? 1u : 0u,
                                  fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID ? 1u : 0u,
                                  clr_mask);
                }
                enc->setLabel(NS::String::string(lbl, NS::UTF8StringEncoding));
            }
            engArmVisibility(enc, vis);
        }
    }
    rp->release();
    return enc;
}

static MTL::Library* engGetClearLibrary(MTL::Device* device) {
    if (!device) return nullptr;
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.clear_lib) return cache.clear_lib;
    }
    static constexpr const char kClearMSL[] = R"(
#include <metal_stdlib>
using namespace metal;
struct ClearVertOut {
    float4 pos [[position]];
};
vertex ClearVertOut mgl_clear_vs(uint vid [[vertex_id]],
                                    constant float& clear_depth [[buffer(0)]]) {
    constexpr float2 pts[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    ClearVertOut o;
    o.pos = float4(pts[vid], clear_depth, 1.0);
    return o;
}
fragment float4 mgl_clear_fs_float(constant float4& c [[buffer(0)]]) {
    return c;
}
fragment int4 mgl_clear_fs_sint(constant int4& c [[buffer(0)]]) {
    return c;
}
fragment uint4 mgl_clear_fs_uint(constant uint4& c [[buffer(0)]]) {
    return c;
}
)";
    NS::Error* err = nullptr;
    MTL::Library* lib = device->newLibrary(
        NS::String::string(kClearMSL, NS::UTF8StringEncoding), nullptr, &err);
    if (!lib) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.clear_lib) {
        lib->release();
        return cache.clear_lib;
    }
    cache.clear_lib = lib;
    return lib;
}

static MTL::RenderPipelineState* engGetClearPSO(MTL::Device* device,
                                               MTL::PixelFormat color_fmt,
                                               MTL::PixelFormat depth_fmt,
                                               MTL::PixelFormat stencil_fmt,
                                               uint32_t sample_count,
                                               uint8_t color_wmask) {
    if (!device) return nullptr;
    const uint32_t sc = sample_count ? sample_count : 1u;
    const uint64_t key =
        (static_cast<uint64_t>(color_fmt) & 0xFFFFull) |
        ((static_cast<uint64_t>(depth_fmt) & 0xFFFFull) << 16) |
        ((static_cast<uint64_t>(stencil_fmt) & 0xFFFFull) << 32) |
        ((static_cast<uint64_t>(sc) & 0xFFull) << 48) |
        ((static_cast<uint64_t>(color_wmask) & 0xFull) << 56);
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.clear_psos.find(key);
        if (it != cache.clear_psos.end()) return it->second;
    }
    MTL::Library* lib = engGetClearLibrary(device);
    if (!lib) return nullptr;
    MTL::Function* vs = lib->newFunction(
        NS::String::string("mgl_clear_vs", NS::UTF8StringEncoding));
    if (!vs) return nullptr;
    MTL::Function* fs = nullptr;
    if (color_fmt != MTL::PixelFormatInvalid) {
        const uint8_t kind = engPixelFormatColorKind(color_fmt);
        const char* fn_name = (kind == 1u) ? "mgl_clear_fs_sint"
                            : (kind == 2u) ? "mgl_clear_fs_uint"
                                           : "mgl_clear_fs_float";
        fs = lib->newFunction(NS::String::string(fn_name, NS::UTF8StringEncoding));
        if (!fs) {
            vs->release();
            return nullptr;
        }
    }
    MTL::RenderPipelineDescriptor* desc =
        MTL::RenderPipelineDescriptor::alloc()->init();
    if (!desc) {
        vs->release();
        if (fs) fs->release();
        return nullptr;
    }
    desc->setVertexFunction(vs);
    desc->setFragmentFunction(fs);
    desc->setRasterSampleCount(sc);
    if (color_fmt != MTL::PixelFormatInvalid) {
        auto* ca = desc->colorAttachments()->object(0);
        ca->setPixelFormat(color_fmt);
        ca->setBlendingEnabled(false);
        MTL::ColorWriteMask wm = MTL::ColorWriteMaskNone;
        if (color_wmask & 1u) wm |= MTL::ColorWriteMaskRed;
        if (color_wmask & 2u) wm |= MTL::ColorWriteMaskGreen;
        if (color_wmask & 4u) wm |= MTL::ColorWriteMaskBlue;
        if (color_wmask & 8u) wm |= MTL::ColorWriteMaskAlpha;
        ca->setWriteMask(wm);
    }
    if (depth_fmt != MTL::PixelFormatInvalid) {
        desc->setDepthAttachmentPixelFormat(depth_fmt);
    }
    if (stencil_fmt != MTL::PixelFormatInvalid) {
        desc->setStencilAttachmentPixelFormat(stencil_fmt);
    }
    if (auto* vb = desc->vertexBuffers()->object(0)) {
        vb->setMutability(MTL::MutabilityImmutable);
    }
    if (fs) {
        if (auto* fb0 = desc->fragmentBuffers()->object(0)) {
            fb0->setMutability(MTL::MutabilityImmutable);
        }
    }
    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso =
        engBinaryArchiveCache().createRenderPSO(device, desc, true, &err);
    desc->release();
    vs->release();
    if (fs) fs->release();
    if (!pso) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.clear_psos.emplace(key, pso);
    if (!inserted) {
        pso->release();
        return it->second;
    }
    return pso;
}

static MTL::DepthStencilState* engGetClearDSS(MTL::Device* device,
                                             bool write_depth,
                                             bool write_stencil,
                                             uint8_t stencil_wmask) {
    if (!device) return nullptr;
    const uint32_t key =
        (write_depth ? 1u : 0u) |
        (write_stencil ? 2u : 0u) |
        (static_cast<uint32_t>(stencil_wmask) << 8);
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.clear_ds_states.find(key);
        if (it != cache.clear_ds_states.end()) return it->second;
    }
    MTL::DepthStencilDescriptor* desc =
        MTL::DepthStencilDescriptor::alloc()->init();
    if (!desc) return nullptr;
    desc->setDepthCompareFunction(MTL::CompareFunctionAlways);
    desc->setDepthWriteEnabled(write_depth);
    if (write_stencil) {
        MTL::StencilDescriptor* sd = MTL::StencilDescriptor::alloc()->init();
        if (sd) {
            sd->setStencilCompareFunction(MTL::CompareFunctionAlways);
            sd->setStencilFailureOperation(MTL::StencilOperationReplace);
            sd->setDepthFailureOperation(MTL::StencilOperationReplace);
            sd->setDepthStencilPassOperation(MTL::StencilOperationReplace);
            sd->setReadMask(0xFFu);
            sd->setWriteMask(stencil_wmask);
            desc->setFrontFaceStencil(sd);
            desc->setBackFaceStencil(sd);
            sd->release();
        }
    }
    MTL::DepthStencilState* ds = device->newDepthStencilState(desc);
    desc->release();
    if (!ds) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.clear_ds_states.emplace(key, ds);
    if (!inserted) {
        ds->release();
        return it->second;
    }
    return ds;
}

static void engClearSliceRange(MTL::Texture* tex,
                              uint32_t level,
                              uint32_t base_layer,
                              bool layered,
                              uint32_t fb_samples,
                              uint32_t& out_start,
                              uint32_t& out_count) {
    out_start = base_layer;
    out_count = 1u;
    if (!tex) return;
    const MTL::TextureType tt = tex->textureType();
    if (layered) {
        out_start = 0u;
        if (tt == MTL::TextureType3D) {
            const uint32_t d = static_cast<uint32_t>(tex->depth() >> level);
            out_count = d ? d : 1u;
        } else {
            out_count = engLayeredLengthForTexture(tex);
        }
    } else if (fb_samples > 1u && tt == MTL::TextureType2DArray &&
               tex->sampleCount() == 1u) {
        const uint32_t arr_len = static_cast<uint32_t>(tex->arrayLength());
        if (base_layer < arr_len) {
            uint32_t n = fb_samples;
            if (base_layer + n > arr_len) n = arr_len - base_layer;
            out_count = n ? n : 1u;
        }
    }
}

struct InlineClearPSOKey {
    MTL::PixelFormat color_fmts[MGL_ABI_MAX_COLOR_ATTACHMENTS] = {};
    uint8_t color_wmask[MGL_ABI_MAX_COLOR_ATTACHMENTS] = {};
    MTL::PixelFormat depth_fmt = MTL::PixelFormatInvalid;
    MTL::PixelFormat stencil_fmt = MTL::PixelFormatInvalid;
    uint32_t sample_count = 1u;
    uint8_t has_color_write = 0u;
    uint8_t pad[3] = {};

    bool operator==(const InlineClearPSOKey& o) const {
        return std::memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct InlineClearPSOKeyHash {
    size_t operator()(const InlineClearPSOKey& k) const {
        uint64_t h = 14695981039346656037ull;
        const auto* bytes = reinterpret_cast<const uint8_t*>(&k);
        for (size_t i = 0; i < sizeof(k); ++i) {
            h ^= bytes[i];
            h *= 1099511628211ull;
        }
        return static_cast<size_t>(h);
    }
};

static bool engPassDiagTakeSlot() {
    static const bool kPassDiag =
        std::getenv("MGL_PASS_DIAG") && std::getenv("MGL_PASS_DIAG")[0] == '1';
    if (!kPassDiag) return false;
    static std::atomic<int> s_diag_budget{80};
    return s_diag_budget.fetch_sub(1, std::memory_order_relaxed) > 0;
}

static MTL::RenderPipelineState* engGetInlineClearPSO(MTL::Device* device,
                                                      const InlineClearPSOKey& key) {
    if (!device) return nullptr;
    static std::mutex s_mu;
    static std::unordered_map<InlineClearPSOKey, MTL::RenderPipelineState*, InlineClearPSOKeyHash> s_cache;
    {
        std::lock_guard<std::mutex> lock(s_mu);
        auto it = s_cache.find(key);
        if (it != s_cache.end()) return it->second;
    }
    MTL::Library* lib = engGetClearLibrary(device);
    if (!lib) {
        if (engPassDiagTakeSlot()) {
            std::fprintf(stderr, "[MGL_PASS_DIAG] engGetInlineClearPSO: clear_lib null\n");
        }
        return nullptr;
    }
    MTL::Function* vs = lib->newFunction(
        NS::String::string("mgl_clear_vs", NS::UTF8StringEncoding));
    if (!vs) return nullptr;
    MTL::Function* fs = nullptr;
    if (key.has_color_write && key.color_fmts[0] != MTL::PixelFormatInvalid) {
        const uint8_t kind = engPixelFormatColorKind(key.color_fmts[0]);
        const char* fn_name = (kind == 1u) ? "mgl_clear_fs_sint"
                            : (kind == 2u) ? "mgl_clear_fs_uint"
                                           : "mgl_clear_fs_float";
        fs = lib->newFunction(NS::String::string(fn_name, NS::UTF8StringEncoding));
        if (!fs) {
            vs->release();
            return nullptr;
        }
    }
    MTL::RenderPipelineDescriptor* desc =
        MTL::RenderPipelineDescriptor::alloc()->init();
    if (!desc) {
        vs->release();
        if (fs) fs->release();
        return nullptr;
    }
    desc->setVertexFunction(vs);
    desc->setFragmentFunction(fs);
    desc->setRasterSampleCount(key.sample_count ? key.sample_count : 1u);
    for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
        if (key.color_fmts[slot] == MTL::PixelFormatInvalid) continue;
        auto* ca = desc->colorAttachments()->object(slot);
        ca->setPixelFormat(key.color_fmts[slot]);
        ca->setBlendingEnabled(false);
        MTL::ColorWriteMask wm = MTL::ColorWriteMaskNone;
        if (key.has_color_write && slot == 0u) {
            if (key.color_wmask[0] & 1u) wm |= MTL::ColorWriteMaskRed;
            if (key.color_wmask[0] & 2u) wm |= MTL::ColorWriteMaskGreen;
            if (key.color_wmask[0] & 4u) wm |= MTL::ColorWriteMaskBlue;
            if (key.color_wmask[0] & 8u) wm |= MTL::ColorWriteMaskAlpha;
        }
        ca->setWriteMask(wm);
    }
    if (key.depth_fmt != MTL::PixelFormatInvalid) {
        desc->setDepthAttachmentPixelFormat(key.depth_fmt);
    }
    if (key.stencil_fmt != MTL::PixelFormatInvalid) {
        desc->setStencilAttachmentPixelFormat(key.stencil_fmt);
    }
    if (auto* vb = desc->vertexBuffers()->object(0)) {
        vb->setMutability(MTL::MutabilityImmutable);
    }
    if (fs) {
        if (auto* fb0 = desc->fragmentBuffers()->object(0)) {
            fb0->setMutability(MTL::MutabilityImmutable);
        }
    }
    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso =
        engBinaryArchiveCache().createRenderPSO(device, desc, true, &err);
    if (!pso && engPassDiagTakeSlot()) {
        const char* msg = (err && err->localizedDescription())
            ? err->localizedDescription()->utf8String()
            : "(no error)";
        std::fprintf(stderr,
                     "[MGL_PASS_DIAG] engGetInlineClearPSO: pso_null has_cw=%u c0=%u d=%u s=%u sc=%u err=%s\n",
                     key.has_color_write,
                     static_cast<unsigned>(key.color_fmts[0]),
                     static_cast<unsigned>(key.depth_fmt),
                     static_cast<unsigned>(key.stencil_fmt),
                     key.sample_count,
                     msg ? msg : "(null)");
    }
    desc->release();
    vs->release();
    if (fs) fs->release();
    if (!pso) return nullptr;
    std::lock_guard<std::mutex> lock(s_mu);
    auto [it, inserted] = s_cache.emplace(key, pso);
    if (!inserted) {
        pso->release();
        return it->second;
    }
    return pso;
}

extern "C" int mglRenderActivePassHasVisibility(void);

bool engClearInlineInPass(void* user,
                          void* mtl_render_encoder,
                          const MGLBlockFramebuffer* active_fb,
                          const MGLPayloadClear* clr) {
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->device || !r->runtime || !mtl_render_encoder || !active_fb || !clr) {
        if (engPassDiagTakeSlot()) {
            std::fprintf(stderr, "[MGL_PASS_DIAG] engClearInlineInPass: null arg\n");
        }
        return false;
    }
    if (mglRenderActivePassHasVisibility()) {
        if (engPassDiagTakeSlot()) {
            std::fprintf(stderr, "[MGL_PASS_DIAG] engClearInlineInPass: has_vis clr_mask=0x%x\n",
                         clr->clear_mask);
        }
        return false;
    }
    const bool want_c = (clr->clear_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) != 0u;
    const bool want_d = (clr->clear_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) != 0u;
    const bool want_s = (clr->clear_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) != 0u &&
                        (clr->stencil_write_mask & 0xFFu) != 0u;
    if (!want_c && !want_d && !want_s) return true;

    EngineAutoreleaseScope arp;
    MGLResourceTable* res_tbl = mglRuntimeResources(r->runtime);
    if (!res_tbl) return false;

    InlineClearPSOKey key{};
    uint32_t fb_w = active_fb->width;
    uint32_t fb_h = active_fb->height;
    uint32_t sample_count = 1u;
    uint32_t active_color_slot_count = 0u;
    int color_att0 = -1;

    if (active_fb->is_default_fbo) {
        const bool omit_def_d = (active_fb->is_default_fbo & 2u) != 0u;
        const bool omit_def_s = (active_fb->is_default_fbo & 4u) != 0u;
        MTL::Texture* def_c = nullptr;
        MTL::Texture* def_d = nullptr;
        MTL::Texture* def_s = nullptr;
        engDefaultFBState().snapshot(def_c, def_d, def_s);
        if (active_fb->color[0].texture_id != MGL_RESOURCE_ID_INVALID) {
            void* obj = mglResourceTableGetObject(res_tbl, active_fb->color[0].texture_id);
            if (obj) {
                if (def_c) def_c->release();
                def_c = static_cast<MTL::Texture*>(obj);
                def_c->retain();
            }
        }
        if (def_c) {
            key.color_fmts[0] = def_c->pixelFormat();
            fb_w = static_cast<uint32_t>(def_c->width());
            fb_h = static_cast<uint32_t>(def_c->height());
            if (def_c->sampleCount() > sample_count) sample_count = static_cast<uint32_t>(def_c->sampleCount());
            active_color_slot_count = 1u;
            color_att0 = 0;
        }
        if (def_d && !omit_def_d) {
            key.depth_fmt = def_d->pixelFormat();
            if (def_d->sampleCount() > sample_count) sample_count = static_cast<uint32_t>(def_d->sampleCount());
        }
        if (def_s && !omit_def_s) {
            key.stencil_fmt = def_s->pixelFormat();
            if (def_s->sampleCount() > sample_count) sample_count = static_cast<uint32_t>(def_s->sampleCount());
        }
        if (def_c) def_c->release();
        if (def_d) def_d->release();
        if (def_s) def_s->release();
    } else {
        for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
            const int att_idx = engColorAttForDrawSlot(active_fb, slot);
            if (att_idx < 0) continue;
            const auto& ad = active_fb->color[att_idx];
            if (ad.texture_id == MGL_RESOURCE_ID_INVALID) continue;
            if (ad.layered || (ad.pad[1] & 1u) != 0u) {
                if (engPassDiagTakeSlot()) {
                    std::fprintf(stderr,
                                 "[MGL_PASS_DIAG] engClearInlineInPass: color_layered slot=%u layered=%u pad1=0x%x\n",
                                 slot, ad.layered, ad.pad[1]);
                }
                return false;
            }
            void* obj = mglResourceTableGetObject(res_tbl, ad.texture_id);
            if (!obj) continue;
            auto* tex = static_cast<MTL::Texture*>(obj);
            MTL::PixelFormat pf = tex->pixelFormat();
            if (ad.pad[1] & (1u << 1)) pf = engLinearPixelFormat(pf);
            key.color_fmts[slot] = pf;
            if (tex->sampleCount() > sample_count) sample_count = static_cast<uint32_t>(tex->sampleCount());
            if (slot == 0u) color_att0 = att_idx;
            ++active_color_slot_count;
        }
        if (active_fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (active_fb->depth.layered || (active_fb->depth.pad[1] & 1u) != 0u) {
                if (engPassDiagTakeSlot()) {
                    std::fprintf(stderr,
                                 "[MGL_PASS_DIAG] engClearInlineInPass: depth_layered layered=%u pad1=0x%x\n",
                                 active_fb->depth.layered, active_fb->depth.pad[1]);
                }
                return false;
            }
            void* obj = mglResourceTableGetObject(res_tbl, active_fb->depth.texture_id);
            if (obj) {
                auto* tex = static_cast<MTL::Texture*>(obj);
                key.depth_fmt = tex->pixelFormat();
                if (tex->sampleCount() > sample_count) sample_count = static_cast<uint32_t>(tex->sampleCount());
            }
        }
        if (active_fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (active_fb->stencil.layered || (active_fb->stencil.pad[1] & 1u) != 0u) {
                if (engPassDiagTakeSlot()) {
                    std::fprintf(stderr,
                                 "[MGL_PASS_DIAG] engClearInlineInPass: stencil_layered layered=%u pad1=0x%x\n",
                                 active_fb->stencil.layered, active_fb->stencil.pad[1]);
                }
                return false;
            }
            void* obj = mglResourceTableGetObject(res_tbl, active_fb->stencil.texture_id);
            if (obj) {
                auto* tex = static_cast<MTL::Texture*>(obj);
                key.stencil_fmt = tex->pixelFormat();
                if (tex->sampleCount() > sample_count) sample_count = static_cast<uint32_t>(tex->sampleCount());
            }
        }
        if (active_color_slot_count == 0u) {
            key.color_fmts[0] = MTL::PixelFormatBGRA8Unorm;
        }
    }

    if (fb_w == 0u || fb_h == 0u) {
        if (engPassDiagTakeSlot()) {
            std::fprintf(stderr, "[MGL_PASS_DIAG] engClearInlineInPass: zero_dims %ux%u\n", fb_w, fb_h);
        }
        return false;
    }
    if (want_d && key.depth_fmt == MTL::PixelFormatInvalid) {
        if (engPassDiagTakeSlot()) {
            std::fprintf(stderr, "[MGL_PASS_DIAG] engClearInlineInPass: no_depth_fmt clr_mask=0x%x\n", clr->clear_mask);
        }
        return false;
    }
    if (want_s && key.stencil_fmt == MTL::PixelFormatInvalid) {
        if (engPassDiagTakeSlot()) {
            std::fprintf(stderr, "[MGL_PASS_DIAG] engClearInlineInPass: no_stencil_fmt clr_mask=0x%x\n", clr->clear_mask);
        }
        return false;
    }
    if (want_c) {
        if (active_color_slot_count != 1u || color_att0 < 0 ||
            key.color_fmts[0] == MTL::PixelFormatInvalid ||
            (clr->color_buf_mask & (1u << color_att0)) == 0u) {
            if (engPassDiagTakeSlot()) {
                std::fprintf(stderr,
                             "[MGL_PASS_DIAG] engClearInlineInPass: color_check slots=%u att0=%d fmt=%u cbuf=0x%x\n",
                             active_color_slot_count, color_att0,
                             static_cast<unsigned>(key.color_fmts[0]), clr->color_buf_mask);
            }
            return false;
        }
        key.color_wmask[0] = clr->color_write_mask[color_att0] & 0xFu;
        key.has_color_write = (key.color_wmask[0] != 0u) ? 1u : 0u;
    }
    key.sample_count = sample_count ? sample_count : 1u;

    MTL::ScissorRect sc{};
    if ((clr->flags & MGL_CLEAR_FLAG_SCISSORED) == 0u) {
        sc = MTL::ScissorRect{0u, 0u, fb_w, fb_h};
    } else {
        int64_t x0 = clr->scissor[0];
        int64_t y0 = clr->scissor[1];
        int64_t x1 = x0 + static_cast<int64_t>(clr->scissor[2]);
        int64_t y1 = y0 + static_cast<int64_t>(clr->scissor[3]);
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > static_cast<int64_t>(fb_w)) x1 = static_cast<int64_t>(fb_w);
        if (y1 > static_cast<int64_t>(fb_h)) y1 = static_cast<int64_t>(fb_h);
        if (x1 <= x0 || y1 <= y0) return true;
        int64_t my = y0;
        if ((clr->flags & MGL_CLEAR_FLAG_SCISSOR_FROM_TOP) != 0u) {
            my = static_cast<int64_t>(fb_h) - y1;
            if (my < 0) my = 0;
        }
        sc = MTL::ScissorRect{
            static_cast<NS::UInteger>(x0),
            static_cast<NS::UInteger>(my),
            static_cast<NS::UInteger>(x1 - x0),
            static_cast<NS::UInteger>(y1 - y0)
        };
    }

    MTL::RenderPipelineState* pso = engGetInlineClearPSO(r->device, key);
    MTL::DepthStencilState* dss = engGetClearDSS(
        r->device, want_d, want_s,
        want_s ? static_cast<uint8_t>(clr->stencil_write_mask & 0xFFu) : 0u);
    if (!pso || !dss) {
        if (engPassDiagTakeSlot()) {
            std::fprintf(stderr, "[MGL_PASS_DIAG] engClearInlineInPass: pso=%p dss=%p\n",
                         static_cast<void*>(pso), static_cast<void*>(dss));
        }
        return false;
    }

    auto* enc = static_cast<MTL::RenderCommandEncoder*>(mtl_render_encoder);
    MGLEncoderShadow cshadow{};
    mglEncoderShadowReset(&cshadow, enc);
    mglEncoderShadowSetPSO(&cshadow, pso);
    enc->setDepthStencilState(dss);
    if (want_s) {
        enc->setStencilReferenceValue(static_cast<uint32_t>(clr->stencil & 0xFF));
    }
    enc->setCullMode(MTL::CullModeNone);
    enc->setTriangleFillMode(MTL::TriangleFillModeFill);
    enc->setDepthClipMode(MTL::DepthClipModeClip);
    enc->setDepthBias(0.0f, 0.0f, 0.0f);
    enc->setViewport(MTL::Viewport{
        0.0, 0.0, static_cast<double>(fb_w), static_cast<double>(fb_h), 0.0, 1.0});
    enc->setScissorRect(sc);
    const float clear_z = static_cast<float>(clr->depth);
    enc->setVertexBytes(&clear_z, sizeof(clear_z), 0u);
    if (key.has_color_write) {
        alignas(16) uint8_t cbytes[16];
        const uint8_t fmt_kind = engPixelFormatColorKind(key.color_fmts[0]);
        if (fmt_kind == 1u) {
            int32_t iv[4];
            if (clr->color_value_kind[color_att0] == 1u) {
                std::memcpy(iv, clr->icolor[color_att0], sizeof(iv));
            } else if (clr->color_value_kind[color_att0] == 2u) {
                for (int k = 0; k < 4; ++k) iv[k] = static_cast<int32_t>(clr->ucolor[color_att0][k]);
            } else {
                for (int k = 0; k < 4; ++k) iv[k] = static_cast<int32_t>(clr->color[color_att0][k]);
            }
            std::memcpy(cbytes, iv, sizeof(cbytes));
        } else if (fmt_kind == 2u) {
            uint32_t uv[4];
            if (clr->color_value_kind[color_att0] == 2u) {
                std::memcpy(uv, clr->ucolor[color_att0], sizeof(uv));
            } else if (clr->color_value_kind[color_att0] == 1u) {
                for (int k = 0; k < 4; ++k) uv[k] = static_cast<uint32_t>(clr->icolor[color_att0][k]);
            } else {
                for (int k = 0; k < 4; ++k) uv[k] = static_cast<uint32_t>(clr->color[color_att0][k]);
            }
            std::memcpy(cbytes, uv, sizeof(cbytes));
        } else {
            std::memcpy(cbytes, clr->color[color_att0], sizeof(cbytes));
        }
        enc->setFragmentBytes(cbytes, sizeof(cbytes), 0u);
    }
    mglEncoderShadowDrawPrimitives(&cshadow, MTL::PrimitiveTypeTriangle,
                                   0u, 3u, 1u, 0u);
    return true;
}

void engClearRectCB(void* user,
                   void* mtl_cb,
                   const MGLBlockFramebuffer* fb,
                   const MGLPayloadClear* clr) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!r || !r->device || !r->runtime || !cb || !fb || !clr) return;
    EngineAutoreleaseScope arp;
    MGLResourceTable* res_tbl = mglRuntimeResources(r->runtime);
    if (!res_tbl) return;

    MTL::Texture* def_c = nullptr;
    MTL::Texture* def_d = nullptr;
    MTL::Texture* def_s = nullptr;
    if (fb->is_default_fbo) {
        const bool omit_def_d = (fb->is_default_fbo & 2u) != 0u;
        const bool omit_def_s = (fb->is_default_fbo & 4u) != 0u;
        const bool need_def_d = !omit_def_d;
        const bool need_def_s = !omit_def_s;
        engDefaultFBState().snapshot(def_c, def_d, def_s);
        const bool miss_def_d = need_def_d && (!def_d ||
                                               def_d->width() != def_c->width() ||
                                               def_d->height() != def_c->height());
        const bool miss_def_s = need_def_s && (!def_s ||
                                               def_s->width() != def_c->width() ||
                                               def_s->height() != def_c->height());
        if (def_c && (miss_def_d || miss_def_s)) {
            engDefaultFBState().ensureDepthStencil(
                r->device,
                static_cast<uint32_t>(def_c->width()),
                static_cast<uint32_t>(def_c->height()),
                need_def_d,
                need_def_s);
            if (def_c) def_c->release();
            if (def_d) def_d->release();
            if (def_s) def_s->release();
            def_c = def_d = def_s = nullptr;
            engDefaultFBState().snapshot(def_c, def_d, def_s);
        }
    }

    auto computeScissor = [&](uint32_t tw, uint32_t th, MTL::ScissorRect& out_sc) -> bool {
        if (tw == 0u || th == 0u) return false;
        if ((clr->flags & MGL_CLEAR_FLAG_SCISSORED) == 0u) {
            out_sc = MTL::ScissorRect{0u, 0u, tw, th};
            return true;
        }
        int64_t x0 = clr->scissor[0];
        int64_t y0 = clr->scissor[1];
        int64_t x1 = x0 + static_cast<int64_t>(clr->scissor[2]);
        int64_t y1 = y0 + static_cast<int64_t>(clr->scissor[3]);
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > static_cast<int64_t>(tw)) x1 = static_cast<int64_t>(tw);
        if (y1 > static_cast<int64_t>(th)) y1 = static_cast<int64_t>(th);
        if (x1 <= x0 || y1 <= y0) return false;
        int64_t my = y0;
        if ((clr->flags & MGL_CLEAR_FLAG_SCISSOR_FROM_TOP) != 0u) {
            my = static_cast<int64_t>(th) - y1;
            if (my < 0) my = 0;
        }
        out_sc = MTL::ScissorRect{
            static_cast<NS::UInteger>(x0),
            static_cast<NS::UInteger>(my),
            static_cast<NS::UInteger>(x1 - x0),
            static_cast<NS::UInteger>(y1 - y0)
        };
        return true;
    };

    /* Fast path: when clearing a single color attachment plus depth and/or
     * stencil with matching dimensions, sample count, and slice count, merge
     * color + depth/stencil into ONE RenderCommandEncoder instead of two. */
    const bool want_c_bit = (clr->clear_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) != 0u;
    const bool want_d = (clr->clear_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) != 0u;
    const bool want_s = (clr->clear_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) != 0u &&
                        (clr->stencil_write_mask & 0xFFu) != 0u;
    bool color_done = false;
    bool ds_done = false;

    if (want_c_bit && (want_d || want_s)) {
        const uint32_t max_c = fb->is_default_fbo ? 1u : MGL_ABI_MAX_COLOR_ATTACHMENTS;
        uint32_t active_c_count = 0u;
        uint32_t single_ci = 0u;
        for (uint32_t ci = 0u; ci < max_c; ++ci) {
            if ((clr->color_buf_mask & (1u << ci)) == 0u) continue;
            if ((clr->color_write_mask[ci] & 0xFu) == 0u) continue;
            if (!fb->is_default_fbo &&
                ((fb->color_attachment_mask & (1u << ci)) == 0u ||
                 fb->color[ci].texture_id == MGL_RESOURCE_ID_INVALID)) {
                continue;
            }
            single_ci = ci;
            ++active_c_count;
        }
        if (active_c_count == 1u) {
            MTL::Texture* ctex = nullptr;
            uint32_t c_level = 0u, c_layer = 0u;
            bool c_layered = false;
            if (fb->is_default_fbo) {
                ctex = def_c;
                if (fb->color[0].texture_id != MGL_RESOURCE_ID_INVALID) {
                    void* obj = mglResourceTableGetObject(res_tbl, fb->color[0].texture_id);
                    if (obj) ctex = static_cast<MTL::Texture*>(obj);
                }
            } else {
                void* obj = mglResourceTableGetObject(res_tbl, fb->color[single_ci].texture_id);
                if (obj) {
                    ctex = static_cast<MTL::Texture*>(obj);
                    c_level = fb->color[single_ci].level;
                    c_layer = fb->color[single_ci].layer;
                    c_layered = fb->color[single_ci].layered != 0u;
                }
            }
            MTL::Texture* dtex = nullptr;
            MTL::Texture* stex = nullptr;
            uint32_t d_level = 0u, d_layer = 0u, s_level = 0u, s_layer = 0u;
            bool d_layered = false, s_layered = false;
            if (fb->is_default_fbo) {
                const bool omit_def_d = (fb->is_default_fbo & 2u) != 0u;
                const bool omit_def_s = (fb->is_default_fbo & 4u) != 0u;
                if (want_d && !omit_def_d) dtex = def_d;
                if (want_s && !omit_def_s) stex = def_s;
            } else {
                if (want_d && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
                    if (void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id)) {
                        dtex = static_cast<MTL::Texture*>(obj);
                        d_level = fb->depth.level;
                        d_layer = fb->depth.layer;
                        d_layered = fb->depth.layered != 0u;
                    }
                }
                if (want_s && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
                    if (void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id)) {
                        stex = static_cast<MTL::Texture*>(obj);
                        s_level = fb->stencil.level;
                        s_layer = fb->stencil.layer;
                        s_layered = fb->stencil.layered != 0u;
                    }
                }
            }
            MTL::Texture* ref_ds = dtex ? dtex : stex;
            if (ctex && ref_ds) {
                const bool force_linear = !fb->is_default_fbo
                    ? ((fb->color[single_ci].pad[1] & (1u << 1)) != 0u)
                    : ((fb->color[0].pad[1] & (1u << 1)) != 0u);
                MTL::Texture* cview = engRetainedColorAttachmentView(ctex, force_linear);
                if (cview) {
                    const uint32_t ref_level = dtex ? d_level : s_level;
                    const uint32_t ref_layer = dtex ? d_layer : s_layer;
                    const bool ref_layered = dtex ? d_layered : s_layered;
                    const uint32_t c_tw = static_cast<uint32_t>(cview->width() >> c_level)
                                              ? static_cast<uint32_t>(cview->width() >> c_level) : 1u;
                    const uint32_t c_th = static_cast<uint32_t>(cview->height() >> c_level)
                                              ? static_cast<uint32_t>(cview->height() >> c_level) : 1u;
                    const uint32_t ds_tw = static_cast<uint32_t>(ref_ds->width() >> ref_level)
                                               ? static_cast<uint32_t>(ref_ds->width() >> ref_level) : 1u;
                    const uint32_t ds_th = static_cast<uint32_t>(ref_ds->height() >> ref_level)
                                               ? static_cast<uint32_t>(ref_ds->height() >> ref_level) : 1u;
                    uint32_t c_sstart = 0u, c_scount = 1u;
                    uint32_t ds_sstart = 0u, ds_scount = 1u;
                    const uint32_t sample_cnt = (*fb).samples;
                    engClearSliceRange(cview, c_level, c_layer, c_layered, sample_cnt, c_sstart, c_scount);
                    engClearSliceRange(ref_ds, ref_level, ref_layer, ref_layered, sample_cnt, ds_sstart, ds_scount);
                    if (c_tw == ds_tw && c_th == ds_th &&
                        cview->sampleCount() == ref_ds->sampleCount() &&
                        c_scount == ds_scount) {
                        MTL::ScissorRect sc{};
                        if (!computeScissor(c_tw, c_th, sc)) {
                            color_done = true;
                            ds_done = true;
                        } else {
                            const uint8_t wmask = clr->color_write_mask[single_ci] & 0xFu;
                            const MTL::PixelFormat dfmt = dtex ? dtex->pixelFormat() : MTL::PixelFormatInvalid;
                            const MTL::PixelFormat sfmt = stex ? stex->pixelFormat() : MTL::PixelFormatInvalid;
                            MTL::RenderPipelineState* pso = engGetClearPSO(
                                r->device, cview->pixelFormat(), dfmt, sfmt,
                                static_cast<uint32_t>(cview->sampleCount()), wmask);
                            MTL::DepthStencilState* dss = engGetClearDSS(
                                r->device, dtex != nullptr, stex != nullptr,
                                static_cast<uint8_t>(clr->stencil_write_mask & 0xFFu));
                            if (pso && dss) {
                                alignas(16) uint8_t cbytes[16];
                                const uint8_t fmt_kind = engPixelFormatColorKind(cview->pixelFormat());
                                if (fmt_kind == 1u) {
                                    int32_t iv[4];
                                    if (clr->color_value_kind[single_ci] == 1u) {
                                        std::memcpy(iv, clr->icolor[single_ci], sizeof(iv));
                                    } else if (clr->color_value_kind[single_ci] == 2u) {
                                        for (int k = 0; k < 4; ++k) iv[k] = static_cast<int32_t>(clr->ucolor[single_ci][k]);
                                    } else {
                                        for (int k = 0; k < 4; ++k) iv[k] = static_cast<int32_t>(clr->color[single_ci][k]);
                                    }
                                    std::memcpy(cbytes, iv, sizeof(cbytes));
                                } else if (fmt_kind == 2u) {
                                    uint32_t uv[4];
                                    if (clr->color_value_kind[single_ci] == 2u) {
                                        std::memcpy(uv, clr->ucolor[single_ci], sizeof(uv));
                                    } else if (clr->color_value_kind[single_ci] == 1u) {
                                        for (int k = 0; k < 4; ++k) uv[k] = static_cast<uint32_t>(clr->icolor[single_ci][k]);
                                    } else {
                                        for (int k = 0; k < 4; ++k) uv[k] = static_cast<uint32_t>(clr->color[single_ci][k]);
                                    }
                                    std::memcpy(cbytes, uv, sizeof(cbytes));
                                } else {
                                    std::memcpy(cbytes, clr->color[single_ci], sizeof(cbytes));
                                }
                                const float clear_z = dtex ? static_cast<float>(clr->depth) : 0.0f;
                                for (uint32_t s = 0u; s < c_scount; ++s) {
                                    MTL::RenderPassDescriptor* rp =
                                        MTL::RenderPassDescriptor::alloc()->init();
                                    if (!rp) break;
                                    auto* ca = rp->colorAttachments()->object(0);
                                    engSetAttachmentTexture(ca, cview, c_level, c_sstart + s);
                                    ca->setLoadAction(MTL::LoadActionLoad);
                                    ca->setStoreAction(MTL::StoreActionStore);
                                    if (dtex) {
                                        auto* da = rp->depthAttachment();
                                        engSetAttachmentTexture(da, dtex, d_level,
                                                               d_layered ? (ds_sstart + s) : (d_layer + s));
                                        da->setLoadAction(MTL::LoadActionLoad);
                                        da->setStoreAction(MTL::StoreActionStore);
                                    }
                                    if (stex) {
                                        auto* sa = rp->stencilAttachment();
                                        engSetAttachmentTexture(sa, stex, s_level,
                                                               s_layered ? (ds_sstart + s) : (s_layer + s));
                                        sa->setLoadAction(MTL::LoadActionLoad);
                                        sa->setStoreAction(MTL::StoreActionStore);
                                    }
                                    MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
                                    rp->release();
                                    if (!enc) continue;
                                    MGLEncoderShadow cshadow{};
                                    mglEncoderShadowReset(&cshadow, enc);
                                    mglEncoderShadowSetPSO(&cshadow, pso);
                                    enc->setDepthStencilState(dss);
                                    if (stex) {
                                        enc->setStencilReferenceValue(
                                            static_cast<uint32_t>(clr->stencil) & 0xFFu);
                                    }
                                    enc->setViewport(MTL::Viewport{
                                        0.0, 0.0, static_cast<double>(c_tw), static_cast<double>(c_th), 0.0, 1.0});
                                    enc->setScissorRect(sc);
                                    enc->setVertexBytes(&clear_z, sizeof(clear_z), 0u);
                                    enc->setFragmentBytes(cbytes, sizeof(cbytes), 0u);
                                    mglEncoderShadowDrawPrimitives(&cshadow, MTL::PrimitiveTypeTriangle,
                                                                   0u, 3u, 1u, 0u);
                                    enc->endEncoding();
                                }
                                color_done = true;
                                ds_done = true;
                            }
                        }
                    }
                    cview->release();
                }
            }
        }
    }

    /* 1. Color attachments */
    if (!color_done && want_c_bit) {
        const uint32_t max_c = fb->is_default_fbo ? 1u : MGL_ABI_MAX_COLOR_ATTACHMENTS;
        for (uint32_t ci = 0u; ci < max_c; ++ci) {
            if ((clr->color_buf_mask & (1u << ci)) == 0u) continue;
            const uint8_t wmask = clr->color_write_mask[ci] & 0xFu;
            if (wmask == 0u) continue;
            MTL::Texture* ctex = nullptr;
            uint32_t level = 0u;
            uint32_t layer = 0u;
            bool layered = false;
            if (fb->is_default_fbo) {
                ctex = def_c;
                if (fb->color[0].texture_id != MGL_RESOURCE_ID_INVALID) {
                    void* obj = mglResourceTableGetObject(res_tbl, fb->color[0].texture_id);
                    if (obj) ctex = static_cast<MTL::Texture*>(obj);
                }
            } else {
                if ((fb->color_attachment_mask & (1u << ci)) == 0u ||
                    fb->color[ci].texture_id == MGL_RESOURCE_ID_INVALID) {
                    continue;
                }
                void* obj = mglResourceTableGetObject(res_tbl, fb->color[ci].texture_id);
                if (!obj) continue;
                ctex = static_cast<MTL::Texture*>(obj);
                level = fb->color[ci].level;
                layer = fb->color[ci].layer;
                layered = fb->color[ci].layered != 0u;
            }
            if (!ctex) continue;
            const bool force_linear = !fb->is_default_fbo
                ? ((fb->color[ci].pad[1] & (1u << 1)) != 0u)
                : ((fb->color[0].pad[1] & (1u << 1)) != 0u);
            MTL::Texture* cview = engRetainedColorAttachmentView(ctex, force_linear);
            if (!cview) continue;
            const uint32_t tw = static_cast<uint32_t>(cview->width() >> level)
                                    ? static_cast<uint32_t>(cview->width() >> level)
                                    : 1u;
            const uint32_t th = static_cast<uint32_t>(cview->height() >> level)
                                    ? static_cast<uint32_t>(cview->height() >> level)
                                    : 1u;
            MTL::ScissorRect sc{};
            if (!computeScissor(tw, th, sc)) { cview->release(); continue; }

            MTL::RenderPipelineState* pso = engGetClearPSO(
                r->device, cview->pixelFormat(),
                MTL::PixelFormatInvalid, MTL::PixelFormatInvalid,
                static_cast<uint32_t>(cview->sampleCount()), wmask);
            if (!pso) { cview->release(); continue; }

            alignas(16) uint8_t cbytes[16];
            const uint8_t fmt_kind = engPixelFormatColorKind(cview->pixelFormat());
            if (fmt_kind == 1u) {
                int32_t iv[4];
                if (clr->color_value_kind[ci] == 1u) {
                    std::memcpy(iv, clr->icolor[ci], sizeof(iv));
                } else if (clr->color_value_kind[ci] == 2u) {
                    for (int k = 0; k < 4; ++k) iv[k] = static_cast<int32_t>(clr->ucolor[ci][k]);
                } else {
                    for (int k = 0; k < 4; ++k) iv[k] = static_cast<int32_t>(clr->color[ci][k]);
                }
                std::memcpy(cbytes, iv, sizeof(cbytes));
            } else if (fmt_kind == 2u) {
                uint32_t uv[4];
                if (clr->color_value_kind[ci] == 2u) {
                    std::memcpy(uv, clr->ucolor[ci], sizeof(uv));
                } else if (clr->color_value_kind[ci] == 1u) {
                    for (int k = 0; k < 4; ++k) uv[k] = static_cast<uint32_t>(clr->icolor[ci][k]);
                } else {
                    for (int k = 0; k < 4; ++k) uv[k] = static_cast<uint32_t>(clr->color[ci][k]);
                }
                std::memcpy(cbytes, uv, sizeof(cbytes));
            } else {
                std::memcpy(cbytes, clr->color[ci], sizeof(cbytes));
            }

            uint32_t slice_start = 0u, slice_count = 1u;
            const uint32_t sample_cnt = (*fb).samples;
            engClearSliceRange(cview, level, layer, layered, sample_cnt,
                              slice_start, slice_count);
            const float clear_z = 0.0f;
            for (uint32_t s = 0u; s < slice_count; ++s) {
                MTL::RenderPassDescriptor* rp =
                    MTL::RenderPassDescriptor::alloc()->init();
                if (!rp) break;
                auto* ca = rp->colorAttachments()->object(0);
                engSetAttachmentTexture(ca, cview, level, slice_start + s);
                ca->setLoadAction(MTL::LoadActionLoad);
                ca->setStoreAction(MTL::StoreActionStore);
                MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
                rp->release();
                if (!enc) continue;
                MGLEncoderShadow cshadow{};
                mglEncoderShadowReset(&cshadow, enc);
                mglEncoderShadowSetPSO(&cshadow, pso);
                enc->setViewport(MTL::Viewport{
                    0.0, 0.0, static_cast<double>(tw), static_cast<double>(th), 0.0, 1.0});
                enc->setScissorRect(sc);
                enc->setVertexBytes(&clear_z, sizeof(clear_z), 0u);
                enc->setFragmentBytes(cbytes, sizeof(cbytes), 0u);
                mglEncoderShadowDrawPrimitives(&cshadow, MTL::PrimitiveTypeTriangle,
                                               0u, 3u, 1u, 0u);
                enc->endEncoding();
            }
            cview->release();
        }
    }

    /* 2. Depth and/or Stencil attachments */
    if (!ds_done && (want_d || want_s)) {
        MTL::Texture* dtex = nullptr;
        MTL::Texture* stex = nullptr;
        uint32_t d_level = 0u, d_layer = 0u;
        uint32_t s_level = 0u, s_layer = 0u;
        bool d_layered = false, s_layered = false;

        if (fb->is_default_fbo) {
            const bool omit_def_d = (fb->is_default_fbo & 2u) != 0u;
            const bool omit_def_s = (fb->is_default_fbo & 4u) != 0u;
            if (want_d && !omit_def_d) dtex = def_d;
            if (want_s && !omit_def_s) stex = def_s;
        } else {
            if (want_d && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
                void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id);
                if (obj) {
                    dtex = static_cast<MTL::Texture*>(obj);
                    d_level = fb->depth.level;
                    d_layer = fb->depth.layer;
                    d_layered = fb->depth.layered != 0u;
                }
            }
            if (want_s && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
                void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id);
                if (obj) {
                    stex = static_cast<MTL::Texture*>(obj);
                    s_level = fb->stencil.level;
                    s_layer = fb->stencil.layer;
                    s_layered = fb->stencil.layered != 0u;
                }
            }
        }

        MTL::Texture* ref_tex = dtex ? dtex : stex;
        if (ref_tex) {
            const uint32_t ref_level = dtex ? d_level : s_level;
            const uint32_t ref_layer = dtex ? d_layer : s_layer;
            const bool ref_layered = dtex ? d_layered : s_layered;
            const uint32_t tw = static_cast<uint32_t>(ref_tex->width() >> ref_level)
                                    ? static_cast<uint32_t>(ref_tex->width() >> ref_level)
                                    : 1u;
            const uint32_t th = static_cast<uint32_t>(ref_tex->height() >> ref_level)
                                    ? static_cast<uint32_t>(ref_tex->height() >> ref_level)
                                    : 1u;
            MTL::ScissorRect sc{};
            if (computeScissor(tw, th, sc)) {
                const MTL::PixelFormat dfmt = dtex ? dtex->pixelFormat() : MTL::PixelFormatInvalid;
                const MTL::PixelFormat sfmt = stex ? stex->pixelFormat() : MTL::PixelFormatInvalid;
                MTL::RenderPipelineState* pso = engGetClearPSO(
                    r->device, MTL::PixelFormatInvalid, dfmt, sfmt,
                    static_cast<uint32_t>(ref_tex->sampleCount()), 0u);
                MTL::DepthStencilState* dss = engGetClearDSS(
                    r->device, dtex != nullptr, stex != nullptr,
                    static_cast<uint8_t>(clr->stencil_write_mask & 0xFFu));
                if (pso && dss) {
                    uint32_t slice_start = 0u, slice_count = 1u;
                    const uint32_t sample_cnt = (*fb).samples;
                    engClearSliceRange(ref_tex, ref_level, ref_layer, ref_layered, sample_cnt,
                                      slice_start, slice_count);
                    const float clear_z = static_cast<float>(clr->depth);
                    for (uint32_t s = 0u; s < slice_count; ++s) {
                        MTL::RenderPassDescriptor* rp =
                            MTL::RenderPassDescriptor::alloc()->init();
                        if (!rp) break;
                        if (dtex) {
                            auto* da = rp->depthAttachment();
                            engSetAttachmentTexture(da, dtex, d_level,
                                                   d_layered ? (slice_start + s) : (d_layer + s));
                            da->setLoadAction(MTL::LoadActionLoad);
                            da->setStoreAction(MTL::StoreActionStore);
                        }
                        if (stex) {
                            auto* sa = rp->stencilAttachment();
                            engSetAttachmentTexture(sa, stex, s_level,
                                                   s_layered ? (slice_start + s) : (s_layer + s));
                            sa->setLoadAction(MTL::LoadActionLoad);
                            sa->setStoreAction(MTL::StoreActionStore);
                        }
                        MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
                        rp->release();
                        if (!enc) continue;
                        MGLEncoderShadow cshadow{};
                        mglEncoderShadowReset(&cshadow, enc);
                        mglEncoderShadowSetPSO(&cshadow, pso);
                        enc->setDepthStencilState(dss);
                        if (stex) {
                            enc->setStencilReferenceValue(
                                static_cast<uint32_t>(clr->stencil) & 0xFFu);
                        }
                        enc->setViewport(MTL::Viewport{
                            0.0, 0.0, static_cast<double>(tw), static_cast<double>(th), 0.0, 1.0});
                        enc->setScissorRect(sc);
                        enc->setVertexBytes(&clear_z, sizeof(clear_z), 0u);
                        mglEncoderShadowDrawPrimitives(&cshadow, MTL::PrimitiveTypeTriangle,
                                                       0u, 3u, 1u, 0u);
                        enc->endEncoding();
                    }
                }
            }
        }
    }

    if (def_c) def_c->release();
    if (def_d) def_d->release();
    if (def_s) def_s->release();
}

void* engBeginComputePass(void* /*user*/, void* mtl_cb) {
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!cb) return nullptr;
    EngineAutoreleaseScope arp;
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    if (enc) {
        enc->retain();
        if (engEncoderLabelsEnabled()) {
            enc->setLabel(NS::String::string("MGL Compute", NS::UTF8StringEncoding));
        }
    }
    return enc;
}

void* engBeginBlitPass(void* /*user*/, void* mtl_cb) {
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!cb) return nullptr;
    EngineAutoreleaseScope arp;
    MTL::BlitCommandEncoder* enc = cb->blitCommandEncoder();
    if (enc) {
        enc->retain();
        if (engEncoderLabelsEnabled()) {
            enc->setLabel(NS::String::string("MGL Blit", NS::UTF8StringEncoding));
        }
    }
    return enc;
}

/* Emulated multisample storage is a texture2d_array: slice = sample.
 * A render pass attaches only the base slice, so the other samples stay
 * empty unless we either run a per-sample loop or broadcast slice 0. */
static bool engIsEmulatedMSTexture(MTL::Texture* tex,
                                  uint32_t samples,
                                  uint32_t base_slice) {
    return tex && samples > 1u &&
           tex->textureType() == MTL::TextureType2DArray &&
           tex->sampleCount() == 1u &&
           base_slice + samples <= static_cast<uint32_t>(tex->arrayLength());
}

static uint32_t engClampSupportedSampleCount(MTL::Device* device, uint32_t samples) {
    if (samples <= 1u) return 1u;
    if (!device) return samples;
    uint32_t s = samples;
    while (s > 1u && !device->supportsTextureSampleCount(s)) s >>= 1u;
    return s > 0u ? s : 1u;
}

struct EnginePendingMSEntry {
    MTL::Texture* tex = nullptr;
    uint32_t base_slice = 0u;
    uint32_t level = 0u;
    uint32_t samples = 1u;
};

struct EnginePendingMSPlanes {
    MTL::CommandBuffer* cb = nullptr;
    EnginePendingMSEntry entries[MGL_ABI_MAX_COLOR_ATTACHMENTS + 2u];
    uint32_t count = 0u;
};
static EnginePendingMSPlanes g_pending_ms;

static void engClearPendingMSPlanes() {
    for (uint32_t i = 0u; i < g_pending_ms.count; ++i) {
        if (g_pending_ms.entries[i].tex) {
            g_pending_ms.entries[i].tex->release();
            g_pending_ms.entries[i].tex = nullptr;
        }
    }
    g_pending_ms.cb = nullptr;
    g_pending_ms.count = 0u;
}

static void engAddPendingMSEntry(MTL::CommandBuffer* cb,
                                MTL::Texture* tex,
                                uint32_t base_slice,
                                uint32_t level,
                                uint32_t samples) {
    if (!cb || !engIsEmulatedMSTexture(tex, samples, base_slice)) return;
    if (g_pending_ms.cb != cb) {
        engClearPendingMSPlanes();
        g_pending_ms.cb = cb;
    }
    for (uint32_t i = 0u; i < g_pending_ms.count; ++i) {
        const auto& e = g_pending_ms.entries[i];
        if (e.tex == tex && e.base_slice == base_slice && e.level == level) {
            if (samples > g_pending_ms.entries[i].samples)
                g_pending_ms.entries[i].samples = samples;
            return;
        }
    }
    if (g_pending_ms.count >= MGL_ABI_MAX_COLOR_ATTACHMENTS + 2u) return;
    tex->retain();
    g_pending_ms.entries[g_pending_ms.count++] =
        EnginePendingMSEntry{tex, base_slice, level, samples};
}

void engNoteEmulatedMSColor(void* command_buffer,
                         const void* texture,
                         uint32_t base_slice,
                         uint32_t samples) {
    engClearPendingMSPlanes();
    auto* tex = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(texture));
    engAddPendingMSEntry(static_cast<MTL::CommandBuffer*>(command_buffer),
                        tex, base_slice, 0u, samples);
}

void engNoteEmulatedMSFramebuffer(void* command_buffer,
                                 void* resources_tbl,
                                 const void* fb_block,
                                 uint32_t color_mask,
                                 int note_depth,
                                 int note_stencil) {
    if (!command_buffer || !resources_tbl || !fb_block) return;
    auto* cb = static_cast<MTL::CommandBuffer*>(command_buffer);
    auto* res_tbl = static_cast<MGLResourceTable*>(resources_tbl);
    const auto* fb = static_cast<const MGLBlockFramebuffer*>(fb_block);
    const uint32_t samples = (*fb).samples;
    if (fb->is_default_fbo || samples <= 1u) return;
    const uint32_t eff_cmask = fb->color_attachment_mask & color_mask;
    for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
        if ((eff_cmask & (1u << i)) == 0u) continue;
        if (fb->color[i].layered || fb->color[i].texture_id == MGL_RESOURCE_ID_INVALID) continue;
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->color[i].texture_id)) {
            engAddPendingMSEntry(cb, static_cast<MTL::Texture*>(obj),
                                fb->color[i].layer, fb->color[i].level, samples);
        }
    }
    if (note_depth && !fb->depth.layered && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id)) {
            engAddPendingMSEntry(cb, static_cast<MTL::Texture*>(obj),
                                fb->depth.layer, fb->depth.level, samples);
        }
    }
    if (note_stencil && !fb->stencil.layered && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id)) {
            engAddPendingMSEntry(cb, static_cast<MTL::Texture*>(obj),
                                fb->stencil.layer, fb->stencil.level, samples);
        }
    }
}

void engFlushEmulatedMSColor(void* command_buffer) {
    EnginePendingMSPlanes pending = g_pending_ms;
    g_pending_ms.cb = nullptr;
    g_pending_ms.count = 0u;
    auto release_all = [&]() {
        for (uint32_t i = 0u; i < pending.count; ++i) {
            if (pending.entries[i].tex) pending.entries[i].tex->release();
        }
    };
    if (pending.count == 0u || !pending.cb || pending.cb != command_buffer) {
        release_all();
        return;
    }
    EngineAutoreleaseScope arp;
    MTL::BlitCommandEncoder* enc = pending.cb->blitCommandEncoder();
    if (!enc) {
        release_all();
        return;
    }
    for (uint32_t i = 0u; i < pending.count; ++i) {
        const auto& e = pending.entries[i];
        if (!e.tex || e.base_slice >= e.tex->arrayLength()) continue;
        uint32_t count = e.samples;
        if (e.base_slice + count > e.tex->arrayLength())
            count = static_cast<uint32_t>(e.tex->arrayLength()) - e.base_slice;
        if (count <= 1u) continue;
        NS::UInteger w = e.tex->width() >> e.level;
        NS::UInteger h = e.tex->height() >> e.level;
        if (w == 0u) w = 1u;
        if (h == 0u) h = 1u;
        for (uint32_t s = 1u; s < count; ++s) {
            enc->copyFromTexture(e.tex, e.base_slice, e.level,
                                 MTL::Origin::Make(0, 0, 0),
                                 MTL::Size::Make(w, h, 1),
                                 e.tex, e.base_slice + s, e.level,
                                 MTL::Origin::Make(0, 0, 0));
        }
    }
    enc->endEncoding();
    release_all();
}

int engFramebufferIsEmulatedMS(void* resources_tbl, const void* fb_block) {
    if (!resources_tbl || !fb_block) return 0;
    auto* res_tbl = static_cast<MGLResourceTable*>(resources_tbl);
    const auto* fb = static_cast<const MGLBlockFramebuffer*>(fb_block);
    const uint32_t samples = (*fb).samples;
    if (fb->is_default_fbo || samples <= 1u) return 0;
    for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
        if ((fb->color_attachment_mask & (1u << i)) == 0u) continue;
        if (fb->color[i].texture_id == MGL_RESOURCE_ID_INVALID) continue;
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->color[i].texture_id)) {
            if (engIsEmulatedMSTexture(static_cast<MTL::Texture*>(obj), samples, fb->color[i].layer))
                return 1;
        }
    }
    if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id)) {
            if (engIsEmulatedMSTexture(static_cast<MTL::Texture*>(obj), samples, fb->depth.layer))
                return 1;
        }
    }
    if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id)) {
            if (engIsEmulatedMSTexture(static_cast<MTL::Texture*>(obj), samples, fb->stencil.layer))
                return 1;
        }
    }
    return 0;
}

void engFramebufferShiftSampleSlice(void* resources_tbl,
                                   void* fb_block_inout,
                                   uint32_t sample_slice) {
    if (!resources_tbl || !fb_block_inout || sample_slice == 0u) return;
    auto* res_tbl = static_cast<MGLResourceTable*>(resources_tbl);
    auto* fb = static_cast<MGLBlockFramebuffer*>(fb_block_inout);
    const uint32_t samples = (*fb).samples;
    if (fb->is_default_fbo || samples <= 1u) return;
    for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
        if ((fb->color_attachment_mask & (1u << i)) == 0u) continue;
        if (fb->color[i].layered || fb->color[i].texture_id == MGL_RESOURCE_ID_INVALID) continue;
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->color[i].texture_id)) {
            if (engIsEmulatedMSTexture(static_cast<MTL::Texture*>(obj), samples, fb->color[i].layer))
                fb->color[i].layer += sample_slice;
        }
    }
    if (!fb->depth.layered && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id)) {
            if (engIsEmulatedMSTexture(static_cast<MTL::Texture*>(obj), samples, fb->depth.layer))
                fb->depth.layer += sample_slice;
        }
    }
    if (!fb->stencil.layered && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id)) {
            if (engIsEmulatedMSTexture(static_cast<MTL::Texture*>(obj), samples, fb->stencil.layer))
                fb->stencil.layer += sample_slice;
        }
    }
}

static MTL::Texture* engCopyMSPlanesForPostDepth(MTL::BlitCommandEncoder* blit,
                                                MTL::Texture* src,
                                                uint32_t base_slice,
                                                uint32_t level,
                                                uint32_t samples,
                                                bool stencil_view) {
    if (!blit || !engIsEmulatedMSTexture(src, samples, base_slice)) return nullptr;
    NS::UInteger w = src->width() >> level;
    NS::UInteger h = src->height() >> level;
    if (w == 0u) w = 1u;
    if (h == 0u) h = 1u;
    MTL::Texture* copy = engScratchTexturePool().acquire(
        src->device(),
        MTL::TextureType2DArray,
        src->pixelFormat(),
        static_cast<uint32_t>(w),
        static_cast<uint32_t>(h),
        samples,
        1u,
        MTL::TextureUsageShaderRead | MTL::TextureUsagePixelFormatView);
    if (!copy) return nullptr;
    for (uint32_t s = 0u; s < samples; ++s) {
        blit->copyFromTexture(src, base_slice + s, level,
                              MTL::Origin::Make(0, 0, 0),
                              MTL::Size::Make(w, h, 1),
                              copy, s, 0u,
                              MTL::Origin::Make(0, 0, 0));
    }
    if (stencil_view) {
        const uint32_t view_pf = mglRenderSampledViewPixelFormat(
            0x1901u /* GL_STENCIL_INDEX */,
            static_cast<uint32_t>(src->pixelFormat()));
        if (view_pf != 0u) {
            MTL::Texture* view = copy->newTextureView(static_cast<MTL::PixelFormat>(view_pf));
            copy->release();
            return view;
        }
    }
    return copy;
}

void engPostDepthSnapshotBegin(void* command_buffer,
                              void* resources_tbl,
                              const void* fb_block,
                              void** out_depth_snap,
                              void** out_stencil_snap) {
    if (out_depth_snap) *out_depth_snap = nullptr;
    if (out_stencil_snap) *out_stencil_snap = nullptr;
    if (!command_buffer || !resources_tbl || !fb_block) return;
    auto* cb = static_cast<MTL::CommandBuffer*>(command_buffer);
    auto* res_tbl = static_cast<MGLResourceTable*>(resources_tbl);
    const auto* fb = static_cast<const MGLBlockFramebuffer*>(fb_block);
    const uint32_t samples = (*fb).samples;
    if (fb->is_default_fbo || samples <= 1u) return;

    MTL::Texture* dtex = nullptr;
    MTL::Texture* stex = nullptr;
    if (!fb->depth.layered && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id)) {
            auto* t = static_cast<MTL::Texture*>(obj);
            if (engIsEmulatedMSTexture(t, samples, fb->depth.layer)) dtex = t;
        }
    }
    if (!fb->stencil.layered && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        if (void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id)) {
            auto* t = static_cast<MTL::Texture*>(obj);
            if (engIsEmulatedMSTexture(t, samples, fb->stencil.layer)) stex = t;
        }
    }
    if (!dtex && !stex) return;

    EngineAutoreleaseScope arp;
    MTL::BlitCommandEncoder* blit = cb->blitCommandEncoder();
    if (!blit) return;
    MTL::Texture* depth_copy = nullptr;
    if (dtex && out_depth_snap) {
        depth_copy = engCopyMSPlanesForPostDepth(
            blit, dtex, fb->depth.layer, fb->depth.level, samples, false);
        *out_depth_snap = depth_copy;
    }
    if (stex && out_stencil_snap) {
        if (depth_copy && stex == dtex &&
            fb->stencil.layer == fb->depth.layer &&
            fb->stencil.level == fb->depth.level) {
            const uint32_t view_pf = mglRenderSampledViewPixelFormat(
                0x1901u /* GL_STENCIL_INDEX */,
                static_cast<uint32_t>(depth_copy->pixelFormat()));
            if (view_pf != 0u) {
                *out_stencil_snap =
                    depth_copy->newTextureView(static_cast<MTL::PixelFormat>(view_pf));
            } else {
                depth_copy->retain();
                *out_stencil_snap = depth_copy;
            }
        } else {
            *out_stencil_snap = engCopyMSPlanesForPostDepth(
                blit, stex, fb->stencil.layer, fb->stencil.level, samples, true);
        }
    }
    blit->endEncoding();
}

static MTL::Texture* engGetPostDepthFallbackTexture(MTL::Device* device, bool is_stencil) {
    static std::mutex s_mu;
    static MTL::Texture* s_depth_fb = nullptr;
    static MTL::Texture* s_stencil_fb = nullptr;
    if (!device) return nullptr;
    std::lock_guard<std::mutex> lk(s_mu);
    MTL::Texture*& slot = is_stencil ? s_stencil_fb : s_depth_fb;
    if (slot) return slot;
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
    if (!desc) return nullptr;
    desc->setTextureType(MTL::TextureType2DArray);
    desc->setPixelFormat(is_stencil ? MTL::PixelFormatR8Uint : MTL::PixelFormatDepth32Float);
    desc->setWidth(1u);
    desc->setHeight(1u);
    desc->setDepth(1u);
    desc->setMipmapLevelCount(1u);
    desc->setSampleCount(1u);
    desc->setArrayLength(1u);
    desc->setUsage(MTL::TextureUsageShaderRead);
    desc->setStorageMode(MTL::StorageModePrivate);
    slot = device->newTexture(desc);
    desc->release();
    return slot;
}

void engPostDepthBind(void* mtl_renc,
                     void* depth_snap,
                     void* stencil_snap,
                     const void* ds_block,
                     const void* fb_block,
                     int in_sample_loop) {
    auto* renc = static_cast<MTL::RenderCommandEncoder*>(mtl_renc);
    if (!renc) return;
    const auto* ds = static_cast<const MGLBlockDepthStencil*>(ds_block);
    const auto* fb = static_cast<const MGLBlockFramebuffer*>(fb_block);
    MTL::Texture* dtex = in_sample_loop ? static_cast<MTL::Texture*>(depth_snap) : nullptr;
    MTL::Texture* stex = in_sample_loop ? static_cast<MTL::Texture*>(stencil_snap) : nullptr;
    const uint32_t samples = (fb && (*fb).samples > 1u) ? (*fb).samples : 1u;
    const uint32_t depthOn = (dtex && ds && ds->depth_test_enable) ? 1u : 0u;
    const uint32_t stencilOn = (stex && ds && ds->stencil_test_enable) ? 1u : 0u;
    const uint32_t gl_order = (fb && !fb->is_default_fbo) ? 1u : 0u;
    const uint32_t params[11] = {
        (depthOn || stencilOn) ? samples : 0u,
        depthOn,
        stencilOn,
        ds ? (ds->depth_func - 0x0200u /* GL_NEVER */) : 1u,
        ds ? (ds->front.compare_func - 0x0200u) : 7u,
        ds ? ds->front.ref_value : 0u,
        ds ? ds->front.read_mask : 0xFFFFFFFFu,
        ds ? (ds->back.compare_func - 0x0200u) : 7u,
        ds ? ds->back.ref_value : 0u,
        ds ? ds->back.read_mask : 0xFFFFFFFFu,
        gl_order,
    };
    MTL::Device* dev = renc->device();
    if (!dtex) dtex = engGetPostDepthFallbackTexture(dev, false);
    if (!stex) stex = engGetPostDepthFallbackTexture(dev, true);
    if (dtex) renc->setFragmentTexture(dtex, kMGLPostDepthTextureIndex);
    if (stex) renc->setFragmentTexture(stex, kMGLPostStencilTextureIndex);
    renc->setFragmentBytes(params, sizeof(params), kMGLPostDepthParamsBufferIndex);
}

void engPostDepthSnapshotEnd(void* depth_snap, void* stencil_snap) {
    auto* d = static_cast<MTL::Texture*>(depth_snap);
    auto* s = static_cast<MTL::Texture*>(stencil_snap);
    if (s) {
        if (s == d) {
            s->release();
        } else if (MTL::Texture* parent = s->parentTexture()) {
            const bool same_as_depth = (parent == d);
            if (!same_as_depth) parent->retain();
            s->release();
            if (!same_as_depth) engScratchTexturePool().recycle(parent);
        } else {
            engScratchTexturePool().recycle(s);
        }
    }
    if (d) engScratchTexturePool().recycle(d);
}

static const MTL::Texture* engRootTexture(const MTL::Texture* t) {
    while (t) {
        const MTL::Texture* parent = t->parentTexture();
        if (!parent) break;
        t = parent;
    }
    return t;
}

static NS::UInteger engTextureTotalSlices(const MTL::Texture* t) {
    if (!t) return 0u;
    switch (t->textureType()) {
    case MTL::TextureTypeCube:
        return 6u;
    case MTL::TextureTypeCubeArray:
        return t->arrayLength() * 6u;
    case MTL::TextureType1DArray:
    case MTL::TextureType2DArray:
    case MTL::TextureType2DMultisampleArray:
        return t->arrayLength();
    default:
        return 1u;
    }
}

static int engTexturesAliasUnderlying(const void* mtl_tex_a, const void* mtl_tex_b) {
    if (!mtl_tex_a || !mtl_tex_b) return 0;
    if (mtl_tex_a == mtl_tex_b) return 1;
    const auto* a = static_cast<const MTL::Texture*>(mtl_tex_a);
    const auto* b = static_cast<const MTL::Texture*>(mtl_tex_b);
    return engRootTexture(a) == engRootTexture(b) ? 1 : 0;
}

static uint32_t engFeedbackSnapshotCreateBatch(void* command_buffer,
                                               void* const* mtl_src_texs,
                                               void** out_snap_texs,
                                               uint32_t count) {
    if (out_snap_texs && count > 0u) {
        std::memset(out_snap_texs, 0, count * sizeof(void*));
    }
    if (!command_buffer || !mtl_src_texs || !out_snap_texs || count == 0u) return 0u;
    auto* cb = static_cast<MTL::CommandBuffer*>(command_buffer);
    EngineAutoreleaseScope arp;
    MTL::BlitCommandEncoder* blit = cb->blitCommandEncoder();
    if (!blit) return 0u;

    uint32_t created = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!mtl_src_texs[i]) continue;
        auto* src = static_cast<MTL::Texture*>(mtl_src_texs[i]);
        if (src->textureType() == MTL::TextureTypeTextureBuffer) continue;

        MTL::Texture* base = src;
        NS::UInteger rel_level = 0u;
        NS::UInteger rel_slice = 0u;
        while (MTL::Texture* parent = base->parentTexture()) {
            rel_level += base->parentRelativeLevel();
            rel_slice += base->parentRelativeSlice();
            base = parent;
        }
        if (!base->device() || base->textureType() == MTL::TextureTypeTextureBuffer) continue;

        const MTL::TextureSwizzleChannels swz = src->swizzle();
        const bool non_identity_swz =
            swz.red != MTL::TextureSwizzleRed ||
            swz.green != MTL::TextureSwizzleGreen ||
            swz.blue != MTL::TextureSwizzleBlue ||
            swz.alpha != MTL::TextureSwizzleAlpha;
        const bool need_view = (src != base) || non_identity_swz;
        const MTL::TextureUsage usage = need_view
            ? (MTL::TextureUsageShaderRead | MTL::TextureUsagePixelFormatView)
            : MTL::TextureUsageShaderRead;

        const uint32_t base_w = static_cast<uint32_t>(base->width());
        const uint32_t base_h = static_cast<uint32_t>(base->height());
        const uint32_t base_d = static_cast<uint32_t>(base->depth());
        const uint32_t mip_count = static_cast<uint32_t>(base->mipmapLevelCount());
        const uint32_t arr_len = static_cast<uint32_t>(base->arrayLength());
        const uint32_t samples = static_cast<uint32_t>(base->sampleCount());

        MTL::Texture* snap_base = engScratchTexturePool().acquire(
            base->device(),
            base->textureType(),
            base->pixelFormat(),
            base_w,
            base_h,
            arr_len,
            samples,
            usage,
            base_d,
            mip_count);
        if (!snap_base) continue;

        const NS::UInteger total_slices = engTextureTotalSlices(base);
        for (NS::UInteger s = 0u; s < total_slices; ++s) {
            for (NS::UInteger lvl = 0u; lvl < mip_count; ++lvl) {
                NS::UInteger mw = static_cast<NS::UInteger>(base_w) >> lvl;
                NS::UInteger mh = static_cast<NS::UInteger>(base_h) >> lvl;
                NS::UInteger md = static_cast<NS::UInteger>(base_d) >> lvl;
                if (mw == 0u) mw = 1u;
                if (mh == 0u) mh = 1u;
                if (md == 0u) md = 1u;
                blit->copyFromTexture(base, s, lvl,
                                      MTL::Origin::Make(0, 0, 0),
                                      MTL::Size::Make(mw, mh, md),
                                      snap_base, s, lvl,
                                      MTL::Origin::Make(0, 0, 0));
            }
        }

        if (need_view) {
            MTL::Texture* view = snap_base->newTextureView(
                src->pixelFormat(),
                src->textureType(),
                NS::Range(rel_level, src->mipmapLevelCount()),
                NS::Range(rel_slice, engTextureTotalSlices(src)),
                swz);
            if (view) {
                snap_base->release();
                out_snap_texs[i] = view;
                ++created;
            } else {
                engScratchTexturePool().recycle(snap_base);
            }
        } else {
            out_snap_texs[i] = snap_base;
            ++created;
        }
    }

    blit->endEncoding();
    return created;
}

static void engFeedbackSnapshotRelease(void* mtl_snap_tex) {
    auto* t = static_cast<MTL::Texture*>(mtl_snap_tex);
    if (!t) return;
    if (MTL::Texture* parent = t->parentTexture()) {
        parent->retain();
        t->release();
        engScratchTexturePool().recycle(parent);
    } else {
        engScratchTexturePool().recycle(t);
    }
}

void engEndPass(void* /*user*/, MGLPassKind kind, void* mtl_encoder) {
    if (!mtl_encoder) return;
    EngineAutoreleaseScope arp;
    switch (kind) {
    case MGL_PASS_RENDER: {
        auto* enc = static_cast<MTL::RenderCommandEncoder*>(mtl_encoder);
        engResolveRenderPassStores(nullptr, mtl_encoder, 0u, false, false);
        enc->endEncoding();
        enc->release();
        engQueryPool().onRenderPassEnded();
        break;
    }
    case MGL_PASS_COMPUTE: {
        auto* enc = static_cast<MTL::ComputeCommandEncoder*>(mtl_encoder);
        enc->endEncoding();
        enc->release();
        break;
    }
    case MGL_PASS_BLIT: {
        auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_encoder);
        enc->endEncoding();
        enc->release();
        break;
    }
    case MGL_PASS_NONE:
    default:
        break;
    }
}

void engEmitBarrier(void* /*user*/,
                   MGLPassKind kind,
                   void* mtl_encoder,
                   bool buffers,
                   bool textures) {
    if (!mtl_encoder || (!buffers && !textures)) return;
    MTL::BarrierScope scope = static_cast<MTL::BarrierScope>(0);
    if (buffers) scope |= MTL::BarrierScopeBuffers;
    if (textures) scope |= MTL::BarrierScopeTextures;
    if (kind == MGL_PASS_RENDER) {
        const MTL::RenderStages stages =
            MTL::RenderStageVertex | MTL::RenderStageFragment;
        static_cast<MTL::RenderCommandEncoder*>(mtl_encoder)->memoryBarrier(
            scope, stages, stages);
    } else if (kind == MGL_PASS_COMPUTE) {
        static_cast<MTL::ComputeCommandEncoder*>(mtl_encoder)->memoryBarrier(scope);
    }
}

void engBlitCopyBuffer(void* /*user*/,
                      void* mtl_blit_encoder,
                      const void* src_mtl,
                      uint64_t src_off,
                      const void* dst_mtl,
                      uint64_t dst_off,
                      uint64_t size) {
    if (!mtl_blit_encoder || !dst_mtl || size == 0u) return;
    engIndexRangeCache().invalidate(dst_mtl);
    engProvokingLastIboCache().invalidate(dst_mtl);
    auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
    if (!src_mtl) {
        enc->fillBuffer(const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(dst_mtl)),
                        NS::Range::Make(static_cast<NS::UInteger>(dst_off),
                                        static_cast<NS::UInteger>(size)),
                        static_cast<uint8_t>(src_off & 0xFFu));
        return;
    }
    enc->copyFromBuffer(static_cast<const MTL::Buffer*>(src_mtl),
                        static_cast<NS::UInteger>(src_off),
                        const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(dst_mtl)),
                        static_cast<NS::UInteger>(dst_off),
                        static_cast<NS::UInteger>(size));
}

void engBlitCopyImage(void* /*user*/,
                      void* mtl_blit_encoder,
                      const void* src_tex_mtl,
                      const void* dst_tex_mtl,
                      const MGLPayloadCopyImage* ci) {
    if (!mtl_blit_encoder || !src_tex_mtl || !dst_tex_mtl || !ci) return;
    if (ci->width == 0u || ci->height == 0u || ci->depth == 0u || ci->slice_count == 0u) return;
    auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
    auto* src = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(src_tex_mtl));
    auto* dst = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(dst_tex_mtl));
    const bool src3d = (ci->flags & MGL_COPY_IMAGE_FLAG_SRC_3D) != 0u;
    const bool dst3d = (ci->flags & MGL_COPY_IMAGE_FLAG_DST_3D) != 0u;
    const uint32_t iters = ci->slice_count;
    const uint32_t copy_depth = (src3d && dst3d) ? ci->depth : 1u;
    for (uint32_t i = 0u; i < iters; ++i) {
        const NS::UInteger s_slice = src3d ? 0u : static_cast<NS::UInteger>(ci->src_slice + i);
        const NS::UInteger d_slice = dst3d ? 0u : static_cast<NS::UInteger>(ci->dst_slice + i);
        const NS::UInteger s_z = src3d ? static_cast<NS::UInteger>(ci->src_z + (dst3d ? 0u : i)) : 0u;
        const NS::UInteger d_z = dst3d ? static_cast<NS::UInteger>(ci->dst_z + (src3d ? 0u : i)) : 0u;
        enc->copyFromTexture(
            src, s_slice, static_cast<NS::UInteger>(ci->src_level),
            MTL::Origin::Make(ci->src_x, ci->src_y, s_z),
            MTL::Size::Make(ci->width, ci->height, copy_depth),
            dst, d_slice, static_cast<NS::UInteger>(ci->dst_level),
            MTL::Origin::Make(ci->dst_x, ci->dst_y, d_z));
    }
}

void engBlitUpdateTexture(void* /*user*/,
                         void* mtl_blit_encoder,
                         const void* src_buf_mtl,
                         uint64_t src_off,
                         uint32_t bytes_per_row,
                         uint32_t bytes_per_image,
                         const void* dst_tex_mtl,
                         uint32_t level,
                         uint32_t slice,
                         uint32_t x,
                         uint32_t y,
                         uint32_t z,
                         uint32_t w,
                         uint32_t h,
                         uint32_t d) {
    if (!mtl_blit_encoder || !src_buf_mtl || !dst_tex_mtl || w == 0u || h == 0u || d == 0u) return;
    auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
    auto* dst = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(dst_tex_mtl));
    const MTL::TextureType tt = dst->textureType();
    if (tt == MTL::TextureType1D || tt == MTL::TextureType1DArray) {
        bytes_per_row = 0u;
        bytes_per_image = 0u;
    }
    enc->copyFromBuffer(static_cast<const MTL::Buffer*>(src_buf_mtl),
                        static_cast<NS::UInteger>(src_off),
                        static_cast<NS::UInteger>(bytes_per_row),
                        static_cast<NS::UInteger>(bytes_per_image),
                        MTL::Size::Make(w, h, d),
                        dst,
                        static_cast<NS::UInteger>(slice),
                        static_cast<NS::UInteger>(level),
                        MTL::Origin::Make(x, y, z));
}

void engBlitGenerateMipmaps(void* /*user*/,
                           void* mtl_blit_encoder,
                           const void* tex_mtl) {
    if (!mtl_blit_encoder || !tex_mtl) return;
    auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
    enc->generateMipmaps(const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(tex_mtl)));
}

struct EngineScaledBlitParams {
    float uvRect[4];
    float forceOpaqueAlpha;
    float _align_pad[3];
    float _padding[4];
};
static_assert(sizeof(EngineScaledBlitParams) == 48u, "MSL float3 alignment");

MTL::RenderPipelineState* engGetScaledBlitPSO(MTL::Device* device,
                                             MTL::PixelFormat dst_format) {
    if (!device || dst_format == MTL::PixelFormatInvalid) return nullptr;
    const uint32_t fmt_key = static_cast<uint32_t>(dst_format);
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.scaled_blit_psos.find(fmt_key);
        if (it != cache.scaled_blit_psos.end()) return it->second;
    }

    MTL::Library* lib = nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.scaled_blit_lib) {
            lib = cache.scaled_blit_lib;
            lib->retain();
        }
    }
    if (!lib) {
        const MGLAuxShaderAsset* asset = mglAuxShaderAssetFind("scaled_blit");
        if (!asset || !asset->data || asset->size == 0u) return nullptr;
        dispatch_data_t dd = dispatch_data_create(
            asset->data, asset->size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        if (!dd) return nullptr;
        NS::Error* err = nullptr;
        lib = device->newLibrary(dd, &err);
        dispatch_release(dd);
        if (!lib) return nullptr;
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (!cache.scaled_blit_lib) {
            cache.scaled_blit_lib = lib;
            cache.scaled_blit_lib->retain();
        }
    }

    MTL::Function* vs = lib->newFunction(
        NS::String::string("mgl_scaled_blit_vs", NS::UTF8StringEncoding));
    MTL::Function* fs = lib->newFunction(
        NS::String::string("mgl_scaled_blit_fs", NS::UTF8StringEncoding));
    lib->release();
    if (!vs || !fs) {
        if (vs) vs->release();
        if (fs) fs->release();
        return nullptr;
    }

    MTL::RenderPipelineDescriptor* desc =
        MTL::RenderPipelineDescriptor::alloc()->init();
    if (!desc) {
        vs->release();
        fs->release();
        return nullptr;
    }
    desc->setVertexFunction(vs);
    desc->setFragmentFunction(fs);
    desc->setRasterSampleCount(1u);
    auto* ca = desc->colorAttachments()->object(0);
    ca->setPixelFormat(dst_format);
    ca->setBlendingEnabled(false);
    ca->setWriteMask(MTL::ColorWriteMaskAll);

    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso =
        engBinaryArchiveCache().createRenderPSO(device, desc, true, &err);
    desc->release();
    vs->release();
    fs->release();
    if (!pso) return nullptr;

    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.scaled_blit_psos.emplace(fmt_key, pso);
    if (!inserted) {
        pso->release();
        return it->second;
    }
    return pso;
}

MTL::SamplerState* engGetScaledBlitSampler(MTL::Device* device, bool nearest) {
    if (!device) return nullptr;
    const int idx = nearest ? 0 : 1;
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.scaled_blit_samplers[idx]) return cache.scaled_blit_samplers[idx];
    }
    MTL::SamplerDescriptor* sd = MTL::SamplerDescriptor::alloc()->init();
    if (!sd) return nullptr;
    const MTL::SamplerMinMagFilter f = nearest
        ? MTL::SamplerMinMagFilterNearest
        : MTL::SamplerMinMagFilterLinear;
    sd->setMinFilter(f);
    sd->setMagFilter(f);
    sd->setMipFilter(MTL::SamplerMipFilterNotMipmapped);
    sd->setSAddressMode(MTL::SamplerAddressModeClampToEdge);
    sd->setTAddressMode(MTL::SamplerAddressModeClampToEdge);
    MTL::SamplerState* smp = device->newSamplerState(sd);
    sd->release();
    if (!smp) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.scaled_blit_samplers[idx]) {
        smp->release();
        return cache.scaled_blit_samplers[idx];
    }
    cache.scaled_blit_samplers[idx] = smp;
    return smp;
}

static bool engIsPackedDepthStencilFormat(MTL::PixelFormat fmt) {
    return fmt == MTL::PixelFormatDepth32Float_Stencil8 ||
           fmt == MTL::PixelFormatDepth24Unorm_Stencil8;
}

static bool engIsFastHalfBlitFormat(MTL::PixelFormat fmt) {
    return fmt == MTL::PixelFormatRGBA8Unorm ||
           fmt == MTL::PixelFormatBGRA8Unorm;
}

struct EngineBlitReadParams {
    int32_t srcOrigin[2];
    int32_t srcStep[2];
    int32_t dstOrigin[2];
    int32_t srcMax[2];
};
static_assert(sizeof(EngineBlitReadParams) == 32u, "EngineBlitReadParams layout");

static MTL::Library* engGetBlitLibrary(MTL::Device* device) {
    if (!device) return nullptr;
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.blit_lib) return cache.blit_lib;
    }
    static constexpr const char kBlitMSL[] = R"(
#include <metal_stdlib>
using namespace metal;
struct EngineBlitParams {
    float4 uvRect;
    float forceOpaqueAlpha;
    float _a0, _a1, _a2;
    float4 _pad;
};
struct EngineBlitVertOut {
    float4 pos [[position]];
    float2 uv;
};
vertex EngineBlitVertOut mgl_blit_vs(uint vid [[vertex_id]],
                                    constant EngineBlitParams& p [[buffer(0)]]) {
    constexpr float2 pts[4] = {
        float2(-1.0,  1.0),
        float2( 1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0, -1.0)
    };
    constexpr float2 tcs[4] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 1.0)
    };
    EngineBlitVertOut o;
    o.pos = float4(pts[vid], 0.0, 1.0);
    o.uv = mix(p.uvRect.xy, p.uvRect.zw, tcs[vid]);
    return o;
}
fragment float4 mgl_blit_fs_float(EngineBlitVertOut in [[stage_in]],
                                     texture2d<float> tex [[texture(0)]],
                                     sampler smp [[sampler(0)]],
                                     constant EngineBlitParams& p [[buffer(0)]]) {
    float4 c = tex.sample(smp, in.uv, level(0.0f));
    if (p.forceOpaqueAlpha > 0.5) c.a = 1.0;
    return c;
}
fragment int4 mgl_blit_fs_sint(EngineBlitVertOut in [[stage_in]],
                                  texture2d<int> tex [[texture(0)]]) {
    uint w = tex.get_width();
    uint h = tex.get_height();
    int2 coord = clamp(int2(floor(in.uv * float2(w, h))),
                       int2(0, 0), int2(int(w) - 1, int(h) - 1));
    return tex.read(uint2(coord));
}
fragment uint4 mgl_blit_fs_uint(EngineBlitVertOut in [[stage_in]],
                                   texture2d<uint> tex [[texture(0)]]) {
    uint w = tex.get_width();
    uint h = tex.get_height();
    int2 coord = clamp(int2(floor(in.uv * float2(w, h))),
                       int2(0, 0), int2(int(w) - 1, int(h) - 1));
    return tex.read(uint2(coord));
}
fragment int4 mgl_blit_fs_ms_sint(EngineBlitVertOut in [[stage_in]],
                                     texture2d_ms<int> tex [[texture(0)]]) {
    uint w = tex.get_width();
    uint h = tex.get_height();
    int2 coord = clamp(int2(floor(in.uv * float2(w, h))),
                       int2(0, 0), int2(int(w) - 1, int(h) - 1));
    return tex.read(uint2(coord), 0u);
}
fragment uint4 mgl_blit_fs_ms_uint(EngineBlitVertOut in [[stage_in]],
                                      texture2d_ms<uint> tex [[texture(0)]]) {
    uint w = tex.get_width();
    uint h = tex.get_height();
    int2 coord = clamp(int2(floor(in.uv * float2(w, h))),
                       int2(0, 0), int2(int(w) - 1, int(h) - 1));
    return tex.read(uint2(coord), 0u);
}
struct EngineBlitDepthOut {
    float depth [[depth(any)]];
};
fragment EngineBlitDepthOut mgl_blit_fs_depth(EngineBlitVertOut in [[stage_in]],
                                             depth2d<float> tex [[texture(0)]],
                                             sampler smp [[sampler(0)]]) {
    EngineBlitDepthOut o;
    o.depth = tex.sample(smp, in.uv, level(0.0f));
    return o;
}
struct EngineBlitStencilOut {
    uint stencil [[stencil]];
};
fragment EngineBlitStencilOut mgl_blit_fs_stencil(EngineBlitVertOut in [[stage_in]],
                                                 texture2d<uint> tex [[texture(0)]]) {
    uint w = tex.get_width();
    uint h = tex.get_height();
    int2 coord = clamp(int2(floor(in.uv * float2(w, h))),
                       int2(0, 0), int2(int(w) - 1, int(h) - 1));
    EngineBlitStencilOut o;
    o.stencil = tex.read(uint2(coord)).r;
    return o;
}
struct EngineEmulMSParams {
    uint sampleCount;
    uint baseSlice;
    uint _p0, _p1;
};
fragment float4 mgl_emul_ms_resolve_fs(EngineBlitVertOut in [[stage_in]],
                                          texture2d_array<float> tex [[texture(0)]],
                                          constant EngineEmulMSParams& p [[buffer(0)]]) {
    uint w = tex.get_width();
    uint h = tex.get_height();
    uint2 coord = uint2(clamp(int2(floor(in.uv * float2(w, h))),
                              int2(0, 0), int2(int(w) - 1, int(h) - 1)));
    uint n = max(p.sampleCount, 1u);
    float4 acc = float4(0.0);
    for (uint s = 0u; s < n; ++s) {
        acc += tex.read(coord, p.baseSlice + s);
    }
    return acc / float(n);
}
struct EngineBlitReadParams {
    int2 srcOrigin;
    int2 srcStep;
    int2 dstOrigin;
    int2 srcMax;
};
vertex float4 mgl_blit_vs_tri(uint vid [[vertex_id]]) {
    constexpr float2 pts[3] = {
        float2(-1.0,  1.0),
        float2( 3.0,  1.0),
        float2(-1.0, -3.0)
    };
    return float4(pts[vid], 0.0, 1.0);
}
fragment half4 mgl_blit_fs_half_read(float4 pos [[position]],
                                     texture2d<half> tex [[texture(0)]],
                                     constant EngineBlitReadParams& p [[buffer(0)]]) {
    int2 d = int2(pos.xy) - p.dstOrigin;
    int2 s = clamp(p.srcOrigin + d * p.srcStep, int2(0), p.srcMax);
    return tex.read(uint2(s));
}
fragment half4 mgl_blit_fs_half_read_opaque(float4 pos [[position]],
                                            texture2d<half> tex [[texture(0)]],
                                            constant EngineBlitReadParams& p [[buffer(0)]]) {
    int2 d = int2(pos.xy) - p.dstOrigin;
    int2 s = clamp(p.srcOrigin + d * p.srcStep, int2(0), p.srcMax);
    return half4(tex.read(uint2(s)).rgb, half(1.0h));
}
struct EngineFbFetchOut {
    float4 dst [[color(1)]];
};
fragment EngineFbFetchOut mgl_blit_fs_fb_fetch(float4 src [[color(0)]]) {
    EngineFbFetchOut out;
    out.dst = src;
    return out;
}
)";
    NS::Error* err = nullptr;
    MTL::Library* lib = device->newLibrary(
        NS::String::string(kBlitMSL, NS::UTF8StringEncoding), nullptr, &err);
    if (!lib) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.blit_lib) {
        lib->release();
        return cache.blit_lib;
    }
    cache.blit_lib = lib;
    return lib;
}

/* mode: 0=float, 1=sint, 2=uint, 3=ms_sint, 4=ms_uint, 5=depth, 6=emul_ms_resolve */
static MTL::RenderPipelineState* engGetBlitPSO(MTL::Device* device,
                                              uint8_t mode,
                                              MTL::PixelFormat color_fmt,
                                              MTL::PixelFormat depth_fmt,
                                              MTL::PixelFormat stencil_fmt) {
    if (!device) return nullptr;
    const uint64_t key =
        (static_cast<uint64_t>(color_fmt) & 0xFFFFull) |
        ((static_cast<uint64_t>(depth_fmt) & 0xFFFFull) << 16) |
        ((static_cast<uint64_t>(stencil_fmt) & 0xFFFFull) << 32) |
        ((static_cast<uint64_t>(mode) & 0xFFull) << 48);
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.blit_psos.find(key);
        if (it != cache.blit_psos.end()) return it->second;
    }
    MTL::Library* lib = engGetBlitLibrary(device);
    if (!lib) return nullptr;
    static const char* kFsNames[] = {
        "mgl_blit_fs_float",
        "mgl_blit_fs_sint",
        "mgl_blit_fs_uint",
        "mgl_blit_fs_ms_sint",
        "mgl_blit_fs_ms_uint",
        "mgl_blit_fs_depth",
        "mgl_emul_ms_resolve_fs",
        "mgl_blit_fs_stencil",
        "mgl_blit_fs_half_read",
        "mgl_blit_fs_half_read_opaque",
        "mgl_blit_fs_fb_fetch",
    };
    if (mode >= 11u) return nullptr;
    const char* vs_name = (mode == 8u || mode == 9u || mode == 10u) ? "mgl_blit_vs_tri" : "mgl_blit_vs";
    MTL::Function* vs = lib->newFunction(
        NS::String::string(vs_name, NS::UTF8StringEncoding));
    MTL::Function* fs = lib->newFunction(
        NS::String::string(kFsNames[mode], NS::UTF8StringEncoding));
    if (!vs || !fs) {
        if (vs) vs->release();
        if (fs) fs->release();
        return nullptr;
    }
    MTL::RenderPipelineDescriptor* desc =
        MTL::RenderPipelineDescriptor::alloc()->init();
    if (!desc) {
        vs->release();
        fs->release();
        return nullptr;
    }
    desc->setVertexFunction(vs);
    desc->setFragmentFunction(fs);
    desc->setRasterSampleCount(1u);
    if (mode == 10u) {
        auto* ca0 = desc->colorAttachments()->object(0);
        ca0->setPixelFormat(color_fmt);
        ca0->setBlendingEnabled(false);
        ca0->setWriteMask(MTL::ColorWriteMaskNone);
        auto* ca1 = desc->colorAttachments()->object(1);
        ca1->setPixelFormat(color_fmt);
        ca1->setBlendingEnabled(false);
        ca1->setWriteMask(MTL::ColorWriteMaskAll);
    } else if (color_fmt != MTL::PixelFormatInvalid) {
        auto* ca = desc->colorAttachments()->object(0);
        ca->setPixelFormat(color_fmt);
        ca->setBlendingEnabled(false);
        ca->setWriteMask(MTL::ColorWriteMaskAll);
    }
    if (depth_fmt != MTL::PixelFormatInvalid) {
        desc->setDepthAttachmentPixelFormat(depth_fmt);
    }
    if (stencil_fmt != MTL::PixelFormatInvalid) {
        desc->setStencilAttachmentPixelFormat(stencil_fmt);
    }
    if (mode != 8u && mode != 9u && mode != 10u) {
        if (auto* vb = desc->vertexBuffers()->object(0)) {
            vb->setMutability(MTL::MutabilityImmutable);
        }
    }
    if (mode != 10u) {
        if (auto* fb0 = desc->fragmentBuffers()->object(0)) {
            fb0->setMutability(MTL::MutabilityImmutable);
        }
    }
    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso =
        engBinaryArchiveCache().createRenderPSO(device, desc, true, &err);
    desc->release();
    vs->release();
    fs->release();
    if (!pso) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.blit_psos.emplace(key, pso);
    if (!inserted) {
        pso->release();
        return it->second;
    }
    return pso;
}

static MTL::Texture* engCopyFramebufferOnlyTexture(MTL::Device* device,
                                                 MTL::CommandBuffer* cb,
                                                 MTL::Texture* src,
                                                 bool use_scratch_pool) {
    if (!device || !cb || !src ||
        src->textureType() != MTL::TextureType2D ||
        src->sampleCount() != 1u) {
        return nullptr;
    }
    const NS::UInteger w = src->width();
    const NS::UInteger h = src->height();
    const MTL::PixelFormat pf = src->pixelFormat();
    MTL::Texture* dst = nullptr;
    if (use_scratch_pool) {
        dst = engScratchTexturePool().acquire(
            device, MTL::TextureType2D, pf,
            static_cast<uint32_t>(w), static_cast<uint32_t>(h),
            1u, 1u,
            MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);
    } else {
        MTL::TextureDescriptor* desc =
            MTL::TextureDescriptor::texture2DDescriptor(pf, w, h, false);
        if (!desc) return nullptr;
        desc->setStorageMode(MTL::StorageModePrivate);
        desc->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);
        dst = device->newTexture(desc);
        desc->release();
    }
    if (!dst) return nullptr;

    MTL::RenderPipelineState* pso = engGetBlitPSO(
        device, 10u, pf, MTL::PixelFormatInvalid, MTL::PixelFormatInvalid);
    if (!pso) {
        if (use_scratch_pool) {
            engScratchTexturePool().recycle(dst);
        } else {
            dst->release();
        }
        return nullptr;
    }

    MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
    if (!rp) {
        if (use_scratch_pool) {
            engScratchTexturePool().recycle(dst);
        } else {
            dst->release();
        }
        return nullptr;
    }
    auto* ca0 = rp->colorAttachments()->object(0);
    ca0->setTexture(src);
    ca0->setLoadAction(MTL::LoadActionLoad);
    ca0->setStoreAction(MTL::StoreActionStore);
    auto* ca1 = rp->colorAttachments()->object(1);
    ca1->setTexture(dst);
    ca1->setLoadAction(MTL::LoadActionDontCare);
    ca1->setStoreAction(MTL::StoreActionStore);

    MTL::RenderCommandEncoder* renc = cb->renderCommandEncoder(rp);
    rp->release();
    if (!renc) {
        if (use_scratch_pool) {
            engScratchTexturePool().recycle(dst);
        } else {
            dst->release();
        }
        return nullptr;
    }
    if (engEncoderLabelsEnabled()) {
        renc->setLabel(NS::String::string("MGL FbOnlyTileCopy", NS::UTF8StringEncoding));
    }
    MGLEncoderShadow bshadow{};
    mglEncoderShadowReset(&bshadow, renc);
    mglEncoderShadowSetPSO(&bshadow, pso);
    MTL::Viewport vp{0.0, 0.0, static_cast<double>(w), static_cast<double>(h), 0.0, 1.0};
    renc->setViewport(vp);
    mglEncoderShadowDrawPrimitives(
        &bshadow, 3u /* MTLPrimitiveTypeTriangle */, 0u, 3u, 1u, 0u);
    renc->endEncoding();
    return dst;
}

extern "C" void* mglRenderCopyFramebufferOnlyTextureForCommandBufferOwner(
    MGLCommandBufferOwner* command_buffer_owner,
    void* src_texture) {
    auto* owner = reinterpret_cast<mgl::CommandBufferOwner*>(
        static_cast<void*>(command_buffer_owner));
    if (!owner || !owner->current || !src_texture) return nullptr;
    return engCopyFramebufferOnlyTexture(
        mgl::renderer().device,
        owner->current,
        static_cast<MTL::Texture*>(src_texture),
        false);
}

static MTL::Texture* engMake2DReadView(MTL::Device* device,
                                      MTL::CommandBuffer* cb,
                                      MTL::Texture* src,
                                      uint32_t level,
                                      uint32_t slice,
                                      uint32_t depth_plane,
                                      bool force_temp_copy,
                                      bool* out_is_scratch = nullptr) {
    if (out_is_scratch) *out_is_scratch = false;
    if (!device || !src) return nullptr;
    if (src->isFramebufferOnly()) {
        MTL::Texture* copy = engCopyFramebufferOnlyTexture(device, cb, src, true);
        if (copy && out_is_scratch) *out_is_scratch = true;
        return copy;
    }
    const uint32_t mw = static_cast<uint32_t>(src->width() >> level)
                            ? static_cast<uint32_t>(src->width() >> level)
                            : 1u;
    const uint32_t mh = static_cast<uint32_t>(src->height() >> level)
                            ? static_cast<uint32_t>(src->height() >> level)
                            : 1u;
    const MTL::TextureType tt = src->textureType();
    /* Blit fragment shaders sample/read mip 0 explicitly, so a 2D base level 0
     * slice 0 texture can be sampled directly without allocating a per-frame
     * MTLTextureView even when the texture has a full mip chain. */
    if (!force_temp_copy &&
        tt == MTL::TextureType2D &&
        level == 0u && slice == 0u) {
        src->retain();
        return src;
    }
    if (!force_temp_copy &&
        (tt == MTL::TextureType2D || tt == MTL::TextureType2DArray ||
         tt == MTL::TextureTypeCube || tt == MTL::TextureTypeCubeArray)) {
        MTL::Texture* view = src->newTextureView(
            src->pixelFormat(), MTL::TextureType2D,
            NS::Range::Make(level, 1u), NS::Range::Make(slice, 1u));
        if (view) return view;
    }
    /* 3D texture plane or self-blit: copy subresource into a pooled 2D Private texture. */
    const uint32_t sc = static_cast<uint32_t>(src->sampleCount());
    MTL::Texture* tmp = engScratchTexturePool().acquire(
        device,
        sc > 1u ? MTL::TextureType2DMultisample : MTL::TextureType2D,
        src->pixelFormat(),
        mw, mh, 1u, sc ? sc : 1u,
        MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);
    if (!tmp) return nullptr;
    MTL::BlitCommandEncoder* benc = cb->blitCommandEncoder();
    if (!benc) {
        engScratchTexturePool().recycle(tmp);
        return nullptr;
    }
    benc->copyFromTexture(src, slice, level,
                          MTL::Origin::Make(0u, 0u, depth_plane),
                          MTL::Size::Make(mw, mh, 1u),
                          tmp, 0u, 0u, MTL::Origin::Make(0u, 0u, 0u));
    benc->endEncoding();
    if (out_is_scratch) *out_is_scratch = true;
    return tmp;
}

static bool engIntersectBlitScissor(int64_t& x0, int64_t& y0,
                                   int64_t& x1, int64_t& y1,
                                   uint32_t dst_w, uint32_t dst_h,
                                   const MGLPayloadBlit* bl) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > static_cast<int64_t>(dst_w)) x1 = static_cast<int64_t>(dst_w);
    if (y1 > static_cast<int64_t>(dst_h)) y1 = static_cast<int64_t>(dst_h);
    if (bl && (bl->flags & MGL_BLIT_FLAG_SCISSORED) != 0u) {
        int64_t sx0 = bl->scissor[0];
        int64_t sy0 = bl->scissor[1];
        int64_t sx1 = sx0 + static_cast<int64_t>(bl->scissor[2]);
        int64_t sy1 = sy0 + static_cast<int64_t>(bl->scissor[3]);
        if (sx0 < 0) sx0 = 0;
        if (sy0 < 0) sy0 = 0;
        if (sx1 > static_cast<int64_t>(dst_w)) sx1 = static_cast<int64_t>(dst_w);
        if (sy1 > static_cast<int64_t>(dst_h)) sy1 = static_cast<int64_t>(dst_h);
        if (sx1 <= sx0 || sy1 <= sy0) return false;
        int64_t msy0 = sy0;
        int64_t msy1 = sy1;
        if ((bl->flags & MGL_BLIT_FLAG_SCISSOR_FROM_TOP) != 0u) {
            msy0 = static_cast<int64_t>(dst_h) - sy1;
            msy1 = static_cast<int64_t>(dst_h) - sy0;
        }
        if (msy0 > y0) y0 = msy0;
        if (msy1 < y1) y1 = msy1;
        if (sx0 > x0) x0 = sx0;
        if (sx1 < x1) x1 = sx1;
    }
    return x1 > x0 && y1 > y0;
}

static MTL::Texture* engResolveColorMSATo2D(MTL::Device* device,
                                           MTL::CommandBuffer* cb,
                                           MTL::Texture* src,
                                           uint32_t level,
                                           uint32_t slice,
                                           uint32_t emul_samples,
                                           bool is_emul_ms) {
    if (!device || !cb || !src) return nullptr;
    const uint32_t mw = static_cast<uint32_t>(src->width() >> level)
                            ? static_cast<uint32_t>(src->width() >> level)
                            : 1u;
    const uint32_t mh = static_cast<uint32_t>(src->height() >> level)
                            ? static_cast<uint32_t>(src->height() >> level)
                            : 1u;
    const MTL::PixelFormat fmt = src->pixelFormat();
    const uint8_t kind = engPixelFormatColorKind(fmt);

    MTL::Texture* resolved = engScratchTexturePool().acquire(
        device,
        MTL::TextureType2D,
        fmt,
        mw, mh, 1u, 1u,
        MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
    if (!resolved) return nullptr;

    if (!is_emul_ms && src->sampleCount() > 1u) {
        if (kind == 0u) {
            MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
            if (!rp) { engScratchTexturePool().recycle(resolved); return nullptr; }
            auto* ca = rp->colorAttachments()->object(0);
            ca->setTexture(src);
            ca->setLevel(level);
            ca->setSlice(slice);
            ca->setLoadAction(MTL::LoadActionLoad);
            ca->setStoreAction(MTL::StoreActionMultisampleResolve);
            ca->setResolveTexture(resolved);
            ca->setResolveLevel(0u);
            ca->setResolveSlice(0u);
            MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
            rp->release();
            if (enc) enc->endEncoding();
            return resolved;
        }
        MTL::RenderPipelineState* pso = engGetBlitPSO(
            device, kind == 1u ? 3u : 4u, fmt,
            MTL::PixelFormatInvalid, MTL::PixelFormatInvalid);
        if (!pso) { engScratchTexturePool().recycle(resolved); return nullptr; }
        MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
        if (!rp) { engScratchTexturePool().recycle(resolved); return nullptr; }
        auto* ca = rp->colorAttachments()->object(0);
        ca->setTexture(resolved);
        ca->setLoadAction(MTL::LoadActionDontCare);
        ca->setStoreAction(MTL::StoreActionStore);
        MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
        rp->release();
        if (enc) {
            EngineScaledBlitParams params{};
            params.uvRect[0] = 0.0f; params.uvRect[1] = 0.0f;
            params.uvRect[2] = 1.0f; params.uvRect[3] = 1.0f;
            MGLEncoderShadow bshadow{};
            mglEncoderShadowReset(&bshadow, enc);
            mglEncoderShadowSetPSO(&bshadow, pso);
            enc->setVertexBytes(&params, sizeof(params), 0u);
            enc->setFragmentTexture(src, 0u);
            enc->setViewport(MTL::Viewport{0.0, 0.0, static_cast<double>(mw), static_cast<double>(mh), 0.0, 1.0});
            mglEncoderShadowDrawPrimitives(&bshadow, 4u /* TriangleStrip */, 0u, 4u, 1u, 0u);
            enc->endEncoding();
        }
        return resolved;
    }

    if (is_emul_ms && src->textureType() == MTL::TextureType2DArray) {
        if (kind != 0u) {
            MTL::BlitCommandEncoder* benc = cb->blitCommandEncoder();
            if (benc) {
                benc->copyFromTexture(src, slice, level,
                                      MTL::Origin::Make(0u, 0u, 0u),
                                      MTL::Size::Make(mw, mh, 1u),
                                      resolved, 0u, 0u, MTL::Origin::Make(0u, 0u, 0u));
                benc->endEncoding();
            }
            return resolved;
        }
        MTL::RenderPipelineState* pso = engGetBlitPSO(
            device, 6u /* emul_ms_resolve */, fmt,
            MTL::PixelFormatInvalid, MTL::PixelFormatInvalid);
        if (!pso) { engScratchTexturePool().recycle(resolved); return nullptr; }
        MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
        if (!rp) { engScratchTexturePool().recycle(resolved); return nullptr; }
        auto* ca = rp->colorAttachments()->object(0);
        ca->setTexture(resolved);
        ca->setLoadAction(MTL::LoadActionDontCare);
        ca->setStoreAction(MTL::StoreActionStore);
        MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
        rp->release();
        if (enc) {
            EngineScaledBlitParams vparams{};
            vparams.uvRect[0] = 0.0f; vparams.uvRect[1] = 0.0f;
            vparams.uvRect[2] = 1.0f; vparams.uvRect[3] = 1.0f;
            struct { uint32_t sampleCount, baseSlice, p0, p1; } fparams = {
                emul_samples > 1u ? emul_samples : 1u, slice, 0u, 0u
            };
            MGLEncoderShadow bshadow{};
            mglEncoderShadowReset(&bshadow, enc);
            mglEncoderShadowSetPSO(&bshadow, pso);
            enc->setVertexBytes(&vparams, sizeof(vparams), 0u);
            enc->setFragmentBytes(&fparams, sizeof(fparams), 0u);
            enc->setFragmentTexture(src, 0u);
            enc->setViewport(MTL::Viewport{0.0, 0.0, static_cast<double>(mw), static_cast<double>(mh), 0.0, 1.0});
            mglEncoderShadowDrawPrimitives(&bshadow, 4u /* TriangleStrip */, 0u, 4u, 1u, 0u);
            enc->endEncoding();
        }
        return resolved;
    }

    engScratchTexturePool().recycle(resolved);
    return nullptr;
}

void engBlitFramebufferCB(void* user,
                         void* mtl_cb,
                         const void* src_tex_mtl,
                         const void* dst_tex_mtl,
                         const MGLPayloadBlit* blit) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!r || !r->device || !cb || !blit) return;
    EngineAutoreleaseScope arp;

    MGLResourceTable* res_tbl = r->runtime ? mglRuntimeResources(r->runtime) : nullptr;
    auto lookupTex = [&](MGLResourceId id) -> MTL::Texture* {
        if (!res_tbl || id == MGL_RESOURCE_ID_INVALID) return nullptr;
        void* obj = mglResourceTableGetObject(res_tbl, id);
        return obj ? static_cast<MTL::Texture*>(obj) : nullptr;
    };

    const bool src_is_default =
        ((blit->flags & MGL_BLIT_FLAG_SRC_DEFAULT) != 0u) ||
        ((blit->mask & (1u << 24)) != 0u);
    const bool dst_is_default =
        ((blit->flags & MGL_BLIT_FLAG_DST_DEFAULT) != 0u) ||
        ((blit->mask & (1u << 25)) != 0u);

    MTL::Texture* def_c = nullptr;
    MTL::Texture* def_d = nullptr;
    MTL::Texture* def_s = nullptr;
    if (src_is_default || dst_is_default) {
        engDefaultFBState().snapshot(def_c, def_d, def_s);
    }

    /* ---- 1. Color Blit (with broadcast to up to 8 draw buffers) ---- */
    if ((blit->mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) != 0u) {
        MTL::Texture* c_src = lookupTex(blit->color_src.tex_id);
        if (!c_src && src_tex_mtl) {
            c_src = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(src_tex_mtl));
        }
        if (!c_src && src_is_default) c_src = def_c;

        uint32_t dst_count = blit->color_dst_count;
        MGLBlitSubres fallback_dst{};
        const MGLBlitSubres* dst_list = blit->color_dst;
        if (dst_count == 0u && (dst_tex_mtl || dst_is_default)) {
            fallback_dst.tex_id = MGL_RESOURCE_ID_INVALID;
            dst_list = &fallback_dst;
            dst_count = 1u;
        }
        if (dst_count > 8u) dst_count = 8u;

        if (c_src && dst_count > 0u) {
            const uint32_t src_level = blit->color_src.level;
            const uint32_t src_slice = blit->color_src.slice;
            const uint32_t src_dp = blit->color_src.depth_plane;
            const bool src_emul_ms =
                ((blit->flags & MGL_BLIT_FLAG_SRC_EMUL_MS) != 0u) &&
                (c_src->textureType() == MTL::TextureType2DArray) &&
                (blit->color_src.samples > 1u);
            const bool src_native_ms = c_src->sampleCount() > 1u;
            const bool src_is_ms = src_native_ms || src_emul_ms;

            MTL::Texture* cached_resolved = nullptr;

            for (uint32_t di = 0u; di < dst_count; ++di) {
                const MGLBlitSubres dsub = dst_list[di];
                MTL::Texture* c_dst = lookupTex(dsub.tex_id);
                if (!c_dst && di == 0u && dst_tex_mtl) {
                    c_dst = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(dst_tex_mtl));
                }
                if (!c_dst && dst_is_default) c_dst = def_c;
                if (!c_dst) continue;

                const bool dst_emul_ms =
                    ((blit->flags & MGL_BLIT_FLAG_DST_EMUL_MS) != 0u) &&
                    (c_dst->textureType() == MTL::TextureType2DArray) &&
                    (dsub.samples > 1u);
                const bool dst_native_ms = c_dst->sampleCount() > 1u;
                const bool dst_is_ms = dst_native_ms || dst_emul_ms;

                const uint32_t src_w = static_cast<uint32_t>(c_src->width() >> src_level)
                                           ? static_cast<uint32_t>(c_src->width() >> src_level)
                                           : 1u;
                const uint32_t src_h = static_cast<uint32_t>(c_src->height() >> src_level)
                                           ? static_cast<uint32_t>(c_src->height() >> src_level)
                                           : 1u;
                const uint32_t dst_w = static_cast<uint32_t>(c_dst->width() >> dsub.level)
                                           ? static_cast<uint32_t>(c_dst->width() >> dsub.level)
                                           : 1u;
                const uint32_t dst_h = static_cast<uint32_t>(c_dst->height() >> dsub.level)
                                           ? static_cast<uint32_t>(c_dst->height() >> dsub.level)
                                           : 1u;

                MGLBlitAxis axis_x = {
                    static_cast<double>(blit->src_x0), static_cast<double>(blit->src_x1),
                    static_cast<double>(blit->dst_x0), static_cast<double>(blit->dst_x1)
                };
                MGLBlitAxis axis_y = {
                    static_cast<double>(blit->src_y0), static_cast<double>(blit->src_y1),
                    static_cast<double>(blit->dst_y0), static_cast<double>(blit->dst_y1)
                };
                if (!mglClipBlitAxis(&axis_x, static_cast<double>(src_w), static_cast<double>(dst_w)) ||
                    !mglClipBlitAxis(&axis_y, static_cast<double>(src_h), static_cast<double>(dst_h))) {
                    continue;
                }

                if (src_is_ms && dst_is_ms) {
                    MGLRenderBlitFramebufferPlan plan{};
                    if (mglRenderBlitFramebufferPlan(
                            axis_x.src0, axis_x.src1, axis_y.src0, axis_y.src1,
                            axis_x.dst0, axis_x.dst1, axis_y.dst0, axis_y.dst1,
                            src_w, src_h, dst_w, dst_h, 0, 0, 0, &plan) == 0) {
                        mglRenderBlitPlanApplyStorageOrder(
                            &plan, src_is_default ? 0 : 1, dst_is_default ? 0 : 1);
                        if (!plan.needs_scaled_blit &&
                            c_src->pixelFormat() == c_dst->pixelFormat() &&
                            plan.copy_w > 0 && plan.copy_h > 0) {
                            int64_t dx0 = plan.copy_dst_x;
                            int64_t dy0 = plan.dst_metal_y;
                            int64_t dx1 = dx0 + plan.copy_w;
                            int64_t dy1 = dy0 + plan.copy_h;
                            if (engIntersectBlitScissor(dx0, dy0, dx1, dy1, dst_w, dst_h, blit)) {
                                const int64_t sx0 = plan.copy_src_x + (dx0 - plan.copy_dst_x);
                                const int64_t sy0 = plan.src_metal_y + (dy0 - plan.dst_metal_y);
                                const uint32_t planes = (src_emul_ms && dst_emul_ms)
                                                            ? blit->color_src.samples
                                                            : 1u;
                                MTL::BlitCommandEncoder* benc = cb->blitCommandEncoder();
                                if (benc) {
                                    if (engEncoderLabelsEnabled()) {
                                        benc->setLabel(NS::String::string("MGL BlitFB copy", NS::UTF8StringEncoding));
                                    }
                                    for (uint32_t p = 0u; p < planes; ++p) {
                                        benc->copyFromTexture(
                                            c_src, src_slice + p, src_level,
                                            MTL::Origin::Make(sx0, sy0, src_dp),
                                            MTL::Size::Make(dx1 - dx0, dy1 - dy0, 1u),
                                            c_dst, dsub.slice + p, dsub.level,
                                            MTL::Origin::Make(dx0, dy0, dsub.depth_plane));
                                    }
                                    benc->endEncoding();
                                }
                            }
                        }
                    }
                    continue;
                }

                MTL::Texture* eff_src = c_src;
                uint32_t eff_level = src_level;
                uint32_t eff_slice = src_slice;
                uint32_t eff_dp = src_dp;
                if (src_is_ms && !dst_is_ms) {
                    if (!cached_resolved) {
                        cached_resolved = engResolveColorMSATo2D(
                            r->device, cb, c_src, src_level, src_slice,
                            blit->color_src.samples, src_emul_ms);
                    }
                    if (!cached_resolved) continue;
                    eff_src = cached_resolved;
                    eff_level = 0u;
                    eff_slice = 0u;
                    eff_dp = 0u;
                }

                const bool same_subres =
                    (eff_src == c_dst && eff_level == dsub.level &&
                     eff_slice == dsub.slice && eff_dp == dsub.depth_plane);
                const int needs_fmt_or_opaque =
                    (eff_src->pixelFormat() != c_dst->pixelFormat() ||
                     eff_src->sampleCount() != c_dst->sampleCount() ||
                     dst_is_default || same_subres) ? 1 : 0;

                MGLRenderBlitFramebufferPlan plan{};
                if (mglRenderBlitFramebufferPlan(
                        axis_x.src0, axis_x.src1, axis_y.src0, axis_y.src1,
                        axis_x.dst0, axis_x.dst1, axis_y.dst0, axis_y.dst1,
                        src_w, src_h, dst_w, dst_h,
                        needs_fmt_or_opaque, 0, 0, &plan) != 0) {
                    continue;
                }
                const int src_gl_order = src_is_default ? 0 : 1;
                const int dst_gl_order = dst_is_default ? 0 : 1;
                mglRenderBlitPlanApplyStorageOrder(&plan, src_gl_order, dst_gl_order);

                if (!plan.needs_scaled_blit && !dst_is_default && !same_subres &&
                    !eff_src->isFramebufferOnly() && !c_dst->isFramebufferOnly() &&
                    eff_src->pixelFormat() == c_dst->pixelFormat() &&
                    eff_src->sampleCount() == c_dst->sampleCount() &&
                    plan.copy_w > 0 && plan.copy_h > 0) {
                    int64_t dx0 = plan.copy_dst_x;
                    int64_t dy0 = plan.dst_metal_y;
                    int64_t dx1 = dx0 + plan.copy_w;
                    int64_t dy1 = dy0 + plan.copy_h;
                    if (engIntersectBlitScissor(dx0, dy0, dx1, dy1, dst_w, dst_h, blit)) {
                        const int64_t sx0 = plan.copy_src_x + (dx0 - plan.copy_dst_x);
                        const int64_t sy0 = plan.src_metal_y + (dy0 - plan.dst_metal_y);
                        MTL::BlitCommandEncoder* benc = cb->blitCommandEncoder();
                        if (benc) {
                            if (engEncoderLabelsEnabled()) {
                                benc->setLabel(NS::String::string("MGL BlitFB copy", NS::UTF8StringEncoding));
                            }
                            benc->copyFromTexture(
                                eff_src, eff_slice, eff_level,
                                MTL::Origin::Make(sx0, sy0, eff_dp),
                                MTL::Size::Make(dx1 - dx0, dy1 - dy0, 1u),
                                c_dst, dsub.slice, dsub.level,
                                MTL::Origin::Make(dx0, dy0, dsub.depth_plane));
                            benc->endEncoding();
                        }
                    }
                    continue;
                }

                bool src_2d_scratch = false;
                MTL::Texture* src_2d = engMake2DReadView(
                    r->device, cb, eff_src, eff_level, eff_slice, eff_dp, same_subres, &src_2d_scratch);
                if (!src_2d) continue;

                const uint8_t dst_kind = engPixelFormatColorKind(c_dst->pixelFormat());
                const uint8_t src_kind = engPixelFormatColorKind(src_2d->pixelFormat());
                const uint8_t blit_mode = (dst_kind == 1u && src_kind == 1u) ? 1u
                                        : (dst_kind == 2u && src_kind == 2u) ? 2u
                                                                             : 0u;
                const double src_span_x = plan.src_max_x - plan.src_min_x;
                const double src_span_y = plan.src_max_y - plan.src_min_y;
                const bool fast_half_read =
                    (blit_mode == 0u) &&
                    engIsFastHalfBlitFormat(src_2d->pixelFormat()) &&
                    engIsFastHalfBlitFormat(c_dst->pixelFormat()) &&
                    (plan.dst_w > 0.0) && (plan.dst_h > 0.0) &&
                    (src_span_x == plan.dst_w) && (src_span_y == plan.dst_h) &&
                    (std::floor(plan.src_min_x) == plan.src_min_x) &&
                    (std::floor(plan.src_max_x) == plan.src_max_x) &&
                    (std::floor(plan.src_min_y) == plan.src_min_y) &&
                    (std::floor(plan.src_max_y) == plan.src_max_y) &&
                    (std::floor(plan.dst_min_x) == plan.dst_min_x) &&
                    (std::floor(plan.scaled_dst_metal_y) == plan.scaled_dst_metal_y) &&
                    (std::floor(plan.dst_w) == plan.dst_w) &&
                    (std::floor(plan.dst_h) == plan.dst_h);
                const uint8_t pso_mode = fast_half_read
                    ? (dst_is_default ? 9u : 8u)
                    : blit_mode;
                MTL::RenderPipelineState* pso = engGetBlitPSO(
                    r->device, pso_mode, c_dst->pixelFormat(),
                    MTL::PixelFormatInvalid, MTL::PixelFormatInvalid);
                const bool nearest = (blit->filter != 0x2601u /* GL_LINEAR */) || (blit_mode != 0u);
                MTL::SamplerState* smp = fast_half_read
                    ? nullptr
                    : engGetScaledBlitSampler(r->device, nearest);
                if (pso && (fast_half_read || smp)) {
                    double uv_src_min_y = plan.src_min_y;
                    double uv_src_max_y = plan.src_max_y;
                    int uv_src_y_forward = plan.src_y_forward ? 1 : 0;
                    int uv_dst_y_forward = plan.dst_y_forward ? 1 : 0;
                    if (src_gl_order) {
                        uv_src_min_y = static_cast<double>(src_h) - plan.src_max_y;
                        uv_src_max_y = static_cast<double>(src_h) - plan.src_min_y;
                        uv_src_y_forward = !uv_src_y_forward;
                    }
                    if (dst_gl_order) {
                        uv_dst_y_forward = !uv_dst_y_forward;
                    }
                    MGLRenderScaledBlitUVs uvs{};
                    mglRenderScaledBlitUVs(
                        src_w, src_h,
                        plan.src_min_x, plan.src_max_x,
                        uv_src_min_y, uv_src_max_y,
                        plan.src_x_forward ? 1 : 0, uv_src_y_forward,
                        plan.dst_x_forward ? 1 : 0, uv_dst_y_forward, &uvs);
                    EngineScaledBlitParams params{};
                    params.uvRect[0] = uvs.uv_left;
                    params.uvRect[1] = uvs.uv_top;
                    params.uvRect[2] = uvs.uv_right;
                    params.uvRect[3] = uvs.uv_bottom;
                    params.forceOpaqueAlpha = dst_is_default ? 1.0f : 0.0f;

                    EngineBlitReadParams rd_params{};
                    if (fast_half_read) {
                        rd_params.dstOrigin[0] = static_cast<int32_t>(plan.dst_min_x);
                        rd_params.dstOrigin[1] = static_cast<int32_t>(plan.scaled_dst_metal_y);
                        rd_params.srcMax[0] = static_cast<int32_t>(src_w) - 1;
                        rd_params.srcMax[1] = static_cast<int32_t>(src_h) - 1;
                        if (uvs.uv_left <= uvs.uv_right) {
                            rd_params.srcOrigin[0] = static_cast<int32_t>(std::llround(uvs.uv_left * src_w));
                            rd_params.srcStep[0] = 1;
                        } else {
                            rd_params.srcOrigin[0] = static_cast<int32_t>(std::llround(uvs.uv_left * src_w)) - 1;
                            rd_params.srcStep[0] = -1;
                        }
                        if (uvs.uv_top <= uvs.uv_bottom) {
                            rd_params.srcOrigin[1] = static_cast<int32_t>(std::llround(uvs.uv_top * src_h));
                            rd_params.srcStep[1] = 1;
                        } else {
                            rd_params.srcOrigin[1] = static_cast<int32_t>(std::llround(uvs.uv_top * src_h)) - 1;
                            rd_params.srcStep[1] = -1;
                        }
                    }

                    MGLRenderBlitScissorRect srect{};
                    mglRenderBlitScissorRect(
                        plan.dst_min_x, plan.dst_max_x,
                        plan.scaled_dst_metal_y, plan.dst_h,
                        dst_w, dst_h, &srect);
                    int64_t sx0 = srect.x0, sy0 = srect.y0;
                    int64_t sx1 = srect.x1, sy1 = srect.y1;
                    if (engIntersectBlitScissor(sx0, sy0, sx1, sy1, dst_w, dst_h, blit)) {
                        const bool full_dst =
                            (sx0 == 0 && sy0 == 0 &&
                             static_cast<uint32_t>(sx1) == dst_w &&
                             static_cast<uint32_t>(sy1) == dst_h);
                        MTL::RenderPassDescriptor* rp =
                            MTL::RenderPassDescriptor::alloc()->init();
                        if (rp) {
                            auto* ca = rp->colorAttachments()->object(0);
                            engSetAttachmentTexture(ca, c_dst, dsub.level,
                                                   c_dst->textureType() == MTL::TextureType3D
                                                       ? dsub.depth_plane
                                                       : dsub.slice);
                            ca->setLoadAction(full_dst ? MTL::LoadActionDontCare
                                                       : MTL::LoadActionLoad);
                            ca->setStoreAction(MTL::StoreActionStore);
                            MTL::RenderCommandEncoder* renc = cb->renderCommandEncoder(rp);
                            rp->release();
                            if (renc) {
                                if (engEncoderLabelsEnabled()) {
                                    char lbl[64];
                                    std::snprintf(lbl, sizeof(lbl), "MGL BlitFB %ux%u%s",
                                                  dst_w, dst_h,
                                                  dst_is_default ? " toDefault" : "");
                                    renc->setLabel(NS::String::string(lbl, NS::UTF8StringEncoding));
                                }
                                MGLEncoderShadow bshadow{};
                                mglEncoderShadowReset(&bshadow, renc);
                                mglEncoderShadowSetPSO(&bshadow, pso);
                                if (fast_half_read) {
                                    renc->setFragmentBytes(&rd_params, sizeof(rd_params), 0u);
                                    renc->setFragmentTexture(src_2d, 0u);
                                } else {
                                    renc->setVertexBytes(&params, sizeof(params), 0u);
                                    if (blit_mode == 0u) {
                                        renc->setFragmentBytes(&params, sizeof(params), 0u);
                                        renc->setFragmentSamplerState(smp, 0u);
                                    }
                                    renc->setFragmentTexture(src_2d, 0u);
                                }
                                renc->setViewport(MTL::Viewport{
                                    plan.dst_min_x,
                                    plan.scaled_dst_metal_y,
                                    plan.dst_w,
                                    plan.dst_h,
                                    0.0, 1.0
                                });
                                renc->setScissorRect(MTL::ScissorRect{
                                    static_cast<NS::UInteger>(sx0),
                                    static_cast<NS::UInteger>(sy0),
                                    static_cast<NS::UInteger>(sx1 - sx0),
                                    static_cast<NS::UInteger>(sy1 - sy0)
                                });
                                if (fast_half_read) {
                                    mglEncoderShadowDrawPrimitives(
                                        &bshadow, 3u /* MTLPrimitiveTypeTriangle */,
                                        0u, 3u, 1u, 0u);
                                } else {
                                    mglEncoderShadowDrawPrimitives(
                                        &bshadow, 4u /* MTLPrimitiveTypeTriangleStrip */,
                                        0u, 4u, 1u, 0u);
                                }
                                renc->endEncoding();
                            }
                        }
                    }
                }
                if (src_2d_scratch) engScratchTexturePool().recycle(src_2d);
                else src_2d->release();
            }

            if (cached_resolved) engScratchTexturePool().recycle(cached_resolved);
        }
    }

    /* ---- 2. Depth & Stencil Blit ---- */
    const bool want_d = (blit->mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) != 0u;
    const bool want_s = (blit->mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) != 0u;
    if (want_d || want_s) {
        MTL::Texture* d_src = want_d ? (lookupTex(blit->depth_src.tex_id)
                                            ? lookupTex(blit->depth_src.tex_id)
                                            : (src_is_default ? def_d : nullptr))
                                     : nullptr;
        MTL::Texture* d_dst = want_d ? (lookupTex(blit->depth_dst.tex_id)
                                            ? lookupTex(blit->depth_dst.tex_id)
                                            : (dst_is_default ? def_d : nullptr))
                                     : nullptr;
        MTL::Texture* s_src = want_s ? (lookupTex(blit->stencil_src.tex_id)
                                            ? lookupTex(blit->stencil_src.tex_id)
                                            : (src_is_default ? def_s : nullptr))
                                     : nullptr;
        MTL::Texture* s_dst = want_s ? (lookupTex(blit->stencil_dst.tex_id)
                                            ? lookupTex(blit->stencil_dst.tex_id)
                                            : (dst_is_default ? def_s : nullptr))
                                     : nullptr;

        bool d_done = !(d_src && d_dst);
        bool s_done = !(s_src && s_dst);

        auto blitDSPair = [&](MTL::Texture* src, const MGLBlitSubres& ssub,
                              MTL::Texture* dst, const MGLBlitSubres& dsub,
                              bool do_depth, bool do_stencil) {
            if (!src || !dst) return;
            const uint32_t src_w = static_cast<uint32_t>(src->width() >> ssub.level)
                                       ? static_cast<uint32_t>(src->width() >> ssub.level)
                                       : 1u;
            const uint32_t src_h = static_cast<uint32_t>(src->height() >> ssub.level)
                                       ? static_cast<uint32_t>(src->height() >> ssub.level)
                                       : 1u;
            const uint32_t dst_w = static_cast<uint32_t>(dst->width() >> dsub.level)
                                       ? static_cast<uint32_t>(dst->width() >> dsub.level)
                                       : 1u;
            const uint32_t dst_h = static_cast<uint32_t>(dst->height() >> dsub.level)
                                       ? static_cast<uint32_t>(dst->height() >> dsub.level)
                                       : 1u;

            MTL::Texture* eff_src = src;
            uint32_t eff_level = ssub.level;
            uint32_t eff_slice = ssub.slice;
            uint32_t eff_dp = ssub.depth_plane;
            MTL::Texture* tmp_resolved = nullptr;

            if (src->sampleCount() > 1u && dst->sampleCount() <= 1u) {
                const bool full_same =
                    !src_is_default && !dst_is_default &&
                    (blit->flags & MGL_BLIT_FLAG_SCISSORED) == 0u &&
                    src->pixelFormat() == dst->pixelFormat() &&
                    blit->src_x0 == 0 && blit->src_y0 == 0 &&
                    blit->src_x1 == static_cast<int32_t>(src_w) &&
                    blit->src_y1 == static_cast<int32_t>(src_h) &&
                    blit->dst_x0 == 0 && blit->dst_y0 == 0 &&
                    blit->dst_x1 == static_cast<int32_t>(dst_w) &&
                    blit->dst_y1 == static_cast<int32_t>(dst_h) &&
                    src_w == dst_w && src_h == dst_h;
                MTL::Texture* target_res = dst;
                uint32_t res_level = dsub.level;
                uint32_t res_slice = dsub.slice;
                if (!full_same) {
                    tmp_resolved = engScratchTexturePool().acquire(
                        r->device,
                        MTL::TextureType2D,
                        src->pixelFormat(),
                        src_w, src_h, 1u, 1u,
                        MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
                    if (!tmp_resolved) return;
                    target_res = tmp_resolved;
                    res_level = 0u;
                    res_slice = 0u;
                }
                MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
                if (rp) {
                    if (do_depth) {
                        auto* da = rp->depthAttachment();
                        da->setTexture(src);
                        da->setLevel(ssub.level);
                        da->setSlice(ssub.slice);
                        da->setLoadAction(MTL::LoadActionLoad);
                        da->setStoreAction(MTL::StoreActionMultisampleResolve);
                        da->setResolveTexture(target_res);
                        da->setResolveLevel(res_level);
                        da->setResolveSlice(res_slice);
                        da->setDepthResolveFilter(MTL::MultisampleDepthResolveFilterSample0);
                    }
                    if (do_stencil) {
                        auto* sa = rp->stencilAttachment();
                        sa->setTexture(src);
                        sa->setLevel(ssub.level);
                        sa->setSlice(ssub.slice);
                        sa->setLoadAction(MTL::LoadActionLoad);
                        sa->setStoreAction(MTL::StoreActionMultisampleResolve);
                        sa->setResolveTexture(target_res);
                        sa->setResolveLevel(res_level);
                        sa->setResolveSlice(res_slice);
                        sa->setStencilResolveFilter(MTL::MultisampleStencilResolveFilterSample0);
                    }
                    MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
                    rp->release();
                    if (enc) {
                        if (engEncoderLabelsEnabled()) {
                            enc->setLabel(NS::String::string("MGL BlitFB ds", NS::UTF8StringEncoding));
                        }
                        enc->endEncoding();
                    }
                }
                if (full_same) return;
                eff_src = tmp_resolved;
                eff_level = 0u;
                eff_slice = 0u;
                eff_dp = 0u;
            }

            MGLBlitAxis axis_x = {
                static_cast<double>(blit->src_x0), static_cast<double>(blit->src_x1),
                static_cast<double>(blit->dst_x0), static_cast<double>(blit->dst_x1)
            };
            MGLBlitAxis axis_y = {
                static_cast<double>(blit->src_y0), static_cast<double>(blit->src_y1),
                static_cast<double>(blit->dst_y0), static_cast<double>(blit->dst_y1)
            };
            if (!mglClipBlitAxis(&axis_x, static_cast<double>(src_w), static_cast<double>(dst_w)) ||
                !mglClipBlitAxis(&axis_y, static_cast<double>(src_h), static_cast<double>(dst_h))) {
                if (tmp_resolved) engScratchTexturePool().recycle(tmp_resolved);
                return;
            }

            const bool same_subres =
                (eff_src == dst && eff_level == dsub.level &&
                 eff_slice == dsub.slice && eff_dp == dsub.depth_plane);
            const bool partial_aspect_on_packed =
                (do_depth != do_stencil) &&
                engIsPackedDepthStencilFormat(dst->pixelFormat()) &&
                eff_src->sampleCount() <= 1u && dst->sampleCount() <= 1u;
            const int force_scaled =
                (eff_src->pixelFormat() != dst->pixelFormat() ||
                 partial_aspect_on_packed || same_subres) ? 1 : 0;

            MGLRenderBlitFramebufferPlan plan{};
            if (mglRenderBlitFramebufferPlan(
                    axis_x.src0, axis_x.src1, axis_y.src0, axis_y.src1,
                    axis_x.dst0, axis_x.dst1, axis_y.dst0, axis_y.dst1,
                    src_w, src_h, dst_w, dst_h,
                    force_scaled, 0, 0, &plan) != 0) {
                if (tmp_resolved) engScratchTexturePool().recycle(tmp_resolved);
                return;
            }
            const int src_gl_order = src_is_default ? 0 : 1;
            const int dst_gl_order = dst_is_default ? 0 : 1;
            mglRenderBlitPlanApplyStorageOrder(&plan, src_gl_order, dst_gl_order);

            if (!plan.needs_scaled_blit &&
                eff_src->pixelFormat() == dst->pixelFormat() &&
                eff_src->sampleCount() == dst->sampleCount() &&
                plan.copy_w > 0 && plan.copy_h > 0) {
                int64_t dx0 = plan.copy_dst_x;
                int64_t dy0 = plan.dst_metal_y;
                int64_t dx1 = dx0 + plan.copy_w;
                int64_t dy1 = dy0 + plan.copy_h;
                if (engIntersectBlitScissor(dx0, dy0, dx1, dy1, dst_w, dst_h, blit)) {
                    const int64_t sx0 = plan.copy_src_x + (dx0 - plan.copy_dst_x);
                    const int64_t sy0 = plan.src_metal_y + (dy0 - plan.dst_metal_y);
                    const bool emul_ms_both =
                        ((blit->flags & MGL_BLIT_FLAG_SRC_EMUL_MS) != 0u) &&
                        ((blit->flags & MGL_BLIT_FLAG_DST_EMUL_MS) != 0u) &&
                        eff_src->textureType() == MTL::TextureType2DArray &&
                        dst->textureType() == MTL::TextureType2DArray &&
                        ssub.samples > 1u && ssub.samples == dsub.samples;
                    const uint32_t planes = emul_ms_both ? ssub.samples : 1u;
                    MTL::BlitCommandEncoder* benc = cb->blitCommandEncoder();
                    if (benc) {
                        if (engEncoderLabelsEnabled()) {
                            benc->setLabel(NS::String::string("MGL BlitFB copy", NS::UTF8StringEncoding));
                        }
                        for (uint32_t p = 0u; p < planes; ++p) {
                            benc->copyFromTexture(
                                eff_src, eff_slice + p, eff_level,
                                MTL::Origin::Make(sx0, sy0, eff_dp),
                                MTL::Size::Make(dx1 - dx0, dy1 - dy0, 1u),
                                dst, dsub.slice + p, dsub.level,
                                MTL::Origin::Make(dx0, dy0, dsub.depth_plane));
                        }
                        benc->endEncoding();
                    }
                }
                if (tmp_resolved) engScratchTexturePool().recycle(tmp_resolved);
                return;
            }

            if ((do_depth || do_stencil) && eff_src->sampleCount() <= 1u && dst->sampleCount() <= 1u) {
                bool src_2d_scratch = false;
                MTL::Texture* src_2d = engMake2DReadView(
                    r->device, cb, eff_src, eff_level, eff_slice, eff_dp, same_subres, &src_2d_scratch);
                if (src_2d) {
                    const bool packed_dst = engIsPackedDepthStencilFormat(dst->pixelFormat());
                    double uv_src_min_y = plan.src_min_y;
                    double uv_src_max_y = plan.src_max_y;
                    int uv_src_y_forward = plan.src_y_forward ? 1 : 0;
                    int uv_dst_y_forward = plan.dst_y_forward ? 1 : 0;
                    if (src_gl_order) {
                        uv_src_min_y = static_cast<double>(src_h) - plan.src_max_y;
                        uv_src_max_y = static_cast<double>(src_h) - plan.src_min_y;
                        uv_src_y_forward = !uv_src_y_forward;
                    }
                    if (dst_gl_order) {
                        uv_dst_y_forward = !uv_dst_y_forward;
                    }
                    MGLRenderScaledBlitUVs uvs{};
                    mglRenderScaledBlitUVs(
                        src_w, src_h,
                        plan.src_min_x, plan.src_max_x,
                        uv_src_min_y, uv_src_max_y,
                        plan.src_x_forward ? 1 : 0, uv_src_y_forward,
                        plan.dst_x_forward ? 1 : 0, uv_dst_y_forward, &uvs);
                    EngineScaledBlitParams params{};
                    params.uvRect[0] = uvs.uv_left;
                    params.uvRect[1] = uvs.uv_top;
                    params.uvRect[2] = uvs.uv_right;
                    params.uvRect[3] = uvs.uv_bottom;
                    MGLRenderBlitScissorRect srect{};
                    mglRenderBlitScissorRect(
                        plan.dst_min_x, plan.dst_max_x,
                        plan.scaled_dst_metal_y, plan.dst_h,
                        dst_w, dst_h, &srect);
                    int64_t sx0 = srect.x0, sy0 = srect.y0;
                    int64_t sx1 = srect.x1, sy1 = srect.y1;
                    if (engIntersectBlitScissor(sx0, sy0, sx1, sy1, dst_w, dst_h, blit)) {
                        const bool full_dst =
                            (sx0 == 0 && sy0 == 0 &&
                             static_cast<uint32_t>(sx1) == dst_w &&
                             static_cast<uint32_t>(sy1) == dst_h);
                        if (do_depth) {
                            MTL::RenderPipelineState* pso = engGetBlitPSO(
                                r->device, 5u /* depth */, MTL::PixelFormatInvalid,
                                dst->pixelFormat(),
                                packed_dst ? dst->pixelFormat() : MTL::PixelFormatInvalid);
                            MTL::DepthStencilState* dss = engGetClearDSS(r->device, true, false, 0u);
                            MTL::SamplerState* smp = engGetScaledBlitSampler(r->device, true);
                            if (pso && dss && smp) {
                                MTL::RenderPassDescriptor* rp =
                                    MTL::RenderPassDescriptor::alloc()->init();
                                if (rp) {
                                    auto* da = rp->depthAttachment();
                                    engSetAttachmentTexture(da, dst, dsub.level, dsub.slice);
                                    da->setLoadAction(full_dst ? MTL::LoadActionDontCare
                                                               : MTL::LoadActionLoad);
                                    da->setStoreAction(MTL::StoreActionStore);
                                    if (packed_dst) {
                                        auto* sa = rp->stencilAttachment();
                                        engSetAttachmentTexture(sa, dst, dsub.level, dsub.slice);
                                        sa->setLoadAction(MTL::LoadActionLoad);
                                        sa->setStoreAction(MTL::StoreActionStore);
                                    }
                                    MTL::RenderCommandEncoder* renc = cb->renderCommandEncoder(rp);
                                    rp->release();
                                    if (renc) {
                                        if (engEncoderLabelsEnabled()) {
                                            renc->setLabel(NS::String::string("MGL BlitFB ds", NS::UTF8StringEncoding));
                                        }
                                        MGLEncoderShadow bshadow{};
                                        mglEncoderShadowReset(&bshadow, renc);
                                        mglEncoderShadowSetPSO(&bshadow, pso);
                                        renc->setDepthStencilState(dss);
                                        renc->setVertexBytes(&params, sizeof(params), 0u);
                                        renc->setFragmentTexture(src_2d, 0u);
                                        renc->setFragmentSamplerState(smp, 0u);
                                        renc->setViewport(MTL::Viewport{
                                            plan.dst_min_x, plan.scaled_dst_metal_y,
                                            plan.dst_w, plan.dst_h, 0.0, 1.0});
                                        renc->setScissorRect(MTL::ScissorRect{
                                            static_cast<NS::UInteger>(sx0),
                                            static_cast<NS::UInteger>(sy0),
                                            static_cast<NS::UInteger>(sx1 - sx0),
                                            static_cast<NS::UInteger>(sy1 - sy0)});
                                        mglEncoderShadowDrawPrimitives(
                                            &bshadow, 4u /* TriangleStrip */, 0u, 4u, 1u, 0u);
                                        renc->endEncoding();
                                    }
                                }
                            }
                        }
                        if (do_stencil) {
                            MTL::Texture* stencil_view = nullptr;
                            MTL::Texture* stencil_scratch = nullptr;
                            const MTL::PixelFormat sfmt = src_2d->pixelFormat();
                            if (sfmt == MTL::PixelFormatDepth32Float_Stencil8 ||
                                sfmt == MTL::PixelFormatDepth24Unorm_Stencil8) {
                                MTL::Texture* view_src = src_2d;
                                if ((src_2d->usage() & MTL::TextureUsagePixelFormatView) == 0u) {
                                    stencil_scratch = engScratchTexturePool().acquire(
                                        r->device, MTL::TextureType2D, sfmt,
                                        static_cast<uint32_t>(src_2d->width()),
                                        static_cast<uint32_t>(src_2d->height()),
                                        1u, 1u,
                                        MTL::TextureUsageShaderRead | MTL::TextureUsagePixelFormatView);
                                    if (stencil_scratch) {
                                        MTL::BlitCommandEncoder* benc = cb->blitCommandEncoder();
                                        if (benc) {
                                            benc->copyFromTexture(
                                                src_2d, 0u, 0u, MTL::Origin::Make(0u, 0u, 0u),
                                                MTL::Size::Make(src_2d->width(), src_2d->height(), 1u),
                                                stencil_scratch, 0u, 0u, MTL::Origin::Make(0u, 0u, 0u));
                                            benc->endEncoding();
                                        }
                                        view_src = stencil_scratch;
                                    }
                                }
                                if (view_src != src_2d ||
                                    (src_2d->usage() & MTL::TextureUsagePixelFormatView) != 0u) {
                                    stencil_view = view_src->newTextureView(
                                        sfmt == MTL::PixelFormatDepth32Float_Stencil8
                                            ? MTL::PixelFormatX32_Stencil8
                                            : MTL::PixelFormatX24_Stencil8);
                                }
                            } else if (sfmt == MTL::PixelFormatStencil8) {
                                src_2d->retain();
                                stencil_view = src_2d;
                            }
                            if (stencil_view) {
                                MTL::RenderPipelineState* pso = engGetBlitPSO(
                                    r->device, 7u /* stencil */, MTL::PixelFormatInvalid,
                                    packed_dst ? dst->pixelFormat() : MTL::PixelFormatInvalid,
                                    dst->pixelFormat());
                                MTL::DepthStencilState* dss = engGetClearDSS(r->device, false, true, 0xFFu);
                                if (pso && dss) {
                                    MTL::RenderPassDescriptor* rp =
                                        MTL::RenderPassDescriptor::alloc()->init();
                                    if (rp) {
                                        if (packed_dst) {
                                            auto* da = rp->depthAttachment();
                                            engSetAttachmentTexture(da, dst, dsub.level, dsub.slice);
                                            da->setLoadAction(MTL::LoadActionLoad);
                                            da->setStoreAction(MTL::StoreActionStore);
                                        }
                                        auto* sa = rp->stencilAttachment();
                                        engSetAttachmentTexture(sa, dst, dsub.level, dsub.slice);
                                        sa->setLoadAction(full_dst ? MTL::LoadActionDontCare
                                                                   : MTL::LoadActionLoad);
                                        sa->setStoreAction(MTL::StoreActionStore);
                                        MTL::RenderCommandEncoder* renc = cb->renderCommandEncoder(rp);
                                        rp->release();
                                        if (renc) {
                                            MGLEncoderShadow bshadow{};
                                            mglEncoderShadowReset(&bshadow, renc);
                                            mglEncoderShadowSetPSO(&bshadow, pso);
                                            renc->setDepthStencilState(dss);
                                            renc->setVertexBytes(&params, sizeof(params), 0u);
                                            renc->setFragmentTexture(stencil_view, 0u);
                                            renc->setViewport(MTL::Viewport{
                                                plan.dst_min_x, plan.scaled_dst_metal_y,
                                                plan.dst_w, plan.dst_h, 0.0, 1.0});
                                            renc->setScissorRect(MTL::ScissorRect{
                                                static_cast<NS::UInteger>(sx0),
                                                static_cast<NS::UInteger>(sy0),
                                                static_cast<NS::UInteger>(sx1 - sx0),
                                                static_cast<NS::UInteger>(sy1 - sy0)});
                                            mglEncoderShadowDrawPrimitives(
                                                &bshadow, 4u /* TriangleStrip */, 0u, 4u, 1u, 0u);
                                            renc->endEncoding();
                                        }
                                    }
                                }
                                stencil_view->release();
                            }
                            if (stencil_scratch) {
                                engScratchTexturePool().recycle(stencil_scratch);
                            }
                        }
                    }
                    if (src_2d_scratch) engScratchTexturePool().recycle(src_2d);
                    else src_2d->release();
                }
            }
            if (tmp_resolved) engScratchTexturePool().recycle(tmp_resolved);
        };

        if (!d_done && !s_done && d_src == s_src && d_dst == s_dst &&
            blit->depth_src.level == blit->stencil_src.level &&
            blit->depth_src.slice == blit->stencil_src.slice &&
            blit->depth_dst.level == blit->stencil_dst.level &&
            blit->depth_dst.slice == blit->stencil_dst.slice) {
            blitDSPair(d_src, blit->depth_src, d_dst, blit->depth_dst, true, true);
            d_done = true;
            s_done = true;
        }
        if (!d_done) {
            blitDSPair(d_src, blit->depth_src, d_dst, blit->depth_dst, true, false);
        }
        if (!s_done) {
            blitDSPair(s_src, blit->stencil_src, s_dst, blit->stencil_dst, false, true);
        }
    }

    if (def_c) def_c->release();
    if (def_d) def_d->release();
    if (def_s) def_s->release();
}

extern "C" void* mglRenderPassDiscardStubFragmentFunction(uint32_t value_class);
extern "C" uint32_t mglRenderMetalPixelFormatValueClass(uint32_t pixel_format);
extern "C" int mglRenderPixelFormatIsDepthOrStencil(uint32_t pixel_format);

/* AGX drops vertex image stores when rasterization is off, and Metal
 * rejects that mode unless the vertex return type is void. Keep
 * rasterization on and attach an empty discard-stub fragment function
 * while color writes stay masked off. */
static MTL::Function* engDiscardStubForFormat(MTL::PixelFormat fmt) {
    if (fmt == MTL::PixelFormatInvalid)
        fmt = MTL::PixelFormatBGRA8Unorm;
    return static_cast<MTL::Function*>(mglRenderPassDiscardStubFragmentFunction(
        mglRenderMetalPixelFormatValueClass(static_cast<uint32_t>(fmt))));
}

static void engForceNoColorWrite(MTL::RenderPipelineColorAttachmentDescriptorArray* colors) {
    if (!colors) return;
    for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i)
        colors->object(i)->setWriteMask(MTL::ColorWriteMaskNone);
}

static MTL::VertexDescriptor* engBuildVertexDescriptorForVS(
    MTL::Function* vs,
    const MGLBlockVertexInput* vtx,
    bool is_capture = false) {
    if (!vtx || vtx->enabled_attrib_mask == 0u) return nullptr;
    EngineShaderAttribKind expected_kind[MGL_ABI_MAX_VERTEX_ATTRIBS] = {};
    if (vs) {
        NS::Array* vs_attrs = vs->vertexAttributes();
        if (vs_attrs) {
            const NS::UInteger n = vs_attrs->count();
            for (NS::UInteger ai = 0u; ai < n; ++ai) {
                auto* va = static_cast<MTL::VertexAttribute*>(vs_attrs->object(ai));
                if (!va || !va->isActive()) continue;
                const NS::UInteger idx = va->attributeIndex();
                if (idx < MGL_ABI_MAX_VERTEX_ATTRIBS) {
                    expected_kind[idx] = engClassifyShaderAttribType(va->attributeType());
                }
            }
        }
    }
    MTL::VertexDescriptor* vd = MTL::VertexDescriptor::alloc()->init();
    if (!vd) return nullptr;
    constexpr uint32_t kMaxMetalVertexBuffers = 31u;
    uint16_t layout_mask = 0u;
    for (uint32_t i = 0; i < MGL_ABI_MAX_VERTEX_ATTRIBS; ++i) {
        if ((vtx->enabled_attrib_mask & (1u << i)) == 0u) continue;
        const MGLVertexAttribDesc& a = vtx->attribs[i];
        const uint32_t bidx = a.binding_index;
        if (bidx >= MGL_ABI_MAX_VERTEX_BINDINGS) continue;
        const uint32_t mslot = engMetalSlotForVertexBinding(bidx, is_capture);
        if (mslot >= kMaxMetalVertexBuffers) continue;
        auto* attr = vd->attributes()->object(i);
        const MTL::VertexFormat raw_fmt =
            glVertexFormatToMtl(a.gl_type, a.size, a.flags);
        attr->setFormat(
            engCoerceVertexFormatForShader(raw_fmt, expected_kind[i]));
        attr->setOffset(a.relative_offset);
        attr->setBufferIndex(mslot);
        layout_mask |= static_cast<uint16_t>(1u << bidx);
    }
    for (uint32_t b = 0; b < MGL_ABI_MAX_VERTEX_BINDINGS; ++b) {
        if ((layout_mask & (1u << b)) == 0u) continue;
        const uint32_t mslot = engMetalSlotForVertexBinding(b, is_capture);
        if (mslot >= kMaxMetalVertexBuffers) continue;
        const MGLVertexBindingDesc& bd = vtx->bindings[b];
        uint32_t stride = bd.stride;
        if (stride == 0u) {
            for (uint32_t ai = 0; ai < MGL_ABI_MAX_VERTEX_ATTRIBS; ++ai) {
                if ((vtx->enabled_attrib_mask & (1u << ai)) == 0u) continue;
                if (vtx->attribs[ai].binding_index != b) continue;
                const uint32_t end_off =
                    vtx->attribs[ai].relative_offset +
                    glVertexAttribTightStride(vtx->attribs[ai].gl_type, vtx->attribs[ai].size);
                if (end_off > stride) stride = end_off;
            }
            if (stride == 0u) stride = 16u;
        }
        auto* lay = vd->layouts()->object(mslot);
        lay->setStride(stride);
        if (bd.reserved == 1u) {
            lay->setStepFunction(MTL::VertexStepFunctionConstant);
            lay->setStepRate(0u);
        } else if (bd.divisor != 0u) {
            lay->setStepFunction(MTL::VertexStepFunctionPerInstance);
            lay->setStepRate(bd.divisor);
        } else {
            lay->setStepFunction(MTL::VertexStepFunctionPerVertex);
            lay->setStepRate(1u);
        }
    }
    return vd;
}

static MTL::Texture* engGetCaptureDummyRT(MTL::Device* device) {
    static std::mutex s_mu;
    static MTL::Device* s_dev = nullptr;
    static MTL::Texture* s_tex = nullptr;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev == device && s_tex) return s_tex;
    if (!device) return nullptr;
    MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(
        MTL::PixelFormatBGRA8Unorm, 1u, 1u, false);
    if (!td) return nullptr;
    td->setUsage(MTL::TextureUsageRenderTarget);
    td->setStorageMode(MTL::StorageModePrivate);
    MTL::Texture* tex = device->newTexture(td);
    if (!tex) return nullptr;
    if (s_tex) s_tex->release();
    s_dev = device;
    s_tex = tex;
    return s_tex;
}

static uint64_t engHashVertexLayout(const MGLBlockVertexInput* vtx) {
    if (!vtx) return 0ull;
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(vtx->enabled_attrib_mask);
    for (uint32_t i = 0u; i < MGL_ABI_MAX_VERTEX_ATTRIBS; ++i) {
        if ((vtx->enabled_attrib_mask & (1u << i)) == 0u) continue;
        const MGLVertexAttribDesc& a = vtx->attribs[i];
        mix((static_cast<uint64_t>(a.gl_type) << 32) |
            (static_cast<uint64_t>(a.size) << 24) |
            (static_cast<uint64_t>(a.flags) << 16) |
            (static_cast<uint64_t>(a.binding_index) << 8) | i);
        mix(a.relative_offset);
        if (a.binding_index < MGL_ABI_MAX_VERTEX_BINDINGS) {
            const MGLVertexBindingDesc& bd = vtx->bindings[a.binding_index];
            mix((static_cast<uint64_t>(bd.stride) << 32) |
                (static_cast<uint64_t>(bd.divisor) << 8) |
                (bd.reserved & 0xFFu));
        }
    }
    return h;
}

static MTL::RenderPipelineState* engResolveCapturePSO(
    MTL::Device* device,
    MTL::Function* vs_fn,
    uint64_t prog_key,
    const MGLBlockVertexInput* vtx,
    uint32_t variant_kind) {
    if (!device || !vs_fn) return nullptr;
    const uint64_t vtx_hash = engHashVertexLayout(vtx);
    const uint64_t key =
        (prog_key * 0x9E3779B97F4A7C15ull) ^
        (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vs_fn)) * 0xD6E8FEB86659FD93ull) ^
        (vtx_hash * 0xBF58476D1CE4E5B9ull) ^
        (static_cast<uint64_t>(variant_kind) << 52) ^
        0xCA97000000000000ull;
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (MTL::RenderPipelineState* hit = cache.findExtraLocked(key)) return hit;
    }
    MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
    if (!desc) return nullptr;
    desc->setVertexFunction(vs_fn);
    MTL::Function* stub = engDiscardStubForFormat(MTL::PixelFormatBGRA8Unorm);
    if (stub) desc->setFragmentFunction(stub);
    desc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
    desc->colorAttachments()->object(0)->setWriteMask(MTL::ColorWriteMaskNone);
    desc->setRasterSampleCount(1u);
    if (MTL::VertexDescriptor* vd = engBuildVertexDescriptorForVS(vs_fn, vtx, true)) {
        desc->setVertexDescriptor(vd);
        vd->release();
    }
    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso =
        engBinaryArchiveCache().createRenderPSO(device, desc, true, &err);
    desc->release();
    if (!pso) return nullptr;
    {
        const uint64_t retire_after = g_last_committed_tl.load(std::memory_order_acquire) + 2u;
        std::lock_guard<std::mutex> lock(cache.mutex);
        return cache.insertExtraLocked(key, pso, prog_key, 0u, retire_after);
    }
}

static bool engPixelFormatSupportsBlend(MTL::PixelFormat pf) {
    if (pf == MTL::PixelFormatInvalid) return false;
    if (pf == MTL::PixelFormatRGB9E5Float) return false;
    const uint32_t raw = static_cast<uint32_t>(pf);
    if (mglRenderMetalPixelFormatValueClass(raw) != 0u) return false;
    if (mglRenderPixelFormatIsDepthOrStencil(raw) != 0) return false;
    return true;
}

void applyBlendAttachment(MTL::RenderPipelineColorAttachmentDescriptor* ca,
                          const MGLAttachmentBlendDesc& ab,
                          MTL::PixelFormat pf) {
    /* KHR_blend_equation_advanced (0x9294..0x92B0) composites in the fragment
     * shader via framebuffer fetch, so fixed-function blending stays off.
     * GL 4.6 §17.3.6 also ignores blending on integer/non-blendable formats,
     * whereas Metal validateWithDevice aborts if blendingEnabled is true. */
    const bool is_adv = (ab.op_rgb >= 0x9294u && ab.op_rgb <= 0x92B0u);
    const bool is_identity_blend =
        (ab.op_rgb == 0x8006u /* GL_FUNC_ADD */) &&
        (ab.op_alpha == 0x8006u /* GL_FUNC_ADD */) &&
        (ab.src_rgb == 1u /* GL_ONE */) &&
        (ab.dst_rgb == 0u /* GL_ZERO */) &&
        (ab.src_alpha == 1u /* GL_ONE */) &&
        (ab.dst_alpha == 0u /* GL_ZERO */);
    const bool en = (ab.enable != 0u) && !is_adv && !is_identity_blend &&
                    engPixelFormatSupportsBlend(pf);
    ca->setBlendingEnabled(en);
    ca->setWriteMask(static_cast<MTL::ColorWriteMask>(ab.write_mask));
    if (en) {
        ca->setRgbBlendOperation(glBlendOpToMtl(ab.op_rgb));
        ca->setAlphaBlendOperation(glBlendOpToMtl(ab.op_alpha));
        ca->setSourceRGBBlendFactor(glBlendFactorToMtl(ab.src_rgb));
        ca->setDestinationRGBBlendFactor(glBlendFactorToMtl(ab.dst_rgb));
        ca->setSourceAlphaBlendFactor(glBlendFactorToMtl(ab.src_alpha));
        ca->setDestinationAlphaBlendFactor(glBlendFactorToMtl(ab.dst_alpha));
    }
}

const void* engResolvePSOBlocks(void* user,
                               const MGLPsoKey* key,
                               const MGLBlockProgram* prog,
                               const MGLBlockVertexInput* vtx,
                               const MGLBlockFramebuffer* fb,
                               const MGLBlockBlend* blend,
                               bool is_mesh_gs) {
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->device || !key || !prog) return nullptr;
    EngineAutoreleaseScope arp;

    EngineRenderPsoCacheKey ckey{};
    ckey.program_hash = key->program_hash;
    ckey.vertex_hash = key->vertex_hash;
    ckey.framebuffer_hash = key->framebuffer_hash;
    ckey.blend_hash = key->blend_hash;
    ckey.raster_flags = key->raster_flags;
    ckey.samples = (*key).samples;
    ckey.default_color_pf = (!fb || fb->is_default_fbo)
        ? static_cast<uint32_t>(engDefaultFBState().colorPixelFormat()) : 0u;
    ckey.is_mesh_gs = key->is_mesh_gs;
    ckey.is_depth_only = key->is_depth_only;
    ckey.input_topology = key->input_topology;
    ckey.ds_omit_mask = key->ds_omit_mask;

    EnginePipelineCache& cache = engPipelineCache();
    if (!mglRenderPassSafeFallbackForcedForTest()) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.render_psos.find(ckey);
        if (it != cache.render_psos.end()) {
            cache.render_lru.splice(cache.render_lru.begin(), cache.render_lru, it->second.lru_it);
            return it->second.pso;
        }
    }

    const uint64_t prog_key = prog->executable_id[0] ? prog->executable_id[0] : prog->content_hash;
    const uint64_t owner_fs_key = ((prog->flags & 1u) != 0u && prog->executable_id[4] != 0u)
        ? prog->executable_id[4] : prog_key;
    if (prog_key == 0u) return nullptr;
    /* Tessellation programs (TCS/TES active) use post-tessellation pipelines,
     * not VS+FS graphics pipelines; skip building a mismatched VS+FS PSO. */
    if (!is_mesh_gs && (prog->flags & (1u << 2)) != 0u) {
        return nullptr;
    }
    MGLResourceTable* res_tbl = r->runtime ? mglRuntimeResources(r->runtime) : nullptr;
    const MGLPsoKey pso_key = *key;
    MTL::RenderPipelineState* pso = nullptr;
    /* The test hook builds a degenerate pipeline and must not file it under
     * the program key: the next draw of that program uses the real shaders. */
    bool use_safe_vs = false;

    if (is_mesh_gs) {
        return nullptr;
    }
    {
        MTL::Function* vs = nullptr;
        MTL::Function* fs = nullptr;
        {
            ProgramRegistry& reg = engProgramRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            auto it = reg.entries.find(prog_key);
            if (it == reg.entries.end() || !it->second.vs) {
                return nullptr;
            }
            const bool use_vs_lod_bias = (prog->flags & (1u << 14)) != 0u;
            const bool use_fs_lod_bias = (prog->flags & (1u << 15)) != 0u;
            const bool use_vs_red = (prog->flags & (1u << 20)) != 0u;
            const bool use_fs_red = (prog->flags & (1u << 21)) != 0u;
            const bool use_fs_no_depth = (prog->flags & (1u << 23)) != 0u;
            const bool use_fs_a2c = (prog->flags & (1u << 26)) != 0u;
            const bool use_vs_point_size = (prog->flags & (1u << 28)) != 0u;
            const bool use_fs_fp16 = (prog->flags & (1u << 29)) != 0u;
            const bool use_logic_op =
                blend && blend->logic_op_enable != 0u && blend->logic_op_key != 0u;
            const uint32_t adv_eq = (blend && blend->advanced_blend_eq > 0u &&
                                     blend->advanced_blend_eq <= 15u)
                ? (blend->advanced_blend_eq - 1u) : 15u;
            const uint32_t ps_idx = (use_vs_lod_bias ? 1u : 0u) | (use_vs_red ? 2u : 0u);
            MTL::Function* vs_ps = use_vs_point_size
                ? (it->second.vs_point_size[ps_idx]
                       ? it->second.vs_point_size[ps_idx]
                       : it->second.vs_point_size[0])
                : nullptr;
            MTL::Function* vs_red = use_vs_red
                ? (it->second.vs_reduction[use_vs_lod_bias ? 1 : 0]
                       ? it->second.vs_reduction[use_vs_lod_bias ? 1 : 0]
                       : it->second.vs_reduction[0])
                : nullptr;
            vs = vs_ps
                ? vs_ps
                : (vs_red
                       ? vs_red
                       : ((use_vs_lod_bias && it->second.vs_lod_bias)
                              ? it->second.vs_lod_bias
                              : it->second.vs));
            vs->retain();
            /* A program pipeline stores each stage under its own key.
             * executable_id follows the GL stage enum, so the fragment
             * program is slot 4, not the second entry. */
            auto pick_fs = [&](const EngineProgramFunctions& e) -> MTL::Function* {
                if (use_logic_op) {
                    auto lit = e.fs_logic_op.find(blend->logic_op_key);
                    if (lit != e.fs_logic_op.end() && lit->second)
                        return lit->second;
                }
                if (adv_eq < 15u) {
                    const uint32_t nd = use_fs_no_depth ? 1u : 0u;
                    if (e.fs_adv_blend[nd][adv_eq])
                        return e.fs_adv_blend[nd][adv_eq];
                    if (!use_fs_no_depth && e.fs_adv_blend[0][adv_eq])
                        return e.fs_adv_blend[0][adv_eq];
                }
                if (use_fs_a2c) {
                    const uint32_t nd = use_fs_no_depth ? 1u : 0u;
                    if (e.fs_a2c[nd])
                        return e.fs_a2c[nd];
                    if (!use_fs_no_depth && e.fs_a2c[0])
                        return e.fs_a2c[0];
                }
                if (use_fs_fp16) {
                    const uint32_t fp_idx =
                        (use_fs_lod_bias ? 1u : 0u) |
                        (use_fs_red ? 2u : 0u) |
                        (use_fs_no_depth ? 4u : 0u);
                    if (e.fs_fp16[fp_idx])
                        return e.fs_fp16[fp_idx];
                }
                if (use_fs_no_depth && e.fs_no_depth)
                    return e.fs_no_depth;
                if (use_fs_red) {
                    MTL::Function* fs_red = e.fs_reduction[use_fs_lod_bias ? 1 : 0]
                        ? e.fs_reduction[use_fs_lod_bias ? 1 : 0]
                        : e.fs_reduction[0];
                    if (fs_red) return fs_red;
                }
                if (use_fs_lod_bias && e.fs_lod_bias)
                    return e.fs_lod_bias;
                return e.fs;
            };
            MTL::Function* stage_fs = pick_fs(it->second);
            const uint64_t fs_key = prog->executable_id[4];
            if ((prog->flags & 1u) != 0u &&
                fs_key != 0u && fs_key != prog_key) {
                auto fit = reg.entries.find(fs_key);
                if (fit != reg.entries.end()) {
                    MTL::Function* cand = pick_fs(fit->second);
                    if (cand) stage_fs = cand;
                }
            }
            if (stage_fs) {
                fs = stage_fs;
                fs->retain();
            }
        }
        if (mglRenderPassSafeFallbackForcedForTest()) {
            const MGLAuxShaderAsset* safe = mglAuxShaderAssetFind("safe_fallback");
            void* safe_vs = nullptr;
            void* unused_fs = nullptr;
            char lib_err[128] = {};
            if (safe && safe->data && safe->size > 0 &&
                mglRenderCreateAuxFunctions(
                    safe->data, safe->size, safe->hash,
                    "mgl_safe_fallback_vs", "mgl_safe_fallback_fs",
                    &safe_vs, &unused_fs, lib_err, sizeof(lib_err)) == 0 &&
                safe_vs) {
                if (unused_fs)
                    static_cast<MTL::Function*>(unused_fs)->release();
                vs->release();
                vs = static_cast<MTL::Function*>(safe_vs);
                if (fs) {
                    fs->release();
                    fs = nullptr;
                }
                use_safe_vs = true;
            }
        }

        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        if (!desc) {
            vs->release();
            if (fs) fs->release();
            return nullptr;
        }
        const bool std_use_stub = ((pso_key.raster_flags & (1u << 5)) != 0u) || !fs;
        desc->setVertexFunction(vs);
        if (!std_use_stub && fs)
            desc->setFragmentFunction(fs);
        NS::UInteger raster_samples = 1u;

        if (!use_safe_vs && vtx && vtx->enabled_attrib_mask != 0u) {
            if (MTL::VertexDescriptor* vd = engBuildVertexDescriptorForVS(vs, vtx)) {
                for (uint32_t mslot = 0u; mslot < MGL_SHADOW_MAX_BUFFERS; ++mslot) {
                    if (auto* lay = vd->layouts()->object(mslot)) {
                        if (lay->stride() > 0u) {
                            if (auto* vb = desc->vertexBuffers()->object(mslot)) {
                                vb->setMutability(MTL::MutabilityImmutable);
                            }
                        }
                    }
                }
                desc->setVertexDescriptor(vd);
                vd->release();
            }
        }
        {
            static constexpr uint32_t kReadOnlyEngineSlots[] = {
                MGL_ABI_SAMPLER_TABLE_BUFFER_INDEX,
                static_cast<uint32_t>(kMGLBindlessHeapBufferIndex),
                MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX,
                MGL_SHADOW_MAX_BUFFERS - 1u,
            };
            for (uint32_t slot : kReadOnlyEngineSlots) {
                if (auto* vb = desc->vertexBuffers()->object(slot)) {
                    vb->setMutability(MTL::MutabilityImmutable);
                }
                if (auto* fb_desc = desc->fragmentBuffers()->object(slot)) {
                    fb_desc->setMutability(MTL::MutabilityImmutable);
                }
            }
        }

        if (fb && !fb->is_default_fbo) {
            bool has_real_att = false;
            for (uint32_t slot = 0; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
                const int att_idx = engColorAttForDrawSlot(fb, slot);
                if (att_idx < 0) continue;
                MTL::PixelFormat pf = MTL::PixelFormatBGRA8Unorm;
                if (res_tbl && fb->color[att_idx].texture_id != MGL_RESOURCE_ID_INVALID) {
                    void* obj = mglResourceTableGetObject(res_tbl, fb->color[att_idx].texture_id);
                    if (obj) {
                        auto* tex = static_cast<MTL::Texture*>(obj);
                        pf = tex->pixelFormat();
                        if (fb->color[att_idx].pad[1] & (1u << 1)) pf = engLinearPixelFormat(pf);
                        if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                        has_real_att = true;
                    }
                }
                auto* ca = desc->colorAttachments()->object(slot);
                ca->setPixelFormat(pf);
                if (blend) {
                    applyBlendAttachment(ca, blend->attachments[slot], pf);
                    if (blend->logic_op_enable != 0u &&
                        (((blend->logic_op_key >> (4u + 4u * slot)) & 0xfu) != 0u)) {
                        ca->setBlendingEnabled(false);
                    }
                }
            }
            if (res_tbl && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
                void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id);
                if (obj) {
                    auto* tex = static_cast<MTL::Texture*>(obj);
                    desc->setDepthAttachmentPixelFormat(tex->pixelFormat());
                    if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                    has_real_att = true;
                }
            }
            if (res_tbl && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
                void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id);
                if (obj) {
                    auto* tex = static_cast<MTL::Texture*>(obj);
                    desc->setStencilAttachmentPixelFormat(tex->pixelFormat());
                    if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                    has_real_att = true;
                }
            }
            if (!has_real_att && (*fb).samples > 1u) {
                raster_samples = engClampSupportedSampleCount(r->device, (*fb).samples);
            }
            /* A depth-only target still runs the fragment shader so
             * gl_FragDepth and discard apply. The pass carries a memoryless
             * color attachment of this format; its texels are not stored. */
            if (key->is_depth_only) {
                desc->colorAttachments()->object(0)->setPixelFormat(
                    MTL::PixelFormatBGRA8Unorm);
            }
        } else {
            const bool omit_def_d = fb && ((fb->is_default_fbo & 2u) != 0u);
            const bool omit_def_s = fb && ((fb->is_default_fbo & 4u) != 0u);
            MTL::Texture* def_c = nullptr;
            MTL::Texture* def_d = nullptr;
            MTL::Texture* def_s = nullptr;
            engDefaultFBState().snapshot(def_c, def_d, def_s);
            const bool need_def_d = !omit_def_d;
            const bool need_def_s = !omit_def_s;
            const bool miss_def_d = need_def_d && (!def_d ||
                                                   def_d->width() != def_c->width() ||
                                                   def_d->height() != def_c->height());
            const bool miss_def_s = need_def_s && (!def_s ||
                                                   def_s->width() != def_c->width() ||
                                                   def_s->height() != def_c->height());
            if (def_c && (miss_def_d || miss_def_s)) {
                engDefaultFBState().ensureDepthStencil(
                    r->device,
                    static_cast<uint32_t>(def_c->width()),
                    static_cast<uint32_t>(def_c->height()),
                    need_def_d,
                    need_def_s);
                if (def_c) def_c->release();
                if (def_d) def_d->release();
                if (def_s) def_s->release();
                def_c = def_d = def_s = nullptr;
                engDefaultFBState().snapshot(def_c, def_d, def_s);
            }
            if (!key->is_depth_only) {
                auto* ca = desc->colorAttachments()->object(0);
                const MTL::PixelFormat def_pf = def_c ? def_c->pixelFormat() : engDefaultFBState().colorPixelFormat();
                ca->setPixelFormat(def_pf);
                if (blend) {
                    applyBlendAttachment(ca, blend->attachments[0], def_pf);
                    if (blend->logic_op_enable != 0u &&
                        (((blend->logic_op_key >> 4u) & 0xfu) != 0u)) {
                        ca->setBlendingEnabled(false);
                    }
                }
                if (def_c && def_c->sampleCount() > raster_samples) raster_samples = def_c->sampleCount();
            }
            if (def_d && !omit_def_d) {
                desc->setDepthAttachmentPixelFormat(def_d->pixelFormat());
                if (def_d->sampleCount() > raster_samples) raster_samples = def_d->sampleCount();
            }
            if (def_s && !omit_def_s) {
                desc->setStencilAttachmentPixelFormat(def_s->pixelFormat());
                if (def_s->sampleCount() > raster_samples) raster_samples = def_s->sampleCount();
            }
            if (def_c) def_c->release();
            if (def_d) def_d->release();
            if (def_s) def_s->release();
        }
        desc->setRasterSampleCount(raster_samples);
        if (blend && engPixelFormatSupportsBlend(
                         desc->colorAttachments()->object(0)->pixelFormat())) {
            desc->setAlphaToCoverageEnabled(
                ((blend->alpha_to_coverage_and_one & 1u) != 0u) &&
                (raster_samples > 1u));
            desc->setAlphaToOneEnabled((blend->alpha_to_coverage_and_one & 2u) != 0u);
        }
        bool layered_target = false;
        if (fb && !fb->is_default_fbo) {
            for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
                if ((fb->color_attachment_mask & (1u << i)) != 0u &&
                    fb->color[i].layered)
                    layered_target = true;
            }
            if ((fb->depth.texture_id != MGL_RESOURCE_ID_INVALID && fb->depth.layered) ||
                (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID && fb->stencil.layered)) {
                layered_target = true;
            }
        }
        /* Unspecified topology silently drops point draws. A triangle class
         * rejects a vertex function that writes gl_PointSize, so only points
         * take an explicit class. gl_Layer still needs one; point wins when
         * the draw itself is points. */
        const bool uses_layer_vp = prog && ((prog->flags & (1u << 22)) != 0u);
        if (key->input_topology == 1u)
            desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassPoint);
        else if (layered_target || uses_layer_vp)
            desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassTriangle);
        if (std_use_stub) {
            MTL::Function* stub = engDiscardStubForFormat(
                desc->colorAttachments()->object(0)->pixelFormat());
            if (stub)
                desc->setFragmentFunction(stub);
            engForceNoColorWrite(desc->colorAttachments());
        }

        NS::Error* err = nullptr;
        const bool allow_archive = (fs != nullptr || std_use_stub);
        pso = engBinaryArchiveCache().createRenderPSO(
            r->device, desc, allow_archive, &err);
        NS::Error* first_err = err;
        if (!pso && key->input_topology != 1u) {
            desc->setInputPrimitiveTopology(
                layered_target ? MTL::PrimitiveTopologyClassUnspecified
                               : MTL::PrimitiveTopologyClassTriangle);
            NS::Error* retry_err = nullptr;
            pso = engBinaryArchiveCache().createRenderPSO(
                r->device, desc, allow_archive, &retry_err);
            if (!first_err) first_err = retry_err;
        }
        err = first_err;
        desc->release();
        vs->release();
        if (fs) fs->release();
        if (!pso) {
            static std::atomic<uint64_t> s_std_pso_fail{0u};
            const uint64_t hit = s_std_pso_fail.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if (hit <= 8u) {
                const char* msg = (err && err->localizedDescription())
                    ? err->localizedDescription()->utf8String()
                    : "unknown";
                fprintf(stderr, "MGL WARN: engResolvePSOBlocks(std) failed prog=0x%llx depthOnly=%u colorMask=0x%x samples=%u hit=%llu err=%s\n",
                        static_cast<unsigned long long>(prog_key),
                        static_cast<unsigned>(key->is_depth_only),
                        fb ? static_cast<unsigned>(fb->color_attachment_mask) : 0u,
                        static_cast<unsigned>(raster_samples),
                        static_cast<unsigned long long>(hit), msg);
            }
            return nullptr;
        }
    }

    if (use_safe_vs) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.safe_fallback_pso && cache.safe_fallback_pso != pso)
            cache.safe_fallback_pso->release();
        cache.safe_fallback_pso = pso;
        return pso;
    }

    MGLTimeline* tl = (r->runtime) ? mglRuntimeTimeline(r->runtime) : nullptr;
    const uint64_t retire_after = (tl ? mglTimelineCurrentValue(tl) : 0u) + 2u;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.render_psos.find(ckey);
    if (it != cache.render_psos.end()) {
        pso->release();
        cache.render_lru.splice(cache.render_lru.begin(), cache.render_lru, it->second.lru_it);
        return it->second.pso;
    }
    cache.render_lru.push_front(ckey);
    cache.render_psos.emplace(
        ckey, EnginePipelineCache::RenderPsoEntry{pso, prog_key, owner_fs_key, cache.render_lru.begin()});
    while (cache.render_psos.size() > EnginePipelineCache::kMaxRenderPsos && !cache.render_lru.empty()) {
        EngineRenderPsoCacheKey victim = cache.render_lru.back();
        cache.render_lru.pop_back();
        auto vit = cache.render_psos.find(victim);
        if (vit != cache.render_psos.end()) {
            if (vit->second.pso)
                cache.deferred_releases.emplace_back(retire_after, vit->second.pso);
            cache.render_psos.erase(vit);
        }
    }
    return pso;
}

MTL::ComputePipelineState* engResolveComputePSO(mgl::Renderer* r, uint64_t prog_key) {
    if (!r || !r->device || prog_key == 0u) return nullptr;
    EngineAutoreleaseScope arp;
    EnginePipelineCache& cache = engPipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.compute_psos.find(prog_key);
        if (it != cache.compute_psos.end()) {
            return it->second;
        }
    }
    MTL::Function* cs = nullptr;
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(prog_key);
        if (it != reg.entries.end() && it->second.cs) {
            cs = it->second.cs;
            cs->retain();
        }
    }
    if (!cs) return nullptr;
    MTL::ComputePipelineState* created = nullptr;
    NS::Error* err = nullptr;
    MTL::ComputePipelineDescriptor* cdesc = MTL::ComputePipelineDescriptor::alloc()->init();
    if (cdesc) {
        cdesc->setComputeFunction(cs);
        created = engBinaryArchiveCache().createComputePSO(r->device, cdesc, &err);
        cdesc->release();
    } else {
        created = r->device->newComputePipelineState(cs, &err);
    }
    cs->release();
    if (!created) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.compute_psos.emplace(prog_key, created);
    if (!inserted) {
        created->release();
        return it->second;
    }
    return created;
}

void engBindComputeResources(mgl::Renderer* r,
                            MTL::ComputeCommandEncoder* enc,
                            const MGLBlockResources* rb,
                            const MGLBlockUniforms* uni) {
    MGLResourceTable* res_tbl = r->runtime ? mglRuntimeResources(r->runtime) : nullptr;
    if (!res_tbl) return;
    if (rb) {
        const uint32_t tcount = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
            ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
        uint64_t cs_smp_ids[32] = {};
        uint32_t cs_smp_count = 0u;
        uint64_t cs_first_smp_id = 0u;
        for (uint32_t i = 0; i < tcount; ++i) {
            if (rb->texture_slots[i].stage != MGL_ABI_STAGE_CS) continue;
            if (rb->texture_slots[i].texture_id != MGL_RESOURCE_ID_INVALID) {
                void* tobj = mglResourceTableGetObject(res_tbl, rb->texture_slots[i].texture_id);
                if (tobj) {
                    enc->setTexture(static_cast<MTL::Texture*>(tobj),
                                    rb->texture_slots[i].metal_slot);
                }
            }
            if (rb->texture_slots[i].sampler_id != MGL_RESOURCE_ID_INVALID) {
                void* sobj = mglResourceTableGetObject(res_tbl, rb->texture_slots[i].sampler_id);
                if (sobj) {
                    MTL::SamplerState* smp = static_cast<MTL::SamplerState*>(sobj);
                    const uint32_t sslot = rb->texture_slots[i].sampler_slot;
                    if (sslot < MGL_SHADOW_MAX_SAMPLERS) {
                        enc->setSamplerState(smp, sslot);
                    }
                    if (sslot < 32u) {
                        const uint64_t sid = smp->gpuResourceID()._impl;
                        cs_smp_ids[sslot] = sid;
                        if (cs_first_smp_id == 0u) cs_first_smp_id = sid;
                        if (sslot + 1u > cs_smp_count) cs_smp_count = sslot + 1u;
                    }
                }
            }
        }
        if (cs_smp_count > MGL_SHADOW_MAX_SAMPLERS) {
            for (uint32_t k = 0u; k < cs_smp_count; ++k) {
                if (cs_smp_ids[k] == 0u) cs_smp_ids[k] = cs_first_smp_id;
            }
            enc->setBytes(cs_smp_ids, cs_smp_count * sizeof(uint64_t),
                          MGL_ABI_SAMPLER_TABLE_BUFFER_INDEX);
        }
        const uint32_t bcount = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
            ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
        for (uint32_t i = 0; i < bcount; ++i) {
            if (rb->buffer_slots[i].stage != MGL_ABI_STAGE_CS) continue;
            if (rb->buffer_slots[i].buffer_id == MGL_RESOURCE_ID_INVALID) continue;
            void* bobj = mglResourceTableGetObject(res_tbl, rb->buffer_slots[i].buffer_id);
            if (bobj) {
                enc->setBuffer(static_cast<MTL::Buffer*>(bobj),
                               static_cast<NS::UInteger>(rb->buffer_slots[i].offset),
                               rb->buffer_slots[i].metal_slot);
            }
        }
    }
    if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID && uni->cs_size > 0u) {
        void* uobj = mglResourceTableGetObject(res_tbl, uni->arena_buffer_id);
        if (uobj) {
            enc->setBuffer(static_cast<MTL::Buffer*>(uobj),
                           static_cast<NS::UInteger>(uni->cs_offset),
                           MGL_SHADOW_MAX_BUFFERS - 1u);
        }
    }
}

void engLookupComputeLocalSize(uint64_t prog_key, uint32_t& lx, uint32_t& ly,
                              uint32_t& lz, uint32_t& threadgroup_bytes) {
    lx = 1u; ly = 1u; lz = 1u;
    threadgroup_bytes = 0u;
    ProgramRegistry& reg = engProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(prog_key);
    if (it != reg.entries.end()) {
        lx = it->second.local_size_x ? it->second.local_size_x : 1u;
        ly = it->second.local_size_y ? it->second.local_size_y : 1u;
        lz = it->second.local_size_z ? it->second.local_size_z : 1u;
        threadgroup_bytes = it->second.threadgroup_memory_length;
    }
}

static uint64_t engComputeProgramKey(const MGLBlockProgram* prog) {
    if (!prog) return 0u;
    if ((prog->flags & 1u) != 0u && prog->executable_id[5] != 0u) {
        return prog->executable_id[5];
    }
    return prog->executable_id[0] ? prog->executable_id[0] : prog->content_hash;
}

void engDispatchComputeBlocks(void* user,
                             void* mtl_compute_encoder,
                             const MGLBlockProgram* prog,
                             const MGLBlockResources* rb,
                             const MGLBlockUniforms* uni,
                             uint32_t gx,
                             uint32_t gy,
                             uint32_t gz) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* enc = static_cast<MTL::ComputeCommandEncoder*>(mtl_compute_encoder);
    if (!r || !r->device || !enc || !prog || gx == 0u || gy == 0u || gz == 0u) return;
    const uint64_t prog_key = engComputeProgramKey(prog);
    MTL::ComputePipelineState* cpso = engResolveComputePSO(r, prog_key);
    if (!cpso) return;
    uint32_t lx = 1u, ly = 1u, lz = 1u, tg = 0u;
    engLookupComputeLocalSize(prog_key, lx, ly, lz, tg);
    enc->setComputePipelineState(cpso);
    engBindComputeResources(r, enc, rb, uni);
    if (prog && (prog->flags & (1u << 16)) != 0u) {
        if (void* bh = mglRenderBindBindlessHeap(r, nullptr)) {
            enc->setBuffer(static_cast<MTL::Buffer*>(bh), 0u, kMGLBindlessHeapBufferIndex);
        }
    }
    /* GLSL shared[] is the threadgroup buffer at index 0. */
    if (tg != 0u)
        enc->setThreadgroupMemoryLength(static_cast<NS::UInteger>(tg), 0);
    enc->dispatchThreadgroups(MTL::Size::Make(gx, gy, gz), MTL::Size::Make(lx, ly, lz));
}

void engDispatchComputeIndirect(void* user,
                               void* mtl_compute_encoder,
                               const MGLBlockProgram* prog,
                               const MGLBlockResources* rb,
                               const MGLBlockUniforms* uni,
                               const void* indirect_buf_mtl,
                               uint64_t offset) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* enc = static_cast<MTL::ComputeCommandEncoder*>(mtl_compute_encoder);
    if (!r || !r->device || !enc || !prog || !indirect_buf_mtl) return;
    const uint64_t prog_key = engComputeProgramKey(prog);
    MTL::ComputePipelineState* cpso = engResolveComputePSO(r, prog_key);
    if (!cpso) return;
    uint32_t lx = 1u, ly = 1u, lz = 1u, tg = 0u;
    engLookupComputeLocalSize(prog_key, lx, ly, lz, tg);
    enc->setComputePipelineState(cpso);
    engBindComputeResources(r, enc, rb, uni);
    if (prog && (prog->flags & (1u << 16)) != 0u) {
        if (void* bh = mglRenderBindBindlessHeap(r, nullptr)) {
            enc->setBuffer(static_cast<MTL::Buffer*>(bh), 0u, kMGLBindlessHeapBufferIndex);
        }
    }
    if (tg != 0u)
        enc->setThreadgroupMemoryLength(static_cast<NS::UInteger>(tg), 0);
    enc->dispatchThreadgroups(static_cast<const MTL::Buffer*>(indirect_buf_mtl),
                              static_cast<NS::UInteger>(offset),
                              MTL::Size::Make(lx, ly, lz));
}

extern "C" int mglPlatformShellPresentMailboxDrawable(void *drawable,
                                                      void *mtl_command_buffer);

void engPresentDrawable(void* user, void* mtl_cb) {
    (void)user;
    EngineAutoreleaseScope arp;
    MTL::Drawable* drawable = engPresentState().take();
    if (!drawable) return;
    if (mtl_cb && mglRenderOwnsPresent()) {
        if (mglPlatformShellPresentMailboxDrawable(drawable, mtl_cb) == 0) {
            static_cast<MTL::CommandBuffer*>(mtl_cb)->presentDrawable(drawable);
        }
    }
    drawable->release();
}

/* The v2 resource table keeps a strong reference per registered id so a packet
 * encoded after the GL owner drops its own reference still sees a live object.
 * Without this the COW swap released the buffer while a queued packet (or an
 * in-flight command buffer) still referenced it; Metal's completion handler then
 * over-released it (objc_release on AGXG16GFamilyBuffer). */
static void* engResourceTextureAliasRoot(void* mtl_obj) {
    if (!mtl_obj) return nullptr;
    return const_cast<void*>(static_cast<const void*>(
        engRootTexture(static_cast<const MTL::Texture*>(mtl_obj))));
}

void* engResourceRetain(void* mtl_object) {
    if (mtl_object) static_cast<NS::Object*>(mtl_object)->retain();
    return mtl_object;
}

void engResourceRelease(void* mtl_object) {
    if (mtl_object) {
        engIndexRangeCache().invalidate(mtl_object);
        engProvokingLastIboCache().invalidate(mtl_object);
        static_cast<NS::Object*>(mtl_object)->release();
    }
}

#endif /* !MGL_PLATFORM_SHELL_SMOKE */

}  // namespace

#ifndef MGL_PLATFORM_SHELL_SMOKE
extern "C" void mglRenderNoteEmulatedMSColor(void* command_buffer,
                                              const void* texture,
                                              uint32_t base_slice,
                                              uint32_t samples) {
    engNoteEmulatedMSColor(command_buffer, texture, base_slice, samples);
}

extern "C" void mglRenderFlushEmulatedMSColor(void* command_buffer) {
    engFlushEmulatedMSColor(command_buffer);
}

extern "C" int mglRenderFramebufferIsEmulatedMS(void* resources_tbl, const void* fb_block) {
    return engFramebufferIsEmulatedMS(resources_tbl, fb_block);
}

extern "C" void mglRenderFramebufferShiftSampleSlice(void* resources_tbl,
                                                       void* fb_block_inout,
                                                       uint32_t sample_slice) {
    engFramebufferShiftSampleSlice(resources_tbl, fb_block_inout, sample_slice);
}

extern "C" void mglRenderNoteEmulatedMSFramebuffer(void* command_buffer,
                                                     void* resources_tbl,
                                                     const void* fb_block,
                                                     uint32_t color_mask,
                                                     int note_depth,
                                                     int note_stencil) {
    engNoteEmulatedMSFramebuffer(command_buffer, resources_tbl, fb_block,
                                color_mask, note_depth, note_stencil);
}

extern "C" void mglRenderPostDepthSnapshotBegin(void* command_buffer,
                                                  void* resources_tbl,
                                                  const void* fb_block,
                                                  void** out_depth_snap,
                                                  void** out_stencil_snap) {
    engPostDepthSnapshotBegin(command_buffer, resources_tbl, fb_block,
                             out_depth_snap, out_stencil_snap);
}

extern "C" void mglRenderPostDepthBind(void* mtl_renc,
                                         void* depth_snap,
                                         void* stencil_snap,
                                         const void* ds_block,
                                         const void* fb_block,
                                         int in_sample_loop) {
    engPostDepthBind(mtl_renc, depth_snap, stencil_snap, ds_block, fb_block, in_sample_loop);
}

extern "C" void mglRenderPostDepthSnapshotEnd(void* depth_snap, void* stencil_snap) {
    engPostDepthSnapshotEnd(depth_snap, stencil_snap);
}

extern "C" int mglRenderTexturesAliasUnderlying(const void* mtl_tex_a,
                                                const void* mtl_tex_b) {
    return engTexturesAliasUnderlying(mtl_tex_a, mtl_tex_b);
}

extern "C" const void* mglRenderTextureAliasRoot(const void* mtl_tex) {
    if (!mtl_tex) return nullptr;
    return engRootTexture(static_cast<const MTL::Texture*>(mtl_tex));
}

extern "C" int mglRenderGetTextureDims(const void* mtl_tex,
                                       uint32_t level,
                                       uint32_t* out_w,
                                       uint32_t* out_h,
                                       uint32_t* out_samples) {
    if (out_w) *out_w = 0u;
    if (out_h) *out_h = 0u;
    if (out_samples) *out_samples = 1u;
    if (!mtl_tex) return 0;
    const auto* tex = static_cast<const MTL::Texture*>(mtl_tex);
    uint32_t w = static_cast<uint32_t>(tex->width());
    uint32_t h = static_cast<uint32_t>(tex->height());
    if (level > 0u) {
        w = (w >> level) ? (w >> level) : 1u;
        h = (h >> level) ? (h >> level) : 1u;
    }
    const uint32_t s = static_cast<uint32_t>(tex->sampleCount());
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    if (out_samples) *out_samples = s > 0u ? s : 1u;
    return 1;
}

extern "C" uint32_t mglRenderFeedbackSnapshotCreateBatch(void* command_buffer,
                                                         void* const* mtl_src_texs,
                                                         void** out_snap_texs,
                                                         uint32_t count) {
    return engFeedbackSnapshotCreateBatch(command_buffer, mtl_src_texs,
                                          out_snap_texs, count);
}

extern "C" void mglRenderFeedbackSnapshotRelease(void* mtl_snap_tex) {
    engFeedbackSnapshotRelease(mtl_snap_tex);
}

extern "C" void mglRenderInvalidateIndexRangeCacheForMtlBuffer(const void* mtl_buf) {
    engIndexRangeCache().invalidate(mtl_buf);
    engProvokingLastIboCache().invalidate(mtl_buf);
}
#else
extern "C" void mglRenderNoteEmulatedMSColor(void* command_buffer,
                                              const void* texture,
                                              uint32_t base_slice,
                                              uint32_t samples) {
    (void)command_buffer;
    (void)texture;
    (void)base_slice;
    (void)samples;
}

extern "C" void mglRenderFlushEmulatedMSColor(void* command_buffer) {
    (void)command_buffer;
}

extern "C" int mglRenderFramebufferIsEmulatedMS(void* resources_tbl, const void* fb_block) {
    (void)resources_tbl;
    (void)fb_block;
    return 0;
}

extern "C" void mglRenderFramebufferShiftSampleSlice(void* resources_tbl,
                                                       void* fb_block_inout,
                                                       uint32_t sample_slice) {
    (void)resources_tbl;
    (void)fb_block_inout;
    (void)sample_slice;
}

extern "C" void mglRenderNoteEmulatedMSFramebuffer(void* command_buffer,
                                                     void* resources_tbl,
                                                     const void* fb_block,
                                                     uint32_t color_mask,
                                                     int note_depth,
                                                     int note_stencil) {
    (void)command_buffer;
    (void)resources_tbl;
    (void)fb_block;
    (void)color_mask;
    (void)note_depth;
    (void)note_stencil;
}

extern "C" void mglRenderPostDepthSnapshotBegin(void* command_buffer,
                                                  void* resources_tbl,
                                                  const void* fb_block,
                                                  void** out_depth_snap,
                                                  void** out_stencil_snap) {
    (void)command_buffer;
    (void)resources_tbl;
    (void)fb_block;
    if (out_depth_snap) *out_depth_snap = nullptr;
    if (out_stencil_snap) *out_stencil_snap = nullptr;
}

extern "C" void mglRenderPostDepthBind(void* mtl_renc,
                                         void* depth_snap,
                                         void* stencil_snap,
                                         const void* ds_block,
                                         const void* fb_block,
                                         int in_sample_loop) {
    (void)mtl_renc;
    (void)depth_snap;
    (void)stencil_snap;
    (void)ds_block;
    (void)fb_block;
    (void)in_sample_loop;
}

extern "C" void mglRenderPostDepthSnapshotEnd(void* depth_snap, void* stencil_snap) {
    (void)depth_snap;
    (void)stencil_snap;
}

extern "C" int mglRenderTexturesAliasUnderlying(const void* mtl_tex_a,
                                                const void* mtl_tex_b) {
    return (mtl_tex_a && mtl_tex_a == mtl_tex_b) ? 1 : 0;
}

extern "C" const void* mglRenderTextureAliasRoot(const void* mtl_tex) {
    return mtl_tex;
}

extern "C" int mglRenderGetTextureDims(const void* mtl_tex,
                                       uint32_t level,
                                       uint32_t* out_w,
                                       uint32_t* out_h,
                                       uint32_t* out_samples) {
    (void)mtl_tex; (void)level;
    if (out_w) *out_w = 0u;
    if (out_h) *out_h = 0u;
    if (out_samples) *out_samples = 1u;
    return 0;
}

extern "C" uint32_t mglRenderFeedbackSnapshotCreateBatch(void* command_buffer,
                                                         void* const* mtl_src_texs,
                                                         void** out_snap_texs,
                                                         uint32_t count) {
    (void)command_buffer;
    (void)mtl_src_texs;
    if (out_snap_texs && count > 0u) {
        std::memset(out_snap_texs, 0, count * sizeof(void*));
    }
    return 0u;
}

extern "C" void mglRenderFeedbackSnapshotRelease(void* mtl_snap_tex) {
    (void)mtl_snap_tex;
}

extern "C" void mglRenderInvalidateIndexRangeCacheForMtlBuffer(const void* mtl_buf) {
    (void)mtl_buf;
}
#endif

static std::atomic<uint32_t> g_runtime_epoch{1u};

constexpr uint64_t kFenceTicketBit = 1ull << 63;
constexpr size_t kFenceTableSize = 16384u;
struct EngineFenceTicketSlot {
    std::atomic<uint64_t> ticket{0u};
    std::atomic<uint64_t> tl_val{0u};
};
static EngineFenceTicketSlot g_fence_slots[kFenceTableSize];
static std::atomic<uint64_t> g_next_fence_ticket{1u};

static uint64_t engResolveFenceTicket(void* user, uint64_t ticket, void* mtl_cb) {
    auto* r = static_cast<mgl::Renderer*>(user);
    MGLTimeline* tl = (r && r->runtime) ? mglRuntimeTimeline(r->runtime)
                                          : (r ? r->timeline : nullptr);
    uint64_t sig_val = 0u;
    if (tl && mtl_cb) {
        sig_val = mglTimelineAllocValue(tl);
        if (!mglTimelineEncodeSignal(tl, mtl_cb, sig_val)) {
            sig_val = 0u;
        }
    }
    EngineFenceTicketSlot& slot = g_fence_slots[ticket & (kFenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) == ticket) {
        slot.tl_val.store(sig_val ? sig_val : 1u, std::memory_order_release);
    }
    return sig_val;
}

static void engBindFenceTicket(void* user, uint64_t ticket, uint64_t sig_val) {
    (void)user;
    EngineFenceTicketSlot& slot = g_fence_slots[ticket & (kFenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) == ticket) {
        slot.tl_val.store(sig_val ? sig_val : 1u, std::memory_order_release);
    }
}

static bool engResolveIdleFenceTicket(void* user, uint64_t ticket) {
    (void)user;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint64_t committed = g_last_committed_tl.load(std::memory_order_acquire);
    if (committed == 0u) return false;
    EngineFenceTicketSlot& slot = g_fence_slots[ticket & (kFenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) == ticket) {
        slot.tl_val.store(committed, std::memory_order_release);
    }
    return true;
#else
    (void)ticket;
    return false;
#endif
}

uint64_t mglRenderAllocFenceTicket(void) {
    const uint64_t seq = g_next_fence_ticket.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t ticket = seq | kFenceTicketBit;
    EngineFenceTicketSlot& slot = g_fence_slots[ticket & (kFenceTableSize - 1u)];
    slot.tl_val.store(0u, std::memory_order_relaxed);
    slot.ticket.store(ticket, std::memory_order_release);
    return ticket;
}

uint64_t mglRenderLookupFenceTicket(uint64_t ticket) {
    if ((ticket & kFenceTicketBit) == 0u) return ticket;
    const EngineFenceTicketSlot& slot = g_fence_slots[ticket & (kFenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) != ticket) {
        /* Over 1024 fences ago — already long completed. */
        return 1u;
    }
    return slot.tl_val.load(std::memory_order_acquire);
}

bool mglRenderFenceTicketIsCommitted(uint64_t ticket) {
    if (ticket == 0u) return true;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint64_t committed = g_last_committed_tl.load(std::memory_order_acquire);
    if ((ticket & kFenceTicketBit) == 0u) {
        return ticket <= committed;
    }
    const EngineFenceTicketSlot& slot = g_fence_slots[ticket & (kFenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) != ticket) {
        return true;
    }
    const uint64_t tl_val = slot.tl_val.load(std::memory_order_acquire);
    if (tl_val == 0u) return false;
    return tl_val <= committed;
#else
    return true;
#endif
}

uint32_t mglRenderRuntimeEpoch(void) {
    return g_runtime_epoch.load(std::memory_order_acquire);
}

struct EngineResidencyState {
    std::mutex mu;
    MTL::ResidencySet* bindless_rset = nullptr;
};
static EngineResidencyState& engResidencyState() {
    static EngineResidencyState* inst = new EngineResidencyState();
    return *inst;
}

void mglRenderEngineInitLocked(mgl::Renderer& renderer) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!renderer.device || renderer.runtime) {
        return;
    }
    g_runtime_epoch.fetch_add(1u, std::memory_order_acq_rel);
    engBinaryArchiveCache().init(renderer.device);
    if (!renderer.packetQueue) {
        renderer.packetQueue = renderer.device->newCommandQueue();
    }
    if (renderer.packetQueue) {
        EngineResidencyState& rs = engResidencyState();
        std::lock_guard<std::mutex> rlk(rs.mu);
        if (rs.bindless_rset) {
            renderer.packetQueue->addResidencySet(rs.bindless_rset);
        }
    }
    std::string shader_cache_dir;
    if (envFlagTrueDefault("MGL_SHADER_CACHE", true)) {
        const char* home = std::getenv("HOME");
        if (home && home[0]) {
            shader_cache_dir = std::string(home) + "/Library/Caches/MGL/shaders_air";
        }
    }
    MGLRuntimeConfig cfg{};
    cfg.mtl_device = renderer.device;
    cfg.shared_timeline = renderer.timeline;
    cfg.ring_capacity_bytes = 32u * 1024u * 1024u;
    cfg.initial_resource_capacity = 1024u;
    cfg.async_encode_thread = envFlagTrueDefault("MGL_ENCODE_THREAD", true);
    g_async_encode.store(cfg.async_encode_thread, std::memory_order_release);
    g_uma_zero_blit.store(envFlagTrueDefault("MGL_UMA_ZERO_BLIT", true),
                          std::memory_order_release);
    cfg.paranoid_hazard = mgl_env_flag_enabled("MGL_HAZARD_STRICT_PARANOID") != 0;
    cfg.compile_workers = 0u;
    cfg.compile_cache_dir = shader_cache_dir.empty() ? nullptr : shader_cache_dir.c_str();
    cfg.encode_thread_hooks.user = &renderer;
    cfg.encode_thread_hooks.begin_command_buffer = &engBeginCommandBuffer;
    cfg.encode_thread_hooks.commit_command_buffer = &engCommitCommandBuffer;
    cfg.encode_thread_hooks.resolve_idle_fence_ticket = &engResolveIdleFenceTicket;
    cfg.executor_hooks.user = &renderer;
    cfg.resource_retain = &engResourceRetain;
    cfg.resource_release = &engResourceRelease;
    cfg.resource_alias_root = &engResourceTextureAliasRoot;
    cfg.executor_hooks.resolve_pso_blocks = &engResolvePSOBlocks;
    cfg.executor_hooks.resolve_ds_block = &engResolveDSBlock;
    cfg.executor_hooks.begin_render_pass_fb = &engBeginRenderPassFB;
    cfg.executor_hooks.clear_rect_cb = &engClearRectCB;
    cfg.executor_hooks.clear_inline_in_pass = &engClearInlineInPass;
    cfg.executor_hooks.begin_compute_pass = &engBeginComputePass;
    cfg.executor_hooks.begin_blit_pass = &engBeginBlitPass;
    cfg.executor_hooks.end_pass = &engEndPass;
    cfg.executor_hooks.resolve_render_pass_stores = &engResolveRenderPassStores;
    cfg.executor_hooks.note_pass_split_reason = &engNotePassSplitReason;
    cfg.executor_hooks.emit_barrier = &engEmitBarrier;
    cfg.executor_hooks.dispatch_compute_blocks = &engDispatchComputeBlocks;
    cfg.executor_hooks.dispatch_compute_indirect = &engDispatchComputeIndirect;
    cfg.executor_hooks.blit_copy_buffer = &engBlitCopyBuffer;
    cfg.executor_hooks.uma_cpu_copy_buffer = &engUmaCpuCopyBuffer;
    cfg.executor_hooks.texture_backing_buffer = &engTextureBackingBuffer;
    cfg.executor_hooks.query_index_range = &engQueryIndexRange;
    cfg.executor_hooks.invalidate_index_range = &engInvalidateIndexRange;
    cfg.executor_hooks.blit_copy_image = &engBlitCopyImage;
    cfg.executor_hooks.blit_update_texture = &engBlitUpdateTexture;
    cfg.executor_hooks.blit_generate_mipmaps = &engBlitGenerateMipmaps;
    cfg.executor_hooks.blit_framebuffer_cb = &engBlitFramebufferCB;
    cfg.executor_hooks.query_control = &engQueryControl;
    cfg.executor_hooks.xfb_control = &engXfbControl;
    cfg.executor_hooks.resolve_fence_ticket = &engResolveFenceTicket;
    cfg.executor_hooks.bind_fence_ticket = &engBindFenceTicket;
    cfg.executor_hooks.present_drawable = &engPresentDrawable;
    renderer.runtime = mglRuntimeCreate(&cfg);
#else
    (void)renderer;
#endif
}

void mglRenderEngineShutdownLocked(mgl::Renderer& renderer) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (renderer.runtime) {
        mglRuntimeDestroy(renderer.runtime);
        renderer.runtime = nullptr;
    }
    g_runtime_epoch.fetch_add(1u, std::memory_order_acq_rel);
    g_upload_slice_cache_epoch.fetch_add(1u, std::memory_order_acq_rel);
    g_last_committed_tl.store(0u, std::memory_order_release);
    g_last_submitted_seq.store(0u, std::memory_order_release);
    g_upload_ring_cursor.store(0u, std::memory_order_release);
    engDeferredRetireQueue().clear();
    engPendingOverflowRetireQueue().clear();
    engQueryPool().clear();
    engGenFenceQueue().clear();
    engDrawableRidCache().clear();
    engBinaryArchiveCache().flushAndClear();
    engUploadRingRegistry().clear();
    engRepackSliceCache().clear();
    engDefaultFBState().clear();
    engPresentState().clear();
    engPipelineCache().clear();
    engIndexRangeCache().clear();
    engProvokingLastIboCache().clear();
    engProgramRegistry().clear();
    engDepthStencilCache().clear();
    engScratchTexturePool().clear();
    engZeroDummy64State().clear();
    {
        EngineFramePaceState& fp = engFramePaceState();
        std::lock_guard<std::mutex> flk(fp.mu);
        fp.frame_seqs.clear();
        fp.recent_commits.clear();
        fp.cv.notify_all();
    }
    if (renderer.packetQueue) {
        {
            EngineResidencyState& rs = engResidencyState();
            std::lock_guard<std::mutex> rlk(rs.mu);
            if (rs.bindless_rset) {
                renderer.packetQueue->removeResidencySet(rs.bindless_rset);
            }
        }
        renderer.packetQueue->release();
        renderer.packetQueue = nullptr;
    }
#else
    (void)renderer;
#endif
}

static std::atomic<void*> g_active_context{nullptr};

extern "C" {

void mglRenderSetActiveContext(void* ctx) {
    g_active_context.store(ctx, std::memory_order_release);
}

void* mglRenderActiveContext(void) {
    return g_active_context.load(std::memory_order_acquire);
}

int mglRenderActivePassHasVisibility(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    return engQueryPool().hasPassVisBuffer() ? 1 : 0;
#else
    return 0;
#endif
}

void* mglRenderDeviceHandle(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    return r.device;
#else
    return nullptr;
#endif
}

void mglRenderAttachResidencySet(void* residency_set) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* rset = static_cast<MTL::ResidencySet*>(residency_set);
    if (!rset) return;
    MTL::ResidencySet* prev = nullptr;
    {
        EngineResidencyState& rs = engResidencyState();
        std::lock_guard<std::mutex> rlk(rs.mu);
        prev = rs.bindless_rset;
        rset->retain();
        rs.bindless_rset = rset;
    }
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (r.packetQueue) {
        if (prev) r.packetQueue->removeResidencySet(prev);
        r.packetQueue->addResidencySet(rset);
    }
    if (prev) prev->release();
#else
    (void)residency_set;
#endif
}

void mglRenderDetachResidencySet(void* residency_set) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* rset = static_cast<MTL::ResidencySet*>(residency_set);
    if (!rset) return;
    MTL::ResidencySet* drop = nullptr;
    {
        EngineResidencyState& rs = engResidencyState();
        std::lock_guard<std::mutex> rlk(rs.mu);
        if (rs.bindless_rset == rset) {
            drop = rs.bindless_rset;
            rs.bindless_rset = nullptr;
        }
    }
    mgl::Renderer& r = mgl::renderer();
    /* mglRenderShutdown calls mglBindlessHeapCacheShutdown while already
     * holding r.mutex (right before mglRenderEngineShutdownLocked destroys
     * r.packetQueue); try_lock avoids self-deadlock on shutdown while still
     * detaching cleanly on runtime device switches. */
    std::unique_lock<std::mutex> lock(r.mutex, std::try_to_lock);
    if (lock.owns_lock() && r.packetQueue) {
        r.packetQueue->removeResidencySet(rset);
    }
    if (drop) drop->release();
#else
    (void)residency_set;
#endif
}

void mglRenderThrottleFramePacing(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    static uint32_t s_max_in_flight = []() -> uint32_t {
        const char* v = std::getenv("MGL_MAX_FRAMES_IN_FLIGHT");
        if (v && v[0]) {
            long n = std::strtol(v, nullptr, 10);
            if (n <= 0) return 0u;
            return static_cast<uint32_t>(n > 8 ? 8 : n);
        }
        return 3u;
    }();
    if (s_max_in_flight == 0u) return;
    mgl::Renderer& r = mgl::renderer();
    MGLTimeline* tl = nullptr;
    MGLEncodeThread* et = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        if (r.runtime) {
            tl = mglRuntimeTimeline(r.runtime);
            et = mglRuntimeEncodeThread(r.runtime);
        }
    }
    if (!tl) return;
    const uint64_t cur_seq = g_last_submitted_seq.load(std::memory_order_acquire);
    if (cur_seq == 0u) return;
    uint64_t wait_target = 0u;
    {
        EngineFramePaceState& fp = engFramePaceState();
        std::unique_lock<std::mutex> flk(fp.mu);
        if (fp.frame_seqs.empty() || fp.frame_seqs.back() < cur_seq) {
            fp.frame_seqs.push_back(cur_seq);
        }
        if (fp.frame_seqs.size() <= s_max_in_flight) {
            return;
        }
        const uint64_t target_seq = fp.frame_seqs.front();
        fp.frame_seqs.pop_front();
        auto findWaitTl = [&]() -> uint64_t {
            for (const EngineFramePaceState::CommitPoint& cp : fp.recent_commits) {
                if (cp.encoded_seq >= target_seq) return cp.tl_val;
            }
            return 0u;
        };
        wait_target = findWaitTl();
        if (wait_target == 0u) {
            auto encodeDone = [&]() -> bool {
                return et && mglEncodeThreadGetStats(et).chunks_completed >= target_seq;
            };
            if (!encodeDone()) {
                fp.cv.wait_for(flk, std::chrono::milliseconds(50), [&]() {
                    return findWaitTl() != 0u ||
                           encodeDone() ||
                           g_last_submitted_seq.load(std::memory_order_acquire) == 0u;
                });
            }
            wait_target = findWaitTl();
            if (wait_target == 0u && !encodeDone()) {
                wait_target = g_last_committed_tl.load(std::memory_order_acquire);
            }
        }
    }
    if (wait_target > 0u) {
        mglRenderWaitTimeline(tl, wait_target);
    }
#endif
}

bool mglRenderImmediateFlushEnabled(void) {
    return mgl_env_flag_enabled("MGL_IMMEDIATE_FLUSH") != 0;
}

bool mglRenderOwnsPresent(void) {
    return envFlagTrueDefault("MGL_PACKET_PRESENT", true);
}

void mglRenderGetUploadWatermarks(uint64_t* out_ring_cursor,
                                  uint64_t* out_overflow_token) {
    if (out_ring_cursor) *out_ring_cursor = 0u;
    if (out_overflow_token) *out_overflow_token = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (out_ring_cursor) {
        *out_ring_cursor = g_upload_ring_cursor.load(std::memory_order_acquire);
    }
    if (out_overflow_token) {
        *out_overflow_token = engPendingOverflowRetireQueue().currentToken();
    }
#endif
}

uint64_t mglRenderSubmitPacketsWithWatermarks(const void* packets,
                                              uint32_t packet_count,
                                              const uint8_t* payload_base,
                                              uint32_t payload_size,
                                              MGLRenderBlockLookupFn lookup_fn,
                                              const void* block_store,
                                              void* chunk_handle,
                                              MGLRenderChunkReleaseFn release_fn,
                                              void* release_user,
                                              bool commit_after,
                                              uint64_t upload_ring_cursor,
                                              uint64_t overflow_token) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        if (!r.runtime && r.device) {
            mglRenderEngineInitLocked(r);
        }
        rt = r.runtime;
    }
    if (!rt || !packets || packet_count == 0u) {
        if (release_fn) release_fn(chunk_handle, release_user);
        return 0u;
    }
    MGLEncodeWorkItem item{};
    item.packets = static_cast<const MGLPacket*>(packets);
    item.packet_count = packet_count;
    item.payload_base = payload_base;
    item.payload_size = payload_size;
    item.lookup_fn = reinterpret_cast<MGLBlockLookupFn>(lookup_fn);
    item.block_store = block_store;
    item.chunk_handle = chunk_handle;
    item.release_fn = release_fn;
    item.release_user = release_user;
    item.upload_ring_cursor = upload_ring_cursor;
    item.commit_after = commit_after;
    const uint64_t seq = mglRuntimeSubmitChunk(rt, &item);
    if (seq > 0u) {
        g_upload_slice_cache_epoch.fetch_add(1u, std::memory_order_acq_rel);
        if (overflow_token > 0u) {
            engPendingOverflowRetireQueue().promoteUpTo(
                overflow_token, seq, engDeferredRetireQueue());
        }
        uint64_t cur = g_last_submitted_seq.load(std::memory_order_relaxed);
        while (seq > cur &&
               !g_last_submitted_seq.compare_exchange_weak(
                   cur, seq, std::memory_order_release, std::memory_order_relaxed)) {
        }
        if (commit_after) {
            g_commit_epoch.fetch_add(1u, std::memory_order_acq_rel);
            if (g_async_encode.load(std::memory_order_acquire)) {
                engGenFenceQueue().noteMainThreadCommitSubmitted(seq);
            }
            engDrawableRidCache().retireAtSeq(seq);
        }
    }
    return seq;
#else
    (void)packets;
    (void)packet_count;
    (void)payload_base;
    (void)payload_size;
    (void)lookup_fn;
    (void)block_store;
    (void)commit_after;
    (void)upload_ring_cursor;
    (void)overflow_token;
    if (release_fn) release_fn(chunk_handle, release_user);
    return 0u;
#endif
}

uint64_t mglRenderSubmitPackets(const void* packets,
                                  uint32_t packet_count,
                                  const uint8_t* payload_base,
                                  uint32_t payload_size,
                                  MGLRenderBlockLookupFn lookup_fn,
                                  const void* block_store,
                                  void* chunk_handle,
                                  MGLRenderChunkReleaseFn release_fn,
                                  void* release_user,
                                  bool commit_after) {
    return mglRenderSubmitPacketsWithWatermarks(packets, packet_count,
                                                payload_base, payload_size,
                                                lookup_fn, block_store,
                                                chunk_handle, release_fn,
                                                release_user, commit_after,
                                                0u, 0u);
}

void mglRenderKick(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (rt) mglRuntimeKick(rt);
#endif
}

void mglRenderDrain(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (rt) {
        mglRuntimeDrain(rt);
        MGLEncodeThread* et = mglRuntimeEncodeThread(rt);
        const MGLEncodeThreadStats et_stats = et ? mglEncodeThreadGetStats(et) : MGLEncodeThreadStats{};
        engDeferredRetireQueue().drain(mglRuntimeResources(rt), et_stats.chunks_encoded, false);
        const MGLTimelineValue target =
            g_last_committed_tl.load(std::memory_order_acquire);
        MGLTimeline* tl = mglRuntimeTimeline(rt);
        if (target > 0u && tl) {
            mglRenderWaitTimeline(tl, target);
        }
        if (tl) {
            mglRuntimeReclaim(rt, mglTimelineCompletedValue(tl));
        }
        engGenFenceQueue().onDrainIdle();
        g_commit_epoch.fetch_add(1u, std::memory_order_acq_rel);
        g_upload_slice_cache_epoch.fetch_add(1u, std::memory_order_acq_rel);
    }
#endif
}

uint64_t mglRenderFlushCpuAndGetTimeline(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (!rt) return 0u;
    mglRuntimeDrain(rt);
    MGLEncodeThread* et = mglRuntimeEncodeThread(rt);
    const MGLEncodeThreadStats et_stats = et ? mglEncodeThreadGetStats(et) : MGLEncodeThreadStats{};
    engDeferredRetireQueue().drain(mglRuntimeResources(rt), et_stats.chunks_encoded, false);
    return g_last_committed_tl.load(std::memory_order_acquire);
#else
    return 0u;
#endif
}

void mglRenderReclaim(uint64_t completed_timeline_value) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (rt) mglRuntimeReclaim(rt, completed_timeline_value);
#else
    (void)completed_timeline_value;
#endif
}

uint32_t mglRenderRegisterResource(uint32_t kind,
                                     void* mtl_object,
                                     uint64_t size_bytes,
                                     bool pin_shared) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.runtime && r.device) {
        mglRenderEngineInitLocked(r);
    }
    if (!r.runtime) return MGL_RESOURCE_ID_INVALID;
    MGLResourceTable* tbl = mglRuntimeResources(r.runtime);
    if (!tbl) return MGL_RESOURCE_ID_INVALID;
    return mglResourceTableAlloc(tbl, static_cast<MGLResourceKind>(kind),
                                 mtl_object, size_bytes, pin_shared);
#else
    (void)kind;
    (void)mtl_object;
    (void)size_bytes;
    (void)pin_shared;
    return 0u;
#endif
}

uint32_t mglRenderSyncResource(uint32_t current_id,
                                 uint32_t kind,
                                 void* mtl_object,
                                 uint64_t size_bytes,
                                 bool pin_shared) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.runtime && r.device) {
        mglRenderEngineInitLocked(r);
    }
    if (!r.runtime) return MGL_RESOURCE_ID_INVALID;
    MGLResourceTable* tbl = mglRuntimeResources(r.runtime);
    if (!tbl) return MGL_RESOURCE_ID_INVALID;
    if (!mtl_object) {
        if (current_id != MGL_RESOURCE_ID_INVALID) {
            void* old_obj = nullptr;
            MGLTimelineValue old_tl = 0u;
            (void)mglResourceTableFree(tbl, current_id, &old_obj, &old_tl);
        }
        return MGL_RESOURCE_ID_INVALID;
    }
    if (current_id != MGL_RESOURCE_ID_INVALID) {
        void* old_obj = nullptr;
        MGLTimelineValue old_tl = 0u;
        if (mglResourceTableReplaceObject(tbl, current_id, mtl_object, size_bytes,
                                          &old_obj, &old_tl)) {
            return current_id;
        }
    }
    return mglResourceTableAlloc(tbl, static_cast<MGLResourceKind>(kind),
                                 mtl_object, size_bytes, pin_shared);
#else
    (void)kind;
    (void)mtl_object;
    (void)size_bytes;
    (void)pin_shared;
    return current_id;
#endif
}

uint32_t mglRenderPublishDistinctResource(uint32_t current_id,
                                            uint32_t kind,
                                            void* mtl_object) {
    if (!mtl_object) {
        return current_id;
    }
#ifndef MGL_PLATFORM_SHELL_SMOKE
    uint32_t new_id = MGL_RESOURCE_ID_INVALID;
    uint32_t old_to_retire = MGL_RESOURCE_ID_INVALID;
    {
        mgl::Renderer& r = mgl::renderer();
        std::lock_guard<std::mutex> lock(r.mutex);
        if (!r.runtime && r.device) {
            mglRenderEngineInitLocked(r);
        }
        if (!r.runtime) return MGL_RESOURCE_ID_INVALID;
        MGLResourceTable* tbl = mglRuntimeResources(r.runtime);
        if (!tbl) return MGL_RESOURCE_ID_INVALID;
        if (current_id != MGL_RESOURCE_ID_INVALID) {
            if (mglResourceTableGetObject(tbl, current_id) == mtl_object)
                return current_id;
            old_to_retire = current_id;
        }
        new_id = mglResourceTableAlloc(tbl, static_cast<MGLResourceKind>(kind),
                                       mtl_object, 0u, false);
    }
    if (old_to_retire != MGL_RESOURCE_ID_INVALID && new_id != MGL_RESOURCE_ID_INVALID) {
        mglRenderRetireResource(old_to_retire);
    }
    return new_id;
#else
    (void)kind;
    return current_id;
#endif
}

void mglRenderUnregisterResource(uint32_t resource_id) {
    if (resource_id == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (!rt) return;
    /* Drain encode thread before unregistering so in-flight packets finish
     * reading the Metal object before the caller releases it. */
    mglRuntimeDrain(rt);
    MGLResourceTable* tbl = mglRuntimeResources(rt);
    if (!tbl) return;
    void* old_obj = nullptr;
    MGLTimelineValue old_tl = 0u;
    (void)mglResourceTableFree(tbl, resource_id, &old_obj, &old_tl);
#else
    (void)resource_id;
#endif
}

void mglRenderRetireResource(uint32_t resource_id) {
    if (resource_id == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint64_t retire_after =
        g_last_submitted_seq.load(std::memory_order_acquire) + 1u;
    engDeferredRetireQueue().push(retire_after, resource_id);
#else
    (void)resource_id;
#endif
}

void mglRenderRegisterProgramFunctions(uint64_t program_key,
                                         void* vs_function,
                                         void* fs_function,
                                         void* cs_function) {
    if (program_key == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* vs = static_cast<MTL::Function*>(vs_function);
    auto* fs = static_cast<MTL::Function*>(fs_function);
    auto* cs = static_cast<MTL::Function*>(cs_function);
    if (vs) vs->retain();
    if (fs) fs->retain();
    if (cs) cs->retain();
    EngineProgramFunctions old{};
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old.vs = it->second.vs;
            old.fs = it->second.fs;
            old.cs = it->second.cs;
            old.vs_lod_bias = it->second.vs_lod_bias;
            old.fs_lod_bias = it->second.fs_lod_bias;
            for (uint32_t lb = 0u; lb < 2u; ++lb) {
                old.vs_reduction[lb] = it->second.vs_reduction[lb];
                old.fs_reduction[lb] = it->second.fs_reduction[lb];
                it->second.vs_reduction[lb] = nullptr;
                it->second.fs_reduction[lb] = nullptr;
            }
            for (uint32_t ps = 0u; ps < 4u; ++ps) {
                old.vs_point_size[ps] = it->second.vs_point_size[ps];
                it->second.vs_point_size[ps] = nullptr;
            }
            for (uint32_t fp = 0u; fp < 8u; ++fp) {
                old.fs_fp16[fp] = it->second.fs_fp16[fp];
                it->second.fs_fp16[fp] = nullptr;
            }
            for (uint32_t nd = 0u; nd < 2u; ++nd) {
                for (uint32_t ab = 0u; ab < 15u; ++ab) {
                    old.fs_adv_blend[nd][ab] = it->second.fs_adv_blend[nd][ab];
                    it->second.fs_adv_blend[nd][ab] = nullptr;
                }
                old.fs_a2c[nd] = it->second.fs_a2c[nd];
                it->second.fs_a2c[nd] = nullptr;
            }
            old.fs_no_depth = it->second.fs_no_depth;
            it->second.fs_no_depth = nullptr;
            old.fs_logic_op = std::move(it->second.fs_logic_op);
            it->second.fs_logic_op.clear();
            it->second.vs = vs;
            it->second.fs = fs;
            it->second.cs = cs;
            it->second.vs_lod_bias = nullptr;
            it->second.fs_lod_bias = nullptr;
        } else {
            EngineProgramFunctions entry{};
            entry.vs = vs;
            entry.fs = fs;
            entry.cs = cs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old.vs) old.vs->release();
    if (old.fs) old.fs->release();
    if (old.cs) old.cs->release();
    if (old.vs_lod_bias) old.vs_lod_bias->release();
    if (old.fs_lod_bias) old.fs_lod_bias->release();
    for (uint32_t lb = 0u; lb < 2u; ++lb) {
        if (old.vs_reduction[lb]) old.vs_reduction[lb]->release();
        if (old.fs_reduction[lb]) old.fs_reduction[lb]->release();
    }
    for (uint32_t ps = 0u; ps < 4u; ++ps) {
        if (old.vs_point_size[ps]) old.vs_point_size[ps]->release();
    }
    for (uint32_t fp = 0u; fp < 8u; ++fp) {
        if (old.fs_fp16[fp]) old.fs_fp16[fp]->release();
    }
    for (uint32_t nd = 0u; nd < 2u; ++nd) {
        for (uint32_t ab = 0u; ab < 15u; ++ab) {
            if (old.fs_adv_blend[nd][ab]) old.fs_adv_blend[nd][ab]->release();
        }
        if (old.fs_a2c[nd]) old.fs_a2c[nd]->release();
    }
    if (old.fs_no_depth) old.fs_no_depth->release();
    for (auto& lk : old.fs_logic_op) {
        if (lk.second) lk.second->release();
    }
    {
        const uint64_t retire_after = g_last_committed_tl.load(std::memory_order_acquire) + 2u;
        engPipelineCache().purgeProgram(program_key, retire_after);
    }
#else
    (void)vs_function;
    (void)fs_function;
    (void)cs_function;
#endif
}

void mglRenderRegisterProgramLodBiasFunctions(uint64_t program_key,
                                                void* vs_function,
                                                void* fs_function) {
    if (program_key == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* vs = static_cast<MTL::Function*>(vs_function);
    auto* fs = static_cast<MTL::Function*>(fs_function);
    if (vs) vs->retain();
    if (fs) fs->retain();
    EngineProgramFunctions old{};
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            if (vs) {
                old.vs_lod_bias = it->second.vs_lod_bias;
                it->second.vs_lod_bias = vs;
            }
            if (fs) {
                old.fs_lod_bias = it->second.fs_lod_bias;
                it->second.fs_lod_bias = fs;
            }
        } else {
            EngineProgramFunctions entry{};
            entry.vs_lod_bias = vs;
            entry.fs_lod_bias = fs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old.vs_lod_bias) old.vs_lod_bias->release();
    if (old.fs_lod_bias) old.fs_lod_bias->release();
#else
    (void)vs_function;
    (void)fs_function;
#endif
}

void mglRenderRegisterProgramReductionFunctionsEx(uint64_t program_key,
                                                    void* vs_function,
                                                    void* fs_function,
                                                    int vs_lod_bias,
                                                    int fs_lod_bias) {
    if (program_key == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* vs = static_cast<MTL::Function*>(vs_function);
    auto* fs = static_cast<MTL::Function*>(fs_function);
    if (vs) vs->retain();
    if (fs) fs->retain();
    const uint32_t vslot = vs_lod_bias ? 1u : 0u;
    const uint32_t fslot = fs_lod_bias ? 1u : 0u;
    EngineProgramFunctions old{};
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            if (vs) {
                old.vs_reduction[vslot] = it->second.vs_reduction[vslot];
                it->second.vs_reduction[vslot] = vs;
            }
            if (fs) {
                old.fs_reduction[fslot] = it->second.fs_reduction[fslot];
                it->second.fs_reduction[fslot] = fs;
            }
        } else {
            EngineProgramFunctions entry{};
            entry.vs_reduction[vslot] = vs;
            entry.fs_reduction[fslot] = fs;
            reg.entries.emplace(program_key, entry);
        }
    }
    for (uint32_t lb = 0u; lb < 2u; ++lb) {
        if (old.vs_reduction[lb]) old.vs_reduction[lb]->release();
        if (old.fs_reduction[lb]) old.fs_reduction[lb]->release();
    }
#else
    (void)vs_function;
    (void)fs_function;
    (void)vs_lod_bias;
    (void)fs_lod_bias;
#endif
}

void mglRenderRegisterProgramReductionFunctions(uint64_t program_key,
                                                  void* vs_function,
                                                  void* fs_function) {
    mglRenderRegisterProgramReductionFunctionsEx(
        program_key, vs_function, fs_function, 0, 0);
}

void mglRenderRegisterProgramAdvancedBlendFunction(uint64_t program_key,
                                                   uint32_t eq_index,
                                                   int no_frag_depth,
                                                   void* fs_blend_fn) {
    if (program_key == 0u || eq_index >= 15u || !fs_blend_fn) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint32_t nd = no_frag_depth ? 1u : 0u;
    auto* fs = static_cast<MTL::Function*>(fs_blend_fn);
    fs->retain();
    MTL::Function* old_fn = nullptr;
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old_fn = it->second.fs_adv_blend[nd][eq_index];
            it->second.fs_adv_blend[nd][eq_index] = fs;
        } else {
            EngineProgramFunctions entry{};
            entry.fs_adv_blend[nd][eq_index] = fs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old_fn) old_fn->release();
#else
    (void)eq_index;
    (void)no_frag_depth;
    (void)fs_blend_fn;
#endif
}

void mglRenderRegisterProgramNoFragDepthFunction(uint64_t program_key,
                                                   void* fs_no_depth_fn) {
    if (program_key == 0u || !fs_no_depth_fn) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* fs = static_cast<MTL::Function*>(fs_no_depth_fn);
    fs->retain();
    MTL::Function* old_fn = nullptr;
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old_fn = it->second.fs_no_depth;
            it->second.fs_no_depth = fs;
        } else {
            EngineProgramFunctions entry{};
            entry.fs_no_depth = fs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old_fn) old_fn->release();
#else
    (void)fs_no_depth_fn;
#endif
}

void mglRenderRegisterProgramAlphaToCoverageFunction(uint64_t program_key,
                                                     int no_frag_depth,
                                                     void* fs_a2c_fn) {
    if (program_key == 0u || !fs_a2c_fn) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint32_t nd = no_frag_depth ? 1u : 0u;
    auto* fs = static_cast<MTL::Function*>(fs_a2c_fn);
    fs->retain();
    MTL::Function* old_fn = nullptr;
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old_fn = it->second.fs_a2c[nd];
            it->second.fs_a2c[nd] = fs;
        } else {
            EngineProgramFunctions entry{};
            entry.fs_a2c[nd] = fs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old_fn) old_fn->release();
#else
    (void)no_frag_depth;
    (void)fs_a2c_fn;
#endif
}

void mglRenderRegisterProgramPointSizeFunction(uint64_t program_key,
                                               int vs_lod_bias,
                                               int vs_reduction,
                                               void* vs_ps_fn) {
    if (program_key == 0u || !vs_ps_fn) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint32_t idx =
        (vs_lod_bias ? 1u : 0u) | (vs_reduction ? 2u : 0u);
    auto* vs = static_cast<MTL::Function*>(vs_ps_fn);
    vs->retain();
    MTL::Function* old_fn = nullptr;
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old_fn = it->second.vs_point_size[idx];
            it->second.vs_point_size[idx] = vs;
        } else {
            EngineProgramFunctions entry{};
            entry.vs_point_size[idx] = vs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old_fn) old_fn->release();
#else
    (void)vs_lod_bias;
    (void)vs_reduction;
    (void)vs_ps_fn;
#endif
}

void mglRenderRegisterProgramFp16ColorOutFunction(uint64_t program_key,
                                                  uint32_t combo_mask,
                                                  void* fs_fp16_fn) {
    if (program_key == 0u || !fs_fp16_fn) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint32_t idx = combo_mask & 7u;
    auto* fs = static_cast<MTL::Function*>(fs_fp16_fn);
    fs->retain();
    MTL::Function* old_fn = nullptr;
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old_fn = it->second.fs_fp16[idx];
            it->second.fs_fp16[idx] = fs;
        } else {
            EngineProgramFunctions entry{};
            entry.fs_fp16[idx] = fs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old_fn) old_fn->release();
#else
    (void)combo_mask;
    (void)fs_fp16_fn;
#endif
}

void mglRenderRegisterProgramLogicOpFunction(uint64_t program_key,
                                             uint64_t logic_op_key,
                                             void* fs_logic_op_fn) {
    if (program_key == 0u || logic_op_key == 0u || !fs_logic_op_fn) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* fs = static_cast<MTL::Function*>(fs_logic_op_fn);
    fs->retain();
    MTL::Function* old_fn = nullptr;
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto& entry = reg.entries[program_key];
        auto lit = entry.fs_logic_op.find(logic_op_key);
        if (lit != entry.fs_logic_op.end()) {
            old_fn = lit->second;
            lit->second = fs;
        } else {
            entry.fs_logic_op.emplace(logic_op_key, fs);
        }
    }
    if (old_fn) old_fn->release();
#else
    (void)logic_op_key;
    (void)fs_logic_op_fn;
#endif
}

void mglRenderSetProgramComputeLocalSize(uint64_t program_key,
                                           uint32_t lx,
                                           uint32_t ly,
                                           uint32_t lz,
                                           uint32_t threadgroup_bytes) {
    if (program_key == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    ProgramRegistry& reg = engProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(program_key);
    if (it != reg.entries.end()) {
        it->second.local_size_x = lx ? lx : 1u;
        it->second.local_size_y = ly ? ly : 1u;
        it->second.local_size_z = lz ? lz : 1u;
        it->second.threadgroup_memory_length = threadgroup_bytes;
    }
#else
    (void)lx;
    (void)ly;
    (void)lz;
    (void)threadgroup_bytes;
#endif
}

void* mglRenderMtlDevice(void* renderer_user) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!renderer_user) return nullptr;
    return static_cast<mgl::Renderer*>(renderer_user)->device;
#else
    (void)renderer_user;
    return nullptr;
#endif
}

void mglRenderUnregisterProgramFunctions(uint64_t program_key) {
    if (program_key == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    EngineProgramFunctions old{};
    {
        ProgramRegistry& reg = engProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old = it->second;
            reg.entries.erase(it);
        }
    }
    if (old.vs) old.vs->release();
    if (old.fs) old.fs->release();
    if (old.vs_lod_bias) old.vs_lod_bias->release();
    if (old.fs_lod_bias) old.fs_lod_bias->release();
    for (uint32_t lb = 0u; lb < 2u; ++lb) {
        if (old.vs_reduction[lb]) old.vs_reduction[lb]->release();
        if (old.fs_reduction[lb]) old.fs_reduction[lb]->release();
    }
    for (uint32_t ps = 0u; ps < 4u; ++ps) {
        if (old.vs_point_size[ps]) old.vs_point_size[ps]->release();
    }
    for (uint32_t fp = 0u; fp < 8u; ++fp) {
        if (old.fs_fp16[fp]) old.fs_fp16[fp]->release();
    }
    for (uint32_t nd = 0u; nd < 2u; ++nd) {
        for (uint32_t ab = 0u; ab < 15u; ++ab) {
            if (old.fs_adv_blend[nd][ab]) old.fs_adv_blend[nd][ab]->release();
        }
        if (old.fs_a2c[nd]) old.fs_a2c[nd]->release();
    }
    if (old.fs_no_depth) old.fs_no_depth->release();
    for (auto& lk : old.fs_logic_op) {
        if (lk.second) lk.second->release();
    }
    if (old.cs) old.cs->release();
    {
        const uint64_t retire_after = g_last_committed_tl.load(std::memory_order_acquire) + 2u;
        engPipelineCache().purgeProgram(program_key, retire_after);
    }
#endif
}

void mglRenderSetPendingPresentDrawable(void* drawable) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    engPresentState().set(static_cast<MTL::Drawable*>(drawable));
#else
    (void)drawable;
#endif
}

void mglRenderSetDefaultFramebufferTextures(void* color_tex,
                                              void* depth_tex,
                                              void* stencil_tex) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    engDefaultFBState().set(static_cast<MTL::Texture*>(color_tex),
                           static_cast<MTL::Texture*>(depth_tex),
                           static_cast<MTL::Texture*>(stencil_tex));
#else
    (void)color_tex;
    (void)depth_tex;
    (void)stencil_tex;
#endif
}

void mglRenderSetDefaultFramebufferColorTexture(void* color_tex) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    engDefaultFBState().setColor(static_cast<MTL::Texture*>(color_tex));
#else
    (void)color_tex;
#endif
}

void mglRenderSetDefaultFramebufferFormats(uint32_t color_pf,
                                           uint32_t depth_pf,
                                           uint32_t stencil_pf) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    engDefaultFBState().setFormats(static_cast<MTL::PixelFormat>(color_pf),
                                     static_cast<MTL::PixelFormat>(depth_pf),
                                     static_cast<MTL::PixelFormat>(stencil_pf));
#else
    (void)color_pf;
    (void)depth_pf;
    (void)stencil_pf;
#endif
}

uint64_t mglRenderDefaultFramebufferEpoch(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    return engDefaultFBState().epoch.load(std::memory_order_acquire);
#else
    return 0u;
#endif
}

uint32_t mglRenderGetDrawableResourceId(void* drawable_tex) {
    if (!drawable_tex) return 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    EngineDrawableRidCache& cache = engDrawableRidCache();
    const uint32_t cur_epoch = mglRenderRuntimeEpoch();
    uint32_t old_rid = 0u;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.last_tex == drawable_tex && cache.last_epoch == cur_epoch && cache.last_rid != 0u) {
            return cache.last_rid;
        }
        if (cache.last_epoch == cur_epoch && cache.last_rid != 0u) {
            old_rid = cache.last_rid;
        }
        cache.last_tex = nullptr;
        cache.last_rid = 0u;
    }
    if (old_rid != 0u) {
        mglRenderRetireResource(old_rid);
    }
    const uint32_t rid = mglRenderPublishDistinctResource(
        0u, MGL_RENDER_RES_TEXTURE, drawable_tex);
    if (rid != 0u) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.last_tex = drawable_tex;
        cache.last_epoch = cur_epoch;
        cache.last_rid = rid;
    }
    return rid;
#else
    return 0u;
#endif
}

void mglRenderGetDefaultFramebufferSize(uint32_t* out_width,
                                          uint32_t* out_height) {
    if (out_width) *out_width = 0u;
    if (out_height) *out_height = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    engDefaultFBState().getSize(out_width, out_height);
#endif
}

uint32_t mglRenderGetDefaultFramebufferColorPixelFormat(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    return static_cast<uint32_t>(engDefaultFBState().colorPixelFormat());
#else
    return 0u;
#endif
}

uint64_t mglRenderUploadSliceCacheEpoch(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    return g_upload_slice_cache_epoch.load(std::memory_order_acquire);
#else
    return 1u;
#endif
}

void mglRenderInvalidateRepackVertexSlicesForName(uint32_t buffer_name) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (buffer_name != 0u) {
        engRepackSliceCache().invalidateBuffer(buffer_name);
    }
#else
    (void)buffer_name;
#endif
}

bool mglRenderAllocUploadSliceEx(uint32_t size,
                                 uint32_t align,
                                 uint32_t* out_res_id,
                                 uint32_t* out_offset,
                                 void** out_cpu_ptr,
                                 bool* out_is_overflow,
                                 uint64_t* out_cache_epoch,
                                 uint32_t* out_runtime_epoch) {
    if (out_res_id) *out_res_id = 0u;
    if (out_offset) *out_offset = 0u;
    if (out_cpu_ptr) *out_cpu_ptr = nullptr;
    if (out_is_overflow) *out_is_overflow = false;
    if (out_cache_epoch) *out_cache_epoch = 0u;
    if (out_runtime_epoch) *out_runtime_epoch = 0u;
    if (size == 0u) return false;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.runtime && r.device) {
        mglRenderEngineInitLocked(r);
    }
    if (!r.runtime) return false;
    MGLMemoryPool* pool = mglRuntimeMemoryPool(r.runtime);
    MGLResourceTable* tbl = mglRuntimeResources(r.runtime);
    MGLTimeline* tl = mglRuntimeTimeline(r.runtime);
    if (!pool || !tbl) return false;
    if (tl) {
        const MGLTimelineValue completed_tl = mglTimelineCompletedValue(tl);
        if (completed_tl > 0u) {
            mglMemoryPoolReclaim(pool, completed_tl);
        }
    }
    const MGLTimelineValue cur_tl = (tl ? mglTimelineCurrentValue(tl) : 0u) + 1u;
    const uint64_t cache_epoch = g_upload_slice_cache_epoch.load(std::memory_order_acquire);
    const uint32_t runtime_epoch = mglRenderRuntimeEpoch();
    MGLUploadSlice slice{};
    if (!mglMemoryPoolAllocUploadEx(pool, size, align ? align : 16u, cur_tl,
                                    /*retire_overflow_on_pool=*/false, &slice)) {
        return false;
    }
    if (!slice.is_overflow) {
        g_upload_ring_cursor.store(mglMemoryPoolGetUploadCursor(pool),
                                   std::memory_order_release);
    }
    if (!slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
        if (slice.is_overflow && slice.mtl_buffer) {
            static_cast<MTL::Buffer*>(slice.mtl_buffer)->release();
        }
        return false;
    }
    uint32_t res_id = MGL_RESOURCE_ID_INVALID;
    EngineUploadRingRegistry& reg = engUploadRingRegistry();
    if (!slice.is_overflow) {
        std::lock_guard<std::mutex> rlock(reg.mutex);
        auto it = reg.buf_to_id.find(slice.mtl_buffer);
        if (it != reg.buf_to_id.end()) {
            res_id = it->second;
        }
    }
    if (res_id == MGL_RESOURCE_ID_INVALID) {
        res_id = mglResourceTableAlloc(tbl, MGL_RES_BUFFER, slice.mtl_buffer,
                                       slice.offset + slice.size, true);
        if (slice.is_overflow) {
            /* MGLResourceTable retained its own ref on success; drop the
             * one-shot allocation ref from MGLMemoryPool either way. */
            static_cast<MTL::Buffer*>(slice.mtl_buffer)->release();
            if (res_id == MGL_RESOURCE_ID_INVALID) return false;
            (void)engPendingOverflowRetireQueue().push(res_id);
        } else {
            if (res_id == MGL_RESOURCE_ID_INVALID) return false;
            std::lock_guard<std::mutex> rlock(reg.mutex);
            reg.buf_to_id.emplace(slice.mtl_buffer, res_id);
        }
    }
    if (out_res_id) *out_res_id = res_id;
    if (out_offset) *out_offset = static_cast<uint32_t>(slice.offset);
    if (out_cpu_ptr) *out_cpu_ptr = slice.cpu_ptr;
    if (out_is_overflow) *out_is_overflow = slice.is_overflow;
    if (out_cache_epoch) *out_cache_epoch = cache_epoch;
    if (out_runtime_epoch) *out_runtime_epoch = runtime_epoch;
    return true;
#else
    (void)align;
    return false;
#endif
}

bool mglRenderAllocUniformSlice(uint32_t size,
                                  uint32_t align,
                                  uint32_t* out_res_id,
                                  uint32_t* out_offset,
                                  void** out_cpu_ptr) {
    return mglRenderAllocUploadSliceEx(size, align, out_res_id, out_offset,
                                       out_cpu_ptr, nullptr, nullptr, nullptr);
}

void mglRenderSetMaxShaderCompilerThreads(uint32_t count) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (rt) {
        MGLCompileService* svc = mglRuntimeCompiler(rt);
        if (svc) mglCompileServiceSetMaxThreads(svc, count);
    }
#else
    (void)count;
#endif
}

bool mglRenderQueryIsCommitted(uint32_t ticket) {
    if (ticket == 0u) return false;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    EngineQueryPool& pool = engQueryPool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    auto it = pool.records.find(ticket);
    if (it == pool.records.end()) return false;
    return it->second.committed || it->second.value_ready;
#else
    return false;
#endif
}

bool mglRenderQueryPoll(uint32_t ticket,
                          bool wait,
                          bool* out_ready,
                          uint64_t* out_value) {
    if (out_ready) *out_ready = false;
    if (out_value) *out_value = 0u;
    if (ticket == 0u) return false;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    EngineQueryPool& pool = engQueryPool();
    for (int attempt = 0; attempt < 2; ++attempt) {
        uint64_t wait_tl = 0u;
        bool need_drain = false;
        {
            std::lock_guard<std::mutex> lock(pool.mutex);
            auto it = pool.records.find(ticket);
            if (it == pool.records.end()) {
                return false;
            }
            EngineQueryRecord& rec = it->second;
            if (!rec.ended) {
                return true;
            }
            if (rec.value_ready) {
                if (out_ready) *out_ready = true;
                if (out_value) *out_value = rec.cached_result;
                pool.records.erase(it);
                return true;
            }
            if (!rec.committed) {
                if (!wait || attempt > 0) {
                    return true;
                }
                need_drain = true;
            } else {
                wait_tl = rec.done_tl;
                MGLTimeline* tl = nullptr;
                {
                    mgl::Renderer& r = mgl::renderer();
                    std::lock_guard<std::mutex> rlock(r.mutex);
                    tl = r.runtime ? mglRuntimeTimeline(r.runtime) : nullptr;
                }
                const uint64_t completed = tl ? mglTimelineCompletedValue(tl) : wait_tl;
                if (wait_tl > 0u && tl && completed < wait_tl) {
                    if (!wait || attempt > 0) {
                        return true;
                    }
                } else {
                    uint64_t sum = 0u;
                    if (pool.vis_buf) {
                        const auto* words =
                            static_cast<const uint64_t*>(pool.vis_buf->contents());
                        if (words) {
                            for (uint32_t slot : rec.slots) {
                                if (slot < EngineQueryPool::kMaxVisSlots) {
                                    sum += words[slot];
                                }
                            }
                        }
                    }
                    if (out_ready) *out_ready = true;
                    if (out_value) *out_value = sum;
                    pool.records.erase(it);
                    return true;
                }
            }
        }
        if (need_drain) {
            mglRenderDrain();
        } else if (wait_tl > 0u) {
            MGLTimeline* tl = nullptr;
            {
                mgl::Renderer& r = mgl::renderer();
                std::lock_guard<std::mutex> rlock(r.mutex);
                tl = r.runtime ? mglRuntimeTimeline(r.runtime) : nullptr;
            }
            if (tl) {
                mglRenderWaitTimeline(tl, wait_tl);
            }
        }
    }
    return true;
#else
    (void)wait;
    return false;
#endif
}

void mglRenderQueryRelease(uint32_t ticket) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    engQueryPool().releaseTicket(ticket);
#else
    (void)ticket;
#endif
}

namespace {

struct EngineCullNote {
    void* buffer = nullptr;
    uint32_t first_instance = 0;
    uint32_t instance_stride = 0;
    uint32_t distance_count = 0;
    void* index_plan = nullptr;
    void* index_buf = nullptr;
};

constexpr uint32_t kCullNotes = 8u;
EngineCullNote g_cull_notes[kCullNotes];
uint32_t g_cull_w = 0;
uint32_t g_cull_r = 0;
std::mutex g_cull_mu;

void engCullRelease(void* buffer) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (buffer) static_cast<MTL::Buffer*>(buffer)->release();
#else
    (void)buffer;
#endif
}

void engCullReleasePlan(void* plan) {
    if (!plan) return;
    auto* typed = static_cast<MGLCullDistanceIndexPlan*>(plan);
    mglRenderDestroyCullDistanceIndexPlan(&typed);
}

}  // namespace

}  // extern "C"

namespace {

template <typename T, uint32_t N = 64u>
struct EngineLockedRing {
    T slots[N];
    uint32_t w = 0u;
    uint32_t r = 0u;
    std::mutex mu;

    void push(const T& item) {
        std::lock_guard<std::mutex> lock(mu);
        if (w - r >= N) r++;
        slots[w % N] = item;
        w++;
    }

    bool pop(T& out) {
        std::lock_guard<std::mutex> lock(mu);
        if (r == w) return false;
        out = slots[r % N];
        r++;
        return true;
    }
};

EngineLockedRing<uint32_t> g_base_ring;

}  // namespace

extern "C" {

void mglRenderNoteMeshBase(uint32_t base_instance) {
    g_base_ring.push(base_instance);
}

int mglRenderTakeMeshBase(uint32_t *base_instance) {
    return (base_instance && g_base_ring.pop(*base_instance)) ? 1 : 0;
}

void mglRenderNoteCullCapture(void* buffer, uint32_t first_instance,
                                uint32_t instance_stride,
                                uint32_t distance_count, void* index_plan,
                                void* index_buf) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (buffer) static_cast<MTL::Buffer*>(buffer)->retain();
#endif
    std::lock_guard<std::mutex> lock(g_cull_mu);
    if (g_cull_w - g_cull_r >= kCullNotes) {
        EngineCullNote& old = g_cull_notes[g_cull_r % kCullNotes];
        engCullRelease(old.buffer);
        engCullReleasePlan(old.index_plan);
        g_cull_r++;
    }
    EngineCullNote& n = g_cull_notes[g_cull_w % kCullNotes];
    n.buffer = buffer;
    n.first_instance = first_instance;
    n.instance_stride = instance_stride;
    n.distance_count = distance_count;
    n.index_plan = index_plan;
    n.index_buf = index_buf;
    g_cull_w++;
}

void* mglRenderGetResourceHandle(uint32_t resource_id) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (resource_id == MGL_RESOURCE_ID_INVALID) return nullptr;
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    MGLResourceTable* tbl = rt ? mglRuntimeResources(rt) : nullptr;
    return tbl ? mglResourceTableGetObject(tbl, resource_id) : nullptr;
#else
    (void)resource_id;
    return nullptr;
#endif
}

bool mglRenderConvertVertexBufferSlice(void* source_buffer,
                                         const void* conversion,
                                         uint32_t* out_res_id,
                                         uint32_t* out_offset,
                                         uint32_t* out_stride) {
    if (out_res_id) *out_res_id = 0u;
    if (out_offset) *out_offset = 0u;
    if (out_stride) *out_stride = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!source_buffer || !conversion || !out_res_id || !out_offset || !out_stride) {
        return false;
    }
    return mglRenderConvertVertexBufferResourceOrSlice(
        static_cast<Buffer*>(source_buffer),
        static_cast<const MGLRenderVertexConversion*>(conversion),
        /*tightRepackPreserved=*/true,
        out_res_id, out_offset, out_stride);
#else
    (void)source_buffer; (void)conversion;
    return false;
#endif
}

bool mglRenderRepackAlignedVertexSlice(void* source_buffer,
                                         uint64_t binding_offset,
                                         uint32_t relative_offset,
                                         uint32_t src_stride,
                                         uint32_t elem_bytes,
                                         uint32_t* out_res_id,
                                         uint32_t* out_offset,
                                         uint32_t* out_stride) {
    if (out_res_id) *out_res_id = 0u;
    if (out_offset) *out_offset = 0u;
    if (out_stride) *out_stride = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!source_buffer || src_stride == 0u || elem_bytes == 0u ||
        !out_res_id || !out_offset || !out_stride) {
        return false;
    }
    auto* buf = static_cast<Buffer*>(source_buffer);
    const uint8_t* src = nullptr;
    size_t src_len = 0u;
    const bool shadow_authoritative =
        buf->data.buffer_data != 0 && buf->size > 0 &&
        (buf->cpu_shadow_pending ||
         (!buf->gpu_write_target && mglRenderBufferOwnsCPUStorage(buf) == 0));
    if (shadow_authoritative) {
        src = reinterpret_cast<const uint8_t*>(buf->data.buffer_data);
        src_len = static_cast<size_t>(buf->size);
    } else if (void* mtl = mglBufferMtl(buf)) {
        auto* mb = static_cast<MTL::Buffer*>(mtl);
        src = static_cast<const uint8_t*>(mb->contents());
        const size_t mtl_len = static_cast<size_t>(mb->length());
        src_len = (buf->size > 0 && static_cast<size_t>(buf->size) < mtl_len)
            ? static_cast<size_t>(buf->size)
            : mtl_len;
    } else if (buf->data.buffer_data && buf->size > 0) {
        src = reinterpret_cast<const uint8_t*>(buf->data.buffer_data);
        src_len = static_cast<size_t>(buf->size);
    }
    if (!src || binding_offset >= src_len) return false;
    const size_t avail = src_len - static_cast<size_t>(binding_offset);
    if (relative_offset + elem_bytes > avail) return false;

    const bool version_eligible =
        buf->name != 0u &&
        shadow_authoritative &&
        !(mglBufferStorageIsPersistent(buf->storage_flags) && buf->mapped) &&
        !buf->gpu_write_target;
    EngineRepackSliceKey cache_key{};
    if (version_eligible) {
        cache_key.buffer_name = buf->name;
        cache_key.relative_offset = relative_offset;
        cache_key.src_stride = src_stride;
        cache_key.elem_bytes = elem_bytes;
        cache_key.content_version = buf->content_version;
        cache_key.binding_offset = binding_offset;
        cache_key.src_len = static_cast<uint64_t>(src_len);
        const uint64_t cur_epoch = mglRenderUploadSliceCacheEpoch();
        const uint32_t cur_rt_epoch = mglRenderRuntimeEpoch();
        if (engRepackSliceCache().lookup(cache_key, cur_epoch, cur_rt_epoch,
                                         out_res_id, out_offset, out_stride)) {
            return true;
        }
    }

    const size_t vcount = 1u + (avail - relative_offset - elem_bytes) / src_stride;
    const uint32_t dst_stride = (elem_bytes + 3u) & ~3u;
    const size_t out_len = vcount * dst_stride;
    if (out_len == 0u || out_len > 0xffffffffu) return false;
    uint32_t res_id = 0u, slice_off = 0u, alloc_rt_epoch = 0u;
    uint64_t alloc_epoch = 0u;
    bool is_overflow = false;
    void* dst = nullptr;
    if (!mglRenderAllocUploadSliceEx(static_cast<uint32_t>(out_len), 16u,
                                     &res_id, &slice_off, &dst,
                                     &is_overflow, &alloc_epoch, &alloc_rt_epoch) ||
        !dst || res_id == 0u) {
        return false;
    }
    const uint8_t* src_p = src + static_cast<size_t>(binding_offset) + relative_offset;
    auto* dst_b = static_cast<uint8_t*>(dst);
    if (elem_bytes == dst_stride) {
        switch (elem_bytes) {
            case 4u:
                for (size_t v = 0; v < vcount; ++v) {
                    std::memcpy(dst_b, src_p, 4u);
                    src_p += src_stride;
                    dst_b += 4u;
                }
                break;
            case 8u:
                for (size_t v = 0; v < vcount; ++v) {
                    std::memcpy(dst_b, src_p, 8u);
                    src_p += src_stride;
                    dst_b += 8u;
                }
                break;
            case 12u:
                for (size_t v = 0; v < vcount; ++v) {
                    std::memcpy(dst_b, src_p, 12u);
                    src_p += src_stride;
                    dst_b += 12u;
                }
                break;
            case 16u:
                for (size_t v = 0; v < vcount; ++v) {
                    std::memcpy(dst_b, src_p, 16u);
                    src_p += src_stride;
                    dst_b += 16u;
                }
                break;
            default:
                for (size_t v = 0; v < vcount; ++v) {
                    std::memcpy(dst_b, src_p, elem_bytes);
                    src_p += src_stride;
                    dst_b += dst_stride;
                }
                break;
        }
    } else {
        const size_t pad_bytes = dst_stride - elem_bytes;
        for (size_t v = 0; v < vcount; ++v) {
            std::memcpy(dst_b, src_p, elem_bytes);
            std::memset(dst_b + elem_bytes, 0, pad_bytes);
            src_p += src_stride;
            dst_b += dst_stride;
        }
    }
    if (version_eligible && !is_overflow) {
        engRepackSliceCache().insert(cache_key, alloc_epoch, alloc_rt_epoch,
                                     res_id, slice_off, dst_stride);
    }
    *out_res_id = res_id;
    *out_offset = slice_off;
    *out_stride = dst_stride;
    return true;
#else
    (void)source_buffer; (void)binding_offset; (void)relative_offset;
    (void)src_stride; (void)elem_bytes;
    return false;
#endif
}

bool mglRenderInterleaveVertexBindings(
    const MGLRenderInterleaveSource* sources,
    uint32_t count,
    uint32_t* out_res_id,
    uint32_t* out_offset,
    uint32_t* out_stride) {
    if (out_res_id) *out_res_id = 0u;
    if (out_offset) *out_offset = 0u;
    if (out_stride) *out_stride = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!sources || count == 0u || !out_res_id || !out_offset || !out_stride) {
        return false;
    }
    struct ResolvedSrc {
        const uint8_t* ptr = nullptr;
        size_t len = 0u;
        size_t avail_verts = 0u;
    };
    std::vector<ResolvedSrc> resolved(count);
    size_t max_verts = 0u;
    uint32_t dst_stride = 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        const MGLRenderInterleaveSource& s = sources[k];
        if (s.elem_bytes == 0u) continue;
        const uint32_t end_off = (s.dst_rel_offset + s.elem_bytes + 3u) & ~3u;
        if (end_off > dst_stride) dst_stride = end_off;
        void* raw = mglRenderGetResourceHandle(s.buffer_id);
        if (!raw) continue;
        auto* mb = static_cast<MTL::Buffer*>(raw);
        const uint8_t* ptr = static_cast<const uint8_t*>(mb->contents());
        const size_t len = static_cast<size_t>(mb->length());
        if (!ptr || s.offset > len) continue;
        const size_t after_off = len - static_cast<size_t>(s.offset);
        if (s.relative_offset > after_off ||
            s.elem_bytes > after_off - s.relative_offset) {
            continue;
        }
        const size_t rem = after_off - s.relative_offset - s.elem_bytes;
        const size_t avail_verts =
            (s.stride == 0u) ? 1u : (1u + rem / s.stride);
        resolved[k].ptr = ptr + static_cast<size_t>(s.offset) + s.relative_offset;
        resolved[k].len = len;
        resolved[k].avail_verts = avail_verts;
        if (avail_verts > max_verts) max_verts = avail_verts;
    }
    if (max_verts == 0u || dst_stride == 0u) return false;
    if (max_verts > static_cast<size_t>(0xffffffffu) / dst_stride) return false;
    const uint32_t out_len = static_cast<uint32_t>(max_verts * dst_stride);
    uint32_t res_id = 0u, slice_off = 0u, alloc_rt_epoch = 0u;
    uint64_t alloc_epoch = 0u;
    bool is_overflow = false;
    void* dst_raw = nullptr;
    if (!mglRenderAllocUploadSliceEx(out_len, 16u,
                                     &res_id, &slice_off, &dst_raw,
                                     &is_overflow, &alloc_epoch, &alloc_rt_epoch) ||
        !dst_raw || res_id == 0u) {
        return false;
    }
    auto* dst = static_cast<uint8_t*>(dst_raw);
    std::memset(dst, 0, out_len);
    for (uint32_t k = 0u; k < count; ++k) {
        const MGLRenderInterleaveSource& s = sources[k];
        const ResolvedSrc& rs = resolved[k];
        if (!rs.ptr || rs.avail_verts == 0u || s.elem_bytes == 0u) continue;
        if (s.stride == 0u) {
            for (size_t v = 0u; v < max_verts; ++v) {
                std::memcpy(dst + v * dst_stride + s.dst_rel_offset,
                            rs.ptr, s.elem_bytes);
            }
        } else {
            const uint8_t* sp = rs.ptr;
            uint8_t* dp = dst + s.dst_rel_offset;
            for (size_t v = 0u; v < rs.avail_verts; ++v) {
                std::memcpy(dp, sp, s.elem_bytes);
                sp += s.stride;
                dp += dst_stride;
            }
        }
    }
    *out_res_id = res_id;
    *out_offset = slice_off;
    *out_stride = dst_stride;
    return true;
#else
    (void)sources; (void)count;
    return false;
#endif
}

void* mglRenderRunVsCaptureWithIndices(void* vs_program,
                                        uint32_t variant_kind,
                                        const void* vtx_block,
                                        const void* res_block,
                                        const void* uni_block,
                                        const void* prog_block,
                                        uint64_t capture_size,
                                        const void* slot29_params,
                                        uint32_t slot29_bytes,
                                        uint32_t indexed,
                                        uint32_t first,
                                        uint32_t count,
                                        uint32_t index_type,
                                        uint64_t index_offset,
                                        int32_t base_vertex,
                                        uint32_t instances,
                                        uint32_t base_instance,
                                        uint32_t draw_id,
                                        uint32_t wait_for_cpu,
                                        const uint32_t* override_indices,
                                        uint32_t override_index_count) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!vs_program || !vtx_block || capture_size == 0u || count == 0u ||
        instances == 0u || !slot29_params || slot29_bytes == 0u) {
        return nullptr;
    }
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (!rt || !r.device || !r.packetQueue) return nullptr;
    MGLResourceTable* res_tbl = mglRuntimeResources(rt);
    MGLTimeline* tl = mglRuntimeTimeline(rt);
    if (!res_tbl || !tl) return nullptr;

    /* Submit any previously recorded v2 packets before opening the capture CB so
     * FIFO ordering on r.packetQueue guarantees visibility of prior GPU/upload work. */
    mglRuntimeDrain(rt);

    EngineAutoreleaseScope arp;
    auto* prog_obj = static_cast<Program*>(vs_program);
    void* fn_raw = mglRenderEnsureStageVariantFunction(
        prog_obj, _VERTEX_SHADER,
        mglShaderVariantKeyMake(static_cast<MGLShaderVariantKind>(variant_kind), 0u),
        nullptr, 0u);
    auto* vs_fn = static_cast<MTL::Function*>(fn_raw);
    if (!vs_fn) return nullptr;

    const auto* vtx = static_cast<const MGLBlockVertexInput*>(vtx_block);
    const auto* rb = static_cast<const MGLBlockResources*>(res_block);
    const auto* uni = static_cast<const MGLBlockUniforms*>(uni_block);
    const auto* pblk = static_cast<const MGLBlockProgram*>(prog_block);

    const uint64_t pkey = pblk ? (pblk->executable_id[0] ? pblk->executable_id[0] : pblk->content_hash) : 0ull;
    MTL::RenderPipelineState* pso =
        engResolveCapturePSO(r.device, vs_fn, pkey, vtx, variant_kind);
    MTL::Texture* dummy_rt = engGetCaptureDummyRT(r.device);
    if (!pso || !dummy_rt) return nullptr;

    MTL::Buffer* capture =
        r.device->newBuffer(static_cast<NS::UInteger>(capture_size),
                            MTL::ResourceStorageModeShared);
    if (!capture) return nullptr;
    if (capture->contents()) {
        std::memset(capture->contents(), 0, static_cast<size_t>(capture_size));
    }

    MTL::Buffer* ibo_mtl = nullptr;
    MTL::Buffer* widened_ibo = nullptr;
    uint32_t mtl_idx_type = 0u; /* UInt16 */
    uint64_t draw_idx_off = index_offset;
    uint32_t draw_count = count;
    if (indexed) {
        if (override_indices && override_index_count > 0u) {
            widened_ibo = r.device->newBuffer(
                static_cast<NS::UInteger>(override_index_count) * sizeof(uint32_t),
                MTL::ResourceStorageModeShared);
            if (!widened_ibo || !widened_ibo->contents()) {
                if (widened_ibo) widened_ibo->release();
                capture->release();
                return nullptr;
            }
            std::memcpy(widened_ibo->contents(), override_indices,
                        static_cast<size_t>(override_index_count) * sizeof(uint32_t));
            ibo_mtl = widened_ibo;
            draw_idx_off = 0u;
            mtl_idx_type = 1u; /* UInt32 */
            draw_count = override_index_count;
        } else {
            if (vtx->element_buffer_id == MGL_RESOURCE_ID_INVALID) {
                capture->release();
                return nullptr;
            }
            ibo_mtl = static_cast<MTL::Buffer*>(
                mglResourceTableGetObject(res_tbl, vtx->element_buffer_id));
            if (!ibo_mtl) {
                capture->release();
                return nullptr;
            }
            if (index_type == 0x1401u /* GL_UNSIGNED_BYTE */) {
                const uint8_t* src_b = static_cast<const uint8_t*>(ibo_mtl->contents());
                if (!src_b || index_offset + count > ibo_mtl->length()) {
                    capture->release();
                    return nullptr;
                }
                widened_ibo = r.device->newBuffer(static_cast<NS::UInteger>(count) * 2u,
                                                  MTL::ResourceStorageModeShared);
                if (!widened_ibo || !widened_ibo->contents()) {
                    if (widened_ibo) widened_ibo->release();
                    capture->release();
                    return nullptr;
                }
                auto* dst16 = static_cast<uint16_t*>(widened_ibo->contents());
                for (uint32_t i = 0u; i < count; ++i) dst16[i] = src_b[index_offset + i];
                ibo_mtl = widened_ibo;
                draw_idx_off = 0u;
                mtl_idx_type = 0u;
            } else if (index_type == 0x1405u /* GL_UNSIGNED_INT */) {
                mtl_idx_type = 1u;
            } else {
                mtl_idx_type = 0u;
            }
        }
    }

    MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
    if (!rp) {
        if (widened_ibo) widened_ibo->release();
        capture->release();
        return nullptr;
    }
    auto* ca = rp->colorAttachments()->object(0);
    ca->setTexture(dummy_rt);
    ca->setLoadAction(MTL::LoadActionDontCare);
    ca->setStoreAction(MTL::StoreActionDontCare);

    MTL::CommandBuffer* cb = r.packetQueue->commandBuffer();
    if (!cb) {
        rp->release();
        if (widened_ibo) widened_ibo->release();
        capture->release();
        return nullptr;
    }
    MTL::RenderCommandEncoder* renc = cb->renderCommandEncoder(rp);
    rp->release();
    if (!renc) {
        if (widened_ibo) widened_ibo->release();
        capture->release();
        return nullptr;
    }

    MGLEncoderShadow cshadow{};
    mglEncoderShadowReset(&cshadow, renc);
    mglEncoderShadowSetPSO(&cshadow, pso);
    renc->setViewport(MTL::Viewport{0.0, 0.0, 1.0, 1.0, 0.0, 1.0});

    for (uint32_t i = 0u; i < MGL_ABI_MAX_VERTEX_BINDINGS; ++i) {
        const uint32_t mslot = engMetalSlotForVertexBinding(i, true);
        if (mslot >= MGL_SHADOW_MAX_BUFFERS) continue;
        if (vtx->bindings[i].buffer_id != MGL_RESOURCE_ID_INVALID) {
            void* mb = mglResourceTableGetObject(res_tbl, vtx->bindings[i].buffer_id);
            if (mb) {
                mglEncoderShadowSetBuffer(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                                          mslot, mb, vtx->bindings[i].offset);
            }
        }
    }
    if (rb) {
        bool need_wrap = false;
        const uint32_t tc = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
            ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
        uint64_t vs_smp_ids[32] = {};
        uint32_t vs_smp_count = 0u;
        uint64_t vs_first_smp_id = 0u;
        for (uint32_t i = 0u; i < tc; ++i) {
            const MGLTextureBindingSlot& ts = rb->texture_slots[i];
            if (ts.stage != MGL_ABI_STAGE_VS) continue;
            if (ts.flags & MGL_ABI_TEX_FLAG_WRAP_TABLE) need_wrap = true;
            if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
                void* mt = mglResourceTableGetObject(res_tbl, ts.texture_id);
                if (mt) mglEncoderShadowSetTexture(&cshadow, MGL_SHADOW_STAGE_VERTEX, ts.metal_slot, mt);
            }
            if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
                void* ms = mglResourceTableGetObject(res_tbl, ts.sampler_id);
                if (ms) {
                    const uint32_t sslot = ts.sampler_slot;
                    if (sslot < MGL_SHADOW_MAX_SAMPLERS) {
                        mglEncoderShadowSetSampler(&cshadow, MGL_SHADOW_STAGE_VERTEX, sslot, ms);
                    }
                    if (sslot < 32u) {
                        const uint64_t sid = static_cast<MTL::SamplerState*>(ms)->gpuResourceID()._impl;
                        vs_smp_ids[sslot] = sid;
                        if (vs_first_smp_id == 0u) vs_first_smp_id = sid;
                        if (sslot + 1u > vs_smp_count) vs_smp_count = sslot + 1u;
                    }
                }
            }
        }
        if (vs_smp_count > MGL_SHADOW_MAX_SAMPLERS) {
            for (uint32_t k = 0u; k < vs_smp_count; ++k) {
                if (vs_smp_ids[k] == 0u) vs_smp_ids[k] = vs_first_smp_id;
            }
            mglEncoderShadowSetBytes(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                                     MGL_ABI_SAMPLER_TABLE_BUFFER_INDEX,
                                     vs_smp_ids, vs_smp_count * sizeof(uint64_t));
        }
        const uint32_t bc = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
            ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
        for (uint32_t i = 0u; i < bc; ++i) {
            const MGLBufferBindingSlot& bs = rb->buffer_slots[i];
            if (bs.stage != MGL_ABI_STAGE_VS) continue;
            if (bs.metal_slot == kMGLCullDistanceVertexBufferIndex ||
                bs.metal_slot == kMGLCullDistanceParamsBufferIndex) continue;
            if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
                void* mb = mglResourceTableGetObject(res_tbl, bs.buffer_id);
                if (mb) mglEncoderShadowSetBuffer(&cshadow, MGL_SHADOW_STAGE_VERTEX, bs.metal_slot, mb, bs.offset);
            }
        }
        if (need_wrap) {
            mglEncoderShadowSetBytes(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                                     MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX,
                                     rb->sampler_wrap_vs,
                                     sizeof(MGLSamplerWrapSlot) * MGL_SAMPLER_WRAP_SLOT_COUNT);
        }
    }
    if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID && uni->vs_size > 0u) {
        void* mu = mglResourceTableGetObject(res_tbl, uni->arena_buffer_id);
        if (mu) {
            mglEncoderShadowSetBuffer(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                                      MGL_SHADOW_MAX_BUFFERS - 1u, mu, uni->vs_offset);
        }
    }
    if (pblk && (pblk->flags & (1u << 16)) != 0u) {
        void* bh = mglRenderBindBindlessHeap(&r, renc);
        if (bh) {
            mglEncoderShadowSetBuffer(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                                      kMGLBindlessHeapBufferIndex, bh, 0u);
        }
    }
    if (pblk && (pblk->flags & (1u << 17)) != 0u) {
        const int32_t dp[2] = {
            static_cast<int32_t>(draw_id), indexed ? base_vertex : 0
        };
        mglEncoderShadowSetBytes(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                                 kMGLShaderDrawParamsBufferIndex, dp, sizeof(dp));
    }

    mglEncoderShadowSetBuffer(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                              kMGLCullDistanceVertexBufferIndex, capture, 0u);
    mglEncoderShadowSetBytes(&cshadow, MGL_SHADOW_STAGE_VERTEX,
                             kMGLCullDistanceParamsBufferIndex,
                             slot29_params, slot29_bytes);

    if (!indexed) {
        mglEncoderShadowDrawPrimitives(&cshadow, 0u /* Point */, first, count,
                                       instances, base_instance);
    } else {
        mglEncoderShadowDrawIndexedPrimitives(&cshadow, 0u /* Point */, draw_count,
                                              mtl_idx_type, ibo_mtl,
                                              draw_idx_off, instances,
                                              base_vertex, base_instance);
    }

    renc->endEncoding();
    if (widened_ibo) widened_ibo->release();

    const MGLTimelineValue sig = mglTimelineAllocValue(tl);
    const bool signaled = (sig > 0u) && mglTimelineEncodeSignal(tl, cb, sig);
    MGLMemoryPool* pool = rt ? mglRuntimeMemoryPool(rt) : nullptr;
    MGLEncodeThread* et = rt ? mglRuntimeEncodeThread(rt) : nullptr;
    const MGLEncodeThreadStats et_stats = et ? mglEncodeThreadGetStats(et) : MGLEncodeThreadStats{};
    if (pool && signaled) {
        mglMemoryPoolMarkRingFenceAt(pool, sig, et_stats.encoded_ring_cursor);
        mglMemoryPoolMarkEncodeRingFence(pool, sig);
    }
    cb->commit();
    if (signaled) {
        g_upload_slice_cache_epoch.fetch_add(1u, std::memory_order_acq_rel);
        mglTimelineMarkSubmitted(tl, sig);
        g_last_committed_tl.store(sig, std::memory_order_release);
    }
    if (wait_for_cpu && signaled) {
        mglRenderWaitTimeline(tl, sig);
    }
    return capture;
#else
    (void)vs_program; (void)variant_kind; (void)vtx_block; (void)res_block;
    (void)uni_block; (void)prog_block; (void)capture_size; (void)slot29_params;
    (void)slot29_bytes; (void)indexed; (void)first; (void)count;
    (void)index_type; (void)index_offset; (void)base_vertex;
    (void)instances; (void)base_instance; (void)draw_id; (void)wait_for_cpu;
    (void)override_indices; (void)override_index_count;
    return nullptr;
#endif
}

void* mglRenderRunVsCapture(void* vs_program,
                              uint32_t variant_kind,
                              const void* vtx_block,
                              const void* res_block,
                              const void* uni_block,
                              const void* prog_block,
                              uint64_t capture_size,
                              const void* slot29_params,
                              uint32_t slot29_bytes,
                              uint32_t indexed,
                              uint32_t first,
                              uint32_t count,
                              uint32_t index_type,
                              uint64_t index_offset,
                              int32_t base_vertex,
                              uint32_t instances,
                              uint32_t base_instance,
                              uint32_t draw_id,
                              uint32_t wait_for_cpu) {
    return mglRenderRunVsCaptureWithIndices(
        vs_program, variant_kind, vtx_block, res_block, uni_block, prog_block,
        capture_size, slot29_params, slot29_bytes, indexed, first, count,
        index_type, index_offset, base_vertex, instances, base_instance,
        draw_id, wait_for_cpu, nullptr, 0u);
}

int mglRenderPrepareCullCapture(void* vs_program,
                                  uint32_t cull_distance_count,
                                  const void* vtx_block,
                                  const void* res_block,
                                  const void* uni_block,
                                  const void* prog_block,
                                  uint32_t gl_mode,
                                  uint32_t indexed,
                                  uint32_t first,
                                  uint32_t count,
                                  uint32_t index_type,
                                  uint64_t index_offset,
                                  int32_t base_vertex,
                                  uint32_t instances,
                                  uint32_t base_instance,
                                  uint32_t restart_enable,
                                  uint32_t restart_index) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!vs_program || !vtx_block || count == 0u || instances == 0u) return 0;
    const auto* vtx = static_cast<const MGLBlockVertexInput*>(vtx_block);
    uint32_t cap_first = first;
    uint32_t cap_count = count;
    void* plan = nullptr;
    void* plan_index = nullptr;
    if (indexed) {
        void* ibo_raw = mglRenderGetResourceHandle(vtx->element_buffer_id);
        auto* ibo = static_cast<MTL::Buffer*>(ibo_raw);
        if (!ibo || !ibo->contents()) return 0;
        const uint32_t elem_w = mglRenderGLIndexElementSize(index_type);
        if (elem_w == 0u || index_offset + (uint64_t)count * elem_w > ibo->length())
            return 0;
        const uint8_t* src = static_cast<const uint8_t*>(ibo->contents()) + index_offset;
        int32_t rfirst = 0;
        uint32_t rcount = 0u;
        if (mglRenderPlanCullDistanceElementRange(
                src, elem_w, count, restart_enable ? 1 : 0, restart_index,
                base_vertex, &rfirst, &rcount) != 0 ||
            rfirst < 0 || rcount == 0u) {
            return 0;
        }
        cap_first = static_cast<uint32_t>(rfirst);
        cap_count = rcount;
        uint64_t prim_count = 0u;
        mgl::Renderer& r = mgl::renderer();
        if (mglRenderCreateCullDistanceIndexPlan(
                r.device, src, index_type, count, gl_mode, 0, 0u,
                static_cast<int64_t>(base_vertex), 0,
                reinterpret_cast<MGLCullDistanceIndexPlan**>(&plan),
                &plan_index, &prim_count) != 0 || !plan) {
            if (plan)
                mglRenderDestroyCullDistanceIndexPlan(
                    reinterpret_cast<MGLCullDistanceIndexPlan**>(&plan));
            return 0;
        }
    }
    uint64_t capture_bytes = 0u;
    if (mglRenderCullDistanceCaptureBytes(cap_first, cap_count, instances,
                                          &capture_bytes) != 0 ||
        capture_bytes == 0u) {
        if (plan)
            mglRenderDestroyCullDistanceIndexPlan(
                reinterpret_cast<MGLCullDistanceIndexPlan**>(&plan));
        return 0;
    }
    MGLCullDistanceEmuParams params{};
    const uint32_t dc = cull_distance_count > 8u ? 8u : cull_distance_count;
    mglRenderFillCullDistanceEmuParams(1u, cap_first, nullptr, 0u, 0u, 32u,
                                       dc, base_instance, cap_count, &params);
    void* cap = mglRenderRunVsCapture(
        vs_program, static_cast<uint32_t>(MGL_VARIANT_CULL_CAPTURE),
        vtx_block, res_block, uni_block, prog_block,
        capture_bytes, &params, sizeof(params),
        0u, cap_first, cap_count, 0u, 0u, 0, instances, base_instance, 0u, 0u);
    if (!cap) {
        if (plan)
            mglRenderDestroyCullDistanceIndexPlan(
                reinterpret_cast<MGLCullDistanceIndexPlan**>(&plan));
        return 0;
    }
    mglRenderNoteCullCapture(cap, base_instance, cap_count,
                               cull_distance_count, plan, plan_index);
    static_cast<MTL::Buffer*>(cap)->release(); /* NoteCullCapture retained it */
    return 1;
#else
    (void)vs_program; (void)cull_distance_count; (void)vtx_block;
    (void)res_block; (void)uni_block; (void)prog_block; (void)gl_mode;
    (void)indexed; (void)first; (void)count; (void)index_type;
    (void)index_offset; (void)base_vertex; (void)instances;
    (void)base_instance; (void)restart_enable; (void)restart_index;
    return 0;
#endif
}

int mglRenderIssueCullArrayDraw(void* shadow_ptr, uint32_t gl_mode,
                                  uint32_t first, uint32_t count,
                                  uint32_t instances, uint32_t base_instance) {
    EngineCullNote note{};
    {
        std::lock_guard<std::mutex> lock(g_cull_mu);
        if (g_cull_r == g_cull_w) return 0;
        note = g_cull_notes[g_cull_r % kCullNotes];
        g_cull_r++;
    }
#ifndef MGL_PLATFORM_SHELL_SMOKE
    struct ReleaseNote {
        void* buffer;
        void* plan;
        ~ReleaseNote() {
            engCullRelease(buffer);
            engCullReleasePlan(plan);
        }
    } release{note.buffer, note.index_plan};
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!note.buffer || !shadow || !shadow->encoder || count == 0u || instances == 0u)
        return 0;
    auto* enc = static_cast<MTL::RenderCommandEncoder*>(shadow->encoder);
    const uint32_t distances =
        note.distance_count > 8u ? 8u : note.distance_count;
    auto bind = [&](uint32_t prim_first, const uint32_t* expl, uint32_t expl_n) {
        enc->setVertexBuffer(static_cast<MTL::Buffer*>(note.buffer), 0u,
                             kMGLCullDistanceVertexBufferIndex);
        MGLCullDistanceEmuParams params;
        mglRenderFillCullDistanceEmuParams(
            mglRenderPrimitiveVertexCountForMode(gl_mode), prim_first, expl,
            expl_n, 0u, 32u, distances, note.first_instance,
            note.instance_stride, &params);
        enc->setVertexBytes(&params, sizeof(params),
                            kMGLCullDistanceParamsBufferIndex);
    };
    void* device = nullptr;
    {
        mgl::Renderer& r = mgl::renderer();
        std::lock_guard<std::mutex> lock(r.mutex);
        device = r.device;
    }
    MGLCullDistanceIndexPlan* plan = nullptr;
    void* index_buf = nullptr;
    uint64_t prim_count = 0u;
    const int rc = mglRenderCreateCullDistanceArrayPlan(
        device, gl_mode, static_cast<int32_t>(first), count, &plan, &index_buf,
        &prim_count);
    if (rc != 0 || !plan) {
        bind(first, nullptr, 0u);
        if (plan) mglRenderDestroyCullDistanceIndexPlan(&plan);
        return 0;
    }
    for (uint64_t i = 0u; i < prim_count; ++i) {
        MGLRenderCullDistancePrimitive prim{};
        if (mglRenderGetCullDistanceIndexPrimitive(plan, i, &prim) != 0) break;
        if (prim.index_count == 0u) {
            bind(prim.vertices[0], nullptr, 0u);
            mglEncoderShadowDrawPrimitives(shadow, prim.primitive_type,
                                           prim.vertices[0], 2u, instances,
                                           base_instance);
        } else if (index_buf) {
            bind(first, prim.vertices, prim.vertex_count);
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, prim.primitive_type, prim.index_count, 1u, index_buf,
                prim.index_buffer_offset, instances, 0, base_instance);
        }
    }
    mglRenderDestroyCullDistanceIndexPlan(&plan);
    return 1;
#else
    (void)shadow_ptr;
    (void)gl_mode;
    (void)first;
    (void)count;
    (void)instances;
    (void)base_instance;
    engCullRelease(note.buffer);
    engCullReleasePlan(note.index_plan);
    return 0;
#endif
}

int mglRenderIssueCullIndexedDraw(void* shadow_ptr, uint32_t gl_mode,
                                    uint32_t instances,
                                    uint32_t base_instance) {
    EngineCullNote note{};
    {
        std::lock_guard<std::mutex> lock(g_cull_mu);
        if (g_cull_r == g_cull_w) return 0;
        note = g_cull_notes[g_cull_r % kCullNotes];
        g_cull_r++;
    }
#ifndef MGL_PLATFORM_SHELL_SMOKE
    struct ReleaseNote {
        void* buffer;
        void* plan;
        ~ReleaseNote() {
            engCullRelease(buffer);
            engCullReleasePlan(plan);
        }
    } release{note.buffer, note.index_plan};
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!note.buffer || !shadow || !shadow->encoder || !note.index_plan ||
        instances == 0u)
        return 0;
    auto* enc = static_cast<MTL::RenderCommandEncoder*>(shadow->encoder);
    const uint32_t distances =
        note.distance_count > 8u ? 8u : note.distance_count;
    auto* plan = static_cast<MGLCullDistanceIndexPlan*>(note.index_plan);
    for (uint64_t i = 0u; i < 1048576u; ++i) {
        MGLRenderCullDistancePrimitive prim{};
        if (mglRenderGetCullDistanceIndexPrimitive(plan, i, &prim) != 0)
            break;
        if (prim.index_count == 0u) {
            enc->setVertexBuffer(static_cast<MTL::Buffer*>(note.buffer), 0u,
                                 kMGLCullDistanceVertexBufferIndex);
            MGLCullDistanceEmuParams params;
            mglRenderFillCullDistanceEmuParams(
                mglRenderPrimitiveVertexCountForMode(gl_mode), prim.vertices[0],
                nullptr, 0u, 0u, 32u, distances, note.first_instance,
                note.instance_stride, &params);
            enc->setVertexBytes(&params, sizeof(params),
                                kMGLCullDistanceParamsBufferIndex);
            mglEncoderShadowDrawPrimitives(shadow, prim.primitive_type,
                                           prim.vertices[0], 2u, instances,
                                           base_instance);
        } else if (note.index_buf) {
            enc->setVertexBuffer(static_cast<MTL::Buffer*>(note.buffer), 0u,
                                 kMGLCullDistanceVertexBufferIndex);
            MGLCullDistanceEmuParams params;
            mglRenderFillCullDistanceEmuParams(
                mglRenderPrimitiveVertexCountForMode(gl_mode), 0u, prim.vertices,
                prim.vertex_count, 0u, 32u, distances, note.first_instance,
                note.instance_stride, &params);
            enc->setVertexBytes(&params, sizeof(params),
                                kMGLCullDistanceParamsBufferIndex);
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, prim.primitive_type, prim.index_count, 1u,
                static_cast<MTL::Buffer*>(note.index_buf),
                prim.index_buffer_offset, instances, 0, base_instance);
        }
    }
    return 1;
#else
    (void)shadow_ptr;
    (void)gl_mode;
    (void)instances;
    (void)base_instance;
    engCullRelease(note.buffer);
    engCullReleasePlan(note.index_plan);
    return 0;
#endif
}

int mglRenderIssueEmulatedArrayDraw(void* renderer_user,
                                      void* shadow_ptr,
                                      void* memory_pool_ptr,
                                      void* timeline_ptr,
                                      uint32_t gl_mode,
                                      uint32_t first,
                                      uint32_t count,
                                      uint32_t instances,
                                      uint32_t base_instance) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!shadow || !shadow->encoder) return 0;
    void* device = mglRenderMtlDevice(renderer_user);
    if (!device) return 0;
    auto* pool = static_cast<MGLMemoryPool*>(memory_pool_ptr);
    auto* tl = static_cast<MGLTimeline*>(timeline_ptr);

    if (gl_mode == 0x0006u /* GL_TRIANGLE_FAN */) {
        if (count < 3u || instances == 0u) return 1;
        const uint32_t tri_count = count - 2u;
        const uint64_t out_indices = static_cast<uint64_t>(tri_count) * 3u;
        if (out_indices > UINT32_MAX) return 1;
        size_t cached_count = 0u;
        void* fan_buf = mglNewTriangleFanArrayIndexBuffer(device, count, &cached_count);
        if (fan_buf && cached_count == static_cast<size_t>(out_indices)) {
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 3u /* MTLPrimitiveTypeTriangle */,
                static_cast<uint32_t>(out_indices), 1u /* UInt32 */,
                fan_buf, 0u, instances, static_cast<int32_t>(first), base_instance);
            return 1;
        }
        if (pool) {
            const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;
            MGLUploadSlice slice{};
            if (mglMemoryPoolAllocEncodeUpload(pool, out_indices * sizeof(uint32_t), 4u, cur_tl, &slice) &&
                slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
                auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
                for (uint32_t t = 0u; t < tri_count; ++t) {
                    dst[t * 3u + 0u] = 0u;
                    dst[t * 3u + 1u] = t + 1u;
                    dst[t * 3u + 2u] = t + 2u;
                }
                mglEncoderShadowDrawIndexedPrimitives(
                    shadow, 3u /* MTLPrimitiveTypeTriangle */,
                    static_cast<uint32_t>(out_indices), 1u /* UInt32 */,
                    slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                    instances, static_cast<int32_t>(first), base_instance);
                return 1;
            }
        }
        return 1;
    }

    if (gl_mode == 0x0002u /* GL_LINE_LOOP */) {
        if (count < 2u || instances == 0u) return 1;
        const uint64_t out_indices = static_cast<uint64_t>(count) + 1u;
        if (out_indices > UINT32_MAX || !pool) return 1;
        const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;
        MGLUploadSlice slice{};
        if (mglMemoryPoolAllocEncodeUpload(pool, out_indices * sizeof(uint32_t), 4u, cur_tl, &slice) &&
            slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
            auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
            for (uint32_t i = 0u; i < count; ++i) dst[i] = i;
            dst[count] = 0u;
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 2u /* MTLPrimitiveTypeLineStrip */,
                static_cast<uint32_t>(out_indices), 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, static_cast<int32_t>(first), base_instance);
        }
        return 1;
    }

    if (gl_mode >= 0x000Au && gl_mode <= 0x000Du) {
        if (count == 0u || instances == 0u) return 1;
        const uint32_t mtl_prim = mglRenderAdjacencyMetalPrimitiveType(gl_mode);
        if (mtl_prim == 0xFFFFFFFFu) return 1;
        size_t adj_count = 0u;
        void* adj_buf = mglNewAdjacencyArrayIndexBuffer(device, gl_mode, count, &adj_count);
        if (!adj_buf || adj_count == 0u || adj_count > UINT32_MAX) return 1;
        mglEncoderShadowDrawIndexedPrimitives(
            shadow, mtl_prim, static_cast<uint32_t>(adj_count), 1u /* UInt32 */,
            adj_buf, 0u, instances, static_cast<int32_t>(first), base_instance);
        return 1;
    }
    return 0;
#else
    (void)renderer_user; (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)first; (void)count; (void)instances; (void)base_instance;
    return 0;
#endif
}

int mglRenderIssueEmulatedIndexedDraw(void* renderer_user,
                                        void* shadow_ptr,
                                        void* memory_pool_ptr,
                                        void* timeline_ptr,
                                        uint32_t gl_mode,
                                        uint16_t pkt_flags,
                                        const void* ibo_mtl,
                                        uint32_t index_offset,
                                        uint32_t count,
                                        uint32_t instances,
                                        int32_t base_vertex,
                                        uint32_t base_instance,
                                        uint32_t restart_enable,
                                        uint32_t restart_fixed,
                                        uint32_t restart_index) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!shadow || !shadow->encoder || !ibo_mtl) return 0;
    auto* pool = static_cast<MGLMemoryPool*>(memory_pool_ptr);
    if (!pool) return 0;
    (void)renderer_user;

    const bool is_u32 = (pkt_flags & MGL_PKT_FLAG_INDEX_U32) != 0u;
    const bool is_u8 = !is_u32 && (pkt_flags & MGL_PKT_FLAG_INDEX_U8) != 0u;
    const uint32_t elem_width = is_u32 ? 4u : (is_u8 ? 1u : 2u);
    const bool is_emulated_mode =
        (gl_mode == 0x0002u /* GL_LINE_LOOP */ ||
         gl_mode == 0x0006u /* GL_TRIANGLE_FAN */ ||
         (gl_mode >= 0x000Au && gl_mode <= 0x000Du));
    const bool has_restart =
        ((pkt_flags & MGL_PKT_FLAG_PRIMITIVE_RESTART) != 0u) ||
        restart_enable != 0u || restart_fixed != 0u;
    if (!is_emulated_mode && !is_u8 && !has_restart) return 0;
    if (count == 0u || instances == 0u) return 1;

    auto* ibo = const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(ibo_mtl));
    const uint8_t* ibo_bytes = static_cast<const uint8_t*>(ibo->contents());
    const uint64_t ibo_len = static_cast<uint64_t>(ibo->length());
    const uint64_t needed = static_cast<uint64_t>(count) * elem_width;
    if (!ibo_bytes || index_offset > ibo_len || needed > ibo_len - index_offset) {
        return 1;
    }
    const uint8_t* src = ibo_bytes + index_offset;
    auto read_idx = [&](uint32_t i) -> uint32_t {
        if (elem_width == 1u) return static_cast<uint32_t>(src[i]);
        if (elem_width == 2u) {
            uint16_t v = 0u;
            std::memcpy(&v, src + static_cast<size_t>(i) * 2u, sizeof(v));
            return static_cast<uint32_t>(v);
        }
        uint32_t v = 0u;
        std::memcpy(&v, src + static_cast<size_t>(i) * 4u, sizeof(v));
        return v;
    };

    const bool restart_in_range =
        restart_fixed || (elem_width == 4u) ||
        (elem_width == 2u && restart_index <= 0xFFFFu) ||
        (elem_width == 1u && restart_index <= 0xFFu);
    const bool eff_has_restart = has_restart && restart_in_range;
    const uint32_t fixed_val =
        (elem_width == 1u) ? 0xFFu : ((elem_width == 2u) ? 0xFFFFu : 0xFFFFFFFFu);
    const uint32_t ridx = restart_fixed ? fixed_val : restart_index;
    auto* tl = static_cast<MGLTimeline*>(timeline_ptr);
    const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;

    if (gl_mode == 0x0006u /* GL_TRIANGLE_FAN */) {
        if (count < 3u) return 1;
        const uint64_t max_out = static_cast<uint64_t>(count - 2u) * 3u;
        if (max_out > UINT32_MAX) return 1;
        MGLUploadSlice slice{};
        if (!mglMemoryPoolAllocEncodeUpload(pool, max_out * sizeof(uint32_t), 4u, cur_tl, &slice) ||
            !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
            return 1;
        }
        auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
        uint32_t out_count = 0u;
        if (!eff_has_restart) {
            const uint32_t c = read_idx(0u);
            const uint32_t tri_count = count - 2u;
            for (uint32_t t = 0u; t < tri_count; ++t) {
                dst[out_count++] = c;
                dst[out_count++] = read_idx(t + 1u);
                dst[out_count++] = read_idx(t + 2u);
            }
        } else {
            uint32_t fan_len = 0u;
            uint32_t fan_center = 0u;
            uint32_t fan_prev = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t v = read_idx(i);
                if (v == ridx) {
                    fan_len = 0u;
                    continue;
                }
                if (fan_len == 0u) {
                    fan_center = v;
                    fan_len = 1u;
                } else if (fan_len == 1u) {
                    fan_prev = v;
                    fan_len = 2u;
                } else {
                    dst[out_count++] = fan_center;
                    dst[out_count++] = fan_prev;
                    dst[out_count++] = v;
                    fan_prev = v;
                    fan_len++;
                }
            }
        }
        if (out_count > 0u) {
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 3u /* MTLPrimitiveTypeTriangle */, out_count, 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
        }
        return 1;
    }

    if (gl_mode == 0x0002u /* GL_LINE_LOOP */) {
        if (count < 2u) return 1;
        if (!eff_has_restart) {
            const uint64_t out_count = static_cast<uint64_t>(count) + 1u;
            if (out_count > UINT32_MAX) return 1;
            MGLUploadSlice slice{};
            if (!mglMemoryPoolAllocEncodeUpload(pool, out_count * sizeof(uint32_t), 4u, cur_tl, &slice) ||
                !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
                return 1;
            }
            auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
            for (uint32_t i = 0u; i < count; ++i) dst[i] = read_idx(i);
            dst[count] = dst[0];
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 2u /* MTLPrimitiveTypeLineStrip */,
                static_cast<uint32_t>(out_count), 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
            return 1;
        }
        const uint64_t max_out = static_cast<uint64_t>(count) * 2u;
        if (max_out > UINT32_MAX) return 1;
        MGLUploadSlice slice{};
        if (!mglMemoryPoolAllocEncodeUpload(pool, max_out * sizeof(uint32_t), 4u, cur_tl, &slice) ||
            !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
            return 1;
        }
        auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
        uint32_t out_count = 0u;
        uint32_t loop_len = 0u;
        uint32_t loop_first = 0u;
        uint32_t loop_prev = 0u;
        auto close_loop = [&]() {
            if (loop_len >= 2u) {
                dst[out_count++] = loop_prev;
                dst[out_count++] = loop_first;
            }
            loop_len = 0u;
        };
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t v = read_idx(i);
            if (v == ridx) {
                close_loop();
                continue;
            }
            if (loop_len == 0u) {
                loop_first = v;
                loop_prev = v;
                loop_len = 1u;
            } else {
                dst[out_count++] = loop_prev;
                dst[out_count++] = v;
                loop_prev = v;
                loop_len++;
            }
        }
        close_loop();
        if (out_count > 0u) {
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 1u /* MTLPrimitiveTypeLine */, out_count, 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
        }
        return 1;
    }

    if (gl_mode >= 0x000Au && gl_mode <= 0x000Du) {
        const uint32_t mtl_prim = mglRenderAdjacencyMetalPrimitiveType(gl_mode);
        if (mtl_prim == 0xFFFFFFFFu) return 1;
        if (!eff_has_restart) {
            uint32_t* expanded = nullptr;
            uint64_t expanded_count = 0u;
            if (mglRenderExpandAdjacencyElementIndices(
                    gl_mode, src, elem_width, count, &expanded, &expanded_count) != 0 ||
                !expanded || expanded_count == 0u || expanded_count > UINT32_MAX) {
                std::free(expanded);
                return 1;
            }
            MGLUploadSlice slice{};
            if (mglMemoryPoolAllocEncodeUpload(pool, expanded_count * sizeof(uint32_t), 4u, cur_tl, &slice) &&
                slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
                std::memcpy(slice.cpu_ptr, expanded,
                            static_cast<size_t>(expanded_count) * sizeof(uint32_t));
                mglEncoderShadowDrawIndexedPrimitives(
                    shadow, mtl_prim, static_cast<uint32_t>(expanded_count), 1u /* UInt32 */,
                    slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                    instances, base_vertex, base_instance);
            }
            std::free(expanded);
            return 1;
        }
        std::vector<uint32_t> all_out;
        std::vector<uint32_t> run;
        auto flush_adj_run = [&]() {
            if (run.empty()) return;
            uint32_t* expanded = nullptr;
            uint64_t expanded_count = 0u;
            if (mglRenderExpandAdjacencyElementIndices(
                    gl_mode, reinterpret_cast<const uint8_t*>(run.data()),
                    sizeof(uint32_t),
                    static_cast<uint32_t>(run.size()), &expanded, &expanded_count) == 0 &&
                expanded && expanded_count > 0u) {
                all_out.insert(all_out.end(), expanded, expanded + expanded_count);
            }
            std::free(expanded);
            run.clear();
        };
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t v = read_idx(i);
            if (v == ridx) {
                flush_adj_run();
            } else {
                run.push_back(v);
            }
        }
        flush_adj_run();
        if (!all_out.empty() && all_out.size() <= UINT32_MAX) {
            MGLUploadSlice slice{};
            if (mglMemoryPoolAllocEncodeUpload(
                    pool, static_cast<uint64_t>(all_out.size()) * sizeof(uint32_t),
                    4u, cur_tl, &slice) &&
                slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
                std::memcpy(slice.cpu_ptr, all_out.data(),
                            all_out.size() * sizeof(uint32_t));
                mglEncoderShadowDrawIndexedPrimitives(
                    shadow, mtl_prim, static_cast<uint32_t>(all_out.size()), 1u /* UInt32 */,
                    slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                    instances, base_vertex, base_instance);
            }
        }
        return 1;
    }

    if (eff_has_restart) {
        /* GL 4.6 §10.3.6: primitive restart terminates the current primitive
         * for ALL modes (including POINTS, LINES, TRIANGLES) and drops any
         * incomplete primitive before the restart index; strip modes also
         * require remapping arbitrary restart indices (and u8) to Metal's
         * fixed 0xFFFFFFFFu UInt32 sentinel. */
        if (gl_mode == 0x0000u /* GL_POINTS */ ||
            gl_mode == 0x0001u /* GL_LINES */ ||
            gl_mode == 0x0004u /* GL_TRIANGLES */) {
            const uint32_t prim_verts =
                (gl_mode == 0x0000u) ? 1u : ((gl_mode == 0x0001u) ? 2u : 3u);
            const uint32_t mtl_prim =
                (gl_mode == 0x0000u) ? 0u : ((gl_mode == 0x0001u) ? 1u : 3u);
            MGLUploadSlice slice{};
            if (!mglMemoryPoolAllocEncodeUpload(pool, static_cast<uint64_t>(count) * sizeof(uint32_t),
                                          4u, cur_tl, &slice) ||
                !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
                return 1;
            }
            auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
            uint32_t out_count = 0u;
            uint32_t pending[3] = {0u, 0u, 0u};
            uint32_t pending_n = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t v = read_idx(i);
                if (v == ridx) {
                    pending_n = 0u;
                    continue;
                }
                pending[pending_n++] = v;
                if (pending_n == prim_verts) {
                    for (uint32_t k = 0u; k < prim_verts; ++k) {
                        dst[out_count++] = pending[k];
                    }
                    pending_n = 0u;
                }
            }
            if (out_count > 0u) {
                mglEncoderShadowDrawIndexedPrimitives(
                    shadow, mtl_prim, out_count, 1u /* UInt32 */,
                    slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                    instances, base_vertex, base_instance);
            }
            return 1;
        }
        /* GL_LINE_STRIP / GL_TRIANGLE_STRIP with custom or u8 restart index:
         * remap restart index to 0xFFFFFFFFu in UInt32. */
        MGLUploadSlice slice{};
        if (mglMemoryPoolAllocEncodeUpload(pool, static_cast<uint64_t>(count) * sizeof(uint32_t),
                                     4u, cur_tl, &slice) &&
            slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
            auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t v = read_idx(i);
                dst[i] = (v == ridx) ? 0xFFFFFFFFu : v;
            }
            const uint32_t mtl_prim = (gl_mode == 0x0003u) ? 2u : 4u;
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, mtl_prim, count, 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
        }
        return 1;
    }

    /* Native primitive mode with GL_UNSIGNED_BYTE indices: widen u8 -> u16. */
    MGLUploadSlice slice{};
    if (mglMemoryPoolAllocEncodeUpload(pool, static_cast<uint64_t>(count) * sizeof(uint16_t),
                                 4u, cur_tl, &slice) &&
        slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
        auto* dst16 = reinterpret_cast<uint16_t*>(slice.cpu_ptr);
        for (uint32_t i = 0u; i < count; ++i) {
            const uint8_t b = src[i];
            dst16[i] = (eff_has_restart && static_cast<uint32_t>(b) == ridx)
                ? static_cast<uint16_t>(0xFFFFu)
                : static_cast<uint16_t>(b);
        }
        uint32_t mtl_prim = 3u;
        switch (gl_mode) {
            case 0x0000u: mtl_prim = 0u; break;
            case 0x0001u: mtl_prim = 1u; break;
            case 0x0003u: mtl_prim = 2u; break;
            case 0x0005u: mtl_prim = 4u; break;
            default:      mtl_prim = 3u; break;
        }
        mglEncoderShadowDrawIndexedPrimitives(
            shadow, mtl_prim, count, 0u /* UInt16 */,
            slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
            instances, base_vertex, base_instance);
    }
    return 1;
#else
    (void)renderer_user; (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)pkt_flags; (void)ibo_mtl; (void)index_offset;
    (void)count; (void)instances; (void)base_vertex; (void)base_instance;
    (void)restart_enable; (void)restart_fixed; (void)restart_index;
    return 0;
#endif
}

int mglRenderIssueProvokingLastArrayDraw(void* shadow_ptr,
                                         void* memory_pool_ptr,
                                         void* timeline_ptr,
                                         uint32_t gl_mode,
                                         uint32_t first,
                                         uint32_t count,
                                         uint32_t instances,
                                         uint32_t base_instance) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    auto* pool = static_cast<MGLMemoryPool*>(memory_pool_ptr);
    if (!shadow || !shadow->encoder || !pool || instances == 0u) return 0;

    uint32_t mtl_prim = 3u;
    uint64_t out_count = 0u;
    switch (gl_mode) {
    case 0x0004u /* GL_TRIANGLES */:
        if (count < 3u) return 1;
        mtl_prim = 3u;
        out_count = static_cast<uint64_t>(count / 3u) * 3u;
        break;
    case 0x0005u /* GL_TRIANGLE_STRIP */:
    case 0x0006u /* GL_TRIANGLE_FAN */:
        if (count < 3u) return 1;
        mtl_prim = 3u;
        out_count = static_cast<uint64_t>(count - 2u) * 3u;
        break;
    case 0x0001u /* GL_LINES */:
        if (count < 2u) return 1;
        mtl_prim = 1u;
        out_count = static_cast<uint64_t>(count / 2u) * 2u;
        break;
    case 0x0003u /* GL_LINE_STRIP */:
        if (count < 2u) return 1;
        mtl_prim = 1u;
        out_count = static_cast<uint64_t>(count - 1u) * 2u;
        break;
    case 0x0002u /* GL_LINE_LOOP */:
        if (count < 2u) return 1;
        mtl_prim = 1u;
        out_count = static_cast<uint64_t>(count) * 2u;
        break;
    default:
        return 0;
    }

    if (out_count == 0u || out_count > UINT32_MAX) return 1;
    auto* tl = static_cast<MGLTimeline*>(timeline_ptr);
    const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;
    MGLUploadSlice slice{};
    if (!mglMemoryPoolAllocEncodeUpload(
            pool, out_count * sizeof(uint32_t), 4u, cur_tl, &slice) ||
        !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
        return 1;
    }
    auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
    uint32_t w = 0u;
    switch (gl_mode) {
    case 0x0004u: {
        const uint32_t tris = count / 3u;
        for (uint32_t t = 0u; t < tris; ++t) {
            const uint32_t b = t * 3u;
            dst[w++] = b + 2u;
            dst[w++] = b + 0u;
            dst[w++] = b + 1u;
        }
        break;
    }
    case 0x0005u: {
        const uint32_t tris = count - 2u;
        for (uint32_t t = 0u; t < tris; ++t) {
            if ((t & 1u) == 0u) {
                dst[w++] = t + 2u;
                dst[w++] = t + 0u;
                dst[w++] = t + 1u;
            } else {
                dst[w++] = t + 2u;
                dst[w++] = t + 1u;
                dst[w++] = t + 0u;
            }
        }
        break;
    }
    case 0x0006u: {
        const uint32_t tris = count - 2u;
        for (uint32_t t = 0u; t < tris; ++t) {
            dst[w++] = t + 2u;
            dst[w++] = 0u;
            dst[w++] = t + 1u;
        }
        break;
    }
    case 0x0001u: {
        const uint32_t lines = count / 2u;
        for (uint32_t l = 0u; l < lines; ++l) {
            const uint32_t b = l * 2u;
            dst[w++] = b + 1u;
            dst[w++] = b + 0u;
        }
        break;
    }
    case 0x0003u: {
        const uint32_t lines = count - 1u;
        for (uint32_t i = 0u; i < lines; ++i) {
            dst[w++] = i + 1u;
            dst[w++] = i;
        }
        break;
    }
    case 0x0002u: {
        for (uint32_t i = 0u; i + 1u < count; ++i) {
            dst[w++] = i + 1u;
            dst[w++] = i;
        }
        dst[w++] = 0u;
        dst[w++] = count - 1u;
        break;
    }
    default:
        break;
    }
    mglEncoderShadowDrawIndexedPrimitives(
        shadow, mtl_prim, w, 1u /* UInt32 */,
        slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
        instances, static_cast<int32_t>(first), base_instance);
    return 1;
#else
    (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)first; (void)count; (void)instances; (void)base_instance;
    return 0;
#endif
}

void* mglRenderAcquireProvokingLastIbo(void* renderer_user,
                                       uint32_t gl_mode,
                                       uint16_t pkt_flags,
                                       const void* ibo_mtl,
                                       uint32_t restart_enable,
                                       uint32_t restart_fixed,
                                       uint32_t restart_index,
                                       uint32_t* out_mtl_prim,
                                       uint32_t* out_mtl_idx_type,
                                       uint32_t* out_prim_verts,
                                       uint32_t* out_elem_width,
                                       uint64_t* out_ibo_len) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!ibo_mtl || (gl_mode != 0x0004u && gl_mode != 0x0001u)) return nullptr;
    const bool is_u32 = (pkt_flags & MGL_PKT_FLAG_INDEX_U32) != 0u;
    const bool is_u8 = !is_u32 && (pkt_flags & MGL_PKT_FLAG_INDEX_U8) != 0u;
    const uint32_t elem_width = is_u32 ? 4u : (is_u8 ? 1u : 2u);
    if (elem_width != 2u && elem_width != 4u) return nullptr;
    const bool has_restart =
        ((pkt_flags & MGL_PKT_FLAG_PRIMITIVE_RESTART) != 0u) ||
        restart_enable != 0u || restart_fixed != 0u;
    const bool restart_in_range =
        restart_fixed || (elem_width == 4u) || (restart_index <= 0xFFFFu);
    if (has_restart && restart_in_range) return nullptr;
    auto* ibo = const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(ibo_mtl));
    if (ibo->storageMode() != MTL::StorageModeShared || !ibo->contents()) return nullptr;
    auto* device = static_cast<MTL::Device*>(mglRenderMtlDevice(renderer_user));
    if (!device) return nullptr;
    MTL::Buffer* rotated = engProvokingLastIboCache().getOrBuild(
        device, ibo, gl_mode, elem_width);
    if (!rotated) return nullptr;
    if (out_mtl_prim) *out_mtl_prim = (gl_mode == 0x0001u) ? 1u : 3u;
    if (out_mtl_idx_type) *out_mtl_idx_type = (elem_width == 4u) ? 1u : 0u;
    if (out_prim_verts) *out_prim_verts = (gl_mode == 0x0004u) ? 3u : 2u;
    if (out_elem_width) *out_elem_width = elem_width;
    if (out_ibo_len) *out_ibo_len = static_cast<uint64_t>(ibo->length());
    return rotated;
#else
    (void)renderer_user; (void)gl_mode; (void)pkt_flags; (void)ibo_mtl;
    (void)restart_enable; (void)restart_fixed; (void)restart_index;
    (void)out_mtl_prim; (void)out_mtl_idx_type; (void)out_prim_verts;
    (void)out_elem_width; (void)out_ibo_len;
    return nullptr;
#endif
}

void mglRenderReleaseProvokingLastIbo(void* rotated_mtl_buf) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (rotated_mtl_buf) {
        static_cast<MTL::Buffer*>(rotated_mtl_buf)->release();
    }
#else
    (void)rotated_mtl_buf;
#endif
}

int mglRenderIssueProvokingLastIndexedDraw(void* renderer_user,
                                           void* shadow_ptr,
                                           void* memory_pool_ptr,
                                           void* timeline_ptr,
                                           uint32_t gl_mode,
                                           uint16_t pkt_flags,
                                           const void* ibo_mtl,
                                           uint32_t index_offset,
                                           uint32_t count,
                                           uint32_t instances,
                                           int32_t base_vertex,
                                           uint32_t base_instance,
                                           uint32_t restart_enable,
                                           uint32_t restart_fixed,
                                           uint32_t restart_index) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    auto* pool = static_cast<MGLMemoryPool*>(memory_pool_ptr);
    if (!shadow || !shadow->encoder || !pool || !ibo_mtl || instances == 0u) return 0;
    if (gl_mode != 0x0001u && gl_mode != 0x0002u && gl_mode != 0x0003u &&
        gl_mode != 0x0004u && gl_mode != 0x0005u && gl_mode != 0x0006u) {
        return 0;
    }
    if (count == 0u) return 1;

    const bool is_u32 = (pkt_flags & MGL_PKT_FLAG_INDEX_U32) != 0u;
    const bool is_u8 = !is_u32 && (pkt_flags & MGL_PKT_FLAG_INDEX_U8) != 0u;
    const uint32_t elem_width = is_u32 ? 4u : (is_u8 ? 1u : 2u);
    auto* ibo = const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(ibo_mtl));
    if (ibo->storageMode() != MTL::StorageModeShared) return 0;
    const uint8_t* ibo_bytes = static_cast<const uint8_t*>(ibo->contents());
    const uint64_t ibo_len = static_cast<uint64_t>(ibo->length());
    const uint64_t needed = static_cast<uint64_t>(count) * elem_width;
    if (!ibo_bytes || index_offset > ibo_len || needed > ibo_len - index_offset) {
        return 0;
    }

    const bool has_restart =
        ((pkt_flags & MGL_PKT_FLAG_PRIMITIVE_RESTART) != 0u) ||
        restart_enable != 0u || restart_fixed != 0u;
    const bool restart_in_range =
        restart_fixed || (elem_width == 4u) ||
        (elem_width == 2u && restart_index <= 0xFFFFu) ||
        (elem_width == 1u && restart_index <= 0xFFu);
    const bool eff_has_restart = has_restart && restart_in_range;
    const uint32_t fixed_val =
        (elem_width == 1u) ? 0xFFu : ((elem_width == 2u) ? 0xFFFFu : 0xFFFFFFFFu);
    const uint32_t ridx = restart_fixed ? fixed_val : restart_index;

    uint32_t mtl_prim = (gl_mode == 0x0001u || gl_mode == 0x0002u || gl_mode == 0x0003u)
        ? 1u : 3u;

    /* Fast path: static/reused Shared UInt16/UInt32 IBOs for TRIANGLES / LINES
     * without active restart use a whole-buffer cached rotated MTL::Buffer. */
    if (!eff_has_restart &&
        (gl_mode == 0x0004u || gl_mode == 0x0001u) &&
        (elem_width == 2u || elem_width == 4u)) {
        const uint32_t prim_verts = (gl_mode == 0x0004u) ? 3u : 2u;
        const uint32_t draw_count = (count / prim_verts) * prim_verts;
        if (draw_count == 0u) return 1;
        const uint64_t prim_bytes = static_cast<uint64_t>(prim_verts) * elem_width;
        if ((static_cast<uint64_t>(index_offset) % prim_bytes) == 0u &&
            (static_cast<uint64_t>(index_offset) + static_cast<uint64_t>(draw_count) * elem_width) <=
                (ibo_len / prim_bytes) * prim_bytes) {
            if (auto* device = static_cast<MTL::Device*>(mglRenderMtlDevice(renderer_user))) {
                MTL::Buffer* rotated = engProvokingLastIboCache().getOrBuild(
                    device, ibo, gl_mode, elem_width);
                if (rotated) {
                    const uint32_t mtl_idx_type = (elem_width == 4u) ? 1u : 0u;
                    mglEncoderShadowDrawIndexedPrimitives(
                        shadow, mtl_prim, draw_count, mtl_idx_type,
                        rotated, index_offset, instances, base_vertex, base_instance);
                    rotated->release();
                    return 1;
                }
            }
        }
        /* Unaligned offset fallback: rotate directly into upload slice. */
        auto* tl = static_cast<MGLTimeline*>(timeline_ptr);
        const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;
        MGLUploadSlice slice{};
        if (mglMemoryPoolAllocEncodeUpload(
                pool, static_cast<uint64_t>(draw_count) * sizeof(uint32_t),
                4u, cur_tl, &slice) &&
            slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
            const uint8_t* src = ibo_bytes + index_offset;
            auto read_idx = [&](uint32_t i) -> uint32_t {
                if (elem_width == 2u) {
                    uint16_t v = 0u;
                    std::memcpy(&v, src + static_cast<size_t>(i) * 2u, sizeof(v));
                    return static_cast<uint32_t>(v);
                }
                uint32_t v = 0u;
                std::memcpy(&v, src + static_cast<size_t>(i) * 4u, sizeof(v));
                return v;
            };
            auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
            const uint32_t num_prims = draw_count / prim_verts;
            if (prim_verts == 3u) {
                for (uint32_t t = 0u; t < num_prims; ++t) {
                    const uint32_t b = t * 3u;
                    dst[b + 0u] = read_idx(b + 2u);
                    dst[b + 1u] = read_idx(b + 0u);
                    dst[b + 2u] = read_idx(b + 1u);
                }
            } else {
                for (uint32_t l = 0u; l < num_prims; ++l) {
                    const uint32_t b = l * 2u;
                    dst[b + 0u] = read_idx(b + 1u);
                    dst[b + 1u] = read_idx(b + 0u);
                }
            }
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, mtl_prim, draw_count, 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
        }
        return 1;
    }

    const uint8_t* src = ibo_bytes + index_offset;
    auto read_idx = [&](uint32_t i) -> uint32_t {
        if (elem_width == 1u) return static_cast<uint32_t>(src[i]);
        if (elem_width == 2u) {
            uint16_t v = 0u;
            std::memcpy(&v, src + static_cast<size_t>(i) * 2u, sizeof(v));
            return static_cast<uint32_t>(v);
        }
        uint32_t v = 0u;
        std::memcpy(&v, src + static_cast<size_t>(i) * 4u, sizeof(v));
        return v;
    };

    thread_local std::vector<uint32_t> out;
    thread_local std::vector<uint32_t> run;
    out.clear();
    run.clear();
    auto flush_run = [&]() {
        const size_t n = run.size();
        if (gl_mode == 0x0005u /* GL_TRIANGLE_STRIP */) {
            for (size_t t = 0u; t + 2u < n; ++t) {
                if ((t & 1u) == 0u) {
                    out.push_back(run[t + 2u]);
                    out.push_back(run[t + 0u]);
                    out.push_back(run[t + 1u]);
                } else {
                    out.push_back(run[t + 2u]);
                    out.push_back(run[t + 1u]);
                    out.push_back(run[t + 0u]);
                }
            }
        } else if (gl_mode == 0x0006u /* GL_TRIANGLE_FAN */) {
            for (size_t t = 0u; t + 2u < n; ++t) {
                out.push_back(run[t + 2u]);
                out.push_back(run[0u]);
                out.push_back(run[t + 1u]);
            }
        } else if (gl_mode == 0x0003u /* GL_LINE_STRIP */) {
            for (size_t i = 0u; i + 1u < n; ++i) {
                out.push_back(run[i + 1u]);
                out.push_back(run[i]);
            }
        } else if (gl_mode == 0x0002u /* GL_LINE_LOOP */) {
            if (n >= 2u) {
                for (size_t i = 0u; i + 1u < n; ++i) {
                    out.push_back(run[i + 1u]);
                    out.push_back(run[i]);
                }
                out.push_back(run[0u]);
                out.push_back(run[n - 1u]);
            }
        }
        run.clear();
    };

    if (gl_mode == 0x0004u /* GL_TRIANGLES */ || gl_mode == 0x0001u /* GL_LINES */) {
        const uint32_t prim_verts = (gl_mode == 0x0004u) ? 3u : 2u;
        uint32_t pending[3] = {};
        uint32_t pn = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t v = read_idx(i);
            if (eff_has_restart && v == ridx) {
                pn = 0u;
                continue;
            }
            pending[pn++] = v;
            if (pn == prim_verts) {
                if (prim_verts == 3u) {
                    out.push_back(pending[2]);
                    out.push_back(pending[0]);
                    out.push_back(pending[1]);
                } else {
                    out.push_back(pending[1]);
                    out.push_back(pending[0]);
                }
                pn = 0u;
            }
        }
    } else {
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t v = read_idx(i);
            if (eff_has_restart && v == ridx) {
                flush_run();
            } else {
                run.push_back(v);
            }
        }
        flush_run();
    }

    if (out.empty() || out.size() > UINT32_MAX) return 1;
    auto* tl = static_cast<MGLTimeline*>(timeline_ptr);
    const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;
    MGLUploadSlice slice{};
    if (mglMemoryPoolAllocEncodeUpload(
            pool, static_cast<uint64_t>(out.size()) * sizeof(uint32_t),
            4u, cur_tl, &slice) &&
        slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
        std::memcpy(slice.cpu_ptr, out.data(), out.size() * sizeof(uint32_t));
        mglEncoderShadowDrawIndexedPrimitives(
            shadow, mtl_prim, static_cast<uint32_t>(out.size()), 1u /* UInt32 */,
            slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
            instances, base_vertex, base_instance);
    }
    return 1;
#else
    (void)renderer_user; (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)pkt_flags; (void)ibo_mtl; (void)index_offset;
    (void)count; (void)instances; (void)base_vertex; (void)base_instance;
    (void)restart_enable; (void)restart_fixed; (void)restart_index;
    return 0;
#endif
}

void mglRenderGetStats(uint64_t* packets_executed,
                         uint64_t* draws_issued,
                         uint64_t* multi_draw_batches,
                         uint64_t* compute_dispatches,
                         uint64_t* blit_copies) {
    if (packets_executed) *packets_executed = 0u;
    if (draws_issued) *draws_issued = 0u;
    if (multi_draw_batches) *multi_draw_batches = 0u;
    if (compute_dispatches) *compute_dispatches = 0u;
    if (blit_copies) *blit_copies = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (!rt) return;
    MGLExecutor* exec = mglRuntimeExecutor(rt);
    if (!exec) return;
    MGLExecutorStats st = mglExecutorGetStats(exec);
    if (packets_executed) *packets_executed = st.packets_executed;
    if (draws_issued) *draws_issued = st.draws_issued;
    if (multi_draw_batches) *multi_draw_batches = st.multi_draw_batches;
    if (compute_dispatches) *compute_dispatches = st.compute_dispatches;
    if (blit_copies) *blit_copies = st.blit_copies;
#endif
}

void mglRenderGetPerfSnapshot(MGLRenderPerfSnapshot* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (!rt) return;
    if (MGLExecutor* exec = mglRuntimeExecutor(rt)) {
        const MGLExecutorStats st = mglExecutorGetStats(exec);
        out->passes_opened = st.passes_opened;
        out->draws_issued = st.draws_issued;
        out->multi_draw_batches = st.multi_draw_batches;
        out->blit_copies = st.blit_copies;
        out->uma_cpu_buffer_copies = st.uma_cpu_buffer_copies;
        out->blit_buffer_copies = st.blit_buffer_copies;
        out->barriers_emitted = st.barriers_emitted;
        out->timeline_signals = st.timeline_signals;
        out->pso_skips = st.draw_skipped_missing_pso;
    }
    if (MGLEncodeThread* et = mglRuntimeEncodeThread(rt)) {
        out->commits = mglEncodeThreadGetStats(et).commits;
    }
    out->gpu_time_us = g_gpu_time_us.load(std::memory_order_relaxed);
    out->gpu_cb_count = g_gpu_cb_count.load(std::memory_order_relaxed);
#endif
}

uint64_t mglRenderCommitEpoch(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    return g_commit_epoch.load(std::memory_order_acquire);
#else
    return 1u;
#endif
}

int mglRenderExpansionGetDeviceAndResources(void** out_device, void** out_resources) {
    if (out_device) *out_device = nullptr;
    if (out_resources) *out_resources = nullptr;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    MTL::Device* dev = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        if (!r.runtime && r.device) {
            mglRenderEngineInitLocked(r);
        }
        rt = r.runtime;
        dev = r.device;
    }
    if (!rt || !dev) return 0;
    if (out_device) *out_device = dev;
    if (out_resources) *out_resources = mglRuntimeResources(rt);
    return 1;
#else
    return 0;
#endif
}

void* mglRenderExpansionBeginCb(void** out_device, void** out_resources) {
    if (out_device) *out_device = nullptr;
    if (out_resources) *out_resources = nullptr;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (!rt || !r.device || !r.packetQueue) return nullptr;
    mglRuntimeDrain(rt);
    /* GS / tessellation expansion draws bypass executor.cpp's render loop;
     * conservatively invalidate clean-clear tracking for their attachments. */
    mglExecutorNoteExternalTextureWrite(nullptr);
    EngineAutoreleaseScope arp;
    MTL::CommandBuffer* cb = r.packetQueue->commandBuffer();
    if (!cb) return nullptr;
    cb->retain();
    if (out_device) *out_device = r.device;
    if (out_resources) *out_resources = mglRuntimeResources(rt);
    return cb;
#else
    return nullptr;
#endif
}

void mglRenderExpansionCommitCb(void* mtl_cb, int wait_for_cpu) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!cb) return;
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    MGLTimeline* tl = rt ? mglRuntimeTimeline(rt) : nullptr;
    const MGLTimelineValue sig = tl ? mglTimelineAllocValue(tl) : 0u;
    const bool signaled = (sig > 0u) && mglTimelineEncodeSignal(tl, cb, sig);
    MGLMemoryPool* pool = rt ? mglRuntimeMemoryPool(rt) : nullptr;
    MGLEncodeThread* et = rt ? mglRuntimeEncodeThread(rt) : nullptr;
    const MGLEncodeThreadStats et_stats = et ? mglEncodeThreadGetStats(et) : MGLEncodeThreadStats{};
    if (pool && signaled) {
        mglMemoryPoolMarkRingFenceAt(pool, sig, et_stats.encoded_ring_cursor);
        mglMemoryPoolMarkEncodeRingFence(pool, sig);
    }
    cb->commit();
    if (signaled) {
        g_upload_slice_cache_epoch.fetch_add(1u, std::memory_order_acq_rel);
        mglTimelineMarkSubmitted(tl, sig);
        g_last_committed_tl.store(sig, std::memory_order_release);
    }
    if (wait_for_cpu && signaled && tl) {
        mglRenderWaitTimeline(tl, sig);
    }
    cb->release();
#else
    (void)mtl_cb; (void)wait_for_cpu;
#endif
}

static MTL::Function* engGetNoopFragmentFunction(MTL::Device* device) {
    if (!device) return nullptr;
    static std::mutex s_mu;
    static MTL::Function* s_fn = nullptr;
    std::lock_guard<std::mutex> lock(s_mu);
    if (s_fn) return s_fn;
    static constexpr const char kNoopFS[] =
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "fragment void mgl_noop_fs() {}\n";
    NS::Error* err = nullptr;
    NS::String* src = NS::String::string(kNoopFS, NS::UTF8StringEncoding);
    MTL::Library* lib = device->newLibrary(src, nullptr, &err);
    if (!lib) return nullptr;
    s_fn = lib->newFunction(NS::String::string("mgl_noop_fs", NS::UTF8StringEncoding));
    lib->release();
    return s_fn;
}

static int engExpansionBeginRasterCommon(void* mtl_cb,
                                        void* ptvs_fn,
                                        uint64_t ptvs_key,
                                        const MGLTessNativeVertexPlan* native_vplan,
                                        uint32_t tess_gen_spacing,
                                        uint32_t tess_gen_vertex_order,
                                        const void* prog_block,
                                        const void* fb_block,
                                        const void* blend_block,
                                        const void* raster_block,
                                        const void* ds_block,
                                        const void* vp_block,
                                        const void* res_block,
                                        const void* uni_block,
                                        const void* misc_block,
                                        uint32_t output_primitive,
                                        int forced_sample_id,
                                        void** out_renc) {
    if (out_renc) *out_renc = nullptr;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    auto* vs = static_cast<MTL::Function*>(ptvs_fn);
    const auto* prog = static_cast<const MGLBlockProgram*>(prog_block);
    const auto* fb = static_cast<const MGLBlockFramebuffer*>(fb_block);
    const auto* blend = static_cast<const MGLBlockBlend*>(blend_block);
    const auto* raster = static_cast<const MGLBlockRaster*>(raster_block);
    const auto* ds = static_cast<const MGLBlockDepthStencil*>(ds_block);
    const auto* vp = static_cast<const MGLBlockViewport*>(vp_block);
    const auto* rb = static_cast<const MGLBlockResources*>(res_block);
    const auto* uni = static_cast<const MGLBlockUniforms*>(uni_block);
    const auto* misc = static_cast<const MGLBlockMisc*>(misc_block);
    if (!cb || !vs || !fb || !out_renc) return 0;

    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    if (!rt || !r.device) return 0;
    MGLResourceTable* res_tbl = mglRuntimeResources(rt);
    if (!res_tbl) return 0;

    EngineAutoreleaseScope arp;

    const bool is_native_tess = (native_vplan != nullptr);
    const bool is_mesh_fn = !is_native_tess && (vs->functionType() == MTL::FunctionTypeMesh);
    if (is_native_tess &&
        (vs->functionType() != MTL::FunctionTypeVertex ||
         vs->patchType() == MTL::PatchTypeNone)) {
        return 0;
    }

    /* Resolve Fragment function (handling separable pipelines and LOD bias). */
    MTL::Function* fs = nullptr;
    uint64_t fs_key = 0ull;
    if (prog) {
        const uint64_t pk0 = prog->executable_id[0] ? prog->executable_id[0] : prog->content_hash;
        const bool is_sep = (prog->flags & 1u) != 0u;
        const bool use_fs_lod = (prog->flags & (1u << 15)) != 0u;
        const bool use_fs_red = (prog->flags & (1u << 21)) != 0u;
        const bool use_fs_no_depth = (prog->flags & (1u << 23)) != 0u;
        const bool use_fs_a2c = (prog->flags & (1u << 26)) != 0u;
        const bool use_fs_fp16 = (prog->flags & (1u << 29)) != 0u;
        const bool use_logic_op =
            blend && blend->logic_op_enable != 0u && blend->logic_op_key != 0u;
        const uint32_t adv_eq = (blend && blend->advanced_blend_eq > 0u &&
                                 blend->advanced_blend_eq <= 15u)
            ? (blend->advanced_blend_eq - 1u) : 15u;
        fs_key = (is_sep && prog->executable_id[4]) ? prog->executable_id[4] : pk0;
        if (fs_key != 0ull) {
            ProgramRegistry& reg = engProgramRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            auto it = reg.entries.find(fs_key);
            if (it != reg.entries.end()) {
                MTL::Function* cand = nullptr;
                if (use_logic_op) {
                    auto lit = it->second.fs_logic_op.find(blend->logic_op_key);
                    if (lit != it->second.fs_logic_op.end() && lit->second)
                        cand = lit->second;
                }
                if (!cand && adv_eq < 15u) {
                    const uint32_t nd = use_fs_no_depth ? 1u : 0u;
                    if (it->second.fs_adv_blend[nd][adv_eq])
                        cand = it->second.fs_adv_blend[nd][adv_eq];
                    else if (!use_fs_no_depth && it->second.fs_adv_blend[0][adv_eq])
                        cand = it->second.fs_adv_blend[0][adv_eq];
                }
                if (!cand && use_fs_a2c) {
                    const uint32_t nd = use_fs_no_depth ? 1u : 0u;
                    if (it->second.fs_a2c[nd])
                        cand = it->second.fs_a2c[nd];
                    else if (!use_fs_no_depth && it->second.fs_a2c[0])
                        cand = it->second.fs_a2c[0];
                }
                if (!cand && use_fs_fp16) {
                    const uint32_t fp_idx =
                        (use_fs_lod ? 1u : 0u) |
                        (use_fs_red ? 2u : 0u) |
                        (use_fs_no_depth ? 4u : 0u);
                    if (it->second.fs_fp16[fp_idx])
                        cand = it->second.fs_fp16[fp_idx];
                }
                if (!cand && use_fs_no_depth && it->second.fs_no_depth)
                    cand = it->second.fs_no_depth;
                if (!cand && use_fs_red) {
                    MTL::Function* fs_red = it->second.fs_reduction[use_fs_lod ? 1 : 0]
                        ? it->second.fs_reduction[use_fs_lod ? 1 : 0]
                        : it->second.fs_reduction[0];
                    if (fs_red) cand = fs_red;
                }
                if (!cand && use_fs_lod && it->second.fs_lod_bias)
                    cand = it->second.fs_lod_bias;
                if (!cand) cand = it->second.fs;
                if (cand) {
                    fs = cand;
                    fs->retain();
                }
            }
        }
    }

    const bool raster_discard = (raster && (raster->flags & (1u << 5)) != 0u);
    bool has_color_slot = fb->is_default_fbo != 0u;
    if (!fb->is_default_fbo) {
        for (uint32_t s = 0u; s < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++s) {
            if (engColorAttForDrawSlot(fb, s) >= 0) { has_color_slot = true; break; }
        }
    }
    const bool depth_only = (!has_color_slot && !fb->is_default_fbo);
    const uint32_t topo_class =
        (output_primitive == 0u /* Point */) ? 1u
        : (output_primitive == 1u /* Line */) ? 2u : 3u;

    MTL::PixelFormat color_pfs[MGL_ABI_MAX_COLOR_ATTACHMENTS] = {};
    MTL::PixelFormat depth_pf = MTL::PixelFormatInvalid;
    MTL::PixelFormat stencil_pf = MTL::PixelFormatInvalid;
    NS::UInteger raster_samples = 1u;
    bool has_real_att = false;
    bool layered_target = false;
    if (!fb->is_default_fbo) {
        if (depth_only) {
            color_pfs[0] = MTL::PixelFormatBGRA8Unorm;
        } else {
            for (uint32_t slot = 0; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
                const int att_idx = engColorAttForDrawSlot(fb, slot);
                if (att_idx < 0) continue;
                color_pfs[slot] = MTL::PixelFormatBGRA8Unorm;
                if (fb->color[att_idx].texture_id != MGL_RESOURCE_ID_INVALID) {
                    if (void* obj = mglResourceTableGetObject(res_tbl, fb->color[att_idx].texture_id)) {
                        auto* tex = static_cast<MTL::Texture*>(obj);
                        MTL::PixelFormat pf = tex->pixelFormat();
                        if (fb->color[att_idx].pad[1] & (1u << 1)) pf = engLinearPixelFormat(pf);
                        color_pfs[slot] = pf;
                        if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                        if (fb->color[att_idx].layered) layered_target = true;
                        has_real_att = true;
                    }
                }
            }
        }
        if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (void* obj = mglResourceTableGetObject(res_tbl, fb->depth.texture_id)) {
                auto* tex = static_cast<MTL::Texture*>(obj);
                depth_pf = tex->pixelFormat();
                if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                if (fb->depth.layered) layered_target = true;
                has_real_att = true;
            }
        }
        if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (void* obj = mglResourceTableGetObject(res_tbl, fb->stencil.texture_id)) {
                auto* tex = static_cast<MTL::Texture*>(obj);
                stencil_pf = tex->pixelFormat();
                if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                if (fb->stencil.layered) layered_target = true;
                has_real_att = true;
            }
        }
        if (!has_real_att && (*fb).samples > 1u) {
            raster_samples = engClampSupportedSampleCount(r.device, (*fb).samples);
        }
    } else {
        const bool omit_def_d = (fb->is_default_fbo & 2u) != 0u;
        const bool omit_def_s = (fb->is_default_fbo & 4u) != 0u;
        MTL::Texture* def_c = nullptr;
        MTL::Texture* def_d = nullptr;
        MTL::Texture* def_s = nullptr;
        engDefaultFBState().snapshot(def_c, def_d, def_s);
        color_pfs[0] = def_c ? def_c->pixelFormat() : engDefaultFBState().colorPixelFormat();
        if (def_c && def_c->sampleCount() > raster_samples) raster_samples = def_c->sampleCount();
        if (def_d && !omit_def_d) {
            depth_pf = def_d->pixelFormat();
            if (def_d->sampleCount() > raster_samples) raster_samples = def_d->sampleCount();
        }
        if (def_s && !omit_def_s) {
            stencil_pf = def_s->pixelFormat();
            if (def_s->sampleCount() > raster_samples) raster_samples = def_s->sampleCount();
        }
        if (def_c) def_c->release();
        if (def_d) def_d->release();
        if (def_s) def_s->release();
    }

    auto fnvMix = [](uint64_t h, const void* data, size_t n) -> uint64_t {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    };
    uint64_t pso_key = is_native_tess ? 0xE59C123456789ABFull
                     : (is_mesh_fn ? 0xE59B123456789ABFull : 0xE59A123456789ABFull);
    pso_key = fnvMix(pso_key, &ptvs_key, sizeof(ptvs_key));
    pso_key = fnvMix(pso_key, &fs_key, sizeof(fs_key));
    const uintptr_t fs_ptr = reinterpret_cast<uintptr_t>(fs);
    pso_key = fnvMix(pso_key, &fs_ptr, sizeof(fs_ptr));
    pso_key = fnvMix(pso_key, color_pfs, sizeof(color_pfs));
    pso_key = fnvMix(pso_key, &depth_pf, sizeof(depth_pf));
    pso_key = fnvMix(pso_key, &stencil_pf, sizeof(stencil_pf));
    const uint32_t rs_u32 = static_cast<uint32_t>(raster_samples);
    pso_key = fnvMix(pso_key, &rs_u32, sizeof(rs_u32));
    pso_key = fnvMix(pso_key, &topo_class, sizeof(topo_class));
    const uint8_t flags_byte =
        static_cast<uint8_t>((depth_only ? 1u : 0u) |
                             (layered_target ? 2u : 0u) |
                             ((prog && (prog->flags & (1u << 15))) ? 4u : 0u) |
                             ((blend && (blend->alpha_to_coverage_and_one & 1u)) ? 8u : 0u) |
                             ((blend && (blend->alpha_to_coverage_and_one & 2u)) ? 32u : 0u) |
                             (raster_discard ? 16u : 0u));
    pso_key = fnvMix(pso_key, &flags_byte, sizeof(flags_byte));
    if (blend) {
        pso_key = fnvMix(pso_key, blend->attachments, sizeof(blend->attachments));
        const uint64_t lo_key = (blend->logic_op_enable != 0u) ? blend->logic_op_key : 0ull;
        pso_key = fnvMix(pso_key, &lo_key, sizeof(lo_key));
    }
    if (is_native_tess) {
        pso_key = fnvMix(pso_key, &tess_gen_spacing, sizeof(tess_gen_spacing));
        pso_key = fnvMix(pso_key, &tess_gen_vertex_order, sizeof(tess_gen_vertex_order));
        pso_key = fnvMix(pso_key, &native_vplan->stride, sizeof(native_vplan->stride));
        pso_key = fnvMix(pso_key, &native_vplan->n_attribs, sizeof(native_vplan->n_attribs));
        const uint32_t na = native_vplan->n_attribs < 32u ? native_vplan->n_attribs : 32u;
        if (na > 0u) {
            pso_key = fnvMix(pso_key, native_vplan->attribs, na * sizeof(MGLTessNativeAttribPlan));
        }
    }

    MTL::RenderPipelineState* pso = nullptr;
    {
        EnginePipelineCache& cache = engPipelineCache();
        std::lock_guard<std::mutex> lock(cache.mutex);
        pso = cache.findExtraLocked(pso_key);
    }

    if (!pso && is_mesh_fn) {
        MTL::MeshRenderPipelineDescriptor* mpd =
            MTL::MeshRenderPipelineDescriptor::alloc()->init();
        if (!mpd) {
            if (fs) fs->release();
            return 0;
        }
        mpd->setMeshFunction(vs);
        if (fs) {
            mpd->setFragmentFunction(fs);
        } else if (MTL::Function* noop_fs = engGetNoopFragmentFunction(r.device)) {
            mpd->setFragmentFunction(noop_fs);
        }
        if (depth_only) {
            mpd->colorAttachments()->object(0)->setPixelFormat(color_pfs[0]);
            mpd->colorAttachments()->object(0)->setWriteMask(MTL::ColorWriteMaskNone);
        } else {
            const uint32_t cmax = fb->is_default_fbo ? 1u : MGL_ABI_MAX_COLOR_ATTACHMENTS;
            for (uint32_t i = 0; i < cmax; ++i) {
                if (color_pfs[i] == MTL::PixelFormatInvalid) continue;
                auto* ca = mpd->colorAttachments()->object(i);
                ca->setPixelFormat(color_pfs[i]);
                if (blend) {
                    applyBlendAttachment(ca, blend->attachments[i], color_pfs[i]);
                    if (blend->logic_op_enable != 0u &&
                        (((blend->logic_op_key >> (4u + 4u * i)) & 0xfu) != 0u)) {
                        ca->setBlendingEnabled(false);
                    }
                }
            }
        }
        if (depth_pf != MTL::PixelFormatInvalid) mpd->setDepthAttachmentPixelFormat(depth_pf);
        if (stencil_pf != MTL::PixelFormatInvalid) mpd->setStencilAttachmentPixelFormat(stencil_pf);
        mpd->setRasterSampleCount(raster_samples);
        if (blend && engPixelFormatSupportsBlend(
                         mpd->colorAttachments()->object(0)->pixelFormat())) {
            mpd->setAlphaToCoverageEnabled(
                ((blend->alpha_to_coverage_and_one & 1u) != 0u) &&
                (raster_samples > 1u));
            mpd->setAlphaToOneEnabled((blend->alpha_to_coverage_and_one & 2u) != 0u);
        }
        NS::Error* err = nullptr;
        pso = engBinaryArchiveCache().createMeshPSO(r.device, mpd, &err);
        mpd->release();
        if (!pso) {
            if (err && std::getenv("MGL_GS_TRACE")) {
                std::fprintf(stderr, "[GS_MESH] Mesh PSO error: %s\n",
                             err->localizedDescription() ? err->localizedDescription()->utf8String() : "?");
            }
            if (fs) fs->release();
            return 0;
        }
        EnginePipelineCache& cache = engPipelineCache();
        const uint64_t retire_after = g_last_committed_tl.load(std::memory_order_acquire) + 2u;
        std::lock_guard<std::mutex> lock(cache.mutex);
        pso = cache.insertExtraLocked(pso_key, pso, ptvs_key, fs_key, retire_after);
    } else if (!pso) {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        if (!desc) {
            if (fs) fs->release();
            return 0;
        }
        desc->setVertexFunction(vs);
        if (!raster_discard && fs) {
            desc->setFragmentFunction(fs);
        } else if (MTL::Function* noop_fs = engGetNoopFragmentFunction(r.device)) {
            desc->setFragmentFunction(noop_fs);
        }
        if (depth_only) {
            desc->colorAttachments()->object(0)->setPixelFormat(color_pfs[0]);
            desc->colorAttachments()->object(0)->setWriteMask(MTL::ColorWriteMaskNone);
        } else {
            const uint32_t cmax = fb->is_default_fbo ? 1u : MGL_ABI_MAX_COLOR_ATTACHMENTS;
            for (uint32_t i = 0; i < cmax; ++i) {
                if (color_pfs[i] == MTL::PixelFormatInvalid) continue;
                auto* ca = desc->colorAttachments()->object(i);
                ca->setPixelFormat(color_pfs[i]);
                if (blend) {
                    applyBlendAttachment(ca, blend->attachments[i], color_pfs[i]);
                    if (blend->logic_op_enable != 0u &&
                        (((blend->logic_op_key >> (4u + 4u * i)) & 0xfu) != 0u)) {
                        ca->setBlendingEnabled(false);
                    }
                }
                if (raster_discard) ca->setWriteMask(MTL::ColorWriteMaskNone);
            }
        }
        if (depth_pf != MTL::PixelFormatInvalid) desc->setDepthAttachmentPixelFormat(depth_pf);
        if (stencil_pf != MTL::PixelFormatInvalid) desc->setStencilAttachmentPixelFormat(stencil_pf);
        desc->setRasterSampleCount(raster_samples);
        if (blend && engPixelFormatSupportsBlend(
                         desc->colorAttachments()->object(0)->pixelFormat())) {
            desc->setAlphaToCoverageEnabled(
                ((blend->alpha_to_coverage_and_one & 1u) != 0u) &&
                (raster_samples > 1u));
            desc->setAlphaToOneEnabled((blend->alpha_to_coverage_and_one & 2u) != 0u);
        }
        if (is_native_tess) {
            if (native_vplan->n_attribs > 0u) {
                MTL::VertexDescriptor* vdesc = MTL::VertexDescriptor::vertexDescriptor();
                for (uint32_t i = 0u; i < native_vplan->n_attribs && i < 32u; ++i) {
                    auto* a = vdesc->attributes()->object(native_vplan->attribs[i].index);
                    a->setFormat(static_cast<MTL::VertexFormat>(native_vplan->attribs[i].format));
                    a->setOffset(native_vplan->attribs[i].offset);
                    a->setBufferIndex(0u);
                }
                auto* lay = vdesc->layouts()->object(0u);
                lay->setStride(native_vplan->stride);
                lay->setStepFunction(MTL::VertexStepFunctionPerPatchControlPoint);
                lay->setStepRate(1u);
                desc->setVertexDescriptor(vdesc);
            }
            MTL::TessellationPartitionMode part = MTL::TessellationPartitionModeInteger;
            if (tess_gen_spacing == 0x8E7Bu /* GL_FRACTIONAL_ODD */) {
                part = MTL::TessellationPartitionModeFractionalOdd;
            } else if (tess_gen_spacing == 0x8E7Cu /* GL_FRACTIONAL_EVEN */) {
                part = MTL::TessellationPartitionModeFractionalEven;
            }
            desc->setTessellationPartitionMode(part);
            desc->setMaxTessellationFactor(64u);
            desc->setTessellationFactorFormat(MTL::TessellationFactorFormatHalf);
            desc->setTessellationControlPointIndexType(
                MTL::TessellationControlPointIndexTypeNone);
            desc->setTessellationFactorStepFunction(
                MTL::TessellationFactorStepFunctionPerPatch);
            desc->setTessellationOutputWindingOrder(
                tess_gen_vertex_order == 0x0900u /* GL_CW */
                    ? MTL::WindingClockwise
                    : MTL::WindingCounterClockwise);
            const bool uses_layer_vp = prog && ((prog->flags & (1u << 22)) != 0u);
            if (layered_target || uses_layer_vp) {
                desc->setInputPrimitiveTopology(
                    topo_class == 1u ? MTL::PrimitiveTopologyClassPoint
                                     : (topo_class == 2u ? MTL::PrimitiveTopologyClassLine
                                                         : MTL::PrimitiveTopologyClassTriangle));
            }
        } else {
            const bool uses_layer_vp = prog && ((prog->flags & (1u << 22)) != 0u);
            if (topo_class == 1u) {
                desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassPoint);
            } else if (layered_target || uses_layer_vp) {
                desc->setInputPrimitiveTopology(
                    topo_class == 2u ? MTL::PrimitiveTopologyClassLine
                                     : MTL::PrimitiveTopologyClassTriangle);
            }
        }
        NS::Error* err = nullptr;
        pso = engBinaryArchiveCache().createRenderPSO(r.device, desc, true, &err);
        if (!pso && !is_native_tess && topo_class != 1u) {
            desc->setInputPrimitiveTopology(
                layered_target ? MTL::PrimitiveTopologyClassUnspecified
                               : (topo_class == 2u ? MTL::PrimitiveTopologyClassLine
                                                   : MTL::PrimitiveTopologyClassTriangle));
            NS::Error* err2 = nullptr;
            pso = engBinaryArchiveCache().createRenderPSO(r.device, desc, true, &err2);
        }
        if (!pso && err && std::getenv("MGL_TESS_TRACE")) {
            std::fprintf(stderr, "[TESS] PSO error (native=%d): %s\n",
                         is_native_tess ? 1 : 0,
                         err->localizedDescription() ? err->localizedDescription()->utf8String() : "?");
        }
        desc->release();
        if (!pso) {
            if (fs) fs->release();
            return 0;
        }
        EnginePipelineCache& cache = engPipelineCache();
        const uint64_t retire_after = g_last_committed_tl.load(std::memory_order_acquire) + 2u;
        std::lock_guard<std::mutex> lock(cache.mutex);
        pso = cache.insertExtraLocked(pso_key, pso, ptvs_key, fs_key, retire_after);
    }
    if (fs) fs->release();

    void* renc_raw = engBeginRenderPassFB(&r, cb, fb, false, nullptr);
    if (!renc_raw) return 0;
    auto* renc = static_cast<MTL::RenderCommandEncoder*>(renc_raw);
    renc->setRenderPipelineState(pso);

    if (ds && !raster_discard) {
        MGLDepthStencilKey dsk{};
        mglLowerComputeDepthStencilKey(ds, &dsk);
        const bool has_depth =
            (!fb || fb->is_default_fbo ||
             fb->depth.texture_id != MGL_RESOURCE_ID_INVALID);
        const bool has_stencil =
            (!fb || fb->is_default_fbo ||
             fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID);
        if (!has_depth) {
            dsk.depth_test_enable = 0u;
            dsk.depth_write_enable = 0u;
            dsk.depth_func = 0x0207u; /* GL_ALWAYS */
        }
        if (!has_stencil) {
            dsk.stencil_test_enable = 0u;
        }
        /* ds->content_hash is 0 on ctx->fe_state (only set on block-pool intern);
         * hash the live depth/stencil fields directly so EngineDepthStencilCache never collides. */
        uint64_t dh = 0xD57E123456789ABFull;
        dh = fnvMix(dh, &dsk.depth_test_enable, sizeof(dsk.depth_test_enable));
        dh = fnvMix(dh, &dsk.depth_write_enable, sizeof(dsk.depth_write_enable));
        dh = fnvMix(dh, &dsk.depth_func, sizeof(dsk.depth_func));
        dh = fnvMix(dh, &dsk.stencil_test_enable, sizeof(dsk.stencil_test_enable));
        if (dsk.stencil_test_enable) {
            dh = fnvMix(dh, &ds->front, sizeof(ds->front));
            dh = fnvMix(dh, &ds->back, sizeof(ds->back));
        }
        dsk.hash = dh ? dh : 1ull;
        if (const void* dss = engResolveDSBlock(&r, &dsk, ds)) {
            renc->setDepthStencilState(static_cast<const MTL::DepthStencilState*>(dss));
        }
        renc->setStencilReferenceValues(ds->front.ref_value, ds->back.ref_value);
    }

    const bool gl_order = !fb->is_default_fbo;
    bool upper_left = false;
    if (raster) {
        upper_left = (raster->flags & (1u << 7)) != 0u;
        const bool invert_winding = (upper_left != gl_order);
        const uint32_t mtl_cull = (raster->flags & 1u)
            ? (raster->cull_mode == 1u ? 1u : (raster->cull_mode == 2u ? 2u : 0u)) : 0u;
        uint32_t mtl_winding = (raster->front_face == 0u) ? 1u : 0u;
        if (invert_winding) mtl_winding = (mtl_winding == 1u) ? 0u : 1u;
        renc->setCullMode(static_cast<MTL::CullMode>(mtl_cull));
        renc->setFrontFacingWinding(static_cast<MTL::Winding>(mtl_winding));
        renc->setTriangleFillMode(raster->polygon_mode == 1u
            ? MTL::TriangleFillModeLines : MTL::TriangleFillModeFill);
        renc->setDepthClipMode((raster->flags & (1u << 4))
            ? MTL::DepthClipModeClamp : MTL::DepthClipModeClip);
        if (raster->flags & (1u << 1)) {
            renc->setDepthBias(raster->depth_bias_units,
                               raster->depth_bias_factor,
                               raster->depth_bias_clamp);
        }
    }
    if (blend) {
        renc->setBlendColor(blend->blend_color[0], blend->blend_color[1],
                            blend->blend_color[2], blend->blend_color[3]);
    }

    if (vp) {
        const bool viewport_from_top = !gl_order;
        const bool scissor_from_top = !gl_order && !upper_left;
        const bool negative_viewport_height = (upper_left != gl_order);
        const uint32_t pass_h = fb->height;
        const uint32_t pass_w = fb->width;
        auto make_vp = [&](const MGLViewportRect& src) -> MTL::Viewport {
            double vx = src.x, vy = src.y, vw = src.width, vh = src.height;
            if (viewport_from_top && pass_h > 0u && vh > 0.0) {
                double my = static_cast<double>(pass_h) - (vy + vh);
                vy = my < 0.0 ? 0.0 : my;
            }
            if (negative_viewport_height && vh != 0.0) {
                vy = vy + vh;
                vh = -vh;
            }
            return MTL::Viewport{vx, vy, vw, vh, src.znear, src.zfar};
        };
        uint32_t vpc = vp->viewport_count;
        if (vpc > MGL_ABI_MAX_VIEWPORTS) vpc = MGL_ABI_MAX_VIEWPORTS;
        if (vpc > 1u) {
            MTL::Viewport mvps[MGL_ABI_MAX_VIEWPORTS];
            for (uint32_t i = 0; i < vpc; ++i) mvps[i] = make_vp(vp->viewports[i]);
            renc->setViewports(mvps, vpc);
        } else if (vp->viewports[0].width > 0.0 && vp->viewports[0].height > 0.0) {
            renc->setViewport(make_vp(vp->viewports[0]));
        }
        if (vp->scissor_enable_mask != 0u && pass_w > 0u && pass_h > 0u) {
            auto make_sc = [&](uint32_t idx) -> MTL::ScissorRect {
                if ((vp->scissor_enable_mask & (1u << idx)) == 0u) {
                    return MTL::ScissorRect{0u, 0u, pass_w, pass_h};
                }
                int32_t sx = vp->scissors[idx].x;
                int32_t sy = vp->scissors[idx].y;
                int32_t sw = vp->scissors[idx].width;
                int32_t sh = vp->scissors[idx].height;
                if (sw < 0) sw = 0;
                if (sh < 0) sh = 0;
                if (scissor_from_top) {
                    sy = static_cast<int32_t>(pass_h) - (sy + sh);
                }
                if (sx < 0) { sw += sx; sx = 0; }
                if (sy < 0) { sh += sy; sy = 0; }
                if (sw < 0) sw = 0;
                if (sh < 0) sh = 0;
                if (static_cast<uint32_t>(sx) > pass_w) { sx = static_cast<int32_t>(pass_w); sw = 0; }
                if (static_cast<uint32_t>(sy) > pass_h) { sy = static_cast<int32_t>(pass_h); sh = 0; }
                if (static_cast<uint32_t>(sx + sw) > pass_w) sw = static_cast<int32_t>(pass_w) - sx;
                if (static_cast<uint32_t>(sy + sh) > pass_h) sh = static_cast<int32_t>(pass_h) - sy;
                return MTL::ScissorRect{
                    static_cast<NS::UInteger>(sx), static_cast<NS::UInteger>(sy),
                    static_cast<NS::UInteger>(sw), static_cast<NS::UInteger>(sh)};
            };
            if (vpc > 1u) {
                MTL::ScissorRect mscs[MGL_ABI_MAX_VIEWPORTS];
                for (uint32_t i = 0; i < vpc; ++i) mscs[i] = make_sc(i);
                renc->setScissorRects(mscs, vpc);
            } else {
                renc->setScissorRect(make_sc(0u));
            }
        }
    }

    /* Bind Fragment stage resources (textures, samplers, UBOs, SSBOs, images, atomics). */
    if (rb) {
        bool fs_need_wrap = false;
        const uint32_t tcount = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
            ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
        uint64_t fs_smp_ids[32] = {};
        uint32_t fs_smp_count = 0u;
        uint64_t fs_first_smp_id = 0u;
        for (uint32_t i = 0u; i < tcount; ++i) {
            const MGLTextureBindingSlot& ts = rb->texture_slots[i];
            if (ts.stage != MGL_ABI_STAGE_FS) continue;
            if (ts.flags & MGL_ABI_TEX_FLAG_WRAP_TABLE) fs_need_wrap = true;
            if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
                if (void* mt = mglResourceTableGetObject(res_tbl, ts.texture_id)) {
                    renc->setFragmentTexture(static_cast<MTL::Texture*>(mt), ts.metal_slot);
                }
            }
            if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
                if (void* ms = mglResourceTableGetObject(res_tbl, ts.sampler_id)) {
                    MTL::SamplerState* smp = static_cast<MTL::SamplerState*>(ms);
                    const uint32_t sslot = ts.sampler_slot;
                    if (sslot < MGL_SHADOW_MAX_SAMPLERS) {
                        renc->setFragmentSamplerState(smp, sslot);
                    }
                    if (sslot < 32u) {
                        const uint64_t sid = smp->gpuResourceID()._impl;
                        fs_smp_ids[sslot] = sid;
                        if (fs_first_smp_id == 0u) fs_first_smp_id = sid;
                        if (sslot + 1u > fs_smp_count) fs_smp_count = sslot + 1u;
                    }
                }
            }
        }
        if (fs_smp_count > MGL_SHADOW_MAX_SAMPLERS) {
            for (uint32_t k = 0u; k < fs_smp_count; ++k) {
                if (fs_smp_ids[k] == 0u) fs_smp_ids[k] = fs_first_smp_id;
            }
            renc->setFragmentBytes(fs_smp_ids, fs_smp_count * sizeof(uint64_t),
                                   MGL_ABI_SAMPLER_TABLE_BUFFER_INDEX);
        }
        const uint32_t bcount = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
            ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
        for (uint32_t i = 0u; i < bcount; ++i) {
            const MGLBufferBindingSlot& bs = rb->buffer_slots[i];
            if (bs.stage != MGL_ABI_STAGE_FS) continue;
            if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
                if (void* mb = mglResourceTableGetObject(res_tbl, bs.buffer_id)) {
                    renc->setFragmentBuffer(static_cast<MTL::Buffer*>(mb), bs.offset, bs.metal_slot);
                }
            }
        }
        static const MGLSamplerWrapSlot kZeroWrap[MGL_SAMPLER_WRAP_SLOT_COUNT] = {};
        renc->setFragmentBytes(
            fs_need_wrap ? rb->sampler_wrap_fs : kZeroWrap,
            sizeof(MGLSamplerWrapSlot) * MGL_SAMPLER_WRAP_SLOT_COUNT,
            MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX);
    }
    if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID && uni->fs_size > 0u) {
        if (void* mu = mglResourceTableGetObject(res_tbl, uni->arena_buffer_id)) {
            renc->setFragmentBuffer(static_cast<MTL::Buffer*>(mu), uni->fs_offset,
                                    MGL_SHADOW_MAX_BUFFERS - 1u);
        }
    }
    {
        const bool origin_lower = misc && ((misc->flags & (1u << 3)) != 0u);
        const int point_lower_left = (origin_lower != gl_order) ? 1 : 0;
        uint32_t num_samples = ((*fb).samples > 1u) ? (*fb).samples : 1u;
        uint32_t sample_buffers = (num_samples > 1u) ? 1u : 0u;
        if (!sample_buffers && !fb->is_default_fbo) {
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((fb->color_attachment_mask & (1u << ci)) != 0u &&
                    (fb->color[ci].pad[1] & 1u) != 0u) {
                    sample_buffers = 1u;
                    break;
                }
            }
            if (!sample_buffers &&
                ((fb->depth.texture_id != MGL_RESOURCE_ID_INVALID && (fb->depth.pad[1] & 1u) != 0u) ||
                 (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID && (fb->stencil.pad[1] & 1u) != 0u))) {
                sample_buffers = 1u;
            }
        }
        const int fragcoord_from_top = (!upper_left && !gl_order) ? 1 : 0;
        const uint32_t all_mask =
            (num_samples >= 32u) ? 0xFFFFFFFFu : ((1u << num_samples) - 1u);
        const bool sm_en = misc && ((misc->flags & (1u << 5)) != 0u);
        const uint32_t eff_sm =
            sm_en ? (misc->sample_mask & all_mask) : all_mask;
        const int ss_active =
            (num_samples > 1u) && misc && ((misc->flags & (1u << 2)) != 0u) &&
            (misc->min_sample_shading > 0.0f) ? 1 : 0;
        float frag_params[6];
        mglRenderFillFragCoordSlot(1, 1, fb->height, fragcoord_from_top,
                                   num_samples, sample_buffers,
                                   forced_sample_id >= 0 ? 1 : 0,
                                   forced_sample_id >= 0 ? static_cast<uint32_t>(forced_sample_id) : 0u,
                                   point_lower_left, ss_active, eff_sm, frag_params);
        renc->setFragmentBytes(frag_params, sizeof(frag_params),
                               MGL_ABI_FRAG_COORD_PARAMS_BUFFER_INDEX);
    }
    if (prog && (prog->flags & (1u << 16)) != 0u) {
        if (void* bh = mglRenderBindBindlessHeap(&r, renc)) {
            renc->setFragmentBuffer(static_cast<MTL::Buffer*>(bh), 0u,
                                    kMGLBindlessHeapBufferIndex);
        }
    }

    *out_renc = renc;
    return 1;
#else
    (void)mtl_cb; (void)ptvs_fn; (void)ptvs_key; (void)native_vplan;
    (void)tess_gen_spacing; (void)tess_gen_vertex_order; (void)prog_block;
    (void)fb_block; (void)blend_block; (void)raster_block; (void)ds_block;
    (void)vp_block; (void)res_block; (void)uni_block; (void)misc_block;
    (void)output_primitive; (void)forced_sample_id;
    return 0;
#endif
}

int mglRenderExpansionBeginRaster(void* mtl_cb,
                                    void* ptvs_fn,
                                    uint64_t ptvs_key,
                                    const void* prog_block,
                                    const void* fb_block,
                                    const void* blend_block,
                                    const void* raster_block,
                                    const void* ds_block,
                                    const void* vp_block,
                                    const void* res_block,
                                    const void* uni_block,
                                    const void* misc_block,
                                    uint32_t output_primitive,
                                    void** out_renc) {
    return engExpansionBeginRasterCommon(
        mtl_cb, ptvs_fn, ptvs_key, nullptr, 0u, 0u,
        prog_block, fb_block, blend_block, raster_block, ds_block, vp_block,
        res_block, uni_block, misc_block, output_primitive, -1, out_renc);
}

int mglRenderExpansionBeginRasterSample(void* mtl_cb,
                                          void* ptvs_fn,
                                          uint64_t ptvs_key,
                                          const void* prog_block,
                                          const void* fb_block,
                                          const void* blend_block,
                                          const void* raster_block,
                                          const void* ds_block,
                                          const void* vp_block,
                                          const void* res_block,
                                          const void* uni_block,
                                          const void* misc_block,
                                          uint32_t output_primitive,
                                          int forced_sample_id,
                                          void** out_renc) {
    return engExpansionBeginRasterCommon(
        mtl_cb, ptvs_fn, ptvs_key, nullptr, 0u, 0u,
        prog_block, fb_block, blend_block, raster_block, ds_block, vp_block,
        res_block, uni_block, misc_block, output_primitive, forced_sample_id, out_renc);
}

int mglRenderExpansionBeginNativeTess(void* mtl_cb,
                                        void* tes_fn,
                                        uint64_t tes_key,
                                        const void* vertex_plan,
                                        uint32_t tess_gen_spacing,
                                        uint32_t tess_gen_vertex_order,
                                        const void* prog_block,
                                        const void* fb_block,
                                        const void* blend_block,
                                        const void* raster_block,
                                        const void* ds_block,
                                        const void* vp_block,
                                        const void* res_block,
                                        const void* uni_block,
                                        const void* misc_block,
                                        void** out_renc) {
    return engExpansionBeginRasterCommon(
        mtl_cb, tes_fn, tes_key,
        static_cast<const MGLTessNativeVertexPlan*>(vertex_plan),
        tess_gen_spacing, tess_gen_vertex_order,
        prog_block, fb_block, blend_block, raster_block, ds_block, vp_block,
        res_block, uni_block, misc_block, 3u /* Triangles */, -1, out_renc);
}

void* mglRenderZeroDummyBuffer64(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MTL::Device* dev = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        dev = r.device;
    }
    return engZeroDummy64State().get(dev);
#else
    return nullptr;
#endif
}

int mglRenderAcquireScratchBuffer(uint64_t min_bytes,
                                    int pin_shared,
                                    void** out_mtl_buffer,
                                    void** out_cpu_ptr,
                                    uint64_t* out_capacity,
                                    uint32_t* out_size_class) {
    if (out_mtl_buffer) *out_mtl_buffer = nullptr;
    if (out_cpu_ptr) *out_cpu_ptr = nullptr;
    if (out_capacity) *out_capacity = 0u;
    if (out_size_class) *out_size_class = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!out_mtl_buffer) return 0;
    if (min_bytes == 0u) min_bytes = 64u;
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    MGLMemoryPool* pool = rt ? mglRuntimeMemoryPool(rt) : nullptr;
    MGLTimeline* tl = rt ? mglRuntimeTimeline(rt) : nullptr;
    if (!pool) return 0;
    const MGLTimelineValue completed = tl ? mglTimelineCompletedValue(tl) : 0u;
    MGLPoolBuffer pb{};
    if (!mglMemoryPoolAcquireBuffer(pool, min_bytes, pin_shared != 0, completed, &pb) ||
        !pb.mtl_buffer) {
        return 0;
    }
    *out_mtl_buffer = pb.mtl_buffer;
    if (out_cpu_ptr) *out_cpu_ptr = pb.cpu_ptr;
    if (out_capacity) *out_capacity = pb.capacity;
    if (out_size_class) *out_size_class = pb.size_class;
    return 1;
#else
    (void)min_bytes; (void)pin_shared;
    return 0;
#endif
}

void mglRenderRecycleScratchBuffer(void* mtl_buffer,
                                     void* cpu_ptr,
                                     uint64_t capacity,
                                     uint32_t size_class,
                                     int pin_shared,
                                     int already_idle) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!mtl_buffer) return;
    mgl::Renderer& r = mgl::renderer();
    MGLRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.runtime;
    }
    MGLMemoryPool* pool = rt ? mglRuntimeMemoryPool(rt) : nullptr;
    if (!pool) {
        static_cast<MTL::Buffer*>(mtl_buffer)->release();
        return;
    }
    MGLPoolBuffer pb{};
    pb.mtl_buffer = mtl_buffer;
    pb.cpu_ptr = static_cast<uint8_t*>(cpu_ptr);
    pb.capacity = capacity;
    pb.size_class = size_class;
    pb.is_shared = (pin_shared != 0);
    const MGLTimelineValue retire_after =
        already_idle ? 0u : g_last_committed_tl.load(std::memory_order_acquire);
    mglMemoryPoolRecycleBuffer(pool, &pb, retire_after);
#else
    (void)mtl_buffer; (void)cpu_ptr; (void)capacity; (void)size_class;
    (void)pin_shared; (void)already_idle;
#endif
}

void mglRenderExpansionEndRaster(void* mtl_cb, void* mtl_renc, int wait_for_cpu) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (auto* renc = static_cast<MTL::RenderCommandEncoder*>(mtl_renc)) {
        renc->endEncoding();
        renc->release();
    }
    mglRenderExpansionCommitCb(mtl_cb, wait_for_cpu);
#else
    (void)mtl_cb; (void)mtl_renc; (void)wait_for_cpu;
#endif
}

}  // extern "C"
