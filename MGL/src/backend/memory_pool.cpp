/* SPDX-License-Identifier: LGPL-3.0-only */
#include "memory_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <vector>

#ifndef MGL_MEMORY_POOL_DRY_RUN
#include <Metal/Metal.hpp>
#endif

namespace {

constexpr uint64_t kDefaultRingBytes = 32ull * 1024ull * 1024ull;
constexpr uint64_t kDefaultEncodeRingBytes = 4ull * 1024ull * 1024ull;
constexpr uint64_t kMinAlign = 16ull;
constexpr uint32_t kMinClassShift = 12u; /* 4 KB */
constexpr uint32_t kMaxClassShift = 26u; /* 64 MB */
constexpr uint32_t kNumSizeClasses = (kMaxClassShift - kMinClassShift) + 1u;
constexpr size_t   kMaxCachedPerClass = 16u;

inline uint64_t alignUp(uint64_t v, uint64_t a) {
    if (a < kMinAlign) a = kMinAlign;
    const uint64_t mask = a - 1ull;
    return (v + mask) & ~mask;
}

inline uint32_t sizeToClass(uint64_t bytes, uint64_t* rounded_out) {
    uint32_t shift = kMinClassShift;
    uint64_t cap = 1ull << shift;
    while (cap < bytes && shift < kMaxClassShift) {
        shift++;
        cap <<= 1;
    }
    if (rounded_out) *rounded_out = std::max(cap, bytes);
    return shift - kMinClassShift;
}

struct RingFence {
    MGLTimelineValue timeline;
    uint64_t         end_cursor;
};

struct UploadRing {
    void    *mtl_buf = nullptr;
    uint8_t *cpu = nullptr;
    uint64_t cap = 0;
    uint64_t alloc_cursor = 0;   /* monotonic logical byte cursor */
    std::atomic<uint64_t> alloc_cursor_atomic{0u};
    uint64_t reclaim_cursor = 0; /* monotonic GPU-reclaimed byte cursor */
    uint64_t last_fenced_cursor = 0;
    std::deque<RingFence> fences;
};

struct RecycledBuf {
    MGLPoolBuffer    buf;
    MGLTimelineValue retire_after;
};

void releaseRawMalloc(void* obj, void* /*user*/) {
    std::free(obj);
}

#ifndef MGL_MEMORY_POOL_DRY_RUN
void releaseMtlBuffer(void* obj, void* /*user*/) {
    if (obj) {
        static_cast<MTL::Buffer*>(obj)->release();
    }
}
#endif

bool allocFromRingLocked(UploadRing& r,
                         uint64_t size,
                         uint64_t align,
                         uint64_t* out_offset,
                         uint64_t* out_wraps) {
    const uint64_t alloc_size = alignUp(size, align);
    if (!r.mtl_buf || r.cap == 0 || alloc_size > r.cap) {
        return false;
    }
    const uint64_t phys_head = r.alloc_cursor % r.cap;

    /* Case 1: fits before the physical end of the ring buffer. */
    const uint64_t phys_start = alignUp(phys_head, align);
    if (phys_start + alloc_size <= r.cap) {
        const uint64_t new_cursor =
            r.alloc_cursor + (phys_start - phys_head) + alloc_size;
        if (new_cursor - r.reclaim_cursor <= r.cap) {
            r.alloc_cursor = new_cursor;
            r.alloc_cursor_atomic.store(r.alloc_cursor, std::memory_order_release);
            if (out_offset) *out_offset = phys_start;
            return true;
        }
        return false;
    }

    /* Case 2: wrap to physical offset 0. */
    const uint64_t wrap_pad = r.cap - phys_head;
    if (r.reclaim_cursor == r.alloc_cursor) {
        /* Ring is completely empty: discard tail padding without consuming
         * logical ring capacity. */
        r.reclaim_cursor += wrap_pad;
        r.alloc_cursor += wrap_pad;
        if (r.last_fenced_cursor < r.reclaim_cursor) {
            r.last_fenced_cursor = r.reclaim_cursor;
        }
        r.alloc_cursor += alloc_size;
        r.alloc_cursor_atomic.store(r.alloc_cursor, std::memory_order_release);
        if (out_offset) *out_offset = 0;
        if (out_wraps) (*out_wraps)++;
        return true;
    }
    const uint64_t new_cursor = r.alloc_cursor + wrap_pad + alloc_size;
    if (new_cursor - r.reclaim_cursor <= r.cap) {
        r.alloc_cursor = new_cursor;
        r.alloc_cursor_atomic.store(r.alloc_cursor, std::memory_order_release);
        if (out_offset) *out_offset = 0;
        if (out_wraps) (*out_wraps)++;
        return true;
    }
    return false;
}

void markFenceAtLocked(UploadRing& r,
                       MGLTimelineValue timeline_value,
                       uint64_t end_cursor) {
    if (end_cursor > r.alloc_cursor) {
        end_cursor = r.alloc_cursor;
    }
    if (end_cursor <= r.reclaim_cursor || end_cursor <= r.last_fenced_cursor) {
        return;
    }
    r.last_fenced_cursor = end_cursor;
    if (!r.fences.empty() && r.fences.back().timeline == timeline_value) {
        if (end_cursor > r.fences.back().end_cursor) {
            r.fences.back().end_cursor = end_cursor;
        }
        return;
    }
    r.fences.push_back(RingFence{timeline_value, end_cursor});
}

void reclaimRingLocked(UploadRing& r, MGLTimelineValue completed_timeline) {
    while (!r.fences.empty() &&
           r.fences.front().timeline <= completed_timeline) {
        if (r.fences.front().end_cursor > r.reclaim_cursor) {
            r.reclaim_cursor = r.fences.front().end_cursor;
        }
        r.fences.pop_front();
    }
}

}  // namespace

struct MGLMemoryPool {
    mutable std::mutex mutex;
    void           *mtl_device = nullptr;
    MGLRetireQueue *retire_queue = nullptr;

    /* UMA Shared Upload Rings */
    UploadRing main_ring;
    UploadRing encode_ring;
    std::atomic<uint64_t> last_reclaimed_tl{0u};

    /* Size-class pools: [0] = Private, [1] = Shared */
    std::vector<RecycledBuf> buckets[2][kNumSizeClasses];

    MGLMemoryPoolStats stats{};

    void* allocBacking(uint64_t bytes, bool shared, uint8_t** cpu_out, bool untracked = true) {
        if (cpu_out) *cpu_out = nullptr;
        (void)untracked;
#ifndef MGL_MEMORY_POOL_DRY_RUN
        if (mtl_device) {
            auto* dev = static_cast<MTL::Device*>(mtl_device);
            MTL::ResourceOptions opts =
                shared ? (MTL::ResourceStorageModeShared |
                          MTL::ResourceCPUCacheModeDefaultCache)
                       : MTL::ResourceStorageModePrivate;
            if (untracked) {
                opts |= MTL::ResourceHazardTrackingModeUntracked;
            }
            MTL::Buffer* b = dev->newBuffer(static_cast<NS::UInteger>(bytes), opts);
            if (!b) return nullptr;
            if (shared && cpu_out) {
                *cpu_out = static_cast<uint8_t*>(b->contents());
            }
            return b;
        }
#endif
        void* p = std::malloc(static_cast<size_t>(bytes));
        if (p && shared && cpu_out) {
            *cpu_out = static_cast<uint8_t*>(p);
        }
        return p;
    }

    void freeBacking(void* obj) {
        if (!obj) return;
#ifndef MGL_MEMORY_POOL_DRY_RUN
        if (mtl_device) {
            static_cast<MTL::Buffer*>(obj)->release();
            return;
        }
#endif
        std::free(obj);
    }

    MGLRetireReleaseFn releaseFn() const {
#ifndef MGL_MEMORY_POOL_DRY_RUN
        if (mtl_device) return &releaseMtlBuffer;
#endif
        return &releaseRawMalloc;
    }
};

MGLMemoryPool* mglMemoryPoolCreate(void* mtl_device,
                                   uint64_t ring_capacity_bytes,
                                   MGLRetireQueue* retire_queue) {
    auto* pool = new (std::nothrow) MGLMemoryPool();
    if (!pool) return nullptr;
    pool->mtl_device = mtl_device;
    pool->retire_queue = retire_queue;
    pool->main_ring.cap = ring_capacity_bytes
        ? alignUp(ring_capacity_bytes, 4096ull)
        : kDefaultRingBytes;
    pool->main_ring.mtl_buf = pool->allocBacking(
        pool->main_ring.cap, true, &pool->main_ring.cpu);
    if (!pool->main_ring.mtl_buf) {
        delete pool;
        return nullptr;
    }
    pool->encode_ring.cap = kDefaultEncodeRingBytes;
    return pool;
}

void mglMemoryPoolDestroy(MGLMemoryPool* pool) {
    if (!pool) return;
    for (int s = 0; s < 2; ++s) {
        for (uint32_t c = 0; c < kNumSizeClasses; ++c) {
            for (auto& rb : pool->buckets[s][c]) {
                pool->freeBacking(rb.buf.mtl_buffer);
            }
            pool->buckets[s][c].clear();
        }
    }
    pool->freeBacking(pool->encode_ring.mtl_buf);
    pool->encode_ring.mtl_buf = nullptr;
    pool->freeBacking(pool->main_ring.mtl_buf);
    pool->main_ring.mtl_buf = nullptr;
    delete pool;
}

void mglMemoryPoolReclaim(MGLMemoryPool* pool, MGLTimelineValue completed_timeline) {
    if (!pool) return;
    if (completed_timeline <= pool->last_reclaimed_tl.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(pool->mutex);
    reclaimRingLocked(pool->main_ring, completed_timeline);
    reclaimRingLocked(pool->encode_ring, completed_timeline);
    uint64_t cur = pool->last_reclaimed_tl.load(std::memory_order_relaxed);
    if (completed_timeline > cur) {
        pool->last_reclaimed_tl.store(completed_timeline, std::memory_order_release);
    }
}

bool mglMemoryPoolAllocUploadEx(MGLMemoryPool* pool,
                                uint64_t size,
                                uint64_t align,
                                MGLTimelineValue current_timeline,
                                bool retire_overflow_on_pool,
                                MGLUploadSlice* out_slice) {
    if (!pool || !out_slice || size == 0) return false;
    std::lock_guard<std::mutex> lock(pool->mutex);
    std::memset(out_slice, 0, sizeof(*out_slice));
    const uint64_t eff_align = align ? align : kMinAlign;
    const uint64_t alloc_size = alignUp(size, eff_align);

    uint64_t start = 0;
    if (allocFromRingLocked(pool->main_ring, size, eff_align,
                            &start, &pool->stats.ring_wraps)) {
        out_slice->mtl_buffer = pool->main_ring.mtl_buf;
        out_slice->cpu_ptr = pool->main_ring.cpu ? (pool->main_ring.cpu + start) : nullptr;
        out_slice->offset = start;
        out_slice->size = size;
        out_slice->is_overflow = false;
        pool->stats.ring_allocs++;
        pool->stats.ring_bytes += alloc_size;
        return true;
    }

    /* Ring full or oversized allocation: allocate standalone Shared overflow buffer.
     * Callers managing ResourceTable retirement pass retire_overflow_on_pool=false. */
    uint8_t* cpu = nullptr;
    void* buf = pool->allocBacking(alloc_size, true, &cpu);
    if (!buf) return false;
    out_slice->mtl_buffer = buf;
    out_slice->cpu_ptr = cpu;
    out_slice->offset = 0;
    out_slice->size = size;
    out_slice->is_overflow = true;
    pool->stats.ring_overflows++;
    if (retire_overflow_on_pool && pool->retire_queue) {
        mglRetireQueuePush(pool->retire_queue, current_timeline, buf, pool->releaseFn(), nullptr);
    }
    return true;
}

bool mglMemoryPoolAllocUpload(MGLMemoryPool* pool,
                              uint64_t size,
                              uint64_t align,
                              MGLTimelineValue current_timeline,
                              MGLUploadSlice* out_slice) {
    return mglMemoryPoolAllocUploadEx(pool, size, align, current_timeline,
                                      /*retire_overflow_on_pool=*/true, out_slice);
}

uint64_t mglMemoryPoolGetUploadCursor(const MGLMemoryPool* pool) {
    if (!pool) return 0u;
    return pool->main_ring.alloc_cursor_atomic.load(std::memory_order_acquire);
}

void mglMemoryPoolMarkRingFenceAt(MGLMemoryPool* pool,
                                  MGLTimelineValue timeline_value,
                                  uint64_t end_cursor) {
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mutex);
    markFenceAtLocked(pool->main_ring, timeline_value, end_cursor);
}

void mglMemoryPoolMarkRingFence(MGLMemoryPool* pool, MGLTimelineValue timeline_value) {
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mutex);
    markFenceAtLocked(pool->main_ring, timeline_value, pool->main_ring.alloc_cursor);
}

bool mglMemoryPoolAllocEncodeUpload(MGLMemoryPool* pool,
                                    uint64_t size,
                                    uint64_t align,
                                    MGLTimelineValue current_timeline,
                                    MGLUploadSlice* out_slice) {
    if (!pool || !out_slice || size == 0) return false;
    std::lock_guard<std::mutex> lock(pool->mutex);
    std::memset(out_slice, 0, sizeof(*out_slice));
    const uint64_t eff_align = align ? align : kMinAlign;
    const uint64_t alloc_size = alignUp(size, eff_align);

    if (!pool->encode_ring.mtl_buf && alloc_size <= pool->encode_ring.cap) {
        pool->encode_ring.mtl_buf = pool->allocBacking(
            pool->encode_ring.cap, true, &pool->encode_ring.cpu);
    }

    uint64_t start = 0;
    if (allocFromRingLocked(pool->encode_ring, size, eff_align,
                            &start, &pool->stats.ring_wraps)) {
        out_slice->mtl_buffer = pool->encode_ring.mtl_buf;
        out_slice->cpu_ptr = pool->encode_ring.cpu
            ? (pool->encode_ring.cpu + start)
            : nullptr;
        out_slice->offset = start;
        out_slice->size = size;
        out_slice->is_overflow = false;
        pool->stats.ring_allocs++;
        pool->stats.ring_bytes += alloc_size;
        return true;
    }

    uint8_t* cpu = nullptr;
    void* buf = pool->allocBacking(alloc_size, true, &cpu);
    if (!buf) return false;
    out_slice->mtl_buffer = buf;
    out_slice->cpu_ptr = cpu;
    out_slice->offset = 0;
    out_slice->size = size;
    out_slice->is_overflow = true;
    pool->stats.ring_overflows++;
    if (pool->retire_queue) {
        mglRetireQueuePush(pool->retire_queue, current_timeline, buf,
                           pool->releaseFn(), nullptr);
    }
    return true;
}

void mglMemoryPoolMarkEncodeRingFence(MGLMemoryPool* pool,
                                      MGLTimelineValue timeline_value) {
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mutex);
    markFenceAtLocked(pool->encode_ring, timeline_value,
                      pool->encode_ring.alloc_cursor);
}

bool mglMemoryPoolAcquireBuffer(MGLMemoryPool* pool,
                                uint64_t min_bytes,
                                bool pin_shared,
                                MGLTimelineValue completed_timeline,
                                MGLPoolBuffer* out_buf) {
    if (!pool || !out_buf || min_bytes == 0) return false;
    std::lock_guard<std::mutex> lock(pool->mutex);
    uint64_t cap = 0;
    const uint32_t cls = sizeToClass(min_bytes, &cap);
    const int sidx = pin_shared ? 1 : 0;

    if (cap <= (1ull << kMaxClassShift)) {
        auto& vec = pool->buckets[sidx][cls];
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i].retire_after <= completed_timeline && vec[i].buf.capacity >= min_bytes) {
                *out_buf = vec[i].buf;
                vec[i] = vec.back();
                vec.pop_back();
                pool->stats.pool_hits++;
                return true;
            }
        }
    }

    uint8_t* cpu = nullptr;
    void* mtl_buf = pool->allocBacking(cap, pin_shared, &cpu, /*untracked=*/false);
    if (!mtl_buf) return false;
    out_buf->mtl_buffer = mtl_buf;
    out_buf->cpu_ptr = cpu;
    out_buf->capacity = cap;
    out_buf->size_class = cls;
    out_buf->is_shared = pin_shared;
    pool->stats.pool_misses++;
    return true;
}

void mglMemoryPoolRecycleBuffer(MGLMemoryPool* pool,
                                const MGLPoolBuffer* buf,
                                MGLTimelineValue retire_after) {
    if (!pool || !buf || !buf->mtl_buffer) return;
    std::lock_guard<std::mutex> lock(pool->mutex);
    const int sidx = buf->is_shared ? 1 : 0;
    const uint32_t cls = buf->size_class;
    if (cls < kNumSizeClasses &&
        buf->capacity <= (1ull << kMaxClassShift) &&
        pool->buckets[sidx][cls].size() < kMaxCachedPerClass) {
        pool->buckets[sidx][cls].push_back(RecycledBuf{*buf, retire_after});
        pool->stats.pool_recycled++;
        return;
    }
    if (pool->retire_queue) {
        mglRetireQueuePush(pool->retire_queue, retire_after, buf->mtl_buffer,
                           pool->releaseFn(), nullptr);
    } else {
        pool->freeBacking(buf->mtl_buffer);
    }
}

MGLMemoryPoolStats mglMemoryPoolGetStats(const MGLMemoryPool* pool) {
    if (!pool) return MGLMemoryPoolStats{};
    std::lock_guard<std::mutex> lock(pool->mutex);
    return pool->stats;
}
