/* SPDX-License-Identifier: LGPL-3.0-only */
#include "memory_pool.h"

#include <algorithm>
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
    uint64_t         end_offset;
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

}  // namespace

struct MGLMemoryPool {
    mutable std::mutex mutex;
    void           *mtl_device = nullptr;
    MGLRetireQueue *retire_queue = nullptr;

    /* UMA Shared Upload Ring */
    void    *ring_mtl_buf = nullptr;
    uint8_t *ring_cpu = nullptr;
    uint64_t ring_cap = 0;
    uint64_t ring_head = 0; /* next write offset */
    uint64_t ring_tail = 0; /* oldest in-flight offset */
    bool     ring_full = false;
    std::deque<RingFence> ring_fences;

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
    pool->ring_cap = ring_capacity_bytes ? alignUp(ring_capacity_bytes, 4096ull) : kDefaultRingBytes;
    pool->ring_mtl_buf = pool->allocBacking(pool->ring_cap, true, &pool->ring_cpu);
    if (!pool->ring_mtl_buf) {
        delete pool;
        return nullptr;
    }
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
    pool->freeBacking(pool->ring_mtl_buf);
    delete pool;
}

void mglMemoryPoolReclaim(MGLMemoryPool* pool, MGLTimelineValue completed_timeline) {
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mutex);
    while (!pool->ring_fences.empty() &&
           pool->ring_fences.front().timeline <= completed_timeline) {
        pool->ring_tail = pool->ring_fences.front().end_offset;
        pool->ring_fences.pop_front();
        pool->ring_full = false;
    }
}

bool mglMemoryPoolAllocUpload(MGLMemoryPool* pool,
                              uint64_t size,
                              uint64_t align,
                              MGLTimelineValue current_timeline,
                              MGLUploadSlice* out_slice) {
    if (!pool || !out_slice || size == 0) return false;
    std::lock_guard<std::mutex> lock(pool->mutex);
    std::memset(out_slice, 0, sizeof(*out_slice));
    const uint64_t alloc_size = alignUp(size, align);

    if (alloc_size <= pool->ring_cap && !pool->ring_full) {
        uint64_t start = alignUp(pool->ring_head, align);
        bool fits = false;
        if (pool->ring_head >= pool->ring_tail) {
            if (start + alloc_size <= pool->ring_cap) {
                fits = true;
            } else if (alloc_size <= pool->ring_tail) {
                start = 0;
                fits = true;
                pool->stats.ring_wraps++;
            }
        } else {
            if (start + alloc_size <= pool->ring_tail) {
                fits = true;
            }
        }

        if (fits) {
            pool->ring_head = start + alloc_size;
            if (pool->ring_head == pool->ring_cap) {
                pool->ring_head = 0;
                pool->stats.ring_wraps++;
            }
            if (pool->ring_head == pool->ring_tail) {
                pool->ring_full = true;
            }
            out_slice->mtl_buffer = pool->ring_mtl_buf;
            out_slice->cpu_ptr = pool->ring_cpu ? (pool->ring_cpu + start) : nullptr;
            out_slice->offset = start;
            out_slice->size = size;
            out_slice->is_overflow = false;
            pool->stats.ring_allocs++;
            pool->stats.ring_bytes += alloc_size;
            return true;
        }
    }

    /* Ring full or oversized allocation: allocate standalone Shared overflow buffer
     * and schedule retirement on current_timeline. */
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
        mglRetireQueuePush(pool->retire_queue, current_timeline, buf, pool->releaseFn(), nullptr);
    }
    return true;
}

void mglMemoryPoolMarkRingFence(MGLMemoryPool* pool, MGLTimelineValue timeline_value) {
    if (!pool) return;
    std::lock_guard<std::mutex> lock(pool->mutex);
    if (!pool->ring_fences.empty() && pool->ring_fences.back().timeline == timeline_value) {
        pool->ring_fences.back().end_offset = pool->ring_head;
        return;
    }
    pool->ring_fences.push_back(RingFence{timeline_value, pool->ring_head});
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
