/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_MEMORY_POOL_H
#define MGL_BACKEND_MEMORY_POOL_H

#include "../abi/mgl_handles.h"
#include "retire_queue.h"
#include "timeline.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Apple Silicon UMA-only Upload Ring + Size-Class Buffer Pool.
 * Zero MTLStorageModeManaged; all CPU-accessible buffers use StorageModeShared. */

typedef struct MGLUploadSlice {
    void            *mtl_buffer; /* MTL::Buffer* (or malloc ptr in dry-run) */
    uint8_t         *cpu_ptr;
    uint64_t         offset;
    uint64_t         size;
    bool             is_overflow;
} MGLUploadSlice;

typedef struct MGLPoolBuffer {
    void            *mtl_buffer; /* MTL::Buffer* (or malloc ptr in dry-run) */
    uint8_t         *cpu_ptr;    /* non-null for Shared buffers */
    uint64_t         capacity;
    uint32_t         size_class;
    bool             is_shared;
} MGLPoolBuffer;

typedef struct MGLMemoryPoolStats {
    uint64_t ring_allocs;
    uint64_t ring_bytes;
    uint64_t ring_wraps;
    uint64_t ring_overflows;
    uint64_t pool_hits;
    uint64_t pool_misses;
    uint64_t pool_recycled;
} MGLMemoryPoolStats;

typedef struct MGLMemoryPool MGLMemoryPool;

/* Pass mtl_device == NULL for GPU-free unit-test (malloc-backed) mode. */
MGLMemoryPool *mglMemoryPoolCreate(void *mtl_device,
                                   uint64_t ring_capacity_bytes,
                                   MGLRetireQueue *retire_queue);
void mglMemoryPoolDestroy(MGLMemoryPool *pool);

/* Reclaim completed upload-ring ranges and recycle expired pool buffers. */
void mglMemoryPoolReclaim(MGLMemoryPool *pool, MGLTimelineValue completed_timeline);

/* Allocate `size` bytes aligned to `align` (min 256B for Metal constant/vertex
 * buffers) from the UMA Shared upload ring; falls back to an overflow buffer
 * (retired automatically on `current_timeline`) if the ring is full. */
bool mglMemoryPoolAllocUpload(MGLMemoryPool *pool,
                              uint64_t size,
                              uint64_t align,
                              MGLTimelineValue current_timeline,
                              MGLUploadSlice *out_slice);

bool mglMemoryPoolAllocUploadEx(MGLMemoryPool *pool,
                                uint64_t size,
                                uint64_t align,
                                MGLTimelineValue current_timeline,
                                bool retire_overflow_on_pool,
                                MGLUploadSlice *out_slice);

/* Return the current monotonic logical cursor for the main upload ring. */
uint64_t mglMemoryPoolGetUploadCursor(const MGLMemoryPool *pool);

/* Record that all main upload-ring bytes allocated up to `end_cursor` are
 * referenced by `timeline_value` (call at command-buffer commit boundary). */
void mglMemoryPoolMarkRingFenceAt(MGLMemoryPool *pool,
                                  MGLTimelineValue timeline_value,
                                  uint64_t end_cursor);

/* Record that all upload ring bytes allocated up to now are referenced by
 * `timeline_value` (call at command-buffer commit boundary). */
void mglMemoryPoolMarkRingFence(MGLMemoryPool *pool, MGLTimelineValue timeline_value);

/* Dedicated upload ring for encode-thread-local allocations (e.g. emulated
 * index expansion) so they never interleave with main-thread upload slices. */
bool mglMemoryPoolAllocEncodeUpload(MGLMemoryPool *pool,
                                    uint64_t size,
                                    uint64_t align,
                                    MGLTimelineValue current_timeline,
                                    MGLUploadSlice *out_slice);
void mglMemoryPoolMarkEncodeRingFence(MGLMemoryPool *pool,
                                      MGLTimelineValue timeline_value);

/* Acquire a pooled buffer (Shared if `pin_shared || cpu_accessible`, else Private). */
bool mglMemoryPoolAcquireBuffer(MGLMemoryPool *pool,
                                uint64_t min_bytes,
                                bool pin_shared,
                                MGLTimelineValue completed_timeline,
                                MGLPoolBuffer *out_buf);

/* Return a pooled buffer for reuse once `retire_after` completes on the GPU. */
void mglMemoryPoolRecycleBuffer(MGLMemoryPool *pool,
                                const MGLPoolBuffer *buf,
                                MGLTimelineValue retire_after);

MGLMemoryPoolStats mglMemoryPoolGetStats(const MGLMemoryPool *pool);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_MEMORY_POOL_H */
