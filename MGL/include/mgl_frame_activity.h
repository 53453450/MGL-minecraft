/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

/*
 * mgl_frame_activity.h
 * MGL
 *
 * Frame Activity & Perf Summary Subsystem.
 */

#ifndef MGL_FRAME_ACTIVITY_H
#define MGL_FRAME_ACTIVITY_H

#include "glcorearb.h"

#include <stdint.h>

#ifdef __cplusplus
/* C++ TUs cannot use libc++ <stdatomic.h> + C11 atomic_* functions on
 * bare _Atomic-qualified globals (no overload matches _Atomic(T)*).
 * Use std::atomic<T> instead — ABI/layout-compatible with the
 * _Atomic-qualified definitions in the C TU that owns the globals. */
#include <atomic>
#define MGL_ATOMIC(T) std::atomic<T>
#else
#include <stdatomic.h>
#define MGL_ATOMIC(T) _Atomic T
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* === Swap path metadata === */

extern MGL_ATOMIC(uint64_t) g_mglSwapCallCount;
extern MGL_ATOMIC(double)   g_mglLastSwapSeconds;

/* === Performance counters (reset to 0 by swap path after snapshot) === */

extern MGL_ATOMIC(uint64_t) g_mglBufferCowCountSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglBufferCowBytesSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglConvertCacheHitSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglConvertCacheCreateSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglInvalidateFramebufferSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSampledFallbackSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFallbackBindingBufferSinceSwap;

int mglPerfSummaryEnabled(void);
uint64_t mglPerfSummaryInterval(void);
void mglRecordBufferCowSnapshot(uint64_t bytes);

/* Keyed buffer-COW tally (MGL_PERF_SUMMARY only), accumulated over one
 * summary interval. `site` must be a string literal. */
/* attr_bits: bit0 mapped, bit1 persistent-map, bit2 coherent-map,
 * bit3 plain_uniform_slot, bit4 gpu_write_target, bit5 transient. */
void mglPerfTallyBufferCow(unsigned name, const char *site, uint64_t bytes,
                           int64_t size, unsigned target, unsigned usage,
                           unsigned storage_flags, unsigned access_flags,
                           unsigned attr_bits);

#ifdef __cplusplus
#define MGL_FRAME_LOAD(var) ((var).load(std::memory_order_relaxed))
#define MGL_FRAME_STORE(var, value) ((var).store((value), std::memory_order_relaxed))
#define MGL_FRAME_ADD(var, value) ((void)(var).fetch_add((value), std::memory_order_relaxed))
#else
#define MGL_FRAME_LOAD(var) \
    atomic_load_explicit(&(var), memory_order_relaxed)
#define MGL_FRAME_STORE(var, value) \
    atomic_store_explicit(&(var), (value), memory_order_relaxed)
#define MGL_FRAME_ADD(var, value) \
    ((void)atomic_fetch_add_explicit(&(var), (value), memory_order_relaxed))
#endif
#define MGL_FRAME_INC(var) \
    MGL_FRAME_ADD((var), 1)
#define MGL_PERF_ADD(var, value) \
    do { if (mglPerfSummaryEnabled()) MGL_FRAME_ADD((var), (value)); } while (0)
#define MGL_PERF_INC(var) \
    MGL_PERF_ADD((var), 1)

/* === Perf summary snapshot === */

typedef struct MGLPerfCounters {
    uint64_t buffer_cow_count;
    uint64_t buffer_cow_bytes;
    uint64_t convert_cache_hit;
    uint64_t convert_cache_create;
    uint64_t invalidate_framebuffer;
    uint64_t sampled_fallback;
    uint64_t fallback_binding_buffer;
} MGLPerfCounters;

static inline MGLPerfCounters mglSnapshotPerfCounters(void)
{
    MGLPerfCounters c;
    c.buffer_cow_count        = MGL_FRAME_LOAD(g_mglBufferCowCountSinceSwap);
    c.buffer_cow_bytes        = MGL_FRAME_LOAD(g_mglBufferCowBytesSinceSwap);
    c.convert_cache_hit       = MGL_FRAME_LOAD(g_mglConvertCacheHitSinceSwap);
    c.convert_cache_create    = MGL_FRAME_LOAD(g_mglConvertCacheCreateSinceSwap);
    c.invalidate_framebuffer  = MGL_FRAME_LOAD(g_mglInvalidateFramebufferSinceSwap);
    c.sampled_fallback        = MGL_FRAME_LOAD(g_mglSampledFallbackSinceSwap);
    c.fallback_binding_buffer = MGL_FRAME_LOAD(g_mglFallbackBindingBufferSinceSwap);
    return c;
}

static inline void mglResetPerfCounters(void)
{
    MGL_FRAME_STORE(g_mglBufferCowCountSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBufferCowBytesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglConvertCacheHitSinceSwap, 0);
    MGL_FRAME_STORE(g_mglConvertCacheCreateSinceSwap, 0);
    MGL_FRAME_STORE(g_mglInvalidateFramebufferSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSampledFallbackSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFallbackBindingBufferSinceSwap, 0);
}

/* Print per-frame perf summary if MGL_PERF_SUMMARY=1. frame_interval_ms is
 * the CPU time between swaps. No-op when env-var is not set. */
void mglPrintPerfSummary(double frame_interval_ms);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRAME_ACTIVITY_H */
