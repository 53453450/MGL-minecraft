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
 * mgl_frame_activity.c
 * MGL
 *
 * Implementation of the Frame Activity & Perf Summary Subsystem.
 * See mgl_frame_activity.h for the API contract.
 */

#include "mgl_frame_activity.h"
#include <stdbool.h>
#include <stdio.h>
#include "mgl_env_flags.h"
#include "mgl_metal_ref.h"
#include "mgl_render_api_engine.h"

#include <mach/mach_time.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Env-var caches can be queried from render and shader-compile paths. */
static _Atomic int g_perf_summary_enabled = -1;
static _Atomic uint64_t g_perf_summary_interval = 0;
static const uint64_t kMGLDefaultPerfSummaryInterval = 60ull;
static const uint64_t kMGLMinSafePerfSummaryInterval = 30ull;

int mglPerfSummaryEnabled(void)
{
    int cached = atomic_load_explicit(&g_perf_summary_enabled, memory_order_acquire);
    if (cached < 0) {
        const char *env = getenv("MGL_PERF_SUMMARY");
        cached = (env && atoi(env) > 0) ? 1 : 0;
        atomic_store_explicit(&g_perf_summary_enabled, cached, memory_order_release);
    }
    return cached != 0;
}

uint64_t mglPerfSummaryInterval(void)
{
    uint64_t cached = atomic_load_explicit(&g_perf_summary_interval, memory_order_acquire);
    if (cached == 0) {
        const char *env = getenv("MGL_PERF_SUMMARY_EVERY");
        long parsed = env ? strtol(env, NULL, 10) : 0;
        cached = parsed > 0 ? (uint64_t)parsed : kMGLDefaultPerfSummaryInterval;
        if (cached < kMGLMinSafePerfSummaryInterval) {
            const char *unsafeEveryFrame = getenv("MGL_PERF_SUMMARY_UNSAFE_EVERY_FRAME");
            bool allowUnsafeEveryFrame =
                unsafeEveryFrame && atoi(unsafeEveryFrame) > 0;
            cached = allowUnsafeEveryFrame ? cached : kMGLMinSafePerfSummaryInterval;
        }
        atomic_store_explicit(&g_perf_summary_interval, cached, memory_order_release);
    }
    return cached;
}

/* === Swap path metadata === */

_Atomic uint64_t g_mglSwapCallCount   = 0;
_Atomic double   g_mglLastSwapSeconds = 0.0;

/* === Performance counters === */

_Atomic uint64_t g_mglBufferCowCountSinceSwap        = 0;
_Atomic uint64_t g_mglBufferCowBytesSinceSwap        = 0;
_Atomic uint64_t g_mglConvertCacheHitSinceSwap       = 0;
_Atomic uint64_t g_mglConvertCacheCreateSinceSwap    = 0;
_Atomic uint64_t g_mglInvalidateFramebufferSinceSwap = 0;
_Atomic uint64_t g_mglSampledFallbackSinceSwap       = 0;
_Atomic uint64_t g_mglFallbackBindingBufferSinceSwap = 0;

void mglRecordBufferCowSnapshot(uint64_t bytes)
{
    if (!mglPerfSummaryEnabled()) return;
    atomic_fetch_add_explicit(&g_mglBufferCowCountSinceSwap, 1,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&g_mglBufferCowBytesSinceSwap, bytes,
                              memory_order_relaxed);
}

/* ---- Keyed buffer-COW tally --------------------------------------------- */

#define MGL_TALLY_COW_SLOTS 96
typedef struct {
    unsigned name; const char *site;
    uint64_t n, bytes;
    int64_t size; unsigned target, usage, storage_flags, access_flags, attr;
} MGLCowTally;
static os_unfair_lock s_tally_lock = OS_UNFAIR_LOCK_INIT;
static MGLCowTally s_cow_tally[MGL_TALLY_COW_SLOTS];
static uint32_t s_cow_tally_count;
static uint64_t s_cow_tally_other_n, s_cow_tally_other_bytes;

void mglPerfTallyBufferCow(unsigned name, const char *site, uint64_t bytes,
                           int64_t size, unsigned target, unsigned usage,
                           unsigned storage_flags, unsigned access_flags,
                           unsigned attr_bits)
{
    if (!mglPerfSummaryEnabled()) return;
    if (!site) site = "?";
    os_unfair_lock_lock(&s_tally_lock);
    uint32_t i = 0;
    for (; i < s_cow_tally_count; i++) {
        if (s_cow_tally[i].name == name && s_cow_tally[i].site == site) {
            break;
        }
    }
    if (i == s_cow_tally_count) {
        if (i >= MGL_TALLY_COW_SLOTS) {
            s_cow_tally_other_n++;
            s_cow_tally_other_bytes += bytes;
            os_unfair_lock_unlock(&s_tally_lock);
            return;
        }
        memset(&s_cow_tally[i], 0, sizeof(s_cow_tally[i]));
        s_cow_tally[i].name = name;
        s_cow_tally[i].site = site;
        s_cow_tally_count++;
    }
    MGLCowTally *t = &s_cow_tally[i];
    t->n++;
    t->bytes += bytes;
    t->size = size;
    t->target = target;
    t->usage = usage;
    t->storage_flags = storage_flags;
    t->access_flags = access_flags;
    t->attr = attr_bits;
    os_unfair_lock_unlock(&s_tally_lock);
}

static void mglPrintPerfTallies(FILE *out, uint64_t frames)
{
    os_unfair_lock_lock(&s_tally_lock);
    if (frames == 0) frames = 1;
    for (uint32_t a = 0; a < s_cow_tally_count; a++) {
        uint32_t best = a;
        for (uint32_t b = a + 1; b < s_cow_tally_count; b++) {
            if (s_cow_tally[b].bytes > s_cow_tally[best].bytes) best = b;
        }
        MGLCowTally tmp = s_cow_tally[a];
        s_cow_tally[a] = s_cow_tally[best];
        s_cow_tally[best] = tmp;
    }
    fprintf(out, "MGL PERF_COW/%llu frames: cowTop:", (unsigned long long)frames);
    for (uint32_t a = 0; a < s_cow_tally_count && a < 10; a++) {
        const MGLCowTally *t = &s_cow_tally[a];
        fprintf(out, " [buf=%u %s n=%llu bytes=%llu size=%lld tgt=0x%x "
                     "usage=0x%x sf=0x%x af=0x%x attr=0x%x]",
                t->name, t->site, (unsigned long long)t->n,
                (unsigned long long)t->bytes, (long long)t->size, t->target,
                t->usage, t->storage_flags, t->access_flags, t->attr);
    }
    fprintf(out, " other: n=%llu bytes=%llu\n",
            (unsigned long long)s_cow_tally_other_n,
            (unsigned long long)s_cow_tally_other_bytes);
    s_cow_tally_count = 0;
    s_cow_tally_other_n = 0;
    s_cow_tally_other_bytes = 0;
    os_unfair_lock_unlock(&s_tally_lock);
}

static FILE *mglPerfOutputStream(void)
{
    static FILE *s_out = NULL;
    static int s_tried = 0;
    if (!s_tried) {
        s_tried = 1;
        const char *path = mglEnvFlagValue(MGL_ENV_PERF_FILE);
        if (path && path[0]) {
            s_out = fopen(path, "a");
            /* The file sink is block-buffered; the summaries must land
             * while the process keeps running. */
            if (s_out) {
                setvbuf(s_out, NULL, _IOLBF, 0);
            }
        }
    }
    return s_out ? s_out : stderr;
}

void mglPrintPerfSummary(double frame_interval_ms)
{
    if (!mglPerfSummaryEnabled()) return;
    static _Atomic uint64_t s_perf_summary_print_count = 0;
    uint64_t hit = atomic_fetch_add_explicit(&s_perf_summary_print_count, 1, memory_order_relaxed) + 1;
    uint64_t interval = mglPerfSummaryInterval();
    if (interval > 1 && (hit % interval) != 0) {
        return;
    }

    MGLPerfCounters c = mglSnapshotPerfCounters();

    fprintf(mglPerfOutputStream(),
            "MGL PERF: frame=%.1fms | bufCow: n=%llu bytes=%llu | cv: h=%llu new=%llu | "
            "invFbo=%llu | fallback: sampled=%llu bindBuf=%llu\n"
            "MGL PERF_METAL: alive(+created/-released): buf=+%llu/-%llu tex=+%llu/-%llu "
            "smp=+%llu/-%llu lib=+%llu/-%llu fn=+%llu/-%llu pso=+%llu/-%llu other=+%llu/-%llu\n",
            frame_interval_ms,
            c.buffer_cow_count, c.buffer_cow_bytes,
            c.convert_cache_hit, c.convert_cache_create,
            c.invalidate_framebuffer,
            c.sampled_fallback, c.fallback_binding_buffer,
            mglMetalGetCreated(MGLMetalKindBuffer), mglMetalGetReleased(MGLMetalKindBuffer),
            mglMetalGetCreated(MGLMetalKindTexture), mglMetalGetReleased(MGLMetalKindTexture),
            mglMetalGetCreated(MGLMetalKindSampler), mglMetalGetReleased(MGLMetalKindSampler),
            mglMetalGetCreated(MGLMetalKindLibrary), mglMetalGetReleased(MGLMetalKindLibrary),
            mglMetalGetCreated(MGLMetalKindFunction), mglMetalGetReleased(MGLMetalKindFunction),
            mglMetalGetCreated(MGLMetalKindPSO), mglMetalGetReleased(MGLMetalKindPSO),
            mglMetalGetCreated(MGLMetalKindOther), mglMetalGetReleased(MGLMetalKindOther));
    {
        static MGLRenderPerfSnapshot s_prev_perf = {0};
        static double s_prev_perf_time = 0.0;
        MGLRenderPerfSnapshot cur_perf = {0};
        mglRenderGetPerfSnapshot(&cur_perf);
        const double now_s = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
        const uint64_t div = interval > 1 ? interval : 1;
        double avg_ms = 0.0;
        double avg_fps = 0.0;
        if (s_prev_perf_time > 0.0 && now_s > s_prev_perf_time) {
            avg_ms = ((now_s - s_prev_perf_time) * 1000.0) / (double)div;
            avg_fps = avg_ms > 0.0 ? (1000.0 / avg_ms) : 0.0;
        }
        s_prev_perf_time = now_s;
        const uint64_t d_gpu_us = cur_perf.gpu_time_us - s_prev_perf.gpu_time_us;
        const uint64_t d_gpu_cb = cur_perf.gpu_cb_count - s_prev_perf.gpu_cb_count;
        const double gpu_ms = d_gpu_cb > 0u
            ? ((double)d_gpu_us / 1000.0) / (double)div
            : 0.0;
        fprintf(mglPerfOutputStream(),
                "MGL PERF(avg/%llu): avgMs=%.2f fps=%.1f gpuMs=%.2f passes=%.1f draws=%.1f mdi=%.1f blits=%.1f "
                "umaBuf=%.1f blitBuf=%.1f barriers=%.1f signals=%.1f commits=%.1f psoSkip=%llu\n",
                (unsigned long long)div,
                avg_ms,
                avg_fps,
                gpu_ms,
                (double)(cur_perf.passes_opened - s_prev_perf.passes_opened) / (double)div,
                (double)(cur_perf.draws_issued - s_prev_perf.draws_issued) / (double)div,
                (double)(cur_perf.multi_draw_batches - s_prev_perf.multi_draw_batches) / (double)div,
                (double)(cur_perf.blit_copies - s_prev_perf.blit_copies) / (double)div,
                (double)(cur_perf.uma_cpu_buffer_copies - s_prev_perf.uma_cpu_buffer_copies) / (double)div,
                (double)(cur_perf.blit_buffer_copies - s_prev_perf.blit_buffer_copies) / (double)div,
                (double)(cur_perf.barriers_emitted - s_prev_perf.barriers_emitted) / (double)div,
                (double)(cur_perf.timeline_signals - s_prev_perf.timeline_signals) / (double)div,
                (double)(cur_perf.commits - s_prev_perf.commits) / (double)div,
                (unsigned long long)(cur_perf.pso_skips - s_prev_perf.pso_skips));
        s_prev_perf = cur_perf;
    }
    mglPrintPerfTallies(mglPerfOutputStream(), interval > 1 ? interval : 1);

    if (frame_interval_ms > 33.0) {
        fprintf(stderr, "MGL PERF SLOW FRAME: %.1fms — see counters above for breakdown\n", frame_interval_ms);
    }
}
