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
 * mgl_frame_activity.m
 * MGL
 *
 * Implementation of the Frame Activity Breadcrumb Subsystem.
 * See mgl_frame_activity.h for the API contract.
 *
 * Owns the 19 process-global atomic counters/snapshots used by the
 * black-screen / beachball watchdog.  The snapshot/reset helpers live in the
 * header (inline) so the swap path can read + clear the per-frame counters
 * without a function call.
 */

#include "mgl_frame_activity.h"
#include <stdbool.h>
#include <stdio.h>
#include "mgl_env_flags.h"
#include "mgl_metal_ref.h"
#include "mgl_render_api_v2.h"

#include <stdatomic.h>
#include <os/log.h>
#include <stdlib.h>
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

/* === os_signpost instrumentation === */

os_log_t mglSignpostLog = OS_LOG_DEFAULT;

/* _Atomic to prevent a data race when multiple threads hit the first
 * cold miss concurrently. */
static _Atomic int _signpostEnabledCache = -1;

int mglSignpostEnabled(void)
{
    int cached = atomic_load_explicit(&_signpostEnabledCache, memory_order_acquire);
    if (cached < 0) {
        const char *env = getenv("MGL_SIGNPOST");
        cached = (env && atoi(env) == 1) ? 1 : 0;
        atomic_store_explicit(&_signpostEnabledCache, cached, memory_order_release);
    }
    return cached;
}

/* === Last draw-call metadata === */

_Atomic uint64_t g_mglLastDrawArraysCall       = 0;
_Atomic double   g_mglLastDrawArraysSeconds    = 0.0;
_Atomic uint64_t g_mglLastDrawElementsCall     = 0;
_Atomic double   g_mglLastDrawElementsSeconds  = 0.0;
_Atomic GLuint   g_mglLastDrawArraysProgram    = 0;
_Atomic GLuint   g_mglLastDrawArraysMode       = 0;
_Atomic GLsizei  g_mglLastDrawArraysCount      = 0;
_Atomic GLuint   g_mglLastDrawElementsProgram  = 0;
_Atomic GLuint   g_mglLastDrawElementsMode     = 0;
_Atomic GLsizei  g_mglLastDrawElementsCount    = 0;

/* === Per-frame counters === */

_Atomic uint64_t g_mglDrawArraysSinceSwap          = 0;
_Atomic uint64_t g_mglDrawElementsSinceSwap        = 0;
_Atomic uint64_t g_mglDrawArrayVerticesSinceSwap   = 0;
_Atomic uint64_t g_mglDrawElementIndicesSinceSwap  = 0;
_Atomic uint64_t g_mglDrawArraysSkippedSinceSwap   = 0;
_Atomic uint64_t g_mglDrawElementsSkippedSinceSwap = 0;
_Atomic uint64_t g_mglProcessDrawCallsSinceSwap    = 0;

/* === Swap path metadata === */

_Atomic uint64_t g_mglSwapCallCount   = 0;
_Atomic double   g_mglLastSwapSeconds = 0.0;

/* === Performance counters === */

_Atomic uint64_t g_mglDrawDirectSinceSwap        = 0;
_Atomic uint64_t g_mglDrawMDISinceSwap           = 0;
_Atomic uint64_t g_mglDrawStreamMergedSinceSwap  = 0;
_Atomic uint64_t g_mglDrawSkippedSinceSwap       = 0;
_Atomic uint64_t g_mglBatchesDirectSinceSwap     = 0;
_Atomic uint64_t g_mglBatchesMDISinceSwap        = 0;
_Atomic uint64_t g_mglBatchesStreamMergedSinceSwap = 0;
_Atomic uint64_t g_mglPipelineCacheHitsSinceSwap    = 0;
_Atomic uint64_t g_mglPipelineCacheMissesSinceSwap  = 0;
_Atomic uint64_t g_mglPipelineCacheEvictionsSinceSwap = 0;
_Atomic uint64_t g_mglShaderCompilesSinceSwap      = 0;
_Atomic double   g_mglShaderCompileTimeSinceSwap   = 0.0;
_Atomic uint64_t g_mglSetVertexBufferCallsSinceSwap    = 0;
_Atomic uint64_t g_mglSetFragmentBufferCallsSinceSwap  = 0;
_Atomic uint64_t g_mglSetRenderPipelineStateCallsSinceSwap = 0;
_Atomic uint64_t g_mglSetVertexBufferSkipsSinceSwap    = 0;
_Atomic uint64_t g_mglSetFragmentBufferSkipsSinceSwap  = 0;
_Atomic uint64_t g_mglSetRenderPipelineStateSkipsSinceSwap = 0;
_Atomic uint64_t g_mglEncoderCreationsSinceSwap        = 0;
_Atomic uint64_t g_mglEncoderFBORotationsSinceSwap     = 0;
_Atomic uint64_t g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_COUNT] = {0};
_Atomic uint64_t g_mglEncoderFboRotDefaultSinceSwap    = 0;
_Atomic uint64_t g_mglEncoderFboRotNamedSinceSwap      = 0;
_Atomic uint64_t g_mglMergeRejectStateDiffersSinceSwap   = 0;
_Atomic uint64_t g_mglMergeRejectBufferHazardSinceSwap   = 0;
_Atomic uint64_t g_mglMergeRejectUnsafeBuiltinSinceSwap  = 0;
_Atomic uint64_t g_mglMergeRejectExcludedLayoutSinceSwap = 0;
_Atomic uint64_t g_mglMergeRejectAppendFailedSinceSwap   = 0;
_Atomic uint64_t g_mglMergeRejectDynamicCaptureSinceSwap = 0;
/* _Atomic uint64_t (nanoseconds) allows a lock-free fetch_add on all
 * platforms, unlike _Atomic double which falls back to a CAS loop. */
_Atomic uint64_t g_mglLockWaitTimeSinceSwap   = 0;
_Atomic uint64_t g_mglLockHoldTimeSinceSwap   = 0;

/* === CPU audit counters === */

_Atomic uint64_t g_mglDepthStencilStateCreatesSinceSwap   = 0;
_Atomic uint64_t g_mglDepthStencilStateSkipsSinceSwap     = 0;
_Atomic uint64_t g_mglSnapshotBytesAllocatedSinceSwap     = 0;
_Atomic uint64_t g_mglSnapshotAllocationCountSinceSwap    = 0;
_Atomic uint64_t g_mglSnapshotShareHitsSinceSwap          = 0;
_Atomic uint64_t g_mglHashRecomputeTextureSinceSwap       = 0;
_Atomic uint64_t g_mglHashRecomputeVertexSinceSwap        = 0;
_Atomic uint64_t g_mglHashRecomputeRenderSinceSwap        = 0;
_Atomic uint64_t g_mglHashRecomputeUniformSinceSwap       = 0;
_Atomic uint64_t g_mglBufferCowCountSinceSwap             = 0;
_Atomic uint64_t g_mglBufferCowBytesSinceSwap             = 0;
_Atomic uint64_t g_mglConvertCacheHitSinceSwap            = 0;
_Atomic uint64_t g_mglConvertCacheRewriteSinceSwap        = 0;
_Atomic uint64_t g_mglConvertCacheCreateSinceSwap         = 0;
_Atomic uint64_t g_mglConvertCacheFreelistHitSinceSwap    = 0;
_Atomic uint64_t g_mglElementScanCacheHitSinceSwap        = 0;
_Atomic uint64_t g_mglElementScanCacheCoverHitSinceSwap   = 0;
_Atomic uint64_t g_mglElementScanCacheMissSinceSwap       = 0;
_Atomic uint64_t g_mglReplayMemcpyCountSinceSwap          = 0;
_Atomic uint64_t g_mglReplayErrorRedirectsSinceSwap       = 0;
_Atomic uint64_t g_mglHazardActiveBindingsSinceSwap       = 0;
_Atomic uint64_t g_mglHazardRangeCountSinceSwap           = 0;
_Atomic uint64_t g_mglHazardOverflowFlushesSinceSwap      = 0;
_Atomic uint64_t g_mglPSODedupHitsSinceSwap               = 0;
_Atomic uint64_t g_mglPSODedupMissesSinceSwap             = 0;
_Atomic uint64_t g_mglFlushTotalSinceSwap                 = 0;
_Atomic uint64_t g_mglFlushReasonBindTextureSinceSwap     = 0;
_Atomic uint64_t g_mglFlushReasonBindBufferSinceSwap      = 0;
_Atomic uint64_t g_mglFlushReasonTexWriteSinceSwap        = 0;
_Atomic uint64_t g_mglFlushReasonBufferRangeSinceSwap     = 0;
_Atomic uint64_t g_mglFlushReasonActiveTexWarSinceSwap    = 0;
_Atomic uint64_t g_mglFlushReasonCapacitySinceSwap        = 0;
_Atomic uint64_t g_mglFlushReasonOtherSinceSwap           = 0;
_Atomic uint64_t g_mglSameKeyRestoreSkipsSinceSwap        = 0;
_Atomic uint64_t g_mglSameKeyOracleWouldSkipSinceSwap     = 0;
_Atomic uint64_t g_mglDirtyKeyDeltaNarrowSinceSwap        = 0;
_Atomic uint64_t g_mglBatchesReplayedSinceSwap            = 0;
_Atomic uint64_t g_mglSkipFailKeyDifferSinceSwap          = 0;
_Atomic uint64_t g_mglSkipFailBindInvalidSinceSwap        = 0;
_Atomic uint64_t g_mglSkipFailNoEncoderSinceSwap          = 0;
_Atomic uint64_t g_mglSkipFailPassMismatchSinceSwap       = 0;
_Atomic uint64_t g_mglDeltaDomainProgramSinceSwap         = 0;
_Atomic uint64_t g_mglDeltaDomainVAOSinceSwap             = 0;
_Atomic uint64_t g_mglDeltaDomainTextureSinceSwap         = 0;
_Atomic uint64_t g_mglDeltaDomainRenderStateSinceSwap     = 0;
_Atomic uint64_t g_mglDeltaDomainRenderStateUboOnlySinceSwap = 0;
_Atomic uint64_t g_mglStreamDemotedToDirectSinceSwap      = 0;
_Atomic uint64_t g_mglStreamMergePrepareCallsSinceSwap   = 0;
_Atomic uint64_t g_mglStreamMergePrepareOkSinceSwap      = 0;
_Atomic uint64_t g_mglStreamMergePrepareNegHitsSinceSwap = 0;
_Atomic uint64_t g_mglLoadActionLoadSinceSwap            = 0;
_Atomic uint64_t g_mglLoadActionClearSinceSwap           = 0;
_Atomic uint64_t g_mglLoadActionDontCareSinceSwap        = 0;
_Atomic uint64_t g_mglInvalidateFramebufferSinceSwap     = 0;
_Atomic uint64_t g_mglClearEncoderReuseSinceSwap         = 0;
_Atomic uint64_t g_mglClearEncoderFallbackSinceSwap      = 0;
_Atomic uint64_t g_mglClearFullCoverageDiscardSinceSwap  = 0;
_Atomic uint64_t g_mglSampledFallbackSinceSwap           = 0;
_Atomic uint64_t g_mglRenderTargetFallbackSinceSwap      = 0;
_Atomic uint64_t g_mglFallbackBindingBufferSinceSwap     = 0;
_Atomic uint64_t g_mglMdiFallbackSinceSwap               = 0;
_Atomic uint64_t g_mglSamplerFallbackSinceSwap           = 0;
_Atomic uint64_t g_mglFlushOpStreamOnlySinceSwap       = 0;
_Atomic uint64_t g_mglBatchOpsRecordedSinceSwap         = 0;
_Atomic uint64_t g_mglBatchOpsMismatchSinceSwap         = 0;
_Atomic uint64_t g_mglBatchOpsReplaySinceSwap          = 0;
_Atomic uint64_t g_mglBatchOpsReplayFallbackSinceSwap  = 0;
_Atomic uint64_t g_mglBatchOpStreamIssueSinceSwap      = 0;

void mglRecordBufferCowSnapshot(uint64_t bytes)
{
    if (!mglPerfSummaryEnabled()) return;
    atomic_fetch_add_explicit(&g_mglBufferCowCountSinceSwap, 1,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&g_mglBufferCowBytesSinceSwap, bytes,
                              memory_order_relaxed);
}

#include <mach/mach_time.h>
#include <os/lock.h>
#include <string.h>

/* ---- PERF7 keyed tallies ------------------------------------------------ */

#define MGL_TALLY_REJECT_SLOTS 48
#define MGL_TALLY_COW_SLOTS    96
typedef struct { const char *why; uint64_t n; } MGLRejectTally;
typedef struct {
    unsigned name; const char *site;
    uint64_t n, bytes;
    int64_t size; unsigned target, usage, storage_flags, access_flags, attr;
} MGLCowTally;
static os_unfair_lock s_tally_lock = OS_UNFAIR_LOCK_INIT;
static MGLRejectTally s_reject_tally[MGL_TALLY_REJECT_SLOTS];
static uint32_t s_reject_tally_count;
static MGLCowTally s_cow_tally[MGL_TALLY_COW_SLOTS];
static uint32_t s_cow_tally_count;
static uint64_t s_cow_tally_other_n, s_cow_tally_other_bytes;

void mglPerfTallyOpStreamReject(const char *why)
{
    if (!why || !mglPerfSummaryEnabled()) return;
    os_unfair_lock_lock(&s_tally_lock);
    uint32_t i = 0;
    for (; i < s_reject_tally_count; i++) {
        if (s_reject_tally[i].why == why ||
            strcmp(s_reject_tally[i].why, why) == 0) {
            s_reject_tally[i].n++;
            break;
        }
    }
    if (i == s_reject_tally_count && i < MGL_TALLY_REJECT_SLOTS) {
        s_reject_tally[i].why = why;
        s_reject_tally[i].n = 1;
        s_reject_tally_count++;
    }
    os_unfair_lock_unlock(&s_tally_lock);
}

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
    fprintf(out, "MGL PERF7: opStreamReject/%llu frames:",
            (unsigned long long)frames);
    /* Sort descending (tiny arrays: selection sort). */
    for (uint32_t a = 0; a < s_reject_tally_count; a++) {
        uint32_t best = a;
        for (uint32_t b = a + 1; b < s_reject_tally_count; b++) {
            if (s_reject_tally[b].n > s_reject_tally[best].n) best = b;
        }
        MGLRejectTally tmp = s_reject_tally[a];
        s_reject_tally[a] = s_reject_tally[best];
        s_reject_tally[best] = tmp;
        fprintf(out, " %s=%llu", s_reject_tally[a].why,
                (unsigned long long)s_reject_tally[a].n);
    }
    for (uint32_t a = 0; a < s_cow_tally_count; a++) {
        uint32_t best = a;
        for (uint32_t b = a + 1; b < s_cow_tally_count; b++) {
            if (s_cow_tally[b].bytes > s_cow_tally[best].bytes) best = b;
        }
        MGLCowTally tmp = s_cow_tally[a];
        s_cow_tally[a] = s_cow_tally[best];
        s_cow_tally[best] = tmp;
    }
    fprintf(out, " | cowTop:");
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
    s_reject_tally_count = 0;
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

    /* One concise line per frame */
    fprintf(mglPerfOutputStream(), "MGL PERF: frame=%.1fms | draws: dir=%llu mdi=%llu sm=%llu skip=%llu | "
          "batches: d=%llu m=%llu sm=%llu | pipe: hit=%llu miss=%llu evict=%llu | "
          "shaders: %llu/%.1fms | enc: vb=%llu(%llu skip) fb=%llu(%llu skip) ps=%llu(%llu skip) | "
          "encoder: new=%llu fboRot=%llu | "
          "merge rej: sd=%llu bh=%llu ub=%llu el=%llu af=%llu dc=%llu | "
          "lock: wait=%.1fms hold=%.1fms | "
          "ds: creates=%llu skips=%llu | "
          "snap: bytes=%llu allocs=%llu shared=%llu | "
          "bufCow: n=%llu bytes=%llu | cv: h=%llu rw=%llu new=%llu fl=%llu | "
          "replay: memcpy=%llu same_key_skip=%llu delta_narrow=%llu batches=%llu oracle=%llu | "
          "hazard: active=%llu ranges=%llu overflow=%llu | "
          "pso_dedup: hits=%llu misses=%llu",
          frame_interval_ms,
          c.draw_direct, c.draw_mdi, c.draw_stream_merged, c.draw_skipped,
          c.batches_direct, c.batches_mdi, c.batches_stream_merged,
          c.pipeline_cache_hits, c.pipeline_cache_misses, c.pipeline_cache_evictions,
          c.shader_compiles, c.shader_compile_time * 1000.0,
          c.set_vertex_buffer_calls, c.set_vertex_buffer_skips,
          c.set_fragment_buffer_calls, c.set_fragment_buffer_skips,
          c.set_render_pipeline_state_calls, c.set_render_pipeline_state_skips,
          c.encoder_creations, c.encoder_fbo_rotations,
          c.merge_reject_state_differs, c.merge_reject_buffer_hazard,
          c.merge_reject_unsafe_builtin, c.merge_reject_excluded_layout,
          c.merge_reject_append_failed, c.merge_reject_dynamic_capture,
          c.lock_wait_time * 1000.0, c.lock_hold_time * 1000.0,
          c.ds_state_creates, c.ds_state_skips,
          c.snapshot_bytes_allocated, c.snapshot_allocation_count,
          c.snapshot_share_hits,
          c.buffer_cow_count, c.buffer_cow_bytes,
          c.convert_cache_hit, c.convert_cache_rewrite,
          c.convert_cache_create, c.convert_cache_freelist_hit,
          c.replay_memcpy_count, c.same_key_restore_skips, c.dirty_key_delta_narrow,
          c.batches_replayed, c.same_key_oracle_would_skip,
          c.hazard_active_bindings, c.hazard_range_count, c.hazard_overflow_flushes,
          c.pso_dedup_hits, c.pso_dedup_misses);
    fprintf(mglPerfOutputStream(), "MGL PERF2: flush: total=%llu bindTex=%llu bindBuf=%llu texW=%llu bufR=%llu war=%llu cap=%llu other=%llu",
          c.flush_total, c.flush_bind_texture, c.flush_bind_buffer, c.flush_tex_write,
          c.flush_buffer_range, c.flush_active_tex_war, c.flush_capacity, c.flush_other);
    fprintf(mglPerfOutputStream(), "MGL PERF3: skip=%llu skipFail: keyDiffer=%llu bindInvalid=%llu noEncoder=%llu passMismatch=%llu | "
          "deltaNarrow=%llu batchesReplayed=%llu | "
          "deltaDomain: prog=%llu vao=%llu tex=%llu rs=%llu rsUboOnly=%llu | "
          "smPrep=%llu/%llu smNeg=%llu smDemote=%llu | elScan=%llu/%llu/%llu",
          c.same_key_restore_skips,
          c.skip_fail_key_differ, c.skip_fail_bind_invalid,
          c.skip_fail_no_encoder, c.skip_fail_pass_mismatch,
          c.dirty_key_delta_narrow, c.batches_replayed,
          c.delta_domain_program, c.delta_domain_vao,
          c.delta_domain_texture, c.delta_domain_render_state,
          c.delta_domain_render_state_ubo_only,
          c.stream_merge_prepare_ok, c.stream_merge_prepare_calls,
          c.stream_merge_prepare_neg_hits,
          c.stream_demoted_to_direct,
          c.element_scan_cache_hit, c.element_scan_cache_cover_hit,
          c.element_scan_cache_miss);
    fprintf(mglPerfOutputStream(), "MGL PERF4: encReason: fbo=%llu null=%llu clear=%llu draw=%llu vao=%llu rs=%llu cmd=%llu other=%llu | "
          "fboRotKind: def=%llu named=%llu",
          c.encoder_reason_fbo, c.encoder_reason_nil, c.encoder_reason_clear,
          c.encoder_reason_draw, c.encoder_reason_vao, c.encoder_reason_rs,
          c.encoder_reason_cmd, c.encoder_reason_other,
          c.encoder_fbo_rot_default, c.encoder_fbo_rot_named);
    fprintf(mglPerfOutputStream(), "MGL PERF5: metal alive(+created/-released): buf=+%llu/-%llu tex=+%llu/-%llu smp=+%llu/-%llu "
          "lib=+%llu/-%llu fn=+%llu/-%llu pso=+%llu/-%llu other=+%llu/-%llu | "
          "loadAct: Load=%llu Clear=%llu DontCare=%llu invFbo=%llu | "
          "clrEnc: reuse=%llu fall=%llu fullDisc=%llu",
          mglMetalGetCreated(MGLMetalKindBuffer), mglMetalGetReleased(MGLMetalKindBuffer),
          mglMetalGetCreated(MGLMetalKindTexture), mglMetalGetReleased(MGLMetalKindTexture),
          mglMetalGetCreated(MGLMetalKindSampler), mglMetalGetReleased(MGLMetalKindSampler),
          mglMetalGetCreated(MGLMetalKindLibrary), mglMetalGetReleased(MGLMetalKindLibrary),
          mglMetalGetCreated(MGLMetalKindFunction), mglMetalGetReleased(MGLMetalKindFunction),
          mglMetalGetCreated(MGLMetalKindPSO), mglMetalGetReleased(MGLMetalKindPSO),
          mglMetalGetCreated(MGLMetalKindOther), mglMetalGetReleased(MGLMetalKindOther),
          c.load_action_load, c.load_action_clear, c.load_action_dontcare,
          c.invalidate_framebuffer, c.clear_encoder_reuse,
          c.clear_encoder_fallback, c.clear_full_coverage_discard);
    fprintf(mglPerfOutputStream(), "MGL PERF6: fallback: sampled=%llu rt=%llu bindBuf=%llu mdi=%llu sampler=%llu | "
          "batch: opStreamFlush=%llu opStreamBatch=%llu | "
          "ops: recorded=%llu bad=%llu replay=%llu replayFallback=%llu",
          c.sampled_fallback, c.render_target_fallback,
          c.fallback_binding_buffer, c.mdi_fallback, c.sampler_fallback,
          c.flush_op_stream_only, c.batch_op_stream_issue,
          c.batch_ops_recorded, c.batch_ops_mismatch,
          c.batch_ops_replay, c.batch_ops_replay_fallback);
    {
        static MGLRenderV2PerfSnapshot s_prev_v2 = {0};
        static double s_prev_v2_time = 0.0;
        MGLRenderV2PerfSnapshot cur_v2 = {0};
        mglRenderV2GetPerfSnapshot(&cur_v2);
        const double now_s = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
        const uint64_t div = interval > 1 ? interval : 1;
        double avg_ms = 0.0;
        double avg_fps = 0.0;
        if (s_prev_v2_time > 0.0 && now_s > s_prev_v2_time) {
            avg_ms = ((now_s - s_prev_v2_time) * 1000.0) / (double)div;
            avg_fps = avg_ms > 0.0 ? (1000.0 / avg_ms) : 0.0;
        }
        s_prev_v2_time = now_s;
        const uint64_t d_gpu_us = cur_v2.gpu_time_us - s_prev_v2.gpu_time_us;
        const uint64_t d_gpu_cb = cur_v2.gpu_cb_count - s_prev_v2.gpu_cb_count;
        const double gpu_ms = d_gpu_cb > 0u
            ? ((double)d_gpu_us / 1000.0) / (double)div
            : 0.0;
        fprintf(mglPerfOutputStream(),
                "\nMGL PERF_V2(avg/%llu): avgMs=%.2f fps=%.1f gpuMs=%.2f passes=%.1f draws=%.1f mdi=%.1f blits=%.1f "
                "barriers=%.1f signals=%.1f commits=%.1f psoSkip=%llu\n",
                (unsigned long long)div,
                avg_ms,
                avg_fps,
                gpu_ms,
                (double)(cur_v2.passes_opened - s_prev_v2.passes_opened) / (double)div,
                (double)(cur_v2.draws_issued - s_prev_v2.draws_issued) / (double)div,
                (double)(cur_v2.multi_draw_batches - s_prev_v2.multi_draw_batches) / (double)div,
                (double)(cur_v2.blit_copies - s_prev_v2.blit_copies) / (double)div,
                (double)(cur_v2.barriers_emitted - s_prev_v2.barriers_emitted) / (double)div,
                (double)(cur_v2.timeline_signals - s_prev_v2.timeline_signals) / (double)div,
                (double)(cur_v2.commits - s_prev_v2.commits) / (double)div,
                (unsigned long long)(cur_v2.pso_skips - s_prev_v2.pso_skips));
        s_prev_v2 = cur_v2;
    }
    mglPrintPerfTallies(mglPerfOutputStream(), interval > 1 ? interval : 1);

    if (frame_interval_ms > 33.0) {
        fprintf(stderr, "MGL PERF SLOW FRAME: %.1fms — see counters above for breakdown", frame_interval_ms);
    }
}
