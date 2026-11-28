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
 * Frame Activity Breadcrumb Subsystem.
 *
 * Cross-stage counters and "last draw" snapshots used for black-screen /
 * beachball diagnostics.  A watchdog in the draw path compares the current
 * swap-call index against these counters to detect stalled render loops; the
 * swap path snapshots + resets the per-frame counters and logs the last
 * draw-call metadata when a frame produced no work.
 *
 * All 19 globals are `_Atomic` because they are read from background
 * watchdog threads and written from the render thread.  They are exposed as
 * `extern` (not wrapped in getters) so hot-path write sites in MGLRenderer.m
 * incur no function-call overhead — the values are updated on every draw
 * call, dozens of times per frame.
 *
 * Dependencies: glcorearb.h (GLuint / GLsizei) + stdint.h (uint64_t) +
 * stdatomic.h (_Atomic).
 */

#ifndef MGL_FRAME_ACTIVITY_H
#define MGL_FRAME_ACTIVITY_H

#include "glcorearb.h"

#include <stdint.h>

#ifdef __cplusplus
/* C++ TUs cannot use libc++ <stdatomic.h> + C11 atomic_* functions on
 * bare _Atomic-qualified globals (no overload matches _Atomic(T)*).
 * Use std::atomic<T> instead — ABI/layout-compatible with the
 * _Atomic-qualified definitions in the C/ObjC TU that owns the
 * globals (same mapping libc++ <stdatomic.h> applies on C++23). */
#include <atomic>
#define MGL_ATOMIC(T) std::atomic<T>
#else
#include <stdatomic.h>
#define MGL_ATOMIC(T) _Atomic T
#endif

#include <os/signpost.h>

#ifdef __cplusplus
extern "C" {
#endif

/* === Last draw-call metadata (written by draw path, read by swap path) === */

extern MGL_ATOMIC(uint64_t) g_mglLastDrawArraysCall;
extern MGL_ATOMIC(double)   g_mglLastDrawArraysSeconds;
extern MGL_ATOMIC(uint64_t) g_mglLastDrawElementsCall;
extern MGL_ATOMIC(double)   g_mglLastDrawElementsSeconds;
extern MGL_ATOMIC(GLuint)   g_mglLastDrawArraysProgram;
extern MGL_ATOMIC(GLuint)   g_mglLastDrawArraysMode;
extern MGL_ATOMIC(GLsizei)  g_mglLastDrawArraysCount;
extern MGL_ATOMIC(GLuint)   g_mglLastDrawElementsProgram;
extern MGL_ATOMIC(GLuint)   g_mglLastDrawElementsMode;
extern MGL_ATOMIC(GLsizei)  g_mglLastDrawElementsCount;

/* === Per-frame counters (reset to 0 by swap path after snapshot) === */

extern MGL_ATOMIC(uint64_t) g_mglDrawArraysSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDrawElementsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDrawArrayVerticesSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDrawElementIndicesSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDrawArraysSkippedSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDrawElementsSkippedSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglProcessDrawCallsSinceSwap;

/* === Swap path metadata === */

extern MGL_ATOMIC(uint64_t) g_mglSwapCallCount;
extern MGL_ATOMIC(double)   g_mglLastSwapSeconds;

/* === Performance counters (reset to 0 by swap path after snapshot) ===
 *
 * Counters for MGL_PERF_SUMMARY.  All use _Atomic + memory_order_relaxed
 * for consistency with the watchdog counters above.  Single-threaded
 * assumption: these are written from the render thread only. */

/* Draw path classification */
extern MGL_ATOMIC(uint64_t) g_mglDrawDirectSinceSwap;        /* direct (per-cmd) draws */
extern MGL_ATOMIC(uint64_t) g_mglDrawMDISinceSwap;           /* MDI batch draws */
extern MGL_ATOMIC(uint64_t) g_mglDrawStreamMergedSinceSwap;  /* stream-merged draws */
extern MGL_ATOMIC(uint64_t) g_mglDrawSkippedSinceSwap;       /* skipped (no-op) draws */

/* Batch counts */
extern MGL_ATOMIC(uint64_t) g_mglBatchesDirectSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglBatchesMDISinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglBatchesStreamMergedSinceSwap;

/* Pipeline cache */
extern MGL_ATOMIC(uint64_t) g_mglPipelineCacheHitsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglPipelineCacheMissesSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglPipelineCacheEvictionsSinceSwap;

/* Shader compile */
extern MGL_ATOMIC(uint64_t) g_mglShaderCompilesSinceSwap;
extern MGL_ATOMIC(double)   g_mglShaderCompileTimeSinceSwap;  /* seconds */

/* Encoder state calls (total setXxx calls issued) */
extern MGL_ATOMIC(uint64_t) g_mglSetVertexBufferCallsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSetFragmentBufferCallsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSetRenderPipelineStateCallsSinceSwap;

/* Encoder state skips (setXxx calls avoided by dedup) */
extern MGL_ATOMIC(uint64_t) g_mglSetVertexBufferSkipsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSetFragmentBufferSkipsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSetRenderPipelineStateSkipsSinceSwap;

/* Render encoder lifecycle (RenderPass Manager) */
extern MGL_ATOMIC(uint64_t) g_mglEncoderCreationsSinceSwap;   /* newRenderEncoderLocked calls */
extern MGL_ATOMIC(uint64_t) g_mglEncoderFBORotationsSinceSwap; /* FBO-change driven rotations */

/* Why newRenderEncoderLocked ran. Sum of reasons == encoder_creations.
 * fboRot is a subset of reason_fbo (rotate path); reason_fbo may also
 * include other FBO-driven rebuilds that call newRenderEncoder directly. */
typedef enum MGLEncoderCreateReason {
    MGL_ENC_REASON_FBO = 0,       /* rotateRenderEncoder / FBO mismatch rebuild */
    MGL_ENC_REASON_NIL,           /* processGLState null-encoder recovery */
    MGL_ENC_REASON_CLEAR,         /* clear / no-VAO dirty-state path */
    MGL_ENC_REASON_DRAW,          /* draw-time missing-encoder recovery */
    MGL_ENC_REASON_VAO,           /* DIRTY_VAO with a null encoder */
    MGL_ENC_REASON_RS,            /* DIRTY_RENDER_STATE with a null encoder */
    MGL_ENC_REASON_CMD,           /* newCommandBufferAndRenderEncoder */
    MGL_ENC_REASON_OTHER,
    MGL_ENC_REASON_COUNT
} MGLEncoderCreateReason;

extern MGL_ATOMIC(uint64_t) g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_COUNT];
/* FBO rotate attachment identity (subset of fboRot). */
extern MGL_ATOMIC(uint64_t) g_mglEncoderFboRotDefaultSinceSwap; /* draw FBO name == 0 */
extern MGL_ATOMIC(uint64_t) g_mglEncoderFboRotNamedSinceSwap;   /* draw FBO name != 0 */

/* Batch merge rejection reasons */
extern MGL_ATOMIC(uint64_t) g_mglMergeRejectStateDiffersSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglMergeRejectBufferHazardSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglMergeRejectUnsafeBuiltinSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglMergeRejectExcludedLayoutSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglMergeRejectAppendFailedSinceSwap;
/* BindNoFlush path: IgnoringDynamicBindings matched but capture failed. */
extern MGL_ATOMIC(uint64_t) g_mglMergeRejectDynamicCaptureSinceSwap;

/* Lock timing (seconds) */
/* Stored as _Atomic uint64_t nanoseconds (lock-free on all platforms)
 * instead of _Atomic double (non-lock-free CAS loop).  Snapshot converts
 * to double seconds for display. */
extern MGL_ATOMIC(uint64_t) g_mglLockWaitTimeSinceSwap;   /* ns waiting to acquire lock */
extern MGL_ATOMIC(uint64_t) g_mglLockHoldTimeSinceSwap;   /* ns holding lock */

/* Depth/stencil state */
extern MGL_ATOMIC(uint64_t) g_mglDepthStencilStateCreatesSinceSwap;  /* newDepthStencilStateWithDescriptor: calls */
extern MGL_ATOMIC(uint64_t) g_mglDepthStencilStateSkipsSinceSwap;    /* setDepthStencilState: skipped by dedup */

/* Snapshot allocation */
extern MGL_ATOMIC(uint64_t) g_mglSnapshotBytesAllocatedSinceSwap;    /* bytes written per state+vao snapshot (hot copy), the snapshot-cost metric */
extern MGL_ATOMIC(uint64_t) g_mglSnapshotAllocationCountSinceSwap;   /* snapshot malloc count */
extern MGL_ATOMIC(uint64_t) g_mglSnapshotShareHitsSinceSwap;         /* batches that reused an equal-key snapshot instead of capturing (M2) */

/* Dirty-hash recompute counts (STATE_DATAFLOW T13-6) */
extern MGL_ATOMIC(uint64_t) g_mglHashRecomputeTextureSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglHashRecomputeVertexSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglHashRecomputeRenderSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglHashRecomputeUniformSinceSwap;

/* Buffer copy-on-write (MTLBuffer reallocation on dirty Shared uploads) */
extern MGL_ATOMIC(uint64_t) g_mglBufferCowCountSinceSwap;            /* newBufferWithLength snapshots */
extern MGL_ATOMIC(uint64_t) g_mglBufferCowBytesSinceSwap;            /* bytes of those new MTLBuffers */
/* Converted-VBO cache (integer/normalized attrib expand): hash hit, idle-slot
 * Shared memcpy rewrite, Metal newBuffer, freelist recycle of completed bufs. */
extern MGL_ATOMIC(uint64_t) g_mglConvertCacheHitSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglConvertCacheRewriteSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglConvertCacheCreateSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglConvertCacheFreelistHitSinceSwap;
/* Element-index min/max scan cache (hazard + stream-merge). */
extern MGL_ATOMIC(uint64_t) g_mglElementScanCacheHitSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglElementScanCacheCoverHitSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglElementScanCacheMissSinceSwap;

/* State replay */
extern MGL_ATOMIC(uint64_t) g_mglReplayMemcpyCountSinceSwap;         /* hot-state restore bytes (T11-2) */
/* T0-3 / G7: error_func entered while active_state is the replay workspace
 * (write redirected to live; counts latent workspace sinks). */
extern MGL_ATOMIC(uint64_t) g_mglReplayErrorRedirectsSinceSwap;

/* Hazard tracking */
extern MGL_ATOMIC(uint64_t) g_mglHazardActiveBindingsSinceSwap;      /* sampled active base-buffer binding count per draw */
extern MGL_ATOMIC(uint64_t) g_mglHazardRangeCountSinceSwap;          /* sampled buffer_read_range_count per draw */
extern MGL_ATOMIC(uint64_t) g_mglHazardOverflowFlushesSinceSwap;     /* overflow-triggered full flushes */

/* PSO dedup */
extern MGL_ATOMIC(uint64_t) g_mglPSODedupHitsSinceSwap;              /* PSO dedup fast path hits */
extern MGL_ATOMIC(uint64_t) g_mglPSODedupMissesSinceSwap;            /* PSO dedup fast path misses */

/* Flush reasons + same-key restore instrumentation (100ms encoder kill path) */
extern MGL_ATOMIC(uint64_t) g_mglFlushTotalSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushReasonBindTextureSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushReasonBindBufferSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushReasonTexWriteSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushReasonBufferRangeSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushReasonActiveTexWarSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushReasonCapacitySinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushReasonOtherSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSameKeyRestoreSkipsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSameKeyOracleWouldSkipSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDirtyKeyDeltaNarrowSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglBatchesReplayedSinceSwap;
/* Same-key-skip failure attribution: which condition broke first, blocking
 * the bind-cache reuse.  Only counted when lastKeyValid && lastExecuteOk (a
 * skip was otherwise possible). */
extern MGL_ATOMIC(uint64_t) g_mglSkipFailKeyDifferSinceSwap;     /* state keys not equal */
extern MGL_ATOMIC(uint64_t) g_mglSkipFailBindInvalidSinceSwap;   /* lastBoundValid == false */
extern MGL_ATOMIC(uint64_t) g_mglSkipFailNoEncoderSinceSwap;     /* currentRenderEncoder == null */
extern MGL_ATOMIC(uint64_t) g_mglSkipFailPassMismatchSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDeltaDomainProgramSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDeltaDomainVAOSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDeltaDomainTextureSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglDeltaDomainRenderStateSinceSwap;  /* render pass != current FBO */
/* rs-domain delta where the difference vanishes after XOR-ing out
 * uniform_buffer_hash and all other rs sub-fields match: pure per-draw UBO
 * offset noise (MC 1.21.11 dynamic transforms), not real render-state churn. */
extern MGL_ATOMIC(uint64_t) g_mglDeltaDomainRenderStateUboOnlySinceSwap;
/* Stream-merge candidates demoted to direct draws because their key differs
 * from the last batch only by uniform-range identity — the tolerant merge
 * path can absorb them, a stream batch cannot. */
extern MGL_ATOMIC(uint64_t) g_mglStreamDemotedToDirectSinceSwap;
/* F1 audit: PrepareStreamMergeCandidate call/ok; demote rate = demoted /
 * prepare_ok.  Neg hits skip Prepare after a sticky structural reject. */
extern MGL_ATOMIC(uint64_t) g_mglStreamMergePrepareCallsSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglStreamMergePrepareOkSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglStreamMergePrepareNegHitsSinceSwap;
/* Render-pass attachment load actions chosen in
 * mglRenderPassConfigureUserFBOLoadStoreActions. */
extern MGL_ATOMIC(uint64_t) g_mglLoadActionLoadSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglLoadActionClearSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglLoadActionDontCareSinceSwap;
/* glInvalidateFramebuffer* calls that passed validation (per swap window). */
extern MGL_ATOMIC(uint64_t) g_mglInvalidateFramebufferSinceSwap;
/* Scissored/masked clear encoder reuse vs dedicated-encoder fallback. */
extern MGL_ATOMIC(uint64_t) g_mglClearEncoderReuseSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglClearEncoderFallbackSinceSwap;
/* Full-coverage scissored clears eligible for a color Store/Load discard. */
extern MGL_ATOMIC(uint64_t) g_mglClearFullCoverageDiscardSinceSwap;
/* Fallback-path hits per swap window: which degradations actually run.
 * Long-term-zero counters are the evidence for deleting a fallback. */
extern MGL_ATOMIC(uint64_t) g_mglSampledFallbackSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglRenderTargetFallbackSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFallbackBindingBufferSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglMdiFallbackSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglSamplerFallbackSinceSwap;
/* P1 staging: per-swap batch classification (simple vs legacy) and how many
 * flushes were entirely simple. */
extern MGL_ATOMIC(uint64_t) g_mglFlushSimpleBatchesSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushLegacyBatchesSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglFlushAllSimpleSinceSwap;
/* P1: flushes that skipped the replay workspace entirely (all-simple
 * batches + consume-side preflight passed). */
extern MGL_ATOMIC(uint64_t) g_mglFlushWorkspaceFreeSinceSwap;
/* P2 staging: batches that recorded an op stream, and self-check failures
 * (must stay zero). */
extern MGL_ATOMIC(uint64_t) g_mglBatchOpsRecordedSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglBatchOpsMismatchSinceSwap;
/* P1: direct-issue batches replayed from the op stream vs fell back to
 * the legacy per-command issue. */
extern MGL_ATOMIC(uint64_t) g_mglBatchOpsReplaySinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglBatchOpsReplayFallbackSinceSwap;
/* Batches issued through the workspace-free issue helper — covers the
 * all-ws-free flush, the hybrid per-batch path and the pass-rotation
 * tier, so hybrid engagement is visible even when no flush is
 * all-simple (wsFree= only counts whole-flush workspace skips). */
extern MGL_ATOMIC(uint64_t) g_mglBatchWsFreeIssueSinceSwap;
/* Shadow plan: batches planned, path predictions that disagree with the
 * real scheduler, and planner/executor failures. */
extern MGL_ATOMIC(uint64_t) g_mglShadowPlanBatchesSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglShadowPathMismatchSinceSwap;
extern MGL_ATOMIC(uint64_t) g_mglShadowPlanFailSinceSwap;

int mglPerfSummaryEnabled(void);
uint64_t mglPerfSummaryInterval(void);
void mglRecordBufferCowSnapshot(uint64_t bytes);

/* === os_signpost instrumentation (gated by MGL_SIGNPOST=1 env var) ===
 *
 * When MGL_SIGNPOST=1 is set, interval signposts are emitted to the default
 * os_log handle for visualization in Instruments.  When unset, the
 * mglSignpostEnabled() check in each macro evaluates to false and the branch
 * predictor learns to skip it, so per-call overhead is ~1 cycle.  The cache
 * is queried once and cached for the process lifetime.
 *
 * os_signpost_interval_begin/end are safe to call from any thread. */

extern os_log_t mglSignpostLog;

/* Returns 1 if MGL_SIGNPOST=1 is set, 0 otherwise.  Cached after first call. */
int mglSignpostEnabled(void);

/* Signpost interval macros.  These use a bare `if` (no braces), so they MUST
 * be used as standalone statements — never inside other expressions, and
 * never as the body of an if/else/for/while without enclosing braces.  When
 * MGL_SIGNPOST is not set the check evaluates to false and the os_signpost
 * call is skipped entirely. */
#define MGL_SIGNPOST_BEGIN(name) \
    if (mglSignpostEnabled()) os_signpost_interval_begin(mglSignpostLog, OS_SIGNPOST_ID_EXCLUSIVE, #name)

#define MGL_SIGNPOST_END(name) \
    if (mglSignpostEnabled()) os_signpost_interval_end(mglSignpostLog, OS_SIGNPOST_ID_EXCLUSIVE, #name)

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

/* === Snapshot / reset helpers (inline — called once per swap) ===
 *
 * Snapshot reads the 7 per-frame counters into a struct; reset zeroes them.
 * Kept inline so the swap path can avoid a function call on the hot frame
 * boundary. */

typedef struct MGLSwapDrawCounters {
    uint64_t draw_arrays;
    uint64_t draw_elements;
    uint64_t array_vertices;
    uint64_t element_indices;
    uint64_t draw_arrays_skipped;
    uint64_t draw_elements_skipped;
    uint64_t process_draw_calls;
} MGLSwapDrawCounters;

/* NOTE: each individual read below is atomic (memory_order_relaxed), but the
 * multi-counter snapshot is NOT a consistent point-in-time view — the render
 * thread may update counters between individual loads.  This is acceptable
 * for statistics/watchdog purposes where approximate values are sufficient. */
static inline MGLSwapDrawCounters mglSnapshotSwapDrawCounters(void)
{
    MGLSwapDrawCounters counters;
    counters.draw_arrays            = MGL_FRAME_LOAD(g_mglDrawArraysSinceSwap);
    counters.draw_elements          = MGL_FRAME_LOAD(g_mglDrawElementsSinceSwap);
    counters.array_vertices         = MGL_FRAME_LOAD(g_mglDrawArrayVerticesSinceSwap);
    counters.element_indices        = MGL_FRAME_LOAD(g_mglDrawElementIndicesSinceSwap);
    counters.draw_arrays_skipped    = MGL_FRAME_LOAD(g_mglDrawArraysSkippedSinceSwap);
    counters.draw_elements_skipped  = MGL_FRAME_LOAD(g_mglDrawElementsSkippedSinceSwap);
    counters.process_draw_calls     = MGL_FRAME_LOAD(g_mglProcessDrawCallsSinceSwap);
    return counters;
}

static inline void mglResetSwapDrawCounters(void)
{
    MGL_FRAME_STORE(g_mglDrawArraysSinceSwap,          0);
    MGL_FRAME_STORE(g_mglDrawElementsSinceSwap,        0);
    MGL_FRAME_STORE(g_mglDrawArrayVerticesSinceSwap,   0);
    MGL_FRAME_STORE(g_mglDrawElementIndicesSinceSwap,  0);
    MGL_FRAME_STORE(g_mglDrawArraysSkippedSinceSwap,   0);
    MGL_FRAME_STORE(g_mglDrawElementsSkippedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglProcessDrawCallsSinceSwap,    0);
}

/* === Perf summary snapshot === */

typedef struct MGLPerfCounters {
    /* Draw path */
    uint64_t draw_direct;
    uint64_t draw_mdi;
    uint64_t draw_stream_merged;
    uint64_t draw_skipped;
    /* Batches */
    uint64_t batches_direct;
    uint64_t batches_mdi;
    uint64_t batches_stream_merged;
    /* Pipeline cache */
    uint64_t pipeline_cache_hits;
    uint64_t pipeline_cache_misses;
    uint64_t pipeline_cache_evictions;
    /* Shader compile */
    uint64_t shader_compiles;
    double   shader_compile_time;
    /* Encoder state calls */
    uint64_t set_vertex_buffer_calls;
    uint64_t set_fragment_buffer_calls;
    uint64_t set_render_pipeline_state_calls;
    /* Encoder state skips */
    uint64_t set_vertex_buffer_skips;
    uint64_t set_fragment_buffer_skips;
    uint64_t set_render_pipeline_state_skips;
    /* Render encoder lifecycle */
    uint64_t encoder_creations;
    uint64_t encoder_fbo_rotations;
    uint64_t encoder_reason_fbo;
    uint64_t encoder_reason_nil;
    uint64_t encoder_reason_clear;
    uint64_t encoder_reason_draw;
    uint64_t encoder_reason_vao;
    uint64_t encoder_reason_rs;
    uint64_t encoder_reason_cmd;
    uint64_t encoder_reason_other;
    uint64_t encoder_fbo_rot_default;
    uint64_t encoder_fbo_rot_named;
    /* Merge rejections */
    uint64_t merge_reject_state_differs;
    uint64_t merge_reject_buffer_hazard;
    uint64_t merge_reject_unsafe_builtin;
    uint64_t merge_reject_excluded_layout;
    uint64_t merge_reject_append_failed;
    uint64_t merge_reject_dynamic_capture;
    /* Lock timing */
    double   lock_wait_time;
    double   lock_hold_time;
    /* Depth/stencil state */
    uint64_t ds_state_creates;
    uint64_t ds_state_skips;
    /* Snapshot allocation */
    uint64_t snapshot_bytes_allocated;
    uint64_t snapshot_allocation_count;
    uint64_t snapshot_share_hits;
    /* Buffer copy-on-write */
    uint64_t buffer_cow_count;
    uint64_t buffer_cow_bytes;
    uint64_t convert_cache_hit;
    uint64_t convert_cache_rewrite;
    uint64_t convert_cache_create;
    uint64_t convert_cache_freelist_hit;
    uint64_t element_scan_cache_hit;
    uint64_t element_scan_cache_cover_hit;
    uint64_t element_scan_cache_miss;
    /* State replay */
    uint64_t replay_memcpy_count;
    /* Hazard tracking */
    uint64_t hazard_active_bindings;
    uint64_t hazard_range_count;
    uint64_t hazard_overflow_flushes;
    /* PSO dedup */
    uint64_t pso_dedup_hits;
    uint64_t pso_dedup_misses;
    /* Flush reasons + same-key restore */
    uint64_t flush_total;
    uint64_t flush_bind_texture;
    uint64_t flush_bind_buffer;
    uint64_t flush_tex_write;
    uint64_t flush_buffer_range;
    uint64_t flush_active_tex_war;
    uint64_t flush_capacity;
    uint64_t flush_other;
    uint64_t same_key_restore_skips;
    uint64_t same_key_oracle_would_skip;
    uint64_t dirty_key_delta_narrow;
    uint64_t batches_replayed;
    uint64_t skip_fail_key_differ;
    uint64_t skip_fail_bind_invalid;
    uint64_t skip_fail_no_encoder;
    uint64_t skip_fail_pass_mismatch;
    uint64_t delta_domain_program;
    uint64_t delta_domain_vao;
    uint64_t delta_domain_texture;
    uint64_t delta_domain_render_state;
    uint64_t delta_domain_render_state_ubo_only;
    uint64_t stream_demoted_to_direct;
    uint64_t stream_merge_prepare_calls;
    uint64_t stream_merge_prepare_ok;
    uint64_t stream_merge_prepare_neg_hits;
    uint64_t load_action_load;
    uint64_t load_action_clear;
    uint64_t load_action_dontcare;
    uint64_t invalidate_framebuffer;
    uint64_t clear_encoder_reuse;
    uint64_t clear_encoder_fallback;
    uint64_t clear_full_coverage_discard;
    uint64_t sampled_fallback;
    uint64_t render_target_fallback;
    uint64_t fallback_binding_buffer;
    uint64_t mdi_fallback;
    uint64_t sampler_fallback;
    uint64_t flush_simple_batches;
    uint64_t flush_legacy_batches;
    uint64_t flush_all_simple;
    uint64_t flush_workspace_free;
    uint64_t batch_ops_recorded;
    uint64_t batch_ops_mismatch;
    uint64_t batch_ops_replay;
    uint64_t batch_ops_replay_fallback;
    uint64_t batch_wsfree_issue;
    uint64_t shadow_plan_batches;
    uint64_t shadow_path_mismatch;
    uint64_t shadow_plan_fail;
} MGLPerfCounters;

static inline MGLPerfCounters mglSnapshotPerfCounters(void)
{
    MGLPerfCounters c;
    c.draw_direct           = MGL_FRAME_LOAD(g_mglDrawDirectSinceSwap);
    c.draw_mdi              = MGL_FRAME_LOAD(g_mglDrawMDISinceSwap);
    c.draw_stream_merged    = MGL_FRAME_LOAD(g_mglDrawStreamMergedSinceSwap);
    c.draw_skipped          = MGL_FRAME_LOAD(g_mglDrawSkippedSinceSwap);
    c.batches_direct        = MGL_FRAME_LOAD(g_mglBatchesDirectSinceSwap);
    c.batches_mdi           = MGL_FRAME_LOAD(g_mglBatchesMDISinceSwap);
    c.batches_stream_merged = MGL_FRAME_LOAD(g_mglBatchesStreamMergedSinceSwap);
    c.pipeline_cache_hits   = MGL_FRAME_LOAD(g_mglPipelineCacheHitsSinceSwap);
    c.pipeline_cache_misses = MGL_FRAME_LOAD(g_mglPipelineCacheMissesSinceSwap);
    c.pipeline_cache_evictions = MGL_FRAME_LOAD(g_mglPipelineCacheEvictionsSinceSwap);
    c.shader_compiles       = MGL_FRAME_LOAD(g_mglShaderCompilesSinceSwap);
    c.shader_compile_time   = MGL_FRAME_LOAD(g_mglShaderCompileTimeSinceSwap);
    c.set_vertex_buffer_calls    = MGL_FRAME_LOAD(g_mglSetVertexBufferCallsSinceSwap);
    c.set_fragment_buffer_calls  = MGL_FRAME_LOAD(g_mglSetFragmentBufferCallsSinceSwap);
    c.set_render_pipeline_state_calls = MGL_FRAME_LOAD(g_mglSetRenderPipelineStateCallsSinceSwap);
    c.set_vertex_buffer_skips    = MGL_FRAME_LOAD(g_mglSetVertexBufferSkipsSinceSwap);
    c.set_fragment_buffer_skips  = MGL_FRAME_LOAD(g_mglSetFragmentBufferSkipsSinceSwap);
    c.set_render_pipeline_state_skips = MGL_FRAME_LOAD(g_mglSetRenderPipelineStateSkipsSinceSwap);
    c.encoder_creations     = MGL_FRAME_LOAD(g_mglEncoderCreationsSinceSwap);
    c.encoder_fbo_rotations = MGL_FRAME_LOAD(g_mglEncoderFBORotationsSinceSwap);
    c.encoder_reason_fbo    = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_FBO]);
    c.encoder_reason_nil    = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_NIL]);
    c.encoder_reason_clear  = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_CLEAR]);
    c.encoder_reason_draw   = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_DRAW]);
    c.encoder_reason_vao    = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_VAO]);
    c.encoder_reason_rs     = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_RS]);
    c.encoder_reason_cmd    = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_CMD]);
    c.encoder_reason_other  = MGL_FRAME_LOAD(g_mglEncoderCreateReasonSinceSwap[MGL_ENC_REASON_OTHER]);
    c.encoder_fbo_rot_default = MGL_FRAME_LOAD(g_mglEncoderFboRotDefaultSinceSwap);
    c.encoder_fbo_rot_named   = MGL_FRAME_LOAD(g_mglEncoderFboRotNamedSinceSwap);
    c.merge_reject_state_differs   = MGL_FRAME_LOAD(g_mglMergeRejectStateDiffersSinceSwap);
    c.merge_reject_buffer_hazard   = MGL_FRAME_LOAD(g_mglMergeRejectBufferHazardSinceSwap);
    c.merge_reject_unsafe_builtin  = MGL_FRAME_LOAD(g_mglMergeRejectUnsafeBuiltinSinceSwap);
    c.merge_reject_excluded_layout = MGL_FRAME_LOAD(g_mglMergeRejectExcludedLayoutSinceSwap);
    c.merge_reject_append_failed   = MGL_FRAME_LOAD(g_mglMergeRejectAppendFailedSinceSwap);
    c.merge_reject_dynamic_capture = MGL_FRAME_LOAD(g_mglMergeRejectDynamicCaptureSinceSwap);
    c.lock_wait_time          = (double)MGL_FRAME_LOAD(g_mglLockWaitTimeSinceSwap) / 1e9;
    c.lock_hold_time          = (double)MGL_FRAME_LOAD(g_mglLockHoldTimeSinceSwap) / 1e9;
    c.ds_state_creates        = MGL_FRAME_LOAD(g_mglDepthStencilStateCreatesSinceSwap);
    c.ds_state_skips          = MGL_FRAME_LOAD(g_mglDepthStencilStateSkipsSinceSwap);
    c.snapshot_bytes_allocated = MGL_FRAME_LOAD(g_mglSnapshotBytesAllocatedSinceSwap);
    c.snapshot_allocation_count = MGL_FRAME_LOAD(g_mglSnapshotAllocationCountSinceSwap);
    c.snapshot_share_hits = MGL_FRAME_LOAD(g_mglSnapshotShareHitsSinceSwap);
    c.buffer_cow_count        = MGL_FRAME_LOAD(g_mglBufferCowCountSinceSwap);
    c.buffer_cow_bytes        = MGL_FRAME_LOAD(g_mglBufferCowBytesSinceSwap);
    c.convert_cache_hit       = MGL_FRAME_LOAD(g_mglConvertCacheHitSinceSwap);
    c.convert_cache_rewrite   = MGL_FRAME_LOAD(g_mglConvertCacheRewriteSinceSwap);
    c.convert_cache_create    = MGL_FRAME_LOAD(g_mglConvertCacheCreateSinceSwap);
    c.convert_cache_freelist_hit = MGL_FRAME_LOAD(g_mglConvertCacheFreelistHitSinceSwap);
    c.element_scan_cache_hit  = MGL_FRAME_LOAD(g_mglElementScanCacheHitSinceSwap);
    c.element_scan_cache_cover_hit = MGL_FRAME_LOAD(g_mglElementScanCacheCoverHitSinceSwap);
    c.element_scan_cache_miss = MGL_FRAME_LOAD(g_mglElementScanCacheMissSinceSwap);
    c.replay_memcpy_count     = MGL_FRAME_LOAD(g_mglReplayMemcpyCountSinceSwap);
    c.hazard_active_bindings  = MGL_FRAME_LOAD(g_mglHazardActiveBindingsSinceSwap);
    c.hazard_range_count      = MGL_FRAME_LOAD(g_mglHazardRangeCountSinceSwap);
    c.hazard_overflow_flushes = MGL_FRAME_LOAD(g_mglHazardOverflowFlushesSinceSwap);
    c.pso_dedup_hits          = MGL_FRAME_LOAD(g_mglPSODedupHitsSinceSwap);
    c.pso_dedup_misses        = MGL_FRAME_LOAD(g_mglPSODedupMissesSinceSwap);
    c.flush_total             = MGL_FRAME_LOAD(g_mglFlushTotalSinceSwap);
    c.flush_bind_texture      = MGL_FRAME_LOAD(g_mglFlushReasonBindTextureSinceSwap);
    c.flush_bind_buffer       = MGL_FRAME_LOAD(g_mglFlushReasonBindBufferSinceSwap);
    c.flush_tex_write         = MGL_FRAME_LOAD(g_mglFlushReasonTexWriteSinceSwap);
    c.flush_buffer_range      = MGL_FRAME_LOAD(g_mglFlushReasonBufferRangeSinceSwap);
    c.flush_active_tex_war    = MGL_FRAME_LOAD(g_mglFlushReasonActiveTexWarSinceSwap);
    c.flush_capacity          = MGL_FRAME_LOAD(g_mglFlushReasonCapacitySinceSwap);
    c.flush_other             = MGL_FRAME_LOAD(g_mglFlushReasonOtherSinceSwap);
    c.same_key_restore_skips  = MGL_FRAME_LOAD(g_mglSameKeyRestoreSkipsSinceSwap);
    c.same_key_oracle_would_skip = MGL_FRAME_LOAD(g_mglSameKeyOracleWouldSkipSinceSwap);
    c.dirty_key_delta_narrow  = MGL_FRAME_LOAD(g_mglDirtyKeyDeltaNarrowSinceSwap);
    c.batches_replayed        = MGL_FRAME_LOAD(g_mglBatchesReplayedSinceSwap);
    c.skip_fail_key_differ    = MGL_FRAME_LOAD(g_mglSkipFailKeyDifferSinceSwap);
    c.skip_fail_bind_invalid  = MGL_FRAME_LOAD(g_mglSkipFailBindInvalidSinceSwap);
    c.skip_fail_no_encoder    = MGL_FRAME_LOAD(g_mglSkipFailNoEncoderSinceSwap);
    c.skip_fail_pass_mismatch = MGL_FRAME_LOAD(g_mglSkipFailPassMismatchSinceSwap);
    c.delta_domain_program    = MGL_FRAME_LOAD(g_mglDeltaDomainProgramSinceSwap);
    c.delta_domain_vao        = MGL_FRAME_LOAD(g_mglDeltaDomainVAOSinceSwap);
    c.delta_domain_texture    = MGL_FRAME_LOAD(g_mglDeltaDomainTextureSinceSwap);
    c.delta_domain_render_state = MGL_FRAME_LOAD(g_mglDeltaDomainRenderStateSinceSwap);
    c.delta_domain_render_state_ubo_only = MGL_FRAME_LOAD(g_mglDeltaDomainRenderStateUboOnlySinceSwap);
    c.stream_demoted_to_direct = MGL_FRAME_LOAD(g_mglStreamDemotedToDirectSinceSwap);
    c.stream_merge_prepare_calls = MGL_FRAME_LOAD(g_mglStreamMergePrepareCallsSinceSwap);
    c.stream_merge_prepare_ok = MGL_FRAME_LOAD(g_mglStreamMergePrepareOkSinceSwap);
    c.stream_merge_prepare_neg_hits = MGL_FRAME_LOAD(g_mglStreamMergePrepareNegHitsSinceSwap);
    c.load_action_load = MGL_FRAME_LOAD(g_mglLoadActionLoadSinceSwap);
    c.load_action_clear = MGL_FRAME_LOAD(g_mglLoadActionClearSinceSwap);
    c.load_action_dontcare = MGL_FRAME_LOAD(g_mglLoadActionDontCareSinceSwap);
    c.invalidate_framebuffer =
        MGL_FRAME_LOAD(g_mglInvalidateFramebufferSinceSwap);
    c.clear_encoder_reuse = MGL_FRAME_LOAD(g_mglClearEncoderReuseSinceSwap);
    c.clear_encoder_fallback =
        MGL_FRAME_LOAD(g_mglClearEncoderFallbackSinceSwap);
    c.clear_full_coverage_discard =
        MGL_FRAME_LOAD(g_mglClearFullCoverageDiscardSinceSwap);
    c.sampled_fallback = MGL_FRAME_LOAD(g_mglSampledFallbackSinceSwap);
    c.render_target_fallback =
        MGL_FRAME_LOAD(g_mglRenderTargetFallbackSinceSwap);
    c.fallback_binding_buffer =
        MGL_FRAME_LOAD(g_mglFallbackBindingBufferSinceSwap);
    c.mdi_fallback = MGL_FRAME_LOAD(g_mglMdiFallbackSinceSwap);
    c.sampler_fallback = MGL_FRAME_LOAD(g_mglSamplerFallbackSinceSwap);
    c.flush_simple_batches = MGL_FRAME_LOAD(g_mglFlushSimpleBatchesSinceSwap);
    c.flush_legacy_batches = MGL_FRAME_LOAD(g_mglFlushLegacyBatchesSinceSwap);
    c.flush_all_simple = MGL_FRAME_LOAD(g_mglFlushAllSimpleSinceSwap);
    c.flush_workspace_free = MGL_FRAME_LOAD(g_mglFlushWorkspaceFreeSinceSwap);
    c.batch_ops_recorded = MGL_FRAME_LOAD(g_mglBatchOpsRecordedSinceSwap);
    c.batch_ops_mismatch = MGL_FRAME_LOAD(g_mglBatchOpsMismatchSinceSwap);
    c.batch_ops_replay = MGL_FRAME_LOAD(g_mglBatchOpsReplaySinceSwap);
    c.batch_ops_replay_fallback = MGL_FRAME_LOAD(g_mglBatchOpsReplayFallbackSinceSwap);
    c.batch_wsfree_issue = MGL_FRAME_LOAD(g_mglBatchWsFreeIssueSinceSwap);
    c.shadow_plan_batches = MGL_FRAME_LOAD(g_mglShadowPlanBatchesSinceSwap);
    c.shadow_path_mismatch = MGL_FRAME_LOAD(g_mglShadowPathMismatchSinceSwap);
    c.shadow_plan_fail = MGL_FRAME_LOAD(g_mglShadowPlanFailSinceSwap);
    return c;
}

static inline void mglResetPerfCounters(void)
{
    MGL_FRAME_STORE(g_mglDrawDirectSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDrawMDISinceSwap, 0);
    MGL_FRAME_STORE(g_mglDrawStreamMergedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDrawSkippedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchesDirectSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchesMDISinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchesStreamMergedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglPipelineCacheHitsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglPipelineCacheMissesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglPipelineCacheEvictionsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglShaderCompilesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglShaderCompileTimeSinceSwap, 0.0);
    MGL_FRAME_STORE(g_mglSetVertexBufferCallsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSetFragmentBufferCallsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSetRenderPipelineStateCallsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSetVertexBufferSkipsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSetFragmentBufferSkipsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSetRenderPipelineStateSkipsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglEncoderCreationsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglEncoderFBORotationsSinceSwap, 0);
    for (unsigned i = 0; i < (unsigned)MGL_ENC_REASON_COUNT; i++) {
        MGL_FRAME_STORE(g_mglEncoderCreateReasonSinceSwap[i], 0);
    }
    MGL_FRAME_STORE(g_mglEncoderFboRotDefaultSinceSwap, 0);
    MGL_FRAME_STORE(g_mglEncoderFboRotNamedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglMergeRejectStateDiffersSinceSwap, 0);
    MGL_FRAME_STORE(g_mglMergeRejectBufferHazardSinceSwap, 0);
    MGL_FRAME_STORE(g_mglMergeRejectUnsafeBuiltinSinceSwap, 0);
    MGL_FRAME_STORE(g_mglMergeRejectExcludedLayoutSinceSwap, 0);
    MGL_FRAME_STORE(g_mglMergeRejectAppendFailedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglMergeRejectDynamicCaptureSinceSwap, 0);
    MGL_FRAME_STORE(g_mglLockWaitTimeSinceSwap, 0);
    MGL_FRAME_STORE(g_mglLockHoldTimeSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDepthStencilStateCreatesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDepthStencilStateSkipsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSnapshotBytesAllocatedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSnapshotAllocationCountSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSnapshotShareHitsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglHashRecomputeTextureSinceSwap, 0);
    MGL_FRAME_STORE(g_mglHashRecomputeVertexSinceSwap, 0);
    MGL_FRAME_STORE(g_mglHashRecomputeRenderSinceSwap, 0);
    MGL_FRAME_STORE(g_mglHashRecomputeUniformSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBufferCowCountSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBufferCowBytesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglConvertCacheHitSinceSwap, 0);
    MGL_FRAME_STORE(g_mglConvertCacheRewriteSinceSwap, 0);
    MGL_FRAME_STORE(g_mglConvertCacheCreateSinceSwap, 0);
    MGL_FRAME_STORE(g_mglConvertCacheFreelistHitSinceSwap, 0);
    MGL_FRAME_STORE(g_mglElementScanCacheHitSinceSwap, 0);
    MGL_FRAME_STORE(g_mglElementScanCacheCoverHitSinceSwap, 0);
    MGL_FRAME_STORE(g_mglElementScanCacheMissSinceSwap, 0);
    MGL_FRAME_STORE(g_mglReplayMemcpyCountSinceSwap, 0);
    MGL_FRAME_STORE(g_mglReplayErrorRedirectsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglHazardActiveBindingsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglHazardRangeCountSinceSwap, 0);
    MGL_FRAME_STORE(g_mglHazardOverflowFlushesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglPSODedupHitsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglPSODedupMissesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushTotalSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushReasonBindTextureSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushReasonBindBufferSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushReasonTexWriteSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushReasonBufferRangeSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushReasonActiveTexWarSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushReasonCapacitySinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushReasonOtherSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSameKeyRestoreSkipsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSameKeyOracleWouldSkipSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDirtyKeyDeltaNarrowSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchesReplayedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSkipFailKeyDifferSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSkipFailBindInvalidSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSkipFailNoEncoderSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSkipFailPassMismatchSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDeltaDomainProgramSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDeltaDomainVAOSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDeltaDomainTextureSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDeltaDomainRenderStateSinceSwap, 0);
    MGL_FRAME_STORE(g_mglDeltaDomainRenderStateUboOnlySinceSwap, 0);
    MGL_FRAME_STORE(g_mglStreamDemotedToDirectSinceSwap, 0);
    MGL_FRAME_STORE(g_mglStreamMergePrepareCallsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglStreamMergePrepareOkSinceSwap, 0);
    MGL_FRAME_STORE(g_mglStreamMergePrepareNegHitsSinceSwap, 0);
    MGL_FRAME_STORE(g_mglLoadActionLoadSinceSwap, 0);
    MGL_FRAME_STORE(g_mglLoadActionClearSinceSwap, 0);
    MGL_FRAME_STORE(g_mglLoadActionDontCareSinceSwap, 0);
    MGL_FRAME_STORE(g_mglInvalidateFramebufferSinceSwap, 0);
    MGL_FRAME_STORE(g_mglClearEncoderReuseSinceSwap, 0);
    MGL_FRAME_STORE(g_mglClearEncoderFallbackSinceSwap, 0);
    MGL_FRAME_STORE(g_mglClearFullCoverageDiscardSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSampledFallbackSinceSwap, 0);
    MGL_FRAME_STORE(g_mglRenderTargetFallbackSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFallbackBindingBufferSinceSwap, 0);
    MGL_FRAME_STORE(g_mglMdiFallbackSinceSwap, 0);
    MGL_FRAME_STORE(g_mglSamplerFallbackSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushSimpleBatchesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushLegacyBatchesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushAllSimpleSinceSwap, 0);
    MGL_FRAME_STORE(g_mglFlushWorkspaceFreeSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchOpsRecordedSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchOpsMismatchSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchOpsReplaySinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchOpsReplayFallbackSinceSwap, 0);
    MGL_FRAME_STORE(g_mglBatchWsFreeIssueSinceSwap, 0);
    MGL_FRAME_STORE(g_mglShadowPlanBatchesSinceSwap, 0);
    MGL_FRAME_STORE(g_mglShadowPathMismatchSinceSwap, 0);
    MGL_FRAME_STORE(g_mglShadowPlanFailSinceSwap, 0);
}

/* Print per-frame perf summary if MGL_PERF_SUMMARY=1.  frame_interval_ms is
 * the CPU time between swaps.  No-op when env-var is not set.
 * NOTE: the env *name* must be exactly MGL_PERF_SUMMARY — a leading space
 * in the variable name (e.g. " MGL_PERF_SUMMARY") will not be found. */
void mglPrintPerfSummary(double frame_interval_ms);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRAME_ACTIVITY_H */
