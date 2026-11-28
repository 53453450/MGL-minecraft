/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_env_flags.c — the behavioural flag registry declared in
 * mgl_env_flags.h.  One table row per flag: name, description, default,
 * parse mode, category and production-contract marker.
 */

#include "mgl_env_flags.h"

#include "mgl_env_flag.h" /* truthy parser + cache generation */

#include <stdatomic.h>
#include <stdlib.h>

/* Designated initialisers keep the table aligned with the enum even if the
 * enum is reordered; a missing row leaves .name NULL and the test below
 * fails the build. */
static const MGLEnvFlagDesc s_flags[MGL_ENV_FLAG_COUNT] = {
    [MGL_ENV_DISABLE_DRAW_DEFER] = {
        "MGL_DISABLE_DRAW_DEFER",
        "disable deferred draw batching (immediate submission)",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_DISABLE_FINE_TEXTURE_PARAM_FLUSH] = {
        "MGL_DISABLE_FINE_TEXTURE_PARAM_FLUSH",
        "flush all pending draws instead of per-texture on parameter changes",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_DISABLE_ICB] = {
        "MGL_DISABLE_ICB",
        "disable indirect command buffer batching",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_DISABLE_ICB_BATCH] = {
        "MGL_DISABLE_ICB_BATCH",
        "disable ICB batching only (keep other ICB paths)",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_DISABLE_MDI] = {
        "MGL_DISABLE_MDI",
        "disable multi-draw indirect issue",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_DISABLE_STREAM_MERGE] = {
        "MGL_DISABLE_STREAM_MERGE",
        "disable stream-merged batch replay (presence check)",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_DISABLE_STREAM_MERGE_EXCLUSIONS] = {
        "MGL_DISABLE_STREAM_MERGE_EXCLUSIONS",
        "bypass stream-merge exclusion rules (presence check)",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_DISABLE_ZERO_UPLOAD_JAVA_STACK] = {
        "MGL_DISABLE_ZERO_UPLOAD_JAVA_STACK",
        "skip the Java thread dump on zero-size texture uploads",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_DRAW_SAMPLER_SNAPSHOT] = {
        "MGL_DRAW_SAMPLER_SNAPSHOT",
        "capture sampler snapshots per draw (default on; =0 disables)",
        1, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_ENABLE_ICB] = {
        "MGL_ENABLE_ICB",
        "opt in to indirect command buffers",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_ENABLE_ICB_BATCH] = {
        "MGL_ENABLE_ICB_BATCH",
        "opt in to ICB batching",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_ENABLE_ICB_PIPELINES] = {
        "MGL_ENABLE_ICB_PIPELINES",
        "opt in to ICB pipeline variants",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_BIND_INPUT] = {
        "MGL_GS_BIND_INPUT",
        "GS diagnostic: bind the input buffer instead of GS output",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_COPY_DRAW] = {
        "MGL_GS_COPY_DRAW",
        "GS diagnostic: replay with a copy-draw path",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_DIAG] = {
        "MGL_GS_DIAG",
        "GS diagnostic logging and per-primitive encode path",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_GS_DIRECT_DRAW] = {
        "MGL_GS_DIRECT_DRAW",
        "GS diagnostic: draw the count word directly instead of indirect",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_DRAW_OFFSET] = {
        "MGL_GS_DRAW_OFFSET",
        "GS diagnostic: numeric vertex-buffer offset override",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_DRAW_VCOUNT] = {
        "MGL_GS_DRAW_VCOUNT",
        "GS diagnostic: numeric vertex count override",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_ONLY_PRIM] = {
        "MGL_GS_ONLY_PRIM",
        "GS diagnostic: encode only the given primitive index",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_REVERSE_DRAW] = {
        "MGL_GS_REVERSE_DRAW",
        "GS diagnostic: iterate primitives in reverse (optional index)",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_SINGLE_DRAW] = {
        "MGL_GS_SINGLE_DRAW",
        "GS diagnostic: collapse the per-primitive loop into one draw",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_GS_VSTART_DRAW] = {
        "MGL_GS_VSTART_DRAW",
        "GS diagnostic: rewrite the count record vertex start",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_HASH_CACHE_ORACLE] = {
        "MGL_HASH_CACHE_ORACLE",
        "debug-only dirty-hash oracle (default on in debug; =0 disables)",
        1, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_HAZARD_OVERFLOW_FLUSH_CONTINUE] = {
        "MGL_HAZARD_OVERFLOW_FLUSH_CONTINUE",
        "continue replay after a hazard-table overflow",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_HAZARD_OVERFLOW_STICKY] = {
        "MGL_HAZARD_OVERFLOW_STICKY",
        "keep the hazard overflow degradation sticky for the session",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_NO_STAGING_POOL] = {
        "MGL_NO_STAGING_POOL",
        "disable the staging-buffer pool (presence check)",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_OPT_DIRTY_HASH] = {
        "MGL_OPT_DIRTY_HASH",
        "dirty-bit gated hash recompute (default on; =0 disables)",
        1, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_PTVS_NO_SPECIALS] = {
        "MGL_PTVS_NO_SPECIALS",
        "PT-VS diagnostic: omit layer/viewport special outputs",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_SKIP_SAME_KEY_ORACLE] = {
        "MGL_SKIP_SAME_KEY_ORACLE",
        "count same-key batches a skip would have restored (no skip)",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_STAGE_COPY_BACK_CPU] = {
        "MGL_STAGE_COPY_BACK_CPU",
        "force the CPU stage copy-back path",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_SYNC_AFTER_GS] = {
        "MGL_SYNC_AFTER_GS",
        "flush and wait after the GS compute pass (diagnostic)",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_SYNC_STRICT] = {
        "MGL_SYNC_STRICT",
        "force flush + commit + waitUntilCompleted after every upload",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_UNLOCKED_SKIP_PRESENT] = {
        "MGL_UNLOCKED_SKIP_PRESENT",
        "tristate present-skip override: unset=auto, 0=off, 1=on",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_VAR_DBG] = {
        "MGL_VAR_DBG",
        "AIR variable-debug logging",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_ABLATE_GS_REBIND] = {
        "MGL_ABLATE_GS_REBIND",
        "GS ablation: skip the per-primitive rebind",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_AIR_VERIFY] = {
        "MGL_AIR_VERIFY",
        "run AIR verification when compiling shaders",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_AIR_VERIFY_FAIL] = {
        "MGL_AIR_VERIFY_FAIL",
        "fail closed on AIR verification errors (default on; CI pins =1)",
        1, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_BIND_NO_FLUSH] = {
        "MGL_BIND_NO_FLUSH",
        "allow buffer binds without flushing pending draws (default on)",
        1, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_CULL_DBG] = {
        "MGL_CULL_DBG",
        "log fully-culled draws and take the immediate dispatch path",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_SHADOW_PLAN] = {
        "MGL_SHADOW_PLAN",
        "shadow-run the planner and executor on every flush",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_PERF_FILE] = {
        "MGL_PERF_FILE",
        "append the MGL PERF summary to this file instead of stderr",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_DISABLE_ATTRIB_OPS] = {
        "MGL_DISABLE_ATTRIB_OPS",
        "disable per-attrib vertex buffer ops in batch op streams",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_DISABLE_OPS_REPLAY] = {
        "MGL_DISABLE_OPS_REPLAY",
        "disable batch op-stream record and replay",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_DISABLE_TIER1] = {
        "MGL_DISABLE_TIER1",
        "disable the ws-free pass-rotation tier in hybrid flushes",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_DISABLE_WSFREE] = {
        "MGL_DISABLE_WSFREE",
        "disable workspace-free batch flush paths",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_DISABLE_WS_PSO_BUILD] = {
        "MGL_DISABLE_WS_PSO_BUILD",
        "disable PSO construction under the ws-free merged state view",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_DISABLE_WS_SLOTS] = {
        "MGL_DISABLE_WS_SLOTS",
        "disable built-in shader slot rebinding for ws-free batches",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_DISABLE_XFORM] = {
        "MGL_DISABLE_XFORM",
        "disable GL-to-Metal viewport/scissor rect transform in op replay",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_EAGER_COMMIT] = {
        "MGL_EAGER_COMMIT",
        "commit the command buffer at glFenceSync / non-deferred FBO leave",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
};

_Static_assert(sizeof(s_flags) / sizeof(s_flags[0]) == MGL_ENV_FLAG_COUNT,
               "flag table must describe exactly MGL_ENV_FLAG_COUNT ids");

/* Per-id memo: value + generation.  mgl_env_flag_cache_invalidate() bumps the
 * generation, which invalidates every row without touching this array. */
static _Atomic int s_cached_value[MGL_ENV_FLAG_COUNT];
static _Atomic uint64_t s_cached_gen[MGL_ENV_FLAG_COUNT];
static _Atomic int s_cached_valid[MGL_ENV_FLAG_COUNT];

static int mglEnvFlagIdIsValid(MGLEnvFlagId id)
{
    return (unsigned)id < (unsigned)MGL_ENV_FLAG_COUNT;
}

const MGLEnvFlagDesc *mglEnvFlagDesc(MGLEnvFlagId id)
{
    return mglEnvFlagIdIsValid(id) ? &s_flags[id] : NULL;
}

const char *mglEnvFlagName(MGLEnvFlagId id)
{
    const MGLEnvFlagDesc *desc = mglEnvFlagDesc(id);
    return desc ? desc->name : NULL;
}

int mglEnvFlagCount(void)
{
    return (int)MGL_ENV_FLAG_COUNT;
}

const char *mglEnvFlagValue(MGLEnvFlagId id)
{
    const MGLEnvFlagDesc *desc = mglEnvFlagDesc(id);
    return desc ? getenv(desc->name) : NULL;
}

int mglEnvFlagIsEnabled(MGLEnvFlagId id)
{
    const MGLEnvFlagDesc *desc = mglEnvFlagDesc(id);
    if (!desc || !desc->name) {
        return 0;
    }

    const uint64_t gen = mgl_env_flag_generation();
    if (atomic_load_explicit(&s_cached_valid[id], memory_order_acquire) &&
        atomic_load_explicit(&s_cached_gen[id], memory_order_relaxed) == gen) {
        return atomic_load_explicit(&s_cached_value[id],
                                    memory_order_relaxed);
    }

    const char *raw = getenv(desc->name);
    int enabled;
    if (!raw || raw[0] == '\0') {
        enabled = desc->default_on ? 1 : 0;
    } else if (desc->parse == MGL_ENV_PARSE_PRESENCE ||
               desc->parse == MGL_ENV_PARSE_VALUE) {
        /* Legacy `getenv() != NULL` call sites keep treating "0" as set;
         * VALUE callers parse the string themselves. */
        enabled = 1;
    } else {
        enabled = mgl_env_flag_value_enabled(raw);
    }

    atomic_store_explicit(&s_cached_value[id], enabled, memory_order_relaxed);
    atomic_store_explicit(&s_cached_gen[id], gen, memory_order_relaxed);
    atomic_store_explicit(&s_cached_valid[id], 1, memory_order_release);
    return enabled;
}
