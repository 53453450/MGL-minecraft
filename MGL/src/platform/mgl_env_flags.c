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
    [MGL_ENV_DISABLE_ZERO_UPLOAD_JAVA_STACK] = {
        "MGL_DISABLE_ZERO_UPLOAD_JAVA_STACK",
        "skip the Java thread dump on zero-size texture uploads",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_GS_DIAG] = {
        "MGL_GS_DIAG",
        "GS diagnostic logging and per-primitive encode path",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_NO_STAGING_POOL] = {
        "MGL_NO_STAGING_POOL",
        "disable the staging-buffer pool (presence check)",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_STAGE_COPY_BACK_CPU] = {
        "MGL_STAGE_COPY_BACK_CPU",
        "force the CPU stage copy-back path",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_SYNC_STRICT] = {
        "MGL_SYNC_STRICT",
        "force flush + commit + waitUntilCompleted after every upload",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_UNLOCKED_SKIP_PRESENT] = {
        "MGL_UNLOCKED_SKIP_PRESENT",
        "tristate present-skip override: unset=auto, 0=off, 1=on",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_BEHAVIOUR, 1},
    [MGL_ENV_COMPAT_QUADS] = {
        "MGL_COMPAT_QUADS",
        "emulate the compatibility-profile GL_QUADS primitive (each quad "
        "becomes two triangles); off by default to keep a core-profile "
        "context rejecting the mode",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 0},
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
    [MGL_ENV_CULL_DBG] = {
        "MGL_CULL_DBG",
        "log fully-culled draws and take the immediate dispatch path",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_PERF_FILE] = {
        "MGL_PERF_FILE",
        "append the MGL PERF summary to this file instead of stderr",
        0, MGL_ENV_PARSE_VALUE, MGL_ENV_KIND_DIAGNOSTIC, 0},
    [MGL_ENV_EAGER_COMMIT] = {
        "MGL_EAGER_COMMIT",
        "commit the command buffer at glFenceSync / non-deferred FBO leave",
        0, MGL_ENV_PARSE_PRESENCE, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_V2_NATIVE_TESS] = {
        "MGL_V2_NATIVE_TESS",
        "route non-mesh GL_PATCHES draws through the v2 native Metal tess path "
        "(default on; =0 forces the legacy immediate tess stack)",
        1, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_EXPERIMENTAL, 0},
    [MGL_ENV_MAILBOX_PRESENT] = {
        "MGL_MAILBOX_PRESENT",
        "opt-in async mailbox present on CAMetalLayer when swapInterval==0: "
        "decouples nextDrawable onto a dedicated present thread and drops "
        "superseded frames (default off)",
        0, MGL_ENV_PARSE_TRUTHY, MGL_ENV_KIND_BEHAVIOUR, 1},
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
