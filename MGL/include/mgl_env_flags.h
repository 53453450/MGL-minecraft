/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_env_flags.h — single registry for MGL's behavioural environment flags.
 *
 * Every flag that changes *what* the renderer does (as opposed to pure
 * logging/tracing) is declared here with its name, default, parse mode and
 * category.  Call sites use the enum instead of a string literal, so a typo
 * is a compile error and the full list — including defaults and the
 * production-contract marker — lives in one table.
 *
 * Diagnostic flags (dump/trace/perf) deliberately stay on the generic
 * mgl_env_flag_enabled("MGL_...") path: they are read once at startup and do
 * not describe renderer behaviour.
 */

#ifndef MGL_ENV_FLAGS_H
#define MGL_ENV_FLAGS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MGL_ENV_DISABLE_DRAW_DEFER = 0,
    MGL_ENV_DISABLE_FINE_TEXTURE_PARAM_FLUSH,
    MGL_ENV_DISABLE_ICB,
    MGL_ENV_DISABLE_ICB_BATCH,
    MGL_ENV_DISABLE_MDI,
    MGL_ENV_DISABLE_STREAM_MERGE,
    MGL_ENV_DISABLE_STREAM_MERGE_EXCLUSIONS,
    MGL_ENV_DISABLE_ZERO_UPLOAD_JAVA_STACK,
    MGL_ENV_DRAW_SAMPLER_SNAPSHOT,
    MGL_ENV_ENABLE_ICB,
    MGL_ENV_ENABLE_ICB_BATCH,
    MGL_ENV_ENABLE_ICB_PIPELINES,
    MGL_ENV_GS_BIND_INPUT,
    MGL_ENV_GS_COPY_DRAW,
    MGL_ENV_GS_DIAG,
    MGL_ENV_GS_DIRECT_DRAW,
    MGL_ENV_GS_DRAW_OFFSET,
    MGL_ENV_GS_DRAW_VCOUNT,
    MGL_ENV_GS_ONLY_PRIM,
    MGL_ENV_GS_REVERSE_DRAW,
    MGL_ENV_GS_SINGLE_DRAW,
    MGL_ENV_GS_VSTART_DRAW,
    MGL_ENV_HASH_CACHE_ORACLE,
    MGL_ENV_HAZARD_OVERFLOW_FLUSH_CONTINUE,
    MGL_ENV_HAZARD_OVERFLOW_STICKY,
    MGL_ENV_NO_STAGING_POOL,
    MGL_ENV_OPT_DIRTY_HASH,
    MGL_ENV_PTVS_NO_SPECIALS,
    MGL_ENV_SKIP_SAME_KEY_ORACLE,
    MGL_ENV_STAGE_COPY_BACK_CPU,
    MGL_ENV_SYNC_AFTER_GS,
    MGL_ENV_SYNC_STRICT,
    MGL_ENV_UNLOCKED_SKIP_PRESENT,
    MGL_ENV_VAR_DBG,
    MGL_ENV_ABLATE_GS_REBIND,
    MGL_ENV_AIR_VERIFY,
    MGL_ENV_AIR_VERIFY_FAIL,
    MGL_ENV_BIND_NO_FLUSH,
    MGL_ENV_CULL_DBG,
    /* Shadow planner/executor over every flush (dry run, counters only). */
    MGL_ENV_SHADOW_PLAN,
    /* File the PERF summary is appended to (value: path). */
    MGL_ENV_PERF_FILE,
    /* Batch/replay kill-switches: presence disables the named path
     * (ablation switches for the op-stream / ws-free work). */
    MGL_ENV_DISABLE_ATTRIB_OPS,
    MGL_ENV_DISABLE_OPS_REPLAY,
    MGL_ENV_DISABLE_TIER1,
    MGL_ENV_DISABLE_WSFREE,
    MGL_ENV_DISABLE_WS_PSO_BUILD,
    MGL_ENV_DISABLE_WS_SLOTS,
    MGL_ENV_DISABLE_XFORM,
    /* MooGL-style eager submit: commit the command buffer as soon as
     * work is encoded at explicit sync points (glFenceSync, non-deferred
     * FBO leave) instead of waiting for the next pass boundary. */
    MGL_ENV_EAGER_COMMIT,
    MGL_ENV_FLAG_COUNT
} MGLEnvFlagId;

typedef enum {
    /* Production escape hatch or supported toggle. */
    MGL_ENV_KIND_BEHAVIOUR = 0,
    /* Ablation/probe used to isolate a path; not for production. */
    MGL_ENV_KIND_EXPERIMENTAL,
    /* Changes diagnostics only, but parsed like a flag. */
    MGL_ENV_KIND_DIAGNOSTIC
} MGLEnvFlagKind;

typedef enum {
    /* Empty/0/false/no/off => off (mgl_env_flag_value_enabled). */
    MGL_ENV_PARSE_TRUTHY = 0,
    /* Any non-empty value => on, including "0" (legacy getenv != NULL). */
    MGL_ENV_PARSE_PRESENCE,
    /* Callers read mglEnvFlagValue() themselves (numeric/tristate). */
    MGL_ENV_PARSE_VALUE
} MGLEnvFlagParse;

typedef struct {
    const char *name;
    const char *description;
    /* Value when the variable is unset or empty. */
    uint8_t default_on;
    uint8_t parse;               /* MGLEnvFlagParse */
    uint8_t kind;                /* MGLEnvFlagKind */
    /* 1 when the flag is part of the supported production surface (an
     * emergency kill switch or a CI-pinned contract). */
    uint8_t production_contract;
} MGLEnvFlagDesc;

/* Boolean state of one flag, memoised per id and invalidated through
 * mgl_env_flag_cache_invalidate().  MGL_ENV_PARSE_VALUE flags report
 * presence; use mglEnvFlagValue() for the raw string. */
int mglEnvFlagIsEnabled(MGLEnvFlagId id);

/* Raw getenv() value for MGL_ENV_PARSE_VALUE flags (NULL when unset). */
const char *mglEnvFlagValue(MGLEnvFlagId id);

/* Static description (never NULL for a valid id). */
const MGLEnvFlagDesc *mglEnvFlagDesc(MGLEnvFlagId id);

/* Convenience: the registry name, e.g. "MGL_DISABLE_MDI". */
const char *mglEnvFlagName(MGLEnvFlagId id);

/* Number of registered flags (== MGL_ENV_FLAG_COUNT). */
int mglEnvFlagCount(void);

#ifdef __cplusplus
}
#endif

#endif /* MGL_ENV_FLAGS_H */
