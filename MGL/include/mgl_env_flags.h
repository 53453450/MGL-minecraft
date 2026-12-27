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
#include <stdlib.h>
#include <string.h>


#ifdef __cplusplus
extern "C" {
#endif

/* --- Merged from mgl_env_flag.h --- */
/* Drop process-lifetime getenv memo entries (STATE_DATAFLOW T13-3).
 * Tests that setenv/unsetenv mid-process must call this after mutating env. */
void mgl_env_flag_cache_invalidate(void);

/* Uncached parse of an already-fetched getenv string. */
static inline int mgl_env_flag_value_enabled(const char *value)
{
    if (!value || value[0] == '\0') {
        return 0;
    }
    if (strcmp(value, "0") == 0 ||
        strcasecmp(value, "false") == 0 ||
        strcasecmp(value, "no") == 0 ||
        strcasecmp(value, "off") == 0) {
        return 0;
    }
    return 1;
}

/* Memoized getenv + parse. Defined in mgl_env_flag.c. */
int mgl_env_flag_enabled(const char *name);
int mgl_env_flag_enabled_default_on(const char *name);

/* Monotonic cache generation, bumped on every memo insert and on
 * mgl_env_flag_cache_invalidate().  Registries that keep their own memo
 * tables (mgl_env_flags.c) compare against this instead of hooking the
 * invalidation path. */
uint64_t mgl_env_flag_generation(void);


typedef enum {
    MGL_ENV_DISABLE_ZERO_UPLOAD_JAVA_STACK = 0,
    MGL_ENV_NO_STAGING_POOL,
    MGL_ENV_SYNC_STRICT,
    MGL_ENV_UNLOCKED_SKIP_PRESENT,
    /* Compatibility-profile primitive emulation: accept GL_QUADS and expand
     * each quad into two triangles.  Off by default so a core-profile context
     * keeps rejecting the mode with GL_INVALID_ENUM as GL 3.2+ requires. */
    MGL_ENV_COMPAT_QUADS,
    MGL_ENV_VAR_DBG,
    MGL_ENV_AIR_VERIFY,
    MGL_ENV_AIR_VERIFY_FAIL,
    /* File the PERF summary is appended to (value: path). */
    MGL_ENV_PERF_FILE,
    /* MooGL-style eager submit: commit the command buffer as soon as
     * work is encoded at explicit sync points (glFenceSync, non-deferred
     * FBO leave) instead of waiting for the next pass boundary. */
    MGL_ENV_EAGER_COMMIT,
    /* Opt-in MooGL-style async mailbox present on CAMetalLayer when
     * swapInterval==0: GL thread renders into a private backbuffer ring and
     * hands the latest completed frame to a dedicated present thread that calls
     * nextDrawable + blit + presentDrawable, dropping superseded frames so
     * nextDrawable never stalls rendering (default off). */
    MGL_ENV_MAILBOX_PRESENT,
    /* Set CAMetalLayer.framebufferOnly=YES for swapchain FBC/DCC (default on;
     * lazily disabled when a default-FBO readback/blit requires shader/blit
     * read access). */
    MGL_ENV_FRAMEBUFFER_ONLY,
    /* Emit half4 fragment color outputs for 8-bit UNORM/SNORM/sRGB render
     * targets when logicOp/advancedBlend/alpha-to-coverage are inactive
     * (default off; opt-in for A/B testing and FP16 register/ALU savings). */
    MGL_ENV_ALLOW_FP16,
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

/* Convenience: the registry name, e.g. "MGL_PERF_SUMMARY". */
const char *mglEnvFlagName(MGLEnvFlagId id);

/* Number of registered flags (== MGL_ENV_FLAG_COUNT). */
int mglEnvFlagCount(void);

#ifdef __cplusplus
}
#endif

#endif /* MGL_ENV_FLAGS_H */
