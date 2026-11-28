/*
 * test_env_flags.c — coverage for the behavioural flag registry.
 *
 * Checks three things:
 *   1. the table describes every id exactly once (name uniqueness, order,
 *      non-empty description, valid kind/parse);
 *   2. the three parse modes keep their documented semantics, including the
 *      legacy `getenv() != NULL` presence rule where "0" still means set;
 *   3. mgl_env_flag_cache_invalidate() re-reads the environment after a
 *      setenv/unsetenv, for both the generic cache and the registry memo.
 */

#include "mgl_env_flag.h"
#include "mgl_env_flags.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

#define CHECK(condition, message)                                    \
    do {                                                             \
        if (!(condition)) {                                          \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", message, __FILE__, \
                    __LINE__);                                       \
            failures++;                                              \
        }                                                            \
    } while (0)

/* Enumeration order is part of the contract: the table is read by id. */
static const char *const k_expected_names[] = {
    "MGL_DISABLE_DRAW_DEFER",
    "MGL_DISABLE_FINE_TEXTURE_PARAM_FLUSH",
    "MGL_DISABLE_ICB",
    "MGL_DISABLE_ICB_BATCH",
    "MGL_DISABLE_MDI",
    "MGL_DISABLE_STREAM_MERGE",
    "MGL_DISABLE_STREAM_MERGE_EXCLUSIONS",
    "MGL_DISABLE_ZERO_UPLOAD_JAVA_STACK",
    "MGL_DRAW_SAMPLER_SNAPSHOT",
    "MGL_ENABLE_ICB",
    "MGL_ENABLE_ICB_BATCH",
    "MGL_ENABLE_ICB_PIPELINES",
    "MGL_GS_BIND_INPUT",
    "MGL_GS_COPY_DRAW",
    "MGL_GS_DIAG",
    "MGL_GS_DIRECT_DRAW",
    "MGL_GS_DRAW_OFFSET",
    "MGL_GS_DRAW_VCOUNT",
    "MGL_GS_ONLY_PRIM",
    "MGL_GS_REVERSE_DRAW",
    "MGL_GS_SINGLE_DRAW",
    "MGL_GS_VSTART_DRAW",
    "MGL_HASH_CACHE_ORACLE",
    "MGL_HAZARD_OVERFLOW_FLUSH_CONTINUE",
    "MGL_HAZARD_OVERFLOW_STICKY",
    "MGL_NO_STAGING_POOL",
    "MGL_OPT_DIRTY_HASH",
    "MGL_PTVS_NO_SPECIALS",
    "MGL_STAGE_COPY_BACK_CPU",
    "MGL_SYNC_AFTER_GS",
    "MGL_SYNC_STRICT",
    "MGL_UNLOCKED_SKIP_PRESENT",
    "MGL_VAR_DBG",
    "MGL_ABLATE_GS_REBIND",
    "MGL_AIR_VERIFY",
    "MGL_AIR_VERIFY_FAIL",
    "MGL_BIND_NO_FLUSH",
    "MGL_CULL_DBG",
    "MGL_SHADOW_PLAN",
    "MGL_PERF_FILE",
    "MGL_DISABLE_ATTRIB_OPS",
    "MGL_DISABLE_OPS_REPLAY",
    "MGL_DISABLE_WSFREE",
    "MGL_DISABLE_WS_PSO_BUILD",
    "MGL_DISABLE_WS_SLOTS",
    "MGL_DISABLE_XFORM",
    "MGL_EAGER_COMMIT",
};

static void test_table(void)
{
    const int count = mglEnvFlagCount();
    CHECK(count == MGL_ENV_FLAG_COUNT, "count matches the enum");
    CHECK((size_t)count == sizeof(k_expected_names) / sizeof(k_expected_names[0]),
          "expected-name list covers every id");

    for (int i = 0; i < count; i++) {
        const MGLEnvFlagDesc *desc = mglEnvFlagDesc((MGLEnvFlagId)i);
        CHECK(desc != NULL, "description exists");
        if (!desc) {
            continue;
        }
        CHECK(desc->name != NULL, "name is set");
        CHECK(desc->description != NULL && desc->description[0] != '\0',
              "description text is set");
        CHECK(desc->kind <= MGL_ENV_KIND_DIAGNOSTIC, "kind is in range");
        CHECK(desc->parse <= MGL_ENV_PARSE_VALUE, "parse mode is in range");
        CHECK(strncmp(desc->name, "MGL_", 4) == 0, "name uses the MGL_ prefix");
        if ((size_t)i < sizeof(k_expected_names) / sizeof(k_expected_names[0])) {
            CHECK(strcmp(desc->name, k_expected_names[i]) == 0,
                  "table order matches the enum");
        }
        for (int j = 0; j < i; j++) {
            const MGLEnvFlagDesc *prev = mglEnvFlagDesc((MGLEnvFlagId)j);
            CHECK(!prev || strcmp(prev->name, desc->name) != 0,
                  "names are unique");
        }
        CHECK(strcmp(mglEnvFlagName((MGLEnvFlagId)i), desc->name) == 0,
              "name accessor agrees with the table");
    }

    CHECK(mglEnvFlagDesc((MGLEnvFlagId)-1) == NULL, "negative id rejected");
    CHECK(mglEnvFlagDesc(MGL_ENV_FLAG_COUNT) == NULL, "count id rejected");
    CHECK(mglEnvFlagIsEnabled((MGLEnvFlagId)-1) == 0, "negative id is off");
    CHECK(mglEnvFlagIsEnabled(MGL_ENV_FLAG_COUNT) == 0, "count id is off");
    CHECK(mglEnvFlagValue(MGL_ENV_FLAG_COUNT) == NULL, "value rejects bad id");
}

static void reset_env(const char *name)
{
    unsetenv(name);
    mgl_env_flag_cache_invalidate();
}

static void test_truthy_flags(void)
{
    /* MGL_DISABLE_MDI: default off, truthy. */
    const MGLEnvFlagId id = MGL_ENV_DISABLE_MDI;
    const char *name = mglEnvFlagName(id);

    reset_env(name);
    CHECK(mglEnvFlagIsEnabled(id) == 0, "truthy default off");

    setenv(name, "1", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 1, "truthy accepts 1");

    setenv(name, "0", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 0, "truthy rejects 0");

    setenv(name, "false", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 0, "truthy rejects false");

    setenv(name, "off", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 0, "truthy rejects off");

    setenv(name, "", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 0, "empty value falls back to default");

    reset_env(name);
    CHECK(mglEnvFlagIsEnabled(id) == 0, "unset restores the default");
}

static void test_default_on(void)
{
    /* MGL_BIND_NO_FLUSH: default on. */
    const MGLEnvFlagId id = MGL_ENV_BIND_NO_FLUSH;
    const char *name = mglEnvFlagName(id);

    reset_env(name);
    CHECK(mglEnvFlagIsEnabled(id) == 1, "default-on flag is on when unset");

    setenv(name, "0", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 0, "default-on flag honours =0");

    reset_env(name);
    CHECK(mglEnvFlagIsEnabled(id) == 1, "default-on flag recovers");
}

static void test_presence_flags(void)
{
    /* MGL_DISABLE_STREAM_MERGE: legacy getenv() != NULL, so "0" still sets. */
    const MGLEnvFlagId id = MGL_ENV_DISABLE_STREAM_MERGE;
    const char *name = mglEnvFlagName(id);

    reset_env(name);
    CHECK(mglEnvFlagIsEnabled(id) == 0, "presence flag is off when unset");

    setenv(name, "0", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 1, "presence flag treats 0 as set");

    setenv(name, "1", 1);
    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 1, "presence flag treats 1 as set");

    reset_env(name);
    CHECK(mglEnvFlagIsEnabled(id) == 0, "presence flag recovers");
}

static void test_value_flags(void)
{
    /* MGL_GS_DRAW_OFFSET: numeric override, read through mglEnvFlagValue. */
    const MGLEnvFlagId id = MGL_ENV_GS_DRAW_OFFSET;
    const char *name = mglEnvFlagName(id);

    reset_env(name);
    CHECK(mglEnvFlagValue(id) == NULL, "value flag is NULL when unset");
    CHECK(mglEnvFlagIsEnabled(id) == 0, "value flag reports not set");

    setenv(name, "4096", 1);
    mgl_env_flag_cache_invalidate();
    const char *raw = mglEnvFlagValue(id);
    CHECK(raw != NULL && strcmp(raw, "4096") == 0,
          "value flag returns the raw string");
    CHECK(mglEnvFlagIsEnabled(id) == 1, "value flag reports present");

    reset_env(name);
    CHECK(mglEnvFlagValue(id) == NULL, "value flag clears");
}

static void test_invalidation(void)
{
    /* A second read after setenv must stay cached until invalidate. */
    const MGLEnvFlagId id = MGL_ENV_DISABLE_MDI;
    const char *name = mglEnvFlagName(id);

    reset_env(name);
    CHECK(mglEnvFlagIsEnabled(id) == 0, "initial off");

    setenv(name, "1", 1);
    CHECK(mglEnvFlagIsEnabled(id) == 0,
          "registry memo is stable until invalidate");

    mgl_env_flag_cache_invalidate();
    CHECK(mglEnvFlagIsEnabled(id) == 1, "invalidate re-reads the environment");

    reset_env(name);
}

int main(void)
{
    test_table();
    test_truthy_flags();
    test_default_on();
    test_presence_flags();
    test_value_flags();
    test_invalidation();

    if (failures) {
        fprintf(stderr, "test_env_flags: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_env_flags: ok\n");
    return 0;
}
