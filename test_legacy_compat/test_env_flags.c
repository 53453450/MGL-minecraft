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
    "MGL_DISABLE_ZERO_UPLOAD_JAVA_STACK",
    "MGL_GS_DIAG",
    "MGL_NO_STAGING_POOL",
    "MGL_STAGE_COPY_BACK_CPU",
    "MGL_SYNC_STRICT",
    "MGL_UNLOCKED_SKIP_PRESENT",
    "MGL_COMPAT_QUADS",
    "MGL_VAR_DBG",
    "MGL_ABLATE_GS_REBIND",
    "MGL_AIR_VERIFY",
    "MGL_AIR_VERIFY_FAIL",
    "MGL_CULL_DBG",
    "MGL_PERF_FILE",
    "MGL_EAGER_COMMIT",
    "MGL_V2_NATIVE_TESS",
    "MGL_MAILBOX_PRESENT",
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
    /* MGL_COMPAT_QUADS: default off, truthy. */
    const MGLEnvFlagId id = MGL_ENV_COMPAT_QUADS;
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
    /* MGL_AIR_VERIFY_FAIL: default on. */
    const MGLEnvFlagId id = MGL_ENV_AIR_VERIFY_FAIL;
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
    /* MGL_SYNC_STRICT: legacy getenv() != NULL, so "0" still sets. */
    const MGLEnvFlagId id = MGL_ENV_SYNC_STRICT;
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
    /* MGL_PERF_FILE: value override, read through mglEnvFlagValue. */
    const MGLEnvFlagId id = MGL_ENV_PERF_FILE;
    const char *name = mglEnvFlagName(id);

    reset_env(name);
    CHECK(mglEnvFlagValue(id) == NULL, "value flag is NULL when unset");
    CHECK(mglEnvFlagIsEnabled(id) == 0, "value flag reports not set");

    setenv(name, "/tmp/mgl_perf.log", 1);
    mgl_env_flag_cache_invalidate();
    const char *raw = mglEnvFlagValue(id);
    CHECK(raw != NULL && strcmp(raw, "/tmp/mgl_perf.log") == 0,
          "value flag returns the raw string");
    CHECK(mglEnvFlagIsEnabled(id) == 1, "value flag reports present");

    reset_env(name);
    CHECK(mglEnvFlagValue(id) == NULL, "value flag clears");
}

static void test_invalidation(void)
{
    /* A second read after setenv must stay cached until invalidate. */
    const MGLEnvFlagId id = MGL_ENV_AIR_VERIFY;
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
