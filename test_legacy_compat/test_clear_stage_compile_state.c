/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * clearStageCompileState harness (audit P6).
 *
 * Relinking a program (and discarding a saved executable) clears each stage's
 * compile state through clearStageCompileState.  It used to leave the TES
 * compute kernel behind -- metallib_bytes_tes_compute, its size and
 * mtl_function_compute -- so a relinked program could keep a function built
 * from the previous link (mgl_render_binding.cpp reloads it only when the
 * function is NULL).  Everything a stage owns must be gone afterwards.
 *
 * Build: see `make test-clear-stage-compile-state`.
 */

#include "mgl_program_reflection.h"
#include "mgl_render_api_program.h"

#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mgl_program_backend.h"

static int tests_run;
static int tests_passed;

#define CHECK(cond, label)                                       \
    do {                                                         \
        tests_run++;                                             \
        if (cond) {                                              \
            tests_passed++;                                      \
        } else {                                                 \
            printf("  [FAIL] %s\n", (label));                    \
        }                                                        \
    } while (0)

static void *retained_object(void)
{
    return (void *)CFStringCreateWithCString(NULL, "metal-object",
                                             kCFStringEncodingUTF8);
}

static unsigned char *bytes_of(size_t n)
{
    unsigned char *b = (unsigned char *)malloc(n);
    memset(b, 0xAB, n);
    return b;
}

static void attach_handles(struct MGLShaderModuleBackend *m,
                           MGLShaderVariantKey key, int with_library)
{
    struct MGLShaderVariantEntry *e = mglShaderModuleFindVariant(m, key);
    if (!e) return;
    e->mtl_function = retained_object();
    if (with_library) {
        e->mtl_library = retained_object();
    }
    e->state = MGL_VARIANT_STATE_LOADED;
}

int main(void)
{
    printf("clearStageCompileState harness (audit P6)\n");

    static Program program;
    memset(&program, 0, sizeof(program));
    const int stage = _TESS_EVALUATION_SHADER;
    MGLShaderModule *identity = &program.modules[stage];
    struct MGLShaderModuleBackend *m = mglProgramModuleBackend(&program, stage);

    const MGLShaderVariantKey kMain = mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u);
    const MGLShaderVariantKey kTess = mglShaderVariantKeyMake(MGL_VARIANT_TESS_CAPTURE, 0u);
    const MGLShaderVariantKey kCull = mglShaderVariantKeyMake(MGL_VARIANT_CULL_CAPTURE, 0u);
    const MGLShaderVariantKey kTesC = mglShaderVariantKeyMake(MGL_VARIANT_TES_COMPUTE, 0u);

    mglRenderProgramPublishVariantMetallib(&program, stage, kMain, bytes_of(16), 16);
    mglRenderProgramPublishVariantMetallib(&program, stage, kTess, bytes_of(8), 8);
    mglRenderProgramPublishVariantMetallib(&program, stage, kCull, bytes_of(8), 8);
    mglRenderProgramPublishVariantMetallib(&program, stage, kTesC, bytes_of(32), 32);
    identity->entry_point = strdup("main");
    m->needs_runtime_array_size_buffer = GL_TRUE;
    attach_handles(m, kMain, 1);
    attach_handles(m, kTess, 1);
    attach_handles(m, kCull, 1);
    attach_handles(m, kTesC, 0);

    clearStageCompileState(&program, stage);

    CHECK(!mglShaderModuleHasVariant(m, kMain) &&
              mglShaderModuleVariantSize(m, kMain) == 0,
          "the main metallib is gone");
    CHECK(!mglShaderModuleHasVariant(m, kTess) &&
              !mglShaderModuleHasVariant(m, kCull),
          "the capture variants are gone");
    CHECK(!mglShaderModuleHasVariant(m, kTesC) &&
              mglShaderModuleVariantSize(m, kTesC) == 0,
          "the TES compute metallib and its size are gone");
    CHECK(mglShaderModuleVariantFunction(m, kTesC) == NULL,
          "the TES compute function is released and cleared");
    CHECK(m->variants == NULL && m->variant_count == 0 && m->recipe == NULL,
          "every variant entry and recipe is cleared");
    CHECK(identity->entry_point == NULL && !m->needs_runtime_array_size_buffer,
          "entry point and the runtime-array flag are reset");

    CHECK(!mglShaderModuleHasVariant(mglProgramModuleView(&program, stage), kMain) &&
              !mglShaderModuleHasVariant(mglProgramModuleView(NULL, stage), kMain) &&
              !mglShaderModuleHasVariant(mglProgramModuleView(&program, -1), kMain),
          "a view of a cleared, missing or out-of-range stage reads as zero");

    clearStageCompileState(&program, stage);
    CHECK(1, "clearing an already-clear stage is harmless");
    clearStageCompileState(NULL, stage);
    clearStageCompileState(&program, -1);
    clearStageCompileState(&program, _MAX_SHADER_TYPES);
    CHECK(1, "a NULL program or out-of-range stage is ignored");

    mglRenderProgramPublishVariantMetallib(&program, stage, kMain, bytes_of(16), 16);
    attach_handles(m, kMain, 0);
    program.backend->pipeline_cache_instance_id = 7u;
    mglProgramBackendRelease(&program);
    CHECK(program.backend == NULL &&
              mglProgramBackendView(&program)->pipeline_cache_instance_id == 0u,
          "releasing the backend frees it and its state reads as zero");
    mglProgramBackendRelease(&program);
    mglProgramBackendRelease(NULL);
    CHECK(1, "releasing again, or a NULL program, is harmless");

    printf("test_clear_stage_compile_state: %d/%d passed\n", tests_passed,
           tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
