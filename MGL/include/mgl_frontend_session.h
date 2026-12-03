/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * One parse + sema session shared by reflect, AIR codegen, and uniform seed.
 */

#ifndef MGL_FRONTEND_SESSION_H
#define MGL_FRONTEND_SESSION_H

#include <stddef.h>
#include <stdint.h>

#include "mgl_glsl_sema.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLFrontendSession {
    char *legacy_src; /* owned rewritten source, or NULL */
    const char *src;  /* points at legacy_src or the caller buffer */
    MGLTranslationUnit *tu;
    MGLIRModule mod;
    int stage;
    int ready;
    int allow_matching_redecl;
} MGLFrontendSession;

void mglFrontendSessionInit(MGLFrontendSession *s);
void mglFrontendSessionDestroy(MGLFrontendSession *s);
int mglFrontendSessionBuild(MGLFrontendSession *s, const char *src, int stage,
                            char *err, size_t err_cap);
MGLTranslationUnit *mglFrontendSessionStealTU(MGLFrontendSession *s);
int mglFrontendRewriteLegacy(const char *src, int stage, char **out,
                             char *err, size_t err_cap);
uint32_t mglFrontendIRBuiltinArrayCount(const MGLIRModule *mod,
                                        const char *name);
/* Non-zero when this stage declares a `sample`-qualified interface (the
 * `sample in` case that used to be found by scanning the source text). */
int mglFrontendStageUsesSampleInterpolation(const MGLIRModule *mod,
                                            const MGLTranslationUnit *tu);

/* Reference queries over a stage's parsed TU bodies (no source-text scan):
 * `name` may be qualified (the leaf is matched), `member` is matched as a
 * member field, optionally required to be rooted at `instance`. */
int mglFrontendStageReferencesName(const MGLTranslationUnit *tu,
                                   const char *name);
int mglFrontendStageReferencesMember(const MGLTranslationUnit *tu,
                                     const char *instance,
                                     const char *member);

/* Non-zero when this stage's IR or TU references builtin `name` (exact
 * replacement for source-text scans; see MGL_AIR_BUILTIN_* in
 * mgl_shader_abi.h). */
int mglFrontendBuiltinUsed(const MGLIRModule *mod,
                           const MGLTranslationUnit *tu,
                           const char *name);

uint32_t mglFrontendBuiltinArrayCount(const MGLIRModule *mod,
                                      const MGLTranslationUnit *tu,
                                      const char *name);


/* --- Merged from mgl_spirv_glsl.h --- */
/* Return codes for mglSpirvToGLSL. */
enum {
    MGL_SPIRV_OK = 0,
    MGL_SPIRV_ERR_UNSUPPORTED = 1, /* built without spirv-cross */
    MGL_SPIRV_ERR_PARSE = 2,
    MGL_SPIRV_ERR_ENTRY = 3,       /* entry point missing for stage */
    MGL_SPIRV_ERR_SPEC = 4,        /* unknown specialization constant id */
    MGL_SPIRV_ERR_COMPILE = 5,
    MGL_SPIRV_ERR_OOM = 6
};

/* Map GL shader type (GL_VERTEX_SHADER, …) to SpvExecutionModel. Returns -1
 * if type is unknown. */
int mglSpirvExecutionModelForGLType(unsigned gl_shader_type);

/* True if the module contains OpName / OpMemberName. */
int mglSpirvModuleHasNames(const uint32_t *words, size_t word_count);

/*
 * Cross-compile a SPIR-V module to OpenGL-style GLSL for one entry point.
 * On success *glsl_out is a malloc'd NUL-terminated string the caller frees.
 * err/err_len receive a short diagnostic when non-NULL.
 */
int mglSpirvToGLSL(const uint32_t *words, size_t word_count,
                   unsigned gl_shader_type, const char *entry_point,
                   const unsigned *spec_ids, const unsigned *spec_values,
                   unsigned num_specs, char **glsl_out, char *err,
                   size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_SESSION_H */
