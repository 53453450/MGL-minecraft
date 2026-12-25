/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * mgl_glsl_sema.h
 * MGL - self-written GLSL frontend semantic analysis (see
 * docs/AIR_SHADER_BACKEND_DESIGN.md).  Pure C, depends on mgl_glsl_ast.h
 * and mgl_ir.h.
 *
 * M0.5/M1 scope: symbol tables, type resolution (MGLTypeSpec -> MGLIRType),
 * expression type checking with implicit conversions, and uniform/buffer
 * block layout computation.  Function overload resolution is limited to
 * a single definition match (generalized overloads land with the builtin
 * table in a later milestone).
 */

#ifndef MGL_GLSL_SEMA_H
#define MGL_GLSL_SEMA_H

#include "mgl_glsl_ast.h"
#include "mgl_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Error severity. */
typedef enum MGL_SemaErrorKind {
    MGL_SEMA_OK = 0,
    MGL_SEMA_ERR,              /* hard error: analysis aborted path */
    MGL_SEMA_WARN,             /* diagnostic only */
} MGLSemaErrorKind;

/* One semantic error, filled by mglGLSLSemanticCheck. */
typedef struct MGLSemaError {
    char *message;             /* heap-allocated */
    uint32_t line;
} MGLSemaError;

/* A compiled shader declaration (variable or function) as it will be
 * consumed by the M1 AIR backend.  This is the MGLIR "module" minimal
 * skeleton: one entry per global variable or function declaration. */
typedef struct MGLIRSymbol {
    char *name;                 /* owned */
    MGLIRType *type;            /* owned: variable/layout type */
    uint32_t qualifiers;        /* MGL_AST_Q_* */
    uint32_t layout;            /* MGL_AST_LAYOUT_* (interface block) */
    uint32_t matrix_major;      /* MGL_AST_MATRIX_* */
    uint32_t binding;           /* -1 if unspecified */
    uint32_t location;          /* -1 if unspecified */
    uint32_t index;             /* layout(index=N) dual-source, UINT32_MAX unspecified */
    uint32_t component;         /* layout(component), 0 if unspecified */
    int statically_used;        /* referenced in any function body */
    /* 1 = a uniform sampler that nothing reachable from main() reads (GL 4.6
     * §7.6: such a uniform is inactive).  Set by mglGLSLSemanticCheck; 0 for
     * every other symbol and whenever the shader has no main() to start from. */
    int unreferenced_sampler;
    /* 1 = a uniform sampler only read via samplerless builtins (texelFetch,
     * texelFetchOffset, textureSize, textureSamples, textureQueryLevels).
     * Occupies a Metal [[texture(N)]] slot without burning a [[sampler(N)]]
     * slot (Metal caps direct sampler slots at 16 per stage). */
    int no_sampler_state;
    int32_t  stream;            /* GS output stream, -1 if unspecified (0) */
    int32_t  xfb_buffer;        /* layout(xfb_buffer), -1 if unspecified */
    int32_t  xfb_offset;        /* layout(xfb_offset), -1 if unspecified */
    int32_t  xfb_stride;        /* layout(xfb_stride), -1 if unspecified */
    uint32_t offset;            /* block member offset / -1 */
    char *block_name;           /* owning anonymous block, or NULL */
    uint32_t block_member_index;/* member index within the block */
    /* 1 = declared as `uniform|buffer Block { ... } [inst]` (interface
     * block), not `struct S { ... }; uniform S s;` (default-block struct). */
    int is_interface_block;
    /* Image layout format string (static, from parser); NULL if N/A. */
    const char *image_format;
    int is_function;            /* 1 = function declaration */
    MGLIRType *return_type;     /* function return type */
    uint32_t param_count;
    MGLIRType **param_types;    /* owned array of copies */
    /* 1 = declared as `in|out Block { ... } [inst]`. */
    int is_io_block;
    /* 1 = flattened member of an anonymous interface block (global namespace);
     * 0 = member of a named block instance (accessed only as inst.field). */
    int is_anon_block_member;
    /* 1 = storage buffer or storage image is statically written in the shader
     * (assignment, ++/--, out/inout arg, atomic*, imageStore, imageAtomic*, or
     * non-readonly image passed to a user function). */
    int storage_written;
    /* 1 = r32f image is passed to imageAtomicExchange; backed as Metal R32Uint
     * with bitcast float<->uint in AIR because Metal lacks float texture atomics. */
    int uses_float_atomic;
} MGLIRSymbol;

/* Shader-level module produced by semantic analysis.  Layouts on
 * interface-block symbols carry computed member offsets. */
typedef struct MGLIRModule {
    MGLIRSymbol **symbols;
    uint32_t symbol_count;
    /* GLSL 4.0 subroutine metadata, borrowed from the translation unit. */
    const struct MGLSubroutineType *subroutine_types;
    uint32_t subroutine_type_count;
    int writes_frag_depth; /* 1 = gl_FragDepth statically written in shader */
} MGLIRModule;

/* The subroutine type whose uniform list contains `name`, or NULL. */
const struct MGLSubroutineType *mglIRSubroutineTypeForUniform(
    const MGLIRModule *module, const char *name);

/* Analyze a parsed translation unit.  Fills `module` with resolved/typed
 * global symbols (caller frees with mglIRModuleDestroy), and appends any
 * diagnostics to `errors` (caller frees each string).  Returns number of
 * hard errors (0 = clean).  `stage` is the AIR ABI stage (MGLShaderStage:
 * MGL_STAGE_VERTEX/FRAGMENT/COMPUTE/TESS_CONTROL/TESS_EVALUATION/GEOMETRY);
 * it drives tessellation/geometry builtins, gl_in[] sizing and layout
 * validation. */
int mglGLSLSemanticCheck(const MGLTranslationUnit *tu, int stage,
                         MGLIRModule *module,
                         MGLSemaError **errors,
                         uint32_t *error_count);

/* Link-time interface matching between a stage `a` and the stage `b` it
 * feeds directly (GL 4.6 §7.4.1): ordinary variables match by location when
 * both declare one, otherwise by name, and matched pairs must have identical
 * types and qualifiers; interface blocks match by block name and require
 * identical member lists and layout.  A statically used input of `b` without
 * a matching output of `a` is an error.  Returns the number of hard errors.
 * tess_cp_arrays: non-zero for TCS→TES — allow TCS out[N] vs TES
 * in[gl_MaxPatchVertices] (or unsized). */
int mglGLSLInterfaceCheck(const MGLIRModule *a, const MGLIRModule *b,
                          int tess_cp_arrays, MGLSemaError **errors,
                          uint32_t *error_count);

/* Link-time uniform / UBO name rules (GLSL 4.60 §4.4.5 / §4.3.5): anonymous
 * block members enter the global namespace; matched blocks must agree on
 * whether an instance name is present; the same identifier cannot name both a
 * plain uniform and an anonymous-block member, nor members of two blocks. */
int mglGLSLUniformLinkCheck(const MGLIRModule *a, const MGLIRModule *b,
                            MGLSemaError **errors, uint32_t *error_count);

void mglGLSLSemanticCheckDestroy(MGLSemaError *errors, uint32_t count);

void mglIRModuleDestroy(MGLIRModule *module);

#ifdef __cplusplus
}
#endif

#endif /* MGL_GLSL_SEMA_H */