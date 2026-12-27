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
 * mgl_glsl_sema.c
 * MGL - GLSL semantic analysis skeleton: symbol tables, type resolution
 * (MGLTypeSpec -> MGLIRType), expression type checking with implicit
 * conversions, uniform/buffer block layout.
 */

#include "mgl_glsl_sema.h"
#include "mgl_glsl_ast.h"
#include "mgl_glsl_parser.h"
#include "mgl_shader_abi.h"
#include "mgl_types_buffer.h" /* MAX_BINDABLE_BUFFERS */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* GL_MAX_ATOMIC_COUNTER_BUFFER_SIZE advertised by the GL implementation
 * (glm_params.c).  GL 4.6 §7.7.2 makes an offset that would grow the bound
 * buffer beyond this limit a compile-time error, which the pure frontend
 * must enforce without a context handle, so the value is mirrored here.
 * Keep the two in sync. */
#define MGL_SEMA_MAX_ATOMIC_COUNTER_BUFFER_SIZE 16384u
#define MGL_SEMA_MAX_PATCH_VERTICES 32u
/* Must match glm_limits.h TEXTURE_UNITS / glm_params.c advertised GL_MAX_* for layout(binding) range. */
#define MGL_SEMA_MAX_COMBINED_TEXTURE_IMAGE_UNITS 128u
#define MGL_SEMA_MAX_IMAGE_UNITS 16u
/* Must match glm_context.c GL_MAX_COMPUTE_WORK_GROUP_SIZE. */
#define MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_X 1024
#define MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_Y 1024
#define MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_Z 256

/* Comma-separated declarators (`int a, b;`) share one AST node chain via
 * next_declarator.  Struct / interface-block member lists store only the
 * head of each declaration; expand the chain when building IR types so
 * every name becomes a distinct member (CTS advanced-usage-sync). */
static uint32_t count_expanded_members(MGLDecl *const *members, uint32_t count)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < count; i++) {
        for (const MGLDecl *m = members[i]; m; m = m->next_declarator)
            n++;
    }
    return n;
}

static const MGLDecl *nth_expanded_member(MGLDecl *const *members,
                                          uint32_t count, uint32_t idx)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < count; i++) {
        for (const MGLDecl *m = members[i]; m; m = m->next_declarator) {
            if (n == idx)
                return m;
            n++;
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Diagnostics                                                         */
/* ------------------------------------------------------------------ */

typedef struct Sema {
    const MGLTranslationUnit *tu;
    int stage;              /* AIR ABI stage (MGLShaderStage) */
    MGLIRModule *module;
    MGLSemaError *errors;
    uint32_t error_count;
    uint32_t error_cap;
    /* cached gl_PerVertex struct type for gl_in[]/gl_out[] (M3) */
    MGLIRType *per_vertex;
    /* scratch types created by expression typing (check_expr etc.); the M0
     * module does not hold typed expression IR, so these have no owner.
     * Collected here and destroyed together at the end of the check. */
    MGLIRType **tmp_types;
    uint32_t tmp_count;
    uint32_t tmp_cap;
    /* GLSL 4.60 §4.4.2.3: per-binding default offset for atomic_uint
     * declarations (indexed by layout(binding=N); no declared maximum is
     * enforced by the spec, so indices beyond this table keep the counter
     * at its explicit offset only). */
    uint32_t ac_default_offset[128];
    /* Non-owning: active function return type and name while analyzing a body. */
    MGLIRType *cur_ret_type;
    const char *current_fn_name;
    /* Running byte offset for comma-separated declarators sharing xfb_offset. */
    int32_t comma_next_xfb_off;
    /* `x[i]` sub-arrays of arrays of arrays not yet consumed by an
     * enclosing index; expanded to array constructors after analysis. */
    struct AoaPartial *aoa_partials;
    uint32_t aoa_partial_count;
    uint32_t aoa_partial_cap;
    /* GLSL 1.30–4.60 §7.1: gl_ClipVertex and gl_ClipDistance are mutually
     * exclusive static writes in a vertex shader. */
    int writes_clip_vertex;
    int writes_clip_distance;
    /* Set while type-checking the object of a `.length` member access: a
     * subroutine uniform's only legal non-call use is `.length()` on an
     * arrayed uniform (GLSL 4.60 §6.1.2; CTS NegativeTest9 rejects plain
     * assignment/comparison of the uniform). */
    int subroutine_length_probe;
} Sema;

/* node is INDEX(x, row) where x is a flattened array of arrays and row
 * counts rows of the dimensions left after the first `consumed` ones. */
typedef struct AoaPartial {
    MGLExpr *node;
    uint32_t dims[MGLIR_MAX_ARRAY_DIMS];
    uint32_t dim_count;
    uint32_t consumed;
    char *elem_ctor;    /* constructor name of the innermost element */
} AoaPartial;

static MGLIRType *scratch_type(Sema *s, MGLIRType *t)
{
    if (!t || !s) {
        return t;
    }
    /* An array type owns its elem_type (mglIRTypeDestroy recurses); if
     * that element was tracked separately it would be freed twice. */
    if (t->kind == MGLIR_TYPE_ARRAY && t->elem_type) {
        for (uint32_t i = 0; i < s->tmp_count; i++) {
            if (s->tmp_types[i] == t->elem_type) {
                s->tmp_types[i] = s->tmp_types[--s->tmp_count];
                break;
            }
        }
    }
    if (s->tmp_count == s->tmp_cap) {
        uint32_t ncap = s->tmp_cap ? s->tmp_cap * 2 : 16;
        MGLIRType **n = (MGLIRType **)realloc(
            s->tmp_types, ncap * sizeof(MGLIRType *));
        if (!n) {
            return t;
        }
        s->tmp_types = n;
        s->tmp_cap = ncap;
    }
    s->tmp_types[s->tmp_count++] = t;
    return t;
}

static void scratch_destroy(Sema *s)
{
    for (uint32_t i = 0; i < s->tmp_count; i++) {
        mglIRTypeDestroy(s->tmp_types[i]);
    }
    free(s->tmp_types);
    s->tmp_types = NULL;
    s->tmp_count = s->tmp_cap = 0;
    for (uint32_t i = 0; i < s->aoa_partial_count; i++) {
        free(s->aoa_partials[i].elem_ctor);
    }
    free(s->aoa_partials);
    s->aoa_partials = NULL;
    s->aoa_partial_count = s->aoa_partial_cap = 0;
}

/* gl_PerVertex interface struct {vec4 gl_Position; float gl_PointSize;
 * float gl_ClipDistance[8]; float gl_CullDistance[8];}
 * used by gl_in[]/gl_out[] in TCS/TES/GS.  Each caller receives a NEW
 * struct (never shared/cached): the array type created by gl_in_out_array
 * owns it, and multiple arrays must not share one struct or the scratch
 * arena double-frees it at teardown. */
static MGLIRType *per_vertex_type(Sema *s)
{
    MGLIRType *pos = mglIRTypeVector(MGLIR_SCALAR_FLOAT, 4);
    MGLIRType *psz = mglIRTypeScalar(MGLIR_SCALAR_FLOAT);
    MGLIRType *clip = mglIRTypeArray(
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT);
    MGLIRType *cull = mglIRTypeArray(
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);
    MGLIRType *members[4] = { pos, psz, clip, cull };
    const char *names[4] = {
        "gl_Position", "gl_PointSize", "gl_ClipDistance", "gl_CullDistance"
    };
    MGLIRType *st = mglIRTypeStruct(members, names, 4, "gl_PerVertex");
    s->per_vertex = st; /* informational only; ownership follows the array */
    return st;
}

/* GLSL §7.4 built-in uniform struct types. */
static MGLIRType *depth_range_params_type(void)
{
    MGLIRType *members[3] = {
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
    };
    const char *names[3] = { "near", "far", "diff" };
    return mglIRTypeStruct(members, names, 3, "gl_DepthRangeParameters");
}

static MGLIRType *point_params_type(void)
{
    MGLIRType *members[7] = {
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
    };
    const char *names[7] = {
        "size",
        "sizeMin",
        "sizeMax",
        "fadeThresholdSize",
        "distanceConstantAttenuation",
        "distanceLinearAttenuation",
        "distanceQuadraticAttenuation",
    };
    return mglIRTypeStruct(members, names, 7, "gl_PointParameters");
}

/* M3: runtime-sized gl_in[]/gl_out[] interface array of gl_PerVertex. */
static MGLIRType *gl_in_out_array(Sema *s)
{
    MGLIRType *elem = per_vertex_type(s);
    return scratch_type(s, mglIRTypeRuntimeArray(elem));
}

static void sema_error(Sema *s, uint32_t line, const char *fmt, ...)
{
    if (s->error_count == s->error_cap) {
        uint32_t ncap = s->error_cap ? s->error_cap * 2 : 8;
        MGLSemaError *n = (MGLSemaError *)realloc(
            s->errors, ncap * sizeof(MGLSemaError));
        if (!n) {
            return;
        }
        s->errors = n;
        s->error_cap = ncap;
    }
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    s->errors[s->error_count].message = strdup(buf);
    s->errors[s->error_count].line = line;
    s->error_count++;
}

/* ------------------------------------------------------------------ */
/* Symbol table                                                        */
/* ------------------------------------------------------------------ */

/* Kind of a named entry. */
typedef enum SymKind {
    SYM_VARIABLE,
    SYM_FUNCTION,
    SYM_STRUCT,
} SymKind;

typedef struct Sym {
    char *name;             /* owned */
    SymKind kind;
    MGLIRType *type;        /* variable/parameter type */
    int type_owned;         /* 1 = this Sym owns `type` */
    MGLIRType *ret_type;    /* function return type (owned) */
    uint32_t param_count;
    MGLIRType **param_types; /* owned copies */
    uint32_t qualifiers;     /* MGL_AST_Q_* */
    const char *image_format; /* static; image layout format or NULL */
    MGLIRSymbol *ir;         /* module symbol of a global variable, or NULL */
    MGLIRSymbol *owner_ir;   /* owning interface block symbol for anon members */
    /* Member of an anonymous in/out block: a global interface variable that
     * has no `ir` of its own (the block's members are flattened into
     * separate module symbols). */
    int anon_block_member;
    uint8_t builtin_state_kind; /* 1=gl_DepthRange, 2=gl_Point, 3=gl_ClipPlane */
    struct Sym *next;        /* scope chain link */
    struct Sym *next_all;    /* global teardown chain link */
} Sym;

static void emit_builtin_state_uniform(Sema *s, Sym *sym);

static const MGLExpr *peel_lvalue_base(const MGLExpr *e)
{
    while (e && (e->kind == MGL_EXPR_MEMBER || e->kind == MGL_EXPR_INDEX)) {
        e = (e->kind == MGL_EXPR_MEMBER) ? e->u.member.object
                                         : e->u.index.object;
    }
    return e;
}

static void mark_sym_storage_written(const Sym *sym)
{
    if (!sym) return;
    if (sym->ir) {
        sym->ir->storage_written = 1;
    }
    if (sym->owner_ir) {
        sym->owner_ir->storage_written = 1;
    }
}

static int ir_type_contains_image(const MGLIRType *t)
{
    if (!t) return 0;
    if (t->kind == MGLIR_TYPE_IMAGE) return 1;
    if (t->kind == MGLIR_TYPE_ARRAY) {
        return ir_type_contains_image(t->elem_type);
    }
    if (t->kind == MGLIR_TYPE_STRUCT) {
        for (uint32_t i = 0; i < t->member_count; i++) {
            if (ir_type_contains_image(t->members[i])) return 1;
        }
    }
    return 0;
}

/* GLSL 4.60 §4.3.4: a global `in` (an input variable or a member of an
 * input block) is read-only.  A function parameter declared `in` is a
 * writable local; parameters carry no module symbol. */
static int sym_is_global_input(const Sym *sym)
{
    return (sym->qualifiers & MGL_AST_Q_IN) &&
           !(sym->qualifiers & MGL_AST_Q_OUT) &&
           (sym->ir != NULL || sym->anon_block_member);
}

/* Flat scope stack: entries push/pop at block boundaries.  `top` points at
 * the innermost scope; lookup walks the chain. */
typedef struct Scope {
    Sym *sym;
    struct Scope *parent;
} Scope;

typedef struct SymTab {
    Scope *top;
    struct Sym *all;        /* all declared names (leak-free teardown) */
} SymTab;

static Sym *sym_new(const char *name)
{
    Sym *s = (Sym *)calloc(1, sizeof(*s));
    if (s) {
        s->name = strdup(name);
    }
    return s;
}

/* Destroy a Sym that was never inserted into a symbol table (all members
 * are owned).  Inserted syms are reclaimed via symtab_destroy. */
static void sym_free(Sym *sym)
{
    if (!sym) {
        return;
    }
    free(sym->name);
    if (sym->ret_type) {
        mglIRTypeDestroy(sym->ret_type);
    }
    if (sym->param_types) {
        for (uint32_t i = 0; i < sym->param_count; i++) {
            if (sym->param_types[i]) {
                mglIRTypeDestroy(sym->param_types[i]);
            }
        }
        free(sym->param_types);
    }
    if (sym->type && sym->type_owned) {
        mglIRTypeDestroy(sym->type);
    }
    free(sym);
}

static int symtab_push(SymTab *t)
{
    Scope *sc = (Scope *)calloc(1, sizeof(*sc));
    if (!sc) {
        return -1;
    }
    sc->parent = t->top;
    t->top = sc;
    return 0;
}

static void symtab_pop(SymTab *t)
{
    if (t->top) {
        Scope *sc = t->top;
        t->top = sc->parent;
        free(sc);
    }
}

/* Look up a name in the current scope chain. */
static Sym *symtab_lookup(SymTab *t, const char *name)
{
    for (Scope *sc = t->top; sc; sc = sc->parent) {
        for (Sym *s = sc->sym; s; s = s->next) {
            if (strcmp(s->name, name) == 0) {
                return s;
            }
        }
    }
    return NULL;
}

/* Look up only in the innermost scope (redeclaration check). */
static Sym *symtab_lookup_local(SymTab *t, const char *name)
{
    if (!t->top) {
        return NULL;
    }
    for (Sym *s = t->top->sym; s; s = s->next) {
        if (strcmp(s->name, name) == 0) {
            return s;
        }
    }
    return NULL;
}

/* GLSL §3.6/§3.7: keywords, reserved words, and user-declared "gl_" names
 * (except legitimate global built-in redeclarations and legacy-compat injected
 * globals) are not valid user identifiers. */
static int is_allowed_gl_builtin_redecl(const char *n)
{
    static const char *const kExact[] = {
        "gl_BackColor",
        "gl_BackSecondaryColor",
        "gl_ClipDistance",
        "gl_ClipVertex",
        "gl_Color",
        "gl_CullDistance",
        "gl_Fog",
        "gl_FogCoord",
        "gl_FogFragCoord",
        "gl_FogParameters",
        "gl_FragColor",
        "gl_FragCoord",
        "gl_FragData",
        "gl_FragDepth",
        "gl_FrontColor",
        "gl_FrontFacing",
        "gl_FrontSecondaryColor",
        "gl_InvocationID",
        "gl_Layer",
        "gl_MultiTexCoord0",
        "gl_MultiTexCoord1",
        "gl_MultiTexCoord2",
        "gl_MultiTexCoord3",
        "gl_MultiTexCoord4",
        "gl_MultiTexCoord5",
        "gl_MultiTexCoord6",
        "gl_MultiTexCoord7",
        "gl_Normal",
        "gl_NormalMatrix",
        "gl_NormalScale",
        "gl_PerVertex",
        "gl_PointCoord",
        "gl_PointSize",
        "gl_Position",
        "gl_PrimitiveID",
        "gl_SampleMask",
        "gl_SecondaryColor",
        "gl_TessLevelInner",
        "gl_TessLevelOuter",
        "gl_TexCoord",
        "gl_Vertex",
        "gl_ViewportIndex",
        "gl_in",
        "gl_out",
    };
    static const char *const kPrefixes[] = {
        "gl_BackLightModelProduct",
        "gl_BackLightProduct",
        "gl_BackMaterial",
        "gl_ClipPlane",
        "gl_DepthRange",
        "gl_EyePlane",
        "gl_FrontLightModelProduct",
        "gl_FrontLightProduct",
        "gl_FrontMaterial",
        "gl_LightModel",
        "gl_LightSource",
        "gl_Max",
        "gl_ModelView",
        "gl_ObjectPlane",
        "gl_Point",
        "gl_Projection",
        "gl_TextureEnvColor",
        "gl_TextureMatrix",
    };
    for (size_t i = 0; i < sizeof(kExact) / sizeof(kExact[0]); i++) {
        if (strcmp(n, kExact[i]) == 0)
            return 1;
    }
    for (size_t i = 0; i < sizeof(kPrefixes) / sizeof(kPrefixes[0]); i++) {
        size_t pl = strlen(kPrefixes[i]);
        if (strncmp(n, kPrefixes[i], pl) == 0)
            return 1;
    }
    return 0;
}

static void check_user_ident(Sema *s, uint32_t line, const char *n,
                             int allow_gl_builtin)
{
    if (!n || !n[0])
        return;
    if (mglGLSLClassifyWord(s ? s->tu : NULL, n, strlen(n)) !=
        MGL_GLSL_WORD_IDENT) {
        sema_error(s, line, "illegal use of reserved identifier '%s'", n);
        return;
    }
    if (strncmp(n, "gl_", 3) == 0 &&
        (!allow_gl_builtin || !is_allowed_gl_builtin_redecl(n))) {
        sema_error(s, line, "illegal use of reserved identifier '%s'", n);
    }
}

static int symtab_insert(SymTab *t, Sym *s)
{
    if (!t->top) {
        return -1;
    }
    /* keep scope chain order: append */
    if (t->top->sym == NULL) {
        t->top->sym = s;
    } else {
        Sym *last = t->top->sym;
        while (last->next) {
            last = last->next;
        }
        last->next = s;
    }
    /* register in `all` for teardown (prepend) */
    s->next_all = t->all;
    t->all = s;
    return 0;
}

/* Move a symbol to the current scope (used when a prototype is later
 * defined; keeps symbol identity). */
static void symtab_destroy(SymTab *t)
{
    Sym *s = t->all;
    while (s) {
        Sym *n = s->next_all;
        free(s->name);
        if (s->type && s->type_owned) {
            mglIRTypeDestroy(s->type);
        }
        if (s->ret_type) {
            mglIRTypeDestroy(s->ret_type);
        }
        for (uint32_t i = 0; i < s->param_count; i++) {
            if (s->param_types && s->param_types[i]) {
                mglIRTypeDestroy(s->param_types[i]);
            }
        }
        free(s->param_types);
        free(s);
        s = n;
    }
    while (t->top) {
        Scope *sc = t->top;
        t->top = sc->parent;
        free(sc);
    }
    t->all = NULL;
}

/* ------------------------------------------------------------------ */
/* Type resolution: MGLTypeSpec -> MGLIRType                           */
/* ------------------------------------------------------------------ */

static MGLIRScalar ast_base_to_ir(uint32_t base)
{
    switch (base) {
    case MGL_AST_TYPE_BOOL:   return MGLIR_SCALAR_BOOL;
    case MGL_AST_TYPE_INT:    return MGLIR_SCALAR_INT;
    case MGL_AST_TYPE_UINT:   return MGLIR_SCALAR_UINT;
    case MGL_AST_TYPE_FLOAT:  return MGLIR_SCALAR_FLOAT;
    case MGL_AST_TYPE_DOUBLE: return MGLIR_SCALAR_DOUBLE;
    case MGL_AST_TYPE_INT64:  return MGLIR_SCALAR_INT64;
    case MGL_AST_TYPE_UINT64: return MGLIR_SCALAR_UINT64;
    case MGL_AST_TYPE_VOID:   return MGLIR_SCALAR_VOID;
    default:                  return MGLIR_SCALAR_VOID;
    }
}

/* Convert a sampler/image typename into MGLIRTexKind + storage + depth.
 * Returns 0 on success. */
static int parse_opaque_name(const char *name, size_t n, int is_sampler,
                             MGLIRTexKind *kind, MGLIRScalar *storage,
                             int *depth)
{
    /* Normalize "sampler2D" -> prefix "2d", suffix handled below. */
    const char *p = name;
    size_t len = n;
    int is_unsigned = 0;
    int is_signed = 0;
    int is_shadow = 0;
    if (len > 0 && p[0] == 'u' && is_sampler && len >= 8 &&
        memcmp(p, "usampler", 8) == 0) {
        is_unsigned = 1;
        p += 8;
        len -= 8;
    } else if (len > 0 && p[0] == 'i' && is_sampler && len >= 8 &&
               memcmp(p, "isampler", 8) == 0) {
        is_signed = 1;
        p += 8;
        len -= 8;
    } else if (len > 0 && p[0] == 's' && is_sampler && len >= 7 &&
               memcmp(p, "sampler", 7) == 0) {
        p += 7;
        len -= 7;
    } else if (len > 0 && p[0] == 'i' && !is_sampler && len >= 5 &&
               memcmp(p, "image", 5) == 0) {
        p += 5;
        len -= 5;
    } else if (len > 0 && p[0] == 'u' && !is_sampler && len >= 5 &&
               memcmp(p, "uimage", 6) == 0) {
        p += 6;
        len -= 6;
        is_unsigned = 1;
    } else if (len > 0 && p[0] == 'i' && !is_sampler && len >= 6 &&
               memcmp(p, "iimage", 6) == 0) {
        p += 6;
        len -= 6;
        is_signed = 1;
    } else {
        return -1;
    }
    int dims = 0;
    int is_rect = 0;
    /* Optional '2D'|'3D'|'Cube'|'1D' */
    if (len >= 2 && (p[0] == '2' && p[1] == 'D')) {
        dims = 2;
        p += 2;
        len -= 2;
        if (len >= 4 && memcmp(p, "Rect", 4) == 0) {
            is_rect = 1;
            p += 4;
            len -= 4;
        }
    } else if (len >= 2 && (p[0] == '3' && p[1] == 'D')) {
        dims = 3;
        p += 2;
        len -= 2;
    } else if (len >= 4 && memcmp(p, "Cube", 4) == 0) {
        dims = 4;
        p += 4;
        len -= 4;
    } else if (len >= 2 && (p[0] == '1' && p[1] == 'D')) {
        dims = 1;
        p += 2;
        len -= 2;
    } else if (len >= 6 && memcmp(p, "Buffer", 6) == 0) {
        dims = 5;
        p += 6;
        len -= 6;
    }
    int is_ms = 0;
    if (len >= 2 && memcmp(p, "MS", 2) == 0) {
        is_ms = 1;
        p += 2;
        len -= 2;
    }
    int is_array = 0;
    if (len >= 5 && memcmp(p, "Array", 5) == 0) {
        is_array = 1;
        p += 5;
        len -= 5;
    }
    if (len >= 6 && memcmp(p, "Shadow", 6) == 0) {
        is_shadow = 1;
        p += 6;
        len -= 6;
    }
    switch (dims) {
    case 1:  *kind = is_array ? MGLIR_TEX_1D_ARRAY : MGLIR_TEX_1D; break;
    case 2:  *kind = is_rect ? MGLIR_TEX_2D_RECT
                              : (is_ms && is_array ? MGLIR_TEX_2D_MS_ARRAY
                                  : is_ms ? MGLIR_TEX_2D_MS
                                  : is_array ? MGLIR_TEX_2D_ARRAY
                                  : MGLIR_TEX_2D); break;
    case 3:  *kind = MGLIR_TEX_3D; break;
    case 4:  *kind = is_array ? MGLIR_TEX_CUBE_ARRAY : MGLIR_TEX_CUBE; break;
    case 5:  *kind = MGLIR_TEX_BUFFER; break;
    default: return -1;
    }
    if (is_signed) {
        *storage = MGLIR_SCALAR_INT;
    } else if (is_unsigned) {
        *storage = MGLIR_SCALAR_UINT;
    } else {
        *storage = MGLIR_SCALAR_FLOAT;
    }
    *depth = is_shadow;
    return 0;
}

static MGLIRType *ir_type_clone(const MGLIRType *src)
{
    if (!src) {
        return NULL;
    }
    MGLIRType *t = (MGLIRType *)calloc(1, sizeof(*t));
    if (!t) {
        return NULL;
    }
    *t = *src;
    t->elem_type = NULL;
    t->members = NULL;
    t->member_names = NULL;
    t->member_offsets = NULL;
    /* Layout metadata is derived from the cloned tree.  Carrying the source
     * cache across a clone marks offsets as valid before the clone has been
     * laid out and can also mix std140/std430 results. */
    memset(&t->layout, 0, sizeof(t->layout));
    t->layout_valid = 0;
    t->layout_standard = MGLIR_LAYOUT_NONE;
    memset(t->layout_cache, 0, sizeof(t->layout_cache));
    t->name = src->name ? strdup(src->name) : NULL;
    if (src->name && !t->name) {
        free(t);
        return NULL;
    }
    switch (src->kind) {
    case MGLIR_TYPE_ARRAY:
        t->elem_type = ir_type_clone(src->elem_type);
        if (!t->elem_type) {
            free(t);
            return NULL;
        }
        break;
    case MGLIR_TYPE_STRUCT: {
        t->member_names = NULL;
        t->members = (MGLIRType **)calloc(src->member_count, sizeof(MGLIRType *));
        t->member_names = (char **)calloc(src->member_count, sizeof(char *));
        if (!t->members || !t->member_names) {
            free(t->members);
            free(t->member_names);
            free(t);
            return NULL;
        }
        for (uint32_t i = 0; i < src->member_count; i++) {
            t->members[i] = ir_type_clone(src->members[i]);
            t->member_names[i] =
                src->member_names[i] ? strdup(src->member_names[i]) : NULL;
            if (src->member_names[i] && !t->member_names[i]) {
                for (uint32_t j = 0; j <= i; j++) {
                    mglIRTypeDestroy(t->members[j]);
                }
                free(t->member_names);
                free(t->members);
                free(t);
                return NULL;
            }
            if (!t->members[i]) {
                for (uint32_t j = 0; j < i; j++) {
                    mglIRTypeDestroy(t->members[j]);
                }
                free(t->member_names);
                free(t->members);
                free(t);
                return NULL;
            }
        }
        break;
    }
    default:
        break;
    }
    return t;
}

/* Arrays of arrays (GLSL 4.60 §4.1.9) are typed as one flat array in
 * element order (innermost dimension fastest, which is also the buffer
 * layout); aoa_dims keeps the declared shape.  Takes ownership of elem. */
static MGLIRType *aoa_array_type(MGLIRType *elem, const uint32_t *dims,
                                 uint32_t n)
{
    if (n == 1) {
        return mglIRTypeArray(elem, dims[0]);
    }
    uint64_t count = 1;
    for (uint32_t i = 0; i < n; i++) {
        count *= dims[i];
    }
    if (n > MGLIR_MAX_ARRAY_DIMS || count == 0 || count > UINT32_MAX) {
        mglIRTypeDestroy(elem);
        return NULL;
    }
    MGLIRType *t = mglIRTypeArray(elem, (uint32_t)count);
    if (t) {
        memcpy(t->aoa_dims, dims, n * sizeof(uint32_t));
        t->aoa_dim_count = n;
    }
    return t;
}

/* Array type left after indexing the first `consumed` dimensions of an
 * element type with dimensions `dims`. */
static MGLIRType *aoa_drop_type(Sema *s, const MGLIRType *elem,
                                const uint32_t *dims, uint32_t dim_count,
                                uint32_t consumed)
{
    MGLIRType *e = ir_type_clone(elem);
    if (!e) {
        return NULL;
    }
    return scratch_type(s, aoa_array_type(e, dims + consumed,
                                          dim_count - consumed));
}

static int aoa_shape_equal(const MGLIRType *a, const MGLIRType *b)
{
    return a->aoa_dim_count == b->aoa_dim_count &&
           memcmp(a->aoa_dims, b->aoa_dims,
                  a->aoa_dim_count * sizeof(uint32_t)) == 0;
}


static MGLIRType *resolve_type_spec(Sema *s, SymTab *tab, const MGLTypeSpec *ts);
static MGLIRType *resolve_decl_type(Sema *s, SymTab *tab, const MGLDecl *d);
static MGLIRType *subroutine_uniform_call_type(Sema *s, SymTab *tab, const char *name);
static int builtin_type_spec(const MGLTranslationUnit *tu, const char *name,
                             MGLTypeSpec *ts);

/* GLSL 4.0: `g(args)` with g a subroutine uniform dispatches over the
 * implementations of its type; the expression's type is the signature's
 * return type.  Returns NULL when the name is not a subroutine uniform. */
static const MGLSubroutineType *subroutine_type_for_uniform(Sema *s,
                                                            const char *name)
{
    if (!s->tu || !name) {
        return NULL;
    }
    for (uint32_t i = 0; i < s->tu->subroutine_type_count; i++) {
        const MGLSubroutineType *st = &s->tu->subroutine_types[i];
        for (uint32_t k = 0; k < st->uniform_count; k++) {
            if (st->uniforms[k] && strcmp(st->uniforms[k], name) == 0) {
                return st;
            }
        }
    }
    return NULL;
}

static MGLIRType *subroutine_uniform_call_type(Sema *s, SymTab *tab,
                                               const char *name)
{
    const MGLSubroutineType *st = subroutine_type_for_uniform(s, name);
    if (!st) {
        return NULL;
    }
    MGLIRType *ret = st->ret_type ? resolve_type_spec(s, tab, st->ret_type)
                                  : mglIRTypeScalar(MGLIR_SCALAR_VOID);
    if (ret && st->ret_array_size > 0u) {
        /* `subroutine mat2[2] T(...)`: a call through the uniform evaluates
         * to the array (GLSL 4.20 array returns; CTS FunctionalTest1_2). */
        MGLIRType *arr = mglIRTypeArray(ret, st->ret_array_size);
        if (arr) ret = arr;
    }
    return ret;
}


/* Apply block/member matrix major to every matrix in a (possibly nested)
 * type tree.  Named struct types are cloned per use, so mutating the
 * clone does not affect other blocks that share the same struct name. */
static void apply_matrix_major(MGLIRType *t, uint32_t major)
{
    if (!t || (major != MGL_AST_MATRIX_ROW_MAJOR &&
               major != MGL_AST_MATRIX_COL_MAJOR)) {
        return;
    }
    switch (t->kind) {
    case MGLIR_TYPE_MATRIX:
        t->row_major = (major == MGL_AST_MATRIX_ROW_MAJOR) ? 1u : 0u;
        break;
    case MGLIR_TYPE_ARRAY:
        apply_matrix_major(t->elem_type, major);
        break;
    case MGLIR_TYPE_STRUCT:
        for (uint32_t i = 0; i < t->member_count; i++) {
            apply_matrix_major(t->members[i], major);
        }
        break;
    default:
        break;
    }
}

/* Wrap t in the declarator's array dimensions.  A first analysis of an
 * array of arrays flattens d->array_dims to the element count and keeps
 * the declared shape in d->aoa_dims, so the backend (which reads
 * array_dims) and later re-analysis of the same AST see one flat array. */
static MGLIRType *apply_decl_array_dims(Sema *s, const MGLDecl *d,
                                        MGLIRType *t)
{
    if (d->aoa_dim_count > 1) {
        return aoa_array_type(t, d->aoa_dims, d->aoa_dim_count);
    }
    /* The outer dimension of per-vertex arrayed I/O is consumed by the
     * tessellation / geometry I/O lowering, which expects nested arrays. */
    if (d->array_count > 1 && (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) &&
        (s->stage == MGL_STAGE_TESS_CONTROL ||
         s->stage == MGL_STAGE_TESS_EVALUATION ||
         s->stage == MGL_STAGE_GEOMETRY)) {
        for (uint32_t i = d->array_count; i > 0; i--) {
            MGLIRType *arr = mglIRTypeArray(t, d->array_dims[i - 1]);
            if (!arr) {
                mglIRTypeDestroy(t);
                return NULL;
            }
            t = arr;
        }
        return t;
    }
    if (d->array_count > 1) {
        /* GLSL 4.30+ allows an unsized outermost dimension on an initialized
         * array of arrays, e.g. `const float DitherPattern[][4] = { ... };`. */
        if (d->array_dims[0] == 0 && d->init &&
            d->init->kind == MGL_EXPR_INIT_LIST &&
            d->init->u.init_list.arg_count > 0) {
            ((MGLDecl *)d)->array_dims[0] = d->init->u.init_list.arg_count;
        }
        for (uint32_t i = 0; i < d->array_count; i++) {
            if (d->array_dims[i] == 0) {
                sema_error(s, d->line,
                           "unsized dimension in array of arrays '%s' is "
                           "not supported", d->name ? d->name : "");
                mglIRTypeDestroy(t);
                return NULL;
            }
        }
        MGLIRType *arr = aoa_array_type(t, d->array_dims, d->array_count);
        uint32_t *dims = (uint32_t *)malloc(d->array_count * sizeof(uint32_t));
        if (!arr || !dims) {
            if (!arr) {
                sema_error(s, d->line, "array of arrays '%s' is too large",
                           d->name ? d->name : "");
            }
            mglIRTypeDestroy(arr);
            free(dims);
            return NULL;
        }
        MGLDecl *mut = (MGLDecl *)d;
        memcpy(dims, d->array_dims, d->array_count * sizeof(uint32_t));
        mut->aoa_dims = dims;
        mut->aoa_dim_count = d->array_count;
        mut->array_dims[0] = arr->array_size;
        mut->array_count = 1;
        return arr;
    }
    if (d->array_count == 1) {
        MGLIRType *arr = mglIRTypeArray(t, d->array_dims[0]);
        if (!arr) {
            mglIRTypeDestroy(t);
        }
        return arr;
    }
    return t;
}

/* Resolve a single declarator (type + array dims) into an IR type.
 * `inherited_major` is the enclosing block/struct default
 * (MGL_AST_MATRIX_*), overridden by an explicit member layout. */
static MGLIRType *resolve_decl_type_major(Sema *s, SymTab *tab,
                                          const MGLDecl *d,
                                          uint32_t inherited_major)
{
    MGLIRType *t = NULL;
    /* A subroutine uniform holds an implementation index: uint storage, with
     * the subroutine type name kept as metadata on the translation unit.
     * `subroutine uniform T g[2];` is an array of indices, so the declarator's
     * array dimensions still apply (GL 4.6 §7.10: one location per element). */
    if (d && (d->qualifiers & MGL_AST_Q_SUBROUTINE_UNIFORM)) {
        return apply_decl_array_dims(s, d,
                                     mglIRTypeScalar(MGLIR_SCALAR_UINT));
    }
    /* Inline / interface-block struct body on the declarator:
     * `out struct { … } name;`, `in Block { … } inst;`, or a second
     * `out Block { … }` that reuses the block name with different
     * members (GLSL allows in/out blocks to share a name). Prefer the
     * declarator's members over a prior SYM_STRUCT of the same name. */
    if (d->type && d->type->base == MGL_AST_TYPE_STRUCT &&
        !d->type->struct_def &&
        d->struct_members && d->struct_member_count > 0) {
        uint32_t n =
            count_expanded_members(d->struct_members, d->struct_member_count);
        MGLIRType **members = (MGLIRType **)calloc(n, sizeof(MGLIRType *));
        const char **names = (const char **)calloc(n, sizeof(char *));
        if (!members || !names) {
            free(members);
            free(names);
            return NULL;
        }
        /* Resolve the block's matrix major before members so
         * layout(row_major) buffer; / block-level row_major reaches
         * matrices inside the block (GL 4.6 §4.4.5). */
        uint32_t block_major = d->matrix_major;
        if (block_major == MGL_AST_MATRIX_DEFAULT)
            block_major = inherited_major;
        for (uint32_t i = 0; i < n; i++) {
            const MGLDecl *m = nth_expanded_member(
                d->struct_members, d->struct_member_count, i);
            if (!m) {
                for (uint32_t j = 0; j < i; j++)
                    mglIRTypeDestroy(members[j]);
                free(members);
                free(names);
                return NULL;
            }
            members[i] = resolve_decl_type_major(s, tab, m, block_major);
            names[i] = m->name;
            if (!members[i]) {
                for (uint32_t j = 0; j < i; j++) {
                    mglIRTypeDestroy(members[j]);
                }
                free(members);
                free(names);
                return NULL;
            }
        }
        /* Keep the interface-block type name (`uniform GOKU {…} goku;`) so
         * reflection can report GL block names via GetUniformBlockIndex. */
        t = mglIRTypeStruct(members, names, n, d->type->name);
        free(members);
        free(names);
        if (!t) {
            return NULL;
        }
        /* Members already received block_major; still apply in case the
         * block type itself is a matrix (should not happen) and keep
         * nested clones consistent. */
        apply_matrix_major(t, block_major);
        return apply_decl_array_dims(s, d, t);
    } else {
        t = resolve_type_spec(s, tab, d->type);
        if (!t) {
            return NULL;
        }
    }
    uint32_t major = d->matrix_major;
    if (major == MGL_AST_MATRIX_DEFAULT)
        major = inherited_major;
    apply_matrix_major(t, major);
    return apply_decl_array_dims(s, d, t);
}

static MGLIRType *resolve_decl_type(Sema *s, SymTab *tab, const MGLDecl *d)
{
    /* A subroutine uniform holds an implementation index, not a value of the
     * subroutine type: it is a plain uint as far as storage and the uniform
     * block are concerned.  The type name itself is metadata (which
     * implementations it may select), recorded on the translation unit.
     * Arrayed uniforms keep their dimensions (`g[2]` is two locations). */
    if (d && (d->qualifiers & MGL_AST_Q_SUBROUTINE_UNIFORM)) {
        return apply_decl_array_dims(s, d,
                                     mglIRTypeScalar(MGLIR_SCALAR_UINT));
    }
    return resolve_decl_type_major(s, tab, d, MGL_AST_MATRIX_DEFAULT);
}

static MGLIRType *resolve_type_spec(Sema *s, SymTab *tab, const MGLTypeSpec *ts)
{
    if (!ts) {
        return NULL;
    }
    MGLIRScalar sc = ast_base_to_ir(ts->base);
    switch (ts->base) {
    case MGL_AST_TYPE_VOID:
        return mglIRTypeScalar(MGLIR_SCALAR_VOID);
    case MGL_AST_TYPE_BOOL:
    case MGL_AST_TYPE_INT:
    case MGL_AST_TYPE_UINT:
    case MGL_AST_TYPE_FLOAT:
    case MGL_AST_TYPE_DOUBLE:
    case MGL_AST_TYPE_INT64:
    case MGL_AST_TYPE_UINT64: {
        MGLIRType *t = mglIRTypeScalar(sc);
        if (!t) {
            return NULL;
        }
        if (ts->vec_size) {
            MGLIRType *v = mglIRTypeVector(sc, (uint32_t)ts->vec_size);
            mglIRTypeDestroy(t);
            return v;
        }
        if (ts->mat_cols) {
            MGLIRType *m = mglIRTypeMatrix(sc, (uint32_t)ts->mat_cols,
                                           (uint32_t)ts->mat_rows);
            mglIRTypeDestroy(t);
            return m;
        }
        return t;
    }
    case MGL_AST_TYPE_STRUCT: {
        if (ts->struct_def) {
            /* inline struct definition */
            uint32_t n = count_expanded_members(
                ts->struct_def->struct_members,
                ts->struct_def->struct_member_count);
            MGLIRType **members = (MGLIRType **)calloc(n, sizeof(MGLIRType *));
            const char **names = (const char **)calloc(n, sizeof(char *));
            if (!members || !names) {
                free(members);
                free(names);
                return NULL;
            }
            for (uint32_t i = 0; i < n; i++) {
                const MGLDecl *m = nth_expanded_member(
                    ts->struct_def->struct_members,
                    ts->struct_def->struct_member_count, i);
                if (!m) {
                    for (uint32_t j = 0; j < i; j++)
                        mglIRTypeDestroy(members[j]);
                    free(members);
                    free(names);
                    return NULL;
                }
                members[i] = resolve_decl_type(s, tab, m);
                names[i] = m->name;
                if (!members[i]) {
                    for (uint32_t j = 0; j < i; j++) {
                        mglIRTypeDestroy(members[j]);
                    }
                    free(members);
                    free(names);
                    return NULL;
                }
            }
            MGLIRType *t = mglIRTypeStruct(members, names, n, ts->name);
            free(members);
            free(names);
            return t;
        }
        if (ts->name) {
            Sym *st = symtab_lookup(tab, ts->name);
            if (!st || st->kind != SYM_STRUCT) {
                sema_error(s, ts->struct_def ? ts->struct_def->line : 0,
                           "unknown struct type '%s'", ts->name);
                return NULL;
            }
            /* clone the struct type (member layouts are per-instance) */
            return ir_type_clone(st->type);
        }
        return NULL;
    }
    case MGL_AST_TYPE_SAMPLER:
    case MGL_AST_TYPE_IMAGE: {
        if (!ts->name) {
            return NULL;
        }
        MGLIRTexKind kind;
        MGLIRScalar storage;
        int depth;
        if (parse_opaque_name(ts->name, strlen(ts->name),
                              ts->base == MGL_AST_TYPE_SAMPLER,
                              &kind, &storage, &depth) != 0) {
            sema_error(s, 0, "unsupported opaque type '%s'", ts->name);
            return NULL;
        }
        if (ts->base == MGL_AST_TYPE_SAMPLER) {
            return mglIRTypeSampler(kind, storage, depth);
        }
        return mglIRTypeImage(kind, storage, 0);
    }
    case MGL_AST_TYPE_ATOMIC_UINT:
        return mglIRTypeAtomicCounter();
    default:
        return NULL;
    }
}

/* ------------------------------------------------------------------ */
/* Expression type checking                                            */
/* ------------------------------------------------------------------ */

static MGLIRType *check_expr(Sema *s, SymTab *tab, const MGLExpr *e);

/* Constructor name for desugaring `{...}` initializer lists into T(...) /
 * T[](...) calls that the existing sema/codegen paths already handle. */
static char *ctor_name_for_type(const MGLIRType *t)
{
    char buf[64];
    if (!t) {
        return NULL;
    }
    switch (t->kind) {
    case MGLIR_TYPE_SCALAR:
        switch (t->scalar) {
        case MGLIR_SCALAR_BOOL: return strdup("bool");
        case MGLIR_SCALAR_INT: return strdup("int");
        case MGLIR_SCALAR_UINT: return strdup("uint");
        case MGLIR_SCALAR_FLOAT: return strdup("float");
        case MGLIR_SCALAR_DOUBLE: return strdup("double");
        default: return NULL;
        }
    case MGLIR_TYPE_VECTOR: {
        const char *pfx = "vec";
        if (t->scalar == MGLIR_SCALAR_INT) {
            pfx = "ivec";
        } else if (t->scalar == MGLIR_SCALAR_UINT) {
            pfx = "uvec";
        } else if (t->scalar == MGLIR_SCALAR_BOOL) {
            pfx = "bvec";
        } else if (t->scalar == MGLIR_SCALAR_DOUBLE) {
            pfx = "dvec";
        }
        snprintf(buf, sizeof(buf), "%s%u", pfx, t->cols);
        return strdup(buf);
    }
    case MGLIR_TYPE_MATRIX:
        if (t->cols == t->rows) {
            snprintf(buf, sizeof(buf), "mat%u", t->cols);
        } else {
            snprintf(buf, sizeof(buf), "mat%ux%u", t->cols, t->rows);
        }
        return strdup(buf);
    case MGLIR_TYPE_STRUCT:
        return t->name ? strdup(t->name) : NULL;
    default:
        return NULL;
    }
}

/* GLSL 4.20 initializer lists reject bool↔numeric mixing (negative CTS),
 * but still allow the same numeric promotions constructors do (int/uint→float),
 * which length_of_vector_and_matrix and similar tests rely on. */
static int init_list_scalar_ok(MGLIRScalar have, MGLIRScalar want)
{
    if (have == want) {
        return 1;
    }
    if (have == MGLIR_SCALAR_BOOL || want == MGLIR_SCALAR_BOOL) {
        return 0;
    }
    if (want == MGLIR_SCALAR_FLOAT &&
        (have == MGLIR_SCALAR_INT || have == MGLIR_SCALAR_UINT)) {
        return 1;
    }
    if (want == MGLIR_SCALAR_DOUBLE &&
        (have == MGLIR_SCALAR_INT || have == MGLIR_SCALAR_UINT ||
         have == MGLIR_SCALAR_FLOAT)) {
        return 1;
    }
    if ((want == MGLIR_SCALAR_INT || want == MGLIR_SCALAR_UINT) &&
        (have == MGLIR_SCALAR_INT || have == MGLIR_SCALAR_UINT)) {
        return 1;
    }
    return 0;
}

/* Rewrite a curly-brace initializer list into a typed constructor call.
 * Nested lists are rewritten against the expected element/column/member
 * type.  Non-list expressions are returned unchanged. */
static MGLExpr *rewrite_initializer(Sema *s, SymTab *tab, MGLExpr *e,
                                    MGLIRType *expected)
{
    uint32_t i;
    MGLExpr *call;
    char *cname;
    (void)tab;
    if (!e || !expected) {
        return e;
    }
    if (e->kind != MGL_EXPR_INIT_LIST) {
        return e;
    }

    if (expected->kind == MGLIR_TYPE_ARRAY && expected->aoa_dim_count > 1) {
        uint32_t n = expected->aoa_dim_count;
        if (expected->aoa_dims[0] != e->u.init_list.arg_count) {
            sema_error(s, e->line,
                       "initializer list has %u element(s), expected %u",
                       e->u.init_list.arg_count, expected->aoa_dims[0]);
            return e;
        }
        MGLIRType *sub = aoa_drop_type(s, expected->elem_type,
                                       expected->aoa_dims, n, 1);
        if (!sub) {
            return e;
        }
        for (i = 0; i < e->u.init_list.arg_count; i++) {
            e->u.init_list.args[i] =
                rewrite_initializer(s, tab, e->u.init_list.args[i], sub);
        }
        cname = ctor_name_for_type(expected->elem_type);
        call = (MGLExpr *)calloc(1, sizeof(*call));
        uint32_t *dims = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (!cname || !call || !dims) {
            free(cname);
            free(call);
            free(dims);
            sema_error(s, e->line,
                       "cannot form constructor for array initializer list");
            return e;
        }
        memcpy(dims, expected->aoa_dims, n * sizeof(uint32_t));
        call->kind = MGL_EXPR_CALL;
        call->line = e->line;
        call->u.call.name = cname;
        call->u.call.is_array_ctor = 1;
        call->u.call.array_ctor_size = dims[0];
        call->u.call.array_ctor_dims = dims;
        call->u.call.array_ctor_dim_count = n;
        call->u.call.args = e->u.init_list.args;
        call->u.call.arg_count = e->u.init_list.arg_count;
        e->u.init_list.args = NULL;
        e->u.init_list.arg_count = 0;
        free(e);
        return call;
    }

    if (expected->kind == MGLIR_TYPE_ARRAY) {
        MGLIRType *elem = expected->elem_type;
        if (!elem) {
            sema_error(s, e->line, "invalid array type for initializer list");
            return e;
        }
        if (expected->array_size != 0 &&
            expected->array_size != e->u.init_list.arg_count) {
            sema_error(s, e->line,
                       "initializer list has %u element(s), expected %u",
                       e->u.init_list.arg_count, expected->array_size);
            return e;
        }
        for (i = 0; i < e->u.init_list.arg_count; i++) {
            e->u.init_list.args[i] =
                rewrite_initializer(s, tab, e->u.init_list.args[i], elem);
        }
        cname = ctor_name_for_type(elem);
        if (!cname) {
            sema_error(s, e->line,
                       "cannot form constructor for array initializer list");
            return e;
        }
        call = (MGLExpr *)calloc(1, sizeof(*call));
        if (!call) {
            free(cname);
            return e;
        }
        call->kind = MGL_EXPR_CALL;
        call->line = e->line;
        call->u.call.name = cname;
        call->u.call.is_array_ctor = 1;
        call->u.call.array_ctor_size = expected->array_size;
        call->u.call.args = e->u.init_list.args;
        call->u.call.arg_count = e->u.init_list.arg_count;
        e->u.init_list.args = NULL;
        e->u.init_list.arg_count = 0;
        free(e);
        return call;
    }

    if (expected->kind == MGLIR_TYPE_MATRIX) {
        uint32_t ncols = expected->cols;
        uint32_t nrows = expected->rows;
        uint32_t argc = e->u.init_list.arg_count;
        if (argc == ncols) {
            MGLIRType *col =
                scratch_type(s, mglIRTypeVector(expected->scalar, nrows));
            for (i = 0; i < argc; i++) {
                e->u.init_list.args[i] = rewrite_initializer(
                    s, tab, e->u.init_list.args[i], col);
            }
        } else if (argc != ncols * nrows) {
            sema_error(s, e->line,
                       "matrix initializer list has %u element(s), "
                       "expected %u columns or %u scalars",
                       argc, ncols, ncols * nrows);
            return e;
        } else {
            /* Flat scalar fill: reject bool↔numeric; allow int/uint→float. */
            for (i = 0; i < argc; i++) {
                MGLExpr *a = e->u.init_list.args[i];
                MGLIRType *at;
                if (!a || a->kind == MGL_EXPR_INIT_LIST) {
                    continue;
                }
                at = check_expr(s, tab, a);
                if (!at || !init_list_scalar_ok(at->scalar, expected->scalar)) {
                    sema_error(s, e->line,
                               "initializer list element type mismatch");
                    return e;
                }
            }
        }
        /* argc == ncols * nrows: leave scalars for mat(C*R) constructor. */
        cname = ctor_name_for_type(expected);
        if (!cname) {
            return e;
        }
        call = (MGLExpr *)calloc(1, sizeof(*call));
        if (!call) {
            free(cname);
            return e;
        }
        call->kind = MGL_EXPR_CALL;
        call->line = e->line;
        call->u.call.name = cname;
        call->u.call.args = e->u.init_list.args;
        call->u.call.arg_count = argc;
        e->u.init_list.args = NULL;
        e->u.init_list.arg_count = 0;
        free(e);
        return call;
    }

    if (expected->kind == MGLIR_TYPE_VECTOR ||
        expected->kind == MGLIR_TYPE_SCALAR) {
        /* Reject bool in numeric lists (negative CTS); allow int/uint→float
         * like constructors (length_of_vector_and_matrix). */
        for (i = 0; i < e->u.init_list.arg_count; i++) {
            MGLExpr *a = e->u.init_list.args[i];
            MGLIRType *at;
            if (!a) {
                continue;
            }
            if (a->kind == MGL_EXPR_INIT_LIST) {
                MGLIRType *leaf = scratch_type(
                    s, mglIRTypeScalar(expected->scalar));
                e->u.init_list.args[i] =
                    rewrite_initializer(s, tab, a, leaf);
                continue;
            }
            at = check_expr(s, tab, a);
            if (!at || !init_list_scalar_ok(at->scalar, expected->scalar)) {
                sema_error(s, e->line,
                           "initializer list element type mismatch");
                return e;
            }
        }
        cname = ctor_name_for_type(expected);
        if (!cname) {
            return e;
        }
        call = (MGLExpr *)calloc(1, sizeof(*call));
        if (!call) {
            free(cname);
            return e;
        }
        call->kind = MGL_EXPR_CALL;
        call->line = e->line;
        call->u.call.name = cname;
        call->u.call.args = e->u.init_list.args;
        call->u.call.arg_count = e->u.init_list.arg_count;
        e->u.init_list.args = NULL;
        e->u.init_list.arg_count = 0;
        free(e);
        return call;
    }

    if (expected->kind == MGLIR_TYPE_STRUCT) {
        if (expected->member_count != e->u.init_list.arg_count) {
            sema_error(s, e->line,
                       "struct initializer list has %u element(s), "
                       "expected %u",
                       e->u.init_list.arg_count, expected->member_count);
            return e;
        }
        for (i = 0; i < e->u.init_list.arg_count; i++) {
            if (expected->members && expected->members[i]) {
                e->u.init_list.args[i] = rewrite_initializer(
                    s, tab, e->u.init_list.args[i], expected->members[i]);
            }
        }
        cname = ctor_name_for_type(expected);
        if (!cname) {
            sema_error(s, e->line,
                       "cannot form constructor for struct initializer list");
            return e;
        }
        call = (MGLExpr *)calloc(1, sizeof(*call));
        if (!call) {
            free(cname);
            return e;
        }
        call->kind = MGL_EXPR_CALL;
        call->line = e->line;
        call->u.call.name = cname;
        call->u.call.args = e->u.init_list.args;
        call->u.call.arg_count = e->u.init_list.arg_count;
        e->u.init_list.args = NULL;
        e->u.init_list.arg_count = 0;
        free(e);
        return call;
    }

    sema_error(s, e->line, "initializer list not applicable to this type");
    return e;
}

/* Strict interface matching (GLSL 4.60 §4.3.9.5): structs compare
 * member names, types and order; arrays compare dimensions recursively.
 * tess_cp_arrays: TCS→TES per-vertex outs are sized to layout(vertices=N)
 * while TES inputs are unsized or gl_MaxPatchVertices — sizes may differ. */
static int ir_type_interface_equal(const MGLIRType *a, const MGLIRType *b,
                                   int tess_cp_arrays)
{
    if (a == b) {
        return 1;
    }
    if (!a || !b || a->kind != b->kind || a->scalar != b->scalar) {
        return 0;
    }
    switch (a->kind) {
    case MGLIR_TYPE_SCALAR:
        return 1;
    case MGLIR_TYPE_VECTOR:
        return a->cols == b->cols;
    case MGLIR_TYPE_MATRIX:
        return a->cols == b->cols && a->rows == b->rows;
    case MGLIR_TYPE_ARRAY: {
        if (!ir_type_interface_equal(a->elem_type, b->elem_type,
                                     tess_cp_arrays)) {
            return 0;
        }
        if (a->array_size == b->array_size && aoa_shape_equal(a, b)) {
            return 1;
        }
        if (tess_cp_arrays) {
            uint32_t sa = a->array_size, sb = b->array_size;
            /* Unsized (0) TES input matches any legal TCS output count. */
            if (sa == 0u || sb == 0u) {
                uint32_t other = sa ? sa : sb;
                return other > 0u && other <= MGL_SEMA_MAX_PATCH_VERTICES;
            }
            uint32_t lo = sa < sb ? sa : sb;
            uint32_t hi = sa < sb ? sb : sa;
            return lo >= 1u && lo <= MGL_SEMA_MAX_PATCH_VERTICES &&
                   hi == MGL_SEMA_MAX_PATCH_VERTICES;
        }
        return 0;
    }
    case MGLIR_TYPE_STRUCT:
        if (a->member_count != b->member_count) {
            return 0;
        }
        for (uint32_t i = 0; i < a->member_count; i++) {
            if (strcmp(a->member_names ? a->member_names[i] : "",
                       b->member_names ? b->member_names[i] : "") != 0) {
                return 0;
            }
            if (!ir_type_interface_equal(a->members[i], b->members[i],
                                         tess_cp_arrays)) {
                return 0;
            }
        }
        return 1;
    case MGLIR_TYPE_SAMPLER:
    case MGLIR_TYPE_IMAGE:
        return a->tex_kind == b->tex_kind && a->tex_depth == b->tex_depth &&
               a->tex_storage == b->tex_storage;
    default:
        return 0;
    }
}

static int ir_type_equal(const MGLIRType *a, const MGLIRType *b)
{
    if (a == b) {
        return 1;
    }
    if (!a || !b) {
        return 0;
    }
    if (a->kind != b->kind || a->scalar != b->scalar) {
        return 0;
    }
    switch (a->kind) {
    case MGLIR_TYPE_SCALAR:
        return 1;
    case MGLIR_TYPE_VECTOR:
        return a->cols == b->cols;
    case MGLIR_TYPE_MATRIX:
        return a->cols == b->cols && a->rows == b->rows;
    case MGLIR_TYPE_ARRAY:
        return a->array_size == b->array_size && aoa_shape_equal(a, b) &&
               ir_type_equal(a->elem_type, b->elem_type);
    case MGLIR_TYPE_STRUCT:
        if (a->member_count != b->member_count) {
            return 0;
        }
        if (a->name && b->name && strcmp(a->name, b->name) != 0) {
            return 0;
        }
        for (uint32_t i = 0; i < a->member_count; i++) {
            if (a->member_names && b->member_names &&
                a->member_names[i] && b->member_names[i] &&
                strcmp(a->member_names[i], b->member_names[i]) != 0) {
                return 0;
            }
            if (a->members && b->members &&
                !ir_type_equal(a->members[i], b->members[i])) {
                return 0;
            }
        }
        return 1;
    case MGLIR_TYPE_SAMPLER:
    case MGLIR_TYPE_IMAGE:
        return a->tex_kind == b->tex_kind && a->tex_depth == b->tex_depth;
    default:
        return 0;
    }
}

/* GLSL 4.60 §4.1.10 implicit conversion ranking:
 *   int -> uint -> float -> double
 *   int -> float -> double
 * Boolean conversions only via explicit constructors. */
static int implicit_convert(const MGLIRType *from, const MGLIRType *to)
{
    if (!from || !to ||
        (from->kind != MGLIR_TYPE_SCALAR && from->kind != MGLIR_TYPE_VECTOR) ||
        (to->kind != MGLIR_TYPE_SCALAR && to->kind != MGLIR_TYPE_VECTOR)) {
        return 0;
    }
    if (from->scalar == to->scalar) {
        return 1; /* identical types (incl. bool/void) always convert */
    }
    if (to->scalar == MGLIR_SCALAR_UINT64) {
        return from->scalar == MGLIR_SCALAR_INT ||
               from->scalar == MGLIR_SCALAR_UINT ||
               from->scalar == MGLIR_SCALAR_INT64;
    }
    if (to->scalar == MGLIR_SCALAR_INT64) {
        return from->scalar == MGLIR_SCALAR_INT ||
               from->scalar == MGLIR_SCALAR_INT64;
    }
    static const MGLIRScalar rank[5] = {
        MGLIR_SCALAR_INT, MGLIR_SCALAR_UINT, MGLIR_SCALAR_FLOAT, MGLIR_SCALAR_DOUBLE,
        MGLIR_SCALAR_HALF,
    };
    int fi = -1, ti = -1;
    for (int i = 0; i < 5; i++) {
        if (from->scalar == rank[i]) {
            fi = i;
        }
        if (to->scalar == rank[i]) {
            ti = i;
        }
        if (fi >= 0 && ti >= 0) {
            break;
        }
    }
    if (fi < 0 || ti < 0) {
        return 0;
    }
    /* int -> uint -> float -> double chain; half only as target */
    if (to->scalar == MGLIR_SCALAR_HALF) {
        return from->scalar == MGLIR_SCALAR_FLOAT;
    }
    return fi <= ti;
}

/* GLSL 4.00 / ARB_gpu_shader5 overload ranking: exact=0, int→uint=1,
 * int/uint→float=2.  Negative means not convertible. */
static int overload_conv_rank(const MGLIRType *from, const MGLIRType *to)
{
    if (ir_type_equal(from, to)) {
        return 0;
    }
    if (!from || !to || from->kind != to->kind) {
        return -1;
    }
    if (from->kind == MGLIR_TYPE_VECTOR && from->cols != to->cols) {
        return -1;
    }
    if (from->kind != MGLIR_TYPE_SCALAR && from->kind != MGLIR_TYPE_VECTOR) {
        return -1;
    }
    if (!implicit_convert(from, to)) {
        return -1;
    }
    if (to->scalar == MGLIR_SCALAR_UINT) {
        return 1;
    }
    if (to->scalar == MGLIR_SCALAR_FLOAT || to->scalar == MGLIR_SCALAR_HALF) {
        return 2;
    }
    if (to->scalar == MGLIR_SCALAR_DOUBLE) {
        return 3;
    }
    return 1;
}

static const char *ir_type_str(const MGLIRType *t, char *buf, size_t cap)
{
    if (!t) {
        snprintf(buf, cap, "<none>");
        return buf;
    }
    static const char *const scal[] = { "void", "bool", "int", "uint",
                                        "float", "double", "half",
                                        "int64_t", "uint64_t" };
    const char *sc = (t->scalar < 9) ? scal[t->scalar] : "?";
    switch (t->kind) {
    case MGLIR_TYPE_SCALAR:
        snprintf(buf, cap, "%s", sc);
        break;
    case MGLIR_TYPE_VECTOR:
        snprintf(buf, cap, "%s%d", sc, (int)t->cols);
        break;
    case MGLIR_TYPE_MATRIX:
        snprintf(buf, cap, "mat%d%d", (int)t->cols, (int)t->rows);
        break;
    case MGLIR_TYPE_ARRAY: {
        char inner[64];
        snprintf(buf, cap, "%s[%u]", ir_type_str(t->elem_type, inner, sizeof(inner)),
                 t->array_size);
        break;
    }
    case MGLIR_TYPE_STRUCT:
        snprintf(buf, cap, "struct %s", t->name ? t->name : "?");
        break;
    case MGLIR_TYPE_SAMPLER:
        snprintf(buf, cap, "sampler(%d)", (int)t->tex_kind);
        break;
    case MGLIR_TYPE_IMAGE:
        snprintf(buf, cap, "image(%d)", (int)t->tex_kind);
        break;
    default:
        snprintf(buf, cap, "?");
        break;
    }
    return buf;
}

static const char *op_name(uint32_t op)
{
    switch (op) {
    case MGL_OP_ADD: return "+";   case MGL_OP_SUB: return "-";
    case MGL_OP_MUL: return "*";   case MGL_OP_DIV: return "/";
    case MGL_OP_MOD: return "%";   case MGL_OP_SHL: return "<<";
    case MGL_OP_SHR: return ">>";  case MGL_OP_AND: return "&";
    case MGL_OP_OR: return "|";    case MGL_OP_XOR: return "^";
    case MGL_OP_LAND: return "&&"; case MGL_OP_LOR: return "||";
    case MGL_OP_LXOR: return "^^";
    case MGL_OP_EQ: return "==";   case MGL_OP_NE: return "!=";
    case MGL_OP_LT: return "<";    case MGL_OP_LE: return "<=";
    case MGL_OP_GT: return ">";    case MGL_OP_GE: return ">=";
    default: return "?";
    }
}

static int is_numeric(const MGLIRType *t)
{
    if (!t) {
        return 0;
    }
    switch (t->kind) {
    case MGLIR_TYPE_SCALAR:
    case MGLIR_TYPE_VECTOR:
    case MGLIR_TYPE_MATRIX:
        return t->scalar == MGLIR_SCALAR_INT ||
               t->scalar == MGLIR_SCALAR_UINT ||
               t->scalar == MGLIR_SCALAR_INT64 ||
               t->scalar == MGLIR_SCALAR_UINT64 ||
               t->scalar == MGLIR_SCALAR_FLOAT ||
               t->scalar == MGLIR_SCALAR_DOUBLE;
    default:
        return 0;
    }
}

static MGLIRType *result_numeric(Sema *s, MGLIRType *a, MGLIRType *b)
{
    /* promote the common scalar of a/b */
    MGLIRScalar sc = a->scalar;
    if (b->scalar == MGLIR_SCALAR_DOUBLE ||
        (b->scalar == MGLIR_SCALAR_FLOAT && sc != MGLIR_SCALAR_DOUBLE) ||
        (b->scalar == MGLIR_SCALAR_UINT64 &&
         sc != MGLIR_SCALAR_FLOAT && sc != MGLIR_SCALAR_DOUBLE &&
         sc != MGLIR_SCALAR_HALF) ||
        (b->scalar == MGLIR_SCALAR_INT64 && sc != MGLIR_SCALAR_UINT64 &&
         sc != MGLIR_SCALAR_FLOAT && sc != MGLIR_SCALAR_DOUBLE &&
         sc != MGLIR_SCALAR_HALF) ||
        (b->scalar == MGLIR_SCALAR_UINT && sc == MGLIR_SCALAR_INT) ||
        (b->scalar == MGLIR_SCALAR_HALF && sc != MGLIR_SCALAR_HALF &&
         sc != MGLIR_SCALAR_DOUBLE && sc != MGLIR_SCALAR_FLOAT)) {
        sc = b->scalar;
    }
    MGLIRType *base = mglIRTypeScalar(sc);
    if (!base) {
        return NULL;
    }
    uint32_t cols = a->kind == MGLIR_TYPE_VECTOR ? a->cols :
                    (b->kind == MGLIR_TYPE_VECTOR ? b->cols : 1);
    if (cols > 1) {
        MGLIRType *v = mglIRTypeVector(sc, cols);
        mglIRTypeDestroy(base);
        return scratch_type(s, v);
    }
    return scratch_type(s, base);
}

/* GLSL 4.60 matrix multiplication typing:
 *   mat * vec  = vec (len = mat.rows), mat.cols == vec.len
 *   vec * mat  = vec (len = mat.cols), vec.len == mat.rows
 *   mat * mat  = mat, a.cols == b.rows, result (b.cols x a.rows) */
static MGLIRType *matrix_mul_result(Sema *s, const MGLExpr *e, MGLIRType *l,
                                    MGLIRType *r)
{
    MGLIRScalar sc = l->scalar;
    if (r->scalar == MGLIR_SCALAR_DOUBLE ||
        (r->scalar == MGLIR_SCALAR_FLOAT && sc != MGLIR_SCALAR_DOUBLE)) {
        sc = r->scalar;
    }
    if (l->kind == MGLIR_TYPE_MATRIX && r->kind == MGLIR_TYPE_MATRIX) {
        if (l->cols != r->rows) {
            sema_error(s, e->line, "matrix multiply dimension mismatch (%ux%u * %ux%u)",
                       l->cols, l->rows, r->cols, r->rows);
            return NULL;
        }
        return scratch_type(s, mglIRTypeMatrix(sc, r->cols, l->rows));
    }
    if (l->kind == MGLIR_TYPE_MATRIX && r->kind == MGLIR_TYPE_VECTOR) {
        if (l->cols != r->cols) {
            sema_error(s, e->line,
                       "matrix %ux%u must be multiplied by a vector of length %u",
                       l->cols, l->rows, l->cols);
            return NULL;
        }
        return scratch_type(s, mglIRTypeVector(sc, l->rows));
    }
    if (l->kind == MGLIR_TYPE_VECTOR && r->kind == MGLIR_TYPE_MATRIX) {
        if (l->cols != r->rows) {
            sema_error(s, e->line,
                       "vector of length %u must be multiplied by a matrix with %u rows",
                       l->cols, r->rows);
            return NULL;
        }
        return scratch_type(s, mglIRTypeVector(sc, r->cols));
    }
    /* matrix * scalar: same shape */
    return l->kind == MGLIR_TYPE_MATRIX ? l : r;
}

static int check_assign_op(MGLIRType *dst, MGLIRType *src)
{
    if (!dst || !src) {
        return 0;
    }
    if (dst->kind == MGLIR_TYPE_SCALAR && src->kind == MGLIR_TYPE_SCALAR) {
        return implicit_convert(src, dst);
    }
    if (dst->kind == MGLIR_TYPE_VECTOR && src->kind == MGLIR_TYPE_VECTOR) {
        return dst->cols == src->cols &&
               (src->scalar == dst->scalar || implicit_convert(src, dst));
    }
    /* Scalar broadcast: vec *= float etc. (GLSL 4.60 5.4.2). */
    if (dst->kind == MGLIR_TYPE_VECTOR && src->kind == MGLIR_TYPE_SCALAR) {
        return implicit_convert(src, dst);
    }
    if (dst->kind == MGLIR_TYPE_MATRIX && src->kind == MGLIR_TYPE_MATRIX) {
        return dst->cols == src->cols && dst->rows == src->rows;
    }
    if (dst->kind == MGLIR_TYPE_ARRAY && src->kind == MGLIR_TYPE_ARRAY) {
        /* Unsized array (size 0) accepts any sized array initializer. */
        return (dst->array_size == 0 || dst->array_size == src->array_size) &&
               aoa_shape_equal(dst, src) &&
               ir_type_equal(dst->elem_type, src->elem_type);
    }
    return ir_type_equal(dst, src);
}

/* Struct member lookup; returns member type and index. */
static const MGLIRType *struct_member(const MGLIRType *st, const char *name,
                                      uint32_t *idx)
{
    if (!st || st->kind != MGLIR_TYPE_STRUCT) {
        return NULL;
    }
    for (uint32_t i = 0; i < st->member_count; i++) {
        if (st->member_names && st->member_names[i] &&
            strcmp(st->member_names[i], name) == 0) {
            if (idx) {
                *idx = i;
            }
            return st->members[i];
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Builtin functions (first-wave table)                               */
/* ------------------------------------------------------------------ */

typedef enum {
    BI_ARG_GENF,    /* float genType: float/vec2/vec3/vec4, all gen args
                     * must share the same dimensionality */
    BI_ARG_GENI,    /* int/uint genType: int/ivec/uint/uvec (same sharing
                     * rule); return type follows the signedness */
    BI_ARG_FLOAT,   /* scalar float (int/uint scalar implicitly ok) */
    BI_ARG_INT,     /* scalar int or uint */
    BI_ARG_VEC2,    /* vec2 */
    BI_ARG_VEC3,    /* vec3 */
    BI_ARG_VEC4,    /* vec4 */
    BI_ARG_MAT2,    /* mat2 */
    BI_ARG_MAT3,    /* mat3 */
    BI_ARG_MAT4,    /* mat4 */
    BI_ARG_MATF,    /* any float matrix (incl. non-square) */
    BI_ARG_S2D,     /* sampler2D */
    BI_ARG_S2DA,    /* sampler2DArray */
    BI_ARG_S1D,     /* sampler1D */
    BI_ARG_S1DA,    /* sampler1DArray */
    BI_ARG_SRECT,   /* sampler2DRect */
    BI_ARG_S3D,     /* sampler3D */
    BI_ARG_SCUBE,   /* samplerCube */
    BI_ARG_SCUBEA,  /* samplerCubeArray */
    BI_ARG_S1D_SHADOW,   /* sampler1DShadow */
    BI_ARG_S2D_SHADOW,   /* sampler2DShadow */
    BI_ARG_SCUBE_SHADOW, /* samplerCubeShadow */
    BI_ARG_SRECT_SHADOW, /* sampler2DRectShadow */
    BI_ARG_S1DA_SHADOW,  /* sampler1DArrayShadow */
    BI_ARG_S2DA_SHADOW,  /* sampler2DArrayShadow */
    BI_ARG_SCUBEA_SHADOW,/* samplerCubeArrayShadow */
    BI_ARG_S2DMS,   /* sampler2DMS */
    BI_ARG_S2DMSA,  /* sampler2DMSArray */
    BI_ARG_SBUF,      /* samplerBuffer */
    BI_ARG_I2D,       /* image2D (any storage) */
    BI_ARG_I2D_INT,   /* iimage2D */
    BI_ARG_I2D_UINT,  /* uimage2D */
    BI_ARG_I2DA_INT,  /* iimage2DArray */
    BI_ARG_I2DA_UINT, /* uimage2DArray */
    BI_ARG_IMAGE,     /* any *image* with float storage */
    BI_ARG_IMAGE_INT, /* any *iimage* */
    BI_ARG_IMAGE_UINT,/* any *uimage* */
    BI_ARG_IVEC2,     /* ivec2 */
    BI_ARG_IVEC3,     /* ivec3 */
    BI_ARG_IVEC4,     /* ivec4 */
    BI_ARG_IVEC2_ARR4, /* ivec2[4] (textureGatherOffsets) */
    BI_ARG_UVEC2,     /* uvec2 */
    BI_ARG_UVEC4,     /* uvec4 */
    BI_ARG_DOUBLE,    /* scalar double (i64 bit payload on AGX) */
    BI_ARG_GEND,      /* double genType: double/dvec2/dvec3/dvec4 */
    BI_ARG_OUT_GEND,  /* out double genType (exact match only) */
    BI_ARG_DVEC2,     /* dvec2 */
    BI_ARG_DVEC3,     /* dvec3 */
    BI_ARG_DVEC4,     /* dvec4 */
    BI_ARG_DMAT2,     /* dmat2 */
    BI_ARG_DMAT3,     /* dmat3 */
    BI_ARG_DMAT4,     /* dmat4 */
    BI_ARG_MATD,      /* any double matrix (incl. non-square) */
    BI_ARG_ATOMIC,    /* atomic_uint */
    BI_ARG_BVEC,      /* bool/bvec2/3/4 */
    BI_ARG_OUT_GENI,  /* out int/uint genType (lvalue; same match as GENI) */
    BI_ARG_OUT_GENF,  /* out float genType (lvalue; same match as GENF) */
    BI_ARG_I3D,       /* gimage3D */
    BI_ARG_IRECT,     /* gimage2DRect */
    BI_ARG_ICUBE,     /* gimageCube */
    BI_ARG_I2DA,      /* gimage2DArray */
    BI_ARG_ICUBEA,    /* gimageCubeArray */
    BI_ARG_I2DMS,     /* gimage2DMS */
    BI_ARG_I2DMSA,    /* gimage2DMSArray */
    BI_ARG_OUT_GVEC4, /* out vec4/ivec4/uvec4 matching arg 0's storage */
    BI_ARG_OUT_FLOAT, /* out float */
    BI_ARG_OUT_VEC4,  /* out vec4 */
} BiArgKind;

typedef enum {
    BI_RET_FLOAT,   /* scalar float */
    BI_RET_UINT,    /* scalar uint */
    BI_RET_INT,     /* scalar int */
    BI_RET_BOOL,    /* scalar bool */
    BI_RET_GENF,    /* float genType matching the gen args */
    BI_RET_GENI,    /* int/uint genType matching the gen args */
    BI_RET_SGENI,   /* always-signed int genType matching gen dim */
    BI_RET_UGENI,   /* always-unsigned uint genType matching gen dim */
    BI_RET_BVEC,    /* bvec matching the gen args */
    BI_RET_VEC2,    /* vec2 */
    BI_RET_VEC3,    /* vec3 */
    BI_RET_VEC4,    /* vec4 */
    BI_RET_IVEC2,   /* ivec2 */
    BI_RET_IVEC3,   /* ivec3 */
    BI_RET_UVEC2,   /* uvec2 */
    BI_RET_DOUBLE,  /* scalar double (i64 bit payload on AGX) */
    BI_RET_GEND,    /* double genType matching the gen args */
    BI_RET_DVEC3,   /* dvec3 */
    BI_RET_DMAT2,   /* dmat2 */
    BI_RET_DMAT3,   /* dmat3 */
    BI_RET_DMAT4,   /* dmat4 */
    BI_RET_MATD,    /* double matrix matching arg0 */
    BI_RET_TRANSPOSE_D, /* double matrix with rows/cols swapped from arg0 */
    BI_RET_OUTER_F, /* matCxR float from (vecR, vecC) */
    BI_RET_OUTER_D, /* matCxR double from (dvecR, dvecC) */
    BI_RET_SAMP,    /* texture fetch: vec4/ivec4/uvec4 per sampler storage */
    BI_RET_MAT2,    /* mat2 */
    BI_RET_MAT3,    /* mat3 */
    BI_RET_MAT4,    /* mat4 */
    BI_RET_MATF,    /* float matrix matching arg0 */
    BI_RET_TRANSPOSE, /* float matrix with rows/cols swapped from arg0 */
    BI_RET_VOID,    /* statement-only builtin (EmitVertex/EndPrimitive, M3) */
    BI_RET_IMAGESIZE, /* imageSize: int / ivec2 / ivec3 from image dim */
} BiRetKind;

typedef struct {
    const char *name;
    uint32_t argc;
    const BiArgKind args[5];
    BiRetKind ret;
} BiFn;

static const BiFn kBuiltins[] = {
    { "texture",    3, { BI_ARG_S2D,   BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProj", 2, { BI_ARG_S2D, BI_ARG_VEC4 }, BI_RET_SAMP },
    { "texture",    3, { BI_ARG_S3D,   BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "texture",    3, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_S2D,   BI_ARG_VEC2 }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_S1D,   BI_ARG_FLOAT }, BI_RET_SAMP },
    { "texture",    3, { BI_ARG_S1D,   BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_S1DA,  BI_ARG_VEC2 }, BI_RET_SAMP },
    { "texture",    3, { BI_ARG_S1DA,  BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_S2DA,  BI_ARG_VEC3 }, BI_RET_SAMP },
    { "texture",    3, { BI_ARG_S2DA,  BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_SRECT, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_S2DMS, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_S2DMSA, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_S3D,   BI_ARG_VEC3 }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_SCUBE, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "texture",    2, { BI_ARG_SCUBEA, BI_ARG_VEC4 }, BI_RET_SAMP },
    { "texture",    3, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_SAMP },
    /* Shadow samplers return float (GLSL 4.60 §8.9). */
    { "texture",    2, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3 }, BI_RET_FLOAT },
    { "texture",    3, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "texture",    2, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3 }, BI_RET_FLOAT },
    { "texture",    3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "texture",    2, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4 }, BI_RET_FLOAT },
    { "texture",    3, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "texture",    2, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3 }, BI_RET_FLOAT },
    { "texture",    2, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3 }, BI_RET_FLOAT },
    { "texture",    3, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "texture",    2, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4 }, BI_RET_FLOAT },
    { "texture",    3, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "texture",    3, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    /* GL_EXT_texture_shadow_lod: bias on cube-array shadow. */
    { "texture",    4, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureLod", 3, { BI_ARG_S2D,   BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "dFdx", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "dFdy", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "fwidth", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "dFdxFine", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "dFdyFine", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "dFdxCoarse", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "dFdyCoarse", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "fwidthFine", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "fwidthCoarse", 1, { BI_ARG_GENF }, BI_RET_GENF },
    /* ARB_gpu_shader5 / GL 4.0 multisample interpolation. */
    { "interpolateAtCentroid", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "interpolateAtSample", 2, { BI_ARG_GENF, BI_ARG_INT }, BI_RET_GENF },
    { "interpolateAtOffset", 2, { BI_ARG_GENF, BI_ARG_VEC2 }, BI_RET_GENF },
    { "textureLod", 3, { BI_ARG_S3D,   BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_S1D,   BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_S1DA,  BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_S2DA,  BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_S2DMS, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureLod", 3, { BI_ARG_S2DMSA, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    /* Core shadow LOD lookups (GLSL 4.60 §8.9.2) + GL_EXT_texture_shadow_lod. */
    { "textureLod", 3, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureLod", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureLod", 3, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureLod", 3, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureLod", 3, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureLod", 4, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureOffset", 3, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureOffset", 3, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "textureOffset", 3, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureOffset", 3, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureOffset", 3, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "textureOffset", 3, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureOffset", 3, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureOffset", 4, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_INT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureOffset", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureOffset", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureOffset", 3, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureOffset", 3, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureOffset", 4, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_INT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureOffset", 3, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureOffset", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureLodOffset", 4, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureLodOffset", 4, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureLodOffset", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureLodOffset", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureLodOffset", 4, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "textureLodOffset", 4, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureLodOffset", 4, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureLodOffset", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureLodOffset", 4, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureLodOffset", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    /* GLSL 4.60 §8.9.2 Texture Gather Functions. */
    { "textureGather", 2, { BI_ARG_S2D, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureGather", 3, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGather", 2, { BI_ARG_S2DA, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "textureGather", 3, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGather", 2, { BI_ARG_SCUBE, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "textureGather", 3, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGather", 2, { BI_ARG_SCUBEA, BI_ARG_VEC4 }, BI_RET_SAMP },
    { "textureGather", 3, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGather", 2, { BI_ARG_SRECT, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureGather", 3, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGather", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_VEC4 },
    { "textureGather", 3, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_VEC4 },
    { "textureGather", 3, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_VEC4 },
    { "textureGather", 3, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_VEC4 },
    { "textureGather", 3, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_VEC4 },
    { "textureGatherOffset", 3, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGatherOffset", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGatherOffset", 3, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGatherOffset", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGatherOffset", 3, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGatherOffset", 4, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGatherOffset", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_VEC4 },
    { "textureGatherOffset", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_VEC4 },
    { "textureGatherOffset", 4, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_VEC4 },
    { "textureGatherOffsets", 3, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2_ARR4 }, BI_RET_SAMP },
    { "textureGatherOffsets", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2_ARR4, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGatherOffsets", 3, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2_ARR4 }, BI_RET_SAMP },
    { "textureGatherOffsets", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2_ARR4, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGatherOffsets", 3, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2_ARR4 }, BI_RET_SAMP },
    { "textureGatherOffsets", 4, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2_ARR4, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGatherOffsets", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2_ARR4 }, BI_RET_VEC4 },
    { "textureGatherOffsets", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2_ARR4 }, BI_RET_VEC4 },
    { "textureGatherOffsets", 4, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2_ARR4 }, BI_RET_VEC4 },
    { "textureGrad", 4, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_S2DMS, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_S2DMSA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureGrad", 4, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureGrad", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_FLOAT },
    { "textureGrad", 4, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_FLOAT },
    { "textureGrad", 4, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureGrad", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_FLOAT },
    { "textureGrad", 4, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_FLOAT },
    { "textureGrad", 5, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_FLOAT },
    { "textureGradOffset", 5, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_S2DMS, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_S2DMSA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureGradOffset", 5, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureGradOffset", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureGradOffset", 5, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureGradOffset", 5, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureGradOffset", 5, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureProj", 2, { BI_ARG_S1D, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureProj", 2, { BI_ARG_S1D, BI_ARG_VEC4 }, BI_RET_SAMP },
    { "textureProj", 2, { BI_ARG_S2D, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "textureProj", 2, { BI_ARG_S3D, BI_ARG_VEC4 }, BI_RET_SAMP },
    { "textureProj", 2, { BI_ARG_SRECT, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "textureProj", 2, { BI_ARG_SRECT, BI_ARG_VEC4 }, BI_RET_SAMP },
    { "textureProj", 2, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4 }, BI_RET_FLOAT },
    { "textureProj", 3, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureProj", 2, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4 }, BI_RET_FLOAT },
    { "textureProj", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureProj", 2, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC4 }, BI_RET_FLOAT },
    { "textureProjOffset", 3, { BI_ARG_S1D, BI_ARG_VEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "textureProjOffset", 3, { BI_ARG_S1D, BI_ARG_VEC4, BI_ARG_INT }, BI_RET_SAMP },
    { "textureProjOffset", 3, { BI_ARG_S2D, BI_ARG_VEC3, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjOffset", 3, { BI_ARG_S2D, BI_ARG_VEC4, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjOffset", 3, { BI_ARG_S3D, BI_ARG_VEC4, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "textureProjOffset", 3, { BI_ARG_SRECT, BI_ARG_VEC3, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjOffset", 3, { BI_ARG_SRECT, BI_ARG_VEC4, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjOffset", 3, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureProjOffset", 4, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4, BI_ARG_INT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureProjOffset", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureProjOffset", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureProjOffset", 3, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureProjLod", 3, { BI_ARG_S1D, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjLod", 3, { BI_ARG_S1D, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjLod", 3, { BI_ARG_S2D, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjLod", 3, { BI_ARG_S2D, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjLod", 3, { BI_ARG_S3D, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjLod", 3, { BI_ARG_SRECT, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjLod", 3, { BI_ARG_SRECT, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjLod", 3, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureProjLod", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureProjLodOffset", 4, { BI_ARG_S1D, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureProjLodOffset", 4, { BI_ARG_S1D, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureProjLodOffset", 4, { BI_ARG_S2D, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjLodOffset", 4, { BI_ARG_S2D, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjLodOffset", 4, { BI_ARG_S3D, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "textureProjLodOffset", 4, { BI_ARG_SRECT, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjLodOffset", 4, { BI_ARG_SRECT, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjLodOffset", 4, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureProjLodOffset", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureProjGrad", 4, { BI_ARG_S1D, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjGrad", 4, { BI_ARG_S1D, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_SAMP },
    { "textureProjGrad", 4, { BI_ARG_S2D, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureProjGrad", 4, { BI_ARG_S2D, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureProjGrad", 4, { BI_ARG_S3D, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_SAMP },
    { "textureProjGrad", 4, { BI_ARG_SRECT, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureProjGrad", 4, { BI_ARG_SRECT, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_SAMP },
    { "textureProjGrad", 4, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "textureProjGrad", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_FLOAT },
    { "textureProjGrad", 4, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_FLOAT },
    { "textureProjGradOffset", 5, { BI_ARG_S1D, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureProjGradOffset", 5, { BI_ARG_S1D, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_SAMP },
    { "textureProjGradOffset", 5, { BI_ARG_S2D, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjGradOffset", 5, { BI_ARG_S2D, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjGradOffset", 5, { BI_ARG_S3D, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "textureProjGradOffset", 5, { BI_ARG_SRECT, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjGradOffset", 5, { BI_ARG_SRECT, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureProjGradOffset", 5, { BI_ARG_S1D_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT }, BI_RET_FLOAT },
    { "textureProjGradOffset", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    { "textureProjGradOffset", 5, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2 }, BI_RET_FLOAT },
    /* GLSL 4.60 §8.9.1 — texture query.  The sampler list is the spec's full
     * gsampler set (1D/2D/3D/Cube + array forms and every shadow variant);
     * textureSamples covers only the multisample sampler types. */
    { "textureQueryLod", 2, { BI_ARG_S1D, BI_ARG_FLOAT }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S1D_SHADOW, BI_ARG_FLOAT }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S2D, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S3D, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_SCUBE, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S1DA, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S2DA, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_SCUBEA, BI_ARG_VEC4 }, BI_RET_VEC2 },
    { "textureQueryLod", 2, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S1D, BI_ARG_FLOAT }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S1D_SHADOW, BI_ARG_FLOAT }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S2D, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S3D, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_SCUBE, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S1DA, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC2 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S2DA, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_SCUBEA, BI_ARG_VEC4 }, BI_RET_VEC2 },
    { "textureQueryLOD", 2, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4 }, BI_RET_VEC2 },
    { "textureQueryLevels", 1, { BI_ARG_S1D }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S1D_SHADOW }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S1DA }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S1DA_SHADOW }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S2D }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S2D_SHADOW }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S2DA }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S2DA_SHADOW }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_S3D }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_SCUBE }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_SCUBE_SHADOW }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_SCUBEA }, BI_RET_INT },
    { "textureQueryLevels", 1, { BI_ARG_SCUBEA_SHADOW }, BI_RET_INT },
    { "textureSamples", 1, { BI_ARG_S2DMS }, BI_RET_INT },
    { "textureSamples", 1, { BI_ARG_S2DMSA }, BI_RET_INT },
    { "textureSize", 2, { BI_ARG_S2D,   BI_ARG_FLOAT }, BI_RET_IVEC2 },
    { "textureSize", 2, { BI_ARG_S2D_SHADOW, BI_ARG_FLOAT }, BI_RET_IVEC2 },
    { "textureSize", 2, { BI_ARG_S2DA, BI_ARG_FLOAT }, BI_RET_IVEC3 },
    { "textureSize", 2, { BI_ARG_S2DA_SHADOW, BI_ARG_FLOAT }, BI_RET_IVEC3 },
    { "textureSize", 2, { BI_ARG_S1D, BI_ARG_FLOAT }, BI_RET_INT },
    { "textureSize", 2, { BI_ARG_S1DA, BI_ARG_FLOAT }, BI_RET_IVEC2 },
    { "textureSize", 2, { BI_ARG_SCUBEA, BI_ARG_FLOAT }, BI_RET_IVEC3 },
    { "textureSize", 2, { BI_ARG_SCUBEA_SHADOW, BI_ARG_FLOAT }, BI_RET_IVEC3 },
    /* GLSL 4.60 §8.9.3 — MS / rect have no lod argument. */
    { "textureSize", 1, { BI_ARG_S2DMS }, BI_RET_IVEC2 },
    { "textureSize", 1, { BI_ARG_S2DMSA }, BI_RET_IVEC3 },
    { "textureSize", 1, { BI_ARG_SRECT }, BI_RET_IVEC2 },
    { "textureSize", 1, { BI_ARG_SRECT_SHADOW }, BI_RET_IVEC2 },
    /* GLSL 4.60 §8.9.2: the complete texelFetch / texelFetchOffset set.
     * Cube, cube-array and every shadow sampler have no overload; rect
     * and buffer take no lod, and rect texelFetchOffset is (P, offset). */
    { "texelFetch", 3, { BI_ARG_S1D, BI_ARG_INT, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetch", 3, { BI_ARG_S2D, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetch", 3, { BI_ARG_S3D, BI_ARG_IVEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetch", 2, { BI_ARG_SRECT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "texelFetch", 3, { BI_ARG_S1DA, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetch", 3, { BI_ARG_S2DA, BI_ARG_IVEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetch", 2, { BI_ARG_SBUF, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetch", 3, { BI_ARG_S2DMS, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetch", 3, { BI_ARG_S2DMSA, BI_ARG_IVEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetchOffset", 4, { BI_ARG_S1D, BI_ARG_INT, BI_ARG_INT, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetchOffset", 4, { BI_ARG_S2D, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "texelFetchOffset", 4, { BI_ARG_S3D, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "texelFetchOffset", 3, { BI_ARG_SRECT, BI_ARG_IVEC2, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "texelFetchOffset", 4, { BI_ARG_S1DA, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_INT }, BI_RET_SAMP },
    { "texelFetchOffset", 4, { BI_ARG_S2DA, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "textureSize", 1, { BI_ARG_SBUF }, BI_RET_INT },
    { "imageLoad", 2, { BI_ARG_I2D, BI_ARG_GENI }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE_INT, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE_INT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE_INT, BI_ARG_IVEC3 }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE_UINT, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC2 }, BI_RET_SAMP },
    { "imageLoad", 2, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC3 }, BI_RET_SAMP },
    /* Multisample images take an explicit sample index. */
    { "imageLoad", 3, { BI_ARG_IMAGE, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 3, { BI_ARG_IMAGE, BI_ARG_IVEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 3, { BI_ARG_IMAGE_INT, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 3, { BI_ARG_IMAGE_INT, BI_ARG_IVEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 3, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC2, BI_ARG_INT }, BI_RET_SAMP },
    { "imageLoad", 3, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC3, BI_ARG_INT }, BI_RET_SAMP },
    { "imageStore", 3, { BI_ARG_I2D, BI_ARG_GENI, BI_ARG_VEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_I2D_INT, BI_ARG_GENI, BI_ARG_IVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_I2D_UINT, BI_ARG_GENI, BI_ARG_UVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_I2DA_INT, BI_ARG_IVEC3, BI_ARG_IVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_I2DA_UINT, BI_ARG_IVEC3, BI_ARG_UVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE, BI_ARG_INT, BI_ARG_VEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE, BI_ARG_IVEC2, BI_ARG_VEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE, BI_ARG_IVEC3, BI_ARG_VEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE_INT, BI_ARG_INT, BI_ARG_IVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE_INT, BI_ARG_IVEC2, BI_ARG_IVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE_INT, BI_ARG_IVEC3, BI_ARG_IVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE_UINT, BI_ARG_INT, BI_ARG_UVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC2, BI_ARG_UVEC4 }, BI_RET_VOID },
    { "imageStore", 3, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC3, BI_ARG_UVEC4 }, BI_RET_VOID },
    { "imageStore", 4, { BI_ARG_IMAGE, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_VEC4 }, BI_RET_VOID },
    { "imageStore", 4, { BI_ARG_IMAGE, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_VEC4 }, BI_RET_VOID },
    { "imageStore", 4, { BI_ARG_IMAGE_INT, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_IVEC4 }, BI_RET_VOID },
    { "imageStore", 4, { BI_ARG_IMAGE_INT, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_IVEC4 }, BI_RET_VOID },
    { "imageStore", 4, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_UVEC4 }, BI_RET_VOID },
    { "imageStore", 4, { BI_ARG_IMAGE_UINT, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_UVEC4 }, BI_RET_VOID },
    { "imageSize", 1, { BI_ARG_I2D }, BI_RET_IMAGESIZE },
    { "imageSize", 1, { BI_ARG_IMAGE }, BI_RET_IMAGESIZE },
    { "imageSize", 1, { BI_ARG_IMAGE_INT }, BI_RET_IMAGESIZE },
    { "imageSize", 1, { BI_ARG_IMAGE_UINT }, BI_RET_IMAGESIZE },
    /* GLSL 4.60 §8.9.2 — MS image sample count (SPIR-V builtin probe). */
    { "imageSamples", 1, { BI_ARG_IMAGE }, BI_RET_INT },
    { "imageSamples", 1, { BI_ARG_IMAGE_INT }, BI_RET_INT },
    { "imageSamples", 1, { BI_ARG_IMAGE_UINT }, BI_RET_INT },
    { "textureSize", 2, { BI_ARG_S3D,   BI_ARG_FLOAT }, BI_RET_IVEC3 },
    { "textureSize", 2, { BI_ARG_SCUBE, BI_ARG_FLOAT }, BI_RET_IVEC2 },
    { "normalize", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "normalize", 1, { BI_ARG_GEND }, BI_RET_GEND },
    { "length",    1, { BI_ARG_GENF }, BI_RET_FLOAT },
    { "length",    1, { BI_ARG_GEND }, BI_RET_DOUBLE },
    { "distance",  2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_FLOAT },
    { "distance",  2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_DOUBLE },
    { "dot",       2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_FLOAT },
    { "dot",       2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_DOUBLE },
    { "floatBitsToInt", 1, { BI_ARG_GENF }, BI_RET_SGENI },
    { "floatBitsToUint", 1, { BI_ARG_GENF }, BI_RET_UGENI },
    { "intBitsToFloat", 1, { BI_ARG_GENI }, BI_RET_GENF },
    { "uintBitsToFloat", 1, { BI_ARG_GENI }, BI_RET_GENF },
    { "abs",       1, { BI_ARG_GENI }, BI_RET_GENI },
    { "abs",       1, { BI_ARG_GENF }, BI_RET_GENF },
    { "abs",       1, { BI_ARG_GEND }, BI_RET_GEND },
    { "lessThanEqual", 2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_BVEC },
    { "lessThanEqual", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_BVEC },
    { "lessThanEqual", 2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_BVEC },
    { "lessThan", 2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_BVEC },
    { "lessThan", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_BVEC },
    { "lessThan", 2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_BVEC },
    { "greaterThan", 2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_BVEC },
    { "greaterThan", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_BVEC },
    { "greaterThan", 2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_BVEC },
    { "greaterThanEqual", 2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_BVEC },
    { "greaterThanEqual", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_BVEC },
    { "greaterThanEqual", 2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_BVEC },
    { "equal", 2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_BVEC },
    { "equal", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_BVEC },
    { "equal", 2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_BVEC },
    { "notEqual", 2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_BVEC },
    { "notEqual", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_BVEC },
    { "notEqual", 2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_BVEC },
    { "all",       1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "any",       1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "not",       1, { BI_ARG_BVEC }, BI_RET_BVEC },
    { "min",       2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "min",       2, { BI_ARG_GENI, BI_ARG_INT }, BI_RET_GENI },
    { "min",       2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "min",       2, { BI_ARG_GENF, BI_ARG_FLOAT }, BI_RET_GENF },
    { "min",       2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "min",       2, { BI_ARG_GEND, BI_ARG_DOUBLE }, BI_RET_GEND },
    { "max",       2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "max",       2, { BI_ARG_GENI, BI_ARG_INT }, BI_RET_GENI },
    { "max",       2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "max",       2, { BI_ARG_GENF, BI_ARG_FLOAT }, BI_RET_GENF },
    { "max",       2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "max",       2, { BI_ARG_GEND, BI_ARG_DOUBLE }, BI_RET_GEND },
    { "min3",      3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "min3",      3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "max3",      3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "max3",      3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "mid3",      3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "mid3",      3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "clamp",     3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "clamp",     3, { BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_GENI },
    { "clamp",     3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "clamp",     3, { BI_ARG_GENF, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_RET_GENF },
    { "clamp",     3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "clamp",     3, { BI_ARG_GEND, BI_ARG_DOUBLE, BI_ARG_DOUBLE }, BI_RET_GEND },
    { "mix",       3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "mix",       3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_FLOAT }, BI_RET_GENF },
    { "mix",       3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_BVEC }, BI_RET_GENI },
    { "mix",       3, { BI_ARG_BVEC, BI_ARG_BVEC, BI_ARG_BVEC }, BI_RET_BVEC },
    { "mix",       3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_BVEC }, BI_RET_GENF },
    { "mix",       3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "mix",       3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_DOUBLE }, BI_RET_GEND },
    { "mix",       3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_BVEC }, BI_RET_GEND },
    { "fma",       3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "fma",       3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    /* trigonometric */
    { "sin",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "cos",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "tan",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "sinh",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "cosh",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "tanh",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "asinh", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "acosh", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "atanh", 1, { BI_ARG_GENF }, BI_RET_GENF },
    /* exponential */
    { "exp",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "exp2", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "log",  1, { BI_ARG_GENF }, BI_RET_GENF },
    { "log2", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "pow",  2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "sqrt", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "sqrt", 1, { BI_ARG_GEND }, BI_RET_GEND },
    { "inversesqrt", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "inversesqrt", 1, { BI_ARG_GEND }, BI_RET_GEND },
    /* common */
    { "floor",     1, { BI_ARG_GENF }, BI_RET_GENF },
    { "floor",     1, { BI_ARG_GEND }, BI_RET_GEND },
    { "ceil",      1, { BI_ARG_GENF }, BI_RET_GENF },
    { "ceil",      1, { BI_ARG_GEND }, BI_RET_GEND },
    { "trunc",     1, { BI_ARG_GENF }, BI_RET_GENF },
    { "trunc",     1, { BI_ARG_GEND }, BI_RET_GEND },
    { "round",     1, { BI_ARG_GENF }, BI_RET_GENF },
    { "round",     1, { BI_ARG_GEND }, BI_RET_GEND },
    { "roundEven", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "roundEven", 1, { BI_ARG_GEND }, BI_RET_GEND },
    { "fract",     1, { BI_ARG_GENF }, BI_RET_GENF },
    { "fract",     1, { BI_ARG_GEND }, BI_RET_GEND },
    { "sign",      1, { BI_ARG_GENF }, BI_RET_GENF },
    { "sign",      1, { BI_ARG_GEND }, BI_RET_GEND },
    { "mod",       2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "mod",       2, { BI_ARG_GENF, BI_ARG_FLOAT }, BI_RET_GENF },
    { "mod",       2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "mod",       2, { BI_ARG_GEND, BI_ARG_DOUBLE }, BI_RET_GEND },
    { "step",      2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "step",      2, { BI_ARG_FLOAT, BI_ARG_GENF }, BI_RET_GENF },
    { "step",      2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "step",      2, { BI_ARG_DOUBLE, BI_ARG_GEND }, BI_RET_GEND },
    { "smoothstep", 3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "smoothstep", 3, { BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_GENF }, BI_RET_GENF },
    { "smoothstep", 3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "smoothstep", 3, { BI_ARG_DOUBLE, BI_ARG_DOUBLE, BI_ARG_GEND }, BI_RET_GEND },
    /* geometric */
    { "reflect",    2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "reflect",    2, { BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    { "refract",    3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_FLOAT }, BI_RET_GENF },
    { "refract",    3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_DOUBLE }, BI_RET_GEND },
    { "faceforward", 3, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    { "faceforward", 3, { BI_ARG_GEND, BI_ARG_GEND, BI_ARG_GEND }, BI_RET_GEND },
    /* angle conversion */
    { "radians", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "degrees", 1, { BI_ARG_GENF }, BI_RET_GENF },
    /* matrix */
    { "transpose", 1, { BI_ARG_MAT2 }, BI_RET_MAT2 },
    { "transpose", 1, { BI_ARG_MAT3 }, BI_RET_MAT3 },
    { "transpose", 1, { BI_ARG_MAT4 }, BI_RET_MAT4 },
    { "transpose", 1, { BI_ARG_MATF }, BI_RET_TRANSPOSE },
    { "transpose", 1, { BI_ARG_DMAT2 }, BI_RET_DMAT2 },
    { "transpose", 1, { BI_ARG_DMAT3 }, BI_RET_DMAT3 },
    { "transpose", 1, { BI_ARG_DMAT4 }, BI_RET_DMAT4 },
    { "transpose", 1, { BI_ARG_MATD }, BI_RET_TRANSPOSE_D },
    { "matrixCompMult", 2, { BI_ARG_MAT2, BI_ARG_MAT2 }, BI_RET_MAT2 },
    { "matrixCompMult", 2, { BI_ARG_MAT3, BI_ARG_MAT3 }, BI_RET_MAT3 },
    { "matrixCompMult", 2, { BI_ARG_MAT4, BI_ARG_MAT4 }, BI_RET_MAT4 },
    { "matrixCompMult", 2, { BI_ARG_MATF, BI_ARG_MATF }, BI_RET_MATF },
    { "matrixCompMult", 2, { BI_ARG_DMAT2, BI_ARG_DMAT2 }, BI_RET_DMAT2 },
    { "matrixCompMult", 2, { BI_ARG_DMAT3, BI_ARG_DMAT3 }, BI_RET_DMAT3 },
    { "matrixCompMult", 2, { BI_ARG_DMAT4, BI_ARG_DMAT4 }, BI_RET_DMAT4 },
    { "matrixCompMult", 2, { BI_ARG_MATD, BI_ARG_MATD }, BI_RET_MATD },
    { "determinant", 1, { BI_ARG_MAT2 }, BI_RET_FLOAT },
    { "determinant", 1, { BI_ARG_MAT3 }, BI_RET_FLOAT },
    { "determinant", 1, { BI_ARG_MAT4 }, BI_RET_FLOAT },
    { "determinant", 1, { BI_ARG_DMAT2 }, BI_RET_DOUBLE },
    { "determinant", 1, { BI_ARG_DMAT3 }, BI_RET_DOUBLE },
    { "determinant", 1, { BI_ARG_DMAT4 }, BI_RET_DOUBLE },
    { "inverse", 1, { BI_ARG_MAT2 }, BI_RET_MAT2 },
    { "inverse", 1, { BI_ARG_MAT3 }, BI_RET_MAT3 },
    { "inverse", 1, { BI_ARG_MAT4 }, BI_RET_MAT4 },
    { "inverse", 1, { BI_ARG_DMAT2 }, BI_RET_DMAT2 },
    { "inverse", 1, { BI_ARG_DMAT3 }, BI_RET_DMAT3 },
    { "inverse", 1, { BI_ARG_DMAT4 }, BI_RET_DMAT4 },
    { "outerProduct", 2, { BI_ARG_VEC2, BI_ARG_VEC2 }, BI_RET_MAT2 },
    { "outerProduct", 2, { BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_MAT3 },
    { "outerProduct", 2, { BI_ARG_VEC4, BI_ARG_VEC4 }, BI_RET_MAT4 },
    { "outerProduct", 2, { BI_ARG_VEC2, BI_ARG_VEC3 }, BI_RET_OUTER_F },
    { "outerProduct", 2, { BI_ARG_VEC2, BI_ARG_VEC4 }, BI_RET_OUTER_F },
    { "outerProduct", 2, { BI_ARG_VEC3, BI_ARG_VEC2 }, BI_RET_OUTER_F },
    { "outerProduct", 2, { BI_ARG_VEC3, BI_ARG_VEC4 }, BI_RET_OUTER_F },
    { "outerProduct", 2, { BI_ARG_VEC4, BI_ARG_VEC2 }, BI_RET_OUTER_F },
    { "outerProduct", 2, { BI_ARG_VEC4, BI_ARG_VEC3 }, BI_RET_OUTER_F },
    { "outerProduct", 2, { BI_ARG_DVEC2, BI_ARG_DVEC2 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC3, BI_ARG_DVEC3 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC4, BI_ARG_DVEC4 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC2, BI_ARG_DVEC3 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC2, BI_ARG_DVEC4 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC3, BI_ARG_DVEC2 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC3, BI_ARG_DVEC4 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC4, BI_ARG_DVEC2 }, BI_RET_OUTER_D },
    { "outerProduct", 2, { BI_ARG_DVEC4, BI_ARG_DVEC3 }, BI_RET_OUTER_D },
    /* geometric */
    { "cross", 2, { BI_ARG_VEC3, BI_ARG_VEC3 }, BI_RET_VEC3 },
    { "cross", 2, { BI_ARG_DVEC3, BI_ARG_DVEC3 }, BI_RET_DVEC3 },
    /* inverse trigonometric */
    { "asin", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "acos", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "atan", 1, { BI_ARG_GENF }, BI_RET_GENF },
    { "atan", 2, { BI_ARG_GENF, BI_ARG_GENF }, BI_RET_GENF },
    /* pack / unpack (GLSL 4.60 8.4) */
    { "packUnorm2x16",   1, { BI_ARG_VEC2 }, BI_RET_UINT },
    { "unpackUnorm2x16", 1, { BI_ARG_INT }, BI_RET_VEC2 },
    { "packSnorm2x16",   1, { BI_ARG_VEC2 }, BI_RET_UINT },
    { "unpackSnorm2x16", 1, { BI_ARG_INT }, BI_RET_VEC2 },
    { "packHalf2x16",    1, { BI_ARG_VEC2 }, BI_RET_UINT },
    { "unpackHalf2x16", 1, { BI_ARG_INT }, BI_RET_VEC2 },
    /* GLSL 4.60 §8.4 — double bit pack (AGX: i64 payload, no f64 ALU). */
    { "packDouble2x32",   1, { BI_ARG_UVEC2 }, BI_RET_DOUBLE },
    { "unpackDouble2x32", 1, { BI_ARG_DOUBLE }, BI_RET_UVEC2 },
    { "packUnorm4x8",    1, { BI_ARG_VEC4 }, BI_RET_UINT },
    { "packSnorm4x8",    1, { BI_ARG_VEC4 }, BI_RET_UINT },
    { "unpackUnorm4x8",  1, { BI_ARG_INT }, BI_RET_VEC4 },
    { "unpackSnorm4x8",  1, { BI_ARG_INT }, BI_RET_VEC4 },
    /* integer / bitfield (GLSL 4.60 §8.8 / §8.3) */
    { "bitfieldExtract", 3, { BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_GENI },
    { "bitfieldInsert", 4, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_GENI },
    { "bitfieldReverse", 1, { BI_ARG_GENI }, BI_RET_GENI },
    { "bitCount", 1, { BI_ARG_GENI }, BI_RET_SGENI },
    { "findLSB", 1, { BI_ARG_GENI }, BI_RET_SGENI },
    { "findMSB", 1, { BI_ARG_GENI }, BI_RET_SGENI },
    { "uaddCarry", 3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_OUT_GENI }, BI_RET_GENI },
    { "usubBorrow", 3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_OUT_GENI }, BI_RET_GENI },
    { "umulExtended", 4, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_OUT_GENI, BI_ARG_OUT_GENI }, BI_RET_VOID },
    { "imulExtended", 4, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_OUT_GENI, BI_ARG_OUT_GENI }, BI_RET_VOID },
    { "frexp", 2, { BI_ARG_GENF, BI_ARG_OUT_GENI }, BI_RET_GENF },
    { "frexp", 2, { BI_ARG_GEND, BI_ARG_OUT_GENI }, BI_RET_GEND },
    { "ldexp", 2, { BI_ARG_GENF, BI_ARG_GENI }, BI_RET_GENF },
    { "ldexp", 2, { BI_ARG_GEND, BI_ARG_GENI }, BI_RET_GEND },
    /* GLSL 4.60 §8.3 — modf / isnan / isinf (SPIR-V builtin probe). */
    { "modf", 2, { BI_ARG_GENF, BI_ARG_OUT_GENF }, BI_RET_GENF },
    { "modf", 2, { BI_ARG_GEND, BI_ARG_OUT_GEND }, BI_RET_GEND },
    { "isnan", 1, { BI_ARG_GENF }, BI_RET_BVEC },
    { "isnan", 1, { BI_ARG_GEND }, BI_RET_BVEC },
    { "isinf", 1, { BI_ARG_GENF }, BI_RET_BVEC },
    { "isinf", 1, { BI_ARG_GEND }, BI_RET_BVEC },
    /* atomic memory (GLSL 4.60 §8.11) — first arg is an lvalue int/uint */
    { "atomicAdd", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    /* SPIRV-Cross may emit atomicAdd(atomic_uint, 0) for OpAtomicLoad. */
    { "atomicAdd", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicMin", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "atomicMax", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "atomicAnd", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "atomicOr", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "atomicXor", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "atomicExchange", 2, { BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "atomicCompSwap", 3, { BI_ARG_GENI, BI_ARG_GENI, BI_ARG_GENI }, BI_RET_GENI },
    { "atomicCounterIncrement", 1, { BI_ARG_ATOMIC }, BI_RET_UINT },
    { "atomicCounterDecrement", 1, { BI_ARG_ATOMIC }, BI_RET_UINT },
    { "atomicCounter", 1, { BI_ARG_ATOMIC }, BI_RET_UINT },
    /* GL_ARB_shader_atomic_counter_ops / GLSL 4.60 §8.11 */
    { "atomicCounterAdd", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterSubtract", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterMin", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterMax", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterAnd", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterOr", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterXor", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterExchange", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterCompSwap", 3, { BI_ARG_ATOMIC, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterAddARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterSubtractARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterMinARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterMaxARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterAndARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterOrARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterXorARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterExchangeARB", 2, { BI_ARG_ATOMIC, BI_ARG_INT }, BI_RET_UINT },
    { "atomicCounterCompSwapARB", 3, { BI_ARG_ATOMIC, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    /* Shader memory barriers (GLSL 4.60 §8.15 / §8.16).
     * barrier() is TCS + compute control-flow sync (not just a memory fence). */
    { "barrier", 0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    /* GL_ARB_shader_group_vote / GLSL 4.60 §8.18 (bool → bool). */
    { "anyInvocation", 1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "allInvocations", 1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "allInvocationsEqual", 1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "anyInvocationARB", 1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "allInvocationsARB", 1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "allInvocationsEqualARB", 1, { BI_ARG_BVEC }, BI_RET_BOOL },
    { "memoryBarrier", 0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "memoryBarrierAtomicCounter", 0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "memoryBarrierBuffer", 0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "memoryBarrierShared", 0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "memoryBarrierImage", 0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "groupMemoryBarrier", 0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    /* Image atomics (GLSL 4.60 §8.12). */
    { "imageAtomicAdd", 3, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicAdd", 3, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicAdd", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicAdd", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicMin", 3, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicMin", 3, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicMin", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicMin", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicMax", 3, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicMax", 3, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicMax", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicMax", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicAnd", 3, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicAnd", 3, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicAnd", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicAnd", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicOr", 3, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicOr", 3, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicOr", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicOr", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicXor", 3, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicXor", 3, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicXor", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicXor", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicExchange", 3, { BI_ARG_IMAGE, BI_ARG_GENI, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "imageAtomicExchange", 3, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicExchange", 3, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicExchange", 4, { BI_ARG_IMAGE, BI_ARG_GENI, BI_ARG_INT, BI_ARG_FLOAT }, BI_RET_FLOAT },
    { "imageAtomicExchange", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicExchange", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicCompSwap", 4, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicCompSwap", 4, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    { "imageAtomicCompSwap", 5, { BI_ARG_IMAGE_INT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT, BI_ARG_INT }, BI_RET_INT },
    { "imageAtomicCompSwap", 5, { BI_ARG_IMAGE_UINT, BI_ARG_GENI, BI_ARG_INT, BI_ARG_INT, BI_ARG_INT }, BI_RET_UINT },
    /* geometry shader (M3): statement-only, void */
    { "EmitVertex",          0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "EndPrimitive",        0, { BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "EmitStreamVertex",    1, { BI_ARG_INT,  BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
    { "EndStreamPrimitive",  1, { BI_ARG_INT,  BI_ARG_GENF, BI_ARG_GENF, BI_ARG_GENF }, BI_RET_VOID },
};

/* Optional trailing argument of a sparse / clamp overload (the spec's
 * bracketed "[, float bias]" and "[, int comp]"). */
typedef enum {
    BI_OPT_NONE,
    BI_OPT_BIAS, /* float bias: fragment shader only, as for texture() */
    BI_OPT_COMP, /* int comp (gather) */
} BiOptArg;

typedef struct {
    const char *name;
    uint32_t argc; /* without the optional trailing argument */
    const BiArgKind args[7];
    BiOptArg opt;
    BiRetKind ret;
} BiTexFn;

/* ARB_sparse_texture2 and ARB_sparse_texture_clamp, exactly as listed in
 * the extension specs.  Sparse variants exist only for targets with sparse
 * storage (no 1D, 1D-array or buffer samplers, no Proj forms); they return
 * the residency code and write the texel through an out parameter placed
 * after the non-sparse arguments and before the optional bias / comp.
 * Clamp variants add a float lodClamp after the coordinate, offset and
 * gradient arguments and have no rect, multisample or buffer overloads. */
static const BiTexFn kSparseClampBuiltins[] = {
    { "sparseTexelsResidentARB", 1, { BI_ARG_INT }, BI_OPT_NONE, BI_RET_BOOL },

    { "sparseTextureARB", 3, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_OUT_FLOAT }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_OUT_FLOAT }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureARB", 3, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureARB", 4, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureLodARB", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodARB", 4, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodARB", 4, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodARB", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodARB", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodARB", 4, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureOffsetARB", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetARB", 4, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetARB", 4, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureOffsetARB", 4, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureOffsetARB", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_OUT_FLOAT }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetARB", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetARB", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTexelFetchARB", 4, { BI_ARG_S2D, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchARB", 4, { BI_ARG_S3D, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchARB", 3, { BI_ARG_SRECT, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchARB", 4, { BI_ARG_S2DA, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchARB", 4, { BI_ARG_S2DMS, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchARB", 4, { BI_ARG_S2DMSA, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTexelFetchOffsetARB", 5, { BI_ARG_S2D, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchOffsetARB", 5, { BI_ARG_S3D, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchOffsetARB", 4, { BI_ARG_SRECT, BI_ARG_IVEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTexelFetchOffsetARB", 5, { BI_ARG_S2DA, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureLodOffsetARB", 5, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodOffsetARB", 5, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodOffsetARB", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureLodOffsetARB", 5, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureGradARB", 5, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradARB", 5, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureGradOffsetARB", 6, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetARB", 6, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetARB", 6, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetARB", 6, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetARB", 6, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetARB", 6, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetARB", 6, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureGatherARB", 3, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherARB", 3, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherARB", 3, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherARB", 3, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherARB", 3, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherARB", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherARB", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherARB", 4, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherARB", 4, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherARB", 4, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureGatherOffsetARB", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherOffsetARB", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherOffsetARB", 4, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherOffsetARB", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherOffsetARB", 5, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherOffsetARB", 5, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureGatherOffsetsARB", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2_ARR4, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherOffsetsARB", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2_ARR4, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherOffsetsARB", 4, { BI_ARG_SRECT, BI_ARG_VEC2, BI_ARG_IVEC2_ARR4, BI_ARG_OUT_GVEC4 }, BI_OPT_COMP, BI_RET_INT },
    { "sparseTextureGatherOffsetsARB", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2_ARR4, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherOffsetsARB", 5, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_IVEC2_ARR4, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGatherOffsetsARB", 5, { BI_ARG_SRECT_SHADOW, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_IVEC2_ARR4, BI_ARG_OUT_VEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseImageLoadARB", 3, { BI_ARG_I2D, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseImageLoadARB", 3, { BI_ARG_I3D, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseImageLoadARB", 3, { BI_ARG_IRECT, BI_ARG_IVEC2, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseImageLoadARB", 3, { BI_ARG_ICUBE, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseImageLoadARB", 3, { BI_ARG_I2DA, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseImageLoadARB", 3, { BI_ARG_ICUBEA, BI_ARG_IVEC3, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseImageLoadARB", 4, { BI_ARG_I2DMS, BI_ARG_IVEC2, BI_ARG_INT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseImageLoadARB", 4, { BI_ARG_I2DMSA, BI_ARG_IVEC3, BI_ARG_INT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "sparseTextureClampARB", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureClampARB", 4, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureClampARB", 4, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureClampARB", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureClampARB", 4, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureClampARB", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureClampARB", 4, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureClampARB", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureClampARB", 5, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },

    { "textureClampARB", 3, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureClampARB", 3, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureClampARB", 3, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureClampARB", 3, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureClampARB", 3, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_FLOAT },
    { "textureClampARB", 3, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_FLOAT },
    { "textureClampARB", 3, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_FLOAT },
    { "textureClampARB", 3, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureClampARB", 3, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureClampARB", 3, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureClampARB", 3, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_FLOAT },
    { "textureClampARB", 3, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureClampARB", 4, { BI_ARG_SCUBEA_SHADOW, BI_ARG_VEC4, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },

    { "sparseTextureOffsetClampARB", 5, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetClampARB", 5, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_IVEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetClampARB", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetClampARB", 5, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_BIAS, BI_RET_INT },
    { "sparseTextureOffsetClampARB", 5, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },

    { "textureOffsetClampARB", 4, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureOffsetClampARB", 4, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureOffsetClampARB", 4, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_IVEC3, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureOffsetClampARB", 4, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_FLOAT },
    { "textureOffsetClampARB", 4, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_FLOAT },
    { "textureOffsetClampARB", 4, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureOffsetClampARB", 4, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_SAMP },
    { "textureOffsetClampARB", 4, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_BIAS, BI_RET_FLOAT },
    { "textureOffsetClampARB", 4, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },

    { "sparseTextureGradClampARB", 6, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradClampARB", 6, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradClampARB", 6, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradClampARB", 6, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradClampARB", 6, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradClampARB", 6, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradClampARB", 6, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradClampARB", 6, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },

    { "textureGradClampARB", 5, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradClampARB", 5, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradClampARB", 5, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradClampARB", 5, { BI_ARG_SCUBE, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradClampARB", 5, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradClampARB", 5, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradClampARB", 5, { BI_ARG_SCUBE_SHADOW, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradClampARB", 5, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradClampARB", 5, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradClampARB", 5, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradClampARB", 5, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradClampARB", 5, { BI_ARG_SCUBEA, BI_ARG_VEC4, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },

    { "sparseTextureGradOffsetClampARB", 7, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetClampARB", 7, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_IVEC3, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetClampARB", 7, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetClampARB", 7, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_GVEC4 }, BI_OPT_NONE, BI_RET_INT },
    { "sparseTextureGradOffsetClampARB", 7, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT, BI_ARG_OUT_FLOAT }, BI_OPT_NONE, BI_RET_INT },

    { "textureGradOffsetClampARB", 6, { BI_ARG_S1D, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S2D, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S3D, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_VEC3, BI_ARG_IVEC3, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S1D_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S2D_SHADOW, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S1DA, BI_ARG_VEC2, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S2DA, BI_ARG_VEC3, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_SAMP },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S1DA_SHADOW, BI_ARG_VEC3, BI_ARG_FLOAT, BI_ARG_FLOAT, BI_ARG_INT, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
    { "textureGradOffsetClampARB", 6, { BI_ARG_S2DA_SHADOW, BI_ARG_VEC4, BI_ARG_VEC2, BI_ARG_VEC2, BI_ARG_IVEC2, BI_ARG_FLOAT }, BI_OPT_NONE, BI_RET_FLOAT },
};

/* Does `t` satisfy a BI_ARG_GENF parameter?  Sets *gen_dim to the matched
 * dimensionality on success.  When `allow_conv` is non-zero, GLSL 4.60 §4.1.10
 * implicit int/uint -> float (scalar and vector) conversions are accepted. */
static int bif_gen_matches(const MGLIRType *t, uint32_t *gen_dim,
                           int allow_conv)
{
    if (!t) {
        return 0;
    }
    if (t->scalar != MGLIR_SCALAR_FLOAT &&
        !(allow_conv &&
          (t->scalar == MGLIR_SCALAR_INT || t->scalar == MGLIR_SCALAR_UINT))) {
        return 0;
    }
    if (t->kind == MGLIR_TYPE_VECTOR) {
        *gen_dim = t->cols;
        return 1;
    }
    if (t->kind == MGLIR_TYPE_SCALAR) {
        *gen_dim = 1;
        return 1;
    }
    return 0;
}

/* Does `t` satisfy a BI_ARG_GEND parameter?  When `allow_conv` is non-zero,
 * GLSL 4.60 §4.1.10 implicit float/int/uint -> double conversions are accepted. */
static int bif_gend_matches(const MGLIRType *t, uint32_t *gen_dim,
                            int allow_conv)
{
    if (!t) {
        return 0;
    }
    if (t->scalar != MGLIR_SCALAR_DOUBLE &&
        !(allow_conv &&
          (t->scalar == MGLIR_SCALAR_FLOAT ||
           t->scalar == MGLIR_SCALAR_INT ||
           t->scalar == MGLIR_SCALAR_UINT))) {
        return 0;
    }
    if (t->kind == MGLIR_TYPE_VECTOR) {
        *gen_dim = t->cols;
        return 1;
    }
    if (t->kind == MGLIR_TYPE_SCALAR) {
        *gen_dim = 1;
        return 1;
    }
    return 0;
}

/* Does `t` satisfy a BI_ARG_GENI parameter (int/uint genType)?  Sets
 * *gen_dim and *gen_unsigned (signedness of the matched scalar). */
static int bif_geni_matches(const MGLIRType *t, uint32_t *gen_dim,
                            uint32_t *gen_unsigned)
{
    if (!t || (t->scalar != MGLIR_SCALAR_INT && t->scalar != MGLIR_SCALAR_UINT)) {
        return 0;
    }
    if (t->kind == MGLIR_TYPE_VECTOR) {
        *gen_dim = t->cols;
        *gen_unsigned = (t->scalar == MGLIR_SCALAR_UINT);
        return 1;
    }
    if (t->kind == MGLIR_TYPE_SCALAR) {
        *gen_dim = 1;
        *gen_unsigned = (t->scalar == MGLIR_SCALAR_UINT);
        return 1;
    }
    return 0;
}

/* Signedness carried out of the last matched BI_ARG_GENI (set per
 * signature by the arg-matching loop in builtin_call_type). */
static uint32_t bif_geni_unsigned;

static int bif_arg_matches_ex(const MGLIRType *t, BiArgKind k,
                              uint32_t *gen_dim, int allow_conv)
{
    if (!t) {
        return 0;
    }
    switch (k) {
    case BI_ARG_GENF:
        return bif_gen_matches(t, gen_dim, allow_conv);
    case BI_ARG_GEND:
        return bif_gend_matches(t, gen_dim, allow_conv);
    case BI_ARG_GENI:
        return bif_geni_matches(t, gen_dim, &bif_geni_unsigned);
    case BI_ARG_OUT_GENI:
        return bif_geni_matches(t, gen_dim, &bif_geni_unsigned);
    case BI_ARG_OUT_GENF:
        return bif_gen_matches(t, gen_dim, 0);
    case BI_ARG_OUT_GEND:
        return bif_gend_matches(t, gen_dim, 0);
    case BI_ARG_FLOAT:
        return t->kind == MGLIR_TYPE_SCALAR &&
               (t->scalar == MGLIR_SCALAR_FLOAT ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_INT:
        return t->kind == MGLIR_TYPE_SCALAR &&
               (t->scalar == MGLIR_SCALAR_INT || t->scalar == MGLIR_SCALAR_UINT);
    case BI_ARG_VEC2:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 2 &&
               (t->scalar == MGLIR_SCALAR_FLOAT ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_VEC3:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 3 &&
               (t->scalar == MGLIR_SCALAR_FLOAT ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_VEC4:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 4 &&
               (t->scalar == MGLIR_SCALAR_FLOAT ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_MAT2:
        return t->kind == MGLIR_TYPE_MATRIX && t->cols == 2 && t->rows == 2 &&
               t->scalar == MGLIR_SCALAR_FLOAT;
    case BI_ARG_MAT3:
        return t->kind == MGLIR_TYPE_MATRIX && t->cols == 3 && t->rows == 3 &&
               t->scalar == MGLIR_SCALAR_FLOAT;
    case BI_ARG_MAT4:
        return t->kind == MGLIR_TYPE_MATRIX && t->cols == 4 && t->rows == 4 &&
               t->scalar == MGLIR_SCALAR_FLOAT;
    case BI_ARG_MATF:
        return t->kind == MGLIR_TYPE_MATRIX &&
               t->scalar == MGLIR_SCALAR_FLOAT &&
               t->cols >= 2 && t->cols <= 4 && t->rows >= 2 && t->rows <= 4;
    case BI_ARG_S2D:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_2D &&
               !t->tex_depth;
    case BI_ARG_S1D:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_1D &&
               !t->tex_depth;
    case BI_ARG_S1DA:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_1D_ARRAY && !t->tex_depth;
    case BI_ARG_SRECT:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_2D_RECT && !t->tex_depth;
    case BI_ARG_S2DA:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_2D_ARRAY && !t->tex_depth;
    case BI_ARG_S2DMS:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_2D_MS && !t->tex_depth;
    case BI_ARG_S2DMSA:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_2D_MS_ARRAY && !t->tex_depth;
    case BI_ARG_S3D:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_3D &&
               !t->tex_depth;
    case BI_ARG_SCUBE:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_CUBE &&
               !t->tex_depth;
    case BI_ARG_SCUBEA:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_CUBE_ARRAY && !t->tex_depth;
    case BI_ARG_S1D_SHADOW:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_1D &&
               t->tex_depth;
    case BI_ARG_S2D_SHADOW:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_2D &&
               t->tex_depth;
    case BI_ARG_SCUBE_SHADOW:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_CUBE &&
               t->tex_depth;
    case BI_ARG_SRECT_SHADOW:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_2D_RECT && t->tex_depth;
    case BI_ARG_S1DA_SHADOW:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_1D_ARRAY && t->tex_depth;
    case BI_ARG_S2DA_SHADOW:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_2D_ARRAY && t->tex_depth;
    case BI_ARG_SCUBEA_SHADOW:
        return t->kind == MGLIR_TYPE_SAMPLER &&
               t->tex_kind == MGLIR_TEX_CUBE_ARRAY && t->tex_depth;
    case BI_ARG_SBUF:
        return t->kind == MGLIR_TYPE_SAMPLER && t->tex_kind == MGLIR_TEX_BUFFER &&
               !t->tex_depth;
    case BI_ARG_I2D:
        return t->kind == MGLIR_TYPE_IMAGE && t->tex_kind == MGLIR_TEX_2D;
    case BI_ARG_I2D_INT:
        return t->kind == MGLIR_TYPE_IMAGE && t->tex_kind == MGLIR_TEX_2D &&
               t->tex_storage == MGLIR_SCALAR_INT;
    case BI_ARG_I2D_UINT:
        return t->kind == MGLIR_TYPE_IMAGE && t->tex_kind == MGLIR_TEX_2D &&
               t->tex_storage == MGLIR_SCALAR_UINT;
    case BI_ARG_I2DA_INT:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_kind == MGLIR_TEX_2D_ARRAY &&
               t->tex_storage == MGLIR_SCALAR_INT;
    case BI_ARG_I2DA_UINT:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_kind == MGLIR_TEX_2D_ARRAY &&
               t->tex_storage == MGLIR_SCALAR_UINT;
    case BI_ARG_I3D:
        return t->kind == MGLIR_TYPE_IMAGE && t->tex_kind == MGLIR_TEX_3D;
    case BI_ARG_IRECT:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_kind == MGLIR_TEX_2D_RECT;
    case BI_ARG_ICUBE:
        return t->kind == MGLIR_TYPE_IMAGE && t->tex_kind == MGLIR_TEX_CUBE;
    case BI_ARG_I2DA:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_kind == MGLIR_TEX_2D_ARRAY;
    case BI_ARG_ICUBEA:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_kind == MGLIR_TEX_CUBE_ARRAY;
    case BI_ARG_I2DMS:
        return t->kind == MGLIR_TYPE_IMAGE && t->tex_kind == MGLIR_TEX_2D_MS;
    case BI_ARG_I2DMSA:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_kind == MGLIR_TEX_2D_MS_ARRAY;
    case BI_ARG_IMAGE:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_storage == MGLIR_SCALAR_FLOAT;
    case BI_ARG_IMAGE_INT:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_storage == MGLIR_SCALAR_INT;
    case BI_ARG_IMAGE_UINT:
        return t->kind == MGLIR_TYPE_IMAGE &&
               t->tex_storage == MGLIR_SCALAR_UINT;
    case BI_ARG_IVEC2:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 2 &&
               t->scalar == MGLIR_SCALAR_INT;
    case BI_ARG_IVEC3:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 3 &&
               t->scalar == MGLIR_SCALAR_INT;
    case BI_ARG_IVEC4:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 4 &&
               t->scalar == MGLIR_SCALAR_INT;
    case BI_ARG_IVEC2_ARR4:
        return t->kind == MGLIR_TYPE_ARRAY && t->array_size == 4 &&
               t->elem_type && t->elem_type->kind == MGLIR_TYPE_VECTOR &&
               t->elem_type->cols == 2 &&
               t->elem_type->scalar == MGLIR_SCALAR_INT;
    case BI_ARG_UVEC2:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 2 &&
               t->scalar == MGLIR_SCALAR_UINT;
    case BI_ARG_UVEC4:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 4 &&
               t->scalar == MGLIR_SCALAR_UINT;
    case BI_ARG_DOUBLE:
        return t->kind == MGLIR_TYPE_SCALAR &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_FLOAT ||
                                t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_DVEC2:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 2 &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_FLOAT ||
                                t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_DVEC3:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 3 &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_FLOAT ||
                                t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_DVEC4:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 4 &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && (t->scalar == MGLIR_SCALAR_FLOAT ||
                                t->scalar == MGLIR_SCALAR_INT ||
                                t->scalar == MGLIR_SCALAR_UINT)));
    case BI_ARG_DMAT2:
        return t->kind == MGLIR_TYPE_MATRIX && t->cols == 2 && t->rows == 2 &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && t->scalar == MGLIR_SCALAR_FLOAT));
    case BI_ARG_DMAT3:
        return t->kind == MGLIR_TYPE_MATRIX && t->cols == 3 && t->rows == 3 &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && t->scalar == MGLIR_SCALAR_FLOAT));
    case BI_ARG_DMAT4:
        return t->kind == MGLIR_TYPE_MATRIX && t->cols == 4 && t->rows == 4 &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && t->scalar == MGLIR_SCALAR_FLOAT));
    case BI_ARG_MATD:
        return t->kind == MGLIR_TYPE_MATRIX &&
               (t->scalar == MGLIR_SCALAR_DOUBLE ||
                (allow_conv && t->scalar == MGLIR_SCALAR_FLOAT)) &&
               t->cols >= 2 && t->cols <= 4 && t->rows >= 2 && t->rows <= 4;
    case BI_ARG_ATOMIC:
        return t->kind == MGLIR_TYPE_ATOMIC_COUNTER;
    case BI_ARG_BVEC:
        if (t->scalar != MGLIR_SCALAR_BOOL) {
            return 0;
        }
        if (t->kind == MGLIR_TYPE_VECTOR) {
            *gen_dim = t->cols;
            return 1;
        }
        if (t->kind == MGLIR_TYPE_SCALAR) {
            *gen_dim = 1;
            return 1;
        }
        return 0;
    default:
        return 0;
    }
}

static int bif_arg_matches(const MGLIRType *t, BiArgKind k, uint32_t *gen_dim)
{
    return bif_arg_matches_ex(t, k, gen_dim, 1);
}

/* GLSL 4.60 §8.9: optional bias parameters on texture / textureProj /
 * textureOffset / textureProjOffset are fragment-shader only.  The lone
 * exception is texture(samplerCubeArrayShadow, P, compare) — the float is
 * the compare ref, not a bias. */
static int bif_is_frag_bias_overload(const BiFn *f)
{
    if (!f || !f->name) {
        return 0;
    }
    if (strcmp(f->name, "texture") == 0) {
        if (f->argc == 4 && f->args[0] == BI_ARG_SCUBEA_SHADOW) {
            return 1; /* compare + bias (EXT_texture_shadow_lod) */
        }
        if (f->argc == 3 && f->args[2] == BI_ARG_FLOAT &&
            f->args[0] != BI_ARG_SCUBEA_SHADOW) {
            return 1;
        }
        return 0;
    }
    if (strcmp(f->name, "textureOffset") == 0 && f->argc >= 4 &&
        f->args[f->argc - 1u] == BI_ARG_FLOAT) {
        return 1;
    }
    if (strcmp(f->name, "textureProj") == 0 && f->argc == 3 &&
        f->args[2] == BI_ARG_FLOAT) {
        return 1;
    }
    if (strcmp(f->name, "textureProjOffset") == 0 && f->argc == 4 &&
        f->args[3] == BI_ARG_FLOAT) {
        return 1;
    }
    return 0;
}

/* Argument match for kSparseClampBuiltins.  `tex` is the call's first
 * argument (the sampler or image), whose storage fixes the gvec4 texel. */
static int sparse_clamp_arg_matches(const MGLIRType *t, BiArgKind k,
                                    const MGLIRType *tex)
{
    uint32_t unused = 0;
    if (!t) {
        return 0;
    }
    switch (k) {
    case BI_ARG_VEC2:
    case BI_ARG_VEC3:
    case BI_ARG_VEC4: {
        /* GLSL 4.60 §4.1.10: an int or uint vector converts implicitly to
         * the float vector of the same size. */
        const uint32_t n = k == BI_ARG_VEC2 ? 2u : k == BI_ARG_VEC3 ? 3u : 4u;
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == n &&
               (t->scalar == MGLIR_SCALAR_FLOAT ||
                t->scalar == MGLIR_SCALAR_INT ||
                t->scalar == MGLIR_SCALAR_UINT);
    }
    case BI_ARG_OUT_GVEC4:
        return tex && t->kind == MGLIR_TYPE_VECTOR && t->cols == 4 &&
               t->scalar == tex->tex_storage;
    case BI_ARG_OUT_FLOAT:
        return t->kind == MGLIR_TYPE_SCALAR && t->scalar == MGLIR_SCALAR_FLOAT;
    case BI_ARG_OUT_VEC4:
        return t->kind == MGLIR_TYPE_VECTOR && t->cols == 4 &&
               t->scalar == MGLIR_SCALAR_FLOAT;
    default:
        return bif_arg_matches(t, k, &unused);
    }
}

/* Resolve an ARB_sparse_texture2 / ARB_sparse_texture_clamp call against
 * kSparseClampBuiltins.  Returns the result type (caller owns it) or NULL;
 * *known is set when `name` belongs to the table. */
static MGLIRType *sparse_clamp_call_type(const char *name,
                                         const MGLIRType *const *arg_types,
                                         uint32_t argc, int stage, int *known)
{
    const size_t n = sizeof(kSparseClampBuiltins) /
                     sizeof(kSparseClampBuiltins[0]);
    for (size_t i = 0; i < n; i++) {
        const BiTexFn *f = &kSparseClampBuiltins[i];
        if (strcmp(f->name, name) != 0) {
            continue;
        }
        *known = 1;
        const int with_opt = f->opt != BI_OPT_NONE && argc == f->argc + 1u;
        if (argc != f->argc && !with_opt) {
            continue;
        }
        if (with_opt) {
            uint32_t unused = 0;
            const MGLIRType *last = arg_types[argc - 1u];
            if (f->opt == BI_OPT_BIAS &&
                (stage != MGL_STAGE_FRAGMENT ||
                 !bif_arg_matches(last, BI_ARG_FLOAT, &unused))) {
                continue;
            }
            if (f->opt == BI_OPT_COMP &&
                !bif_arg_matches(last, BI_ARG_INT, &unused)) {
                continue;
            }
        }
        const MGLIRType *tex = arg_types[0];
        int ok = 1;
        for (uint32_t j = 0; j < f->argc && ok; j++) {
            ok = sparse_clamp_arg_matches(arg_types[j], f->args[j], tex);
        }
        if (!ok) {
            continue;
        }
        switch (f->ret) {
        case BI_RET_BOOL:
            return mglIRTypeScalar(MGLIR_SCALAR_BOOL);
        case BI_RET_FLOAT:
            return mglIRTypeScalar(MGLIR_SCALAR_FLOAT);
        case BI_RET_SAMP:
            return mglIRTypeVector(tex->tex_storage, 4);
        default:
            return mglIRTypeScalar(MGLIR_SCALAR_INT);
        }
    }
    return NULL;
}

/* Match a builtin call.  On success returns a new MGLIRType for the result
 * (caller owns it), on failure returns NULL and sets *known (1 = the name is
 * a builtin but no signature matched, 0 = unknown name). */
static MGLIRType *builtin_call_type(const char *name,
                                    const MGLIRType *const *arg_types,
                                    uint32_t argc, int stage, int *known)
{
    *known = 0;
    if (name && strcmp(name, "ballotARB") == 0) {
        *known = 1;
        if (argc == 1 && arg_types[0] &&
            arg_types[0]->kind == MGLIR_TYPE_SCALAR &&
            arg_types[0]->scalar == MGLIR_SCALAR_BOOL)
            return mglIRTypeScalar(MGLIR_SCALAR_UINT64);
        return NULL;
    }
    if (name && (strcmp(name, "readInvocationARB") == 0 ||
                 strcmp(name, "readFirstInvocationARB") == 0)) {
        *known = 1;
        const uint32_t expected = strcmp(name, "readInvocationARB") == 0 ? 2u : 1u;
        if (argc != expected || !arg_types[0])
            return NULL;
        const MGLIRType *value = arg_types[0];
        const int valid_value =
            (value->kind == MGLIR_TYPE_SCALAR || value->kind == MGLIR_TYPE_VECTOR) &&
            (value->scalar == MGLIR_SCALAR_FLOAT ||
             value->scalar == MGLIR_SCALAR_INT ||
             value->scalar == MGLIR_SCALAR_UINT);
        if (!valid_value)
            return NULL;
        if (expected == 2u && (!arg_types[1] ||
            arg_types[1]->kind != MGLIR_TYPE_SCALAR ||
            arg_types[1]->scalar != MGLIR_SCALAR_UINT))
            return NULL;
        return ir_type_clone(value);
    }
    /* GL_KHR_shader_subgroup_* — signatures only; feature gating is done at
     * the call site via tu->ext_shader_subgroup (parser #extension bits). */
    if (name && strncmp(name, "subgroup", 8) == 0) {
        *known = 1;
        const MGLIRType *a0 = argc > 0 ? arg_types[0] : NULL;
        const MGLIRType *a1 = argc > 1 ? arg_types[1] : NULL;
        int a0_uvec4 = a0 && a0->kind == MGLIR_TYPE_VECTOR && a0->cols == 4 &&
                       a0->scalar == MGLIR_SCALAR_UINT;
        int a0_bool = a0 && a0->kind == MGLIR_TYPE_SCALAR &&
                      a0->scalar == MGLIR_SCALAR_BOOL;
        int a0_gen =
            a0 &&
            (a0->kind == MGLIR_TYPE_SCALAR || a0->kind == MGLIR_TYPE_VECTOR) &&
            (a0->scalar == MGLIR_SCALAR_FLOAT || a0->scalar == MGLIR_SCALAR_INT ||
             a0->scalar == MGLIR_SCALAR_UINT || a0->scalar == MGLIR_SCALAR_BOOL);
        int a1_uint = a1 && a1->kind == MGLIR_TYPE_SCALAR &&
                      a1->scalar == MGLIR_SCALAR_UINT;
        if (strcmp(name, "subgroupBarrier") == 0 ||
            strcmp(name, "subgroupMemoryBarrier") == 0 ||
            strcmp(name, "subgroupMemoryBarrierBuffer") == 0 ||
            strcmp(name, "subgroupMemoryBarrierShared") == 0 ||
            strcmp(name, "subgroupMemoryBarrierImage") == 0)
            return argc == 0 ? mglIRTypeScalar(MGLIR_SCALAR_VOID) : NULL;
        if (strcmp(name, "subgroupElect") == 0)
            return argc == 0 ? mglIRTypeScalar(MGLIR_SCALAR_BOOL) : NULL;
        if (strcmp(name, "subgroupAll") == 0 ||
            strcmp(name, "subgroupAny") == 0)
            return (argc == 1 && a0_bool) ? mglIRTypeScalar(MGLIR_SCALAR_BOOL)
                                         : NULL;
        if (strcmp(name, "subgroupAllEqual") == 0)
            return (argc == 1 && a0_gen) ? mglIRTypeScalar(MGLIR_SCALAR_BOOL)
                                        : NULL;
        if (strcmp(name, "subgroupBallot") == 0)
            return (argc == 1 && a0_bool)
                       ? mglIRTypeVector(MGLIR_SCALAR_UINT, 4)
                       : NULL;
        if (strcmp(name, "subgroupInverseBallot") == 0)
            return (argc == 1 && a0_uvec4) ? mglIRTypeScalar(MGLIR_SCALAR_BOOL)
                                          : NULL;
        if (strcmp(name, "subgroupBallotBitExtract") == 0)
            return (argc == 2 && a0_uvec4 && a1_uint)
                       ? mglIRTypeScalar(MGLIR_SCALAR_BOOL)
                       : NULL;
        if (strcmp(name, "subgroupBallotBitCount") == 0 ||
            strcmp(name, "subgroupBallotInclusiveBitCount") == 0 ||
            strcmp(name, "subgroupBallotExclusiveBitCount") == 0 ||
            strcmp(name, "subgroupBallotFindLSB") == 0 ||
            strcmp(name, "subgroupBallotFindMSB") == 0)
            return (argc == 1 && a0_uvec4) ? mglIRTypeScalar(MGLIR_SCALAR_UINT)
                                          : NULL;
        if (strcmp(name, "subgroupBroadcast") == 0 ||
            strcmp(name, "subgroupShuffle") == 0 ||
            strcmp(name, "subgroupShuffleXor") == 0 ||
            strcmp(name, "subgroupShuffleUp") == 0 ||
            strcmp(name, "subgroupShuffleDown") == 0 ||
            strcmp(name, "subgroupQuadBroadcast") == 0)
            return (argc == 2 && a0_gen && a1_uint) ? ir_type_clone(a0) : NULL;
        if (strcmp(name, "subgroupAnd") == 0 ||
            strcmp(name, "subgroupOr") == 0 ||
            strcmp(name, "subgroupXor") == 0) {
            int a0_logic =
                a0 &&
                (a0->kind == MGLIR_TYPE_SCALAR ||
                 a0->kind == MGLIR_TYPE_VECTOR) &&
                (a0->scalar == MGLIR_SCALAR_INT ||
                 a0->scalar == MGLIR_SCALAR_UINT ||
                 a0->scalar == MGLIR_SCALAR_BOOL);
            return (argc == 1 && a0_logic) ? ir_type_clone(a0) : NULL;
        }
        if (strcmp(name, "subgroupBroadcastFirst") == 0 ||
            strcmp(name, "subgroupQuadSwapHorizontal") == 0 ||
            strcmp(name, "subgroupQuadSwapVertical") == 0 ||
            strcmp(name, "subgroupQuadSwapDiagonal") == 0 ||
            strcmp(name, "subgroupAdd") == 0 ||
            strcmp(name, "subgroupMul") == 0 ||
            strcmp(name, "subgroupMin") == 0 ||
            strcmp(name, "subgroupMax") == 0 ||
            strcmp(name, "subgroupInclusiveAdd") == 0 ||
            strcmp(name, "subgroupInclusiveMul") == 0 ||
            strcmp(name, "subgroupExclusiveAdd") == 0 ||
            strcmp(name, "subgroupExclusiveMul") == 0)
            return (argc == 1 && a0_gen) ? ir_type_clone(a0) : NULL;
        return NULL;
    }
    if (name) {
        MGLIRType *st = sparse_clamp_call_type(name, arg_types, argc, stage,
                                               known);
        if (*known) {
            return st;
        }
    }
    /* Pass 0: exact matches (so abs(ivec3) / min(ivec3, ivec3) pick GENI).
     * Pass 1: allow GLSL 4.60 §4.1.10 implicit int/uint -> float conversions
     * (so length(ivec3) / mix(10, 4, float) resolve to float overloads). */
    for (int pass = 0; pass < 2; pass++) {
    for (size_t i = 0; i < sizeof(kBuiltins) / sizeof(kBuiltins[0]); i++) {
        const BiFn *f = &kBuiltins[i];
        if (strcmp(f->name, name) != 0) {
            continue;
        }
        *known = 1;
        if (f->argc != argc) {
            continue;
        }
        if (stage != MGL_STAGE_FRAGMENT && bif_is_frag_bias_overload(f)) {
            continue;
        }
        uint32_t gen_dim = 0;
        uint32_t mat_cols = 0, mat_rows = 0;
        bif_geni_unsigned = 0;
        int ok = 1;
        for (uint32_t j = 0; j < argc; j++) {
            uint32_t d = 0;
            if (!bif_arg_matches_ex(arg_types[j], f->args[j], &d, pass)) {
                ok = 0;
                break;
            }
            if (f->args[j] == BI_ARG_GENF || f->args[j] == BI_ARG_GENI ||
                f->args[j] == BI_ARG_GEND || f->args[j] == BI_ARG_OUT_GENI ||
                f->args[j] == BI_ARG_OUT_GENF ||
                f->args[j] == BI_ARG_OUT_GEND || f->args[j] == BI_ARG_BVEC) {
                if (gen_dim == 0) {
                    gen_dim = d;
                } else if (gen_dim != d) {
                    ok = 0;
                    break;
                }
            }
            if ((f->args[j] == BI_ARG_MATF || f->args[j] == BI_ARG_MATD) &&
                arg_types[j]) {
                if (mat_cols == 0) {
                    mat_cols = arg_types[j]->cols;
                    mat_rows = arg_types[j]->rows;
                } else if (mat_cols != arg_types[j]->cols ||
                           mat_rows != arg_types[j]->rows) {
                    ok = 0;
                    break;
                }
            }
        }
        if (!ok) {
            continue;
        }
        switch (f->ret) {
        case BI_RET_GENF:
            return gen_dim > 1 ? mglIRTypeVector(MGLIR_SCALAR_FLOAT, gen_dim)
                               : mglIRTypeScalar(MGLIR_SCALAR_FLOAT);
        case BI_RET_GENI:
            return gen_dim > 1
                ? mglIRTypeVector(bif_geni_unsigned ? MGLIR_SCALAR_UINT
                                                    : MGLIR_SCALAR_INT,
                                  gen_dim)
                : mglIRTypeScalar(bif_geni_unsigned ? MGLIR_SCALAR_UINT
                                                    : MGLIR_SCALAR_INT);
        case BI_RET_SGENI:
            return gen_dim > 1 ? mglIRTypeVector(MGLIR_SCALAR_INT, gen_dim)
                               : mglIRTypeScalar(MGLIR_SCALAR_INT);
        case BI_RET_UGENI:
            return gen_dim > 1 ? mglIRTypeVector(MGLIR_SCALAR_UINT, gen_dim)
                               : mglIRTypeScalar(MGLIR_SCALAR_UINT);
        case BI_RET_FLOAT:
            return mglIRTypeScalar(MGLIR_SCALAR_FLOAT);
        case BI_RET_UINT:
            return mglIRTypeScalar(MGLIR_SCALAR_UINT);
        case BI_RET_INT:
            return mglIRTypeScalar(MGLIR_SCALAR_INT);
        case BI_RET_BOOL:
            return mglIRTypeScalar(MGLIR_SCALAR_BOOL);
        case BI_RET_BVEC:
            return gen_dim > 1 ? mglIRTypeVector(MGLIR_SCALAR_BOOL, gen_dim)
                               : mglIRTypeScalar(MGLIR_SCALAR_BOOL);
        case BI_RET_VEC2:
            return mglIRTypeVector(MGLIR_SCALAR_FLOAT, 2);
        case BI_RET_VEC3:
            return mglIRTypeVector(MGLIR_SCALAR_FLOAT, 3);
        case BI_RET_VEC4:
            return mglIRTypeVector(MGLIR_SCALAR_FLOAT, 4);
        case BI_RET_IVEC2:
            return mglIRTypeVector(MGLIR_SCALAR_INT, 2);
        case BI_RET_IVEC3:
            return mglIRTypeVector(MGLIR_SCALAR_INT, 3);
        case BI_RET_UVEC2:
            return mglIRTypeVector(MGLIR_SCALAR_UINT, 2);
        case BI_RET_DOUBLE:
            return mglIRTypeScalar(MGLIR_SCALAR_DOUBLE);
        case BI_RET_GEND:
            return gen_dim > 1 ? mglIRTypeVector(MGLIR_SCALAR_DOUBLE, gen_dim)
                               : mglIRTypeScalar(MGLIR_SCALAR_DOUBLE);
        case BI_RET_DVEC3:
            return mglIRTypeVector(MGLIR_SCALAR_DOUBLE, 3);
        case BI_RET_DMAT2:
            return mglIRTypeMatrix(MGLIR_SCALAR_DOUBLE, 2, 2);
        case BI_RET_DMAT3:
            return mglIRTypeMatrix(MGLIR_SCALAR_DOUBLE, 3, 3);
        case BI_RET_DMAT4:
            return mglIRTypeMatrix(MGLIR_SCALAR_DOUBLE, 4, 4);
        case BI_RET_MATD:
            if (argc >= 1 && arg_types[0] &&
                arg_types[0]->kind == MGLIR_TYPE_MATRIX)
                return mglIRTypeMatrix(MGLIR_SCALAR_DOUBLE,
                                       arg_types[0]->cols,
                                       arg_types[0]->rows);
            return NULL;
        case BI_RET_TRANSPOSE_D:
            if (argc >= 1 && arg_types[0] &&
                arg_types[0]->kind == MGLIR_TYPE_MATRIX)
                return mglIRTypeMatrix(MGLIR_SCALAR_DOUBLE,
                                       arg_types[0]->rows,
                                       arg_types[0]->cols);
            return NULL;
        case BI_RET_OUTER_F:
            if (argc >= 2 && arg_types[0] && arg_types[1] &&
                arg_types[0]->kind == MGLIR_TYPE_VECTOR &&
                arg_types[1]->kind == MGLIR_TYPE_VECTOR)
                return mglIRTypeMatrix(MGLIR_SCALAR_FLOAT,
                                       arg_types[1]->cols,
                                       arg_types[0]->cols);
            return NULL;
        case BI_RET_OUTER_D:
            if (argc >= 2 && arg_types[0] && arg_types[1] &&
                arg_types[0]->kind == MGLIR_TYPE_VECTOR &&
                arg_types[1]->kind == MGLIR_TYPE_VECTOR)
                return mglIRTypeMatrix(MGLIR_SCALAR_DOUBLE,
                                       arg_types[1]->cols,
                                       arg_types[0]->cols);
            return NULL;
        case BI_RET_SAMP: {
            MGLIRScalar st = MGLIR_SCALAR_FLOAT;
            for (uint32_t j = 0; j < f->argc; j++) {
                if (arg_types[j] &&
                    (arg_types[j]->kind == MGLIR_TYPE_SAMPLER ||
                     arg_types[j]->kind == MGLIR_TYPE_IMAGE)) {
                    st = arg_types[j]->tex_storage;
                    break;
                }
            }
            return mglIRTypeVector(st, 4);
        }
        case BI_RET_MAT2:
            return mglIRTypeMatrix(MGLIR_SCALAR_FLOAT, 2, 2);
        case BI_RET_MAT3:
            return mglIRTypeMatrix(MGLIR_SCALAR_FLOAT, 3, 3);
        case BI_RET_MAT4:
            return mglIRTypeMatrix(MGLIR_SCALAR_FLOAT, 4, 4);
        case BI_RET_MATF:
            if (argc >= 1 && arg_types[0] &&
                arg_types[0]->kind == MGLIR_TYPE_MATRIX)
                return mglIRTypeMatrix(MGLIR_SCALAR_FLOAT,
                                       arg_types[0]->cols,
                                       arg_types[0]->rows);
            return NULL;
        case BI_RET_TRANSPOSE:
            if (argc >= 1 && arg_types[0] &&
                arg_types[0]->kind == MGLIR_TYPE_MATRIX)
                return mglIRTypeMatrix(MGLIR_SCALAR_FLOAT,
                                       arg_types[0]->rows,
                                       arg_types[0]->cols);
            return NULL;
        case BI_RET_VOID:
            return mglIRTypeScalar(MGLIR_SCALAR_VOID);
        case BI_RET_IMAGESIZE: {
            /* GLSL 4.60 §8.12: 1D/buffer → int; 2D/rect/cube/2DMS/1DArray
             * → ivec2; 3D/2DArray/cubeArray/2DMSArray → ivec3. */
            const MGLIRType *it = argc >= 1 ? arg_types[0] : NULL;
            while (it && it->kind == MGLIR_TYPE_ARRAY)
                it = it->elem_type;
            MGLIRTexKind tk = (it && (it->kind == MGLIR_TYPE_IMAGE ||
                                      it->kind == MGLIR_TYPE_SAMPLER))
                                  ? it->tex_kind
                                  : MGLIR_TEX_2D;
            switch (tk) {
            case MGLIR_TEX_1D:
            case MGLIR_TEX_BUFFER:
                return mglIRTypeScalar(MGLIR_SCALAR_INT);
            case MGLIR_TEX_3D:
            case MGLIR_TEX_2D_ARRAY:
            case MGLIR_TEX_CUBE_ARRAY:
            case MGLIR_TEX_2D_MS_ARRAY:
                return mglIRTypeVector(MGLIR_SCALAR_INT, 3);
            default:
                return mglIRTypeVector(MGLIR_SCALAR_INT, 2);
            }
        }
        }
    }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Type constructors                                                   */
/* ------------------------------------------------------------------ */

/* Component count contributed by an argument to a vector constructor;
 * returns -1 for arguments that cannot appear in a vector constructor. */
static int constructor_components(const MGLIRType *at)
{
    if (!at) {
        return -1;
    }
    if (at->kind == MGLIR_TYPE_SCALAR) {
        return 1;
    }
    if (at->kind == MGLIR_TYPE_VECTOR) {
        return (int)at->cols;
    }
    /* GLSL 4.60 §5.4.2: a matrix argument is a column-major sequence of
     * components (columns consumed in order). */
    if (at->kind == MGLIR_TYPE_MATRIX) {
        return (int)(at->cols * at->rows);
    }
    return -1;
}

/* Exact argument checking for T(...) type constructors / conversions
 * (GLSL 4.60 §5.4.1/§5.4.2).  `t` is the target type, owned by caller. */

/* Can a value of type `from` be converted component-wise to scalar `to_sc`
 * for constructor purposes?  Constructors perform explicit conversions:
 * any non-void scalar base converts to any other (GLSL §4.1.10), and
 * vector arguments convert component-wise. */
static int constructor_scalar_convert(const MGLIRType *from, MGLIRScalar to_sc)
{
    if (!from || (from->kind != MGLIR_TYPE_SCALAR &&
                  from->kind != MGLIR_TYPE_VECTOR &&
                  from->kind != MGLIR_TYPE_MATRIX)) {
        return 0;
    }
    return from->scalar != MGLIR_SCALAR_VOID && to_sc != MGLIR_SCALAR_VOID;
}

static int check_constructor(Sema *s, uint32_t line, const char *tname,
                             MGLIRType *t, const MGLIRType *const *ats,
                             uint32_t argc)
{
    int ok = 1;
    if (t->kind == MGLIR_TYPE_SCALAR) {
        /* ARB_bindless_texture: uint64_t(sampler/image) converts a handle. */
        if (t->scalar == MGLIR_SCALAR_UINT64 && argc == 1 && ats[0] &&
            s && s->tu && s->tu->ext_bindless_texture &&
            (ats[0]->kind == MGLIR_TYPE_SAMPLER ||
             ats[0]->kind == MGLIR_TYPE_IMAGE)) {
            return 1;
        }
        /* GLSL 4.60 §5.4.2: a scalar constructor takes one argument; if that
         * argument is a vector or matrix, the first component is used. */
        if (argc != 1 || !ats[0] ||
            (ats[0]->kind != MGLIR_TYPE_SCALAR &&
             ats[0]->kind != MGLIR_TYPE_VECTOR &&
             ats[0]->kind != MGLIR_TYPE_MATRIX)) {
            ok = 0;
        } else if (!constructor_scalar_convert(ats[0], t->scalar)) {
            ok = 0;
        }
        if (!ok) {
            sema_error(s, line, "constructor '%s' takes one scalar, got %u",
                       tname, argc);
        }
        return ok;
    }
    if (t->kind == MGLIR_TYPE_SAMPLER || t->kind == MGLIR_TYPE_IMAGE) {
        /* ARB_bindless_texture: sampler*(uvec2|uint64_t) and
         * image*(uvec2|uint64_t) construct an opaque handle. */
        int arg_ok = 0;
        if (argc == 1 && ats[0] && s && s->tu && s->tu->ext_bindless_texture) {
            if ((ats[0]->kind == MGLIR_TYPE_VECTOR &&
                 ats[0]->scalar == MGLIR_SCALAR_UINT && ats[0]->cols == 2) ||
                (ats[0]->kind == MGLIR_TYPE_SCALAR &&
                 ats[0]->scalar == MGLIR_SCALAR_UINT64)) {
                arg_ok = 1;
            }
        }
        if (!arg_ok) {
            sema_error(s, line,
                       "bindless constructor '%s' expects uvec2 or uint64_t",
                       tname);
        }
        return arg_ok;
    }
    if (t->kind == MGLIR_TYPE_VECTOR) {
        uint32_t n = t->cols;
        if (argc == 1 && ats[0] && t->scalar == MGLIR_SCALAR_UINT && n == 2 &&
            s && s->tu && s->tu->ext_bindless_texture &&
            (ats[0]->kind == MGLIR_TYPE_SAMPLER ||
             ats[0]->kind == MGLIR_TYPE_IMAGE)) {
            /* ARB_bindless_texture: uvec2(sampler/image). */
            return 1;
        }
        if (argc == 1 && ats[0] && ats[0]->kind == MGLIR_TYPE_SCALAR) {
            /* broadcast: vec2(1.0) */
            return constructor_scalar_convert(ats[0], t->scalar);
        }
        /* Consume arguments left to right until every destination component
         * is initialized. Extra components in the last used argument are
         * ignored; extra unused arguments are an error (GLSL 4.60 §5.4.2). */
        uint32_t total = 0;
        for (uint32_t i = 0; i < argc; i++) {
            int c = ats[i] ? constructor_components(ats[i]) : -1;
            if (c < 0) {
                sema_error(s, line,
                           "cannot construct 'vec%u' from a %s argument",
                           n, ats[i] ? ir_type_str(ats[i], (char[64]){0}, 64) : "?");
                return 0;
            }
            if (total >= n) {
                sema_error(s, line,
                           "constructor 'vec%u' has unused extra arguments",
                           n);
                return 0;
            }
            if (!constructor_scalar_convert(ats[i], t->scalar)) {
                char sa[64], sb[64];
                sema_error(s, line,
                           "constructor 'vec%u' argument %u: %s not "
                           "convertible to %s",
                           n, i + 1, ir_type_str(ats[i], sa, sizeof(sa)),
                           ir_type_str(t, sb, sizeof(sb)));
                return 0;
            }
            total += (uint32_t)c;
        }
        if (total < n) {
            sema_error(s, line,
                       "constructor 'vec%u' from %u component(s), expected %u",
                       n, total, n);
            return 0;
        }
        return 1;
    }
    if (t->kind == MGLIR_TYPE_MATRIX) {
        uint32_t c = t->cols, r = t->rows;
        if (argc == 1 && ats[0]) {
            if (ats[0]->kind == MGLIR_TYPE_SCALAR) {
                return constructor_scalar_convert(ats[0], t->scalar); /* diagonal */
            }
            if (ats[0]->kind == MGLIR_TYPE_MATRIX) {
                /* GLSL 4.60 §5.4.2: a matrix constructed from a matrix copies
                 * the upper-left C×R submatrix from the argument and fills the
                 * remaining diagonal with the identity.  Any matrix → any
                 * matrix is allowed (the source may be larger or smaller). */
                return 1;
            }
            if (ats[0]->kind != MGLIR_TYPE_VECTOR) {
                sema_error(s, line, "constructor 'mat%ux%u' cannot take a single "
                           "%s argument", c, r,
                           ir_type_str(ats[0], (char[64]){0}, 64));
                return 0;
            }
            /* GLSL 4.60 §5.4.2: single-vector matrix constructor (e.g.
             * mat2(vec4)) falls through to the component-packing loop below. */
        }
        /* GLSL 4.60 §5.4.2: remaining constructors consume scalars/vectors
         * (and matrices) left to right until cols*rows components are
         * filled.  Column-vector form matCxR(vecR × C) is just one case. */
        uint32_t need = c * r;
        uint32_t total = 0;
        for (uint32_t i = 0; i < argc; i++) {
            int ncomp = ats[i] ? constructor_components(ats[i]) : -1;
            if (ncomp < 0) {
                sema_error(s, line,
                           "cannot construct 'mat%ux%u' from a %s argument",
                           c, r,
                           ats[i] ? ir_type_str(ats[i], (char[64]){0}, 64)
                                  : "?");
                return 0;
            }
            if (total >= need) {
                sema_error(s, line,
                           "constructor 'mat%ux%u' has unused extra arguments",
                           c, r);
                return 0;
            }
            if (!constructor_scalar_convert(ats[i], t->scalar)) {
                char sa[64], sb[64];
                sema_error(s, line,
                           "constructor 'mat%ux%u' argument %u: %s not "
                           "convertible to %s",
                           c, r, i + 1, ir_type_str(ats[i], sa, sizeof(sa)),
                           ir_type_str(t, sb, sizeof(sb)));
                return 0;
            }
            total += (uint32_t)ncomp;
        }
        if (total < need) {
            sema_error(s, line,
                       "constructor 'mat%ux%u' from %u component(s), "
                       "expected %u",
                       c, r, total, need);
            return 0;
        }
        return 1;
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Arrays of arrays: index rewriting                                   */
/* ------------------------------------------------------------------ */

static AoaPartial *aoa_partial_find(Sema *s, const MGLExpr *e)
{
    for (uint32_t i = 0; e && i < s->aoa_partial_count; i++) {
        if (s->aoa_partials[i].node == e) {
            return &s->aoa_partials[i];
        }
    }
    return NULL;
}

static void aoa_partial_remove(Sema *s, AoaPartial *p)
{
    free(p->elem_ctor);
    *p = s->aoa_partials[--s->aoa_partial_count];
}

static int aoa_partial_add(Sema *s, MGLExpr *e, const MGLIRType *arr,
                           uint32_t consumed)
{
    if (s->aoa_partial_count == s->aoa_partial_cap) {
        uint32_t ncap = s->aoa_partial_cap ? s->aoa_partial_cap * 2 : 8;
        AoaPartial *n = (AoaPartial *)realloc(s->aoa_partials,
                                              ncap * sizeof(AoaPartial));
        if (!n) {
            return 0;
        }
        s->aoa_partials = n;
        s->aoa_partial_cap = ncap;
    }
    AoaPartial *p = &s->aoa_partials[s->aoa_partial_count++];
    memset(p, 0, sizeof(*p));
    p->node = e;
    memcpy(p->dims, arr->aoa_dims, arr->aoa_dim_count * sizeof(uint32_t));
    p->dim_count = arr->aoa_dim_count;
    p->consumed = consumed;
    p->elem_ctor = ctor_name_for_type(arr->elem_type);
    return 1;
}

static uint32_t aoa_partial_row_size(const AoaPartial *p)
{
    uint32_t n = 1;
    for (uint32_t i = p->consumed; i < p->dim_count; i++) {
        n *= p->dims[i];
    }
    return n;
}

static MGLExpr *ast_node(uint32_t kind, uint32_t line)
{
    MGLExpr *e = (MGLExpr *)calloc(1, sizeof(*e));
    if (e) {
        e->kind = kind;
        e->line = line;
    }
    return e;
}

/* int(row) * n + int(k).  Takes ownership of row and k on success only. */
static MGLExpr *ast_flat_index(MGLExpr *row, uint32_t n, MGLExpr *k,
                               uint32_t line)
{
    MGLExpr *cr = ast_node(MGL_EXPR_CALL, line);
    MGLExpr *ck = ast_node(MGL_EXPR_CALL, line);
    MGLExpr *lit = ast_node(MGL_EXPR_LITERAL, line);
    MGLExpr *mul = ast_node(MGL_EXPR_BINARY, line);
    MGLExpr *add = ast_node(MGL_EXPR_BINARY, line);
    char *nr = strdup("int");
    char *nk = strdup("int");
    MGLExpr **ar = (MGLExpr **)malloc(sizeof(MGLExpr *));
    MGLExpr **ak = (MGLExpr **)malloc(sizeof(MGLExpr *));
    if (!cr || !ck || !lit || !mul || !add || !nr || !nk || !ar || !ak) {
        free(cr); free(ck); free(lit); free(mul); free(add);
        free(nr); free(nk); free(ar); free(ak);
        return NULL;
    }
    ar[0] = row;
    cr->u.call.name = nr;
    cr->u.call.args = ar;
    cr->u.call.arg_count = 1;
    ak[0] = k;
    ck->u.call.name = nk;
    ck->u.call.args = ak;
    ck->u.call.arg_count = 1;
    lit->u.literal.base = MGL_AST_TYPE_INT;
    lit->u.literal.value = (double)n;
    mul->u.binary.op = MGL_OP_MUL;
    mul->u.binary.lhs = cr;
    mul->u.binary.rhs = lit;
    add->u.binary.op = MGL_OP_ADD;
    add->u.binary.lhs = mul;
    add->u.binary.rhs = ck;
    return add;
}

static MGLExpr *ast_int_literal(uint32_t v, uint32_t line)
{
    MGLExpr *e = ast_node(MGL_EXPR_LITERAL, line);
    if (e) {
        e->u.literal.base = MGL_AST_TYPE_INT;
        e->u.literal.value = (double)v;
    }
    return e;
}

/* Conservative: anything that may write state or call user code. */
static int expr_has_side_effects(SymTab *tab, const MGLExpr *e)
{
    if (!e) {
        return 0;
    }
    switch (e->kind) {
    case MGL_EXPR_ASSIGN:
        return 1;
    case MGL_EXPR_UNARY:
        return e->u.unary.op == MGL_OP_INC || e->u.unary.op == MGL_OP_DEC ||
               expr_has_side_effects(tab, e->u.unary.operand);
    case MGL_EXPR_BINARY:
        while (e && e->kind == MGL_EXPR_BINARY) {
            if (expr_has_side_effects(tab, e->u.binary.rhs))
                return 1;
            e = e->u.binary.lhs;
        }
        return expr_has_side_effects(tab, e);
    case MGL_EXPR_TERNARY:
        return expr_has_side_effects(tab, e->u.ternary.cond) ||
               expr_has_side_effects(tab, e->u.ternary.then) ||
               expr_has_side_effects(tab, e->u.ternary.else_);
    case MGL_EXPR_MEMBER:
        return expr_has_side_effects(tab, e->u.member.object);
    case MGL_EXPR_INDEX:
        return expr_has_side_effects(tab, e->u.index.object) ||
               expr_has_side_effects(tab, e->u.index.index);
    case MGL_EXPR_CALL: {
        const char *n = e->u.call.name ? e->u.call.name : "";
        Sym *f = symtab_lookup(tab, n);
        if ((f && f->kind == SYM_FUNCTION) ||
            strncmp(n, "atomic", 6) == 0 ||
            strncmp(n, "imageAtomic", 11) == 0 ||
            strcmp(n, "imageStore") == 0) {
            return 1;
        }
        for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
            if (expr_has_side_effects(tab, e->u.call.args[i])) {
                return 1;
            }
        }
        return 0;
    }
    default:
        return 0;
    }
}

/* Rewrite the unconsumed sub-array p->node = INDEX(x, row) in place into
 * the array constructor T[S](x[row*S+0], ..., x[row*S+S-1]) and drop p. */
static int aoa_expand_partial(Sema *s, SymTab *tab, AoaPartial *p)
{
    MGLExpr *e = p->node;
    MGLExpr *x = e->u.index.object;
    MGLExpr *row = e->u.index.index;
    uint32_t n = aoa_partial_row_size(p);
    uint32_t rest = p->dim_count - p->consumed;
    if (expr_has_side_effects(tab, x) || expr_has_side_effects(tab, row)) {
        sema_error(s, e->line,
                   "sub-array of an array of arrays with side effects in "
                   "its expression is not supported");
        aoa_partial_remove(s, p);
        return 0;
    }
    char *name = p->elem_ctor ? strdup(p->elem_ctor) : NULL;
    MGLExpr **args = (MGLExpr **)calloc(n, sizeof(MGLExpr *));
    uint32_t *dims = rest > 1 ? (uint32_t *)malloc(rest * sizeof(uint32_t))
                              : NULL;
    int ok = name && args && (rest <= 1 || dims);
    for (uint32_t t = 0; ok && t < n; t++) {
        MGLExpr *el = ast_node(MGL_EXPR_INDEX, e->line);
        MGLExpr *xc = mglGLSLExprClone(x);
        MGLExpr *rc = mglGLSLExprClone(row);
        MGLExpr *tl = ast_int_literal(t, e->line);
        MGLExpr *fi = (rc && tl) ? ast_flat_index(rc, n, tl, e->line) : NULL;
        if (!el || !xc || !fi) {
            free(el);
            mglGLSLExprFree(xc);
            if (!fi) {
                mglGLSLExprFree(rc);
                mglGLSLExprFree(tl);
            }
            mglGLSLExprFree(fi);
            ok = 0;
            break;
        }
        el->u.index.object = xc;
        el->u.index.index = fi;
        el->u.index.flat = 1;
        args[t] = el;
    }
    if (!ok) {
        for (uint32_t t = 0; args && t < n; t++) {
            mglGLSLExprFree(args[t]);
        }
        free(args);
        free(name);
        free(dims);
        sema_error(s, e->line, p->elem_ctor
                   ? "out of memory" : "cannot form sub-array constructor");
        aoa_partial_remove(s, p);
        return 0;
    }
    if (dims) {
        memcpy(dims, p->dims + p->consumed, rest * sizeof(uint32_t));
    }
    mglGLSLExprFree(x);
    mglGLSLExprFree(row);
    memset(&e->u, 0, sizeof(e->u));
    e->kind = MGL_EXPR_CALL;
    e->u.call.name = name;
    e->u.call.args = args;
    e->u.call.arg_count = n;
    e->u.call.is_array_ctor = 1;
    e->u.call.array_ctor_size = n;
    e->u.call.array_ctor_dims = dims;
    e->u.call.array_ctor_dim_count = dims ? rest : 0;
    e->u.call.array_ctor_flat = dims ? 1 : 0;
    aoa_partial_remove(s, p);
    return 1;
}

/* Index into an array value (obj is the type of e->u.index.object).
 * x[i][j] over a flattened array of arrays becomes x[int(i)*N + int(j)]
 * (marked flat); a partial x[i] is tracked until an enclosing index
 * consumes it, with index.flat = consumed + 1 when consumed > 1 so a
 * re-check yields the same type. */
static MGLIRType *check_array_index(Sema *s, MGLExpr *e, MGLIRType *obj)
{
    if (e->u.index.flat == 1) {
        return obj->elem_type;
    }
    AoaPartial *p = aoa_partial_find(s, e->u.index.object);
    if (p) {
        MGLExpr *pe = p->node;
        MGLExpr *idx = ast_flat_index(pe->u.index.index, p->dims[p->consumed],
                                      e->u.index.index, e->line);
        if (!idx) {
            sema_error(s, e->line, "out of memory");
            return NULL;
        }
        e->u.index.object = pe->u.index.object;
        e->u.index.index = idx;
        pe->u.index.object = NULL;
        pe->u.index.index = NULL;
        mglGLSLExprFree(pe);
        p->consumed++;
        if (p->consumed < p->dim_count) {
            p->node = e;
            e->u.index.flat = (int)p->consumed + 1;
            return aoa_drop_type(s, obj->elem_type, obj->aoa_dims,
                                 obj->aoa_dim_count, 1);
        }
        e->u.index.flat = 1;
        aoa_partial_remove(s, p);
        return obj->elem_type;
    }
    if (obj->aoa_dim_count > 1) {
        uint32_t consumed = e->u.index.flat >= 2
            ? (uint32_t)e->u.index.flat - 1 : 1u;
        if (consumed >= obj->aoa_dim_count) {
            sema_error(s, e->line, "too many array subscripts");
            return NULL;
        }
        if (!aoa_partial_find(s, e) &&
            !aoa_partial_add(s, e, obj, consumed)) {
            sema_error(s, e->line, "out of memory");
            return NULL;
        }
        return aoa_drop_type(s, obj->elem_type, obj->aoa_dims,
                             obj->aoa_dim_count, consumed);
    }
    return obj->elem_type;
}

/* T[N][M]...(args): check each argument against the T[M]... sub-array
 * type, then flatten the arguments into element order.  A re-analysis of
 * an already flattened constructor checks element arguments. */
static MGLIRType *check_aoa_ctor(Sema *s, SymTab *tab, MGLExpr *e,
                                 const MGLIRType *t, MGLIRType **ats)
{
    uint32_t n = e->u.call.array_ctor_dim_count;
    uint32_t *dims = e->u.call.array_ctor_dims;
    uint32_t argc = e->u.call.arg_count;
    if (n > MGLIR_MAX_ARRAY_DIMS) {
        sema_error(s, e->line, "too many array dimensions");
        return NULL;
    }
    for (uint32_t i = 1; i < n; i++) {
        if (dims[i] == 0) {
            sema_error(s, e->line, "unsized inner dimension in array "
                       "constructor is not supported");
            return NULL;
        }
    }
    if (e->u.call.array_ctor_flat) {
        for (uint32_t i = 0; i < argc; i++) {
            if (!ats[i] || !check_assign_op((MGLIRType *)t, ats[i])) {
                sema_error(s, e->line, "array constructor element %u has "
                           "incompatible type", i + 1);
                return NULL;
            }
        }
    } else {
        if (argc == 0 || (dims[0] != 0 && dims[0] != argc)) {
            sema_error(s, e->line, "array constructor expects %u "
                       "element(s), got %u", dims[0], argc);
            return NULL;
        }
        dims[0] = argc;
        MGLIRType *sub = aoa_drop_type(s, t, dims, n, 1);
        if (!sub) {
            return NULL;
        }
        for (uint32_t i = 0; i < argc; i++) {
            if (!ats[i] || !check_assign_op(sub, ats[i])) {
                sema_error(s, e->line, "array constructor element %u has "
                           "incompatible type", i + 1);
                return NULL;
            }
        }
        uint32_t rs = sub->array_size;
        uint64_t total = (uint64_t)argc * rs;
        MGLExpr **flat = total <= UINT32_MAX
            ? (MGLExpr **)calloc((size_t)total, sizeof(MGLExpr *)) : NULL;
        if (!flat) {
            sema_error(s, e->line, "out of memory");
            return NULL;
        }
        for (uint32_t i = 0; i < argc; i++) {
            MGLExpr *a = e->u.call.args[i];
            AoaPartial *ap = aoa_partial_find(s, a);
            if (ap && !aoa_expand_partial(s, tab, ap)) {
                free(flat);
                return NULL;
            }
            if (a->kind == MGL_EXPR_CALL && a->u.call.is_array_ctor &&
                a->u.call.arg_count == rs) {
                memcpy(flat + (size_t)i * rs, a->u.call.args,
                       rs * sizeof(MGLExpr *));
                a->u.call.arg_count = 0;
                mglGLSLExprFree(a);
            } else {
                if (expr_has_side_effects(tab, a)) {
                    sema_error(s, e->line, "array of arrays constructor "
                               "argument with side effects is not supported");
                    free(flat);
                    return NULL;
                }
                for (uint32_t k = 0; k < rs; k++) {
                    MGLExpr *el = ast_node(MGL_EXPR_INDEX, e->line);
                    MGLExpr *ac = mglGLSLExprClone(a);
                    MGLExpr *kl = ast_int_literal(k, e->line);
                    if (!el || !ac || !kl) {
                        free(el);
                        mglGLSLExprFree(ac);
                        free(kl);
                        sema_error(s, e->line, "out of memory");
                        free(flat);
                        return NULL;
                    }
                    el->u.index.object = ac;
                    el->u.index.index = kl;
                    el->u.index.flat = 1;
                    flat[(size_t)i * rs + k] = el;
                }
                mglGLSLExprFree(a);
            }
            e->u.call.args[i] = NULL;
        }
        free(e->u.call.args);
        e->u.call.args = flat;
        e->u.call.arg_count = (uint32_t)total;
        e->u.call.array_ctor_size = (uint32_t)total;
        e->u.call.array_ctor_flat = 1;
    }
    MGLIRType *elem = ir_type_clone(t);
    return elem ? scratch_type(s, aoa_array_type(elem, dims, n)) : NULL;
}

/* Replace e (a length() call) with the integer literal v. */
static void ast_make_int_literal(MGLExpr *e, uint32_t v)
{
    for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
        mglGLSLExprFree(e->u.call.args[i]);
    }
    free(e->u.call.args);
    free(e->u.call.name);
    free(e->u.call.array_ctor_dims);
    memset(&e->u, 0, sizeof(e->u));
    e->kind = MGL_EXPR_LITERAL;
    e->u.literal.base = MGL_AST_TYPE_INT;
    e->u.literal.value = (double)v;
}

static int user_param_is_out(const Sema *s, const char *fn, uint32_t argc,
                             uint32_t i)
{
    for (uint32_t d = 0; s->tu && d < s->tu->decl_count; d++) {
        const MGLDecl *f = s->tu->decls[d];
        if (f && f->name && f->param_count == argc && f->params &&
            strcmp(f->name, fn) == 0 && f->params[i] &&
            (f->params[i]->qualifiers & MGL_AST_Q_OUT)) {
            return 1;
        }
    }
    return 0;
}

/* True when `e` reads a variable that is not const-qualified, so it cannot
 * be a constant expression. */
static int expr_reads_non_const_var(SymTab *tab, const MGLExpr *e)
{
    if (!e)
        return 0;
    switch (e->kind) {
    case MGL_EXPR_VAR_REF: {
        Sym *sym = e->u.var_ref.name ? symtab_lookup(tab, e->u.var_ref.name)
                                     : NULL;
        return sym && !(sym->qualifiers & MGL_AST_Q_CONST);
    }
    case MGL_EXPR_MEMBER:
        return expr_reads_non_const_var(tab, e->u.member.object);
    case MGL_EXPR_INDEX:
        return expr_reads_non_const_var(tab, e->u.index.object) ||
               expr_reads_non_const_var(tab, e->u.index.index);
    case MGL_EXPR_CALL:
        for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
            if (expr_reads_non_const_var(tab, e->u.call.args[i]))
                return 1;
        }
        return 0;
    case MGL_EXPR_UNARY:
        return expr_reads_non_const_var(tab, e->u.unary.operand);
    case MGL_EXPR_BINARY:
        while (e && e->kind == MGL_EXPR_BINARY) {
            if (expr_reads_non_const_var(tab, e->u.binary.rhs))
                return 1;
            e = e->u.binary.lhs;
        }
        return expr_reads_non_const_var(tab, e);
    case MGL_EXPR_TERNARY:
        return expr_reads_non_const_var(tab, e->u.ternary.cond) ||
               expr_reads_non_const_var(tab, e->u.ternary.then) ||
               expr_reads_non_const_var(tab, e->u.ternary.else_);
    default:
        return 0;
    }
}

static MGLIRType *check_binary_op(Sema *s, const MGLExpr *e,
                                  MGLIRType *l, MGLIRType *r)
{
    char ta[64], tb[64];
    switch (e->u.binary.op) {
    case MGL_OP_EQ:
    case MGL_OP_NE:
        if (!ir_type_equal(l, r)) {
            /* GLSL 4.20+ / 420pack: allow implicit numeric conversions
             * before equality (e.g. uvec2 == vec2 from
             * gl_GlobalInvocationID.xy == vec2(0,0)). */
            int convertible = 0;
            if (l->kind == MGLIR_TYPE_SCALAR &&
                r->kind == MGLIR_TYPE_SCALAR) {
                convertible = implicit_convert(l, r) ||
                              implicit_convert(r, l);
            } else if (l->kind == MGLIR_TYPE_VECTOR &&
                       r->kind == MGLIR_TYPE_VECTOR &&
                       l->cols == r->cols) {
                convertible = implicit_convert(l, r) ||
                              implicit_convert(r, l);
            }
            if (!convertible) {
                sema_error(s, e->line, "operands of '%s' must have identical types (%s vs %s)",
                           op_name(e->u.binary.op),
                           ir_type_str(l, ta, sizeof(ta)),
                           ir_type_str(r, tb, sizeof(tb)));
                return NULL;
            }
        }
        return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_BOOL));
    case MGL_OP_LT: case MGL_OP_LE: case MGL_OP_GT: case MGL_OP_GE:
        if (!is_numeric(l) || !is_numeric(r)) {
            sema_error(s, e->line, "relational '%s' requires numeric operands",
                       op_name(e->u.binary.op));
            return NULL;
        }
        return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_BOOL));
    case MGL_OP_LAND: case MGL_OP_LOR: case MGL_OP_LXOR:
        if (l->scalar != MGLIR_SCALAR_BOOL || r->scalar != MGLIR_SCALAR_BOOL) {
            sema_error(s, e->line, "logical '%s' requires bool operands",
                       op_name(e->u.binary.op));
            return NULL;
        }
        return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_BOOL));
    case MGL_OP_COMMA:
        return r;
    case MGL_OP_AND: case MGL_OP_OR: case MGL_OP_XOR:
    case MGL_OP_SHL: case MGL_OP_SHR:
        if (!is_numeric(l) || !is_numeric(r) ||
            l->scalar == MGLIR_SCALAR_FLOAT || l->scalar == MGLIR_SCALAR_DOUBLE ||
            r->scalar == MGLIR_SCALAR_FLOAT || r->scalar == MGLIR_SCALAR_DOUBLE) {
            sema_error(s, e->line, "bitwise '%s' requires integer operands",
                       op_name(e->u.binary.op));
            return NULL;
        }
        return l;
    case MGL_OP_ADD: case MGL_OP_SUB:
        if (l->kind == MGLIR_TYPE_MATRIX || r->kind == MGLIR_TYPE_MATRIX) {
            if (l->kind == MGLIR_TYPE_MATRIX && r->kind == MGLIR_TYPE_MATRIX &&
                (l->cols != r->cols || l->rows != r->rows)) {
                sema_error(s, e->line, "matrix add/sub requires matching dimensions");
                return NULL;
            }
            /* matrix +/- scalar, or matrix +/- matrix: result is the
             * matrix operand */
            return l->kind == MGLIR_TYPE_MATRIX ? l : r;
        }
        if (!is_numeric(l) || !is_numeric(r)) {
            sema_error(s, e->line, "arithmetic '%s' requires numeric operands",
                       op_name(e->u.binary.op));
            return NULL;
        }
        return result_numeric(s, l, r);
    case MGL_OP_MUL:
        if (!is_numeric(l) || !is_numeric(r)) {
            sema_error(s, e->line, "arithmetic '*' requires numeric operands",
                       op_name(e->u.binary.op));
            return NULL;
        }
        if (l->kind == MGLIR_TYPE_MATRIX || r->kind == MGLIR_TYPE_MATRIX) {
            return matrix_mul_result(s, e, l, r);
        }
        return result_numeric(s, l, r);
    case MGL_OP_DIV: case MGL_OP_MOD:
        if (!is_numeric(l) || !is_numeric(r)) {
            sema_error(s, e->line, "arithmetic '%s' requires numeric operands",
                       op_name(e->u.binary.op));
            return NULL;
        }
        /* GLSL 4.60 §5.9: a matrix divides component-wise by a scalar or
         * by a matrix of the same shape, and a scalar divides a matrix
         * component-wise.  result_numeric() only knows scalar and vector
         * shapes, so it would type `mat3 / float` as float (BSL's
         * inverseMatrix returns mat3(...)/det).  '%' has no matrix form. */
        if (l->kind == MGLIR_TYPE_MATRIX || r->kind == MGLIR_TYPE_MATRIX) {
            if (e->u.binary.op != MGL_OP_DIV) {
                sema_error(s, e->line, "'%%' requires integer operands");
                return NULL;
            }
            if (l->kind == MGLIR_TYPE_MATRIX &&
                r->kind == MGLIR_TYPE_MATRIX &&
                (l->cols != r->cols || l->rows != r->rows)) {
                sema_error(s, e->line,
                           "matrix division requires matching dimensions");
                return NULL;
            }
            return l->kind == MGLIR_TYPE_MATRIX ? l : r;
        }
        if (e->u.binary.op == MGL_OP_MOD &&
            (l->scalar == MGLIR_SCALAR_FLOAT || l->scalar == MGLIR_SCALAR_DOUBLE)) {
            sema_error(s, e->line, "'%%' requires integer operands");
            return NULL;
        }
        return result_numeric(s, l, r);
    default:
        return l;
    }
}

static MGLIRType *check_expr(Sema *s, SymTab *tab, const MGLExpr *e)
{
    if (!e) {
        return NULL;
    }
    char ta[64], tb[64];
    switch (e->kind) {
    case MGL_EXPR_INIT_LIST:
        sema_error(s, e->line,
                   "initializer list requires a typed declaration context");
        return NULL;
    case MGL_EXPR_LITERAL: {
        MGLIRScalar sc = ast_base_to_ir(e->u.literal.base);
        if (e->u.literal.base == MGL_AST_TYPE_FLOAT) {
            sc = MGLIR_SCALAR_FLOAT;
        } else if (e->u.literal.base == MGL_AST_TYPE_INT) {
            sc = MGLIR_SCALAR_INT;
        }
        MGLIRType *t = scratch_type(s, mglIRTypeScalar(sc));
        /* Literal type is cached on the node for the backend. */
        return t;
    }
    case MGL_EXPR_VAR_REF: {
        Sym *sym = symtab_lookup(tab, e->u.var_ref.name);
        if (sym && sym->builtin_state_kind && !sym->ir) {
            emit_builtin_state_uniform(s, sym);
        }
        if (sym && sym->ir) {
            sym->ir->statically_used = 1;
        }
        /* GLSL 4.60 §6.1.2: a subroutine uniform has no value of its own;
         * outside a call (and the `.length` of an arrayed uniform) a bare
         * reference is a compile error (CTS NegativeTest9). */
        if (!s->subroutine_length_probe &&
            subroutine_type_for_uniform(s, e->u.var_ref.name)) {
            sema_error(s, e->line,
                       "subroutine uniform '%s' may only be called",
                       e->u.var_ref.name);
            return NULL;
        }
        if (!sym) {
            if (strcmp(e->u.var_ref.name, "gl_Position") == 0) {
                /* Vertex-stage built-in output; the AIR backend maps it to
                 * the air.position output entry. */
                return scratch_type(s,
                                    mglIRTypeVector(MGLIR_SCALAR_FLOAT, 4));
            }
            if (strcmp(e->u.var_ref.name, "gl_SubGroupSizeARB") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubGroupInvocationARB") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_UINT));
            }
            if (strcmp(e->u.var_ref.name, "gl_SubgroupSize") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubgroupInvocationID") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubgroupID") == 0 ||
                strcmp(e->u.var_ref.name, "gl_NumSubgroups") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_UINT));
            }
            if (strcmp(e->u.var_ref.name, "gl_SubGroupEqMaskARB") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubGroupGeMaskARB") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubGroupGtMaskARB") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubGroupLeMaskARB") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubGroupLtMaskARB") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_UINT64));
            }
            if (strcmp(e->u.var_ref.name, "gl_SubgroupEqMask") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubgroupGeMask") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubgroupGtMask") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubgroupLeMask") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SubgroupLtMask") == 0) {
                return scratch_type(s, mglIRTypeVector(MGLIR_SCALAR_UINT, 4));
            }
            if (strcmp(e->u.var_ref.name, "gl_GlobalInvocationID") == 0 ||
                strcmp(e->u.var_ref.name, "gl_LocalInvocationID") == 0 ||
                strcmp(e->u.var_ref.name, "gl_LocalInvocationIndex") == 0 ||
                strcmp(e->u.var_ref.name, "gl_WorkGroupSize") == 0 ||
                strcmp(e->u.var_ref.name, "gl_WorkGroupID") == 0 ||
                strcmp(e->u.var_ref.name, "gl_NumWorkGroups") == 0) {
                /* Desktop: #version 430+.  ES: #version 310 es (ES 3.1). */
                const int es_profile =
                    s->tu && s->tu->version_profile &&
                    strcmp(s->tu->version_profile, "es") == 0;
                const uint32_t ver = s->tu ? s->tu->version : 0u;
                const int version_ok =
                    ver == 0u ||
                    (es_profile ? ver >= 310u
                                : (ver >= 430u ||
                                   (s->tu && s->tu->ext_compute_shader)));
                if (s->stage != MGL_STAGE_COMPUTE || !version_ok) {
                    sema_error(s, e->line,
                               "'%s' requires a compute shader with "
                               "#version 430 or later (or #version 310 es)",
                               e->u.var_ref.name);
                    return NULL;
                }
                if (strcmp(e->u.var_ref.name, "gl_LocalInvocationIndex") == 0)
                    return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_UINT));
                return scratch_type(s,
                                    mglIRTypeVector(MGLIR_SCALAR_UINT, 3));
            }
            if (strcmp(e->u.var_ref.name, "gl_VertexID") == 0) {
                /* Vertex built-in; the AIR backend maps it to a
                 * vertex_id argument (capture variants). */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_InstanceID") == 0 ||
                strcmp(e->u.var_ref.name, "gl_BaseInstance") == 0 ||
                strcmp(e->u.var_ref.name, "gl_BaseInstanceARB") == 0 ||
                strcmp(e->u.var_ref.name, "gl_BaseVertex") == 0 ||
                strcmp(e->u.var_ref.name, "gl_BaseVertexARB") == 0 ||
                strcmp(e->u.var_ref.name, "gl_DrawID") == 0 ||
                strcmp(e->u.var_ref.name, "gl_DrawIDARB") == 0) {
                /* ARB_shader_draw_parameters / GLSL 4.60 §7.1 — int scalars. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_FragCoord") == 0) {
                /* Fragment built-in window coordinate; the AIR backend
                 * maps it to the fragment position argument. */
                return scratch_type(s,
                                    mglIRTypeVector(MGLIR_SCALAR_FLOAT, 4));
            }
            if (strcmp(e->u.var_ref.name, "gl_FrontFacing") == 0) {
                /* Fragment built-in front/back facing flag; the AIR
                 * backend maps it to the front_facing fragment argument. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_BOOL));
            }
            if (strcmp(e->u.var_ref.name, "gl_HelperInvocation") == 0) {
                /* Fragment built-in helper-invocation flag (GLSL 4.50 /
                 * ES 3.1).  AIR maps it to air.simd_is_helper_thread. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_BOOL));
            }
            if (strcmp(e->u.var_ref.name, "gl_PointCoord") == 0) {
                /* Fragment built-in point-sprite coordinate; the AIR
                 * backend maps it to the point_coord fragment argument. */
                return scratch_type(s,
                                    mglIRTypeVector(MGLIR_SCALAR_FLOAT, 2));
            }
            if (strcmp(e->u.var_ref.name, "gl_FragDepth") == 0) {
                /* Fragment built-in depth output; the AIR backend emits it
                 * as the frag_depth member of the fragment return. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_FLOAT));
            }
            if (strcmp(e->u.var_ref.name, "gl_SampleID") == 0) {
                /* Fragment built-in sample index; the AIR backend maps it
                 * to the sample_id fragment argument. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_NumSamples") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxSamples") == 0) {
                /* GLSL 4.60 §7.1 / §7.3: fragment sample-count builtins. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_SamplePosition") == 0) {
                /* Fragment built-in sample location in [0,1]^2. */
                return scratch_type(s,
                                    mglIRTypeVector(MGLIR_SCALAR_FLOAT, 2));
            }
            if (strcmp(e->u.var_ref.name, "gl_SampleMask") == 0 ||
                strcmp(e->u.var_ref.name, "gl_SampleMaskIn") == 0) {
                /* Coverage mask words: ceil(gl_MaxSamples/32) ints.
                 * MGL advertises MAX_SAMPLES=4 so one word suffices. */
                return scratch_type(s, mglIRTypeArray(
                    mglIRTypeScalar(MGLIR_SCALAR_INT), 1));
            }
            if (strcmp(e->u.var_ref.name, "gl_PointSize") == 0) {
                /* Vertex built-in point size; the AIR backend maps it to
                 * the air.point_size output member. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_FLOAT));
            }
            if (strcmp(e->u.var_ref.name, "gl_CullDistance") == 0) {
                /* Primitive culling is emulated in the AIR vertex path;
                 * this builtin is therefore represented as a fixed float
                 * array instead of air.clip_distance output metadata. */
                return scratch_type(s, mglIRTypeArray(
                    mglIRTypeScalar(MGLIR_SCALAR_FLOAT), 8));
            }
            if (strcmp(e->u.var_ref.name, "gl_ClipDistance") == 0) {
                /* Vertex clip-distance array; the AIR backend emits it as
                 * the clip_distance output member (Metal clips where any
                 * element is negative). */
                return scratch_type(s, mglIRTypeArray(
                    mglIRTypeScalar(MGLIR_SCALAR_FLOAT), 8));
            }
            /* ---- M3 tessellation/geometry builtins ---- */
            if (strcmp(e->u.var_ref.name, "gl_TessCoord") == 0) {
                /* TES: barycentric/parametric coordinates. */
                return scratch_type(s,
                                    mglIRTypeVector(MGLIR_SCALAR_FLOAT, 3));
            }
            if (strcmp(e->u.var_ref.name, "gl_PatchVerticesIn") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_InvocationID") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_PrimitiveID") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_TessLevelOuter") == 0) {
                return scratch_type(s, mglIRTypeArray(
                    mglIRTypeScalar(MGLIR_SCALAR_FLOAT), 4));
            }
            if (strcmp(e->u.var_ref.name, "gl_TessLevelInner") == 0) {
                return scratch_type(s, mglIRTypeArray(
                    mglIRTypeScalar(MGLIR_SCALAR_FLOAT), 2));
            }
            if (strcmp(e->u.var_ref.name, "gl_PrimitiveIDIn") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_Layer") == 0 ||
                strcmp(e->u.var_ref.name, "gl_ViewportIndex") == 0) {
                /* GS (or vertex) per-primitive output builtins; the AIR
                 * backend maps them to the per-vertex record layer /
                 * viewport-index words and the raster vertex outputs. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_MinProgramTexelOffset") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxProgramTexelOffset") == 0) {
                /* GLSL 4.60 §7.3: implementation-dependent constants. */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_MaxClipDistances") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxClipPlanes") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxCullDistances") == 0 ||
                strcmp(e->u.var_ref.name,
                       "gl_MaxCombinedClipAndCullDistances") == 0) {
                /* GLSL 4.60 §7.3 / ARB_cull_distance: match glGet values
                 * from glm_params (all floored at 8). */
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            /* GLSL 4.60 §7.3 image limits — values from glm_params. */
            if (strcmp(e->u.var_ref.name, "gl_MaxImageUnits") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxImageSamples") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxVertexImageUniforms") == 0 ||
                strcmp(e->u.var_ref.name,
                       "gl_MaxTessControlImageUniforms") == 0 ||
                strcmp(e->u.var_ref.name,
                       "gl_MaxTessEvaluationImageUniforms") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxGeometryImageUniforms") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxFragmentImageUniforms") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxCombinedImageUniforms") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxComputeImageUniforms") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxComputeUniformComponents") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxComputeTextureImageUnits") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxComputeAtomicCounters") == 0 ||
                strcmp(e->u.var_ref.name,
                       "gl_MaxComputeAtomicCounterBuffers") == 0 ||
                strcmp(e->u.var_ref.name,
                       "gl_MaxCombinedShaderOutputResources") == 0 ||
                strcmp(e->u.var_ref.name,
                       "gl_MaxCombinedImageUnitsAndFragmentOutputs") == 0) {
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            /* GLSL 4.60 §7.3 varying / patch / transform-feedback limits.
             * Values come from glm_params and are folded by the AIR backend;
             * the sema only needs their type.  Without these the array extents
             * KHR-GL46.tessellation_shader ....max_in_out_attributes uses are
             * "undeclared identifier". */
            {
                static const char *const limits[] = {
                    "gl_MaxVertexOutputComponents",
                    "gl_MaxFragmentInputComponents",
                    "gl_MaxTessControlInputComponents",
                    "gl_MaxTessControlOutputComponents",
                    "gl_MaxTessEvaluationInputComponents",
                    "gl_MaxTessEvaluationOutputComponents",
                    "gl_MaxTessPatchComponents",
                    "gl_MaxPatchVertices",
                    "gl_MaxTessGenLevel",
                    "gl_MaxTransformFeedbackInterleavedComponents",
                    "gl_MaxTransformFeedbackSeparateComponents",
                    "gl_MaxTransformFeedbackSeparateAttribs",
                    "gl_MaxTransformFeedbackBuffers",
                    "gl_MaxVertexStreams",
                    "gl_MaxViewports",
                    /* KHR-GL46.limits.* compute-shader builtin probes. */
                    "gl_MaxDrawBuffers",
                    "gl_MaxTextureImageUnits",
                    "gl_MaxCombinedTextureImageUnits",
                    "gl_MaxVertexTextureImageUnits",
                    "gl_MaxVertexAttribs",
                    "gl_MaxVaryingComponents",
                    "gl_MaxVaryingVectors",
                    "gl_MaxVertexUniformComponents",
                    "gl_MaxVertexUniformVectors",
                    "gl_MaxFragmentUniformComponents",
                    "gl_MaxFragmentUniformVectors",
                    "gl_MaxAtomicCounterBindings",
                    "gl_MaxAtomicCounterBufferSize",
                    "gl_MaxCombinedAtomicCounterBuffers",
                    "gl_MaxCombinedAtomicCounters",
                    "gl_MaxVertexAtomicCounters",
                    "gl_MaxVertexAtomicCounterBuffers",
                    "gl_MaxFragmentAtomicCounters",
                    "gl_MaxFragmentAtomicCounterBuffers",
                    "gl_MaxTessControlAtomicCounters",
                    "gl_MaxTessControlAtomicCounterBuffers",
                    "gl_MaxTessEvaluationAtomicCounters",
                    "gl_MaxTessEvaluationAtomicCounterBuffers",
                    "gl_MaxTessControlTextureImageUnits",
                    "gl_MaxTessEvaluationTextureImageUnits",
                    "gl_MaxTessControlUniformComponents",
                    "gl_MaxTessEvaluationUniformComponents",
                    "gl_MaxTessControlTotalOutputComponents",
                    "gl_MaxGeometryVaryingComponents",
                };
                for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); i++)
                    if (strcmp(e->u.var_ref.name, limits[i]) == 0)
                        return scratch_type(s,
                            mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strncmp(e->u.var_ref.name, "gl_MaxGeometry", 14) == 0) {
                /* Geometry limits are compile-time integer constants in
                 * GLSL.  Keep them scalar ints for expression typing; the
                 * AIR backend supplies their target capability values. */
                static const char *const names[] = {
                    "gl_MaxGeometryInputComponents",
                    "gl_MaxGeometryOutputComponents",
                    "gl_MaxGeometryTextureImageUnits",
                    "gl_MaxGeometryOutputVertices",
                    "gl_MaxGeometryTotalOutputComponents",
                    "gl_MaxGeometryUniformComponents",
                    "gl_MaxGeometryAtomicCounters",
                    "gl_MaxGeometryAtomicCounterBuffers",
                    "gl_MaxGeometryImageUniforms",
                    "gl_MaxGeometryShaderInvocations",
                };
                for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
                    if (strcmp(e->u.var_ref.name, names[i]) == 0)
                        return scratch_type(s,
                            mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (strcmp(e->u.var_ref.name, "gl_MaxComputeWorkGroupCount") == 0 ||
                strcmp(e->u.var_ref.name, "gl_MaxComputeWorkGroupSize") == 0) {
                return scratch_type(s, mglIRTypeVector(MGLIR_SCALAR_INT, 3));
            }
            if (strcmp(e->u.var_ref.name, "gl_in") == 0) {
                /* gl_PerVertex interface array (TCS/TES/GS). */
                return gl_in_out_array(s);
            }
            if (strcmp(e->u.var_ref.name, "gl_out") == 0) {
                /* gl_PerVertex output array (TCS only). */
                return gl_in_out_array(s);
            }
            sema_error(s, e->line, "undeclared identifier '%s'",
                       e->u.var_ref.name);
            return NULL;
        }
        if (sym->kind == SYM_FUNCTION) {
            sema_error(s, e->line, "'%s' is a function, not a variable",
                       e->u.var_ref.name);
            return NULL;
        }
        return sym->type;
    }
    case MGL_EXPR_MEMBER: {
        const int length_probe =
            e->u.member.field && strcmp(e->u.member.field, "length") == 0;
        const int saved_probe = s->subroutine_length_probe;
        if (length_probe) s->subroutine_length_probe = 1;
        MGLIRType *obj = check_expr(s, tab, e->u.member.object);
        s->subroutine_length_probe = saved_probe;
        if (!obj) {
            return NULL;
        }
        if (obj->kind == MGLIR_TYPE_VECTOR && obj->rows <= 4) {
            /* Swizzle: xyzw/rgba component selection.  All components must
             * come from the same namespace and stay in range (GLSL 4.60
             * 5.4.2). */
            const char *f = e->u.member.field;
            size_t n = 0;
            const char *set = NULL;
            for (const char *p = f; *p; p++) {
                const char *which = strchr("xyzw", *p)
                    ? "xyzw" : strchr("rgba", *p) ? "rgba"
                    : strchr("stpq", *p) ? "stpq" : NULL;
                if (!which) {
                    sema_error(s, e->line, "no member named '%s' in struct",
                               e->u.member.field);
                    return NULL;
                }
                if (!set) set = which;
                else if (set != which) {
                    sema_error(s, e->line, "invalid swizzle '%s'",
                               e->u.member.field);
                    return NULL;
                }
                if ((size_t)(strchr(set, *p) - set) >= obj->cols) {
                    sema_error(s, e->line, "invalid swizzle '%s'",
                               e->u.member.field);
                    return NULL;
                }
                n++;
                if (n > 4) {
                    sema_error(s, e->line, "invalid swizzle '%s'",
                               e->u.member.field);
                    return NULL;
                }
            }
            if (n == 0) {
                sema_error(s, e->line, "invalid swizzle '%s'",
                           e->u.member.field);
                return NULL;
            }
            if (n == 1) {
                /* GLSL 4.60 5.4.3: single-component swizzle is a scalar. */
                return scratch_type(s, mglIRTypeScalar(obj->scalar));
            }
            return scratch_type(s, mglIRTypeVector(obj->scalar, (uint32_t)n));
        }
        if (obj->kind == MGLIR_TYPE_SCALAR) {
            /* GLSL 4.20 / ARB_shading_language_420pack: scalar swizzle
             * may only use the first component (x/r), possibly replicated. */
            const char *f = e->u.member.field;
            size_t n = 0;
            const char *set = NULL;
            for (const char *p = f; *p; p++) {
                const char *which = strchr("xyzw", *p)
                    ? "xyzw" : strchr("rgba", *p) ? "rgba"
                    : strchr("stpq", *p) ? "stpq" : NULL;
                if (!which) {
                    sema_error(s, e->line, "invalid swizzle '%s'",
                               e->u.member.field);
                    return NULL;
                }
                if (!set) set = which;
                else if (set != which) {
                    sema_error(s, e->line, "invalid swizzle '%s'",
                               e->u.member.field);
                    return NULL;
                }
                if ((size_t)(strchr(set, *p) - set) != 0) {
                    sema_error(s, e->line, "invalid swizzle '%s'",
                               e->u.member.field);
                    return NULL;
                }
                n++;
                if (n > 4) {
                    sema_error(s, e->line, "invalid swizzle '%s'",
                               e->u.member.field);
                    return NULL;
                }
            }
            if (n == 0) {
                sema_error(s, e->line, "invalid swizzle '%s'",
                           e->u.member.field);
                return NULL;
            }
            if (n == 1) {
                return scratch_type(s, mglIRTypeScalar(obj->scalar));
            }
            return scratch_type(s, mglIRTypeVector(obj->scalar, (uint32_t)n));
        }
        const MGLIRType *m = struct_member(obj, e->u.member.field, NULL);
        if (!m) {
            sema_error(s, e->line, "no member named '%s' in struct",
                       e->u.member.field);
            return NULL;
        }
        return (MGLIRType *)m;
    }
    case MGL_EXPR_INDEX: {
        /* An arrayed subroutine uniform is selected by indexing
         * (`routine[i](...)`, GLSL 4.60 §6.1.2), so the object position of
         * an index is as legal as a `.length` object. */
        const int saved_probe = s->subroutine_length_probe;
        s->subroutine_length_probe = 1;
        MGLIRType *obj = check_expr(s, tab, e->u.index.object);
        s->subroutine_length_probe = saved_probe;
        if (!obj) {
            return NULL;
        }
        MGLIRType *idx = check_expr(s, tab, e->u.index.index);
        if (idx && !is_numeric(idx)) {
            sema_error(s, e->line, "array index must be an integer");
            return NULL;
        }
        /* ESSL 3.10 §4.3.9: "All indices used to index a uniform or shader
         * storage block array must be constant integral expressions."
         * That rule targets *arrays of interface blocks*
         * (`buffer B { ... } blocks[N]; blocks[i]`), not arrays that are
         * *members of* a single block (`buffer B { T a[N]; }; a[i]`).
         * Anonymous-block members are BUFFER-qualified array-of-struct
         * vars without is_interface_block; matching on type alone falsely
         * rejected CTS advanced-indirectAddressing / usage / write-fragment. */
        if (s->tu && s->tu->version_profile &&
            strcmp(s->tu->version_profile, "es") == 0 &&
            e->u.index.object &&
            e->u.index.object->kind == MGL_EXPR_VAR_REF &&
            e->u.index.object->u.var_ref.name) {
            Sym *bs = symtab_lookup(tab, e->u.index.object->u.var_ref.name);
            if (bs && (bs->qualifiers & MGL_AST_Q_BUFFER) &&
                bs->ir && bs->ir->is_interface_block &&
                bs->type && bs->type->kind == MGLIR_TYPE_ARRAY &&
                bs->type->elem_type &&
                bs->type->elem_type->kind == MGLIR_TYPE_STRUCT) {
                const MGLExpr *ix = e->u.index.index;
                int is_const = ix && ix->kind == MGL_EXPR_LITERAL;
                if (!is_const) {
                    sema_error(s, e->line,
                               "ESSL does not allow non-constant indexing of "
                               "shader storage block arrays");
                    return NULL;
                }
            }
        }
        /* GLSL 4.60 §7.1: without a sized redeclaration, gl_ClipDistance
         * may only be indexed with constant integral expressions. */
        if (e->u.index.object &&
            e->u.index.object->kind == MGL_EXPR_VAR_REF &&
            e->u.index.object->u.var_ref.name &&
            strcmp(e->u.index.object->u.var_ref.name, "gl_ClipDistance") == 0 &&
            !symtab_lookup(tab, "gl_ClipDistance") &&
            expr_reads_non_const_var(tab, e->u.index.index)) {
            sema_error(s, e->line,
                       "gl_ClipDistance must be redeclared with a size to be "
                       "indexed with a non-constant expression");
            return NULL;
        }
        if (obj->kind == MGLIR_TYPE_ARRAY) {
            return check_array_index(s, (MGLExpr *)e, obj);
        }
        if (obj->kind == MGLIR_TYPE_MATRIX) {
            /* matrix[i] yields a column vector */
            return scratch_type(s, mglIRTypeVector(obj->scalar, obj->rows));
        }
        if (obj->kind == MGLIR_TYPE_VECTOR) {
            /* vector[i] yields a scalar component */
            return scratch_type(s, mglIRTypeScalar(obj->scalar));
        }
        sema_error(s, e->line, "indexing a non-array type");
        return NULL;
    }
    case MGL_EXPR_CALL: {
        if (strcmp(e->u.call.name, "__mgl_array_length") == 0) {
            if (e->u.call.arg_count != 1) {
                sema_error(s, e->line, "array length() takes no arguments");
                return NULL;
            }
            /* `routine.length()` on an arrayed subroutine uniform: the
             * object is the uniform's one legal non-call use. */
            const int saved_probe = s->subroutine_length_probe;
            s->subroutine_length_probe = 1;
            MGLIRType *obj = check_expr(s, tab, e->u.call.args[0]);
            s->subroutine_length_probe = saved_probe;
            if (!obj) {
                return NULL;
            }
            if (obj->kind == MGLIR_TYPE_VECTOR ||
                obj->kind == MGLIR_TYPE_MATRIX) {
                return scratch_type(s,
                                    mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (obj->kind != MGLIR_TYPE_ARRAY) {
                sema_error(s, e->line,
                           "length() requires an array, vector, or matrix expression");
                return NULL;
            }
            AoaPartial *lp = aoa_partial_find(s, e->u.call.args[0]);
            if (lp || obj->aoa_dim_count > 1) {
                uint32_t len = obj->aoa_dim_count > 1 ? obj->aoa_dims[0]
                                                      : obj->array_size;
                if (lp) {
                    aoa_partial_remove(s, lp);
                }
                ast_make_int_literal((MGLExpr *)e, len);
                return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_INT));
            }
            if (obj->array_size == 0) {
                const MGLExpr *root = e->u.call.args[0];
                while (root && (root->kind == MGL_EXPR_MEMBER ||
                                root->kind == MGL_EXPR_INDEX)) {
                    root = root->kind == MGL_EXPR_MEMBER
                        ? root->u.member.object : root->u.index.object;
                }
                /* Geometry stage interface arrays are runtime-shaped in the
                 * IR so the same gl_PerVertex type can be shared by stages,
                 * but their length is fixed by the input topology. */
                if (root && root->kind == MGL_EXPR_VAR_REF &&
                    strcmp(root->u.var_ref.name, "gl_in") == 0 &&
                    s->stage == MGL_STAGE_GEOMETRY) {
                    return scratch_type(s,
                                        mglIRTypeScalar(MGLIR_SCALAR_INT));
                }
                Sym *owner = root && root->kind == MGL_EXPR_VAR_REF
                    ? symtab_lookup(tab, root->u.var_ref.name) : NULL;
                if (!owner || !(owner->qualifiers & MGL_AST_Q_BUFFER)) {
                    sema_error(s, e->line,
                               "runtime array length() requires the final member of a shader storage block");
                    return NULL;
                }
            }
            return scratch_type(s,
                                mglIRTypeScalar(MGLIR_SCALAR_INT));
        }
        /* Look up the function; GLSL 4.00 overload resolution uses arity
         * plus implicit conversion ranking (ARB_gpu_shader5). */
        Sym *sym = symtab_lookup(tab, e->u.call.name);
        if (sym && sym->kind == SYM_FUNCTION) {
            MGLIRType **argt = NULL;
            if (e->u.call.arg_count) {
                argt = (MGLIRType **)calloc(e->u.call.arg_count,
                                            sizeof(MGLIRType *));
                if (!argt) {
                    return NULL;
                }
            }
            for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                argt[i] = check_expr(s, tab, e->u.call.args[i]);
                if (aoa_partial_find(s, e->u.call.args[i]) &&
                    user_param_is_out(s, e->u.call.name,
                                      e->u.call.arg_count, i)) {
                    sema_error(s, e->line,
                               "sub-array of an array of arrays as an out "
                               "argument is not supported");
                }
            }
            Sym *hit = NULL;
            int best_max = 0, best_sum = 0, best_exact = -1;
            for (Sym *c = sym; c; c = c->next) {
                if (c->kind != SYM_FUNCTION ||
                    strcmp(c->name, e->u.call.name) != 0 ||
                    c->param_count != e->u.call.arg_count) {
                    continue;
                }
                int maxr = 0, sum = 0, exact = 0, ok = 1;
                for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                    if (!argt[i] || !c->param_types || !c->param_types[i]) {
                        ok = 0;
                        break;
                    }
                    int r = overload_conv_rank(argt[i], c->param_types[i]);
                    if (r < 0) {
                        ok = 0;
                        break;
                    }
                    if (r == 0) {
                        exact++;
                    }
                    sum += r;
                    if (r > maxr) {
                        maxr = r;
                    }
                }
                if (!ok) {
                    continue;
                }
                int better = 0;
                if (!hit) {
                    better = 1;
                } else if (maxr < best_max) {
                    better = 1;
                } else if (maxr == best_max && sum < best_sum) {
                    better = 1;
                } else if (maxr == best_max && sum == best_sum &&
                           exact > best_exact) {
                    better = 1;
                }
                if (better) {
                    hit = c;
                    best_max = maxr;
                    best_sum = sum;
                    best_exact = exact;
                }
            }
            free(argt);
            if (!hit) {
                sema_error(s, e->line, "no matching overload of '%s'",
                           e->u.call.name);
                return NULL;
            }
            for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                const int is_out = user_param_is_out(s, e->u.call.name,
                                                     e->u.call.arg_count, i);
                const MGLExpr *arg = peel_lvalue_base(e->u.call.args[i]);
                if (!arg || arg->kind != MGL_EXPR_VAR_REF ||
                    !arg->u.var_ref.name) {
                    continue;
                }
                Sym *as = symtab_lookup(tab, arg->u.var_ref.name);
                if (!as) {
                    continue;
                }
                if (is_out) {
                    uint32_t q = as->qualifiers;
                    /* GLSL 4.60 §6.1.1: a function parameter (in/out/inout)
                     * is an l-value and may be passed to an out/inout
                     * parameter.  const/readonly and a global `in` (see
                     * sym_is_global_input) must be rejected. */
                    int disqualified =
                        (q & (MGL_AST_Q_CONST | MGL_AST_Q_READONLY)) ||
                        sym_is_global_input(as);
                    if (disqualified) {
                        sema_error(s, e->line,
                                   "cannot pass '%s' to an out/inout parameter",
                                   arg->u.var_ref.name);
                        return NULL;
                    }
                    mark_sym_storage_written(as);
                } else if (!(as->qualifiers & MGL_AST_Q_READONLY) &&
                           ir_type_contains_image(as->type)) {
                    /* An image passed by value to a user function may still be
                     * written via imageStore/imageAtomic* inside the callee. */
                    mark_sym_storage_written(as);
                }
                if (s->module && strcmp(arg->u.var_ref.name, "gl_FragDepth") == 0) {
                    s->module->writes_frag_depth = 1;
                }
                if (s->stage == MGL_STAGE_VERTEX) {
                    if (strcmp(arg->u.var_ref.name, "gl_ClipVertex") == 0 ||
                        strcmp(arg->u.var_ref.name, "_mglClipVertex") == 0) {
                        s->writes_clip_vertex = 1;
                    } else if (strcmp(arg->u.var_ref.name, "gl_ClipDistance") == 0 &&
                               !(s->current_fn_name &&
                                 strcmp(s->current_fn_name, "main") == 0 &&
                                 symtab_lookup(tab, "_mgl_user_main") != NULL)) {
                        s->writes_clip_distance = 1;
                    }
                }
            }
            return hit->ret_type;
        }
        /* A local variable may shadow a function of the same name
         * (Mojang's notGamma pattern); fall back to the module's
         * function symbols before giving up. */
        {
            const MGLIRSymbol *fs = NULL;
            for (uint32_t mi = 0; mi < s->module->symbol_count; mi++) {
                MGLIRSymbol *ms = s->module->symbols[mi];
                if (ms->is_function &&
                    strcmp(ms->name, e->u.call.name) == 0) {
                    fs = ms;
                    break;
                }
            }
            if (fs) {
                if (e->u.call.arg_count != fs->param_count) {
                    sema_error(s, e->line,
                               "function '%s' expects %u argument(s), got %u",
                               e->u.call.name, fs->param_count,
                               e->u.call.arg_count);
                    return NULL;
                }
                for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                    MGLIRType *at = check_expr(s, tab, e->u.call.args[i]);
                    if (at && fs->param_types && fs->param_types[i] &&
                        !check_assign_op(fs->param_types[i], at)) {
                        sema_error(s, e->line,
                                   "argument %u of '%s' expects %s, got %s",
                                   i + 1, e->u.call.name,
                                   ir_type_str(fs->param_types[i], ta,
                                               sizeof(ta)),
                                   ir_type_str(at, tb, sizeof(tb)));
                    }
                    const MGLExpr *arg = peel_lvalue_base(e->u.call.args[i]);
                    if (arg && arg->kind == MGL_EXPR_VAR_REF &&
                        arg->u.var_ref.name) {
                        Sym *as = symtab_lookup(tab, arg->u.var_ref.name);
                        if (as && !(as->qualifiers & MGL_AST_Q_READONLY) &&
                            (user_param_is_out(s, e->u.call.name,
                                               e->u.call.arg_count, i) ||
                             ir_type_contains_image(as->type))) {
                            mark_sym_storage_written(as);
                        }
                        if (s->module &&
                            user_param_is_out(s, e->u.call.name,
                                              e->u.call.arg_count, i) &&
                            strcmp(arg->u.var_ref.name, "gl_FragDepth") == 0) {
                            s->module->writes_frag_depth = 1;
                        }
                        if (s->stage == MGL_STAGE_VERTEX &&
                            user_param_is_out(s, e->u.call.name,
                                              e->u.call.arg_count, i)) {
                            if (strcmp(arg->u.var_ref.name, "gl_ClipVertex") == 0 ||
                                strcmp(arg->u.var_ref.name, "_mglClipVertex") == 0) {
                                s->writes_clip_vertex = 1;
                            } else if (strcmp(arg->u.var_ref.name, "gl_ClipDistance") == 0 &&
                                       !(s->current_fn_name &&
                                         strcmp(s->current_fn_name, "main") == 0 &&
                                         symtab_lookup(tab, "_mgl_user_main") != NULL)) {
                                s->writes_clip_distance = 1;
                            }
                        }
                    }
                }
                return fs->return_type;
            }
        }
        if (!sym || sym->kind != SYM_FUNCTION) {
            /* builtin constructors / type conversions: T(...) yields type T.
             * Recognise every builtin type name plus user struct types. */
            MGLTypeSpec fake;
            memset(&fake, 0, sizeof(fake));
            int known = builtin_type_spec(s->tu, e->u.call.name, &fake);
            if (known != 0 && s->tu && s->tu->ext_bindless_texture) {
                MGLIRTexKind okind;
                MGLIRScalar ostorage;
                int odepth;
                size_t nlen = strlen(e->u.call.name);
                if (parse_opaque_name(e->u.call.name, nlen, 1, &okind,
                                      &ostorage, &odepth) == 0) {
                    fake.base = MGL_AST_TYPE_SAMPLER;
                    fake.name = (char *)e->u.call.name;
                    known = 0;
                } else if (parse_opaque_name(e->u.call.name, nlen, 0, &okind,
                                             &ostorage, &odepth) == 0) {
                    fake.base = MGL_AST_TYPE_IMAGE;
                    fake.name = (char *)e->u.call.name;
                    known = 0;
                }
            }
            int is_struct_ctor = 0;
            if (known != 0) {
                Sym *st = symtab_lookup(tab, e->u.call.name);
                if (st && st->kind == SYM_STRUCT) {
                    fake.base = MGL_AST_TYPE_STRUCT;
                    fake.name = (char *)e->u.call.name;
                    known = 0;
                    is_struct_ctor = 1;
                }
            }
            if (known == 0) {
                MGLIRType *t = scratch_type(s, resolve_type_spec(s, tab, &fake));
                if (t) {
                    MGLIRType **ats = (MGLIRType **)calloc(
                        e->u.call.arg_count, sizeof(MGLIRType *));
                    for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                        ats[i] = check_expr(s, tab, e->u.call.args[i]);
                    }
                    if (e->u.call.is_array_ctor &&
                        e->u.call.array_ctor_dim_count > 1) {
                        MGLIRType *at = check_aoa_ctor(s, tab, (MGLExpr *)e,
                                                       t, ats);
                        free(ats);
                        return at;
                    }
                    if (e->u.call.is_array_ctor) {
                        /* T[](a,b,...) / T[N](a,b,...): array constructor. */
                        if (e->u.call.array_ctor_size != 0 &&
                            e->u.call.array_ctor_size != e->u.call.arg_count) {
                            sema_error(s, e->line,
                                       "array constructor expects %u "
                                       "element(s), got %u",
                                       e->u.call.array_ctor_size,
                                       e->u.call.arg_count);
                            free(ats);
                            return NULL;
                        }
                        if (!is_struct_ctor && e->u.call.arg_count > 0) {
                            for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                                if (!ats[i] ||
                                    !check_assign_op(t, ats[i])) {
                                    sema_error(s, e->line,
                                               "array constructor element %u "
                                               "has incompatible type",
                                               i + 1);
                                    break;
                                }
                            }
                        }
                        free(ats);
                        return scratch_type(
                            s, mglIRTypeArray(t, e->u.call.arg_count));
                    }
                    if (!is_struct_ctor) {
                        check_constructor(s, e->line, e->u.call.name, t,
                                          (const MGLIRType *const *)ats,
                                          e->u.call.arg_count);
                    } else if (t->kind == MGLIR_TYPE_STRUCT) {
                        /* GLSL 4.60 §5.4.3: structure constructor arguments
                         * must match member types in order.  Also covers
                         * `{...}` init lists desugared into T(...). */
                        if (e->u.call.arg_count != t->member_count) {
                            sema_error(s, e->line,
                                       "structure constructor '%s' expects "
                                       "%u argument(s), got %u",
                                       e->u.call.name, t->member_count,
                                       e->u.call.arg_count);
                        } else {
                            for (uint32_t i = 0; i < e->u.call.arg_count;
                                 i++) {
                                MGLIRType *mt = t->members
                                    ? t->members[i] : NULL;
                                if (!ats[i] || !mt ||
                                    !check_assign_op(mt, ats[i])) {
                                    sema_error(s, e->line,
                                               "structure constructor '%s' "
                                               "argument %u type mismatch",
                                               e->u.call.name, i + 1);
                                    break;
                                }
                            }
                        }
                    }
                    free(ats);
                }
                return t;
            }
            {
                const MGLSubroutineType *sub_type =
                    subroutine_type_for_uniform(s, e->u.call.name);
                MGLIRType *sub_ret =
                    subroutine_uniform_call_type(s, tab, e->u.call.name);
                if (sub_ret && e->u.call.subroutine_element >= 0) {
                    /* The element subscript just picks which location's
                     * index is read; the signature comes from the uniform's
                     * type, so arity/type checks are unchanged. */
                }
                if (sub_ret) {
                    /* GLSL 4.60 §6.1: a subroutine is selected through a
                     * uniform whose type has a matching signature, so the
                     * call must have the signature's arity and argument
                     * types.  Without this a call with the wrong arity/type
                     * compiled and only failed (or silently misbehaved) in
                     * the backend. */
                    if (sub_type && e->u.call.arg_count != sub_type->param_count) {
                        sema_error(s, e->line,
                                   "subroutine '%s' expects %u argument(s), "
                                   "got %u", e->u.call.name,
                                   sub_type->param_count,
                                   e->u.call.arg_count);
                    }
                    for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                        MGLIRType *at = check_expr(s, tab, e->u.call.args[i]);
                        if (!sub_type || i >= sub_type->param_count) {
                            continue;
                        }
                        MGLIRType *want =
                            resolve_type_spec(s, tab, sub_type->param_types[i]);
                        if (want && sub_type->param_array_sizes &&
                            sub_type->param_array_sizes[i] > 0u) {
                            /* `in mat2 in_value[2]`: the formal is an array. */
                            MGLIRType *arr = mglIRTypeArray(
                                want, sub_type->param_array_sizes[i]);
                            if (arr) want = arr;
                        }
                        if (want && at && !check_assign_op(want, at)) {
                            sema_error(s, e->line,
                                       "argument %u of subroutine '%s' has "
                                       "incompatible type", i + 1,
                                       e->u.call.name);
                        }
                    }
                    return sub_ret;
                }
            }
            /* builtin functions (first-wave table) */
            MGLIRType **atb = (MGLIRType **)calloc(
                e->u.call.arg_count, sizeof(MGLIRType *));
            for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                atb[i] = check_expr(s, tab, e->u.call.args[i]);
            }
            int bknown = 0;
            MGLIRType *bt = builtin_call_type(e->u.call.name,
                                              (const MGLIRType *const *)atb,
                                              e->u.call.arg_count, s->stage,
                                              &bknown);
            /* GLSL 4.20: imageSize is ARB_shader_image_size; 4.30 core. */
            if (bknown && bt && strcmp(e->u.call.name, "imageSize") == 0) {
                uint32_t ver = s->tu ? s->tu->version : 0;
                int ext = s->tu && s->tu->ext_shader_image_size;
                if (ver > 0 && ver < 430 && !ext) {
                    free(atb);
                    sema_error(s, e->line,
                               "imageSize requires #version 430 or "
                               "GL_ARB_shader_image_size");
                    return NULL;
                }
            }
            /* Integer/bool mix(a,b,bvec) is EXT_shader_integer_mix; core
             * from GLSL 4.50 / ES 3.10.  A call like mix(10, 4, floatT)
             * resolves to float mix(float, float, float) via implicit
             * int->float conversion (GLSL 1.20+) and is NOT integer mix. */
            if (bknown && bt && strcmp(e->u.call.name, "mix") == 0 &&
                e->u.call.arg_count == 3 && atb[2] &&
                atb[2]->scalar == MGLIR_SCALAR_BOOL &&
                (bt->scalar == MGLIR_SCALAR_INT ||
                 bt->scalar == MGLIR_SCALAR_UINT ||
                 bt->scalar == MGLIR_SCALAR_BOOL)) {
                uint32_t ver = s->tu ? s->tu->version : 0;
                int is_es = s->tu && s->tu->version_profile &&
                            strcmp(s->tu->version_profile, "es") == 0;
                int ext = s->tu && s->tu->ext_shader_integer_mix;
                uint32_t min_ver = is_es ? 310u : 450u;
                if (ver > 0 && ver < min_ver && !ext) {
                    free(atb);
                    sema_error(s, e->line,
                               "integer mix requires #version %u%s or "
                               "GL_EXT_shader_integer_mix",
                               min_ver, is_es ? " es" : "");
                    return NULL;
                }
            }
            /* GL_AMD_shader_trinary_minmax: min3/max3/mid3. */
            if (bknown && bt &&
                (strcmp(e->u.call.name, "min3") == 0 ||
                 strcmp(e->u.call.name, "max3") == 0 ||
                 strcmp(e->u.call.name, "mid3") == 0)) {
                if (!(s->tu && s->tu->ext_amd_shader_trinary_minmax)) {
                    free(atb);
                    sema_error(s, e->line,
                               "%s requires #extension GL_AMD_shader_trinary_minmax",
                               e->u.call.name);
                    return NULL;
                }
            }
            if (bknown && bt && e->u.call.arg_count > 0) {
                const char *an = e->u.call.name;
                /* GLSL 4.60 §8.11: atomicAdd and family operate only on
                 * shader storage block members or shared variables.
                 * SPIRV-Cross may also emit atomicAdd(atomic_uint, 0) for
                 * OpAtomicLoad — accept atomic_uint there. */
                if (an && strncmp(an, "atomic", 6) == 0 &&
                    strncmp(an, "atomicCounter", 13) != 0) {
                    const MGLExpr *mem = e->u.call.args[0];
                    while (mem && (mem->kind == MGL_EXPR_MEMBER ||
                                   mem->kind == MGL_EXPR_INDEX)) {
                        mem = mem->kind == MGL_EXPR_MEMBER
                            ? mem->u.member.object : mem->u.index.object;
                    }
                    int mem_ok = 0;
                    if (mem && mem->kind == MGL_EXPR_VAR_REF &&
                        mem->u.var_ref.name) {
                        Sym *sy = symtab_lookup(tab, mem->u.var_ref.name);
                        if (sy && (sy->qualifiers &
                                   (MGL_AST_Q_BUFFER | MGL_AST_Q_SHARED)))
                            mem_ok = 1;
                        if (!mem_ok && sy && sy->type &&
                            sy->type->kind == MGLIR_TYPE_ATOMIC_COUNTER)
                            mem_ok = 1;
                        if (mem_ok && sy) {
                            mark_sym_storage_written(sy);
                        }
                    }
                    if (!mem_ok) {
                        free(atb);
                        sema_error(s, e->line,
                                   "atomic memory functions require a shader "
                                   "storage block member or shared variable");
                        return NULL;
                    }
                }
                /* Memory-qualifier and atomic-format checks for image ops. */
                const char *bn = e->u.call.name;
                int is_load = strcmp(bn, "imageLoad") == 0;
                int is_store = strcmp(bn, "imageStore") == 0;
                int is_atomic = strncmp(bn, "imageAtomic", 11) == 0;
                if (is_load || is_store || is_atomic) {
                    const MGLExpr *img_e = peel_lvalue_base(e->u.call.args[0]);
                    Sym *img = NULL;
                    if (img_e && img_e->kind == MGL_EXPR_VAR_REF &&
                        img_e->u.var_ref.name) {
                        img = symtab_lookup(tab, img_e->u.var_ref.name);
                    }
                    if (img && img->kind == SYM_VARIABLE) {
                        if (is_load &&
                            (img->qualifiers & MGL_AST_Q_WRITEONLY)) {
                            sema_error(s, e->line,
                                       "imageLoad of writeonly image");
                        }
                        if ((is_store || is_atomic) &&
                            (img->qualifiers & MGL_AST_Q_READONLY)) {
                            sema_error(s, e->line,
                                       "%s of readonly image", bn);
                        } else if (is_store || is_atomic) {
                            mark_sym_storage_written(img);
                        }
                        if (is_atomic) {
                            const char *fmt = img->image_format;
                            if (!fmt ||
                                (strcmp(fmt, "r32i") != 0 &&
                                 strcmp(fmt, "r32ui") != 0 &&
                                 strcmp(fmt, "r32f") != 0)) {
                                sema_error(s, e->line,
                                           "image atomic requires r32i, r32ui, "
                                           "or r32f format");
                            } else if (strcmp(fmt, "r32f") == 0 &&
                                       strcmp(bn, "imageAtomicExchange") == 0 &&
                                       bt) {
                                if (img->ir) {
                                    img->ir->uses_float_atomic = 1;
                                }
                                if (img->owner_ir) {
                                    img->owner_ir->uses_float_atomic = 1;
                                }
                            }
                        }
                    }
                }
            }
            free(atb);
            if (bknown) {
                if (bt) {
                    return scratch_type(s, bt);
                }
                sema_error(s, e->line,
                           "no matching overload of builtin '%s' for the "
                           "given argument types", e->u.call.name);
                return NULL;
            }
            sema_error(s, e->line, "call to undeclared function '%s'",
                       e->u.call.name);
            return NULL;
        }
        if (e->u.call.arg_count != sym->param_count) {
            sema_error(s, e->line, "function '%s' expects %u argument(s), got %u",
                       e->u.call.name, sym->param_count, e->u.call.arg_count);
            return NULL;
        }
        for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
            MGLIRType *at = check_expr(s, tab, e->u.call.args[i]);
            if (at && sym->param_types && sym->param_types[i]) {
                if (!check_assign_op(sym->param_types[i], at)) {
                    sema_error(s, e->line, "argument %u of '%s' expects %s, got %s",
                               i + 1, e->u.call.name,
                               ir_type_str(sym->param_types[i], ta, sizeof(ta)),
                               ir_type_str(at, tb, sizeof(tb)));
                }
            }
        }
        return sym->ret_type;
    }
    case MGL_EXPR_UNARY: {
        MGLIRType *o = check_expr(s, tab, e->u.unary.operand);
        if (!o) {
            return NULL;
        }
        switch (e->u.unary.op) {
        case MGL_OP_NOT:
            if (o->kind != MGLIR_TYPE_SCALAR || o->scalar != MGLIR_SCALAR_BOOL) {
                sema_error(s, e->line, "logical not requires bool");
                return NULL;
            }
            return scratch_type(s, mglIRTypeScalar(MGLIR_SCALAR_BOOL));
        case MGL_OP_BNOT:
            if (!is_numeric(o) || o->scalar == MGLIR_SCALAR_FLOAT ||
                o->scalar == MGLIR_SCALAR_DOUBLE) {
                sema_error(s, e->line, "bitwise not requires integer operand");
                return NULL;
            }
            return o;
        case MGL_OP_ADD:
        case MGL_OP_SUB:
            if (!is_numeric(o)) {
                sema_error(s, e->line, "unary +/- requires numeric operand");
                return NULL;
            }
            return o;
        case MGL_OP_INC:
        case MGL_OP_DEC:
            if (!is_numeric(o)) {
                sema_error(s, e->line, "++/-- requires numeric lvalue");
                return NULL;
            }
            {
                const MGLExpr *op_base = peel_lvalue_base(e->u.unary.operand);
                if (op_base && op_base->kind == MGL_EXPR_VAR_REF &&
                    op_base->u.var_ref.name) {
                    mark_sym_storage_written(
                        symtab_lookup(tab, op_base->u.var_ref.name));
                    if (s->module &&
                        strcmp(op_base->u.var_ref.name, "gl_FragDepth") == 0) {
                        s->module->writes_frag_depth = 1;
                    }
                    if (s->stage == MGL_STAGE_VERTEX) {
                        if (strcmp(op_base->u.var_ref.name, "gl_ClipVertex") == 0 ||
                            strcmp(op_base->u.var_ref.name, "_mglClipVertex") == 0) {
                            s->writes_clip_vertex = 1;
                        } else if (strcmp(op_base->u.var_ref.name, "gl_ClipDistance") == 0 &&
                                   !(s->current_fn_name &&
                                     strcmp(s->current_fn_name, "main") == 0 &&
                                     symtab_lookup(tab, "_mgl_user_main") != NULL)) {
                            s->writes_clip_distance = 1;
                        }
                    }
                }
            }
            return o;
        default:
            return o;
        }
    }
    case MGL_EXPR_BINARY: {
        const MGLExpr *stack_buf[32];
        const MGLExpr **spine = stack_buf;
        size_t cap = 32u;
        size_t count = 0u;
        const MGLExpr *cur = e;
        while (cur && cur->kind == MGL_EXPR_BINARY) {
            if (count == cap) {
                size_t new_cap = cap * 2u;
                const MGLExpr **grown;
                if (spine == stack_buf) {
                    grown = (const MGLExpr **)malloc(new_cap * sizeof(*grown));
                    if (!grown) {
                        sema_error(s, e->line, "out of memory");
                        return NULL;
                    }
                    memcpy(grown, stack_buf, count * sizeof(*grown));
                } else {
                    grown = (const MGLExpr **)realloc(spine, new_cap * sizeof(*grown));
                    if (!grown) {
                        free(spine);
                        sema_error(s, e->line, "out of memory");
                        return NULL;
                    }
                }
                spine = grown;
                cap = new_cap;
            }
            spine[count++] = cur;
            cur = cur->u.binary.lhs;
        }
        MGLIRType *l = check_expr(s, tab, cur);
        if (!l) {
            if (spine != stack_buf) free(spine);
            return NULL;
        }
        for (size_t i = count; i-- > 0u;) {
            const MGLExpr *node = spine[i];
            MGLIRType *r = check_expr(s, tab, node->u.binary.rhs);
            if (!r) {
                if (spine != stack_buf) free(spine);
                return NULL;
            }
            l = check_binary_op(s, node, l, r);
            if (!l) {
                if (spine != stack_buf) free(spine);
                return NULL;
            }
        }
        if (spine != stack_buf) free(spine);
        return l;
    }
    case MGL_EXPR_ASSIGN: {
        /* GLSL 4.60 §11.2.1.2.3: TCS may only write per-vertex outputs at
         * gl_InvocationID (CTS tc_invalid_write_operation…). */
        if (s->stage == MGL_STAGE_TESS_CONTROL && e->u.assign.lhs) {
            const MGLExpr *lhs = e->u.assign.lhs;
            const MGLExpr *indexed = NULL;
            if (lhs->kind == MGL_EXPR_MEMBER && lhs->u.member.object &&
                lhs->u.member.object->kind == MGL_EXPR_INDEX) {
                indexed = lhs->u.member.object;
            } else if (lhs->kind == MGL_EXPR_INDEX) {
                indexed = lhs;
            }
            if (indexed && indexed->u.index.object &&
                indexed->u.index.object->kind == MGL_EXPR_VAR_REF) {
                const char *base = indexed->u.index.object->u.var_ref.name;
                const MGLExpr *ix = indexed->u.index.index;
                /* Patch-wide builtins (tess levels) and inputs are exempt;
                 * only gl_out / per-vertex user outputs are restricted. */
                int per_vertex_out = 0;
                if (base && strcmp(base, "gl_out") == 0) {
                    per_vertex_out = 1;
                } else if (base) {
                    Sym *sym = symtab_lookup(tab, base);
                    if (sym && sym->kind == SYM_VARIABLE && sym->type &&
                        (sym->qualifiers & MGL_AST_Q_OUT) &&
                        !(sym->qualifiers & MGL_AST_Q_PATCH) &&
                        sym->type->kind == MGLIR_TYPE_ARRAY) {
                        per_vertex_out = 1;
                    }
                }
                if (per_vertex_out && ix &&
                    !(ix->kind == MGL_EXPR_VAR_REF && ix->u.var_ref.name &&
                      strcmp(ix->u.var_ref.name, "gl_InvocationID") == 0)) {
                    sema_error(s, e->line,
                               "tessellation control per-vertex outputs may "
                               "only be written at gl_InvocationID");
                }
            }
        }
        MGLIRType *l = check_expr(s, tab, e->u.assign.lhs);
        MGLIRType *r = check_expr(s, tab, e->u.assign.rhs);
        if (!l || !r) {
            return NULL;
        }
        if (aoa_partial_find(s, e->u.assign.lhs)) {
            sema_error(s, e->line, "assignment to a sub-array of an array "
                       "of arrays is not supported");
            return NULL;
        }
        /* Buffer/image memory quals: no write to readonly, no read of
         * writeonly (GLSL §4.10). */
        {
            const MGLExpr *lhs = e->u.assign.lhs;
            while (lhs && (lhs->kind == MGL_EXPR_MEMBER ||
                           lhs->kind == MGL_EXPR_INDEX)) {
                lhs = lhs->kind == MGL_EXPR_MEMBER ? lhs->u.member.object
                                                   : lhs->u.index.object;
            }
            if (lhs && lhs->kind == MGL_EXPR_VAR_REF && lhs->u.var_ref.name) {
                const char *ln = lhs->u.var_ref.name;
                if (strcmp(ln, "gl_MinProgramTexelOffset") == 0 ||
                    strcmp(ln, "gl_MaxProgramTexelOffset") == 0) {
                    sema_error(s, e->line,
                               "cannot write to const builtin '%s'", ln);
                    return NULL;
                }
                if (s->module && strcmp(ln, "gl_FragDepth") == 0) {
                    s->module->writes_frag_depth = 1;
                }
                if (s->stage == MGL_STAGE_VERTEX) {
                    if (strcmp(ln, "gl_ClipVertex") == 0 ||
                        strcmp(ln, "_mglClipVertex") == 0) {
                        s->writes_clip_vertex = 1;
                    } else if (strcmp(ln, "gl_ClipDistance") == 0 &&
                               !(s->current_fn_name &&
                                 strcmp(s->current_fn_name, "main") == 0 &&
                                 symtab_lookup(tab, "_mgl_user_main") != NULL)) {
                        s->writes_clip_distance = 1;
                    }
                }
                Sym *ls = symtab_lookup(tab, ln);
                /* GLSL 4.60 §6.1.1: explicit `in` parameters are writable
                 * local l-values.  Only a global `in` is immutable. */
                if (ls) {
                    int in_only = sym_is_global_input(ls);
                    if ((ls->qualifiers & (MGL_AST_Q_READONLY |
                                           MGL_AST_Q_CONST)) ||
                        in_only || ls->builtin_state_kind != 0u) {
                        sema_error(s, e->line,
                                   "cannot write to %s variable '%s'",
                                   (ls->qualifiers & MGL_AST_Q_CONST)
                                       ? "const"
                                       : in_only ? "in"
                                       : (ls->builtin_state_kind != 0u)
                                           ? "uniform" : "readonly",
                                   ln);
                        return NULL;
                    }
                    mark_sym_storage_written(ls);
                }
            }
            const MGLExpr *rhs = e->u.assign.rhs;
            while (rhs && (rhs->kind == MGL_EXPR_MEMBER ||
                           rhs->kind == MGL_EXPR_INDEX)) {
                rhs = rhs->kind == MGL_EXPR_MEMBER ? rhs->u.member.object
                                                   : rhs->u.index.object;
            }
            if (rhs && rhs->kind == MGL_EXPR_VAR_REF && rhs->u.var_ref.name) {
                Sym *rs = symtab_lookup(tab, rhs->u.var_ref.name);
                if (rs && (rs->qualifiers & MGL_AST_Q_WRITEONLY)) {
                    sema_error(s, e->line,
                               "cannot read writeonly variable '%s'",
                               rhs->u.var_ref.name);
                    return NULL;
                }
            }
        }
        /* GLSL 4.60 §5.9: compound assignment `l op= r` is equivalent to
         * `l = l op r`, so `vec3 *= mat3` and `mat3 op= float` are valid when
         * the binary result is assignable to `l`. */
        if (e->u.assign.op == MGL_OP_MUL_ASSIGN &&
            (l->kind == MGLIR_TYPE_MATRIX || r->kind == MGLIR_TYPE_MATRIX)) {
            if (!is_numeric(l) || !is_numeric(r)) {
                sema_error(s, e->line, "cannot assign %s to %s",
                           ir_type_str(r, ta, sizeof(ta)),
                           ir_type_str(l, tb, sizeof(tb)));
                return NULL;
            }
            MGLIRType *mr = matrix_mul_result(s, e, l, r);
            if (!mr) {
                return NULL;
            }
            if (!check_assign_op(l, mr)) {
                sema_error(s, e->line, "cannot assign %s to %s",
                           ir_type_str(mr, ta, sizeof(ta)),
                           ir_type_str(l, tb, sizeof(tb)));
                return NULL;
            }
            return l;
        }
        if ((e->u.assign.op == MGL_OP_ADD_ASSIGN ||
             e->u.assign.op == MGL_OP_SUB_ASSIGN ||
             e->u.assign.op == MGL_OP_DIV_ASSIGN) &&
            l->kind == MGLIR_TYPE_MATRIX && r->kind == MGLIR_TYPE_SCALAR) {
            MGLIRType *lsc = scratch_type(s, mglIRTypeScalar(l->scalar));
            if (lsc && implicit_convert(r, lsc)) {
                return l;
            }
        }
        if (!check_assign_op(l, r)) {
            sema_error(s, e->line, "cannot assign %s to %s",
                       ir_type_str(r, ta, sizeof(ta)),
                       ir_type_str(l, tb, sizeof(tb)));
            return NULL;
        }
        return l;
    }
    case MGL_EXPR_TERNARY: {
        MGLIRType *c = check_expr(s, tab, e->u.ternary.cond);
        MGLIRType *a = check_expr(s, tab, e->u.ternary.then);
        MGLIRType *b = check_expr(s, tab, e->u.ternary.else_);
        if (!c || !a || !b) {
            return NULL;
        }
        if (c->scalar != MGLIR_SCALAR_BOOL) {
            sema_error(s, e->line, "ternary condition must be bool");
            return NULL;
        }
        if (!ir_type_equal(a, b)) {
            /* GLSL 4.60 §5.9 & §4.1.10: ternary branches may match via
             * implicit conversion (scalar, same-size vector, or float->double
             * matrix of the same dimensions). */
            if (a->kind == b->kind &&
                (a->kind == MGLIR_TYPE_SCALAR ||
                 (a->kind == MGLIR_TYPE_VECTOR && a->cols == b->cols))) {
                if (implicit_convert(a, b)) {
                    return b;
                }
                if (implicit_convert(b, a)) {
                    return a;
                }
            }
            if (a->kind == MGLIR_TYPE_MATRIX && b->kind == MGLIR_TYPE_MATRIX &&
                a->cols == b->cols && a->rows == b->rows) {
                if (a->scalar == MGLIR_SCALAR_FLOAT &&
                    b->scalar == MGLIR_SCALAR_DOUBLE) {
                    return b;
                }
                if (b->scalar == MGLIR_SCALAR_FLOAT &&
                    a->scalar == MGLIR_SCALAR_DOUBLE) {
                    return a;
                }
            }
            sema_error(s, e->line, "ternary branches must have identical types (%s vs %s)",
                       ir_type_str(a, ta, sizeof(ta)),
                       ir_type_str(b, tb, sizeof(tb)));
            return NULL;
        }
        return a;
    }
    default:
        return NULL;
    }
}

/* ------------------------------------------------------------------ */
/* Block layout computation                                            */
/* ------------------------------------------------------------------ */

/* CTS basic-syntax accepts non-final unsized SSBO members
 * (e.g. `vec4 a[]; vec4 b;` / `vec4 a[]; vec4 b[];`).  Spec §4.3.9 only
 * allows a trailing runtime array; size non-final unsized members from
 * constant indices in the TU so subsequent members get correct offsets. */
static void expr_gather_member_const_index(const MGLExpr *e,
                                          const char *inst_name,
                                          const char *member_name,
                                          uint32_t *max_idx,
                                          int *found)
{
    if (!e || !member_name || !max_idx || !found) return;
    switch (e->kind) {
    case MGL_EXPR_INDEX: {
        const MGLExpr *obj = e->u.index.object;
        const MGLExpr *ix = e->u.index.index;
        int match = 0;
        if (obj && obj->kind == MGL_EXPR_MEMBER && obj->u.member.field &&
            strcmp(obj->u.member.field, member_name) == 0) {
            /* Size from any `*.member[const]` — instance name may be the
             * block type or the instance id depending on the declarator. */
            (void)inst_name;
            match = 1;
        } else if (obj && obj->kind == MGL_EXPR_VAR_REF &&
                   obj->u.var_ref.name &&
                   strcmp(obj->u.var_ref.name, member_name) == 0) {
            /* Anonymous block: member promoted to global name. */
            match = 1;
        }
        if (match && ix && ix->kind == MGL_EXPR_LITERAL) {
            double v = ix->u.literal.value;
            if (v >= 0.0 && v < 65536.0) {
                uint32_t idx = (uint32_t)v;
                if (!*found || idx > *max_idx) *max_idx = idx;
                *found = 1;
            }
        }
        expr_gather_member_const_index(obj, inst_name, member_name,
                                       max_idx, found);
        expr_gather_member_const_index(ix, inst_name, member_name,
                                       max_idx, found);
        break;
    }
    case MGL_EXPR_MEMBER:
        expr_gather_member_const_index(e->u.member.object, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_EXPR_UNARY:
        expr_gather_member_const_index(e->u.unary.operand, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_EXPR_BINARY:
        while (e && e->kind == MGL_EXPR_BINARY) {
            expr_gather_member_const_index(e->u.binary.rhs, inst_name,
                                           member_name, max_idx, found);
            e = e->u.binary.lhs;
        }
        expr_gather_member_const_index(e, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_EXPR_ASSIGN:
        expr_gather_member_const_index(e->u.assign.lhs, inst_name,
                                       member_name, max_idx, found);
        expr_gather_member_const_index(e->u.assign.rhs, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_EXPR_TERNARY:
        expr_gather_member_const_index(e->u.ternary.cond, inst_name,
                                       member_name, max_idx, found);
        expr_gather_member_const_index(e->u.ternary.then, inst_name,
                                       member_name, max_idx, found);
        expr_gather_member_const_index(e->u.ternary.else_, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_EXPR_CALL:
        for (uint32_t i = 0; i < e->u.call.arg_count; i++)
            expr_gather_member_const_index(e->u.call.args[i], inst_name,
                                           member_name, max_idx, found);
        break;
    case MGL_EXPR_INIT_LIST:
        for (uint32_t i = 0; i < e->u.init_list.arg_count; i++)
            expr_gather_member_const_index(e->u.init_list.args[i], inst_name,
                                           member_name, max_idx, found);
        break;
    default:
        break;
    }
}

static void stmt_gather_member_const_index(const MGLStmt *st,
                                          const char *inst_name,
                                          const char *member_name,
                                          uint32_t *max_idx,
                                          int *found)
{
    if (!st) return;
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++)
            stmt_gather_member_const_index(st->u.compound.stmts[i], inst_name,
                                           member_name, max_idx, found);
        break;
    case MGL_STMT_EXPR:
        expr_gather_member_const_index(st->u.expr.expr, inst_name, member_name,
                                       max_idx, found);
        break;
    case MGL_STMT_IF:
        expr_gather_member_const_index(st->u.ifs.cond, inst_name, member_name,
                                       max_idx, found);
        stmt_gather_member_const_index(st->u.ifs.then, inst_name, member_name,
                                       max_idx, found);
        stmt_gather_member_const_index(st->u.ifs.else_, inst_name, member_name,
                                       max_idx, found);
        break;
    case MGL_STMT_WHILE:
        expr_gather_member_const_index(st->u.whilex.cond, inst_name,
                                       member_name, max_idx, found);
        stmt_gather_member_const_index(st->u.whilex.body, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_STMT_DO_WHILE:
        stmt_gather_member_const_index(st->u.whilex.body, inst_name,
                                       member_name, max_idx, found);
        expr_gather_member_const_index(st->u.whilex.cond, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_STMT_FOR:
        stmt_gather_member_const_index(st->u.loop.init, inst_name, member_name,
                                       max_idx, found);
        expr_gather_member_const_index(st->u.loop.cond, inst_name, member_name,
                                       max_idx, found);
        expr_gather_member_const_index(st->u.loop.incr, inst_name, member_name,
                                       max_idx, found);
        stmt_gather_member_const_index(st->u.loop.body, inst_name, member_name,
                                       max_idx, found);
        break;
    case MGL_STMT_SWITCH:
        expr_gather_member_const_index(st->u.switchx.cond, inst_name,
                                       member_name, max_idx, found);
        stmt_gather_member_const_index(st->u.switchx.body, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_STMT_CASE:
        /* Case labels carry no index expr; body statements follow as
         * siblings inside the switch compound (already walked). */
        break;
    case MGL_STMT_DEFAULT:
        break;
    case MGL_STMT_RETURN:
        expr_gather_member_const_index(st->u.ret.value, inst_name,
                                       member_name, max_idx, found);
        break;
    case MGL_STMT_DECL:
        if (st->u.decl.decl && st->u.decl.decl->init)
            expr_gather_member_const_index(st->u.decl.decl->init, inst_name,
                                           member_name, max_idx, found);
        break;
    default:
        break;
    }
}

static uint32_t ssbo_unsized_member_size_from_ast(const Sema *s,
                                                 const char *inst_name,
                                                 const char *member_name)
{
    uint32_t max_idx = 0;
    int found = 0;
    if (!s || !s->tu || !member_name) return 1u;
    for (uint32_t i = 0; i < s->tu->decl_count; i++) {
        const MGLDecl *d = s->tu->decls[i];
        if (!d || !d->body) continue;
        stmt_gather_member_const_index(d->body, inst_name, member_name,
                                       &max_idx, &found);
    }
    return found ? (max_idx + 1u) : 1u;
}

static MGLIRLayoutStd layout_standard_for_decl(const Sema *s,
                                               const MGLDecl *d)
{
    if (!d) {
        return MGLIR_LAYOUT_STD140;
    }

    uint32_t layout_qual = d->layout;
    if (layout_qual == MGL_AST_LAYOUT_DEFAULT && s && s->tu) {
        if (d->qualifiers & MGL_AST_Q_BUFFER)
            layout_qual = s->tu->default_buffer_layout;
        else if (d->qualifiers & MGL_AST_Q_UNIFORM)
            layout_qual = s->tu->default_uniform_layout;
    }

    switch (layout_qual) {
    case MGL_AST_LAYOUT_STD140: return MGLIR_LAYOUT_STD140;
    case MGL_AST_LAYOUT_STD430: return MGLIR_LAYOUT_STD430;
    case MGL_AST_LAYOUT_SHARED: return MGLIR_LAYOUT_SHARED;
    case MGL_AST_LAYOUT_PACKED: return MGLIR_LAYOUT_PACKED;
    default: return MGLIR_LAYOUT_STD140;
    }
}

static void layout_block(Sema *s, const MGLDecl *d, MGLIRType *block_type)
{
    MGLIRType *root = block_type;
    while (block_type && block_type->kind == MGLIR_TYPE_ARRAY &&
           block_type->elem_type)
        block_type = block_type->elem_type;
    if (!block_type || block_type->kind != MGLIR_TYPE_STRUCT ||
        block_type->member_count == 0)
        return;
    MGLIRLayoutStd std = layout_standard_for_decl(s, d);
    const int is_ssbo = (d->qualifiers & MGL_AST_Q_BUFFER) != 0;
    for (uint32_t i = 0; i < block_type->member_count; i++) {
        MGLIRType *member = block_type->members[i];
        /* GL 4.6 §7.7.2: atomic counters may only be declared at global
         * scope; a block member of atomic_uint type is an error. */
        const MGLIRType *mbase = member;
        while (mbase && mbase->kind == MGLIR_TYPE_ARRAY)
            mbase = mbase->elem_type;
        if (mbase && mbase->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
            sema_error(s, d->line,
                       "atomic counter '%s' cannot be declared inside an interface block",
                       block_type->member_names[i]
                           ? block_type->member_names[i] : "?");
        }
        if (member && member->kind == MGLIR_TYPE_ARRAY &&
            member->array_size == 0) {
            const int is_last = (i + 1 == block_type->member_count);
            const char *mn = block_type->member_names[i];
            const int is_clip_cull =
                mn && (strcmp(mn, "gl_ClipDistance") == 0 ||
                       strcmp(mn, "gl_CullDistance") == 0);
            const int is_io =
                (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) != 0;
            if (is_io && is_clip_cull) {
                member->array_size = ssbo_unsized_member_size_from_ast(
                    s, d->name, mn);
            } else if (is_ssbo && !is_last) {
                /* Non-final unsized SSBO member (CTS basic-syntax): size from
                 * constant indices so later members lay out correctly. */
                member->array_size = ssbo_unsized_member_size_from_ast(
                    s, d->name, mn);
            } else if (!is_ssbo || !is_last) {
                sema_error(s, d->line,
                           "runtime array '%s' must be the final member of a shader storage block",
                           mn);
            }
        }
    }
    uint32_t size = 0;
    /* Layout the declared type (array-of-block or bare block) so
     * member_offsets and array_stride are both populated. */
    if (mglIRComputeLayout(root, std, &size) != 0) {
        sema_error(s, d->line, "failed to compute layout for block '%s'",
                   d->name ? d->name : "?");
    }
    (void)size;
}

/* ------------------------------------------------------------------ */
/* Declarations                                                        */
/* ------------------------------------------------------------------ */

static void analyze_decl(Sema *s, SymTab *tab, const MGLDecl *d, int global);
static void analyze_stmt(Sema *s, SymTab *tab, const MGLStmt *st);

static void check_image_decl(Sema *s, const MGLDecl *d, const MGLIRType *t)
{
    if (!t || t->kind != MGLIR_TYPE_IMAGE) {
        return;
    }
    const int ro = (d->qualifiers & MGL_AST_Q_READONLY) != 0;
    const int wo = (d->qualifiers & MGL_AST_Q_WRITEONLY) != 0;
    /* GLSL / ARB_shader_image_load_store: illegal to qualify an image with
     * both readonly and writeonly. SPIR-V NonReadable+NonWritable is handled
     * by stripping the pair in mgl_spirv_glsl.c before this frontend runs. */
    if (ro && wo) {
        sema_error(s, d->line,
                   "image cannot be both readonly and writeonly");
    }
    /* ARB_shader_image_load_store / GLSL core: a format layout is required
     * on any image that can be read.  EXT_shader_image_load_formatted lifts
     * that for imageLoad — the bound texture supplies the format. */
    if (!d->layout_image_format && !wo &&
        !(s->tu && s->tu->ext_shader_image_load_formatted)) {
        sema_error(s, d->line,
                   "image declaration requires a format layout qualifier");
    }
    if (d->layout_image_format) {
        const char *fmt = d->layout_image_format;
        size_t n = strlen(fmt);
        int fmt_uint = (n >= 2 && fmt[n - 2] == 'u' && fmt[n - 1] == 'i');
        int fmt_int = (!fmt_uint && n >= 1 && fmt[n - 1] == 'i');
        if (fmt_uint && t->tex_storage != MGLIR_SCALAR_UINT) {
            sema_error(s, d->line,
                       "image format '%s' requires a uimage type", fmt);
        } else if (fmt_int && t->tex_storage != MGLIR_SCALAR_INT) {
            sema_error(s, d->line,
                       "image format '%s' requires an iimage type", fmt);
        } else if (!fmt_uint && !fmt_int &&
                   t->tex_storage != MGLIR_SCALAR_FLOAT) {
            sema_error(s, d->line,
                       "image format '%s' requires a floating-point image type",
                       fmt);
        }
    }
}

static void analyze_function(Sema *s, SymTab *tab, const MGLDecl *d)
{
    check_user_ident(s, d->line, d->name, 0);
    for (uint32_t i = 0; i < d->param_count; i++) {
        if (d->params[i])
            check_user_ident(s, d->params[i]->line, d->params[i]->name, 0);
    }
    Sym *sym = sym_new(d->name);
    if (!sym) {
        return;
    }
    sym->kind = SYM_FUNCTION;
    sym->param_count = d->param_count;
    if (d->param_count) {
        sym->param_types = (MGLIRType **)calloc(d->param_count, sizeof(MGLIRType *));
        if (!sym->param_types) {
            free(sym->name);
            free(sym);
            return;
        }
    }
    /* Return type includes array dims on the function declarator
     * (`float[3] f()` → array(float, 3)). */
    sym->ret_type = resolve_decl_type(s, tab, d);
    for (uint32_t i = 0; i < d->param_count; i++) {
        MGLDecl *pd = d->params[i];
        sym->param_types[i] = resolve_decl_type(s, tab, pd);
        if (!sym->param_types[i]) {
            sym_free(sym);
            return;
        }
        check_image_decl(s, pd, sym->param_types[i]);
    }
    if (symtab_lookup_local(tab, d->name) != NULL) {
        /* Overloads (same name, different parameter count) are legal.
         * A matching prototype may be followed by a definition. */
        Sym *prev = symtab_lookup_local(tab, d->name);
        int is_overload = 0;
        int is_redef = 0;
        if (prev && prev->kind == SYM_FUNCTION) {
            int same_sig = 0;
            for (Sym *c = prev; c; c = c->next) {
                if (c->kind != SYM_FUNCTION ||
                    strcmp(c->name, d->name) != 0 ||
                    c->param_count != d->param_count) {
                    continue;
                }
                int match = ir_type_equal(c->ret_type, sym->ret_type);
                for (uint32_t i = 0; match && i < d->param_count; i++) {
                    if (!ir_type_equal(c->param_types[i],
                                      sym->param_types[i])) {
                        match = 0;
                    }
                }
                if (match) {
                    same_sig = 1;
                    prev = c;
                    break;
                }
            }
            if (same_sig) {
                is_redef = 1;
            } else {
                is_overload = 1;
            }
        }
        if (is_redef) {
            /* Keep the first symbol; analyze the body if this is the
             * defining declaration. */
            sym_free(sym);
            if (d->body) {
                symtab_push(tab);
                for (uint32_t i = 0; i < d->param_count; i++) {
                    Sym *ps = sym_new(
                        d->params[i]->name ? d->params[i]->name : "");
                    if (ps) {
                        ps->kind = SYM_VARIABLE;
                        ps->type = prev->param_types[i];
                        ps->qualifiers = d->params[i]->qualifiers;
                        ps->image_format = d->params[i]->layout_image_format;
                        symtab_insert(tab, ps);
                    }
                }
                analyze_stmt(s, tab, d->body);
                symtab_pop(tab);
            }
            return;
        }
        if (!is_overload) {
            sema_error(s, d->line, "redeclaration of '%s'", d->name);
            sym_free(sym);
            return;
        }
    }
    symtab_insert(tab, sym);

    /* Add the function to the module (prototypes and definitions alike). */
    MGLIRSymbol *isym = (MGLIRSymbol *)calloc(1, sizeof(*isym));
    if (isym) {
        isym->name = strdup(d->name);
        isym->is_function = 1;
        isym->return_type = ir_type_clone(sym->ret_type);
        isym->param_count = d->param_count;
        if (d->param_count) {
            isym->param_types = (MGLIRType **)calloc(d->param_count,
                                                     sizeof(MGLIRType *));
            if (isym->param_types) {
                for (uint32_t i = 0; i < d->param_count; i++) {
                    isym->param_types[i] = ir_type_clone(sym->param_types[i]);
                }
            }
        }
        s->module->symbols = (MGLIRSymbol **)realloc(
            s->module->symbols,
            (s->module->symbol_count + 1) * sizeof(MGLIRSymbol *));
        if (s->module->symbols) {
            s->module->symbols[s->module->symbol_count++] = isym;
        } else {
            free(isym->name);
            free(isym);
        }
    }

    /* Function body: push a scope containing parameters. */
    if (d->body) {
        symtab_push(tab);
        for (uint32_t i = 0; i < d->param_count; i++) {
            Sym *ps = sym_new(d->params[i]->name ? d->params[i]->name : "");
            if (ps) {
                ps->kind = SYM_VARIABLE;
                ps->type = sym->param_types[i];
                ps->qualifiers = d->params[i]->qualifiers;
                ps->image_format = d->params[i]->layout_image_format;
                symtab_insert(tab, ps);
            }
        }
        MGLIRType *saved_ret = s->cur_ret_type;
        const char *saved_fn = s->current_fn_name;
        s->cur_ret_type = sym->ret_type;
        s->current_fn_name = d->name;
        analyze_stmt(s, tab, d->body);
        s->cur_ret_type = saved_ret;
        s->current_fn_name = saved_fn;
        symtab_pop(tab);
    }
}

/* GLSL 4.60 §4.4.1.3 / §4.4.2: layout(component).  Varyings are linked by
 * per-(location, component) Metal tags, which only the vertex-output /
 * fragment-input interface supports; other uses fail compile instead of
 * aliasing component 0. */
static uint32_t iface_member_location_slots(const MGLIRType *t)
{
    if (!t) return 1u;
    uint32_t mult = 1u;
    while (t->kind == MGLIR_TYPE_ARRAY) {
        mult *= (t->array_size > 0u) ? t->array_size : 1u;
        t = t->elem_type;
        if (!t) return mult;
    }
    uint32_t per = 1u;
    if (t->kind == MGLIR_TYPE_MATRIX) {
        const uint32_t rows = t->rows > 0u ? t->rows : 1u;
        const uint32_t cols = t->cols > 0u ? t->cols : 1u;
        const uint32_t row_slots =
            (t->scalar == MGLIR_SCALAR_DOUBLE && rows >= 3u) ? 2u : 1u;
        per = cols * row_slots;
    } else if (t->kind == MGLIR_TYPE_VECTOR &&
               t->scalar == MGLIR_SCALAR_DOUBLE && t->cols >= 3u) {
        per = 2u;
    }
    return mult * per;
}

static void check_component_layout(Sema *s, const MGLDecl *d,
                                   const MGLIRType *t, const char *var_name)
{
    const MGLIRType *bt = t;
    if (bt && bt->kind == MGLIR_TYPE_ARRAY && bt->elem_type) {
        bt = bt->elem_type;
    }
    if (bt && bt->kind == MGLIR_TYPE_STRUCT && d->struct_member_count > 0) {
        int block_supported =
            !(d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER)) &&
            (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) &&
            ((s->stage == MGL_STAGE_VERTEX && (d->qualifiers & MGL_AST_Q_OUT)) ||
             (s->stage == MGL_STAGE_FRAGMENT && (d->qualifiers & MGL_AST_Q_IN)));
        for (uint32_t m = 0; m < bt->member_count; m++) {
            const MGLDecl *mdecl = nth_expanded_member(
                d->struct_members, d->struct_member_count, m);
            if (!mdecl || mdecl->layout_component < 0) {
                continue;
            }
            const char *mname = (bt->member_names && bt->member_names[m])
                                    ? bt->member_names[m]
                                    : var_name;
            if ((d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER)) ||
                !(d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT))) {
                sema_error(s, mdecl->line ? mdecl->line : d->line,
                           "layout(component) on uniform/buffer block members "
                           "is not supported");
                return;
            }
            if (!block_supported) {
                sema_error(s, mdecl->line ? mdecl->line : d->line,
                           "layout(component) on '%s' is only supported on "
                           "vertex outputs and fragment inputs",
                           mname);
                return;
            }
            if (mdecl->layout_location < 0 && d->layout_location < 0) {
                sema_error(s, mdecl->line ? mdecl->line : d->line,
                           "layout(component) on '%s' requires location",
                           mname);
                return;
            }
            const MGLIRType *et = bt->members ? bt->members[m] : NULL;
            while (et && et->kind == MGLIR_TYPE_ARRAY) {
                et = et->elem_type;
            }
            if (!et ||
                (et->kind != MGLIR_TYPE_SCALAR &&
                 et->kind != MGLIR_TYPE_VECTOR)) {
                sema_error(s, mdecl->line ? mdecl->line : d->line,
                           "layout(component) on '%s' requires a scalar or "
                           "vector",
                           mname);
                return;
            }
            uint32_t is_double = et->scalar == MGLIR_SCALAR_DOUBLE;
            uint32_t width = (et->kind == MGLIR_TYPE_VECTOR ? et->cols : 1u) *
                             (is_double ? 2u : 1u);
            uint32_t comp = (uint32_t)mdecl->layout_component;
            if (comp + width > 4u || (is_double && (comp & 1u))) {
                sema_error(s, mdecl->line ? mdecl->line : d->line,
                           "layout(component = %u) on '%s' exceeds the "
                           "location",
                           comp, mname);
                return;
            }
        }
    } else {
        for (uint32_t i = 0; i < d->struct_member_count; i++) {
            if (d->struct_members[i] &&
                d->struct_members[i]->layout_component >= 0) {
                sema_error(s, d->line,
                           "layout(component) on block members is not supported");
                return;
            }
        }
    }
    if (d->layout_component < 0) {
        return;
    }
    if (d->layout_location < 0) {
        sema_error(s, d->line, "layout(component) on '%s' requires location",
                   var_name);
        return;
    }
    const MGLIRType *et = t;
    while (et && et->kind == MGLIR_TYPE_ARRAY) {
        et = et->elem_type;
    }
    if (!et || (et->kind != MGLIR_TYPE_SCALAR && et->kind != MGLIR_TYPE_VECTOR)) {
        sema_error(s, d->line,
                   "layout(component) on '%s' requires a scalar or vector",
                   var_name);
        return;
    }
    uint32_t is_double = et->scalar == MGLIR_SCALAR_DOUBLE;
    uint32_t width = (et->kind == MGLIR_TYPE_VECTOR ? et->cols : 1u) *
                     (is_double ? 2u : 1u);
    uint32_t comp = (uint32_t)d->layout_component;
    if (comp + width > 4u || (is_double && (comp & 1u))) {
        sema_error(s, d->line,
                   "layout(component = %u) on '%s' exceeds the location",
                   comp, var_name);
        return;
    }
    int supported = (s->stage == MGL_STAGE_VERTEX &&
                     (d->qualifiers & MGL_AST_Q_OUT)) ||
                    (s->stage == MGL_STAGE_FRAGMENT &&
                     (d->qualifiers & MGL_AST_Q_IN));
    if (!supported) {
        sema_error(s, d->line,
                   "layout(component) on '%s' is only supported on vertex "
                   "outputs and fragment inputs",
                   var_name);
    }
}

static int ir_type_contains_double(const MGLIRType *t)
{
    if (!t) return 0;
    if (t->kind == MGLIR_TYPE_SCALAR || t->kind == MGLIR_TYPE_VECTOR ||
        t->kind == MGLIR_TYPE_MATRIX) {
        return t->scalar == MGLIR_SCALAR_DOUBLE;
    }
    if (t->kind == MGLIR_TYPE_ARRAY) {
        return ir_type_contains_double(t->elem_type);
    }
    if (t->kind == MGLIR_TYPE_STRUCT) {
        for (uint32_t i = 0; i < t->member_count; i++) {
            if (ir_type_contains_double(t->members[i])) return 1;
        }
    }
    return 0;
}

static void sema_xfb_type_size_align(const MGLIRType *t,
                                     uint32_t *size_out,
                                     uint32_t *align_out)
{
    uint32_t sz = 0u;
    uint32_t al = 4u;
    if (!t) {
        if (size_out) *size_out = 0u;
        if (align_out) *align_out = 4u;
        return;
    }
    switch (t->kind) {
    case MGLIR_TYPE_SCALAR:
        if (t->scalar == MGLIR_SCALAR_DOUBLE ||
            t->scalar == MGLIR_SCALAR_INT64 ||
            t->scalar == MGLIR_SCALAR_UINT64) {
            sz = 8u;
            al = 8u;
        } else {
            sz = 4u;
            al = 4u;
        }
        break;
    case MGLIR_TYPE_VECTOR:
        if (t->scalar == MGLIR_SCALAR_DOUBLE ||
            t->scalar == MGLIR_SCALAR_INT64 ||
            t->scalar == MGLIR_SCALAR_UINT64) {
            sz = (uint32_t)t->cols * 8u;
            al = 8u;
        } else {
            sz = (uint32_t)t->cols * 4u;
            al = 4u;
        }
        break;
    case MGLIR_TYPE_MATRIX:
        if (t->scalar == MGLIR_SCALAR_DOUBLE ||
            t->scalar == MGLIR_SCALAR_INT64 ||
            t->scalar == MGLIR_SCALAR_UINT64) {
            sz = (uint32_t)t->cols * (uint32_t)t->rows * 8u;
            al = 8u;
        } else {
            sz = (uint32_t)t->cols * (uint32_t)t->rows * 4u;
            al = 4u;
        }
        break;
    case MGLIR_TYPE_ARRAY: {
        uint32_t esz = 0u, eal = 4u;
        sema_xfb_type_size_align(t->elem_type, &esz, &eal);
        sz = esz * t->array_size;
        al = eal;
        break;
    }
    case MGLIR_TYPE_STRUCT: {
        uint32_t cur = 0u;
        for (uint32_t m = 0u; m < t->member_count; m++) {
            uint32_t msz = 0u, mal = 4u;
            sema_xfb_type_size_align(t->members[m], &msz, &mal);
            if (mal > al) al = mal;
            cur = ((cur + mal - 1u) / mal) * mal + msz;
        }
        sz = cur;
        break;
    }
    default:
        sz = 4u;
        al = 4u;
        break;
    }
    if (size_out) *size_out = sz;
    if (align_out) *align_out = al;
}

static void analyze_variable(Sema *s, SymTab *tab, const MGLDecl *d, int global)
{
    /* GLSL 4.60 §4.4.5: `layout(row_major) buffer;` / `uniform;` sets the
     * default matrix major for subsequent buffer/uniform declarations. */
    uint32_t inherited_major = MGL_AST_MATRIX_DEFAULT;
    if (s && s->tu) {
        if (d->qualifiers & MGL_AST_Q_BUFFER)
            inherited_major = s->tu->default_buffer_matrix_major;
        else if (d->qualifiers & MGL_AST_Q_UNIFORM)
            inherited_major = s->tu->default_uniform_matrix_major;
    }
    if (d->name)
        check_user_ident(s, d->line, d->name, global ? 1 : 0);
    if (d->type && d->type->base == MGL_AST_TYPE_STRUCT && d->type->name) {
        const int is_builtin_param_struct =
            (strcmp(d->type->name, "gl_DepthRangeParameters") == 0 ||
             strcmp(d->type->name, "gl_PointParameters") == 0) &&
            d->struct_member_count == 0;
        if (!is_builtin_param_struct)
            check_user_ident(s, d->line, d->type->name, global ? 1 : 0);
    }
    if (d->is_block && d->type && d->type->base != MGL_AST_TYPE_STRUCT) {
        sema_error(s, d->line,
                   "illegal use of reserved identifier as interface block name");
    }
    if ((d->qualifiers & (MGL_AST_Q_BUFFER | MGL_AST_Q_UNIFORM)) &&
        d->type && d->type->base == MGL_AST_TYPE_STRUCT &&
        !d->type->name && !d->name && d->struct_member_count > 0) {
        /* `buffer struct { ... };` — parser ate `struct` as the keyword. */
        sema_error(s, d->line,
                   "illegal use of reserved identifier as interface block name");
    }
    {
        const int member_allow_gl =
            (global && d->type && d->type->name &&
             (strcmp(d->type->name, "gl_PerVertex") == 0 ||
              strcmp(d->type->name, "gl_FogParameters") == 0))
                ? 1
                : 0;
        for (uint32_t mi = 0; mi < d->struct_member_count; mi++) {
            for (const MGLDecl *m = d->struct_members[mi]; m;
                 m = m->next_declarator) {
                check_user_ident(s, m->line, m->name, member_allow_gl);
            }
        }
    }
    /* GLSL §4.3.7 / §4.3.9: buffer variables must be interface-block
     * members (or the block itself), never freestanding globals. */
    if (global && (d->qualifiers & MGL_AST_Q_BUFFER) &&
        !(d->struct_members && d->struct_member_count > 0)) {
        sema_error(s, d->line,
                   "buffer variable '%s' must be declared inside a shader "
                   "storage block",
                   d->name ? d->name : "?");
        return;
    }
    /* std430 is only valid on buffer blocks, not uniform blocks. */
    if ((d->qualifiers & MGL_AST_Q_UNIFORM) &&
        d->struct_members && d->struct_member_count > 0 &&
        d->layout == MGL_AST_LAYOUT_STD430) {
        sema_error(s, d->line,
                   "layout specifier 'std430' is incompatible with uniform "
                   "blocks");
    }
    /* Memory qualifier conflicts on buffer declarations (images report
     * this in check_image_decl). */
    if ((d->qualifiers & MGL_AST_Q_BUFFER) &&
        (d->qualifiers & MGL_AST_Q_READONLY) &&
        (d->qualifiers & MGL_AST_Q_WRITEONLY)) {
        sema_error(s, d->line,
                   "cannot declare both readonly and writeonly");
    }
    /* Interface-block members: no initializers; packing/binding layouts
     * are block-level only; member memory quals must not fight the block. */
    if (d->struct_members && d->struct_member_count > 0 &&
        (d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER))) {
        uint32_t nexp = count_expanded_members(d->struct_members,
                                               d->struct_member_count);
        for (uint32_t mi = 0; mi < nexp; mi++) {
            const MGLDecl *m = nth_expanded_member(
                d->struct_members, d->struct_member_count, mi);
            if (!m) continue;
            if (m->init) {
                sema_error(s, m->line,
                           "initialization of buffer/uniform block member "
                           "'%s' is not allowed",
                           m->name ? m->name : "?");
            }
            if (m->layout != MGL_AST_LAYOUT_DEFAULT) {
                sema_error(s, m->line,
                           "unknown layout specifier on block member '%s'",
                           m->name ? m->name : "?");
            }
            if (m->layout_binding >= 0) {
                sema_error(s, m->line,
                           "layout(binding) is not allowed on block member "
                           "'%s'",
                           m->name ? m->name : "?");
            }
            uint32_t mq = m->qualifiers;
            /* Member may be `readonly writeonly` (length()-only).  A
             * conflict with the enclosing block's memory quals is still
             * illegal (CTS negative-glsl-compileTime). */
            if ((d->qualifiers & MGL_AST_Q_READONLY) &&
                (mq & MGL_AST_Q_WRITEONLY)) {
                sema_error(s, m->line,
                           "cannot declare both readonly and writeonly on "
                           "'%s'",
                           m->name ? m->name : "?");
            }
            if ((d->qualifiers & MGL_AST_Q_WRITEONLY) &&
                (mq & MGL_AST_Q_READONLY)) {
                sema_error(s, m->line,
                           "cannot declare both readonly and writeonly on "
                           "'%s'",
                           m->name ? m->name : "?");
            }
        }
    }
    /* layout(binding) range for uniform / shader-storage blocks. */
    if ((d->qualifiers & (MGL_AST_Q_BUFFER | MGL_AST_Q_UNIFORM)) &&
        d->layout_binding >= 0 &&
        d->struct_members && d->struct_member_count > 0) {
        uint32_t n = 1u;
        if (d->array_count > 0 && d->array_dims && d->array_dims[0] > 0)
            n = d->array_dims[0];
        if ((uint32_t)d->layout_binding >= MAX_BINDABLE_BUFFERS ||
            (uint64_t)(uint32_t)d->layout_binding + (uint64_t)n >
                (uint64_t)MAX_BINDABLE_BUFFERS) {
            sema_error(s, d->line,
                       "invalid value %d for layout specifier 'binding'",
                       d->layout_binding);
        }
    }
    MGLIRType *t = resolve_decl_type_major(s, tab, d, inherited_major);
    if (!t) {
        return;
    }
    /* GLSL 4.60 §4.3.4 / §4.3.6: fragment shader outputs cannot be
     * double-precision, and fragment shader double-precision inputs must be
     * qualified 'flat'. */
    if (global && s->stage == MGL_STAGE_FRAGMENT) {
        const char *vn = d->name ? d->name : "";
        if ((d->qualifiers & MGL_AST_Q_OUT) && ir_type_contains_double(t)) {
            sema_error(s, d->line,
                       "fragment shader output '%s' cannot have "
                       "double-precision type",
                       vn);
        }
        if ((d->qualifiers & MGL_AST_Q_IN) &&
            !(d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER))) {
            if (d->struct_members && d->struct_member_count > 0) {
                const MGLIRType *bt = t;
                if (bt->kind == MGLIR_TYPE_ARRAY && bt->elem_type) {
                    bt = bt->elem_type;
                }
                if (bt->kind == MGLIR_TYPE_STRUCT) {
                    uint32_t nexp = count_expanded_members(
                        d->struct_members, d->struct_member_count);
                    for (uint32_t mi = 0; mi < nexp && mi < bt->member_count;
                         mi++) {
                        const MGLDecl *m = nth_expanded_member(
                            d->struct_members, d->struct_member_count, mi);
                        if (!m) continue;
                        if (ir_type_contains_double(bt->members[mi]) &&
                            !(d->qualifiers & MGL_AST_Q_FLAT) &&
                            !(m->qualifiers & MGL_AST_Q_FLAT)) {
                            sema_error(s, m->line ? m->line : d->line,
                                       "fragment shader double-precision "
                                       "input '%s' must be qualified 'flat'",
                                       m->name ? m->name : vn);
                        }
                    }
                }
            } else if (ir_type_contains_double(t) &&
                       !(d->qualifiers & MGL_AST_Q_FLAT)) {
                sema_error(s, d->line,
                           "fragment shader double-precision input '%s' must "
                           "be qualified 'flat'",
                           vn);
            }
        }
    }
    if (t->kind == MGLIR_TYPE_ARRAY && t->aoa_dim_count > 1) {
        const MGLIRType *et = t->elem_type;
        if (et && (et->kind == MGLIR_TYPE_SAMPLER ||
                   et->kind == MGLIR_TYPE_IMAGE ||
                   et->kind == MGLIR_TYPE_ATOMIC_COUNTER)) {
            sema_error(s, d->line, "arrays of arrays of opaque types are "
                       "not supported ('%s')", d->name ? d->name : "");
        } else if (d->struct_members && d->struct_member_count > 0) {
            sema_error(s, d->line, "arrays of arrays of interface blocks "
                       "are not supported ('%s')", d->name ? d->name : "");
        } else if (global && (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT))) {
            sema_error(s, d->line, "arrays of arrays are not supported on "
                       "shader inputs or outputs ('%s')",
                       d->name ? d->name : "");
        }
    }
    if (d->struct_members && (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT))) {
        uint32_t nexp = count_expanded_members(d->struct_members,
                                               d->struct_member_count);
        for (uint32_t mi = 0; mi < nexp; mi++) {
            const MGLDecl *m = nth_expanded_member(
                d->struct_members, d->struct_member_count, mi);
            if (m && m->aoa_dim_count > 1) {
                sema_error(s, m->line, "arrays of arrays are not supported "
                           "on shader inputs or outputs ('%s')",
                           m->name ? m->name : "");
            }
        }
    }
    /* GLSL image uniforms: format layout required unless writeonly-only;
     * readonly+writeonly is illegal; format scalar must match image* /
     * iimage* / uimage*. */
    check_image_decl(s, d, t);
    /* GLSL 4.60 §4.4.5 / ARB_shading_language_420pack: layout(binding)
     * applies only to opaque uniforms (sampler/image/atomic_uint) and to
     * uniform / shader-storage blocks — not to plain uniforms. */
    if (d->layout_binding >= 0) {
        const MGLIRType *bt = t;
        while (bt && bt->kind == MGLIR_TYPE_ARRAY)
            bt = bt->elem_type;
        int binding_ok = 0;
        if (bt) {
            if (bt->kind == MGLIR_TYPE_SAMPLER ||
                bt->kind == MGLIR_TYPE_IMAGE ||
                bt->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
                binding_ok = 1;
            } else if (bt->kind == MGLIR_TYPE_STRUCT &&
                       d->struct_members && d->struct_member_count > 0 &&
                       (d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER))) {
                binding_ok = 1;
            }
        }
        if (!binding_ok) {
            sema_error(s, d->line,
                       "layout(binding) is not allowed on this declaration");
        } else if (bt) {
            uint32_t n = 1u;
            if (t->kind == MGLIR_TYPE_ARRAY && t->array_size > 0u)
                n = t->array_size;
            uint32_t maxb = 0u;
            if (bt->kind == MGLIR_TYPE_SAMPLER)
                maxb = MGL_SEMA_MAX_COMBINED_TEXTURE_IMAGE_UNITS;
            else if (bt->kind == MGLIR_TYPE_IMAGE)
                maxb = MGL_SEMA_MAX_IMAGE_UNITS;
            else if (bt->kind == MGLIR_TYPE_ATOMIC_COUNTER)
                maxb = (uint32_t)MAX_BINDABLE_BUFFERS;
            if (maxb &&
                (uint64_t)(uint32_t)d->layout_binding + (uint64_t)n > maxb) {
                sema_error(s, d->line,
                           "invalid value %d for layout specifier 'binding'",
                           d->layout_binding);
            }
        }
    }
    /* GLSL 4.60 §4.4.6: nameless `uniform atomic_uint;` sets the default
     * offset for subsequent counters on that binding without occupying a
     * counter slot. */
    {
        const MGLIRType *at = t;
        while (at && at->kind == MGLIR_TYPE_ARRAY)
            at = at->elem_type;
        if (!d->name && at && at->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
            if (d->layout_offset >= 0 && d->layout_binding < 0) {
                sema_error(s, d->line,
                           "layout(offset) on atomic_uint requires layout(binding)");
                mglIRTypeDestroy(t);
                return;
            }
            if (d->layout_offset >= 0 &&
                ((uint32_t)d->layout_offset % 4u) != 0u) {
                sema_error(s, d->line,
                           "atomic counter offset %d must be a multiple of 4",
                           d->layout_offset);
                mglIRTypeDestroy(t);
                return;
            }
            uint32_t bind = d->layout_binding >= 0
                                ? (uint32_t)d->layout_binding : 0u;
            uint32_t off = 0u;
            if (d->layout_offset >= 0)
                off = (uint32_t)d->layout_offset;
            else if (bind < 128u)
                off = s->ac_default_offset[bind];
            if (bind < 128u)
                s->ac_default_offset[bind] = off;
            mglIRTypeDestroy(t);
            return;
        }
        if (!d->name &&
            !(d->struct_members && d->struct_member_count > 0)) {
            mglIRTypeDestroy(t);
            return;
        }
    }
    /* Anonymous blocks (uniform DrawColor { ... }; with no instance name)
     * take their interface name from the block type name; their members
     * are registered as block-scoped uniform symbols so the body can
     * reference them directly. */
    const char *var_name = d->name;
    int is_anon_block = 0;
    if (!var_name && d->struct_members && d->struct_member_count > 0 &&
        d->type && d->type->name) {
        var_name = d->type->name;
        is_anon_block = 1;
    }
    /* Local `struct S { … };` (and `struct S { … } v;`) must publish
     * SYM_STRUCT so later `S(...)` / `S[N](...)` constructors resolve.
     * Global type-only defs are registered in the TU pre-pass; locals
     * only reach analyze_variable. */
    if (d->type && d->type->base == MGL_AST_TYPE_STRUCT && d->type->name &&
        d->struct_members && d->struct_member_count > 0 &&
        !(d->qualifiers &
          (MGL_AST_Q_IN | MGL_AST_Q_OUT | MGL_AST_Q_UNIFORM |
           MGL_AST_Q_BUFFER))) {
        Sym *existing = symtab_lookup(tab, d->type->name);
        if (!existing || existing->kind != SYM_STRUCT) {
            const MGLIRType *st = t;
            while (st && st->kind == MGLIR_TYPE_ARRAY && st->elem_type)
                st = st->elem_type;
            if (st && st->kind == MGLIR_TYPE_STRUCT) {
                Sym *ss = sym_new(d->type->name);
                if (ss) {
                    ss->kind = SYM_STRUCT;
                    ss->type = ir_type_clone(st);
                    ss->type_owned = ss->type ? 1 : 0;
                    if (ss->type)
                        symtab_insert(tab, ss);
                    else {
                        free(ss->name);
                        free(ss);
                    }
                }
            }
        }
        /* Type-only definition: no variable to declare. */
        if (!d->name) {
            mglIRTypeDestroy(t);
            return;
        }
        is_anon_block = 0;
        var_name = d->name;
    }
    if (!var_name) {
        mglIRTypeDestroy(t);
        return;
    }
    /* GLSL 4.60 §4.3.8–§4.3.9: TCS/TES per-vertex in/out must be arrays;
     * patch in is illegal in TCS; patch out is illegal in TES.  Explicitly
     * sized input arrays must equal gl_MaxPatchVertices; sized TCS outputs
     * must equal layout(vertices = N). */
    if (global &&
        (s->stage == MGL_STAGE_TESS_CONTROL ||
         s->stage == MGL_STAGE_TESS_EVALUATION) &&
        (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) &&
        !(d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER))) {
        const int is_patch = (d->qualifiers & MGL_AST_Q_PATCH) != 0;
        if (is_patch) {
            if (s->stage == MGL_STAGE_TESS_CONTROL &&
                (d->qualifiers & MGL_AST_Q_IN)) {
                sema_error(s, d->line,
                           "patch inputs are not allowed in tessellation "
                           "control shaders");
            }
            if (s->stage == MGL_STAGE_TESS_EVALUATION &&
                (d->qualifiers & MGL_AST_Q_OUT)) {
                sema_error(s, d->line,
                           "patch outputs are not allowed in tessellation "
                           "evaluation shaders");
            }
        } else if (d->array_count == 0) {
            /* TES outputs are ordinary per-vertex varyings (like VS outs),
             * not patch-vertex arrays. */
            if (!(s->stage == MGL_STAGE_TESS_EVALUATION &&
                  (d->qualifiers & MGL_AST_Q_OUT))) {
                sema_error(s, d->line,
                           "per-vertex tessellation %s '%s' must be declared "
                           "as an array",
                           (d->qualifiers & MGL_AST_Q_IN) ? "input" : "output",
                           var_name);
            }
        } else if (d->array_dims && d->array_dims[0] > 0u) {
            const uint32_t sz = d->array_dims[0];
            if (d->qualifiers & MGL_AST_Q_IN) {
                if (sz != MGL_SEMA_MAX_PATCH_VERTICES) {
                    sema_error(s, d->line,
                               "sized tessellation input array '%s' must "
                               "match gl_MaxPatchVertices (%u)",
                               var_name, MGL_SEMA_MAX_PATCH_VERTICES);
                }
            } else if (s->stage == MGL_STAGE_TESS_CONTROL &&
                       (d->qualifiers & MGL_AST_Q_OUT) && s->tu &&
                       s->tu->layout_vertices > 0 &&
                       sz != (uint32_t)s->tu->layout_vertices) {
                sema_error(s, d->line,
                           "sized tessellation control output array '%s' "
                           "must match layout(vertices = %d)",
                           var_name, s->tu->layout_vertices);
            }
        }
    }
    /* GLSL 4.60 §7.1: sized redecl of gl_ClipDistance / gl_CullDistance
     * must not exceed gl_MaxClipDistances / gl_MaxCullDistances. */
    if (global && var_name &&
        (strcmp(var_name, "gl_ClipDistance") == 0 ||
         strcmp(var_name, "gl_CullDistance") == 0) &&
        t->kind == MGLIR_TYPE_ARRAY && t->array_size > 8u) {
        sema_error(s, d->line,
                   "'%s' array size %u exceeds implementation limit 8",
                   var_name, t->array_size);
    }
    /* GLSL 4.60 §4.3: compute shaders have no user in/out variables. */
    if (global && s->stage == MGL_STAGE_COMPUTE && d->name &&
        (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) &&
        !(d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER |
                           MGL_AST_Q_SHARED))) {
        sema_error(s, d->line,
                   "compute shaders cannot declare user %s '%s'",
                   (d->qualifiers & MGL_AST_Q_OUT) ? "output" : "input",
                   d->name);
    }
    /* GLSL 4.60 §4.3.4: VS inputs cannot be bool, opaque, or structs, and
     * cannot use centroid/sample/patch. */
    if (global && s->stage == MGL_STAGE_VERTEX &&
        (d->qualifiers & MGL_AST_Q_IN) &&
        !(d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER |
                           MGL_AST_Q_OUT))) {
        if (d->qualifiers & MGL_AST_Q_CENTROID) {
            sema_error(s, d->line,
                       "centroid is not allowed on vertex shader inputs");
        }
        if (d->qualifiers & MGL_AST_Q_SAMPLE) {
            sema_error(s, d->line,
                       "sample is not allowed on vertex shader inputs");
        }
        if (d->qualifiers & MGL_AST_Q_PATCH) {
            sema_error(s, d->line,
                       "patch is not allowed on vertex shader inputs");
        }
        const MGLIRType *bt = t;
        while (bt && bt->kind == MGLIR_TYPE_ARRAY)
            bt = bt->elem_type;
        if (bt) {
            if ((bt->kind == MGLIR_TYPE_SCALAR ||
                 bt->kind == MGLIR_TYPE_VECTOR ||
                 bt->kind == MGLIR_TYPE_MATRIX) &&
                bt->scalar == MGLIR_SCALAR_BOOL) {
                sema_error(s, d->line,
                           "boolean vertex shader input '%s' is not allowed",
                           var_name);
            } else if (bt->kind == MGLIR_TYPE_SAMPLER ||
                       bt->kind == MGLIR_TYPE_IMAGE ||
                       bt->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
                sema_error(s, d->line,
                           "opaque vertex shader input '%s' is not allowed",
                           var_name);
            } else if (bt->kind == MGLIR_TYPE_STRUCT) {
                sema_error(s, d->line,
                           "structure vertex shader input '%s' is not allowed",
                           var_name);
            }
        }
    }
    /* GL 4.6 §7.7.2 / GLSL 4.60 §4.4.6: atomic counters live at global
     * scope only, cannot carry layout(location), and an explicit offset
     * must keep the whole counter inside MAX_ATOMIC_COUNTER_BUFFER_SIZE. */
    {
        const MGLIRType *at = t;
        while (at && at->kind == MGLIR_TYPE_ARRAY)
            at = at->elem_type;
        if (at && at->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
            if (d->layout_location >= 0) {
                sema_error(s, d->line,
                           "layout(location = %d) is not allowed for atomic counter '%s'",
                           d->layout_location, var_name);
            }
            if (t->kind == MGLIR_TYPE_ARRAY && t->array_size == 0u) {
                sema_error(s, d->line,
                           "atomic counter array '%s' must be declared with a size",
                           var_name);
            }
            if (d->layout_offset >= 0 && d->layout_binding < 0) {
                sema_error(s, d->line,
                           "layout(offset) on atomic_uint '%s' requires layout(binding)",
                           var_name);
            } else if (d->layout_offset >= 0 &&
                       ((uint32_t)d->layout_offset % 4u) != 0u) {
                sema_error(s, d->line,
                           "atomic counter '%s' offset %d must be a multiple of 4",
                           var_name, d->layout_offset);
            }
            if (d->layout_offset >= 0) {
                uint32_t elems = 1u;
                if (t->kind == MGLIR_TYPE_ARRAY && t->array_size > 0u)
                    elems = t->array_size;
                if ((uint64_t)(uint32_t)d->layout_offset +
                        (uint64_t)elems * 4u >
                    MGL_SEMA_MAX_ATOMIC_COUNTER_BUFFER_SIZE) {
                    sema_error(s, d->line,
                               "atomic counter '%s' offset %d with %u element(s) "
                               "exceeds the maximum atomic counter buffer size",
                               var_name, d->layout_offset, elems);
                }
            }
        }
    }
    check_component_layout(s, d, t, var_name);
    Sym *existing = symtab_lookup_local(tab, var_name);
    if (existing != NULL && existing->kind != SYM_STRUCT) {
        uint32_t q = d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER);
        uint32_t eq = existing->qualifiers &
                      (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER);
        if (s->tu && s->tu->allow_matching_redecl && global && q && q == eq &&
            existing->kind == SYM_VARIABLE &&
            ir_type_equal(existing->type, t)) {
            mglIRTypeDestroy(t);
            return;
        }
        sema_error(s, d->line, "redeclaration of '%s'", var_name);
        mglIRTypeDestroy(t);
        return;
    }
    /* GLSL 4.60 §4.2: a variable's name enters scope only after its
     * initializer, so `vec4 texelSize = vec4(texelSize, 1.0/texelSize);`
     * resolves `texelSize` in the initializer to the enclosing scope. */
    if (d->init) {
        /* GLSL 4.20 pack: desugar `{...}` into typed constructors so the
         * existing check_expr / codegen paths apply. */
        MGLDecl *mut = (MGLDecl *)d;
        mut->init = rewrite_initializer(s, tab, mut->init, t);
        MGLIRType *it = check_expr(s, tab, d->init);
        if (it && !check_assign_op(t, it)) {
            sema_error(s, d->line, "initializer type mismatch in declaration of '%s'",
                       d->name);
        }
        /* GLSL: an unsized array declared with an initializer infers its
         * size from the initializer (e.g. `const vec2[] p = vec2[](...)`).
         * Without this the symbol keeps array_size == 0, so the codegen
         * type model reports it as a non-array and dynamic indexing fails
         * with "codegen: indexing this type is not implemented in M1". */
        if (t->kind == MGLIR_TYPE_ARRAY && t->array_size == 0 &&
            it && it->kind == MGLIR_TYPE_ARRAY && it->array_size > 0) {
            t->array_size = it->array_size;
            /* Keep AST array dims in sync for local STMT_DECL codegen. */
            if (mut->array_count > 0 && mut->array_dims) {
                mut->array_dims[0] = it->array_size;
            }
        }
    }
    Sym *sym = sym_new(var_name);
    if (!sym) {
        mglIRTypeDestroy(t);
        return;
    }
    sym->kind = SYM_VARIABLE;
    sym->type = t;
    sym->type_owned = 1;
    sym->qualifiers = d->qualifiers;
    sym->image_format = d->layout_image_format;
    symtab_insert(tab, sym);

    if (global) {
        MGLIRSymbol *isym = (MGLIRSymbol *)calloc(1, sizeof(*isym));
        if (isym) {
            isym->name = strdup(var_name);
            isym->type = t;              /* owned by module now */
            isym->qualifiers = d->qualifiers;
            isym->layout = d->layout;
            isym->matrix_major = d->matrix_major;
            isym->image_format = d->layout_image_format;
            isym->offset = UINT32_MAX;
            isym->binding = (d->layout_binding >= 0)
                                ? (uint32_t)d->layout_binding
                                : UINT32_MAX;
            /* GLSL 4.60 §4.4.2.3: an atomic_uint takes its buffer offset
             * from layout(offset=N) or the per-binding default, which then
             * advances by the counter size (4 bytes). */
            {
                const MGLIRType *at = t;
                while (at && at->kind == MGLIR_TYPE_ARRAY)
                    at = at->elem_type;
                if (at && at->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
                    uint32_t bind = isym->binding != UINT32_MAX
                                        ? isym->binding : 0u;
                    if (d->layout_offset >= 0) {
                        isym->offset = (uint32_t)d->layout_offset;
                    } else if (bind < 128u) {
                        isym->offset = s->ac_default_offset[bind];
                    } else {
                        isym->offset = 0u;
                    }
                    uint32_t elems = 1u;
                    if (t->kind == MGLIR_TYPE_ARRAY && t->array_size > 0u)
                        elems = t->array_size;
                    uint32_t next = isym->offset + elems * 4u;
                    if (bind < 128u)
                        s->ac_default_offset[bind] = next;
                }
            }
            isym->location = (d->layout_location >= 0)
                                 ? (uint32_t)d->layout_location
                                 : UINT32_MAX;
            isym->index = (d->layout_index >= 0)
                              ? (uint32_t)d->layout_index
                              : UINT32_MAX;
            isym->component = (d->layout_component > 0)
                                  ? (uint32_t)d->layout_component
                                  : 0u;
            isym->stream = d->layout_stream;
            {
                int32_t xfb_off = d->layout_xfb_offset;
                if (xfb_off < 0 && d->layout_xfb_offset_auto &&
                    s->comma_next_xfb_off >= 0) {
                    uint32_t xsz = 0u, xal = 4u;
                    sema_xfb_type_size_align(t, &xsz, &xal);
                    xfb_off = (int32_t)((((uint32_t)s->comma_next_xfb_off + xal - 1u) / xal) * xal);
                }
                if (xfb_off >= 0) {
                    uint32_t xsz = 0u, xal = 4u;
                    sema_xfb_type_size_align(t, &xsz, &xal);
                    int32_t xb = d->layout_xfb_buffer >= 0
                        ? d->layout_xfb_buffer
                        : 0;
                    int32_t xs = d->layout_xfb_stride >= 0
                        ? d->layout_xfb_stride
                        : (s->tu && xb >= 0 && xb < 4
                               ? s->tu->default_xfb_stride[xb]
                               : -1);
                    isym->xfb_buffer = xb;
                    isym->xfb_offset = xfb_off;
                    isym->xfb_stride = xs;
                    s->comma_next_xfb_off = xfb_off + (int32_t)xsz;
                } else {
                    isym->xfb_buffer = -1;
                    isym->xfb_offset = -1;
                    isym->xfb_stride = -1;
                }
            }
            /* Interface blocks (`uniform Block { ... }`) vs struct
             * uniforms (`struct S{...}; uniform S s` or the inline
             * `uniform struct S {...} s`) — only the former become Metal
             * UBO arguments.  An inline struct definition also carries
             * struct_members, so is_block is what tells them apart. */
            if (d->is_block && d->struct_members &&
                d->struct_member_count > 0 &&
                (d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER))) {
                isym->is_interface_block = 1;
            } else if (d->is_block &&
                       (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT))) {
                isym->is_io_block = 1;
            }
            /* layout block: compute offsets on the block type */
            if (d->struct_members && d->struct_member_count > 0) {
                layout_block(s, d, t);
            } else if ((d->qualifiers &
                        (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER)) &&
                       !(d->qualifiers &
                         (MGL_AST_Q_IN | MGL_AST_Q_OUT))) {
                /* Named struct uniforms (`struct S {...}; uniform S s;`)
                 * are not interface-block decls, but Metal loads and
                 * glUniform member writes still need std140 offsets. */
                MGLIRType *gate = t;
                while (gate && gate->kind == MGLIR_TYPE_ARRAY &&
                       gate->elem_type)
                    gate = gate->elem_type;
                if (gate && gate->kind == MGLIR_TYPE_STRUCT &&
                    gate->member_count > 0 && !t->layout_valid) {
                    layout_block(s, d, t);
                }
            }
            s->module->symbols = (MGLIRSymbol **)realloc(
                s->module->symbols,
                (s->module->symbol_count + 1) * sizeof(MGLIRSymbol *));
            if (s->module->symbols) {
                s->module->symbols[s->module->symbol_count++] = isym;
                /* ownership of `t` moved to the module; sym borrows it so the
                 * type stays resolvable inside function bodies */
                sym->type_owned = 0;
                sym->ir = isym;
            } else {
                free(isym->name);
                free(isym);
                mglIRTypeDestroy(t);
                sym->type_owned = 0;
            }
        }
        /* GS named interface-block instances flatten exactly like
         * anonymous blocks: the backend and reflector consume per-member
         * varying symbols (each with its own location), while the
         * struct-typed instance symbol itself is skipped there.  The
         * shader body keeps addressing members through
         * `instance[k].field`. */
        int is_interface_block =
            d->struct_members && d->struct_member_count > 0 &&
            (d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) &&
            !(d->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER));
        int flatten_iface =
            is_interface_block &&
            (s->stage == MGL_STAGE_GEOMETRY ||
             s->stage == MGL_STAGE_TESS_CONTROL ||
             s->stage == MGL_STAGE_TESS_EVALUATION ||
             s->stage == MGL_STAGE_FRAGMENT ||
             (s->stage == MGL_STAGE_VERTEX &&
              (d->qualifiers & MGL_AST_Q_OUT)));
        /* GL 4.6 §11.1.3.9: a geometry shader input interface-block
         * instance must be declared arrayed; a bare instance leaves
         * per-vertex member reads ambiguous. */
        if (is_interface_block && (d->qualifiers & MGL_AST_Q_IN) &&
            s->stage == MGL_STAGE_GEOMETRY && global && d->array_count == 0) {
            sema_error(s, d->line,
                       "geometry shader input interface block instance '%s' "
                       "must be declared as an array",
                       var_name);
        }
        if ((is_anon_block || flatten_iface) && global) {
            MGLIRType *bt = t;
            if (bt->kind == MGLIR_TYPE_ARRAY && bt->elem_type) {
                /* An instance array (`} vertex[1];`) wraps the block type;
                 * every element shares the same per-member varyings, the
                 * record index selects the input vertex at read time. */
                bt = bt->elem_type;
            }
            if (bt->kind != MGLIR_TYPE_STRUCT) {
                return;
            }
            int64_t next_loc = d->layout_location;
            int32_t block_next_xfb_off =
                (d->qualifiers & MGL_AST_Q_OUT) ? d->layout_xfb_offset : -1;
            for (uint32_t m = 0; m < bt->member_count; m++) {
                MGLIRSymbol *ms = (MGLIRSymbol *)calloc(1, sizeof(*ms));
                if (!ms) break;
                ms->name = strdup(bt->member_names[m]);
                ms->type = ir_type_clone(bt->members[m]);
                /* `ir_type_clone` deliberately clears derived layout caches
                 * so a type can be reused under another packing standard.
                 * Flattened interface members are standalone AIR symbols,
                 * however, and their address generation consumes the member
                 * layout directly.  Recompute it under the owning block's
                 * standard before publishing the symbol. */
                if (ms->type) {
                    uint32_t member_size = 0;
                    if (mglIRComputeLayout(ms->type,
                                           layout_standard_for_decl(s, d),
                                           &member_size) != 0) {
                        mglIRTypeDestroy(ms->type);
                        ms->type = NULL;
                    }
                }
                if (!ms->type) {
                    sema_error(s, d->line,
                               "failed to compute layout for interface block member '%s'",
                               bt->member_names[m] ? bt->member_names[m] : "?");
                    free(ms->name);
                    free(ms);
                    break;
                }
                /* Anonymous blocks put members in the global namespace.
                 * Named instances keep members under instance.field — do
                 * not insert them into the global symbol table, or a later
                 * freestanding in/out of the same name is a false
                 * redeclaration (CTS data_pass_through). */
                const MGLDecl *mdecl = nth_expanded_member(
                    d->struct_members, d->struct_member_count, m);
                const uint32_t mqual_mask =
                    MGL_AST_Q_READONLY | MGL_AST_Q_WRITEONLY |
                    MGL_AST_Q_FLAT | MGL_AST_Q_NOPERSPECTIVE |
                    MGL_AST_Q_SMOOTH | MGL_AST_Q_CENTROID |
                    MGL_AST_Q_SAMPLE | MGL_AST_Q_PATCH;
                if (is_anon_block) {
                    Sym *msym = sym_new(bt->member_names[m]);
                    if (msym) {
                        msym->kind = SYM_VARIABLE;
                        msym->type = ms->type;
                        msym->type_owned = 0;
                        msym->qualifiers = d->qualifiers;
                        msym->anon_block_member = 1;
                        msym->owner_ir = isym;
                        if (mdecl) {
                            msym->qualifiers |= mdecl->qualifiers & mqual_mask;
                        }
                        symtab_insert(tab, msym);
                    }
                }
                ms->qualifiers = d->qualifiers;
                if (mdecl) {
                    ms->qualifiers |= mdecl->qualifiers & mqual_mask;
                }
                ms->layout = d->layout;
                ms->binding = isym->binding;
                if (mdecl && mdecl->layout_location >= 0) {
                    ms->location = (uint32_t)mdecl->layout_location;
                    next_loc = mdecl->layout_location;
                } else if (next_loc >= 0) {
                    ms->location = (uint32_t)next_loc;
                } else {
                    ms->location = UINT32_MAX;
                }
                ms->component = (mdecl && mdecl->layout_component > 0)
                                    ? (uint32_t)mdecl->layout_component
                                    : 0u;
                if (next_loc >= 0) {
                    next_loc += (int64_t)iface_member_location_slots(ms->type);
                }
                ms->index = UINT32_MAX;
                ms->stream = (mdecl && mdecl->layout_stream >= 0)
                                 ? mdecl->layout_stream
                                 : d->layout_stream;
                {
                    uint32_t msz = 0u, mal = 4u;
                    sema_xfb_type_size_align(ms->type, &msz, &mal);
                    int32_t m_xfb_off = -1;
                    if (mdecl && mdecl->layout_xfb_offset >= 0) {
                        m_xfb_off = mdecl->layout_xfb_offset;
                    } else if (block_next_xfb_off >= 0) {
                        m_xfb_off = (int32_t)((((uint32_t)block_next_xfb_off + mal - 1u) / mal) * mal);
                    }
                    if (m_xfb_off >= 0) {
                        int32_t xb = (mdecl && mdecl->layout_xfb_buffer >= 0)
                            ? mdecl->layout_xfb_buffer
                            : (d->layout_xfb_buffer >= 0
                                   ? d->layout_xfb_buffer
                                   : 0);
                        int32_t xs = (mdecl && mdecl->layout_xfb_stride >= 0)
                            ? mdecl->layout_xfb_stride
                            : (d->layout_xfb_stride >= 0
                                   ? d->layout_xfb_stride
                                   : (s->tu && xb >= 0 && xb < 4
                                          ? s->tu->default_xfb_stride[xb]
                                          : -1));
                        ms->xfb_buffer = xb;
                        ms->xfb_offset = m_xfb_off;
                        ms->xfb_stride = xs;
                        block_next_xfb_off = m_xfb_off + (int32_t)msz;
                    } else {
                        ms->xfb_buffer = -1;
                        ms->xfb_offset = -1;
                        ms->xfb_stride = -1;
                    }
                }
                ms->offset = bt->member_offsets ? bt->member_offsets[m]
                                                : UINT32_MAX;
                ms->block_name = strdup(var_name);
                ms->block_member_index = m;
                ms->is_anon_block_member = is_anon_block ? 1 : 0;
                s->module->symbols = (MGLIRSymbol **)realloc(
                    s->module->symbols,
                    (s->module->symbol_count + 1) * sizeof(MGLIRSymbol *));
                if (s->module->symbols) {
                    s->module->symbols[s->module->symbol_count++] = ms;
                } else {
                    free(ms->name);
                    free(ms->block_name);
                    mglIRTypeDestroy(ms->type);
                    free(ms);
                }
            }
        }
    }
}

static int is_invariant_builtin_output(int stage, const char *name)
{
    if (!name) return 0;
    if (stage == MGL_STAGE_FRAGMENT) {
        static const char *const kFragBuiltins[] = {
            "gl_FragDepth", "gl_FragColor", "gl_FragData",
        };
        for (size_t i = 0; i < sizeof(kFragBuiltins) / sizeof(kFragBuiltins[0]); i++) {
            if (strcmp(name, kFragBuiltins[i]) == 0) return 1;
        }
        return 0;
    }
    if (stage == MGL_STAGE_COMPUTE) {
        return 0;
    }
    /* Vertex / Geometry / Tessellation control & evaluation outputs */
    if (strcmp(name, "gl_Position") == 0 ||
        strcmp(name, "gl_PointSize") == 0 ||
        strcmp(name, "gl_ClipDistance") == 0 ||
        strcmp(name, "gl_CullDistance") == 0 ||
        strcmp(name, "gl_BackColor") == 0 ||
        strcmp(name, "gl_FrontColor") == 0 ||
        strcmp(name, "gl_BackSecondaryColor") == 0 ||
        strcmp(name, "gl_FrontSecondaryColor") == 0 ||
        strcmp(name, "gl_TexCoord") == 0 ||
        strcmp(name, "gl_FogFragCoord") == 0) {
        return 1;
    }
    if (stage == MGL_STAGE_GEOMETRY &&
        (strcmp(name, "gl_Layer") == 0 ||
         strcmp(name, "gl_ViewportIndex") == 0)) {
        return 1;
    }
    if (stage == MGL_STAGE_TESS_CONTROL &&
        (strcmp(name, "gl_TessLevelOuter") == 0 ||
         strcmp(name, "gl_TessLevelInner") == 0)) {
        return 1;
    }
    return 0;
}

static void analyze_invariant_redecl(Sema *s, SymTab *tab, const MGLDecl *d,
                                     int global)
{
    if (!global) {
        sema_error(s, d->line,
                   "invariant re-qualification is only allowed at global scope");
        return;
    }
    if (!d->name) {
        return;
    }
    if (is_invariant_builtin_output(s->stage, d->name)) {
        return;
    }
    Sym *sym = symtab_lookup(tab, d->name);
    if (!sym || sym->kind != SYM_VARIABLE) {
        sema_error(s, d->line,
                   "invariant re-qualification of undeclared variable '%s'",
                   d->name);
        return;
    }
    if (!(sym->qualifiers & MGL_AST_Q_OUT)) {
        sema_error(s, d->line,
                   "invariant qualifier can only be applied to output variables ('%s')",
                   d->name);
        return;
    }
    sym->qualifiers |= MGL_AST_Q_INVARIANT;
    if (sym->ir) {
        sym->ir->qualifiers |= MGL_AST_Q_INVARIANT;
    }
}

static void analyze_decl(Sema *s, SymTab *tab, const MGLDecl *d, int global)
{
    if (!d) {
        return;
    }
    if (d->body || d->params || d->return_type) {
        analyze_function(s, tab, d);
        return;
    }
    /* Comma-separated declarators (`uniform int a, b;`): every node is a
     * distinct symbol sharing the first node's type spec. */
    int32_t saved_comma_xfb = s->comma_next_xfb_off;
    s->comma_next_xfb_off = -1;
    for (const MGLDecl *cur = d; cur; cur = cur->next_declarator) {
        if (!cur->type && (cur->qualifiers & MGL_AST_Q_INVARIANT) &&
            cur->name) {
            analyze_invariant_redecl(s, tab, cur, global);
            continue;
        }
        analyze_variable(s, tab, cur, global);
    }
    s->comma_next_xfb_off = saved_comma_xfb;
}

/* ------------------------------------------------------------------ */
/* Statements                                                          */
/* ------------------------------------------------------------------ */

static void analyze_stmt(Sema *s, SymTab *tab, const MGLStmt *st)
{
    if (!st) {
        return;
    }
    switch (st->kind) {
    case MGL_STMT_COMPOUND: {
        symtab_push(tab);
        for (uint32_t i = 0; i < st->u.compound.count; i++) {
            analyze_stmt(s, tab, st->u.compound.stmts[i]);
        }
        symtab_pop(tab);
        break;
    }
    case MGL_STMT_EXPR:
        check_expr(s, tab, st->u.expr.expr);
        break;
    case MGL_STMT_DECL:
        analyze_decl(s, tab, st->u.decl.decl, 0);
        break;
    case MGL_STMT_IF: {
        MGLIRType *ct = check_expr(s, tab, st->u.ifs.cond);
        if (ct && (ct->kind != MGLIR_TYPE_SCALAR ||
                   ct->scalar != MGLIR_SCALAR_BOOL)) {
            sema_error(s, st->line, "if condition must be a scalar bool");
        }
        analyze_stmt(s, tab, st->u.ifs.then);
        if (st->u.ifs.else_) {
            analyze_stmt(s, tab, st->u.ifs.else_);
        }
        break;
    }
    case MGL_STMT_FOR: {
        symtab_push(tab);
        if (st->u.loop.init) {
            analyze_stmt(s, tab, st->u.loop.init);
        }
        if (st->u.loop.cond) {
            check_expr(s, tab, st->u.loop.cond);
        }
        if (st->u.loop.incr) {
            check_expr(s, tab, st->u.loop.incr);
        }
        if (st->u.loop.body) {
            analyze_stmt(s, tab, st->u.loop.body);
        }
        symtab_pop(tab);
        break;
    }
    case MGL_STMT_WHILE: {
        MGLIRType *ct = check_expr(s, tab, st->u.whilex.cond);
        if (ct && (ct->kind != MGLIR_TYPE_SCALAR ||
                   ct->scalar != MGLIR_SCALAR_BOOL)) {
            sema_error(s, st->line, "while condition must be a scalar bool");
        }
        analyze_stmt(s, tab, st->u.whilex.body);
        break;
    }
    case MGL_STMT_DO_WHILE: {
        analyze_stmt(s, tab, st->u.whilex.body);
        MGLIRType *ct = check_expr(s, tab, st->u.whilex.cond);
        if (ct && (ct->kind != MGLIR_TYPE_SCALAR ||
                   ct->scalar != MGLIR_SCALAR_BOOL)) {
            sema_error(s, st->line,
                       "do-while condition must be a scalar bool");
        }
        break;
    }
    case MGL_STMT_SWITCH:
        check_expr(s, tab, st->u.switchx.cond);
        analyze_stmt(s, tab, st->u.switchx.body);
        break;
    case MGL_STMT_CASE:
        check_expr(s, tab, st->u.casex.value);
        break;
    case MGL_STMT_DEFAULT:
    case MGL_STMT_BREAK:
    case MGL_STMT_CONTINUE:
    case MGL_STMT_DISCARD:
        break;
    case MGL_STMT_RETURN:
        if (st->u.ret.value) {
            MGLIRType *rt = check_expr(s, tab, st->u.ret.value);
            /* GLSL 4.60 §6.1.1: return expression must convert to the
             * function's return type (rejects uint→int etc.). */
            if (rt && s->cur_ret_type &&
                !check_assign_op(s->cur_ret_type, rt)) {
                char ta[64], tb[64];
                sema_error(s, st->line,
                           "cannot convert return value from %s to %s",
                           ir_type_str(rt, ta, sizeof(ta)),
                           ir_type_str(s->cur_ret_type, tb, sizeof(tb)));
            }
        }
        break;
    default:
        break;
    }
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* Uniform-sampler reachability                                        */
/* ------------------------------------------------------------------ */

/* Identifier set (open addressing; the table doubles at half load). */
typedef struct UseNameSet {
    const char **slots;
    uint32_t cap;   /* power of two, or 0 */
    uint32_t count;
} UseNameSet;

static uint32_t use_name_hash(const char *n)
{
    uint32_t h = 2166136261u;
    for (; *n; n++) {
        h = (h ^ (uint8_t)*n) * 16777619u;
    }
    return h;
}

static int use_set_has(const UseNameSet *set, const char *name)
{
    if (!set->cap) {
        return 0;
    }
    for (uint32_t i = use_name_hash(name) & (set->cap - 1u);; 
         i = (i + 1u) & (set->cap - 1u)) {
        if (!set->slots[i]) {
            return 0;
        }
        if (strcmp(set->slots[i], name) == 0) {
            return 1;
        }
    }
}

/* Returns 1 when added, 0 when already present, -1 on out of memory.  The
 * set borrows `name` from the AST, which outlives the pass. */
static int use_set_add(UseNameSet *set, const char *name)
{
    if (use_set_has(set, name)) {
        return 0;
    }
    if ((set->count + 1u) * 2u > set->cap) {
        uint32_t ncap = set->cap ? set->cap * 2u : 64u;
        const char **ns = (const char **)calloc(ncap, sizeof(*ns));
        if (!ns) {
            return -1;
        }
        for (uint32_t i = 0; i < set->cap; i++) {
            if (!set->slots[i]) {
                continue;
            }
            uint32_t j = use_name_hash(set->slots[i]) & (ncap - 1u);
            while (ns[j]) {
                j = (j + 1u) & (ncap - 1u);
            }
            ns[j] = set->slots[i];
        }
        free(set->slots);
        set->slots = ns;
        set->cap = ncap;
    }
    uint32_t i = use_name_hash(name) & (set->cap - 1u);
    while (set->slots[i]) {
        i = (i + 1u) & (set->cap - 1u);
    }
    set->slots[i] = name;
    set->count++;
    return 1;
}

typedef struct UseWalk {
    const MGLTranslationUnit *tu;
    UseNameSet refs;         /* every identifier read or written */
    UseNameSet sampled_refs; /* identifiers used outside samplerless builtins */
    UseNameSet called;       /* user-function names already queued */
    const MGLDecl **work;
    uint32_t work_count, work_cap;
    int oom;
} UseWalk;

static void use_queue_function(UseWalk *w, const MGLDecl *fn)
{
    if (w->work_count == w->work_cap) {
        uint32_t ncap = w->work_cap ? w->work_cap * 2u : 32u;
        const MGLDecl **nw =
            (const MGLDecl **)realloc((void *)w->work, ncap * sizeof(*nw));
        if (!nw) {
            w->oom = 1;
            return;
        }
        w->work = nw;
        w->work_cap = ncap;
    }
    w->work[w->work_count++] = fn;
}

/* Queue every definition of the function `name` (all overloads). */
static void use_queue_callee(UseWalk *w, const char *name)
{
    int added = use_set_add(&w->called, name);
    if (added < 0) {
        w->oom = 1;
        return;
    }
    if (added == 0) {
        return;
    }
    for (uint32_t i = 0; i < w->tu->decl_count; i++) {
        const MGLDecl *d = w->tu->decls[i];
        if (d && d->body && d->name && strcmp(d->name, name) == 0) {
            use_queue_function(w, d);
        }
    }
}

static int is_samplerless_tex_builtin(const char *name)
{
    if (!name) return 0;
    return strcmp(name, "texelFetch") == 0 ||
           strcmp(name, "texelFetchOffset") == 0 ||
           strcmp(name, "textureSize") == 0 ||
           strcmp(name, "textureSamples") == 0 ||
           strcmp(name, "textureQueryLevels") == 0;
}

static void use_walk_expr_ex(UseWalk *w, const MGLExpr *e, int samplerless_arg)
{
    if (!e || w->oom) {
        return;
    }
    switch (e->kind) {
    case MGL_EXPR_VAR_REF:
        if (e->u.var_ref.name) {
            if (use_set_add(&w->refs, e->u.var_ref.name) < 0) {
                w->oom = 1;
            }
            if (!samplerless_arg &&
                use_set_add(&w->sampled_refs, e->u.var_ref.name) < 0) {
                w->oom = 1;
            }
        }
        break;
    case MGL_EXPR_MEMBER:
        use_walk_expr_ex(w, e->u.member.object, samplerless_arg);
        break;
    case MGL_EXPR_INDEX:
        use_walk_expr_ex(w, e->u.index.object, samplerless_arg);
        use_walk_expr_ex(w, e->u.index.index, 0);
        break;
    case MGL_EXPR_CALL: {
        int sless = e->u.call.name && is_samplerless_tex_builtin(e->u.call.name);
        if (e->u.call.name) {
            use_queue_callee(w, e->u.call.name);
        }
        for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
            use_walk_expr_ex(w, e->u.call.args[i], (sless && i == 0u) ? 1 : 0);
        }
        break;
    }
    case MGL_EXPR_UNARY:
        use_walk_expr_ex(w, e->u.unary.operand, 0);
        break;
    case MGL_EXPR_BINARY:
        while (e && e->kind == MGL_EXPR_BINARY) {
            use_walk_expr_ex(w, e->u.binary.rhs, 0);
            e = e->u.binary.lhs;
        }
        use_walk_expr_ex(w, e, 0);
        break;
    case MGL_EXPR_ASSIGN:
        use_walk_expr_ex(w, e->u.assign.lhs, 0);
        use_walk_expr_ex(w, e->u.assign.rhs, 0);
        break;
    case MGL_EXPR_TERNARY:
        use_walk_expr_ex(w, e->u.ternary.cond, 0);
        use_walk_expr_ex(w, e->u.ternary.then, 0);
        use_walk_expr_ex(w, e->u.ternary.else_, 0);
        break;
    case MGL_EXPR_INIT_LIST:
        for (uint32_t i = 0; i < e->u.init_list.arg_count; i++) {
            use_walk_expr_ex(w, e->u.init_list.args[i], 0);
        }
        break;
    case MGL_EXPR_LITERAL:
        break;
    default:
        /* An expression kind this walker does not know cannot be proven free
         * of sampler reads. */
        w->oom = 1;
        break;
    }
}

static void use_walk_expr(UseWalk *w, const MGLExpr *e)
{
    use_walk_expr_ex(w, e, 0);
}

static void use_walk_stmt(UseWalk *w, const MGLStmt *st)
{
    if (!st || w->oom) {
        return;
    }
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++) {
            use_walk_stmt(w, st->u.compound.stmts[i]);
        }
        break;
    case MGL_STMT_EXPR:
        use_walk_expr(w, st->u.expr.expr);
        break;
    case MGL_STMT_DECL:
        for (const MGLDecl *d = st->u.decl.decl; d; d = d->next_declarator) {
            use_walk_expr(w, d->init);
        }
        break;
    case MGL_STMT_IF:
        use_walk_expr(w, st->u.ifs.cond);
        use_walk_stmt(w, st->u.ifs.then);
        use_walk_stmt(w, st->u.ifs.else_);
        break;
    case MGL_STMT_FOR:
        use_walk_stmt(w, st->u.loop.init);
        use_walk_expr(w, st->u.loop.cond);
        use_walk_expr(w, st->u.loop.incr);
        use_walk_stmt(w, st->u.loop.body);
        break;
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        use_walk_expr(w, st->u.whilex.cond);
        use_walk_stmt(w, st->u.whilex.body);
        break;
    case MGL_STMT_SWITCH:
        use_walk_expr(w, st->u.switchx.cond);
        use_walk_stmt(w, st->u.switchx.body);
        break;
    case MGL_STMT_CASE:
        use_walk_expr(w, st->u.casex.value);
        break;
    case MGL_STMT_RETURN:
        use_walk_expr(w, st->u.ret.value);
        break;
    case MGL_STMT_DEFAULT:
    case MGL_STMT_BREAK:
    case MGL_STMT_CONTINUE:
    case MGL_STMT_DISCARD:
        break;
    default:
        w->oom = 1;
        break;
    }
}

static int ir_type_is_sampler_or_array_of(const MGLIRType *t)
{
    while (t && t->kind == MGLIR_TYPE_ARRAY) {
        t = t->elem_type;
    }
    return t && t->kind == MGLIR_TYPE_SAMPLER;
}

/* Flag the uniform samplers that nothing reachable from main() reads.  GL
 * leaves such a uniform inactive (glGetUniformLocation == -1, absent from the
 * active-uniform list), and a Metal function has only 16 sampler slots, so a
 * shader that declares every sampler of a shared header but uses a few must
 * not claim a slot per declaration.  Anything the walk cannot prove (no
 * main(), an unknown node kind, out of memory) leaves every flag at 0. */
static void sema_mark_unreferenced_samplers(const MGLTranslationUnit *tu,
                                            MGLIRModule *module)
{
    const MGLDecl *main_fn = NULL;
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        const MGLDecl *d = tu->decls[i];
        if (d && d->body && d->name && strcmp(d->name, "main") == 0) {
            main_fn = d;
            break;
        }
    }
    if (!main_fn) {
        return;
    }

    UseWalk w;
    memset(&w, 0, sizeof(w));
    w.tu = tu;
    /* Global initializers run before main(). */
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        for (const MGLDecl *d = tu->decls[i]; d; d = d->next_declarator) {
            if (!d->body) {
                use_walk_expr(&w, d->init);
            }
        }
    }
    use_queue_function(&w, main_fn);
    /* Subroutine implementations are reached through a subroutine uniform
     * call (`C[0]()`), which the static call graph cannot see: the callee is
     * chosen at run time.  Seed every implementation so samplers used only
     * inside one stay live (otherwise the sampler loses its Metal slot and
     * texelFetch is rejected with "must be a sampler variable"). */
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        const MGLDecl *d = tu->decls[i];
        if (!d || !d->body || !d->name) continue;
        if (d->qualifiers & MGL_AST_Q_SUBROUTINE_IMPL) {
            use_queue_function(&w, d);
            use_set_add(&w.called, d->name);
        }
    }
    while (w.work_count > 0 && !w.oom) {
        const MGLDecl *fn = w.work[--w.work_count];
        use_walk_stmt(&w, fn->body);
    }

    if (!w.oom) {
        for (uint32_t i = 0; i < module->symbol_count; i++) {
            MGLIRSymbol *sym = module->symbols[i];
            if (!sym || sym->is_function || !sym->name ||
                !(sym->qualifiers & MGL_AST_Q_UNIFORM) ||
                !ir_type_is_sampler_or_array_of(sym->type)) {
                continue;
            }
            if (!use_set_has(&w.refs, sym->name)) {
                sym->unreferenced_sampler = 1;
            } else if (!use_set_has(&w.sampled_refs, sym->name)) {
                sym->no_sampler_state = 1;
            }
        }
    }
    free(w.refs.slots);
    free(w.sampled_refs.slots);
    free(w.called.slots);
    free((void *)w.work);
}

static void emit_builtin_state_uniform(Sema *s, Sym *sym)
{
    if (!s || !s->module || !sym || sym->ir || !sym->name || !sym->type) {
        return;
    }
    MGLIRSymbol *isym = (MGLIRSymbol *)calloc(1, sizeof(*isym));
    if (!isym) {
        return;
    }
    isym->name = strdup(sym->name);
    isym->type = ir_type_clone(sym->type);
    if (!isym->name || !isym->type) {
        free(isym->name);
        if (isym->type) mglIRTypeDestroy(isym->type);
        free(isym);
        return;
    }
    isym->qualifiers = MGL_AST_Q_UNIFORM;
    isym->binding = UINT32_MAX;
    isym->location = UINT32_MAX;
    isym->index = UINT32_MAX;
    isym->stream = -1;
    isym->xfb_buffer = -1;
    isym->xfb_offset = -1;
    isym->xfb_stride = -1;
    isym->statically_used = 1;
    if (isym->type->kind == MGLIR_TYPE_STRUCT) {
        MGLDecl dummy;
        memset(&dummy, 0, sizeof(dummy));
        dummy.qualifiers = MGL_AST_Q_UNIFORM;
        dummy.layout = MGL_AST_LAYOUT_STD140;
        layout_block(s, &dummy, isym->type);
    }
    MGLIRSymbol **ns = (MGLIRSymbol **)realloc(
        s->module->symbols,
        (s->module->symbol_count + 1u) * sizeof(MGLIRSymbol *));
    if (!ns) {
        free(isym->name);
        mglIRTypeDestroy(isym->type);
        free(isym);
        return;
    }
    s->module->symbols = ns;
    s->module->symbols[s->module->symbol_count++] = isym;
    sym->ir = isym;
}

int mglGLSLSemanticCheck(const MGLTranslationUnit *tu, int stage,
                         MGLIRModule *module,
                         MGLSemaError **errors, uint32_t *error_count)
{
    if (!tu || !module) {
        return -1;
    }
    memset(module, 0, sizeof(*module));
    module->subroutine_types = tu->subroutine_types;
    module->subroutine_type_count = tu->subroutine_type_count;

    Sema s;
    memset(&s, 0, sizeof(s));
    s.tu = tu;
    s.stage = stage;
    s.module = module;

    SymTab tab;
    memset(&tab, 0, sizeof(tab));
    if (symtab_push(&tab) != 0) {
        mglGLSLSemanticCheckDestroy(s.errors, s.error_count);
        return -1;
    }

    /* struct declarations first (they may be referenced by later decls).
     * Only named type definitions (`struct S { … };`); anonymous inline
     * types (`out struct { … } name;`) resolve via type->struct_def. */
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        MGLDecl *d = tu->decls[i];
        if (d->type && d->type->base == MGL_AST_TYPE_STRUCT &&
            d->type->name && d->struct_members &&
            d->struct_member_count > 0 &&
            /* in/out interface blocks may reuse a block name with different
             * members; do not publish them as a shared SYM_STRUCT. */
            !(d->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT))) {
            /* register struct name */
            Sym *sym = sym_new(d->type->name ? d->type->name : d->name);
            if (sym) {
                sym->kind = SYM_STRUCT;
                /* build IR struct type */
                uint32_t n = count_expanded_members(d->struct_members,
                                                    d->struct_member_count);
                MGLIRType **members = (MGLIRType **)calloc(n, sizeof(MGLIRType *));
                const char **names = (const char **)calloc(n, sizeof(char *));
                if (members && names) {
                    int ok = 1;
                    for (uint32_t j = 0; j < n; j++) {
                        const MGLDecl *m = nth_expanded_member(
                            d->struct_members, d->struct_member_count, j);
                        if (!m) {
                            ok = 0;
                            break;
                        }
                        /* Block-level layout(row_major) is the default for
                         * matrix members (GLSL 4.60 §4.4.5); an explicit
                         * member layout overrides via resolve_decl_type_major.
                         * `layout(std430, row_major) buffer;` also supplies
                         * the default via the translation unit. */
                        uint32_t block_major = d->matrix_major;
                        if (block_major == MGL_AST_MATRIX_DEFAULT && s.tu) {
                            if (d->qualifiers & MGL_AST_Q_BUFFER)
                                block_major =
                                    s.tu->default_buffer_matrix_major;
                            else if (d->qualifiers & MGL_AST_Q_UNIFORM)
                                block_major =
                                    s.tu->default_uniform_matrix_major;
                        }
                        members[j] = resolve_decl_type_major(
                            &s, &tab, m, block_major);
                        names[j] = m->name;
                        if (!members[j]) {
                            ok = 0;
                            break;
                        }
                    }
                    if (ok) {
                        MGLIRType *st = mglIRTypeStruct(
                            members, names, n,
                            d->type->name ? d->type->name : d->name);
                        if (st) {
                            sym->type = st;
                            sym->type_owned = 1;
                            symtab_insert(&tab, sym);
                        } else {
                            free(sym->name);
                            free(sym);
                            sym = NULL;
                        }
                    } else {
                        for (uint32_t j = 0; j < n; j++) {
                            if (members[j]) {
                                mglIRTypeDestroy(members[j]);
                            }
                        }
                        free(sym->name);
                        free(sym);
                        sym = NULL;
                    }
                    free(members);
                    free(names);
                } else {
                    free(members);
                    free(names);
                    free(sym->name);
                    free(sym);
                    sym = NULL;
                }
            }
        }
    }

    /* Seed GLSL §7.4 built-in state uniform types and lazy symbols.
     * `sym->ir` stays NULL until referenced, so shaders that do not touch
     * these built-ins emit zero extra symbols into MGLIRModule. */
    {
        Sym *dr_struct = symtab_lookup(&tab, "gl_DepthRangeParameters");
        if (!dr_struct) {
            MGLIRType *dr_t = depth_range_params_type();
            if (dr_t) {
                dr_struct = sym_new("gl_DepthRangeParameters");
                if (dr_struct) {
                    dr_struct->kind = SYM_STRUCT;
                    dr_struct->type = dr_t;
                    dr_struct->type_owned = 1;
                    symtab_insert(&tab, dr_struct);
                } else {
                    mglIRTypeDestroy(dr_t);
                }
            }
        }
        Sym *pt_struct = symtab_lookup(&tab, "gl_PointParameters");
        if (!pt_struct) {
            MGLIRType *pt_t = point_params_type();
            if (pt_t) {
                pt_struct = sym_new("gl_PointParameters");
                if (pt_struct) {
                    pt_struct->kind = SYM_STRUCT;
                    pt_struct->type = pt_t;
                    pt_struct->type_owned = 1;
                    symtab_insert(&tab, pt_struct);
                } else {
                    mglIRTypeDestroy(pt_t);
                }
            }
        }
        if (dr_struct && dr_struct->type && !symtab_lookup(&tab, "gl_DepthRange")) {
            MGLIRType *vt = ir_type_clone(dr_struct->type);
            if (vt) {
                Sym *vs = sym_new("gl_DepthRange");
                if (vs) {
                    vs->kind = SYM_VARIABLE;
                    vs->qualifiers = MGL_AST_Q_UNIFORM;
                    vs->type = vt;
                    vs->type_owned = 1;
                    vs->builtin_state_kind = 1u;
                    symtab_insert(&tab, vs);
                } else {
                    mglIRTypeDestroy(vt);
                }
            }
        }
        if (pt_struct && pt_struct->type && !symtab_lookup(&tab, "gl_Point")) {
            MGLIRType *vt = ir_type_clone(pt_struct->type);
            if (vt) {
                Sym *vs = sym_new("gl_Point");
                if (vs) {
                    vs->kind = SYM_VARIABLE;
                    vs->qualifiers = MGL_AST_Q_UNIFORM;
                    vs->type = vt;
                    vs->type_owned = 1;
                    vs->builtin_state_kind = 2u;
                    symtab_insert(&tab, vs);
                } else {
                    mglIRTypeDestroy(vt);
                }
            }
        }
        if (!symtab_lookup(&tab, "gl_ClipPlane")) {
            MGLIRType *vt = mglIRTypeArray(
                mglIRTypeVector(MGLIR_SCALAR_FLOAT, 4), 8);
            if (vt) {
                Sym *vs = sym_new("gl_ClipPlane");
                if (vs) {
                    vs->kind = SYM_VARIABLE;
                    vs->qualifiers = MGL_AST_Q_UNIFORM;
                    vs->type = vt;
                    vs->type_owned = 1;
                    vs->builtin_state_kind = 3u;
                    symtab_insert(&tab, vs);
                } else {
                    mglIRTypeDestroy(vt);
                }
            }
        }
    }

    for (uint32_t i = 0; i < tu->decl_count; i++) {
        analyze_decl(&s, &tab, tu->decls[i], 1);
    }

    /* GLSL 4.60 §4.4.1.4: local_size_* must fit MAX_COMPUTE_WORK_GROUP_SIZE. */
    if (stage == MGL_STAGE_COMPUTE && tu) {
        int32_t lx = tu->layout_local_size_x > 0 ? tu->layout_local_size_x : 1;
        int32_t ly = tu->layout_local_size_y > 0 ? tu->layout_local_size_y : 1;
        int32_t lz = tu->layout_local_size_z > 0 ? tu->layout_local_size_z : 1;
        if (lx > MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_X)
            sema_error(&s, 0, "layout(local_size_x = %d) exceeds the maximum %d",
                       lx, MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_X);
        if (ly > MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_Y)
            sema_error(&s, 0, "layout(local_size_y = %d) exceeds the maximum %d",
                       ly, MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_Y);
        if (lz > MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_Z)
            sema_error(&s, 0, "layout(local_size_z = %d) exceeds the maximum %d",
                       lz, MGL_SEMA_MAX_COMPUTE_WORK_GROUP_SIZE_Z);
    }

    /* GLSL 4.60 §4.4.1.3: TCS must declare layout(vertices = N) with
     * 1 ≤ N ≤ gl_MaxPatchVertices. */
    if (stage == MGL_STAGE_TESS_CONTROL) {
        if (tu->layout_vertices < 0) {
            sema_error(&s, 0,
                       "tessellation control shader must declare "
                       "layout(vertices = N)");
        } else if (tu->layout_vertices == 0 ||
                   (uint32_t)tu->layout_vertices >
                       MGL_SEMA_MAX_PATCH_VERTICES) {
            sema_error(&s, 0,
                       "layout(vertices = %d) is outside the valid range "
                       "[1, %u]",
                       tu->layout_vertices, MGL_SEMA_MAX_PATCH_VERTICES);
        }
    }

    while (s.aoa_partial_count > 0) {
        aoa_expand_partial(&s, &tab, &s.aoa_partials[0]);
    }

    /* GLSL 1.30–4.60 §7.1: vertex shader cannot statically write both
     * gl_ClipVertex and gl_ClipDistance. */
    if (stage == MGL_STAGE_VERTEX &&
        s.writes_clip_vertex && s.writes_clip_distance) {
        sema_error(&s, 0,
                   "vertex shader cannot statically write both gl_ClipVertex "
                   "and gl_ClipDistance");
    }

    if (s.error_count == 0) {
        sema_mark_unreferenced_samplers(tu, module);
    }

    if (errors) {
        *errors = s.errors;
    }
    if (error_count) {
        *error_count = s.error_count;
    }
    symtab_destroy(&tab);
    scratch_destroy(&s);
    return (int)s.error_count;
}

/* ------------------------------------------------------------------ */
/* Cross-stage interface matching (GLSL 4.60 §4.3.9.5)                 */
/* ------------------------------------------------------------------ */

static int sym_is_interface_block(const MGLIRSymbol *is)
{
    return is->is_io_block ||
           (is->type && is->type->kind == MGLIR_TYPE_STRUCT &&
            is->layout != MGL_AST_LAYOUT_DEFAULT);
}

/* The block type of an in/out block instance.  Instance arrays, including
 * the per-vertex arrays of tessellation stages, are not compared. */
static const MGLIRType *sym_block_type(const MGLIRSymbol *is)
{
    const MGLIRType *t = is->type;
    while (is->is_io_block && t && t->kind == MGLIR_TYPE_ARRAY) {
        t = t->elem_type;
    }
    return t;
}

/* Effective interpolation state for a user-defined interface variable.
 * GLSL's omitted interpolation qualifier means smooth; comparing the raw
 * bitset would reject an explicit `smooth` on one side unnecessarily. */
static uint32_t interface_qualifier_signature(const MGLIRSymbol *sym)
{
    if (!sym) {
        return 0;
    }
    uint32_t q = sym->qualifiers;
    uint32_t interpolation = q &
        (MGL_AST_Q_FLAT | MGL_AST_Q_SMOOTH | MGL_AST_Q_NOPERSPECTIVE);
    if (interpolation == 0) {
        interpolation = MGL_AST_Q_SMOOTH;
    }
    return interpolation |
           (q & (MGL_AST_Q_CENTROID | MGL_AST_Q_SAMPLE | MGL_AST_Q_PATCH));
}

/* Decode a builtin type name into a MGLTypeSpec, mirroring the parser's
 * parse_type_spec keyword decoding.  Returns 0 on success, -1 if `name`
 * is not a builtin type name (callers then fall back to struct lookup). */
static int builtin_type_spec(const MGLTranslationUnit *tu, const char *name,
                             MGLTypeSpec *ts)
{
    memset(ts, 0, sizeof(*ts));
    if (!name)
        return -1;
    size_t n = strlen(name);
    if (mglGLSLClassifyWord(tu, name, n) != MGL_GLSL_WORD_KEYWORD)
        return -1;
    ts->base = MGL_AST_TYPE_FLOAT;
    if (strcmp(name, "void") == 0) {
        ts->base = MGL_AST_TYPE_VOID;
        return 0;
    } else if (strcmp(name, "bool") == 0) {
        ts->base = MGL_AST_TYPE_BOOL;
        return 0;
    } else if (strcmp(name, "int") == 0) {
        ts->base = MGL_AST_TYPE_INT;
        return 0;
    } else if (strcmp(name, "uint") == 0) {
        ts->base = MGL_AST_TYPE_UINT;
        return 0;
    } else if (strcmp(name, "float") == 0) {
        ts->base = MGL_AST_TYPE_FLOAT;
        return 0;
    } else if (strcmp(name, "double") == 0) {
        ts->base = MGL_AST_TYPE_DOUBLE;
        return 0;
    } else if (strcmp(name, "int64_t") == 0) {
        ts->base = MGL_AST_TYPE_INT64;
        return 0;
    } else if (strcmp(name, "uint64_t") == 0) {
        ts->base = MGL_AST_TYPE_UINT64;
        return 0;
    } else if (strcmp(name, "atomic_uint") == 0) {
        ts->base = MGL_AST_TYPE_ATOMIC_UINT;
        return 0;
    }
    if (n == 5 && (name[0] == 'i' || name[0] == 'u' || name[0] == 'b' ||
                   name[0] == 'd') &&
        name[1] == 'v' && name[2] == 'e' && name[3] == 'c' &&
        name[4] >= '2' && name[4] <= '4') {
        if (name[0] == 'i') {
            ts->base = MGL_AST_TYPE_INT;
        } else if (name[0] == 'u') {
            ts->base = MGL_AST_TYPE_UINT;
        } else if (name[0] == 'b') {
            ts->base = MGL_AST_TYPE_BOOL;
        } else {
            ts->base = MGL_AST_TYPE_DOUBLE;
        }
        ts->vec_size = name[4] - '0';
        return 0;
    }
    if (n == 4 && strncmp(name, "vec", 3) == 0 &&
        name[3] >= '2' && name[3] <= '4') {
        ts->vec_size = name[3] - '0';
        return 0;
    }
    if (n == 4 && strncmp(name, "mat", 3) == 0 &&
        name[3] >= '2' && name[3] <= '4') {
        ts->mat_cols = ts->mat_rows = name[3] - '0';
        return 0;
    }
    if (n == 6 && strncmp(name, "mat", 3) == 0 &&
        name[3] >= '2' && name[3] <= '4' && name[4] == 'x' &&
        name[5] >= '2' && name[5] <= '4') {
        ts->mat_cols = name[3] - '0';
        ts->mat_rows = name[5] - '0';
        return 0;
    }
    if (n == 5 && strncmp(name, "dmat", 4) == 0 &&
        name[4] >= '2' && name[4] <= '4') {
        ts->base = MGL_AST_TYPE_DOUBLE;
        ts->mat_cols = ts->mat_rows = name[4] - '0';
        return 0;
    }
    if (n == 7 && strncmp(name, "dmat", 4) == 0 &&
        name[4] >= '2' && name[4] <= '4' && name[5] == 'x' &&
        name[6] >= '2' && name[6] <= '4') {
        ts->base = MGL_AST_TYPE_DOUBLE;
        ts->mat_cols = name[4] - '0';
        ts->mat_rows = name[6] - '0';
        return 0;
    }
    return -1;
}

static int interface_var_is_ordinary(const MGLIRSymbol *sym)
{
    return sym && !sym->is_function && sym->name && sym->type &&
           !sym_is_interface_block(sym);
}

/* GL 4.6 §7.4.1: an output and an input pair up by location when both
 * declare one.  Otherwise they pair by name; §7.4.1 only defines that when
 * neither has a location, but name pairing is kept for the mixed case so
 * such programs keep linking. */
static int interface_vars_paired(const MGLIRSymbol *out, const MGLIRSymbol *in)
{
    if (out->location != UINT32_MAX && in->location != UINT32_MAX) {
        return out->location == in->location &&
               out->component == in->component;
    }
    return strcmp(out->name, in->name) == 0;
}

const MGLSubroutineType *mglIRSubroutineTypeForUniform(
    const MGLIRModule *module, const char *name)
{
    if (!module || !name) {
        return NULL;
    }
    for (uint32_t i = 0; i < module->subroutine_type_count; i++) {
        const MGLSubroutineType *st = &module->subroutine_types[i];
        for (uint32_t k = 0; k < st->uniform_count; k++) {
            if (st->uniforms[k] && strcmp(st->uniforms[k], name) == 0) {
                return st;
            }
        }
    }
    return NULL;
}

int mglGLSLInterfaceCheck(const MGLIRModule *a, const MGLIRModule *b,
                          int tess_cp_arrays, MGLSemaError **errors,
                          uint32_t *error_count)
{
    Sema s;
    memset(&s, 0, sizeof(s));

    for (uint32_t i = 0; i < a->symbol_count; i++) {
        MGLIRSymbol *sa = a->symbols[i];
        if (!sa || sa->is_function || !sa->name || !sa->type) {
            continue;
        }
        for (uint32_t j = 0; j < b->symbol_count; j++) {
            MGLIRSymbol *sb = b->symbols[j];
            if (!sb || sb->is_function || !sb->type) {
                continue;
            }
            if (sym_is_interface_block(sa)) {
                if (!sym_is_interface_block(sb)) {
                    continue;
                }
                /* Block: match by block type name; instance names may
                 * differ. */
                const MGLIRType *ta = sym_block_type(sa);
                const MGLIRType *tb = sym_block_type(sb);
                if (!ta || !tb || !ta->name || !tb->name ||
                    strcmp(ta->name, tb->name) != 0) {
                    continue;
                }
                if ((sa->is_io_block || sb->is_io_block) &&
                    (!(sa->qualifiers & MGL_AST_Q_OUT) ||
                     !(sb->qualifiers & MGL_AST_Q_IN))) {
                    continue;
                }
                if (sa->layout != sb->layout ||
                    sa->matrix_major != sb->matrix_major ||
                    !ir_type_interface_equal(ta, tb, tess_cp_arrays)) {
                    sema_error(&s, 0,
                               "interface block '%s' does not match across stages",
                               ta->name);
                }
                continue;
            }
            if (sym_is_interface_block(sb)) {
                continue;
            }
            if (!(sa->qualifiers & MGL_AST_Q_OUT) ||
                !(sb->qualifiers & MGL_AST_Q_IN) ||
                !interface_vars_paired(sa, sb)) {
                continue;
            }
            if (!ir_type_interface_equal(sa->type, sb->type, tess_cp_arrays)) {
                char ta[64], tb[64];
                sema_error(&s, 0,
                           "interface variable '%s' type mismatch across stages "
                           "(%s vs %s)",
                           sa->name, ir_type_str(sa->type, ta, sizeof(ta)),
                           ir_type_str(sb->type, tb, sizeof(tb)));
                continue;
            }
            if (interface_qualifier_signature(sa) !=
                interface_qualifier_signature(sb)) {
                sema_error(&s, 0,
                           "interface variable '%s' interpolation or "
                           "patch qualifier mismatch across stages",
                           sa->name);
            }
        }
    }

    for (uint32_t j = 0; j < b->symbol_count; j++) {
        const MGLIRSymbol *sb = b->symbols[j];
        if (!sb || sb->is_function || !sb->name || !sb->type ||
            !(sb->is_io_block || interface_var_is_ordinary(sb)) ||
            !(sb->qualifiers & MGL_AST_Q_IN) || !sb->statically_used ||
            strncmp(sb->name, "gl_", 3) == 0) {
            continue;
        }
        int matched = 0;
        for (uint32_t i = 0; i < a->symbol_count && !matched; i++) {
            const MGLIRSymbol *sa = a->symbols[i];
            if (!sa || sa->is_function || !sa->name || !sa->type ||
                !(sa->qualifiers & MGL_AST_Q_OUT)) {
                continue;
            }
            if (sb->is_io_block) {
                const MGLIRType *ta = sym_block_type(sa);
                const MGLIRType *tb = sym_block_type(sb);
                matched = sa->is_io_block && ta && tb && ta->name &&
                          tb->name && strcmp(ta->name, tb->name) == 0;
            } else {
                matched = interface_var_is_ordinary(sa) &&
                          interface_vars_paired(sa, sb);
            }
        }
        if (!matched) {
            sema_error(&s, 0,
                       "input '%s' has no matching output in the previous "
                       "stage",
                       sb->name);
        }
    }

    if (errors) {
        *errors = s.errors;
    }
    if (error_count) {
        *error_count = s.error_count;
    }
    return (int)s.error_count;
}

static const MGLIRType *sym_uniform_block_type(const MGLIRSymbol *s)
{
    if (!s || !(s->qualifiers & MGL_AST_Q_UNIFORM)) {
        return NULL;
    }
    const MGLIRType *t = s->type;
    while (t && t->kind == MGLIR_TYPE_ARRAY) {
        t = t->elem_type;
    }
    return (t && t->kind == MGLIR_TYPE_STRUCT && t->member_count > 0) ? t
                                                                      : NULL;
}

static const MGLIRType *sym_buffer_block_type(const MGLIRSymbol *s)
{
    if (!s || !(s->qualifiers & MGL_AST_Q_BUFFER)) {
        return NULL;
    }
    const MGLIRType *t = s->type;
    while (t && t->kind == MGLIR_TYPE_ARRAY) {
        t = t->elem_type;
    }
    return (t && t->kind == MGLIR_TYPE_STRUCT && t->member_count > 0) ? t
                                                                      : NULL;
}

static int sym_is_anonymous_uniform_block(const MGLIRSymbol *s)
{
    const MGLIRType *bt = sym_uniform_block_type(s);
    return bt && s->name && bt->name && strcmp(s->name, bt->name) == 0;
}

static int sym_is_anonymous_buffer_block(const MGLIRSymbol *s)
{
    const MGLIRType *bt = sym_buffer_block_type(s);
    return bt && s->name && bt->name && strcmp(s->name, bt->name) == 0;
}

typedef struct {
    char *name;
    char *block; /* NULL = plain uniform; else owning block type name */
} UniformLinkName;

static void uniform_link_names_free(UniformLinkName *entries, uint32_t count)
{
    if (!entries) {
        return;
    }
    for (uint32_t i = 0; i < count; i++) {
        free(entries[i].name);
        free(entries[i].block);
    }
    free(entries);
}

static int uniform_link_name_add(Sema *s, UniformLinkName **entries,
                                 uint32_t *count, uint32_t *cap,
                                 const char *name, const char *block)
{
    if (!name) {
        return 0;
    }
    for (uint32_t i = 0; i < *count; i++) {
        if (strcmp((*entries)[i].name, name) != 0) {
            continue;
        }
        const char *existing = (*entries)[i].block;
        if ((existing == NULL) != (block == NULL) ||
            (existing && block && strcmp(existing, block) != 0)) {
            sema_error(s, 0,
                       "uniform '%s' declared with conflicting definitions",
                       name);
            return -1;
        }
        return 0;
    }
    if (*count == *cap) {
        uint32_t ncap = (*cap == 0) ? 8u : (*cap * 2u);
        UniformLinkName *next = (UniformLinkName *)realloc(
            *entries, ncap * sizeof(UniformLinkName));
        if (!next) {
            return -1;
        }
        *entries = next;
        *cap = ncap;
    }
    UniformLinkName *e = &(*entries)[*count];
    e->name = strdup(name);
    e->block = block ? strdup(block) : NULL;
    if (!e->name || (block && !e->block)) {
        free(e->name);
        free(e->block);
        return -1;
    }
    (*count)++;
    return 0;
}

static int uniform_link_names_collect(Sema *s, const MGLIRModule *mod,
                                      UniformLinkName **entries,
                                      uint32_t *count, uint32_t *cap)
{
    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        MGLIRSymbol *sym = mod->symbols[i];
        if (!sym || sym->is_function || !sym->name) {
            continue;
        }
        if (sym->block_name) {
            if (!(sym->qualifiers & MGL_AST_Q_UNIFORM)) {
                continue;
            }
            if (uniform_link_name_add(s, entries, count, cap, sym->name,
                                      sym->block_name) != 0) {
                return -1;
            }
            continue;
        }
        if (sym_uniform_block_type(sym)) {
            continue;
        }
        if (!(sym->qualifiers & MGL_AST_Q_UNIFORM)) {
            continue;
        }
        const MGLIRType *t = sym->type;
        while (t && t->kind == MGLIR_TYPE_ARRAY) {
            t = t->elem_type;
        }
        if (t && (t->kind == MGLIR_TYPE_SAMPLER ||
                  t->kind == MGLIR_TYPE_IMAGE ||
                  t->kind == MGLIR_TYPE_ATOMIC_COUNTER)) {
            continue;
        }
        if (uniform_link_name_add(s, entries, count, cap, sym->name,
                                  NULL) != 0) {
            return -1;
        }
    }
    return 0;
}

static void uniform_block_instances_check(Sema *s, const MGLIRModule *a,
                                          const MGLIRModule *b)
{
    for (uint32_t i = 0; i < a->symbol_count; i++) {
        MGLIRSymbol *sa = a->symbols[i];
        const MGLIRType *bta = sym_uniform_block_type(sa);
        if (!bta || !bta->name) {
            continue;
        }
        for (uint32_t j = 0; j < b->symbol_count; j++) {
            MGLIRSymbol *sb = b->symbols[j];
            const MGLIRType *btb = sym_uniform_block_type(sb);
            if (!btb || !btb->name || strcmp(bta->name, btb->name) != 0) {
                continue;
            }
            if (sym_is_anonymous_uniform_block(sa) !=
                sym_is_anonymous_uniform_block(sb)) {
                sema_error(s, 0,
                           "matched uniform block '%s' has inconsistent "
                           "instance names across stages",
                           bta->name);
            }
        }
    }
}

/* GLSL §4.3.9: matching buffer blocks must agree on whether an instance
 * name is present (instance names themselves may differ) and on member
 * types / array sizes. */
static void buffer_block_instances_check(Sema *s, const MGLIRModule *a,
                                         const MGLIRModule *b)
{
    for (uint32_t i = 0; i < a->symbol_count; i++) {
        MGLIRSymbol *sa = a->symbols[i];
        const MGLIRType *bta = sym_buffer_block_type(sa);
        if (!bta || !bta->name) {
            continue;
        }
        for (uint32_t j = 0; j < b->symbol_count; j++) {
            MGLIRSymbol *sb = b->symbols[j];
            const MGLIRType *btb = sym_buffer_block_type(sb);
            if (!btb || !btb->name || strcmp(bta->name, btb->name) != 0) {
                continue;
            }
            if (sym_is_anonymous_buffer_block(sa) !=
                sym_is_anonymous_buffer_block(sb)) {
                sema_error(s, 0,
                           "matched buffer block '%s' has inconsistent "
                           "instance names across stages",
                           bta->name);
            }
            /* Full type of the symbol (includes instance-array size). */
            if (!ir_type_interface_equal(sa->type, sb->type, 0)) {
                sema_error(s, 0,
                           "matched buffer block '%s' type mismatch across "
                           "stages",
                           bta->name);
            }
        }
    }
}

/* GLSL 4.60 §4.3.5 / §4.4.6.2: the same uniform name in multiple stages
 * must agree in type (and for images, layout format). */
static void uniform_image_link_check(Sema *s, const MGLIRModule *a,
                                     const MGLIRModule *b)
{
    if (!a || !b) {
        return;
    }
    for (uint32_t i = 0; i < a->symbol_count; i++) {
        MGLIRSymbol *sa = a->symbols[i];
        if (!sa || sa->is_function || !sa->name || !sa->type ||
            !(sa->qualifiers & MGL_AST_Q_UNIFORM) || sa->block_name) {
            continue;
        }
        const MGLIRType *ta = sa->type;
        while (ta && ta->kind == MGLIR_TYPE_ARRAY) {
            ta = ta->elem_type;
        }
        if (!ta || ta->kind != MGLIR_TYPE_IMAGE) {
            continue;
        }
        for (uint32_t j = 0; j < b->symbol_count; j++) {
            MGLIRSymbol *sb = b->symbols[j];
            if (!sb || sb->is_function || !sb->name || !sb->type ||
                !(sb->qualifiers & MGL_AST_Q_UNIFORM) || sb->block_name ||
                strcmp(sa->name, sb->name) != 0) {
                continue;
            }
            const MGLIRType *tb = sb->type;
            while (tb && tb->kind == MGLIR_TYPE_ARRAY) {
                tb = tb->elem_type;
            }
            if (!tb || tb->kind != MGLIR_TYPE_IMAGE) {
                sema_error(s, 0,
                           "uniform '%s' has conflicting types across stages",
                           sa->name);
                continue;
            }
            if (!ir_type_interface_equal(sa->type, sb->type, 0)) {
                sema_error(s, 0,
                           "image uniform '%s' type mismatch across stages",
                           sa->name);
                continue;
            }
            const char *fa = sa->image_format ? sa->image_format : "";
            const char *fb = sb->image_format ? sb->image_format : "";
            if (strcmp(fa, fb) != 0) {
                sema_error(s, 0,
                           "image uniform '%s' format mismatch across stages "
                           "(%s vs %s)",
                           sa->name,
                           fa[0] ? fa : "(none)",
                           fb[0] ? fb : "(none)");
            }
        }
    }
}

int mglGLSLUniformLinkCheck(const MGLIRModule *a, const MGLIRModule *b,
                            MGLSemaError **errors, uint32_t *error_count)
{
    Sema s;
    memset(&s, 0, sizeof(s));
    UniformLinkName *entries = NULL;
    uint32_t count = 0;
    uint32_t cap = 0;

    if (a && uniform_link_names_collect(&s, a, &entries, &count, &cap) != 0) {
        uniform_link_names_free(entries, count);
        if (errors) {
            *errors = s.errors;
        }
        if (error_count) {
            *error_count = s.error_count;
        }
        return (int)s.error_count;
    }
    if (b && uniform_link_names_collect(&s, b, &entries, &count, &cap) != 0) {
        uniform_link_names_free(entries, count);
        if (errors) {
            *errors = s.errors;
        }
        if (error_count) {
            *error_count = s.error_count;
        }
        return (int)s.error_count;
    }
    if (a && b) {
        uniform_block_instances_check(&s, a, b);
        uniform_block_instances_check(&s, b, a);
        buffer_block_instances_check(&s, a, b);
        buffer_block_instances_check(&s, b, a);
        uniform_image_link_check(&s, a, b);
    }
    uniform_link_names_free(entries, count);

    if (errors) {
        *errors = s.errors;
    }
    if (error_count) {
        *error_count = s.error_count;
    }
    return (int)s.error_count;
}


void mglGLSLSemanticCheckDestroy(MGLSemaError *errors, uint32_t count)
{
    for (uint32_t i = 0; i < count; i++) {
        free(errors[i].message);
    }
    free(errors);
}

void mglIRModuleDestroy(MGLIRModule *module)
{
    if (!module) {
        return;
    }
    for (uint32_t i = 0; i < module->symbol_count; i++) {
        MGLIRSymbol *is = module->symbols[i];
        if (!is) {
            continue;
        }
        free(is->name);
        free(is->block_name);
        if (is->type) {
            mglIRTypeDestroy(is->type);
        }
        if (is->return_type) {
            mglIRTypeDestroy(is->return_type);
        }
        for (uint32_t j = 0; j < is->param_count; j++) {
            if (is->param_types && is->param_types[j]) {
                mglIRTypeDestroy(is->param_types[j]);
            }
        }
        free(is->param_types);
        free(is);
    }
    free(module->symbols);
    module->symbols = NULL;
    module->symbol_count = 0;
}
