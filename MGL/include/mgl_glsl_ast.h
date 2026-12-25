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
 * mgl_glsl_ast.h
 * MGL - self-written GLSL frontend AST definitions (see
 * docs/AIR_SHADER_BACKEND_DESIGN.md).  Pure C, no LLVM dependency.
 */

#ifndef MGL_GLSL_AST_H
#define MGL_GLSL_AST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Variable storage/interpolation qualifier bits (GLSL 4.60 §4.3). */
enum {
    MGL_AST_Q_NONE          = 0,
    MGL_AST_Q_CONST         = 0x0001,
    MGL_AST_Q_IN            = 0x0002,
    MGL_AST_Q_OUT           = 0x0004,
    MGL_AST_Q_INOUT         = 0x0008,
    MGL_AST_Q_UNIFORM       = 0x0010,
    MGL_AST_Q_BUFFER        = 0x0020, /* buffer block or variable */
    MGL_AST_Q_SHARED        = 0x0040,
    MGL_AST_Q_PATCH         = 0x0080,
    MGL_AST_Q_CENTROID      = 0x0100,
    MGL_AST_Q_SAMPLE        = 0x0200,
    MGL_AST_Q_INVARIANT     = 0x0400,
    MGL_AST_Q_PRECISE       = 0x0800,
    MGL_AST_Q_FLAT          = 0x1000,
    MGL_AST_Q_SMOOTH        = 0x2000,
    MGL_AST_Q_NOPERSPECTIVE = 0x4000,
    MGL_AST_Q_READONLY      = 0x8000,  /* image/buffer memory qualifier */
    MGL_AST_Q_WRITEONLY     = 0x10000, /* image/buffer memory qualifier */
    MGL_AST_Q_SUBROUTINE_UNIFORM = 0x20000, /* `subroutine uniform T g;` */
    MGL_AST_Q_SUBROUTINE_IMPL    = 0x40000, /* `subroutine(T) ret f()` */
};

/* Block layout qualifiers (GLSL 4.60 §4.3.9). */
enum {
    MGL_AST_LAYOUT_DEFAULT = 0,
    MGL_AST_LAYOUT_STD140  = 1,
    MGL_AST_LAYOUT_STD430  = 2,
    MGL_AST_LAYOUT_SHARED  = 3,
    MGL_AST_LAYOUT_PACKED  = 4,
};

/* Matrix memory-order qualifiers. */
enum {
    MGL_AST_MATRIX_DEFAULT = 0,
    MGL_AST_MATRIX_COL_MAJOR = 1,
    MGL_AST_MATRIX_ROW_MAJOR = 2,
};

/* Tessellation primitive modes (TES) and geometry input topologies (GS).
 * `triangles` is shared. */
enum {
    MGL_AST_TES_DEFAULT    = 0,
    MGL_AST_TES_TRIANGLES  = 1,
    MGL_AST_TES_QUADS      = 2,
    MGL_AST_TES_ISOLINES   = 3,
};

/* Geometry shader input topologies (GLSL 4.60 4.3.8.1). */
enum {
    MGL_AST_GS_IN_DEFAULT           = 0,
    MGL_AST_GS_IN_POINTS            = 16,
    MGL_AST_GS_IN_LINES             = 17,
    MGL_AST_GS_IN_LINES_ADJACENCY   = 18,
    MGL_AST_GS_IN_TRIANGLES         = 19,
    MGL_AST_GS_IN_TRIANGLES_ADJACENCY = 20,
};

/* Geometry shader output topologies (GLSL 4.60 4.3.8.2). */
enum {
    MGL_AST_GS_OUT_DEFAULT      = 0,
    MGL_AST_GS_OUT_POINTS       = 1,
    MGL_AST_GS_OUT_LINE_STRIP   = 2,
    MGL_AST_GS_OUT_TRIANGLE_STRIP = 3,
};

/* Tessellation spacing (TES, GLSL 4.60 4.3.8.2). */
enum {
    MGL_AST_SPACING_DEFAULT            = 0,
    MGL_AST_SPACING_EQUAL              = 1,
    MGL_AST_SPACING_FRACTIONAL_EVEN    = 2,
    MGL_AST_SPACING_FRACTIONAL_ODD     = 3,
};

/* Tessellation winding order (TES). */
enum {
    MGL_AST_WINDING_DEFAULT = 0,
    MGL_AST_WINDING_CW      = 1,
    MGL_AST_WINDING_CCW     = 2,
};

/* KHR_blend_equation_advanced fragment output qualifiers
 * (blend_support_<mode>).  Bit i is equation i of
 * mglAdvancedBlendEquationIndex; blend_support_all_equations sets them all. */
enum {
    MGL_AST_BLEND_SUPPORT_EQUATION_COUNT = 15,
    MGL_AST_BLEND_SUPPORT_ALL = (1u << MGL_AST_BLEND_SUPPORT_EQUATION_COUNT) - 1u,
};

/* Precision qualifiers (GLSL ES / desktop 4.30+). */
enum {
    MGL_AST_PRECISION_NONE = 0,
    MGL_AST_PRECISION_LOWP = 1,
    MGL_AST_PRECISION_MEDIUMP = 2,
    MGL_AST_PRECISION_HIGHP = 3,
};

/* Basic scalar/opaque types.  User struct names resolve via the symbol
 * table during sema; the parser records them as MGL_AST_TYPE_STRUCT_NAME. */
typedef enum MGLGLSLBaseType {
    MGL_AST_TYPE_VOID = 0,
    MGL_AST_TYPE_BOOL,
    MGL_AST_TYPE_INT,
    MGL_AST_TYPE_UINT,
    MGL_AST_TYPE_FLOAT,
    MGL_AST_TYPE_DOUBLE,
    MGL_AST_TYPE_STRUCT,      /* struct definition or named user struct */
    MGL_AST_TYPE_SAMPLER,     /* any sampler2D/.../samplerCubeShadow */
    MGL_AST_TYPE_IMAGE,
    MGL_AST_TYPE_ATOMIC_UINT,
    MGL_AST_TYPE_INT64,
    MGL_AST_TYPE_UINT64,
} MGLGLSLBaseType;

/* Expression node. */
typedef struct MGLExpr MGLExpr;

typedef enum MGLExprKind {
    MGL_EXPR_LITERAL = 0,   /* numeric/boolean literal */
    MGL_EXPR_VAR_REF,       /* identifier */
    MGL_EXPR_MEMBER,        /* obj.field */
    MGL_EXPR_INDEX,         /* arr[i] */
    MGL_EXPR_CALL,          /* f(a, b) - callee is identifier */
    MGL_EXPR_UNARY,         /* -x, !x, ++x, --x, ~x */
    MGL_EXPR_BINARY,        /* x op y */
    MGL_EXPR_ASSIGN,        /* x = y, x += y, ... */
    MGL_EXPR_TERNARY,       /* c ? a : b */
    MGL_EXPR_INIT_LIST,     /* { a, b, ... } (GLSL 4.20 / ARB_shading_language_420pack) */
} MGLExprKind;

typedef enum MGLExprOp {
    MGL_OP_NONE = 0,
    MGL_OP_ADD, MGL_OP_SUB, MGL_OP_MUL, MGL_OP_DIV, MGL_OP_MOD,
    MGL_OP_SHL, MGL_OP_SHR,
    MGL_OP_AND, MGL_OP_OR, MGL_OP_XOR,       /* bitwise */
    MGL_OP_LAND, MGL_OP_LXOR, MGL_OP_LOR,    /* logical */
    MGL_OP_EQ, MGL_OP_NE, MGL_OP_LT, MGL_OP_LE, MGL_OP_GT, MGL_OP_GE,
    MGL_OP_NOT, MGL_OP_BNOT,                 /* unary */
    MGL_OP_INC, MGL_OP_DEC,                  /* pre/post ++/-- */
    MGL_OP_ASSIGN, MGL_OP_ADD_ASSIGN, MGL_OP_SUB_ASSIGN, MGL_OP_MUL_ASSIGN,
    MGL_OP_DIV_ASSIGN, MGL_OP_MOD_ASSIGN, MGL_OP_SHL_ASSIGN, MGL_OP_SHR_ASSIGN,
    MGL_OP_AND_ASSIGN, MGL_OP_OR_ASSIGN, MGL_OP_XOR_ASSIGN,
    MGL_OP_COMMA,
} MGLExprOp;

struct MGLExpr {
    uint32_t kind;      /* MGLExprKind */
    uint32_t line;
    union {
        struct {
            uint32_t base;   /* MGLGLSLBaseType */
            double value;    /* numeric value used by 32-bit/float paths */
            uint64_t u64;    /* exact payload for int64_t/uint64_t literals */
        } literal;
        struct {
            char *name;      /* owned */
        } var_ref;
        struct {
            MGLExpr *object;
            char *field;     /* owned */
        } member;
        struct {
            MGLExpr *object;
            MGLExpr *index;
            int flat;        /* 1 = element index into a flattened array of
                              * arrays (sema rewrote x[i][j] to x[i*N+j]) */
        } index;
        struct {
            char *name;      /* owned */
            MGLExpr **args;
            uint32_t arg_count;
            int is_array_ctor;   /* 1 = T[](...) / T[N](...) array constructor */
            uint32_t array_ctor_size; /* N in T[N](...); 0 = unsized T[](...) */
            /* T[N][M]...(...): every dimension, outermost first (owned).
             * Sema flattens the arguments into element order and then sets
             * array_ctor_flat and array_ctor_size to the element count. */
            uint32_t *array_ctor_dims;
            uint32_t array_ctor_dim_count;
            int array_ctor_flat;
            /* `subroutine_uniform[const][const]...`(args): an element of an
             * arrayed subroutine uniform (GLSL 4.60 §6.1.2 -- the subscripts
             * select which element's index is read).  -1 = plain call. */
            int subroutine_element;
            uint32_t subroutine_subscript_count;
            uint32_t subroutine_subscripts[8];
            /* Non-constant subscript (e.g. Compute[gl_WorkGroupID.x]()).
             * Owned by the call; only 1-D dynamic subscripts are modelled. */
            MGLExpr *subroutine_index_expr;
            /* Multi-dimensional dynamic subscripts and the declared extent of
             * each dimension.  Entries without a dynamic expression use the
             * constant in subroutine_subscripts. */
            MGLExpr *subroutine_index_exprs[8];
            uint32_t subroutine_dimensions[8];
        } call;
        struct {
            uint32_t op;     /* MGLExprOp */
            MGLExpr *operand;
            int prefix;      /* 1 = prefix, 0 = postfix (++/-- only) */
        } unary;
        struct {
            uint32_t op;     /* MGLExprOp */
            MGLExpr *lhs, *rhs;
        } binary;
        struct {
            uint32_t op;     /* MGLExprOp assignment ops */
            MGLExpr *lhs, *rhs;
        } assign;
        struct {
            MGLExpr *cond, *then, *else_;
        } ternary;
        struct {
            MGLExpr **args;
            uint32_t arg_count;
        } init_list;
    } u;
};

/* Statement node. */
typedef struct MGLStmt MGLStmt;
typedef struct MGLDecl MGLDecl;

typedef enum MGLStmtKind {
    MGL_STMT_COMPOUND = 0,  /* { ... } */
    MGL_STMT_EXPR,          /* expr ; */
    MGL_STMT_DECL,          /* type name = init ; */
    MGL_STMT_IF,            /* if (c) t [else e] */
    MGL_STMT_FOR,           /* for (init; cond; incr) body */
    MGL_STMT_WHILE,
    MGL_STMT_DO_WHILE,
    MGL_STMT_SWITCH,
    MGL_STMT_CASE,
    MGL_STMT_DEFAULT,
    MGL_STMT_BREAK,
    MGL_STMT_CONTINUE,
    MGL_STMT_RETURN,
    MGL_STMT_DISCARD,
} MGLStmtKind;

struct MGLStmt {
    uint32_t kind;      /* MGLStmtKind */
    uint32_t line;
    union {
        struct {
            MGLStmt **stmts;
            uint32_t count;
        } compound;
        struct {
            MGLExpr *expr;
        } expr;
        struct {
            MGLDecl *decl;
        } decl;
        struct {
            MGLExpr *cond;
            MGLStmt *then;
            MGLStmt *else_; /* may be NULL */
        } ifs;
        struct {
            MGLStmt *init;  /* may be NULL; decl or expr stmt */
            MGLExpr *cond;  /* may be NULL */
            MGLExpr *incr;  /* may be NULL */
            MGLStmt *body;
        } loop;
        struct {
            MGLExpr *cond;
            MGLStmt *body;
        } whilex;
        struct {
            MGLStmt *body;
        } body;
        struct {
            MGLExpr *cond;
            MGLStmt *body;
        } switchx;
        struct {
            MGLExpr *value;
        } casex;
        struct {
            MGLExpr *value; /* may be NULL for bare return */
        } ret;
    } u;
};

/* Variable / function declaration. */

/* Type specifier as written in source.  Struct member names or struct types
 * are resolved by sema; parser stores the raw text. */
typedef struct MGLTypeSpec {
    uint32_t base;         /* MGLGLSLBaseType */
    uint32_t precision;    /* MGL_AST_PRECISION_* */
    int vec_size;          /* vecN: N, else 0 */
    int mat_cols, mat_rows;/* matCxR */
    char *name;            /* struct name or NULL (owned) */
    MGLDecl *struct_def;   /* inline struct definition or NULL */
} MGLTypeSpec;

typedef enum MGLDepthLayout {
    MGL_DEPTH_LAYOUT_ANY = 0,
    MGL_DEPTH_LAYOUT_GREATER = 1,
    MGL_DEPTH_LAYOUT_LESS = 2,
    MGL_DEPTH_LAYOUT_UNCHANGED = 3,
} MGLDepthLayout;

struct MGLDecl {
    char *name;            /* owned */
    MGLTypeSpec *type;     /* owned */
    uint32_t qualifiers;   /* MGL_AST_Q_* */
    uint32_t layout;       /* MGL_AST_LAYOUT_* */
    uint32_t matrix_major; /* MGL_AST_MATRIX_* */
    int32_t layout_location; /* layout(location=N), -1 if unspecified */
    int32_t layout_index;    /* layout(index=N) dual-source, -1 unspecified */
    int32_t layout_component; /* layout(component=N), -1 if unspecified */
    int32_t layout_binding;  /* layout(binding=N), -1 if unspecified */
    int32_t layout_offset;   /* layout(offset=N) atomic-counter byte
                              * offset, -1 if unspecified */
    /* Tessellation/geometry layout (M3).  -1/0 = unspecified. */
    int32_t  layout_vertices;       /* TCS: layout(vertices=N) */
    uint32_t layout_primitive;      /* TES: MGL_AST_TES_* ; GS in: MGL_AST_GS_IN_* */
    uint32_t layout_primitive_out;  /* GS out: MGL_AST_GS_OUT_* */
    int32_t  layout_max_vertices;   /* GS: layout(max_vertices=N) */
    int32_t  layout_invocations;    /* GS: layout(invocations=N), 1 if absent */
    int32_t  layout_stream;         /* GS output stream, -1 if unspecified (0) */
    int32_t  layout_xfb_buffer;     /* XFB buffer index, -1 if unspecified */
    int32_t  layout_xfb_offset;     /* XFB byte offset, -1 if unspecified */
    uint8_t  layout_xfb_offset_auto;/* comma-decl continuation of xfb_offset */
    int32_t  layout_xfb_stride;     /* XFB byte stride, -1 if unspecified */
    int32_t  layout_local_size_x;   /* CS: layout(local_size_x=N), -1 absent */
    int32_t  layout_local_size_y;
    int32_t  layout_local_size_z;
    uint32_t layout_spacing;        /* TES: MGL_AST_SPACING_* */
    uint32_t layout_winding;        /* TES: MGL_AST_WINDING_* */
    uint32_t layout_point_mode;     /* TES: point_mode flag */
    uint32_t layout_early_fragment_tests; /* FS: early_fragment_tests */
    uint32_t layout_post_depth_coverage; /* FS: post_depth_coverage */
    uint32_t layout_depth;               /* FS: MGL_DEPTH_LAYOUT_* */
    uint32_t layout_blend_support; /* FS: MGL_AST_BLEND_SUPPORT_* bits */
    /* Image format layout qualifier (e.g. "rgba32f"); NULL if absent.
     * Points at a static string from the parser format table. */
    const char *layout_image_format;
    uint32_t *array_dims;  /* element counts; NULL = not an array */
    uint32_t array_count;
    /* Declared dimensions of an array of arrays (owned, outermost first).
     * Sema flattens array_dims to the single element count. */
    uint32_t *aoa_dims;
    uint32_t aoa_dim_count;
    MGLExpr *init;         /* initializer or NULL */
    MGLStmt *body;         /* function body; NULL = prototype/variable */
    MGLDecl **params;      /* function parameters */
    uint32_t param_count;
    MGLTypeSpec *return_type; /* function return type (body/params non-NULL) */
    MGLDecl **struct_members; /* struct/block members or NULL */
    uint32_t struct_member_count;
    uint32_t line;
    /* Comma-separated sibling declarator (`int a, b;`).  Chain nodes share
     * the first declarator's MGLTypeSpec (type_shared) and declaration
     * header; each node owns its name, array dims and initializer. */
    struct MGLDecl *next_declarator;
    int type_shared;       /* 1 = type owned by the first declarator */
    int is_block;          /* 1 = `Name { ... } [inst]`, not `struct { ... }` */
};

/* Entire shader translation unit. */

/* GLSL 4.0 subroutine types.  One record per `subroutine ret Type(args);`:
 * the implementations that qualify with this type, and the uniforms declared
 * with it.  The backend needs both halves to turn a call through the uniform
 * into a dispatch over the implementations. */
typedef struct MGLSubroutineType {
    char *name;          /* type name (owned) */
    struct MGLTypeSpec *ret_type; /* return type of the signature (owned) */
    /* Array element count of the return type (`subroutine mat2[2] T(..);`),
     * 0 = not arrayed.  CTS FunctionalTest1_2 exercises array returns. */
    uint32_t ret_array_size;
    /* Formal parameter types of the signature (owned), in declaration order.
     * Sema needs them to reject calls whose arity and argument types do not
     * match the signature (GLSL 4.60 §6.1: a compatible subroutine signature
     * requires matching argument lists). */
    struct MGLTypeSpec **param_types;
    /* Parallel to param_types: array element count of each formal
     * (`in mat2 in_value[2]`), 0 = not arrayed (single declared dimension,
     * which is all GLSL allows for function parameters). */
    uint32_t *param_array_sizes;
    uint32_t param_count;
    char **impls;        /* implementation function names (owned) */
    uint32_t impl_count;
    uint32_t impl_cap;
    char **uniforms;     /* subroutine uniform names (owned) */
    uint32_t uniform_count;
    uint32_t uniform_cap;
    /* Parallel to `uniforms`: element count (>1 for `T g[N];`) and the
     * explicit layout(location=N), or MGL_SUBROUTINE_LOCATION_NONE.  A
     * subroutine uniform occupies one location per element (GL 4.6 §7.10),
     * and an explicit location is honoured exactly like any other uniform. */
    uint32_t *uniform_counts;      /* element count per uniform (product of dims) */
    uint32_t **uniform_dims;       /* per-uniform dimension list (owned) */
    uint32_t *uniform_dim_counts;  /* how many dimensions each uniform declares */
    int32_t *uniform_locations;
    /* Parallel to `impls`: explicit layout(index = N) an implementation
     * reserved (GLSL 4.60 §6.1.2), or MGL_SUBROUTINE_LOCATION_NONE.  Those
     * indices are fixed by the shader and the remaining implementations are
     * numbered around them. */
    int32_t *impl_indices;
} MGLSubroutineType;

typedef struct MGLTranslationUnit {
    uint32_t version;          /* #version number, 0 if absent */
    char *version_profile;     /* "core"/"compatibility"/"es"/NULL (owned) */
    /* 1 if #extension GL_ARB_shader_image_size : enable/require/warn. */
    uint32_t ext_shader_image_size;
    /* 1 if #extension GL_EXT_shader_integer_mix : enable/require/warn. */
    uint32_t ext_shader_integer_mix;
    /* 1 if #extension GL_EXT_shader_image_load_formatted : enable/require/warn.
     * Allows imageLoad without a format layout qualifier (format comes from
     * the bound texture). */
    uint32_t ext_shader_image_load_formatted;
    /* Bitmask of GL_SUBGROUP_FEATURE_*_BIT_KHR enabled by
     * #extension GL_KHR_shader_subgroup_<feature> : enable/require/warn. */
    uint32_t ext_shader_subgroup;
    /* 1 if #extension GL_ARB_bindless_texture : enable/require/warn.
     * Sampler/image values become 64-bit handles (SSBO/UBO members, uvec2
     * constructors); sampling goes through the BindlessHeap argument buffer. */
    uint32_t ext_bindless_texture;
    /* 1 if #extension GL_ARB_compute_shader : enable/require/warn. */
    uint32_t ext_compute_shader;
    /* 1 if #extension GL_ARB_arrays_of_arrays : enable/require/warn. */
    uint32_t ext_arrays_of_arrays;
    /* GL_KHR_blend_equation_advanced #extension behaviour: 0 = not named
     * (the layout qualifiers are rejected), 1 = enable/require/warn,
     * 2 = disable. */
    uint32_t ext_blend_equation_advanced;
    /* Keyword-unlocking #extension flags (GLSL 1.10–4.60 / ES 1.00–3.20). */
    uint32_t ext_gpu_shader_int64;
    uint32_t ext_gpu_shader_fp64;
    uint32_t ext_shader_subroutine;
    uint32_t ext_tessellation_shader;
    uint32_t ext_gpu_shader5;
    uint32_t ext_shader_image_load_store;
    uint32_t ext_shader_atomic_counters;
    uint32_t ext_shader_storage_buffer_object;
    uint32_t ext_texture_cube_map_array;
    uint32_t ext_texture_buffer_object;
    uint32_t ext_texture_rectangle;
    uint32_t ext_explicit_attrib_location;
    /* 1 if #extension GL_AMD_shader_trinary_minmax : enable/require/warn. */
    uint32_t ext_amd_shader_trinary_minmax;
    MGLDecl **decls;
    uint32_t decl_count;
    /* GLSL 4.0 subroutine metadata, filled by the parser (see above). */
    MGLSubroutineType *subroutine_types;
    uint32_t subroutine_type_count;
    uint32_t subroutine_type_cap;
    char *error;               /* first parse error message or NULL (owned) */
    uint32_t error_line;
    /* Stage-level tessellation/geometry layout (M3): set by layout-only
     * declarations like `layout(vertices = 3) out;`.  -1/0 = unspecified. */
    int32_t  layout_vertices;      /* TCS: patch vertex count */
    int32_t  layout_max_vertices;  /* GS: max emitted vertices */
    int32_t  layout_invocations;   /* GS: invocation count (1 default) */
    int32_t  layout_stream;        /* GS default output stream (-1 = 0) */
    int32_t  default_xfb_buffer;   /* default XFB buffer (-1 = 0) */
    int32_t  default_xfb_stride[4];/* default XFB byte stride per buffer (-1 = unset) */
    int32_t  layout_local_size_x;  /* CS: local workgroup size (-1 absent) */
    int32_t  layout_local_size_y;
    int32_t  layout_local_size_z;
    uint32_t layout_primitive;     /* TES: MGL_AST_TES_* ; GS in: MGL_AST_GS_IN_* */
    uint32_t layout_primitive_out; /* GS out: MGL_AST_GS_OUT_* */
    uint32_t layout_spacing;       /* TES: MGL_AST_SPACING_* */
    uint32_t layout_winding;       /* TES: MGL_AST_WINDING_* */
    uint32_t layout_point_mode;    /* TES: point_mode flag */
    uint32_t layout_early_fragment_tests; /* FS: early_fragment_tests */
    uint32_t layout_post_depth_coverage; /* FS: post_depth_coverage */
    uint32_t layout_depth;               /* FS: MGL_DEPTH_LAYOUT_* */
    /* FS: union of KHR_blend_equation_advanced blend_support_* qualifiers,
     * one MGL_AST_BLEND_SUPPORT_* bit per equation. */
    uint32_t layout_blend_support;
    /* Default block packing from `layout(std430) buffer;` /
     * `layout(std140) uniform;` — applied when a later block omits an
     * explicit packing qualifier (GL 4.6 §4.4.5). */
    uint32_t default_buffer_layout;  /* MGL_AST_LAYOUT_* */
    uint32_t default_uniform_layout; /* MGL_AST_LAYOUT_* */
    uint32_t default_buffer_matrix_major;  /* MGL_AST_MATRIX_* */
    uint32_t default_uniform_matrix_major; /* MGL_AST_MATRIX_* */
    /* Set when this TU is the concatenation of several same-stage shader
     * objects at link (GLSL 4.60 §4.3: matching block redecls are legal
     * across compilation units). */
    int allow_matching_redecl;
    /* Single-pass AST builtin cache populated by mglFrontendSessionBuild. */
    uint64_t builtin_scan_mask[2];
    uint32_t builtin_clip_dist_max;
    uint32_t builtin_cull_dist_max;
    uint32_t builtin_tess_outer_max;
    uint32_t builtin_tess_inner_max;
    uint8_t  builtin_has_sample_qual;
    uint8_t  builtin_scan_valid;
} MGLTranslationUnit;

#ifdef __cplusplus
}
#endif

#endif /* MGL_GLSL_AST_H */
