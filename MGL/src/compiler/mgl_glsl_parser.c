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
 * mgl_glsl_parser.c
 * MGL - self-written GLSL frontend recursive-descent parser (skeleton).
 *
 * The lexer emits single-character PUNCT tokens; multi-character
 * operators (==, ++, += ...) are therefore sequences of consecutive
 * single-char tokens.  All operator matching below works on that basis.
 */

#include "mgl_glsl_parser.h"
#include "mgl_ir.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The growable tracking tables are allocated through these so the file also
 * builds when the C++ test recipes compile it with -x c++ (no implicit
 * void * conversion there); the cast is the identity in C. */
#define MGL_P_REALLOC(ptr, bytes) ((__typeof__(ptr))realloc((ptr), (bytes)))
#define MGL_P_CALLOC(count, field) \
    ((__typeof__(field))calloc((count), sizeof(*(field))))

static _Atomic uint32_t s_frontend_parse_count;
static _Atomic uint32_t s_frontend_reuse_count;

#define MGL_MAX_TOKENS 1048576


/* ----------------------------------------------------------------- */
/* Token stream                                                       */
/* ----------------------------------------------------------------- */

typedef struct MGLTokenStream {
    MGLGLSLToken *tok;
    int count;
    int cap;
    char *src;              /* owned copy, NUL-terminated */
    size_t src_len;
} MGLTokenStream;

static void token_stream_free(MGLTokenStream *ts);

static int tokenize(MGLTokenStream *ts, const char *src, size_t len)
{
    ts->cap = 4096;
    ts->tok = (MGLGLSLToken *)malloc((size_t)ts->cap * sizeof(MGLGLSLToken));
    ts->src = (char *)malloc(len + 1);
    if (!ts->tok || !ts->src) {
        free(ts->tok);
        free(ts->src);
        ts->tok = NULL;
        ts->src = NULL;
        return -1;
    }
    memcpy(ts->src, src, len);
    ts->src[len] = '\0';
    ts->src_len = strlen(ts->src);
    ts->count = 0;

    MGLGLSLexer lx;
    mglGLSLexerInit(&lx, ts->src, ts->src_len);
    for (;;) {
        MGLGLSLToken t;
        if (mglGLSLexerNext(&lx, &t) != 0) {
            break;
        }
        if (ts->count >= MGL_MAX_TOKENS) {
            /* Keep the failure path ownership-neutral.  Callers may retry
             * parsing after a resource-limit error, so do not leave the
             * partially built token/source buffers attached to the stream. */
            token_stream_free(ts);
            return -2;
        }
        if (ts->count >= ts->cap) {
            int nc = ts->cap * 2;
            if (nc > MGL_MAX_TOKENS)
                nc = MGL_MAX_TOKENS;
            if (nc <= ts->count) {
                token_stream_free(ts);
                return -2;
            }
            MGLGLSLToken *nt = (MGLGLSLToken *)realloc(
                ts->tok, (size_t)nc * sizeof(MGLGLSLToken));
            if (!nt) {
                token_stream_free(ts);
                return -1;
            }
            ts->tok = nt;
            ts->cap = nc;
        }
        ts->tok[ts->count++] = t;
        if (t.kind == MGLGLSL_TOK_END) {
            break;
        }
    }
    return 0;
}

static void token_stream_free(MGLTokenStream *ts)
{
    free(ts->tok);
    free(ts->src);
    ts->tok = NULL;
    ts->src = NULL;
    ts->count = 0;
    ts->cap = 0;
}

/* ----------------------------------------------------------------- */
/* Parser                                                             */
/* ----------------------------------------------------------------- */

typedef struct MGLParser {
    MGLTokenStream *ts;
    int pos;
    MGLTranslationUnit *tu;
    char errbuf[256];
    uint32_t decl_precision;   /* pending precision qualifier */
    /* Const-int / array-length tables for folding array extents while
     * parsing (`float[a]`, `float[a+b]`, `float[arr.length()]`).
     * Growable (realloc, doubled) — real shaders exceed the old fixed
     * 64-slot cap, which hard-failed compilation. */
    char (*const_names)[64];
    int64_t *const_vals;
    uint32_t const_count;
    uint32_t const_cap;
    char (*array_names)[64];
    uint32_t *array_lens;
    uint32_t array_count;
    uint32_t array_cap;
    /* User struct type names (`struct S { ... };`) so local declarations
     * like `S x = { ... };` are recognised as decl statements. */
    char (*struct_names)[64];
    uint32_t struct_count;
    uint32_t struct_cap;
    /* Variable types for folding `.length()` on vectors/matrices and
     * type-derived array extents such as `(matA * matB).length()`.
     * Growable (realloc, doubled). */
    struct {
        char name[64];
        int vec_size;
        int mat_cols, mat_rows;
        char struct_type[64];
    } *var_types;
    uint32_t var_type_count;
    uint32_t var_type_cap;
    char (*member_paths)[96];
    int *member_vec;
    int *member_mat_cols;
    int *member_mat_rows;
    uint32_t member_type_count;
    uint32_t member_cap;
    int in_struct; /* 1 while parsing `struct { ... }` members */
} MGLParser;

static unsigned int tk_line(MGLParser *p);
static const MGLGLSLToken *tk(MGLParser *p, int offset);

/* Image formats are layout qualifiers.  Returns the static format string
 * when `s` matches, otherwise NULL. */
static const char *match_image_format_layout(const char *s, size_t n)
{
    static const char *const formats[] = {
        "r8", "r16", "r32f", "r16f", "rg8", "rg16", "rg32f", "rg16f",
        "rgba8", "rgba16", "rgba32f", "rgba16f", "rgba8_snorm",
        "rgba16_snorm", "rg8_snorm", "rg16_snorm", "r8_snorm",
        "r16_snorm", "r11f_g11f_b10f", "rgb10_a2",
        "r8i", "r16i", "r32i", "rg8i", "rg16i", "rg32i",
        "rgba8i", "rgba16i", "rgba32i", "r8ui", "r16ui",
        "r32ui", "rg8ui", "rg16ui", "rg32ui", "rgba8ui",
        "rgba16ui", "rgba32ui", "rgb10_a2ui",
    };
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++) {
        if (strlen(formats[i]) == n && memcmp(s, formats[i], n) == 0) {
            return formats[i];
        }
    }
    return NULL;
}

static int is_image_format_layout(const char *s, size_t n)
{
    return match_image_format_layout(s, n) != NULL;
}

static void parse_error(MGLParser *p, const char *fmt, ...)
{
    if (p->tu->error) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->errbuf, sizeof(p->errbuf), fmt, ap);
    va_end(ap);
    p->tu->error = strdup(p->errbuf);
    p->tu->error_line = tk_line(p);
}

static const MGLGLSLToken *tk(MGLParser *p, int offset)
{
    int i = p->pos + offset;
    if (i < 0 || i >= p->ts->count) {
        i = p->ts->count - 1; /* END token */
    }
    return &p->ts->tok[i];
}

static unsigned int tk_line(MGLParser *p)
{
    return tk(p, 0)->line;
}

static void advance(MGLParser *p)
{
    if (p->pos < p->ts->count - 1) {
        p->pos++;
    }
}
static int ops_at(MGLParser *p, const char *s)
{
    size_t len = strlen(s);
    if (len < 1 || len > 3) {
        return 0;
    }
    size_t i;
    for (i = 0; i < len; i++) {
        const MGLGLSLToken *t = tk(p, (int)i);
        if (t->kind != MGLGLSL_TOK_PUNCT) {
            return 0;
        }
        if (t->end - t->start != 1 ||
            p->ts->src[t->start] != s[i]) {
            return 0;
        }
        /* Multi-character operators (e.g. '--', '++', '+=') must be adjacent
         * in source; whitespace between two '-' tokens is binary '-' followed
         * by unary '-', never '--'. */
        if (i > 0 && t->start != tk(p, (int)i - 1)->end) {
            return 0;
        }
    }
    return 1;
}

static int at_punct(MGLParser *p, const char *s)
{
    return ops_at(p, s);
}

static int at_any_ident(MGLParser *p)
{
    return tk(p, 0)->kind == MGLGLSL_TOK_IDENT;
}

static int at_peek_punct(MGLParser *p, int offset, const char *s)
{
    const MGLGLSLToken *t = tk(p, offset);
    if (t->kind != MGLGLSL_TOK_PUNCT || t->end - t->start != 1) {
        return 0;
    }
    return p->ts->src[t->start] == s[0];
}

static int at_ident(MGLParser *p, const char *s)
{
    size_t n = strlen(s);
    const MGLGLSLToken *t = tk(p, 0);
    return t->kind == MGLGLSL_TOK_IDENT &&
           n == (size_t)(t->end - t->start) &&
           memcmp(p->ts->src + t->start, s, n) == 0;
}


/* GLSL keyword/reserved-word classification by declared #version, profile, and
 * enabled #extension directives (Khronos GLSL 1.10–4.60 / ES 1.00–3.20).
 * The lexer emits all words as MGLGLSL_TOK_IDENT; parser and sema share this
 * single classifier so keyword recognition and identifier rejection agree. */
typedef enum MGLGLSLWordRule {
    KW_ALWAYS = 0,
    KW_ATTR_VARY,
    KW_RES_ALWAYS,
    KW_SWITCH_DEF,
    KW_CASE,
    KW_INVARIANT,
    KW_D120_E300,
    KW_PRECISION,
    KW_FLAT,
    KW_D130_E300,
    KW_NOPERSP,
    KW_SUPERP,
    KW_LAYOUT,
    KW_PACKED,
    KW_ROW_MAJOR,
    KW_RES_D130_E300,
    KW_VOLATILE,
    KW_FP64_SCALAR,
    KW_FP64_MAT,
    KW_PATCH,
    KW_SAMPLE,
    KW_SUBROUTINE,
    KW_MEM_QUAL,
    KW_ATOMIC_UINT,
    KW_RESOURCE,
    KW_BUFFER,
    KW_SHARED,
    KW_PRECISE,
    KW_SAMP_1D,
    KW_SAMP_3D_2DS,
    KW_SAMP_1D_ARR,
    KW_SAMP_2D_RECT,
    KW_SAMP_2D_RECT_IU,
    KW_SAMP_BUFFER,
    KW_SAMP_BUFFER_IU,
    KW_SAMP_2DMS,
    KW_SAMP_2DMS_ARR,
    KW_SAMP_CUBE_ARR,
    KW_IMG_SHADOW,
    KW_IMG_E310,
    KW_IMG_BUFFER,
    KW_IMG_1D,
    KW_IMG_CUBE_ARR,
    KW_IMG_D420_ERES,
    KW_INT64,
} MGLGLSLWordRule;

typedef struct MGLGLSLWordEntry {
    const char *word;
    MGLGLSLWordRule rule;
} MGLGLSLWordEntry;

/* Strictly sorted in ASCII lexicographical order for bsearch(). */
static const MGLGLSLWordEntry kGlslWordTable[] = {
    { "active", KW_RES_D130_E300 },
    { "asm", KW_RES_ALWAYS },
    { "atomic_uint", KW_ATOMIC_UINT },
    { "attribute", KW_ATTR_VARY },
    { "bool", KW_ALWAYS },
    { "break", KW_ALWAYS },
    { "buffer", KW_BUFFER },
    { "bvec2", KW_ALWAYS },
    { "bvec3", KW_ALWAYS },
    { "bvec4", KW_ALWAYS },
    { "case", KW_CASE },
    { "cast", KW_RES_ALWAYS },
    { "centroid", KW_D120_E300 },
    { "class", KW_RES_ALWAYS },
    { "coherent", KW_MEM_QUAL },
    { "common", KW_RES_D130_E300 },
    { "const", KW_ALWAYS },
    { "continue", KW_ALWAYS },
    { "default", KW_SWITCH_DEF },
    { "discard", KW_ALWAYS },
    { "dmat2", KW_FP64_MAT },
    { "dmat2x2", KW_FP64_MAT },
    { "dmat2x3", KW_FP64_MAT },
    { "dmat2x4", KW_FP64_MAT },
    { "dmat3", KW_FP64_MAT },
    { "dmat3x2", KW_FP64_MAT },
    { "dmat3x3", KW_FP64_MAT },
    { "dmat3x4", KW_FP64_MAT },
    { "dmat4", KW_FP64_MAT },
    { "dmat4x2", KW_FP64_MAT },
    { "dmat4x3", KW_FP64_MAT },
    { "dmat4x4", KW_FP64_MAT },
    { "do", KW_ALWAYS },
    { "double", KW_FP64_SCALAR },
    { "dvec2", KW_FP64_SCALAR },
    { "dvec3", KW_FP64_SCALAR },
    { "dvec4", KW_FP64_SCALAR },
    { "else", KW_ALWAYS },
    { "enum", KW_RES_ALWAYS },
    { "extern", KW_RES_ALWAYS },
    { "external", KW_RES_ALWAYS },
    { "false", KW_ALWAYS },
    { "filter", KW_RES_D130_E300 },
    { "fixed", KW_RES_ALWAYS },
    { "flat", KW_FLAT },
    { "float", KW_ALWAYS },
    { "for", KW_ALWAYS },
    { "fvec2", KW_RES_ALWAYS },
    { "fvec3", KW_RES_ALWAYS },
    { "fvec4", KW_RES_ALWAYS },
    { "goto", KW_RES_ALWAYS },
    { "half", KW_RES_ALWAYS },
    { "highp", KW_PRECISION },
    { "hvec2", KW_RES_ALWAYS },
    { "hvec3", KW_RES_ALWAYS },
    { "hvec4", KW_RES_ALWAYS },
    { "if", KW_ALWAYS },
    { "iimage1D", KW_IMG_1D },
    { "iimage1DArray", KW_IMG_1D },
    { "iimage2D", KW_IMG_E310 },
    { "iimage2DArray", KW_IMG_E310 },
    { "iimage2DMS", KW_IMG_D420_ERES },
    { "iimage2DMSArray", KW_IMG_D420_ERES },
    { "iimage2DRect", KW_IMG_D420_ERES },
    { "iimage3D", KW_IMG_E310 },
    { "iimageBuffer", KW_IMG_BUFFER },
    { "iimageCube", KW_IMG_E310 },
    { "iimageCubeArray", KW_IMG_CUBE_ARR },
    { "image1D", KW_IMG_1D },
    { "image1DArray", KW_IMG_1D },
    { "image1DArrayShadow", KW_IMG_SHADOW },
    { "image1DShadow", KW_IMG_SHADOW },
    { "image2D", KW_IMG_E310 },
    { "image2DArray", KW_IMG_E310 },
    { "image2DArrayShadow", KW_IMG_SHADOW },
    { "image2DMS", KW_IMG_D420_ERES },
    { "image2DMSArray", KW_IMG_D420_ERES },
    { "image2DRect", KW_IMG_D420_ERES },
    { "image2DShadow", KW_IMG_SHADOW },
    { "image3D", KW_IMG_E310 },
    { "imageBuffer", KW_IMG_BUFFER },
    { "imageCube", KW_IMG_E310 },
    { "imageCubeArray", KW_IMG_CUBE_ARR },
    { "in", KW_ALWAYS },
    { "inline", KW_RES_ALWAYS },
    { "inout", KW_ALWAYS },
    { "input", KW_RES_ALWAYS },
    { "int", KW_ALWAYS },
    { "int64_t", KW_INT64 },
    { "interface", KW_RES_ALWAYS },
    { "invariant", KW_INVARIANT },
    { "isampler1D", KW_SAMP_1D_ARR },
    { "isampler1DArray", KW_SAMP_1D_ARR },
    { "isampler2D", KW_D130_E300 },
    { "isampler2DArray", KW_D130_E300 },
    { "isampler2DMS", KW_SAMP_2DMS },
    { "isampler2DMSArray", KW_SAMP_2DMS_ARR },
    { "isampler2DRect", KW_SAMP_2D_RECT_IU },
    { "isampler3D", KW_D130_E300 },
    { "isamplerBuffer", KW_SAMP_BUFFER_IU },
    { "isamplerCube", KW_D130_E300 },
    { "isamplerCubeArray", KW_SAMP_CUBE_ARR },
    { "ivec2", KW_ALWAYS },
    { "ivec3", KW_ALWAYS },
    { "ivec4", KW_ALWAYS },
    { "layout", KW_LAYOUT },
    { "long", KW_RES_ALWAYS },
    { "lowp", KW_PRECISION },
    { "mat2", KW_ALWAYS },
    { "mat2x2", KW_D120_E300 },
    { "mat2x3", KW_D120_E300 },
    { "mat2x4", KW_D120_E300 },
    { "mat3", KW_ALWAYS },
    { "mat3x2", KW_D120_E300 },
    { "mat3x3", KW_D120_E300 },
    { "mat3x4", KW_D120_E300 },
    { "mat4", KW_ALWAYS },
    { "mat4x2", KW_D120_E300 },
    { "mat4x3", KW_D120_E300 },
    { "mat4x4", KW_D120_E300 },
    { "mediump", KW_PRECISION },
    { "namespace", KW_RES_ALWAYS },
    { "noinline", KW_RES_ALWAYS },
    { "noperspective", KW_NOPERSP },
    { "out", KW_ALWAYS },
    { "output", KW_RES_ALWAYS },
    { "packed", KW_PACKED },
    { "partition", KW_RES_D130_E300 },
    { "patch", KW_PATCH },
    { "precise", KW_PRECISE },
    { "precision", KW_PRECISION },
    { "public", KW_RES_ALWAYS },
    { "readonly", KW_MEM_QUAL },
    { "resource", KW_RESOURCE },
    { "restrict", KW_MEM_QUAL },
    { "return", KW_ALWAYS },
    { "row_major", KW_ROW_MAJOR },
    { "sample", KW_SAMPLE },
    { "sampler1D", KW_SAMP_1D },
    { "sampler1DArray", KW_SAMP_1D_ARR },
    { "sampler1DArrayShadow", KW_SAMP_1D_ARR },
    { "sampler1DShadow", KW_SAMP_1D },
    { "sampler2D", KW_ALWAYS },
    { "sampler2DArray", KW_D130_E300 },
    { "sampler2DArrayShadow", KW_D130_E300 },
    { "sampler2DMS", KW_SAMP_2DMS },
    { "sampler2DMSArray", KW_SAMP_2DMS_ARR },
    { "sampler2DRect", KW_SAMP_2D_RECT },
    { "sampler2DRectShadow", KW_SAMP_2D_RECT },
    { "sampler2DShadow", KW_SAMP_3D_2DS },
    { "sampler3D", KW_SAMP_3D_2DS },
    { "sampler3DRect", KW_RES_ALWAYS },
    { "samplerBuffer", KW_SAMP_BUFFER },
    { "samplerCube", KW_ALWAYS },
    { "samplerCubeArray", KW_SAMP_CUBE_ARR },
    { "samplerCubeArrayShadow", KW_SAMP_CUBE_ARR },
    { "samplerCubeShadow", KW_D130_E300 },
    { "shared", KW_SHARED },
    { "short", KW_RES_ALWAYS },
    { "sizeof", KW_RES_ALWAYS },
    { "smooth", KW_D130_E300 },
    { "static", KW_RES_ALWAYS },
    { "struct", KW_ALWAYS },
    { "subroutine", KW_SUBROUTINE },
    { "superp", KW_SUPERP },
    { "switch", KW_SWITCH_DEF },
    { "template", KW_RES_ALWAYS },
    { "this", KW_RES_ALWAYS },
    { "true", KW_ALWAYS },
    { "typedef", KW_RES_ALWAYS },
    { "uimage1D", KW_IMG_1D },
    { "uimage1DArray", KW_IMG_1D },
    { "uimage2D", KW_IMG_E310 },
    { "uimage2DArray", KW_IMG_E310 },
    { "uimage2DMS", KW_IMG_D420_ERES },
    { "uimage2DMSArray", KW_IMG_D420_ERES },
    { "uimage2DRect", KW_IMG_D420_ERES },
    { "uimage3D", KW_IMG_E310 },
    { "uimageBuffer", KW_IMG_BUFFER },
    { "uimageCube", KW_IMG_E310 },
    { "uimageCubeArray", KW_IMG_CUBE_ARR },
    { "uint", KW_D130_E300 },
    { "uint64_t", KW_INT64 },
    { "uniform", KW_ALWAYS },
    { "union", KW_RES_ALWAYS },
    { "unsigned", KW_RES_ALWAYS },
    { "usampler1D", KW_SAMP_1D_ARR },
    { "usampler1DArray", KW_SAMP_1D_ARR },
    { "usampler2D", KW_D130_E300 },
    { "usampler2DArray", KW_D130_E300 },
    { "usampler2DMS", KW_SAMP_2DMS },
    { "usampler2DMSArray", KW_SAMP_2DMS_ARR },
    { "usampler2DRect", KW_SAMP_2D_RECT_IU },
    { "usampler3D", KW_D130_E300 },
    { "usamplerBuffer", KW_SAMP_BUFFER_IU },
    { "usamplerCube", KW_D130_E300 },
    { "usamplerCubeArray", KW_SAMP_CUBE_ARR },
    { "using", KW_RES_ALWAYS },
    { "uvec2", KW_D130_E300 },
    { "uvec3", KW_D130_E300 },
    { "uvec4", KW_D130_E300 },
    { "varying", KW_ATTR_VARY },
    { "vec2", KW_ALWAYS },
    { "vec3", KW_ALWAYS },
    { "vec4", KW_ALWAYS },
    { "void", KW_ALWAYS },
    { "volatile", KW_VOLATILE },
    { "while", KW_ALWAYS },
    { "writeonly", KW_MEM_QUAL },
};

typedef struct MGLGLSLWordKey {
    const char *name;
    size_t len;
} MGLGLSLWordKey;

static int glsl_word_cmp(const void *key_ptr, const void *elem_ptr)
{
    const MGLGLSLWordKey *k = (const MGLGLSLWordKey *)key_ptr;
    const MGLGLSLWordEntry *e = (const MGLGLSLWordEntry *)elem_ptr;
    size_t elen = strlen(e->word);
    size_t n = k->len < elen ? k->len : elen;
    int c = memcmp(k->name, e->word, n);
    if (c != 0)
        return c;
    if (k->len < elen)
        return -1;
    if (k->len > elen)
        return 1;
    return 0;
}

MGLGLSLWordKind mglGLSLClassifyWord(const MGLTranslationUnit *tu,
                                    const char *name, size_t len)
{
    if (!name || len == 0)
        return MGL_GLSL_WORD_IDENT;
    MGLGLSLWordKey key = { name, len };
    const MGLGLSLWordEntry *e = (const MGLGLSLWordEntry *)bsearch(
        &key, kGlslWordTable,
        sizeof(kGlslWordTable) / sizeof(kGlslWordTable[0]),
        sizeof(kGlslWordTable[0]), glsl_word_cmp);
    if (!e)
        return MGL_GLSL_WORD_IDENT;

    const uint32_t raw_ver = tu ? tu->version : 0u;
    const int is_es =
        (tu && tu->version_profile &&
         strcmp(tu->version_profile, "es") == 0) ||
        (raw_ver == 100u);
    const int omitted_ver = (raw_ver == 0u);
    const uint32_t ver = omitted_ver ? (is_es ? 100u : 110u) : raw_ver;

    switch (e->rule) {
    case KW_ALWAYS:
        return MGL_GLSL_WORD_KEYWORD;
    case KW_ATTR_VARY:
        return (is_es && ver >= 300u) ? MGL_GLSL_WORD_RESERVED
                                      : MGL_GLSL_WORD_KEYWORD;
    case KW_RES_ALWAYS:
        return MGL_GLSL_WORD_RESERVED;
    case KW_SWITCH_DEF:
        return (is_es ? ver >= 300u : ver >= 130u) ? MGL_GLSL_WORD_KEYWORD
                                                   : MGL_GLSL_WORD_RESERVED;
    case KW_CASE:
        return (is_es ? ver >= 300u : ver >= 130u) ? MGL_GLSL_WORD_KEYWORD
                                                   : MGL_GLSL_WORD_IDENT;
    case KW_INVARIANT:
        return (is_es || omitted_ver || ver >= 120u) ? MGL_GLSL_WORD_KEYWORD
                                                     : MGL_GLSL_WORD_IDENT;
    case KW_D120_E300:
        return (is_es ? ver >= 300u : ver >= 120u) ? MGL_GLSL_WORD_KEYWORD
                                                   : MGL_GLSL_WORD_IDENT;
    case KW_PRECISION:
        if (is_es || omitted_ver || ver >= 130u)
            return MGL_GLSL_WORD_KEYWORD;
        if (ver == 120u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_FLAT:
        if (is_es ? ver >= 300u : ver >= 130u)
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es || omitted_ver)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_D130_E300:
        return (is_es ? ver >= 300u : ver >= 130u) ? MGL_GLSL_WORD_KEYWORD
                                                   : MGL_GLSL_WORD_IDENT;
    case KW_NOPERSP:
        if (!is_es && ver >= 130u)
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SUPERP:
        return (is_es || omitted_ver || ver >= 130u) ? MGL_GLSL_WORD_RESERVED
                                                     : MGL_GLSL_WORD_IDENT;
    case KW_LAYOUT:
        return (is_es ? ver >= 300u
                      : (ver >= 140u || (tu && tu->ext_explicit_attrib_location)))
                   ? MGL_GLSL_WORD_KEYWORD
                   : MGL_GLSL_WORD_IDENT;
    case KW_PACKED:
        return ((!is_es && ver <= 430u) || (is_es && ver < 300u) || omitted_ver)
                   ? MGL_GLSL_WORD_RESERVED
                   : MGL_GLSL_WORD_IDENT;
    case KW_ROW_MAJOR:
        return (!is_es && ver >= 130u && ver <= 430u) ? MGL_GLSL_WORD_RESERVED
                                                      : MGL_GLSL_WORD_IDENT;
    case KW_RES_D130_E300:
        return (is_es ? ver >= 300u : ver >= 130u) ? MGL_GLSL_WORD_RESERVED
                                                   : MGL_GLSL_WORD_IDENT;
    case KW_VOLATILE:
        if (is_es ? ver >= 310u : ver >= 420u)
            return MGL_GLSL_WORD_KEYWORD;
        if (tu && (tu->ext_shader_image_load_store ||
                   tu->ext_shader_storage_buffer_object))
            return MGL_GLSL_WORD_KEYWORD;
        return MGL_GLSL_WORD_RESERVED;
    case KW_FP64_SCALAR:
        if (!is_es && (ver >= 400u || (tu && tu->ext_gpu_shader_fp64)))
            return MGL_GLSL_WORD_KEYWORD;
        return MGL_GLSL_WORD_RESERVED;
    case KW_FP64_MAT:
        if (!is_es && (ver >= 400u || (tu && tu->ext_gpu_shader_fp64)))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 310u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_PATCH:
        if ((is_es ? ver >= 320u : ver >= 400u) ||
            (tu && tu->ext_tessellation_shader))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMPLE:
        if ((is_es ? ver >= 320u : ver >= 400u) || (tu && tu->ext_gpu_shader5))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SUBROUTINE:
        if (!is_es && (ver >= 400u || (tu && tu->ext_shader_subroutine)))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_MEM_QUAL:
        if ((is_es ? ver >= 310u : ver >= 420u) ||
            (tu && (tu->ext_shader_image_load_store ||
                    tu->ext_shader_storage_buffer_object)))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_ATOMIC_UINT:
        if ((is_es ? ver >= 310u : ver >= 420u) ||
            (tu && tu->ext_shader_atomic_counters))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_RESOURCE:
        return (is_es ? ver >= 300u : ver >= 420u) ? MGL_GLSL_WORD_RESERVED
                                                   : MGL_GLSL_WORD_IDENT;
    case KW_BUFFER:
        if ((is_es ? ver >= 310u : ver >= 430u) ||
            (tu && tu->ext_shader_storage_buffer_object))
            return MGL_GLSL_WORD_KEYWORD;
        return MGL_GLSL_WORD_IDENT;
    case KW_SHARED:
        if ((is_es ? ver >= 310u : ver >= 430u) ||
            (tu && tu->ext_compute_shader))
            return MGL_GLSL_WORD_KEYWORD;
        return MGL_GLSL_WORD_IDENT;
    case KW_PRECISE:
        if ((is_es ? ver >= 320u : ver >= 400u) || (tu && tu->ext_gpu_shader5))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver == 310u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMP_1D:
        return is_es ? MGL_GLSL_WORD_RESERVED : MGL_GLSL_WORD_KEYWORD;
    case KW_SAMP_3D_2DS:
        if (!is_es || ver >= 300u)
            return MGL_GLSL_WORD_KEYWORD;
        return MGL_GLSL_WORD_RESERVED;
    case KW_SAMP_1D_ARR:
        if (!is_es && ver >= 130u)
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMP_2D_RECT:
        if (!is_es && (ver >= 140u || (tu && tu->ext_texture_rectangle)))
            return MGL_GLSL_WORD_KEYWORD;
        return MGL_GLSL_WORD_RESERVED;
    case KW_SAMP_2D_RECT_IU:
        if (!is_es && ver >= 140u)
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMP_BUFFER:
        if ((is_es ? ver >= 320u : ver >= 140u) ||
            (tu && tu->ext_texture_buffer_object))
            return MGL_GLSL_WORD_KEYWORD;
        if ((is_es && ver >= 300u) || (!is_es && ver == 130u))
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMP_BUFFER_IU:
        if ((is_es ? ver >= 320u : ver >= 140u) ||
            (tu && tu->ext_texture_buffer_object))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMP_2DMS:
        if (is_es ? ver >= 310u : ver >= 150u)
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMP_2DMS_ARR:
        if (is_es ? ver >= 320u : ver >= 150u)
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 300u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_SAMP_CUBE_ARR:
        if ((is_es ? ver >= 320u : ver >= 400u) ||
            (tu && tu->ext_texture_cube_map_array))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 310u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_IMG_SHADOW:
        return (!is_es && ver >= 130u && ver <= 410u) ? MGL_GLSL_WORD_RESERVED
                                                      : MGL_GLSL_WORD_IDENT;
    case KW_IMG_E310:
        if ((is_es ? ver >= 310u : ver >= 420u) ||
            (tu && tu->ext_shader_image_load_store))
            return MGL_GLSL_WORD_KEYWORD;
        if ((is_es && ver >= 300u) || (!is_es && ver >= 130u))
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_IMG_BUFFER:
        if ((is_es ? ver >= 320u : ver >= 420u) ||
            (tu && tu->ext_shader_image_load_store))
            return MGL_GLSL_WORD_KEYWORD;
        if ((is_es && ver >= 300u) || (!is_es && ver >= 130u))
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_IMG_1D:
        if (!is_es && (ver >= 420u || (tu && tu->ext_shader_image_load_store)))
            return MGL_GLSL_WORD_KEYWORD;
        if ((is_es && ver >= 300u) || (!is_es && ver >= 130u))
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_IMG_CUBE_ARR:
        if ((is_es ? ver >= 320u : ver >= 420u) ||
            (tu && tu->ext_shader_image_load_store))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 310u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_IMG_D420_ERES:
        if (!is_es && (ver >= 420u || (tu && tu->ext_shader_image_load_store)))
            return MGL_GLSL_WORD_KEYWORD;
        if (is_es && ver >= 310u)
            return MGL_GLSL_WORD_RESERVED;
        return MGL_GLSL_WORD_IDENT;
    case KW_INT64:
        return (tu && (tu->ext_gpu_shader_int64 || tu->ext_bindless_texture))
                   ? MGL_GLSL_WORD_KEYWORD
                   : MGL_GLSL_WORD_IDENT;
    }
    return MGL_GLSL_WORD_IDENT;
}

static int at_keyword(MGLParser *p, const char *s)
{
    size_t n = strlen(s);
    const MGLGLSLToken *t = tk(p, 0);
    return t->kind == MGLGLSL_TOK_IDENT &&
           n == (size_t)(t->end - t->start) &&
           memcmp(p->ts->src + t->start, s, n) == 0 &&
           mglGLSLClassifyWord(p->tu, s, n) == MGL_GLSL_WORD_KEYWORD;
}

static int eat_keyword(MGLParser *p, const char *s)
{
    if (at_keyword(p, s)) {
        advance(p);
        return 1;
    }
    return 0;
}


/* Identifier text at a lookahead offset (subroutine needs one token of
 * lookahead to tell its three forms apart). */
static int at_ident_off(MGLParser *p, uint32_t off, const char *s)
{
    size_t n = strlen(s);
    const MGLGLSLToken *t = tk(p, off);
    return t->kind == MGLGLSL_TOK_IDENT &&
           n == (size_t)(t->end - t->start) &&
           memcmp(p->ts->src + t->start, s, n) == 0;
}


/* A single punctuation token at a lookahead offset. */
static int ops_at_off(MGLParser *p, uint32_t off, const char *s)
{
    size_t len = strlen(s);
    const MGLGLSLToken *t = tk(p, (int)off);
    return t->kind == MGLGLSL_TOK_PUNCT &&
           len == (size_t)(t->end - t->start) &&
           memcmp(p->ts->src + t->start, s, len) == 0;
}

/* GLSL 4.0 subroutine table helpers (tu->subroutine_types). */
static MGLSubroutineType *subroutine_type_get(MGLParser *p, const char *name,
                                              int create)
{
    if (!p || !name) return NULL;
    for (uint32_t i = 0; i < p->tu->subroutine_type_count; i++) {
        if (strcmp(p->tu->subroutine_types[i].name, name) == 0) {
            return &p->tu->subroutine_types[i];
        }
    }
    if (!create) return NULL;
    if (p->tu->subroutine_type_count >= p->tu->subroutine_type_cap) {
        uint32_t nc = p->tu->subroutine_type_cap ? p->tu->subroutine_type_cap * 2 : 8;
        MGLSubroutineType *nt = (MGLSubroutineType *)realloc(
            p->tu->subroutine_types, nc * sizeof(*nt));
        if (!nt) return NULL;
        memset(nt + p->tu->subroutine_type_cap, 0,
               (nc - p->tu->subroutine_type_cap) * sizeof(*nt));
        p->tu->subroutine_types = nt;
        p->tu->subroutine_type_cap = nc;
    }
    MGLSubroutineType *st = &p->tu->subroutine_types[p->tu->subroutine_type_count++];
    memset(st, 0, sizeof(*st));
    st->name = strdup(name);
    return st;
}

static void subroutine_type_add_name(MGLSubroutineType *st,
                                     char ***list, uint32_t *count,
                                     uint32_t *cap, const char *name)
{
    if (!st || !name) return;
    for (uint32_t i = 0; i < *count; i++) {
        if (strcmp((*list)[i], name) == 0) return;
    }
    if (*count >= *cap) {
        uint32_t nc = *cap ? *cap * 2 : 4;
        char **nl = (char **)realloc(*list, nc * sizeof(char *));
        if (!nl) return;
        *list = nl;
        *cap = nc;
    }
    (*list)[(*count)++] = strdup(name);
}


/* `layout(...) subroutine ...` puts the subroutine keyword after the layout
 * clause, so the TU loop's own test never sees it.  Consume the clause when a
 * `subroutine` follows it and hand back the `location = N` the clause named
 * (via *out_location, -1 when absent) and the `index = N` an implementation
 * was given (via *out_index, -1 when absent; GLSL 4.60 §6.1.2 lets a
 * subroutine function reserve an explicit index). */
static int skip_layout_before_subroutine(MGLParser *p, int *out_location,
                                         int *out_index)
{
    *out_location = -1;
    *out_index = -1;
    if (!at_ident(p, "layout")) {
        return -1;
    }
    uint32_t i = 1;
    if (!ops_at_off(p, i, "(")) {
        return -1;
    }
    int depth = 0;
    for (;;) {
        if (tk(p, (int)i)->kind == MGLGLSL_TOK_END) {
            return -1;
        }
        if (ops_at_off(p, i, "(")) {
            depth++;
        } else if (ops_at_off(p, i, ")")) {
            depth--;
            if (depth == 0) {
                i++;
                break;
            }
        }
        i++;
    }
    if (!at_ident_off(p, i, "subroutine")) {
        return -1;
    }
    /* Only `location = N` and `index = N` matter here; anything else is
     * ignored.  The '=' is checked so a nested `location`/`index` appearing as
     * some other layout value (e.g. inside a braced list) is not mistaken for
     * the one we want. */
    for (uint32_t k = 0; k < i; k++) {
        int is_location = at_ident_off(p, k, "location");
        int is_index = at_ident_off(p, k, "index");
        if (!is_location && !is_index) continue;
        if (!ops_at_off(p, k + 1, "=")) continue;
        const MGLGLSLToken *num = tk(p, (int)k + 2);
        /* GLSL 4.60 §4.4: location/index must be an integral constant
         * expression.  CTS exercises `layout(index = x)` (a variable) and
         * `layout(location = i)` (a const int): both are compile errors, not
         * "ignore the clause and continue". */
        if (num->kind != MGLGLSL_TOK_INT) {
            parse_error(p,
                        "layout(%s = ...) requires an integral constant "
                        "expression at line %u",
                        is_location ? "location" : "index", tk_line(p));
            for (uint32_t adv = 0; adv < i; adv++) advance(p);
            return -2;
        }
        int value = (int)strtol(p->ts->src + num->start, NULL, 0);
        if (is_location) {
            *out_location = value;
        } else {
            *out_index = value;
        }
    }
    for (uint32_t k = 0; k < i; k++) {
        advance(p);
    }
    return 0;
}

/* KHR_blend_equation_advanced fragment output qualifiers, in
 * mglAdvancedBlendEquationIndex order. */
static const char *const kBlendSupportQualifiers[MGL_AST_BLEND_SUPPORT_EQUATION_COUNT] = {
    "blend_support_multiply",      "blend_support_screen",
    "blend_support_overlay",       "blend_support_darken",
    "blend_support_lighten",       "blend_support_colordodge",
    "blend_support_colorburn",     "blend_support_hardlight",
    "blend_support_softlight",     "blend_support_difference",
    "blend_support_exclusion",     "blend_support_hsl_hue",
    "blend_support_hsl_saturation", "blend_support_hsl_color",
    "blend_support_hsl_luminosity",
};

/* MGL_AST_BLEND_SUPPORT_* bits for a blend_support_* identifier, 0 otherwise. */
static uint32_t blend_support_layout_bits(const char *s, size_t n)
{
    if (n == 27 && memcmp(s, "blend_support_all_equations", 27) == 0)
        return MGL_AST_BLEND_SUPPORT_ALL;
    for (uint32_t i = 0; i < MGL_AST_BLEND_SUPPORT_EQUATION_COUNT; i++) {
        const char *q = kBlendSupportQualifiers[i];
        if (strlen(q) == n && memcmp(s, q, n) == 0)
            return 1u << i;
    }
    return 0u;
}

static int at_num(MGLParser *p)
{
    MGLGLSLTokenKind k = (MGLGLSLTokenKind)tk(p, 0)->kind;
    return k == MGLGLSL_TOK_INT || k == MGLGLSL_TOK_UINT ||
           k == MGLGLSL_TOK_FLOAT || k == MGLGLSL_TOK_DOUBLE ||
           k == MGLGLSL_TOK_INT64 || k == MGLGLSL_TOK_UINT64;
}

static int at_int_num(MGLParser *p)
{
    MGLGLSLTokenKind k = (MGLGLSLTokenKind)tk(p, 0)->kind;
    return k == MGLGLSL_TOK_INT || k == MGLGLSL_TOK_UINT;
}

static int eat_punct(MGLParser *p, const char *s)
{
    if (ops_at(p, s)) {
        int i;
        for (i = 0; i < (int)strlen(s); i++) {
            advance(p);
        }
        return 1;
    }
    return 0;
}

static int eat_ident(MGLParser *p, const char *s)
{
    if (at_ident(p, s)) {
        advance(p);
        return 1;
    }
    return 0;
}

static uint32_t eat_precision_qualifier(MGLParser *p)
{
    if (eat_ident(p, "lowp")) {
        return MGL_AST_PRECISION_LOWP;
    }
    if (eat_ident(p, "mediump")) {
        return MGL_AST_PRECISION_MEDIUMP;
    }
    if (eat_ident(p, "highp")) {
        return MGL_AST_PRECISION_HIGHP;
    }
    return MGL_AST_PRECISION_NONE;
}

#define expect_punct(p, s) (expect_punct_impl(p, s, __LINE__))
static int expect_punct_impl(MGLParser *p, const char *s, int caller)
{
    (void)caller;
    if (eat_punct(p, s)) {
        return 1;
    }
    parse_error(p, "expected '%s' at line %u", s, tk_line(p));
    return 0;
}

static char *dup_token_text(MGLParser *p, const MGLGLSLToken *t)
{
    size_t n = t->end - t->start;
    char *s = (char *)malloc(n + 1);
    if (s) {
        memcpy(s, p->ts->src + t->start, n);
        s[n] = '\0';
    }
    return s;
}

static char *dup_current(MGLParser *p)
{
    return dup_token_text(p, tk(p, 0));
}

static double cur_double(MGLParser *p)
{
    MGLGLSLexer lx;
    mglGLSLexerInit(&lx, p->ts->src, p->ts->src_len);
    double v = 0;
    mglGLSLexerLiteral(&lx, tk(p, 0), &v);
    return v;
}

static uint64_t cur_u64(MGLParser *p)
{
    const MGLGLSLToken *t = tk(p, 0);
    return (uint64_t)strtoull(p->ts->src + t->start, NULL, 0);
}

/* ----------------------------------------------------------------- */
/* Forward declarations                                               */
/* ----------------------------------------------------------------- */
/* ----------------------------------------------------------------- */

static MGLExpr *parse_expression(MGLParser *p);
static MGLExpr *parse_assignment(MGLParser *p);
static MGLExpr *parse_initializer(MGLParser *p);
static MGLStmt *parse_statement(MGLParser *p);
static MGLDecl *parse_declaration(MGLParser *p);
static int at_decl_start(MGLParser *p);
static void free_expr(MGLExpr *e);
static void free_stmt(MGLStmt *s);
static void free_decl(MGLDecl *d);
static void free_type_spec(MGLTypeSpec *ts);

/* ----------------------------------------------------------------- */
/* Types                                                              */
/* ----------------------------------------------------------------- */

static MGLTypeSpec *parse_type_spec(MGLParser *p)
{
    if (!at_any_ident(p)) {
        parse_error(p, "expected type at line %u", tk_line(p));
        return NULL;
    }
    const MGLGLSLToken *t = tk(p, 0);
    size_t n = (size_t)(t->end - t->start);
    const char *s = p->ts->src + t->start;

    MGLTypeSpec *ts = (MGLTypeSpec *)calloc(1, sizeof(*ts));
    if (!ts) {
        return NULL;
    }
    ts->base = MGL_AST_TYPE_FLOAT;

    const int is_kw =
        (mglGLSLClassifyWord(p->tu, s, n) == MGL_GLSL_WORD_KEYWORD);
#define TY(k) (is_kw && (n == strlen(k)) && memcmp(s, k, n) == 0)
    if (TY("void")) {
        ts->base = MGL_AST_TYPE_VOID;
    } else if (TY("bool")) {
        ts->base = MGL_AST_TYPE_BOOL;
    } else if (TY("int")) {
        ts->base = MGL_AST_TYPE_INT;
    } else if (TY("uint")) {
        ts->base = MGL_AST_TYPE_UINT;
    } else if (TY("float")) {
        ts->base = MGL_AST_TYPE_FLOAT;
    } else if (TY("double")) {
        ts->base = MGL_AST_TYPE_DOUBLE;
    } else if (TY("int64_t")) {
        ts->base = MGL_AST_TYPE_INT64;
    } else if (TY("uint64_t")) {
        ts->base = MGL_AST_TYPE_UINT64;
    } else if (TY("atomic_uint")) {
        ts->base = MGL_AST_TYPE_ATOMIC_UINT;
    } else if (is_kw &&
               ((n >= 7 && memcmp(s, "sampler", 7) == 0) ||
                (n >= 8 && memcmp(s, "isampler", 8) == 0) ||
                (n >= 8 && memcmp(s, "usampler", 8) == 0))) {
        ts->base = MGL_AST_TYPE_SAMPLER;
        ts->name = dup_token_text(p, t);
    } else if (is_kw &&
               ((n >= 6 && memcmp(s, "iimage", 6) == 0) ||
                (n >= 6 && memcmp(s, "uimage", 6) == 0) ||
                (n >= 5 && memcmp(s, "image", 5) == 0))) {
        ts->base = MGL_AST_TYPE_IMAGE;
        ts->name = dup_token_text(p, t);
    } else if (is_kw && n == 4 && s[0] == 'v' && s[1] == 'e' && s[2] == 'c' &&
               s[3] >= '2' && s[3] <= '4') {
        ts->vec_size = s[3] - '0';
    } else if (is_kw && n == 5 && (s[0] == 'i' || s[0] == 'u' || s[0] == 'b' ||
                                   s[0] == 'd') &&
               s[1] == 'v' && s[2] == 'e' && s[3] == 'c' &&
               s[4] >= '2' && s[4] <= '4') {
        if (s[0] == 'i') {
            ts->base = MGL_AST_TYPE_INT;
        } else if (s[0] == 'u') {
            ts->base = MGL_AST_TYPE_UINT;
        } else if (s[0] == 'b') {
            ts->base = MGL_AST_TYPE_BOOL;
        } else {
            ts->base = MGL_AST_TYPE_DOUBLE;
        }
        ts->vec_size = s[4] - '0';
    } else if (is_kw && n == 4 && s[0] == 'm' && s[1] == 'a' && s[2] == 't' &&
               s[3] >= '2' && s[3] <= '4') {
        ts->mat_cols = ts->mat_rows = s[3] - '0';
    } else if (is_kw && n == 6 && s[0] == 'm' && s[1] == 'a' && s[2] == 't' &&
               s[3] >= '2' && s[3] <= '4' && s[4] == 'x' &&
               s[5] >= '2' && s[5] <= '4') {
        ts->mat_cols = s[3] - '0';
        ts->mat_rows = s[5] - '0';
    } else if (is_kw && n == 5 && s[0] == 'd' && s[1] == 'm' && s[2] == 'a' &&
               s[3] == 't' && s[4] >= '2' && s[4] <= '4') {
        ts->base = MGL_AST_TYPE_DOUBLE;
        ts->mat_cols = ts->mat_rows = s[4] - '0';
    } else if (is_kw && n == 7 && s[0] == 'd' && s[1] == 'm' && s[2] == 'a' &&
               s[3] == 't' && s[4] >= '2' && s[4] <= '4' && s[5] == 'x' &&
               s[6] >= '2' && s[6] <= '4') {
        ts->base = MGL_AST_TYPE_DOUBLE;
        ts->mat_cols = s[4] - '0';
        ts->mat_rows = s[6] - '0';
    } else {
        ts->base = MGL_AST_TYPE_STRUCT;
        ts->name = dup_token_text(p, t);
    }
    advance(p);
    return ts;
}

/* ------------------------------------------------------------------ */
/* Expressions                                                         */
/* ------------------------------------------------------------------ */

static int eval_const_int(MGLParser *p, const MGLExpr *e, int64_t *value);
static int eval_type_length(MGLParser *p, const MGLExpr *e, uint32_t *len);
static int lookup_array_len(const MGLParser *p, const char *name, uint32_t *len);
static MGLExpr *parse_expression(MGLParser *p);

static void record_const_int(MGLParser *p, const char *name, int64_t value)
{
    if (!p || !name) return;
    size_t n = strlen(name);
    if (n == 0 || n >= 64) {
        parse_error(p, "compile-time constant name is too long");
        return;
    }
    for (uint32_t i = 0; i < p->const_count; i++) {
        if (strcmp(p->const_names[i], name) == 0) {
            p->const_vals[i] = value;
            return;
        }
    }
    if (p->const_count >= p->const_cap) {
        uint32_t nc = p->const_cap ? p->const_cap * 2 : 64;
        char (*nn)[64] = MGL_P_REALLOC(p->const_names, nc * sizeof(*nn));
        int64_t *nv = MGL_P_REALLOC(p->const_vals, nc * sizeof(*nv));
        if (!nn || !nv) {
            parse_error(p, "out of memory tracking constants");
            return;
        }
        p->const_names = nn;
        p->const_vals = nv;
        p->const_cap = nc;
    }
    memcpy(p->const_names[p->const_count], name, n + 1);
    p->const_vals[p->const_count++] = value;
}

static void record_var_type(MGLParser *p, const char *name,
                            const MGLTypeSpec *t, const char *struct_type)
{
    if (!p || !name || !t) return;
    size_t n = strlen(name);
    if (n == 0 || n >= 64) {
        parse_error(p, "variable name is too long");
        return;
    }
    for (uint32_t i = 0; i < p->var_type_count; i++) {
        if (strcmp(p->var_types[i].name, name) == 0) {
            p->var_types[i].vec_size = t->vec_size;
            p->var_types[i].mat_cols = t->mat_cols;
            p->var_types[i].mat_rows = t->mat_rows;
            if (struct_type) {
                strncpy(p->var_types[i].struct_type, struct_type,
                        sizeof(p->var_types[i].struct_type) - 1);
            } else {
                p->var_types[i].struct_type[0] = '\0';
            }
            return;
        }
    }
    if (p->var_type_count >= p->var_type_cap) {
        uint32_t nc = p->var_type_cap ? p->var_type_cap * 2 : 128;
        __typeof__(p->var_types) nv =
            MGL_P_REALLOC(p->var_types, nc * sizeof(*p->var_types));
        if (!nv) {
            parse_error(p, "out of memory tracking variable types");
            return;
        }
        p->var_types = nv;
        p->var_type_cap = nc;
    }
    memcpy(p->var_types[p->var_type_count].name, name, n + 1);
    p->var_types[p->var_type_count].vec_size = t->vec_size;
    p->var_types[p->var_type_count].mat_cols = t->mat_cols;
    p->var_types[p->var_type_count].mat_rows = t->mat_rows;
    if (struct_type) {
        strncpy(p->var_types[p->var_type_count].struct_type, struct_type,
                sizeof(p->var_types[p->var_type_count].struct_type) - 1);
    } else {
        p->var_types[p->var_type_count].struct_type[0] = '\0';
    }
    p->var_type_count++;
}

static void record_member_type(MGLParser *p, const char *path,
                               const MGLTypeSpec *t)
{
    if (!p || !path || !t) return;
    size_t n = strlen(path);
    if (n == 0 || n >= 96) {
        parse_error(p, "member path is too long");
        return;
    }
    for (uint32_t i = 0; i < p->member_type_count; i++) {
        if (strcmp(p->member_paths[i], path) == 0) {
            p->member_vec[i] = t->vec_size;
            p->member_mat_cols[i] = t->mat_cols;
            p->member_mat_rows[i] = t->mat_rows;
            return;
        }
    }
    if (p->member_type_count >= p->member_cap) {
        uint32_t nc = p->member_cap ? p->member_cap * 2 : 128;
        char (*np)[96] = MGL_P_REALLOC(p->member_paths, nc * sizeof(*np));
        int *mv = MGL_P_REALLOC(p->member_vec, nc * sizeof(*mv));
        int *mc = MGL_P_REALLOC(p->member_mat_cols, nc * sizeof(*mc));
        int *mr = MGL_P_REALLOC(p->member_mat_rows, nc * sizeof(*mr));
        if (!np || !mv || !mc || !mr) {
            parse_error(p, "out of memory tracking member types");
            return;
        }
        p->member_paths = np;
        p->member_vec = mv;
        p->member_mat_cols = mc;
        p->member_mat_rows = mr;
        p->member_cap = nc;
    }
    memcpy(p->member_paths[p->member_type_count], path, n + 1);
    p->member_vec[p->member_type_count] = t->vec_size;
    p->member_mat_cols[p->member_type_count] = t->mat_cols;
    p->member_mat_rows[p->member_type_count] = t->mat_rows;
    p->member_type_count++;
}

static int lookup_member_type(const MGLParser *p, const char *path,
                              int *vec_size, int *mat_cols, int *mat_rows)
{
    if (!p || !path) return 0;
    for (uint32_t i = 0; i < p->member_type_count; i++) {
        if (strcmp(p->member_paths[i], path) == 0) {
            if (vec_size) *vec_size = p->member_vec[i];
            if (mat_cols) *mat_cols = p->member_mat_cols[i];
            if (mat_rows) *mat_rows = p->member_mat_rows[i];
            return 1;
        }
    }
    return 0;
}

static void record_struct_member_lens(MGLParser *p, const char *prefix,
                                      MGLDecl **members, uint32_t count)
{
    if (!p || !prefix || !members) return;
    for (uint32_t i = 0; i < count; i++) {
        for (MGLDecl *m = members[i]; m; m = m->next_declarator) {
            if (!m->name || !m->type) continue;
            char path[96];
            int written = snprintf(path, sizeof(path), "%s.%s", prefix,
                                   m->name);
            if (written < 0 || (size_t)written >= sizeof(path)) {
                parse_error(p, "member path is too long");
                continue;
            }
            record_member_type(p, path, m->type);
        }
    }
}

static int lookup_var_type(const MGLParser *p, const char *name,
                           int *vec_size, int *mat_cols, int *mat_rows,
                           char struct_type[64])
{
    if (!p || !name) return 0;
    for (uint32_t i = 0; i < p->var_type_count; i++) {
        if (strcmp(p->var_types[i].name, name) == 0) {
            if (vec_size) *vec_size = p->var_types[i].vec_size;
            if (mat_cols) *mat_cols = p->var_types[i].mat_cols;
            if (mat_rows) *mat_rows = p->var_types[i].mat_rows;
            if (struct_type) {
                strncpy(struct_type, p->var_types[i].struct_type, 63);
                struct_type[63] = '\0';
            }
            return 1;
        }
    }
    return 0;
}

static uint32_t swizzle_component_count(const char *field)
{
    if (!field || !field[0]) return 0;
    if (field[0] >= '0' && field[0] <= '3') {
        uint32_t n = 0;
        for (const char *c = field; *c >= '0' && *c <= '3'; c++) n++;
        return n;
    }
    uint32_t n = 0;
    for (const char *c = field; *c; c++) {
        if (*c == 'x' || *c == 'y' || *c == 'z' || *c == 'w' ||
            *c == 'r' || *c == 'g' || *c == 'b' || *c == 'a' ||
            *c == 's' || *c == 't' || *c == 'p' || *c == 'q')
            n++;
        else
            return 0;
    }
    return n;
}

static int expr_var_type(const MGLParser *p, const MGLExpr *e,
                         int *vec_size, int *mat_cols, int *mat_rows)
{
    if (!p || !e) return 0;
    switch (e->kind) {
    case MGL_EXPR_VAR_REF: {
        char st[64] = {0};
        if (!lookup_var_type(p, e->u.var_ref.name, vec_size, mat_cols, mat_rows, st))
            return 0;
        if (mat_cols && *mat_cols > 0) return 1;
        if (vec_size && *vec_size > 0) return 1;
        return 0;
    }
    case MGL_EXPR_MEMBER: {
        if (!e->u.member.field) return 0;
        uint32_t swz = swizzle_component_count(e->u.member.field);
        if (swz) {
            if (vec_size) *vec_size = (int)swz;
            if (mat_cols) *mat_cols = 0;
            if (mat_rows) *mat_rows = 0;
            return 1;
        }
        char path[96];
        const MGLExpr *root = e->u.member.object;
        if (root && root->kind == MGL_EXPR_INDEX &&
            root->u.index.object &&
            root->u.index.object->kind == MGL_EXPR_VAR_REF) {
            root = root->u.index.object;
        }
        if (root && root->kind == MGL_EXPR_VAR_REF) {
            char st[64] = {0};
            lookup_var_type(p, root->u.var_ref.name,
                            NULL, NULL, NULL, st);
            if (st[0]) {
                snprintf(path, sizeof(path), "%s.%s", st, e->u.member.field);
                if (lookup_member_type(p, path, vec_size, mat_cols, mat_rows))
                    return 1;
            }
            snprintf(path, sizeof(path), "%s.%s",
                     root->u.var_ref.name, e->u.member.field);
            if (lookup_member_type(p, path, vec_size, mat_cols, mat_rows))
                return 1;
        }
        return 0;
    }
    case MGL_EXPR_INDEX: {
        int vc = 0, mc = 0, mr = 0;
        if (!expr_var_type(p, e->u.index.object, &vc, &mc, &mr)) return 0;
        if (mc > 0) {
            if (vec_size) *vec_size = mr;
            if (mat_cols) *mat_cols = 0;
            if (mat_rows) *mat_rows = 0;
            return 1;
        }
        if (vc > 0) {
            if (vec_size) *vec_size = 1;
            if (mat_cols) *mat_cols = 0;
            if (mat_rows) *mat_rows = 0;
            return 1;
        }
        return 0;
    }
    case MGL_EXPR_BINARY:
        if (e->u.binary.op != MGL_OP_MUL) return 0;
        {
            int lvc = 0, lmc = 0, lmr = 0;
            int rvc = 0, rmc = 0, rmr = 0;
            if (!expr_var_type(p, e->u.binary.lhs, &lvc, &lmc, &lmr) ||
                !expr_var_type(p, e->u.binary.rhs, &rvc, &rmc, &rmr))
                return 0;
            if (lmc > 0 && rmc > 0 && lmc == rmr) {
                if (vec_size) *vec_size = 0;
                if (mat_cols) *mat_cols = rmc;
                if (mat_rows) *mat_rows = lmr;
                return 1;
            }
            if (lvc > 0 && rvc > 0) {
                if (vec_size) *vec_size = lvc;
                if (mat_cols) *mat_cols = 0;
                if (mat_rows) *mat_rows = 0;
                return 1;
            }
            return 0;
        }
    case MGL_EXPR_CALL: {
        if (!e->u.call.name) return 0;
        if (strcmp(e->u.call.name, "outerProduct") == 0 &&
            e->u.call.arg_count == 2) {
            int lvc = 0, rvc = 0;
            if (!expr_var_type(p, e->u.call.args[0], &lvc, NULL, NULL) ||
                !expr_var_type(p, e->u.call.args[1], &rvc, NULL, NULL) ||
                lvc <= 0 || rvc <= 0)
                return 0;
            if (vec_size) *vec_size = 0;
            if (mat_cols) *mat_cols = rvc;
            if (mat_rows) *mat_rows = lvc;
            return 1;
        }
        return 0;
    }
    default:
        return 0;
    }
}

static int eval_type_length(MGLParser *p, const MGLExpr *e, uint32_t *len)
{
    if (!p || !e || !len) return 0;
    const MGLExpr *target = e;
    if (e->kind == MGL_EXPR_CALL && e->u.call.name &&
        strcmp(e->u.call.name, "__mgl_array_length") == 0 &&
        e->u.call.arg_count == 1) {
        target = e->u.call.args[0];
    }
    if (target->kind == MGL_EXPR_VAR_REF) {
        uint32_t alen = 0;
        if (lookup_array_len(p, target->u.var_ref.name, &alen)) {
            *len = alen;
            return 1;
        }
        if (strcmp(target->u.var_ref.name, "gl_Position") == 0 ||
            strcmp(target->u.var_ref.name, "gl_ClipDistance") == 0 ||
            strcmp(target->u.var_ref.name, "gl_CullDistance") == 0) {
            *len = 4; return 1;
        }
        if (strcmp(target->u.var_ref.name, "gl_PointCoord") == 0) {
            *len = 2; return 1;
        }
        if (strcmp(target->u.var_ref.name, "gl_TessCoord") == 0) {
            *len = 3; return 1;
        }
        if (strcmp(target->u.var_ref.name, "gl_SamplePosition") == 0) {
            *len = 2; return 1;
        }
    }
    int vc = 0, mc = 0, mr = 0;
    if (expr_var_type(p, target, &vc, &mc, &mr)) {
        if (mc > 0) { *len = (uint32_t)mc; return 1; }
        if (vc > 0) { *len = (uint32_t)vc; return 1; }
    }
    return 0;
}

static void record_array_len(MGLParser *p, const char *name, uint32_t len)
{
    if (!p || !name || len == 0) return;
    size_t n = strlen(name);
    if (n == 0 || n >= 64) {
        parse_error(p, "array name is too long");
        return;
    }
    for (uint32_t i = 0; i < p->array_count; i++) {
        if (strcmp(p->array_names[i], name) == 0) {
            p->array_lens[i] = len;
            return;
        }
    }
    if (p->array_count >= p->array_cap) {
        uint32_t nc = p->array_cap ? p->array_cap * 2 : 64;
        char (*nn)[64] = MGL_P_REALLOC(p->array_names, nc * sizeof(*nn));
        uint32_t *nl = MGL_P_REALLOC(p->array_lens, nc * sizeof(*nl));
        if (!nn || !nl) {
            parse_error(p, "out of memory tracking arrays");
            return;
        }
        p->array_names = nn;
        p->array_lens = nl;
        p->array_cap = nc;
    }
    memcpy(p->array_names[p->array_count], name, n + 1);
    p->array_lens[p->array_count++] = len;
}

static void record_struct_name(MGLParser *p, const char *name)
{
    if (!p || !name) return;
    size_t n = strlen(name);
    if (n == 0 || n >= 64) {
        parse_error(p, "struct type name is too long");
        return;
    }
    for (uint32_t i = 0; i < p->struct_count; i++) {
        if (strcmp(p->struct_names[i], name) == 0) {
            return;
        }
    }
    if (p->struct_count >= p->struct_cap) {
        uint32_t nc = p->struct_cap ? p->struct_cap * 2 : 64;
        char (*nn)[64] = MGL_P_REALLOC(p->struct_names, nc * sizeof(*nn));
        if (!nn) {
            parse_error(p, "out of memory tracking struct type names");
            return;
        }
        p->struct_names = nn;
        p->struct_cap = nc;
    }
    memcpy(p->struct_names[p->struct_count], name, n + 1);
    p->struct_count++;
}

static int is_struct_type_name(MGLParser *p, const char *name)
{
    if (!p || !name) return 0;
    for (uint32_t i = 0; i < p->struct_count; i++) {
        if (strcmp(p->struct_names[i], name) == 0) {
            return 1;
        }
    }
    return 0;
}

static int lookup_builtin_const_int(const char *name, int64_t *value)
{
    /* GLSL §7.3 implementation-dependent constants used in array extents.
     * Values must match glm_params / glGet / AIR builtin folding. */
    static const struct {
        const char *name;
        int64_t value;
    } builtins[] = {
        /* Image limits must match glm_params / glGet (GLSL 4.60 §7.3). */
        { "gl_MaxImageUnits", 16 },
        { "gl_MaxImageSamples", 4 },
        { "gl_MaxVertexImageUniforms", 16 },
        { "gl_MaxTessControlImageUniforms", 16 },
        { "gl_MaxTessEvaluationImageUniforms", 16 },
        { "gl_MaxGeometryImageUniforms", 16 },
        { "gl_MaxFragmentImageUniforms", 16 },
        { "gl_MaxComputeImageUniforms", 16 },
        { "gl_MaxComputeUniformComponents", 1024 },
        { "gl_MaxComputeTextureImageUnits", 32 },
        { "gl_MaxComputeAtomicCounters", 8 },
        { "gl_MaxComputeAtomicCounterBuffers", 8 },
        { "gl_MaxCombinedImageUniforms", 80 },
        { "gl_MaxCombinedShaderOutputResources", 8 },
        { "gl_MaxCombinedImageUnitsAndFragmentOutputs", 8 },
        /* GLSL 4.60 §7.3 — values mirror glm_params / glGet. */
        { "gl_MaxTextureImageUnits", 32 },
        { "gl_MaxVertexTextureImageUnits", 32 },
        { "gl_MaxTessControlTextureImageUnits", 16 },
        { "gl_MaxTessEvaluationTextureImageUnits", 16 },
        { "gl_MaxGeometryTextureImageUnits", 32 },
        { "gl_MaxCombinedTextureImageUnits", 128 },
        { "gl_MaxAtomicCounterBindings", 84 },
        { "gl_MaxAtomicCounterBufferSize", 16384 },
        { "gl_MaxCombinedAtomicCounters", 8 },
        { "gl_MaxCombinedAtomicCounterBuffers", 84 },
        /* GLSL 4.60 §7.3 implementation-dependent constants that gate varying
         * and patch extents.  Values mirror glm_params (and the AIR backend's
         * builtin folding); KHR-GL46.tessellation_shader ....max_in_out_
         * attributes sizes its arrays from the tessellation ones. */
        { "gl_MaxVertexOutputComponents", 128 },
        { "gl_MaxFragmentInputComponents", 128 },
        { "gl_MaxGeometryInputComponents", 64 },
        { "gl_MaxGeometryOutputComponents", 128 },
        { "gl_MaxTessControlInputComponents", 128 },
        { "gl_MaxTessControlOutputComponents", 128 },
        { "gl_MaxTessEvaluationInputComponents", 128 },
        { "gl_MaxTessEvaluationOutputComponents", 128 },
        { "gl_MaxTessPatchComponents", 120 },
        { "gl_MaxPatchVertices", 32 },
        { "gl_MaxTessGenLevel", 64 },
        { "gl_MaxTransformFeedbackInterleavedComponents", 128 },
        { "gl_MaxTransformFeedbackSeparateComponents", 4 },
        { "gl_MaxTransformFeedbackSeparateAttribs", 4 },
        { "gl_MaxTransformFeedbackBuffers", 4 },
        { "gl_MaxVertexStreams", 4 },
        { "gl_MaxViewports", 16 },
        /* GLSL 4.60 §7.3 — clip/cull distance limits (glm_params = 8). */
        { "gl_MaxClipDistances", 8 },
        { "gl_MaxClipPlanes", 8 },
        { "gl_MaxCullDistances", 8 },
        { "gl_MaxCombinedClipAndCullDistances", 8 },
    };
    if (!name || !value) return 0;
    for (size_t i = 0; i < sizeof(builtins) / sizeof(builtins[0]); i++) {
        if (strcmp(name, builtins[i].name) == 0) {
            *value = builtins[i].value;
            return 1;
        }
    }
    return 0;
}

static int lookup_const_int(const MGLParser *p, const char *name, int64_t *value)
{
    if (!p || !name) return 0;
    for (uint32_t i = 0; i < p->const_count; i++) {
        if (strcmp(p->const_names[i], name) == 0) {
            *value = p->const_vals[i];
            return 1;
        }
    }
    return lookup_builtin_const_int(name, value);
}

static int lookup_array_len(const MGLParser *p, const char *name, uint32_t *len)
{
    if (!p || !name) return 0;
    for (uint32_t i = 0; i < p->array_count; i++) {
        if (strcmp(p->array_names[i], name) == 0) {
            *len = p->array_lens[i];
            return 1;
        }
    }
    return 0;
}

static void record_decl_constants(MGLParser *p, const MGLDecl *d)
{
    for (; d; d = d->next_declarator) {
        if (d->type && d->type->base == MGL_AST_TYPE_STRUCT &&
            d->type->name && d->struct_members) {
            record_struct_member_lens(p, d->type->name,
                                      d->struct_members,
                                      d->struct_member_count);
        }
        if (!d->name) continue;
        if (d->type) {
            if (d->struct_members) {
                record_struct_member_lens(p, d->name,
                                          d->struct_members,
                                          d->struct_member_count);
            }
            const char *st = (d->type->base == MGL_AST_TYPE_STRUCT &&
                              d->type->name) ? d->type->name : NULL;
            record_var_type(p, d->name, d->type, st);
        }
        if (d->array_count > 0 && d->array_dims) {
            /* 1-D size used by `.length()`; multi-dim rejected elsewhere. */
            uint32_t sz = d->array_dims[0];
            if (sz > 0) record_array_len(p, d->name, sz);
        }
        if (!(d->qualifiers & MGL_AST_Q_CONST) || !d->type || !d->init)
            continue;
        if (d->type->vec_size || d->type->mat_cols) continue;
        if (d->type->base != MGL_AST_TYPE_INT &&
            d->type->base != MGL_AST_TYPE_UINT &&
            d->type->base != MGL_AST_TYPE_BOOL)
            continue;
        int64_t v = 0;
        if (eval_const_int(p, d->init, &v))
            record_const_int(p, d->name, v);
    }
}

static MGLExpr *expr_alloc(MGLParser *p, uint32_t kind, uint32_t line)
{
    (void)p;
    MGLExpr *e = (MGLExpr *)calloc(1, sizeof(*e));
    if (e) {
        e->kind = kind;
        e->line = line;
    }
    return e;
}

/* True when `name` names a declared subroutine uniform.  Used by
 * parse_primary to tell `b[0](...)` (an index into an arrayed subroutine
 * uniform, GLSL 4.60 §6.1.2) apart from `T[N](...)` array construction. */
static int is_subroutine_uniform_name(MGLParser *p, const char *name)
{
    if (!p->tu || !name) return 0;
    for (uint32_t i = 0; i < p->tu->subroutine_type_count; i++) {
        const MGLSubroutineType *st = &p->tu->subroutine_types[i];
        for (uint32_t k = 0; k < st->uniform_count; k++) {
            if (st->uniforms[k] && strcmp(st->uniforms[k], name) == 0)
                return 1;
        }
    }
    return 0;
}

static MGLExpr *parse_primary(MGLParser *p)
{
    uint32_t line = tk_line(p);
    const MGLGLSLToken *t = tk(p, 0);

    if (t->kind == MGLGLSL_TOK_INT || t->kind == MGLGLSL_TOK_UINT ||
        t->kind == MGLGLSL_TOK_FLOAT || t->kind == MGLGLSL_TOK_DOUBLE ||
        t->kind == MGLGLSL_TOK_INT64 || t->kind == MGLGLSL_TOK_UINT64) {
        MGLExpr *e = expr_alloc(p, MGL_EXPR_LITERAL, line);
        if (e) {
            if (t->kind == MGLGLSL_TOK_DOUBLE)
                e->u.literal.base = MGL_AST_TYPE_DOUBLE;
            else if (t->kind == MGLGLSL_TOK_FLOAT)
                e->u.literal.base = MGL_AST_TYPE_FLOAT;
            else if (t->kind == MGLGLSL_TOK_UINT64)
                e->u.literal.base = MGL_AST_TYPE_UINT64;
            else if (t->kind == MGLGLSL_TOK_INT64)
                e->u.literal.base = MGL_AST_TYPE_INT64;
            else if (t->kind == MGLGLSL_TOK_UINT)
                e->u.literal.base = MGL_AST_TYPE_UINT;
            else
                e->u.literal.base = MGL_AST_TYPE_INT;
            if (t->kind == MGLGLSL_TOK_INT64 ||
                t->kind == MGLGLSL_TOK_UINT64) {
                e->u.literal.u64 = cur_u64(p);
                e->u.literal.value = (double)e->u.literal.u64;
            } else {
                e->u.literal.value = cur_double(p);
            }
        }
        advance(p);
        return e;
    }
    if (at_punct(p, "(")) {
        eat_punct(p, "(");
        MGLExpr *inner = parse_expression(p);
        expect_punct(p, ")");
        return inner;
    }
    if (at_any_ident(p)) {
        char *name = dup_current(p);
        advance(p);
        if (strcmp(name, "true") == 0 || strcmp(name, "false") == 0) {
            MGLExpr *e = expr_alloc(p, MGL_EXPR_LITERAL, line);
            if (e) {
                e->u.literal.base = MGL_AST_TYPE_BOOL;
                e->u.literal.value = (name[0] == 't') ? 1.0 : 0.0;
            }
            free(name);
            return e;
        }
        if (ops_at(p, "(") || ops_at(p, "[")) {
            /* Distinguish `T[N](...)` array ctor from `arr[i]` indexing:
             * only treat brackets as an array ctor when `(` follows `]`. */
            int is_arr_ctor = 0;
            uint32_t ctor_dims[MGLIR_MAX_ARRAY_DIMS];
            uint32_t ctor_dim_count = 0;
            if (ops_at(p, "[")) {
                int saved = p->pos;
                int valid = 1;
                /* `subroutine_uniform[const](args)` is an element call, not
                 * an array constructor T[N](...). */
                if (is_subroutine_uniform_name(p, name)) {
                    int probe = p->pos;
                    uint32_t subs[8] = {};
                    uint32_t subCount = 0;
                    int ok = 1;
                    MGLExpr *dynIndices[8] = {};
                    while (ok && ops_at(p, "[")) {
                        if (subCount == 8u) { ok = 0; break; }
                        advance(p);          /* [ */
                        /* A plain integer literal is by far the common case
                         * (`C[2]()`); read the token directly so the array
                         * constructor path's expression bookkeeping cannot
                         * interfere. */
                        if (tk(p, 0)->kind == MGLGLSL_TOK_INT) {
                            long v = strtol(p->ts->src + tk(p, 0)->start,
                                            NULL, 0);
                            if (v >= 0 && ops_at_off(p, 1, "]")) {
                                subs[subCount++] = (uint32_t)v;
                                advance(p);      /* the literal */
                                advance(p);      /* ] */
                                continue;
                            }
                        }
                        MGLExpr *ext = parse_expression(p);
                        int64_t value = 0;
                        if (!ext || !ops_at(p, "]")) {
                            ok = 0;
                        } else if (eval_const_int(p, ext, &value) &&
                                   value >= 0) {
                            subs[subCount++] = (uint32_t)value;
                            advance(p);      /* ] */
                            free_expr(ext);
                            continue;
                        } else {
                            /* Dynamic integer expressions may appear in any
                             * dimension, not only the first one. */
                            dynIndices[subCount++] = ext;
                            advance(p);      /* ] */
                            continue;
                        }
                        free_expr(ext);
                    }
                    if (!ok) {
                        for (uint32_t di = 0; di < 8u; ++di)
                            free_expr(dynIndices[di]);
                    }
                    if (ok) ok = ops_at(p, "(");
                    if (ok) {
                        MGLExpr *e = expr_alloc(p, MGL_EXPR_CALL, line);
                        if (!e) return NULL;
                        e->u.call.name = name;
                        e->u.call.subroutine_element = (int)subs[0];
                        e->u.call.subroutine_subscript_count = subCount;
                        memcpy(e->u.call.subroutine_subscripts, subs,
                               sizeof(uint32_t) * subCount);
                        for (uint32_t di = 0; di < 8u; ++di)
                            e->u.call.subroutine_index_exprs[di] = dynIndices[di];
                        for (uint32_t sti = 0; sti < p->tu->subroutine_type_count;
                             ++sti) {
                            const MGLSubroutineType *st =
                                &p->tu->subroutine_types[sti];
                            for (uint32_t ui = 0; ui < st->uniform_count; ++ui) {
                                if (strcmp(st->uniforms[ui], name) != 0 ||
                                    !st->uniform_dims || !st->uniform_dims[ui])
                                    continue;
                                for (uint32_t di = 0;
                                     di < st->uniform_dim_counts[ui] && di < 8u;
                                     ++di) {
                                    e->u.call.subroutine_dimensions[di] =
                                        st->uniform_dims[ui][di];
                                }
                            }
                        }
                        eat_punct(p, "(");
                        uint32_t argc = 0;
                        if (!ops_at(p, ")")) {
                            for (;;) {
                                MGLExpr *arg = parse_assignment(p);
                                if (!arg) break;
                                MGLExpr **args = (MGLExpr **)realloc(
                                    e->u.call.args,
                                    (argc + 1) * sizeof(MGLExpr *));
                                if (!args) {
                                    free_expr(arg);
                                    free_expr(e);
                                    parse_error(p, "out of memory");
                                    return NULL;
                                }
                                e->u.call.args = args;
                                e->u.call.args[argc++] = arg;
                                if (!eat_punct(p, ",")) break;
                                if (ops_at(p, ")")) break;
                            }
                        }
                        e->u.call.arg_count = argc;
                        expect_punct(p, ")");
                        return e;
                    }
                    p->pos = probe;          /* let the ctor path decide */
                }
                while (valid && ops_at(p, "[")) {
                    advance(p); /* [ */
                    uint32_t extent = 0;
                    if (!ops_at(p, "]")) {
                        /* Constant extent only; restore on failure so
                         * postfix indexing can re-parse `arr[expr]`. */
                        MGLExpr *ext = parse_expression(p);
                        int64_t value = 0;
                        valid = eval_const_int(p, ext, &value) &&
                                value >= 0 && (uint64_t)value <= UINT32_MAX &&
                                ops_at(p, "]");
                        free_expr(ext);
                        extent = (uint32_t)value;
                    }
                    if (valid && ctor_dim_count == MGLIR_MAX_ARRAY_DIMS) {
                        valid = 0;
                    }
                    if (valid) {
                        ctor_dims[ctor_dim_count++] = extent;
                        advance(p); /* ] */
                    }
                }
                if (!valid || !ops_at(p, "(")) {
                    p->pos = saved;
                    /* Fall through to VAR_REF; postfix handles `[`. */
                    MGLExpr *e = expr_alloc(p, MGL_EXPR_VAR_REF, line);
                    if (e) {
                        e->u.var_ref.name = name;
                    }
                    return e;
                }
                is_arr_ctor = 1;
            }
            MGLExpr *e = expr_alloc(p, MGL_EXPR_CALL, line);
            if (e) {
                e->u.call.name = name;
                if (is_arr_ctor) {
                    e->u.call.is_array_ctor = 1;
                    e->u.call.array_ctor_size = ctor_dims[0];
                }
                if (ctor_dim_count > 1) {
                    size_t bytes = ctor_dim_count * sizeof(uint32_t);
                    e->u.call.array_ctor_dims = (uint32_t *)malloc(bytes);
                    if (!e->u.call.array_ctor_dims) {
                        free_expr(e);
                        parse_error(p, "out of memory");
                        return NULL;
                    }
                    memcpy(e->u.call.array_ctor_dims, ctor_dims, bytes);
                    e->u.call.array_ctor_dim_count = ctor_dim_count;
                }
                eat_punct(p, "(");
                uint32_t argc = 0;
                if (!ops_at(p, ")")) {
                    for (;;) {
                        MGLExpr *arg = parse_assignment(p);
                        if (!arg) {
                            break;
                        }
                        MGLExpr **args = (MGLExpr **)realloc(
                            e->u.call.args, (argc + 1) * sizeof(MGLExpr *));
                        if (!args) {
                            free_expr(arg);
                            free_expr(e);
                            parse_error(p, "out of memory");
                            return NULL;
                        }
                        e->u.call.args = args;
                        e->u.call.args[argc++] = arg;
                        if (!eat_punct(p, ",")) {
                            break;
                        }
                        if (ops_at(p, ")")) {
                            break;
                        }
                    }
                }
                e->u.call.arg_count = argc;
                expect_punct(p, ")");
            }
            return e;
        }
        MGLExpr *e = expr_alloc(p, MGL_EXPR_VAR_REF, line);
        if (e) {
            e->u.var_ref.name = name;
        }
        return e;
    }
    parse_error(p, "unexpected token at line %u", line);
    return NULL;
}

static MGLExpr *parse_postfix(MGLParser *p)
{
    MGLExpr *e = parse_primary(p);
    if (!e) {
        return NULL;
    }
    for (;;) {
        if (ops_at(p, ".")) {
            advance(p);
            if (!at_any_ident(p)) {
                parse_error(p, "expected field name at line %u", tk_line(p));
                break;
            }
            char *field = dup_current(p);
            advance(p);
            if (field && strcmp(field, "length") == 0 && ops_at(p, "(")) {
                MGLExpr *call = expr_alloc(p, MGL_EXPR_CALL, e->line);
                if (!call) {
                    free(field);
                    break;
                }
                call->u.call.name = strdup("__mgl_array_length");
                call->u.call.args = (MGLExpr **)calloc(1, sizeof(MGLExpr *));
                if (!call->u.call.name || !call->u.call.args) {
                    free(call->u.call.name);
                    free(call->u.call.args);
                    free(call);
                    free(field);
                    break;
                }
                call->u.call.args[0] = e;
                call->u.call.arg_count = 1;
                eat_punct(p, "(");
                if (!ops_at(p, ")")) {
                    parse_error(p, "array length() takes no arguments at line %u",
                                tk_line(p));
                }
                expect_punct(p, ")");
                free(field);
                e = call;
                continue;
            }
            MGLExpr *m = expr_alloc(p, MGL_EXPR_MEMBER, e->line);
            if (m) {
                m->u.member.object = e;
                m->u.member.field = field;
            } else {
                free(field);
            }
            e = m;
        } else if (ops_at(p, "[")) {
            advance(p);
            MGLExpr *idx = parse_expression(p);
            expect_punct(p, "]");
            MGLExpr *ix = expr_alloc(p, MGL_EXPR_INDEX, e->line);
            if (ix) {
                ix->u.index.object = e;
                ix->u.index.index = idx;
            }
            e = ix;
        } else if (ops_at(p, "++") || ops_at(p, "--")) {
            int is_inc = (p->ts->src[tk(p, 0)->start] == '+');
            advance(p);
            advance(p);
            MGLExpr *u = expr_alloc(p, MGL_EXPR_UNARY, e->line);
            if (u) {
                u->u.unary.op = is_inc ? MGL_OP_INC : MGL_OP_DEC;
                u->u.unary.operand = e;
                u->u.unary.prefix = 0;
            }
            e = u;
        } else {
            break;
        }
    }
    return e;
}

static int prefix_op(MGLParser *p, uint32_t *op)
{
    if (ops_at(p, "++")) {
        *op = MGL_OP_INC;
        return 1;
    }
    if (ops_at(p, "--")) {
        *op = MGL_OP_DEC;
        return 1;
    }
    if (ops_at(p, "-")) {
        *op = MGL_OP_SUB;
        return 1;
    }
    if (ops_at(p, "+")) {
        *op = MGL_OP_ADD;
        return 1;
    }
    if (ops_at(p, "!")) {
        *op = MGL_OP_NOT;
        return 1;
    }
    if (ops_at(p, "~")) {
        *op = MGL_OP_BNOT;
        return 1;
    }
    return 0;
}

static MGLExpr *parse_unary(MGLParser *p)
{
    uint32_t op = 0;
    if (prefix_op(p, &op) != 0) {
        int nchars = 1;
        if (op == MGL_OP_INC || op == MGL_OP_DEC) {
            nchars = 2;
        }
        advance(p);
        if (nchars == 2) {
            advance(p);
        }
        MGLExpr *operand = parse_unary(p);
        if (!operand) {
            return NULL;
        }
        MGLExpr *u = expr_alloc(p, MGL_EXPR_UNARY, operand->line);
        if (u) {
            u->u.unary.op = op;
            u->u.unary.operand = operand;
            u->u.unary.prefix = 1;
        }
        return u;
    }
    return parse_postfix(p);
}

/* Binary operators: precedence table. */
static const struct {
    const char *tok;
    uint32_t op;
    int prec;
} MGL_BINOPS[] = {
    { "||", MGL_OP_LOR, 1 },
    { "^^", MGL_OP_LXOR, 2 },
    { "&&", MGL_OP_LAND, 3 },
    { "|", MGL_OP_OR, 4 },
    { "^", MGL_OP_XOR, 5 },
    { "&", MGL_OP_AND, 6 },
    { "==", MGL_OP_EQ, 7 },
    { "!=", MGL_OP_NE, 7 },
    { "<<", MGL_OP_SHL, 9 },
    { ">>", MGL_OP_SHR, 9 },
    { "<=", MGL_OP_LE, 8 },
    { "<", MGL_OP_LT, 8 },
    { ">=", MGL_OP_GE, 8 },
    { ">", MGL_OP_GT, 8 },
    { "+", MGL_OP_ADD, 10 },
    { "-", MGL_OP_SUB, 10 },
    { "*", MGL_OP_MUL, 11 },
    { "/", MGL_OP_DIV, 11 },
    { "%", MGL_OP_MOD, 11 },
};
#define MGL_BINOP_COUNT (sizeof(MGL_BINOPS) / sizeof(MGL_BINOPS[0]))

static int lookup_binop(MGLParser *p, uint32_t *op, int *prec)
{
    unsigned i;
    for (i = 0; i < MGL_BINOP_COUNT; i++) {
        if (ops_at(p, MGL_BINOPS[i].tok)) {
            *op = MGL_BINOPS[i].op;
            *prec = MGL_BINOPS[i].prec;
            return 1;
        }
    }
    return 0;
}

static MGLExpr *parse_binary(MGLParser *p, int min_prec)
{
    MGLExpr *lhs = parse_unary(p);
    if (!lhs) {
        return NULL;
    }
    for (;;) {
        uint32_t op;
        int prec;
        if (!lookup_binop(p, &op, &prec) || prec < min_prec) {
            break;
        }
        /* don't eat the leading char of a compound-assignment like "+=":
         * those are matched by lookup_assign one level up */
        int nchars = 1;
        if (op == MGL_OP_LOR || op == MGL_OP_LXOR || op == MGL_OP_LAND ||
            op == MGL_OP_EQ || op == MGL_OP_NE || op == MGL_OP_LE ||
            op == MGL_OP_GE || op == MGL_OP_SHL || op == MGL_OP_SHR) {
            nchars = 2;
        }
        if ((op == MGL_OP_ADD || op == MGL_OP_SUB || op == MGL_OP_MUL ||
             op == MGL_OP_DIV || op == MGL_OP_MOD || op == MGL_OP_AND ||
             op == MGL_OP_OR || op == MGL_OP_XOR || op == MGL_OP_SHL ||
             op == MGL_OP_SHR) &&
            at_peek_punct(p, nchars, "=")) {
            break;
        }
        /* consume operator (1 or 2 chars); every two-char operator is one
         * of these, so the length follows from the matched op */
        advance(p);
        if (nchars > 1) {
            advance(p);
        }
        MGLExpr *rhs = parse_binary(p, prec + 1);
        if (!rhs) {
            return NULL;
        }
        MGLExpr *b = expr_alloc(p, MGL_EXPR_BINARY, lhs->line);
        if (b) {
            b->u.binary.op = op;
            b->u.binary.lhs = lhs;
            b->u.binary.rhs = rhs;
        }
        lhs = b;
    }
    return lhs;
}

/* Assignment operators. */
static const struct {
    const char *tok;
    uint32_t op;
} MGL_ASSOPS[] = {
    { "=", MGL_OP_ASSIGN },
    { "+=", MGL_OP_ADD_ASSIGN },
    { "-=", MGL_OP_SUB_ASSIGN },
    { "*=", MGL_OP_MUL_ASSIGN },
    { "/=", MGL_OP_DIV_ASSIGN },
    { "%=", MGL_OP_MOD_ASSIGN },
    { "<<=", MGL_OP_SHL_ASSIGN },
    { ">>=", MGL_OP_SHR_ASSIGN },
    { "&=", MGL_OP_AND_ASSIGN },
    { "|=", MGL_OP_OR_ASSIGN },
    { "^=", MGL_OP_XOR_ASSIGN },
};
#define MGL_ASSOP_COUNT (sizeof(MGL_ASSOPS) / sizeof(MGL_ASSOPS[0]))

static int lookup_assign(MGLParser *p, uint32_t *op, int *len)
{
    unsigned i;
    for (i = 0; i < MGL_ASSOP_COUNT; i++) {
        if (ops_at(p, MGL_ASSOPS[i].tok)) {
            *op = MGL_ASSOPS[i].op;
            *len = (int)strlen(MGL_ASSOPS[i].tok);
            return 1;
        }
    }
    return 0;
}

static MGLExpr *parse_assignment(MGLParser *p)
{
    MGLExpr *lhs = parse_binary(p, 1);
    if (!lhs) {
        return NULL;
    }
    uint32_t op;
    int len;
    if (lookup_assign(p, &op, &len)) {
        int i;
        for (i = 0; i < len; i++) {
            advance(p);
        }
        MGLExpr *rhs = parse_assignment(p);
        MGLExpr *a = expr_alloc(p, MGL_EXPR_ASSIGN, lhs->line);
        if (a) {
            a->u.assign.op = op;
            a->u.assign.lhs = lhs;
            a->u.assign.rhs = rhs;
        }
        return a;
    }
    if (ops_at(p, "?")) {
        advance(p);
        MGLExpr *then = parse_expression(p);
        expect_punct(p, ":");
        MGLExpr *els = parse_assignment(p);
        MGLExpr *t = expr_alloc(p, MGL_EXPR_TERNARY, lhs->line);
        if (t) {
            t->u.ternary.cond = lhs;
            t->u.ternary.then = then;
            t->u.ternary.else_ = els;
        }
        return t;
    }
    return lhs;
}

/* GLSL 4.20 / ARB_shading_language_420pack curly-brace initializer list.
 * Allowed as a declaration initializer (and nested inside another list). */
static MGLExpr *parse_init_list(MGLParser *p)
{
    uint32_t line = tk_line(p);
    eat_punct(p, "{");
    MGLExpr *e = expr_alloc(p, MGL_EXPR_INIT_LIST, line);
    if (!e) {
        return NULL;
    }
    uint32_t argc = 0;
    if (!ops_at(p, "}")) {
        for (;;) {
            MGLExpr *arg = parse_initializer(p);
            if (!arg) {
                break;
            }
            MGLExpr **args = (MGLExpr **)realloc(
                e->u.init_list.args, (argc + 1) * sizeof(MGLExpr *));
            if (!args) {
                free_expr(arg);
                free_expr(e);
                parse_error(p, "out of memory");
                return NULL;
            }
            e->u.init_list.args = args;
            e->u.init_list.args[argc++] = arg;
            if (!eat_punct(p, ",")) {
                break;
            }
            if (ops_at(p, "}")) {
                break; /* trailing comma */
            }
        }
    }
    e->u.init_list.arg_count = argc;
    expect_punct(p, "}");
    return e;
}

static MGLExpr *parse_initializer(MGLParser *p)
{
    if (ops_at(p, "{")) {
        return parse_init_list(p);
    }
    return parse_assignment(p);
}

static MGLExpr *parse_expression(MGLParser *p)
{
    MGLExpr *lhs = parse_assignment(p);
    if (!lhs) {
        return NULL;
    }
    while (ops_at(p, ",")) {
        uint32_t line = lhs->line;
        advance(p);
        MGLExpr *rhs = parse_assignment(p);
        if (!rhs) {
            return NULL;
        }
        MGLExpr *b = expr_alloc(p, MGL_EXPR_BINARY, line);
        if (!b) {
            return NULL;
        }
        b->u.binary.op = MGL_OP_COMMA;
        b->u.binary.lhs = lhs;
        b->u.binary.rhs = rhs;
        lhs = b;
    }
    return lhs;
}

/* Array extents are integral constant expressions in GLSL.  The AST stores
 * only the resulting extent, so evaluate the constant subset while parsing
 * declarations and reject expressions that depend on runtime values. */

typedef struct MGLConstVal {
    uint32_t base; /* MGL_AST_TYPE_INT/UINT/BOOL/FLOAT */
    uint32_t size; /* 1 = scalar, 2-4 = vector */
    double v[4];
} MGLConstVal;

static void const_val_scalar(MGLConstVal *cv, uint32_t base, double x)
{
    cv->base = base;
    cv->size = 1;
    cv->v[0] = x;
    cv->v[1] = cv->v[2] = cv->v[3] = 0.0;
}

static void const_val_broadcast(MGLConstVal *cv, uint32_t base, uint32_t size, double x)
{
    cv->base = base;
    cv->size = size;
    for (uint32_t i = 0; i < 4; i++) {
        cv->v[i] = (i < size) ? x : 0.0;
    }
}

static int const_val_from_int(MGLConstVal *cv, uint32_t base, int64_t x)
{
    if (base == MGL_AST_TYPE_BOOL) {
        const_val_scalar(cv, base, x ? 1.0 : 0.0);
        return 1;
    }
    if (base == MGL_AST_TYPE_UINT) {
        const_val_scalar(cv, base, (double)(uint32_t)x);
        return 1;
    }
    const_val_scalar(cv, base, (double)x);
    return 1;
}

static int64_t const_val_to_int(const MGLConstVal *cv)
{
    double x = cv->v[0];
    if (cv->base == MGL_AST_TYPE_BOOL) {
        return x != 0.0 ? 1 : 0;
    }
    if (cv->base == MGL_AST_TYPE_UINT) {
        return (int64_t)(uint32_t)x;
    }
    return (int64_t)x; /* truncate toward zero */
}

static int const_type_name(const char *name, uint32_t *base, uint32_t *size)
{
    if (!name) {
        return 0;
    }
    struct {
        const char *n;
        uint32_t base;
        uint32_t size;
    } table[] = {
        {"bool", MGL_AST_TYPE_BOOL, 1}, {"bvec2", MGL_AST_TYPE_BOOL, 2},
        {"bvec3", MGL_AST_TYPE_BOOL, 3}, {"bvec4", MGL_AST_TYPE_BOOL, 4},
        {"int", MGL_AST_TYPE_INT, 1}, {"ivec2", MGL_AST_TYPE_INT, 2},
        {"ivec3", MGL_AST_TYPE_INT, 3}, {"ivec4", MGL_AST_TYPE_INT, 4},
        {"uint", MGL_AST_TYPE_UINT, 1}, {"uvec2", MGL_AST_TYPE_UINT, 2},
        {"uvec3", MGL_AST_TYPE_UINT, 3}, {"uvec4", MGL_AST_TYPE_UINT, 4},
        {"float", MGL_AST_TYPE_FLOAT, 1}, {"vec2", MGL_AST_TYPE_FLOAT, 2},
        {"vec3", MGL_AST_TYPE_FLOAT, 3}, {"vec4", MGL_AST_TYPE_FLOAT, 4},
        {"double", MGL_AST_TYPE_DOUBLE, 1}, {"dvec2", MGL_AST_TYPE_DOUBLE, 2},
        {"dvec3", MGL_AST_TYPE_DOUBLE, 3}, {"dvec4", MGL_AST_TYPE_DOUBLE, 4},
    };
    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (strcmp(name, table[i].n) == 0) {
            *base = table[i].base;
            *size = table[i].size;
            return 1;
        }
    }
    return 0;
}

static int member_index(const char *field, uint32_t *idx)
{
    if (!field || !field[0] || field[1] != '\0') {
        return 0;
    }
    switch (field[0]) {
    case 'x':
    case 'r':
    case 's': *idx = 0; return 1;
    case 'y':
    case 'g':
    case 't': *idx = 1; return 1;
    case 'z':
    case 'b':
    case 'p': *idx = 2; return 1;
    case 'w':
    case 'a':
    case 'q': *idx = 3; return 1;
    default: return 0;
    }
}

static int eval_const_val(MGLParser *p, const MGLExpr *e, MGLConstVal *out);

static int eval_const_args(MGLParser *p, const MGLExpr *call, MGLConstVal *args, uint32_t max)
{
    if (!call || call->kind != MGL_EXPR_CALL || call->u.call.arg_count > max) {
        return 0;
    }
    for (uint32_t i = 0; i < call->u.call.arg_count; i++) {
        if (!eval_const_val(p, call->u.call.args[i], &args[i])) {
            return 0;
        }
    }
    return (int)call->u.call.arg_count;
}

static int eval_const_promote(MGLConstVal *a, MGLConstVal *b)
{
    if (a->size == b->size) {
        return 1;
    }
    if (a->size == 1 && b->size > 1) {
        double x = a->v[0];
        const_val_broadcast(a, a->base, b->size, x);
        return 1;
    }
    if (b->size == 1 && a->size > 1) {
        double x = b->v[0];
        const_val_broadcast(b, b->base, a->size, x);
        return 1;
    }
    return 0;
}

static int eval_const_binary_op(uint32_t op, const MGLConstVal *a,
                              const MGLConstVal *b, MGLConstVal *out)
{
    MGLConstVal lhs = *a;
    MGLConstVal rhs = *b;
    if (!eval_const_promote(&lhs, &rhs)) {
        return 0;
    }
    out->base = lhs.base;
    out->size = lhs.size;
    for (uint32_t i = 0; i < lhs.size; i++) {
        double x = lhs.v[i];
        double y = rhs.v[i];
        double r = 0.0;
        switch (op) {
        case MGL_OP_ADD: r = x + y; break;
        case MGL_OP_SUB: r = x - y; break;
        case MGL_OP_MUL: r = x * y; break;
        case MGL_OP_DIV: if (y == 0.0) return 0; r = x / y; break;
        case MGL_OP_MOD:
            if (y == 0.0) return 0;
            /* GLSL `%` on int/uint/bool is truncated remainder (C `%`);
             * float uses the floor form of `mod()`. */
            if (lhs.base == MGL_AST_TYPE_FLOAT ||
                lhs.base == MGL_AST_TYPE_DOUBLE) {
                r = x - y * floor(x / y);
            } else {
                r = (double)((int64_t)x % (int64_t)y);
            }
            break;
        case MGL_OP_EQ: r = (x == y) ? 1.0 : 0.0; break;
        case MGL_OP_NE: r = (x != y) ? 1.0 : 0.0; break;
        case MGL_OP_LT: r = (x < y) ? 1.0 : 0.0; break;
        case MGL_OP_LE: r = (x <= y) ? 1.0 : 0.0; break;
        case MGL_OP_GT: r = (x > y) ? 1.0 : 0.0; break;
        case MGL_OP_GE: r = (x >= y) ? 1.0 : 0.0; break;
        case MGL_OP_AND: r = ((int64_t)x & (int64_t)y); break;
        case MGL_OP_OR: r = ((int64_t)x | (int64_t)y); break;
        case MGL_OP_XOR: r = ((int64_t)x ^ (int64_t)y); break;
        case MGL_OP_SHL:
            if (y < 0.0 || y >= 64.0) return 0;
            r = (double)((int64_t)x << (int)y);
            break;
        case MGL_OP_SHR:
            if (y < 0.0 || y >= 64.0) return 0;
            r = (double)((int64_t)x >> (int)y);
            break;
        default: return 0;
        }
        out->v[i] = r;
    }
    return 1;
}

static int eval_const_unary_op(uint32_t op, const MGLConstVal *in, MGLConstVal *out)
{
    *out = *in;
    for (uint32_t i = 0; i < in->size; i++) {
        double x = in->v[i];
        switch (op) {
        case MGL_OP_ADD: out->v[i] = x; break;
        case MGL_OP_SUB: out->v[i] = -x; break;
        case MGL_OP_NOT: out->v[i] = x ? 0.0 : 1.0; break;
        case MGL_OP_BNOT: out->v[i] = (double)(~(int64_t)x); break;
        default: return 0;
        }
    }
    return 1;
}

static int eval_const_builtin(const char *name, uint32_t argc, MGLConstVal *args,
                              MGLConstVal *out)
{
    if (!name) {
        return 0;
    }

#define ARG(i) (args[i])

    if (strcmp(name, "radians") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = ARG(0).v[i] * (M_PI / 180.0);
        }
        return 1;
    }
    if (strcmp(name, "degrees") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = ARG(0).v[i] * (180.0 / M_PI);
        }
        return 1;
    }
    if (strcmp(name, "sin") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = sin(ARG(0).v[i]);
        }
        return 1;
    }
    if (strcmp(name, "cos") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = cos(ARG(0).v[i]);
        }
        return 1;
    }
    if (strcmp(name, "asin") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = asin(ARG(0).v[i]);
        }
        return 1;
    }
    if (strcmp(name, "acos") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = acos(ARG(0).v[i]);
        }
        return 1;
    }
    if (strcmp(name, "pow") == 0 && argc == 2) {
        if (!eval_const_promote(&args[0], &args[1])) return 0;
        *out = args[0];
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = pow(args[0].v[i], args[1].v[i]);
        }
        return 1;
    }
    if (strcmp(name, "exp") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = exp(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "log") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = log(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "exp2") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = pow(2.0, ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "log2") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = log2(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "sqrt") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = sqrt(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "inversesqrt") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = 1.0 / sqrt(ARG(0).v[i]);
        }
        return 1;
    }
    if (strcmp(name, "abs") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            double x = ARG(0).v[i];
            if (ARG(0).base == MGL_AST_TYPE_FLOAT ||
                ARG(0).base == MGL_AST_TYPE_DOUBLE) {
                out->v[i] = fabs(x);
            } else {
                int64_t iv = (int64_t)x;
                out->v[i] = (double)(iv < 0 ? -iv : iv);
            }
        }
        return 1;
    }
    if (strcmp(name, "sign") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            double x = ARG(0).v[i];
            out->v[i] = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
        }
        return 1;
    }
    if (strcmp(name, "floor") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = floor(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "trunc") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = trunc(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "round") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = round(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "ceil") == 0 && argc == 1) {
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) out->v[i] = ceil(ARG(0).v[i]);
        return 1;
    }
    if (strcmp(name, "mod") == 0 && argc == 2) {
        if (!eval_const_promote(&args[0], &args[1])) return 0;
        *out = args[0];
        for (uint32_t i = 0; i < out->size; i++) {
            double x = args[0].v[i];
            double y = args[1].v[i];
            if (y == 0.0) return 0;
            out->v[i] = x - y * floor(x / y);
        }
        return 1;
    }
    if (strcmp(name, "min") == 0 && argc == 2) {
        if (!eval_const_promote(&args[0], &args[1])) return 0;
        *out = args[0];
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = fmin(args[0].v[i], args[1].v[i]);
        }
        return 1;
    }
    if (strcmp(name, "max") == 0 && argc == 2) {
        if (!eval_const_promote(&args[0], &args[1])) return 0;
        *out = args[0];
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = fmax(args[0].v[i], args[1].v[i]);
        }
        return 1;
    }
    if (strcmp(name, "clamp") == 0 && argc == 3) {
        MGLConstVal tmp = args[0];
        if (!eval_const_promote(&tmp, &args[1])) return 0;
        args[0] = tmp;
        if (!eval_const_promote(&args[0], &args[2])) return 0;
        *out = args[0];
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] = fmin(fmax(args[0].v[i], args[1].v[i]), args[2].v[i]);
        }
        return 1;
    }
    if (strcmp(name, "length") == 0 && argc == 1) {
        double sum = 0.0;
        for (uint32_t i = 0; i < ARG(0).size; i++) {
            sum += ARG(0).v[i] * ARG(0).v[i];
        }
        const_val_scalar(out, MGL_AST_TYPE_FLOAT, sqrt(sum));
        return 1;
    }
    if (strcmp(name, "dot") == 0 && argc == 2) {
        if (!eval_const_promote(&args[0], &args[1])) return 0;
        double sum = 0.0;
        for (uint32_t i = 0; i < args[0].size; i++) {
            sum += args[0].v[i] * args[1].v[i];
        }
        const_val_scalar(out, MGL_AST_TYPE_FLOAT, sum);
        return 1;
    }
    if (strcmp(name, "normalize") == 0 && argc == 1) {
        double sum = 0.0;
        for (uint32_t i = 0; i < ARG(0).size; i++) {
            sum += ARG(0).v[i] * ARG(0).v[i];
        }
        if (sum == 0.0) {
            return 0;
        }
        double inv = 1.0 / sqrt(sum);
        *out = ARG(0);
        for (uint32_t i = 0; i < out->size; i++) {
            out->v[i] *= inv;
        }
        return 1;
    }

#undef ARG
#undef SCAL
    return 0;
}

static int eval_const_ctor(const char *name, uint32_t argc, MGLConstVal *args,
                           MGLConstVal *out)
{
    uint32_t base = 0;
    uint32_t size = 0;
    if (!const_type_name(name, &base, &size)) {
        return 0;
    }
    if (argc == 1 && args[0].size > 1 && size > 1) {
        if (args[0].size != size) {
            return 0;
        }
        *out = args[0];
        out->base = base;
        return 1;
    }
    if (argc == 1 && size >= 1) {
        const_val_broadcast(out, base, size, args[0].v[0]);
        return 1;
    }
    if ((int)argc == (int)size) {
        out->base = base;
        out->size = size;
        for (uint32_t i = 0; i < size; i++) {
            out->v[i] = args[i].v[0];
        }
        return 1;
    }
    return 0;
}

static int eval_const_val(MGLParser *p, const MGLExpr *e, MGLConstVal *out)
{
    if (!e || !out) {
        return 0;
    }
    switch (e->kind) {
    case MGL_EXPR_LITERAL:
        if (e->u.literal.base == MGL_AST_TYPE_FLOAT ||
            e->u.literal.base == MGL_AST_TYPE_DOUBLE) {
            const_val_scalar(out, e->u.literal.base, e->u.literal.value);
            return 1;
        }
        return const_val_from_int(out, e->u.literal.base, (int64_t)e->u.literal.value);
    case MGL_EXPR_VAR_REF: {
        int64_t v = 0;
        if (e->u.var_ref.name &&
            strcmp(e->u.var_ref.name, "gl_WorkGroupSize") == 0 && p->tu) {
            /* GLSL 4.60 §7.1: gl_WorkGroupSize is a compile-time uvec3
             * from layout(local_size_*); unspecified axes are 1. */
            out->base = MGL_AST_TYPE_UINT;
            out->size = 3;
            out->v[0] = p->tu->layout_local_size_x > 0
                ? (double)p->tu->layout_local_size_x : 1.0;
            out->v[1] = p->tu->layout_local_size_y > 0
                ? (double)p->tu->layout_local_size_y : 1.0;
            out->v[2] = p->tu->layout_local_size_z > 0
                ? (double)p->tu->layout_local_size_z : 1.0;
            out->v[3] = 0.0;
            return 1;
        }
        if (!lookup_const_int(p, e->u.var_ref.name, &v)) {
            return 0;
        }
        return const_val_from_int(out, MGL_AST_TYPE_INT, v);
    }
    case MGL_EXPR_MEMBER: {
        MGLConstVal obj;
        uint32_t idx = 0;
        if (!eval_const_val(p, e->u.member.object, &obj) ||
            !member_index(e->u.member.field, &idx) || idx >= obj.size) {
            return 0;
        }
        const_val_scalar(out, obj.base, obj.v[idx]);
        return 1;
    }
    case MGL_EXPR_CALL: {
        MGLConstVal args[4];
        int argc = eval_const_args(p, e, args, 4);
        if (argc < 0) {
            return 0;
        }
        if (e->u.call.name &&
            strcmp(e->u.call.name, "__mgl_array_length") == 0 &&
            argc == 1) {
            uint32_t len = 0;
            if (eval_type_length(p, e, &len)) {
                return const_val_from_int(out, MGL_AST_TYPE_INT, (int64_t)len);
            }
            if (e->u.call.args[0] &&
                e->u.call.args[0]->kind == MGL_EXPR_VAR_REF) {
                uint32_t alen = 0;
                if (lookup_array_len(p, e->u.call.args[0]->u.var_ref.name, &alen)) {
                    return const_val_from_int(out, MGL_AST_TYPE_INT, (int64_t)alen);
                }
            }
            return 0;
        }
        if (eval_const_ctor(e->u.call.name, (uint32_t)argc, args, out)) {
            return 1;
        }
        return eval_const_builtin(e->u.call.name, (uint32_t)argc, args, out);
    }
    case MGL_EXPR_UNARY: {
        MGLConstVal in;
        if (!eval_const_val(p, e->u.unary.operand, &in)) {
            return 0;
        }
        return eval_const_unary_op(e->u.unary.op, &in, out);
    }
    case MGL_EXPR_BINARY: {
        MGLConstVal lhs, rhs;
        if (!eval_const_val(p, e->u.binary.lhs, &lhs) ||
            !eval_const_val(p, e->u.binary.rhs, &rhs)) {
            return 0;
        }
        if (e->u.binary.op == MGL_OP_LXOR) {
            int64_t lv = const_val_to_int(&lhs) != 0;
            int64_t rv = const_val_to_int(&rhs) != 0;
            return const_val_from_int(out, MGL_AST_TYPE_BOOL, lv != rv);
        }
        if (e->u.binary.op == MGL_OP_LAND || e->u.binary.op == MGL_OP_LOR) {
            int64_t lv = const_val_to_int(&lhs);
            if (e->u.binary.op == MGL_OP_LAND && !lv) {
                return const_val_from_int(out, MGL_AST_TYPE_BOOL, 0);
            }
            if (e->u.binary.op == MGL_OP_LOR && lv) {
                return const_val_from_int(out, MGL_AST_TYPE_BOOL, 1);
            }
            MGLConstVal rhs_val;
            if (!eval_const_val(p, e->u.binary.rhs, &rhs_val)) {
                return 0;
            }
            return const_val_from_int(out, MGL_AST_TYPE_BOOL,
                                      const_val_to_int(&rhs_val));
        }
        return eval_const_binary_op(e->u.binary.op, &lhs, &rhs, out);
    }
    case MGL_EXPR_TERNARY: {
        MGLConstVal cond;
        if (!eval_const_val(p, e->u.ternary.cond, &cond)) {
            return 0;
        }
        return eval_const_val(p, const_val_to_int(&cond) ? e->u.ternary.then
                                                        : e->u.ternary.else_,
                              out);
    }
    default:
        return 0;
    }
}

static int eval_const_int(MGLParser *p, const MGLExpr *e, int64_t *value)
{
    MGLConstVal cv;
    if (!eval_const_val(p, e, &cv) || cv.size != 1) {
        return 0;
    }
    *value = const_val_to_int(&cv);
    return 1;
}

/* GLSL 4.60 §4.4: layout-qualifier-ids whose value is an integer (an
 * integral constant expression, never a float such as 0.0). */
static int layout_key_takes_int(const char *s, size_t n)
{
    return (n == 8 && memcmp(s, "location", 8) == 0) ||
           (n == 5 && memcmp(s, "index", 5) == 0) ||
           (n == 9 && memcmp(s, "component", 9) == 0) ||
           (n == 7 && memcmp(s, "binding", 7) == 0) ||
           (n == 6 && memcmp(s, "offset", 6) == 0) ||
           (n == 8 && memcmp(s, "vertices", 8) == 0) ||
           (n == 12 && memcmp(s, "max_vertices", 12) == 0) ||
           (n == 11 && memcmp(s, "invocations", 11) == 0) ||
           (n == 6 && memcmp(s, "stream", 6) == 0) ||
           (n == 10 && memcmp(s, "xfb_buffer", 10) == 0) ||
           (n == 10 && memcmp(s, "xfb_offset", 10) == 0) ||
           (n == 10 && memcmp(s, "xfb_stride", 10) == 0) ||
           (n == 12 && memcmp(s, "local_size_x", 12) == 0) ||
           (n == 12 && memcmp(s, "local_size_y", 12) == 0) ||
           (n == 12 && memcmp(s, "local_size_z", 12) == 0);
}

/* Store the value of an integer layout-qualifier-id on the declaration. */
static void apply_layout_int(MGLParser *p, MGLDecl *d, const char *s,
                             size_t n, int64_t value)
{
    if (n == 8 && memcmp(s, "location", 8) == 0) {
        d->layout_location = (int32_t)value;
    } else if (n == 5 && memcmp(s, "index", 5) == 0) {
        d->layout_index = (int32_t)value;
    } else if (n == 9 && memcmp(s, "component", 9) == 0) {
        d->layout_component = (int32_t)value;
    } else if (n == 7 && memcmp(s, "binding", 7) == 0) {
        d->layout_binding = (int32_t)value;
        if (d->layout_binding < 0) {
            parse_error(p,
                "layout(binding) must be >= 0 at line %u",
                tk_line(p));
        }
    } else if (n == 6 && memcmp(s, "offset", 6) == 0) {
        /* GLSL 4.60 §4.4.2.3: explicit atomic-counter
         * buffer offset. */
        d->layout_offset = (int32_t)value;
    } else if (n == 8 && memcmp(s, "vertices", 8) == 0) {
        d->layout_vertices = (int32_t)value;
    } else if (n == 12 && memcmp(s, "max_vertices", 12) == 0) {
        d->layout_max_vertices = (int32_t)value;
        if (d->layout_max_vertices < 0) {
            parse_error(p,
                "layout(max_vertices) must be >= 0 at line %u",
                tk_line(p));
        }
    } else if (n == 11 && memcmp(s, "invocations", 11) == 0) {
        d->layout_invocations = (int32_t)value;
        /* GLSL 4.60 §4.4.1.2: invocations <= 0 is a
         * compile-time error (not silently defaulted to 1). */
        if (d->layout_invocations <= 0) {
            parse_error(p,
                "layout(invocations) must be greater than zero at line %u",
                tk_line(p));
        }
    } else if (n == 6 && memcmp(s, "stream", 6) == 0) {
        d->layout_stream = (int32_t)value;
    } else if (n == 10 && memcmp(s, "xfb_buffer", 10) == 0) {
        d->layout_xfb_buffer = (int32_t)value;
    } else if (n == 10 && memcmp(s, "xfb_offset", 10) == 0) {
        d->layout_xfb_offset = (int32_t)value;
    } else if (n == 10 && memcmp(s, "xfb_stride", 10) == 0) {
        d->layout_xfb_stride = (int32_t)value;
    } else if (n == 12 && memcmp(s, "local_size_x", 12) == 0) {
        d->layout_local_size_x = (int32_t)value;
    } else if (n == 12 && memcmp(s, "local_size_y", 12) == 0) {
        d->layout_local_size_y = (int32_t)value;
    } else if (n == 12 && memcmp(s, "local_size_z", 12) == 0) {
        d->layout_local_size_z = (int32_t)value;
    }
}

/* GLSL 4.40 §4.4 (ARB_enhanced_layouts): an integer layout value may be any
 * integral constant expression, e.g. `local_size_x = (4)`.  Earlier
 * versions take an integer literal only.  A lone literal keeps the literal
 * path; a value starting with an identifier is left to it as well. */
static int layout_value_is_expression(MGLParser *p)
{
    if (!p->tu) {
        return 0;
    }
    if (ops_at(p, "(")) {
        return 1;
    }
    return at_num(p) && !at_peek_punct(p, 1, ",") && !at_peek_punct(p, 1, ")");
}

static int parse_layout_const_int(MGLParser *p, int64_t *value)
{
    MGLExpr *e = parse_assignment(p);
    MGLConstVal cv;
    const int ok = e && eval_const_val(p, e, &cv) && cv.size == 1 &&
                   (cv.base == MGL_AST_TYPE_INT || cv.base == MGL_AST_TYPE_UINT);
    if (ok) {
        *value = const_val_to_int(&cv);
    }
    free_expr(e);
    return ok;
}

static uint32_t parse_array_extent(MGLParser *p)
{
    if (ops_at(p, "]")) {
        return 0; /* unsized array */
    }
    MGLExpr *expr = parse_expression(p);
    int64_t value = 0;
    int valid = eval_const_int(p, expr, &value);
    if (!valid) {
        uint32_t tlen = 0;
        if (eval_type_length(p, expr, &tlen)) {
            value = (int64_t)tlen;
            valid = 1;
        }
    }
    free_expr(expr);
    if (!valid || value < 0 || (uint64_t)value > UINT32_MAX) {
        parse_error(p, "array extent must be a non-negative constant at line %u",
                    tk_line(p));
        return 0;
    }
    return (uint32_t)value;
}

/* Structural equality of two type specs (GLSL subroutine signature match:
 * base/shape and struct name; qualifiers are not part of the type). */
static int type_spec_equal(const MGLTypeSpec *a, const MGLTypeSpec *b)
{
    if (!a || !b) return a == b;
    if (a->base != b->base || a->vec_size != b->vec_size ||
        a->mat_cols != b->mat_cols || a->mat_rows != b->mat_rows) {
        return 0;
    }
    if ((a->name == NULL) != (b->name == NULL)) return 0;
    return !a->name || strcmp(a->name, b->name) == 0;
}

/* Append one array dimension to a declarator.  GLSL arrays-of-arrays require
 * version >= 430 (or ES 3.10); earlier versions reject a second dimension. */
static void append_array_dim(MGLParser *p, MGLDecl *d, uint32_t sz)
{
    if (d->array_count >= 1) {
        uint32_t ver = p->tu ? p->tu->version : 0;
        if (ver > 0 && ver < 430 &&
            !(p->tu && p->tu->ext_arrays_of_arrays)) {
            parse_error(p,
                        "arrays of arrays require GLSL 430+ at line %u",
                        tk_line(p));
            return;
        }
    }
    uint32_t *dims = (uint32_t *)realloc(
        d->array_dims, (d->array_count + 1) * sizeof(uint32_t));
    if (!dims) {
        parse_error(p, "out of memory");
        return;
    }
    d->array_dims = dims;
    d->array_dims[d->array_count++] = sz;
}

/* `vec4[2] a[3]` is a[3][2] (GLSL 4.60 §4.1.9): the declarator dims are
 * outer, so move the first `prefix` (type-specifier) dims behind them. */
static void order_type_prefix_dims(MGLDecl *d, uint32_t prefix)
{
    if (prefix == 0 || d->array_count <= prefix) {
        return;
    }
    for (uint32_t r = 0; r < prefix; r++) {
        uint32_t first = d->array_dims[0];
        memmove(d->array_dims, d->array_dims + 1,
                (d->array_count - 1) * sizeof(uint32_t));
        d->array_dims[d->array_count - 1] = first;
    }
}

/* Parse zero or more `[N]` / `[]` array_specifier suffixes onto `d`. */
static void parse_array_specifier_list(MGLParser *p, MGLDecl *d)
{
    while (ops_at(p, "[")) {
        advance(p);
        uint32_t sz = parse_array_extent(p);
        expect_punct(p, "]");
        append_array_dim(p, d, sz);
    }
}

/* ------------------------------------------------------------------ */
/* Statements                                                          */
/* ------------------------------------------------------------------ */

static MGLStmt *stmt_alloc(MGLParser *p, uint32_t kind, uint32_t line);

static MGLStmt *parse_block(MGLParser *p)
{
    uint32_t line = tk_line(p);
    if (!expect_punct(p, "{")) {
        return NULL;
    }
    MGLStmt *s = stmt_alloc(p, MGL_STMT_COMPOUND, line);
    if (!s) {
        return NULL;
    }
    while (!ops_at(p, "}") && tk(p, 0)->kind != MGLGLSL_TOK_END) {
        if (tk(p, 0)->kind == MGLGLSL_TOK_DIRECTIVE) {
            advance(p);
            continue;
        }
        MGLStmt *sub = parse_statement(p);
        if (!sub) {
            break;
        }
        MGLStmt **stmts = (MGLStmt **)realloc(
            s->u.compound.stmts, (s->u.compound.count + 1) * sizeof(MGLStmt *));
        if (!stmts) {
            free_stmt(sub);
            parse_error(p, "out of memory");
            break;
        }
        s->u.compound.stmts = stmts;
        s->u.compound.stmts[s->u.compound.count++] = sub;
    }
    expect_punct(p, "}");
    return s;
}

static MGLStmt *parse_decl_stmt(MGLParser *p, uint32_t line)
{
    MGLDecl *d = parse_declaration(p);
    if (!d) {
        return NULL;
    }
    record_decl_constants(p, d);
    MGLStmt *s = stmt_alloc(p, MGL_STMT_DECL, line);
    if (s) {
        s->u.decl.decl = d;
    }
    return s;
}

/* GLSL 4.60 §6.4: a case label is a *constant expression*, not necessarily a
 * literal token.  Real shaders rely on that — Sodium 0.5.3/0.5.13's
 * `assets/sodium/shaders/include/fog.glsl` labels its switch with `const int`
 * identifiers (FOG_SHAPE_SPHERICAL / FOG_SHAPE_CYLINDRICAL).  The AST keeps
 * such a label as MGL_EXPR_VAR_REF, and every consumer downstream (sema, the
 * AIR statement codegen) only understands MGL_EXPR_LITERAL, so the program
 * was rejected with "codegen: case value must be a constant integer".
 *
 * Fold the label into a literal while the compile-time constant table is still
 * available.  A label that is not a constant expression is left untouched so
 * it keeps failing with the existing diagnostic instead of silently becoming
 * an arbitrary value. */
static void fold_case_label(MGLParser *p, MGLExpr **value)
{
    if (!p || !value || !*value) {
        return;
    }
    MGLExpr *e = *value;
    if (e->kind == MGL_EXPR_LITERAL) {
        return;
    }
    MGLConstVal cv;
    if (!eval_const_val(p, e, &cv) || cv.size != 1) {
        return;
    }
    if (cv.base != MGL_AST_TYPE_INT && cv.base != MGL_AST_TYPE_UINT) {
        return;
    }
    MGLExpr *lit = expr_alloc(p, MGL_EXPR_LITERAL, e->line);
    if (!lit) {
        return;
    }
    lit->u.literal.base = cv.base;
    lit->u.literal.value = (double)const_val_to_int(&cv);
    free_expr(e);
    *value = lit;
}

static MGLStmt *parse_statement(MGLParser *p)
{
    uint32_t line = tk_line(p);
    if (ops_at(p, "{")) {
        return parse_block(p);
    }
    if (eat_ident(p, "if")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_IF, line);
        if (!s) {
            return NULL;
        }
        expect_punct(p, "(");
        s->u.ifs.cond = parse_expression(p);
        expect_punct(p, ")");
        s->u.ifs.then = parse_statement(p);
        if (eat_ident(p, "else")) {
            s->u.ifs.else_ = parse_statement(p);
        }
        return s;
    }
    if (eat_ident(p, "for")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_FOR, line);
        if (!s) {
            return NULL;
        }
        expect_punct(p, "(");
        if (ops_at(p, ";")) {
            advance(p);
        } else if (at_decl_start(p)) {
            s->u.loop.init = parse_decl_stmt(p, line);
        } else {
            MGLExpr *e = parse_expression(p);
            expect_punct(p, ";");
            MGLStmt *init = stmt_alloc(p, MGL_STMT_EXPR, line);
            if (init) {
                init->u.expr.expr = e;
            }
            s->u.loop.init = init;
        }
        if (!ops_at(p, ";")) {
            s->u.loop.cond = parse_expression(p);
        }
        expect_punct(p, ";");
        if (!ops_at(p, ")")) {
            if (!ops_at(p, ";")) {
                s->u.loop.incr = parse_expression(p);
            }
            if (ops_at(p, ";")) {
                advance(p);
            }
        }
        expect_punct(p, ")");
        s->u.loop.body = parse_statement(p);
        return s;
    }
    if (eat_ident(p, "while")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_WHILE, line);
        if (!s) {
            return NULL;
        }
        expect_punct(p, "(");
        s->u.whilex.cond = parse_expression(p);
        expect_punct(p, ")");
        s->u.whilex.body = parse_statement(p);
        return s;
    }
    if (eat_ident(p, "do")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_DO_WHILE, line);
        if (!s) {
            return NULL;
        }
        s->u.whilex.body = parse_statement(p);
        if (!eat_ident(p, "while")) {
            parse_error(p, "expected 'while' at line %u", tk_line(p));
        }
        expect_punct(p, "(");
        s->u.whilex.cond = parse_expression(p);
        expect_punct(p, ")");
        expect_punct(p, ";");
        return s;
    }
    if (eat_keyword(p, "switch")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_SWITCH, line);
        if (!s) {
            return NULL;
        }
        expect_punct(p, "(");
        s->u.switchx.cond = parse_expression(p);
        expect_punct(p, ")");
        s->u.switchx.body = parse_statement(p);
        return s;
    }
    if (eat_keyword(p, "case")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_CASE, line);
        if (!s) {
            return NULL;
        }
        s->u.casex.value = parse_expression(p);
        fold_case_label(p, &s->u.casex.value);
        expect_punct(p, ":");
        return s;
    }
    if (eat_keyword(p, "default")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_DEFAULT, line);
        expect_punct(p, ":");
        return s;
    }
    if (eat_ident(p, "break")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_BREAK, line);
        expect_punct(p, ";");
        return s;
    }
    if (eat_ident(p, "continue")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_CONTINUE, line);
        expect_punct(p, ";");
        return s;
    }
    if (eat_ident(p, "return")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_RETURN, line);
        if (!s) {
            return NULL;
        }
        if (!ops_at(p, ";")) {
            s->u.ret.value = parse_expression(p);
        }
        expect_punct(p, ";");
        return s;
    }
    if (eat_ident(p, "discard")) {
        MGLStmt *s = stmt_alloc(p, MGL_STMT_DISCARD, line);
        expect_punct(p, ";");
        return s;
    }

    /* null / empty statement (GLSL expression_statement with omitted expr) */
    if (ops_at(p, ";")) {
        advance(p);
        return stmt_alloc(p, MGL_STMT_EXPR, line);
    }

    /* Is this a declaration (qualifier or type keyword first)? */
    if (at_decl_start(p)) {
        return parse_decl_stmt(p, line);
    }

    MGLExpr *e = parse_expression(p);
    if (!e) {
        return NULL;
    }
    expect_punct(p, ";");
    MGLStmt *s = stmt_alloc(p, MGL_STMT_EXPR, line);
    if (s) {
        s->u.expr.expr = e;
    }
    return s;
}

static int at_decl_start(MGLParser *p)
{
    static const char *kw[] = {
        "float", "int", "uint", "bool", "double", "int64_t", "uint64_t", "void",
        "vec2", "vec3", "vec4", "mat2", "mat3", "mat4",
        "mat2x2", "mat2x3", "mat2x4", "mat3x2", "mat3x3", "mat3x4",
        "mat4x2", "mat4x3", "mat4x4",
        "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4",
        "bvec2", "bvec3", "bvec4", "dvec2", "dvec3", "dvec4",
        "dmat2", "dmat3", "dmat4", "dmat2x2", "dmat2x3", "dmat2x4",
        "dmat3x2", "dmat3x3", "dmat3x4", "dmat4x2", "dmat4x3", "dmat4x4",
        "const", "uniform", "struct", "sampler2D", "samplerCube",
        "flat", "smooth", "invariant", "precise", "lowp", "mediump", "highp",
        "in", "out", "inout",
    };
    size_t i;
    for (i = 0; i < sizeof(kw) / sizeof(kw[0]); i++) {
        if (at_keyword(p, kw[i])) {
            return 1;
        }
    }
    /* Previously defined user struct type name. */
    if (at_any_ident(p)) {
        char *name = dup_current(p);
        int hit = name && is_struct_type_name(p, name);
        free(name);
        if (hit) {
            return 1;
        }
    }
    return 0;
}

static MGLStmt *stmt_alloc(MGLParser *p, uint32_t kind, uint32_t line)
{
    (void)p;
    MGLStmt *s = (MGLStmt *)calloc(1, sizeof(*s));
    if (s) {
        s->kind = kind;
        s->line = line;
    }
    return s;
}

/* ------------------------------------------------------------------ */
/* Declarations                                                        */
/* ------------------------------------------------------------------ */

static MGLDecl *parse_declaration(MGLParser *p)
{
    uint32_t line = tk_line(p);
    MGLDecl *d = (MGLDecl *)calloc(1, sizeof(*d));
    if (!d) {
        return NULL;
    }
    d->line = line;
    d->layout_location = -1;   /* "unspecified", per mgl_glsl_ast.h */
    d->layout_index = -1;      /* dual-source blend index, unspecified */
    d->layout_component = -1;
    d->layout_binding = -1;    /* "unspecified", per mgl_glsl_ast.h */
    d->layout_offset = -1;     /* atomic-counter offset, -1 = unspecified */
    d->layout_vertices = -1;   /* TCS: layout(vertices=N), unspecified */
    d->layout_max_vertices = -1; /* GS: layout(max_vertices=N), unspecified */
    /* -1 = unspecified; a later stage-level declaration must not
     * overwrite an earlier explicit invocations value with this default. */
    d->layout_invocations = -1;
    d->layout_stream = -1;   /* GS output stream, -1 = unspecified (0) */
    d->layout_xfb_buffer = -1;
    d->layout_xfb_offset = -1;
    d->layout_xfb_stride = -1;
    d->layout_local_size_x = -1;
    d->layout_local_size_y = -1;
    d->layout_local_size_z = -1;
    d->layout_primitive = MGL_AST_TES_DEFAULT;      /* TES mode / GS in topology */
    d->layout_primitive_out = MGL_AST_GS_OUT_DEFAULT;
    d->layout_spacing = MGL_AST_SPACING_DEFAULT;
    d->layout_winding = MGL_AST_WINDING_DEFAULT;
    d->layout_point_mode = 0;
    d->layout_early_fragment_tests = 0;
    d->layout_depth = MGL_DEPTH_LAYOUT_ANY;
    int extra_bad = 0;
    int saw_layout = 0;

    /* qualifiers and storage */
more_qualifiers:
    for (;;) {
        if (eat_ident(p, "const")) {
            d->qualifiers |= MGL_AST_Q_CONST;
        } else if (eat_ident(p, "in")) {
            d->qualifiers |= MGL_AST_Q_IN;
        } else if (eat_ident(p, "out")) {
            d->qualifiers |= MGL_AST_Q_OUT;
        } else if (eat_ident(p, "inout")) {
            d->qualifiers |= MGL_AST_Q_IN | MGL_AST_Q_OUT;
        } else if (eat_ident(p, "uniform")) {
            d->qualifiers |= MGL_AST_Q_UNIFORM;
        } else if (eat_keyword(p, "buffer")) {
            d->qualifiers |= MGL_AST_Q_BUFFER;
        } else if (eat_keyword(p, "shared")) {
            d->qualifiers |= MGL_AST_Q_SHARED;
        } else if (eat_keyword(p, "flat")) {
            d->qualifiers |= MGL_AST_Q_FLAT;
        } else if (eat_keyword(p, "smooth")) {
            d->qualifiers |= MGL_AST_Q_SMOOTH;
        } else if (eat_keyword(p, "noperspective")) {
            d->qualifiers |= MGL_AST_Q_NOPERSPECTIVE;
        } else if (eat_keyword(p, "centroid")) {
            d->qualifiers |= MGL_AST_Q_CENTROID;
        } else if (eat_keyword(p, "sample")) {
            d->qualifiers |= MGL_AST_Q_SAMPLE;
        } else if (eat_keyword(p, "patch")) {
            d->qualifiers |= MGL_AST_Q_PATCH;
        } else if (eat_keyword(p, "invariant")) {
            d->qualifiers |= MGL_AST_Q_INVARIANT;
        } else if (eat_keyword(p, "precise")) {
            d->qualifiers |= MGL_AST_Q_PRECISE;
        } else if (eat_keyword(p, "readonly")) {
            d->qualifiers |= MGL_AST_Q_READONLY;
        } else if (eat_keyword(p, "writeonly")) {
            d->qualifiers |= MGL_AST_Q_WRITEONLY;
        } else if (eat_keyword(p, "coherent") ||
                   eat_keyword(p, "volatile") ||
                   eat_keyword(p, "restrict")) {
            extra_bad = 1;
        } else if (p->in_struct &&
                   ((at_ident(p, "attribute") &&
                     mglGLSLClassifyWord(p->tu, "attribute", 9) !=
                         MGL_GLSL_WORD_IDENT &&
                     eat_ident(p, "attribute")) ||
                    (at_ident(p, "varying") &&
                     mglGLSLClassifyWord(p->tu, "varying", 7) !=
                         MGL_GLSL_WORD_IDENT &&
                     eat_ident(p, "varying")))) {
            extra_bad = 1;
        } else if (at_keyword(p, "lowp") || at_keyword(p, "mediump") ||
                   at_keyword(p, "highp")) {
            /* precision qualifier consumed; recorded on the type later */
            uint32_t prec = eat_precision_qualifier(p);
            if (p->decl_precision == 0) {
                p->decl_precision = prec;
            }
        } else {
            break;
        }
    }

    /* layout(...) -- also allow layout(...) in <140 shaders because
     * mgl_legacy_compat.c injects layout(location = N) for renamed builtins. */
    if ((at_keyword(p, "layout") ||
         (at_ident(p, "layout") && ops_at_off(p, 1, "("))) &&
        eat_ident(p, "layout")) {
        saw_layout = 1;
        if (!expect_punct(p, "(")) {
            free(d);
            return NULL;
        }
        while (tk(p, 0)->kind != MGLGLSL_TOK_END && !ops_at(p, ")")) {
            if (!at_any_ident(p)) {
                parse_error(p, "expected layout qualifier at line %u",
                            tk_line(p));
                break;
            }
            const MGLGLSLToken *t = tk(p, 0);
            size_t n = (size_t)(t->end - t->start);
            const char *s = p->ts->src + t->start;

            /* classification: layout flag or key = value */
            int is_flag =
                (n == 6 && memcmp(s, "std140", 6) == 0) ||
                (n == 6 && memcmp(s, "std430", 6) == 0) ||
                (n == 6 && memcmp(s, "shared", 6) == 0) ||
                (n == 6 && memcmp(s, "packed", 6) == 0) ||
                (n == 9 && memcmp(s, "row_major", 9) == 0) ||
                (n == 12 && memcmp(s, "column_major", 12) == 0) ||
                (n == 8 && memcmp(s, "invariant", 8) == 0) ||
                (n == 13 && memcmp(s, "push_constant", 13) == 0) ||
                (n == 16 && memcmp(s, "origin_upper_left", 16) == 0) ||
                (n == 20 && memcmp(s, "pixel_center_integer", 20) == 0) ||
                (n == 15 && memcmp(s, "local_size_x_id", 15) == 0) ||
                /* tessellation/geometry layout flags (M3) */
                (n == 8 && memcmp(s, "isolines", 8) == 0) ||
                (n == 5 && memcmp(s, "quads", 5) == 0) ||
                (n == 9 && memcmp(s, "triangles", 9) == 0) ||
                (n == 13 && memcmp(s, "equal_spacing", 13) == 0) ||
                (n == 23 && memcmp(s, "fractional_even_spacing", 23) == 0) ||
                (n == 22 && memcmp(s, "fractional_odd_spacing", 22) == 0) ||
                (n == 2 && memcmp(s, "cw", 2) == 0) ||
                (n == 3 && memcmp(s, "ccw", 3) == 0) ||
                (n == 10 && memcmp(s, "point_mode", 10) == 0) ||
                (n == 6 && memcmp(s, "points", 6) == 0) ||
                (n == 5 && memcmp(s, "lines", 5) == 0) ||
                (n == 10 && memcmp(s, "line_strip", 10) == 0) ||
                (n == 15 && memcmp(s, "lines_adjacency", 15) == 0) ||
                (n == 14 && memcmp(s, "triangle_strip", 14) == 0) ||
                (n == 19 && memcmp(s, "triangles_adjacency", 19) == 0) ||
                (n == 20 && memcmp(s, "early_fragment_tests", 20) == 0) ||
                (n == 19 && memcmp(s, "post_depth_coverage", 19) == 0) ||
                (n == 9 && memcmp(s, "depth_any", 9) == 0) ||
                (n == 13 && memcmp(s, "depth_greater", 13) == 0) ||
                (n == 10 && memcmp(s, "depth_less", 10) == 0) ||
                (n == 15 && memcmp(s, "depth_unchanged", 15) == 0) ||
                blend_support_layout_bits(s, n) != 0u ||
                is_image_format_layout(s, n);
            int has_value = at_peek_punct(p, 1, "=");

            if (!is_flag && !has_value) {
                /* `layout(binding)` without `=` is illegal (420pack binding
                 * tests). Other bare idents (e.g. trailing `in`) are left
                 * for the caller. */
                if (n == 7 && memcmp(s, "binding", 7) == 0) {
                    advance(p);
                    parse_error(p,
                        "layout(binding) requires an integer constant at line %u",
                        tk_line(p));
                    continue;
                }
                /* e.g. `in`, `out` after `)` — leave it for the caller */
                break;
            }
            advance(p); /* consume the layout identifier */

            if (n == 6 && memcmp(s, "std140", 6) == 0) {
                d->layout = MGL_AST_LAYOUT_STD140;
            } else if (n == 6 && memcmp(s, "std430", 6) == 0) {
                d->layout = MGL_AST_LAYOUT_STD430;
            } else if (n == 6 && memcmp(s, "shared", 6) == 0) {
                d->layout = MGL_AST_LAYOUT_SHARED;
            } else if (n == 6 && memcmp(s, "packed", 6) == 0) {
                d->layout = MGL_AST_LAYOUT_PACKED;
            } else if (n == 9 && memcmp(s, "row_major", 9) == 0) {
                d->matrix_major = MGL_AST_MATRIX_ROW_MAJOR;
            } else if (n == 12 && memcmp(s, "column_major", 12) == 0) {
                d->matrix_major = MGL_AST_MATRIX_COL_MAJOR;
            } else if (n == 8 && memcmp(s, "isolines", 8) == 0) {
                d->layout_primitive = MGL_AST_TES_ISOLINES;
            } else if (n == 5 && memcmp(s, "quads", 5) == 0) {
                d->layout_primitive = MGL_AST_TES_QUADS;
            } else if (n == 9 && memcmp(s, "triangles", 9) == 0) {
                d->layout_primitive = MGL_AST_TES_TRIANGLES;
            } else if (n == 13 && memcmp(s, "equal_spacing", 13) == 0) {
                d->layout_spacing = MGL_AST_SPACING_EQUAL;
            } else if (n == 23 && memcmp(s, "fractional_even_spacing", 23) == 0) {
                d->layout_spacing = MGL_AST_SPACING_FRACTIONAL_EVEN;
            } else if (n == 22 && memcmp(s, "fractional_odd_spacing", 22) == 0) {
                d->layout_spacing = MGL_AST_SPACING_FRACTIONAL_ODD;
            } else if (n == 2 && memcmp(s, "cw", 2) == 0) {
                d->layout_winding = MGL_AST_WINDING_CW;
            } else if (n == 3 && memcmp(s, "ccw", 3) == 0) {
                d->layout_winding = MGL_AST_WINDING_CCW;
            } else if (n == 10 && memcmp(s, "point_mode", 10) == 0) {
                d->layout_point_mode = 1;
            } else if (n == 20 && memcmp(s, "early_fragment_tests", 20) == 0) {
                d->layout_early_fragment_tests = 1;
            } else if (n == 19 && memcmp(s, "post_depth_coverage", 19) == 0) {
                d->layout_post_depth_coverage = 1;
            } else if (n == 9 && memcmp(s, "depth_any", 9) == 0) {
                d->layout_depth = MGL_DEPTH_LAYOUT_ANY;
            } else if (n == 13 && memcmp(s, "depth_greater", 13) == 0) {
                d->layout_depth = MGL_DEPTH_LAYOUT_GREATER;
            } else if (n == 10 && memcmp(s, "depth_less", 10) == 0) {
                d->layout_depth = MGL_DEPTH_LAYOUT_LESS;
            } else if (n == 15 && memcmp(s, "depth_unchanged", 15) == 0) {
                d->layout_depth = MGL_DEPTH_LAYOUT_UNCHANGED;
            } else if (blend_support_layout_bits(s, n) != 0u) {
                /* GLSL ES 3.20 §4.4.2.3 / KHR_blend_equation_advanced: only
                 * valid once the extension is enabled. */
                if (!p->tu || p->tu->ext_blend_equation_advanced != 1u) {
                    parse_error(p,
                        "'%.*s' requires #extension "
                        "GL_KHR_blend_equation_advanced at line %u",
                        (int)n, s, tk_line(p));
                }
                d->layout_blend_support |= blend_support_layout_bits(s, n);
            } else if (match_image_format_layout(s, n)) {
                d->layout_image_format = match_image_format_layout(s, n);
            } else if (n == 6 && memcmp(s, "points", 6) == 0) {
                d->layout_primitive = MGL_AST_GS_IN_POINTS;
            } else if (n == 5 && memcmp(s, "lines", 5) == 0) {
                d->layout_primitive = MGL_AST_GS_IN_LINES;
            } else if (n == 10 && memcmp(s, "line_strip", 10) == 0) {
                d->layout_primitive_out = MGL_AST_GS_OUT_LINE_STRIP;
            } else if (n == 15 && memcmp(s, "lines_adjacency", 15) == 0) {
                d->layout_primitive = MGL_AST_GS_IN_LINES_ADJACENCY;
            } else if (n == 14 && memcmp(s, "triangle_strip", 14) == 0) {
                d->layout_primitive_out = MGL_AST_GS_OUT_TRIANGLE_STRIP;
            } else if (n == 19 && memcmp(s, "triangles_adjacency", 19) == 0) {
                d->layout_primitive = MGL_AST_GS_IN_TRIANGLES_ADJACENCY;
            }

            if (has_value) {
                expect_punct(p, "=");
                const int need_int = layout_key_takes_int(s, n);
                if (need_int && layout_value_is_expression(p)) {
                    int64_t value = 0;
                    if (!parse_layout_const_int(p, &value)) {
                        parse_error(p,
                            "layout(%.*s) requires an integer constant "
                            "expression at line %u",
                            (int)n, s, tk_line(p));
                    } else if (value < 0) {
                        parse_error(p,
                            "layout(%.*s) must be >= 0 at line %u",
                            (int)n, s, tk_line(p));
                    } else {
                        apply_layout_int(p, d, s, n, value);
                    }
                } else if (at_num(p)) {
                    if (need_int && !at_int_num(p)) {
                        parse_error(p,
                            "layout(%.*s) requires an integer constant at line %u",
                            n, s, tk_line(p));
                    } else if (need_int) {
                        apply_layout_int(p, d, s, n, (int64_t)cur_double(p));
                    }
                    advance(p);
                } else if (n == 7 && memcmp(s, "binding", 7) == 0 &&
                           ops_at(p, "-")) {
                    /* `binding = -1` tokenizes as '-' + number. */
                    parse_error(p,
                        "layout(binding) must be >= 0 at line %u",
                        tk_line(p));
                    advance(p);
                    if (at_num(p)) {
                        advance(p);
                    }
                } else if (at_any_ident(p)) {
                    /* GLSL 4.60 §4.4: integer layout values are integer
                     * literals, not identifiers or const variables. */
                    if (n == 7 && memcmp(s, "binding", 7) == 0) {
                        parse_error(p,
                            "layout(binding) requires an integer constant at line %u",
                            tk_line(p));
                    } else if ((n == 8 && memcmp(s, "location", 8) == 0) ||
                               (n == 9 && memcmp(s, "component", 9) == 0) ||
                               (n == 6 && memcmp(s, "offset", 6) == 0)) {
                        parse_error(p,
                            "layout(%.*s) requires an integer constant at line %u",
                            n, s, tk_line(p));
                    }
                    advance(p);
                } else {
                    parse_error(p, "expected value in layout() at line %u",
                                tk_line(p));
                }
            }

            if (!eat_punct(p, ",")) {
                break;
            }
        }
        expect_punct(p, ")");
        /* storage qualifiers may follow layout(...): e.g. "layout(...) in ..." */
        goto more_qualifiers;
    }

    /* `layout(...) in/out;` stage-level declarations (compute workgroup
     * size, TCS vertices, TES mode, GS topologies) have no type or
     * variable; the caller advances past the `;`.  Tessellation/geometry
     * layout is recorded on the translation unit for sema + backend. */
    if (ops_at(p, ";")) {
        MGLTranslationUnit *tu = p->tu;
        /* GLSL §4.4.5: `layout(binding=N) buffer;` is illegal — binding
         * applies to a block declaration, not a default layout qualifier. */
        if ((d->qualifiers & MGL_AST_Q_BUFFER) && d->layout_binding >= 0) {
            parse_error(p,
                        "layout(binding) is not allowed on a default buffer "
                        "layout qualifier at line %u",
                        tk_line(p));
        }
        /* `points` is valid on both sides of a geometry stage declaration.
         * The layout parser sees the token before it sees the trailing
         * storage qualifier, so classify it here once `in`/`out` is known. */
        if ((d->qualifiers & MGL_AST_Q_OUT) &&
            d->layout_primitive == MGL_AST_GS_IN_POINTS) {
            d->layout_primitive = MGL_AST_TES_DEFAULT;
            d->layout_primitive_out = MGL_AST_GS_OUT_POINTS;
        }
        /* GL 4.6 §11.1.2gs: a second geometry output-primitive or
         * max_vertices declaration with a different value is a link-time
         * error; reject it at parse time so the program fails to build. */
        /* TU layout_max_vertices is -1 until declared (explicit 0 is a
         * degenerate no-output program). */
        if (d->layout_max_vertices >= 0 &&
            tu->layout_max_vertices >= 0 &&
            tu->layout_max_vertices != d->layout_max_vertices) {
            parse_error(p, "conflicting max_vertices declarations (%d vs %d)",
                        tu->layout_max_vertices, d->layout_max_vertices);
        }
        if (d->layout_primitive_out != MGL_AST_GS_OUT_DEFAULT &&
            tu->layout_primitive_out != MGL_AST_GS_OUT_DEFAULT &&
            tu->layout_primitive_out != d->layout_primitive_out) {
            parse_error(p, "conflicting geometry output primitive declarations");
        }
        if (d->layout_primitive != MGL_AST_TES_DEFAULT &&
            tu->layout_primitive != MGL_AST_TES_DEFAULT &&
            tu->layout_primitive != d->layout_primitive) {
            parse_error(p, "conflicting geometry input primitive declarations");
        }
        if (d->layout_vertices >= 0)          tu->layout_vertices = d->layout_vertices;
        if (d->layout_max_vertices >= 0)      tu->layout_max_vertices = d->layout_max_vertices;
        if (d->layout_invocations >= 1)       tu->layout_invocations = d->layout_invocations;
        if (d->layout_stream >= 0)            tu->layout_stream = d->layout_stream;
        if (d->layout_xfb_buffer >= 0)        tu->default_xfb_buffer = d->layout_xfb_buffer;
        if (d->layout_xfb_stride >= 0) {
            int32_t xb = d->layout_xfb_buffer >= 0
                ? d->layout_xfb_buffer
                : (tu->default_xfb_buffer >= 0 ? tu->default_xfb_buffer : 0);
            if (xb >= 0 && xb < 4) {
                if (tu->default_xfb_stride[xb] >= 0 &&
                    tu->default_xfb_stride[xb] != d->layout_xfb_stride) {
                    parse_error(p, "conflicting layout(xfb_stride) declarations (%d vs %d)",
                                tu->default_xfb_stride[xb], d->layout_xfb_stride);
                } else {
                    tu->default_xfb_stride[xb] = d->layout_xfb_stride;
                }
            }
        }
        if (d->layout_primitive != MGL_AST_TES_DEFAULT)
            tu->layout_primitive = d->layout_primitive;
        if (d->layout_primitive_out != MGL_AST_GS_OUT_DEFAULT)
            tu->layout_primitive_out = d->layout_primitive_out;
        if (d->layout_spacing != MGL_AST_SPACING_DEFAULT)
            tu->layout_spacing = d->layout_spacing;
        if (d->layout_winding != MGL_AST_WINDING_DEFAULT)
            tu->layout_winding = d->layout_winding;
        if (d->layout_point_mode)             tu->layout_point_mode = 1;
        if (d->layout_early_fragment_tests)   tu->layout_early_fragment_tests = 1;
        if (d->layout_post_depth_coverage)    tu->layout_post_depth_coverage = 1;
        if (d->layout_depth != MGL_DEPTH_LAYOUT_ANY)
            tu->layout_depth = d->layout_depth;
        tu->layout_blend_support |= d->layout_blend_support;
        if (d->layout_local_size_x >= 0) {
            if (tu->layout_local_size_x >= 0 &&
                tu->layout_local_size_x != d->layout_local_size_x) {
                parse_error(p, "conflicting layout(local_size_x) declarations");
            } else {
                tu->layout_local_size_x = d->layout_local_size_x;
            }
        }
        if (d->layout_local_size_y >= 0) {
            if (tu->layout_local_size_y >= 0 &&
                tu->layout_local_size_y != d->layout_local_size_y) {
                parse_error(p, "conflicting layout(local_size_y) declarations");
            } else {
                tu->layout_local_size_y = d->layout_local_size_y;
            }
        }
        if (d->layout_local_size_z >= 0) {
            if (tu->layout_local_size_z >= 0 &&
                tu->layout_local_size_z != d->layout_local_size_z) {
                parse_error(p, "conflicting layout(local_size_z) declarations");
            } else {
                tu->layout_local_size_z = d->layout_local_size_z;
            }
        }
        /* `layout(std430) buffer;` / `layout(std140) uniform;` set the
         * default packing for subsequent blocks that omit an explicit
         * packing qualifier.  Matrix major (row_major/column_major) is
         * part of the same default (GL 4.6 §4.4.5). */
        if (d->qualifiers & MGL_AST_Q_BUFFER) {
            if (d->layout != MGL_AST_LAYOUT_DEFAULT)
                tu->default_buffer_layout = d->layout;
            if (d->matrix_major != MGL_AST_MATRIX_DEFAULT)
                tu->default_buffer_matrix_major = d->matrix_major;
        }
        if (d->qualifiers & MGL_AST_Q_UNIFORM) {
            if (d->layout != MGL_AST_LAYOUT_DEFAULT)
                tu->default_uniform_layout = d->layout;
            if (d->matrix_major != MGL_AST_MATRIX_DEFAULT)
                tu->default_uniform_matrix_major = d->matrix_major;
        }
        free(d);
        return NULL;
    }

    /* Capture declaration-order default xfb_buffer / stream on out decls so
     * subsequent `layout(xfb_buffer=N) out;` or `layout(stream=N) out;` does
     * not retroactively rewrite earlier outputs. */
    if ((d->qualifiers & MGL_AST_Q_OUT) && !p->in_struct && p->tu) {
        if (d->layout_xfb_buffer < 0 && p->tu->default_xfb_buffer >= 0) {
            d->layout_xfb_buffer = p->tu->default_xfb_buffer;
        }
        if (d->layout_stream < 0 && p->tu->layout_stream >= 0) {
            d->layout_stream = p->tu->layout_stream;
        }
    }

    /* GLSL 4.60 §4.8.1: invariant re-qualification declarations:
     *   invariant gl_Position;
     *   invariant Color;
     *   invariant a, b; */
    if (!p->in_struct && d->qualifiers == MGL_AST_Q_INVARIANT &&
        !saw_layout && !extra_bad && at_any_ident(p) &&
        (ops_at_off(p, 1, ";") || ops_at_off(p, 1, ","))) {
        d->name = dup_current(p);
        d->type = NULL;
        d->next_declarator = NULL;
        advance(p);
        MGLDecl *tail = d;
        while (eat_punct(p, ",")) {
            if (!at_any_ident(p)) {
                parse_error(p, "expected identifier in invariant declaration at line %u",
                            tk_line(p));
                break;
            }
            MGLDecl *nd = (MGLDecl *)calloc(1, sizeof(MGLDecl));
            if (!nd) {
                parse_error(p, "out of memory");
                break;
            }
            nd->line = tk_line(p);
            nd->qualifiers = MGL_AST_Q_INVARIANT;
            nd->name = dup_current(p);
            nd->layout_location = -1;
            nd->layout_component = -1;
            nd->layout_index = -1;
            nd->layout_binding = -1;
            nd->layout_offset = -1;
            nd->layout_stream = -1;
            nd->layout_xfb_buffer = -1;
            nd->layout_xfb_offset = -1;
            nd->layout_xfb_stride = -1;
            nd->layout_vertices = -1;
            nd->layout_max_vertices = -1;
            nd->layout_invocations = -1;
            nd->layout_local_size_x = -1;
            nd->layout_local_size_y = -1;
            nd->layout_local_size_z = -1;
            nd->next_declarator = NULL;
            tail->next_declarator = nd;
            tail = nd;
            advance(p);
        }
        expect_punct(p, ";");
        return d;
    }

    /* GLSL 4.60 §4.1.8 / CTS shaders.negative.non_precision_qualifiers:
     * struct members may only take precision qualifiers. */
    if (p->in_struct &&
        (d->qualifiers != 0u || extra_bad || saw_layout)) {
        parse_error(p,
                    "struct members may only have precision qualifiers at line %u",
                    tk_line(p));
    }

    /* struct definition?  "struct" keyword or a type followed by '{' */
    if (eat_ident(p, "struct")) {
        /* struct name */
        if (at_any_ident(p)) {
            d->type = (MGLTypeSpec *)calloc(1, sizeof(MGLTypeSpec));
            if (!d->type) {
                free(d);
                return NULL;
            }
            d->type->base = MGL_AST_TYPE_STRUCT;
            d->type->name = dup_current(p);
            record_struct_name(p, d->type->name);
            advance(p);
        }
        if (ops_at(p, "{")) {
            advance(p);
            MGLDecl **members = NULL;
            uint32_t mcount = 0;
            int prev_in_struct = p->in_struct;
            p->in_struct = 1;
            while (!ops_at(p, "}") && tk(p, 0)->kind != MGLGLSL_TOK_END) {
                MGLDecl *m = parse_declaration(p);
                if (!m) {
                    break;
                }
                MGLDecl **new_members = (MGLDecl **)realloc(
                    members, (mcount + 1) * sizeof(MGLDecl *));
                if (!new_members) {
                    free_decl(m);
                    parse_error(p, "out of memory");
                    break;
                }
                members = new_members;
                members[mcount++] = m;
            }
            p->in_struct = prev_in_struct;
            expect_punct(p, "}");
            d->struct_members = members;
            d->struct_member_count = mcount;
            if (!d->type) {
                /* Anonymous struct type used as a declarator type:
                 * `out struct { int a; } name[];` */
                d->type = (MGLTypeSpec *)calloc(1, sizeof(MGLTypeSpec));
                if (!d->type) {
                    free_decl(d);
                    return NULL;
                }
                d->type->base = MGL_AST_TYPE_STRUCT;
            }
            /* Type-only definition: `struct S { … };` */
            if (ops_at(p, ";")) {
                expect_punct(p, ";");
                return d;
            }
            /* Inline `struct { … } name` — continue to declarator below. */
        } else if (!d->type) {
            free(d);
            return NULL;
        } else {
            return d;
        }
    } else {
        /* ordinary type */
        d->type = parse_type_spec(p);
        if (!d->type) {
            free(d);
            return NULL;
        }
        if (p->decl_precision) {
            d->type->precision = p->decl_precision;
            p->decl_precision = 0;
        }

        /* block definition:  type { ... } instance;  (UBO/SSBO) */
        if (ops_at(p, "{")) {
            advance(p);
            MGLDecl **members = NULL;
            uint32_t mcount = 0;
            while (!ops_at(p, "}") && tk(p, 0)->kind != MGLGLSL_TOK_END) {
                MGLDecl *m = parse_declaration(p);
                if (!m) {
                    break;
                }
                MGLDecl **new_members = (MGLDecl **)realloc(
                    members, (mcount + 1) * sizeof(MGLDecl *));
                if (!new_members) {
                    free_decl(m);
                    parse_error(p, "out of memory");
                    break;
                }
                members = new_members;
                members[mcount++] = m;
            }
            expect_punct(p, "}");
            d->struct_members = members;
            d->struct_member_count = mcount;
            d->is_block = 1;
            /* instance name */
            if (at_any_ident(p)) {
                d->name = dup_current(p);
                advance(p);
            }
            if (!ops_at(p, ";")) {
                if (at_any_ident(p)) {
                    free(d->name);
                    d->name = dup_current(p);
                    advance(p);
                }
            }
            while (ops_at(p, "[")) {
                advance(p);
                uint32_t sz = parse_array_extent(p);
                expect_punct(p, "]");
                append_array_dim(p, d, sz);
            }
            expect_punct(p, ";");
            return d;
        }
    }

    /* Array specifier on the type before the declarator name, e.g.
     * `float[3] x`, `float[] y`, `float[3] func(...)`. */
    parse_array_specifier_list(p, d);
    uint32_t type_prefix_dims = d->array_count;

    /* GLSL 4.60 grammar: single_declaration may be only a fully specified
     * type (`int;`) or a type followed by a leading comma (`int ,a;`).
     * Nameless `uniform atomic_uint;` is the same production.  Struct and
     * interface-block members still require a name (CTS
     * shaders.declarations.struct_*_attribute_*). */
    if (at_any_ident(p)) {
        d->name = dup_current(p);
        advance(p);
        parse_array_specifier_list(p, d);
        order_type_prefix_dims(d, type_prefix_dims);
    } else if (ops_at(p, ";")) {
        if (p->in_struct) {
            parse_error(p, "struct member missing name at line %u",
                        tk_line(p));
            free_decl(d);
            return NULL;
        }
        expect_punct(p, ";");
        return d;
    } else if (ops_at(p, ",")) {
        if (p->in_struct) {
            parse_error(p, "struct member missing name before comma at "
                        "line %u", tk_line(p));
            free_decl(d);
            return NULL;
        }
        /* Top-level `int ,a;` — fall through to the comma-declarator loop. */
    } else {
        parse_error(p, "expected identifier at line %u", tk_line(p));
        free_decl(d);
        return NULL;
    }

    /* function? */
    if (d->name && ops_at(p, "(")) {
        advance(p);
        while (!ops_at(p, ")") && tk(p, 0)->kind != MGLGLSL_TOK_END) {
            MGLDecl *param = (MGLDecl *)calloc(1, sizeof(*param));
            if (!param) {
                break;
            }
            /* Parameter type_qualifier in any order (GLSL 4.60 §4.3 /
             * ARB_shading_language_420pack): storage, precision, const,
             * and precise may appear interleaved, e.g.
             * `const highp precise in float a`. */
            uint32_t param_prec = MGL_AST_PRECISION_NONE;
            for (;;) {
                if (eat_ident(p, "const")) {
                    param->qualifiers |= MGL_AST_Q_CONST;
                } else if (eat_ident(p, "in")) {
                    param->qualifiers |= MGL_AST_Q_IN;
                } else if (eat_ident(p, "out")) {
                    param->qualifiers |= MGL_AST_Q_OUT;
                } else if (eat_ident(p, "inout")) {
                    param->qualifiers |= MGL_AST_Q_IN | MGL_AST_Q_OUT;
                } else if (eat_keyword(p, "precise")) {
                    param->qualifiers |= MGL_AST_Q_PRECISE;
                } else if (at_keyword(p, "lowp") || at_keyword(p, "mediump") ||
                           at_keyword(p, "highp")) {
                    if (param_prec == MGL_AST_PRECISION_NONE) {
                        param_prec = eat_precision_qualifier(p);
                    } else {
                        (void)eat_precision_qualifier(p);
                    }
                } else {
                    break;
                }
            }
            param->type = parse_type_spec(p);
            if (!param->type) {
                free(param);
                break;
            }
            if (param_prec != MGL_AST_PRECISION_NONE) {
                param->type->precision = param_prec;
            }
            /* Type-prefix arrays: `float[3]` / `float[3] a`. */
            parse_array_specifier_list(p, param);
            if (at_any_ident(p)) {
                param->name = dup_current(p);
                advance(p);
            }
            /* Declarator postfix: `float a[3]`. */
            parse_array_specifier_list(p, param);
            MGLDecl **params = (MGLDecl **)realloc(
                d->params, (d->param_count + 1) * sizeof(MGLDecl *));
            if (!params) {
                free_decl(param);
                parse_error(p, "out of memory");
                break;
            }
            d->params = params;
            d->params[d->param_count++] = param;
            if (!eat_punct(p, ",")) {
                break;
            }
        }
        expect_punct(p, ")");
        /* GLSL `f(void)` is an empty parameter list, not one void param. */
        if (d->param_count == 1 && d->params[0] && d->params[0]->type &&
            d->params[0]->type->base == MGL_AST_TYPE_VOID &&
            !d->params[0]->name) {
            free_decl(d->params[0]);
            free(d->params);
            d->params = NULL;
            d->param_count = 0;
        }
        if (ops_at(p, "{")) {
            MGLStmt *body = parse_block(p);
            if (!body) {
                free(d);
                return NULL;
            }
            d->body = body;
        } else {
            expect_punct(p, ";");
        }
        /* Mark as function even with zero parameters / no body so sema
         * does not treat `float f();` as a variable. */
        d->return_type = d->type;
        return d;
    }

    /* Comma-separated additional declarators share the declaration's
     * type spec, qualifiers and layout header (GLSL 4.60 §4.1: `int a,
     * b[2], c = 3;`).  Each node owns its name, array dims and
     * initializer; the type spec itself stays owned by the first
     * declarator. */
    {
        MGLDecl *tail = d;
        for (;;) {
            if (eat_punct(p, "=")) {
                tail->init = parse_initializer(p);
            }
            if (!eat_punct(p, ",")) {
                break;
            }
            MGLDecl *nd = (MGLDecl *)calloc(1, sizeof(*nd));
            if (!nd) {
                break;
            }
            *nd = *tail;
            nd->next_declarator = NULL;
            nd->type_shared = 1;       /* type owned by the first node */
            if (tail->layout_xfb_offset >= 0 || tail->layout_xfb_offset_auto) {
                nd->layout_xfb_offset = -1;
                nd->layout_xfb_offset_auto = 1u;
            }
            nd->name = NULL;
            nd->array_dims = NULL;
            nd->array_count = 0;
            nd->init = NULL;
            nd->body = NULL;
            nd->params = NULL;
            nd->param_count = 0;
            nd->return_type = NULL;
            nd->struct_members = NULL;
            nd->struct_member_count = 0;
            nd->line = tk_line(p);
            if (!at_any_ident(p)) {
                parse_error(p, "expected identifier at line %u", tk_line(p));
                free_decl(nd);
                break;
            }
            nd->name = dup_current(p);
            advance(p);
            /* Inherit type-prefix dims (`float[3] a, b`) then allow
             * per-declarator postfix dims. */
            for (uint32_t i = 0; i < type_prefix_dims; i++) {
                append_array_dim(p, nd, d->array_dims[d->array_count -
                                                      type_prefix_dims + i]);
            }
            parse_array_specifier_list(p, nd);
            order_type_prefix_dims(nd, type_prefix_dims);
            tail->next_declarator = nd;
            tail = nd;
        }
    }

    expect_punct(p, ";");
    return d;
}

/* Desktop GLSL accepts ES-style default precision statements as no-ops.
 * Consume them at translation-unit scope without creating an AST declaration. */
static int parse_precision_statement(MGLParser *p)
{
    if (!eat_keyword(p, "precision")) {
        return 0;
    }
    if (eat_precision_qualifier(p) == MGL_AST_PRECISION_NONE) {
        parse_error(p, "expected precision qualifier at line %u", tk_line(p));
        return 1;
    }
    if (!at_any_ident(p)) {
        parse_error(p, "expected type at line %u", tk_line(p));
        return 1;
    }
    advance(p); /* scalar or opaque type; the default has no desktop effect */
    expect_punct(p, ";");
    return 1;
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

/* Preprocess conditional directives (#ifdef/#ifndef/#else/#endif) by
 * dropping tokens of inactive branches; #define names are recorded so
 * #ifdef evaluates them (macro bodies are not expanded here).  #version/
 * #extension/#pragma directives are kept. */
/* Extract the identifier after a directive keyword, bounded by the
 * directive token (one source line): scanning past the token would run
 * into following lines and swallow the whole file as the "name". */
static size_t pp_directive_name(const char *d, size_t n, size_t kw,
                                const char **nm_out)
{
    const char *p = d + kw;
    const char *end = d + n;
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    const char *start = p;
    while (p < end && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r')
        p++;
    *nm_out = start;
    return (size_t)(p - start);
}

static void preprocess_tokens(MGLTokenStream *ts)
{
    enum { MAX_DEPTH = 32, MAX_DEFS = 64, MAX_NAME = 63 };
    int active[MAX_DEPTH];
    int parent_active[MAX_DEPTH];
    int depth = 0;
    char defs[MAX_DEFS][MAX_NAME + 1];
    uint32_t def_count = 0;

    uint32_t out = 0;
    for (uint32_t i = 0; i < (uint32_t)ts->count; i++) {
        MGLGLSLToken *t = &ts->tok[i];
        int cur_active = (depth == 0) ? 1 : active[depth - 1];
        if (t->kind != MGLGLSL_TOK_DIRECTIVE) {
            if (cur_active) ts->tok[out++] = *t;
            continue;
        }
        const char *d = ts->src + t->start;
        size_t n = (size_t)(t->end - t->start);
        int is_kw = (n >= 6 && memcmp(d, "#ifdef", 6) == 0 &&
                     (n == 6 || d[6] == ' '));
        if (is_kw) {
            if (depth >= MAX_DEPTH) break;
            int cond = 0;
            if (cur_active) {
                const char *nm;
                size_t nl = pp_directive_name(d, n, 6, &nm);
                for (uint32_t k = 0; k < def_count; k++) {
                    if (strlen(defs[k]) == nl && memcmp(defs[k], nm, nl) == 0) {
                        cond = 1;
                        break;
                    }
                }
            }
            parent_active[depth] = cur_active;
            active[depth] = cur_active && cond;
            depth++;
            continue;
        }
        if (n >= 7 && memcmp(d, "#ifndef", 7) == 0 &&
            (n == 7 || d[7] == ' ')) {
            if (depth >= MAX_DEPTH) break;
            int cond = 1;
            if (cur_active) {
                const char *nm;
                size_t nl = pp_directive_name(d, n, 7, &nm);
                for (uint32_t k = 0; k < def_count; k++) {
                    if (strlen(defs[k]) == nl && memcmp(defs[k], nm, nl) == 0) {
                        cond = 0;
                        break;
                    }
                }
            }
            parent_active[depth] = cur_active;
            active[depth] = cur_active && cond;
            depth++;
            continue;
        }
        if (n >= 5 && memcmp(d, "#else", 5) == 0 &&
            (n == 5 || d[5] == ' ')) {
            if (depth > 0) {
                active[depth - 1] =
                    parent_active[depth - 1] && !active[depth - 1];
            }
            continue;
        }
        if (n >= 6 && memcmp(d, "#endif", 6) == 0 &&
            (n == 6 || d[6] == ' ')) {
            if (depth > 0) depth--;
            continue;
        }
        if (n >= 7 && memcmp(d, "#define", 7) == 0 &&
            (n == 7 || d[7] == ' ' || d[7] == '\t')) {
            if (cur_active) {
                const char *nm;
                size_t nl = pp_directive_name(d, n, 7, &nm);
                if (nl > 0 && nl <= MAX_NAME && def_count < MAX_DEFS) {
                    memcpy(defs[def_count], nm, nl);
                    defs[def_count][nl] = 0;
                    def_count++;
                }
            }
            continue;
        }
        if (n >= 6 && memcmp(d, "#undef", 6) == 0 &&
            (n == 6 || d[6] == ' ')) {
            const char *nm;
            size_t nl = pp_directive_name(d, n, 6, &nm);
            for (uint32_t k = 0; k < def_count; k++) {
                if (strlen(defs[k]) == nl && memcmp(defs[k], nm, nl) == 0) {
                    memmove(&defs[k], &defs[k + 1],
                            (def_count - k - 1) * sizeof(defs[0]));
                    def_count--;
                    break;
                }
            }
            continue;
        }
        if (cur_active) ts->tok[out++] = *t;
    }
    ts->count = out;
}

static int pp_is_ident_start(char c)
{
    return isalpha((unsigned char)c) || c == '_';
}

static int pp_is_ident_char(char c)
{
    return isalnum((unsigned char)c) || c == '_';
}

static int pp_is_digit(char c)
{
    return c >= '0' && c <= '9';
}

/* Object-like macro expansion: collect `#define NAME value` lines and
 * replace NAME occurrences outside directives with the value text.  Runs
 * before tokenizing so macro values lex as normal tokens. */
static __attribute__((unused)) char *preprocess_macros(const char *src, size_t len)
{
    enum { MAX_MACROS = 64, MAX_NAME = 64, MAX_VAL = 256 };
    char names[MAX_MACROS][MAX_NAME];
    char vals[MAX_MACROS][MAX_VAL];
    uint32_t mcount = 0;

    const char *p = src;
    const char *end = src + len;
    while (p < end) {
        const char *eol = (const char *)memchr(p, '\n', (size_t)(end - p));
        if (!eol) eol = end;
        const char *line = p;
        size_t llen = (size_t)(eol - p);
        const char *c = line;
        while (c < eol && (*c == ' ' || *c == '\t')) c++;
        if (c + 7 <= eol && memcmp(c, "#define", 7) == 0 &&
            (c + 7 == eol || c[7] == ' ' || c[7] == '\t')) {
            c += 7;
            while (c < eol && (*c == ' ' || *c == '\t')) c++;
            size_t nlen = 0;
            while (c + nlen < eol &&
                   (pp_is_ident_char(c[nlen]) || (nlen > 0 && pp_is_digit(c[nlen])))) {
                nlen++;
            }
            if (nlen > 0 && nlen < MAX_NAME) {
                size_t vstart = nlen;
                while (vstart < llen && (c[vstart] == ' ' || c[vstart] == '\t')) {
                    vstart++;
                }
                size_t vlen = (size_t)(eol - (c + vstart));
                if (vlen > MAX_VAL - 1) vlen = MAX_VAL - 1;
                if (mcount < MAX_MACROS) {
                    memcpy(names[mcount], c, nlen);
                    names[mcount][nlen] = 0;
                    memcpy(vals[mcount], c + vstart, vlen);
                    vals[mcount][vlen] = 0;
                    mcount++;
                }
            }
        }
        p = eol + 1;
    }

    /* Expand into a fresh buffer. */
    size_t cap = len + 1024;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t o = 0;
    p = src;
    int line_start = 1;
    while (p < end) {
        if (line_start && *p == '#') {
            const char *eol = (const char *)memchr(p, '\n', (size_t)(end - p));
            size_t n = eol ? (size_t)(eol - p) + 1 : (size_t)(end - p);
            if (o + n + 1 > cap) {
                cap = cap * 2 + n;
                char *no = (char *)realloc(out, cap);
                if (!no) { free(out); return NULL; }
                out = no;
            }
            memcpy(out + o, p, n);
            o += n;
            p += n;
            line_start = 1;
            continue;
        }
        if (pp_is_ident_start(*p)) {
            const char *s = p;
            size_t ilen = 0;
            while (p < end && (pp_is_ident_char(*p) || pp_is_digit(*p))) {
                p++;
                ilen++;
            }
            const char *val = NULL;
            for (uint32_t i = 0; i < mcount; i++) {
                if (strlen(names[i]) == ilen &&
                    memcmp(names[i], s, ilen) == 0) {
                    val = vals[i];
                    break;
                }
            }
            if (val) {
                size_t vlen = strlen(val);
                if (o + vlen + 1 > cap) {
                    cap = cap * 2 + vlen;
                    char *no = (char *)realloc(out, cap);
                    if (!no) { free(out); return NULL; }
                    out = no;
                }
                memcpy(out + o, val, vlen);
                o += vlen;
            } else {
                if (o + ilen + 1 > cap) {
                    cap = cap * 2 + ilen;
                    char *no = (char *)realloc(out, cap);
                    if (!no) { free(out); return NULL; }
                    out = no;
                }
                memcpy(out + o, s, ilen);
                o += ilen;
            }
            continue;
        }
        if (o + 1 >= cap) {
            cap *= 2;
            char *no = (char *)realloc(out, cap);
            if (!no) { free(out); return NULL; }
            out = no;
        }
        out[o++] = *p;
        if (*p == '\n') line_start = 1;
        else line_start = 0;
        p++;
    }
    out[o] = 0;
    return out;
}

uint32_t mglFrontendParseCount(void)
{
    return atomic_load(&s_frontend_parse_count);
}

uint32_t mglFrontendReuseCount(void)
{
    return atomic_load(&s_frontend_reuse_count);
}

void mglFrontendNoteParse(void)
{
    atomic_fetch_add(&s_frontend_parse_count, 1u);
}

void mglFrontendNoteReuse(void)
{
    atomic_fetch_add(&s_frontend_reuse_count, 1u);
}

static int match_ext_name(const char *d, size_t n, size_t i,
                          const char *ext_name, size_t *after)
{
    size_t el = strlen(ext_name);
    if (i + el <= n && memcmp(d + i, ext_name, el) == 0 &&
        (i + el == n || d[i + el] == ' ' || d[i + el] == '\t' ||
         d[i + el] == ':' || d[i + el] == '\r')) {
        *after = i + el;
        return 1;
    }
    return 0;
}

static int parse_ext_behavior(const char *d, size_t n, size_t i)
{
    while (i < n && (d[i] == ' ' || d[i] == '\t' || d[i] == ':')) {
        i++;
    }
    if ((i + 7 <= n && memcmp(d + i, "require", 7) == 0) ||
        (i + 6 <= n && memcmp(d + i, "enable", 6) == 0) ||
        (i + 4 <= n && memcmp(d + i, "warn", 4) == 0)) {
        return 1;
    }
    if (i + 7 <= n && memcmp(d + i, "disable", 7) == 0) {
        return 2;
    }
    return 0;
}

static void parse_extension_directive(MGLTranslationUnit *tu,
                                      const char *d, size_t n)
{
    size_t i = 10;
    size_t after = 0;
    while (i < n && (d[i] == ' ' || d[i] == '\t')) {
        i++;
    }
    if (i + 22 <= n && memcmp(d + i, "GL_KHR_shader_subgroup", 22) == 0) {
        static const struct {
            const char *suffix;
            uint32_t bit;
        } kSub[] = {
            { "_basic", 0x1u },
            { "_vote", 0x2u },
            { "_arithmetic", 0x4u },
            { "_ballot", 0x8u },
            { "_shuffle_relative", 0x20u },
            { "_shuffle", 0x10u },
            { "_quad", 0x80u },
        };
        size_t base = i + 22;
        uint32_t bit = 0;
        size_t matched = 0;
        for (size_t s = 0; s < sizeof(kSub) / sizeof(kSub[0]); s++) {
            size_t sl = strlen(kSub[s].suffix);
            if (base + sl <= n &&
                memcmp(d + base, kSub[s].suffix, sl) == 0 &&
                (base + sl == n || d[base + sl] == ' ' ||
                 d[base + sl] == '\t' || d[base + sl] == ':')) {
                bit = kSub[s].bit;
                matched = sl;
                break;
            }
        }
        if (bit) {
            int beh = parse_ext_behavior(d, n, base + matched);
            if (beh == 1) {
                tu->ext_shader_subgroup |= bit;
            } else if (beh == 2) {
                tu->ext_shader_subgroup &= ~bit;
            }
        }
        return;
    }

    if (match_ext_name(d, n, i, "GL_KHR_blend_equation_advanced", &after)) {
        int beh = parse_ext_behavior(d, n, after);
        if (beh == 1 || beh == 2) {
            tu->ext_blend_equation_advanced = (uint32_t)beh;
        }
        return;
    }

    /* Simple boolean extension flags (enable/require/warn -> 1, disable -> 0). */
    static const struct {
        const char *name;
        size_t offset;
    } kSimpleExts[] = {
        { "GL_ARB_shader_image_size",
          offsetof(MGLTranslationUnit, ext_shader_image_size) },
        { "GL_EXT_shader_integer_mix",
          offsetof(MGLTranslationUnit, ext_shader_integer_mix) },
        { "GL_EXT_shader_image_load_formatted",
          offsetof(MGLTranslationUnit, ext_shader_image_load_formatted) },
        { "GL_ARB_bindless_texture",
          offsetof(MGLTranslationUnit, ext_bindless_texture) },
        { "GL_ARB_compute_shader",
          offsetof(MGLTranslationUnit, ext_compute_shader) },
        { "GL_ARB_arrays_of_arrays",
          offsetof(MGLTranslationUnit, ext_arrays_of_arrays) },
        { "GL_ARB_gpu_shader_int64",
          offsetof(MGLTranslationUnit, ext_gpu_shader_int64) },
        { "GL_AMD_gpu_shader_int64",
          offsetof(MGLTranslationUnit, ext_gpu_shader_int64) },
        { "GL_NV_gpu_shader5",
          offsetof(MGLTranslationUnit, ext_gpu_shader_int64) },
        { "GL_ARB_shader_ballot",
          offsetof(MGLTranslationUnit, ext_gpu_shader_int64) },
        { "GL_ARB_gpu_shader_fp64",
          offsetof(MGLTranslationUnit, ext_gpu_shader_fp64) },
        { "GL_ARB_vertex_attrib_64bit",
          offsetof(MGLTranslationUnit, ext_gpu_shader_fp64) },
        { "GL_ARB_shader_subroutine",
          offsetof(MGLTranslationUnit, ext_shader_subroutine) },
        { "GL_ARB_tessellation_shader",
          offsetof(MGLTranslationUnit, ext_tessellation_shader) },
        { "GL_OES_tessellation_shader",
          offsetof(MGLTranslationUnit, ext_tessellation_shader) },
        { "GL_EXT_tessellation_shader",
          offsetof(MGLTranslationUnit, ext_tessellation_shader) },
        { "GL_ARB_gpu_shader5",
          offsetof(MGLTranslationUnit, ext_gpu_shader5) },
        { "GL_OES_gpu_shader5",
          offsetof(MGLTranslationUnit, ext_gpu_shader5) },
        { "GL_EXT_gpu_shader5",
          offsetof(MGLTranslationUnit, ext_gpu_shader5) },
        { "GL_ARB_sample_shading",
          offsetof(MGLTranslationUnit, ext_gpu_shader5) },
        { "GL_OES_sample_variables",
          offsetof(MGLTranslationUnit, ext_gpu_shader5) },
        { "GL_ARB_shader_image_load_store",
          offsetof(MGLTranslationUnit, ext_shader_image_load_store) },
        { "GL_EXT_shader_image_load_store",
          offsetof(MGLTranslationUnit, ext_shader_image_load_store) },
        { "GL_ARB_shader_atomic_counters",
          offsetof(MGLTranslationUnit, ext_shader_atomic_counters) },
        { "GL_ARB_shader_storage_buffer_object",
          offsetof(MGLTranslationUnit, ext_shader_storage_buffer_object) },
        { "GL_ARB_texture_cube_map_array",
          offsetof(MGLTranslationUnit, ext_texture_cube_map_array) },
        { "GL_OES_texture_cube_map_array",
          offsetof(MGLTranslationUnit, ext_texture_cube_map_array) },
        { "GL_EXT_texture_cube_map_array",
          offsetof(MGLTranslationUnit, ext_texture_cube_map_array) },
        { "GL_ARB_texture_buffer_object",
          offsetof(MGLTranslationUnit, ext_texture_buffer_object) },
        { "GL_OES_texture_buffer",
          offsetof(MGLTranslationUnit, ext_texture_buffer_object) },
        { "GL_EXT_texture_buffer",
          offsetof(MGLTranslationUnit, ext_texture_buffer_object) },
        { "GL_ARB_texture_rectangle",
          offsetof(MGLTranslationUnit, ext_texture_rectangle) },
        { "GL_ARB_explicit_attrib_location",
          offsetof(MGLTranslationUnit, ext_explicit_attrib_location) },
        { "GL_ARB_uniform_buffer_object",
          offsetof(MGLTranslationUnit, ext_explicit_attrib_location) },
        { "GL_ARB_shading_language_420pack",
          offsetof(MGLTranslationUnit, ext_explicit_attrib_location) },
        { "GL_ARB_separate_shader_objects",
          offsetof(MGLTranslationUnit, ext_explicit_attrib_location) },
        { "GL_AMD_shader_trinary_minmax",
          offsetof(MGLTranslationUnit, ext_amd_shader_trinary_minmax) },
    };
    if (match_ext_name(d, n, i, "all", &after)) {
        if (parse_ext_behavior(d, n, after) == 2) {
            tu->ext_shader_subgroup = 0u;
            tu->ext_blend_equation_advanced = 0u;
            for (size_t k = 0; k < sizeof(kSimpleExts) / sizeof(kSimpleExts[0]); k++) {
                uint32_t *field = (uint32_t *)((char *)tu + kSimpleExts[k].offset);
                *field = 0u;
            }
        }
        return;
    }
    for (size_t k = 0; k < sizeof(kSimpleExts) / sizeof(kSimpleExts[0]); k++) {
        if (match_ext_name(d, n, i, kSimpleExts[k].name, &after)) {
            int beh = parse_ext_behavior(d, n, after);
            uint32_t *field = (uint32_t *)((char *)tu + kSimpleExts[k].offset);
            if (beh == 1) {
                *field = 1u;
            } else if (beh == 2) {
                *field = 0u;
            }
            return;
        }
    }
}

MGLTranslationUnit *mglGLSLParse(const char *src, size_t len)
{
    mglFrontendNoteParse();
    char pperr[256];
    char *ppsrc;
    MGLTokenStream ts;
    memset(&ts, 0, sizeof(ts));
    pperr[0] = 0;
    ppsrc = mglGLSLPreprocess(src, len, pperr, sizeof(pperr));
    if (!ppsrc) {
        MGLTranslationUnit *etu = (MGLTranslationUnit *)calloc(1, sizeof(*etu));
        if (!etu) {
            return NULL;
        }
        etu->layout_stream = -1;
        etu->default_xfb_buffer = -1;
        for (int xi = 0; xi < 4; xi++) etu->default_xfb_stride[xi] = -1;
        etu->layout_max_vertices = -1;
        etu->layout_local_size_x = -1;
        etu->layout_local_size_y = -1;
        etu->layout_local_size_z = -1;
        etu->error = strdup(pperr[0] ? pperr : "preprocessor error");
        return etu;
    }
    int tok_rc = tokenize(&ts, ppsrc, strlen(ppsrc));
    if (tok_rc != 0) {
        free(ppsrc);
        token_stream_free(&ts);
        if (tok_rc == -2) {
            MGLTranslationUnit *etu = (MGLTranslationUnit *)calloc(1, sizeof(*etu));
            if (!etu) {
                return NULL;
            }
            etu->layout_stream = -1;
            etu->layout_max_vertices = -1;
            etu->layout_local_size_x = -1;
            etu->layout_local_size_y = -1;
            etu->layout_local_size_z = -1;
            etu->error = strdup("shader exceeds maximum token limit");
            return etu;
        }
        return NULL;
    }
    free(ppsrc);
    preprocess_tokens(&ts);

    MGLTranslationUnit *tu = (MGLTranslationUnit *)calloc(1, sizeof(*tu));
    if (!tu) {
        token_stream_free(&ts);
        return NULL;
    }
    tu->layout_stream = -1; /* GS default output stream unspecified (0) */
    tu->default_xfb_buffer = -1;
    for (int xi = 0; xi < 4; xi++) tu->default_xfb_stride[xi] = -1;
    tu->layout_max_vertices = -1; /* GS: unspecified until layout() */
    tu->layout_local_size_x = -1;
    tu->layout_local_size_y = -1;
    tu->layout_local_size_z = -1;

    MGLParser p;
    memset(&p, 0, sizeof(p));

    /* Allocate the growable tracking tables.  Initial caps match the old
     * fixed sizes; the record_* helpers double them on overflow. */
    p.const_cap = 64;
    p.const_names = MGL_P_CALLOC(p.const_cap, p.const_names);
    p.const_vals = MGL_P_CALLOC(p.const_cap, p.const_vals);
    p.array_cap = 64;
    p.array_names = MGL_P_CALLOC(p.array_cap, p.array_names);
    p.array_lens = MGL_P_CALLOC(p.array_cap, p.array_lens);
    p.struct_cap = 64;
    p.struct_names = MGL_P_CALLOC(p.struct_cap, p.struct_names);
    p.var_type_cap = 128;
    p.var_types = MGL_P_CALLOC(p.var_type_cap, p.var_types);
    p.member_cap = 128;
    p.member_paths = MGL_P_CALLOC(p.member_cap, p.member_paths);
    p.member_vec = MGL_P_CALLOC(p.member_cap, p.member_vec);
    p.member_mat_cols = MGL_P_CALLOC(p.member_cap, p.member_mat_cols);
    p.member_mat_rows = MGL_P_CALLOC(p.member_cap, p.member_mat_rows);
    if (!p.const_names || !p.const_vals || !p.array_names || !p.array_lens ||
        !p.struct_names || !p.var_types || !p.member_paths || !p.member_vec ||
        !p.member_mat_cols || !p.member_mat_rows) {
        free(p.const_names); free(p.const_vals);
        free(p.array_names); free(p.array_lens);
        free(p.struct_names);
        free(p.var_types);
        free(p.member_paths); free(p.member_vec);
        free(p.member_mat_cols); free(p.member_mat_rows);
        token_stream_free(&ts);
        free(tu);
        return NULL;
    }

    p.ts = &ts;
    p.tu = tu;

    record_struct_name(&p, "gl_DepthRangeParameters");
    record_struct_name(&p, "gl_PointParameters");

    /* extract #version */
    for (int i = 0; i < ts.count; i++) {
        const MGLGLSLToken *t = &ts.tok[i];
        if (t->kind == MGLGLSL_TOK_DIRECTIVE) {
            const char *d = ts.src + t->start;
            size_t n = (size_t)(t->end - t->start);
            if (n >= 8 && memcmp(d, "#version", 8) == 0) {
                unsigned int v = 0;
                char prof[32] = { 0 };
                if (sscanf(d + 8, "%u %31s", &v, prof) >= 1) {
                    tu->version = v;
                    if (prof[0]) {
                        tu->version_profile = strdup(prof);
                    }
                }
            }
            if (n >= 10 && memcmp(d, "#extension", 10) == 0) {
                parse_extension_directive(tu, d, n);
            }
        }
    }

    /* top-level directives skipped; parse declarations */
    /* `subroutine(T1, T2, ...)` may qualify an implementation with several
     * types (GLSL 4.60 §6.1.2); the declaration registers under each. */
    char *pending_subroutine_types[8];
    uint32_t pending_subroutine_type_count = 0;
    int pending_subroutine_uniform = 0;
    int pending_subroutine_location = -1;
    int pending_subroutine_index = -1;   /* layout(index=N) on an impl */
    while (tk(&p, 0)->kind != MGLGLSL_TOK_END) {
        if (tk(&p, 0)->kind == MGLGLSL_TOK_DIRECTIVE) {
            advance(&p);
            continue;
        }
        if (parse_precision_statement(&p)) {
            continue;
        }
        /* GLSL 4.0 subroutines.  Three forms share the keyword:
         *   subroutine(Type) ret f(...) { }   the qualifier on an implementation
         *   subroutine uniform Type name;     the subroutine uniform
         *   subroutine ret Type(args);        the subroutine type declaration
         * The first two only need the keyword removed; the declaration that
         * follows is tagged so sema knows the variable holds an index and the
         * function is an implementation.  The third records the type name so
         * `subroutine uniform T g;` resolves T like any other user type. */
        const int subroutine_enabled =
            (mglGLSLClassifyWord(p.tu, "subroutine", 10) ==
             MGL_GLSL_WORD_KEYWORD);
        if (subroutine_enabled) {
            int lay_loc = -1, lay_idx = -1;
            if (tk(&p, 0)->kind == MGLGLSL_TOK_IDENT &&
                at_ident(&p, "layout")) {
                if (skip_layout_before_subroutine(&p, &lay_loc,
                                                  &lay_idx) == -2) {
                    /* parse_error already recorded the diagnostic. */
                    break;
                }
            }
            if (lay_loc >= 0) {
                pending_subroutine_location = lay_loc;
            }
            if (lay_idx >= 0) {
                pending_subroutine_index = lay_idx;
            }
        }
        if (subroutine_enabled && at_ident(&p, "subroutine")) {
            if (ops_at_off(&p, 1, "(")) {
                /* `subroutine(T1, T2, ...)`: collect every type name in the
                 * qualifier list; the declaration registers under all of
                 * them. */
                advance(&p);          /* subroutine */
                advance(&p);          /* '(' */
                while (tk(&p, 0)->kind != MGLGLSL_TOK_END) {
                    if (ops_at(&p, ")")) {
                        break;
                    }
                    if (tk(&p, 0)->kind == MGLGLSL_TOK_IDENT &&
                        pending_subroutine_type_count <
                            (sizeof(pending_subroutine_types) /
                             sizeof(pending_subroutine_types[0]))) {
                        pending_subroutine_types[pending_subroutine_type_count++] =
                            dup_current(&p);
                    }
                    if (eat_punct(&p, ",")) {
                        continue;
                    }
                    if (ops_at(&p, ")")) {
                        break;
                    }
                    advance(&p);
                }
                if (ops_at(&p, ")")) {
                    advance(&p);
                }
                continue;             /* the implementation parses normally */
            }
            if (at_ident_off(&p, 1, "uniform")) {
                pending_subroutine_types[pending_subroutine_type_count++] =
                    dup_token_text(&p, tk(&p, 2));
                pending_subroutine_uniform = 1;
                advance(&p);          /* subroutine */
                continue;             /* `uniform T g;` parses normally */
            }
            advance(&p);              /* subroutine */
            /* ret? Type[N]? ( args ) ;  -- parse the return type first, then
             * the type name; the signature's return type is what a call
             * through the uniform evaluates to, and the argument list is what
             * call sites are checked against.  `subroutine mat2[2] T(...)`
             * array suffixes the return type (CTS FunctionalTest1_2). */
            MGLTypeSpec *ret_type = parse_type_spec(&p);
            uint32_t ret_array_size = 0u;
            while (ret_type && ops_at(&p, "[")) {
                advance(&p);          /* '[' */
                uint32_t dim = parse_array_extent(&p);
                if (ops_at(&p, "]")) advance(&p);
                if (dim == 0u) {
                    parse_error(&p, "subroutine return arrays must be sized");
                    break;
                }
                if (ret_array_size && dim > UINT32_MAX / ret_array_size) {
                    parse_error(&p, "subroutine return array size overflow");
                    break;
                }
                ret_array_size = ret_array_size ? ret_array_size * dim : dim;
            }
            char *declared_type = NULL;
            if (ret_type && at_any_ident(&p)) {
                declared_type = dup_current(&p);
            }
            MGLSubroutineType *st = NULL;
            if (declared_type &&
                (mglGLSLClassifyWord(p.tu, declared_type,
                                     strlen(declared_type)) !=
                     MGL_GLSL_WORD_IDENT ||
                 strncmp(declared_type, "gl_", 3) == 0)) {
                /* `subroutine void float;` is not a declaration.  Keep the name
                 * (the token is consumed below, so the rest of the signature
                 * still parses) and let the recorded error fail the compile;
                 * no type is registered for a reserved word. */
                parse_error(&p, "subroutine type name is a reserved word");
                free(declared_type);
                advance(&p);
            } else if (declared_type) {
                record_struct_name(&p, declared_type);
                st = subroutine_type_get(&p, declared_type, 1);
                if (st && ret_type) {
                    /* Re-declaring the same type replaces its signature;
                     * release the previous one instead of leaking it. */
                    free_type_spec(st->ret_type);
                    st->ret_type = ret_type;   /* ownership moves to the TU */
                    st->ret_array_size = ret_array_size;
                    for (unsigned k = 0; k < st->param_count; k++)
                        free_type_spec(st->param_types[k]);
                    st->param_count = 0;
                    ret_type = NULL;
                }
                free(declared_type);
                advance(&p);        /* the type name, up to the '(' */
            }
            free_type_spec(ret_type);
            /* Formal parameters of the signature.  `f(void)` is an empty
             * list, exactly as in a function declaration. */
            if (ops_at(&p, "(")) {
                advance(&p);
                while (!ops_at(&p, ")") &&
                       tk(&p, 0)->kind != MGLGLSL_TOK_END) {
                    while (at_ident(&p, "const") || at_ident(&p, "in") ||
                           at_ident(&p, "out") || at_ident(&p, "inout") ||
                           at_ident(&p, "precise") || at_ident(&p, "lowp") ||
                           at_ident(&p, "mediump") || at_ident(&p, "highp")) {
                        advance(&p);
                    }
                    MGLTypeSpec *pt = parse_type_spec(&p);
                    if (!pt) {
                        break;
                    }
                    /* Optional formal name and array dimensions
                     * (`in vec4 left[2]`) before the ','.  Without this the
                     * name token blocks eat_punct(",") and only the first
                     * parameter of the signature is recorded.  Function
                     * parameters allow a single declared dimension. */
                    uint32_t param_array = 0u;
                    if (at_any_ident(&p)) {
                        advance(&p);
                        while (ops_at(&p, "[")) {
                            advance(&p);      /* '[' */
                            uint32_t dim = parse_array_extent(&p);
                            if (ops_at(&p, "]")) advance(&p);
                            if (dim == 0u) {
                                parse_error(&p, "subroutine parameter arrays "
                                                "must be sized");
                                dim = 1u;
                            }
                            if (param_array &&
                                dim > UINT32_MAX / param_array) {
                                dim = 1u;
                            }
                            param_array = param_array ? param_array * dim
                                                      : dim;
                        }
                    }
                    if (st) {
                        MGLTypeSpec **grown = (MGLTypeSpec **)realloc(
                            st->param_types,
                            (st->param_count + 1) * sizeof(MGLTypeSpec *));
                        if (!grown) {
                            free_type_spec(pt);
                            parse_error(&p, "out of memory");
                            break;
                        }
                        st->param_types = grown;
                        uint32_t *grown_sizes = (uint32_t *)realloc(
                            st->param_array_sizes,
                            (st->param_count + 1) * sizeof(uint32_t));
                        if (!grown_sizes) {
                            free_type_spec(pt);
                            parse_error(&p, "out of memory");
                            break;
                        }
                        st->param_array_sizes = grown_sizes;
                        st->param_array_sizes[st->param_count] = param_array;
                        st->param_types[st->param_count++] = pt;
                    } else {
                        free_type_spec(pt);
                    }
                    if (!eat_punct(&p, ",")) {
                        break;
                    }
                }
                /* GLSL `T(void)` means no parameters. */
                if (st && st->param_count == 1 && st->param_types[0] &&
                    st->param_types[0]->base == MGL_AST_TYPE_VOID &&
                    !st->param_types[0]->name) {
                    free_type_spec(st->param_types[0]);
                    st->param_count = 0;
                }
                /* Skip any trailing tokens up to ')'. */
                while (!ops_at(&p, ")") &&
                       tk(&p, 0)->kind != MGLGLSL_TOK_END) {
                    advance(&p);
                }
                if (ops_at(&p, ")")) {
                    advance(&p);
                }
            }
            /* Fallback for malformed signatures: the identifier before '(' is
             * the type.  Skipped when the signature already gave us the type,
             * otherwise forward progress past ';' would land on the next
             * function and register it as a subroutine type. */
            if (!st) {
                while (tk(&p, 0)->kind != MGLGLSL_TOK_END && !ops_at(&p, "(")) {
                    const MGLGLSLToken *t = tk(&p, 0);
                    if (t->kind == MGLGLSL_TOK_IDENT && ops_at_off(&p, 1, "(")) {
                        char *name = dup_current(&p);
                        if (name) {
                            record_struct_name(&p, name);
                            subroutine_type_get(&p, name, 1);
                            free(name);
                        }
                        break;
                    }
                    advance(&p);
                }
            }
            while (tk(&p, 0)->kind != MGLGLSL_TOK_END && !ops_at(&p, ";")) {
                advance(&p);
            }
            if (ops_at(&p, ";")) {
                advance(&p);
            }
            continue;
        }
        MGLDecl *d = parse_declaration(&p);
        if (!d) {
            if (!tu->error && !ops_at(&p, ";")) {
                parse_error(&p, "unexpected token at line %u", tk_line(&p));
            }
            /* The declaration that the pending subroutine prefix applied to
             * never materialised.  Drop the pending state, otherwise the next
             * unrelated declaration inherits it and is silently mis-tagged as
             * a subroutine implementation/uniform. */
            for (uint32_t pt = 0; pt < pending_subroutine_type_count; pt++)
                free(pending_subroutine_types[pt]);
            pending_subroutine_type_count = 0;
            pending_subroutine_uniform = 0;
            pending_subroutine_location = -1;
            pending_subroutine_index = -1;
            advance(&p);
            continue;
        }
        if (pending_subroutine_type_count > 0) {
          for (uint32_t pt = 0; pt < pending_subroutine_type_count; pt++) {
            MGLSubroutineType *st =
                subroutine_type_get(&p, pending_subroutine_types[pt], 1);
            if (st && d && d->name) {
                if (pending_subroutine_uniform) {
                    /* An arrayed subroutine uniform occupies one location per
                     * element (GL 4.6 §7.10), so a multi-dimensional array
                     * contributes the product of its dimensions. */
                    uint32_t elements = 1;
                    for (uint32_t dim = 0; dim < d->array_count; dim++) {
                        if (d->array_dims[dim] == 0) continue;
                        if (elements > UINT32_MAX / d->array_dims[dim]) {
                            elements = UINT32_MAX;
                            break;
                        }
                        elements *= d->array_dims[dim];
                    }
                    subroutine_type_add_name(st, &st->uniforms,
                                             &st->uniform_count,
                                             &st->uniform_cap, d->name);
                    /* Keep the per-uniform metadata arrays in step with
                     * `uniforms` (add_name dedups, so re-fetch by name). */
                    if (st->uniform_count > 0 &&
                        st->uniforms[st->uniform_count - 1] &&
                        strcmp(st->uniforms[st->uniform_count - 1],
                               d->name) == 0) {
                        uint32_t u = st->uniform_count - 1;
                        uint32_t nc = u + 1;
                        uint32_t *counts = (uint32_t *)realloc(
                            st->uniform_counts, nc * sizeof(uint32_t));
                        if (counts) st->uniform_counts = counts;
                        int32_t *locs = (int32_t *)realloc(
                            st->uniform_locations, nc * sizeof(int32_t));
                        if (locs) st->uniform_locations = locs;
                        if (counts && locs) {
                            st->uniform_counts[u] = elements;
                            st->uniform_locations[u] =
                                pending_subroutine_location;
                            /* Record the declared dimensions so the
                             * reflection table can name each element
                             * "u1[i][j]" rather than a flat index. */
                            uint32_t *dims = NULL;
                            if (d->array_count > 0) {
                                dims = (uint32_t *)malloc(
                                    d->array_count * sizeof(uint32_t));
                                if (dims)
                                    memcpy(dims, d->array_dims,
                                           d->array_count * sizeof(uint32_t));
                            }
                            uint32_t **grown_dims =
                                (uint32_t **)realloc(
                                    st->uniform_dims, nc * sizeof(uint32_t *));
                            if (grown_dims) st->uniform_dims = grown_dims;
                            uint32_t *grown_counts = (uint32_t *)realloc(
                                st->uniform_dim_counts,
                                nc * sizeof(uint32_t));
                            if (grown_counts)
                                st->uniform_dim_counts = grown_counts;
                            if (grown_dims && grown_counts) {
                                st->uniform_dims[u] = dims;
                                st->uniform_dim_counts[u] = d->array_count;
                            } else {
                                free(dims);
                            }
                        }
                    }
                    /* A subroutine uniform is a uniform as far as symbol
                     * storage goes: without MGL_AST_Q_UNIFORM the frontend
                     * drops it from the uniform pack and codegen cannot find
                     * its index slot. */
                    d->qualifiers |= MGL_AST_Q_SUBROUTINE_UNIFORM |
                                     MGL_AST_Q_UNIFORM;
                } else {
                    /* A prototype is not an implementation: only a body is
                     * something a uniform can dispatch to.  A prototype-only
                     * subroutine leaves its type's compatible set empty,
                     * which the link rejects (CTS subroutine_wo_body). */
                    if (d->body) {
                        /* GLSL 4.60 §6.1.2 forbids overloading subroutines:
                         * the same function name may not also exist as a
                         * plain function (either declaration order). */
                        for (uint32_t di = 0; di < tu->decl_count; di++) {
                            MGLDecl *od = tu->decls[di];
                            if (od && od != d && od->name && d->name &&
                                strcmp(od->name, d->name) == 0 &&
                                od->params) {
                                parse_error(&p,
                                    "subroutine '%s' conflicts with a "
                                    "function of the same name at line %u",
                                    d->name, od->line);
                                break;
                            }
                        }
                        /* The implementation's signature must match the
                         * subroutine type's declared signature (CTS
                         * subroutines_incompatible_with_subroutine_type). */
                        if (st->ret_type) {
                            int sig_ok =
                                type_spec_equal(st->ret_type, d->type);
                            uint32_t dparams = d->param_count;
                            if (sig_ok && dparams != st->param_count) {
                                sig_ok = 0;
                            }
                            for (uint32_t pi = 0;
                                 sig_ok && pi < dparams &&
                                 pi < st->param_count;
                                 pi++) {
                                const MGLTypeSpec *want = st->param_types[pi];
                                MGLTypeSpec *got =
                                    d->params[pi] ? d->params[pi]->type
                                                  : NULL;
                                if (!type_spec_equal(want, got)) {
                                    sig_ok = 0;
                                }
                            }
                            if (!sig_ok) {
                                parse_error(&p,
                                    "subroutine '%s' does not match the "
                                    "signature of subroutine type '%s'",
                                    d->name ? d->name : "?",
                                    st->name ? st->name : "?");
                            }
                        }
                        subroutine_type_add_name(st, &st->impls,
                                                 &st->impl_count, &st->impl_cap,
                                                 d->name);
                        if (st->impl_count > 0 &&
                            st->impls[st->impl_count - 1] &&
                            strcmp(st->impls[st->impl_count - 1],
                                   d->name) == 0) {
                            int32_t *grown = (int32_t *)realloc(
                                st->impl_indices,
                                st->impl_count * sizeof(int32_t));
                            if (grown) {
                                st->impl_indices = grown;
                                st->impl_indices[st->impl_count - 1] =
                                    pending_subroutine_index;
                            }
                        }
                        d->qualifiers |= MGL_AST_Q_SUBROUTINE_IMPL;
                    }
                }
            }
          }
          for (uint32_t pt = 0; pt < pending_subroutine_type_count; pt++)
              free(pending_subroutine_types[pt]);
          pending_subroutine_type_count = 0;
          pending_subroutine_uniform = 0;
          pending_subroutine_location = -1;
          pending_subroutine_index = -1;
        }
        /* Reverse duplicate order: a plain function whose name was already
         * taken by a subroutine implementation (GLSL 4.60 §6.1.2 forbids
         * overloading subroutines; CTS two_duplicate_functions /
         * function_overloading). */
        if (d && d->name && d->params &&
            !(d->qualifiers & MGL_AST_Q_SUBROUTINE_IMPL)) {
            for (uint32_t ti = 0; ti < tu->subroutine_type_count; ti++) {
                const MGLSubroutineType *t = &tu->subroutine_types[ti];
                for (uint32_t ii = 0; ii < t->impl_count; ii++) {
                    if (t->impls[ii] && strcmp(t->impls[ii], d->name) == 0) {
                        parse_error(&p,
                            "function '%s' conflicts with a subroutine of "
                            "the same name",
                            d->name);
                        ti = tu->subroutine_type_count;
                        break;
                    }
                }
            }
        }
        if (d->layout_depth != MGL_DEPTH_LAYOUT_ANY) {
            tu->layout_depth = d->layout_depth;
        }
        record_decl_constants(&p, d);
        MGLDecl **decls = (MGLDecl **)realloc(
            tu->decls, (tu->decl_count + 1) * sizeof(MGLDecl *));
        if (!decls) {
            free_decl(d);
            parse_error(&p, "out of memory");
            break;
        }
        tu->decls = decls;
        tu->decls[tu->decl_count++] = d;
    }

    free(p.const_names);
    free(p.const_vals);
    free(p.array_names);
    free(p.array_lens);
    free(p.struct_names);
    free(p.var_types);
    free(p.member_paths);
    free(p.member_vec);
    free(p.member_mat_cols);
    free(p.member_mat_rows);

    token_stream_free(&ts);
    return tu;
}

void mglGLSLTranslationUnitDestroy(MGLTranslationUnit *tu)
{
    if (!tu) {
        return;
    }
    unsigned i;
    for (i = 0; i < tu->decl_count; i++) {
        free_decl(tu->decls[i]);
    }
    free(tu->decls);
    for (i = 0; i < tu->subroutine_type_count; i++) {
        MGLSubroutineType *st = &tu->subroutine_types[i];
        free(st->name);
        free_type_spec(st->ret_type);
        for (unsigned k = 0; k < st->param_count; k++)
            free_type_spec(st->param_types[k]);
        free(st->param_types);
        free(st->param_array_sizes);
        for (unsigned k = 0; k < st->impl_count; k++) free(st->impls[k]);
        free(st->impls);
        free(st->impl_indices);
        for (unsigned k = 0; k < st->uniform_count; k++) free(st->uniforms[k]);
        free(st->uniforms);
        free(st->uniform_counts);
        if (st->uniform_dims) {
            for (uint32_t u = 0; u < st->uniform_count; u++)
                free(st->uniform_dims[u]);
            free(st->uniform_dims);
        }
        free(st->uniform_dim_counts);
        free(st->uniform_locations);
    }
    free(tu->subroutine_types);
    free(tu->version_profile);
    free(tu->error);
    free(tu);
}

/* ------------------------------------------------------------------ */
/* AST destruction                                                     */
/* ------------------------------------------------------------------ */

static void free_type_spec(MGLTypeSpec *ts)
{
    if (!ts) {
        return;
    }
    free(ts->name);
    free(ts->struct_def);
    free(ts);
}

static void free_expr(MGLExpr *e);

static void free_expr(MGLExpr *e)
{
    if (!e) {
        return;
    }
    switch (e->kind) {
    case MGL_EXPR_VAR_REF:
        free(e->u.var_ref.name);
        break;
    case MGL_EXPR_MEMBER:
        free_expr(e->u.member.object);
        free(e->u.member.field);
        break;
    case MGL_EXPR_INDEX:
        free_expr(e->u.index.object);
        free_expr(e->u.index.index);
        break;
    case MGL_EXPR_CALL: {
        unsigned i;
        for (i = 0; i < e->u.call.arg_count; i++) {
            free_expr(e->u.call.args[i]);
        }
        free(e->u.call.args);
        free(e->u.call.name);
        free(e->u.call.array_ctor_dims);
        free_expr(e->u.call.subroutine_index_expr);
        for (i = 0; i < 8u; ++i)
            free_expr(e->u.call.subroutine_index_exprs[i]);
        break;
    }
    case MGL_EXPR_INIT_LIST: {
        unsigned i;
        for (i = 0; i < e->u.init_list.arg_count; i++) {
            free_expr(e->u.init_list.args[i]);
        }
        free(e->u.init_list.args);
        break;
    }
    case MGL_EXPR_UNARY:
        free_expr(e->u.unary.operand);
        break;
    case MGL_EXPR_BINARY:
        free_expr(e->u.binary.lhs);
        free_expr(e->u.binary.rhs);
        break;
    case MGL_EXPR_ASSIGN:
        free_expr(e->u.assign.lhs);
        free_expr(e->u.assign.rhs);
        break;
    case MGL_EXPR_TERNARY:
        free_expr(e->u.ternary.cond);
        free_expr(e->u.ternary.then);
        free_expr(e->u.ternary.else_);
        break;
    case MGL_EXPR_LITERAL:
    default:
        break;
    }
    free(e);
}

void mglGLSLExprFree(MGLExpr *e)
{
    free_expr(e);
}

static char *dup_opt(const char *s, int *ok)
{
    if (!s) {
        return NULL;
    }
    char *d = strdup(s);
    if (!d) {
        *ok = 0;
    }
    return d;
}

MGLExpr *mglGLSLExprClone(const MGLExpr *e)
{
    if (!e || e->kind == MGL_EXPR_INIT_LIST) {
        return NULL;
    }
    MGLExpr *c = (MGLExpr *)malloc(sizeof(*c));
    if (!c) {
        return NULL;
    }
    *c = *e;
    int ok = 1;
    switch (e->kind) {
    case MGL_EXPR_VAR_REF:
        c->u.var_ref.name = dup_opt(e->u.var_ref.name, &ok);
        break;
    case MGL_EXPR_MEMBER:
        c->u.member.field = dup_opt(e->u.member.field, &ok);
        c->u.member.object = mglGLSLExprClone(e->u.member.object);
        ok = ok && (c->u.member.object || !e->u.member.object);
        break;
    case MGL_EXPR_INDEX:
        c->u.index.object = mglGLSLExprClone(e->u.index.object);
        c->u.index.index = mglGLSLExprClone(e->u.index.index);
        ok = ok && (c->u.index.object || !e->u.index.object) &&
             (c->u.index.index || !e->u.index.index);
        break;
    case MGL_EXPR_CALL: {
        c->u.call.name = dup_opt(e->u.call.name, &ok);
        c->u.call.args = NULL;
        c->u.call.arg_count = 0;
        c->u.call.array_ctor_dims = NULL;
        c->u.call.array_ctor_dim_count = 0;
        if (e->u.call.array_ctor_dim_count) {
            size_t bytes = e->u.call.array_ctor_dim_count * sizeof(uint32_t);
            c->u.call.array_ctor_dims = (uint32_t *)malloc(bytes);
            if (c->u.call.array_ctor_dims) {
                memcpy(c->u.call.array_ctor_dims, e->u.call.array_ctor_dims,
                       bytes);
                c->u.call.array_ctor_dim_count =
                    e->u.call.array_ctor_dim_count;
            } else {
                ok = 0;
            }
        }
        if (e->u.call.arg_count) {
            c->u.call.args = (MGLExpr **)calloc(e->u.call.arg_count,
                                                sizeof(MGLExpr *));
            if (!c->u.call.args) {
                ok = 0;
                break;
            }
            for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                c->u.call.args[i] = mglGLSLExprClone(e->u.call.args[i]);
                c->u.call.arg_count = i + 1;
                if (!c->u.call.args[i] && e->u.call.args[i]) {
                    ok = 0;
                    break;
                }
            }
        }
        break;
    }
    case MGL_EXPR_UNARY:
        c->u.unary.operand = mglGLSLExprClone(e->u.unary.operand);
        ok = c->u.unary.operand || !e->u.unary.operand;
        break;
    case MGL_EXPR_BINARY:
        c->u.binary.lhs = mglGLSLExprClone(e->u.binary.lhs);
        c->u.binary.rhs = mglGLSLExprClone(e->u.binary.rhs);
        ok = (c->u.binary.lhs || !e->u.binary.lhs) &&
             (c->u.binary.rhs || !e->u.binary.rhs);
        break;
    case MGL_EXPR_ASSIGN:
        c->u.assign.lhs = mglGLSLExprClone(e->u.assign.lhs);
        c->u.assign.rhs = mglGLSLExprClone(e->u.assign.rhs);
        ok = (c->u.assign.lhs || !e->u.assign.lhs) &&
             (c->u.assign.rhs || !e->u.assign.rhs);
        break;
    case MGL_EXPR_TERNARY:
        c->u.ternary.cond = mglGLSLExprClone(e->u.ternary.cond);
        c->u.ternary.then = mglGLSLExprClone(e->u.ternary.then);
        c->u.ternary.else_ = mglGLSLExprClone(e->u.ternary.else_);
        ok = (c->u.ternary.cond || !e->u.ternary.cond) &&
             (c->u.ternary.then || !e->u.ternary.then) &&
             (c->u.ternary.else_ || !e->u.ternary.else_);
        break;
    case MGL_EXPR_LITERAL:
    default:
        break;
    }
    if (!ok) {
        free_expr(c);
        return NULL;
    }
    return c;
}

static void free_stmt(MGLStmt *s);

static void free_stmt(MGLStmt *s)
{
    if (!s) {
        return;
    }
    switch (s->kind) {
    case MGL_STMT_COMPOUND: {
        unsigned i;
        for (i = 0; i < s->u.compound.count; i++) {
            free_stmt(s->u.compound.stmts[i]);
        }
        free(s->u.compound.stmts);
        break;
    }
    case MGL_STMT_EXPR:
        free_expr(s->u.expr.expr);
        break;
    case MGL_STMT_DECL:
        free_decl(s->u.decl.decl);
        break;
    case MGL_STMT_IF:
        free_expr(s->u.ifs.cond);
        free_stmt(s->u.ifs.then);
        free_stmt(s->u.ifs.else_);
        break;
    case MGL_STMT_FOR:
        free_stmt(s->u.loop.init);
        free_expr(s->u.loop.cond);
        free_expr(s->u.loop.incr);
        free_stmt(s->u.loop.body);
        break;
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        free_expr(s->u.whilex.cond);
        free_stmt(s->u.whilex.body);
        break;
    case MGL_STMT_SWITCH:
        free_expr(s->u.switchx.cond);
        free_stmt(s->u.switchx.body);
        break;
    case MGL_STMT_CASE:
        free_expr(s->u.casex.value);
        break;
    case MGL_STMT_DEFAULT:
    case MGL_STMT_BREAK:
    case MGL_STMT_CONTINUE:
    case MGL_STMT_DISCARD:
        break;
    case MGL_STMT_RETURN:
        free_expr(s->u.ret.value);
        break;
    default:
        break;
    }
    free(s);
}

static void free_decl(MGLDecl *d)
{
    if (!d) {
        return;
    }
    free(d->name);
    if (!d->type_shared) {
        free_type_spec(d->type);
    }
    free(d->array_dims);
    free(d->aoa_dims);
    free_expr(d->init);
    free_stmt(d->body);
    unsigned i;
    for (i = 0; i < d->param_count; i++) {
        free_decl(d->params[i]);
    }
    free(d->params);
    for (i = 0; i < d->struct_member_count; i++) {
        free_decl(d->struct_members[i]);
    }
    free(d->struct_members);
    /* Comma-separated sibling declarators form a singly linked chain. */
    MGLDecl *next = d->next_declarator;
    free(d);
    free_decl(next);
}
