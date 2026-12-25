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
 * mgl_glsl_parser.h
 * MGL - self-written GLSL frontend recursive-descent parser (see
 * docs/AIR_SHADER_BACKEND_DESIGN.md).  Pure C, no LLVM dependency.
 *
 * M0.5/M1 scope: statement/expression/declaration subset sufficient for
 * common vertex/fragment/compute shaders.  The translation unit AST is
 * consumed by mgl_glsl_sema in a later milestone.
 */

#ifndef MGL_GLSL_PARSER_H
#define MGL_GLSL_PARSER_H

#include "mgl_glsl_ast.h"

#include <stddef.h>
#include <stdint.h>


#ifdef __cplusplus
extern "C" {
#endif

/* --- Merged from mgl_glsl_cpp.h --- */
/* Expand macros and resolve conditionals.  Returns a heap buffer the
 * caller must free.  On a preprocessor diagnostic, returns NULL and
 * writes a message into err (if err_cap > 0). */
char *mglGLSLPreprocess(const char *src, size_t len, char *err, size_t err_cap);

/* --- Merged from mgl_glsl_lexer.h --- */
typedef enum MGLGLSLTokenKind {
    MGLGLSL_TOK_END = 0,   /* end of input */

    /* Literals. */
    MGLGLSL_TOK_IDENT,
    MGLGLSL_TOK_INT,       /* decimal/octal/hex literal */
    MGLGLSL_TOK_UINT,      /* unsigned literal (u/U suffix) */
    MGLGLSL_TOK_FLOAT,     /* floating point literal (optional f/F) */
    MGLGLSL_TOK_DOUBLE,    /* double literal (lf/LF suffix; GLSL 4.60 §4.1.4) */
    MGLGLSL_TOK_INT64,     /* int64_t literal (l/L suffix) */
    MGLGLSL_TOK_UINT64,    /* uint64_t literal (ul/UL or lu/LU suffix) */

    /* Punctuation / operators. */
    MGLGLSL_TOK_PUNCT,

    /* Directives: the token body is the raw directive line text. */
    MGLGLSL_TOK_DIRECTIVE,

    /* Error. */
    MGLGLSL_TOK_ERROR,
} MGLGLSLTokenKind;

typedef struct MGLGLSLToken {
    MGLGLSLTokenKind kind;
    uint32_t start;     /* byte offset into source */
    uint32_t end;       /* byte offset one past the token */
    uint32_t line;      /* 1-based source line */
} MGLGLSLToken;

/* Lexer context.  Holds source range + line/column state so the tokenizer can
 * be driven incrementally. */
typedef struct MGLGLSLexer {
    const char *src;    /* not owned */
    size_t src_len;
    size_t pos;
    uint32_t line;
} MGLGLSLexer;

/* Initialise a lexer over a source buffer. */
void mglGLSLexerInit(MGLGLSLexer *lx, const char *src, size_t len);

/* Get the next token. Return the token kind in *out (or MGLGLSL_TOK_END when
 * input is exhausted).  On an unterminated literal/comment the token is
 * MGLGLSL_TOK_ERROR.  Alignment of tokens is char-based; the caller performs
 * no decoding of UTF-8 (identifiers are ASCII-only in GLSL). */
int mglGLSLexerNext(MGLGLSLexer *lx, MGLGLSLToken *out);

/* Decode a numeric-literal token's value (the lexer owns the source buffer).
 * Returns 0 and writes the parsed double, or -1 if the token is not an
 * INT/UINT/FLOAT token. */
int mglGLSLexerLiteral(const MGLGLSLexer *lx, const MGLGLSLToken *tok,
                       double *out);


uint32_t mglFrontendParseCount(void);
uint32_t mglFrontendReuseCount(void);
void mglFrontendNoteParse(void);
void mglFrontendNoteReuse(void);

typedef enum MGLGLSLWordKind {
    MGL_GLSL_WORD_IDENT    = 0,
    MGL_GLSL_WORD_KEYWORD  = 1,
    MGL_GLSL_WORD_RESERVED = 2,
} MGLGLSLWordKind;

/* Classify an identifier token according to the translation unit's declared
 * #version, profile ("core"/"compatibility"/"es"), and enabled #extensions. */
MGLGLSLWordKind mglGLSLClassifyWord(const MGLTranslationUnit *tu,
                                    const char *name, size_t len);

/* Parse a complete GLSL source buffer into a translation unit.  The
 * returned MGLTranslationUnit is heap-owned (including all nested nodes);
 * free with mglGLSLTranslationUnitDestroy.  On any parse error the function
 * still returns a valid MGLTranslationUnit with `error` set, or NULL on
 * allocation failure. */
MGLTranslationUnit *mglGLSLParse(const char *src, size_t len);

/* Free a translation unit and all nested AST nodes. */
void mglGLSLTranslationUnitDestroy(MGLTranslationUnit *tu);

/* Deep copy / free of a single expression tree (NULL on allocation
 * failure or for INIT_LIST nodes). */
MGLExpr *mglGLSLExprClone(const MGLExpr *e);
void mglGLSLExprFree(MGLExpr *e);

#ifdef __cplusplus
}
#endif

#endif /* MGL_GLSL_PARSER_H */