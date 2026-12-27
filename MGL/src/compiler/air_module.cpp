/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Phase 6.1 split of mgl_air_backend.cpp:
 * Public C compilation/reflection/interface-check entry points,
 * subroutine/stage reflection builders, and legacy-source preprocessing.
 */

#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include "mgl_glsl_ast.h"
#include "mgl_glsl_parser.h"
#include "mgl_glsl_sema.h"
#include "mgl_ir.h"
#include "mgl_metallib_writer.h"
#include "mgl_air_reflect.h"
#include "mgl_shader_abi.h"
#include "mgl_buffer_layout.h"
#include "mgl_legacy_compat.h"
#include "mgl_frontend_session.h"
#include "mgl_env_flags.h"
#include "mgl_air_codegen.h"
#include "mgl_air_backend_internal.h"

namespace mgl::air {

void mglAirSetErr(char *err_buf, size_t err_cap, const char *fmt, ...)
{
    if (!err_buf || err_cap == 0 || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static bool exprUsesRuntimeArrayLength(const MGLExpr *e,
                                       const MGLIRModule *mod) {
    if (!e) return false;
    switch (e->kind) {
    case MGL_EXPR_MEMBER:
        return exprUsesRuntimeArrayLength(e->u.member.object, mod);
    case MGL_EXPR_INDEX:
        return exprUsesRuntimeArrayLength(e->u.index.object, mod) ||
               exprUsesRuntimeArrayLength(e->u.index.index, mod);
    case MGL_EXPR_CALL:
        if (strcmp(e->u.call.name, "__mgl_array_length") == 0 &&
            e->u.call.arg_count == 1) {
            const MGLIRSymbol *sb = ssboRootSym(e->u.call.args[0], mod);
            const MGLIRType *array = sb
                ? ssboExprType(e->u.call.args[0], sb, nullptr) : nullptr;
            if (array && array->kind == MGLIR_TYPE_ARRAY &&
                array->array_size == 0)
                return true;
        }
        for (uint32_t i = 0; i < e->u.call.arg_count; i++)
            if (exprUsesRuntimeArrayLength(e->u.call.args[i], mod)) return true;
        return false;
    case MGL_EXPR_UNARY:
        return exprUsesRuntimeArrayLength(e->u.unary.operand, mod);
    case MGL_EXPR_BINARY:
        return exprUsesRuntimeArrayLength(e->u.binary.lhs, mod) ||
               exprUsesRuntimeArrayLength(e->u.binary.rhs, mod);
    case MGL_EXPR_ASSIGN:
        return exprUsesRuntimeArrayLength(e->u.assign.lhs, mod) ||
               exprUsesRuntimeArrayLength(e->u.assign.rhs, mod);
    case MGL_EXPR_TERNARY:
        return exprUsesRuntimeArrayLength(e->u.ternary.cond, mod) ||
               exprUsesRuntimeArrayLength(e->u.ternary.then, mod) ||
               exprUsesRuntimeArrayLength(e->u.ternary.else_, mod);
    default:
        return false;
    }
}

static bool stmtUsesRuntimeArrayLength(const MGLStmt *st,
                                       const MGLIRModule *mod) {
    if (!st) return false;
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++)
            if (stmtUsesRuntimeArrayLength(st->u.compound.stmts[i], mod))
                return true;
        return false;
    case MGL_STMT_EXPR:
        return exprUsesRuntimeArrayLength(st->u.expr.expr, mod);
    case MGL_STMT_DECL:
        for (const MGLDecl *d = st->u.decl.decl; d; d = d->next_declarator) {
            if (d->init && exprUsesRuntimeArrayLength(d->init, mod))
                return true;
        }
        return false;
    case MGL_STMT_IF:
        return exprUsesRuntimeArrayLength(st->u.ifs.cond, mod) ||
               stmtUsesRuntimeArrayLength(st->u.ifs.then, mod) ||
               stmtUsesRuntimeArrayLength(st->u.ifs.else_, mod);
    case MGL_STMT_FOR:
        return stmtUsesRuntimeArrayLength(st->u.loop.init, mod) ||
               exprUsesRuntimeArrayLength(st->u.loop.cond, mod) ||
               exprUsesRuntimeArrayLength(st->u.loop.incr, mod) ||
               stmtUsesRuntimeArrayLength(st->u.loop.body, mod);
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        return exprUsesRuntimeArrayLength(st->u.whilex.cond, mod) ||
               stmtUsesRuntimeArrayLength(st->u.whilex.body, mod);
    case MGL_STMT_SWITCH:
        return exprUsesRuntimeArrayLength(st->u.switchx.cond, mod) ||
               stmtUsesRuntimeArrayLength(st->u.switchx.body, mod);
    case MGL_STMT_CASE:
        return exprUsesRuntimeArrayLength(st->u.casex.value, mod);
    case MGL_STMT_RETURN:
        return exprUsesRuntimeArrayLength(st->u.ret.value, mod);
    default:
        return false;
    }
}

bool translationUnitUsesRuntimeArrayLength(
    const MGLTranslationUnit *tu, const MGLIRModule *mod) {
    if (!tu || !mod) return false;
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        const MGLDecl *d = tu->decls[i];
        if (!d) continue;
        for (const MGLDecl *cur = d; cur; cur = cur->next_declarator) {
            if (exprUsesRuntimeArrayLength(cur->init, mod) ||
                stmtUsesRuntimeArrayLength(cur->body, mod))
                return true;
        }
    }
    return false;
}

uint32_t airSharedVarSize(const MGLIRType *ty)
{
    if (!ty)
        return 0u;
    uint32_t sz = 0u;
    if (mglIRComputeLayout(const_cast<MGLIRType *>(ty),
                           MGLIR_LAYOUT_STD430, &sz) != 0)
        return 0u;
    return sz;
}

uint32_t airSharedMemoryBytes(const MGLIRModule *mod)
{
    if (!mod)
        return 0u;
    uint32_t bytes = 0u;
    for (uint32_t si = 0; si < mod->symbol_count; si++) {
        const MGLIRSymbol *ss = mod->symbols[si];
        if (!ss || !ss->name || ss->is_function)
            continue;
        if (!(ss->qualifiers & MGL_AST_Q_SHARED))
            continue;
        uint32_t sz = airSharedVarSize(ss->type);
        if (!sz)
            continue;
        bytes = (bytes + 15u) & ~15u;
        bytes += sz;
    }
    if (bytes)
        bytes = (bytes + 15u) & ~15u;
    return bytes;
}

/* ---- legacy GLSL frontend wiring ----------------------
 *
 * The AIR frontend parses core-profile GLSL 4.50 only (mgl_glsl_lexer/parser/
 * sema have no legacy tokens such as gl_TexCoord / texture2D / gl_FragData).
 * Pre-3.30 sources (GLSL 1.10/1.20/1.50 style) are translated source-level
 * BEFORE parsing via mgl_legacy_compat (pure C, no glslang/SPIRV).  The
 * translation is applied at every source entry point below so the reflect
 * pass, the MSL compile pass and the interface check all observe the same
 * translated source.  A no-op when the source needs no translation. */

/* Detect + translate legacy GLSL.  Returns a malloc'd translated copy (caller
 * frees via free()) or NULL when the source needs no translation.  The caller
 * falls back to the original source on NULL. */
char *airPrepareLegacySource(const char *src, int air_stage) {
    char *translated = NULL;
    char err[256] = {0};
    int rc = mglFrontendRewriteLegacy(src, air_stage, &translated, err,
                                      sizeof(err));
    if (rc < 0) {
        fprintf(stderr, "MGL WARNING: %s\n", err[0] ? err : "legacy rewrite failed");
        return NULL;
    }
    return translated;
}



/* ---- expression codegen ----------------------------------------------- */

std::string userFnKey(const char *name, uint32_t n,
                             MGLIRType *const *pts)
{
    std::string k = std::string(name ? name : "") + "#" + std::to_string(n);
    for (uint32_t i = 0; i < n; i++) {
        const MGLIRType *t = pts ? pts[i] : nullptr;
        k += '_';
        if (!t) {
            k += 'x';
            continue;
        }
        if (t->kind == MGLIR_TYPE_ARRAY && t->elem_type) {
            k += 'a';
            t = t->elem_type;
        }
        char s = 'f';
        if (t->scalar == MGLIR_SCALAR_INT) s = 'i';
        else if (t->scalar == MGLIR_SCALAR_UINT) s = 'u';
        else if (t->scalar == MGLIR_SCALAR_INT64) s = 'q';
        else if (t->scalar == MGLIR_SCALAR_UINT64) s = 'Q';
        else if (t->scalar == MGLIR_SCALAR_BOOL) s = 'b';
        k += s;
        if (t->kind == MGLIR_TYPE_VECTOR) {
            k += 'v';
            k += (char)('0' + (t->cols % 10));
        } else if (t->kind == MGLIR_TYPE_MATRIX) {
            k += 'm';
            k += (char)('0' + (t->cols % 10));
            k += (char)('0' + (t->rows % 10));
        } else if (t->kind == MGLIR_TYPE_STRUCT && t->name) {
            k += 's';
            k += t->name;
        }
    }
    return k;
}

static int astTypeMatchesIR(const MGLDecl *p, const MGLIRType *ir)
{
    if (!p || !p->type || !ir) return 0;
    const MGLTypeSpec *t = p->type;
    if (p->array_count) {
        if (ir->kind != MGLIR_TYPE_ARRAY || !ir->elem_type) return 0;
        ir = ir->elem_type;
    } else if (ir->kind == MGLIR_TYPE_ARRAY) {
        return 0;
    }
    MGLIRScalar sc = MGLIR_SCALAR_FLOAT;
    switch (t->base) {
    case MGL_AST_TYPE_INT: sc = MGLIR_SCALAR_INT; break;
    case MGL_AST_TYPE_UINT: sc = MGLIR_SCALAR_UINT; break;
    case MGL_AST_TYPE_BOOL: sc = MGLIR_SCALAR_BOOL; break;
    case MGL_AST_TYPE_DOUBLE: sc = MGLIR_SCALAR_DOUBLE; break;
    case MGL_AST_TYPE_INT64: sc = MGLIR_SCALAR_INT64; break;
    case MGL_AST_TYPE_UINT64: sc = MGLIR_SCALAR_UINT64; break;
    case MGL_AST_TYPE_STRUCT:
        return ir->kind == MGLIR_TYPE_STRUCT &&
               (!t->name || !ir->name || strcmp(t->name, ir->name) == 0);
    case MGL_AST_TYPE_SAMPLER: return ir->kind == MGLIR_TYPE_SAMPLER;
    case MGL_AST_TYPE_IMAGE: return ir->kind == MGLIR_TYPE_IMAGE;
    case MGL_AST_TYPE_ATOMIC_UINT: return ir->kind == MGLIR_TYPE_ATOMIC_COUNTER;
    default: break;
    }
    if (ir->scalar != sc) return 0;
    if (t->mat_cols > 0)
        return ir->kind == MGLIR_TYPE_MATRIX &&
               ir->cols == (uint32_t)t->mat_cols &&
               ir->rows == (uint32_t)t->mat_rows;
    if (t->vec_size > 1)
        return ir->kind == MGLIR_TYPE_VECTOR &&
               ir->cols == (uint32_t)t->vec_size;
    return ir->kind == MGLIR_TYPE_SCALAR;
}

int mtypeConvRank(const MType &from, const MGLIRType *fromIR,
                         const MGLIRType *to)
{
    if (!to) return -1;
    /* GLSL has no implicit conversion for arrays or matrices; opaque and
     * struct parameters must match their exact IR struct/opaque kind so
     * overloaded helpers like Unpack(PackedVec4) vs Unpack(PackedUVec4)
     * dispatch to the right overload. */
    if (to->kind == MGLIR_TYPE_ARRAY) {
        if (!from.arr || !to->elem_type) return -1;
        MType e = from;
        e.arr = 0;
        const MGLIRType *elemIR =
            (fromIR && fromIR->kind == MGLIR_TYPE_ARRAY) ? fromIR->elem_type
                                                         : nullptr;
        return mtypeConvRank(e, elemIR, to->elem_type) == 0 ? 0 : -1;
    }
    if (from.arr) return -1;
    if (to->kind == MGLIR_TYPE_MATRIX)
        return from.cols == to->cols && from.rows == to->rows &&
               from.scalar == to->scalar ? 0 : -1;
    if (from.cols) return -1;
    if (to->kind == MGLIR_TYPE_STRUCT) {
        if (fromIR) {
            if (fromIR->kind != MGLIR_TYPE_STRUCT ||
                fromIR->member_count != to->member_count)
                return -1;
            if (fromIR->name && to->name &&
                strcmp(fromIR->name, to->name) != 0)
                return -1;
            return 0;
        }
        if (from.scalar != MGLIR_SCALAR_VOID || from.vec != 0)
            return -1;
        return 0;
    }
    if (fromIR && fromIR->kind == MGLIR_TYPE_STRUCT)
        return -1;
    if (to->kind == MGLIR_TYPE_SAMPLER ||
        to->kind == MGLIR_TYPE_IMAGE || to->kind == MGLIR_TYPE_ATOMIC_COUNTER)
        return 0;
    if (to->kind == MGLIR_TYPE_VECTOR) {
        if (from.vec != to->cols) return -1;
    } else if (to->kind == MGLIR_TYPE_SCALAR) {
        if (from.vec != 0) return -1;
    } else {
        return -1;
    }
    if (from.scalar == to->scalar) return 0;
    auto rnk = [](MGLIRScalar s) -> int {
        if (s == MGLIR_SCALAR_INT) return 0;
        if (s == MGLIR_SCALAR_UINT) return 1;
        if (s == MGLIR_SCALAR_FLOAT || s == MGLIR_SCALAR_HALF) return 2;
        if (s == MGLIR_SCALAR_DOUBLE) return 3;
        return -1;
    };
    int fi = rnk(from.scalar), ti = rnk(to->scalar);
    if (fi < 0 || ti < 0 || fi > ti) return -1;
    return ti;
}

const MGLIRSymbol *fnSymForDecl(const MGLIRModule *mod, const MGLDecl *d)
{
    if (!mod || !d || !d->name) return nullptr;
    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        const MGLIRSymbol *fs = mod->symbols[i];
        if (!fs || !fs->is_function || !fs->name ||
            strcmp(fs->name, d->name) != 0 ||
            fs->param_count != d->param_count)
            continue;
        int ok = 1;
        for (uint32_t p = 0; p < d->param_count; p++) {
            if (!d->params[p] ||
                !astTypeMatchesIR(d->params[p],
                                  fs->param_types ? fs->param_types[p]
                                                  : nullptr)) {
                ok = 0;
                break;
            }
        }
        if (ok) return fs;
    }
    return nullptr;
}

bool parseBindlessOpaqueCtor(const char *name, bool *outIsImage,
                                    MGLIRTexKind *outKind,
                                    MGLIRScalar *outStorage, int *outDepth)
{
    if (!name) return false;
    const char *p = name;
    MGLIRScalar storage = MGLIR_SCALAR_FLOAT;
    bool isImage = false;
    if (strncmp(p, "usampler", 8) == 0) {
        storage = MGLIR_SCALAR_UINT;
        p += 8;
    } else if (strncmp(p, "isampler", 8) == 0) {
        storage = MGLIR_SCALAR_INT;
        p += 8;
    } else if (strncmp(p, "sampler", 7) == 0) {
        p += 7;
    } else if (strncmp(p, "uimage", 6) == 0) {
        isImage = true;
        storage = MGLIR_SCALAR_UINT;
        p += 6;
    } else if (strncmp(p, "iimage", 6) == 0) {
        isImage = true;
        storage = MGLIR_SCALAR_INT;
        p += 6;
    } else if (strncmp(p, "image", 5) == 0) {
        isImage = true;
        p += 5;
    } else {
        return false;
    }
    int depth = 0;
    std::string suffix(p);
    if (!isImage && suffix.size() > 6 &&
        suffix.compare(suffix.size() - 6, 6, "Shadow") == 0) {
        depth = 1;
        suffix.resize(suffix.size() - 6);
    }
    MGLIRTexKind kind;
    if (suffix == "1D") kind = MGLIR_TEX_1D;
    else if (suffix == "2D") kind = MGLIR_TEX_2D;
    else if (suffix == "3D") kind = MGLIR_TEX_3D;
    else if (suffix == "Cube") kind = MGLIR_TEX_CUBE;
    else if (suffix == "2DRect") kind = MGLIR_TEX_2D_RECT;
    else if (suffix == "1DArray") kind = MGLIR_TEX_1D_ARRAY;
    else if (suffix == "2DArray") kind = MGLIR_TEX_2D_ARRAY;
    else if (suffix == "CubeArray") kind = MGLIR_TEX_CUBE_ARRAY;
    else if (suffix == "Buffer") kind = MGLIR_TEX_BUFFER;
    else if (suffix == "2DMS") kind = MGLIR_TEX_2D_MS;
    else if (suffix == "2DMSArray") kind = MGLIR_TEX_2D_MS_ARRAY;
    else return false;
    if (outIsImage) *outIsImage = isImage;
    if (outKind) *outKind = kind;
    if (outStorage) *outStorage = storage;
    if (outDepth) *outDepth = depth;
    return true;
}



static MGLIRType *cloneIRType(const MGLIRType *src) {
    if (!src) return nullptr;
    switch (src->kind) {
    case MGLIR_TYPE_SCALAR:
        return mglIRTypeScalar(src->scalar);
    case MGLIR_TYPE_VECTOR:
        return mglIRTypeVector(src->scalar, src->cols);
    case MGLIR_TYPE_MATRIX:
        return mglIRTypeMatrix(src->scalar, src->cols, src->rows);
    case MGLIR_TYPE_ARRAY: {
        MGLIRType *el = cloneIRType(src->elem_type);
        if (!el) return nullptr;
        return mglIRTypeArray(el, src->array_size);
    }
    case MGLIR_TYPE_STRUCT: {
        std::vector<MGLIRType *> members(src->member_count);
        std::vector<const char *> names(src->member_count);
        for (uint32_t i = 0; i < src->member_count; i++) {
            members[i] = cloneIRType(src->members[i]);
            names[i] = src->member_names[i];
            if (!members[i]) {
                for (uint32_t j = 0; j < i; j++)
                    mglIRTypeDestroy(members[j]);
                return nullptr;
            }
        }
        return mglIRTypeStruct(members.data(), names.data(),
                               src->member_count, src->name);
    }
    case MGLIR_TYPE_SAMPLER:
        return mglIRTypeSampler(src->tex_kind, src->tex_storage, src->tex_depth);
    case MGLIR_TYPE_IMAGE:
        return mglIRTypeImage(src->tex_kind, src->tex_storage, 0);
    default:
        return nullptr;
    }
}

/* Resolve a declarator's type to IR (scalars/vectors/matrices/named
 * structs/bindless sampler+image + array dims).  Named struct members clone
 * the registered type. */
MGLIRType *astDeclToIRType(Codegen &cg, const MGLDecl *d) {
    if (!d || !d->type) return nullptr;
    const MGLTypeSpec *ts = d->type;
    MGLIRType *base = nullptr;
    if (ts->base == MGL_AST_TYPE_STRUCT) {
        if (!ts->name) return nullptr;
        auto it = cg.structTypes.find(ts->name);
        if (it == cg.structTypes.end()) return nullptr;
        base = cloneIRType(it->second);
    } else if (ts->base == MGL_AST_TYPE_SAMPLER ||
               ts->base == MGL_AST_TYPE_IMAGE) {
        bool isImg = (ts->base == MGL_AST_TYPE_IMAGE);
        MGLIRTexKind tk = MGLIR_TEX_2D;
        MGLIRScalar sc = MGLIR_SCALAR_FLOAT;
        int depth = 0;
        if (ts->name)
            parseBindlessOpaqueCtor(ts->name, &isImg, &tk, &sc, &depth);
        base = isImg ? mglIRTypeImage(tk, sc, 0)
                     : mglIRTypeSampler(tk, sc, depth);
    } else if (ts->mat_cols > 1) {
        base = mglIRTypeMatrix(astBaseToIRScalar(ts->base),
                               (uint32_t)ts->mat_cols,
                               (uint32_t)(ts->mat_rows > 0 ? ts->mat_rows
                                                           : ts->mat_cols));
    } else if (ts->vec_size > 1) {
        base = mglIRTypeVector(astBaseToIRScalar(ts->base),
                               (uint32_t)ts->vec_size);
    } else if (ts->base <= MGL_AST_TYPE_DOUBLE ||
               ts->base == MGL_AST_TYPE_INT64 ||
               ts->base == MGL_AST_TYPE_UINT64) {
        base = mglIRTypeScalar(astBaseToIRScalar(ts->base));
    }
    if (!base) return nullptr;
    if (d->array_count > 0 && d->array_dims) {
        for (int i = (int)d->array_count - 1; i >= 0; i--) {
            MGLIRType *arr = mglIRTypeArray(base, d->array_dims[i]);
            if (!arr) {
                mglIRTypeDestroy(base);
                return nullptr;
            }
            base = arr;
        }
    }
    return base;
}

static void registerStructTypeDecl(Codegen &cg, const MGLDecl *d) {
    if (!d || !d->type || d->type->base != MGL_AST_TYPE_STRUCT ||
        !d->type->name || !d->struct_members ||
        d->struct_member_count == 0)
        return;
    if (cg.structTypes.count(d->type->name))
        return;
    std::vector<MGLIRType *> members;
    std::vector<const char *> names;
    int ok = 1;
    for (uint32_t j = 0; j < d->struct_member_count && ok; j++) {
        for (MGLDecl *m = d->struct_members[j]; m; m = m->next_declarator) {
            MGLIRType *mt = astDeclToIRType(cg, m);
            if (!mt) {
                ok = 0;
                break;
            }
            members.push_back(mt);
            names.push_back(m->name ? m->name : "");
        }
    }
    if (!ok || members.empty()) {
        for (MGLIRType *mt : members)
            if (mt) mglIRTypeDestroy(mt);
        return;
    }
    MGLIRType *st = mglIRTypeStruct(members.data(), names.data(),
                                    (uint32_t)members.size(), d->type->name);
    if (!st) {
        for (MGLIRType *mt : members)
            mglIRTypeDestroy(mt);
        return;
    }
    cg.structTypes[d->type->name] = st;
    if (cg.ownedIRTypes)
        cg.ownedIRTypes->push_back(st);
}

static void collectStructTypesFromStmt(Codegen &cg, const MGLStmt *st) {
    if (!st) return;
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++)
            collectStructTypesFromStmt(cg, st->u.compound.stmts[i]);
        break;
    case MGL_STMT_DECL:
        for (const MGLDecl *d = st->u.decl.decl; d; d = d->next_declarator)
            registerStructTypeDecl(cg, d);
        break;
    case MGL_STMT_IF:
        collectStructTypesFromStmt(cg, st->u.ifs.then);
        collectStructTypesFromStmt(cg, st->u.ifs.else_);
        break;
    case MGL_STMT_FOR:
        collectStructTypesFromStmt(cg, st->u.loop.init);
        collectStructTypesFromStmt(cg, st->u.loop.body);
        break;
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        collectStructTypesFromStmt(cg, st->u.whilex.body);
        break;
    case MGL_STMT_SWITCH:
        collectStructTypesFromStmt(cg, st->u.switchx.body);
        break;
    default:
        break;
    }
}

void collectStructTypes(Codegen &cg, const MGLTranslationUnit *tu) {
    if (!tu) return;
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        MGLDecl *d = tu->decls[i];
        registerStructTypeDecl(cg, d);
        /* Local `struct S { … };` inside functions are not TU decls. */
        if (d && d->body)
            collectStructTypesFromStmt(cg, d->body);
    }
    if (!cg.structTypes.count("gl_DepthRangeParameters")) {
        MGLIRType *members[3] = {
            mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
            mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
            mglIRTypeScalar(MGLIR_SCALAR_FLOAT),
        };
        const char *names[3] = { "near", "far", "diff" };
        MGLIRType *st = mglIRTypeStruct(members, names, 3,
                                        "gl_DepthRangeParameters");
        if (st) {
            cg.structTypes["gl_DepthRangeParameters"] = st;
            if (cg.ownedIRTypes)
                cg.ownedIRTypes->push_back(st);
        }
    }
    if (!cg.structTypes.count("gl_PointParameters")) {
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
        MGLIRType *st = mglIRTypeStruct(members, names, 7,
                                        "gl_PointParameters");
        if (st) {
            cg.structTypes["gl_PointParameters"] = st;
            if (cg.ownedIRTypes)
                cg.ownedIRTypes->push_back(st);
        }
    }
}

void emitStmt(Codegen &cg, const MGLStmt *st, const MGLIRModule *mod,
                         std::map<std::string, MType> *locals)
{
    static const mgl::air::AirStmtDeps deps = {
        emitExpr,
        exprType,
        assembleReturn,
        cloneIRType,
    };
    mgl::air::emitStmt(cg, st, mod, locals, deps);
}

} /* namespace mgl::air */

using mgl::air::CaptureKind;
using mgl::air::CompileOptions;
using mgl::air::compileGLSLImpl;
using mgl::air::mglAirSetErr;
using mgl::air::translationUnitUsesRuntimeArrayLength;
using mgl::air::airSharedMemoryBytes;
using mgl::air::airPrepareLegacySource;
using mgl::air::subroutineAssignSlots;
using mgl::air::translationUnitNeedsFragmentSparseResidency;
using mgl::air::translationUnitNeedsSparseResidency;
using mgl::air::MType;
using mgl::air::VarSym;
using mgl::air::typeFromIR;
using mgl::air::varyingLocationSpan;
using mgl::air::collectStageVarSyms;
using mgl::air::assignStageVarSymLocations;

extern "C" int mglShaderCompileGLSL(const char *src, int stage,
                                    unsigned char **metallib_out,
                                    size_t *size_out, char *err_buf,
                                    size_t err_cap) {
    CompileOptions opt;
    opt.stage = stage;
    return compileGLSLImpl(src, opt, metallib_out, size_out, err_buf, err_cap);
}

/* XFB capture variant: the vertex stage writes its full output record
 * (position + varyings) into a device buffer at location 29 with
 * rasterization disabled (the capture variant of the mglShaderCompileGLSL
 * compile entry). attrib_names is optional (glBindAttribLocation map). */
extern "C" int mglShaderCompileGLSLCapture(const char *src,
                                           const char *const *attrib_names,
                                           unsigned char **metallib_out,
                                           size_t *size_out, char *err_buf,
                                           size_t err_cap) {
    CompileOptions opt;
    opt.stage = MGL_STAGE_VERTEX;
    opt.capture = CaptureKind::VsXfb;
    opt.attrib_names = attrib_names;
    return compileGLSLImpl(src, opt, metallib_out, size_out, err_buf, err_cap);
}

extern "C" int mglShaderCompileGLSLTessCapture(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    char *err_buf, size_t err_cap) {
    CompileOptions opt;
    opt.stage = MGL_STAGE_VERTEX;
    opt.capture = CaptureKind::Tess;
    opt.attrib_names = attrib_names;
    return compileGLSLImpl(src, opt, metallib_out, size_out, err_buf, err_cap);
}

extern "C" int mglShaderCompileGLSLCullDistanceCapture(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    char *err_buf, size_t err_cap) {
    CompileOptions opt;
    opt.stage = MGL_STAGE_VERTEX;
    opt.capture = CaptureKind::CullDistance;
    opt.attrib_names = attrib_names;
    return compileGLSLImpl(src, opt, metallib_out, size_out, err_buf, err_cap);
}


/* Copy the translation unit's subroutine tables into the fixed-shape ABI
 * mirror the GL side reads.  Silently truncates at the ABI caps: a shader with
 * more types/impls/uniforms than that keeps working, the queries just see the
 * first ones (the caps are far above any CTS case). */
/* Returns 0 on success, -1 when the shader declares more subroutine
 * types/implementations/uniforms than the reflection table can represent.
 * Overflow is a hard error rather than a silent truncation: the GL side would
 * otherwise advertise fewer indices/locations than the AIR dispatch uses. */
static int fillSubroutineTable(const MGLTranslationUnit *tu,
                               MGLAIRSubroutineTable *out)
{
    if (!tu || !out) return 0;
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0; i < MGL_AIR_MAX_SUBROUTINE_UNIFORMS; i++)
        out->uniform_location[i] = MGL_SUBROUTINE_LOCATION_NONE;
    uint32_t implBase = 0;   /* highest absolute index + 1 seen so far */
    std::vector<bool> taken;
    for (uint32_t i = 0; i < tu->subroutine_type_count; i++) {
        const MGLSubroutineType *st = &tu->subroutine_types[i];
        if (i >= MGL_AIR_MAX_SUBROUTINE_TYPES) {
            return -1;
        }
        MGLAIRSubroutineTypeInfo *dst = &out->types[i];
        if (st->name) {
            snprintf(dst->name, sizeof(dst->name), "%s", st->name);
        }
        /* Absolute, program-wide indices (GL 4.6 §7.10).  A type's own slot
         * range is [lowest, highest] of the indices it claimed, so the table
         * can keep reporting a per-type base while dispatch compares against
         * the absolute values. */
        uint32_t slotOfImpl[MGL_AIR_MAX_SUBROUTINE_IMPLS] = {};
        int rc = subroutineAssignSlots(st, &taken, slotOfImpl);
        if (rc != 0) return -1;
        uint32_t lowest = UINT32_MAX, highest = 0, written = 0;
        for (uint32_t k = 0; k < st->impl_count; k++) {
            if (!st->impls[k]) continue;
            uint32_t abs = slotOfImpl[k];
            if (abs >= MGL_AIR_MAX_SUBROUTINE_IMPLS) return -1;
            dst->impls[abs][0] = '\0';
            snprintf(dst->impls[abs], sizeof(dst->impls[0]), "%s",
                     st->impls[k]);
            dst->impl_indices[abs] = abs;
            if (abs < lowest) lowest = abs;
            if (abs > highest) highest = abs;
            written++;
            if (abs + 1u > implBase) implBase = abs + 1u;
        }
        if (written == 0) {
            out->type_impl_base[i] = 0;
        } else {
            out->type_impl_base[i] = lowest;
        }
        dst->impl_count = (written == 0) ? 0u : (highest + 1u);
        /* Ordinal list for the enumerating queries (ascending absolute). */
        for (uint32_t abs = 0; abs < dst->impl_count; abs++) {
            if (!dst->impls[abs][0]) continue;
            if (dst->impl_name_count >= MGL_AIR_MAX_SUBROUTINE_IMPLS) return -1;
            snprintf(dst->impl_names[dst->impl_name_count],
                     sizeof(dst->impl_names[0]), "%s", dst->impls[abs]);
            dst->impl_name_index[dst->impl_name_count] = abs;
            dst->impl_name_count++;
        }
        for (uint32_t k = 0; k < st->uniform_count; k++) {
            if (!st->uniforms[k]) continue;
            /* One location per array element, in element order. */
            uint32_t elements = (st->uniform_counts && st->uniform_counts[k] > 0)
                                    ? st->uniform_counts[k]
                                    : 1u;
            const char *base = st->uniforms[k];
            /* Strip any "[...]" the source already spelled, so the element
             * suffix this loop generates is the only subscript. */
            char baseName[MGL_AIR_SUBROUTINE_NAME_MAX];
            snprintf(baseName, sizeof(baseName), "%s", base);
            {
                char *bracket = strchr(baseName, '[');
                if (bracket) *bracket = '\0';
            }
            const uint32_t *dims =
                (st->uniform_dims && st->uniform_dims[k])
                    ? st->uniform_dims[k]
                    : NULL;
            uint32_t dimCount =
                (st->uniform_dim_counts && dims) ? st->uniform_dim_counts[k] : 0u;
            if (dimCount == 0u && elements > 1u) dimCount = 1u;
            for (uint32_t e = 0; e < elements; e++) {
                if (out->uniform_count >= MGL_AIR_MAX_SUBROUTINE_UNIFORMS) {
                    return -1;
                }
                char *slot = out->uniform_names[out->uniform_count];
                if (elements == 1 && dimCount == 0u) {
                    snprintf(slot, sizeof(out->uniform_names[0]), "%s",
                             baseName);
                } else if (dimCount > 1u) {
                    /* Row-major element name: u1[i][j]. */
                    char suffix[64];
                    size_t used = 0;
                    uint32_t remainder = e;
                    uint32_t rowMajor[8];
                    uint32_t rows = dimCount > 8u ? 8u : dimCount;
                    for (uint32_t d = 0; d < rows; d++) {
                        /* AUDIT-026: refuse wrapped host-side stride product. */
                        uint64_t stride64 = 1u;
                        for (uint32_t k2 = d + 1u; k2 < rows; k2++) {
                            uint32_t dim = dims[k2] ? dims[k2] : 1u;
                            if (dim == 0u ||
                                stride64 > UINT64_MAX / (uint64_t)dim)
                                return -1;
                            stride64 *= (uint64_t)dim;
                        }
                        if (stride64 > UINT32_MAX)
                            return -1;
                        uint32_t stride = (uint32_t)stride64;
                        rowMajor[d] = stride ? (remainder / stride) : 0u;
                        if (stride) remainder %= stride;
                    }
                    for (uint32_t d = 0; d < rows; d++) {
                        int n = snprintf(suffix + used, sizeof(suffix) - used,
                                         "[%u]", rowMajor[d]);
                        if (n <= 0) break;
                        used += (size_t)n;
                        if (used >= sizeof(suffix)) break;
                    }
                    snprintf(slot, sizeof(out->uniform_names[0]), "%s%s",
                             baseName, suffix);
                } else {
                    snprintf(slot, sizeof(out->uniform_names[0]), "%s[%u]",
                             baseName, e);
                }
                out->uniform_type[out->uniform_count] = i;
                out->uniform_element[out->uniform_count] = e;
                /* Each table row is one location (one array element), so the
                 * per-row span is 1; `GL_ARRAY_SIZE` for the uniform itself is
                 * reported from the first row's `declared_elements`. */
                out->uniform_array_size[out->uniform_count] = 1u;
                out->uniform_declared_elements[out->uniform_count] = elements;
                out->uniform_location[out->uniform_count] =
                    (st->uniform_locations && st->uniform_locations[k] >= 0)
                        ? st->uniform_locations[k] + (int32_t)e
                        : MGL_SUBROUTINE_LOCATION_NONE;
                out->uniform_count++;
            }
        }
        out->type_count = i + 1u;
    }
    out->total_impl_count = implBase;
    return 0;
}

/* Returns 0 on success, -1 when the subroutine reflection overflowed. */
static int fillStageInfo(const MGLTranslationUnit *tu,
                         const MGLIRModule *mod, int stage,
                         const char *src, MGLAIRStageInfo *stage_info) {
    (void)src;
    memset(stage_info, 0, sizeof(*stage_info));
    if (fillSubroutineTable(tu, &stage_info->subroutines) != 0) return -1;
    stage_info->needs_runtime_array_size_buffer =
        translationUnitUsesRuntimeArrayLength(tu, mod) ? 1u : 0u;
    stage_info->needs_sparse_residency =
        (stage == MGL_STAGE_COMPUTE &&
         translationUnitNeedsSparseResidency(mod, tu)) ||
        (stage == MGL_STAGE_FRAGMENT &&
         translationUnitNeedsFragmentSparseResidency(mod, tu));
    stage_info->needs_bindless_heap = tu && tu->ext_bindless_texture ? 1u : 0u;
    if (stage != MGL_STAGE_FRAGMENT && stage != MGL_STAGE_COMPUTE && mod) {
        stage_info->cull_distance_count =
            mglFrontendBuiltinArrayCount(mod, tu, "gl_CullDistance");
        stage_info->clip_distance_count =
            mglFrontendBuiltinArrayCount(mod, tu, "gl_ClipDistance");
        stage_info->uses_cull_distance =
            stage_info->cull_distance_count > 0 ? 1u : 0u;
    }
    /* Publish the exact builtin usage the ObjC layer used to recover by scanning
     * the shader source (all gl_ builtins are filtered from the reflected
     * resource lists, so they cannot be seen there). */
    stage_info->builtin_mask = 0u;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_PointSize"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_POINT_SIZE;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_PrimitiveID"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_PRIMITIVE_ID;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_ClipDistance"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_CLIP_DISTANCE;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_CullDistance"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_CULL_DISTANCE;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_Layer"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_LAYER;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_ViewportIndex"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_VIEWPORT_INDEX;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_VertexID") ||
        mglFrontendBuiltinUsed(mod, tu, "gl_VertexIndex"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_VERTEX_ID;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_BaseVertex") ||
        mglFrontendBuiltinUsed(mod, tu, "gl_BaseVertexARB"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_BASE_VERTEX;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_BaseInstance") ||
        mglFrontendBuiltinUsed(mod, tu, "gl_BaseInstanceARB"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_BASE_INSTANCE;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_DrawID") ||
        mglFrontendBuiltinUsed(mod, tu, "gl_DrawIDARB"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_DRAW_ID;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_FragCoord"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_FRAG_COORD;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_PointCoord"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_POINT_COORD;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_NumSamples"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_NUM_SAMPLES;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_SampleID"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_SAMPLE_ID;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_SamplePosition"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_SAMPLE_POSITION;
    if (mglFrontendBuiltinUsed(mod, tu, "gl_SampleMask") ||
        mglFrontendBuiltinUsed(mod, tu, "gl_SampleMaskIn"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_SAMPLE_MASK;
    if (mglFrontendBuiltinUsed(mod, tu, "interpolateAtSample"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_INTERPOLATE_AT_SAMPLE;
    if (mglFrontendBuiltinUsed(mod, tu, "interpolateAtOffset"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_INTERPOLATE_AT_OFFSET;
    if (mglFrontendBuiltinUsed(mod, tu, "dFdy") ||
        mglFrontendBuiltinUsed(mod, tu, "dFdyFine") ||
        mglFrontendBuiltinUsed(mod, tu, "dFdyCoarse") ||
        mglFrontendBuiltinUsed(mod, tu, "interpolateAtOffset") ||
        mglFrontendBuiltinUsed(mod, tu, "interpolateAtSample"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_DERIV_Y;
    if (mglFrontendStageUsesSampleInterpolation(mod, tu))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_SAMPLE_INTERPOLATION;
    if (stage == MGL_STAGE_FRAGMENT && tu->layout_post_depth_coverage &&
        mglFrontendBuiltinUsed(mod, tu, "gl_SampleMaskIn"))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_POST_DEPTH_COVERAGE;
    const bool forceLateDepth =
        stage == MGL_STAGE_FRAGMENT &&
        !tu->layout_early_fragment_tests &&
        !tu->layout_post_depth_coverage &&
        tu->layout_depth != MGL_DEPTH_LAYOUT_UNCHANGED &&
        mgl::air::airModuleHasWritableStorageSideEffects(mod);
    if (stage == MGL_STAGE_FRAGMENT &&
        ((mod->writes_frag_depth != 0 &&
          tu->layout_depth != MGL_DEPTH_LAYOUT_UNCHANGED) ||
         forceLateDepth))
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_FRAG_DEPTH;
    if (stage == MGL_STAGE_FRAGMENT && mod) {
        for (uint32_t i = 0; i < mod->symbol_count; i++) {
            const MGLIRSymbol *s = mod->symbols[i];
            if (!s || s->is_function || !s->type || !s->name) continue;
            if (!(s->qualifiers & MGL_AST_Q_IN)) continue;
            if (strncmp(s->name, "gl_", 3) == 0) continue;
            const MGLIRType *t = s->type;
            while (t && t->kind == MGLIR_TYPE_ARRAY) t = t->elem_type;
            const bool intOrDouble = t &&
                (t->scalar == MGLIR_SCALAR_INT ||
                 t->scalar == MGLIR_SCALAR_UINT ||
                 t->scalar == MGLIR_SCALAR_DOUBLE);
            if ((s->qualifiers & MGL_AST_Q_FLAT) || intOrDouble) {
                stage_info->builtin_mask |= MGL_AIR_BUILTIN_FLAT_INPUT;
                break;
            }
        }
    }
    if (stage == MGL_STAGE_FRAGMENT)
        stage_info->blend_support = tu->layout_blend_support;
    if (stage_info->uses_tess_level)
        stage_info->builtin_mask |= MGL_AIR_BUILTIN_TESS_LEVEL;
    if (stage == MGL_STAGE_TESS_CONTROL && tu->layout_vertices > 0)
        stage_info->tess_control_output_vertices =
            static_cast<uint32_t>(tu->layout_vertices);
    if (stage == MGL_STAGE_TESS_EVALUATION) {
        stage_info->tess_gen_mode_specified =
            (tu->layout_primitive == MGL_AST_TES_TRIANGLES ||
             tu->layout_primitive == MGL_AST_TES_QUADS ||
             tu->layout_primitive == MGL_AST_TES_ISOLINES)
                ? 1u : 0u;
        stage_info->tess_gen_mode =
            tu->layout_primitive == MGL_AST_TES_QUADS ? GL_QUADS :
            tu->layout_primitive == MGL_AST_TES_ISOLINES ? GL_ISOLINES :
            GL_TRIANGLES;
        stage_info->tess_gen_spacing =
            tu->layout_spacing == MGL_AST_SPACING_FRACTIONAL_EVEN
                ? GL_FRACTIONAL_EVEN :
            tu->layout_spacing == MGL_AST_SPACING_FRACTIONAL_ODD
                ? GL_FRACTIONAL_ODD : GL_EQUAL;
        stage_info->tess_gen_vertex_order =
            tu->layout_winding == MGL_AST_WINDING_CW ? GL_CW : GL_CCW;
        stage_info->tess_gen_point_mode = tu->layout_point_mode ? 1u : 0u;
        stage_info->uses_tess_level =
            (mglFrontendBuiltinArrayCount(mod, tu, "gl_TessLevelOuter") > 0u ||
             mglFrontendBuiltinArrayCount(mod, tu, "gl_TessLevelInner") > 0u)
                ? 1u : 0u;
    }
    if (stage == MGL_STAGE_GEOMETRY) {
        switch (tu->layout_primitive) {
        case MGL_AST_GS_IN_POINTS:
            stage_info->geometry_input_type = GL_POINTS;
            break;
        case MGL_AST_GS_IN_LINES:
            stage_info->geometry_input_type = GL_LINES;
            break;
        case MGL_AST_GS_IN_LINES_ADJACENCY:
            stage_info->geometry_input_type = GL_LINES_ADJACENCY;
            break;
        case MGL_AST_GS_IN_TRIANGLES_ADJACENCY:
            stage_info->geometry_input_type = GL_TRIANGLES_ADJACENCY;
            break;
        default:
            stage_info->geometry_input_type = GL_TRIANGLES;
            break;
        }
        switch (tu->layout_primitive_out) {
        case MGL_AST_GS_OUT_POINTS:
            stage_info->geometry_output_type = GL_POINTS;
            break;
        case MGL_AST_GS_OUT_LINE_STRIP:
            stage_info->geometry_output_type = GL_LINE_STRIP;
            break;
        default:
            stage_info->geometry_output_type = GL_TRIANGLE_STRIP;
            break;
        }
        stage_info->geometry_vertices_out = tu->layout_max_vertices > 0
            ? static_cast<uint32_t>(tu->layout_max_vertices) : 0u;
        stage_info->geometry_max_vertices_specified =
            tu->layout_max_vertices >= 0 ? 1u : 0u;
        stage_info->geometry_invocations = tu->layout_invocations > 0
            ? static_cast<uint32_t>(tu->layout_invocations) : 1u;
        /* Per-stream output layout: count the OUTPUT varyings per stream
         * (position + varying slots at 16B each make the XFB record
         * stride).  Streams above 0 are transform-feedback only. */
        uint32_t count[MGL_AIR_GS_MAX_STREAMS] = {};
        uint32_t maxStream = 0u;
        for (uint32_t i = 0u; i < mod->symbol_count; i++) {
            const MGLIRSymbol *s = mod->symbols[i];
            if (s->is_function || !s->name) {
                continue;
            }
            if (!(s->qualifiers & MGL_AST_Q_OUT)) continue;
            int32_t stream = s->stream >= 0
                ? s->stream
                : (tu->layout_stream >= 0 ? tu->layout_stream : 0);
            if (stream < 0 || stream >= MGL_AIR_GS_MAX_STREAMS) stream = 0;
            if ((uint32_t)stream > maxStream) maxStream = (uint32_t)stream;
            if (strncmp(s->name, "gl_", 3) == 0) continue;
            count[stream]++;
        }
        stage_info->gs_stream_count = maxStream + 1u;
        for (uint32_t s = 0u; s < MGL_AIR_GS_MAX_STREAMS; s++) {
            stage_info->gs_stream_varying_count[s] = count[s];
            stage_info->gs_stream_xfb_stride[s] = 16u + count[s] * 16u;
        }
    }
    if (stage == MGL_STAGE_COMPUTE) {
        /* Unspecified axes default to 1 (GLSL 4.60 §4.4.1.4). */
        stage_info->compute_local_size_x =
            tu->layout_local_size_x > 0 ? (uint32_t)tu->layout_local_size_x
                                        : 1u;
        stage_info->compute_local_size_y =
            tu->layout_local_size_y > 0 ? (uint32_t)tu->layout_local_size_y
                                        : 1u;
        stage_info->compute_local_size_z =
            tu->layout_local_size_z > 0 ? (uint32_t)tu->layout_local_size_z
                                        : 1u;
        stage_info->shared_memory_bytes = airSharedMemoryBytes(mod);
    }
    return 0;
}

extern "C" int mglAirReflectGLSLStageInfo(
    const char *src, int stage, MGLAIRStageInfo *stage_info,
    char *err_buf, size_t err_cap) {
    if (!src || !stage_info) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "bad args");
        return -1;
    }
    /* Legacy GLSL frontend wiring: translate pre-3.30 constructs before
     * parsing (mglShaderInterfaceCheck/compileGLSLImpl do the same). */
    std::unique_ptr<char[]> legacy_holder(airPrepareLegacySource(src, stage));
    const char *esrc = legacy_holder ? legacy_holder.get() : src;
    MGLTranslationUnit *tu = mglGLSLParse(esrc, strlen(esrc));
    if (!tu || tu->error) {
        if (err_buf && err_cap) {
            snprintf(err_buf, err_cap, "%s",
                     (tu && tu->error) ? tu->error : "parse: out of memory");
        }
        mglGLSLTranslationUnitDestroy(tu);
        return -1;
    }
    MGLIRModule mod = {};
    MGLSemaError *errors = nullptr;
    uint32_t error_count = 0;
    int hard = mglGLSLSemanticCheck(tu, stage, &mod, &errors, &error_count);
    if (hard) {
        if (err_buf && err_cap && errors && error_count) {
            snprintf(err_buf, err_cap, "line %u: %s",
                     errors[0].line, errors[0].message);
        }
        mglGLSLSemanticCheckDestroy(errors, error_count);
        mglIRModuleDestroy(&mod);
        mglGLSLTranslationUnitDestroy(tu);
        return -1;
    }
    mglGLSLSemanticCheckDestroy(errors, error_count);
    if (fillStageInfo(tu, &mod, stage, esrc, stage_info) != 0) {
        mglIRModuleDestroy(&mod);
        mglGLSLTranslationUnitDestroy(tu);
        mglAirSetErr(err_buf, err_cap,
                     "subroutine tables exceed the MGL reflection capacity "
                     "(max %d types / %d implementations per type / %d uniform "
                     "locations)",
                     MGL_AIR_MAX_SUBROUTINE_TYPES, MGL_AIR_MAX_SUBROUTINE_IMPLS,
                     MGL_AIR_MAX_SUBROUTINE_UNIFORMS);
        return -1;
    }
    mglIRModuleDestroy(&mod);
    mglGLSLTranslationUnitDestroy(tu);
    return 0;
}

namespace {

struct AirDiskCacheKey {
    uint64_t hi = 0u;
    uint64_t lo = 0u;
    bool operator==(const AirDiskCacheKey &o) const noexcept {
        return hi == o.hi && lo == o.lo;
    }
};

struct AirDiskCacheKeyHash {
    size_t operator()(const AirDiskCacheKey &k) const noexcept {
        return static_cast<size_t>(k.hi ^ (k.lo * 0x9e3779b97f4a7c15ull));
    }
};

struct AirDiskCacheHeader {
    uint32_t magic;
    uint32_t epoch;
    uint8_t  noop_fragment;
    uint8_t  uses_point_size_params;
    uint8_t  pad[2];
    uint32_t payload_size;
    uint64_t key_hi;
    uint64_t key_lo;
};

constexpr uint32_t kAirDiskCacheMagic = 0x534C474Du; /* "MGLS" */

static bool airShaderCacheEnabled() {
    const char *v = std::getenv("MGL_SHADER_DISK_CACHE");
    if (v && v[0] == '0' && v[1] == '\0') return false;
    return true;
}

static AirDiskCacheKey computeAirCacheKey(
    const char *src,
    const CompileOptions &opt,
    uint32_t raw_flags) {
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x9e3779b97f4a7c15ull;
    auto mixBytes = [&](const void *p, size_t n) {
        const auto *b = static_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; ++i) {
            h1 ^= b[i];
            h1 *= 1099511628211ull;
            h2 ^= static_cast<uint64_t>(b[i]) + (h2 << 6) + (h2 >> 2);
            h2 *= 0x100000001b3ull;
        }
    };
    auto mixU64 = [&](uint64_t v) { mixBytes(&v, sizeof(v)); };

    mixU64(MGL_AIR_CODEGEN_EPOCH);
    mixU64(static_cast<uint64_t>(opt.stage));
    mixU64(raw_flags);
    mixU64(static_cast<uint64_t>(opt.capture));
    mixU64((opt.has_gs ? 1ull : 0ull) |
           (opt.direct_primitive_id ? 2ull : 0ull) |
           (opt.force_tes_compute ? 4ull : 0ull) |
           (opt.tes_vertex_render ? 8ull : 0ull) |
           (opt.clip_depth_zero_to_one ? 16ull : 0ull) |
           (opt.fs_clip_emulate ? 32ull : 0ull) |
           (opt.software_sampler_reduction ? 64ull : 0ull) |
           (opt.lod_bias ? 128ull : 0ull) |
           (opt.no_frag_depth ? 256ull : 0ull) |
           (opt.alpha_to_coverage ? 512ull : 0ull) |
           (opt.emit_point_size ? 1024ull : 0ull) |
           (opt.fp16_color_out ? 2048ull : 0ull));
    mixU64(static_cast<uint64_t>(opt.advanced_blend_equation + 2));
    mixU64(opt.tessPatchVertices);
    mixU64(opt.sparseResidencyBufferIndex);
    if (const char *opt_dis = std::getenv("MGL_DISABLE_AIR_OPT")) {
        mixBytes(opt_dis, std::strlen(opt_dis) + 1u);
    }
    if (src) {
        const size_t slen = std::strlen(src);
        mixU64(slen);
        mixBytes(src, slen);
    }
    if (opt.attrib_names) {
        mixU64(0xA771B001ull);
        for (int i = 0; i < MAX_ATTRIBS; ++i) {
            if (opt.attrib_names[i] && opt.attrib_names[i][0]) {
                mixU64(static_cast<uint64_t>(i));
                mixBytes(opt.attrib_names[i], std::strlen(opt.attrib_names[i]) + 1u);
            }
        }
    }
    if (opt.iface_location_peers && opt.iface_location_peers->list &&
        opt.iface_location_peers->count > 0u) {
        mixU64(0x1FACE001ull);
        mixU64(opt.iface_location_peers->count);
        for (uint32_t i = 0u; i < opt.iface_location_peers->count; ++i) {
            const MGLShaderResource &r = opt.iface_location_peers->list[i];
            mixU64((static_cast<uint64_t>(r.location) << 32) |
                   (static_cast<uint64_t>(r.gl_type) & 0xFFFFFFFFull));
            mixU64((static_cast<uint64_t>(static_cast<uint32_t>(r.gl_array_size)) << 32) |
                   (static_cast<uint64_t>(r.binding) & 0xFFFFFFFFull));
            if (r.name) mixBytes(r.name, std::strlen(r.name) + 1u);
        }
    }
    if (opt.frag_data_bindings && opt.frag_data_binding_count > 0u) {
        mixU64(0xF8A6DA7A01ull);
        mixU64(opt.frag_data_binding_count);
        for (uint32_t i = 0u; i < opt.frag_data_binding_count; ++i) {
            const MGLFragDataBinding &b = opt.frag_data_bindings[i];
            mixU64((static_cast<uint64_t>(b.color_number) << 32) |
                   static_cast<uint64_t>(b.index));
            if (b.name) mixBytes(b.name, std::strlen(b.name) + 1u);
        }
    }
    if (opt.logic_op) {
        mixU64(0x1061C001ull);
        mixBytes(opt.logic_op, sizeof(*opt.logic_op));
    }
    return AirDiskCacheKey{h1 ? h1 : 1ull, h2 ? h2 : 1ull};
}

struct AirMetallibCache {
    static constexpr size_t kMaxMemEntries = 512u;
    struct MemEntry {
        std::vector<uint8_t> bytes;
        bool noop_fragment = false;
        bool uses_point_size_params = false;
        std::list<AirDiskCacheKey>::iterator lru_it;
    };

    std::mutex mutex;
    std::string dir;
    bool dir_ready = false;
    std::unordered_map<AirDiskCacheKey, MemEntry, AirDiskCacheKeyHash> mem;
    std::list<AirDiskCacheKey> lru;

    void ensureDirLocked() {
        if (dir_ready) return;
        dir_ready = true;
        const char *home = std::getenv("HOME");
        if (!home || !home[0]) return;
        std::string p = std::string(home) + "/Library/Caches";
        ::mkdir(p.c_str(), 0755);
        p += "/MGL";
        ::mkdir(p.c_str(), 0755);
        p += "/shaders_air";
        if (::mkdir(p.c_str(), 0755) == 0 || errno == EEXIST) {
            dir = p;
        }
    }

    std::string pathForKey(const AirDiskCacheKey &k) const {
        if (dir.empty()) return {};
        char name[64];
        std::snprintf(name, sizeof(name), "/%016llx_%016llx.mglair",
                      static_cast<unsigned long long>(k.hi),
                      static_cast<unsigned long long>(k.lo));
        return dir + name;
    }

    bool lookup(const AirDiskCacheKey &k,
                unsigned char **out_bytes,
                size_t *out_size,
                bool *out_noop,
                bool *out_point_size_params) {
        std::string file_path;
        {
            std::lock_guard<std::mutex> lk(mutex);
            auto it = mem.find(k);
            if (it != mem.end()) {
                lru.splice(lru.begin(), lru, it->second.lru_it);
                const size_t n = it->second.bytes.size();
                auto *copy = static_cast<unsigned char *>(std::malloc(n));
                if (!copy) return false;
                std::memcpy(copy, it->second.bytes.data(), n);
                *out_bytes = copy;
                *out_size = n;
                if (out_noop) *out_noop = it->second.noop_fragment;
                if (out_point_size_params)
                    *out_point_size_params = it->second.uses_point_size_params;
                return true;
            }
            ensureDirLocked();
            file_path = pathForKey(k);
        }
        if (file_path.empty()) return false;

        FILE *f = std::fopen(file_path.c_str(), "rb");
        if (!f) return false;
        AirDiskCacheHeader hdr{};
        bool ok = (std::fread(&hdr, sizeof(hdr), 1u, f) == 1u) &&
                  hdr.magic == kAirDiskCacheMagic &&
                  hdr.epoch == MGL_AIR_CODEGEN_EPOCH &&
                  hdr.key_hi == k.hi &&
                  hdr.key_lo == k.lo &&
                  hdr.payload_size > 0u &&
                  hdr.payload_size <= (32u * 1024u * 1024u);
        std::vector<uint8_t> buf;
        if (ok) {
            buf.resize(hdr.payload_size);
            ok = (std::fread(buf.data(), 1u, hdr.payload_size, f) == hdr.payload_size);
        }
        std::fclose(f);
        if (!ok) {
            ::unlink(file_path.c_str());
            return false;
        }
        auto *copy = static_cast<unsigned char *>(std::malloc(buf.size()));
        if (!copy) return false;
        std::memcpy(copy, buf.data(), buf.size());
        *out_bytes = copy;
        *out_size = buf.size();
        const bool noop = (hdr.noop_fragment != 0u);
        const bool ps_params = (hdr.uses_point_size_params != 0u);
        if (out_noop) *out_noop = noop;
        if (out_point_size_params) *out_point_size_params = ps_params;

        storeMem(k, std::move(buf), noop, ps_params);
        return true;
    }

    void storeMem(const AirDiskCacheKey &k, std::vector<uint8_t> &&buf,
                  bool noop, bool ps_params) {
        std::lock_guard<std::mutex> lk(mutex);
        auto it = mem.find(k);
        if (it != mem.end()) {
            lru.splice(lru.begin(), lru, it->second.lru_it);
            return;
        }
        lru.push_front(k);
        mem.emplace(k, MemEntry{std::move(buf), noop, ps_params, lru.begin()});
        while (mem.size() > kMaxMemEntries && !lru.empty()) {
            AirDiskCacheKey victim = lru.back();
            lru.pop_back();
            mem.erase(victim);
        }
    }

    void store(const AirDiskCacheKey &k,
               const unsigned char *bytes,
               size_t size,
               bool noop,
               bool ps_params) {
        if (!bytes || size == 0u || size > (32u * 1024u * 1024u)) return;
        std::vector<uint8_t> copy(bytes, bytes + size);
        std::string file_path;
        {
            std::lock_guard<std::mutex> lk(mutex);
            ensureDirLocked();
            file_path = pathForKey(k);
        }
        storeMem(k, std::move(copy), noop, ps_params);
        if (file_path.empty()) return;

        AirDiskCacheHeader hdr{};
        hdr.magic = kAirDiskCacheMagic;
        hdr.epoch = MGL_AIR_CODEGEN_EPOCH;
        hdr.noop_fragment = noop ? 1u : 0u;
        hdr.uses_point_size_params = ps_params ? 1u : 0u;
        hdr.payload_size = static_cast<uint32_t>(size);
        hdr.key_hi = k.hi;
        hdr.key_lo = k.lo;

        char tmp_suffix[48];
        std::snprintf(tmp_suffix, sizeof(tmp_suffix), ".tmp.%u",
                      static_cast<unsigned>(::getpid()));
        const std::string tmp_path = file_path + tmp_suffix;
        FILE *f = std::fopen(tmp_path.c_str(), "wb");
        if (!f) return;
        const bool wrote =
            (std::fwrite(&hdr, sizeof(hdr), 1u, f) == 1u) &&
            (std::fwrite(bytes, 1u, size, f) == size) &&
            (std::fflush(f) == 0);
        std::fclose(f);
        if (wrote) {
            if (::rename(tmp_path.c_str(), file_path.c_str()) != 0) {
                ::unlink(tmp_path.c_str());
            }
        } else {
            ::unlink(tmp_path.c_str());
        }
    }
};

AirMetallibCache &airMetallibCache() {
    static AirMetallibCache *inst = new AirMetallibCache();
    return *inst;
}

}  // namespace

static int compileGLSLEntry(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    uint32_t flags, const MGLShaderResourceList *iface_location_peers,
    const MGLFragDataBinding *frag_data_bindings, uint32_t frag_data_binding_count,
    char *err_buf, size_t err_cap, MGLTranslationUnit **tu_out,
    uint32_t sparse_residency_buffer_index,
    const MGLLogicOpVariant *logic_op) {
    bool has_gs = (flags & MGL_AIR_COMPILE_HAS_GEOMETRY_SHADER) != 0;
    bool direct_primitive_id =
        (flags & MGL_AIR_COMPILE_DIRECT_PRIMITIVE_ID) != 0;
    bool force_tes_compute =
        (flags & MGL_AIR_COMPILE_FORCE_TES_COMPUTE) != 0;
    if (tu_out)
        *tu_out = nullptr;
    if (!src || !metallib_out || !size_out) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "bad args");
        return -1;
    }
    MGLFrontendSession sess;
    mglFrontendSessionInit(&sess);
    sess.allow_matching_redecl =
        (flags & MGL_AIR_COMPILE_STAGE_LINK_MERGE) != 0;
    /* AUDIT-021: every early return after Init must Destroy. */
    if (mglFrontendSessionBuild(&sess, src, stage, err_buf, err_cap) != 0) {
        mglFrontendSessionDestroy(&sess);
        return -1;
    }

    uint32_t tessPatchVertices = 0u;
    MGLAIRStageInfo filled = {};
    if (stage_info) {
        tessPatchVertices = stage_info->tess_patch_vertices;
        if (fillStageInfo(sess.tu, &sess.mod, stage, sess.src, stage_info) != 0) {
            mglAirSetErr(err_buf, err_cap,
                         "subroutine tables exceed the MGL reflection capacity "
                         "(max %d types / %d implementations per type / %d uniform "
                         "locations)",
                         MGL_AIR_MAX_SUBROUTINE_TYPES, MGL_AIR_MAX_SUBROUTINE_IMPLS,
                         MGL_AIR_MAX_SUBROUTINE_UNIFORMS);
            mglFrontendSessionDestroy(&sess);
            return -1;
        }
        stage_info->tess_patch_vertices = tessPatchVertices;
        filled = *stage_info;
    } else if (stage == MGL_STAGE_TESS_EVALUATION) {
        if (fillStageInfo(sess.tu, &sess.mod, stage, sess.src, &filled) != 0) {
            mglAirSetErr(err_buf, err_cap,
                         "subroutine tables exceed the MGL reflection capacity");
            mglFrontendSessionDestroy(&sess);
            return -1;
        }
    }
    /* gl_TessLevel* in TES is the exact TCS / PatchParameterfv value
     * (GL 4.6 §11.2.3). Metal post-tessellation only sees half factors. */
    if (stage == MGL_STAGE_TESS_EVALUATION && filled.uses_tess_level)
        force_tes_compute = true;

    if (lists) {
        int reflect_rc = mglAirReflectModuleEx(
            &sess.mod, stage, attrib_names,
            frag_data_bindings, frag_data_binding_count,
            lists, err_buf, err_cap);
        if (reflect_rc != 0) {
            mglFrontendSessionDestroy(&sess);
            if (err_buf && err_cap && err_buf[0] == '\0') {
                snprintf(err_buf, err_cap, "reflection failed");
            }
            return -1;
        }
    }

    CaptureKind capture = CaptureKind::None;
    if (flags & MGL_AIR_COMPILE_CULL_CAPTURE)
        capture = CaptureKind::CullDistance;
    else if (flags & MGL_AIR_COMPILE_TESS_CAPTURE)
        capture = CaptureKind::Tess;
    else if (flags & MGL_AIR_COMPILE_VS_CAPTURE)
        capture = CaptureKind::VsXfb;
    const bool tes_vertex_render =
        (flags & MGL_AIR_COMPILE_TES_VERTEX) != 0;
    const bool clip_depth_zero_to_one =
        (flags & MGL_AIR_COMPILE_CLIP_DEPTH_ZERO_TO_ONE) != 0;

    CompileOptions opt;
    opt.stage = stage;
    opt.capture = capture;
    opt.has_gs = has_gs;
    opt.direct_primitive_id = direct_primitive_id;
    opt.force_tes_compute = force_tes_compute;
    opt.tes_vertex_render = tes_vertex_render;
    opt.clip_depth_zero_to_one = clip_depth_zero_to_one;
    opt.attrib_names = attrib_names;
    opt.tessPatchVertices = tessPatchVertices;
    opt.sparseResidencyBufferIndex = sparse_residency_buffer_index;
    opt.iface_location_peers = iface_location_peers;
    opt.session_in = &sess;
    opt.fs_clip_emulate = (flags & MGL_AIR_COMPILE_FS_CLIP_INTERP) != 0;
    opt.software_sampler_reduction =
        (flags & MGL_AIR_COMPILE_SOFTWARE_SAMPLER_REDUCTION) != 0;
    opt.lod_bias = (flags & MGL_AIR_COMPILE_LOD_BIAS) != 0;
    opt.no_frag_depth = (flags & MGL_AIR_COMPILE_NO_FRAG_DEPTH) != 0;
    opt.alpha_to_coverage = (flags & MGL_AIR_COMPILE_ALPHA_TO_COVERAGE) != 0;
    opt.emit_point_size = (flags & MGL_AIR_COMPILE_POINT_SIZE) != 0;
    opt.fp16_color_out = (flags & MGL_AIR_COMPILE_FP16_COLOR_OUT) != 0;
    opt.frag_data_bindings = frag_data_bindings;
    opt.frag_data_binding_count = frag_data_binding_count;
    opt.advanced_blend_equation =
        (flags & MGL_AIR_COMPILE_ADVANCED_BLEND)
            ? (int)((flags & MGL_AIR_COMPILE_ADVANCED_BLEND_MASK) >>
                    MGL_AIR_COMPILE_ADVANCED_BLEND_SHIFT)
            : -1;

    opt.logic_op = logic_op;
    bool noop_fragment = false;
    bool uses_point_size_params = false;
    opt.out_noop_fragment = &noop_fragment;
    opt.out_uses_point_size_params = &uses_point_size_params;

    int rc = -1;
    const bool use_cache = airShaderCacheEnabled() && sess.src != nullptr;
    AirDiskCacheKey cache_key{};
    if (use_cache) {
        cache_key = computeAirCacheKey(sess.src, opt, flags);
        if (airMetallibCache().lookup(cache_key, metallib_out, size_out,
                                      &noop_fragment, &uses_point_size_params)) {
            rc = 0;
        }
    }
    if (rc != 0) {
        rc = compileGLSLImpl(sess.src, opt, metallib_out, size_out, err_buf,
                             err_cap);
        if (rc == 0 && use_cache && *metallib_out && *size_out > 0u) {
            airMetallibCache().store(cache_key, *metallib_out, *size_out,
                                     noop_fragment, uses_point_size_params);
        }
    }
    if (rc == 0 && stage_info) {
        stage_info->sparse_residency_buffer_index =
            stage_info->needs_sparse_residency
                ? sparse_residency_buffer_index
                : 0u;
        stage_info->is_noop_fragment = noop_fragment ? 1u : 0u;
        stage_info->uses_point_size_params = uses_point_size_params ? 1u : 0u;
    }
    if (rc == 0 && tu_out)
        *tu_out = mglFrontendSessionStealTU(&sess);
    else if (tu_out)
        *tu_out = nullptr;
    mglFrontendSessionDestroy(&sess);
    return rc;
}

extern "C" int mglAirCompileGLSLWithReflectInfoBindings(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    uint32_t flags, const MGLShaderResourceList *iface_location_peers,
    const MGLFragDataBinding *frag_data_bindings, uint32_t frag_data_binding_count,
    char *err_buf, size_t err_cap, MGLTranslationUnit **tu_out,
    uint32_t sparse_residency_buffer_index) {
    return compileGLSLEntry(src, stage, attrib_names, metallib_out, size_out,
                            lists, stage_info, flags, iface_location_peers,
                            frag_data_bindings, frag_data_binding_count,
                            err_buf, err_cap, tu_out,
                            sparse_residency_buffer_index, nullptr);
}

extern "C" int mglAirCompileGLSLWithReflectInfoEx(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    uint32_t flags, const MGLShaderResourceList *iface_location_peers,
    char *err_buf, size_t err_cap, MGLTranslationUnit **tu_out,
    uint32_t sparse_residency_buffer_index) {
    return compileGLSLEntry(src, stage, attrib_names, metallib_out, size_out,
                            lists, stage_info, flags, iface_location_peers,
                            nullptr, 0u, err_buf, err_cap, tu_out,
                            sparse_residency_buffer_index, nullptr);
}

extern "C" int mglAirCompileGLSLLogicOpVariantBindings(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out, uint32_t flags,
    const MGLShaderResourceList *iface_location_peers,
    const MGLFragDataBinding *frag_data_bindings, uint32_t frag_data_binding_count,
    const MGLLogicOpVariant *variant, char *err_buf, size_t err_cap,
    uint32_t sparse_residency_buffer_index) {
    return compileGLSLEntry(src, MGL_STAGE_FRAGMENT, attrib_names,
                            metallib_out, size_out, nullptr, nullptr, flags,
                            iface_location_peers,
                            frag_data_bindings, frag_data_binding_count,
                            err_buf, err_cap, nullptr,
                            sparse_residency_buffer_index, variant);
}

extern "C" int mglAirCompileGLSLLogicOpVariant(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out, uint32_t flags,
    const MGLShaderResourceList *iface_location_peers,
    const MGLLogicOpVariant *variant, char *err_buf, size_t err_cap,
    uint32_t sparse_residency_buffer_index) {
    return compileGLSLEntry(src, MGL_STAGE_FRAGMENT, attrib_names,
                            metallib_out, size_out, nullptr, nullptr, flags,
                            iface_location_peers, nullptr, 0u,
                            err_buf, err_cap, nullptr,
                            sparse_residency_buffer_index, variant);
}

extern "C" int mglAirCompileGLSLWithReflectInfo(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    char *err_buf, size_t err_cap) {
    return mglAirCompileGLSLWithReflectInfoEx(
        src, stage, attrib_names, metallib_out, size_out, lists,
        stage_info, 0u, /*iface_location_peers=*/nullptr, err_buf, err_cap,
        /*tu_out=*/nullptr, kMGLSparseResidencyDefaultBufferIndex);
}

extern "C" int mglAirCompileGLSLWithReflect(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], char *err_buf,
    size_t err_cap) {
    return mglAirCompileGLSLWithReflectInfo(
        src, stage, attrib_names, metallib_out, size_out, lists, nullptr,
        err_buf, err_cap);
}

extern "C" void mglShaderFree(void *bytes) {
    free(bytes);
}

/* The LLVM IR text of a metallib this backend produced, or null when the
 * bitcode cannot be read back.  The bytes are an MTLB container; the
 * bitcode blob length is taken from the header (not "scan to EOF"), because
 * WriteBitcodeToFile may leave wrapper padding after the module that makes
 * a naive BC-magic..EOF slice look malformed.  Free with mglShaderFree. */
extern "C" char *mglAirMetallibToIRText(const unsigned char *bytes,
                                        size_t size) {
    /* AUDIT-025: only accept self-shaped MTLB containers within a hard
     * size cap — do not hand arbitrary blobs to LLVM's bitcode parser. */
    enum { kMglMaxMetallibDumpBytes = 64u * 1024u * 1024u };
    enum { kMtlbHeaderSize = 88u };
    static const unsigned char mtlib[4] = {'M', 'T', 'L', 'B'};
    if (!bytes || size < kMtlbHeaderSize ||
        size > (size_t)kMglMaxMetallibDumpBytes)
        return nullptr;
    if (memcmp(bytes, mtlib, sizeof(mtlib)) != 0) return nullptr;
    uint64_t bcOffset = 0, bitcodeTotal = 0;
    memcpy(&bcOffset, bytes + 72, sizeof(bcOffset));
    memcpy(&bitcodeTotal, bytes + 80, sizeof(bitcodeTotal));
    if (bcOffset > size || bitcodeTotal > size - bcOffset ||
        bitcodeTotal < 4u)
        return nullptr;
    llvm::LLVMContext ctx;
    std::unique_ptr<llvm::MemoryBuffer> buf = llvm::MemoryBuffer::getMemBuffer(
        llvm::StringRef(reinterpret_cast<const char *>(bytes) + bcOffset,
                        (size_t)bitcodeTotal),
        "metallib", false);
    llvm::Expected<std::unique_ptr<llvm::Module>> mod =
        llvm::parseBitcodeFile(buf->getMemBufferRef(), ctx);
    if (!mod) {
        llvm::consumeError(mod.takeError());
        return nullptr;
    }
    std::string text;
    llvm::raw_string_ostream os(text);
    (*mod)->print(os, nullptr);
    os.flush();
    char *out = static_cast<char *>(malloc(text.size() + 1));
    if (!out) return nullptr;
    memcpy(out, text.c_str(), text.size() + 1);
    return out;
}

/* Sema both stages; `varying_link` compares the outputs of `a` with the
 * inputs of `b` (only valid when `a` feeds `b` directly), `uniform_link`
 * checks same-named uniforms (VS/FS). */
static int airStagePairInterfaceCheck(const MGLTranslationUnit *atu, int astage,
                                      const MGLTranslationUnit *btu, int bstage,
                                      bool varying_link, bool uniform_link,
                                      char *err_buf, size_t err_cap) {
    if (!atu || !btu) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "parse failed");
        return -1;
    }
    MGLIRModule a, b;
    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    MGLSemaError *ae = nullptr, *be = nullptr;
    uint32_t ac = 0, bc = 0;
    int ahard = mglGLSLSemanticCheck(atu, astage, &a, &ae, &ac);
    int bhard = mglGLSLSemanticCheck(btu, bstage, &b, &be, &bc);
    int rc = 0;
    if (ahard || bhard) {
        if (err_buf && err_cap) {
            const char *msg = (ahard && ae && ac)
                ? ae[0].message : (be && bc) ? be[0].message
                                             : "semantic check failed";
            snprintf(err_buf, err_cap, "%s", msg);
        }
        rc = -1;
    } else {
        MGLSemaError *le = nullptr;
        uint32_t lec = 0;
        if (!varying_link && astage == MGL_STAGE_VERTEX) {
            /* GS / tessellation capture keys VS outputs by location only. */
            for (uint32_t i = 0; i < a.symbol_count && rc == 0; i++) {
                const MGLIRSymbol *sym = a.symbols[i];
                if (sym && (sym->qualifiers & MGL_AST_Q_OUT) &&
                    sym->component != 0u) {
                    if (err_buf && err_cap)
                        snprintf(err_buf, err_cap,
                                 "layout(component) on vertex output '%s' is "
                                 "not supported with geometry or "
                                 "tessellation shaders",
                                 sym->name ? sym->name : "");
                    rc = -1;
                }
            }
        }
        if (rc == 0 && varying_link &&
            mglGLSLInterfaceCheck(
                &a, &b,
                (astage == MGL_STAGE_TESS_CONTROL &&
                 bstage == MGL_STAGE_TESS_EVALUATION),
                &le, &lec)) {
            if (err_buf && err_cap && le && lec)
                snprintf(err_buf, err_cap, "%s", le[0].message);
            rc = -1;
        }
        mglGLSLSemanticCheckDestroy(le, lec);
        if (rc == 0 && uniform_link) {
            le = nullptr;
            lec = 0;
            if (mglGLSLUniformLinkCheck(&a, &b, &le, &lec)) {
                if (err_buf && err_cap && le && lec)
                    snprintf(err_buf, err_cap, "%s", le[0].message);
                rc = -1;
            }
            mglGLSLSemanticCheckDestroy(le, lec);
        }
    }
    mglGLSLSemanticCheckDestroy(ae, ac);
    mglGLSLSemanticCheckDestroy(be, bc);
    mglIRModuleDestroy(&a);
    mglIRModuleDestroy(&b);
    return rc;
}

static int airSourcePairInterfaceCheck(const char *asrc, int astage,
                                       const char *bsrc, int bstage,
                                       bool varying_link, bool uniform_link,
                                       char *err_buf, size_t err_cap) {
    if (!asrc || !bsrc) return -1;
    std::unique_ptr<char[]> alegacy(airPrepareLegacySource(asrc, astage));
    std::unique_ptr<char[]> blegacy(airPrepareLegacySource(bsrc, bstage));
    const char *ae = alegacy ? alegacy.get() : asrc;
    const char *be = blegacy ? blegacy.get() : bsrc;
    MGLTranslationUnit *atu = mglGLSLParse(ae, strlen(ae));
    MGLTranslationUnit *btu = mglGLSLParse(be, strlen(be));
    int rc = airStagePairInterfaceCheck(atu, astage, btu, bstage,
                                        varying_link, uniform_link, err_buf,
                                        err_cap);
    mglGLSLTranslationUnitDestroy(atu);
    mglGLSLTranslationUnitDestroy(btu);
    return rc;
}

extern "C" int mglShaderInterfaceCheck(const char *vs_src, const char *fs_src,
                                       int adjacent, char *err_buf,
                                       size_t err_cap) {
    return airSourcePairInterfaceCheck(vs_src, MGL_STAGE_VERTEX, fs_src,
                                       MGL_STAGE_FRAGMENT, adjacent != 0, true,
                                       err_buf, err_cap);
}

extern "C" int mglShaderTessInterfaceCheck(const char *tcs_src,
                                           const char *tes_src,
                                           char *err_buf, size_t err_cap) {
    return airSourcePairInterfaceCheck(tcs_src, MGL_STAGE_TESS_CONTROL,
                                       tes_src, MGL_STAGE_TESS_EVALUATION,
                                       true, false, err_buf, err_cap);
}

extern "C" int mglShaderInterfaceCheckTU(const MGLTranslationUnit *vs_tu,
                                         const MGLTranslationUnit *fs_tu,
                                         int adjacent, char *err_buf,
                                         size_t err_cap) {
    return airStagePairInterfaceCheck(vs_tu, MGL_STAGE_VERTEX, fs_tu,
                                      MGL_STAGE_FRAGMENT, adjacent != 0, true,
                                      err_buf, err_cap);
}

extern "C" int mglShaderTessInterfaceCheckTU(const MGLTranslationUnit *tcs_tu,
                                             const MGLTranslationUnit *tes_tu,
                                             char *err_buf, size_t err_cap) {
    return airStagePairInterfaceCheck(tcs_tu, MGL_STAGE_TESS_CONTROL, tes_tu,
                                      MGL_STAGE_TESS_EVALUATION, true, false,
                                      err_buf, err_cap);
}
