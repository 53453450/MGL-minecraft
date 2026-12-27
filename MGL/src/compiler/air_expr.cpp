/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Phase 6.1 split of mgl_air_backend.cpp:
 * Expression codegen (emitExpr), exprIRType, dynamic indexing/swizzling,
 * array switch selection, and matrix builtin/binop facades.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "mgl_glsl_ast.h"
#include "mgl_ir.h"
#include "mgl_shader_abi.h"
#include "glm_limits.h"
#include "mgl_env_flags.h"
#include "mgl_air_codegen.h"
#include "mgl_air_backend_internal.h"

namespace mgl::air {

const MGLIRType *exprIRType(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals) {
    if (!e) return nullptr;
    switch (e->kind) {
    case MGL_EXPR_VAR_REF: {
        const char *n = e->u.var_ref.name;
        if (!n) return nullptr;
        /* Locals/params shadow anonymous-block uniforms of the same name
         * (CTS uniform_block.random: compare_vec2(a,b) vs BlockB { sA a; }). */
        if (locals.count(n)) {
            auto it = cg.localIRTypes.find(n);
            if (it != cg.localIRTypes.end())
                return it->second;
            return nullptr;
        }
        auto it = cg.localIRTypes.find(n);
        if (it != cg.localIRTypes.end())
            return it->second;
        const MGLIRSymbol *s = findSymbol(mod, n);
        return s ? s->type : nullptr;
    }
    case MGL_EXPR_MEMBER: {
        const MGLIRType *ot =
            exprIRType(cg, e->u.member.object, mod, locals);
        if (!ot) return nullptr;
        while (ot->kind == MGLIR_TYPE_ARRAY && ot->elem_type)
            ot = ot->elem_type;
        if (ot->kind != MGLIR_TYPE_STRUCT) return nullptr;
        for (uint32_t i = 0; i < ot->member_count; i++) {
            if (ot->member_names[i] &&
                strcmp(ot->member_names[i], e->u.member.field) == 0)
                return ot->members[i];
        }
        return nullptr;
    }
    case MGL_EXPR_INDEX: {
        const MGLIRType *ot =
            exprIRType(cg, e->u.index.object, mod, locals);
        if (!ot) return nullptr;
        if (ot->kind == MGLIR_TYPE_ARRAY)
            return ot->elem_type;
        return nullptr;
    }
    case MGL_EXPR_CALL: {
        auto it = cg.structTypes.find(e->u.call.name);
        if (it != cg.structTypes.end())
            /* Array-of-struct constructors register the array type on the
             * declaring local; the call itself yields the element struct. */
            return it->second;
        bool isImg = false;
        MGLIRTexKind tk = MGLIR_TEX_2D;
        MGLIRScalar ts = MGLIR_SCALAR_FLOAT;
        int td = 0;
        if (cg.resources.bindlessHeapPtr &&
            parseBindlessOpaqueCtor(e->u.call.name, &isImg, &tk, &ts, &td)) {
            MGLIRType *ot = isImg ? mglIRTypeImage(tk, ts, 0)
                                  : mglIRTypeSampler(tk, ts, td);
            if (ot && cg.ownedIRTypes)
                cg.ownedIRTypes->push_back(ot);
            return ot;
        }
        if (mod && e->u.call.name) {
            const MGLIRSymbol *chosen = nullptr;
            int best_max = 0, best_sum = 0, best_exact = -1;
            std::vector<MType> argt(e->u.call.arg_count);
            std::vector<const MGLIRType *> argIR(e->u.call.arg_count);
            for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                argt[i] = exprType(cg, e->u.call.args[i], mod, locals);
                argIR[i] = exprIRType(cg, e->u.call.args[i], mod, locals);
            }
            for (uint32_t si = 0; si < mod->symbol_count; si++) {
                const MGLIRSymbol *fs = mod->symbols[si];
                if (!fs || !fs->is_function || !fs->name ||
                    strcmp(fs->name, e->u.call.name) != 0 ||
                    fs->param_count != e->u.call.arg_count)
                    continue;
                int maxr = 0, sum = 0, exact = 0, ok = 1;
                for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                    int r = mtypeConvRank(
                        argt[i], argIR[i],
                        fs->param_types ? fs->param_types[i] : nullptr);
                    if (r < 0) { ok = 0; break; }
                    if (r == 0) exact++;
                    sum += r;
                    if (r > maxr) maxr = r;
                }
                if (!ok) continue;
                int better = !chosen || maxr < best_max ||
                             (maxr == best_max && sum < best_sum) ||
                             (maxr == best_max && sum == best_sum &&
                              exact > best_exact);
                if (better) {
                    chosen = fs;
                    best_max = maxr;
                    best_sum = sum;
                    best_exact = exact;
                }
            }
            if (chosen && chosen->return_type &&
                (chosen->return_type->kind == MGLIR_TYPE_STRUCT ||
                 chosen->return_type->kind == MGLIR_TYPE_ARRAY ||
                 chosen->return_type->kind == MGLIR_TYPE_SAMPLER ||
                 chosen->return_type->kind == MGLIR_TYPE_IMAGE))
                return chosen->return_type;
        }
        return nullptr;
    }
    default:
        return nullptr;
    }
}



/* Texture projection/LOD/layer helpers live in air_intrinsics.cpp (Phase 6.1). */


/* addTexelOffset lives in air_resources.cpp (Phase 6.1). */



/* ---- matrix builtins (C1f) ----------------------------------------- */
/* Bodies in mgl_air_matrix.cpp; thin AirMatrixDeps facade. */

llvm::Value *emitMatrixBuiltin(Codegen &cg, const MGLExpr *e,
                                      const char *name, const MGLIRModule *mod,
                                      const std::map<std::string, MType> &locals)
{
    static const mgl::air::AirMatrixDeps deps = {
        emitExpr,
        dotProduct,
        scalarizeBoolCompare,
        exprType,
    };
    return mgl::air::emitMatrixBuiltin(cg, e, name, mod, locals, deps);
}

llvm::Value *emitMatrixBinOp(Codegen &cg, uint32_t op, llvm::Value *l,
                             llvm::Value *r)
{
    static const mgl::air::AirMatrixDeps deps = {
        emitExpr,
        dotProduct,
        scalarizeBoolCompare,
        exprType,
    };
    return mgl::air::emitMatrixBinOp(cg, op, l, r, deps);
}



/* Builtin families carved out of emitExpr's MGL_EXPR_CALL case.  Each returns
 * true when the call name was one of its own; *out then holds the emitted
 * value, or stays null if the call was rejected (cg.err is set).  A false
 * return means "not ours" and the caller keeps dispatching.
 *
 * The value returns inside these helpers read `return (*out = x, true);` on
 * purpose: the original code had unbraced `if (c) return x;` bodies, and
 * splitting that into two statements would lift `return true` out of the
 * `if`.  Keep the comma form. */
/* Call-family helpers live in air_calls.cpp (Phase 6.1). */

/* Select one element from a compile-time array of values by dynamic index.
 * Switch+phi avoids deep select chains that crash Metal when large sampler
 * arrays are indexed inside loops. */
llvm::Value *selectArrayElement(Codegen &cg, llvm::Value *index,
                                       const std::vector<llvm::Value *> &values) {
    if (values.empty()) return nullptr;
    if (values.size() == 1) return values[0];
    llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
    llvm::BasicBlock *defaultBB =
        llvm::BasicBlock::Create(*cg.ctx, "arr.def", fn);
    llvm::BasicBlock *mergeBB =
        llvm::BasicBlock::Create(*cg.ctx, "arr.merge", fn);
    llvm::SwitchInst *sw = cg.b->CreateSwitch(
        index, defaultBB, (unsigned)values.size());
    std::vector<llvm::BasicBlock *> caseBBs(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        caseBBs[i] = llvm::BasicBlock::Create(*cg.ctx, "arr.case", fn);
        sw->addCase(cg.b->getInt32((uint32_t)i), caseBBs[i]);
    }
    cg.b->SetInsertPoint(defaultBB);
    cg.b->CreateBr(mergeBB);
    llvm::PHINode *phi = llvm::PHINode::Create(
        values[0]->getType(), (unsigned)(values.size() + 1), "arr.phi",
        mergeBB);
    phi->addIncoming(values.back(), defaultBB);
    for (size_t i = 0; i < values.size(); ++i) {
        cg.b->SetInsertPoint(caseBBs[i]);
        cg.b->CreateBr(mergeBB);
        phi->addIncoming(values[i], caseBBs[i]);
    }
    cg.b->SetInsertPoint(mergeBB);
    return phi;
}

/* image helpers live in air_resources.cpp (Phase 6.1). */


/* Sample from a sampler array by index without phi-selecting texture or
 * sampler pointers (Metal's compiler crashes on those inside loops).
 * One switch case performs exactly one sample; each texel component then
 * merges through its own scalar phi, so AIR sample aggregates are never
 * phi operands while every component of the result is populated. */
llvm::Value *sampleArrayElementBySwitch(
    Codegen &cg, llvm::Value *index,
    const std::vector<llvm::Value *> &texValues,
    const std::vector<llvm::Value *> &smpValues, llvm::Type *resultVecTy,
    const std::function<llvm::Value *(llvm::Value *, llvm::Value *)>
        &emitSample) {
    if (texValues.empty()) return nullptr;
    size_t n = texValues.size();
    if (n == 1)
        return emitSample(texValues[0],
                          smpValues.empty() ? nullptr : smpValues[0]);
    auto *vecTy = llvm::cast<llvm::FixedVectorType>(resultVecTy);
    llvm::Type *laneTy = vecTy->getElementType();
    const unsigned lanes = vecTy->getNumElements();
    llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
    llvm::BasicBlock *mergeBB =
        llvm::BasicBlock::Create(*cg.ctx, "samp.merge", fn);
    llvm::BasicBlock *defBB =
        llvm::BasicBlock::Create(*cg.ctx, "samp.def", fn);
    std::vector<llvm::PHINode *> lanePhis(lanes);
    for (unsigned c = 0; c < lanes; ++c) {
        lanePhis[c] = llvm::PHINode::Create(
            laneTy, (unsigned)(n + 1), "samp.lane", mergeBB);
    }
    std::vector<llvm::BasicBlock *> caseBBs(n);
    for (size_t i = 0; i < n; ++i)
        caseBBs[i] = llvm::BasicBlock::Create(*cg.ctx, "samp.case", fn);
    llvm::SwitchInst *sw =
        cg.b->CreateSwitch(index, defBB, (unsigned)n);
    for (size_t i = 0; i < n; ++i)
        sw->addCase(cg.b->getInt32((uint32_t)i), caseBBs[i]);
    auto fillLanes = [&](llvm::Value *val, llvm::BasicBlock *fromBB) {
        for (unsigned c = 0; c < lanes; ++c) {
            lanePhis[c]->addIncoming(
                cg.b->CreateExtractElement(val, (uint64_t)c), fromBB);
        }
    };
    for (size_t i = 0; i < n; ++i) {
        cg.b->SetInsertPoint(caseBBs[i]);
        llvm::Value *val = emitSample(
            texValues[i], smpValues.empty() ? nullptr : smpValues[i]);
        /* emitSample may split the block (e.g. sampler-reduction early-out).
         * PHI predecessors and the break must use the insert block after it. */
        llvm::BasicBlock *fromBB = cg.b->GetInsertBlock();
        fillLanes(val, fromBB);
        if (!fromBB->getTerminator())
            cg.b->CreateBr(mergeBB);
    }
    cg.b->SetInsertPoint(defBB);
    llvm::Value *defVal = emitSample(
        texValues.back(),
        smpValues.empty() ? nullptr : smpValues.back());
    llvm::BasicBlock *defFromBB = cg.b->GetInsertBlock();
    fillLanes(defVal, defFromBB);
    if (!defFromBB->getTerminator())
        cg.b->CreateBr(mergeBB);
    cg.b->SetInsertPoint(mergeBB);
    llvm::Value *out = llvm::UndefValue::get(vecTy);
    for (unsigned c = 0; c < lanes; ++c)
        out = cg.b->CreateInsertElement(out, lanePhis[c], (uint64_t)c);
    return out;
}

/* storeArrayElementBySwitch lives in air_resources.cpp (Phase 6.1). */


/* Dynamic read of obj[idx]: matrix -> column (select chain over the
 * columns, since extractvalue needs a constant index), vector ->
 * component.  `idx` must be an integer value. */
llvm::Value *emitIndexValue(Codegen &cg, llvm::Value *obj,
                                   const MType &bt, llvm::Value *idx) {
    /* Arrays-of-matrices: arr takes precedence (same as llvmType). */
    if (bt.isArray() || (!bt.isMatrix() && obj->getType()->isArrayTy())) {
        auto *arr = llvm::dyn_cast<llvm::ArrayType>(obj->getType());
        if (!arr) return nullptr;
        uint32_t C = (uint32_t)arr->getNumElements();
        llvm::Value *res = nullptr;
        for (uint32_t i = 0; i < C; i++) {
            llvm::Value *el = cg.b->CreateExtractValue(obj, i);
            llvm::Value *eq = cg.b->CreateICmpEQ(
                idx, llvm::ConstantInt::get(idx->getType(), i));
            res = res ? cg.b->CreateSelect(eq, el, res) : el;
        }
        return res;
    }
    if (bt.isMatrix()) {
        auto *arr = llvm::dyn_cast<llvm::ArrayType>(obj->getType());
        if (!arr) return nullptr;
        uint32_t C = (uint32_t)arr->getNumElements();
        llvm::Value *res = nullptr;
        for (uint32_t i = 0; i < C; i++) {
            llvm::Value *col = cg.b->CreateExtractValue(obj, i);
            llvm::Value *eq = cg.b->CreateICmpEQ(
                idx, llvm::ConstantInt::get(idx->getType(), i));
            res = res ? cg.b->CreateSelect(eq, col, res) : col;
        }
        return res;
    }
    if (obj->getType()->isVectorTy())
        return cg.b->CreateExtractElement(obj, idx);
    return nullptr;
}

/* Dynamic write of obj[idx] = val; returns the updated aggregate. */
static llvm::Value *insertIndexValue(Codegen &cg, llvm::Value *obj,
                                     const MType &bt, llvm::Value *idx,
                                     llvm::Value *val) {
    /* Dynamic element writes still follow the aggregate's element type:
     * `float a[N]; a[i] = 1` must not create an i32/float select.  A double
     * vector or matrix slot is a float carrier (llvmType), so the value is
     * converted to float rather than expanded to i64 payload bits. */
    llvm::Type *slotTy = nullptr;
    if (auto *at = llvm::dyn_cast<llvm::ArrayType>(obj->getType()))
        slotTy = at->getElementType();
    else if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(obj->getType()))
        slotTy = vt->getElementType();
    MGLIRScalar want = bt.scalar;
    if (want == MGLIR_SCALAR_DOUBLE && slotTy && slotTy->isFPOrFPVectorTy())
        want = MGLIR_SCALAR_FLOAT;
    if (!slotTy || val->getType() != slotTy)
        val = coerceScalar(cg, val, want);
    /* Arrays-of-matrices: arr takes precedence (same as llvmType). */
    if (bt.isArray() || (!bt.isMatrix() && obj->getType()->isArrayTy())) {
        auto *arr = llvm::dyn_cast<llvm::ArrayType>(obj->getType());
        if (!arr) return nullptr;
        uint32_t n = (uint32_t)arr->getNumElements();
        llvm::Value *out = llvm::UndefValue::get(obj->getType());
        for (uint32_t i = 0; i < n; i++) {
            llvm::Value *el = cg.b->CreateExtractValue(obj, i);
            llvm::Value *eq = cg.b->CreateICmpEQ(
                idx, llvm::ConstantInt::get(idx->getType(), i));
            llvm::Value *ne = cg.b->CreateSelect(eq, val, el);
            out = cg.b->CreateInsertValue(out, ne, i);
        }
        return out;
    }
    if (bt.isMatrix()) {
        auto *arr = llvm::dyn_cast<llvm::ArrayType>(obj->getType());
        if (!arr) return nullptr;
        uint32_t C = (uint32_t)arr->getNumElements();
        llvm::Value *out = llvm::UndefValue::get(obj->getType());
        for (uint32_t i = 0; i < C; i++) {
            llvm::Value *col = cg.b->CreateExtractValue(obj, i);
            llvm::Value *eq = cg.b->CreateICmpEQ(
                idx, llvm::ConstantInt::get(idx->getType(), i));
            llvm::Value *nc = cg.b->CreateSelect(eq, val, col);
            out = cg.b->CreateInsertValue(out, nc, i);
        }
        return out;
    }
    if (obj->getType()->isVectorTy()) {
        auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(obj->getType());
        if (!vt) return nullptr;
        uint32_t n = (uint32_t)vt->getElementCount().getFixedValue();
        llvm::Value *out = llvm::UndefValue::get(obj->getType());
        for (uint32_t i = 0; i < n; i++) {
            llvm::Value *el = cg.b->CreateExtractElement(
                obj, llvm::ConstantInt::get(idx->getType(), i));
            llvm::Value *eq = cg.b->CreateICmpEQ(
                idx, llvm::ConstantInt::get(idx->getType(), i));
            llvm::Value *ne = cg.b->CreateSelect(
                eq, val, el);
            out = cg.b->CreateInsertElement(
                out, ne, llvm::ConstantInt::get(idx->getType(), i));
        }
        return out;
    }
    return nullptr;
}

/* Write val into the swizzle-selected lanes of a vector (constant
 * indices, so no runtime selection); unselected lanes are kept.  For a
 * multi-lane target the j-th lane of val goes to the j-th component. */
llvm::Value *insertSwizzleValue(Codegen &cg, llvm::Value *obj,
                                       const std::vector<uint32_t> &idx,
                                       llvm::Value *val) {
    auto *vt = llvm::cast<llvm::FixedVectorType>(obj->getType());
    llvm::Type *elemTy = vt->getElementType();
    uint32_t n = (uint32_t)vt->getElementCount().getFixedValue();
    auto cI = [&](uint32_t v) {
        return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), v);
    };
    /* GLSL `color.r = 1` assigns an int literal into a float lane.  Without
     * coercion InsertElement builds `<3 x i32>` into a float3 return slot
     * and AGX materializeAll fails. */
    MGLIRScalar elemScalar = elemTy->isFloatingPointTy() ? MGLIR_SCALAR_FLOAT
                           : elemTy->isIntegerTy(1)     ? MGLIR_SCALAR_BOOL
                                                        : MGLIR_SCALAR_INT;
    auto coerceLane = [&](llvm::Value *lane) -> llvm::Value * {
        if (!lane || lane->getType() == elemTy)
            return lane;
        return coerceScalar(cg, lane, elemScalar);
    };
    llvm::Value *out = llvm::UndefValue::get(obj->getType());
    for (uint32_t i = 0; i < n; i++) {
        llvm::Value *lane = nullptr;
        for (uint32_t j = 0; j < idx.size(); j++) {
            if (idx[j] == i) {
                lane = idx.size() == 1
                    ? val
                    : cg.b->CreateExtractElement(val, cI(j));
                lane = coerceLane(lane);
                break;
            }
        }
        if (!lane)
            lane = cg.b->CreateExtractElement(obj, cI(i));
        out = cg.b->CreateInsertElement(out, lane, cI(i));
    }
    return out;
}

/* Read an index chain (x[i][j] / s.member.yz) from the root value without
 * re-emitting the object expression. */
static llvm::Value *readIndexChain(Codegen &cg, const MGLExpr *e,
                                   llvm::Value *rootVal,
                                   const MGLIRModule *mod,
                                   const std::map<std::string, MType> &locals) {
    if (e->kind == MGL_EXPR_VAR_REF) return rootVal;
    if (e->kind == MGL_EXPR_MEMBER) {
        llvm::Value *obj = readIndexChain(cg, e->u.member.object, rootVal, mod,
                                          locals);
        if (!obj) return nullptr;
        /* Struct field before swizzle: member names like `a` collide with
         * the rgba swizzle alphabet (CTS local-struct `s.a = …`). */
        if (const MGLIRType *objTy =
                exprIRType(cg, e->u.member.object, mod, locals)) {
            while (objTy->kind == MGLIR_TYPE_ARRAY && objTy->elem_type)
                objTy = objTy->elem_type;
            if (objTy->kind == MGLIR_TYPE_STRUCT) {
                if (!obj->getType()->isStructTy()) {
                    /* AST says struct but the materialized root holds a
                     * different LLVM shape (e.g. a flattened block member
                     * lvalue) — fall back to the swizzle/error path rather
                     * than emitting an invalid extractvalue. */
                    objTy = nullptr;
                } else {
                for (uint32_t i = 0; i < objTy->member_count; i++) {
                    if (objTy->member_names[i] &&
                        strcmp(objTy->member_names[i],
                               e->u.member.field) == 0)
                        return cg.b->CreateExtractValue(obj, i);
                }
                cg.err = 1;
                cg.errmsg = std::string("codegen: unknown member '") +
                            e->u.member.field + "'";
                return nullptr;
                }
            }
        }
        std::vector<uint32_t> idx;
        if (!swizzleIndices(e->u.member.field, &idx)) {
            cg.err = 1;
            cg.errmsg = "codegen: invalid swizzle";
            return nullptr;
        }
        if (!obj->getType()->isVectorTy() &&
            !obj->getType()->isFloatingPointTy() &&
            !obj->getType()->isIntegerTy()) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: member '") + e->u.member.field +
                        "' of a non-vector value is not supported";
            return nullptr;
        }
        return emitSwizzleValue(cg, obj, idx);
    }
    if (e->kind != MGL_EXPR_INDEX) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: index-path update on a non-index "
                                "expression (kind ") +
                    std::to_string((int)e->kind) + ")";
        return nullptr;
    }
    llvm::Value *obj = readIndexChain(cg, e->u.index.object, rootVal, mod,
                                      locals);
    if (!obj) return nullptr;
    llvm::Value *idx = emitExpr(cg, e->u.index.index, mod, locals);
    if (!idx) return nullptr;
    MType bt = exprType(cg, e->u.index.object, mod, locals);
    llvm::Value *res = emitIndexValue(cg, obj, bt, idx);
    if (!res) {
        cg.err = 1;
        cg.errmsg = "codegen: indexing this type is not implemented in M1";
        return nullptr;
    }
    return res;
}

/* Write `val` through the index chain `lhs` (rooted at a var ref holding
 * rootVal); returns the new root value. */
llvm::Value *updateIndexPath(Codegen &cg, const MGLExpr *lhs,
                                    llvm::Value *rootVal, llvm::Value *val,
                                    const MGLIRModule *mod,
                                    const std::map<std::string, MType> &locals) {
    if (lhs->kind == MGL_EXPR_VAR_REF) return val;
    if (lhs->kind == MGL_EXPR_MEMBER) {
        const MGLExpr *objE = lhs->u.member.object;
        llvm::Value *objVal;
        if (objE->kind == MGL_EXPR_VAR_REF) {
            objVal = rootVal;
        } else {
            objVal = readIndexChain(cg, objE, rootVal, mod, locals);
            if (!objVal) return nullptr;
        }
        if (const MGLIRType *objTy = exprIRType(cg, objE, mod, locals)) {
            while (objTy->kind == MGLIR_TYPE_ARRAY && objTy->elem_type)
                objTy = objTy->elem_type;
            if (objTy->kind == MGLIR_TYPE_STRUCT) {
                if (!objVal->getType()->isStructTy()) {
                    /* Mirror the read-side guard: only take the value
                     * path when the root really is a struct aggregate. */
                    objTy = nullptr;
                } else {
                for (uint32_t i = 0; i < objTy->member_count; i++) {
                    if (objTy->member_names[i] &&
                        strcmp(objTy->member_names[i],
                               lhs->u.member.field) == 0) {
                        llvm::Value *newObj =
                            cg.b->CreateInsertValue(objVal, val, i);
                        if (objE->kind == MGL_EXPR_VAR_REF) return newObj;
                        return updateIndexPath(cg, objE, rootVal, newObj, mod,
                                               locals);
                    }
                }
                cg.err = 1;
                cg.errmsg = std::string("codegen: unknown member '") +
                            lhs->u.member.field + "'";
                return nullptr;
                }
            }
        }
        std::vector<uint32_t> idx;
        if (!swizzleIndices(lhs->u.member.field, &idx)) {
            cg.err = 1;
            cg.errmsg = "codegen: invalid swizzle";
            return nullptr;
        }
        if (!objVal->getType()->isVectorTy()) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: member '") +
                        lhs->u.member.field +
                        "' of a non-vector value is not supported";
            return nullptr;
        }
        llvm::Value *newObj = insertSwizzleValue(cg, objVal, idx, val);
        if (objE->kind == MGL_EXPR_VAR_REF) return newObj;
        return updateIndexPath(cg, objE, rootVal, newObj, mod, locals);
    }
    if (lhs->kind != MGL_EXPR_INDEX) {
        cg.err = 1;
        cg.errmsg = "codegen: indexed compound assignment target is not an "
                    "index expression";
        return nullptr;
    }
    const MGLExpr *objE = lhs->u.index.object;
    MType objT = exprType(cg, objE, mod, locals);
    llvm::Value *objVal;
    if (objE->kind == MGL_EXPR_VAR_REF) {
        objVal = rootVal;
    } else if (objE->kind == MGL_EXPR_INDEX || objE->kind == MGL_EXPR_MEMBER) {
        objVal = readIndexChain(cg, objE, rootVal, mod, locals);
        if (!objVal) return nullptr;
    } else {
        cg.err = 1;
        cg.errmsg = "codegen: unsupported indexed assignment target";
        return nullptr;
    }
    llvm::Value *idx = emitExpr(cg, lhs->u.index.index, mod, locals);
    if (!idx) return nullptr;
    llvm::Value *newObj = insertIndexValue(cg, objVal, objT, idx, val);
    if (!newObj) {
        cg.err = 1;
        cg.errmsg = "codegen: failed to insert a value into an indexed lvalue";
        return nullptr;
    }
    if (objE->kind == MGL_EXPR_VAR_REF) return newObj;
    return updateIndexPath(cg, objE, rootVal, newObj, mod, locals);
}

static llvm::Value *coerceValueForLValue(Codegen &cg, llvm::Value *val,
                                         const MType &dstTy,
                                         llvm::Type *dstLLVMTy = nullptr) {
    if (!val || dstTy.isArray() || dstTy.isMatrix() ||
        dstTy.scalar == MGLIR_SCALAR_VOID)
        return val;
    if (!val->getType()->isIntOrIntVectorTy() &&
        !val->getType()->isFPOrFPVectorTy())
        return val;
    if (dstLLVMTy && val->getType() == dstLLVMTy)
        return val;
    return coerceScalar(cg, val, dstTy.scalar);
}

static uint32_t incDecElemBits(llvm::Type *t) {
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t))
        return vt->getElementType()->getScalarSizeInBits();
    return t->getScalarSizeInBits();
}

static llvm::Value *stepIncDec(Codegen &cg, llvm::Value *cur, const MType &ot,
                               bool isInc) {
    if (!cur) return nullptr;
    llvm::Type *ty = cur->getType();
    if (ot.isMatrix() && ty->isArrayTy()) {
        auto *aty = llvm::cast<llvm::ArrayType>(ty);
        llvm::Type *colTy = aty->getElementType();
        if (!colTy->isVectorTy()) return nullptr;
        llvm::Type *elt =
            llvm::cast<llvm::FixedVectorType>(colTy)->getElementType();
        llvm::Constant *one = llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(
                (uint32_t)llvm::cast<llvm::FixedVectorType>(colTy)
                    ->getElementCount()
                    .getFixedValue()),
            llvm::ConstantFP::get(elt, 1.0));
        llvm::Value *res = llvm::UndefValue::get(ty);
        for (unsigned c = 0; c < aty->getNumElements(); c++) {
            llvm::Value *col = cg.b->CreateExtractValue(cur, c);
            llvm::Value *nc = isInc ? cg.b->CreateFAdd(col, one)
                                    : cg.b->CreateFSub(col, one);
            res = cg.b->CreateInsertValue(res, nc, c);
        }
        return res;
    }
    if (ot.scalar == MGLIR_SCALAR_DOUBLE && ty->isIntOrIntVectorTy() &&
        incDecElemBits(ty) == 64u) {
        llvm::Value *fv = coerceScalar(cg, cur, MGLIR_SCALAR_FLOAT);
        llvm::Type *fty = fv->getType();
        llvm::Type *felt = fty->isVectorTy()
            ? llvm::cast<llvm::FixedVectorType>(fty)->getElementType()
            : fty;
        llvm::Constant *one = llvm::ConstantFP::get(felt, 1.0);
        if (fty->isVectorTy()) {
            one = llvm::ConstantVector::getSplat(
                llvm::ElementCount::getFixed(
                    (uint32_t)llvm::cast<llvm::FixedVectorType>(fty)
                        ->getElementCount()
                        .getFixedValue()),
                one);
        }
        llvm::Value *nf = isInc ? cg.b->CreateFAdd(fv, one)
                                : cg.b->CreateFSub(fv, one);
        return coerceScalar(cg, nf, MGLIR_SCALAR_DOUBLE);
    }
    llvm::Type *elt = ty->isVectorTy()
        ? llvm::cast<llvm::FixedVectorType>(ty)->getElementType()
        : ty;
    if (!elt->isFloatingPointTy() && !elt->isIntegerTy()) {
        cg.err = 1;
        cg.errmsg = "codegen: ++/-- unsupported for this type";
        return nullptr;
    }
    bool fp = elt->isFloatingPointTy();
    llvm::Constant *one = fp ? llvm::ConstantFP::get(elt, 1.0)
                             : llvm::ConstantInt::get(elt, 1);
    if (ty->isVectorTy()) {
        one = llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(
                (uint32_t)llvm::cast<llvm::FixedVectorType>(ty)
                    ->getElementCount()
                    .getFixedValue()),
            one);
    }
    return isInc
        ? (fp ? cg.b->CreateFAdd(cur, one) : cg.b->CreateAdd(cur, one))
        : (fp ? cg.b->CreateFSub(cur, one) : cg.b->CreateSub(cur, one));
}

bool emitLValueWrite(Codegen &cg, const MGLExpr *lhs, llvm::Value *val,
                     const MGLIRModule *mod,
                     const std::map<std::string, MType> &locals) {
    if (!lhs || !val) {
        cg.err = 1;
        cg.errmsg = "codegen: invalid lvalue write target";
        return false;
    }
    if (const MGLIRSymbol *sb = ssboRootSym(lhs, mod)) {
        emitSSBOWrite(cg, lhs, sb, mod, locals, val);
        return !cg.err;
    }
    {
        const char *pvRoot = nullptr, *pvField = nullptr;
        const MGLExpr *pvIndex = nullptr;
        if (perVertexPath(lhs, &pvRoot, &pvIndex, &pvField))
            return emitPerVertexStore(cg, lhs, val, mod, locals);
    }
    if (lhs->kind == MGL_EXPR_MEMBER) {
        if (VarSym *bm = blockMemberArgSym(cg, lhs)) {
            if (cg.isTessControl)
                (void)emitTessBlockMemberStore(cg, lhs, val, mod, locals);
            llvm::Type *bty = llvmType(bm->type, *cg.ctx);
            if (val->getType() != bty)
                val = coerceValueForLValue(cg, val, bm->type, bty);
            const std::string bkey = mgl::air::lvalueStorageKey(*bm);
            cg.lvalues[bkey] = val;
            storeStageOut(cg, bkey.c_str(), val);
            return !cg.err;
        }
    }
    if (lhs->kind == MGL_EXPR_VAR_REF) {
        const char *name = lhs->u.var_ref.name;
        if (!name) {
            cg.err = 1;
            cg.errmsg = "codegen: unnamed lvalue write target";
            return false;
        }
        if (strcmp(name, "gl_Position") == 0) {
            if (!cg.position.written) {
                cg.position.name = name;
                cg.position.type.scalar = MGLIR_SCALAR_FLOAT;
                cg.position.type.vec = 4;
                cg.position.kind = VarSym::OUTPUT;
            }
            cg.position.written = true;
            cg.lvalues[name] = val;
            storeStageOut(cg, name, val);
            return true;
        }
        if (strcmp(name, "gl_PointSize") == 0) {
            cg.pointSize = true;
            cg.lvalues[name] = coerceScalar(cg, val, MGLIR_SCALAR_FLOAT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return true;
        }
        if (strcmp(name, "gl_PrimitiveID") == 0) {
            if (!cg.isGeometry) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_PrimitiveID written outside a "
                            "geometry shader";
                return false;
            }
            cg.primitiveIdWritten = true;
            cg.lvalues[name] = coerceScalar(cg, val, MGLIR_SCALAR_INT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return true;
        }
        if (strcmp(name, "gl_Layer") == 0 ||
            strcmp(name, "gl_ViewportIndex") == 0) {
            cg.layerViewport = true;
            cg.lvalues[name] = coerceScalar(cg, val, MGLIR_SCALAR_INT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return true;
        }
        if (strcmp(name, "gl_FragDepth") == 0) {
            cg.lvalues[name] = coerceScalar(cg, val, MGLIR_SCALAR_FLOAT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return true;
        }
        auto lit = locals.find(name);
        if (lit != locals.end()) {
            val = coerceValueForLValue(cg, val, lit->second);
            auto amit = cg.arrayMem.find(name);
            if (amit != cg.arrayMem.end()) {
                cg.b->CreateAlignedStore(val, amit->second, llvm::Align(4));
                cg.lvalues.erase(name);
            } else {
                cg.lvalues[name] = val;
            }
            return true;
        }
        if (const MGLIRSymbol *sym = findSymbol(mod, name)) {
            MType st = typeFromIR(sym->type);
            val = coerceValueForLValue(cg, val, st);
            auto amit = cg.arrayMem.find(name);
            if (amit != cg.arrayMem.end()) {
                cg.b->CreateAlignedStore(val, amit->second, llvm::Align(4));
                return true;
            }
            if (sym->qualifiers & MGL_AST_Q_UNIFORM) {
                bufferStore(cg, cg.bufferOffsets[name],
                            llvmType(st, *cg.ctx), val);
                return !cg.err;
            }
            cg.lvalues[name] = val;
            storeStageOut(cg, name, val);
            return true;
        }
        if (cg.lvalues.count(name)) {
            cg.lvalues[name] = val;
            storeStageOut(cg, name, val);
            return true;
        }
        cg.err = 1;
        cg.errmsg = std::string("codegen: unknown lvalue '") + name + "'";
        return false;
    }
    if (lhs->kind != MGL_EXPR_INDEX && lhs->kind != MGL_EXPR_MEMBER) {
        cg.err = 1;
        cg.errmsg = "codegen: unsupported lvalue write target";
        return false;
    }
    /* Interface-block array member: `B.member[i]`. */
    if (lhs->kind == MGL_EXPR_INDEX && lhs->u.index.object &&
        lhs->u.index.object->kind == MGL_EXPR_MEMBER &&
        lhs->u.index.object->u.member.object &&
        lhs->u.index.object->u.member.object->kind == MGL_EXPR_VAR_REF) {
        const char *inst =
            lhs->u.index.object->u.member.object->u.var_ref.name;
        const char *field = lhs->u.index.object->u.member.field;
        VarSym *bmem = codegenBlockMember(cg, inst, field, VarSym::VARYING);
        if (!bmem)
            bmem = codegenBlockMember(cg, inst, field, VarSym::OUTPUT);
        if (bmem && bmem->type.isArray() && cg.isTessEval) {
            if (emitTessEvalOutputArrayStore(cg, *bmem, lhs->u.index.index,
                                             val, 0u, nullptr, mod, locals))
                return true;
        }
        if (bmem && bmem->type.isArray()) {
            llvm::Value *idx = emitExpr(cg, lhs->u.index.index, mod, locals);
            if (!idx) return false;
            const std::string bkey = mgl::air::lvalueStorageKey(*bmem);
            if (cg.arrayMem.count(bkey)) {
                llvm::Value *ep =
                    arrayMemGEP(cg, bkey, cg.arrayMem[bkey], idx);
                cg.b->CreateAlignedStore(val, ep, llvm::Align(4));
                return true;
            }
            if (!cg.lvalues.count(bkey))
                cg.lvalues[bkey] =
                    llvm::UndefValue::get(llvmType(bmem->type, *cg.ctx));
            llvm::Value *nv =
                insertIndexValue(cg, cg.lvalues[bkey], bmem->type, idx, val);
            if (!nv) {
                cg.err = 1;
                cg.errmsg = "codegen: cannot index block array member lvalue";
                return false;
            }
            cg.lvalues[bkey] = nv;
            storeStageOut(cg, bkey.c_str(), nv);
            return true;
        }
    }
    const MGLExpr *rootE = lhs;
    while (rootE && (rootE->kind == MGL_EXPR_INDEX ||
                     rootE->kind == MGL_EXPR_MEMBER)) {
        rootE = (rootE->kind == MGL_EXPR_INDEX)
            ? rootE->u.index.object
            : rootE->u.member.object;
    }
    if (!rootE || rootE->kind != MGL_EXPR_VAR_REF || !rootE->u.var_ref.name) {
        cg.err = 1;
        cg.errmsg = "codegen: unsupported indexed lvalue write target";
        return false;
    }
    const char *name = rootE->u.var_ref.name;
    /* Memory-backed arrays (local/global/varying/shared). */
    if (cg.arrayMem.count(name)) {
        if (lhs->kind == MGL_EXPR_MEMBER && lhs->u.member.field) {
            MType objMt = exprType(cg, lhs->u.member.object, mod, locals);
            std::vector<uint32_t> swzIdx;
            if (!objMt.isArray() && !objMt.isMatrix() && objMt.vec >= 2u &&
                swizzleIndices(lhs->u.member.field, &swzIdx)) {
                llvm::Type *vecTy = nullptr;
                llvm::Value *vecPtr = arrayMemLValuePtr(
                    cg, lhs->u.member.object, mod, locals, &vecTy);
                if (!vecPtr || !vecTy || !vecTy->isVectorTy())
                    return false;
                val = coerceScalar(cg, val, objMt.scalar);
                llvm::Value *curVec =
                    cg.b->CreateAlignedLoad(vecTy, vecPtr, llvm::Align(4));
                llvm::Value *newVec =
                    insertSwizzleValue(cg, curVec, swzIdx, val);
                if (!newVec) return false;
                cg.b->CreateAlignedStore(newVec, vecPtr, llvm::Align(4));
                return true;
            }
        }
        llvm::Type *elemTy = nullptr;
        llvm::Value *ep = arrayMemLValuePtr(cg, lhs, mod, locals, &elemTy);
        if (!ep || !elemTy) return false;
        if (val->getType() != elemTy)
            val = coerceValueForLValue(
                cg, val, exprType(cg, lhs, mod, locals), elemTy);
        cg.b->CreateAlignedStore(val, ep, llvm::Align(4));
        return true;
    }
    /* SSA lvalues root: lazily materialize from declared type if needed. */
    if (!cg.lvalues.count(name)) {
        llvm::Type *aggTy = nullptr;
        auto irit = cg.localIRTypes.find(name);
        if (irit != cg.localIRTypes.end() && irit->second) {
            aggTy = llvmTypeFromIR(irit->second, *cg.ctx);
        } else {
            auto lit = locals.find(name);
            if (lit != locals.end()) {
                aggTy = llvmType(lit->second, *cg.ctx);
            } else if (const MGLIRSymbol *sym = findSymbol(mod, name)) {
                const MGLIRType *bt = sym->type;
                while (bt && bt->kind == MGLIR_TYPE_ARRAY)
                    bt = bt->elem_type;
                aggTy = (bt && bt->kind == MGLIR_TYPE_STRUCT)
                    ? llvmTypeFromIR(sym->type, *cg.ctx)
                    : llvmType(typeFromIR(sym->type), *cg.ctx);
            } else if (cg.auxSyms) {
                for (const VarSym &vs : *cg.auxSyms) {
                    if (vs.name == name ||
                        mgl::air::lvalueStorageKey(vs) == name) {
                        aggTy = vs.irType
                            ? llvmTypeFromIR(vs.irType, *cg.ctx)
                            : llvmType(vs.type, *cg.ctx);
                        break;
                    }
                }
            }
        }
        if (!aggTy && strcmp(name, "gl_ClipDistance") == 0) {
            cg.lvalues[name] = defaultClipDistances(cg);
            cg.usesClipDistance = true;
            aggTy = cg.lvalues[name]->getType();
        } else if (!aggTy && strcmp(name, "gl_CullDistance") == 0) {
            cg.lvalues[name] = defaultCullDistances(cg);
            cg.usesCullDistance = true;
            aggTy = cg.lvalues[name]->getType();
        } else if (!aggTy && strcmp(name, "gl_Position") == 0) {
            aggTy = llvm::FixedVectorType::get(
                llvm::Type::getFloatTy(*cg.ctx), 4);
        } else if (!aggTy && strcmp(name, "gl_PointSize") == 0) {
            aggTy = llvm::Type::getFloatTy(*cg.ctx);
        }
        if (!aggTy) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: unknown lvalue '") + name + "'";
            return false;
        }
        if (!cg.lvalues.count(name))
            cg.lvalues[name] = llvm::UndefValue::get(aggTy);
    }
    MType lhsTy = exprType(cg, lhs, mod, locals);
    val = coerceValueForLValue(cg, val, lhsTy);
    llvm::Value *nv = updateIndexPath(cg, lhs, cg.lvalues[name], val, mod, locals);
    if (!nv) return false;
    cg.lvalues[name] = nv;
    if (cg.outPtrs.count(name))
        storeStageOut(cg, name, nv);
    if (strcmp(name, "gl_Position") == 0) {
        if (!cg.position.written) {
            cg.position.name = name;
            cg.position.type.scalar = MGLIR_SCALAR_FLOAT;
            cg.position.type.vec = 4;
            cg.position.kind = VarSym::OUTPUT;
        }
        cg.position.written = true;
        storeStageOut(cg, name, nv);
    }
    if (cg.isTessControl &&
        (!strcmp(name, "gl_TessLevelOuter") ||
         !strcmp(name, "gl_TessLevelInner")))
        flushTCSTessLevels(cg);
    return true;
}

/* Buffer/UBO/SSBO/varValue/blockMemberChain live in air_resources.cpp (Phase 6.1). */



static MType mergeBinaryType(uint32_t op, const MType &lt, const MType &rt) {
    MType t{};
    if (op == MGL_OP_EQ || op == MGL_OP_NE || op == MGL_OP_LT ||
        op == MGL_OP_LE || op == MGL_OP_GT || op == MGL_OP_GE ||
        op == MGL_OP_LAND || op == MGL_OP_LOR || op == MGL_OP_LXOR) {
        t.scalar = MGLIR_SCALAR_BOOL;
        t.vec = 0;
        return t;
    }
    if (op == MGL_OP_MUL) {
        if (lt.isMatrix() && rt.isMatrix()) {
            t.scalar = lt.scalar;
            t.cols = rt.cols;
            t.rows = lt.rows;
            return t;
        }
        if (lt.isMatrix() && rt.vec > 0) {
            t.scalar = lt.scalar;
            t.vec = lt.rows;
            return t;
        }
        if (lt.vec > 0 && rt.isMatrix()) {
            t.scalar = lt.scalar;
            t.vec = rt.cols;
            return t;
        }
    }
    t = lt;
    if (lt.scalar != rt.scalar &&
        (rt.scalar == MGLIR_SCALAR_DOUBLE ||
         (rt.scalar == MGLIR_SCALAR_FLOAT &&
          lt.scalar != MGLIR_SCALAR_DOUBLE) ||
         (rt.scalar == MGLIR_SCALAR_UINT &&
          lt.scalar == MGLIR_SCALAR_INT) ||
         (rt.scalar == MGLIR_SCALAR_UINT64 &&
          lt.scalar == MGLIR_SCALAR_INT64))) {
        t.scalar = rt.scalar;
    }
    if (!lt.vec && !lt.isMatrix() && (rt.vec || rt.isMatrix())) {
        t.vec = rt.vec;
        t.cols = rt.cols;
        t.rows = rt.rows;
    }
    return t;
}

llvm::Value *emitExpr(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                                 const std::map<std::string, MType> &locals) {
    struct ExprDepthGuard {
        uint32_t &d;
        explicit ExprDepthGuard(uint32_t &depth) : d(depth) { ++d; }
        ~ExprDepthGuard() { --d; }
    };
    if (!e) return nullptr;
    ExprDepthGuard depthGuard(cg.exprDepth);
    if (cg.exprDepth > 1024u) {
        cg.err = 1;
        cg.errmsg = "codegen: expression nesting exceeds implementation limit";
        return nullptr;
    }
    switch (e->kind) {
    case MGL_EXPR_LITERAL: {
        MGLIRScalar base = astBaseToIRScalar(e->u.literal.base);
        if (base == MGLIR_SCALAR_INT64 || base == MGLIR_SCALAR_UINT64)
            return llvm::ConstantInt::get(llvm::Type::getInt64Ty(*cg.ctx),
                                          e->u.literal.u64);
        if (base == MGLIR_SCALAR_INT || base == MGLIR_SCALAR_UINT)
            return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx),
                                          (uint64_t)e->u.literal.value);
        if (base == MGLIR_SCALAR_BOOL)
            return llvm::ConstantInt::get(llvm::Type::getInt1Ty(*cg.ctx),
                                          e->u.literal.value != 0.0);
        /* AGX has no f64 ALU: LF / double literals are i64 IEEE754 payloads. */
        if (base == MGLIR_SCALAR_DOUBLE) {
            double d = e->u.literal.value;
            uint64_t bits = 0;
            memcpy(&bits, &d, sizeof(bits));
            return llvm::ConstantInt::get(llvm::Type::getInt64Ty(*cg.ctx),
                                          bits);
        }
        return llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx),
                                     e->u.literal.value);
    }
    case MGL_EXPR_VAR_REF: {
        if (strcmp(e->u.var_ref.name, "gl_SubGroupSizeARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupSize") == 0)
            return cg.b->getInt32(32);
        if (strcmp(e->u.var_ref.name, "gl_SubGroupInvocationARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupInvocationID") == 0)
            return subgroupLane(cg);
        if (strcmp(e->u.var_ref.name, "gl_SubgroupID") == 0) {
            /* local_invocation_index / 32; fall back to 0 outside compute. */
            if (cg.localInvocationIndex)
                return cg.b->CreateUDiv(cg.localInvocationIndex,
                                        cg.b->getInt32(32));
            return cg.b->getInt32(0);
        }
        if (strcmp(e->u.var_ref.name, "gl_NumSubgroups") == 0) {
            if (cg.hasWorkGroupSize) {
                uint32_t n = cg.workGroupSizeX * cg.workGroupSizeY *
                             cg.workGroupSizeZ;
                return cg.b->getInt32((n + 31u) / 32u);
            }
            return cg.b->getInt32(1);
        }
        if (strcmp(e->u.var_ref.name, "gl_SubGroupEqMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupGeMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupGtMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupLeMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupLtMaskARB") == 0)
            return subgroupMask(cg, e->u.var_ref.name);
        if (strcmp(e->u.var_ref.name, "gl_SubgroupEqMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupGeMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupGtMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupLeMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupLtMask") == 0)
            return uvec4FromU64(cg, subgroupMask(cg, e->u.var_ref.name));
        /* GLSL exposes geometry limits as compile-time constants.  These
         * values describe the capability contract advertised by MGL and the
         * fixed AIR geometry expansion budget. */
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryInputComponents") == 0)
            return cg.b->getInt32(64);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryOutputComponents") == 0)
            return cg.b->getInt32(128);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryTextureImageUnits") == 0)
            return cg.b->getInt32(32);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryOutputVertices") == 0)
            return cg.b->getInt32(256);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryTotalOutputComponents") == 0)
            return cg.b->getInt32(1024);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryUniformComponents") == 0)
            return cg.b->getInt32(4096);
        /* Atomic counters / image uniforms ride the GS compute expansion;
         * glm_params floors these limits at 8 (mgl_air_reflect.c assigns
         * Metal slots on the same budget), so the shader-visible constants
         * must match the glGetIntegerv values (GLSL 4.60 §7.4 requires
         * the two to agree). */
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryAtomicCounters") == 0)
            return cg.b->getInt32(8);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryAtomicCounterBuffers") == 0)
            return cg.b->getInt32(8);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryImageUniforms") == 0)
            return cg.b->getInt32(16);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryShaderInvocations") == 0)
            return cg.b->getInt32(32);
        /* Image limits must match glm_params / glGet (GLSL 4.60 §7.3). */
        if (strcmp(e->u.var_ref.name, "gl_MaxImageUnits") == 0)
            return cg.b->getInt32(16);
        if (strcmp(e->u.var_ref.name, "gl_MaxImageSamples") == 0)
            return cg.b->getInt32(4);
        if (strcmp(e->u.var_ref.name, "gl_MaxVertexImageUniforms") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxTessControlImageUniforms") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationImageUniforms") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxFragmentImageUniforms") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxComputeImageUniforms") == 0)
            return cg.b->getInt32(16);
        if (strcmp(e->u.var_ref.name, "gl_MaxComputeUniformComponents") == 0)
            return cg.b->getInt32(1024);
        if (strcmp(e->u.var_ref.name, "gl_MaxComputeTextureImageUnits") == 0)
            return cg.b->getInt32(32);
        if (strcmp(e->u.var_ref.name, "gl_MaxComputeAtomicCounters") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxComputeAtomicCounterBuffers") == 0)
            return cg.b->getInt32(8);
        if (strcmp(e->u.var_ref.name, "gl_MaxComputeWorkGroupCount") == 0) {
            llvm::Type *i32 = cg.b->getInt32Ty();
            return llvm::ConstantVector::get(
                {llvm::ConstantInt::get(i32, 65535),
                 llvm::ConstantInt::get(i32, 65535),
                 llvm::ConstantInt::get(i32, 65535)});
        }
        if (strcmp(e->u.var_ref.name, "gl_MaxComputeWorkGroupSize") == 0) {
            llvm::Type *i32 = cg.b->getInt32Ty();
            return llvm::ConstantVector::get(
                {llvm::ConstantInt::get(i32, 1024),
                 llvm::ConstantInt::get(i32, 1024),
                 llvm::ConstantInt::get(i32, 256)});
        }
        if (strcmp(e->u.var_ref.name, "gl_MaxCombinedImageUniforms") == 0)
            return cg.b->getInt32(80);
        if (strcmp(e->u.var_ref.name,
                   "gl_MaxCombinedShaderOutputResources") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxCombinedImageUnitsAndFragmentOutputs") == 0)
            return cg.b->getInt32(8);
        /* Match glm_params floors / glGet (GLSL 4.60 §7.3). */
        /* GLSL 4.60 §7.3 varying / patch / transform-feedback limits.  These
         * must equal what glGetIntegerv reports (glm_params) -- shaders size
         * arrays and loop bounds from them. */
        if (strcmp(e->u.var_ref.name, "gl_MaxVertexOutputComponents") == 0)
            return cg.b->getInt32(128);
        if (strcmp(e->u.var_ref.name, "gl_MaxFragmentInputComponents") == 0)
            return cg.b->getInt32(128);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryInputComponents") == 0)
            return cg.b->getInt32(64);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryOutputComponents") == 0)
            return cg.b->getInt32(128);
        if (strcmp(e->u.var_ref.name, "gl_MaxTessControlInputComponents") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxTessControlOutputComponents") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationInputComponents") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationOutputComponents") == 0)
            return cg.b->getInt32(128);
        if (strcmp(e->u.var_ref.name, "gl_MaxTessPatchComponents") == 0)
            return cg.b->getInt32(120);
        if (strcmp(e->u.var_ref.name, "gl_MaxPatchVertices") == 0)
            return cg.b->getInt32(32); /* glm_params max_patch_vertices */
        if (strcmp(e->u.var_ref.name, "gl_MaxTessGenLevel") == 0)
            return cg.b->getInt32(64);
        if (strcmp(e->u.var_ref.name,
                   "gl_MaxTransformFeedbackInterleavedComponents") == 0)
            return cg.b->getInt32(128);
        if (strcmp(e->u.var_ref.name,
                   "gl_MaxTransformFeedbackSeparateComponents") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTransformFeedbackSeparateAttribs") == 0)
            return cg.b->getInt32(4);
        if (strcmp(e->u.var_ref.name, "gl_MaxTransformFeedbackBuffers") == 0)
            return cg.b->getInt32(
                (int)MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS);
        if (strcmp(e->u.var_ref.name, "gl_MaxVertexStreams") == 0)
            return cg.b->getInt32(4);
        if (strcmp(e->u.var_ref.name, "gl_MaxViewports") == 0)
            return cg.b->getInt32(MGL_MAX_VIEWPORTS);
        /* Match glm_params / glGetIntegerv (GLSL 4.60 §7.4). */
        if (strcmp(e->u.var_ref.name, "gl_MaxDrawBuffers") == 0)
            return cg.b->getInt32(8);
        if (strcmp(e->u.var_ref.name, "gl_MaxTextureImageUnits") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxVertexTextureImageUnits") == 0)
            return cg.b->getInt32(32);
        if (strcmp(e->u.var_ref.name,
                   "gl_MaxTessControlTextureImageUnits") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationTextureImageUnits") == 0)
            return cg.b->getInt32(16);
        if (strcmp(e->u.var_ref.name, "gl_MaxCombinedTextureImageUnits") == 0)
            return cg.b->getInt32(128);
        if (strcmp(e->u.var_ref.name, "gl_MaxVertexAttribs") == 0)
            return cg.b->getInt32(MAX_ATTRIBS);
        if (strcmp(e->u.var_ref.name, "gl_MaxVaryingComponents") == 0)
            return cg.b->getInt32(64);
        if (strcmp(e->u.var_ref.name, "gl_MaxVaryingVectors") == 0)
            return cg.b->getInt32(32);
        if (strcmp(e->u.var_ref.name, "gl_MaxVertexUniformComponents") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxFragmentUniformComponents") == 0)
            return cg.b->getInt32(4096);
        if (strcmp(e->u.var_ref.name, "gl_MaxVertexUniformVectors") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxFragmentUniformVectors") == 0)
            return cg.b->getInt32(1024);
        if (strcmp(e->u.var_ref.name, "gl_MaxAtomicCounterBufferSize") == 0)
            return cg.b->getInt32(16384);
        if (strcmp(e->u.var_ref.name, "gl_MaxAtomicCounterBindings") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxCombinedAtomicCounterBuffers") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxVertexAtomicCounterBuffers") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxFragmentAtomicCounterBuffers") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessControlAtomicCounterBuffers") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationAtomicCounterBuffers") == 0)
            return cg.b->getInt32(MAX_BINDABLE_BUFFERS);
        if (strcmp(e->u.var_ref.name, "gl_MaxCombinedAtomicCounters") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxVertexAtomicCounters") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxFragmentAtomicCounters") == 0 ||
            strcmp(e->u.var_ref.name, "gl_MaxTessControlAtomicCounters") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationAtomicCounters") == 0)
            return cg.b->getInt32(8);
        if (strcmp(e->u.var_ref.name,
                   "gl_MaxTessControlUniformComponents") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationUniformComponents") == 0)
            return cg.b->getInt32(1024);
        if (strcmp(e->u.var_ref.name,
                   "gl_MaxTessControlTotalOutputComponents") == 0)
            return cg.b->getInt32(4096);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryVaryingComponents") == 0)
            return cg.b->getInt32(64);
        if (strcmp(e->u.var_ref.name, "gl_MinProgramTexelOffset") == 0)
            return cg.b->getInt32(-8);
        if (strcmp(e->u.var_ref.name, "gl_MaxProgramTexelOffset") == 0)
            return cg.b->getInt32(7);
        if (strcmp(e->u.var_ref.name, "gl_MaxClipDistances") == 0)
            return cg.b->getInt32(MGL_MAX_CLIP_DISTANCES);
        if (strcmp(e->u.var_ref.name, "gl_MaxClipPlanes") == 0 &&
            !cg.lvalues.count("gl_MaxClipPlanes"))
            return cg.b->getInt32(MGL_MAX_CLIP_DISTANCES);
        if (strcmp(e->u.var_ref.name, "gl_MaxCullDistances") == 0)
            return cg.b->getInt32(MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);
        if (strcmp(e->u.var_ref.name,
                   "gl_MaxCombinedClipAndCullDistances") == 0)
            return cg.b->getInt32(MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);
        if (strcmp(e->u.var_ref.name, "gl_Position") == 0) {
            if (!cg.position.written) {
                cg.position.name = "gl_Position";
                cg.position.type.scalar = MGLIR_SCALAR_FLOAT;
                cg.position.type.vec = 4;
                cg.position.kind = VarSym::OUTPUT;
            }
            return varValue(cg, cg.position, mod);
        }
        if (strcmp(e->u.var_ref.name, "gl_GlobalInvocationID") == 0) {
            if (!cg.threadPos) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_GlobalInvocationID requires a "
                            "compute stage";
                return nullptr;
            }
            return cg.threadPos;
        }
        if (strcmp(e->u.var_ref.name, "gl_LocalInvocationID") == 0) {
            if (!cg.localInvocationPos) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_LocalInvocationID requires a "
                            "compute stage";
                return nullptr;
            }
            return cg.localInvocationPos;
        }
        if (strcmp(e->u.var_ref.name, "gl_LocalInvocationIndex") == 0) {
            if (!cg.localInvocationIndex) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_LocalInvocationIndex requires a "
                            "compute stage";
                return nullptr;
            }
            return cg.localInvocationIndex;
        }
        if (strcmp(e->u.var_ref.name, "gl_WorkGroupSize") == 0) {
            if (!cg.hasWorkGroupSize) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_WorkGroupSize requires a compute "
                            "stage";
                return nullptr;
            }
            llvm::Type *i32 = cg.b->getInt32Ty();
            return llvm::ConstantVector::get(
                {llvm::ConstantInt::get(i32, cg.workGroupSizeX),
                 llvm::ConstantInt::get(i32, cg.workGroupSizeY),
                 llvm::ConstantInt::get(i32, cg.workGroupSizeZ)});
        }
        if (strcmp(e->u.var_ref.name, "gl_WorkGroupID") == 0) {
            if (!cg.workGroupPos) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_WorkGroupID requires a compute "
                            "stage";
                return nullptr;
            }
            return cg.workGroupPos;
        }
        if (strcmp(e->u.var_ref.name, "gl_NumWorkGroups") == 0) {
            if (!cg.numWorkGroups) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_NumWorkGroups requires a compute "
                            "stage";
                return nullptr;
            }
            return cg.numWorkGroups;
        }
        if (strcmp(e->u.var_ref.name, "gl_VertexID") == 0) {
            if (!cg.vertexId) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_VertexID requires a vertex stage";
                return nullptr;
            }
            return cg.vertexId;
        }
        if (strcmp(e->u.var_ref.name, "gl_InstanceID") == 0) {
            if (!cg.instanceId || !cg.baseInstance) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_InstanceID requires a vertex stage";
                return nullptr;
            }
            return cg.b->CreateSub(cg.instanceId, cg.baseInstance);
        }
        if (strcmp(e->u.var_ref.name, "gl_BaseInstance") == 0 ||
            strcmp(e->u.var_ref.name, "gl_BaseInstanceARB") == 0) {
            if (!cg.baseInstance) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_BaseInstance requires a vertex stage";
                return nullptr;
            }
            return cg.baseInstance;
        }
        if (strcmp(e->u.var_ref.name, "gl_BaseVertex") == 0 ||
            strcmp(e->u.var_ref.name, "gl_BaseVertexARB") == 0) {
            /* Metal [[base_vertex]] equals vertexStart on non-indexed draws,
             * but GLSL gl_BaseVertex is 0 for DrawArrays*.  Prefer the host-
             * stamped value when present; otherwise 0 (indexed draws that
             * need a non-zero base must stamp via setVertexBytes). */
            if (cg.baseVertex)
                return cg.baseVertex;
            return cg.b->getInt32(0);
        }
        if (strcmp(e->u.var_ref.name, "gl_DrawID") == 0 ||
            strcmp(e->u.var_ref.name, "gl_DrawIDARB") == 0) {
            /* Metal has no portable [[draw_id]] on this SDK; host stamps
             * the current multi-draw index into cg.drawId (default 0). */
            if (!cg.drawId) {
                return cg.b->getInt32(0);
            }
            return cg.drawId;
        }
        if (strcmp(e->u.var_ref.name, "gl_FragCoord") == 0) {
            if (!cg.fragPos) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_FragCoord requires a fragment stage";
                return nullptr;
            }
            return cg.fragPos;
        }
        if (strcmp(e->u.var_ref.name, "gl_FrontFacing") == 0) {
            if (!cg.lvalues.count("gl_FrontFacing")) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_FrontFacing requires a fragment stage";
                return nullptr;
            }
            return cg.lvalues["gl_FrontFacing"];
        }
        if (strcmp(e->u.var_ref.name, "gl_HelperInvocation") == 0) {
            if (cg.isVS || cg.isCompute || cg.isTessControl ||
                cg.isTessEval || cg.isGeometry) {
                cg.err = 1;
                cg.errmsg =
                    "codegen: gl_HelperInvocation requires a fragment stage";
                return nullptr;
            }
            /* Metal: simd_is_helper_thread() -> air.simd_is_helper_thread. */
            return callAirFn(cg, "air.simd_is_helper_thread", cg.b->getInt1Ty(),
                             {});
        }
        if (strcmp(e->u.var_ref.name, "gl_PointCoord") == 0) {
            if (!cg.lvalues.count("gl_PointCoord")) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_PointCoord requires a fragment stage";
                return nullptr;
            }
            return cg.lvalues["gl_PointCoord"];
        }
        if (strcmp(e->u.var_ref.name, "gl_FragDepth") == 0) {
            if (!cg.lvalues.count("gl_FragDepth"))
                cg.lvalues["gl_FragDepth"] = llvm::ConstantFP::get(
                    llvm::Type::getFloatTy(*cg.ctx), 1.0);
            return cg.lvalues["gl_FragDepth"];
        }
        if (strcmp(e->u.var_ref.name, "gl_SampleID") == 0) {
            if (!cg.lvalues.count("gl_SampleID")) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_SampleID requires a fragment stage";
                return nullptr;
            }
            return cg.lvalues["gl_SampleID"];
        }
        if (strcmp(e->u.var_ref.name, "gl_MaxSamples") == 0)
            return cg.b->getInt32(4);
        if (strcmp(e->u.var_ref.name, "gl_NumSamples") == 0) {
            if (!cg.lvalues.count("gl_NumSamples")) {
                /* Non-MSAA default; the fragment params path overwrites. */
                return cg.b->getInt32(1);
            }
            return cg.lvalues["gl_NumSamples"];
        }
        if (strcmp(e->u.var_ref.name, "gl_SamplePosition") == 0) {
            if (!cg.lvalues.count("gl_SamplePosition")) {
                cg.err = 1;
                cg.errmsg =
                    "codegen: gl_SamplePosition requires a fragment stage";
                return nullptr;
            }
            return cg.lvalues["gl_SamplePosition"];
        }
        if (strcmp(e->u.var_ref.name, "gl_SampleMaskIn") == 0) {
            if (!cg.lvalues.count("gl_SampleMaskIn")) {
                llvm::Type *i32 = cg.b->getInt32Ty();
                llvm::Value *arr = llvm::UndefValue::get(
                    llvm::ArrayType::get(i32, 1));
                arr = cg.b->CreateInsertValue(arr, cg.b->getInt32(~0), 0);
                cg.lvalues["gl_SampleMaskIn"] = arr;
            }
            return cg.lvalues["gl_SampleMaskIn"];
        }
        if (strcmp(e->u.var_ref.name, "gl_SampleMask") == 0) {
            if (!cg.lvalues.count("gl_SampleMask")) {
                llvm::Type *i32 = cg.b->getInt32Ty();
                llvm::Value *arr = llvm::UndefValue::get(
                    llvm::ArrayType::get(i32, 1));
                arr = cg.b->CreateInsertValue(arr, cg.b->getInt32(~0), 0);
                cg.lvalues["gl_SampleMask"] = arr;
            }
            return cg.lvalues["gl_SampleMask"];
        }

        if (strcmp(e->u.var_ref.name, "gl_PointSize") == 0) {
            if (!cg.pointSize) {
                /* read-before-write: an unwritten point size is 1.0 */
                return llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 1.0);
            }
            return cg.lvalues.count("gl_PointSize")
                       ? cg.lvalues["gl_PointSize"]
                       : llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 1.0);
        }
        if (strcmp(e->u.var_ref.name, "gl_CullDistance") == 0) {
            if (!cg.lvalues.count("gl_CullDistance")) {
                cg.lvalues["gl_CullDistance"] = defaultCullDistances(cg);
            }
            return cg.lvalues["gl_CullDistance"];
        }
        if (strcmp(e->u.var_ref.name, "gl_ClipDistance") == 0) {
            if (!cg.lvalues.count("gl_ClipDistance")) {
                /* Unwritten elements stay +1.0: Metal clips where an
                 * element is negative, so the default must not clip. */
                llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
                llvm::Value *arr = llvm::UndefValue::get(
                    llvm::ArrayType::get(f32, MGL_MAX_CLIP_DISTANCES));
                for (uint32_t i = 0; i < MGL_MAX_CLIP_DISTANCES; i++)
                    arr = cg.b->CreateInsertValue(
                        arr, llvm::ConstantFP::get(f32, 1.0), i);
                cg.lvalues["gl_ClipDistance"] = arr;
            }
            return cg.lvalues["gl_ClipDistance"];
        }
        if (strcmp(e->u.var_ref.name, "gl_Layer") == 0 ||
            strcmp(e->u.var_ref.name, "gl_ViewportIndex") == 0 ||
            (strcmp(e->u.var_ref.name, "gl_PrimitiveID") == 0 &&
             !cg.isTessControl && !cg.isTessEval)) {
            /* Out-variable read-back: the value last written this
             * invocation; 0 before any write (GL 4.6 §11.1.3.5/§11.1.3.6).
             * Tess stages read gl_PrimitiveID as a patch input builtin. */
            if (!cg.lvalues.count(e->u.var_ref.name)) {
                cg.lvalues[e->u.var_ref.name] = cg.b->getInt32(0);
            }
            return cg.lvalues[e->u.var_ref.name];
        }
        if (strcmp(e->u.var_ref.name, "gl_InvocationID") == 0) {
            if (cg.isGeometry && cg.geometryInvocationId)
                return cg.geometryInvocationId;
            if (!cg.invocationPos) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_InvocationID requires a TCS stage";
                return nullptr;
            }
            return cg.b->CreateExtractElement(
                cg.invocationPos, cg.b->getInt32(0));
        }
        if (strcmp(e->u.var_ref.name, "gl_PatchVerticesIn") == 0) {
            if (!cg.indirectPtr) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_PatchVerticesIn requires a tessellation stage";
                return nullptr;
            }
            /* TCS indirect: {patch_vertices, instance_count} → word0.
             * TES compute contract: {patch_id, gl_in_vertices, …} → word1.
             * Native TES patch_info: {draw_patch_vertices, tcs_out} → word1
             * (word1 falls back to draw size when there is no TCS). */
            const unsigned word = cg.isTessEval ? 1u : 0u;
            llvm::Value *p = cg.b->CreateBitCast(
                cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
            return cg.b->CreateAlignedLoad(
                cg.b->getInt32Ty(),
                cg.b->CreateGEP(cg.b->getInt32Ty(), p, cg.b->getInt32(word)),
                llvm::Align(4));
        }
        if (strcmp(e->u.var_ref.name, "gl_PrimitiveID") == 0) {
            if (cg.lvalues.count("gl_PrimitiveID"))
                return cg.lvalues["gl_PrimitiveID"];
            if (cg.isTessControl && cg.workGroupPos)
                return cg.b->CreateExtractElement(cg.workGroupPos,
                                                   cg.b->getInt32(0));
            if (cg.patchId)
                return cg.patchId;
            if (!cg.patchPos) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_PrimitiveID requires a tessellation stage";
                return nullptr;
            }
            return cg.b->CreateExtractElement(cg.patchPos,
                                               cg.b->getInt32(0));
        }
        if (strcmp(e->u.var_ref.name, "gl_PrimitiveIDIn") == 0) {
            if (!cg.isGeometry || !cg.geometryPrimitiveId) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_PrimitiveIDIn requires a geometry stage";
                return nullptr;
            }
            return cg.geometryPrimitiveId;
        }
        if (strcmp(e->u.var_ref.name, "gl_TessCoord") == 0) {
            if (!cg.tessCoord) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_TessCoord requires a TES stage";
                return nullptr;
            }
            return cg.tessCoord;
        }
        if (strcmp(e->u.var_ref.name, "gl_TessLevelOuter") == 0) {
            if (!cg.lvalues.count("gl_TessLevelOuter"))
                cg.lvalues["gl_TessLevelOuter"] = llvm::UndefValue::get(
                    llvm::ArrayType::get(llvm::Type::getFloatTy(*cg.ctx), 4));
            return cg.lvalues["gl_TessLevelOuter"];
        }
        if (strcmp(e->u.var_ref.name, "gl_TessLevelInner") == 0) {
            if (!cg.lvalues.count("gl_TessLevelInner"))
                cg.lvalues["gl_TessLevelInner"] = llvm::UndefValue::get(
                    llvm::ArrayType::get(llvm::Type::getFloatTy(*cg.ctx), 2));
            return cg.lvalues["gl_TessLevelInner"];
        }
        auto lit = locals.find(e->u.var_ref.name);
        if (lit != locals.end())
            return varValue(cg, VarSym{e->u.var_ref.name, lit->second, VarSym::LOCAL},
                            mod);
        const MGLIRSymbol *s = findSymbol(mod, e->u.var_ref.name);
        if (!s) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: unknown identifier '") +
                        e->u.var_ref.name + "' (no local slot, no symbol)";
            return nullptr;
        }
        if ((s->qualifiers & MGL_AST_Q_CONST) &&
            cg.lvalues.count(e->u.var_ref.name)) {
            /* Const values folded from global initializers above.  Non-const
             * uniforms must load from the plain pack so glUniform* updates
             * are visible (CTS indirectAddressing-case2). */
            return cg.lvalues[e->u.var_ref.name];
        }
        {
            auto amit = cg.arrayMem.find(e->u.var_ref.name);
            if (amit != cg.arrayMem.end()) {
                llvm::Type *ty = nullptr;
                auto tit = cg.arrayMemTypes.find(e->u.var_ref.name);
                if (tit != cg.arrayMemTypes.end())
                    ty = tit->second;
                else
                    ty = llvmType(typeFromIR(s->type), *cg.ctx);
                return cg.b->CreateAlignedLoad(ty, amit->second,
                                               llvm::Align(4));
            }
        }
        if (s->qualifiers & MGL_AST_Q_BUFFER)
            return emitSSBORead(cg, e, s, mod, locals);
        if (cg.isTessEval && (s->qualifiers & MGL_AST_Q_PATCH)) {
            VarSym *patch = codegenStageSymbol(
                cg, e->u.var_ref.name, VarSym::CONTROL_POINT_INPUT);
            llvm::Value *loaded = patch
                ? emitPatchVaryingLoad(cg, *patch) : nullptr;
            if (!loaded) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: unavailable TES patch input '") +
                            e->u.var_ref.name + "'";
            }
            return loaded;
        }
        if (cg.isTessControl && (s->qualifiers & MGL_AST_Q_PATCH) &&
            (s->qualifiers & MGL_AST_Q_OUT)) {
            /* Reload from patch-out buffer — SSA cache would hide other
             * invocations' barrier-ordered writes. */
            VarSym *patch = codegenStageSymbol(
                cg, e->u.var_ref.name, VarSym::OUTPUT);
            llvm::Value *loaded = patch
                ? emitPatchVaryingLoad(cg, *patch) : nullptr;
            if (!loaded) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: unavailable TCS patch output '") +
                            e->u.var_ref.name + "'";
            }
            return loaded;
        }
        VarSym v;
        v.name = s->name;
        v.type = typeFromIR(s->type);
        if (v.type.isArray()) {
            /* const array variables are SSA values in cg.lvalues; array
             * varyings (gl_FragData, gl_TexCoord) are pre-registered
             * aggregates in cg.lvalues too.  Uniform arrays (e.g. the
             * legacy gl_TextureMatrix[] / _mglClipPlane[]) fall through to
             * the BUFFER read below, which loads them from the plain
             * uniform blob at their reflection offset. */
            if (!(s->qualifiers & MGL_AST_Q_UNIFORM)) {
                return varValue(cg, VarSym{s->name, v.type,
                                           VarSym::LOCAL}, mod);
            }
        }
        if (s->qualifiers & MGL_AST_Q_UNIFORM) {
            const MGLIRType *ut = s->type;
            while (ut && ut->kind == MGLIR_TYPE_ARRAY)
                ut = ut->elem_type;
            if (ut && ut->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: atomic_uint '") +
                            s->name + "' cannot be loaded directly";
                return nullptr;
            }
            /* Opaque uniforms are Metal texture/image handles, not UBO
             * leaves.  Evaluating them as BUFFER hits emitUBOLeafLoad with
             * a null cg.bufferPtr when the shader has no plain uniforms
             * (Minecraft lightmap helper: f(sampler2D s, …)). */
            if (ut && (ut->kind == MGLIR_TYPE_SAMPLER ||
                       ut->kind == MGLIR_TYPE_IMAGE)) {
                llvm::Value *handle = samplerTexValue(cg, s->name);
                if (!handle) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: opaque uniform '") +
                                s->name + "' has no bound handle";
                    return nullptr;
                }
                return handle;
            }
            v.kind = VarSym::BUFFER;
        } else if ((s->qualifiers & MGL_AST_Q_IN) && cg.isVS) {
            v.kind = VarSym::ATTR;
        } else {
            v.kind = VarSym::VARYING;
        }
        return varValue(cg, v, mod);
    }
    case MGL_EXPR_MEMBER: {
        if (cg.isTessControl || cg.isTessEval || cg.isGeometry) {
            if (llvm::Value *pv = emitPerVertexLoad(cg, e, mod, locals))
                return pv;
            if (cg.err) return nullptr;
            if (llvm::Value *blk =
                    emitGeometryBlockLoad(cg, e, mod, locals))
                return blk;
            if (cg.err) return nullptr;
            if (llvm::Value *tb =
                    emitTessBlockMemberLoad(cg, e, mod, locals))
                return tb;
            if (cg.err) return nullptr;
        }
        /* Non-arrayed named interface-block member: `input_block.field`
         * (FS in / VS·TES out). Sema flattens these to per-member
         * VARYING symbols keyed by blockName. */
        if (e->u.member.object &&
            e->u.member.object->kind == MGL_EXPR_VAR_REF) {
            const char *inst = e->u.member.object->u.var_ref.name;
            VarSym *member = codegenBlockMember(
                cg, inst, e->u.member.field, VarSym::VARYING);
            if (!member)
                member = codegenBlockMember(
                    cg, inst, e->u.member.field, VarSym::OUTPUT);
            if (member && member->location != UINT32_MAX &&
                !member->type.isArray()) {
                return varValue(cg, *member, mod);
            }
        }
        if (const MGLIRSymbol *sb = ssboRootSym(e, mod)) {
            /* Multi-component swizzles (`.xy`) cannot be addressed as one
             * contiguous scalar in the SSBO; load the parent vector and
             * shuffle in SSA. */
            if (e->kind == MGL_EXPR_MEMBER) {
                std::vector<uint32_t> comps;
                if (swizzleIndices(e->u.member.field, &comps) &&
                    comps.size() > 1u) {
                    llvm::Value *obj =
                        emitSSBORead(cg, e->u.member.object, sb, mod, locals);
                    if (!obj || !obj->getType()->isVectorTy()) {
                        if (!cg.err) {
                            cg.err = 1;
                            cg.errmsg =
                                "codegen: SSBO multi-swizzle needs a vector";
                        }
                        return nullptr;
                    }
                    llvm::SmallVector<llvm::Constant *, 4> mask;
                    for (uint32_t i : comps)
                        mask.push_back(llvm::ConstantInt::get(
                            llvm::Type::getInt32Ty(*cg.ctx), i));
                    return cg.b->CreateShuffleVector(
                        obj, llvm::UndefValue::get(obj->getType()),
                        llvm::ConstantVector::get(mask));
                }
            }
            return emitSSBORead(cg, e, sb, mod, locals);
        }
        /* Uniform block instance member: lightmapInfo.BlockFactor, or
         * uni_block_array[N].entry (each instance-array element is a separate
         * GL uniform block and therefore a separate Metal buffer argument). */
        {
            const MGLExpr *chain[16];
            uint32_t chain_len = 0;
            const MGLExpr *rootIndexExpr = nullptr;
            const MGLIRSymbol *ov = blockChainRoot(e, chain, &chain_len,
                                                   &rootIndexExpr, mod);
            const char *objName = (ov && ov->name) ? ov->name : nullptr;
            /* Locals / parameters shadow flattened UBO member names. */
            if (objName && locals.find(objName) != locals.end())
                ov = nullptr;
            /* Flattened anonymous-block members carry block_name; the Metal
             * buffer is keyed by the block, not the member.  Keep array
             * wrappers on flattened members (`S s[N]`) so `s[i].f` walks
             * array_stride — only peel arrays for true block-instance
             * arrays (handled via rootIndex). */
            const char *bufName =
                (ov && ov->block_name) ? ov->block_name : objName;
            const MGLIRType *ubStruct = nullptr;
            uint32_t startOff = 0u;
            if (ov) {
                if (ov->block_name) {
                    ubStruct = ov->type;
                    if (ov->offset != UINT32_MAX)
                        startOff = ov->offset;
                } else if (ov->type && ov->type->kind == MGLIR_TYPE_ARRAY &&
                           ov->type->elem_type) {
                    ubStruct = ov->type->elem_type;
                } else {
                    ubStruct = ov->type;
                }
            }
            const MGLIRType *structGate = ubStruct;
            while (structGate && structGate->kind == MGLIR_TYPE_ARRAY)
                structGate = structGate->elem_type;
            if (ov && !ov->is_function &&
                (ov->qualifiers & MGL_AST_Q_UNIFORM) &&
                structGate && structGate->kind == MGLIR_TYPE_STRUCT &&
                structGate->member_count > 0) {
                /* Interface blocks / anonymous-block members → UBO Metal
                 * buffers (keyed by block_name). Named struct uniforms →
                 * plain pack at bufferOffsets. */
                llvm::Value *base = nullptr;
                uint32_t plainOff = startOff;
                if (ov->is_interface_block || ov->block_name) {
                if (rootIndexExpr) {
                    /* Instance array: each element binds its own device
                     * buffer; pick it through the entry alloca. */
                    auto slotIt = cg.resources.uboElemSlot.find(objName);
                    auto tyIt = cg.resources.uboElemArrTy.find(objName);
                    if (slotIt == cg.resources.uboElemSlot.end() ||
                        tyIt == cg.resources.uboElemArrTy.end()) {
                        cg.err = 1;
                        cg.errmsg =
                            std::string("codegen: uniform block array '") +
                            objName + "' has no element buffers";
                        return nullptr;
                    }
                    llvm::Value *elemIndex =
                        emitExpr(cg, rootIndexExpr->u.index.index, mod,
                                 locals);
                    if (!elemIndex) return nullptr;
                    elemIndex = coerceScalar(cg, elemIndex,
                                             MGLIR_SCALAR_UINT);
                    /* Out-of-range dynamic indices are undefined in GLSL;
                     * clamp so a bad runtime index cannot select a wild
                     * buffer pointer from the element alloca. */
                    {
                        uint32_t elemCount =
                            ov->type->kind == MGLIR_TYPE_ARRAY &&
                                    ov->type->array_size > 0
                                ? ov->type->array_size
                                : 1u;
                        elemIndex = cg.b->CreateBinaryIntrinsic(
                            llvm::Intrinsic::umax,
                            elemIndex,
                            cg.b->getInt32(0));
                        elemIndex = cg.b->CreateBinaryIntrinsic(
                            llvm::Intrinsic::umin,
                            elemIndex,
                            cg.b->getInt32(elemCount - 1u));
                    }
                    llvm::Value *gep = cg.b->CreateGEP(
                        tyIt->second, slotIt->second,
                        {cg.b->getInt64(0),
                         cg.b->CreateZExt(elemIndex,
                                          cg.b->getInt64Ty())});
                    base = cg.b->CreateLoad(
                        llvm::Type::getInt8Ty(*cg.ctx)->getPointerTo(2),
                        gep);
                } else {
                    base = bufName && cg.resources.uboPtrs.count(bufName)
                               ? cg.resources.uboPtrs[bufName]
                               : nullptr;
                }
                if (!base) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: uniform block '") +
                                (bufName ? bufName : "?") +
                                "' has no device buffer";
                    return nullptr;
                }
                } else {
                    if (!cg.bufferPtr || !objName ||
                        !cg.bufferOffsets.count(objName)) {
                        cg.err = 1;
                        cg.errmsg =
                            std::string("codegen: plain uniform struct '") +
                            (objName ? objName : "?") +
                            "' has no packed offset";
                        return nullptr;
                    }
                    base = cg.bufferPtr;
                    plainOff = cg.bufferOffsets[objName] + startOff;
                    if (rootIndexExpr) {
                        /* Array of named struct uniforms in the plain pack. */
                        llvm::Value *elemIndex =
                            emitExpr(cg, rootIndexExpr->u.index.index, mod,
                                     locals);
                        if (!elemIndex) return nullptr;
                        elemIndex = coerceScalar(cg, elemIndex,
                                                 MGLIR_SCALAR_INT);
                        uint32_t stride =
                            ov->type->kind == MGLIR_TYPE_ARRAY
                                ? (uint32_t)ov->type->layout.array_stride
                                : 0u;
                        uint32_t elemCount =
                            ov->type->kind == MGLIR_TYPE_ARRAY &&
                                    ov->type->array_size > 0
                                ? ov->type->array_size
                                : 1u;
                        /* OOB dynamic indices are undefined in GLSL; clamp
                         * so a wild index cannot GEP past the plain pack
                         * (AUDIT-017, same policy as SSBO/UBO). */
                        llvm::Value *idx64 =
                            cg.b->CreateSExt(elemIndex, cg.b->getInt64Ty());
                        idx64 = cg.b->CreateBinaryIntrinsic(
                            llvm::Intrinsic::umin, idx64,
                            cg.b->getInt64(elemCount - 1u));
                        llvm::Value *byte = cg.b->CreateMul(
                            idx64, cg.b->getInt64(stride));
                        base = cg.b->CreateGEP(cg.b->getInt8Ty(), base,
                                               byte);
                    }
                }
                return emitBlockMemberChain(cg, e, base, ubStruct,
                                            bufName ? bufName : objName, mod,
                                            locals, plainOff);
            }
        }
        /* Local / temporary struct field access (e.g. S.member after an
         * initializer-list desugar to S(...)). */
        if (const MGLIRType *objTy =
                exprIRType(cg, e->u.member.object, mod, locals)) {
            while (objTy->kind == MGLIR_TYPE_ARRAY && objTy->elem_type)
                objTy = objTy->elem_type;
            if (objTy->kind == MGLIR_TYPE_STRUCT) {
                for (uint32_t i = 0; i < objTy->member_count; i++) {
                    if (objTy->member_names[i] &&
                        strcmp(objTy->member_names[i],
                               e->u.member.field) == 0) {
                        llvm::Value *obj =
                            emitExpr(cg, e->u.member.object, mod, locals);
                        if (!obj) return nullptr;
                        auto *sty =
                            llvm::dyn_cast<llvm::StructType>(obj->getType());
                        if (!sty || i >= sty->getNumElements()) {
                            cg.err = 1;
                            cg.errmsg = std::string("codegen: member '") +
                                        e->u.member.field +
                                        "' on non-matching struct value";
                            return nullptr;
                        }
                        return cg.b->CreateExtractValue(obj, i);
                    }
                }
                cg.err = 1;
                cg.errmsg = std::string("codegen: unknown member '") +
                            e->u.member.field + "'";
                return nullptr;
            }
        }
        /* Struct member of a loaded aggregate (shared Data a[N]; a[i].f). */
        if (const MGLIRType *ot =
                exprIRType(cg, e->u.member.object, mod, locals)) {
            while (ot->kind == MGLIR_TYPE_ARRAY && ot->elem_type)
                ot = ot->elem_type;
            if (ot->kind == MGLIR_TYPE_STRUCT) {
                llvm::Value *obj =
                    emitExpr(cg, e->u.member.object, mod, locals);
                if (!obj)
                    return nullptr;
                if (!obj->getType()->isStructTy()) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: member '") +
                                e->u.member.field +
                                "' expected a struct value";
                    return nullptr;
                }
                for (uint32_t i = 0; i < ot->member_count; i++) {
                    if (ot->member_names[i] &&
                        strcmp(ot->member_names[i], e->u.member.field) == 0)
                        return cg.b->CreateExtractValue(obj, i);
                }
                cg.err = 1;
                cg.errmsg = std::string("codegen: unknown member '") +
                            e->u.member.field + "'";
                return nullptr;
            }
        }
        /* Swizzle only in M1. */
        std::vector<uint32_t> idx;
        if (!swizzleIndices(e->u.member.field, &idx)) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: '") +
                        (e->u.member.field ? e->u.member.field : "?") +
                        "' is not a valid swizzle";
            return nullptr;
        }
        llvm::Value *obj = emitExpr(cg, e->u.member.object, mod, locals);
        if (!obj) return nullptr;
        if (!obj->getType()->isVectorTy() &&
            !obj->getType()->isFloatingPointTy() &&
            !obj->getType()->isIntegerTy()) {
            /* Member access on a non-vector (e.g. a struct-typed member
             * of a uniform block, whose aggregate reads are not wired
             * yet): fail with a diagnostic instead of an invalid
             * ExtractElement on an aggregate (SIGSEGV in LLVM). */
            cg.err = 1;
            cg.errmsg = std::string("codegen: member '") +
                        e->u.member.field +
                        "' of a non-vector value is not supported";
            return nullptr;
        }
        return emitSwizzleValue(cg, obj, idx);
    }
    case MGL_EXPR_INDEX: {
        /* Matrix[i] yields a column vector (GLSL 4.60 5.5), vector[i] a
         * component; the index may be a constant or a runtime value. */
        if (llvm::Value *tessBlockElem =
                emitTessBlockArrayLoad(cg, e, mod, locals))
            return tessBlockElem;
        if (cg.err) return nullptr;
        if (llvm::Value *blockElem =
                emitGeometryBlockArrayLoad(cg, e, mod, locals))
            return blockElem;
        if (cg.err) return nullptr;
        if (e->u.index.object && e->u.index.object->kind == MGL_EXPR_VAR_REF) {
            const char *an = e->u.index.object->u.var_ref.name;
            VarSym *patchArr = nullptr;
            if (cg.isTessControl)
                patchArr = codegenStageSymbol(cg, an, VarSym::OUTPUT);
            else if (cg.isTessEval)
                patchArr = codegenStageSymbol(
                    cg, an, VarSym::CONTROL_POINT_INPUT);
            if (patchArr && patchArr->isPatch && patchArr->type.isArray()) {
                llvm::Value *idx =
                    emitExpr(cg, e->u.index.index, mod, locals);
                if (!idx) return nullptr;
                llvm::Value *loaded =
                    emitPatchArrayElementLoad(cg, *patchArr, idx);
                if (!loaded) {
                    cg.err = 1;
                    cg.errmsg = "codegen: unavailable patch array element load";
                }
                return loaded;
            }
        }
        if (llvm::Value *stageValue =
                emitTessStageArrayLoad(cg, e, mod, locals))
            return stageValue;
        if (cg.err) return nullptr;
        if (const MGLIRSymbol *sb = ssboRootSym(e, mod))
            return emitSSBORead(cg, e, sb, mod, locals);
        /* Uniform-block array/vector indexing must stay on the block chain
         * path so std140 array_stride is applied.  Falling through to
         * load-whole-array + ExtractValue packs elements tightly and
         * mis-reads ivec2/vec2 arrays (stride 8 instead of 16). */
        {
            const MGLExpr *chain[16];
            uint32_t chain_len = 0;
            const MGLExpr *rootIndexExpr = nullptr;
            const MGLIRSymbol *ov = blockChainRoot(e, chain, &chain_len,
                                                   &rootIndexExpr, mod);
            const char *objName = (ov && ov->name) ? ov->name : nullptr;
            if (objName && locals.find(objName) != locals.end())
                ov = nullptr;
            const char *bufName =
                (ov && ov->block_name) ? ov->block_name : objName;
            const MGLIRType *ubStruct = nullptr;
            uint32_t startOff = 0u;
            if (ov) {
                if (ov->block_name) {
                    ubStruct = ov->type;
                    if (ov->offset != UINT32_MAX)
                        startOff = ov->offset;
                } else if (ov->type && ov->type->kind == MGLIR_TYPE_ARRAY &&
                           ov->type->elem_type) {
                    ubStruct = ov->type->elem_type;
                } else {
                    ubStruct = ov->type;
                }
            }
            const MGLIRType *structGate = ubStruct;
            while (structGate && structGate->kind == MGLIR_TYPE_ARRAY)
                structGate = structGate->elem_type;
            if (ov && !ov->is_function &&
                (ov->qualifiers & MGL_AST_Q_UNIFORM) &&
                structGate && structGate->kind == MGLIR_TYPE_STRUCT &&
                structGate->member_count > 0) {
                llvm::Value *base = nullptr;
                uint32_t plainOff = startOff;
                if (ov->is_interface_block || ov->block_name) {
                if (rootIndexExpr) {
                    auto slotIt = cg.resources.uboElemSlot.find(objName);
                    auto tyIt = cg.resources.uboElemArrTy.find(objName);
                    if (slotIt == cg.resources.uboElemSlot.end() ||
                        tyIt == cg.resources.uboElemArrTy.end()) {
                        cg.err = 1;
                        cg.errmsg =
                            std::string("codegen: uniform block array '") +
                            objName + "' has no element slots";
                        return nullptr;
                    }
                    llvm::Value *elemIndex =
                        emitExpr(cg, rootIndexExpr->u.index.index, mod,
                                 locals);
                    if (!elemIndex) return nullptr;
                    llvm::Value *gep = cg.b->CreateInBoundsGEP(
                        tyIt->second, slotIt->second,
                        {cg.b->getInt64(0),
                         cg.b->CreateZExt(elemIndex,
                                          cg.b->getInt64Ty())});
                    base = cg.b->CreateLoad(
                        llvm::Type::getInt8Ty(*cg.ctx)->getPointerTo(2),
                        gep);
                } else {
                    base = bufName && cg.resources.uboPtrs.count(bufName)
                               ? cg.resources.uboPtrs[bufName]
                               : nullptr;
                }
                if (!base) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: uniform block '") +
                                (bufName ? bufName : "?") +
                                "' has no device buffer";
                    return nullptr;
                }
                } else {
                    if (!cg.bufferPtr || !objName ||
                        !cg.bufferOffsets.count(objName)) {
                        cg.err = 1;
                        cg.errmsg =
                            std::string("codegen: plain uniform struct '") +
                            (objName ? objName : "?") +
                            "' has no packed offset";
                        return nullptr;
                    }
                    base = cg.bufferPtr;
                    plainOff = cg.bufferOffsets[objName] + startOff;
                    if (rootIndexExpr) {
                        llvm::Value *elemIndex =
                            emitExpr(cg, rootIndexExpr->u.index.index, mod,
                                     locals);
                        if (!elemIndex) return nullptr;
                        elemIndex = coerceScalar(cg, elemIndex,
                                                 MGLIR_SCALAR_INT);
                        uint32_t stride =
                            ov->type->kind == MGLIR_TYPE_ARRAY
                                ? (uint32_t)ov->type->layout.array_stride
                                : 0u;
                        uint32_t elemCount =
                            ov->type->kind == MGLIR_TYPE_ARRAY &&
                                    ov->type->array_size > 0
                                ? ov->type->array_size
                                : 1u;
                        /* AUDIT-017 store path: clamp like the load path. */
                        llvm::Value *idx64 =
                            cg.b->CreateSExt(elemIndex, cg.b->getInt64Ty());
                        idx64 = cg.b->CreateBinaryIntrinsic(
                            llvm::Intrinsic::umin, idx64,
                            cg.b->getInt64(elemCount - 1u));
                        llvm::Value *byte = cg.b->CreateMul(
                            idx64, cg.b->getInt64(stride));
                        base = cg.b->CreateGEP(cg.b->getInt8Ty(), base,
                                               byte);
                    }
                }
                return emitBlockMemberChain(cg, e, base, ubStruct,
                                            bufName ? bufName : objName, mod,
                                            locals, plainOff);
            }
        }
        /* Anonymous UBO member: `var[i]` where `var` was flattened out of
         * `uniform Block { T var[N]; }`.  Must apply array_stride /
         * matrix_stride — loading the whole aggregate then ExtractValue
         * packs float/vec2/mat2 tightly and mis-reads std140.
         * Skip when the name is a function parameter / local — those
         * shadow flattened block members (CTS compare_mat*(a,b) vs UBO
         * members also named a/b). */
        if (e->u.index.object &&
            e->u.index.object->kind == MGL_EXPR_VAR_REF) {
            const char *aname = e->u.index.object->u.var_ref.name;
            if (locals.find(aname) == locals.end()) {
            const MGLIRSymbol *bs = findSymbol(mod, aname);
            if (bs && bs->block_name && !bs->is_function &&
                (bs->qualifiers & MGL_AST_Q_UNIFORM) && bs->type) {
                llvm::Value *base = cg.resources.uboPtrs.count(bs->block_name)
                                        ? cg.resources.uboPtrs[bs->block_name]
                                        : nullptr;
                if (!base) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: uniform block '") +
                                bs->block_name + "' has no device buffer";
                    return nullptr;
                }
                uint32_t moff = bs->offset != UINT32_MAX ? bs->offset : 0u;
                llvm::Value *idxVal =
                    emitExpr(cg, e->u.index.index, mod, locals);
                if (!idxVal) return nullptr;
                idxVal = coerceScalar(cg, idxVal, MGLIR_SCALAR_INT);
                llvm::Value *i64 =
                    cg.b->CreateSExt(idxVal, cg.b->getInt64Ty());
                if (bs->type->kind == MGLIR_TYPE_ARRAY &&
                    bs->type->elem_type) {
                    uint32_t stride = bs->type->layout.array_stride;
                    if (stride == 0) {
                        cg.err = 1;
                        cg.errmsg =
                            std::string("codegen: anonymous UBO array '") +
                            aname + "' has no array_stride";
                        return nullptr;
                    }
                    llvm::Value *byte = cg.b->CreateMul(
                        i64, cg.b->getInt64(stride));
                    llvm::Value *off = cg.b->CreateAdd(
                        cg.b->getInt64(moff), byte);
                    const MGLIRType *elem = bs->type->elem_type;
                    return emitUBOLeafLoad(cg, base, off, elem,
                                           typeFromIR(elem));
                }
                if (bs->type->kind == MGLIR_TYPE_MATRIX) {
                    MType vt = typeFromIR(bs->type);
                    llvm::Value *mat = emitUBOMatrixLoad(
                        cg, base, cg.b->getInt64(moff), bs->type, vt);
                    llvm::Value *col = emitIndexValue(cg, mat, vt, idxVal);
                    if (!col) {
                        cg.err = 1;
                        cg.errmsg =
                            "codegen: indexing anonymous UBO matrix failed";
                        return nullptr;
                    }
                    return col;
                }
            }
            /* Plain default-block uniform array: `uniform T arr[N]; arr[i]`.
             * Address element `i` directly in cg.bufferPtr instead of loading
             * all N elements into an SSA aggregate and extracting one (which
             * turns a loop over a[1024] into 1M loads and triggers AGX GPU
             * timeout). */
            if (bs && !bs->block_name && !bs->is_function &&
                (bs->qualifiers & MGL_AST_Q_UNIFORM) && bs->type &&
                bs->type->kind == MGLIR_TYPE_ARRAY && bs->type->elem_type &&
                cg.bufferPtr && cg.bufferOffsets.count(aname)) {
                uint32_t stride = 0u;
                auto sit = cg.bufferStrides.find(aname);
                if (sit != cg.bufferStrides.end() && sit->second > 0u)
                    stride = sit->second;
                if (!stride)
                    stride = bs->type->layout.array_stride;
                if (!stride && bs->type->elem_type)
                    stride = bs->type->elem_type->layout.size;
                if (stride > 0u) {
                    llvm::Value *idxVal =
                        emitExpr(cg, e->u.index.index, mod, locals);
                    if (!idxVal) return nullptr;
                    idxVal = coerceScalar(cg, idxVal, MGLIR_SCALAR_INT);
                    llvm::Value *i64 =
                        cg.b->CreateSExt(idxVal, cg.b->getInt64Ty());
                    if (bs->type->array_size > 0u) {
                        i64 = cg.b->CreateBinaryIntrinsic(
                            llvm::Intrinsic::umin, i64,
                            cg.b->getInt64((uint64_t)bs->type->array_size - 1u));
                    }
                    uint32_t baseOff = cg.bufferOffsets[aname];
                    llvm::Value *off = cg.b->CreateAdd(
                        cg.b->getInt64(baseOff),
                        cg.b->CreateMul(i64, cg.b->getInt64(stride)));
                    const MGLIRType *elem = bs->type->elem_type;
                    return emitUBOLeafLoad(cg, cg.bufferPtr, off, elem,
                                           typeFromIR(elem));
                }
            }
            }
        }
        const MGLExpr *idxE = e->u.index.index;
        if (cg.isTessEval && e->u.index.object &&
            e->u.index.object->kind == MGL_EXPR_VAR_REF) {
            const char *name = e->u.index.object->u.var_ref.name;
            auto field = cg.controlPointFields.find(name);
            if (field != cg.controlPointFields.end()) {
                llvm::Value *idx = emitExpr(cg, idxE, mod, locals);
                if (!idx) return nullptr;
                idx = coerceScalar(cg, idx, MGLIR_SCALAR_UINT);
                if (cg.isTESCompute || cg.isTESVertex) {
                    /* isolines/point-mode kernel and the render-vertex
                     * expansion: control-point varying fields live in the
                     * stage_in records (VS/TCS output layout), not in the
                     * Metal control-point function.  The render-vertex path
                     * receives that same record stream in slot 30 (gl_in) and
                     * its patch id from the contract buffer, exactly like the
                     * compute expansion. */
                    if (!cg.stageInPtr || !cg.indirectPtr || !cg.patchId) {
                        cg.err = 1;
                        cg.errmsg = "TES AIR codegen: shared control-point "
                                    "buffer is unavailable";
                        return nullptr;
                    }
                    llvm::Value *patchInfo = cg.b->CreateBitCast(
                        cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
                    llvm::Value *verticesPerPatch = cg.b->CreateAlignedLoad(
                        cg.b->getInt32Ty(),
                        cg.b->CreateGEP(cg.b->getInt32Ty(), patchInfo,
                                        cg.b->getInt32(1)),
                        llvm::Align(4));
                    llvm::Value *flat = cg.b->CreateAdd(
                        cg.b->CreateMul(cg.patchId, verticesPerPatch), idx);
                    VarSym *sym =
                        codegenStageSymbol(cg, name, VarSym::CONTROL_POINT_INPUT);
                    if (!sym || sym->location == UINT32_MAX) {
                        cg.err = 1;
                        cg.errmsg = "TES AIR codegen: control-point varying "
                                    "has no location";
                        return nullptr;
                    }
                    llvm::Value *off = cg.b->CreateAdd(
                        cg.b->CreateMul(
                            cg.b->CreateZExt(flat, cg.b->getInt64Ty()),
                            cg.b->getInt64(cg.stageInStride)),
                        cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE +
                                       (uint64_t)sym->location * 16u));
                    llvm::Value *p = cg.b->CreateGEP(
                        cg.b->getInt8Ty(), cg.stageInPtr, off);
                    llvm::Type *ty = llvmType(sym->type, *cg.ctx);
                    llvm::Type *loadTy = ty;
                    if (varyingNeedsFloatRecordCarrier(sym->type))
                        loadTy = llvmType(floatCarrierType(sym->type),
                                          *cg.ctx);
                    p = cg.b->CreateBitCast(p, loadTy->getPointerTo(1));
                    llvm::Value *v =
                        cg.b->CreateAlignedLoad(loadTy, p, llvm::Align(4));
                    if (varyingNeedsFloatRecordCarrier(sym->type))
                        v = decodeFloatCarrier(cg, v, sym->type.scalar, ty);
                    return v;
                }
                /* The Metal control-point function only exists for the
                 * non-compute, non-render-vertex TES codegen.  The sibling
                 * paths at 2807 / 2878 check for it; this one did not, so a
                 * TES-vertex program that indexed gl_in[i].<field> built a
                 * CallInst against a null callee and crashed inside LLVM's
                 * type accessors (reachable once point-mode geometry
                 * expansion got its correct point topology and the stage
                 * actually compiled). */
                if (!cg.controlPointGetter || !cg.patchControlPtr) {
                    cg.err = 1;
                    cg.errmsg = "TES AIR codegen: control-point getter is "
                                "unavailable for this tessellation path";
                    return nullptr;
                }
                llvm::Value *record = cg.b->CreateCall(
                    cg.controlPointGetter, {idx, cg.patchControlPtr});
                VarSym *cpSym =
                    codegenStageSymbol(cg, name, VarSym::CONTROL_POINT_INPUT);
                return extractControlPointField(
                    cg, record, field->second,
                    cpSym ? cpSym->type : MType{});
            }
        }
        bool constIdx = idxE->kind == MGL_EXPR_LITERAL &&
                        (idxE->u.literal.base == MGL_AST_TYPE_INT ||
                         idxE->u.literal.base == MGL_AST_TYPE_UINT);
        MType bt = exprType(cg, e->u.index.object, mod, locals);
        /* Memory-backed scalar arrays: GEP + load (avoid SSA [N x float]). */
        if (e->u.index.object->kind == MGL_EXPR_VAR_REF) {
            const char *an = e->u.index.object->u.var_ref.name;
            auto amit = cg.arrayMem.find(an ? an : "");
            if (amit != cg.arrayMem.end()) {
                llvm::Value *idx = emitExpr(cg, idxE, mod, locals);
                if (!idx) return nullptr;
                llvm::Value *ep =
                    arrayMemGEP(cg, an, amit->second, idx);
                llvm::Type *arrTy = cg.arrayMemTypes[an];
                auto *aty = llvm::cast<llvm::ArrayType>(arrTy);
                return cg.b->CreateAlignedLoad(aty->getElementType(), ep,
                                               llvm::Align(4));
            }
        }
        llvm::Value *obj = emitExpr(cg, e->u.index.object, mod, locals);
        if (!obj) return nullptr;
        if (constIdx) {
            uint32_t i = (uint32_t)idxE->u.literal.value;
            if (bt.isArray() || obj->getType()->isArrayTy()) {
                auto *arrayTy = llvm::dyn_cast<llvm::ArrayType>(obj->getType());
                if (!arrayTy || i >= arrayTy->getNumElements()) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: array index ") +
                                std::to_string(i) + " out of range";
                    return nullptr;
                }
                return cg.b->CreateExtractValue(obj, i);
            }
            if (bt.isMatrix()) {
                if (i >= bt.cols || !obj->getType()->isArrayTy()) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: column index ") +
                                std::to_string(i) + " out of range";
                    return nullptr;
                }
                return cg.b->CreateExtractValue(obj, i);
            }
            if (obj->getType()->isVectorTy()) {
                return cg.b->CreateExtractElement(obj,
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), i));
            }
        } else {
            llvm::Value *idx = emitExpr(cg, idxE, mod, locals);
            if (!idx) return nullptr;
            llvm::Value *res = emitIndexValue(cg, obj, bt, idx);
            if (res) return res;
        }
        cg.err = 1;
        cg.errmsg = std::string("codegen: indexing this type is not "
                                "implemented in M1");
        return nullptr;
    }
    case MGL_EXPR_CALL: {
        const char *name = e->u.call.name;
        {
            llvm::Value *handled = nullptr;
            if (emitCallArrayLength(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallGeometryStream(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallConstructors(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallDerivativeBuiltins(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *mb = emitMathBuiltin(cg, e, name, mod, locals);
            if (mb) return mb;
        }
        {
            /* floatBitsToInt/Uint and intBitsToFloat/uintBitsToFloat are
             * pure bitcasts between float and 32-bit int representations. */
            if (strcmp(name, "floatBitsToInt") == 0 ||
                strcmp(name, "floatBitsToUint") == 0 ||
                strcmp(name, "intBitsToFloat") == 0 ||
                strcmp(name, "uintBitsToFloat") == 0) {
                if (e->u.call.arg_count != 1) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: '") + name +
                                "' expects 1 argument";
                    return nullptr;
                }
                llvm::Value *a0 =
                    emitExpr(cg, e->u.call.args[0], mod, locals);
                if (!a0) return nullptr;
                bool toInt = name[0] == 'f';
                llvm::Type *src = a0->getType();
                auto i32 = [&] { return llvm::Type::getInt32Ty(*cg.ctx); };
                auto f32 = [&] { return llvm::Type::getFloatTy(*cg.ctx); };
                llvm::Type *dst;
                if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(src)) {
                    dst = toInt ? (llvm::Type *)llvm::FixedVectorType::get(
                                      i32(), vt->getNumElements())
                                : (llvm::Type *)llvm::FixedVectorType::get(
                                      f32(), vt->getNumElements());
                } else {
                    dst = toInt ? (llvm::Type *)i32() : (llvm::Type *)f32();
                }
                return cg.b->CreateBitCast(a0, dst);
            }
        }
        /* Storage-image ops: texture handle, no sampler.  GL 1D / 1D_ARRAY
         * are Metal-backed as 2D / 2D_ARRAY (height or y = 0). */
        if (strcmp(name, "barrier") == 0) {
            /* GLSL barrier(): TCS patch invocations / CS workgroup threads.
             * TCS dispatch is one Metal threadgroup per patch, so map to
             * threadgroup_barrier(mem_device | mem_threadgroup) —
             * air.wg.barrier(flags, scope) with flags=1|2 (device|TG). */
            if (e->u.call.arg_count != 0) {
                cg.err = 1;
                cg.errmsg = "codegen: barrier() takes no arguments";
                return nullptr;
            }
            /* Cross-invocation image/shared writes become visible here —
             * drop same-invocation imageStore forwarding (A3). */
            cg.imageStoreFwd.clear();
            llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
            llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
            callAirFn(cg, "air.wg.barrier", voidTy,
                      {llvm::ConstantInt::get(i32, 3),
                       llvm::ConstantInt::get(i32, 1)});
            return cg.b->getInt32(0);
        }
        /* GL_ARB_shader_group_vote / GLSL 4.60 §8.18 → Metal simd_*. */
        {
            const char *voteName = name;
            char voteBuf[64];
            size_t nlen = strlen(name);
            if (nlen > 3 && nlen - 3 < sizeof(voteBuf) &&
                strcmp(name + nlen - 3, "ARB") == 0) {
                memcpy(voteBuf, name, nlen - 3);
                voteBuf[nlen - 3] = '\0';
                voteName = voteBuf;
            }
            int isAny = strcmp(voteName, "anyInvocation") == 0;
            int isAll = strcmp(voteName, "allInvocations") == 0;
            int isEq = strcmp(voteName, "allInvocationsEqual") == 0;
            if (isAny || isAll || isEq) {
                if (e->u.call.arg_count != 1) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: ") + name +
                                " expects 1 argument";
                    return nullptr;
                }
                llvm::Value *v =
                    emitExpr(cg, e->u.call.args[0], mod, locals);
                if (!v) return nullptr;
                if (!v->getType()->isIntegerTy(1))
                    v = cg.b->CreateICmpNE(
                        v, llvm::Constant::getNullValue(v->getType()));
                llvm::Type *i1 = cg.b->getInt1Ty();
                if (isAny)
                    return callAirFn(cg, "air.simd_any", i1, {v});
                if (isAll)
                    return callAirFn(cg, "air.simd_all", i1, {v});
                /* allInvocationsEqual(v) ⇔ all(v) ∨ all(!v). */
                llvm::Value *allT =
                    callAirFn(cg, "air.simd_all", i1, {v});
                llvm::Value *allF = callAirFn(
                    cg, "air.simd_all", i1, {cg.b->CreateNot(v)});
                return cg.b->CreateOr(allT, allF);
            }
        }
        if (strcmp(name, "ballotARB") == 0) {
            if (e->u.call.arg_count != 1) {
                cg.err = 1;
                cg.errmsg = "codegen: ballotARB expects 1 argument";
                return nullptr;
            }
            llvm::Value *predicate =
                emitExpr(cg, e->u.call.args[0], mod, locals);
            if (!predicate) return nullptr;
            if (!predicate->getType()->isIntegerTy(1))
                predicate = cg.b->CreateICmpNE(
                    predicate, llvm::Constant::getNullValue(predicate->getType()));
            return callAirSIMDFn(cg, "air.simd_ballot.i64",
                                 cg.b->getInt64Ty(), {predicate});
        }
        if (llvm::Value *sg =
                emitSubgroupKHR(cg, e, name, mod, locals))
            return sg;
        if (cg.err) return nullptr;
        if (strcmp(name, "readInvocationARB") == 0 ||
            strcmp(name, "readFirstInvocationARB") == 0) {
            const bool first = strcmp(name, "readFirstInvocationARB") == 0;
            if (e->u.call.arg_count != (first ? 1u : 2u)) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: ") + name +
                            " has invalid argument count";
                return nullptr;
            }
            llvm::Value *value =
                emitExpr(cg, e->u.call.args[0], mod, locals);
            if (!value) return nullptr;
            llvm::Value *lane = nullptr;
            if (!first) {
                lane = emitExpr(cg, e->u.call.args[1], mod, locals);
                if (!lane) return nullptr;
                lane = cg.b->CreateZExtOrTrunc(lane, cg.b->getInt16Ty());
            }
            auto readOne = [&](llvm::Value *component) -> llvm::Value * {
                const char *suffix = nullptr;
                if (component->getType()->isFloatTy()) suffix = ".f32";
                else if (component->getType()->isIntegerTy(32)) suffix = ".u.i32";
                if (!suffix) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: ") + name +
                                " requires float/int/uint scalar or vector values";
                    return nullptr;
                }
                std::string intrinsic = first
                    ? std::string("air.simd_broadcast_first") + suffix
                    : std::string("air.simd_shuffle") + suffix;
                component = cg.b->CreateFreeze(component);
                return first
                    ? callAirSIMDFn(cg, intrinsic.c_str(), component->getType(),
                                    {component})
                    : callAirSIMDFn(cg, intrinsic.c_str(), component->getType(),
                                    {component, lane});
            };
            if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(value->getType())) {
                llvm::Value *result = llvm::UndefValue::get(value->getType());
                for (unsigned i = 0; i < vt->getNumElements(); ++i) {
                    llvm::Value *component = cg.b->CreateExtractElement(value, i);
                    component = readOne(component);
                    if (!component) return nullptr;
                    result = cg.b->CreateInsertElement(result, component, i);
                }
                return result;
            }
            return readOne(value);
        }
        if (strcmp(name, "memoryBarrier") == 0 ||
            strcmp(name, "memoryBarrierAtomicCounter") == 0 ||
            strcmp(name, "memoryBarrierBuffer") == 0 ||
            strcmp(name, "memoryBarrierShared") == 0 ||
            strcmp(name, "memoryBarrierImage") == 0 ||
            strcmp(name, "groupMemoryBarrier") == 0) {
            /* Map GLSL memoryBarrier* to air.wg.barrier mem flags:
             * 1=device, 2=threadgroup, 4=texture (MSL mem_flags). */
            if (e->u.call.arg_count != 0) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: '") + name +
                            "' takes no arguments";
                return nullptr;
            }
            unsigned flags = 0u;
            if (strcmp(name, "memoryBarrierShared") == 0 ||
                strcmp(name, "groupMemoryBarrier") == 0)
                flags = 2u;
            else if (strcmp(name, "memoryBarrierBuffer") == 0 ||
                     strcmp(name, "memoryBarrierAtomicCounter") == 0)
                flags = 1u;
            else if (strcmp(name, "memoryBarrierImage") == 0)
                flags = 4u;
            else
                flags = 1u | 2u | 4u;
            /* Invalidate imageStore→imageLoad SSA forwarding across any
             * memory barrier (incl. FS path that emits no wg.barrier). */
            cg.imageStoreFwd.clear();
            /* air.wg.barrier is a threadgroup op (CS / TCS / GS kernels).
             * GLSL memoryBarrier in VS/FS is a memory fence, not a workgroup
             * barrier; emitting wg.barrier in raster AIR is illegal on Metal. */
            if (cg.isCompute || cg.isTessControl || cg.isGeometry ||
                cg.isTESCompute) {
                llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
                llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
                callAirFn(cg, "air.wg.barrier", voidTy,
                          {llvm::ConstantInt::get(i32, flags),
                           llvm::ConstantInt::get(i32, 1)});
            }
            return cg.b->getInt32(0);
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallImageAtomic(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallImageLoadStore(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallTexelFetch(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallTextureQuery(cg, e, name, mod, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallSparseTexture(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallTextureSample(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallAtomicCounter(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallSsboAtomic(cg, e, name, mod, locals, &handled))
                return handled;
        }
        {
            llvm::Value *handled = nullptr;
            if (emitCallUserFunction(cg, e, name, mod, locals, &handled))
                return handled;
        }
        return emitCallUnimplemented(cg, e, name, mod);
    }
    case MGL_EXPR_UNARY: {
        llvm::Value *v = emitExpr(cg, e->u.unary.operand, mod, locals);
        if (!v) return nullptr;
        switch (e->u.unary.op) {
        case MGL_OP_INC:
        case MGL_OP_DEC: {
            MType ot = exprType(cg, e->u.unary.operand, mod, locals);
            llvm::Value *nv =
                stepIncDec(cg, v, ot, e->u.unary.op == MGL_OP_INC);
            if (!nv) return nullptr;
            if (!emitLValueWrite(cg, e->u.unary.operand, nv, mod, locals))
                return nullptr;
            return e->u.unary.prefix ? nv : v;
        }
        case MGL_OP_ADD:
            return v;
        case MGL_OP_SUB:
            return v->getType()->isFPOrFPVectorTy() ? cg.b->CreateFNeg(v)
                                                    : cg.b->CreateNeg(v);
        case MGL_OP_NOT:
        case MGL_OP_BNOT:
            return cg.b->CreateNot(v);
        default:
            cg.err = 1;
            cg.errmsg = std::string("codegen: unary op not implemented in M1 (line ") +
                        std::to_string(e->line) + std::string(")");
            return nullptr;
        }
    }
    case MGL_EXPR_BINARY: {
        const uint32_t topOp = e->u.binary.op;
        if (topOp == MGL_OP_COMMA) {
            if (!emitExpr(cg, e->u.binary.lhs, mod, locals)) return nullptr;
            return emitExpr(cg, e->u.binary.rhs, mod, locals);
        }
        if (topOp == MGL_OP_LAND || topOp == MGL_OP_LOR) {
            /* GLSL 4.60 §5.9: short-circuit evaluation of && and ||. */
            llvm::Value *l = emitExpr(cg, e->u.binary.lhs, mod, locals);
            if (!l) return nullptr;
            llvm::Value *lBool =
                l->getType()->isIntegerTy(1)
                    ? l
                    : coerceScalar(cg, l, MGLIR_SCALAR_BOOL);
            if (!lBool || !lBool->getType()->isIntegerTy(1)) {
                cg.err = 1;
                cg.errmsg = "codegen: logical operand must be bool";
                return nullptr;
            }
            if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(lBool)) {
                const bool lv = ci->getValue().getBoolValue();
                if (topOp == MGL_OP_LAND && !lv) return cg.b->getFalse();
                if (topOp == MGL_OP_LOR && lv) return cg.b->getTrue();
                llvm::Value *r = emitExpr(cg, e->u.binary.rhs, mod, locals);
                if (!r) return nullptr;
                return r->getType()->isIntegerTy(1)
                           ? r
                           : coerceScalar(cg, r, MGLIR_SCALAR_BOOL);
            }
            llvm::BasicBlock *lhsEndBB = cg.b->GetInsertBlock();
            llvm::Function *fn = lhsEndBB->getParent();
            llvm::BasicBlock *rhsBB = llvm::BasicBlock::Create(
                *cg.ctx, topOp == MGL_OP_LAND ? "land.rhs" : "lor.rhs", fn);
            llvm::BasicBlock *mergeBB = llvm::BasicBlock::Create(
                *cg.ctx, topOp == MGL_OP_LAND ? "land.end" : "lor.end", fn);
            if (topOp == MGL_OP_LAND) {
                cg.b->CreateCondBr(lBool, rhsBB, mergeBB);
            } else {
                cg.b->CreateCondBr(lBool, mergeBB, rhsBB);
            }
            std::map<std::string, llvm::Value *> snap = cg.lvalues;
            cg.b->SetInsertPoint(rhsBB);
            llvm::Value *r = emitExpr(cg, e->u.binary.rhs, mod, locals);
            if (!r) return nullptr;
            llvm::Value *rBool =
                r->getType()->isIntegerTy(1)
                    ? r
                    : coerceScalar(cg, r, MGLIR_SCALAR_BOOL);
            if (!rBool || !rBool->getType()->isIntegerTy(1)) {
                cg.err = 1;
                cg.errmsg = "codegen: logical operand must be bool";
                return nullptr;
            }
            llvm::BasicBlock *rhsEndBB = cg.b->GetInsertBlock();
            bool rhsReachesMerge = false;
            if (rhsEndBB->hasNPredecessors(0)) {
                if (!rhsEndBB->getTerminator())
                    cg.b->CreateUnreachable();
            } else {
                if (!rhsEndBB->getTerminator()) {
                    cg.b->CreateBr(mergeBB);
                    rhsReachesMerge = true;
                } else if (rhsEndBB->getTerminator()->getNumSuccessors() == 1 &&
                           rhsEndBB->getTerminator()->getSuccessor(0) == mergeBB) {
                    rhsReachesMerge = true;
                }
            }
            std::map<std::string, llvm::Value *> rhsL = cg.lvalues;
            cg.b->SetInsertPoint(mergeBB);
            if (!rhsReachesMerge) {
                cg.lvalues = snap;
                return topOp == MGL_OP_LAND ? cg.b->getFalse()
                                            : cg.b->getTrue();
            }
            cg.lvalues = snap;
            for (const auto &kv : rhsL) {
                auto it = snap.find(kv.first);
                if (it != snap.end() && it->second == kv.second) continue;
                if (it != snap.end() &&
                    it->second->getType() != kv.second->getType()) {
                    cg.err = 1;
                    cg.errmsg =
                        std::string("codegen: PHI incoming type mismatch for '") +
                        kv.first + "'";
                    return nullptr;
                }
                llvm::Value *fall =
                    (it != snap.end())
                        ? it->second
                        : llvm::UndefValue::get(kv.second->getType());
                llvm::PHINode *phi = cg.b->CreatePHI(
                    kv.second->getType(), 2, kv.first);
                phi->addIncoming(fall, lhsEndBB);
                phi->addIncoming(kv.second, rhsEndBB);
                cg.lvalues[kv.first] = phi;
            }
            llvm::PHINode *resPhi = cg.b->CreatePHI(
                cg.b->getInt1Ty(), 2, "logic.sc");
            resPhi->addIncoming(
                topOp == MGL_OP_LAND ? cg.b->getFalse() : cg.b->getTrue(),
                lhsEndBB);
            resPhi->addIncoming(rBool, rhsEndBB);
            return resPhi;
        }
        /* Iteratively flatten left-associative binary spines to prevent
         * stack overflow on long expression chains (e.g. 16384-term sums). */
        std::vector<const MGLExpr *> chain;
        const MGLExpr *cur = e;
        while (cur && cur->kind == MGL_EXPR_BINARY &&
               cur->u.binary.op != MGL_OP_COMMA &&
               cur->u.binary.op != MGL_OP_LAND &&
               cur->u.binary.op != MGL_OP_LOR) {
            chain.push_back(cur);
            cur = cur->u.binary.lhs;
        }
        llvm::Value *acc = emitExpr(cg, cur, mod, locals);
        if (!acc) return nullptr;
        MType lt = exprType(cg, cur, mod, locals);
        const bool allowReassoc = cg.b->getFastMathFlags().allowReassoc();
        auto isFloatMat = [](const MType &t) {
            return t.isMatrix() && !t.isArray() && scalarIsFloat(t.scalar);
        };
        auto isFloatVec = [](const MType &t) {
            return t.vec > 0 && !t.isMatrix() && !t.isArray() && scalarIsFloat(t.scalar);
        };
        for (size_t i = chain.size(); i > 0; --i) {
            const MGLExpr *node = chain[i - 1];
            const uint32_t op = node->u.binary.op;

            /* Reassociate left-spine M_0 * M_1 * ... * M_{k-1} * v (k >= 2)
             * into M_0 * (M_1 * (... * (M_{k-1} * v))) when fast-math
             * reassociation is allowed (!precise), preserving left-to-right
             * operand evaluation order. */
            if (allowReassoc && op == MGL_OP_MUL && isFloatMat(lt)) {
                std::vector<const MGLExpr *> extraMats;
                std::vector<MType> extraMatTypes;
                const MGLExpr *vecExpr = nullptr;
                MType vecTy{};
                size_t vecNodeIdx = 0;
                for (size_t j = i; j > 0; --j) {
                    if (chain[j - 1]->u.binary.op != MGL_OP_MUL) break;
                    const MGLExpr *cand = chain[j - 1]->u.binary.rhs;
                    MType rt = exprType(cg, cand, mod, locals);
                    if (isFloatMat(rt)) {
                        extraMats.push_back(cand);
                        extraMatTypes.push_back(rt);
                    } else if (isFloatVec(rt) && !extraMats.empty()) {
                        vecExpr = cand;
                        vecTy = rt;
                        vecNodeIdx = j - 1;
                        break;
                    } else {
                        break;
                    }
                }
                if (vecExpr) {
                    std::vector<llvm::Value *> mats;
                    std::vector<MType> matTypes;
                    mats.reserve(1 + extraMats.size());
                    matTypes.reserve(1 + extraMats.size());
                    mats.push_back(acc);
                    matTypes.push_back(lt);
                    for (size_t k = 0; k < extraMats.size(); ++k) {
                        llvm::Value *mv = emitExpr(cg, extraMats[k], mod, locals);
                        if (!mv) return nullptr;
                        mats.push_back(mv);
                        matTypes.push_back(extraMatTypes[k]);
                    }
                    llvm::Value *vecVal = emitExpr(cg, vecExpr, mod, locals);
                    if (!vecVal) return nullptr;
                    MType curVecTy = vecTy;
                    for (size_t m = mats.size(); m > 0; --m) {
                        llvm::Value *step =
                            emitMatrixBinOp(cg, MGL_OP_MUL, mats[m - 1], vecVal);
                        if (!step) {
                            cg.err = 1;
                            cg.errmsg = std::string(
                                "codegen: binary op not implemented in M1");
                            return nullptr;
                        }
                        vecVal = step;
                        curVecTy = mergeBinaryType(
                            MGL_OP_MUL, matTypes[m - 1], curVecTy);
                    }
                    acc = vecVal;
                    lt = curVecTy;
                    i = vecNodeIdx + 1; /* for-loop --i advances to vecNodeIdx */
                    continue;
                }
            }

            /* Reassociate right-nested row-vector v * (M_1 * M_2) into
             * (v * M_1) * M_2 when fast-math reassociation is allowed. */
            if (allowReassoc && op == MGL_OP_MUL && isFloatVec(lt)) {
                const MGLExpr *rhs = node->u.binary.rhs;
                if (rhs && rhs->kind == MGL_EXPR_BINARY &&
                    rhs->u.binary.op == MGL_OP_MUL) {
                    MType m1t = exprType(cg, rhs->u.binary.lhs, mod, locals);
                    MType m2t = exprType(cg, rhs->u.binary.rhs, mod, locals);
                    if (isFloatMat(m1t) && isFloatMat(m2t)) {
                        llvm::Value *m1 =
                            emitExpr(cg, rhs->u.binary.lhs, mod, locals);
                        if (!m1) return nullptr;
                        llvm::Value *m2 =
                            emitExpr(cg, rhs->u.binary.rhs, mod, locals);
                        if (!m2) return nullptr;
                        llvm::Value *t1 =
                            emitMatrixBinOp(cg, MGL_OP_MUL, acc, m1);
                        if (!t1) {
                            cg.err = 1;
                            cg.errmsg = std::string(
                                "codegen: binary op not implemented in M1");
                            return nullptr;
                        }
                        llvm::Value *t2 =
                            emitMatrixBinOp(cg, MGL_OP_MUL, t1, m2);
                        if (!t2) {
                            cg.err = 1;
                            cg.errmsg = std::string(
                                "codegen: binary op not implemented in M1");
                            return nullptr;
                        }
                        acc = t2;
                        lt = mergeBinaryType(
                            MGL_OP_MUL, mergeBinaryType(MGL_OP_MUL, lt, m1t),
                            m2t);
                        continue;
                    }
                }
            }

            llvm::Value *r = emitExpr(cg, node->u.binary.rhs, mod, locals);
            if (!r) return nullptr;
            MType rt = exprType(cg, node->u.binary.rhs, mod, locals);
            llvm::Value *step = emitMatrixBinOp(cg, op, acc, r);
            if (!step)
                step = emitAggregateCompare(cg, op, acc, r);
            if (!step) {
                step = tryFoldConst(
                    cg, op, acc, r,
                    lt.scalar == MGLIR_SCALAR_UINT ||
                        rt.scalar == MGLIR_SCALAR_UINT ||
                        lt.scalar == MGLIR_SCALAR_UINT64 ||
                        rt.scalar == MGLIR_SCALAR_UINT64);
            }
            if (!step)
                step = emitNumericBinOp(cg, op, acc, r, lt, rt);
            if (!step) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: binary op not implemented in M1");
                return nullptr;
            }
            acc = step;
            lt = mergeBinaryType(op, lt, rt);
        }
        return acc;
    }
    case MGL_EXPR_ASSIGN: {
        const bool diagAssign = mgl_env_flag_enabled("MGL_GS_DIAG_ASSIGN") &&
                                cg.isGeometry;
        if (diagAssign) {
            fprintf(stderr, "MGL GS ASSIGN begin lhsKind=%d rhsKind=%d block=%s lvalues=",
                    e->u.assign.lhs ? (int)e->u.assign.lhs->kind : -1,
                    e->u.assign.rhs ? (int)e->u.assign.rhs->kind : -1,
                    cg.b->GetInsertBlock()->getName().str().c_str());
            for (const auto &kv : cg.lvalues) fprintf(stderr, "%s,", kv.first.c_str());
            fprintf(stderr, " lhs=");
            if (e->u.assign.lhs) {
                const MGLExpr *path = e->u.assign.lhs;
                while (path && (path->kind == MGL_EXPR_MEMBER ||
                                path->kind == MGL_EXPR_INDEX)) {
                    if (path->kind == MGL_EXPR_MEMBER) {
                        fprintf(stderr, ".%s", path->u.member.field);
                        path = path->u.member.object;
                    } else {
                        fprintf(stderr, "[]");
                        path = path->u.index.object;
                    }
                }
                if (path && path->kind == MGL_EXPR_VAR_REF)
                    fprintf(stderr, "%s", path->u.var_ref.name);
                else
                    fprintf(stderr, "<nonvar>");
            } else {
                fprintf(stderr, "<null>");
            }
            fprintf(stderr, "\n");
        }
        llvm::Value *v = emitExpr(cg, e->u.assign.rhs, mod, locals);
        if (!v) return nullptr;
        llvm::Value *rhsV = v;
        const MGLExpr *lhs = e->u.assign.lhs;

        /* TCS per-vertex out component write: `outColor[inv].r = v`.
         * Whole-element stores use the INDEX path below; swizzled lvalues
         * must RMW through the stage-out record (lvalues[] holds no array). */
        if (cg.isTessControl && lhs && lhs->kind == MGL_EXPR_MEMBER &&
            lhs->u.member.object &&
            lhs->u.member.object->kind == MGL_EXPR_INDEX) {
            const MGLExpr *idxE = lhs->u.member.object;
            std::vector<uint32_t> swz;
            const char *outName = nullptr;
            const MGLExpr *invE = nullptr, *elemE = nullptr;
            if (swizzleIndices(lhs->u.member.field, &swz) &&
                tessStageIndexPath(idxE, &outName, &invE, &elemE)) {
                VarSym *outSym =
                    codegenStageSymbol(cg, outName, VarSym::OUTPUT);
                if (outSym && !outSym->isPatch &&
                    outSym->location != UINT32_MAX) {
                    if (e->u.assign.op != MGL_OP_ASSIGN) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound TCS per-vertex "
                                    "swizzle assignment is not implemented";
                        return nullptr;
                    }
                    llvm::Value *old =
                        emitTessStageArrayLoad(cg, idxE, mod, locals);
                    if (!old || !old->getType()->isVectorTy()) {
                        cg.err = 1;
                        cg.errmsg = "codegen: unavailable TCS per-vertex "
                                    "output load for swizzle store";
                        return nullptr;
                    }
                    llvm::Value *updated =
                        insertSwizzleValue(cg, old, swz, v);
                    if (!emitTessStageArrayStore(cg, idxE, updated, mod,
                                                 locals)) {
                        cg.err = 1;
                        cg.errmsg = "codegen: unavailable TCS per-vertex "
                                    "output store for swizzle";
                        return nullptr;
                    }
                    return v;
                }
            }
        }

        if (cg.isTessControl && lhs && lhs->kind == MGL_EXPR_INDEX &&
            lhs->u.index.object &&
            (lhs->u.index.object->kind == MGL_EXPR_VAR_REF ||
             (lhs->u.index.object->kind == MGL_EXPR_INDEX &&
              lhs->u.index.object->u.index.object &&
              lhs->u.index.object->u.index.object->kind ==
                  MGL_EXPR_VAR_REF))) {
            const MGLExpr *outRoot = lhs->u.index.object;
            if (outRoot->kind == MGL_EXPR_INDEX)
                outRoot = outRoot->u.index.object;
            VarSym *outSym = codegenStageSymbol(
                cg, outRoot->u.var_ref.name, VarSym::OUTPUT);
            if (outSym) {
                auto compoundInto = [&](llvm::Value *old) -> llvm::Value * {
                    if (!old) return nullptr;
                    uint32_t binop = 0;
                    switch (e->u.assign.op) {
                    case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                    case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                    case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                    case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                    default: break;
                    }
                    if (!binop) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound TCS stage output "
                                    "assignment is not implemented";
                        return nullptr;
                    }
                    return emitNumericBinOp(
                        cg, binop, old, rhsV,
                        exprType(cg, lhs, mod, locals),
                        exprType(cg, e->u.assign.rhs, mod, locals));
                };
                if (outSym->isPatch && outSym->type.isArray()) {
                    llvm::Value *idx =
                        emitExpr(cg, lhs->u.index.index, mod, locals);
                    if (!idx) return nullptr;
                    if (e->u.assign.op != MGL_OP_ASSIGN) {
                        llvm::Value *old =
                            emitPatchArrayElementLoad(cg, *outSym, idx);
                        v = compoundInto(old);
                        if (!v) return nullptr;
                    }
                    if (!emitPatchArrayElementStore(cg, *outSym, idx, v)) {
                        cg.err = 1;
                        cg.errmsg = "codegen: unavailable TCS patch array "
                                    "output store";
                        return nullptr;
                    }
                    return v;
                }
                if (!outSym->isPatch) {
                    if (e->u.assign.op != MGL_OP_ASSIGN) {
                        llvm::Value *old =
                            emitTessStageArrayLoad(cg, lhs, mod, locals);
                        if (!old) {
                            cg.err = 1;
                            cg.errmsg = "codegen: unavailable TCS per-vertex "
                                        "output load";
                            return nullptr;
                        }
                        v = compoundInto(old);
                        if (!v) return nullptr;
                    }
                    if (!emitTessStageArrayStore(cg, lhs, v, mod, locals)) {
                        cg.err = 1;
                        cg.errmsg = "codegen: unavailable TCS per-vertex "
                                    "output store";
                        return nullptr;
                    }
                    return v;
                }
            }
        }

        if (cg.isTessControl && lhs && lhs->kind == MGL_EXPR_INDEX &&
            lhs->u.index.object &&
            lhs->u.index.object->kind == MGL_EXPR_MEMBER) {
            const MGLExpr *member = lhs->u.index.object;
            const char *pvRoot = nullptr, *pvField = nullptr;
            const MGLExpr *pvVertexIndex = nullptr;
            if (perVertexPath(member, &pvRoot, &pvVertexIndex, &pvField) &&
                (!strcmp(pvField, "gl_CullDistance") ||
                 !strcmp(pvField, "gl_ClipDistance"))) {
                const uint32_t distanceCount =
                    !strcmp(pvField, "gl_ClipDistance")
                        ? MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT
                        : MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT;
                llvm::Value *array = emitPerVertexLoad(
                    cg, member, mod, locals);
                llvm::Value *component = emitExpr(
                    cg, lhs->u.index.index, mod, locals);
                if (!array || !component) return nullptr;
                component = coerceScalar(cg, component, MGLIR_SCALAR_UINT);
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    MType arrayType;
                    arrayType.scalar = MGLIR_SCALAR_FLOAT;
                    arrayType.arr = distanceCount;
                    llvm::Value *old = emitIndexValue(
                        cg, array, arrayType, component);
                    uint32_t binop = e->u.assign.op == MGL_OP_ADD_ASSIGN
                        ? MGL_OP_ADD : e->u.assign.op == MGL_OP_SUB_ASSIGN
                        ? MGL_OP_SUB : e->u.assign.op == MGL_OP_MUL_ASSIGN
                        ? MGL_OP_MUL : e->u.assign.op == MGL_OP_DIV_ASSIGN
                        ? MGL_OP_DIV : 0u;
                    if (!old || !binop) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound gl_out distance "
                                    "assignment unsupported";
                        return nullptr;
                    }
                    MType scalarType;
                    scalarType.scalar = MGLIR_SCALAR_FLOAT;
                    v = emitNumericBinOp(cg, binop, old, rhsV,
                                         scalarType, scalarType);
                    if (!v) return nullptr;
                }
                MType arrayType;
                arrayType.scalar = MGLIR_SCALAR_FLOAT;
                arrayType.arr = distanceCount;
                llvm::Value *updated = insertIndexValue(
                    cg, array, arrayType, component,
                    coerceScalar(cg, v, MGLIR_SCALAR_FLOAT));
                if (!updated) {
                    cg.err = 1;
                    cg.errmsg = "codegen: failed to update gl_out distance";
                    return nullptr;
                }
                emitPerVertexStore(cg, member, updated, mod, locals);
                return v;
            }
        }

        if (cg.isTessControl &&
            lhs && lhs->kind == MGL_EXPR_MEMBER) {
            const char *pvRoot = nullptr, *pvField = nullptr;
            const MGLExpr *pvIndex = nullptr;
            if (perVertexPath(lhs, &pvRoot, &pvIndex, &pvField)) {
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    llvm::Value *old = emitPerVertexLoad(cg, lhs, mod, locals);
                    if (!old) return nullptr;
                    uint32_t binop = 0;
                    switch (e->u.assign.op) {
                    case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                    case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                    case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                    case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                    default: break;
                    }
                    if (!binop) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound gl_out assignment unsupported";
                        return nullptr;
                    }
                    v = emitNumericBinOp(cg, binop, old, rhsV,
                                         exprType(cg, lhs, mod, locals),
                                         exprType(cg, e->u.assign.rhs, mod, locals));
                    if (!v) return nullptr;
                }
                emitPerVertexStore(cg, lhs, v, mod, locals);
                return v;
            }
            /* Named interface-block member: outVertex[i].field (=|+=|…) */
            {
                const char *inst = nullptr, *field = nullptr;
                const MGLExpr *indexE = nullptr;
                if (tessBlockMemberPath(lhs, &inst, &indexE, &field)) {
                    llvm::Value *storeV = v;
                    if (e->u.assign.op != MGL_OP_ASSIGN) {
                        llvm::Value *old =
                            emitTessBlockMemberLoad(cg, lhs, mod, locals);
                        /* Path may match rgba/xyzw names that are vector
                         * swizzles, not block members — fall through. */
                        if (old) {
                            uint32_t binop = 0;
                            switch (e->u.assign.op) {
                            case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                            case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                            case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                            case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                            default: break;
                            }
                            if (!binop) {
                                cg.err = 1;
                                cg.errmsg =
                                    "codegen: compound TCS interface-block "
                                    "member assignment is not implemented";
                                return nullptr;
                            }
                            storeV = emitNumericBinOp(
                                cg, binop, old, rhsV,
                                exprType(cg, lhs, mod, locals),
                                exprType(cg, e->u.assign.rhs, mod, locals));
                            if (!storeV) return nullptr;
                            if (emitTessBlockMemberStore(cg, lhs, storeV, mod,
                                                         locals))
                                return storeV;
                        }
                    } else if (emitTessBlockMemberStore(cg, lhs, storeV, mod,
                                                        locals)) {
                        return storeV;
                    }
                }
            }
        }

        /* Named interface-block array member: outVertex[i].field[e] */
        {
            const char *inst = nullptr, *field = nullptr;
            const MGLExpr *vertexE = nullptr, *elemE = nullptr;
            if (tessBlockArrayPath(lhs, &inst, &vertexE, &field, &elemE)) {
                if (cg.isTessEval) {
                    VarSym *om = codegenBlockMember(cg, inst, field,
                                                    VarSym::VARYING);
                    if (om && om->type.isArray()) {
                        uint32_t vbinop = 0;
                        switch (e->u.assign.op) {
                        case MGL_OP_ADD_ASSIGN: vbinop = MGL_OP_ADD; break;
                        case MGL_OP_SUB_ASSIGN: vbinop = MGL_OP_SUB; break;
                        case MGL_OP_MUL_ASSIGN: vbinop = MGL_OP_MUL; break;
                        case MGL_OP_DIV_ASSIGN: vbinop = MGL_OP_DIV; break;
                        default: break;
                        }
                        if (emitTessEvalOutputArrayStore(cg, *om, elemE, v,
                                                         vbinop, vertexE, mod,
                                                         locals))
                            return v;
                    }
                }
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    llvm::Value *old =
                        emitTessBlockArrayLoad(cg, lhs, mod, locals);
                    if (!old) return nullptr;
                    uint32_t binop = 0;
                    switch (e->u.assign.op) {
                    case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                    case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                    case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                    case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                    default: break;
                    }
                    if (!binop) {
                        cg.err = 1;
                        cg.errmsg =
                            "codegen: compound TCS interface-block array "
                            "member assignment is not implemented";
                        return nullptr;
                    }
                    v = emitNumericBinOp(
                        cg, binop, old, rhsV,
                        exprType(cg, lhs, mod, locals),
                        exprType(cg, e->u.assign.rhs, mod, locals));
                    if (!v) return nullptr;
                }
                if (emitTessBlockArrayStore(cg, lhs, v, mod, locals))
                    return v;
            }
        }

        /* Interface-block member write: instance.field = v (VS/TES/GS out
         * blocks flatten to per-member VARYING symbols, so this is an
         * ordinary varying lvalue store keyed by the member name).  TCS
         * arrayed outs use emitTessBlockMemberStore above. */
        if (lhs->kind == MGL_EXPR_MEMBER &&
            lhs->u.member.object &&
            lhs->u.member.object->kind == MGL_EXPR_VAR_REF) {
            const char *instName = lhs->u.member.object->u.var_ref.name;
            VarSym *member = codegenBlockMember(
                cg, instName, lhs->u.member.field, VarSym::OUTPUT);
            if (!member)
                member = codegenBlockMember(
                    cg, instName, lhs->u.member.field, VarSym::VARYING);
            if (member && !cg.isTessControl &&
                member->location != UINT32_MAX) {
                llvm::Type *ty = llvmType(member->type, *cg.ctx);
                const std::string mkey = mgl::air::lvalueStorageKey(*member);
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    uint32_t binop = 0;
                    switch (e->u.assign.op) {
                    case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                    case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                    case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                    case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                    case MGL_OP_MOD_ASSIGN: binop = MGL_OP_MOD; break;
                    case MGL_OP_SHL_ASSIGN: binop = MGL_OP_SHL; break;
                    case MGL_OP_SHR_ASSIGN: binop = MGL_OP_SHR; break;
                    case MGL_OP_AND_ASSIGN: binop = MGL_OP_AND; break;
                    case MGL_OP_OR_ASSIGN:  binop = MGL_OP_OR; break;
                    case MGL_OP_XOR_ASSIGN: binop = MGL_OP_XOR; break;
                    default: break;
                    }
                    if (!binop) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound interface-block member "
                                    "assignment unsupported";
                        return nullptr;
                    }
                    llvm::Value *old = cg.lvalues.count(mkey)
                        ? cg.lvalues[mkey]
                        : emitExpr(cg, lhs, mod, locals);
                    if (!old) return nullptr;
                    llvm::Value *res = emitMatrixBinOp(cg, binop, old, v);
                    if (!res)
                        res = emitNumericBinOp(
                            cg, binop, old, rhsV, member->type,
                            exprType(cg, e->u.assign.rhs, mod, locals));
                    if (!res) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound interface-block member "
                                    "assignment failed";
                        return nullptr;
                    }
                    v = res;
                }
                if (v->getType() != ty)
                    v = coerceScalar(cg, v, member->type.scalar);
                cg.lvalues[mkey] = v;
                storeStageOut(cg, mkey.c_str(), v);
                return v;
            }
        }

        if (lhs->kind == MGL_EXPR_INDEX || lhs->kind == MGL_EXPR_MEMBER) {
            /* Indexed/swizzled lvalue: x[i] = v / v.xy = w / m[i][j] = v. */
            if (const MGLIRSymbol *sb = ssboRootSym(lhs, mod)) {
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    llvm::Value *old = emitExpr(cg, lhs, mod, locals);
                    if (!old) return nullptr;
                    uint32_t binop = 0;
                    switch (e->u.assign.op) {
                    case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                    case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                    case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                    case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                    case MGL_OP_MOD_ASSIGN: binop = MGL_OP_MOD; break;
                    case MGL_OP_SHL_ASSIGN: binop = MGL_OP_SHL; break;
                    case MGL_OP_SHR_ASSIGN: binop = MGL_OP_SHR; break;
                    case MGL_OP_AND_ASSIGN: binop = MGL_OP_AND; break;
                    case MGL_OP_OR_ASSIGN:  binop = MGL_OP_OR; break;
                    case MGL_OP_XOR_ASSIGN: binop = MGL_OP_XOR; break;
                    default: break;
                    }
                    if (!binop) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound SSBO assign not "
                                    "implemented in M1";
                        return nullptr;
                    }
                    v = emitMatrixBinOp(cg, binop, old, v);
                    if (!v)
                        v = emitNumericBinOp(cg, binop, old, rhsV,
                            exprType(cg, lhs, mod, locals),
                            exprType(cg, e->u.assign.rhs, mod, locals));
                    if (!v) return nullptr;
                }
                emitSSBOWrite(cg, lhs, sb, mod, locals, v);
                return v;
            }
            const MGLExpr *rootE = lhs;
            while (rootE->kind == MGL_EXPR_INDEX ||
                   rootE->kind == MGL_EXPR_MEMBER) {
                rootE = (rootE->kind == MGL_EXPR_INDEX)
                    ? rootE->u.index.object : rootE->u.member.object;
            }
            if (rootE->kind != MGL_EXPR_VAR_REF) {
                cg.err = 1;
                cg.errmsg = "codegen: unsupported indexed assignment target";
                return nullptr;
            }
            const char *name = rootE->u.var_ref.name;
            /* Interface-block array member: `B.member[i] = v`.  The member
             * VarSym is flattened under its own field name (blockName=B)
             * and arrayMem-backed, so the store must go through
             * arrayMemGEP under the member key — the block instance name
             * has no storage of its own (extractvalue on the lazily
             * materialized instance lvalue asserted in LLVM). */
            if (lhs->kind == MGL_EXPR_INDEX &&
                lhs->u.index.object->kind == MGL_EXPR_MEMBER &&
                lhs->u.index.object->u.member.object &&
                lhs->u.index.object->u.member.object->kind ==
                    MGL_EXPR_VAR_REF) {
                const char *inst =
                    lhs->u.index.object->u.member.object->u.var_ref.name;
                const char *field = lhs->u.index.object->u.member.field;
                VarSym *bmem = codegenBlockMember(cg, inst, field,
                                                  VarSym::VARYING);
                if (!bmem)
                    bmem = codegenBlockMember(cg, inst, field,
                                              VarSym::OUTPUT);
                if (bmem && bmem->type.isArray() && cg.isTessEval) {
                    /* TES output block member array: elements are record
                     * slots (see emitTessEvalOutputArrayStore). */
                    uint32_t vbinop = 0;
                    switch (e->u.assign.op) {
                    case MGL_OP_ADD_ASSIGN: vbinop = MGL_OP_ADD; break;
                    case MGL_OP_SUB_ASSIGN: vbinop = MGL_OP_SUB; break;
                    case MGL_OP_MUL_ASSIGN: vbinop = MGL_OP_MUL; break;
                    case MGL_OP_DIV_ASSIGN: vbinop = MGL_OP_DIV; break;
                    default: break;
                    }
                    if (emitTessEvalOutputArrayStore(cg, *bmem,
                                                     lhs->u.index.index, v,
                                                     vbinop, nullptr, mod,
                                                     locals))
                        return v;
                }
                if (bmem && bmem->type.isArray()) {
                    /* Compound forms (+=, -=, …) read the current element
                     * from whichever storage backs the member: arrayMem for
                     * memory-backed arrays, the lvalues aggregate otherwise.
                     * KHR-GL46.tessellation_shader.tessellation_shader_
                     * tessellation.max_in_out_attributes accumulates into
                     * `outVariables.value[j] += inVariables[0].value[i];`. */
                    uint32_t binop = 0;
                    switch (e->u.assign.op) {
                    case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                    case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                    case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                    case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                    default: break;
                    }
                    if (e->u.assign.op != MGL_OP_ASSIGN && !binop) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound assign into block "
                                    "array member not supported";
                        return nullptr;
                    }
                    llvm::Value *idx =
                        emitExpr(cg, lhs->u.index.index, mod, locals);
                    if (!idx) return nullptr;
                    MType elemTy = bmem->type;
                    elemTy.arr = 0;
                    const std::string bkey = mgl::air::lvalueStorageKey(*bmem);
                    if (cg.arrayMem.count(bkey)) {
                        llvm::Value *ep = arrayMemGEP(cg, bkey,
                                                      cg.arrayMem[bkey],
                                                      idx);
                        if (binop) {
                            llvm::Type *ety = llvmType(elemTy, *cg.ctx);
                            llvm::Value *cur = cg.b->CreateAlignedLoad(
                                ety, ep, llvm::Align(4));
                            v = emitNumericBinOp(cg, binop, cur, v,
                                                 elemTy, elemTy);
                            if (!v) return nullptr;
                        }
                        cg.b->CreateAlignedStore(v, ep, llvm::Align(4));
                        return v;
                    }
                    /* Value-semantics fallback: member aggregate lives in
                     * lvalues (assembled into the stage-out record at
                     * return). */
                    if (!cg.lvalues.count(bkey))
                        cg.lvalues[bkey] = llvm::UndefValue::get(
                            llvmType(bmem->type, *cg.ctx));
                    llvm::Value *agg = cg.lvalues[bkey];
                    if (binop) {
                        llvm::Value *cur =
                            emitIndexValue(cg, agg, bmem->type, idx);
                        if (!cur) {
                            cg.err = 1;
                            cg.errmsg = "codegen: cannot read block array "
                                        "member element";
                            return nullptr;
                        }
                        v = emitNumericBinOp(cg, binop, cur, v, elemTy,
                                             elemTy);
                        if (!v) return nullptr;
                    }
                    llvm::Value *nv = insertIndexValue(cg, agg, bmem->type,
                                                       idx, v);
                    if (!nv) {
                        cg.err = 1;
                        cg.errmsg = "codegen: cannot index block array "
                                    "member lvalue";
                        return nullptr;
                    }
                    cg.lvalues[bkey] = nv;
                    storeStageOut(cg, bkey.c_str(), nv);
                    return v;
                }
            }
            /* Memory-backed arrays: store through GEP, including nested
             * struct members (`shared Data a[N]; a[i].f = v`) and vector
             * element swizzles (`vec4 a[N]; a[i].xy += v`). */
            if (name && cg.arrayMem.count(name)) {
                auto arrayMemCompoundBinOp = [&](uint32_t op) -> uint32_t {
                    switch (op) {
                    case MGL_OP_ADD_ASSIGN: return MGL_OP_ADD;
                    case MGL_OP_SUB_ASSIGN: return MGL_OP_SUB;
                    case MGL_OP_MUL_ASSIGN: return MGL_OP_MUL;
                    case MGL_OP_DIV_ASSIGN: return MGL_OP_DIV;
                    case MGL_OP_MOD_ASSIGN: return MGL_OP_MOD;
                    case MGL_OP_SHL_ASSIGN: return MGL_OP_SHL;
                    case MGL_OP_SHR_ASSIGN: return MGL_OP_SHR;
                    case MGL_OP_AND_ASSIGN: return MGL_OP_AND;
                    case MGL_OP_OR_ASSIGN:  return MGL_OP_OR;
                    case MGL_OP_XOR_ASSIGN: return MGL_OP_XOR;
                    default: return 0u;
                    }
                };
                if (lhs->kind == MGL_EXPR_MEMBER && lhs->u.member.field) {
                    MType objMt = exprType(cg, lhs->u.member.object, mod, locals);
                    std::vector<uint32_t> swzIdx;
                    if (!objMt.isArray() && !objMt.isMatrix() && objMt.vec >= 2u &&
                        swizzleIndices(lhs->u.member.field, &swzIdx)) {
                        llvm::Type *vecTy = nullptr;
                        llvm::Value *vecPtr = arrayMemLValuePtr(
                            cg, lhs->u.member.object, mod, locals, &vecTy);
                        if (!vecPtr || !vecTy || !vecTy->isVectorTy())
                            return nullptr;
                        if (e->u.assign.op != MGL_OP_ASSIGN) {
                            llvm::Value *old = emitExpr(cg, lhs, mod, locals);
                            if (!old) return nullptr;
                            uint32_t binop = arrayMemCompoundBinOp(e->u.assign.op);
                            if (!binop) {
                                cg.err = 1;
                                cg.errmsg = "codegen: compound arrayMem assign not "
                                            "implemented";
                                return nullptr;
                            }
                            v = emitNumericBinOp(cg, binop, old, rhsV,
                                exprType(cg, lhs, mod, locals),
                                exprType(cg, e->u.assign.rhs, mod, locals));
                            if (!v) return nullptr;
                        }
                        v = coerceScalar(cg, v, objMt.scalar);
                        llvm::Value *curVec = cg.b->CreateAlignedLoad(
                            vecTy, vecPtr, llvm::Align(4));
                        llvm::Value *newVec = insertSwizzleValue(cg, curVec, swzIdx, v);
                        if (!newVec) return nullptr;
                        cg.b->CreateAlignedStore(newVec, vecPtr, llvm::Align(4));
                        return v;
                    }
                }
                llvm::Type *elemTy = nullptr;
                llvm::Value *ep =
                    arrayMemLValuePtr(cg, lhs, mod, locals, &elemTy);
                if (!ep || !elemTy)
                    return nullptr;
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    llvm::Value *old = emitExpr(cg, lhs, mod, locals);
                    if (!old) return nullptr;
                    uint32_t binop = arrayMemCompoundBinOp(e->u.assign.op);
                    if (!binop) {
                        cg.err = 1;
                        cg.errmsg = "codegen: compound arrayMem assign not "
                                    "implemented";
                        return nullptr;
                    }
                    v = emitNumericBinOp(cg, binop, old, rhsV,
                        exprType(cg, lhs, mod, locals),
                        exprType(cg, e->u.assign.rhs, mod, locals));
                    if (!v) return nullptr;
                }
                if (v->getType() != elemTy)
                    v = coerceScalar(cg, v,
                        exprType(cg, lhs, mod, locals).scalar);
                cg.b->CreateAlignedStore(v, ep, llvm::Align(4));
                return v;
            }
            if (!cg.lvalues.count(name)) {
                /* First write through a member/index path to a name that
                 * has not been materialized yet (e.g. "out vec4 result;"
                 * written as result.x = ...).  Lazily start it as an
                 * undefined aggregate of its declared type, mirroring the
                 * plain-assignment path. */
                llvm::Type *aggTy = nullptr;
                auto lit = locals.find(name);
                if (lit != locals.end())
                    aggTy = llvmType(lit->second, *cg.ctx);
                else {
                    const MGLIRSymbol *sym = findSymbol(mod, name);
                    if (sym) {
                        const MGLIRType *bt = sym->type;
                        while (bt && bt->kind == MGLIR_TYPE_ARRAY)
                            bt = bt->elem_type;
                        aggTy = (bt && bt->kind == MGLIR_TYPE_STRUCT)
                            ? llvmTypeFromIR(sym->type, *cg.ctx)
                            : llvmType(typeFromIR(sym->type), *cg.ctx);
                    }
                }
                /* Builtins may be absent from IR symbols (implicit
                 * declaration) yet still be written — mirror the read-side
                 * lazy seed for clip/cull distance arrays. */
                if (!aggTy && name &&
                    strcmp(name, "gl_ClipDistance") == 0) {
                    cg.lvalues[name] = defaultClipDistances(cg);
                    cg.usesClipDistance = true;
                    aggTy = cg.lvalues[name]->getType();
                } else if (!aggTy && name &&
                           strcmp(name, "gl_CullDistance") == 0) {
                    cg.lvalues[name] = defaultCullDistances(cg);
                    cg.usesCullDistance = true;
                    aggTy = cg.lvalues[name]->getType();
                } else if (!aggTy && name &&
                           strcmp(name, "gl_Position") == 0) {
                    /* Implicit VS/TES/GS output — CTS often writes via
                     * gl_Position.xy = ... before a whole-vector assign. */
                    aggTy = llvm::FixedVectorType::get(
                        llvm::Type::getFloatTy(*cg.ctx), 4);
                } else if (!aggTy && name &&
                           strcmp(name, "gl_PointSize") == 0) {
                    aggTy = llvm::Type::getFloatTy(*cg.ctx);
                }
                if (!aggTy) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: unknown lvalue '") +
                                name + "'";
                    return nullptr;
                }
                if (!cg.lvalues.count(name))
                    cg.lvalues[name] = llvm::UndefValue::get(aggTy);
            }
            llvm::Value *agg = cg.lvalues[name];
            if (e->u.assign.op != MGL_OP_ASSIGN) {
                llvm::Value *old = emitExpr(cg, lhs, mod, locals);
                if (!old) return nullptr;
                uint32_t binop = 0;
                switch (e->u.assign.op) {
                case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
                case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
                case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
                case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
                case MGL_OP_MOD_ASSIGN: binop = MGL_OP_MOD; break;
                case MGL_OP_SHL_ASSIGN: binop = MGL_OP_SHL; break;
                case MGL_OP_SHR_ASSIGN: binop = MGL_OP_SHR; break;
                case MGL_OP_AND_ASSIGN: binop = MGL_OP_AND; break;
                case MGL_OP_OR_ASSIGN:  binop = MGL_OP_OR; break;
                case MGL_OP_XOR_ASSIGN: binop = MGL_OP_XOR; break;
                default: break;
                }
                if (!binop) {
                    cg.err = 1;
                    cg.errmsg = "codegen: compound assign not implemented in M1";
                    return nullptr;
                }
                v = emitMatrixBinOp(cg, binop, old, v);
                if (!v)
                    v = emitNumericBinOp(cg, binop, old, rhsV,
                        exprType(cg, lhs, mod, locals),
                        exprType(cg, e->u.assign.rhs, mod, locals));
                if (!v) {
                    cg.err = 1;
                    cg.errmsg = "codegen: compound assign unsupported for "
                                "this type in M1";
                    return nullptr;
                }
            }
            llvm::Value *nv = updateIndexPath(cg, lhs, agg, v, mod, locals);
            if (!nv) return nullptr;
            cg.lvalues[name] = nv;
            /* Stage outputs also live in outPtrs for helpers / return
             * assembly; indexed writes must update that alloca too. */
            if (cg.outPtrs.count(name))
                storeStageOut(cg, name, nv);
            if (strcmp(name, "gl_Position") == 0) {
                if (!cg.position.written) {
                    cg.position.name = name;
                    cg.position.type.scalar = MGLIR_SCALAR_FLOAT;
                    cg.position.type.vec = 4;
                    cg.position.kind = VarSym::OUTPUT;
                }
                cg.position.written = true;
                storeStageOut(cg, name, nv);
            }
            if (cg.isTessControl &&
                (!strcmp(name, "gl_TessLevelOuter") ||
                 !strcmp(name, "gl_TessLevelInner")))
                flushTCSTessLevels(cg);
            return v;
        }

        /* x op= y where x is a named lvalue. */
        if (lhs->kind != MGL_EXPR_VAR_REF) {
            cg.err = 1;
            cg.errmsg = "codegen: compound assignment target is not a "
                        "variable reference";
            return nullptr;
        }
        const char *name = lhs->u.var_ref.name;
        VarSym *patchOutput = cg.isTessControl
            ? codegenStageSymbol(cg, name, VarSym::OUTPUT) : nullptr;
        if (patchOutput && patchOutput->isPatch) {
            if (e->u.assign.op != MGL_OP_ASSIGN) {
                cg.err = 1;
                cg.errmsg = "codegen: compound patch output assignment is "
                            "not implemented";
                return nullptr;
            }
            v = coerceScalar(cg, v, patchOutput->type.scalar);
            if (!emitPatchVaryingStore(cg, *patchOutput, v)) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: unavailable TCS patch output '") +
                            name + "'";
                return nullptr;
            }
            cg.lvalues[name] = v;
            return v;
        }
        if (e->u.assign.op != MGL_OP_ASSIGN) {
            MType t;
            const MGLIRSymbol *sym = nullptr;
            auto lit = locals.find(name);
            if (lit != locals.end()) t = lit->second;
            else if (strcmp(name, "gl_Position") == 0) {
                t.scalar = MGLIR_SCALAR_FLOAT;
                t.vec = 4;
            } else if (strcmp(name, "gl_PointSize") == 0) {
                t.scalar = MGLIR_SCALAR_FLOAT;
            } else if (strcmp(name, "gl_FragDepth") == 0) {
                t.scalar = MGLIR_SCALAR_FLOAT;
            } else {
                sym = findSymbol(mod, name);
                if (!sym) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: assignment target '") +
                                name + "' is not a declared symbol";
                    return nullptr;
                }
                t = typeFromIR(sym->type);
            }
            uint32_t binop = 0;
            switch (e->u.assign.op) {
            case MGL_OP_ADD_ASSIGN: binop = MGL_OP_ADD; break;
            case MGL_OP_SUB_ASSIGN: binop = MGL_OP_SUB; break;
            case MGL_OP_MUL_ASSIGN: binop = MGL_OP_MUL; break;
            case MGL_OP_DIV_ASSIGN: binop = MGL_OP_DIV; break;
            case MGL_OP_MOD_ASSIGN: binop = MGL_OP_MOD; break;
            case MGL_OP_SHL_ASSIGN: binop = MGL_OP_SHL; break;
            case MGL_OP_SHR_ASSIGN: binop = MGL_OP_SHR; break;
            case MGL_OP_AND_ASSIGN: binop = MGL_OP_AND; break;
            case MGL_OP_OR_ASSIGN:  binop = MGL_OP_OR; break;
            case MGL_OP_XOR_ASSIGN: binop = MGL_OP_XOR; break;
            default: break;
            }
            if (!binop) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: compound assign not "
                                        "implemented in M1");
                return nullptr;
            }
            llvm::Value *cur = nullptr;
            if (cg.lvalues.count(name)) {
                cur = cg.lvalues[name];
            } else if (sym && (sym->qualifiers & MGL_AST_Q_BUFFER)) {
                cur = emitSSBORead(cg, lhs, sym, mod, locals);
                if (!cur) return nullptr;
            } else if (sym && (sym->qualifiers & MGL_AST_Q_UNIFORM)) {
                cur = bufferLoad(cg, cg.bufferOffsets[name],
                                 llvmType(t, *cg.ctx));
            } else {
                cur = llvm::UndefValue::get(llvmType(t, *cg.ctx));
            }
            v = emitMatrixBinOp(cg, binop, cur, v);
            if (!v)
                v = emitNumericBinOp(cg, binop, cur, rhsV, t,
                    exprType(cg, e->u.assign.rhs, mod, locals));
            if (!v) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: compound assign unsupported "
                                        "for this type in M1");
                return nullptr;
            }
        }
        if (strcmp(name, "gl_Position") == 0) {
            if (!cg.position.written) {
                cg.position.name = name;
                cg.position.type.scalar = MGLIR_SCALAR_FLOAT;
                cg.position.type.vec = 4;
                cg.position.kind = VarSym::OUTPUT;
            }
            cg.position.written = true;
            cg.lvalues[name] = v;
            storeStageOut(cg, name, v);
            if (diagAssign)
                fprintf(stderr, "MGL GS ASSIGN gl_Position rhs=%s typeId=%u block=%s\n",
                        v->getName().str().c_str(),
                        (unsigned)v->getType()->getTypeID(),
                        cg.b->GetInsertBlock()->getName().str().c_str());
            return v;
        }
        if (strcmp(name, "gl_PointSize") == 0) {
            cg.pointSize = true;
            cg.lvalues[name] = coerceScalar(cg, v, MGLIR_SCALAR_FLOAT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return v;
        }
        if (strcmp(name, "gl_PrimitiveID") == 0) {
            if (!cg.isGeometry) {
                cg.err = 1;
                cg.errmsg = "codegen: gl_PrimitiveID written outside a "
                            "geometry shader";
                return nullptr;
            }
            cg.primitiveIdWritten = true;
            cg.lvalues[name] = coerceScalar(cg, v, MGLIR_SCALAR_INT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return v;
        }
        if (strcmp(name, "gl_Layer") == 0 ||
            strcmp(name, "gl_ViewportIndex") == 0) {
            cg.layerViewport = true;
            cg.lvalues[name] = coerceScalar(cg, v, MGLIR_SCALAR_INT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return v;
        }
        if (strcmp(name, "gl_FragDepth") == 0) {
            /* Fragment depth output; carried in the struct return (see
             * assembleReturn).  Unwritten paths keep 1.0. */
            cg.lvalues[name] = coerceScalar(cg, v, MGLIR_SCALAR_FLOAT);
            storeStageOut(cg, name, cg.lvalues[name]);
            return v;
        }
        auto lit = locals.find(name);
        if (lit != locals.end()) {
            v = coerceScalar(cg, v, lit->second.scalar,
                             exprType(cg, e->u.assign.rhs, mod, locals).scalar);
            /* Memory-backed scalar arrays: whole-array assign must store
             * into the alloca; INDEX reads only from arrayMem. */
            auto amit = cg.arrayMem.find(name);
            if (amit != cg.arrayMem.end()) {
                cg.b->CreateAlignedStore(v, amit->second, llvm::Align(4));
                cg.lvalues.erase(name);
            } else {
                cg.lvalues[name] = v;
            }
            return v;
        }
        const MGLIRSymbol *sym = findSymbol(mod, name);
        if (!sym) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: assignment target '") + name +
                        "' is not a declared symbol";
            return nullptr;
        }
        v = coerceScalar(cg, v, typeFromIR(sym->type).scalar);
        {
            auto amit = cg.arrayMem.find(name);
            if (amit != cg.arrayMem.end()) {
                cg.b->CreateAlignedStore(v, amit->second, llvm::Align(4));
                return v;
            }
        }
        if (sym->qualifiers & MGL_AST_Q_BUFFER) {
            emitSSBOWrite(cg, lhs, sym, mod, locals, v);
            return v;
        }
        if (sym->qualifiers & MGL_AST_Q_UNIFORM) {
            bufferStore(cg, cg.bufferOffsets[name],
                        llvmType(typeFromIR(sym->type), *cg.ctx), v);
            return v;
        }
        cg.lvalues[name] = v;
        storeStageOut(cg, name, v);
        return v;
    }
    case MGL_EXPR_TERNARY: {
        llvm::Value *c = emitExpr(cg, e->u.ternary.cond, mod, locals);
        llvm::Value *tv = emitExpr(cg, e->u.ternary.then, mod, locals);
        llvm::Value *ev = emitExpr(cg, e->u.ternary.else_, mod, locals);
        if (!c || !tv || !ev) return nullptr;
        if (!c->getType()->isIntegerTy(1)) {
            cg.err = 1;
            cg.errmsg = "codegen: ternary condition must be a scalar bool";
            return nullptr;
        }
        if (tv->getType() != ev->getType()) {
            MType tt = exprType(cg, e->u.ternary.then, mod, locals);
            MType et = exprType(cg, e->u.ternary.else_, mod, locals);
            MType ct = exprType(cg, e, mod, locals);
            tv = coerceScalar(cg, tv, ct.scalar, tt.scalar);
            ev = coerceScalar(cg, ev, ct.scalar, et.scalar);
        }
        return cg.b->CreateSelect(c, tv, ev);
    }
    default:
        cg.err = 1;
        cg.errmsg = std::string("codegen: unsupported construct kind ") +
                    std::to_string(e->kind);
        return nullptr;
    }
}

/* imageAtomic/imageLoadStore/texelFetch live in air_resources.cpp (Phase 6.1). */



} /* namespace mgl::air */
