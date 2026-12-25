/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Phase 6.1 split of mgl_air_backend.cpp:
 * SIMD/subgroup builtins, constructors, derivatives, subroutines,
 * user-function inlining, geometry stream calls, exprType, and math facade.
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Attributes.h"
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
#include "mgl_air_reflect.h"
#include "mgl_shader_abi.h"
#include "mgl_env_flags.h"
#include "mgl_air_codegen.h"
#include "mgl_air_backend_internal.h"

namespace mgl::air {

llvm::CallInst *callAirSIMDFn(Codegen &cg, const char *name,
                                     llvm::Type *retTy,
                                     llvm::ArrayRef<llvm::Value *> args) {
    auto *call = llvm::cast<llvm::CallInst>(callAirFn(cg, name, retTy, args));
    call->addFnAttr(llvm::Attribute::Convergent);
    call->addFnAttr(llvm::Attribute::NoUnwind);
    call->addFnAttr(llvm::Attribute::WillReturn);
    if (llvm::Function *callee = call->getCalledFunction()) {
        callee->addFnAttr(llvm::Attribute::Convergent);
        callee->addFnAttr(llvm::Attribute::NoUnwind);
        callee->addFnAttr(llvm::Attribute::WillReturn);
        callee->addFnAttr(llvm::Attribute::MustProgress);
    }
    return call;
}

llvm::Value *subgroupLane(Codegen &cg) {
    if (cg.subgroupInvocation) return cg.subgroupInvocation;
    llvm::BasicBlock *savedBB = cg.b->GetInsertBlock();
    auto savedPt = cg.b->GetInsertPoint();
    llvm::BasicBlock &entry = cg.fn->getEntryBlock();
    cg.b->SetInsertPoint(&entry, entry.begin());
    if (cg.isTessControl && cg.invocationPos) {
        /* TCS dispatches one threadgroup per patch with one thread per output
         * invocation, so its linear thread position is already the SIMD lane. */
        cg.subgroupInvocation = cg.b->CreateExtractElement(
            cg.invocationPos, cg.b->getInt32(0), "subgroup.lane");
    } else {
        cg.subgroupInvocation = callAirSIMDFn(
            cg, "air.simd_prefix_exclusive_sum.u.i32", cg.b->getInt32Ty(),
            {cg.b->getInt32(1)});
        cg.subgroupInvocation->setName("subgroup.lane");
    }
    cg.b->SetInsertPoint(savedBB, savedPt);
    return cg.subgroupInvocation;
}

llvm::Value *subgroupMask(Codegen &cg, const char *name) {
    llvm::Value *lane = subgroupLane(cg);
    llvm::Value *lane64 = cg.b->CreateZExt(lane, cg.b->getInt64Ty());
    llvm::Value *one = cg.b->getInt64(1);
    if (strcmp(name, "gl_SubGroupEqMaskARB") == 0 ||
        strcmp(name, "gl_SubgroupEqMask") == 0)
        return cg.b->CreateShl(one, lane64);
    if (strcmp(name, "gl_SubGroupLtMaskARB") == 0 ||
        strcmp(name, "gl_SubgroupLtMask") == 0)
        return cg.b->CreateSub(cg.b->CreateShl(one, lane64), one);
    if (strcmp(name, "gl_SubGroupLeMaskARB") == 0 ||
        strcmp(name, "gl_SubgroupLeMask") == 0) {
        llvm::Value *next = cg.b->CreateAdd(lane64, one);
        return cg.b->CreateSub(cg.b->CreateShl(one, next), one);
    }
    llvm::Value *valid = cg.b->getInt64(UINT64_C(0xffffffff));
    if (strcmp(name, "gl_SubGroupGeMaskARB") == 0 ||
        strcmp(name, "gl_SubgroupGeMask") == 0)
        return cg.b->CreateAnd(cg.b->CreateShl(valid, lane64), valid);
    if (strcmp(name, "gl_SubGroupGtMaskARB") == 0 ||
        strcmp(name, "gl_SubgroupGtMask") == 0)
        return cg.b->CreateAnd(
            cg.b->CreateShl(valid, cg.b->CreateAdd(lane64, one)), valid);
    return nullptr;
}

/* Pack a u64 ballot/mask into KHR's uvec4 (AGX size 32 → only .x is live). */
llvm::Value *uvec4FromU64(Codegen &cg, llvm::Value *bits64) {
    auto *vt = llvm::FixedVectorType::get(cg.b->getInt32Ty(), 4);
    llvm::Value *lo = cg.b->CreateTrunc(bits64, cg.b->getInt32Ty());
    llvm::Value *hi = cg.b->CreateTrunc(
        cg.b->CreateLShr(bits64, cg.b->getInt64(32)), cg.b->getInt32Ty());
    llvm::Value *r = llvm::UndefValue::get(vt);
    r = cg.b->CreateInsertElement(r, lo, (uint64_t)0);
    r = cg.b->CreateInsertElement(r, hi, (uint64_t)1);
    r = cg.b->CreateInsertElement(r, cg.b->getInt32(0), (uint64_t)2);
    r = cg.b->CreateInsertElement(r, cg.b->getInt32(0), (uint64_t)3);
    return r;
}

static llvm::Value *u64FromUvec4(Codegen &cg, llvm::Value *uv4) {
    if (uv4->getType()->isIntegerTy(64)) return uv4;
    llvm::Value *lo = cg.b->CreateZExt(
        cg.b->CreateExtractElement(uv4, (uint64_t)0), cg.b->getInt64Ty());
    llvm::Value *hi = cg.b->CreateZExt(
        cg.b->CreateExtractElement(uv4, (uint64_t)1), cg.b->getInt64Ty());
    return cg.b->CreateOr(lo, cg.b->CreateShl(hi, cg.b->getInt64(32)));
}

static llvm::Value *emitSimdUnaryOnScalars(
    Codegen &cg, const char *airBase, llvm::Value *value, bool signedInt) {
    auto one = [&](llvm::Value *c) -> llvm::Value * {
        const char *suf = nullptr;
        if (c->getType()->isFloatTy())
            suf = ".f32";
        else if (c->getType()->isIntegerTy(32))
            suf = signedInt ? ".s.i32" : ".u.i32";
        else if (c->getType()->isIntegerTy(1)) {
            /* Logical reduce: zext to i32 then and/or. */
            c = cg.b->CreateZExt(c, cg.b->getInt32Ty());
            std::string nm = std::string(airBase) + ".u.i32";
            llvm::Value *r =
                callAirSIMDFn(cg, nm.c_str(), cg.b->getInt32Ty(), {c});
            return cg.b->CreateICmpNE(r, cg.b->getInt32(0));
        }
        if (!suf) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: unsupported simd operand type for ") +
                        airBase;
            return nullptr;
        }
        std::string nm = std::string(airBase) + suf;
        return callAirSIMDFn(cg, nm.c_str(), c->getType(), {c});
    };
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(value->getType())) {
        llvm::Value *r = llvm::UndefValue::get(value->getType());
        for (unsigned i = 0; i < vt->getNumElements(); ++i) {
            llvm::Value *c = one(cg.b->CreateExtractElement(value, i));
            if (!c) return nullptr;
            r = cg.b->CreateInsertElement(r, c, i);
        }
        return r;
    }
    return one(value);
}

static llvm::Value *emitSimdShuffleOnScalars(
    Codegen &cg, const char *airBase, llvm::Value *value, llvm::Value *lane16) {
    auto one = [&](llvm::Value *c) -> llvm::Value * {
        const char *suf = nullptr;
        if (c->getType()->isFloatTy()) suf = ".f32";
        else if (c->getType()->isIntegerTy(32)) suf = ".u.i32";
        else if (c->getType()->isIntegerTy(1)) {
            c = cg.b->CreateZExt(c, cg.b->getInt32Ty());
            std::string name = std::string(airBase) + ".u.i32";
            llvm::Value *r = callAirSIMDFn(
                cg, name.c_str(), cg.b->getInt32Ty(), {c, lane16});
            return cg.b->CreateICmpNE(r, cg.b->getInt32(0));
        } else {
            cg.err = 1;
            cg.errmsg = std::string("codegen: unsupported shuffle type for ") +
                        airBase;
            return nullptr;
        }
        std::string name = std::string(airBase) + suf;
        c = cg.b->CreateFreeze(c);
        return callAirSIMDFn(cg, name.c_str(), c->getType(), {c, lane16});
    };
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(value->getType())) {
        llvm::Value *r = llvm::UndefValue::get(value->getType());
        for (unsigned i = 0; i < vt->getNumElements(); ++i) {
            llvm::Value *c = one(cg.b->CreateExtractElement(value, i));
            if (!c) return nullptr;
            r = cg.b->CreateInsertElement(r, c, i);
        }
        return r;
    }
    return one(value);
}

/* GL_KHR_shader_subgroup_* → AIR simd/quad.  Returns nullptr if name is not
 * a KHR subgroup op (caller continues).  Sets cg.err on real failures. */
llvm::Value *emitSubgroupKHR(Codegen &cg, const MGLExpr *e,
                                    const char *name, const MGLIRModule *mod,
                                    const std::map<std::string, MType> &locals) {
    if (!name || strncmp(name, "subgroup", 8) != 0) return nullptr;
    /* Do not hijack user-defined helpers named subgroup* (e.g. ARB_shader_ballot
     * shaders defining `bool subgroupBallotBitExtract(uint64_t, uint)`). */
    if (mod) {
        for (uint32_t si = 0; si < mod->symbol_count; ++si) {
            const MGLIRSymbol *fs = mod->symbols[si];
            if (fs && fs->is_function && fs->name &&
                strcmp(fs->name, name) == 0 &&
                fs->param_count == e->u.call.arg_count) {
                return nullptr;
            }
        }
    }

    auto arg = [&](uint32_t i) -> llvm::Value * {
        return emitExpr(cg, e->u.call.args[i], mod, locals);
    };

        if (strcmp(name, "subgroupBarrier") == 0 ||
        strcmp(name, "subgroupMemoryBarrier") == 0 ||
        strcmp(name, "subgroupMemoryBarrierBuffer") == 0 ||
        strcmp(name, "subgroupMemoryBarrierShared") == 0 ||
        strcmp(name, "subgroupMemoryBarrierImage") == 0) {
            /* Same policy as memoryBarrier*: wg.barrier is illegal in VS/FS. */
            unsigned flags = 1u | 2u | 4u;
            if (strcmp(name, "subgroupMemoryBarrierShared") == 0)
                flags = 2u;
            else if (strcmp(name, "subgroupMemoryBarrierBuffer") == 0)
                flags = 1u;
            else if (strcmp(name, "subgroupMemoryBarrierImage") == 0)
                flags = 4u;
            else if (strcmp(name, "subgroupBarrier") == 0)
                flags = 1u | 2u; /* exec + mem; no image flag required */
            cg.imageStoreFwd.clear();
            if (cg.isCompute || cg.isTessControl || cg.isGeometry ||
                cg.isTESCompute) {
                llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
                llvm::Type *i32 = cg.b->getInt32Ty();
                callAirFn(cg, "air.wg.barrier", voidTy,
                          {llvm::ConstantInt::get(i32, flags),
                           llvm::ConstantInt::get(i32, 1)});
            }
            return cg.b->getInt32(0);
    }
    if (strcmp(name, "subgroupElect") == 0)
        return callAirSIMDFn(cg, "air.simd_is_first", cg.b->getInt1Ty(), {});
    if (strcmp(name, "subgroupAny") == 0 || strcmp(name, "subgroupAll") == 0) {
        llvm::Value *v = arg(0);
        if (!v) return nullptr;
        if (!v->getType()->isIntegerTy(1))
            v = cg.b->CreateICmpNE(v, llvm::Constant::getNullValue(v->getType()));
        return callAirSIMDFn(cg,
                             strcmp(name, "subgroupAny") == 0 ? "air.simd_any"
                                                              : "air.simd_all",
                             cg.b->getInt1Ty(), {v});
    }
    if (strcmp(name, "subgroupAllEqual") == 0) {
        llvm::Value *v = arg(0);
        if (!v) return nullptr;
        /* allEqual(v) ⇔ all(v == broadcastFirst(v)). */
        llvm::Value *first = emitSimdUnaryOnScalars(
            cg, "air.simd_broadcast_first", v, /*signed*/ false);
        if (!first) return nullptr;
        llvm::Value *eq;
        if (v->getType()->isFPOrFPVectorTy())
            eq = cg.b->CreateFCmpOEQ(v, first);
        else
            eq = cg.b->CreateICmpEQ(v, first);
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(eq->getType())) {
            llvm::Value *all = cg.b->CreateExtractElement(eq, (uint64_t)0);
            for (unsigned i = 1; i < vt->getNumElements(); ++i)
                all = cg.b->CreateAnd(
                    all, cg.b->CreateExtractElement(eq, i));
            eq = all;
        }
        return callAirSIMDFn(cg, "air.simd_all", cg.b->getInt1Ty(), {eq});
    }
    if (strcmp(name, "subgroupBallot") == 0) {
        llvm::Value *p = arg(0);
        if (!p) return nullptr;
        if (!p->getType()->isIntegerTy(1))
            p = cg.b->CreateICmpNE(p, llvm::Constant::getNullValue(p->getType()));
        llvm::Value *bits = callAirSIMDFn(cg, "air.simd_ballot.i64",
                                          cg.b->getInt64Ty(), {p});
        return uvec4FromU64(cg, bits);
    }
    if (strcmp(name, "subgroupInverseBallot") == 0 ||
        strcmp(name, "subgroupBallotBitExtract") == 0) {
        llvm::Value *mask = arg(0);
        if (!mask) return nullptr;
        llvm::Value *bits = u64FromUvec4(cg, mask);
        llvm::Value *idx =
            strcmp(name, "subgroupInverseBallot") == 0
                ? subgroupLane(cg)
                : arg(1);
        if (!idx) return nullptr;
        idx = cg.b->CreateZExtOrTrunc(idx, cg.b->getInt64Ty());
        llvm::Value *bit = cg.b->CreateAnd(
            cg.b->CreateLShr(bits, idx), cg.b->getInt64(1));
        return cg.b->CreateICmpNE(bit, cg.b->getInt64(0));
    }
    if (strcmp(name, "subgroupBallotBitCount") == 0 ||
        strcmp(name, "subgroupBallotInclusiveBitCount") == 0 ||
        strcmp(name, "subgroupBallotExclusiveBitCount") == 0 ||
        strcmp(name, "subgroupBallotFindLSB") == 0 ||
        strcmp(name, "subgroupBallotFindMSB") == 0) {
        llvm::Value *mask = arg(0);
        if (!mask) return nullptr;
        llvm::Value *bits = u64FromUvec4(cg, mask);
        if (strcmp(name, "subgroupBallotBitCount") == 0) {
            llvm::Value *pop = cg.b->CreateUnaryIntrinsic(
                llvm::Intrinsic::ctpop, bits);
            return cg.b->CreateTrunc(pop, cg.b->getInt32Ty());
        }
        if (strcmp(name, "subgroupBallotFindLSB") == 0) {
            /* cttz; if bits==0 result is undef — return 0xFFFFFFFF per GLSL. */
            llvm::Value *z = cg.b->CreateICmpEQ(bits, cg.b->getInt64(0));
            llvm::Value *tz = cg.b->CreateBinaryIntrinsic(
                llvm::Intrinsic::cttz, bits, cg.b->getInt1(true));
            return cg.b->CreateSelect(
                z, cg.b->getInt32(0xffffffffu),
                cg.b->CreateTrunc(tz, cg.b->getInt32Ty()));
        }
        if (strcmp(name, "subgroupBallotFindMSB") == 0) {
            llvm::Value *z = cg.b->CreateICmpEQ(bits, cg.b->getInt64(0));
            llvm::Value *lz = cg.b->CreateBinaryIntrinsic(
                llvm::Intrinsic::ctlz, bits, cg.b->getInt1(true));
            llvm::Value *msb =
                cg.b->CreateSub(cg.b->getInt64(63), lz);
            return cg.b->CreateSelect(
                z, cg.b->getInt32(0xffffffffu),
                cg.b->CreateTrunc(msb, cg.b->getInt32Ty()));
        }
        /* Inclusive/exclusive bit count relative to this lane. */
        llvm::Value *lane = subgroupLane(cg);
        llvm::Value *lane64 = cg.b->CreateZExt(lane, cg.b->getInt64Ty());
        llvm::Value *one = cg.b->getInt64(1);
        llvm::Value *below = cg.b->CreateSub(cg.b->CreateShl(one, lane64), one);
        llvm::Value *upto = cg.b->CreateSub(
            cg.b->CreateShl(one, cg.b->CreateAdd(lane64, one)), one);
        llvm::Value *sel =
            strcmp(name, "subgroupBallotInclusiveBitCount") == 0 ? upto : below;
        llvm::Value *masked = cg.b->CreateAnd(bits, sel);
        llvm::Value *pop = cg.b->CreateUnaryIntrinsic(
            llvm::Intrinsic::ctpop, masked);
        return cg.b->CreateTrunc(pop, cg.b->getInt32Ty());
    }
    if (strcmp(name, "subgroupBroadcastFirst") == 0) {
        llvm::Value *v = arg(0);
        return v ? emitSimdUnaryOnScalars(cg, "air.simd_broadcast_first", v,
                                          false)
                 : nullptr;
    }
    if (strcmp(name, "subgroupBroadcast") == 0 ||
        strcmp(name, "subgroupShuffle") == 0) {
        llvm::Value *v = arg(0);
        llvm::Value *id = arg(1);
        if (!v || !id) return nullptr;
        llvm::Value *lane16 =
            cg.b->CreateZExtOrTrunc(id, cg.b->getInt16Ty());
        return emitSimdShuffleOnScalars(cg, "air.simd_shuffle", v, lane16);
    }
    if (strcmp(name, "subgroupShuffleXor") == 0 ||
        strcmp(name, "subgroupShuffleUp") == 0 ||
        strcmp(name, "subgroupShuffleDown") == 0) {
        llvm::Value *v = arg(0);
        llvm::Value *delta = arg(1);
        if (!v || !delta) return nullptr;
        llvm::Value *d16 =
            cg.b->CreateZExtOrTrunc(delta, cg.b->getInt16Ty());
        const char *base =
            strcmp(name, "subgroupShuffleXor") == 0   ? "air.simd_shuffle_xor"
            : strcmp(name, "subgroupShuffleUp") == 0  ? "air.simd_shuffle_up"
                                                      : "air.simd_shuffle_down";
        return emitSimdShuffleOnScalars(cg, base, v, d16);
    }
    if (strcmp(name, "subgroupAdd") == 0 ||
        strcmp(name, "subgroupMul") == 0 ||
        strcmp(name, "subgroupMin") == 0 ||
        strcmp(name, "subgroupMax") == 0 ||
        strcmp(name, "subgroupAnd") == 0 ||
        strcmp(name, "subgroupOr") == 0 ||
        strcmp(name, "subgroupXor") == 0 ||
        strcmp(name, "subgroupInclusiveAdd") == 0 ||
        strcmp(name, "subgroupInclusiveMul") == 0 ||
        strcmp(name, "subgroupExclusiveAdd") == 0 ||
        strcmp(name, "subgroupExclusiveMul") == 0) {
        llvm::Value *v = arg(0);
        if (!v) return nullptr;
        MType at = exprType(cg, e->u.call.args[0], mod, locals);
        const bool isAndOrXor =
            strcmp(name, "subgroupAnd") == 0 ||
            strcmp(name, "subgroupOr") == 0 ||
            strcmp(name, "subgroupXor") == 0;
        if (isAndOrXor &&
            (at.scalar == MGLIR_SCALAR_FLOAT || at.scalar == MGLIR_SCALAR_DOUBLE ||
             v->getType()->isFPOrFPVectorTy())) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: ") + name +
                        " requires an integer or boolean type";
            return nullptr;
        }
        /* Min/Max/And/Or/Xor: .s.i32 for signed int, .u.i32 otherwise. */
        bool signedInt = at.scalar == MGLIR_SCALAR_INT;
        const char *base =
            strcmp(name, "subgroupAdd") == 0            ? "air.simd_sum"
            : strcmp(name, "subgroupMul") == 0          ? "air.simd_product"
            : strcmp(name, "subgroupMin") == 0          ? "air.simd_min"
            : strcmp(name, "subgroupMax") == 0          ? "air.simd_max"
            : strcmp(name, "subgroupAnd") == 0          ? "air.simd_and"
            : strcmp(name, "subgroupOr") == 0           ? "air.simd_or"
            : strcmp(name, "subgroupXor") == 0          ? "air.simd_xor"
            : strcmp(name, "subgroupInclusiveAdd") == 0 ? "air.simd_prefix_inclusive_sum"
            : strcmp(name, "subgroupInclusiveMul") == 0 ? "air.simd_prefix_inclusive_product"
            : strcmp(name, "subgroupExclusiveAdd") == 0 ? "air.simd_prefix_exclusive_sum"
                                                        : "air.simd_prefix_exclusive_product";
        return emitSimdUnaryOnScalars(cg, base, v, signedInt);
    }
    if (strcmp(name, "subgroupQuadBroadcast") == 0) {
        llvm::Value *v = arg(0);
        llvm::Value *id = arg(1);
        if (!v || !id) return nullptr;
        return emitSimdShuffleOnScalars(
            cg, "air.quad_broadcast", v,
            cg.b->CreateZExtOrTrunc(id, cg.b->getInt16Ty()));
    }
    if (strcmp(name, "subgroupQuadSwapHorizontal") == 0 ||
        strcmp(name, "subgroupQuadSwapVertical") == 0 ||
        strcmp(name, "subgroupQuadSwapDiagonal") == 0) {
        llvm::Value *v = arg(0);
        if (!v) return nullptr;
        /* Metal quad_shuffle_xor masks: H=1, V=2, D=3. */
        unsigned mask =
            strcmp(name, "subgroupQuadSwapHorizontal") == 0   ? 1u
            : strcmp(name, "subgroupQuadSwapVertical") == 0   ? 2u
                                                              : 3u;
        return emitSimdShuffleOnScalars(cg, "air.quad_shuffle_xor", v,
                                        cg.b->getInt16(mask));
    }
    cg.err = 1;
    cg.errmsg = std::string("codegen: unsupported subgroup op '") + name + "'";
    return nullptr;
}


/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
bool emitCallConstructors(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    /* User struct constructors: S(a,b,...) and S[](…).  Must run before
     * the generic array-ctor path so element type stays a struct. */
    {
        auto sit = cg.structTypes.find(name);
        if (sit != cg.structTypes.end()) {
            const MGLIRType *st = sit->second;
            if (e->u.call.is_array_ctor) {
                uint32_t n = e->u.call.arg_count;
                llvm::Type *eltTy = llvmTypeFromIR(st, *cg.ctx);
                llvm::Value *res = llvm::UndefValue::get(
                    llvm::ArrayType::get(eltTy, n ? n : 1u));
                for (uint32_t a = 0; a < n; a++) {
                    llvm::Value *arg =
                        emitExpr(cg, e->u.call.args[a], mod, locals);
                    if (!arg) return true;
                    if (arg->getType() != eltTy)
                        arg = cg.b->CreateBitCast(arg, eltTy);
                    res = cg.b->CreateInsertValue(res, arg, a);
                }
                return (*out = res, true);
            }
            if (e->u.call.arg_count != st->member_count) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: constructor '") + name +
                            "' expects " +
                            std::to_string(st->member_count) +
                            " argument(s)";
                return true;
            }
            llvm::Type *sty = llvmTypeFromIR(st, *cg.ctx);
            llvm::Value *res = llvm::UndefValue::get(sty);
            for (uint32_t a = 0; a < e->u.call.arg_count; a++) {
                llvm::Value *arg =
                    emitExpr(cg, e->u.call.args[a], mod, locals);
                if (!arg) return true;
                llvm::Type *want =
                    llvmTypeFromIR(st->members[a], *cg.ctx);
                if (arg->getType() != want) {
                    if (arg->getType()->isIntOrIntVectorTy() ||
                        arg->getType()->isFPOrFPVectorTy())
                        arg = coerceScalar(
                            cg, arg, typeFromIR(st->members[a]).scalar);
                    else
                        arg = cg.b->CreateBitCast(arg, want);
                }
                res = cg.b->CreateInsertValue(res, arg, a);
            }
            return (*out = res, true);
        }
    }
    /* Array constructors: int[](a,b,...) / vecN[](...). Must run before
     * scalar `int`/`float` constructors — those share the same callee
     * name and would reject multi-arg array forms. */
    if (e->u.call.is_array_ctor) {
        llvm::Value *res = llvm::UndefValue::get(llvmType(
            exprType(cg, e, mod, locals), *cg.ctx));
        if (e->u.call.arg_count == 0) return (*out = res, true);
        MType et = exprType(cg, e, mod, locals);
        et.arr = 0;
        llvm::Type *eltTy = llvmType(et, *cg.ctx);
        for (uint32_t a = 0; a < e->u.call.arg_count; a++) {
            llvm::Value *arg = emitExpr(cg, e->u.call.args[a], mod, locals);
            if (!arg) return true;
            if (arg->getType() != eltTy) {
                if (arg->getType()->isIntOrIntVectorTy() ||
                    arg->getType()->isFPOrFPVectorTy())
                    arg = coerceScalar(cg, arg, et.scalar);
                else
                    arg = cg.b->CreateBitCast(arg, eltTy);
            }
            res = cg.b->CreateInsertValue(res, arg, a);
        }
        return (*out = res, true);
    }
    /* ARB_bindless_texture: sampler*(uvec2|uint64_t) / image*(uvec2|uint64_t)
     * convert a 64-bit handle (uvec2 lo/hi or uint64_t) into an opaque handle
     * carried in SSA as i64. */
    if (cg.resources.bindlessHeapPtr &&
        parseBindlessOpaqueCtor(name, nullptr, nullptr, nullptr, nullptr)) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: bindless constructor '") + name +
                        "' expects 1 argument";
            return true;
        }
        llvm::Value *arg = emitExpr(cg, e->u.call.args[0], mod, locals);
        if (!arg) return true;
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(arg->getType())) {
            if (vt->getNumElements() == 2u &&
                vt->getElementType()->isIntegerTy(32)) {
                return (*out = cg.b->CreateBitCast(arg, cg.b->getInt64Ty()),
                        true);
            }
        }
        if (arg->getType()->isIntegerTy(64))
            return (*out = arg, true);
        if (arg->getType()->isIntegerTy(32))
            return (*out = cg.b->CreateZExt(arg, cg.b->getInt64Ty()), true);
        cg.err = 1;
        cg.errmsg = std::string("codegen: bindless constructor '") + name +
                    "' requires uvec2 or uint64_t";
        return true;
    }
    /* Scalar constructors / conversions.
     * `double` is an i64 IEEE754 payload (AGX has no f64 ALU). */
    if (strcmp(name, "float") == 0 || strcmp(name, "double") == 0 ||
        strcmp(name, "int") == 0 || strcmp(name, "uint") == 0 ||
        strcmp(name, "int64_t") == 0 || strcmp(name, "uint64_t") == 0 ||
        strcmp(name, "bool") == 0) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: constructor '") + name +
                        "' expects 1 argument";
            return true;
        }
        llvm::Value *arg = emitExpr(cg, e->u.call.args[0], mod, locals);
        if (!arg) return true;
        /* GLSL 4.60 §5.4.2: scalar(vec) / scalar(mat) take the first
         * component.  coerceScalar preserves vector shape, so peel
         * here — otherwise float(vec4) stays <4 x float> and a later
         * store into float* fails Metal materializeAll. */
        if (auto *fvt = llvm::dyn_cast<llvm::FixedVectorType>(
                arg->getType())) {
            (void)fvt;
            arg = cg.b->CreateExtractElement(
                arg, llvm::ConstantInt::get(
                         llvm::Type::getInt32Ty(*cg.ctx), 0));
        } else if (auto *arrTy = llvm::dyn_cast<llvm::ArrayType>(
                       arg->getType())) {
            llvm::Value *col0 = cg.b->CreateExtractValue(arg, 0);
            if (col0->getType()->isVectorTy())
                arg = cg.b->CreateExtractElement(
                    col0, llvm::ConstantInt::get(
                              llvm::Type::getInt32Ty(*cg.ctx), 0));
            else
                arg = col0;
            (void)arrTy;
        }
        MGLIRScalar want = MGLIR_SCALAR_FLOAT;
        if (strcmp(name, "double") == 0) want = MGLIR_SCALAR_DOUBLE;
        else if (strcmp(name, "uint") == 0) want = MGLIR_SCALAR_UINT;
        else if (strcmp(name, "int") == 0) want = MGLIR_SCALAR_INT;
        else if (strcmp(name, "uint64_t") == 0) want = MGLIR_SCALAR_UINT64;
        else if (strcmp(name, "int64_t") == 0) want = MGLIR_SCALAR_INT64;
        else if (strcmp(name, "bool") == 0) want = MGLIR_SCALAR_BOOL;
        /* Scalar conversions need the source's signedness too: `float(x)`
         * on an unsigned x must use UIToFP (SIToFP would yield a negative
         * float for x >= 2^31).  The argument expression's scalar still
         * describes the peeled component when the argument is a vector or
         * matrix (scalar(vec) takes component 0 of the same element type). */
        return (*out = coerceScalar(cg, arg, want,
                            exprType(cg, e->u.call.args[0], mod,
                                     locals).scalar), true);
    }
    /* Vector constructors: [di]uvec/bvec/vec2..4. */
    const char *vn = name;
    MGLIRScalar velt = MGLIR_SCALAR_FLOAT;
    uint32_t vlanes = 0;
    if (strncmp(vn, "ivec", 4) == 0 || strncmp(vn, "uvec", 4) == 0 ||
        strncmp(vn, "bvec", 4) == 0) {
        velt = vn[0] == 'i' ? MGLIR_SCALAR_INT
             : vn[0] == 'u' ? MGLIR_SCALAR_UINT
                            : MGLIR_SCALAR_BOOL;
        vn += 4;
    } else if (strncmp(vn, "dvec", 4) == 0) {
        /* Float SSA carrier — AGX rejects <N x i64> (see llvmType). */
        velt = MGLIR_SCALAR_FLOAT;
        vn += 4;
    } else if (strncmp(vn, "vec", 3) == 0) {
        vn += 3;
    } else {
        vn = nullptr;
    }
    if (vn && vn[0] >= '2' && vn[0] <= '4' && vn[1] == '\0') {
        vlanes = (uint32_t)(vn[0] - '0');
        /* ARB_bindless_texture: uvec2(sampler/image) bitcasts i64 handle. */
        if (vlanes == 2u && velt == MGLIR_SCALAR_UINT &&
            e->u.call.arg_count == 1u && cg.resources.bindlessHeapPtr) {
            const MGLIRType *aIR =
                exprIRType(cg, e->u.call.args[0], mod, locals);
            if (aIR && (aIR->kind == MGLIR_TYPE_SAMPLER ||
                        aIR->kind == MGLIR_TYPE_IMAGE)) {
                llvm::Value *hv = emitExpr(cg, e->u.call.args[0], mod, locals);
                if (!hv) return true;
                llvm::Type *v2i32 =
                    llvm::FixedVectorType::get(cg.b->getInt32Ty(), 2);
                if (hv->getType()->isIntegerTy(64))
                    return (*out = cg.b->CreateBitCast(hv, v2i32), true);
            }
        }
        llvm::Type *eltTy = llvmScalar(velt, *cg.ctx);
        llvm::Type *vt = llvm::FixedVectorType::get(eltTy, vlanes);
        llvm::Value *res = llvm::Constant::getNullValue(vt);
        /* Source signedness, refreshed per constructor argument below.
         * coerceScalar cannot recover it from the LLVM value (i32 has no
         * signedness), so the vector-constructor path must pass it: a
         * `vec4(someUvec4)` has to convert with UIToFP, otherwise every
         * component >= 2^31 becomes negative (CTS texture_repeat_mode's
         * `color = vec4(ci)/255.0` reads back as 0 instead of 255). */
        MGLIRScalar ctorSrcScalar = MGLIR_SCALAR_VOID;
        auto coerceComp = [&](llvm::Value *x) -> llvm::Value * {
            if (velt == MGLIR_SCALAR_BOOL) {
                if (x->getType()->isFloatingPointTy())
                    return cg.b->CreateFCmpUNE(
                        x, llvm::ConstantFP::get(x->getType(), 0.0));
                if (x->getType()->isIntegerTy(1))
                    return x;
                return cg.b->CreateICmpNE(
                    x, llvm::Constant::getNullValue(x->getType()));
            }
            return coerceScalar(cg, x, velt, ctorSrcScalar);
        };
        auto insertComp = [&](llvm::Value *x, uint32_t slot) {
            x = coerceComp(x);
            return cg.b->CreateInsertElement(
                res, x,
                llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx),
                                       slot));
        };
        uint32_t slot = 0;
        for (uint32_t a = 0; a < e->u.call.arg_count && slot < vlanes;
             a++) {
            llvm::Value *arg = emitExpr(cg, e->u.call.args[a], mod, locals);
            if (!arg) return true;
            ctorSrcScalar =
                exprType(cg, e->u.call.args[a], mod, locals).scalar;
            if (auto *arrTy = llvm::dyn_cast<llvm::ArrayType>(
                    arg->getType())) {
                /* Matrix: column-major component stream (GLSL 4.60 §5.4.2). */
                uint32_t ncols = (uint32_t)arrTy->getNumElements();
                llvm::Type *colElt = arrTy->getElementType();
                uint32_t nrows = 1;
                if (auto *cv = llvm::dyn_cast<llvm::FixedVectorType>(colElt))
                    nrows = (uint32_t)cv->getNumElements();
                for (uint32_t c = 0; c < ncols && slot < vlanes; c++) {
                    llvm::Value *col = cg.b->CreateExtractValue(arg, c);
                    if (col->getType()->isVectorTy()) {
                        for (uint32_t r = 0; r < nrows && slot < vlanes;
                             r++, slot++) {
                            llvm::Value *x = cg.b->CreateExtractElement(
                                col,
                                llvm::ConstantInt::get(
                                    llvm::Type::getInt32Ty(*cg.ctx), r));
                            res = insertComp(x, slot);
                        }
                    } else {
                        res = insertComp(col, slot++);
                    }
                }
            } else if (!arg->getType()->isVectorTy()) {
                /* Single scalar argument broadcasts (GLSL 4.60 5.4.2);
                 * otherwise one component per scalar. */
                if (e->u.call.arg_count == 1) {
                    llvm::Value *s = coerceComp(arg);
                    for (uint32_t lane = 0; lane < vlanes; lane++)
                        res = cg.b->CreateInsertElement(
                            res, s,
                            llvm::ConstantInt::get(
                                llvm::Type::getInt32Ty(*cg.ctx), lane));
                    return (*out = res, true);
                }
                res = insertComp(arg, slot++);
            } else {
                llvm::FixedVectorType *argTy =
                    llvm::cast<llvm::FixedVectorType>(arg->getType());
                uint32_t argLanes = (uint32_t)argTy->getElementCount()
                                                .getFixedValue();
                for (uint32_t lane = 0;
                     lane < argLanes && slot < vlanes; lane++, slot++) {
                    llvm::Value *x = cg.b->CreateExtractElement(
                        arg, llvm::ConstantInt::get(
                                 llvm::Type::getInt32Ty(*cg.ctx), lane));
                    res = insertComp(x, slot);
                }
            }
        }
        return (*out = res, true);
    }
    /* Matrix constructors: [d]mat2..mat4 / [d]matCxR.
     * dmat uses the float SSA carrier (AGX rejects <N x i64>). */
    uint32_t mcols = 0, mrows = 0;
    MGLIRScalar melt = MGLIR_SCALAR_FLOAT;
    {
        const char *mname = name;
        if (strncmp(mname, "dmat", 4) == 0) {
            melt = MGLIR_SCALAR_FLOAT;
            mname += 4;
        } else if (strncmp(mname, "mat", 3) == 0) {
            mname += 3;
        } else {
            mname = nullptr;
        }
        if (mname) {
            if (mname[0] >= '2' && mname[0] <= '4' && mname[1] == '\0') {
                mcols = mrows = (uint32_t)(mname[0] - '0');
            } else if (mname[0] >= '2' && mname[0] <= '4' && mname[1] == 'x' &&
                       mname[2] >= '2' && mname[2] <= '4' && mname[3] == '\0') {
                mcols = (uint32_t)(mname[0] - '0');
                mrows = (uint32_t)(mname[2] - '0');
            }
        }
    }
    if (mcols) {
        llvm::Type *eltTy = llvmScalar(melt, *cg.ctx);
        llvm::Type *colTy = llvm::FixedVectorType::get(eltTy, mrows);
        llvm::Type *arrTy = llvm::ArrayType::get(colTy, mcols);
        llvm::Value *arr = llvm::UndefValue::get(arrTy);
        auto matOne = [&]() -> llvm::Constant * {
            return llvm::ConstantFP::get(eltTy, 1.0);
        };
        auto matZero = [&]() -> llvm::Constant * {
            return llvm::Constant::getNullValue(eltTy);
        };
        if (e->u.call.arg_count == 1) {
            llvm::Value *s = emitExpr(cg, e->u.call.args[0], mod, locals);
            if (!s) return true;
            if (s->getType()->isArrayTy()) {
                /* matCxR(matSxT): copy the upper-left C×R submatrix from the
                 * argument; the loop fills any out-of-range diagonal entries
                 * with the identity (GLSL 4.60 §5.4.2).  Source may be
                 * smaller or larger. */
                llvm::ArrayType *sa = llvm::cast<llvm::ArrayType>(
                    s->getType());
                llvm::Type *se = sa->getElementType();
                uint32_t sc = (uint32_t)sa->getNumElements();
                uint32_t sr = 0;
                if (auto *sv = llvm::dyn_cast<llvm::FixedVectorType>(se))
                    sr = (uint32_t)sv->getNumElements();
                else
                    sr = 1;
                /* matCxR(matSxT): take the upper-left C×R submatrix; the loop
                 * below fills any out-of-range diagonal entries with the
                 * identity (GLSL 4.60 §5.4.2).  The source may be larger. */
                for (uint32_t c = 0; c < mcols; c++) {
                    llvm::Value *col = llvm::UndefValue::get(colTy);
                    for (uint32_t r = 0; r < mrows; r++) {
                        llvm::Value *x;
                        if (c < sc && r < sr) {
                            x = cg.b->CreateExtractElement(
                                cg.b->CreateExtractValue(s, c),
                                llvm::ConstantInt::get(
                                    llvm::Type::getInt32Ty(*cg.ctx), r));
                            x = coerceScalar(cg, x, melt);
                        } else {
                            x = (r == c) ? (llvm::Value *)matOne()
                                         : (llvm::Value *)matZero();
                        }
                        col = cg.b->CreateInsertElement(col, x,
                            llvm::ConstantInt::get(
                                llvm::Type::getInt32Ty(*cg.ctx), r));
                    }
                    arr = cg.b->CreateInsertValue(arr, col, c);
                }
                return (*out = arr, true);
            }
            if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(s->getType())) {
                /* GLSL 4.60 §5.4.2: matCxR(vecN) packs components in
                 * column-major order. */
                MGLIRScalar srcScalar =
                    exprType(cg, e->u.call.args[0], mod, locals).scalar;
                uint32_t sn = (uint32_t)vt->getNumElements();
                uint32_t idx = 0;
                for (uint32_t c = 0; c < mcols; c++) {
                    llvm::Value *col = llvm::UndefValue::get(colTy);
                    for (uint32_t r = 0; r < mrows; r++, idx++) {
                        llvm::Value *x = (idx < sn)
                            ? coerceScalar(
                                  cg,
                                  cg.b->CreateExtractElement(
                                      s,
                                      llvm::ConstantInt::get(
                                          llvm::Type::getInt32Ty(*cg.ctx),
                                          idx)),
                                  melt, srcScalar)
                            : (llvm::Value *)matZero();
                        col = cg.b->CreateInsertElement(
                            col, x,
                            llvm::ConstantInt::get(
                                llvm::Type::getInt32Ty(*cg.ctx), r));
                    }
                    arr = cg.b->CreateInsertValue(arr, col, c);
                }
                return (*out = arr, true);
            }
            /* matN(f): diagonal scale. */
            s = coerceScalar(cg, s, melt);
            for (uint32_t c = 0; c < mcols; c++) {
                llvm::Value *col = llvm::UndefValue::get(colTy);
                for (uint32_t r = 0; r < mrows; r++) {
                    llvm::Value *x = (r == c) ? s : (llvm::Value *)matZero();
                    col = cg.b->CreateInsertElement(col, x,
                        llvm::ConstantInt::get(
                            llvm::Type::getInt32Ty(*cg.ctx), r));
                }
                arr = cg.b->CreateInsertValue(arr, col, c);
            }
        } else {
            /* GLSL 4.60 §5.4.2: scalars/vectors/matrices fill
             * column-major until cols*rows components are set. */
            uint32_t need = mcols * mrows;
            llvm::SmallVector<llvm::Value *, 16> comps;
            for (uint32_t a = 0;
                 a < e->u.call.arg_count && comps.size() < need; a++) {
                llvm::Value *arg = emitExpr(cg, e->u.call.args[a],
                                            mod, locals);
                if (!arg) return true;
                auto pushf = [&](llvm::Value *x) {
                    comps.push_back(coerceScalar(cg, x, melt));
                };
                if (auto *arrTy = llvm::dyn_cast<llvm::ArrayType>(
                        arg->getType())) {
                    uint32_t ncols = (uint32_t)arrTy->getNumElements();
                    llvm::Type *colElt = arrTy->getElementType();
                    uint32_t nrows = 1;
                    if (auto *cv =
                            llvm::dyn_cast<llvm::FixedVectorType>(colElt))
                        nrows = (uint32_t)cv->getNumElements();
                    for (uint32_t oc = 0;
                         oc < ncols && comps.size() < need; oc++) {
                        llvm::Value *ocol =
                            cg.b->CreateExtractValue(arg, oc);
                        if (ocol->getType()->isVectorTy()) {
                            for (uint32_t r = 0;
                                 r < nrows && comps.size() < need; r++) {
                                pushf(cg.b->CreateExtractElement(
                                    ocol,
                                    llvm::ConstantInt::get(
                                        llvm::Type::getInt32Ty(*cg.ctx),
                                        r)));
                            }
                        } else {
                            pushf(ocol);
                        }
                    }
                } else if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(
                               arg->getType())) {
                    uint32_t lanes =
                        (uint32_t)vt->getNumElements();
                    for (uint32_t lane = 0;
                         lane < lanes && comps.size() < need; lane++) {
                        pushf(cg.b->CreateExtractElement(
                            arg,
                            llvm::ConstantInt::get(
                                llvm::Type::getInt32Ty(*cg.ctx), lane)));
                    }
                } else {
                    pushf(arg);
                }
            }
            if (comps.size() < need) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: constructor '") +
                            name + "' component mismatch";
                return true;
            }
            uint32_t k = 0;
            for (uint32_t c = 0; c < mcols; c++) {
                llvm::Value *col = llvm::UndefValue::get(colTy);
                for (uint32_t r = 0; r < mrows; r++, k++) {
                    col = cg.b->CreateInsertElement(
                        col, comps[k],
                        llvm::ConstantInt::get(
                            llvm::Type::getInt32Ty(*cg.ctx), r));
                }
                arr = cg.b->CreateInsertValue(arr, col, c);
            }
        }
        return (*out = arr, true);
    }

    return false;
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
bool emitCallDerivativeBuiltins(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    /* Math builtins (sema-typed subset).  All float args are coerced;
     * integer variants (abs/min/max/clamp) use icmp selects. */
    {
        if (strcmp(name, "dFdx") == 0 || strcmp(name, "dFdy") == 0 ||
            strcmp(name, "dFdxFine") == 0 || strcmp(name, "dFdyFine") == 0 ||
            strcmp(name, "dFdxCoarse") == 0 ||
            strcmp(name, "dFdyCoarse") == 0 ||
            strcmp(name, "fwidth") == 0 || strcmp(name, "fwidthFine") == 0 ||
            strcmp(name, "fwidthCoarse") == 0) {
            if (e->u.call.arg_count != 1) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: '") + name +
                            "' expects 1 argument";
                return true;
            }
            llvm::Value *v = emitExpr(cg, e->u.call.args[0], mod, locals);
            if (!v) return true;
            llvm::Type *et = v->getType();
            const int is_y = (strstr(name, "dFdy") != nullptr);
            const int is_fwidth = (strncmp(name, "fwidth", 6) == 0);
            if (is_fwidth) {
                llvm::Value *dx;
                llvm::Value *dy;
                if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(et)) {
                    uint32_t n = (uint32_t)vt->getNumElements();
                    std::string fnx =
                        std::string("air.dfdx.v") + std::to_string(n) + "f32";
                    std::string fny =
                        std::string("air.dfdy.v") + std::to_string(n) + "f32";
                    dx = callAirFn(cg, fnx.c_str(), et, {v});
                    dy = callAirFn(cg, fny.c_str(), et, {v});
                } else {
                    dx = callAirFn(cg, "air.dfdx.f32", et, {v});
                    dy = callAirFn(cg, "air.dfdy.f32", et, {v});
                }
                if (!dx || !dy) return true;
                llvm::Value *adx = cg.b->CreateIntrinsic(
                    llvm::Intrinsic::fabs, {et}, {dx});
                llvm::Value *ady = cg.b->CreateIntrinsic(
                    llvm::Intrinsic::fabs, {et}, {dy});
                return (*out = cg.b->CreateFAdd(adx, ady), true);
            }
            if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(et)) {
                uint32_t n = (uint32_t)vt->getNumElements();
                std::string fn = is_y
                    ? std::string("air.dfdy.v") + std::to_string(n) + "f32"
                    : std::string("air.dfdx.v") + std::to_string(n) + "f32";
                llvm::Value *d = callAirFn(cg, fn.c_str(), et, {v});
                return (*out = is_y ? applyDerivYSign(cg, d) : d, true);
            }
            llvm::Value *d = callAirFn(cg, is_y ? "air.dfdy.f32" : "air.dfdx.f32",
                                       et, {v});
            return (*out = is_y ? applyDerivYSign(cg, d) : d, true);
        }
        if (strcmp(name, "interpolateAtCentroid") == 0 ||
            strcmp(name, "interpolateAtSample") == 0 ||
            strcmp(name, "interpolateAtOffset") == 0) {
            llvm::Value *interp = emitInterpolateAtBuiltin(cg, e, name, mod,
                                                           locals);
            if (interp || cg.err)
                return (*out = interp, true);
        }
        llvm::Value *mb = emitMatrixBuiltin(cg, e, name, mod, locals);
        if (mb) return (*out = mb, true);
    }

    return false;
}

/* GLSL 4.60 §6.1.2: an implementation declared with layout(index = N) keeps
 * N inside its type's slot range, while the rest are numbered in declaration
 * order around the reserved ones.  Fills `slotOfImpl[k]` with the slot each
 * declared implementation occupies and returns the range size (the number of
 * indices the type consumes in the program-wide index space), or 0 on
 * overflow of the reflection capacity. */
/* GLSL 4.60 §6.1.2 / GL 4.6 §7.10: subroutine indices are unique across the
 * whole stage.  An implementation declared with layout(index = N) claims the
 * absolute index N; the others get the lowest indices that no implementation
 * of any type claimed.  `taken` carries the cross-type occupancy, so this must
 * be called for the types in declaration order.
 *
 * On return `slotOfImpl[k]` is the absolute index of each implementation of
 * `st`, and *typeBaseOut is the base the type's own numbering starts at (only
 * used for diagnostics -- dispatch compares against absolute indices). */
int subroutineAssignSlots(const MGLSubroutineType *st,
                                 std::vector<bool> *taken,
                                 uint32_t *slotOfImpl)
{
    /* Reserve this type's explicit indices first. */
    for (uint32_t k = 0; k < st->impl_count; k++) {
        slotOfImpl[k] = 0;
        if (!st->impls[k]) continue;
        int32_t given = st->impl_indices ? st->impl_indices[k] : -1;
        if (given < 0) continue;
        uint32_t abs = (uint32_t)given;
        if (abs >= MGL_AIR_MAX_SUBROUTINE_IMPLS) return -1;
        if (abs >= taken->size()) taken->resize(abs + 1u, false);
        if ((*taken)[abs]) {
            /* Two implementations with the same explicit index in one stage
             * is a link error (GL 4.6 §7.10: indices are unique). */
            return -2;
        }
        (*taken)[abs] = true;
        slotOfImpl[k] = abs;
    }
    /* Give the rest the lowest free absolute indices. */
    uint32_t next = 0;
    for (uint32_t k = 0; k < st->impl_count; k++) {
        if (!st->impls[k]) continue;
        int32_t given = st->impl_indices ? st->impl_indices[k] : -1;
        if (given >= 0) continue;
        while (next < taken->size() && (*taken)[next]) next++;
        if (next >= MGL_AIR_MAX_SUBROUTINE_IMPLS) return -1;
        if (next >= taken->size()) taken->resize(next + 1u, false);
        (*taken)[next] = true;
        slotOfImpl[k] = next;
    }
    return 0;
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
bool emitCallUserFunction(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);

bool emitCallUserFunction(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    /* GLSL forbids recursion (GL 4.6 §12.1); a subroutine call can hide a
     * cycle from the sema call graph, so refuse to inline past a sane depth
     * instead of recursing until the stack dies. */
    if (cg.inlining.inlineDepth > 64u) {
        if (!cg.err) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: call to '") +
                        (name ? name : "?") +
                        "' recurses through a subroutine implementation";
        }
        return true;
    }
    cg.inlining.inlineDepth++;
    struct InlineDepthGuard {
        Codegen &cg;
        ~InlineDepthGuard() { cg.inlining.inlineDepth--; }
    } depthGuard{cg};
    if (mod) {
        const MGLSubroutineType *sub = mglIRSubroutineTypeForUniform(mod, name);
        if (sub && sub->impl_count > 0) {
            /* GL 4.6 §7.10: the subroutine index space is program-wide per
             * stage, so the uniform holds an absolute index.  An implementation
             * declared with layout(index = N) claims exactly N; the rest take
             * the lowest indices nobody claimed.  Replay the assignment across
             * the types in declaration order so this call site agrees with the
             * reflection table (glGetSubroutineIndex reads the same numbers). */
            std::vector<bool> taken;
            uint32_t slotOfImpl[MGL_AIR_MAX_SUBROUTINE_IMPLS] = {};
            for (uint32_t ti = 0; ti < mod->subroutine_type_count; ti++) {
                uint32_t localSlots[MGL_AIR_MAX_SUBROUTINE_IMPLS] = {};
                int rc = subroutineAssignSlots(&mod->subroutine_types[ti],
                                               &taken, localSlots);
                if (rc != 0) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: subroutine type '") +
                                (mod->subroutine_types[ti].name
                                     ? mod->subroutine_types[ti].name
                                     : "?") +
                                (rc == -2
                                     ? "' reuses a subroutine index"
                                     : "' exceeds the reflection capacity");
                    return true;
                }
                if (&mod->subroutine_types[ti] == sub)
                    memcpy(slotOfImpl, localSlots, sizeof(slotOfImpl));
            }
            /* Dispatch over the type's implementations; the uniform holds the
             * selected index.
             *
             * The signature's return type comes from the implementations, and
             * it must be resolved through llvmTypeFromIR: typeFromIR+llvmType
             * maps anything it does not model (void, struct) onto `float`,
             * which silently produced a float result slot for a void signature
             * (invalid IR) and aborted on a struct return. */
            llvm::Type *retTy = nullptr;
            bool isVoid = false;
            const MGLIRType *retIR = nullptr;
            for (uint32_t ii = 0; ii < sub->impl_count; ii++) {
                if (!sub->impls[ii]) continue;
                for (uint32_t si = 0; si < mod->symbol_count; si++) {
                    const MGLIRSymbol *fs = mod->symbols[si];
                    if (!fs || !fs->is_function || !fs->name ||
                        strcmp(fs->name, sub->impls[ii]) != 0) {
                        continue;
                    }
                    if (!fs->return_type) break;
                    if (!retIR) {
                        retIR = fs->return_type;
                        isVoid = irTypeIsVoid(retIR);
                        /* llvmTypeFromIR models struct/array but still sends
                         * void through llvmScalar's default -> float. */
                        retTy = isVoid ? llvm::Type::getVoidTy(*cg.ctx)
                                       : llvmTypeFromIR(retIR, *cg.ctx);
                    } else if (irTypeIsVoid(retIR) !=
                                   irTypeIsVoid(fs->return_type) ||
                               (!isVoid &&
                                llvmTypeFromIR(fs->return_type, *cg.ctx) !=
                                    retTy)) {
                        /* Every implementation of a type shares the signature's
                         * return type; disagreeing here would emit a store of
                         * one type into another type's slot. */
                        cg.err = 1;
                        cg.errmsg = std::string("codegen: subroutine '") + name +
                                    "' implementations disagree on the return "
                                    "type (" + sub->impls[ii] + ")";
                        return true;
                    }
                    break;
                }
            }
            if (!retTy) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: unknown subroutine signature "
                                        "for '") + name + "'";
                return true;
            }
            /* An arrayed subroutine uniform has one storage entry per element
             * ("name[i]"), so the plain name only exists for scalars.  The
             * pack name is stage-qualified ("op@fs") for per-stage
             * selections (GL 4.6 §7.10). */
            const char *stage_tag0 = "s0";
            switch (cg.stage) {
            case MGL_STAGE_VERTEX:          stage_tag0 = "vs"; break;
            case MGL_STAGE_FRAGMENT:        stage_tag0 = "fs"; break;
            case MGL_STAGE_COMPUTE:         stage_tag0 = "cs"; break;
            case MGL_STAGE_TESS_CONTROL:    stage_tag0 = "tc"; break;
            case MGL_STAGE_TESS_EVALUATION: stage_tag0 = "te"; break;
            case MGL_STAGE_GEOMETRY:        stage_tag0 = "gs"; break;
            default: break;
            }
            const std::string qualifiedName =
                std::string(name) + "@" + stage_tag0;
            if (!cg.bufferPtr ||
                (!cg.bufferOffsets.count(qualifiedName) &&
                 !cg.bufferOffsets.count(name) &&
                 !cg.bufferOffsets.count(std::string(name) + "[0]"))) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: subroutine uniform '") + name +
                            "' has no uniform storage";
                return true;
            }
            /* An element of an arrayed subroutine uniform has its own
             * location, and the reflection table stores one entry per element
             * under the "name[i]" spelling. */
            std::string uniformName = name;
            /* Element index of an arrayed uniform: either a constant
             * subscript list or a run-time expression (dynamic indexing). */
            std::string dynamicUniformKey;
            bool hasDynamicSubscript = e->u.call.subroutine_index_expr != nullptr;
            for (uint32_t d = 0; d < 8u; ++d) {
                if (e->u.call.subroutine_index_exprs[d]) {
                    hasDynamicSubscript = true;
                }
            }
            if (hasDynamicSubscript) {
                dynamicUniformKey = std::string(name) + "[0]";
            }
            if (!dynamicUniformKey.empty() &&
                !cg.bufferOffsets.count(qualifiedName) &&
                !cg.bufferOffsets.count(name) &&
                !cg.bufferOffsets.count(dynamicUniformKey)) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: subroutine uniform '") +
                            name + "' has no uniform storage";
                return true;
            }
            if (e->u.call.subroutine_element >= 0) {
                /* Row-major flatten of the declared dimensions, matching the
                 * reflection table's element order. */
                uniformName = name;
                for (uint32_t d = 0;
                     d < e->u.call.subroutine_subscript_count; d++) {
                    uniformName += "[" +
                        std::to_string(e->u.call.subroutine_subscripts[d]) +
                        "]";
                }
                if (e->u.call.subroutine_subscript_count == 1u) {
                    /* Single subscript: the table stores "name[i]". */
                }
            }
            /* An arrayed subroutine uniform has one pack entry per element
             * ("C[0]", "C[1]", ...); a scalar has just "C".  The pack name
             * is stage-qualified ("op@fs"); the bare name is a fallback for
             * older artifacts. */
            uint32_t baseOffset = 0;
            if (cg.bufferOffsets.count(qualifiedName)) {
                baseOffset = cg.bufferOffsets[qualifiedName];
            } else if (cg.bufferOffsets.count(name)) {
                baseOffset = cg.bufferOffsets[name];
            } else {
                std::string elem0 = std::string(name) + "[0]";
                if (cg.bufferOffsets.count(elem0))
                    baseOffset = cg.bufferOffsets[elem0];
                else {
                    cg.err = 1;
                    cg.errmsg =
                        std::string("codegen: subroutine uniform '") + name +
                        "' has no uniform storage";
                    return true;
                }
            }
            llvm::Value *idx = nullptr;
            if (!dynamicUniformKey.empty()) {
                llvm::Value *flat = cg.b->getInt32(0);
                for (uint32_t d = 0; d < e->u.call.subroutine_subscript_count;
                     ++d) {
                    llvm::Value *component = nullptr;
                    if (e->u.call.subroutine_index_exprs[d]) {
                        component = emitExpr(
                            cg, e->u.call.subroutine_index_exprs[d], mod,
                            locals);
                    } else if (d == 0u && e->u.call.subroutine_index_expr) {
                        component = emitExpr(cg, e->u.call.subroutine_index_expr,
                                             mod, locals);
                    } else {
                        component = cg.b->getInt32(
                            e->u.call.subroutine_subscripts[d]);
                    }
                    if (!component) return true;
                    component = coerceScalar(cg, component, MGLIR_SCALAR_INT);
                    if (d == 0u) {
                        flat = component;
                    } else {
                        flat = cg.b->CreateAdd(
                            cg.b->CreateMul(flat,
                                cg.b->getInt32(e->u.call.subroutine_dimensions[d])),
                            component);
                    }
                }
                llvm::Value *elem = flat;
                /* constantBase is element 0's storage; stride one uint. */
                llvm::Value *addr = cg.b->CreateGEP(
                    cg.b->getInt8Ty(), cg.bufferPtr,
                    cg.b->getInt64(baseOffset));
                uint32_t dynStride =
                    (cg.bufferStrides.count(qualifiedName)
                         ? cg.bufferStrides[qualifiedName]
                         : (cg.bufferStrides.count(name)
                                ? cg.bufferStrides[name]
                                : 0u))
                        ? (cg.bufferStrides.count(qualifiedName)
                               ? cg.bufferStrides[qualifiedName]
                               : cg.bufferStrides[name])
                        : 16u;
                addr = cg.b->CreateGEP(
                    cg.b->getInt8Ty(), addr,
                    cg.b->CreateSExt(
                        cg.b->CreateMul(elem,
                                        cg.b->getInt32((int)dynStride)),
                        cg.b->getInt64Ty()));
                addr = cg.b->CreateBitCast(addr,
                                           cg.b->getInt32Ty()->getPointerTo(
                                               cg.bufferPtr->getType()->getPointerAddressSpace()));
                idx = cg.b->CreateAlignedLoad(cg.b->getInt32Ty(), addr,
                                              llvm::Align(4));
            } else {
                uint32_t stride =
                    (cg.bufferStrides.count(qualifiedName)
                         ? cg.bufferStrides[qualifiedName]
                         : (cg.bufferStrides.count(name)
                                ? cg.bufferStrides[name]
                                : 0u))
                        ? (cg.bufferStrides.count(qualifiedName)
                               ? cg.bufferStrides[qualifiedName]
                               : cg.bufferStrides[name])
                        : 4u;
                llvm::Value *addr = cg.b->CreateGEP(
                    cg.b->getInt8Ty(), cg.bufferPtr,
                    cg.b->getInt64(
                        baseOffset +
                        (uint32_t)e->u.call.subroutine_element * stride));
                addr = cg.b->CreateBitCast(addr,
                                           cg.b->getInt32Ty()->getPointerTo(
                                               cg.bufferPtr->getType()->getPointerAddressSpace()));
                idx = cg.b->CreateAlignedLoad(cg.b->getInt32Ty(), addr,
                                              llvm::Align(4));
            }
            /* Result slot lives in the entry block so every branch can store
             * into it (AIR wants allocas there, not in mid-function blocks). */
            llvm::AllocaInst *slot = nullptr;
            if (!isVoid) {
                llvm::IRBuilder<> entry(&cg.fn->getEntryBlock(),
                                        cg.fn->getEntryBlock().begin());
                slot = entry.CreateAlloca(retTy, nullptr, "sub_ret");
            }
            llvm::BasicBlock *merge =
                llvm::BasicBlock::Create(*cg.ctx, "sub_merge", cg.fn);
            llvm::BasicBlock *entry =
                llvm::BasicBlock::Create(*cg.ctx, "sub_disp0", cg.fn);
            cg.b->CreateBr(entry);
            /* Implementations are inlined in mutually exclusive branches and
             * may write shader globals (stage outs, SSBO-backed temps).  Their
             * values therefore have to be merged exactly like if/else does:
             * without phis the merge block used values defined in one branch
             * only ("Instruction does not dominate all uses!"). */
            const std::map<std::string, llvm::Value *> snapBefore = cg.lvalues;
            std::vector<std::pair<llvm::BasicBlock *,
                                  std::map<std::string, llvm::Value *>>>
                branches;
            /* Call blocks first, then the comparison chain.  The first
             * implementation is the chain's fallthrough default instead of a
             * no-op merge: ARB_shader_subroutine resets unset subroutine
             * uniforms to an arbitrarily chosen default function, so an
             * index that matches no implementation (the never-set value 0
             * when every implementation has an explicit layout(index = N)
             * that skips 0) must still run a compatible implementation. */
            std::vector<llvm::BasicBlock *> callBBs(sub->impl_count);
            for (uint32_t i = 0; i < sub->impl_count; i++) {
                llvm::BasicBlock *callBB = llvm::BasicBlock::Create(
                    *cg.ctx, std::string("sub_call") + std::to_string(i),
                    cg.fn);
                callBBs[i] = callBB;
                cg.b->SetInsertPoint(callBB);
                /* Each branch starts from the pre-dispatch values: letting a
                 * later branch see a phi/SSA value created in an earlier one
                 * would put non-dominating operands into the merge phis. */
                cg.lvalues = snapBefore;
                /* Stack copy, not heap: the inlining below is synchronous and
                 * only reads name/args, so a copy that dies with this
                 * iteration is enough.  Heap-allocating into cg.exprPool
                 * leaked one node per implementation per call site (the pool
                 * has no owner and is never cleared). */
                MGLExpr tmp = *e;
                tmp.u.call.name = sub->impls[i];
                llvm::Value *val = nullptr;
                /* Convention: the bool means "handled" and cg.err carries the
                 * failure -- checking the bool as an error was the bug that
                 * left merge unterminated and crashed the compile. */
                (void)emitCallUserFunction(cg, &tmp, sub->impls[i], mod,
                                           locals, &val);
                if (cg.err == 1) {
                    return true;
                }
                llvm::BasicBlock *after = cg.b->GetInsertBlock();
                std::map<std::string, llvm::Value *> branchL = cg.lvalues;
                if (slot && val && after && !after->getTerminator()) {
                    cg.b->CreateStore(val, slot);
                }
                if (after && !after->getTerminator()) {
                    cg.b->CreateBr(merge);
                    branches.push_back({after, branchL});
                }
            }
            llvm::BasicBlock *disp = entry;
            if (sub->impl_count == 0u) {
                /* Unreachable through a valid link (an empty compatible set
                     * fails the link), but keep the IR well formed. */
                cg.b->SetInsertPoint(disp);
                cg.b->CreateBr(merge);
            } else {
                for (uint32_t i = 1; i < sub->impl_count; i++) {
                    llvm::BasicBlock *next =
                        (i + 1 < sub->impl_count)
                            ? llvm::BasicBlock::Create(
                                  *cg.ctx,
                                  std::string("sub_disp") +
                                      std::to_string(i + 1),
                                  cg.fn)
                            : callBBs[0];
                    cg.b->SetInsertPoint(disp);
                    llvm::Value *cond = cg.b->CreateICmpEQ(
                        idx, llvm::ConstantInt::get(
                                 cg.b->getInt32Ty(), slotOfImpl[i]));
                    cg.b->CreateCondBr(cond, callBBs[i], next);
                    disp = next;
                }
                if (sub->impl_count == 1u) {
                    cg.b->SetInsertPoint(disp);
                    cg.b->CreateBr(callBBs[0]);
                }
            }
            cg.b->SetInsertPoint(merge);
            cg.lvalues = snapBefore;
            {
                std::set<std::string> touched;
                for (const auto &br : branches)
                    for (const auto &kv : br.second)
                        touched.insert(kv.first);
                for (const std::string &n : touched) {
                    auto sit = snapBefore.find(n);
                    /* A shader builtin the implementations assign for the
                     * first time inside the dispatch (gl_ViewportIndex,
                     * gl_Layer, a stage out) has no pre-dispatch value.  It
                     * still needs a phi: the merge block reads cg.lvalues[n]
                     * and would otherwise keep the value of whichever branch
                     * happened to run last.  Branch-local *user* variables are
                     * genuinely scoped to the branch and must stay skipped. */
                    bool is_global_name = (n.size() > 3 &&
                                           n.compare(0, 3, "gl_") == 0);
                    /* A stage out is read from cg.lvalues when the record is
                     * written, so it needs the same treatment as a builtin:
                     * an implementation may be the first place it is set. */
                    if (!is_global_name && sit == snapBefore.end() &&
                        cg.auxSyms) {
                        for (const VarSym &varying : *cg.auxSyms) {
                            const std::string vkey =
                                mgl::air::lvalueStorageKey(varying);
                            if (varying.kind == VarSym::OUTPUT &&
                                (varying.name == n || vkey == n)) {
                                is_global_name = true;
                                break;
                            }
                            /* VS/TES outs are VARYING (cg.isVS is also set
                             * for TES).  An out-param writeback that first
                             * introduces them must PHI across the
                             * subroutine dispatch — otherwise the merge
                             * drops them as branch-locals and the TES
                             * compute epilogue stores undef (CTS
                             * same_subroutine: missing te_data). */
                            if (cg.isVS &&
                                varying.kind == VarSym::VARYING &&
                                (varying.name == n || vkey == n)) {
                                is_global_name = true;
                                break;
                            }
                        }
                    }
                    if (sit == snapBefore.end() && !is_global_name)
                        continue;
                    llvm::Value *base =
                        (sit != snapBefore.end()) ? sit->second : nullptr;
                    bool changed = false;
                    llvm::Type *ty = base ? base->getType() : nullptr;
                    for (const auto &br : branches) {
                        auto it = br.second.find(n);
                        if (it == br.second.end() || it->second == base)
                            continue;
                        changed = true;
                        if (!ty) ty = it->second->getType();
                    }
                    if (!changed || !ty) continue;
                    unsigned incoming = (unsigned)branches.size();
                    llvm::PHINode *phi =
                        cg.b->CreatePHI(ty, incoming ? incoming : 1u, n);
                    for (const auto &br : branches) {
                        auto it = br.second.find(n);
                        llvm::Value *v =
                            (it != br.second.end()) ? it->second : base;
                        if (!v || v->getType() != ty)
                            v = llvm::UndefValue::get(ty);
                        phi->addIncoming(v, br.first);
                    }
                    cg.lvalues[n] = phi;
                }
            }
            *out = slot ? (llvm::Value *)cg.b->CreateLoad(retTy, slot)
                        : (llvm::Value *)llvm::ConstantInt::get(
                              llvm::Type::getInt32Ty(*cg.ctx), 0);
            return true;
        }
    }

    /* User-defined function call. */
    if (cg.userFns || cg.userFnDecls) {
        const MGLIRSymbol *chosen = nullptr;
        if (mod) {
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
                    strcmp(fs->name, name) != 0 ||
                    fs->param_count != e->u.call.arg_count)
                    continue;
                int maxr = 0, sum = 0, exact = 0, ok = 1;
                for (uint32_t i = 0; i < e->u.call.arg_count; i++) {
                    int r = mtypeConvRank(
                        argt[i], argIR[i],
                        fs->param_types ? fs->param_types[i] : nullptr);
                    if (r < 0) {
                        ok = 0;
                        break;
                    }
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
        }
        std::string key = chosen
            ? userFnKey(name, chosen->param_count, chosen->param_types)
            : userFnKey(name, e->u.call.arg_count, nullptr);
        /* Prefer inlining when a decl is registered in userFnDecls
         * (GS/TCS/compute always; any stage when a param is out/inout
         * so by-value LLVM calls cannot lose write-back). */
        if (cg.userFnDecls) {
            auto dit = cg.userFnDecls->find(key);
            if (dit == cg.userFnDecls->end())
                dit = cg.userFnDecls->find(
                    userFnKey(name, e->u.call.arg_count, nullptr));
            if (dit != cg.userFnDecls->end() && dit->second &&
                dit->second->body) {
                MGLDecl *fd = dit->second;
                /* Step 1: evaluate all arguments in the caller's scope before
                 * touching cg.lvalues / cg.arrayMem / cg.resources / cg.scopes. */
                struct EvalParamArg {
                    MType pt;
                    llvm::Value *val = nullptr;
                    bool isSampler = false;
                    llvm::Value *smpVal = nullptr;
                    const MGLIRType *smpIR = nullptr;
                };
                std::vector<EvalParamArg> evalArgs(fd->param_count);
                for (uint32_t a = 0; a < fd->param_count &&
                                    a < e->u.call.arg_count; a++) {
                    MGLDecl *pd = fd->params[a];
                    if (!pd || !pd->name) continue;
                    EvalParamArg &ea = evalArgs[a];
                    ea.pt.scalar = astBaseToIRScalar(pd->type ? pd->type->base
                                                              : MGL_AST_TYPE_FLOAT);
                    if (pd->type && pd->type->vec_size)
                        ea.pt.vec = pd->type->vec_size;
                    if (pd->type && pd->type->mat_cols > 1) {
                        ea.pt.cols = pd->type->mat_cols;
                        ea.pt.rows = pd->type->mat_rows;
                    }
                    if (pd->array_count > 0 && pd->array_dims)
                        ea.pt.arr = pd->array_dims[0];
                    /* An `out`-only parameter may be an interface-block member
                     * that cannot be evaluated as an rvalue (used to fail with
                     * "codegen: invalid swizzle"), OR a caller-initialized
                     * local that a shader leaves unwritten on some paths
                     * (BSL/Insanity `GetMaterials`/`GetLighting`).  Preserve a
                     * readable matching caller variable when available, and
                     * otherwise fall back to zero — never UndefValue, which
                     * folds fast-math terrain lighting/texturing to vec3(0). */
                    const bool out_only =
                        (pd->qualifiers & MGL_AST_Q_OUT) &&
                        !(pd->qualifiers & MGL_AST_Q_IN) &&
                        pd->type &&
                        pd->type->base != MGL_AST_TYPE_STRUCT &&
                        pd->type->base != MGL_AST_TYPE_SAMPLER &&
                        pd->type->base != MGL_AST_TYPE_IMAGE &&
                        !ea.pt.isArray();
                    llvm::Value *av = nullptr;
                    if (out_only) {
                        llvm::Type *dstTy = llvmType(ea.pt, *cg.ctx);
                        const MGLExpr *argExpr = e->u.call.args[a];
                        if (argExpr && argExpr->kind == MGL_EXPR_VAR_REF &&
                            argExpr->u.var_ref.name) {
                            auto vit = cg.lvalues.find(argExpr->u.var_ref.name);
                            if (vit != cg.lvalues.end() && vit->second &&
                                vit->second->getType() == dstTy) {
                                av = vit->second;
                            }
                        }
                        if (!av) {
                            av = llvm::Constant::getNullValue(dstTy);
                        }
                    } else {
                        av = emitExpr(cg, e->u.call.args[a], mod, locals);
                    }
                    if (!av) return true;
                    if (pd->type &&
                        pd->type->base != MGL_AST_TYPE_STRUCT &&
                        pd->type->base != MGL_AST_TYPE_SAMPLER &&
                        pd->type->base != MGL_AST_TYPE_IMAGE &&
                        !ea.pt.isArray())
                        av = coerceScalar(cg, av, ea.pt.scalar);
                    ea.val = av;
                    if (pd->type &&
                        pd->type->base == MGL_AST_TYPE_SAMPLER) {
                        ea.isSampler = true;
                        std::string argPath;
                        const bool hasPath = resolveSamplerAccessName(
                            e->u.call.args[a], &argPath);
                        if (hasPath) {
                            auto asv = cg.resources.smpValues.find(argPath);
                            if (asv != cg.resources.smpValues.end())
                                ea.smpVal = asv->second;
                            auto asi =
                                cg.resources.samplerIRTypes.find(argPath);
                            if (asi != cg.resources.samplerIRTypes.end())
                                ea.smpIR = asi->second;
                        }
                        if (!ea.smpIR && chosen && chosen->param_types &&
                            a < chosen->param_count)
                            ea.smpIR = chosen->param_types[a];
                        if (!ea.smpIR)
                            ea.smpIR =
                                exprIRType(cg, e->u.call.args[a], mod, locals);
                    }
                }

                /* Step 2: isolate caller locals and lexical scopes so the
                 * callee sees only unshadowed file-scope globals and its own
                 * parameters. */
                auto isSharedAcrossCall = [&](const std::string &n) {
                    const MGLIRSymbol *s = findSymbol(mod, n.c_str());
                    if (s && !s->is_function) return true;
                    /* Stage I/O builtins are not IR symbols but must
                     * keep helper writes (CTS fragdepth.write_in_function). */
                    return n == "gl_FragDepth" || n == "gl_FragColor" ||
                           n == "gl_SampleMask" || n == "gl_Position" ||
                           n == "gl_PointSize" || n == "gl_Layer" ||
                           n == "gl_ViewportIndex" ||
                           n == "gl_ClipDistance" ||
                           n == "gl_CullDistance" ||
                           n == "gl_TessLevelOuter" ||
                           n == "gl_TessLevelInner";
                };
                std::map<std::string, MType> ilocals;
                std::map<std::string, llvm::Value *> savedCallerLvalues;
                std::map<std::string, const MGLIRType *> savedCallerIR;
                std::map<std::string, llvm::Value *> savedCallerArrMem;
                std::map<std::string, llvm::Type *> savedCallerArrMemTypes;
                std::set<std::string> hiddenCallerLocals;
                std::map<std::string, size_t> shadowedGlobalScopeIdx;
                std::map<std::string, llvm::Value *> savedShadowedGlobals;
                std::map<std::string, llvm::Value *> callerLvalues =
                    cg.lvalues;
                std::map<std::string, const MGLIRType *> callerIR =
                    cg.localIRTypes;

                for (const auto &kv : locals) {
                    const std::string &k = kv.first;
                    bool inScopeShadow = false;
                    size_t outerIdx = 0;
                    for (size_t si = 0; si < cg.scopes.size(); si++) {
                        if (cg.scopes[si].shadowed.count(k)) {
                            inScopeShadow = true;
                            outerIdx = si;
                            break;
                        }
                    }
                    const MGLIRSymbol *gsym = findSymbol(mod, k.c_str());
                    const bool isGlobalSym = (gsym && !gsym->is_function);
                    if (isGlobalSym && !inScopeShadow) {
                        ilocals[k] = kv.second;
                        continue;
                    }
                    hiddenCallerLocals.insert(k);
                    auto vit = cg.lvalues.find(k);
                    if (vit != cg.lvalues.end()) {
                        savedCallerLvalues[k] = vit->second;
                        cg.lvalues.erase(vit);
                    }
                    auto irit = cg.localIRTypes.find(k);
                    if (irit != cg.localIRTypes.end()) {
                        savedCallerIR[k] = irit->second;
                        cg.localIRTypes.erase(irit);
                    }
                    auto amit = cg.arrayMem.find(k);
                    if (amit != cg.arrayMem.end()) {
                        savedCallerArrMem[k] = amit->second;
                        cg.arrayMem.erase(amit);
                    }
                    auto amtit = cg.arrayMemTypes.find(k);
                    if (amtit != cg.arrayMemTypes.end()) {
                        savedCallerArrMemTypes[k] = amtit->second;
                        cg.arrayMemTypes.erase(amtit);
                    }
                    if (isGlobalSym && inScopeShadow) {
                        shadowedGlobalScopeIdx[k] = outerIdx;
                        const ScopeShadow &sh =
                            cg.scopes[outerIdx].shadowed.at(k);
                        const std::string gkey = shadowedGlobalKey(k);
                        auto git = cg.lvalues.find(gkey);
                        if (git != cg.lvalues.end()) {
                            savedShadowedGlobals[k] = git->second;
                            cg.lvalues[k] = git->second;
                            cg.lvalues.erase(git);
                        } else if (sh.hadLvalue) {
                            savedShadowedGlobals[k] = sh.lvalue;
                            cg.lvalues[k] = sh.lvalue;
                        }
                        if (sh.hadLocal) ilocals[k] = sh.localType;
                        if (sh.hadArrayMem) cg.arrayMem[k] = sh.arrayMem;
                        if (sh.hadArrayMemType)
                            cg.arrayMemTypes[k] = sh.arrayMemType;
                        if (sh.hadLocalIRType)
                            cg.localIRTypes[k] = sh.localIRType;
                    }
                }
                auto savedScopes = std::move(cg.scopes);
                cg.scopes.clear();

                /* Step 3: push callee parameter scope and bind parameters
                 * (exposing any global shadowed by a parameter name via
                 * shadowedGlobalKey so nested CFG merges dominate). */
                cg.scopes.emplace_back();
                std::map<std::string, llvm::Value *> savedTexVals;
                std::map<std::string, llvm::Value *> savedSmpVals;
                std::map<std::string, const MGLIRType *> savedSmpIR;
                std::vector<std::string> boundSamplerParams;

                for (uint32_t a = 0; a < fd->param_count &&
                                    a < e->u.call.arg_count; a++) {
                    MGLDecl *pd = fd->params[a];
                    if (!pd || !pd->name) continue;
                    const EvalParamArg &ea = evalArgs[a];
                    LexicalScope &psc = cg.scopes[0];
                    if (!psc.shadowed.count(pd->name)) {
                        ScopeShadow psh;
                        auto lit = ilocals.find(pd->name);
                        if (lit != ilocals.end()) {
                            psh.hadLocal = true;
                            psh.localType = lit->second;
                        }
                        auto vit = cg.lvalues.find(pd->name);
                        if (vit != cg.lvalues.end()) {
                            psh.hadLvalue = true;
                            psh.lvalue = vit->second;
                        }
                        auto amit = cg.arrayMem.find(pd->name);
                        if (amit != cg.arrayMem.end()) {
                            psh.hadArrayMem = true;
                            psh.arrayMem = amit->second;
                        }
                        auto amtit = cg.arrayMemTypes.find(pd->name);
                        if (amtit != cg.arrayMemTypes.end()) {
                            psh.hadArrayMemType = true;
                            psh.arrayMemType = amtit->second;
                        }
                        auto irit = cg.localIRTypes.find(pd->name);
                        if (irit != cg.localIRTypes.end()) {
                            psh.hadLocalIRType = true;
                            psh.localIRType = irit->second;
                        }
                        const MGLIRSymbol *pgsym = findSymbol(mod, pd->name);
                        if (pgsym && !pgsym->is_function) {
                            psh.shadowsGlobal = true;
                            if (psh.hadLvalue)
                                cg.lvalues[shadowedGlobalKey(pd->name)] =
                                    psh.lvalue;
                        }
                        psc.shadowed[pd->name] = psh;
                    }
                    cg.lvalues[pd->name] = ea.val;
                    ilocals[pd->name] = ea.pt;
                    cg.arrayMem.erase(pd->name);
                    cg.arrayMemTypes.erase(pd->name);
                    if (ea.isSampler) {
                        boundSamplerParams.push_back(pd->name);
                        auto tvIt = cg.resources.texValues.find(pd->name);
                        if (tvIt != cg.resources.texValues.end())
                            savedTexVals[pd->name] = tvIt->second;
                        auto svIt = cg.resources.smpValues.find(pd->name);
                        if (svIt != cg.resources.smpValues.end())
                            savedSmpVals[pd->name] = svIt->second;
                        auto siIt = cg.resources.samplerIRTypes.find(pd->name);
                        if (siIt != cg.resources.samplerIRTypes.end())
                            savedSmpIR[pd->name] = siIt->second;
                        cg.resources.texValues[pd->name] = ea.val;
                        if (ea.smpVal)
                            cg.resources.smpValues[pd->name] = ea.smpVal;
                        if (ea.smpIR)
                            cg.resources.samplerIRTypes[pd->name] = ea.smpIR;
                    }
                    if (pd->type &&
                        pd->type->base == MGL_AST_TYPE_STRUCT &&
                        pd->type->name) {
                        auto sit = cg.structTypes.find(pd->type->name);
                        if (sit != cg.structTypes.end())
                            cg.localIRTypes[pd->name] = sit->second;
                    }
                }

                /* Step 4: execute callee body inside its own inline state. */
                MType rt;
                rt.scalar = astBaseToIRScalar(fd->type ? fd->type->base
                                                       : MGL_AST_TYPE_FLOAT);
                if (fd->type && fd->type->vec_size)
                    rt.vec = fd->type->vec_size;
                if (fd->type && fd->type->mat_cols > 1) {
                    rt.cols = fd->type->mat_cols;
                    rt.rows = fd->type->mat_rows;
                }
                if (fd->array_count > 0 && fd->array_dims)
                    rt.arr = fd->array_dims[0];
                const bool retHasScalar =
                    fd->type && fd->type->base != MGL_AST_TYPE_VOID &&
                    fd->type->base != MGL_AST_TYPE_STRUCT &&
                    !rt.isMatrix() && !rt.isArray();

                int savedErr = cg.err;
                bool savedInline = cg.inlining.inliningHelper;
                size_t savedInlineScopeDepth = cg.inlining.inlineScopeDepth;
                bool savedInlineRetHasScalar = cg.inlining.inlineRetHasScalar;
                MGLIRScalar savedInlineRetScalar = cg.inlining.inlineRetScalar;
                llvm::Value *savedRet = cg.inlining.inlineRetVal;
                llvm::BasicBlock *savedExit = cg.inlining.inlineExitBB;
                llvm::PHINode *savedPhi = cg.inlining.inlineRetPhi;
                auto savedExitSnaps = cg.inlining.inlineExitSnaps;
                cg.inlining.inliningHelper = true;
                cg.inlining.inlineScopeDepth = 1;
                cg.inlining.inlineRetHasScalar = retHasScalar;
                cg.inlining.inlineRetScalar = rt.scalar;
                cg.inlining.inlineRetVal = nullptr;
                cg.inlining.inlineExitBB = nullptr;
                cg.inlining.inlineRetPhi = nullptr;
                cg.inlining.inlineExitSnaps.clear();
                cg.err = 0;
                emitStmt(cg, fd->body, mod, &ilocals);
                if (cg.inlining.inlineExitBB) {
                    llvm::BasicBlock *cur = cg.b->GetInsertBlock();
                    bool fellThrough = cur && !cur->getTerminator();
                    if (fellThrough && cur != &cg.fn->getEntryBlock() &&
                        cur->hasNPredecessors(0)) {
                        cg.b->CreateUnreachable();
                        fellThrough = false;
                    }
                    if (fellThrough) {
                        if (cg.inlining.inlineRetPhi) {
                            cg.inlining.inlineRetPhi->addIncoming(
                                llvm::UndefValue::get(
                                    cg.inlining.inlineRetPhi->getType()),
                                cur);
                        }
                        cg.b->CreateBr(cg.inlining.inlineExitBB);
                    }
                    /* Merge the live values at the exit.  A return edge may
                     * originate inside a nested loop/if, so a value merged
                     * in one of those blocks does not dominate the exit --
                     * handing the caller that block-local value produced
                     * "Instruction does not dominate all uses!".  Build a
                     * phi whenever the edges disagree; fail closed on any
                     * type mismatch across edges. */
                    if (cg.err != 1) {
                        std::set<std::string> names;
                        for (const auto &s : cg.inlining.inlineExitSnaps)
                            for (const auto &kv : s.second)
                                names.insert(kv.first);
                        if (fellThrough)
                            for (const auto &kv : cg.lvalues)
                                names.insert(kv.first);
                        unsigned nEdges =
                            (unsigned)cg.inlining.inlineExitSnaps.size() +
                            (fellThrough ? 1u : 0u);
                        for (const auto &n : names) {
                            if (nEdges == 0u) break;
                            llvm::Type *ty = nullptr;
                            llvm::Value *first = nullptr;
                            unsigned present = 0, mismatch = 0;
                            bool typeMismatch = false;
                            auto observe = [&](llvm::Value *v) {
                                if (!v) return;
                                if (!ty) {
                                    ty = v->getType();
                                    first = v;
                                    present = 1;
                                    return;
                                }
                                present++;
                                if (v->getType() != ty) {
                                    typeMismatch = true;
                                    return;
                                }
                                if (v != first)
                                    mismatch++;
                            };
                            for (const auto &s : cg.inlining.inlineExitSnaps) {
                                auto it = s.second.find(n);
                                observe(it != s.second.end() ? it->second
                                                             : nullptr);
                            }
                            if (fellThrough) {
                                auto it = cg.lvalues.find(n);
                                observe(it != cg.lvalues.end() ? it->second
                                                               : nullptr);
                            }
                            if (typeMismatch) {
                                cg.err = 1;
                                cg.errmsg =
                                    std::string("codegen: inline exit PHI type mismatch for '") +
                                    n + "'";
                                break;
                            }
                            if (!ty || (present == nEdges && mismatch == 0))
                                continue;
                            auto *phi = llvm::PHINode::Create(
                                ty, nEdges, n, cg.inlining.inlineExitBB);
                            for (const auto &s : cg.inlining.inlineExitSnaps) {
                                auto it = s.second.find(n);
                                llvm::Value *v = (it != s.second.end())
                                    ? it->second
                                    : llvm::UndefValue::get(ty);
                                phi->addIncoming(v, s.first);
                            }
                            if (fellThrough) {
                                auto it = cg.lvalues.find(n);
                                llvm::Value *v = (it != cg.lvalues.end())
                                    ? it->second
                                    : llvm::UndefValue::get(ty);
                                phi->addIncoming(v, cur);
                            }
                            cg.lvalues[n] = phi;
                        }
                    }
                    cg.b->SetInsertPoint(cg.inlining.inlineExitBB);
                }
                llvm::Value *ret = cg.inlining.inlineRetPhi
                    ? (llvm::Value *)cg.inlining.inlineRetPhi
                    : cg.inlining.inlineRetVal;
                int bodyErr = cg.err;

                /* Step 5: capture out/inout parameter values before restoring
                 * the caller's frame. */
                std::vector<llvm::Value *> outParamVals(fd->param_count, nullptr);
                if (bodyErr != 1) {
                    for (uint32_t a = 0; a < fd->param_count &&
                                        a < e->u.call.arg_count; a++) {
                        MGLDecl *pd = fd->params[a];
                        if (!pd || !pd->name) continue;
                        if (!(pd->qualifiers & MGL_AST_Q_OUT)) continue;
                        auto amit = cg.arrayMem.find(pd->name);
                        if (amit != cg.arrayMem.end()) {
                            auto tit = cg.arrayMemTypes.find(pd->name);
                            if (tit != cg.arrayMemTypes.end())
                                outParamVals[a] = cg.b->CreateAlignedLoad(
                                    tit->second, amit->second, llvm::Align(4));
                            continue;
                        }
                        auto pit = cg.lvalues.find(pd->name);
                        if (pit != cg.lvalues.end())
                            outParamVals[a] = pit->second;
                    }
                }

                /* Step 6: pop callee parameter scope, then restore caller
                 * inline state, scopes, shadowed globals, and hidden caller
                 * locals. */
                if (!cg.scopes.empty()) {
                    LexicalScope psc = std::move(cg.scopes[0]);
                    cg.scopes.clear();
                    for (const auto &kv : psc.shadowed) {
                        const std::string &pname = kv.first;
                        const ScopeShadow &psh = kv.second;
                        if (psh.shadowsGlobal) {
                            const std::string gkey = shadowedGlobalKey(pname);
                            auto git = cg.lvalues.find(gkey);
                            if (git != cg.lvalues.end()) {
                                cg.lvalues[pname] = git->second;
                                cg.lvalues.erase(git);
                            } else if (psh.hadLvalue) {
                                cg.lvalues[pname] = psh.lvalue;
                            } else {
                                cg.lvalues.erase(pname);
                            }
                        } else {
                            if (psh.hadLvalue)
                                cg.lvalues[pname] = psh.lvalue;
                            else
                                cg.lvalues.erase(pname);
                        }
                        if (psh.hadArrayMem)
                            cg.arrayMem[pname] = psh.arrayMem;
                        else
                            cg.arrayMem.erase(pname);
                        if (psh.hadArrayMemType)
                            cg.arrayMemTypes[pname] = psh.arrayMemType;
                        else
                            cg.arrayMemTypes.erase(pname);
                        if (psh.hadLocalIRType)
                            cg.localIRTypes[pname] = psh.localIRType;
                        else
                            cg.localIRTypes.erase(pname);
                    }
                }
                cg.inlining.inliningHelper = savedInline;
                cg.inlining.inlineScopeDepth = savedInlineScopeDepth;
                cg.inlining.inlineRetHasScalar = savedInlineRetHasScalar;
                cg.inlining.inlineRetScalar = savedInlineRetScalar;
                cg.inlining.inlineRetVal = savedRet;
                cg.inlining.inlineExitBB = savedExit;
                cg.inlining.inlineRetPhi = savedPhi;
                cg.inlining.inlineExitSnaps = savedExitSnaps;
                cg.scopes = std::move(savedScopes);

                for (const std::string &spName : boundSamplerParams) {
                    auto tvIt = savedTexVals.find(spName);
                    if (tvIt != savedTexVals.end())
                        cg.resources.texValues[spName] = tvIt->second;
                    else
                        cg.resources.texValues.erase(spName);
                    auto svIt = savedSmpVals.find(spName);
                    if (svIt != savedSmpVals.end())
                        cg.resources.smpValues[spName] = svIt->second;
                    else
                        cg.resources.smpValues.erase(spName);
                    auto siIt = savedSmpIR.find(spName);
                    if (siIt != savedSmpIR.end())
                        cg.resources.samplerIRTypes[spName] = siIt->second;
                    else
                        cg.resources.samplerIRTypes.erase(spName);
                }
                /* Propagate any callee write to a global that was shadowed by
                 * a caller local into cg.lvalues[shadowedGlobalKey(gn)] so
                 * enclosing CFG merges keep it in SSA form.  Never write SSA
                 * values back into ScopeShadow::lvalue. */
                std::set<std::string> liveShadowedGlobalKeys;
                for (const auto &kv : shadowedGlobalScopeIdx) {
                    const std::string &gn = kv.first;
                    const std::string gkey = shadowedGlobalKey(gn);
                    const MGLIRSymbol *gsym = findSymbol(mod, gn.c_str());
                    const bool isImmutable =
                        gsym && !gsym->is_function &&
                        !(gsym->qualifiers & MGL_AST_Q_OUT) &&
                        (gsym->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_UNIFORM |
                                             MGL_AST_Q_CONST)) != 0;
                    if (isImmutable && savedShadowedGlobals.count(gn)) {
                        cg.lvalues[gkey] = savedShadowedGlobals[gn];
                        liveShadowedGlobalKeys.insert(gkey);
                    } else if (auto vit = cg.lvalues.find(gn);
                               vit != cg.lvalues.end()) {
                        cg.lvalues[gkey] = vit->second;
                        liveShadowedGlobalKeys.insert(gkey);
                    } else {
                        cg.lvalues.erase(gkey);
                    }
                    ScopeShadow &sh = cg.scopes[kv.second].shadowed.at(gn);
                    auto irit = cg.localIRTypes.find(gn);
                    if (irit != cg.localIRTypes.end()) {
                        sh.hadLocalIRType = true;
                        sh.localIRType = irit->second;
                    } else {
                        sh.hadLocalIRType = false;
                        sh.localIRType = nullptr;
                    }
                    auto amit = cg.arrayMem.find(gn);
                    if (amit != cg.arrayMem.end()) {
                        sh.hadArrayMem = true;
                        sh.arrayMem = amit->second;
                    } else {
                        sh.hadArrayMem = false;
                        sh.arrayMem = nullptr;
                    }
                    auto amtit = cg.arrayMemTypes.find(gn);
                    if (amtit != cg.arrayMemTypes.end()) {
                        sh.hadArrayMemType = true;
                        sh.arrayMemType = amtit->second;
                    } else {
                        sh.hadArrayMemType = false;
                        sh.arrayMemType = nullptr;
                    }
                }
                /* Restore hidden caller locals verbatim. */
                for (const std::string &ln : hiddenCallerLocals) {
                    auto vit = savedCallerLvalues.find(ln);
                    if (vit != savedCallerLvalues.end())
                        cg.lvalues[ln] = vit->second;
                    else
                        cg.lvalues.erase(ln);
                    auto irit = savedCallerIR.find(ln);
                    if (irit != savedCallerIR.end())
                        cg.localIRTypes[ln] = irit->second;
                    else
                        cg.localIRTypes.erase(ln);
                    auto amit = savedCallerArrMem.find(ln);
                    if (amit != savedCallerArrMem.end())
                        cg.arrayMem[ln] = amit->second;
                    else
                        cg.arrayMem.erase(ln);
                    auto amtit = savedCallerArrMemTypes.find(ln);
                    if (amtit != savedCallerArrMemTypes.end())
                        cg.arrayMemTypes[ln] = amtit->second;
                    else
                        cg.arrayMemTypes.erase(ln);
                }
                /* Clean up any non-shared stray entries. */
                for (auto it = cg.lvalues.begin(); it != cg.lvalues.end();) {
                    if (callerLvalues.count(it->first) ||
                        isSharedAcrossCall(it->first) ||
                        liveShadowedGlobalKeys.count(it->first))
                        ++it;
                    else
                        it = cg.lvalues.erase(it);
                }
                for (auto it = cg.localIRTypes.begin();
                     it != cg.localIRTypes.end();) {
                    if (callerIR.count(it->first) ||
                        isSharedAcrossCall(it->first))
                        ++it;
                    else
                        it = cg.localIRTypes.erase(it);
                }

                if (bodyErr == 1) return true;
                /* Helper return ends the inlined body, not the caller. */
                cg.err = (bodyErr == 2) ? savedErr : bodyErr;

                /* Step 7: write back out/inout arguments in the restored caller
                 * frame using emitLValueWrite. */
                for (uint32_t a = 0; a < fd->param_count &&
                                    a < e->u.call.arg_count; a++) {
                    if (!outParamVals[a]) continue;
                    const MGLExpr *arg = e->u.call.args[a];
                    if (!arg) continue;
                    if (!emitLValueWrite(cg, arg, outParamVals[a], mod,
                                         locals)) {
                        if (!cg.err) {
                            cg.err = 1;
                            cg.errmsg =
                                "codegen: out/inout argument writeback "
                                "unsupported for this lvalue";
                        }
                        return true;
                    }
                }
                if (ret) {
                    if (retHasScalar)
                        ret = coerceScalar(cg, ret, rt.scalar);
                    return (*out = ret, true);
                }
                return (*out = llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(*cg.ctx), 0), true);
            }
        }
        if (!cg.userFns) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: call to '") + name +
                        "' not implemented in M1";
            return true;
        }
        auto fit = cg.userFns->find(key);
        if (fit != cg.userFns->end()) {
            uint64_t hidden = 0;
            if (cg.userFnHidden) {
                auto hit = cg.userFnHidden->find(key);
                if (hit != cg.userFnHidden->end())
                    hidden = hit->second;
            }
            if (e->u.call.arg_count + hidden !=
                fit->second->arg_size()) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: function '") + name +
                            "' expects " +
                            std::to_string(fit->second->arg_size() -
                                           hidden) +
                            " argument(s)";
                return true;
            }
            std::vector<llvm::Value *> args;
            for (uint32_t a = 0; a < e->u.call.arg_count; a++) {
                llvm::Value *av = nullptr;
                llvm::Type *at = fit->second->getArg(a)->getType();
                if (at->isPointerTy()) {
                    llvm::Type *pt = at->getPointerElementType();
                    if (pt->isStructTy()) {
                        llvm::StringRef sn = pt->getStructName();
                        if (!sn.empty() &&
                            sn.startswith("struct._texture_") &&
                            e->u.call.args[a]->kind == MGL_EXPR_VAR_REF)
                            av = samplerTexValue(
                                cg, e->u.call.args[a]->u.var_ref.name);
                    }
                }
                if (!av) {
                    av = emitExpr(cg, e->u.call.args[a], mod, locals);
                    if (!av) return true;
                    av = coerceScalar(cg, av, scalarFromType(at));
                }
                args.push_back(av);
            }
            for (const auto &kv : cg.resources.uboPtrs)
                args.push_back(kv.second);
            for (const auto &kv : cg.resources.ssboPtrs)
                args.push_back(kv.second);
            for (const auto &kv : cg.resources.acPtrs)
                args.push_back(kv.second);
            if (cg.bufferSizePtr)
                args.push_back(cg.bufferSizePtr);
            if (cg.userFnPassCull)
                args.push_back(cg.lvalues["gl_CullDistance"]);
            if (cg.userFnPassClip)
                args.push_back(cg.lvalues["gl_ClipDistance"]);
            if (cg.isGeometry) {
                args.push_back(cg.geometryInputPtr);
                args.push_back(cg.geometryOutputPtr);
                args.push_back(cg.geometryCountPtr);
                args.push_back(cg.geometryGatherPtr);
                args.push_back(cg.geometryGatherParamsPtr);
                args.push_back(cg.geometryWorkItemId);
                args.push_back(cg.geometryPrimitiveId);
                args.push_back(cg.geometryInvocationId);
            }
            if (cg.isTessControl) {
                args.push_back(cg.stageInPtr);
                args.push_back(cg.tessFactorPtr);
                args.push_back(cg.stageOutPtr);
                args.push_back(cg.indirectPtr);
                args.push_back(cg.invocationPos);
                args.push_back(cg.patchPos);
            }
            if (cg.isCompute && cg.threadPos)
                args.push_back(cg.threadPos);
            if (!cg.isGeometry && !cg.isTessControl) {
                for (const auto &kv : cg.resources.texValues)
                    args.push_back(kv.second);
                for (const auto &kv : cg.resources.smpValues)
                    args.push_back(kv.second);
                for (const auto &kv : cg.resources.texArrayValues)
                    for (llvm::Value *tv : kv.second)
                        args.push_back(tv);
                for (const auto &kv : cg.resources.smpArrayValues)
                    for (llvm::Value *sv : kv.second)
                        args.push_back(sv);
            }
            if (cg.resources.bindlessHeapPtr)
                args.push_back(cg.resources.bindlessHeapPtr);
            if (cg.bufferPtr)
                args.push_back(cg.bufferPtr);
            for (const auto &kv : cg.outPtrs)
                args.push_back(kv.second);
            llvm::Value *call = cg.b->CreateCall(fit->second, args);
            /* Pull stage outputs written by the callee back into the
             * caller's SSA map. */
            for (const auto &kv : cg.outPtrs) {
                auto *ai = llvm::dyn_cast<llvm::AllocaInst>(kv.second);
                if (!ai) continue;
                cg.lvalues[kv.first] =
                    cg.b->CreateLoad(ai->getAllocatedType(), kv.second);
            }
            return (*out = call, true);
        }
    }

    return false;
}

/* Sparse texture, texture sampling, and texture query live in air_intrinsics.cpp (Phase 6.1). */


/* atomicCounter/ssboAtomic/arrayLength live in air_resources.cpp (Phase 6.1). */


bool emitCallGeometryStream(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    if (strcmp(name, "EmitVertex") == 0 ||
        strcmp(name, "EmitStreamVertex") == 0) {
        if (strcmp(name, "EmitStreamVertex") == 0 &&
            e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = "GS AIR codegen: EmitStreamVertex takes one constant stream argument";
            return true;
        }
        if (strcmp(name, "EmitVertex") == 0 && e->u.call.arg_count != 0) {
            cg.err = 1;
            cg.errmsg = "GS AIR codegen: EmitVertex takes no arguments";
            return true;
        }
        int32_t stream = 0;
        if (strcmp(name, "EmitStreamVertex") == 0) {
            llvm::Value *sv = emitExpr(
                cg, e->u.call.args[0], mod, locals);
            if (!sv) return true;
            if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(sv)) {
                if (ci->getZExtValue() >= MGL_AIR_GS_MAX_STREAMS) {
                    cg.err = 1;
                    cg.errmsg = "GS AIR codegen: stream must be in [0, 3]";
                    return true;
                }
                stream = (int32_t)ci->getZExtValue();
            } else {
                cg.err = 1;
                cg.errmsg = "GS AIR codegen: stream must be a constant expression";
                return true;
            }
            if (stream > 0 &&
                cg.geometryOutputType != MGL_AST_GS_OUT_POINTS) {
                cg.err = 1;
                cg.errmsg = "GS AIR codegen: streams above 0 require points output";
                return true;
            }
        }
        if (stream > 0) {
            return (*out = emitGeometryStreamVertex(cg, stream), true);
        }
        return (*out = emitGeometryVertex(cg), true);
    }
    if (strcmp(name, "EndPrimitive") == 0 ||
        strcmp(name, "EndStreamPrimitive") == 0) {
        if (strcmp(name, "EndStreamPrimitive") == 0) {
            if (e->u.call.arg_count != 1) {
                cg.err = 1;
                cg.errmsg = "GS AIR codegen: EndStreamPrimitive takes one constant stream argument";
                return true;
            }
            llvm::Value *sv = emitExpr(
                cg, e->u.call.args[0], mod, locals);
            if (!sv) return true;
            uint64_t stream = 0;
            if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(sv)) {
                stream = ci->getZExtValue();
                if (stream >= MGL_AIR_GS_MAX_STREAMS) {
                    cg.err = 1;
                    cg.errmsg = "GS AIR codegen: stream must be in [0, 3]";
                    return true;
                }
            } else {
                cg.err = 1;
                cg.errmsg = "GS AIR codegen: stream must be a constant expression";
                return true;
            }
            if (!cg.isGeometry || !cg.geometryPrimitiveId ||
                (!cg.meshStripCountPtr && !cg.geometryCountPtr)) {
                cg.err = 1;
                cg.errmsg = "GS AIR codegen: EndStreamPrimitive requires the GS output ABI";
                return true;
            }
            /* Stream 0 owns the raster strip counter.  Streams > 0 are
             * points-only; EndStreamPrimitive there must not reset
             * stream 0's strip. */
            if (stream == 0) {
                emitGeometryEndPrimitive(cg);
            }
            return (*out = llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), 0), true);
        } else if (e->u.call.arg_count != 0) {
            cg.err = 1;
            cg.errmsg = "GS AIR codegen: EndPrimitive takes no arguments";
            return true;
        }
        if (!cg.isGeometry || !cg.geometryPrimitiveId ||
            (!cg.meshStripCountPtr && !cg.geometryCountPtr)) {
            cg.err = 1;
            cg.errmsg = "GS AIR codegen: EndPrimitive requires the GS output ABI";
            return true;
        }
        emitGeometryEndPrimitive(cg);
        return (*out = llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), 0), true);
    }

    return false;
}

llvm::Value *emitCallUnimplemented(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod)
{
    /* Declaration-only call with no inlined/local body: emitting a
     * zero stub would silently run with wrong results. Fail codegen
     * until true cross-TU linking exists. */
    if (mod) {
        for (uint32_t si = 0; si < mod->symbol_count; si++) {
            const MGLIRSymbol *fs = mod->symbols[si];
            if (!fs || !fs->is_function || !fs->name ||
                strcmp(fs->name, name) != 0 ||
                fs->param_count != e->u.call.arg_count)
                continue;
            cg.err = 1;
            cg.errmsg = std::string("codegen: call to '") + name +
                        "' has no definition in this compilation unit";
            return nullptr;
        }
    }
    cg.err = 1;
    cg.errmsg = std::string("codegen: call to '") + name +
                "' not implemented in M1";
    return nullptr;
}

MType exprType(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                          const std::map<std::string, MType> &locals) {
    MType t;
    switch (e->kind) {
    case MGL_EXPR_LITERAL: {
        MGLIRScalar b = astBaseToIRScalar(e->u.literal.base);
        if (b == MGLIR_SCALAR_HALF)
            b = MGLIR_SCALAR_FLOAT;
        /* Keep DOUBLE as i64 payload typing (matches emitExpr literal). */
        if (b == MGLIR_SCALAR_DOUBLE) {
            t.scalar = MGLIR_SCALAR_DOUBLE;
            break;
        }
        t.scalar = scalarIsFloat(b) ? MGLIR_SCALAR_FLOAT : b;
        break;
    }
    case MGL_EXPR_VAR_REF: {
        if (strcmp(e->u.var_ref.name, "gl_SubGroupSizeARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupInvocationARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupSize") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupInvocationID") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupID") == 0 ||
            strcmp(e->u.var_ref.name, "gl_NumSubgroups") == 0) {
            t.scalar = MGLIR_SCALAR_UINT; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_SubGroupEqMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupGeMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupGtMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupLeMaskARB") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubGroupLtMaskARB") == 0) {
            t.scalar = MGLIR_SCALAR_UINT64; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_SubgroupEqMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupGeMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupGtMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupLeMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SubgroupLtMask") == 0) {
            t.scalar = MGLIR_SCALAR_UINT; t.vec = 4; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_Position") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; t.vec = 4; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_CullDistance") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; t.arr = 8; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_ClipDistance") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; t.arr = 8; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_InvocationID") == 0 ||
            strcmp(e->u.var_ref.name, "gl_PatchVerticesIn") == 0 ||
            strcmp(e->u.var_ref.name, "gl_PrimitiveID") == 0) {
            t.scalar = MGLIR_SCALAR_INT; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_TessCoord") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; t.vec = 3; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_TessLevelOuter") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; t.arr = 4; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_TessLevelInner") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; t.arr = 2; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_FragDepth") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_PointCoord") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT; t.vec = 2; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_SampleID") == 0) {
            t.scalar = MGLIR_SCALAR_INT; break;
        }
        if (strcmp(e->u.var_ref.name, "gl_SampleMask") == 0 ||
            strcmp(e->u.var_ref.name, "gl_SampleMaskIn") == 0) {
            t.scalar = MGLIR_SCALAR_INT; t.arr = 1; break;
        }
        auto lit = locals.find(e->u.var_ref.name);
        if (lit != locals.end()) { t = lit->second; break; }
        const MGLIRSymbol *s = findSymbol(mod, e->u.var_ref.name);
        if (s) t = typeFromIR(s->type);
        break;
    }
    case MGL_EXPR_MEMBER: {
        const char *pvRoot = nullptr, *pvField = nullptr;
        const MGLExpr *pvIndex = nullptr;
        if (perVertexPath(e, &pvRoot, &pvIndex, &pvField)) {
            t.scalar = MGLIR_SCALAR_FLOAT;
            if (!strcmp(pvField, "gl_Position")) t.vec = 4;
            else if (!strcmp(pvField, "gl_CullDistance"))
                t.arr = MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT;
            else if (!strcmp(pvField, "gl_ClipDistance"))
                t.arr = MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT;
            break;
        }
        std::vector<uint32_t> idx;
        /* Uniform-block member chain: the leaf IR type is the expression
         * type (the chain already includes every .field / [i] step). */
        if (const MGLIRType *leaf = blockMemberLeafType(e, mod)) {
            t = typeFromIR(leaf);
            break;
        }
        if (const MGLIRType *leaf = exprIRType(cg, e, mod, locals)) {
            t = typeFromIR(leaf);
            break;
        }
        MType base = exprType(cg, e->u.member.object, mod, locals);
        if (swizzleIndices(e->u.member.field, &idx))
            t = swizzleType(base, idx.size());
        break;
    }
    case MGL_EXPR_INDEX: {
        MType base = exprType(cg, e->u.index.object, mod, locals);
        if (base.isArray()) {
            /* Array[i] yields the element type.  Check before isMatrix()
             * so matCxR[N] indexes as an array of matrices. */
            t = base;
            t.arr = 0;
        } else if (base.isMatrix()) {
            /* Matrix[i] yields a column vector. */
            t.scalar = base.scalar;
            t.vec = base.rows;
        } else if (base.vec) {
            /* Vector[i] yields a scalar component. */
            t = base;
            t.vec = 0;
        } else {
            t = base;
        }
        break;
    }
    case MGL_EXPR_CALL: {
        const char *name = e->u.call.name;
        if (strcmp(name, "__mgl_array_length") == 0) {
            t.scalar = MGLIR_SCALAR_INT;
            break;
        }
        if (strcmp(name, "float") == 0 || strcmp(name, "double") == 0 ||
            strcmp(name, "int") == 0 || strcmp(name, "uint") == 0 ||
            strcmp(name, "int64_t") == 0 || strcmp(name, "uint64_t") == 0 ||
            strcmp(name, "bool") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT;
            if (strcmp(name, "double") == 0) t.scalar = MGLIR_SCALAR_DOUBLE;
            else if (strcmp(name, "uint") == 0) t.scalar = MGLIR_SCALAR_UINT;
            else if (strcmp(name, "int") == 0) t.scalar = MGLIR_SCALAR_INT;
            else if (strcmp(name, "uint64_t") == 0) t.scalar = MGLIR_SCALAR_UINT64;
            else if (strcmp(name, "int64_t") == 0) t.scalar = MGLIR_SCALAR_INT64;
            else if (strcmp(name, "bool") == 0) t.scalar = MGLIR_SCALAR_BOOL;
            if (e->u.call.is_array_ctor)
                t.arr = e->u.call.arg_count;
            break;
        }
        const char *vn = name;
        if (strncmp(vn, "ivec", 4) == 0 || strncmp(vn, "uvec", 4) == 0 ||
            strncmp(vn, "bvec", 4) == 0) {
            t.scalar = vn[0] == 'i' ? MGLIR_SCALAR_INT
                     : vn[0] == 'u' ? MGLIR_SCALAR_UINT
                                    : MGLIR_SCALAR_BOOL;
            vn += 4;
        } else if (strncmp(vn, "dvec", 4) == 0) {
            t.scalar = MGLIR_SCALAR_DOUBLE;
            vn += 4;
        } else if (strncmp(vn, "vec", 3) == 0) {
            vn += 3;
        } else {
            vn = nullptr;
        }
        if (vn && vn[0] >= '2' && vn[0] <= '4' && vn[1] == '\0') {
            t.vec = (uint32_t)(vn[0] - '0');
            if (e->u.call.is_array_ctor)
                t.arr = e->u.call.arg_count;
            break;
        }
        {
            const char *mname = name;
            MGLIRScalar melt = MGLIR_SCALAR_FLOAT;
            if (strncmp(mname, "dmat", 4) == 0) {
                melt = MGLIR_SCALAR_DOUBLE;
                mname += 4;
            } else if (strncmp(mname, "mat", 3) == 0) {
                mname += 3;
            } else {
                mname = nullptr;
            }
            if (mname) {
                if (mname[0] >= '2' && mname[0] <= '4' && mname[1] == '\0') {
                    t.scalar = melt;
                    t.cols = t.rows = (uint32_t)(mname[0] - '0');
                } else if (mname[0] >= '2' && mname[0] <= '4' &&
                           mname[1] == 'x' && mname[2] >= '2' &&
                           mname[2] <= '4' && mname[3] == '\0') {
                    t.scalar = melt;
                    t.cols = (uint32_t)(mname[0] - '0');
                    t.rows = (uint32_t)(mname[2] - '0');
                }
                if (e->u.call.is_array_ctor)
                    t.arr = e->u.call.arg_count;
            }
        }
        if (strcmp(name, "ballotARB") == 0) {
            t.scalar = MGLIR_SCALAR_UINT64;
        } else if (strcmp(name, "readInvocationARB") == 0 ||
                   strcmp(name, "readFirstInvocationARB") == 0) {
            if (e->u.call.arg_count > 0)
                t = exprType(cg, e->u.call.args[0], mod, locals);
        } else if (name && strncmp(name, "subgroup", 8) == 0) {
            if (strcmp(name, "subgroupElect") == 0 ||
                strcmp(name, "subgroupAny") == 0 ||
                strcmp(name, "subgroupAll") == 0 ||
                strcmp(name, "subgroupAllEqual") == 0 ||
                strcmp(name, "subgroupInverseBallot") == 0 ||
                strcmp(name, "subgroupBallotBitExtract") == 0) {
                t.scalar = MGLIR_SCALAR_BOOL;
            } else if (strcmp(name, "subgroupBallot") == 0) {
                t.scalar = MGLIR_SCALAR_UINT;
                t.vec = 4;
            } else if (strcmp(name, "subgroupBallotBitCount") == 0 ||
                       strcmp(name, "subgroupBallotInclusiveBitCount") == 0 ||
                       strcmp(name, "subgroupBallotExclusiveBitCount") == 0 ||
                       strcmp(name, "subgroupBallotFindLSB") == 0 ||
                       strcmp(name, "subgroupBallotFindMSB") == 0) {
                t.scalar = MGLIR_SCALAR_UINT;
            } else if (e->u.call.arg_count > 0) {
                t = exprType(cg, e->u.call.args[0], mod, locals);
            }
        } else if (cg.structTypes.count(name)) {
            if (e->u.call.is_array_ctor)
                t.arr = e->u.call.arg_count;
        } else if (strcmp(name, "abs") == 0 ||
                   strcmp(name, "sign") == 0 ||
                   strcmp(name, "floor") == 0 ||
                   strcmp(name, "trunc") == 0 ||
                   strcmp(name, "round") == 0 ||
                   strcmp(name, "roundEven") == 0 ||
                   strcmp(name, "ceil") == 0 ||
                   strcmp(name, "fract") == 0 ||
                   strcmp(name, "mod") == 0 ||
                   strcmp(name, "min") == 0 ||
                   strcmp(name, "max") == 0 ||
                   strcmp(name, "min3") == 0 ||
                   strcmp(name, "max3") == 0 ||
                   strcmp(name, "mid3") == 0 ||
                   strcmp(name, "clamp") == 0 ||
                   strcmp(name, "fma") == 0 ||
                   strcmp(name, "mix") == 0 ||
                   strcmp(name, "sin") == 0 ||
                   strcmp(name, "cos") == 0 ||
                   strcmp(name, "tan") == 0 ||
                   strcmp(name, "asin") == 0 ||
                   strcmp(name, "acos") == 0 ||
                   strcmp(name, "atan") == 0 ||
                   strcmp(name, "sinh") == 0 ||
                   strcmp(name, "cosh") == 0 ||
                   strcmp(name, "tanh") == 0 ||
                   strcmp(name, "asinh") == 0 ||
                   strcmp(name, "acosh") == 0 ||
                   strcmp(name, "atanh") == 0 ||
                   strcmp(name, "radians") == 0 ||
                   strcmp(name, "degrees") == 0 ||
                   strcmp(name, "pow") == 0 ||
                   strcmp(name, "exp") == 0 ||
                   strcmp(name, "log") == 0 ||
                   strcmp(name, "exp2") == 0 ||
                   strcmp(name, "log2") == 0 ||
                   strcmp(name, "sqrt") == 0 ||
                   strcmp(name, "inversesqrt") == 0 ||
                   strcmp(name, "normalize") == 0 ||
                   strcmp(name, "faceforward") == 0 ||
                   strcmp(name, "reflect") == 0 ||
                   strcmp(name, "refract") == 0 ||
                   strcmp(name, "dFdx") == 0 ||
                   strcmp(name, "dFdy") == 0 ||
                   strcmp(name, "fwidth") == 0 ||
                   strcmp(name, "dFdxFine") == 0 ||
                   strcmp(name, "dFdyFine") == 0 ||
                   strcmp(name, "fwidthFine") == 0 ||
                   strcmp(name, "dFdxCoarse") == 0 ||
                   strcmp(name, "dFdyCoarse") == 0 ||
                   strcmp(name, "fwidthCoarse") == 0 ||
                   strcmp(name, "bitfieldExtract") == 0 ||
                   strcmp(name, "bitfieldInsert") == 0 ||
                   strcmp(name, "bitfieldReverse") == 0 ||
                   strcmp(name, "ldexp") == 0 ||
                   strcmp(name, "frexp") == 0 ||
                   strcmp(name, "modf") == 0) {
            /* genType/genIType/genUType/genDType result follows args[0]. */
            if (e->u.call.arg_count > 0)
                t = exprType(cg, e->u.call.args[0], mod, locals);
        } else if (strcmp(name, "step") == 0) {
            if (e->u.call.arg_count >= 2)
                t = exprType(cg, e->u.call.args[1], mod, locals);
        } else if (strcmp(name, "smoothstep") == 0) {
            if (e->u.call.arg_count >= 3)
                t = exprType(cg, e->u.call.args[2], mod, locals);
        } else if (strcmp(name, "cross") == 0) {
            bool anyDouble = false;
            for (uint32_t ai = 0; ai < e->u.call.arg_count; ++ai) {
                if (exprType(cg, e->u.call.args[ai], mod, locals).scalar ==
                    MGLIR_SCALAR_DOUBLE) {
                    anyDouble = true;
                    break;
                }
            }
            t.scalar = anyDouble ? MGLIR_SCALAR_DOUBLE : MGLIR_SCALAR_FLOAT;
            t.vec = 3;
        } else if (strcmp(name, "floatBitsToInt") == 0 ||
                   strcmp(name, "floatBitsToUint") == 0) {
            t.scalar = strcmp(name, "floatBitsToUint") == 0
                ? MGLIR_SCALAR_UINT : MGLIR_SCALAR_INT;
            if (e->u.call.arg_count > 0)
                t.vec = exprType(cg, e->u.call.args[0], mod, locals).vec;
        } else if (strcmp(name, "intBitsToFloat") == 0 ||
                   strcmp(name, "uintBitsToFloat") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT;
            if (e->u.call.arg_count > 0)
                t.vec = exprType(cg, e->u.call.args[0], mod, locals).vec;
        } else if (strcmp(name, "packDouble2x32") == 0) {
            t.scalar = MGLIR_SCALAR_DOUBLE;
            t.vec = 0;
        } else if (strcmp(name, "unpackDouble2x32") == 0) {
            t.scalar = MGLIR_SCALAR_UINT;
            t.vec = 2;
        } else if (strcmp(name, "length") == 0 ||
                   strcmp(name, "distance") == 0 ||
                   strcmp(name, "dot") == 0 ||
                   strcmp(name, "determinant") == 0) {
            bool anyDouble = false;
            for (uint32_t ai = 0; ai < e->u.call.arg_count; ++ai) {
                if (exprType(cg, e->u.call.args[ai], mod, locals).scalar ==
                    MGLIR_SCALAR_DOUBLE) {
                    anyDouble = true;
                    break;
                }
            }
            t.scalar = anyDouble ? MGLIR_SCALAR_DOUBLE : MGLIR_SCALAR_FLOAT;
            t.vec = 0;
        } else if (strcmp(name, "inverse") == 0 ||
                   strcmp(name, "matrixCompMult") == 0) {
            if (e->u.call.arg_count > 0) {
                t = exprType(cg, e->u.call.args[0], mod, locals);
                bool anyDouble = (t.scalar == MGLIR_SCALAR_DOUBLE);
                for (uint32_t ai = 1; ai < e->u.call.arg_count; ++ai) {
                    if (exprType(cg, e->u.call.args[ai], mod, locals).scalar ==
                        MGLIR_SCALAR_DOUBLE) {
                        anyDouble = true;
                        break;
                    }
                }
                t.scalar = anyDouble ? MGLIR_SCALAR_DOUBLE : MGLIR_SCALAR_FLOAT;
            }
        } else if (strcmp(name, "transpose") == 0) {
            if (e->u.call.arg_count > 0) {
                MType a0 = exprType(cg, e->u.call.args[0], mod, locals);
                t.scalar = a0.scalar;
                t.cols = a0.rows;
                t.rows = a0.cols;
                t.vec = 0;
            }
        } else if (strcmp(name, "outerProduct") == 0) {
            if (e->u.call.arg_count >= 2) {
                MType a0 = exprType(cg, e->u.call.args[0], mod, locals);
                MType a1 = exprType(cg, e->u.call.args[1], mod, locals);
                t.scalar = (a0.scalar == MGLIR_SCALAR_DOUBLE ||
                            a1.scalar == MGLIR_SCALAR_DOUBLE)
                               ? MGLIR_SCALAR_DOUBLE
                               : MGLIR_SCALAR_FLOAT;
                t.rows = a0.vec;
                t.cols = a1.vec;
                t.vec = 0;
            }
        } else if (strcmp(name, "lessThanEqual") == 0 ||
                   strcmp(name, "lessThan") == 0 ||
                   strcmp(name, "greaterThan") == 0 ||
                   strcmp(name, "greaterThanEqual") == 0 ||
                   strcmp(name, "equal") == 0 ||
                   strcmp(name, "notEqual") == 0 ||
                   strcmp(name, "isnan") == 0 ||
                   strcmp(name, "isinf") == 0 ||
                   strcmp(name, "not") == 0) {
            t.scalar = MGLIR_SCALAR_BOOL;
            if (e->u.call.arg_count > 0)
                t.vec = exprType(cg, e->u.call.args[0], mod, locals).vec;
        } else if (strcmp(name, "all") == 0 || strcmp(name, "any") == 0) {
            t.scalar = MGLIR_SCALAR_BOOL;
            t.vec = 0;
        } else if (strcmp(name, "bitCount") == 0 ||
                   strcmp(name, "findLSB") == 0 ||
                   strcmp(name, "findMSB") == 0) {
            t.scalar = MGLIR_SCALAR_INT;
            if (e->u.call.arg_count > 0)
                t.vec = exprType(cg, e->u.call.args[0], mod, locals).vec;
        }
        break;
    }
    case MGL_EXPR_UNARY:
        t = exprType(cg, e->u.unary.operand, mod, locals);
        break;
    case MGL_EXPR_ASSIGN:
        t = exprType(cg, e->u.assign.lhs, mod, locals);
        break;
    case MGL_EXPR_BINARY: {
        std::vector<const MGLExpr *> chain;
        const MGLExpr *cur = e;
        while (cur && cur->kind == MGL_EXPR_BINARY) {
            chain.push_back(cur);
            cur = cur->u.binary.lhs;
        }
        MType lt = exprType(cg, cur, mod, locals);
        for (size_t i = chain.size(); i > 0; --i) {
            const MGLExpr *node = chain[i - 1];
            uint32_t op = node->u.binary.op;
            MType rt = exprType(cg, node->u.binary.rhs, mod, locals);
            if (op == MGL_OP_COMMA) {
                lt = rt;
                continue;
            }
            if (op == MGL_OP_EQ || op == MGL_OP_NE || op == MGL_OP_LT ||
                op == MGL_OP_LE || op == MGL_OP_GT || op == MGL_OP_GE ||
                op == MGL_OP_LAND || op == MGL_OP_LOR || op == MGL_OP_LXOR) {
                lt = MType{};
                lt.scalar = MGLIR_SCALAR_BOOL;
                lt.vec = 0;
                continue;
            }
            MType nt = lt;
            if (op == MGL_OP_MUL) {
                if (lt.isMatrix() && rt.isMatrix()) {
                    nt = MType{};
                    nt.scalar = lt.scalar;
                    nt.cols = rt.cols;
                    nt.rows = lt.rows;
                    lt = nt;
                    continue;
                }
                if (lt.isMatrix() && rt.vec > 0) {
                    nt = MType{};
                    nt.scalar = lt.scalar;
                    nt.vec = lt.rows;
                    lt = nt;
                    continue;
                }
                if (lt.vec > 0 && rt.isMatrix()) {
                    nt = MType{};
                    nt.scalar = lt.scalar;
                    nt.vec = rt.cols;
                    lt = nt;
                    continue;
                }
            }
            if (lt.scalar != rt.scalar &&
                (rt.scalar == MGLIR_SCALAR_DOUBLE ||
                 (rt.scalar == MGLIR_SCALAR_FLOAT &&
                  lt.scalar != MGLIR_SCALAR_DOUBLE) ||
                 (rt.scalar == MGLIR_SCALAR_UINT &&
                  lt.scalar == MGLIR_SCALAR_INT) ||
                 (rt.scalar == MGLIR_SCALAR_UINT64 &&
                  lt.scalar == MGLIR_SCALAR_INT64))) {
                nt.scalar = rt.scalar;
            }
            if (!lt.vec && !lt.isMatrix() && (rt.vec || rt.isMatrix())) {
                nt.vec = rt.vec;
                nt.cols = rt.cols;
                nt.rows = rt.rows;
            }
            lt = nt;
        }
        t = lt;
        break;
    }
    case MGL_EXPR_TERNARY: {
        MType tt = exprType(cg, e->u.ternary.then, mod, locals);
        MType et = exprType(cg, e->u.ternary.else_, mod, locals);
        t = tt;
        if (tt.scalar != et.scalar) {
            if (et.scalar == MGLIR_SCALAR_DOUBLE ||
                (et.scalar == MGLIR_SCALAR_FLOAT &&
                 tt.scalar != MGLIR_SCALAR_DOUBLE) ||
                (et.scalar == MGLIR_SCALAR_UINT &&
                 tt.scalar == MGLIR_SCALAR_INT) ||
                (et.scalar == MGLIR_SCALAR_UINT64 &&
                 tt.scalar == MGLIR_SCALAR_INT64)) {
                t.scalar = et.scalar;
            }
        }
        if (!tt.vec && !tt.isMatrix() && (et.vec || et.isMatrix())) {
            t.vec = et.vec;
            t.cols = et.cols;
            t.rows = et.rows;
        }
        break;
    }
    default:
        break;
    }
    return t;
}

static uint32_t mtypeLength(const MType &t)
{
    /* GLSL 4.6 §5.8: array.length() is the array size.  A vec4[16] therefore
     * yields 16, not 4; checking vec/matrix first truncated vertex-attrib
     * copies in KHR-GL46.vertex_attrib_binding. */
    if (t.isArray() && t.arr) return t.arr;
    if (t.isMatrix()) return t.cols;
    if (t.vec) return t.vec;
    return 0;
}

static uint32_t lengthFromLLVMType(llvm::Type *ty)
{
    if (!ty) return 0;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty))
        return vt->getNumElements();
    if (ty->isArrayTy()) {
        llvm::Type *el = ty->getArrayElementType();
        if (el->isVectorTy() || el->isArrayTy())
            return ty->getArrayNumElements();
        return ty->getArrayNumElements();
    }
    return 0;
}

llvm::Value *emitGLSLTypeLength(
    Codegen &cg, const MGLExpr *object, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    if (const MGLIRType *leaf = blockMemberLeafType(object, mod)) {
        uint32_t n = mtypeLength(typeFromIR(leaf));
        if (n) return cg.b->getInt32(n);
    }
    if (const MGLIRType *ir = exprIRType(cg, object, mod, locals)) {
        uint32_t n = mtypeLength(typeFromIR(ir));
        if (n) return cg.b->getInt32(n);
    }
    if (object->kind == MGL_EXPR_MEMBER) {
        const MGLExpr *root = object->u.member.object;
        if (root && root->kind == MGL_EXPR_INDEX &&
            root->u.index.object &&
            root->u.index.object->kind == MGL_EXPR_VAR_REF) {
            root = root->u.index.object;
        }
        if (root && root->kind == MGL_EXPR_VAR_REF) {
            VarSym *sym = codegenBlockMember(
                cg, root->u.var_ref.name, object->u.member.field,
                VarSym::VARYING);
            if (!sym)
                sym = codegenBlockMember(
                    cg, root->u.var_ref.name, object->u.member.field,
                    VarSym::OUTPUT);
            if (sym) {
                uint32_t n = mtypeLength(sym->type);
                if (n) return cg.b->getInt32(n);
            }
        }
    }
    if (object->kind == MGL_EXPR_VAR_REF) {
        auto lit = cg.lvalues.find(object->u.var_ref.name);
        if (lit != cg.lvalues.end()) {
            uint32_t n = lengthFromLLVMType(lit->second->getType());
            if (n) return cg.b->getInt32(n);
        }
    }
    if (object->kind == MGL_EXPR_BINARY &&
        object->u.binary.op == MGL_OP_MUL) {
        MType l = exprType(cg, object->u.binary.lhs, mod, locals);
        MType r = exprType(cg, object->u.binary.rhs, mod, locals);
        if (l.isMatrix() && r.isMatrix() && l.cols == r.rows)
            return cg.b->getInt32(r.cols);
        if (l.vec && r.vec)
            return cg.b->getInt32(l.vec);
    }
    if (object->kind == MGL_EXPR_INDEX) {
        MType base = exprType(cg, object->u.index.object, mod, locals);
        if (base.isMatrix()) return cg.b->getInt32(base.rows);
        if (base.vec) return cg.b->getInt32(1u);
    }
    if (object->kind == MGL_EXPR_CALL && object->u.call.name &&
        strcmp(object->u.call.name, "outerProduct") == 0 &&
        object->u.call.arg_count == 2) {
        MType r = exprType(cg, object->u.call.args[1], mod, locals);
        if (r.vec) return cg.b->getInt32(r.vec);
    }
    MType mt = exprType(cg, object, mod, locals);
    uint32_t n = mtypeLength(mt);
    if (n) return cg.b->getInt32(n);
    return nullptr;
}

/* ---- math builtins (C1d) --------------------------------------------- */
/* Bodies in mgl_air_math.cpp; thin AirMathDeps facade. */

llvm::Value *emitMathBuiltin(Codegen &cg, const MGLExpr *e,
                                    const char *name, const MGLIRModule *mod,
                                    const std::map<std::string, MType> &locals)
{
    static const mgl::air::AirMathDeps deps = {
        emitExpr,
        callAirFn,
        dotProduct,
        broadcastTo,
        exprType,
        findSymbol,
        ssboRootSym,
        emitSSBOWrite,
        updateIndexPath,
        emitLValueWrite,
    };
    return mgl::air::emitMathBuiltin(cg, e, name, mod, locals, deps);
}

/* emitStmt body → mgl_air_stmt.cpp (C1g); forward decl kept above emitExpr. */

/* Assemble the stage output value: vertex = {position, varyings...},
 * fragment = render target color.  Unknown outputs fall back to undef. */
/* Metal's clip-space z range is [0,1] while GLSL writes [-1,1]; convert
 * before returning the position: z' = z*0.5 + w*0.5 (clip space). */
/* VS that never write gl_Position (CTS VS-only imageStore + rasterizer
 * discard) still need a defined [[position]].  Undef clip coords make
 * Metal pipeline creation throw, and the draw then uses the dummy
 * fallback PSO that does not run imageStore. */
/* GL 4.6 §13.5: clip against clip_distance[i] >= 0.  AGX [[clip_distance]]
 * drops a whole line when either endpoint is negative; interpolate the
 * distances as ordinary varyings and kill coverage here.
 * air.discard_fragment in this CFG crashes the AGX metallib compiler
 * (XPC_ERROR_CONNECTION_INTERRUPTED).  Writing a cleared color was wrong
 * when the clear is opaque (e.g. (0,0,0,1)): clipped fragments must leave
 * the framebuffer unchanged.  Force [[sample_mask]] = 0 instead (Metal
 * honours it even on non-MSAA targets). */
/* Fragment return assembly, advanced blend, logic op, post-depth coverage,
 * and interpolateAt* builtins live in air_fragment.cpp (Phase 6.1). */


/* ---- statements (C1g) ------------------------------------------------ */
/* Bodies in mgl_air_stmt.cpp; thin AirStmtDeps facade. */


} /* namespace mgl::air */
