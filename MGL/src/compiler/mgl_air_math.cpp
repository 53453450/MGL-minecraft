/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_air_math.cpp
 * C1d — AIR math builtins extracted from mgl_air_backend.cpp
 * (emitMathBuiltin + float-intrinsic helpers).  Backend keeps a thin
 * AirMathDeps facade; emitExpr stays in the monolith (matrix → C1f).
 */

#include "mgl_air_codegen.h"

#include <cmath>
#include <cstring>
#include <utility>

#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"

namespace mgl {
namespace air {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif


/* Element-wise float intrinsic (scalar or vector operand). */
static llvm::Value *callFloatIntrinsic(Codegen &cg, llvm::Intrinsic::ID id,
                                llvm::Value *v) {
    return cg.b->CreateIntrinsic(id, {v->getType()}, {v});
}

/* The AGX compiler aborts (XPC_ERROR_CONNECTION_INTERRUPTED, "unable to
 * legalize instruction") on llvm.sin / llvm.cos / llvm.pow in a fragment
 * program, so those go through AIR library calls instead.  With
 * air.compile.fast_math_enable we emit air.fast_* (Apple metalfe default)
 * rather than the precise air.* variants. */
static llvm::Value *callAirFastUnary(Codegen &cg, const AirMathDeps &deps,
                                     const char *airfn, llvm::Value *a0) {
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *retT = a0->getType();
    auto cI = [&](uint32_t v) {
        return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), v);
    };
    if (retT->isVectorTy()) {
        auto *vt = llvm::cast<llvm::FixedVectorType>(retT);
        uint32_t n = vt->getElementCount().getFixedValue();
        llvm::Value *r = llvm::UndefValue::get(retT);
        for (uint32_t i = 0; i < n; i++) {
            llvm::Value *x = cg.b->CreateExtractElement(a0, cI(i));
            x = deps.callAirFn(cg, airfn, f32, {x});
            r = cg.b->CreateInsertElement(r, x, cI(i));
        }
        return r;
    }
    return deps.callAirFn(cg, airfn, f32, {a0});
}

static bool typeIsIntLike(llvm::Type *t) {
    /* i64 is the AGX double payload, not a GLSL int genType — keep it off
     * the signed-int abs/min/max/clamp paths so soft-float can run. */
    if (!t->isIntOrIntVectorTy())
        return false;
    unsigned bits = t->isVectorTy()
        ? llvm::cast<llvm::FixedVectorType>(t)->getElementType()
              ->getIntegerBitWidth()
        : t->getIntegerBitWidth();
    if (bits == 64u)
        return false;
    return !t->isVectorTy() || llvm::cast<llvm::FixedVectorType>(t)
                                   ->getElementType()
                                   ->isIntegerTy();
}

/* Constant 0.0 / 1.0 with the shape of `t` (scalar or vector). */
static llvm::Constant *fpConstOf(Codegen &cg, llvm::Type *t, double v) {
    llvm::Constant *c =
        llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), v);
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
        return llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(
                (uint32_t)vt->getElementCount().getFixedValue()),
            c);
    }
    return c;
}

/* Match Apple metalfe's fast-math-safe IEEE classification: bitcast to integer
 * so fast-math (nnan/ninf) cannot fold isnan/isinf or x != x / x == x away. */
static llvm::Value *emitBitcastFPClassCmp(Codegen &cg, llvm::Value *v,
                                          bool checkInf, bool invertNan) {
    llvm::Type *ty = v->getType();
    llvm::Value *absBits = nullptr;
    llvm::Value *expMask = nullptr;
    if (ty->isIntOrIntVectorTy() && ty->getScalarSizeInBits() == 64) {
        absBits = cg.b->CreateAnd(
            v, llvm::ConstantInt::get(ty, 0x7fffffffffffffffULL));
        expMask = llvm::ConstantInt::get(ty, 0x7ff0000000000000ULL);
    } else {
        llvm::Type *iTy = ty->isVectorTy()
            ? static_cast<llvm::Type *>(llvm::VectorType::get(
                  cg.b->getInt32Ty(),
                  llvm::cast<llvm::FixedVectorType>(ty)->getElementCount()))
            : static_cast<llvm::Type *>(cg.b->getInt32Ty());
        llvm::Value *bits = cg.b->CreateBitCast(v, iTy);
        absBits = cg.b->CreateAnd(bits,
                                  llvm::ConstantInt::get(iTy, 0x7fffffffu));
        expMask = llvm::ConstantInt::get(iTy, 0x7f800000u);
    }
    if (checkInf) return cg.b->CreateICmpEQ(absBits, expMask);
    return invertNan ? cg.b->CreateICmpULE(absBits, expMask)
                     : cg.b->CreateICmpUGT(absBits, expMask);
}

/* ---- math builtins ----------------------------------------------------- */

llvm::Value *emitMathBuiltin(Codegen &cg, const MGLExpr *e,
                            const char *name, const MGLIRModule *mod,
                            const std::map<std::string, MType> &locals,
                            const AirMathDeps &deps)
{
    auto arg = [&](uint32_t i) -> llvm::Value * {
        return deps.emitExpr(cg, e->u.call.args[i], mod, locals);
    };
    auto farg = [&](uint32_t i) -> llvm::Value * {
        llvm::Value *v = arg(i);
        return v ? coerceScalar(cg, v, MGLIR_SCALAR_FLOAT) : nullptr;
    };
    auto need = [&](uint32_t want) -> bool {
        if (e->u.call.arg_count == want) return true;
        cg.err = 1;
        cg.errmsg = std::string("codegen: builtin '") + name + "' expects " +
                    std::to_string(want) + " argument(s)";
        return false;
    };
    auto isDoubleType = [](llvm::Type *ty) -> bool {
        return ty && ty->isIntOrIntVectorTy() &&
               ty->getScalarSizeInBits() == 64;
    };
    auto argIsDouble = [&](uint32_t i, llvm::Value *v) -> bool {
        return isDoubleType(v ? v->getType() : nullptr) ||
               (i < e->u.call.arg_count &&
                deps.exprType(cg, e->u.call.args[i], mod, locals).scalar ==
                    MGLIR_SCALAR_DOUBLE);
    };
    auto widenIfScalarDouble = [&](llvm::Value *r,
                                   bool as_double) -> llvm::Value * {
        return (as_double && r && !r->getType()->isVectorTy())
                   ? coerceScalar(cg, r, MGLIR_SCALAR_DOUBLE)
                   : r;
    };

    /* --- float scalar/vector functions --- */
    llvm::Value *a0 = nullptr, *a1 = nullptr, *a2 = nullptr;
    (void)a1;
    (void)a2;

    if (strcmp(name, "lessThanEqual") == 0) {
        if (!need(2)) {
            return nullptr;
        }
        a0 = farg(0);
        a1 = farg(1);
        if (!a0 || !a1) {
            return nullptr;
        }
        return cg.b->CreateFCmp(llvm::CmpInst::FCMP_OLE, a0, a1);
    }
    if (strcmp(name, "lessThan") == 0 || strcmp(name, "greaterThan") == 0 ||
        strcmp(name, "greaterThanEqual") == 0 ||
        strcmp(name, "equal") == 0 || strcmp(name, "notEqual") == 0) {
        if (!need(2)) {
            return nullptr;
        }
        a0 = arg(0);
        a1 = arg(1);
        if (!a0 || !a1) {
            return nullptr;
        }
        llvm::CmpInst::Predicate fPred = llvm::CmpInst::FCMP_OLT;
        llvm::CmpInst::Predicate iPred = llvm::CmpInst::ICMP_SLT;
        if (strcmp(name, "greaterThan") == 0) {
            fPred = llvm::CmpInst::FCMP_OGT;
            iPred = llvm::CmpInst::ICMP_SGT;
        } else if (strcmp(name, "greaterThanEqual") == 0) {
            fPred = llvm::CmpInst::FCMP_OGE;
            iPred = llvm::CmpInst::ICMP_SGE;
        } else if (strcmp(name, "equal") == 0) {
            fPred = llvm::CmpInst::FCMP_OEQ;
            iPred = llvm::CmpInst::ICMP_EQ;
        } else if (strcmp(name, "notEqual") == 0) {
            fPred = llvm::CmpInst::FCMP_UNE;
            iPred = llvm::CmpInst::ICMP_NE;
        }
        if (a0->getType()->isFPOrFPVectorTy() ||
            isDoubleType(a0->getType()) || isDoubleType(a1->getType())) {
            MGLIRScalar s0 = isDoubleType(a0->getType())
                ? MGLIR_SCALAR_DOUBLE
                : deps.exprType(cg, e->u.call.args[0], mod, locals).scalar;
            MGLIRScalar s1 = isDoubleType(a1->getType())
                ? MGLIR_SCALAR_DOUBLE
                : deps.exprType(cg, e->u.call.args[1], mod, locals).scalar;
            a0 = coerceScalar(cg, a0, MGLIR_SCALAR_FLOAT, s0);
            a1 = coerceScalar(cg, a1, MGLIR_SCALAR_FLOAT, s1);
            if (sameFloatOperand(a0, a1) && (fPred == llvm::CmpInst::FCMP_OEQ ||
                                             fPred == llvm::CmpInst::FCMP_UNE)) {
                return emitBitcastFPClassCmp(
                    cg, a0, false, fPred == llvm::CmpInst::FCMP_OEQ);
            }
            return cg.b->CreateFCmp(fPred, a0, a1);
        }
        a0 = coerceScalar(cg, a0, MGLIR_SCALAR_INT);
        a1 = coerceScalar(cg, a1, MGLIR_SCALAR_INT);
        return cg.b->CreateICmp(iPred, a0, a1);
    }
    if (strcmp(name, "all") == 0 || strcmp(name, "any") == 0) {
        if (!need(1)) {
            return nullptr;
        }
        a0 = arg(0);
        if (!a0) {
            return nullptr;
        }
        if (!a0->getType()->isVectorTy()) {
            return a0;
        }
        auto *vt = llvm::cast<llvm::FixedVectorType>(a0->getType());
        uint32_t n = (uint32_t)vt->getElementCount().getFixedValue();
        llvm::Value *acc = cg.b->CreateExtractElement(a0, (uint64_t)0);
        bool is_all = strcmp(name, "all") == 0;
        for (uint32_t i = 1; i < n; i++) {
            llvm::Value *lane = cg.b->CreateExtractElement(a0, (uint64_t)i);
            acc = is_all ? cg.b->CreateAnd(acc, lane)
                         : cg.b->CreateOr(acc, lane);
        }
        return acc;
    }
    if (strcmp(name, "not") == 0) {
        if (!need(1)) {
            return nullptr;
        }
        a0 = arg(0);
        if (!a0) {
            return nullptr;
        }
        llvm::Type *ty = a0->getType();
        llvm::Type *elt = ty->isVectorTy()
            ? llvm::cast<llvm::FixedVectorType>(ty)->getElementType()
            : ty;
        if (elt->isIntegerTy(1)) {
            return cg.b->CreateNot(a0);
        }
        llvm::Value *zero = llvm::Constant::getNullValue(ty);
        return cg.b->CreateICmpEQ(a0, zero);
    }

    if (strcmp(name, "floatBitsToInt") == 0 ||
        strcmp(name, "floatBitsToUint") == 0) {
        if (!need(1)) return nullptr;
        a0 = arg(0);
        if (!a0) return nullptr;
        if (a0->getType()->isVectorTy()) {
            return cg.b->CreateBitCast(a0, llvm::VectorType::get(
                llvm::Type::getInt32Ty(*cg.ctx),
                llvm::cast<llvm::FixedVectorType>(a0->getType())->getNumElements(),
                false));
        }
        return cg.b->CreateBitCast(a0, cg.b->getInt32Ty());
    }

    if (strcmp(name, "sin") == 0 || strcmp(name, "cos") == 0) {
        if (!need(1)) return nullptr;
        a0 = farg(0);
        if (!a0) return nullptr;
        return callAirFastUnary(
            cg, deps,
            strcmp(name, "sin") == 0 ? "air.fast_sin.f32"
                                     : "air.fast_cos.f32",
            a0);
    }
    if (strcmp(name, "sinh") == 0 || strcmp(name, "cosh") == 0 ||
        strcmp(name, "tanh") == 0 || strcmp(name, "asinh") == 0 ||
        strcmp(name, "acosh") == 0 || strcmp(name, "atanh") == 0) {
        /* GLSL §8.1 hyperbolic family via exp/log (LLVM 15 has no sinh*). */
        if (!need(1)) return nullptr;
        a0 = farg(0);
        if (!a0) return nullptr;
        llvm::Type *t = a0->getType();
        llvm::Value *one = fpConstOf(cg, t, 1.0);
        llvm::Value *half = fpConstOf(cg, t, 0.5);
        if (strcmp(name, "sinh") == 0 || strcmp(name, "cosh") == 0 ||
            strcmp(name, "tanh") == 0) {
            llvm::Value *ep =
                callFloatIntrinsic(cg, llvm::Intrinsic::exp, a0);
            llvm::Value *en = callFloatIntrinsic(
                cg, llvm::Intrinsic::exp, cg.b->CreateFNeg(a0));
            if (strcmp(name, "sinh") == 0)
                return cg.b->CreateFMul(cg.b->CreateFSub(ep, en), half);
            if (strcmp(name, "cosh") == 0)
                return cg.b->CreateFMul(cg.b->CreateFAdd(ep, en), half);
            /* tanh = sinh/cosh */
            return cg.b->CreateFDiv(cg.b->CreateFSub(ep, en),
                                    cg.b->CreateFAdd(ep, en));
        }
        if (strcmp(name, "asinh") == 0) {
            llvm::Value *xx = cg.b->CreateFMul(a0, a0);
            llvm::Value *root = callFloatIntrinsic(
                cg, llvm::Intrinsic::sqrt, cg.b->CreateFAdd(xx, one));
            return callFloatIntrinsic(cg, llvm::Intrinsic::log,
                                      cg.b->CreateFAdd(a0, root));
        }
        if (strcmp(name, "acosh") == 0) {
            llvm::Value *xx = cg.b->CreateFMul(a0, a0);
            llvm::Value *root = callFloatIntrinsic(
                cg, llvm::Intrinsic::sqrt, cg.b->CreateFSub(xx, one));
            return callFloatIntrinsic(cg, llvm::Intrinsic::log,
                                      cg.b->CreateFAdd(a0, root));
        }
        /* atanh(x) = 0.5 * log((1+x)/(1-x)) */
        llvm::Value *num = cg.b->CreateFAdd(one, a0);
        llvm::Value *den = cg.b->CreateFSub(one, a0);
        llvm::Value *lg = callFloatIntrinsic(cg, llvm::Intrinsic::log,
                                             cg.b->CreateFDiv(num, den));
        return cg.b->CreateFMul(lg, half);
    }
    if (strcmp(name, "exp") == 0 || strcmp(name, "exp2") == 0 ||
        strcmp(name, "log") == 0 || strcmp(name, "log2") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double =
            raw->getType()->isIntOrIntVectorTy() &&
            raw->getType()->getScalarSizeInBits() == 64;
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        const char *fn = strcmp(name, "exp") == 0    ? "air.fast_exp.f32"
                         : strcmp(name, "exp2") == 0 ? "air.fast_exp2.f32"
                         : strcmp(name, "log") == 0  ? "air.fast_log.f32"
                                                     : "air.fast_log2.f32";
        llvm::Value *r = callAirFastUnary(cg, deps, fn, a0);
        return widenIfScalarDouble(r, as_double);
    }
    if (strcmp(name, "floor") == 0 || strcmp(name, "ceil") == 0 ||
        strcmp(name, "trunc") == 0 || strcmp(name, "round") == 0 ||
        strcmp(name, "roundEven") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        if (strcmp(name, "roundEven") == 0) {
            llvm::Value *r = callAirFastUnary(cg, deps, "air.rint.f32", a0);
            return widenIfScalarDouble(r, as_double);
        }
        llvm::Intrinsic::ID id;
        if (strcmp(name, "floor") == 0) id = llvm::Intrinsic::floor;
        else if (strcmp(name, "ceil") == 0) id = llvm::Intrinsic::ceil;
        else if (strcmp(name, "trunc") == 0) id = llvm::Intrinsic::trunc;
        else id = llvm::Intrinsic::round;
        llvm::Value *r = callFloatIntrinsic(cg, id, a0);
        return widenIfScalarDouble(r, as_double);
    }
    if (strcmp(name, "sqrt") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        return widenIfScalarDouble(
            callAirFastUnary(cg, deps, "air.fast_sqrt.f32", a0), as_double);
    }
    if (strcmp(name, "length") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        return widenIfScalarDouble(
            callAirFastUnary(cg, deps, "air.fast_sqrt.f32",
                             deps.dotProduct(cg, a0, a0)),
            as_double);
    }
    if (strcmp(name, "distance") == 0) {
        if (!need(2)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        if (!raw0 || !raw1) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1) return nullptr;
        llvm::Value *d = cg.b->CreateFSub(a0, a1);
        return widenIfScalarDouble(
            callAirFastUnary(cg, deps, "air.fast_sqrt.f32",
                             deps.dotProduct(cg, d, d)),
            as_double);
    }
    if (strcmp(name, "normalize") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        llvm::Value *dd = deps.dotProduct(cg, a0, a0);
        if (cg.b->getFastMathFlags().isFast()) {
            llvm::Value *invLen = callAirFastUnary(cg, deps, "air.fast_rsqrt.f32", dd);
            return widenIfScalarDouble(
                cg.b->CreateFMul(a0, deps.broadcastTo(cg, invLen, a0->getType())),
                as_double);
        }
        llvm::Value *len = callAirFastUnary(cg, deps, "air.fast_sqrt.f32", dd);
        return widenIfScalarDouble(
            cg.b->CreateFDiv(a0, deps.broadcastTo(cg, len, a0->getType())),
            as_double);
    }
    if (strcmp(name, "dot") == 0) {
        if (!need(2)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        if (!raw0 || !raw1) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1) return nullptr;
        return widenIfScalarDouble(deps.dotProduct(cg, a0, a1), as_double);
    }
    if (strcmp(name, "inversesqrt") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        return widenIfScalarDouble(
            callAirFastUnary(cg, deps, "air.fast_rsqrt.f32", a0), as_double);
    }
    if (strcmp(name, "tan") == 0) {
        if (!need(1)) return nullptr;
        a0 = farg(0);
        if (!a0) return nullptr;
        return callAirFastUnary(cg, deps, "air.fast_tan.f32", a0);
    }
    if (strcmp(name, "fract") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        llvm::Value *fl = callFloatIntrinsic(cg, llvm::Intrinsic::floor, a0);
        llvm::Value *r = cg.b->CreateFSub(a0, fl);
        return widenIfScalarDouble(r, as_double);
    }
    if (strcmp(name, "isnan") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        /* GLSL 4.60 §8.3: true iff x is a NaN.  Lower via integer bitcast
         * (matching Apple metalfe) so fast-math (nnan) cannot fold to false. */
        if (raw->getType()->isIntOrIntVectorTy() &&
            raw->getType()->getScalarSizeInBits() == 64) {
            return emitBitcastFPClassCmp(cg, raw, false, false);
        }
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        return emitBitcastFPClassCmp(cg, a0, false, false);
    }
    if (strcmp(name, "isinf") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        /* GLSL 4.60 §8.3: true iff x is +/-inf.  Lower via integer bitcast
         * (matching Apple metalfe) so fast-math (ninf) cannot fold to false. */
        if (raw->getType()->isIntOrIntVectorTy() &&
            raw->getType()->getScalarSizeInBits() == 64) {
            return emitBitcastFPClassCmp(cg, raw, true, false);
        }
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        return emitBitcastFPClassCmp(cg, a0, true, false);
    }
    if (strcmp(name, "sign") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        if (!raw->getType()->isVectorTy() && isDoubleType(raw->getType())) {
            llvm::Value *absBits =
                cg.b->CreateAnd(raw, cg.b->getInt64(0x7FFFFFFFFFFFFFFFULL));
            llvm::Value *isZero = cg.b->CreateICmpEQ(absBits, cg.b->getInt64(0));
            llvm::Value *isNeg = cg.b->CreateICmpSLT(raw, cg.b->getInt64(0));
            llvm::Value *nz = cg.b->CreateSelect(
                isNeg, cg.b->getInt64(0xBFF0000000000000ULL),
                cg.b->getInt64(0x3FF0000000000000ULL));
            return cg.b->CreateSelect(isZero, cg.b->getInt64(0), nz);
        }
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        llvm::Type *t = a0->getType();
        llvm::Value *z = fpConstOf(cg, t, 0.0);
        llvm::Value *pos =
            cg.b->CreateFCmpOGT(a0, z);
        llvm::Value *one = fpConstOf(cg, t, 1.0);
        llvm::Value *neg = cg.b->CreateFCmpOLT(a0, z);
        llvm::Value *mone = fpConstOf(cg, t, -1.0);
        llvm::Value *sn = cg.b->CreateSelect(neg, mone, z);
        llvm::Value *r = cg.b->CreateSelect(pos, one, sn);
        return widenIfScalarDouble(r, as_double);
    }
    if (strcmp(name, "radians") == 0) {
        if (!need(1)) return nullptr;
        a0 = farg(0);
        if (!a0) return nullptr;
        return cg.b->CreateFMul(
            a0, fpConstOf(cg, a0->getType(),
                          M_PI / 180.0));
    }
    if (strcmp(name, "degrees") == 0) {
        if (!need(1)) return nullptr;
        a0 = farg(0);
        if (!a0) return nullptr;
        return cg.b->CreateFMul(
            a0, fpConstOf(cg, a0->getType(),
                          180.0 / M_PI));
    }
    if (strcmp(name, "pow") == 0) {
        if (!need(2)) return nullptr;
        a0 = farg(0);
        a1 = farg(1);
        if (!a0 || !a1) return nullptr;
        {
            llvm::Type *t = a0->getType();
            if (cg.b->getFastMathFlags().isFast()) {
                const llvm::ConstantFP *expCFP = llvm::dyn_cast<llvm::ConstantFP>(a1);
                if (!expCFP) {
                    if (auto *cdv = llvm::dyn_cast<llvm::ConstantDataVector>(a1)) {
                        expCFP = llvm::dyn_cast_or_null<llvm::ConstantFP>(cdv->getSplatValue());
                    } else if (auto *cv = llvm::dyn_cast<llvm::ConstantVector>(a1)) {
                        expCFP = llvm::dyn_cast_or_null<llvm::ConstantFP>(cv->getSplatValue());
                    }
                }
                if (expCFP) {
                    const float ev = expCFP->getValueAPF().convertToFloat();
                    if (ev == 0.0f) return fpConstOf(cg, t, 1.0);
                    if (ev == 1.0f) return a0;
                    if (ev == -1.0f) return cg.b->CreateFDiv(fpConstOf(cg, t, 1.0), a0);
                    if (ev == 2.0f) return cg.b->CreateFMul(a0, a0);
                    if (ev == 3.0f) {
                        llvm::Value *x2 = cg.b->CreateFMul(a0, a0);
                        return cg.b->CreateFMul(x2, a0);
                    }
                    if (ev == 4.0f) {
                        llvm::Value *x2 = cg.b->CreateFMul(a0, a0);
                        return cg.b->CreateFMul(x2, x2);
                    }
                    if (ev == 5.0f) {
                        llvm::Value *x2 = cg.b->CreateFMul(a0, a0);
                        llvm::Value *x4 = cg.b->CreateFMul(x2, x2);
                        return cg.b->CreateFMul(x4, a0);
                    }
                    if (ev == 6.0f) {
                        llvm::Value *x2 = cg.b->CreateFMul(a0, a0);
                        llvm::Value *x4 = cg.b->CreateFMul(x2, x2);
                        return cg.b->CreateFMul(x4, x2);
                    }
                    if (ev == 8.0f) {
                        llvm::Value *x2 = cg.b->CreateFMul(a0, a0);
                        llvm::Value *x4 = cg.b->CreateFMul(x2, x2);
                        return cg.b->CreateFMul(x4, x4);
                    }
                    if (ev == 0.5f) return callAirFastUnary(cg, deps, "air.fast_sqrt.f32", a0);
                    if (ev == -0.5f) return callAirFastUnary(cg, deps, "air.fast_rsqrt.f32", a0);
                }
            }
            const char *fn = "air.fast_pow.f32";
            if (t->isVectorTy()) a1 = deps.broadcastTo(cg, a1, t);
            if (!t->isVectorTy()) return deps.callAirFn(cg, fn, t, {a0, a1});
            llvm::Value *r = llvm::UndefValue::get(t);
            unsigned n = llvm::cast<llvm::FixedVectorType>(t)->getNumElements();
            for (unsigned i = 0; i < n; i++) {
                auto *ix = llvm::ConstantInt::get(cg.b->getInt32Ty(), i);
                llvm::Value *x = deps.callAirFn(
                    cg, fn, cg.b->getFloatTy(),
                    {cg.b->CreateExtractElement(a0, ix),
                     cg.b->CreateExtractElement(a1, ix)});
                r = cg.b->CreateInsertElement(r, x, ix);
            }
            return r;
        }
    }
    if (strcmp(name, "mod") == 0) {
        if (!need(2)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        if (!raw0 || !raw1) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1) return nullptr;
        llvm::Type *t = a0->getType();
        if (t->isVectorTy()) a1 = deps.broadcastTo(cg, a1, t);
        llvm::Value *q = callFloatIntrinsic(cg, llvm::Intrinsic::floor,
                                            cg.b->CreateFDiv(a0, a1));
        return widenIfScalarDouble(
            cg.b->CreateFSub(a0, cg.b->CreateFMul(q, a1)), as_double);
    }
    if (strcmp(name, "step") == 0) {
        if (!need(2)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        if (!raw0 || !raw1) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1) return nullptr;
        llvm::Type *t = a1->getType();
        if (t->isVectorTy()) a0 = deps.broadcastTo(cg, a0, t);
        llvm::Value *lt = cg.b->CreateFCmpOLT(a1, a0);
        return widenIfScalarDouble(
            cg.b->CreateSelect(lt, fpConstOf(cg, t, 0.0),
                               fpConstOf(cg, t, 1.0)),
            as_double);
    }
    if (strcmp(name, "smoothstep") == 0) {
        if (!need(3)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        llvm::Value *raw2 = arg(2);
        if (!raw0 || !raw1 || !raw2) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1) ||
                               argIsDouble(2, raw2);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        a2 = coerceScalar(cg, raw2, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1 || !a2) return nullptr;
        llvm::Type *t = a2->getType();
        if (t->isVectorTy()) {
            a0 = deps.broadcastTo(cg, a0, t);
            a1 = deps.broadcastTo(cg, a1, t);
        }
        llvm::Value *tt = cg.b->CreateFDiv(cg.b->CreateFSub(a2, a0),
                                           cg.b->CreateFSub(a1, a0));
        llvm::Value *zero = fpConstOf(cg, t, 0.0);
        llvm::Value *one = fpConstOf(cg, t, 1.0);
        tt = cg.b->CreateIntrinsic(llvm::Intrinsic::maxnum, {t}, {tt, zero});
        tt = cg.b->CreateIntrinsic(llvm::Intrinsic::minnum, {t}, {tt, one});
        llvm::Value *tt2 = cg.b->CreateFMul(tt, tt);
        llvm::Value *three = fpConstOf(cg, t, 3.0);
        llvm::Value *two = fpConstOf(cg, t, 2.0);
        return widenIfScalarDouble(
            cg.b->CreateFMul(tt2,
                             cg.b->CreateFSub(three, cg.b->CreateFMul(two, tt))),
            as_double);
    }
    if (strcmp(name, "min") == 0 || strcmp(name, "max") == 0) {
        if (!need(2)) return nullptr;
        a0 = arg(0);
        a1 = arg(1);
        if (!a0 || !a1) return nullptr;
        llvm::Type *t = a0->getType();
        MType a0ty = deps.exprType(cg, e->u.call.args[0], mod, locals);
        MType a1ty = deps.exprType(cg, e->u.call.args[1], mod, locals);
        if (typeIsIntLike(t) && typeIsIntLike(a1->getType()) &&
            a0ty.scalar != MGLIR_SCALAR_DOUBLE &&
            a1ty.scalar != MGLIR_SCALAR_DOUBLE) {
            bool isUnsigned = a0ty.scalar == MGLIR_SCALAR_UINT ||
                              a1ty.scalar == MGLIR_SCALAR_UINT;
            a1 = coerceScalar(cg, a1,
                              isUnsigned ? MGLIR_SCALAR_UINT : MGLIR_SCALAR_INT,
                              a1ty.scalar);
            if (t->isVectorTy()) a1 = deps.broadcastTo(cg, a1, t);
            llvm::CmpInst::Predicate p = strcmp(name, "min") == 0
                ? (isUnsigned ? llvm::CmpInst::ICMP_ULT : llvm::CmpInst::ICMP_SLT)
                : (isUnsigned ? llvm::CmpInst::ICMP_UGT : llvm::CmpInst::ICMP_SGT);
            return cg.b->CreateSelect(cg.b->CreateICmp(p, a0, a1), a0, a1);
        }
        /* float genType and AGX double (i64 payload) both soft-float here.
         * Also widen when sema typed the call as DOUBLE but Uniform*d
         * delivered f32 carriers (CTS fp64-case1 max(g_uniform_def,...)). */
        const bool as_double =
            (t->isIntOrIntVectorTy() && t->getScalarSizeInBits() == 64) ||
            a0ty.scalar == MGLIR_SCALAR_DOUBLE ||
            a1ty.scalar == MGLIR_SCALAR_DOUBLE;
        a0 = coerceScalar(cg, a0, MGLIR_SCALAR_FLOAT, a0ty.scalar);
        a1 = coerceScalar(cg, a1, MGLIR_SCALAR_FLOAT, a1ty.scalar);
        t = a0->getType();
        if (t->isVectorTy()) a1 = deps.broadcastTo(cg, a1, t);
        llvm::Intrinsic::ID id = strcmp(name, "min") == 0
            ? llvm::Intrinsic::minnum : llvm::Intrinsic::maxnum;
        llvm::Value *r = cg.b->CreateIntrinsic(id, {t}, {a0, a1});
        return widenIfScalarDouble(r, as_double);
    }
    if (strcmp(name, "min3") == 0 || strcmp(name, "max3") == 0 ||
        strcmp(name, "mid3") == 0) {
        if (!need(3)) return nullptr;
        a0 = arg(0);
        a1 = arg(1);
        a2 = arg(2);
        if (!a0 || !a1 || !a2) return nullptr;
        MType a0ty = deps.exprType(cg, e->u.call.args[0], mod, locals);
        MType a1ty = deps.exprType(cg, e->u.call.args[1], mod, locals);
        MType a2ty = deps.exprType(cg, e->u.call.args[2], mod, locals);
        if (typeIsIntLike(a0->getType()) && typeIsIntLike(a1->getType()) &&
            typeIsIntLike(a2->getType()) &&
            a0ty.scalar != MGLIR_SCALAR_DOUBLE &&
            a1ty.scalar != MGLIR_SCALAR_DOUBLE &&
            a2ty.scalar != MGLIR_SCALAR_DOUBLE) {
            bool isUnsigned = a0ty.scalar == MGLIR_SCALAR_UINT ||
                              a1ty.scalar == MGLIR_SCALAR_UINT ||
                              a2ty.scalar == MGLIR_SCALAR_UINT;
            MGLIRScalar tgt =
                isUnsigned ? MGLIR_SCALAR_UINT : MGLIR_SCALAR_INT;
            a0 = coerceScalar(cg, a0, tgt, a0ty.scalar);
            a1 = coerceScalar(cg, a1, tgt, a1ty.scalar);
            a2 = coerceScalar(cg, a2, tgt, a2ty.scalar);
            llvm::Type *t = a0->getType();
            if (t->isVectorTy()) {
                a1 = deps.broadcastTo(cg, a1, t);
                a2 = deps.broadcastTo(cg, a2, t);
            }
            auto imin = [&](llvm::Value *x, llvm::Value *y) {
                return cg.b->CreateSelect(
                    cg.b->CreateICmp(isUnsigned ? llvm::CmpInst::ICMP_ULT
                                                : llvm::CmpInst::ICMP_SLT,
                                     x, y),
                    x, y);
            };
            auto imax = [&](llvm::Value *x, llvm::Value *y) {
                return cg.b->CreateSelect(
                    cg.b->CreateICmp(isUnsigned ? llvm::CmpInst::ICMP_UGT
                                                : llvm::CmpInst::ICMP_SGT,
                                     x, y),
                    x, y);
            };
            if (strcmp(name, "min3") == 0) return imin(imin(a0, a1), a2);
            if (strcmp(name, "max3") == 0) return imax(imax(a0, a1), a2);
            return imax(imin(a0, a1), imin(imax(a0, a1), a2));
        }
        a0 = coerceScalar(cg, a0, MGLIR_SCALAR_FLOAT, a0ty.scalar);
        a1 = coerceScalar(cg, a1, MGLIR_SCALAR_FLOAT, a1ty.scalar);
        a2 = coerceScalar(cg, a2, MGLIR_SCALAR_FLOAT, a2ty.scalar);
        llvm::Type *t = a0->getType();
        if (t->isVectorTy()) {
            a1 = deps.broadcastTo(cg, a1, t);
            a2 = deps.broadcastTo(cg, a2, t);
        }
        auto fmin = [&](llvm::Value *x, llvm::Value *y) {
            return cg.b->CreateIntrinsic(llvm::Intrinsic::minnum, {t}, {x, y});
        };
        auto fmax = [&](llvm::Value *x, llvm::Value *y) {
            return cg.b->CreateIntrinsic(llvm::Intrinsic::maxnum, {t}, {x, y});
        };
        if (strcmp(name, "min3") == 0) return fmin(fmin(a0, a1), a2);
        if (strcmp(name, "max3") == 0) return fmax(fmax(a0, a1), a2);
        return fmax(fmin(a0, a1), fmin(fmax(a0, a1), a2));
    }
    if (strcmp(name, "clamp") == 0 || strcmp(name, "mix") == 0) {
        if (!need(3)) return nullptr;
        a0 = arg(0);
        a1 = arg(1);
        a2 = arg(2);
        if (!a0 || !a1 || !a2) return nullptr;
        MType a0ty = deps.exprType(cg, e->u.call.args[0], mod, locals);
        MType a1ty = deps.exprType(cg, e->u.call.args[1], mod, locals);
        MType a2ty = deps.exprType(cg, e->u.call.args[2], mod, locals);
        llvm::Type *t = a0->getType();
        if (strcmp(name, "clamp") == 0) {
            if (typeIsIntLike(t) && typeIsIntLike(a1->getType()) &&
                typeIsIntLike(a2->getType()) &&
                a0ty.scalar != MGLIR_SCALAR_DOUBLE &&
                a1ty.scalar != MGLIR_SCALAR_DOUBLE &&
                a2ty.scalar != MGLIR_SCALAR_DOUBLE) {
                bool isUnsigned = a0ty.scalar == MGLIR_SCALAR_UINT ||
                                  a1ty.scalar == MGLIR_SCALAR_UINT ||
                                  a2ty.scalar == MGLIR_SCALAR_UINT;
                MGLIRScalar tgt =
                    isUnsigned ? MGLIR_SCALAR_UINT : MGLIR_SCALAR_INT;
                a1 = coerceScalar(cg, a1, tgt, a1ty.scalar);
                a2 = coerceScalar(cg, a2, tgt, a2ty.scalar);
                if (t->isVectorTy()) {
                    a1 = deps.broadcastTo(cg, a1, t);
                    a2 = deps.broadcastTo(cg, a2, t);
                }
                llvm::Value *mx = cg.b->CreateSelect(
                    cg.b->CreateICmp(isUnsigned ? llvm::CmpInst::ICMP_UGT
                                                : llvm::CmpInst::ICMP_SGT,
                                     a0, a1),
                    a0, a1);
                return cg.b->CreateSelect(
                    cg.b->CreateICmp(isUnsigned ? llvm::CmpInst::ICMP_ULT
                                                : llvm::CmpInst::ICMP_SLT,
                                     mx, a2),
                    mx, a2);
            }
            const bool as_double = argIsDouble(0, a0) || argIsDouble(1, a1) ||
                                   argIsDouble(2, a2);
            a0 = coerceScalar(cg, a0, MGLIR_SCALAR_FLOAT, a0ty.scalar);
            a1 = coerceScalar(cg, a1, MGLIR_SCALAR_FLOAT, a1ty.scalar);
            a2 = coerceScalar(cg, a2, MGLIR_SCALAR_FLOAT, a2ty.scalar);
            t = a0->getType();
            if (t->isVectorTy()) {
                a1 = deps.broadcastTo(cg, a1, t);
                a2 = deps.broadcastTo(cg, a2, t);
            }
            llvm::Value *mx = cg.b->CreateIntrinsic(
                llvm::Intrinsic::maxnum, {t}, {a0, a1});
            return widenIfScalarDouble(
                cg.b->CreateIntrinsic(llvm::Intrinsic::minnum, {t}, {mx, a2}),
                as_double);
        }
        /* mix(x, y, a) with boolean a is a per-component select (GLSL 4.50
         * mix(genType, genType, genBType)).  Float a stays the lerp. */
        if (typeIsIntLike(a2->getType()) &&
            a2->getType()->getScalarSizeInBits() <= 8u) {
            if (a0->getType() != a1->getType()) {
                const bool as_double = argIsDouble(0, a0) || argIsDouble(1, a1);
                if (as_double && !a0->getType()->isVectorTy() &&
                    !a1->getType()->isVectorTy()) {
                    a0 = coerceScalar(cg, a0, MGLIR_SCALAR_DOUBLE, a0ty.scalar);
                    a1 = coerceScalar(cg, a1, MGLIR_SCALAR_DOUBLE, a1ty.scalar);
                } else {
                    a0 = coerceScalar(cg, a0, MGLIR_SCALAR_FLOAT, a0ty.scalar);
                    a1 = coerceScalar(cg, a1, MGLIR_SCALAR_FLOAT, a1ty.scalar);
                }
                t = a0->getType();
            }
            llvm::Value *cond = a2;
            if (a2->getType()->getScalarSizeInBits() != 1u) {
                cond = cg.b->CreateICmpNE(
                    a2, llvm::Constant::getNullValue(a2->getType()));
            }
            if (t->isVectorTy() && !cond->getType()->isVectorTy()) {
                auto *vt = llvm::cast<llvm::FixedVectorType>(t);
                cond = cg.b->CreateVectorSplat(
                    vt->getElementCount().getFixedValue(), cond);
            }
            return cg.b->CreateSelect(cond, a1, a0);
        }
        /* Float lerp: GLSL 4.60 §4.1.10 allows int/uint x/y (e.g.
         * mix(10, 4, floatT)) to implicitly convert to float. */
        const bool as_double = argIsDouble(0, a0) || argIsDouble(1, a1) ||
                               argIsDouble(2, a2);
        a0 = coerceScalar(cg, a0, MGLIR_SCALAR_FLOAT, a0ty.scalar);
        a1 = coerceScalar(cg, a1, MGLIR_SCALAR_FLOAT, a1ty.scalar);
        a2 = coerceScalar(cg, a2, MGLIR_SCALAR_FLOAT, a2ty.scalar);
        t = a0->getType();
        if (t->isVectorTy()) a2 = deps.broadcastTo(cg, a2, t);
        if (cg.b->getFastMathFlags().isFast()) {
            llvm::Value *diff = cg.b->CreateFSub(a1, a0);
            return widenIfScalarDouble(
                cg.b->CreateIntrinsic(llvm::Intrinsic::fma, {t},
                                      {a2, diff, a0}),
                as_double);
        }
        llvm::Value *one = fpConstOf(cg, t, 1.0);
        llvm::Value *s = cg.b->CreateFSub(one, a2);
        llvm::Value *term = cg.b->CreateFMul(a0, s);
        return widenIfScalarDouble(
            cg.b->CreateIntrinsic(llvm::Intrinsic::fma, {t}, {a1, a2, term}),
            as_double);
    }
    /* GLSL 4.00 / gpu_shader5: fma(a, b, c) = a * b + c. */
    if (strcmp(name, "fma") == 0) {
        if (!need(3)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        llvm::Value *raw2 = arg(2);
        if (!raw0 || !raw1 || !raw2) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1) ||
                               argIsDouble(2, raw2);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        a2 = coerceScalar(cg, raw2, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1 || !a2) return nullptr;
        llvm::Type *t = a0->getType();
        if (t->isVectorTy()) {
            a1 = deps.broadcastTo(cg, a1, t);
            a2 = deps.broadcastTo(cg, a2, t);
        }
        return widenIfScalarDouble(
            cg.b->CreateIntrinsic(llvm::Intrinsic::fma, {t}, {a0, a1, a2}),
            as_double);
    }
    if (strcmp(name, "abs") == 0) {
        if (!need(1)) return nullptr;
        a0 = arg(0);
        if (!a0) return nullptr;
        llvm::Type *t = a0->getType();
        if (!t->isVectorTy() && isDoubleType(t)) {
            return cg.b->CreateAnd(a0, cg.b->getInt64(0x7FFFFFFFFFFFFFFFULL));
        }
        if (typeIsIntLike(t)) {
            llvm::Value *neg = cg.b->CreateNeg(a0);
            return cg.b->CreateSelect(
                cg.b->CreateICmp(llvm::CmpInst::ICMP_SLT, a0,
                                 llvm::Constant::getNullValue(t)),
                neg, a0);
        }
        const bool as_double = argIsDouble(0, a0);
        /* float genType + double (i64) → soft fabs. */
        a0 = coerceScalar(cg, a0, MGLIR_SCALAR_FLOAT);
        llvm::Value *r = callFloatIntrinsic(cg, llvm::Intrinsic::fabs, a0);
        /* Sema types scalar double abs as DOUBLE; widen soft result back to i64. */
        return widenIfScalarDouble(r, as_double);
    }
    if (strcmp(name, "reflect") == 0) {
        if (!need(2)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        if (!raw0 || !raw1) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1) return nullptr;
        llvm::Value *d = deps.dotProduct(cg, a1, a0);
        d = cg.b->CreateFMul(d, fpConstOf(cg, d->getType(), 2.0));
        d = deps.broadcastTo(cg, d, a0->getType());
        llvm::Value *p = cg.b->CreateFMul(d, a1);
        return widenIfScalarDouble(cg.b->CreateFSub(a0, p), as_double);
    }
    if (strcmp(name, "refract") == 0) {
        if (!need(3)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        llvm::Value *raw2 = arg(2);
        if (!raw0 || !raw1 || !raw2) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1) ||
                               argIsDouble(2, raw2);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        a2 = coerceScalar(cg, raw2, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1 || !a2) return nullptr;
        llvm::Type *t = a0->getType();
        llvm::Value *d = deps.dotProduct(cg, a1, a0);  /* scalar float */
        /* k = 1 - eta^2 * (1 - d^2);  r = eta*I - (eta*d + sqrt(k))*N */
        llvm::Constant *fone =
            llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 1.0);
        llvm::Value *k = cg.b->CreateFSub(
            fone,
            cg.b->CreateFMul(
                cg.b->CreateFMul(a2, a2),
                cg.b->CreateFSub(fone, cg.b->CreateFMul(d, d))));
        llvm::Value *kNeg = cg.b->CreateFCmpOLT(
            k, llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 0.0));
        llvm::Value *sk = cg.b->getFastMathFlags().isFast()
            ? callAirFastUnary(cg, deps, "air.fast_sqrt.f32", k)
            : callFloatIntrinsic(cg, llvm::Intrinsic::sqrt, k);
        llvm::Value *sc = cg.b->CreateFAdd(cg.b->CreateFMul(a2, d), sk);
        llvm::Value *r = cg.b->CreateFSub(
            cg.b->CreateFMul(deps.broadcastTo(cg, a2, t), a0),
            cg.b->CreateFMul(deps.broadcastTo(cg, sc, t), a1));
        llvm::Value *zeroV = fpConstOf(cg, t, 0.0);
        if (t->isVectorTy()) {
            auto *vt = llvm::cast<llvm::FixedVectorType>(t);
            llvm::Value *mask = cg.b->CreateVectorSplat(
                (uint32_t)vt->getElementCount().getFixedValue(), kNeg);
            return cg.b->CreateSelect(mask, zeroV, r);
        }
        return widenIfScalarDouble(cg.b->CreateSelect(kNeg, zeroV, r),
                                   as_double);
    }
    if (strcmp(name, "faceforward") == 0) {
        if (!need(3)) return nullptr;
        llvm::Value *raw0 = arg(0);
        llvm::Value *raw1 = arg(1);
        llvm::Value *raw2 = arg(2);
        if (!raw0 || !raw1 || !raw2) return nullptr;
        const bool as_double = argIsDouble(0, raw0) || argIsDouble(1, raw1) ||
                               argIsDouble(2, raw2);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        a1 = coerceScalar(cg, raw1, MGLIR_SCALAR_FLOAT);
        a2 = coerceScalar(cg, raw2, MGLIR_SCALAR_FLOAT);
        if (!a0 || !a1 || !a2) return nullptr;
        llvm::Value *d = deps.dotProduct(cg, a2, a1);
        llvm::Value *neg = cg.b->CreateFNeg(a0);
        return widenIfScalarDouble(
            cg.b->CreateSelect(
                cg.b->CreateFCmpOLT(d, fpConstOf(cg, d->getType(), 0.0)),
                a0, neg),
            as_double);
    }
    if (strcmp(name, "cross") == 0) {
        if (!need(2)) return nullptr;
        a0 = farg(0);
        a1 = farg(1);
        if (!a0 || !a1) return nullptr;
        auto cI = [&](uint32_t v) {
            return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), v);
        };
        auto sw = [&](llvm::Value *v, uint32_t i) {
            return cg.b->CreateExtractElement(v, cI(i));
        };
        llvm::Value *x = cg.b->CreateFSub(
            cg.b->CreateFMul(sw(a0, 1), sw(a1, 2)),
            cg.b->CreateFMul(sw(a0, 2), sw(a1, 1)));
        llvm::Value *y = cg.b->CreateFSub(
            cg.b->CreateFMul(sw(a0, 2), sw(a1, 0)),
            cg.b->CreateFMul(sw(a0, 0), sw(a1, 2)));
        llvm::Value *z = cg.b->CreateFSub(
            cg.b->CreateFMul(sw(a0, 0), sw(a1, 1)),
            cg.b->CreateFMul(sw(a0, 1), sw(a1, 0)));
        llvm::Value *r = llvm::UndefValue::get(a0->getType());
        r = cg.b->CreateInsertElement(r, x, cI(0));
        r = cg.b->CreateInsertElement(r, y, cI(1));
        r = cg.b->CreateInsertElement(r, z, cI(2));
        return r;
    }
    /* asin/acos/atan/atan(y,x): no LLVM intrinsics; AIR declares
     * air.fast_* entry points.  Vectors call the scalar variant per
     * component. */
    if (strcmp(name, "asin") == 0 || strcmp(name, "acos") == 0 ||
        strcmp(name, "atan") == 0) {
        uint32_t want = (strcmp(name, "atan") == 0 &&
                         e->u.call.arg_count == 2) ? 2 : 1;
        if (!need(want)) return nullptr;
        a0 = farg(0);
        if (!a0) return nullptr;
        llvm::Value *a1v = nullptr;
        if (want == 2) {
            a1v = farg(1);
            if (!a1v) return nullptr;
        }
        const char *airfn =
            strcmp(name, "asin") == 0   ? "air.fast_asin.f32"
            : strcmp(name, "acos") == 0 ? "air.fast_acos.f32"
            : want == 2                 ? "air.fast_atan2.f32"
                                        : "air.fast_atan.f32";
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Type *retT = a0->getType();
        auto cI = [&](uint32_t v) {
            return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), v);
        };
        if (retT->isVectorTy()) {
            auto *vt = llvm::cast<llvm::FixedVectorType>(retT);
            uint32_t n = vt->getElementCount().getFixedValue();
            llvm::Value *r = llvm::UndefValue::get(retT);
            for (uint32_t i = 0; i < n; i++) {
                llvm::Value *x = cg.b->CreateExtractElement(a0, cI(i));
                if (want == 2) {
                    llvm::Value *y = cg.b->CreateExtractElement(a1v, cI(i));
                    x = deps.callAirFn(cg, airfn, f32, {x, y});
                } else {
                    x = deps.callAirFn(cg, airfn, f32, {x});
                }
                r = cg.b->CreateInsertElement(r, x, cI(i));
            }
            return r;
        }
        if (want == 2) return deps.callAirFn(cg, airfn, f32, {a0, a1v});
        return deps.callAirFn(cg, airfn, f32, {a0});
    }
    /* pack/unpack (GLSL 4.60 8.4): AIR intrinsics. */
    if (strcmp(name, "packUnorm2x16") == 0 ||
        strcmp(name, "packSnorm2x16") == 0 ||
        strcmp(name, "unpackUnorm2x16") == 0 ||
        strcmp(name, "unpackSnorm2x16") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *av = arg(0);
        if (!av) return nullptr;
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        bool pack = name[0] == 'p';
        bool unorm = strcmp(name, "packUnorm2x16") == 0 ||
                     strcmp(name, "unpackUnorm2x16") == 0;
        const char *airfn =
            pack ? (unorm ? "air.pack.unorm2x16.v2f32"
                          : "air.pack.snorm2x16.v2f32")
                 : (unorm ? "air.unpack.unorm2x16.v2f32"
                          : "air.unpack.snorm2x16.v2f32");
        if (pack) return deps.callAirFn(cg, airfn, i32, {av});
        return deps.callAirFn(cg, airfn, llvm::FixedVectorType::get(f32, 2), {av});
    }
    if (strcmp(name, "packHalf2x16") == 0 ||
        strcmp(name, "unpackHalf2x16") == 0) {
        if (!need(1)) return nullptr;
        llvm::Value *av = arg(0);
        if (!av) return nullptr;
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Type *f16 = llvm::Type::getHalfTy(*cg.ctx);
        llvm::Type *v2f16 = llvm::FixedVectorType::get(f16, 2);
        llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        if (strcmp(name, "packHalf2x16") == 0) {
            av = coerceScalar(cg, av, MGLIR_SCALAR_FLOAT);
            llvm::Value *h = deps.callAirFn(cg, "air.convert.f.v2f16.f.v2f32",
                                       v2f16, {av});
            return cg.b->CreateBitCast(h, i32);
        }
        llvm::Value *h = cg.b->CreateBitCast(av, v2f16);
        return deps.callAirFn(cg, "air.convert.f.v2f32.f.v2f16", v2f32, {h});
    }
    if (strcmp(name, "packDouble2x32") == 0 ||
        strcmp(name, "unpackDouble2x32") == 0) {
        /* GLSL 4.60 §8.4: bit-identical pack between uvec2 and double.
         * AGX has no f64 ALU — double is an i64 payload (see llvmScalar). */
        if (!need(1)) return nullptr;
        llvm::Value *av = arg(0);
        if (!av) return nullptr;
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        llvm::Type *v2i32 = llvm::FixedVectorType::get(
            llvm::Type::getInt32Ty(*cg.ctx), 2);
        if (strcmp(name, "packDouble2x32") == 0)
            return cg.b->CreateBitCast(av, i64);
        return cg.b->CreateBitCast(av, v2i32);
    }

    /* ---- integer / bitfield builtins (GLSL 4.60 §8.8 / §8.3) ---- */
    auto storeOut = [&](uint32_t argIndex, llvm::Value *val) -> bool {
        if (argIndex >= e->u.call.arg_count || !val) {
            cg.err = 1;
            cg.errmsg = "codegen: missing out-parameter for builtin";
            return false;
        }
        return deps.writeLValue(cg, e->u.call.args[argIndex], val, mod, locals);
    };
    auto asSignedIntTy = [&](llvm::Value *v) -> llvm::Value * {
        llvm::Type *t = v->getType();
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            llvm::Type *dst = llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(*cg.ctx), vt->getNumElements());
            return cg.b->CreateBitCast(v, dst);
        }
        return cg.b->CreateBitCast(v, llvm::Type::getInt32Ty(*cg.ctx));
    };

    if (strcmp(name, "bitCount") == 0) {
        if (!need(1)) return nullptr;
        a0 = arg(0);
        if (!a0) return nullptr;
        llvm::Value *c =
            cg.b->CreateIntrinsic(llvm::Intrinsic::ctpop, {a0->getType()},
                                  {a0});
        return asSignedIntTy(c);
    }
    if (strcmp(name, "bitfieldReverse") == 0) {
        if (!need(1)) return nullptr;
        a0 = arg(0);
        if (!a0) return nullptr;
        return cg.b->CreateIntrinsic(llvm::Intrinsic::bitreverse,
                                     {a0->getType()}, {a0});
    }
    if (strcmp(name, "findLSB") == 0) {
        if (!need(1)) return nullptr;
        a0 = arg(0);
        if (!a0) return nullptr;
        llvm::Type *t = a0->getType();
        llvm::Value *zero = llvm::Constant::getNullValue(t);
        llvm::Value *isZero = cg.b->CreateICmpEQ(a0, zero);
        llvm::Value *tz = cg.b->CreateIntrinsic(
            llvm::Intrinsic::cttz, {t}, {a0, cg.b->getInt1(false)});
        llvm::Value *neg1 = llvm::Constant::getAllOnesValue(
            llvm::Type::getInt32Ty(*cg.ctx));
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            neg1 = cg.b->CreateVectorSplat(vt->getNumElements(), neg1);
            llvm::Type *i32v = llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(*cg.ctx), vt->getNumElements());
            tz = cg.b->CreateBitCast(tz, i32v);
        } else {
            tz = cg.b->CreateBitCast(tz, llvm::Type::getInt32Ty(*cg.ctx));
        }
        return cg.b->CreateSelect(isZero, neg1, tz);
    }
    if (strcmp(name, "findMSB") == 0) {
        if (!need(1)) return nullptr;
        a0 = arg(0);
        if (!a0) return nullptr;
        llvm::Type *t = a0->getType();
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        MType at = deps.exprType(cg, e->u.call.args[0], mod, locals);
        bool isSigned = (at.scalar == MGLIR_SCALAR_INT);
        llvm::Value *zero = llvm::Constant::getNullValue(t);
        llvm::Value *neg1i = llvm::Constant::getAllOnesValue(i32);
        llvm::Value *c31 = llvm::ConstantInt::get(i32, 31);
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            neg1i = cg.b->CreateVectorSplat(vt->getNumElements(), neg1i);
            c31 = cg.b->CreateVectorSplat(vt->getNumElements(), c31);
        }
        llvm::Value *src = a0;
        llvm::Value *invalid = cg.b->CreateICmpEQ(a0, zero);
        if (isSigned) {
            llvm::Value *allOnes = llvm::Constant::getAllOnesValue(t);
            invalid = cg.b->CreateOr(invalid,
                                     cg.b->CreateICmpEQ(a0, allOnes));
            llvm::Value *neg = cg.b->CreateICmpSLT(
                a0, llvm::Constant::getNullValue(t));
            src = cg.b->CreateSelect(neg, cg.b->CreateNot(a0), a0);
        }
        llvm::Value *lz = cg.b->CreateIntrinsic(
            llvm::Intrinsic::ctlz, {t}, {src, cg.b->getInt1(false)});
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            lz = cg.b->CreateBitCast(
                lz, llvm::FixedVectorType::get(i32, vt->getNumElements()));
        } else {
            lz = cg.b->CreateBitCast(lz, i32);
        }
        llvm::Value *msb = cg.b->CreateSub(c31, lz);
        return cg.b->CreateSelect(invalid, neg1i, msb);
    }
    if (strcmp(name, "bitfieldExtract") == 0) {
        if (!need(3)) return nullptr;
        a0 = arg(0);
        a1 = arg(1);
        a2 = arg(2);
        if (!a0 || !a1 || !a2) return nullptr;
        a1 = coerceScalar(cg, a1, MGLIR_SCALAR_INT);
        a2 = coerceScalar(cg, a2, MGLIR_SCALAR_INT);
        llvm::Type *t = a0->getType();
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        MType at = deps.exprType(cg, e->u.call.args[0], mod, locals);
        bool isSigned = (at.scalar == MGLIR_SCALAR_INT);
        llvm::Value *off = a1;
        llvm::Value *bits = a2;
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            off = cg.b->CreateVectorSplat(vt->getNumElements(), off);
            bits = cg.b->CreateVectorSplat(vt->getNumElements(), bits);
        }
        llvm::Value *zero = llvm::Constant::getNullValue(t);
        llvm::Value *bitsZero = cg.b->CreateICmpEQ(bits, zero);
        llvm::Value *c32 = llvm::ConstantInt::get(i32, 32);
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t))
            c32 = cg.b->CreateVectorSplat(vt->getNumElements(), c32);
        if (isSigned) {
            llvm::Value *shlAmt = cg.b->CreateSub(c32, cg.b->CreateAdd(off, bits));
            llvm::Value *ashrAmt = cg.b->CreateSub(c32, bits);
            llvm::Value *tmp = cg.b->CreateShl(a0, shlAmt);
            llvm::Value *ext = cg.b->CreateAShr(tmp, ashrAmt);
            return cg.b->CreateSelect(bitsZero, zero, ext);
        }
        llvm::Value *one = llvm::ConstantInt::get(i32, 1);
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t))
            one = cg.b->CreateVectorSplat(vt->getNumElements(), one);
        llvm::Value *full = cg.b->CreateICmpEQ(bits, c32);
        llvm::Value *zeroBits = llvm::Constant::getNullValue(bits->getType());
        llvm::Value *safeBits = cg.b->CreateSelect(full, zeroBits, bits);
        llvm::Value *mask =
            cg.b->CreateSub(cg.b->CreateShl(one, safeBits), one);
        llvm::Value *allOnes = llvm::Constant::getAllOnesValue(t);
        mask = cg.b->CreateSelect(full, allOnes, mask);
        llvm::Value *shifted = cg.b->CreateLShr(a0, off);
        llvm::Value *ext = cg.b->CreateAnd(shifted, mask);
        ext = cg.b->CreateSelect(full, shifted, ext);
        return cg.b->CreateSelect(bitsZero, zero, ext);
    }
    if (strcmp(name, "bitfieldInsert") == 0) {
        if (!need(4)) return nullptr;
        a0 = arg(0);
        a1 = arg(1);
        a2 = arg(2);
        llvm::Value *a3 = arg(3);
        if (!a0 || !a1 || !a2 || !a3) return nullptr;
        a2 = coerceScalar(cg, a2, MGLIR_SCALAR_INT);
        a3 = coerceScalar(cg, a3, MGLIR_SCALAR_INT);
        llvm::Type *t = a0->getType();
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Value *off = a2;
        llvm::Value *bits = a3;
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            off = cg.b->CreateVectorSplat(vt->getNumElements(), off);
            bits = cg.b->CreateVectorSplat(vt->getNumElements(), bits);
        }
        llvm::Value *zero = llvm::Constant::getNullValue(t);
        llvm::Value *bitsZero = cg.b->CreateICmpEQ(bits, zero);
        llvm::Value *one = llvm::ConstantInt::get(i32, 1);
        llvm::Value *c32 = llvm::ConstantInt::get(i32, 32);
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            one = cg.b->CreateVectorSplat(vt->getNumElements(), one);
            c32 = cg.b->CreateVectorSplat(vt->getNumElements(), c32);
        }
        llvm::Value *full = cg.b->CreateICmpEQ(bits, c32);
        llvm::Value *zeroBits = llvm::Constant::getNullValue(bits->getType());
        llvm::Value *safeBits = cg.b->CreateSelect(full, zeroBits, bits);
        llvm::Value *mask = cg.b->CreateShl(
            cg.b->CreateSub(cg.b->CreateShl(one, safeBits), one), off);
        mask = cg.b->CreateSelect(full,
                                  llvm::Constant::getAllOnesValue(t), mask);
        llvm::Value *insert = cg.b->CreateAnd(cg.b->CreateShl(a1, off), mask);
        llvm::Value *base = cg.b->CreateAnd(a0, cg.b->CreateNot(mask));
        llvm::Value *r = cg.b->CreateOr(base, insert);
        return cg.b->CreateSelect(bitsZero, a0, r);
    }
    if (strcmp(name, "uaddCarry") == 0 || strcmp(name, "usubBorrow") == 0) {
        if (!need(3)) return nullptr;
        a0 = arg(0);
        a1 = arg(1);
        if (!a0 || !a1) return nullptr;
        bool isAdd = strcmp(name, "uaddCarry") == 0;
        llvm::Value *sum = isAdd ? cg.b->CreateAdd(a0, a1)
                                 : cg.b->CreateSub(a0, a1);
        llvm::Value *flag =
            isAdd ? cg.b->CreateICmpULT(sum, a0)
                  : cg.b->CreateICmpUGT(a1, a0);
        llvm::Value *one = llvm::ConstantInt::get(
            llvm::Type::getInt32Ty(*cg.ctx), 1);
        llvm::Value *zero = llvm::Constant::getNullValue(a0->getType());
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(a0->getType()))
            one = cg.b->CreateVectorSplat(vt->getNumElements(), one);
        llvm::Value *carry = cg.b->CreateSelect(flag, one, zero);
        if (!storeOut(2, carry)) return nullptr;
        return sum;
    }
    if (strcmp(name, "umulExtended") == 0 ||
        strcmp(name, "imulExtended") == 0) {
        if (!need(4)) return nullptr;
        a0 = arg(0);
        a1 = arg(1);
        if (!a0 || !a1) return nullptr;
        bool isSigned = strcmp(name, "imulExtended") == 0;
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        auto widenMul = [&](llvm::Value *x, llvm::Value *y) {
            llvm::Value *xx = isSigned ? cg.b->CreateSExt(x, i64)
                                       : cg.b->CreateZExt(x, i64);
            llvm::Value *yy = isSigned ? cg.b->CreateSExt(y, i64)
                                       : cg.b->CreateZExt(y, i64);
            llvm::Value *p = cg.b->CreateMul(xx, yy);
            llvm::Value *lsb = cg.b->CreateTrunc(p, i32);
            llvm::Value *msb = cg.b->CreateTrunc(
                cg.b->CreateLShr(p, llvm::ConstantInt::get(i64, 32)), i32);
            return std::pair<llvm::Value *, llvm::Value *>{msb, lsb};
        };
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(a0->getType())) {
            uint32_t n = vt->getNumElements();
            llvm::Value *msbV = llvm::UndefValue::get(a0->getType());
            llvm::Value *lsbV = llvm::UndefValue::get(a0->getType());
            for (uint32_t i = 0; i < n; i++) {
                llvm::Value *xi = cg.b->CreateExtractElement(a0, i);
                llvm::Value *yi = cg.b->CreateExtractElement(a1, i);
                auto p = widenMul(xi, yi);
                msbV = cg.b->CreateInsertElement(msbV, p.first, i);
                lsbV = cg.b->CreateInsertElement(lsbV, p.second, i);
            }
            if (!storeOut(2, msbV) || !storeOut(3, lsbV)) return nullptr;
        } else {
            auto p = widenMul(a0, a1);
            if (!storeOut(2, p.first) || !storeOut(3, p.second))
                return nullptr;
        }
        return cg.b->getInt32(0);
    }
    if (strcmp(name, "ldexp") == 0) {
        if (!need(2)) return nullptr;
        llvm::Value *raw0 = arg(0);
        a1 = arg(1);
        if (!raw0 || !a1) return nullptr;
        a1 = coerceScalar(cg, a1, MGLIR_SCALAR_INT);
        if (!raw0->getType()->isVectorTy() && isDoubleType(raw0->getType())) {
            llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
            llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
            llvm::Value *sign = cg.b->CreateAnd(
                raw0, cg.b->getInt64(0x8000000000000000ULL));
            llvm::Value *absBits = cg.b->CreateAnd(
                raw0, cg.b->getInt64(0x7FFFFFFFFFFFFFFFULL));
            llvm::Value *biasedExp = cg.b->CreateTrunc(
                cg.b->CreateAnd(cg.b->CreateLShr(raw0, 52),
                                cg.b->getInt64(0x7FFULL)),
                i32);
            llvm::Value *mantRaw = cg.b->CreateAnd(
                raw0, cg.b->getInt64(0x000FFFFFFFFFFFFFULL));
            llvm::Value *isZero = cg.b->CreateICmpEQ(absBits, cg.b->getInt64(0));
            llvm::Value *isSpecial =
                cg.b->CreateICmpEQ(biasedExp, cg.b->getInt32(0x7FF));
            llvm::Value *isSub =
                cg.b->CreateAnd(cg.b->CreateICmpEQ(biasedExp, cg.b->getInt32(0)),
                                cg.b->CreateNot(isZero));
            /* Normalize subnormal input if needed. */
            llvm::Value *lz = cg.b->CreateIntrinsic(
                llvm::Intrinsic::ctlz, {i64}, {mantRaw, cg.b->getInt1(false)});
            llvm::Value *sh = cg.b->CreateSub(lz, cg.b->getInt64(11));
            llvm::Value *subExp = cg.b->CreateSub(
                cg.b->getInt32(1), cg.b->CreateTrunc(sh, i32));
            llvm::Value *subMant = cg.b->CreateAnd(
                cg.b->CreateShl(mantRaw, sh),
                cg.b->getInt64(0x000FFFFFFFFFFFFFULL));
            llvm::Value *effExp = cg.b->CreateSelect(isSub, subExp, biasedExp);
            llvm::Value *normMant = cg.b->CreateSelect(isSub, subMant, mantRaw);
            llvm::Value *newExp = cg.b->CreateAdd(effExp, a1);
            llvm::Value *overflow =
                cg.b->CreateICmpSGE(newExp, cg.b->getInt32(0x7FF));
            llvm::Value *underflow =
                cg.b->CreateICmpSLE(newExp, cg.b->getInt32(0));
            llvm::Value *inf = cg.b->CreateOr(
                sign, cg.b->getInt64(0x7FF0000000000000ULL));
            llvm::Value *norm = cg.b->CreateOr(
                sign,
                cg.b->CreateOr(
                    cg.b->CreateShl(cg.b->CreateZExt(newExp, i64), 52),
                    normMant));
            llvm::Value *rsh = cg.b->CreateSub(cg.b->getInt32(1), newExp);
            llvm::Value *toZero =
                cg.b->CreateICmpSGE(rsh, cg.b->getInt32(54));
            llvm::Value *safeRsh = cg.b->CreateSelect(
                toZero, cg.b->getInt64(63), cg.b->CreateZExt(rsh, i64));
            llvm::Value *subOut = cg.b->CreateSelect(
                toZero, sign,
                cg.b->CreateOr(
                    sign,
                    cg.b->CreateLShr(
                        cg.b->CreateOr(cg.b->getInt64(0x0010000000000000ULL),
                                       normMant),
                        safeRsh)));
            llvm::Value *res = cg.b->CreateSelect(
                overflow, inf, cg.b->CreateSelect(underflow, subOut, norm));
            return cg.b->CreateSelect(
                cg.b->CreateOr(isZero, isSpecial), raw0, res);
        }
        const bool as_double = argIsDouble(0, raw0);
        a0 = coerceScalar(cg, raw0, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        /* Scalar llvm.exp2(sitofp(SSBO int)) has been observed to lower to
         * a dead Metal pipeline on AGX; vector exp2 is reliable.  Widen
         * scalar to <2 x float>, then extract. */
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        if (!a0->getType()->isVectorTy()) {
            llvm::Value *ef = cg.b->CreateSIToFP(a1, f32);
            llvm::Value *efv = cg.b->CreateVectorSplat(2, ef);
            llvm::Value *scalev =
                callFloatIntrinsic(cg, llvm::Intrinsic::exp2, efv);
            llvm::Value *scale = cg.b->CreateExtractElement(
                scalev, (uint64_t)0);
            return widenIfScalarDouble(cg.b->CreateFMul(a0, scale), as_double);
        }
        llvm::Value *ef = cg.b->CreateSIToFP(a1, a0->getType());
        llvm::Value *scale =
            callFloatIntrinsic(cg, llvm::Intrinsic::exp2, ef);
        return cg.b->CreateFMul(a0, scale);
    }
    if (strcmp(name, "modf") == 0) {
        /* GLSL 4.60 §8.3: fractional part = return; integer part → out i.
         * Both keep the sign of x (trunc toward zero). */
        if (!need(2)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        llvm::Value *ip =
            callFloatIntrinsic(cg, llvm::Intrinsic::trunc, a0);
        llvm::Value *fp = cg.b->CreateFSub(a0, ip);
        if (!storeOut(1, widenIfScalarDouble(ip, as_double))) return nullptr;
        return widenIfScalarDouble(fp, as_double);
    }
    if (strcmp(name, "frexp") == 0) {
        if (!need(2)) return nullptr;
        llvm::Value *raw = arg(0);
        if (!raw) return nullptr;
        if (!raw->getType()->isVectorTy() && isDoubleType(raw->getType())) {
            llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
            llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
            llvm::Value *sign = cg.b->CreateAnd(
                raw, cg.b->getInt64(0x8000000000000000ULL));
            llvm::Value *absBits = cg.b->CreateAnd(
                raw, cg.b->getInt64(0x7FFFFFFFFFFFFFFFULL));
            llvm::Value *biasedExp = cg.b->CreateTrunc(
                cg.b->CreateAnd(cg.b->CreateLShr(raw, 52),
                                cg.b->getInt64(0x7FFULL)),
                i32);
            llvm::Value *mantRaw = cg.b->CreateAnd(
                raw, cg.b->getInt64(0x000FFFFFFFFFFFFFULL));
            llvm::Value *isZero = cg.b->CreateICmpEQ(absBits, cg.b->getInt64(0));
            llvm::Value *isSpecial =
                cg.b->CreateICmpEQ(biasedExp, cg.b->getInt32(0x7FF));
            llvm::Value *isSub =
                cg.b->CreateAnd(cg.b->CreateICmpEQ(biasedExp, cg.b->getInt32(0)),
                                cg.b->CreateNot(isZero));
            llvm::Value *expNorm =
                cg.b->CreateSub(biasedExp, cg.b->getInt32(1022));
            llvm::Value *mantNorm = cg.b->CreateOr(
                cg.b->CreateAnd(raw, cg.b->getInt64(~0x7FF0000000000000ULL)),
                cg.b->getInt64(1022ULL << 52));
            llvm::Value *lz = cg.b->CreateIntrinsic(
                llvm::Intrinsic::ctlz, {i64}, {mantRaw, cg.b->getInt1(false)});
            llvm::Value *msb = cg.b->CreateSub(cg.b->getInt64(63), lz);
            llvm::Value *sh = cg.b->CreateSub(cg.b->getInt64(52), msb);
            llvm::Value *expSub = cg.b->CreateSub(
                cg.b->CreateTrunc(msb, i32), cg.b->getInt32(1073));
            llvm::Value *mantSub = cg.b->CreateOr(
                sign,
                cg.b->CreateOr(
                    cg.b->getInt64(1022ULL << 52),
                    cg.b->CreateAnd(cg.b->CreateShl(mantRaw, sh),
                                    cg.b->getInt64(0x000FFFFFFFFFFFFFULL))));
            llvm::Value *passthru = cg.b->CreateOr(isZero, isSpecial);
            llvm::Value *eOut = cg.b->CreateSelect(
                passthru, cg.b->getInt32(0),
                cg.b->CreateSelect(isSub, expSub, expNorm));
            llvm::Value *mOut = cg.b->CreateSelect(
                passthru, raw, cg.b->CreateSelect(isSub, mantSub, mantNorm));
            if (!storeOut(1, eOut)) return nullptr;
            return mOut;
        }
        const bool as_double = argIsDouble(0, raw);
        a0 = coerceScalar(cg, raw, MGLIR_SCALAR_FLOAT);
        if (!a0) return nullptr;
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        auto frexp1 = [&](llvm::Value *x) -> std::pair<llvm::Value *, llvm::Value *> {
            llvm::Value *ax =
                callFloatIntrinsic(cg, llvm::Intrinsic::fabs, x);
            llvm::Value *isZero = cg.b->CreateFCmpOEQ(
                ax, llvm::ConstantFP::get(f32, 0.0));
            llvm::Value *lg =
                callFloatIntrinsic(cg, llvm::Intrinsic::log2, ax);
            llvm::Value *fl =
                callFloatIntrinsic(cg, llvm::Intrinsic::floor, lg);
            llvm::Value *eF = cg.b->CreateFAdd(
                fl, llvm::ConstantFP::get(f32, 1.0));
            llvm::Value *eI = cg.b->CreateFPToSI(eF, i32);
            llvm::Value *scale = callFloatIntrinsic(
                cg, llvm::Intrinsic::exp2, cg.b->CreateFNeg(eF));
            llvm::Value *m = cg.b->CreateFMul(x, scale);
            m = cg.b->CreateSelect(isZero, llvm::ConstantFP::get(f32, 0.0),
                                   m);
            eI = cg.b->CreateSelect(isZero, cg.b->getInt32(0), eI);
            return {m, eI};
        };
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(a0->getType())) {
            uint32_t n = vt->getNumElements();
            llvm::Type *iv =
                llvm::FixedVectorType::get(i32, n);
            llvm::Value *mV = llvm::UndefValue::get(a0->getType());
            llvm::Value *eV = llvm::UndefValue::get(iv);
            for (uint32_t i = 0; i < n; i++) {
                llvm::Value *xi = cg.b->CreateExtractElement(a0, i);
                auto p = frexp1(xi);
                mV = cg.b->CreateInsertElement(mV, p.first, i);
                eV = cg.b->CreateInsertElement(eV, p.second, i);
            }
            if (!storeOut(1, eV)) return nullptr;
            return mV;
        }
        auto p = frexp1(a0);
        if (!storeOut(1, p.second)) return nullptr;
        return widenIfScalarDouble(p.first, as_double);
    }
    if (strcmp(name, "packUnorm4x8") == 0 ||
        strcmp(name, "packSnorm4x8") == 0) {
        if (!need(1)) return nullptr;
        a0 = farg(0);
        if (!a0) return nullptr;
        bool unorm = strcmp(name, "packUnorm4x8") == 0;
        /* Prefer AIR pack when available; fall back to manual byte pack. */
        const char *airfn =
            unorm ? "air.pack.unorm4x8.v4f32" : "air.pack.snorm4x8.v4f32";
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        /* Manual path (always correct; used when AIR name mismatches). */
        auto packLane = [&](llvm::Value *x, float scale) -> llvm::Value * {
            llvm::Value *lo = cg.b->CreateIntrinsic(
                llvm::Intrinsic::maxnum, {f32},
                {x, llvm::ConstantFP::get(f32, unorm ? 0.0 : -1.0)});
            llvm::Value *cl = cg.b->CreateIntrinsic(
                llvm::Intrinsic::minnum, {f32},
                {lo, llvm::ConstantFP::get(f32, 1.0)});
            /* CTS / GLSL pack*4x8: floor(c * range + 0.5). */
            llvm::Value *s = cg.b->CreateFMul(
                cl, llvm::ConstantFP::get(f32, scale));
            llvm::Value *biased = cg.b->CreateFAdd(
                s, llvm::ConstantFP::get(f32, 0.5));
            llvm::Value *r =
                callFloatIntrinsic(cg, llvm::Intrinsic::floor, biased);
            llvm::Value *iv = cg.b->CreateFPToSI(r, i32);
            return cg.b->CreateAnd(iv, cg.b->getInt32(0xff));
        };
        float scale = unorm ? 255.0f : 127.0f;
        llvm::Value *b0 =
            packLane(cg.b->CreateExtractElement(a0, (uint64_t)0), scale);
        llvm::Value *b1 =
            packLane(cg.b->CreateExtractElement(a0, (uint64_t)1), scale);
        llvm::Value *b2 =
            packLane(cg.b->CreateExtractElement(a0, (uint64_t)2), scale);
        llvm::Value *b3 =
            packLane(cg.b->CreateExtractElement(a0, (uint64_t)3), scale);
        llvm::Value *p = b0;
        p = cg.b->CreateOr(p, cg.b->CreateShl(b1, cg.b->getInt32(8)));
        p = cg.b->CreateOr(p, cg.b->CreateShl(b2, cg.b->getInt32(16)));
        p = cg.b->CreateOr(p, cg.b->CreateShl(b3, cg.b->getInt32(24)));
        (void)airfn;
        return p;
    }
    if (strcmp(name, "unpackUnorm4x8") == 0 ||
        strcmp(name, "unpackSnorm4x8") == 0) {
        if (!need(1)) return nullptr;
        a0 = arg(0);
        if (!a0) return nullptr;
        a0 = coerceScalar(cg, a0, MGLIR_SCALAR_UINT);
        bool unorm = strcmp(name, "unpackUnorm4x8") == 0;
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Type *v4f32 = llvm::FixedVectorType::get(f32, 4);
        auto unpackLane = [&](uint32_t shift) -> llvm::Value * {
            llvm::Value *b = cg.b->CreateAnd(
                cg.b->CreateLShr(a0, cg.b->getInt32(shift)),
                cg.b->getInt32(0xff));
            if (unorm) {
                return cg.b->CreateFDiv(
                    cg.b->CreateUIToFP(b, f32),
                    llvm::ConstantFP::get(f32, 255.0));
            }
            /* snorm: byte as signed int8 */
            llvm::Value *sb = cg.b->CreateTrunc(
                b, llvm::Type::getInt8Ty(*cg.ctx));
            llvm::Value *si = cg.b->CreateSExt(sb, i32);
            llvm::Value *f = cg.b->CreateSIToFP(si, f32);
            llvm::Value *d = cg.b->CreateFDiv(
                f, llvm::ConstantFP::get(f32, 127.0));
            return cg.b->CreateIntrinsic(
                llvm::Intrinsic::maxnum, {f32},
                {d, llvm::ConstantFP::get(f32, -1.0)});
        };
        llvm::Value *r = llvm::UndefValue::get(v4f32);
        r = cg.b->CreateInsertElement(r, unpackLane(0), (uint64_t)0);
        r = cg.b->CreateInsertElement(r, unpackLane(8), (uint64_t)1);
        r = cg.b->CreateInsertElement(r, unpackLane(16), (uint64_t)2);
        r = cg.b->CreateInsertElement(r, unpackLane(24), (uint64_t)3);
        return r;
    }
    return nullptr;
}


} /* namespace air */
} /* namespace mgl */
