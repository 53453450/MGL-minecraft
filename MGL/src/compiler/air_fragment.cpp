/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * air_fragment.cpp
 * Phase 6.1 — Fragment-stage return assembly, KHR_blend_equation_advanced,
 * logic-op emulation, post-depth coverage, and interpolateAt* builtins
 * extracted from mgl_air_backend.cpp.
 */

#include "mgl_air_backend_internal.h"
#include "mgl_glsl_ast.h"
#include "mgl_ir.h"
#include "mgl_air_codegen.h"

#include <cmath>
#include <cstring>

#include "llvm/IR/Intrinsics.h"

namespace mgl::air {

/* KHR_blend_equation_advanced: blend the premultiplied source color `src`
 * with the framebuffer value `dst` using equation `eq`
 * (mglAdvancedBlendEquationIndex), per the extension's "Advanced Blend
 * Equations" section:
 *   RGB = f(Cs',Cd')*p0 + Cs'*p1 + Cd'*p2,  A = p0 + p1 + p2
 * with p0 = As*Ad, p1 = As*(1-Ad), p2 = Ad*(1-As) and C' the colors divided
 * by their alpha (0 when alpha is 0).  Every equation has X = Y = Z = 1. */
static llvm::Value *emitAdvancedBlend(Codegen &cg, int eq, llvm::Value *src,
                                      llvm::Value *dst) {
    llvm::IRBuilder<> &b = *cg.b;
    llvm::Type *f32 = b.getFloatTy();
    auto cf = [&](float v) -> llvm::Value * {
        return llvm::ConstantFP::get(f32, v);
    };
    auto fmin = [&](llvm::Value *x, llvm::Value *y) {
        return b.CreateIntrinsic(llvm::Intrinsic::minnum, {f32}, {x, y});
    };
    auto fmax = [&](llvm::Value *x, llvm::Value *y) {
        return b.CreateIntrinsic(llvm::Intrinsic::maxnum, {f32}, {x, y});
    };
    auto sel = [&](llvm::Value *c, llvm::Value *x, llvm::Value *y) {
        return b.CreateSelect(c, x, y);
    };
    auto comp = [&](llvm::Value *v, uint64_t i) {
        return b.CreateExtractElement(v, i);
    };
    llvm::Value *as = comp(src, 3), *ad = comp(dst, 3);
    llvm::Value *cs[3], *cd[3];
    for (uint64_t i = 0; i < 3; i++) {
        cs[i] = sel(b.CreateFCmpOEQ(as, cf(0.f)), cf(0.f),
                    b.CreateFDiv(comp(src, i), as));
        cd[i] = sel(b.CreateFCmpOEQ(ad, cf(0.f)), cf(0.f),
                    b.CreateFDiv(comp(dst, i), ad));
    }

    /* Per-component equations of table X.1. */
    auto separable = [&](llvm::Value *s, llvm::Value *d) -> llvm::Value * {
        llvm::Value *one = cf(1.f), *two = cf(2.f), *half = cf(0.5f);
        auto mul = [&](llvm::Value *x, llvm::Value *y) { return b.CreateFMul(x, y); };
        auto add = [&](llvm::Value *x, llvm::Value *y) { return b.CreateFAdd(x, y); };
        auto subf = [&](llvm::Value *x, llvm::Value *y) { return b.CreateFSub(x, y); };
        /* 1 - 2*(1-s)*(1-d) */
        llvm::Value *screen2 =
            subf(one, mul(two, mul(subf(one, s), subf(one, d))));
        switch (eq) {
        case 0: /* MULTIPLY */
            return mul(s, d);
        case 1: /* SCREEN */
            return subf(add(s, d), mul(s, d));
        case 2: /* OVERLAY */
            return sel(b.CreateFCmpOLE(d, half), mul(two, mul(s, d)), screen2);
        case 3: /* DARKEN */
            return fmin(s, d);
        case 4: /* LIGHTEN */
            return fmax(s, d);
        case 5: /* COLORDODGE */
            return sel(b.CreateFCmpOLE(d, cf(0.f)), cf(0.f),
                       sel(b.CreateFCmpOLT(s, one),
                           fmin(one, b.CreateFDiv(d, subf(one, s))), one));
        case 6: /* COLORBURN */
            return sel(b.CreateFCmpOGE(d, one), one,
                       sel(b.CreateFCmpOGT(s, cf(0.f)),
                           subf(one, fmin(one, b.CreateFDiv(subf(one, d), s))),
                           cf(0.f)));
        case 7: /* HARDLIGHT */
            return sel(b.CreateFCmpOLE(s, half), mul(two, mul(s, d)), screen2);
        case 8: { /* SOFTLIGHT */
            llvm::Value *k = subf(mul(two, s), one);
            llvm::Value *low = subf(d, mul(subf(one, mul(two, s)),
                                           mul(d, subf(one, d))));
            llvm::Value *poly =
                add(mul(subf(mul(cf(16.f), d), cf(12.f)), d), cf(3.f));
            llvm::Value *darkD = add(d, mul(k, mul(d, poly)));
            llvm::Value *sq = b.CreateIntrinsic(llvm::Intrinsic::sqrt, {f32}, {d});
            llvm::Value *lightD = add(d, mul(k, subf(sq, d)));
            return sel(b.CreateFCmpOLE(s, half), low,
                       sel(b.CreateFCmpOLE(d, cf(0.25f)), darkD, lightD));
        }
        case 9: /* DIFFERENCE */
            return b.CreateIntrinsic(llvm::Intrinsic::fabs, {f32}, {subf(d, s)});
        case 10: /* EXCLUSION */
            return subf(add(s, d), mul(two, mul(s, d)));
        default:
            return s;
        }
    };

    /* Table X.2 helpers on 3-component colors. */
    auto minv3 = [&](llvm::Value *const c[3]) {
        return fmin(fmin(c[0], c[1]), c[2]);
    };
    auto maxv3 = [&](llvm::Value *const c[3]) {
        return fmax(fmax(c[0], c[1]), c[2]);
    };
    auto lumv3 = [&](llvm::Value *const c[3]) {
        return b.CreateFAdd(b.CreateFAdd(b.CreateFMul(c[0], cf(0.30f)),
                                         b.CreateFMul(c[1], cf(0.59f))),
                            b.CreateFMul(c[2], cf(0.11f)));
    };
    auto clipColor = [&](llvm::Value *c[3]) {
        llvm::Value *lum = lumv3(c);
        llvm::Value *mn = minv3(c);
        llvm::Value *mx = maxv3(c);
        for (int i = 0; i < 3; i++) {
            llvm::Value *rel = b.CreateFSub(c[i], lum);
            llvm::Value *lo = b.CreateFAdd(
                lum, b.CreateFDiv(b.CreateFMul(rel, lum), b.CreateFSub(lum, mn)));
            c[i] = sel(b.CreateFCmpOLT(mn, cf(0.f)), lo, c[i]);
        }
        /* The second clip uses the color after the first, as in the spec's
         * sequential pseudocode. */
        llvm::Value *lum2 = lumv3(c);
        (void)lum2;
        for (int i = 0; i < 3; i++) {
            llvm::Value *rel = b.CreateFSub(c[i], lum);
            llvm::Value *hi = b.CreateFAdd(
                lum, b.CreateFDiv(b.CreateFMul(rel, b.CreateFSub(cf(1.f), lum)),
                                  b.CreateFSub(mx, lum)));
            c[i] = sel(b.CreateFCmpOGT(mx, cf(1.f)), hi, c[i]);
        }
    };
    auto setLum = [&](llvm::Value *const base[3], llvm::Value *const lumc[3],
                      llvm::Value *out[3]) {
        llvm::Value *diff = b.CreateFSub(lumv3(lumc), lumv3(base));
        for (int i = 0; i < 3; i++)
            out[i] = b.CreateFAdd(base[i], diff);
        clipColor(out);
    };
    auto setLumSat = [&](llvm::Value *const base[3], llvm::Value *const satc[3],
                         llvm::Value *const lumc[3], llvm::Value *out[3]) {
        llvm::Value *minbase = minv3(base);
        llvm::Value *sbase = b.CreateFSub(maxv3(base), minbase);
        llvm::Value *ssat = b.CreateFSub(maxv3(satc), minv3(satc));
        llvm::Value *tmp[3];
        for (int i = 0; i < 3; i++) {
            llvm::Value *scaled = b.CreateFDiv(
                b.CreateFMul(b.CreateFSub(base[i], minbase), ssat), sbase);
            tmp[i] = sel(b.CreateFCmpOGT(sbase, cf(0.f)), scaled, cf(0.f));
        }
        setLum(tmp, lumc, out);
    };

    llvm::Value *f[3];
    switch (eq) {
    case 11: setLumSat(cs, cd, cd, f); break; /* HSL_HUE */
    case 12: setLumSat(cd, cs, cd, f); break; /* HSL_SATURATION */
    case 13: setLum(cs, cd, f); break;        /* HSL_COLOR */
    case 14: setLum(cd, cs, f); break;        /* HSL_LUMINOSITY */
    default:
        for (int i = 0; i < 3; i++)
            f[i] = separable(cs[i], cd[i]);
        break;
    }

    llvm::Value *p0 = b.CreateFMul(as, ad);
    llvm::Value *p1 = b.CreateFMul(as, b.CreateFSub(cf(1.f), ad));
    llvm::Value *p2 = b.CreateFMul(ad, b.CreateFSub(cf(1.f), as));
    llvm::Value *out = llvm::UndefValue::get(src->getType());
    for (uint64_t i = 0; i < 3; i++) {
        llvm::Value *v = b.CreateFAdd(
            b.CreateFAdd(b.CreateFMul(f[i], p0), b.CreateFMul(cs[i], p1)),
            b.CreateFMul(cd[i], p2));
        out = b.CreateInsertElement(out, v, i);
    }
    return b.CreateInsertElement(out, b.CreateFAdd(b.CreateFAdd(p0, p1), p2),
                                 (uint64_t)3);
}

/* Applies the variant's advanced blend equation to color output 0. */
static llvm::Value *applyAdvancedBlend(Codegen &cg, llvm::Value *ret)
{
    if (cg.advancedBlendEquation < 0 || !cg.advancedBlendDst || !ret)
        return ret;
    auto isVec4F = [](llvm::Type *t) {
        auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t);
        return vt && vt->getNumElements() == 4 &&
               vt->getElementType()->isFloatTy();
    };
    if (isVec4F(ret->getType()))
        return emitAdvancedBlend(cg, cg.advancedBlendEquation, ret,
                                 cg.advancedBlendDst);
    if (ret->getType()->isStructTy() &&
        ret->getType()->getStructNumElements() > 0 &&
        isVec4F(ret->getType()->getStructElementType(0))) {
        llvm::Value *color = cg.b->CreateExtractValue(ret, 0);
        return cg.b->CreateInsertValue(
            ret, emitAdvancedBlend(cg, cg.advancedBlendEquation, color,
                                   cg.advancedBlendDst),
            0);
    }
    return ret;
}

/* Channel widths of a logical-operation render target class (0: the target
 * has no such channel and the fragment value passes through). */
static void logicOpChannelBits(uint8_t cls, uint32_t bits[4])
{
    static const uint32_t table[][4] = {
        {0, 0, 0, 0},       /* PASSTHROUGH */
        {8, 8, 8, 8},       /* UNORM8 */
        {16, 16, 16, 16},   /* UNORM16 */
        {10, 10, 10, 2},    /* UNORM10_10_10_2 */
        {5, 6, 5, 0},       /* UNORM5_6_5 */
        {5, 5, 5, 1},       /* UNORM5_5_5_1 */
        {4, 4, 4, 4},       /* UNORM4_4_4_4 */
        {8, 8, 8, 8},       /* UINT8 */
        {16, 16, 16, 16},   /* UINT16 */
        {32, 32, 32, 32},   /* UINT32 */
        {8, 8, 8, 8},       /* SINT8 */
        {16, 16, 16, 16},   /* SINT16 */
        {32, 32, 32, 32},   /* SINT32 */
    };
    const uint8_t c = cls <= MGL_LOGIC_OP_RT_SINT32 ? cls : 0;
    for (int i = 0; i < 4; i++)
        bits[i] = table[c][i];
}

/* GL 4.6 table 17.3 on integer bit patterns (op = mode - GL_CLEAR). */
static llvm::Value *emitLogicOpBits(llvm::IRBuilder<> &b, int op,
                                    llvm::Value *s, llvm::Value *d)
{
    llvm::Value *zero = llvm::ConstantInt::get(s->getType(), 0);
    switch (op) {
    case 0x0: return zero;                                   /* CLEAR */
    case 0x1: return b.CreateAnd(s, d);                      /* AND */
    case 0x2: return b.CreateAnd(s, b.CreateNot(d));         /* AND_REVERSE */
    case 0x3: return s;                                      /* COPY */
    case 0x4: return b.CreateAnd(b.CreateNot(s), d);         /* AND_INVERTED */
    case 0x5: return d;                                      /* NOOP */
    case 0x6: return b.CreateXor(s, d);                      /* XOR */
    case 0x7: return b.CreateOr(s, d);                       /* OR */
    case 0x8: return b.CreateNot(b.CreateOr(s, d));          /* NOR */
    case 0x9: return b.CreateNot(b.CreateXor(s, d));         /* EQUIV */
    case 0xA: return b.CreateNot(d);                         /* INVERT */
    case 0xB: return b.CreateOr(s, b.CreateNot(d));          /* OR_REVERSE */
    case 0xC: return b.CreateNot(s);                         /* COPY_INVERTED */
    case 0xD: return b.CreateOr(b.CreateNot(s), d);          /* OR_INVERTED */
    case 0xE: return b.CreateNot(b.CreateAnd(s, d));         /* NAND */
    default:  return b.CreateNot(zero);                      /* SET */
    }
}

/* Applies the logical operation to one color output.  Each channel is taken
 * to the bit pattern the render target stores (unsigned normalized: the
 * nearest code; integer: the low `bits` bits), combined with the stored
 * pattern and returned in the value the target stores back exactly. */
static llvm::Value *emitLogicOp(Codegen &cg, int op, uint8_t cls,
                                llvm::Value *src, llvm::Value *dst4)
{
    llvm::IRBuilder<> &b = *cg.b;
    llvm::Type *srcTy = src->getType();
    const bool isFloat = srcTy->getScalarType()->isFloatTy();
    const bool clsInt = cls >= MGL_LOGIC_OP_RT_UINT8;
    const bool clsSigned = cls >= MGL_LOGIC_OP_RT_SINT8;
    if (cls == MGL_LOGIC_OP_RT_PASSTHROUGH || isFloat == clsInt ||
        !(srcTy->getScalarType()->isFloatTy() ||
          srcTy->getScalarType()->isIntegerTy(32)))
        return src;
    uint32_t bits[4];
    logicOpChannelBits(cls, bits);
    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(srcTy);
    const unsigned n = vt ? vt->getNumElements() : 1u;
    llvm::Type *i32 = b.getInt32Ty();
    llvm::Type *f32 = b.getFloatTy();
    llvm::Value *out = src;
    for (unsigned c = 0; c < n && c < 4; c++) {
        const uint32_t w = bits[c];
        if (w == 0)
            continue;
        llvm::Value *s = vt ? b.CreateExtractElement(src, (uint64_t)c) : src;
        llvm::Value *d = b.CreateExtractElement(dst4, (uint64_t)c);
        const uint32_t mask = w >= 32 ? 0xffffffffu : ((1u << w) - 1u);
        llvm::Value *r;
        if (isFloat) {
            llvm::Value *maxv = llvm::ConstantFP::get(f32, (double)mask);
            auto toBits = [&](llvm::Value *x) {
                /* Nearest code of the clamped value: x*max + 0.5 truncated
                 * (x*max is non-negative). */
                x = b.CreateIntrinsic(llvm::Intrinsic::maxnum, {f32},
                                      {x, llvm::ConstantFP::get(f32, 0.0)});
                x = b.CreateIntrinsic(llvm::Intrinsic::minnum, {f32},
                                      {x, llvm::ConstantFP::get(f32, 1.0)});
                x = b.CreateFAdd(b.CreateFMul(x, maxv),
                                 llvm::ConstantFP::get(f32, 0.5));
                return b.CreateFPToUI(x, i32);
            };
            llvm::Value *rb = b.CreateAnd(
                emitLogicOpBits(b, op, toBits(s), toBits(d)),
                llvm::ConstantInt::get(i32, mask));
            r = b.CreateFDiv(b.CreateUIToFP(rb, f32), maxv);
        } else {
            r = emitLogicOpBits(b, op, s, d);
            if (w < 32) {
                if (clsSigned) {
                    llvm::Value *sh = llvm::ConstantInt::get(i32, 32 - w);
                    r = b.CreateAShr(b.CreateShl(r, sh), sh);
                } else {
                    r = b.CreateAnd(r, llvm::ConstantInt::get(i32, mask));
                }
            }
        }
        out = vt ? b.CreateInsertElement(out, r, (uint64_t)c) : r;
    }
    return out;
}

/* Applies the variant's logical operation to every color output it covers. */
static llvm::Value *applyLogicOp(Codegen &cg, llvm::Value *ret)
{
    if (cg.logicOp < 0 || cg.logicOpTargets.empty() || !ret)
        return ret;
    if (!ret->getType()->isStructTy()) {
        const Codegen::LogicOpTarget &t = cg.logicOpTargets[0];
        return t.field == 0
            ? emitLogicOp(cg, cg.logicOp, t.targetClass, ret, t.dst)
            : ret;
    }
    for (const Codegen::LogicOpTarget &t : cg.logicOpTargets) {
        if (t.field >= ret->getType()->getStructNumElements())
            continue;
        llvm::Value *color = cg.b->CreateExtractValue(ret, t.field);
        ret = cg.b->CreateInsertValue(
            ret, emitLogicOp(cg, cg.logicOp, t.targetClass, color, t.dst),
            t.field);
    }
    return ret;
}

static llvm::Value *finishFragReturn(Codegen &cg, llvm::Value *ret)
{
    if (cg.emulateAlphaToCoverage && cg.a2cActive && cg.a2cNumSamples &&
        cg.a2cSampleId && cg.hasSampleMask && ret &&
        ret->getType()->isStructTy()) {
        const unsigned nFields = ret->getType()->getStructNumElements();
        int color0Field = -1;
        bool hasArrayOut = false;
        if (cg.auxSyms) {
            for (const VarSym &v : *cg.auxSyms) {
                if (v.kind == VarSym::OUTPUT && v.type.isArray()) {
                    hasArrayOut = true;
                    if (v.location == 0u && v.blendIndex == 0u) {
                        color0Field = 0;
                    }
                    break;
                }
            }
        }
        if (!hasArrayOut) {
            for (size_t i = 0; i < cg.fragOutputs.size(); i++) {
                const VarSym *out = cg.fragOutputs[i];
                if (out && out->location == 0u && out->blendIndex == 0u) {
                    color0Field = static_cast<int>(i);
                    break;
                }
            }
        }
        if (color0Field >= 0 &&
            static_cast<unsigned>(color0Field) + 1u < nFields &&
            ret->getType()->getStructElementType(nFields - 1u)->isIntegerTy(32)) {
            llvm::Value *color0 =
                cg.b->CreateExtractValue(ret, static_cast<unsigned>(color0Field));
            if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(color0->getType());
                vt && vt->getNumElements() == 4u &&
                vt->getElementType()->isFloatTy()) {
                llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
                llvm::Value *alpha = cg.b->CreateExtractElement(
                    color0, cg.b->getInt32(3));
                llvm::Value *sidF = cg.b->CreateUIToFP(cg.a2cSampleId, f32);
                llvm::Value *nsF = cg.b->CreateUIToFP(cg.a2cNumSamples, f32);
                llvm::Value *thresh = cg.b->CreateFDiv(
                    cg.b->CreateFAdd(sidF, llvm::ConstantFP::get(f32, 0.5)), nsF);
                llvm::Value *drop = cg.b->CreateAnd(
                    cg.a2cActive, cg.b->CreateFCmpOLT(alpha, thresh));
                llvm::Value *curMask =
                    cg.b->CreateExtractValue(ret, nFields - 1u);
                llvm::Value *newMask = cg.b->CreateSelect(
                    drop, cg.b->getInt32(0), curMask);
                ret = cg.b->CreateInsertValue(ret, newMask, nFields - 1u);
            }
        }
    }
    ret = applyAdvancedBlend(cg, ret);
    ret = applyLogicOp(cg, ret);
    if (!cg.emulateClipDiscard || !ret)
        return ret;
    cg.emulateClipDiscard = false;
    auto it = cg.lvalues.find("gl_ClipDistance");
    if (it == cg.lvalues.end() || !it->second)
        return ret;
    llvm::Value *clip = it->second;
    llvm::Type *arrTy = clip->getType();
    if (!arrTy->isArrayTy())
        return ret;
    const uint32_t n = (uint32_t)arrTy->getArrayNumElements();
    llvm::Value *anyNeg = cg.b->getFalse();
    llvm::Value *zero =
        llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 0.0);
    for (uint32_t i = 0; i < n; i++) {
        llvm::Value *d = cg.b->CreateExtractValue(clip, i);
        anyNeg = cg.b->CreateOr(anyNeg, cg.b->CreateFCmpOLT(d, zero));
    }
    if (cg.hasSampleMask && ret->getType()->isStructTy()) {
        const unsigned nFields = ret->getType()->getStructNumElements();
        if (nFields > 0 &&
            ret->getType()->getStructElementType(nFields - 1)->isIntegerTy(32)) {
            llvm::Value *curMask =
                cg.b->CreateExtractValue(ret, nFields - 1);
            llvm::Value *newMask = cg.b->CreateSelect(
                anyNeg, cg.b->getInt32(0), curMask);
            return cg.b->CreateInsertValue(ret, newMask, nFields - 1);
        }
    }
    /* Fallback when the FS has no sample_mask output: opaque black keeps
     * alpha for clears to (0,0,0,1); RGB still wrong if clear ≠ black. */
    if (ret->getType()->isFloatingPointTy() || ret->getType()->isVectorTy()) {
        llvm::Value *cleared = llvm::Constant::getNullValue(ret->getType());
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ret->getType())) {
            if (vt->getNumElements() >= 4 &&
                vt->getElementType()->isFloatingPointTy()) {
                cleared = cg.b->CreateInsertElement(
                    cleared,
                    llvm::ConstantFP::get(vt->getElementType(), 1.0),
                    (uint64_t)3);
            }
        }
        return cg.b->CreateSelect(anyNeg, cleared, ret);
    }
    if (ret->getType()->isStructTy() &&
        ret->getType()->getStructNumElements() > 0) {
        llvm::Type *f0 = ret->getType()->getStructElementType(0);
        llvm::Value *c0 = cg.b->CreateExtractValue(ret, 0);
        llvm::Value *cleared0 = llvm::Constant::getNullValue(f0);
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(f0)) {
            if (vt->getNumElements() >= 4 &&
                vt->getElementType()->isFloatingPointTy()) {
                cleared0 = cg.b->CreateInsertElement(
                    cleared0,
                    llvm::ConstantFP::get(vt->getElementType(), 1.0),
                    (uint64_t)3);
            }
        }
        llvm::Value *new0 = cg.b->CreateSelect(anyNeg, cleared0, c0);
        return cg.b->CreateInsertValue(ret, new0, 0);
    }
    return ret;
}

llvm::Value *defaultClipPosition(Codegen &cg) {
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    return llvm::ConstantVector::get(
        {llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 0.0),
         llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 1.0)});
}

static llvm::Value *fixClipZ(Codegen &cg, llvm::Value *pos) {
    if (!pos->getType()->isVectorTy()) return pos;
    /* GL_ZERO_TO_ONE: clip z is already in [0,w]; Metal matches. */
    if (cg.clipDepthZeroToOne) return pos;
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    auto cI = [&](uint32_t v) {
        return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), v);
    };
    llvm::Value *z = cg.b->CreateExtractElement(pos, cI(2));
    llvm::Value *w = cg.b->CreateExtractElement(pos, cI(3));
    llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
    z = cg.b->CreateFAdd(cg.b->CreateFMul(z, half),
                         cg.b->CreateFMul(w, half));
    return cg.b->CreateInsertElement(pos, z, cI(2));
}

/* Metal exposes clip distances but not GLSL's primitive-level cull
 * distances.  The draw path binds the source vertex buffer at slot 29 and
 * {primitive vertex count, byte offset, stride, active count} at slot 28.
 * For each distance, cull only when every vertex in the primitive is
 * negative. */
static llvm::Value *applyCullDistance(Codegen &cg, llvm::Value *pos)
{
    if (!cg.usesCullDistance || !cg.cullBuffer || !cg.cullParams ||
        !cg.vertexId) {
        return pos;
    }
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *params = cg.b->CreateBitCast(
        cg.cullParams, i32->getPointerTo(1));
    auto loadParam = [&](uint32_t index) {
        llvm::Value *p = cg.b->CreateGEP(i32, params, cg.b->getInt32(index));
        return cg.b->CreateAlignedLoad(i32, p, llvm::Align(4));
    };
    llvm::Value *primCount = loadParam(0);
    llvm::Value *distanceOffset = loadParam(1);
    llvm::Value *stride = loadParam(2);
    llvm::Value *distanceCount = loadParam(3);
    llvm::Value *firstVertex = loadParam(4);
    llvm::Value *explicitVertexCount = loadParam(5);
    llvm::Value *firstInstance = loadParam(10);
    llvm::Value *instanceStride = loadParam(11);
    llvm::Value *validPrim = cg.b->CreateICmpUGT(primCount, cg.b->getInt32(0));
    llvm::Value *safePrim = cg.b->CreateSelect(validPrim, primCount,
                                               cg.b->getInt32(1));
    llvm::Value *relativeVertex = cg.b->CreateSub(cg.vertexId, firstVertex);
    llvm::Value *base = cg.b->CreateAdd(
        firstVertex,
        cg.b->CreateSub(relativeVertex,
                        cg.b->CreateURem(relativeVertex, safePrim)));
    llvm::Value *hasExplicitVertices = cg.b->CreateICmpUGT(
        explicitVertexCount, cg.b->getInt32(0));
    llvm::Value *selectedVertexCount = cg.b->CreateSelect(
        hasExplicitVertices, explicitVertexCount, safePrim);
    llvm::Value *shouldCull = cg.b->getFalse();
    llvm::Value *buf = cg.b->CreateBitCast(cg.cullBuffer,
                                           f32->getPointerTo(1));
    for (uint32_t distance = 0; distance < 8; ++distance) {
        llvm::Value *activeDistance = cg.b->CreateICmpULT(
            cg.b->getInt32(distance), distanceCount);
        llvm::Value *allNegative = cg.b->getTrue();
        for (uint32_t vertex = 0; vertex < 4; ++vertex) {
            llvm::Value *activeVertex = cg.b->CreateICmpULT(
                cg.b->getInt32(vertex), selectedVertexCount);
            llvm::Value *implicitVertex = cg.b->CreateAdd(
                base, cg.b->getInt32(vertex));
            llvm::Value *explicitVertex = loadParam(6u + vertex);
            llvm::Value *other = cg.b->CreateSelect(
                hasExplicitVertices, explicitVertex, implicitVertex);
            llvm::Value *relativeInstance = cg.b->CreateSub(
                cg.instanceId ? cg.instanceId : cg.b->getInt32(0),
                firstInstance);
            llvm::Value *instanceBase = cg.b->CreateMul(
                relativeInstance, instanceStride);
            llvm::Value *byteOffset = cg.b->CreateAdd(
                cg.b->CreateMul(cg.b->CreateAdd(instanceBase, other), stride),
                cg.b->CreateAdd(distanceOffset,
                                cg.b->getInt32(distance * 4)));
            llvm::Value *floatOffset = cg.b->CreateUDiv(byteOffset,
                                                        cg.b->getInt32(4));
            llvm::Value *p = cg.b->CreateGEP(f32, buf, floatOffset);
            llvm::Value *value = cg.b->CreateAlignedLoad(f32, p,
                                                         llvm::Align(4));
            llvm::Value *negative = cg.b->CreateFCmpOLT(
                value, llvm::ConstantFP::get(f32, 0.0));
            allNegative = cg.b->CreateAnd(
                allNegative,
                cg.b->CreateSelect(activeVertex, negative, cg.b->getTrue()));
        }
        shouldCull = cg.b->CreateOr(
            shouldCull, cg.b->CreateAnd(activeDistance, allNegative));
    }
    llvm::Value *culled = llvm::ConstantVector::get({
        llvm::ConstantFP::get(f32, 2.0),
        llvm::ConstantFP::get(f32, 2.0),
        llvm::ConstantFP::get(f32, 2.0),
        llvm::ConstantFP::get(f32, 1.0)});
    return cg.b->CreateSelect(shouldCull, culled, pos);
}

/* Native post-tessellation vertex stage: primitive cull uses the patch
 * control-point gl_CullDistance values in the TCS output stream (slot 30).
 * Slot 28 already carries patch metadata for the same draw. */
static llvm::Value *applyCullDistanceFromPatchInputs(Codegen &cg,
                                                     llvm::Value *pos)
{
    if (!cg.usesPatchCullDistance || !cg.stageInPtr || !cg.indirectPtr)
        return pos;
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *patchInfo = cg.b->CreateBitCast(
        cg.indirectPtr, i32->getPointerTo(1));
    llvm::Value *verticesPerPatch = cg.b->CreateAlignedLoad(
        i32, cg.b->CreateGEP(i32, patchInfo, cg.b->getInt32(1)),
        llvm::Align(4));
    llvm::Value *patchIndex = tessPatchIndexForStageIn(cg);
    llvm::Value *shouldCull = cg.b->getFalse();
    for (uint32_t distance = 0;
         distance < MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT; ++distance) {
        llvm::Value *allNegative = cg.b->getTrue();
        for (uint32_t vertex = 0; vertex < 32u; ++vertex) {
            llvm::Value *active = cg.b->CreateICmpULT(
                cg.b->getInt32(vertex), verticesPerPatch);
            llvm::Value *recordIdx = cg.b->CreateAdd(
                cg.b->CreateMul(patchIndex, verticesPerPatch),
                cg.b->getInt32(vertex));
            llvm::Value *off = cg.b->CreateAdd(
                cg.b->CreateMul(
                    cg.b->CreateZExt(recordIdx, cg.b->getInt64Ty()),
                    cg.b->getInt64(cg.stageInStride)),
                cg.b->getInt64(MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET +
                               distance * 4u));
            llvm::Value *p = cg.b->CreateGEP(
                cg.b->getInt8Ty(), cg.stageInPtr, off);
            p = cg.b->CreateBitCast(p, f32->getPointerTo(1));
            llvm::Value *value = cg.b->CreateAlignedLoad(
                f32, p, llvm::Align(4));
            llvm::Value *negative = cg.b->CreateFCmpOLT(
                value, llvm::ConstantFP::get(f32, 0.0));
            allNegative = cg.b->CreateAnd(
                allNegative,
                cg.b->CreateSelect(active, negative, cg.b->getTrue()));
        }
        shouldCull = cg.b->CreateOr(shouldCull, allNegative);
    }
    llvm::Value *culled = llvm::ConstantVector::get({
        llvm::ConstantFP::get(f32, 2.0),
        llvm::ConstantFP::get(f32, 2.0),
        llvm::ConstantFP::get(f32, 2.0),
        llvm::ConstantFP::get(f32, 1.0)});
    return cg.b->CreateSelect(shouldCull, culled, pos);
}

static llvm::Value *emitPostDepthCompare(Codegen &cg, llvm::Value *function,
                                         llvm::Value *a, llvm::Value *b,
                                         bool floating) {
    /* function is the GL compare enum minus GL_NEVER: NEVER, LESS, EQUAL,
     * LEQUAL, GREATER, NOTEQUAL, GEQUAL, ALWAYS. */
    static const llvm::CmpInst::Predicate kFloat[6] = {
        llvm::CmpInst::FCMP_OLT, llvm::CmpInst::FCMP_OEQ,
        llvm::CmpInst::FCMP_OLE, llvm::CmpInst::FCMP_OGT,
        llvm::CmpInst::FCMP_UNE, llvm::CmpInst::FCMP_OGE};
    static const llvm::CmpInst::Predicate kUnsigned[6] = {
        llvm::CmpInst::ICMP_ULT, llvm::CmpInst::ICMP_EQ,
        llvm::CmpInst::ICMP_ULE, llvm::CmpInst::ICMP_UGT,
        llvm::CmpInst::ICMP_NE, llvm::CmpInst::ICMP_UGE};
    llvm::Value *result =
        cg.b->CreateICmpEQ(function, cg.b->getInt32(7));
    for (uint32_t i = 0; i < 6u; ++i) {
        llvm::Value *test = floating ? cg.b->CreateFCmp(kFloat[i], a, b)
                                     : cg.b->CreateICmp(kUnsigned[i], a, b);
        result = cg.b->CreateSelect(
            cg.b->CreateICmpEQ(function, cg.b->getInt32(i + 1u)), test,
            result);
    }
    return result;
}

llvm::Value *emitSamplePositionFromId(Codegen &cg, llvm::Value *sampleId,
                                      llvm::Value *numSamples);

/* ARB_post_depth_coverage under the emulated per-sample loop: the invocation
 * drawing sample plane s cannot see the depth/stencil results of the other
 * planes, so the runtime copies every plane before the loop and this repeats
 * the depth and stencil tests against that copy, one sample at a time.  The
 * depth at sample j is extrapolated from the shaded sample with the screen
 * derivatives of z.  Params (uint32 words): {samples, depth_on, stencil_on,
 * depth_func, front func/ref/mask, back func/ref/mask, gl_row_order}; a
 * sample count of 0 means no copy is bound, and the mask then keeps every
 * sample. */
llvm::Value *emitPostDepthCoverageMask(Codegen &cg,
                                              llvm::Value *shadedSample,
                                              llvm::Value *numSamples) {
    llvm::LLVMContext &ctx = *cg.ctx;
    llvm::Type *i32 = cg.b->getInt32Ty();
    llvm::Type *f32 = cg.b->getFloatTy();
    llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
    llvm::Value *words = cg.b->CreateBitCast(
        cg.postDepthParams, i32->getPointerTo(1));
    auto param = [&](uint32_t index) {
        return cg.b->CreateAlignedLoad(
            i32, cg.b->CreateGEP(i32, words, cg.b->getInt32(index)),
            llvm::Align(4));
    };
    llvm::Value *samples = param(0);
    llvm::Value *count = cg.b->CreateSelect(
        cg.b->CreateICmpULT(samples, cg.b->getInt32(32)), samples,
        cg.b->getInt32(32));
    llvm::Value *depthOn = cg.b->CreateICmpNE(param(1), cg.b->getInt32(0));
    llvm::Value *stencilOn = cg.b->CreateICmpNE(param(2), cg.b->getInt32(0));
    llvm::Value *depthFunction = param(3);
    llvm::Value *front = cg.postDepthFrontFacing;
    llvm::Value *stencilFunction = cg.b->CreateSelect(front, param(4), param(7));
    llvm::Value *stencilMask = cg.b->CreateAnd(
        cg.b->CreateSelect(front, param(6), param(9)), cg.b->getInt32(0xff));
    llvm::Value *reference = cg.b->CreateAnd(
        cg.b->CreateSelect(front, param(5), param(8)), stencilMask);

    llvm::Value *pos = cg.postDepthPosition;
    llvm::Value *xy = llvm::Constant::getNullValue(v2i32);
    xy = cg.b->CreateInsertElement(
        xy, cg.b->CreateFPToUI(
                cg.b->CreateExtractElement(pos, cg.b->getInt32(0)), i32),
        (uint64_t)0);
    xy = cg.b->CreateInsertElement(
        xy, cg.b->CreateFPToUI(
                cg.b->CreateExtractElement(pos, cg.b->getInt32(1)), i32),
        (uint64_t)1);
    llvm::Value *z = cg.b->CreateExtractElement(pos, cg.b->getInt32(2));
    llvm::Value *dzdx = callAirFn(cg, "air.dfdx.f32", f32, {z});
    llvm::Value *dzdy = callAirFn(cg, "air.dfdy.f32", f32, {z});
    /* Sample positions are in GL window space (Y up); Metal rows run the
     * same way only in a GL-row-order target. */
    llvm::Value *glRowOrder = cg.b->CreateICmpNE(param(10), cg.b->getInt32(0));
    llvm::Value *shadedPos =
        emitSamplePositionFromId(cg, shadedSample, numSamples);
    /* The 1x1 fallback bound when a test is off is read at the origin. */
    llvm::Value *zero2 = llvm::Constant::getNullValue(v2i32);
    llvm::Value *depthXY = cg.b->CreateSelect(depthOn, xy, zero2);
    llvm::Value *stencilXY = cg.b->CreateSelect(stencilOn, xy, zero2);

    llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
    llvm::BasicBlock *preheader = cg.b->GetInsertBlock();
    llvm::BasicBlock *header = llvm::BasicBlock::Create(ctx, "pdc.sample", fn);
    llvm::BasicBlock *body = llvm::BasicBlock::Create(ctx, "pdc.test", fn);
    llvm::BasicBlock *done = llvm::BasicBlock::Create(ctx, "pdc.done", fn);
    cg.b->CreateBr(header);
    cg.b->SetInsertPoint(header);
    llvm::PHINode *sample = cg.b->CreatePHI(i32, 2, "pdc.s");
    llvm::PHINode *mask = cg.b->CreatePHI(i32, 2, "pdc.mask");
    sample->addIncoming(cg.b->getInt32(0), preheader);
    mask->addIncoming(cg.b->getInt32(0), preheader);
    cg.b->CreateCondBr(cg.b->CreateICmpULT(sample, count), body, done);

    cg.b->SetInsertPoint(body);
    llvm::Value *zero = cg.b->getInt32(0);
    llvm::Value *storedDepth = cg.b->CreateExtractValue(
        callAirFn(cg, "air.read_depth_2d_array.f32",
                  llvm::StructType::get(ctx, {f32, cg.b->getInt8Ty()}),
                  {cg.postDepthTexture, cg.b->getInt32(1),
                   depthXY, cg.b->CreateSelect(depthOn, sample, zero),
                   zero, cg.b->getInt32(1)}),
        0);
    llvm::Value *storedStencil = cg.b->CreateExtractElement(
        cg.b->CreateExtractValue(
            callAirFn(cg, "air.read_texture_2d_array.u.v4i32",
                      llvm::StructType::get(
                          ctx, {llvm::FixedVectorType::get(i32, 4),
                                cg.b->getInt8Ty()}),
                      {cg.postStencilTexture, stencilXY,
                       cg.b->CreateSelect(stencilOn, sample, zero),
                       zero, cg.b->getInt32(1)}),
            0),
        (uint64_t)0);
    llvm::Value *offset = cg.b->CreateFSub(
        emitSamplePositionFromId(cg, sample, numSamples), shadedPos);
    llvm::Value *offsetX = cg.b->CreateExtractElement(offset, (uint64_t)0);
    llvm::Value *offsetY = cg.b->CreateExtractElement(offset, (uint64_t)1);
    llvm::Value *rows =
        cg.b->CreateSelect(glRowOrder, offsetY, cg.b->CreateFNeg(offsetY));
    llvm::Value *sampleZ = cg.b->CreateFAdd(
        z, cg.b->CreateFAdd(cg.b->CreateFMul(dzdx, offsetX),
                            cg.b->CreateFMul(dzdy, rows)));
    llvm::Value *zeroF = llvm::ConstantFP::get(f32, 0.0);
    llvm::Value *oneF = llvm::ConstantFP::get(f32, 1.0);
    sampleZ = cg.b->CreateSelect(cg.b->CreateFCmpOLT(sampleZ, zeroF), zeroF,
                                 sampleZ);
    sampleZ = cg.b->CreateSelect(cg.b->CreateFCmpOGT(sampleZ, oneF), oneF,
                                 sampleZ);
    llvm::Value *depthPass = cg.b->CreateOr(
        cg.b->CreateNot(depthOn),
        emitPostDepthCompare(cg, depthFunction, sampleZ, storedDepth, true));
    llvm::Value *stencilPass = cg.b->CreateOr(
        cg.b->CreateNot(stencilOn),
        emitPostDepthCompare(cg, stencilFunction, reference,
                             cg.b->CreateAnd(storedStencil, stencilMask),
                             false));
    llvm::Value *bit = cg.b->CreateShl(cg.b->getInt32(1), sample);
    llvm::Value *nextMask = cg.b->CreateOr(
        mask, cg.b->CreateSelect(cg.b->CreateAnd(depthPass, stencilPass), bit,
                                 zero));
    llvm::Value *nextSample = cg.b->CreateAdd(sample, cg.b->getInt32(1));
    cg.b->CreateBr(header);
    sample->addIncoming(nextSample, cg.b->GetInsertBlock());
    mask->addIncoming(nextMask, cg.b->GetInsertBlock());

    cg.b->SetInsertPoint(done);
    return cg.b->CreateSelect(cg.b->CreateICmpEQ(count, zero),
                              cg.b->getInt32(~0u), mask);
}

/* GL ignores gl_SampleMask when SAMPLE_BUFFERS==0; Metal still honours
 * [[sample_mask]], so force full coverage for non-MSAA targets.
 * Params float4 is {height, lower_left, ns_bits, sb_bits}; when emulating
 * MS sample planes, sb_bits may carry 0x80000000 | (forced_sid << 8) and
 * Metal only has one coverage bit — map GL bit[forced_sid] onto it. */
static llvm::Value *resolveSampleMaskOut(Codegen &cg) {
    llvm::Value *maskArr = cg.lvalues.count("gl_SampleMask")
        ? cg.lvalues["gl_SampleMask"]
        : llvm::ConstantInt::get(cg.b->getInt32Ty(), ~0u);
    llvm::Value *mask = maskArr->getType()->isArrayTy()
        ? cg.b->CreateExtractValue(maskArr, 0)
        : maskArr;
    if (!cg.fragSampleParams)
        return mask;
    llvm::Type *i32 = cg.b->getInt32Ty();
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *fptr = cg.b->CreateBitCast(
        cg.fragSampleParams,
        f32->getPointerTo(cg.fragSampleParams->getType()->getPointerAddressSpace()));
    llvm::Value *sbBits = cg.b->CreateAlignedLoad(
        f32, cg.b->CreateGEP(f32, fptr, cg.b->getInt32(3)), llvm::Align(4));
    llvm::Value *sb = cg.b->CreateBitCast(sbBits, i32);
    llvm::Value *forceMask = cg.b->CreateAnd(sb, cg.b->getInt32(0x80000000u));
    llvm::Value *force = cg.b->CreateICmpNE(forceMask, cg.b->getInt32(0));
    llvm::Value *forcedSid = cg.b->CreateAnd(
        cg.b->CreateLShr(sb, 8), cg.b->getInt32(0xff));
    llvm::Value *bit = cg.b->CreateAnd(
        cg.b->CreateLShr(mask, forcedSid), cg.b->getInt32(1));
    llvm::Value *forcedCover = cg.b->CreateSelect(
        cg.b->CreateICmpNE(bit, cg.b->getInt32(0)),
        cg.b->getInt32(~0), cg.b->getInt32(0));
    llvm::Value *sampleBuffers = cg.b->CreateAnd(sb, cg.b->getInt32(1));
    llvm::Value *nonMS =
        cg.b->CreateICmpEQ(sampleBuffers, cg.b->getInt32(0));
    llvm::Value *msMask = cg.b->CreateSelect(force, forcedCover, mask);
    return cg.b->CreateSelect(nonMS, cg.b->getInt32(~0), msMask);
}

/* Software gl_SamplePosition matching mglGetMultisamplefv tables.
 * Avoids Metal [[sample_position]], which crashes the AGX compiler. */
llvm::Value *emitSamplePositionFromId(Codegen &cg, llvm::Value *sampleId,
                                      llvm::Value *numSamples);

/* Evaluate interpolant at pixel-relative offset using fine derivatives:
 *   v + dFdx(v) * ox + dFdy(v) * oy
 * Matches GLSL interpolateAtOffset / interpolateAtSample approximation when
 * hardware sample shading is unavailable (MS textures as array planes). */
llvm::Value *emitInterpolateAtOffsetValue(Codegen &cg, llvm::Value *v,
                                                 llvm::Value *offsetXY) {
    if (!v || !offsetXY) return nullptr;
    llvm::Type *et = v->getType();
    llvm::Value *dx = nullptr;
    llvm::Value *dy = nullptr;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(et)) {
        uint32_t n = (uint32_t)vt->getNumElements();
        std::string dxn = std::string("air.dfdx.v") + std::to_string(n) + "f32";
        std::string dyn = std::string("air.dfdy.v") + std::to_string(n) + "f32";
        dx = callAirFn(cg, dxn.c_str(), et, {v});
        dy = callAirFn(cg, dyn.c_str(), et, {v});
    } else {
        dx = callAirFn(cg, "air.dfdx.f32", et, {v});
        dy = callAirFn(cg, "air.dfdy.f32", et, {v});
    }
    if (!dx || !dy) return nullptr;
    dy = applyDerivYSign(cg, dy);
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *ox = cg.b->CreateExtractElement(offsetXY, cg.b->getInt32(0));
    llvm::Value *oy = cg.b->CreateExtractElement(offsetXY, cg.b->getInt32(1));
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(et)) {
        uint32_t n = (uint32_t)vt->getNumElements();
        llvm::Value *oxv = llvm::UndefValue::get(et);
        llvm::Value *oyv = llvm::UndefValue::get(et);
        for (uint32_t i = 0; i < n; i++) {
            oxv = cg.b->CreateInsertElement(oxv, ox, i);
            oyv = cg.b->CreateInsertElement(oyv, oy, i);
        }
        ox = oxv;
        oy = oyv;
    } else if (et != f32) {
        /* Non-float scalars are not valid GENF interpolants. */
        return v;
    }
    llvm::Value *termX = cg.b->CreateFMul(dx, ox);
    llvm::Value *termY = cg.b->CreateFMul(dy, oy);
    return cg.b->CreateFAdd(v, cg.b->CreateFAdd(termX, termY));
}

llvm::Value *emitInterpolateAtBuiltin(
    Codegen &cg, const MGLExpr *e, const char *name, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals) {
    const bool isCentroid = strcmp(name, "interpolateAtCentroid") == 0;
    const bool isSample = strcmp(name, "interpolateAtSample") == 0;
    const bool isOffset = strcmp(name, "interpolateAtOffset") == 0;
    const unsigned expectArgs = isCentroid ? 1u : 2u;
    if (e->u.call.arg_count != expectArgs) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: '") + name + "' expects " +
                    std::to_string(expectArgs) + " argument(s)";
        return nullptr;
    }
    llvm::Value *v = emitExpr(cg, e->u.call.args[0], mod, locals);
    if (!v) return nullptr;
    if (isCentroid) {
        /* Pixel-center interpolant is a stable centroid approximation when
         * MSAA coverage is full-quad (CTS MSI unique=false cases). */
        return v;
    }
    llvm::Value *offset = nullptr;
    if (isOffset) {
        offset = emitExpr(cg, e->u.call.args[1], mod, locals);
        if (!offset) return nullptr;
    } else if (isSample) {
        llvm::Value *sid = emitExpr(cg, e->u.call.args[1], mod, locals);
        if (!sid) return nullptr;
        llvm::Value *ns = cg.lvalues.count("gl_NumSamples")
                              ? cg.lvalues["gl_NumSamples"]
                              : cg.b->getInt32(1);
        llvm::Value *sp = emitSamplePositionFromId(cg, sid, ns);
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
        llvm::Value *half2 = llvm::ConstantVector::get(
            {llvm::cast<llvm::Constant>(half),
             llvm::cast<llvm::Constant>(half)});
        offset = cg.b->CreateFSub(sp, half2);
    }
    return emitInterpolateAtOffsetValue(cg, v, offset);
}

/* Software gl_SamplePosition matching mglGetMultisamplefv tables.
 * Avoids Metal [[sample_position]], which crashes the AGX compiler. */
llvm::Value *emitSamplePositionFromId(Codegen &cg, llvm::Value *sampleId,
                                             llvm::Value *numSamples) {
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    auto *f2 = llvm::FixedVectorType::get(f32, 2);
    auto v2 = [&](float x, float y) -> llvm::Value * {
        return llvm::ConstantVector::get(
            {llvm::ConstantFP::get(f32, x), llvm::ConstantFP::get(f32, y)});
    };
    llvm::Value *center = v2(0.5f, 0.5f);
    llvm::Value *sid = sampleId
        ? cg.b->CreateBitCast(sampleId, cg.b->getInt32Ty())
        : cg.b->getInt32(0);
    llvm::Value *ns = numSamples ? numSamples : cg.b->getInt32(1);

    /* 2x Metal standard positions. */
    llvm::Value *p2 = cg.b->CreateSelect(
        cg.b->CreateICmpEQ(sid, cg.b->getInt32(0)),
        v2(0.25f, 0.25f), v2(0.75f, 0.75f));

    /* 4x Metal standard positions. */
    llvm::Value *p4 = v2(0.625f, 0.625f);
    p4 = cg.b->CreateSelect(cg.b->CreateICmpEQ(sid, cg.b->getInt32(2)),
                            v2(0.125f, 0.875f), p4);
    p4 = cg.b->CreateSelect(cg.b->CreateICmpEQ(sid, cg.b->getInt32(1)),
                            v2(0.875f, 0.375f), p4);
    p4 = cg.b->CreateSelect(cg.b->CreateICmpEQ(sid, cg.b->getInt32(0)),
                            v2(0.375f, 0.125f), p4);

    llvm::Value *pos = center;
    pos = cg.b->CreateSelect(cg.b->CreateICmpEQ(ns, cg.b->getInt32(4)), p4, pos);
    pos = cg.b->CreateSelect(cg.b->CreateICmpEQ(ns, cg.b->getInt32(2)), p2, pos);
    (void)f2;
    return pos;
}

/* GLSL `out float`/`out vec2`/`out vec3` (and int/uint equivalents) to an RGBA
 * color buffer: Metal's fragment return type has to match the attachment
 * (typically a 4-vector). GL writes the provided components and pads missing
 * lanes with (0, 0, 1) (4.6 §15.2.3). */
static bool fragColorNeedsVec4RT(const MType &t)
{
    return !t.isArray() && !t.isMatrix() && t.vec < 4u &&
           (t.scalar == MGLIR_SCALAR_FLOAT || t.scalar == MGLIR_SCALAR_INT ||
            t.scalar == MGLIR_SCALAR_UINT);
}

static bool fragOutUsesFp16(const MType &t, bool fp16ColorOut)
{
    return fp16ColorOut && t.scalar == MGLIR_SCALAR_FLOAT &&
           !t.isArray() && !t.isMatrix() && t.vec <= 4u;
}

MType fragColorRTType(const MType &t)
{
    if (!fragColorNeedsVec4RT(t)) {
        return t;
    }
    MType r = t;
    r.vec = 4;
    return r;
}

llvm::Type *fragColorRTLLVMType(const MType &t, llvm::LLVMContext &ctx,
                                bool fp16ColorOut)
{
    if (fragOutUsesFp16(t, fp16ColorOut)) {
        return llvm::FixedVectorType::get(llvm::Type::getHalfTy(ctx), 4);
    }
    return llvmType(fragColorRTType(t), ctx);
}

std::string fragColorRTMSLName(const MType &t, bool fp16ColorOut)
{
    if (fragOutUsesFp16(t, fp16ColorOut)) {
        return "half4";
    }
    return mslTypeName(fragColorRTType(t));
}

static llvm::Value *packFragColorToVec4(Codegen &cg, llvm::Value *v,
                                        const MType &t)
{
    const bool toFp16 = fragOutUsesFp16(t, cg.fp16ColorOut);
    if (!v || (!fragColorNeedsVec4RT(t) && !toFp16)) {
        return v;
    }
    llvm::Type *v4h = toFp16
        ? llvm::FixedVectorType::get(llvm::Type::getHalfTy(*cg.ctx), 4)
        : nullptr;
    if (toFp16 && v->getType() == v4h) {
        return v;
    }
    llvm::Type *el = llvmScalar(t.scalar, *cg.ctx);
    llvm::Type *v4 = llvm::FixedVectorType::get(el, 4);
    if (v->getType() == v4) {
        return toFp16 ? cg.b->CreateFPTrunc(v, v4h) : v;
    }
    llvm::Value *z =
        t.scalar == MGLIR_SCALAR_FLOAT
            ? (llvm::Value *)llvm::ConstantFP::get(el, 0.0)
            : (llvm::Value *)llvm::ConstantInt::get(el, 0);
    llvm::Value *one =
        t.scalar == MGLIR_SCALAR_FLOAT
            ? (llvm::Value *)llvm::ConstantFP::get(el, 1.0)
            : (llvm::Value *)llvm::ConstantInt::get(el, 1);
    llvm::Value *r = llvm::UndefValue::get(v4);
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(v->getType())) {
        const uint32_t n = (uint32_t)vt->getNumElements();
        for (uint32_t i = 0; i < 4u; i++) {
            llvm::Value *lane = (i < n)
                ? cg.b->CreateExtractElement(v, cg.b->getInt32(i))
                : (i < 3u ? z : one);
            r = cg.b->CreateInsertElement(r, lane, cg.b->getInt32(i));
        }
        return toFp16 ? cg.b->CreateFPTrunc(r, v4h) : r;
    }
    r = cg.b->CreateInsertElement(r, v, cg.b->getInt32(0));
    r = cg.b->CreateInsertElement(r, z, cg.b->getInt32(1));
    r = cg.b->CreateInsertElement(r, z, cg.b->getInt32(2));
    r = cg.b->CreateInsertElement(r, one, cg.b->getInt32(3));
    return toFp16 ? cg.b->CreateFPTrunc(r, v4h) : r;
}

llvm::Value *assembleReturn(Codegen &cg) {
    if (cg.isVS) {
        if (cg.retTy->isStructTy()) {
            llvm::Value *ret = llvm::UndefValue::get(cg.retTy);
            llvm::Value *pos = cg.lvalues.count("gl_Position")
                                   ? cg.lvalues["gl_Position"]
                                   : defaultClipPosition(cg);
            pos = fixClipZ(cg, pos);
            if (cg.usesPatchCullDistance)
                pos = applyCullDistanceFromPatchInputs(cg, pos);
            else
                pos = applyCullDistance(cg, pos);
            ret = cg.b->CreateInsertValue(ret, pos, 0);
            uint32_t ri = 1;
            if (cg.pointSize) {
                llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
                llvm::Value *shaderPS = cg.lvalues.count("gl_PointSize")
                    ? cg.lvalues["gl_PointSize"]
                    : llvm::ConstantFP::get(f32, 1.0);
                llvm::Value *psVal = shaderPS;
                if (cg.pointSizeParams) {
                    llvm::Value *p = cg.b->CreateBitCast(
                        cg.pointSizeParams, f32->getPointerTo(2));
                    llvm::Value *statePS = cg.b->CreateAlignedLoad(
                        f32, p, llvm::Align(4));
                    llvm::Value *enF = cg.b->CreateAlignedLoad(
                        f32, cg.b->CreateGEP(f32, p, cg.b->getInt32(1)),
                        llvm::Align(4));
                    llvm::Value *useProg = cg.b->CreateFCmpONE(
                        enF, llvm::ConstantFP::get(f32, 0.0));
                    psVal = cg.b->CreateSelect(useProg, shaderPS, statePS);
                }
                ret = cg.b->CreateInsertValue(ret, psVal, ri++);
            }
            if (cg.usesClipDistance) {
                llvm::Value *clip = cg.lvalues.count("gl_ClipDistance")
                    ? cg.lvalues["gl_ClipDistance"]
                    : defaultClipDistances(cg);
                /* Varying mirrors only — no air.clip_distance (AGX drops
                 * whole lines when any endpoint is negative). */
                for (uint32_t i = 0; i < MGL_MAX_CLIP_DISTANCES; i++) {
                    ret = cg.b->CreateInsertValue(
                        ret, cg.b->CreateExtractValue(clip, i), ri++);
                }
            }
            if (cg.cullDistancePassthroughCount > 0) {
                /* Prefer the exact per-vertex capture buffer (slot 29) when
                 * present: the same values drive primitive cull emulation.
                 * Falling back to the SSA gl_CullDistance array covers draws
                 * that skip the capture pre-pass. */
                llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
                if (cg.usesCullDistance && cg.cullBuffer && cg.cullParams &&
                    cg.vertexId) {
                    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
                    llvm::Value *params = cg.b->CreateBitCast(
                        cg.cullParams, i32->getPointerTo(1));
                    auto loadParam = [&](uint32_t index) {
                        return cg.b->CreateAlignedLoad(
                            i32,
                            cg.b->CreateGEP(i32, params, cg.b->getInt32(index)),
                            llvm::Align(4));
                    };
                    llvm::Value *distanceOffset = loadParam(1);
                    llvm::Value *stride = loadParam(2);
                    llvm::Value *firstInstance = loadParam(10);
                    llvm::Value *instanceStride = loadParam(11);
                    llvm::Value *relativeInstance = cg.b->CreateSub(
                        cg.instanceId ? cg.instanceId : cg.b->getInt32(0),
                        firstInstance);
                    llvm::Value *instanceBase = cg.b->CreateMul(
                        relativeInstance, instanceStride);
                    llvm::Value *buf = cg.b->CreateBitCast(
                        cg.cullBuffer, f32->getPointerTo(1));
                    for (uint32_t i = 0; i < cg.cullDistancePassthroughCount;
                         i++) {
                        llvm::Value *byteOffset = cg.b->CreateAdd(
                            cg.b->CreateMul(
                                cg.b->CreateAdd(instanceBase, cg.vertexId),
                                stride),
                            cg.b->CreateAdd(distanceOffset,
                                            cg.b->getInt32(i * 4u)));
                        llvm::Value *floatOffset = cg.b->CreateUDiv(
                            byteOffset, cg.b->getInt32(4));
                        llvm::Value *value = cg.b->CreateAlignedLoad(
                            f32, cg.b->CreateGEP(f32, buf, floatOffset),
                            llvm::Align(4));
                        ret = cg.b->CreateInsertValue(ret, value, ri++);
                    }
                } else {
                    llvm::Value *cull = cg.lvalues.count("gl_CullDistance")
                        ? cg.lvalues["gl_CullDistance"]
                        : defaultCullDistances(cg);
                    for (uint32_t i = 0; i < cg.cullDistancePassthroughCount;
                         i++) {
                        ret = cg.b->CreateInsertValue(
                            ret, cg.b->CreateExtractValue(cull, i), ri++);
                    }
                }
            }
            if (cg.layerViewport) {
                /* GLSL 4.60 §7.1.4 / GL 4.6 §13.8.1: unwritten gl_Layer
                 * and gl_ViewportIndex stay 0 independently. VS writing
                 * gl_Layer is an ARB_shader_viewport_layer_array-like
                 * extension; the two builtins must not alias. */
                llvm::Value *layer = cg.lvalues.count("gl_Layer")
                    ? cg.lvalues["gl_Layer"] : cg.b->getInt32(0);
                llvm::Value *viewportIndex = cg.lvalues.count("gl_ViewportIndex")
                    ? cg.lvalues["gl_ViewportIndex"] : cg.b->getInt32(0);
                ret = cg.b->CreateInsertValue(ret, layer, ri++);
                ret = cg.b->CreateInsertValue(ret, viewportIndex, ri++);
            }
            for (uint32_t i = 0; i < cg.varyings.size(); i++) {
                VarSym *var = cg.varyings[i];
                const std::string vkey = mgl::air::lvalueStorageKey(*var);
                if (var->type.isArray() && cg.arrayMem.count(vkey)) {
                    uint32_t n = (uint32_t)var->type.arr;
                    llvm::Value *slot = cg.arrayMem[vkey];
                    for (uint32_t k = 0; k < n; k++) {
                        llvm::Value *ep = arrayMemGEP(
                            cg, vkey, slot, cg.b->getInt32(k));
                        llvm::Type *arrTy = cg.arrayMemTypes[vkey];
                        auto *aty = llvm::cast<llvm::ArrayType>(arrTy);
                        llvm::Value *el = cg.b->CreateAlignedLoad(
                            aty->getElementType(), ep, llvm::Align(4));
                        MType elTy = var->type;
                        elTy.arr = 0;
                        if (uintUsesSplitFloatCarrier(elTy, cg.has_gs)) {
                            llvm::Value *lo = nullptr, *hi = nullptr;
                            encodeUintSplitFloatCarrier(cg, el, &lo, &hi);
                            ret = cg.b->CreateInsertValue(ret, lo, ri++);
                            ret = cg.b->CreateInsertValue(ret, hi, ri++);
                        } else if (varyingUsesFloatCarrier(var->type,
                                                           cg.has_gs)) {
                            el = encodeFloatCarrier(cg, el, var->type.scalar);
                            ret = cg.b->CreateInsertValue(ret, el, ri++);
                        } else {
                            ret = cg.b->CreateInsertValue(ret, el, ri++);
                        }
                    }
                    continue;
                }
                llvm::Value *base = cg.lvalues.count(vkey)
                    ? cg.lvalues[vkey]
                    : llvm::UndefValue::get(
                          isStructVarying(*var)
                              ? llvmTypeFromIR(var->irType, *cg.ctx)
                              : llvmType(var->type, *cg.ctx));
                if (isStructVarying(*var)) {
                    for (const VaryingStructLeaf &leaf :
                         varyingStructLeaves(*var)) {
                        llvm::Value *lv =
                            cg.b->CreateExtractValue(base, leaf.indices);
                        if (uintUsesSplitFloatCarrier(leaf.type, cg.has_gs)) {
                            llvm::Value *lo = nullptr, *hi = nullptr;
                            encodeUintSplitFloatCarrier(cg, lv, &lo, &hi);
                            ret = cg.b->CreateInsertValue(ret, lo, ri++);
                            ret = cg.b->CreateInsertValue(ret, hi, ri++);
                        } else if (varyingUsesFloatCarrier(leaf.type,
                                                           cg.has_gs)) {
                            lv = encodeFloatCarrier(cg, lv, leaf.type.scalar);
                            ret = cg.b->CreateInsertValue(ret, lv, ri++);
                        } else {
                            ret = cg.b->CreateInsertValue(ret, lv, ri++);
                        }
                    }
                } else if (isMatrixArray(var->type)) {
                    /* Element-major columns: one return field per column,
                     * matching retElems (see varyingExpansion). */
                    MType colTy = matrixColumnType(var->type);
                    for (uint32_t element = 0;
                         element < (uint32_t)var->type.arr; element++) {
                        llvm::Value *mat = base;
                        if (base->getType()->isArrayTy())
                            mat = cg.b->CreateExtractValue(base, element);
                        for (uint32_t c = 0; c < var->type.cols; c++) {
                            llvm::Value *col = mat;
                            if (mat->getType()->isArrayTy())
                                col = cg.b->CreateExtractValue(mat, c);
                            if (varyingUsesFloatCarrier(colTy, cg.has_gs))
                                col = encodeFloatCarrier(cg, col, colTy.scalar);
                            ret = cg.b->CreateInsertValue(ret, col, ri++);
                        }
                    }
                } else if (var->type.isArray()) {
                    /* Flattened: one return field per element. */
                    uint32_t n = (uint32_t)var->type.arr;
                    for (uint32_t k = 0; k < n; k++) {
                        llvm::Value *el = base;
                        if (base->getType()->isArrayTy()) {
                            el = cg.b->CreateExtractValue(base, k);
                        }
                        MType elTy = var->type;
                        elTy.arr = 0;
                        if (uintUsesSplitFloatCarrier(elTy, cg.has_gs)) {
                            llvm::Value *lo = nullptr, *hi = nullptr;
                            encodeUintSplitFloatCarrier(cg, el, &lo, &hi);
                            ret = cg.b->CreateInsertValue(ret, lo, ri++);
                            ret = cg.b->CreateInsertValue(ret, hi, ri++);
                        } else if (varyingUsesFloatCarrier(var->type, cg.has_gs)) {
                            el = encodeFloatCarrier(cg, el, var->type.scalar);
                            ret = cg.b->CreateInsertValue(ret, el, ri++);
                        } else {
                            ret = cg.b->CreateInsertValue(ret, el, ri++);
                        }
                    }
                } else if (var->type.isMatrix()) {
                    MType colTy = matrixColumnType(var->type);
                    for (uint32_t c = 0; c < var->type.cols; c++) {
                        llvm::Value *col = base;
                        if (base->getType()->isArrayTy())
                            col = cg.b->CreateExtractValue(base, c);
                        if (varyingUsesFloatCarrier(colTy, cg.has_gs))
                            col = encodeFloatCarrier(cg, col, colTy.scalar);
                        ret = cg.b->CreateInsertValue(ret, col, ri++);
                    }
                } else {
                    if (uintUsesSplitFloatCarrier(var->type, cg.has_gs)) {
                        llvm::Value *lo = nullptr, *hi = nullptr;
                        encodeUintSplitFloatCarrier(cg, base, &lo, &hi);
                        ret = cg.b->CreateInsertValue(ret, lo, ri++);
                        ret = cg.b->CreateInsertValue(ret, hi, ri++);
                    } else {
                        if (varyingUsesFloatCarrier(var->type, cg.has_gs)) {
                            base = encodeFloatCarrier(cg, base, var->type.scalar);
                        }
                        ret = cg.b->CreateInsertValue(ret, base, ri++);
                    }
                }
            }
            return ret;
        }
        llvm::Value *pos = cg.lvalues.count("gl_Position")
                               ? cg.lvalues["gl_Position"]
                               : defaultClipPosition(cg);
        pos = fixClipZ(cg, pos);
        if (cg.usesPatchCullDistance)
            pos = applyCullDistanceFromPatchInputs(cg, pos);
        else
            pos = applyCullDistance(cg, pos);
        return pos;
    }
    VarSym *arrayOut = nullptr;
    for (VarSym &v : *cg.auxSyms) {
        if (v.kind == VarSym::OUTPUT && v.type.isArray()) {
            arrayOut = &v;
            break;
        }
    }
    if (arrayOut) {
        llvm::Value *color = nullptr;
        auto op = cg.outPtrs.find(arrayOut->name);
        if (op != cg.outPtrs.end()) {
            color = cg.b->CreateAlignedLoad(
                llvmType(arrayOut->type, *cg.ctx), op->second,
                llvm::Align(4));
        } else if (cg.lvalues.count(arrayOut->name)) {
            color = cg.lvalues[arrayOut->name];
        } else {
            color = llvm::UndefValue::get(
                llvmType(arrayOut->type, *cg.ctx));
        }
        /* Fragment output arrays: extract each element (widened to vec4 when
         * narrower) into the struct return. */
        MType elTy = arrayOut->type;
        elTy.arr = 0;
        llvm::Value *ret = llvm::UndefValue::get(cg.retTy);
        for (uint32_t i = 0; i < (uint32_t)arrayOut->type.arr; i++) {
            llvm::Value *elem = packFragColorToVec4(
                cg, cg.b->CreateExtractValue(color, i), elTy);
            ret = cg.b->CreateInsertValue(ret, elem, i);
        }
        if (cg.hasFragDepth) {
            llvm::Value *depth = cg.lvalues.count("gl_FragDepth")
                ? cg.lvalues["gl_FragDepth"]
                : (cg.fragPos
                       ? cg.b->CreateExtractElement(
                             cg.fragPos, cg.b->getInt32(2))
                       : llvm::ConstantFP::get(
                             llvm::Type::getFloatTy(*cg.ctx), 1.0));
            ret = cg.b->CreateInsertValue(ret, depth, arrayOut->type.arr);
        }
        if (cg.hasSampleMask) {
            uint32_t field = (uint32_t)arrayOut->type.arr +
                             (cg.hasFragDepth ? 1u : 0u);
            ret = cg.b->CreateInsertValue(ret, resolveSampleMaskOut(cg), field);
        }
        return finishFragReturn(cg, ret);
    }
    if (cg.fragOutputs.size() > 1u || cg.hasFragDepth || cg.hasSampleMask) {
        llvm::Value *ret = llvm::UndefValue::get(cg.retTy);
        uint32_t field = 0u;
        for (VarSym *out : cg.fragOutputs) {
            llvm::Value *color = cg.lvalues.count(out->name)
                ? cg.lvalues[out->name]
                : llvm::UndefValue::get(llvmType(out->type, *cg.ctx));
            color = packFragColorToVec4(cg, color, out->type);
            ret = cg.b->CreateInsertValue(ret, color, field++);
        }
        if (cg.fragOutputs.empty()) field = 1u;
        if (cg.hasFragDepth) {
            llvm::Value *depth = cg.lvalues.count("gl_FragDepth")
                ? cg.lvalues["gl_FragDepth"]
                : (cg.fragPos
                       ? cg.b->CreateExtractElement(
                             cg.fragPos, cg.b->getInt32(2))
                       : llvm::ConstantFP::get(
                             llvm::Type::getFloatTy(*cg.ctx), 1.0));
            ret = cg.b->CreateInsertValue(ret, depth, field++);
        }
        if (cg.hasSampleMask) {
            ret = cg.b->CreateInsertValue(ret, resolveSampleMaskOut(cg), field);
        }
        return finishFragReturn(cg, ret);
    }
    VarSym *out = cg.fragOutputs.empty() ? nullptr : cg.fragOutputs[0];
    if (cg.hasSampleMask) {
        llvm::Value *ret = llvm::UndefValue::get(cg.retTy);
        llvm::Value *color = (out && cg.lvalues.count(out->name))
            ? cg.lvalues[out->name]
            : llvm::UndefValue::get(out
                  ? llvmType(fragColorRTType(out->type), *cg.ctx)
                  : (cg.retElems.empty()
                         ? llvm::FixedVectorType::get(
                               llvm::Type::getFloatTy(*cg.ctx), 4)
                         : cg.retElems[0]));
        if (out) {
            color = packFragColorToVec4(cg, color, out->type);
        }
        /* Single color + sample_mask: promote to struct return. */
        if (cg.retTy->isStructTy()) {
            ret = cg.b->CreateInsertValue(ret, color, 0);
            ret = cg.b->CreateInsertValue(ret, resolveSampleMaskOut(cg), 1);
            return finishFragReturn(cg, ret);
        }
    }
    if (out && cg.lvalues.count(out->name)) {
        return finishFragReturn(
            cg, packFragColorToVec4(cg, cg.lvalues[out->name], out->type));
    }
    return finishFragReturn(cg, llvm::UndefValue::get(cg.retTy));
}

} /* namespace mgl::air */
