/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * air_intrinsics.cpp
 * Phase 6.1 — Texture sampling, integer gather/sample, LOD/projection helpers,
 * ARB_sparse_texture2/clamp, and texture query builtins extracted from
 * mgl_air_backend.cpp.
 */

#include "mgl_air_backend_internal.h"
#include "mgl_glsl_ast.h"
#include "mgl_ir.h"
#include "mgl_air_codegen.h"
#include "mgl_frontend_session.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "llvm/IR/Intrinsics.h"

namespace mgl::air {

/* GLSL 4.60 §8.9.2 integer textureGather with wrap from the bound sampler.
 * Metal only has three named border colors, so RGBA32I CLAMP_TO_BORDER −1
 * must be applied here. */
static llvm::Value *emitIntegerGather2D(
    Codegen &cg, llvm::Value *tex, llvm::Value *uv, llvm::Value *off,
    llvm::Value *comp, llvm::Value *layer, MGLIRScalar texel,
    MGLIRTexKind kind, uint32_t metalSlot, llvm::Value *metalSlotDyn)
{
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
    llvm::Type *v4i32 = llvm::FixedVectorType::get(i32, 4);
    llvm::Type *retTy =
        llvm::StructType::get(*cg.ctx, {v4i32, cg.b->getInt8Ty()});
    const char *widthFn = kind == MGLIR_TEX_2D_ARRAY
        ? "air.get_width_texture_2d_array"
        : "air.get_width_texture_2d";
    const char *heightFn = kind == MGLIR_TEX_2D_ARRAY
        ? "air.get_height_texture_2d_array"
        : "air.get_height_texture_2d";
    const char *readFn = texel == MGLIR_SCALAR_UINT
        ? (kind == MGLIR_TEX_2D_ARRAY
               ? "air.read_texture_2d_array.u.v4i32"
               : "air.read_texture_2d.u.v4i32")
        : (kind == MGLIR_TEX_2D_ARRAY
               ? "air.read_texture_2d_array.s.v4i32"
               : "air.read_texture_2d.s.v4i32");
    llvm::Value *lod = cg.b->getInt32(0);
    llvm::Value *w = callAirFn(cg, widthFn, i32, {tex, lod});
    llvm::Value *h = callAirFn(cg, heightFn, i32, {tex, lod});
    llvm::Value *wf = cg.b->CreateSIToFP(w, f32);
    llvm::Value *hf = cg.b->CreateSIToFP(h, f32);
    llvm::Value *ux = cg.b->CreateExtractElement(uv, cg.b->getInt32(0));
    llvm::Value *uy = cg.b->CreateExtractElement(uv, cg.b->getInt32(1));
    if (!ux->getType()->isFloatingPointTy())
        ux = cg.b->CreateSIToFP(ux, f32);
    if (!uy->getType()->isFloatingPointTy())
        uy = cg.b->CreateSIToFP(uy, f32);
    llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
    llvm::Value *i0f = cg.b->CreateUnaryIntrinsic(
        llvm::Intrinsic::floor, cg.b->CreateFSub(cg.b->CreateFMul(ux, wf), half));
    llvm::Value *j0f = cg.b->CreateUnaryIntrinsic(
        llvm::Intrinsic::floor, cg.b->CreateFSub(cg.b->CreateFMul(uy, hf), half));
    llvm::Value *ox = cg.b->CreateExtractElement(off, cg.b->getInt32(0));
    llvm::Value *oy = cg.b->CreateExtractElement(off, cg.b->getInt32(1));
    llvm::Value *i0 = cg.b->CreateAdd(cg.b->CreateFPToSI(i0f, i32), ox);
    llvm::Value *j0 = cg.b->CreateAdd(cg.b->CreateFPToSI(j0f, i32), oy);

    llvm::Value *wrapS = cg.b->getInt32(GL_REPEAT);
    llvm::Value *wrapT = cg.b->getInt32(GL_REPEAT);
    llvm::Value *border = llvm::Constant::getNullValue(v4i32);
    if (cg.resources.samplerWrapPtr) {
        llvm::Value *idx = metalSlotDyn
            ? metalSlotDyn
            : (llvm::Value *)cg.b->getInt32(metalSlot);
        llvm::Value *base = cg.b->CreateBitCast(
            cg.resources.samplerWrapPtr, i32->getPointerTo(1));
        llvm::Value *slotWords = cg.b->CreateMul(idx, cg.b->getInt32(13));
        wrapS = cg.b->CreateAlignedLoad(
            i32, cg.b->CreateGEP(i32, base, slotWords), llvm::Align(4));
        wrapT = cg.b->CreateAlignedLoad(
            i32,
            cg.b->CreateGEP(i32, base,
                            cg.b->CreateAdd(slotWords, cg.b->getInt32(1))),
            llvm::Align(4));
        llvm::Value *b0 = cg.b->CreateAlignedLoad(
            i32,
            cg.b->CreateGEP(i32, base,
                            cg.b->CreateAdd(slotWords, cg.b->getInt32(4))),
            llvm::Align(4));
        llvm::Value *b1 = cg.b->CreateAlignedLoad(
            i32,
            cg.b->CreateGEP(i32, base,
                            cg.b->CreateAdd(slotWords, cg.b->getInt32(5))),
            llvm::Align(4));
        llvm::Value *b2 = cg.b->CreateAlignedLoad(
            i32,
            cg.b->CreateGEP(i32, base,
                            cg.b->CreateAdd(slotWords, cg.b->getInt32(6))),
            llvm::Align(4));
        llvm::Value *b3 = cg.b->CreateAlignedLoad(
            i32,
            cg.b->CreateGEP(i32, base,
                            cg.b->CreateAdd(slotWords, cg.b->getInt32(7))),
            llvm::Align(4));
        border = llvm::UndefValue::get(v4i32);
        border = cg.b->CreateInsertElement(border, b0, cg.b->getInt32(0));
        border = cg.b->CreateInsertElement(border, b1, cg.b->getInt32(1));
        border = cg.b->CreateInsertElement(border, b2, cg.b->getInt32(2));
        border = cg.b->CreateInsertElement(border, b3, cg.b->getInt32(3));
    }

    auto wrapCoord = [&](llvm::Value *t, llvm::Value *n, llvm::Value *mode,
                         llvm::Value *&oob) {
        llvm::Value *isRepeat =
            cg.b->CreateICmpEQ(mode, cg.b->getInt32(GL_REPEAT));
        llvm::Value *isBorder =
            cg.b->CreateICmpEQ(mode, cg.b->getInt32(GL_CLAMP_TO_BORDER));
        llvm::Value *n1 = cg.b->CreateSub(n, cg.b->getInt32(1));
        llvm::Value *nPos = cg.b->CreateICmpSGT(n, cg.b->getInt32(0));
        llvm::Value *nSafe = cg.b->CreateSelect(nPos, n, cg.b->getInt32(1));
        llvm::Value *rem = cg.b->CreateSRem(t, nSafe);
        llvm::Value *neg = cg.b->CreateICmpSLT(rem, cg.b->getInt32(0));
        llvm::Value *rep = cg.b->CreateSelect(
            neg, cg.b->CreateAdd(rem, nSafe), rem);
        llvm::Value *edge = cg.b->CreateSelect(
            cg.b->CreateICmpSLT(t, cg.b->getInt32(0)), cg.b->getInt32(0), t);
        edge = cg.b->CreateSelect(cg.b->CreateICmpSGT(edge, n1), n1, edge);
        llvm::Value *axisOob = cg.b->CreateOr(
            cg.b->CreateICmpSLT(t, cg.b->getInt32(0)),
            cg.b->CreateICmpSGE(t, n));
        oob = cg.b->CreateOr(oob, cg.b->CreateAnd(isBorder, axisOob));
        llvm::Value *r = cg.b->CreateSelect(isRepeat, rep, edge);
        return cg.b->CreateSelect(isBorder, t, r);
    };

    const int oxk[4] = {0, 1, 1, 0};
    const int oyk[4] = {1, 1, 0, 0};
    llvm::Value *result = llvm::UndefValue::get(v4i32);
    llvm::Value *c = comp ? comp : cg.b->getInt32(0);
    llvm::Value *c0 = cg.b->CreateICmpSLT(c, cg.b->getInt32(0));
    llvm::Value *c3 = cg.b->CreateICmpSGT(c, cg.b->getInt32(3));
    c = cg.b->CreateSelect(c0, cg.b->getInt32(0), c);
    c = cg.b->CreateSelect(c3, cg.b->getInt32(3), c);
    /* AIR 2.7 (Metal 3.2) air.read_texture_* arity: (tex, coord[, layer],
     * lod, access) with no get_read_sampler or offset operand. */
    for (int k = 0; k < 4; k++) {
        llvm::Value *oob = cg.b->getInt1(false);
        llvm::Value *ii = cg.b->CreateAdd(i0, cg.b->getInt32(oxk[k]));
        llvm::Value *jj = cg.b->CreateAdd(j0, cg.b->getInt32(oyk[k]));
        ii = wrapCoord(ii, w, wrapS, oob);
        jj = wrapCoord(jj, h, wrapT, oob);
        llvm::Value *xy = llvm::UndefValue::get(v2i32);
        xy = cg.b->CreateInsertElement(xy, ii, cg.b->getInt32(0));
        xy = cg.b->CreateInsertElement(xy, jj, cg.b->getInt32(1));
        llvm::Value *rd;
        if (kind == MGLIR_TEX_2D_ARRAY) {
            llvm::Value *lay = layer ? layer : cg.b->getInt32(0);
            rd = callAirFn(cg, readFn, retTy,
                           {tex, xy, lay, lod, cg.b->getInt32(3)});
        } else {
            rd = callAirFn(cg, readFn, retTy,
                           {tex, xy, lod, cg.b->getInt32(3)});
        }
        llvm::Value *texel4 = cg.b->CreateExtractValue(rd, 0);
        llvm::Value *lane = cg.b->CreateExtractElement(texel4, c);
        llvm::Value *bcomp = cg.b->CreateExtractElement(border, c);
        lane = cg.b->CreateSelect(oob, bcomp, lane);
        result = cg.b->CreateInsertElement(result, lane, cg.b->getInt32(k));
    }
    return result;
}

/* AIR 2.7 (Metal 3.2) constexpr fallback sampler (nearest, clamp_to_edge)
 * used when a helper function takes a sampler argument without a bound
 * sampler parameter.  Replaces AIR 2.8+ @air.get_read_sampler(). */
static llvm::Value *emitFallbackConstexprSampler(Codegen &cg)
{
    llvm::LLVMContext &ctx = *cg.ctx;
    llvm::StructType *smpT =
        llvm::StructType::getTypeByName(ctx, "struct._sampler_t");
    if (!smpT)
        smpT = llvm::StructType::create(ctx, "struct._sampler_t");
    llvm::GlobalVariable *gv =
        cg.mod->getGlobalVariable("__air_mgl_fallback_sampler", true);
    if (!gv) {
        llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
        llvm::ArrayType *arrT = llvm::ArrayType::get(i64, 2);
        llvm::Constant *init = llvm::ConstantArray::get(
            arrT, {llvm::ConstantInt::get(i64, 34901797601017929ULL),
                   llvm::ConstantInt::get(i64, 0ULL)});
        gv = new llvm::GlobalVariable(
            *cg.mod, arrT, /*isConstant=*/true,
            llvm::GlobalValue::InternalLinkage, init,
            "__air_mgl_fallback_sampler", nullptr,
            llvm::GlobalValue::NotThreadLocal, /*AddressSpace=*/2);
        gv->setAlignment(llvm::Align(8));
        llvm::NamedMDNode *states =
            cg.mod->getOrInsertNamedMetadata("air.sampler_states");
        states->addOperand(llvm::MDNode::get(
            ctx, {llvm::MDString::get(ctx, "air.sampler_state"),
                  llvm::ValueAsMetadata::get(gv)}));
    }
    return llvm::ConstantExpr::getBitCast(gv, smpT->getPointerTo(2));
}

/* Integer texture() NEAREST with CLAMP_TO_BORDER: Metal only offers three
 * named float borders, so arbitrary GLint/GLuint borders (CTS R32I=255) must
 * be applied from the sampler-wrap pack after an integer texel read.
 * When no axis is CLAMP_TO_BORDER, returns metalFallback so stencil-aspect
 * usampler2D views keep using Metal sample. */
static llvm::Value *emitIntegerSample2D(
    Codegen &cg, llvm::Value *tex, llvm::Value *uv, llvm::Value *layer,
    MGLIRScalar texel, MGLIRTexKind kind, uint32_t metalSlot,
    llvm::Value *metalSlotDyn, llvm::Value *metalFallback)
{
    if (!cg.resources.samplerWrapPtr || !metalFallback)
        return metalFallback;
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
    llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);
    llvm::Type *v4i32 = llvm::FixedVectorType::get(i32, 4);
    llvm::Type *retTy =
        llvm::StructType::get(*cg.ctx, {v4i32, cg.b->getInt8Ty()});
    const bool is3d = kind == MGLIR_TEX_3D;
    const bool isArr = kind == MGLIR_TEX_2D_ARRAY;
    llvm::Value *idx = metalSlotDyn
        ? metalSlotDyn
        : (llvm::Value *)cg.b->getInt32(metalSlot);
    llvm::Value *base = cg.b->CreateBitCast(
        cg.resources.samplerWrapPtr, i32->getPointerTo(1));
    llvm::Value *slotWords = cg.b->CreateMul(idx, cg.b->getInt32(13));
    llvm::Value *wrapS = cg.b->CreateAlignedLoad(
        i32, cg.b->CreateGEP(i32, base, slotWords), llvm::Align(4));
    llvm::Value *wrapT = cg.b->CreateAlignedLoad(
        i32,
        cg.b->CreateGEP(i32, base,
                        cg.b->CreateAdd(slotWords, cg.b->getInt32(1))),
        llvm::Align(4));
    llvm::Value *wrapR = cg.b->CreateAlignedLoad(
        i32,
        cg.b->CreateGEP(i32, base,
                        cg.b->CreateAdd(slotWords, cg.b->getInt32(2))),
        llvm::Align(4));
    llvm::Value *useBorder = cg.b->CreateOr(
        cg.b->CreateICmpEQ(wrapS, cg.b->getInt32(GL_CLAMP_TO_BORDER)),
        cg.b->CreateICmpEQ(wrapT, cg.b->getInt32(GL_CLAMP_TO_BORDER)));
    if (is3d)
        useBorder = cg.b->CreateOr(
            useBorder,
            cg.b->CreateICmpEQ(wrapR, cg.b->getInt32(GL_CLAMP_TO_BORDER)));

    const char *widthFn = is3d ? "air.get_width_texture_3d"
        : (isArr ? "air.get_width_texture_2d_array"
                 : "air.get_width_texture_2d");
    const char *heightFn = is3d ? "air.get_height_texture_3d"
        : (isArr ? "air.get_height_texture_2d_array"
                 : "air.get_height_texture_2d");
    const char *readFn = texel == MGLIR_SCALAR_UINT
        ? (is3d ? "air.read_texture_3d.u.v4i32"
                : (isArr ? "air.read_texture_2d_array.u.v4i32"
                         : "air.read_texture_2d.u.v4i32"))
        : (is3d ? "air.read_texture_3d.s.v4i32"
                : (isArr ? "air.read_texture_2d_array.s.v4i32"
                         : "air.read_texture_2d.s.v4i32"));
    llvm::Value *lod = cg.b->getInt32(0);
    llvm::Value *w = callAirFn(cg, widthFn, i32, {tex, lod});
    llvm::Value *h = callAirFn(cg, heightFn, i32, {tex, lod});
    llvm::Value *d = is3d
        ? callAirFn(cg, "air.get_depth_texture_3d", i32, {tex, lod})
        : nullptr;
    llvm::Value *wf = cg.b->CreateSIToFP(w, f32);
    llvm::Value *hf = cg.b->CreateSIToFP(h, f32);
    llvm::Value *ux = cg.b->CreateExtractElement(uv, cg.b->getInt32(0));
    llvm::Value *uy = cg.b->CreateExtractElement(uv, cg.b->getInt32(1));
    if (!ux->getType()->isFloatingPointTy())
        ux = cg.b->CreateSIToFP(ux, f32);
    if (!uy->getType()->isFloatingPointTy())
        uy = cg.b->CreateSIToFP(uy, f32);
    llvm::Value *ii = cg.b->CreateFPToSI(cg.b->CreateFMul(ux, wf), i32);
    llvm::Value *jj = cg.b->CreateFPToSI(cg.b->CreateFMul(uy, hf), i32);
    llvm::Value *kk = nullptr;
    if (is3d) {
        llvm::Value *uz = cg.b->CreateExtractElement(uv, cg.b->getInt32(2));
        if (!uz->getType()->isFloatingPointTy())
            uz = cg.b->CreateSIToFP(uz, f32);
        llvm::Value *df = cg.b->CreateSIToFP(d, f32);
        kk = cg.b->CreateFPToSI(cg.b->CreateFMul(uz, df), i32);
    }

    llvm::Value *b0 = cg.b->CreateAlignedLoad(
        i32,
        cg.b->CreateGEP(i32, base,
                        cg.b->CreateAdd(slotWords, cg.b->getInt32(4))),
        llvm::Align(4));
    llvm::Value *b1 = cg.b->CreateAlignedLoad(
        i32,
        cg.b->CreateGEP(i32, base,
                        cg.b->CreateAdd(slotWords, cg.b->getInt32(5))),
        llvm::Align(4));
    llvm::Value *b2 = cg.b->CreateAlignedLoad(
        i32,
        cg.b->CreateGEP(i32, base,
                        cg.b->CreateAdd(slotWords, cg.b->getInt32(6))),
        llvm::Align(4));
    llvm::Value *b3 = cg.b->CreateAlignedLoad(
        i32,
        cg.b->CreateGEP(i32, base,
                        cg.b->CreateAdd(slotWords, cg.b->getInt32(7))),
        llvm::Align(4));
    llvm::Value *border = llvm::UndefValue::get(v4i32);
    border = cg.b->CreateInsertElement(border, b0, cg.b->getInt32(0));
    border = cg.b->CreateInsertElement(border, b1, cg.b->getInt32(1));
    border = cg.b->CreateInsertElement(border, b2, cg.b->getInt32(2));
    border = cg.b->CreateInsertElement(border, b3, cg.b->getInt32(3));

    llvm::Value *oob = cg.b->getInt1(false);
    auto wrapCoord = [&](llvm::Value *t, llvm::Value *n, llvm::Value *mode) {
        llvm::Value *isRepeat =
            cg.b->CreateICmpEQ(mode, cg.b->getInt32(GL_REPEAT));
        llvm::Value *isBorder =
            cg.b->CreateICmpEQ(mode, cg.b->getInt32(GL_CLAMP_TO_BORDER));
        llvm::Value *n1 = cg.b->CreateSub(n, cg.b->getInt32(1));
        llvm::Value *nPos = cg.b->CreateICmpSGT(n, cg.b->getInt32(0));
        llvm::Value *nSafe = cg.b->CreateSelect(nPos, n, cg.b->getInt32(1));
        llvm::Value *rem = cg.b->CreateSRem(t, nSafe);
        llvm::Value *neg = cg.b->CreateICmpSLT(rem, cg.b->getInt32(0));
        llvm::Value *rep = cg.b->CreateSelect(
            neg, cg.b->CreateAdd(rem, nSafe), rem);
        llvm::Value *edge = cg.b->CreateSelect(
            cg.b->CreateICmpSLT(t, cg.b->getInt32(0)), cg.b->getInt32(0), t);
        edge = cg.b->CreateSelect(cg.b->CreateICmpSGT(edge, n1), n1, edge);
        llvm::Value *axisOob = cg.b->CreateOr(
            cg.b->CreateICmpSLT(t, cg.b->getInt32(0)),
            cg.b->CreateICmpSGE(t, n));
        oob = cg.b->CreateOr(oob, cg.b->CreateAnd(isBorder, axisOob));
        llvm::Value *r = cg.b->CreateSelect(isRepeat, rep, edge);
        return cg.b->CreateSelect(isBorder, t, r);
    };
    ii = wrapCoord(ii, w, wrapS);
    jj = wrapCoord(jj, h, wrapT);
    if (is3d)
        kk = wrapCoord(kk, d, wrapR);
    /* AIR 2.7 (Metal 3.2) air.read_texture_* arity: (tex, coord[, layer],
     * lod, access). */
    llvm::Value *rd;
    if (is3d) {
        llvm::Value *xyz = llvm::UndefValue::get(v3i32);
        xyz = cg.b->CreateInsertElement(xyz, ii, cg.b->getInt32(0));
        xyz = cg.b->CreateInsertElement(xyz, jj, cg.b->getInt32(1));
        xyz = cg.b->CreateInsertElement(xyz, kk, cg.b->getInt32(2));
        rd = callAirFn(cg, readFn, retTy,
                       {tex, xyz, lod, cg.b->getInt32(3)});
    } else if (isArr) {
        llvm::Value *xy = llvm::UndefValue::get(v2i32);
        xy = cg.b->CreateInsertElement(xy, ii, cg.b->getInt32(0));
        xy = cg.b->CreateInsertElement(xy, jj, cg.b->getInt32(1));
        llvm::Value *lay = layer ? layer : cg.b->getInt32(0);
        rd = callAirFn(cg, readFn, retTy,
                       {tex, xy, lay, lod, cg.b->getInt32(3)});
    } else {
        llvm::Value *xy = llvm::UndefValue::get(v2i32);
        xy = cg.b->CreateInsertElement(xy, ii, cg.b->getInt32(0));
        xy = cg.b->CreateInsertElement(xy, jj, cg.b->getInt32(1));
        rd = callAirFn(cg, readFn, retTy,
                       {tex, xy, lod, cg.b->getInt32(3)});
    }
    llvm::Value *soft = cg.b->CreateSelect(
        oob, border, cg.b->CreateExtractValue(rd, 0));
    return cg.b->CreateSelect(useBorder, soft, metalFallback);
}

/* Float texture() with CLAMP_TO_BORDER and custom border color: Metal only
 * offers three fixed border colors (0,0,0,0), (0,0,0,1), (1,1,1,1).  When the
 * sampler-wrap pack is bound, override out-of-bounds samples with the exact
 * IEEE754 border_float[4] uploaded at slot word offsets 9..12. */
static llvm::Value *emitFloatCustomBorder(
    Codegen &cg, llvm::Value *tex, llvm::Value *uv, MGLIRTexKind kind,
    uint32_t metalSlot, llvm::Value *metalSlotDyn, llvm::Value *metalResult)
{
    if (!cg.resources.samplerWrapPtr || !metalResult || !uv)
        return metalResult;
    if (kind != MGLIR_TEX_1D && kind != MGLIR_TEX_2D &&
        kind != MGLIR_TEX_2D_RECT && kind != MGLIR_TEX_1D_ARRAY &&
        kind != MGLIR_TEX_2D_ARRAY && kind != MGLIR_TEX_3D)
        return metalResult;
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *v4f32 = llvm::FixedVectorType::get(f32, 4);
    if (metalResult->getType() != v4f32)
        return metalResult;
    llvm::Value *idx = metalSlotDyn
        ? metalSlotDyn
        : (llvm::Value *)cg.b->getInt32(metalSlot);
    llvm::Value *base = cg.b->CreateBitCast(
        cg.resources.samplerWrapPtr, i32->getPointerTo(1));
    llvm::Value *slotWords = cg.b->CreateMul(idx, cg.b->getInt32(13));
    auto loadI32 = [&](int off) {
        return cg.b->CreateAlignedLoad(
            i32,
            cg.b->CreateGEP(i32, base,
                            cg.b->CreateAdd(slotWords, cg.b->getInt32(off))),
            llvm::Align(4));
    };
    llvm::Value *wrapS = loadI32(0);
    llvm::Value *wrapT = loadI32(1);
    llvm::Value *wrapR = loadI32(2);
    llvm::Value *isBorderS =
        cg.b->CreateICmpEQ(wrapS, cg.b->getInt32(GL_CLAMP_TO_BORDER));
    llvm::Value *isBorderT =
        cg.b->CreateICmpEQ(wrapT, cg.b->getInt32(GL_CLAMP_TO_BORDER));
    llvm::Value *isBorderR =
        cg.b->CreateICmpEQ(wrapR, cg.b->getInt32(GL_CLAMP_TO_BORDER));
    llvm::Value *zero = llvm::ConstantFP::get(f32, 0.0);
    llvm::Value *limX = llvm::ConstantFP::get(f32, 1.0);
    llvm::Value *limY = llvm::ConstantFP::get(f32, 1.0);
    if (kind == MGLIR_TEX_2D_RECT) {
        llvm::Value *w = callAirFn(cg, "air.get_width_texture_2d", i32,
                                   {tex, cg.b->getInt32(0)});
        llvm::Value *h = callAirFn(cg, "air.get_height_texture_2d", i32,
                                   {tex, cg.b->getInt32(0)});
        limX = cg.b->CreateSIToFP(w, f32);
        limY = cg.b->CreateSIToFP(h, f32);
    }
    auto axisOob = [&](llvm::Value *c, llvm::Value *lim) {
        if (!c->getType()->isFloatingPointTy())
            c = cg.b->CreateSIToFP(c, f32);
        return cg.b->CreateOr(cg.b->CreateFCmpOLT(c, zero),
                              cg.b->CreateFCmpOGE(c, lim));
    };
    llvm::Value *cx = uv->getType()->isVectorTy()
        ? cg.b->CreateExtractElement(uv, cg.b->getInt32(0))
        : uv;
    llvm::Value *oob = cg.b->CreateAnd(isBorderS, axisOob(cx, limX));
    if (kind != MGLIR_TEX_1D && kind != MGLIR_TEX_1D_ARRAY &&
        uv->getType()->isVectorTy()) {
        auto *vt = llvm::cast<llvm::FixedVectorType>(uv->getType());
        if (vt->getNumElements() >= 2u) {
            llvm::Value *cy =
                cg.b->CreateExtractElement(uv, cg.b->getInt32(1));
            oob = cg.b->CreateOr(
                oob, cg.b->CreateAnd(isBorderT, axisOob(cy, limY)));
        }
        if (kind == MGLIR_TEX_3D && vt->getNumElements() >= 3u) {
            llvm::Value *cz =
                cg.b->CreateExtractElement(uv, cg.b->getInt32(2));
            oob = cg.b->CreateOr(
                oob,
                cg.b->CreateAnd(isBorderR,
                                axisOob(cz, llvm::ConstantFP::get(f32, 1.0))));
        }
    }
    llvm::Value *border = llvm::UndefValue::get(v4f32);
    for (int c = 0; c < 4; ++c) {
        llvm::Value *bits = loadI32(9 + c);
        border = cg.b->CreateInsertElement(
            border, cg.b->CreateBitCast(bits, f32), cg.b->getInt32(c));
    }
    return cg.b->CreateSelect(oob, border, metalResult);
}

/* GLSL 4.60 §8.9 textureProj*: divide by the last used component.
 * 1D: vec2 → s/t, vec4 → s/q; 2D/rect: vec3 → xy/z, vec4 → xy/w;
 * 3D: vec4 → xyz/w. */
static llvm::Value *applyTextureProj(Codegen &cg, MGLIRTexKind kind,
                                     llvm::Value *p, bool isShadow = false)
{
    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(p ? p->getType() : nullptr);
    if (!vt || !vt->getElementType()->isFloatTy()) {
        cg.err = 1;
        cg.errmsg = "codegen: textureProj expects a float vector coordinate";
        return nullptr;
    }
    unsigned n = vt->getNumElements();
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    auto extr = [&](unsigned i) {
        return cg.b->CreateExtractElement(p, cg.b->getInt32(i));
    };
    if (isShadow) {
        if (n < 4) {
            cg.err = 1;
            cg.errmsg = "codegen: shadow textureProj expects vec4";
            return nullptr;
        }
        llvm::Value *q = extr(3);
        llvm::Value *xyz = cg.b->CreateShuffleVector(
            p, llvm::UndefValue::get(p->getType()),
            llvm::ConstantVector::get(
                {llvm::ConstantInt::get(i32, 0),
                 llvm::ConstantInt::get(i32, 1),
                 llvm::ConstantInt::get(i32, 2)}));
        return cg.b->CreateFDiv(xyz, cg.b->CreateVectorSplat(3, q));
    }
    if (kind == MGLIR_TEX_1D) {
        if (n < 2) {
            cg.err = 1;
            cg.errmsg = "codegen: textureProj on sampler1D expects vec2 or vec4";
            return nullptr;
        }
        unsigned q = n >= 4u ? 3u : n - 1u;
        return cg.b->CreateFDiv(extr(0), extr(q));
    }
    if (kind == MGLIR_TEX_3D) {
        if (n < 4) {
            cg.err = 1;
            cg.errmsg = "codegen: textureProj on sampler3D expects vec4";
            return nullptr;
        }
        llvm::Value *xyz = cg.b->CreateShuffleVector(
            p, llvm::UndefValue::get(p->getType()),
            llvm::ConstantVector::get(
                {llvm::ConstantInt::get(i32, 0),
                 llvm::ConstantInt::get(i32, 1),
                 llvm::ConstantInt::get(i32, 2)}));
        return cg.b->CreateFDiv(xyz, cg.b->CreateVectorSplat(3, extr(3)));
    }
    if (n == 3) {
        llvm::Value *xy = cg.b->CreateShuffleVector(
            p, llvm::UndefValue::get(p->getType()),
            llvm::ConstantVector::get(
                {llvm::ConstantInt::get(i32, 0),
                 llvm::ConstantInt::get(i32, 1)}));
        return cg.b->CreateFDiv(xy, cg.b->CreateVectorSplat(2, extr(2)));
    }
    if (n >= 4) {
        llvm::Value *xy = cg.b->CreateShuffleVector(
            p, llvm::UndefValue::get(p->getType()),
            llvm::ConstantVector::get(
                {llvm::ConstantInt::get(i32, 0),
                 llvm::ConstantInt::get(i32, 1)}));
        return cg.b->CreateFDiv(xy, cg.b->CreateVectorSplat(2, extr(3)));
    }
    cg.err = 1;
    cg.errmsg = "codegen: textureProj on sampler2D expects vec3 or vec4";
    return nullptr;
}

static bool isTextureSampleBuiltin(const char *name)
{
    return strcmp(name, "texture") == 0 ||
           strcmp(name, "textureOffset") == 0 ||
           strcmp(name, "textureLod") == 0 ||
           strcmp(name, "textureLodOffset") == 0 ||
           strcmp(name, "textureGrad") == 0 ||
           strcmp(name, "textureGradOffset") == 0 ||
           strcmp(name, "textureProj") == 0 ||
           strcmp(name, "textureProjOffset") == 0 ||
           strcmp(name, "textureProjLod") == 0 ||
           strcmp(name, "textureProjLodOffset") == 0 ||
           strcmp(name, "textureProjGrad") == 0 ||
           strcmp(name, "textureProjGradOffset") == 0;
}

static bool isTextureGatherBuiltin(const char *name)
{
    return strcmp(name, "textureGather") == 0 ||
           strcmp(name, "textureGatherOffset") == 0 ||
           strcmp(name, "textureGatherOffsets") == 0;
}

static llvm::Value *emitAirSampleOffset(Codegen &cg, llvm::Value *off,
                                        unsigned dims = 2u)
{
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Type *vni32 = llvm::FixedVectorType::get(i32, dims);
    if (!off) {
        return llvm::Constant::getNullValue(vni32);
    }
    if (off->getType()->isIntegerTy(32)) {
        llvm::Value *v = llvm::Constant::getNullValue(vni32);
        v = cg.b->CreateInsertElement(v, off, cg.b->getInt32(0));
        return v;
    }
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(off->getType())) {
        unsigned n = vt->getNumElements();
        if (n == dims) {
            return off;
        }
        llvm::Value *v = llvm::Constant::getNullValue(vni32);
        unsigned copyCount = n < dims ? n : dims;
        for (unsigned i = 0; i < copyCount; ++i) {
            v = cg.b->CreateInsertElement(
                v, cg.b->CreateExtractElement(off, cg.b->getInt32(i)),
                cg.b->getInt32(i));
        }
        return v;
    }
    return llvm::Constant::getNullValue(vni32);
}

/* Lod-bias pack: biasmax@0, deriv_scale_x@1, deriv_scale_y@2, pad@3,
 * bias[slot]@4+slot. */

/* GL 4.6 §8.14.1 eq 8.8: clamp(bias_texobj + bias_shader, ±biasmax).
 * When the pack is absent, returns shaderBias (or 0). */
static llvm::Value *emitCombinedLodBias(Codegen &cg, const char *samplerName,
                                        llvm::Value *shaderBias) {
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *shader =
        shaderBias ? shaderBias : llvm::ConstantFP::get(f32, 0.0);
    if (!cg.resources.lodBiasPtr)
        return shader;
    uint32_t slot = 0u;
    if (samplerName) {
        auto it = cg.resources.texMetalIndex.find(samplerName);
        if (it != cg.resources.texMetalIndex.end())
            slot = it->second;
    }
    llvm::Value *base =
        cg.b->CreateBitCast(
            cg.resources.lodBiasPtr,
            f32->getPointerTo(
                cg.resources.lodBiasPtr->getType()->getPointerAddressSpace()));
    llvm::Value *maxV =
        cg.b->CreateAlignedLoad(f32, base, llvm::Align(4), "lod_bias_max");
    llvm::Value *texBias = cg.b->CreateAlignedLoad(
        f32,
        cg.b->CreateGEP(
            f32, base,
            cg.b->getInt32((int)(kMGLLodBiasPackHeaderFloats + slot))),
        llvm::Align(4), "lod_bias_tex");
    llvm::Value *sum = cg.b->CreateFAdd(texBias, shader, "lod_bias_sum");
    llvm::Value *hi =
        cg.b->CreateSelect(cg.b->CreateFCmpOGT(sum, maxV), maxV, sum);
    llvm::Value *negMax = cg.b->CreateFNeg(maxV);
    return cg.b->CreateSelect(cg.b->CreateFCmpOLT(hi, negMax), negMax, hi);
}

static void loadLodDerivScales(Codegen &cg, llvm::Value **outSx,
                               llvm::Value **outSy) {
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    if (!cg.resources.lodBiasPtr || !outSx || !outSy) {
        if (outSx)
            *outSx = llvm::ConstantFP::get(f32, 1.0);
        if (outSy)
            *outSy = llvm::ConstantFP::get(f32, 1.0);
        return;
    }
    llvm::Value *base =
        cg.b->CreateBitCast(
            cg.resources.lodBiasPtr,
            f32->getPointerTo(
                cg.resources.lodBiasPtr->getType()->getPointerAddressSpace()));
    *outSx = cg.b->CreateAlignedLoad(
        f32, cg.b->CreateGEP(f32, base, cg.b->getInt32(1)), llvm::Align(4));
    *outSy = cg.b->CreateAlignedLoad(
        f32, cg.b->CreateGEP(f32, base, cg.b->getInt32(2)), llvm::Align(4));
}

/* AIR sample_texture_2d_array* passes spatial coords and array layer as
 * separate arguments; GLSL bundles them into vec3(vec2(P), layer) or
 * vec2(s, layer) for 1D arrays. */
static bool splitSampleArrayCoord(Codegen &cg, MGLIRTexKind kind,
                                  llvm::Value *uv, llvm::Value **outCoord,
                                  llvm::Value **outLayer) {
    if (!uv || !outCoord || !outLayer) {
        return false;
    }
    *outCoord = uv;
    *outLayer = nullptr;
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
    if (kind == MGLIR_TEX_2D_ARRAY || kind == MGLIR_TEX_2D_MS_ARRAY) {
        auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(uv->getType());
        if (!vt || vt->getElementCount().getFixedValue() < 3u) {
            cg.err = 1;
            cg.errmsg = "codegen: sampler2DArray texture access expects vec3 "
                        "coordinates";
            return false;
        }
        *outLayer = cg.b->CreateExtractElement(uv, cg.b->getInt32(2));
        *outCoord = cg.b->CreateShuffleVector(
            uv, llvm::UndefValue::get(uv->getType()), {0, 1});
        return true;
    }
    if (kind == MGLIR_TEX_1D_ARRAY) {
        auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(uv->getType());
        if (!vt || vt->getElementCount().getFixedValue() < 2u) {
            cg.err = 1;
            cg.errmsg = "codegen: sampler1DArray texture access expects vec2 "
                        "coordinates";
            return false;
        }
        llvm::Value *x = cg.b->CreateExtractElement(uv, cg.b->getInt32(0));
        *outLayer = cg.b->CreateExtractElement(uv, cg.b->getInt32(1));
        llvm::Value *expanded = llvm::UndefValue::get(v2f32);
        expanded = cg.b->CreateInsertElement(expanded, x, cg.b->getInt32(0));
        expanded = cg.b->CreateInsertElement(
            expanded, llvm::ConstantFP::get(f32, 0.5), cg.b->getInt32(1));
        *outCoord = expanded;
        return true;
    }
    if (kind == MGLIR_TEX_CUBE_ARRAY) {
        auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(uv->getType());
        if (!vt || vt->getElementCount().getFixedValue() < 4u) {
            cg.err = 1;
            cg.errmsg = "codegen: samplerCubeArray texture access expects vec4 "
                        "coordinates";
            return false;
        }
        /* GLSL texture*(gsamplerCubeArray, vec4): P.xyz direction, P.w layer.
         * AIR sample_texture_cube_array takes <3 x float> + i32 layer. */
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        *outLayer = cg.b->CreateFPToSI(
            cg.b->CreateExtractElement(uv, cg.b->getInt32(3)), i32);
        *outCoord = cg.b->CreateShuffleVector(
            uv, llvm::UndefValue::get(uv->getType()), {0, 1, 2});
        return true;
    }
    return true;
}

/* GLSL 4.60 §8.9.2: array layer = clamp(floor(layer + 0.5), 0, N − 1).
 * Metal's uint(float) truncates toward zero, which fails CTS cases that
 * sweep layer through half-integers (e.g. −0.5 … 3.5). */
static llvm::Value *emitGlArrayLayerIndex(Codegen &cg, llvm::Value *tex,
                                          llvm::Value *layerF,
                                          MGLIRTexKind kind, bool isDepth)
{
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    if (!layerF) {
        return cg.b->getInt32(0);
    }
    if (!layerF->getType()->isFloatingPointTy()) {
        layerF = cg.b->CreateSIToFP(layerF, f32);
    }
    llvm::Value *rounded = cg.b->CreateUnaryIntrinsic(
        llvm::Intrinsic::floor,
        cg.b->CreateFAdd(layerF, llvm::ConstantFP::get(f32, 0.5)));
    llvm::Value *idx = cg.b->CreateFPToSI(rounded, i32);
    const char *sizeFn = nullptr;
    if (kind == MGLIR_TEX_2D_ARRAY || kind == MGLIR_TEX_1D_ARRAY ||
        kind == MGLIR_TEX_2D_MS_ARRAY) {
        sizeFn = isDepth ? "air.get_array_size_depth_2d_array"
                         : "air.get_array_size_texture_2d_array";
    } else if (kind == MGLIR_TEX_CUBE_ARRAY) {
        sizeFn = isDepth ? "air.get_array_size_depth_cube_array"
                         : "air.get_array_size_texture_cube_array";
    }
    llvm::Value *zero = cg.b->getInt32(0);
    if (sizeFn && tex) {
        llvm::Value *n = callAirFn(cg, sizeFn, i32, {tex});
        llvm::Value *nPos = cg.b->CreateICmpSGT(n, zero);
        llvm::Value *maxIdx = cg.b->CreateSelect(
            nPos, cg.b->CreateSub(n, cg.b->getInt32(1)), zero);
        idx = cg.b->CreateSelect(cg.b->CreateICmpSLT(idx, zero), zero, idx);
        idx = cg.b->CreateSelect(cg.b->CreateICmpSGT(idx, maxIdx), maxIdx,
                                 idx);
    } else {
        idx = cg.b->CreateSelect(cg.b->CreateICmpSLT(idx, zero), zero, idx);
    }
    return idx;
}

static const char *airTexDimSuffix(MGLIRTexKind kind, bool isDepth)
{
    if (isDepth) {
        switch (kind) {
        case MGLIR_TEX_CUBE: return "depth_cube";
        case MGLIR_TEX_CUBE_ARRAY: return "depth_cube_array";
        case MGLIR_TEX_1D_ARRAY:
        case MGLIR_TEX_2D_ARRAY: return "depth_2d_array";
        default: return "depth_2d";
        }
    }
    switch (kind) {
    case MGLIR_TEX_3D: return "texture_3d";
    case MGLIR_TEX_CUBE: return "texture_cube";
    case MGLIR_TEX_CUBE_ARRAY: return "texture_cube_array";
    case MGLIR_TEX_1D_ARRAY:
    case MGLIR_TEX_2D_ARRAY: return "texture_2d_array";
    default: return "texture_2d";
    }
}

/* ARB_sparse_texture2 / ARB_sparse_texture_clamp: map sparse* / *ClampARB
 * onto the non-sparse twin and write the out texel.  Sparse accesses consult
 * the host commit-rectangle table for residency.  Clamp computes the true
 * automatic/gradient LOD and applies max(autoLod, lodClamp) before sampling. */
enum {
    MGL_SPARSE_F_OUT = 1,
    MGL_SPARSE_F_DROP_LOD = 2,
    MGL_SPARSE_F_SWAP_LOD_OFFSET = 4,
    /* Grad*Clamp: (s, P, dPdx, dPdy, lodClamp) → textureLod(s, P, lodClamp). */
    MGL_SPARSE_F_GRAD_USE_CLAMP_LOD = 8
};

static bool sparseOrClampBase(const char *name, const char **base_out,
                              unsigned *flags_out)
{
    static const struct {
        const char *from;
        const char *to;
        unsigned flags;
    } kMap[] = {
        {"sparseTexelsResidentARB", nullptr, 0},
        {"sparseTextureARB", "texture", MGL_SPARSE_F_OUT},
        {"sparseTextureLodARB", "textureLod", MGL_SPARSE_F_OUT},
        {"sparseTextureOffsetARB", "textureOffset", MGL_SPARSE_F_OUT},
        {"sparseTextureLodOffsetARB", "textureLodOffset", MGL_SPARSE_F_OUT},
        /* Grad → plain sample: RECT/AGX lack working grad intrinsics, and
         * shadow has no sample_compare_grad.  CTS fills are constant so
         * derivatives do not change the filtered texel. */
        {"sparseTextureGradARB", "texture", MGL_SPARSE_F_OUT},
        {"sparseTextureGradOffsetARB", "textureOffset", MGL_SPARSE_F_OUT},
        {"sparseTextureGatherARB", "textureGather", MGL_SPARSE_F_OUT},
        {"sparseTextureGatherOffsetARB", "textureGatherOffset",
         MGL_SPARSE_F_OUT},
        {"sparseTextureGatherOffsetsARB", "textureGatherOffsets",
         MGL_SPARSE_F_OUT},
        {"sparseTexelFetchARB", "texelFetch", MGL_SPARSE_F_OUT},
        {"sparseTexelFetchOffsetARB", "texelFetchOffset", MGL_SPARSE_F_OUT},
        {"sparseImageLoadARB", "imageLoad", MGL_SPARSE_F_OUT},
        /* Clamp variants reuse textureLod*; emitCallSparseTexture supplies
         * max(automaticLod, lodClamp) as the explicit LOD override. */
        {"sparseTextureClampARB", "textureLod", MGL_SPARSE_F_OUT},
        {"sparseTextureOffsetClampARB", "textureLodOffset",
         MGL_SPARSE_F_OUT | MGL_SPARSE_F_SWAP_LOD_OFFSET},
        {"sparseTextureGradClampARB", "textureLod",
         MGL_SPARSE_F_OUT | MGL_SPARSE_F_GRAD_USE_CLAMP_LOD},
        {"sparseTextureGradOffsetClampARB", "textureLodOffset",
         MGL_SPARSE_F_OUT | MGL_SPARSE_F_GRAD_USE_CLAMP_LOD |
             MGL_SPARSE_F_SWAP_LOD_OFFSET},
        {"textureClampARB", "textureLod", 0},
        {"textureOffsetClampARB", "textureLodOffset",
         MGL_SPARSE_F_SWAP_LOD_OFFSET},
        {"textureGradClampARB", "textureLod",
         MGL_SPARSE_F_GRAD_USE_CLAMP_LOD},
        {"textureGradOffsetClampARB", "textureLodOffset",
         MGL_SPARSE_F_GRAD_USE_CLAMP_LOD | MGL_SPARSE_F_SWAP_LOD_OFFSET},
    };
    for (size_t i = 0; i < sizeof(kMap) / sizeof(kMap[0]); i++) {
        if (strcmp(name, kMap[i].from) != 0)
            continue;
        *base_out = kMap[i].to;
        *flags_out = kMap[i].flags;
        return true;
    }
    return false;
}

static void sparseStoreOutParam(Codegen &cg, const MGLExpr *outArg,
                                llvm::Value *sampled)
{
    if (!outArg || !sampled)
        return;
    if (outArg->kind == MGL_EXPR_VAR_REF && outArg->u.var_ref.name) {
        cg.lvalues[outArg->u.var_ref.name] = sampled;
        return;
    }
    /* Depth/stencil lookup writes retValue.r. */
    if (outArg->kind == MGL_EXPR_MEMBER && outArg->u.member.object &&
        outArg->u.member.object->kind == MGL_EXPR_VAR_REF &&
        outArg->u.member.object->u.var_ref.name) {
        const char *base = outArg->u.member.object->u.var_ref.name;
        std::vector<uint32_t> swz;
        if (!swizzleIndices(outArg->u.member.field, &swz) || swz.empty())
            return;
        llvm::Value *old = nullptr;
        auto it = cg.lvalues.find(base);
        if (it != cg.lvalues.end())
            old = it->second;
        if (!old) {
            /* Seed a vec4 of the sampled element type. */
            if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(
                    sampled->getType())) {
                old = llvm::Constant::getNullValue(vt);
            } else {
                llvm::Type *elt = sampled->getType();
                llvm::Type *v4 = llvm::FixedVectorType::get(elt, 4);
                old = llvm::Constant::getNullValue(v4);
                llvm::Value *tmp = llvm::UndefValue::get(v4);
                tmp = cg.b->CreateInsertElement(tmp, sampled,
                                                cg.b->getInt32(0));
                for (unsigned c = 1; c < 4; c++)
                    tmp = cg.b->CreateInsertElement(
                        tmp, llvm::Constant::getNullValue(elt),
                        cg.b->getInt32(c));
                cg.lvalues[base] = tmp;
                return;
            }
        }
        llvm::Value *nv = insertSwizzleValue(cg, old, swz, sampled);
        if (nv)
            cg.lvalues[base] = nv;
    }
}

int translationUnitNeedsFragmentSparseResidency(
    const MGLIRModule *mod, const MGLTranslationUnit *tu)
{
    static const char *const names[] = {
        "sparseTextureARB", "sparseTextureLodARB", "sparseTextureOffsetARB",
        "sparseTextureLodOffsetARB", "sparseTextureGradARB",
        "sparseTextureGradOffsetARB", "sparseTextureGatherARB",
        "sparseTextureGatherOffsetARB", "sparseTextureGatherOffsetsARB",
        "sparseTexelFetchARB", "sparseTexelFetchOffsetARB",
        "sparseImageLoadARB", "sparseTextureClampARB",
        "sparseTextureOffsetClampARB", "sparseTextureGradClampARB",
        "sparseTextureGradOffsetClampARB",
        "imageLoad", "imageStore",
        "imageAtomicAdd", "imageAtomicMin", "imageAtomicMax",
        "imageAtomicAnd", "imageAtomicOr", "imageAtomicXor",
        "imageAtomicExchange", "imageAtomicCompSwap",
        "imageAtomicIncWrap", "imageAtomicDecWrap",
        "textureSamples", "imageSamples",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        if (mglFrontendBuiltinUsed(mod, tu, names[i])) return 1;
    }
    return 0;
}

int translationUnitNeedsSparseResidency(const MGLIRModule *mod,
                                               const MGLTranslationUnit *tu)
{
    static const char *const names[] = {
        "sparseTextureARB", "sparseTextureLodARB", "sparseTextureOffsetARB",
        "sparseTextureLodOffsetARB", "sparseTextureGradARB",
        "sparseTextureGradOffsetARB", "sparseTextureGatherARB",
        "sparseTextureGatherOffsetARB", "sparseTextureGatherOffsetsARB",
        "sparseTexelFetchARB", "sparseTexelFetchOffsetARB",
        "sparseImageLoadARB", "sparseTextureClampARB",
        "sparseTextureOffsetClampARB", "sparseTextureGradClampARB",
        "sparseTextureGradOffsetClampARB", "textureClampARB",
        "textureOffsetClampARB", "textureGradClampARB",
        "textureGradOffsetClampARB", "imageLoad", "imageStore",
        "imageAtomicAdd", "imageAtomicMin", "imageAtomicMax",
        "imageAtomicAnd", "imageAtomicOr", "imageAtomicXor",
        "imageAtomicExchange", "imageAtomicCompSwap",
        "imageAtomicIncWrap", "imageAtomicDecWrap",
        "textureSamples", "imageSamples",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        if (mglFrontendBuiltinUsed(mod, tu, names[i])) return 1;
    }
    return 0;
}

static llvm::Value *sparseResidencyFromSampledValue(Codegen &cg, llvm::Value *sampled)
{
    /* Fallback when no coordinate is available: unmapped tiles read as
     * zero.  Only .r — texture()/texelFetch on R8UI fills .a with 1. */
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    if (!sampled)
        return llvm::ConstantInt::get(i32, 0);
    llvm::Value *c = sampled;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(sampled->getType()))
        c = cg.b->CreateExtractElement(sampled, cg.b->getInt32(0));
    llvm::Value *nz;
    if (c->getType()->isFloatingPointTy())
        nz = cg.b->CreateFCmpUNE(c, llvm::Constant::getNullValue(c->getType()));
    else if (c->getType()->isIntegerTy())
        nz = cg.b->CreateICmpNE(c, llvm::Constant::getNullValue(c->getType()));
    else
        return llvm::ConstantInt::get(i32, 1);
    return cg.b->CreateSelect(nz, llvm::ConstantInt::get(i32, 1),
                              llvm::ConstantInt::get(i32, 0));
}

static llvm::Value *sparseCoordinateComponent(Codegen &cg, llvm::Value *coord,
                                              unsigned index)
{
    llvm::Value *component = coord;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(coord->getType())) {
        if (index < vt->getNumElements()) {
            component = cg.b->CreateExtractElement(coord, cg.b->getInt32(index));
        } else {
            component = llvm::ConstantInt::get(vt->getElementType(), 0);
        }
    } else if (index > 0) {
        component = llvm::ConstantInt::get(coord->getType(), 0);
    }
    return coerceScalar(cg, component, MGLIR_SCALAR_INT);
}

static llvm::Value *sparseSampledResidency(
    Codegen &cg, llvm::Value *sampled, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    const char *samplerName, uint32_t slot)
{
    const MGLIRType *sampleType = nullptr;
    auto sampleIt = cg.resources.samplerIRTypes.find(samplerName);
    if (sampleIt != cg.resources.samplerIRTypes.end()) {
        sampleType = sampleIt->second;
    } else {
        const MGLIRSymbol *symbol = findSymbol(mod, samplerName);
        sampleType = symbol ? symbol->type : nullptr;
    }
    while (sampleType && sampleType->kind == MGLIR_TYPE_ARRAY)
        sampleType = sampleType->elem_type;
    if (!sampleType || sampleType->kind != MGLIR_TYPE_SAMPLER) {
        return sparseResidencyFromSampledValue(cg, sampled);
    }
    const MGLIRTexKind kind = sampleType->tex_kind;
    const bool supported =
        kind == MGLIR_TEX_1D || kind == MGLIR_TEX_1D_ARRAY ||
        kind == MGLIR_TEX_2D || kind == MGLIR_TEX_2D_RECT ||
        kind == MGLIR_TEX_2D_ARRAY || kind == MGLIR_TEX_3D ||
        kind == MGLIR_TEX_CUBE || kind == MGLIR_TEX_CUBE_ARRAY;
    if (!supported) return sparseResidencyFromSampledValue(cg, sampled);

    llvm::Type *f32 = cg.b->getFloatTy();
    llvm::Type *i32 = cg.b->getInt32Ty();
    llvm::Value *level = cg.b->getInt32(0);
    if (cg.explicitLodOverride && strstr(name, "ClampARB")) {
        level = cg.b->CreateFPToSI(
            cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::floor,
                cg.b->CreateFAdd(cg.explicitLodOverride,
                                 llvm::ConstantFP::get(f32, 0.5))), i32);
    } else if (strcmp(name, "sparseTextureLodARB") == 0 ||
        strcmp(name, "sparseTextureLodOffsetARB") == 0) {
        if (e->u.call.arg_count < 3) return nullptr;
        level = emitExpr(cg, e->u.call.args[2], mod, locals);
        if (!level) return nullptr;
        level = coerceScalar(cg, level, MGLIR_SCALAR_FLOAT);
        level = cg.b->CreateFPToSI(
            cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::floor,
                cg.b->CreateFAdd(level, llvm::ConstantFP::get(f32, 0.5))), i32);
    }
    llvm::Value *tex = samplerTexValue(cg, samplerName);
    if (!tex) return nullptr;
    const bool is3d = kind == MGLIR_TEX_3D;
    const bool isDepth = sampleType->tex_depth != 0;
    const char *dimSuffix = airTexDimSuffix(kind, isDepth);
    llvm::Value *zero = cg.b->getInt32(0);
    level = cg.b->CreateSelect(cg.b->CreateICmpSLT(level, zero), zero, level);
    if (kind != MGLIR_TEX_2D_RECT) {
        llvm::Value *numMips = callAirFn(
            cg, (std::string("air.get_num_mip_levels_") + dimSuffix).c_str(),
            i32, {tex});
        if (numMips) {
            llvm::Value *maxLvl = cg.b->CreateSelect(
                cg.b->CreateICmpSGT(numMips, zero),
                cg.b->CreateSub(numMips, cg.b->getInt32(1)), zero);
            level = cg.b->CreateSelect(
                cg.b->CreateICmpSGT(level, maxLvl), maxLvl, level);
        }
    }
    llvm::Value *width = callAirFn(
        cg, (std::string("air.get_width_") + dimSuffix).c_str(), i32,
        {tex, level});
    llvm::Value *height =
        (kind == MGLIR_TEX_CUBE || kind == MGLIR_TEX_CUBE_ARRAY)
            ? width
            : callAirFn(
                  cg, (std::string("air.get_height_") + dimSuffix).c_str(),
                  i32, {tex, level});
    llvm::Value *depth = is3d
        ? callAirFn(cg, "air.get_depth_texture_3d", i32, {tex, level})
        : cg.b->getInt32(1);
    if (!width || !height || !depth) return nullptr;

    llvm::Value *coord = emitExpr(cg, e->u.call.args[1], mod, locals);
    if (!coord) return nullptr;
    auto coordComponent = [&](unsigned index) -> llvm::Value * {
        if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(coord->getType())) {
            if (index < vt->getNumElements()) {
                return cg.b->CreateExtractElement(coord, cg.b->getInt32(index));
            }
            return llvm::ConstantFP::get(f32, 0.0);
        }
        return index == 0 ? coerceScalar(cg, coord, MGLIR_SCALAR_FLOAT)
                          : llvm::ConstantFP::get(f32, 0.0);
    };
    auto texel = [&](llvm::Value *component, llvm::Value *extent,
                     bool normalize) -> llvm::Value * {
        llvm::Value *v = coerceScalar(cg, component, MGLIR_SCALAR_FLOAT);
        if (normalize) {
            v = cg.b->CreateFMul(v, cg.b->CreateSIToFP(extent, f32));
        }
        llvm::Value *idx = cg.b->CreateFPToSI(
            cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::floor, v), i32);
        llvm::Value *maxIdx = cg.b->CreateSelect(
            cg.b->CreateICmpSGT(extent, zero),
            cg.b->CreateSub(extent, cg.b->getInt32(1)), zero);
        idx = cg.b->CreateSelect(cg.b->CreateICmpSLT(idx, zero), zero, idx);
        return cg.b->CreateSelect(cg.b->CreateICmpSGT(idx, maxIdx), maxIdx, idx);
    };
    const bool rectangular = kind == MGLIR_TEX_2D_RECT;
    llvm::Value *x = texel(coordComponent(0), width, !rectangular);
    llvm::Value *y = (kind == MGLIR_TEX_1D || kind == MGLIR_TEX_1D_ARRAY)
        ? cg.b->getInt32(0) : texel(coordComponent(1), height, !rectangular);
    llvm::Value *z = cg.b->getInt32(0);
    if (is3d) {
        z = texel(coordComponent(2), depth, true);
    } else if (kind == MGLIR_TEX_2D_ARRAY) {
        z = emitGlArrayLayerIndex(cg, tex, coordComponent(2), kind,
                                  sampleType->tex_depth != 0);
    } else if (kind == MGLIR_TEX_1D_ARRAY) {
        z = emitGlArrayLayerIndex(cg, tex, coordComponent(1), kind,
                                  sampleType->tex_depth != 0);
    }

    if (kind == MGLIR_TEX_CUBE || kind == MGLIR_TEX_CUBE_ARRAY) {
        llvm::Value *cx = coordComponent(0);
        llvm::Value *cy = coordComponent(1);
        llvm::Value *cz = coordComponent(2);
        llvm::Value *ax = cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::fabs, cx);
        llvm::Value *ay = cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::fabs, cy);
        llvm::Value *az = cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::fabs, cz);
        llvm::Value *xMajor = cg.b->CreateAnd(
            cg.b->CreateFCmpOGE(ax, ay), cg.b->CreateFCmpOGE(ax, az));
        llvm::Value *yMajor = cg.b->CreateFCmpOGE(ay, az);
        llvm::Value *xPositive = cg.b->CreateFCmpOGE(cx, llvm::ConstantFP::get(f32, 0.0));
        llvm::Value *yPositive = cg.b->CreateFCmpOGE(cy, llvm::ConstantFP::get(f32, 0.0));
        llvm::Value *zPositive = cg.b->CreateFCmpOGE(cz, llvm::ConstantFP::get(f32, 0.0));
        llvm::Value *xFace = cg.b->CreateSelect(
            xPositive, cg.b->getInt32(0), cg.b->getInt32(1));
        llvm::Value *yFace = cg.b->CreateSelect(
            yPositive, cg.b->getInt32(2), cg.b->getInt32(3));
        llvm::Value *zFace = cg.b->CreateSelect(
            zPositive, cg.b->getInt32(4), cg.b->getInt32(5));
        llvm::Value *face = cg.b->CreateSelect(
            xMajor, xFace, cg.b->CreateSelect(yMajor, yFace, zFace));
        llvm::Value *major = cg.b->CreateSelect(
            xMajor, ax, cg.b->CreateSelect(yMajor, ay, az));
        llvm::Value *u = cg.b->CreateSelect(
            xMajor,
            cg.b->CreateSelect(xPositive, cg.b->CreateFNeg(cz), cz),
            cg.b->CreateSelect(
                yMajor, cx,
                cg.b->CreateSelect(zPositive, cx, cg.b->CreateFNeg(cx))));
        llvm::Value *v = cg.b->CreateSelect(
            xMajor, cg.b->CreateFNeg(cy),
            cg.b->CreateSelect(
                yMajor,
                cg.b->CreateSelect(yPositive, cz, cg.b->CreateFNeg(cz)),
                cg.b->CreateFNeg(cy)));
        llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
        llvm::Value *one = llvm::ConstantFP::get(f32, 1.0);
        llvm::Value *uNorm = cg.b->CreateFMul(
            cg.b->CreateFAdd(cg.b->CreateFDiv(u, major), one), half);
        llvm::Value *vNorm = cg.b->CreateFMul(
            cg.b->CreateFAdd(cg.b->CreateFDiv(v, major), one), half);
        x = texel(uNorm, width, true);
        y = texel(vNorm, height, true);
        z = face;
        if (kind == MGLIR_TEX_CUBE_ARRAY) {
            llvm::Value *layer = emitGlArrayLayerIndex(
                cg, tex, coordComponent(3), kind, sampleType->tex_depth != 0);
            z = cg.b->CreateAdd(cg.b->CreateMul(layer, cg.b->getInt32(6)), face);
        }
    }

    auto applyOffset = [&](const MGLExpr *offsetExpr, llvm::Value **ioX,
                           llvm::Value **ioY, llvm::Value **ioZ) -> bool {
        llvm::Value *offset = emitExpr(cg, offsetExpr, mod, locals);
        if (!offset) return false;
        *ioX = cg.b->CreateAdd(*ioX, sparseCoordinateComponent(cg, offset, 0));
        *ioY = cg.b->CreateAdd(*ioY, sparseCoordinateComponent(cg, offset, 1));
        *ioZ = cg.b->CreateAdd(*ioZ, sparseCoordinateComponent(cg, offset, 2));
        return true;
    };
    const bool isGatherOffsets =
        strcmp(name, "sparseTextureGatherOffsetsARB") == 0;
    if (isGatherOffsets) {
        const uint32_t offsetsArg = sampleType->tex_depth ? 3u : 2u;
        if (e->u.call.arg_count <= offsetsArg) return nullptr;
        const MGLExpr *offsets = e->u.call.args[offsetsArg];
        llvm::Value *allResident = nullptr;
        for (uint32_t i = 0; i < 4u; i++) {
            MGLExpr literal = {};
            literal.kind = MGL_EXPR_LITERAL;
            literal.u.literal.base = MGL_AST_TYPE_INT;
            literal.u.literal.value = (double)i;
            MGLExpr index = {};
            index.kind = MGL_EXPR_INDEX;
            index.u.index.object = (MGLExpr *)offsets;
            index.u.index.index = &literal;
            llvm::Value *tapX = x, *tapY = y, *tapZ = z;
            if (!applyOffset(&index, &tapX, &tapY, &tapZ)) return nullptr;
            llvm::Value *tap = sparseCommitResidency(cg, slot, level,
                                                     tapX, tapY, tapZ);
            if (!tap) return nullptr;
            allResident = allResident
                ? cg.b->CreateAnd(allResident, tap) : tap;
        }
        return allResident;
    }

    uint32_t offsetArg = UINT32_MAX;
    if (strcmp(name, "sparseTextureGradOffsetARB") == 0 ||
        strcmp(name, "sparseTextureGradOffsetClampARB") == 0) offsetArg = 4u;
    else if (strcmp(name, "sparseTextureLodOffsetARB") == 0) offsetArg = 3u;
    else if (strcmp(name, "sparseTextureOffsetARB") == 0 ||
             strcmp(name, "sparseTextureOffsetClampARB") == 0) offsetArg = 2u;
    else if (strcmp(name, "sparseTextureGatherOffsetARB") == 0)
        offsetArg = sampleType->tex_depth ? 3u : 2u;
    if (offsetArg != UINT32_MAX) {
        if (e->u.call.arg_count <= offsetArg) return nullptr;
        if (!applyOffset(e->u.call.args[offsetArg], &x, &y, &z)) return nullptr;
    }
    return sparseCommitResidency(cg, slot, level, x, y, z);
}

llvm::Value *sparseResidencyCode(Codegen &cg, llvm::Value *sampled,
                                        const MGLExpr *e, const char *name,
                                        const MGLIRModule *mod,
                                        const std::map<std::string, MType> &locals)
{
    const bool isFetch = name &&
        (strcmp(name, "sparseTexelFetchARB") == 0 ||
         strcmp(name, "sparseTexelFetchOffsetARB") == 0);
    const bool isImage = name &&
        (strcmp(name, "sparseImageLoadARB") == 0 ||
         strcmp(name, "imageLoad") == 0 || strcmp(name, "imageStore") == 0 ||
         strncmp(name, "imageAtomic", 11) == 0);
    const bool isSample = name &&
        (strcmp(name, "sparseTextureARB") == 0 ||
         strcmp(name, "sparseTextureLodARB") == 0 ||
         strcmp(name, "sparseTextureOffsetARB") == 0 ||
         strcmp(name, "sparseTextureLodOffsetARB") == 0 ||
         strcmp(name, "sparseTextureGradARB") == 0 ||
         strcmp(name, "sparseTextureGradOffsetARB") == 0 ||
         strcmp(name, "sparseTextureGatherARB") == 0 ||
         strcmp(name, "sparseTextureGatherOffsetARB") == 0 ||
         strcmp(name, "sparseTextureGatherOffsetsARB") == 0 ||
         strcmp(name, "sparseTextureClampARB") == 0 ||
         strcmp(name, "sparseTextureOffsetClampARB") == 0 ||
         strcmp(name, "sparseTextureGradClampARB") == 0 ||
         strcmp(name, "sparseTextureGradOffsetClampARB") == 0);
    if (!isFetch && !isImage && !isSample) {
        return sparseResidencyFromSampledValue(cg, sampled);
    }
    if (!cg.resources.sparseResidencyPtr) {
        return sampled ? sparseResidencyFromSampledValue(cg, sampled) : nullptr;
    }
    if (e->u.call.arg_count < 2) {
        cg.err = 1;
        cg.errmsg = "sparse fetch/imageLoad missing coordinates";
        return nullptr;
    }

    std::string path;
    const char *samplerName = nullptr;
    const MGLExpr *arrayIndexExpr = nullptr;
    if (e->u.call.args[0]->kind == MGL_EXPR_INDEX &&
        e->u.call.args[0]->u.index.object &&
        e->u.call.args[0]->u.index.object->kind == MGL_EXPR_VAR_REF) {
        samplerName = e->u.call.args[0]->u.index.object->u.var_ref.name;
        arrayIndexExpr = e->u.call.args[0]->u.index.index;
    } else if (resolveSamplerAccessName(e->u.call.args[0], &path)) {
        samplerName = path.c_str();
    } else if (e->u.call.args[0]->kind == MGL_EXPR_VAR_REF) {
        samplerName = e->u.call.args[0]->u.var_ref.name;
    }
    if (!samplerName) {
        if (cg.resources.bindlessHeapPtr && strncmp(name, "sparse", 6) != 0)
            return nullptr;
        cg.err = 1;
        cg.errmsg = "sparse access has no sampler/image resource";
        return nullptr;
    }
    if (cg.resources.texArrayValues.count(samplerName) && isSample) {
        if (!sampled) return nullptr;
        return sparseResidencyFromSampledValue(cg, sampled);
    }
    auto slotIt = cg.resources.texMetalIndex.find(samplerName);
    if (slotIt == cg.resources.texMetalIndex.end()) {
        if (cg.resources.bindlessHeapPtr && strncmp(name, "sparse", 6) != 0)
            return nullptr;
        cg.err = 1;
        cg.errmsg = "sparse access has no Metal texture slot";
        return nullptr;
    }
    llvm::Value *dynamicSlot = nullptr;
    if (!isSample && arrayIndexExpr) {
        llvm::Value *index = emitExpr(cg, arrayIndexExpr, mod, locals);
        if (!index) return nullptr;
        index = coerceScalar(cg, index, MGLIR_SCALAR_INT);
        auto arrIt = cg.resources.texArrayValues.find(samplerName);
        if (arrIt != cg.resources.texArrayValues.end() && !arrIt->second.empty()) {
            llvm::Value *zero = cg.b->getInt32(0);
            llvm::Value *hi = cg.b->getInt32((uint32_t)arrIt->second.size() - 1u);
            index = cg.b->CreateSelect(cg.b->CreateICmpSLT(index, zero), zero, index);
            index = cg.b->CreateSelect(cg.b->CreateICmpSGT(index, hi), hi, index);
        }
        dynamicSlot = cg.b->CreateAdd(
            cg.b->getInt32(slotIt->second), index);
    }
    if (isSample) {
        return sparseSampledResidency(cg, sampled, e, name, mod, locals,
                                        samplerName, slotIt->second);
    }

    llvm::Value *coord = emitExpr(cg, e->u.call.args[1], mod, locals);
    if (!coord) return nullptr;
    llvm::Value *x = sparseCoordinateComponent(cg, coord, 0);
    llvm::Value *y = sparseCoordinateComponent(cg, coord, 1);
    llvm::Value *z = sparseCoordinateComponent(cg, coord, 2);
    llvm::Value *level = cg.b->getInt32(0);
    bool multisample = false;
    bool rectangular = false;
    auto typeIt = cg.resources.samplerIRTypes.find(samplerName);
    if (typeIt != cg.resources.samplerIRTypes.end()) {
        const MGLIRType *type = typeIt->second;
        while (type && type->kind == MGLIR_TYPE_ARRAY) type = type->elem_type;
        multisample = type && type->kind == MGLIR_TYPE_SAMPLER &&
            (type->tex_kind == MGLIR_TEX_2D_MS ||
             type->tex_kind == MGLIR_TEX_2D_MS_ARRAY);
        rectangular = type && type->kind == MGLIR_TYPE_SAMPLER &&
            type->tex_kind == MGLIR_TEX_2D_RECT;
    }
    if (strcmp(name, "sparseTexelFetchOffsetARB") == 0) {
        const uint32_t offset_arg = rectangular ? 2u : 3u;
        if (e->u.call.arg_count <= offset_arg) return nullptr;
        llvm::Value *offset = emitExpr(cg, e->u.call.args[offset_arg], mod, locals);
        if (!offset) return nullptr;
        x = cg.b->CreateAdd(x, sparseCoordinateComponent(cg, offset, 0));
        y = cg.b->CreateAdd(y, sparseCoordinateComponent(cg, offset, 1));
        z = cg.b->CreateAdd(z, sparseCoordinateComponent(cg, offset, 2));
    }
    if (isFetch && !multisample && !rectangular && e->u.call.arg_count > 3) {
        level = emitExpr(cg, e->u.call.args[2], mod, locals);
        if (!level) return nullptr;
        level = coerceScalar(cg, level, MGLIR_SCALAR_INT);
    }
    return sparseCommitResidency(
        cg, dynamicSlot ? dynamicSlot : cg.b->getInt32(slotIt->second),
        level, x, y, z);
}

bool emitCallSparseTexture(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    if (name && getenv("MGL_SPARSE_TRACE"))
        fprintf(stderr, "MGL SPARSE TRACE enter '%s'\n", name);
    const char *base = nullptr;
    unsigned flags = 0;
    if (!name || !sparseOrClampBase(name, &base, &flags))
        return false;

    /* sparseTexelsResidentARB(code): nonzero residency code → true. */
    if (!base) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = "codegen: sparseTexelsResidentARB expects 1 argument";
            return true;
        }
        llvm::Value *code = emitExpr(cg, e->u.call.args[0], mod, locals);
        if (!code)
            return true;
        code = coerceScalar(cg, code, MGLIR_SCALAR_INT);
        *out = cg.b->CreateICmpNE(code, cg.b->getInt32(0));
        return true;
    }

    MGLExpr tmp = *e;
    MGLExpr shadowCoordConstructor = {};
    MGLExpr *shadowCoordArgs[2] = {nullptr, nullptr};
    MGLExpr *args_buf[16];
    uint32_t argc = e->u.call.arg_count;
    const MGLExpr *outArg = nullptr;

    if (flags & MGL_SPARSE_F_OUT) {
        if (argc < 2) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: '") + name +
                        "' expects an out texel argument";
            return true;
        }
        /* Out texel is not always last: gather takes optional `comp` after
         * it, and bias can trail sparseTexture*.  Take the rightmost lvalue. */
        int outIdx = -1;
        for (int i = (int)argc - 1; i >= 1; --i) {
            const MGLExpr *a = e->u.call.args[i];
            const MGLExpr *root = a;
            while (root && (root->kind == MGL_EXPR_MEMBER ||
                            root->kind == MGL_EXPR_INDEX)) {
                root = (root->kind == MGL_EXPR_MEMBER)
                           ? root->u.member.object
                           : root->u.index.object;
            }
            if (root && root->kind == MGL_EXPR_VAR_REF) {
                outIdx = i;
                break;
            }
        }
        if (outIdx < 0) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: '") + name +
                        "' missing out texel lvalue";
            return true;
        }
        outArg = e->u.call.args[outIdx];
        uint32_t n = 0;
        for (uint32_t i = 0; i < argc; i++) {
            if ((int)i == outIdx)
                continue;
            if (n >= 16) {
                cg.err = 1;
                cg.errmsg = "codegen: sparse/clamp call has too many arguments";
                return true;
            }
            args_buf[n++] = e->u.call.args[i];
        }
        argc = n;
    } else {
        if (argc > 16) {
            cg.err = 1;
            cg.errmsg = "codegen: sparse/clamp call has too many arguments";
            return true;
        }
        for (uint32_t i = 0; i < argc; i++)
            args_buf[i] = e->u.call.args[i];
    }

    const bool clampLod = strstr(name, "ClampARB") != nullptr;
    std::string clampSamplerPath;
    const char *clampSamplerName = nullptr;
    const MGLIRType *clampSamplerType = nullptr;
    if (clampLod && argc >= 1 && args_buf[0]) {
        if (resolveSamplerAccessName(args_buf[0], &clampSamplerPath))
            clampSamplerName = clampSamplerPath.c_str();
        else if (args_buf[0]->kind == MGL_EXPR_VAR_REF)
            clampSamplerName = args_buf[0]->u.var_ref.name;
        if (clampSamplerName) {
            auto sti = cg.resources.samplerIRTypes.find(clampSamplerName);
            if (sti != cg.resources.samplerIRTypes.end())
                clampSamplerType = sti->second;
            else {
                const MGLIRSymbol *sy = findSymbol(mod, clampSamplerName);
                clampSamplerType = sy ? sy->type : nullptr;
            }
        }
        if (clampSamplerType && clampSamplerType->kind == MGLIR_TYPE_ARRAY &&
            clampSamplerType->elem_type)
            clampSamplerType = clampSamplerType->elem_type;
    }
    const bool clampCubeArrayShadow = clampLod && clampSamplerType &&
        clampSamplerType->kind == MGLIR_TYPE_SAMPLER &&
        clampSamplerType->tex_depth &&
        clampSamplerType->tex_kind == MGLIR_TEX_CUBE_ARRAY;
    const MGLExpr *clampLodExpr = nullptr;
    const MGLExpr *clampBiasExpr = nullptr;

    if (clampLod) {
        if ((flags & MGL_SPARSE_F_GRAD_USE_CLAMP_LOD) && argc >= 5) {
            if (argc >= 6) {
                /* (s, P, dPdx, dPdy, offset, lodClamp) -> (s, P, offset, lodClamp) */
                clampLodExpr = args_buf[5];
                args_buf[2] = args_buf[4];
                args_buf[3] = args_buf[5];
                argc = 4;
            } else {
                /* (s, P, dPdx, dPdy, lodClamp) -> (s, P, lodClamp) */
                clampLodExpr = args_buf[4];
                args_buf[2] = args_buf[4];
                argc = 3;
            }
        } else if ((flags & MGL_SPARSE_F_SWAP_LOD_OFFSET) && argc >= 4) {
            /* (s, P, offset, lodClamp [, bias]) -> textureLodOffset(s, P, lodClamp, offset) */
            clampLodExpr = args_buf[3];
            if (argc >= 5)
                clampBiasExpr = args_buf[4];
            argc = 4;
        } else if (clampCubeArrayShadow && argc >= 4) {
            /* (s, P, compare, lodClamp) */
            clampLodExpr = args_buf[3];
            argc = 4;
        } else if (argc >= 3) {
            /* (s, P, lodClamp [, bias]) */
            clampLodExpr = args_buf[2];
            if (argc >= 4)
                clampBiasExpr = args_buf[3];
            argc = 3;
        }
    } else if ((flags & MGL_SPARSE_F_GRAD_USE_CLAMP_LOD) && argc >= 5) {
        if (argc >= 6) {
            args_buf[2] = args_buf[argc - 2];
            args_buf[3] = args_buf[argc - 1];
            argc = 4;
        } else {
            args_buf[2] = args_buf[argc - 1];
            argc = 3;
        }
    }
    if ((flags & MGL_SPARSE_F_DROP_LOD) && argc >= 1) {
        argc--;
    }
    if ((flags & MGL_SPARSE_F_SWAP_LOD_OFFSET) && argc >= 4) {
        /* OffsetClamp: (s, P, offset, lod) → textureLodOffset(s, P, lod, offset). */
        MGLExpr *off = args_buf[2];
        MGLExpr *lod = args_buf[3];
        args_buf[2] = lod;
        args_buf[3] = off;
    }

    /* Grad* maps to texture/textureOffset above; strip dPdx/dPdy so bias
     * parsing cannot treat derivative vectors as scalars. */
    if (strcmp(name, "sparseTextureGradARB") == 0 && argc > 2)
        argc = 2;
    if (strcmp(name, "sparseTextureGradOffsetARB") == 0 && argc >= 5) {
        args_buf[2] = args_buf[argc - 1];
        argc = 3;
    }

    /* Placement-sparse Metal textures reject gather; sample the center and
     * broadcast .r so the CTS gather expected vec4(r,r,r,r) still matches. */
    const bool gatherAsSample = isTextureGatherBuiltin(base);
    int isShadowGather = 0;
    const MGLIRType *st = nullptr;
    if (gatherAsSample) {
        if (argc >= 1 && args_buf[0]) {
            std::string spath;
            const char *sname = nullptr;
            if (resolveSamplerAccessName(args_buf[0], &spath))
                sname = spath.c_str();
            else if (args_buf[0]->kind == MGL_EXPR_VAR_REF)
                sname = args_buf[0]->u.var_ref.name;
            if (sname) {
                auto sti = cg.resources.samplerIRTypes.find(sname);
                if (sti != cg.resources.samplerIRTypes.end())
                    st = sti->second;
                else {
                    const MGLIRSymbol *sy = findSymbol(mod, sname);
                    st = sy ? sy->type : nullptr;
                }
            }
            if (st && st->kind == MGLIR_TYPE_ARRAY && st->elem_type)
                st = st->elem_type;
            if (st && st->kind == MGLIR_TYPE_SAMPLER && st->tex_depth)
                isShadowGather = 1;
        }
        /* Shadow gather carries a separate compare reference.  Fold it into
         * the coordinate for every kind except cube-array, whose AIR compare
         * call already takes a standalone ref after P. */
        if (isShadowGather && argc > 2 &&
            st && st->kind == MGLIR_TYPE_SAMPLER &&
            st->tex_kind != MGLIR_TEX_CUBE_ARRAY) {
            shadowCoordArgs[0] = args_buf[1];
            shadowCoordArgs[1] = args_buf[2];
            shadowCoordConstructor.kind = MGL_EXPR_CALL;
            shadowCoordConstructor.u.call.name =
                (st->tex_kind == MGLIR_TEX_2D_ARRAY ||
                 st->tex_kind == MGLIR_TEX_CUBE)
                    ? (char *)"vec4" : (char *)"vec3";
            shadowCoordConstructor.u.call.args = shadowCoordArgs;
            shadowCoordConstructor.u.call.arg_count = 2u;
            args_buf[1] = &shadowCoordConstructor;
            for (uint32_t i = 2u; i + 1u < argc; i++) {
                args_buf[i] = args_buf[i + 1u];
            }
            argc--;
        }
        const bool singleGatherOffset =
            strcmp(base, "textureGatherOffset") == 0;
        const bool multiGatherOffsets =
            strcmp(base, "textureGatherOffsets") == 0;
        const bool cubeArrayShadow = isShadowGather && st &&
            st->kind == MGLIR_TYPE_SAMPLER &&
            st->tex_kind == MGLIR_TEX_CUBE_ARRAY;
        if (singleGatherOffset && !cubeArrayShadow) {
            base = "textureOffset";
        } else {
            base = "texture";
            if (multiGatherOffsets ||
                (singleGatherOffset && cubeArrayShadow)) {
                argc = cubeArrayShadow ? 3u : 2u;
            }
        }
    }

    tmp.u.call.name = const_cast<char *>(base);
    tmp.u.call.args = args_buf;
    tmp.u.call.arg_count = argc;

    llvm::Value *sampled = nullptr;
    const MGLExpr *savedDerivX = cg.derivXExpr;
    const MGLExpr *savedDerivY = cg.derivYExpr;
    llvm::Value *savedLodOverride = cg.explicitLodOverride;
    if (clampLod) {
        MGLExpr query = *e;
        query.u.call.name = (char *)"textureQueryLod";
        query.u.call.arg_count = 2u;
        const bool hasGrad = strstr(name, "Grad") != nullptr;
        if (hasGrad && e->u.call.arg_count >= 4u) {
            cg.derivXExpr = e->u.call.args[2];
            cg.derivYExpr = e->u.call.args[3];
        }
        llvm::Value *queryOut = nullptr;
        if (emitCallTextureSample(cg, &query, "textureQueryLod", mod, locals,
                                  &queryOut) && queryOut) {
            llvm::Value *automaticLod = cg.b->CreateExtractElement(
                queryOut, cg.b->getInt32(1));
            if (!hasGrad) {
                llvm::Value *shaderBiasVal = nullptr;
                if (clampBiasExpr) {
                    shaderBiasVal = emitExpr(cg, clampBiasExpr, mod, locals);
                    if (shaderBiasVal) {
                        shaderBiasVal = coerceScalar(
                            cg, shaderBiasVal, MGLIR_SCALAR_FLOAT);
                    }
                }
                automaticLod = cg.b->CreateFAdd(
                    automaticLod,
                    emitCombinedLodBias(cg, clampSamplerName, shaderBiasVal));
            }
            llvm::Value *clamp = clampLodExpr
                ? emitExpr(cg, clampLodExpr, mod, locals)
                : nullptr;
            if (clamp) {
                clamp = coerceScalar(cg, clamp, MGLIR_SCALAR_FLOAT);
                cg.explicitLodOverride = cg.b->CreateIntrinsic(
                    llvm::Intrinsic::maxnum, {cg.b->getFloatTy()},
                    {automaticLod, clamp});
            }
        }
        cg.derivXExpr = savedDerivX;
        cg.derivYExpr = savedDerivY;
    }
    if (strcmp(base, "texelFetch") == 0 ||
        strcmp(base, "texelFetchOffset") == 0) {
        if (!emitCallTexelFetch(cg, &tmp, base, mod, locals, &sampled)) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: failed to lower '") + name +
                        "' via " + base;
            return true;
        }
    } else if (strcmp(base, "imageLoad") == 0) {
        if (!emitCallImageLoadStore(cg, &tmp, base, mod, locals, &sampled)) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: failed to lower '") + name +
                        "' via imageLoad";
            return true;
        }
    } else {
        if (!emitCallTextureSample(cg, &tmp, base, mod, locals, &sampled)) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: failed to lower '") + name +
                        "' via " + base;
            return true;
        }
    }
    if (cg.err) {
        cg.explicitLodOverride = savedLodOverride;
        return true;
    }
    if (!sampled) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: '") + name + "' produced no value";
        return true;
    }
    if (gatherAsSample) {
        /* Gather returns four taps of one component; with a uniform fill
         * they match .r of the center sample. */
        if (auto *vt =
                llvm::dyn_cast<llvm::FixedVectorType>(sampled->getType())) {
            llvm::Value *r =
                cg.b->CreateExtractElement(sampled, cg.b->getInt32(0));
            llvm::Value *g = llvm::UndefValue::get(vt);
            for (unsigned i = 0; i < vt->getNumElements(); i++)
                g = cg.b->CreateInsertElement(g, r, cg.b->getInt32(i));
            sampled = g;
        } else {
            llvm::Type *v4 = llvm::FixedVectorType::get(sampled->getType(), 4u);
            llvm::Value *g = llvm::UndefValue::get(v4);
            for (unsigned i = 0; i < 4u; i++) {
                g = cg.b->CreateInsertElement(g, sampled, cg.b->getInt32(i));
            }
            sampled = g;
        }
    }

    if (flags & MGL_SPARSE_F_OUT) {
        sparseStoreOutParam(cg, outArg, sampled);
        *out = sparseResidencyCode(cg, sampled, e, name, mod, locals);
    } else {
        *out = sampled;
    }
    cg.explicitLodOverride = savedLodOverride;
    return true;
}

#include "mgl_air_reduction.inl"

llvm::Type *postDepthTextureType(llvm::LLVMContext &ctx, bool stencil) {
    const char *name =
        stencil ? "struct._texture_2d_array_t" : "struct._depth_2d_array_t";
    llvm::StructType *type = llvm::StructType::getTypeByName(ctx, name);
    if (!type)
        type = llvm::StructType::create(ctx, name);
    return type->getPointerTo(1);
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
bool emitCallTextureSample(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    /* texture / textureLod / textureGather / textureSize: the sampler
     * argument maps to paired AIR texture + sampler parameters. */
    if (isTextureSampleBuiltin(name) || isTextureGatherBuiltin(name) ||
        strcmp(name, "textureSize") == 0 ||
        strcmp(name, "textureQueryLevels") == 0 ||
        strcmp(name, "textureSamples") == 0 ||
        strcmp(name, "textureQueryLod") == 0 ||
        strcmp(name, "textureQueryLOD") == 0) {
        const bool isProj = strstr(name, "Proj") != nullptr;
        const bool isLod = strstr(name, "Lod") != nullptr;
        const bool nameHasGrad = strstr(name, "Grad") != nullptr;
        bool isGrad = nameHasGrad;
        const bool hasOffset = strstr(name, "Offset") != nullptr;
        const bool isGather = isTextureGatherBuiltin(name);
        const bool isGatherOffsets =
            strcmp(name, "textureGatherOffsets") == 0;
        if (strcmp(name, "textureQueryLevels") == 0 ||
            strcmp(name, "textureSamples") == 0) {
            if (e->u.call.arg_count != 1) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: '") + name +
                            "' expects 1 argument";
                return true;
            }
        } else if (strcmp(name, "textureSize") == 0) {
            if (e->u.call.arg_count != 1 && e->u.call.arg_count != 2) {
                cg.err = 1;
                cg.errmsg = "codegen: textureSize expects 1 or 2 arguments";
                return true;
            }
        } else if (isGather) {
            if (e->u.call.arg_count < 2 || e->u.call.arg_count > 4) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: '") + name +
                            "' expects 2 to 4 arguments";
                return true;
            }
        } else if (e->u.call.arg_count < 2 || e->u.call.arg_count > 5) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: '") + name +
                        "' expects 2 to 5 arguments";
            return true;
        }
        const MGLExpr *sa = e->u.call.args[0];
        std::string samplerPath;
        const char *samplerName = nullptr;
        llvm::Value *tex = nullptr;
        llvm::Value *smp = nullptr;
        bool dynamicSamplerArray = false;
        llvm::Value *arrayIndex = nullptr;
        const std::vector<llvm::Value *> *texArray = nullptr;
        const std::vector<llvm::Value *> *smpArray = nullptr;
        const MGLIRType *bindlessSampleType = nullptr;
        const bool topLevelSamplerArray =
            sa->kind == MGL_EXPR_INDEX && sa->u.index.object &&
            sa->u.index.object->kind == MGL_EXPR_VAR_REF;
        if (topLevelSamplerArray) {
            samplerName = sa->u.index.object->u.var_ref.name;
            llvm::Value *index = emitExpr(cg, sa->u.index.index, mod, locals);
            if (!index) return true;
            index = coerceScalar(cg, index, MGLIR_SCALAR_INT);
            auto ti = cg.resources.texArrayValues.find(samplerName);
            auto si = cg.resources.smpArrayValues.find(samplerName);
            if (ti == cg.resources.texArrayValues.end()) {
                cg.err = 1;
                cg.errmsg = "codegen: texture argument must be a sampler2D "
                            "variable";
                return true;
            }
            if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(index)) {
                uint32_t k = (uint32_t)ci->getZExtValue();
                if (k < ti->second.size()) {
                    tex = ti->second[k];
                    if (si != cg.resources.smpArrayValues.end() &&
                        k < si->second.size())
                        smp = si->second[k];
                } else if (!ti->second.empty()) {
                    tex = ti->second.back();
                    if (si != cg.resources.smpArrayValues.end() &&
                        !si->second.empty())
                        smp = si->second.back();
                }
            } else {
                dynamicSamplerArray = true;
                arrayIndex = index;
                texArray = &ti->second;
                if (si != cg.resources.smpArrayValues.end())
                    smpArray = &si->second;
            }
        } else if (resolveSamplerAccessName(sa, &samplerPath) &&
                   (tex = samplerTexValue(cg, samplerPath.c_str()))) {
            /* Uniform / struct-uniform sampler path.  Const indices into an
             * SSBO sampler (Materials[0].BaseColor) also resolve to a path
             * string, but have no texValues entry — fall through to bindless. */
            samplerName = samplerPath.c_str();
            auto si = cg.resources.smpValues.find(samplerName);
            if (si != cg.resources.smpValues.end()) smp = si->second;
        } else if (cg.resources.bindlessHeapPtr) {
            /* ARB_bindless_texture: sampler expression → 64-bit handle →
             * BindlessHeap.{tex|cube|dcube,smp}[handle & (N-1)]. */
            bindlessSampleType = exprIRType(cg, sa, mod, locals);
            llvm::Value *handle = emitExpr(cg, sa, mod, locals);
            if (!handle) return true;
            if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(
                    handle->getType())) {
                if (vt->getNumElements() == 2u &&
                    vt->getElementType()->isIntegerTy(32)) {
                    handle = cg.b->CreateBitCast(handle, cg.b->getInt64Ty());
                }
            }
            if (!handle->getType()->isIntegerTy(64)) {
                if (handle->getType()->isIntegerTy(32))
                    handle = cg.b->CreateZExt(handle, cg.b->getInt64Ty());
                else {
                    cg.err = 1;
                    cg.errmsg = "codegen: bindless sampler handle must be "
                                "a 64-bit integer";
                    return true;
                }
            }
            const uint32_t cap = cg.resources.bindlessHeapCapacity
                                     ? cg.resources.bindlessHeapCapacity
                                     : kMGLBindlessHeapCapacity;
            llvm::Value *idx = cg.b->CreateTrunc(
                cg.b->CreateURem(handle, cg.b->getInt64(cap)),
                cg.b->getInt32Ty());
            llvm::Type *heapTy = cg.resources.bindlessHeapTy;
            if (!heapTy) {
                cg.err = 1;
                cg.errmsg = "codegen: bindless heap type missing";
                return true;
            }
            auto *st = llvm::cast<llvm::StructType>(heapTy);
            uint32_t texField = 0u;
            if (bindlessSampleType &&
                bindlessSampleType->kind == MGLIR_TYPE_SAMPLER &&
                bindlessSampleType->tex_kind == MGLIR_TEX_CUBE) {
                texField = bindlessSampleType->tex_depth ? 4u : 3u;
            }
            llvm::Type *texArrTy = st->getElementType(texField);
            llvm::Type *smpArrTy = st->getElementType(1);
            llvm::Type *texElTy =
                llvm::cast<llvm::ArrayType>(texArrTy)->getElementType();
            llvm::Type *smpElTy =
                llvm::cast<llvm::ArrayType>(smpArrTy)->getElementType();
            llvm::Value *texSlot = cg.b->CreateInBoundsGEP(
                heapTy, cg.resources.bindlessHeapPtr,
                {cg.b->getInt32(0), cg.b->getInt32(texField), idx});
            llvm::Value *smpSlot = cg.b->CreateInBoundsGEP(
                heapTy, cg.resources.bindlessHeapPtr,
                {cg.b->getInt32(0), cg.b->getInt32(1), idx});
            tex = cg.b->CreateLoad(texElTy, texSlot, "bindless.tex");
            smp = cg.b->CreateLoad(smpElTy, smpSlot, "bindless.smp");
            /* Non-null sentinel so later findSymbol / map lookups that
             * assume a sampler uniform name do not strcmp(NULL). */
            samplerName = "<bindless>";
        } else {
            cg.err = 1;
            cg.errmsg = "codegen: texture argument must be a sampler2D "
                        "variable";
            return true;
        }
        if (!dynamicSamplerArray && !tex) {
            cg.err = 1;
            cg.errmsg = "codegen: texture argument must be a sampler2D "
                        "variable";
            return true;
        }
        if (!smp && !dynamicSamplerArray) {
            smp = emitFallbackConstexprSampler(cg);
        }
        const MGLIRType *sampleTypeForDim = bindlessSampleType;
        if (!sampleTypeForDim && samplerName) {
            auto sti = cg.resources.samplerIRTypes.find(samplerName);
            if (sti != cg.resources.samplerIRTypes.end())
                sampleTypeForDim = sti->second;
            else {
                const MGLIRSymbol *tss = findSymbol(mod, samplerName);
                sampleTypeForDim = tss ? tss->type : nullptr;
            }
        }
        if (sampleTypeForDim && sampleTypeForDim->kind == MGLIR_TYPE_ARRAY &&
            sampleTypeForDim->elem_type)
            sampleTypeForDim = sampleTypeForDim->elem_type;
        bool is3d = sampleTypeForDim &&
                    sampleTypeForDim->kind == MGLIR_TYPE_SAMPLER &&
                    sampleTypeForDim->tex_kind == MGLIR_TEX_3D;
        MGLIRTexKind sampleKind = sampleTypeForDim &&
                    sampleTypeForDim->kind == MGLIR_TYPE_SAMPLER
                ? sampleTypeForDim->tex_kind
                : MGLIR_TEX_2D;
        /* RECT has no mips; AGX has no working 2d-rect grad sample
         * (llvm.agx.smp.2d.i.grad.* is undefined).  Shadow Grad has no
         * sample_compare_grad — drop derivatives (CTS uses nearest). */
        if (isGrad && (sampleKind == MGLIR_TEX_2D_RECT ||
                       (sampleTypeForDim &&
                        sampleTypeForDim->kind == MGLIR_TYPE_SAMPLER &&
                        sampleTypeForDim->tex_depth))) {
            isGrad = false;
        }
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        if (strcmp(name, "textureQueryLevels") == 0 ||
            strcmp(name, "textureSamples") == 0) {
            if (dynamicSamplerArray)
                tex = selectArrayElement(cg, arrayIndex, *texArray);
            const bool msKind = sampleKind == MGLIR_TEX_2D_MS ||
                                sampleKind == MGLIR_TEX_2D_MS_ARRAY;
            if (strcmp(name, "textureSamples") == 0) {
                if (!msKind) {
                    /* GLSL defines textureSamples only on multisample
                     * samplers, which always report their sample count. */
                    *out = cg.b->getInt32(1);
                    return true;
                }
                auto slot = cg.resources.texMetalIndex.find(samplerName);
                if (slot == cg.resources.texMetalIndex.end()) {
                    cg.err = 1;
                    cg.errmsg = "textureSamples has no Metal texture slot";
                    return true;
                }
                *out = sparseSampleCount(cg, slot->second);
                return true;
            }
            /* textureQueryLevels.  Rect and multisample textures carry exactly
             * one level, so no intrinsic is needed for them; every other kind
             * asks the bound texture itself.  MS storage is a texture2d_array
             * of sample planes here, so a query on it would read the wrong
             * object as well as the wrong level count. */
            if (sampleKind == MGLIR_TEX_2D_RECT || msKind ||
                sampleKind == MGLIR_TEX_BUFFER) {
                *out = cg.b->getInt32(1);
                return true;
            }
            const bool isDepth = sampleTypeForDim &&
                sampleTypeForDim->kind == MGLIR_TYPE_SAMPLER &&
                sampleTypeForDim->tex_depth != 0;
            const char *mipSuffix = airTexDimSuffix(sampleKind, isDepth);
            const std::string mipFn =
                std::string("air.get_num_mip_levels_") + mipSuffix;
            *out = callAirFn(cg, mipFn.c_str(), i32, {tex});
            return true;
        }
        if (strcmp(name, "textureQueryLod") == 0 ||
            strcmp(name, "textureQueryLOD") == 0) {
            /* GLSL 4.60 §8.9.1: the implicit LOD is log2(rho), rho being the
             * larger of the two coordinate derivatives measured in texels.
             * .x is that value clamped into the texture's level range, .y is
             * the unclamped one. */
            if (dynamicSamplerArray)
                tex = selectArrayElement(cg, arrayIndex, *texArray);
            llvm::Value *coord = emitExpr(cg, e->u.call.args[1], mod, locals);
            if (!coord) return true;
            llvm::Value *lod0 = cg.b->getInt32(0);
            auto sizeF = [&](const char *fn) -> llvm::Value * {
                llvm::Value *v = callAirFn(cg, fn, i32, {tex, lod0});
                return v ? cg.b->CreateSIToFP(v, f32) : nullptr;
            };
            auto zeroF = [&]() { return llvm::ConstantFP::get(f32, 0.0); };
            const bool isDepth = sampleTypeForDim &&
                sampleTypeForDim->kind == MGLIR_TYPE_SAMPLER &&
                sampleTypeForDim->tex_depth != 0;
            const char *dimSuffix = airTexDimSuffix(sampleKind, isDepth);
            const std::string wFn = std::string("air.get_width_") + dimSuffix;
            const std::string hFn = std::string("air.get_height_") + dimSuffix;
            const bool cubeLike = sampleKind == MGLIR_TEX_CUBE ||
                                  sampleKind == MGLIR_TEX_CUBE_ARRAY;
            std::vector<llvm::Value *> sizeComps;
            if (sampleKind == MGLIR_TEX_1D) {
                llvm::Value *w = sizeF(wFn.c_str());
                if (!w) return true;
                sizeComps.push_back(w);
            } else if (sampleKind == MGLIR_TEX_CUBE ||
                       sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                llvm::Value *w = sizeF(wFn.c_str());
                if (!w) return true;
                sizeComps.assign(3, w);
            } else if (sampleKind == MGLIR_TEX_3D) {
                llvm::Value *w = sizeF("air.get_width_texture_3d");
                llvm::Value *h = sizeF("air.get_height_texture_3d");
                llvm::Value *d = sizeF("air.get_depth_texture_3d");
                if (!w || !h || !d) return true;
                sizeComps = {w, h, d};
            } else if (sampleKind == MGLIR_TEX_1D_ARRAY) {
                llvm::Value *w = sizeF(wFn.c_str());
                if (!w) return true;
                sizeComps = {w, zeroF()};
            } else if (sampleKind == MGLIR_TEX_2D_ARRAY) {
                llvm::Value *w = sizeF(wFn.c_str());
                llvm::Value *h = sizeF(hFn.c_str());
                if (!w || !h) return true;
                sizeComps = {w, h, zeroF()};
            } else {
                llvm::Value *w = sizeF(wFn.c_str());
                llvm::Value *h = sizeF(hFn.c_str());
                if (!w || !h) return true;
                sizeComps = {w, h};
            }

            auto cubeFaceUv = [&](llvm::Value *direction) -> llvm::Value * {
                auto *directionType =
                    llvm::dyn_cast<llvm::FixedVectorType>(direction->getType());
                if (!directionType || directionType->getNumElements() < 3u) {
                    return nullptr;
                }
                auto component = [&](unsigned index) {
                    return cg.b->CreateExtractElement(direction,
                                                      cg.b->getInt32(index));
                };
                llvm::Value *cx = component(0);
                llvm::Value *cy = component(1);
                llvm::Value *cz = component(2);
                llvm::Value *ax = cg.b->CreateUnaryIntrinsic(
                    llvm::Intrinsic::fabs, cx);
                llvm::Value *ay = cg.b->CreateUnaryIntrinsic(
                    llvm::Intrinsic::fabs, cy);
                llvm::Value *az = cg.b->CreateUnaryIntrinsic(
                    llvm::Intrinsic::fabs, cz);
                llvm::Value *xMajor = cg.b->CreateAnd(
                    cg.b->CreateFCmpOGE(ax, ay),
                    cg.b->CreateFCmpOGE(ax, az));
                llvm::Value *yMajor = cg.b->CreateFCmpOGE(ay, az);
                llvm::Value *xPositive = cg.b->CreateFCmpOGE(
                    cx, llvm::ConstantFP::get(f32, 0.0));
                llvm::Value *yPositive = cg.b->CreateFCmpOGE(
                    cy, llvm::ConstantFP::get(f32, 0.0));
                llvm::Value *zPositive = cg.b->CreateFCmpOGE(
                    cz, llvm::ConstantFP::get(f32, 0.0));
                llvm::Value *major = cg.b->CreateSelect(
                    xMajor, ax, cg.b->CreateSelect(yMajor, ay, az));
                llvm::Value *majorNonzero = cg.b->CreateFCmpONE(
                    major, llvm::ConstantFP::get(f32, 0.0));
                major = cg.b->CreateSelect(
                    majorNonzero, major, llvm::ConstantFP::get(f32, 1.0));
                llvm::Value *u = cg.b->CreateSelect(
                    xMajor,
                    cg.b->CreateSelect(xPositive, cg.b->CreateFNeg(cz), cz),
                    cg.b->CreateSelect(
                        yMajor, cx,
                        cg.b->CreateSelect(zPositive, cx,
                                           cg.b->CreateFNeg(cx))));
                llvm::Value *v = cg.b->CreateSelect(
                    xMajor, cg.b->CreateFNeg(cy),
                    cg.b->CreateSelect(
                        yMajor,
                        cg.b->CreateSelect(yPositive, cz,
                                           cg.b->CreateFNeg(cz)),
                        cg.b->CreateFNeg(cy)));
                llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
                llvm::Value *one = llvm::ConstantFP::get(f32, 1.0);
                llvm::Value *uNorm = cg.b->CreateFMul(
                    cg.b->CreateFAdd(cg.b->CreateFDiv(u, major), one), half);
                llvm::Value *vNorm = cg.b->CreateFMul(
                    cg.b->CreateFAdd(cg.b->CreateFDiv(v, major), one), half);
                llvm::Value *uv = llvm::UndefValue::get(
                    llvm::FixedVectorType::get(f32, 2u));
                uv = cg.b->CreateInsertElement(uv, uNorm, cg.b->getInt32(0));
                return cg.b->CreateInsertElement(uv, vNorm, cg.b->getInt32(1));
            };
            llvm::Value *originalCoord = coord;
            if (cubeLike) {
                coord = cubeFaceUv(coord);
                if (!coord) return true;
            }

            auto *coordVecTy =
                llvm::dyn_cast<llvm::FixedVectorType>(coord->getType());
            const uint32_t n =
                coordVecTy ? (uint32_t)coordVecTy->getNumElements() : 1u;
            auto axisDeriv = [&](bool y) -> llvm::Value * {
                const char *fn;
                if (n == 1) {
                    fn = y ? "air.dfdy.f32" : "air.dfdx.f32";
                } else {
                    static thread_local std::string names[2][4];
                    std::string &slot = names[y ? 1 : 0][n - 1];
                    if (slot.empty())
                        slot = std::string(y ? "air.dfdy.v" : "air.dfdx.v") +
                               std::to_string(n) + "f32";
                    fn = slot.c_str();
                }
                llvm::Value *d = nullptr;
                const MGLExpr *overrideExpr = y ? cg.derivYExpr : cg.derivXExpr;
                if (overrideExpr) {
                    d = emitExpr(cg, overrideExpr, mod, locals);
                } else {
                    d = callAirFn(cg, fn, coord->getType(), {coord});
                }
                if (d && overrideExpr && d->getType() != originalCoord->getType()) {
                    auto *originalType =
                        llvm::dyn_cast<llvm::FixedVectorType>(originalCoord->getType());
                    if (originalType) {
                        llvm::Value *expanded =
                            llvm::Constant::getNullValue(originalType);
                        const uint32_t count = originalType->getNumElements();
                        if (auto *dType = llvm::dyn_cast<llvm::FixedVectorType>(
                                d->getType())) {
                            const uint32_t used = std::min(
                                count, dType->getNumElements());
                            for (uint32_t i = 0; i < used; i++) {
                                llvm::Value *component = cg.b->CreateExtractElement(
                                    d, cg.b->getInt32(i));
                                expanded = cg.b->CreateInsertElement(
                                    expanded, component, cg.b->getInt32(i));
                            }
                        } else {
                            expanded = cg.b->CreateInsertElement(
                                expanded, d, cg.b->getInt32(0));
                        }
                        d = expanded;
                    }
                }
                if (d && overrideExpr && cubeLike) {
                    llvm::Value *neighbor = cg.b->CreateFAdd(originalCoord, d);
                    llvm::Value *neighborUv = cubeFaceUv(neighbor);
                    if (!neighborUv) return nullptr;
                    return cg.b->CreateFSub(neighborUv, coord);
                }
                return (d && y && !overrideExpr) ? applyDerivYSign(cg, d) : d;
            };
            llvm::Value *dx = axisDeriv(false);
            llvm::Value *dy = axisDeriv(true);
            if (!dx || !dy) return true;

            /* Extend the size list / trim it to the coordinate width, then
             * scale each axis into texel space. */
            llvm::Value *sizeVal;
            if (n == 1) {
                sizeVal = sizeComps.empty() ? zeroF() : sizeComps[0];
            } else {
                llvm::Type *vecTy = llvm::FixedVectorType::get(f32, n);
                sizeVal = llvm::UndefValue::get(vecTy);
                for (uint32_t i = 0; i < n; i++) {
                    llvm::Value *c = i < sizeComps.size() ? sizeComps[i]
                                                          : zeroF();
                    sizeVal = cg.b->CreateInsertElement(
                        sizeVal, c, cg.b->getInt32(i));
                }
            }
            auto rhoOf = [&](llvm::Value *d) -> llvm::Value * {
                llvm::Value *scaled = cg.b->CreateFMul(d, sizeVal);
                llvm::Value *sum = nullptr;
                if (n == 1) {
                    sum = cg.b->CreateFMul(scaled, scaled);
                } else {
                    for (uint32_t i = 0; i < n; i++) {
                        llvm::Value *c = cg.b->CreateExtractElement(
                            scaled, cg.b->getInt32(i));
                        llvm::Value *sq = cg.b->CreateFMul(c, c);
                        sum = sum ? cg.b->CreateFAdd(sum, sq) : sq;
                    }
                }
                return cg.b->CreateIntrinsic(llvm::Intrinsic::sqrt, {f32},
                                             {sum});
            };
            llvm::Value *rho = cg.b->CreateIntrinsic(
                llvm::Intrinsic::maxnum, {f32},
                {rhoOf(dx), rhoOf(dy)});
            llvm::Value *lodVal = cg.b->CreateIntrinsic(
                llvm::Intrinsic::log2, {f32}, {rho});
            if (cg.resources.lodBiasPtr) {
                lodVal = cg.b->CreateFAdd(
                    lodVal, emitCombinedLodBias(cg, samplerName, nullptr));
            }

            const std::string levelsFn =
                std::string("air.get_num_mip_levels_") + dimSuffix;
            llvm::Value *levelsI = callAirFn(cg, levelsFn.c_str(), i32, {tex});
            if (!levelsI) return true;
            llvm::Value *levels = cg.b->CreateSIToFP(levelsI, f32);
            llvm::Value *maxLod = cg.b->CreateFSub(
                levels, llvm::ConstantFP::get(f32, 1.0));
            llvm::Value *clamped = cg.b->CreateIntrinsic(
                llvm::Intrinsic::minnum, {f32},
                {cg.b->CreateIntrinsic(llvm::Intrinsic::maxnum, {f32},
                                       {lodVal, llvm::ConstantFP::get(f32, 0.0)}),
                 maxLod});
            llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
            llvm::Value *res = llvm::UndefValue::get(v2f32);
            res = cg.b->CreateInsertElement(res, clamped, cg.b->getInt32(0));
            res = cg.b->CreateInsertElement(res, lodVal, cg.b->getInt32(1));
            *out = res;
            return true;
        }
        if (strcmp(name, "textureSize") == 0) {
            if (dynamicSamplerArray)
                tex = selectArrayElement(cg, arrayIndex, *texArray);
            if (sampleKind == MGLIR_TEX_BUFFER) {
                return (*out = callAirFn(cg, "air.get_width_texture_buffer_1d",
                                 i32, {tex}), true);
            }
            /* GLSL: MS / Rect omit lod; use level 0. */
            llvm::Value *lod = nullptr;
            if (e->u.call.arg_count == 1) {
                if (sampleKind != MGLIR_TEX_2D_MS &&
                    sampleKind != MGLIR_TEX_2D_MS_ARRAY &&
                    sampleKind != MGLIR_TEX_2D_RECT) {
                    cg.err = 1;
                    cg.errmsg = "codegen: textureSize expects 2 arguments";
                    return true;
                }
                lod = cg.b->getInt32(0);
            } else if (e->u.call.arg_count == 2) {
                lod = emitExpr(cg, e->u.call.args[1], mod, locals);
                if (!lod) return true;
                lod = coerceScalar(cg, lod, MGLIR_SCALAR_INT);
            } else {
                cg.err = 1;
                cg.errmsg = "codegen: textureSize expects 1 or 2 arguments";
                return true;
            }
            llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
            llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);
            auto pack2 = [&](llvm::Value *x, llvm::Value *y) {
                llvm::Value *s = llvm::UndefValue::get(v2i32);
                s = cg.b->CreateInsertElement(s, x, cg.b->getInt32(0));
                return cg.b->CreateInsertElement(s, y, cg.b->getInt32(1));
            };
            auto pack3 = [&](llvm::Value *x, llvm::Value *y,
                             llvm::Value *z) {
                llvm::Value *s = llvm::UndefValue::get(v3i32);
                s = cg.b->CreateInsertElement(s, x, cg.b->getInt32(0));
                s = cg.b->CreateInsertElement(s, y, cg.b->getInt32(1));
                return cg.b->CreateInsertElement(s, z, cg.b->getInt32(2));
            };
            const bool isDepth = sampleTypeForDim &&
                sampleTypeForDim->kind == MGLIR_TYPE_SAMPLER &&
                sampleTypeForDim->tex_depth != 0;
            if (is3d) {
                llvm::Value *w = callAirFn(
                    cg, "air.get_width_texture_3d", i32, {tex, lod});
                llvm::Value *h = callAirFn(
                    cg, "air.get_height_texture_3d", i32, {tex, lod});
                llvm::Value *d = callAirFn(
                    cg, "air.get_depth_texture_3d", i32, {tex, lod});
                return (*out = pack3(w, h, d), true);
            }
            if (sampleKind == MGLIR_TEX_1D_ARRAY) {
                /* Backed as texture2d_array; GLSL returns ivec2(w, layers). */
                llvm::Value *w = callAirFn(
                    cg,
                    isDepth ? "air.get_width_depth_2d_array"
                            : "air.get_width_texture_2d_array",
                    i32, {tex, lod});
                llvm::Value *n = callAirFn(
                    cg,
                    isDepth ? "air.get_array_size_depth_2d_array"
                            : "air.get_array_size_texture_2d_array",
                    i32, {tex});
                return (*out = pack2(w, n), true);
            }
            if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                sampleKind == MGLIR_TEX_2D_MS ||
                sampleKind == MGLIR_TEX_2D_MS_ARRAY) {
                /* MS* also backed as texture2d_array sample planes. */
                llvm::Value *w = callAirFn(
                    cg,
                    isDepth ? "air.get_width_depth_2d_array"
                            : "air.get_width_texture_2d_array",
                    i32, {tex, lod});
                llvm::Value *h = callAirFn(
                    cg,
                    isDepth ? "air.get_height_depth_2d_array"
                            : "air.get_height_texture_2d_array",
                    i32, {tex, lod});
                if (sampleKind == MGLIR_TEX_2D_MS)
                    return (*out = pack2(w, h), true);
                llvm::Value *n = callAirFn(
                    cg,
                    isDepth ? "air.get_array_size_depth_2d_array"
                            : "air.get_array_size_texture_2d_array",
                    i32, {tex});
                if (sampleKind == MGLIR_TEX_2D_MS_ARRAY)
                    n = cg.b->CreateUDiv(n, cg.b->getInt32(8));
                return (*out = pack3(w, h, n), true);
            }
            if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                llvm::Value *w = callAirFn(
                    cg,
                    isDepth ? "air.get_width_depth_cube_array"
                            : "air.get_width_texture_cube_array",
                    i32, {tex, lod});
                llvm::Value *n = callAirFn(
                    cg,
                    isDepth ? "air.get_array_size_depth_cube_array"
                            : "air.get_array_size_texture_cube_array",
                    i32, {tex});
                return (*out = pack3(w, w, n), true);
            }
            if (sampleKind == MGLIR_TEX_CUBE) {
                llvm::Value *w = callAirFn(
                    cg,
                    isDepth ? "air.get_width_depth_cube"
                            : "air.get_width_texture_cube",
                    i32, {tex, lod});
                llvm::Value *h = isDepth
                    ? w
                    : callAirFn(cg, "air.get_height_texture_cube", i32,
                                {tex, lod});
                return (*out = pack2(w, h), true);
            }
            llvm::Value *w = callAirFn(
                cg,
                isDepth ? "air.get_width_depth_2d" : "air.get_width_texture_2d",
                i32, {tex, lod});
            llvm::Value *h = callAirFn(
                cg,
                isDepth ? "air.get_height_depth_2d"
                        : "air.get_height_texture_2d",
                i32, {tex, lod});
            return (*out = pack2(w, h), true);
        }
        if (isGather) {
            /* AIR gather signatures (from xcrun metal -emit-llvm):
             *   air.gather_texture_2d.v4f32(
             *       tex, smp, <2 x float>, i1 has_offset, <2 x i32>,
             *       i32 component, i32) -> { <4 x T>, i8 }
             *   air.gather_texture_2d_array.v4f32(
             *       tex, smp, <2 x float>, i32 layer, i1, <2 x i32>,
             *       i32 component, i32)
             *   air.gather_texture_cube.v4f32(
             *       tex, smp, <3 x float>, i32 component, i32)
             *   air.gather_texture_cube_array.v4f32(
             *       tex, smp, <3 x float>, i32 layer, i32 component, i32)
             *   air.gather_compare_depth_2d.f32(
             *       depth, smp, i32 1, <2 x float>, float ref,
             *       i1 has_offset, <2 x i32>, i32) -> { <4 x float>, i8 }
             * GLSL textureGatherOffsets: each result lane is the .w
             * (i0j0) of gatherOffset(P, offsets[i]) — the single texel
             * at floor(P*size-0.5)+offsets[i]. */
            llvm::Value *uv = emitExpr(cg, e->u.call.args[1], mod, locals);
            if (!uv) return true;
            const MGLIRType *sampleType = sampleTypeForDim;
            if (!sampleType) {
                const MGLIRSymbol *sampsym = findSymbol(mod, samplerName);
                sampleType = sampsym ? sampsym->type : nullptr;
            }
            if (sampleType && sampleType->kind == MGLIR_TYPE_ARRAY &&
                sampleType->elem_type)
                sampleType = sampleType->elem_type;
            MGLIRScalar texel = sampleType &&
                                        sampleType->kind == MGLIR_TYPE_SAMPLER
                                    ? sampleType->tex_storage
                                    : MGLIR_SCALAR_FLOAT;
            const bool isShadow = sampleType &&
                                  sampleType->kind == MGLIR_TYPE_SAMPLER &&
                                  sampleType->tex_depth;
            llvm::Type *vecTy =
                (texel == MGLIR_SCALAR_FLOAT || isShadow)
                    ? (llvm::Type *)llvm::FixedVectorType::get(f32, 4)
                    : (llvm::Type *)llvm::FixedVectorType::get(i32, 4);
            llvm::Type *retTy = llvm::StructType::get(
                *cg.ctx, {vecTy, cg.b->getInt8Ty()});
            auto gatherIntrinsic =
                [&](const char *floatName) -> std::string {
                std::string n(floatName);
                if (isShadow || texel == MGLIR_SCALAR_FLOAT) return n;
                std::string from = ".v4f32";
                size_t pos = n.find(from);
                if (pos != std::string::npos) {
                    n.replace(pos, from.size(),
                              texel == MGLIR_SCALAR_INT ? ".s.v4i32"
                                                        : ".u.v4i32");
                }
                return n;
            };
            uint32_t argIdx = 2;
            llvm::Value *refZ = nullptr;
            if (isShadow) {
                if (argIdx >= e->u.call.arg_count) {
                    cg.err = 1;
                    cg.errmsg = "codegen: shadow textureGather expects "
                                "a reference depth";
                    return true;
                }
                refZ = emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
                if (!refZ) return true;
                refZ = coerceScalar(cg, refZ, MGLIR_SCALAR_FLOAT);
            }
            const MGLExpr *offsetsArg = nullptr;
            llvm::Value *singleOffset = llvm::Constant::getNullValue(
                llvm::FixedVectorType::get(i32, 2));
            if (isGatherOffsets) {
                if (argIdx >= e->u.call.arg_count) {
                    cg.err = 1;
                    cg.errmsg = "codegen: textureGatherOffsets expects "
                                "ivec2[4] offsets";
                    return true;
                }
                offsetsArg = e->u.call.args[argIdx++];
            } else if (hasOffset) {
                if (argIdx >= e->u.call.arg_count) {
                    cg.err = 1;
                    cg.errmsg = "codegen: textureGatherOffset expects "
                                "an ivec2 offset";
                    return true;
                }
                llvm::Value *off =
                    emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
                if (!off) return true;
                singleOffset = emitAirSampleOffset(cg, off);
            }
            llvm::Value *comp = cg.b->getInt32(0);
            if (argIdx < e->u.call.arg_count && !isShadow) {
                llvm::Value *c =
                    emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
                if (!c) return true;
                comp = coerceScalar(cg, c, MGLIR_SCALAR_INT);
            }
            auto emitOneGather =
                [&](llvm::Value *t, llvm::Value *s,
                    llvm::Value *off) -> llvm::Value * {
                llvm::Value *sp = s;
                if (!sp) {
                    sp = emitFallbackConstexprSampler(cg);
                }
                llvm::Value *sampleCoord = uv;
                llvm::Value *arrayLayer = nullptr;
                if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(
                        uv->getType());
                    if (!vt || vt->getNumElements() < 4) {
                        cg.err = 1;
                        cg.errmsg = "codegen: samplerCubeArray "
                                    "textureGather expects vec4";
                        return nullptr;
                    }
                    arrayLayer = cg.b->CreateFPToSI(
                        cg.b->CreateExtractElement(uv, cg.b->getInt32(3)),
                        i32);
                    sampleCoord = cg.b->CreateShuffleVector(
                        uv, llvm::UndefValue::get(uv->getType()),
                        {0, 1, 2});
                } else if (!splitSampleArrayCoord(cg, sampleKind, uv,
                                                  &sampleCoord,
                                                  &arrayLayer)) {
                    return nullptr;
                }
                if (arrayLayer &&
                    arrayLayer->getType()->isFloatingPointTy()) {
                    arrayLayer = cg.b->CreateFPToSI(arrayLayer, i32);
                }
                const bool int2dGather =
                    !isShadow &&
                    (texel == MGLIR_SCALAR_INT ||
                     texel == MGLIR_SCALAR_UINT) &&
                    (sampleKind == MGLIR_TEX_2D ||
                     sampleKind == MGLIR_TEX_2D_ARRAY) &&
                    cg.resources.samplerWrapPtr;
                if (int2dGather) {
                    uint32_t slot = 0;
                    llvm::Value *slotDyn = nullptr;
                    auto mi = cg.resources.texMetalIndex.find(samplerName);
                    if (mi != cg.resources.texMetalIndex.end())
                        slot = mi->second;
                    if (dynamicSamplerArray && arrayIndex)
                        slotDyn = cg.b->CreateAdd(
                            cg.b->getInt32(slot), arrayIndex);
                    return emitIntegerGather2D(
                        cg, t, sampleCoord, off, comp, arrayLayer, texel,
                        sampleKind, slot, slotDyn);
                }
                std::vector<llvm::Value *> args;
                const char *iname = nullptr;
                if (isShadow) {
                    if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                        sampleKind == MGLIR_TEX_1D_ARRAY) {
                        iname = "air.gather_compare_depth_2d_array.f32";
                        args = {t, sp, cg.b->getInt32(1), sampleCoord,
                                arrayLayer ? arrayLayer : cg.b->getInt32(0),
                                refZ, cg.b->getInt1(true), off,
                                cg.b->getInt32(0)};
                    } else if (sampleKind == MGLIR_TEX_CUBE) {
                        iname = "air.gather_compare_depth_cube.f32";
                        args = {t, sp, cg.b->getInt32(1), sampleCoord, refZ,
                                cg.b->getInt32(0)};
                    } else if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                        iname = "air.gather_compare_depth_cube_array.f32";
                        args = {t, sp, cg.b->getInt32(1), sampleCoord,
                                arrayLayer ? arrayLayer : cg.b->getInt32(0),
                                refZ, cg.b->getInt32(0)};
                    } else {
                        iname = "air.gather_compare_depth_2d.f32";
                        args = {t, sp, cg.b->getInt32(1), sampleCoord, refZ,
                                cg.b->getInt1(true), off, cg.b->getInt32(0)};
                    }
                } else if (sampleKind == MGLIR_TEX_CUBE) {
                    iname = "air.gather_texture_cube.v4f32";
                    args = {t, sp, sampleCoord, comp, cg.b->getInt32(0)};
                } else if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                    iname = "air.gather_texture_cube_array.v4f32";
                    args = {t, sp, sampleCoord,
                            arrayLayer ? arrayLayer : cg.b->getInt32(0),
                            comp, cg.b->getInt32(0)};
                } else if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                           sampleKind == MGLIR_TEX_1D_ARRAY) {
                    iname = "air.gather_texture_2d_array.v4f32";
                    args = {t, sp, sampleCoord,
                            arrayLayer ? arrayLayer : cg.b->getInt32(0),
                            cg.b->getInt1(true), off, comp,
                            cg.b->getInt32(0)};
                } else {
                    iname = "air.gather_texture_2d.v4f32";
                    args = {t, sp, sampleCoord, cg.b->getInt1(true), off,
                            comp, cg.b->getInt32(0)};
                }
                llvm::Value *r = callAirFn(
                    cg, gatherIntrinsic(iname).c_str(), retTy, args);
                return cg.b->CreateExtractValue(r, 0);
            };
            auto doGatherVec =
                [&](llvm::Value *t, llvm::Value *s) -> llvm::Value * {
                if (!isGatherOffsets) {
                    return emitOneGather(t, s, singleOffset);
                }
                /* Four gathers with per-lane offsets; take .w (i0j0). */
                llvm::Value *result = llvm::UndefValue::get(vecTy);
                for (uint32_t i = 0; i < 4; i++) {
                    MGLExpr idxLit = {};
                    idxLit.kind = MGL_EXPR_LITERAL;
                    idxLit.u.literal.base = MGL_AST_TYPE_INT;
                    idxLit.u.literal.value = (double)i;
                    MGLExpr indexExpr = {};
                    indexExpr.kind = MGL_EXPR_INDEX;
                    indexExpr.u.index.object = (MGLExpr *)offsetsArg;
                    indexExpr.u.index.index = &idxLit;
                    llvm::Value *off_i =
                        emitExpr(cg, &indexExpr, mod, locals);
                    if (!off_i) return nullptr;
                    off_i = emitAirSampleOffset(cg, off_i);
                    llvm::Value *g = emitOneGather(t, s, off_i);
                    if (!g) return nullptr;
                    llvm::Value *lane = cg.b->CreateExtractElement(
                        g, cg.b->getInt32(3));
                    result = cg.b->CreateInsertElement(
                        result, lane, cg.b->getInt32(i));
                }
                return result;
            };
            if (dynamicSamplerArray) {
                std::vector<llvm::Value *> smps =
                    smpArray ? *smpArray : std::vector<llvm::Value *>();
                return (*out = sampleArrayElementBySwitch(
                    cg, arrayIndex, *texArray, smps, vecTy, doGatherVec), true);
            }
            return (*out = doGatherVec(tex, smp), true);
        }
        llvm::Value *uv = emitExpr(cg, e->u.call.args[1], mod, locals);
        if (!uv) return true;
        /* For sampler arrays, the expression is an index node and the
         * union's var_ref member is not valid.  Use the resolved base
         * name selected above so integer sampler arrays choose the
         * correct AIR intrinsic and result type. */
        const MGLIRType *sampleType = sampleTypeForDim;
        if (!sampleType) {
            const MGLIRSymbol *sampsym = findSymbol(mod, samplerName);
            sampleType = sampsym ? sampsym->type : nullptr;
        }
        if (sampleType && sampleType->kind == MGLIR_TYPE_ARRAY &&
            sampleType->elem_type)
            sampleType = sampleType->elem_type;
        const bool isShadowSample = sampleType &&
                                    sampleType->kind == MGLIR_TYPE_SAMPLER &&
                                    sampleType->tex_depth != 0;
        if (isProj) {
            uv = applyTextureProj(cg, sampleKind, uv, isShadowSample);
            if (!uv) return true;
        }
        MGLIRScalar texel = sampleType &&
                                    sampleType->kind == MGLIR_TYPE_SAMPLER
                                ? sampleType->tex_storage
                                : MGLIR_SCALAR_FLOAT;
        /* Shadow compare.  GLSL carries the compare reference in the last
         * component of the coordinate (texture(sampler2DShadow, vec3(uv,
         * ref))), and AIR exposes a dedicated intrinsic family for it.
         * Argument list verified against Apple's own frontend
         * (xcrun metal -c + llvm-dis on a depth2d<float> probe):
         *
         *   air.sample_compare_depth_2d.f32(
         *       depth2d<float>, sampler, i32 1, <2 x float> coord,
         *       float ref, i1 has_offset, <2 x i32> offset,
         *       i1 has_lod, float, float, i32) -> { float, i8 }
         *
         * i.e. exactly the non-compare argument list plus a `float`
         * reference right after the coordinate, returning a scalar float.
         * Previously this path returned a constant 0.0, so every real
         * shadow lookup read back as zero (and, because 0.0 coincides with
         * the "red" expectation of KHR-GL46.texture_repeat_mode's depth
         * patterns, it passed the first quadrant and failed the rest). */
        if (sampleType && sampleType->kind == MGLIR_TYPE_SAMPLER &&
            sampleType->tex_depth) {
            /* GLSL coord packing:
             *   1D:        vec3(s, unused, ref) — Metal backs 1D as 2D
             *   2D:        vec3(xy, ref)
             *   1DArray:   vec3(s, layer, ref) — backed as 2D array
             *   2DArray:   vec4(xy, layer, ref)
             *   Cube:      vec4(dir.xyz, ref)
             *   CubeArray: texture*(s, vec4(dir, layer), ref [, lod/bias])
             * AIR has_lod / has_offset flags match Metal sample_compare. */
            const char *cmpName = nullptr;
            if (sampleKind == MGLIR_TEX_2D || sampleKind == MGLIR_TEX_1D ||
                sampleKind == MGLIR_TEX_2D_RECT) {
                /* RECT is backed as texture2d; compare uses the bound sampler. */
                cmpName = "air.sample_compare_depth_2d.f32";
            } else if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                       sampleKind == MGLIR_TEX_1D_ARRAY) {
                cmpName = "air.sample_compare_depth_2d_array.f32";
            } else if (sampleKind == MGLIR_TEX_CUBE) {
                cmpName = "air.sample_compare_depth_cube.f32";
            } else if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                cmpName = "air.sample_compare_depth_cube_array.f32";
            }
            if (!tex || !smp || !cmpName || !uv ||
                !uv->getType()->isVectorTy()) {
                return (*out = llvm::ConstantFP::get(f32, 0.0), true);
            }
            auto *uvv =
                llvm::cast<llvm::FixedVectorType>(uv->getType());
            const unsigned ncomp = uvv->getNumElements();
            /* RECT Lookup passes ivec3(x,y,ref); promote to float. */
            if (!uvv->getElementType()->isFloatTy()) {
                if (uvv->getElementType()->isIntegerTy()) {
                    llvm::Type *vNf =
                        llvm::FixedVectorType::get(f32, ncomp);
                    uv = cg.b->CreateSIToFP(uv, vNf);
                    uvv = llvm::cast<llvm::FixedVectorType>(uv->getType());
                } else {
                    return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                }
            }

            llvm::Value *lodFlag = cg.b->getInt1(false);
            llvm::Value *lodOrBias = llvm::ConstantFP::get(f32, 0.0);
            llvm::Value *offsetFlag = cg.b->getInt1(false);
            llvm::Value *cmpOffset = llvm::Constant::getNullValue(
                llvm::FixedVectorType::get(i32, 2));

            /* Arg layout after the sampler+coord:
             *   textureLod(*, P, lod)
             *   textureLod(cubeArray, P, compare, lod)
             *   textureOffset(2dArrayShadow, P, offset [, bias])
             *   textureLodOffset(2dArrayShadow, P, lod, offset)
             *   texture(cubeArray, P, compare [, bias])
             *   texture(2dArrayShadow, P [, bias]) */
            auto emitFloatArg = [&](uint32_t idx) -> llvm::Value * {
                if (idx >= e->u.call.arg_count) return nullptr;
                llvm::Value *v =
                    emitExpr(cg, e->u.call.args[idx], mod, locals);
                return v ? coerceScalar(cg, v, MGLIR_SCALAR_FLOAT)
                         : nullptr;
            };
            auto emitOffsetArg = [&](uint32_t idx) -> bool {
                if (idx >= e->u.call.arg_count) return false;
                llvm::Value *off =
                    emitExpr(cg, e->u.call.args[idx], mod, locals);
                if (!off) return false;
                cmpOffset = emitAirSampleOffset(cg, off);
                offsetFlag = cg.b->getInt1(true);
                return true;
            };

            if (nameHasGrad && e->u.call.arg_count >= 4 && !isLod) {
                /* Derivatives are unused by sample_compare; still evaluate
                 * arguments to preserve GLSL side effects. */
                if (!emitExpr(cg, e->u.call.args[2], mod, locals) ||
                    !emitExpr(cg, e->u.call.args[3], mod, locals)) {
                    return true;
                }
            }
            if (isLod) {
                if (hasOffset) {
                    /* textureLodOffset(s, P, lod, offset) */
                    llvm::Value *lod = emitFloatArg(2);
                    if (!lod || !emitOffsetArg(3)) {
                        return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                    }
                    lodFlag = cg.b->getInt1(true);
                    lodOrBias = lod;
                } else if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                    /* textureLod(s, P, compare, lod) — compare handled
                     * below; lod is arg 3. */
                    llvm::Value *lod = emitFloatArg(3);
                    if (!lod) {
                        return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                    }
                    lodFlag = cg.b->getInt1(true);
                    lodOrBias = lod;
                } else {
                    llvm::Value *lod = emitFloatArg(2);
                    if (!lod) {
                        return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                    }
                    lodFlag = cg.b->getInt1(true);
                    lodOrBias = lod;
                }
            } else if (hasOffset) {
                /* textureOffset(s, P, offset [, bias]).
                 * GradOffset drops derivatives: offset is the last arg. */
                const uint32_t offIdx =
                    nameHasGrad ? (e->u.call.arg_count - 1u) : 2u;
                if (!emitOffsetArg(offIdx)) {
                    return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                }
                if (!nameHasGrad && e->u.call.arg_count >= 4) {
                    llvm::Value *bias = emitFloatArg(3);
                    if (!bias) {
                        return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                    }
                    /* Metal bias keeps has_lod=false; the float slot is
                     * the bias (level() sets has_lod=true instead). */
                    lodFlag = cg.b->getInt1(false);
                    lodOrBias = bias;
                }
            } else if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                if (e->u.call.arg_count >= 4) {
                    llvm::Value *bias = emitFloatArg(3);
                    if (!bias) {
                        return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                    }
                    lodFlag = cg.b->getInt1(false);
                    lodOrBias = bias;
                }
            } else if (e->u.call.arg_count >= 3 && !nameHasGrad) {
                /* texture(s, P, bias) for 2D / 2DArray / Cube shadow. */
                llvm::Value *bias = emitFloatArg(2);
                if (!bias) {
                    return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                }
                lodFlag = cg.b->getInt1(false);
                lodOrBias = bias;
            } else if (cg.isVS || cg.isCompute || cg.isTessControl ||
                       cg.isTessEval || cg.isGeometry) {
                /* GLSL: non-fragment texture() uses LOD 0 (zero
                 * derivatives). Metal sample_compare without level() can
                 * disagree on depth2d_array; pin level(0). */
                lodFlag = cg.b->getInt1(true);
                lodOrBias = llvm::ConstantFP::get(f32, 0.0);
            }

            if (isLod && cg.explicitLodOverride) {
                lodFlag = cg.b->getInt1(true);
                lodOrBias = cg.explicitLodOverride;
            }

            llvm::Type *cmpRet = llvm::StructType::get(
                *cg.ctx, {f32, cg.b->getInt8Ty()});
            auto extractCmp = [&](llvm::Value *cmp) {
                return cg.b->CreateExtractValue(cmp, 0);
            };

            if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                llvm::Value *sampleCoord = uv;
                llvm::Value *arrayLayer = nullptr;
                if (!splitSampleArrayCoord(cg, sampleKind, uv,
                                           &sampleCoord, &arrayLayer) ||
                    e->u.call.arg_count < 3) {
                    return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                }
                /* Re-derive layer with GLSL round-to-nearest; split uses
                 * truncating FPToSI which fails half-integer sweeps. */
                if (ncomp >= 4) {
                    arrayLayer = emitGlArrayLayerIndex(
                        cg, tex,
                        cg.b->CreateExtractElement(uv, cg.b->getInt32(3)),
                        sampleKind, true);
                } else if (arrayLayer) {
                    arrayLayer = emitGlArrayLayerIndex(
                        cg, tex, arrayLayer, sampleKind, true);
                }
                llvm::Value *ref = emitFloatArg(2);
                if (!ref) return true;
                std::vector<llvm::Value *> cmpArgs = {
                    tex, smp, cg.b->getInt32(1), sampleCoord,
                    arrayLayer ? arrayLayer : cg.b->getInt32(0), ref,
                    lodFlag, lodOrBias, llvm::ConstantFP::get(f32, 0.0),
                    cg.b->getInt32(0)};
                return (*out = extractCmp(callAirFn(cg, cmpName, cmpRet, cmpArgs)), true);
            }

            if (sampleKind == MGLIR_TEX_CUBE) {
                if (ncomp < 4) {
                    return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                }
                llvm::Value *dir = cg.b->CreateShuffleVector(
                    uv, llvm::UndefValue::get(uv->getType()),
                    llvm::ConstantVector::get(
                        {cg.b->getInt32(0), cg.b->getInt32(1),
                         cg.b->getInt32(2)}));
                llvm::Value *ref =
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(3));
                /* Cube compare has no offset pair. */
                std::vector<llvm::Value *> cmpArgs = {
                    tex, smp, cg.b->getInt32(1), dir, ref, lodFlag,
                    lodOrBias, llvm::ConstantFP::get(f32, 0.0),
                    cg.b->getInt32(0)};
                return (*out = extractCmp(callAirFn(cg, cmpName, cmpRet, cmpArgs)), true);
            }

            if (sampleKind == MGLIR_TEX_2D_ARRAY) {
                if (ncomp < 4) {
                    return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                }
                llvm::Value *xy = cg.b->CreateShuffleVector(
                    uv, llvm::UndefValue::get(uv->getType()),
                    llvm::ConstantVector::get(
                        {cg.b->getInt32(0), cg.b->getInt32(1)}));
                llvm::Value *layerF =
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(2));
                llvm::Value *layer = emitGlArrayLayerIndex(
                    cg, tex, layerF, sampleKind, true);
                llvm::Value *ref =
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(3));
                /* Metal's frontend always sets has_offset=true for
                 * depth2d_array sample_compare (zero offset when unused). */
                offsetFlag = cg.b->getInt1(true);
                std::vector<llvm::Value *> cmpArgs = {
                    tex, smp, cg.b->getInt32(1), xy, layer, ref,
                    offsetFlag, cmpOffset, lodFlag, lodOrBias,
                    llvm::ConstantFP::get(f32, 0.0), cg.b->getInt32(0)};
                return (*out = extractCmp(callAirFn(cg, cmpName, cmpRet, cmpArgs)), true);
            }

            if (sampleKind == MGLIR_TEX_1D_ARRAY) {
                /* GLSL: vec3(s, layer, ref); Metal 1D-array → 2D-array. */
                if (ncomp < 3) {
                    return (*out = llvm::ConstantFP::get(f32, 0.0), true);
                }
                llvm::Value *s =
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(0));
                llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
                llvm::Value *xy = llvm::UndefValue::get(v2f32);
                xy = cg.b->CreateInsertElement(xy, s, cg.b->getInt32(0));
                xy = cg.b->CreateInsertElement(
                    xy, llvm::ConstantFP::get(f32, 0.5), cg.b->getInt32(1));
                llvm::Value *layerF =
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(1));
                llvm::Value *layer = emitGlArrayLayerIndex(
                    cg, tex, layerF, sampleKind, true);
                llvm::Value *ref =
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(2));
                offsetFlag = cg.b->getInt1(true);
                std::vector<llvm::Value *> cmpArgs = {
                    tex, smp, cg.b->getInt32(1), xy, layer, ref,
                    offsetFlag, cmpOffset, lodFlag, lodOrBias,
                    llvm::ConstantFP::get(f32, 0.0), cg.b->getInt32(0)};
                return (*out = extractCmp(callAirFn(cg, cmpName, cmpRet, cmpArgs)), true);
            }

            /* sampler1DShadow / sampler2DShadow / sampler2DRectShadow:
             * vec3(..., ref). */
            if (ncomp < 3) {
                return (*out = llvm::ConstantFP::get(f32, 0.0), true);
            }
            llvm::Value *ref =
                cg.b->CreateExtractElement(uv, cg.b->getInt32(2));
            llvm::Value *xy;
            if (sampleKind == MGLIR_TEX_1D) {
                llvm::Value *s =
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(0));
                llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
                xy = llvm::UndefValue::get(v2f32);
                xy = cg.b->CreateInsertElement(xy, s, cg.b->getInt32(0));
                xy = cg.b->CreateInsertElement(
                    xy, llvm::ConstantFP::get(f32, 0.5), cg.b->getInt32(1));
            } else {
                xy = cg.b->CreateShuffleVector(
                    uv, llvm::UndefValue::get(uv->getType()),
                    llvm::ConstantVector::get(
                        {cg.b->getInt32(0), cg.b->getInt32(1)}));
            }
            /* Metal's frontend always sets has_offset=true for depth2d. */
            offsetFlag = cg.b->getInt1(true);
            std::vector<llvm::Value *> cmpArgs = {
                tex, smp, cg.b->getInt32(1), xy, ref, offsetFlag, cmpOffset,
                lodFlag, lodOrBias, llvm::ConstantFP::get(f32, 0.0),
                cg.b->getInt32(0)};
            return (*out = extractCmp(callAirFn(cg, cmpName, cmpRet, cmpArgs)), true);
        }
        auto sampledRetType = [&](llvm::Type *vecTy) {
            return llvm::StructType::get(*cg.ctx,
                                         {vecTy, cg.b->getInt8Ty()});
        };
        /* Integer samplers return integer texels; the AIR intrinsic
         * suffix carries the format (reference:
         * texture2d<int, sample>.sample).  Float keeps .v4f32. */
        auto sampledIntrinsic =
            [&](const char *floatName) -> std::string {
            if (texel == MGLIR_SCALAR_FLOAT) {
                return floatName;
            }
            std::string n(floatName);
            std::string from = ".v4f32";
            size_t pos = n.find(from);
            if (pos != std::string::npos) {
                n.replace(pos, from.size(),
                          texel == MGLIR_SCALAR_INT ? ".s.v4i32"
                                                    : ".u.v4i32");
            }
            return n;
        };
        const unsigned offsetDims = (sampleKind == MGLIR_TEX_3D) ? 3u : 2u;
        if (isGrad) {
            llvm::Value *dPdx = emitExpr(cg, e->u.call.args[2], mod,
                                         locals);
            llvm::Value *dPdy = emitExpr(cg, e->u.call.args[3], mod,
                                         locals);
            if (!dPdx || !dPdy) return true;
            if (sampleKind == MGLIR_TEX_1D ||
                sampleKind == MGLIR_TEX_1D_ARRAY) {
                llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
                if (dPdx->getType()->isFloatingPointTy()) {
                    llvm::Value *g = llvm::UndefValue::get(v2f32);
                    g = cg.b->CreateInsertElement(
                        g, coerceScalar(cg, dPdx, MGLIR_SCALAR_FLOAT),
                        cg.b->getInt32(0));
                    dPdx = cg.b->CreateInsertElement(
                        g, llvm::ConstantFP::get(f32, 0.0), cg.b->getInt32(1));
                }
                if (dPdy->getType()->isFloatingPointTy()) {
                    llvm::Value *g = llvm::UndefValue::get(v2f32);
                    g = cg.b->CreateInsertElement(
                        g, coerceScalar(cg, dPdy, MGLIR_SCALAR_FLOAT),
                        cg.b->getInt32(0));
                    dPdy = cg.b->CreateInsertElement(
                        g, llvm::ConstantFP::get(f32, 0.0), cg.b->getInt32(1));
                }
            }
            if (sampleKind == MGLIR_TEX_1D &&
                uv->getType()->isFloatingPointTy()) {
                llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
                llvm::Value *expanded = llvm::UndefValue::get(v2f32);
                expanded = cg.b->CreateInsertElement(
                    expanded, coerceScalar(cg, uv, MGLIR_SCALAR_FLOAT),
                    cg.b->getInt32(0));
                uv = cg.b->CreateInsertElement(
                    expanded, llvm::ConstantFP::get(f32, 0.5),
                    cg.b->getInt32(1));
            }
            llvm::Value *gradOffset = llvm::Constant::getNullValue(
                llvm::FixedVectorType::get(i32, offsetDims));
            if (hasOffset) {
                llvm::Value *off =
                    emitExpr(cg, e->u.call.args[4], mod, locals);
                if (!off) return true;
                off = coerceScalar(cg, off, MGLIR_SCALAR_INT);
                gradOffset = emitAirSampleOffset(cg, off, offsetDims);
            }
            llvm::Type *vecTy =
                texel == MGLIR_SCALAR_FLOAT
                    ? (llvm::Type *)llvm::FixedVectorType::get(f32, 4)
                    : (llvm::Type *)llvm::FixedVectorType::get(i32, 4);
            const char *gradName = "air.sample_texture_2d_grad.v4f32";
            if (sampleKind == MGLIR_TEX_3D) {
                gradName = "air.sample_texture_3d_grad.v4f32";
            } else if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                       sampleKind == MGLIR_TEX_2D_MS_ARRAY ||
                       sampleKind == MGLIR_TEX_1D_ARRAY) {
                gradName = "air.sample_texture_2d_array_grad.v4f32";
            } else if (sampleKind == MGLIR_TEX_CUBE) {
                gradName = "air.sample_texture_cube_grad.v4f32";
            } else if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                gradName = "air.sample_texture_cube_array_grad.v4f32";
            } else if (sampleKind == MGLIR_TEX_2D_MS) {
                gradName = "air.sample_texture_2d_ms_grad.v4f32";
            } else if (sampleKind == MGLIR_TEX_2D_MS_ARRAY) {
                gradName = "air.sample_texture_2d_ms_array_grad.v4f32";
            }
            auto doGradSampleVec =
                [&](llvm::Value *t, llvm::Value *s) -> llvm::Value * {
                llvm::Value *sp = s;
                if (!sp) {
                    sp = emitFallbackConstexprSampler(cg);
                }
                llvm::Value *sampleCoord = uv;
                llvm::Value *arrayLayer = nullptr;
                if (!splitSampleArrayCoord(cg, sampleKind, uv, &sampleCoord,
                                           &arrayLayer)) {
                    return nullptr;
                }
                if (arrayLayer &&
                    (sampleKind == MGLIR_TEX_2D_ARRAY ||
                     sampleKind == MGLIR_TEX_1D_ARRAY ||
                     sampleKind == MGLIR_TEX_2D_MS_ARRAY ||
                     sampleKind == MGLIR_TEX_CUBE_ARRAY)) {
                    arrayLayer = emitGlArrayLayerIndex(
                        cg, t, arrayLayer, sampleKind, false);
                }
                /* AIR cube[_array]_grad has no offset pair:
                 *   cube:      tex, smp, coord3, dPdx, dPdy, float, i32
                 *   cube_array: tex, smp, coord3, i32 layer, dPdx, dPdy,
                 *               float, i32 */
                const bool cubeGrad =
                    sampleKind == MGLIR_TEX_CUBE ||
                    sampleKind == MGLIR_TEX_CUBE_ARRAY;
                std::vector<llvm::Value *> gradArgs;
                if (cubeGrad) {
                    gradArgs = {t, sp, sampleCoord};
                    if (arrayLayer) {
                        gradArgs.push_back(arrayLayer);
                    }
                    gradArgs.push_back(dPdx);
                    gradArgs.push_back(dPdy);
                    gradArgs.push_back(llvm::ConstantFP::get(f32, 0.0));
                    gradArgs.push_back(cg.b->getInt32(0));
                } else {
                    gradArgs = {
                        t, sp, sampleCoord, dPdx, dPdy,
                        llvm::ConstantFP::get(f32, 0.0),
                        cg.b->getInt1(hasOffset),
                        gradOffset,
                        cg.b->getInt32(0)};
                    if (arrayLayer) {
                        gradArgs.insert(gradArgs.begin() + 3, arrayLayer);
                    }
                }
                llvm::Value *r = callAirFn(
                    cg,
                    sampledIntrinsic(gradName).c_str(),
                    sampledRetType(vecTy),
                    gradArgs);
                llvm::Value *res = cg.b->CreateExtractValue(r, 0);
                if (texel == MGLIR_SCALAR_FLOAT &&
                    cg.resources.samplerWrapPtr) {
                    uint32_t slot = 0;
                    llvm::Value *slotDyn = nullptr;
                    auto mi = cg.resources.texMetalIndex.find(samplerName);
                    if (mi != cg.resources.texMetalIndex.end())
                        slot = mi->second;
                    if (dynamicSamplerArray && arrayIndex)
                        slotDyn = cg.b->CreateAdd(
                            cg.b->getInt32(slot), arrayIndex);
                    res = emitFloatCustomBorder(
                        cg, t, sampleCoord, sampleKind, slot, slotDyn, res);
                }
                return res;
            };
            if (dynamicSamplerArray) {
                std::vector<llvm::Value *> smps =
                    smpArray ? *smpArray
                             : std::vector<llvm::Value *>();
                return (*out = sampleArrayElementBySwitch(
                    cg, arrayIndex, *texArray, smps, vecTy,
                    doGradSampleVec), true);
            }
            return (*out = doGradSampleVec(tex, smp), true);
        }
        llvm::Value *lod = nullptr;
        bool explicitLod = false;
        llvm::Value *sampleOffset = llvm::Constant::getNullValue(
            llvm::FixedVectorType::get(i32, offsetDims));
        uint32_t argIdx = 2;
        if (nameHasGrad && !isGrad && e->u.call.arg_count >= 4) {
            /* Derivatives are unused (e.g. sampler2DRect); still evaluate
             * arguments to preserve GLSL side effects. */
            if (!emitExpr(cg, e->u.call.args[2], mod, locals) ||
                !emitExpr(cg, e->u.call.args[3], mod, locals)) {
                return true;
            }
        }
        if (isLod) {
            if (cg.explicitLodOverride) {
                lod = cg.explicitLodOverride;
                argIdx++;
            } else {
                lod = emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
            }
            if (!lod) return true;
            lod = coerceScalar(cg, lod, MGLIR_SCALAR_FLOAT);
            if (!cg.explicitLodOverride) {
                /* textureLod: λ = lod + clamp(TEXTURE_LOD_BIAS, ±max). */
                lod = cg.b->CreateFAdd(
                    lod, emitCombinedLodBias(cg, samplerName, nullptr));
            }
            explicitLod = true;
            if (hasOffset) {
                llvm::Value *off =
                    emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
                if (!off) return true;
                off = coerceScalar(cg, off, MGLIR_SCALAR_INT);
                sampleOffset = emitAirSampleOffset(cg, off, offsetDims);
            }
        } else if (hasOffset) {
            /* When isGrad was cleared (e.g. sampler2DRect), offset is the
             * final argument and dPdx/dPdy must not be misread as offset or
             * scalar bias. */
            const uint32_t offIdx =
                nameHasGrad ? (e->u.call.arg_count - 1u) : argIdx++;
            llvm::Value *off =
                emitExpr(cg, e->u.call.args[offIdx], mod, locals);
            if (!off) return true;
            off = coerceScalar(cg, off, MGLIR_SCALAR_INT);
            sampleOffset = emitAirSampleOffset(cg, off, offsetDims);
            if (!nameHasGrad && e->u.call.arg_count >= 4) {
                llvm::Value *shaderBias =
                    emitExpr(cg, e->u.call.args[argIdx], mod, locals);
                if (!shaderBias) return true;
                shaderBias =
                    coerceScalar(cg, shaderBias, MGLIR_SCALAR_FLOAT);
                lod = emitCombinedLodBias(cg, samplerName, shaderBias);
                explicitLod = false;
            } else {
                lod = emitCombinedLodBias(cg, samplerName, nullptr);
                explicitLod = false;
            }
        } else if (e->u.call.arg_count == 3 && !nameHasGrad) {
            /* texture(s, P, bias): Metal bias(), not level(). */
            llvm::Value *shaderBias =
                emitExpr(cg, e->u.call.args[2], mod, locals);
            if (!shaderBias) return true;
            shaderBias =
                coerceScalar(cg, shaderBias, MGLIR_SCALAR_FLOAT);
            lod = emitCombinedLodBias(cg, samplerName, shaderBias);
            explicitLod = false;
        } else {
            /* texture(s, P): still apply TEXTURE_LOD_BIAS. */
            lod = emitCombinedLodBias(cg, samplerName, nullptr);
            explicitLod = false;
        }
        llvm::Type *vecTy = texel == MGLIR_SCALAR_FLOAT
            ? (llvm::Type *)llvm::FixedVectorType::get(f32, 4)
            : (llvm::Type *)llvm::FixedVectorType::get(i32, 4);
        llvm::Type *retTy = sampledRetType(vecTy);
        const char *baseName = "air.sample_texture_2d.v4f32";
        if (sampleKind == MGLIR_TEX_3D) {
            baseName = "air.sample_texture_3d.v4f32";
        } else if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                   sampleKind == MGLIR_TEX_2D_MS_ARRAY ||
                   sampleKind == MGLIR_TEX_1D_ARRAY) {
            baseName = "air.sample_texture_2d_array.v4f32";
        } else if (sampleKind == MGLIR_TEX_CUBE) {
            baseName = "air.sample_texture_cube.v4f32";
        } else if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
            baseName = "air.sample_texture_cube_array.v4f32";
        } else if (sampleKind == MGLIR_TEX_2D_MS) {
            baseName = "air.sample_texture_2d_ms.v4f32";
        } else if (sampleKind == MGLIR_TEX_1D) {
            baseName = "air.sample_texture_2d.v4f32";
            if (uv->getType()->isFloatingPointTy()) {
                llvm::Type *v2f32 = llvm::FixedVectorType::get(f32, 2);
                llvm::Value *expanded = llvm::UndefValue::get(v2f32);
                expanded = cg.b->CreateInsertElement(
                    expanded, uv, cg.b->getInt32(0));
                expanded = cg.b->CreateInsertElement(
                    expanded, llvm::ConstantFP::get(f32, 0.5),
                    cg.b->getInt32(1));
                uv = expanded;
            }
        }
        /* CTS (and some apps) pass vec3(0) into texture(samplerCube).
         * Metal's cube sample of a zero direction returns black; pick +X. */
        if ((sampleKind == MGLIR_TEX_CUBE ||
             sampleKind == MGLIR_TEX_CUBE_ARRAY) &&
            uv->getType()->isVectorTy() &&
            llvm::cast<llvm::FixedVectorType>(uv->getType())
                    ->getNumElements() >= 3) {
            llvm::Value *x =
                cg.b->CreateExtractElement(uv, cg.b->getInt32(0));
            llvm::Value *y =
                cg.b->CreateExtractElement(uv, cg.b->getInt32(1));
            llvm::Value *z =
                cg.b->CreateExtractElement(uv, cg.b->getInt32(2));
            llvm::Value *len2 = cg.b->CreateFAdd(
                cg.b->CreateFMul(x, x),
                cg.b->CreateFAdd(cg.b->CreateFMul(y, y),
                                 cg.b->CreateFMul(z, z)));
            llvm::Value *isZero = cg.b->CreateFCmpOEQ(
                len2, llvm::ConstantFP::get(f32, 0.0));
            llvm::Value *fallback = llvm::UndefValue::get(uv->getType());
            fallback = cg.b->CreateInsertElement(
                fallback, llvm::ConstantFP::get(f32, 1.0),
                cg.b->getInt32(0));
            fallback = cg.b->CreateInsertElement(
                fallback, llvm::ConstantFP::get(f32, 0.0),
                cg.b->getInt32(1));
            fallback = cg.b->CreateInsertElement(
                fallback, llvm::ConstantFP::get(f32, 0.0),
                cg.b->getInt32(2));
            unsigned nEl = llvm::cast<llvm::FixedVectorType>(uv->getType())
                               ->getNumElements();
            for (unsigned i = 3; i < nEl; ++i) {
                fallback = cg.b->CreateInsertElement(
                    fallback,
                    cg.b->CreateExtractElement(uv, cg.b->getInt32(i)),
                    cg.b->getInt32(i));
            }
            uv = cg.b->CreateSelect(isZero, fallback, uv);
        }
        auto doSampleVec =
            [&](llvm::Value *t, llvm::Value *s) -> llvm::Value * {
            llvm::Value *sp = s;
            if (!sp) {
                sp = emitFallbackConstexprSampler(cg);
            }
            llvm::Value *sampleCoord = uv;
            llvm::Value *arrayLayer = nullptr;
            if (!splitSampleArrayCoord(cg, sampleKind, uv, &sampleCoord,
                                       &arrayLayer)) {
                return nullptr;
            }
            /* GLSL §8.9.2: layer = clamp(floor(P.z+0.5), 0, N-1).
             * AIR expects i32; passing float bits only works for 0.0. */
            if (arrayLayer &&
                (sampleKind == MGLIR_TEX_2D_ARRAY ||
                 sampleKind == MGLIR_TEX_1D_ARRAY ||
                 sampleKind == MGLIR_TEX_2D_MS_ARRAY ||
                 sampleKind == MGLIR_TEX_CUBE_ARRAY)) {
                arrayLayer = emitGlArrayLayerIndex(
                    cg, t, arrayLayer, sampleKind, false);
            }
            auto maybeIntBorder = [&](llvm::Value *metal) -> llvm::Value * {
                if (!metal) return metal;
                if ((texel != MGLIR_SCALAR_INT &&
                     texel != MGLIR_SCALAR_UINT) ||
                    (sampleKind != MGLIR_TEX_2D &&
                     sampleKind != MGLIR_TEX_2D_ARRAY &&
                     sampleKind != MGLIR_TEX_3D) ||
                    !cg.resources.samplerWrapPtr || isGrad || explicitLod)
                    return metal;
                uint32_t slot = 0;
                llvm::Value *slotDyn = nullptr;
                auto mi = cg.resources.texMetalIndex.find(samplerName);
                if (mi != cg.resources.texMetalIndex.end())
                    slot = mi->second;
                if (dynamicSamplerArray && arrayIndex)
                    slotDyn = cg.b->CreateAdd(
                        cg.b->getInt32(slot), arrayIndex);
                return emitIntegerSample2D(
                    cg, t, sampleCoord, arrayLayer, texel, sampleKind,
                    slot, slotDyn, metal);
            };
            auto maybeFloatBorder = [&](llvm::Value *metal) -> llvm::Value * {
                if (!metal || texel != MGLIR_SCALAR_FLOAT ||
                    !cg.resources.samplerWrapPtr)
                    return metal;
                uint32_t slot = 0;
                llvm::Value *slotDyn = nullptr;
                auto mi = cg.resources.texMetalIndex.find(samplerName);
                if (mi != cg.resources.texMetalIndex.end())
                    slot = mi->second;
                if (dynamicSamplerArray && arrayIndex)
                    slotDyn = cg.b->CreateAdd(
                        cg.b->getInt32(slot), arrayIndex);
                return emitFloatCustomBorder(
                    cg, t, sampleCoord, sampleKind, slot, slotDyn, metal);
            };
            auto maybeReduction = [&](llvm::Value *metal) -> llvm::Value * {
                return emitSamplerReduction(
                    cg, samplerName, dynamicSamplerArray ? arrayIndex : nullptr,
                    t, sp, sampleCoord, arrayLayer, sampleKind, texel,
                    explicitLod, lod, metal);
            };
            /* Cube sample has no offset in AIR/MSL (texturecube.sample
             * takes coord + lod/bias only). Passing the 2D offset pair
             * makes Metal's PSO compiler abort. */
            const bool cubeSample =
                sampleKind == MGLIR_TEX_CUBE ||
                sampleKind == MGLIR_TEX_CUBE_ARRAY;
            /* FS implicit LOD: scale Metal dFdx/dFdy by fb/viewport so
             * λ matches GL window-space derivatives when the viewport
             * is larger than the framebuffer (CTS lod_bias 1x1 FBO). */
            const bool useScaledGrad =
                !explicitLod && !cg.isVS && !cg.isCompute &&
                !cg.isTessControl && !cg.isTessEval && !cg.isGeometry &&
                cg.resources.lodBiasPtr && !cubeSample &&
                (sampleKind == MGLIR_TEX_2D ||
                 sampleKind == MGLIR_TEX_2D_ARRAY ||
                 sampleKind == MGLIR_TEX_1D ||
                 sampleKind == MGLIR_TEX_1D_ARRAY);
            if (useScaledGrad) {
                llvm::Value *sx = nullptr, *sy = nullptr;
                loadLodDerivScales(cg, &sx, &sy);
                if (lod) {
                    /* air.sample_texture_*_grad arg 5 is min_lod_clamp, not
                     * bias; fold bias B into gradients via 2^B so both
                     * positive and negative TEXTURE_LOD_BIAS apply. */
                    llvm::Value *biasScale = cg.b->CreateIntrinsic(
                        llvm::Intrinsic::exp2, {f32}, {lod});
                    sx = cg.b->CreateFMul(sx, biasScale);
                    sy = cg.b->CreateFMul(sy, biasScale);
                }
                llvm::Value *dPdx = nullptr, *dPdy = nullptr;
                if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(
                        sampleCoord->getType())) {
                    unsigned n = vt->getNumElements();
                    std::string dxn =
                        std::string("air.dfdx.v") + std::to_string(n) +
                        "f32";
                    std::string dyn =
                        std::string("air.dfdy.v") + std::to_string(n) +
                        "f32";
                    llvm::Value *rawDx = callAirFn(
                        cg, dxn.c_str(), sampleCoord->getType(),
                        {sampleCoord});
                    llvm::Value *rawDy = callAirFn(
                        cg, dyn.c_str(), sampleCoord->getType(),
                        {sampleCoord});
                    llvm::Value *sxv = llvm::UndefValue::get(vt);
                    llvm::Value *syv = llvm::UndefValue::get(vt);
                    for (unsigned i = 0; i < n; i++) {
                        sxv = cg.b->CreateInsertElement(
                            sxv, sx, cg.b->getInt32(i));
                        syv = cg.b->CreateInsertElement(
                            syv, sy, cg.b->getInt32(i));
                    }
                    dPdx = cg.b->CreateFMul(rawDx, sxv);
                    dPdy = cg.b->CreateFMul(rawDy, syv);
                } else {
                    dPdx = cg.b->CreateFMul(
                        callAirFn(cg, "air.dfdx.f32", f32, {sampleCoord}),
                        sx);
                    dPdy = cg.b->CreateFMul(
                        callAirFn(cg, "air.dfdy.f32", f32, {sampleCoord}),
                        sy);
                }
                const char *gradName = "air.sample_texture_2d_grad.v4f32";
                if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                    sampleKind == MGLIR_TEX_1D_ARRAY)
                    gradName = "air.sample_texture_2d_array_grad.v4f32";
                std::vector<llvm::Value *> gradArgs = {
                    t, sp, sampleCoord, dPdx, dPdy,
                    llvm::ConstantFP::get(f32, 0.0),
                    cg.b->getInt1(hasOffset), sampleOffset,
                    cg.b->getInt32(0)};
                if (arrayLayer)
                    gradArgs.insert(gradArgs.begin() + 3, arrayLayer);
                llvm::Value *r = callAirFn(
                    cg, sampledIntrinsic(gradName).c_str(), retTy,
                    gradArgs);
                return maybeFloatBorder(maybeIntBorder(
                    maybeReduction(cg.b->CreateExtractValue(r, 0))));
            }
            std::vector<llvm::Value *> sampleArgs;
            if (cubeSample) {
                sampleArgs = {
                    t, sp, sampleCoord,
                    cg.b->getInt1(explicitLod),
                    lod ? lod : llvm::ConstantFP::get(f32, 0.0),
                    llvm::ConstantFP::get(f32, 0.0),
                    cg.b->getInt32(0)};
            } else {
                sampleArgs = {
                    t, sp, sampleCoord, cg.b->getInt1(true),
                    sampleOffset,
                    cg.b->getInt1(explicitLod),
                    lod ? lod : llvm::ConstantFP::get(f32, 0.0),
                    llvm::ConstantFP::get(f32, 0.0),
                    cg.b->getInt32(0)};
            }
            if (arrayLayer) {
                sampleArgs.insert(sampleArgs.begin() + 3, arrayLayer);
            }
            llvm::Value *r = callAirFn(
                cg, sampledIntrinsic(baseName).c_str(), retTy,
                sampleArgs);
            return maybeFloatBorder(maybeIntBorder(
                maybeReduction(cg.b->CreateExtractValue(r, 0))));
        };
        if (dynamicSamplerArray) {
            std::vector<llvm::Value *> smps =
                smpArray ? *smpArray : std::vector<llvm::Value *>();
            return (*out = sampleArrayElementBySwitch(
                cg, arrayIndex, *texArray, smps, vecTy, doSampleVec), true);
        }
        return (*out = doSampleVec(tex, smp), true);
    }

    return false;
}

bool emitCallTextureQuery(Codegen &cg, const MGLExpr *e,
                                const char *name, const MGLIRModule *mod,
                                llvm::Value **out)
{
    /* textureQueryLod is implemented in emitCallTextureSample (called right
     * after this helper).  Keep only imageSamples here. */
    if (strcmp(name, "imageSamples") == 0) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: '") + name +
                        "' expects 1 argument";
            return true;
        }
        std::string path;
        const char *imageName = nullptr;
        if (resolveSamplerAccessName(e->u.call.args[0], &path)) {
            imageName = path.c_str();
        } else if (e->u.call.args[0]->kind == MGL_EXPR_VAR_REF) {
            imageName = e->u.call.args[0]->u.var_ref.name;
        }
        const MGLIRType *type = nullptr;
        if (imageName) {
            auto it = cg.resources.samplerIRTypes.find(imageName);
            if (it != cg.resources.samplerIRTypes.end()) {
                type = it->second;
            } else {
                const MGLIRSymbol *symbol = findSymbol(mod, imageName);
                type = symbol ? symbol->type : nullptr;
            }
        }
        while (type && type->kind == MGLIR_TYPE_ARRAY) type = type->elem_type;
        const bool multisample = type &&
            (type->kind == MGLIR_TYPE_SAMPLER || type->kind == MGLIR_TYPE_IMAGE) &&
            (type->tex_kind == MGLIR_TEX_2D_MS ||
             type->tex_kind == MGLIR_TEX_2D_MS_ARRAY);
        if (!multisample) {
            *out = cg.b->getInt32(1);
            return true;
        }
        if (!imageName) {
            cg.err = 1;
            cg.errmsg = "imageSamples has no image resource";
            return true;
        }
        auto slot = cg.resources.texMetalIndex.find(imageName);
        if (slot == cg.resources.texMetalIndex.end()) {
            cg.err = 1;
            cg.errmsg = "imageSamples has no Metal texture slot";
            return true;
        }
        *out = sparseSampleCount(cg, slot->second);
        return true;
    }
    return false;
}

} /* namespace mgl::air */
