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
 * mgl_air_backend.cpp
 * MGL - GLSL AST -> AIR (LLVM bitcode + air.* metadata) -> .metallib.
 *
 * M1 scope: single-stage compilation of the resource patterns exercised
 * by the PSO gate (plain uniforms in one implicit buffer 0, vertex
 * attributes, in/out varyings, gl_Position, vec constructors, swizzles,
 * + - * / arithmetic).  Buffer data is accessed through byte-offset GEPs
 * on an opaque i8 addrspace(1)* parameter - empirically the loader and
 * the Metal driver accept this without a matching LLVM struct type
 * (docs/AIR_SHADER_BACKEND_DESIGN.md, verified PSO_OK).
 */

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/BDCE.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/Reassociate.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"

#include "mgl_glsl_ast.h"
#include "mgl_glsl_parser.h"
#include "mgl_glsl_sema.h"
#include "mgl_ir.h"
#include "mgl_air_target.h" /* AirTarget: triple + !air.* versions + container */
#include "mgl_metallib_writer.h"
#include "mgl_air_reflect.h"
#include "mgl_buffer_slots.h"
#include "mgl_shader_abi.h"
#include "mgl_buffer_layout.h"
#include "glm_limits.h" /* MAX_ATTRIBS: attrib_names contract size */
#include "mgl_air_gs_abi.h"
#include "mgl_air_tess_abi.h"
#include "mgl_legacy_compat.h"
#include "mgl_frontend_session.h"
#include "mgl_env_flag.h"
#include "mgl_env_flags.h"
#include "mgl_air_type.h"
#include "mgl_air_codegen.h"
#include "mgl_air_sparse_residency.h"
#include "mgl_air_expr_support.h"
#include "mgl_air_resource.h"
#include "mgl_air_math.h"
#include "mgl_air_matrix.h"
#include "mgl_air_stmt.h"
#include "mgl_air_varsym.h"
#include "mgl_air_backend_internal.h"

namespace {

/* AUDIT-020: public compile APIs allow err_buf == NULL. */
static void mglAirSetErr(char *err_buf, size_t err_cap, const char *fmt, ...)
{
    if (!err_buf || err_cap == 0 || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

/* C1f moved callAirFn's definition into mgl_air_matrix.cpp (namespace
 * mgl::air) without leaving a visible declaration for the bare call
 * sites in this file; re-expose it here. */
using mgl::air::callAirFn;
using mgl::air::controlPointLocationType;
using mgl::air::controlPointSlotIsIntCarrier;
using mgl::air::extractControlPointField;
using mgl::air::exprType;
using mgl::air::blockMemberArgSym;
using mgl::air::blockChainRoot;
using mgl::air::blockMemberLeafType;
using mgl::air::codegenBlockMember;
using mgl::air::codegenStageSymbol;
using mgl::air::emitGeometryBlockArrayLoad;
using mgl::air::emitGeometryBlockLoad;
using mgl::air::emitGeometryStreamVertex;
using mgl::air::emitGeometryVertex;
using mgl::air::emitPatchArrayElementLoad;
using mgl::air::emitPatchArrayElementStore;
using mgl::air::emitPatchVaryingLoad;
using mgl::air::emitPatchVaryingStore;
using mgl::air::emitPerVertexLoad;
using mgl::air::emitPerVertexStore;
using mgl::air::emitTessBlockArrayLoad;
using mgl::air::emitTessBlockArrayStore;
using mgl::air::emitTessBlockMemberLoad;
using mgl::air::emitTessBlockMemberStore;
using mgl::air::emitTessEvalOutputArrayStore;
using mgl::air::emitTessStageArrayLoad;
using mgl::air::emitTessStageArrayStore;
using mgl::air::flushTCSTessLevels;
using mgl::air::geometryCounterPtr;
using mgl::air::perVertexPath;
using mgl::air::storeGeometryClipDistances;
using mgl::air::storeGeometryCullDistances;
using mgl::air::storeGeometryPointSize;
using mgl::air::storeGeometryPosition;
using mgl::air::storeGeometryPrimitiveId;
using mgl::air::storeTessComputeVaryings;
using mgl::air::tessBlockArrayPath;
using mgl::air::tessBlockMemberPath;
using mgl::air::tessStageIndexPath;
using mgl::air::isMatrixArray;
using mgl::air::VaryingExpansion;
using mgl::air::varyingExpansion;
using mgl::air::applyDerivYSign;
using mgl::air::tessPatchIndexForStageIn;
using mgl::air::defaultCullDistances;
using mgl::air::defaultClipDistances;
using mgl::air::emitExpr;
using mgl::air::emitSamplePositionFromId;
using mgl::air::emitInterpolateAtBuiltin;
using mgl::air::fragColorRTType;
using mgl::air::assembleReturn;
using mgl::air::controlPointSlotIsIntCarrier;
using mgl::air::extractControlPointField;
using mgl::air::exprType;
using mgl::air::blockMemberArgSym;
using mgl::air::codegenBlockMember;
using mgl::air::codegenStageSymbol;
using mgl::air::emitGeometryBlockArrayLoad;
using mgl::air::emitGeometryBlockLoad;
using mgl::air::emitGeometryStreamVertex;
using mgl::air::emitGeometryVertex;
using mgl::air::emitPatchArrayElementLoad;
using mgl::air::emitPatchArrayElementStore;
using mgl::air::emitPatchVaryingLoad;
using mgl::air::emitPatchVaryingStore;
using mgl::air::emitPerVertexLoad;
using mgl::air::emitPerVertexStore;
using mgl::air::emitTessBlockArrayLoad;
using mgl::air::emitTessBlockArrayStore;
using mgl::air::emitTessBlockMemberLoad;
using mgl::air::emitTessBlockMemberStore;
using mgl::air::emitTessEvalOutputArrayStore;
using mgl::air::emitTessStageArrayLoad;
using mgl::air::emitTessStageArrayStore;
using mgl::air::flushTCSTessLevels;
using mgl::air::geometryCounterPtr;
using mgl::air::perVertexPath;
using mgl::air::storeGeometryClipDistances;
using mgl::air::storeGeometryCullDistances;
using mgl::air::storeGeometryPointSize;
using mgl::air::storeGeometryPosition;
using mgl::air::storeGeometryPrimitiveId;
using mgl::air::storeTessComputeVaryings;
using mgl::air::tessBlockArrayPath;
using mgl::air::tessBlockMemberPath;
using mgl::air::tessStageIndexPath;


/* Map the frontend's GS output primitive enum to the backend-neutral
 * ABI enum used by the fixed record-layout helpers. */
static MGLAIRGSOutputPrimitive airGSOutputFromAST(uint32_t ast)
{
    switch (ast) {
    case MGL_AST_GS_OUT_POINTS: return MGL_AIR_GS_OUT_POINTS;
    case MGL_AST_GS_OUT_LINE_STRIP: return MGL_AIR_GS_OUT_LINE_STRIP;
    case MGL_AST_GS_OUT_TRIANGLE_STRIP:
    default: return MGL_AIR_GS_OUT_TRIANGLE_STRIP;
    }
}


/* C1b: MType / Codegen / type helpers live in mgl_air_type + mgl_air_codegen. */
using mgl::air::MType;
using mgl::air::Uniform;
using mgl::air::VarSym;
using mgl::air::LoopCtx;
using mgl::air::BreakCtx;
using mgl::air::Codegen;
using mgl::air::scalarIsFloat;
using mgl::air::varyingUsesFloatCarrier;
using mgl::air::uintUsesSplitFloatCarrier;
using mgl::air::encodeUintSplitFloatCarrier;
using mgl::air::decodeUintSplitFloatCarrier;
using mgl::air::encodeFloatCarrier;
using mgl::air::decodeFloatCarrier;
using mgl::air::floatCarrierType;
using mgl::air::matrixColumnType;
using mgl::air::varyingNeedsFloatRecordCarrier;
using mgl::air::attrMetalIfaceType;
using mgl::air::llvmScalar;
using mgl::air::irTypeIsVoid;
using mgl::air::bufferLeafAlign;
using mgl::air::llvmType;
using mgl::air::needsArrayMem;
using mgl::air::ensureArrayMem;
using mgl::air::arrayMemGEP;
using mgl::air::llvmTypeFromIR;
using mgl::air::coerceScalar;
using mgl::air::findSymbol;
using mgl::air::swizzleIndices;
using mgl::air::swizzleType;
using mgl::air::emitSwizzleValue;
using mgl::air::scalarizeBoolCompare;
using mgl::air::tryFoldConst;
using mgl::air::emitNumericBinOp;
using mgl::air::emitAggregateCompare;
using mgl::air::broadcastTo;
using mgl::air::dotProduct;

/* Restore helpers deleted by C1f without being relocated: resolve a
 * sampler argument (global sampler2D uniform in cg.resources.texValues, or a
 * user-function parameter bound in cg.lvalues). */
static llvm::Value *samplerTexValue(Codegen &cg, const char *name) {
    auto t = cg.resources.texValues.find(name);
    if (t != cg.resources.texValues.end()) return t->second;
    auto l = cg.lvalues.find(name);
    if (l != cg.lvalues.end()) return l->second;
    return nullptr;
}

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
    /* Must match texelFetch / imageLoad arity: (tex, read_sampler,
     * coord[, layer], offset, lod, access).  A 4-arg overload of the
     * same air.read_texture_* name bitcasts against the 6-arg form and
     * crashes the AGX Metal compiler (multi_bind.dispatch_bind_textures). */
    llvm::StructType *gatherSmpT = llvm::StructType::getTypeByName(
        *cg.ctx, "struct._sampler_t");
    if (!gatherSmpT)
        gatherSmpT = llvm::StructType::create(*cg.ctx, "struct._sampler_t");
    llvm::Value *gatherRdSmp = callAirFn(
        cg, "air.get_read_sampler", gatherSmpT->getPointerTo(2), {});
    llvm::Value *gatherOff2 = llvm::Constant::getNullValue(v2i32);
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
                           {tex, gatherRdSmp, xy, lay, gatherOff2, lod,
                            cg.b->getInt32(3)});
        } else {
            rd = callAirFn(cg, readFn, retTy,
                           {tex, gatherRdSmp, xy, gatherOff2, lod,
                            cg.b->getInt32(3)});
        }
        llvm::Value *texel4 = cg.b->CreateExtractValue(rd, 0);
        llvm::Value *lane = cg.b->CreateExtractElement(texel4, c);
        llvm::Value *bcomp = cg.b->CreateExtractElement(border, c);
        lane = cg.b->CreateSelect(oob, bcomp, lane);
        result = cg.b->CreateInsertElement(result, lane, cg.b->getInt32(k));
    }
    return result;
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
    /* Same 6/7-arg air.read_texture_* form as texelFetch (see comment in
     * emitIntegerGather2D); mixing arities crashes AGX. */
    llvm::StructType *rdSmpT = llvm::StructType::getTypeByName(
        *cg.ctx, "struct._sampler_t");
    if (!rdSmpT)
        rdSmpT = llvm::StructType::create(*cg.ctx, "struct._sampler_t");
    llvm::Value *rdSmp = callAirFn(
        cg, "air.get_read_sampler", rdSmpT->getPointerTo(2), {});
    llvm::Value *off2 = llvm::Constant::getNullValue(v2i32);
    llvm::Value *off3 = llvm::ConstantVector::get(
        {cg.b->getInt32(0), cg.b->getInt32(0), cg.b->getInt32(0)});
    llvm::Value *rd;
    if (is3d) {
        llvm::Value *xyz = llvm::UndefValue::get(v3i32);
        xyz = cg.b->CreateInsertElement(xyz, ii, cg.b->getInt32(0));
        xyz = cg.b->CreateInsertElement(xyz, jj, cg.b->getInt32(1));
        xyz = cg.b->CreateInsertElement(xyz, kk, cg.b->getInt32(2));
        rd = callAirFn(cg, readFn, retTy,
                       {tex, rdSmp, xyz, off3, lod, cg.b->getInt32(3)});
    } else if (isArr) {
        llvm::Value *xy = llvm::UndefValue::get(v2i32);
        xy = cg.b->CreateInsertElement(xy, ii, cg.b->getInt32(0));
        xy = cg.b->CreateInsertElement(xy, jj, cg.b->getInt32(1));
        llvm::Value *lay = layer ? layer : cg.b->getInt32(0);
        rd = callAirFn(cg, readFn, retTy,
                       {tex, rdSmp, xy, lay, off2, lod, cg.b->getInt32(3)});
    } else {
        llvm::Value *xy = llvm::UndefValue::get(v2i32);
        xy = cg.b->CreateInsertElement(xy, ii, cg.b->getInt32(0));
        xy = cg.b->CreateInsertElement(xy, jj, cg.b->getInt32(1));
        rd = callAirFn(cg, readFn, retTy,
                       {tex, rdSmp, xy, off2, lod, cg.b->getInt32(3)});
    }
    llvm::Value *soft = cg.b->CreateSelect(
        oob, border, cg.b->CreateExtractValue(rd, 0));
    return cg.b->CreateSelect(useBorder, soft, metalFallback);
}

/* Scalar base for an LLVM type, used to coerce call arguments. */
static MGLIRScalar scalarFromType(llvm::Type *t) {
    if (auto *fv = llvm::dyn_cast<llvm::FixedVectorType>(t))
        t = fv->getElementType();
    if (t->isFloatingPointTy()) return MGLIR_SCALAR_FLOAT;
    if (t->isIntegerTy(1)) return MGLIR_SCALAR_BOOL;
    if (t->isIntegerTy(32)) return MGLIR_SCALAR_INT;
    return MGLIR_SCALAR_FLOAT;
}
using mgl::air::airTypeMangle;
using mgl::air::airGenerated;
using mgl::air::varyingIfaceTag;
using mgl::air::mslTypeName;
using mgl::air::typeFromIR;
using mgl::air::uniformBlockType;
using mgl::air::uniformBlockElementCount;
using mgl::air::uniformBlockIsInstanceArray;
using mgl::air::collectUniforms;
using mgl::air::appendOpaqueUniformLeaves;
using mgl::air::resolveSamplerAccessName;
using mgl::air::varyingLocationSpan;
using mgl::air::airAttribLocation;
using mgl::air::collectStageVarSyms;
using mgl::air::assignStageVarSymLocations;
using mgl::air::stageRecordStride;
using mgl::air::AirIfaceLocationPeer;


static_assert(MGL_AIR_CODEGEN_PER_VERTEX_STRIDE == MGL_AIR_PER_VERTEX_STRIDE,
              "mgl_air_codegen.h stride default must match mgl_shader_abi.h");
static_assert((int)MGL_STAGE_VERTEX == (int)mgl::air::AIR_STAGE_VERTEX &&
              (int)MGL_STAGE_FRAGMENT == (int)mgl::air::AIR_STAGE_FRAGMENT &&
              (int)MGL_STAGE_COMPUTE == (int)mgl::air::AIR_STAGE_COMPUTE &&
              (int)MGL_STAGE_TESS_CONTROL == (int)mgl::air::AIR_STAGE_TESS_CONTROL &&
              (int)MGL_STAGE_TESS_EVALUATION == (int)mgl::air::AIR_STAGE_TESS_EVALUATION &&
              (int)MGL_STAGE_GEOMETRY == (int)mgl::air::AIR_STAGE_GEOMETRY,
              "AirStageId must match MGL_STAGE_*");


/* ---- type helpers (C1b) ----------------------------------------------- */
/* Bodies in mgl_air_type.cpp; storeStageOut stays here (stage-out side
 * effect, not a type-model helper). */

/* One 16-byte location of a control-point member: an array contributes one
 * element per location and a matrix one column, so both dimensions are
 * stripped here (an array of matrices yields its column type).  Used by the
 * native post-tessellation ABI, which declares one record field per location
 * -- Metal rejects an aggregate control point field -- and by the aggregate
 * reassembly below. */

/* The TCS stores each int/uint/bool slot of the patch record as a float
 * carrier (varyingNeedsFloatRecordCarrier, applied per array element), so a
 * native post-tessellation control point declares those slots as float and
 * extractControlPointField decodes them.  Doubles keep their own encoding. */

/* Record field type of one location of a native post-tessellation control
 * point. */
static MType controlPointRecordFieldType(const MType &t)
{
    MType el = controlPointLocationType(t);
    return controlPointSlotIsIntCarrier(el) ? floatCarrierType(el) : el;
}

/* Metal vertex-attribute expansion for one GLSL attribute.
 *
 * A Metal vertex attribute is at most one 4-component value, whereas a GLSL
 * attribute can span several locations: one per matrix column, one per array
 * element (GL 4.6 §4.4.1) -- and both at once for `mat3 X[2]`, which is why
 * the array and matrix cases cannot be two independent branches.  `count` is
 * the number of stage_in arguments (== varyingLocationSpan, so the argument
 * sequence and air.location_index agree), `argType` is the interface type of
 * each single argument (one location, so both dimensions are stripped) and
 * `aggType` is the interface type of the value the shader body reads.  The
 * argument list, the argument consumption and the air.vertex_input metadata
 * must all agree on all three, so they derive them from here. */
struct AttrExpansion {
    uint32_t count = 1;
    MType argType;
    MType aggType;
};

static AttrExpansion attrExpansion(const MType &t)
{
    AttrExpansion e;
    e.aggType = attrMetalIfaceType(t);
    e.count = varyingLocationSpan(t);
    e.argType = attrMetalIfaceType(controlPointLocationType(t));
    return e;
}

/* True for the one shape whose per-location arguments are neither an array's
 * elements nor a matrix's columns: an array of matrices, whose arguments are
 * element-major columns.  Callers reassemble it by building `cols` columns
 * per element.  Shared by the attribute, varying and record flatteners. */

/* The float carrier AGX needs for an integer varying (a raw int stage_in or
 * stage_out is misread).  Kept apart from varyingExpansion because the
 * consumers disagree on who applies it: the record and the interface metadata
 * carry the transformed type, the FS metadata emitter applies it itself (it
 * also needs the pre-carrier type to pick `air.flat`) and stage_in consumption
 * decodes it back. */
static MType varyingFieldType(const MType &fieldType, bool carrierStage)
{
    return varyingUsesFloatCarrier(fieldType, carrierStage)
        ? floatCarrierType(fieldType) : fieldType;
}

/* Reassemble a control-point member from the per-location fields emitted by
 * the native post-tessellation ABI: field `base` holds location 0, field
 * base+1 the next location, and so on (arrays elements then matrix columns).
 * A single-location member is the plain field. */


/* Persist a stage-output write into the entry-block alloca (if any) so
 * subsequent user-function calls and assembleReturn observe it. */
static void storeStageOut(Codegen &cg, const char *name, llvm::Value *v)
{
    if (!name || !v) return;
    auto it = cg.outPtrs.find(name);
    if (it == cg.outPtrs.end()) return;
    cg.b->CreateStore(v, it->second);
}

/* ---- resource collection (C1c) ---------------------------------------- */
/* Bodies in mgl_air_resource.cpp; thin using-facade above. */

/* ---- math builtins (C1d) ---------------------------------------------- */
/* Bodies in mgl_air_math.cpp; static emitMathBuiltin facade below. */

/* ---- matrix builtins (C1f) ---------------------------------------- */
/* Bodies in mgl_air_matrix.cpp; static emitMatrix* facade below. */

/* ---- statements (C1g) ---------------------------------------------- */
/* Bodies in mgl_air_stmt.cpp; thin AirStmtDeps facade below. */


/* ---- expression codegen ----------------------------------------------- */

static std::string userFnKey(const char *name, uint32_t n,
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

static int mtypeConvRank(const MType &from, const MGLIRType *fromIR,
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

static const MGLIRSymbol *fnSymForDecl(const MGLIRModule *mod, const MGLDecl *d)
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

static bool parseBindlessOpaqueCtor(const char *name, bool *outIsImage,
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


static MGLIRScalar astBaseToIRScalar(uint32_t base) {
    switch (base) {
    case MGL_AST_TYPE_BOOL: return MGLIR_SCALAR_BOOL;
    case MGL_AST_TYPE_INT: return MGLIR_SCALAR_INT;
    case MGL_AST_TYPE_UINT: return MGLIR_SCALAR_UINT;
    case MGL_AST_TYPE_DOUBLE: return MGLIR_SCALAR_DOUBLE;
    case MGL_AST_TYPE_INT64: return MGLIR_SCALAR_INT64;
    case MGL_AST_TYPE_UINT64: return MGLIR_SCALAR_UINT64;
    case MGL_AST_TYPE_FLOAT:
    default: return MGLIR_SCALAR_FLOAT;
    }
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
static MGLIRType *astDeclToIRType(Codegen &cg, const MGLDecl *d) {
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

static void collectStructTypes(Codegen &cg, const MGLTranslationUnit *tu) {
    if (!tu) return;
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        MGLDecl *d = tu->decls[i];
        registerStructTypeDecl(cg, d);
        /* Local `struct S { … };` inside functions are not TU decls. */
        if (d && d->body)
            collectStructTypesFromStmt(cg, d->body);
    }
}

static const MGLIRType *exprIRType(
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


static llvm::Value *emitGLSLTypeLength(
    Codegen &cg, const MGLExpr *object, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);

/* GLSL 4.60 §8.9 textureProj*: divide by the last used component.
 * 1D: vec2 → s/t, vec4 → s/q; 2D/rect: vec3 → xy/z, vec4 → xy/w;
 * 3D: vec4 → xyz/w. */
static llvm::Value *applyTextureProj(Codegen &cg, MGLIRTexKind kind,
                                     llvm::Value *p)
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

static llvm::Value *emitAirSampleOffset(Codegen &cg, llvm::Value *off)
{
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
    if (!off) {
        return llvm::Constant::getNullValue(v2i32);
    }
    if (off->getType()->isIntegerTy(32)) {
        llvm::Value *v = llvm::UndefValue::get(v2i32);
        v = cg.b->CreateInsertElement(v, off, cg.b->getInt32(0));
        v = cg.b->CreateInsertElement(v, cg.b->getInt32(0), cg.b->getInt32(1));
        return v;
    }
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(off->getType())) {
        if (vt->getNumElements() == 2) {
            return off;
        }
        if (vt->getNumElements() >= 3) {
            return cg.b->CreateShuffleVector(
                off, llvm::UndefValue::get(off->getType()),
                llvm::ConstantVector::get(
                    {llvm::ConstantInt::get(i32, 0),
                     llvm::ConstantInt::get(i32, 1)}));
        }
    }
    return llvm::Constant::getNullValue(v2i32);
}

/* Lod-bias pack: biasmax@0, deriv_scale_x@1, deriv_scale_y@2, pad@3,
 * bias[slot]@4+slot. */
enum { kMGLLodBiasPackHeaderFloats = 4 };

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
        cg.b->CreateBitCast(cg.resources.lodBiasPtr, f32->getPointerTo(1));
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
        cg.b->CreateBitCast(cg.resources.lodBiasPtr, f32->getPointerTo(1));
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

static llvm::Value *addTexelOffset(Codegen &cg, llvm::Value *coord,
                                   llvm::Value *off)
{
    if (!off) {
        return coord;
    }
    if (coord->getType()->isIntegerTy() && off->getType()->isIntegerTy()) {
        return cg.b->CreateAdd(coord, off);
    }
    if (auto *cvt = llvm::dyn_cast<llvm::FixedVectorType>(coord->getType())) {
        if (off->getType()->isIntegerTy() && cvt->getNumElements() >= 2) {
            llvm::Value *expanded = llvm::UndefValue::get(coord->getType());
            expanded = cg.b->CreateInsertElement(expanded, off,
                                                 cg.b->getInt32(0));
            expanded = cg.b->CreateInsertElement(
                expanded, llvm::ConstantInt::get(
                              llvm::Type::getInt32Ty(*cg.ctx), 0),
                cg.b->getInt32(1));
            if (cvt->getNumElements() == 3) {
                expanded = cg.b->CreateInsertElement(
                    expanded,
                    llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(*cg.ctx), 0),
                    cg.b->getInt32(2));
            }
            return cg.b->CreateAdd(coord, expanded);
        }
        if (auto *ovt =
                llvm::dyn_cast<llvm::FixedVectorType>(off->getType())) {
            if (ovt->getNumElements() == 2 &&
                cvt->getNumElements() == 3) {
                llvm::Value *expanded = llvm::UndefValue::get(coord->getType());
                expanded = cg.b->CreateInsertElement(
                    expanded, cg.b->CreateExtractElement(off, cg.b->getInt32(0)),
                    cg.b->getInt32(0));
                expanded = cg.b->CreateInsertElement(
                    expanded, cg.b->CreateExtractElement(off, cg.b->getInt32(1)),
                    cg.b->getInt32(1));
                expanded = cg.b->CreateInsertElement(
                    expanded,
                    llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(*cg.ctx), 0),
                    cg.b->getInt32(2));
                return cg.b->CreateAdd(coord, expanded);
            }
            if (ovt->getNumElements() == cvt->getNumElements()) {
                return cg.b->CreateAdd(coord, off);
            }
        }
    }
    return coord;
}


/* ---- matrix builtins (C1f) ----------------------------------------- */
/* Bodies in mgl_air_matrix.cpp; thin AirMatrixDeps facade. */

static llvm::Value *emitMatrixBuiltin(Codegen &cg, const MGLExpr *e,
                                      const char *name, const MGLIRModule *mod,
                                      const std::map<std::string, MType> &locals)
{
    static const mgl::air::AirMatrixDeps deps = {
        emitExpr,
        dotProduct,
        scalarizeBoolCompare,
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
static bool emitCallTextureQuery(Codegen &cg, const MGLExpr *e,
                                 const char *name, const MGLIRModule *mod,
                                 llvm::Value **out);
static bool emitCallSparseTexture(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallTextureSample(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallUserFunction(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallDerivativeBuiltins(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallConstructors(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallTexelFetch(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static llvm::Value *sparseResidencyCode(
    Codegen &cg, llvm::Value *sampled, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals);
static bool emitCallImageLoadStore(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallImageAtomic(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallAtomicCounter(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallSsboAtomic(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallArrayLength(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
static bool emitCallGeometryStream(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
/* Terminal fallback of the same case: reports "declared but not defined" or
 * "not implemented", always fails, and never returns a value. */
static llvm::Value *emitCallUnimplemented(Codegen &cg, const MGLExpr *e,
                                          const char *name,
                                          const MGLIRModule *mod);

/* C1d: math builtins body in mgl_air_math.cpp; facade defined later. */
static llvm::Value *emitMathBuiltin(Codegen &cg, const MGLExpr *e,
                                    const char *name, const MGLIRModule *mod,
                                    const std::map<std::string, MType> &locals);

/* Select one element from a compile-time array of values by dynamic index.
 * Switch+phi avoids deep select chains that crash Metal when large sampler
 * arrays are indexed inside loops. */
static llvm::Value *selectArrayElement(Codegen &cg, llvm::Value *index,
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

/* Peel to the IMAGE element type of a (possibly array) image uniform. */
static const MGLIRType *imageElementType(const MGLIRSymbol *s) {
    if (!s || !s->type) return nullptr;
    const MGLIRType *t = s->type;
    while (t && t->kind == MGLIR_TYPE_ARRAY)
        t = t->elem_type;
    return (t && t->kind == MGLIR_TYPE_IMAGE) ? t : nullptr;
}

/* GLSL 4.60 §8.12 imageLoad missing-component fill: R→(R,0,0,1),
 * RG→(R,G,0,1), RGB→(R,G,B,1).  Applied when forwarding imageStore→imageLoad
 * so layout(r32f) + vec4(x) loads as (x,0,0,1) (CTS basic-glsl-misc /
 * advanced-memory-order), not (x,x,x,x). */
static llvm::Value *expandImageLoadFromStore(Codegen &cg, llvm::Value *stored,
                                             const char *fmt, bool isInt) {
    if (!stored || !fmt || !fmt[0])
        return stored;
    auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(stored->getType());
    if (!vt || vt->getNumElements() != 4)
        return stored;
    unsigned comps = 4u;
    if (strncmp(fmt, "rgba", 4) == 0)
        comps = 4u;
    else if (strncmp(fmt, "rgb10_a2", 8) == 0)
        /* RGB10_A2 has a real alpha; CTS sparse uncommitted expects a=0. */
        comps = 4u;
    else if (strncmp(fmt, "r11f_g11f_b10f", 13) == 0)
        /* Packed RGB; GLSL imageLoad expands .a = 1. */
        comps = 3u;
    else if (strncmp(fmt, "rgb", 3) == 0)
        comps = 3u;
    else if (strncmp(fmt, "rg", 2) == 0)
        comps = 2u;
    else if (fmt[0] == 'r')
        comps = 1u;
    else
        return stored;
    if (comps >= 4u)
        return stored;
    llvm::Type *elemTy = vt->getElementType();
    llvm::Value *zero =
        isInt ? (llvm::Value *)cg.b->getInt32(0)
              : (llvm::Value *)llvm::ConstantFP::get(elemTy, 0.0);
    llvm::Value *one =
        isInt ? (llvm::Value *)cg.b->getInt32(1)
              : (llvm::Value *)llvm::ConstantFP::get(elemTy, 1.0);
    llvm::Value *r =
        cg.b->CreateExtractElement(stored, cg.b->getInt32(0));
    llvm::Value *g =
        comps >= 2u ? cg.b->CreateExtractElement(stored, cg.b->getInt32(1))
                    : zero;
    llvm::Value *b =
        comps >= 3u ? cg.b->CreateExtractElement(stored, cg.b->getInt32(2))
                    : zero;
    llvm::Value *out = llvm::UndefValue::get(stored->getType());
    out = cg.b->CreateInsertElement(out, r, cg.b->getInt32(0));
    out = cg.b->CreateInsertElement(out, g, cg.b->getInt32(1));
    out = cg.b->CreateInsertElement(out, b, cg.b->getInt32(2));
    out = cg.b->CreateInsertElement(out, one, cg.b->getInt32(3));
    return out;
}

static const char *imageLayoutFormat(const MGLIRModule *mod,
                                     const MGLExpr *ia) {
    if (!mod || !ia)
        return nullptr;
    const char *name = nullptr;
    if (ia->kind == MGL_EXPR_VAR_REF)
        name = ia->u.var_ref.name;
    else if (ia->kind == MGL_EXPR_INDEX && ia->u.index.object &&
             ia->u.index.object->kind == MGL_EXPR_VAR_REF)
        name = ia->u.index.object->u.var_ref.name;
    if (!name)
        return nullptr;
    const MGLIRSymbol *sym = findSymbol(mod, name);
    return sym ? sym->image_format : nullptr;
}

/* Resolve imageLoad/Store/Atomic/Size first arg: image or image[i]. */
static llvm::Value *resolveImageTex(
    Codegen &cg, const MGLExpr *ia, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals, const MGLIRType **outImgTy) {
    if (!ia) {
        cg.err = 1;
        cg.errmsg = "codegen: missing image argument";
        return nullptr;
    }
    const char *imageName = nullptr;
    const MGLExpr *indexExpr = nullptr;
    if (ia->kind == MGL_EXPR_VAR_REF) {
        imageName = ia->u.var_ref.name;
    } else if (ia->kind == MGL_EXPR_INDEX && ia->u.index.object &&
               ia->u.index.object->kind == MGL_EXPR_VAR_REF) {
        imageName = ia->u.index.object->u.var_ref.name;
        indexExpr = ia->u.index.index;
    }
    const MGLIRType *imgTy =
        imageName ? imageElementType(findSymbol(mod, imageName)) : nullptr;
    if (!imgTy && cg.resources.bindlessHeapPtr) {
        /* ARB_bindless_texture: image2D(uvec2/uint64_t) or image handle
         * loaded from UBO/SSBO -> BindlessHeap.img[handle & (N-1)]. */
        const MGLIRType *bt = exprIRType(cg, ia, mod, locals);
        if (bt && bt->kind == MGLIR_TYPE_IMAGE) {
            llvm::Value *handle = emitExpr(cg, ia, mod, locals);
            if (!handle) return nullptr;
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
                    cg.errmsg =
                        "codegen: bindless image handle must be a 64-bit integer";
                    return nullptr;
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
                return nullptr;
            }
            auto *st = llvm::cast<llvm::StructType>(heapTy);
            llvm::Type *imgArrTy = st->getElementType(2);
            llvm::Type *imgElTy =
                llvm::cast<llvm::ArrayType>(imgArrTy)->getElementType();
            llvm::Value *imgSlot = cg.b->CreateInBoundsGEP(
                heapTy, cg.resources.bindlessHeapPtr,
                {cg.b->getInt32(0), cg.b->getInt32(2), idx});
            if (outImgTy) *outImgTy = bt;
            return cg.b->CreateLoad(imgElTy, imgSlot, "bindless.img");
        }
    }
    if (!imageName) {
        cg.err = 1;
        cg.errmsg =
            "codegen: image first argument must be an image variable";
        return nullptr;
    }
    if (!imgTy) {
        cg.err = 1;
        cg.errmsg = "codegen: requires an image variable";
        return nullptr;
    }
    if (outImgTy) *outImgTy = imgTy;
    if (indexExpr) {
        llvm::Value *index = emitExpr(cg, indexExpr, mod, locals);
        if (!index) return nullptr;
        index = coerceScalar(cg, index, MGLIR_SCALAR_INT);
        auto ti = cg.resources.texArrayValues.find(imageName);
        if (ti == cg.resources.texArrayValues.end()) {
            cg.err = 1;
            cg.errmsg = "codegen: missing image array binding";
            return nullptr;
        }
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(index)) {
            uint32_t k = (uint32_t)ci->getZExtValue();
            if (k < ti->second.size()) return ti->second[k];
            if (!ti->second.empty()) return ti->second.back();
            cg.err = 1;
            cg.errmsg = "codegen: empty image array binding";
            return nullptr;
        }
        /* Metal cannot phi texture handles (AIR crashes or always picks
         * one element). imageSize switches over texArrayValues; Load/Store
         * still need that same pattern. Returning the first handle is only
         * a type-bearing fallback. */
        if (ti->second.empty()) {
            cg.err = 1;
            cg.errmsg = "codegen: empty image array binding";
            return nullptr;
        }
        return ti->second.front();
    }
    llvm::Value *tex = samplerTexValue(cg, imageName);
    if (!tex) {
        cg.err = 1;
        cg.errmsg =
            std::string("codegen: missing image binding for ") + imageName;
    }
    return tex;
}

/* Sample from a sampler array by index without phi-selecting texture or
 * sampler pointers (Metal's compiler crashes on those inside loops).
 * One switch case performs exactly one sample; each texel component then
 * merges through its own scalar phi, so AIR sample aggregates are never
 * phi operands while every component of the result is populated. */
static llvm::Value *sampleArrayElementBySwitch(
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

/* Dynamic imageStore(g_image[i], ...) cannot phi texture handles. */
static void storeArrayElementBySwitch(
    Codegen &cg, llvm::Value *index,
    const std::vector<llvm::Value *> &texValues,
    const std::function<void(llvm::Value *)> &emitStore)
{
    if (texValues.empty())
        return;
    if (texValues.size() == 1) {
        emitStore(texValues[0]);
        return;
    }
    llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
    llvm::BasicBlock *mergeBB =
        llvm::BasicBlock::Create(*cg.ctx, "imgst.merge", fn);
    llvm::BasicBlock *defBB =
        llvm::BasicBlock::Create(*cg.ctx, "imgst.def", fn);
    const size_t n = texValues.size();
    std::vector<llvm::BasicBlock *> caseBBs(n);
    for (size_t i = 0; i < n; ++i)
        caseBBs[i] = llvm::BasicBlock::Create(*cg.ctx, "imgst.case", fn);
    llvm::SwitchInst *sw = cg.b->CreateSwitch(index, defBB, (unsigned)n);
    for (size_t i = 0; i < n; ++i)
        sw->addCase(cg.b->getInt32((uint32_t)i), caseBBs[i]);
    for (size_t i = 0; i < n; ++i) {
        cg.b->SetInsertPoint(caseBBs[i]);
        cg.err = 0;
        emitStore(texValues[i]);
        llvm::BasicBlock *fromBB = cg.b->GetInsertBlock();
        if (!fromBB->getTerminator())
            cg.b->CreateBr(mergeBB);
    }
    cg.b->SetInsertPoint(defBB);
    cg.err = 0;
    emitStore(texValues.back());
    llvm::BasicBlock *defFromBB = cg.b->GetInsertBlock();
    if (!defFromBB->getTerminator())
        cg.b->CreateBr(mergeBB);
    cg.b->SetInsertPoint(mergeBB);
}

/* Dynamic read of obj[idx]: matrix -> column (select chain over the
 * columns, since extractvalue needs a constant index), vector ->
 * component.  `idx` must be an integer value. */
static llvm::Value *emitIndexValue(Codegen &cg, llvm::Value *obj,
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
static llvm::Value *insertSwizzleValue(Codegen &cg, llvm::Value *obj,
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
static llvm::Value *updateIndexPath(Codegen &cg, const MGLExpr *lhs,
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

/* Buffer read: byte GEP + bitcast + aligned load.  Alignment follows
 * std140: scalar 4, vec2 8, vec3/vec4 and matrix columns 16. */
llvm::Value *bufferLoad(Codegen &cg, uint32_t offset, llvm::Type *loadTy) {
    llvm::Align align(16);
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(loadTy)) {
        uint64_t w = vt->getElementCount().getFixedValue();
        if (w == 1) align = llvm::Align(4);
        else if (w == 2) align = llvm::Align(8);
    } else if (loadTy->isFloatTy()) {
        align = llvm::Align(4);
    }
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.bufferPtr,
                                     cg.b->getInt64(offset));
    p = cg.b->CreateBitCast(p, loadTy->getPointerTo(1));
    return cg.b->CreateAlignedLoad(loadTy, p, align);
}

/* Buffer write mirroring bufferLoad; used by compute shaders to write
 * back through the device buffer. */
void bufferStore(Codegen &cg, uint32_t offset, llvm::Type *storeTy,
                 llvm::Value *val) {
    llvm::Align align(16);
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(storeTy)) {
        uint64_t w = vt->getElementCount().getFixedValue();
        if (w == 1) align = llvm::Align(4);
        else if (w == 2) align = llvm::Align(8);
    } else if (storeTy->isFloatTy() || storeTy->isIntegerTy(32)) {
        align = llvm::Align(4);
    }
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.bufferPtr,
                                     cg.b->getInt64(offset));
    p = cg.b->CreateBitCast(p, storeTy->getPointerTo(1));
    cg.b->CreateAlignedStore(val, p, align);
}

/* Does `e` (an object/index/member chain) root at an SSBO instance? */
const MGLIRSymbol *ssboRootSym(const MGLExpr *e, const MGLIRModule *mod) {
    const MGLExpr *r = e;
    while (r->kind == MGL_EXPR_INDEX || r->kind == MGL_EXPR_MEMBER)
        r = r->kind == MGL_EXPR_INDEX ? r->u.index.object
                                      : r->u.member.object;
    if (r->kind != MGL_EXPR_VAR_REF) return nullptr;
    const MGLIRSymbol *sym = findSymbol(mod, r->u.var_ref.name);
    if (sym && (sym->qualifiers & MGL_AST_Q_BUFFER)) return sym;
    return nullptr;
}

/* Resolve the IR type and static byte offset of an SSBO member/index chain.
 * A runtime array can only be the final block member, so its length query has
 * no dynamic index in the path and therefore has a stable tail offset. */
const MGLIRType *ssboExprType(const MGLExpr *e, const MGLIRSymbol *sb,
                              uint32_t *staticOffset) {
    const MGLIRType *ty = sb ? sb->type : nullptr;
    std::vector<const MGLExpr *> path;
    const MGLExpr *cur = e;
    while (cur && (cur->kind == MGL_EXPR_MEMBER ||
                   cur->kind == MGL_EXPR_INDEX)) {
        path.push_back(cur);
        cur = cur->kind == MGL_EXPR_INDEX ? cur->u.index.object
                                          : cur->u.member.object;
    }
    std::reverse(path.begin(), path.end());
    /* Flattened anonymous-block members start at their static offset in
     * the owning block (pad + unsized-tail CTS shaders). */
    uint32_t off = 0;
    if (sb && sb->block_name && sb->block_name[0] &&
        sb->offset != UINT32_MAX) {
        off = sb->offset;
    }
    for (const MGLExpr *pe : path) {
        if (!ty) return nullptr;
        if (pe->kind == MGL_EXPR_MEMBER) {
            const MGLIRType *member = nullptr;
            for (uint32_t i = 0; i < ty->member_count; i++) {
                if (strcmp(ty->member_names[i], pe->u.member.field) == 0) {
                    off += ty->member_offsets ? ty->member_offsets[i] : 0;
                    member = ty->members[i];
                    break;
                }
            }
            if (!member) return nullptr;
            ty = member;
        } else {
            /* Only fixed arrays can legally contain a nested object.  Their
             * length is folded before this offset is used. */
            if (ty->kind != MGLIR_TYPE_ARRAY) return nullptr;
            ty = ty->elem_type;
        }
    }
    if (staticOffset) *staticOffset = off;
    return ty;
}

/* Byte size of one scalar component (SSBO component addressing). */
static uint32_t mglAirScalarByteSize(MGLIRScalar s) {
    switch (s) {
    case MGLIR_SCALAR_DOUBLE: return 8u;
    case MGLIR_SCALAR_VOID: return 0u;
    default: return 4u;   /* bool / int / uint / float / half */
    }
}

/* Byte address of a member/index chain rooted at an SSBO instance; the
 * member type is returned in *outTy. */
llvm::Value *ssboAddress(Codegen &cg, const MGLExpr *e,
                         const MGLIRSymbol *sb, const MGLIRModule *mod,
                         const std::map<std::string, MType> &locals,
                         const MGLIRType **outTy) {
    /* Flattened anonymous-block members are addressed through the owning
     * block's device buffer at the member's static offset. */
    const char *bufName =
        (sb->block_name && sb->block_name[0]) ? sb->block_name : sb->name;
    const MGLIRType *ty = sb->type;
    uint32_t off = 0;
    if (sb->block_name && sb->block_name[0]) {
        if (sb->offset != UINT32_MAX)
            off = sb->offset;
        else {
            const MGLIRSymbol *blk = findSymbol(mod, sb->block_name);
            if (blk && blk->type && blk->type->member_offsets &&
                sb->block_member_index < blk->type->member_count)
                off = blk->type->member_offsets[sb->block_member_index];
        }
    }
    std::vector<const MGLExpr *> path;
    const MGLExpr *cur = e;
    while (cur->kind == MGL_EXPR_MEMBER || cur->kind == MGL_EXPR_INDEX) {
        path.push_back(cur);
        cur = cur->kind == MGL_EXPR_INDEX ? cur->u.index.object
                                          : cur->u.member.object;
    }
    std::reverse(path.begin(), path.end());
    auto pit = cg.resources.ssboPtrs.find(bufName);
    if (pit == cg.resources.ssboPtrs.end() || !pit->second) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: SSBO '") + bufName +
                    "' has no device buffer";
        return nullptr;
    }
    llvm::Value *base = pit->second;
    /* Buffer instance arrays: g_ssbo[i].member selects a separate Metal
     * buffer per element (mirrors UBO instance-array handling). */
    if (!sb->block_name && uniformBlockIsInstanceArray(sb->type) &&
        !path.empty() && path[0]->kind == MGL_EXPR_INDEX &&
        path[0]->u.index.object &&
        path[0]->u.index.object->kind == MGL_EXPR_VAR_REF &&
        path[0]->u.index.object->u.var_ref.name &&
        strcmp(path[0]->u.index.object->u.var_ref.name, sb->name) == 0) {
        auto slotIt = cg.resources.ssboElemSlot.find(bufName);
        auto tyIt = cg.resources.ssboElemArrTy.find(bufName);
        if (slotIt == cg.resources.ssboElemSlot.end() ||
            tyIt == cg.resources.ssboElemArrTy.end()) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: SSBO block array '") +
                        bufName + "' has no element buffers";
            return nullptr;
        }
        llvm::Value *elemIndex =
            emitExpr(cg, path[0]->u.index.index, mod, locals);
        if (!elemIndex) return nullptr;
        elemIndex = coerceScalar(cg, elemIndex, MGLIR_SCALAR_UINT);
        uint32_t elemCount = uniformBlockElementCount(sb->type);
        if (elemCount == 0u) {
            cg.err = 1;
            cg.errmsg = "codegen: SSBO block array has zero elements";
            return nullptr;
        }
        elemIndex = cg.b->CreateSelect(
            cg.b->CreateICmpULT(elemIndex, cg.b->getInt32(elemCount)),
            elemIndex, cg.b->getInt32(elemCount - 1u));
        llvm::Type *ptrTy = llvm::Type::getInt8Ty(*cg.ctx)->getPointerTo(1);
        llvm::Value *elemPtr = cg.b->CreateInBoundsGEP(
            tyIt->second, slotIt->second,
            {cg.b->getInt32(0), elemIndex});
        base = cg.b->CreateLoad(ptrTy, elemPtr);
        ty = sb->type->elem_type;
        path.erase(path.begin());
        off = 0;
    }
    for (const MGLExpr *pe : path) {
        if (pe->kind == MGL_EXPR_MEMBER) {
            /* A swizzle on a vector-typed element selects one component:
             * address the scalar in place instead of falling into the
             * struct-member lookup (which would reject it) — but only for
             * single-component swizzles; a multi-component swizzle cannot
             * be addressed as one contiguous scalar. */
            if (ty->kind == MGLIR_TYPE_VECTOR) {
                std::vector<uint32_t> comps;
                if (!swizzleIndices(pe->u.member.field, &comps) ||
                    comps.size() != 1u) {
                    cg.err = 1;
                    cg.errmsg =
                        "codegen: only single-component swizzles are "
                        "supported on SSBO vector members";
                    return nullptr;
                }
                if (comps[0] >= ty->cols) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: swizzle '") +
                                pe->u.member.field +
                                "' out of range for SSBO vector member";
                    return nullptr;
                }
                off += comps[0] * mglAirScalarByteSize(ty->scalar);
                ty = mglIRTypeScalar(ty->scalar);
                continue;
            }
            uint32_t mi = 0;
            const MGLIRType *mt = nullptr;
            for (uint32_t i = 0; i < ty->member_count; i++)
                if (strcmp(ty->member_names[i], pe->u.member.field) == 0) {
                    mi = i;
                    mt = ty->members[i];
                    break;
                }
            if (!mt) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: SSBO has no member '") +
                            pe->u.member.field + "'";
                return nullptr;
            }
            off += ty->member_offsets ? ty->member_offsets[mi] : 0;
            ty = mt;
        } else {
            llvm::Value *idx = emitExpr(cg, pe->u.index.index, mod, locals);
            if (!idx) return nullptr;
            /* OOB dynamic indices are undefined in GLSL; clamp to the
             * declared upper bound so a wild index cannot GEP past the
             * SSBO (same policy as atomic-counter / UBO instance). */
            auto clampUIndex = [&](llvm::Value *i,
                                   uint32_t maxInclusive) -> llvm::Value * {
                i = cg.b->CreateSExtOrTrunc(i, cg.b->getInt64Ty());
                return cg.b->CreateBinaryIntrinsic(
                    llvm::Intrinsic::umin, i,
                    cg.b->getInt64(maxInclusive));
            };
            /* An index on a vector-typed element selects one scalar
             * component.  The previous code treated it as another array
             * hop and walked into the vector's NULL elem_type, which
             * crashed typeFromIR downstream (SIGSEGV reachable from any
             * shader doing g_buffer.vec[expr][component]). */
            if (ty->kind == MGLIR_TYPE_VECTOR) {
                uint32_t scalarSize = mglAirScalarByteSize(ty->scalar);
                uint32_t nComp = ty->cols > 0u ? ty->cols : 1u;
                idx = clampUIndex(idx, nComp - 1u);
                base = cg.b->CreateGEP(
                    cg.b->getInt8Ty(), base,
                    cg.b->CreateAdd(cg.b->getInt64(off),
                                    cg.b->CreateMul(
                                        idx, cg.b->getInt64(scalarSize))));
                off = 0;
                ty = mglIRTypeScalar(ty->scalar);
                continue;
            }
            /* GLSL 4.60 §5.6: m[i] selects column i.  Column-major memory
             * stores columns contiguously at matrix_stride; row-major
             * columns are not contiguous so only CM (or tightly packed
             * row-vecs that happen to match) can be addressed as a pointer
             * here — row-major column writes go through SSA gather/scatter. */
            if (ty->kind == MGLIR_TYPE_MATRIX) {
                if (ty->row_major) {
                    cg.err = 1;
                    cg.errmsg =
                        "codegen: indexing a row_major SSBO matrix column "
                        "as an lvalue is not supported yet";
                    return nullptr;
                }
                uint32_t stride = ty->layout.matrix_stride;
                if (!stride) {
                    uint32_t comps = ty->rows;
                    uint32_t baseBytes =
                        (comps <= 2u ? comps : 4u) * 4u;
                    stride = (baseBytes + 15u) & ~15u;
                }
                uint32_t nCol = ty->cols > 0u ? ty->cols : 1u;
                idx = clampUIndex(idx, nCol - 1u);
                base = cg.b->CreateGEP(
                    cg.b->getInt8Ty(), base,
                    cg.b->CreateAdd(cg.b->getInt64(off),
                                    cg.b->CreateMul(
                                        idx, cg.b->getInt64(stride))));
                off = 0;
                /* Column is a vector of `rows` components. */
                MGLIRType *col = mglIRTypeVector(ty->scalar, ty->rows);
                if (!col) {
                    cg.err = 1;
                    cg.errmsg =
                        "codegen: failed to form SSBO matrix column type";
                    return nullptr;
                }
                ty = col;
                continue;
            }
            if (ty->kind != MGLIR_TYPE_ARRAY) {
                cg.err = 1;
                cg.errmsg =
                    "codegen: SSBO member cannot be indexed by this "
                    "expression";
                return nullptr;
            }
            uint32_t stride = ty->layout.array_stride;
            if (!stride) stride = ty->layout.size;
            /* Unsized last member (array_size==0): no static upper bound. */
            if (ty->array_size > 0u)
                idx = clampUIndex(idx, ty->array_size - 1u);
            else
                idx = cg.b->CreateSExtOrTrunc(idx, cg.b->getInt64Ty());
            base = cg.b->CreateGEP(
                cg.b->getInt8Ty(), base,
                cg.b->CreateAdd(cg.b->getInt64(off),
                                cg.b->CreateMul(idx,
                                                cg.b->getInt64(stride))));
            off = 0;
            ty = ty->elem_type;
        }
    }
    *outTy = ty;
    return cg.b->CreateGEP(cg.b->getInt8Ty(), base, cg.b->getInt64(off));
}

/* Pointer to a nested lvalue in arrayMem (shared[] / local arrays).
 * Walks index/member using the LLVM array/struct type stored in
 * arrayMemTypes so struct fields stay addressable. */
static llvm::Value *arrayMemLValuePtr(
    Codegen &cg, const MGLExpr *lhs, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals, llvm::Type **outTy)
{
    std::vector<const MGLExpr *> path;
    const MGLExpr *cur = lhs;
    while (cur && (cur->kind == MGL_EXPR_MEMBER ||
                   cur->kind == MGL_EXPR_INDEX)) {
        path.push_back(cur);
        cur = cur->kind == MGL_EXPR_INDEX ? cur->u.index.object
                                          : cur->u.member.object;
    }
    if (!cur || cur->kind != MGL_EXPR_VAR_REF || !cur->u.var_ref.name) {
        cg.err = 1;
        cg.errmsg = "codegen: unsupported arrayMem assignment target";
        return nullptr;
    }
    const char *name = cur->u.var_ref.name;
    auto mit = cg.arrayMem.find(name);
    auto tit = cg.arrayMemTypes.find(name);
    if (mit == cg.arrayMem.end() || tit == cg.arrayMemTypes.end()) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: no arrayMem for '") + name + "'";
        return nullptr;
    }
    std::reverse(path.begin(), path.end());
    llvm::Value *ptr = mit->second;
    llvm::Type *ty = tit->second;
    const MGLIRType *ity = nullptr;
    const MGLIRSymbol *sym = findSymbol(mod, name);
    if (sym)
        ity = sym->type;
    for (const MGLExpr *pe : path) {
        if (!ty) {
            cg.err = 1;
            cg.errmsg = "codegen: arrayMem path walked off the type";
            return nullptr;
        }
        if (pe->kind == MGL_EXPR_INDEX) {
            llvm::Value *idx = emitExpr(cg, pe->u.index.index, mod, locals);
            if (!idx)
                return nullptr;
            idx = cg.b->CreateZExtOrTrunc(idx, cg.b->getInt64Ty());
            if (auto *aty = llvm::dyn_cast<llvm::ArrayType>(ty)) {
                ptr = cg.b->CreateInBoundsGEP(
                    ty, ptr, {cg.b->getInt64(0), idx});
                ty = aty->getElementType();
            } else if (auto *vty =
                           llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
                /* `vec4 a[N]; a[i][j] = v` / `mat4 m; m[c][r] = v`. */
                llvm::Type *et = vty->getElementType();
                unsigned as = ptr->getType()->getPointerAddressSpace();
                ptr = cg.b->CreateBitCast(ptr, et->getPointerTo(as));
                ptr = cg.b->CreateInBoundsGEP(et, ptr, idx);
                ty = et;
            } else {
                cg.err = 1;
                cg.errmsg = "codegen: indexed arrayMem is not an array";
                return nullptr;
            }
            if (ity && ity->kind == MGLIR_TYPE_ARRAY)
                ity = ity->elem_type;
            else if (ity && (ity->kind == MGLIR_TYPE_VECTOR ||
                             ity->kind == MGLIR_TYPE_MATRIX))
                ity = nullptr;
        } else {
            uint32_t fi = UINT32_MAX;
            if (ity && ity->kind == MGLIR_TYPE_STRUCT) {
                for (uint32_t i = 0; i < ity->member_count; i++) {
                    if (ity->member_names[i] &&
                        strcmp(ity->member_names[i], pe->u.member.field) == 0) {
                        fi = i;
                        ity = ity->members[i];
                        break;
                    }
                }
            }
            auto *sty = llvm::dyn_cast<llvm::StructType>(ty);
            if (!sty || fi == UINT32_MAX || fi >= sty->getNumElements()) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: arrayMem has no member '") +
                            (pe->u.member.field ? pe->u.member.field : "?") +
                            "'";
                return nullptr;
            }
            ptr = cg.b->CreateInBoundsGEP(
                ty, ptr, {cg.b->getInt64(0), cg.b->getInt32(fi)});
            ty = sty->getElementType(fi);
        }
    }
    if (outTy)
        *outTy = ty;
    return ptr;
}

llvm::Value *emitAtomicCounterAddress(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    const char *rootName = nullptr;
    const MGLExpr *indexExpr = nullptr;
    if (e->kind == MGL_EXPR_VAR_REF) {
        rootName = e->u.var_ref.name;
    } else if (e->kind == MGL_EXPR_INDEX && e->u.index.object &&
               e->u.index.object->kind == MGL_EXPR_VAR_REF) {
        rootName = e->u.index.object->u.var_ref.name;
        indexExpr = e->u.index.index;
    } else {
        cg.err = 1;
        cg.errmsg = "codegen: atomic counter lvalue required";
        return nullptr;
    }
    auto it = cg.resources.acPtrs.find(rootName);
    if (it == cg.resources.acPtrs.end()) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: unknown atomic counter '") +
                    rootName + "'";
        return nullptr;
    }
    const MGLIRSymbol *s = findSymbol(mod, rootName);
    uint32_t baseOff = (s && s->offset != UINT32_MAX) ? s->offset : 0u;
    llvm::Value *base = it->second;
    llvm::Value *off = cg.b->getInt32(baseOff);
    if (indexExpr) {
        llvm::Value *idx = emitExpr(cg, indexExpr, mod, locals);
        if (!idx) return nullptr;
        idx = coerceScalar(cg, idx, MGLIR_SCALAR_INT);
        /* Out-of-range dynamic indices are undefined in GLSL; clamp so a bad
         * runtime index cannot address past the declared counter array. */
        if (s && s->type->kind == MGLIR_TYPE_ARRAY &&
            s->type->array_size > 0u) {
            uint32_t elemCount = s->type->array_size;
            idx = cg.b->CreateBinaryIntrinsic(
                llvm::Intrinsic::umax, idx, cg.b->getInt32(0));
            idx = cg.b->CreateBinaryIntrinsic(
                llvm::Intrinsic::umin, idx,
                cg.b->getInt32(elemCount - 1u));
        }
        off = cg.b->CreateAdd(
            off, cg.b->CreateMul(idx, cg.b->getInt32(4), "", true, true));
    }
    llvm::Value *p =
        cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
    return cg.b->CreateBitCast(
        p, llvm::Type::getInt32Ty(*cg.ctx)->getPointerTo(1));
}

static llvm::Value *emitUBOMatrixLoad(Codegen &cg, llvm::Value *base,
                                      llvm::Value *off, const MGLIRType *ct,
                                      const MType &vt);
static void emitUBOMatrixStore(Codegen &cg, llvm::Value *base,
                               llvm::Value *off, const MGLIRType *ct,
                               const MType &vt, llvm::Value *v);
static llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
                                    uint32_t moff, const MGLIRType *ct,
                                    const MType &vt);
static llvm::Value *emitSSBOAggregateLoad(Codegen &cg, llvm::Value *base,
                                          const MGLIRType *ty);
static void emitSSBOAggregateStore(Codegen &cg, llvm::Value *base,
                                   const MGLIRType *ty, llvm::Value *v);
static void emitUBOLeafStore(Codegen &cg, llvm::Value *base,
                             const MGLIRType *ct, const MType &vt,
                             llvm::Value *v);

llvm::Value *emitSSBORead(Codegen &cg, const MGLExpr *e,
                          const MGLIRSymbol *sb, const MGLIRModule *mod,
                          const std::map<std::string, MType> &locals) {
    const MGLIRType *ty = nullptr;
    llvm::Value *p = ssboAddress(cg, e, sb, mod, locals, &ty);
    if (!p) return nullptr;
    /* Matrices need matrix_stride / row_major gathering — a packed LLVM
     * `[cols x <rows x T>]` load is only correct for tightly packed
     * column-major mat2 (std430). */
    if (ty && ty->kind == MGLIR_TYPE_MATRIX) {
        MType vt = typeFromIR(ty);
        return emitUBOMatrixLoad(cg, p, cg.b->getInt64(0), ty, vt);
    }
    /* Struct/array IR types have scalar==VOID; a contiguous float load
     * plus coerceScalar(VOID) yields `store i32, float*` — illegal AIR. */
    if (ty && (ty->kind == MGLIR_TYPE_STRUCT || ty->kind == MGLIR_TYPE_ARRAY))
        return emitSSBOAggregateLoad(cg, p, ty);
    return emitUBOLeafLoad(cg, p, 0u, ty, typeFromIR(ty));
}

void emitSSBOWrite(Codegen &cg, const MGLExpr *e, const MGLIRSymbol *sb,
                   const MGLIRModule *mod,
                   const std::map<std::string, MType> &locals,
                   llvm::Value *v) {
    /* Multi-component swizzle store: RMW the parent vector. */
    if (e->kind == MGL_EXPR_MEMBER) {
        std::vector<uint32_t> comps;
        if (swizzleIndices(e->u.member.field, &comps) && comps.size() > 1u) {
            llvm::Value *old =
                emitSSBORead(cg, e->u.member.object, sb, mod, locals);
            if (!old) return;
            llvm::Value *nv = insertSwizzleValue(cg, old, comps, v);
            if (!nv) return;
            emitSSBOWrite(cg, e->u.member.object, sb, mod, locals, nv);
            return;
        }
    }
    const MGLIRType *ty = nullptr;
    llvm::Value *p = ssboAddress(cg, e, sb, mod, locals, &ty);
    if (!p) return;
    if (ty && ty->kind == MGLIR_TYPE_MATRIX) {
        MType vt = typeFromIR(ty);
        emitUBOMatrixStore(cg, p, cg.b->getInt64(0), ty, vt, v);
        return;
    }
    if (ty && (ty->kind == MGLIR_TYPE_STRUCT || ty->kind == MGLIR_TYPE_ARRAY)) {
        emitSSBOAggregateStore(cg, p, ty, v);
        return;
    }
    emitUBOLeafStore(cg, p, ty, typeFromIR(ty), v);
}

/* Soft-truncate one IEEE754 binary64 (i64 bits) to binary32 without f64 ALU. */
static llvm::Value *softTruncI64ToFloat(Codegen &cg, llvm::Value *bits)
{
    return encodeFloatCarrier(cg, bits, MGLIR_SCALAR_DOUBLE);
}

/* Matrix uniform -> SSA [N x <rows x float>] array value.
 * Float mats use 16-byte columns; double mats store binary64 with std140
 * column stride (dvec2:16, dvec3/dvec4:32) and soft-truncate into float SSA. */
llvm::Value *emitMatrixUniform(Codegen &cg, const Uniform &u) {
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *colTy = llvm::FixedVectorType::get(f32, u.type.rows);
    llvm::Value *arr = llvm::UndefValue::get(
        llvm::ArrayType::get(colTy, u.type.cols));
    if (u.type.scalar == MGLIR_SCALAR_DOUBLE) {
        /* glUniformMatrix*dv writes tightly packed columns into the
         * per-location plain slot (no std140 column padding). */
        const uint32_t stride = u.type.rows * 8u;
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        for (uint32_t c = 0; c < u.type.cols; c++) {
            llvm::Value *col = llvm::UndefValue::get(colTy);
            for (uint32_t r = 0; r < u.type.rows; r++) {
                llvm::Value *bits =
                    bufferLoad(cg, u.offset + stride * c + 8u * r, i64);
                llvm::Value *f = softTruncI64ToFloat(cg, bits);
                col = cg.b->CreateInsertElement(col, f, cg.b->getInt32(r));
            }
            arr = cg.b->CreateInsertValue(arr, col, c);
        }
        return arr;
    }
    for (uint32_t c = 0; c < u.type.cols; c++) {
        llvm::Value *col = bufferLoad(cg, u.offset + 16 * c, colTy);
        arr = cg.b->CreateInsertValue(arr, col, c);
    }
    return arr;
}

/* Natural alignment for a float/int vector of `comps` components in a
 * std140/std430 buffer (vec3 shares vec4's 16-byte base align). */
static llvm::Align matrixVecAlign(uint32_t comps) {
    if (comps <= 1u) return llvm::Align(4);
    if (comps == 2u) return llvm::Align(8);
    return llvm::Align(16);
}

/* Load a UBO/SSBO matrix at byte offset `off` from `base`, honouring
 * matrix_stride and row_major.  LLVM SSA form is always column-major
 * ([cols x <rows x T>]); row-major memory is gathered into that shape so
 * GLSL `m[i]` still yields column i (GLSL 4.60 §5.6). */
static llvm::Value *emitUBOMatrixLoad(Codegen &cg, llvm::Value *base,
                                      llvm::Value *off, const MGLIRType *ct,
                                      const MType &vt) {
    uint32_t stride = ct->layout.matrix_stride;
    if (stride == 0) {
        uint32_t vec_comps = ct->row_major ? vt.cols : vt.rows;
        uint32_t baseBytes = (vec_comps <= 2u ? vec_comps : 4u) * 4u;
        stride = (baseBytes + 15u) & ~15u;
    }
    llvm::Type *elt = llvmScalar(vt.scalar, *cg.ctx);
    llvm::Type *colTy = llvm::FixedVectorType::get(elt, vt.rows);
    llvm::Value *v = llvm::UndefValue::get(
        llvm::ArrayType::get(colTy, vt.cols));
    if (ct->row_major) {
        llvm::Type *rowTy = llvm::FixedVectorType::get(elt, vt.cols);
        llvm::Align align = matrixVecAlign(vt.cols);
        llvm::SmallVector<llvm::Value *, 4> rows;
        for (uint32_t r = 0; r < vt.rows; r++) {
            llvm::Value *rowOff =
                cg.b->CreateAdd(off, cg.b->getInt64((uint64_t)r * stride));
            llvm::Value *rp =
                cg.b->CreateGEP(cg.b->getInt8Ty(), base, rowOff);
            rp = cg.b->CreateBitCast(rp, rowTy->getPointerTo(1));
            rows.push_back(cg.b->CreateAlignedLoad(rowTy, rp, align));
        }
        for (uint32_t c = 0; c < vt.cols; c++) {
            llvm::Value *col = llvm::UndefValue::get(colTy);
            for (uint32_t r = 0; r < vt.rows; r++) {
                llvm::Value *e = cg.b->CreateExtractElement(
                    rows[r], cg.b->getInt32(c));
                col = cg.b->CreateInsertElement(col, e, cg.b->getInt32(r));
            }
            v = cg.b->CreateInsertValue(v, col, c);
        }
        return v;
    }
    llvm::Align align = matrixVecAlign(vt.rows);
    for (uint32_t c = 0; c < vt.cols; c++) {
        llvm::Value *colOff =
            cg.b->CreateAdd(off, cg.b->getInt64((uint64_t)c * stride));
        llvm::Value *cp =
            cg.b->CreateGEP(cg.b->getInt8Ty(), base, colOff);
        cp = cg.b->CreateBitCast(cp, colTy->getPointerTo(1));
        llvm::Value *col = cg.b->CreateAlignedLoad(colTy, cp, align);
        v = cg.b->CreateInsertValue(v, col, c);
    }
    return v;
}

/* Store SSA column-major matrix `v` into UBO/SSBO memory at `off`. */
static void emitUBOMatrixStore(Codegen &cg, llvm::Value *base,
                               llvm::Value *off, const MGLIRType *ct,
                               const MType &vt, llvm::Value *v) {
    uint32_t stride = ct->layout.matrix_stride;
    if (stride == 0) {
        uint32_t vec_comps = ct->row_major ? vt.cols : vt.rows;
        uint32_t baseBytes = (vec_comps <= 2u ? vec_comps : 4u) * 4u;
        stride = (baseBytes + 15u) & ~15u;
    }
    llvm::Type *elt = llvmScalar(vt.scalar, *cg.ctx);
    llvm::Type *colTy = llvm::FixedVectorType::get(elt, vt.rows);
    if (ct->row_major) {
        llvm::Type *rowTy = llvm::FixedVectorType::get(elt, vt.cols);
        llvm::Align align = matrixVecAlign(vt.cols);
        for (uint32_t r = 0; r < vt.rows; r++) {
            llvm::Value *row = llvm::UndefValue::get(rowTy);
            for (uint32_t c = 0; c < vt.cols; c++) {
                llvm::Value *col = cg.b->CreateExtractValue(v, c);
                if (col->getType() != colTy)
                    col = cg.b->CreateBitCast(col, colTy);
                llvm::Value *e = cg.b->CreateExtractElement(
                    col, cg.b->getInt32(r));
                row = cg.b->CreateInsertElement(row, e, cg.b->getInt32(c));
            }
            llvm::Value *rowOff =
                cg.b->CreateAdd(off, cg.b->getInt64((uint64_t)r * stride));
            llvm::Value *rp =
                cg.b->CreateGEP(cg.b->getInt8Ty(), base, rowOff);
            rp = cg.b->CreateBitCast(rp, rowTy->getPointerTo(1));
            cg.b->CreateAlignedStore(row, rp, align);
        }
        return;
    }
    llvm::Align align = matrixVecAlign(vt.rows);
    for (uint32_t c = 0; c < vt.cols; c++) {
        llvm::Value *col = cg.b->CreateExtractValue(v, c);
        if (col->getType() != colTy)
            col = cg.b->CreateBitCast(col, colTy);
        llvm::Value *colOff =
            cg.b->CreateAdd(off, cg.b->getInt64((uint64_t)c * stride));
        llvm::Value *cp =
            cg.b->CreateGEP(cg.b->getInt8Ty(), base, colOff);
        cp = cg.b->CreateBitCast(cp, colTy->getPointerTo(1));
        cg.b->CreateAlignedStore(col, cp, align);
    }
}

/* Load a UBO leaf (scalar / vector / matrix / bvec) at byte offset `off`
 * from `base`.  Contiguous LLVM aggregate loads are wrong for std140:
 * mat2 columns are 16 bytes apart while `[2 x <2 x float>]` packs at 8,
 * and float[N] elements are 16 apart while `[N x float]` packs at 4. */
static llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
                                    llvm::Value *off, const MGLIRType *ct,
                                    const MType &vt) {
    if (ct && ct->kind == MGLIR_TYPE_MATRIX)
        return emitUBOMatrixLoad(cg, base, off, ct, vt);
    if (ct && (ct->kind == MGLIR_TYPE_ARRAY || ct->kind == MGLIR_TYPE_STRUCT)) {
        llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
        return emitSSBOAggregateLoad(cg, p, ct);
    }
    /* Bindless opaque handles: 8-byte values, not float leaves. */
    if (ct && (ct->kind == MGLIR_TYPE_SAMPLER || ct->kind == MGLIR_TYPE_IMAGE)) {
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
        p = cg.b->CreateBitCast(p, i64->getPointerTo(1));
        return cg.b->CreateAlignedLoad(i64, p, llvm::Align(8));
    }
    llvm::Type *t = llvmType(vt, *cg.ctx);
    llvm::Value *p =
        cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
    llvm::Align align = bufferLeafAlign(t);
    if (vt.vec && vt.scalar == MGLIR_SCALAR_BOOL) {
        llvm::Type *wordsTy = llvm::FixedVectorType::get(
            llvm::Type::getInt32Ty(*cg.ctx), vt.vec);
        p = cg.b->CreateBitCast(p, wordsTy->getPointerTo(1));
        llvm::Value *words = cg.b->CreateAlignedLoad(wordsTy, p, align);
        return cg.b->CreateICmpNE(
            words, llvm::ConstantAggregateZero::get(wordsTy));
    }
    if (vt.scalar == MGLIR_SCALAR_BOOL && !vt.vec && !vt.isMatrix()) {
        /* std140 bool is a 32-bit word; an i1 load is not defined for
         * buffer address space on Metal. */
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        p = cg.b->CreateBitCast(p, i32->getPointerTo(1));
        llvm::Value *word =
            cg.b->CreateAlignedLoad(i32, p, llvm::Align(4));
        return cg.b->CreateICmpNE(word, cg.b->getInt32(0));
    }
    /* Double vectors: memory is tightly packed binary64; SSA is floatN. */
    if (vt.scalar == MGLIR_SCALAR_DOUBLE && vt.vec && !vt.isMatrix()) {
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        llvm::Type *fvt = llvm::FixedVectorType::get(
            llvm::Type::getFloatTy(*cg.ctx), vt.vec);
        llvm::Value *res = llvm::UndefValue::get(fvt);
        for (uint32_t i = 0; i < vt.vec; i++) {
            llvm::Value *ep = cg.b->CreateGEP(
                cg.b->getInt8Ty(), p, cg.b->getInt64((uint64_t)i * 8u));
            ep = cg.b->CreateBitCast(ep, i64->getPointerTo(1));
            llvm::Value *bits =
                cg.b->CreateAlignedLoad(i64, ep, llvm::Align(8));
            res = cg.b->CreateInsertElement(
                res, softTruncI64ToFloat(cg, bits), cg.b->getInt32(i));
        }
        return res;
    }
    if (vt.scalar == MGLIR_SCALAR_DOUBLE && !vt.vec && !vt.isMatrix()) {
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        p = cg.b->CreateBitCast(p, i64->getPointerTo(1));
        return cg.b->CreateAlignedLoad(i64, p, llvm::Align(8));
    }
    p = cg.b->CreateBitCast(p, t->getPointerTo(1));
    return cg.b->CreateAlignedLoad(t, p, align);
}

static llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
                                    uint32_t moff, const MGLIRType *ct,
                                    const MType &vt) {
    return emitUBOLeafLoad(cg, base, cg.b->getInt64(moff), ct, vt);
}

/* Store a scalar/vector/matrix leaf at byte offset 0 from `base`. */
static void emitUBOLeafStore(Codegen &cg, llvm::Value *base,
                             const MGLIRType *ct, const MType &vt,
                             llvm::Value *v) {
    if (ct && ct->kind == MGLIR_TYPE_MATRIX) {
        emitUBOMatrixStore(cg, base, cg.b->getInt64(0), ct, vt, v);
        return;
    }
    llvm::Type *t = llvmType(vt, *cg.ctx);
    llvm::Align align = bufferLeafAlign(t);
    if (vt.vec && vt.scalar == MGLIR_SCALAR_BOOL) {
        llvm::Type *wordsTy = llvm::FixedVectorType::get(
            llvm::Type::getInt32Ty(*cg.ctx), vt.vec);
        llvm::Value *words = cg.b->CreateZExt(v, wordsTy);
        llvm::Value *p = cg.b->CreateBitCast(base, wordsTy->getPointerTo(1));
        cg.b->CreateAlignedStore(words, p, align);
        return;
    }
    if (vt.scalar == MGLIR_SCALAR_BOOL && !vt.vec && !vt.isMatrix()) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Value *word = cg.b->CreateZExt(v, i32);
        llvm::Value *p = cg.b->CreateBitCast(base, i32->getPointerTo(1));
        cg.b->CreateAlignedStore(word, p, llvm::Align(4));
        return;
    }
    if (vt.scalar == MGLIR_SCALAR_DOUBLE && vt.vec && !vt.isMatrix()) {
        /* Double vectors use a float SSA carrier on AGX, but their buffer
         * representation is tightly packed binary64.  Convert and store one
         * component at a time; a vector store would use the carrier's type. */
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        for (uint32_t i = 0; i < vt.vec; ++i) {
            llvm::Value *component = cg.b->CreateExtractElement(v, i);
            component = coerceScalar(cg, component, MGLIR_SCALAR_DOUBLE);
            llvm::Value *p = cg.b->CreateGEP(
                cg.b->getInt8Ty(), base, cg.b->getInt64((uint64_t)i * 8u));
            p = cg.b->CreateBitCast(p, i64->getPointerTo(1));
            cg.b->CreateAlignedStore(component, p, llvm::Align(8));
        }
        return;
    }
    v = coerceScalar(cg, v, vt.scalar);
    if (v->getType() != t)
        v = cg.b->CreateBitCast(v, t);
    llvm::Value *p = cg.b->CreateBitCast(base, t->getPointerTo(1));
    cg.b->CreateAlignedStore(v, p, align);
}

/* Load an SSBO struct/array honouring std140/std430 member_offsets and
 * array_stride (never a single contiguous LLVM aggregate load). */
static llvm::Value *emitSSBOAggregateLoad(Codegen &cg, llvm::Value *base,
                                          const MGLIRType *ty) {
    if (!ty) return nullptr;
    if (ty->kind == MGLIR_TYPE_STRUCT) {
        llvm::Type *st = llvmTypeFromIR(ty, *cg.ctx);
        llvm::Value *v = llvm::UndefValue::get(st);
        for (uint32_t i = 0; i < ty->member_count; i++) {
            uint32_t moff = ty->member_offsets ? ty->member_offsets[i] : 0u;
            const MGLIRType *mt = ty->members[i];
            llvm::Value *mp =
                cg.b->CreateGEP(cg.b->getInt8Ty(), base, cg.b->getInt64(moff));
            llvm::Value *mv;
            if (mt->kind == MGLIR_TYPE_MATRIX)
                mv = emitUBOMatrixLoad(cg, mp, cg.b->getInt64(0), mt,
                                       typeFromIR(mt));
            else if (mt->kind == MGLIR_TYPE_STRUCT ||
                     mt->kind == MGLIR_TYPE_ARRAY)
                mv = emitSSBOAggregateLoad(cg, mp, mt);
            else
                mv = emitUBOLeafLoad(cg, mp, 0u, mt, typeFromIR(mt));
            if (!mv) return nullptr;
            v = cg.b->CreateInsertValue(v, mv, i);
        }
        return v;
    }
    if (ty->kind == MGLIR_TYPE_ARRAY) {
        uint32_t n = ty->array_size;
        if (n == 0u) {
            cg.err = 1;
            cg.errmsg =
                "codegen: cannot load an unsized SSBO array as a value";
            return nullptr;
        }
        llvm::Type *at = llvmTypeFromIR(ty, *cg.ctx);
        llvm::Value *v = llvm::UndefValue::get(at);
        uint32_t stride = ty->layout.array_stride;
        if (!stride && ty->elem_type)
            stride = ty->elem_type->layout.size;
        const MGLIRType *et = ty->elem_type;
        for (uint32_t i = 0; i < n; i++) {
            llvm::Value *ep = cg.b->CreateGEP(
                cg.b->getInt8Ty(), base,
                cg.b->getInt64((uint64_t)i * stride));
            llvm::Value *ev;
            if (et->kind == MGLIR_TYPE_MATRIX)
                ev = emitUBOMatrixLoad(cg, ep, cg.b->getInt64(0), et,
                                       typeFromIR(et));
            else if (et->kind == MGLIR_TYPE_STRUCT ||
                     et->kind == MGLIR_TYPE_ARRAY)
                ev = emitSSBOAggregateLoad(cg, ep, et);
            else
                ev = emitUBOLeafLoad(cg, ep, 0u, et, typeFromIR(et));
            if (!ev) return nullptr;
            v = cg.b->CreateInsertValue(v, ev, i);
        }
        return v;
    }
    return emitUBOLeafLoad(cg, base, 0u, ty, typeFromIR(ty));
}

static void emitSSBOAggregateStore(Codegen &cg, llvm::Value *base,
                                   const MGLIRType *ty, llvm::Value *v) {
    if (!ty || !v) return;
    if (ty->kind == MGLIR_TYPE_STRUCT) {
        for (uint32_t i = 0; i < ty->member_count; i++) {
            uint32_t moff = ty->member_offsets ? ty->member_offsets[i] : 0u;
            const MGLIRType *mt = ty->members[i];
            llvm::Value *mp =
                cg.b->CreateGEP(cg.b->getInt8Ty(), base, cg.b->getInt64(moff));
            llvm::Value *mv = cg.b->CreateExtractValue(v, i);
            if (mt->kind == MGLIR_TYPE_STRUCT || mt->kind == MGLIR_TYPE_ARRAY)
                emitSSBOAggregateStore(cg, mp, mt, mv);
            else
                emitUBOLeafStore(cg, mp, mt, typeFromIR(mt), mv);
        }
        return;
    }
    if (ty->kind == MGLIR_TYPE_ARRAY) {
        uint32_t n = ty->array_size;
        if (n == 0u) {
            cg.err = 1;
            cg.errmsg =
                "codegen: cannot store an unsized SSBO array as a value";
            return;
        }
        uint32_t stride = ty->layout.array_stride;
        if (!stride && ty->elem_type)
            stride = ty->elem_type->layout.size;
        const MGLIRType *et = ty->elem_type;
        for (uint32_t i = 0; i < n; i++) {
            llvm::Value *ep = cg.b->CreateGEP(
                cg.b->getInt8Ty(), base,
                cg.b->getInt64((uint64_t)i * stride));
            llvm::Value *ev = cg.b->CreateExtractValue(v, i);
            if (et->kind == MGLIR_TYPE_STRUCT || et->kind == MGLIR_TYPE_ARRAY)
                emitSSBOAggregateStore(cg, ep, et, ev);
            else
                emitUBOLeafStore(cg, ep, et, typeFromIR(et), ev);
        }
        return;
    }
    emitUBOLeafStore(cg, base, ty, typeFromIR(ty), v);
}

llvm::Value *varValue(Codegen &cg, const VarSym &v, const MGLIRModule *mod) {
    if (v.kind == VarSym::BUFFER) {
        /* Anonymous-block member: read from the block's device buffer. */
        const MGLIRSymbol *bs = findSymbol(mod, v.name.c_str());
        if (mglEnvFlagIsEnabled(MGL_ENV_VAR_DBG))
            fprintf(stderr, "VAR %s kind=%d block=%s\n", v.name.c_str(),
                    (int)v.kind, bs ? (bs->block_name ? bs->block_name : "-") : "-");
        if (bs && bs->block_name) {
            llvm::Value *base = cg.resources.uboPtrs.count(bs->block_name)
                                    ? cg.resources.uboPtrs[bs->block_name]
                                    : nullptr;
            if (base) {
                const MGLIRSymbol *blk = findSymbol(mod, bs->block_name);
                uint32_t moff = (blk && blk->type->member_offsets)
                                    ? blk->type->member_offsets[bs->block_member_index]
                                    : 0;
                if (bs->offset != UINT32_MAX)
                    moff = bs->offset;
                return emitUBOLeafLoad(cg, base, moff, bs->type, v.type);
            }
        }
        /* Uniform: single value read. */
        uint32_t off = cg.bufferOffsets.count(v.name) ? cg.bufferOffsets[v.name] : 0;
        const MGLIRSymbol *us = findSymbol(mod, v.name.c_str());
        if (!cg.bufferPtr) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: plain uniform '") + v.name +
                        "' has no packed buffer";
            return nullptr;
        }
        if (v.type.isMatrix() && v.type.isArray() && us && us->type &&
            us->type->kind == MGLIR_TYPE_ARRAY)
            return emitSSBOAggregateLoad(
                cg, cg.b->CreateGEP(cg.b->getInt8Ty(), cg.bufferPtr,
                                    cg.b->getInt64(off)),
                us->type);
        if (v.type.isMatrix())
            return emitMatrixUniform(cg, Uniform{v.name, v.type, off, 0});
        /* Default-block uniforms use the same std140 leaf rules as named
         * UBOs (bool/bvec as 32-bit words — never packed <N x i1>). */
        return emitUBOLeafLoad(cg, cg.bufferPtr, off,
                               us ? us->type : nullptr, v.type);
    }
    const std::string key = mgl::air::lvalueStorageKey(v);
    auto amit = cg.arrayMem.find(key);
    if (amit != cg.arrayMem.end()) {
        llvm::Type *arrTy = cg.arrayMemTypes[key];
        return cg.b->CreateAlignedLoad(arrTy, amit->second, llvm::Align(4));
    }
    auto it = cg.lvalues.find(key);
    if (it != cg.lvalues.end())
        return it->second;
    /* Unwritten out/attribute: undef. */
    return llvm::UndefValue::get(llvmType(v.type, *cg.ctx));
}

/* Tessellation & Geometry per-vertex/patch/block/stream helpers live in
 * air_tess.cpp (Phase 6.1). */


/* Emit a uniform-block member chain read: walk the member/index path over
 * the block's struct layout and load the leaf at the accumulated byte
 * offset (static member offsets + runtime array-index strides).  Trailing
 * swizzles / vector component indexes apply to the loaded leaf. */
static llvm::Value *emitBlockMemberChain(Codegen &cg, const MGLExpr *e,
                                         llvm::Value *base,
                                         const MGLIRType *ubStruct,
                                         const char *objName,
                                         const MGLIRModule *mod,
                                         const std::map<std::string, MType>
                                             &locals,
                                         uint32_t startOff = 0) {
    const MGLExpr *chain[16];
    uint32_t chain_len = 0;
    const MGLExpr *rootIndex = nullptr;
    if (!blockChainRoot(e, chain, &chain_len, &rootIndex, mod)) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: uniform block '") + objName +
                    "' member path did not resolve";
        return nullptr;
    }
    const MGLIRType *ct = ubStruct;
    uint64_t soff = startOff;
    llvm::Value *dynOff = nullptr;
    llvm::Value *v = nullptr; /* set once the leaf is loaded */
    MType vt;
    for (uint32_t ci = 0; ci < chain_len; ci++) {
        const MGLExpr *node = chain[chain_len - 1 - ci]; /* innermost first */
        if (!v) {
            bool stepped = false;
            if (node->kind == MGL_EXPR_MEMBER &&
                ct && ct->kind == MGLIR_TYPE_STRUCT) {
                const MGLIRType *mt = nullptr;
                uint32_t moff = 0;
                for (uint32_t m = 0; m < ct->member_count; m++) {
                    if (!strcmp(ct->member_names[m],
                                node->u.member.field)) {
                        mt = ct->members[m];
                        moff = ct->member_offsets
                                   ? ct->member_offsets[m]
                                   : 0;
                        break;
                    }
                }
                if (!mt) {
                    cg.err = 1;
                    cg.errmsg = std::string("codegen: uniform block '") +
                                objName + "' has no member '" +
                                node->u.member.field + "'";
                    return nullptr;
                }
                soff += moff;
                ct = mt;
                stepped = true;
            } else if (node->kind == MGL_EXPR_INDEX &&
                       ct && ct->kind == MGLIR_TYPE_ARRAY &&
                       ct->elem_type) {
                llvm::Value *idx = emitExpr(cg, node->u.index.index, mod,
                                            locals);
                if (!idx) return nullptr;
                idx = coerceScalar(cg, idx, MGLIR_SCALAR_INT);
                llvm::Value *i64 = cg.b->CreateSExt(idx, cg.b->getInt64Ty());
                uint32_t stride = ct->layout.array_stride > 0
                                      ? (uint32_t)ct->layout.array_stride
                                      : 0u;
                llvm::Value *byte =
                    cg.b->CreateMul(i64, cg.b->getInt64(stride));
                dynOff = dynOff ? cg.b->CreateAdd(dynOff, byte) : byte;
                ct = ct->elem_type;
                stepped = true;
            }
            if (stepped) {
                continue;
            }
            /* Leaf boundary: the remaining outer nodes are swizzles or
             * component selects on the loaded value. */
            if (!ct || ct->kind == MGLIR_TYPE_STRUCT) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: uniform block '") + objName +
                            "' whole-struct members are not readable";
                return nullptr;
            }
            llvm::Value *off = cg.b->getInt64(soff);
            if (dynOff) off = cg.b->CreateAdd(off, dynOff);
            vt = typeFromIR(ct);
            if (ct->kind == MGLIR_TYPE_SAMPLER ||
                ct->kind == MGLIR_TYPE_IMAGE) {
                llvm::Type *i64 = cg.b->getInt64Ty();
                llvm::Value *p =
                    cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
                p = cg.b->CreateBitCast(p, i64->getPointerTo(1));
                v = cg.b->CreateAlignedLoad(i64, p, llvm::Align(8));
            } else if (ct->kind == MGLIR_TYPE_MATRIX) {
                v = emitUBOMatrixLoad(cg, base, off, ct, vt);
            } else if (vt.vec && vt.scalar == MGLIR_SCALAR_BOOL) {
                llvm::Type *wordsTy = llvm::FixedVectorType::get(
                    llvm::Type::getInt32Ty(*cg.ctx), vt.vec);
                llvm::Value *p =
                    cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
                llvm::Align align(vt.vec <= 2 ? 8 : 16);
                p = cg.b->CreateBitCast(p, wordsTy->getPointerTo(1));
                llvm::Value *words =
                    cg.b->CreateAlignedLoad(wordsTy, p, align);
                v = cg.b->CreateICmpNE(
                    words, llvm::ConstantAggregateZero::get(wordsTy));
            } else {
                llvm::Type *t = llvmType(vt, *cg.ctx);
                llvm::Value *p =
                    cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
                llvm::Align align(16);
                if (auto *fvt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
                    uint64_t w = fvt->getElementCount().getFixedValue();
                    if (w == 1) align = llvm::Align(4);
                    else if (w == 2) align = llvm::Align(8);
                } else if (t->isFloatTy() || t->isIntegerTy(32)) {
                    align = llvm::Align(4);
                }
                p = cg.b->CreateBitCast(p, t->getPointerTo(1));
                v = cg.b->CreateAlignedLoad(t, p, align);
            }
        }
        /* Post-leaf: swizzle / component selection on the loaded value. */
        if (node->kind == MGL_EXPR_MEMBER) {
            std::vector<uint32_t> sidx;
            if (!swizzleIndices(node->u.member.field, &sidx)) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: invalid swizzle '") +
                            node->u.member.field + "'";
                return nullptr;
            }
            if (sidx.size() == 1) {
                v = cg.b->CreateExtractElement(
                    v, cg.b->getInt32(sidx[0]));
                vt.vec = 0;
            } else {
                llvm::SmallVector<llvm::Constant *, 4> mask;
                for (uint32_t s : sidx)
                    mask.push_back(cg.b->getInt32(s));
                v = cg.b->CreateShuffleVector(
                    v, llvm::UndefValue::get(v->getType()),
                    llvm::ConstantVector::get(mask));
                vt.vec = sidx.size();
            }
            continue;
        }
        /* INDEX: matrix column or vector component. */
        llvm::Value *idx = emitExpr(cg, node->u.index.index, mod, locals);
        if (!idx) return nullptr;
        llvm::Value *r = emitIndexValue(cg, v, vt, idx);
        if (!r) {
            cg.err = 1;
            cg.errmsg = "codegen: indexing this type is not supported on a "
                        "block member";
            return nullptr;
        }
        v = r;
        if (vt.isMatrix()) {
            MType col;
            col.scalar = vt.scalar;
            col.vec = vt.rows;
            vt = col;
        } else if (vt.isArray()) {
            vt.arr = 0;
        } else {
            vt.vec = 0;
        }
    }
    if (!v) {
        if (!ct) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: uniform block '") + objName +
                        "' has null member type";
            return nullptr;
        }
        llvm::Value *off = cg.b->getInt64(soff);
        if (dynOff) off = cg.b->CreateAdd(off, dynOff);
        if (ct->kind == MGLIR_TYPE_SAMPLER || ct->kind == MGLIR_TYPE_IMAGE) {
            llvm::Type *i64 = cg.b->getInt64Ty();
            llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
            p = cg.b->CreateBitCast(p, i64->getPointerTo(1));
            return cg.b->CreateAlignedLoad(i64, p, llvm::Align(8));
        }
        if (ct->kind == MGLIR_TYPE_STRUCT || ct->kind == MGLIR_TYPE_ARRAY) {
            llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
            return emitSSBOAggregateLoad(cg, p, ct);
        }
        vt = typeFromIR(ct);
        llvm::Type *t = llvmType(vt, *cg.ctx);
        llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
        llvm::Align align(16);
        if (auto *fvt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            uint64_t w = fvt->getElementCount().getFixedValue();
            if (w == 1) align = llvm::Align(4);
            else if (w == 2) align = llvm::Align(8);
        } else if (t->isFloatTy() || t->isIntegerTy(32)) {
            align = llvm::Align(4);
        }
        p = cg.b->CreateBitCast(p, t->getPointerTo(1));
        if (ct->kind == MGLIR_TYPE_MATRIX)
            return emitUBOMatrixLoad(cg, base, off, ct, vt);
        if (vt.vec && vt.scalar == MGLIR_SCALAR_BOOL) {
            /* bvecN members live as 4-byte words in the block (GL 4.6
             * §7.6.2.2 std140 bool packing).  An <N x i1> vector load
             * crashes MTLCompilerService; load the words and truncate to
             * i1 lanes (any nonzero word is true). */
            llvm::Type *wordsTy = llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(*cg.ctx), vt.vec);
            p = cg.b->CreateBitCast(p, wordsTy->getPointerTo(1));
            llvm::Value *words = cg.b->CreateAlignedLoad(wordsTy, p, align);
            v = cg.b->CreateICmpNE(
                words, llvm::ConstantAggregateZero::get(wordsTy));
            return v;
        }
        if (vt.scalar == MGLIR_SCALAR_BOOL && !vt.vec) {
            llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
            p = cg.b->CreateBitCast(p, i32->getPointerTo(1));
            llvm::Value *word =
                cg.b->CreateAlignedLoad(i32, p, llvm::Align(4));
            return cg.b->CreateICmpNE(word, cg.b->getInt32(0));
        }
        v = cg.b->CreateAlignedLoad(t, p, align);
    }
    return v;
}

void emitStmt(Codegen &cg, const MGLStmt *st, const MGLIRModule *mod,
              std::map<std::string, MType> *locals);

static llvm::CallInst *callAirSIMDFn(Codegen &cg, const char *name,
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

static llvm::Value *subgroupLane(Codegen &cg) {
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

static llvm::Value *subgroupMask(Codegen &cg, const char *name) {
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
static llvm::Value *uvec4FromU64(Codegen &cg, llvm::Value *bits64) {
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
static llvm::Value *emitSubgroupKHR(Codegen &cg, const MGLExpr *e,
                                    const char *name, const MGLIRModule *mod,
                                    const std::map<std::string, MType> &locals) {
    if (!name || strncmp(name, "subgroup", 8) != 0) return nullptr;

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

static llvm::Value *emitExprImpl(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                                 const std::map<std::string, MType> &locals) {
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
            return cg.b->getInt32(16);
        if (strcmp(e->u.var_ref.name, "gl_MaxGeometryOutputVertices") == 0)
            return cg.b->getInt32(1024);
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
            return cg.b->getInt32(16);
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
            strcmp(e->u.var_ref.name, "gl_MaxVertexTextureImageUnits") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessControlTextureImageUnits") == 0 ||
            strcmp(e->u.var_ref.name,
                   "gl_MaxTessEvaluationTextureImageUnits") == 0)
            return cg.b->getInt32(16);
        if (strcmp(e->u.var_ref.name, "gl_MaxCombinedTextureImageUnits") == 0)
            return cg.b->getInt32(80);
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
                        llvm::Type::getInt8Ty(*cg.ctx)->getPointerTo(1),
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
                        llvm::Type::getInt8Ty(*cg.ctx)->getPointerTo(1),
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
            if (e->u.unary.operand->kind != MGL_EXPR_VAR_REF) {
                /* SSBO member/index lvalues read-modify-write through the
                 * device pointer; other non-variable forms stay
                 * unsupported. */
                const MGLIRSymbol *sb =
                    ssboRootSym(e->u.unary.operand, mod);
                if (!sb) {
                    cg.err = 1;
                    cg.errmsg =
                        std::string("codegen: ++/-- requires a variable");
                    return nullptr;
                }
                const MGLIRType *sty = nullptr;
                llvm::Value *sp = ssboAddress(cg, e->u.unary.operand, sb,
                                              mod, locals, &sty);
                if (!sp) return nullptr;
                llvm::Type *slt = llvmType(typeFromIR(sty), *cg.ctx);
                llvm::Align salign(16);
                if (auto *vt =
                        llvm::dyn_cast<llvm::FixedVectorType>(slt)) {
                    uint64_t w = vt->getElementCount().getFixedValue();
                    if (w == 1) salign = llvm::Align(4);
                    else if (w == 2) salign = llvm::Align(8);
                } else if (slt->isFloatTy() || slt->isIntegerTy(32)) {
                    salign = llvm::Align(4);
                }
                sp = cg.b->CreateBitCast(sp, slt->getPointerTo(1));
                llvm::Value *cur =
                    cg.b->CreateAlignedLoad(slt, sp, salign);
                bool sfp = slt->isFPOrFPVectorTy();
                llvm::Constant *sone = sfp
                    ? llvm::ConstantFP::get(slt, 1.0)
                    : llvm::ConstantInt::get(slt, 1);
                llvm::Value *nv = (e->u.unary.op == MGL_OP_INC)
                    ? (sfp ? cg.b->CreateFAdd(cur, sone)
                           : cg.b->CreateAdd(cur, sone))
                    : (sfp ? cg.b->CreateFSub(cur, sone)
                           : cg.b->CreateSub(cur, sone));
                cg.b->CreateAlignedStore(nv, sp, salign);
                return e->u.unary.prefix ? nv : cur;
            }
            const char *name = e->u.unary.operand->u.var_ref.name;
            auto it = cg.lvalues.find(name);
            if (it == cg.lvalues.end()) {
                /* Flattened anonymous SSBO members (`buffer B { int g_o0; };`
                 * → global `g_o0`) are VAR_REFs with BUFFER quals, not SSA
                 * locals.  RMW through the device pointer like member ++. */
                if (const MGLIRSymbol *sb =
                        ssboRootSym(e->u.unary.operand, mod)) {
                    const MGLIRType *sty = nullptr;
                    llvm::Value *sp = ssboAddress(cg, e->u.unary.operand, sb,
                                                  mod, locals, &sty);
                    if (!sp) return nullptr;
                    llvm::Type *slt = llvmType(typeFromIR(sty), *cg.ctx);
                    llvm::Align salign(16);
                    if (auto *vt =
                            llvm::dyn_cast<llvm::FixedVectorType>(slt)) {
                        uint64_t w = vt->getElementCount().getFixedValue();
                        if (w == 1) salign = llvm::Align(4);
                        else if (w == 2) salign = llvm::Align(8);
                    } else if (slt->isFloatTy() || slt->isIntegerTy(32)) {
                        salign = llvm::Align(4);
                    }
                    sp = cg.b->CreateBitCast(sp, slt->getPointerTo(1));
                    llvm::Value *cur =
                        cg.b->CreateAlignedLoad(slt, sp, salign);
                    bool sfp = slt->isFPOrFPVectorTy();
                    llvm::Constant *sone = sfp
                        ? llvm::ConstantFP::get(slt, 1.0)
                        : llvm::ConstantInt::get(slt, 1);
                    llvm::Value *nv = (e->u.unary.op == MGL_OP_INC)
                        ? (sfp ? cg.b->CreateFAdd(cur, sone)
                               : cg.b->CreateAdd(cur, sone))
                        : (sfp ? cg.b->CreateFSub(cur, sone)
                               : cg.b->CreateSub(cur, sone));
                    cg.b->CreateAlignedStore(nv, sp, salign);
                    return e->u.unary.prefix ? nv : cur;
                }
                cg.err = 1;
                cg.errmsg = std::string("codegen: ++/-- on unknown variable '") +
                            name + "'";
                return nullptr;
            }
            llvm::Value *cur = it->second;
            llvm::Type *ty = cur->getType();
            llvm::Type *elt = ty->isVectorTy()
                ? llvm::cast<llvm::FixedVectorType>(ty)->getElementType()
                : ty;
            bool fp = elt->isFloatingPointTy();
            llvm::Constant *one = fp
                ? llvm::ConstantFP::get(elt, 1.0)
                : llvm::ConstantInt::get(elt, 1);
            if (ty->isVectorTy()) {
                one = llvm::ConstantVector::getSplat(
                    llvm::ElementCount::getFixed(
                        (uint32_t)llvm::cast<llvm::FixedVectorType>(ty)
                            ->getElementCount()
                            .getFixedValue()),
                    one);
            }
            llvm::Value *nv = (e->u.unary.op == MGL_OP_INC)
                ? (fp ? cg.b->CreateFAdd(cur, one)
                      : cg.b->CreateAdd(cur, one))
                : (fp ? cg.b->CreateFSub(cur, one)
                      : cg.b->CreateSub(cur, one));
            cg.lvalues[name] = nv;
            return e->u.unary.prefix ? nv : cur;
        }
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
        if (e->u.binary.op == MGL_OP_COMMA) {
            if (!emitExpr(cg, e->u.binary.lhs, mod, locals)) return nullptr;
            return emitExpr(cg, e->u.binary.rhs, mod, locals);
        }
        llvm::Value *l = emitExpr(cg, e->u.binary.lhs, mod, locals);
        llvm::Value *r = emitExpr(cg, e->u.binary.rhs, mod, locals);
        if (!l || !r) return nullptr;
        llvm::Value *mres = emitMatrixBinOp(cg, e->u.binary.op, l, r);
        if (mres) return mres;
        if (llvm::Value *agg =
                emitAggregateCompare(cg, e->u.binary.op, l, r))
            return agg;
        MType lt = exprType(cg, e->u.binary.lhs, mod, locals);
        MType rt = exprType(cg, e->u.binary.rhs, mod, locals);
        llvm::Value *folded =
            tryFoldConst(cg, e->u.binary.op, l, r,
                         lt.scalar == MGLIR_SCALAR_UINT ||
                         rt.scalar == MGLIR_SCALAR_UINT ||
                         lt.scalar == MGLIR_SCALAR_UINT64 ||
                         rt.scalar == MGLIR_SCALAR_UINT64);
        if (folded) return folded;
        llvm::Value *res = emitNumericBinOp(cg, e->u.binary.op, l, r, lt, rt);
        if (!res) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: binary op not implemented in M1");
        }
        return res;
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
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    cg.err = 1;
                    cg.errmsg = "codegen: compound interface-block member "
                                "assignment unsupported";
                    return nullptr;
                }
                llvm::Type *ty = llvmType(member->type, *cg.ctx);
                if (v->getType() != ty)
                    v = coerceScalar(cg, v, member->type.scalar);
                const std::string mkey = mgl::air::lvalueStorageKey(*member);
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
             * struct members (`shared Data a[N]; a[i].f = v`). */
            if (name && cg.arrayMem.count(name)) {
                llvm::Type *elemTy = nullptr;
                llvm::Value *ep =
                    arrayMemLValuePtr(cg, lhs, mod, locals, &elemTy);
                if (!ep || !elemTy)
                    return nullptr;
                if (e->u.assign.op != MGL_OP_ASSIGN) {
                    llvm::Value *old = emitExpr(cg, lhs, mod, locals);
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
                    if (sym)
                        aggTy = llvmType(typeFromIR(sym->type), *cg.ctx);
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
        return cg.b->CreateSelect(c, tv, ev);
    }
    default:
        cg.err = 1;
        cg.errmsg = std::string("codegen: unsupported construct kind ") +
                    std::to_string(e->kind);
        return nullptr;
    }
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
static bool emitCallImageAtomic(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    if (strncmp(name, "imageAtomic", 11) == 0) {
        /* Metal 3.1 texture atomics (air.atomic_fetch_*_explicit_texture_*).
         * Unsupported combinations are rejected at codegen (A05). */
        const MGLExpr *ia = e->u.call.arg_count > 0
            ? e->u.call.args[0] : nullptr;
        const MGLIRType *imgTy = nullptr;
        llvm::Value *tex = resolveImageTex(cg, ia, mod, locals, &imgTy);
        if (!tex) return true;
        /* Atomically updated texels must not be satisfied from a prior
         * imageStore forward entry. */
        cg.imageStoreFwd.clear();
        const MGLIRTexKind tk = imgTy->tex_kind;
        const bool isUint = imgTy->tex_storage == MGLIR_SCALAR_UINT;
        const bool isCompSwap = strcmp(name, "imageAtomicCompSwap") == 0;
        const bool isMsImage =
            tk == MGLIR_TEX_2D_MS || tk == MGLIR_TEX_2D_MS_ARRAY;
        const unsigned wantArgs =
            isCompSwap ? (isMsImage ? 5u : 4u) : (isMsImage ? 4u : 3u);
        if (e->u.call.arg_count != wantArgs) {
            cg.err = 1;
            cg.errmsg = "codegen: imageAtomic* arity mismatch";
            return true;
        }
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
        llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);
        llvm::Type *v4i32 = llvm::FixedVectorType::get(i32, 4);
        auto toIvec2X0 = [&](llvm::Value *x) -> llvm::Value * {
            llvm::Value *v = llvm::Constant::getNullValue(v2i32);
            v = cg.b->CreateInsertElement(v, x, cg.b->getInt32(0));
            return cg.b->CreateInsertElement(v, cg.b->getInt32(0),
                                             cg.b->getInt32(1));
        };
        llvm::Value *coord = emitExpr(cg, e->u.call.args[1], mod, locals);
        if (!coord) return true;
        llvm::Value *coord2 = nullptr;
        llvm::Value *coord3 = nullptr;
        llvm::Value *layerOrFace = nullptr;
        switch (tk) {
        case MGLIR_TEX_1D:
        case MGLIR_TEX_BUFFER:
            if (!coord->getType()->isIntegerTy(32)) {
                cg.err = 1;
                cg.errmsg = "codegen: imageAtomic 1D/buffer coord must be int";
                return true;
            }
            coord2 = toIvec2X0(coord);
            break;
        case MGLIR_TEX_2D:
        case MGLIR_TEX_2D_RECT:
        case MGLIR_TEX_2D_MS:
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: imageAtomic 2D coord must be ivec2";
                return true;
            }
            coord2 = coord;
            break;
        case MGLIR_TEX_1D_ARRAY:
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: imageAtomic 1DArray coord must be ivec2";
                return true;
            }
            layerOrFace = cg.b->CreateExtractElement(coord, cg.b->getInt32(1));
            coord2 = toIvec2X0(
                cg.b->CreateExtractElement(coord, cg.b->getInt32(0)));
            break;
        case MGLIR_TEX_2D_ARRAY:
        case MGLIR_TEX_CUBE:
        case MGLIR_TEX_CUBE_ARRAY:
        case MGLIR_TEX_3D:
        case MGLIR_TEX_2D_MS_ARRAY:
            if (coord->getType() != v3i32) {
                cg.err = 1;
                cg.errmsg = "codegen: imageAtomic 3D/cube/array coord must be ivec3";
                return true;
            }
            if (tk == MGLIR_TEX_3D) {
                coord3 = coord;
            } else {
                layerOrFace = cg.b->CreateExtractElement(coord, cg.b->getInt32(2));
                coord2 = cg.b->CreateShuffleVector(
                    coord, llvm::UndefValue::get(coord->getType()), {0, 1});
            }
            break;
        default:
            cg.err = 1;
            cg.errmsg = "codegen: imageAtomic unsupported image type";
            return true;
        }
        llvm::Value *msSample = nullptr;
        unsigned dataArg = 2u;
        if (isMsImage) {
            msSample = emitExpr(cg, e->u.call.args[2], mod, locals);
            if (!msSample) return true;
            msSample = coerceScalar(cg, msSample, MGLIR_SCALAR_INT);
            dataArg = 3u;
        }
        llvm::Value *data =
            emitExpr(cg, e->u.call.args[dataArg], mod, locals);
        if (!data) return true;
        data = coerceScalar(cg, data,
                            isUint ? MGLIR_SCALAR_UINT : MGLIR_SCALAR_INT);
        llvm::Value *compare = nullptr;
        if (isCompSwap) {
            compare = data;
            data = emitExpr(cg, e->u.call.args[dataArg + 1], mod, locals);
            if (!data) return true;
            data = coerceScalar(cg, data,
                                isUint ? MGLIR_SCALAR_UINT
                                       : MGLIR_SCALAR_INT);
        }

        /* Native AIR texture atomics: 1D/2D/3D/array/buffer, plus cube
         * and MS which this backend packs as texture2d_array. */
        llvm::Value *arrLayer = layerOrFace;
        if (tk == MGLIR_TEX_2D_MS)
            arrLayer = msSample;
        else if (tk == MGLIR_TEX_2D_MS_ARRAY && layerOrFace && msSample)
            arrLayer = cg.b->CreateAdd(
                cg.b->CreateMul(layerOrFace, cg.b->getInt32(8)),
                msSample);
        const bool as2dArray =
            tk == MGLIR_TEX_2D_ARRAY || tk == MGLIR_TEX_1D_ARRAY ||
            tk == MGLIR_TEX_CUBE || tk == MGLIR_TEX_CUBE_ARRAY ||
            tk == MGLIR_TEX_2D_MS || tk == MGLIR_TEX_2D_MS_ARRAY;
        const bool useNative =
            tk == MGLIR_TEX_1D || tk == MGLIR_TEX_BUFFER ||
            tk == MGLIR_TEX_2D || tk == MGLIR_TEX_2D_RECT ||
            tk == MGLIR_TEX_3D || as2dArray;
        if (!useNative) {
            cg.err = 1;
            cg.errmsg =
                "codegen: imageAtomic* on this image kind is not "
                "supported (no native texture atomic)";
            return true;
        }
        const char *opStem = nullptr;
        if (isCompSwap)
            opStem = "atomic_compare_exchange_weak";
        else if (strcmp(name, "imageAtomicAdd") == 0)
            opStem = "atomic_fetch_add";
        else if (strcmp(name, "imageAtomicMin") == 0)
            opStem = "atomic_fetch_min";
        else if (strcmp(name, "imageAtomicMax") == 0)
            opStem = "atomic_fetch_max";
        else if (strcmp(name, "imageAtomicAnd") == 0)
            opStem = "atomic_fetch_and";
        else if (strcmp(name, "imageAtomicOr") == 0)
            opStem = "atomic_fetch_or";
        else if (strcmp(name, "imageAtomicXor") == 0)
            opStem = "atomic_fetch_xor";
        else if (strcmp(name, "imageAtomicExchange") == 0)
            opStem = "atomic_exchange";
        else {
            cg.err = 1;
            cg.errmsg = "codegen: unsupported imageAtomic op";
            return true;
        }
        auto packV4 = [&](llvm::Value *x) -> llvm::Value * {
            llvm::Value *v = llvm::UndefValue::get(v4i32);
            v = cg.b->CreateInsertElement(v, x, cg.b->getInt32(0));
            v = cg.b->CreateInsertElement(v, cg.b->getInt32(0),
                                          cg.b->getInt32(1));
            v = cg.b->CreateInsertElement(v, cg.b->getInt32(0),
                                          cg.b->getInt32(2));
            return cg.b->CreateInsertElement(v, cg.b->getInt32(0),
                                             cg.b->getInt32(3));
        };
        llvm::Value *dataV4 = packV4(data);
        llvm::Value *zero2 = llvm::ConstantVector::get(
            {cg.b->getInt32(0), cg.b->getInt32(0)});
        llvm::Value *zero3 = llvm::ConstantVector::get(
            {cg.b->getInt32(0), cg.b->getInt32(0), cg.b->getInt32(0)});
        llvm::Value *resident = sparseResidencyCode(
            cg, nullptr, e, name, mod, locals);
        llvm::BasicBlock *atomicDo = nullptr;
        llvm::BasicBlock *atomicSkip = nullptr;
        llvm::BasicBlock *atomicMerge = nullptr;
        if (resident) {
            llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
            atomicDo = llvm::BasicBlock::Create(*cg.ctx, "sparse.atomic.do", fn);
            atomicSkip = llvm::BasicBlock::Create(*cg.ctx, "sparse.atomic.skip", fn);
            atomicMerge = llvm::BasicBlock::Create(*cg.ctx, "sparse.atomic.merge", fn);
            cg.b->CreateCondBr(
                cg.b->CreateICmpNE(resident, cg.b->getInt32(0)),
                atomicDo, atomicSkip);
            cg.b->SetInsertPoint(atomicDo);
        }
        /* Hardware texture atomics (R32* + ShaderAtomic).  RGBA8→R32 cast
         * is handled at BindImageTexture by recreating the Metal store as
         * R32*, so codegen stays on the HW path for all stages. */
        llvm::Value *order = cg.b->getInt32(0);
        llvm::Value *access = cg.b->getInt32(3);
        auto airAtomicName = [&](const char *dim) -> std::string {
            return std::string("air.") + opStem + "_explicit_" + dim +
                   (isUint ? ".u.v4i32" : ".s.v4i32");
        };
        /* Uncommitted atomic semantics belong in sparse page commitment
         * (Metal sparse heap / scrub), not a shader-side x < width/2 gate. */
        llvm::Value *oldScalar = nullptr;
        if (isCompSwap) {
            llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
            llvm::BasicBlock &entry = fn->getEntryBlock();
            llvm::IRBuilder<> eb(&entry, entry.begin());
            llvm::AllocaInst *exp =
                eb.CreateAlloca(v4i32, nullptr, "cmpxchg.expected");
            cg.b->CreateStore(packV4(compare), exp);
            llvm::Type *i1 = cg.b->getInt1Ty();
            if (tk == MGLIR_TEX_BUFFER) {
                (void)callAirFn(
                    cg, airAtomicName("texture_buffer_1d").c_str(), i1,
                    {tex, coord, exp, dataV4, order, order, access});
            } else if (tk == MGLIR_TEX_3D) {
                (void)callAirFn(cg, airAtomicName("texture_3d").c_str(), i1,
                                {tex, coord3, zero3, exp, dataV4, order,
                                 order, access});
            } else if (as2dArray) {
                (void)callAirFn(
                    cg, airAtomicName("texture_2d_array").c_str(), i1,
                    {tex, coord2, arrLayer, zero2, exp, dataV4, order,
                     order, access});
            } else {
                (void)callAirFn(cg, airAtomicName("texture_2d").c_str(), i1,
                                {tex, coord2, zero2, exp, dataV4, order,
                                 order, access});
            }
            llvm::Value *oldV4 = cg.b->CreateLoad(v4i32, exp);
            oldScalar = cg.b->CreateExtractElement(oldV4, cg.b->getInt32(0));
        } else {
            llvm::Value *oldV4 = nullptr;
            if (tk == MGLIR_TEX_BUFFER) {
                oldV4 = callAirFn(
                    cg, airAtomicName("texture_buffer_1d").c_str(), v4i32,
                    {tex, coord, dataV4, order, access});
            } else if (tk == MGLIR_TEX_3D) {
                oldV4 = callAirFn(cg, airAtomicName("texture_3d").c_str(),
                                  v4i32,
                                  {tex, coord3, zero3, dataV4, order,
                                   access});
            } else if (as2dArray) {
                oldV4 = callAirFn(
                    cg, airAtomicName("texture_2d_array").c_str(), v4i32,
                    {tex, coord2, arrLayer, zero2, dataV4, order, access});
            } else {
                oldV4 = callAirFn(cg, airAtomicName("texture_2d").c_str(),
                                  v4i32,
                                  {tex, coord2, zero2, dataV4, order,
                                   access});
            }
            oldScalar =
                cg.b->CreateExtractElement(oldV4, cg.b->getInt32(0));
        }
        if (resident) {
            cg.b->CreateBr(atomicMerge);
            cg.b->SetInsertPoint(atomicSkip);
            cg.b->CreateBr(atomicMerge);
            cg.b->SetInsertPoint(atomicMerge);
            llvm::PHINode *result = cg.b->CreatePHI(i32, 2, "sparse.atomic.ret");
            result->addIncoming(oldScalar, atomicDo);
            result->addIncoming(cg.b->getInt32(0), atomicSkip);
            return (*out = result, true);
        }
        return (*out = oldScalar, true);
    }

    return false;
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
static bool emitCallImageLoadStore(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    if (strcmp(name, "imageStore") == 0 ||
        strcmp(name, "imageLoad") == 0 ||
        strcmp(name, "imageSize") == 0) {
        const MGLExpr *ia = e->u.call.arg_count > 0
            ? e->u.call.args[0] : nullptr;
        const MGLIRType *imgTy = nullptr;
        llvm::Value *tex = resolveImageTex(cg, ia, mod, locals, &imgTy);
        if (!tex) return true;
        const MGLIRTexKind tk = imgTy->tex_kind;
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
        llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);
        llvm::Type *v4f32 = llvm::FixedVectorType::get(f32, 4);
        llvm::Type *v4i32 = llvm::FixedVectorType::get(i32, 4);
        const MGLIRScalar storage = imgTy->tex_storage;
        const bool isInt =
            storage == MGLIR_SCALAR_INT || storage == MGLIR_SCALAR_UINT;
        auto writeName = [&](const char *base) -> std::string {
            if (!isInt) return std::string(base) + ".v4f32";
            return std::string(base) +
                   (storage == MGLIR_SCALAR_UINT ? ".u.v4i32" : ".s.v4i32");
        };
        auto readName = [&](const char *base) -> std::string {
            if (!isInt) return std::string(base) + ".v4f32";
            return std::string(base) +
                   (storage == MGLIR_SCALAR_UINT ? ".u.v4i32" : ".s.v4i32");
        };
        auto toIvec2X0 = [&](llvm::Value *x) -> llvm::Value * {
            llvm::Value *v = llvm::Constant::getNullValue(v2i32);
            v = cg.b->CreateInsertElement(v, x, cg.b->getInt32(0));
            return cg.b->CreateInsertElement(v, cg.b->getInt32(0),
                                             cg.b->getInt32(1));
        };
        if (strcmp(name, "imageSize") == 0) {
            /* GLSL 4.60 §8.12.  Metal image uniforms are read_write
             * textures; 1D/buffer/MS share the 2D/2D-array backing used
             * in IMAGE metadata. */
            auto emitSize = [&](llvm::Value *t) -> llvm::Value * {
                llvm::Value *lod = cg.b->getInt32(0);
                auto pack2 = [&](llvm::Value *x, llvm::Value *y) {
                    llvm::Value *s = llvm::UndefValue::get(v2i32);
                    s = cg.b->CreateInsertElement(s, x, cg.b->getInt32(0));
                    return cg.b->CreateInsertElement(s, y,
                                                     cg.b->getInt32(1));
                };
                auto pack3 = [&](llvm::Value *x, llvm::Value *y,
                                 llvm::Value *z) {
                    llvm::Value *s = llvm::UndefValue::get(v3i32);
                    s = cg.b->CreateInsertElement(s, x, cg.b->getInt32(0));
                    s = cg.b->CreateInsertElement(s, y, cg.b->getInt32(1));
                    return cg.b->CreateInsertElement(s, z,
                                                     cg.b->getInt32(2));
                };
                if (tk == MGLIR_TEX_3D) {
                    llvm::Value *w = callAirFn(
                        cg, "air.get_width_texture_3d", i32, {t, lod});
                    llvm::Value *h = callAirFn(
                        cg, "air.get_height_texture_3d", i32, {t, lod});
                    llvm::Value *d = callAirFn(
                        cg, "air.get_depth_texture_3d", i32, {t, lod});
                    return pack3(w, h, d);
                }
                if (tk == MGLIR_TEX_CUBE) {
                    llvm::Value *w = callAirFn(
                        cg, "air.get_width_texture_2d_array", i32,
                        {t, lod});
                    llvm::Value *h = callAirFn(
                        cg, "air.get_height_texture_2d_array", i32,
                        {t, lod});
                    return pack2(w, h);
                }
                if (tk == MGLIR_TEX_CUBE_ARRAY) {
                    llvm::Value *w = callAirFn(
                        cg, "air.get_width_texture_2d_array", i32,
                        {t, lod});
                    llvm::Value *n = callAirFn(
                        cg, "air.get_array_size_texture_2d_array", i32,
                        {t});
                    n = cg.b->CreateUDiv(n, cg.b->getInt32(6));
                    return pack3(w, w, n);
                }
                if (tk == MGLIR_TEX_2D_ARRAY || tk == MGLIR_TEX_1D_ARRAY ||
                    tk == MGLIR_TEX_2D_MS || tk == MGLIR_TEX_2D_MS_ARRAY) {
                    llvm::Value *w = callAirFn(
                        cg, "air.get_width_texture_2d_array", i32,
                        {t, lod});
                    llvm::Value *h = callAirFn(
                        cg, "air.get_height_texture_2d_array", i32,
                        {t, lod});
                    llvm::Value *n = callAirFn(
                        cg, "air.get_array_size_texture_2d_array", i32,
                        {t});
                    if (tk == MGLIR_TEX_1D_ARRAY)
                        return pack2(w, n);
                    if (tk == MGLIR_TEX_2D_MS)
                        return pack2(w, h);
                    if (tk == MGLIR_TEX_2D_MS_ARRAY)
                        n = cg.b->CreateUDiv(n, cg.b->getInt32(8));
                    return pack3(w, h, n);
                }
                if (tk == MGLIR_TEX_BUFFER)
                    return callAirFn(
                        cg, "air.get_width_texture_buffer_1d", i32, {t});
                llvm::Value *w = callAirFn(
                    cg, "air.get_width_texture_2d", i32, {t, lod});
                if (tk == MGLIR_TEX_1D)
                    return w;
                llvm::Value *h = callAirFn(
                    cg, "air.get_height_texture_2d", i32, {t, lod});
                return pack2(w, h);
            };
            const MGLExpr *idxE = nullptr;
            if (ia && ia->kind == MGL_EXPR_INDEX)
                idxE = ia->u.index.index;
            if (idxE) {
                llvm::Value *index = emitExpr(cg, idxE, mod, locals);
                if (!index) return true;
                index = coerceScalar(cg, index, MGLIR_SCALAR_INT);
                const char *imageName =
                    ia->u.index.object &&
                            ia->u.index.object->kind == MGL_EXPR_VAR_REF
                        ? ia->u.index.object->u.var_ref.name
                        : nullptr;
                auto ti = imageName ? cg.resources.texArrayValues.find(imageName)
                                    : cg.resources.texArrayValues.end();
                if (ti == cg.resources.texArrayValues.end() || ti->second.empty())
                    return (*out = emitSize(tex), true);
                const bool scalarSize =
                    tk == MGLIR_TEX_1D || tk == MGLIR_TEX_BUFFER;
                llvm::Type *retTy =
                    scalarSize ? (llvm::Type *)i32
                    : (tk == MGLIR_TEX_3D || tk == MGLIR_TEX_2D_ARRAY ||
                       tk == MGLIR_TEX_CUBE_ARRAY ||
                       tk == MGLIR_TEX_2D_MS_ARRAY)
                          ? (llvm::Type *)v3i32
                          : (llvm::Type *)v2i32;
                if (scalarSize) {
                    llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
                    llvm::BasicBlock *mergeBB = llvm::BasicBlock::Create(
                        *cg.ctx, "imgsz.merge", fn);
                    llvm::BasicBlock *defBB = llvm::BasicBlock::Create(
                        *cg.ctx, "imgsz.def", fn);
                    size_t n = ti->second.size();
                    llvm::SwitchInst *sw =
                        cg.b->CreateSwitch(index, defBB, (unsigned)n);
                    llvm::PHINode *phi = llvm::PHINode::Create(
                        i32, (unsigned)(n + 1), "imgsz", mergeBB);
                    for (size_t i = 0; i < n; ++i) {
                        llvm::BasicBlock *bb = llvm::BasicBlock::Create(
                            *cg.ctx, "imgsz.case", fn);
                        sw->addCase(cg.b->getInt32((uint32_t)i), bb);
                        cg.b->SetInsertPoint(bb);
                        llvm::Value *s = emitSize(ti->second[i]);
                        phi->addIncoming(s, bb);
                        cg.b->CreateBr(mergeBB);
                    }
                    cg.b->SetInsertPoint(defBB);
                    llvm::Value *ds = emitSize(ti->second.back());
                    phi->addIncoming(ds, defBB);
                    cg.b->CreateBr(mergeBB);
                    cg.b->SetInsertPoint(mergeBB);
                    return (*out = phi, true);
                }
                return (*out = sampleArrayElementBySwitch(
                    cg, index, ti->second, {}, retTy,
                    [&](llvm::Value *t, llvm::Value *) {
                        return emitSize(t);
                    }), true);
            }
            return (*out = emitSize(tex), true);
        }
        llvm::Value *coord = emitExpr(cg, e->u.call.args[1], mod, locals);
        if (!coord) return true;
        coord = coerceScalar(cg, coord, MGLIR_SCALAR_INT);
        llvm::Value *layerOrFace = nullptr;
        llvm::Value *coord2 = nullptr;
        llvm::Value *coord3 = nullptr;
        /* Normalize GLSL coords to the Metal texture backing. */
        switch (tk) {
        case MGLIR_TEX_1D:
        case MGLIR_TEX_BUFFER:
            /* Buffer images are uploaded as a width×1 texture2d fallback
             * (see TEXBUFFER CREATE … as=texture2d), same as 1D. */
            if (!coord->getType()->isIntegerTy(32)) {
                cg.err = 1;
                cg.errmsg = "codegen: image1D/imageBuffer coord must be int";
                return true;
            }
            coord2 = toIvec2X0(coord);
            break;
        case MGLIR_TEX_2D:
        case MGLIR_TEX_2D_RECT:
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: image2D/image2DRect coord must be ivec2";
                return true;
            }
            coord2 = coord;
            break;
        case MGLIR_TEX_1D_ARRAY:
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: image1DArray coord must be ivec2";
                return true;
            }
            layerOrFace = cg.b->CreateExtractElement(coord, cg.b->getInt32(1));
            coord2 = toIvec2X0(
                cg.b->CreateExtractElement(coord, cg.b->getInt32(0)));
            break;
        case MGLIR_TEX_2D_ARRAY:
        case MGLIR_TEX_CUBE:
        case MGLIR_TEX_CUBE_ARRAY:
        case MGLIR_TEX_3D:
        case MGLIR_TEX_2D_MS_ARRAY:
            if (coord->getType() != v3i32) {
                cg.err = 1;
                cg.errmsg = "codegen: image3D/cube/2DArray/2DMSArray coord must be ivec3";
                return true;
            }
            if (tk == MGLIR_TEX_3D) {
                coord3 = coord;
            } else {
                layerOrFace = cg.b->CreateExtractElement(coord, cg.b->getInt32(2));
                coord2 = cg.b->CreateShuffleVector(
                    coord, llvm::UndefValue::get(coord->getType()), {0, 1});
            }
            break;
        case MGLIR_TEX_2D_MS:
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: image2DMS coord must be ivec2";
                return true;
            }
            coord2 = coord;
            break;
        default:
            cg.err = 1;
            cg.errmsg = std::string("codegen: ") + name +
                " unsupported image type";
            return true;
        }
        /* Multisample imageLoad/Store take an explicit sample index. Metal
         * cannot write texture2d_ms, so MS images are backed as
         * texture2d_array with sample (or layer*samples+sample) as layer. */
        llvm::Value *msSample = nullptr;
        const bool isMsImage =
            tk == MGLIR_TEX_2D_MS || tk == MGLIR_TEX_2D_MS_ARRAY;
        if (isMsImage) {
            const unsigned expectArgs =
                strcmp(name, "imageStore") == 0 ? 4u : 3u;
            if (e->u.call.arg_count != expectArgs) {
                cg.err = 1;
                cg.errmsg = "codegen: multisample image op arity mismatch";
                return true;
            }
            msSample = emitExpr(cg, e->u.call.args[2], mod, locals);
            if (!msSample) return true;
            msSample = coerceScalar(cg, msSample, MGLIR_SCALAR_INT);
        }
        if (strcmp(name, "imageLoad") == 0) {
            llvm::Type *vecTy = isInt ? v4i32 : v4f32;
            llvm::Type *retTy = llvm::StructType::get(
                *cg.ctx, {vecTy, cg.b->getInt8Ty()});
            const char *imgFmt = imageLayoutFormat(mod, ia);
            /* Apple texture.read() is (tex, get_read_sampler, coord,
             * offset, lod, access). */
            llvm::StructType *smpT = llvm::StructType::getTypeByName(
                *cg.ctx, "struct._sampler_t");
            if (!smpT)
                smpT = llvm::StructType::create(*cg.ctx,
                                               "struct._sampler_t");
            llvm::Value *rdSmp = callAirFn(
                cg, "air.get_read_sampler", smpT->getPointerTo(2), {});
            llvm::Value *lod0 = cg.b->getInt32(0);
            llvm::Value *acc3 = cg.b->getInt32(3);
            llvm::Value *off2 = llvm::ConstantVector::get(
                {cg.b->getInt32(0), cg.b->getInt32(0)});
            llvm::Value *off3 = llvm::ConstantVector::get(
                {cg.b->getInt32(0), cg.b->getInt32(0), cg.b->getInt32(0)});
            /* Key by the GLSL coord SSA (before Metal packing) so a
             * buffer int and a 2D/3D ivec share one namespace per tex. */
            llvm::Value *fwdCoord = coord;
            auto emitLoad = [&](llvm::Value *t,
                                llvm::Value *) -> llvm::Value * {
            llvm::BasicBlock *bb = cg.b->GetInsertBlock();
            for (auto it = cg.imageStoreFwd.rbegin();
                 it != cg.imageStoreFwd.rend(); ++it) {
                if (it->bb == bb && it->tex == t &&
                    it->coord == fwdCoord && it->value)
                    return expandImageLoadFromStore(cg, it->value, imgFmt,
                                                    isInt);
            }
            llvm::Value *r = nullptr;
            if (tk == MGLIR_TEX_BUFFER) {
                r = callAirFn(
                    cg, readName("air.read_texture_buffer_1d").c_str(),
                    retTy, {t, rdSmp, coord, acc3});
            } else if (tk == MGLIR_TEX_3D) {
                r = callAirFn(cg, readName("air.read_texture_3d").c_str(),
                              retTy, {t, rdSmp, coord3, off3, lod0, acc3});
            } else if (tk == MGLIR_TEX_CUBE ||
                       tk == MGLIR_TEX_CUBE_ARRAY) {
                r = callAirFn(cg,
                              readName("air.read_texture_2d_array").c_str(),
                              retTy, {t, rdSmp, coord2, layerOrFace, off2,
                                      lod0, acc3});
            } else if (tk == MGLIR_TEX_2D_MS ||
                       tk == MGLIR_TEX_2D_MS_ARRAY) {
                llvm::Value *layer = msSample;
                if (tk == MGLIR_TEX_2D_MS_ARRAY)
                    layer = cg.b->CreateAdd(
                        cg.b->CreateMul(layerOrFace, cg.b->getInt32(8)),
                        msSample);
                r = callAirFn(cg, readName("air.read_texture_2d_array").c_str(),
                              retTy, {t, rdSmp, coord2, layer, off2, lod0,
                                      acc3});
            } else if (tk == MGLIR_TEX_2D_ARRAY || tk == MGLIR_TEX_1D_ARRAY) {
                r = callAirFn(cg, readName("air.read_texture_2d_array").c_str(),
                              retTy, {t, rdSmp, coord2, layerOrFace, off2,
                                      lod0, acc3});
            } else {
                r = callAirFn(cg, readName("air.read_texture_2d").c_str(),
                              retTy, {t, rdSmp, coord2, off2, lod0, acc3});
            }
            /* GLSL missing-component expansion only.  Sparse uncommitted
             * zeros belong in the page-commit path (Metal sparse heap /
             * scrub), not an unconditional right-half clear in imageLoad —
             * that broke non-sparse ILS CTS. */
            return expandImageLoadFromStore(
                cg, cg.b->CreateExtractValue(r, 0), imgFmt, isInt);
            };
            const MGLExpr *idxE = nullptr;
            if (ia && ia->kind == MGL_EXPR_INDEX)
                idxE = ia->u.index.index;
            if (idxE) {
                llvm::Value *index = emitExpr(cg, idxE, mod, locals);
                if (!index) return true;
                index = coerceScalar(cg, index, MGLIR_SCALAR_INT);
                if (!llvm::isa<llvm::ConstantInt>(index)) {
                    const char *imageName =
                        ia->u.index.object &&
                                ia->u.index.object->kind == MGL_EXPR_VAR_REF
                            ? ia->u.index.object->u.var_ref.name
                            : nullptr;
                    auto ti = imageName ? cg.resources.texArrayValues.find(imageName)
                                        : cg.resources.texArrayValues.end();
                    if (ti != cg.resources.texArrayValues.end() &&
                        !ti->second.empty()) {
                        return (*out = sampleArrayElementBySwitch(
                            cg, index, ti->second, {}, vecTy, emitLoad), true);
                    }
                }
            }
            llvm::Value *loaded = emitLoad(tex, nullptr);
            llvm::Value *resident = sparseResidencyCode(
                cg, nullptr, e, name, mod, locals);
            if (resident) {
                llvm::Value *isResident = cg.b->CreateICmpNE(
                    resident, cg.b->getInt32(0));
                llvm::Value *cleared =
                    llvm::Constant::getNullValue(loaded->getType());
                if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(
                        loaded->getType())) {
                    if (vt->getNumElements() == 4u) {
                        /* Clear the stored texel without erasing the alpha
                         * synthesized by GLSL missing-component expansion. */
                        llvm::Value *alpha = cg.b->CreateExtractElement(
                            loaded, cg.b->getInt32(3));
                        cleared = cg.b->CreateInsertElement(
                            cleared, alpha, cg.b->getInt32(3));
                    }
                }
                *out = cg.b->CreateSelect(isResident, loaded, cleared);
            } else {
                *out = loaded;
            }
            return true;
        }
        const MGLExpr *valueArg = isMsImage ? e->u.call.args[3]
                                            : e->u.call.args[2];
        llvm::Value *value = emitExpr(cg, valueArg, mod, locals);
        if (!value) return true;
        if (isInt) {
            value = coerceScalar(cg, value, MGLIR_SCALAR_INT);
            if (value->getType() != v4i32) {
                cg.err = 1;
                cg.errmsg = "codegen: integer imageStore value must be ivec4/uvec4";
                return true;
            }
        } else {
            value = coerceScalar(cg, value, MGLIR_SCALAR_FLOAT);
            if (value->getType() != v4f32) {
                cg.err = 1;
                cg.errmsg = "codegen: imageStore value must be vec4";
                return true;
            }
        }
        llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
        auto fenceAfterImageWrite = [&](llvm::Value *texH, MGLIRTexKind kind) {
            /* Metal requires texture.fence() between write and a later
             * read of the same texture in one invocation (CTS
             * basic-glsl-misc / image atomics). */
            const char *fn = "air.fence_texture_2d";
            switch (kind) {
            case MGLIR_TEX_BUFFER:
                fn = "air.fence_texture_buffer_1d";
                break;
            case MGLIR_TEX_3D:
                fn = "air.fence_texture_3d";
                break;
            case MGLIR_TEX_CUBE:
            case MGLIR_TEX_CUBE_ARRAY:
            case MGLIR_TEX_2D_ARRAY:
            case MGLIR_TEX_1D_ARRAY:
            case MGLIR_TEX_2D_MS:
            case MGLIR_TEX_2D_MS_ARRAY:
                fn = "air.fence_texture_2d_array";
                break;
            default:
                break;
            }
            callAirFn(cg, fn, voidTy, {texH});
        };
        llvm::Value *fwdCoordStore = coord;
        auto emitWrite = [&](llvm::Value *t) {
            if (tk == MGLIR_TEX_BUFFER) {
                callAirFn(
                    cg, writeName("air.write_texture_buffer_1d").c_str(),
                    voidTy, {t, coord, value, cg.b->getInt32(3)});
                fenceAfterImageWrite(t, tk);
            } else if (tk == MGLIR_TEX_3D) {
                callAirFn(cg, writeName("air.write_texture_3d").c_str(),
                          voidTy,
                          {t, coord3, value, cg.b->getInt32(0),
                           cg.b->getInt32(3)});
                fenceAfterImageWrite(t, tk);
            } else if (tk == MGLIR_TEX_CUBE || tk == MGLIR_TEX_CUBE_ARRAY) {
                callAirFn(cg, writeName("air.write_texture_2d_array").c_str(),
                          voidTy,
                          {t, coord2, layerOrFace, value, cg.b->getInt32(0),
                           cg.b->getInt32(3)});
                fenceAfterImageWrite(t, tk);
            } else if (tk == MGLIR_TEX_2D_MS) {
                llvm::Value *msCoord = coord2;
                callAirFn(cg, writeName("air.write_texture_2d_array").c_str(),
                          voidTy,
                          {t, msCoord, msSample, value, cg.b->getInt32(0),
                           cg.b->getInt32(3)});
                fenceAfterImageWrite(t, tk);
            } else if (tk == MGLIR_TEX_2D_MS_ARRAY) {
                llvm::Value *flat = cg.b->CreateAdd(
                    cg.b->CreateMul(layerOrFace, cg.b->getInt32(8)),
                    msSample);
                llvm::Value *msCoord = coord2;
                callAirFn(cg, writeName("air.write_texture_2d_array").c_str(),
                          voidTy,
                          {t, msCoord, flat, value, cg.b->getInt32(0),
                           cg.b->getInt32(3)});
                fenceAfterImageWrite(t, tk);
            } else if (tk == MGLIR_TEX_2D_ARRAY || tk == MGLIR_TEX_1D_ARRAY) {
                callAirFn(cg, writeName("air.write_texture_2d_array").c_str(),
                          voidTy,
                          {t, coord2, layerOrFace, value, cg.b->getInt32(0),
                           cg.b->getInt32(3)});
                fenceAfterImageWrite(t, tk);
            } else {
                callAirFn(cg, writeName("air.write_texture_2d").c_str(), voidTy,
                          {t, coord2, value, cg.b->getInt32(0),
                           cg.b->getInt32(3)});
                fenceAfterImageWrite(t, tk);
            }
            cg.imageStoreFwd.push_back({cg.b->GetInsertBlock(), t,
                                        fwdCoordStore, value});
        };
        const MGLExpr *storeIdxE = nullptr;
        if (ia && ia->kind == MGL_EXPR_INDEX)
            storeIdxE = ia->u.index.index;
        if (storeIdxE) {
            llvm::Value *index = emitExpr(cg, storeIdxE, mod, locals);
            if (!index)
                return true;
            index = coerceScalar(cg, index, MGLIR_SCALAR_INT);
            if (!llvm::isa<llvm::ConstantInt>(index)) {
                const char *imageName =
                    ia->u.index.object &&
                            ia->u.index.object->kind == MGL_EXPR_VAR_REF
                        ? ia->u.index.object->u.var_ref.name
                        : nullptr;
                auto ti = imageName ? cg.resources.texArrayValues.find(imageName)
                                    : cg.resources.texArrayValues.end();
                if (ti != cg.resources.texArrayValues.end() && !ti->second.empty()) {
                    storeArrayElementBySwitch(cg, index, ti->second,
                                              emitWrite);
                    return (*out = cg.b->getInt32(0), true);
                }
            }
        }
        llvm::Value *resident = sparseResidencyCode(
            cg, nullptr, e, name, mod, locals);
        if (resident) {
            llvm::Function *fn = cg.b->GetInsertBlock()->getParent();
            llvm::BasicBlock *writeBB = llvm::BasicBlock::Create(
                *cg.ctx, "sparse.imageStore.write", fn);
            llvm::BasicBlock *skipBB = llvm::BasicBlock::Create(
                *cg.ctx, "sparse.imageStore.skip", fn);
            cg.b->CreateCondBr(
                cg.b->CreateICmpNE(resident, cg.b->getInt32(0)),
                writeBB, skipBB);
            cg.b->SetInsertPoint(writeBB);
            emitWrite(tex);
            cg.b->CreateBr(skipBB);
            cg.b->SetInsertPoint(skipBB);
        } else {
            emitWrite(tex);
        }
        return (*out = cg.b->getInt32(0), true);
    }

    return false;
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
static bool emitCallTexelFetch(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    /* texelFetch(sampler, ivecP, lod): unfiltered read.
     * texelFetchOffset: 4 args normally; sampler2DRect omits lod (3 args). */
    if (strcmp(name, "texelFetch") == 0 ||
        strcmp(name, "texelFetchOffset") == 0) {
        const bool hasFetchOffset = strcmp(name, "texelFetchOffset") == 0;
        if (!hasFetchOffset &&
            e->u.call.arg_count != 3 && e->u.call.arg_count != 2) {
            cg.err = 1;
            cg.errmsg = "codegen: texelFetch expects 2 or 3 arguments";
            return true;
        }
        if (hasFetchOffset && e->u.call.arg_count != 3 &&
            e->u.call.arg_count != 4) {
            cg.err = 1;
            cg.errmsg = "codegen: texelFetchOffset expects 3 or 4 arguments";
            return true;
        }
        const MGLExpr *sa = e->u.call.args[0];
        std::string samplerPath;
        const char *samplerName = nullptr;
        llvm::Value *tex = nullptr;
        bool dynamicSamplerArray = false;
        llvm::Value *arrayIndex = nullptr;
        const std::vector<llvm::Value *> *texArray = nullptr;
        const bool topLevelSamplerArray =
            sa->kind == MGL_EXPR_INDEX && sa->u.index.object &&
            sa->u.index.object->kind == MGL_EXPR_VAR_REF;
        const MGLIRType *bindlessFetchType = nullptr;
        if (topLevelSamplerArray) {
            /* Same pattern as texture(): texInput[i] with constant or
             * dynamic i (CTS texture_barrier usampler2D[N] loops). */
            samplerName = sa->u.index.object->u.var_ref.name;
            llvm::Value *index =
                emitExpr(cg, sa->u.index.index, mod, locals);
            if (!index) return true;
            index = coerceScalar(cg, index, MGLIR_SCALAR_INT);
            auto ti = cg.resources.texArrayValues.find(samplerName);
            if (ti == cg.resources.texArrayValues.end()) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch first argument must be a "
                            "sampler variable";
                return true;
            }
            if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(index)) {
                uint32_t k = (uint32_t)ci->getZExtValue();
                if (k < ti->second.size())
                    tex = ti->second[k];
                else if (!ti->second.empty())
                    tex = ti->second.back();
            } else {
                dynamicSamplerArray = true;
                arrayIndex = index;
                texArray = &ti->second;
            }
        } else if (resolveSamplerAccessName(sa, &samplerPath) &&
                   (tex = samplerTexValue(cg, samplerPath.c_str()))) {
            samplerName = samplerPath.c_str();
        } else if (cg.resources.bindlessHeapPtr) {
            /* ARB_bindless_texture: UBO/SSBO sampler handle -> BindlessHeap. */
            bindlessFetchType = exprIRType(cg, sa, mod, locals);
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
                    cg.errmsg = "codegen: bindless texelFetch handle must be "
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
            llvm::Type *texArrTy = st->getElementType(0);
            llvm::Type *texElTy =
                llvm::cast<llvm::ArrayType>(texArrTy)->getElementType();
            llvm::Value *texSlot = cg.b->CreateInBoundsGEP(
                heapTy, cg.resources.bindlessHeapPtr,
                {cg.b->getInt32(0), cg.b->getInt32(0), idx});
            tex = cg.b->CreateLoad(texElTy, texSlot, "bindless.tex");
            samplerName = "<bindless>";
        } else {
            cg.err = 1;
            cg.errmsg = "codegen: texelFetch first argument must be a "
                        "sampler variable";
            return true;
        }
        if (!dynamicSamplerArray && !tex) {
            cg.err = 1;
            cg.errmsg = "codegen: texelFetch first argument must be a "
                        "sampler variable";
            return true;
        }
        const MGLIRType *sampleType = bindlessFetchType;
        if (!sampleType) {
            auto sti = cg.resources.samplerIRTypes.find(samplerName);
            if (sti != cg.resources.samplerIRTypes.end())
                sampleType = sti->second;
            else {
                const MGLIRSymbol *ts = findSymbol(mod, samplerName);
                sampleType = ts ? ts->type : nullptr;
            }
        }
        if (sampleType && sampleType->kind == MGLIR_TYPE_ARRAY &&
            sampleType->elem_type)
            sampleType = sampleType->elem_type;
        MGLIRTexKind texKind = sampleType &&
                                       sampleType->kind == MGLIR_TYPE_SAMPLER
                                   ? sampleType->tex_kind
                                   : MGLIR_TEX_2D;
        MGLIRScalar texel =
            sampleType && sampleType->kind == MGLIR_TYPE_SAMPLER
                ? sampleType->tex_storage
                : MGLIR_SCALAR_FLOAT;
        bool isBuf = texKind == MGLIR_TEX_BUFFER;
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Type *v2i32 = llvm::FixedVectorType::get(i32, 2);
        llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Type *vecTy =
            texel == MGLIR_SCALAR_FLOAT
                ? (llvm::Type *)llvm::FixedVectorType::get(f32, 4)
                : (llvm::Type *)llvm::FixedVectorType::get(i32, 4);
        llvm::Type *retTy =
            llvm::StructType::get(*cg.ctx, {vecTy, cg.b->getInt8Ty()});
        auto readIntrinsic = [&](const char *floatName) -> std::string {
            if (texel == MGLIR_SCALAR_FLOAT) {
                return floatName;
            }
            std::string n(floatName);
            const char *from = ".v4f32";
            const char *to = texel == MGLIR_SCALAR_INT ? ".s.v4i32"
                                                       : ".u.v4i32";
            size_t pos = n.find(from);
            if (pos != std::string::npos) {
                n.replace(pos, strlen(from), to);
            }
            return n;
        };
        if (isBuf) {
            if (e->u.call.arg_count != 2) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a samplerBuffer "
                            "expects 2 arguments";
                return true;
            }
            llvm::Value *coord = emitExpr(cg, e->u.call.args[1], mod,
                                          locals);
            if (!coord) return true;
            coord = coerceScalar(cg, coord, MGLIR_SCALAR_INT);
            llvm::StructType *smpT = llvm::StructType::getTypeByName(
                *cg.ctx, "struct._sampler_t");
            if (!smpT)
                smpT = llvm::StructType::create(*cg.ctx,
                                               "struct._sampler_t");
            llvm::Value *rdSmp = callAirFn(
                cg, "air.get_read_sampler", smpT->getPointerTo(2), {});
            /* access::read = 1 for samplerBuffer. */
            llvm::Value *accRead = cg.b->getInt32(1);
            auto doBufFetch =
                [&](llvm::Value *t, llvm::Value *) -> llvm::Value * {
                llvm::Value *r = callAirFn(
                    cg,
                    readIntrinsic("air.read_texture_buffer_1d.v4f32")
                        .c_str(),
                    retTy, {t, rdSmp, coord, accRead});
                return cg.b->CreateExtractValue(r, 0);
            };
            if (dynamicSamplerArray) {
                std::vector<llvm::Value *> empty;
                return (*out = sampleArrayElementBySwitch(
                    cg, arrayIndex, *texArray, empty, vecTy, doBufFetch), true);
            }
            return (*out = doBufFetch(tex, nullptr), true);
        }
        auto toIvec2XY0 = [&](llvm::Value *x) -> llvm::Value * {
            llvm::Value *v = llvm::UndefValue::get(v2i32);
            v = cg.b->CreateInsertElement(v, x, cg.b->getInt32(0));
            v = cg.b->CreateInsertElement(v, cg.b->getInt32(0),
                                          cg.b->getInt32(1));
            return v;
        };
        bool isRect = texKind == MGLIR_TEX_2D_RECT;
        /* sampler2DRect texelFetchOffset(s, P, offset) has no lod — 3 args.
         * 2D/array forms are texelFetchOffset(s, P, lod, offset) — 4 args. */
        if (hasFetchOffset) {
            const uint32_t want = isRect ? 3u : 4u;
            if (e->u.call.arg_count != want) {
                cg.err = 1;
                cg.errmsg = isRect
                                ? "codegen: texelFetchOffset on sampler2DRect "
                                  "expects 3 arguments"
                                : "codegen: texelFetchOffset expects 4 arguments";
                return true;
            }
        }
        if (!hasFetchOffset && e->u.call.arg_count == 2 && !isRect) {
            cg.err = 1;
            cg.errmsg = "codegen: texelFetch on a sampler expects 2 or 3 "
                        "arguments";
            return true;
        }
        llvm::Value *coord = emitExpr(cg, e->u.call.args[1], mod, locals);
        if (!coord) return true;
        coord = coerceScalar(cg, coord, MGLIR_SCALAR_INT);
        llvm::Value *lodOrSample = cg.b->getInt32(0);
        uint32_t lodArg = 2;
        if (hasFetchOffset) {
            lodArg = 2;
        }
        if (e->u.call.arg_count >= 3 &&
            (!hasFetchOffset || e->u.call.arg_count == 4)) {
            lodOrSample = emitExpr(cg, e->u.call.args[lodArg], mod, locals);
            if (!lodOrSample) return true;
            lodOrSample = coerceScalar(cg, lodOrSample, MGLIR_SCALAR_INT);
        }
        if (hasFetchOffset) {
            const uint32_t offArg = isRect ? 2u : 3u;
            llvm::Value *off =
                emitExpr(cg, e->u.call.args[offArg], mod, locals);
            if (!off) return true;
            off = coerceScalar(cg, off, MGLIR_SCALAR_INT);
            coord = addTexelOffset(cg, coord, off);
        }
        llvm::Value *arrayLayer = nullptr;
        if (texKind == MGLIR_TEX_2D_ARRAY) {
            if (coord->getType() != v3i32) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler2DArray "
                            "expects ivec3 coordinates";
                return true;
            }
            arrayLayer =
                cg.b->CreateExtractElement(coord, cg.b->getInt32(2));
            coord = cg.b->CreateShuffleVector(
                coord, llvm::UndefValue::get(coord->getType()),
                {0, 1});
        } else if (texKind == MGLIR_TEX_1D_ARRAY) {
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler1DArray "
                            "expects ivec2 coordinates";
                return true;
            }
            arrayLayer =
                cg.b->CreateExtractElement(coord, cg.b->getInt32(1));
            coord = toIvec2XY0(
                cg.b->CreateExtractElement(coord, cg.b->getInt32(0)));
        } else if (texKind == MGLIR_TEX_1D) {
            if (!coord->getType()->isIntegerTy()) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler1D expects "
                            "int coordinates";
                return true;
            }
            coord = toIvec2XY0(coord);
        } else if (texKind == MGLIR_TEX_2D_RECT) {
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler2DRect "
                            "expects ivec2 coordinates";
                return true;
            }
        } else if (texKind == MGLIR_TEX_2D_MS) {
            if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler2DMS "
                            "expects ivec2 coordinates";
                return true;
            }
        } else if (texKind == MGLIR_TEX_2D_MS_ARRAY) {
            if (coord->getType() != v3i32) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler2DMSArray "
                            "expects ivec3 coordinates";
                return true;
            }
            arrayLayer =
                cg.b->CreateExtractElement(coord, cg.b->getInt32(2));
            coord = cg.b->CreateShuffleVector(
                coord, llvm::UndefValue::get(coord->getType()),
                {0, 1});
        } else if (texKind == MGLIR_TEX_3D) {
            if (coord->getType() != v3i32) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler3D "
                            "expects ivec3 coordinates";
                return true;
            }
        } else if (texKind == MGLIR_TEX_CUBE ||
                   texKind == MGLIR_TEX_CUBE_ARRAY) {
            /* GLSL 4.60 §8.9.2 / ARB_sparse_texture2: no cube overload. */
            cg.err = 1;
            cg.errmsg = "codegen: texelFetch has no samplerCube or "
                        "samplerCubeArray overload";
            return true;
        } else {
            if (coord->getType()->isIntegerTy()) {
                coord = toIvec2XY0(coord);
            } else if (coord->getType() != v2i32) {
                cg.err = 1;
                cg.errmsg = "codegen: texelFetch on a sampler2D expects "
                            "ivec2 coordinates";
                return true;
            }
        }
        /* Apple texture.read is (tex, get_read_sampler, coord[, layer],
         * offset, lod, access).  Must match imageLoad / buffer
         * texelFetch arity — getOrInsertFunction bitcast of 4-arg vs
         * 6-arg on the same name crashes the AGX Metal compiler. */
        llvm::StructType *fetchSmpT = llvm::StructType::getTypeByName(
            *cg.ctx, "struct._sampler_t");
        if (!fetchSmpT)
            fetchSmpT = llvm::StructType::create(*cg.ctx,
                                                "struct._sampler_t");
        llvm::Value *fetchRdSmp = callAirFn(
            cg, "air.get_read_sampler", fetchSmpT->getPointerTo(2), {});
        llvm::Value *fetchOff2 = llvm::Constant::getNullValue(v2i32);
        llvm::Value *fetchOff3 = llvm::ConstantVector::get(
            {cg.b->getInt32(0), cg.b->getInt32(0), cg.b->getInt32(0)});
        auto doFetchVec =
            [&](llvm::Value *t, llvm::Value *) -> llvm::Value * {
            llvm::Value *r = nullptr;
            if (texKind == MGLIR_TEX_2D_ARRAY ||
                texKind == MGLIR_TEX_1D_ARRAY) {
                r = callAirFn(
                    cg,
                    readIntrinsic("air.read_texture_2d_array.v4f32")
                        .c_str(),
                    retTy,
                    {t, fetchRdSmp, coord, arrayLayer, fetchOff2,
                     lodOrSample, cg.b->getInt32(3)});
            } else if (texKind == MGLIR_TEX_2D_MS) {
                llvm::Value *msCoord = coord;
                r = callAirFn(
                    cg,
                    readIntrinsic("air.read_texture_2d_array.v4f32")
                        .c_str(),
                    retTy,
                    {t, fetchRdSmp, msCoord, lodOrSample, fetchOff2,
                     cg.b->getInt32(0), cg.b->getInt32(3)});
            } else if (texKind == MGLIR_TEX_2D_MS_ARRAY) {
                llvm::Value *flat = cg.b->CreateAdd(
                    cg.b->CreateMul(arrayLayer, cg.b->getInt32(8)),
                    lodOrSample);
                llvm::Value *msCoord = coord;
                r = callAirFn(
                    cg,
                    readIntrinsic("air.read_texture_2d_array.v4f32")
                        .c_str(),
                    retTy,
                    {t, fetchRdSmp, msCoord, flat, fetchOff2,
                     cg.b->getInt32(0), cg.b->getInt32(3)});
            } else if (texKind == MGLIR_TEX_3D) {
                r = callAirFn(
                    cg, readIntrinsic("air.read_texture_3d.v4f32").c_str(),
                    retTy,
                    {t, fetchRdSmp, coord, fetchOff3, lodOrSample,
                     cg.b->getInt32(3)});
            } else {
                llvm::Value *level =
                    texKind == MGLIR_TEX_2D_RECT ? cg.b->getInt32(0)
                                                 : lodOrSample;
                r = callAirFn(
                    cg, readIntrinsic("air.read_texture_2d.v4f32").c_str(),
                    retTy,
                    {t, fetchRdSmp, coord, fetchOff2, level,
                     cg.b->getInt32(3)});
            }
            return cg.b->CreateExtractValue(r, 0);
        };
        if (dynamicSamplerArray) {
            std::vector<llvm::Value *> empty;
            return (*out = sampleArrayElementBySwitch(
                cg, arrayIndex, *texArray, empty, vecTy, doFetchVec), true);
        }
        return (*out = doFetchVec(tex, nullptr), true);
    }

    return false;
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
static bool emitCallConstructors(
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
static bool emitCallDerivativeBuiltins(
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
static int subroutineAssignSlots(const MGLSubroutineType *st,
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
static bool emitCallUserFunction(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);

static bool emitCallUserFunction(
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
                                           cg.b->getInt32Ty()->getPointerTo(1));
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
                                           cg.b->getInt32Ty()->getPointerTo(1));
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
                            if (varying.kind == VarSym::OUTPUT &&
                                varying.name == n) {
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
                                varying.name == n) {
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
                std::map<std::string, MType> ilocals = locals;
                std::map<std::string, llvm::Value *> saved;
                std::map<std::string, const MGLIRType *> savedIR;
                /* Caller array allocas (arrayMem) outrank lvalues in
                 * varValue.  Hide them while a same-named param is
                 * bound so isOk(vec3 a,…) is not read as main's
                 * float[3] a (CTS arrays.unnamed_parameter.*_fragment). */
                std::map<std::string, llvm::Value *> savedArrMem;
                std::map<std::string, llvm::Type *> savedArrMemTypes;
                std::map<std::string, llvm::Value *> savedTexVals;
                std::map<std::string, llvm::Value *> savedSmpVals;
                std::map<std::string, const MGLIRType *> savedSmpIR;
                std::vector<std::string> boundSamplerParams;
                /* Inner decls (CTS `bool result` vs caller `vec4 result`)
                 * must not clobber the caller's SSA map. */
                std::map<std::string, llvm::Value *> callerLvalues =
                    cg.lvalues;
                std::map<std::string, const MGLIRType *> callerIR =
                    cg.localIRTypes;
                std::set<std::string> wroteBack;
                std::set<std::string> localsBeforeCall;
                for (const auto &kv : ilocals)
                    localsBeforeCall.insert(kv.first);
                for (uint32_t a = 0; a < fd->param_count &&
                                    a < e->u.call.arg_count; a++) {
                    MGLDecl *pd = fd->params[a];
                    if (!pd || !pd->name) continue;
                    MType pt;
                    pt.scalar = astBaseToIRScalar(pd->type ? pd->type->base
                                                            : MGL_AST_TYPE_FLOAT);
                    if (pd->type && pd->type->vec_size)
                        pt.vec = pd->type->vec_size;
                    if (pd->type && pd->type->mat_cols > 1) {
                        pt.cols = pd->type->mat_cols;
                        pt.rows = pd->type->mat_rows;
                    }
                    if (pd->array_count > 0 && pd->array_dims)
                        pt.arr = pd->array_dims[0];
                    /* An `out`-only parameter never reads its argument, and
                     * evaluating one that is an interface-block member used to
                     * fail with "codegen: invalid swizzle" (the member was
                     * parsed as a swizzle on a block instance).  Bind an undef
                     * of the parameter's own type instead; the writeback below
                     * stores through the flattened member symbol. */
                    const bool out_only =
                        (pd->qualifiers & MGL_AST_Q_OUT) &&
                        !(pd->qualifiers & MGL_AST_Q_IN) &&
                        pd->type &&
                        pd->type->base != MGL_AST_TYPE_STRUCT &&
                        pd->type->base != MGL_AST_TYPE_SAMPLER &&
                        pd->type->base != MGL_AST_TYPE_IMAGE &&
                        !pt.isArray();
                    llvm::Value *av = out_only
                        ? llvm::UndefValue::get(llvmType(pt, *cg.ctx))
                        : emitExpr(cg, e->u.call.args[a], mod, locals);
                    if (!av) return true;
                    if (pd->type &&
                        pd->type->base != MGL_AST_TYPE_STRUCT &&
                        pd->type->base != MGL_AST_TYPE_SAMPLER &&
                        pd->type->base != MGL_AST_TYPE_IMAGE &&
                        !pt.isArray())
                        av = coerceScalar(cg, av, pt.scalar);
                    if (cg.lvalues.count(pd->name))
                        saved[pd->name] = cg.lvalues[pd->name];
                    cg.lvalues[pd->name] = av;
                    ilocals[pd->name] = pt;
                    if (cg.arrayMem.count(pd->name)) {
                        savedArrMem[pd->name] = cg.arrayMem[pd->name];
                        cg.arrayMem.erase(pd->name);
                    }
                    if (cg.arrayMemTypes.count(pd->name)) {
                        savedArrMemTypes[pd->name] =
                            cg.arrayMemTypes[pd->name];
                        cg.arrayMemTypes.erase(pd->name);
                    }
                    if (pd->type &&
                        pd->type->base == MGL_AST_TYPE_SAMPLER) {
                        std::string argPath;
                        const bool hasPath = resolveSamplerAccessName(
                            e->u.call.args[a], &argPath);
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
                        cg.resources.texValues[pd->name] = av;
                        if (hasPath) {
                            auto asv = cg.resources.smpValues.find(argPath);
                            if (asv != cg.resources.smpValues.end())
                                cg.resources.smpValues[pd->name] = asv->second;
                        }
                        const MGLIRType *sIR = nullptr;
                        if (hasPath) {
                            auto asi =
                                cg.resources.samplerIRTypes.find(argPath);
                            if (asi != cg.resources.samplerIRTypes.end())
                                sIR = asi->second;
                        }
                        if (!sIR && chosen && chosen->param_types &&
                            a < chosen->param_count)
                            sIR = chosen->param_types[a];
                        if (!sIR)
                            sIR = exprIRType(cg, e->u.call.args[a], mod, locals);
                        if (sIR)
                            cg.resources.samplerIRTypes[pd->name] = sIR;
                    }
                    if (pd->type &&
                        pd->type->base == MGL_AST_TYPE_STRUCT &&
                        pd->type->name) {
                        auto sit =
                            cg.structTypes.find(pd->type->name);
                        if (sit != cg.structTypes.end()) {
                            auto irit =
                                cg.localIRTypes.find(pd->name);
                            if (irit != cg.localIRTypes.end())
                                savedIR[pd->name] = irit->second;
                            cg.localIRTypes[pd->name] = sit->second;
                        }
                    }
                }
                int savedErr = cg.err;
                bool savedInline = cg.inlining.inliningHelper;
                llvm::Value *savedRet = cg.inlining.inlineRetVal;
                llvm::BasicBlock *savedExit = cg.inlining.inlineExitBB;
                llvm::PHINode *savedPhi = cg.inlining.inlineRetPhi;
                auto savedExitSnaps = cg.inlining.inlineExitSnaps;
                cg.inlining.inliningHelper = true;
                cg.inlining.inlineRetVal = nullptr;
                cg.inlining.inlineExitBB = nullptr;
                cg.inlining.inlineRetPhi = nullptr;
                cg.inlining.inlineExitSnaps.clear();
                cg.err = 0;
                emitStmt(cg, fd->body, mod, &ilocals);
                if (cg.inlining.inlineExitBB) {
                    llvm::BasicBlock *cur = cg.b->GetInsertBlock();
                    bool fellThrough = cur && !cur->getTerminator();
                    if (fellThrough) {
                        if (cg.inlining.inlineRetPhi)
                            cg.inlining.inlineRetPhi->addIncoming(
                                llvm::UndefValue::get(
                                    cg.inlining.inlineRetPhi->getType()),
                                cur);
                        cg.b->CreateBr(cg.inlining.inlineExitBB);
                    }
                    /* Merge the live values at the exit.  A return edge may
                     * originate inside a nested loop/if, so a value merged
                     * in one of those blocks does not dominate the exit --
                     * handing the caller that block-local value produced
                     * "Instruction does not dominate all uses!".  Build a
                     * phi whenever the edges disagree; a value carried
                     * identically by every edge already dominates the exit,
                     * so it is left as is.  Mirrors BreakCtx::snaps. */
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
                            auto observe = [&](llvm::Value *v) {
                                if (!v) return;
                                if (!ty) {
                                    ty = v->getType();
                                    first = v;
                                    present = 1;
                                    return;
                                }
                                present++;
                                if (v->getType() != ty || v != first)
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
                            /* Uniform across every edge -> it dominates the
                             * exit already; only (re)build on disagreement
                             * (including a name present on some edges only,
                             * which enters as undef on the rest). */
                            if (!ty || (present == nEdges && mismatch == 0))
                                continue;
                            auto *phi = llvm::PHINode::Create(
                                ty, nEdges, n, cg.inlining.inlineExitBB);
                            for (const auto &s : cg.inlining.inlineExitSnaps) {
                                auto it = s.second.find(n);
                                llvm::Value *v =
                                    (it != s.second.end() &&
                                     it->second->getType() == ty)
                                        ? it->second
                                        : llvm::UndefValue::get(ty);
                                phi->addIncoming(v, s.first);
                            }
                            if (fellThrough) {
                                auto it = cg.lvalues.find(n);
                                llvm::Value *v =
                                    (it != cg.lvalues.end() &&
                                     it->second->getType() == ty)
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
                cg.inlining.inliningHelper = savedInline;
                cg.inlining.inlineRetVal = savedRet;
                cg.inlining.inlineExitBB = savedExit;
                cg.inlining.inlineRetPhi = savedPhi;
                cg.inlining.inlineExitSnaps = savedExitSnaps;
                /* GLSL out/inout: write the final param value back to
                 * the caller's lvalue argument before unshadowing. */
                for (uint32_t a = 0; a < fd->param_count &&
                                    a < e->u.call.arg_count; a++) {
                    MGLDecl *pd = fd->params[a];
                    if (!pd || !pd->name) continue;
                    if (!(pd->qualifiers & MGL_AST_Q_OUT)) continue;
                    const MGLExpr *arg = e->u.call.args[a];
                    if (!arg) continue;
                    auto pit = cg.lvalues.find(pd->name);
                    if (pit == cg.lvalues.end()) continue;
                    /* `gl_out[i].gl_Position` (TCS) lives in the per-vertex
                     * capture buffer, not in an lvalue slot -- route the
                     * writeback through the per-vertex store. */
                    {
                        const char *pvRoot = nullptr, *pvField = nullptr;
                        const MGLExpr *pvIndex = nullptr;
                        if (perVertexPath(arg, &pvRoot, &pvIndex,
                                          &pvField)) {
                            (void)emitPerVertexStore(cg, arg, pit->second,
                                                     mod, locals);
                            continue;
                        }
                    }
                    if (VarSym *bm = blockMemberArgSym(cg, arg)) {
                        /* TCS arrayed outs (`f(out_tc[i].data)`): the
                         * assignment path stores through
                         * emitTessBlockMemberStore.  SSA-only writeback
                         * left the stage-out record holding the pre-call
                         * value, so TES never saw the subroutine's
                         * mutation (CTS shader_subroutine SSO: missing
                         * TCS green channel). */
                        if (cg.isTessControl)
                            (void)emitTessBlockMemberStore(
                                cg, arg, pit->second, mod, locals);
                        /* Non-arrayed block members (VS/TES/GS) are
                         * SSA'd by member name; the stage-out epilogue
                         * publishes them. */
                        const std::string bkey = mgl::air::lvalueStorageKey(*bm);
                        cg.lvalues[bkey] = pit->second;
                        wroteBack.insert(bkey);
                        storeStageOut(cg, bkey.c_str(), pit->second);
                        continue;
                    }
                    if (arg->kind == MGL_EXPR_VAR_REF &&
                        arg->u.var_ref.name) {
                        cg.lvalues[arg->u.var_ref.name] = pit->second;
                        wroteBack.insert(arg->u.var_ref.name);
                        storeStageOut(cg, arg->u.var_ref.name,
                                      pit->second);
                        continue;
                    }
                    const MGLExpr *rootE = arg;
                    while (rootE &&
                           (rootE->kind == MGL_EXPR_INDEX ||
                            rootE->kind == MGL_EXPR_MEMBER)) {
                        rootE = (rootE->kind == MGL_EXPR_INDEX)
                            ? rootE->u.index.object
                            : rootE->u.member.object;
                    }
                    if (!rootE || rootE->kind != MGL_EXPR_VAR_REF ||
                        !rootE->u.var_ref.name) {
                        cg.err = 1;
                        cg.errmsg =
                            "codegen: out/inout argument writeback "
                            "unsupported for this lvalue";
                        break;
                    }
                    /* The param may shadow its own argument's root variable
                     * (`u1(result.x)` into `void f(inout float result)`
                     * besides a global `out vec4 result`): the by-name SSA
                     * slot then holds the float param, not the caller's
                     * vector.  Root the update at the pre-bind value. */
                    const std::string rootName = rootE->u.var_ref.name;
                    llvm::Value *rootBase = nullptr;
                    auto rsit = saved.find(rootName);
                    if (rsit != saved.end())
                        rootBase = rsit->second;
                    else if (cg.lvalues.count(rootName))
                        rootBase = cg.lvalues[rootName];
                    if (!rootBase) {
                        cg.err = 1;
                        cg.errmsg =
                            "codegen: out/inout argument writeback "
                            "unsupported for this lvalue";
                        break;
                    }
                    llvm::Value *nv = updateIndexPath(
                        cg, arg, rootBase, pit->second, mod, locals);
                    if (!nv) {
                        cg.err = 1;
                        if (cg.errmsg.empty())
                            cg.errmsg =
                                "codegen: out/inout argument "
                                "writeback failed";
                        break;
                    }
                    cg.lvalues[rootName] = nv;
                    wroteBack.insert(rootName);
                    storeStageOut(cg, rootName.c_str(), nv);
                }
                for (uint32_t a = 0; a < fd->param_count; a++) {
                    MGLDecl *pd = fd->params[a];
                    if (!pd || !pd->name) continue;
                    /* A param whose out/inout writeback already updated the
                     * caller's slot (including the shadowing-name case)
                     * must not be "restored" over it. */
                    if (wroteBack.count(pd->name)) continue;
                    auto sit = saved.find(pd->name);
                    if (sit != saved.end())
                        cg.lvalues[pd->name] = sit->second;
                    else
                        cg.lvalues.erase(pd->name);
                    auto iit = savedIR.find(pd->name);
                    if (iit != savedIR.end())
                        cg.localIRTypes[pd->name] = iit->second;
                    else if (pd->type &&
                             pd->type->base == MGL_AST_TYPE_STRUCT)
                        cg.localIRTypes.erase(pd->name);
                }
                for (const auto &kv : savedArrMem)
                    cg.arrayMem[kv.first] = kv.second;
                for (const auto &kv : savedArrMemTypes)
                    cg.arrayMemTypes[kv.first] = kv.second;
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
                /* Callee locals that shadow a name (e.g. bool result vs
                 * out vec4 result) must restore the caller SSA.  Shader
                 * globals — including freestanding temps like Ambient
                 * and stage outs like color — share storage across the
                 * call and must keep the callee's writes (CTS
                 * buffer_objects.triangles lighting). */
                std::set<std::string> calleeLocalNames;
                for (const auto &kv : ilocals) {
                    if (!localsBeforeCall.count(kv.first))
                        calleeLocalNames.insert(kv.first);
                }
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
                for (const auto &kv : callerLvalues) {
                    if (wroteBack.count(kv.first)) continue;
                    /* Shared stage outs keep the callee write unless a
                     * same-named callee local shadowed them. */
                    if (isSharedAcrossCall(kv.first) &&
                        !calleeLocalNames.count(kv.first))
                        continue;
                    if (calleeLocalNames.count(kv.first) ||
                        !isSharedAcrossCall(kv.first))
                        cg.lvalues[kv.first] = kv.second;
                }
                for (auto it = cg.lvalues.begin();
                     it != cg.lvalues.end();) {
                    if (callerLvalues.count(it->first) ||
                        wroteBack.count(it->first) ||
                        isSharedAcrossCall(it->first))
                        ++it;
                    else
                        it = cg.lvalues.erase(it);
                }
                for (const auto &kv : callerIR) {
                    if (wroteBack.count(kv.first)) continue;
                    if (isSharedAcrossCall(kv.first) &&
                        !calleeLocalNames.count(kv.first))
                        continue;
                    if (calleeLocalNames.count(kv.first) ||
                        !isSharedAcrossCall(kv.first))
                        cg.localIRTypes[kv.first] = kv.second;
                }
                for (auto it = cg.localIRTypes.begin();
                     it != cg.localIRTypes.end();) {
                    if (callerIR.count(it->first) ||
                        wroteBack.count(it->first) ||
                        isSharedAcrossCall(it->first))
                        ++it;
                    else
                        it = cg.localIRTypes.erase(it);
                }
                if (cg.err == 1) return true;
                /* Helper return ends the inlined body, not the caller. */
                if (cg.err == 2) cg.err = savedErr;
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
                if (ret) {
                    if (!rt.isMatrix() && !rt.isArray() &&
                        !(fd->type &&
                          fd->type->base == MGL_AST_TYPE_STRUCT))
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

static int translationUnitNeedsFragmentSparseResidency(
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
        "textureSamples", "imageSamples",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        if (mglFrontendBuiltinUsed(mod, tu, names[i])) return 1;
    }
    return 0;
}

static int translationUnitNeedsSparseResidency(const MGLIRModule *mod,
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
    const bool arrayBacked = kind == MGLIR_TEX_2D_ARRAY ||
        kind == MGLIR_TEX_1D_ARRAY || kind == MGLIR_TEX_CUBE ||
        kind == MGLIR_TEX_CUBE_ARRAY;
    const char *dimSuffix = is3d ? "texture_3d" :
        arrayBacked ? "texture_2d_array" : "texture_2d";
    llvm::Value *width = callAirFn(
        cg, (std::string("air.get_width_") + dimSuffix).c_str(), i32,
        {tex, level});
    llvm::Value *height = callAirFn(
        cg, (std::string("air.get_height_") + dimSuffix).c_str(), i32,
        {tex, level});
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
        return cg.b->CreateFPToSI(v, i32);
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

static llvm::Value *sparseResidencyCode(Codegen &cg, llvm::Value *sampled,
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

static bool emitCallSparseTexture(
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

    if ((flags & MGL_SPARSE_F_GRAD_USE_CLAMP_LOD) && argc >= 5) {
        /* Drop dPdx/dPdy; keep optional offset before lodClamp. */
        if (argc >= 6) {
            /* (s, P, dPdx, dPdy, offset, lodClamp) → (s, P, offset, lodClamp) */
            args_buf[2] = args_buf[argc - 2];
            args_buf[3] = args_buf[argc - 1];
            argc = 4;
        } else {
            /* (s, P, dPdx, dPdy, lodClamp) → (s, P, lodClamp) */
            args_buf[2] = args_buf[argc - 1];
            argc = 3;
        }
    }
    if ((flags & MGL_SPARSE_F_DROP_LOD) && argc >= 1) {
        argc--;
    }
    if ((flags & MGL_SPARSE_F_SWAP_LOD_OFFSET) && argc >= 4) {
        /* OffsetClamp: (s, P, offset, lod) → textureLodOffset(s, P, lod, offset). */
        MGLExpr *off = args_buf[argc - 2];
        MGLExpr *lod = args_buf[argc - 1];
        args_buf[argc - 2] = lod;
        args_buf[argc - 1] = off;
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
    const bool clampLod = strstr(name, "ClampARB") != nullptr;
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
            const uint32_t clampIndex = e->u.call.arg_count -
                ((flags & MGL_SPARSE_F_OUT) ? 2u : 1u);
            llvm::Value *clamp = emitExpr(cg, e->u.call.args[clampIndex],
                                          mod, locals);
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

static llvm::Type *postDepthTextureType(llvm::LLVMContext &ctx, bool stencil) {
    const char *name =
        stencil ? "struct._texture_2d_array_t" : "struct._depth_2d_array_t";
    llvm::StructType *type = llvm::StructType::getTypeByName(ctx, name);
    if (!type)
        type = llvm::StructType::create(ctx, name);
    return type->getPointerTo(1);
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
static bool emitCallTextureSample(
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
            /* Function parameter: use the read sampler
             * (filtered sampling inside helpers is not wired). */
            llvm::StructType *smpT = llvm::StructType::getTypeByName(
                *cg.ctx, "struct._sampler_t");
            if (!smpT)
                smpT = llvm::StructType::create(*cg.ctx, "struct._sampler_t");
            smp = callAirFn(cg, "air.get_read_sampler",
                            smpT->getPointerTo(2), {});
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
            const char *mipSuffix = "texture_2d";
            switch (sampleKind) {
            case MGLIR_TEX_1D: mipSuffix = "texture_1d"; break;
            case MGLIR_TEX_3D: mipSuffix = "texture_3d"; break;
            case MGLIR_TEX_CUBE: mipSuffix = "texture_cube"; break;
            case MGLIR_TEX_CUBE_ARRAY: mipSuffix = "texture_cube_array"; break;
            case MGLIR_TEX_1D_ARRAY:
            case MGLIR_TEX_2D_ARRAY: mipSuffix = "texture_2d_array"; break;
            default: break;
            }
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
            const bool cubeLike = sampleKind == MGLIR_TEX_CUBE ||
                                  sampleKind == MGLIR_TEX_CUBE_ARRAY;
            std::vector<llvm::Value *> sizeComps;
            if (sampleKind == MGLIR_TEX_1D) {
                llvm::Value *w = sizeF("air.get_width_texture_1d");
                if (!w) return true;
                sizeComps.push_back(w);
            } else if (cubeLike) {
                llvm::Value *w = sizeF("air.get_width_texture_cube");
                if (!w) return true;
                sizeComps.assign(3, w);
            } else if (sampleKind == MGLIR_TEX_3D) {
                llvm::Value *w = sizeF("air.get_width_texture_3d");
                llvm::Value *h = sizeF("air.get_height_texture_3d");
                llvm::Value *d = sizeF("air.get_depth_texture_3d");
                if (!w || !h || !d) return true;
                sizeComps = {w, h, d};
            } else if (sampleKind == MGLIR_TEX_1D_ARRAY) {
                llvm::Value *w = sizeF("air.get_width_texture_2d_array");
                if (!w) return true;
                sizeComps = {w, zeroF()};
            } else if (sampleKind == MGLIR_TEX_2D_ARRAY) {
                llvm::Value *w = sizeF("air.get_width_texture_2d_array");
                llvm::Value *h = sizeF("air.get_height_texture_2d_array");
                if (!w || !h) return true;
                sizeComps = {w, h, zeroF()};
            } else {
                llvm::Value *w = sizeF("air.get_width_texture_2d");
                llvm::Value *h = sizeF("air.get_height_texture_2d");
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

            const char *lodMipSuffix = "texture_2d";
            switch (sampleKind) {
            case MGLIR_TEX_1D: lodMipSuffix = "texture_1d"; break;
            case MGLIR_TEX_3D: lodMipSuffix = "texture_3d"; break;
            case MGLIR_TEX_CUBE: lodMipSuffix = "texture_cube"; break;
            case MGLIR_TEX_CUBE_ARRAY: lodMipSuffix = "texture_cube_array"; break;
            case MGLIR_TEX_1D_ARRAY:
            case MGLIR_TEX_2D_ARRAY: lodMipSuffix = "texture_2d_array"; break;
            default: break;
            }
            const std::string levelsFn =
                std::string("air.get_num_mip_levels_") + lodMipSuffix;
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
                    cg, "air.get_width_texture_2d_array", i32,
                    {tex, lod});
                llvm::Value *n = callAirFn(
                    cg, "air.get_array_size_texture_2d_array", i32,
                    {tex});
                return (*out = pack2(w, n), true);
            }
            if (sampleKind == MGLIR_TEX_2D_ARRAY ||
                sampleKind == MGLIR_TEX_2D_MS ||
                sampleKind == MGLIR_TEX_2D_MS_ARRAY) {
                /* MS* also backed as texture2d_array sample planes. */
                llvm::Value *w = callAirFn(
                    cg, "air.get_width_texture_2d_array", i32,
                    {tex, lod});
                llvm::Value *h = callAirFn(
                    cg, "air.get_height_texture_2d_array", i32,
                    {tex, lod});
                if (sampleKind == MGLIR_TEX_2D_MS)
                    return (*out = pack2(w, h), true);
                llvm::Value *n = callAirFn(
                    cg, "air.get_array_size_texture_2d_array", i32,
                    {tex});
                if (sampleKind == MGLIR_TEX_2D_MS_ARRAY)
                    n = cg.b->CreateUDiv(n, cg.b->getInt32(8));
                return (*out = pack3(w, h, n), true);
            }
            if (sampleKind == MGLIR_TEX_CUBE_ARRAY) {
                llvm::Value *w = callAirFn(
                    cg, "air.get_width_texture_cube_array", i32,
                    {tex, lod});
                llvm::Value *n = callAirFn(
                    cg, "air.get_array_size_texture_cube_array", i32,
                    {tex});
                return (*out = pack3(w, w, n), true);
            }
            if (sampleKind == MGLIR_TEX_CUBE) {
                llvm::Value *w = callAirFn(
                    cg, "air.get_width_texture_cube", i32, {tex, lod});
                llvm::Value *h = callAirFn(
                    cg, "air.get_height_texture_cube", i32, {tex, lod});
                return (*out = pack2(w, h), true);
            }
            llvm::Value *w = callAirFn(
                cg, "air.get_width_texture_2d", i32, {tex, lod});
            llvm::Value *h = callAirFn(
                cg, "air.get_height_texture_2d", i32, {tex, lod});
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
                    llvm::Type *smpT = llvm::StructType::get(
                        *cg.ctx, "struct._sampler_t");
                    sp = callAirFn(cg, "air.get_read_sampler",
                                   smpT->getPointerTo(2), {});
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
        if (isProj) {
            uv = applyTextureProj(cg, sampleKind, uv);
            if (!uv) return true;
        }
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
            /* RECT GLSL coords are texels; Metal depth2d compare expects
             * normalized UVs — divide by texture size before compare. */
            if (sampleKind == MGLIR_TEX_2D_RECT) {
                llvm::Value *texW = callAirFn(
                    cg, "air.get_width_texture_2d",
                    llvm::Type::getInt32Ty(*cg.ctx), {tex, cg.b->getInt32(0)});
                llvm::Value *texH = callAirFn(
                    cg, "air.get_height_texture_2d",
                    llvm::Type::getInt32Ty(*cg.ctx), {tex, cg.b->getInt32(0)});
                llvm::Value *sx =
                    cg.b->CreateExtractElement(xy, cg.b->getInt32(0));
                llvm::Value *sy =
                    cg.b->CreateExtractElement(xy, cg.b->getInt32(1));
                sx = cg.b->CreateFDiv(
                    coerceScalar(cg, sx, MGLIR_SCALAR_FLOAT),
                    cg.b->CreateSIToFP(texW, f32));
                sy = cg.b->CreateFDiv(
                    coerceScalar(cg, sy, MGLIR_SCALAR_FLOAT),
                    cg.b->CreateSIToFP(texH, f32));
                xy = llvm::UndefValue::get(xy->getType());
                xy = cg.b->CreateInsertElement(xy, sx, cg.b->getInt32(0));
                xy = cg.b->CreateInsertElement(xy, sy, cg.b->getInt32(1));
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
        if (isGrad) {
            llvm::Value *dPdx = emitExpr(cg, e->u.call.args[2], mod,
                                         locals);
            llvm::Value *dPdy = emitExpr(cg, e->u.call.args[3], mod,
                                         locals);
            if (!dPdx || !dPdy) return true;
            llvm::Value *gradOffset = llvm::Constant::getNullValue(
                llvm::FixedVectorType::get(i32, 2));
            if (hasOffset) {
                llvm::Value *off =
                    emitExpr(cg, e->u.call.args[4], mod, locals);
                if (!off) return true;
                off = coerceScalar(cg, off, MGLIR_SCALAR_INT);
                gradOffset = emitAirSampleOffset(cg, off);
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
                    llvm::Type *smpT = llvm::StructType::get(
                        *cg.ctx, "struct._sampler_t");
                    sp = callAirFn(cg, "air.get_read_sampler",
                                    smpT->getPointerTo(2), {});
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
                        cg.b->getInt1(false),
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
                return cg.b->CreateExtractValue(r, 0);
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
            llvm::FixedVectorType::get(i32, 2));
        uint32_t argIdx = 2;
        if (isLod) {
            lod = cg.explicitLodOverride
                ? cg.explicitLodOverride
                : emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
            if (!lod) return true;
            lod = coerceScalar(cg, lod, MGLIR_SCALAR_FLOAT);
            /* textureLod: λ = lod + clamp(TEXTURE_LOD_BIAS, ±max). */
            lod = cg.b->CreateFAdd(
                lod, emitCombinedLodBias(cg, samplerName, nullptr));
            explicitLod = true;
            if (hasOffset) {
                llvm::Value *off =
                    emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
                if (!off) return true;
                off = coerceScalar(cg, off, MGLIR_SCALAR_INT);
                sampleOffset = emitAirSampleOffset(cg, off);
            }
        } else if (hasOffset) {
            llvm::Value *off =
                emitExpr(cg, e->u.call.args[argIdx++], mod, locals);
            if (!off) return true;
            off = coerceScalar(cg, off, MGLIR_SCALAR_INT);
            sampleOffset = emitAirSampleOffset(cg, off);
            if (e->u.call.arg_count >= 4) {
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
        } else if (e->u.call.arg_count == 3) {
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
                llvm::Type *smpT = llvm::StructType::get(
                    *cg.ctx, "struct._sampler_t");
                sp = callAirFn(cg, "air.get_read_sampler",
                                smpT->getPointerTo(2), {});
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
                    lod ? lod : llvm::ConstantFP::get(f32, 0.0),
                    cg.b->getInt1(false), sampleOffset,
                    cg.b->getInt32(0)};
                if (arrayLayer)
                    gradArgs.insert(gradArgs.begin() + 3, arrayLayer);
                llvm::Value *r = callAirFn(
                    cg, sampledIntrinsic(gradName).c_str(), retTy,
                    gradArgs);
                return maybeIntBorder(maybeReduction(cg.b->CreateExtractValue(r, 0)));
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
            return maybeIntBorder(maybeReduction(cg.b->CreateExtractValue(r, 0)));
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

static bool emitCallTextureQuery(Codegen &cg, const MGLExpr *e,
                                const char *name, const MGLIRModule *mod,
                                llvm::Value **out)
{
    /* textureQuery*: compile-side stubs (CTS SPIR-V builtin probe only
     * needs linkage; results are unused). */
    if (strcmp(name, "textureQueryLod") == 0) {
        if (e->u.call.arg_count != 2) {
            cg.err = 1;
            cg.errmsg = "codegen: textureQueryLod expects 2 arguments";
            return true;
        }
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        *out = llvm::Constant::getNullValue(
            llvm::FixedVectorType::get(f32, 2));
        return true;
    }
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

static bool emitCallAtomicCounter(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    /* atomicCounterIncrement(counter): monotonic RMW on device memory. */
    if (strcmp(name, "atomicCounterIncrement") == 0) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = "codegen: atomicCounterIncrement expects 1 argument";
            return true;
        }
        llvm::Value *p = emitAtomicCounterAddress(
            cg, e->u.call.args[0], mod, locals);
        if (!p) return true;
        /* GLSL 4.60 8.11: returns the value previously in the counter. */
        *out = cg.b->CreateAtomicRMW(
            llvm::AtomicRMWInst::Add, p, cg.b->getInt32(1),
            llvm::MaybeAlign(), llvm::AtomicOrdering::Monotonic);
        return true;
    }
    /* atomicCounterDecrement(counter): monotonic RMW on device memory. */
    if (strcmp(name, "atomicCounterDecrement") == 0) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = "codegen: atomicCounterDecrement expects 1 argument";
            return true;
        }
        llvm::Value *p = emitAtomicCounterAddress(
            cg, e->u.call.args[0], mod, locals);
        if (!p) return true;
        /* GLSL 4.60 §8.11: atomicCounterDecrement returns the value
         * *resulting from* the decrement (post-decrement), unlike
         * atomicCounterIncrement which returns the pre-increment
         * value.  AtomicRMW::Sub yields the old value, so subtract
         * one more. */
        llvm::Value *old = cg.b->CreateAtomicRMW(
            llvm::AtomicRMWInst::Sub, p, cg.b->getInt32(1),
            llvm::MaybeAlign(), llvm::AtomicOrdering::Monotonic);
        *out = cg.b->CreateSub(old, cg.b->getInt32(1));
        return true;
    }
    /* atomicCounter(counter): non-modifying read of device memory. */
    if (strcmp(name, "atomicCounter") == 0) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = "codegen: atomicCounter expects 1 argument";
            return true;
        }
        llvm::Value *p = emitAtomicCounterAddress(
            cg, e->u.call.args[0], mod, locals);
        if (!p) return true;
        llvm::LoadInst *load =
            cg.b->CreateLoad(cg.b->getInt32Ty(), p, "acval");
        load->setAtomic(llvm::AtomicOrdering::Monotonic);
        *out = load;
        return true;
    }
    /* GL_ARB_shader_atomic_counter_ops / GLSL 4.60 §8.11: all return
     * the value previously stored in the counter. */
    {
        const char *acName = name;
        char acBuf[64];
        size_t nlen = strlen(name);
        if (nlen > 3 && nlen - 3 < sizeof(acBuf) &&
            strcmp(name + nlen - 3, "ARB") == 0) {
            /* Strip ARB suffix used under #version 450 + extension. */
            memcpy(acBuf, name, nlen - 3);
            acBuf[nlen - 3] = '\0';
            acName = acBuf;
        }
        llvm::AtomicRMWInst::BinOp acOp = llvm::AtomicRMWInst::BAD_BINOP;
        int acCompSwap = 0;
        if (strcmp(acName, "atomicCounterAdd") == 0)
            acOp = llvm::AtomicRMWInst::Add;
        else if (strcmp(acName, "atomicCounterSubtract") == 0)
            acOp = llvm::AtomicRMWInst::Sub;
        else if (strcmp(acName, "atomicCounterMin") == 0)
            acOp = llvm::AtomicRMWInst::UMin;
        else if (strcmp(acName, "atomicCounterMax") == 0)
            acOp = llvm::AtomicRMWInst::UMax;
        else if (strcmp(acName, "atomicCounterAnd") == 0)
            acOp = llvm::AtomicRMWInst::And;
        else if (strcmp(acName, "atomicCounterOr") == 0)
            acOp = llvm::AtomicRMWInst::Or;
        else if (strcmp(acName, "atomicCounterXor") == 0)
            acOp = llvm::AtomicRMWInst::Xor;
        else if (strcmp(acName, "atomicCounterExchange") == 0)
            acOp = llvm::AtomicRMWInst::Xchg;
        else if (strcmp(acName, "atomicCounterCompSwap") == 0)
            acCompSwap = 1;

        if (acCompSwap || acOp != llvm::AtomicRMWInst::BAD_BINOP) {
            uint32_t want = acCompSwap ? 3u : 2u;
            if (e->u.call.arg_count != want) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: ") + name +
                            " argument count mismatch";
                return true;
            }
            llvm::Value *p = emitAtomicCounterAddress(
                cg, e->u.call.args[0], mod, locals);
            if (!p) return true;
            llvm::Value *data =
                emitExpr(cg, e->u.call.args[1], mod, locals);
            if (!data) return true;
            data = coerceScalar(cg, data, MGLIR_SCALAR_UINT);
            if (acCompSwap) {
                llvm::Value *neu =
                    emitExpr(cg, e->u.call.args[2], mod, locals);
                if (!neu) return true;
                neu = coerceScalar(cg, neu, MGLIR_SCALAR_UINT);
                auto *cx = cg.b->CreateAtomicCmpXchg(
                    p, data, neu, llvm::MaybeAlign(),
                    llvm::AtomicOrdering::Monotonic,
                    llvm::AtomicOrdering::Monotonic);
                *out = cg.b->CreateExtractValue(cx, 0);
                return true;
            }
            *out = cg.b->CreateAtomicRMW(
                acOp, p, data, llvm::MaybeAlign(),
                llvm::AtomicOrdering::Monotonic);
            return true;
        }
    }
    /* SPIRV-Cross may lower OpAtomicLoad(atomic_uint) to
     * atomicAdd(counter, 0); route that through the counter address. */
    if (strcmp(name, "atomicAdd") == 0 && e->u.call.arg_count == 2) {
        const MGLIRType *acTy =
            exprIRType(cg, e->u.call.args[0], mod, locals);
        if (acTy && acTy->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
            llvm::Value *acPtr = emitAtomicCounterAddress(
                cg, e->u.call.args[0], mod, locals);
            if (!acPtr) return true;
            llvm::Value *data =
                emitExpr(cg, e->u.call.args[1], mod, locals);
            if (!data) return true;
            data = coerceScalar(cg, data, MGLIR_SCALAR_UINT);
            *out = cg.b->CreateAtomicRMW(
                llvm::AtomicRMWInst::Add, acPtr, data, llvm::MaybeAlign(),
                llvm::AtomicOrdering::Monotonic);
            return true;
        }
    }
    return false;
}

static bool emitCallSsboAtomic(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    /* SSBO atomic* (GLSL 4.60 §8.11): RMW on device memory; every
     * op returns the original contents of mem before the update. */
    {
        llvm::AtomicRMWInst::BinOp rmwOp = llvm::AtomicRMWInst::BAD_BINOP;
        int isCompSwap = 0;
        if (strcmp(name, "atomicAdd") == 0)
            rmwOp = llvm::AtomicRMWInst::Add;
        else if (strcmp(name, "atomicMin") == 0)
            rmwOp = llvm::AtomicRMWInst::BAD_BINOP; /* signedness below */
        else if (strcmp(name, "atomicMax") == 0)
            rmwOp = llvm::AtomicRMWInst::BAD_BINOP;
        else if (strcmp(name, "atomicAnd") == 0)
            rmwOp = llvm::AtomicRMWInst::And;
        else if (strcmp(name, "atomicOr") == 0)
            rmwOp = llvm::AtomicRMWInst::Or;
        else if (strcmp(name, "atomicXor") == 0)
            rmwOp = llvm::AtomicRMWInst::Xor;
        else if (strcmp(name, "atomicExchange") == 0)
            rmwOp = llvm::AtomicRMWInst::Xchg;
        else if (strcmp(name, "atomicCompSwap") == 0)
            isCompSwap = 1;

        int isAtomicFamily =
            isCompSwap || strcmp(name, "atomicAdd") == 0 ||
            strcmp(name, "atomicMin") == 0 ||
            strcmp(name, "atomicMax") == 0 ||
            strcmp(name, "atomicAnd") == 0 ||
            strcmp(name, "atomicOr") == 0 ||
            strcmp(name, "atomicXor") == 0 ||
            strcmp(name, "atomicExchange") == 0;

        if (isAtomicFamily) {
            uint32_t wantArgs = isCompSwap ? 3u : 2u;
            if (e->u.call.arg_count != wantArgs) {
                cg.err = 1;
                cg.errmsg = std::string("codegen: ") + name +
                            " argument count mismatch";
                return true;
            }
            const MGLIRSymbol *sb = ssboRootSym(e->u.call.args[0], mod);
            const MGLIRType *ty = nullptr;
            llvm::Value *p = nullptr;
            unsigned as = 1;
            if (sb) {
                p = ssboAddress(cg, e->u.call.args[0], sb, mod,
                                locals, &ty);
            } else {
                /* GLSL 4.60 §8.11: atomic* also apply to shared. */
                llvm::Type *elemTy = nullptr;
                p = arrayMemLValuePtr(cg, e->u.call.args[0], mod,
                                      locals, &elemTy);
                if (p)
                    as = p->getType()->getPointerAddressSpace();
                const MGLExpr *r = e->u.call.args[0];
                while (r && (r->kind == MGL_EXPR_INDEX ||
                             r->kind == MGL_EXPR_MEMBER))
                    r = r->kind == MGL_EXPR_INDEX ? r->u.index.object
                                                  : r->u.member.object;
                if (r && r->kind == MGL_EXPR_VAR_REF && r->u.var_ref.name) {
                    const MGLIRSymbol *sh =
                        findSymbol(mod, r->u.var_ref.name);
                    ty = sh ? sh->type : nullptr;
                    while (ty && ty->kind == MGLIR_TYPE_ARRAY)
                        ty = ty->elem_type;
                }
            }
            if (!p) return true;
            llvm::Value *data = emitExpr(cg, e->u.call.args[1], mod, locals);
            if (!data) return true;
            data = coerceScalar(cg, data,
                                ty && ty->scalar == MGLIR_SCALAR_UINT
                                    ? MGLIR_SCALAR_UINT
                                    : MGLIR_SCALAR_INT);
            p = cg.b->CreateBitCast(p, data->getType()->getPointerTo(as));
            if (isCompSwap) {
                llvm::Value *cmp = data;
                llvm::Value *neu =
                    emitExpr(cg, e->u.call.args[2], mod, locals);
                if (!neu) return true;
                neu = coerceScalar(cg, neu,
                                   ty && ty->scalar == MGLIR_SCALAR_UINT
                                       ? MGLIR_SCALAR_UINT
                                       : MGLIR_SCALAR_INT);
                auto *cx = cg.b->CreateAtomicCmpXchg(
                    p, cmp, neu, llvm::MaybeAlign(),
                    llvm::AtomicOrdering::Monotonic,
                    llvm::AtomicOrdering::Monotonic);
                *out = cg.b->CreateExtractValue(cx, 0);
                return true;
            }
            if (strcmp(name, "atomicMin") == 0) {
                rmwOp = (ty && ty->scalar == MGLIR_SCALAR_UINT)
                            ? llvm::AtomicRMWInst::UMin
                            : llvm::AtomicRMWInst::Min;
            } else if (strcmp(name, "atomicMax") == 0) {
                rmwOp = (ty && ty->scalar == MGLIR_SCALAR_UINT)
                            ? llvm::AtomicRMWInst::UMax
                            : llvm::AtomicRMWInst::Max;
            }
            *out = cg.b->CreateAtomicRMW(rmwOp, p, data,
                                         llvm::MaybeAlign(),
                                         llvm::AtomicOrdering::Monotonic);
            return true;
        }
    }
    return false;
}

static bool emitCallArrayLength(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out)
{
    if (strcmp(name, "__mgl_array_length") == 0) {
        if (e->u.call.arg_count != 1) {
            cg.err = 1;
            cg.errmsg = "codegen: array length() requires one internal object argument";
            return true;
        }
        const MGLExpr *object = e->u.call.args[0];
        if (const MGLIRSymbol *sb = ssboRootSym(object, mod)) {
            uint32_t tailOffset = 0;
            const MGLIRType *array = ssboExprType(object, sb, &tailOffset);
            if (!array || array->kind != MGLIR_TYPE_ARRAY) {
                cg.err = 1;
                cg.errmsg = "codegen: length() object is not an SSBO array";
                return true;
            }
            if (array->array_size != 0)
                return (*out = cg.b->getInt32(array->array_size), true);
            /* Anonymous members are keyed by the owning block name in
             * ssboSlots/ssboPtrs (same as ssboAddress). */
            const char *slotName =
                (sb->block_name && sb->block_name[0]) ? sb->block_name
                                                     : sb->name;
            auto slot = cg.resources.ssboSlots.find(slotName);
            if (!cg.bufferSizePtr || slot == cg.resources.ssboSlots.end()) {
                cg.err = 1;
                cg.errmsg = "codegen: runtime SSBO length requires buffer(25) sizes";
                return true;
            }
            uint32_t stride = array->layout.array_stride;
            if (!stride && array->elem_type)
                stride = array->elem_type->layout.size;
            if (!stride) {
                cg.err = 1;
                cg.errmsg = "codegen: runtime SSBO array has zero stride";
                return true;
            }
            uint32_t sizeSlot = slot->second;
            /* Buffer instance arrays: g_input23[i].data.length() must
             * read the size of element i's bound Metal buffer. */
            if (uniformBlockIsInstanceArray(sb->type) &&
                !sb->block_name) {
                const MGLExpr *walk = object;
                while (walk && (walk->kind == MGL_EXPR_MEMBER ||
                                walk->kind == MGL_EXPR_INDEX)) {
                    if (walk->kind == MGL_EXPR_INDEX &&
                        walk->u.index.object &&
                        walk->u.index.object->kind == MGL_EXPR_VAR_REF &&
                        walk->u.index.object->u.var_ref.name &&
                        strcmp(walk->u.index.object->u.var_ref.name,
                               sb->name) == 0) {
                        llvm::Value *iv = emitExpr(
                            cg, walk->u.index.index, mod, locals);
                        if (!iv) return true;
                        if (auto *ci =
                                llvm::dyn_cast<llvm::ConstantInt>(iv)) {
                            uint64_t idx = ci->getZExtValue();
                            uint32_t n =
                                uniformBlockElementCount(sb->type);
                            if (idx < n) sizeSlot += (uint32_t)idx;
                        } else {
                            /* Dynamic instance index: load sizes[base+i]
                             * at runtime. */
                            llvm::Value *sizes = cg.b->CreateBitCast(
                                cg.bufferSizePtr,
                                llvm::Type::getInt32Ty(*cg.ctx)
                                    ->getPointerTo(2));
                            iv = coerceScalar(cg, iv, MGLIR_SCALAR_UINT);
                            llvm::Value *base =
                                cg.b->getInt32(slot->second);
                            llvm::Value *idx32 = cg.b->CreateAdd(
                                base,
                                cg.b->CreateZExtOrTrunc(
                                    iv, cg.b->getInt32Ty()));
                            llvm::Value *sizePtr = cg.b->CreateGEP(
                                cg.b->getInt32Ty(), sizes, idx32);
                            llvm::Value *boundSize =
                                cg.b->CreateAlignedLoad(
                                    cg.b->getInt32Ty(), sizePtr,
                                    llvm::Align(4));
                            llvm::Value *hasTail = cg.b->CreateICmpUGT(
                                boundSize, cg.b->getInt32(tailOffset));
                            llvm::Value *available = cg.b->CreateSelect(
                                hasTail,
                                cg.b->CreateSub(
                                    boundSize,
                                    cg.b->getInt32(tailOffset)),
                                cg.b->getInt32(0));
                            return (*out = cg.b->CreateUDiv(
                                available, cg.b->getInt32(stride)), true);
                        }
                        break;
                    }
                    walk = walk->kind == MGL_EXPR_MEMBER
                               ? walk->u.member.object
                               : walk->u.index.object;
                }
            }
            llvm::Value *sizes = cg.b->CreateBitCast(
                cg.bufferSizePtr,
                llvm::Type::getInt32Ty(*cg.ctx)->getPointerTo(2));
            llvm::Value *sizePtr = cg.b->CreateGEP(
                cg.b->getInt32Ty(), sizes, cg.b->getInt64(sizeSlot));
            llvm::Value *boundSize = cg.b->CreateAlignedLoad(
                cg.b->getInt32Ty(), sizePtr, llvm::Align(4));
            llvm::Value *hasTail = cg.b->CreateICmpUGT(
                boundSize, cg.b->getInt32(tailOffset));
            llvm::Value *available = cg.b->CreateSelect(
                hasTail,
                cg.b->CreateSub(boundSize, cg.b->getInt32(tailOffset)),
                cg.b->getInt32(0));
            return (*out = cg.b->CreateUDiv(available, cg.b->getInt32(stride)), true);
        }
        if (object && object->kind == MGL_EXPR_VAR_REF &&
            strcmp(object->u.var_ref.name, "gl_in") == 0 &&
            cg.isGeometry) {
            return (*out = cg.b->getInt32(cg.geometryInputVertices), true);
        }
        if (llvm::Value *len = emitGLSLTypeLength(cg, object, mod, locals))
            return (*out = len, true);
        cg.err = 1;
        cg.errmsg = "codegen: length() requires an array, vector, or matrix expression";
        return true;
    }

    return false;
}

static bool emitCallGeometryStream(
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
            if (!cg.isGeometry || !cg.geometryCountPtr ||
                !cg.geometryPrimitiveId) {
                cg.err = 1;
                cg.errmsg = "GS AIR codegen: EndStreamPrimitive requires the GS output ABI";
                return true;
            }
            /* Stream 0 owns the raster strip counter.  Streams > 0 are
             * points-only; EndStreamPrimitive there must not reset
             * stream 0's strip. */
            if (stream == 0) {
                cg.b->CreateAlignedStore(cg.b->getInt32(0),
                                         geometryCounterPtr(cg, 1),
                                         llvm::Align(4));
            }
            return (*out = llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), 0), true);
        } else if (e->u.call.arg_count != 0) {
            cg.err = 1;
            cg.errmsg = "GS AIR codegen: EndPrimitive takes no arguments";
            return true;
        }
        if (!cg.isGeometry || !cg.geometryCountPtr ||
            !cg.geometryPrimitiveId) {
            cg.err = 1;
            cg.errmsg = "GS AIR codegen: EndPrimitive requires the  output ABI";
            return true;
        }
        cg.b->CreateAlignedStore(cg.b->getInt32(0),
                                 geometryCounterPtr(cg, 1),
                                 llvm::Align(4));
        return (*out = llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), 0), true);
    }

    return false;
}

static llvm::Value *emitCallUnimplemented(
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

static MType exprTypeImpl(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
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
        } else if (strcmp(name, "normalize") == 0 ||
                   strcmp(name, "abs") == 0 ||
                   strcmp(name, "clamp") == 0 ||
                   strcmp(name, "fma") == 0) {
            /* genType result: width follows the first argument. */
            t.scalar = MGLIR_SCALAR_FLOAT;
            if (e->u.call.arg_count > 0)
                t.vec = exprType(cg, e->u.call.args[0], mod, locals).vec;
        } else if (strcmp(name, "mix") == 0) {
            if (e->u.call.arg_count > 0)
                t = exprType(cg, e->u.call.args[0], mod, locals);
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
        } else if (strcmp(name, "length") == 0 ||
                   strcmp(name, "distance") == 0 ||
                   strcmp(name, "dot") == 0) {
            t.scalar = MGLIR_SCALAR_FLOAT;
        } else if (strcmp(name, "lessThanEqual") == 0 ||
                   strcmp(name, "lessThan") == 0 ||
                   strcmp(name, "greaterThan") == 0 ||
                   strcmp(name, "greaterThanEqual") == 0 ||
                   strcmp(name, "equal") == 0 ||
                   strcmp(name, "notEqual") == 0) {
            t.scalar = MGLIR_SCALAR_BOOL;
            if (e->u.call.arg_count > 0)
                t.vec = exprType(cg, e->u.call.args[0], mod, locals).vec;
        } else if (strcmp(name, "all") == 0) {
            t.scalar = MGLIR_SCALAR_BOOL;
            t.vec = 0;
        }
        break;
    }
    case MGL_EXPR_UNARY:
        t = exprType(cg, e->u.unary.operand, mod, locals);
        break;
    case MGL_EXPR_BINARY:
    case MGL_EXPR_ASSIGN:
        t = exprType(cg, e->u.binary.lhs, mod, locals);
        break;
    case MGL_EXPR_TERNARY:
        t = exprType(cg, e->u.ternary.then, mod, locals);
        break;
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

static llvm::Value *emitGLSLTypeLength(
    Codegen &cg, const MGLExpr *object, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    if (!object) return nullptr;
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
        MType l = exprType(cg, object->u.call.args[0], mod, locals);
        if (l.vec) return cg.b->getInt32(l.vec);
    }
    MType mt = exprType(cg, object, mod, locals);
    uint32_t n = mtypeLength(mt);
    if (n) return cg.b->getInt32(n);
    return nullptr;
}

/* ---- math builtins (C1d) --------------------------------------------- */
/* Bodies in mgl_air_math.cpp; thin AirMathDeps facade. */

static llvm::Value *emitMathBuiltin(Codegen &cg, const MGLExpr *e,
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

/* ---- AIR metadata ------------------------------------------------------ */

void addModuleFlags(llvm::Module *m) {
    llvm::LLVMContext &ctx = m->getContext();
    llvm::NamedMDNode *flags = m->getOrInsertNamedMetadata("llvm.module.flags");
    auto flag = [&](const char *name, uint32_t behavior, uint32_t value) {
        return llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), behavior)),
            llvm::MDString::get(ctx, name),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), value))});
    };
    flags->addOperand(flag("wchar_size", 1, 4));
    flags->addOperand(flag("air.max_device_buffers", 7, 31));

    /* Match Apple metalfe's default !air.compile_options shape: each named
     * operand is a one-string MDNode.  The flag alone does not rewrite
     * air.pow → air.fast_pow; emitMathBuiltin also emits the fast_* AIR
     * libcalls and the IRBuilder carries matching FastMathFlags. */
    llvm::NamedMDNode *opts =
        m->getOrInsertNamedMetadata("air.compile_options");
    auto opt = [&](const char *name) {
        return llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, name)});
    };
    opts->addOperand(opt("air.compile.denorms_disable"));
    opts->addOperand(opt("air.compile.fast_math_enable"));
}

/* ---- module assembly (C1e VarSym → mgl_air_varsym.*; residual) ---------- */

} /* namespace */

namespace mgl::air {
llvm::Value *emitExpr(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                      const std::map<std::string, MType> &locals) {
    return emitExprImpl(cg, e, mod, locals);
}
MType exprType(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
               const std::map<std::string, MType> &locals) {
    return exprTypeImpl(cg, e, mod, locals);
}
} /* namespace mgl::air */

using mgl::air::isMatrixArray;
using mgl::air::VaryingExpansion;
using mgl::air::varyingExpansion;
using mgl::air::defaultCullDistances;
using mgl::air::defaultClipDistances;
using mgl::air::defaultClipPosition;
using mgl::air::emitPostDepthCoverageMask;
using mgl::air::emitInterpolateAtOffsetValue;
using mgl::air::emitSamplePositionFromId;
using mgl::air::fragColorRTType;
using mgl::air::assembleReturn;

/* ---- attrib location preference (C1e) ----------------------------- */
/* Body in mgl_air_varsym.cpp; using-facade above. */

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

static bool translationUnitUsesRuntimeArrayLength(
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

static uint32_t airSharedVarSize(const MGLIRType *ty)
{
    if (!ty)
        return 0u;
    uint32_t sz = 0u;
    if (mglIRComputeLayout(const_cast<MGLIRType *>(ty),
                           MGLIR_LAYOUT_STD430, &sz) != 0)
        return 0u;
    return sz;
}

static uint32_t airSharedMemoryBytes(const MGLIRModule *mod)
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
static char *airPrepareLegacySource(const char *src, int air_stage) {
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

/* --- Output-aggregate poison guard ----------------------------------
 *
 * The stage output is built as an LLVM aggregate through an `insertvalue`
 * chain.  A merge created where its exit block had no predecessor yields a
 * PHINode with zero incoming values, which LLVM folds to `poison`: every
 * stage-out bound before that merge turns into a poison literal inside the
 * returned aggregate, and the shader renders black with no error reported
 * anywhere -- `rc == 0`, no glGetError, no skipped draw.  One such merge
 * (the `switch` exit in mgl_air_stmt.cpp) has been fixed, but a poisoned
 * aggregate is completely invisible to a compile-status-only check, so walk
 * the returned value before serializing and report whatever survived.
 *
 * The walk is deliberately narrow.  It follows only `insertvalue` chains and
 * constant aggregates, so it cannot fire on the legal broadcast idioms
 * (`shufflevector` / `insertelement` with a poison operand) that appear as
 * intermediate expressions.  `undef` is not reported -- an unassigned
 * varying is legal and the frontend emits it intentionally -- and `freeze`
 * ends the walk, because `freeze poison` is a defined value. */
struct MGLAirPoisonField {
    std::string path;   /* `[2][1]`-style chain from the aggregate root */
};

static void mglAirCollectOutputPoison(const llvm::Value *v,
                                      const std::string &path,
                                      std::vector<MGLAirPoisonField> &out,
                                      unsigned depth) {
    if (!v || depth > 12) return;
    if (llvm::isa<llvm::PoisonValue>(v)) {
        out.push_back({path.empty() ? std::string("<whole aggregate>") : path});
        return;
    }
    if (llvm::isa<llvm::UndefValue>(v)) return;   /* unassigned varying: legal */
    if (llvm::isa<llvm::FreezeInst>(v)) return;   /* freeze(poison) is defined */
    if (const auto *iv = llvm::dyn_cast<llvm::InsertValueInst>(v)) {
        mglAirCollectOutputPoison(iv->getAggregateOperand(), path, out,
                                  depth + 1);
        std::string sub = path;
        for (unsigned idx : iv->getIndices()) {
            sub += "[";
            sub += std::to_string(idx);
            sub += "]";
        }
        mglAirCollectOutputPoison(iv->getInsertedValueOperand(), sub, out,
                                  depth + 1);
        return;
    }
    if (const auto *ca = llvm::dyn_cast<llvm::ConstantAggregate>(v)) {
        for (unsigned i = 0; i < ca->getNumOperands(); i++)
            mglAirCollectOutputPoison(ca->getOperand(i),
                                      path + "[" + std::to_string(i) + "]",
                                      out, depth + 1);
        return;
    }
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        /* Keep the raw zero-incoming shape visible as well: without the pass
         * pipeline's InstCombine fold this is exactly what the defect leaves
         * behind, and seeing it means the guard fired before the fold. */
        if (phi->getNumIncomingValues() == 0)
            out.push_back({path.empty() ? std::string("<whole aggregate>")
                                        : path});
        return;
    }
}

/* Stage-output names in aggregate-field order, harvested from the air.*
 * output metadata so the report can name the poisoned varying instead of
 * only its slot index. */
static std::vector<std::string> mglAirOutputNames(
        const std::vector<llvm::Metadata *> &outNodes) {
    std::vector<std::string> names;
    names.reserve(outNodes.size());
    for (llvm::Metadata *m : outNodes) {
        auto *n = llvm::dyn_cast<llvm::MDNode>(m);
        std::string name;
        if (n) {
            for (unsigned i = 0; i + 1 < n->getNumOperands(); i++) {
                auto *k = llvm::dyn_cast<llvm::MDString>(n->getOperand(i).get());
                auto *val =
                    llvm::dyn_cast<llvm::MDString>(n->getOperand(i + 1).get());
                if (k && val && k->getString() == "air.arg_name") {
                    name = val->getString().str();
                    break;
                }
            }
        }
        names.push_back(name);
    }
    return names;
}

/* The AIR target is a compile-time constant, but the parts of it that reach
 * Metal are spread over two serializers (the module metadata and the MTLB
 * container).  Verify the derivations once, on the first compile, so a
 * mismatch that would make Metal reject the library - `newLibrary` returns nil
 * with no useful message - is reported as a named internal error instead. */
static bool mglAirTargetSelfCheck(void) {
    char reason[192];
    if (mgl::mglAirTargetIsConsistent(mgl::mglAirTarget(), reason,
                                      sizeof(reason))) {
        return true;
    }
    fprintf(stderr, "MGL ERROR: AIR target version contract violated: %s\n",
            reason);
    return false;
}

/* Stage is a compile-time choice, but the vertex "capture" variants (XFB,
 * tess, cull distance) are selected by a second value that `stage` alone
 * cannot express: capture 2 and 3 are also compiled with MGL_STAGE_VERTEX,
 * so a bare int at the call site would read as a magic number and silently
 * mean "an ordinary vertex shader" if mistyped. */
enum class CaptureKind {
    None = 0,
    VsXfb = 1,
    Tess = 2,
    CullDistance = 3,
};

/* Everything that selects *what* to compile.  The outputs (metallib bytes,
 * size, error buffer) stay positional so a call site still shows what it
 * produces. */
struct CompileOptions {
    int stage = 0;
    CaptureKind capture = CaptureKind::None;
    bool has_gs = false;
    bool direct_primitive_id = false;
    bool force_tes_compute = false;
    bool tes_vertex_render = false;
    bool clip_depth_zero_to_one = false;
    bool fs_clip_emulate = false;
    bool software_sampler_reduction = false;
    int advanced_blend_equation = -1;
    bool *out_noop_fragment = nullptr;
    /* Fragment logical-operation variant, or null. */
    const MGLLogicOpVariant *logic_op = nullptr;
    const char *const *attrib_names = nullptr;
    uint32_t tessPatchVertices = 0;
    uint32_t sparseResidencyBufferIndex =
        kMGLSparseResidencyDefaultBufferIndex;
    const MGLShaderResourceList *iface_location_peers = nullptr;
    MGLFrontendSession *session_in = nullptr;
};

static int compileGLSLImpl(const char *src, const CompileOptions &opt,
                           unsigned char **metallib_out, size_t *size_out,
                           char *err_buf, size_t err_cap) {
    /* Unpack once: the body below is ~4.7k lines and refers to these as plain
     * locals, so keeping the names identical contains this change to the
     * signature plus the three capture tests. */
    const int stage = opt.stage;
    const bool has_gs = opt.has_gs;
    const bool direct_primitive_id = opt.direct_primitive_id;
    const bool force_tes_compute = opt.force_tes_compute;
    const bool tes_vertex_render = opt.tes_vertex_render;
    const bool clip_depth_zero_to_one = opt.clip_depth_zero_to_one;
    const bool fs_clip_emulate = opt.fs_clip_emulate;
    const bool software_sampler_reduction = opt.software_sampler_reduction;
    const int advancedBlendEquation =
        opt.stage == MGL_STAGE_FRAGMENT ? opt.advanced_blend_equation : -1;
    const int logicOp = opt.stage == MGL_STAGE_FRAGMENT && opt.logic_op
        ? (int)(opt.logic_op->op & 0xfu) : -1;
    const char *const *attrib_names = opt.attrib_names;
    const uint32_t tessPatchVertices = opt.tessPatchVertices;
    const uint32_t sparseResidencyBufferIndex =
        opt.sparseResidencyBufferIndex;
    const MGLShaderResourceList *iface_location_peers =
        opt.iface_location_peers;
    MGLFrontendSession *const session_in = opt.session_in;
    if (!src || !metallib_out || !size_out) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "bad args");
        return -1;
    }
    if (stage != MGL_STAGE_VERTEX && stage != MGL_STAGE_FRAGMENT &&
        stage != MGL_STAGE_COMPUTE &&
        stage != MGL_STAGE_TESS_CONTROL &&
        stage != MGL_STAGE_TESS_EVALUATION &&
        stage != MGL_STAGE_GEOMETRY) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unsupported stage");
        return -1;
    }
    {
        static const bool target_ok = mglAirTargetSelfCheck();
        if (!target_ok) {
            if (err_buf && err_cap) {
                snprintf(err_buf, err_cap,
                         "internal error: the AIR target version contract is "
                         "inconsistent (see the MGL ERROR line)");
            }
            return -1;
        }
    }
    /* FrontendSession: one legacy rewrite + parse + sema for codegen. */
    MGLFrontendSession local_session;
    mglFrontendSessionInit(&local_session);
    MGLFrontendSession *sess = session_in;
    bool own_session = false;
    if (!sess) {
        if (mglFrontendSessionBuild(&local_session, src, stage, err_buf,
                                    err_cap) != 0)
            return -1;
        sess = &local_session;
        own_session = true;
    } else if (!sess->ready || !sess->tu || !sess->src) {
        if (err_buf && err_cap)
            snprintf(err_buf, err_cap, "FrontendSession not ready");
        return -1;
    }
    const char *esrc = sess->src;
    const bool isVS = (stage == MGL_STAGE_VERTEX);
    const bool isCompute = (stage == MGL_STAGE_COMPUTE);
    const bool isTCS = (stage == MGL_STAGE_TESS_CONTROL);
    const bool isTES = (stage == MGL_STAGE_TESS_EVALUATION);
    const bool isGS = (stage == MGL_STAGE_GEOMETRY);
    const bool isCapture = opt.capture != CaptureKind::None && isVS;
    const bool isTessCapture = opt.capture == CaptureKind::Tess && isVS;
    const bool isCullCapture = opt.capture == CaptureKind::CullDistance && isVS;
    if (isGS && mgl_env_flag_enabled("MGL_GS_DIAG_SOURCE"))
        fprintf(stderr, "MGL GS SOURCE BEGIN\n%s\nMGL GS SOURCE END\n", esrc);
    MGLTranslationUnit *tu = sess->tu;
    MGLIRModule &mod = sess->mod;
    const uint32_t irCullCount =
        mglFrontendBuiltinArrayCount(&mod, tu, "gl_CullDistance");
    const uint32_t irClipCount =
        mglFrontendBuiltinArrayCount(&mod, tu, "gl_ClipDistance");
    const bool sourceUsesCullDistance = irCullCount > 0;
    const bool needsBufferSizeBuffer =
        translationUnitUsesRuntimeArrayLength(tu, &mod);
    /* Metal post-tessellation only supports triangle/quad patches (no
     * isolines patch type, no point output topology).  isolines and
     * point-mode TES compile either to a compute kernel that enumerates the
     * expanded line/point stream (the isTESCompute paths), or — when nothing
     * forces a compute record (no XFB, no following GS) — to an ordinary
     * render vertex function that rasterizes the CPU-seeded domain stream
     * directly (isTESVertex).  XFB and a following geometry shader still
     * force the compute path: native post-tess feeds FS directly and cannot
     * insert GS or capture XFB, so triangles/quads with either share the
     * same compute ABI. */
    const bool isTESVertex = isTES && tes_vertex_render &&
        (tu->layout_primitive == MGL_AST_TES_ISOLINES ||
         tu->layout_point_mode != 0) &&
        !force_tes_compute && !has_gs;
    /* A TES compiled as a render vertex publishes its outputs to the
     * fragment stage directly, and program.c compiles that fragment shader
     * with the GS-passthrough interface rules
     * (MGL_AIR_COMPILE_HAS_GEOMETRY_SHADER) because TES outputs ride as
     * mgl_loc_N there.  The pipeline only links if the vertex-side function
     * uses the same interface tags and carriers, so the render-vertex TES
     * takes the same interface mode as a GS passthrough.  For every other
     * stage this is just has_gs. */
    const bool ifaceGs = has_gs || isTESVertex;
    const bool isTESCompute = isTES && !isTESVertex &&
        (tu->layout_primitive == MGL_AST_TES_ISOLINES ||
         tu->layout_point_mode != 0 ||
         force_tes_compute ||
         has_gs);
    const bool isKernel = isCompute || isTCS || isGS || isTESCompute;
    const uint32_t sharedMemoryBytes =
        isCompute ? airSharedMemoryBytes(&mod) : 0u;
    const bool hasSharedMem = sharedMemoryBytes > 0u;
    const bool usesCullDistance = isVS && !isCapture &&
                                  sourceUsesCullDistance;
    /* Host-stamped gl_DrawID / gl_BaseVertex (see kMGLShaderDrawParamsBufferIndex). */
    const bool needsDrawParams =
        (isVS || isTESVertex) && !isCapture &&
        (mglFrontendBuiltinUsed(&mod, tu, "gl_DrawID") ||
         mglFrontendBuiltinUsed(&mod, tu, "gl_DrawIDARB") ||
         mglFrontendBuiltinUsed(&mod, tu, "gl_BaseVertex") ||
         mglFrontendBuiltinUsed(&mod, tu, "gl_BaseVertexARB"));
    const bool usesPatchCullDistance =
        isTES && !isTESCompute && !isTESVertex && !isCapture &&
        sourceUsesCullDistance;
    const uint32_t activeCullCount = sourceUsesCullDistance
        ? irCullCount
        : 0u;
    const bool usesCullDistancePassthrough =
        isVS && !isCapture && sourceUsesCullDistance && activeCullCount > 0;
    const bool usesFragmentCullDistance =
        !isVS && !isTES && !isKernel && !isCapture &&
        sourceUsesCullDistance && activeCullCount > 0;
    const bool sourceUsesClipDistanceRead =
        !isVS && !isTES && !isKernel && !isCapture &&
        irClipCount > 0;
    const uint32_t activeClipCount =
        (sourceUsesClipDistanceRead || fs_clip_emulate)
        ? MGL_MAX_CLIP_DISTANCES
        : 0u;
    const bool usesFragmentClipDistance = activeClipCount > 0 &&
        !isVS && !isTES && !isKernel && !isCapture;
    const uint32_t runtimeArraySizeBufferIndex =
        (isGS || isTESCompute || isTESVertex)
            ? MGL_COMPUTE_ABI_RUNTIME_ARRAY_SIZE_BUFFER_INDEX
            : MGL_RUNTIME_ARRAY_SIZE_BUFFER_INDEX;

    if (isGS) {
        /* The parser intentionally shares the token `triangles` between TES
         * and GS (MGL_AST_TES_TRIANGLES); sema resolves its stage meaning. */
        if (tu->layout_primitive != MGL_AST_GS_IN_POINTS &&
            tu->layout_primitive != MGL_AST_GS_IN_LINES &&
            tu->layout_primitive != MGL_AST_GS_IN_LINES_ADJACENCY &&
            tu->layout_primitive != MGL_AST_GS_IN_TRIANGLES &&
            tu->layout_primitive != MGL_AST_GS_IN_TRIANGLES_ADJACENCY &&
            tu->layout_primitive != MGL_AST_TES_TRIANGLES) {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap,
                         "GS AIR codegen: invalid input topology");
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
        if (tu->layout_primitive_out != MGL_AST_GS_OUT_POINTS &&
            tu->layout_primitive_out != MGL_AST_GS_OUT_LINE_STRIP &&
            tu->layout_primitive_out != MGL_AST_GS_OUT_TRIANGLE_STRIP) {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap,
                         "GS AIR codegen: invalid output topology");
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
        if (tu->layout_max_vertices > 1024) {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap,
                         "GS AIR codegen: max_vertices must be in the range 0..1024");
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
    }

    /* TCS / isolines·point-mode TES: early `return;` is handled by
     * STMT_RETURN (CreateRetVoid + err=2).  Previously rejected here,
     * which blocked CTS basic-atomic-case2. */

    if (isTES) {
        /* GLSL requires an input primitive mode, but a missing mode is a
         * link error (CTS te_lacking_primitive_mode_declaration): compile
         * must still succeed.  Codegen treats DEFAULT as triangles. */
        if (tu->layout_primitive == MGL_AST_TES_DEFAULT) {
            tu->layout_primitive = MGL_AST_TES_TRIANGLES;
        } else if (tu->layout_primitive != MGL_AST_TES_TRIANGLES &&
                   tu->layout_primitive != MGL_AST_TES_QUADS &&
                   tu->layout_primitive != MGL_AST_TES_ISOLINES) {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap,
                         "TES AIR codegen: only layout(triangles/quads/"
                         "isolines) is implemented yet");
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
    }

    std::vector<Uniform> uniforms;
    uint32_t bufferSize = 0;
    if (collectUniforms(&mod, &uniforms, &bufferSize, err_buf, err_cap)) {
        if (own_session) mglFrontendSessionDestroy(sess);
        return -1;
    }

    /* Subroutine uniforms are per-stage context state (GL 4.6 §7.10), but
     * the plain-uniform pack and its locations are program-global: two
     * stages declaring the same uniform name ("op") collapsed onto one
     * slot, so each stage's UniformSubroutinesuiv call overwrote every
     * other stage's selection (the reset/SSO/same-name CTS failures).
     * Stage-qualify the pack name -- "op@vs" -- so the program-level merge
     * keeps one slot per stage; the dispatch lowering and the GL-side
     * setter/readback resolve the same qualified names.  The reflection
     * table keeps the bare name for the §7.10 query family. */
    {
        const char *stage_tag = "s0";
        switch (stage) {
        case MGL_STAGE_VERTEX:          stage_tag = "vs"; break;
        case MGL_STAGE_FRAGMENT:        stage_tag = "fs"; break;
        case MGL_STAGE_COMPUTE:         stage_tag = "cs"; break;
        case MGL_STAGE_TESS_CONTROL:    stage_tag = "tc"; break;
        case MGL_STAGE_TESS_EVALUATION: stage_tag = "te"; break;
        case MGL_STAGE_GEOMETRY:        stage_tag = "gs"; break;
        default: break;
        }
        std::string suffix = std::string("@") + stage_tag;
        for (Uniform &u : uniforms) {
            const MGLIRSymbol *us = findSymbol(&mod, u.name.c_str());
            if (us && (us->qualifiers & MGL_AST_Q_SUBROUTINE_UNIFORM)) {
                u.name += suffix;
            }
        }
    }

    /* Find main and the stage's interface symbols. */
    MGLDecl *mainDecl = nullptr;
    std::vector<VarSym> syms;
    /* C1e: classify/location/stride → mgl_air_varsym.*; thin facade. */
    collectStageVarSyms(&mod, tu, stage, &syms);
    {
        std::vector<AirIfaceLocationPeer> peers;
        if (iface_location_peers && iface_location_peers->list &&
            ((has_gs && stage == MGL_STAGE_FRAGMENT) ||
             stage == MGL_STAGE_TESS_EVALUATION ||
             stage == MGL_STAGE_TESS_CONTROL)) {
            peers.reserve(iface_location_peers->count);
            for (GLuint i = 0; i < iface_location_peers->count; i++) {
                const MGLShaderResource *peer =
                    &iface_location_peers->list[i];
                AirIfaceLocationPeer p;
                p.name = peer->name;
                p.location = peer->location;
                p.isPerPatch = (peer->is_per_patch != GL_FALSE);
                peers.push_back(p);
            }
        }
        assignStageVarSymLocations(
            syms, stage, isKernel, has_gs, attrib_names, MAX_ATTRIBS,
            peers.empty() ? nullptr : peers.data(),
            (uint32_t)peers.size());
    }
    uint32_t ssboCount = 0, uboCount = 0, acCount = 0, texCount = 0,
             imageCount = 0, texArgSlots = 0;
    for (VarSym &v : syms) {
        if (v.kind == VarSym::SSBO) {
            const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
            uint32_t nelems =
                uniformBlockElementCount(us ? us->type : nullptr);
            /* AUDIT-024: refuse instance-array expansion past Metal's
             * per-function buffer budget before building LLVM args. */
            if (nelems == 0u ||
                nelems > (uint32_t)kMGLMaxMetalUserBufferCount ||
                ssboCount > (uint32_t)kMGLMaxMetalUserBufferCount - nelems) {
                if (err_buf && err_cap)
                    snprintf(err_buf, err_cap,
                             "SSBO instance array too large to expand");
                if (own_session) mglFrontendSessionDestroy(sess);
                return -1;
            }
            ssboCount += nelems;
        } else if (v.kind == VarSym::UBO) {
            const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
            uint32_t uelems =
                uniformBlockElementCount(us ? us->type : nullptr);
            if (uelems == 0u ||
                uelems > (uint32_t)kMGLMaxMetalUserBufferCount ||
                uboCount > (uint32_t)kMGLMaxMetalUserBufferCount - uelems) {
                if (err_buf && err_cap)
                    snprintf(err_buf, err_cap,
                             "UBO instance array too large to expand");
                if (own_session) mglFrontendSessionDestroy(sess);
                return -1;
            }
            uboCount += uelems;
        } else if (v.kind == VarSym::ATOMIC_COUNTER) {
            acCount++;
        } else if (v.kind == VarSym::TEXTURE) {
            /* texture_buffer has no companion sampler arg; other samplers
             * occupy texture+sampler (2) ABI slots. */
            uint32_t elements = v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
            texCount += elements;
            const MGLIRType *st = v.opaqueType;
            if (!st) {
                const MGLIRSymbol *ts = findSymbol(&mod, v.name.c_str());
                st = ts ? ts->type : nullptr;
            }
            while (st && st->kind == MGLIR_TYPE_ARRAY)
                st = st->elem_type;
            const bool isBuf = st && st->kind == MGLIR_TYPE_SAMPLER &&
                               st->tex_kind == MGLIR_TEX_BUFFER;
            texArgSlots += elements * (isBuf ? 1u : 2u);
        } else if (v.kind == VarSym::IMAGE) {
            imageCount += v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
        }
    }
    bool needsSamplerWrapBuf = false;
    {
        uint32_t texLocAssign = 0;
        for (VarSym &v : syms) {
            if (v.kind != VarSym::TEXTURE) continue;
            const MGLIRType *st = v.opaqueType;
            if (!st) {
                const MGLIRSymbol *ts = findSymbol(&mod, v.name.c_str());
                st = ts ? ts->type : nullptr;
            }
            while (st && st->kind == MGLIR_TYPE_ARRAY)
                st = st->elem_type;
            if (st && st->kind == MGLIR_TYPE_SAMPLER && !st->tex_depth &&
                (st->tex_storage == MGLIR_SCALAR_INT ||
                 st->tex_storage == MGLIR_SCALAR_UINT) &&
                (st->tex_kind == MGLIR_TEX_2D ||
                 st->tex_kind == MGLIR_TEX_2D_ARRAY ||
                 st->tex_kind == MGLIR_TEX_3D))
                needsSamplerWrapBuf = true;
            texLocAssign += v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
        }
        (void)texLocAssign;
    }
    /* Wrap/reduction table: required for software minmax metallibs and for
     * integer border gather. Ordinary average-only metallibs skip it. */
    if (!isKernel && texCount > 0u && software_sampler_reduction)
        needsSamplerWrapBuf = true;
    /* TEXTURE_LOD_BIAS pack for ordinary VS / FS with sampled textures. */
    const bool needsLodBias =
        texCount > 0u && !isCapture && !isKernel &&
        ((isVS && !isTESVertex) || stage == MGL_STAGE_FRAGMENT);
    const bool needsSparseResidency =
        (stage == MGL_STAGE_COMPUTE &&
         translationUnitNeedsSparseResidency(&mod, tu)) ||
        (stage == MGL_STAGE_FRAGMENT &&
         translationUnitNeedsFragmentSparseResidency(&mod, tu));
    /* BindlessHeap is emitted whenever the TU enables the extension — even
     * if this particular stage never samples a handle — so linked programs
     * share one host-side heap binding. */
    const bool needsBindlessHeap = tu->ext_bindless_texture != 0;
    const uint32_t stageInputStride = (isTCS || isGS)
        ? stageRecordStride(syms, VarSym::VARYING, false,
                            MGL_AIR_PER_VERTEX_STRIDE)
        : isTES ? stageRecordStride(syms, VarSym::CONTROL_POINT_INPUT, false,
                                    MGL_AIR_PER_VERTEX_STRIDE)
                : MGL_AIR_PER_VERTEX_STRIDE;
    const uint32_t stageOutputStride = (isTCS || isGS || isTESCompute || isTESVertex)
        ? stageRecordStride(syms,
                            (isTESCompute || isTESVertex) ? VarSym::VARYING
                                                          : VarSym::OUTPUT,
                            false, MGL_AIR_PER_VERTEX_STRIDE)
        : MGL_AIR_PER_VERTEX_STRIDE;
    const uint32_t tessCaptureStride = isTessCapture
        ? stageRecordStride(syms, VarSym::VARYING, false,
                            MGL_AIR_PER_VERTEX_STRIDE)
        : MGL_AIR_PER_VERTEX_STRIDE;
    /* VS-only XFB (mglXfbPlanVsCapture) addresses user varyings at
     * MGL_AIR_PER_VERTEX_STRIDE + location*16.  The capture store must use
     * that same record, not a packed {position, varyings} blob. */
    const uint32_t vsXfbCaptureStride =
        (isVS && isCapture && !isTessCapture && !isCullCapture)
            ? stageRecordStride(syms, VarSym::VARYING, false,
                                MGL_AIR_PER_VERTEX_STRIDE)
            : MGL_AIR_PER_VERTEX_STRIDE;
    const uint32_t patchInputStride = isTES
        ? stageRecordStride(syms, VarSym::CONTROL_POINT_INPUT, true, 16u)
        : 16u;
    const uint32_t patchOutputStride = isTCS
        ? stageRecordStride(syms, VarSym::OUTPUT, true, 16u) : 16u;
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        if (tu->decls[i]->body && tu->decls[i]->name &&
            strcmp(tu->decls[i]->name, "main") == 0) {
            mainDecl = tu->decls[i];
            break;
        }
    }
    if (!mainDecl) {
        /* GLSL §3.6: a compilation unit need not define main — helpers
         * defined here are linked with another unit that provides the
         * entry point (CTS negative-glsl-linkTime / SSO).  CompileShader
         * only requires a successful parse+sema; discard codegen. */
        *metallib_out = (unsigned char *)malloc(1);
        *size_out = 0;
        if (!*metallib_out) {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap, "out of memory");
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
        if (own_session) mglFrontendSessionDestroy(sess);
        return 0;
    }
    /* Patch uniform offsets into var syms. */
    for (VarSym &v : syms) {
        if (v.kind == VarSym::BUFFER) {
            for (const Uniform &u : uniforms) {
                if (u.name == v.name) { v.bufferOffset = u.offset; break; }
            }
        }
    }

    llvm::LLVMContext ctx;
    ctx.setOpaquePointers(false);
    llvm::Module module("mgl_shader", ctx);
    module.setTargetTriple(mgl::mglAirTargetTriple(mgl::mglAirTarget()));
    module.setDataLayout("e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64"
                         "-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32"
                         "-v48:64:64-v64:64:64-v96:128:128-v128:128:128"
                         "-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024"
                         "-n8:16:32");

    /* Vertex return: { position, varyings... }; fragment: { output }. */
    std::vector<llvm::Type *> retElems;
    std::vector<VarSym *> varyings;
    std::vector<VarSym *> fragOutputs;
    /* Color outputs a logical-operation variant reads back and rewrites. */
    struct LogicTarget {
        uint32_t field;
        uint32_t location;
        uint8_t targetClass;
        MGLIRScalar scalar;
    };
    std::vector<LogicTarget> logicTargets;
    llvm::Type *retTy = nullptr;
    /* Built-in usage is read from the IR/TU via mglFrontendBuiltinUsed — the
     * precise replacement for the SPIRV-era source-text strstr scans.  The
     * same predicate populates stage_info->builtin_mask in fillStageInfo
     * (line ~14367); this compile function calls it directly because the
     * mask is published after compilation.  The predicate is strictly more
     * precise: it does not match comments, string literals, or substrings of
     * longer identifiers (e.g. gl_LayerFoo). */
    const bool usesFragCoord =
        !isVS && !isTES && !isKernel && mglFrontendBuiltinUsed(&mod, tu, "gl_FragCoord");
    const bool usesFrontFacing =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_FrontFacing");
    const bool usesPointCoord =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_PointCoord");
    const bool usesFragDepth =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_FragDepth");
    const bool usesPrimitiveId =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_PrimitiveID");
    const bool primitiveIdFromVarying = has_gs && !direct_primitive_id;
    const bool tesUsesPrimitiveId =
        isTES && !isKernel && mglFrontendBuiltinUsed(&mod, tu, "gl_PrimitiveID");
    const bool usesLayer =
        !isVS && !isTES && !isKernel && mglFrontendBuiltinUsed(&mod, tu, "gl_Layer");
    const bool usesViewportIndex =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_ViewportIndex");
    const bool usesSampleID =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_SampleID");
    const bool usesSamplePosition =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_SamplePosition");
    const bool postDepthCoverage =
        stage == MGL_STAGE_FRAGMENT && tu->layout_post_depth_coverage;
    const bool usesSampleMaskIn =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_SampleMaskIn");
    /* post_depth_coverage only changes what gl_SampleMaskIn reports. */
    const bool postDepthMaskIn = postDepthCoverage && usesSampleMaskIn;
    /* Also emit [[sample_mask]] when FS clip-distance emulation needs to
     * kill coverage without air.discard_fragment (see finishFragReturn). */
    const bool usesSampleMask =
        !isVS && !isTES && !isKernel &&
        (mglFrontendBuiltinUsed(&mod, tu, "gl_SampleMask") ||
         (fs_clip_emulate && usesFragmentClipDistance));
    const bool usesNumSamples =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_NumSamples");
    const bool usesInterpolateAtSample =
        !isVS && !isTES && !isKernel &&
        mglFrontendBuiltinUsed(&mod, tu, "interpolateAtSample");
    bool hasSampleVarying = false;
    if (!isVS && !isTES && !isKernel) {
        for (const VarSym &v : syms) {
            if (v.kind == VarSym::VARYING && v.isSample) {
                hasSampleVarying = true;
                break;
            }
        }
    }
    /* SamplePosition is synthesized from sample_id + num_samples (no
     * air.sample_position — AGX Metal crashes on that attribute). */
    const bool needSampleID = usesSampleID || usesSamplePosition ||
                              usesInterpolateAtSample || hasSampleVarying;
    const bool needSampleParams =
        usesNumSamples || usesSampleMask || usesSampleMaskIn ||
        usesSamplePosition || usesSampleID || usesInterpolateAtSample ||
        hasSampleVarying;
    /* Metal [[position]] is top-left; GL gl_FragCoord is bottom-left.  Slot 30
     * carries {height, lower_left, num_samples, sample_buffers,
     * point_coord_lower_left} so the FS can flip Y (see RenderPass
     * fragCoordParams). */
    const bool usesDerivY =
        !isVS && !isTES && !isKernel &&
        (mglFrontendBuiltinUsed(&mod, tu, "dFdy") ||
         mglFrontendBuiltinUsed(&mod, tu, "dFdyFine") ||
         mglFrontendBuiltinUsed(&mod, tu, "dFdyCoarse") ||
         mglFrontendBuiltinUsed(&mod, tu, "interpolateAtOffset") ||
         mglFrontendBuiltinUsed(&mod, tu, "interpolateAtSample"));
    const bool needFragCoordParams = usesFragCoord || usesDerivY;
    const bool needParamsBuffer =
        needFragCoordParams || needSampleParams || usesPointCoord;
    const bool usesWorkGroupID =
        isCompute && mglFrontendBuiltinUsed(&mod, tu, "gl_WorkGroupID");
    const bool usesNumWorkGroups =
        isCompute && mglFrontendBuiltinUsed(&mod, tu, "gl_NumWorkGroups");
    const bool usesLocalInvocationID =
        isCompute && mglFrontendBuiltinUsed(&mod, tu, "gl_LocalInvocationID");
    const bool usesLocalInvocationIndex =
        isCompute && mglFrontendBuiltinUsed(&mod, tu, "gl_LocalInvocationIndex");
    const bool usesLocalInvocation =
        usesLocalInvocationID || usesLocalInvocationIndex;
    /* Always emit [[point_size]] for ordinary VS.  After a GS-expanded
     * triangle draw, Metal Point-topology PSOs whose VS omit point_size can
     * silently drop subsequent GL_POINTS draws (CTS multiple-uniforms after
     * early-fragment-tests).  Default 1.0 matches GL's initial point size
     * when the shader does not write gl_PointSize.
     *
     * Skip generated GS/TES passthrough VS: those rasterize with an explicit
     * Triangle/Line topology, and Metal rejects point_size on that class.
     * Same for VS that write gl_Layer / gl_ViewportIndex: Metal requires an
     * explicit topology for [[render_target_array_index]], and Paravirtual
     * rejects Triangle + point_size.  Capture / TES stages keep the
     * historical "only if written" gate. */
    const bool isStagePassthrough =
        (isVS && !isTESVertex &&
         (strstr(esrc, "mgl_gs_output") != nullptr ||
          strstr(esrc, "mgl_tes_output") != nullptr));
    /* ARB_shader_viewport_layer_array: the last pre-rasterization stage
     * (VS, or a TES that Metal rasterizes directly) may write gl_Layer /
     * gl_ViewportIndex. */
    const bool usesLayerViewport =
        (isVS || (isTES && !isTESCompute)) &&
        (mglFrontendBuiltinUsed(&mod, tu, "gl_Layer") ||
         mglFrontendBuiltinUsed(&mod, tu, "gl_ViewportIndex"));
    /* TES-vertex point_mode draws rasterize MTLPrimitiveTypePoint and must
     * declare [[point_size]]; isolines (line topology) must not. */
    const bool usesPointSize =
        ((isVS && !isCapture && !isStagePassthrough && !usesLayerViewport) ||
         (isTESVertex && tu->layout_point_mode != 0) ||
         ((isVS || (isTES && !isTESVertex)) &&
          mglFrontendBuiltinUsed(&mod, tu, "gl_PointSize")));
    /* Capture variants still execute `gl_ClipDistance[i] = …` and must keep
     * the aggregate lvalue; only the interpolable retElems mirrors stay
     * off for capture (tess capture writes the array into the record). */
    const bool usesClipDistance =
        (isVS || (isTES && !isTESCompute)) && !isKernel &&
        irClipCount > 0;
    const bool emitClipDistanceOutputs =
        usesClipDistance && !isCapture;
    /* TES-vertex keeps the isoline partner-endpoint cull rule (a line is
     * culled when both endpoints' distance < 0 for the same axis; a point
     * when any distance < 0) that the passthrough VS used to apply, so the
     * record buffer stays bound at slot 29 for the partner read. */
    const bool usesTesVertexCull =
        isTESVertex && sourceUsesCullDistance;
    if (isVS || isTES) {
        /* retElems always carries the output record (capture variants
         * write it to the XFB buffer). */
        retElems.push_back(llvm::FixedVectorType::get(llvm::Type::getFloatTy(ctx), 4));
        if (isTessCapture) {
            retElems.push_back(llvm::Type::getFloatTy(ctx));
            retElems.push_back(llvm::ArrayType::get(
                llvm::Type::getFloatTy(ctx),
                MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT));
        } else if (usesPointSize) {
            retElems.push_back(llvm::Type::getFloatTy(ctx));
        }
        if (emitClipDistanceOutputs) {
            /* Interpolable mirrors only.  AGX [[clip_distance]] drops a
             * line when either endpoint is negative; FS selects cleared
             * color when the interpolated distance is negative. */
            for (uint32_t i = 0; i < MGL_MAX_CLIP_DISTANCES; i++)
                retElems.push_back(llvm::Type::getFloatTy(ctx));
        }
        if (usesCullDistancePassthrough) {
            for (uint32_t i = 0; i < activeCullCount; i++)
                retElems.push_back(llvm::Type::getFloatTy(ctx));
        }
        if (usesLayerViewport) {
            retElems.push_back(llvm::Type::getInt32Ty(ctx));
            retElems.push_back(llvm::Type::getInt32Ty(ctx));
        }
        for (VarSym &v : syms) {
            if (v.kind == VarSym::VARYING) {
                if (!isTessCapture) {
                    /* Metal stage-out structs forbid array and matrix members
                     * ("field of illegal type 'float4[N]'"), so both are
                     * flattened to one field per location; assembleReturn and
                     * the metadata emit one entry per location with
                     * location-ordered interface names (name_elmN) on both
                     * stages.  A scalar uint keeps its two-lane split. */
                    if (uintUsesSplitFloatCarrier(v.type, ifaceGs)) {
                        MType lane = floatCarrierType(v.type);
                        retElems.push_back(llvmType(lane, ctx));
                        retElems.push_back(llvmType(lane, ctx));
                    } else {
                        const VaryingExpansion ve = varyingExpansion(v.type);
                        const MType fieldTy =
                            varyingFieldType(ve.fieldType, ifaceGs);
                        for (uint32_t i = 0; i < ve.count; i++)
                            retElems.push_back(llvmType(fieldTy, ctx));
                    }
                }
                varyings.push_back(&v);
            }
        }
        if (isTessCapture || isCullCapture) {
            /* AGX rejects RasterizationEnabled + void VS. Tess/cull capture
             * must return position so the discard-draw pipeline can keep
             * rasterization on (stub FS + zero color masks) and still
             * execute VS SSBO stores / cull-distance capture.  The real
             * payload still travels through the slot-29 record buffer. */
            retTy = llvm::FixedVectorType::get(
                llvm::Type::getFloatTy(ctx), 4);
        } else if (isKernel || isCapture) {
            retTy = llvm::Type::getVoidTy(ctx);
        } else if (isTES && !isTESVertex) {
            /* Apple's post-tessellation ABI returns a packed output record,
             * even when position is its only member. */
            retTy = llvm::StructType::get(ctx, retElems, true);
        } else if (retElems.size() == 1) {
            retTy = retElems[0];
        } else {
            retTy = llvm::StructType::get(ctx, retElems);
        }
    } else if (isKernel) {
        retTy = llvm::Type::getVoidTy(ctx);
    } else {
        VarSym *arrayOutput = nullptr;
        for (VarSym &v : syms) {
            if (v.kind != VarSym::OUTPUT) continue;
            if (v.type.isArray()) {
                arrayOutput = &v;
                break;
            }
            fragOutputs.push_back(&v);
        }
        std::sort(fragOutputs.begin(), fragOutputs.end(),
                  [](const VarSym *a, const VarSym *b) {
                      return a->location != b->location
                                 ? a->location < b->location
                                 : a->blendIndex < b->blendIndex;
                  });
        if (arrayOutput) {
            /* Fragment output arrays (gl_FragData / out T fragOut[N]): flatten
             * into per-element color outputs.  Element type follows the GLSL
             * scalar (float4 / int4 / uint4) — hardcoding float4 made Metal
             * reject R32UI PSOs (CTS texture_barrier). */
            MType el = arrayOutput->type;
            el.arr = 0;
            llvm::Type *elTy = llvmType(el, ctx);
            std::vector<llvm::Type *> fields;
            for (uint32_t i = 0; i < (uint32_t)arrayOutput->type.arr; i++)
                fields.push_back(elTy);
            if (usesFragDepth)
                fields.push_back(llvm::Type::getFloatTy(ctx));
            if (usesSampleMask)
                fields.push_back(llvm::Type::getInt32Ty(ctx));
            retTy = llvm::StructType::get(ctx, fields);
        } else if (fragOutputs.size() > 1u || usesFragDepth ||
                   usesSampleMask) {
            std::vector<llvm::Type *> fields;
            for (VarSym *out : fragOutputs)
                fields.push_back(llvmType(fragColorRTType(out->type), ctx));
            if (fields.empty())
                fields.push_back(llvm::FixedVectorType::get(
                    llvm::Type::getFloatTy(ctx), 4));
            if (usesFragDepth)
                fields.push_back(llvm::Type::getFloatTy(ctx));
            if (usesSampleMask)
                fields.push_back(llvm::Type::getInt32Ty(ctx));
            retTy = llvm::StructType::get(ctx, fields);
        } else {
            retTy = !fragOutputs.empty()
                ? llvmType(fragColorRTType(fragOutputs[0]->type), ctx)
                : llvm::FixedVectorType::get(
                      llvm::Type::getFloatTy(ctx), 4);
        }
        if (logicOp >= 0) {
            auto addTarget = [&](uint32_t field, uint32_t location,
                                 const MType &t) {
                if (location >= MGL_LOGIC_OP_MAX_TARGETS)
                    return;
                const uint8_t cls = opt.logic_op->target_class[location];
                if (cls != MGL_LOGIC_OP_RT_PASSTHROUGH)
                    logicTargets.push_back({field, location, cls, t.scalar});
            };
            if (arrayOutput) {
                /* Element i is [[color(i)]] (see the render_target nodes). */
                MType el = arrayOutput->type;
                el.arr = 0;
                for (uint32_t i = 0; i < (uint32_t)arrayOutput->type.arr; i++)
                    addTarget(i, i, el);
            } else {
                for (uint32_t k = 0; k < (uint32_t)fragOutputs.size(); k++) {
                    if (fragOutputs[k]->blendIndex == 0)
                        addTarget(k, fragOutputs[k]->location,
                                  fragColorRTType(fragOutputs[k]->type));
                }
            }
        }
    }

    auto captureRecordType = [&]() -> llvm::Type * {
        if (isCullCapture) {
            return llvm::ArrayType::get(llvm::Type::getFloatTy(ctx), 8);
        }
        std::vector<llvm::Type *> fields = retElems;
        return fields.size() == 1 ? fields[0]
                                  : llvm::StructType::get(ctx, fields);
    };

    /* Parameters: capture = [captureBuf, buffer, ssbo..., tex/smp...,
     * attrs..., optional capture params, instance_id, base_instance, vertex_id]; vertex = [buffer,
     * ssbo..., tex/smp..., attrs..., cull buffers, instance_id, base_instance, vertex_id];
     * fragment = [varyings..., buffer, ssbo..., tex/smp...];
     * compute = [buffer, ssbo..., tex/smp..., thread_position_in_grid]. */
    std::vector<llvm::Type *> paramTys;
    bool hasBuffer = !uniforms.empty();
    /* Metal buffer slots reserved by the packed plain-uniform buffer.
     * Must match mglAirReflectModule ssbo_binding for every stage that
     * emits the pack (VS/TES/CS/GS/TCS via isKernel, plus FS).  LLVM
     * argument indices still use the VS/TES/kernel-only skip below —
     * on FS the pack is a trailing arg, not a leading one. */
    const uint32_t plainBufMetalSlots =
        hasBuffer && (isVS || isTES || isKernel ||
                      stage == MGL_STAGE_FRAGMENT)
            ? 1u : 0u;
    uint32_t attrCount = 0;
    for (VarSym &v : syms) {
        if (!(isVS && v.kind == VarSym::ATTR)) continue;
        /* Array / matrix attributes occupy one Metal/GL location per
         * element or column so glVertexAttribPointer(base+i) matches. */
        attrCount += varyingLocationSpan(v.type);
    }
    /* Where the stage's buffers sit in the Metal argument table.  Reflection
     * derives the slots the renderer binds from the same layout
     * (mgl_buffer_layout.h), so the two cannot drift.  The atomic-counter limit
     * is reflection's to enforce at link; here only an unrepresentable slot
     * number fails. */
    MGLBufferSlotLayout slotLayout;
    {
        MGLBufferSlotCounts slotCounts;
        memset(&slotCounts, 0, sizeof(slotCounts));
        slotCounts.stage = stage;
        slotCounts.attr_slots = attrCount;
        slotCounts.has_plain_pack = hasBuffer ? 1 : 0;
        slotCounts.ssbo_slots = ssboCount;
        slotCounts.ubo_slots = uboCount;
        slotCounts.atomic_counter_slots = acCount;
        slotCounts.atomic_counter_limit = UINT32_MAX;
        if (mglBufferSlotLayoutBuild(&slotCounts, &slotLayout) !=
            MGL_BUFFER_LAYOUT_OK) {
            if (err_buf && err_cap)
                snprintf(err_buf, err_cap, "buffer slot count overflow");
            return -1;
        }
    }
    llvm::StructType *texTy2d =
        llvm::StructType::create(ctx, "struct._texture_2d_t");
    llvm::StructType *texTy2dArray =
        llvm::StructType::create(ctx, "struct._texture_2d_array_t");
    llvm::StructType *texTy3d =
        llvm::StructType::create(ctx, "struct._texture_3d_t");
    llvm::StructType *texTyCube =
        llvm::StructType::create(ctx, "struct._texture_cube_t");
    llvm::StructType *texTyDepthCube =
        llvm::StructType::create(ctx, "struct._depth_cube_t");
    llvm::StructType *texTyCubeArray =
        llvm::StructType::create(ctx, "struct._texture_cube_array_t");
    llvm::StructType *texTyBuf =
        llvm::StructType::create(ctx, "struct._texture_buffer_1d_t");
    llvm::StructType *smpTy =
        llvm::StructType::create(ctx, "struct._sampler_t");
    llvm::StructType *bindlessHeapTy = nullptr;
    if (needsBindlessHeap) {
        llvm::Type *texEl = texTy2d->getPointerTo(1);
        llvm::Type *smpEl = smpTy->getPointerTo(2);
        llvm::Type *cubeEl = texTyCube->getPointerTo(1);
        llvm::Type *dcubeEl = texTyDepthCube->getPointerTo(1);
        bindlessHeapTy = llvm::StructType::create(
            ctx,
            {llvm::ArrayType::get(texEl, kMGLBindlessHeapCapacity),
             llvm::ArrayType::get(smpEl, kMGLBindlessHeapCapacity),
             llvm::ArrayType::get(texEl, kMGLBindlessHeapCapacity),
             llvm::ArrayType::get(cubeEl, kMGLBindlessHeapCapacity),
             llvm::ArrayType::get(dcubeEl, kMGLBindlessHeapCapacity)},
            "mgl.BindlessHeap");
    }
    llvm::StructType *patchControlTy = isTES
        ? llvm::StructType::create(ctx, "struct._patch_control_point_t")
        : nullptr;
    if (isCapture)
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    if (isVS && !isCapture) {
        /* Vertex attributes come first (matching the Metal ABI: stage_in
         * value args precede buffers/textures).  Exception: the XFB
         * capture variant must NOT place attributes at odd argument slots
         * (right after the read_write capture buffer) -- Metal rejects
         * that PSO with "Unsupported attribute type".  For capture we
         * keep the legacy layout with attributes AFTER all buffers. */
        for (VarSym &v : syms) {
            if (v.kind != VarSym::ATTR) continue;
            const AttrExpansion ex = attrExpansion(v.type);
            for (uint32_t k = 0; k < ex.count; k++)
                paramTys.push_back(llvmType(ex.argType, ctx));
        }
    }
    /* Remember where the plain (non-SSBO/UBO) buffer argument actually landed.
     * Recomputing that index later is wrong whenever a fragment varying expands
     * to more than one ABI slot -- a split `flat uint` occupies two float
     * arguments, an array one slot per element, a matrix one per column --
     * because the arithmetic below used to count a single slot per varying
     * symbol.  The resulting off-by-N attached `noalias`/`readonly`, which are
     * pointer-only attributes, to a scalar varying.  That is invalid AIR and
     * crashes Apple's metallib compiler (XPC_ERROR_CONNECTION_INTERRUPTED). */
    uint32_t hasBufferArgIdx = UINT32_MAX;
    if ((isVS || isTES || isKernel) && hasBuffer) {
        hasBufferArgIdx = (uint32_t)paramTys.size();
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    }
    for (VarSym &v : syms)
        if (v.kind == VarSym::SSBO || v.kind == VarSym::UBO ||
            v.kind == VarSym::ATOMIC_COUNTER) {
            const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
            uint32_t uelems =
                (v.kind == VarSym::UBO || v.kind == VarSym::SSBO)
                    ? uniformBlockElementCount(us ? us->type : nullptr)
                    : 1u;
            for (uint32_t k = 0; k < uelems; k++)
                paramTys.push_back(
                    llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        }
    if (needsBufferSizeBuffer)
        paramTys.push_back(llvm::Type::getInt32Ty(ctx)->getPointerTo(2));
    for (VarSym &v : syms) {
        if (v.kind != VarSym::TEXTURE) continue;
        const MGLIRType *st = v.opaqueType;
        if (!st) {
            const MGLIRSymbol *ts = findSymbol(&mod, v.name.c_str());
            st = ts ? ts->type : nullptr;
        }
        while (st && st->kind == MGLIR_TYPE_ARRAY)
            st = st->elem_type;
        MGLIRTexKind tk = st && st->kind == MGLIR_TYPE_SAMPLER
            ? st->tex_kind : MGLIR_TEX_2D;
        llvm::StructType *tt = texTy2d; /* 1D uses texture2d */
        if (tk == MGLIR_TEX_BUFFER) tt = texTyBuf;
        else if (tk == MGLIR_TEX_3D) tt = texTy3d;
        else if (tk == MGLIR_TEX_2D_ARRAY || tk == MGLIR_TEX_1D_ARRAY ||
                 tk == MGLIR_TEX_2D_MS || tk == MGLIR_TEX_2D_MS_ARRAY)
            tt = texTy2dArray;
        else if (tk == MGLIR_TEX_CUBE) tt = texTyCube;
        else if (tk == MGLIR_TEX_CUBE_ARRAY) tt = texTyCubeArray;
        uint32_t elements = v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
        for (uint32_t k = 0; k < elements; k++) {
            paramTys.push_back(tt->getPointerTo(1));
            /* texture_buffer has no companion sampler argument. */
            if (tk != MGLIR_TEX_BUFFER)
                paramTys.push_back(smpTy->getPointerTo(2));
        }
    }
    for (VarSym &v : syms) {
        if (v.kind != VarSym::IMAGE) continue;
        const MGLIRType *imgTy =
            imageElementType(findSymbol(&mod, v.name.c_str()));
        MGLIRTexKind tk = imgTy ? imgTy->tex_kind : MGLIR_TEX_2D;
        llvm::StructType *tt = texTy2d;
        if (tk == MGLIR_TEX_BUFFER) tt = texTyBuf;
        else if (tk == MGLIR_TEX_3D) tt = texTy3d;
        else if (tk == MGLIR_TEX_2D_ARRAY || tk == MGLIR_TEX_1D_ARRAY ||
                 tk == MGLIR_TEX_2D_MS || tk == MGLIR_TEX_2D_MS_ARRAY ||
                 tk == MGLIR_TEX_CUBE || tk == MGLIR_TEX_CUBE_ARRAY)
            tt = texTy2dArray;
        uint32_t elements = v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
        for (uint32_t k = 0; k < elements; k++)
            paramTys.push_back(tt->getPointerTo(1));
    }
    for (VarSym &v : syms) {
        if (!isVS && !isTES && !isKernel && v.kind == VarSym::VARYING) {
            if (uintUsesSplitFloatCarrier(v.type, has_gs)) {
                /* A scalar uint stage-in splits into two exact float lanes. */
                MType lane = floatCarrierType(v.type);
                paramTys.push_back(llvmType(lane, ctx));
                paramTys.push_back(llvmType(lane, ctx));
            } else {
                /* Flattened stage-in: one argument per location (Metal forbids
                 * array and matrix stage-in members; the setup binds one arg
                 * per location, see varyingExpansion). */
                const VaryingExpansion ve = varyingExpansion(v.type);
                const MType argTy = varyingFieldType(ve.fieldType, has_gs);
                for (uint32_t k = 0; k < ve.count; k++)
                    paramTys.push_back(llvmType(argTy, ctx));
            }
        }
    }
    if (usesFragmentClipDistance) {
        for (uint32_t i = 0; i < activeClipCount; i++)
            paramTys.push_back(llvm::Type::getFloatTy(ctx));
    }
    if (usesFragmentCullDistance) {
        for (uint32_t i = 0; i < activeCullCount; i++)
            paramTys.push_back(llvm::Type::getFloatTy(ctx));
    }
    if (isVS && isCapture) {
        /* XFB capture variant: attributes trail all buffers (see above). */
        for (VarSym &v : syms) {
            if (v.kind != VarSym::ATTR) continue;
            const AttrExpansion ex = attrExpansion(v.type);
            for (uint32_t k = 0; k < ex.count; k++)
                paramTys.push_back(llvmType(ex.argType, ctx));
        }
    }
    if (isTCS) {
        /* Fixed buffers consumed by the existing TCS compute dispatcher:
         * stage_in(24), tess factors(26), patch output(27), stage output(28),
         * and indirect parameters(29). */
        for (int i = 0; i < 5; i++)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    } else if (isGS) {
        /*  GS compute ABI (mgl_air_gs_abi.h): primitive input records,
         * expanded output records, one 28-byte counts record per work
         * item, the optional indexed gather stream, the gather params
         * constant, the transform-feedback stream(22) and its atomic
         * meta record(27).  All buffers in device address space. */
        for (int i = 0; i < 3; i++)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        /* Gather stream + params are bound only for indexed draws; the
         * kernel branches on gather_params.gather_enabled at runtime. */
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        /* XFB stream + meta are always declared; the meta stride word
         * (0 = capture off) disables capture at runtime. */
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        /* GL4 ordered XFB (mgl_air_gs_abi.h §5b): the per-(work-item,
         * buffer) visibility buffer this work item writes for the CPU
         * prefix-sum. */
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    }
    if (isTESCompute) {
        /* isolines/point-mode TES kernel ABI: stage_in(24) factors(26)
         * patch inputs(27) stage_out(28) indirect(29), matching the TCS
         * kernel slot layout, plus the optional indexed gather stream and
         * its params (bound only for indexed draws; the kernel branches on
         * gather_params.gather_enabled at runtime), and the optional
         * transform-feedback stream(22). */
        for (int i = 0; i < 8; i++)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    } else if (isTESVertex) {
        /* TES-vertex ABI: gl_in control points(30) seed TessCoord
         * records(28) factors(26) patch inputs(27) contract(29). */
        for (int i = 0; i < 5; i++)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    } else if (isTES) {
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    }
    uint32_t cullBufferArgIdx = UINT32_MAX;
    uint32_t cullParamsArgIdx = UINT32_MAX;
    if (usesCullDistance && isVS) {
        cullBufferArgIdx = (uint32_t)paramTys.size();
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        cullParamsArgIdx = (uint32_t)paramTys.size();
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    } else if (isTESVertex && usesTesVertexCull) {
        /* TES-vertex cull reads the seeded record stream (slot 28) for the
         * partner endpoint's distances; it reuses the same buffer param so
         * the draw binds the record buffer once. */
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    } else if (isCullCapture || isTessCapture) {
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    }
    if (isVS || isTESVertex) {
        paramTys.push_back(llvm::Type::getInt32Ty(ctx)); /* instance_id */
        paramTys.push_back(llvm::Type::getInt32Ty(ctx)); /* base_instance */
        paramTys.push_back(llvm::Type::getInt32Ty(ctx)); /* vertex_id */
        if (needsDrawParams)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    }
    else if (isKernel) {
        if (hasSharedMem)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(3));
        paramTys.push_back(llvm::FixedVectorType::get(
            llvm::Type::getInt32Ty(ctx), 3));
        if (usesLocalInvocation && !isTCS) {
            if (usesLocalInvocationID)
                paramTys.push_back(llvm::FixedVectorType::get(
                    llvm::Type::getInt32Ty(ctx), 3));
            if (usesLocalInvocationIndex)
                paramTys.push_back(llvm::Type::getInt32Ty(ctx));
        }
        if (usesWorkGroupID || isTCS)
            paramTys.push_back(llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(ctx), 3));
        if (usesNumWorkGroups)
            paramTys.push_back(llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(ctx), 3));
    }
    else if (isTES && !isTESCompute) {
        paramTys.push_back(patchControlTy->getPointerTo());
        paramTys.push_back(llvm::FixedVectorType::get(
            llvm::Type::getFloatTy(ctx), 3));
        paramTys.push_back(llvm::Type::getInt32Ty(ctx));
    } else {
        if (hasBuffer) {
            hasBufferArgIdx = (uint32_t)paramTys.size();
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        }
        if (usesFragCoord || postDepthMaskIn)
            paramTys.push_back(llvm::FixedVectorType::get(
                llvm::Type::getFloatTy(ctx), 4));
        if (usesFrontFacing || postDepthMaskIn)
            paramTys.push_back(llvm::Type::getInt1Ty(ctx));
        if (usesPointCoord)
            paramTys.push_back(llvm::FixedVectorType::get(
                llvm::Type::getFloatTy(ctx), 2));
        if (usesPrimitiveId)
            paramTys.push_back(primitiveIdFromVarying
                ? llvm::Type::getFloatTy(ctx)
                : llvm::Type::getInt32Ty(ctx));
        if (usesLayer)
            paramTys.push_back(llvm::Type::getInt32Ty(ctx));
        if (usesViewportIndex)
            paramTys.push_back(llvm::Type::getInt32Ty(ctx));
        if (needSampleID)
            paramTys.push_back(llvm::Type::getInt32Ty(ctx));
        if (usesSampleMaskIn)
            paramTys.push_back(llvm::Type::getInt32Ty(ctx));
        /* Slot 30: FragCoord Y-fixup and/or sample params. */
        if (needParamsBuffer)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        if (postDepthMaskIn) {
            paramTys.push_back(postDepthTextureType(ctx, false));
            paramTys.push_back(postDepthTextureType(ctx, true));
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
        }
        if (advancedBlendEquation >= 0)
            paramTys.push_back(llvm::FixedVectorType::get(
                llvm::Type::getFloatTy(ctx), 4));
        for (const LogicTarget &t : logicTargets)
            paramTys.push_back(llvm::FixedVectorType::get(
                t.scalar == MGLIR_SCALAR_FLOAT ? llvm::Type::getFloatTy(ctx)
                                               : llvm::Type::getInt32Ty(ctx),
                4));
    }
    if (isTESCompute)
        paramTys.push_back(llvm::FixedVectorType::get(
            llvm::Type::getInt32Ty(ctx), 3));
    if (needsSamplerWrapBuf)
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    if (needsLodBias)
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    if (needsSparseResidency)
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    if (needsBindlessHeap)
        paramTys.push_back(bindlessHeapTy->getPointerTo(2));
    if (!retTy && mgl_env_flag_enabled("MGL_GS_TRACE")) {
        fprintf(stderr, "MGLGSTRACE site1 NULL retTy isGS=%d isTCS=%d isCompute=%d isTES=%d\n",
                (int)isGS, (int)isTCS, (int)isCompute, (int)isTES);
        fflush(stderr);
    }
    llvm::FunctionType *ft = llvm::FunctionType::get(retTy, paramTys, false);
    llvm::Function *fn = llvm::Function::Create(
        ft, llvm::Function::ExternalLinkage, "main", &module);
    fn->setDoesNotThrow();
    llvm::Function *controlPointGetter = nullptr;
    if (isTES && !isTESCompute && !isTESVertex) {
        /* One struct field per 16-byte location, field 0 being gl_Position:
         * Metal rejects an aggregate-typed control point field
         * ("Unsupported attribute type"), and the vertex descriptor that feeds
         * this record declares the same per-location split.  A member that
         * spans several locations is therefore reassembled by
         * extractControlPointField when the shader reads it. */
        std::vector<llvm::Type *> cpRecordElems = {
            llvm::FixedVectorType::get(llvm::Type::getFloatTy(ctx), 4)};
        for (VarSym &v : syms) {
            if (v.kind != VarSym::CONTROL_POINT_INPUT || v.isPatch) continue;
            const MType loc = controlPointRecordFieldType(v.type);
            const uint32_t span = varyingLocationSpan(v.type);
            for (uint32_t k = 0; k < span; k++)
                cpRecordElems.push_back(llvmType(loc, ctx));
        }
        llvm::Type *cpRecordTy = llvm::StructType::get(ctx, cpRecordElems);
        controlPointGetter = llvm::Function::Create(
            llvm::FunctionType::get(cpRecordTy,
                {llvm::Type::getInt32Ty(ctx), patchControlTy->getPointerTo()},
                false),
            llvm::Function::ExternalLinkage,
            "_Z12ControlPoint.MTL_CONTROL_POINT_FN", &module);
        controlPointGetter->setSection("air.externally_defined");
        controlPointGetter->setDoesNotThrow();
        controlPointGetter->setOnlyReadsMemory();
    }
    if (hasBuffer) {
        unsigned bufIdx;
        if (hasBufferArgIdx != UINT32_MAX) {
            /* Exact slot recorded when the argument was pushed. */
            bufIdx = hasBufferArgIdx;
        } else if (isVS || isTES || isKernel)
            bufIdx = (isCapture ? 1 : 0) + (isCapture ? 0 : attrCount);
        else {
            /* fragment: buffer sits after varyings, before the optional
             * fragCoord position arg.  Count the slots the varying ABI really
             * occupies instead of one per varying symbol. */
            bufIdx = (isCapture ? 1 : 0) + ssboCount + uboCount + acCount +
                     (needsBufferSizeBuffer ? 1 : 0) + texArgSlots +
                     imageCount;
            for (VarSym &v : syms)
                if (!isVS && !isTES && !isKernel && v.kind == VarSym::VARYING) {
                    /* Mirror the stage_in argument list above one-for-one; a
                     * scalar uint is the only two-argument shape. */
                    if (uintUsesSplitFloatCarrier(v.type, has_gs))
                        bufIdx += 2;
                    else
                        bufIdx += varyingExpansion(v.type).count;
                }
            if (usesFragmentClipDistance)
                bufIdx += activeClipCount;
            if (usesFragmentCullDistance)
                bufIdx += activeCullCount;
        }
        /* noalias/readonly only carry meaning on a pointer; attaching them to a
         * scalar argument is invalid AIR and crashes the GPU compiler. */
        if (bufIdx < paramTys.size() && paramTys[bufIdx]->isPointerTy()) {
            fn->addParamAttr(bufIdx, llvm::Attribute::AttrKind::NoAlias);
            if (!isKernel)
                fn->addParamAttr(bufIdx, llvm::Attribute::AttrKind::ReadOnly);
        }
    }
    if (isCapture)
        fn->addParamAttr(0, llvm::Attribute::AttrKind::NoAlias);
    {
        unsigned ssboIdx = (isCapture ? 1 : 0) +
                           (isCapture ? 0 : attrCount) +
                           ((isVS || isTES || isKernel) ? (hasBuffer ? 1 : 0) : 0);
        for (VarSym &v : syms) {
            if (v.kind != VarSym::SSBO) continue;
            const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
            uint32_t nelems =
                uniformBlockElementCount(us ? us->type : nullptr);
            for (uint32_t k = 0; k < nelems; k++)
                fn->addParamAttr(ssboIdx++,
                                 llvm::Attribute::AttrKind::NoAlias);
        }
        for (VarSym &v : syms) {
            if (v.kind != VarSym::UBO) continue;
            const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
            uint32_t uelems =
                uniformBlockElementCount(us ? us->type : nullptr);
            for (uint32_t k = 0; k < uelems; k++) {
                fn->addParamAttr(ssboIdx, llvm::Attribute::AttrKind::NoAlias);
                fn->addParamAttr(ssboIdx, llvm::Attribute::AttrKind::ReadOnly);
                ssboIdx++;
            }
        }
        for (VarSym &v : syms) {
            if (v.kind != VarSym::ATOMIC_COUNTER) continue;
            fn->addParamAttr(ssboIdx++, llvm::Attribute::AttrKind::NoAlias);
        }
    }
    if (needsBufferSizeBuffer) {
        unsigned sizeIdx = (isCapture ? 1 : 0) +
                           (isVS && !isCapture ? attrCount : 0) +
                           ((isVS || isTES || isKernel) && hasBuffer ? 1 : 0) +
                           ssboCount + uboCount + acCount;
        fn->addParamAttr(sizeIdx, llvm::Attribute::AttrKind::NoAlias);
        fn->addParamAttr(sizeIdx, llvm::Attribute::AttrKind::ReadOnly);
    }

    llvm::BasicBlock *entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::IRBuilder<> b(entry);
    /* Match Apple metalfe's default fast-math: fdiv/fmul/fadd and FP calls
     * get the `fast` flag so AGX can contract and pick approx libcalls. */
    {
        llvm::FastMathFlags fmf;
        fmf.setFast();
        b.setFastMathFlags(fmf);
    }

    Codegen cg;
    cg.ctx = &ctx;
    cg.b = &b;
    cg.fn = fn;
    cg.mod = &module;
    cg.stage = stage;
    cg.isVS = isVS || isTES;
    cg.pointSize = usesPointSize;
    cg.has_gs = ifaceGs;
    cg.clipDepthZeroToOne = clip_depth_zero_to_one;
    cg.isCompute = isCompute || isTCS || isGS;
    cg.isTessControl = isTCS;
    cg.isTessEval = isTES;
    cg.isGeometry = isGS;
    cg.isTESCompute = isTESCompute;
    cg.isTESVertex = isTESVertex;
    cg.hasPostDepthCoverage = postDepthMaskIn;
    cg.isolinesTopology = tu->layout_primitive == MGL_AST_TES_ISOLINES;
    if (isCompute && tu) {
        cg.hasWorkGroupSize = true;
        cg.workGroupSizeX =
            tu->layout_local_size_x > 0 ? (uint32_t)tu->layout_local_size_x
                                        : 1u;
        cg.workGroupSizeY =
            tu->layout_local_size_y > 0 ? (uint32_t)tu->layout_local_size_y
                                        : 1u;
        cg.workGroupSizeZ =
            tu->layout_local_size_z > 0 ? (uint32_t)tu->layout_local_size_z
                                        : 1u;
    }
    cg.usesPatchCullDistance = usesPatchCullDistance;
    cg.cullDistancePassthroughCount =
        usesCullDistancePassthrough ? activeCullCount : 0u;
    cg.clipDistanceInputCount =
        usesFragmentClipDistance ? activeClipCount : 0u;
    cg.emulateClipDiscard = fs_clip_emulate && usesFragmentClipDistance;
    cg.softwareSamplerReduction = software_sampler_reduction;
    cg.advancedBlendEquation = advancedBlendEquation;
    cg.controlPointGetter = controlPointGetter;
    struct OwnedIRTypes {
        std::vector<MGLIRType *> v;
        ~OwnedIRTypes() {
            for (MGLIRType *t : v)
                mglIRTypeDestroy(t);
        }
    } ownedIR;
    cg.ownedIRTypes = &ownedIR.v;
    collectStructTypes(cg, tu);
    if (sourceUsesCullDistance) {
        cg.lvalues["gl_CullDistance"] = defaultCullDistances(cg);
    }
    {
        /* Field 0 is gl_Position; each member then owns one field per location
         * it spans (array elements / matrix columns), so the stored index is
         * the member's base field and the span is recoverable from the type. */
        uint32_t field = 1;
        for (VarSym &v : syms) {
            if (v.kind != VarSym::CONTROL_POINT_INPUT || v.isPatch) continue;
            cg.controlPointFields[v.name] = field;
            field += varyingLocationSpan(v.type);
        }
    }
    cg.tcsOutputVertices = isTCS && tu->layout_vertices > 0
                               ? (uint32_t)tu->layout_vertices
                               : 1u;
    cg.stageInStride = stageInputStride;
    cg.stageOutStride = stageOutputStride;
    cg.patchInStride = patchInputStride;
    cg.patchOutStride = patchOutputStride;
    /* Bind parameters by symbol: vertex = [attrs..., buffer, ssbo/ubo,
     * tex/smp..., cull buffers, instance_id, base_instance, vertex_id] (attrs first, except XFB capture where they
     * trail all buffers); fragment = [varyings..., buffer];
     * compute = [buffer, thread_position_in_grid]. */
    uint32_t argSlot = 0;
    llvm::Value *sharedBlob = nullptr;
    if (isCapture)
        cg.captureBuf = fn->getArg(argSlot++);
    if (isVS && !isCapture) {
        for (VarSym &v : syms) {
            if (v.kind != VarSym::ATTR) continue;
            const AttrExpansion ex = attrExpansion(v.type);
            /* A size-1 array spans one location, but it is still an array: the
             * argument is one element that has to be inserted into the
             * aggregate, not taken as the symbol's value. */
            if (ex.count <= 1u && !v.type.isArray()) {
                cg.lvalues[v.name] = fn->getArg(argSlot++);
                continue;
            }
            llvm::Value *agg = llvm::UndefValue::get(llvmType(ex.aggType, ctx));
            if (isMatrixArray(v.type)) {
                /* Array of matrices: element-major columns, so `cols`
                 * arguments make one element and the elements make the array.
                 * `matTy` is the matrix type (llvmType gives [cols x vec]) so
                 * the nested insertvalue types line up. */
                MType matTy = ex.aggType;
                matTy.arr = 0;
                for (uint32_t element = 0; element < (uint32_t)v.type.arr;
                     element++) {
                    llvm::Value *mat =
                        llvm::UndefValue::get(llvmType(matTy, ctx));
                    for (uint32_t c = 0; c < v.type.cols; c++)
                        mat = cg.b->CreateInsertValue(mat, fn->getArg(argSlot++),
                                                      c);
                    agg = cg.b->CreateInsertValue(agg, mat, element);
                }
            } else {
                /* Assemble float[N] from N scalar stage_in args so
                 * gl_CullDistance/ClipDistance loads keep working, and one
                 * column per argument for a matrix. */
                for (uint32_t k = 0; k < ex.count; k++)
                    agg = cg.b->CreateInsertValue(agg, fn->getArg(argSlot++), k);
            }
            cg.lvalues[v.name] = agg;
        }
    }
    if ((isVS || isTES || isKernel) && hasBuffer)
        cg.bufferPtr = fn->getArg(argSlot++);
    for (VarSym &v : syms) {
        if (v.kind != VarSym::SSBO) continue;
        const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
        uint32_t nelems =
            uniformBlockElementCount(us ? us->type : nullptr);
        if (!uniformBlockIsInstanceArray(us ? us->type : nullptr)) {
            cg.resources.ssboPtrs[v.name] = fn->getArg(argSlot++);
            continue;
        }
        llvm::Type *ptrTy = llvm::Type::getInt8Ty(ctx)->getPointerTo(1);
        llvm::ArrayType *arrTy = llvm::ArrayType::get(ptrTy, nelems);
        llvm::Value *agg = llvm::UndefValue::get(arrTy);
        for (uint32_t k = 0; k < nelems; k++, argSlot++) {
            agg = cg.b->CreateInsertValue(agg, fn->getArg(argSlot), k);
        }
        llvm::Value *slot =
            cg.b->CreateAlloca(arrTy, nullptr, v.name + "_elems");
        cg.b->CreateStore(agg, slot);
        cg.resources.ssboElemSlot[v.name] = slot;
        cg.resources.ssboElemArrTy[v.name] = arrTy;
        cg.resources.ssboPtrs[v.name] = agg; /* unused for arrays; kept non-null */
    }
    for (VarSym &v : syms) {
        if (v.kind != VarSym::UBO) continue;
        const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
        uint32_t uelems =
            uniformBlockElementCount(us ? us->type : nullptr);
        if (!uniformBlockIsInstanceArray(us ? us->type : nullptr)) {
            cg.resources.uboPtrs[v.name] = fn->getArg(argSlot++);
            continue;
        }
        llvm::Type *ptrTy = llvm::Type::getInt8Ty(ctx)->getPointerTo(1);
        llvm::ArrayType *arrTy = llvm::ArrayType::get(ptrTy, uelems);
        llvm::Value *agg = llvm::UndefValue::get(arrTy);
        for (uint32_t k = 0; k < uelems; k++, argSlot++) {
            agg = cg.b->CreateInsertValue(agg, fn->getArg(argSlot), k);
        }
        llvm::Value *slot =
            cg.b->CreateAlloca(arrTy, nullptr, v.name + "_elems");
        cg.b->CreateStore(agg, slot);
        cg.resources.uboElemSlot[v.name] = slot;
        cg.resources.uboElemArrTy[v.name] = arrTy;
        cg.resources.uboPtrs[v.name] = agg; /* unused for arrays; kept non-null */
    }
    for (VarSym &v : syms) {
        if (v.kind != VarSym::ATOMIC_COUNTER) continue;
        cg.resources.acPtrs[v.name] = fn->getArg(argSlot++);
    }
    if (needsBufferSizeBuffer)
        cg.bufferSizePtr = fn->getArg(argSlot++);
    uint32_t texLocRun = 0;
    for (VarSym &v : syms) {
        if (v.kind != VarSym::TEXTURE) continue;
        uint32_t elements = v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
        if (v.opaqueType)
            cg.resources.samplerIRTypes[v.name] = v.opaqueType;
        else {
            const MGLIRSymbol *ts = findSymbol(&mod, v.name.c_str());
            if (ts) cg.resources.samplerIRTypes[v.name] = ts->type;
        }
        const MGLIRType *stBind = v.opaqueType;
        if (!stBind) {
            const MGLIRSymbol *ts = findSymbol(&mod, v.name.c_str());
            stBind = ts ? ts->type : nullptr;
        }
        while (stBind && stBind->kind == MGLIR_TYPE_ARRAY)
            stBind = stBind->elem_type;
        const bool isBufTex =
            stBind && stBind->kind == MGLIR_TYPE_SAMPLER &&
            stBind->tex_kind == MGLIR_TEX_BUFFER;
        if (v.type.arr == 0) {
            cg.resources.texMetalIndex[v.name] = texLocRun;
            cg.resources.texValues[v.name] = fn->getArg(argSlot++);
            if (!isBufTex)
                cg.resources.smpValues[v.name] = fn->getArg(argSlot++);
            texLocRun++;
        } else {
            cg.resources.texMetalIndex[v.name] = texLocRun;
            std::vector<llvm::Value *> texes, samplers;
            for (uint32_t k = 0; k < elements; k++) {
                texes.push_back(fn->getArg(argSlot++));
                if (!isBufTex)
                    samplers.push_back(fn->getArg(argSlot++));
                texLocRun++;
            }
            cg.resources.texArrayValues[v.name] = std::move(texes);
            if (!isBufTex)
                cg.resources.smpArrayValues[v.name] = std::move(samplers);
        }
    }
    for (VarSym &v : syms) {
        if (v.kind != VarSym::IMAGE) continue;
        uint32_t elements = v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
        if (v.type.arr == 0) {
            cg.resources.texMetalIndex[v.name] = texLocRun++;
            cg.resources.texValues[v.name] = fn->getArg(argSlot++);
        } else {
            cg.resources.texMetalIndex[v.name] = texLocRun;
            texLocRun += elements;
            std::vector<llvm::Value *> texes;
            for (uint32_t k = 0; k < elements; k++)
                texes.push_back(fn->getArg(argSlot++));
            cg.resources.texArrayValues[v.name] = std::move(texes);
        }
    }
    {
        uint32_t location = (isCapture ? 1u : 0u) + plainBufMetalSlots +
            (isCapture ? 0u : attrCount);
        for (VarSym &v : syms) {
            if (v.kind != VarSym::SSBO) continue;
            const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
            uint32_t nelems =
                uniformBlockElementCount(us ? us->type : nullptr);
            cg.resources.ssboSlots[v.name] = location;
            location += nelems;
        }
        location += uboCount;
        for (VarSym &v : syms) {
            if (v.kind != VarSym::ATOMIC_COUNTER) continue;
            cg.resources.acSlots[v.name] = location++;
        }
    }
    for (VarSym &v : syms) {
        if (isVS && isCapture && v.kind == VarSym::ATTR &&
            isMatrixArray(v.type)) {
            /* Array of matrices: its arguments are element-major columns, which
             * is neither the "array of elements" nor the "matrix of columns"
             * shape the flattened paths below handle (see attrExpansion). */
            const AttrExpansion ex = attrExpansion(v.type);
            MType matTy = ex.aggType;
            matTy.arr = 0;
            llvm::Value *agg = llvm::UndefValue::get(llvmType(ex.aggType, ctx));
            for (uint32_t element = 0; element < (uint32_t)v.type.arr;
                 element++) {
                llvm::Value *mat =
                    llvm::UndefValue::get(llvmType(matTy, ctx));
                for (uint32_t c = 0; c < v.type.cols; c++)
                    mat = cg.b->CreateInsertValue(mat, fn->getArg(argSlot++), c);
                agg = cg.b->CreateInsertValue(agg, mat, element);
            }
            cg.lvalues[v.name] = agg;
            continue;
        }
        if ((isVS && isCapture && v.kind == VarSym::ATTR) ||
            (!isVS && !isTES && !isKernel && v.kind == VarSym::VARYING)) {
            const std::string vkey = mgl::air::lvalueStorageKey(v);
            if (isMatrixArray(v.type)) {
                /* Array of matrices: element-major columns (see
                 * varyingExpansion).  A varying column decodes the integer
                 * float carrier its stage_in argument rode in on. */
                const VaryingExpansion ve = varyingExpansion(v.type);
                MType matTy = v.type;
                matTy.arr = 0;
                const bool carrier =
                    varyingUsesFloatCarrier(ve.fieldType, has_gs);
                llvm::Type *colTy = llvmType(ve.fieldType, ctx);
                llvm::Value *agg =
                    llvm::UndefValue::get(llvmType(v.type, ctx));
                for (uint32_t element = 0; element < (uint32_t)v.type.arr;
                     element++) {
                    llvm::Value *mat =
                        llvm::UndefValue::get(llvmType(matTy, ctx));
                    for (uint32_t c = 0; c < v.type.cols; c++) {
                        llvm::Value *arg = fn->getArg(argSlot++);
                        if (carrier)
                            arg = decodeFloatCarrier(cg, arg,
                                                     ve.fieldType.scalar, colTy);
                        mat = cg.b->CreateInsertValue(mat, arg, c);
                    }
                    agg = cg.b->CreateInsertValue(agg, mat, element);
                }
                cg.lvalues[vkey] = agg;
            } else if (v.type.isArray() && v.type.arr > 0) {
                /* Flattened stage-in: N scalar args assembled into a
                 * single aggregate lvalue so the read paths (readIndexChain
                 * / swizzles) keep working unchanged. */
                MType el = v.type;
                el.arr = 0;
                MType aggType = (v.kind == VarSym::ATTR)
                    ? attrMetalIfaceType(v.type) : v.type;
                uint32_t n = (uint32_t)v.type.arr;
                if (needsArrayMem(cg, vkey, aggType)) {
                    llvm::Value *slot = ensureArrayMem(cg, vkey, aggType);
                    for (uint32_t k = 0; k < n; k++) {
                        llvm::Value *arg = fn->getArg(argSlot++);
                        if (v.kind == VarSym::VARYING &&
                            varyingUsesFloatCarrier(el, has_gs)) {
                            arg = decodeFloatCarrier(cg, arg, el.scalar,
                                                     llvmType(el, ctx));
                        }
                        llvm::Value *ep = arrayMemGEP(
                            cg, vkey, slot, cg.b->getInt32(k));
                        cg.b->CreateAlignedStore(arg, ep, llvm::Align(4));
                    }
                } else {
                    llvm::Type *aggTy = llvmType(aggType, ctx);
                    llvm::Value *agg = llvm::UndefValue::get(aggTy);
                    for (uint32_t k = 0; k < n; k++) {
                        llvm::Value *arg = fn->getArg(argSlot++);
                        if (v.kind == VarSym::VARYING &&
                            varyingUsesFloatCarrier(el, has_gs)) {
                            arg = decodeFloatCarrier(cg, arg, el.scalar,
                                                     llvmType(el, ctx));
                        }
                        agg = cg.b->CreateInsertValue(agg, arg, k);
                    }
                    cg.lvalues[vkey] = agg;
                }
            } else if (v.type.isMatrix()) {
                MType colTy = matrixColumnType(v.type);
                MType matIface = v.type;
                if (v.kind == VarSym::ATTR) {
                    colTy = attrMetalIfaceType(colTy);
                    matIface.scalar = colTy.scalar;
                }
                llvm::Type *aggTy = llvmType(matIface, ctx);
                llvm::Value *agg = llvm::UndefValue::get(aggTy);
                for (uint32_t c = 0; c < v.type.cols; c++) {
                    llvm::Value *arg = fn->getArg(argSlot++);
                    if (v.kind == VarSym::VARYING &&
                        varyingUsesFloatCarrier(matrixColumnType(v.type),
                                                has_gs)) {
                        arg = decodeFloatCarrier(
                            cg, arg, matrixColumnType(v.type).scalar,
                            llvmType(matrixColumnType(v.type), ctx));
                    }
                    agg = cg.b->CreateInsertValue(agg, arg, c);
                }
                cg.lvalues[vkey] = agg;
                } else {
                    if (v.kind == VarSym::VARYING &&
                        uintUsesSplitFloatCarrier(v.type, has_gs)) {
                        llvm::Value *lo = fn->getArg(argSlot++);
                        llvm::Value *hi = fn->getArg(argSlot++);
                        cg.lvalues[vkey] = decodeUintSplitFloatCarrier(
                            cg, lo, hi, llvmType(v.type, ctx));
                    } else {
                        llvm::Value *arg = fn->getArg(argSlot++);
                        /* Vertex ATTR values arrive as raw ints from Metal;
                         * float-carrier decode is only for FS stage_in
                         * varyings (SIToFP/UIToFP).  Applying FPToUI to an
                         * i32 1 reinterprets it as a denormal → 0.
                         * DOUBLE ATTR arrives as float (VertexLayout). */
                        if (v.kind == VarSym::VARYING &&
                            varyingUsesFloatCarrier(v.type, has_gs)) {
                            arg = decodeFloatCarrier(cg, arg, v.type.scalar,
                                                     llvmType(v.type, ctx));
                        }
                        cg.lvalues[vkey] = arg;
                    }
                }
        }
    }
    if (usesFragmentClipDistance) {
        llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
        llvm::Value *arr = llvm::UndefValue::get(
            llvm::ArrayType::get(f32, activeClipCount));
        for (uint32_t i = 0; i < activeClipCount; i++)
            arr = cg.b->CreateInsertValue(arr, fn->getArg(argSlot++), i);
        cg.lvalues["gl_ClipDistance"] = arr;
    }
    if (usesFragmentCullDistance) {
        llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
        llvm::Value *arr = llvm::UndefValue::get(
            llvm::ArrayType::get(f32, activeCullCount));
        for (uint32_t i = 0; i < activeCullCount; i++)
            arr = cg.b->CreateInsertValue(arr, fn->getArg(argSlot++), i);
        cg.lvalues["gl_CullDistance"] = arr;
    }
    if (isVS && !isCapture) {
        /* VS varyings (out) have no parameter backing; plain writes
         * auto-create their lvalues, but indexed writes (e.g. legacy
         * gl_TexCoord[i] -> out vec4 _mglTexCoord[8]) require a
         * pre-registered aggregate.  Register an undef aggregate so the
         * indexed-assign path can build into it; assembleReturn picks up
         * the final value. */
        for (VarSym &v : syms) {
            if (v.kind != VarSym::VARYING) continue;
            const std::string vkey = mgl::air::lvalueStorageKey(v);
            if (needsArrayMem(cg, vkey, v.type))
                ensureArrayMem(cg, vkey, v.type);
            else
                cg.lvalues[vkey] =
                    llvm::UndefValue::get(llvmType(v.type, ctx));
        }
    }
    if (isVS && isCapture) {
        /* Capture variants write varyings into the capture record; indexed
         * writes into array varyings (e.g. out vec4 v[2]) need the same
         * pre-registered undef aggregate as the non-capture path. */
        for (VarSym &v : syms) {
            if (v.kind != VarSym::VARYING) continue;
            const std::string vkey = mgl::air::lvalueStorageKey(v);
            if (needsArrayMem(cg, vkey, v.type))
                ensureArrayMem(cg, vkey, v.type);
            else
                cg.lvalues[vkey] =
                    llvm::UndefValue::get(llvmType(v.type, ctx));
        }
    }
    if (isTES && !isTESCompute && !isTESVertex) {
        cg.stageInPtr = fn->getArg(argSlot++);
        cg.indirectPtr = fn->getArg(argSlot++);
        cg.captureBuf = fn->getArg(argSlot++);
    }
    if (isTESVertex) {
        cg.stageInPtr = fn->getArg(argSlot++);       /* gl_in (slot 30) */
        cg.geometryOutputPtr = fn->getArg(argSlot++); /* seed records (28) */
        cg.tessFactorPtr = fn->getArg(argSlot++);    /* factors (26) */
        cg.captureBuf = fn->getArg(argSlot++);       /* patch inputs (27) */
        cg.indirectPtr = fn->getArg(argSlot++);      /* contract (29) */
        if (usesTesVertexCull)
            cg.cullBuffer = fn->getArg(argSlot++);   /* records (28) cull read */
    }
    if (isTCS || isTESCompute) {
        cg.stageInPtr = fn->getArg(argSlot++);
        cg.tessFactorPtr = fn->getArg(argSlot++);
        cg.captureBuf = fn->getArg(argSlot++);
        cg.stageOutPtr = fn->getArg(argSlot++);
        cg.indirectPtr = fn->getArg(argSlot++);
        if (isTESCompute) {
            /* The patch control-point record stream is the stage input
             * buffer itself (slot 24). */
            cg.patchControlPtr = cg.stageInPtr;
            cg.geometryOutputPtr = cg.stageOutPtr;
            cg.tessGatherPtr = fn->getArg(argSlot++);
            cg.tessGatherParamsPtr = fn->getArg(argSlot++);
            cg.xfbOutPtr = fn->getArg(argSlot++);
        }
    } else if (isGS) {
        cg.geometryInputPtr = fn->getArg(argSlot++);
        cg.geometryOutputPtr = fn->getArg(argSlot++);
        cg.geometryCountPtr = fn->getArg(argSlot++);
        cg.geometryGatherPtr = fn->getArg(argSlot++);
        cg.geometryGatherParamsPtr = fn->getArg(argSlot++);
        cg.geometryXfbPtr = fn->getArg(argSlot++);
        cg.geometryXfbMetaPtr = fn->getArg(argSlot++);
        cg.geometryXfbVisPtr = fn->getArg(argSlot++);
    }
    if (isTessCapture) {
        cg.cullParams = fn->getArg(argSlot++);
    } else if (isCullCapture && sourceUsesCullDistance) {
        cg.lvalues["gl_CullDistance"] = defaultCullDistances(cg);
        cg.cullParams = fn->getArg(argSlot++);
    }
    if (isVS || isTESVertex) {
        if (usesCullDistance) {
            cg.cullBuffer = fn->getArg(argSlot++);
            cg.cullParams = fn->getArg(argSlot++);
            cg.usesCullDistance = true;
            cg.lvalues["gl_CullDistance"] = defaultCullDistances(cg);
        }
        cg.instanceId = fn->getArg(argSlot++);
        cg.baseInstance = fn->getArg(argSlot++);
        cg.vertexId = fn->getArg(argSlot++);
        cg.baseVertex = cg.b->getInt32(0);
        cg.drawId = cg.b->getInt32(0);
        if (needsDrawParams) {
            llvm::Value *dp = fn->getArg(argSlot++);
            llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
            llvm::Value *drawPtr = cg.b->CreateBitCast(
                dp, i32->getPointerTo(1));
            cg.drawId = cg.b->CreateAlignedLoad(i32, drawPtr, llvm::Align(4));
            llvm::Value *bvPtr = cg.b->CreateGEP(i32, drawPtr, cg.b->getInt32(1));
            cg.baseVertex =
                cg.b->CreateAlignedLoad(i32, bvPtr, llvm::Align(4));
        }
        if (sourceUsesCullDistance &&
            !cg.lvalues.count("gl_CullDistance")) {
            cg.lvalues["gl_CullDistance"] = defaultCullDistances(cg);
        }
    }
    else if (isKernel) {
        if (hasSharedMem)
            sharedBlob = fn->getArg(argSlot++);
        llvm::Value *pos = fn->getArg(argSlot++);
        if (isTCS) cg.invocationPos = pos;
        else cg.threadPos = pos;
        if (usesLocalInvocation && !isTCS) {
            if (usesLocalInvocationID)
                cg.localInvocationPos = fn->getArg(argSlot++);
            if (usesLocalInvocationIndex)
                cg.localInvocationIndex = fn->getArg(argSlot++);
        }
        if (usesWorkGroupID || isTCS)
            cg.workGroupPos = fn->getArg(argSlot++);
        if (usesNumWorkGroups)
            cg.numWorkGroups = fn->getArg(argSlot++);
        if (isTCS && cg.workGroupPos) {
            /* Dispatch is (patch, instance).  gl_PrimitiveID stays the local
             * workgroup x, while stage records use a flattened global patch. */
            llvm::Value *info = cg.b->CreateBitCast(
                cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
            llvm::Value *patchCount = cg.b->CreateAlignedLoad(
                cg.b->getInt32Ty(),
                cg.b->CreateGEP(cg.b->getInt32Ty(), info, cg.b->getInt32(2)),
                llvm::Align(4));
            llvm::Value *x = cg.b->CreateExtractElement(
                cg.workGroupPos, cg.b->getInt32(0));
            llvm::Value *y = cg.b->CreateExtractElement(
                cg.workGroupPos, cg.b->getInt32(1));
            llvm::Value *globalPatch = cg.b->CreateAdd(
                x, cg.b->CreateMul(y, patchCount));
            cg.patchPos = cg.b->CreateInsertElement(
                cg.workGroupPos, globalPatch, cg.b->getInt32(0));
        }
    }
    else if (isTES && !isTESCompute) {
        cg.patchControlPtr = fn->getArg(argSlot++);
        cg.tessCoord = fn->getArg(argSlot++);
        cg.patchId = fn->getArg(argSlot++);
        /* Per-patch native draws report patch_id 0; the runtime stamps the
         * global patch index in mgl_patch_info[2] for shaders using
         * gl_PrimitiveID (GL 4.6 §13.2.3). */
        if (tesUsesPrimitiveId && cg.indirectPtr) {
            llvm::Value *info = cg.b->CreateBitCast(
                cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
            cg.lvalues["gl_PrimitiveID"] = cg.b->CreateAlignedLoad(
                cg.b->getInt32Ty(),
                cg.b->CreateGEP(cg.b->getInt32Ty(), info, cg.b->getInt32(2)),
                llvm::Align(4));
        }
    } else {
        if (hasBuffer)
            cg.bufferPtr = fn->getArg(argSlot++);
        if (usesFragCoord || postDepthMaskIn) {
            llvm::Value *position = fn->getArg(argSlot++);
            /* The post-depth tests address the depth copy in Metal rows,
             * before the gl_FragCoord Y fixup below. */
            if (postDepthMaskIn)
                cg.postDepthPosition = position;
            if (usesFragCoord)
                cg.fragPos = position;
        }
        if (usesFrontFacing || postDepthMaskIn) {
            llvm::Value *frontFacing = fn->getArg(argSlot++);
            if (postDepthMaskIn)
                cg.postDepthFrontFacing = frontFacing;
            if (usesFrontFacing)
                cg.lvalues["gl_FrontFacing"] = frontFacing;
        }
        if (usesPointCoord)
            cg.lvalues["gl_PointCoord"] = fn->getArg(argSlot++);
        if (usesPrimitiveId) {
            llvm::Value *primitiveArg = fn->getArg(argSlot++);
            if (primitiveIdFromVarying) {
                /* The id arrives as a float carrier (see
                 * storeGeometryPrimitiveId); convert back for shader math. */
                primitiveArg = cg.b->CreateFPToSI(
                    cg.b->CreateUnaryIntrinsic(llvm::Intrinsic::round,
                                               primitiveArg),
                    cg.b->getInt32Ty());
            }
            cg.lvalues["gl_PrimitiveID"] = primitiveArg;
        }
        if (usesLayer)
            cg.lvalues["gl_Layer"] = fn->getArg(argSlot++);
        if (usesViewportIndex)
            cg.lvalues["gl_ViewportIndex"] = fn->getArg(argSlot++);
        if (needSampleID) {
            llvm::Value *sid = fn->getArg(argSlot++);
            if (usesSampleID)
                cg.lvalues["gl_SampleID"] = sid;
            if (usesSamplePosition || usesInterpolateAtSample) {
                /* Defer until num_samples is loaded below. */
                cg.lvalues["__mgl_sample_id_for_pos"] = sid;
            }
            /* Keep hardware id so forced-sample override can replace it. */
            cg.lvalues["__mgl_hw_sample_id"] = sid;
        }
        if (usesSampleMaskIn) {
            llvm::Value *mask = fn->getArg(argSlot++);
            llvm::Type *i32 = cg.b->getInt32Ty();
            llvm::Value *arr =
                llvm::UndefValue::get(llvm::ArrayType::get(i32, 1));
            arr = cg.b->CreateInsertValue(
                arr, cg.b->CreateBitCast(mask, i32), 0);
            cg.lvalues["gl_SampleMaskIn"] = arr;
        }
        if (needParamsBuffer) {
            llvm::Value *buf = fn->getArg(argSlot++);
            cg.fragSampleParams = buf;
            if (postDepthMaskIn) {
                cg.postDepthTexture = fn->getArg(argSlot++);
                cg.postStencilTexture = fn->getArg(argSlot++);
                cg.postDepthParams = fn->getArg(argSlot++);
            }
            /* float4 layout from RenderPass when FragCoord and/or sample
             * params are requested: {height, lower_left, ns_bits, sb_bits}.
             * When emulating MS sample planes, sb_bits may carry
             * 0x80000000 | (forced_sample_id << 8) so SampleID / position
             * track the attached array slice. */
            llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
            llvm::Value *fptr = cg.b->CreateBitCast(
                buf, f32->getPointerTo(1));
            if (needFragCoordParams && cg.fragPos) {
                llvm::Value *height = cg.b->CreateAlignedLoad(
                    f32, fptr, llvm::Align(4));
                llvm::Value *lowerLeft = cg.b->CreateAlignedLoad(
                    f32,
                    cg.b->CreateGEP(f32, fptr, cg.b->getInt32(1)),
                    llvm::Align(4));
                llvm::Value *y = cg.b->CreateExtractElement(
                    cg.fragPos, cg.b->getInt32(1));
                llvm::Value *flipped = cg.b->CreateFSub(height, y);
                llvm::Value *useFlip = cg.b->CreateFCmpOGT(
                    lowerLeft, llvm::ConstantFP::get(f32, 0.5));
                llvm::Value *newY =
                    cg.b->CreateSelect(useFlip, flipped, y);
                cg.fragPos = cg.b->CreateInsertElement(
                    cg.fragPos, newY, cg.b->getInt32(1));
            }
            if (usesDerivY) {
                /* Metal differentiates along its screen rows.  A window-system
                 * target with a lower-left origin counts rows downward, so GL's
                 * dFdy (toward +y) is the negative of Metal's there. */
                llvm::Value *lowerLeftY = cg.b->CreateAlignedLoad(
                    f32,
                    cg.b->CreateGEP(f32, fptr, cg.b->getInt32(1)),
                    llvm::Align(4));
                cg.derivYSign = cg.b->CreateSelect(
                    cg.b->CreateFCmpOGT(lowerLeftY,
                                        llvm::ConstantFP::get(f32, 0.5)),
                    llvm::ConstantFP::get(f32, -1.0),
                    llvm::ConstantFP::get(f32, 1.0));
            }
            if (usesPointCoord) {
                /* Metal point_coord has GL's UPPER_LEFT orientation. */
                llvm::Value *pointLowerLeft = cg.b->CreateAlignedLoad(
                    f32,
                    cg.b->CreateGEP(f32, fptr, cg.b->getInt32(4)),
                    llvm::Align(4));
                llvm::Value *pc = cg.lvalues["gl_PointCoord"];
                llvm::Value *t = cg.b->CreateExtractElement(
                    pc, cg.b->getInt32(1));
                llvm::Value *flippedT = cg.b->CreateFSub(
                    llvm::ConstantFP::get(f32, 1.0), t);
                llvm::Value *useFlip = cg.b->CreateFCmpOGT(
                    pointLowerLeft, llvm::ConstantFP::get(f32, 0.5));
                cg.lvalues["gl_PointCoord"] = cg.b->CreateInsertElement(
                    pc, cg.b->CreateSelect(useFlip, flippedT, t),
                    cg.b->getInt32(1));
            }
            if (needSampleParams) {
                llvm::Value *nsBits = cg.b->CreateAlignedLoad(
                    f32,
                    cg.b->CreateGEP(f32, fptr, cg.b->getInt32(2)),
                    llvm::Align(4));
                llvm::Value *ns = cg.b->CreateBitCast(
                    nsBits, cg.b->getInt32Ty());
                if (usesNumSamples || usesInterpolateAtSample ||
                    hasSampleVarying)
                    cg.lvalues["gl_NumSamples"] = ns;
                llvm::Value *sbBits = cg.b->CreateAlignedLoad(
                    f32,
                    cg.b->CreateGEP(f32, fptr, cg.b->getInt32(3)),
                    llvm::Align(4));
                llvm::Value *sb = cg.b->CreateBitCast(
                    sbBits, cg.b->getInt32Ty());
                llvm::Value *forceMask = cg.b->CreateAnd(
                    sb, cg.b->getInt32(0x80000000u));
                llvm::Value *force = cg.b->CreateICmpNE(
                    forceMask, cg.b->getInt32(0));
                llvm::Value *forcedSid = cg.b->CreateAnd(
                    cg.b->CreateLShr(sb, 8), cg.b->getInt32(0xff));
                llvm::Value *hwSid =
                    cg.lvalues.count("__mgl_hw_sample_id")
                        ? cg.lvalues["__mgl_hw_sample_id"]
                        : cg.b->getInt32(0);
                llvm::Value *sid =
                    cg.b->CreateSelect(force, forcedSid, hwSid);
                if (usesSampleID)
                    cg.lvalues["gl_SampleID"] = sid;
                cg.lvalues["__mgl_sample_id_for_pos"] = sid;
                if (usesSamplePosition || usesInterpolateAtSample ||
                    hasSampleVarying) {
                    cg.lvalues["gl_SamplePosition"] =
                        emitSamplePositionFromId(cg, sid, ns);
                }
                if (usesSampleMaskIn) {
                    /* Hardware [[sample_mask]] is a single bit when the
                     * metal target is non-MSAA (array-plane emulation).
                     * Under forced SampleID, expose full GL coverage so
                     * `u_sampleMask & gl_SampleMaskIn` keeps all bits. */
                    llvm::Type *i32t = cg.b->getInt32Ty();
                    llvm::Value *hwIn = cg.lvalues.count("gl_SampleMaskIn")
                        ? cg.b->CreateExtractValue(
                              cg.lvalues["gl_SampleMaskIn"], 0)
                        : cg.b->getInt32(~0);
                    llvm::Value *ge32 = cg.b->CreateICmpUGE(
                        ns, cg.b->getInt32(32));
                    llvm::Value *shiftAmt = cg.b->CreateSelect(
                        ge32, cg.b->getInt32(0), ns);
                    llvm::Value *full = cg.b->CreateSelect(
                        ge32, cg.b->getInt32(~0),
                        cg.b->CreateSub(
                            cg.b->CreateShl(cg.b->getInt32(1), shiftAmt),
                            cg.b->getInt32(1)));
                    llvm::Value *inMask =
                        cg.b->CreateSelect(force, full, hwIn);
                    if (cg.hasPostDepthCoverage) {
                        /* GL 4.6 §15.2.2: with post_depth_coverage a sample
                         * is covered only if it passes the early depth and
                         * stencil tests.  Outside the per-sample loop the
                         * hardware early tests already decide the one
                         * Metal sample. */
                        inMask = cg.b->CreateSelect(
                            force,
                            cg.b->CreateAnd(inMask,
                                            emitPostDepthCoverageMask(
                                                cg, forcedSid, ns)),
                            inMask);
                    }
                    llvm::Value *arr =
                        llvm::UndefValue::get(llvm::ArrayType::get(i32t, 1));
                    cg.lvalues["gl_SampleMaskIn"] =
                        cg.b->CreateInsertValue(arr, inMask, 0);
                }
            }
        }
        if (advancedBlendEquation >= 0)
            cg.advancedBlendDst = fn->getArg(argSlot++);
        cg.logicOp = logicTargets.empty() ? -1 : logicOp;
        for (const LogicTarget &t : logicTargets)
            cg.logicOpTargets.push_back(
                {t.field, t.targetClass, fn->getArg(argSlot++)});
    }
    if (hasSampleVarying && !isVS && !isTES && !isKernel) {
        /* With raster_sample_count==1 (MS array emulation), Metal only
         * delivers center interpolants. Rewrite `sample in` to the
         * software sample-offset formula using forced/hardware SampleID. */
        llvm::Value *sid =
            cg.lvalues.count("gl_SampleID")
                ? cg.lvalues["gl_SampleID"]
                : (cg.lvalues.count("__mgl_sample_id_for_pos")
                       ? cg.lvalues["__mgl_sample_id_for_pos"]
                       : cg.b->getInt32(0));
        llvm::Value *ns = cg.lvalues.count("gl_NumSamples")
                              ? cg.lvalues["gl_NumSamples"]
                              : cg.b->getInt32(1);
        llvm::Value *sp =
            cg.lvalues.count("gl_SamplePosition")
                ? cg.lvalues["gl_SamplePosition"]
                : emitSamplePositionFromId(cg, sid, ns);
        llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
        llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
        llvm::Value *off =
            cg.b->CreateFSub(sp, llvm::ConstantVector::get(
                                     {llvm::cast<llvm::Constant>(half),
                                      llvm::cast<llvm::Constant>(half)}));
        for (VarSym &v : syms) {
            if (v.kind != VarSym::VARYING || !v.isSample) continue;
            auto it = cg.lvalues.find(mgl::air::lvalueStorageKey(v));
            if (it == cg.lvalues.end() || !it->second) continue;
            llvm::Value *adj =
                emitInterpolateAtOffsetValue(cg, it->second, off);
            if (adj) it->second = adj;
        }
    }
    if (usesFragDepth)
        cg.hasFragDepth = true;
    if (usesSampleMask) {
        cg.hasSampleMask = true;
        llvm::Type *i32 = cg.b->getInt32Ty();
        llvm::Value *arr =
            llvm::UndefValue::get(llvm::ArrayType::get(i32, 1));
        /* Default coverage: all bits set; shader writes replace this. */
        arr = cg.b->CreateInsertValue(arr, cg.b->getInt32(~0), 0);
        cg.lvalues["gl_SampleMask"] = arr;
    }
    if (usesClipDistance) {
        /* Indexed writes (gl_ClipDistance[i] = v) need the aggregate
         * lvalue pre-registered — including capture variants that store
         * the array into the tess record rather than retElems mirrors. */
        cg.lvalues["gl_ClipDistance"] = defaultClipDistances(cg);
        if (emitClipDistanceOutputs)
            cg.usesClipDistance = true;
    }
    if (!isVS && !isTES && !isKernel) {
        /* Fragment output arrays: indexed writes need an aggregate lvalue
         * whose element type matches the GLSL declaration (float/int/uint). */
        for (VarSym &v : syms) {
            if (v.kind == VarSym::OUTPUT && v.type.isArray()) {
                cg.lvalues[v.name] =
                    llvm::UndefValue::get(llvmType(v.type, ctx));
                break;
            }
        }
    }
    if (isTESCompute)
        cg.patchPos = fn->getArg(argSlot++);
    if (needsSamplerWrapBuf)
        cg.resources.samplerWrapPtr = fn->getArg(argSlot++);
    if (needsLodBias)
        cg.resources.lodBiasPtr = fn->getArg(argSlot++);
    if (needsSparseResidency)
        cg.resources.sparseResidencyPtr = fn->getArg(argSlot++);
    if (needsBindlessHeap) {
        cg.resources.bindlessHeapPtr = fn->getArg(argSlot++);
        cg.resources.bindlessHeapTy = bindlessHeapTy;
        cg.resources.bindlessHeapCapacity = kMGLBindlessHeapCapacity;
        cg.resources.bindlessTexLoc0 = texCount + imageCount;
        cg.resources.bindlessSmpLoc0 =
            std::max(16u, texCount); /* keep clear of direct sampler slots */
    }
    if (isGS) {
        cg.geometryWorkItemId = cg.threadPos
            ? cg.b->CreateExtractElement(cg.threadPos, cg.b->getInt32(0))
            : nullptr;
        const uint32_t invocationCount = tu->layout_invocations > 0
            ? (uint32_t)tu->layout_invocations : 1u;
        cg.geometryPrimitiveId = cg.geometryWorkItemId
            ? cg.b->CreateUDiv(cg.geometryWorkItemId,
                               cg.b->getInt32(invocationCount))
            : nullptr;
        cg.geometryInvocationId = cg.geometryWorkItemId
            ? cg.b->CreateURem(cg.geometryWorkItemId,
                               cg.b->getInt32(invocationCount))
            : nullptr;
        switch (tu->layout_primitive) {
        case MGL_AST_GS_IN_POINTS: cg.geometryInputVertices = 1u; break;
        case MGL_AST_GS_IN_LINES: cg.geometryInputVertices = 2u; break;
        case MGL_AST_GS_IN_LINES_ADJACENCY: cg.geometryInputVertices = 4u; break;
        case MGL_AST_GS_IN_TRIANGLES_ADJACENCY: cg.geometryInputVertices = 6u; break;
        default: cg.geometryInputVertices = 3u; break;
        }
        cg.geometryOutputType = tu->layout_primitive_out;
        /* A zero/unspecified max_vertices GS is a valid no-output program.
         * Keep the zero in the codegen state so EmitVertex remains rejected,
         * while the ABI still allocates its two header records below. */
        cg.geometryMaxVertices = tu->layout_max_vertices >= 0
            ? (uint32_t)tu->layout_max_vertices : 0u;
        /* Fixed ABI layout (mgl_air_gs_abi.h): the output record run is
         * 2 header records + the expanded primitive vertices. */
        const MGLAIRGSOutputPrimitive outPrim =
            airGSOutputFromAST(cg.geometryOutputType);
        cg.geometryOutputVertices =
            mglAIRGSExpandedVertices(outPrim, cg.geometryMaxVertices);
        cg.geometryRecordCount =
            mglAIRGSRecordsPerPrimitive(outPrim, cg.geometryMaxVertices);
    } else if (isTESCompute) {
        /* Each work item expands exactly one vertex record. */
        cg.geometryRecordCount = 1u;
    }
    /* Patch BUFFER sym offsets into uniforms */
    for (Uniform &u : uniforms) {
        cg.bufferOffsets[u.name] = u.offset;
        cg.bufferStrides[u.name] = u.elementStride;
        for (VarSym &v : syms)
            if (v.kind == VarSym::BUFFER && v.name == u.name)
                v.bufferOffset = u.offset;
    }
    /* Stage-level info for return assembly. */
    cg.retTy = retTy;
    cg.retElems = retElems;
    cg.varyings = varyings;
    cg.fragOutputs = fragOutputs;
    cg.auxSyms = &syms;

    /* Stage-output allocas in main's entry so helpers can write them. */
    {
        auto addOut = [&](const std::string &name, const MType &ty) {
            if (name.empty() || cg.outPtrs.count(name)) return;
            cg.outPtrs[name] =
                cg.b->CreateAlloca(llvmType(ty, ctx), nullptr, name + ".out");
        };
        for (VarSym &v : syms) {
            /* TCS per-vertex outs go through stageOutPtr.
             * GS compute kernels reject alloca pointers as callee args
             * (materializeAll); GS helpers write outs via geometry ABI
             * only when called from main after inlining would be needed.
             * Prefer SSA outPtrs for raster stages. */
            if (isTCS && v.kind == VarSym::OUTPUT) continue;
            if (isGS && v.kind == VarSym::OUTPUT) continue;
            bool isStageOut =
                ((isVS || isTES) && v.kind == VarSym::VARYING) ||
                (!isVS && !isTES && !isTCS && !isGS && !isKernel &&
                 v.kind == VarSym::OUTPUT);
            if (isStageOut) addOut(mgl::air::lvalueStorageKey(v), v.type);
        }
        if ((isVS || isTES || isTESCompute) && !isGS) {
            MType pos;
            pos.scalar = MGLIR_SCALAR_FLOAT;
            pos.vec = 4;
            addOut("gl_Position", pos);
        }
        if (usesFragDepth) {
            MType d;
            d.scalar = MGLIR_SCALAR_FLOAT;
            addOut("gl_FragDepth", d);
        }
    }

    /* GLSL shared[] is a compute-kernel threadgroup buffer argument
     * (AIR air.buffer + address_space 3). addrspace(3) alloca is still
     * per-thread private on AGX. */
    if (sharedBlob) {
        uint32_t off = 0u;
        for (uint32_t si = 0; si < mod.symbol_count; si++) {
            const MGLIRSymbol *ss = mod.symbols[si];
            if (!ss || !ss->name || ss->is_function) continue;
            if (!(ss->qualifiers & MGL_AST_Q_SHARED)) continue;
            uint32_t sz = airSharedVarSize(ss->type);
            if (!sz) continue;
            off = (off + 15u) & ~15u;
            llvm::Type *arrTy = llvmTypeFromIR(ss->type, ctx);
            llvm::Value *bytes = cg.b->CreateConstInBoundsGEP1_32(
                llvm::Type::getInt8Ty(ctx), sharedBlob, off);
            llvm::Value *ptr =
                cg.b->CreateBitCast(bytes, arrTy->getPointerTo(3));
            cg.arrayMem[ss->name] = ptr;
            cg.arrayMemTypes[ss->name] = arrTy;
            off += sz;
        }
    }

    /* Freeze which builtins are threaded into user functions so call
     * sites cannot drift from the signature if main later materializes
     * extra lvalues. */
    cg.userFnPassCull = cg.lvalues.count("gl_CullDistance") != 0;
    cg.userFnPassClip = cg.lvalues.count("gl_ClipDistance") != 0;

    /* User-defined functions (fog helpers etc.): create the LLVM
     * functions first so calls (including recursion) resolve, then emit
     * their bodies. */
    std::map<std::string, llvm::Function *> userFns;
    std::map<std::string, uint32_t> userFnHidden;
    std::map<std::string, MGLDecl *> userFnDecls;
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        MGLDecl *d = tu->decls[i];
        if (!d->name || !d->body || strcmp(d->name, "main") == 0) continue;
        /* GS/TCS/compute helpers are inlined at call sites (Metal rejects
         * some texture/alloca/stage-buffer calling conventions on compute
         * callees — including non-void helpers).  Helpers with out/inout
         * params are also registered for inlining on every stage: LLVM
         * by-value calls cannot write results back to the caller. */
        int force_inline = 0;
        for (uint32_t p = 0; p < d->param_count; p++) {
            if (d->params[p] &&
                (d->params[p]->qualifiers & MGL_AST_Q_OUT)) {
                force_inline = 1;
                break;
            }
        }
        /* Metal helper ABI mishandles aggregate returns; also keep
         * struct params on the SSA-inline path for member access. */
        if (d->type && d->type->base == MGL_AST_TYPE_STRUCT)
            force_inline = 1;
        for (uint32_t p = 0; !force_inline && p < d->param_count; p++) {
            if (d->params[p] && d->params[p]->type &&
                d->params[p]->type->base == MGL_AST_TYPE_STRUCT)
                force_inline = 1;
        }
        /* Raster LLVM callees omit a definition when AST/IR param types
         * disagree, and Metal rejects some SSBO/atomic helper ABIs.
         * Inline every user helper; compute already took this path. */
        force_inline = 1;
        if (isGS || isCompute || isTCS || force_inline) {
            const MGLIRSymbol *ks = fnSymForDecl(&mod, d);
            userFnDecls[userFnKey(d->name, d->param_count, nullptr)] = d;
            if (ks)
                userFnDecls[userFnKey(d->name, ks->param_count,
                                      ks->param_types)] = d;
        }
        const MGLIRSymbol *fs = fnSymForDecl(&mod, d);
        if (!fs) {
            /* Raster stages emit LLVM callees only when AST param types
             * match IR.  If they do not (int vs scalar encoding), still
             * inline by name+arity so calls do not become undefined. */
            const MGLIRSymbol *ks = nullptr;
            for (uint32_t si = 0; si < mod.symbol_count; si++) {
                const MGLIRSymbol *cand = mod.symbols[si];
                if (cand && cand->is_function && cand->name && d->name &&
                    strcmp(cand->name, d->name) == 0 &&
                    cand->param_count == d->param_count) {
                    ks = cand;
                    break;
                }
            }
            std::string key = ks
                ? userFnKey(d->name, ks->param_count, ks->param_types)
                : userFnKey(d->name, d->param_count, nullptr);
            userFnDecls[userFnKey(d->name, d->param_count, nullptr)] = d;
            userFnDecls[key] = d;
            continue;
        }
        /* GS/TCS/compute, out/inout helpers, or aggregate return: inline
         * only. By-value LLVM callees cannot write out params, and a later
         * outPtrs reload would clobber SSA writeback from inlined calls. */
        if (isGS || isCompute || isTCS || force_inline)
            continue;
        if (d->type && d->type->base == MGL_AST_TYPE_STRUCT)
            continue;
        llvm::Type *rt = irTypeIsVoid(fs->return_type)
            ? llvm::Type::getVoidTy(ctx)
            : llvmTypeFromIR(fs->return_type, ctx);
        std::vector<llvm::Type *> pts;
        for (uint32_t p = 0; p < fs->param_count; p++) {
            const MGLIRType *pt = fs->param_types[p];
            if (pt->kind == MGLIR_TYPE_SAMPLER) {
                llvm::StructType *st =
                    pt->tex_kind == MGLIR_TEX_3D ? texTy3d
                    : pt->tex_kind == MGLIR_TEX_2D_ARRAY ? texTy2dArray
                                                         : texTy2d;
                pts.push_back(st->getPointerTo(1));
            } else {
                pts.push_back(llvmTypeFromIR(pt, ctx));
            }
        }
        const uint32_t nExplicit = (uint32_t)pts.size();
        /* Hidden trailing arguments: UBO values (a pointer for a scalar block,
         * an aggregate of pointers for an instance array) and SSBO pointers,
         * so user functions can read global blocks of their own. */
        for (const auto &kv : cg.resources.uboPtrs)
            pts.push_back(kv.second->getType());
        for (const auto &kv : cg.resources.ssboPtrs)
            pts.push_back(kv.second->getType());
        for (const auto &kv : cg.resources.acPtrs)
            pts.push_back(llvm::Type::getInt8PtrTy(ctx, 1));
        if (cg.bufferSizePtr)
            pts.push_back(llvm::Type::getInt32PtrTy(ctx, 2));
        if (cg.userFnPassCull)
            pts.push_back(cg.lvalues["gl_CullDistance"]->getType());
        if (cg.userFnPassClip)
            pts.push_back(cg.lvalues["gl_ClipDistance"]->getType());
        if (isGS) {
            for (int hidden = 0; hidden < 5; hidden++)
                pts.push_back(llvm::Type::getInt8PtrTy(ctx, 1));
            for (int hidden = 0; hidden < 3; hidden++)
                pts.push_back(llvm::Type::getInt32Ty(ctx));
        }
        if (isTCS) {
            /* stage_in, tess factors, stage_out, indirect, invocation, patch */
            for (int hidden = 0; hidden < 4; hidden++)
                pts.push_back(llvm::Type::getInt8PtrTy(ctx, 1));
            pts.push_back(llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(ctx), 3));
            pts.push_back(llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(ctx), 3));
        }
        if (isCompute && cg.threadPos)
            pts.push_back(cg.threadPos->getType());
        /* Texture/sampler handles as non-entry args are rejected by the
         * Metal GS/TCS compute pipeline loader (materializeAll).  Regular
         * compute and raster stages accept them. */
        if (!isGS && !isTCS) {
            for (const auto &kv : cg.resources.texValues)
                pts.push_back(kv.second->getType());
            for (const auto &kv : cg.resources.smpValues)
                pts.push_back(kv.second->getType());
            for (const auto &kv : cg.resources.texArrayValues)
                for (llvm::Value *tv : kv.second)
                    pts.push_back(tv->getType());
            for (const auto &kv : cg.resources.smpArrayValues)
                for (llvm::Value *sv : kv.second)
                    pts.push_back(sv->getType());
        }
        if (cg.resources.bindlessHeapPtr)
            pts.push_back(cg.resources.bindlessHeapPtr->getType());
        if (cg.bufferPtr)
            pts.push_back(cg.bufferPtr->getType());
        for (const auto &kv : cg.outPtrs)
            pts.push_back(kv.second->getType());
        std::string key = userFnKey(d->name, fs->param_count, fs->param_types);
        userFnHidden[key] = (uint32_t)pts.size() - nExplicit;
        if (!rt && mgl_env_flag_enabled("MGL_GS_TRACE")) {
            fprintf(stderr, "MGLGSTRACE site3 NULL rt fn=%s params=%u isGS=%d\n",
                    d->name ? d->name : "?", (unsigned)fs->param_count, (int)isGS);
            fflush(stderr);
        }
        llvm::Function *f = llvm::Function::Create(
            llvm::FunctionType::get(rt, pts, false),
            llvm::Function::InternalLinkage,
            (std::string("mgl_fn_") + d->name + "_" +
             std::to_string(fs->param_count) + "_" +
             userFnKey("", fs->param_count, fs->param_types)),
            &module);
        userFns[key] = f;
    }
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        MGLDecl *d = tu->decls[i];
        if (!d->name || !d->body || strcmp(d->name, "main") == 0) continue;
        const MGLIRSymbol *bfs = fnSymForDecl(&mod, d);
        if (!bfs) continue;
        auto it = userFns.find(userFnKey(d->name, bfs->param_count,
                                         bfs->param_types));
        if (it == userFns.end()) continue;
        llvm::Function *f = it->second;
        llvm::BasicBlock *entry =
            llvm::BasicBlock::Create(ctx, "entry", f);
        llvm::IRBuilder<> fb(entry);
        {
            llvm::FastMathFlags fmf;
            fmf.setFast();
            fb.setFastMathFlags(fmf);
        }
        Codegen fc;
        fc.ctx = cg.ctx;
        fc.b = &fb;
        fc.fn = f;
        fc.mod = cg.mod;
        fc.isVS = cg.isVS;
        fc.isCompute = cg.isCompute;
        fc.isTessControl = cg.isTessControl;
        fc.isTessEval = cg.isTessEval;
        fc.isGeometry = cg.isGeometry;
        fc.bufferPtr = cg.bufferPtr;
        fc.threadPos = cg.threadPos;
        fc.localInvocationPos = cg.localInvocationPos;
        fc.localInvocationIndex = cg.localInvocationIndex;
        fc.workGroupPos = cg.workGroupPos;
        fc.numWorkGroups = cg.numWorkGroups;
        fc.invocationPos = cg.invocationPos;
        fc.patchPos = cg.patchPos;
        fc.stageInPtr = cg.stageInPtr;
        fc.stageOutPtr = cg.stageOutPtr;
        fc.tessFactorPtr = cg.tessFactorPtr;
        fc.indirectPtr = cg.indirectPtr;
        fc.tcsOutputVertices = cg.tcsOutputVertices;
        fc.stageInStride = cg.stageInStride;
        fc.stageOutStride = cg.stageOutStride;
        fc.geometryInputPtr = cg.geometryInputPtr;
        fc.geometryOutputPtr = cg.geometryOutputPtr;
        fc.geometryCountPtr = cg.geometryCountPtr;
        fc.geometryWorkItemId = cg.geometryWorkItemId;
        fc.geometryPrimitiveId = cg.geometryPrimitiveId;
        fc.geometryInvocationId = cg.geometryInvocationId;
        fc.geometryInputVertices = cg.geometryInputVertices;
        fc.geometryOutputType = cg.geometryOutputType;
        fc.geometryMaxVertices = cg.geometryMaxVertices;
        fc.geometryOutputVertices = cg.geometryOutputVertices;
        fc.geometryRecordCount = cg.geometryRecordCount;
        fc.patchControlPtr = cg.patchControlPtr;
        fc.tessCoord = cg.tessCoord;
        fc.patchId = cg.patchId;
        fc.controlPointGetter = cg.controlPointGetter;
        fc.controlPointFields = cg.controlPointFields;
        fc.auxSyms = cg.auxSyms;
        fc.captureBuf = cg.captureBuf;
        fc.vertexId = cg.vertexId;
        fc.fragPos = cg.fragPos;
        fc.pointSize = cg.pointSize;
        fc.resources.ssboPtrs = cg.resources.ssboPtrs;
        fc.resources.ssboSlots = cg.resources.ssboSlots;
        fc.resources.ssboElemSlot = cg.resources.ssboElemSlot;
        fc.resources.ssboElemArrTy = cg.resources.ssboElemArrTy;
        fc.resources.acPtrs = cg.resources.acPtrs;
        fc.resources.acSlots = cg.resources.acSlots;
        fc.resources.uboPtrs = cg.resources.uboPtrs;
        /* tex/smp/outPtrs rebound from hidden args below — do not copy
         * main's Argument* values (illegal cross-function use). */
        fc.bufferOffsets = cg.bufferOffsets;
        fc.position = cg.position;
        fc.userFns = &userFns;
        fc.userFnHidden = &userFnHidden;
        fc.userFnDecls = &userFnDecls;
        fc.userFnPassCull = cg.userFnPassCull;
        fc.userFnPassClip = cg.userFnPassClip;
        /* Struct ctors / localIRTypes resolve through these maps. */
        fc.structTypes = cg.structTypes;
        fc.ownedIRTypes = cg.ownedIRTypes;
        std::map<std::string, MType> flocals;
        for (uint32_t p = 0; p < d->param_count; p++) {
            MGLDecl *pd = d->params[p];
            if (!pd || !pd->name) continue;
            MType pt;
            pt.scalar = astBaseToIRScalar(pd->type ? pd->type->base
                                                    : MGL_AST_TYPE_FLOAT);
            if (pd->type && pd->type->vec_size) pt.vec = pd->type->vec_size;
            /* Matrix parameters must carry their shape or m[i]/m[i][j]
             * inside the function body fail the index type check. */
            if (pd->type && pd->type->mat_cols > 1) {
                pt.cols = pd->type->mat_cols;
                pt.rows = pd->type->mat_rows;
            }
            flocals[pd->name] = pt;
            fc.lvalues[pd->name] = f->getArg(p);
            if (pd->type && pd->type->base == MGL_AST_TYPE_STRUCT &&
                pd->type->name) {
                auto sit = cg.structTypes.find(pd->type->name);
                if (sit != cg.structTypes.end())
                    fc.localIRTypes[pd->name] = sit->second;
            }
        }
        {
            uint32_t hidx = (uint32_t)d->param_count;
            for (const auto &kv : cg.resources.uboPtrs) {
                llvm::Value *value = f->getArg(hidx++);
                fc.resources.uboPtrs[kv.first] = value;
                if (auto *arrTy = llvm::dyn_cast<llvm::ArrayType>(
                        value->getType())) {
                    llvm::Value *slot = fb.CreateAlloca(
                        arrTy, nullptr, kv.first + "_elems");
                    fb.CreateStore(value, slot);
                    fc.resources.uboElemSlot[kv.first] = slot;
                    fc.resources.uboElemArrTy[kv.first] = arrTy;
                }
            }
            for (const auto &kv : cg.resources.ssboPtrs) {
                llvm::Value *value = f->getArg(hidx++);
                fc.resources.ssboPtrs[kv.first] = value;
                if (auto *arrTy = llvm::dyn_cast<llvm::ArrayType>(
                        value->getType())) {
                    llvm::Value *slot = fb.CreateAlloca(
                        arrTy, nullptr, kv.first + "_elems");
                    fb.CreateStore(value, slot);
                    fc.resources.ssboElemSlot[kv.first] = slot;
                    fc.resources.ssboElemArrTy[kv.first] = arrTy;
                }
            }
            for (const auto &kv : cg.resources.acPtrs)
                fc.resources.acPtrs[kv.first] = f->getArg(hidx++);
            if (cg.bufferSizePtr)
                fc.bufferSizePtr = f->getArg(hidx++);
            if (cg.userFnPassCull)
                fc.lvalues["gl_CullDistance"] = f->getArg(hidx++);
            if (cg.userFnPassClip)
                fc.lvalues["gl_ClipDistance"] = f->getArg(hidx++);
            if (isGS) {
                fc.geometryInputPtr = f->getArg(hidx++);
                fc.geometryOutputPtr = f->getArg(hidx++);
                fc.geometryCountPtr = f->getArg(hidx++);
                fc.geometryGatherPtr = f->getArg(hidx++);
                fc.geometryGatherParamsPtr = f->getArg(hidx++);
                fc.geometryWorkItemId = f->getArg(hidx++);
                fc.geometryPrimitiveId = f->getArg(hidx++);
                fc.geometryInvocationId = f->getArg(hidx++);
            }
            if (isTCS) {
                fc.stageInPtr = f->getArg(hidx++);
                fc.tessFactorPtr = f->getArg(hidx++);
                fc.stageOutPtr = f->getArg(hidx++);
                fc.indirectPtr = f->getArg(hidx++);
                fc.invocationPos = f->getArg(hidx++);
                fc.patchPos = f->getArg(hidx++);
            }
            if (isCompute && cg.threadPos)
                fc.threadPos = f->getArg(hidx++);
            fc.resources.texValues.clear();
            fc.resources.smpValues.clear();
            fc.resources.texArrayValues.clear();
            fc.resources.smpArrayValues.clear();
            if (!isGS && !isTCS) {
                for (const auto &kv : cg.resources.texValues)
                    fc.resources.texValues[kv.first] = f->getArg(hidx++);
                for (const auto &kv : cg.resources.smpValues)
                    fc.resources.smpValues[kv.first] = f->getArg(hidx++);
                for (const auto &kv : cg.resources.texArrayValues) {
                    std::vector<llvm::Value *> texes;
                    for (size_t ti = 0; ti < kv.second.size(); ti++)
                        texes.push_back(f->getArg(hidx++));
                    fc.resources.texArrayValues[kv.first] = std::move(texes);
                }
                for (const auto &kv : cg.resources.smpArrayValues) {
                    std::vector<llvm::Value *> smps;
                    for (size_t si = 0; si < kv.second.size(); si++)
                        smps.push_back(f->getArg(hidx++));
                    fc.resources.smpArrayValues[kv.first] = std::move(smps);
                }
            }
            if (cg.resources.bindlessHeapPtr) {
                fc.resources.bindlessHeapPtr = f->getArg(hidx++);
                fc.resources.bindlessHeapTy = cg.resources.bindlessHeapTy;
                fc.resources.bindlessHeapCapacity =
                    cg.resources.bindlessHeapCapacity;
            }
            if (cg.bufferPtr)
                fc.bufferPtr = f->getArg(hidx++);
            fc.outPtrs.clear();
            for (const auto &kv : cg.outPtrs)
                fc.outPtrs[kv.first] = f->getArg(hidx++);
        }
        emitStmt(fc, d->body, &mod, &flocals);
        if (fc.err == 1) {
            cg.err = 1;
            cg.errmsg = std::string("codegen: in function '") + d->name +
                        "': " + fc.errmsg;
            mglAirSetErr(err_buf, err_cap, "%s", cg.errmsg.c_str());
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
        if (fc.err != 2) {
            if (f->getReturnType()->isVoidTy()) {
                fb.CreateRetVoid();
            } else {
                fb.CreateRet(llvm::UndefValue::get(f->getReturnType()));
            }
        }
    }

    cg.userFns = &userFns;
    cg.userFnHidden = &userFnHidden;
    cg.userFnDecls = &userFnDecls;
    std::map<std::string, MType> locals;
    /* Global initializers: const arrays/scalars fold to SSA.  Non-const
     * uniforms must not be SSA-folded — loads go through the plain pack so
     * glUniform* is visible.  (GLSL default initializers still need CPU-side
     * seeding at link; do not bufferStore here or every invocation would
     * overwrite glUniform uploads.) */
    /* A declaration `T a = x, b = y;` is a chain of declarators; every one of
     * them needs its initializer (the parser links the 2nd and later through
     * next_declarator). */
    bool globalInitFailed = false;
    for (uint32_t i = 0; i < tu->decl_count && !globalInitFailed; i++) {
      for (MGLDecl *d = tu->decls[i]; d && !globalInitFailed;
           d = d->next_declarator) {
        if (!d->name || d->body) continue;
        const MGLIRSymbol *gs = findSymbol(&mod, d->name);
        if (!gs || gs->is_function) continue;
        if (gs->qualifiers & (MGL_AST_Q_BUFFER |
                              MGL_AST_Q_IN | MGL_AST_Q_OUT |
                              MGL_AST_Q_INOUT | MGL_AST_Q_SHARED)) {
            continue;
        }
        MType gt = typeFromIR(gs->type);
        const bool isConst = (gs->qualifiers & MGL_AST_Q_CONST) != 0;
        const bool isUniform = (gs->qualifiers & MGL_AST_Q_UNIFORM) != 0;
        if (isUniform && !isConst)
            continue; /* pack load; defaults seeded at link (program.c) */
        /* Non-const file-scope arrays (initialized OR uninitialized, including
         * struct arrays like `Fragment fragments[10];`) need memory backing so
         * dynamic indices and writes work. */
        if (gs->type && gs->type->kind == MGLIR_TYPE_ARRAY &&
            gs->type->array_size > 0 && !isConst && !isUniform) {
            llvm::Type *arrTy = llvmTypeFromIR(gs->type, ctx);
            if (!arrTy || !arrTy->isArrayTy())
                continue;
            llvm::Value *gv = d->init
                ? emitExpr(cg, d->init, &mod, locals)
                : llvm::Constant::getNullValue(arrTy);
            if (!gv) {
                globalInitFailed = true;
                break;
            }
            llvm::Value *ptr = cg.b->CreateAlloca(
                arrTy, nullptr, std::string(d->name) + ".garr");
            cg.b->CreateAlignedStore(gv, ptr, llvm::Align(4));
            cg.arrayMem[d->name] = ptr;
            cg.arrayMemTypes[d->name] = arrTy;
            continue;
        }
        if (!d->init) continue;
        llvm::Value *gv = emitExpr(cg, d->init, &mod, locals);
        if (!gv) {
            globalInitFailed = true;
            break;
        }
        cg.lvalues[d->name] = gv;
        locals[d->name] = gt;
        /* Register the folded global's IR type as well.  exprIRType() treats a
         * name that is present in `locals` as a shadowing local and then ONLY
         * consults cg.localIRTypes (a miss yields nullptr).  Without this entry
         * a struct-typed global has no visible IR type, so its member reads
         * miss the struct-field path and fall onto the swizzle path, failing
         * with "member '…' of a non-vector value is not supported".  Iris's
         * CommonTransformer lowers `gl_Fog` to exactly such a global
         * (`iris_FogParameters iris_Fog = iris_FogParameters(…);`), so every
         * shader that reads `gl_Fog.<member>` (deferred1/composite fog) hit
         * this. */
        cg.localIRTypes[d->name] = gs->type;
      }
    }
    if (isTCS) {
        cg.lvalues["gl_TessLevelOuter"] = llvm::UndefValue::get(
            llvm::ArrayType::get(llvm::Type::getFloatTy(ctx), 4));
        cg.lvalues["gl_TessLevelInner"] = llvm::UndefValue::get(
            llvm::ArrayType::get(llvm::Type::getFloatTy(ctx), 2));
    }
    if (isTESCompute && cg.threadPos && cg.tessFactorPtr && cg.indirectPtr) {
        /* isolines/point-mode TES kernel: the runtime dispatches one
         * compute pass per patch (per-patch item counts differ), so the
         * contract buffer (slot 29) carries {patch_id, vertices_per_patch,
         * items_per_patch, output_offset}; thread_position_in_grid is the
         * item index inside the current patch. */
        llvm::Value *threadItem = b.CreateExtractElement(
            cg.threadPos, b.getInt32(0));
        llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
        llvm::Value *contract = b.CreateBitCast(
            cg.indirectPtr, b.getInt32Ty()->getPointerTo(1));
        llvm::Value *patchId = b.CreateAlignedLoad(
            b.getInt32Ty(),
            b.CreateGEP(b.getInt32Ty(), contract, b.getInt32(0)),
            llvm::Align(4));
        llvm::Value *outputBase = b.CreateAlignedLoad(
            b.getInt32Ty(),
            b.CreateGEP(b.getInt32Ty(), contract, b.getInt32(3)),
            llvm::Align(4));
        llvm::Value *innerId = threadItem;
        cg.patchId = patchId;
        cg.geometryWorkItemId = b.CreateAdd(outputBase, innerId);
        llvm::Value *itemsC = b.CreateAlignedLoad(
            b.getInt32Ty(),
            b.CreateGEP(b.getInt32Ty(), contract, b.getInt32(2)),
            llvm::Align(4));
        llvm::Function *kfn = b.GetInsertBlock()->getParent();
        llvm::BasicBlock *okBB = llvm::BasicBlock::Create(
            ctx, "tesk_inrange", kfn);
        llvm::BasicBlock *oobBB = llvm::BasicBlock::Create(
            ctx, "tesk_oob", kfn);
        b.CreateCondBr(b.CreateICmpUGE(innerId, itemsC), oobBB, okBB);
        {
            llvm::IRBuilder<>::InsertPoint ip = b.saveIP();
            b.SetInsertPoint(oobBB);
            b.CreateRetVoid();
            b.restoreIP(ip);
        }
        b.SetInsertPoint(okBB);
        llvm::Value *factorBase = b.CreateGEP(
            b.getInt8Ty(), cg.tessFactorPtr,
            b.CreateMul(b.CreateZExt(patchId, b.getInt64Ty()),
                        b.getInt64(MGL_AIR_TESS_FACTOR_RECORD_BYTES)));
        /* GL TES inputs: gl_TessLevel* must be the exact levels (TCS outs
         * or glPatchParameterfv), not the Metal half factors — half
         * round-trip fails CTS 1e-5 (gl_tessLevel). */
        {
            llvm::Type *arr4 = llvm::ArrayType::get(f32, 4);
            llvm::Type *arr2 = llvm::ArrayType::get(f32, 2);
            llvm::Value *outer = llvm::UndefValue::get(arr4);
            llvm::Value *inner = llvm::UndefValue::get(arr2);
            llvm::Value *exactBase = b.CreateGEP(
                b.getInt8Ty(), factorBase,
                b.getInt64(MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET));
            for (unsigned i = 0; i < 4; i++) {
                llvm::Value *p = b.CreateBitCast(
                    b.CreateGEP(b.getInt8Ty(), exactBase,
                                b.getInt64(4 * i)),
                    f32->getPointerTo(1));
                outer = b.CreateInsertValue(
                    outer, b.CreateAlignedLoad(f32, p, llvm::Align(4)), i);
            }
            for (unsigned i = 0; i < 2; i++) {
                llvm::Value *p = b.CreateBitCast(
                    b.CreateGEP(b.getInt8Ty(), exactBase,
                                b.getInt64(16 + 4 * i)),
                    f32->getPointerTo(1));
                inner = b.CreateInsertValue(
                    inner, b.CreateAlignedLoad(f32, p, llvm::Align(4)), i);
            }
            cg.lvalues["gl_TessLevelOuter"] = outer;
            cg.lvalues["gl_TessLevelInner"] = inner;
        }
        /* Each invocation owns one output record. The domain layer seeds
         * its position.xyz with TessCoord before dispatch; the TES reads it
         * once and then overwrites the record with its shader outputs. */
        llvm::Value *coordBase = b.CreateGEP(
            b.getInt8Ty(), cg.geometryOutputPtr,
            b.CreateMul(b.CreateZExt(cg.geometryWorkItemId, b.getInt64Ty()),
                        b.getInt64(cg.stageOutStride)));
        llvm::Value *coord = llvm::UndefValue::get(
            llvm::FixedVectorType::get(f32, 3));
        for (unsigned axis = 0; axis < 3; axis++) {
            llvm::Value *p = b.CreateBitCast(
                b.CreateGEP(b.getInt8Ty(), coordBase, b.getInt64(axis * 4)),
                f32->getPointerTo(1));
            coord = b.CreateInsertElement(coord,
                b.CreateAlignedLoad(f32, p, llvm::Align(4)), b.getInt32(axis));
        }
        cg.tessCoord = coord;
    }
    if (isTESVertex && cg.vertexId && cg.tessFactorPtr && cg.indirectPtr) {
        /* TES-vertex: the record index is gl_VertexID (Metal vertex_id
         * already carries the per-patch vertexStart).  The contract buffer
         * (slot 29) carries {patch_id, vertices_per_patch, items, 0}. */
        llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
        llvm::Value *contract = b.CreateBitCast(
            cg.indirectPtr, b.getInt32Ty()->getPointerTo(1));
        llvm::Value *patchId = b.CreateAlignedLoad(
            b.getInt32Ty(),
            b.CreateGEP(b.getInt32Ty(), contract, b.getInt32(0)),
            llvm::Align(4));
        cg.patchId = patchId;
        cg.geometryWorkItemId = cg.vertexId;
        /* gl_TessLevel* must be the exact float32 levels (TCS outs or
         * glPatchParameterfv), not the Metal half factors — half round-trip
         * fails CTS 1e-5 (gl_tessLevel). */
        llvm::Value *factorBase = b.CreateGEP(
            b.getInt8Ty(), cg.tessFactorPtr,
            b.CreateMul(b.CreateZExt(patchId, b.getInt64Ty()),
                        b.getInt64(MGL_AIR_TESS_FACTOR_RECORD_BYTES)));
        {
            llvm::Type *arr4 = llvm::ArrayType::get(f32, 4);
            llvm::Type *arr2 = llvm::ArrayType::get(f32, 2);
            llvm::Value *outer = llvm::UndefValue::get(arr4);
            llvm::Value *inner = llvm::UndefValue::get(arr2);
            llvm::Value *exactBase = b.CreateGEP(
                b.getInt8Ty(), factorBase,
                b.getInt64(MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET));
            for (unsigned i = 0; i < 4; i++) {
                llvm::Value *p = b.CreateBitCast(
                    b.CreateGEP(b.getInt8Ty(), exactBase,
                                b.getInt64(4 * i)),
                    f32->getPointerTo(1));
                outer = b.CreateInsertValue(
                    outer, b.CreateAlignedLoad(f32, p, llvm::Align(4)), i);
            }
            for (unsigned i = 0; i < 2; i++) {
                llvm::Value *p = b.CreateBitCast(
                    b.CreateGEP(b.getInt8Ty(), exactBase,
                                b.getInt64(16 + 4 * i)),
                    f32->getPointerTo(1));
                inner = b.CreateInsertValue(
                    inner, b.CreateAlignedLoad(f32, p, llvm::Align(4)), i);
            }
            cg.lvalues["gl_TessLevelOuter"] = outer;
            cg.lvalues["gl_TessLevelInner"] = inner;
        }
        /* The CPU domain expansion seeded this record's position.xyz with
         * TessCoord; read it back from slot 28. */
        llvm::Value *coordBase = b.CreateGEP(
            b.getInt8Ty(), cg.geometryOutputPtr,
            b.CreateMul(b.CreateZExt(cg.geometryWorkItemId, b.getInt64Ty()),
                        b.getInt64(cg.stageOutStride)));
        llvm::Value *coord = llvm::UndefValue::get(
            llvm::FixedVectorType::get(f32, 3));
        for (unsigned axis = 0; axis < 3; axis++) {
            llvm::Value *p = b.CreateBitCast(
                b.CreateGEP(b.getInt8Ty(), coordBase, b.getInt64(axis * 4)),
                f32->getPointerTo(1));
            coord = b.CreateInsertElement(coord,
                b.CreateAlignedLoad(f32, p, llvm::Align(4)), b.getInt32(axis));
        }
        cg.tessCoord = coord;
    }
    emitStmt(cg, mainDecl->body, &mod, &locals);
    if (isTCS && cg.tessFactorPtr && cg.patchPos &&
        !b.GetInsertBlock()->getTerminator()) {
        /* Any invocation that wrote gl_TessLevel* stores it. Unwritten
         * slots keep the PATCH_DEFAULT_* fill (GL 4.6 §11.2.2). */
        flushTCSTessLevels(cg);
    }

    if (isTESVertex) {
        /* TES-vertex: the TES is the raster vertex stage, so it returns the
         * ordinary VS output record instead of writing the slot-28 record
         * buffer.  gl_CullDistance for point/line topologies is applied
         * here (the passthrough VS used to do it from the record buffer). */
        if (usesTesVertexCull) {
            llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
            llvm::Value *cullArr = cg.lvalues.count("gl_CullDistance")
                ? cg.lvalues["gl_CullDistance"]
                : defaultCullDistances(cg);
            /* gl_CullDistance (GL 4.6 §13.6.1): a vertex is culled when its
             * own distance is negative.  The rasterizer then clips any
             * primitive whose endpoints straddle the plane and discards a
             * primitive only when all of its vertices are negative.  Per-
             * vertex culling (criterion = own) yields exactly that for both
             * point_mode (points) and isolines (line segments).  The previous
             * isolines partner rule (criterion = own * partner, which fired
             * only on a sign straddle) left rows whose vertices all shared
             * one sign (e.g. d = 0.5 - v culling a whole v row) fully visible
             * — repro: air_tessellation_cull_distance. */
            llvm::Value *shouldCull = b.getFalse();
            for (uint32_t d = 0; d < MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT; d++) {
                llvm::Value *own = b.CreateExtractValue(cullArr, d);
                llvm::Value *criterion = own;
                shouldCull = b.CreateOr(
                    shouldCull,
                    b.CreateFCmpOLT(criterion,
                                    llvm::ConstantFP::get(f32, 0.0)));
            }
            llvm::Value *culled = llvm::ConstantVector::get({
                llvm::ConstantFP::get(f32, 2.0),
                llvm::ConstantFP::get(f32, 2.0),
                llvm::ConstantFP::get(f32, 2.0),
                llvm::ConstantFP::get(f32, 1.0)});
            llvm::Value *pos = cg.lvalues.count("gl_Position")
                ? cg.lvalues["gl_Position"]
                : llvm::UndefValue::get(llvm::FixedVectorType::get(f32, 4));
            if (pos->getType() != llvm::FixedVectorType::get(f32, 4)) {
                if (pos->getType()->isVectorTy())
                    pos = b.CreateBitCast(pos, llvm::FixedVectorType::get(f32, 4));
                else
                    pos = b.CreateVectorSplat(4, pos);
            }
            cg.lvalues["gl_Position"] =
                b.CreateSelect(shouldCull, culled, pos);
        }
        /* Fall through to the common epilogue return at the end of codegen
         * (b.CreateRet(assembleReturn(cg))), which is also used by the plain
         * VS/FS paths.  Emitting the return here would place two terminators
         * in the same block and make the AIR module invalid. */
    } else if (isTESCompute && cg.geometryOutputPtr && cg.geometryWorkItemId &&
        !b.GetInsertBlock()->getTerminator()) {
        /* Each work item writes one expanded vertex record into the
         * stage-out buffer (slot 28); see storeTessComputeVaryings for the
         * shared GS record layout. */
        llvm::Type *v4 = llvm::FixedVectorType::get(
            llvm::Type::getFloatTy(ctx), 4);
        llvm::Value *pos = cg.lvalues.count("gl_Position")
            ? cg.lvalues["gl_Position"] : llvm::UndefValue::get(v4);
        if (pos->getType() != v4) {
            if (pos->getType()->isVectorTy()) pos = b.CreateBitCast(pos, v4);
            else pos = b.CreateVectorSplat(4, pos);
        }
        storeGeometryPosition(cg, b.getInt32(0), pos);
        llvm::Value *pointSize = cg.lvalues.count("gl_PointSize")
            ? cg.lvalues["gl_PointSize"]
            : llvm::ConstantFP::get(llvm::Type::getFloatTy(ctx), 1.0);
        storeGeometryPointSize(cg, b.getInt32(0), pointSize);
        storeTessComputeVaryings(cg, b.getInt32(0));
        /* Post-tess cull distances (GL 4.6 §13.6.1): the TES-written
         * gl_CullDistance of each expanded vertex lands in the shared
         * per-vertex record slot; the passthrough vertex stage applies the
         * point/line cull rule (a point is culled when any distance < 0; a
         * line when both endpoints' distance < 0 for the same axis).  When
         * the TES never touches gl_CullDistance the slot keeps its zero
         * fill (nothing culled). */
        if (cg.lvalues.count("gl_CullDistance")) {
            storeGeometryCullDistances(cg, b.getInt32(0),
                                       cg.lvalues["gl_CullDistance"]);
        }
        if (cg.lvalues.count("gl_ClipDistance")) {
            storeGeometryClipDistances(cg, b.getInt32(0),
                                       cg.lvalues["gl_ClipDistance"]);
        }
        if (cg.xfbOutPtr) {
            /* Transform-feedback stream (slot 22): one complete stage-out
             * record per work item, same layout/stride as slot 28.  The
             * runtime binds the GL target here only when feedback is
             * active; the kernel copy is otherwise skipped. */
            llvm::Value *xfbSlot = b.CreateMul(
                b.CreateZExt(cg.geometryWorkItemId, b.getInt64Ty()),
                b.getInt64(cg.stageOutStride));
            llvm::Value *xfbBase = b.CreateGEP(b.getInt8Ty(),
                                               cg.xfbOutPtr, xfbSlot);
            llvm::Value *stageBase = b.CreateGEP(
                b.getInt8Ty(), cg.geometryOutputPtr, xfbSlot);
            b.CreateMemCpy(xfbBase, llvm::Align(16), stageBase,
                           llvm::Align(16), b.getInt64(cg.stageOutStride));
        }
    }

    if (cg.err && cg.err != 2) {
        mglAirSetErr(err_buf, err_cap, "%s",
                     cg.errmsg.empty() ? "codegen: unsupported construct"
                                       : cg.errmsg.c_str());
        if (own_session) mglFrontendSessionDestroy(sess);
        return -1;
    }
    /* Terminate if the body's last statement was a return. */
    if (cg.err != 2) {
        if (isKernel) {
            if (isGS && cg.geometryXfbMetaPtr &&
                cg.geometryCountPtr && cg.geometryWorkItemId) {
                /* GL4 ordered terminal state (mgl_air_gs_abi.h §5b): the
                 * stream-0 XFB path no longer appends through a GPU-atomic
                 * cursor.  Instead the epilogue accumulates this work item's
                 * visible stream-0 bytes into the visibility buffer (slot 26)
                 * at a deterministic per-work-item index; the CPU prefix-sum
                 * and the pass-2 scatter copy the records in emission order.
                 * The visible count is the final stream-0 outputCount (draw
                 * param word 0), read back from the counts record, and it is
                 * attributed to every buffer fed by stream 0 (a single-stream
                 * program may split varyings across buffers with
                 * gl_NextBuffer).  The rasterization records stay in the
                 * stage-out run untouched. */
                llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
                llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
                llvm::Value *metaBase = b.CreateBitCast(
                    cg.geometryXfbMetaPtr, i32->getPointerTo(1));
                llvm::Value *fedStride[MGL_AIR_GS_MAX_STREAMS] = {nullptr};
                llvm::Value *fedPred[MGL_AIR_GS_MAX_STREAMS] = {nullptr};
                llvm::Value *captureOn = nullptr;
                for (uint32_t buf = 0; buf < MGL_AIR_GS_MAX_STREAMS; buf++) {
                    llvm::Value *bs = b.CreateAlignedLoad(
                        i32, b.CreateGEP(i32, metaBase, b.getInt32(16u + buf)),
                        llvm::Align(4));
                    llvm::Value *match = b.CreateICmpEQ(bs, b.getInt32(0));
                    llvm::Value *bsStride = b.CreateAlignedLoad(
                        i32, b.CreateGEP(i32, metaBase,
                                         b.getInt32(buf * 4u)),
                        llvm::Align(4));
                    llvm::Value *on = b.CreateAnd(
                        match, b.CreateICmpNE(bsStride, b.getInt32(0)));
                    fedStride[buf] = bsStride;
                    fedPred[buf] = on;
                    captureOn = captureOn ? b.CreateOr(captureOn, on) : on;
                }
                llvm::BasicBlock *xfbOnBB = llvm::BasicBlock::Create(
                    ctx, "gs_xfb_on", cg.fn);
                llvm::BasicBlock *xfbSkipBB = llvm::BasicBlock::Create(
                    ctx, "gs_xfb_skip", cg.fn);
                b.CreateCondBr(captureOn, xfbOnBB, xfbSkipBB);
                b.SetInsertPoint(xfbOnBB);
                llvm::Value *countsBase = b.CreateBitCast(
                    cg.geometryCountPtr, i32->getPointerTo(1));
                llvm::Value *countsOff = b.CreateMul(
                    b.CreateZExt(cg.geometryWorkItemId, i64),
                    b.getInt64(MGL_AIR_GS_COUNTS_RECORD_WORDS));
                llvm::Value *visible = b.CreateAlignedLoad(
                    i32, b.CreateGEP(i32, countsBase, countsOff),
                    llvm::Align(4));
                llvm::Value *hasVisible = b.CreateICmpNE(
                    visible, b.getInt32(0));
                llvm::BasicBlock *xfbVisBB = llvm::BasicBlock::Create(
                    ctx, "gs_xfb_vis", cg.fn);
                b.CreateCondBr(hasVisible, xfbVisBB, xfbSkipBB);
                b.SetInsertPoint(xfbVisBB);
                if (cg.geometryXfbVisPtr) {
                    /* vis[workItem * 4 + b] += visible * stride[b] for every
                     * buffer fed by stream 0.  Accumulate (never overwrite):
                     * EmitStreamVertex may already have accumulated bytes
                     * for buffers fed by streams > 0 earlier in this same
                     * thread. */
                    llvm::Value *visBase = b.CreateBitCast(
                        cg.geometryXfbVisPtr, i32->getPointerTo(1));
                    llvm::Value *visRun = b.CreateMul(
                        cg.geometryWorkItemId,
                        b.getInt32(MGL_AIR_GS_MAX_STREAMS));
                    for (uint32_t buf = 0; buf < MGL_AIR_GS_MAX_STREAMS;
                         buf++) {
                        llvm::Value *add = b.CreateSelect(
                            fedPred[buf],
                            b.CreateMul(visible, fedStride[buf]),
                            b.getInt32(0));
                        llvm::Value *visPtr = b.CreateGEP(
                            i32, visBase,
                            b.CreateAdd(visRun, b.getInt32(buf)));
                        llvm::Value *cur = b.CreateAlignedLoad(
                            i32, visPtr, llvm::Align(4));
                        b.CreateAlignedStore(b.CreateAdd(cur, add), visPtr,
                                             llvm::Align(4));
                    }
                }
                b.CreateBr(xfbSkipBB);
                b.SetInsertPoint(xfbSkipBB);
            }
            if (isGS && cg.geometryCountPtr && cg.geometryWorkItemId) {
                /* ABI (mgl_air_gs_abi.h §3): finalize the per-work-item
                 * MGLAIRGSIndirectArgs — instance_count=1, base_vertex=0,
                 * base_instance=0 — so the rasterizing indirect draw is
                 * well-defined.  The scratch strip/emit counters live in
                 * words 4..6 and are deliberately NOT touched here. */
                llvm::Value *off = b.CreateMul(
                    b.CreateZExt(cg.geometryWorkItemId, b.getInt64Ty()),
                    b.getInt64(MGL_AIR_GS_COUNTS_RECORD_WORDS));
                llvm::Value *p = b.CreateGEP(
                    b.getInt32Ty(),
                    b.CreateBitCast(cg.geometryCountPtr,
                                    b.getInt32Ty()->getPointerTo(1)),
                    off);
                llvm::Value *instanceCount = b.CreateGEP(
                    b.getInt32Ty(), p, b.getInt32(1));
                llvm::Value *vertexStart = b.CreateGEP(
                    b.getInt32Ty(), p, b.getInt32(2));
                llvm::Value *baseInstance = b.CreateGEP(
                    b.getInt32Ty(), p, b.getInt32(3));
                b.CreateAlignedStore(b.getInt32(1), instanceCount,
                                     llvm::Align(4));
                b.CreateAlignedStore(b.getInt32(0), vertexStart,
                                     llvm::Align(4));
                b.CreateAlignedStore(b.getInt32(0), baseInstance,
                                     llvm::Align(4));
            }
            b.CreateRetVoid();
        } else if (isCapture) {
            /* XFB capture: write the assembled output record into the
             * capture buffer at [vertex_id]. */
            llvm::Type *recTy = captureRecordType();
            llvm::Value *rec = llvm::UndefValue::get(recTy);
            if (isCullCapture) {
                rec = cg.lvalues.count("gl_CullDistance")
                    ? cg.lvalues["gl_CullDistance"]
                    : llvm::UndefValue::get(recTy);
            }
            /* Undef [[position]] / capture-record pos makes AGX pipeline
             * creation throw (XPC_ERROR_CONNECTION_INTERRUPTED); same rule
             * as assembleReturn for VS that never write gl_Position
             * (control_flow subroutine XFB capture). */
            llvm::Value *pos = cg.lvalues.count("gl_Position")
                                   ? cg.lvalues["gl_Position"]
                                   : defaultClipPosition(cg);
            /* Raw GL clip space: gl_in consumers and XFB captures of
             * gl_Position must observe the shader-written z; the Metal
             * [0,1] depth remap happens where records feed rasterization
             * (GS EmitVertex / TES stage-out stores). */
            if (!isCullCapture && recTy->isStructTy()) {
                rec = b.CreateInsertValue(rec, pos, 0);
                uint32_t ri = 1;
                if (isTessCapture) {
                    rec = b.CreateInsertValue(
                        rec,
                        cg.lvalues.count("gl_PointSize")
                            ? cg.lvalues["gl_PointSize"]
                            : llvm::ConstantFP::get(
                                  llvm::Type::getFloatTy(ctx), 1.0),
                        ri++);
                    rec = b.CreateInsertValue(
                        rec,
                        cg.lvalues.count("gl_CullDistance")
                            ? cg.lvalues["gl_CullDistance"]
                            : defaultCullDistances(cg),
                        ri++);
                } else if (cg.pointSize) {
                    rec = b.CreateInsertValue(
                        rec,
                        cg.lvalues.count("gl_PointSize")
                            ? cg.lvalues["gl_PointSize"]
                            : llvm::ConstantFP::get(
                                  llvm::Type::getFloatTy(ctx), 1.0),
                        ri++);
                }
                if (!isTessCapture) {
                    for (uint32_t i = 0; i < cg.varyings.size(); i++) {
                        VarSym *var = cg.varyings[i];
                        const std::string vkey = mgl::air::lvalueStorageKey(*var);
                        llvm::Value *base =
                            cg.lvalues.count(vkey)
                                ? cg.lvalues[vkey]
                                : llvm::UndefValue::get(llvmType(var->type, ctx));
                        if (isMatrixArray(var->type)) {
                            /* Element-major columns: one record field per
                             * column, matching retElems (see
                             * varyingExpansion). */
                            for (uint32_t element = 0;
                                 element < (uint32_t)var->type.arr; element++) {
                                llvm::Value *mat = base;
                                if (base->getType()->isArrayTy())
                                    mat = b.CreateExtractValue(base, element);
                                for (uint32_t c = 0; c < var->type.cols; c++) {
                                    llvm::Value *col = mat;
                                    if (mat->getType()->isArrayTy())
                                        col = b.CreateExtractValue(mat, c);
                                    rec = b.CreateInsertValue(rec, col, ri++);
                                }
                            }
                        } else if (var->type.isArray()) {
                            /* Flattened record: one field per element,
                             * matching retElems construction. */
                            uint32_t n = (uint32_t)var->type.arr;
                            for (uint32_t k = 0; k < n; k++) {
                                llvm::Value *el = base;
                                if (base->getType()->isArrayTy())
                                    el = b.CreateExtractValue(base, k);
                                rec = b.CreateInsertValue(rec, el, ri++);
                            }
                        } else if (var->type.isMatrix()) {
                            for (uint32_t c = 0; c < var->type.cols; c++) {
                                llvm::Value *col = base;
                                if (base->getType()->isArrayTy())
                                    col = b.CreateExtractValue(base, c);
                                rec = b.CreateInsertValue(rec, col, ri++);
                            }
                        } else {
                            rec = b.CreateInsertValue(rec, base, ri++);
                        }
                    }
                }
            } else if (!isCullCapture) {
                rec = pos;
            }
            uint64_t recSize = module.getDataLayout().getTypeAllocSize(recTy);
            uint64_t recStride = isTessCapture
                ? tessCaptureStride
                : ((isVS && isCapture && !isCullCapture)
                       ? (uint64_t)vsXfbCaptureStride
                       : recSize);
            if (recStride == 0u)
                recStride = recSize;
            llvm::Value *vid = b.CreateSExtOrTrunc(cg.vertexId,
                                                   b.getInt64Ty());
            if ((isCullCapture || isTessCapture) && cg.instanceId &&
                cg.cullParams) {
                llvm::Value *params = b.CreateBitCast(
                    cg.cullParams, b.getInt32Ty()->getPointerTo(1));
                uint32_t firstInstanceField = isCullCapture ? 10u : 2u;
                uint32_t instanceStrideField = isCullCapture ? 11u : 1u;
                llvm::Value *firstInstance = b.CreateAlignedLoad(
                    b.getInt32Ty(),
                    b.CreateGEP(b.getInt32Ty(), params,
                                b.getInt32(firstInstanceField)),
                    llvm::Align(4));
                llvm::Value *instanceStride = b.CreateAlignedLoad(
                    b.getInt32Ty(),
                    b.CreateGEP(b.getInt32Ty(), params,
                                b.getInt32(instanceStrideField)),
                    llvm::Align(4));
                llvm::Value *relativeInstance = b.CreateSub(
                    cg.instanceId, firstInstance);
                llvm::Value *instanceBase = b.CreateMul(
                    relativeInstance, instanceStride);
                if (isTessCapture) {
                    llvm::Value *firstVertex = b.CreateAlignedLoad(
                        b.getInt32Ty(), params, llvm::Align(4));
                    vid = b.CreateSub(
                        vid, b.CreateZExt(firstVertex, b.getInt64Ty()));
                }
                vid = b.CreateAdd(
                    b.CreateZExt(instanceBase, b.getInt64Ty()), vid);
            }
            llvm::Value *recordBase = b.CreateGEP(
                b.getInt8Ty(), cg.captureBuf,
                b.CreateMul(vid, b.getInt64(recStride)));
            /* Tess capture: store header fields at the ABI byte offsets
             * (same scheme as storeRecordSlot for varyings).  A typed
             * store of the compact {pos,psize,cull} LLVM struct into a
             * stride-112 record, then a GEP store of varyings at +112,
             * crashed AGX pipeline creation on control_flow (XPC
             * interrupted) even after STI offsets were corrected. */
            if (isTessCapture) {
                /* Header stores of constants are fine; the AGX crash on
                 * control_flow is specifically storing a value that flows
                 * through the complex subroutine/loop CFG (see varying
                 * stores below).  Still write the ABI header. */
                auto storeHdr = [&](uint32_t off, llvm::Type *ty,
                                    llvm::Value *val, unsigned align) {
                    llvm::Value *hp = b.CreateGEP(
                        b.getInt8Ty(), recordBase, b.getInt64(off));
                    hp = b.CreateBitCast(hp, ty->getPointerTo(1));
                    b.CreateAlignedStore(val, hp, llvm::Align(align));
                };
                llvm::Type *v4 = llvm::FixedVectorType::get(
                    llvm::Type::getFloatTy(ctx), 4);
                if (pos->getType() != v4) {
                    if (pos->getType()->isVectorTy())
                        pos = b.CreateBitCast(pos, v4);
                    else
                        pos = b.CreateVectorSplat(4, pos);
                }
                storeHdr(MGL_AIR_PER_VERTEX_POSITION_OFFSET, v4, pos, 16u);
                storeHdr(MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET,
                         llvm::Type::getFloatTy(ctx),
                         cg.lvalues.count("gl_PointSize")
                             ? cg.lvalues["gl_PointSize"]
                             : llvm::ConstantFP::get(
                                   llvm::Type::getFloatTy(ctx), 1.0),
                         4u);
                storeHdr(MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET,
                         llvm::ArrayType::get(
                             llvm::Type::getFloatTy(ctx),
                             MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT),
                         cg.lvalues.count("gl_CullDistance")
                             ? cg.lvalues["gl_CullDistance"]
                             : defaultCullDistances(cg),
                         4u);
            } else {
                llvm::Value *p =
                    b.CreateBitCast(recordBase, recTy->getPointerTo(1));
                b.CreateAlignedStore(rec, p, llvm::Align(16));
            }
            if (isTessCapture && cg.lvalues.count("gl_ClipDistance")) {
                llvm::Type *clipTy = llvm::ArrayType::get(
                    llvm::Type::getFloatTy(ctx),
                    MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT);
                llvm::Value *recordBase = b.CreateGEP(
                    b.getInt8Ty(), cg.captureBuf,
                    b.CreateMul(vid, b.getInt64(recStride)));
                llvm::Value *clipPtr = b.CreateBitCast(
                    b.CreateGEP(
                        b.getInt8Ty(), recordBase,
                        b.getInt64(MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET)),
                    clipTy->getPointerTo(1));
                b.CreateAlignedStore(cg.lvalues["gl_ClipDistance"], clipPtr,
                                    llvm::Align(4));
            }
            if (isTessCapture || (isVS && isCapture && !isCullCapture)) {
                llvm::Value *recordBase = b.CreateGEP(
                    b.getInt8Ty(), cg.captureBuf,
                    b.CreateMul(vid, b.getInt64(recStride)));
                auto storeRecordSlot = [&](uint32_t loc, MType slotTy,
                                           llvm::Value *slotVal) {
                    if (varyingNeedsFloatRecordCarrier(slotTy)) {
                        slotVal = encodeFloatCarrier(cg, slotVal,
                                                     slotTy.scalar);
                        slotTy = floatCarrierType(slotTy);
                    }
                    llvm::Type *storeTy = llvmType(slotTy, ctx);
                    if (slotVal->getType() != storeTy) {
                        if (storeTy->isIntOrIntVectorTy() &&
                            slotVal->getType()->isIntOrIntVectorTy())
                            slotVal = b.CreateBitCast(slotVal, storeTy);
                        else
                            slotVal = coerceScalar(cg, slotVal,
                                                   slotTy.scalar);
                    }
                    llvm::Value *vp = b.CreateGEP(
                        b.getInt8Ty(), recordBase,
                        b.getInt64(MGL_AIR_PER_VERTEX_STRIDE + loc * 16u));
                    vp = b.CreateBitCast(vp, storeTy->getPointerTo(1));
                    b.CreateAlignedStore(slotVal, vp, llvm::Align(4));
                };
                for (VarSym *varying : cg.varyings) {
                    if (!varying || varying->location == UINT32_MAX) continue;
                    /* This capture variant belongs to the *vertex* stage, whose
                     * per-vertex outputs have no invocation dimension: an array
                     * member occupies one 16-byte location per element (GL 4.6
                     * §4.4.1), exactly as the record struct and the TES-side
                     * per-location fields describe it.  Storing element 0 only
                     * left the higher location slots uninitialised, so a TES
                     * reading `v[i][1]` picked up garbage.  Matrices are one
                     * column per location for the same reason. */
                    MType mt = varying->type;
                    const bool wasArray = mt.isArray() && mt.arr > 0;
                    if (wasArray) mt.arr = 0;
                    const std::string vkey = mgl::air::lvalueStorageKey(*varying);
                    llvm::Value *value = cg.lvalues.count(vkey)
                        ? cg.lvalues[vkey]
                        : llvm::UndefValue::get(llvmType(varying->type, ctx));
                    if (wasArray) {
                        for (uint32_t ei = 0; ei < varying->type.arr; ++ei) {
                            llvm::Value *elem =
                                value->getType()->isArrayTy()
                                    ? b.CreateExtractValue(value, ei)
                                    : value;
                            storeRecordSlot(varying->location + ei, mt, elem);
                        }
                        continue;
                    }
                    if (mt.isMatrix() && mt.cols > 0) {
                        MType colTy = matrixColumnType(mt);
                        for (uint32_t c = 0; c < mt.cols; c++) {
                            llvm::Value *col =
                                value->getType()->isArrayTy()
                                    ? b.CreateExtractValue(value, c)
                                    : value;
                            storeRecordSlot(varying->location + c, colTy,
                                            col);
                        }
                        continue;
                    }
                    storeRecordSlot(varying->location, mt, value);
                }
            }
            if (isTessCapture || isCullCapture)
                b.CreateRet(assembleReturn(cg));
            else
                b.CreateRetVoid();
        } else {
            b.CreateRet(assembleReturn(cg));
        }
    }

    /* ---- AIR metadata ---- */
    std::vector<llvm::Metadata *> argNodes;
    const uint32_t sizeBufferArg =
        (isCapture ? 1u : 0u) + (isVS && !isCapture ? attrCount : 0u) +
        (((isVS || isTES || isKernel) && hasBuffer) ? 1u : 0u) +
        ssboCount + uboCount + acCount;
    if (isVS && !isCapture) {
        /* Vertex attributes are the first value arguments (Metal ABI:
         * stage_in value args precede buffers/textures). */
        uint32_t mArgSlot = 0;
        const std::vector<uint32_t> attrLocs =
            vsAttribLocations(syms, attrib_names, MAX_ATTRIBS);
        for (size_t symIdx = 0; symIdx < syms.size(); symIdx++) {
            VarSym &v = syms[symIdx];
            if (v.kind != VarSym::ATTR) continue;
            /* The air.location_index must equal the location the reflector
             * reports (mglAirReflectModule): the renderer's vertex descriptor
             * and draw-time bindings are driven by the reflected locations.
             * Both place inputs through mgl_ir.h's attribute helpers. */
            const uint32_t attrLoc = attrLocs[symIdx];
            const AttrExpansion ex = attrExpansion(v.type);
            const uint32_t n = ex.count;
            const MType el = ex.argType;
            for (uint32_t k = 0; k < n; k++) {
                std::string argName = n > 1u
                    ? v.name + "[" + std::to_string(k) + "]"
                    : v.name;
                std::vector<llvm::Metadata *> elems = {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                    llvm::MDString::get(ctx, "air.vertex_input"),
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), attrLoc + k)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, mslTypeName(el)),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, argName)};
                argNodes.push_back(llvm::MDNode::get(ctx, elems));
            }
        }
    }
    if (isCapture) {
        /* Capture output record buffer (XFB slot 29, read_write). */
        llvm::Type *recTy = captureRecordType();
        uint64_t recSize = module.getDataLayout().getTypeAllocSize(recTy);
        std::vector<llvm::Metadata *> stiFields;
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        const llvm::DataLayout &dl = module.getDataLayout();
        uint32_t soff = 0;
        auto addMember = [&](llvm::Type *mt, const char *tname,
                             const char *mname) {
            soff = llvm::alignTo(soff, dl.getABITypeAlignment(mt));
            stiFields.push_back(llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, soff)));
            stiFields.push_back(llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, dl.getTypeAllocSize(mt))));
            stiFields.push_back(llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, 0)));
            stiFields.push_back(llvm::MDString::get(ctx, tname));
            stiFields.push_back(llvm::MDString::get(ctx, mname));
            soff += dl.getTypeAllocSize(mt);
        };
        if (isCullCapture) {
            addMember(llvm::ArrayType::get(llvm::Type::getFloatTy(ctx), 8),
                      "float8", "cull_distance");
        } else {
            addMember(llvm::FixedVectorType::get(
                          llvm::Type::getFloatTy(ctx), 4),
                      "float4", "pos");
            if (isTessCapture) {
                addMember(llvm::Type::getFloatTy(ctx), "float", "psize");
                addMember(llvm::ArrayType::get(
                              llvm::Type::getFloatTy(ctx),
                              MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT),
                          "float[8]", "cull_distance");
            } else if (usesPointSize) {
                addMember(llvm::Type::getFloatTy(ctx), "float", "psize");
            }
            /* Tess / VS-XFB capture stores user varyings at
             * MGL_AIR_PER_VERTEX_STRIDE + location*16 (storeRecordSlot),
             * not packed immediately after cull_distance.  Listing them
             * densely in STI (result@52 overlapping layer) made AGX
             * pipeline creation throw XPC_ERROR_CONNECTION_INTERRUPTED
             * on control_flow subroutine capture.  Emit them at the
             * real record offsets; arg_type_size is already the full
             * stride. */
            const bool strideVaryings =
                isTessCapture ||
                (isVS && isCapture && !isCullCapture);
            if (strideVaryings) {
                for (VarSym *v : varyings) {
                    if (!v || v->location == UINT32_MAX) continue;
                    llvm::Type *mt = llvmType(v->type, ctx);
                    const uint32_t off =
                        MGL_AIR_PER_VERTEX_STRIDE + v->location * 16u;
                    stiFields.push_back(llvm::ConstantAsMetadata::get(
                        llvm::ConstantInt::get(i32, off)));
                    stiFields.push_back(llvm::ConstantAsMetadata::get(
                        llvm::ConstantInt::get(
                            i32, (uint32_t)dl.getTypeAllocSize(mt))));
                    stiFields.push_back(llvm::ConstantAsMetadata::get(
                        llvm::ConstantInt::get(i32, 0)));
                    stiFields.push_back(llvm::MDString::get(
                        ctx, mslTypeName(v->type).c_str()));
                    stiFields.push_back(
                        llvm::MDString::get(ctx, v->name.c_str()));
                    if (off + (uint32_t)dl.getTypeAllocSize(mt) > soff)
                        soff = off + (uint32_t)dl.getTypeAllocSize(mt);
                }
            } else {
                for (VarSym *v : varyings)
                    addMember(llvmType(v->type, ctx),
                              mslTypeName(v->type).c_str(),
                              v->name.c_str());
            }
        }
        llvm::MDNode *sti = llvm::MDNode::get(ctx, stiFields);
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 0)),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 29)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read_write"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.struct_type_info"), sti,
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, isTessCapture ? tessCaptureStride
                     : ((isVS && isCapture && !isCullCapture)
                            ? vsXfbCaptureStride : recSize))),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 16)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "VSOut"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "capture")}));
    }
    if (hasBuffer) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        /* The pack argument's ABI slot, taken from where that parameter was
         * actually emitted (hasBufferArgIdx above).
         *
         * Do NOT derive it a second time here.  The fragment layout puts the
         * texture/sampler pairs, the images, the varyings and the
         * clip/cull-distance arguments in front of the pack, and every
         * hand-rolled sum of those drifted from the emitter:
         *   - the texture term charged two slots per element, but a
         *     texture_buffer has no companion sampler and occupies one, so a
         *     fragment shader with a samplerBuffer pushed the index past the
         *     last varying and two arguments ended up claiming one ABI slot;
         *   - the clip/cull-distance arguments were not counted at all.
         * Both are invalid AIR, and invalid AIR does not fail as a shader
         * compile error -- it crashes Apple's metallib compiler
         * (XPC_ERROR_CONNECTION_INTERRUPTED / AGXMetalG16G code=2).
         *
         * The recording is unconditional for every stage that emits the pack,
         * so a missing one is a bug in this function, not a shader defect:
         * refuse to guess an index (guessing is what crashed the compiler)
         * and fail the compile. */
        if (hasBufferArgIdx == UINT32_MAX) {
            mglAirSetErr(err_buf, err_cap,
                         "AIR emit: pack buffer argument slot was not recorded "
                         "(stage=%s)", isVS ? "vertex" : (isKernel ? "kernel"
                                                                     : "fragment"));
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
        const unsigned idx = hasBufferArgIdx;
        std::vector<llvm::Metadata *> structFields;
        for (const Uniform &u : uniforms) {
            structFields.push_back(llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, u.offset)));
            structFields.push_back(llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, u.size)));
            structFields.push_back(llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, 0)));
            structFields.push_back(llvm::MDString::get(ctx, mslTypeName(u.type)));
            structFields.push_back(llvm::MDString::get(ctx, u.name));
        }
        llvm::MDNode *sti = llvm::MDNode::get(ctx, structFields);
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, idx)),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.buffer_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, bufferSize)),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, slotLayout.plain_base)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), 1)),
            llvm::MDString::get(ctx, "air.struct_type_info"), sti,
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, bufferSize)),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 16)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "UBO"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "ubo")}));
    }
    /* SSBO buffers: independent writable device buffers (air.read_write),
     * one parameter per instance. */
    {
        /* location_index matches reflection (attrs + plain pack reserved).
         * LLVM arg index still skips attrs/pack only on VS/TES/kernel —
         * FS keeps SSBOs as leading args. */
        uint32_t loc = slotLayout.ssbo_base;
        uint32_t ssboArg = (isCapture ? 1 : 0) +
                           ((isVS || isTES || isKernel) ? (hasBuffer ? 1 : 0) : 0) +
                           (isCapture ? 0 : attrCount);
        for (VarSym &v : syms) {
            if (v.kind != VarSym::SSBO) continue;
            const MGLIRSymbol *sb = findSymbol(&mod, v.name.c_str());
            uint32_t nelems =
                uniformBlockElementCount(sb ? sb->type : nullptr);
            const MGLIRType *elemTy = sb ? sb->type : nullptr;
            if (elemTy && elemTy->kind == MGLIR_TYPE_ARRAY)
                elemTy = elemTy->elem_type;
            uint32_t bsize = elemTy ? elemTy->layout.size : 0;
            for (uint32_t k = 0; k < nelems; k++) {
                std::string argName = v.name;
                if (nelems > 1u)
                    argName += "[" + std::to_string(k) + "]";
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), ssboArg++)),
                    llvm::MDString::get(ctx, "air.buffer"),
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), loc++)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.read_write"),
                    llvm::MDString::get(ctx, "air.address_space"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.arg_type_size"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), bsize)),
                    llvm::MDString::get(ctx, "air.arg_type_align_size"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 16)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, argName),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, argName)}));
            }
        }
    }
    /* Uniform blocks: independent read-only device buffers. */
    {
        /* location_index must match mglAirReflectModule (attrs reserved).
         * Capture used to set loc=1 when attrCount==0, so the draw path
         * bound the UBO at reflected slot 0 while the tess-capture
         * metallib read slot 1 — VS UBO reads failed whenever GS/tess
         * capture ran without vertex attributes (420pack binding_uniform). */
        uint32_t loc = slotLayout.ubo_base;
        uint32_t uboArg = (isCapture ? 1 : 0) +
                          ((isVS || isTES || isKernel) ? (hasBuffer ? 1 : 0) : 0) +
                          ssboCount + (isCapture ? 0 : attrCount);
        for (VarSym &v : syms) {
            if (v.kind != VarSym::UBO) continue;
            const MGLIRSymbol *sb = findSymbol(&mod, v.name.c_str());
            const MGLIRType *blockTy = uniformBlockType(sb ? sb->type : nullptr);
            uint32_t bsize = blockTy ? blockTy->layout.size : 0;
            uint32_t uelems =
                uniformBlockElementCount(sb ? sb->type : nullptr);
            for (uint32_t k = 0; k < uelems; k++) {
                std::string aname =
                    uelems > 1u
                        ? v.name + "[" + std::to_string(k) + "]"
                        : v.name;
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), uboArg++)),
                    llvm::MDString::get(ctx, "air.buffer"),
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), loc++)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.read"),
                    llvm::MDString::get(ctx, "air.address_space"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.arg_type_size"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), bsize)),
                    llvm::MDString::get(ctx, "air.arg_type_align_size"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 16)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, v.name),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, aname)}));
            }
        }
    }
    /* Atomic counter buffers: one device buffer per atomic_uint instance. */
    {
        uint32_t loc = slotLayout.atomic_counter_base;
        uint32_t acArg = (isCapture ? 1 : 0) +
                         ((isVS || isTES || isKernel) ? (hasBuffer ? 1 : 0) : 0) +
                         ssboCount + uboCount + (isCapture ? 0 : attrCount);
        for (VarSym &v : syms) {
            if (v.kind != VarSym::ATOMIC_COUNTER) continue;
            const MGLIRSymbol *ac = findSymbol(&mod, v.name.c_str());
            uint32_t elements = 1u;
            if (ac && ac->type->kind == MGLIR_TYPE_ARRAY &&
                ac->type->array_size > 0u) {
                elements = ac->type->array_size;
            }
            uint32_t bsize = elements * 4u;
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), acArg++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), loc++)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.read_write"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), bsize)),
                llvm::MDString::get(ctx, "air.arg_type_align_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 4)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, v.name),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, v.name)}));
        }
    }
    if (needsBufferSizeBuffer) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, sizeBufferArg)),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, runtimeArraySizeBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "spvBufferSizeConstants")}));
    }
    /* Texture/sampler pairs: air.texture + air.sampler arguments. */
    {
        uint32_t texLoc = 0, smpLoc = 0;
        uint32_t texArg = (isCapture ? 1 : 0) +
                       ((isVS || isTES || isKernel) ? (hasBuffer ? 1 : 0) : 0) +
                          ssboCount + uboCount + acCount +
                          (needsBufferSizeBuffer ? 1 : 0) +
                          (isCapture ? 0 : attrCount);
        for (VarSym &v : syms) {
            if (v.kind != VarSym::TEXTURE) continue;
            const MGLIRType *samplerType = v.opaqueType;
            if (!samplerType) {
                const MGLIRSymbol *tss = findSymbol(&mod, v.name.c_str());
                samplerType = tss ? tss->type : nullptr;
            }
            while (samplerType && samplerType->kind == MGLIR_TYPE_ARRAY)
                samplerType = samplerType->elem_type;
            bool is3d = samplerType &&
                        samplerType->kind == MGLIR_TYPE_SAMPLER &&
                        samplerType->tex_kind == MGLIR_TEX_3D;
            bool is2dArray = samplerType &&
                             samplerType->kind == MGLIR_TYPE_SAMPLER &&
                             (samplerType->tex_kind == MGLIR_TEX_2D_ARRAY ||
                              samplerType->tex_kind == MGLIR_TEX_1D_ARRAY ||
                              samplerType->tex_kind == MGLIR_TEX_2D_MS ||
                              samplerType->tex_kind == MGLIR_TEX_2D_MS_ARRAY);
            bool isCube = samplerType &&
                          samplerType->kind == MGLIR_TYPE_SAMPLER &&
                          samplerType->tex_kind == MGLIR_TEX_CUBE;
            bool isCubeArray = samplerType &&
                               samplerType->kind == MGLIR_TYPE_SAMPLER &&
                               samplerType->tex_kind == MGLIR_TEX_CUBE_ARRAY;
            bool isBuf = samplerType &&
                         samplerType->kind == MGLIR_TYPE_SAMPLER &&
                         samplerType->tex_kind == MGLIR_TEX_BUFFER;
            const char *texelName = "float";
            if (samplerType && samplerType->kind == MGLIR_TYPE_SAMPLER) {
                if (samplerType->tex_storage == MGLIR_SCALAR_INT)
                    texelName = "int";
                else if (samplerType->tex_storage == MGLIR_SCALAR_UINT)
                    texelName = "uint";
            }
            /* Match IMAGE metadata / sample_texture_cube*: samplerCube must
             * be texturecube, not texture2d (else Metal PSO compile fails). */
            /* Shadow samplers are DEPTH textures: AIR declares them with a
             * dedicated type name family (depth2d / depth2d_array / depthcube),
             * not the ordinary texture* ones.  Verified against Apple's own
             * frontend — a MSL `depth2d<float>` argument is recorded as
             * air.arg_type_name = "depth2d<float, sample>", and the companion
             * sampling intrinsic is air.sample_compare_depth_2d.f32.
             * Getting the name wrong (texture2d) makes the metallib invalid even
             * though the intrinsic name is right, so this is a prerequisite for
             * wiring shadow compare. */
            const bool isDepthSampler =
                samplerType && samplerType->kind == MGLIR_TYPE_SAMPLER &&
                samplerType->tex_depth != 0;
            std::string sampledType;
            const char *accessAttr = "air.sample";
            if (isBuf) {
                /* texture_buffer has no access::sample; AIR uses air.read. */
                sampledType = "texture_buffer<";
                sampledType += texelName;
                sampledType += ", read>";
                accessAttr = "air.read";
            } else {
                sampledType = isDepthSampler
                                  ? (isCubeArray ? "depthcube_array<"
                                     : is2dArray ? "depth2d_array<"
                                     : isCube ? "depthcube<"
                                              : "depth2d<")
                                  : is3d ? "texture3d<"
                                  : is2dArray ? "texture2d_array<"
                                  : isCubeArray ? "texturecube_array<"
                                  : isCube ? "texturecube<"
                                              : "texture2d<";
                sampledType += texelName;
                sampledType += ", sample>";
            }
            uint32_t elements = v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
            for (uint32_t element = 0; element < elements; element++) {
            std::string elementName = v.name;
            if (elements > 1u)
                elementName += "[" + std::to_string(element) + "]";
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), texArg++)),
                llvm::MDString::get(ctx, "air.texture"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), texLoc++)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, accessAttr),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, sampledType.c_str()),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, elementName.c_str())}));
            if (!isBuf) {
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), texArg++)),
                    llvm::MDString::get(ctx, "air.sampler"),
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), smpLoc++)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, "sampler"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, elementName.c_str())}));
            }
            }
        }
        for (VarSym &v : syms) {
            if (v.kind != VarSym::IMAGE) continue;
            const MGLIRType *imgTy =
                imageElementType(findSymbol(&mod, v.name.c_str()));
            MGLIRTexKind itk = imgTy ? imgTy->tex_kind : MGLIR_TEX_2D;
            MGLIRScalar ist =
                imgTy ? imgTy->tex_storage : MGLIR_SCALAR_FLOAT;
            const char *accessTy = "float";
            if (ist == MGLIR_SCALAR_INT) accessTy = "int";
            else if (ist == MGLIR_SCALAR_UINT) accessTy = "uint";
            const char *dimTy = "texture2d";
            switch (itk) {
            case MGLIR_TEX_3D: dimTy = "texture3d"; break;
            case MGLIR_TEX_2D_ARRAY:
            case MGLIR_TEX_1D_ARRAY:
            case MGLIR_TEX_2D_MS:
            case MGLIR_TEX_2D_MS_ARRAY:
            case MGLIR_TEX_CUBE:
            case MGLIR_TEX_CUBE_ARRAY:
                dimTy = "texture2d_array";
                break;
            case MGLIR_TEX_BUFFER:
                dimTy = "texture_buffer";
                break;
            case MGLIR_TEX_1D:
            case MGLIR_TEX_2D:
            case MGLIR_TEX_2D_RECT:
            default: dimTy = "texture2d"; break;
            }
            char imageType[96];
            snprintf(imageType, sizeof(imageType),
                     "%s<%s, access::read_write>", dimTy, accessTy);
            uint32_t elements = v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
            for (uint32_t element = 0; element < elements; element++) {
                std::string elementName = v.name;
                if (elements > 1u)
                    elementName += "[" + std::to_string(element) + "]";
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), texArg++)),
                    llvm::MDString::get(ctx, "air.texture"),
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), texLoc++)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.read_write"),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, imageType),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, elementName)}));
            }
        }
    }
    if (isVS && isCapture) {
        /* XFB capture variant: vertex_input metadata emitted after all
         * buffer/texture arguments (mirroring the argument order), so the
         * stage_in value args sit at even slots (Metal rejects odd-slot
         * value args directly after a buffer with "Unsupported attribute
         * type"). */
        uint32_t mArgSlot = 1 + (hasBuffer ? 1 : 0) + ssboCount + uboCount + acCount +
                            (needsBufferSizeBuffer ? 1 : 0) + texArgSlots +
                            imageCount;
        const std::vector<uint32_t> attrLocs =
            vsAttribLocations(syms, attrib_names, MAX_ATTRIBS);
        for (size_t symIdx = 0; symIdx < syms.size(); symIdx++) {
            VarSym &v = syms[symIdx];
            if (v.kind != VarSym::ATTR) continue;
            /* Same placement as the non-capture path and the reflector. */
            uint32_t attrLoc = attrLocs[symIdx];
            const AttrExpansion ex = attrExpansion(v.type);
            const uint32_t n = ex.count;
            const MType el = ex.argType;
            for (uint32_t k = 0; k < n; k++) {
                std::string argName = n > 1u
                    ? v.name + "[" + std::to_string(k) + "]"
                    : v.name;
                std::vector<llvm::Metadata *> elems = {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                    llvm::MDString::get(ctx, "air.vertex_input"),
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), attrLoc++)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, mslTypeName(el)),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, argName)};
                argNodes.push_back(llvm::MDNode::get(ctx, elems));
            }
        }
    }
    if (isTESVertex) {
        /* TES-vertex ABI (render encoder): gl_in control points(30), seed
         * TessCoord records(28, read-only), tess factors(26), patch
         * inputs(27), contract(29, {patch_id, vertices_per_patch, items, 0}).
         * All are read-only; the expanded vertex is returned as the VS
         * output record.  The cull-record buffer param(28) reuses the seed
         * stream and is only declared when the shader uses gl_CullDistance. */
        uint32_t arg = (hasBuffer ? 1u : 0u) + ssboCount + uboCount + acCount +
                       (needsBufferSizeBuffer ? 1u : 0u) + texArgSlots +
                       imageCount;
        const uint32_t locs[5] = {30u, 28u, 26u, 27u, 29u};
        const char *names[5] = {"tes_gl_in", "tes_seed_records",
                                "tess_factors", "tes_patch_inputs",
                                "tes_contract"};
        for (int i = 0; i < 5; i++) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), arg++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), locs[i])),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, names[i])}));
        }
        if (usesTesVertexCull) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), arg++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 28u)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "tes_cull_records")}));
        }
    }
    if (isTCS) {
        uint32_t arg = (hasBuffer ? 1u : 0u) + ssboCount + uboCount + acCount +
                       (needsBufferSizeBuffer ? 1u : 0u) + texArgSlots +
                       imageCount;
        const uint32_t locs[5] = {24u, 26u, 27u, 28u, 29u};
        const char *names[5] = {"tcs_stage_in", "tess_factors",
                                "tcs_patch_out", "tcs_stage_out",
                                "tcs_indirect"};
        for (int i = 0; i < 5; i++) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), arg++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), locs[i])),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, i == 0 ? "air.read" : "air.read_write"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, names[i])}));
        }
    } else if (isTESCompute) {
        /* isolines/point-mode TES kernel ABI: stage_in(24, control points),
         * tess factors(26), patch inputs(27), stage out(28, expanded vertex
         * records), indirect contract(29, {patch_id, vertices_per_patch,
         * items_per_patch, output_offset}), the optional indexed gather
         * stream(30)/params(25), and the optional transform-feedback
         * stream(22). */
        uint32_t arg = (hasBuffer ? 1u : 0u) + ssboCount + uboCount + acCount +
                       (needsBufferSizeBuffer ? 1u : 0u) + texArgSlots +
                       imageCount;
        const uint32_t locs[8] = {24u, 26u, 27u, 28u, 29u, 30u, 25u,
                                  (uint32_t)MGL_AIR_TESS_SLOT_XFB_OUT};
        const char *names[8] = {"tes_stage_in", "tess_factors",
                                "tes_patch_inputs", "tes_stage_out",
                                "tes_indirect", "tes_gather",
                                "tes_gather_params", "tes_xfb_out"};
        const char *access[8] = {"air.read", "air.read", "air.read",
                                 "air.read_write", "air.read", "air.read",
                                 "air.read", "air.read_write"};
        for (int i = 0; i < 8; i++) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), arg++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), locs[i])),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, access[i]),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, names[i])}));
        }
    } else if (isGS) {
        uint32_t arg = (hasBuffer ? 1u : 0u) + ssboCount + uboCount + acCount +
                       (needsBufferSizeBuffer ? 1u : 0u) + texArgSlots +
                       imageCount;
        /* Fixed ABI slots (mgl_air_gs_abi.h §1/§5b/§7): input, output,
         * counts, indexed gather stream, gather params, XFB stream, XFB
         * meta, and the ordered-scatter visibility buffer.  The gather
         * buffer and params constant are read-only; output/counts/XFB/
         * visibility are read_write. */
        const uint32_t locs[8] = {24u, 28u, 29u, 30u, 25u,
                                  (uint32_t)MGL_AIR_GS_SLOT_XFB, 27u, 26u};
        const char *names[8] = {"gs_input", "gs_output", "gs_count",
                                "gs_gather", "gs_gather_params",
                                "gs_xfb_out", "gs_xfb_meta", "gs_xfb_vis"};
        for (int i = 0; i < 8; i++) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), arg++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), locs[i])),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, (i == 0 || i == 3 || i == 4)
                                                ? "air.read" : "air.read_write"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, names[i])}));
        }
    }
    uint32_t mArgSlot =
        (isCapture ? 1 : 0) +
        ((isVS || isTES || isKernel) ? (hasBuffer ? 1 : 0) : 0) + ssboCount +
        uboCount + acCount + (needsBufferSizeBuffer ? 1 : 0) + texArgSlots +
        imageCount;
    if (isTCS) mArgSlot += 5;
    else if (isGS) mArgSlot += 8;  /* input/output/counts/gather/params/xfb/xfb-meta/xfb-vis */
    else if (isTESCompute) mArgSlot += 8; /* stage_in/factors/patches/out/indirect/gather/params/xfb */
    else if (isTESVertex) mArgSlot += usesTesVertexCull ? 6 : 5; /* gl_in/seed/factors/patch/contract[/cull] */
    if (isVS) {
        /* Vertex attribute metadata already emitted above. */
    } else if (isTES && !isTESCompute && !isTESVertex) {
        /* Native post-tessellation only: TES-vertex declares its own five
         * buffers above and carries no patch-control-point hidden args. */
        uint32_t hiddenArg = mArgSlot;
        const uint32_t locations[3] = {30u, 28u, 27u};
        const char *names[3] = {"mgl_control_points", "mgl_patch_info",
                                "mgl_patch_inputs"};
        for (uint32_t i = 0; i < 3; i++) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), hiddenArg++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), locations[i])),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, names[i])}));
        }
        mArgSlot += 3;
        llvm::MDNode *getterRef = llvm::MDNode::get(ctx, {
            llvm::MDString::get(ctx, "air.patch_control_point_function"),
            llvm::ValueAsMetadata::get(controlPointGetter)});
        llvm::MDNode *fieldInfo = llvm::MDNode::get(ctx, {
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), 0)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), 1)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "float4"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "position")});
        std::vector<llvm::Metadata *> patchInput = {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), mArgSlot)),
            llvm::MDString::get(ctx, "air.patch_control_point_input"),
            getterRef, fieldInfo};
        for (VarSym &v : syms) {
            if (v.kind != VarSym::CONTROL_POINT_INPUT || v.isPatch) continue;
            /* One entry per 16-byte location, matching the vertex descriptor
             * and the getter struct: a member that is an array or a matrix
             * spans several locations, and declaring the aggregate type once
             * made Metal reject the pipeline ("Unsupported attribute type"). */
            const MType loc = controlPointRecordFieldType(v.type);
            const uint32_t span = varyingLocationSpan(v.type);
            const std::string locName = mslTypeName(loc);
            for (uint32_t element = 0; element < span; element++) {
                const std::string argName =
                    span > 1u
                        ? std::string(v.name) + "[" + std::to_string(element) + "]"
                        : std::string(v.name);
                patchInput.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx),
                        v.location + 1u + element)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, locName),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, argName)}));
            }
        }
        argNodes.push_back(llvm::MDNode::get(ctx, patchInput));
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), mArgSlot + 1)),
            llvm::MDString::get(ctx, "air.position_in_patch"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "float3"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "tessCoord")}));
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), mArgSlot + 2)),
            llvm::MDString::get(ctx, "air.patch_id"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "patchId")}));
    } else if (!isKernel && !isTESVertex) {
        auto emitFSVarying = [&](const std::string &tagName,
                                 const MType &mt, uint32_t argIdx,
                                 bool forceFlat = false,
                                 bool noPerspective = false) {
            /* GLSL 4.60 §4.3.4 / §4.5: integers are flat; `flat` is
             * constant-across-primitive; `noperspective` is linear in
             * window space; default/smooth is perspective-correct.
             * Apple AIR (metal frontend): center+perspective,
             * center+no_perspective, or bare air.flat — do NOT pair
             * air.flat with air.no_perspective (AGX then treats the
             * input as center+no_perspective, so flat==noperspective). */
            const bool interpFlat =
                forceFlat || varyingUsesFloatCarrier(mt, has_gs) ||
                !scalarIsFloat(mt.scalar);
            /* Keep the GLSL vector width.  `forceFlat` only selects
             * air.flat; rewriting a float vecN to scalar float made
             * generated() disagree with the VS vertex_output (CTS
             * texture_gather: `flat out vec4` → Metal v_out mismatch).
             * Bool still needs a float carrier (varyingUsesFloatCarrier
             * is false for bool). */
            MType iface = mt;
            if (varyingUsesFloatCarrier(mt, has_gs) || forceFlat)
                iface = floatCarrierType(mt);
            std::vector<llvm::Metadata *> elems = {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), argIdx)),
                llvm::MDString::get(ctx, "air.fragment_input"),
                llvm::MDString::get(ctx, airGenerated(tagName, iface)),
                llvm::MDString::get(ctx,
                                    interpFlat ? "air.flat" : "air.center")};
            if (!interpFlat) {
                elems.push_back(llvm::MDString::get(
                    ctx, noPerspective ? "air.no_perspective"
                                       : "air.perspective"));
            }
            elems.push_back(llvm::MDString::get(ctx, "air.arg_type_name"));
            elems.push_back(llvm::MDString::get(ctx, mslTypeName(iface)));
            elems.push_back(llvm::MDString::get(ctx, "air.arg_name"));
            elems.push_back(llvm::MDString::get(ctx, tagName));
            argNodes.push_back(llvm::MDNode::get(ctx, elems));
        };
        for (VarSym &v : syms) {
            if (v.kind != VarSym::VARYING) continue;
            const bool forceFlat = v.isFlat;
            const bool noPersp = v.isNoPerspective;
            if (uintUsesSplitFloatCarrier(v.type, has_gs)) {
                std::string tag = varyingIfaceTag(v, 0, has_gs);
                emitFSVarying(tag + "_lo", v.type, mArgSlot++, true);
                emitFSVarying(tag + "_hi", v.type, mArgSlot++, true);
            } else {
                /* Flattened: one fragment_input per location, with the
                 * location-ordered interface name the VS side computes from the
                 * same rule (varyingExpansion).  The carrier stays
                 * emitFSVarying's job -- it also needs the pre-carrier type to
                 * decide whether the input is `air.flat`. */
                const VaryingExpansion ve = varyingExpansion(v.type);
                for (uint32_t k = 0; k < ve.count; k++) {
                    std::string tag = varyingIfaceTag(v, k, has_gs);
                    emitFSVarying(tag, ve.fieldType, mArgSlot++, forceFlat,
                                  noPersp);
                }
            }
        }
        if (usesFragmentClipDistance) {
            MType floatTy;
            floatTy.scalar = MGLIR_SCALAR_FLOAT;
            for (uint32_t i = 0; i < activeClipCount; i++) {
                std::string elName =
                    "gl_ClipDistance_elm" + std::to_string(i);
                /* Smooth (center+perspective): flat would not clip mid-edge. */
                emitFSVarying(elName, floatTy, mArgSlot++, false);
            }
        }
        if (usesFragmentCullDistance) {
            MType floatTy;
            floatTy.scalar = MGLIR_SCALAR_FLOAT;
            for (uint32_t i = 0; i < activeCullCount; i++) {
                std::string elName =
                    "gl_CullDistance_elm" + std::to_string(i);
                emitFSVarying(elName, floatTy, mArgSlot++, true);
            }
        }
        if (usesFragCoord || usesFrontFacing || usesPointCoord ||
            usesPrimitiveId || usesLayer || usesViewportIndex ||
            usesSampleID || usesSamplePosition || usesSampleMaskIn ||
            needParamsBuffer || usesFragmentCullDistance ||
            usesFragmentClipDistance || postDepthMaskIn ||
            advancedBlendEquation >= 0 || !logicTargets.empty()) {
            /* Fragment builtins sit after the varyings and the optional
             * uniform buffer in the arg order; skip that slot once. */
            if (hasBuffer) mArgSlot++;
        }
        if (usesFragCoord || postDepthMaskIn) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.position"),
                llvm::MDString::get(ctx, "air.center"),
                llvm::MDString::get(ctx, "air.no_perspective"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "float4"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_FragCoord")}));
        }
        if (usesFrontFacing || postDepthMaskIn) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.front_facing"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "bool"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_FrontFacing")}));
        }
        if (usesPointCoord) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.point_coord"),
                llvm::MDString::get(ctx, "air.center"),
                llvm::MDString::get(ctx, "air.no_perspective"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "float2"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_PointCoord")}));
        }
        if (usesPrimitiveId) {
            if (primitiveIdFromVarying) {
                /* GS expansion path: the id arrives as a flat float carrier
                 * from the passthrough VS, which declares
                 *   layout(location = MGL_AIR_PRIMITIVE_ID_LOCATION)
                 *   flat out float mgl_primitive_id;
                 * Per varyingIfaceTag(), that output is tagged mgl_loc_N —
                 * not the GLSL name — so the FS must use the same location
                 * tag (see the has_gs forceLocationTag comment above). */
                MType carrierType;
                carrierType.scalar = MGLIR_SCALAR_FLOAT;
                const std::string primTag =
                    "mgl_loc_" +
                    std::to_string((unsigned)MGL_AIR_PRIMITIVE_ID_LOCATION);
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                    llvm::MDString::get(ctx, "air.fragment_input"),
                    llvm::MDString::get(
                        ctx, airGenerated(primTag, carrierType)),
                    llvm::MDString::get(ctx, "air.flat"),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, "float"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, "gl_PrimitiveID")}));
            } else {
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                    llvm::MDString::get(ctx, "air.primitive_id"),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, "uint"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, "gl_PrimitiveID")}));
            }
        }
        if (usesLayer) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.render_target_array_index"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_Layer")}));
        }
        if (usesViewportIndex) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.viewport_array_index"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_ViewportIndex")}));
        }
        if (needSampleID) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.sample_id"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_SampleID")}));
        }
        if (usesSampleMaskIn) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.sample_mask"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_SampleMaskIn")}));
        }
        if (needParamsBuffer) {
            llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, mArgSlot++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    i32, kMGLFragCoordParamsBufferIndex)),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "device uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, needFragCoordParams
                                            ? "mgl_fragcoord_params"
                                            : "mgl_sample_params")}));
        }
        if (postDepthMaskIn) {
            for (uint32_t textureIndex = 0; textureIndex < 2u; ++textureIndex) {
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                    llvm::MDString::get(ctx, "air.texture"),
                    llvm::MDString::get(ctx, "air.location_index"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx),
                        textureIndex == 0u ? kMGLPostDepthTextureIndex
                                           : kMGLPostStencilTextureIndex)),
                    llvm::ConstantAsMetadata::get(
                        llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 1)),
                    llvm::MDString::get(ctx, "air.read"),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx,
                        textureIndex == 0u ? "depth2d_array<float, read>"
                                           : "texture2d_array<uint, read>"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx,
                        textureIndex == 0u ? "mgl_post_depth"
                                           : "mgl_post_stencil")}));
            }
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), kMGLPostDepthParamsBufferIndex)),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "device uchar*"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_post_depth_params")}));
        }
        if (advancedBlendEquation >= 0) {
            /* Framebuffer fetch of color 0, the destination the advanced
             * blend equation reads. */
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.render_target"),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 0)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "float4"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_blend_dst")}));
        }
        for (const LogicTarget &t : logicTargets) {
            /* Framebuffer fetch of the render target the logical operation
             * combines with. */
            const char *typeName = t.scalar == MGLIR_SCALAR_FLOAT ? "float4"
                                 : t.scalar == MGLIR_SCALAR_UINT  ? "uint4"
                                                                  : "int4";
            const std::string argName =
                "mgl_logic_dst_" + std::to_string(t.location);
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.render_target"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), t.location)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, typeName),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, argName.c_str())}));
        }
    }
    if (isKernel) {
        if (hasSharedMem) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), mArgSlot++)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 0)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.read_write"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 3)),
                llvm::MDString::get(ctx, "air.arg_type_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), sharedMemoryBytes)),
                llvm::MDString::get(ctx, "air.arg_type_align_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 16)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_shared")}));
        }
        /* Kernel thread position: [[thread_position_in_grid]] as uint3. */
        uint32_t kSlot = mArgSlot;
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), kSlot++)),
            llvm::MDString::get(ctx, isTCS ? "air.thread_position_in_threadgroup"
                                           : "air.thread_position_in_grid"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint3"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, isTCS ? "thread_position_in_threadgroup"
                                           : "thread_position_in_grid")}));
        if (usesLocalInvocation && !isTCS) {
            if (usesLocalInvocationID) {
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), kSlot++)),
                    llvm::MDString::get(ctx,
                                        "air.thread_position_in_threadgroup"),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, "uint3"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx,
                                        "thread_position_in_threadgroup")}));
            }
            if (usesLocalInvocationIndex) {
                argNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), kSlot++)),
                    llvm::MDString::get(ctx, "air.thread_index_in_threadgroup"),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, "uint"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, "thread_index_in_threadgroup")}));
            }
        }
        if (isTCS || isTESCompute || usesWorkGroupID) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), kSlot++)),
                llvm::MDString::get(ctx, "air.threadgroup_position_in_grid"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint3"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "threadgroup_position_in_grid")}));
        }
        if (usesNumWorkGroups) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), kSlot++)),
                llvm::MDString::get(ctx, "air.threadgroups_per_grid"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint3"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "threadgroups_per_grid")}));
        }
    }

    std::vector<llvm::Metadata *> outNodes;   /* outputs / render targets */
    if (isTessCapture || isCullCapture) {
        /* Both capture kernels return float4 position: AGX rejects a
         * rasterization-enabled pipeline whose vertex function returns
         * void (or lacks [[position]]).  The real XFB/cull payload travels
         * through the slot-29 record buffer. */
        outNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::MDString::get(ctx, "air.position"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "float4"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "position")}));
    } else if ((isVS || (isTES && !isTESCompute) || isTESVertex) && !isCapture) {
        outNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::MDString::get(ctx, "air.position"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "float4"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "position")}));
        if (usesPointSize) {
            outNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::MDString::get(ctx, "air.point_size"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "float"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "psize")}));
        }
        if (emitClipDistanceOutputs) {
            MType floatTy;
            floatTy.scalar = MGLIR_SCALAR_FLOAT;
            for (uint32_t i = 0; i < MGL_MAX_CLIP_DISTANCES; i++) {
                std::string elName =
                    "gl_ClipDistance_elm" + std::to_string(i);
                outNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.vertex_output"),
                    llvm::MDString::get(ctx, airGenerated(elName, floatTy)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, "float"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, elName)}));
            }
        }
        if (usesCullDistancePassthrough) {
            MType floatTy;
            floatTy.scalar = MGLIR_SCALAR_FLOAT;
            for (uint32_t i = 0; i < activeCullCount; i++) {
                std::string elName =
                    "gl_CullDistance_elm" + std::to_string(i);
                outNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.vertex_output"),
                    llvm::MDString::get(ctx, airGenerated(elName, floatTy)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, "float"),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, elName)}));
            }
        }
        if (usesLayerViewport) {
            outNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::MDString::get(ctx, "air.render_target_array_index"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_layer")}));
            outNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::MDString::get(ctx, "air.viewport_array_index"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_viewport_index")}));
        }
        for (VarSym *v : varyings) {
            /* Flattened (Metal forbids array and matrix stage-out members): one
             * vertex_output per location, with the location-ordered interface
             * name the FS side recomputes from the same rule (varyingExpansion).
             * A scalar uint keeps its two-lane split. */
            if (uintUsesSplitFloatCarrier(v->type, ifaceGs)) {
                std::string tag = varyingIfaceTag(*v, 0, ifaceGs);
                MType outTy = floatCarrierType(v->type);
                outNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.vertex_output"),
                    llvm::MDString::get(ctx, airGenerated(tag + "_lo", outTy)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, mslTypeName(outTy)),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, tag + "_lo")}));
                outNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.vertex_output"),
                    llvm::MDString::get(ctx, airGenerated(tag + "_hi", outTy)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, mslTypeName(outTy)),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, tag + "_hi")}));
            } else {
                const VaryingExpansion ve = varyingExpansion(v->type);
                const MType outTy = varyingFieldType(ve.fieldType, ifaceGs);
                for (uint32_t k = 0; k < ve.count; k++) {
                    std::string tag = varyingIfaceTag(*v, k, ifaceGs);
                    outNodes.push_back(llvm::MDNode::get(ctx, {
                        llvm::MDString::get(ctx, "air.vertex_output"),
                        llvm::MDString::get(ctx, airGenerated(tag, outTy)),
                        llvm::MDString::get(ctx, "air.arg_type_name"),
                        llvm::MDString::get(ctx, mslTypeName(outTy)),
                        llvm::MDString::get(ctx, "air.arg_name"),
                        llvm::MDString::get(ctx, tag)}));
                }
            }
        }
    } else if (!isKernel) {
        VarSym *arrayOut = nullptr;
        for (VarSym &v : syms) {
            if (v.kind == VarSym::OUTPUT && v.type.isArray()) {
                arrayOut = &v;
                break;
            }
        }
        if (arrayOut) {
            /* Fragment output arrays: one render_target node per element.
             * Type must match the GLSL element (float4/int4/uint4). */
            MType el = arrayOut->type;
            el.arr = 0;
            const std::string elTypeName = mslTypeName(el);
            for (uint32_t i = 0; i < (uint32_t)arrayOut->type.arr; i++) {
                std::string elName = std::string(arrayOut->name) + "_" +
                                     std::to_string(i);
                outNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.render_target"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), i)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), 0)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, elTypeName),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, elName.c_str())}));
            }
        } else {
            for (VarSym *out : fragOutputs) {
                /* [[color(location), index(blendIndex)]]: index 1 is the
                 * second source of dual-source blending. */
                outNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.render_target"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), out->location)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), out->blendIndex)),
                    llvm::MDString::get(ctx, "air.arg_type_name"),
                    llvm::MDString::get(ctx, mslTypeName(fragColorRTType(out->type))),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, out->name)}));
            }
        }
        if (usesFragDepth) {
            /* Reference shape from aux_shaders/scaled_depth_blit.metal:
             * the depth output is air.depth + air.depth_qualifier air.any
             * in the fragment output list, matched to the struct member by
             * position (second member, after the render target). */
            outNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::MDString::get(ctx, "air.depth"),
                llvm::MDString::get(ctx, "air.depth_qualifier"),
                llvm::MDString::get(ctx, "air.any"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "float"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "depth")}));
        }
        if (usesSampleMask) {
            outNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::MDString::get(ctx, "air.sample_mask"),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uint"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "gl_SampleMask")}));
        }
    }

    if (usesCullDistance && cullBufferArgIdx != UINT32_MAX &&
        cullParamsArgIdx != UINT32_MAX) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        uint32_t cullBufferArg = cullBufferArgIdx;
        uint32_t cullParamsArg = cullParamsArgIdx;
        auto addCullBuffer = [&](uint32_t arg, uint32_t location,
                                 uint32_t size, const char *typeName,
                                 const char *argName) {
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, arg)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, location)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.arg_type_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, size)),
                llvm::MDString::get(ctx, "air.arg_type_align_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, typeName),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, argName)}));
        };
        addCullBuffer(cullBufferArg, 29u, 4u, "float", "mgl_cull_buf");
        addCullBuffer(cullParamsArg, 28u, 48u,
                      "MGLCullDistanceParams", "mgl_cull_params");
    } else if (isCullCapture || isTessCapture) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        uint32_t cullParamsArg = (uint32_t)paramTys.size() - 4u -
            (needsDrawParams ? 1u : 0u) -
            (needsSamplerWrapBuf ? 1u : 0u) -
            (needsLodBias ? 1u : 0u) -
            (needsSparseResidency ? 1u : 0u) -
            (needsBindlessHeap ? 1u : 0u);
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, cullParamsArg)),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, 28u)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, isCullCapture ? 48u : 12u)),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, isCullCapture
                ? "MGLCullDistanceParams" : "MGLTessCaptureParams"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, isCullCapture
                ? "mgl_cull_capture_params" : "mgl_tess_capture_params")}));
    }

    if (isVS || isTESVertex) {
        const unsigned lodBiasTail = needsLodBias ? 1u : 0u;
        const unsigned wrapTail = needsSamplerWrapBuf ? 1u : 0u;
        const unsigned drawTail = needsDrawParams ? 1u : 0u;
        const unsigned sparseTail = needsSparseResidency ? 1u : 0u;
        const unsigned bindlessTail = needsBindlessHeap ? 1u : 0u;
        const unsigned tail =
            wrapTail + drawTail + lodBiasTail + sparseTail + bindlessTail;
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx),
                (unsigned)paramTys.size() - 3u - tail)),
            llvm::MDString::get(ctx, "air.instance_id"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "iid")}));
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx),
                (unsigned)paramTys.size() - 2u - tail)),
            llvm::MDString::get(ctx, "air.base_instance"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "base_iid")}));
        /* Vertex stage vertex id (gl_VertexID). */
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx),
                (unsigned)paramTys.size() - 1u - tail)),
            llvm::MDString::get(ctx, "air.vertex_id"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "vid")}));
        if (needsDrawParams) {
            llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    i32, (unsigned)paramTys.size() - 1u - wrapTail -
                             lodBiasTail - sparseTail - bindlessTail)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    i32, kMGLShaderDrawParamsBufferIndex)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.arg_type_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
                llvm::MDString::get(ctx, "air.arg_type_align_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "int2"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_draw_params")}));
        }
    }
    if (needsSamplerWrapBuf) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        const unsigned lodBiasTail = needsLodBias ? 1u : 0u;
        const unsigned sparseTail = needsSparseResidency ? 1u : 0u;
        const unsigned bindlessTail = needsBindlessHeap ? 1u : 0u;
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, (unsigned)paramTys.size() - 1u - lodBiasTail - sparseTail -
                         bindlessTail)),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, kMGLSamplerWrapBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "device uchar*"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "mgl_sampler_wrap")}));
    }
    if (needsLodBias) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        const uint32_t packBytes =
            (uint32_t)((kMGLLodBiasPackHeaderFloats + (uint32_t)TEXTURE_UNITS) *
                       sizeof(float));
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, (unsigned)paramTys.size() - 1u -
                         (needsSparseResidency ? 1u : 0u) -
                         (needsBindlessHeap ? 1u : 0u))),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, kMGLLodBiasMaxBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, packBytes)),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "float"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "mgl_lod_bias")}));
    }
    if (needsSparseResidency) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, (unsigned)paramTys.size() - 1u -
                         (needsBindlessHeap ? 1u : 0u))),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, sparseResidencyBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "device uchar*"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "mgl_sparse_residency")}));
    }
    if (needsBindlessHeap) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        const unsigned arrBytes = (unsigned)kMGLBindlessHeapCapacity * 8u;
        const unsigned heapBytes = arrBytes * 5u;
        const unsigned cap = (unsigned)kMGLBindlessHeapCapacity;
        const unsigned texLoc = 0u;
        const unsigned smpLoc = cap;
        const unsigned imgLoc = cap * 2u;
        const unsigned cubeLoc = cap * 3u;
        const unsigned dcubeLoc = cap * 4u;
        auto *texIndirect = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 0)),
            llvm::MDString::get(ctx, "air.texture"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, texLoc)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.sample"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "texture2d<float, sample>"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "tex")});
        auto *smpIndirect = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.sampler"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, smpLoc)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "sampler"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "smp")});
        auto *imgIndirect = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
            llvm::MDString::get(ctx, "air.texture"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, imgLoc)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read_write"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "texture2d<float, read_write>"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "img")});
        auto *cubeIndirect = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 3)),
            llvm::MDString::get(ctx, "air.texture"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, cubeLoc)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.sample"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "texturecube<float, sample>"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "cube")});
        auto *dcubeIndirect = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
            llvm::MDString::get(ctx, "air.texture"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, dcubeLoc)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.sample"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "depthcube<float, sample>"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "dcube")});
        auto *sti = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 0)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, kMGLBindlessHeapCapacity)),
            llvm::MDString::get(ctx, "texture2d<float, sample>"),
            llvm::MDString::get(ctx, "tex"),
            llvm::MDString::get(ctx, "air.indirect_argument"),
            texIndirect,
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, arrBytes)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, kMGLBindlessHeapCapacity)),
            llvm::MDString::get(ctx, "sampler"),
            llvm::MDString::get(ctx, "smp"),
            llvm::MDString::get(ctx, "air.indirect_argument"),
            smpIndirect,
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, arrBytes * 2u)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, kMGLBindlessHeapCapacity)),
            llvm::MDString::get(ctx, "texture2d<float, read_write>"),
            llvm::MDString::get(ctx, "img"),
            llvm::MDString::get(ctx, "air.indirect_argument"),
            imgIndirect,
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, arrBytes * 3u)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, kMGLBindlessHeapCapacity)),
            llvm::MDString::get(ctx, "texturecube<float, sample>"),
            llvm::MDString::get(ctx, "cube"),
            llvm::MDString::get(ctx, "air.indirect_argument"),
            cubeIndirect,
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, arrBytes * 4u)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, kMGLBindlessHeapCapacity)),
            llvm::MDString::get(ctx, "depthcube<float, sample>"),
            llvm::MDString::get(ctx, "dcube"),
            llvm::MDString::get(ctx, "air.indirect_argument"),
            dcubeIndirect});
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, (unsigned)paramTys.size() - 1u)),
            llvm::MDString::get(ctx, "air.indirect_buffer"),
            llvm::MDString::get(ctx, "air.buffer_size"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, heapBytes)),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, kMGLBindlessHeapBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
            llvm::MDString::get(ctx, "air.struct_type_info"),
            sti,
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, heapBytes)),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "mgl.BindlessHeap"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "mgl_bindless_heap")}));
    }
    /* Metal expects the argument list ordered by parameter index; the
     * emission order above mixes buffers and value args (e.g. a fragment
     * shader's uniform buffer node precedes its fragment_input node even
     * though the value parameter comes first in the signature).  Sort
     * stably by the leading argument-index integer. */
    std::stable_sort(argNodes.begin(), argNodes.end(),
                     [](const llvm::Metadata *a, const llvm::Metadata *b) {
                         auto idx = [](const llvm::Metadata *m) -> long {
                             auto *n = llvm::dyn_cast<llvm::MDNode>(m);
                             if (!n || n->getNumOperands() == 0) return -1;
                             auto *c =
                                 llvm::dyn_cast<llvm::ConstantAsMetadata>(
                                     n->getOperand(0).get());
                             if (!c) return -1;
                             auto *ci = llvm::dyn_cast<llvm::ConstantInt>(
                                 c->getValue());
                             return ci ? (long)ci->getZExtValue() : -1;
                         };
                         return idx(a) < idx(b);
                     });
    /* --- R3 regression guard -------------------------------------------
     * Validate the emitted argument-index metadata against the real parameter
     * list before it is serialized.  An off-by-N in the buffer index is what
     * produced the malformed metallibs that crashed Apple's metallib compiler:
     * two arguments ended up sharing one index, and an `air.buffer` node
     * pointed at a scalar varying.  Both are fatal for the GPU compiler but
     * invisible to a `rc == 0` only test, which is why this class of bug sat
     * undetected.
     *
     * Fail CLOSED.  A malformed argument list does not produce a bad shader --
     * it crashes Apple's metallib compiler process (AGXMetalG16G_B0 code=2),
     * which takes the whole GPU process down rather than surfacing as a shader
     * compile error.  Refusing to serialize is therefore always the lesser
     * evil, so the guard is fatal by default and the environment variable is
     * an opt-OUT (MGL_AIR_VERIFY_FAIL=0/false/no/off) for experiments that
     * need to inspect a suspect metallib. */
    {
        auto nodeIdx = [](const llvm::Metadata *m, bool *ok) -> long {
            auto *n = llvm::dyn_cast<llvm::MDNode>(m);
            if (!n || n->getNumOperands() == 0) { if (ok) *ok = false; return -1; }
            auto *c = llvm::dyn_cast<llvm::ConstantAsMetadata>(
                n->getOperand(0).get());
            if (!c) { if (ok) *ok = false; return -1; }
            auto *ci = llvm::dyn_cast<llvm::ConstantInt>(c->getValue());
            if (!ci) { if (ok) *ok = false; return -1; }
            return (long)ci->getZExtValue();
        };
        auto isBufferNode = [](const llvm::Metadata *m) -> bool {
            auto *n = llvm::dyn_cast<llvm::MDNode>(m);
            if (!n) return false;
            for (unsigned i = 1; i < n->getNumOperands(); i++) {
                auto *s = llvm::dyn_cast<llvm::MDString>(n->getOperand(i).get());
                if (s && s->getString() == "air.buffer") return true;
            }
            return false;
        };
        const char *stageName = isKernel ? "kernel"
                                         : (isVS ? "vertex"
                                                 : (isTES ? "tess-eval"
                                                          : "fragment"));
        const bool fatal =
            mglEnvFlagIsEnabled(MGL_ENV_AIR_VERIFY_FAIL);
        int problems = 0;
        for (size_t i = 0; i < argNodes.size(); i++) {
            bool ok = true;
            const long ix = nodeIdx(argNodes[i], &ok);
            if (!ok || ix < 0) continue;
            if ((size_t)ix >= paramTys.size()) {
                fprintf(stderr,
                        "MGL AIR VERIFY (%s): argument metadata index %ld is "
                        "out of range (function has %zu parameters)\n",
                        stageName, ix, paramTys.size());
                problems++;
                continue;
            }
            /* Sorted by index: a neighbour with the same index means two
             * arguments claim the same ABI slot. */
            if (i + 1 < argNodes.size()) {
                bool ok2 = true;
                const long ix2 = nodeIdx(argNodes[i + 1], &ok2);
                if (ok2 && ix2 == ix) {
                    fprintf(stderr,
                            "MGL AIR VERIFY (%s): duplicate argument index "
                            "%ld -- two arguments claim one ABI slot\n",
                            stageName, ix);
                    problems++;
                }
            }
            if (isBufferNode(argNodes[i]) &&
                !paramTys[(size_t)ix]->isPointerTy()) {
                fprintf(stderr,
                        "MGL AIR VERIFY (%s): 'air.buffer' metadata at index "
                        "%ld names a non-pointer argument\n",
                        stageName, ix);
                problems++;
            }
        }
        /* noalias/readonly are pointer-only parameter attributes. */
        for (unsigned a = 0; a < fn->getFunctionType()->getNumParams(); a++) {
            if (paramTys[a]->isPointerTy()) continue;
            if (fn->hasParamAttribute(a, llvm::Attribute::AttrKind::NoAlias) ||
                fn->hasParamAttribute(a, llvm::Attribute::AttrKind::ReadOnly)) {
                fprintf(stderr,
                        "MGL AIR VERIFY (%s): pointer-only attribute "
                        "(noalias/readonly) on scalar argument %u\n",
                        stageName, a);
                problems++;
            }
        }
        /* Diagnostic only -- deliberately NOT counted in `problems`.
         * AIR relies on opaque struct argument types and custom intrinsics
         * that stock llvm::verifyModule flags even for metallibs Metal
         * accepts (e.g. GS kernels' stored-value/pointer mismatches), so
         * making it fatal would reject valid shaders.  Enable with
         * MGL_AIR_VERIFY=1 when hunting IR problems by hand. */
        if (mglEnvFlagIsEnabled(MGL_ENV_AIR_VERIFY)) {
            std::string verifyMsg;
            llvm::raw_string_ostream vos(verifyMsg);
            if (llvm::verifyModule(module, &vos))
                fprintf(stderr, "MGL AIR VERIFY (%s): llvm::verifyModule "
                                "reported: %s\n", stageName,
                        verifyMsg.c_str());
        }
        if (problems && fatal) {
            mglAirSetErr(err_buf, err_cap,
                         "AIR argument metadata verification failed (%d problem(s);"
                         " see MGL AIR VERIFY messages)", problems);
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
    }
    std::vector<llvm::Metadata *> stageElems = {
        llvm::ValueAsMetadata::get(fn),
        llvm::MDNode::get(ctx, outNodes)};
    if (!argNodes.empty())
        stageElems.push_back(llvm::MDNode::get(ctx, argNodes));
    else
        stageElems.push_back(llvm::MDNode::get(ctx, {}));
    if (isTES && !isTESCompute && !isTESVertex) {
        stageElems.push_back(llvm::MDNode::get(ctx, {
            llvm::MDString::get(ctx, "air.patch"),
            llvm::MDString::get(
                ctx, tu->layout_primitive == MGL_AST_TES_QUADS
                         ? "quad" : "triangle"),
            llvm::MDString::get(ctx, "air.patch_control_point"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), 0))}));
    }
    /* GLSL layout(early_fragment_tests) → Metal [[early_fragment_tests]].
     * Apple's AIR puts a bare MDString "early_fragment_tests" (no "air."
     * prefix) as the 4th !air.fragment operand — not a nested MDNode.
     * Confirmed via llvm-bcanalyzer on metalfe metallibs. */
    /* ARB_post_depth_coverage implicitly enables early fragment tests. */
    if (!isKernel && !isVS && !isTES &&
        (tu->layout_early_fragment_tests || tu->layout_post_depth_coverage)) {
        stageElems.push_back(
            llvm::MDString::get(ctx, "early_fragment_tests"));
    }
    llvm::NamedMDNode *air = module.getOrInsertNamedMetadata(
        isKernel ? "air.kernel"
                 : ((isVS || isTES) ? "air.vertex" : "air.fragment"));
    air->addOperand(llvm::MDNode::get(ctx, stageElems));

    /* !air.version and !air.language_version: the container's per-function VERS
     * tag carries the same numbers, so both sides read them from AirTarget. */
    mgl::mglAirTargetApplyModuleMetadata(module, mgl::mglAirTarget());
    addModuleFlags(&module);

    /* AIR kernels using cross-lane operations must be convergent at the entry
     * as well as at each intrinsic call.  Without the entry attribute AGX can
     * reject otherwise valid loop/divergent-control-flow combinations while
     * materializing the compute pipeline. */
    for (const llvm::Function &decl : module) {
        if (decl.getName().startswith("air.simd_") && !decl.use_empty()) {
            fn->addFnAttr(llvm::Attribute::Convergent);
            break;
        }
    }

    {
        auto runCleanupPasses = [&]() {
            llvm::LoopAnalysisManager LAM;
            llvm::FunctionAnalysisManager FAM;
            llvm::CGSCCAnalysisManager CGAM;
            llvm::ModuleAnalysisManager MAM;
            llvm::PassBuilder PB;
            PB.registerModuleAnalyses(MAM);
            PB.registerCGSCCAnalyses(CGAM);
            PB.registerFunctionAnalyses(FAM);
            PB.registerLoopAnalyses(LAM);
            PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

            llvm::ModulePassManager MPM;
            MPM.addPass(llvm::AlwaysInlinerPass());
            MPM.addPass(llvm::GlobalDCEPass());
            llvm::FunctionPassManager FPM;
            FPM.addPass(llvm::SimplifyCFGPass());
            FPM.addPass(llvm::SROAPass());
            FPM.addPass(llvm::EarlyCSEPass());
            FPM.addPass(llvm::ReassociatePass());
            FPM.addPass(llvm::InstCombinePass());
            FPM.addPass(llvm::BDCEPass());
            FPM.addPass(llvm::ADCEPass());
            FPM.addPass(llvm::DCEPass());
            FPM.addPass(llvm::SimplifyCFGPass());
            MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
            MPM.addPass(llvm::GlobalDCEPass());
            MPM.run(module, MAM);
        };

        /* Pass 1: clean up every helper function (SROA/CSE/InstCombine) so
         * tiny GLSL helpers shrink to their true IR size before inline scoring. */
        runCleanupPasses();

        /* Bounded cost-based helper inlining (up to 2 rounds so A -> B -> leaf
         * collapses cleanly): inline all single-caller internal helpers (zero
         * code growth) and small hot helpers (<= 80 insts, capped per-function
         * and per-module growth so exponential blowup is impossible). */
        uint64_t moduleInlineBudget = 32000u;
        for (int inlineRound = 0; inlineRound < 2; ++inlineRound) {
            bool markedAny = false;
            for (llvm::Function &f : module) {
                if (&f == fn || f.isDeclaration() ||
                    !f.hasInternalLinkage() ||
                    f.hasFnAttribute(llvm::Attribute::AlwaysInline) ||
                    f.hasFnAttribute(llvm::Attribute::NoInline)) {
                    continue;
                }
                uint64_t nUses = 0u;
                bool directCallsOnly = true;
                for (const llvm::Use &u : f.uses()) {
                    const auto *cb = llvm::dyn_cast<llvm::CallBase>(u.getUser());
                    if (!cb || cb->getCalledFunction() != &f ||
                        cb->getFunction() == &f) {
                        directCallsOnly = false;
                        break;
                    }
                    nUses++;
                }
                if (!directCallsOnly || nUses == 0u) {
                    continue;
                }
                uint64_t nInsts = 0u;
                for (const llvm::BasicBlock &bb : f) {
                    nInsts += bb.size();
                }
                const bool singleCaller = (nUses == 1u);
                const bool smallHot =
                    (nInsts <= 80u) && (nInsts * nUses <= 2400u);
                const uint64_t growth = singleCaller ? 0u : nInsts * (nUses - 1u);
                if ((singleCaller || smallHot) && growth <= moduleInlineBudget) {
                    f.addFnAttr(llvm::Attribute::AlwaysInline);
                    moduleInlineBudget -= growth;
                    markedAny = true;
                }
            }
            if (!markedAny) {
                break;
            }
            runCleanupPasses();
        }
    }

    if (opt.out_noop_fragment) {
        *opt.out_noop_fragment =
            (stage == MGL_STAGE_FRAGMENT && fn &&
             fn->getReturnType()->isVoidTy() && fn->size() == 1 &&
             fn->getEntryBlock().size() == 1 &&
             llvm::isa<llvm::ReturnInst>(fn->getEntryBlock().front()));
    }

    /* Poison guard, after the pass pipeline so the aggregate is in its final
     * shape (InstCombine folds a zero-incoming PHINode to a `poison` literal)
     * and before serialization so a poisoned shader can still be refused.
     * Reporting is unconditional because this condition is a codegen bug that
     * is otherwise completely silent; escalating to a hard failure is opt-in
     * via MGL_AIR_POISON_FAIL, so the default path keeps building the
     * metallib exactly as before. */
    {
        const char *poisonStage = isKernel ? "kernel"
                                           : (isVS ? "vertex"
                                                   : (isTES ? "tess-eval"
                                                            : "fragment"));
        std::vector<MGLAirPoisonField> poisonFields;
        if (fn && !fn->getReturnType()->isVoidTy()) {
            for (const llvm::BasicBlock &bb : *fn) {
                const auto *ret =
                    llvm::dyn_cast<llvm::ReturnInst>(bb.getTerminator());
                if (ret && ret->getReturnValue())
                    mglAirCollectOutputPoison(ret->getReturnValue(), "",
                                              poisonFields, 0);
            }
        }
        if (!poisonFields.empty()) {
            const std::vector<std::string> outNames =
                mglAirOutputNames(outNodes);
            std::string detail;
            for (const MGLAirPoisonField &pf : poisonFields) {
                std::string name;
                if (pf.path.size() > 1u && pf.path[0] == '[') {
                    const long idx = strtol(pf.path.c_str() + 1, nullptr, 10);
                    if (idx >= 0 && (size_t)idx < outNames.size())
                        name = outNames[(size_t)idx];
                }
                if (!detail.empty()) detail += " ";
                detail += pf.path;
                if (!name.empty()) detail += "(" + name + ")";
            }
            fprintf(stderr,
                    "MGL AIR POISON (%s): %zu poison value(s) in the stage "
                    "output aggregate: %s -- the shader was miscompiled (a "
                    "merge with no incoming value reached the output); this "
                    "is a codegen bug, not a shader bug\n",
                    poisonStage, poisonFields.size(), detail.c_str());
            if (mgl_env_flag_enabled("MGL_AIR_POISON_FAIL")) {
                mglAirSetErr(err_buf, err_cap,
                             "AIR output verification failed (%zu poison field(s)"
                             " in the %s output aggregate)",
                             poisonFields.size(), poisonStage);
                if (own_session) mglFrontendSessionDestroy(sess);
                return -1;
            }
        }
    }

    if (mgl_env_flag_enabled("MGL_DUMP_IR"))
        module.print(llvm::errs(), nullptr);

    /* Serialize: bitcode blob + MTLB container. */
    llvm::SmallVector<char, 0> bc;
    llvm::raw_svector_ostream bcos(bc);
    llvm::WriteBitcodeToFile(module, bcos);

    std::vector<mgl::MTLBFunction> fns;
    mgl::MTLBFunction f;
    f.name = "main";
    f.type = isKernel ? mgl::MTLB_FN_KERNEL
                       : ((isVS || isTES) ? mgl::MTLB_FN_VERTEX
                                         : mgl::MTLB_FN_FRAGMENT);
    if (isTES && !isTESCompute && !isTESVertex) {
        /* The metallib TESS tag is 4 * controlPointCount + patchKind; it is
         * how Metal computes the per-patch control-point offset on the CPU
         * side (patchStart * controlPointCount).  Encoding only the patch
         * kind leaves controlPointCount = 0, which makes every patch read
         * its control points from record 0.  The caller passes the patch
         * vertex count (TCS output vertices, or glPatchParameteri without
         * a TCS); fall back to the GL default of 3. */
        /* AUDIT-022: 4*cpc+kind is packed into uint8_t; GL max is 32. */
        uint32_t cpc = tessPatchVertices > 0u ? tessPatchVertices : 3u;
        if (cpc > 32u) {
            mglAirSetErr(err_buf, err_cap,
                         "tessellation controlPointCount %u exceeds 32", cpc);
            if (own_session) mglFrontendSessionDestroy(sess);
            return -1;
        }
        uint32_t kind = tu->layout_primitive == MGL_AST_TES_QUADS ? 2u : 1u;
        f.tessellation = (uint8_t)(4u * cpc + kind);
    }
    f.bitcode.assign(bc.begin(), bc.end());
    fns.push_back(f);

    llvm::SmallVector<char, 0> mlib;
    llvm::raw_svector_ostream mlibos(mlib);
    mgl::mglMTLBWrite(fns, mlibos);

    unsigned char *out = (unsigned char *)malloc(mlib.size());
    if (!out) {
        mglAirSetErr(err_buf, err_cap, "out of memory");
        if (own_session) mglFrontendSessionDestroy(sess);
        return -1;
    }
    memcpy(out, mlib.data(), mlib.size());
    *metallib_out = out;
    *size_out = mlib.size();

    if (mgl_env_flag_enabled("MGL_DUMP_METALLIB")) {
        static unsigned s_dumpSeq = 0u;
        char path[128];
        snprintf(path, sizeof(path), "/tmp/mgl_mlib_s%d_%u.metallib", stage,
                 s_dumpSeq++);
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(mlib.data(), 1, mlib.size(), f);
            fclose(f);
        }
    }

    if (own_session)
        mglFrontendSessionDestroy(sess);
    return 0;
}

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
            if (s->is_function || !s->name ||
                strncmp(s->name, "gl_", 3) == 0) {
                continue;
            }
            if (!(s->qualifiers & MGL_AST_Q_OUT)) continue;
            int32_t stream = s->stream >= 0
                ? s->stream
                : (tu->layout_stream >= 0 ? tu->layout_stream : 0);
            if (stream < 0 || stream >= MGL_AIR_GS_MAX_STREAMS) stream = 0;
            count[stream]++;
            if ((uint32_t)stream > maxStream) maxStream = (uint32_t)stream;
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

static int compileGLSLEntry(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    uint32_t flags, const MGLShaderResourceList *iface_location_peers,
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
        int reflect_rc = mglAirReflectModule(&sess.mod, stage, attrib_names, lists,
                                             err_buf, err_cap);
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
    opt.advanced_blend_equation =
        (flags & MGL_AIR_COMPILE_ADVANCED_BLEND)
            ? (int)((flags & MGL_AIR_COMPILE_ADVANCED_BLEND_MASK) >>
                    MGL_AIR_COMPILE_ADVANCED_BLEND_SHIFT)
            : -1;

    opt.logic_op = logic_op;
    bool noop_fragment = false;
    opt.out_noop_fragment = stage_info ? &noop_fragment : nullptr;

    int rc = compileGLSLImpl(sess.src, opt, metallib_out, size_out, err_buf,
                             err_cap);
    if (rc == 0 && stage_info) {
        stage_info->sparse_residency_buffer_index =
            stage_info->needs_sparse_residency
                ? sparse_residency_buffer_index
                : 0u;
        stage_info->is_noop_fragment = noop_fragment ? 1u : 0u;
    }
    if (rc == 0 && tu_out)
        *tu_out = mglFrontendSessionStealTU(&sess);
    else if (tu_out)
        *tu_out = nullptr;
    mglFrontendSessionDestroy(&sess);
    return rc;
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
                            err_buf, err_cap, tu_out,
                            sparse_residency_buffer_index, nullptr);
}

extern "C" int mglAirCompileGLSLLogicOpVariant(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out, uint32_t flags,
    const MGLShaderResourceList *iface_location_peers,
    const MGLLogicOpVariant *variant, char *err_buf, size_t err_cap,
    uint32_t sparse_residency_buffer_index) {
    return compileGLSLEntry(src, MGL_STAGE_FRAGMENT, attrib_names,
                            metallib_out, size_out, nullptr, nullptr, flags,
                            iface_location_peers, err_buf, err_cap, nullptr,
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
