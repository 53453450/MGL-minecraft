/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Internal cross-TU declarations for the split AIR compiler backend
 * (Phase 6.1: air_fragment.cpp, air_intrinsics.cpp, air_resources.cpp,
 * air_tess.cpp, air_module.cpp, air_mesh_gs.cpp).
 */

#ifndef MGL_AIR_BACKEND_INTERNAL_H
#define MGL_AIR_BACKEND_INTERNAL_H

#include <cstdint>
#include <map>
#include <string>

#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "mgl_air_codegen.h"
#include "mgl_air_expr_support.h"
#include "mgl_air_gs_abi.h"
#include "mgl_air_matrix.h"
#include "mgl_air_tess_abi.h"
#include "mgl_air_type.h"
#include "mgl_air_varsym.h"
#include "mgl_shader_abi.h"

struct MGLExpr;
struct MGLIRModule;

namespace mgl::air {

/* ---- Shared inline helpers ---------------------------------------------- */

inline MType controlPointLocationType(const MType &t)
{
    MType el = t;
    if (el.isArray() && el.arr > 0) el.arr = 0;
    if (el.isMatrix() && el.cols > 0) el = matrixColumnType(el);
    return el;
}

inline bool isMatrixArray(const MType &t)
{
    return t.isArray() && t.arr > 0 && t.isMatrix() && t.cols > 0;
}

struct VaryingExpansion {
    uint32_t count = 1;
    MType fieldType;
};

inline VaryingExpansion varyingExpansion(const MType &t)
{
    VaryingExpansion e;
    e.count = varyingLocationSpan(t);
    e.fieldType = controlPointLocationType(t);
    return e;
}

/* GL's dFdy runs toward +y in window space; scale Metal's by the sign the
 * fragment parameters publish for the target's row order. */
inline llvm::Value *applyDerivYSign(Codegen &cg, llvm::Value *dy)
{
    if (!dy || !cg.derivYSign) return dy;
    llvm::Value *sign = cg.derivYSign;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(dy->getType())) {
        llvm::Value *splat = llvm::UndefValue::get(vt);
        for (uint32_t i = 0; i < vt->getNumElements(); i++)
            splat = cg.b->CreateInsertElement(splat, sign, i);
        sign = splat;
    }
    return cg.b->CreateFMul(dy, sign);
}

/* Native TES per-patch draws: Metal patch_id is always 0; the runtime
 * stamps the global patch index in mgl_patch_info[2] (slot 28). */
inline llvm::Value *tessPatchIndexForStageIn(Codegen &cg)
{
    if (cg.isTessEval && !cg.isTESCompute && !cg.isTESVertex &&
        cg.indirectPtr) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Value *info = cg.b->CreateBitCast(
            cg.indirectPtr, i32->getPointerTo(1));
        return cg.b->CreateAlignedLoad(
            i32, cg.b->CreateGEP(i32, info, cg.b->getInt32(2)),
            llvm::Align(4));
    }
    return cg.patchId;
}

inline llvm::Value *defaultCullDistances(Codegen &cg)
{
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *result = llvm::UndefValue::get(llvm::ArrayType::get(
        f32, MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT));
    for (uint32_t i = 0; i < MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT; i++) {
        result = cg.b->CreateInsertValue(
            result, llvm::ConstantFP::get(f32, 1.0), i);
    }
    return result;
}

inline llvm::Value *defaultClipDistances(Codegen &cg)
{
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *result = llvm::UndefValue::get(llvm::ArrayType::get(
        f32, MGL_MAX_CLIP_DISTANCES));
    for (uint32_t i = 0; i < MGL_MAX_CLIP_DISTANCES; i++) {
        result = cg.b->CreateInsertValue(
            result, llvm::ConstantFP::get(f32, 1.0), i);
    }
    return result;
}

/* ---- Cross-TU declarations ---------------------------------------------- */

/* mgl_air_backend.cpp */
llvm::Value *emitExpr(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                      const std::map<std::string, MType> &locals);

/* air_fragment.cpp */
llvm::Value *defaultClipPosition(Codegen &cg);
llvm::Value *emitPostDepthCoverageMask(Codegen &cg,
                                       llvm::Value *shadedSample,
                                       llvm::Value *numSamples);
llvm::Value *emitInterpolateAtOffsetValue(Codegen &cg, llvm::Value *v,
                                          llvm::Value *offset);
llvm::Value *emitSamplePositionFromId(Codegen &cg, llvm::Value *sampleId,
                                      llvm::Value *numSamples);
llvm::Value *emitInterpolateAtBuiltin(
    Codegen &cg, const MGLExpr *e, const char *name, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);
MType fragColorRTType(const MType &t);
llvm::Value *assembleReturn(Codegen &cg);

} /* namespace mgl::air */

#endif /* MGL_AIR_BACKEND_INTERNAL_H */
