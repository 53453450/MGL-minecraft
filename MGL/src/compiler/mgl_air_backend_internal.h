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
#include <functional>
#include <string>
#include <vector>

#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Type.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Value.h"
#include "mgl_glsl_ast.h"

#include "mgl_air_codegen.h"
#include "mgl_air_gs_abi.h"
#include "mgl_air_tess_abi.h"
#include "mgl_shader_abi.h"
#include "mgl_buffer_slots.h"
#include "mgl_buffer_layout.h"

struct MGLExpr;
struct MGLIRModule;
struct MGLIRSymbol;
struct MGLIRType;
struct MGLStmt;
struct MGLSubroutineType;
struct MGLFrontendSession;
struct MGLLogicOpVariant;
struct MGLTranslationUnit;

namespace mgl::air {

/* ---- Shared inline helpers ---------------------------------------------- */

inline llvm::Value *samplerTexValue(Codegen &cg, const char *name) {
    auto t = cg.resources.texValues.find(name);
    if (t != cg.resources.texValues.end()) return t->second;
    auto l = cg.lvalues.find(name);
    if (l != cg.lvalues.end()) return l->second;
    return nullptr;
}

inline MType controlPointLocationType(const MType &t)
{
    MType el = t;
    if (el.isArray() && el.arr > 0) el.arr = 0;
    if (el.isMatrix() && el.cols > 0) el = matrixColumnType(el);
    return el;
}

inline bool controlPointSlotIsIntCarrier(const MType &slot)
{
    return varyingNeedsFloatRecordCarrier(slot) &&
           slot.scalar != MGLIR_SCALAR_DOUBLE;
}

inline llvm::Value *extractControlPointField(Codegen &cg, llvm::Value *record,
                                             uint32_t base, const MType &type)
{
    const uint32_t span = varyingLocationSpan(type);
    const MType slotType = controlPointLocationType(type);
    const bool intCarrier = controlPointSlotIsIntCarrier(slotType);
    auto slot = [&](uint32_t loc) -> llvm::Value * {
        llvm::Value *v = cg.b->CreateExtractValue(record, loc);
        if (intCarrier)
            v = decodeFloatCarrier(cg, v, slotType.scalar,
                                   llvmType(slotType, *cg.ctx));
        return v;
    };
    if (span <= 1u) return slot(base);
    llvm::Value *agg = llvm::UndefValue::get(llvmType(type, *cg.ctx));
    if (type.isArray() && type.isMatrix() && type.arr > 0 && type.cols > 0) {
        const MType col = matrixColumnType(type);
        uint32_t loc = base;
        for (uint32_t element = 0; element < (uint32_t)type.arr; element++) {
            llvm::Value *mat = llvm::UndefValue::get(llvmType(col, *cg.ctx));
            for (uint32_t c = 0; c < (uint32_t)type.cols; c++) {
                mat = cg.b->CreateInsertValue(
                    mat, cg.b->CreateExtractValue(record, loc++), c);
            }
            agg = cg.b->CreateInsertValue(agg, mat, element);
        }
        return agg;
    }
    for (uint32_t k = 0; k < span; k++)
        agg = cg.b->CreateInsertValue(agg, slot(base + k), k);
    return agg;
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

struct VaryingStructLeaf {
    MType type;
    std::string suffix;
    std::vector<unsigned> indices;
};

inline bool isStructVarying(const VarSym &v)
{
    if (!v.irType) return false;
    if (v.irType->kind == MGLIR_TYPE_STRUCT) return true;
    return v.irType->kind == MGLIR_TYPE_ARRAY && v.irType->elem_type &&
           v.irType->elem_type->kind == MGLIR_TYPE_STRUCT;
}

inline void collectVaryingStructLeaves(const MGLIRType *ir,
                                       const std::string &prefix,
                                       std::vector<unsigned> &path,
                                       std::vector<VaryingStructLeaf> &out)
{
    if (!ir) return;
    if (ir->kind == MGLIR_TYPE_STRUCT) {
        for (uint32_t i = 0; i < ir->member_count; i++) {
            path.push_back(i);
            collectVaryingStructLeaves(ir->members[i],
                                       prefix + "_m" + std::to_string(i),
                                       path, out);
            path.pop_back();
        }
        return;
    }
    if (ir->kind == MGLIR_TYPE_ARRAY && ir->elem_type) {
        uint32_t n = ir->array_size ? ir->array_size : 1u;
        for (uint32_t el = 0; el < n; el++) {
            path.push_back(el);
            collectVaryingStructLeaves(ir->elem_type,
                                       prefix + "_" + std::to_string(el),
                                       path, out);
            path.pop_back();
        }
        return;
    }
    if (ir->kind == MGLIR_TYPE_MATRIX) {
        MType mt = typeFromIR(ir);
        MType colTy = matrixColumnType(mt);
        for (uint32_t c = 0; c < mt.cols; c++) {
            path.push_back(c);
            out.push_back({colTy, prefix + "_c" + std::to_string(c), path});
            path.pop_back();
        }
        return;
    }
    out.push_back({typeFromIR(ir), prefix, path});
}

inline std::vector<VaryingStructLeaf> varyingStructLeaves(const VarSym &v)
{
    std::vector<VaryingStructLeaf> out;
    std::vector<unsigned> path;
    collectVaryingStructLeaves(v.irType, "", path, out);
    return out;
}

inline uint32_t varyingStructArgCount(const VarSym &v, bool has_gs)
{
    uint32_t count = 0;
    for (const VaryingStructLeaf &leaf : varyingStructLeaves(v))
        count += uintUsesSplitFloatCarrier(leaf.type, has_gs) ? 2u : 1u;
    return count;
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


inline MGLIRScalar scalarFromType(llvm::Type *t) {
    if (auto *fv = llvm::dyn_cast<llvm::FixedVectorType>(t))
        t = fv->getElementType();
    if (t->isFloatingPointTy()) return MGLIR_SCALAR_FLOAT;
    if (t->isIntegerTy(1)) return MGLIR_SCALAR_BOOL;
    if (t->isIntegerTy(32)) return MGLIR_SCALAR_INT;
    return MGLIR_SCALAR_FLOAT;
}

inline void storeStageOut(Codegen &cg, const char *name, llvm::Value *v)
{
    if (!name || !v) return;
    auto it = cg.outPtrs.find(name);
    if (it == cg.outPtrs.end()) return;
    cg.b->CreateStore(v, it->second);
}

inline MGLIRScalar astBaseToIRScalar(uint32_t base) {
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


inline MGLAIRGSOutputPrimitive airGSOutputFromAST(uint32_t ast)
{
    switch (ast) {
    case MGL_AST_GS_OUT_POINTS: return MGL_AIR_GS_OUT_POINTS;
    case MGL_AST_GS_OUT_LINE_STRIP: return MGL_AIR_GS_OUT_LINE_STRIP;
    case MGL_AST_GS_OUT_TRIANGLE_STRIP:
    default: return MGL_AIR_GS_OUT_TRIANGLE_STRIP;
    }
}

inline MType controlPointRecordFieldType(const MType &t)
{
    MType el = controlPointLocationType(t);
    return controlPointSlotIsIntCarrier(el) ? floatCarrierType(el) : el;
}

struct AttrExpansion {
    uint32_t count = 1;
    MType argType;
    MType aggType;
};

inline AttrExpansion attrExpansion(const MType &t)
{
    AttrExpansion e;
    e.aggType = attrMetalIfaceType(t);
    e.count = varyingLocationSpan(t);
    e.argType = attrMetalIfaceType(controlPointLocationType(t));
    return e;
}

inline MType varyingFieldType(const MType &fieldType, bool carrierStage)
{
    return varyingUsesFloatCarrier(fieldType, carrierStage)
        ? floatCarrierType(fieldType) : fieldType;
}

inline bool airSymbolIsReadOnlyStorage(const MGLIRSymbol *s)
{
    return s && ((s->qualifiers & MGL_AST_Q_READONLY) ||
                 (!(s->qualifiers & MGL_AST_Q_WRITEONLY) && !s->storage_written));
}

inline bool airModuleHasWritableStorageSideEffects(const MGLIRModule *mod)
{
    if (!mod) return false;
    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        const MGLIRSymbol *s = mod->symbols[i];
        if (!s || s->is_function || !s->type) continue;
        const MGLIRType *t = s->type;
        while (t && t->kind == MGLIR_TYPE_ARRAY) t = t->elem_type;
        if (t && t->kind == MGLIR_TYPE_ATOMIC_COUNTER)
            return true;
        if ((s->qualifiers & MGL_AST_Q_BUFFER) && !s->block_name &&
            !airSymbolIsReadOnlyStorage(s))
            return true;
        if (t && t->kind == MGLIR_TYPE_IMAGE &&
            !airSymbolIsReadOnlyStorage(s))
            return true;
    }
    return false;
}

struct LogicTarget {
    uint32_t field;
    uint32_t location;
    uint8_t targetClass;
    MGLIRScalar scalar;
};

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
llvm::Type *fragColorRTLLVMType(const MType &t, llvm::LLVMContext &ctx,
                                bool fp16ColorOut);
std::string fragColorRTMSLName(const MType &t, bool fp16ColorOut);
llvm::Value *assembleReturn(Codegen &cg);


/* mgl_air_backend.cpp */
MType exprType(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
               const std::map<std::string, MType> &locals);

/* air_tess.cpp */
bool perVertexPath(const MGLExpr *e, const char **root,
                          const MGLExpr **index, const char **field);
VarSym *codegenStageSymbol(Codegen &cg, const char *name,
                                  VarSym::Kind kind);
VarSym *codegenBlockMember(Codegen &cg, const char *instName,
                                  const char *field, VarSym::Kind kind);
VarSym *blockMemberArgSym(Codegen &cg, const MGLExpr *arg);
llvm::Value *emitPatchVaryingLoad(Codegen &cg, const VarSym &sym);
bool emitPatchVaryingStore(Codegen &cg, const VarSym &sym,
                                  llvm::Value *value);
void flushTCSTessLevels(Codegen &cg);
llvm::Value *emitPatchArrayElementLoad(
    Codegen &cg, const VarSym &sym, llvm::Value *index);
bool emitPatchArrayElementStore(Codegen &cg, const VarSym &sym,
                                       llvm::Value *index,
                                       llvm::Value *value);
llvm::Value *emitGeometryBlockLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);
llvm::Value *emitGeometryBlockArrayLoad(
    Codegen &cg, const MGLExpr *indexExpr, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);
bool tessStageIndexPath(const MGLExpr *e, const char **nameOut,
                               const MGLExpr **invOut, const MGLExpr **elemOut);
llvm::Value *emitTessStageArrayLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);
bool emitTessStageArrayStore(
    Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals);
bool tessBlockMemberPath(const MGLExpr *e, const char **instOut,
                                const MGLExpr **indexOut, const char **fieldOut);
bool emitTessBlockMemberStore(
    Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals);
llvm::Value *emitTessBlockMemberLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);
bool tessBlockArrayPath(const MGLExpr *e, const char **instOut,
                               const MGLExpr **vertexOut,
                               const char **fieldOut,
                               const MGLExpr **elemOut);
llvm::Value *emitTessBlockArrayLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);
bool emitTessBlockArrayStore(
    Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals);
llvm::Value *emitPerVertexLoad(Codegen &cg, const MGLExpr *e,
                                      const MGLIRModule *mod,
                                      const std::map<std::string, MType> &locals);
bool emitPerVertexStore(Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
                               const MGLIRModule *mod,
                               const std::map<std::string, MType> &locals);
llvm::Value *geometryCounterPtr(Codegen &cg, uint32_t field);
bool emitTessEvalOutputArrayStore(
    Codegen &cg, VarSym &member, const MGLExpr *elemE, llvm::Value *value,
    uint32_t binop, const MGLExpr *vertexE, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals);
void storeGeometryPosition(Codegen &cg, llvm::Value *record,
                                  llvm::Value *position);
void storeGeometryPointSize(Codegen &cg, llvm::Value *record,
                                   llvm::Value *pointSize);
void storeGeometryCullDistances(Codegen &cg, llvm::Value *record,
                                       llvm::Value *distances);
void storeGeometryClipDistances(Codegen &cg, llvm::Value *record,
                                       llvm::Value *distances);
void storeGeometryPrimitiveId(Codegen &cg, llvm::Value *record);
void storeTessComputeVaryings(Codegen &cg, llvm::Value *record);
llvm::Value *emitGeometryVertex(Codegen &cg);
llvm::Value *emitGeometryStreamVertex(Codegen &cg, int32_t stream);
void emitGeometryEndPrimitive(Codegen &cg);
const MGLIRSymbol *blockChainRoot(const MGLExpr *e,
                                  const MGLExpr *chain[16],
                                  uint32_t *chain_len,
                                  const MGLExpr **rootIndex,
                                  const MGLIRModule *mod);
const MGLIRType *blockMemberLeafType(const MGLExpr *e,
                                     const MGLIRModule *mod);


/* mgl_air_backend.cpp (bridged for air_intrinsics.cpp) */
const MGLIRType *exprIRType(Codegen &cg, const MGLExpr *e,
                            const MGLIRModule *mod,
                            const std::map<std::string, MType> &locals);
llvm::Value *selectArrayElement(Codegen &cg, llvm::Value *index,
                                const std::vector<llvm::Value *> &values);
llvm::Value *sampleArrayElementBySwitch(
    Codegen &cg, llvm::Value *index,
    const std::vector<llvm::Value *> &texValues,
    const std::vector<llvm::Value *> &smpValues, llvm::Type *resultVecTy,
    const std::function<llvm::Value *(llvm::Value *, llvm::Value *)>
        &emitSample);
bool emitCallImageLoadStore(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallTexelFetch(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);

/* air_intrinsics.cpp */
llvm::Value *sparseResidencyCode(
    Codegen &cg, llvm::Value *sampled, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals);
bool emitCallSparseTexture(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallTextureSample(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallTextureQuery(Codegen &cg, const MGLExpr *e, const char *name,
                          const MGLIRModule *mod, llvm::Value **out);
enum { kMGLLodBiasPackHeaderFloats = 4 };
llvm::Value *insertSwizzleValue(Codegen &cg, llvm::Value *obj,
                                const std::vector<uint32_t> &idx,
                                llvm::Value *val);
int translationUnitNeedsFragmentSparseResidency(
    const MGLIRModule *mod, const MGLTranslationUnit *tu);
int translationUnitNeedsSparseResidency(const MGLIRModule *mod,
                                        const MGLTranslationUnit *tu);
llvm::Type *postDepthTextureType(llvm::LLVMContext &ctx, bool depth);


/* mgl_air_backend.cpp (bridged for air_resources.cpp) */
llvm::Value *emitIndexValue(Codegen &cg, llvm::Value *obj, const MType &bt,
                            llvm::Value *idx);
llvm::Value *emitGLSLTypeLength(Codegen &cg, const MGLExpr *object,
                                const MGLIRModule *mod,
                                const std::map<std::string, MType> &locals);

/* air_resources.cpp */
const MGLIRType *imageElementType(const MGLIRSymbol *s);
llvm::Value *bufferLoad(Codegen &cg, uint32_t offset, llvm::Type *loadTy);
void bufferStore(Codegen &cg, uint32_t offset, llvm::Type *storeTy,
                 llvm::Value *val);
const MGLIRSymbol *ssboRootSym(const MGLExpr *e, const MGLIRModule *mod);
const MGLIRType *ssboExprType(const MGLExpr *e, const MGLIRSymbol *sb,
                              uint32_t *staticOffset);
llvm::Value *ssboAddress(Codegen &cg, const MGLExpr *e,
                         const MGLIRSymbol *sb, const MGLIRModule *mod,
                         const std::map<std::string, MType> &locals,
                         const MGLIRType **outTy);
llvm::Value *emitSSBORead(Codegen &cg, const MGLExpr *e,
                          const MGLIRSymbol *sb, const MGLIRModule *mod,
                          const std::map<std::string, MType> &locals);
void emitSSBOWrite(Codegen &cg, const MGLExpr *e, const MGLIRSymbol *sb,
                   const MGLIRModule *mod,
                   const std::map<std::string, MType> &locals,
                   llvm::Value *v);
llvm::Value *emitUBOMatrixLoad(Codegen &cg, llvm::Value *base,
                               llvm::Value *off, const MGLIRType *ct,
                               const MType &vt);
llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
                             llvm::Value *off, const MGLIRType *ct,
                             const MType &vt);
llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
                             uint32_t moff, const MGLIRType *ct,
                             const MType &vt);
llvm::Value *arrayMemLValuePtr(
    Codegen &cg, const MGLExpr *lhs, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals, llvm::Type **outTy);
llvm::Value *varValue(Codegen &cg, const VarSym &v, const MGLIRModule *mod);
llvm::Value *emitBlockMemberChain(Codegen &cg, const MGLExpr *e,
                                  llvm::Value *base,
                                  const MGLIRType *ubStruct,
                                  const char *objName,
                                  const MGLIRModule *mod,
                                  const std::map<std::string, MType> &locals,
                                  uint32_t startOff = 0);
bool emitCallImageAtomic(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallAtomicCounter(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallSsboAtomic(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallArrayLength(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);

/* mgl_air_backend.cpp (bridged for air_calls.cpp) */
bool parseBindlessOpaqueCtor(const char *name, bool *outIsImage,
                             MGLIRTexKind *outKind,
                             MGLIRScalar *outStorage, int *outDepth);
int mtypeConvRank(const MType &from, const MGLIRType *fromIR,
                  const MGLIRType *to);
std::string userFnKey(const char *name, uint32_t n, MGLIRType *const *pts);
llvm::Value *emitMatrixBuiltin(Codegen &cg, const MGLExpr *e,
                               const char *name, const MGLIRModule *mod,
                               const std::map<std::string, MType> &locals);
llvm::Value *updateIndexPath(Codegen &cg, const MGLExpr *lhs,
                             llvm::Value *rootVal, llvm::Value *val,
                             const MGLIRModule *mod,
                             const std::map<std::string, MType> &locals);
bool emitLValueWrite(Codegen &cg, const MGLExpr *lhs, llvm::Value *val,
                     const MGLIRModule *mod,
                     const std::map<std::string, MType> &locals);
void emitStmt(Codegen &cg, const MGLStmt *st, const MGLIRModule *mod,
              std::map<std::string, MType> *locals);

/* air_calls.cpp */
llvm::CallInst *callAirSIMDFn(Codegen &cg, const char *name,
                              llvm::Type *retTy,
                              llvm::ArrayRef<llvm::Value *> args);
llvm::Value *subgroupLane(Codegen &cg);
llvm::Value *subgroupMask(Codegen &cg, const char *name);
llvm::Value *uvec4FromU64(Codegen &cg, llvm::Value *bits64);
llvm::Value *emitSubgroupKHR(Codegen &cg, const MGLExpr *e,
                             const char *name, const MGLIRModule *mod,
                             const std::map<std::string, MType> &locals);
bool emitCallConstructors(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallDerivativeBuiltins(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
int subroutineAssignSlots(const MGLSubroutineType *st,
                          std::vector<bool> *taken,
                          uint32_t *slotOfImpl);
bool emitCallUserFunction(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
bool emitCallGeometryStream(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals,
    llvm::Value **out);
llvm::Value *emitCallUnimplemented(
    Codegen &cg, const MGLExpr *e, const char *name,
    const MGLIRModule *mod);
llvm::Value *emitMathBuiltin(Codegen &cg, const MGLExpr *e,
                             const char *name, const MGLIRModule *mod,
                             const std::map<std::string, MType> &locals);

/* air_module.cpp / mgl_air_backend.cpp entry contract */
enum class CaptureKind {
    None = 0,
    VsXfb = 1,
    Tess = 2,
    CullDistance = 3,
};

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
    bool lod_bias = false;
    bool no_frag_depth = false;
    bool alpha_to_coverage = false;
    bool emit_point_size = false;
    bool fp16_color_out = false;
    int advanced_blend_equation = -1;
    bool *out_noop_fragment = nullptr;
    bool *out_uses_point_size_params = nullptr;
    const MGLLogicOpVariant *logic_op = nullptr;
    const char *const *attrib_names = nullptr;
    const MGLFragDataBinding *frag_data_bindings = nullptr;
    uint32_t frag_data_binding_count = 0;
    uint32_t tessPatchVertices = 0;
    uint32_t sparseResidencyBufferIndex =
        kMGLSparseResidencyDefaultBufferIndex;
    const MGLShaderResourceList *iface_location_peers = nullptr;
    MGLFrontendSession *session_in = nullptr;
};

void mglAirSetErr(char *err_buf, size_t err_cap, const char *fmt, ...);
bool translationUnitUsesRuntimeArrayLength(
    const MGLTranslationUnit *tu, const MGLIRModule *mod);
uint32_t airSharedVarSize(const MGLIRType *ty);
uint32_t airSharedMemoryBytes(const MGLIRModule *mod);
char *airPrepareLegacySource(const char *src, int air_stage);
int compileGLSLImpl(const char *src, const CompileOptions &opt,
                    unsigned char **metallib_out, size_t *size_out,
                    char *err_buf, size_t err_cap);

/* air_module.cpp helpers */
const MGLIRSymbol *fnSymForDecl(const MGLIRModule *mod, const MGLDecl *d);
MGLIRType *astDeclToIRType(Codegen &cg, const MGLDecl *d);
void collectStructTypes(Codegen &cg, const MGLTranslationUnit *tu);

/* air_metadata.cpp */
bool mglAirTargetSelfCheck(void);

struct AirMetadataContext {
    const CompileOptions &opt;
    int stage;
    bool has_gs;
    int advancedBlendEquation;
    const char *const *attrib_names;
    uint32_t tessPatchVertices;
    uint32_t sparseResidencyBufferIndex;
    bool isVS;
    bool isTCS;
    bool isTES;
    bool isGS;
    bool isCompute;
    bool isCapture;
    bool isTessCapture;
    bool isCullCapture;
    bool isTESVertex;
    bool ifaceGs;
    bool isTESCompute;
    bool isKernel;
    MGLTranslationUnit *tu;
    MGLIRModule &mod;
    bool needsBufferSizeBuffer;
    uint32_t sharedMemoryBytes;
    bool hasSharedMem;
    bool usesCullDistance;
    bool needsDrawParams;
    bool usesPointSizeParams;
    uint32_t activeCullCount;
    bool usesCullDistancePassthrough;
    bool usesFragmentCullDistance;
    uint32_t activeClipCount;
    bool usesFragmentClipDistance;
    uint32_t runtimeArraySizeBufferIndex;
    std::vector<Uniform> &uniforms;
    uint32_t bufferSize;
    std::vector<VarSym> &syms;
    uint32_t ssboCount;
    uint32_t uboCount;
    uint32_t acCount;
    uint32_t texCount;
    uint32_t imageCount;
    uint32_t texArgSlots;
    bool needsSamplerWrapBuf;
    bool needsLodBias;
    bool needsSparseResidency;
    bool needsBindlessHeap;
    bool useSamplerArgBuf;
    uint32_t totalSamplerSlots;
    uint32_t tessCaptureStride;
    uint32_t vsXfbCaptureStride;
    llvm::LLVMContext &ctx;
    llvm::Module &module;
    std::vector<VarSym *> &varyings;
    std::vector<VarSym *> &fragOutputs;
    std::vector<LogicTarget> &logicTargets;
    bool usesFragCoord;
    bool needFragPos;
    bool usesFrontFacing;
    bool usesPointCoord;
    bool usesFragDepth;
    bool usesPrimitiveId;
    bool primitiveIdFromVarying;
    bool usesLayer;
    bool usesViewportIndex;
    bool usesSampleID;
    bool usesSamplePosition;
    bool usesSampleMaskIn;
    bool postDepthMaskIn;
    bool usesSampleMask;
    bool needSampleID;
    bool needFragCoordParams;
    bool needParamsBuffer;
    bool usesWorkGroupID;
    bool usesNumWorkGroups;
    bool usesLocalInvocationID;
    bool usesLocalInvocationIndex;
    bool usesLocalInvocation;
    bool usesLayerViewport;
    bool usesPointSize;
    bool emitClipDistanceOutputs;
    bool usesTesVertexCull;
    std::vector<llvm::Type *> &retElems;
    std::vector<llvm::Type *> &paramTys;
    bool hasBuffer;
    uint32_t attrCount;
    MGLBufferSlotLayout &slotLayout;
    uint32_t hasBufferArgIdx;
    uint32_t cullBufferArgIdx;
    uint32_t cullParamsArgIdx;
    llvm::Function *fn;
    llvm::Function *controlPointGetter;
    Codegen &cg;
    unsigned char **metallib_out;
    size_t *size_out;
    char *err_buf;
    size_t err_cap;
};

int emitAirMetadataAndSerialize(AirMetadataContext &mc);

inline bool astStmtUsesPrecise(const MGLStmt *s) {
    if (!s) return false;
    switch (s->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < s->u.compound.count; ++i) {
            if (astStmtUsesPrecise(s->u.compound.stmts[i])) return true;
        }
        return false;
    case MGL_STMT_DECL:
        return s->u.decl.decl &&
               ((s->u.decl.decl->qualifiers & MGL_AST_Q_PRECISE) != 0u);
    case MGL_STMT_IF:
        return astStmtUsesPrecise(s->u.ifs.then) ||
               astStmtUsesPrecise(s->u.ifs.else_);
    case MGL_STMT_FOR:
        return astStmtUsesPrecise(s->u.loop.init) ||
               astStmtUsesPrecise(s->u.loop.body);
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        return astStmtUsesPrecise(s->u.whilex.body);
    case MGL_STMT_SWITCH:
        return astStmtUsesPrecise(s->u.switchx.body);
    default:
        return false;
    }
}

inline bool astUsesPrecise(const MGLTranslationUnit *tu) {
    if (!tu) return false;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d) continue;
        if ((d->qualifiers & MGL_AST_Q_PRECISE) != 0u) return true;
        for (uint32_t p = 0; p < d->param_count; ++p) {
            if (d->params[p] &&
                ((d->params[p]->qualifiers & MGL_AST_Q_PRECISE) != 0u)) {
                return true;
            }
        }
        if (d->body && astStmtUsesPrecise(d->body)) return true;
    }
    return false;
}
} /* namespace mgl::air */

#endif /* MGL_AIR_BACKEND_INTERNAL_H */
