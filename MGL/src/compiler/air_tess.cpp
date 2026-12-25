/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * air_tess.cpp
 * Phase 6.1 — Tessellation control/evaluation & Geometry stage varying,
 * per-vertex record, patch, and stream emission extracted from
 * mgl_air_backend.cpp.
 */

#include "mgl_air_backend_internal.h"
#include "mgl_glsl_ast.h"
#include "mgl_ir.h"
#include "mgl_air_codegen.h"
#include "mgl_env_flags.h"

#include <cstring>

namespace mgl::air {

/* All programmable pre-raster stages exchange MGLAIRPerVertexRecord. */
bool perVertexPath(const MGLExpr *e, const char **root,
                          const MGLExpr **index, const char **field)
{
    if (!e || e->kind != MGL_EXPR_MEMBER ||
        !e->u.member.object || e->u.member.object->kind != MGL_EXPR_INDEX)
        return false;
    const MGLExpr *obj = e->u.member.object->u.index.object;
    if (!obj || obj->kind != MGL_EXPR_VAR_REF)
        return false;
    const char *name = obj->u.var_ref.name;
    if (strcmp(name, "gl_in") != 0 && strcmp(name, "gl_out") != 0)
        return false;
    const char *f = e->u.member.field;
    if (strcmp(f, "gl_Position") != 0 &&
        strcmp(f, "gl_PointSize") != 0 &&
        strcmp(f, "gl_ClipDistance") != 0 &&
        strcmp(f, "gl_CullDistance") != 0)
        return false;
    if (root) *root = name;
    if (index) *index = e->u.member.object->u.index.index;
    if (field) *field = f;
    return true;
}

static uint64_t perVertexFieldOffset(const char *field)
{
    if (!strcmp(field, "gl_PointSize"))
        return MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET;
    if (!strcmp(field, "gl_CullDistance"))
        return MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET;
    if (!strcmp(field, "gl_ClipDistance"))
        return MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET;
    return MGL_AIR_PER_VERTEX_POSITION_OFFSET;
}

static llvm::Type *perVertexFieldType(Codegen &cg, const char *field)
{
    if (!strcmp(field, "gl_Position"))
        return llvm::FixedVectorType::get(
            llvm::Type::getFloatTy(*cg.ctx), 4);
    if (!strcmp(field, "gl_CullDistance"))
        return llvm::ArrayType::get(
            llvm::Type::getFloatTy(*cg.ctx),
            MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);
    if (!strcmp(field, "gl_ClipDistance"))
        return llvm::ArrayType::get(
            llvm::Type::getFloatTy(*cg.ctx),
            MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT);
    return llvm::Type::getFloatTy(*cg.ctx);
}

VarSym *codegenStageSymbol(Codegen &cg, const char *name,
                                  VarSym::Kind kind)
{
    if (!cg.auxSyms || !name) return nullptr;
    for (VarSym &v : *cg.auxSyms) {
        if (v.kind == kind && v.name == name) return &v;
    }
    return nullptr;
}

/* Flattened interface-block member: match both instance and field name. */
VarSym *codegenBlockMember(Codegen &cg, const char *instName,
                                  const char *field, VarSym::Kind kind)
{
    if (!cg.auxSyms || !instName || !field) return nullptr;
    for (VarSym &v : *cg.auxSyms) {
        if (v.kind == kind && v.name == field && v.blockName == instName)
            return &v;
    }
    return nullptr;
}

/* An `out`/`inout` argument spelled as an interface-block member
 * (`f(result.vs_data)`, `f(out_tc[i].data)`): sema flattens the member into a
 * per-instance symbol, so the writeback targets that symbol's stage-out slot
 * instead of an SSA root in cg.lvalues.  Returns the OUTPUT symbol or nullptr. */
VarSym *blockMemberArgSym(Codegen &cg, const MGLExpr *arg)
{
    if (!arg || arg->kind != MGL_EXPR_MEMBER) return nullptr;
    const MGLExpr *obj = arg->u.member.object;
    const char *inst = nullptr;
    if (obj && obj->kind == MGL_EXPR_VAR_REF) {
        inst = obj->u.var_ref.name;
    } else if (obj && obj->kind == MGL_EXPR_INDEX && obj->u.index.object &&
               obj->u.index.object->kind == MGL_EXPR_VAR_REF) {
        inst = obj->u.index.object->u.var_ref.name;
    }
    if (!inst) return nullptr;
    VarSym *member = codegenBlockMember(cg, inst, arg->u.member.field,
                                        VarSym::OUTPUT);
    if (!member)
        member = codegenBlockMember(cg, inst, arg->u.member.field,
                                    VarSym::VARYING);
    if (!member || member->type.isArray()) return nullptr;
    return member;
}

static llvm::Value *tessStageRecordIndex(Codegen &cg, llvm::Value *index,
                                         bool input)
{
    index = coerceScalar(cg, index, MGLIR_SCALAR_UINT);
    llvm::Value *patch = cg.b->CreateExtractElement(
        cg.patchPos, cg.b->getInt32(0));
    llvm::Value *verticesPerPatch = nullptr;
    if (input) {
        llvm::Value *p = cg.b->CreateBitCast(
            cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
        verticesPerPatch = cg.b->CreateAlignedLoad(
            cg.b->getInt32Ty(), p, llvm::Align(4));
    } else {
        verticesPerPatch = cg.b->getInt32(cg.tcsOutputVertices);
    }
    return cg.b->CreateAdd(
        cg.b->CreateMul(patch, verticesPerPatch), index);
}


llvm::Value *emitPatchVaryingLoad(Codegen &cg, const VarSym &sym)
{
    if (!sym.isPatch || sym.location == UINT32_MAX || !cg.captureBuf)
        return nullptr;
    llvm::Value *patchIdx = nullptr;
    uint64_t stride = 0;
    if (cg.isTessEval) {
        if (!cg.patchId) return nullptr;
        patchIdx = cg.patchId;
        stride = cg.patchInStride;
    } else if (cg.isTessControl) {
        /* TCS must reload patch outs from the shared patch-out buffer so
         * barrier()-guarded cross-invocation writes are visible. */
        if (!cg.patchPos) return nullptr;
        patchIdx = cg.b->CreateExtractElement(cg.patchPos, cg.b->getInt32(0));
        stride = cg.patchOutStride;
    } else {
        return nullptr;
    }
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(patchIdx, cg.b->getInt64Ty()),
                        cg.b->getInt64(stride)),
        cg.b->getInt64(sym.location * 16u));
    llvm::Type *ty = llvmType(sym.type, *cg.ctx);
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.captureBuf, off);
    p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
    return cg.b->CreateAlignedLoad(ty, p, llvm::Align(4));
}

bool emitPatchVaryingStore(Codegen &cg, const VarSym &sym,
                                  llvm::Value *value)
{
    if (!cg.isTessControl || !sym.isPatch || !cg.captureBuf || !cg.patchPos ||
        sym.location == UINT32_MAX) {
        return false;
    }
    llvm::Value *patch = cg.b->CreateExtractElement(
        cg.patchPos, cg.b->getInt32(0));
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(patch, cg.b->getInt64Ty()),
                        cg.b->getInt64(cg.patchOutStride)),
        cg.b->getInt64(sym.location * 16u));
    llvm::Type *ty = llvmType(sym.type, *cg.ctx);
    if (value->getType() != ty)
        value = coerceScalar(cg, value, sym.type.scalar);
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.captureBuf, off);
    p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
    cg.b->CreateAlignedStore(value, p, llvm::Align(4));
    return true;
}

/* GL 4.6 §11.2.1.2 / §11.2.2: any TCS invocation may write gl_TessLevel*.
 * Unwritten components keep the PATCH_DEFAULT_* fill. Skip undef so a
 * silent invocation does not clobber another invocation's store. */
void flushTCSTessLevels(Codegen &cg)
{
    if (!cg.isTessControl || !cg.tessFactorPtr || !cg.patchPos || !cg.b)
        return;
    llvm::IRBuilder<> &b = *cg.b;
    llvm::LLVMContext &ctx = *cg.ctx;
    llvm::Value *patch = b.CreateExtractElement(cg.patchPos, b.getInt32(0));
    llvm::Value *factorBase = b.CreateGEP(
        b.getInt8Ty(), cg.tessFactorPtr,
        b.CreateMul(b.CreateZExt(patch, b.getInt64Ty()),
                    b.getInt64(MGL_AIR_TESS_FACTOR_RECORD_BYTES)));
    llvm::Type *halfTy = llvm::Type::getHalfTy(ctx);
    llvm::Type *f32Ty = llvm::Type::getFloatTy(ctx);
    auto storeOne = [&](const char *name, unsigned count, unsigned index,
                        unsigned halfOff, unsigned exactOff) {
        if (!cg.lvalues.count(name))
            return;
        llvm::Value *v = b.CreateExtractValue(cg.lvalues[name], index);
        if (llvm::isa<llvm::UndefValue>(v))
            return;
        /* GLSL gl_TessLevel* is float; `= 1` is an int. FPTrunc/store of
         * i32 is invalid AIR and AGX materializeAll fails. */
        if (v->getType()->isIntegerTy()) {
            v = v->getType()->isIntegerTy(1) ? b.CreateUIToFP(v, f32Ty)
                                             : b.CreateSIToFP(v, f32Ty);
        } else if (v->getType()->isDoubleTy()) {
            v = b.CreateFPTrunc(v, f32Ty);
        } else if (v->getType() != f32Ty) {
            return;
        }
        llvm::Value *hp = b.CreateBitCast(
            b.CreateGEP(b.getInt8Ty(), factorBase, b.getInt64(halfOff)),
            halfTy->getPointerTo(1));
        b.CreateAlignedStore(b.CreateFPTrunc(v, halfTy), hp, llvm::Align(2));
        llvm::Value *ep = b.CreateBitCast(
            b.CreateGEP(b.getInt8Ty(), factorBase, b.getInt64(exactOff)),
            f32Ty->getPointerTo(1));
        b.CreateAlignedStore(v, ep, llvm::Align(4));
        (void)count;
    };
    for (unsigned i = 0; i < 4; i++)
        storeOne("gl_TessLevelOuter", 4, i, i * 2u,
                 MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET + i * 4u);
    for (unsigned i = 0; i < 2; i++)
        storeOne("gl_TessLevelInner", 2, i, 8u + i * 2u,
                 MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET + 16u + i * 4u);
}

/* Indexed patch out/in: patch out T arr[N]; arr[i] = … / TES patch in. */
llvm::Value *emitPatchArrayElementLoad(
    Codegen &cg, const VarSym &sym, llvm::Value *index)
{
    if (!sym.isPatch || !sym.type.isArray() || sym.location == UINT32_MAX ||
        !cg.captureBuf)
        return nullptr;
    index = coerceScalar(cg, index, MGLIR_SCALAR_UINT);
    llvm::Value *patchIdx = nullptr;
    uint64_t stride = 0;
    if (cg.isTessControl) {
        if (!cg.patchPos) return nullptr;
        patchIdx = cg.b->CreateExtractElement(cg.patchPos, cg.b->getInt32(0));
        stride = cg.patchOutStride;
    } else if (cg.isTessEval) {
        if (!cg.patchId) return nullptr;
        patchIdx = cg.patchId;
        stride = cg.patchInStride;
    } else {
        return nullptr;
    }
    MType elem = sym.type;
    elem.arr = 0;
    llvm::Value *slot = cg.b->CreateAdd(
        cg.b->getInt32(sym.location), index);
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(patchIdx, cg.b->getInt64Ty()),
                        cg.b->getInt64(stride)),
        cg.b->CreateMul(cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
                        cg.b->getInt64(16)));
    llvm::Type *ty = llvmType(elem, *cg.ctx);
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.captureBuf, off);
    p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
    return cg.b->CreateAlignedLoad(ty, p, llvm::Align(4));
}

bool emitPatchArrayElementStore(Codegen &cg, const VarSym &sym,
                                       llvm::Value *index,
                                       llvm::Value *value)
{
    if (!cg.isTessControl || !sym.isPatch || !sym.type.isArray() ||
        sym.location == UINT32_MAX || !cg.captureBuf || !cg.patchPos)
        return false;
    index = coerceScalar(cg, index, MGLIR_SCALAR_UINT);
    llvm::Value *patch = cg.b->CreateExtractElement(
        cg.patchPos, cg.b->getInt32(0));
    MType elem = sym.type;
    elem.arr = 0;
    llvm::Value *slot = cg.b->CreateAdd(
        cg.b->getInt32(sym.location), index);
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(patch, cg.b->getInt64Ty()),
                        cg.b->getInt64(cg.patchOutStride)),
        cg.b->CreateMul(cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
                        cg.b->getInt64(16)));
    llvm::Type *ty = llvmType(elem, *cg.ctx);
    if (value->getType() != ty)
        value = coerceScalar(cg, value, elem.scalar);
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.captureBuf, off);
    p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
    cg.b->CreateAlignedStore(value, p, llvm::Align(4));
    return true;
}

/* Forward decl: GS gl_in record index (defined below, after the
 * tess control/eval array loaders). */
static llvm::Value *geometryInputRecordIndex(Codegen &cg,
                                             llvm::Value *vertexIndex);

/* Load one varying slot from a GS stage-in record.  The record stride
 * comes from the gather params at runtime (the capture lays records out
 * by the *vertex* stage's output locations, which can be wider than this
 * GS's declared inputs), and the member location maps through loc_map
 * (renderer stores vs_loc + 1; 0 marks unmapped and falls back to the
 * identity mapping). */
static llvm::Value *loadGeometryInputVarying(Codegen &cg,
                                             const VarSym &sym,
                                             llvm::Value *slotLocation,
                                             llvm::Value *record,
                                             llvm::Value *base)
{
    llvm::Type *i32ty = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Value *stride = cg.b->CreateAlignedLoad(
        i32ty,
        cg.b->CreateGEP(i32ty,
                        cg.b->CreateBitCast(cg.geometryGatherParamsPtr,
                                            i32ty->getPointerTo(1)),
                        cg.b->getInt32(4)),
        llvm::Align(4));
    /* Map this location through loc_map (renderer stores vs_loc + 1; 0
     * marks unmapped and falls back to the identity mapping).  Locations
     * beyond the 32-entry map keep the identity. */
    llvm::Value *inMap = cg.b->CreateICmpULT(slotLocation,
                                             cg.b->getInt32(32u));
    llvm::Value *raw = cg.b->CreateAlignedLoad(
        i32ty,
        cg.b->CreateGEP(i32ty,
                        cg.b->CreateBitCast(cg.geometryGatherParamsPtr,
                                            i32ty->getPointerTo(1)),
                        cg.b->CreateAdd(cg.b->getInt32(5), slotLocation)),
        llvm::Align(4));
    llvm::Value *decoded = cg.b->CreateSelect(
        cg.b->CreateICmpEQ(raw, cg.b->getInt32(0)),
        slotLocation,
        cg.b->CreateSub(raw, cg.b->getInt32(1)));
    llvm::Value *mapped = cg.b->CreateSelect(inMap, decoded, slotLocation);
    llvm::Value *varyOff = cg.b->CreateAdd(
        cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE),
        cg.b->CreateMul(cg.b->CreateZExt(mapped, cg.b->getInt64Ty()),
                        cg.b->getInt64(16u)));
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                        cg.b->CreateZExt(stride, cg.b->getInt64Ty())),
        varyOff);
    /* Array block members occupy one slot per element; every caller loads
     * exactly one element, so strip the array dimension for the type. */
    MType elemType = sym.type;
    elemType.arr = 0;
    llvm::Type *ty = llvmType(elemType, *cg.ctx);
    llvm::Type *loadTy = ty;
    if (varyingNeedsFloatRecordCarrier(elemType))
        loadTy = llvmType(floatCarrierType(elemType), *cg.ctx);
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
    p = cg.b->CreateBitCast(p, loadTy->getPointerTo(1));
    llvm::Value *v = cg.b->CreateAlignedLoad(loadTy, p, llvm::Align(4));
    if (varyingNeedsFloatRecordCarrier(elemType))
        v = decodeFloatCarrier(cg, v, elemType.scalar, ty);
    return v;
}

/* Interface-block GS input member: instance[k].field (or instance.field).
 * Sema flattens named in-block members into VARYING symbols whose
 * block_name identifies the owning instance; the read is the same
 * stage-in record load as plain array varyings. */
llvm::Value *emitGeometryBlockLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    if (!cg.isGeometry || !e || e->kind != MGL_EXPR_MEMBER ||
        !cg.geometryInputPtr || !cg.geometryPrimitiveId ||
        !cg.geometryGatherParamsPtr) {
        return nullptr;
    }
    const MGLExpr *obj = e->u.member.object;
    const char *instName = nullptr;
    llvm::Value *vertexIndex = nullptr;
    if (obj && obj->kind == MGL_EXPR_VAR_REF) {
        instName = obj->u.var_ref.name;
        vertexIndex = cg.b->getInt32(0);
    } else if (obj && obj->kind == MGL_EXPR_INDEX &&
               obj->u.index.object &&
               obj->u.index.object->kind == MGL_EXPR_VAR_REF) {
        instName = obj->u.index.object->u.var_ref.name;
        vertexIndex = emitExpr(cg, obj->u.index.index, mod, locals);
        if (!vertexIndex) return nullptr;
    } else {
        return nullptr;
    }
    VarSym *member = codegenBlockMember(
        cg, instName, e->u.member.field, VarSym::VARYING);
    if (!member || member->location == UINT32_MAX || member->type.isArray()) {
        /* Array members are handled by the INDEX case so the trailing
         * element index selects the record slot. */
        return nullptr;
    }
    vertexIndex = coerceScalar(cg, vertexIndex, MGLIR_SCALAR_UINT);
    llvm::Value *record = geometryInputRecordIndex(cg, vertexIndex);
    if (!record) return nullptr;
    /* Matrices occupy one location per column; assemble the aggregate. */
    if (member->type.isMatrix() && member->type.cols > 0) {
        llvm::Type *ty = llvmType(member->type, *cg.ctx);
        MType colSymType = matrixColumnType(member->type);
        llvm::Type *colTy = llvmType(colSymType, *cg.ctx);
        llvm::Value *agg = llvm::UndefValue::get(ty);
        for (uint32_t c = 0; c < member->type.cols; c++) {
            VarSym colSym = *member;
            colSym.type = colSymType;
            colSym.location = member->location + c;
            llvm::Value *col = loadGeometryInputVarying(
                cg, colSym, cg.b->getInt32(colSym.location), record,
                cg.geometryInputPtr);
            if (!col) return nullptr;
            if (col->getType() != colTy)
                col = cg.b->CreateBitCast(col, colTy);
            agg = cg.b->CreateInsertValue(agg, col, c);
        }
        return agg;
    }
    return loadGeometryInputVarying(
        cg, *member, cg.b->getInt32(member->location), record,
        cg.geometryInputPtr);
}

/* Array interface-block member with the full access chain in hand:
 * inst[k].field[e] loads element slot (base location + e) of input
 * vertex k's stage-in record. */
llvm::Value *emitGeometryBlockArrayLoad(
    Codegen &cg, const MGLExpr *indexExpr, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    /* Stage-level info for return assembly. */    if (!cg.isGeometry || !indexExpr || indexExpr->kind != MGL_EXPR_INDEX ||
        !indexExpr->u.index.object ||
        indexExpr->u.index.object->kind != MGL_EXPR_MEMBER ||
        !cg.geometryInputPtr || !cg.geometryPrimitiveId ||
        !cg.geometryGatherParamsPtr) {
        return nullptr;
    }
    const MGLExpr *memberE = indexExpr->u.index.object;
    const MGLExpr *obj = memberE->u.member.object;
    const char *instName = nullptr;
    llvm::Value *vertexIndex = nullptr;
    if (obj && obj->kind == MGL_EXPR_VAR_REF) {
        instName = obj->u.var_ref.name;
        vertexIndex = cg.b->getInt32(0);
    } else if (obj && obj->kind == MGL_EXPR_INDEX &&
               obj->u.index.object &&
               obj->u.index.object->kind == MGL_EXPR_VAR_REF) {
        instName = obj->u.index.object->u.var_ref.name;
        vertexIndex = emitExpr(cg, obj->u.index.index, mod, locals);
        if (!vertexIndex) return nullptr;
    } else {
        return nullptr;
    }
    VarSym *member = codegenBlockMember(
        cg, instName, memberE->u.member.field, VarSym::VARYING);
    /* Arrays and matrices both consume one location per element/column. */
    if (!member || member->location == UINT32_MAX ||
        (!member->type.isArray() && !member->type.isMatrix())) {
        return nullptr;
    }
    llvm::Value *element = emitExpr(cg, indexExpr->u.index.index,
                                    mod, locals);
    if (!element) return nullptr;
    element = coerceScalar(cg, element, MGLIR_SCALAR_UINT);
    const bool isMatArr = member->type.isArray() && member->type.isMatrix();
    uint32_t span = isMatArr ? (uint32_t)member->type.arr
                  : (member->type.isMatrix() ? member->type.cols
                                             : (uint32_t)member->type.arr);
    if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(element)) {
        if (ci->getZExtValue() >= span) {
            cg.err = 1;
            cg.errmsg = "codegen: interface-block array index out of range";
            return nullptr;
        }
    }
    vertexIndex = coerceScalar(cg, vertexIndex, MGLIR_SCALAR_UINT);
    llvm::Value *record = geometryInputRecordIndex(cg, vertexIndex);
    if (!record) return nullptr;
    if (isMatArr) {
        MType matTy = member->type;
        matTy.arr = 0;
        MType colTy = matrixColumnType(matTy);
        llvm::Type *colLlTy = llvmType(colTy, *cg.ctx);
        llvm::Value *agg = llvm::UndefValue::get(llvmType(matTy, *cg.ctx));
        llvm::Value *baseSlot = cg.b->CreateAdd(
            cg.b->getInt32(member->location),
            cg.b->CreateMul(element, cg.b->getInt32(matTy.cols)));
        VarSym colSym = *member;
        colSym.type = colTy;
        for (uint32_t c = 0; c < matTy.cols; c++) {
            llvm::Value *slot = cg.b->CreateAdd(baseSlot, cg.b->getInt32(c));
            llvm::Value *col = loadGeometryInputVarying(
                cg, colSym, slot, record, cg.geometryInputPtr);
            if (!col) return nullptr;
            if (col->getType() != colLlTy)
                col = cg.b->CreateBitCast(col, colLlTy);
            agg = cg.b->CreateInsertValue(agg, col, c);
        }
        return agg;
    }
    llvm::Value *slot = cg.b->CreateAdd(
        cg.b->getInt32(member->location), element);
    VarSym elemSym = *member;
    if (member->type.isMatrix())
        elemSym.type = matrixColumnType(member->type);
    else {
        elemSym.type.arr = 0;
    }
    return loadGeometryInputVarying(cg, elemSym, slot, record,
                                    cg.geometryInputPtr);
}

/* Element / column type of a per-vertex tessellation output that is itself an
 * array or a matrix: such a member occupies one 16-byte location per element
 * or column.  Returns false when the member fills a single location, and also
 * for an array of matrices, whose location needs both indices (element and
 * column) and is therefore rejected by the callers rather than mis-addressed. */
static bool tessStageSlotType(const MType &t, MType *out)
{
    if (!out) return false;
    if (t.isArray() && t.isMatrix()) return false;
    if (t.isMatrix() && t.cols > 0) {
        *out = matrixColumnType(t);
        return true;
    }
    if (t.isArray() && t.arr > 0) {
        MType el = t;
        el.arr = 0;
        *out = el;
        return true;
    }
    return false;
}

/* Split `name[invocation]` / `name[invocation][element]` into the root name,
 * the invocation index and the optional element index. */
bool tessStageIndexPath(const MGLExpr *e, const char **nameOut,
                               const MGLExpr **invOut, const MGLExpr **elemOut)
{
    const MGLExpr *obj = nullptr;
    if (!e || e->kind != MGL_EXPR_INDEX || !e->u.index.object) return false;
    obj = e->u.index.object;
    if (elemOut) *elemOut = nullptr;
    if (obj->kind == MGL_EXPR_INDEX && obj->u.index.object &&
        obj->u.index.object->kind == MGL_EXPR_VAR_REF) {
        if (elemOut) *elemOut = e->u.index.index;
        e = obj;
        obj = obj->u.index.object;
    }
    if (obj->kind != MGL_EXPR_VAR_REF) return false;
    if (nameOut) *nameOut = obj->u.var_ref.name;
    if (invOut) *invOut = e->u.index.index;
    return true;
}

llvm::Value *emitTessStageArrayLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    const char *rootName = nullptr;
    const MGLExpr *invE = nullptr, *elemE = nullptr;
    if ((!cg.isTessControl && !cg.isGeometry) || !e ||
        !tessStageIndexPath(e, &rootName, &invE, &elemE)) return nullptr;
    const char *name = rootName;
    /* TCS may read per-vertex outs written by other invocations (after
     * barrier()). Prefer OUTPUT/stageOut; fall back to stage-in varyings. */
    VarSym *sym = nullptr;
    bool fromOutput = false;
    if (cg.isTessControl) {
        sym = codegenStageSymbol(cg, name, VarSym::OUTPUT);
        if (sym && sym->location != UINT32_MAX) {
            fromOutput = true;
        } else {
            sym = codegenStageSymbol(cg, name, VarSym::VARYING);
        }
    } else {
        sym = codegenStageSymbol(cg, name, VarSym::VARYING);
    }
    if (!sym || sym->location == UINT32_MAX) return nullptr;
    llvm::Value *index = emitExpr(cg, invE, mod, locals);
    if (!index) return nullptr;
    /* `name[invocation][element]`: the element/column occupies the next
     * 16-byte location, so a dynamic element index is added to the location
     * slot before scaling.  Only the tessellation record path has that
     * layout; the GS input path keeps its single-location form. */
    llvm::Value *elementSlot = nullptr;
    MType slotType;
    if (elemE && cg.isTessControl) {
        if (!tessStageSlotType(sym->type, &slotType)) {
            cg.err = 1;
            cg.errmsg = "codegen: TCS stage output element is not a single-index "
                            "array or matrix";
            return nullptr;
        }
        elementSlot = emitExpr(cg, elemE, mod, locals);
        if (!elementSlot) return nullptr;
        elementSlot = coerceScalar(cg, elementSlot, MGLIR_SCALAR_UINT);
    } else if (elemE) {
        /* GS input member arrays keep their own record layout; not modelled
         * here, so reject rather than load the wrong slot. */
        return nullptr;
    }
    llvm::Value *record = nullptr;
    llvm::Value *base = nullptr;
    uint64_t stride = 0;
    if (cg.isGeometry) {
        if (!cg.geometryInputPtr || !cg.geometryPrimitiveId) return nullptr;
        index = coerceScalar(cg, index, MGLIR_SCALAR_UINT);
        record = geometryInputRecordIndex(cg, index);
        base = cg.geometryInputPtr;
    } else if (fromOutput) {
        if (!cg.stageOutPtr || !cg.patchPos) return nullptr;
        record = tessStageRecordIndex(cg, index, false);
        base = cg.stageOutPtr;
        stride = cg.stageOutStride;
    } else {
        if (!cg.stageInPtr || !cg.patchPos || !cg.indirectPtr) return nullptr;
        record = tessStageRecordIndex(cg, index, true);
        base = cg.stageInPtr;
        stride = cg.stageInStride;
    }
    if (cg.isGeometry) {
        return loadGeometryInputVarying(cg, *sym, cg.b->getInt32(sym->location),
                                        record, base);
    }
    llvm::Value *slotOff = cg.b->getInt64(sym->location * 16u);
    if (elementSlot) {
        slotOff = cg.b->CreateAdd(
            slotOff,
            cg.b->CreateMul(cg.b->CreateZExt(elementSlot, cg.b->getInt64Ty()),
                            cg.b->getInt64(16u)));
    }
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                        cg.b->getInt64(stride)),
        cg.b->CreateAdd(cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE), slotOff));
    const MType &loadType = elementSlot ? slotType : sym->type;
    llvm::Type *ty = llvmType(loadType, *cg.ctx);
    llvm::Type *loadTy = ty;
    if (varyingNeedsFloatRecordCarrier(loadType))
        loadTy = llvmType(floatCarrierType(loadType), *cg.ctx);
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
    p = cg.b->CreateBitCast(p, loadTy->getPointerTo(1));
    llvm::Value *v = cg.b->CreateAlignedLoad(loadTy, p, llvm::Align(4));
    if (varyingNeedsFloatRecordCarrier(loadType))
        v = decodeFloatCarrier(cg, v, loadType.scalar, ty);
    return v;
}

bool emitTessStageArrayStore(
    Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals)
{
    const char *name = nullptr;
    const MGLExpr *invE = nullptr, *elemE = nullptr;
    MType slotType;
    llvm::Value *elementSlot = nullptr;
    if (!cg.isTessControl || !cg.stageOutPtr || !cg.patchPos ||
        !tessStageIndexPath(lhs, &name, &invE, &elemE)) return false;
    VarSym *sym = codegenStageSymbol(cg, name, VarSym::OUTPUT);
    if (!sym || sym->location == UINT32_MAX) return false;
    /* `out[invocation][element] = v`: the element occupies the next 16-byte
     * location, so the location slot is `location + element` (a dynamic
     * element index is fine because locations are consecutive). */
    if (elemE) {
        if (!tessStageSlotType(sym->type, &slotType)) {
            cg.err = 1;
            cg.errmsg = "codegen: TCS stage output element is not a single-index "
                            "array or matrix";
            return true;
        }
        elementSlot = emitExpr(cg, elemE, mod, locals);
        if (!elementSlot) return true;
        elementSlot = coerceScalar(cg, elementSlot, MGLIR_SCALAR_UINT);
    }
    llvm::Value *index = emitExpr(cg, invE, mod, locals);
    if (!index) return true;
    llvm::Value *record = tessStageRecordIndex(cg, index, false);
    llvm::Value *slotOff = cg.b->getInt64(sym->location * 16u);
    if (elementSlot) {
        slotOff = cg.b->CreateAdd(
            slotOff,
            cg.b->CreateMul(cg.b->CreateZExt(elementSlot, cg.b->getInt64Ty()),
                            cg.b->getInt64(16u)));
    }
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                        cg.b->getInt64(cg.stageOutStride)),
        cg.b->CreateAdd(cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE), slotOff));
    const MType &storeRecType = elementSlot ? slotType : sym->type;
    llvm::Type *ty = llvmType(storeRecType, *cg.ctx);
    llvm::Value *storeVal = value;
    llvm::Type *storeTy = ty;
    if (varyingNeedsFloatRecordCarrier(storeRecType)) {
        storeVal = encodeFloatCarrier(cg, value, storeRecType.scalar);
        storeTy = storeVal->getType();
    } else if (value->getType() != ty) {
        storeVal = coerceScalar(cg, value, storeRecType.scalar);
    }
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.stageOutPtr, off);
    p = cg.b->CreateBitCast(p, storeTy->getPointerTo(1));
    cg.b->CreateAlignedStore(storeVal, p, llvm::Align(4));
    return true;
}

/* TCS/TES: instance[i].field — flattened interface-block member.
 * Do not reject rgba/xyzw field names here: they are legal GLSL member
 * identifiers (CTS uses `.a` / `.b`). Callers that need a vector swizzle
 * on an indexed value fall through when codegenBlockMember fails. */
bool tessBlockMemberPath(const MGLExpr *e, const char **instOut,
                                const MGLExpr **indexOut, const char **fieldOut)
{
    if (!e || e->kind != MGL_EXPR_MEMBER || !e->u.member.object ||
        e->u.member.object->kind != MGL_EXPR_INDEX)
        return false;
    const MGLExpr *idxE = e->u.member.object;
    if (!idxE->u.index.object ||
        idxE->u.index.object->kind != MGL_EXPR_VAR_REF)
        return false;
    const char *inst = idxE->u.index.object->u.var_ref.name;
    if (!inst || !strcmp(inst, "gl_in") || !strcmp(inst, "gl_out"))
        return false;
    if (instOut) *instOut = inst;
    if (indexOut) *indexOut = idxE->u.index.index;
    if (fieldOut) *fieldOut = e->u.member.field;
    return true;
}

bool emitTessBlockMemberStore(
    Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals)
{
    const char *inst = nullptr, *field = nullptr;
    const MGLExpr *indexE = nullptr;
    if (!cg.isTessControl || !cg.stageOutPtr || !cg.patchPos ||
        !tessBlockMemberPath(lhs, &inst, &indexE, &field))
        return false;
    VarSym *member = codegenBlockMember(cg, inst, field, VarSym::OUTPUT);
    if (!member || member->location == UINT32_MAX) return false;
    llvm::Value *index = emitExpr(cg, indexE, mod, locals);
    if (!index) return true;
    llvm::Value *record = tessStageRecordIndex(cg, index, false);
    llvm::Type *ty = llvmType(member->type, *cg.ctx);
    if (member->type.isMatrix() && member->type.cols > 0) {
        llvm::Type *colTy = llvmType(matrixColumnType(member->type), *cg.ctx);
        for (uint32_t c = 0; c < member->type.cols; c++) {
            llvm::Value *col = cg.b->CreateExtractValue(value, c);
            llvm::Value *off = cg.b->CreateAdd(
                cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                                cg.b->getInt64(cg.stageOutStride)),
                cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE +
                               (member->location + c) * 16u));
            llvm::Value *p =
                cg.b->CreateGEP(cg.b->getInt8Ty(), cg.stageOutPtr, off);
            p = cg.b->CreateBitCast(p, colTy->getPointerTo(1));
            cg.b->CreateAlignedStore(col, p, llvm::Align(4));
        }
        return true;
    }
    llvm::Value *storeVal = value;
    llvm::Type *storeTy = ty;
    if (varyingNeedsFloatRecordCarrier(member->type)) {
        storeVal = encodeFloatCarrier(cg, value, member->type.scalar);
        storeTy = storeVal->getType();
    } else if (value->getType() != ty) {
        if (ty->isIntOrIntVectorTy() && value->getType()->isIntOrIntVectorTy())
            storeVal = cg.b->CreateBitCast(value, ty);
        else
            storeVal = coerceScalar(cg, value, member->type.scalar);
    }
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                        cg.b->getInt64(cg.stageOutStride)),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE + member->location * 16u));
    llvm::Value *p =
        cg.b->CreateGEP(cg.b->getInt8Ty(), cg.stageOutPtr, off);
    p = cg.b->CreateBitCast(p, storeTy->getPointerTo(1));
    cg.b->CreateAlignedStore(storeVal, p, llvm::Align(4));
    return true;
}

llvm::Value *emitTessBlockMemberLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    const char *inst = nullptr, *field = nullptr;
    const MGLExpr *indexE = nullptr;
    if (!tessBlockMemberPath(e, &inst, &indexE, &field))
        return nullptr;
    /* TCS compound assigns (outVertex[i].x += …) must reload OUTPUT from
     * stage_out.  Treating every TCS block load as an input made += re-read
     * stage_in and collapse the accumulation loop to ~in[inv]+in[last]. */
    VarSym *member = nullptr;
    bool fromOutput = false;
    if (cg.isTessControl) {
        member = codegenBlockMember(cg, inst, field, VarSym::OUTPUT);
        if (member && member->location != UINT32_MAX) {
            fromOutput = true;
        } else {
            member = codegenBlockMember(cg, inst, field, VarSym::VARYING);
        }
    } else if (cg.isTessEval) {
        member = codegenBlockMember(cg, inst, field,
                                    VarSym::CONTROL_POINT_INPUT);
        if (!member)
            member = codegenBlockMember(cg, inst, field, VarSym::OUTPUT);
    } else {
        return nullptr;
    }
    if (!member || member->location == UINT32_MAX) return nullptr;
    llvm::Value *index = emitExpr(cg, indexE, mod, locals);
    if (!index) return nullptr;
    auto loadFromRecord = [&](llvm::Value *base, uint64_t stride,
                              llvm::Value *record) -> llvm::Value * {
        llvm::Type *ty = llvmType(member->type, *cg.ctx);
        if (member->type.isMatrix() && member->type.cols > 0) {
            llvm::Type *colTy =
                llvmType(matrixColumnType(member->type), *cg.ctx);
            llvm::Value *agg = llvm::UndefValue::get(ty);
            for (uint32_t c = 0; c < member->type.cols; c++) {
                llvm::Value *off = cg.b->CreateAdd(
                    cg.b->CreateMul(
                        cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                        cg.b->getInt64(stride)),
                    cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE +
                                   (member->location + c) * 16u));
                llvm::Value *p =
                    cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
                p = cg.b->CreateBitCast(p, colTy->getPointerTo(1));
                llvm::Value *col =
                    cg.b->CreateAlignedLoad(colTy, p, llvm::Align(4));
                agg = cg.b->CreateInsertValue(agg, col, c);
            }
            return agg;
        }
        llvm::Type *loadTy = ty;
        if (varyingNeedsFloatRecordCarrier(member->type))
            loadTy = llvmType(floatCarrierType(member->type), *cg.ctx);
        llvm::Value *off = cg.b->CreateAdd(
            cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                            cg.b->getInt64(stride)),
            cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE +
                           member->location * 16u));
        llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
        p = cg.b->CreateBitCast(p, loadTy->getPointerTo(1));
        llvm::Value *v =
            cg.b->CreateAlignedLoad(loadTy, p, llvm::Align(4));
        if (varyingNeedsFloatRecordCarrier(member->type))
            v = decodeFloatCarrier(cg, v, member->type.scalar, ty);
        return v;
    };
    if (cg.isTessControl) {
        if (fromOutput) {
            if (!cg.stageOutPtr || !cg.patchPos) return nullptr;
            llvm::Value *record = tessStageRecordIndex(cg, index, false);
            return loadFromRecord(cg.stageOutPtr, cg.stageOutStride, record);
        }
        if (!cg.stageInPtr || !cg.patchPos || !cg.indirectPtr) return nullptr;
        llvm::Value *record = tessStageRecordIndex(cg, index, true);
        return loadFromRecord(cg.stageInPtr, cg.stageInStride, record);
    }
    if (cg.isTessEval) {
        /* isolines/point_mode render-vertex (isTESVertex) and compute
         * expansions share the stage_in control-point record stream; only
         * Metal post-tessellation uses controlPointGetter. */
        if (cg.isTESCompute || cg.isTESVertex) {
            if (!cg.stageInPtr || !cg.indirectPtr || !cg.patchId) return nullptr;
            llvm::Value *patchInfo = cg.b->CreateBitCast(
                cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
            llvm::Value *verticesPerPatch = cg.b->CreateAlignedLoad(
                cg.b->getInt32Ty(),
                cg.b->CreateGEP(cg.b->getInt32Ty(), patchInfo,
                                cg.b->getInt32(1)),
                llvm::Align(4));
            index = coerceScalar(cg, index, MGLIR_SCALAR_UINT);
            llvm::Value *flat = cg.b->CreateAdd(
                cg.b->CreateMul(cg.patchId, verticesPerPatch), index);
            return loadFromRecord(cg.stageInPtr, cg.stageInStride, flat);
        }
        if (!cg.controlPointGetter || !cg.patchControlPtr) return nullptr;
        auto fieldIt = cg.controlPointFields.find(member->name);
        if (fieldIt == cg.controlPointFields.end()) return nullptr;
        index = coerceScalar(cg, index, MGLIR_SCALAR_UINT);
        llvm::Value *record = cg.b->CreateCall(
            cg.controlPointGetter, {index, cg.patchControlPtr});
        return extractControlPointField(cg, record, fieldIt->second,
                                        member->type);
    }
    return nullptr;
}

/* TCS/TES: instance[k].field[e] -- a flattened interface-block member that
 * is itself an array or matrix.  Each element consumes one location, so the
 * record slot is (member location + element); the element index may be
 * dynamic.  Distinguished from tessBlockMemberPath by the trailing index.
 * Same rule as tessBlockMemberPath: rgba/xyzw names may be real members. */
bool tessBlockArrayPath(const MGLExpr *e, const char **instOut,
                               const MGLExpr **vertexOut,
                               const char **fieldOut,
                               const MGLExpr **elemOut)
{
    if (!e || e->kind != MGL_EXPR_INDEX || !e->u.index.index) return false;
    const MGLExpr *memberE = e->u.index.object;
    if (!memberE || memberE->kind != MGL_EXPR_MEMBER || !memberE->u.member.object)
        return false;
    const MGLExpr *instE = memberE->u.member.object;
    if (instE->kind != MGL_EXPR_INDEX || !instE->u.index.object ||
        instE->u.index.object->kind != MGL_EXPR_VAR_REF)
        return false;
    const char *inst = instE->u.index.object->u.var_ref.name;
    if (!inst || !strcmp(inst, "gl_in") || !strcmp(inst, "gl_out"))
        return false;
    if (instOut) *instOut = inst;
    if (vertexOut) *vertexOut = instE->u.index.index;
    if (fieldOut) *fieldOut = memberE->u.member.field;
    if (elemOut) *elemOut = e->u.index.index;
    return true;
}

/* Shared by the array load/store: resolve the member symbol for the current
 * stage and report whether it lives in the stage-out record (TCS writes,
 * TES outputs) instead of the stage-in record. */
static VarSym *tessBlockArrayMember(Codegen &cg, const char *inst,
                                    const char *field, bool *fromOutputOut)
{
    if (fromOutputOut) *fromOutputOut = false;
    if (!inst || !field) return nullptr;
    VarSym *member = nullptr;
    if (cg.isTessControl) {
        member = codegenBlockMember(cg, inst, field, VarSym::OUTPUT);
        if (member && member->location != UINT32_MAX) {
            if (fromOutputOut) *fromOutputOut = true;
            return member;
        }
        return codegenBlockMember(cg, inst, field, VarSym::VARYING);
    }
    if (cg.isTessEval) {
        member = codegenBlockMember(cg, inst, field,
                                    VarSym::CONTROL_POINT_INPUT);
        if (!member)
            member = codegenBlockMember(cg, inst, field, VarSym::OUTPUT);
        return member;
    }
    return nullptr;
}

/* TCS/TES load of instance[k].field[e]. */
llvm::Value *emitTessBlockArrayLoad(
    Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    const char *inst = nullptr, *field = nullptr;
    const MGLExpr *vertexE = nullptr, *elemE = nullptr;
    if (!tessBlockArrayPath(e, &inst, &vertexE, &field, &elemE))
        return nullptr;
    bool fromOutput = false;
    VarSym *member = tessBlockArrayMember(cg, inst, field, &fromOutput);
    if (!member || member->location == UINT32_MAX) return nullptr;
    /* Per-patch members live in the patch buffer; that is the patch-array
     * path's job (emitPatchArrayElementLoad). */
    if (member->isPatch) return nullptr;
    if (!member->type.isArray() && !member->type.isMatrix()) return nullptr;
    llvm::Value *element = emitExpr(cg, elemE, mod, locals);
    if (!element) return nullptr;
    llvm::Value *index = emitExpr(cg, vertexE, mod, locals);
    if (!index) return nullptr;
    element = coerceScalar(cg, element, MGLIR_SCALAR_UINT);
    index = coerceScalar(cg, index, MGLIR_SCALAR_UINT);
    const bool isMatArr = member->type.isArray() && member->type.isMatrix();
    const uint32_t span = isMatArr ? (uint32_t)member->type.arr
                        : (member->type.isMatrix() ? member->type.cols
                                                   : (uint32_t)member->type.arr);
    if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(element)) {
        if (span != 0u && ci->getZExtValue() >= span) {
            cg.err = 1;
            cg.errmsg = "codegen: interface-block array index out of range";
            return nullptr;
        }
    }
    llvm::Value *base = nullptr;
    llvm::Value *record = nullptr;
    uint64_t stride = 0;
    if (cg.isTessControl) {
        if (fromOutput) {
            if (!cg.stageOutPtr || !cg.patchPos) return nullptr;
            record = tessStageRecordIndex(cg, index, false);
            base = cg.stageOutPtr;
            stride = cg.stageOutStride;
        } else {
            if (!cg.stageInPtr || !cg.patchPos || !cg.indirectPtr)
                return nullptr;
            record = tessStageRecordIndex(cg, index, true);
            base = cg.stageInPtr;
            stride = cg.stageInStride;
        }
    } else if (cg.isTESCompute || cg.isTESVertex) {
        if (!cg.stageInPtr || !cg.indirectPtr || !cg.patchId) return nullptr;
        llvm::Value *patchInfo = cg.b->CreateBitCast(
            cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
        llvm::Value *verticesPerPatch = cg.b->CreateAlignedLoad(
            cg.b->getInt32Ty(),
            cg.b->CreateGEP(cg.b->getInt32Ty(), patchInfo,
                            cg.b->getInt32(1)),
            llvm::Align(4));
        record = cg.b->CreateAdd(
            cg.b->CreateMul(cg.patchId, verticesPerPatch), index);
        base = cg.stageInPtr;
        stride = cg.stageInStride;
    } else {
        /* Native post-tessellation reads members one at a time through the
         * control-point function, which has no element addressing. */
        return nullptr;
    }
    if (isMatArr) {
        MType matTy = member->type;
        matTy.arr = 0;
        MType colTy = matrixColumnType(matTy);
        llvm::Type *colLlTy = llvmType(colTy, *cg.ctx);
        llvm::Value *agg = llvm::UndefValue::get(llvmType(matTy, *cg.ctx));
        llvm::Value *baseSlot = cg.b->CreateAdd(
            cg.b->getInt32(member->location),
            cg.b->CreateMul(element, cg.b->getInt32(matTy.cols)));
        for (uint32_t c = 0; c < matTy.cols; c++) {
            llvm::Value *slot = cg.b->CreateAdd(baseSlot, cg.b->getInt32(c));
            llvm::Value *off = cg.b->CreateAdd(
                cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                                cg.b->getInt64(stride)),
                cg.b->CreateAdd(
                    cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE),
                    cg.b->CreateMul(
                        cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
                        cg.b->getInt64(16))));
            llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
            p = cg.b->CreateBitCast(p, colLlTy->getPointerTo(1));
            llvm::Value *col =
                cg.b->CreateAlignedLoad(colLlTy, p, llvm::Align(4));
            agg = cg.b->CreateInsertValue(agg, col, c);
        }
        return agg;
    }
    MType elemTy = member->type;
    elemTy.arr = 0;
    if (member->type.isMatrix()) elemTy = matrixColumnType(member->type);
    llvm::Type *ty = llvmType(elemTy, *cg.ctx);
    llvm::Type *loadTy = ty;
    if (varyingNeedsFloatRecordCarrier(elemTy))
        loadTy = llvmType(floatCarrierType(elemTy), *cg.ctx);
    llvm::Value *slot = cg.b->CreateAdd(
        cg.b->getInt32(member->location), element);
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                        cg.b->getInt64(stride)),
        cg.b->CreateAdd(
            cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE),
            cg.b->CreateMul(
                cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
                cg.b->getInt64(16))));
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
    p = cg.b->CreateBitCast(p, loadTy->getPointerTo(1));
    llvm::Value *v = cg.b->CreateAlignedLoad(loadTy, p, llvm::Align(4));
    if (varyingNeedsFloatRecordCarrier(elemTy))
        v = decodeFloatCarrier(cg, v, elemTy.scalar, ty);
    return v;
}

/* TCS store of instance[k].field[e] (stage-out record). */
bool emitTessBlockArrayStore(
    Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
    const MGLIRModule *mod, const std::map<std::string, MType> &locals)
{
    const char *inst = nullptr, *field = nullptr;
    const MGLExpr *vertexE = nullptr, *elemE = nullptr;
    if (!cg.isTessControl || !cg.stageOutPtr || !cg.patchPos ||
        !tessBlockArrayPath(lhs, &inst, &vertexE, &field, &elemE))
        return false;
    VarSym *member = codegenBlockMember(cg, inst, field, VarSym::OUTPUT);
    if (!member || member->location == UINT32_MAX || member->isPatch)
        return false;
    if (!member->type.isArray() && !member->type.isMatrix()) return false;
    llvm::Value *element = emitExpr(cg, elemE, mod, locals);
    if (!element) return true;
    llvm::Value *index = emitExpr(cg, vertexE, mod, locals);
    if (!index) return true;
    element = coerceScalar(cg, element, MGLIR_SCALAR_UINT);
    llvm::Value *record = tessStageRecordIndex(cg, index, false);
    if (member->type.isArray() && member->type.isMatrix()) {
        MType matTy = member->type;
        matTy.arr = 0;
        MType colTy = matrixColumnType(matTy);
        llvm::Type *colLlTy = llvmType(colTy, *cg.ctx);
        llvm::Value *baseSlot = cg.b->CreateAdd(
            cg.b->getInt32(member->location),
            cg.b->CreateMul(element, cg.b->getInt32(matTy.cols)));
        for (uint32_t c = 0; c < matTy.cols; c++) {
            llvm::Value *col = value->getType()->isArrayTy()
                ? cg.b->CreateExtractValue(value, c)
                : value;
            llvm::Value *slot = cg.b->CreateAdd(baseSlot, cg.b->getInt32(c));
            llvm::Value *off = cg.b->CreateAdd(
                cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                                cg.b->getInt64(cg.stageOutStride)),
                cg.b->CreateAdd(
                    cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE),
                    cg.b->CreateMul(
                        cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
                        cg.b->getInt64(16))));
            llvm::Value *p =
                cg.b->CreateGEP(cg.b->getInt8Ty(), cg.stageOutPtr, off);
            p = cg.b->CreateBitCast(p, colLlTy->getPointerTo(1));
            cg.b->CreateAlignedStore(col, p, llvm::Align(4));
        }
        return true;
    }
    MType elemTy = member->type;
    elemTy.arr = 0;
    if (member->type.isMatrix()) elemTy = matrixColumnType(member->type);
    llvm::Type *ty = llvmType(elemTy, *cg.ctx);
    llvm::Value *storeVal = value;
    llvm::Type *storeTy = ty;
    if (varyingNeedsFloatRecordCarrier(elemTy)) {
        storeVal = encodeFloatCarrier(cg, value, elemTy.scalar);
        storeTy = storeVal->getType();
    } else if (value->getType() != ty) {
        if (ty->isIntOrIntVectorTy() && value->getType()->isIntOrIntVectorTy())
            storeVal = cg.b->CreateBitCast(value, ty);
        else
            storeVal = coerceScalar(cg, value, elemTy.scalar);
    }
    llvm::Value *slot = cg.b->CreateAdd(
        cg.b->getInt32(member->location), element);
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->CreateMul(cg.b->CreateZExt(record, cg.b->getInt64Ty()),
                        cg.b->getInt64(cg.stageOutStride)),
        cg.b->CreateAdd(
            cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE),
            cg.b->CreateMul(
                cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
                cg.b->getInt64(16))));
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.stageOutPtr, off);
    p = cg.b->CreateBitCast(p, storeTy->getPointerTo(1));
    cg.b->CreateAlignedStore(storeVal, p, llvm::Align(4));
    return true;
}

llvm::Value *emitPerVertexLoad(Codegen &cg, const MGLExpr *e,
                                      const MGLIRModule *mod,
                                      const std::map<std::string, MType> &locals)
{
    const char *root = nullptr, *field = nullptr;
    const MGLExpr *index = nullptr;
    if (!perVertexPath(e, &root, &index, &field)) return nullptr;
    if (cg.isGeometry && !strcmp(root, "gl_in")) {
        if (!cg.geometryInputPtr) {
            cg.err = 1;
            cg.errmsg = "codegen: GS gl_in is unavailable";
            return nullptr;
        }
        llvm::Value *iv = emitExpr(cg, index, mod, locals);
        if (!iv) return nullptr;
        /* A constant gl_in[] index at or past the declared input-primitive
         * vertex count is a compile-time error (GL 4.6 §11.3.1); without
         * this check CTS more_input_vertices expects the build to fail. */
        if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(iv)) {
            if (ci->getZExtValue() >= (uint64_t)cg.geometryInputVertices) {
                cg.err = 1;
                cg.errmsg =
                    "GS codegen: gl_in index out of range for the input "
                    "primitive";
                return nullptr;
            }
        }
        iv = coerceScalar(cg, iv, MGLIR_SCALAR_UINT);
        llvm::Value *record = geometryInputRecordIndex(cg, iv);
        llvm::Value *stride = nullptr;
        if (cg.geometryGatherParamsPtr) {
            /* Runtime capture stride from gather params word 4; see
             * emitTessStageArrayLoad for why this cannot be a constant. */
            llvm::Type *i32ty = llvm::Type::getInt32Ty(*cg.ctx);
            stride = cg.b->CreateAlignedLoad(
                i32ty,
                cg.b->CreateGEP(i32ty,
                                cg.b->CreateBitCast(cg.geometryGatherParamsPtr,
                                                    i32ty->getPointerTo(1)),
                                cg.b->getInt32(4)),
                llvm::Align(4));
        } else {
            stride = cg.b->getInt32(cg.stageInStride);
        }
        llvm::Value *off = cg.b->CreateMul(
            cg.b->CreateZExt(record, cg.b->getInt64Ty()),
            cg.b->CreateZExt(stride, cg.b->getInt64Ty()));
        off = cg.b->CreateAdd(off,
                              cg.b->getInt64(perVertexFieldOffset(field)));
        llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(),
                                         cg.geometryInputPtr, off);
        llvm::Type *ty = perVertexFieldType(cg, field);
        p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
        return cg.b->CreateAlignedLoad(ty, p, llvm::Align(4));
    }
    if (cg.isTessEval && !strcmp(root, "gl_in")) {
        /* TES-vertex reads gl_in from the same per-patch control-point
         * record stream as the compute expansion (slot 30); only native
         * post-tessellation goes through the patch control-point function. */
        if (!cg.isTESCompute && !cg.isTESVertex &&
            (!cg.patchControlPtr || !cg.controlPointGetter)) {
            cg.err = 1;
            cg.errmsg = "codegen: TES patch control points are unavailable";
            return nullptr;
        }
        llvm::Value *iv = emitExpr(cg, index, mod, locals);
        if (!iv) return nullptr;
        iv = coerceScalar(cg, iv, MGLIR_SCALAR_UINT);
        if (!strcmp(field, "gl_Position") && !cg.isTESCompute &&
            !cg.isTESVertex) {
            llvm::Value *record = cg.b->CreateCall(
                cg.controlPointGetter, {iv, cg.patchControlPtr});
            return cg.b->CreateExtractValue(record, 0);
        }
        if (!cg.stageInPtr || !cg.indirectPtr ||
            ((cg.isTESCompute || cg.isTESVertex) && !cg.patchId)) {
            cg.err = 1;
            cg.errmsg = "TES AIR codegen: shared control-point buffer is unavailable";
            return nullptr;
        }
        llvm::Value *patchInfo = cg.b->CreateBitCast(
            cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
        llvm::Value *verticesPerPatch = cg.b->CreateAlignedLoad(
            cg.b->getInt32Ty(),
            cg.b->CreateGEP(cg.b->getInt32Ty(), patchInfo,
                            cg.b->getInt32(1)),
            llvm::Align(4));
        llvm::Value *patchIndex = tessPatchIndexForStageIn(cg);
        llvm::Value *flat = cg.b->CreateAdd(
            cg.b->CreateMul(patchIndex, verticesPerPatch), iv);
        llvm::Value *recordIdx = flat;
        if (cg.isTESCompute && cg.tessGatherPtr && cg.tessGatherParamsPtr) {
            /* Indexed draws: the stage input is a sparse capture stream
             * ([instance][vertex_id]) and the gather stream carries the raw
             * index of every gl_in slot of a per-instance patch group.
             * Gather params (mgl_air_tess_abi.h §3): {vertices_per_instance,
             * primitives_per_instance, first_vertex, gather_enabled,
             * instance_idx}. */
            llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
            llvm::Value *params = cg.b->CreateBitCast(
                cg.tessGatherParamsPtr, i32->getPointerTo(1));
            llvm::Value *gatherEnabled = cg.b->CreateAlignedLoad(
                i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(3)),
                llvm::Align(4));
            llvm::BasicBlock *gatherBB = llvm::BasicBlock::Create(
                *cg.ctx, "tes_gather", cg.fn);
            llvm::BasicBlock *arrayBB = llvm::BasicBlock::Create(
                *cg.ctx, "tes_array", cg.fn);
            llvm::BasicBlock *mergeBB = llvm::BasicBlock::Create(
                *cg.ctx, "tes_gather_merge", cg.fn);
            cg.b->CreateCondBr(
                cg.b->CreateICmpNE(gatherEnabled, cg.b->getInt32(0)),
                gatherBB, arrayBB);
            cg.b->SetInsertPoint(gatherBB);
            llvm::Value *vertsPerInst = cg.b->CreateAlignedLoad(
                i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(0)),
                llvm::Align(4));
            llvm::Value *firstVertex = cg.b->CreateAlignedLoad(
                i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(2)),
                llvm::Align(4));
            llvm::Value *instanceIdx = cg.b->CreateAlignedLoad(
                i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(4)),
                llvm::Align(4));
            llvm::Value *gatherBase = cg.b->CreateBitCast(
                cg.tessGatherPtr, i32->getPointerTo(1));
            llvm::Value *vid = cg.b->CreateAlignedLoad(
                i32,
                cg.b->CreateGEP(
                    i32, gatherBase,
                    cg.b->CreateZExt(flat, cg.b->getInt64Ty())),
                llvm::Align(4));
            llvm::Value *gatherIdx = cg.b->CreateAdd(
                cg.b->CreateSub(vid, firstVertex),
                cg.b->CreateMul(instanceIdx, vertsPerInst));
            cg.b->CreateBr(mergeBB);
            cg.b->SetInsertPoint(arrayBB);
            cg.b->CreateBr(mergeBB);
            cg.b->SetInsertPoint(mergeBB);
            llvm::PHINode *phi = cg.b->CreatePHI(i32, 2);
            phi->addIncoming(gatherIdx, gatherBB);
            phi->addIncoming(flat, arrayBB);
            recordIdx = phi;
        }
        llvm::Value *off = cg.b->CreateAdd(
            cg.b->CreateMul(
                cg.b->CreateZExt(recordIdx, cg.b->getInt64Ty()),
                cg.b->getInt64(cg.stageInStride)),
            cg.b->getInt64(perVertexFieldOffset(field)));
        llvm::Value *p = cg.b->CreateGEP(
            cg.b->getInt8Ty(), cg.stageInPtr, off);
        llvm::Type *ty = perVertexFieldType(cg, field);
        p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
        return cg.b->CreateAlignedLoad(ty, p, llvm::Align(4));
    }
    llvm::Value *base = !strcmp(root, "gl_in") ? cg.stageInPtr : cg.stageOutPtr;
    if (!base) {
        cg.err = 1;
        cg.errmsg = std::string("codegen: ") + root + " is unavailable for this stage";
        return nullptr;
    }
    llvm::Value *iv = emitExpr(cg, index, mod, locals);
    if (!iv) return nullptr;
    iv = coerceScalar(cg, iv, MGLIR_SCALAR_UINT);
    if (cg.patchPos) {
        llvm::Value *patch = cg.b->CreateExtractElement(
            cg.patchPos, cg.b->getInt32(0));
        llvm::Value *verticesPerPatch = nullptr;
        if (!strcmp(root, "gl_in") && cg.indirectPtr) {
            llvm::Value *p = cg.b->CreateBitCast(
                cg.indirectPtr, cg.b->getInt32Ty()->getPointerTo(1));
            verticesPerPatch = cg.b->CreateAlignedLoad(
                cg.b->getInt32Ty(), p, llvm::Align(4));
        } else {
            verticesPerPatch = cg.b->getInt32(cg.tcsOutputVertices);
        }
        iv = cg.b->CreateAdd(cg.b->CreateMul(patch, verticesPerPatch), iv);
    }
    llvm::Value *off = cg.b->CreateMul(
        cg.b->CreateZExt(iv, cg.b->getInt64Ty()),
        cg.b->getInt64(!strcmp(root, "gl_in")
                           ? cg.stageInStride : cg.stageOutStride));
    off = cg.b->CreateAdd(off,
                          cg.b->getInt64(perVertexFieldOffset(field)));
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
    llvm::Type *ty = perVertexFieldType(cg, field);
    p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
    return cg.b->CreateAlignedLoad(ty, p, llvm::Align(4));
}

bool emitPerVertexStore(Codegen &cg, const MGLExpr *lhs, llvm::Value *value,
                               const MGLIRModule *mod,
                               const std::map<std::string, MType> &locals)
{
    const char *root = nullptr, *field = nullptr;
    const MGLExpr *index = nullptr;
    if (!perVertexPath(lhs, &root, &index, &field)) return false;
    if (strcmp(root, "gl_out") != 0) {
        cg.err = 1;
        cg.errmsg = "codegen: gl_in is read-only";
        return true;
    }
    if (!cg.stageOutPtr) {
        cg.err = 1;
        cg.errmsg = "codegen: gl_out is unavailable for this stage";
        return true;
    }
    llvm::Value *iv = emitExpr(cg, index, mod, locals);
    if (!iv) return true;
    iv = coerceScalar(cg, iv, MGLIR_SCALAR_UINT);
    if (cg.patchPos) {
        llvm::Value *patch = cg.b->CreateExtractElement(
            cg.patchPos, cg.b->getInt32(0));
        iv = cg.b->CreateAdd(
            cg.b->CreateMul(patch,
                            cg.b->getInt32(cg.tcsOutputVertices)),
            iv);
    }
    llvm::Value *off = cg.b->CreateMul(
        cg.b->CreateZExt(iv, cg.b->getInt64Ty()),
        cg.b->getInt64(cg.stageOutStride));
    off = cg.b->CreateAdd(off,
                          cg.b->getInt64(perVertexFieldOffset(field)));
    llvm::Value *p = cg.b->CreateGEP(cg.b->getInt8Ty(), cg.stageOutPtr, off);
    llvm::Type *ty = perVertexFieldType(cg, field);
    if (!ty->isArrayTy())
        value = coerceScalar(cg, value, MGLIR_SCALAR_FLOAT);
    if (value->getType() != ty) {
        if (ty->isVectorTy() && value->getType()->isVectorTy()) {
            value = cg.b->CreateBitCast(value, ty);
        } else if (ty->isVectorTy()) {
            value = cg.b->CreateVectorSplat(4, value);
        }
    }
    p = cg.b->CreateBitCast(p, ty->getPointerTo(1));
    cg.b->CreateAlignedStore(value, p, llvm::Align(4));
    return true;
}

llvm::Value *geometryCounterPtr(Codegen &cg, uint32_t field)
{
    /* ABI (mgl_air_gs_abi.h §3): each work item owns a 28-byte counts
     * record = MGLAIRGSIndirectArgs (words 0..3) + kernel scratch
     * (words 4..6).  Counter 0 is the only draw parameter the kernel
     * writes (indirect-args vertex count); the strip/emit state rolls in
     * the scratch words so instance_count/base_vertex stay renderer
     * preset (1/0) and the rasterizing indirect draw is well-defined. */
    uint32_t word = (field == MGL_AIR_GS_COUNT_VERTEX_COUNT)
        ? 0u
        : (MGL_AIR_GS_COUNTS_ARGS_WORDS + (field - 1u));
    llvm::Value *record = cg.b->CreateMul(
        cg.geometryWorkItemId,
        cg.b->getInt32(MGL_AIR_GS_COUNTS_RECORD_WORDS));
    llvm::Value *index = cg.b->CreateAdd(record, cg.b->getInt32(word));
    llvm::Value *base = cg.b->CreateBitCast(
        cg.geometryCountPtr, cg.b->getInt32Ty()->getPointerTo(1));
    return cg.b->CreateGEP(cg.b->getInt32Ty(), base, index);
}

/* GS gl_in record index (mgl_air_gs_abi.h §7).  Array path:
 * globPrim*inputVertices + vertex.  Indexed path (runtime
 * gather_enabled): gather[globPrim*inputVertices + vertex] -
 * first_vertex + instance * vertices_per_instance.  The capture record
 * stream is sparse ([instance][vertex_id]); the gather entry carries the
 * raw index value so the kernel can locate each gl_in[]. */
static llvm::Value *geometryInputRecordIndex(Codegen &cg,
                                             llvm::Value *vertexIndex)
{
    if (!cg.geometryInputPtr || !cg.geometryPrimitiveId) return nullptr;
    llvm::Value *globPrim = cg.geometryPrimitiveId;
    llvm::Value *arrayIdx = cg.b->CreateAdd(
        cg.b->CreateMul(globPrim, cg.b->getInt32(cg.geometryInputVertices)),
        vertexIndex);
    if (!cg.geometryGatherPtr || !cg.geometryGatherParamsPtr) {
        return arrayIdx;
    }
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Value *params = cg.b->CreateBitCast(
        cg.geometryGatherParamsPtr, i32->getPointerTo(1));
    llvm::Value *gatherEnabled = cg.b->CreateAlignedLoad(
        i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(3)),
        llvm::Align(4));
    llvm::Value *enabled = cg.b->CreateICmpNE(
        gatherEnabled, cg.b->getInt32(0));
    llvm::BasicBlock *gatherBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_gather", cg.fn);
    llvm::BasicBlock *arrayBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_array", cg.fn);
    llvm::BasicBlock *mergeBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_gather_merge", cg.fn);
    cg.b->CreateCondBr(enabled, gatherBB, arrayBB);
    cg.b->SetInsertPoint(gatherBB);
    llvm::Value *vertsPerInst = cg.b->CreateAlignedLoad(
        i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(0)),
        llvm::Align(4));
    llvm::Value *primsPerInst = cg.b->CreateAlignedLoad(
        i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(1)),
        llvm::Align(4));
    llvm::Value *firstVertex = cg.b->CreateAlignedLoad(
        i32, cg.b->CreateGEP(i32, params, cg.b->getInt32(2)),
        llvm::Align(4));
    /* Instance decomposition: globPrim = instanceIdx * primsPerInst +
     * primInInst.  The gather stream is shared across instances (one
     * entry per input vertex of a per-instance primitive). */
    llvm::Value *instanceIdx = cg.b->CreateUDiv(globPrim, primsPerInst);
    llvm::Value *primInInst = cg.b->CreateURem(globPrim, primsPerInst);
    llvm::Value *gatherSlot = cg.b->CreateAdd(
        cg.b->CreateMul(primInInst, cg.b->getInt32(cg.geometryInputVertices)),
        vertexIndex);
    llvm::Value *gatherBase = cg.b->CreateBitCast(
        cg.geometryGatherPtr, i32->getPointerTo(1));
    llvm::Value *vid = cg.b->CreateAlignedLoad(
        i32,
        cg.b->CreateGEP(i32, gatherBase,
                        cg.b->CreateZExt(gatherSlot, cg.b->getInt64Ty())),
        llvm::Align(4));
    llvm::Value *gatherIdx = cg.b->CreateAdd(
        cg.b->CreateSub(vid, firstVertex),
        cg.b->CreateMul(instanceIdx, vertsPerInst));
    cg.b->CreateBr(mergeBB);
    cg.b->SetInsertPoint(arrayBB);
    cg.b->CreateBr(mergeBB);
    cg.b->SetInsertPoint(mergeBB);
    llvm::PHINode *phi = cg.b->CreatePHI(i32, 2);
    phi->addIncoming(gatherIdx, gatherBB);
    phi->addIncoming(arrayIdx, arrayBB);
    return phi;
}

static llvm::Value *geometryRecordPtr(Codegen &cg, llvm::Value *record)
{
    llvm::Value *slot = cg.b->CreateAdd(
        cg.b->CreateMul(cg.geometryWorkItemId,
                        cg.b->getInt32(cg.geometryRecordCount)),
        record);
    llvm::Value *off = cg.b->CreateMul(
        cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
        cg.b->getInt64(cg.stageOutStride));
    return cg.b->CreateGEP(cg.b->getInt8Ty(), cg.geometryOutputPtr, off);
}

/* Block-qualified storage key: two interface blocks in one shader may both
 * declare a member called `value` (e.g. the TES input and output blocks of
 * KHR-GL46 tardiness ...max_in_out_attributes), so name-keyed storage
 * (lvalues / arrayMem / the direct-record set) must include the block. */
static std::string blockStorageKey(const VarSym &v)
{
    if (v.blockName.empty()) return v.name;
    return v.blockName + "." + v.name;
}

/* TES compute: `outBlock.field[e]` for an output array member writes one
 * element into this invocation's stage-out record at (location + e).  The
 * record store happens right here instead of going through lvalues/arrayMem
 * because the member array's elements are exactly the record slots, and the
 * generic record assembly reads lvalues only. */
static llvm::Value *tessEvalOutputArrayElementPtr(Codegen &cg, VarSym &member,
                                                  llvm::Value *element)
{
    llvm::Value *slot = cg.b->CreateAdd(
        cg.b->getInt32(member.location), element);
    llvm::Value *off = cg.b->CreateAdd(
        cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE),
        cg.b->CreateMul(
            cg.b->CreateZExt(slot, cg.b->getInt64Ty()),
            cg.b->getInt64(16)));
    return cg.b->CreateGEP(cg.b->getInt8Ty(),
                           geometryRecordPtr(cg, cg.b->getInt32(0)), off);
}

bool emitTessEvalOutputArrayStore(
    Codegen &cg, VarSym &member, const MGLExpr *elemE, llvm::Value *value,
    uint32_t binop, const MGLExpr *vertexE, const MGLIRModule *mod,
    const std::map<std::string, MType> &locals)
{
    if (!cg.isTessEval || !cg.isTESCompute || !cg.geometryOutputPtr ||
        member.location == UINT32_MAX)
        return false;
    /* An arrayed output block (`out Block { … } outBlocks[];`) would carry the
     * instance dimension in vertexE.  This invocation owns exactly one output
     * record -- the one geometryRecordPtr selects -- so only index 0 maps to
     * it; anything else falls back to the generic paths. */
    if (vertexE) {
        llvm::Value *vi = emitExpr(cg, vertexE, mod, locals);
        if (!vi) return false;
        auto *ci = llvm::dyn_cast<llvm::ConstantInt>(vi);
        if (!ci || ci->getZExtValue() != 0u) return false;
    }
    llvm::Value *element = emitExpr(cg, elemE, mod, locals);
    if (!element) return true; /* error already recorded */
    element = coerceScalar(cg, element, MGLIR_SCALAR_UINT);
    if (member.type.isArray() && member.type.isMatrix() && binop == 0u) {
        MType matTy = member.type;
        matTy.arr = 0;
        MType colTy = matrixColumnType(matTy);
        llvm::Type *colLlTy = llvmType(colTy, *cg.ctx);
        llvm::Value *baseElem =
            cg.b->CreateMul(element, cg.b->getInt32(matTy.cols));
        for (uint32_t c = 0; c < matTy.cols; c++) {
            llvm::Value *col = value->getType()->isArrayTy()
                ? cg.b->CreateExtractValue(value, c)
                : value;
            llvm::Value *slotIdx =
                cg.b->CreateAdd(baseElem, cg.b->getInt32(c));
            llvm::Value *p =
                tessEvalOutputArrayElementPtr(cg, member, slotIdx);
            p = cg.b->CreateBitCast(p, colLlTy->getPointerTo(1));
            cg.b->CreateAlignedStore(col, p, llvm::Align(4));
        }
        cg.directRecordVaryings.insert(blockStorageKey(member));
        return true;
    }
    MType elemTy = member.type;
    elemTy.arr = 0;
    if (member.type.isMatrix()) elemTy = matrixColumnType(member.type);
    llvm::Type *ty = llvmType(elemTy, *cg.ctx);
    llvm::Type *storeTy = ty;
    llvm::Value *storeVal = value;
    if (varyingNeedsFloatRecordCarrier(elemTy)) {
        storeVal = encodeFloatCarrier(cg, value, elemTy.scalar);
        storeTy = storeVal->getType();
    } else if (value->getType() != ty) {
        if (ty->isIntOrIntVectorTy() && value->getType()->isIntOrIntVectorTy())
            storeVal = cg.b->CreateBitCast(value, ty);
        else
            storeVal = coerceScalar(cg, value, elemTy.scalar);
    }
    llvm::Value *p = tessEvalOutputArrayElementPtr(cg, member, element);
    p = cg.b->CreateBitCast(p, storeTy->getPointerTo(1));
    if (binop != 0u) {
        /* Compound form: read the current element back out of the record, so
         * `outVariables.value[j] += …` accumulates in the same storage. */
        llvm::Value *cur = cg.b->CreateAlignedLoad(storeTy, p, llvm::Align(4));
        if (varyingNeedsFloatRecordCarrier(elemTy))
            cur = decodeFloatCarrier(cg, cur, elemTy.scalar, ty);
        storeVal = emitNumericBinOp(cg, binop, cur, storeVal, elemTy, elemTy);
        if (!storeVal) return true;
        if (storeVal->getType() != storeTy) {
            if (storeTy->isIntOrIntVectorTy() &&
                storeVal->getType()->isIntOrIntVectorTy())
                storeVal = cg.b->CreateBitCast(storeVal, storeTy);
            else
                storeVal = coerceScalar(cg, storeVal, elemTy.scalar);
        }
    }
    cg.b->CreateAlignedStore(storeVal, p, llvm::Align(4));
    cg.directRecordVaryings.insert(blockStorageKey(member));
    return true;
}

void storeGeometryPosition(Codegen &cg, llvm::Value *record,
                                  llvm::Value *position)
{
    if (mgl_env_flag_enabled("MGL_GS_DIAG_CONST")) {
        position = llvm::ConstantVector::get({
            llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 0.25),
            llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 0.5),
            llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 0.75),
            llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 1.0)});
    }
    llvm::Type *v4 = llvm::FixedVectorType::get(
        llvm::Type::getFloatTy(*cg.ctx), 4);
    llvm::Value *p = cg.b->CreateBitCast(
        geometryRecordPtr(cg, record), v4->getPointerTo(1));
    cg.b->CreateAlignedStore(position, p, llvm::Align(16));
}

void storeGeometryPointSize(Codegen &cg, llvm::Value *record,
                                   llvm::Value *pointSize)
{
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record), cg.b->getInt64(16));
    p = cg.b->CreateBitCast(p, cg.b->getFloatTy()->getPointerTo(1));
    cg.b->CreateAlignedStore(pointSize, p, llvm::Align(4));
}


void storeGeometryCullDistances(Codegen &cg, llvm::Value *record,
                                       llvm::Value *distances)
{
    llvm::Type *arrayTy = llvm::ArrayType::get(
        llvm::Type::getFloatTy(*cg.ctx),
        MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET));
    p = cg.b->CreateBitCast(p, arrayTy->getPointerTo(1));
    cg.b->CreateAlignedStore(distances, p, llvm::Align(4));
}

void storeGeometryClipDistances(Codegen &cg, llvm::Value *record,
                                       llvm::Value *distances)
{
    llvm::Type *arrayTy = llvm::ArrayType::get(
        llvm::Type::getFloatTy(*cg.ctx),
        MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT);
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET));
    p = cg.b->CreateBitCast(p, arrayTy->getPointerTo(1));
    cg.b->CreateAlignedStore(distances, p, llvm::Align(4));
}

static llvm::Value *loadGeometryPosition(Codegen &cg, uint32_t record)
{
    llvm::Type *v4 = llvm::FixedVectorType::get(
        llvm::Type::getFloatTy(*cg.ctx), 4);
    llvm::Value *p = cg.b->CreateBitCast(
        geometryRecordPtr(cg, cg.b->getInt32(record)), v4->getPointerTo(1));
    return cg.b->CreateAlignedLoad(v4, p, llvm::Align(16));
}

static llvm::Value *loadGeometryPointSize(Codegen &cg, uint32_t record)
{
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(),
        geometryRecordPtr(cg, cg.b->getInt32(record)), cg.b->getInt64(16));
    p = cg.b->CreateBitCast(p, cg.b->getFloatTy()->getPointerTo(1));
    return cg.b->CreateAlignedLoad(cg.b->getFloatTy(), p, llvm::Align(4));
}

static void storeGeometryLayer(Codegen &cg, llvm::Value *record,
                               llvm::Value *layer)
{
    /* Offsets for layer/viewport are dedicated (layout v2 / A04); only stamp
     * when the shader actually wrote the builtin. */
    if (!cg.lvalues.count("gl_Layer"))
        return;
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_LAYER_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getInt32Ty()->getPointerTo(1));
    cg.b->CreateAlignedStore(layer, p, llvm::Align(4));
}

static void storeGeometryViewportIndex(Codegen &cg, llvm::Value *record,
                                       llvm::Value *viewportIndex)
{
    if (!cg.lvalues.count("gl_ViewportIndex"))
        return;
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_VIEWPORT_INDEX_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getInt32Ty()->getPointerTo(1));
    cg.b->CreateAlignedStore(viewportIndex, p, llvm::Align(4));
}

/* gl_PrimitiveID written by the GS rides at
 * MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET so the fragment stage can receive
 * it through the passthrough vertex function (flat).  The record holds a
 * float carrier (sitofp of the id): Apple's AGX compiler segfaults in
 * InstCombine when a flat int stage_input that is actually read crosses
 * into the fragment stage, so the id travels as a float and the FS entry
 * converts it back with round+fptosi.  Every reader/writer of this slot
 * must use the same carrier type.  Unwritten records keep whatever the
 * strip cache held; the renderer's PTVS only forwards it for programs that
 * declared gl_PrimitiveID. */
static void copyGeometryPrimitiveIdSelected(Codegen &cg, llvm::Value *dst,
                                            uint32_t falseRecord,
                                            uint32_t trueRecord,
                                            llvm::Value *condition)
{
    auto load = [&](uint32_t rec) {
        llvm::Value *p = cg.b->CreateGEP(
            cg.b->getInt8Ty(), geometryRecordPtr(cg, cg.b->getInt32(rec)),
            cg.b->getInt64(MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET));
        p = cg.b->CreateBitCast(p, cg.b->getFloatTy()->getPointerTo(1));
        return cg.b->CreateAlignedLoad(cg.b->getFloatTy(), p,
                                       llvm::Align(4));
    };
    llvm::Value *v =
        cg.b->CreateSelect(condition, load(trueRecord), load(falseRecord));
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, dst),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getFloatTy()->getPointerTo(1));
    cg.b->CreateAlignedStore(v, p, llvm::Align(4));
}

static llvm::Value *loadGeometryPrimitiveId(Codegen &cg, uint32_t record)
{
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, cg.b->getInt32(record)),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getFloatTy()->getPointerTo(1));
    return cg.b->CreateAlignedLoad(cg.b->getFloatTy(), p, llvm::Align(4));
}

static void copyGeometryPrimitiveId(Codegen &cg, llvm::Value *dst,
                                    uint32_t src)
{
    llvm::Value *v = loadGeometryPrimitiveId(cg, src);
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, dst),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getFloatTy()->getPointerTo(1));
    cg.b->CreateAlignedStore(v, p, llvm::Align(4));
}

void storeGeometryPrimitiveId(Codegen &cg, llvm::Value *record)
{
    auto it = cg.lvalues.find("gl_PrimitiveID");
    if (!cg.primitiveIdWritten || it == cg.lvalues.end()) return;
    llvm::Value *v = it->second;
    if (v->getType() != cg.b->getInt32Ty())
        v = cg.b->CreateZExtOrTrunc(v, cg.b->getInt32Ty());
    v = cg.b->CreateSIToFP(v, cg.b->getFloatTy());
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getFloatTy()->getPointerTo(1));
    cg.b->CreateAlignedStore(v, p, llvm::Align(4));
}

static llvm::Value *loadGeometryLayer(Codegen &cg, uint32_t record)
{
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(),
        geometryRecordPtr(cg, cg.b->getInt32(record)),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_LAYER_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getInt32Ty()->getPointerTo(1));
    return cg.b->CreateAlignedLoad(cg.b->getInt32Ty(), p, llvm::Align(4));
}

static llvm::Value *loadGeometryViewportIndex(Codegen &cg, uint32_t record)
{
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(),
        geometryRecordPtr(cg, cg.b->getInt32(record)),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_VIEWPORT_INDEX_OFFSET));
    p = cg.b->CreateBitCast(p, cg.b->getInt32Ty()->getPointerTo(1));
    return cg.b->CreateAlignedLoad(cg.b->getInt32Ty(), p, llvm::Align(4));
}

static llvm::Value *loadGeometryCullDistances(Codegen &cg, uint32_t record)
{
    llvm::Type *arrayTy = llvm::ArrayType::get(
        llvm::Type::getFloatTy(*cg.ctx),
        MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(),
        geometryRecordPtr(cg, cg.b->getInt32(record)),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET));
    p = cg.b->CreateBitCast(p, arrayTy->getPointerTo(1));
    return cg.b->CreateAlignedLoad(arrayTy, p, llvm::Align(4));
}

static llvm::Value *loadGeometryClipDistances(Codegen &cg, uint32_t record)
{
    llvm::Type *arrayTy = llvm::ArrayType::get(
        llvm::Type::getFloatTy(*cg.ctx),
        MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT);
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(),
        geometryRecordPtr(cg, cg.b->getInt32(record)),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET));
    p = cg.b->CreateBitCast(p, arrayTy->getPointerTo(1));
    return cg.b->CreateAlignedLoad(arrayTy, p, llvm::Align(4));
}

static llvm::Value *geometryPrimitiveCulled(
    Codegen &cg, std::initializer_list<llvm::Value *> vertices)
{
    llvm::Value *culled = cg.b->getFalse();
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    for (uint32_t distance = 0;
         distance < MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT; distance++) {
        llvm::Value *allNegative = cg.b->getTrue();
        for (llvm::Value *vertex : vertices) {
            llvm::Value *value = cg.b->CreateExtractValue(vertex, distance);
            allNegative = cg.b->CreateAnd(
                allNegative,
                cg.b->CreateFCmpOLT(value, llvm::ConstantFP::get(f32, 0.0)));
        }
        culled = cg.b->CreateOr(culled, allNegative);
    }
    return culled;
}

/* ---- varying location span (C1e) ----------------------------------- */
/* Body in mgl_air_varsym.cpp; using-facade above. */


static void storeVaryingValueAtLocation(Codegen &cg, llvm::Value *record,
                                        const VarSym &varying,
                                        llvm::Value *value)
{
    const MType &t = varying.type;
    llvm::Type *ty = llvmType(t, *cg.ctx);
    if (!value) value = llvm::UndefValue::get(ty);
    /* An array takes one 16-byte location per element and a matrix one per
     * column, an array of matrices `cols` per element (element-major), all
     * (varyingLocationSpan).  The slot stride is a fixed 16 bytes, which is
     * NOT the aggregate's own stride: LLVM lays an array out with its element
     * type's ABI alignment -- 4 for float, 8 for vec2 -- so storing the value
     * in one go would pack the elements together instead of landing one per
     * location.  Emit one store per location; the element type's alignment
     * only happens to be 16 for vec3/vec4/mat3. */
    const bool arr = t.isArray() && t.arr > 0;
    const bool mat = t.isMatrix() && t.cols > 0;
    if (arr || mat) {
        const uint32_t elements = arr ? (uint32_t)t.arr : 1u;
        const uint32_t cols = mat ? t.cols : 1u;
        const MType locTy = controlPointLocationType(t);
        const bool needCarrier = varyingNeedsFloatRecordCarrier(locTy);
        llvm::Type *locLlTy = needCarrier
            ? llvmType(floatCarrierType(locTy), *cg.ctx)
            : llvmType(locTy, *cg.ctx);
        for (uint32_t element = 0; element < elements; element++) {
            llvm::Value *elem = value;
            if (elements > 1 && elem->getType()->isArrayTy())
                elem = cg.b->CreateExtractValue(elem, element);
            for (uint32_t c = 0; c < cols; c++) {
                llvm::Value *loc = elem;
                if (cols > 1 && elem->getType()->isArrayTy())
                    loc = cg.b->CreateExtractValue(elem, c);
                if (needCarrier)
                    loc = encodeFloatCarrier(cg, loc, locTy.scalar);
                llvm::Value *p = cg.b->CreateGEP(
                    cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
                    cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE +
                                   (varying.location + element * cols + c) *
                                       16u));
                p = cg.b->CreateBitCast(p, locLlTy->getPointerTo(1));
                cg.b->CreateAlignedStore(loc, p, llvm::Align(4));
            }
        }
        return;
    }
    llvm::Type *storeTy = ty;
    if (varyingNeedsFloatRecordCarrier(t)) {
        value = encodeFloatCarrier(cg, value, t.scalar);
        storeTy = value->getType();
    }
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE + varying.location * 16u));
    p = cg.b->CreateBitCast(p, storeTy->getPointerTo(1));
    cg.b->CreateAlignedStore(value, p, llvm::Align(4));
}

static llvm::Value *loadVaryingValueAtLocation(Codegen &cg, llvm::Value *record,
                                               const VarSym &varying)
{
    const MType &t = varying.type;
    llvm::Type *ty = llvmType(t, *cg.ctx);
    /* Mirror storeVaryingValueAtLocation: one location per element / column,
     * reassembled into the single aggregate the read paths expect. */
    const bool arr = t.isArray() && t.arr > 0;
    const bool mat = t.isMatrix() && t.cols > 0;
    if (arr || mat) {
        const uint32_t elements = arr ? (uint32_t)t.arr : 1u;
        const uint32_t cols = mat ? t.cols : 1u;
        const MType locTy = controlPointLocationType(t);
        const bool needCarrier = varyingNeedsFloatRecordCarrier(locTy);
        llvm::Type *rawLlTy = llvmType(locTy, *cg.ctx);
        llvm::Type *locLlTy = needCarrier
            ? llvmType(floatCarrierType(locTy), *cg.ctx)
            : rawLlTy;
        llvm::Type *elemLlTy = ty;
        if (arr) {
            if (auto *aty = llvm::dyn_cast<llvm::ArrayType>(ty))
                elemLlTy = aty->getElementType();
        }
        llvm::Value *agg = llvm::UndefValue::get(ty);
        for (uint32_t element = 0; element < elements; element++) {
            llvm::Value *elem = llvm::UndefValue::get(elemLlTy);
            for (uint32_t c = 0; c < cols; c++) {
                llvm::Value *p = cg.b->CreateGEP(
                    cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
                    cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE +
                                   (varying.location + element * cols + c) *
                                       16u));
                p = cg.b->CreateBitCast(p, locLlTy->getPointerTo(1));
                llvm::Value *loc =
                    cg.b->CreateAlignedLoad(locLlTy, p, llvm::Align(4));
                if (needCarrier)
                    loc = decodeFloatCarrier(cg, loc, locTy.scalar, rawLlTy);
                /* A bare array element is the whole per-location value; only
                 * matrix columns go into an aggregate. */
                elem = cols > 1 ? cg.b->CreateInsertValue(elem, loc, c) : loc;
            }
            agg = elements > 1 ? cg.b->CreateInsertValue(agg, elem, element)
                               : elem;
        }
        return agg;
    }
    llvm::Type *loadTy = ty;
    if (varyingNeedsFloatRecordCarrier(t))
        loadTy = llvmType(floatCarrierType(t), *cg.ctx);
    llvm::Value *p = cg.b->CreateGEP(
        cg.b->getInt8Ty(), geometryRecordPtr(cg, record),
        cg.b->getInt64(MGL_AIR_PER_VERTEX_STRIDE + varying.location * 16u));
    p = cg.b->CreateBitCast(p, loadTy->getPointerTo(1));
    llvm::Value *v = cg.b->CreateAlignedLoad(loadTy, p, llvm::Align(4));
    if (varyingNeedsFloatRecordCarrier(t))
        v = decodeFloatCarrier(cg, v, t.scalar, ty);
    return v;
}

static void storeGeometryVaryings(Codegen &cg, llvm::Value *record)
{
    if (!cg.auxSyms) return;
    for (VarSym &varying : *cg.auxSyms) {
        if (varying.kind != VarSym::OUTPUT ||
            varying.location == UINT32_MAX) continue;
        /* The stage-out record feeds stream 0 rasterization and stream 0
         * XFB only; stream > 0 varyings are captured in compact per-stream
         * records by emitGeometryStreamVertex (GL 4.6 §11.1.3.4).  Skipping
         * them here also avoids location collisions between streams that
         * share the same layout(location=N) value. */
        if (varying.stream != 0) continue;
        llvm::Type *ty = llvmType(varying.type, *cg.ctx);
        const std::string vkey = mgl::air::lvalueStorageKey(varying);
        llvm::Value *value = cg.lvalues.count(vkey)
            ? cg.lvalues[vkey]
            : (cg.lvalues.count(varying.name) ? cg.lvalues[varying.name]
                                              : llvm::UndefValue::get(ty));
        storeVaryingValueAtLocation(cg, record, varying, value);
    }
}

/* isolines/point-mode TES kernels write their user varyings (VARYING kind,
 * the same record layout GS uses: position@0, point_size@16, varyings at
 * MGL_AIR_PER_VERTEX_STRIDE + location*16). */
void storeTessComputeVaryings(Codegen &cg, llvm::Value *record)
{
    if (!cg.auxSyms) return;
    for (VarSym &varying : *cg.auxSyms) {
        if (varying.kind != VarSym::VARYING ||
            varying.location == UINT32_MAX) continue;
        if (cg.directRecordVaryings.count(blockStorageKey(varying)))
            continue;
        /* A memory-backed array varying (arrayMem) has no lvalues aggregate:
         * its elements live one per record slot, so read each of them back and
         * store it at its own location.  Without this the whole array member
         * was written as undef -- KHR-GL46.tessellation_shader.tessellation_
         * shader_tessellation.max_in_out_attributes captured zeros for all 31
         * `Vertex.value[i]` fields. */
        const std::string vkey = mgl::air::lvalueStorageKey(varying);
        if (varying.type.isArray() && cg.arrayMem.count(vkey)) {
            auto memIt = cg.arrayMemTypes.find(vkey);
            if (memIt == cg.arrayMemTypes.end()) continue;
            auto *aty = llvm::dyn_cast<llvm::ArrayType>(memIt->second);
            if (!aty) continue;
            MType elTy = varying.type;
            elTy.arr = 0;
            VarSym elem = varying;
            elem.type = elTy;
            const uint32_t n = (uint32_t)varying.type.arr;
            for (uint32_t k = 0; k < n; k++) {
                llvm::Value *ep = arrayMemGEP(cg, vkey,
                                              cg.arrayMem[vkey],
                                              cg.b->getInt32(k));
                llvm::Value *el = cg.b->CreateAlignedLoad(
                    aty->getElementType(), ep, llvm::Align(4));
                elem.location = varying.location + k;
                storeVaryingValueAtLocation(cg, record, elem, el);
            }
            continue;
        }
        llvm::Type *ty = llvmType(varying.type, *cg.ctx);
        llvm::Value *value = cg.lvalues.count(vkey)
            ? cg.lvalues[vkey] : llvm::UndefValue::get(ty);
        storeVaryingValueAtLocation(cg, record, varying, value);
    }
}

static void copyGeometryVaryings(Codegen &cg, llvm::Value *dst,
                                 uint32_t sourceRecord)
{
    if (!cg.auxSyms) return;
    for (VarSym &varying : *cg.auxSyms) {
        if (varying.kind != VarSym::OUTPUT ||
            varying.location == UINT32_MAX) continue;
        if (varying.stream != 0) continue;
        llvm::Value *value = loadVaryingValueAtLocation(
            cg, cg.b->getInt32(sourceRecord), varying);
        storeVaryingValueAtLocation(cg, dst, varying, value);
    }
}

static void copyGeometryVaryingsSelected(Codegen &cg, llvm::Value *dst,
                                         uint32_t falseRecord,
                                         uint32_t trueRecord,
                                         llvm::Value *condition)
{
    if (!cg.auxSyms) return;
    for (VarSym &varying : *cg.auxSyms) {
        if (varying.kind != VarSym::OUTPUT ||
            varying.location == UINT32_MAX) continue;
        if (varying.stream != 0) continue;
        llvm::Value *falseValue = loadVaryingValueAtLocation(
            cg, cg.b->getInt32(falseRecord), varying);
        llvm::Value *trueValue = loadVaryingValueAtLocation(
            cg, cg.b->getInt32(trueRecord), varying);
        llvm::Value *value =
            cg.b->CreateSelect(condition, trueValue, falseValue);
        storeVaryingValueAtLocation(cg, dst, varying, value);
    }
}

/* Accumulate GS-generated primitives for stream 0 (GL 4.6
 * PRIMITIVES_GENERATED): counts list primitives EMITTED by the shader,
 * including primitives later culled by gl_CullDistance (culling happens
 * after generation).  The counter lives in the XFB meta block
 * (MGLAIRGSXFBStreamMeta::generated, stream slot 0) and is read back by
 * the renderer for the primitive queries. */
static void geometryStream0GeneratedAdd(Codegen &cg, llvm::Value *count)
{
    if (!cg.geometryXfbMetaPtr) return;
    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Value *metaBase = cg.b->CreateBitCast(
        cg.geometryXfbMetaPtr, i32->getPointerTo(1));
    /* stream block 0, generated at word 3. */
    llvm::Value *generatedPtr = cg.b->CreateGEP(
        i32, metaBase, cg.b->getInt32(3));
    cg.b->CreateAtomicRMW(llvm::AtomicRMWInst::Add, generatedPtr, count,
                          llvm::MaybeAlign(),
                          llvm::AtomicOrdering::Monotonic);
}

static void emitMeshPrimitiveAttrs(Codegen &cg, llvm::Value *primIdx,
                                   llvm::Value *layer,
                                   llvm::Value *viewportIndex,
                                   llvm::Value *primIdVal)
{
    if (!cg.meshOut) return;
    llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
    llvm::Type *meshPtrTy = cg.meshOut->getType();
    llvm::Type *i32 = cg.b->getInt32Ty();
    if (cg.meshUsesLayer) {
        llvm::Value *lv = coerceScalar(cg, layer, MGLIR_SCALAR_INT);
        if (cg.meshFlagsVal) {
            llvm::Value *isMs = cg.b->CreateICmpNE(
                cg.b->CreateAnd(cg.meshFlagsVal,
                                cg.b->getInt32(MGL_AIR_GS_FLAG_MS_LAYERED)),
                cg.b->getInt32(0));
            llvm::Value *plane = cg.b->CreateAnd(
                cg.b->CreateLShr(cg.meshFlagsVal, cg.b->getInt32(8)),
                cg.b->getInt32(0xF));
            llvm::Value *msLv = cg.b->CreateAdd(
                cg.b->CreateShl(lv, cg.b->getInt32(3)), plane);
            lv = cg.b->CreateSelect(isMs, msLv, lv);
        }
        llvm::FunctionCallee fn = cg.mod->getOrInsertFunction(
            "air.set_render_target_array_index_mesh.i32",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32}, false));
        cg.b->CreateCall(fn, {cg.meshOut, primIdx, lv});
    }
    if (cg.meshUsesViewport) {
        llvm::Value *vv = coerceScalar(cg, viewportIndex, MGLIR_SCALAR_INT);
        llvm::FunctionCallee fn = cg.mod->getOrInsertFunction(
            "air.set_viewport_array_index_mesh.i32",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32}, false));
        cg.b->CreateCall(fn, {cg.meshOut, primIdx, vv});
    }
    if (cg.meshUsesPrimId) {
        llvm::Value *pv = coerceScalar(cg, primIdVal, MGLIR_SCALAR_INT);
        llvm::FunctionCallee fn = cg.mod->getOrInsertFunction(
            "air.set_primitive_id_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32}, false));
        cg.b->CreateCall(fn, {cg.meshOut, primIdx, pv});
    }
}

static void emitMeshSetVertexDataSlot(Codegen &cg, uint32_t dataIdx,
                                      llvm::Value *vtxIdx,
                                      const MType &slotRawTy,
                                      llvm::Value *rawVal)
{
    if (!cg.meshOut || !rawVal) return;
    MType outTy = varyingFieldType(slotRawTy, /*has_gs=*/true);
    llvm::Value *val = rawVal;
    if (varyingUsesFloatCarrier(slotRawTy, /*has_gs=*/true)) {
        val = encodeFloatCarrier(cg, val, slotRawTy.scalar);
    }
    llvm::Type *wantTy = llvmType(outTy, *cg.ctx);
    if (val->getType() != wantTy) {
        if (wantTy->isFPOrFPVectorTy())
            val = coerceScalar(cg, val, MGLIR_SCALAR_FLOAT);
        else if (wantTy->isIntOrIntVectorTy())
            val = coerceScalar(cg, val, MGLIR_SCALAR_INT);
        if (val->getType() != wantTy &&
            val->getType()->getPrimitiveSizeInBits() ==
                wantTy->getPrimitiveSizeInBits())
            val = cg.b->CreateBitCast(val, wantTy);
    }
    const bool isInt = wantTy->isIntOrIntVectorTy();
    uint32_t comps = 1u;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(wantTy))
        comps = (uint32_t)vt->getElementCount().getFixedValue();
    const char *iname = nullptr;
    if (isInt) {
        iname = comps == 2u ? "air.set_vertex_data_mesh.v2i32"
              : comps == 3u ? "air.set_vertex_data_mesh.v3i32"
              : comps == 4u ? "air.set_vertex_data_mesh.v4i32"
                            : "air.set_vertex_data_mesh.i32";
    } else {
        iname = comps == 2u ? "air.set_vertex_data_mesh.v2f32"
              : comps == 3u ? "air.set_vertex_data_mesh.v3f32"
              : comps == 4u ? "air.set_vertex_data_mesh.v4f32"
                            : "air.set_vertex_data_mesh.f32";
    }
    llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
    llvm::Type *i32 = cg.b->getInt32Ty();
    llvm::FunctionCallee setData = cg.mod->getOrInsertFunction(
        iname, llvm::FunctionType::get(
                   voidTy, {cg.meshOut->getType(), i32, i32, wantTy}, false));
    cg.b->CreateCall(setData,
                     {cg.meshOut, cg.b->getInt32(dataIdx), vtxIdx, val});
}

static void emitMeshGSVertexData(Codegen &cg, llvm::Value *vtxIdx,
                                 llvm::Value *posGL, llvm::Value *pointSize,
                                 llvm::Value *clipDistances,
                                 llvm::Value *primIdVal)
{
    llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
    llvm::Type *meshPtrTy = cg.meshOut->getType();
    llvm::Type *i32 = cg.b->getInt32Ty();
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Type *v4f = llvm::FixedVectorType::get(f32, 4);

    /* OpenGL clip Z [-w, w] -> Metal [0, w] unless GL_ZERO_TO_ONE. */
    llvm::Value *posMtl = posGL;
    if (!cg.clipDepthZeroToOne) {
        llvm::Value *z = cg.b->CreateExtractElement(posMtl, cg.b->getInt32(2));
        llvm::Value *w = cg.b->CreateExtractElement(posMtl, cg.b->getInt32(3));
        llvm::Value *half = llvm::ConstantFP::get(f32, 0.5);
        z = cg.b->CreateFAdd(cg.b->CreateFMul(z, half),
                             cg.b->CreateFMul(w, half));
        posMtl = cg.b->CreateInsertElement(posMtl, z, cg.b->getInt32(2));
    }
    llvm::FunctionCallee setPosFn = cg.mod->getOrInsertFunction(
        "air.set_position_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, v4f}, false));
    cg.b->CreateCall(setPosFn, {cg.meshOut, vtxIdx, posMtl});

    if (cg.meshEmitPointSize) {
        llvm::FunctionCallee setPSizeFn = cg.mod->getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        cg.b->CreateCall(setPSizeFn, {cg.meshOut, vtxIdx, pointSize});
    }

    if (cg.meshClipCount > 0u) {
        llvm::FunctionCallee setClipFn = cg.mod->getOrInsertFunction(
            "air.set_clip_distance_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32, f32}, false));
        MType floatTy;
        floatTy.scalar = MGLIR_SCALAR_FLOAT;
        uint32_t clipArrN = 0u;
        if (clipDistances) {
            if (auto *at = llvm::dyn_cast<llvm::ArrayType>(
                    clipDistances->getType())) {
                clipArrN = (uint32_t)at->getNumElements();
            }
        }
        for (uint32_t ci = 0u; ci < cg.meshClipCount; ++ci) {
            llvm::Value *cv = (ci < clipArrN)
                ? cg.b->CreateExtractValue(clipDistances, ci)
                : llvm::ConstantFP::get(f32, 1.0);
            cg.b->CreateCall(setClipFn,
                             {cg.meshOut, cg.b->getInt32(ci), vtxIdx, cv});
            if (cg.meshClipDataIdx0 != UINT32_MAX) {
                emitMeshSetVertexDataSlot(cg, cg.meshClipDataIdx0 + ci, vtxIdx,
                                          floatTy, cv);
            }
        }
    }

    if (cg.auxSyms) {
        for (VarSym &varying : *cg.auxSyms) {
            if (varying.kind != VarSym::OUTPUT ||
                varying.location == UINT32_MAX || varying.stream != 0)
                continue;
            auto it = cg.meshLocToDataIdx.find(varying.location);
            if (it == cg.meshLocToDataIdx.end()) continue;
            const uint32_t baseDataIdx = it->second;
            const MType &t = varying.type;
            const std::string vkey = mgl::air::lvalueStorageKey(varying);
            if (t.isArray() && cg.arrayMem.count(vkey)) {
                auto memIt = cg.arrayMemTypes.find(vkey);
                if (memIt != cg.arrayMemTypes.end()) {
                    if (auto *aty = llvm::dyn_cast<llvm::ArrayType>(memIt->second)) {
                        MType elTy = t;
                        elTy.arr = 0;
                        for (uint32_t k = 0; k < (uint32_t)t.arr; ++k) {
                            llvm::Value *ep = arrayMemGEP(
                                cg, vkey, cg.arrayMem[vkey], cg.b->getInt32(k));
                            llvm::Value *el = cg.b->CreateAlignedLoad(
                                aty->getElementType(), ep, llvm::Align(4));
                            emitMeshSetVertexDataSlot(cg, baseDataIdx + k,
                                                      vtxIdx, elTy, el);
                        }
                        continue;
                    }
                }
            }
            llvm::Type *ty = llvmType(t, *cg.ctx);
            llvm::Value *value = nullptr;
            if (cg.lvalues.count(vkey))
                value = cg.lvalues[vkey];
            else if (cg.lvalues.count(varying.name))
                value = cg.lvalues[varying.name];
            else
                value = llvm::UndefValue::get(ty);

            const bool arr = t.isArray() && t.arr > 0;
            const bool mat = t.isMatrix() && t.cols > 0;
            if (arr || mat) {
                const uint32_t elements = arr ? (uint32_t)t.arr : 1u;
                const uint32_t cols = mat ? t.cols : 1u;
                const MType locTy = controlPointLocationType(t);
                for (uint32_t element = 0; element < elements; ++element) {
                    llvm::Value *elem = value;
                    if (elements > 1 && elem->getType()->isArrayTy())
                        elem = cg.b->CreateExtractValue(elem, element);
                    for (uint32_t c = 0; c < cols; ++c) {
                        llvm::Value *locVal = elem;
                        if (cols > 1 && elem->getType()->isArrayTy())
                            locVal = cg.b->CreateExtractValue(elem, c);
                        emitMeshSetVertexDataSlot(
                            cg, baseDataIdx + element * cols + c, vtxIdx,
                            locTy, locVal);
                    }
                }
            } else {
                emitMeshSetVertexDataSlot(cg, baseDataIdx, vtxIdx, t, value);
            }
        }
    }

    if (cg.meshPrimIdDataIdx != UINT32_MAX) {
        llvm::Value *pid = coerceScalar(cg, primIdVal, MGLIR_SCALAR_INT);
        llvm::Value *pidF = cg.b->CreateUIToFP(pid, f32);
        MType floatTy;
        floatTy.scalar = MGLIR_SCALAR_FLOAT;
        emitMeshSetVertexDataSlot(cg, cg.meshPrimIdDataIdx, vtxIdx, floatTy,
                                  pidF);
    }
}

void emitGeometryEndPrimitive(Codegen &cg)
{
    if (cg.meshStripCountPtr) {
        cg.b->CreateStore(cg.b->getInt32(0), cg.meshStripCountPtr);
    }
    if (cg.geometryCountPtr && cg.geometryWorkItemId && cg.meshFlagsVal) {
        llvm::Value *xfbOn = cg.b->CreateICmpNE(
            cg.b->CreateAnd(cg.meshFlagsVal,
                            cg.b->getInt32(MGL_AIR_GS_FLAG_XFB_ACTIVE)),
            cg.b->getInt32(0));
        llvm::BasicBlock *xfbEndBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_endprim_xfb", cg.fn);
        llvm::BasicBlock *afterBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_endprim_done", cg.fn);
        cg.b->CreateCondBr(xfbOn, xfbEndBB, afterBB);
        cg.b->SetInsertPoint(xfbEndBB);
        cg.b->CreateAlignedStore(cg.b->getInt32(0), geometryCounterPtr(cg, 1),
                                 llvm::Align(4));
        cg.b->CreateBr(afterBB);
        cg.b->SetInsertPoint(afterBB);
    } else if (cg.geometryCountPtr && cg.geometryWorkItemId && !cg.meshOut) {
        cg.b->CreateAlignedStore(cg.b->getInt32(0), geometryCounterPtr(cg, 1),
                                 llvm::Align(4));
    }
}

llvm::Value *emitGeometryVertex(Codegen &cg)
{
    if (!cg.isGeometry || !cg.meshOut || !cg.geometryPrimitiveId ||
        !cg.meshVtxCountPtr || !cg.meshPrimCountPtr || !cg.meshStripCountPtr ||
        !cg.meshEmitCountPtr) {
        cg.err = 1;
        cg.errmsg = "GS AIR codegen: EmitVertex requires the Mesh GS output ABI";
        return nullptr;
    }
    llvm::Type *voidTy = llvm::Type::getVoidTy(*cg.ctx);
    llvm::Type *i8 = cg.b->getInt8Ty();
    llvm::Type *i32 = cg.b->getInt32Ty();
    llvm::Type *f32 = llvm::Type::getFloatTy(*cg.ctx);
    llvm::Value *pos = cg.lvalues.count("gl_Position")
        ? cg.lvalues["gl_Position"]
        : llvm::ConstantVector::get({
              llvm::ConstantFP::get(f32, 0.0),
              llvm::ConstantFP::get(f32, 0.0),
              llvm::ConstantFP::get(f32, 0.0),
              llvm::ConstantFP::get(f32, 1.0)});
    pos = coerceScalar(cg, pos, MGLIR_SCALAR_FLOAT);
    llvm::Type *v4 = llvm::FixedVectorType::get(f32, 4);
    if (pos->getType() != v4) {
        if (pos->getType()->isVectorTy()) pos = cg.b->CreateBitCast(pos, v4);
        else pos = cg.b->CreateVectorSplat(4, pos);
    }
    llvm::Value *pointSize = cg.lvalues.count("gl_PointSize")
        ? coerceScalar(cg, cg.lvalues["gl_PointSize"], MGLIR_SCALAR_FLOAT)
        : llvm::ConstantFP::get(f32, 1.0);
    llvm::Value *cullDistances = cg.lvalues.count("gl_CullDistance")
        ? cg.lvalues["gl_CullDistance"] : defaultCullDistances(cg);
    llvm::Value *clipDistances = cg.lvalues.count("gl_ClipDistance")
        ? cg.lvalues["gl_ClipDistance"] : defaultClipDistances(cg);
    llvm::Value *layer = cg.lvalues.count("gl_Layer")
        ? cg.lvalues["gl_Layer"] : cg.b->getInt32(0);
    llvm::Value *viewportIndex = cg.lvalues.count("gl_ViewportIndex")
        ? cg.lvalues["gl_ViewportIndex"] : cg.b->getInt32(0);
    llvm::Value *primIdVal = cg.lvalues.count("gl_PrimitiveID")
        ? cg.lvalues["gl_PrimitiveID"] : cg.geometryPrimitiveId;

    /* ---- Direct AIR 2.9 Mesh Shader output (zero intermediate buffer) ---- */
    const bool pointAsTri =
        (cg.geometryOutputType == MGL_AST_GS_OUT_POINTS && !cg.meshEmitPointSize);
    llvm::Value *mEmit = cg.b->CreateLoad(i32, cg.meshEmitCountPtr);
    llvm::Value *mVtx = cg.b->CreateLoad(i32, cg.meshVtxCountPtr);
    const uint32_t maxEmit = std::min(cg.geometryMaxVertices,
                                      pointAsTri ? (cg.meshMaxVertices / 4u) : cg.meshMaxVertices);
    llvm::Value *vtxNeeded = pointAsTri
        ? cg.b->CreateAdd(mVtx, cg.b->getInt32(3))
        : mVtx;
    llvm::Value *canMeshEmit = cg.b->CreateAnd(
        cg.b->CreateICmpULT(mEmit, cg.b->getInt32(maxEmit)),
        cg.b->CreateICmpULT(vtxNeeded, cg.b->getInt32(cg.meshMaxVertices)));
    llvm::BasicBlock *meshEmitBB =
        llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_emit", cg.fn);
    llvm::BasicBlock *afterMeshBB =
        llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_after", cg.fn);
    cg.b->CreateCondBr(canMeshEmit, meshEmitBB, afterMeshBB);

    cg.b->SetInsertPoint(meshEmitBB);
    if (!pointAsTri) {
        emitMeshGSVertexData(cg, mVtx, pos, pointSize, clipDistances, primIdVal);
    }
    llvm::FunctionCallee setIndexFn = cg.mod->getOrInsertFunction(
        "air.set_index_mesh",
        llvm::FunctionType::get(voidTy, {cg.meshOut->getType(), i32, i8},
                                false));
    llvm::Value *mStrip = cg.b->CreateLoad(i32, cg.meshStripCountPtr);
    llvm::Value *mPrim = cg.b->CreateLoad(i32, cg.meshPrimCountPtr);
    llvm::Value *trackGen = cg.meshFlagsVal
        ? cg.b->CreateICmpNE(
              cg.b->CreateAnd(cg.meshFlagsVal,
                              cg.b->getInt32(MGL_AIR_GS_FLAG_XFB_ACTIVE |
                                             MGL_AIR_GS_FLAG_QUERY_ACTIVE)),
              cg.b->getInt32(0))
        : cg.b->getInt1(false);
    auto maybeCountGenerated = [&]() {
        if (!cg.geometryXfbMetaPtr) return;
        llvm::BasicBlock *cntBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_gen_add", cg.fn);
        llvm::BasicBlock *cntDoneBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_gen_done", cg.fn);
        cg.b->CreateCondBr(trackGen, cntBB, cntDoneBB);
        cg.b->SetInsertPoint(cntBB);
        geometryStream0GeneratedAdd(cg, cg.b->getInt32(1));
        cg.b->CreateBr(cntDoneBB);
        cg.b->SetInsertPoint(cntDoneBB);
    };

    if (cg.geometryOutputType == MGL_AST_GS_OUT_POINTS) {
        maybeCountGenerated();
        llvm::Value *notCulled = cg.b->CreateNot(
            geometryPrimitiveCulled(cg, {cullDistances}));
        llvm::Value *room = cg.b->CreateICmpULT(
            mPrim, cg.b->getInt32(cg.meshMaxPrimitives));
        llvm::BasicBlock *ptEmitBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_pt_ok", cg.fn);
        llvm::BasicBlock *ptDoneBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_pt_done", cg.fn);
        cg.b->CreateCondBr(cg.b->CreateAnd(notCulled, room), ptEmitBB,
                           ptDoneBB);
        cg.b->SetInsertPoint(ptEmitBB);
        if (pointAsTri) {
            /* Expand point into exact gl_PointSize x gl_PointSize screen quad
             * (2 triangles, 4 vertices) using vp_width/vp_height from gather params. */
            llvm::Value *px = cg.b->CreateExtractElement(pos, cg.b->getInt32(0));
            llvm::Value *py = cg.b->CreateExtractElement(pos, cg.b->getInt32(1));
            llvm::Value *pw = cg.b->CreateExtractElement(pos, cg.b->getInt32(3));
            llvm::Value *vpW = llvm::ConstantFP::get(f32, 1.0);
            llvm::Value *vpH = llvm::ConstantFP::get(f32, 1.0);
            if (cg.geometryGatherParamsPtr) {
                llvm::Value *wPtr = cg.b->CreateInBoundsGEP(
                    cg.b->getInt8Ty(), cg.geometryGatherParamsPtr,
                    cg.b->getInt64(offsetof(MGLAIRGSGatherParams, vp_width)));
                llvm::Value *hPtr = cg.b->CreateInBoundsGEP(
                    cg.b->getInt8Ty(), cg.geometryGatherParamsPtr,
                    cg.b->getInt64(offsetof(MGLAIRGSGatherParams, vp_height)));
                vpW = cg.b->CreateLoad(f32, cg.b->CreateBitCast(wPtr, f32->getPointerTo(1)));
                vpH = cg.b->CreateLoad(f32, cg.b->CreateBitCast(hPtr, f32->getPointerTo(1)));
                vpW = cg.b->CreateSelect(
                    cg.b->CreateFCmpOGT(vpW, llvm::ConstantFP::get(f32, 0.5)),
                    vpW, llvm::ConstantFP::get(f32, 1.0));
                vpH = cg.b->CreateSelect(
                    cg.b->CreateFCmpOGT(vpH, llvm::ConstantFP::get(f32, 0.5)),
                    vpH, llvm::ConstantFP::get(f32, 1.0));
            }
            llvm::Value *ps = pointSize ? pointSize : llvm::ConstantFP::get(f32, 1.0);
            llvm::Value *hx = cg.b->CreateFMul(cg.b->CreateFDiv(ps, vpW), pw);
            llvm::Value *hy = cg.b->CreateFMul(cg.b->CreateFDiv(ps, vpH), pw);
            llvm::Value *negHx = cg.b->CreateFNeg(hx);
            llvm::Value *negHy = cg.b->CreateFNeg(hy);
            auto makeOffPos = [&](llvm::Value *dx, llvm::Value *dy) {
                llvm::Value *p = cg.b->CreateInsertElement(pos, cg.b->CreateFAdd(px, dx), cg.b->getInt32(0));
                return cg.b->CreateInsertElement(p, cg.b->CreateFAdd(py, dy), cg.b->getInt32(1));
            };
            llvm::Value *v0 = mVtx;
            llvm::Value *v1 = cg.b->CreateAdd(mVtx, cg.b->getInt32(1));
            llvm::Value *v2 = cg.b->CreateAdd(mVtx, cg.b->getInt32(2));
            llvm::Value *v3 = cg.b->CreateAdd(mVtx, cg.b->getInt32(3));
            emitMeshGSVertexData(cg, v0, makeOffPos(negHx, negHy), pointSize, clipDistances, primIdVal);
            emitMeshGSVertexData(cg, v1, makeOffPos(hx, negHy), pointSize, clipDistances, primIdVal);
            emitMeshGSVertexData(cg, v2, makeOffPos(negHx, hy), pointSize, clipDistances, primIdVal);
            emitMeshGSVertexData(cg, v3, makeOffPos(hx, hy), pointSize, clipDistances, primIdVal);
            llvm::Value *baseIdx0 = cg.b->CreateMul(mPrim, cg.b->getInt32(3));
            llvm::Value *p1 = cg.b->CreateAdd(mPrim, cg.b->getInt32(1));
            llvm::Value *baseIdx1 = cg.b->CreateMul(p1, cg.b->getInt32(3));
            cg.b->CreateCall(setIndexFn, {cg.meshOut, baseIdx0, cg.b->CreateTrunc(v0, i8)});
            cg.b->CreateCall(setIndexFn, {cg.meshOut, cg.b->CreateAdd(baseIdx0, cg.b->getInt32(1)), cg.b->CreateTrunc(v1, i8)});
            cg.b->CreateCall(setIndexFn, {cg.meshOut, cg.b->CreateAdd(baseIdx0, cg.b->getInt32(2)), cg.b->CreateTrunc(v2, i8)});
            cg.b->CreateCall(setIndexFn, {cg.meshOut, baseIdx1, cg.b->CreateTrunc(v1, i8)});
            cg.b->CreateCall(setIndexFn, {cg.meshOut, cg.b->CreateAdd(baseIdx1, cg.b->getInt32(1)), cg.b->CreateTrunc(v3, i8)});
            cg.b->CreateCall(setIndexFn, {cg.meshOut, cg.b->CreateAdd(baseIdx1, cg.b->getInt32(2)), cg.b->CreateTrunc(v2, i8)});
            emitMeshPrimitiveAttrs(cg, mPrim, layer, viewportIndex, primIdVal);
            emitMeshPrimitiveAttrs(cg, p1, layer, viewportIndex, primIdVal);
            cg.b->CreateStore(cg.b->CreateAdd(mPrim, cg.b->getInt32(2)),
                              cg.meshPrimCountPtr);
        } else {
            cg.b->CreateCall(setIndexFn,
                             {cg.meshOut, mPrim, cg.b->CreateTrunc(mVtx, i8)});
            emitMeshPrimitiveAttrs(cg, mPrim, layer, viewportIndex, primIdVal);
            cg.b->CreateStore(cg.b->CreateAdd(mPrim, cg.b->getInt32(1)),
                              cg.meshPrimCountPtr);
        }
        cg.b->CreateBr(ptDoneBB);
        cg.b->SetInsertPoint(ptDoneBB);
    } else if (cg.geometryOutputType == MGL_AST_GS_OUT_LINE_STRIP) {
        llvm::Value *hasLine = cg.b->CreateICmpUGE(mStrip, cg.b->getInt32(1));
        llvm::BasicBlock *lineBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_line", cg.fn);
        llvm::BasicBlock *lineAdvBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_line_adv", cg.fn);
        cg.b->CreateCondBr(hasLine, lineBB, lineAdvBB);
        cg.b->SetInsertPoint(lineBB);
        maybeCountGenerated();
        llvm::Value *prevV1 = cg.b->CreateLoad(i32, cg.meshPrevV1Ptr);
        llvm::Value *prevCull1 = cg.b->CreateLoad(
            llvm::ArrayType::get(f32, MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT),
            cg.meshPrevCull1Ptr);
        llvm::Value *notCulled = cg.b->CreateNot(
            geometryPrimitiveCulled(cg, {prevCull1, cullDistances}));
        llvm::Value *room = cg.b->CreateICmpULT(
            mPrim, cg.b->getInt32(cg.meshMaxPrimitives));
        llvm::BasicBlock *lineOkBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_line_ok", cg.fn);
        cg.b->CreateCondBr(cg.b->CreateAnd(notCulled, room), lineOkBB,
                           lineAdvBB);
        cg.b->SetInsertPoint(lineOkBB);
        llvm::Value *baseIdx = cg.b->CreateMul(mPrim, cg.b->getInt32(2));
        cg.b->CreateCall(setIndexFn,
                         {cg.meshOut, baseIdx, cg.b->CreateTrunc(prevV1, i8)});
        cg.b->CreateCall(setIndexFn,
                         {cg.meshOut, cg.b->CreateAdd(baseIdx, cg.b->getInt32(1)),
                          cg.b->CreateTrunc(mVtx, i8)});
        emitMeshPrimitiveAttrs(cg, mPrim, layer, viewportIndex, primIdVal);
        cg.b->CreateStore(cg.b->CreateAdd(mPrim, cg.b->getInt32(1)),
                          cg.meshPrimCountPtr);
        cg.b->CreateBr(lineAdvBB);
        cg.b->SetInsertPoint(lineAdvBB);
        cg.b->CreateStore(mVtx, cg.meshPrevV1Ptr);
        cg.b->CreateStore(cullDistances, cg.meshPrevCull1Ptr);
    } else {
        /* Triangle strip (GL 4.6 §10.1.7 odd/even winding). */
        llvm::Type *cullArrTy =
            llvm::ArrayType::get(f32, MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);
        llvm::Value *hasTri = cg.b->CreateICmpUGE(mStrip, cg.b->getInt32(2));
        llvm::BasicBlock *triBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_tri", cg.fn);
        llvm::BasicBlock *triAdvBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_tri_adv", cg.fn);
        cg.b->CreateCondBr(hasTri, triBB, triAdvBB);
        cg.b->SetInsertPoint(triBB);
        maybeCountGenerated();
        llvm::Value *prevV0 = cg.b->CreateLoad(i32, cg.meshPrevV0Ptr);
        llvm::Value *prevV1 = cg.b->CreateLoad(i32, cg.meshPrevV1Ptr);
        llvm::Value *prevCull0 = cg.b->CreateLoad(cullArrTy, cg.meshPrevCull0Ptr);
        llvm::Value *prevCull1 = cg.b->CreateLoad(cullArrTy, cg.meshPrevCull1Ptr);
        llvm::Value *odd = cg.b->CreateICmpNE(
            cg.b->CreateAnd(mStrip, cg.b->getInt32(1)), cg.b->getInt32(0));
        llvm::Value *v0 = cg.b->CreateSelect(odd, prevV1, prevV0);
        llvm::Value *v1 = cg.b->CreateSelect(odd, prevV0, prevV1);
        llvm::Value *notCulled = cg.b->CreateNot(geometryPrimitiveCulled(
            cg, {prevCull0, prevCull1, cullDistances}));
        llvm::Value *room = cg.b->CreateICmpULT(
            mPrim, cg.b->getInt32(cg.meshMaxPrimitives));
        llvm::BasicBlock *triOkBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_mesh_tri_ok", cg.fn);
        cg.b->CreateCondBr(cg.b->CreateAnd(notCulled, room), triOkBB, triAdvBB);
        cg.b->SetInsertPoint(triOkBB);
        llvm::Value *baseIdx = cg.b->CreateMul(mPrim, cg.b->getInt32(3));
        cg.b->CreateCall(setIndexFn,
                         {cg.meshOut, baseIdx, cg.b->CreateTrunc(v0, i8)});
        cg.b->CreateCall(setIndexFn,
                         {cg.meshOut, cg.b->CreateAdd(baseIdx, cg.b->getInt32(1)),
                          cg.b->CreateTrunc(v1, i8)});
        cg.b->CreateCall(setIndexFn,
                         {cg.meshOut, cg.b->CreateAdd(baseIdx, cg.b->getInt32(2)),
                          cg.b->CreateTrunc(mVtx, i8)});
        emitMeshPrimitiveAttrs(cg, mPrim, layer, viewportIndex, primIdVal);
        cg.b->CreateStore(cg.b->CreateAdd(mPrim, cg.b->getInt32(1)),
                          cg.meshPrimCountPtr);
        cg.b->CreateBr(triAdvBB);
        cg.b->SetInsertPoint(triAdvBB);
        llvm::Value *curPrevV1 = cg.b->CreateLoad(i32, cg.meshPrevV1Ptr);
        llvm::Value *curPrevCull1 =
            cg.b->CreateLoad(cullArrTy, cg.meshPrevCull1Ptr);
        cg.b->CreateStore(curPrevV1, cg.meshPrevV0Ptr);
        cg.b->CreateStore(mVtx, cg.meshPrevV1Ptr);
        cg.b->CreateStore(curPrevCull1, cg.meshPrevCull0Ptr);
        cg.b->CreateStore(cullDistances, cg.meshPrevCull1Ptr);
    }
    cg.b->CreateStore(cg.b->CreateAdd(mVtx, cg.b->getInt32(pointAsTri ? 4 : 1)),
                      cg.meshVtxCountPtr);
    cg.b->CreateStore(cg.b->CreateAdd(mStrip, cg.b->getInt32(1)),
                      cg.meshStripCountPtr);
    cg.b->CreateStore(cg.b->CreateAdd(mEmit, cg.b->getInt32(1)),
                      cg.meshEmitCountPtr);
    cg.b->CreateBr(afterMeshBB);

    cg.b->SetInsertPoint(afterMeshBB);
    /* ---- Optional ordered-XFB stage-out capture (skipped when XFB is off) ---- */
    if (!cg.geometryOutputPtr || !cg.geometryCountPtr ||
        cg.geometryRecordCount < 2 || !cg.meshFlagsVal) {
        return cg.b->getInt32(0);
    }
    llvm::Value *xfbActive = cg.b->CreateICmpNE(
        cg.b->CreateAnd(cg.meshFlagsVal,
                        cg.b->getInt32(MGL_AIR_GS_FLAG_XFB_ACTIVE)),
        cg.b->getInt32(0));
    llvm::BasicBlock *xfbCheckBB =
        llvm::BasicBlock::Create(*cg.ctx, "gs_xfb_check", cg.fn);
    llvm::BasicBlock *doneBB =
        llvm::BasicBlock::Create(*cg.ctx, "gs_emit_done", cg.fn);
    cg.b->CreateCondBr(xfbActive, xfbCheckBB, doneBB);

    cg.b->SetInsertPoint(xfbCheckBB);
    llvm::Value *outputCountPtr = geometryCounterPtr(cg, 0);
    llvm::Value *stripCountPtr = geometryCounterPtr(cg, 1);
    llvm::Value *emitCountPtr = geometryCounterPtr(cg, 2);
    llvm::Value *emitCount = cg.b->CreateAlignedLoad(
        cg.b->getInt32Ty(), emitCountPtr, llvm::Align(4));
    llvm::Value *canEmit = cg.b->CreateICmpULT(
        emitCount, cg.b->getInt32(cg.geometryMaxVertices));
    llvm::BasicBlock *emitBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_emit", cg.fn);
    cg.b->CreateCondBr(canEmit, emitBB, doneBB);
    cg.b->SetInsertPoint(emitBB);

    if (cg.geometryOutputType == MGL_AST_GS_OUT_POINTS) {
        llvm::Value *outputCount = cg.b->CreateAlignedLoad(
            cg.b->getInt32Ty(), outputCountPtr, llvm::Align(4));
        llvm::Value *stripCount = cg.b->CreateAlignedLoad(
            cg.b->getInt32Ty(), stripCountPtr, llvm::Align(4));
        llvm::Value *outputRecord = cg.b->CreateAdd(
            outputCount, cg.b->getInt32(2));
        storeGeometryPosition(cg, outputRecord, pos);
        storeGeometryPointSize(cg, outputRecord, pointSize);
        storeGeometryCullDistances(cg, outputRecord, cullDistances);
        storeGeometryClipDistances(cg, outputRecord, clipDistances);
        storeGeometryVaryings(cg, outputRecord);
        storeGeometryLayer(cg, outputRecord, layer);
        storeGeometryViewportIndex(cg, outputRecord, viewportIndex);
        storeGeometryPrimitiveId(cg, outputRecord);
        llvm::Value *visibleIncrement = cg.b->CreateSelect(
            geometryPrimitiveCulled(cg, {cullDistances}),
            cg.b->getInt32(0), cg.b->getInt32(1));
        cg.b->CreateAlignedStore(
            cg.b->CreateAdd(outputCount, visibleIncrement),
            outputCountPtr, llvm::Align(4));
        cg.b->CreateAlignedStore(
            cg.b->CreateAdd(stripCount, cg.b->getInt32(1)),
            stripCountPtr, llvm::Align(4));
        cg.b->CreateAlignedStore(
            cg.b->CreateAdd(emitCount, cg.b->getInt32(1)),
            emitCountPtr, llvm::Align(4));
        cg.b->CreateBr(doneBB);
        cg.b->SetInsertPoint(doneBB);
        return cg.b->getInt32(0);
    }

    llvm::Value *stripCount = cg.b->CreateAlignedLoad(
        cg.b->getInt32Ty(), stripCountPtr, llvm::Align(4));

    if (cg.geometryOutputType == MGL_AST_GS_OUT_LINE_STRIP) {
        llvm::Value *hasLine = cg.b->CreateICmpUGE(
            stripCount, cg.b->getInt32(1));
        llvm::BasicBlock *lineBB = llvm::BasicBlock::Create(
            *cg.ctx, "gs_emit_line", cg.fn);
        llvm::BasicBlock *advanceBB = llvm::BasicBlock::Create(
            *cg.ctx, "gs_emit_line_advance", cg.fn);
        cg.b->CreateCondBr(hasLine, lineBB, advanceBB);

        cg.b->SetInsertPoint(lineBB);
        llvm::Value *previous = loadGeometryPosition(cg, 0);
        llvm::Value *previousPoint = loadGeometryPointSize(cg, 0);
        llvm::Value *previousCull = loadGeometryCullDistances(cg, 0);
        llvm::Value *previousClip = loadGeometryClipDistances(cg, 0);
        llvm::Value *previousLayer = loadGeometryLayer(cg, 0);
        llvm::Value *previousViewport = loadGeometryViewportIndex(cg, 0);
        llvm::Value *outputCount = cg.b->CreateAlignedLoad(
            cg.b->getInt32Ty(), outputCountPtr, llvm::Align(4));
        llvm::Value *outputRecord = cg.b->CreateAdd(
            outputCount, cg.b->getInt32(2));
        storeGeometryPosition(cg, outputRecord, previous);
        storeGeometryPointSize(cg, outputRecord, previousPoint);
        storeGeometryCullDistances(cg, outputRecord, previousCull);
        storeGeometryClipDistances(cg, outputRecord, previousClip);
        storeGeometryLayer(cg, outputRecord, previousLayer);
        storeGeometryViewportIndex(cg, outputRecord, previousViewport);
        copyGeometryPrimitiveId(cg, outputRecord, 0);
        copyGeometryVaryings(cg, outputRecord, 0);
        storeGeometryPosition(cg,
            cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), pos);
        storeGeometryPointSize(cg,
            cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), pointSize);
        storeGeometryCullDistances(cg,
            cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), cullDistances);
        storeGeometryClipDistances(cg,
            cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), clipDistances);
        storeGeometryLayer(cg,
            cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), layer);
        storeGeometryViewportIndex(cg,
            cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), viewportIndex);
        storeGeometryPrimitiveId(cg,
            cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)));
        storeGeometryVaryings(
            cg, cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)));
        llvm::Value *lineIncrement = cg.b->CreateSelect(
            geometryPrimitiveCulled(cg, {previousCull, cullDistances}),
            cg.b->getInt32(0), cg.b->getInt32(2));
        cg.b->CreateAlignedStore(
            cg.b->CreateAdd(outputCount, lineIncrement),
            outputCountPtr, llvm::Align(4));
        cg.b->CreateBr(advanceBB);

        cg.b->SetInsertPoint(advanceBB);
        storeGeometryPosition(cg, cg.b->getInt32(0), pos);
        storeGeometryPointSize(cg, cg.b->getInt32(0), pointSize);
        storeGeometryCullDistances(cg, cg.b->getInt32(0), cullDistances);
        storeGeometryClipDistances(cg, cg.b->getInt32(0), clipDistances);
        storeGeometryLayer(cg, cg.b->getInt32(0), layer);
        storeGeometryViewportIndex(cg, cg.b->getInt32(0), viewportIndex);
        storeGeometryPrimitiveId(cg, cg.b->getInt32(0));
        storeGeometryVaryings(cg, cg.b->getInt32(0));
        cg.b->CreateAlignedStore(
            cg.b->CreateAdd(stripCount, cg.b->getInt32(1)),
            stripCountPtr, llvm::Align(4));
        cg.b->CreateAlignedStore(
            cg.b->CreateAdd(emitCount, cg.b->getInt32(1)),
            emitCountPtr, llvm::Align(4));
        cg.b->CreateBr(doneBB);
        cg.b->SetInsertPoint(doneBB);
        return cg.b->getInt32(0);
    }

    llvm::Value *hasTriangle = cg.b->CreateICmpUGE(
        stripCount, cg.b->getInt32(2));
    llvm::BasicBlock *triangleBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_emit_triangle", cg.fn);
    llvm::BasicBlock *advanceBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_emit_advance", cg.fn);
    cg.b->CreateCondBr(hasTriangle, triangleBB, advanceBB);

    cg.b->SetInsertPoint(triangleBB);
    llvm::Value *previous0 = loadGeometryPosition(cg, 0);
    llvm::Value *previous1 = loadGeometryPosition(cg, 1);
    llvm::Value *previousPoint0 = loadGeometryPointSize(cg, 0);
    llvm::Value *previousPoint1 = loadGeometryPointSize(cg, 1);
    llvm::Value *previousCull0 = loadGeometryCullDistances(cg, 0);
    llvm::Value *previousCull1 = loadGeometryCullDistances(cg, 1);
    llvm::Value *previousClip0 = loadGeometryClipDistances(cg, 0);
    llvm::Value *previousClip1 = loadGeometryClipDistances(cg, 1);
    llvm::Value *previousLayer0 = loadGeometryLayer(cg, 0);
    llvm::Value *previousLayer1 = loadGeometryLayer(cg, 1);
    llvm::Value *previousViewport0 = loadGeometryViewportIndex(cg, 0);
    llvm::Value *previousViewport1 = loadGeometryViewportIndex(cg, 1);
    llvm::Value *odd = cg.b->CreateICmpNE(
        cg.b->CreateAnd(stripCount, cg.b->getInt32(1)), cg.b->getInt32(0));
    llvm::Value *first = cg.b->CreateSelect(odd, previous1, previous0);
    llvm::Value *second = cg.b->CreateSelect(odd, previous0, previous1);
    llvm::Value *firstPoint = cg.b->CreateSelect(
        odd, previousPoint1, previousPoint0);
    llvm::Value *secondPoint = cg.b->CreateSelect(
        odd, previousPoint0, previousPoint1);
    llvm::Value *firstCull = cg.b->CreateSelect(
        odd, previousCull1, previousCull0);
    llvm::Value *secondCull = cg.b->CreateSelect(
        odd, previousCull0, previousCull1);
    llvm::Value *firstClip = cg.b->CreateSelect(
        odd, previousClip1, previousClip0);
    llvm::Value *secondClip = cg.b->CreateSelect(
        odd, previousClip0, previousClip1);
    llvm::Value *firstLayer = cg.b->CreateSelect(
        odd, previousLayer1, previousLayer0);
    llvm::Value *secondLayer = cg.b->CreateSelect(
        odd, previousLayer0, previousLayer1);
    llvm::Value *firstViewport = cg.b->CreateSelect(
        odd, previousViewport1, previousViewport0);
    llvm::Value *secondViewport = cg.b->CreateSelect(
        odd, previousViewport0, previousViewport1);
    llvm::Value *outputCount = cg.b->CreateAlignedLoad(
        cg.b->getInt32Ty(), outputCountPtr, llvm::Align(4));
    llvm::Value *outputRecord = cg.b->CreateAdd(outputCount, cg.b->getInt32(2));
    storeGeometryPosition(cg, outputRecord, first);
    storeGeometryPointSize(cg, outputRecord, firstPoint);
    storeGeometryCullDistances(cg, outputRecord, firstCull);
    storeGeometryClipDistances(cg, outputRecord, firstClip);
    storeGeometryLayer(cg, outputRecord, firstLayer);
    storeGeometryViewportIndex(cg, outputRecord, firstViewport);
    copyGeometryPrimitiveIdSelected(cg, outputRecord, 0, 1, odd);
    copyGeometryVaryingsSelected(cg, outputRecord, 0, 1, odd);
    storeGeometryPosition(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), second);
    storeGeometryPointSize(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), secondPoint);
    storeGeometryCullDistances(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), secondCull);
    storeGeometryClipDistances(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), secondClip);
    storeGeometryLayer(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), secondLayer);
    storeGeometryViewportIndex(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), secondViewport);
    copyGeometryPrimitiveIdSelected(
        cg, cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), 1, 0, odd);
    copyGeometryVaryingsSelected(
        cg, cg.b->CreateAdd(outputRecord, cg.b->getInt32(1)), 1, 0, odd);
    storeGeometryPosition(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)), pos);
    storeGeometryPointSize(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)), pointSize);
    storeGeometryCullDistances(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)), cullDistances);
    storeGeometryClipDistances(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)), clipDistances);
    storeGeometryLayer(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)), layer);
    storeGeometryViewportIndex(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)), viewportIndex);
    storeGeometryPrimitiveId(cg,
        cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)));
    storeGeometryVaryings(
        cg, cg.b->CreateAdd(outputRecord, cg.b->getInt32(2)));
    llvm::Value *triangleIncrement = cg.b->CreateSelect(
        geometryPrimitiveCulled(
            cg, {firstCull, secondCull, cullDistances}),
        cg.b->getInt32(0), cg.b->getInt32(3));
    cg.b->CreateAlignedStore(
        cg.b->CreateAdd(outputCount, triangleIncrement),
        outputCountPtr, llvm::Align(4));
    cg.b->CreateBr(advanceBB);

    cg.b->SetInsertPoint(advanceBB);
    llvm::Value *previous1ForNext = loadGeometryPosition(cg, 1);
    llvm::Value *previousPoint1ForNext = loadGeometryPointSize(cg, 1);
    llvm::Value *previousCull1ForNext = loadGeometryCullDistances(cg, 1);
    llvm::Value *previousClip1ForNext = loadGeometryClipDistances(cg, 1);
    llvm::Value *previousLayer1ForNext = loadGeometryLayer(cg, 1);
    llvm::Value *previousViewport1ForNext = loadGeometryViewportIndex(cg, 1);
    storeGeometryPosition(cg, cg.b->getInt32(0), previous1ForNext);
    storeGeometryPointSize(cg, cg.b->getInt32(0), previousPoint1ForNext);
    storeGeometryCullDistances(cg, cg.b->getInt32(0), previousCull1ForNext);
    storeGeometryClipDistances(cg, cg.b->getInt32(0), previousClip1ForNext);
    storeGeometryLayer(cg, cg.b->getInt32(0), previousLayer1ForNext);
    storeGeometryViewportIndex(cg, cg.b->getInt32(0), previousViewport1ForNext);
    copyGeometryPrimitiveId(cg, cg.b->getInt32(0), 1);
    copyGeometryVaryings(cg, cg.b->getInt32(0), 1);
    storeGeometryPosition(cg, cg.b->getInt32(1), pos);
    storeGeometryPointSize(cg, cg.b->getInt32(1), pointSize);
    storeGeometryCullDistances(cg, cg.b->getInt32(1), cullDistances);
    storeGeometryClipDistances(cg, cg.b->getInt32(1), clipDistances);
    storeGeometryLayer(cg, cg.b->getInt32(1), layer);
    storeGeometryViewportIndex(cg, cg.b->getInt32(1), viewportIndex);
    storeGeometryPrimitiveId(cg, cg.b->getInt32(1));
    storeGeometryVaryings(cg, cg.b->getInt32(1));
    cg.b->CreateAlignedStore(
        cg.b->CreateAdd(stripCount, cg.b->getInt32(1)),
        stripCountPtr, llvm::Align(4));
    cg.b->CreateAlignedStore(
        cg.b->CreateAdd(emitCount, cg.b->getInt32(1)),
        emitCountPtr, llvm::Align(4));
    cg.b->CreateBr(doneBB);
    cg.b->SetInsertPoint(doneBB);
    return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), 0);
}

/* Write this stream's captured varyings into the stage-out record at their
 * location*16 slots (the same field offsets the rasterization record uses),
 * restricted to OUTPUT symbols on `stream`.  Pass 2 later repacks these to
 * the link-time component offsets; the pass-1 record keeps the location
 * layout so one stage-out buffer serves every stream and rasterization. */
static void storeGeometryStageOutStreamVaryings(Codegen &cg,
                                                llvm::Value *record,
                                                int32_t stream)
{
    if (!cg.auxSyms) return;
    for (VarSym &v : *cg.auxSyms) {
        if (v.kind != VarSym::OUTPUT || v.location == UINT32_MAX) continue;
        if (v.stream != stream) continue;
        llvm::Type *ty = llvmType(v.type, *cg.ctx);
        const std::string vkey = mgl::air::lvalueStorageKey(v);
        llvm::Value *value = cg.lvalues.count(vkey)
            ? cg.lvalues[vkey] : llvm::UndefValue::get(ty);
        storeVaryingValueAtLocation(cg, record, v, value);
    }
}

/* EmitStreamVertex on stream > 0 (GLSL 4.60 §8.13, GL4 ordered terminal
 * state): the vertex is appended to this work item's stage-out record run at
 * a deterministic per-stream index (no GPU-atomic cursor), and the
 * per-(work-item, stream) visible byte count is accumulated into the
 * visibility buffer (slot 30) for the CPU prefix-sum and the pass-2 ordered
 * scatter.  Streams above 0 remain points-only. */
llvm::Value *emitGeometryStreamVertex(Codegen &cg, int32_t stream)
{
    if (!cg.isGeometry || !cg.geometryOutputPtr || !cg.geometryCountPtr ||
        !cg.geometryPrimitiveId || !cg.geometryXfbPtr || !cg.geometryXfbMetaPtr) {
        cg.err = 1;
        cg.errmsg = "GS AIR codegen: EmitStreamVertex requires the M3 XFB ABI";
        return nullptr;
    }
    llvm::Value *pos = cg.lvalues.count("gl_Position")
        ? cg.lvalues["gl_Position"]
        : llvm::UndefValue::get(llvm::FixedVectorType::get(
              llvm::Type::getFloatTy(*cg.ctx), 4));
    pos = coerceScalar(cg, pos, MGLIR_SCALAR_FLOAT);
    llvm::Type *v4 = llvm::FixedVectorType::get(
        llvm::Type::getFloatTy(*cg.ctx), 4);
    if (pos->getType() != v4) {
        if (pos->getType()->isVectorTy()) pos = cg.b->CreateBitCast(pos, v4);
        else pos = cg.b->CreateVectorSplat(4, pos);
    }
    llvm::Value *cullDistances = cg.lvalues.count("gl_CullDistance")
        ? cg.lvalues["gl_CullDistance"] : defaultCullDistances(cg);

    llvm::Value *emitCountPtr = cg.meshEmitCountPtr
        ? cg.meshEmitCountPtr : geometryCounterPtr(cg, 2);
    llvm::Value *emitCount = cg.b->CreateAlignedLoad(
        cg.b->getInt32Ty(), emitCountPtr, llvm::Align(4));
    llvm::Value *canEmit = cg.b->CreateICmpULT(
        emitCount, cg.b->getInt32(cg.geometryMaxVertices));
    llvm::BasicBlock *emitBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_stream_emit", cg.fn);
    llvm::BasicBlock *doneBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_stream_done", cg.fn);
    cg.b->CreateCondBr(canEmit, emitBB, doneBB);
    cg.b->SetInsertPoint(emitBB);

    llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
    llvm::Value *metaBase = cg.b->CreateBitCast(
        cg.geometryXfbMetaPtr, i32->getPointerTo(1));
    /* Stream block offset: MGLAIRGSXFBStreamMeta is 16 bytes, with
     * stride@0 capacity@4 capture_base@8 generated@12. */
    llvm::Value *blockOff = cg.b->getInt32(stream * 4u); /* 16B in u32 words */
    if (stream > 0) {
        /* Non-zero streams are currently points-only.  Count every emitted
         * point — including culled ones, which are still generated (GL 4.6
         * PRIMITIVES_GENERATED counts primitives before culling) — so the
         * indexed query stays meaningful when no XFB buffer is bound. */
        llvm::Value *generatedPtr = cg.b->CreateGEP(
            i32, metaBase, cg.b->CreateAdd(blockOff, cg.b->getInt32(3)));
        cg.b->CreateAtomicRMW(llvm::AtomicRMWInst::Add, generatedPtr,
                              cg.b->getInt32(1), llvm::MaybeAlign(),
                              llvm::AtomicOrdering::Monotonic);
    }

    /* Culled primitives contribute nothing to the capture (same policy as
     * the stream 0 batch path, GL 4.6 §13.2.4). */
    llvm::Value *culled = geometryPrimitiveCulled(cg, {cullDistances});
    llvm::BasicBlock *appendBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_stream_append", cg.fn);
    cg.b->CreateCondBr(culled, doneBB, appendBB);
    cg.b->SetInsertPoint(appendBB);
    /* GL4 ordered terminal state (mgl_air_gs_abi.h §5b): a captured
     * (stride != 0) stream emission appends its record at the deterministic
     * descending index recordCount-1-cursor inside the work item's stage-out
     * run, stamped with its stream id (MGL_AIR_PER_VERTEX_STREAM_OFFSET) so
     * the pass-2 scatter can attribute records to streams in emission order.
     * Stream 0 keeps the ascending [2, 2+vertex_count) region for the
     * rasterizing indirect draw, so this path must NOT touch counter 0.
     * The global emit guard above bounds stream-0 + stream>0 records to the
     * expanded region, so the two regions never overlap.  An uncaptured
     * stream emits no record but still counts generated primitives (above)
     * for the indexed query. */
    /* Attribute this emission to the buffers fed by this stream
     * (meta.buffer_stream; the link plan keeps one stream per buffer):
     * the record is captured when at least one fed buffer has capture on,
     * and the visible bytes accumulate per fed buffer (a stream may feed
     * several buffers via gl_NextBuffer).  buffer_stream lives in the
     * meta words right after the four 8-word stream blocks. */
    llvm::Value *captured = nullptr;
    llvm::Value *fedStride[MGL_AIR_GS_MAX_STREAMS] = {nullptr};
    llvm::Value *fedPred[MGL_AIR_GS_MAX_STREAMS] = {nullptr};
    for (uint32_t buf = 0; buf < MGL_AIR_GS_MAX_STREAMS; buf++) {
        llvm::Value *bs = cg.b->CreateAlignedLoad(
            i32, cg.b->CreateGEP(i32, metaBase,
                                 cg.b->getInt32(16u + buf)), llvm::Align(4));
        llvm::Value *match = cg.b->CreateICmpEQ(
            bs, cg.b->getInt32((uint32_t)stream));
        llvm::Value *bsStride = cg.b->CreateAlignedLoad(
            i32, cg.b->CreateGEP(i32, metaBase, cg.b->getInt32(buf * 4u)),
            llvm::Align(4));
        llvm::Value *on = cg.b->CreateAnd(
            match, cg.b->CreateICmpNE(bsStride, cg.b->getInt32(0)));
        fedStride[buf] = bsStride;
        fedPred[buf] = on;
        captured = captured ? cg.b->CreateOr(captured, on) : on;
    }
    llvm::BasicBlock *captureBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_stream_capture", cg.fn);
    llvm::BasicBlock *tailBB = llvm::BasicBlock::Create(
        *cg.ctx, "gs_stream_tail", cg.fn);
    cg.b->CreateCondBr(captured, captureBB, tailBB);
    cg.b->SetInsertPoint(captureBB);

    llvm::Value *cursorPtr = geometryCounterPtr(cg, MGL_AIR_GS_COUNT_STREAM);
    llvm::Value *cursor = cg.b->CreateAlignedLoad(
        i32, cursorPtr, llvm::Align(4));
    llvm::Value *record = cg.b->CreateSub(
        cg.b->getInt32(cg.geometryRecordCount - 1u), cursor);
    llvm::Value *pointSize = cg.lvalues.count("gl_PointSize")
        ? coerceScalar(cg, cg.lvalues["gl_PointSize"], MGLIR_SCALAR_FLOAT)
        : llvm::ConstantFP::get(llvm::Type::getFloatTy(*cg.ctx), 1.0);
    storeGeometryPosition(cg, record, pos);
    storeGeometryPointSize(cg, record, pointSize);
    storeGeometryStageOutStreamVaryings(cg, record, stream);
    {
        /* Stamp the stream id for the pass-2 scatter. */
        llvm::Value *base = geometryRecordPtr(cg, record);
        llvm::Value *stampPtr = cg.b->CreateBitCast(
            cg.b->CreateGEP(cg.b->getInt8Ty(), base,
                            cg.b->getInt64(MGL_AIR_PER_VERTEX_STREAM_OFFSET)),
            i32->getPointerTo(1));
        cg.b->CreateAlignedStore(cg.b->getInt32((uint32_t)stream), stampPtr,
                                 llvm::Align(4));
    }
    cg.b->CreateAlignedStore(cg.b->CreateAdd(cursor, cg.b->getInt32(1)),
                             cursorPtr, llvm::Align(4));

    /* vis[workItem * MGL_AIR_GS_MAX_STREAMS + b] += stride[b] for every
     * buffer fed by this stream. */
    if (cg.geometryXfbVisPtr && cg.geometryWorkItemId) {
        llvm::Value *visBase = cg.b->CreateBitCast(
            cg.geometryXfbVisPtr, i32->getPointerTo(1));
        llvm::Value *visRun = cg.b->CreateMul(
            cg.geometryWorkItemId,
            cg.b->getInt32(MGL_AIR_GS_MAX_STREAMS));
        for (uint32_t buf = 0; buf < MGL_AIR_GS_MAX_STREAMS; buf++) {
            llvm::Value *add = cg.b->CreateSelect(
                fedPred[buf], fedStride[buf], cg.b->getInt32(0));
            llvm::Value *visPtr = cg.b->CreateGEP(
                i32, visBase,
                cg.b->CreateAdd(visRun, cg.b->getInt32(buf)));
            llvm::Value *cur = cg.b->CreateAlignedLoad(i32, visPtr,
                                                       llvm::Align(4));
            cg.b->CreateAlignedStore(cg.b->CreateAdd(cur, add), visPtr,
                                     llvm::Align(4));
        }
    }
    cg.b->CreateBr(tailBB);
    cg.b->SetInsertPoint(tailBB);
    cg.b->CreateAlignedStore(
        cg.b->CreateAdd(emitCount, cg.b->getInt32(1)),
        emitCountPtr, llvm::Align(4));
    if (cg.meshEmitCountPtr && cg.geometryCountPtr && cg.meshFlagsVal) {
        llvm::Value *xfbOn = cg.b->CreateICmpNE(
            cg.b->CreateAnd(cg.meshFlagsVal,
                            cg.b->getInt32(MGL_AIR_GS_FLAG_XFB_ACTIVE)),
            cg.b->getInt32(0));
        llvm::BasicBlock *xfbCntBB =
            llvm::BasicBlock::Create(*cg.ctx, "gs_stream_xfb_cnt", cg.fn);
        cg.b->CreateCondBr(xfbOn, xfbCntBB, doneBB);
        cg.b->SetInsertPoint(xfbCntBB);
        llvm::Value *gEmitPtr = geometryCounterPtr(cg, 2);
        llvm::Value *gEmit = cg.b->CreateAlignedLoad(i32, gEmitPtr, llvm::Align(4));
        cg.b->CreateAlignedStore(cg.b->CreateAdd(gEmit, cg.b->getInt32(1)),
                                 gEmitPtr, llvm::Align(4));
        llvm::Value *strip = cg.b->CreateAlignedLoad(
            i32, geometryCounterPtr(cg, 1), llvm::Align(4));
        cg.b->CreateAlignedStore(
            cg.b->CreateAdd(strip, cg.b->getInt32(1)),
            geometryCounterPtr(cg, 1), llvm::Align(4));
    }
    cg.b->CreateBr(doneBB);
    cg.b->SetInsertPoint(doneBB);
    return llvm::ConstantInt::get(llvm::Type::getInt32Ty(*cg.ctx), 0);
}

/* ---- Uniform-block member chains ------------------------------------- */

/* Collect the member/index chain of `e` (outermost first) and the root
 * block symbol.  `rootIndex` (if any) is the trailing index that selects
 * an instance-array element rather than walking the block layout. */
const MGLIRSymbol *blockChainRoot(const MGLExpr *e,
                                         const MGLExpr *chain[16],
                                         uint32_t *chain_len,
                                         const MGLExpr **rootIndex,
                                         const MGLIRModule *mod) {
    const MGLExpr *cur = e;
    uint32_t n = 0;
    while (cur && n < 16 &&
           (cur->kind == MGL_EXPR_MEMBER || cur->kind == MGL_EXPR_INDEX)) {
        chain[n++] = cur;
        cur = cur->kind == MGL_EXPR_MEMBER ? cur->u.member.object
                                           : cur->u.index.object;
    }
    if (!cur || cur->kind != MGL_EXPR_VAR_REF) {
        return nullptr;
    }
    *rootIndex = nullptr;
    if (n > 0 && chain[n - 1]->kind == MGL_EXPR_INDEX &&
        chain[n - 1]->u.index.object &&
        chain[n - 1]->u.index.object->kind == MGL_EXPR_VAR_REF) {
        /* Only strip as a block-instance-array selector when the root
         * symbol is the block itself.  Flattened anonymous members like
         * `S s[N];` inside `uniform Block { ... }` use the INDEX as a
         * std140 array step, not a Metal buffer-slot pick. */
        const MGLIRSymbol *rootSym =
            findSymbol(mod, chain[n - 1]->u.index.object->u.var_ref.name);
        if (!rootSym || !rootSym->block_name) {
            *rootIndex = chain[n - 1];
            n--;
        }
    }
    *chain_len = n;
    const MGLIRSymbol *ov = findSymbol(mod, cur->u.var_ref.name);
    if (!ov || ov->is_function || !(ov->qualifiers & MGL_AST_Q_UNIFORM)) {
        return nullptr;
    }
    return ov;
}

/* Type-level walk of a uniform-block member chain; returns the leaf type
 * or nullptr when the expression is not a resolvable block access. */
const MGLIRType *blockMemberLeafType(const MGLExpr *e,
                                            const MGLIRModule *mod) {
    const MGLExpr *chain[16];
    uint32_t chain_len = 0;
    const MGLExpr *rootIndex = nullptr;
    const MGLIRSymbol *ov = blockChainRoot(e, chain, &chain_len, &rootIndex,
                                           mod);
    if (!ov) {
        return nullptr;
    }
    const MGLIRType *ct = ov->type;
    if (ct && ct->kind == MGLIR_TYPE_ARRAY && !ov->block_name) {
        /* Block-instance arrays are selected via the stripped rootIndex;
         * peel so the walk starts at the block struct.  Flattened members
         * keep their array wrapper so `s[i].f` type-checks. */
        ct = ct->elem_type;
    }
    /* Only descend into a uniform block (struct / array-of-struct).  Plain
     * uniform arrays and vectors are not blocks and must fall through to the
     * normal swizzle path in exprType().  Without this guard a plain
     * `uniform vec4 arr[N]; arr[i].xyz` would resolve to the element type
     * (vec4) instead of letting exprType swizzle it to vec3. */
    {
        const MGLIRType *gate = ct;
        while (gate && gate->kind == MGLIR_TYPE_ARRAY)
            gate = gate->elem_type;
        if (!gate || gate->kind != MGLIR_TYPE_STRUCT) {
            return nullptr;
        }
    }
    /* chain_len already excludes the (possibly stripped) rootIndex node, so
     * walk every remaining member/index step from the block root.  The
     * start offset must stay 0 — the stripped INDEX is not part of the
     * traversable member path. */
    uint32_t start = 0u;
    for (uint32_t ci = start; ci < chain_len && ct; ci++) {
        const MGLExpr *node = chain[chain_len - 1 - ci]; /* innermost first */
        if (node->kind == MGL_EXPR_MEMBER) {
            if (ct->kind != MGLIR_TYPE_STRUCT) {
                return nullptr; /* swizzle: not a block-layout step */
            }
            const MGLIRType *mt = nullptr;
            for (uint32_t m = 0; m < ct->member_count; m++) {
                if (!strcmp(ct->member_names[m], node->u.member.field)) {
                    mt = ct->members[m];
                    break;
                }
            }
            ct = mt;
        } else {
            if (ct->kind != MGLIR_TYPE_ARRAY || !ct->elem_type) {
                return nullptr;
            }
            ct = ct->elem_type;
        }
    }
    return ct;
}

} /* namespace mgl::air */
