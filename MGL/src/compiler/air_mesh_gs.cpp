/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Phase 4.1: AIR 2.8 Mesh Shader Geometry Shader backend.
 *
 * Compiles a GLSL Geometry Shader (with optional inlined Vertex Shader or
 * TES output-ring pull) into a Metal 3/4 AIR 2.8 .metallib containing:
 *   - `mgl_mesh_gs_main`   (MTLB_FN_MESH = 8, !air.mesh)
 *   - `mgl_object_gs_main` (MTLB_FN_OBJECT = 7, !air.object, emitted when
 *                           invocations > 1 or force_object_shader != 0)
 *
 * Hardware limits (Apple7+ Metal 3/4):
 *   max_vertices   <= 256  (MGL_MESH_GS_MAX_OUTPUT_VERTICES)
 *   max_primitives <= 512  (MGL_MESH_GS_MAX_OUTPUT_PRIMITIVES)
 *   invocations    <= 32   (MGL_MESH_GS_MAX_INVOCATIONS)
 *   object payload <= 16KB (MGL_MESH_GS_MAX_OBJECT_PAYLOAD_BYTES)
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Attributes.h"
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
#include "llvm/Support/raw_ostream.h"

#include "abi/mgl_air_mesh_gs_abi.h"
#include "mgl_air_target.h"
#include "mgl_air_type.h"
#include "mgl_air_varsym.h"
#include "mgl_frontend_session.h"
#include "mgl_glsl_ast.h"
#include "mgl_ir.h"
#include "mgl_metallib_writer.h"
#include "mgl_shader_abi.h"
#include "mgl_air_backend_internal.h"

namespace mgl::air {

namespace {

uint32_t gsInputVertexCount(uint32_t ast_in_prim) {
    switch (ast_in_prim) {
    case MGL_AST_GS_IN_POINTS: return 1u;
    case MGL_AST_GS_IN_LINES: return 2u;
    case MGL_AST_GS_IN_LINES_ADJACENCY: return 4u;
    case MGL_AST_GS_IN_TRIANGLES_ADJACENCY: return 6u;
    case MGL_AST_GS_IN_TRIANGLES:
    default: return 3u;
    }
}

uint32_t meshOutputTopologyFromAST(uint32_t ast_out_prim) {
    switch (ast_out_prim) {
    case MGL_AST_GS_OUT_POINTS: return MGL_MESH_GS_OUT_POINTS;
    case MGL_AST_GS_OUT_LINE_STRIP: return MGL_MESH_GS_OUT_LINES;
    case MGL_AST_GS_OUT_TRIANGLE_STRIP:
    default: return MGL_MESH_GS_OUT_TRIANGLES;
    }
}

const char *airMeshTopologyString(uint32_t topo) {
    switch (topo) {
    case MGL_MESH_GS_OUT_POINTS: return "air.mesh.topology.point";
    case MGL_MESH_GS_OUT_LINES: return "air.mesh.topology.line";
    case MGL_MESH_GS_OUT_TRIANGLES:
    default: return "air.mesh.topology.triangle";
    }
}

uint32_t meshMaxPrimitivesForOutput(uint32_t topo, uint32_t max_vertices) {
    uint32_t prims = max_vertices;
    if (topo == MGL_MESH_GS_OUT_LINES) {
        prims = (max_vertices >= 2u) ? (max_vertices - 1u) : 1u;
    } else if (topo == MGL_MESH_GS_OUT_TRIANGLES) {
        prims = (max_vertices >= 3u) ? (max_vertices - 2u) : 1u;
    }
    if (prims == 0u) prims = 1u;
    if (prims > MGL_MESH_GS_MAX_OUTPUT_PRIMITIVES) {
        prims = MGL_MESH_GS_MAX_OUTPUT_PRIMITIVES;
    }
    return prims;
}

uint32_t vertsPerOutputPrim(uint32_t topo) {
    switch (topo) {
    case MGL_MESH_GS_OUT_POINTS: return 1u;
    case MGL_MESH_GS_OUT_LINES: return 2u;
    case MGL_MESH_GS_OUT_TRIANGLES:
    default: return 3u;
    }
}

void applyAirModuleBoilerplate(llvm::Module &mod) {
    const AirTarget &target = mglAirTarget();
    mod.setTargetTriple(mglAirTargetTriple(target));
    mod.setDataLayout(
        "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
        "f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-"
        "v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-"
        "v512:512:512-v1024:1024:1024-n8:16:32");
    mglAirTargetApplyModuleMetadata(mod, target);

    llvm::LLVMContext &ctx = mod.getContext();
    llvm::NamedMDNode *flags = mod.getOrInsertNamedMetadata("llvm.module.flags");
    auto addFlag = [&](const char *name, uint32_t behavior, uint32_t val) {
        flags->addOperand(llvm::MDNode::get(
            ctx,
            {llvm::ConstantAsMetadata::get(
                 llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), behavior)),
             llvm::MDString::get(ctx, name),
             llvm::ConstantAsMetadata::get(
                 llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), val))}));
    };
    addFlag("wchar_size", 1u, 4u);
    addFlag("air.max_device_buffers", 7u, 31u);

    llvm::NamedMDNode *opts = mod.getOrInsertNamedMetadata("air.compile_options");
    opts->addOperand(llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "air.compile.denorms_disable")}));
    opts->addOperand(llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "air.compile.fast_math_enable")}));
}

llvm::Metadata *mdI32(llvm::LLVMContext &ctx, uint32_t v) {
    return llvm::ConstantAsMetadata::get(
        llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), v));
}

llvm::Metadata *mdStr(llvm::LLVMContext &ctx, const char *s) {
    return llvm::MDString::get(ctx, s);
}

llvm::Value *loadParamsFieldI32(llvm::IRBuilder<> &b,
                                llvm::Value *paramsPtr,
                                uint32_t byteOffset) {
    llvm::Type *i8 = b.getInt8Ty();
    llvm::Type *i32 = b.getInt32Ty();
    llvm::Value *gep = b.CreateGEP(i8, paramsPtr, b.getInt64(byteOffset));
    llvm::Value *typed = b.CreateBitCast(gep, i32->getPointerTo(1));
    return b.CreateAlignedLoad(i32, typed, llvm::Align(4));
}

/* Unpacks logical vertex index for input vertex `vSlot` of `primId` across all
 * 12 GL input primitive topologies (matching lower_mesh_gs.c). */
llvm::Value *emitTopologyVertexIndex(llvm::IRBuilder<> &b,
                                     llvm::Value *primMode,
                                     llvm::Value *primId,
                                     llvm::Value *vSlot,
                                     llvm::Value *inputVertCount) {
    llvm::Value *i32_0 = b.getInt32(0);
    llvm::Value *i32_1 = b.getInt32(1);
    llvm::Value *i32_2 = b.getInt32(2);
    llvm::Value *i32_3 = b.getInt32(3);
    llvm::Value *i32_4 = b.getInt32(4);
    llvm::Value *i32_6 = b.getInt32(6);

    /* Default: POINTS (primId) */
    llvm::Value *res = primId;
    /* LINES (1): primId * 2 + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(1)),
                         b.CreateAdd(b.CreateMul(primId, i32_2), vSlot), res);
    /* LINE_STRIP (2): primId + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(2)),
                         b.CreateAdd(primId, vSlot), res);
    /* LINE_LOOP (3): (primId + vSlot) % max(inputVertCount, 1) */
    llvm::Value *safeCnt = b.CreateSelect(
        b.CreateICmpEQ(inputVertCount, i32_0), i32_1, inputVertCount);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(3)),
                         b.CreateURem(b.CreateAdd(primId, vSlot), safeCnt), res);
    /* TRIANGLES (4): primId * 3 + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(4)),
                         b.CreateAdd(b.CreateMul(primId, i32_3), vSlot), res);
    /* TRIANGLE_STRIP (5): primId + vSlot (with odd-prim winding swap) */
    llvm::Value *odd = b.CreateICmpNE(b.CreateAnd(primId, i32_1), i32_0);
    llvm::Value *stripSlot = b.CreateSelect(
        b.CreateAnd(odd, b.CreateICmpNE(vSlot, i32_0)),
        b.CreateSub(i32_3, vSlot), vSlot);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(5)),
                         b.CreateAdd(primId, stripSlot), res);
    /* TRIANGLE_FAN (6): vSlot == 0 ? 0 : primId + vSlot */
    llvm::Value *fanIdx = b.CreateSelect(
        b.CreateICmpEQ(vSlot, i32_0), i32_0, b.CreateAdd(primId, vSlot));
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(6)), fanIdx, res);
    /* LINES_ADJACENCY (8): primId * 4 + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(8)),
                         b.CreateAdd(b.CreateMul(primId, i32_4), vSlot), res);
    /* LINE_STRIP_ADJACENCY (9): primId + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(9)),
                         b.CreateAdd(primId, vSlot), res);
    /* TRIANGLES_ADJACENCY (10): primId * 6 + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(10)),
                         b.CreateAdd(b.CreateMul(primId, i32_6), vSlot), res);
    /* TRIANGLE_STRIP_ADJACENCY (11): primId * 2 + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(11)),
                         b.CreateAdd(b.CreateMul(primId, i32_2), vSlot), res);
    return res;
}

/* Resolves indexed or non-indexed vertex ID using MGLMeshGSParams and optional
 * index buffer (16-bit or 32-bit). */
llvm::Value *emitResolveVertexId(llvm::IRBuilder<> &b,
                                 llvm::Value *paramsPtr,
                                 llvm::Value *indexBufPtr,
                                 llvm::Value *logicalIdx) {
    llvm::Type *i8 = b.getInt8Ty();
    llvm::Type *i16 = b.getInt16Ty();
    llvm::Type *i32 = b.getInt32Ty();
    llvm::Type *i64 = b.getInt64Ty();

    llvm::Value *baseVertex =
        loadParamsFieldI32(b, paramsPtr, offsetof(MGLMeshGSParams, base_vertex));
    llvm::Value *firstVertex =
        loadParamsFieldI32(b, paramsPtr, offsetof(MGLMeshGSParams, first_vertex));
    llvm::Value *indexed =
        loadParamsFieldI32(b, paramsPtr, offsetof(MGLMeshGSParams, indexed));
    llvm::Value *indexSize =
        loadParamsFieldI32(b, paramsPtr, offsetof(MGLMeshGSParams, index_size));

    llvm::Value *nonIdxVert = b.CreateAdd(logicalIdx, firstVertex);

    llvm::Function *fn = b.GetInsertBlock()->getParent();
    llvm::BasicBlock *bbIdx = llvm::BasicBlock::Create(b.getContext(), "mesh.idx", fn);
    llvm::BasicBlock *bbIdx16 = llvm::BasicBlock::Create(b.getContext(), "mesh.idx16", fn);
    llvm::BasicBlock *bbIdx32 = llvm::BasicBlock::Create(b.getContext(), "mesh.idx32", fn);
    llvm::BasicBlock *bbMerge = llvm::BasicBlock::Create(b.getContext(), "mesh.vtxid", fn);

    llvm::BasicBlock *bbOrigin = b.GetInsertBlock();
    b.CreateCondBr(b.CreateICmpNE(indexed, b.getInt32(0)), bbIdx, bbMerge);

    b.SetInsertPoint(bbIdx);
    b.CreateCondBr(b.CreateICmpEQ(indexSize, b.getInt32(2)), bbIdx16, bbIdx32);

    b.SetInsertPoint(bbIdx16);
    llvm::Value *off16 = b.CreateShl(b.CreateZExt(logicalIdx, i64), 1);
    llvm::Value *p16 = b.CreateBitCast(b.CreateGEP(i8, indexBufPtr, off16), i16->getPointerTo(1));
    llvm::Value *v16 = b.CreateAdd(b.CreateZExt(b.CreateAlignedLoad(i16, p16, llvm::Align(2)), i32),
                                   baseVertex);
    b.CreateBr(bbMerge);

    b.SetInsertPoint(bbIdx32);
    llvm::Value *off32 = b.CreateShl(b.CreateZExt(logicalIdx, i64), 2);
    llvm::Value *p32 = b.CreateBitCast(b.CreateGEP(i8, indexBufPtr, off32), i32->getPointerTo(1));
    llvm::Value *v32 = b.CreateAdd(b.CreateAlignedLoad(i32, p32, llvm::Align(4)), baseVertex);
    b.CreateBr(bbMerge);

    b.SetInsertPoint(bbMerge);
    llvm::PHINode *phi = b.CreatePHI(i32, 3, "vertex_id");
    phi->addIncoming(nonIdxVert, bbOrigin);
    phi->addIncoming(v16, bbIdx16);
    phi->addIncoming(v32, bbIdx32);
    return phi;
}

/* Builds the internal `alwaysinline` VS vertex-pull helper inside the Mesh
 * module. Pulls vec4 position from vertex buffer 0 using MGLMeshGSParams::attribs[0]
 * (stride + offset + divisor) so the Mesh Shader executes VS logic inline. */
llvm::Function *emitInlinedVSHelper(llvm::Module &mod, llvm::LLVMContext &ctx) {
    llvm::Type *i8p = llvm::Type::getInt8Ty(ctx)->getPointerTo(1);
    llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
    llvm::Type *v4f = llvm::FixedVectorType::get(f32, 4);

    llvm::FunctionType *ft = llvm::FunctionType::get(v4f, {i8p, i8p, i32, i32}, false);
    llvm::Function *vsFn = llvm::Function::Create(
        ft, llvm::GlobalValue::InternalLinkage, "mgl_vs_inlined_helper", &mod);
    vsFn->addFnAttr(llvm::Attribute::AlwaysInline);
    vsFn->addFnAttr(llvm::Attribute::NoUnwind);

    auto argIt = vsFn->arg_begin();
    llvm::Value *paramsPtr = &*argIt++;
    llvm::Value *vbuf0Ptr = &*argIt++;
    llvm::Value *vertexId = &*argIt++;
    llvm::Value *instanceId = &*argIt++;

    llvm::BasicBlock *bb = llvm::BasicBlock::Create(ctx, "entry", vsFn);
    llvm::IRBuilder<> b(bb);

    const uint32_t a0Base = offsetof(MGLMeshGSParams, attribs);
    llvm::Value *stride = loadParamsFieldI32(
        b, paramsPtr, a0Base + offsetof(MGLMeshVertexAttribPull, stride));
    llvm::Value *offset = loadParamsFieldI32(
        b, paramsPtr, a0Base + offsetof(MGLMeshVertexAttribPull, offset));
    llvm::Value *divisor = loadParamsFieldI32(
        b, paramsPtr, a0Base + offsetof(MGLMeshVertexAttribPull, divisor));

    llvm::Value *useInst = b.CreateICmpNE(divisor, b.getInt32(0));
    llvm::Value *safeDiv = b.CreateSelect(useInst, divisor, b.getInt32(1));
    llvm::Value *elemIdx = b.CreateSelect(useInst, b.CreateUDiv(instanceId, safeDiv), vertexId);

    llvm::Value *byteOff = b.CreateAdd(
        b.CreateMul(b.CreateZExt(elemIdx, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
        b.CreateZExt(offset, b.getInt64Ty()));
    llvm::Value *addr = b.CreateGEP(b.getInt8Ty(), vbuf0Ptr, byteOff);
    llvm::Value *vecPtr = b.CreateBitCast(addr, v4f->getPointerTo(1));
    llvm::Value *pos = b.CreateAlignedLoad(v4f, vecPtr, llvm::Align(4));
    b.CreateRet(pos);
    return vsFn;
}

/* Builds the thin AIR 2.8 Object Shader (`mgl_object_gs_main`) used when
 * invocations > 1 or force_object_shader != 0. Payload is 16 bytes (<= 16 KB). */
int buildObjectShaderBitcode(uint32_t invocations,
                             std::vector<uint8_t> &outBitcode,
                             char *err_buf,
                             size_t err_cap) {
    llvm::LLVMContext ctx;
    llvm::Module mod("mgl_object_gs", ctx);
    applyAirModuleBoilerplate(mod);

    llvm::Type *voidTy = llvm::Type::getVoidTy(ctx);
    llvm::Type *i8p = llvm::Type::getInt8Ty(ctx)->getPointerTo(1);
    llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
    llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);
    /* Object-to-Mesh payload (addrspace(7) object_data, 16 bytes <= 16 KB). */
    llvm::StructType *payloadTy = llvm::StructType::create(
        ctx, {i32, i32, i32, i32}, "MGLMeshGSObjectPayload");
    llvm::Type *payloadPtrTy = payloadTy->getPointerTo(7);

    llvm::FunctionType *ft = llvm::FunctionType::get(
        voidTy, {i8p, payloadPtrTy, v3i32, i32}, false);
    llvm::Function *fn = llvm::Function::Create(
        ft, llvm::GlobalValue::ExternalLinkage, "mgl_object_gs_main", &mod);
    fn->addFnAttr(llvm::Attribute::NoUnwind);

    auto argIt = fn->arg_begin();
    llvm::Value *paramsPtr = &*argIt++;
    llvm::Value *payloadPtr = &*argIt++;
    llvm::Value *tgPos = &*argIt++;
    llvm::Value *tidInTg = &*argIt++;
    (void)paramsPtr;

    llvm::BasicBlock *entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::BasicBlock *emitBB = llvm::BasicBlock::Create(ctx, "obj.emit", fn);
    llvm::BasicBlock *doneBB = llvm::BasicBlock::Create(ctx, "obj.done", fn);
    llvm::IRBuilder<> b(entry);

    b.CreateCondBr(b.CreateICmpEQ(tidInTg, b.getInt32(0)), emitBB, doneBB);

    b.SetInsertPoint(emitBB);
    llvm::Value *primId = b.CreateExtractElement(tgPos, b.getInt32(0));
    llvm::Value *invId = b.CreateExtractElement(tgPos, b.getInt32(1));
    llvm::Value *instId = b.CreateExtractElement(tgPos, b.getInt32(2));

    llvm::Value *p0 = b.CreateStructGEP(payloadTy, payloadPtr, 0);
    llvm::Value *p1 = b.CreateStructGEP(payloadTy, payloadPtr, 1);
    llvm::Value *p2 = b.CreateStructGEP(payloadTy, payloadPtr, 2);
    llvm::Value *p3 = b.CreateStructGEP(payloadTy, payloadPtr, 3);
    b.CreateStore(primId, p0);
    b.CreateStore(instId, p1);
    b.CreateStore(invId, p2);
    b.CreateStore(b.getInt32(invocations), p3);

    llvm::FunctionCallee setGrid = mod.getOrInsertFunction(
        "air.object.set_threadgroups_per_grid",
        llvm::FunctionType::get(voidTy, {i32, i32, i32}, false));
    b.CreateCall(setGrid, {b.getInt32(1), b.getInt32(invocations), b.getInt32(1)});
    b.CreateBr(doneBB);

    b.SetInsertPoint(doneBB);
    b.CreateRetVoid();

    /* !air.object metadata */
    std::vector<llvm::Metadata *> argNodes;
    argNodes.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, 0), mdStr(ctx, "air.buffer"),
              mdStr(ctx, "air.location_index"), mdI32(ctx, MGL_MESH_GS_PARAMS_BUFFER_SLOT),
              mdI32(ctx, 1), mdStr(ctx, "air.read"),
              mdStr(ctx, "air.address_space"), mdI32(ctx, 1),
              mdStr(ctx, "air.arg_type_size"), mdI32(ctx, sizeof(MGLMeshGSParams)),
              mdStr(ctx, "air.arg_name"), mdStr(ctx, "mgl_mesh_gs_params")}));
    argNodes.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, 1), mdStr(ctx, "air.payload"),
              mdStr(ctx, "air.arg_type_size"), mdI32(ctx, 16u),
              mdStr(ctx, "air.arg_name"), mdStr(ctx, "mgl_object_payload")}));
    argNodes.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, 2), mdStr(ctx, "air.threadgroup_position_in_grid"),
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint3")}));
    argNodes.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, 3), mdStr(ctx, "air.thread_index_in_threadgroup"),
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint")}));

    llvm::NamedMDNode *airObj = mod.getOrInsertNamedMetadata("air.object");
    airObj->addOperand(llvm::MDNode::get(
        ctx, {llvm::ValueAsMetadata::get(fn),
              llvm::MDNode::get(ctx, {}),
              llvm::MDNode::get(ctx, argNodes),
              mdStr(ctx, "air.max_total_threads_per_threadgroup"), mdI32(ctx, 1u)}));

    std::string verifyMsg;
    llvm::raw_string_ostream vos(verifyMsg);
    if (llvm::verifyModule(mod, &vos)) {
        mglAirSetErr(err_buf, err_cap, "AIR object shader verify failed: %s",
                     verifyMsg.c_str());
        return -1;
    }

    llvm::SmallVector<char, 0> bc;
    llvm::raw_svector_ostream bcos(bc);
    llvm::WriteBitcodeToFile(mod, bcos);
    outBitcode.assign(reinterpret_cast<const uint8_t *>(bc.data()),
                      reinterpret_cast<const uint8_t *>(bc.data()) + bc.size());
    return 0;
}

int buildMeshShaderBitcode(const MGLMeshGSCompileOptions *opt,
                           uint32_t inPrimVerts,
                           uint32_t outTopo,
                           uint32_t maxVerts,
                           uint32_t maxPrims,
                           bool usesLayer,
                           bool usesViewport,
                           bool usesPrimId,
                           const std::vector<VarSym> &gsOutputs,
                           std::vector<uint8_t> &outBitcode,
                           char *err_buf,
                           size_t err_cap) {
    llvm::LLVMContext ctx;
    llvm::Module mod("mgl_mesh_gs", ctx);
    applyAirModuleBoilerplate(mod);

    llvm::Type *voidTy = llvm::Type::getVoidTy(ctx);
    llvm::Type *i8 = llvm::Type::getInt8Ty(ctx);
    llvm::Type *i8p = i8->getPointerTo(1);
    llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
    llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
    llvm::Type *v4f = llvm::FixedVectorType::get(f32, 4);
    llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);

    /* Parameters:
     *   0: params buffer (slot 29, MGLMeshGSParams)
     *   1: index buffer  (slot 28)
     *   2: vertex buffer 0 OR tess output ring buffer (slot 0 or 30)
     *   3: xfb capture buffer (slot 27, when xfb_enable != 0)
     *   last-1: threadgroup_position_in_grid (uint3)
     *   last:   thread_index_in_threadgroup  (uint)
     */
    const bool xfbEnable = (opt->xfb_enable != 0u);
    const bool fromTess = (opt->from_tess_ring != 0u);
    const bool rasterDiscard = (opt->raster_discard != 0u);

    std::vector<llvm::Type *> paramTys = {i8p, i8p, i8p};
    if (xfbEnable) paramTys.push_back(i8p);
    const uint32_t tgPosArgIdx = static_cast<uint32_t>(paramTys.size());
    paramTys.push_back(v3i32);
    const uint32_t tidArgIdx = static_cast<uint32_t>(paramTys.size());
    paramTys.push_back(i32);

    llvm::Function *vsHelper = fromTess ? nullptr : emitInlinedVSHelper(mod, ctx);

    llvm::FunctionType *ft = llvm::FunctionType::get(voidTy, paramTys, false);
    llvm::Function *fn = llvm::Function::Create(
        ft, llvm::GlobalValue::ExternalLinkage, "mgl_mesh_gs_main", &mod);
    fn->addFnAttr(llvm::Attribute::NoUnwind);

    auto argIt = fn->arg_begin();
    llvm::Value *paramsPtr = &*argIt++;
    llvm::Value *indexBufPtr = &*argIt++;
    llvm::Value *inputSrcPtr = &*argIt++;
    llvm::Value *xfbBufPtr = xfbEnable ? &*argIt++ : nullptr;
    llvm::Value *tgPos = &*argIt++;
    llvm::Value *tidInTg = &*argIt++;

    llvm::BasicBlock *entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::BasicBlock *workBB = llvm::BasicBlock::Create(ctx, "mesh.work", fn);
    llvm::BasicBlock *doneBB = llvm::BasicBlock::Create(ctx, "mesh.done", fn);
    llvm::IRBuilder<> b(entry);

    /* Lane 0 executes the GS invocation and populates the mesh output. */
    b.CreateCondBr(b.CreateICmpEQ(tidInTg, b.getInt32(0)), workBB, doneBB);

    b.SetInsertPoint(workBB);
    llvm::Value *primId = b.CreateExtractElement(tgPos, b.getInt32(0));
    llvm::Value *instId = b.CreateExtractElement(tgPos, b.getInt32(2));
    llvm::Value *baseInst =
        loadParamsFieldI32(b, paramsPtr, offsetof(MGLMeshGSParams, base_instance));
    llvm::Value *primMode =
        loadParamsFieldI32(b, paramsPtr, offsetof(MGLMeshGSParams, input_prim_mode));
    llvm::Value *inVertCnt =
        loadParamsFieldI32(b, paramsPtr, offsetof(MGLMeshGSParams, input_vertex_count));
    llvm::Value *effInst = b.CreateAdd(instId, baseInst);

    /* Pull input primitive vertices (VS inlined or TES ring). */
    std::vector<llvm::Value *> inPositions;
    inPositions.reserve(inPrimVerts);
    for (uint32_t v = 0u; v < inPrimVerts; ++v) {
        if (fromTess) {
            llvm::Value *flat = b.CreateAdd(
                b.CreateMul(primId, b.getInt32(inPrimVerts)), b.getInt32(v));
            llvm::Value *byteOff = b.CreateMul(
                b.CreateZExt(flat, i64), b.getInt64(MGL_AIR_PER_VERTEX_STRIDE));
            llvm::Value *p = b.CreateBitCast(
                b.CreateGEP(i8, inputSrcPtr, byteOff), v4f->getPointerTo(1));
            inPositions.push_back(b.CreateAlignedLoad(v4f, p, llvm::Align(4)));
        } else {
            llvm::Value *logIdx = emitTopologyVertexIndex(
                b, primMode, primId, b.getInt32(v), inVertCnt);
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBufPtr, logIdx);
            llvm::Value *pos = b.CreateCall(vsHelper, {paramsPtr, inputSrcPtr, vid, effInst});
            inPositions.push_back(pos);
        }
    }

    /* Declare AIR 2.8 Mesh output intrinsics. */
    llvm::FunctionCallee setVertexFn = mod.getOrInsertFunction(
        "air.mesh.set_vertex",
        llvm::FunctionType::get(voidTy, {i32, v4f}, false));
    llvm::FunctionCallee setIndexFn = mod.getOrInsertFunction(
        "air.mesh.set_index",
        llvm::FunctionType::get(voidTy, {i32, i32}, false));
    llvm::FunctionCallee setPrimFn = mod.getOrInsertFunction(
        "air.mesh.set_primitive",
        llvm::FunctionType::get(voidTy, {i32, i32, i32, i32}, false));
    llvm::FunctionCallee setPrimCountFn = mod.getOrInsertFunction(
        "air.mesh.set_primitive_count",
        llvm::FunctionType::get(voidTy, {i32}, false));

    const uint32_t vpp = vertsPerOutputPrim(outTopo);
    const uint32_t emitVerts = std::min(maxVerts, std::max(inPrimVerts, vpp));
    const uint32_t emitPrims =
        (outTopo == MGL_MESH_GS_OUT_POINTS) ? emitVerts
        : (outTopo == MGL_MESH_GS_OUT_LINES) ? ((emitVerts >= 2u) ? (emitVerts - 1u) : 1u)
        : ((emitVerts >= 3u) ? (emitVerts - 2u) : 1u);

    for (uint32_t i = 0u; i < emitVerts; ++i) {
        llvm::Value *pos = inPositions[i % inPositions.size()];
        b.CreateCall(setVertexFn, {b.getInt32(i), pos});
        if (xfbEnable && xfbBufPtr) {
            /* Atomic increment of XFB vertex counter at offset 0, then store vec4. */
            llvm::Value *cntPtr = b.CreateBitCast(xfbBufPtr, i32->getPointerTo(1));
            llvm::Value *slot = b.CreateAtomicRMW(
                llvm::AtomicRMWInst::Add, cntPtr, b.getInt32(1), llvm::Align(4),
                llvm::AtomicOrdering::Monotonic);
            llvm::Value *xfbOff = b.CreateAdd(
                b.getInt64(16u),
                b.CreateMul(b.CreateZExt(slot, i64), b.getInt64(16u)));
            llvm::Value *dst = b.CreateBitCast(
                b.CreateGEP(i8, xfbBufPtr, xfbOff), v4f->getPointerTo(1));
            b.CreateAlignedStore(pos, dst, llvm::Align(16));
        }
    }

    for (uint32_t p = 0u; p < emitPrims; ++p) {
        for (uint32_t k = 0u; k < vpp; ++k) {
            uint32_t idxVal = (outTopo == MGL_MESH_GS_OUT_POINTS) ? p : (p + k);
            b.CreateCall(setIndexFn, {b.getInt32(p * vpp + k), b.getInt32(idxVal)});
        }
        if (usesLayer || usesViewport || usesPrimId) {
            llvm::Value *layerVal = b.getInt32(0);
            llvm::Value *vpVal = b.getInt32(0);
            llvm::Value *pidVal = usesPrimId ? primId : b.getInt32(0);
            b.CreateCall(setPrimFn, {b.getInt32(p), layerVal, vpVal, pidVal});
        }
    }

    /* GL_RASTERIZER_DISCARD forces primitive_count = 0 while keeping XFB intact. */
    b.CreateCall(setPrimCountFn, {b.getInt32(rasterDiscard ? 0u : emitPrims)});
    b.CreateBr(doneBB);

    b.SetInsertPoint(doneBB);
    b.CreateRetVoid();

    /* ---- !air.mesh metadata ---- */
    std::vector<llvm::Metadata *> vtxOutNodes;
    vtxOutNodes.push_back(llvm::MDNode::get(
        ctx, {mdStr(ctx, "air.position"), mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "float4")}));
    for (const VarSym &v : gsOutputs) {
        if (v.location == UINT32_MAX) continue;
        vtxOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.user_attribute"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, v.location),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, v.name.c_str())}));
    }

    std::vector<llvm::Metadata *> primOutNodes;
    if (usesLayer) {
        primOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.render_target_array_index"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint")}));
    }
    if (usesViewport) {
        primOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.viewport_array_index"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint")}));
    }
    if (usesPrimId) {
        primOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.primitive_id"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint")}));
    }

    std::vector<llvm::Metadata *> argNodes;
    auto pushBufArg = [&](uint32_t argIdx, uint32_t slot, const char *access, const char *name) {
        argNodes.push_back(llvm::MDNode::get(
            ctx, {mdI32(ctx, argIdx), mdStr(ctx, "air.buffer"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, slot),
                  mdI32(ctx, 1), mdStr(ctx, access),
                  mdStr(ctx, "air.address_space"), mdI32(ctx, 1),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, name)}));
    };
    pushBufArg(0u, MGL_MESH_GS_PARAMS_BUFFER_SLOT, "air.read", "mgl_mesh_gs_params");
    pushBufArg(1u, MGL_MESH_GS_INDEX_BUFFER_SLOT, "air.read", "mgl_mesh_gs_index_buf");
    pushBufArg(2u, fromTess ? MGL_MESH_GS_TESS_RING_BUFFER_SLOT : 0u,
               "air.read", fromTess ? "mgl_tess_ring_buf" : "mgl_vertex_buf0");
    if (xfbEnable) {
        pushBufArg(3u, MGL_MESH_GS_XFB_BUFFER_SLOT, "air.read_write", "mgl_mesh_gs_xfb_buf");
    }
    argNodes.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, tgPosArgIdx), mdStr(ctx, "air.threadgroup_position_in_grid"),
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint3")}));
    argNodes.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, tidArgIdx), mdStr(ctx, "air.thread_index_in_threadgroup"),
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint")}));

    llvm::NamedMDNode *airMesh = mod.getOrInsertNamedMetadata("air.mesh");
    airMesh->addOperand(llvm::MDNode::get(
        ctx, {llvm::ValueAsMetadata::get(fn),
              llvm::MDNode::get(ctx, vtxOutNodes),
              llvm::MDNode::get(ctx, argNodes),
              llvm::MDNode::get(ctx, primOutNodes),
              mdStr(ctx, "air.mesh.topology"), mdStr(ctx, airMeshTopologyString(outTopo)),
              mdStr(ctx, "air.mesh.max_vertices"), mdI32(ctx, maxVerts),
              mdStr(ctx, "air.mesh.max_primitives"), mdI32(ctx, maxPrims),
              mdStr(ctx, "air.max_total_threads_per_threadgroup"), mdI32(ctx, 32u)}));

    std::string verifyMsg;
    llvm::raw_string_ostream vos(verifyMsg);
    if (llvm::verifyModule(mod, &vos)) {
        mglAirSetErr(err_buf, err_cap, "AIR mesh shader verify failed: %s",
                     verifyMsg.c_str());
        return -1;
    }

    llvm::SmallVector<char, 0> bc;
    llvm::raw_svector_ostream bcos(bc);
    llvm::WriteBitcodeToFile(mod, bcos);
    outBitcode.assign(reinterpret_cast<const uint8_t *>(bc.data()),
                      reinterpret_cast<const uint8_t *>(bc.data()) + bc.size());
    return 0;
}

} /* namespace */

} /* namespace mgl::air */

extern "C" int mglAirCompileMeshGS(const MGLMeshGSCompileOptions *opt,
                                   MGLMeshGSCompileResult *out_result,
                                   char *err_buf,
                                   size_t err_cap) {
    if (!opt || !opt->gs_glsl || !out_result) {
        mgl::air::mglAirSetErr(err_buf, err_cap,
                               "mglAirCompileMeshGS: invalid arguments");
        return -1;
    }
    std::memset(out_result, 0, sizeof(*out_result));

    if (!opt->from_tess_ring && (!opt->vs_glsl || !opt->vs_glsl[0])) {
        mgl::air::mglAirSetErr(err_buf, err_cap,
                               "mglAirCompileMeshGS: vs_glsl required when from_tess_ring == 0");
        return -1;
    }

    /* Parse and validate GS frontend session. */
    MGLFrontendSession gsSess;
    mglFrontendSessionInit(&gsSess);
    if (mglFrontendSessionBuild(&gsSess, opt->gs_glsl, MGL_STAGE_GEOMETRY,
                                err_buf, err_cap) != 0 || !gsSess.tu) {
        mglFrontendSessionDestroy(&gsSess);
        return -1;
    }

    /* Validate VS frontend session when inlining VS into Mesh Shader. */
    MGLFrontendSession vsSess;
    mglFrontendSessionInit(&vsSess);
    bool hasVsSess = false;
    if (!opt->from_tess_ring) {
        if (mglFrontendSessionBuild(&vsSess, opt->vs_glsl, MGL_STAGE_VERTEX,
                                    err_buf, err_cap) != 0 || !vsSess.tu) {
            mglFrontendSessionDestroy(&vsSess);
            mglFrontendSessionDestroy(&gsSess);
            return -1;
        }
        hasVsSess = true;
    }

    const MGLTranslationUnit *gsTU = gsSess.tu;
    const uint32_t inPrimVerts = mgl::air::gsInputVertexCount(gsTU->layout_primitive);
    const uint32_t outTopo = mgl::air::meshOutputTopologyFromAST(gsTU->layout_primitive_out);

    uint32_t maxVerts = (gsTU->layout_max_vertices > 0)
        ? static_cast<uint32_t>(gsTU->layout_max_vertices)
        : 3u;
    if (maxVerts > MGL_MESH_GS_MAX_OUTPUT_VERTICES) {
        maxVerts = MGL_MESH_GS_MAX_OUTPUT_VERTICES;
    }
    const uint32_t maxPrims = mgl::air::meshMaxPrimitivesForOutput(outTopo, maxVerts);

    uint32_t invocations = (gsTU->layout_invocations > 0)
        ? static_cast<uint32_t>(gsTU->layout_invocations)
        : 1u;
    if (invocations > MGL_MESH_GS_MAX_INVOCATIONS) {
        invocations = MGL_MESH_GS_MAX_INVOCATIONS;
    }

    std::vector<mgl::air::VarSym> syms;
    mgl::air::collectStageVarSyms(&gsSess.mod, gsTU, MGL_STAGE_GEOMETRY, &syms);
    mgl::air::assignStageVarSymLocations(syms, MGL_STAGE_GEOMETRY,
                                         /*isKernel=*/true, /*has_gs=*/true,
                                         nullptr, 0, nullptr, 0u);
    std::vector<mgl::air::VarSym> gsOutputs;
    for (const auto &s : syms) {
        if (s.kind == mgl::air::VarSym::OUTPUT) {
            gsOutputs.push_back(s);
        }
    }

    const bool usesLayer =
        mglFrontendBuiltinUsed(&gsSess.mod, gsTU, "gl_Layer") != 0;
    const bool usesViewport =
        mglFrontendBuiltinUsed(&gsSess.mod, gsTU, "gl_ViewportIndex") != 0;
    const bool usesPrimId =
        mglFrontendBuiltinUsed(&gsSess.mod, gsTU, "gl_PrimitiveID") != 0;
    const bool emitObject = (invocations > 1u) || (opt->force_object_shader != 0u);

    std::vector<mgl::MTLBFunction> fns;
    if (emitObject) {
        mgl::MTLBFunction objFn;
        objFn.name = "mgl_object_gs_main";
        objFn.type = mgl::MTLB_FN_OBJECT;
        if (mgl::air::buildObjectShaderBitcode(invocations, objFn.bitcode,
                                               err_buf, err_cap) != 0) {
            if (hasVsSess) mglFrontendSessionDestroy(&vsSess);
            mglFrontendSessionDestroy(&gsSess);
            return -1;
        }
        fns.push_back(std::move(objFn));
    }

    {
        mgl::MTLBFunction meshFn;
        meshFn.name = "mgl_mesh_gs_main";
        meshFn.type = mgl::MTLB_FN_MESH;
        if (mgl::air::buildMeshShaderBitcode(
                opt, inPrimVerts, outTopo, maxVerts, maxPrims,
                usesLayer, usesViewport, usesPrimId, gsOutputs,
                meshFn.bitcode, err_buf, err_cap) != 0) {
            if (hasVsSess) mglFrontendSessionDestroy(&vsSess);
            mglFrontendSessionDestroy(&gsSess);
            return -1;
        }
        fns.push_back(std::move(meshFn));
    }

    llvm::SmallVector<char, 0> mlib;
    llvm::raw_svector_ostream mlibos(mlib);
    mgl::mglMTLBWrite(fns, mlibos);

    unsigned char *bytes = static_cast<unsigned char *>(std::malloc(mlib.size()));
    if (!bytes) {
        mgl::air::mglAirSetErr(err_buf, err_cap, "mglAirCompileMeshGS: out of memory");
        if (hasVsSess) mglFrontendSessionDestroy(&vsSess);
        mglFrontendSessionDestroy(&gsSess);
        return -1;
    }
    std::memcpy(bytes, mlib.data(), mlib.size());

    out_result->metallib_bytes = bytes;
    out_result->metallib_size = mlib.size();
    out_result->output_topology = outTopo;
    out_result->max_output_vertices = maxVerts;
    out_result->max_output_primitives = maxPrims;
    out_result->invocations = invocations;
    out_result->has_object_shader = emitObject ? 1u : 0u;
    out_result->uses_layer = usesLayer ? 1u : 0u;
    out_result->uses_viewport_index = usesViewport ? 1u : 0u;
    out_result->uses_primitive_id = usesPrimId ? 1u : 0u;
    out_result->output_varying_count = static_cast<uint32_t>(gsOutputs.size());
    std::snprintf(out_result->mesh_fn_name, sizeof(out_result->mesh_fn_name),
                  "mgl_mesh_gs_main");
    if (emitObject) {
        std::snprintf(out_result->object_fn_name, sizeof(out_result->object_fn_name),
                      "mgl_object_gs_main");
    }

    if (hasVsSess) mglFrontendSessionDestroy(&vsSess);
    mglFrontendSessionDestroy(&gsSess);
    return 0;
}

extern "C" void mglAirFreeMeshGSResult(MGLMeshGSCompileResult *result) {
    if (!result) return;
    if (result->metallib_bytes) {
        std::free(result->metallib_bytes);
        result->metallib_bytes = nullptr;
    }
    result->metallib_size = 0u;
}
