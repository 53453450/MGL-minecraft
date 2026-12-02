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
#include <map>
#include <string>
#include <utility>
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

const char *airMeshTopologyToken(uint32_t topo) {
    switch (topo) {
    case MGL_MESH_GS_OUT_POINTS: return "point";
    case MGL_MESH_GS_OUT_LINES: return "line";
    case MGL_MESH_GS_OUT_TRIANGLES:
    default: return "triangle";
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

/* Mesh intrinsics (air.set_position_mesh and the rest) are AIR 2.9.
 * A module stamped 2.8 fails pipeline creation with
 * "Failed to upgrade function bitcode". Vertex and fragment shaders stay
 * on the project target. */
void stampMeshAirTarget(llvm::Module &mod) {
    llvm::LLVMContext &ctx = mod.getContext();
    mod.setTargetTriple("air64_v29-apple-macosx27.2.0");
    if (llvm::NamedMDNode *n = mod.getNamedMetadata("air.version"))
        n->eraseFromParent();
    if (llvm::NamedMDNode *n = mod.getNamedMetadata("air.language_version"))
        n->eraseFromParent();
    auto u32 = [&ctx](uint32_t value) {
        return llvm::ConstantAsMetadata::get(
            llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), value));
    };
    mod.getOrInsertNamedMetadata("air.version")->addOperand(
        llvm::MDNode::get(ctx, {u32(2), u32(9), u32(0)}));
    mod.getOrInsertNamedMetadata("air.language_version")->addOperand(
        llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "Metal"),
                                u32(4), u32(1), u32(0)}));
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
    /* LINE_LOOP (2): (primId + vSlot) mod vertex count. The last segment
     * wraps to vertex 0. */
    llvm::Value *safeCnt = b.CreateSelect(
        b.CreateICmpEQ(inputVertCount, i32_0), i32_1, inputVertCount);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(2)),
                         b.CreateURem(b.CreateAdd(primId, vSlot), safeCnt), res);
    /* LINE_STRIP (3): primId + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(3)),
                         b.CreateAdd(primId, vSlot), res);
    /* TRIANGLES (4): primId * 3 + vSlot */
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(4)),
                         b.CreateAdd(b.CreateMul(primId, i32_3), vSlot), res);
    /* TRIANGLE_STRIP (5). GL 4.6 §10.1.7: even triangle i is
     * (i, i+1, i+2); odd triangle i is (i+1, i, i+2). */
    llvm::Value *odd = b.CreateICmpNE(b.CreateAnd(primId, i32_1), i32_0);
    llvm::Value *swapped = b.CreateSelect(
        b.CreateICmpEQ(vSlot, i32_0), i32_1,
        b.CreateSelect(b.CreateICmpEQ(vSlot, i32_1), i32_0, vSlot));
    llvm::Value *stripSlot = b.CreateSelect(odd, swapped, vSlot);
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
    /* TRIANGLE_STRIP_ADJACENCY (11). Same order as the compute gather:
     * primitive i starts at vertex 2i, and the six shader inputs are the
     * rotated corners plus the opposite adjacency. The last primitive
     * reads its extra adjacency from vertex 2i+5. */
    llvm::Value *aq = b.CreateMul(primId, i32_2);
    llvm::Value *alast = b.CreateICmpUGE(b.CreateAdd(aq, i32_6), inputVertCount);
    auto aAt = [&](int delta) {
        return delta >= 0 ? b.CreateAdd(aq, b.getInt32(delta))
                          : b.CreateSub(aq, b.getInt32(-delta));
    };
    llvm::Value *aExtra = b.CreateSelect(alast, aAt(5), aAt(6));
    auto aPick = [&](llvm::Value *s0, llvm::Value *s1, llvm::Value *s2,
                     llvm::Value *s3, llvm::Value *s4, llvm::Value *s5) {
        llvm::Value *r = s5;
        r = b.CreateSelect(b.CreateICmpEQ(vSlot, i32_4), s4, r);
        r = b.CreateSelect(b.CreateICmpEQ(vSlot, i32_3), s3, r);
        r = b.CreateSelect(b.CreateICmpEQ(vSlot, i32_2), s2, r);
        r = b.CreateSelect(b.CreateICmpEQ(vSlot, i32_1), s1, r);
        return b.CreateSelect(b.CreateICmpEQ(vSlot, i32_0), s0, r);
    };
    llvm::Value *aFirst = aPick(aAt(0), aAt(1), aAt(2), aExtra, aAt(4), aAt(3));
    llvm::Value *aOdd = aPick(aAt(2), aAt(-2), aAt(0), aAt(3), aAt(4), aExtra);
    llvm::Value *aEven = aPick(aAt(0), aAt(-2), aAt(2), aExtra, aAt(4), aAt(3));
    llvm::Value *aRest = b.CreateSelect(
        b.CreateICmpNE(b.CreateAnd(primId, i32_1), i32_0), aOdd, aEven);
    llvm::Value *aIdx = b.CreateSelect(b.CreateICmpEQ(primId, i32_0), aFirst, aRest);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(11)), aIdx, res);
    return res;
}

/* Primitive count for packet modes 0..6, which match the GL enums.
 * Adjacency stays with the caller: its packet byte is the GL enum, not
 * MGL_PRIM_*, and the input layout already divides the vertex count. */
llvm::Value *emitInputPrimLimit(llvm::IRBuilder<> &b, llvm::Value *primMode,
                                llvm::Value *count, uint32_t inVerts) {
    llvm::Value *zero = b.getInt32(0);
    llvm::Value *two = b.getInt32(2);
    llvm::Value *three = b.getInt32(3);
    llvm::Value *res = b.CreateUDiv(count, b.getInt32(inVerts ? inVerts : 1u));
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(0)), count, res);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(1)),
                         b.CreateUDiv(count, two), res);
    llvm::Value *ge2 = b.CreateICmpUGE(count, two);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(2)),
                         b.CreateSelect(ge2, count, zero), res);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(3)),
                         b.CreateSelect(ge2, b.CreateSub(count, b.getInt32(1)), zero),
                         res);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(4)),
                         b.CreateUDiv(count, three), res);
    llvm::Value *strip = b.CreateSelect(
        b.CreateICmpUGE(count, three), b.CreateSub(count, two), zero);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(5)), strip, res);
    res = b.CreateSelect(b.CreateICmpEQ(primMode, b.getInt32(6)), strip, res);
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
    /* Indexed draws store the byte offset in first_vertex. */
    llvm::Value *byteBase = b.CreateZExt(firstVertex, i64);

    llvm::Function *fn = b.GetInsertBlock()->getParent();
    llvm::BasicBlock *bbIdx = llvm::BasicBlock::Create(b.getContext(), "mesh.idx", fn);
    llvm::BasicBlock *bbIdx16 = llvm::BasicBlock::Create(b.getContext(), "mesh.idx16", fn);
    llvm::BasicBlock *bbIdx32 = llvm::BasicBlock::Create(b.getContext(), "mesh.idx32", fn);
    llvm::BasicBlock *bbMerge = llvm::BasicBlock::Create(b.getContext(), "mesh.vtxid", fn);

    llvm::BasicBlock *bbOrigin = b.GetInsertBlock();
    b.CreateCondBr(b.CreateICmpNE(indexed, b.getInt32(0)), bbIdx, bbMerge);

    llvm::BasicBlock *bbIdx8 = llvm::BasicBlock::Create(b.getContext(), "mesh.idx8", fn);
    llvm::BasicBlock *bbIdxWide = llvm::BasicBlock::Create(b.getContext(), "mesh.idxwide", fn);

    b.SetInsertPoint(bbIdx);
    b.CreateCondBr(b.CreateICmpEQ(indexSize, b.getInt32(2)), bbIdx16, bbIdxWide);

    b.SetInsertPoint(bbIdxWide);
    b.CreateCondBr(b.CreateICmpEQ(indexSize, b.getInt32(1)), bbIdx8, bbIdx32);

    b.SetInsertPoint(bbIdx8);
    llvm::Value *off8 = b.CreateAdd(byteBase, b.CreateZExt(logicalIdx, i64));
    llvm::Value *p8 = b.CreateGEP(i8, indexBufPtr, off8);
    llvm::Value *v8 = b.CreateAdd(
        b.CreateZExt(b.CreateAlignedLoad(i8, p8, llvm::Align(1)), i32), baseVertex);
    b.CreateBr(bbMerge);

    b.SetInsertPoint(bbIdx16);
    llvm::Value *off16 = b.CreateAdd(byteBase, b.CreateShl(b.CreateZExt(logicalIdx, i64), 1));
    llvm::Value *p16 = b.CreateBitCast(b.CreateGEP(i8, indexBufPtr, off16), i16->getPointerTo(1));
    llvm::Value *v16 = b.CreateAdd(b.CreateZExt(b.CreateAlignedLoad(i16, p16, llvm::Align(2)), i32),
                                   baseVertex);
    b.CreateBr(bbMerge);

    b.SetInsertPoint(bbIdx32);
    llvm::Value *off32 = b.CreateAdd(byteBase, b.CreateShl(b.CreateZExt(logicalIdx, i64), 2));
    llvm::Value *p32 = b.CreateBitCast(b.CreateGEP(i8, indexBufPtr, off32), i32->getPointerTo(1));
    llvm::Value *v32 = b.CreateAdd(b.CreateAlignedLoad(i32, p32, llvm::Align(4)), baseVertex);
    b.CreateBr(bbMerge);

    b.SetInsertPoint(bbMerge);
    llvm::PHINode *phi = b.CreatePHI(i32, 4, "vertex_id");
    phi->addIncoming(nonIdxVert, bbOrigin);
    phi->addIncoming(v8, bbIdx8);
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
    stampMeshAirTarget(mod);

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

struct MeshVal {
    float c[4];
    uint8_t n;
    bool ok;
};

struct MeshSnap {
    MeshVal pos;
    float cull0;
    int layer;
    int viewport;
    bool hasLayer;
    bool hasViewport;
    std::map<std::string, MeshVal> outs;
};

struct MeshWalk {
    std::map<std::string, MeshVal> vars;
    MeshVal pos;
    float cull0;
    int layer;
    int viewport;
    bool hasCull;
    bool hasLayer;
    bool hasViewport;
    std::vector<MeshSnap> strip;
    std::vector<MeshSnap> kept;
    uint32_t emits;
    bool failed;
};

MeshVal meshBad() {
    MeshVal v{};
    return v;
}

MeshVal meshEval(MeshWalk &w, const MGLExpr *e) {
    if (!e) return meshBad();
    if (e->kind == MGL_EXPR_LITERAL) {
        MeshVal v{};
        v.n = 1;
        v.ok = true;
        v.c[0] = static_cast<float>(e->u.literal.value);
        return v;
    }
    if (e->kind == MGL_EXPR_UNARY && e->u.unary.op == MGL_OP_SUB) {
        MeshVal a = meshEval(w, e->u.unary.operand);
        if (!a.ok) return meshBad();
        for (uint8_t i = 0; i < a.n; ++i) a.c[i] = -a.c[i];
        return a;
    }
    if (e->kind == MGL_EXPR_VAR_REF && e->u.var_ref.name) {
        auto it = w.vars.find(e->u.var_ref.name);
        if (it == w.vars.end()) return meshBad();
        return it->second;
    }
    if (e->kind == MGL_EXPR_INDEX && e->u.index.object &&
        e->u.index.object->kind == MGL_EXPR_VAR_REF &&
        e->u.index.object->u.var_ref.name) {
        /* in vecN name[] — one constant VS output applies to every vertex. */
        MeshVal idx = meshEval(w, e->u.index.index);
        if (!idx.ok) return meshBad();
        auto it = w.vars.find(e->u.index.object->u.var_ref.name);
        if (it == w.vars.end()) return meshBad();
        return it->second;
    }
    if (e->kind == MGL_EXPR_CALL && e->u.call.name) {
        uint32_t n = 0;
        if (std::strcmp(e->u.call.name, "float") == 0) n = 1u;
        else if (std::strcmp(e->u.call.name, "vec2") == 0) n = 2u;
        else if (std::strcmp(e->u.call.name, "vec3") == 0) n = 3u;
        else if (std::strcmp(e->u.call.name, "vec4") == 0) n = 4u;
        else return meshBad();
        if (e->u.call.arg_count != n) return meshBad();
        MeshVal v{};
        v.n = static_cast<uint8_t>(n);
        v.ok = true;
        for (uint32_t i = 0; i < n; ++i) {
            MeshVal a = meshEval(w, e->u.call.args[i]);
            if (!a.ok || a.n != 1u) return meshBad();
            v.c[i] = a.c[0];
        }
        return v;
    }
    return meshBad();
}

bool meshAssign(MeshWalk &w, const MGLExpr *lhs, const MGLExpr *rhs) {
    MeshVal v = meshEval(w, rhs);
    if (!v.ok || !lhs) return false;
    if (lhs->kind == MGL_EXPR_VAR_REF && lhs->u.var_ref.name) {
        if (std::strcmp(lhs->u.var_ref.name, "gl_Position") == 0) {
            if (v.n < 4u) return false;
            w.pos = v;
            return true;
        }
        /* Constant primitive outputs. A non-constant write fails the walk
         * so the passthrough body stays. */
        if (std::strcmp(lhs->u.var_ref.name, "gl_Layer") == 0) {
            if (v.n != 1u) return false;
            w.layer = static_cast<int>(v.c[0]);
            w.hasLayer = true;
            return true;
        }
        if (std::strcmp(lhs->u.var_ref.name, "gl_ViewportIndex") == 0) {
            if (v.n != 1u) return false;
            w.viewport = static_cast<int>(v.c[0]);
            w.hasViewport = true;
            return true;
        }
        if (std::strcmp(lhs->u.var_ref.name, "gl_PrimitiveID") == 0 ||
            std::strcmp(lhs->u.var_ref.name, "gl_PointSize") == 0)
            return false;
        w.vars[lhs->u.var_ref.name] = v;
        return true;
    }
    if (lhs->kind == MGL_EXPR_INDEX && lhs->u.index.object &&
        lhs->u.index.object->kind == MGL_EXPR_VAR_REF &&
        lhs->u.index.object->u.var_ref.name &&
        std::strcmp(lhs->u.index.object->u.var_ref.name, "gl_CullDistance") == 0) {
        if (v.n != 1u) return false;
        w.cull0 = v.c[0];
        w.hasCull = true;
        return true;
    }
    return false;
}

bool meshFlushStrip(MeshWalk &w) {
    if (w.strip.size() < 3u) {
        w.strip.clear();
        return true;
    }
    for (size_t i = 0; i + 2u < w.strip.size(); ++i) {
        MeshSnap a = w.strip[i];
        MeshSnap b = w.strip[i + 1u];
        MeshSnap c = w.strip[i + 2u];
        if ((i & 1u) != 0u) std::swap(a, b);
        /* GL 4.6 §2.4: culled when one distance is negative on every vertex. */
        if (a.cull0 < 0.f && b.cull0 < 0.f && c.cull0 < 0.f) continue;
        w.kept.push_back(a);
        w.kept.push_back(b);
        w.kept.push_back(c);
    }
    w.strip.clear();
    return true;
}

bool meshWalk(MeshWalk &w, const MGLStmt *st, bool allowEmit) {
    if (!st) return false;
    if (st->kind == MGL_STMT_COMPOUND) {
        for (uint32_t i = 0; i < st->u.compound.count; ++i) {
            if (!meshWalk(w, st->u.compound.stmts[i], allowEmit)) return false;
        }
        return true;
    }
    if (st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *e = st->u.expr.expr;
    if (e->kind == MGL_EXPR_CALL && e->u.call.name) {
        if (!allowEmit) return false;
        if (std::strcmp(e->u.call.name, "EmitVertex") == 0) {
            if (!w.pos.ok || w.pos.n < 4u) return false;
            MeshSnap s;
            s.pos = w.pos;
            s.cull0 = w.hasCull ? w.cull0 : 0.f;
            s.layer = w.hasLayer ? w.layer : 0;
            s.viewport = w.hasViewport ? w.viewport : 0;
            s.hasLayer = w.hasLayer;
            s.hasViewport = w.hasViewport;
            s.outs = w.vars;
            w.strip.push_back(std::move(s));
            w.emits++;
            return true;
        }
        if (std::strcmp(e->u.call.name, "EndPrimitive") == 0)
            return meshFlushStrip(w);
        return false;
    }
    if (e->kind == MGL_EXPR_ASSIGN && e->u.assign.op == MGL_OP_ASSIGN)
        return meshAssign(w, e->u.assign.lhs, e->u.assign.rhs);
    return false;
}

const MGLStmt *meshMainBody(const MGLTranslationUnit *tu) {
    if (!tu) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (d && d->name && d->body && std::strcmp(d->name, "main") == 0)
            return d->body;
    }
    return nullptr;
}

/* Constant VS outputs plus a straight-line triangle-strip GS. Anything
 * else (attributes, gl_in, loops) keeps the position-copy mesh body. */
bool lowerStraightLineMeshGS(const MGLTranslationUnit *gsTU,
                             const MGLTranslationUnit *vsTU,
                             uint32_t outTopo,
                             uint32_t maxVerts,
                             uint32_t maxPrims,
                             std::vector<MeshSnap> *kept) {
    if (!gsTU || !vsTU || !kept) return false;
    if (outTopo != MGL_MESH_GS_OUT_TRIANGLES) return false;
    if (gsTU->layout_primitive != MGL_AST_GS_IN_POINTS) return false;
    if (gsTU->layout_invocations > 1) return false;
    const MGLStmt *vsMain = meshMainBody(vsTU);
    const MGLStmt *gsMain = meshMainBody(gsTU);
    if (!vsMain || !gsMain) return false;
    MeshWalk w{};
    if (!meshWalk(w, vsMain, false)) return false;
    w.pos = MeshVal{};
    w.hasCull = false;
    w.cull0 = 0.f;
    w.hasLayer = false;
    w.hasViewport = false;
    w.layer = 0;
    w.viewport = 0;
    w.emits = 0;
    if (!meshWalk(w, gsMain, true)) return false;
    if (!meshFlushStrip(w)) return false;
    if (w.emits == 0u) return false;
    if (w.kept.size() > maxVerts) return false;
    if (w.kept.size() / 3u > maxPrims) return false;
    *kept = std::move(w.kept);
    return true;
}

enum { SYM_LIT = 1, SYM_ATTR, SYM_ADD, SYM_SUB, SYM_MUL, SYM_DIV,
       SYM_EQ, SYM_NE, SYM_LT, SYM_SEL, SYM_LOR, SYM_LAND, SYM_LNOT,
       SYM_INST, SYM_BASE, SYM_INPOS, SYM_ATSLOT, SYM_PLAIN,
       SYM_SSBO, SYM_TEX, SYM_UBO, SYM_VID, SYM_ACPAIR,        SYM_INVOC,
       SYM_PRIMIN, SYM_GT, SYM_GE, SYM_LE, SYM_SQRT, SYM_FLOOR,
       SYM_SIN, SYM_COS, SYM_TAN, SYM_EXP, SYM_EXP2, SYM_LOG, SYM_LOG2,
       SYM_POW, SYM_ASIN, SYM_ACOS, SYM_ATAN, SYM_ATAN2 };

struct RtSym {
    uint8_t op;
    float lit;
    uint16_t loc;
    uint8_t comp;
    uint32_t a, b, c;
};

struct RtSnap {
    uint32_t pos[4];
    uint32_t cull;
    bool hasCull;
    uint32_t layer = 0;
    bool hasLayer = false;
    uint32_t viewport = 0;
    bool hasViewport = false;
    uint32_t primOut = 0;
    bool hasPrim = false;
    uint32_t cond = 0;
    bool hasCond = false;
    uint32_t stream = 0;
    std::map<std::string, std::vector<uint32_t>> vary;
};

struct MeshRtPlan {
    std::vector<RtSym> sym;
    uint32_t glPos[4]{};
    bool hasGlPos = false;
    uint32_t inVerts = 1;
    /* Vertices that form one output primitive: 3 triangles, 2 lines. */
    uint32_t outVerts = 3;
    char plainName[64]{};
    uint32_t plainComps = 0;
    bool plainInt = false;
    /* One discarded atomicCounterIncrement of binding 0 at offset 0. */
    bool atomicInc = false;
    /* 1 increment, 2 decrement, 3 load. The result is stored as a uint. */
    uint8_t atomicRet = 0;
    bool ssboUintStore = false;
    /* binding-0 atomic_uint[N], indexed by a uniform-bounded loop. */
    bool atomicArray = false;
    uint32_t atomicArrayN = 0;
    /* Two binding-0 counters, captured as uint XFB. */
    bool atomicPair = false;
    uint32_t atomicPairOff[2] = {};
    uint32_t uattrLoc = 0;
    /* One binding-0 std430 vec4, one image2D binding 1, one sampler2D. */
    bool ssboStore = false;
    bool ssboLoad = false;
    /* std430 byte offset of the loaded vec4. 0 is the binding-0 block. */
    uint32_t ssboLoadOff = 0;
    /* 0 is the single vec4 block. 1 is `{ uint; vec4[]; }`. */
    uint32_t ssboBinding = 0;
    /* Store (bufferSize - 16) / 16 into the uint at offset 0. */
    bool ssboLenStore = false;
    float ssboVal[4]{};
    uint32_t ssboSym[4]{};
    bool uboLoad = false;
    /* 4: the binding-0 block is one std140 mat4. 0: one vec4. */
    uint32_t uboCols = 0;
    uint32_t uboSym[4]{};
    bool imageStore = false;
    float imageVal[4]{};
    bool texSample = false;
    /* Sum uniform ivec4 a[N] from the packed plain-uniform arena. */
    bool uniformSum = false;
    uint32_t uniformSumN = 0;
    std::vector<RtSnap> kept;
};

struct RtWalk {
    MeshRtPlan *plan;
    std::map<std::string, std::vector<uint32_t>> attribs;
    std::map<std::string, std::vector<uint32_t>> vals;
    /* VS outputs, so a GS array index re-evaluates that vertex. */
    std::map<std::string, std::vector<uint32_t>> vsOut;
    uint32_t pos[4]{};
    bool hasPos = false;
    uint32_t cull = 0;
    bool hasCull = false;
    uint32_t layer = 0;
    bool hasLayer = false;
    uint32_t viewport = 0;
    bool hasViewport = false;
    uint32_t primOut = 0;
    bool hasPrim = false;
    uint32_t cond = 0;
    bool hasCond = false;
    bool gs = false;
    const MGLTranslationUnit *gsTU = nullptr;
    uint32_t inVerts = 1;
    /* Two induction variables: one loop may contain one other loop. */
    const char *ivName[2]{};
    int ivVal[2]{};
    int ivDepth = 0;
    std::vector<RtSnap> strip;
    std::vector<RtSnap> strip1;
};

uint32_t rtLit(MeshRtPlan *p, float v) {
    RtSym s{};
    s.op = SYM_LIT;
    s.lit = v;
    p->sym.push_back(s);
    return static_cast<uint32_t>(p->sym.size() - 1u);
}

int rtSwiz(char c) {
    if (c == 'x' || c == 'r' || c == 's') return 0;
    if (c == 'y' || c == 'g' || c == 't') return 1;
    if (c == 'z' || c == 'b' || c == 'p') return 2;
    if (c == 'w' || c == 'a' || c == 'q') return 3;
    return -1;
}

std::vector<uint32_t> rtEval(RtWalk &w, const MGLExpr *e);

bool rtConstInt(const MGLExpr *e, int *out) {
    if (!e || !out) return false;
    if (e->kind == MGL_EXPR_LITERAL) {
        const double raw = e->u.literal.value;
        const int k = static_cast<int>(raw);
        if (raw != static_cast<double>(k)) return false;
        *out = k;
        return true;
    }
    if (e->kind == MGL_EXPR_UNARY && e->u.unary.op == MGL_OP_SUB &&
        e->u.unary.operand && e->u.unary.operand->kind == MGL_EXPR_LITERAL) {
        const double raw = e->u.unary.operand->u.literal.value;
        const int k = static_cast<int>(raw);
        if (raw != static_cast<double>(k) || k < 0) return false;
        *out = -k;
        return true;
    }
    return false;
}

const MGLDecl *rtOneSsbo(const MGLTranslationUnit *tu) {
    const MGLDecl *found = nullptr;
    if (!tu) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d || !d->is_block || (d->qualifiers & MGL_AST_Q_BUFFER) == 0u)
            continue;
        if (found) return nullptr;
        if (!d->name || d->layout_binding != 0 || d->array_count != 0u)
            return nullptr;
        if (d->struct_member_count != 1u || !d->struct_members ||
            !d->struct_members[0] || !d->struct_members[0]->name ||
            !d->struct_members[0]->type)
            return nullptr;
        const MGLTypeSpec *ty = d->struct_members[0]->type;
        if (ty->base != MGL_AST_TYPE_FLOAT || ty->vec_size != 4 ||
            d->struct_members[0]->array_count != 0u)
            return nullptr;
        found = d;
    }
    return found;
}

/* `layout(std430, binding=1) buffer B { uint n; vec4 a[]; } inst;` */
const MGLDecl *rtSsboTail(const MGLTranslationUnit *tu) {
    const MGLDecl *found = nullptr;
    if (!tu) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d || !d->is_block || (d->qualifiers & MGL_AST_Q_BUFFER) == 0u)
            continue;
        if (found) return nullptr;
        if (!d->name || d->layout_binding != 1 || d->array_count != 0u)
            return nullptr;
        if (d->struct_member_count != 2u || !d->struct_members ||
            !d->struct_members[0] || !d->struct_members[1] ||
            !d->struct_members[0]->name || !d->struct_members[1]->name ||
            !d->struct_members[0]->type || !d->struct_members[1]->type)
            return nullptr;
        const MGLDecl *head = d->struct_members[0];
        const MGLDecl *tail = d->struct_members[1];
        if (head->type->base != MGL_AST_TYPE_UINT || head->type->vec_size > 1 ||
            head->array_count != 0u)
            return nullptr;
        if (tail->type->base != MGL_AST_TYPE_FLOAT || tail->type->vec_size != 4 ||
            tail->array_count != 1u || !tail->array_dims || tail->array_dims[0] != 0u)
            return nullptr;
        found = d;
    }
    return found;
}

/* `layout(std430, binding=1) buffer B { uint v; } inst;` */
const MGLDecl *rtSsboUint(const MGLTranslationUnit *tu) {
    const MGLDecl *found = nullptr;
    if (!tu) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d || !d->is_block || (d->qualifiers & MGL_AST_Q_BUFFER) == 0u)
            continue;
        if (found) return nullptr;
        if (!d->name || d->layout_binding != 1 || d->array_count != 0u)
            return nullptr;
        if (d->struct_member_count != 1u || !d->struct_members ||
            !d->struct_members[0] || !d->struct_members[0]->name ||
            !d->struct_members[0]->type)
            return nullptr;
        const MGLTypeSpec *ty = d->struct_members[0]->type;
        if (ty->base != MGL_AST_TYPE_UINT || ty->vec_size > 1 ||
            d->struct_members[0]->array_count != 0u)
            return nullptr;
        found = d;
    }
    return found;
}

/* Nameless `layout(std140, binding=0) uniform B { vec4 m; };` */
const MGLDecl *rtUboVec4(const MGLTranslationUnit *tu) {
    const MGLDecl *found = nullptr;
    if (!tu) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d || !d->is_block || (d->qualifiers & MGL_AST_Q_UNIFORM) == 0u)
            continue;
        if (d->qualifiers & MGL_AST_Q_BUFFER) continue;
        if (found) return nullptr;
        if (d->name || d->layout_binding != 0 || d->array_count != 0u)
            return nullptr;
        if (d->struct_member_count != 1u || !d->struct_members ||
            !d->struct_members[0] || !d->struct_members[0]->name ||
            !d->struct_members[0]->type)
            return nullptr;
        const MGLTypeSpec *ty = d->struct_members[0]->type;
        if (ty->base != MGL_AST_TYPE_FLOAT || ty->vec_size != 4 ||
            d->struct_members[0]->array_count != 0u)
            return nullptr;
        found = d;
    }
    return found;
}

/* Nameless `layout(std140, binding=0) uniform B { mat4 m; };`. */
const MGLDecl *rtUboMat4(const MGLTranslationUnit *tu) {
    const MGLDecl *found = nullptr;
    if (!tu) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d || !d->is_block || (d->qualifiers & MGL_AST_Q_UNIFORM) == 0u)
            continue;
        if (d->qualifiers & MGL_AST_Q_BUFFER) continue;
        if (found) return nullptr;
        if (d->name || d->layout_binding != 0 || d->array_count != 0u)
            return nullptr;
        if (d->struct_member_count != 1u || !d->struct_members ||
            !d->struct_members[0] || !d->struct_members[0]->name ||
            !d->struct_members[0]->type)
            return nullptr;
        const MGLTypeSpec *ty = d->struct_members[0]->type;
        if (ty->base != MGL_AST_TYPE_FLOAT || ty->mat_cols != 4 ||
            (ty->mat_rows != 0 && ty->mat_rows != 4) ||
            d->struct_members[0]->array_count != 0u)
            return nullptr;
        found = d;
    }
    return found;
}

struct RtUboMem {
    uint32_t offset = 0;
    int cols = 0;
    int rows = 0;
    int stride = 0;
    uint32_t count = 1;
    uint32_t elemStride = 0;
    bool isArray = false;
    bool isStruct = false;
    /* 0 float, 1 signed int, 2 unsigned int. */
    int kind = 0;
};

/* std140 base alignment and size. Column stride is 16 for a matrix. */
bool rtUboLayout(const MGLTypeSpec *ty, uint32_t *align, uint32_t *size,
                 int *cols, int *rows, int *stride, int *kind) {
    if (!ty || !align || !size || !cols || !rows || !stride || !kind)
        return false;
    if (ty->base == MGL_AST_TYPE_INT) *kind = 1;
    else if (ty->base == MGL_AST_TYPE_UINT) *kind = 2;
    else if (ty->base == MGL_AST_TYPE_BOOL) *kind = 3;
    else if (ty->base == MGL_AST_TYPE_FLOAT) *kind = 0;
    else return false;
    if (*kind != 0 && ty->mat_cols != 0) return false;
    if (ty->mat_cols == 4 && (ty->mat_rows == 0 || ty->mat_rows == 4)) {
        *align = 16u;
        *size = 64u;
        *cols = 4;
        *rows = 4;
        *stride = 16;
        return true;
    }
    if (ty->mat_cols == 3 && (ty->mat_rows == 0 || ty->mat_rows == 3)) {
        *align = 16u;
        *size = 48u;
        *cols = 3;
        *rows = 3;
        *stride = 16;
        return true;
    }
    if (ty->mat_cols != 0) return false;
    const int n = ty->vec_size > 0 ? ty->vec_size : 1;
    if (n < 1 || n > 4) return false;
    *cols = 1;
    *rows = n;
    *stride = 4;
    if (n == 1) {
        *align = 4u;
        *size = 4u;
    } else if (n == 2) {
        *align = 8u;
        *size = 8u;
    } else if (n == 3) {
        *align = 16u;
        *size = 12u;
    } else {
        *align = 16u;
        *size = 16u;
    }
    return true;
}

struct RtLay {
    uint32_t align = 0;
    uint32_t size = 0;
    int cols = 0;
    int rows = 0;
    int stride = 0;
    int kind = 0;
    uint32_t count = 1;
    uint32_t elemStride = 0;
    bool isArray = false;
    bool isStruct = false;
};

const MGLDecl *rtStructDef(const MGLTranslationUnit *tu, const MGLDecl *member) {
    if (!member || !member->type || member->type->base != MGL_AST_TYPE_STRUCT)
        return nullptr;
    if (member->type->struct_def && member->type->struct_def->struct_members)
        return member->type->struct_def;
    if (member->struct_members && member->struct_member_count > 0u)
        return member;
    if (!tu || !member->type->name) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d || d->is_block || !d->type || !d->struct_members) continue;
        if (d->type->base == MGL_AST_TYPE_STRUCT && d->type->name &&
            std::strcmp(d->type->name, member->type->name) == 0)
            return d;
    }
    return nullptr;
}

bool rtLayMember(const MGLTranslationUnit *tu, const MGLDecl *m, RtLay *out,
                 int depth);
bool rtStructSpan(const MGLTranslationUnit *tu, const MGLDecl *def,
                  uint32_t *align, uint32_t *size, int depth) {
    if (!def || !def->struct_members || !align || !size || depth > 4)
        return false;
    uint32_t off = 0;
    uint32_t maxA = 16u;
    for (uint32_t i = 0; i < def->struct_member_count; ++i) {
        const MGLDecl *m = def->struct_members[i];
        RtLay lay;
        if (!rtLayMember(tu, m, &lay, depth + 1)) return false;
        if (lay.align > maxA) maxA = lay.align;
        off = (off + lay.align - 1u) & ~(lay.align - 1u);
        off += lay.size;
    }
    maxA = (maxA + 15u) & ~15u;
    off = (off + maxA - 1u) & ~(maxA - 1u);
    *align = maxA;
    *size = off;
    return true;
}

bool rtLayMember(const MGLTranslationUnit *tu, const MGLDecl *m, RtLay *out,
                 int depth) {
    if (!m || !m->name || !m->type || !out || depth > 4) return false;
    const MGLDecl *st = rtStructDef(tu, m);
    if (st) {
        uint32_t count = 1u;
        bool isArray = false;
        if (m->array_count != 0u) {
            if (m->array_count != 1u || !m->array_dims || m->array_dims[0] < 1u ||
                m->array_dims[0] > 16u)
                return false;
            count = m->array_dims[0];
            isArray = true;
        }
        uint32_t align = 0, size = 0;
        if (!rtStructSpan(tu, st, &align, &size, depth)) return false;
        *out = RtLay{};
        out->align = align;
        out->elemStride = size;
        out->isStruct = true;
        out->count = count;
        out->isArray = isArray;
        out->size = isArray ? count * size : size;
        return true;
    }
    uint32_t align = 0, size = 0;
    int cols = 0, rows = 0, stride = 0, kind = 0;
    if (!rtUboLayout(m->type, &align, &size, &cols, &rows, &stride, &kind))
        return false;
    uint32_t count = 1u;
    uint32_t elemStride = size;
    bool isArray = false;
    if (m->array_count != 0u) {
        if (m->array_count != 1u || !m->array_dims || m->array_dims[0] < 1u ||
            m->array_dims[0] > 16u)
            return false;
        count = m->array_dims[0];
        isArray = true;
        if (align < 16u) align = 16u;
        elemStride = (size + 15u) & ~15u;
        size = count * elemStride;
    }
    *out = RtLay{};
    out->align = align;
    out->size = size;
    out->cols = cols;
    out->rows = rows;
    out->stride = stride;
    out->kind = kind;
    out->count = count;
    out->elemStride = elemStride;
    out->isArray = isArray;
    return true;
}

const MGLDecl *rtUboBlock(const MGLTranslationUnit *tu) {
    const MGLDecl *block = nullptr;
    if (!tu) return nullptr;
    for (uint32_t i = 0; i < tu->decl_count; ++i) {
        const MGLDecl *d = tu->decls[i];
        if (!d || !d->is_block || (d->qualifiers & MGL_AST_Q_UNIFORM) == 0u)
            continue;
        if (d->qualifiers & MGL_AST_Q_BUFFER) continue;
        if (block) return nullptr;
        if (d->layout_binding != 0 || d->array_count != 0u) return nullptr;
        if (d->struct_member_count < 1u || !d->struct_members) return nullptr;
        block = d;
    }
    return block;
}

/* Binding-0 block. A lone vec4 or mat4 stays on the older path. */
bool rtUboFind(const MGLTranslationUnit *tu, const char *name, RtUboMem *out) {
    if (!tu || !name || !out) return false;
    const MGLDecl *block = rtUboBlock(tu);
    if (!block) return false;
    if (block->struct_member_count == 1u) {
        const MGLDecl *only = block->struct_members[0];
        const MGLTypeSpec *ty = only ? only->type : nullptr;
        const bool loneVec4 = ty && only->array_count == 0u &&
                              ty->base == MGL_AST_TYPE_FLOAT &&
                              ty->mat_cols == 0 && ty->vec_size == 4;
        const bool loneMat4 = ty && only->array_count == 0u &&
                              ty->base == MGL_AST_TYPE_FLOAT &&
                              ty->mat_cols == 4 &&
                              (ty->mat_rows == 0 || ty->mat_rows == 4);
        if ((loneVec4 || loneMat4) && !block->name) return false;
    }
    uint32_t offset = 0;
    bool found = false;
    RtUboMem hit;
    for (uint32_t i = 0; i < block->struct_member_count; ++i) {
        const MGLDecl *m = block->struct_members[i];
        RtLay lay;
        if (!rtLayMember(tu, m, &lay, 0)) return false;
        offset = (offset + lay.align - 1u) & ~(lay.align - 1u);
        if (!lay.isStruct && std::strcmp(m->name, name) == 0) {
            hit.offset = offset;
            hit.cols = lay.cols;
            hit.rows = lay.rows;
            hit.stride = lay.stride;
            hit.count = lay.count;
            hit.elemStride = lay.elemStride;
            hit.isArray = lay.isArray;
            hit.kind = lay.kind;
            found = true;
        }
        offset += lay.size;
    }
    if (offset > 256u) return false;
    if (!found) return false;
    *out = hit;
    return true;
}

bool rtUboMultiMember(const MGLTranslationUnit *tu, const char *name,
                      RtUboMem *out) {
    RtUboMem hit;
    if (!rtUboFind(tu, name, &hit) || hit.isArray) return false;
    *out = hit;
    return true;
}

/* Instance name of the one binding-0 block, or null when the block is nameless. */
const char *rtUboInstance(const MGLTranslationUnit *tu) {
    const MGLDecl *block = rtUboBlock(tu);
    return block ? block->name : nullptr;
}

bool rtPathIn(const MGLTranslationUnit *tu, MGLDecl **members, uint32_t count,
              uint32_t base, const char *const *names, int n, RtUboMem *hit,
              bool *found, uint32_t *endOut) {
    if (!members || n < 1 || !names || !names[0] || !hit || !found) return false;
    for (uint32_t i = 0; i < count; ++i) {
        const MGLDecl *m = members[i];
        RtLay lay;
        if (!rtLayMember(tu, m, &lay, 0)) return false;
        base = (base + lay.align - 1u) & ~(lay.align - 1u);
        if (m->name && std::strcmp(m->name, names[0]) == 0) {
            if (n == 1 && lay.isStruct && lay.isArray) {
                hit->offset = base;
                hit->cols = 0;
                hit->rows = 0;
                hit->stride = 0;
                hit->count = lay.count;
                hit->elemStride = lay.elemStride;
                hit->isArray = true;
                hit->isStruct = true;
                hit->kind = 0;
                *found = true;
            } else if (n == 1 && !lay.isStruct) {
                hit->offset = base;
                hit->cols = lay.cols;
                hit->rows = lay.rows;
                hit->stride = lay.stride;
                hit->count = lay.count;
                hit->elemStride = lay.elemStride;
                hit->isArray = lay.isArray;
                hit->isStruct = false;
                hit->kind = lay.kind;
                *found = true;
            } else if (n > 1 && lay.isStruct && !lay.isArray) {
                const MGLDecl *st = rtStructDef(tu, m);
                if (!st || !st->struct_members ||
                    !rtPathIn(tu, st->struct_members, st->struct_member_count,
                              base, names + 1, n - 1, hit, found, nullptr))
                    return false;
            }
        }
        base += lay.size;
    }
    if (endOut) *endOut = base;
    return true;
}

bool rtUboPath(const MGLTranslationUnit *tu, const char *const *names, int n,
               RtUboMem *out) {
    if (!tu || !names || n < 1 || !out) return false;
    const MGLDecl *block = rtUboBlock(tu);
    if (!block) return false;
    if (block->struct_member_count == 1u) {
        const MGLDecl *only = block->struct_members[0];
        const MGLTypeSpec *ty = only ? only->type : nullptr;
        const bool loneVec4 = ty && only->array_count == 0u &&
                              ty->base == MGL_AST_TYPE_FLOAT &&
                              ty->mat_cols == 0 && ty->vec_size == 4;
        const bool loneMat4 = ty && only->array_count == 0u &&
                              ty->base == MGL_AST_TYPE_FLOAT &&
                              ty->mat_cols == 4 &&
                              (ty->mat_rows == 0 || ty->mat_rows == 4);
        if ((loneVec4 || loneMat4) && !block->name) return false;
    }
    bool found = false;
    uint32_t end = 0;
    if (!rtPathIn(tu, block->struct_members, block->struct_member_count, 0,
                  names, n, out, &found, &end))
        return false;
    if (!found || end > 256u) return false;
    return true;
}

bool rtChain(const MGLExpr *e, const char **fields, int *n, int cap,
             const MGLExpr **root) {
    if (!e || !fields || !n || !root) return false;
    if (e->kind == MGL_EXPR_VAR_REF) {
        *root = e;
        return true;
    }
    if (e->kind != MGL_EXPR_MEMBER || !e->u.member.field || !e->u.member.object)
        return false;
    if (!rtChain(e->u.member.object, fields, n, cap, root)) return false;
    if (*n >= cap) return false;
    fields[(*n)++] = e->u.member.field;
    return true;
}

bool rtExprUbo(const MGLTranslationUnit *tu, const MGLExpr *e, RtUboMem *out) {
    const char *fields[8];
    int nf = 0;
    const MGLExpr *root = nullptr;
    if (!rtChain(e, fields, &nf, 8, &root) || !root ||
        root->kind != MGL_EXPR_VAR_REF || !root->u.var_ref.name || nf < 1)
        return false;
    const char *inst = rtUboInstance(tu);
    if (inst) {
        if (std::strcmp(root->u.var_ref.name, inst) != 0) return false;
        return rtUboPath(tu, fields, nf, out);
    }
    const char *path[8];
    if (nf + 1 > 8) return false;
    path[0] = root->u.var_ref.name;
    for (int i = 0; i < nf; ++i) path[i + 1] = fields[i];
    return rtUboPath(tu, path, nf + 1, out);
}

bool rtUboKey(const MGLExpr *e, const MGLTranslationUnit *tu, char *buf,
              size_t cap) {
    const char *fields[8];
    int nf = 0;
    const MGLExpr *root = nullptr;
    if (!buf || cap < 2u || !rtChain(e, fields, &nf, 8, &root) || !root ||
        root->kind != MGL_EXPR_VAR_REF || !root->u.var_ref.name)
        return false;
    const char *inst = rtUboInstance(tu);
    buf[0] = '\0';
    size_t used = 0;
    auto add = [&](const char *part) -> bool {
        if (!part) return false;
        const size_t n = std::strlen(part);
        const bool dot = used != 0u;
        if (used + (dot ? 1u : 0u) + n + 1u > cap) return false;
        if (dot) buf[used++] = '.';
        std::memcpy(buf + used, part, n);
        used += n;
        buf[used] = '\0';
        return true;
    };
    if (!inst || std::strcmp(root->u.var_ref.name, inst) != 0) {
        if (!add(root->u.var_ref.name)) return false;
    }
    for (int i = 0; i < nf; ++i)
        if (!add(fields[i])) return false;
    return used > 0u;
}

std::vector<uint32_t> rtEmitUboMem(RtWalk &w, const char *key, const RtUboMem &mem) {
    std::vector<uint32_t> none;
    if (!w.plan || !key || mem.isArray || mem.cols < 1 || mem.rows < 1)
        return none;
    auto have = w.vals.find(key);
    if (have != w.vals.end()) return have->second;
    std::vector<uint32_t> ids;
    uint32_t hi = 0;
    for (int col = 0; col < mem.cols; ++col) {
        for (int row = 0; row < mem.rows; ++row) {
            const uint32_t byte =
                mem.offset + static_cast<uint32_t>(col * mem.stride + row * 4);
            if ((byte & 3u) != 0u || byte / 16u >= 16u) return none;
            RtSym s{};
            s.op = SYM_UBO;
            s.loc = static_cast<uint16_t>(byte / 16u);
            s.comp = static_cast<uint8_t>((byte & 15u) / 4u);
            s.c = static_cast<uint32_t>(mem.kind);
            w.plan->sym.push_back(s);
            ids.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            if (s.loc + 1u > hi) hi = s.loc + 1u;
        }
    }
    if (ids.empty()) return none;
    if (w.plan->uboCols < hi) w.plan->uboCols = hi;
    w.plan->uboLoad = true;
    w.vals[key] = ids;
    return ids;
}

bool rtExprNames(const MGLTranslationUnit *tu, const MGLExpr *e,
                 const char **path, int *n) {
    const char *fields[8];
    int nf = 0;
    const MGLExpr *root = nullptr;
    if (!path || !n || !rtChain(e, fields, &nf, 8, &root) || !root ||
        root->kind != MGL_EXPR_VAR_REF || !root->u.var_ref.name)
        return false;
    const char *inst = rtUboInstance(tu);
    if (inst) {
        if (std::strcmp(root->u.var_ref.name, inst) != 0 || nf < 1) return false;
        for (int i = 0; i < nf; ++i) path[i] = fields[i];
        *n = nf;
        return true;
    }
    if (nf + 1 > 8) return false;
    path[0] = root->u.var_ref.name;
    for (int i = 0; i < nf; ++i) path[i + 1] = fields[i];
    *n = nf + 1;
    return true;
}

bool rtMemberDecl(const MGLTranslationUnit *tu, const char *const *names, int n,
                  const MGLDecl **out) {
    const MGLDecl *block = rtUboBlock(tu);
    if (!block || !names || n < 1 || !out) return false;
    MGLDecl **members = block->struct_members;
    uint32_t count = block->struct_member_count;
    const MGLDecl *cur = nullptr;
    for (int i = 0; i < n; ++i) {
        cur = nullptr;
        for (uint32_t j = 0; j < count; ++j) {
            if (members[j] && members[j]->name && names[i] &&
                std::strcmp(members[j]->name, names[i]) == 0) {
                cur = members[j];
                break;
            }
        }
        if (!cur) return false;
        if (i + 1 == n) break;
        if (cur->array_count != 0u) return false;
        const MGLDecl *st = rtStructDef(tu, cur);
        if (!st || !st->struct_members) return false;
        members = st->struct_members;
        count = st->struct_member_count;
    }
    *out = cur;
    return true;
}

bool rtStructArrayField(const MGLTranslationUnit *tu, const MGLExpr *arrayExpr,
                        const char *fieldName, RtUboMem *arr, RtUboMem *field) {
    if (!tu || !arrayExpr || !fieldName || !arr || !field) return false;
    bool got = rtExprUbo(tu, arrayExpr, arr);
    if (!got && arrayExpr->kind == MGL_EXPR_VAR_REF &&
        arrayExpr->u.var_ref.name && !rtUboInstance(tu)) {
        const char *nm = arrayExpr->u.var_ref.name;
        got = rtUboPath(tu, &nm, 1, arr);
    }
    if (!got || !arr->isArray || !arr->isStruct) return false;
    const char *path[8];
    int n = 0;
    if (!rtExprNames(tu, arrayExpr, path, &n)) return false;
    const MGLDecl *mem = nullptr;
    if (!rtMemberDecl(tu, path, n, &mem)) return false;
    const MGLDecl *st = rtStructDef(tu, mem);
    if (!st || !st->struct_members) return false;
    bool found = false;
    if (!rtPathIn(tu, st->struct_members, st->struct_member_count, 0, &fieldName,
                  1, field, &found, nullptr))
        return false;
    return found && !field->isArray && !field->isStruct && field->cols >= 1;
}

std::vector<uint32_t> rtLoadUboName(RtWalk &w, const char *name) {
    std::vector<uint32_t> none;
    if (!w.gs || !w.plan || !name) return none;
    const MGLDecl *ubo = rtUboVec4(w.gsTU);
    if (ubo && ubo->struct_members[0]->name &&
        std::strcmp(name, ubo->struct_members[0]->name) == 0) {
        if (!w.plan->uboLoad) {
            for (int c = 0; c < 4; ++c) {
                RtSym s{};
                s.op = SYM_UBO;
                s.comp = static_cast<uint8_t>(c);
                w.plan->sym.push_back(s);
                w.plan->uboSym[c] =
                    static_cast<uint32_t>(w.plan->sym.size() - 1u);
            }
            w.plan->uboLoad = true;
        }
        return {w.plan->uboSym[0], w.plan->uboSym[1], w.plan->uboSym[2],
                w.plan->uboSym[3]};
    }
    const MGLDecl *mat = rtUboMat4(w.gsTU);
    if (mat && mat->struct_members[0]->name &&
        std::strcmp(name, mat->struct_members[0]->name) == 0) {
        auto have = w.vals.find(name);
        if (have != w.vals.end()) return have->second;
        std::vector<uint32_t> ids;
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                RtSym s{};
                s.op = SYM_UBO;
                s.loc = static_cast<uint16_t>(col);
                s.comp = static_cast<uint8_t>(row);
                w.plan->sym.push_back(s);
                ids.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            }
        }
        w.plan->uboLoad = true;
        w.plan->uboCols = 4u;
        w.vals[name] = ids;
        return ids;
    }
    RtUboMem mem;
    if (rtUboMultiMember(w.gsTU, name, &mem)) {
        auto have = w.vals.find(name);
        if (have != w.vals.end()) return have->second;
        std::vector<uint32_t> ids;
        uint32_t hi = 0;
        for (int col = 0; col < mem.cols; ++col) {
            for (int row = 0; row < mem.rows; ++row) {
                const uint32_t byte =
                    mem.offset +
                    static_cast<uint32_t>(col * mem.stride + row * 4);
                if ((byte & 3u) != 0u || byte / 16u >= 16u) return none;
                RtSym s{};
                s.op = SYM_UBO;
                s.loc = static_cast<uint16_t>(byte / 16u);
                s.comp = static_cast<uint8_t>((byte & 15u) / 4u);
                s.c = static_cast<uint32_t>(mem.kind);
                w.plan->sym.push_back(s);
                ids.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
                if (s.loc + 1u > hi) hi = s.loc + 1u;
            }
        }
        if (ids.empty()) return none;
        if (w.plan->uboCols < hi) w.plan->uboCols = hi;
        w.plan->uboLoad = true;
        w.vals[name] = ids;
        return ids;
    }
    return none;
}

uint32_t rtUboPushElem(RtWalk &w, const RtUboMem &mem, uint32_t index,
                       std::vector<uint32_t> *ids) {
    if (!w.plan || !ids || index >= mem.count) return 0;
    const uint32_t base = mem.offset + index * mem.elemStride;
    uint32_t hi = w.plan->uboCols;
    for (int col = 0; col < mem.cols; ++col) {
        for (int row = 0; row < mem.rows; ++row) {
            const uint32_t byte =
                base + static_cast<uint32_t>(col * mem.stride + row * 4);
            if ((byte & 3u) != 0u || byte / 16u >= 16u) return 0;
            RtSym s{};
            s.op = SYM_UBO;
            s.loc = static_cast<uint16_t>(byte / 16u);
            s.comp = static_cast<uint8_t>((byte & 15u) / 4u);
            s.c = static_cast<uint32_t>(mem.kind);
            w.plan->sym.push_back(s);
            ids->push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            if (s.loc + 1u > hi) hi = s.loc + 1u;
        }
    }
    if (ids->empty()) return 0;
    w.plan->uboCols = hi;
    w.plan->uboLoad = true;
    return hi;
}

bool rtImageBinding1(const RtWalk &w, const char *name) {
    if (!w.gsTU || !name) return false;
    for (uint32_t i = 0; i < w.gsTU->decl_count; ++i) {
        const MGLDecl *d = w.gsTU->decls[i];
        if (!d || !d->name || !d->type || std::strcmp(d->name, name) != 0)
            continue;
        if ((d->qualifiers & MGL_AST_Q_UNIFORM) == 0u) return false;
        if (d->type->base != MGL_AST_TYPE_IMAGE || !d->type->name) return false;
        if (std::strcmp(d->type->name, "image2D") != 0) return false;
        if (d->layout_binding != 1 || d->array_count != 0u) return false;
        if (!d->layout_image_format ||
            std::strcmp(d->layout_image_format, "rgba8") != 0)
            return false;
        return true;
    }
    return false;
}

bool rtSamplerBinding0(const RtWalk &w, const char *name) {
    if (!w.gsTU || !name) return false;
    for (uint32_t i = 0; i < w.gsTU->decl_count; ++i) {
        const MGLDecl *d = w.gsTU->decls[i];
        if (!d || !d->name || !d->type || std::strcmp(d->name, name) != 0)
            continue;
        if ((d->qualifiers & MGL_AST_Q_UNIFORM) == 0u) return false;
        if (d->type->base != MGL_AST_TYPE_SAMPLER || !d->type->name) return false;
        if (std::strcmp(d->type->name, "sampler2D") != 0) return false;
        if (d->layout_binding != 0 || d->array_count != 0u) return false;
        return true;
    }
    return false;
}

bool rtFourLits(const MeshRtPlan *plan, const std::vector<uint32_t> &v, float out[4]) {
    if (!plan || v.size() != 4u) return false;
    for (int i = 0; i < 4; ++i) {
        if (v[static_cast<size_t>(i)] >= plan->sym.size()) return false;
        const RtSym &s = plan->sym[v[static_cast<size_t>(i)]];
        if (s.op != SYM_LIT) return false;
        out[i] = s.lit;
    }
    return true;
}

bool rtIvec2Zero(const MGLExpr *e) {
    if (!e || e->kind != MGL_EXPR_CALL || !e->u.call.name ||
        std::strcmp(e->u.call.name, "ivec2") != 0)
        return false;
    if (e->u.call.arg_count == 1u) {
        int v = 0;
        return rtConstInt(e->u.call.args[0], &v) && v == 0;
    }
    if (e->u.call.arg_count == 2u) {
        int a = 1, b = 1;
        return rtConstInt(e->u.call.args[0], &a) &&
               rtConstInt(e->u.call.args[1], &b) && a == 0 && b == 0;
    }
    return false;
}

bool rtAtomicBinding0(const RtWalk &w, const char *name) {
    if (!w.gsTU || !name) return false;
    for (uint32_t i = 0; i < w.gsTU->decl_count; ++i) {
        const MGLDecl *d = w.gsTU->decls[i];
        if (!d || !d->name || !d->type || std::strcmp(d->name, name) != 0)
            continue;
        if ((d->qualifiers & MGL_AST_Q_UNIFORM) == 0u) return false;
        if (d->type->base != MGL_AST_TYPE_ATOMIC_UINT) return false;
        if (d->array_count != 0u) return false;
        if (d->layout_binding != 0) return false;
        if (d->layout_offset != -1 && d->layout_offset != 0) return false;
        return true;
    }
    return false;
}

bool rtGlinSlot(const RtWalk &w, const MGLExpr *index, int *slot) {
    int k = -1;
    if (!index) return false;
    if (index->kind == MGL_EXPR_LITERAL) {
        double raw = index->u.literal.value;
        k = static_cast<int>(raw);
        if (raw != static_cast<double>(k)) return false;
    } else if (index->kind == MGL_EXPR_VAR_REF && index->u.var_ref.name) {
        if (std::strcmp(index->u.var_ref.name, "gl_InvocationID") == 0) {
            *slot = -1;
            return true;
        }
        bool found = false;
        for (int d = w.ivDepth - 1; d >= 0; --d) {
            if (w.ivName[d] &&
                std::strcmp(index->u.var_ref.name, w.ivName[d]) == 0) {
                k = w.ivVal[d];
                found = true;
                break;
            }
        }
        if (!found) return false;
    } else {
        return false;
    }
    if (k < 0 || static_cast<uint32_t>(k) >= w.inVerts) return false;
    *slot = k;
    return true;
}

bool rtGlinIndex(const RtWalk &w, const MGLExpr *ix, int *slot) {
    if (!ix || ix->kind != MGL_EXPR_INDEX || !ix->u.index.object || !ix->u.index.index)
        return false;
    if (ix->u.index.object->kind != MGL_EXPR_VAR_REF || !ix->u.index.object->u.var_ref.name ||
        std::strcmp(ix->u.index.object->u.var_ref.name, "gl_in") != 0)
        return false;
    return rtGlinSlot(w, ix->u.index.index, slot);
}

bool rtGlin(const RtWalk &w, const MGLExpr *e, int *slot, int *comp) {
    if (!e || e->kind != MGL_EXPR_MEMBER || !e->u.member.field || !e->u.member.object)
        return false;
    const int c = rtSwiz(e->u.member.field[0]);
    if (c < 0 || e->u.member.field[1] != '\0') return false;
    const MGLExpr *pos = e->u.member.object;
    if (pos->kind != MGL_EXPR_MEMBER || !pos->u.member.field ||
        std::strcmp(pos->u.member.field, "gl_Position") != 0 || !pos->u.member.object)
        return false;
    if (!rtGlinIndex(w, pos->u.member.object, slot)) return false;
    *comp = c;
    return true;
}

/* gl_in[k].gl_Position as a vec4, so .xy and a full copy both work. */
bool rtGlinVec(const RtWalk &w, const MGLExpr *e, int *slot) {
    if (!e || e->kind != MGL_EXPR_MEMBER || !e->u.member.field || !e->u.member.object)
        return false;
    if (std::strcmp(e->u.member.field, "gl_Position") != 0) return false;
    return rtGlinIndex(w, e->u.member.object, slot);
}

uint32_t rtInPos(RtWalk &w, int slot, int comp) {
    RtSym s{};
    s.op = SYM_INPOS;
    /* Negative slot is gl_in[gl_InvocationID]. */
    s.loc = slot < 0 ? static_cast<uint16_t>(0xFFFFu)
                     : static_cast<uint16_t>(slot);
    s.comp = static_cast<uint8_t>(comp);
    w.plan->sym.push_back(s);
    return static_cast<uint32_t>(w.plan->sym.size() - 1u);
}

uint32_t rtOp2(RtWalk &w, uint8_t op, uint32_t a, uint32_t b) {
    RtSym s{};
    s.op = op;
    s.a = a;
    s.b = b;
    w.plan->sym.push_back(s);
    return static_cast<uint32_t>(w.plan->sym.size() - 1u);
}

uint32_t rtSel(RtWalk &w, uint32_t cond, uint32_t t, uint32_t f) {
    RtSym s{};
    s.op = SYM_SEL;
    s.a = cond;
    s.b = t;
    s.c = f;
    w.plan->sym.push_back(s);
    return static_cast<uint32_t>(w.plan->sym.size() - 1u);
}

uint32_t rtMatAt(const std::vector<uint32_t> &m, int n, int col, int row) {
    return m[static_cast<size_t>(col * n + row)];
}

uint32_t rtDet2(RtWalk &w, const std::vector<uint32_t> &m, int n, int c0, int c1,
               int r0, int r1) {
    const uint32_t a = rtMatAt(m, n, c0, r0);
    const uint32_t b = rtMatAt(m, n, c1, r0);
    const uint32_t c = rtMatAt(m, n, c0, r1);
    const uint32_t d = rtMatAt(m, n, c1, r1);
    return rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, a, d), rtOp2(w, SYM_MUL, b, c));
}

uint32_t rtDet3(RtWalk &w, const std::vector<uint32_t> &m, int n, int c0, int c1,
               int c2, int r0, int r1, int r2) {
    const uint32_t a = rtMatAt(m, n, c0, r0);
    const uint32_t b = rtMatAt(m, n, c1, r0);
    const uint32_t c = rtMatAt(m, n, c2, r0);
    const uint32_t d = rtMatAt(m, n, c0, r1);
    const uint32_t e = rtMatAt(m, n, c1, r1);
    const uint32_t f = rtMatAt(m, n, c2, r1);
    const uint32_t g = rtMatAt(m, n, c0, r2);
    const uint32_t h = rtMatAt(m, n, c1, r2);
    const uint32_t i = rtMatAt(m, n, c2, r2);
    const uint32_t t1 =
        rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, e, i), rtOp2(w, SYM_MUL, f, h));
    const uint32_t t2 =
        rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, d, i), rtOp2(w, SYM_MUL, f, g));
    const uint32_t t3 =
        rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, d, h), rtOp2(w, SYM_MUL, e, g));
    const uint32_t acc =
        rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, a, t1), rtOp2(w, SYM_MUL, b, t2));
    return rtOp2(w, SYM_ADD, acc, rtOp2(w, SYM_MUL, c, t3));
}

uint32_t rtDetSquare(RtWalk &w, const std::vector<uint32_t> &m) {
    if (m.size() == 9u) return rtDet3(w, m, 3, 0, 1, 2, 0, 1, 2);
    const uint32_t acc = rtOp2(
        w, SYM_MUL, rtMatAt(m, 4, 0, 0), rtDet3(w, m, 4, 1, 2, 3, 1, 2, 3));
    const uint32_t s1 = rtOp2(
        w, SYM_SUB, acc,
        rtOp2(w, SYM_MUL, rtMatAt(m, 4, 0, 1), rtDet3(w, m, 4, 1, 2, 3, 0, 2, 3)));
    const uint32_t s2 = rtOp2(
        w, SYM_ADD, s1,
        rtOp2(w, SYM_MUL, rtMatAt(m, 4, 0, 2), rtDet3(w, m, 4, 1, 2, 3, 0, 1, 3)));
    return rtOp2(
        w, SYM_SUB, s2,
        rtOp2(w, SYM_MUL, rtMatAt(m, 4, 0, 3), rtDet3(w, m, 4, 1, 2, 3, 0, 1, 2)));
}

std::vector<uint32_t> rtInverseSquare(RtWalk &w, const std::vector<uint32_t> &m) {
    const int n = m.size() == 9u ? 3 : m.size() == 16u ? 4 : 0;
    std::vector<uint32_t> none;
    if (n == 0) return none;
    const uint32_t invDet =
        rtOp2(w, SYM_DIV, rtLit(w.plan, 1.f), rtDetSquare(w, m));
    std::vector<uint32_t> out(static_cast<size_t>(n * n));
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            int cs[3], rs[3];
            int kc = 0, kr = 0;
            for (int k = 0; k < n; ++k) {
                if (k != row) cs[kc++] = k;
                if (k != col) rs[kr++] = k;
            }
            uint32_t minor = n == 3 ? rtDet2(w, m, n, cs[0], cs[1], rs[0], rs[1])
                                    : rtDet3(w, m, n, cs[0], cs[1], cs[2], rs[0],
                                             rs[1], rs[2]);
            if (((row + col) & 1) != 0)
                minor = rtOp2(w, SYM_SUB, rtLit(w.plan, 0.f), minor);
            out[static_cast<size_t>(col * n + row)] =
                rtOp2(w, SYM_MUL, minor, invDet);
        }
    }
    return out;
}

bool rtBroadcast(std::vector<uint32_t> *v, size_t n) {
    if (!v || v->empty() || n == 0u || n > 4u) return false;
    if (v->size() == n) return true;
    if (v->size() != 1u) return false;
    const uint32_t scalar = (*v)[0];
    v->assign(n, scalar);
    return true;
}

uint32_t rtAbs1(RtWalk &w, uint32_t id) {
    const uint32_t z = rtLit(w.plan, 0.f);
    return rtSel(w, rtOp2(w, SYM_LT, id, z), rtOp2(w, SYM_SUB, z, id), id);
}

uint32_t rtMin1(RtWalk &w, uint32_t a, uint32_t b) {
    return rtSel(w, rtOp2(w, SYM_LT, a, b), a, b);
}

uint32_t rtMax1(RtWalk &w, uint32_t a, uint32_t b) {
    return rtSel(w, rtOp2(w, SYM_GT, a, b), a, b);
}

uint32_t rtSqrt1(RtWalk &w, uint32_t id) {
    RtSym s{};
    s.op = SYM_SQRT;
    s.a = id;
    w.plan->sym.push_back(s);
    return static_cast<uint32_t>(w.plan->sym.size() - 1u);
}

uint32_t rtFloor1(RtWalk &w, uint32_t id) {
    RtSym s{};
    s.op = SYM_FLOOR;
    s.a = id;
    w.plan->sym.push_back(s);
    return static_cast<uint32_t>(w.plan->sym.size() - 1u);
}

uint32_t rtAir1(RtWalk &w, uint8_t op, uint32_t id) {
    RtSym s{};
    s.op = op;
    s.a = id;
    w.plan->sym.push_back(s);
    return static_cast<uint32_t>(w.plan->sym.size() - 1u);
}

const char *rtAirUnaryFn(uint8_t op) {
    if (op == SYM_SIN) return "air.fast_sin.f32";
    if (op == SYM_COS) return "air.fast_cos.f32";
    if (op == SYM_TAN) return "air.fast_tan.f32";
    if (op == SYM_EXP) return "air.fast_exp.f32";
    if (op == SYM_EXP2) return "air.fast_exp2.f32";
    if (op == SYM_LOG) return "air.fast_log.f32";
    if (op == SYM_LOG2) return "air.fast_log2.f32";
    if (op == SYM_ASIN) return "air.fast_asin.f32";
    if (op == SYM_ACOS) return "air.fast_acos.f32";
    if (op == SYM_ATAN) return "air.fast_atan.f32";
    return nullptr;
}

uint8_t rtAirUnaryOp(const char *name) {
    if (std::strcmp(name, "sin") == 0) return SYM_SIN;
    if (std::strcmp(name, "cos") == 0) return SYM_COS;
    if (std::strcmp(name, "tan") == 0) return SYM_TAN;
    if (std::strcmp(name, "exp") == 0) return SYM_EXP;
    if (std::strcmp(name, "exp2") == 0) return SYM_EXP2;
    if (std::strcmp(name, "log") == 0) return SYM_LOG;
    if (std::strcmp(name, "log2") == 0) return SYM_LOG2;
    if (std::strcmp(name, "asin") == 0) return SYM_ASIN;
    if (std::strcmp(name, "acos") == 0) return SYM_ACOS;
    if (std::strcmp(name, "atan") == 0) return SYM_ATAN;
    return 0;
}

uint32_t rtHyper1(RtWalk &w, const char *name, uint32_t x) {
    const uint32_t one = rtLit(w.plan, 1.f);
    const uint32_t half = rtLit(w.plan, 0.5f);
    const uint32_t neg = rtOp2(w, SYM_SUB, rtLit(w.plan, 0.f), x);
    if (std::strcmp(name, "sinh") == 0 || std::strcmp(name, "cosh") == 0 ||
        std::strcmp(name, "tanh") == 0) {
        const uint32_t ep = rtAir1(w, SYM_EXP, x);
        const uint32_t en = rtAir1(w, SYM_EXP, neg);
        const uint32_t diff = rtOp2(w, SYM_SUB, ep, en);
        const uint32_t sum = rtOp2(w, SYM_ADD, ep, en);
        if (std::strcmp(name, "sinh") == 0)
            return rtOp2(w, SYM_MUL, diff, half);
        if (std::strcmp(name, "cosh") == 0)
            return rtOp2(w, SYM_MUL, sum, half);
        return rtOp2(w, SYM_DIV, diff, sum);
    }
    const uint32_t xx = rtOp2(w, SYM_MUL, x, x);
    if (std::strcmp(name, "asinh") == 0) {
        const uint32_t root = rtSqrt1(w, rtOp2(w, SYM_ADD, xx, one));
        return rtAir1(w, SYM_LOG, rtOp2(w, SYM_ADD, x, root));
    }
    if (std::strcmp(name, "acosh") == 0) {
        const uint32_t root = rtSqrt1(w, rtOp2(w, SYM_SUB, xx, one));
        return rtAir1(w, SYM_LOG, rtOp2(w, SYM_ADD, x, root));
    }
    const uint32_t num = rtOp2(w, SYM_ADD, one, x);
    const uint32_t den = rtOp2(w, SYM_SUB, one, x);
    return rtOp2(w, SYM_MUL, rtAir1(w, SYM_LOG, rtOp2(w, SYM_DIV, num, den)),
                 half);
}

uint32_t rtSign1(RtWalk &w, uint32_t id) {
    const uint32_t z = rtLit(w.plan, 0.f);
    const uint32_t one = rtLit(w.plan, 1.f);
    const uint32_t neg = rtLit(w.plan, -1.f);
    return rtSel(w, rtOp2(w, SYM_GT, id, z), one,
                 rtSel(w, rtOp2(w, SYM_LT, id, z), neg, z));
}

uint32_t rtLengthOf(RtWalk &w, const std::vector<uint32_t> &a) {
    uint32_t acc = rtOp2(w, SYM_MUL, a[0], a[0]);
    for (size_t i = 1; i < a.size(); ++i)
        acc = rtOp2(w, SYM_ADD, acc, rtOp2(w, SYM_MUL, a[i], a[i]));
    return rtSqrt1(w, acc);
}

bool rtIsBoolId(const MeshRtPlan *plan, uint32_t id, int depth) {
    if (!plan || id >= plan->sym.size() || depth > 8) return false;
    const RtSym &s = plan->sym[id];
    if (s.op == SYM_EQ || s.op == SYM_NE || s.op == SYM_LT || s.op == SYM_LE ||
        s.op == SYM_GT || s.op == SYM_GE || s.op == SYM_LOR || s.op == SYM_LAND ||
        s.op == SYM_LNOT)
        return true;
    if (s.op == SYM_UBO && s.c == 3u) return true;
    if (s.op == SYM_SEL)
        return rtIsBoolId(plan, s.b, depth + 1) && rtIsBoolId(plan, s.c, depth + 1);
    return false;
}

/* GLSL vector relational functions. Operators stay scalar-only. */
uint8_t rtRelOp(const char *name) {
    if (std::strcmp(name, "lessThan") == 0) return SYM_LT;
    if (std::strcmp(name, "lessThanEqual") == 0) return SYM_LE;
    if (std::strcmp(name, "greaterThan") == 0) return SYM_GT;
    if (std::strcmp(name, "greaterThanEqual") == 0) return SYM_GE;
    if (std::strcmp(name, "equal") == 0) return SYM_EQ;
    if (std::strcmp(name, "notEqual") == 0) return SYM_NE;
    return 0;
}

std::vector<uint32_t> rtEval(RtWalk &w, const MGLExpr *e) {
    std::vector<uint32_t> none;
    if (!e) return none;
    int gc = 0;
    int gslot = 0;
    if (w.gs && rtGlin(w, e, &gslot, &gc)) {
        if (!w.plan->hasGlPos || gc < 0 || gc > 3) return none;
        return {rtInPos(w, gslot, gc)};
    }
    if (w.gs && rtGlinVec(w, e, &gslot)) {
        if (!w.plan->hasGlPos) return none;
        return {rtInPos(w, gslot, 0), rtInPos(w, gslot, 1),
                rtInPos(w, gslot, 2), rtInPos(w, gslot, 3)};
    }
    if (e->kind == MGL_EXPR_UNARY && e->u.unary.op == MGL_OP_NOT &&
        e->u.unary.operand) {
        std::vector<uint32_t> a = rtEval(w, e->u.unary.operand);
        if (a.size() != 1u) return none;
        RtSym s{};
        s.op = SYM_LNOT;
        s.a = a[0];
        w.plan->sym.push_back(s);
        return {static_cast<uint32_t>(w.plan->sym.size() - 1u)};
    }
    if (e->kind == MGL_EXPR_LITERAL) {
        return {rtLit(w.plan, static_cast<float>(e->u.literal.value))};
    }
    if (e->kind == MGL_EXPR_UNARY && e->u.unary.op == MGL_OP_SUB) {
        std::vector<uint32_t> a = rtEval(w, e->u.unary.operand);
        if (a.empty()) return none;
        std::vector<uint32_t> out;
        uint32_t z = rtLit(w.plan, 0.f);
        for (uint32_t id : a) {
            RtSym s{};
            s.op = SYM_SUB;
            s.a = z;
            s.b = id;
            w.plan->sym.push_back(s);
            out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
        }
        return out;
    }
    if (e->kind == MGL_EXPR_VAR_REF && e->u.var_ref.name) {
        auto it = w.vals.find(e->u.var_ref.name);
        if (it != w.vals.end()) return it->second;
        if (std::strcmp(e->u.var_ref.name, "gl_InstanceID") == 0) {
            RtSym s{};
            s.op = SYM_INST;
            w.plan->sym.push_back(s);
            return {static_cast<uint32_t>(w.plan->sym.size() - 1u)};
        }
        if (std::strcmp(e->u.var_ref.name, "gl_BaseInstance") == 0) {
            RtSym s{};
            s.op = SYM_BASE;
            w.plan->sym.push_back(s);
            return {static_cast<uint32_t>(w.plan->sym.size() - 1u)};
        }
        if (std::strcmp(e->u.var_ref.name, "gl_VertexID") == 0) {
            RtSym s{};
            s.op = SYM_VID;
            w.plan->sym.push_back(s);
            return {static_cast<uint32_t>(w.plan->sym.size() - 1u)};
        }
        if (w.gs && std::strcmp(e->u.var_ref.name, "gl_InvocationID") == 0) {
            RtSym s{};
            s.op = SYM_INVOC;
            w.plan->sym.push_back(s);
            return {static_cast<uint32_t>(w.plan->sym.size() - 1u)};
        }
        if (w.gs && std::strcmp(e->u.var_ref.name, "gl_PrimitiveIDIn") == 0) {
            RtSym s{};
            s.op = SYM_PRIMIN;
            w.plan->sym.push_back(s);
            return {static_cast<uint32_t>(w.plan->sym.size() - 1u)};
        }
        if (w.gs && std::strcmp(e->u.var_ref.name, "gl_Layer") == 0)
            return {w.hasLayer ? w.layer : rtLit(w.plan, 0.f)};
        if (w.gs && std::strcmp(e->u.var_ref.name, "gl_ViewportIndex") == 0)
            return {w.hasViewport ? w.viewport : rtLit(w.plan, 0.f)};
        if (w.gs && std::strcmp(e->u.var_ref.name, "gl_PrimitiveID") == 0)
            return {w.hasPrim ? w.primOut : rtLit(w.plan, 0.f)};
        if (w.gs) {
            std::vector<uint32_t> ubo = rtLoadUboName(w, e->u.var_ref.name);
            if (!ubo.empty()) return ubo;
        }
        if (!w.gs) {
            auto at = w.attribs.find(e->u.var_ref.name);
            if (at != w.attribs.end()) return at->second;
        }
        return none;
    }
    if (e->kind == MGL_EXPR_INDEX && e->u.index.object && e->u.index.index) {
        const MGLExpr *obj = e->u.index.object;
        const char *iname = nullptr;
        if (obj->kind == MGL_EXPR_VAR_REF)
            iname = obj->u.var_ref.name;
        else if (w.gs && obj->kind == MGL_EXPR_MEMBER && obj->u.member.object &&
                 obj->u.member.object->kind == MGL_EXPR_VAR_REF &&
                 obj->u.member.object->u.var_ref.name && obj->u.member.field) {
            const char *inst = rtUboInstance(w.gsTU);
            if (inst &&
                std::strcmp(obj->u.member.object->u.var_ref.name, inst) == 0)
                iname = obj->u.member.field;
        }
        if (iname) {
        auto vs = w.vsOut.find(iname);
        if (vs != w.vsOut.end()) {
            int slot = 0;
            if (!rtGlinSlot(w, e->u.index.index, &slot) || vs->second.empty())
                return none;
            std::vector<uint32_t> out;
            for (uint32_t id : vs->second) {
                RtSym s{};
                s.op = SYM_ATSLOT;
                s.loc = static_cast<uint16_t>(slot);
                s.a = id;
                w.plan->sym.push_back(s);
                out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            }
            return out;
        }
        if (w.gs) {
            RtUboMem arr;
            if (rtUboFind(w.gsTU, iname, &arr) && arr.isArray) {
                int ix = 0;
                if (rtConstInt(e->u.index.index, &ix)) {
                    if (ix < 0 || static_cast<uint32_t>(ix) >= arr.count)
                        return none;
                    std::vector<uint32_t> ids;
                    if (rtUboPushElem(w, arr, static_cast<uint32_t>(ix), &ids) == 0u)
                        return none;
                    return ids;
                }
                std::vector<std::vector<uint32_t>> elems(arr.count);
                for (uint32_t i = 0; i < arr.count; ++i) {
                    if (rtUboPushElem(w, arr, i, &elems[i]) == 0u) return none;
                }
                std::vector<uint32_t> idx = rtEval(w, e->u.index.index);
                if (idx.size() != 1u || elems[0].empty()) return none;
                std::vector<uint32_t> picked;
                for (size_t c = 0; c < elems[0].size(); ++c) {
                    uint32_t acc = elems[arr.count - 1u][c];
                    for (int i = static_cast<int>(arr.count) - 2; i >= 0; --i) {
                        const uint32_t eq = rtOp2(
                            w, SYM_EQ, idx[0], rtLit(w.plan, static_cast<float>(i)));
                        acc = rtSel(w, eq, elems[static_cast<size_t>(i)][c], acc);
                    }
                    picked.push_back(acc);
                }
                return picked;
            }
            const MGLDecl *matDecl = rtUboMat4(w.gsTU);
            RtUboMem mem;
            const bool multiMat =
                rtUboMultiMember(w.gsTU, iname, &mem) && mem.cols == mem.rows &&
                (mem.cols == 3 || mem.cols == 4);
            int col = 0;
            if (multiMat ||
                (matDecl && matDecl->struct_members[0]->name &&
                 std::strcmp(iname, matDecl->struct_members[0]->name) == 0)) {
                std::vector<uint32_t> mat = rtEval(w, e->u.index.object);
                if (mat.size() != 9u && mat.size() != 16u) return none;
                const int n = mat.size() == 9u ? 3 : 4;
                if (rtConstInt(e->u.index.index, &col)) {
                    if (col < 0 || col >= n) return none;
                    const size_t base = static_cast<size_t>(col * n);
                    std::vector<uint32_t> column;
                    for (int row = 0; row < n; ++row)
                        column.push_back(mat[base + static_cast<size_t>(row)]);
                    return column;
                }
                std::vector<uint32_t> idx = rtEval(w, e->u.index.index);
                if (idx.size() != 1u) return none;
                std::vector<uint32_t> picked;
                for (int row = 0; row < n; ++row) {
                    uint32_t acc = mat[static_cast<size_t>((n - 1) * n + row)];
                    for (int c = n - 2; c >= 0; --c) {
                        const uint32_t eq = rtOp2(
                            w, SYM_EQ, idx[0],
                            rtLit(w.plan, static_cast<float>(c)));
                        acc = rtSel(w, eq,
                                    mat[static_cast<size_t>(c * n + row)], acc);
                    }
                    picked.push_back(acc);
                }
                return picked;
            }
        }
        if (e->u.index.index->kind == MGL_EXPR_LITERAL &&
            e->u.index.index->u.literal.value == 0.0) {
            auto it = w.vals.find(iname);
            if (it == w.vals.end()) return none;
            return it->second;
        }
        } else if (w.gs) {
            RtUboMem arr;
            if (rtExprUbo(w.gsTU, obj, &arr) && arr.isArray) {
                int ix = 0;
                if (rtConstInt(e->u.index.index, &ix)) {
                    if (ix < 0 || static_cast<uint32_t>(ix) >= arr.count)
                        return none;
                    std::vector<uint32_t> ids;
                    if (rtUboPushElem(w, arr, static_cast<uint32_t>(ix), &ids) == 0u)
                        return none;
                    return ids;
                }
                std::vector<std::vector<uint32_t>> elems(arr.count);
                for (uint32_t i = 0; i < arr.count; ++i) {
                    if (rtUboPushElem(w, arr, i, &elems[i]) == 0u) return none;
                }
                std::vector<uint32_t> idx = rtEval(w, e->u.index.index);
                if (idx.size() != 1u || elems[0].empty()) return none;
                std::vector<uint32_t> picked;
                for (size_t c = 0; c < elems[0].size(); ++c) {
                    uint32_t acc = elems[arr.count - 1u][c];
                    for (int i = static_cast<int>(arr.count) - 2; i >= 0; --i) {
                        const uint32_t eq = rtOp2(
                            w, SYM_EQ, idx[0], rtLit(w.plan, static_cast<float>(i)));
                        acc = rtSel(w, eq, elems[static_cast<size_t>(i)][c], acc);
                    }
                    picked.push_back(acc);
                }
                return picked;
            }
        }
    }
    if (w.gs && e->kind == MGL_EXPR_MEMBER) {
        if (e->u.member.object && e->u.member.object->kind == MGL_EXPR_INDEX &&
            e->u.member.field && e->u.member.object->u.index.object &&
            e->u.member.object->u.index.index) {
            RtUboMem arr, field;
            if (rtStructArrayField(w.gsTU, e->u.member.object->u.index.object,
                                   e->u.member.field, &arr, &field)) {
                auto emitElem = [&](uint32_t index) {
                    std::vector<uint32_t> none;
                    if (index >= arr.count) return none;
                    RtUboMem mem = field;
                    mem.offset = arr.offset + index * arr.elemStride + field.offset;
                    mem.isArray = false;
                    mem.isStruct = false;
                    char key[96];
                    std::snprintf(key, sizeof(key), "sa%u.%u.%s", arr.offset,
                                  index, e->u.member.field);
                    return rtEmitUboMem(w, key, mem);
                };
                int ix = 0;
                if (rtConstInt(e->u.member.object->u.index.index, &ix)) {
                    if (ix < 0) return none;
                    std::vector<uint32_t> ids = emitElem(static_cast<uint32_t>(ix));
                    if (ids.empty()) return none;
                    return ids;
                }
                std::vector<std::vector<uint32_t>> elems(arr.count);
                for (uint32_t i = 0; i < arr.count; ++i) {
                    elems[i] = emitElem(i);
                    if (elems[i].empty()) return none;
                }
                std::vector<uint32_t> idx =
                    rtEval(w, e->u.member.object->u.index.index);
                if (idx.size() != 1u) return none;
                std::vector<uint32_t> picked;
                for (size_t c = 0; c < elems[0].size(); ++c) {
                    uint32_t acc = elems[arr.count - 1u][c];
                    for (int i = static_cast<int>(arr.count) - 2; i >= 0; --i) {
                        const uint32_t eq = rtOp2(
                            w, SYM_EQ, idx[0], rtLit(w.plan, static_cast<float>(i)));
                        acc = rtSel(w, eq, elems[static_cast<size_t>(i)][c], acc);
                    }
                    picked.push_back(acc);
                }
                return picked;
            }
        }
        RtUboMem mem;
        char key[96];
        if (rtExprUbo(w.gsTU, e, &mem) && !mem.isArray &&
            rtUboKey(e, w.gsTU, key, sizeof(key))) {
            std::vector<uint32_t> ids = rtEmitUboMem(w, key, mem);
            if (!ids.empty()) return ids;
            return none;
        }
    }
    if (w.gs && e->kind == MGL_EXPR_MEMBER && e->u.member.object &&
        e->u.member.object->kind == MGL_EXPR_VAR_REF &&
        e->u.member.object->u.var_ref.name && e->u.member.field) {
        const char *inst = rtUboInstance(w.gsTU);
        if (inst &&
            std::strcmp(e->u.member.object->u.var_ref.name, inst) == 0) {
            std::vector<uint32_t> ubo = rtLoadUboName(w, e->u.member.field);
            if (!ubo.empty()) return ubo;
            return none;
        }
        const MGLDecl *block = rtOneSsbo(w.gsTU);
        if (block &&
            std::strcmp(e->u.member.object->u.var_ref.name, block->name) == 0 &&
            std::strcmp(e->u.member.field, block->struct_members[0]->name) == 0) {
            if (!w.plan->ssboLoad) {
                for (int c = 0; c < 4; ++c) {
                    RtSym s{};
                    s.op = SYM_SSBO;
                    s.comp = static_cast<uint8_t>(c);
                    w.plan->sym.push_back(s);
                    w.plan->ssboSym[c] =
                        static_cast<uint32_t>(w.plan->sym.size() - 1u);
                }
                w.plan->ssboLoad = true;
            }
            return {w.plan->ssboSym[0], w.plan->ssboSym[1],
                    w.plan->ssboSym[2], w.plan->ssboSym[3]};
        }
    }
    if (w.gs && e->kind == MGL_EXPR_INDEX && e->u.index.object &&
        e->u.index.object->kind == MGL_EXPR_MEMBER && e->u.index.index &&
        e->u.index.object->u.member.object &&
        e->u.index.object->u.member.object->kind == MGL_EXPR_VAR_REF &&
        e->u.index.object->u.member.object->u.var_ref.name &&
        e->u.index.object->u.member.field) {
        const MGLDecl *tail = rtSsboTail(w.gsTU);
        int idx = 1;
        if (tail &&
            std::strcmp(e->u.index.object->u.member.object->u.var_ref.name,
                        tail->name) == 0 &&
            std::strcmp(e->u.index.object->u.member.field,
                        tail->struct_members[1]->name) == 0 &&
            rtConstInt(e->u.index.index, &idx) && idx == 0) {
            if (w.plan->ssboLoad && w.plan->ssboBinding != 1u) return none;
            if (!w.plan->ssboLoad) {
                for (int c = 0; c < 4; ++c) {
                    RtSym s{};
                    s.op = SYM_SSBO;
                    s.comp = static_cast<uint8_t>(c);
                    w.plan->sym.push_back(s);
                    w.plan->ssboSym[c] =
                        static_cast<uint32_t>(w.plan->sym.size() - 1u);
                }
                w.plan->ssboLoad = true;
                w.plan->ssboLoadOff = 16u;
                w.plan->ssboBinding = 1u;
            }
            return {w.plan->ssboSym[0], w.plan->ssboSym[1],
                    w.plan->ssboSym[2], w.plan->ssboSym[3]};
        }
    }
    if (e->kind == MGL_EXPR_MEMBER && e->u.member.object && e->u.member.field) {
        std::vector<uint32_t> base = rtEval(w, e->u.member.object);
        if (base.empty()) return none;
        const char *f = e->u.member.field;
        std::vector<uint32_t> out;
        for (const char *p = f; *p; ++p) {
            int c = rtSwiz(*p);
            if (c < 0 || static_cast<size_t>(c) >= base.size()) return none;
            out.push_back(base[static_cast<size_t>(c)]);
        }
        return out.empty() ? none : out;
    }
    if (e->kind == MGL_EXPR_BINARY && e->u.binary.lhs && e->u.binary.rhs) {
        std::vector<uint32_t> L = rtEval(w, e->u.binary.lhs);
        std::vector<uint32_t> R = rtEval(w, e->u.binary.rhs);
        if (L.empty() || R.empty()) return none;
        uint8_t op = 0;
        if (e->u.binary.op == MGL_OP_ADD) op = SYM_ADD;
        else if (e->u.binary.op == MGL_OP_SUB) op = SYM_SUB;
        else if (e->u.binary.op == MGL_OP_MUL) op = SYM_MUL;
        else if (e->u.binary.op == MGL_OP_DIV) op = SYM_DIV;
        else if (e->u.binary.op == MGL_OP_EQ) op = SYM_EQ;
        else if (e->u.binary.op == MGL_OP_NE) op = SYM_NE;
        else if (e->u.binary.op == MGL_OP_LT) op = SYM_LT;
        else if (e->u.binary.op == MGL_OP_LE) op = SYM_LE;
        else if (e->u.binary.op == MGL_OP_GT) op = SYM_GT;
        else if (e->u.binary.op == MGL_OP_GE) op = SYM_GE;
        else if (e->u.binary.op == MGL_OP_LOR) op = SYM_LOR;
        else if (e->u.binary.op == MGL_OP_LAND) op = SYM_LAND;
        else return none;
        if (op == SYM_MUL && L.size() == 16u && R.size() == 4u) {
            std::vector<uint32_t> out;
            for (int row = 0; row < 4; ++row) {
                uint32_t acc = rtOp2(w, SYM_MUL, L[static_cast<size_t>(row)], R[0]);
                for (int col = 1; col < 4; ++col)
                    acc = rtOp2(w, SYM_ADD, acc,
                                rtOp2(w, SYM_MUL,
                                      L[static_cast<size_t>(col * 4 + row)],
                                      R[static_cast<size_t>(col)]));
                out.push_back(acc);
            }
            return out;
        }
        if (op == SYM_MUL && L.size() == 16u && R.size() == 16u) {
            std::vector<uint32_t> out;
            for (int col = 0; col < 4; ++col) {
                const size_t base = static_cast<size_t>(col) * 4u;
                for (int row = 0; row < 4; ++row) {
                    uint32_t acc = rtOp2(w, SYM_MUL, L[static_cast<size_t>(row)],
                                         R[base]);
                    for (int k = 1; k < 4; ++k)
                        acc = rtOp2(
                            w, SYM_ADD, acc,
                            rtOp2(w, SYM_MUL, L[static_cast<size_t>(k * 4 + row)],
                                  R[base + static_cast<size_t>(k)]));
                    out.push_back(acc);
                }
            }
            return out;
        }
        if (op == SYM_MUL && L.size() == 9u && R.size() == 3u) {
            std::vector<uint32_t> out;
            for (int row = 0; row < 3; ++row) {
                uint32_t acc = rtOp2(w, SYM_MUL, L[static_cast<size_t>(row)], R[0]);
                for (int col = 1; col < 3; ++col)
                    acc = rtOp2(w, SYM_ADD, acc,
                                rtOp2(w, SYM_MUL,
                                      L[static_cast<size_t>(col * 3 + row)],
                                      R[static_cast<size_t>(col)]));
                out.push_back(acc);
            }
            return out;
        }
        if (op == SYM_MUL && L.size() == 9u && R.size() == 9u) {
            std::vector<uint32_t> out;
            for (int col = 0; col < 3; ++col) {
                const size_t base = static_cast<size_t>(col) * 3u;
                for (int row = 0; row < 3; ++row) {
                    uint32_t acc = rtOp2(w, SYM_MUL, L[static_cast<size_t>(row)],
                                         R[base]);
                    for (int k = 1; k < 3; ++k)
                        acc = rtOp2(
                            w, SYM_ADD, acc,
                            rtOp2(w, SYM_MUL, L[static_cast<size_t>(k * 3 + row)],
                                  R[base + static_cast<size_t>(k)]));
                    out.push_back(acc);
                }
            }
            return out;
        }
        if (op == SYM_MUL && L.size() == 3u && R.size() == 9u) {
            std::vector<uint32_t> out;
            for (int col = 0; col < 3; ++col) {
                uint32_t acc =
                    rtOp2(w, SYM_MUL, L[0], R[static_cast<size_t>(col * 3)]);
                for (int row = 1; row < 3; ++row)
                    acc = rtOp2(w, SYM_ADD, acc,
                                rtOp2(w, SYM_MUL, L[static_cast<size_t>(row)],
                                      R[static_cast<size_t>(col * 3 + row)]));
                out.push_back(acc);
            }
            return out;
        }
        if (op == SYM_MUL && L.size() == 4u && R.size() == 16u) {
            std::vector<uint32_t> out;
            for (int col = 0; col < 4; ++col) {
                uint32_t acc =
                    rtOp2(w, SYM_MUL, L[0], R[static_cast<size_t>(col * 4)]);
                for (int row = 1; row < 4; ++row)
                    acc = rtOp2(w, SYM_ADD, acc,
                                rtOp2(w, SYM_MUL, L[static_cast<size_t>(row)],
                                      R[static_cast<size_t>(col * 4 + row)]));
                out.push_back(acc);
            }
            return out;
        }
        const bool scalarOp = op == SYM_LOR || op == SYM_LAND || op == SYM_EQ ||
                              op == SYM_NE || op == SYM_LT || op == SYM_LE ||
                              op == SYM_GT || op == SYM_GE || op == SYM_DIV;
        if (scalarOp && (L.size() != 1u || R.size() != 1u)) return none;
        if (!scalarOp && L.size() != R.size()) {
            if ((op == SYM_ADD || op == SYM_SUB || op == SYM_MUL) &&
                (L.size() == 1u || R.size() == 1u) &&
                L.size() != R.size()) {
                if (L.size() == 1u) {
                    uint32_t scalar = L[0];
                    L.assign(R.size(), scalar);
                } else {
                    uint32_t scalar = R[0];
                    R.assign(L.size(), scalar);
                }
            } else {
                return none;
            }
        }
        std::vector<uint32_t> out;
        for (size_t i = 0; i < L.size(); ++i) {
            RtSym s{};
            s.op = op;
            s.a = L[i];
            s.b = R[i];
            w.plan->sym.push_back(s);
            out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
        }
        return out;
    }
    if (e->kind == MGL_EXPR_TERNARY) {
        std::vector<uint32_t> c = rtEval(w, e->u.ternary.cond);
        std::vector<uint32_t> t = rtEval(w, e->u.ternary.then);
        std::vector<uint32_t> f = rtEval(w, e->u.ternary.else_);
        if (c.size() != 1u || t.empty() || t.size() != f.size()) return none;
        std::vector<uint32_t> out;
        for (size_t i = 0; i < t.size(); ++i) {
            RtSym s{};
            s.op = SYM_SEL;
            s.a = c[0];
            s.b = t[i];
            s.c = f[i];
            w.plan->sym.push_back(s);
            out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
        }
        return out;
    }
    if (e->kind == MGL_EXPR_CALL && e->u.call.name) {
        if (w.gs && std::strcmp(e->u.call.name, "texture") == 0 &&
            e->u.call.arg_count == 2u) {
            const MGLExpr *sampler = e->u.call.args[0];
            const MGLExpr *coord = e->u.call.args[1];
            if (!sampler || sampler->kind != MGL_EXPR_VAR_REF ||
                !sampler->u.var_ref.name ||
                !rtSamplerBinding0(w, sampler->u.var_ref.name))
                return none;
            bool atHalf = false;
            if (coord && coord->kind == MGL_EXPR_CALL && coord->u.call.name &&
                std::strcmp(coord->u.call.name, "vec2") == 0 &&
                (coord->u.call.arg_count == 1u || coord->u.call.arg_count == 2u)) {
                atHalf = true;
                for (uint32_t i = 0; i < coord->u.call.arg_count; ++i) {
                    const MGLExpr *a = coord->u.call.args[i];
                    if (!a || a->kind != MGL_EXPR_LITERAL || a->u.literal.value != 0.5)
                        atHalf = false;
                }
            }
            if (!atHalf || w.plan->texSample) return none;
            w.plan->texSample = true;
            std::vector<uint32_t> ids;
            for (int c = 0; c < 4; ++c) {
                RtSym s{};
                s.op = SYM_TEX;
                s.comp = static_cast<uint8_t>(c);
                w.plan->sym.push_back(s);
                ids.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            }
            return ids;
        }
        if (std::strcmp(e->u.call.name, "mix") == 0 && e->u.call.arg_count == 3u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> b = rtEval(w, e->u.call.args[1]);
            std::vector<uint32_t> t = rtEval(w, e->u.call.args[2]);
            if (a.empty() || a.size() != b.size() || t.empty()) return none;
            if (t.size() != 1u && t.size() != a.size()) return none;
            bool allBool = true;
            bool anyBool = false;
            for (uint32_t id : t) {
                const bool ib = rtIsBoolId(w.plan, id, 0);
                allBool = allBool && ib;
                anyBool = anyBool || ib;
            }
            if (anyBool && !allBool) return none;
            if (allBool) {
                if (t.size() == 1u && a.size() != 1u) return none;
                std::vector<uint32_t> out;
                for (size_t i = 0; i < a.size(); ++i) {
                    const uint32_t cond = t.size() == 1u ? t[0] : t[i];
                    out.push_back(rtSel(w, cond, b[i], a[i]));
                }
                return out;
            }
            const uint32_t one = rtLit(w.plan, 1.f);
            std::vector<uint32_t> mixed;
            for (size_t i = 0; i < a.size(); ++i) {
                const uint32_t ti = t.size() == 1u ? t[0] : t[i];
                const uint32_t inv = rtOp2(w, SYM_SUB, one, ti);
                mixed.push_back(rtOp2(w, SYM_ADD, rtOp2(w, SYM_MUL, a[i], inv),
                                      rtOp2(w, SYM_MUL, b[i], ti)));
            }
            return mixed;
        }
        if (std::strcmp(e->u.call.name, "smoothstep") == 0 &&
            e->u.call.arg_count == 3u) {
            std::vector<uint32_t> e0 = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> e1 = rtEval(w, e->u.call.args[1]);
            std::vector<uint32_t> x = rtEval(w, e->u.call.args[2]);
            if (e0.empty() || e1.empty() || x.empty()) return none;
            const size_t n = std::max(e0.size(), std::max(e1.size(), x.size()));
            if (!rtBroadcast(&e0, n) || !rtBroadcast(&e1, n) || !rtBroadcast(&x, n))
                return none;
            const uint32_t z = rtLit(w.plan, 0.f);
            const uint32_t one = rtLit(w.plan, 1.f);
            const uint32_t two = rtLit(w.plan, 2.f);
            const uint32_t three = rtLit(w.plan, 3.f);
            std::vector<uint32_t> out;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t span = rtOp2(w, SYM_SUB, e1[i], e0[i]);
                uint32_t t = rtOp2(w, SYM_DIV, rtOp2(w, SYM_SUB, x[i], e0[i]), span);
                t = rtMin1(w, rtMax1(w, t, z), one);
                const uint32_t tt = rtOp2(w, SYM_MUL, t, t);
                const uint32_t hermite =
                    rtOp2(w, SYM_SUB, three, rtOp2(w, SYM_MUL, two, t));
                out.push_back(rtOp2(w, SYM_MUL, tt, hermite));
            }
            return out;
        }
        if (std::strcmp(e->u.call.name, "abs") == 0 && e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtAbs1(w, id));
            return out;
        }
        if ((std::strcmp(e->u.call.name, "min") == 0 ||
             std::strcmp(e->u.call.name, "max") == 0) &&
            e->u.call.arg_count == 2u) {
            const bool isMin = std::strcmp(e->u.call.name, "min") == 0;
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> b = rtEval(w, e->u.call.args[1]);
            if (a.empty() || b.empty()) return none;
            const size_t n = a.size() == 1u ? b.size() : a.size();
            if (!rtBroadcast(&a, n) || !rtBroadcast(&b, n)) return none;
            std::vector<uint32_t> out;
            for (size_t i = 0; i < n; ++i)
                out.push_back(isMin ? rtMin1(w, a[i], b[i]) : rtMax1(w, a[i], b[i]));
            return out;
        }
        if (std::strcmp(e->u.call.name, "clamp") == 0 && e->u.call.arg_count == 3u) {
            std::vector<uint32_t> x = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> lo = rtEval(w, e->u.call.args[1]);
            std::vector<uint32_t> hi = rtEval(w, e->u.call.args[2]);
            if (x.empty() || !rtBroadcast(&lo, x.size()) || !rtBroadcast(&hi, x.size()))
                return none;
            std::vector<uint32_t> out;
            for (size_t i = 0; i < x.size(); ++i)
                out.push_back(rtMin1(w, rtMax1(w, x[i], lo[i]), hi[i]));
            return out;
        }
        if (std::strcmp(e->u.call.name, "dot") == 0 && e->u.call.arg_count == 2u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> b = rtEval(w, e->u.call.args[1]);
            if (a.empty() || a.size() != b.size()) return none;
            uint32_t acc = rtOp2(w, SYM_MUL, a[0], b[0]);
            for (size_t i = 1; i < a.size(); ++i)
                acc = rtOp2(w, SYM_ADD, acc, rtOp2(w, SYM_MUL, a[i], b[i]));
            return {acc};
        }
        if (std::strcmp(e->u.call.name, "sqrt") == 0 && e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtSqrt1(w, id));
            return out;
        }
        if ((std::strcmp(e->u.call.name, "length") == 0 ||
             std::strcmp(e->u.call.name, "normalize") == 0) &&
            e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            const uint32_t len = rtLengthOf(w, a);
            if (std::strcmp(e->u.call.name, "length") == 0) return {len};
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtOp2(w, SYM_DIV, id, len));
            return out;
        }
        if (std::strcmp(e->u.call.name, "floor") == 0 && e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtFloor1(w, id));
            return out;
        }
        if (e->u.call.arg_count == 1u && rtAirUnaryOp(e->u.call.name) != 0) {
            const uint8_t op = rtAirUnaryOp(e->u.call.name);
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtAir1(w, op, id));
            return out;
        }
        if ((std::strcmp(e->u.call.name, "radians") == 0 ||
             std::strcmp(e->u.call.name, "degrees") == 0) &&
            e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            const float scale = std::strcmp(e->u.call.name, "radians") == 0
                                    ? 0.0174532924f
                                    : 57.2957795f;
            const uint32_t k = rtLit(w.plan, scale);
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtOp2(w, SYM_MUL, id, k));
            return out;
        }
        if (std::strcmp(e->u.call.name, "pow") == 0 && e->u.call.arg_count == 2u) {
            std::vector<uint32_t> x = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> y = rtEval(w, e->u.call.args[1]);
            if (x.empty() || y.empty()) return none;
            const size_t n = x.size() == 1u ? y.size() : x.size();
            if (!rtBroadcast(&x, n) || !rtBroadcast(&y, n)) return none;
            std::vector<uint32_t> out;
            for (size_t i = 0; i < n; ++i) {
                RtSym s{};
                s.op = SYM_POW;
                s.a = x[i];
                s.b = y[i];
                w.plan->sym.push_back(s);
                out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            }
            return out;
        }
        if (std::strcmp(e->u.call.name, "atan") == 0 && e->u.call.arg_count == 2u) {
            std::vector<uint32_t> y = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> x = rtEval(w, e->u.call.args[1]);
            if (y.empty() || x.empty()) return none;
            const size_t n = y.size() == 1u ? x.size() : y.size();
            if (!rtBroadcast(&y, n) || !rtBroadcast(&x, n)) return none;
            std::vector<uint32_t> out;
            for (size_t i = 0; i < n; ++i) {
                RtSym s{};
                s.op = SYM_ATAN2;
                s.a = y[i];
                s.b = x[i];
                w.plan->sym.push_back(s);
                out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            }
            return out;
        }
        if (std::strcmp(e->u.call.name, "fract") == 0 && e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a)
                out.push_back(rtOp2(w, SYM_SUB, id, rtFloor1(w, id)));
            return out;
        }
        if (std::strcmp(e->u.call.name, "sign") == 0 && e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtSign1(w, id));
            return out;
        }
        if (std::strcmp(e->u.call.name, "mod") == 0 && e->u.call.arg_count == 2u) {
            std::vector<uint32_t> x = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> y = rtEval(w, e->u.call.args[1]);
            if (x.empty() || y.empty()) return none;
            const size_t n = x.size() == 1u ? y.size() : x.size();
            if (!rtBroadcast(&x, n) || !rtBroadcast(&y, n)) return none;
            std::vector<uint32_t> out;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t q = rtFloor1(w, rtOp2(w, SYM_DIV, x[i], y[i]));
                out.push_back(rtOp2(w, SYM_SUB, x[i], rtOp2(w, SYM_MUL, y[i], q)));
            }
            return out;
        }
        if (std::strcmp(e->u.call.name, "step") == 0 && e->u.call.arg_count == 2u) {
            std::vector<uint32_t> edge = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> x = rtEval(w, e->u.call.args[1]);
            if (edge.empty() || x.empty()) return none;
            const size_t n = edge.size() == 1u ? x.size() : edge.size();
            if (!rtBroadcast(&edge, n) || !rtBroadcast(&x, n)) return none;
            const uint32_t z = rtLit(w.plan, 0.f);
            const uint32_t one = rtLit(w.plan, 1.f);
            std::vector<uint32_t> out;
            for (size_t i = 0; i < n; ++i)
                out.push_back(rtSel(w, rtOp2(w, SYM_LT, x[i], edge[i]), z, one));
            return out;
        }
        if (std::strcmp(e->u.call.name, "cross") == 0 && e->u.call.arg_count == 2u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> b = rtEval(w, e->u.call.args[1]);
            if (a.size() != 3u || b.size() != 3u) return none;
            const uint32_t cx = rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, a[1], b[2]),
                                      rtOp2(w, SYM_MUL, a[2], b[1]));
            const uint32_t cy = rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, a[2], b[0]),
                                      rtOp2(w, SYM_MUL, a[0], b[2]));
            const uint32_t cz = rtOp2(w, SYM_SUB, rtOp2(w, SYM_MUL, a[0], b[1]),
                                      rtOp2(w, SYM_MUL, a[1], b[0]));
            return {cx, cy, cz};
        }
        if (std::strcmp(e->u.call.name, "distance") == 0 &&
            e->u.call.arg_count == 2u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> b = rtEval(w, e->u.call.args[1]);
            if (a.empty() || a.size() != b.size()) return none;
            std::vector<uint32_t> d;
            for (size_t i = 0; i < a.size(); ++i)
                d.push_back(rtOp2(w, SYM_SUB, a[i], b[i]));
            return {rtLengthOf(w, d)};
        }
        if (std::strcmp(e->u.call.name, "reflect") == 0 &&
            e->u.call.arg_count == 2u) {
            std::vector<uint32_t> I = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> N = rtEval(w, e->u.call.args[1]);
            if (I.empty() || I.size() != N.size()) return none;
            uint32_t dot = rtOp2(w, SYM_MUL, N[0], I[0]);
            for (size_t i = 1; i < I.size(); ++i)
                dot = rtOp2(w, SYM_ADD, dot, rtOp2(w, SYM_MUL, N[i], I[i]));
            const uint32_t scale = rtOp2(w, SYM_MUL, rtLit(w.plan, 2.f), dot);
            std::vector<uint32_t> out;
            for (size_t i = 0; i < I.size(); ++i)
                out.push_back(rtOp2(w, SYM_SUB, I[i],
                                    rtOp2(w, SYM_MUL, scale, N[i])));
            return out;
        }
        if (e->u.call.arg_count == 2u && rtRelOp(e->u.call.name) != 0) {
            const uint8_t op = rtRelOp(e->u.call.name);
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> b = rtEval(w, e->u.call.args[1]);
            if (a.empty() || a.size() != b.size()) return none;
            std::vector<uint32_t> out;
            for (size_t i = 0; i < a.size(); ++i)
                out.push_back(rtOp2(w, op, a[i], b[i]));
            return out;
        }
        if ((std::strcmp(e->u.call.name, "any") == 0 ||
             std::strcmp(e->u.call.name, "all") == 0) &&
            e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            const uint8_t op = std::strcmp(e->u.call.name, "any") == 0 ? SYM_LOR
                                                                       : SYM_LAND;
            uint32_t acc = a[0];
            for (size_t i = 1; i < a.size(); ++i)
                acc = rtOp2(w, op, acc, a[i]);
            return {acc};
        }
        if (std::strcmp(e->u.call.name, "not") == 0 && e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a) {
                RtSym s{};
                s.op = SYM_LNOT;
                s.a = id;
                w.plan->sym.push_back(s);
                out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
            }
            return out;
        }
        if (std::strcmp(e->u.call.name, "transpose") == 0 &&
            e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            const int n = a.size() == 9u ? 3 : a.size() == 16u ? 4 : 0;
            if (n == 0) return none;
            std::vector<uint32_t> out(static_cast<size_t>(n * n));
            for (int col = 0; col < n; ++col)
                for (int row = 0; row < n; ++row)
                    out[static_cast<size_t>(col * n + row)] =
                        a[static_cast<size_t>(row * n + col)];
            return out;
        }
        if (std::strcmp(e->u.call.name, "matrixCompMult") == 0 &&
            e->u.call.arg_count == 2u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> b = rtEval(w, e->u.call.args[1]);
            if ((a.size() != 9u && a.size() != 16u) || a.size() != b.size())
                return none;
            std::vector<uint32_t> out;
            for (size_t i = 0; i < a.size(); ++i)
                out.push_back(rtOp2(w, SYM_MUL, a[i], b[i]));
            return out;
        }
        if (std::strcmp(e->u.call.name, "outerProduct") == 0 &&
            e->u.call.arg_count == 2u) {
            std::vector<uint32_t> c = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> r = rtEval(w, e->u.call.args[1]);
            if ((c.size() != 3u && c.size() != 4u) || c.size() != r.size())
                return none;
            const int n = static_cast<int>(c.size());
            std::vector<uint32_t> out;
            for (int col = 0; col < n; ++col)
                for (int row = 0; row < n; ++row)
                    out.push_back(rtOp2(w, SYM_MUL, c[static_cast<size_t>(col)],
                                        r[static_cast<size_t>(row)]));
            return out;
        }
        if (std::strcmp(e->u.call.name, "determinant") == 0 &&
            e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.size() != 9u && a.size() != 16u) return none;
            return {rtDetSquare(w, a)};
        }
        if (std::strcmp(e->u.call.name, "inverse") == 0 &&
            e->u.call.arg_count == 1u) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            std::vector<uint32_t> inv = rtInverseSquare(w, a);
            if (inv.empty()) return none;
            return inv;
        }
        if (e->u.call.arg_count == 1u &&
            (std::strcmp(e->u.call.name, "sinh") == 0 ||
             std::strcmp(e->u.call.name, "cosh") == 0 ||
             std::strcmp(e->u.call.name, "tanh") == 0 ||
             std::strcmp(e->u.call.name, "asinh") == 0 ||
             std::strcmp(e->u.call.name, "acosh") == 0 ||
             std::strcmp(e->u.call.name, "atanh") == 0)) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[0]);
            if (a.empty()) return none;
            std::vector<uint32_t> out;
            for (uint32_t id : a) out.push_back(rtHyper1(w, e->u.call.name, id));
            return out;
        }
        uint32_t n = 0;
        if (std::strcmp(e->u.call.name, "float") == 0) n = 1u;
        else if (std::strcmp(e->u.call.name, "vec2") == 0) n = 2u;
        else if (std::strcmp(e->u.call.name, "vec3") == 0) n = 3u;
        else if (std::strcmp(e->u.call.name, "vec4") == 0) n = 4u;
        else return none;
        std::vector<uint32_t> out;
        for (uint32_t i = 0; i < e->u.call.arg_count; ++i) {
            std::vector<uint32_t> a = rtEval(w, e->u.call.args[i]);
            if (a.empty()) return none;
            out.insert(out.end(), a.begin(), a.end());
        }
        /* vecN(s) repeats the scalar. Copy it first: assign() may
         * reallocate and the source is an element of this vector. */
        if (out.size() == 1u && n >= 2u && n <= 4u) {
            const uint32_t scalar = out[0];
            out.assign(n, scalar);
        }
        if (out.size() != n) return none;
        return out;
    }
    return none;
}

bool rtCollectAttribs(const MGLTranslationUnit *vs, RtWalk &w) {
    uint32_t next = 0;
    for (uint32_t i = 0; i < vs->decl_count; ++i) {
        const MGLDecl *d = vs->decls[i];
        if (!d || !d->name || d->body || !d->type) continue;
        if ((d->qualifiers & MGL_AST_Q_IN) == 0u) continue;
        if (d->type->base != MGL_AST_TYPE_FLOAT) return false;
        uint32_t comps = d->type->vec_size > 0 ? static_cast<uint32_t>(d->type->vec_size) : 1u;
        if (comps < 1u || comps > 4u) return false;
        uint32_t loc = d->layout_location >= 0 ? static_cast<uint32_t>(d->layout_location) : next;
        next = loc + 1u;
        if (loc >= MGL_MESH_GS_MAX_VERTEX_ATTRIBS) return false;
        std::vector<uint32_t> ids;
        for (uint32_t c = 0; c < comps; ++c) {
            RtSym s{};
            s.op = SYM_ATTR;
            s.loc = static_cast<uint16_t>(loc);
            s.comp = static_cast<uint8_t>(c);
            w.plan->sym.push_back(s);
            ids.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
        }
        w.attribs[d->name] = ids;
    }
    return true;
}

/* `inst.n = uint(inst.a.length())` on the binding-1 tail block. */
bool rtTryLenStore(RtWalk &w, const MGLExpr *lhs, const MGLExpr *rhs) {
    if (!w.gs || !lhs || !rhs) return false;
    const MGLDecl *tail = rtSsboTail(w.gsTU);
    if (!tail || lhs->kind != MGL_EXPR_MEMBER || !lhs->u.member.object ||
        lhs->u.member.object->kind != MGL_EXPR_VAR_REF ||
        !lhs->u.member.object->u.var_ref.name || !lhs->u.member.field)
        return false;
    if (std::strcmp(lhs->u.member.object->u.var_ref.name, tail->name) != 0 ||
        std::strcmp(lhs->u.member.field, tail->struct_members[0]->name) != 0)
        return false;
    if (rhs->kind != MGL_EXPR_CALL || !rhs->u.call.name ||
        std::strcmp(rhs->u.call.name, "uint") != 0 ||
        rhs->u.call.arg_count != 1u || !rhs->u.call.args || !rhs->u.call.args[0])
        return false;
    const MGLExpr *len = rhs->u.call.args[0];
    if (len->kind != MGL_EXPR_CALL || !len->u.call.name ||
        std::strcmp(len->u.call.name, "__mgl_array_length") != 0 ||
        len->u.call.arg_count != 1u || !len->u.call.args || !len->u.call.args[0])
        return false;
    const MGLExpr *arr = len->u.call.args[0];
    if (arr->kind != MGL_EXPR_MEMBER || !arr->u.member.object ||
        arr->u.member.object->kind != MGL_EXPR_VAR_REF ||
        !arr->u.member.object->u.var_ref.name || !arr->u.member.field)
        return false;
    if (std::strcmp(arr->u.member.object->u.var_ref.name, tail->name) != 0 ||
        std::strcmp(arr->u.member.field, tail->struct_members[1]->name) != 0)
        return false;
    if (w.plan->ssboLenStore) return false;
    if ((w.plan->ssboStore || w.plan->ssboLoad) && w.plan->ssboBinding != 1u)
        return false;
    w.plan->ssboLenStore = true;
    w.plan->ssboBinding = 1u;
    return true;
}

/* `inst.v = atomicCounter*(counter)` into a binding-1 uint. */
bool rtTryAtomicRet(RtWalk &w, const MGLExpr *lhs, const MGLExpr *rhs) {
    if (!w.gs || !lhs || !rhs) return false;
    const MGLDecl *block = rtSsboUint(w.gsTU);
    if (!block || lhs->kind != MGL_EXPR_MEMBER || !lhs->u.member.object ||
        lhs->u.member.object->kind != MGL_EXPR_VAR_REF ||
        !lhs->u.member.object->u.var_ref.name || !lhs->u.member.field)
        return false;
    if (std::strcmp(lhs->u.member.object->u.var_ref.name, block->name) != 0 ||
        std::strcmp(lhs->u.member.field, block->struct_members[0]->name) != 0)
        return false;
    if (rhs->kind != MGL_EXPR_CALL || !rhs->u.call.name ||
        rhs->u.call.arg_count != 1u || !rhs->u.call.args || !rhs->u.call.args[0])
        return false;
    uint8_t kind = 0;
    if (std::strcmp(rhs->u.call.name, "atomicCounterIncrement") == 0) kind = 1;
    else if (std::strcmp(rhs->u.call.name, "atomicCounterDecrement") == 0) kind = 2;
    else if (std::strcmp(rhs->u.call.name, "atomicCounter") == 0) kind = 3;
    else return false;
    const MGLExpr *arg = rhs->u.call.args[0];
    if (!arg || arg->kind != MGL_EXPR_VAR_REF || !arg->u.var_ref.name ||
        !rtAtomicBinding0(w, arg->u.var_ref.name))
        return false;
    if (w.plan->atomicInc || w.plan->atomicRet != 0 || w.plan->ssboUintStore)
        return false;
    if (w.plan->ssboStore || w.plan->ssboLoad || w.plan->ssboLenStore)
        return false;
    w.plan->atomicRet = kind;
    w.plan->ssboUintStore = true;
    w.plan->ssboBinding = 1u;
    return true;
}

bool rtAssign(RtWalk &w, const MGLExpr *lhs, const MGLExpr *rhs) {
    if (rtTryLenStore(w, lhs, rhs)) return true;
    if (rtTryAtomicRet(w, lhs, rhs)) return true;
    std::vector<uint32_t> v = rtEval(w, rhs);
    if (v.empty() || !lhs) return false;
    if (lhs->kind == MGL_EXPR_VAR_REF && lhs->u.var_ref.name) {
        const char *name = lhs->u.var_ref.name;
        if (std::strcmp(name, "gl_Layer") == 0) {
            if (v.size() != 1u) return false;
            w.layer = v[0];
            w.hasLayer = true;
            return true;
        }
        if (std::strcmp(name, "gl_ViewportIndex") == 0) {
            if (v.size() != 1u) return false;
            w.viewport = v[0];
            w.hasViewport = true;
            return true;
        }
        if (std::strcmp(name, "gl_PrimitiveID") == 0) {
            if (v.size() != 1u) return false;
            w.primOut = v[0];
            w.hasPrim = true;
            return true;
        }
        /* Literal 1 matches the point size the mesh emitter writes. */
        if (std::strcmp(name, "gl_PointSize") == 0) {
            if (v.size() == 1u && v[0] < w.plan->sym.size() &&
                w.plan->sym[v[0]].op == SYM_LIT &&
                w.plan->sym[v[0]].lit == 1.f)
                return true;
            return false;
        }
        if (std::strcmp(name, "gl_Position") == 0) {
            if (v.size() != 4u) return false;
            for (int i = 0; i < 4; ++i) w.pos[i] = v[static_cast<size_t>(i)];
            w.hasPos = true;
            return true;
        }
        w.vals[name] = v;
        return true;
    }
    if (lhs->kind == MGL_EXPR_INDEX && lhs->u.index.object &&
        lhs->u.index.object->kind == MGL_EXPR_VAR_REF &&
        lhs->u.index.object->u.var_ref.name &&
        std::strcmp(lhs->u.index.object->u.var_ref.name, "gl_CullDistance") == 0 &&
        lhs->u.index.index && lhs->u.index.index->kind == MGL_EXPR_LITERAL &&
        lhs->u.index.index->u.literal.value == 0.0) {
        if (v.size() != 1u) return false;
        w.cull = v[0];
        w.hasCull = true;
        return true;
    }
    if (lhs->kind == MGL_EXPR_INDEX && lhs->u.index.object &&
        lhs->u.index.object->kind == MGL_EXPR_VAR_REF &&
        lhs->u.index.object->u.var_ref.name && lhs->u.index.index) {
        int idx = 0;
        if (!rtConstInt(lhs->u.index.index, &idx) || idx < 0 || idx > 7)
            return false;
        char key[96];
        std::snprintf(key, sizeof(key), "%s@%d",
                      lhs->u.index.object->u.var_ref.name, idx);
        w.vals[key] = v;
        return true;
    }
    if (w.gs && lhs->kind == MGL_EXPR_MEMBER && lhs->u.member.object &&
        lhs->u.member.object->kind == MGL_EXPR_VAR_REF &&
        lhs->u.member.object->u.var_ref.name && lhs->u.member.field) {
        const MGLDecl *block = rtOneSsbo(w.gsTU);
        if (!block ||
            std::strcmp(lhs->u.member.object->u.var_ref.name, block->name) != 0 ||
            std::strcmp(lhs->u.member.field, block->struct_members[0]->name) != 0)
            return false;
        if (w.plan->ssboStore || !rtFourLits(w.plan, v, w.plan->ssboVal))
            return false;
        w.plan->ssboStore = true;
        return true;
    }
    return false;
}

bool rtFlush(RtWalk &w) {
    const uint32_t vpp = w.plan->outVerts == 1u ? 1u
                         : w.plan->outVerts == 2u ? 2u : 3u;
    if (vpp == 1u) {
        for (const RtSnap &s : w.strip)
            w.plan->kept.push_back(s);
        w.strip.clear();
        return true;
    }
    if (vpp == 2u) {
        if (w.strip.size() < 2u) {
            w.strip.clear();
            return true;
        }
        for (size_t i = 0; i + 1u < w.strip.size(); ++i) {
            w.plan->kept.push_back(w.strip[i]);
            w.plan->kept.push_back(w.strip[i + 1u]);
        }
        w.strip.clear();
        return true;
    }
    if (w.strip.size() < 3u) {
        w.strip.clear();
        return true;
    }
    for (size_t i = 0; i + 2u < w.strip.size(); ++i) {
        RtSnap a = w.strip[i];
        RtSnap b = w.strip[i + 1u];
        RtSnap c = w.strip[i + 2u];
        if ((i & 1u) != 0u) std::swap(a, b);
        w.plan->kept.push_back(a);
        w.plan->kept.push_back(b);
        w.plan->kept.push_back(c);
    }
    w.strip.clear();
    return true;
}

bool rtReadLvalue(RtWalk &w, const MGLExpr *lhs, std::vector<uint32_t> *out) {
    if (!lhs || !out) return false;
    if (lhs->kind == MGL_EXPR_VAR_REF && lhs->u.var_ref.name) {
        const char *n = lhs->u.var_ref.name;
        if (std::strcmp(n, "gl_Position") == 0) {
            if (!w.hasPos) return false;
            out->assign(w.pos, w.pos + 4);
            return true;
        }
        if (std::strcmp(n, "gl_Layer") == 0) {
            if (!w.hasLayer) return false;
            *out = {w.layer};
            return true;
        }
        if (std::strcmp(n, "gl_ViewportIndex") == 0) {
            if (!w.hasViewport) return false;
            *out = {w.viewport};
            return true;
        }
        if (std::strcmp(n, "gl_PrimitiveID") == 0) {
            if (!w.hasPrim) return false;
            *out = {w.primOut};
            return true;
        }
        auto it = w.vals.find(n);
        if (it == w.vals.end() || it->second.empty()) return false;
        *out = it->second;
        return true;
    }
    if (lhs->kind == MGL_EXPR_INDEX && lhs->u.index.object &&
        lhs->u.index.object->kind == MGL_EXPR_VAR_REF &&
        lhs->u.index.object->u.var_ref.name && lhs->u.index.index) {
        int idx = 0;
        if (!rtConstInt(lhs->u.index.index, &idx) || idx < 0 || idx > 7)
            return false;
        char key[96];
        std::snprintf(key, sizeof(key), "%s@%d",
                      lhs->u.index.object->u.var_ref.name, idx);
        auto it = w.vals.find(key);
        if (it == w.vals.end() || it->second.empty()) return false;
        *out = it->second;
        return true;
    }
    return false;
}

bool rtWriteLvalue(RtWalk &w, const MGLExpr *lhs, const std::vector<uint32_t> &v) {
    if (!lhs || v.empty()) return false;
    if (lhs->kind == MGL_EXPR_VAR_REF && lhs->u.var_ref.name) {
        const char *n = lhs->u.var_ref.name;
        if (std::strcmp(n, "gl_Position") == 0) {
            if (v.size() != 4u) return false;
            for (int i = 0; i < 4; ++i) w.pos[i] = v[static_cast<size_t>(i)];
            w.hasPos = true;
            return true;
        }
        if (std::strcmp(n, "gl_Layer") == 0) {
            if (v.size() != 1u) return false;
            w.layer = v[0];
            w.hasLayer = true;
            return true;
        }
        if (std::strcmp(n, "gl_ViewportIndex") == 0) {
            if (v.size() != 1u) return false;
            w.viewport = v[0];
            w.hasViewport = true;
            return true;
        }
        if (std::strcmp(n, "gl_PrimitiveID") == 0) {
            if (v.size() != 1u) return false;
            w.primOut = v[0];
            w.hasPrim = true;
            return true;
        }
        w.vals[n] = v;
        return true;
    }
    if (lhs->kind == MGL_EXPR_INDEX && lhs->u.index.object &&
        lhs->u.index.object->kind == MGL_EXPR_VAR_REF &&
        lhs->u.index.object->u.var_ref.name && lhs->u.index.index) {
        int idx = 0;
        if (!rtConstInt(lhs->u.index.index, &idx) || idx < 0 || idx > 7)
            return false;
        char key[96];
        std::snprintf(key, sizeof(key), "%s@%d",
                      lhs->u.index.object->u.var_ref.name, idx);
        w.vals[key] = v;
        return true;
    }
    return false;
}

/* p += v, and gl_Position.y -= v. A repeated swizzle is not an lvalue. */
bool rtCompoundAssign(RtWalk &w, const MGLExpr *as) {
    if (!as || as->kind != MGL_EXPR_ASSIGN || !as->u.assign.lhs || !as->u.assign.rhs)
        return false;
    uint8_t op = 0;
    if (as->u.assign.op == MGL_OP_ADD_ASSIGN) op = SYM_ADD;
    else if (as->u.assign.op == MGL_OP_SUB_ASSIGN) op = SYM_SUB;
    else if (as->u.assign.op == MGL_OP_MUL_ASSIGN) op = SYM_MUL;
    else if (as->u.assign.op == MGL_OP_DIV_ASSIGN) op = SYM_DIV;
    else return false;
    const MGLExpr *lhs = as->u.assign.lhs;
    const MGLExpr *base = lhs;
    int comps[4];
    int ncomp = 0;
    if (lhs->kind == MGL_EXPR_MEMBER && lhs->u.member.object && lhs->u.member.field) {
        base = lhs->u.member.object;
        bool seen[4] = {};
        for (const char *p = lhs->u.member.field; *p; ++p) {
            const int c = rtSwiz(*p);
            if (c < 0 || c > 3 || seen[c] || ncomp == 4) return false;
            seen[c] = true;
            comps[ncomp++] = c;
        }
        if (ncomp == 0) return false;
    }
    std::vector<uint32_t> cur;
    if (!rtReadLvalue(w, base, &cur)) return false;
    std::vector<uint32_t> slot = cur;
    if (lhs->kind == MGL_EXPR_MEMBER) {
        slot.clear();
        for (int i = 0; i < ncomp; ++i) {
            if (comps[i] >= static_cast<int>(cur.size())) return false;
            slot.push_back(cur[static_cast<size_t>(comps[i])]);
        }
    }
    std::vector<uint32_t> rhs = rtEval(w, as->u.assign.rhs);
    if (rhs.empty() || slot.empty()) return false;
    if (rhs.size() == 1u && slot.size() > 1u) {
        const uint32_t scalar = rhs[0];
        rhs.assign(slot.size(), scalar);
    }
    if (rhs.size() != slot.size()) return false;
    std::vector<uint32_t> next;
    for (size_t i = 0; i < slot.size(); ++i) {
        RtSym s{};
        s.op = op;
        s.a = slot[i];
        s.b = rhs[i];
        w.plan->sym.push_back(s);
        next.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
    }
    if (lhs->kind == MGL_EXPR_MEMBER) {
        for (int i = 0; i < ncomp; ++i)
            cur[static_cast<size_t>(comps[i])] = next[static_cast<size_t>(i)];
        return rtWriteLvalue(w, base, cur);
    }
    return rtWriteLvalue(w, lhs, next);
}

bool rtWalk(RtWalk &w, const MGLStmt *st);

/* `for (int i = 1; i <= uniform; ++i) if ((vid[0] % i) == 0) atomicCounterIncrement(a[i - 1]);` */
bool rtAtomicArrayLoop(RtWalk &w, const MGLStmt *st) {
    if (!w.gs || !w.plan || w.plan->atomicArray || w.plan->atomicInc ||
        w.plan->atomicRet != 0 || !w.plan->plainInt || w.plan->plainComps != 1u)
        return false;
    if (!st->u.loop.init || !st->u.loop.cond || !st->u.loop.incr || !st->u.loop.body)
        return false;
    const MGLStmt *init = st->u.loop.init;
    if (init->kind != MGL_STMT_DECL || !init->u.decl.decl) return false;
    const MGLDecl *d = init->u.decl.decl;
    int start = 0;
    if (!d->name || !d->init || !rtConstInt(d->init, &start) || start != 1)
        return false;
    const MGLExpr *cond = st->u.loop.cond;
    if (cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_LE ||
        !cond->u.binary.lhs || !cond->u.binary.rhs ||
        cond->u.binary.lhs->kind != MGL_EXPR_VAR_REF ||
        !cond->u.binary.lhs->u.var_ref.name ||
        std::strcmp(cond->u.binary.lhs->u.var_ref.name, d->name) != 0 ||
        cond->u.binary.rhs->kind != MGL_EXPR_VAR_REF ||
        !cond->u.binary.rhs->u.var_ref.name ||
        std::strcmp(cond->u.binary.rhs->u.var_ref.name, w.plan->plainName) != 0)
        return false;
    const MGLExpr *incr = st->u.loop.incr;
    if (incr->kind != MGL_EXPR_UNARY || incr->u.unary.op != MGL_OP_INC ||
        !incr->u.unary.operand || incr->u.unary.operand->kind != MGL_EXPR_VAR_REF ||
        !incr->u.unary.operand->u.var_ref.name ||
        std::strcmp(incr->u.unary.operand->u.var_ref.name, d->name) != 0)
        return false;
    const MGLStmt *body = st->u.loop.body;
    if (body->kind == MGL_STMT_COMPOUND) {
        if (body->u.compound.count != 1u) return false;
        body = body->u.compound.stmts[0];
    }
    if (!body || body->kind != MGL_STMT_IF || body->u.ifs.else_ || !body->u.ifs.cond ||
        !body->u.ifs.then)
        return false;
    const MGLExpr *cmp = body->u.ifs.cond;
    if (cmp->kind != MGL_EXPR_BINARY || cmp->u.binary.op != MGL_OP_EQ ||
        !cmp->u.binary.lhs || !cmp->u.binary.rhs)
        return false;
    int zero = 1;
    if (!rtConstInt(cmp->u.binary.rhs, &zero) || zero != 0) return false;
    const MGLExpr *mod = cmp->u.binary.lhs;
    if (mod->kind != MGL_EXPR_BINARY || mod->u.binary.op != MGL_OP_MOD ||
        !mod->u.binary.lhs || !mod->u.binary.rhs ||
        mod->u.binary.rhs->kind != MGL_EXPR_VAR_REF ||
        !mod->u.binary.rhs->u.var_ref.name ||
        std::strcmp(mod->u.binary.rhs->u.var_ref.name, d->name) != 0)
        return false;
    const MGLExpr *vid = mod->u.binary.lhs;
    if (vid->kind != MGL_EXPR_INDEX || !vid->u.index.object ||
        vid->u.index.object->kind != MGL_EXPR_VAR_REF ||
        !vid->u.index.object->u.var_ref.name || !vid->u.index.index)
        return false;
    int slot = 1;
    if (!rtConstInt(vid->u.index.index, &slot) || slot != 0) return false;
    auto vs = w.vsOut.find(vid->u.index.object->u.var_ref.name);
    if (vs == w.vsOut.end() || vs->second.size() != 1u ||
        vs->second[0] >= w.plan->sym.size() ||
        w.plan->sym[vs->second[0]].op != SYM_VID)
        return false;
    const MGLStmt *then = body->u.ifs.then;
    if (then->kind == MGL_STMT_COMPOUND) {
        if (then->u.compound.count != 1u) return false;
        then = then->u.compound.stmts[0];
    }
    if (!then || then->kind != MGL_STMT_EXPR || !then->u.expr.expr) return false;
    const MGLExpr *call = then->u.expr.expr;
    if (call->kind != MGL_EXPR_CALL || !call->u.call.name ||
        std::strcmp(call->u.call.name, "atomicCounterIncrement") != 0 ||
        call->u.call.arg_count != 1u || !call->u.call.args || !call->u.call.args[0])
        return false;
    const MGLExpr *ix = call->u.call.args[0];
    if (ix->kind != MGL_EXPR_INDEX || !ix->u.index.object ||
        ix->u.index.object->kind != MGL_EXPR_VAR_REF ||
        !ix->u.index.object->u.var_ref.name || !ix->u.index.index)
        return false;
    const MGLExpr *sub = ix->u.index.index;
    int one = 0;
    if (sub->kind != MGL_EXPR_BINARY || sub->u.binary.op != MGL_OP_SUB ||
        !sub->u.binary.lhs || !sub->u.binary.rhs ||
        sub->u.binary.lhs->kind != MGL_EXPR_VAR_REF ||
        !sub->u.binary.lhs->u.var_ref.name ||
        std::strcmp(sub->u.binary.lhs->u.var_ref.name, d->name) != 0 ||
        !rtConstInt(sub->u.binary.rhs, &one) || one != 1)
        return false;
    const char *aname = ix->u.index.object->u.var_ref.name;
    const MGLDecl *ad = nullptr;
    for (uint32_t i = 0; i < w.gsTU->decl_count; ++i) {
        const MGLDecl *decl = w.gsTU->decls[i];
        if (!decl || !decl->name || !decl->type || std::strcmp(decl->name, aname) != 0)
            continue;
        ad = decl;
        break;
    }
    if (!ad || (ad->qualifiers & MGL_AST_Q_UNIFORM) == 0u) return false;
    if (ad->type->base != MGL_AST_TYPE_ATOMIC_UINT) return false;
    if (ad->layout_binding != 0) return false;
    if (ad->layout_offset != -1 && ad->layout_offset != 0) return false;
    if (ad->array_count != 1u || !ad->array_dims || ad->array_dims[0] < 1u ||
        ad->array_dims[0] > 8u)
        return false;
    w.plan->atomicArray = true;
    w.plan->atomicArrayN = ad->array_dims[0];
    return true;
}

const MGLStmt *rtOneStmt(const MGLStmt *st) {
    if (st && st->kind == MGL_STMT_COMPOUND && st->u.compound.count == 1u &&
        st->u.compound.stmts)
        return st->u.compound.stmts[0];
    return st;
}

bool rtAssignEnds(const MGLStmt *st, const char **name, const MGLExpr **rhs) {
    st = rtOneStmt(st);
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *as = st->u.expr.expr;
    if (as->kind != MGL_EXPR_ASSIGN || as->u.assign.op != MGL_OP_ASSIGN ||
        !as->u.assign.lhs || as->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
        !as->u.assign.lhs->u.var_ref.name || !as->u.assign.rhs)
        return false;
    *name = as->u.assign.lhs->u.var_ref.name;
    *rhs = as->u.assign.rhs;
    return true;
}

bool rtHasEmit(const MGLStmt *st) {
    if (!st) return false;
    if (st->kind == MGL_STMT_COMPOUND) {
        for (uint32_t i = 0; i < st->u.compound.count; ++i)
            if (rtHasEmit(st->u.compound.stmts[i])) return true;
        return false;
    }
    if (st->kind == MGL_STMT_IF)
        return rtHasEmit(st->u.ifs.then) || rtHasEmit(st->u.ifs.else_);
    if (st->kind == MGL_STMT_FOR)
        return rtHasEmit(st->u.loop.body);
    if (st->kind != MGL_STMT_EXPR || !st->u.expr.expr ||
        st->u.expr.expr->kind != MGL_EXPR_CALL || !st->u.expr.expr->u.call.name)
        return false;
    const char *n = st->u.expr.expr->u.call.name;
    return std::strcmp(n, "EmitVertex") == 0 ||
           std::strcmp(n, "EmitStreamVertex") == 0;
}

bool rtLhsKey(const MGLExpr *lhs, char *key, size_t n) {
    if (!lhs || !key || n == 0u) return false;
    if (lhs->kind == MGL_EXPR_VAR_REF && lhs->u.var_ref.name) {
        std::snprintf(key, n, "%s", lhs->u.var_ref.name);
        return true;
    }
    if (lhs->kind != MGL_EXPR_INDEX || !lhs->u.index.object ||
        lhs->u.index.object->kind != MGL_EXPR_VAR_REF ||
        !lhs->u.index.object->u.var_ref.name || !lhs->u.index.index)
        return false;
    int idx = 0;
    if (!rtConstInt(lhs->u.index.index, &idx) || idx < 0 || idx > 7)
        return false;
    std::snprintf(key, n, "%s@%d", lhs->u.index.object->u.var_ref.name, idx);
    return true;
}

bool rtIsPerPrim(const char *name) {
    return name && (std::strcmp(name, "gl_Layer") == 0 ||
                    std::strcmp(name, "gl_ViewportIndex") == 0 ||
                    std::strcmp(name, "gl_PrimitiveID") == 0);
}

uint32_t rtPerPrimNow(RtWalk &w, const char *name) {
    if (std::strcmp(name, "gl_Layer") == 0)
        return w.hasLayer ? w.layer : rtLit(w.plan, 0.f);
    if (std::strcmp(name, "gl_ViewportIndex") == 0)
        return w.hasViewport ? w.viewport : rtLit(w.plan, 0.f);
    return w.hasPrim ? w.primOut : rtLit(w.plan, 0.f);
}

bool rtStoreKey(RtWalk &w, const char *key, const std::vector<uint32_t> &v) {
    if (!key || v.empty()) return false;
    if (std::strcmp(key, "gl_Position") == 0) {
        if (v.size() != 4u) return false;
        for (int i = 0; i < 4; ++i) w.pos[i] = v[static_cast<size_t>(i)];
        w.hasPos = true;
        return true;
    }
    if (rtIsPerPrim(key)) {
        if (v.size() != 1u) return false;
        if (std::strcmp(key, "gl_Layer") == 0) {
            w.layer = v[0];
            w.hasLayer = true;
        } else if (std::strcmp(key, "gl_ViewportIndex") == 0) {
            w.viewport = v[0];
            w.hasViewport = true;
        } else {
            w.primOut = v[0];
            w.hasPrim = true;
        }
        return true;
    }
    w.vals[key] = v;
    return true;
}

/* switch (x) { case k: name = rhs; break; default: name = rhs; break; }
 * Fall-through is only bare case labels. Every arm assigns the same name. */
bool rtLowerSwitch(RtWalk &w, const MGLStmt *st) {
    if (!st || st->kind != MGL_STMT_SWITCH || !st->u.switchx.cond ||
        !st->u.switchx.body || st->u.switchx.body->kind != MGL_STMT_COMPOUND)
        return false;
    const MGLStmt *body = st->u.switchx.body;
    struct Arm {
        int lab[4];
        int nlab;
        const MGLExpr *rhs;
        bool def;
        bool wrote;
    };
    Arm arms[8] = {};
    int narms = 0;
    Arm cur{};
    bool open = false;
    char key[96] = {};
    bool haveKey = false;
    for (uint32_t i = 0; i < body->u.compound.count; ++i) {
        const MGLStmt *s = body->u.compound.stmts[i];
        if (!s) return false;
        if (s->kind == MGL_STMT_CASE) {
            if (cur.wrote || cur.def) return false;
            int v = 0;
            if (!rtConstInt(s->u.casex.value, &v) || cur.nlab == 4) return false;
            cur.lab[cur.nlab++] = v;
            open = true;
            continue;
        }
        if (s->kind == MGL_STMT_DEFAULT) {
            if (open || cur.wrote) return false;
            cur.def = true;
            open = true;
            continue;
        }
        if (s->kind == MGL_STMT_BREAK) {
            if (!cur.wrote || narms == 8) return false;
            arms[narms++] = cur;
            cur = {};
            open = false;
            continue;
        }
        if (!open || cur.wrote || s->kind != MGL_STMT_EXPR || !s->u.expr.expr)
            return false;
        const MGLExpr *as = s->u.expr.expr;
        if (as->kind != MGL_EXPR_ASSIGN || as->u.assign.op != MGL_OP_ASSIGN ||
            !as->u.assign.lhs || !as->u.assign.rhs)
            return false;
        char k[96];
        if (!rtLhsKey(as->u.assign.lhs, k, sizeof(k))) return false;
        if (!haveKey) {
            std::snprintf(key, sizeof(key), "%s", k);
            haveKey = true;
        } else if (std::strcmp(key, k) != 0) {
            return false;
        }
        cur.rhs = as->u.assign.rhs;
        cur.wrote = true;
    }
    if (open || !haveKey || narms == 0) return false;
    int def = -1;
    for (int i = 0; i < narms; ++i) {
        if (!arms[i].def) continue;
        if (def >= 0) return false;
        def = i;
    }
    if (def < 0 || !arms[def].rhs) return false;
    std::vector<uint32_t> sel = rtEval(w, st->u.switchx.cond);
    if (sel.size() != 1u) return false;
    std::vector<uint32_t> val = rtEval(w, arms[def].rhs);
    if (val.empty()) return false;
    for (int i = 0; i < narms; ++i) {
        if (arms[i].def) continue;
        if (arms[i].nlab == 0 || !arms[i].rhs) return false;
        std::vector<uint32_t> rhs = rtEval(w, arms[i].rhs);
        if (rhs.size() != val.size()) return false;
        uint32_t cond = 0;
        for (int L = 0; L < arms[i].nlab; ++L) {
            RtSym eq{};
            eq.op = SYM_EQ;
            eq.a = sel[0];
            eq.b = rtLit(w.plan, static_cast<float>(arms[i].lab[L]));
            w.plan->sym.push_back(eq);
            const uint32_t eqId = static_cast<uint32_t>(w.plan->sym.size() - 1u);
            if (L == 0) {
                cond = eqId;
                continue;
            }
            RtSym either{};
            either.op = SYM_LOR;
            either.a = cond;
            either.b = eqId;
            w.plan->sym.push_back(either);
            cond = static_cast<uint32_t>(w.plan->sym.size() - 1u);
        }
        std::vector<uint32_t> next;
        for (size_t c = 0; c < val.size(); ++c) {
            RtSym pick{};
            pick.op = SYM_SEL;
            pick.a = cond;
            pick.b = rhs[c];
            pick.c = val[c];
            w.plan->sym.push_back(pick);
            next.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
        }
        val.swap(next);
    }
    return rtStoreKey(w, key, val);
}

bool rtWalk(RtWalk &w, const MGLStmt *st) {
    if (!st) return false;
    if (st->kind == MGL_STMT_SWITCH)
        return rtLowerSwitch(w, st);
    if (st->kind == MGL_STMT_COMPOUND) {
        for (uint32_t i = 0; i < st->u.compound.count; ++i)
            if (!rtWalk(w, st->u.compound.stmts[i])) return false;
        return true;
    }
    if (st->kind == MGL_STMT_IF) {
        /* One assignment, no else: x = cond ? rhs : x.
         * A larger then-body is emitted only when the condition is true. */
        if (!st->u.ifs.cond || !st->u.ifs.then) return false;
        if (st->u.ifs.else_) {
            const char *na = nullptr;
            const char *nb = nullptr;
            const MGLExpr *ra = nullptr;
            const MGLExpr *rb = nullptr;
            if (rtAssignEnds(st->u.ifs.then, &na, &ra) &&
                rtAssignEnds(st->u.ifs.else_, &nb, &rb) &&
                std::strcmp(na, nb) == 0) {
                std::vector<uint32_t> cond = rtEval(w, st->u.ifs.cond);
                std::vector<uint32_t> tv = rtEval(w, ra);
                std::vector<uint32_t> ev = rtEval(w, rb);
                if (cond.size() != 1u || tv.empty() || tv.size() != ev.size())
                    return false;
                std::vector<uint32_t> out;
                for (size_t i = 0; i < tv.size(); ++i) {
                    RtSym s{};
                    s.op = SYM_SEL;
                    s.a = cond[0];
                    s.b = tv[i];
                    s.c = ev[i];
                    w.plan->sym.push_back(s);
                    out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
                }
                return rtStoreKey(w, na, out);
            }
            if (!rtHasEmit(st->u.ifs.then) || !rtHasEmit(st->u.ifs.else_))
                return false;
            std::vector<uint32_t> gate = rtEval(w, st->u.ifs.cond);
            if (gate.size() != 1u) return false;
            RtSym neg{};
            neg.op = SYM_LNOT;
            neg.a = gate[0];
            w.plan->sym.push_back(neg);
            const uint32_t notId =
                static_cast<uint32_t>(w.plan->sym.size() - 1u);
            auto under = [&](const MGLStmt *body, uint32_t id) {
                uint32_t condId = id;
                if (w.hasCond) {
                    RtSym both{};
                    both.op = SYM_LAND;
                    both.a = w.cond;
                    both.b = condId;
                    w.plan->sym.push_back(both);
                    condId = static_cast<uint32_t>(w.plan->sym.size() - 1u);
                }
                const uint32_t saved = w.cond;
                const bool savedHas = w.hasCond;
                w.cond = condId;
                w.hasCond = true;
                const bool ok = rtWalk(w, body);
                w.cond = saved;
                w.hasCond = savedHas;
                return ok;
            };
            const bool okT = under(st->u.ifs.then, gate[0]);
            const bool okE = under(st->u.ifs.else_, notId);
            return okT && okE;
        }
        const MGLStmt *then = st->u.ifs.then;
        if (then->kind == MGL_STMT_COMPOUND && then->u.compound.count == 1u)
            then = then->u.compound.stmts[0];
        if (then && then->kind == MGL_STMT_EXPR && then->u.expr.expr &&
            then->u.expr.expr->kind == MGL_EXPR_ASSIGN &&
            then->u.expr.expr->u.assign.op == MGL_OP_ASSIGN &&
            then->u.expr.expr->u.assign.lhs &&
            then->u.expr.expr->u.assign.lhs->kind == MGL_EXPR_VAR_REF &&
            then->u.expr.expr->u.assign.lhs->u.var_ref.name) {
        const MGLExpr *as = then->u.expr.expr;
        if (rtIsPerPrim(as->u.assign.lhs->u.var_ref.name)) {
            const char *name = as->u.assign.lhs->u.var_ref.name;
            std::vector<uint32_t> cond = rtEval(w, st->u.ifs.cond);
            std::vector<uint32_t> rhs = rtEval(w, as->u.assign.rhs);
            if (cond.size() != 1u || rhs.size() != 1u) return false;
            RtSym s{};
            s.op = SYM_SEL;
            s.a = cond[0];
            s.b = rhs[0];
            s.c = rtPerPrimNow(w, name);
            w.plan->sym.push_back(s);
            const uint32_t id = static_cast<uint32_t>(w.plan->sym.size() - 1u);
            return rtStoreKey(w, name, {id});
        }
        auto old = w.vals.find(as->u.assign.lhs->u.var_ref.name);
        if (old == w.vals.end()) return false;
        std::vector<uint32_t> cond = rtEval(w, st->u.ifs.cond);
        std::vector<uint32_t> rhs = rtEval(w, as->u.assign.rhs);
        if (cond.size() != 1u || rhs.size() != old->second.size()) return false;
        std::vector<uint32_t> out;
        for (size_t i = 0; i < rhs.size(); ++i) {
            RtSym s{};
            s.op = SYM_SEL;
            s.a = cond[0];
            s.b = rhs[i];
            s.c = old->second[i];
            w.plan->sym.push_back(s);
            out.push_back(static_cast<uint32_t>(w.plan->sym.size() - 1u));
        }
        w.vals[as->u.assign.lhs->u.var_ref.name] = out;
        return true;
        }
        std::vector<uint32_t> gate = rtEval(w, st->u.ifs.cond);
        if (gate.size() != 1u) return false;
        uint32_t condId = gate[0];
        if (w.hasCond) {
            RtSym both{};
            both.op = SYM_LAND;
            both.a = w.cond;
            both.b = condId;
            w.plan->sym.push_back(both);
            condId = static_cast<uint32_t>(w.plan->sym.size() - 1u);
        }
        const uint32_t saved = w.cond;
        const bool savedHas = w.hasCond;
        w.cond = condId;
        w.hasCond = true;
        const bool ok = rtWalk(w, st->u.ifs.then);
        w.cond = saved;
        w.hasCond = savedHas;
        return ok;
    }
    if (st->kind == MGL_STMT_FOR) {
        if (rtAtomicArrayLoop(w, st)) return true;
        /* for (int i = 0; i < N; ++i) with N a constant in range.
         * The body sees i as that constant, so gl_in[i] is a fixed slot.
         * One loop may contain one other loop of the same shape. */
        if (!w.gs || w.ivDepth >= 2 || !st->u.loop.init || !st->u.loop.cond ||
            !st->u.loop.incr || !st->u.loop.body)
            return false;
        const MGLStmt *init = st->u.loop.init;
        if (init->kind != MGL_STMT_DECL || !init->u.decl.decl) return false;
        const MGLDecl *d = init->u.decl.decl;
        int start = 0;
        if (!d->name || !d->init || !rtConstInt(d->init, &start))
            return false;
        const MGLExpr *cond = st->u.loop.cond;
        if (cond->kind != MGL_EXPR_BINARY ||
            (cond->u.binary.op != MGL_OP_LT && cond->u.binary.op != MGL_OP_LE) ||
            !cond->u.binary.lhs || !cond->u.binary.rhs)
            return false;
        if (cond->u.binary.lhs->kind != MGL_EXPR_VAR_REF ||
            !cond->u.binary.lhs->u.var_ref.name ||
            std::strcmp(cond->u.binary.lhs->u.var_ref.name, d->name) != 0)
            return false;
        int end = 0;
        if (!rtConstInt(cond->u.binary.rhs, &end)) return false;
        const int n = cond->u.binary.op == MGL_OP_LE
                          ? (end - start + 1)
                          : (end - start);
        if (n < 1 || n > 8) return false;
        const MGLExpr *incr = st->u.loop.incr;
        if (incr->kind != MGL_EXPR_UNARY || incr->u.unary.op != MGL_OP_INC ||
            !incr->u.unary.operand ||
            incr->u.unary.operand->kind != MGL_EXPR_VAR_REF ||
            !incr->u.unary.operand->u.var_ref.name ||
            std::strcmp(incr->u.unary.operand->u.var_ref.name, d->name) != 0)
            return false;
        const bool had = w.vals.find(d->name) != w.vals.end();
        std::vector<uint32_t> oldv = had ? w.vals[d->name] : std::vector<uint32_t>{};
        for (int step = 0; step < n; ++step) {
            const int k = start + step;
            w.ivName[w.ivDepth] = d->name;
            w.ivVal[w.ivDepth] = k;
            w.ivDepth++;
            w.vals[d->name] = {rtLit(w.plan, static_cast<float>(k))};
            const bool ok = rtWalk(w, st->u.loop.body);
            w.ivDepth--;
            w.ivName[w.ivDepth] = nullptr;
            if (!ok) {
                if (had) w.vals[d->name] = oldv;
                else w.vals.erase(d->name);
                return false;
            }
        }
        if (had) w.vals[d->name] = oldv;
        else w.vals.erase(d->name);
        return true;
    }
    if (st->kind == MGL_STMT_DECL && st->u.decl.decl) {
        const MGLDecl *d = st->u.decl.decl;
        if (!d->name || !d->init) return false;
        std::vector<uint32_t> v = rtEval(w, d->init);
        if (v.empty()) return false;
        w.vals[d->name] = v;
        return true;
    }
    if (st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *e = st->u.expr.expr;
    if (e->kind == MGL_EXPR_CALL && e->u.call.name) {
        if (!w.gs) return false;
        if (std::strcmp(e->u.call.name, "imageStore") == 0) {
            if (w.plan->imageStore || e->u.call.arg_count != 3u) return false;
            const MGLExpr *img = e->u.call.args[0];
            if (!img || img->kind != MGL_EXPR_VAR_REF || !img->u.var_ref.name ||
                !rtImageBinding1(w, img->u.var_ref.name) ||
                !rtIvec2Zero(e->u.call.args[1]))
                return false;
            std::vector<uint32_t> val = rtEval(w, e->u.call.args[2]);
            if (!rtFourLits(w.plan, val, w.plan->imageVal)) return false;
            w.plan->imageStore = true;
            return true;
        }
        if (std::strcmp(e->u.call.name, "atomicCounterIncrement") == 0) {
            if (w.plan->atomicInc || w.plan->atomicRet != 0 ||
                e->u.call.arg_count != 1u)
                return false;
            const MGLExpr *arg = e->u.call.args[0];
            if (!arg || arg->kind != MGL_EXPR_VAR_REF || !arg->u.var_ref.name)
                return false;
            if (!rtAtomicBinding0(w, arg->u.var_ref.name)) return false;
            w.plan->atomicInc = true;
            return true;
        }
        if (std::strcmp(e->u.call.name, "EmitVertex") == 0 ||
            std::strcmp(e->u.call.name, "EmitStreamVertex") == 0) {
            if (!w.hasPos) return false;
            int stream = 0;
            if (std::strcmp(e->u.call.name, "EmitStreamVertex") == 0) {
                if (e->u.call.arg_count != 1u ||
                    !rtConstInt(e->u.call.args[0], &stream) ||
                    stream < 0 || stream > 1)
                    return false;
            }
            RtSnap s{};
            for (int i = 0; i < 4; ++i) s.pos[i] = w.pos[i];
            s.cull = w.hasCull ? w.cull : rtLit(w.plan, 0.f);
            s.hasCull = w.hasCull;
            s.layer = w.hasLayer ? w.layer : rtLit(w.plan, 0.f);
            s.hasLayer = w.hasLayer;
            s.viewport = w.hasViewport ? w.viewport : rtLit(w.plan, 0.f);
            s.hasViewport = w.hasViewport;
            s.primOut = w.hasPrim ? w.primOut : rtLit(w.plan, 0.f);
            s.hasPrim = w.hasPrim;
            s.cond = w.cond;
            s.hasCond = w.hasCond;
            s.stream = static_cast<uint32_t>(stream);
            s.vary = w.vals;
            s.vary["gl_Position"] = {w.pos[0], w.pos[1], w.pos[2], w.pos[3]};
            if (stream == 0) w.strip.push_back(std::move(s));
            else w.strip1.push_back(std::move(s));
            return true;
        }
        if (std::strcmp(e->u.call.name, "EndPrimitive") == 0)
            return rtFlush(w);
        if (std::strcmp(e->u.call.name, "EndStreamPrimitive") == 0) {
            int stream = 0;
            if (e->u.call.arg_count != 1u ||
                !rtConstInt(e->u.call.args[0], &stream) ||
                stream < 0 || stream > 1)
                return false;
            if (stream == 1) std::swap(w.strip, w.strip1);
            const bool ok = rtFlush(w);
            if (stream == 1) std::swap(w.strip, w.strip1);
            return ok;
        }
        return false;
    }
    if (e->kind == MGL_EXPR_ASSIGN && e->u.assign.op == MGL_OP_ASSIGN)
        return rtAssign(w, e->u.assign.lhs, e->u.assign.rhs);
    if (e->kind == MGL_EXPR_ASSIGN)
        return rtCompoundAssign(w, e);
    return false;
}

/* A VS `out T name[N]` written with the same attribute at every index
 * is the GS per-vertex input of that name. */
void rtPromoteVsArrays(RtWalk &w) {
    std::map<std::string, int> hi;
    for (const auto &kv : w.vals) {
        const size_t at = kv.first.rfind('@');
        if (at == std::string::npos || at == 0u) continue;
        const int idx = std::atoi(kv.first.c_str() + at + 1u);
        const std::string base = kv.first.substr(0, at);
        auto it = hi.find(base);
        if (it == hi.end() || idx > it->second) hi[base] = idx;
    }
    for (const auto &p : hi) {
        if (p.second < 0) continue;
        const auto z = w.vals.find(p.first + "@0");
        if (z == w.vals.end() || z->second.empty()) continue;
        bool ok = true;
        for (int idx = 0; ok && idx <= p.second; ++idx) {
            char key[96];
            std::snprintf(key, sizeof(key), "%s@%d", p.first.c_str(), idx);
            auto it = w.vals.find(key);
            if (it == w.vals.end() || it->second.size() != z->second.size()) {
                ok = false;
                break;
            }
            for (size_t c = 0; c < z->second.size(); ++c) {
                const uint32_t a = z->second[c];
                const uint32_t b = it->second[c];
                if (a >= w.plan->sym.size() || b >= w.plan->sym.size()) {
                    ok = false;
                    break;
                }
                const RtSym &x = w.plan->sym[a];
                const RtSym &y = w.plan->sym[b];
                if (x.op != SYM_ATTR || y.op != SYM_ATTR ||
                    x.loc != y.loc || x.comp != y.comp) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok || p.second == 0) w.vals[p.first] = z->second;
    }
}

/* One plain int or float vector. Two of them fail the walk. */
bool rtOnePlainUniform(const MGLTranslationUnit *gs, MeshRtPlan *plan) {
    const MGLDecl *found = nullptr;
    for (uint32_t i = 0; i < gs->decl_count; ++i) {
        const MGLDecl *d = gs->decls[i];
        if (!d || !d->name || d->body || !d->type) continue;
        if ((d->qualifiers & MGL_AST_Q_UNIFORM) == 0u) continue;
        if (d->qualifiers & (MGL_AST_Q_BUFFER | MGL_AST_Q_IN | MGL_AST_Q_OUT))
            continue;
        if (d->array_count != 0u || d->type->mat_cols != 0) continue;
        if (d->type->base != MGL_AST_TYPE_INT &&
            d->type->base != MGL_AST_TYPE_FLOAT)
            continue;
        const int comps = d->type->vec_size > 0 ? d->type->vec_size : 1;
        if (comps < 1 || comps > 4) continue;
        if (found) return false;
        found = d;
    }
    if (!found) return true;
    std::snprintf(plan->plainName, sizeof(plan->plainName), "%s", found->name);
    plan->plainComps = static_cast<uint32_t>(
        found->type->vec_size > 0 ? found->type->vec_size : 1);
    plan->plainInt = found->type->base == MGL_AST_TYPE_INT;
    return true;
}

/* `o = uintAttrib + atomicCounterIncrement/Decrement` into separate uint XFB.
 * The two counters share binding 0 at the offsets named by the shader. */
bool meshXfbAtomicPlan(const MGLTranslationUnit *gsTU,
                       const MGLTranslationUnit *vsTU,
                       uint32_t outTopo,
                       uint32_t maxVerts,
                       uint32_t maxPrims,
                       MeshRtPlan *plan) {
    if (!gsTU || !vsTU || !plan) return false;
    if (outTopo != MGL_MESH_GS_OUT_POINTS) return false;
    if (gsTU->layout_primitive != MGL_AST_GS_IN_POINTS) return false;
    if (gsTU->layout_invocations > 1) return false;
    if (maxVerts < 1u || maxPrims < 1u) return false;
    const MGLDecl *attr = nullptr;
    const MGLDecl *vsOut = nullptr;
    for (uint32_t i = 0; i < vsTU->decl_count; ++i) {
        const MGLDecl *d = vsTU->decls[i];
        if (!d || !d->name || d->body || !d->type || d->array_count != 0u)
            continue;
        if (d->type->base != MGL_AST_TYPE_UINT) continue;
        if (d->type->vec_size > 1) return false;
        if ((d->qualifiers & MGL_AST_Q_IN) != 0u) {
            if (attr) return false;
            if (d->layout_location > 0) return false;
            attr = d;
        } else if ((d->qualifiers & MGL_AST_Q_OUT) != 0u) {
            if (vsOut) return false;
            vsOut = d;
        }
    }
    if (!attr || !vsOut) return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND ||
        vsBody->u.compound.count != 1u)
        return false;
    const MGLStmt *vsAs = vsBody->u.compound.stmts[0];
    if (!vsAs || vsAs->kind != MGL_STMT_EXPR || !vsAs->u.expr.expr) return false;
    const MGLExpr *as = vsAs->u.expr.expr;
    if (as->kind != MGL_EXPR_ASSIGN || as->u.assign.op != MGL_OP_ASSIGN ||
        !as->u.assign.lhs || !as->u.assign.rhs ||
        as->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
        as->u.assign.rhs->kind != MGL_EXPR_VAR_REF ||
        !as->u.assign.lhs->u.var_ref.name || !as->u.assign.rhs->u.var_ref.name ||
        std::strcmp(as->u.assign.lhs->u.var_ref.name, vsOut->name) != 0 ||
        std::strcmp(as->u.assign.rhs->u.var_ref.name, attr->name) != 0)
        return false;
    const MGLDecl *acInc = nullptr;
    const MGLDecl *acDec = nullptr;
    for (uint32_t i = 0; i < gsTU->decl_count; ++i) {
        const MGLDecl *d = gsTU->decls[i];
        if (!d || !d->name || d->body || !d->type) continue;
        if ((d->qualifiers & MGL_AST_Q_UNIFORM) == 0u) continue;
        if (d->type->base != MGL_AST_TYPE_ATOMIC_UINT) continue;
        if (d->array_count != 0u || d->layout_binding != 0) return false;
        if (d->layout_offset == 8) {
            if (acInc) return false;
            acInc = d;
        } else if (d->layout_offset == 16) {
            if (acDec) return false;
            acDec = d;
        } else {
            return false;
        }
    }
    if (!acInc || !acDec) return false;
    const MGLStmt *gsBody = meshMainBody(gsTU);
    if (!gsBody || gsBody->kind != MGL_STMT_COMPOUND ||
        gsBody->u.compound.count != 3u)
        return false;
    auto matchAdd = [&](const MGLStmt *st, const char *fn, const char *counter,
                        const char **outName) -> bool {
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *e = st->u.expr.expr;
        if (e->kind != MGL_EXPR_ASSIGN || e->u.assign.op != MGL_OP_ASSIGN ||
            !e->u.assign.lhs || !e->u.assign.rhs ||
            e->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
            !e->u.assign.lhs->u.var_ref.name)
            return false;
        const MGLExpr *rhs = e->u.assign.rhs;
        if (rhs->kind != MGL_EXPR_BINARY || rhs->u.binary.op != MGL_OP_ADD ||
            !rhs->u.binary.lhs || !rhs->u.binary.rhs)
            return false;
        const MGLExpr *ix = rhs->u.binary.lhs;
        int slot = 1;
        if (ix->kind != MGL_EXPR_INDEX || !ix->u.index.object ||
            ix->u.index.object->kind != MGL_EXPR_VAR_REF ||
            !ix->u.index.object->u.var_ref.name || !ix->u.index.index ||
            std::strcmp(ix->u.index.object->u.var_ref.name, vsOut->name) != 0 ||
            !rtConstInt(ix->u.index.index, &slot) || slot != 0)
            return false;
        const MGLExpr *call = rhs->u.binary.rhs;
        if (call->kind != MGL_EXPR_CALL || !call->u.call.name ||
            std::strcmp(call->u.call.name, fn) != 0 ||
            call->u.call.arg_count != 1u || !call->u.call.args ||
            !call->u.call.args[0] ||
            call->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
            !call->u.call.args[0]->u.var_ref.name ||
            std::strcmp(call->u.call.args[0]->u.var_ref.name, counter) != 0)
            return false;
        *outName = e->u.assign.lhs->u.var_ref.name;
        return true;
    };
    const char *incName = nullptr;
    const char *decName = nullptr;
    if (!matchAdd(gsBody->u.compound.stmts[0], "atomicCounterIncrement",
                  acInc->name, &incName) ||
        !matchAdd(gsBody->u.compound.stmts[1], "atomicCounterDecrement",
                  acDec->name, &decName))
        return false;
    const MGLStmt *emit = gsBody->u.compound.stmts[2];
    if (!emit || emit->kind != MGL_STMT_EXPR || !emit->u.expr.expr ||
        emit->u.expr.expr->kind != MGL_EXPR_CALL ||
        !emit->u.expr.expr->u.call.name ||
        std::strcmp(emit->u.expr.expr->u.call.name, "EmitVertex") != 0)
        return false;
    plan->inVerts = 1u;
    plan->outVerts = 1u;
    plan->atomicPair = true;
    plan->atomicPairOff[0] = 8u;
    plan->atomicPairOff[1] = 16u;
    plan->uattrLoc = attr->layout_location < 0
                         ? 0u
                         : static_cast<uint32_t>(attr->layout_location);
    auto sym = [&](uint32_t kind) {
        RtSym s{};
        s.op = SYM_ACPAIR;
        s.c = kind;
        plan->sym.push_back(s);
        return static_cast<uint32_t>(plan->sym.size() - 1u);
    };
    RtSnap snap{};
    uint32_t z = rtLit(plan, 0.f);
    uint32_t o = rtLit(plan, 1.f);
    snap.pos[0] = z;
    snap.pos[1] = z;
    snap.pos[2] = z;
    snap.pos[3] = o;
    snap.vary[incName] = {sym(1u)};
    snap.vary[decName] = {sym(2u)};
    plan->kept.push_back(std::move(snap));
    return true;
}

/* Points, lines, or triangles in. One invocation. Triangle or line out.
 * `for (int i = A; i < B; ++i)` and `i <= B` unroll when the trip count
 * is at most 8. One such loop may contain one other. Deeper loops fail. */
bool meshSwizzle4(const MGLExpr *e, const char *array, const char *iv) {
    const char *fields[4] = {"x", "y", "z", "w"};
    const MGLExpr *leaf[4] = {};
    const MGLExpr *cur = e;
    for (int i = 3; i >= 1; --i) {
        if (!cur || cur->kind != MGL_EXPR_BINARY || cur->u.binary.op != MGL_OP_ADD)
            return false;
        leaf[i] = cur->u.binary.rhs;
        cur = cur->u.binary.lhs;
    }
    leaf[0] = cur;
    for (int i = 0; i < 4; ++i) {
        const MGLExpr *m = leaf[i];
        if (!m || m->kind != MGL_EXPR_MEMBER || !m->u.member.field ||
            std::strcmp(m->u.member.field, fields[i]) != 0 ||
            !m->u.member.object || m->u.member.object->kind != MGL_EXPR_INDEX)
            return false;
        const MGLExpr *ix = m->u.member.object;
        if (!ix->u.index.object || ix->u.index.object->kind != MGL_EXPR_VAR_REF ||
            !ix->u.index.object->u.var_ref.name ||
            std::strcmp(ix->u.index.object->u.var_ref.name, array) != 0 ||
            !ix->u.index.index || ix->u.index.index->kind != MGL_EXPR_VAR_REF ||
            !ix->u.index.index->u.var_ref.name ||
            std::strcmp(ix->u.index.index->u.var_ref.name, iv) != 0)
            return false;
    }
    return true;
}

bool meshUniformSumPlan(const MGLTranslationUnit *gsTU,
                        const MGLTranslationUnit *vsTU,
                        uint32_t outTopo,
                        uint32_t maxVerts,
                        MeshRtPlan *plan) {
    if (!gsTU || !vsTU || !plan) return false;
    if (outTopo != MGL_MESH_GS_OUT_POINTS || maxVerts < 1u) return false;
    if (gsTU->layout_primitive != MGL_AST_GS_IN_POINTS) return false;
    if (gsTU->layout_invocations > 1) return false;
    const MGLDecl *arr = nullptr;
    const MGLDecl *out = nullptr;
    for (uint32_t i = 0; i < gsTU->decl_count; ++i) {
        const MGLDecl *d = gsTU->decls[i];
        if (!d || !d->name || d->body || !d->type) continue;
        if (d->name[0] == 'g' && d->name[1] == 'l' && d->name[2] == '_') continue;
        if ((d->qualifiers & MGL_AST_Q_UNIFORM) != 0u) {
            if (arr) return false;
            if (d->type->base != MGL_AST_TYPE_INT || d->type->vec_size != 4 ||
                d->array_count != 1u || !d->array_dims || d->array_dims[0] != 1024u)
                return false;
            arr = d;
        } else if ((d->qualifiers & MGL_AST_Q_OUT) != 0u) {
            if (out) return false;
            if (d->type->base != MGL_AST_TYPE_UINT || d->type->vec_size > 1 ||
                d->array_count != 0u)
                return false;
            out = d;
        }
    }
    if (!arr || !out || !arr->name || !out->name) return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u)
        return false;
    const MGLStmt *vsSt = vsBody->u.compound.stmts[0];
    if (!vsSt || vsSt->kind != MGL_STMT_EXPR || !vsSt->u.expr.expr) return false;
    const MGLExpr *vsAs = vsSt->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || vsAs->u.assign.op != MGL_OP_ASSIGN ||
        !vsAs->u.assign.lhs || !vsAs->u.assign.rhs ||
        vsAs->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
        !vsAs->u.assign.lhs->u.var_ref.name ||
        std::strcmp(vsAs->u.assign.lhs->u.var_ref.name, "gl_Position") != 0)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (ctor->kind != MGL_EXPR_CALL || !ctor->u.call.name ||
        std::strcmp(ctor->u.call.name, "vec4") != 0 || ctor->u.call.arg_count != 4u)
        return false;
    int lit[4] = {};
    for (int c = 0; c < 4; ++c) {
        if (!rtConstInt(ctor->u.call.args[c], &lit[c])) return false;
    }
    if (lit[0] != 0 || lit[1] != 0 || lit[2] != 0 || lit[3] != 1) return false;
    const MGLStmt *gsBody = meshMainBody(gsTU);
    if (!gsBody || gsBody->kind != MGL_STMT_COMPOUND || gsBody->u.compound.count != 7u)
        return false;
    const MGLStmt *const *st = gsBody->u.compound.stmts;
    const MGLDecl *acc = (st[0] && st[0]->kind == MGL_STMT_DECL) ? st[0]->u.decl.decl : nullptr;
    int zero = -1;
    if (!acc || !acc->name || !acc->type || !acc->init ||
        acc->type->base != MGL_AST_TYPE_UINT || acc->type->vec_size > 1 ||
        !rtConstInt(acc->init, &zero) || zero != 0)
        return false;
    const MGLStmt *loop = st[1];
    if (!loop || loop->kind != MGL_STMT_FOR || !loop->u.loop.init ||
        !loop->u.loop.cond || !loop->u.loop.incr || !loop->u.loop.body)
        return false;
    const MGLStmt *init = loop->u.loop.init;
    if (init->kind != MGL_STMT_DECL || !init->u.decl.decl) return false;
    const MGLDecl *iv = init->u.decl.decl;
    int start = -1;
    if (!iv->name || !iv->init || !rtConstInt(iv->init, &start) || start != 0)
        return false;
    const MGLExpr *cond = loop->u.loop.cond;
    int end = 0;
    if (cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_LT ||
        !cond->u.binary.lhs || cond->u.binary.lhs->kind != MGL_EXPR_VAR_REF ||
        !cond->u.binary.lhs->u.var_ref.name ||
        std::strcmp(cond->u.binary.lhs->u.var_ref.name, iv->name) != 0 ||
        !rtConstInt(cond->u.binary.rhs, &end) || end != 1024)
        return false;
    const MGLExpr *incr = loop->u.loop.incr;
    if (incr->kind != MGL_EXPR_UNARY || incr->u.unary.op != MGL_OP_INC ||
        !incr->u.unary.operand || incr->u.unary.operand->kind != MGL_EXPR_VAR_REF ||
        !incr->u.unary.operand->u.var_ref.name ||
        std::strcmp(incr->u.unary.operand->u.var_ref.name, iv->name) != 0)
        return false;
    const MGLStmt *step = loop->u.loop.body;
    if (step && step->kind == MGL_STMT_COMPOUND && step->u.compound.count == 1u)
        step = step->u.compound.stmts[0];
    if (!step || step->kind != MGL_STMT_EXPR || !step->u.expr.expr) return false;
    const MGLExpr *add = step->u.expr.expr;
    if (add->kind != MGL_EXPR_ASSIGN || add->u.assign.op != MGL_OP_ADD_ASSIGN ||
        !add->u.assign.lhs || add->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
        !add->u.assign.lhs->u.var_ref.name ||
        std::strcmp(add->u.assign.lhs->u.var_ref.name, acc->name) != 0)
        return false;
    const MGLExpr *cast = add->u.assign.rhs;
    if (!cast || cast->kind != MGL_EXPR_CALL || !cast->u.call.name ||
        std::strcmp(cast->u.call.name, "uint") != 0 || cast->u.call.arg_count != 1u ||
        !meshSwizzle4(cast->u.call.args[0], arr->name, iv->name))
        return false;
    auto assignName = [](const MGLStmt *s, const char *lhs) -> const MGLExpr * {
        if (!s || s->kind != MGL_STMT_EXPR || !s->u.expr.expr) return nullptr;
        const MGLExpr *e = s->u.expr.expr;
        if (e->kind != MGL_EXPR_ASSIGN || e->u.assign.op != MGL_OP_ASSIGN ||
            !e->u.assign.lhs || e->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
            !e->u.assign.lhs->u.var_ref.name ||
            std::strcmp(e->u.assign.lhs->u.var_ref.name, lhs) != 0)
            return nullptr;
        return e->u.assign.rhs;
    };
    const MGLExpr *sumRhs = assignName(st[2], out->name);
    if (!sumRhs || sumRhs->kind != MGL_EXPR_VAR_REF || !sumRhs->u.var_ref.name ||
        std::strcmp(sumRhs->u.var_ref.name, acc->name) != 0)
        return false;
    const MGLExpr *ps = assignName(st[3], "gl_PointSize");
    int psz = 0;
    if (!ps || !rtConstInt(ps, &psz) || psz != 1) return false;
    const MGLExpr *pos = assignName(st[4], "gl_Position");
    if (!pos || pos->kind != MGL_EXPR_MEMBER || !pos->u.member.field ||
        std::strcmp(pos->u.member.field, "gl_Position") != 0 ||
        !pos->u.member.object || pos->u.member.object->kind != MGL_EXPR_INDEX)
        return false;
    const MGLExpr *gin = pos->u.member.object;
    int slot = -1;
    if (!gin->u.index.object || gin->u.index.object->kind != MGL_EXPR_VAR_REF ||
        !gin->u.index.object->u.var_ref.name ||
        std::strcmp(gin->u.index.object->u.var_ref.name, "gl_in") != 0 ||
        !rtConstInt(gin->u.index.index, &slot) || slot != 0)
        return false;
    auto isCall = [](const MGLStmt *s, const char *name) -> bool {
        if (!s || s->kind != MGL_STMT_EXPR || !s->u.expr.expr) return false;
        const MGLExpr *e = s->u.expr.expr;
        return e->kind == MGL_EXPR_CALL && e->u.call.name &&
               std::strcmp(e->u.call.name, name) == 0 && e->u.call.arg_count == 0u;
    };
    if (!isCall(st[5], "EmitVertex") || !isCall(st[6], "EndPrimitive")) return false;
    plan->uniformSum = true;
    plan->uniformSumN = 1024u;
    plan->inVerts = 1u;
    plan->outVerts = 1u;
    return true;
}

/* if/else records both sides. Only one side runs, so the vertex limit is
 * the larger side plus anything emitted outside the branch. */
uint32_t rtWorstEmitted(const MeshRtPlan *plan) {
    if (!plan) return 0;
    uint32_t plain = 0;
    uint32_t ids[8];
    uint32_t n[8] = {};
    uint32_t groups = 0;
    for (const RtSnap &s : plan->kept) {
        if (!s.hasCond) {
            ++plain;
            continue;
        }
        uint32_t g = 0;
        for (; g < groups; ++g)
            if (ids[g] == s.cond) break;
        if (g == groups) {
            if (groups == 8u)
                return static_cast<uint32_t>(plan->kept.size());
            ids[groups] = s.cond;
            n[groups] = 0;
            ++groups;
        }
        ++n[g];
    }
    uint8_t used[8] = {};
    uint32_t live = plain;
    for (uint32_t g = 0; g < groups; ++g) {
        if (used[g]) continue;
        uint32_t pair = groups;
        if (ids[g] < plan->sym.size() && plan->sym[ids[g]].op == SYM_LNOT) {
            const uint32_t src = plan->sym[ids[g]].a;
            for (uint32_t h = 0; h < groups; ++h)
                if (ids[h] == src) { pair = h; break; }
        } else {
            for (uint32_t h = 0; h < groups; ++h) {
                if (ids[h] >= plan->sym.size()) continue;
                const RtSym &o = plan->sym[ids[h]];
                if (o.op == SYM_LNOT && o.a == ids[g]) { pair = h; break; }
            }
        }
        if (pair < groups && pair != g) {
            live += n[g] > n[pair] ? n[g] : n[pair];
            used[g] = 1;
            used[pair] = 1;
        } else {
            live += n[g];
            used[g] = 1;
        }
    }
    return live;
}

bool meshRuntimePlan(const MGLTranslationUnit *gsTU,
                     const MGLTranslationUnit *vsTU,
                     uint32_t outTopo,
                     uint32_t maxVerts,
                     uint32_t maxPrims,
                     MeshRtPlan *plan) {
    if (!gsTU || !vsTU || !plan) return false;
    uint32_t inVerts = 0;
    /* The parser stores `layout(triangles) in` as the shared TES
     * triangles tag. GS_IN_TRIANGLES is accepted as well. */
    if (outTopo == MGL_MESH_GS_OUT_POINTS) plan->outVerts = 1u;
    else if (outTopo == MGL_MESH_GS_OUT_LINES) plan->outVerts = 2u;
    else if (outTopo == MGL_MESH_GS_OUT_TRIANGLES) plan->outVerts = 3u;
    else return false;
    if (gsTU->layout_primitive == MGL_AST_GS_IN_POINTS) inVerts = 1u;
    else if (gsTU->layout_primitive == MGL_AST_GS_IN_LINES) inVerts = 2u;
    else if (gsTU->layout_primitive == MGL_AST_GS_IN_TRIANGLES ||
             gsTU->layout_primitive == MGL_AST_TES_TRIANGLES)
        inVerts = 3u;
    else return false;
    /* layout(invocations=N) launches N mesh threadgroups. */
    const MGLStmt *vsMain = meshMainBody(vsTU);
    const MGLStmt *gsMain = meshMainBody(gsTU);
    if (!vsMain || !gsMain) return false;
    plan->inVerts = inVerts;
    RtWalk w{};
    w.plan = plan;
    w.inVerts = inVerts;
    if (!rtCollectAttribs(vsTU, w)) return false;
    if (!rtWalk(w, vsMain)) return false;
    if (!w.hasPos) return false;
    rtPromoteVsArrays(w);
    for (int i = 0; i < 4; ++i) plan->glPos[i] = w.pos[i];
    plan->hasGlPos = true;
    w.vsOut = w.vals;
    w.gs = true;
    w.gsTU = gsTU;
    w.hasPos = false;
    w.hasCull = false;
    if (!rtOnePlainUniform(gsTU, plan)) return false;
    if (plan->plainComps != 0u) {
        std::vector<uint32_t> ids;
        for (uint32_t c = 0; c < plan->plainComps; ++c) {
            RtSym s{};
            s.op = SYM_PLAIN;
            s.comp = static_cast<uint8_t>(c);
            plan->sym.push_back(s);
            ids.push_back(static_cast<uint32_t>(plan->sym.size() - 1u));
        }
        w.vals[plan->plainName] = ids;
    }
    if (!rtWalk(w, gsMain)) return false;
    if (!rtFlush(w)) return false;
    std::swap(w.strip, w.strip1);
    if (!rtFlush(w)) return false;
    std::swap(w.strip, w.strip1);
    if (plan->kept.empty()) return false;
    const uint32_t vpp = plan->outVerts ? plan->outVerts : 3u;
    if (plan->kept.size() % vpp != 0u) return false;
    const uint32_t live = rtWorstEmitted(plan);
    if (live > maxVerts) return false;
    if (vpp != 0u && live / vpp > maxPrims) return false;
    return true;
}

struct MeshRtExtra {
    llvm::Value *ssboVec = nullptr;
    llvm::Value *texVec = nullptr;
    llvm::Value *uboVec = nullptr;
    llvm::Value *uboCol[16] = {};
    llvm::Value *pairInc = nullptr;
    llvm::Value *pairDec = nullptr;
    llvm::Value *invocId = nullptr;
    llvm::Value *primIn = nullptr;
};

llvm::Value *rtCode(llvm::IRBuilder<> &b, llvm::Module &mod,
                    const MeshRtPlan &plan, std::vector<llvm::Value *> &memo,
                    uint32_t id, llvm::Value *paramsPtr, llvm::Value *vbuf0,
                    llvm::Value *vbuf1,                     llvm::Value *vertexId, llvm::Value *instId,
                    llvm::Value *const *slotVerts,
                    const MeshRtExtra *extra = nullptr) {
    if (id >= plan.sym.size()) return nullptr;
    if (memo[id]) return memo[id];
    const RtSym &s = plan.sym[id];
    llvm::Type *f32 = b.getFloatTy();
    llvm::Value *v = nullptr;
    if (s.op == SYM_LIT) {
        v = llvm::ConstantFP::get(f32, s.lit);
    } else if (s.op == SYM_ATTR) {
        const uint32_t base = static_cast<uint32_t>(offsetof(MGLMeshGSParams, attribs)) +
                              static_cast<uint32_t>(s.loc) * static_cast<uint32_t>(sizeof(MGLMeshVertexAttribPull));
        llvm::Value *stride = loadParamsFieldI32(b, paramsPtr, base + offsetof(MGLMeshVertexAttribPull, stride));
        llvm::Value *offset = loadParamsFieldI32(b, paramsPtr, base + offsetof(MGLMeshVertexAttribPull, offset));
        llvm::Value *divisor = loadParamsFieldI32(b, paramsPtr, base + offsetof(MGLMeshVertexAttribPull, divisor));
        llvm::Value *slot = loadParamsFieldI32(b, paramsPtr, base + offsetof(MGLMeshVertexAttribPull, buffer_slot));
        llvm::Value *useInst = b.CreateICmpNE(divisor, b.getInt32(0));
        llvm::Value *safeDiv = b.CreateSelect(useInst, divisor, b.getInt32(1));
        llvm::Value *elem = b.CreateSelect(useInst, b.CreateUDiv(instId, safeDiv), vertexId);
        llvm::Value *buf = b.CreateSelect(b.CreateICmpEQ(slot, b.getInt32(1)), vbuf1, vbuf0);
        llvm::Value *byteOff = b.CreateAdd(
            b.CreateAdd(b.CreateMul(b.CreateZExt(elem, b.getInt64Ty()),
                                    b.CreateZExt(stride, b.getInt64Ty())),
                        b.CreateZExt(offset, b.getInt64Ty())),
            b.getInt64(static_cast<uint64_t>(s.comp) * 4u));
        llvm::Value *p = b.CreateBitCast(b.CreateGEP(b.getInt8Ty(), buf, byteOff),
                                         f32->getPointerTo(1));
        v = b.CreateAlignedLoad(f32, p, llvm::Align(4));
    } else if (s.op == SYM_ATSLOT) {
        if (!slotVerts || s.loc >= plan.inVerts) return nullptr;
        std::vector<llvm::Value *> local(plan.sym.size(), nullptr);
        v = rtCode(b, mod, plan, local, s.a, paramsPtr, vbuf0, vbuf1,
                   slotVerts[s.loc], instId, slotVerts);
    } else if (s.op == SYM_INPOS) {
        if (!slotVerts || s.comp > 3u || !plan.hasGlPos)
            return nullptr;
        llvm::Value *slotVid = nullptr;
        if (s.loc == 0xFFFFu) {
            if (!extra || !extra->invocId || plan.inVerts == 0u)
                return nullptr;
            slotVid = slotVerts[0];
            for (uint32_t si = 1u; si < plan.inVerts; ++si) {
                slotVid = b.CreateSelect(
                    b.CreateICmpEQ(extra->invocId, b.getInt32(si)),
                    slotVerts[si], slotVid);
            }
        } else if (s.loc >= plan.inVerts) {
            return nullptr;
        } else {
            slotVid = slotVerts[s.loc];
        }
        std::vector<llvm::Value *> local(plan.sym.size(), nullptr);
        v = rtCode(b, mod, plan, local, plan.glPos[s.comp], paramsPtr, vbuf0, vbuf1,
                   slotVid, instId, slotVerts);
    } else if (s.op == SYM_INST || s.op == SYM_BASE) {
        llvm::Value *base = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, base_instance));
        llvm::Value *baseF = b.CreateUIToFP(base, f32);
        if (s.op == SYM_BASE) {
            v = baseF;
        } else {
            /* instId includes baseinstance. gl_InstanceID does not. */
            v = b.CreateFSub(b.CreateUIToFP(instId, f32), baseF);
        }
    } else if (s.op == SYM_VID) {
        v = b.CreateUIToFP(vertexId, f32);
    } else if (s.op == SYM_INVOC) {
        llvm::Value *id = (extra && extra->invocId) ? extra->invocId : b.getInt32(0);
        v = b.CreateUIToFP(id, f32);
    } else if (s.op == SYM_PRIMIN) {
        llvm::Value *id = (extra && extra->primIn) ? extra->primIn : b.getInt32(0);
        v = b.CreateUIToFP(id, f32);
    } else if (s.op == SYM_LNOT) {
        llvm::Value *a = rtCode(b, mod, plan, memo, s.a, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        if (!a) return nullptr;
        if (!a->getType()->isIntegerTy(1))
            a = b.CreateFCmpONE(a, llvm::ConstantFP::get(f32, 0.0));
        v = b.CreateNot(a);
    } else if (s.op == SYM_SQRT) {
        llvm::Value *a = rtCode(b, mod, plan, memo, s.a, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        if (!a) return nullptr;
        v = b.CreateIntrinsic(llvm::Intrinsic::sqrt, {f32}, {a});
    } else if (s.op == SYM_FLOOR) {
        llvm::Value *a = rtCode(b, mod, plan, memo, s.a, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        if (!a) return nullptr;
        v = b.CreateIntrinsic(llvm::Intrinsic::floor, {f32}, {a});
    } else if (const char *airFn = rtAirUnaryFn(s.op)) {
        llvm::Value *a = rtCode(b, mod, plan, memo, s.a, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        if (!a) return nullptr;
        llvm::FunctionType *ft = llvm::FunctionType::get(f32, {f32}, false);
        v = b.CreateCall(mod.getOrInsertFunction(airFn, ft), {a});
    } else if (s.op == SYM_POW) {
        llvm::Value *a = rtCode(b, mod, plan, memo, s.a, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        llvm::Value *c = rtCode(b, mod, plan, memo, s.b, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        if (!a || !c) return nullptr;
        llvm::FunctionType *ft = llvm::FunctionType::get(f32, {f32, f32}, false);
        v = b.CreateCall(mod.getOrInsertFunction("air.fast_pow.f32", ft), {a, c});
    } else if (s.op == SYM_ATAN2) {
        llvm::Value *a = rtCode(b, mod, plan, memo, s.a, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        llvm::Value *c = rtCode(b, mod, plan, memo, s.b, paramsPtr, vbuf0, vbuf1,
                                vertexId, instId, slotVerts, extra);
        if (!a || !c) return nullptr;
        llvm::FunctionType *ft = llvm::FunctionType::get(f32, {f32, f32}, false);
        v = b.CreateCall(mod.getOrInsertFunction("air.fast_atan2.f32", ft), {a, c});
    } else if (s.op == SYM_SSBO || s.op == SYM_TEX || s.op == SYM_UBO) {
        llvm::Value *src = nullptr;
        if (extra && s.op == SYM_SSBO) src = extra->ssboVec;
        else if (extra && s.op == SYM_TEX) src = extra->texVec;
        else if (extra && s.op == SYM_UBO && s.loc < 16u && extra->uboCol[s.loc])
            src = extra->uboCol[s.loc];
        else if (extra) src = extra->uboVec;
        if (!src || s.comp > 3u) return nullptr;
        v = b.CreateExtractElement(src, b.getInt32(s.comp));
        if (s.op == SYM_UBO && s.c != 0u) {
            llvm::Value *bits = b.CreateBitCast(v, b.getInt32Ty());
            if (s.c == 3u)
                v = b.CreateICmpNE(bits, b.getInt32(0));
            else
                v = s.c == 2u ? b.CreateUIToFP(bits, f32) : b.CreateSIToFP(bits, f32);
        }
    } else if (s.op == SYM_ACPAIR) {
        if (!extra) return nullptr;
        v = s.c == 2u ? extra->pairDec : extra->pairInc;
    } else if (s.op == SYM_PLAIN) {
        llvm::Value *word = loadParamsFieldI32(
            b, paramsPtr,
            static_cast<uint32_t>(offsetof(MGLMeshGSParams, plain_i32)) +
                static_cast<uint32_t>(s.comp) * 4u);
        v = plan.plainInt ? b.CreateSIToFP(word, f32)
                          : b.CreateBitCast(word, f32);
    } else if (s.op == SYM_ADD || s.op == SYM_SUB || s.op == SYM_MUL ||
               s.op == SYM_DIV || s.op == SYM_EQ ||
               s.op == SYM_NE || s.op == SYM_LT || s.op == SYM_LE ||
               s.op == SYM_GT || s.op == SYM_GE || s.op == SYM_LOR ||
               s.op == SYM_LAND || s.op == SYM_SEL) {
        llvm::Value *a = rtCode(b, mod, plan, memo, s.a, paramsPtr, vbuf0, vbuf1, vertexId, instId, slotVerts);
        llvm::Value *c = rtCode(b, mod, plan, memo, s.b, paramsPtr, vbuf0, vbuf1, vertexId, instId, slotVerts);
        if (!a || !c) return nullptr;
        auto asBool = [&](llvm::Value *bit) {
            if (!bit->getType()->isIntegerTy(1))
                bit = b.CreateFCmpONE(bit, llvm::ConstantFP::get(f32, 0.0));
            return bit;
        };
        if (s.op == SYM_ADD) v = b.CreateFAdd(a, c);
        else if (s.op == SYM_SUB) v = b.CreateFSub(a, c);
        else if (s.op == SYM_MUL) v = b.CreateFMul(a, c);
        else if (s.op == SYM_DIV) v = b.CreateFDiv(a, c);
        else if (s.op == SYM_EQ) v = b.CreateFCmpOEQ(a, c);
        else if (s.op == SYM_NE) v = b.CreateFCmpONE(a, c);
        else if (s.op == SYM_LT) v = b.CreateFCmpOLT(a, c);
        else if (s.op == SYM_LE) v = b.CreateFCmpOLE(a, c);
        else if (s.op == SYM_GT) v = b.CreateFCmpOGT(a, c);
        else if (s.op == SYM_GE) v = b.CreateFCmpOGE(a, c);
        else if (s.op == SYM_LOR) v = b.CreateOr(asBool(a), asBool(c));
        else if (s.op == SYM_LAND) v = b.CreateAnd(asBool(a), asBool(c));
        else {
            llvm::Value *d = rtCode(b, mod, plan, memo, s.c, paramsPtr, vbuf0, vbuf1, vertexId, instId, slotVerts);
            if (!d) return nullptr;
            v = b.CreateSelect(a, c, d);
        }
    }
    memo[id] = v;
    return v;
}

struct MeshXfbVar {
    const char *name;
    uint32_t comps;
    uint32_t byte_off;
    uint32_t buf;
    uint32_t stream;
};

void meshEmitRuntime(llvm::IRBuilder<> &b, llvm::Module &mod,
                     llvm::Value *meshOut, llvm::Value *paramsPtr,
                     llvm::Value *indexBuf, llvm::Value *vbuf0, llvm::Value *vbuf1,
                     llvm::Value *primId, llvm::Value *instId,
                     llvm::Value *invocId,
                     const MeshRtPlan &plan,
                     const std::vector<VarSym> &gsOutputs,
                     bool rasterDiscard,
                     llvm::Value *xfbBuf,
                     const std::vector<MeshXfbVar> *xfbVars,
                     uint32_t xfbStride,
                     bool xfbPack,
                     llvm::Value *xfbBuf1,
                     bool xfbSeparate,
                     uint32_t xfbStride1,
                     llvm::Value *atomicBuf,
                     llvm::Value *ssboBuf,
                     llvm::Value *uboBuf,
                     llvm::Value *imageTex,
                     llvm::Value *sampleTex,
                     llvm::Value *sampleSmp,
                     llvm::Value *usumBuf) {
    llvm::Type *voidTy = b.getVoidTy();
    llvm::Type *i32 = b.getInt32Ty();
    llvm::Type *i8 = b.getInt8Ty();
    llvm::Type *f32 = b.getFloatTy();
    llvm::Type *v4f = llvm::FixedVectorType::get(f32, 4);
    if (plan.uniformSum && plan.uniformSumN > 0u) {
        llvm::Type *meshPtrTy = meshOut->getType();
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        llvm::BasicBlock *loopBB = llvm::BasicBlock::Create(b.getContext(), "usum.loop", fn);
        llvm::BasicBlock *stepBB = llvm::BasicBlock::Create(b.getContext(), "usum.step", fn);
        llvm::BasicBlock *emitBB = llvm::BasicBlock::Create(b.getContext(), "usum.emit", fn);
        llvm::FunctionCallee setPrimCountFn = mod.getOrInsertFunction(
            "air.set_primitive_count_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32}, false));
        if (!usumBuf || rasterDiscard) {
            b.CreateCall(setPrimCountFn, {meshOut, b.getInt32(0)});
            b.CreateBr(emitBB);
            b.SetInsertPoint(emitBB);
            return;
        }
        llvm::Value *sumAlloca = b.CreateAlloca(i32);
        llvm::Value *iAlloca = b.CreateAlloca(i32);
        b.CreateStore(b.getInt32(0), sumAlloca);
        b.CreateStore(b.getInt32(0), iAlloca);
        b.CreateBr(loopBB);
        b.SetInsertPoint(loopBB);
        llvm::Value *iv = b.CreateAlignedLoad(i32, iAlloca, llvm::Align(4));
        b.CreateCondBr(b.CreateICmpULT(iv, b.getInt32(plan.uniformSumN)), stepBB, emitBB);
        b.SetInsertPoint(stepBB);
        llvm::Value *byte = b.CreateMul(b.CreateZExt(iv, b.getInt64Ty()), b.getInt64(16));
        llvm::Value *base = b.CreateGEP(b.getInt8Ty(), usumBuf, byte);
        auto loadAt = [&](uint64_t off) {
            llvm::Value *p = b.CreateGEP(b.getInt8Ty(), base, b.getInt64(off));
            return b.CreateAlignedLoad(
                i32, b.CreateBitCast(p, i32->getPointerTo(1)), llvm::Align(4));
        };
        llvm::Value *acc = loadAt(0);
        acc = b.CreateAdd(acc, loadAt(4));
        acc = b.CreateAdd(acc, loadAt(8));
        acc = b.CreateAdd(acc, loadAt(12));
        llvm::Value *sum = b.CreateAlignedLoad(i32, sumAlloca, llvm::Align(4));
        b.CreateStore(b.CreateAdd(sum, acc), sumAlloca);
        b.CreateStore(b.CreateAdd(iv, b.getInt32(1)), iAlloca);
        b.CreateBr(loopBB);
        b.SetInsertPoint(emitBB);
        llvm::Value *total = b.CreateAlignedLoad(i32, sumAlloca, llvm::Align(4));
        llvm::Value *pos = llvm::ConstantVector::get({
            llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 0.0),
            llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 1.0)});
        llvm::FunctionCallee setVertexFn = mod.getOrInsertFunction(
            "air.set_position_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, v4f}, false));
        b.CreateCall(setVertexFn, {meshOut, b.getInt32(0), pos});
        llvm::FunctionCallee setPt = mod.getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        b.CreateCall(setPt, {meshOut, b.getInt32(0), llvm::ConstantFP::get(f32, 1.0)});
        uint32_t loc = 0u;
        for (const VarSym &out : gsOutputs) {
            if (out.location == UINT32_MAX) continue;
            if (out.type.scalar == MGLIR_SCALAR_UINT && out.type.vec == 0u) {
                loc = out.location;
                break;
            }
        }
        llvm::FunctionCallee setData = mod.getOrInsertFunction(
            "air.set_vertex_data_mesh.f32",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32, f32}, false));
        b.CreateCall(setData, {meshOut, b.getInt32(loc), b.getInt32(0),
                               b.CreateUIToFP(total, f32)});
        llvm::FunctionCallee setIndexFn = mod.getOrInsertFunction(
            "air.set_index_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, b.getInt8Ty()}, false));
        b.CreateCall(setIndexFn, {meshOut, b.getInt32(0), b.getInt8(0)});
        b.CreateCall(setPrimCountFn, {meshOut, b.getInt32(1)});
        return;
    }
    if ((plan.atomicInc || plan.atomicRet != 0) && atomicBuf) {
        llvm::Value *ap = b.CreateBitCast(atomicBuf, i32->getPointerTo(1));
        llvm::Value *word = nullptr;
        if (plan.atomicRet == 2) {
            /* GLSL 4.60 §8.11: decrement returns the post-decrement value. */
            llvm::Value *old = b.CreateAtomicRMW(
                llvm::AtomicRMWInst::Sub, ap, b.getInt32(1), llvm::Align(4),
                llvm::AtomicOrdering::Monotonic);
            word = b.CreateSub(old, b.getInt32(1));
        } else if (plan.atomicRet == 3) {
            llvm::LoadInst *ld = b.CreateAlignedLoad(i32, ap, llvm::Align(4));
            ld->setAtomic(llvm::AtomicOrdering::Monotonic);
            word = ld;
        } else {
            llvm::Value *old = b.CreateAtomicRMW(
                llvm::AtomicRMWInst::Add, ap, b.getInt32(1), llvm::Align(4),
                llvm::AtomicOrdering::Monotonic);
            if (plan.atomicRet == 1) word = old;
        }
        if (word && plan.ssboUintStore && ssboBuf) {
            llvm::Value *lp = b.CreateBitCast(ssboBuf, i32->getPointerTo(1));
            b.CreateAlignedStore(word, lp, llvm::Align(4));
        }
    }
    MeshRtExtra extra;
    extra.invocId = invocId;
    extra.primIn = primId;
    if ((plan.ssboStore || plan.ssboLoad || plan.ssboLenStore) && ssboBuf) {
        if (plan.ssboLenStore) {
            /* std430: uint at 0, unsized vec4 starts at 16, stride 16. */
            llvm::Value *sz = loadParamsFieldI32(
                b, paramsPtr,
                static_cast<uint32_t>(offsetof(MGLMeshGSParams, reserved)) + 8u);
            llvm::Value *fit = b.CreateICmpUGE(sz, b.getInt32(16));
            llvm::Value *len = b.CreateSelect(
                fit,
                b.CreateUDiv(b.CreateSub(sz, b.getInt32(16)), b.getInt32(16)),
                b.getInt32(0));
            llvm::Value *lp = b.CreateBitCast(ssboBuf, i32->getPointerTo(1));
            b.CreateAlignedStore(len, lp, llvm::Align(4));
        }
        llvm::Value *base = ssboBuf;
        if (plan.ssboStore) {
            llvm::Value *sp = b.CreateBitCast(base, v4f->getPointerTo(1));
            llvm::Value *st = llvm::UndefValue::get(v4f);
            for (unsigned c = 0; c < 4u; ++c)
                st = b.CreateInsertElement(
                    st, llvm::ConstantFP::get(f32, plan.ssboVal[c]),
                    b.getInt32(c));
            b.CreateAlignedStore(st, sp, llvm::Align(16));
        }
        if (plan.ssboLoad) {
            llvm::Value *p = b.CreateGEP(
                i8, base, b.getInt64(plan.ssboLoadOff));
            llvm::Value *sp = b.CreateBitCast(p, v4f->getPointerTo(1));
            extra.ssboVec = b.CreateAlignedLoad(v4f, sp, llvm::Align(16));
        }
    }
    if (plan.uboLoad && uboBuf) {
        const uint32_t cols = plan.uboCols == 0u ? 1u : plan.uboCols;
        for (uint32_t col = 0; col < cols; ++col) {
            llvm::Value *p = b.CreateGEP(i8, uboBuf, b.getInt64(col * 16u));
            llvm::Value *up = b.CreateBitCast(p, v4f->getPointerTo(1));
            extra.uboCol[col] = b.CreateAlignedLoad(v4f, up, llvm::Align(16));
        }
        extra.uboVec = extra.uboCol[0];
    }
    if (plan.imageStore && imageTex) {
        llvm::Type *v2i = llvm::FixedVectorType::get(i32, 2);
        llvm::Value *coord = llvm::Constant::getNullValue(v2i);
        llvm::Value *st = llvm::UndefValue::get(v4f);
        for (unsigned c = 0; c < 4u; ++c)
            st = b.CreateInsertElement(
                st, llvm::ConstantFP::get(f32, plan.imageVal[c]),
                b.getInt32(c));
        llvm::FunctionCallee wr = mod.getOrInsertFunction(
            "air.write_texture_2d.v4f32",
            llvm::FunctionType::get(voidTy,
                                    {imageTex->getType(), v2i, v4f, i32, i32},
                                    false));
        b.CreateCall(wr, {imageTex, coord, st, b.getInt32(0), b.getInt32(3)});
    }
    if (plan.texSample && sampleTex && sampleSmp) {
        llvm::Type *v2f = llvm::FixedVectorType::get(f32, 2);
        llvm::Type *v2i = llvm::FixedVectorType::get(i32, 2);
        llvm::Type *ret = llvm::StructType::get(b.getContext(), {v4f, i8});
        llvm::Value *coord = llvm::UndefValue::get(v2f);
        coord = b.CreateInsertElement(coord, llvm::ConstantFP::get(f32, 0.5),
                                      b.getInt32(0));
        coord = b.CreateInsertElement(coord, llvm::ConstantFP::get(f32, 0.5),
                                      b.getInt32(1));
        llvm::FunctionCallee smp = mod.getOrInsertFunction(
            "air.sample_texture_2d.v4f32",
            llvm::FunctionType::get(
                ret,
                {sampleTex->getType(), sampleSmp->getType(), v2f,
                 b.getInt1Ty(), v2i, b.getInt1Ty(), f32, f32, i32},
                false));
        llvm::Value *r = b.CreateCall(smp, {
            sampleTex, sampleSmp, coord, b.getInt1(true),
            llvm::Constant::getNullValue(v2i), b.getInt1(true),
            llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 0.0),
            b.getInt32(0)});
        extra.texVec = b.CreateExtractValue(r, 0);
    }
    llvm::Type *meshPtrTy = meshOut->getType();
    llvm::FunctionCallee setVertexFn = mod.getOrInsertFunction(
        "air.set_position_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, v4f}, false));
    llvm::FunctionCallee setIndexFn = mod.getOrInsertFunction(
        "air.set_index_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i8}, false));
    llvm::FunctionCallee setPrimCountFn = mod.getOrInsertFunction(
        "air.set_primitive_count_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32}, false));

    llvm::Function *fnEarly = b.GetInsertBlock()->getParent();
    llvm::BasicBlock *restartBB = llvm::BasicBlock::Create(b.getContext(), "rt.restart", fnEarly);
    llvm::BasicBlock *loadIdxBB = llvm::BasicBlock::Create(b.getContext(), "rt.rawidx", fnEarly);
    llvm::BasicBlock *bodyBB = llvm::BasicBlock::Create(b.getContext(), "rt.body", fnEarly);
    llvm::BasicBlock *zeroBB = llvm::BasicBlock::Create(b.getContext(), "rt.zero", fnEarly);
    llvm::BasicBlock *tailBB = llvm::BasicBlock::Create(b.getContext(), "rt.tail", fnEarly);
    llvm::Value *inCount = loadParamsFieldI32(
        b, paramsPtr, offsetof(MGLMeshGSParams, input_vertex_count));
    llvm::Value *primMode = loadParamsFieldI32(
        b, paramsPtr, offsetof(MGLMeshGSParams, input_prim_mode));
    llvm::Value *primLimit = emitInputPrimLimit(b, primMode, inCount, plan.inVerts);
    llvm::Value *skipCount = b.CreateOr(
        b.CreateICmpEQ(inCount, b.getInt32(0)),
        b.CreateICmpUGE(primId, primLimit));
    b.CreateCondBr(skipCount, zeroBB, restartBB);

    b.SetInsertPoint(restartBB);
    llvm::Value *indexedFlag = loadParamsFieldI32(
        b, paramsPtr, offsetof(MGLMeshGSParams, indexed));
    llvm::Value *restartEn = loadParamsFieldI32(
        b, paramsPtr, offsetof(MGLMeshGSParams, restart_enable));
    llvm::Value *checkRestart = b.CreateAnd(
        b.CreateICmpNE(indexedFlag, b.getInt32(0)),
        b.CreateICmpNE(restartEn, b.getInt32(0)));
    /* Points: one index is one primitive. Triangles assemble below. */
    if (plan.inVerts <= 1u)
        b.CreateCondBr(checkRestart, loadIdxBB, bodyBB);
    else
        b.CreateBr(bodyBB);

    b.SetInsertPoint(loadIdxBB);
    {
        llvm::Value *first = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, first_vertex));
        llvm::Value *indexSize = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, index_size));
        llvm::Value *restartIndex = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, restart_index));
        llvm::Value *shift = b.CreateSelect(
            b.CreateICmpEQ(indexSize, b.getInt32(2)), b.getInt32(1),
            b.CreateSelect(b.CreateICmpEQ(indexSize, b.getInt32(1)),
                           b.getInt32(0), b.getInt32(2)));
        llvm::Value *off = b.CreateAdd(
            b.CreateZExt(first, b.getInt64Ty()),
            b.CreateShl(b.CreateZExt(primId, b.getInt64Ty()),
                        b.CreateZExt(shift, b.getInt64Ty())));
        llvm::Value *p8 = b.CreateGEP(b.getInt8Ty(), indexBuf, off);
        llvm::Value *raw32 = b.CreateAlignedLoad(
            i32, b.CreateBitCast(p8, i32->getPointerTo(1)), llvm::Align(4));
        llvm::Value *raw16 = b.CreateZExt(
            b.CreateAlignedLoad(b.getInt16Ty(),
                                b.CreateBitCast(p8, b.getInt16Ty()->getPointerTo(1)),
                                llvm::Align(2)),
            i32);
        llvm::Value *raw8 = b.CreateZExt(
            b.CreateAlignedLoad(i8, p8, llvm::Align(1)), i32);
        llvm::Value *raw = b.CreateSelect(
            b.CreateICmpEQ(indexSize, b.getInt32(2)), raw16,
            b.CreateSelect(b.CreateICmpEQ(indexSize, b.getInt32(1)), raw8, raw32));
        b.CreateCondBr(b.CreateICmpEQ(raw, restartIndex), zeroBB, bodyBB);
    }

    b.SetInsertPoint(zeroBB);
    b.CreateCall(setPrimCountFn, {meshOut, b.getInt32(0)});
    b.CreateBr(tailBB);

    b.SetInsertPoint(bodyBB);
    std::vector<llvm::Value *> slotVerts(plan.inVerts, nullptr);
    if (plan.inVerts <= 1u) {
        slotVerts[0] = emitResolveVertexId(b, paramsPtr, indexBuf, primId);
    } else {
        llvm::Function *fnEl = b.GetInsertBlock()->getParent();
        llvm::BasicBlock *directBB = llvm::BasicBlock::Create(b.getContext(), "rt.direct", fnEl);
        llvm::BasicBlock *scanBB = llvm::BasicBlock::Create(b.getContext(), "rt.scan", fnEl);
        llvm::BasicBlock *scanLoop = llvm::BasicBlock::Create(b.getContext(), "rt.scan.loop", fnEl);
        llvm::BasicBlock *scanTake = llvm::BasicBlock::Create(b.getContext(), "rt.scan.take", fnEl);
        llvm::BasicBlock *scanReset = llvm::BasicBlock::Create(b.getContext(), "rt.scan.reset", fnEl);
        llvm::BasicBlock *scanKeep = llvm::BasicBlock::Create(b.getContext(), "rt.scan.keep", fnEl);
        llvm::BasicBlock *scanFull = llvm::BasicBlock::Create(b.getContext(), "rt.scan.full", fnEl);
        llvm::BasicBlock *scanStep = llvm::BasicBlock::Create(b.getContext(), "rt.scan.step", fnEl);
        llvm::BasicBlock *foundBB = llvm::BasicBlock::Create(b.getContext(), "rt.found", fnEl);
        llvm::Value *elems = b.CreateAlloca(i32, b.getInt32(plan.inVerts));
        llvm::Value *eVar = b.CreateAlloca(i32);
        llvm::Value *seenVar = b.CreateAlloca(i32);
        llvm::Value *gotVar = b.CreateAlloca(i32);
        llvm::Value *doScan = b.CreateAnd(
            b.CreateICmpNE(indexedFlag, b.getInt32(0)),
            b.CreateICmpNE(restartEn, b.getInt32(0)));
        b.CreateCondBr(doScan, scanBB, directBB);

        b.SetInsertPoint(directBB);
        for (uint32_t k = 0; k < plan.inVerts; ++k) {
            llvm::Value *el = emitTopologyVertexIndex(
                b, primMode, primId, b.getInt32(k), inCount);
            b.CreateStore(el, b.CreateGEP(i32, elems, b.getInt32(k)));
        }
        b.CreateBr(foundBB);

        b.SetInsertPoint(scanBB);
        b.CreateStore(b.getInt32(0), eVar);
        b.CreateStore(b.getInt32(0), seenVar);
        b.CreateStore(b.getInt32(0), gotVar);
        b.CreateBr(scanLoop);

        b.SetInsertPoint(scanLoop);
        llvm::Value *e = b.CreateAlignedLoad(i32, eVar, llvm::Align(4));
        b.CreateCondBr(b.CreateICmpUGE(e, inCount), zeroBB, scanTake);

        b.SetInsertPoint(scanTake);
        llvm::Value *first = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, first_vertex));
        llvm::Value *indexSize = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, index_size));
        llvm::Value *restartIndex = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, restart_index));
        llvm::Value *shift = b.CreateSelect(
            b.CreateICmpEQ(indexSize, b.getInt32(2)), b.getInt32(1),
            b.CreateSelect(b.CreateICmpEQ(indexSize, b.getInt32(1)),
                           b.getInt32(0), b.getInt32(2)));
        llvm::Value *off = b.CreateAdd(
            b.CreateZExt(first, b.getInt64Ty()),
            b.CreateShl(b.CreateZExt(e, b.getInt64Ty()),
                        b.CreateZExt(shift, b.getInt64Ty())));
        llvm::Value *p8 = b.CreateGEP(b.getInt8Ty(), indexBuf, off);
        llvm::Value *raw32 = b.CreateAlignedLoad(
            i32, b.CreateBitCast(p8, i32->getPointerTo(1)), llvm::Align(4));
        llvm::Value *raw16 = b.CreateZExt(
            b.CreateAlignedLoad(b.getInt16Ty(),
                                b.CreateBitCast(p8, b.getInt16Ty()->getPointerTo(1)),
                                llvm::Align(2)),
            i32);
        llvm::Value *raw8 = b.CreateZExt(
            b.CreateAlignedLoad(i8, p8, llvm::Align(1)), i32);
        llvm::Value *raw = b.CreateSelect(
            b.CreateICmpEQ(indexSize, b.getInt32(2)), raw16,
            b.CreateSelect(b.CreateICmpEQ(indexSize, b.getInt32(1)), raw8, raw32));
        b.CreateStore(b.CreateAdd(e, b.getInt32(1)), eVar);
        b.CreateCondBr(b.CreateICmpEQ(raw, restartIndex), scanReset, scanKeep);

        b.SetInsertPoint(scanReset);
        b.CreateStore(b.getInt32(0), gotVar);
        b.CreateBr(scanLoop);

        b.SetInsertPoint(scanKeep);
        llvm::Value *got = b.CreateAlignedLoad(i32, gotVar, llvm::Align(4));
        b.CreateStore(e, b.CreateGEP(i32, elems, got));
        llvm::Value *gotn = b.CreateAdd(got, b.getInt32(1));
        b.CreateStore(gotn, gotVar);
        b.CreateCondBr(b.CreateICmpEQ(gotn, b.getInt32(plan.inVerts)), scanFull, scanLoop);

        b.SetInsertPoint(scanFull);
        llvm::Value *seen = b.CreateAlignedLoad(i32, seenVar, llvm::Align(4));
        b.CreateCondBr(b.CreateICmpEQ(seen, primId), foundBB, scanStep);

        b.SetInsertPoint(scanStep);
        b.CreateStore(b.CreateAdd(seen, b.getInt32(1)), seenVar);
        b.CreateStore(b.getInt32(0), gotVar);
        b.CreateBr(scanLoop);

        b.SetInsertPoint(foundBB);
        for (uint32_t k = 0; k < plan.inVerts; ++k) {
            llvm::Value *el = b.CreateAlignedLoad(
                i32, b.CreateGEP(i32, elems, b.getInt32(k)), llvm::Align(4));
            slotVerts[k] = emitResolveVertexId(b, paramsPtr, indexBuf, el);
        }
    }
    llvm::Value *vertexId = slotVerts[0];
    if (plan.atomicArray && atomicBuf && plan.atomicArrayN != 0u) {
        llvm::Value *bound = loadParamsFieldI32(
            b, paramsPtr,
            static_cast<uint32_t>(offsetof(MGLMeshGSParams, plain_i32)));
        llvm::Value *cap = b.getInt32(plan.atomicArrayN);
        llvm::Value *boundPos = b.CreateSelect(
            b.CreateICmpSGT(bound, b.getInt32(0)), bound, b.getInt32(0));
        llvm::Value *lim = b.CreateSelect(
            b.CreateICmpSLT(boundPos, cap), boundPos, cap);
        llvm::Function *fnA = b.GetInsertBlock()->getParent();
        llvm::BasicBlock *hd = llvm::BasicBlock::Create(b.getContext(), "rt.ac.hd", fnA);
        llvm::BasicBlock *bd = llvm::BasicBlock::Create(b.getContext(), "rt.ac", fnA);
        llvm::BasicBlock *inc = llvm::BasicBlock::Create(b.getContext(), "rt.ac.inc", fnA);
        llvm::BasicBlock *step = llvm::BasicBlock::Create(b.getContext(), "rt.ac.step", fnA);
        llvm::BasicBlock *ex = llvm::BasicBlock::Create(b.getContext(), "rt.ac.done", fnA);
        llvm::Value *iv = b.CreateAlloca(i32);
        b.CreateStore(b.getInt32(1), iv);
        b.CreateBr(hd);
        b.SetInsertPoint(hd);
        llvm::Value *i = b.CreateAlignedLoad(i32, iv, llvm::Align(4));
        b.CreateCondBr(b.CreateICmpULE(i, lim), bd, ex);
        b.SetInsertPoint(bd);
        llvm::Value *rem = b.CreateSRem(vertexId, i);
        b.CreateCondBr(b.CreateICmpEQ(rem, b.getInt32(0)), inc, step);
        b.SetInsertPoint(inc);
        llvm::Value *byte = b.CreateMul(
            b.CreateZExt(b.CreateSub(i, b.getInt32(1)), b.getInt64Ty()),
            b.getInt64(4));
        llvm::Value *ap = b.CreateBitCast(
            b.CreateGEP(i8, atomicBuf, byte), i32->getPointerTo(1));
        b.CreateAtomicRMW(llvm::AtomicRMWInst::Add, ap, b.getInt32(1),
                          llvm::Align(4), llvm::AtomicOrdering::Monotonic);
        b.CreateBr(step);
        b.SetInsertPoint(step);
        b.CreateStore(b.CreateAdd(i, b.getInt32(1)), iv);
        b.CreateBr(hd);
        b.SetInsertPoint(ex);
    }
    if (plan.atomicPair && atomicBuf) {
        const uint32_t base =
            static_cast<uint32_t>(offsetof(MGLMeshGSParams, attribs)) +
            plan.uattrLoc * static_cast<uint32_t>(sizeof(MGLMeshVertexAttribPull));
        llvm::Value *stride = loadParamsFieldI32(b, paramsPtr, base + offsetof(MGLMeshVertexAttribPull, stride));
        llvm::Value *offset = loadParamsFieldI32(b, paramsPtr, base + offsetof(MGLMeshVertexAttribPull, offset));
        llvm::Value *slot = loadParamsFieldI32(b, paramsPtr, base + offsetof(MGLMeshVertexAttribPull, buffer_slot));
        llvm::Value *step = b.CreateSelect(
            b.CreateICmpEQ(stride, b.getInt32(0)), b.getInt32(4), stride);
        llvm::Value *buf = b.CreateSelect(b.CreateICmpEQ(slot, b.getInt32(1)), vbuf1, vbuf0);
        llvm::Value *byteOff = b.CreateAdd(
            b.CreateMul(b.CreateZExt(vertexId, b.getInt64Ty()),
                        b.CreateZExt(step, b.getInt64Ty())),
            b.CreateZExt(offset, b.getInt64Ty()));
        llvm::Value *up = b.CreateBitCast(
            b.CreateGEP(b.getInt8Ty(), buf, byteOff), i32->getPointerTo(1));
        llvm::Value *uattr = b.CreateAlignedLoad(i32, up, llvm::Align(4));
        auto rmw = [&](uint32_t off, bool dec) {
            llvm::Value *ap = b.CreateBitCast(
                b.CreateGEP(b.getInt8Ty(), atomicBuf, b.getInt64(off)),
                i32->getPointerTo(1));
            llvm::Value *old = b.CreateAtomicRMW(
                dec ? llvm::AtomicRMWInst::Sub : llvm::AtomicRMWInst::Add,
                ap, b.getInt32(1), llvm::Align(4), llvm::AtomicOrdering::Monotonic);
            llvm::Value *word = dec ? b.CreateSub(old, b.getInt32(1)) : old;
            return b.CreateAdd(uattr, word);
        };
        extra.pairInc = rmw(plan.atomicPairOff[0], false);
        extra.pairDec = rmw(plan.atomicPairOff[1], true);
    }
    std::vector<llvm::Value *> memo(plan.sym.size(), nullptr);
    auto code = [&](uint32_t id) {
        return rtCode(b, mod, plan, memo, id, paramsPtr, vbuf0, vbuf1,
                      vertexId, instId, slotVerts.data(), &extra);
    };
    /* Materialise every value before the per-triangle branches so a load
     * is not used from a block that does not dominate the next triangle. */
    for (uint32_t id = 0; id < plan.sym.size(); ++id)
        code(id);
    llvm::Function *fn = b.GetInsertBlock()->getParent();
    llvm::Value *counter = b.CreateAlloca(i32);
    b.CreateStore(b.getInt32(0), counter);
    llvm::Value *packBase = primId;
    if (xfbPack && plan.kept.size() == 3u && plan.inVerts > 0u) {
        llvm::Value *acc = b.CreateAlloca(i32);
        llvm::Value *iv = b.CreateAlloca(i32);
        b.CreateStore(b.getInt32(0), acc);
        b.CreateStore(b.getInt32(0), iv);
        llvm::BasicBlock *hd = llvm::BasicBlock::Create(b.getContext(), "rt.pack", fn);
        llvm::BasicBlock *bd = llvm::BasicBlock::Create(b.getContext(), "rt.pack.body", fn);
        llvm::BasicBlock *kp = llvm::BasicBlock::Create(b.getContext(), "rt.pack.keep", fn);
        llvm::BasicBlock *st = llvm::BasicBlock::Create(b.getContext(), "rt.pack.step", fn);
        llvm::BasicBlock *ex = llvm::BasicBlock::Create(b.getContext(), "rt.pack.done", fn);
        b.CreateBr(hd);
        b.SetInsertPoint(hd);
        llvm::Value *i = b.CreateAlignedLoad(i32, iv, llvm::Align(4));
        b.CreateCondBr(b.CreateICmpULT(i, primId), bd, ex);
        b.SetInsertPoint(bd);
        std::vector<llvm::Value *> sv(plan.inVerts, nullptr);
        for (uint32_t k = 0; k < plan.inVerts; ++k) {
            llvm::Value *logical = b.CreateAdd(
                b.CreateMul(i, b.getInt32(plan.inVerts)), b.getInt32(k));
            sv[k] = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
        }
        llvm::Value *drop = b.getInt1(true);
        for (uint32_t vi = 0; vi < 3u; ++vi) {
            std::vector<llvm::Value *> local(plan.sym.size(), nullptr);
            llvm::Value *c = rtCode(b, mod, plan, local, plan.kept[vi].cull,
                                    paramsPtr, vbuf0, vbuf1, sv[0], instId, sv.data());
            if (!c) c = llvm::ConstantFP::get(f32, 1.0);
            drop = b.CreateAnd(drop, b.CreateFCmpOLT(c, llvm::ConstantFP::get(f32, 0.0)));
        }
        b.CreateCondBr(drop, st, kp);
        b.SetInsertPoint(kp);
        llvm::Value *nkept = b.CreateAlignedLoad(i32, acc, llvm::Align(4));
        b.CreateStore(b.CreateAdd(nkept, b.getInt32(1)), acc);
        b.CreateBr(st);
        b.SetInsertPoint(st);
        b.CreateStore(b.CreateAdd(i, b.getInt32(1)), iv);
        b.CreateBr(hd);
        b.SetInsertPoint(ex);
        packBase = b.CreateAlignedLoad(i32, acc, llvm::Align(4));
    }
    const uint32_t vpp = plan.outVerts == 1u ? 1u
                         : plan.outVerts == 2u ? 2u : 3u;
    std::vector<const RtSnap *> raster;
    std::vector<const RtSnap *> side;
    for (const RtSnap &s : plan.kept) {
        if (s.stream == 0u) raster.push_back(&s);
        else side.push_back(&s);
    }
    const uint32_t nprim = static_cast<uint32_t>(raster.size() / vpp);
    for (uint32_t t = 0; t < nprim; ++t) {
        const RtSnap *snaps[3] = {};
        for (uint32_t k = 0; k < vpp; ++k)
            snaps[k] = raster[t * vpp + k];
        llvm::Value *culled = b.getInt1(true);
        for (uint32_t k = 0; k < vpp; ++k) {
            culled = b.CreateAnd(
                culled,
                b.CreateFCmpOLT(code(snaps[k]->cull),
                                llvm::ConstantFP::get(f32, 0.0)));
        }
        if (snaps[0] && snaps[0]->hasCond) {
            llvm::Value *gate = code(snaps[0]->cond);
            if (gate && !gate->getType()->isIntegerTy(1))
                gate = b.CreateFCmpONE(gate, llvm::ConstantFP::get(f32, 0.0));
            if (gate)
                culled = b.CreateOr(culled, b.CreateNot(gate));
        }
        llvm::BasicBlock *keepBB = llvm::BasicBlock::Create(b.getContext(), "rt.keep", fn);
        llvm::BasicBlock *nextBB = llvm::BasicBlock::Create(b.getContext(), "rt.next", fn);
        b.CreateCondBr(culled, nextBB, keepBB);
        b.SetInsertPoint(keepBB);
        if (xfbPack && xfbBuf) {
            llvm::Value *xfbOn = loadParamsFieldI32(
                b, paramsPtr, offsetof(MGLMeshGSParams, xfb_enable));
            llvm::BasicBlock *cntBB = llvm::BasicBlock::Create(b.getContext(), "rt.xfb.cnt", fn);
            llvm::BasicBlock *cntSk = llvm::BasicBlock::Create(b.getContext(), "rt.xfb.cnt.skip", fn);
            b.CreateCondBr(b.CreateICmpNE(xfbOn, b.getInt32(0)), cntBB, cntSk);
            b.SetInsertPoint(cntBB);
            llvm::Value *cntPtr = b.CreateBitCast(
                b.CreateGEP(b.getInt8Ty(), paramsPtr,
                            b.getInt64(static_cast<uint64_t>(offsetof(MGLMeshGSParams, reserved)))),
                i32->getPointerTo(1));
            b.CreateAtomicRMW(llvm::AtomicRMWInst::Add, cntPtr, b.getInt32(1),
                              llvm::Align(4), llvm::AtomicOrdering::Monotonic);
            b.CreateBr(cntSk);
            b.SetInsertPoint(cntSk);
        }
        llvm::Value *base = b.CreateAlignedLoad(i32, counter, llvm::Align(4));
        for (uint32_t k = 0; k < vpp; ++k) {
            llvm::Value *slot = b.CreateAdd(base, b.getInt32(k));
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            for (uint32_t c = 0; c < 4u; ++c)
                pos = b.CreateInsertElement(pos, code(snaps[k]->pos[c]), b.getInt32(c));
            b.CreateCall(setVertexFn, {meshOut, slot, pos});
            if (plan.outVerts == 1u) {
                llvm::FunctionCallee setPt = mod.getOrInsertFunction(
                    "air.set_point_size_mesh",
                    llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
                b.CreateCall(setPt, {meshOut, slot,
                                     llvm::ConstantFP::get(f32, 1.0)});
            }
            llvm::Value *prim = b.CreateUDiv(base, b.getInt32(vpp));
            llvm::Value *corner = b.CreateAdd(b.CreateMul(prim, b.getInt32(vpp)), b.getInt32(k));
            b.CreateCall(setIndexFn, {meshOut, corner, b.CreateTrunc(slot, i8)});
            if (k + 1u == vpp && snaps[k]->hasLayer) {
                llvm::FunctionCallee setLayer = mod.getOrInsertFunction(
                    "air.set_render_target_array_index_mesh.i32",
                    llvm::FunctionType::get(voidTy, {meshOut->getType(), i32, i32}, false));
                llvm::Value *layer = b.CreateFPToSI(code(snaps[k]->layer), i32);
                b.CreateCall(setLayer, {meshOut, prim, layer});
            }
            if (k + 1u == vpp && snaps[k]->hasViewport) {
                llvm::FunctionCallee setViewport = mod.getOrInsertFunction(
                    "air.set_viewport_array_index_mesh.i32",
                    llvm::FunctionType::get(voidTy, {meshOut->getType(), i32, i32}, false));
                llvm::Value *vp = b.CreateFPToSI(code(snaps[k]->viewport), i32);
                b.CreateCall(setViewport, {meshOut, prim, vp});
            }
            if (k + 1u == vpp && snaps[k]->hasPrim) {
                llvm::FunctionCallee setPrim = mod.getOrInsertFunction(
                    "air.set_primitive_id_mesh",
                    llvm::FunctionType::get(voidTy, {meshOut->getType(), i32, i32}, false));
                llvm::Value *pid = b.CreateFPToSI(code(snaps[k]->primOut), i32);
                b.CreateCall(setPrim, {meshOut, prim, pid});
            }
            for (const VarSym &out : gsOutputs) {
                if (out.location == UINT32_MAX) continue;
                if (out.type.isArray() || out.type.isMatrix()) continue;
                if (out.type.scalar != MGLIR_SCALAR_FLOAT) continue;
                const uint32_t comps = out.type.vec ? out.type.vec : 1u;
                if (comps < 1u || comps > 4u) continue;
                auto it = snaps[k]->vary.find(out.name);
                const char *iname = "air.set_vertex_data_mesh.f32";
                llvm::Type *ty = f32;
                if (comps == 2u) {
                    iname = "air.set_vertex_data_mesh.v2f32";
                    ty = llvm::FixedVectorType::get(f32, 2);
                } else if (comps == 3u) {
                    iname = "air.set_vertex_data_mesh.v3f32";
                    ty = llvm::FixedVectorType::get(f32, 3);
                } else if (comps == 4u) {
                    iname = "air.set_vertex_data_mesh.v4f32";
                    ty = v4f;
                }
                llvm::Value *val = nullptr;
                if (comps == 1u) {
                    float fallback = 0.f;
                    val = (it != snaps[k]->vary.end() && !it->second.empty())
                              ? code(it->second[0])
                              : llvm::ConstantFP::get(f32, fallback);
                } else {
                    llvm::Value *vec = llvm::UndefValue::get(ty);
                    for (uint32_t ci = 0; ci < comps; ++ci) {
                        llvm::Value *el = (it != snaps[k]->vary.end() && ci < it->second.size())
                                              ? code(it->second[ci])
                                              : llvm::ConstantFP::get(f32, 0.0);
                        vec = b.CreateInsertElement(vec, el, b.getInt32(ci));
                    }
                    val = vec;
                }
                llvm::FunctionCallee setData = mod.getOrInsertFunction(
                    iname, llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32, ty}, false));
                b.CreateCall(setData, {meshOut, b.getInt32(out.location), slot, val});
            }
            if (xfbBuf && xfbVars && !xfbVars->empty() && xfbStride != 0u) {
                llvm::Value *xfbOn = loadParamsFieldI32(
                    b, paramsPtr, offsetof(MGLMeshGSParams, xfb_enable));
                llvm::Function *fnX = b.GetInsertBlock()->getParent();
                llvm::BasicBlock *wrBB = llvm::BasicBlock::Create(b.getContext(), "rt.xfb", fnX);
                llvm::BasicBlock *skBB = llvm::BasicBlock::Create(b.getContext(), "rt.xfb.skip", fnX);
                b.CreateCondBr(b.CreateICmpNE(xfbOn, b.getInt32(0)), wrBB, skBB);
                b.SetInsertPoint(wrBB);
                llvm::Value *gslot = b.CreateAdd(
                    b.CreateMul(xfbPack ? packBase : primId, b.getInt32(nprim * vpp)),
                    b.getInt32(t * vpp + k));
                llvm::Value *primIndex = b.CreateAdd(
                    b.CreateMul(xfbPack ? packBase : primId, b.getInt32(nprim)),
                    b.getInt32(t));
                llvm::Value *lim = loadParamsFieldI32(
                    b, paramsPtr,
                    static_cast<uint32_t>(offsetof(MGLMeshGSParams, reserved)) + 4u);
                llvm::Value *over = b.CreateAnd(
                    b.CreateICmpNE(lim, b.getInt32(0)),
                    b.CreateICmpUGE(primIndex, lim));
                llvm::Function *fnCap = b.GetInsertBlock()->getParent();
                llvm::BasicBlock *fitBB = llvm::BasicBlock::Create(b.getContext(), "rt.xfb.fit", fnCap);
                b.CreateCondBr(over, skBB, fitBB);
                b.SetInsertPoint(fitBB);
                for (const MeshXfbVar &xv : *xfbVars) {
                    if (xv.stream != 0u) continue;
                    auto it = snaps[k]->vary.find(xv.name);
                    llvm::Value *dst = xfbBuf;
                    uint32_t stride = xfbStride;
                    uint32_t extra = xv.byte_off;
                    if (xfbSeparate) {
                        dst = (xv.buf != 0u && xfbBuf1) ? xfbBuf1 : xfbBuf;
                        stride = xv.buf != 0u ? xfbStride1 : xfbStride;
                        extra = xv.byte_off;
                    }
                    if (!dst) continue;
                    llvm::Value *baseByte = b.CreateMul(
                        b.CreateZExt(gslot, b.getInt64Ty()),
                        b.getInt64(static_cast<uint64_t>(stride)));
                    for (uint32_t ci = 0; ci < xv.comps; ++ci) {
                        llvm::Value *el = (it != snaps[k]->vary.end() &&
                                           ci < it->second.size())
                                              ? code(it->second[ci])
                                              : llvm::ConstantFP::get(f32, 0.0);
                        llvm::Value *byte = b.CreateAdd(
                            baseByte,
                            b.getInt64(static_cast<uint64_t>(extra + ci * 4u)));
                        llvm::Value *p = b.CreateBitCast(
                            b.CreateGEP(b.getInt8Ty(), dst, byte),
                            el->getType()->getPointerTo(1));
                        b.CreateAlignedStore(el, p, llvm::Align(4));
                    }
                }
                b.CreateBr(skBB);
                b.SetInsertPoint(skBB);
            }
        }
        b.CreateStore(b.CreateAdd(base, b.getInt32(vpp)), counter);
        b.CreateBr(nextBB);
        b.SetInsertPoint(nextBB);
    }
    if (xfbBuf && xfbVars && !xfbVars->empty() && !side.empty() &&
        (side.size() % vpp) == 0u) {
        const uint32_t nside = static_cast<uint32_t>(side.size() / vpp);
        llvm::Value *xfbOn = loadParamsFieldI32(
            b, paramsPtr, offsetof(MGLMeshGSParams, xfb_enable));
        llvm::Function *fnS = b.GetInsertBlock()->getParent();
        llvm::BasicBlock *wrS = llvm::BasicBlock::Create(b.getContext(), "rt.xfb.s1", fnS);
        llvm::BasicBlock *skS = llvm::BasicBlock::Create(b.getContext(), "rt.xfb.s1.skip", fnS);
        b.CreateCondBr(b.CreateICmpNE(xfbOn, b.getInt32(0)), wrS, skS);
        b.SetInsertPoint(wrS);
        for (uint32_t t = 0; t < nside; ++t) {
            for (uint32_t k = 0; k < vpp; ++k) {
                const RtSnap *snap = side[t * vpp + k];
                llvm::Value *gslot = b.CreateAdd(
                    b.CreateMul(primId, b.getInt32(nside * vpp)),
                    b.getInt32(t * vpp + k));
                for (const MeshXfbVar &xv : *xfbVars) {
                    if (xv.stream == 0u) continue;
                    auto it = snap->vary.find(xv.name);
                    llvm::Value *dst = (xv.buf != 0u && xfbBuf1) ? xfbBuf1 : xfbBuf;
                    uint32_t stride = xv.buf != 0u ? xfbStride1 : xfbStride;
                    if (!dst || stride == 0u) continue;
                    llvm::Value *baseByte = b.CreateMul(
                        b.CreateZExt(gslot, b.getInt64Ty()),
                        b.getInt64(static_cast<uint64_t>(stride)));
                    for (uint32_t ci = 0; ci < xv.comps; ++ci) {
                        llvm::Value *el = (it != snap->vary.end() &&
                                           ci < it->second.size())
                                              ? code(it->second[ci])
                                              : llvm::ConstantFP::get(f32, 0.0);
                        llvm::Value *byte = b.CreateAdd(
                            baseByte,
                            b.getInt64(static_cast<uint64_t>(xv.byte_off + ci * 4u)));
                        llvm::Value *p = b.CreateBitCast(
                            b.CreateGEP(b.getInt8Ty(), dst, byte),
                            el->getType()->getPointerTo(1));
                        b.CreateAlignedStore(el, p, llvm::Align(4));
                    }
                }
            }
        }
        b.CreateBr(skS);
        b.SetInsertPoint(skS);
    }
    llvm::Value *written = b.CreateAlignedLoad(i32, counter, llvm::Align(4));
    llvm::Value *prims = b.CreateUDiv(written, b.getInt32(vpp));
    llvm::Value *rd = loadParamsFieldI32(
        b, paramsPtr, offsetof(MGLMeshGSParams, raster_discard));
    llvm::Value *drop = rasterDiscard
                            ? static_cast<llvm::Value *>(b.getInt1(true))
                            : b.CreateICmpNE(rd, b.getInt32(0));
    b.CreateCall(setPrimCountFn,
                 {meshOut, b.CreateSelect(drop, b.getInt32(0), prims)});
    b.CreateBr(tailBB);
    b.SetInsertPoint(tailBB);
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
                           const MGLTranslationUnit *gsTU,
                           const MGLTranslationUnit *vsTU,
                           int *bodyLowered,
                           int *bodyDynamic,
                           uint32_t *xfbStrideOut,
                           uint32_t *bodyPrimsOut,
                           uint32_t *stream1PrimsOut,
                           uint32_t *xfbCullOut,
                           uint32_t *xfbSeparateOut,
                           uint32_t *xfbStride1Out,
                           uint32_t *atomicIncOut,
                           uint32_t *ssboAccessOut,
                           uint32_t *ssboBindingOut,
                           uint32_t *uboLoadOut,
                           uint32_t *imageStoreOut,
                           uint32_t *texSampleOut,
                           char *plainNameOut,
                           uint32_t *plainCompsOut,
                           uint32_t *uniformSumOut,
                           std::vector<uint8_t> &outBitcode,
                           char *err_buf,
                           size_t err_cap) {
    llvm::LLVMContext ctx;
    llvm::Module mod("mgl_mesh_gs", ctx);
    applyAirModuleBoilerplate(mod);
    stampMeshAirTarget(mod);

    llvm::Type *voidTy = llvm::Type::getVoidTy(ctx);
    llvm::Type *i8 = llvm::Type::getInt8Ty(ctx);
    llvm::Type *i8p = i8->getPointerTo(1);
    llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
    llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
    llvm::Type *v4f = llvm::FixedVectorType::get(f32, 4);
    llvm::Type *v3i32 = llvm::FixedVectorType::get(i32, 3);

    /* Parameters, matching the AIR mesh ABI this Metal toolchain upgrades:
     *   0: mesh output object (addrspace 7)
     *   1: params buffer (slot 29, MGLMeshGSParams)
     *   2: index buffer  (slot 28)
     *   3: vertex buffer 0 OR tess output ring buffer (slot 0 or 30)
     *   4: xfb capture buffer (slot 27, when xfb_enable != 0)
     *   last-1: threadgroup_position_in_grid (uint3)
     *   last:   thread_index_in_threadgroup  (uint)
     * air.mesh.set_vertex does not upgrade; the calls are
     * air.set_position_mesh / air.set_index_mesh / air.set_primitive_count_mesh.
     */
    const bool xfbEnable = (opt->xfb_enable != 0u);
    const bool fromTess = (opt->from_tess_ring != 0u);
    const bool rasterDiscard = (opt->raster_discard != 0u);
    std::vector<MeshSnap> constKept;
    const bool constBody = !xfbEnable && !fromTess &&
        lowerStraightLineMeshGS(gsTU, vsTU, outTopo, maxVerts, maxPrims, &constKept);
    MeshRtPlan rtPlan;
    std::vector<MeshXfbVar> xfbVars;
    uint32_t xfbStrideLocal = 0u;
    uint32_t xfbStride1Local = 0u;
    bool xfbPackLocal = false;
    bool xfbSeparateLocal = false;
    bool rtBody = false;
    const bool planned = !constBody && !fromTess &&
        (meshRuntimePlan(gsTU, vsTU, outTopo, maxVerts, maxPrims, &rtPlan) ||
         (xfbEnable &&
          meshXfbAtomicPlan(gsTU, vsTU, outTopo, maxVerts, maxPrims, &rtPlan)) ||
         (!xfbEnable &&
          meshUniformSumPlan(gsTU, vsTU, outTopo, maxVerts, &rtPlan)));
    if (planned) {
        bool culled = false;
        for (const RtSnap &s : rtPlan.kept)
            if (s.hasCull) culled = true;
        const bool cullOk = !culled || rtPlan.kept.size() == 3u;
        const bool sepPoints = opt->xfb_separate != 0u &&
                               rtPlan.outVerts == 1u &&
                               opt->xfb_name_count > 0u &&
                               opt->xfb_name_count <= 2u;
        const bool interPoints = opt->xfb_separate == 0u &&
                                 rtPlan.outVerts == 1u &&
                                 !rtPlan.kept.empty();
        if (!xfbEnable) {
            rtBody = true;
        } else if (cullOk && opt->xfb_names && opt->xfb_name_count > 0u &&
                   !rtPlan.kept.empty() &&
                   ((rtPlan.outVerts == 3u && (rtPlan.kept.size() % 3u) == 0u) ||
                    sepPoints || interPoints)) {
            uint32_t off = 0u;
            uint32_t buf = 0u;
            bool split = false;
            bool ok = true;
            for (uint32_t ni = 0; ok && ni < opt->xfb_name_count; ++ni) {
                const char *nm = opt->xfb_names[ni];
                if (!nm || !nm[0]) { ok = false; break; }
                if (!sepPoints && std::strcmp(nm, "gl_NextBuffer") == 0) {
                    if (buf != 0u) { ok = false; break; }
                    buf = 1u;
                    off = 0u;
                    split = true;
                    continue;
                }
                int want = 0;
                if (gsTU) {
                    for (uint32_t di = 0; di < gsTU->decl_count; ++di) {
                        const MGLDecl *d = gsTU->decls[di];
                        if (!d || !d->name || std::strcmp(d->name, nm) != 0)
                            continue;
                        if ((d->qualifiers & MGL_AST_Q_OUT) == 0u)
                            continue;
                        want = d->layout_stream < 0 ? 0 : d->layout_stream;
                        break;
                    }
                }
                if (want != 0 && want != 1) { ok = false; break; }
                const RtSnap *baseSnap = nullptr;
                for (const RtSnap &s : rtPlan.kept) {
                    if (static_cast<int>(s.stream) != want) continue;
                    baseSnap = &s;
                    break;
                }
                if (!baseSnap) { ok = false; break; }
                auto it0 = baseSnap->vary.find(nm);
                if (it0 == baseSnap->vary.end() || it0->second.empty() ||
                    it0->second.size() > 4u) {
                    ok = false;
                    break;
                }
                const uint32_t comps = static_cast<uint32_t>(it0->second.size());
                for (const RtSnap &s : rtPlan.kept) {
                    if (static_cast<int>(s.stream) != want) continue;
                    auto it = s.vary.find(nm);
                    if (it == s.vary.end() || it->second.size() != comps) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                MeshXfbVar xv{};
                xv.name = nm;
                xv.comps = comps;
                xv.buf = sepPoints ? ni : buf;
                xv.byte_off = sepPoints ? 0u : off;
                xv.stream = static_cast<uint32_t>(want);
                xfbVars.push_back(xv);
                if (!sepPoints) off += comps * 4u;
            }
            if (ok && sepPoints && !xfbVars.empty()) {
                rtBody = true;
                xfbStrideLocal = xfbVars[0].comps * 4u;
                xfbStride1Local = xfbVars.size() > 1u ? xfbVars[1].comps * 4u : 0u;
                xfbSeparateLocal = xfbVars.size() > 1u;
            } else if (ok && split) {
                uint32_t s0 = 0u, s1 = 0u;
                for (const MeshXfbVar &xv : xfbVars) {
                    if (xv.buf == 0u) s0 += xv.comps * 4u;
                    else s1 += xv.comps * 4u;
                }
                if (s0 != 0u && s1 != 0u) {
                    rtBody = true;
                    xfbStrideLocal = s0;
                    xfbStride1Local = s1;
                    xfbSeparateLocal = true;
                    xfbPackLocal = culled;
                }
            } else if (ok && off > 0u) {
                rtBody = true;
                xfbStrideLocal = off;
                xfbPackLocal = culled;
            }
        }
    }
    if (bodyDynamic) *bodyDynamic = 0;
    if (xfbStrideOut) *xfbStrideOut = 0u;
    if (bodyPrimsOut) *bodyPrimsOut = 0u;
    if (stream1PrimsOut) *stream1PrimsOut = 0u;
    if (xfbCullOut) *xfbCullOut = 0u;
    if (xfbSeparateOut) *xfbSeparateOut = 0u;
    if (xfbStride1Out) *xfbStride1Out = 0u;
    if (atomicIncOut) *atomicIncOut = 0u;
    if (ssboAccessOut) *ssboAccessOut = 0u;
    if (ssboBindingOut) *ssboBindingOut = 0u;
    if (uboLoadOut) *uboLoadOut = 0u;
    if (imageStoreOut) *imageStoreOut = 0u;
    if (texSampleOut) *texSampleOut = 0u;
    if (plainNameOut && plainNameOut[0] != '\0') plainNameOut[0] = '\0';
    if (plainCompsOut) *plainCompsOut = 0u;
    if (uniformSumOut) *uniformSumOut = 0u;

    llvm::StructType *meshTy = llvm::StructType::create(ctx, "struct._mesh_t");
    llvm::Type *meshPtrTy = llvm::PointerType::get(meshTy, 7);
    std::vector<llvm::Type *> paramTys = {meshPtrTy, i8p, i8p, i8p};
    if (rtBody) paramTys.push_back(i8p);
    if (xfbEnable) paramTys.push_back(i8p);
    if (xfbEnable && xfbSeparateLocal) paramTys.push_back(i8p);
    const bool atomicArg =
        rtBody && (rtPlan.atomicInc || rtPlan.atomicRet != 0 || rtPlan.atomicArray ||
                   rtPlan.atomicPair);
    if (atomicArg) paramTys.push_back(i8p);
    const bool ssboArg = rtBody &&
        (rtPlan.ssboStore || rtPlan.ssboLoad || rtPlan.ssboLenStore ||
         rtPlan.ssboUintStore);
    const bool uboArg = rtBody && rtPlan.uboLoad;
    const bool imageArg = rtBody && rtPlan.imageStore;
    const bool texArg = rtBody && rtPlan.texSample;
    const bool usumArg = rtBody && rtPlan.uniformSum;
    llvm::StructType *texTy2d =
        llvm::StructType::create(ctx, "struct._texture_2d_t");
    llvm::StructType *smpTy =
        llvm::StructType::create(ctx, "struct._sampler_t");
    llvm::Type *texPtr = texTy2d->getPointerTo(1);
    llvm::Type *smpPtr = smpTy->getPointerTo(2);
    if (ssboArg) paramTys.push_back(i8p);
    if (uboArg) paramTys.push_back(i8p);
    if (usumArg) paramTys.push_back(i8p);
    if (imageArg) paramTys.push_back(texPtr);
    if (texArg) {
        paramTys.push_back(texPtr);
        paramTys.push_back(smpPtr);
    }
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
    llvm::Value *meshOut = &*argIt++;
    llvm::Value *paramsPtr = &*argIt++;
    llvm::Value *indexBufPtr = &*argIt++;
    llvm::Value *inputSrcPtr = &*argIt++;
    llvm::Value *vbuf1Ptr = rtBody ? &*argIt++ : nullptr;
    llvm::Value *xfbBufPtr = xfbEnable ? &*argIt++ : nullptr;
    llvm::Value *xfbBuf1Ptr = (xfbEnable && xfbSeparateLocal) ? &*argIt++ : nullptr;
    llvm::Value *atomicBufPtr = atomicArg ? &*argIt++ : nullptr;
    llvm::Value *ssboBufPtr = ssboArg ? &*argIt++ : nullptr;
    llvm::Value *uboBufPtr = uboArg ? &*argIt++ : nullptr;
    llvm::Value *usumBufPtr = usumArg ? &*argIt++ : nullptr;
    llvm::Value *imageTexPtr = imageArg ? &*argIt++ : nullptr;
    llvm::Value *sampleTexPtr = texArg ? &*argIt++ : nullptr;
    llvm::Value *sampleSmpPtr = texArg ? &*argIt++ : nullptr;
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
    llvm::Value *invocId = b.CreateExtractElement(tgPos, b.getInt32(1));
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
    for (uint32_t v = 0u; v < inPrimVerts && !rtPlan.uniformSum; ++v) {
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

    /* AIR mesh output intrinsics. Index is i8 because max_vertices <= 256. */
    llvm::FunctionCallee setVertexFn = mod.getOrInsertFunction(
        "air.set_position_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, v4f}, false));
    llvm::FunctionCallee setIndexFn = mod.getOrInsertFunction(
        "air.set_index_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i8}, false));
    llvm::FunctionCallee setLayerFn = mod.getOrInsertFunction(
        "air.set_render_target_array_index_mesh.i32",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32}, false));
    llvm::FunctionCallee setViewportFn = mod.getOrInsertFunction(
        "air.set_viewport_array_index_mesh.i32",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32}, false));
    llvm::FunctionCallee setPrimIdFn = mod.getOrInsertFunction(
        "air.set_primitive_id_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32}, false));
    llvm::FunctionCallee setPrimCountFn = mod.getOrInsertFunction(
        "air.set_primitive_count_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32}, false));

    const uint32_t vpp = vertsPerOutputPrim(outTopo);
    const uint32_t emitVerts = std::min(maxVerts, std::max(inPrimVerts, vpp));
    const uint32_t emitPrims =
        (outTopo == MGL_MESH_GS_OUT_POINTS) ? emitVerts
        : (outTopo == MGL_MESH_GS_OUT_LINES) ? ((emitVerts >= 2u) ? (emitVerts - 1u) : 1u)
        : ((emitVerts >= 3u) ? (emitVerts - 2u) : 1u);

    const bool haveBody = constBody || rtBody;
    if (bodyLowered) *bodyLowered = haveBody ? 1 : 0;
    if (rtBody && bodyDynamic) *bodyDynamic = 1;
    if (rtBody && (rtPlan.atomicInc || rtPlan.atomicRet != 0 || rtPlan.atomicArray ||
                   rtPlan.atomicPair) &&
        atomicIncOut)
        *atomicIncOut = 1u;
    if (rtBody && ssboAccessOut) {
        uint32_t acc = 0u;
        if (rtPlan.ssboLoad) acc |= 1u;
        if (rtPlan.ssboStore || rtPlan.ssboLenStore || rtPlan.ssboUintStore)
            acc |= 2u;
        *ssboAccessOut = acc;
        if (acc != 0u && ssboBindingOut) *ssboBindingOut = rtPlan.ssboBinding;
    }
    if (rtBody && rtPlan.uboLoad && uboLoadOut) *uboLoadOut = 1u;
    if (rtBody && rtPlan.imageStore && imageStoreOut) *imageStoreOut = 1u;
    if (rtBody && rtPlan.texSample && texSampleOut) *texSampleOut = 1u;
    if (rtBody && rtPlan.plainComps != 0u && plainNameOut) {
        std::snprintf(plainNameOut, 64, "%s", rtPlan.plainName);
        if (plainCompsOut) *plainCompsOut = rtPlan.plainComps;
    }
    if (rtBody) {
        const uint32_t vppOut = rtPlan.outVerts ? rtPlan.outVerts : 3u;
        uint32_t n0 = 0u, n1 = 0u;
        for (const RtSnap &s : rtPlan.kept) {
            if (s.stream == 0u) n0++;
            else if (s.stream == 1u) n1++;
        }
        if (bodyPrimsOut && vppOut != 0u)
            *bodyPrimsOut = n0 / vppOut;
        if (rtPlan.uniformSum && bodyPrimsOut)
            *bodyPrimsOut = 1u;
        if (rtPlan.uniformSum && uniformSumOut)
            *uniformSumOut = 1u;
        if (stream1PrimsOut && vppOut != 0u)
            *stream1PrimsOut = n1 / vppOut;
    }
    if (rtBody && xfbStrideLocal != 0u) {
        if (xfbStrideOut) *xfbStrideOut = xfbStrideLocal;
        if (xfbCullOut) *xfbCullOut = xfbPackLocal ? 1u : 0u;
        if (xfbSeparateOut) *xfbSeparateOut = xfbSeparateLocal ? 1u : 0u;
        if (xfbStride1Out) *xfbStride1Out = xfbStride1Local;
    }

    auto emitVarying = [&](const MeshSnap *snap, uint32_t vertexIndex) {
        for (const VarSym &out : gsOutputs) {
            if (out.location == UINT32_MAX) continue;
            if (out.type.isArray() || out.type.isMatrix()) continue;
            if (out.type.scalar != MGLIR_SCALAR_FLOAT) continue;
            const uint32_t comps = out.type.vec ? out.type.vec : 1u;
            if (comps < 1u || comps > 4u) continue;
            const char *iname = "air.set_vertex_data_mesh.f32";
            llvm::Type *ty = f32;
            if (comps == 2u) {
                iname = "air.set_vertex_data_mesh.v2f32";
                ty = llvm::FixedVectorType::get(f32, 2);
            } else if (comps == 3u) {
                iname = "air.set_vertex_data_mesh.v3f32";
                ty = llvm::FixedVectorType::get(f32, 3);
            } else if (comps == 4u) {
                iname = "air.set_vertex_data_mesh.v4f32";
                ty = v4f;
            }
            llvm::Value *val = nullptr;
            if (snap) {
                auto it = snap->outs.find(out.name);
                const float *src = (it != snap->outs.end()) ? it->second.c : nullptr;
                if (comps == 1u) {
                    val = llvm::ConstantFP::get(f32, src ? src[0] : 0.f);
                } else {
                    llvm::SmallVector<llvm::Constant *, 4> el;
                    for (uint32_t c = 0; c < comps; ++c) {
                        float cv = src ? src[c] : 0.f;
                        el.push_back(llvm::ConstantFP::get(f32, cv));
                    }
                    val = llvm::ConstantVector::get(el);
                }
            } else {
                val = llvm::Constant::getNullValue(ty);
            }
            llvm::FunctionCallee setData = mod.getOrInsertFunction(
                iname, llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32, ty}, false));
            b.CreateCall(setData, {meshOut, b.getInt32(out.location),
                                   b.getInt32(vertexIndex), val});
        }
    };

    if (rtBody) {
        meshEmitRuntime(b, mod, meshOut, paramsPtr, indexBufPtr, inputSrcPtr, vbuf1Ptr,
                        primId, effInst, invocId, rtPlan, gsOutputs, rasterDiscard,
                        xfbStrideLocal ? xfbBufPtr : nullptr,
                        xfbStrideLocal ? &xfbVars : nullptr, xfbStrideLocal,
                        xfbPackLocal, xfbSeparateLocal ? xfbBuf1Ptr : nullptr,
                        xfbSeparateLocal, xfbStride1Local, atomicBufPtr,
                        ssboBufPtr, uboBufPtr, imageTexPtr, sampleTexPtr,
                        sampleSmpPtr, usumBufPtr);
        b.CreateBr(doneBB);
        b.SetInsertPoint(doneBB);
        b.CreateRetVoid();
    } else if (constBody) {
        for (uint32_t i = 0; i < constKept.size(); ++i) {
            const MeshSnap &s = constKept[i];
            llvm::Value *pos = llvm::ConstantVector::get({
                llvm::ConstantFP::get(f32, s.pos.c[0]),
                llvm::ConstantFP::get(f32, s.pos.c[1]),
                llvm::ConstantFP::get(f32, s.pos.c[2]),
                llvm::ConstantFP::get(f32, s.pos.c[3])});
            b.CreateCall(setVertexFn, {meshOut, b.getInt32(i), pos});
            emitVarying(&s, i);
        }
        const uint32_t prims = static_cast<uint32_t>(constKept.size() / 3u);
        for (uint32_t p = 0; p < prims; ++p) {
            for (uint32_t k = 0; k < 3u; ++k) {
                uint32_t idx = p * 3u + k;
                b.CreateCall(setIndexFn, {meshOut, b.getInt32(p * 3u + k),
                                          b.getInt8(static_cast<uint8_t>(idx))});
            }
            /* Provoking vertex is the last vertex of the strip triangle. */
            const MeshSnap &provoking = constKept[p * 3u + 2u];
            if (usesLayer) {
                b.CreateCall(setLayerFn, {meshOut, b.getInt32(p),
                                          b.getInt32(provoking.layer)});
            }
            if (usesViewport) {
                b.CreateCall(setViewportFn, {meshOut, b.getInt32(p),
                                             b.getInt32(provoking.viewport)});
            }
        }
        b.CreateCall(setPrimCountFn, {meshOut, b.getInt32(rasterDiscard ? 0u : prims)});
        b.CreateBr(doneBB);
        b.SetInsertPoint(doneBB);
        b.CreateRetVoid();
    } else {
    for (uint32_t i = 0u; i < emitVerts; ++i) {
        llvm::Value *pos = inPositions[i % inPositions.size()];
        b.CreateCall(setVertexFn, {meshOut, b.getInt32(i), pos});
        emitVarying(nullptr, i);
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
            b.CreateCall(setIndexFn, {meshOut, b.getInt32(p * vpp + k),
                                      b.getInt8(static_cast<uint8_t>(idxVal))});
        }
        if (usesLayer) {
            b.CreateCall(setLayerFn, {meshOut, b.getInt32(p), b.getInt32(0)});
        }
        if (usesViewport) {
            b.CreateCall(setViewportFn, {meshOut, b.getInt32(p), b.getInt32(0)});
        }
        if (usesPrimId) {
            b.CreateCall(setPrimIdFn, {meshOut, b.getInt32(p), primId});
        }
    }

    /* GL_RASTERIZER_DISCARD forces primitive_count = 0 while keeping XFB intact. */
    b.CreateCall(setPrimCountFn, {meshOut, b.getInt32(rasterDiscard ? 0u : emitPrims)});
    b.CreateBr(doneBB);

    b.SetInsertPoint(doneBB);
    b.CreateRetVoid();
    }

    /* ---- !air.mesh metadata (mesh object is argument 0) ---- */
    const char *topo = airMeshTopologyToken(outTopo);
    char airTopo[32];
    std::snprintf(airTopo, sizeof(airTopo), "air.%s", topo);
    const bool hasPrimOut = usesLayer || usesViewport || usesPrimId;
    char meshTypeName[96];
    std::snprintf(meshTypeName, sizeof(meshTypeName),
                  "mesh<mgl_vout, %s, %u, %u, %s>",
                  hasPrimOut ? "mgl_pout" : "void", maxVerts, maxPrims, topo);

    std::vector<llvm::Metadata *> vtxOutNodes;
    vtxOutNodes.push_back(llvm::MDNode::get(
        ctx, {mdStr(ctx, "air.position"), mdStr(ctx, "air.arg_type_name"),
              mdStr(ctx, "float4"), mdStr(ctx, "air.arg_name"),
              mdStr(ctx, "position")}));
    if (outTopo == MGL_MESH_GS_OUT_POINTS) {
        vtxOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.point_size"), mdStr(ctx, "air.arg_type_name"),
                  mdStr(ctx, "float"), mdStr(ctx, "air.arg_name"),
                  mdStr(ctx, "psize")}));
    }
    for (const VarSym &v : gsOutputs) {
        if (v.location == UINT32_MAX) continue;
        std::string tag = std::string("mgl_loc_") + std::to_string(v.location);
        /* A GS fragment input carries a scalar uint as a float. */
        MType outTy = v.type;
        if (v.type.scalar == MGLIR_SCALAR_UINT && v.type.vec == 0u)
            outTy.scalar = MGLIR_SCALAR_FLOAT;
        std::string gen = airGenerated(tag, outTy);
        std::string tyName = mslTypeName(outTy);
        vtxOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.mesh_vertex_data"), mdI32(ctx, v.location),
                  mdStr(ctx, gen.c_str()),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, tyName.c_str()),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, tag.c_str())}));
    }
    std::vector<llvm::Metadata *> primOutNodes;
    if (usesLayer) {
        primOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.render_target_array_index"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint"),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, "layer")}));
    }
    if (usesViewport) {
        primOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.viewport_array_index"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint"),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, "viewport")}));
    }
    if (usesPrimId) {
        primOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.primitive_id"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint"),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, "primitive_id")}));
    }
    llvm::Metadata *typeInfo = llvm::MDNode::get(
        ctx, {mdStr(ctx, "air.mesh_type_info"),
              llvm::MDNode::get(ctx, vtxOutNodes),
              llvm::MDNode::get(ctx, primOutNodes),
              mdI32(ctx, maxVerts), mdI32(ctx, maxPrims), mdStr(ctx, airTopo)});

    std::vector<llvm::Metadata *> argNodes;
    argNodes.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, 0), mdStr(ctx, "air.mesh"), typeInfo,
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, meshTypeName),
              mdStr(ctx, "air.arg_name"), mdStr(ctx, "out")}));
    auto pushBufArg = [&](uint32_t argIdx, uint32_t slot, uint32_t size,
                          const char *access, const char *name) {
        argNodes.push_back(llvm::MDNode::get(
            ctx, {mdI32(ctx, argIdx), mdStr(ctx, "air.buffer"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, slot),
                  mdI32(ctx, 1), mdStr(ctx, access),
                  mdStr(ctx, "air.address_space"), mdI32(ctx, 1),
                  mdStr(ctx, "air.arg_type_size"), mdI32(ctx, size),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, name)}));
    };
    pushBufArg(1u, MGL_MESH_GS_PARAMS_BUFFER_SLOT,
               static_cast<uint32_t>(sizeof(MGLMeshGSParams)),
               xfbPackLocal ? "air.read_write" : "air.read", "mgl_mesh_gs_params");
    pushBufArg(2u, MGL_MESH_GS_INDEX_BUFFER_SLOT, 4u, "air.read",
               "mgl_mesh_gs_index_buf");
    pushBufArg(3u, fromTess ? MGL_MESH_GS_TESS_RING_BUFFER_SLOT : 0u, 16u,
               "air.read", fromTess ? "mgl_tess_ring_buf" : "mgl_vertex_buf0");
    uint32_t nextArg = 4u;
    if (rtBody) {
        pushBufArg(nextArg, 1u, 16u, "air.read", "mgl_vertex_buf1");
        nextArg++;
    }
    if (xfbEnable) {
        pushBufArg(nextArg, MGL_MESH_GS_XFB_BUFFER_SLOT, 16u, "air.read_write",
                   "mgl_mesh_gs_xfb_buf");
        nextArg++;
        if (xfbSeparateLocal) {
            pushBufArg(nextArg, MGL_MESH_GS_XFB_BUFFER1_SLOT, 16u,
                       "air.read_write", "mgl_mesh_gs_xfb_buf1");
            nextArg++;
        }
    }
    if (atomicArg) {
        pushBufArg(nextArg, MGL_MESH_GS_ATOMIC_BUFFER_SLOT, 4u,
                   "air.read_write", "mgl_mesh_gs_atomic_buf");
        nextArg++;
    }
    auto pushTexArg = [&](uint32_t argIdx, uint32_t slot, const char *access,
                          const char *typeName, const char *name) {
        argNodes.push_back(llvm::MDNode::get(
            ctx, {mdI32(ctx, argIdx), mdStr(ctx, "air.texture"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, slot),
                  mdI32(ctx, 1), mdStr(ctx, access),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, typeName),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, name)}));
    };
    if (ssboArg) {
        pushBufArg(nextArg, MGL_MESH_GS_SSBO_SLOT, 16u, "air.read_write",
                   "mgl_mesh_gs_ssbo");
        nextArg++;
    }
    if (uboArg) {
        pushBufArg(nextArg, MGL_MESH_GS_UBO_SLOT,
                   (rtPlan.uboCols == 0u ? 1u : rtPlan.uboCols) * 16u, "air.read",
                   "mgl_mesh_gs_ubo");
        nextArg++;
    }
    if (usumArg) {
        pushBufArg(nextArg, MGL_MESH_GS_USUM_SLOT, 16u, "air.read",
                   "mgl_mesh_gs_usum");
        nextArg++;
    }
    if (imageArg) {
        pushTexArg(nextArg, MGL_MESH_GS_IMAGE_SLOT, "air.read_write",
                   "texture2d<float, read_write>", "mgl_mesh_gs_image");
        nextArg++;
    }
    if (texArg) {
        pushTexArg(nextArg, MGL_MESH_GS_TEX_SLOT, "air.sample",
                   "texture2d<float, sample>", "mgl_mesh_gs_tex");
        nextArg++;
        argNodes.push_back(llvm::MDNode::get(
            ctx, {mdI32(ctx, nextArg), mdStr(ctx, "air.sampler"),
                  mdStr(ctx, "air.location_index"),
                  mdI32(ctx, MGL_MESH_GS_SAMPLER_SLOT), mdI32(ctx, 1),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "sampler"),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, "mgl_mesh_gs_smp")}));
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
              llvm::MDNode::get(ctx, {}),
              llvm::MDNode::get(ctx, argNodes)}));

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

bool tessLit(const MGLExpr *e, int want) {
    int v = 0;
    return rtConstInt(e, &v) && v == want;
}

bool tessIsVar(const MGLExpr *e, const char *name) {
    return e && e->kind == MGL_EXPR_VAR_REF && e->u.var_ref.name &&
           std::strcmp(e->u.var_ref.name, name) == 0;
}

bool tessInvIndex(const MGLExpr *e, const char *arr) {
    return e && e->kind == MGL_EXPR_INDEX && tessIsVar(e->u.index.object, arr) &&
           tessIsVar(e->u.index.index, "gl_InvocationID");
}

bool tessVec3(const MGLExpr *e, int x, int y, int z) {
    if (!e || e->kind != MGL_EXPR_CALL || !e->u.call.name ||
        std::strcmp(e->u.call.name, "vec3") != 0)
        return false;
    if (e->u.call.arg_count == 1u)
        return x == y && y == z && tessLit(e->u.call.args[0], x);
    return e->u.call.arg_count == 3u && tessLit(e->u.call.args[0], x) &&
           tessLit(e->u.call.args[1], y) && tessLit(e->u.call.args[2], z);
}

bool tessGlInPos(const MGLExpr *e, int slot) {
    if (!e || e->kind != MGL_EXPR_MEMBER || !e->u.member.field ||
        std::strcmp(e->u.member.field, "gl_Position") != 0)
        return false;
    const MGLExpr *ix = e->u.member.object;
    int got = -1;
    return ix && ix->kind == MGL_EXPR_INDEX && tessIsVar(ix->u.index.object, "gl_in") &&
           rtConstInt(ix->u.index.index, &got) && got == slot;
}

bool tessSwizzle(const MGLExpr *e, const char *field) {
    return e && e->kind == MGL_EXPR_MEMBER && tessIsVar(e->u.member.object, "gl_TessCoord") &&
           e->u.member.field && std::strcmp(e->u.member.field, field) == 0;
}

bool tessBaryTerm(const MGLExpr *e, int slot, const char *field) {
    if (!e || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_MUL)
        return false;
    return (tessGlInPos(e->u.binary.lhs, slot) && tessSwizzle(e->u.binary.rhs, field)) ||
           (tessGlInPos(e->u.binary.rhs, slot) && tessSwizzle(e->u.binary.lhs, field));
}

bool tessBarycentric(const MGLExpr *e) {
    if (!e || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_ADD)
        return false;
    const MGLExpr *left = e->u.binary.lhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_ADD)
        return false;
    return tessBaryTerm(left->u.binary.lhs, 0, "x") &&
           tessBaryTerm(left->u.binary.rhs, 1, "y") &&
           tessBaryTerm(e->u.binary.rhs, 2, "z");
}

/* GL 4.6 §11.2.2: outer and inner levels of 1 with equal spacing emit the
 * three domain corners. Barycentric evaluation of those corners is the
 * three control points, so the patch is one triangle. */
bool tessLitFloat(const MGLExpr *e, float *out) {
    if (!e || !out || e->kind != MGL_EXPR_LITERAL) return false;
    *out = static_cast<float>(e->u.literal.value);
    return true;
}

bool tessVec2In(const MGLTranslationUnit *vsTU, const char *name) {
    if (!vsTU || !name) return false;
    for (uint32_t i = 0; i < vsTU->decl_count; ++i) {
        const MGLDecl *d = vsTU->decls[i];
        if (!d || !d->name || !d->type || std::strcmp(d->name, name) != 0) continue;
        return (d->qualifiers & MGL_AST_Q_IN) != 0u &&
               d->type->base == MGL_AST_TYPE_FLOAT && d->type->vec_size == 2;
    }
    return false;
}

/* position.x + float(gl_InstanceID) * k. gl_InstanceID does not include the
 * base instance (GLSL 4.60 §7.1). */
bool tessInstanceX(const MGLExpr *e, const char **attr, float *scale) {
    if (!e || !attr || !scale || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_ADD)
        return false;
    const MGLExpr *mem = e->u.binary.lhs;
    const MGLExpr *term = e->u.binary.rhs;
    if (!mem || mem->kind != MGL_EXPR_MEMBER) {
        mem = e->u.binary.rhs;
        term = e->u.binary.lhs;
    }
    if (!mem || mem->kind != MGL_EXPR_MEMBER || !mem->u.member.field ||
        std::strcmp(mem->u.member.field, "x") != 0 ||
        !tessIsVar(mem->u.member.object, mem->u.member.object ? mem->u.member.object->u.var_ref.name : ""))
        return false;
    if (!mem->u.member.object || mem->u.member.object->kind != MGL_EXPR_VAR_REF ||
        !mem->u.member.object->u.var_ref.name)
        return false;
    if (!term || term->kind != MGL_EXPR_BINARY || term->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *call = term->u.binary.lhs;
    const MGLExpr *lit = term->u.binary.rhs;
    if (!call || call->kind != MGL_EXPR_CALL) {
        call = term->u.binary.rhs;
        lit = term->u.binary.lhs;
    }
    float k = 0.f;
    if (!call || call->kind != MGL_EXPR_CALL || !call->u.call.name ||
        std::strcmp(call->u.call.name, "float") != 0 || call->u.call.arg_count != 1u ||
        !tessIsVar(call->u.call.args[0], "gl_InstanceID") || !tessLitFloat(lit, &k))
        return false;
    *attr = mem->u.member.object->u.var_ref.name;
    *scale = k;
    return true;
}

struct TessShift {
    float xInst;
    float yInst;
    float yPrim;
    int resources;
    int cw;
    int isolines;
    int points;
    int quads;
    int fan6;
    int xfb;
    int quadLevels;
    int quadCull;
    int isoCull;
    int frac;
    int isoRuntime;
    int patchTri;
    int cpColor;
    int color4;
    int factor0;
    int blk;
    int isoSplit;
    int imgSize;
    int imgTcs;
};

/* Equal spacing, no point mode. cw reverses the control-point order so a
 * back-face cull sees the layout's winding. */
bool tessLevel1Layout(const MGLTranslationUnit *tes, int *cw) {
    if (!tes || !cw || tes->layout_point_mode) return false;
    if (tes->layout_primitive != MGL_AST_TES_TRIANGLES ||
        tes->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    if (tes->layout_winding == MGL_AST_WINDING_CW) {
        *cw = 1;
        return true;
    }
    if (tes->layout_winding == MGL_AST_WINDING_CCW) {
        *cw = 0;
        return true;
    }
    return false;
}

/* No tessellation control shader: levels stay at the default 1.0. */
bool tessLevel1EvalOnly(const MGLTranslationUnit *vsTU,
                        const MGLTranslationUnit *tesTU,
                        uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    int cw = 0;
    if (!tessLevel1Layout(tesTU, &cw))
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 1u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0) return false;
    const char *attr = nullptr;
    float scale = 0.f;
    if (ctor->u.call.arg_count == 3u && ctor->u.call.args[0] &&
        ctor->u.call.args[0]->kind == MGL_EXPR_VAR_REF &&
        ctor->u.call.args[0]->u.var_ref.name &&
        tessLit(ctor->u.call.args[1], 0) && tessLit(ctor->u.call.args[2], 1)) {
        attr = ctor->u.call.args[0]->u.var_ref.name;
    } else if (ctor->u.call.arg_count == 4u &&
               tessInstanceX(ctor->u.call.args[0], &attr, &scale) &&
               ctor->u.call.args[1] && ctor->u.call.args[1]->kind == MGL_EXPR_MEMBER &&
               ctor->u.call.args[1]->u.member.field &&
               std::strcmp(ctor->u.call.args[1]->u.member.field, "y") == 0 &&
               tessIsVar(ctor->u.call.args[1]->u.member.object, attr) &&
               tessLit(ctor->u.call.args[2], 0) && tessLit(ctor->u.call.args[3], 1)) {
    } else {
        return false;
    }
    if (!tessVec2In(vsTU, attr)) return false;
    const MGLStmt *tesPos = tesBody->u.compound.stmts[0];
    if (!tesPos || tesPos->kind != MGL_STMT_EXPR || !tesPos->u.expr.expr) return false;
    const MGLExpr *tp = tesPos->u.expr.expr;
    if (tp->kind != MGL_EXPR_ASSIGN || !tessIsVar(tp->u.assign.lhs, "gl_Position") ||
        !tessBarycentric(tp->u.assign.rhs))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->xInst = scale;
    shift->cw = cw;
    return true;
}

bool tessArrayTerm(const MGLExpr *e, const char *name, int slot, const char *field) {
    if (!e || !name || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *ix = e->u.binary.lhs;
    const MGLExpr *sw = e->u.binary.rhs;
    if (!ix || ix->kind != MGL_EXPR_INDEX) {
        ix = e->u.binary.rhs;
        sw = e->u.binary.lhs;
    }
    int got = -1;
    return ix && ix->kind == MGL_EXPR_INDEX && tessIsVar(ix->u.index.object, name) &&
           rtConstInt(ix->u.index.index, &got) && got == slot && tessSwizzle(sw, field);
}

bool tessBaryArray(const MGLExpr *e, const char *name) {
    if (!e || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_ADD) return false;
    const MGLExpr *left = e->u.binary.lhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_ADD)
        return false;
    return tessArrayTerm(left->u.binary.lhs, name, 0, "x") &&
           tessArrayTerm(left->u.binary.rhs, name, 1, "y") &&
           tessArrayTerm(e->u.binary.rhs, name, 2, "z");
}

bool tessYOffset(const MGLExpr *e, const char *idName, float *scale) {
    if (!e || !scale || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *call = e->u.binary.lhs;
    const MGLExpr *lit = e->u.binary.rhs;
    if (!call || call->kind != MGL_EXPR_CALL) {
        call = e->u.binary.rhs;
        lit = e->u.binary.lhs;
    }
    float k = 0.f;
    if (!call || call->kind != MGL_EXPR_CALL || !call->u.call.name ||
        std::strcmp(call->u.call.name, "float") != 0 || call->u.call.arg_count != 1u ||
        !tessIsVar(call->u.call.args[0], idName) || !tessLitFloat(lit, &k))
        return false;
    *scale = k;
    return true;
}

/* Two patches per instance. The VS lifts y by gl_InstanceID, and the TES
 * adds gl_PrimitiveID to y. That id is the patch index inside the instance. */
bool tessLevel1Multi(const MGLTranslationUnit *vsTU,
                     const MGLTranslationUnit *tesTU,
                     uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    int cw = 0;
    if (!tessLevel1Layout(tesTU, &cw))
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 2u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *s0 = vsBody->u.compound.stmts[0];
    if (!s0 || s0->kind != MGL_STMT_EXPR || !s0->u.expr.expr) return false;
    const MGLExpr *as0 = s0->u.expr.expr;
    if (as0->kind != MGL_EXPR_ASSIGN || !as0->u.assign.lhs ||
        as0->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
        !as0->u.assign.lhs->u.var_ref.name || !as0->u.assign.rhs ||
        as0->u.assign.rhs->kind != MGL_EXPR_BINARY ||
        as0->u.assign.rhs->u.binary.op != MGL_OP_ADD)
        return false;
    const char *vary = as0->u.assign.lhs->u.var_ref.name;
    const MGLExpr *add = as0->u.assign.rhs;
    const MGLExpr *pos = add->u.binary.lhs;
    const MGLExpr *ctor = add->u.binary.rhs;
    if (!pos || pos->kind != MGL_EXPR_VAR_REF) {
        pos = add->u.binary.rhs;
        ctor = add->u.binary.lhs;
    }
    if (!pos || pos->kind != MGL_EXPR_VAR_REF || !pos->u.var_ref.name ||
        !tessVec2In(vsTU, pos->u.var_ref.name) || !ctor ||
        ctor->kind != MGL_EXPR_CALL || !ctor->u.call.name ||
        std::strcmp(ctor->u.call.name, "vec2") != 0 || ctor->u.call.arg_count != 2u ||
        !tessLit(ctor->u.call.args[0], 0))
        return false;
    float yInst = 0.f;
    if (!tessYOffset(ctor->u.call.args[1], "gl_InstanceID", &yInst)) return false;
    const MGLStmt *s1 = vsBody->u.compound.stmts[1];
    if (!s1 || s1->kind != MGL_STMT_EXPR || !s1->u.expr.expr) return false;
    const MGLExpr *as1 = s1->u.expr.expr;
    if (as1->kind != MGL_EXPR_ASSIGN || !tessIsVar(as1->u.assign.lhs, "gl_Position") ||
        !as1->u.assign.rhs || as1->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = as1->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], vary) ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    int sawOut = 0;
    int sawIn = 0;
    for (uint32_t i = 0; i < vsTU->decl_count; ++i) {
        const MGLDecl *d = vsTU->decls[i];
        if (!d || !d->name || !d->type || std::strcmp(d->name, vary) != 0) continue;
        if ((d->qualifiers & MGL_AST_Q_OUT) == 0u || d->array_count != 0u ||
            d->type->base != MGL_AST_TYPE_FLOAT || d->type->vec_size != 2)
            return false;
        sawOut = 1;
    }
    for (uint32_t i = 0; i < tesTU->decl_count; ++i) {
        const MGLDecl *d = tesTU->decls[i];
        if (!d || !d->name || !d->type || std::strcmp(d->name, vary) != 0) continue;
        if ((d->qualifiers & MGL_AST_Q_IN) == 0u || d->array_count != 1u ||
            !d->array_dims || d->array_dims[0] != 0u ||
            d->type->base != MGL_AST_TYPE_FLOAT || d->type->vec_size != 2)
            return false;
        sawIn = 1;
    }
    if (!sawOut || !sawIn) return false;
    const MGLStmt *t0 = tesBody->u.compound.stmts[0];
    if (!t0 || t0->kind != MGL_STMT_DECL || !t0->u.decl.decl || !t0->u.decl.decl->name ||
        !t0->u.decl.decl->type || t0->u.decl.decl->array_count != 0u ||
        t0->u.decl.decl->type->base != MGL_AST_TYPE_FLOAT ||
        t0->u.decl.decl->type->vec_size != 2 ||
        !tessBaryArray(t0->u.decl.decl->init, vary))
        return false;
    const char *local = t0->u.decl.decl->name;
    const MGLStmt *t1 = tesBody->u.compound.stmts[1];
    if (!t1 || t1->kind != MGL_STMT_EXPR || !t1->u.expr.expr) return false;
    const MGLExpr *tp = t1->u.expr.expr;
    if (tp->kind != MGL_EXPR_ASSIGN || !tessIsVar(tp->u.assign.lhs, "gl_Position") ||
        !tp->u.assign.rhs || tp->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *tv = tp->u.assign.rhs;
    if (!tv->u.call.name || std::strcmp(tv->u.call.name, "vec4") != 0 ||
        tv->u.call.arg_count != 3u || !tessIsVar(tv->u.call.args[0], local) ||
        !tessLit(tv->u.call.args[1], 0) || !tessLit(tv->u.call.args[2], 1))
        return false;
    const MGLStmt *t2 = tesBody->u.compound.stmts[2];
    if (!t2 || t2->kind != MGL_STMT_EXPR || !t2->u.expr.expr) return false;
    const MGLExpr *inc = t2->u.expr.expr;
    if (inc->kind != MGL_EXPR_ASSIGN || inc->u.assign.op != MGL_OP_ADD_ASSIGN ||
        !inc->u.assign.lhs || inc->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !inc->u.assign.lhs->u.member.field ||
        std::strcmp(inc->u.assign.lhs->u.member.field, "y") != 0 ||
        !tessIsVar(inc->u.assign.lhs->u.member.object, "gl_Position"))
        return false;
    float yPrim = 0.f;
    if (!tessYOffset(inc->u.assign.rhs, "gl_PrimitiveID", &yPrim)) return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->yInst = yInst;
    shift->cw = cw;
    shift->yPrim = yPrim;
    return true;
}

bool tessLevel1Match(const MGLTranslationUnit *vsTU,
                     const MGLTranslationUnit *tcsTU,
                     const MGLTranslationUnit *tesTU,
                     uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    *shift = TessShift{};
    if (tcsTU->layout_vertices != 3) return false;
    int cw = 0;
    if (!tessLevel1Layout(tesTU, &cw)) return false;
    shift->cw = cw;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tcsBody = meshMainBody(tcsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 2u ||
        !tcsBody || tcsBody->kind != MGL_STMT_COMPOUND || tcsBody->u.compound.count != 3u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 2u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position"))
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor || ctor->kind != MGL_EXPR_CALL || !ctor->u.call.name ||
        std::strcmp(ctor->u.call.name, "vec4") != 0 || ctor->u.call.arg_count != 3u ||
        !ctor->u.call.args[0] || ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1))
        return false;
    const char *posName = ctor->u.call.args[0]->u.var_ref.name;
    const MGLStmt *vsCol = vsBody->u.compound.stmts[1];
    if (!vsCol || vsCol->kind != MGL_STMT_EXPR || !vsCol->u.expr.expr) return false;
    const MGLExpr *colAs = vsCol->u.expr.expr;
    if (colAs->kind != MGL_EXPR_ASSIGN || !colAs->u.assign.lhs ||
        colAs->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
        !colAs->u.assign.lhs->u.var_ref.name || !tessVec3(colAs->u.assign.rhs, 1, 1, 1))
        return false;
    const char *vsVary = colAs->u.assign.lhs->u.var_ref.name;
    bool sawPos = false;
    for (uint32_t i = 0; i < vsTU->decl_count; ++i) {
        const MGLDecl *d = vsTU->decls[i];
        if (!d || !d->name || !d->type || std::strcmp(d->name, posName) != 0) continue;
        if ((d->qualifiers & MGL_AST_Q_IN) == 0u || d->type->base != MGL_AST_TYPE_FLOAT ||
            d->type->vec_size != 2)
            return false;
        sawPos = true;
    }
    if (!sawPos) return false;

    const MGLStmt *copyPos = tcsBody->u.compound.stmts[0];
    const MGLStmt *copyVar = tcsBody->u.compound.stmts[1];
    const MGLStmt *gate = tcsBody->u.compound.stmts[2];
    if (!copyPos || copyPos->kind != MGL_STMT_EXPR || !copyPos->u.expr.expr) return false;
    const MGLExpr *cp = copyPos->u.expr.expr;
    if (cp->kind != MGL_EXPR_ASSIGN || !cp->u.assign.lhs || !cp->u.assign.rhs ||
        cp->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.lhs->u.member.field ||
        std::strcmp(cp->u.assign.lhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.lhs->u.member.object, "gl_out") ||
        cp->u.assign.rhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.rhs->u.member.field ||
        std::strcmp(cp->u.assign.rhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.rhs->u.member.object, "gl_in"))
        return false;
    if (!copyVar || copyVar->kind != MGL_STMT_EXPR || !copyVar->u.expr.expr) return false;
    const MGLExpr *cv = copyVar->u.expr.expr;
    if (cv->kind != MGL_EXPR_ASSIGN || !cv->u.assign.lhs || !cv->u.assign.rhs)
        return false;
    if (!gate || gate->kind != MGL_STMT_IF || gate->u.ifs.else_ || !gate->u.ifs.cond ||
        !gate->u.ifs.then)
        return false;
    const MGLExpr *cond = gate->u.ifs.cond;
    if (cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(cond->u.binary.lhs, "gl_InvocationID") || !tessLit(cond->u.binary.rhs, 0))
        return false;
    const MGLStmt *then = gate->u.ifs.then;
    if (then->kind != MGL_STMT_COMPOUND || then->u.compound.count != 5u)
        return false;
    const char *patchName = nullptr;
    const char *ctrlName = nullptr;
    if (!tessInvIndex(cv->u.assign.rhs, vsVary)) return false;
    if (cv->u.assign.lhs->kind != MGL_EXPR_INDEX ||
        !cv->u.assign.lhs->u.index.object ||
        cv->u.assign.lhs->u.index.object->kind != MGL_EXPR_VAR_REF)
        return false;
    if (!tessIsVar(cv->u.assign.lhs->u.index.index, "gl_InvocationID") ||
        !cv->u.assign.lhs->u.index.object->u.var_ref.name)
        return false;
    ctrlName = cv->u.assign.lhs->u.index.object->u.var_ref.name;
    int levels = 0;
    for (uint32_t i = 0; i < 5u; ++i) {
        const MGLStmt *st = then->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *as = st->u.expr.expr;
        if (as->kind != MGL_EXPR_ASSIGN || !as->u.assign.lhs || !as->u.assign.rhs)
            return false;
        if (tessVec3(as->u.assign.rhs, 0, 1, 0) &&
            as->u.assign.lhs->kind == MGL_EXPR_VAR_REF && as->u.assign.lhs->u.var_ref.name) {
            patchName = as->u.assign.lhs->u.var_ref.name;
            continue;
        }
        if (!tessLit(as->u.assign.rhs, 1) || as->u.assign.lhs->kind != MGL_EXPR_INDEX)
            return false;
        int slot = -1;
        const MGLExpr *ix = as->u.assign.lhs;
        if (!rtConstInt(ix->u.index.index, &slot)) return false;
        const char *arr = (ix->u.index.object && ix->u.index.object->kind == MGL_EXPR_VAR_REF)
                              ? ix->u.index.object->u.var_ref.name
                              : nullptr;
        if (!arr) return false;
        if (std::strcmp(arr, "gl_TessLevelOuter") == 0 && slot >= 0 && slot <= 2)
            levels++;
        else if (std::strcmp(arr, "gl_TessLevelInner") == 0 && slot == 0)
            levels++;
        else
            return false;
    }
    if (!patchName || !ctrlName || levels != 4) return false;

    const MGLStmt *tesPos = tesBody->u.compound.stmts[0];
    const MGLStmt *tesCol = tesBody->u.compound.stmts[1];
    if (!tesPos || tesPos->kind != MGL_STMT_EXPR || !tesPos->u.expr.expr) return false;
    const MGLExpr *tp = tesPos->u.expr.expr;
    if (tp->kind != MGL_EXPR_ASSIGN || !tessIsVar(tp->u.assign.lhs, "gl_Position") ||
        !tessBarycentric(tp->u.assign.rhs))
        return false;
    if (!tesCol || tesCol->kind != MGL_STMT_EXPR || !tesCol->u.expr.expr) return false;
    const MGLExpr *tc = tesCol->u.expr.expr;
    if (tc->kind != MGL_EXPR_ASSIGN || !tc->u.assign.lhs || !tc->u.assign.rhs ||
        tc->u.assign.lhs->kind != MGL_EXPR_VAR_REF || !tc->u.assign.lhs->u.var_ref.name)
        return false;
    const MGLExpr *mul = tc->u.assign.rhs;
    if (mul->kind != MGL_EXPR_BINARY || mul->u.binary.op != MGL_OP_MUL) return false;
    const MGLExpr *ctrl = nullptr;
    if (tessIsVar(mul->u.binary.lhs, patchName)) ctrl = mul->u.binary.rhs;
    else if (tessIsVar(mul->u.binary.rhs, patchName)) ctrl = mul->u.binary.lhs;
    else return false;
    int zero = -1;
    if (!ctrl || ctrl->kind != MGL_EXPR_INDEX || !tessIsVar(ctrl->u.index.object, ctrlName) ||
        !rtConstInt(ctrl->u.index.index, &zero) || zero != 0)
        return false;
    *colorLoc = 0u;
    for (uint32_t i = 0; i < tesTU->decl_count; ++i) {
        const MGLDecl *d = tesTU->decls[i];
        if (!d || !d->name || std::strcmp(d->name, tc->u.assign.lhs->u.var_ref.name) != 0)
            continue;
        if (d->layout_location >= 0) *colorLoc = static_cast<uint32_t>(d->layout_location);
    }
    return true;
}

bool tessRgb(const MGLExpr *e, const char *varName) {
    return e && e->kind == MGL_EXPR_MEMBER && e->u.member.field &&
           std::strcmp(e->u.member.field, "rgb") == 0 &&
           tessIsVar(e->u.member.object, varName);
}

/* TES-only level 1. The color is texture(binding 0, vec2(0.5)).rgb times the
 * binding-1 vec4 uniform and the binding-2 vec4 buffer. Both buffers are
 * read again on the next draw. */
bool tessLevel1Resources(const MGLTranslationUnit *vsTU,
                         const MGLTranslationUnit *tesTU,
                         uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    int cw = 0;
    if (!tessLevel1Layout(tesTU, &cw))
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 2u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *s0 = vsBody->u.compound.stmts[0];
    if (!s0 || s0->kind != MGL_STMT_EXPR || !s0->u.expr.expr) return false;
    const MGLExpr *as0 = s0->u.expr.expr;
    if (as0->kind != MGL_EXPR_ASSIGN || !tessIsVar(as0->u.assign.lhs, "gl_Position") ||
        !as0->u.assign.rhs || as0->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = as0->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1))
        return false;
    const char *attr = ctor->u.call.args[0]->u.var_ref.name;
    if (!tessVec2In(vsTU, attr)) return false;
    const MGLStmt *s1 = vsBody->u.compound.stmts[1];
    if (!s1 || s1->kind != MGL_STMT_EXPR || !s1->u.expr.expr) return false;
    const MGLExpr *as1 = s1->u.expr.expr;
    if (as1->kind != MGL_EXPR_ASSIGN || !as1->u.assign.lhs ||
        as1->u.assign.lhs->kind != MGL_EXPR_VAR_REF ||
        !as1->u.assign.lhs->u.var_ref.name || !tessIsVar(as1->u.assign.rhs, attr))
        return false;
    const char *uv = as1->u.assign.lhs->u.var_ref.name;
    const MGLDecl *ubo = nullptr;
    const MGLDecl *ssbo = nullptr;
    const char *sampler = nullptr;
    const char *colorName = nullptr;
    int sawUv = 0;
    for (uint32_t i = 0; i < tesTU->decl_count; ++i) {
        const MGLDecl *d = tesTU->decls[i];
        if (!d) continue;
        if (d->is_block && (d->qualifiers & MGL_AST_Q_UNIFORM) != 0u &&
            (d->qualifiers & MGL_AST_Q_BUFFER) == 0u) {
            if (ubo || d->name || d->layout_binding != 1 || d->struct_member_count != 1u ||
                !d->struct_members || !d->struct_members[0] ||
                !d->struct_members[0]->name || !d->struct_members[0]->type ||
                d->struct_members[0]->type->base != MGL_AST_TYPE_FLOAT ||
                d->struct_members[0]->type->vec_size != 4 ||
                d->struct_members[0]->array_count != 0u)
                return false;
            ubo = d;
            continue;
        }
        if (d->is_block && (d->qualifiers & MGL_AST_Q_BUFFER) != 0u) {
            if (ssbo || !d->name || std::strcmp(d->name, "dataBuffer") != 0 ||
                d->layout_binding != 2 || d->struct_member_count != 1u ||
                !d->struct_members || !d->struct_members[0] ||
                !d->struct_members[0]->name ||
                std::strcmp(d->struct_members[0]->name, "factor") != 0 ||
                !d->struct_members[0]->type ||
                d->struct_members[0]->type->base != MGL_AST_TYPE_FLOAT ||
                d->struct_members[0]->type->vec_size != 4)
                return false;
            ssbo = d;
            continue;
        }
        if (d->name && d->type && (d->qualifiers & MGL_AST_Q_UNIFORM) != 0u &&
            d->type->base == MGL_AST_TYPE_SAMPLER && d->type->name &&
            std::strcmp(d->type->name, "sampler2D") == 0) {
            if (sampler || d->layout_binding != 0) return false;
            sampler = d->name;
            continue;
        }
        if (d->name && std::strcmp(d->name, uv) == 0) {
            if ((d->qualifiers & MGL_AST_Q_IN) == 0u || d->array_count != 1u ||
                !d->array_dims || d->array_dims[0] != 0u || !d->type ||
                d->type->base != MGL_AST_TYPE_FLOAT || d->type->vec_size != 2)
                return false;
            sawUv = 1;
            continue;
        }
        if (d->name && d->type && (d->qualifiers & MGL_AST_Q_OUT) != 0u &&
            d->type->base == MGL_AST_TYPE_FLOAT && d->type->vec_size == 3) {
            if (colorName || d->layout_location != 0) return false;
            colorName = d->name;
        }
    }
    if (!ubo || !ssbo || !sampler || !sawUv || !colorName) return false;
    const char *tint = ubo->struct_members[0]->name;
    const MGLStmt *t0 = tesBody->u.compound.stmts[0];
    if (!t0 || t0->kind != MGL_STMT_EXPR || !t0->u.expr.expr) return false;
    const MGLExpr *tp = t0->u.expr.expr;
    if (tp->kind != MGL_EXPR_ASSIGN || !tessIsVar(tp->u.assign.lhs, "gl_Position") ||
        !tessBarycentric(tp->u.assign.rhs))
        return false;
    const MGLStmt *t1 = tesBody->u.compound.stmts[1];
    if (!t1 || t1->kind != MGL_STMT_DECL || !t1->u.decl.decl || !t1->u.decl.decl->name ||
        std::strcmp(t1->u.decl.decl->name, "f") != 0 || !t1->u.decl.decl->init ||
        t1->u.decl.decl->init->kind != MGL_EXPR_MEMBER ||
        !t1->u.decl.decl->init->u.member.field ||
        std::strcmp(t1->u.decl.decl->init->u.member.field, "factor") != 0 ||
        !tessIsVar(t1->u.decl.decl->init->u.member.object, "dataBuffer"))
        return false;
    const MGLStmt *t2 = tesBody->u.compound.stmts[2];
    if (!t2 || t2->kind != MGL_STMT_EXPR || !t2->u.expr.expr) return false;
    const MGLExpr *col = t2->u.expr.expr;
    if (col->kind != MGL_EXPR_ASSIGN || !tessIsVar(col->u.assign.lhs, colorName) ||
        !col->u.assign.rhs || col->u.assign.rhs->kind != MGL_EXPR_BINARY ||
        col->u.assign.rhs->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *left = col->u.assign.rhs->u.binary.lhs;
    const MGLExpr *right = col->u.assign.rhs->u.binary.rhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_MUL ||
        !tessRgb(right, "f") || !tessRgb(left->u.binary.rhs, tint))
        return false;
    const MGLExpr *sw = left->u.binary.lhs;
    if (!sw || sw->kind != MGL_EXPR_MEMBER || !sw->u.member.field ||
        std::strcmp(sw->u.member.field, "rgb") != 0 || !sw->u.member.object ||
        sw->u.member.object->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *call = sw->u.member.object;
    float ax = 0.f, ay = 0.f;
    if (!call->u.call.name || std::strcmp(call->u.call.name, "texture") != 0 ||
        call->u.call.arg_count != 2u || !tessIsVar(call->u.call.args[0], sampler) ||
        !call->u.call.args[1] || call->u.call.args[1]->kind != MGL_EXPR_CALL ||
        !call->u.call.args[1]->u.call.name ||
        std::strcmp(call->u.call.args[1]->u.call.name, "vec2") != 0 ||
        call->u.call.args[1]->u.call.arg_count != 2u ||
        !tessLitFloat(call->u.call.args[1]->u.call.args[0], &ax) ||
        !tessLitFloat(call->u.call.args[1]->u.call.args[1], &ay) ||
        ax != 0.5f || ay != 0.5f)
        return false;
    *colorLoc = 0u;
    *shift = TessShift{};
    shift->resources = 1;
    shift->cw = cw;
    return true;
}

/* Levels written directly, not inside gl_InvocationID == 0. Still all 1. */
bool tessLevel1Bare(const MGLTranslationUnit *vsTU,
                    const MGLTranslationUnit *tcsTU,
                    const MGLTranslationUnit *tesTU,
                    uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    if (tcsTU->layout_vertices != 3) return false;
    int cw = 0;
    if (!tessLevel1Layout(tesTU, &cw)) return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tcsBody = meshMainBody(tcsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tcsBody || tcsBody->kind != MGL_STMT_COMPOUND || tcsBody->u.compound.count != 5u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 1u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *copy = tcsBody->u.compound.stmts[0];
    if (!copy || copy->kind != MGL_STMT_EXPR || !copy->u.expr.expr) return false;
    const MGLExpr *cp = copy->u.expr.expr;
    if (cp->kind != MGL_EXPR_ASSIGN || !cp->u.assign.lhs || !cp->u.assign.rhs ||
        cp->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.lhs->u.member.field ||
        std::strcmp(cp->u.assign.lhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.lhs->u.member.object, "gl_out") ||
        cp->u.assign.rhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.rhs->u.member.field ||
        std::strcmp(cp->u.assign.rhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.rhs->u.member.object, "gl_in"))
        return false;
    int mask = 0;
    for (uint32_t i = 1; i < 5u; ++i) {
        const MGLStmt *st = tcsBody->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *as = st->u.expr.expr;
        if (as->kind != MGL_EXPR_ASSIGN || !tessLit(as->u.assign.rhs, 1) ||
            !as->u.assign.lhs || as->u.assign.lhs->kind != MGL_EXPR_INDEX)
            return false;
        int slot = -1;
        if (!rtConstInt(as->u.assign.lhs->u.index.index, &slot)) return false;
        const char *arr = (as->u.assign.lhs->u.index.object &&
                           as->u.assign.lhs->u.index.object->kind == MGL_EXPR_VAR_REF)
                              ? as->u.assign.lhs->u.index.object->u.var_ref.name
                              : nullptr;
        if (!arr) return false;
        if (std::strcmp(arr, "gl_TessLevelOuter") == 0 && slot >= 0 && slot <= 2)
            mask |= 1 << slot;
        else if (std::strcmp(arr, "gl_TessLevelInner") == 0 && slot == 0)
            mask |= 8;
        else
            return false;
    }
    if (mask != 15) return false;
    const MGLStmt *tesPos = tesBody->u.compound.stmts[0];
    if (!tesPos || tesPos->kind != MGL_STMT_EXPR || !tesPos->u.expr.expr) return false;
    const MGLExpr *tp = tesPos->u.expr.expr;
    if (tp->kind != MGL_EXPR_ASSIGN || !tessIsVar(tp->u.assign.lhs, "gl_Position") ||
        !tessBarycentric(tp->u.assign.rhs))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->cw = cw;
    return true;
}

bool tessPosXY(const MGLExpr *e, int slot) {
    return e && e->kind == MGL_EXPR_MEMBER && e->u.member.field &&
           std::strcmp(e->u.member.field, "xy") == 0 &&
           tessGlInPos(e->u.member.object, slot);
}

/* GL 4.6 §11.2.2.3: outer[0] lines, outer[1] segments. Equal spacing.
 * Line j has gl_TessCoord.y = j / lines, j starting at 0. */
bool tessIsolines42(const MGLTranslationUnit *vsTU,
                    const MGLTranslationUnit *tcsTU,
                    const MGLTranslationUnit *tesTU,
                    uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    if (tcsTU->layout_vertices != 3 || tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_ISOLINES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tcsBody = meshMainBody(tcsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tcsBody || tcsBody->kind != MGL_STMT_COMPOUND || tcsBody->u.compound.count != 2u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 5u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *copy = tcsBody->u.compound.stmts[0];
    const MGLStmt *gate = tcsBody->u.compound.stmts[1];
    if (!copy || copy->kind != MGL_STMT_EXPR || !copy->u.expr.expr ||
        !gate || gate->kind != MGL_STMT_IF || gate->u.ifs.else_ || !gate->u.ifs.then)
        return false;
    const MGLExpr *cp = copy->u.expr.expr;
    if (cp->kind != MGL_EXPR_ASSIGN || !cp->u.assign.lhs || !cp->u.assign.rhs ||
        cp->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.lhs->u.member.field ||
        std::strcmp(cp->u.assign.lhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.lhs->u.member.object, "gl_out") ||
        cp->u.assign.rhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.rhs->u.member.field ||
        std::strcmp(cp->u.assign.rhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.rhs->u.member.object, "gl_in"))
        return false;
    const MGLExpr *cond = gate->u.ifs.cond;
    if (!cond || cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(cond->u.binary.lhs, "gl_InvocationID") || !tessLit(cond->u.binary.rhs, 0))
        return false;
    const MGLStmt *then = gate->u.ifs.then;
    if (then->kind != MGL_STMT_COMPOUND || then->u.compound.count != 2u) return false;
    int saw4 = 0, saw2 = 0;
    for (uint32_t i = 0; i < 2u; ++i) {
        const MGLStmt *st = then->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *as = st->u.expr.expr;
        if (as->kind != MGL_EXPR_ASSIGN || !as->u.assign.lhs ||
            as->u.assign.lhs->kind != MGL_EXPR_INDEX)
            return false;
        int slot = -1;
        if (!rtConstInt(as->u.assign.lhs->u.index.index, &slot)) return false;
        const char *arr = (as->u.assign.lhs->u.index.object &&
                           as->u.assign.lhs->u.index.object->kind == MGL_EXPR_VAR_REF)
                              ? as->u.assign.lhs->u.index.object->u.var_ref.name
                              : nullptr;
        if (!arr || std::strcmp(arr, "gl_TessLevelOuter") != 0) return false;
        if (slot == 0 && tessLit(as->u.assign.rhs, 4)) saw4 = 1;
        else if (slot == 1 && tessLit(as->u.assign.rhs, 2)) saw2 = 1;
        else return false;
    }
    if (!saw4 || !saw2) return false;
    const char *names[3] = {"a", "b", "p"};
    for (uint32_t i = 0; i < 3u; ++i) {
        const MGLStmt *st = tesBody->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_DECL || !st->u.decl.decl || !st->u.decl.decl->name ||
            std::strcmp(st->u.decl.decl->name, names[i]) != 0 || !st->u.decl.decl->type ||
            st->u.decl.decl->type->base != MGL_AST_TYPE_FLOAT ||
            st->u.decl.decl->type->vec_size != 2)
            return false;
    }
    if (!tessPosXY(tesBody->u.compound.stmts[0]->u.decl.decl->init, 0) ||
        !tessPosXY(tesBody->u.compound.stmts[1]->u.decl.decl->init, 1))
        return false;
    const MGLExpr *mix = tesBody->u.compound.stmts[2]->u.decl.decl->init;
    if (!mix || mix->kind != MGL_EXPR_CALL || !mix->u.call.name ||
        std::strcmp(mix->u.call.name, "mix") != 0 || mix->u.call.arg_count != 3u ||
        !tessIsVar(mix->u.call.args[0], "a") || !tessIsVar(mix->u.call.args[1], "b") ||
        !tessSwizzle(mix->u.call.args[2], "x"))
        return false;
    const MGLStmt *inc = tesBody->u.compound.stmts[3];
    if (!inc || inc->kind != MGL_STMT_EXPR || !inc->u.expr.expr) return false;
    const MGLExpr *add = inc->u.expr.expr;
    if (add->kind != MGL_EXPR_ASSIGN || add->u.assign.op != MGL_OP_ADD_ASSIGN ||
        !add->u.assign.lhs || add->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !add->u.assign.lhs->u.member.field ||
        std::strcmp(add->u.assign.lhs->u.member.field, "y") != 0 ||
        !tessIsVar(add->u.assign.lhs->u.member.object, "p") ||
        !add->u.assign.rhs || add->u.assign.rhs->kind != MGL_EXPR_BINARY ||
        add->u.assign.rhs->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *tc = add->u.assign.rhs->u.binary.lhs;
    const MGLExpr *lit = add->u.assign.rhs->u.binary.rhs;
    if (!tessSwizzle(tc, "y")) {
        tc = add->u.assign.rhs->u.binary.rhs;
        lit = add->u.assign.rhs->u.binary.lhs;
    }
    float yScale = 0.f;
    if (!tessSwizzle(tc, "y") || !tessLitFloat(lit, &yScale)) return false;
    const MGLStmt *out = tesBody->u.compound.stmts[4];
    if (!out || out->kind != MGL_STMT_EXPR || !out->u.expr.expr) return false;
    const MGLExpr *op = out->u.expr.expr;
    if (op->kind != MGL_EXPR_ASSIGN || !tessIsVar(op->u.assign.lhs, "gl_Position") ||
        !op->u.assign.rhs || op->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = op->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->isolines = 1;
    shift->yPrim = yScale;
    return true;
}

/* TES-only. The draw sets the default outer levels to 4 and 2. The VS adds
 * gl_InstanceID to x. */
bool tessInstVec2(const MGLExpr *e, const char **attr, float *scale);
bool tessIsolines42Eval(const MGLTranslationUnit *vsTU,
                        const MGLTranslationUnit *tesTU,
                        uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    if (tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_ISOLINES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    const char *attr = nullptr;
    float scale = 0.f;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u ||
        !tessInstVec2(ctor->u.call.args[0], &attr, &scale) ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, attr))
        return false;
    const MGLStmt *decl = tesBody->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "p") != 0 ||
        !decl->u.decl.decl->init)
        return false;
    const MGLExpr *mix = decl->u.decl.decl->init;
    if (mix->kind != MGL_EXPR_CALL || !mix->u.call.name ||
        std::strcmp(mix->u.call.name, "mix") != 0 || mix->u.call.arg_count != 3u ||
        !tessPosXY(mix->u.call.args[0], 0) || !tessPosXY(mix->u.call.args[1], 1) ||
        !tessSwizzle(mix->u.call.args[2], "x"))
        return false;
    const MGLStmt *inc = tesBody->u.compound.stmts[1];
    if (!inc || inc->kind != MGL_STMT_EXPR || !inc->u.expr.expr) return false;
    const MGLExpr *add = inc->u.expr.expr;
    if (add->kind != MGL_EXPR_ASSIGN || add->u.assign.op != MGL_OP_ADD_ASSIGN ||
        !add->u.assign.lhs || add->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !add->u.assign.lhs->u.member.field ||
        std::strcmp(add->u.assign.lhs->u.member.field, "y") != 0 ||
        !tessIsVar(add->u.assign.lhs->u.member.object, "p") ||
        !add->u.assign.rhs || add->u.assign.rhs->kind != MGL_EXPR_BINARY ||
        add->u.assign.rhs->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *tc = add->u.assign.rhs->u.binary.lhs;
    const MGLExpr *lit = add->u.assign.rhs->u.binary.rhs;
    if (!tessSwizzle(tc, "y")) {
        tc = add->u.assign.rhs->u.binary.rhs;
        lit = add->u.assign.rhs->u.binary.lhs;
    }
    float yScale = 0.f;
    if (!tessSwizzle(tc, "y") || !tessLitFloat(lit, &yScale)) return false;
    const MGLStmt *out = tesBody->u.compound.stmts[2];
    if (!out || out->kind != MGL_STMT_EXPR || !out->u.expr.expr) return false;
    const MGLExpr *op = out->u.expr.expr;
    if (op->kind != MGL_EXPR_ASSIGN || !tessIsVar(op->u.assign.lhs, "gl_Position") ||
        !op->u.assign.rhs || op->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = op->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->isolines = 1;
    shift->yPrim = yScale;
    shift->xInst = scale;
    return true;
}

/* TES-only, no instance offset. The draw sets the default outer levels to
 * 4 and 2. GL_RASTERIZER_DISCARD still counts the lines and emits none. */
bool tessIsolines42Plain(const MGLTranslationUnit *vsTU,
                         const MGLTranslationUnit *tesTU,
                         uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    if (tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_ISOLINES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *decl = tesBody->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "p") != 0 ||
        !decl->u.decl.decl->init)
        return false;
    const MGLExpr *mix = decl->u.decl.decl->init;
    if (mix->kind != MGL_EXPR_CALL || !mix->u.call.name ||
        std::strcmp(mix->u.call.name, "mix") != 0 || mix->u.call.arg_count != 3u ||
        !tessPosXY(mix->u.call.args[0], 0) || !tessPosXY(mix->u.call.args[1], 1) ||
        !tessSwizzle(mix->u.call.args[2], "x"))
        return false;
    const MGLStmt *inc = tesBody->u.compound.stmts[1];
    if (!inc || inc->kind != MGL_STMT_EXPR || !inc->u.expr.expr) return false;
    const MGLExpr *add = inc->u.expr.expr;
    if (add->kind != MGL_EXPR_ASSIGN || add->u.assign.op != MGL_OP_ADD_ASSIGN ||
        !add->u.assign.lhs || add->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !add->u.assign.lhs->u.member.field ||
        std::strcmp(add->u.assign.lhs->u.member.field, "y") != 0 ||
        !tessIsVar(add->u.assign.lhs->u.member.object, "p") ||
        !add->u.assign.rhs || add->u.assign.rhs->kind != MGL_EXPR_BINARY ||
        add->u.assign.rhs->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *tc = add->u.assign.rhs->u.binary.lhs;
    const MGLExpr *lit = add->u.assign.rhs->u.binary.rhs;
    if (!tessSwizzle(tc, "y")) {
        tc = add->u.assign.rhs->u.binary.rhs;
        lit = add->u.assign.rhs->u.binary.lhs;
    }
    float yScale = 0.f;
    if (!tessSwizzle(tc, "y") || !tessLitFloat(lit, &yScale)) return false;
    const MGLStmt *out = tesBody->u.compound.stmts[2];
    if (!out || out->kind != MGL_STMT_EXPR || !out->u.expr.expr) return false;
    const MGLExpr *op = out->u.expr.expr;
    if (op->kind != MGL_EXPR_ASSIGN || !tessIsVar(op->u.assign.lhs, "gl_Position") ||
        !op->u.assign.rhs || op->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = op->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->isolines = 1;
    shift->yPrim = yScale;
    return true;
}

bool tessBaryXYTerm(const MGLExpr *e, int slot, const char *field) {
    if (!e || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_MUL) return false;
    return (tessPosXY(e->u.binary.lhs, slot) && tessSwizzle(e->u.binary.rhs, field)) ||
           (tessPosXY(e->u.binary.rhs, slot) && tessSwizzle(e->u.binary.lhs, field));
}

/* Outer levels stay at the default 1. Inner 2 with point mode emits the three
 * corners and the barycentric center. */
bool tessTriPointCenter(const MGLTranslationUnit *vsTU,
                        const MGLTranslationUnit *tcsTU,
                        const MGLTranslationUnit *tesTU,
                        uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    if (tcsTU->layout_vertices != 3 || !tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_TRIANGLES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tcsBody = meshMainBody(tcsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tcsBody || tcsBody->kind != MGL_STMT_COMPOUND || tcsBody->u.compound.count != 2u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *copy = tcsBody->u.compound.stmts[0];
    const MGLStmt *gate = tcsBody->u.compound.stmts[1];
    if (!copy || copy->kind != MGL_STMT_EXPR || !copy->u.expr.expr ||
        !gate || gate->kind != MGL_STMT_IF || gate->u.ifs.else_ || !gate->u.ifs.then)
        return false;
    const MGLExpr *cp = copy->u.expr.expr;
    if (cp->kind != MGL_EXPR_ASSIGN || !cp->u.assign.lhs || !cp->u.assign.rhs ||
        cp->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.lhs->u.member.field ||
        std::strcmp(cp->u.assign.lhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.lhs->u.member.object, "gl_out") ||
        cp->u.assign.rhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.rhs->u.member.field ||
        std::strcmp(cp->u.assign.rhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.rhs->u.member.object, "gl_in"))
        return false;
    const MGLExpr *cond = gate->u.ifs.cond;
    if (!cond || cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(cond->u.binary.lhs, "gl_InvocationID") || !tessLit(cond->u.binary.rhs, 0))
        return false;
    const MGLStmt *then = gate->u.ifs.then;
    if (then->kind != MGL_STMT_COMPOUND || then->u.compound.count != 1u) return false;
    const MGLStmt *lv = then->u.compound.stmts[0];
    if (!lv || lv->kind != MGL_STMT_EXPR || !lv->u.expr.expr) return false;
    const MGLExpr *as = lv->u.expr.expr;
    if (as->kind != MGL_EXPR_ASSIGN || !tessLit(as->u.assign.rhs, 2) ||
        !as->u.assign.lhs || as->u.assign.lhs->kind != MGL_EXPR_INDEX)
        return false;
    int slot = -1;
    if (!rtConstInt(as->u.assign.lhs->u.index.index, &slot) || slot != 0) return false;
    const char *arr = (as->u.assign.lhs->u.index.object &&
                       as->u.assign.lhs->u.index.object->kind == MGL_EXPR_VAR_REF)
                          ? as->u.assign.lhs->u.index.object->u.var_ref.name
                          : nullptr;
    if (!arr || std::strcmp(arr, "gl_TessLevelInner") != 0) return false;
    const MGLStmt *decl = tesBody->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *bary = decl->u.decl.decl->init;
    if (!bary || bary->kind != MGL_EXPR_BINARY || bary->u.binary.op != MGL_OP_ADD) return false;
    const MGLExpr *left = bary->u.binary.lhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_ADD) return false;
    if (!tessBaryXYTerm(left->u.binary.lhs, 0, "x") ||
        !tessBaryXYTerm(left->u.binary.rhs, 1, "y") ||
        !tessBaryXYTerm(bary->u.binary.rhs, 2, "z"))
        return false;
    const MGLStmt *pos = tesBody->u.compound.stmts[1];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !pa->u.assign.rhs || pa->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = pa->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    const MGLStmt *psz = tesBody->u.compound.stmts[2];
    if (!psz || psz->kind != MGL_STMT_EXPR || !psz->u.expr.expr) return false;
    const MGLExpr *ps = psz->u.expr.expr;
    float size = 0.f;
    if (ps->kind != MGL_EXPR_ASSIGN || !tessIsVar(ps->u.assign.lhs, "gl_PointSize") ||
        !tessLitFloat(ps->u.assign.rhs, &size) || size != 8.f)
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->points = 1;
    return true;
}

/* position + vec2(float(gl_InstanceID) * k, 0). */
bool tessInstVec2(const MGLExpr *e, const char **attr, float *scale) {
    if (!e || !attr || !scale || e->kind != MGL_EXPR_BINARY ||
        e->u.binary.op != MGL_OP_ADD)
        return false;
    const MGLExpr *var = e->u.binary.lhs;
    const MGLExpr *v2 = e->u.binary.rhs;
    if (!var || var->kind != MGL_EXPR_VAR_REF) {
        var = e->u.binary.rhs;
        v2 = e->u.binary.lhs;
    }
    if (!var || var->kind != MGL_EXPR_VAR_REF || !var->u.var_ref.name) return false;
    if (!v2 || v2->kind != MGL_EXPR_CALL || !v2->u.call.name ||
        std::strcmp(v2->u.call.name, "vec2") != 0 || v2->u.call.arg_count != 2u)
        return false;
    float k = 0.f;
    if (!tessYOffset(v2->u.call.args[0], "gl_InstanceID", &k) ||
        !tessLit(v2->u.call.args[1], 0))
        return false;
    *attr = var->u.var_ref.name;
    *scale = k;
    return true;
}

/* TES-only. The draw sets the default inner level to 2, so the domain is the
 * three corners plus the barycentric center. The VS shifts x by gl_InstanceID. */
bool tessTriPointEval(const MGLTranslationUnit *vsTU,
                      const MGLTranslationUnit *tesTU,
                      uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    if (!tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_TRIANGLES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    const char *attr = nullptr;
    float scale = 0.f;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u ||
        !tessInstVec2(ctor->u.call.args[0], &attr, &scale) ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, attr))
        return false;
    const MGLStmt *decl = tesBody->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *bary = decl->u.decl.decl->init;
    if (!bary || bary->kind != MGL_EXPR_BINARY || bary->u.binary.op != MGL_OP_ADD) return false;
    const MGLExpr *left = bary->u.binary.lhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_ADD) return false;
    if (!tessBaryXYTerm(left->u.binary.lhs, 0, "x") ||
        !tessBaryXYTerm(left->u.binary.rhs, 1, "y") ||
        !tessBaryXYTerm(bary->u.binary.rhs, 2, "z"))
        return false;
    const MGLStmt *pos = tesBody->u.compound.stmts[1];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !pa->u.assign.rhs || pa->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = pa->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    const MGLStmt *psz = tesBody->u.compound.stmts[2];
    if (!psz || psz->kind != MGL_STMT_EXPR || !psz->u.expr.expr) return false;
    const MGLExpr *ps = psz->u.expr.expr;
    float size = 0.f;
    if (ps->kind != MGL_EXPR_ASSIGN || !tessIsVar(ps->u.assign.lhs, "gl_PointSize") ||
        !tessLitFloat(ps->u.assign.rhs, &size) || size != 8.f)
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->points = 1;
    shift->xInst = scale;
    return true;
}

/* Outer levels stay at the default 1. Inner {3, 3} with point mode emits the
 * four corners and the 2×2 grid at 1/3 and 2/3. */
bool tessQuadPoint13(const MGLTranslationUnit *vsTU,
                     const MGLTranslationUnit *tcsTU,
                     const MGLTranslationUnit *tesTU,
                     uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    if (tcsTU->layout_vertices != 4 || !tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_QUADS ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tcsBody = meshMainBody(tcsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tcsBody || tcsBody->kind != MGL_STMT_COMPOUND || tcsBody->u.compound.count != 2u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 7u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *copy = tcsBody->u.compound.stmts[0];
    const MGLStmt *gate = tcsBody->u.compound.stmts[1];
    if (!copy || copy->kind != MGL_STMT_EXPR || !copy->u.expr.expr ||
        !gate || gate->kind != MGL_STMT_IF || gate->u.ifs.else_ || !gate->u.ifs.then)
        return false;
    const MGLExpr *cp = copy->u.expr.expr;
    if (cp->kind != MGL_EXPR_ASSIGN || !cp->u.assign.lhs || !cp->u.assign.rhs ||
        cp->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.lhs->u.member.field ||
        std::strcmp(cp->u.assign.lhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.lhs->u.member.object, "gl_out") ||
        cp->u.assign.rhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.rhs->u.member.field ||
        std::strcmp(cp->u.assign.rhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.rhs->u.member.object, "gl_in"))
        return false;
    const MGLExpr *cond = gate->u.ifs.cond;
    if (!cond || cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(cond->u.binary.lhs, "gl_InvocationID") || !tessLit(cond->u.binary.rhs, 0))
        return false;
    const MGLStmt *then = gate->u.ifs.then;
    if (then->kind != MGL_STMT_COMPOUND || then->u.compound.count != 2u) return false;
    int saw0 = 0, saw1 = 0;
    for (uint32_t i = 0; i < 2u; ++i) {
        const MGLStmt *st = then->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *as = st->u.expr.expr;
        if (as->kind != MGL_EXPR_ASSIGN || !tessLit(as->u.assign.rhs, 3) ||
            !as->u.assign.lhs || as->u.assign.lhs->kind != MGL_EXPR_INDEX)
            return false;
        int slot = -1;
        if (!rtConstInt(as->u.assign.lhs->u.index.index, &slot)) return false;
        const char *arr = (as->u.assign.lhs->u.index.object &&
                           as->u.assign.lhs->u.index.object->kind == MGL_EXPR_VAR_REF)
                              ? as->u.assign.lhs->u.index.object->u.var_ref.name
                              : nullptr;
        if (!arr || std::strcmp(arr, "gl_TessLevelInner") != 0) return false;
        if (slot == 0) saw0 = 1;
        else if (slot == 1) saw1 = 1;
        else return false;
    }
    if (!saw0 || !saw1) return false;
    const char *names[4] = {"p00", "p10", "p01", "p11"};
    for (uint32_t i = 0; i < 4u; ++i) {
        const MGLStmt *st = tesBody->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_DECL || !st->u.decl.decl ||
            !st->u.decl.decl->name || std::strcmp(st->u.decl.decl->name, names[i]) != 0 ||
            !tessPosXY(st->u.decl.decl->init, (int)i))
            return false;
    }
    const MGLStmt *pdecl = tesBody->u.compound.stmts[4];
    if (!pdecl || pdecl->kind != MGL_STMT_DECL || !pdecl->u.decl.decl ||
        !pdecl->u.decl.decl->name || std::strcmp(pdecl->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *mix = pdecl->u.decl.decl->init;
    if (!mix || mix->kind != MGL_EXPR_CALL || !mix->u.call.name ||
        std::strcmp(mix->u.call.name, "mix") != 0 || mix->u.call.arg_count != 3u ||
        !tessSwizzle(mix->u.call.args[2], "y"))
        return false;
    for (int side = 0; side < 2; ++side) {
        const MGLExpr *inner = mix->u.call.args[side];
        const char *a = side == 0 ? "p00" : "p01";
        const char *c = side == 0 ? "p10" : "p11";
        if (!inner || inner->kind != MGL_EXPR_CALL || !inner->u.call.name ||
            std::strcmp(inner->u.call.name, "mix") != 0 || inner->u.call.arg_count != 3u ||
            !tessIsVar(inner->u.call.args[0], a) || !tessIsVar(inner->u.call.args[1], c) ||
            !tessSwizzle(inner->u.call.args[2], "x"))
            return false;
    }
    const MGLStmt *pos = tesBody->u.compound.stmts[5];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !pa->u.assign.rhs || pa->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = pa->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    const MGLStmt *psz = tesBody->u.compound.stmts[6];
    if (!psz || psz->kind != MGL_STMT_EXPR || !psz->u.expr.expr) return false;
    const MGLExpr *ps = psz->u.expr.expr;
    float size = 0.f;
    if (ps->kind != MGL_EXPR_ASSIGN || !tessIsVar(ps->u.assign.lhs, "gl_PointSize") ||
        !tessLitFloat(ps->u.assign.rhs, &size) || size != 8.f)
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->quads = 1;
    return true;
}

bool tessQuadMixSide(const MGLExpr *e, int a, int c) {
    return e && e->kind == MGL_EXPR_CALL && e->u.call.name &&
           std::strcmp(e->u.call.name, "mix") == 0 && e->u.call.arg_count == 3u &&
           tessPosXY(e->u.call.args[0], a) && tessPosXY(e->u.call.args[1], c) &&
           tessSwizzle(e->u.call.args[2], "x");
}

/* TES-only. The draw sets outer 1 and inner {3, 3}. The VS adds
 * gl_InstanceID to x. A plain VS with the same TES stays off this path,
 * because that program is drawn at more than one inner level. */
bool tessQuadPointEval(const MGLTranslationUnit *vsTU,
                       const MGLTranslationUnit *tesTU,
                       uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    if (!tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_QUADS ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    const char *attr = nullptr;
    float scale = 0.f;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u ||
        !tessInstVec2(ctor->u.call.args[0], &attr, &scale) ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, attr))
        return false;
    const MGLStmt *decl = tesBody->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *mix = decl->u.decl.decl->init;
    if (!mix || mix->kind != MGL_EXPR_CALL || !mix->u.call.name ||
        std::strcmp(mix->u.call.name, "mix") != 0 || mix->u.call.arg_count != 3u ||
        !tessQuadMixSide(mix->u.call.args[0], 0, 1) ||
        !tessQuadMixSide(mix->u.call.args[1], 2, 3) ||
        !tessSwizzle(mix->u.call.args[2], "y"))
        return false;
    const MGLStmt *pos = tesBody->u.compound.stmts[1];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !pa->u.assign.rhs || pa->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = pa->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    const MGLStmt *psz = tesBody->u.compound.stmts[2];
    if (!psz || psz->kind != MGL_STMT_EXPR || !psz->u.expr.expr) return false;
    const MGLExpr *ps = psz->u.expr.expr;
    float size = 0.f;
    if (ps->kind != MGL_EXPR_ASSIGN || !tessIsVar(ps->u.assign.lhs, "gl_PointSize") ||
        !tessLitFloat(ps->u.assign.rhs, &size) || size != 8.f)
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->quads = 1;
    shift->xInst = scale;
    return true;
}

/* Same quad point-mode TES, but the VS does not add gl_InstanceID. The draw
 * changes the inner level, so the mesh reads that level instead of baking
 * the eight points of inner 3. */
bool tessQuadPointLevels(const MGLTranslationUnit *vsTU,
                         const MGLTranslationUnit *tesTU,
                         uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    if (!tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_QUADS ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *decl = tesBody->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *mix = decl->u.decl.decl->init;
    if (!mix || mix->kind != MGL_EXPR_CALL || !mix->u.call.name ||
        std::strcmp(mix->u.call.name, "mix") != 0 || mix->u.call.arg_count != 3u ||
        !tessQuadMixSide(mix->u.call.args[0], 0, 1) ||
        !tessQuadMixSide(mix->u.call.args[1], 2, 3) ||
        !tessSwizzle(mix->u.call.args[2], "y"))
        return false;
    const MGLStmt *pos = tesBody->u.compound.stmts[1];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !pa->u.assign.rhs || pa->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = pa->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    const MGLStmt *psz = tesBody->u.compound.stmts[2];
    if (!psz || psz->kind != MGL_STMT_EXPR || !psz->u.expr.expr) return false;
    const MGLExpr *ps = psz->u.expr.expr;
    float size = 0.f;
    if (ps->kind != MGL_EXPR_ASSIGN || !tessIsVar(ps->u.assign.lhs, "gl_PointSize") ||
        !tessLitFloat(ps->u.assign.rhs, &size) || size != 8.f)
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->quadLevels = 1;
    return true;
}

bool tessNamedSwizzle(const MGLExpr *e, const char *var, const char *field) {
    return e && e->kind == MGL_EXPR_MEMBER && tessIsVar(e->u.member.object, var) &&
           e->u.member.field && std::strcmp(e->u.member.field, field) == 0;
}

bool tessFanTerm(const MGLExpr *e, const char *field, int slot) {
    if (!e || e->kind != MGL_EXPR_BINARY || e->u.binary.op != MGL_OP_MUL) return false;
    return (tessNamedSwizzle(e->u.binary.lhs, "t", field) &&
            tessPosXY(e->u.binary.rhs, slot)) ||
           (tessNamedSwizzle(e->u.binary.rhs, "t", field) &&
            tessPosXY(e->u.binary.lhs, slot));
}

/* Outer 2 and inner 2. Spacing omitted in the layout is the GLSL default,
 * equal. The domain is six triangles fanning to the barycentric center.
 * The draw must still be at those levels; a later zero outer stays off mesh. */
bool tessTriFan6(const MGLTranslationUnit *vsTU,
                 const MGLTranslationUnit *tesTU,
                 uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    if (tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_TRIANGLES) return false;
    if (tesTU->layout_spacing != MGL_AST_SPACING_EQUAL &&
        tesTU->layout_spacing != MGL_AST_SPACING_DEFAULT)
        return false;
    int cw = 0;
    if (tesTU->layout_winding == MGL_AST_WINDING_CW) cw = 1;
    else if (tesTU->layout_winding == MGL_AST_WINDING_CCW) cw = 0;
    else return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 3u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *tdecl = tesBody->u.compound.stmts[0];
    if (!tdecl || tdecl->kind != MGL_STMT_DECL || !tdecl->u.decl.decl ||
        !tdecl->u.decl.decl->name || std::strcmp(tdecl->u.decl.decl->name, "t") != 0 ||
        !tessIsVar(tdecl->u.decl.decl->init, "gl_TessCoord"))
        return false;
    const MGLStmt *pdecl = tesBody->u.compound.stmts[1];
    if (!pdecl || pdecl->kind != MGL_STMT_DECL || !pdecl->u.decl.decl ||
        !pdecl->u.decl.decl->name || std::strcmp(pdecl->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *sum = pdecl->u.decl.decl->init;
    if (!sum || sum->kind != MGL_EXPR_BINARY || sum->u.binary.op != MGL_OP_ADD) return false;
    const MGLExpr *left = sum->u.binary.lhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_ADD) return false;
    if (!tessFanTerm(left->u.binary.lhs, "x", 0) ||
        !tessFanTerm(left->u.binary.rhs, "y", 1) ||
        !tessFanTerm(sum->u.binary.rhs, "z", 2))
        return false;
    const MGLStmt *pos = tesBody->u.compound.stmts[2];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !pa->u.assign.rhs || pa->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = pa->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->fan6 = 1;
    shift->cw = cw;
    return true;
}

/* TES-only isolines, outer 4 and 2, plus tf_pos = p. The capture buffer
 * receives one vec2 per emitted vertex. */
bool tessIsolines42Xfb(const MGLTranslationUnit *vsTU,
                       const MGLTranslationUnit *tesTU,
                       uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift) return false;
    if (tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_ISOLINES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 4u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
        ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
        ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !ctor->u.call.args[0]->u.var_ref.name ||
        !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
        !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
        return false;
    const MGLStmt *decl = tesBody->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "p") != 0 ||
        !decl->u.decl.decl->init)
        return false;
    const MGLExpr *mix = decl->u.decl.decl->init;
    if (mix->kind != MGL_EXPR_CALL || !mix->u.call.name ||
        std::strcmp(mix->u.call.name, "mix") != 0 || mix->u.call.arg_count != 3u ||
        !tessPosXY(mix->u.call.args[0], 0) || !tessPosXY(mix->u.call.args[1], 1) ||
        !tessSwizzle(mix->u.call.args[2], "x"))
        return false;
    const MGLStmt *inc = tesBody->u.compound.stmts[1];
    if (!inc || inc->kind != MGL_STMT_EXPR || !inc->u.expr.expr) return false;
    const MGLExpr *add = inc->u.expr.expr;
    if (add->kind != MGL_EXPR_ASSIGN || add->u.assign.op != MGL_OP_ADD_ASSIGN ||
        !add->u.assign.lhs || add->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !add->u.assign.lhs->u.member.field ||
        std::strcmp(add->u.assign.lhs->u.member.field, "y") != 0 ||
        !tessIsVar(add->u.assign.lhs->u.member.object, "p") ||
        !add->u.assign.rhs || add->u.assign.rhs->kind != MGL_EXPR_BINARY ||
        add->u.assign.rhs->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *tc = add->u.assign.rhs->u.binary.lhs;
    const MGLExpr *lit = add->u.assign.rhs->u.binary.rhs;
    if (!tessSwizzle(tc, "y")) {
        tc = add->u.assign.rhs->u.binary.rhs;
        lit = add->u.assign.rhs->u.binary.lhs;
    }
    float yScale = 0.f;
    if (!tessSwizzle(tc, "y") || !tessLitFloat(lit, &yScale)) return false;
    const MGLStmt *out = tesBody->u.compound.stmts[2];
    if (!out || out->kind != MGL_STMT_EXPR || !out->u.expr.expr) return false;
    const MGLExpr *op = out->u.expr.expr;
    if (op->kind != MGL_EXPR_ASSIGN || !tessIsVar(op->u.assign.lhs, "gl_Position") ||
        !op->u.assign.rhs || op->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = op->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !tessIsVar(v4->u.call.args[0], "p") ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    const MGLStmt *tf = tesBody->u.compound.stmts[3];
    if (!tf || tf->kind != MGL_STMT_EXPR || !tf->u.expr.expr) return false;
    const MGLExpr *ta = tf->u.expr.expr;
    if (ta->kind != MGL_EXPR_ASSIGN || !tessIsVar(ta->u.assign.lhs, "tf_pos") ||
        !tessIsVar(ta->u.assign.rhs, "p"))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->isolines = 1;
    shift->yPrim = yScale;
    shift->xfb = 1;
    return true;
}

bool tessPlainVec4(const MGLTranslationUnit *vsTU) {
    const MGLStmt *vsBody = meshMainBody(vsTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 1u)
        return false;
    const MGLStmt *vsPos = vsBody->u.compound.stmts[0];
    if (!vsPos || vsPos->kind != MGL_STMT_EXPR || !vsPos->u.expr.expr) return false;
    const MGLExpr *vsAs = vsPos->u.expr.expr;
    if (vsAs->kind != MGL_EXPR_ASSIGN || !tessIsVar(vsAs->u.assign.lhs, "gl_Position") ||
        !vsAs->u.assign.rhs || vsAs->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *ctor = vsAs->u.assign.rhs;
    return ctor->u.call.name && std::strcmp(ctor->u.call.name, "vec4") == 0 &&
           ctor->u.call.arg_count == 3u && ctor->u.call.args[0] &&
           ctor->u.call.args[0]->kind == MGL_EXPR_VAR_REF &&
           ctor->u.call.args[0]->u.var_ref.name &&
           tessLit(ctor->u.call.args[1], 0) && tessLit(ctor->u.call.args[2], 1) &&
           tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name);
}

bool tessNestedMix(const MGLStmt *st) {
    if (!st || st->kind != MGL_STMT_DECL || !st->u.decl.decl || !st->u.decl.decl->name ||
        std::strcmp(st->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *mix = st->u.decl.decl->init;
    return mix && mix->kind == MGL_EXPR_CALL && mix->u.call.name &&
           std::strcmp(mix->u.call.name, "mix") == 0 && mix->u.call.arg_count == 3u &&
           tessQuadMixSide(mix->u.call.args[0], 0, 1) &&
           tessQuadMixSide(mix->u.call.args[1], 2, 3) &&
           tessSwizzle(mix->u.call.args[2], "y");
}

bool tessPosP(const MGLStmt *st) {
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *pa = st->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !pa->u.assign.rhs || pa->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = pa->u.assign.rhs;
    return v4->u.call.name && std::strcmp(v4->u.call.name, "vec4") == 0 &&
           v4->u.call.arg_count == 3u && tessIsVar(v4->u.call.args[0], "p") &&
           tessLit(v4->u.call.args[1], 0) && tessLit(v4->u.call.args[2], 1);
}

bool tessCull0(const MGLStmt *st, float bias, const char *field) {
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *a = st->u.expr.expr;
    if (a->kind != MGL_EXPR_ASSIGN || !a->u.assign.lhs || !a->u.assign.rhs) return false;
    const MGLExpr *lhs = a->u.assign.lhs;
    if (lhs->kind != MGL_EXPR_INDEX || !tessIsVar(lhs->u.index.object, "gl_CullDistance") ||
        !tessLit(lhs->u.index.index, 0))
        return false;
    const MGLExpr *rhs = a->u.assign.rhs;
    float got = 0.f;
    return rhs->kind == MGL_EXPR_BINARY && rhs->u.binary.op == MGL_OP_SUB &&
           tessLitFloat(rhs->u.binary.lhs, &got) && got == bias &&
           tessSwizzle(rhs->u.binary.rhs, field);
}

/* Inner 3 quad points. u > 0.75 is not emitted; the query still counts 8. */
bool tessQuadCull(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tesTU,
                  uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift || !tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_QUADS ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const MGLStmt *body = meshMainBody(tesTU);
    if (!tessPlainVec4(vsTU) || !body || body->kind != MGL_STMT_COMPOUND ||
        body->u.compound.count != 4u)
        return false;
    const MGLStmt *psz = body->u.compound.stmts[2];
    float size = 0.f;
    if (!psz || psz->kind != MGL_STMT_EXPR || !psz->u.expr.expr) return false;
    const MGLExpr *ps = psz->u.expr.expr;
    if (ps->kind != MGL_EXPR_ASSIGN || !tessIsVar(ps->u.assign.lhs, "gl_PointSize") ||
        !tessLitFloat(ps->u.assign.rhs, &size) || size != 8.f)
        return false;
    if (!tessNestedMix(body->u.compound.stmts[0]) || !tessPosP(body->u.compound.stmts[1]) ||
        !tessCull0(body->u.compound.stmts[3], 0.75f, "x"))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->quadCull = 1;
    return true;
}

/* Patch of 4, isolines outer 4 and 2. The v > 0.5 row is not emitted. */
bool tessIsoCull(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tesTU,
                 uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift || tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_ISOLINES) return false;
    if (tesTU->layout_spacing != MGL_AST_SPACING_EQUAL &&
        tesTU->layout_spacing != MGL_AST_SPACING_DEFAULT)
        return false;
    const MGLStmt *body = meshMainBody(tesTU);
    if (!tessPlainVec4(vsTU) || !body || body->kind != MGL_STMT_COMPOUND ||
        body->u.compound.count != 3u)
        return false;
    if (!tessNestedMix(body->u.compound.stmts[0]) || !tessPosP(body->u.compound.stmts[1]) ||
        !tessCull0(body->u.compound.stmts[2], 0.5f, "y"))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->isoCull = 1;
    return true;
}

bool tessPointSize8(const MGLStmt *st) {
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *ps = st->u.expr.expr;
    float size = 0.f;
    return ps->kind == MGL_EXPR_ASSIGN && tessIsVar(ps->u.assign.lhs, "gl_PointSize") &&
           tessLitFloat(ps->u.assign.rhs, &size) && size == 8.f;
}

/* Outer 1, inner 3. Odd keeps those segment counts. Even rounds outer to 2
 * and inner to 4. The query counts every emitted point. */
bool tessQuadFrac(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tesTU,
                  uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift || !tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_QUADS) return false;
    int kind = 0;
    if (tesTU->layout_spacing == MGL_AST_SPACING_FRACTIONAL_ODD) kind = 1;
    else if (tesTU->layout_spacing == MGL_AST_SPACING_FRACTIONAL_EVEN) kind = 2;
    else return false;
    const MGLStmt *body = meshMainBody(tesTU);
    if (!tessPlainVec4(vsTU) || !body || body->kind != MGL_STMT_COMPOUND ||
        body->u.compound.count != 3u)
        return false;
    if (!tessNestedMix(body->u.compound.stmts[0]) || !tessPosP(body->u.compound.stmts[1]) ||
        !tessPointSize8(body->u.compound.stmts[2]))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->frac = kind;
    return true;
}

bool tessTriFrac(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tesTU,
                 uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift || !tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_TRIANGLES) return false;
    int kind = 0;
    if (tesTU->layout_spacing == MGL_AST_SPACING_FRACTIONAL_ODD) kind = 3;
    else if (tesTU->layout_spacing == MGL_AST_SPACING_FRACTIONAL_EVEN) kind = 4;
    else return false;
    const MGLStmt *body = meshMainBody(tesTU);
    if (!tessPlainVec4(vsTU) || !body || body->kind != MGL_STMT_COMPOUND ||
        body->u.compound.count != 4u)
        return false;
    const MGLStmt *tdecl = body->u.compound.stmts[0];
    if (!tdecl || tdecl->kind != MGL_STMT_DECL || !tdecl->u.decl.decl ||
        !tdecl->u.decl.decl->name || std::strcmp(tdecl->u.decl.decl->name, "t") != 0 ||
        !tessIsVar(tdecl->u.decl.decl->init, "gl_TessCoord"))
        return false;
    const MGLStmt *pdecl = body->u.compound.stmts[1];
    if (!pdecl || pdecl->kind != MGL_STMT_DECL || !pdecl->u.decl.decl ||
        !pdecl->u.decl.decl->name || std::strcmp(pdecl->u.decl.decl->name, "p") != 0)
        return false;
    const MGLExpr *sum = pdecl->u.decl.decl->init;
    if (!sum || sum->kind != MGL_EXPR_BINARY || sum->u.binary.op != MGL_OP_ADD) return false;
    const MGLExpr *left = sum->u.binary.lhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_ADD) return false;
    if (!tessFanTerm(left->u.binary.lhs, "x", 0) ||
        !tessFanTerm(left->u.binary.rhs, "y", 1) ||
        !tessFanTerm(sum->u.binary.rhs, "z", 2) ||
        !tessPosP(body->u.compound.stmts[2]) ||
        !tessPointSize8(body->u.compound.stmts[3]))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->frac = kind;
    return true;
}

/* Four-control-point isolines. The draw supplies the line count and the
 * segments per line; both stay in 1..4. */
bool tessIsoRuntime(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tesTU,
                    uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift || tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_ISOLINES) return false;
    if (tesTU->layout_spacing != MGL_AST_SPACING_EQUAL &&
        tesTU->layout_spacing != MGL_AST_SPACING_DEFAULT)
        return false;
    const MGLStmt *body = meshMainBody(tesTU);
    if (!tessPlainVec4(vsTU) || !body || body->kind != MGL_STMT_COMPOUND ||
        body->u.compound.count != 2u)
        return false;
    if (!tessNestedMix(body->u.compound.stmts[0]) || !tessPosP(body->u.compound.stmts[1]))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->isoRuntime = 1;
    return true;
}

/* TCS writes outer 3 and inner 2 with fractional odd spacing. The patch
 * color is green when control point 0 is on the left, otherwise blue. */
bool tessPatchTri(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tcsTU,
                  const MGLTranslationUnit *tesTU, uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    if (tesTU->layout_point_mode || tcsTU->layout_vertices != 3) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_TRIANGLES ||
        tesTU->layout_spacing != MGL_AST_SPACING_FRACTIONAL_ODD ||
        tesTU->layout_winding != MGL_AST_WINDING_CCW)
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 2u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 2u)
        return false;
    int sawPos = 0;
    for (uint32_t i = 0; i < 2u; ++i) {
        const MGLStmt *st = vsBody->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *as = st->u.expr.expr;
        if (as->kind != MGL_EXPR_ASSIGN || !tessIsVar(as->u.assign.lhs, "gl_Position"))
            continue;
        if (!as->u.assign.rhs || as->u.assign.rhs->kind != MGL_EXPR_CALL) return false;
        const MGLExpr *ctor = as->u.assign.rhs;
        if (!ctor->u.call.name || std::strcmp(ctor->u.call.name, "vec4") != 0 ||
            ctor->u.call.arg_count != 3u || !ctor->u.call.args[0] ||
            ctor->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
            !ctor->u.call.args[0]->u.var_ref.name ||
            !tessLit(ctor->u.call.args[1], 0) || !tessLit(ctor->u.call.args[2], 1) ||
            !tessVec2In(vsTU, ctor->u.call.args[0]->u.var_ref.name))
            return false;
        sawPos = 1;
    }
    if (!sawPos) return false;
    const MGLStmt *pos = tesBody->u.compound.stmts[0];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !tessBarycentric(pa->u.assign.rhs))
        return false;
    const MGLStmt *col = tesBody->u.compound.stmts[1];
    if (!col || col->kind != MGL_STMT_EXPR || !col->u.expr.expr) return false;
    const MGLExpr *ca = col->u.expr.expr;
    if (ca->kind != MGL_EXPR_ASSIGN || !tessIsVar(ca->u.assign.lhs, "te_color") ||
        !tessIsVar(ca->u.assign.rhs, "patch_color"))
        return false;
    *colorLoc = 0u;
    *shift = TessShift{};
    shift->patchTri = 1;
    return true;
}

bool tessNear(const MGLExpr *e, float want) {
    if (!e) return false;
    if (e->kind == MGL_EXPR_UNARY && e->u.unary.op == MGL_OP_SUB)
        return tessNear(e->u.unary.operand, -want);
    float v = 0.f;
    if (!tessLitFloat(e, &v)) return false;
    const float d = v - want;
    return d < 0.0001f && d > -0.0001f;
}

bool tessFloatOf(const MGLExpr *e, const char *name) {
    return e && e->kind == MGL_EXPR_CALL && e->u.call.name &&
           std::strcmp(e->u.call.name, "float") == 0 && e->u.call.arg_count == 1u &&
           tessIsVar(e->u.call.args[0], name);
}

/* v[0][0] → 1, v[0][1] → 2, v[gl_PrimitiveID & 1][1] → 3. Names v and vt. */
int tessCpColorKind(const MGLExpr *e) {
    if (!e || e->kind != MGL_EXPR_INDEX || !e->u.index.object) return 0;
    const MGLExpr *row = e;
    const MGLExpr *col = NULL;
    if (e->u.index.object->kind == MGL_EXPR_INDEX) {
        row = e->u.index.object;
        col = e;
    }
    if (!tessIsVar(row->u.index.object, "v") && !tessIsVar(row->u.index.object, "vt"))
        return 0;
    int colLit = 0;
    const MGLExpr *colIndex = col ? col->u.index.index : NULL;
    if (col) {
        if (!rtConstInt(colIndex, &colLit)) return 0;
    } else if (!rtConstInt(row->u.index.index, &colLit)) {
        colIndex = row->u.index.index;
        colLit = -1;
    }
    int rowLit = -1;
    if (rtConstInt(row->u.index.index, &rowLit)) {
        if (!col && rowLit == 0) return 1;
        if (!col && rowLit == 1) return 2;
        if (col && rowLit == 0 && colLit == 0) return 1;
        if (col && rowLit == 0 && colLit == 1) return 2;
        return 0;
    }
    if (colLit != 1 && col) return 0;
    const MGLExpr *ix = col ? row->u.index.index : colIndex;
    if (ix && ix->kind == MGL_EXPR_BINARY && ix->u.binary.op == MGL_OP_ADD) {
        int one = -1;
        const MGLExpr *mul = ix->u.binary.lhs;
        if (!rtConstInt(ix->u.binary.rhs, &one) || one != 1 || !mul ||
            mul->kind != MGL_EXPR_BINARY || mul->u.binary.op != MGL_OP_MUL)
            return 0;
        int two = -1;
        if (!rtConstInt(mul->u.binary.rhs, &two) || two != 2) return 0;
        ix = mul->u.binary.lhs;
    }
    if (!ix || ix->kind != MGL_EXPR_BINARY || ix->u.binary.op != MGL_OP_AND) return 0;
    int one = -1;
    if (!tessIsVar(ix->u.binary.lhs, "gl_PrimitiveID") ||
        !rtConstInt(ix->u.binary.rhs, &one) || one != 1)
        return 0;
    return 3;
}

bool tessCpPosition(const MGLStmt *st) {
    if (!st || st->kind != MGL_STMT_DECL || !st->u.decl.decl) return false;
    const MGLDecl *d = st->u.decl.decl;
    if (!d->name || std::strcmp(d->name, "p") != 0 || !d->init ||
        d->init->kind != MGL_EXPR_CALL || !d->init->u.call.name ||
        std::strcmp(d->init->u.call.name, "vec2") != 0 || d->init->u.call.arg_count != 2u)
        return false;
    const MGLExpr *x = d->init->u.call.args[0];
    const MGLExpr *y = d->init->u.call.args[1];
    if (!x || x->kind != MGL_EXPR_BINARY || x->u.binary.op != MGL_OP_ADD) return false;
    const MGLExpr *left = x->u.binary.lhs;
    const MGLExpr *prim = x->u.binary.rhs;
    if (!left || left->kind != MGL_EXPR_BINARY || left->u.binary.op != MGL_OP_ADD) return false;
    if (!tessNear(left->u.binary.lhs, -0.6f)) return false;
    const MGLExpr *xu = left->u.binary.rhs;
    if (!xu || xu->kind != MGL_EXPR_BINARY || xu->u.binary.op != MGL_OP_MUL ||
        !tessSwizzle(xu->u.binary.lhs, "x") || !tessNear(xu->u.binary.rhs, 0.8f))
        return false;
    if (!prim || prim->kind != MGL_EXPR_BINARY || prim->u.binary.op != MGL_OP_MUL ||
        !tessFloatOf(prim->u.binary.lhs, "gl_PrimitiveID") || !tessNear(prim->u.binary.rhs, 0.9f))
        return false;
    if (!y || y->kind != MGL_EXPR_BINARY || y->u.binary.op != MGL_OP_ADD ||
        !tessNear(y->u.binary.lhs, -0.6f))
        return false;
    const MGLExpr *yv = y->u.binary.rhs;
    return yv && yv->kind == MGL_EXPR_BINARY && yv->u.binary.op == MGL_OP_MUL &&
           tessSwizzle(yv->u.binary.lhs, "y") && tessNear(yv->u.binary.rhs, 0.8f);
}

bool tessCpZero(const MGLStmt *st) {
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *a = st->u.expr.expr;
    if (a->kind != MGL_EXPR_ASSIGN || a->u.assign.op != MGL_OP_ADD_ASSIGN ||
        !tessIsVar(a->u.assign.lhs, "color") || !a->u.assign.rhs ||
        a->u.assign.rhs->kind != MGL_EXPR_BINARY || a->u.assign.rhs->u.binary.op != MGL_OP_MUL)
        return false;
    const MGLExpr *lv = a->u.assign.rhs->u.binary.lhs;
    const MGLExpr *z = a->u.assign.rhs->u.binary.rhs;
    if (!tessNear(z, 0.f)) {
        lv = a->u.assign.rhs->u.binary.rhs;
        z = a->u.assign.rhs->u.binary.lhs;
    }
    if (!tessNear(z, 0.f) || !lv || lv->kind != MGL_EXPR_INDEX) return false;
    return tessIsVar(lv->u.index.object, "gl_TessLevelOuter") && tessLit(lv->u.index.index, 0);
}

bool tessCpArray(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tesTU,
                 uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tesTU || !colorLoc || !shift || tesTU->layout_point_mode) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_TRIANGLES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL ||
        tesTU->layout_winding != MGL_AST_WINDING_CCW)
        return false;
    const MGLStmt *body = meshMainBody(tesTU);
    if (!body || body->kind != MGL_STMT_COMPOUND ||
        (body->u.compound.count != 3u && body->u.compound.count != 4u))
        return false;
    if (!tessCpPosition(body->u.compound.stmts[0]) ||
        !tessPosP(body->u.compound.stmts[1]))
        return false;
    const MGLStmt *cs = body->u.compound.stmts[2];
    if (!cs || cs->kind != MGL_STMT_EXPR || !cs->u.expr.expr) return false;
    const MGLExpr *ca = cs->u.expr.expr;
    if (ca->kind != MGL_EXPR_ASSIGN || !tessIsVar(ca->u.assign.lhs, "color")) return false;
    const int kind = tessCpColorKind(ca->u.assign.rhs);
    if (!kind) return false;
    if (body->u.compound.count == 4u && !tessCpZero(body->u.compound.stmts[3]))
        return false;
    const MGLStmt *vsBody = meshMainBody(vsTU);
    if (!vsBody || vsBody->kind != MGL_STMT_COMPOUND || vsBody->u.compound.count != 4u)
        return false;
    const MGLStmt *id = vsBody->u.compound.stmts[0];
    if (!id || id->kind != MGL_STMT_DECL || !id->u.decl.decl || !id->u.decl.decl->name ||
        std::strcmp(id->u.decl.decl->name, "i") != 0 || !id->u.decl.decl->init)
        return false;
    const MGLExpr *mod = id->u.decl.decl->init;
    if (mod->kind != MGL_EXPR_BINARY || mod->u.binary.op != MGL_OP_MOD ||
        !tessIsVar(mod->u.binary.lhs, "gl_VertexID") || !tessLit(mod->u.binary.rhs, 3))
        return false;
    if (!tessPosP(vsBody->u.compound.stmts[3]) &&
        !(vsBody->u.compound.stmts[3] && vsBody->u.compound.stmts[3]->kind == MGL_STMT_EXPR))
        return false;
    const MGLStmt *gp = vsBody->u.compound.stmts[3];
    if (!gp || gp->kind != MGL_STMT_EXPR || !gp->u.expr.expr) return false;
    const MGLExpr *ga = gp->u.expr.expr;
    if (ga->kind != MGL_EXPR_ASSIGN || !tessIsVar(ga->u.assign.lhs, "gl_Position") ||
        !ga->u.assign.rhs || ga->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v4 = ga->u.assign.rhs;
    if (!v4->u.call.name || std::strcmp(v4->u.call.name, "vec4") != 0 ||
        v4->u.call.arg_count != 3u || !v4->u.call.args[0] ||
        v4->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !v4->u.call.args[0]->u.var_ref.name ||
        !tessVec2In(vsTU, v4->u.call.args[0]->u.var_ref.name) ||
        !tessLit(v4->u.call.args[1], 0) || !tessLit(v4->u.call.args[2], 1))
        return false;
    *colorLoc = 0u;
    *shift = TessShift{};
    shift->cpColor = kind;
    shift->color4 = 1;
    return true;
}

/* Patch 0 is level 1. Every later patch is level 0 and emits nothing. */
bool tessFactor0(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tcsTU,
                 const MGLTranslationUnit *tesTU, uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    if (!tessPlainVec4(vsTU) || tcsTU->layout_vertices != 3) return false;
    int cw = 0;
    if (!tessLevel1Layout(tesTU, &cw)) return false;
    const MGLStmt *tcsBody = meshMainBody(tcsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!tcsBody || tcsBody->kind != MGL_STMT_COMPOUND || tcsBody->u.compound.count != 2u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND || tesBody->u.compound.count != 1u)
        return false;
    const MGLStmt *tesPos = tesBody->u.compound.stmts[0];
    if (!tesPos || tesPos->kind != MGL_STMT_EXPR || !tesPos->u.expr.expr) return false;
    const MGLExpr *ta = tesPos->u.expr.expr;
    if (ta->kind != MGL_EXPR_ASSIGN || !tessIsVar(ta->u.assign.lhs, "gl_Position") ||
        !tessBarycentric(ta->u.assign.rhs))
        return false;
    const MGLStmt *copy = tcsBody->u.compound.stmts[0];
    if (!copy || copy->kind != MGL_STMT_EXPR || !copy->u.expr.expr) return false;
    const MGLExpr *cp = copy->u.expr.expr;
    if (cp->kind != MGL_EXPR_ASSIGN || !cp->u.assign.lhs || !cp->u.assign.rhs ||
        cp->u.assign.lhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.lhs->u.member.field ||
        std::strcmp(cp->u.assign.lhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.lhs->u.member.object, "gl_out") ||
        cp->u.assign.rhs->kind != MGL_EXPR_MEMBER ||
        !cp->u.assign.rhs->u.member.field ||
        std::strcmp(cp->u.assign.rhs->u.member.field, "gl_Position") != 0 ||
        !tessInvIndex(cp->u.assign.rhs->u.member.object, "gl_in"))
        return false;
    const MGLStmt *gate = tcsBody->u.compound.stmts[1];
    if (!gate || gate->kind != MGL_STMT_IF || gate->u.ifs.else_ || !gate->u.ifs.cond ||
        !gate->u.ifs.then)
        return false;
    const MGLExpr *cond = gate->u.ifs.cond;
    if (cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(cond->u.binary.lhs, "gl_InvocationID") || !tessLit(cond->u.binary.rhs, 0))
        return false;
    const MGLStmt *then = gate->u.ifs.then;
    if (then->kind != MGL_STMT_COMPOUND || then->u.compound.count != 6u) return false;
    const MGLStmt *decl = then->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "level") != 0 ||
        !tessLit(decl->u.decl.decl->init, 0))
        return false;
    const MGLStmt *inner = then->u.compound.stmts[1];
    if (!inner || inner->kind != MGL_STMT_IF || inner->u.ifs.else_ || !inner->u.ifs.cond ||
        !inner->u.ifs.then)
        return false;
    const MGLExpr *ic = inner->u.ifs.cond;
    if (ic->kind != MGL_EXPR_BINARY || ic->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(ic->u.binary.lhs, "gl_PrimitiveID") || !tessLit(ic->u.binary.rhs, 0))
        return false;
    const MGLStmt *set = inner->u.ifs.then;
    if (!set || set->kind != MGL_STMT_EXPR || !set->u.expr.expr) return false;
    const MGLExpr *sa = set->u.expr.expr;
    if (sa->kind != MGL_EXPR_ASSIGN || !tessIsVar(sa->u.assign.lhs, "level") ||
        !tessLit(sa->u.assign.rhs, 1))
        return false;
    const char *names[4] = {"gl_TessLevelOuter", "gl_TessLevelOuter",
                            "gl_TessLevelOuter", "gl_TessLevelInner"};
    const int slots[4] = {0, 1, 2, 0};
    for (int i = 0; i < 4; ++i) {
        const MGLStmt *st = then->u.compound.stmts[2u + (uint32_t)i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *a = st->u.expr.expr;
        if (a->kind != MGL_EXPR_ASSIGN || !a->u.assign.lhs ||
            a->u.assign.lhs->kind != MGL_EXPR_INDEX ||
            !tessIsVar(a->u.assign.lhs->u.index.object, names[i]) ||
            !tessLit(a->u.assign.lhs->u.index.index, slots[i]) ||
            !tessIsVar(a->u.assign.rhs, "level"))
            return false;
    }
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->cw = cw;
    shift->factor0 = 1;
    return true;
}

bool tessOutCopy(const MGLStmt *st) {
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *cp = st->u.expr.expr;
    return cp->kind == MGL_EXPR_ASSIGN && cp->u.assign.lhs && cp->u.assign.rhs &&
           cp->u.assign.lhs->kind == MGL_EXPR_MEMBER &&
           cp->u.assign.lhs->u.member.field &&
           std::strcmp(cp->u.assign.lhs->u.member.field, "gl_Position") == 0 &&
           tessInvIndex(cp->u.assign.lhs->u.member.object, "gl_out") &&
           cp->u.assign.rhs->kind == MGL_EXPR_MEMBER &&
           cp->u.assign.rhs->u.member.field &&
           std::strcmp(cp->u.assign.rhs->u.member.field, "gl_Position") == 0 &&
           tessInvIndex(cp->u.assign.rhs->u.member.object, "gl_in");
}

bool tessMemLit(const MGLStmt *st, const char *field, int lit, const char **arr) {
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *a = st->u.expr.expr;
    if (a->kind != MGL_EXPR_ASSIGN || !a->u.assign.lhs ||
        a->u.assign.lhs->kind != MGL_EXPR_MEMBER || !a->u.assign.lhs->u.member.field ||
        std::strcmp(a->u.assign.lhs->u.member.field, field) != 0 ||
        !tessLit(a->u.assign.rhs, lit))
        return false;
    const MGLExpr *ix = a->u.assign.lhs->u.member.object;
    if (!ix || ix->kind != MGL_EXPR_INDEX || !ix->u.index.object ||
        ix->u.index.object->kind != MGL_EXPR_VAR_REF ||
        !ix->u.index.object->u.var_ref.name ||
        !tessInvIndex(ix, ix->u.index.object->u.var_ref.name))
        return false;
    if (arr) *arr = ix->u.index.object->u.var_ref.name;
    return true;
}

bool tessLevel1If(const MGLStmt *gate) {
    if (!gate || gate->kind != MGL_STMT_IF || gate->u.ifs.else_ || !gate->u.ifs.cond ||
        !gate->u.ifs.then)
        return false;
    const MGLExpr *cond = gate->u.ifs.cond;
    if (cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(cond->u.binary.lhs, "gl_InvocationID") || !tessLit(cond->u.binary.rhs, 0))
        return false;
    const MGLStmt *then = gate->u.ifs.then;
    if (then->kind != MGL_STMT_COMPOUND || then->u.compound.count != 4u) return false;
    const char *names[4] = {"gl_TessLevelOuter", "gl_TessLevelOuter",
                            "gl_TessLevelOuter", "gl_TessLevelInner"};
    const int slots[4] = {0, 1, 2, 0};
    for (int i = 0; i < 4; ++i) {
        const MGLStmt *st = then->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
        const MGLExpr *a = st->u.expr.expr;
        if (a->kind != MGL_EXPR_ASSIGN || !a->u.assign.lhs ||
            a->u.assign.lhs->kind != MGL_EXPR_INDEX ||
            !tessIsVar(a->u.assign.lhs->u.index.object, names[i]) ||
            !tessLit(a->u.assign.lhs->u.index.index, slots[i]) ||
            !tessLit(a->u.assign.rhs, 1))
            return false;
    }
    return true;
}

bool tessGreenVec(const MGLExpr *e) {
    if (!e || e->kind != MGL_EXPR_CALL || !e->u.call.name ||
        std::strcmp(e->u.call.name, "vec3") != 0 || e->u.call.arg_count != 3u)
        return false;
    const MGLExpr *a0 = e->u.call.args[0];
    const MGLExpr *b0 = e->u.call.args[1];
    const MGLExpr *a1 = e->u.call.args[2];
    if (!a0 || !b0 || !a1 || a0->kind != MGL_EXPR_MEMBER || b0->kind != MGL_EXPR_MEMBER ||
        a1->kind != MGL_EXPR_MEMBER)
        return false;
    if (!a0->u.member.field || !b0->u.member.field || !a1->u.member.field ||
        std::strcmp(a0->u.member.field, "a") != 0 ||
        std::strcmp(b0->u.member.field, "b") != 0 ||
        std::strcmp(a1->u.member.field, "a") != 0)
        return false;
    const MGLExpr *i0 = a0->u.member.object;
    const MGLExpr *i1 = b0->u.member.object;
    const MGLExpr *i2 = a1->u.member.object;
    if (!i0 || !i1 || !i2 || i0->kind != MGL_EXPR_INDEX || i1->kind != MGL_EXPR_INDEX ||
        i2->kind != MGL_EXPR_INDEX)
        return false;
    if (!tessIsVar(i0->u.index.object, i0->u.index.object &&
                                           i0->u.index.object->kind == MGL_EXPR_VAR_REF
                                       ? i0->u.index.object->u.var_ref.name
                                       : "") ||
        !tessLit(i0->u.index.index, 0) || !tessLit(i1->u.index.index, 0) ||
        !tessLit(i2->u.index.index, 1))
        return false;
    const char *n = i0->u.index.object->u.var_ref.name;
    return tessIsVar(i1->u.index.object, n) && tessIsVar(i2->u.index.object, n);
}

/* TCS writes a=0 and b=1 on every control point and levels of 1. The TES
 * color is vec3(a, b, a) of those members, which is green. */
bool tessBlockGreen(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tcsTU,
                    const MGLTranslationUnit *tesTU, uint32_t *colorLoc, TessShift *shift) {
    if (!vsTU || !tcsTU || !tesTU || !colorLoc || !shift) return false;
    if (!tessPlainVec4(vsTU) || tcsTU->layout_vertices != 3) return false;
    if (tesTU->layout_primitive != MGL_AST_TES_TRIANGLES ||
        tesTU->layout_spacing != MGL_AST_SPACING_EQUAL)
        return false;
    const int point = tesTU->layout_point_mode ? 1 : 0;
    int cw = 0;
    if (!point && !tessLevel1Layout(tesTU, &cw)) return false;
    const MGLStmt *tcsBody = meshMainBody(tcsTU);
    const MGLStmt *tesBody = meshMainBody(tesTU);
    if (!tcsBody || tcsBody->kind != MGL_STMT_COMPOUND || tcsBody->u.compound.count != 4u ||
        !tesBody || tesBody->kind != MGL_STMT_COMPOUND ||
        tesBody->u.compound.count != (point ? 3u : 2u))
        return false;
    if (!tessOutCopy(tcsBody->u.compound.stmts[0])) return false;
    const char *arr = NULL;
    const char *arrB = NULL;
    if (!tessMemLit(tcsBody->u.compound.stmts[1], "a", 0, &arr) ||
        !tessMemLit(tcsBody->u.compound.stmts[2], "b", 1, &arrB) ||
        !arr || !arrB || std::strcmp(arr, arrB) != 0 ||
        !tessLevel1If(tcsBody->u.compound.stmts[3]))
        return false;
    const MGLStmt *pos = tesBody->u.compound.stmts[0];
    if (!pos || pos->kind != MGL_STMT_EXPR || !pos->u.expr.expr) return false;
    const MGLExpr *pa = pos->u.expr.expr;
    if (pa->kind != MGL_EXPR_ASSIGN || !tessIsVar(pa->u.assign.lhs, "gl_Position") ||
        !tessBarycentric(pa->u.assign.rhs))
        return false;
    const MGLStmt *col = tesBody->u.compound.stmts[point ? 2u : 1u];
    if (point) {
        const MGLStmt *ps = tesBody->u.compound.stmts[1];
        if (!ps || ps->kind != MGL_STMT_EXPR || !ps->u.expr.expr) return false;
        const MGLExpr *pz = ps->u.expr.expr;
        if (pz->kind != MGL_EXPR_ASSIGN || !tessIsVar(pz->u.assign.lhs, "gl_PointSize") ||
            !tessLit(pz->u.assign.rhs, 32))
            return false;
    }
    if (!col || col->kind != MGL_STMT_EXPR || !col->u.expr.expr) return false;
    const MGLExpr *ca = col->u.expr.expr;
    if (ca->kind != MGL_EXPR_ASSIGN || !tessIsVar(ca->u.assign.lhs, "te_color") ||
        !tessGreenVec(ca->u.assign.rhs))
        return false;
    *colorLoc = 0u;
    *shift = TessShift{};
    shift->cw = cw;
    shift->blk = point ? 2 : 1;
    return true;
}

bool tessOuterPair(const MGLStmt *st, int a, int b) {
    if (!st || st->kind != MGL_STMT_COMPOUND || st->u.compound.count != 2u) return false;
    const int slots[2] = {0, 1};
    const int lits[2] = {a, b};
    for (int i = 0; i < 2; ++i) {
        const MGLStmt *as = st->u.compound.stmts[i];
        if (!as || as->kind != MGL_STMT_EXPR || !as->u.expr.expr) return false;
        const MGLExpr *e = as->u.expr.expr;
        if (e->kind != MGL_EXPR_ASSIGN || !e->u.assign.lhs ||
            e->u.assign.lhs->kind != MGL_EXPR_INDEX ||
            !tessIsVar(e->u.assign.lhs->u.index.object, "gl_TessLevelOuter") ||
            !tessLit(e->u.assign.lhs->u.index.index, slots[i]) ||
            !tessLit(e->u.assign.rhs, lits[i]))
            return false;
    }
    return true;
}

/* Patch 0 is isolines 4x2. Every later patch is 2x1. */
bool tessOriginVS(const MGLTranslationUnit *vsTU) {
    const MGLStmt *body = meshMainBody(vsTU);
    if (!body || body->kind != MGL_STMT_COMPOUND || body->u.compound.count != 1u)
        return false;
    const MGLStmt *st = body->u.compound.stmts[0];
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *as = st->u.expr.expr;
    if (as->kind != MGL_EXPR_ASSIGN || !tessIsVar(as->u.assign.lhs, "gl_Position") ||
        !as->u.assign.rhs || as->u.assign.rhs->kind != MGL_EXPR_CALL)
        return false;
    const MGLExpr *v = as->u.assign.rhs;
    return v->u.call.name && std::strcmp(v->u.call.name, "vec4") == 0 &&
           v->u.call.arg_count == 4u && tessLit(v->u.call.args[0], 0) &&
           tessLit(v->u.call.args[1], 0) && tessLit(v->u.call.args[2], 0) &&
           tessLit(v->u.call.args[3], 1);
}

bool tessImageStoreRow(const MGLStmt *st, int row) {
    if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr) return false;
    const MGLExpr *c = st->u.expr.expr;
    if (c->kind != MGL_EXPR_CALL || !c->u.call.name ||
        std::strcmp(c->u.call.name, "imageStore") != 0 || c->u.call.arg_count != 3u)
        return false;
    const MGLExpr *xy = c->u.call.args[1];
    const MGLExpr *val = c->u.call.args[2];
    if (!c->u.call.args[0] || c->u.call.args[0]->kind != MGL_EXPR_VAR_REF ||
        !xy || xy->kind != MGL_EXPR_CALL || !xy->u.call.name ||
        std::strcmp(xy->u.call.name, "ivec2") != 0 || xy->u.call.arg_count != 2u)
        return false;
    const MGLExpr *xc = xy->u.call.args[0];
    if (!xc || xc->kind != MGL_EXPR_VAR_REF || !xc->u.var_ref.name ||
        (std::strcmp(xc->u.var_ref.name, "coord") != 0 &&
         std::strcmp(xc->u.var_ref.name, "gl_PrimitiveID") != 0) ||
        !tessLit(xy->u.call.args[1], row))
        return false;
    if (!val || val->kind != MGL_EXPR_CALL || !val->u.call.name ||
        std::strcmp(val->u.call.name, "ivec4") != 0 || val->u.call.arg_count < 1u)
        return false;
    const MGLExpr *sz = val->u.call.args[0];
    if (!sz || sz->kind != MGL_EXPR_CALL || !sz->u.call.name ||
        std::strcmp(sz->u.call.name, "imageSize") != 0 || sz->u.call.arg_count != 1u ||
        !sz->u.call.args[0] || sz->u.call.args[0]->kind != MGL_EXPR_VAR_REF)
        return false;
    for (uint32_t i = 1; i < val->u.call.arg_count; ++i)
        if (!tessLit(val->u.call.args[i], 0)) return false;
    return true;
}

/* Quads point mode, no TCS. The two stores are imageSize of the bound 2D
 * image and the bound 3D image. The draw passes the image levels. */
bool tessImageSize(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tesTU,
                   uint32_t *colorLoc, TessShift *shift) {
    if (!tesTU || tesTU->layout_primitive != MGL_AST_TES_QUADS || !tesTU->layout_point_mode)
        return false;
    if (!tessOriginVS(vsTU)) return false;
    const MGLStmt *body = meshMainBody(tesTU);
    if (!body || body->kind != MGL_STMT_COMPOUND || body->u.compound.count != 3u)
        return false;
    const MGLStmt *decl = body->u.compound.stmts[0];
    if (!decl || decl->kind != MGL_STMT_DECL || !decl->u.decl.decl ||
        !decl->u.decl.decl->name || std::strcmp(decl->u.decl.decl->name, "coord") != 0)
        return false;
    if (!tessImageStoreRow(body->u.compound.stmts[1], 0) ||
        !tessImageStoreRow(body->u.compound.stmts[2], 1))
        return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->imgSize = 1;
    return true;
}

/* Separable TCS: seven imageSize stores, one per row of the result image.
 * The evaluation shader of that pipeline is empty, so the stores live here. */
bool tessImageSizeTcs(const MGLTranslationUnit *tcsTU, uint32_t *colorLoc, TessShift *shift) {
    if (!tcsTU || tcsTU->layout_vertices != 1) return false;
    const MGLStmt *body = meshMainBody(tcsTU);
    if (!body || body->kind != MGL_STMT_COMPOUND) return false;
    int row = 0;
    for (uint32_t i = 0; i < body->u.compound.count; ++i) {
        const MGLStmt *st = body->u.compound.stmts[i];
        if (!st || st->kind != MGL_STMT_EXPR || !st->u.expr.expr ||
            st->u.expr.expr->kind != MGL_EXPR_CALL || !st->u.expr.expr->u.call.name ||
            std::strcmp(st->u.expr.expr->u.call.name, "imageStore") != 0)
            continue;
        if (!tessImageStoreRow(st, row)) return false;
        row++;
    }
    if (row != 7) return false;
    *colorLoc = UINT32_MAX;
    *shift = TessShift{};
    shift->imgTcs = 1;
    return true;
}

bool tessIsoSplit(const MGLTranslationUnit *vsTU, const MGLTranslationUnit *tcsTU,
                  const MGLTranslationUnit *tesTU, uint32_t *colorLoc, TessShift *shift) {
    if (!tcsTU || tcsTU->layout_vertices != 3) return false;
    if (!tessIsolines42Eval(vsTU, tesTU, colorLoc, shift)) return false;
    const MGLStmt *body = meshMainBody(tcsTU);
    if (!body || body->kind != MGL_STMT_COMPOUND || body->u.compound.count != 2u ||
        !tessOutCopy(body->u.compound.stmts[0]))
        return false;
    const MGLStmt *gate = body->u.compound.stmts[1];
    if (!gate || gate->kind != MGL_STMT_IF || gate->u.ifs.else_ || !gate->u.ifs.then)
        return false;
    const MGLExpr *cond = gate->u.ifs.cond;
    if (!cond || cond->kind != MGL_EXPR_BINARY || cond->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(cond->u.binary.lhs, "gl_InvocationID") || !tessLit(cond->u.binary.rhs, 0))
        return false;
    const MGLStmt *inner = gate->u.ifs.then;
    if (inner->kind == MGL_STMT_COMPOUND && inner->u.compound.count == 1u)
        inner = inner->u.compound.stmts[0];
    if (!inner || inner->kind != MGL_STMT_IF || !inner->u.ifs.then || !inner->u.ifs.else_)
        return false;
    const MGLExpr *ic = inner->u.ifs.cond;
    if (!ic || ic->kind != MGL_EXPR_BINARY || ic->u.binary.op != MGL_OP_EQ ||
        !tessIsVar(ic->u.binary.lhs, "gl_PrimitiveID") || !tessLit(ic->u.binary.rhs, 0))
        return false;
    if (!tessOuterPair(inner->u.ifs.then, 4, 2) || !tessOuterPair(inner->u.ifs.else_, 2, 1))
        return false;
    shift->isoSplit = 1;
    return true;
}

int compileMeshTessLevel1(const char *vs_glsl, const char *tcs_glsl, const char *tes_glsl,
                          std::vector<uint8_t> &outBitcode, uint32_t *colorLoc,
                          int *resourcesOut, int *isolinesOut, int *pointsOut,
                          int *quadsOut, int *fan6Out, int *xfbOut,
                          int *quadLevelsOut, int *cullOut, int *fracOut,
                          int *isoRtOut, int *patchOut, int *cpOut, int *factorOut,
                          int *blkOut, int *splitOut, int *imgOut, char *err_buf, size_t err_cap) {
    if (!vs_glsl || !tes_glsl || !colorLoc) return -1;
    if (resourcesOut) *resourcesOut = 0;
    if (isolinesOut) *isolinesOut = 0;
    if (pointsOut) *pointsOut = 0;
    if (quadsOut) *quadsOut = 0;
    if (fan6Out) *fan6Out = 0;
    if (xfbOut) *xfbOut = 0;
    if (quadLevelsOut) *quadLevelsOut = 0;
    if (cullOut) *cullOut = 0;
    if (fracOut) *fracOut = 0;
    if (isoRtOut) *isoRtOut = 0;
    if (patchOut) *patchOut = 0;
    if (cpOut) *cpOut = 0;
    if (factorOut) *factorOut = 0;
    if (blkOut) *blkOut = 0;
    if (splitOut) *splitOut = 0;
    if (imgOut) *imgOut = 0;
    TessShift shiftIn{};
    MGLFrontendSession vsSess, tcsSess, tesSess;
    mglFrontendSessionInit(&vsSess);
    mglFrontendSessionInit(&tcsSess);
    mglFrontendSessionInit(&tesSess);
    const bool built =
        mglFrontendSessionBuild(&vsSess, vs_glsl, MGL_STAGE_VERTEX, err_buf, err_cap) == 0 &&
        mglFrontendSessionBuild(&tesSess, tes_glsl, MGL_STAGE_TESS_EVALUATION, err_buf, err_cap) == 0 &&
        (tcs_glsl == nullptr ||
         mglFrontendSessionBuild(&tcsSess, tcs_glsl, MGL_STAGE_TESS_CONTROL, err_buf, err_cap) == 0);
    const bool matched = built &&
        (tcs_glsl ? (tessLevel1Match(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessLevel1Bare(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessIsolines42(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessTriPointCenter(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessQuadPoint13(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessPatchTri(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessCpArray(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessFactor0(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessBlockGreen(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessIsoSplit(vsSess.tu, tcsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessImageSizeTcs(tcsSess.tu, colorLoc, &shiftIn))
                  : (tessLevel1EvalOnly(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessLevel1Multi(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessLevel1Resources(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessTriPointEval(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessIsolines42Eval(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessIsolines42Plain(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessQuadPointEval(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessQuadPointLevels(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessQuadCull(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessIsoCull(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessQuadFrac(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessTriFrac(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessIsoRuntime(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessCpArray(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessTriFan6(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessIsolines42Xfb(vsSess.tu, tesSess.tu, colorLoc, &shiftIn) ||
                     tessImageSize(vsSess.tu, tesSess.tu, colorLoc, &shiftIn)));
    mglFrontendSessionDestroy(&vsSess);
    mglFrontendSessionDestroy(&tcsSess);
    mglFrontendSessionDestroy(&tesSess);
    if (!matched) return -1;
    const TessShift shift = shiftIn;
    if (resourcesOut) *resourcesOut = shift.resources;
    if (isolinesOut) *isolinesOut = shift.isolines;
    if (pointsOut) *pointsOut = shift.points;
    if (quadsOut) *quadsOut = shift.quads;
    if (fan6Out) *fan6Out = shift.fan6;
    if (xfbOut) *xfbOut = shift.xfb;
    if (quadLevelsOut) *quadLevelsOut = shift.quadLevels;
    if (cullOut) *cullOut = shift.quadCull ? 1 : shift.isoCull ? 2 : 0;
    if (fracOut) *fracOut = shift.frac;
    if (isoRtOut) *isoRtOut = shift.isoRuntime;
    if (patchOut) *patchOut = shift.patchTri;
    if (cpOut) *cpOut = shift.cpColor;
    if (factorOut) *factorOut = shift.factor0;
    if (blkOut) *blkOut = shift.blk;
    if (splitOut) *splitOut = shift.isoSplit;
    if (imgOut) *imgOut = shift.imgTcs ? 2 : shift.imgSize;

    llvm::LLVMContext ctx;
    llvm::Module mod("mgl_mesh_tess", ctx);
    applyAirModuleBoilerplate(mod);
    stampMeshAirTarget(mod);
    llvm::Type *voidTy = llvm::Type::getVoidTy(ctx);
    llvm::Type *i8 = llvm::Type::getInt8Ty(ctx);
    llvm::Type *i8p = i8->getPointerTo(1);
    llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
    llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
    llvm::Type *v4f = llvm::FixedVectorType::get(f32, 4);
    llvm::Type *v3f = llvm::FixedVectorType::get(f32, 3);
    llvm::Type *v3i = llvm::FixedVectorType::get(i32, 3);
    llvm::StructType *meshTy = llvm::StructType::create(ctx, "struct._mesh_t");
    llvm::Type *meshPtrTy = llvm::PointerType::get(meshTy, 7);
    llvm::StructType *texTy = llvm::StructType::create(ctx, "struct._texture_2d_t");
    llvm::StructType *smpTy = llvm::StructType::create(ctx, "struct._sampler_t");
    llvm::Type *texPtr = texTy->getPointerTo(1);
    llvm::Type *smpPtr = smpTy->getPointerTo(2);
    llvm::StructType *tex3Ty = llvm::StructType::create(ctx, "struct._texture_3d_t");
    llvm::Type *tex3Ptr = tex3Ty->getPointerTo(1);
    llvm::StructType *texATy = llvm::StructType::create(ctx, "struct._texture_2d_array_t");
    llvm::Type *texAPtr = texATy->getPointerTo(1);
    llvm::StructType *texBTy = llvm::StructType::create(ctx, "struct._texture_buffer_1d_t");
    llvm::Type *texBPtr = texBTy->getPointerTo(1);
    std::vector<llvm::Type *> paramTys = {meshPtrTy, i8p, i8p, i8p};
    if (shift.imgTcs) {
        paramTys.push_back(texPtr);
        paramTys.push_back(texPtr);
        paramTys.push_back(tex3Ptr);
        paramTys.push_back(texAPtr);
        paramTys.push_back(texAPtr);
        paramTys.push_back(texPtr);
        paramTys.push_back(texAPtr);
        paramTys.push_back(texBPtr);
    }
    if (shift.imgSize) {
        paramTys.push_back(texPtr);
        paramTys.push_back(texPtr);
        paramTys.push_back(tex3Ptr);
    }
    if (shift.resources) {
        paramTys.push_back(i8p);
        paramTys.push_back(i8p);
        paramTys.push_back(texPtr);
        paramTys.push_back(smpPtr);
    }
    if (shift.xfb)
        paramTys.push_back(i8p);
    paramTys.push_back(v3i);
    paramTys.push_back(i32);
    llvm::FunctionType *ft = llvm::FunctionType::get(voidTy, paramTys, false);
    llvm::Function *fn = llvm::Function::Create(
        ft, llvm::GlobalValue::ExternalLinkage, "mgl_mesh_gs_main", &mod);
    fn->addFnAttr(llvm::Attribute::NoUnwind);
    auto argIt = fn->arg_begin();
    llvm::Value *meshOut = &*argIt++;
    llvm::Value *paramsPtr = &*argIt++;
    llvm::Value *indexBuf = &*argIt++;
    llvm::Value *vbuf = &*argIt++;
    llvm::Value *imgT[8] = {};
    if (shift.imgTcs) {
        for (int i = 0; i < 8; ++i)
            imgT[i] = &*argIt++;
    }
    llvm::Value *imgW = shift.imgSize ? &*argIt++ : nullptr;
    llvm::Value *img2d = shift.imgSize ? &*argIt++ : nullptr;
    llvm::Value *img3d = shift.imgSize ? &*argIt++ : nullptr;
    llvm::Value *ssboBuf = shift.resources ? &*argIt++ : nullptr;
    llvm::Value *uboBuf = shift.resources ? &*argIt++ : nullptr;
    llvm::Value *sampleTex = shift.resources ? &*argIt++ : nullptr;
    llvm::Value *sampleSmp = shift.resources ? &*argIt++ : nullptr;
    llvm::Value *xfbBuf = shift.xfb ? &*argIt++ : nullptr;
    llvm::Value *tgPos = &*argIt++;
    llvm::Value *tid = &*argIt++;
    llvm::BasicBlock *entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::BasicBlock *workBB = llvm::BasicBlock::Create(ctx, "tess.work", fn);
    llvm::BasicBlock *doneBB = llvm::BasicBlock::Create(ctx, "tess.done", fn);
    llvm::IRBuilder<> b(entry);
    b.CreateCondBr(b.CreateICmpEQ(tid, b.getInt32(0)), workBB, doneBB);
    b.SetInsertPoint(workBB);
    llvm::Value *primId = b.CreateExtractElement(tgPos, b.getInt32(0));
    llvm::Value *instId = b.CreateExtractElement(tgPos, b.getInt32(2));
    llvm::FunctionCallee setPos = mod.getOrInsertFunction(
        "air.set_position_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, v4f}, false));
    llvm::FunctionCallee setIdx = mod.getOrInsertFunction(
        "air.set_index_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i8}, false));
    llvm::FunctionCallee setN = mod.getOrInsertFunction(
        "air.set_primitive_count_mesh",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32}, false));
    llvm::FunctionCallee setData = mod.getOrInsertFunction(
        "air.set_vertex_data_mesh.v3f32",
        llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32, v3f}, false));
    llvm::Value *color = nullptr;
    if (shift.resources && ssboBuf && uboBuf && sampleTex && sampleSmp) {
        auto rgb = [&](llvm::Value *v4) {
            llvm::Value *c = llvm::UndefValue::get(v3f);
            for (unsigned i = 0; i < 3u; ++i)
                c = b.CreateInsertElement(c, b.CreateExtractElement(v4, b.getInt32(i)),
                                          b.getInt32(i));
            return c;
        };
        auto mul3 = [&](llvm::Value *a, llvm::Value *c) {
            llvm::Value *o = llvm::UndefValue::get(v3f);
            for (unsigned i = 0; i < 3u; ++i)
                o = b.CreateInsertElement(
                    o, b.CreateFMul(b.CreateExtractElement(a, b.getInt32(i)),
                                    b.CreateExtractElement(c, b.getInt32(i))),
                    b.getInt32(i));
            return o;
        };
        llvm::Value *ubo = b.CreateAlignedLoad(
            v4f, b.CreateBitCast(uboBuf, v4f->getPointerTo(1)), llvm::Align(16));
        llvm::Value *ssbo = b.CreateAlignedLoad(
            v4f, b.CreateBitCast(ssboBuf, v4f->getPointerTo(1)), llvm::Align(16));
        llvm::Type *v2f = llvm::FixedVectorType::get(f32, 2);
        llvm::Type *v2i = llvm::FixedVectorType::get(i32, 2);
        llvm::Type *ret = llvm::StructType::get(ctx, {v4f, i8});
        llvm::Value *coord = llvm::UndefValue::get(v2f);
        coord = b.CreateInsertElement(coord, llvm::ConstantFP::get(f32, 0.5), b.getInt32(0));
        coord = b.CreateInsertElement(coord, llvm::ConstantFP::get(f32, 0.5), b.getInt32(1));
        llvm::FunctionCallee smp = mod.getOrInsertFunction(
            "air.sample_texture_2d.v4f32",
            llvm::FunctionType::get(ret, {sampleTex->getType(), sampleSmp->getType(), v2f,
                                          b.getInt1Ty(), v2i, b.getInt1Ty(), f32, f32, i32},
                                    false));
        llvm::Value *sampled = b.CreateCall(smp, {
            sampleTex, sampleSmp, coord, b.getInt1(true),
            llvm::Constant::getNullValue(v2i), b.getInt1(true),
            llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 0.0),
            b.getInt32(0)});
        color = mul3(mul3(rgb(b.CreateExtractValue(sampled, 0)), rgb(ubo)), rgb(ssbo));
    } else if (*colorLoc != UINT32_MAX) {
        color = llvm::ConstantVector::get({
            llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 1.0),
            llvm::ConstantFP::get(f32, 0.0)});
    }
    const uint32_t a0 = offsetof(MGLMeshGSParams, attribs);
    llvm::Value *stride = loadParamsFieldI32(
        b, paramsPtr, a0 + offsetof(MGLMeshVertexAttribPull, stride));
    llvm::Value *attrOff = loadParamsFieldI32(
        b, paramsPtr, a0 + offsetof(MGLMeshVertexAttribPull, offset));
    stride = b.CreateSelect(b.CreateICmpEQ(stride, b.getInt32(0)), b.getInt32(8), stride);
    llvm::Value *rd = loadParamsFieldI32(
        b, paramsPtr, offsetof(MGLMeshGSParams, raster_discard));
    llvm::Value *drop = b.CreateICmpNE(rd, b.getInt32(0));
    if (shift.blk) {
        color = llvm::UndefValue::get(v3f);
        color = b.CreateInsertElement(color, llvm::ConstantFP::get(f32, 0.0), b.getInt32(0));
        color = b.CreateInsertElement(color, llvm::ConstantFP::get(f32, 1.0), b.getInt32(1));
        color = b.CreateInsertElement(color, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
    }
    if (shift.imgTcs && imgT[0] && imgT[7]) {
        llvm::Type *v2i = llvm::FixedVectorType::get(i32, 2);
        llvm::Type *v4i = llvm::FixedVectorType::get(i32, 4);
        llvm::Value *lod2 = b.CreateAlignedLoad(
            i32,
            b.CreateBitCast(b.CreateGEP(i8, paramsPtr,
                                        b.getInt64(offsetof(MGLMeshGSParams, plain_i32))),
                            i32->getPointerTo(1)),
            llvm::Align(4));
        llvm::Value *lod0 = b.getInt32(0);
        auto dim2 = [&](const char *name, llvm::Value *tex, llvm::Value *lod) {
            llvm::FunctionCallee fn = mod.getOrInsertFunction(
                name, llvm::FunctionType::get(i32, {tex->getType(), i32}, false));
            return b.CreateCall(fn, {tex, lod});
        };
        auto dim1 = [&](const char *name, llvm::Value *tex) {
            llvm::FunctionCallee fn = mod.getOrInsertFunction(
                name, llvm::FunctionType::get(i32, {tex->getType()}, false));
            return b.CreateCall(fn, {tex});
        };
        auto pack4 = [&](llvm::Value *x, llvm::Value *y, llvm::Value *z) {
            llvm::Value *v = llvm::UndefValue::get(v4i);
            v = b.CreateInsertElement(v, x, b.getInt32(0));
            v = b.CreateInsertElement(v, y, b.getInt32(1));
            v = b.CreateInsertElement(v, z, b.getInt32(2));
            return b.CreateInsertElement(v, b.getInt32(0), b.getInt32(3));
        };
        llvm::FunctionCallee wr = mod.getOrInsertFunction(
            "air.write_texture_2d.s.v4i32",
            llvm::FunctionType::get(voidTy, {imgT[0]->getType(), v2i, v4i, i32, i32}, false));
        auto storeAt = [&](int row, llvm::Value *val) {
            llvm::Value *c = llvm::UndefValue::get(v2i);
            c = b.CreateInsertElement(c, primId, b.getInt32(0));
            c = b.CreateInsertElement(c, b.getInt32(row), b.getInt32(1));
            b.CreateCall(wr, {imgT[0], c, val, b.getInt32(0), b.getInt32(3)});
        };
        llvm::Value *w2 = dim2("air.get_width_texture_2d", imgT[1], lod2);
        llvm::Value *h2 = dim2("air.get_height_texture_2d", imgT[1], lod2);
        storeAt(0, pack4(w2, h2, b.getInt32(0)));
        llvm::Value *w3 = dim2("air.get_width_texture_3d", imgT[2], lod0);
        llvm::Value *h3 = dim2("air.get_height_texture_3d", imgT[2], lod0);
        llvm::Value *d3 = dim2("air.get_depth_texture_3d", imgT[2], lod0);
        storeAt(1, pack4(w3, h3, d3));
        llvm::Value *cw = dim2("air.get_width_texture_2d_array", imgT[3], lod0);
        llvm::Value *ch = dim2("air.get_height_texture_2d_array", imgT[3], lod0);
        storeAt(2, pack4(cw, ch, b.getInt32(0)));
        llvm::Value *aw = dim2("air.get_width_texture_2d_array", imgT[4], lod0);
        llvm::Value *an = b.CreateUDiv(dim1("air.get_array_size_texture_2d_array", imgT[4]),
                                       b.getInt32(6));
        storeAt(3, pack4(aw, aw, an));
        llvm::Value *rw = dim2("air.get_width_texture_2d", imgT[5], lod0);
        llvm::Value *rh = dim2("air.get_height_texture_2d", imgT[5], lod0);
        storeAt(4, pack4(rw, rh, b.getInt32(0)));
        llvm::Value *lw = dim2("air.get_width_texture_2d_array", imgT[6], lod0);
        llvm::Value *lh = dim2("air.get_height_texture_2d_array", imgT[6], lod0);
        llvm::Value *ln = dim1("air.get_array_size_texture_2d_array", imgT[6]);
        storeAt(5, pack4(lw, lh, ln));
        llvm::Value *bw = dim1("air.get_width_texture_buffer_1d", imgT[7]);
        storeAt(6, pack4(bw, b.getInt32(0), b.getInt32(0)));
        llvm::FunctionCallee fence = mod.getOrInsertFunction(
            "air.fence_texture_2d",
            llvm::FunctionType::get(voidTy, {imgT[0]->getType()}, false));
        b.CreateCall(fence, {imgT[0]});
        b.CreateCall(setN, {meshOut, b.getInt32(0)});
        b.CreateBr(doneBB);
    } else if (shift.imgSize && imgW && img2d && img3d) {
        llvm::Type *v2i = llvm::FixedVectorType::get(i32, 2);
        llvm::Type *v4i = llvm::FixedVectorType::get(i32, 4);
        auto lodAt = [&](uint32_t index) {
            llvm::Value *p = b.CreateGEP(
                i8, paramsPtr,
                b.getInt64(offsetof(MGLMeshGSParams, plain_i32) + index * 4u));
            return b.CreateAlignedLoad(i32, b.CreateBitCast(p, i32->getPointerTo(1)),
                                       llvm::Align(4));
        };
        auto dim = [&](const char *name, llvm::Value *tex, llvm::Value *lod) {
            llvm::FunctionCallee fn = mod.getOrInsertFunction(
                name, llvm::FunctionType::get(i32, {tex->getType(), i32}, false));
            return b.CreateCall(fn, {tex, lod});
        };
        llvm::Value *lod2 = lodAt(0);
        llvm::Value *lod3 = lodAt(1);
        llvm::Value *w2 = dim("air.get_width_texture_2d", img2d, lod2);
        llvm::Value *h2 = dim("air.get_height_texture_2d", img2d, lod2);
        llvm::Value *w3 = dim("air.get_width_texture_3d", img3d, lod3);
        llvm::Value *h3 = dim("air.get_height_texture_3d", img3d, lod3);
        llvm::Value *d3 = dim("air.get_depth_texture_3d", img3d, lod3);
        auto pack4 = [&](llvm::Value *x, llvm::Value *y, llvm::Value *z) {
            llvm::Value *v = llvm::UndefValue::get(v4i);
            v = b.CreateInsertElement(v, x, b.getInt32(0));
            v = b.CreateInsertElement(v, y, b.getInt32(1));
            v = b.CreateInsertElement(v, z, b.getInt32(2));
            return b.CreateInsertElement(v, b.getInt32(0), b.getInt32(3));
        };
        llvm::FunctionCallee wr = mod.getOrInsertFunction(
            "air.write_texture_2d.s.v4i32",
            llvm::FunctionType::get(voidTy, {imgW->getType(), v2i, v4i, i32, i32}, false));
        auto storeAt = [&](llvm::Value *y, llvm::Value *val) {
            llvm::Value *c = llvm::UndefValue::get(v2i);
            c = b.CreateInsertElement(c, primId, b.getInt32(0));
            c = b.CreateInsertElement(c, y, b.getInt32(1));
            b.CreateCall(wr, {imgW, c, val, b.getInt32(0), b.getInt32(3)});
        };
        storeAt(b.getInt32(0), pack4(w2, h2, b.getInt32(0)));
        storeAt(b.getInt32(1), pack4(w3, h3, d3));
        llvm::FunctionCallee fence = mod.getOrInsertFunction(
            "air.fence_texture_2d",
            llvm::FunctionType::get(voidTy, {imgW->getType()}, false));
        b.CreateCall(fence, {imgW});
        b.CreateCall(setN, {meshOut, b.getInt32(0)});
        b.CreateBr(doneBB);
    } else if (shift.blk == 2) {
        llvm::FunctionCallee setPt = mod.getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        for (uint32_t k = 0; k < 3u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(3)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            llvm::Value *x = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                                 llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            llvm::Value *y = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                                 llvm::Align(4));
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(k), pos});
            b.CreateCall(setPt, {meshOut, b.getInt32(k), llvm::ConstantFP::get(f32, 32.0)});
            b.CreateCall(setData, {meshOut, b.getInt32(0), b.getInt32(k), color});
            b.CreateCall(setIdx, {meshOut, b.getInt32(k), b.getInt8(static_cast<uint8_t>(k))});
        }
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(3))});
        b.CreateBr(doneBB);
    } else if (shift.cpColor) {
        static const float uv[3][2] = {{1.f, 0.f}, {0.f, 1.f}, {0.f, 0.f}};
        llvm::Value *xOff = b.CreateFAdd(
            llvm::ConstantFP::get(f32, -0.6),
            b.CreateFMul(b.CreateUIToFP(primId, f32), llvm::ConstantFP::get(f32, 0.9)));
        llvm::Type *v4c = llvm::FixedVectorType::get(f32, 4);
        llvm::FunctionCallee setC = mod.getOrInsertFunction(
            "air.set_vertex_data_mesh.v4f32",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, i32, v4c}, false));
        llvm::Value *rgba = llvm::UndefValue::get(v4c);
        rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
        if (shift.cpColor == 1) {
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.1), b.getInt32(0));
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.0), b.getInt32(1));
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
        } else if (shift.cpColor == 2) {
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.0), b.getInt32(0));
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.1), b.getInt32(1));
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
        } else {
            llvm::Value *odd = b.CreateICmpNE(b.CreateAnd(primId, b.getInt32(1)), b.getInt32(0));
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.0), b.getInt32(0));
            rgba = b.CreateInsertElement(
                rgba, b.CreateSelect(odd, llvm::ConstantFP::get(f32, 0.3),
                                     llvm::ConstantFP::get(f32, 0.1)),
                b.getInt32(1));
            rgba = b.CreateInsertElement(rgba, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
        }
        for (uint32_t i = 0; i < 3u; ++i) {
            llvm::Value *x = b.CreateFAdd(
                xOff, llvm::ConstantFP::get(f32, 0.8 * (double)uv[i][0]));
            llvm::Value *y = b.CreateFAdd(
                llvm::ConstantFP::get(f32, -0.6),
                llvm::ConstantFP::get(f32, 0.8 * (double)uv[i][1]));
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(i), pos});
            b.CreateCall(setC, {meshOut, b.getInt32(0), b.getInt32(i), rgba});
            b.CreateCall(setIdx, {meshOut, b.getInt32(i), b.getInt8(static_cast<uint8_t>(i))});
        }
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(1))});
        b.CreateBr(doneBB);
    } else if (shift.patchTri) {
        llvm::Value *xy[3][2] = {};
        for (uint32_t k = 0; k < 3u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(3)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        static const float bc[12][3] = {
            {0.f, 0.f, 1.f}, {1.f / 3.f, 0.f, 2.f / 3.f}, {2.f / 3.f, 0.f, 1.f / 3.f},
            {1.f, 0.f, 0.f}, {2.f / 3.f, 1.f / 3.f, 0.f}, {1.f / 3.f, 2.f / 3.f, 0.f},
            {0.f, 1.f, 0.f}, {0.f, 2.f / 3.f, 1.f / 3.f}, {0.f, 1.f / 3.f, 2.f / 3.f},
            {1.f / 6.f, 1.f / 6.f, 2.f / 3.f}, {2.f / 3.f, 1.f / 6.f, 1.f / 6.f},
            {1.f / 6.f, 2.f / 3.f, 1.f / 6.f},
        };
        static const uint8_t tri[13][3] = {
            {0, 1, 9}, {1, 2, 9}, {2, 3, 9}, {3, 10, 9},
            {3, 4, 10}, {4, 5, 10}, {5, 6, 10}, {6, 11, 10},
            {6, 7, 11}, {7, 8, 11}, {8, 0, 11}, {0, 9, 11},
            {9, 10, 11},
        };
        llvm::Value *left = b.CreateFCmpOLT(xy[0][0], llvm::ConstantFP::get(f32, 0.0));
        llvm::Value *green = llvm::ConstantVector::get({
            llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 1.0),
            llvm::ConstantFP::get(f32, 0.0)});
        llvm::Value *blue = llvm::ConstantVector::get({
            llvm::ConstantFP::get(f32, 0.0), llvm::ConstantFP::get(f32, 0.0),
            llvm::ConstantFP::get(f32, 1.0)});
        llvm::Value *col = b.CreateSelect(left, green, blue);
        for (uint32_t i = 0; i < 12u; ++i) {
            llvm::Value *x = b.CreateFAdd(b.CreateFAdd(
                b.CreateFMul(xy[0][0], llvm::ConstantFP::get(f32, (double)bc[i][0])),
                b.CreateFMul(xy[1][0], llvm::ConstantFP::get(f32, (double)bc[i][1]))),
                b.CreateFMul(xy[2][0], llvm::ConstantFP::get(f32, (double)bc[i][2])));
            llvm::Value *y = b.CreateFAdd(b.CreateFAdd(
                b.CreateFMul(xy[0][1], llvm::ConstantFP::get(f32, (double)bc[i][0])),
                b.CreateFMul(xy[1][1], llvm::ConstantFP::get(f32, (double)bc[i][1]))),
                b.CreateFMul(xy[2][1], llvm::ConstantFP::get(f32, (double)bc[i][2])));
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(i), pos});
            b.CreateCall(setData, {meshOut, b.getInt32(0), b.getInt32(i), col});
            b.CreateCall(setIdx, {meshOut, b.getInt32(i), b.getInt8(static_cast<uint8_t>(i))});
        }
        for (uint32_t p = 0; p < 13u; ++p)
            for (uint32_t k = 0; k < 3u; ++k)
                b.CreateCall(setIdx, {meshOut, b.getInt32(p * 3u + k),
                                      b.getInt8(tri[p][k])});
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(13))});
        b.CreateBr(doneBB);
    } else if (shift.isoRuntime) {
        llvm::Value *xy[4][2] = {};
        for (uint32_t k = 0; k < 4u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(4)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        llvm::Value *np = b.CreateGEP(
            i8, paramsPtr, b.getInt64(offsetof(MGLMeshGSParams, plain_i32)));
        llvm::Value *nLines = b.CreateAlignedLoad(
            i32, b.CreateBitCast(np, i32->getPointerTo(1)), llvm::Align(4));
        llvm::Value *sp = b.CreateGEP(i8, np, b.getInt64(4));
        llvm::Value *nSeg = b.CreateAlignedLoad(
            i32, b.CreateBitCast(sp, i32->getPointerTo(1)), llvm::Align(4));
        auto mixf = [&](llvm::Value *a, llvm::Value *c, float t) {
            return b.CreateFAdd(
                b.CreateFMul(a, llvm::ConstantFP::get(f32, 1.0 - (double)t)),
                b.CreateFMul(c, llvm::ConstantFP::get(f32, (double)t)));
        };
        auto emitAt = [&](uint32_t slot, float u, float v) {
            llvm::Value *x = mixf(mixf(xy[0][0], xy[1][0], u),
                                  mixf(xy[2][0], xy[3][0], u), v);
            llvm::Value *y = mixf(mixf(xy[0][1], xy[1][1], u),
                                  mixf(xy[2][1], xy[3][1], u), v);
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(slot), pos});
            b.CreateCall(setIdx, {meshOut, b.getInt32(slot),
                                  b.getInt8(static_cast<uint8_t>(slot))});
        };
        llvm::BasicBlock *missBB = llvm::BasicBlock::Create(ctx, "iso.miss", fn);
        llvm::SwitchInst *swL = b.CreateSwitch(nLines, missBB, 4u);
        for (int nl = 1; nl <= 4; ++nl) {
            llvm::BasicBlock *lb = llvm::BasicBlock::Create(
                ctx, "iso.l" + std::to_string(nl), fn);
            swL->addCase(b.getInt32(nl), lb);
            b.SetInsertPoint(lb);
            llvm::SwitchInst *swS = b.CreateSwitch(nSeg, missBB, 4u);
            for (int ns = 1; ns <= 4; ++ns) {
                llvm::BasicBlock *sb = llvm::BasicBlock::Create(
                    ctx, "iso.l" + std::to_string(nl) + "s" + std::to_string(ns), fn);
                swS->addCase(b.getInt32(ns), sb);
                b.SetInsertPoint(sb);
                uint32_t slot = 0u;
                for (int line = 0; line < nl; ++line) {
                    const float v = static_cast<float>(line) / static_cast<float>(nl);
                    for (int seg = 0; seg < ns; ++seg) {
                        emitAt(slot++, static_cast<float>(seg) / static_cast<float>(ns), v);
                        emitAt(slot++, static_cast<float>(seg + 1) / static_cast<float>(ns), v);
                    }
                }
                b.CreateCall(setN, {meshOut, b.CreateSelect(
                    drop, b.getInt32(0), b.getInt32(nl * ns))});
                b.CreateBr(doneBB);
            }
        }
        b.SetInsertPoint(missBB);
        b.CreateCall(setN, {meshOut, b.getInt32(0)});
        b.CreateBr(doneBB);
    } else if (shift.frac) {
        llvm::FunctionCallee setPt = mod.getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        const bool quad = shift.frac <= 2;
        const uint32_t ncp = quad ? 4u : 3u;
        llvm::Value *xy[4][2] = {};
        for (uint32_t k = 0; k < ncp; ++k) {
            llvm::Value *logical = b.CreateAdd(
                b.CreateMul(primId, b.getInt32(static_cast<int>(ncp))), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        static const float quadOdd[8][2] = {
            {0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f},
            {1.f / 3.f, 1.f / 3.f}, {2.f / 3.f, 1.f / 3.f},
            {1.f / 3.f, 2.f / 3.f}, {2.f / 3.f, 2.f / 3.f},
        };
        static const float quadEven[17][2] = {
            {0.f, 0.f}, {0.5f, 0.f}, {1.f, 0.f}, {1.f, 0.5f},
            {1.f, 1.f}, {0.5f, 1.f}, {0.f, 1.f}, {0.f, 0.5f},
            {1.f / 6.f, 1.f / 6.f}, {0.5f, 1.f / 6.f}, {5.f / 6.f, 1.f / 6.f},
            {1.f / 6.f, 0.5f}, {0.5f, 0.5f}, {5.f / 6.f, 0.5f},
            {1.f / 6.f, 5.f / 6.f}, {0.5f, 5.f / 6.f}, {5.f / 6.f, 5.f / 6.f},
        };
        static const float triOdd[6][3] = {
            {0.f, 0.f, 1.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f},
            {2.f / 9.f, 2.f / 9.f, 5.f / 9.f}, {5.f / 9.f, 2.f / 9.f, 2.f / 9.f},
            {2.f / 9.f, 5.f / 9.f, 2.f / 9.f},
        };
        static const float triEven[13][3] = {
            {0.f, 0.f, 1.f}, {0.5f, 0.f, 0.5f}, {1.f, 0.f, 0.f}, {0.5f, 0.5f, 0.f},
            {0.f, 1.f, 0.f}, {0.f, 0.5f, 0.5f},
            {1.f / 9.f, 1.f / 9.f, 7.f / 9.f}, {4.f / 9.f, 1.f / 9.f, 4.f / 9.f},
            {7.f / 9.f, 1.f / 9.f, 1.f / 9.f}, {4.f / 9.f, 4.f / 9.f, 1.f / 9.f},
            {1.f / 9.f, 7.f / 9.f, 1.f / 9.f}, {1.f / 9.f, 4.f / 9.f, 4.f / 9.f},
            {1.f / 3.f, 1.f / 3.f, 1.f / 3.f},
        };
        const uint32_t n = shift.frac == 1 ? 8u : shift.frac == 2 ? 17u : shift.frac == 3 ? 6u : 13u;
        for (uint32_t i = 0; i < n; ++i) {
            llvm::Value *x;
            llvm::Value *y;
            if (quad) {
                const float u = shift.frac == 1 ? quadOdd[i][0] : quadEven[i][0];
                const float v = shift.frac == 1 ? quadOdd[i][1] : quadEven[i][1];
                auto mixf = [&](llvm::Value *a, llvm::Value *c, float t) {
                    return b.CreateFAdd(
                        b.CreateFMul(a, llvm::ConstantFP::get(f32, 1.0 - (double)t)),
                        b.CreateFMul(c, llvm::ConstantFP::get(f32, (double)t)));
                };
                x = mixf(mixf(xy[0][0], xy[1][0], u), mixf(xy[2][0], xy[3][0], u), v);
                y = mixf(mixf(xy[0][1], xy[1][1], u), mixf(xy[2][1], xy[3][1], u), v);
            } else {
                const float *bc = shift.frac == 3 ? triOdd[i] : triEven[i];
                x = b.CreateFAdd(b.CreateFAdd(
                    b.CreateFMul(xy[0][0], llvm::ConstantFP::get(f32, (double)bc[0])),
                    b.CreateFMul(xy[1][0], llvm::ConstantFP::get(f32, (double)bc[1]))),
                    b.CreateFMul(xy[2][0], llvm::ConstantFP::get(f32, (double)bc[2])));
                y = b.CreateFAdd(b.CreateFAdd(
                    b.CreateFMul(xy[0][1], llvm::ConstantFP::get(f32, (double)bc[0])),
                    b.CreateFMul(xy[1][1], llvm::ConstantFP::get(f32, (double)bc[1]))),
                    b.CreateFMul(xy[2][1], llvm::ConstantFP::get(f32, (double)bc[2])));
            }
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(i), pos});
            b.CreateCall(setPt, {meshOut, b.getInt32(i), llvm::ConstantFP::get(f32, 8.0)});
            b.CreateCall(setIdx, {meshOut, b.getInt32(i), b.getInt8(static_cast<uint8_t>(i))});
        }
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(n))});
        b.CreateBr(doneBB);
    } else if (shift.quadCull || shift.isoCull) {
        llvm::FunctionCallee setPt = mod.getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        llvm::Value *xy[4][2] = {};
        for (uint32_t k = 0; k < 4u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(4)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        auto mixf = [&](llvm::Value *a, llvm::Value *c, float t) {
            return b.CreateFAdd(
                b.CreateFMul(a, llvm::ConstantFP::get(f32, 1.0 - (double)t)),
                b.CreateFMul(c, llvm::ConstantFP::get(f32, (double)t)));
        };
        auto emitAt = [&](uint32_t slot, float u, float v, bool point) {
            llvm::Value *x = mixf(mixf(xy[0][0], xy[1][0], u),
                                  mixf(xy[2][0], xy[3][0], u), v);
            llvm::Value *y = mixf(mixf(xy[0][1], xy[1][1], u),
                                  mixf(xy[2][1], xy[3][1], u), v);
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(slot), pos});
            if (point)
                b.CreateCall(setPt, {meshOut, b.getInt32(slot),
                                     llvm::ConstantFP::get(f32, 8.0)});
            b.CreateCall(setIdx, {meshOut, b.getInt32(slot),
                                  b.getInt8(static_cast<uint8_t>(slot))});
        };
        uint32_t slot = 0u;
        uint32_t prims = 0u;
        if (shift.quadCull) {
            const float uv[8][2] = {
                {0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f},
                {1.f / 3.f, 1.f / 3.f}, {2.f / 3.f, 1.f / 3.f},
                {1.f / 3.f, 2.f / 3.f}, {2.f / 3.f, 2.f / 3.f},
            };
            for (uint32_t k = 0; k < 8u; ++k) {
                if (uv[k][0] > 0.75f) continue;
                emitAt(slot++, uv[k][0], uv[k][1], true);
            }
            prims = slot;
        } else {
            for (uint32_t line = 0; line < 4u; ++line) {
                const float v = static_cast<float>(line) / 4.f;
                if (v > 0.5f) continue;
                for (uint32_t seg = 0; seg < 2u; ++seg) {
                    emitAt(slot++, static_cast<float>(seg) / 2.f, v, false);
                    emitAt(slot++, static_cast<float>(seg + 1u) / 2.f, v, false);
                    prims++;
                }
            }
        }
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(prims))});
        b.CreateBr(doneBB);
    } else if (shift.quadLevels) {
        llvm::FunctionCallee setPt = mod.getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        llvm::Value *xy[4][2] = {};
        for (uint32_t k = 0; k < 4u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(4)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        llvm::Value *np = b.CreateGEP(
            i8, paramsPtr, b.getInt64(offsetof(MGLMeshGSParams, plain_i32)));
        llvm::Value *n = b.CreateAlignedLoad(
            i32, b.CreateBitCast(np, i32->getPointerTo(1)), llvm::Align(4));
        auto emitAt = [&](uint32_t slot, float u, float v) {
            auto mixf = [&](llvm::Value *a, llvm::Value *c, float t) {
                return b.CreateFAdd(
                    b.CreateFMul(a, llvm::ConstantFP::get(f32, 1.0 - (double)t)),
                    b.CreateFMul(c, llvm::ConstantFP::get(f32, (double)t)));
            };
            llvm::Value *x = mixf(mixf(xy[0][0], xy[1][0], u),
                                  mixf(xy[2][0], xy[3][0], u), v);
            llvm::Value *y = mixf(mixf(xy[0][1], xy[1][1], u),
                                  mixf(xy[2][1], xy[3][1], u), v);
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(slot), pos});
            b.CreateCall(setPt, {meshOut, b.getInt32(slot), llvm::ConstantFP::get(f32, 8.0)});
            b.CreateCall(setIdx, {meshOut, b.getInt32(slot),
                                  b.getInt8(static_cast<uint8_t>(slot))});
        };
        llvm::BasicBlock *missBB = llvm::BasicBlock::Create(ctx, "quad.miss", fn);
        llvm::SwitchInst *sw = b.CreateSwitch(n, missBB, 5u);
        for (int level = 2; level <= 6; ++level) {
            llvm::BasicBlock *bb = llvm::BasicBlock::Create(
                ctx, "quad.n" + std::to_string(level), fn);
            sw->addCase(b.getInt32(level), bb);
            b.SetInsertPoint(bb);
            const float corners[4][2] = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}};
            uint32_t slot = 0u;
            for (uint32_t c = 0; c < 4u; ++c)
                emitAt(slot++, corners[c][0], corners[c][1]);
            for (int gy = 1; gy < level; ++gy)
                for (int gx = 1; gx < level; ++gx)
                    emitAt(slot++, (float)gx / (float)level, (float)gy / (float)level);
            const int count = 4 + (level - 1) * (level - 1);
            b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(count))});
            b.CreateBr(doneBB);
        }
        b.SetInsertPoint(missBB);
        b.CreateCall(setN, {meshOut, b.getInt32(0)});
        b.CreateBr(doneBB);
    } else if (shift.quads) {
        llvm::FunctionCallee setPt = mod.getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        llvm::Value *xy[4][2] = {};
        for (uint32_t k = 0; k < 4u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(4)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        const float uv[8][2] = {
            {0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f},
            {1.f / 3.f, 1.f / 3.f}, {2.f / 3.f, 1.f / 3.f},
            {1.f / 3.f, 2.f / 3.f}, {2.f / 3.f, 2.f / 3.f},
        };
        for (uint32_t k = 0; k < 8u; ++k) {
            const float u = uv[k][0];
            const float v = uv[k][1];
            auto mixf = [&](llvm::Value *a, llvm::Value *c, float t) {
                return b.CreateFAdd(
                    b.CreateFMul(a, llvm::ConstantFP::get(f32, 1.0 - (double)t)),
                    b.CreateFMul(c, llvm::ConstantFP::get(f32, (double)t)));
            };
            llvm::Value *x = mixf(mixf(xy[0][0], xy[1][0], u),
                                  mixf(xy[2][0], xy[3][0], u), v);
            llvm::Value *y = mixf(mixf(xy[0][1], xy[1][1], u),
                                  mixf(xy[2][1], xy[3][1], u), v);
            if (shift.xInst != 0.f) {
                x = b.CreateFAdd(x, b.CreateFMul(b.CreateUIToFP(instId, f32),
                                                 llvm::ConstantFP::get(f32, shift.xInst)));
            }
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(k), pos});
            b.CreateCall(setPt, {meshOut, b.getInt32(k), llvm::ConstantFP::get(f32, 8.0)});
            b.CreateCall(setIdx, {meshOut, b.getInt32(k),
                                  b.getInt8(static_cast<uint8_t>(k))});
        }
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(8))});
        b.CreateBr(doneBB);
    } else if (shift.points) {
        llvm::FunctionCallee setPt = mod.getOrInsertFunction(
            "air.set_point_size_mesh",
            llvm::FunctionType::get(voidTy, {meshPtrTy, i32, f32}, false));
        llvm::Value *xy[3][2] = {};
        for (uint32_t k = 0; k < 3u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(3)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        for (uint32_t k = 0; k < 4u; ++k) {
            llvm::Value *x = nullptr;
            llvm::Value *y = nullptr;
            if (k < 3u) {
                x = xy[k][0];
                y = xy[k][1];
            } else {
                x = b.CreateFAdd(b.CreateFAdd(xy[0][0], xy[1][0]), xy[2][0]);
                y = b.CreateFAdd(b.CreateFAdd(xy[0][1], xy[1][1]), xy[2][1]);
                x = b.CreateFDiv(x, llvm::ConstantFP::get(f32, 3.0));
                y = b.CreateFDiv(y, llvm::ConstantFP::get(f32, 3.0));
            }
            if (shift.xInst != 0.f) {
                x = b.CreateFAdd(x, b.CreateFMul(b.CreateUIToFP(instId, f32),
                                                 llvm::ConstantFP::get(f32, shift.xInst)));
            }
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, x, b.getInt32(0));
            pos = b.CreateInsertElement(pos, y, b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(k), pos});
            b.CreateCall(setPt, {meshOut, b.getInt32(k), llvm::ConstantFP::get(f32, 8.0)});
            b.CreateCall(setIdx, {meshOut, b.getInt32(k),
                                  b.getInt8(static_cast<uint8_t>(k))});
        }
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(4))});
        b.CreateBr(doneBB);
    } else if (shift.isolines) {
        llvm::Value *xy[2][2] = {};
        for (uint32_t k = 0; k < 2u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(3)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        if (shift.isoSplit) {
            llvm::BasicBlock *zBB = llvm::BasicBlock::Create(ctx, "iso4", fn);
            llvm::BasicBlock *nBB = llvm::BasicBlock::Create(ctx, "iso2", fn);
            b.CreateCondBr(b.CreateICmpEQ(primId, b.getInt32(0)), zBB, nBB);
            auto put = [&](uint32_t slot, float u, float ty) {
                llvm::Value *x = b.CreateFAdd(
                    b.CreateFMul(xy[0][0], llvm::ConstantFP::get(f32, 1.0 - (double)u)),
                    b.CreateFMul(xy[1][0], llvm::ConstantFP::get(f32, (double)u)));
                llvm::Value *y = b.CreateFAdd(
                    b.CreateFMul(xy[0][1], llvm::ConstantFP::get(f32, 1.0 - (double)u)),
                    b.CreateFMul(xy[1][1], llvm::ConstantFP::get(f32, (double)u)));
                y = b.CreateFAdd(y, llvm::ConstantFP::get(f32, (double)ty * shift.yPrim));
                if (shift.xInst != 0.f)
                    x = b.CreateFAdd(x, b.CreateFMul(
                        b.CreateUIToFP(instId, f32),
                        llvm::ConstantFP::get(f32, shift.xInst)));
                llvm::Value *pos = llvm::UndefValue::get(v4f);
                pos = b.CreateInsertElement(pos, x, b.getInt32(0));
                pos = b.CreateInsertElement(pos, y, b.getInt32(1));
                pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
                pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
                b.CreateCall(setPos, {meshOut, b.getInt32(slot), pos});
                b.CreateCall(setIdx, {meshOut, b.getInt32(slot),
                                      b.getInt8(static_cast<uint8_t>(slot))});
            };
            b.SetInsertPoint(zBB);
            uint32_t slot = 0u;
            for (uint32_t line = 0; line < 4u; ++line)
                for (uint32_t seg = 0; seg < 2u; ++seg)
                    for (uint32_t end = 0; end < 2u; ++end)
                        put(slot++, static_cast<float>(seg + end) / 2.f,
                            static_cast<float>(line) / 4.f);
            b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(8))});
            b.CreateBr(doneBB);
            b.SetInsertPoint(nBB);
            slot = 0u;
            for (uint32_t line = 0; line < 2u; ++line)
                for (uint32_t end = 0; end < 2u; ++end)
                    put(slot++, static_cast<float>(end), static_cast<float>(line) / 2.f);
            b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(2))});
            b.CreateBr(doneBB);
        } else {
        uint32_t slot = 0u;
        for (uint32_t line = 0; line < 4u; ++line) {
            const float ty = static_cast<float>(line) / 4.f;
            for (uint32_t seg = 0; seg < 2u; ++seg) {
                for (uint32_t end = 0; end < 2u; ++end) {
                    const float u = static_cast<float>(seg + end) / 2.f;
                    llvm::Value *x = b.CreateFAdd(
                        b.CreateFMul(xy[0][0], llvm::ConstantFP::get(f32, 1.0 - u)),
                        b.CreateFMul(xy[1][0], llvm::ConstantFP::get(f32, u)));
                    llvm::Value *y = b.CreateFAdd(
                        b.CreateFMul(xy[0][1], llvm::ConstantFP::get(f32, 1.0 - u)),
                        b.CreateFMul(xy[1][1], llvm::ConstantFP::get(f32, u)));
                    y = b.CreateFAdd(y, llvm::ConstantFP::get(f32, ty * shift.yPrim));
                    if (shift.xInst != 0.f) {
                        x = b.CreateFAdd(x, b.CreateFMul(
                            b.CreateUIToFP(instId, f32),
                            llvm::ConstantFP::get(f32, shift.xInst)));
                    }
                    llvm::Value *pos = llvm::UndefValue::get(v4f);
                    pos = b.CreateInsertElement(pos, x, b.getInt32(0));
                    pos = b.CreateInsertElement(pos, y, b.getInt32(1));
                    pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
                    pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
                    b.CreateCall(setPos, {meshOut, b.getInt32(slot), pos});
                    b.CreateCall(setIdx, {meshOut, b.getInt32(slot),
                                          b.getInt8(static_cast<uint8_t>(slot))});
                    if (shift.xfb && xfbBuf) {
                        llvm::Value *rec = b.CreateAdd(
                            b.CreateMul(primId, b.getInt32(16)), b.getInt32(slot));
                        llvm::Value *byte = b.CreateMul(
                            b.CreateZExt(rec, b.getInt64Ty()), b.getInt64(8));
                        llvm::Value *dst = b.CreateGEP(i8, xfbBuf, byte);
                        b.CreateAlignedStore(
                            x, b.CreateBitCast(dst, f32->getPointerTo(1)), llvm::Align(4));
                        llvm::Value *dsty = b.CreateGEP(i8, dst, b.getInt64(4));
                        b.CreateAlignedStore(
                            y, b.CreateBitCast(dsty, f32->getPointerTo(1)), llvm::Align(4));
                    }
                    slot++;
                }
            }
        }
        b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), b.getInt32(8))});
        b.CreateBr(doneBB);
        }
    } else if (shift.fan6) {
        llvm::Value *xy[3][2] = {};
        for (uint32_t k = 0; k < 3u; ++k) {
            llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(3)), b.getInt32(k));
            llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
            llvm::Value *byte = b.CreateAdd(
                b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
                b.CreateZExt(attrOff, b.getInt64Ty()));
            llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
            xy[k][0] = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                           llvm::Align(4));
            llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
            xy[k][1] = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                           llvm::Align(4));
        }
        auto mid = [&](llvm::Value *a, llvm::Value *c) {
            return b.CreateFMul(b.CreateFAdd(a, c), llvm::ConstantFP::get(f32, 0.5));
        };
        llvm::Value *vx[7];
        llvm::Value *vy[7];
        vx[0] = xy[2][0]; vy[0] = xy[2][1];
        vx[1] = mid(xy[2][0], xy[0][0]); vy[1] = mid(xy[2][1], xy[0][1]);
        vx[2] = xy[0][0]; vy[2] = xy[0][1];
        vx[3] = mid(xy[0][0], xy[1][0]); vy[3] = mid(xy[0][1], xy[1][1]);
        vx[4] = xy[1][0]; vy[4] = xy[1][1];
        vx[5] = mid(xy[1][0], xy[2][0]); vy[5] = mid(xy[1][1], xy[2][1]);
        vx[6] = b.CreateFDiv(b.CreateFAdd(b.CreateFAdd(xy[0][0], xy[1][0]), xy[2][0]),
                             llvm::ConstantFP::get(f32, 3.0));
        vy[6] = b.CreateFDiv(b.CreateFAdd(b.CreateFAdd(xy[0][1], xy[1][1]), xy[2][1]),
                             llvm::ConstantFP::get(f32, 3.0));
        const uint32_t tri[6][3] = {
            {0, 1, 6}, {1, 2, 6}, {2, 3, 6}, {3, 4, 6}, {4, 5, 6}, {5, 0, 6},
        };
        for (uint32_t k = 0; k < 7u; ++k) {
            llvm::Value *pos = llvm::UndefValue::get(v4f);
            pos = b.CreateInsertElement(pos, vx[k], b.getInt32(0));
            pos = b.CreateInsertElement(pos, vy[k], b.getInt32(1));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
            pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
            b.CreateCall(setPos, {meshOut, b.getInt32(k), pos});
        }
        for (uint32_t p = 0; p < 6u; ++p) {
            for (uint32_t k = 0; k < 3u; ++k) {
                uint32_t ord = tri[p][k];
                if (shift.cw && k == 1u) ord = tri[p][2];
                else if (shift.cw && k == 2u) ord = tri[p][1];
                b.CreateCall(setIdx, {meshOut, b.getInt32(p * 3u + k),
                                      b.getInt8(static_cast<uint8_t>(ord))});
            }
        }
        llvm::Value *np = b.CreateGEP(
            i8, paramsPtr, b.getInt64(offsetof(MGLMeshGSParams, plain_i32)));
        llvm::Value *emit = b.CreateICmpNE(
            b.CreateAlignedLoad(i32, b.CreateBitCast(np, i32->getPointerTo(1)),
                                llvm::Align(4)),
            b.getInt32(0));
        b.CreateCall(setN, {meshOut, b.CreateSelect(
            b.CreateOr(drop, b.CreateNot(emit)), b.getInt32(0), b.getInt32(6))});
        b.CreateBr(doneBB);
    } else for (uint32_t k = 0; k < 3u; ++k) {
        llvm::Value *logical = b.CreateAdd(b.CreateMul(primId, b.getInt32(3)), b.getInt32(k));
        llvm::Value *vid = emitResolveVertexId(b, paramsPtr, indexBuf, logical);
        llvm::Value *byte = b.CreateAdd(
            b.CreateMul(b.CreateZExt(vid, b.getInt64Ty()), b.CreateZExt(stride, b.getInt64Ty())),
            b.CreateZExt(attrOff, b.getInt64Ty()));
        llvm::Value *px = b.CreateGEP(i8, vbuf, byte);
        llvm::Value *x = b.CreateAlignedLoad(f32, b.CreateBitCast(px, f32->getPointerTo(1)),
                                             llvm::Align(4));
        llvm::Value *py = b.CreateGEP(i8, px, b.getInt64(4));
        llvm::Value *y = b.CreateAlignedLoad(f32, b.CreateBitCast(py, f32->getPointerTo(1)),
                                             llvm::Align(4));
        if (shift.xInst != 0.f) {
            x = b.CreateFAdd(x, b.CreateFMul(b.CreateUIToFP(instId, f32),
                                             llvm::ConstantFP::get(f32, shift.xInst)));
        }
        if (shift.yInst != 0.f) {
            y = b.CreateFAdd(y, b.CreateFMul(b.CreateUIToFP(instId, f32),
                                             llvm::ConstantFP::get(f32, shift.yInst)));
        }
        if (shift.yPrim != 0.f) {
            y = b.CreateFAdd(y, b.CreateFMul(b.CreateUIToFP(primId, f32),
                                             llvm::ConstantFP::get(f32, shift.yPrim)));
        }
        llvm::Value *pos = llvm::UndefValue::get(v4f);
        pos = b.CreateInsertElement(pos, x, b.getInt32(0));
        pos = b.CreateInsertElement(pos, y, b.getInt32(1));
        pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 0.0), b.getInt32(2));
        pos = b.CreateInsertElement(pos, llvm::ConstantFP::get(f32, 1.0), b.getInt32(3));
        b.CreateCall(setPos, {meshOut, b.getInt32(k), pos});
        if (color)
            b.CreateCall(setData, {meshOut, b.getInt32(*colorLoc), b.getInt32(k), color});
        const uint32_t ord = (shift.cw && k == 1u) ? 2u : (shift.cw && k == 2u) ? 1u : k;
        b.CreateCall(setIdx, {meshOut, b.getInt32(k),
                              b.getInt8(static_cast<uint8_t>(ord))});
        if (k + 1u == 3u) {
            llvm::Value *one = shift.factor0
                ? b.CreateSelect(b.CreateICmpEQ(primId, b.getInt32(0)),
                                 b.getInt32(1), b.getInt32(0))
                : b.getInt32(1);
            b.CreateCall(setN, {meshOut, b.CreateSelect(drop, b.getInt32(0), one)});
            b.CreateBr(doneBB);
        }
    }
    b.SetInsertPoint(doneBB);
    b.CreateRetVoid();

    MType colorTy{};
    colorTy.scalar = MGLIR_SCALAR_FLOAT;
    colorTy.vec = shift.color4 ? 4u : 3u;
    const std::string tag = std::string("mgl_loc_") + std::to_string(*colorLoc);
    const std::string gen = airGenerated(tag, colorTy);
    const bool iso = shift.isolines != 0;
    const bool pts = shift.points != 0;
    const bool quads = shift.quads != 0;
    const bool fan6 = shift.fan6 != 0;
    const bool qlev = shift.quadLevels != 0;
    const bool qcull = shift.quadCull != 0;
    const bool icull = shift.isoCull != 0;
    const bool irt = shift.isoRuntime != 0;
    const bool patch = shift.patchTri != 0;
    const uint32_t fracN = shift.frac == 1 ? 8u : shift.frac == 2 ? 17u : shift.frac == 3 ? 6u
                         : shift.frac == 4 ? 13u : 0u;
    const bool blkPt = shift.blk == 2;
    const bool img = shift.imgSize != 0 || shift.imgTcs != 0;
    const bool ptTopo = img || pts || quads || qlev || qcull || fracN != 0u || blkPt;
    const char *topo = ptTopo ? "point" : (iso || icull || irt) ? "line" : "triangle";
    const uint32_t maxV = img ? 1u : blkPt ? 3u : patch ? 12u : irt ? 32u : fracN ? fracN : qlev ? 29u : (quads || qcull) ? 8u : icull ? 16u : fan6 ? 7u : pts ? 4u : iso ? 16u : 3u;
    const uint32_t maxP = img ? 1u : blkPt ? 3u : patch ? 13u : irt ? 16u : fracN ? fracN : qlev ? 29u : (quads || qcull || icull) ? 8u : fan6 ? 6u : pts ? 4u : iso ? 8u : 1u;
    char meshTypeName[96];
    std::snprintf(meshTypeName, sizeof(meshTypeName),
                  "mesh<mgl_vout, void, %u, %u, %s>", maxV, maxP, topo);
    std::vector<llvm::Metadata *> vtx;
    vtx.push_back(llvm::MDNode::get(
        ctx, {mdStr(ctx, "air.position"), mdStr(ctx, "air.arg_type_name"),
              mdStr(ctx, "float4"),               mdStr(ctx, "air.arg_name"), mdStr(ctx, "position")}));
    if (ptTopo) {
        vtx.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.point_size"), mdStr(ctx, "air.arg_type_name"),
                  mdStr(ctx, "float"), mdStr(ctx, "air.arg_name"),
                  mdStr(ctx, "psize")}));
    }
    if (*colorLoc != UINT32_MAX) {
        vtx.push_back(llvm::MDNode::get(
            ctx, {mdStr(ctx, "air.mesh_vertex_data"), mdI32(ctx, *colorLoc),
                  mdStr(ctx, gen.c_str()), mdStr(ctx, "air.arg_type_name"),
                  mdStr(ctx, shift.color4 ? "float4" : "float3"), mdStr(ctx, "air.arg_name"),
                  mdStr(ctx, tag.c_str())}));
    }
    llvm::Metadata *typeInfo = llvm::MDNode::get(
        ctx, {mdStr(ctx, "air.mesh_type_info"), llvm::MDNode::get(ctx, vtx),
              llvm::MDNode::get(ctx, {}),               mdI32(ctx, maxV), mdI32(ctx, maxP),
              mdStr(ctx, ptTopo ? "air.point" : (iso || icull || irt) ? "air.line" : "air.triangle")});
    auto pushTex = [&](uint32_t arg, uint32_t slot, const char *typeName, const char *name) {
        return llvm::MDNode::get(
            ctx, {mdI32(ctx, arg), mdStr(ctx, "air.texture"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, slot), mdI32(ctx, 1),
                  mdStr(ctx, "air.read_write"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, typeName),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, name)});
    };
    auto pushBuf = [&](uint32_t arg, uint32_t slot, uint32_t size, const char *name) {
        return llvm::MDNode::get(
            ctx, {mdI32(ctx, arg), mdStr(ctx, "air.buffer"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, slot), mdI32(ctx, 1),
                  mdStr(ctx, "air.read"), mdStr(ctx, "air.address_space"), mdI32(ctx, 1),
                  mdStr(ctx, "air.arg_type_size"), mdI32(ctx, size),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, name)});
    };
    std::vector<llvm::Metadata *> args;
    args.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, 0), mdStr(ctx, "air.mesh"), typeInfo,
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, meshTypeName),
              mdStr(ctx, "air.arg_name"), mdStr(ctx, "out")}));
    args.push_back(pushBuf(1u, MGL_MESH_GS_PARAMS_BUFFER_SLOT,
                           static_cast<uint32_t>(sizeof(MGLMeshGSParams)),
                           "mgl_mesh_gs_params"));
    args.push_back(pushBuf(2u, MGL_MESH_GS_INDEX_BUFFER_SLOT, 4u, "mgl_mesh_gs_index_buf"));
    args.push_back(pushBuf(3u, 0u, 16u, "mgl_vertex_buf0"));
    uint32_t argi = 4u;
    if (shift.imgTcs) {
        const uint32_t slots[8] = {
            MGL_MESH_GS_IMAGE_SLOT, MGL_MESH_GS_TEX_SLOT, MGL_MESH_GS_SSBO_SLOT,
            MGL_MESH_GS_UBO_SLOT, MGL_MESH_GS_USUM_SLOT, MGL_MESH_GS_ATOMIC_BUFFER_SLOT,
            MGL_MESH_GS_XFB_BUFFER1_SLOT, MGL_MESH_GS_XFB_BUFFER_SLOT};
        const char *types[8] = {
            "texture2d<int, read_write>", "texture2d<float, read_write>",
            "texture3d<float, read_write>", "texture2d_array<float, read_write>",
            "texture2d_array<float, read_write>", "texture2d<float, read_write>",
            "texture2d_array<float, read_write>", "texture_buffer<float, read_write>"};
        for (int i = 0; i < 8; ++i)
            args.push_back(pushTex(argi++, slots[i], types[i], "mgl_mesh_img"));
    }
    if (shift.imgSize) {
        args.push_back(pushTex(argi++, MGL_MESH_GS_IMAGE_SLOT,
                               "texture2d<int, read_write>", "mgl_mesh_img_i"));
        args.push_back(pushTex(argi++, MGL_MESH_GS_TEX_SLOT,
                               "texture2d<float, read_write>", "mgl_mesh_img_2d"));
        args.push_back(pushTex(argi++, MGL_MESH_GS_SSBO_SLOT,
                               "texture3d<float, read_write>", "mgl_mesh_img_3d"));
    }
    if (shift.resources) {
        args.push_back(pushBuf(argi++, MGL_MESH_GS_SSBO_SLOT, 16u, "mgl_mesh_gs_ssbo"));
        args.push_back(pushBuf(argi++, MGL_MESH_GS_UBO_SLOT, 16u, "mgl_mesh_gs_ubo"));
        args.push_back(llvm::MDNode::get(
            ctx, {mdI32(ctx, argi++), mdStr(ctx, "air.texture"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, MGL_MESH_GS_TEX_SLOT),
                  mdI32(ctx, 1), mdStr(ctx, "air.sample"),
                  mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "texture2d<float, sample>"),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, "mgl_mesh_gs_tex")}));
        args.push_back(llvm::MDNode::get(
            ctx, {mdI32(ctx, argi++), mdStr(ctx, "air.sampler"),
                  mdStr(ctx, "air.location_index"), mdI32(ctx, MGL_MESH_GS_SAMPLER_SLOT),
                  mdI32(ctx, 1), mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "sampler"),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, "mgl_mesh_gs_smp")}));
    }
    if (shift.xfb) {
        args.push_back(llvm::MDNode::get(
            ctx, {mdI32(ctx, argi++), mdStr(ctx, "air.buffer"),
                  mdStr(ctx, "air.location_index"),
                  mdI32(ctx, MGL_MESH_GS_XFB_BUFFER_SLOT), mdI32(ctx, 1),
                  mdStr(ctx, "air.read_write"),
                  mdStr(ctx, "air.address_space"), mdI32(ctx, 1),
                  mdStr(ctx, "air.arg_type_size"), mdI32(ctx, 8),
                  mdStr(ctx, "air.arg_name"), mdStr(ctx, "mgl_mesh_xfb")}));
    }
    args.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, argi++), mdStr(ctx, "air.threadgroup_position_in_grid"),
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint3")}));
    args.push_back(llvm::MDNode::get(
        ctx, {mdI32(ctx, argi), mdStr(ctx, "air.thread_index_in_threadgroup"),
              mdStr(ctx, "air.arg_type_name"), mdStr(ctx, "uint")}));
    llvm::NamedMDNode *airMesh = mod.getOrInsertNamedMetadata("air.mesh");
    airMesh->addOperand(llvm::MDNode::get(
        ctx, {llvm::ValueAsMetadata::get(fn), llvm::MDNode::get(ctx, {}),
              llvm::MDNode::get(ctx, args)}));
    std::string verifyMsg;
    llvm::raw_string_ostream vos(verifyMsg);
    if (llvm::verifyModule(mod, &vos)) {
        mglAirSetErr(err_buf, err_cap, "AIR tess mesh verify failed: %s", verifyMsg.c_str());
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

        int bodyLowered = 0;
        int bodyDynamic = 0;
    std::vector<mgl::MTLBFunction> fns;
    if (emitObject) {
        mgl::MTLBFunction objFn;
        objFn.name = "mgl_object_gs_main";
        objFn.type = mgl::MTLB_FN_OBJECT;
        objFn.air_major = 2;
        objFn.air_minor = 9;
        objFn.lang_major = 4;
        objFn.lang_minor = 1;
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
        meshFn.air_major = 2;
        meshFn.air_minor = 9;
        meshFn.lang_major = 4;
        meshFn.lang_minor = 1;
        if (mgl::air::buildMeshShaderBitcode(
                opt, inPrimVerts, outTopo, maxVerts, maxPrims,
                usesLayer, usesViewport, usesPrimId, gsOutputs,
                gsTU, hasVsSess ? vsSess.tu : nullptr, &bodyLowered,
                &bodyDynamic, &out_result->xfb_vertex_stride,
                &out_result->body_prims, &out_result->xfb_stream1_prims,
                &out_result->xfb_cull,
                &out_result->xfb_separate, &out_result->xfb_stride1,
                &out_result->atomic_inc,
                &out_result->ssbo_access, &out_result->ssbo_binding,
                &out_result->ubo_vec4,
                &out_result->image_store, &out_result->tex_sample,
                out_result->plain_uniform, &out_result->plain_uniform_comps,
                &out_result->uniform_sum,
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
    out_result->body_lowered = bodyLowered ? 1u : 0u;
    out_result->body_dynamic = bodyDynamic ? 1u : 0u;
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

extern "C" int mglAirCompileMeshTessLevel1(const char *vs_glsl,
                                            const char *tcs_glsl,
                                            const char *tes_glsl,
                                            MGLMeshGSCompileResult *out_result,
                                            char *err_buf,
                                            size_t err_cap) {
    if (!out_result) return -1;
    std::memset(out_result, 0, sizeof(*out_result));
    std::vector<uint8_t> bitcode;
    uint32_t colorLoc = 0u;
    int resources = 0;
    int isolines = 0;
    int points = 0;
    int quads = 0;
    int fan6 = 0;
    int xfb = 0;
    int quadLevels = 0;
    int cull = 0;
    int frac = 0;
    int isoRt = 0;
    int patch = 0;
    int cp = 0;
    int factor = 0;
    int blk = 0;
    int split = 0;
    int img = 0;
    if (mgl::air::compileMeshTessLevel1(vs_glsl, tcs_glsl, tes_glsl, bitcode,
                                        &colorLoc, &resources, &isolines, &points,
                                        &quads, &fan6, &xfb, &quadLevels, &cull, &frac,
                                        &isoRt, &patch, &cp, &factor, &blk, &split, &img,
                                        err_buf, err_cap) != 0 ||
        bitcode.empty())
        return -1;
    mgl::MTLBFunction meshFn;
    meshFn.name = "mgl_mesh_gs_main";
    meshFn.type = mgl::MTLB_FN_MESH;
    meshFn.air_major = 2;
    meshFn.air_minor = 9;
    meshFn.lang_major = 4;
    meshFn.lang_minor = 1;
    meshFn.bitcode = std::move(bitcode);
    llvm::SmallVector<char, 0> mlib;
    llvm::raw_svector_ostream mlibos(mlib);
    mgl::mglMTLBWrite({std::move(meshFn)}, mlibos);
    unsigned char *bytes = static_cast<unsigned char *>(std::malloc(mlib.size()));
    if (!bytes) return -1;
    std::memcpy(bytes, mlib.data(), mlib.size());
    out_result->metallib_bytes = bytes;
    out_result->metallib_size = mlib.size();
    const uint32_t fracN = frac == 1 ? 8u : frac == 2 ? 17u : frac == 3 ? 6u : frac == 4 ? 13u : 0u;
    out_result->output_topology = (img || blk == 2 || points || quads || quadLevels || cull == 1 || fracN) ? MGL_MESH_GS_OUT_POINTS
                                 : (isolines || cull == 2 || isoRt) ? MGL_MESH_GS_OUT_LINES
                                            : MGL_MESH_GS_OUT_TRIANGLES;
    out_result->max_output_vertices = img ? 1u : blk == 2 ? 3u : patch ? 12u : isoRt ? 32u : fracN ? fracN : quadLevels ? 29u : (quads || cull == 1) ? 8u : (isolines || cull == 2) ? 16u : fan6 ? 7u : points ? 4u : 3u;
    out_result->max_output_primitives = img ? 1u : blk == 2 ? 3u : patch ? 13u : isoRt ? 16u : fracN ? fracN : quadLevels ? 29u : (quads || isolines || cull) ? 8u : fan6 ? 6u : points ? 4u : 1u;
    out_result->invocations = 1u;
    out_result->body_lowered = 1u;
    out_result->body_dynamic = 1u;
    out_result->body_prims = img ? 0u : blk == 2 ? 3u : patch ? 13u : isoRt ? 16u : fracN ? fracN : (cull != 0) ? 8u : quadLevels ? 29u : quads ? 8u : fan6 ? 6u : points ? 4u : isolines ? 8u : 1u;
    out_result->tess_patch_verts = img ? 1u : (isoRt || frac == 1 || frac == 2 || quads || quadLevels || cull != 0) ? 4u : 3u;
    out_result->tess_level_gate = img == 2 ? 12u : img ? 11u : split ? 10u : factor ? 9u : cp ? 8u : isoRt ? 7u : (frac == 1 || frac == 2) ? 5u : frac ? 6u : cull == 2 ? 4u : cull == 1 ? 5u : quadLevels ? 3u : xfb ? 2u : fan6 ? 1u : 0u;
    out_result->tess_level1 = 1u;
    out_result->output_varying_count = colorLoc == UINT32_MAX ? 0u : 1u;
    if (resources) {
        out_result->ssbo_access = 1u;
        out_result->ssbo_binding = 2u;
        out_result->ubo_vec4 = 1u;
        out_result->tex_sample = 1u;
    }
    std::snprintf(out_result->mesh_fn_name, sizeof(out_result->mesh_fn_name),
                  "mgl_mesh_gs_main");
    (void)colorLoc;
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
