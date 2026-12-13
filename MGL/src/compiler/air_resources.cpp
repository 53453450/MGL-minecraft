/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * air_resources.cpp
 * Phase 6.1 — UBO/SSBO/buffer load-store, varValue, block member chains,
 * imageLoad/Store/Atomic, texelFetch, atomicCounter, SSBO atomics, and
 * array.length() extracted from mgl_air_backend.cpp.
 */

#include "mgl_air_backend_internal.h"
#include "mgl_glsl_ast.h"
#include "mgl_ir.h"
#include "mgl_air_codegen.h"
#include "mgl_buffer_layout.h"
#include "mgl_env_flags.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "llvm/IR/Intrinsics.h"

namespace mgl::air {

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

/* Peel to the IMAGE element type of a (possibly array) image uniform. */
const MGLIRType *imageElementType(const MGLIRSymbol *s) {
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
    p = cg.b->CreateBitCast(p, loadTy->getPointerTo(p->getType()->getPointerAddressSpace()));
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
    p = cg.b->CreateBitCast(p, storeTy->getPointerTo(p->getType()->getPointerAddressSpace()));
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
llvm::Value *arrayMemLValuePtr(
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
            /* Single-component vector swizzle on an arrayMem element
             * (e.g. `shared ivec4 arr[N]; atomicMax(arr[i].w, val);`). */
            if (auto *vty = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
                std::vector<uint32_t> comps;
                if (pe->u.member.field &&
                    swizzleIndices(pe->u.member.field, &comps) &&
                    comps.size() == 1u && comps[0] < vty->getNumElements()) {
                    llvm::Type *et = vty->getElementType();
                    unsigned as = ptr->getType()->getPointerAddressSpace();
                    ptr = cg.b->CreateBitCast(ptr, et->getPointerTo(as));
                    ptr = cg.b->CreateInBoundsGEP(
                        et, ptr, cg.b->getInt64(comps[0]));
                    ty = et;
                    ity = nullptr;
                    continue;
                }
            }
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

llvm::Value *emitUBOMatrixLoad(Codegen &cg, llvm::Value *base,
                                      llvm::Value *off, const MGLIRType *ct,
                                      const MType &vt);
static void emitUBOMatrixStore(Codegen &cg, llvm::Value *base,
                               llvm::Value *off, const MGLIRType *ct,
                               const MType &vt, llvm::Value *v);
llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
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
llvm::Value *emitUBOMatrixLoad(Codegen &cg, llvm::Value *base,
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
            rp = cg.b->CreateBitCast(rp, rowTy->getPointerTo(rp->getType()->getPointerAddressSpace()));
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
        cp = cg.b->CreateBitCast(cp, colTy->getPointerTo(cp->getType()->getPointerAddressSpace()));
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
            rp = cg.b->CreateBitCast(rp, rowTy->getPointerTo(rp->getType()->getPointerAddressSpace()));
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
        cp = cg.b->CreateBitCast(cp, colTy->getPointerTo(cp->getType()->getPointerAddressSpace()));
        cg.b->CreateAlignedStore(col, cp, align);
    }
}

/* Load a UBO leaf (scalar / vector / matrix / bvec) at byte offset `off`
 * from `base`.  Contiguous LLVM aggregate loads are wrong for std140:
 * mat2 columns are 16 bytes apart while `[2 x <2 x float>]` packs at 8,
 * and float[N] elements are 16 apart while `[N x float]` packs at 4. */
llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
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
        p = cg.b->CreateBitCast(p, i64->getPointerTo(p->getType()->getPointerAddressSpace()));
        return cg.b->CreateAlignedLoad(i64, p, llvm::Align(8));
    }
    llvm::Type *t = llvmType(vt, *cg.ctx);
    llvm::Value *p =
        cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
    llvm::Align align = bufferLeafAlign(t);
    if (vt.vec && vt.scalar == MGLIR_SCALAR_BOOL) {
        llvm::Type *wordsTy = llvm::FixedVectorType::get(
            llvm::Type::getInt32Ty(*cg.ctx), vt.vec);
        p = cg.b->CreateBitCast(p, wordsTy->getPointerTo(p->getType()->getPointerAddressSpace()));
        llvm::Value *words = cg.b->CreateAlignedLoad(wordsTy, p, align);
        return cg.b->CreateICmpNE(
            words, llvm::ConstantAggregateZero::get(wordsTy));
    }
    if (vt.scalar == MGLIR_SCALAR_BOOL && !vt.vec && !vt.isMatrix()) {
        /* std140 bool is a 32-bit word; an i1 load is not defined for
         * buffer address space on Metal. */
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        p = cg.b->CreateBitCast(p, i32->getPointerTo(p->getType()->getPointerAddressSpace()));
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
            ep = cg.b->CreateBitCast(ep, i64->getPointerTo(ep->getType()->getPointerAddressSpace()));
            llvm::Value *bits =
                cg.b->CreateAlignedLoad(i64, ep, llvm::Align(8));
            res = cg.b->CreateInsertElement(
                res, softTruncI64ToFloat(cg, bits), cg.b->getInt32(i));
        }
        return res;
    }
    if (vt.scalar == MGLIR_SCALAR_DOUBLE && !vt.vec && !vt.isMatrix()) {
        llvm::Type *i64 = llvm::Type::getInt64Ty(*cg.ctx);
        p = cg.b->CreateBitCast(p, i64->getPointerTo(p->getType()->getPointerAddressSpace()));
        return cg.b->CreateAlignedLoad(i64, p, llvm::Align(8));
    }
    p = cg.b->CreateBitCast(p, t->getPointerTo(p->getType()->getPointerAddressSpace()));
    return cg.b->CreateAlignedLoad(t, p, align);
}

llvm::Value *emitUBOLeafLoad(Codegen &cg, llvm::Value *base,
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
        llvm::Value *p = cg.b->CreateBitCast(base, wordsTy->getPointerTo(base->getType()->getPointerAddressSpace()));
        cg.b->CreateAlignedStore(words, p, align);
        return;
    }
    if (vt.scalar == MGLIR_SCALAR_BOOL && !vt.vec && !vt.isMatrix()) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
        llvm::Value *word = cg.b->CreateZExt(v, i32);
        llvm::Value *p = cg.b->CreateBitCast(base, i32->getPointerTo(base->getType()->getPointerAddressSpace()));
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
            p = cg.b->CreateBitCast(p, i64->getPointerTo(p->getType()->getPointerAddressSpace()));
            cg.b->CreateAlignedStore(component, p, llvm::Align(8));
        }
        return;
    }
    v = coerceScalar(cg, v, vt.scalar);
    if (v->getType() != t)
        v = cg.b->CreateBitCast(v, t);
    llvm::Value *p = cg.b->CreateBitCast(base, t->getPointerTo(base->getType()->getPointerAddressSpace()));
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
llvm::Value *emitBlockMemberChain(Codegen &cg, const MGLExpr *e,
                                         llvm::Value *base,
                                         const MGLIRType *ubStruct,
                                         const char *objName,
                                         const MGLIRModule *mod,
                                         const std::map<std::string, MType>
                                             &locals,
                                         uint32_t startOff) {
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
                p = cg.b->CreateBitCast(p, i64->getPointerTo(p->getType()->getPointerAddressSpace()));
                v = cg.b->CreateAlignedLoad(i64, p, llvm::Align(8));
            } else if (ct->kind == MGLIR_TYPE_MATRIX) {
                v = emitUBOMatrixLoad(cg, base, off, ct, vt);
            } else if (vt.vec && vt.scalar == MGLIR_SCALAR_BOOL) {
                llvm::Type *wordsTy = llvm::FixedVectorType::get(
                    llvm::Type::getInt32Ty(*cg.ctx), vt.vec);
                llvm::Value *p =
                    cg.b->CreateGEP(cg.b->getInt8Ty(), base, off);
                llvm::Align align(vt.vec <= 2 ? 8 : 16);
                p = cg.b->CreateBitCast(p, wordsTy->getPointerTo(p->getType()->getPointerAddressSpace()));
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
                p = cg.b->CreateBitCast(p, t->getPointerTo(p->getType()->getPointerAddressSpace()));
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
            p = cg.b->CreateBitCast(p, i64->getPointerTo(p->getType()->getPointerAddressSpace()));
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
        p = cg.b->CreateBitCast(p, t->getPointerTo(p->getType()->getPointerAddressSpace()));
        if (ct->kind == MGLIR_TYPE_MATRIX)
            return emitUBOMatrixLoad(cg, base, off, ct, vt);
        if (vt.vec && vt.scalar == MGLIR_SCALAR_BOOL) {
            /* bvecN members live as 4-byte words in the block (GL 4.6
             * §7.6.2.2 std140 bool packing).  An <N x i1> vector load
             * crashes MTLCompilerService; load the words and truncate to
             * i1 lanes (any nonzero word is true). */
            llvm::Type *wordsTy = llvm::FixedVectorType::get(
                llvm::Type::getInt32Ty(*cg.ctx), vt.vec);
            p = cg.b->CreateBitCast(p, wordsTy->getPointerTo(p->getType()->getPointerAddressSpace()));
            llvm::Value *words = cg.b->CreateAlignedLoad(wordsTy, p, align);
            v = cg.b->CreateICmpNE(
                words, llvm::ConstantAggregateZero::get(wordsTy));
            return v;
        }
        if (vt.scalar == MGLIR_SCALAR_BOOL && !vt.vec) {
            llvm::Type *i32 = llvm::Type::getInt32Ty(*cg.ctx);
            p = cg.b->CreateBitCast(p, i32->getPointerTo(p->getType()->getPointerAddressSpace()));
            llvm::Value *word =
                cg.b->CreateAlignedLoad(i32, p, llvm::Align(4));
            return cg.b->CreateICmpNE(word, cg.b->getInt32(0));
        }
        v = cg.b->CreateAlignedLoad(t, p, align);
    }
    return v;
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
bool emitCallImageAtomic(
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
bool emitCallImageLoadStore(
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
            llvm::Value *loaded = nullptr;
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
                        loaded = sampleArrayElementBySwitch(
                            cg, index, ti->second, {}, vecTy, emitLoad);
                    }
                }
            }
            if (!loaded)
                loaded = emitLoad(tex, nullptr);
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
        bool dynamicStoreArray = false;
        llvm::Value *storeIndex = nullptr;
        const std::vector<llvm::Value *> *storeTexArray = nullptr;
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
                    dynamicStoreArray = true;
                    storeIndex = index;
                    storeTexArray = &ti->second;
                }
            }
        }
        auto emitWriteDispatch = [&]() {
            if (dynamicStoreArray) {
                storeArrayElementBySwitch(cg, storeIndex, *storeTexArray,
                                          emitWrite);
            } else {
                emitWrite(tex);
            }
        };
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
            emitWriteDispatch();
            cg.b->CreateBr(skipBB);
            cg.b->SetInsertPoint(skipBB);
        } else {
            emitWriteDispatch();
        }
        return (*out = cg.b->getInt32(0), true);
    }

    return false;
}

/* Lifted out of emitExpr's MGL_EXPR_CALL case. */
bool emitCallTexelFetch(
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

bool emitCallAtomicCounter(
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

bool emitCallSsboAtomic(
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

bool emitCallArrayLength(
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

} /* namespace mgl::air */
