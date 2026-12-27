/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Phase 6.1 split of mgl_air_backend.cpp:
 * AIR !air.* stage/argument/output metadata emission, output-aggregate poison
 * guard, LLVM verification, optimization pipeline, and metallib serialization.
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DIBuilder.h"
#include "llvm/IR/DebugInfoMetadata.h"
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
#include "llvm/Transforms/Scalar/DeadStoreElimination.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopDeletion.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/Reassociate.h"
#include "llvm/Transforms/Scalar/SCCP.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Scalar/Sink.h"
#include "llvm/Transforms/Utils/LCSSA.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"

#include "mgl_glsl_ast.h"
#include "mgl_ir.h"
#include "mgl_air_target.h"
#include "mgl_metallib_writer.h"
#include "mgl_air_reflect.h"
#include "mgl_buffer_slots.h"
#include "mgl_buffer_layout.h"
#include "mgl_shader_abi.h"
#include "glm_limits.h"
#include "mgl_air_gs_abi.h"
#include "mgl_air_tess_abi.h"
#include "mgl_env_flags.h"
#include "mgl_air_codegen.h"
#include "mgl_air_backend_internal.h"

namespace mgl::air {

/* ---- AIR metadata ------------------------------------------------------ */

void addModuleFlags(llvm::Module *m, bool fastMath = true) {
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
    /* metalfe's full limit block; the driver reads these before accepting an
     * argument list, and a missing flag is reported as a nameless pipeline
     * creation failure rather than "too many buffers". */
    flags->addOperand(flag("air.max_constant_buffers", 7, 31));
    flags->addOperand(flag("air.max_threadgroup_buffers", 7, 31));
    flags->addOperand(flag("air.max_textures", 7, 128));
    flags->addOperand(flag("air.max_read_write_textures", 7, 8));
    flags->addOperand(flag("air.max_samplers", 7, 16));

    /* Source attribution: metalfe names the .metal file here even without -g,
     * and the debugger shows it as the shader's origin. */
    {
        std::string srcName = m->getSourceFileName();
        if (srcName.empty()) srcName = "mgl_shader";
        m->getOrInsertNamedMetadata("air.source_file_name")
            ->addOperand(
                llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, srcName)}));
    }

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
    opts->addOperand(opt(fastMath ? "air.compile.fast_math_enable"
                                  : "air.compile.fast_math_disable"));
}

/* ---- module assembly (C1e VarSym → mgl_air_varsym.*; residual) ---------- */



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
bool mglAirTargetSelfCheck(void) {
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
using mgl::air::CaptureKind;
using mgl::air::CompileOptions;



/* ---- AIR memory metadata (alias scopes / TBAA / parameter attributes) --- */

/* metalfe annotates every buffer access with an alias scope drawn from a
 * per-function domain (!"air-alias-scopes(<fn>)"), gives each read-only
 * `constant` buffer its own scope (!"air-alias-scope-arg(<n>)"), groups the
 * textures/samplers into two more scopes, and cross-links the two sides with
 * !noalias.  Without that metadata LLVM's AA treats every texture call as a
 * full memory barrier and cannot move buffer loads across it.
 *
 * Deliberately more conservative than metalfe in two places:
 *   - only `constant` (addrspace(2)) buffers get one scope per argument and
 *     the "air-buffer-no-alias" parameter attribute.  Writable `device`
 *     buffers share a single scope, because GL lets one buffer be bound to
 *     two SSBO blocks; claiming those never alias would be a miscompile.
 *   - !tbaa is attached to read-only accesses only.  A writable buffer can
 *     be re-read through a different scalar type (bit casting the stored
 *     value is fine, re-loading it as another type is not), and a wrong
 *     TBAA type there turns into a miscompile instead of a missed opt. */
enum AirPtrKind {
    AirPtr_None,
    AirPtr_Const,  /* i8 addrspace(2)*  read-only buffer (uniform block/pack) */
    AirPtr_Device, /* i8 addrspace(1)*  writable buffer                      */
    AirPtr_Tex,    /* %struct._texture_* / %struct._image_*                   */
    AirPtr_Smp,    /* %struct._sampler_t                                      */
};

static AirPtrKind classifyAirPtr(llvm::Type *ty) {
    auto *pt = llvm::dyn_cast_or_null<llvm::PointerType>(ty);
    if (!pt) return AirPtr_None;
    llvm::Type *pointee = pt->getPointerElementType();
    if (pointee->isIntegerTy(8))
        return pt->getAddressSpace() == 2u ? AirPtr_Const : AirPtr_Device;
    if (auto *st = llvm::dyn_cast<llvm::StructType>(pointee)) {
        llvm::StringRef n = st->hasName() ? st->getName() : llvm::StringRef();
        if (n.contains("sampler")) return AirPtr_Smp;
        if (n.contains("texture") || n.contains("image")) return AirPtr_Tex;
    }
    return AirPtr_None;
}

/* distinct !{!self, !domain?, !"name"} -- the shape alias scopes are built
 * from.  The temporary is how the self reference is spelled in LLVM: the
 * node cannot name itself while it is being created. */
static llvm::MDNode *airSelfDistinct(llvm::LLVMContext &ctx,
                                     llvm::MDNode *domain,
                                     const std::string &name) {
    llvm::TempMDTuple tmp = llvm::MDNode::getTemporary(ctx, {});
    llvm::SmallVector<llvm::Metadata *, 3> ops;
    ops.push_back(tmp.get());
    if (domain) ops.push_back(domain);
    ops.push_back(llvm::MDString::get(ctx, name));
    llvm::MDNode *node = llvm::MDNode::getDistinct(ctx, ops);
    tmp->replaceAllUsesWith(node);
    return node;
}

/* Walk a buffer pointer back to the argument it was derived from, through
 * the byte GEP + bitcast chains bufferLoad()/bufferStore() emit. */
static llvm::Value *airRootPointer(llvm::Value *v, AirPtrKind *kindOut) {
    unsigned guard = 0;
    while (v && guard++ < 64u) {
        if (auto *bc = llvm::dyn_cast<llvm::BitCastInst>(v)) {
            v = bc->getOperand(0);
            continue;
        }
        if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
            v = gep->getPointerOperand();
            continue;
        }
        if (auto *ac = llvm::dyn_cast<llvm::AddrSpaceCastInst>(v)) {
            v = ac->getOperand(0);
            continue;
        }
        if (auto *ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
            if (ce->isCast() ||
                ce->getOpcode() == llvm::Instruction::GetElementPtr) {
                v = ce->getOperand(0);
                continue;
            }
        }
        break;
    }
    if (auto *arg = llvm::dyn_cast<llvm::Argument>(v)) {
        if (kindOut) *kindOut = classifyAirPtr(arg->getType());
        return arg;
    }
    if (kindOut) *kindOut = AirPtr_None;
    return v;
}

static bool airIsFloatAccess(llvm::Type *ty) {
    if (!ty) return false;
    if (ty->isFloatTy()) return true;
    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ty))
        return vt->getElementType()->isFloatTy();
    return false;
}

static bool airIsImageOrSampleCall(const llvm::Function *callee) {
    if (!callee) return false;
    llvm::StringRef n = callee->getName();
    return n.startswith("air.sample_") || n.startswith("air.gather_") ||
           n.startswith("air.read_texture") || n.startswith("air.write_texture") ||
           n.startswith("air.read_image") || n.startswith("air.write_image");
}

static void airAnnotateAliasScopes(llvm::Function &fn, llvm::MDNode *tbaaAccess) {
    llvm::LLVMContext &ctx = fn.getContext();

    std::map<unsigned, llvm::MDNode *> constScope; /* arg index -> scope */
    std::vector<AirPtrKind> argKinds(fn.arg_size(), AirPtr_None);
    bool anyConst = false, anyDevice = false, anyTex = false;
    bool allDeviceReadOnly = true;
    for (unsigned i = 0; i < fn.arg_size(); i++) {
        argKinds[i] = classifyAirPtr(fn.getArg(i)->getType());
        switch (argKinds[i]) {
        case AirPtr_Const:
            anyConst = true;
            break;
        case AirPtr_Device:
            anyDevice = true;
            if (!fn.hasParamAttribute(i, llvm::Attribute::ReadOnly)) {
                allDeviceReadOnly = false;
            }
            break;
        case AirPtr_Tex:
        case AirPtr_Smp:
            anyTex = true;
            break;
        default:
            break;
        }
    }
    llvm::MDNode *invariantMD = llvm::MDNode::get(ctx, {});
    /* Even shaders with no buffer arguments may load addrspace(2) constant
     * lookup tables promoted from GLSL `const` arrays. */
    if (!anyConst && !anyDevice) {
        for (llvm::BasicBlock &bb : fn) {
            for (llvm::Instruction &inst : bb) {
                if (auto *li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                    AirPtrKind k = AirPtr_None;
                    llvm::Value *root = airRootPointer(li->getPointerOperand(), &k);
                    if (auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(root)) {
                        if (gv->isConstant() &&
                            gv->getType()->getPointerAddressSpace() == 2u) {
                            li->setMetadata(llvm::LLVMContext::MD_invariant_load,
                                            invariantMD);
                        }
                    }
                }
            }
        }
        return;
    }

    llvm::MDNode *domain = airSelfDistinct(
        ctx, nullptr, "air-alias-scopes(" + fn.getName().str() + ")");

    for (unsigned i = 0; i < argKinds.size(); i++) {
        if (argKinds[i] != AirPtr_Const) continue;
        constScope[i] = airSelfDistinct(
            ctx, domain, "air-alias-scope-arg(" + std::to_string(i) + ")");
    }
    llvm::MDNode *devScope =
        anyDevice ? airSelfDistinct(ctx, domain, "air-alias-scope-device") : nullptr;
    llvm::MDNode *devList =
        devScope ? llvm::MDNode::get(ctx, {devScope}) : nullptr;

    /* Textures and samplers share one scope list on the resource side. */
    llvm::MDNode *resList = nullptr;
    if (anyTex) {
        llvm::MDNode *texScope =
            airSelfDistinct(ctx, domain, "air-alias-scope-textures");
        llvm::MDNode *smpScope =
            airSelfDistinct(ctx, domain, "air-alias-scope-samplers");
        resList = llvm::MDNode::get(ctx, {texScope, smpScope});
    }
    std::vector<llvm::Metadata *> constScopes;
    for (const auto &kv : constScope) constScopes.push_back(kv.second);
    llvm::MDNode *constAll =
        constScopes.empty() ? nullptr : llvm::MDNode::get(ctx, constScopes);

    auto annotateAccess = [&](llvm::Instruction *inst, llvm::Value *ptr,
                              llvm::Type *accessTy) {
        AirPtrKind kind = AirPtr_None;
        llvm::Value *root = airRootPointer(ptr, &kind);
        if (auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(root)) {
            if (auto *li = llvm::dyn_cast<llvm::LoadInst>(inst)) {
                if (gv->isConstant() &&
                    gv->getType()->getPointerAddressSpace() == 2u) {
                    li->setMetadata(llvm::LLVMContext::MD_invariant_load,
                                    invariantMD);
                    if (resList)
                        li->setMetadata(llvm::LLVMContext::MD_noalias, resList);
                }
            }
            return;
        }
        if (!llvm::isa<llvm::Argument>(root)) return;
        auto *arg = llvm::cast<llvm::Argument>(root);
        llvm::MDNode *scopeList = nullptr;
        if (kind == AirPtr_Const) {
            auto it = constScope.find(arg->getArgNo());
            if (it == constScope.end()) return;
            scopeList = llvm::MDNode::get(ctx, {it->second});
        } else if (kind == AirPtr_Device) {
            if (!devList) return;
            scopeList = devList;
        } else {
            return;
        }
        inst->setMetadata(llvm::LLVMContext::MD_alias_scope, scopeList);
        /* A read-only buffer can never be touched by a texture access. */
        if (kind == AirPtr_Const && resList)
            inst->setMetadata(llvm::LLVMContext::MD_noalias, resList);
        if (auto *li = llvm::dyn_cast<llvm::LoadInst>(inst)) {
            if (kind == AirPtr_Const ||
                (kind == AirPtr_Device && allDeviceReadOnly)) {
                li->setMetadata(llvm::LLVMContext::MD_invariant_load,
                                invariantMD);
            }
        }
        if (kind == AirPtr_Const && tbaaAccess && airIsFloatAccess(accessTy))
            inst->setMetadata(llvm::LLVMContext::MD_tbaa, tbaaAccess);
    };

    for (llvm::BasicBlock &bb : fn) {
        for (llvm::Instruction &inst : bb) {
            if (auto *li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                annotateAccess(li, li->getPointerOperand(), li->getType());
            } else if (auto *si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                annotateAccess(si, si->getPointerOperand(),
                               si->getValueOperand()->getType());
            } else if (auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
                if (!airIsImageOrSampleCall(ci->getCalledFunction())) continue;
                if (resList)
                    ci->setMetadata(llvm::LLVMContext::MD_alias_scope, resList);
                /* The resource call reads no buffer, so it cannot be ordered
                 * against the read-only buffer loads. */
                if (constAll)
                    ci->setMetadata(llvm::LLVMContext::MD_noalias, constAll);
            }
        }
    }
}

/* Annotate AIR intrinsic declarations with sound metalfe-matching attributes
 * before the cleanup pipeline:
 *  - convergent on implicit-LOD samples, derivatives, subgroup/quad ops and
 *    barriers so mid-end passes cannot hoist/sink them into divergent control
 *    flow (correctness);
 *  - readonly + argmemonly + willreturn on read-only texture/sampler calls;
 *  - readnone + willreturn on pure math / conversion / packing calls;
 *  - nounwind on all air.* declarations. */
static void annotateAirIntrinsicAttrs(llvm::Module &module) {
    for (llvm::Function &fn : module) {
        if (!fn.isDeclaration()) continue;
        llvm::StringRef n = fn.getName();
        if (!n.startswith("air.")) continue;
        fn.addFnAttr(llvm::Attribute::NoUnwind);

        const bool isSample = n.startswith("air.sample_texture_") ||
                              n.startswith("air.sample_depth_");
        const bool isCalcLod = n.startswith("air.calculate_");
        const bool isDeriv = n.startswith("air.dfdx.") ||
                             n.startswith("air.dfdy.") ||
                             n.startswith("air.fwidth.");
        const bool isSimdOrBarrier = n.startswith("air.simd_") ||
                                     n.startswith("air.quad_") ||
                                     n == "air.wg.barrier" ||
                                     n == "air.simdgroup.barrier";
        if (isSample || isCalcLod || isDeriv || isSimdOrBarrier) {
            fn.addFnAttr(llvm::Attribute::Convergent);
        }

        if (isSample || isCalcLod ||
            n.startswith("air.read_texture_") ||
            n.startswith("air.read_depth_") ||
            n.startswith("air.gather_") ||
            n.startswith("air.get_")) {
            fn.addFnAttr(llvm::Attribute::ReadOnly);
            fn.addFnAttr(llvm::Attribute::ArgMemOnly);
            fn.addFnAttr(llvm::Attribute::WillReturn);
            continue;
        }

        if (isDeriv ||
            n.startswith("air.fast_") ||
            n.startswith("air.convert.") ||
            n.startswith("air.pack.") ||
            n.startswith("air.unpack.") ||
            n.startswith("air.clamp.") ||
            n.startswith("air.mix.") ||
            n.startswith("air.dot.") ||
            n.startswith("air.cross.") ||
            n.startswith("air.length.") ||
            n.startswith("air.normalize.") ||
            n.startswith("air.fma.") ||
            n.startswith("air.fabs.") ||
            n.startswith("air.min.") ||
            n.startswith("air.max.") ||
            n.startswith("air.floor.") ||
            n.startswith("air.ceil.") ||
            n.startswith("air.trunc.") ||
            n.startswith("air.rint.") ||
            n.startswith("air.clz.") ||
            n.startswith("air.ctz.") ||
            n.startswith("air.popcount.") ||
            n.startswith("air.reverse_bits.")) {
            fn.addFnAttr(llvm::Attribute::ReadNone);
            fn.addFnAttr(llvm::Attribute::WillReturn);
        }
    }
}

static void attachAirMemoryMetadata(llvm::Module &module) {
    annotateAirIntrinsicAttrs(module);
    llvm::LLVMContext &ctx = module.getContext();
    llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
    auto i64md = [&](uint64_t v) {
        return llvm::ConstantAsMetadata::get(
            llvm::ConstantInt::get(i64, v));
    };
    /* Same TBAA tree metalfe emits: char at the root so an access typed
     * `float` still aliases any integer access (those carry no !tbaa and
     * therefore do not take part in TBAA at all). */
    llvm::MDNode *simple =
        llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "Simple C++ TBAA")});
    llvm::MDNode *charTy = llvm::MDNode::get(
        ctx, {llvm::MDString::get(ctx, "omnipotent char"), simple, i64md(0)});
    llvm::MDNode *floatTy = llvm::MDNode::get(
        ctx, {llvm::MDString::get(ctx, "float"), charTy, i64md(0)});
    llvm::MDNode *tbaaAccess =
        llvm::MDNode::get(ctx, {floatTy, floatTy, i64md(0)});

    for (llvm::Function &fn : module) {
        if (fn.isDeclaration()) continue;
        airAnnotateAliasScopes(fn, tbaaAccess);
    }
}

/* Parameter attributes metalfe puts on a buffer argument.  `constantAS`
 * gates "air-buffer-no-alias": only read-only buffers may claim they do not
 * overlap another binding (see the note above). */
static void airAddBufferParamAttrs(llvm::Function *fn, unsigned idx,
                                   uint64_t size, bool constantAS,
                                   uint64_t alignBytes = 16u) {
    if (!fn || idx >= fn->arg_size()) return;
    if (!fn->getArg(idx)->getType()->isPointerTy()) return;
    llvm::LLVMContext &ctx = fn->getContext();
    if (size > 0u) {
        fn->addParamAttr(
            idx, llvm::Attribute::getWithDereferenceableBytes(ctx, size));
    }
    fn->addParamAttr(
        idx, llvm::Attribute::getWithAlignment(ctx, llvm::Align(alignBytes)));
    if (constantAS) {
        fn->addParamAttr(idx, llvm::Attribute::get(ctx, "air-buffer-no-alias"));
    }
}

/* air.struct_type_info for a uniform block: {offset, size, 0, type, name} per
 * member, the layout metalfe publishes so the driver can bounds-check member
 * accesses.  Offsets come from the same layout engine codegen used; anything
 * inconsistent with the block size is dropped rather than published, because
 * inconsistent AIR makes Apple's compiler abort (XPC connection interrupted)
 * instead of failing the pipeline with a message. */
static llvm::MDNode *airStructTypeInfo(llvm::LLVMContext &ctx,
                                       const MGLIRType *st,
                                       uint32_t blockSize) {
    if (!st || st->member_count == 0u || !st->members || !st->member_names)
        return nullptr;
    std::vector<llvm::Metadata *> fields;
    llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
    int64_t prevOff = -1;
    for (uint32_t i = 0; i < st->member_count; i++) {
        const MGLIRType *mt = st->members[i];
        if (!mt) return nullptr;
        const uint32_t off =
            st->member_offsets ? st->member_offsets[i] : mt->layout.offset;
        const uint32_t sz = mt->layout.size;
        if (sz == 0u || off >= blockSize || (int64_t)off <= prevOff ||
            off + sz > blockSize)
            return nullptr;
        prevOff = off;
        const std::string tyName = mslTypeName(typeFromIR(mt));
        fields.push_back(llvm::ConstantAsMetadata::get(
            llvm::ConstantInt::get(i32, off)));
        fields.push_back(llvm::ConstantAsMetadata::get(
            llvm::ConstantInt::get(i32, sz)));
        fields.push_back(llvm::ConstantAsMetadata::get(
            llvm::ConstantInt::get(i32, 0)));
        fields.push_back(llvm::MDString::get(ctx, tyName));
        fields.push_back(llvm::MDString::get(ctx, st->member_names[i]));
    }
    return llvm::MDNode::get(ctx, fields);
}

/* ---- shader-source attribution (MGL_AIR_DEBUG_LINES) -------------------- */

namespace {

/* One entry per active compile on this thread: the DIBuilder has to stay
 * alive from the first statement (where DILocations are minted) until the
 * body is complete, and GLSL helpers compile nested inside the stage. */
struct AirDebugState {
    std::unique_ptr<llvm::DIBuilder> dib;
    llvm::DISubprogram *sp = nullptr;
};

thread_local std::vector<AirDebugState> gAirDebugStack;

} /* namespace */

void mglAirDebugBegin(Codegen &cg) {
    if (!cg.mod || !cg.fn) return;
    if (!mgl_env_flag_enabled("MGL_AIR_DEBUG_LINES")) return;
    llvm::Module &m = *cg.mod;
    AirDebugState state;
    state.dib = std::make_unique<llvm::DIBuilder>(m);
    std::string fileName = m.getSourceFileName();
    if (fileName.empty()) fileName = "mgl_shader";
    llvm::DIFile *file = state.dib->createFile(fileName, "");
    /* No member types: the profiler only needs file/line/scope, and an empty
     * subroutine type keeps the helper signature out of the CU. */
    llvm::DISubroutineType *subTy =
        state.dib->createSubroutineType(state.dib->getOrCreateTypeArray({}));
    state.dib->createCompileUnit(llvm::dwarf::DW_LANG_C_plus_plus, file, "MGL",
                                 false, "", 0, "", llvm::DICompileUnit::FullDebug,
                                 0, false);
    state.sp = state.dib->createFunction(
        file, cg.fn->getName(), cg.fn->getName(), file, 1u, subTy, 1u,
        llvm::DINode::FlagPrototyped, llvm::DISubprogram::SPFlagDefinition);
    cg.fn->setSubprogram(state.sp);
    gAirDebugStack.push_back(std::move(state));
}

void mglAirDebugLine(Codegen &cg, uint32_t line) {
    if (gAirDebugStack.empty() || !cg.b || !cg.fn || line == 0u) return;
    /* Only the stage entry has a DISubprogram; helper bodies keep no location
     * rather than borrowing the entry's line numbers. */
    llvm::DISubprogram *sp = cg.fn->getSubprogram();
    if (!sp) return;
    cg.b->SetCurrentDebugLocation(
        llvm::DILocation::get(sp->getContext(), line, 1u, sp));
}

void mglAirDebugEnd(Codegen &cg) {
    if (gAirDebugStack.empty()) return;
    AirDebugState state = std::move(gAirDebugStack.back());
    gAirDebugStack.pop_back();
    if (!state.dib) return;
    if (state.sp) state.dib->finalizeSubprogram(state.sp);
    state.dib->finalize();
    /* Without this flag a consumer refuses the CU ("unsupported debug info
     * version") instead of reading it. */
    cg.mod->addModuleFlag(llvm::Module::Warning, "Debug Info Version",
                         llvm::DEBUG_METADATA_VERSION);
}

int emitAirMetadataAndSerialize(AirMetadataContext &mc) {
    const CompileOptions &opt = mc.opt;
    const int stage = mc.stage;
    const bool has_gs = mc.has_gs;
    const int advancedBlendEquation = mc.advancedBlendEquation;
    const char *const *attrib_names = mc.attrib_names;
    const uint32_t tessPatchVertices = mc.tessPatchVertices;
    const uint32_t sparseResidencyBufferIndex = mc.sparseResidencyBufferIndex;
    const bool isVS = mc.isVS;
    const bool isTCS = mc.isTCS;
    const bool isTES = mc.isTES;
    const bool isGS = mc.isGS;
    const bool isCompute = mc.isCompute;
    const bool isCapture = mc.isCapture;
    const bool isTessCapture = mc.isTessCapture;
    const bool isCullCapture = mc.isCullCapture;
    const bool isTESVertex = mc.isTESVertex;
    const bool ifaceGs = mc.ifaceGs;
    const bool isTESCompute = mc.isTESCompute;
    const bool isKernel = mc.isKernel;
    MGLTranslationUnit *tu = mc.tu;
    MGLIRModule &mod = mc.mod;
    const bool needsBufferSizeBuffer = mc.needsBufferSizeBuffer;
    const uint32_t sharedMemoryBytes = mc.sharedMemoryBytes;
    const bool hasSharedMem = mc.hasSharedMem;
    const bool usesCullDistance = mc.usesCullDistance;
    const bool needsDrawParams = mc.needsDrawParams;
    const uint32_t activeCullCount = mc.activeCullCount;
    const bool usesCullDistancePassthrough = mc.usesCullDistancePassthrough;
    const bool usesFragmentCullDistance = mc.usesFragmentCullDistance;
    const uint32_t activeClipCount = mc.activeClipCount;
    const bool usesFragmentClipDistance = mc.usesFragmentClipDistance;
    const uint32_t runtimeArraySizeBufferIndex = mc.runtimeArraySizeBufferIndex;
    std::vector<Uniform> &uniforms = mc.uniforms;
    const uint32_t bufferSize = mc.bufferSize;
    std::vector<VarSym> &syms = mc.syms;
    const uint32_t ssboCount = mc.ssboCount;
    const uint32_t uboCount = mc.uboCount;
    const uint32_t acCount = mc.acCount;
    const uint32_t texCount = mc.texCount;
    const uint32_t imageCount = mc.imageCount;
    const uint32_t texArgSlots = mc.texArgSlots;
    const bool needsSamplerWrapBuf = mc.needsSamplerWrapBuf;
    const bool needsLodBias = mc.needsLodBias;
    const bool needsSparseResidency = mc.needsSparseResidency;
    const bool needsBindlessHeap = mc.needsBindlessHeap;
    const bool useSamplerArgBuf = mc.useSamplerArgBuf;
    const uint32_t totalSamplerSlots = mc.totalSamplerSlots;
    const uint32_t tessCaptureStride = mc.tessCaptureStride;
    const uint32_t vsXfbCaptureStride = mc.vsXfbCaptureStride;
    llvm::LLVMContext &ctx = mc.ctx;
    llvm::Module &module = mc.module;
    std::vector<VarSym *> &varyings = mc.varyings;
    std::vector<VarSym *> &fragOutputs = mc.fragOutputs;
    std::vector<LogicTarget> &logicTargets = mc.logicTargets;
    const bool usesFragCoord = mc.usesFragCoord;
    const bool needFragPos = mc.needFragPos;
    const bool usesFrontFacing = mc.usesFrontFacing;
    const bool usesPointCoord = mc.usesPointCoord;
    const bool usesFragDepth = mc.usesFragDepth;
    const bool usesPrimitiveId = mc.usesPrimitiveId;
    const bool primitiveIdFromVarying = mc.primitiveIdFromVarying;
    const bool usesLayer = mc.usesLayer;
    const bool usesViewportIndex = mc.usesViewportIndex;
    const bool usesSampleID = mc.usesSampleID;
    const bool usesSamplePosition = mc.usesSamplePosition;
    const bool usesSampleMaskIn = mc.usesSampleMaskIn;
    const bool postDepthMaskIn = mc.postDepthMaskIn;
    const bool usesSampleMask = mc.usesSampleMask;
    const bool needSampleID = mc.needSampleID;
    const bool needFragCoordParams = mc.needFragCoordParams;
    const bool needParamsBuffer = mc.needParamsBuffer;
    const bool usesWorkGroupID = mc.usesWorkGroupID;
    const bool usesNumWorkGroups = mc.usesNumWorkGroups;
    const bool usesLocalInvocationID = mc.usesLocalInvocationID;
    const bool usesLocalInvocationIndex = mc.usesLocalInvocationIndex;
    const bool usesLocalInvocation = mc.usesLocalInvocation;
    const bool usesLayerViewport = mc.usesLayerViewport;
    const bool usesPointSize = mc.usesPointSize;
    const bool usesPointSizeParams = mc.usesPointSizeParams;
    const bool emitClipDistanceOutputs = mc.emitClipDistanceOutputs;
    const bool usesTesVertexCull = mc.usesTesVertexCull;
    std::vector<llvm::Type *> &retElems = mc.retElems;
    std::vector<llvm::Type *> &paramTys = mc.paramTys;
    const bool hasBuffer = mc.hasBuffer;
    const uint32_t attrCount = mc.attrCount;
    MGLBufferSlotLayout &slotLayout = mc.slotLayout;
    const uint32_t hasBufferArgIdx = mc.hasBufferArgIdx;
    const uint32_t cullBufferArgIdx = mc.cullBufferArgIdx;
    const uint32_t cullParamsArgIdx = mc.cullParamsArgIdx;
    llvm::Function *fn = mc.fn;
    llvm::Function *controlPointGetter = mc.controlPointGetter;
    Codegen &cg = mc.cg;
    unsigned char **metallib_out = mc.metallib_out;
    size_t *size_out = mc.size_out;
    char *err_buf = mc.err_buf;
    size_t err_cap = mc.err_cap;
    (void)opt; (void)has_gs; (void)advancedBlendEquation; (void)attrib_names;
    (void)tessPatchVertices; (void)sparseResidencyBufferIndex; (void)isVS;
    (void)isTCS; (void)isTES; (void)isGS; (void)isCompute; (void)isCapture;
    (void)isTessCapture; (void)isCullCapture; (void)isTESVertex; (void)ifaceGs;
    (void)isTESCompute; (void)isKernel; (void)tu; (void)mod;
    (void)needsBufferSizeBuffer; (void)sharedMemoryBytes; (void)hasSharedMem;
    (void)usesCullDistance; (void)needsDrawParams; (void)activeCullCount;
    (void)usesCullDistancePassthrough; (void)usesFragmentCullDistance;
    (void)activeClipCount; (void)usesFragmentClipDistance;
    (void)runtimeArraySizeBufferIndex; (void)uniforms; (void)bufferSize;
    (void)syms; (void)ssboCount; (void)uboCount; (void)acCount; (void)texCount;
    (void)imageCount; (void)texArgSlots; (void)needsSamplerWrapBuf;
    (void)needsLodBias; (void)needsSparseResidency; (void)needsBindlessHeap;
    (void)tessCaptureStride; (void)vsXfbCaptureStride; (void)varyings;
    (void)fragOutputs; (void)logicTargets; (void)usesFragCoord;
    (void)needFragPos;
    (void)usesFrontFacing; (void)usesPointCoord; (void)usesFragDepth;
    (void)usesPrimitiveId; (void)primitiveIdFromVarying; (void)usesLayer;
    (void)usesViewportIndex; (void)usesSampleID; (void)usesSamplePosition;
    (void)usesSampleMaskIn; (void)postDepthMaskIn; (void)usesSampleMask;
    (void)needSampleID; (void)needFragCoordParams; (void)needParamsBuffer;
    (void)usesWorkGroupID; (void)usesNumWorkGroups; (void)usesLocalInvocationID;
    (void)usesLocalInvocationIndex; (void)usesLocalInvocation;
    (void)usesLayerViewport; (void)usesPointSize; (void)emitClipDistanceOutputs;
    (void)usesTesVertexCull; (void)retElems; (void)paramTys; (void)hasBuffer;
    (void)attrCount; (void)slotLayout; (void)hasBufferArgIdx;
    (void)cullBufferArgIdx; (void)cullParamsArgIdx; (void)controlPointGetter;
    (void)cg;

    auto captureRecordType = [&]() -> llvm::Type * {
        if (isCullCapture) {
            return llvm::ArrayType::get(llvm::Type::getFloatTy(ctx), 8);
        }
        std::vector<llvm::Type *> fields = retElems;
        return fields.size() == 1 ? fields[0]
                                  : llvm::StructType::get(ctx, fields);
    };
    (void)captureRecordType;

    /* ---- AIR metadata ---- */
    std::vector<llvm::Metadata *> argNodes;
    const uint32_t leadingArg = (isCapture || isGS) ? 1u : 0u;
    const uint32_t sizeBufferArg =
        leadingArg + (isVS && !isCapture ? attrCount : 0u) +
        (((isVS || isTES || isKernel) && hasBuffer) ? 1u : 0u) +
        ssboCount + uboCount + acCount;
    if (isGS) {
        /* Arg 0: AIR 2.9 Mesh Shader output object (%struct._mesh_t addrspace(7)*). */
        auto mdI32 = [&](uint32_t v) {
            return llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), v));
        };
        auto mdStr = [&](const char *s) { return llvm::MDString::get(ctx, s); };
        const char *topo =
            (cg.geometryOutputType == MGL_AST_GS_OUT_POINTS && cg.meshEmitPointSize) ? "point"
          : (cg.geometryOutputType == MGL_AST_GS_OUT_LINE_STRIP) ? "line"
                                                                 : "triangle";
        char airTopo[32];
        snprintf(airTopo, sizeof(airTopo), "air.%s", topo);
        const bool hasPrimOut =
            cg.meshUsesLayer || cg.meshUsesViewport || cg.meshUsesPrimId;
        char meshTypeName[96];
        snprintf(meshTypeName, sizeof(meshTypeName),
                 "mesh<mgl_vout, %s, %u, %u, %s>",
                 hasPrimOut ? "mgl_pout" : "void",
                 cg.meshMaxVertices, cg.meshMaxPrimitives, topo);

        std::vector<llvm::Metadata *> vtxOutNodes;
        vtxOutNodes.push_back(llvm::MDNode::get(
            ctx, {mdStr("air.position"), mdStr("air.arg_type_name"),
                  mdStr("float4"), mdStr("air.arg_name"), mdStr("position")}));
        if (cg.meshEmitPointSize) {
            vtxOutNodes.push_back(llvm::MDNode::get(
                ctx, {mdStr("air.point_size"), mdStr("air.arg_type_name"),
                      mdStr("float"), mdStr("air.arg_name"), mdStr("psize")}));
        }
        if (cg.meshClipCount > 0u) {
            vtxOutNodes.push_back(llvm::MDNode::get(
                ctx, {mdStr("air.clip_distance"),
                      mdStr("air.clip_distance_array_size"),
                      mdI32(cg.meshClipCount), mdStr("air.arg_type_name"),
                      mdStr("float"), mdStr("air.arg_name"), mdStr("clip")}));
        }
        uint32_t dataIdx = 0u;
        for (VarSym &v : syms) {
            if (v.kind != VarSym::OUTPUT || v.location == UINT32_MAX ||
                v.stream != 0)
                continue;
            if (!cg.meshLocToDataIdx.count(v.location))
                continue;
            const VaryingExpansion ve = varyingExpansion(v.type);
            const MType outTy = varyingFieldType(ve.fieldType, /*has_gs=*/true);
            const std::string tyName = mslTypeName(outTy);
            for (uint32_t k = 0u; k < ve.count; ++k) {
                std::string tag = varyingIfaceTag(v, k, /*has_gs=*/true);
                std::string gen = airGenerated(tag, outTy);
                vtxOutNodes.push_back(llvm::MDNode::get(
                    ctx, {mdStr("air.mesh_vertex_data"), mdI32(dataIdx++),
                          mdStr(gen.c_str()), mdStr("air.arg_type_name"),
                          mdStr(tyName.c_str()), mdStr("air.arg_name"),
                          mdStr(tag.c_str())}));
            }
        }
        if (cg.meshClipCount > 0u) {
            MType floatTy;
            floatTy.scalar = MGLIR_SCALAR_FLOAT;
            for (uint32_t ci = 0u; ci < cg.meshClipCount; ++ci) {
                std::string elName =
                    "gl_ClipDistance_elm" + std::to_string(ci);
                std::string gen = airGenerated(elName, floatTy);
                vtxOutNodes.push_back(llvm::MDNode::get(
                    ctx, {mdStr("air.mesh_vertex_data"), mdI32(dataIdx++),
                          mdStr(gen.c_str()), mdStr("air.arg_type_name"),
                          mdStr("float"), mdStr("air.arg_name"),
                          mdStr(elName.c_str())}));
            }
        }
        if (cg.meshPrimIdDataIdx != UINT32_MAX) {
            MType floatTy;
            floatTy.scalar = MGLIR_SCALAR_FLOAT;
            std::string primTag =
                "mgl_loc_" + std::to_string((unsigned)MGL_AIR_PRIMITIVE_ID_LOCATION);
            std::string gen = airGenerated(primTag, floatTy);
            vtxOutNodes.push_back(llvm::MDNode::get(
                ctx, {mdStr("air.mesh_vertex_data"), mdI32(dataIdx++),
                      mdStr(gen.c_str()), mdStr("air.arg_type_name"),
                      mdStr("float"), mdStr("air.arg_name"),
                      mdStr(primTag.c_str())}));
        }
        std::vector<llvm::Metadata *> primOutNodes;
        if (cg.meshUsesLayer) {
            primOutNodes.push_back(llvm::MDNode::get(
                ctx, {mdStr("air.render_target_array_index"),
                      mdStr("air.arg_type_name"), mdStr("uint"),
                      mdStr("air.arg_name"), mdStr("layer")}));
        }
        if (cg.meshUsesViewport) {
            primOutNodes.push_back(llvm::MDNode::get(
                ctx, {mdStr("air.viewport_array_index"),
                      mdStr("air.arg_type_name"), mdStr("uint"),
                      mdStr("air.arg_name"), mdStr("viewport")}));
        }
        if (cg.meshUsesPrimId) {
            primOutNodes.push_back(llvm::MDNode::get(
                ctx, {mdStr("air.primitive_id"), mdStr("air.arg_type_name"),
                      mdStr("uint"), mdStr("air.arg_name"),
                      mdStr("primitive_id")}));
        }
        llvm::Metadata *meshTypeInfo = llvm::MDNode::get(
            ctx, {mdStr("air.mesh_type_info"),
                  llvm::MDNode::get(ctx, vtxOutNodes),
                  llvm::MDNode::get(ctx, primOutNodes),
                  mdI32(cg.meshMaxVertices), mdI32(cg.meshMaxPrimitives),
                  mdStr(airTopo)});
        argNodes.push_back(llvm::MDNode::get(
            ctx, {mdI32(0), mdStr("air.mesh"), meshTypeInfo,
                  mdStr("air.arg_type_name"), mdStr(meshTypeName),
                  mdStr("air.arg_name"), mdStr("out")}));
    }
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
        airAddBufferParamAttrs(fn, idx, bufferSize, true);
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
                llvm::Type::getInt32Ty(ctx), 2)),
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
        uint32_t ssboArg = leadingArg +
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
            const bool ssboRO = airSymbolIsReadOnlyStorage(sb);
            for (uint32_t k = 0; k < nelems; k++) {
                std::string argName = v.name;
                if (nelems > 1u)
                    argName += "[" + std::to_string(k) + "]";
                const unsigned ssboArgIdx = ssboArg++;
                /* Writable buffer: no "air-buffer-no-alias" (two SSBO blocks
                 * may share one GL buffer object). Read-only SSBOs emit
                 * air.read so AGX fragment HSR stays enabled. */
                airAddBufferParamAttrs(fn, ssboArgIdx, bsize, false);
                std::vector<llvm::Metadata *> ssboFields = {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), ssboArgIdx)),
                    llvm::MDString::get(ctx, "air.buffer")};
                /* A runtime-length array has no declared size; publishing
                 * air.buffer_size 0 would tell the driver the binding is
                 * empty, so the key is omitted instead. */
                if (bsize > 0u) {
                    ssboFields.push_back(
                        llvm::MDString::get(ctx, "air.buffer_size"));
                    ssboFields.push_back(llvm::ConstantAsMetadata::get(
                        llvm::ConstantInt::get(
                            llvm::Type::getInt32Ty(ctx), bsize)));
                }
                ssboFields.push_back(
                    llvm::MDString::get(ctx, "air.location_index"));
                ssboFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), loc++)));
                ssboFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 1)));
                ssboFields.push_back(
                    llvm::MDString::get(ctx, ssboRO ? "air.read" : "air.read_write"));
                ssboFields.push_back(
                    llvm::MDString::get(ctx, "air.address_space"));
                ssboFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 1)));
                ssboFields.push_back(
                    llvm::MDString::get(ctx, "air.arg_type_size"));
                ssboFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), bsize)));
                ssboFields.push_back(
                    llvm::MDString::get(ctx, "air.arg_type_align_size"));
                ssboFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 16)));
                ssboFields.push_back(
                    llvm::MDString::get(ctx, "air.arg_type_name"));
                ssboFields.push_back(llvm::MDString::get(ctx, argName));
                ssboFields.push_back(llvm::MDString::get(ctx, "air.arg_name"));
                ssboFields.push_back(llvm::MDString::get(ctx, argName));
                argNodes.push_back(llvm::MDNode::get(ctx, ssboFields));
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
        uint32_t uboArg = leadingArg +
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
                const unsigned uboArgIdx = uboArg++;
                airAddBufferParamAttrs(fn, uboArgIdx, bsize, true);
                llvm::MDNode *sti = airStructTypeInfo(ctx, blockTy, bsize);
                std::vector<llvm::Metadata *> argFields = {
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), uboArgIdx)),
                    llvm::MDString::get(ctx, "air.buffer")};
                if (bsize > 0u) {
                    argFields.push_back(
                        llvm::MDString::get(ctx, "air.buffer_size"));
                    argFields.push_back(llvm::ConstantAsMetadata::get(
                        llvm::ConstantInt::get(
                            llvm::Type::getInt32Ty(ctx), bsize)));
                }
                argFields.push_back(
                    llvm::MDString::get(ctx, "air.location_index"));
                argFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), loc++)));
                argFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 1)));
                argFields.push_back(llvm::MDString::get(ctx, "air.read"));
                argFields.push_back(
                    llvm::MDString::get(ctx, "air.address_space"));
                argFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 2)));
                if (sti) {
                    argFields.push_back(
                        llvm::MDString::get(ctx, "air.struct_type_info"));
                    argFields.push_back(sti);
                }
                argFields.push_back(
                    llvm::MDString::get(ctx, "air.arg_type_size"));
                argFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), bsize)));
                argFields.push_back(
                    llvm::MDString::get(ctx, "air.arg_type_align_size"));
                argFields.push_back(llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(llvm::Type::getInt32Ty(ctx), 16)));
                argFields.push_back(
                    llvm::MDString::get(ctx, "air.arg_type_name"));
                argFields.push_back(llvm::MDString::get(ctx, v.name));
                argFields.push_back(llvm::MDString::get(ctx, "air.arg_name"));
                argFields.push_back(llvm::MDString::get(ctx, aname));
                argNodes.push_back(llvm::MDNode::get(ctx, argFields));
            }
        }
    }
    /* Atomic counter buffers: one device buffer per atomic_uint instance. */
    {
        uint32_t loc = slotLayout.atomic_counter_base;
        uint32_t acArg = leadingArg +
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
        uint32_t texArg = leadingArg +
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
            if (!isBuf && !v.noSamplerState && !useSamplerArgBuf) {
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
            const MGLIRSymbol *isym = findSymbol(&mod, v.name.c_str());
            const MGLIRType *imgTy = imageElementType(isym);
            const bool imgRO = airSymbolIsReadOnlyStorage(isym);
            const bool imgWO =
                !imgRO && isym && ((isym->qualifiers & MGL_AST_Q_WRITEONLY) != 0u);
            const char *imgAccessMD =
                imgRO ? "air.read" : (imgWO ? "air.write" : "air.read_write");
            const char *imgAccessType =
                imgRO ? "read" : (imgWO ? "write" : "read_write");
            MGLIRTexKind itk = imgTy ? imgTy->tex_kind : MGLIR_TEX_2D;
            MGLIRScalar ist =
                imgTy ? imgTy->tex_storage : MGLIR_SCALAR_FLOAT;
            const char *accessTy = "float";
            if (isym && isym->uses_float_atomic) accessTy = "uint";
            else if (ist == MGLIR_SCALAR_INT) accessTy = "int";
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
                     "%s<%s, access::%s>", dimTy, accessTy, imgAccessType);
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
                    llvm::MDString::get(ctx, imgAccessMD),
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
        uint32_t arg = leadingArg + (hasBuffer ? 1u : 0u) + ssboCount + uboCount +
                       acCount + (needsBufferSizeBuffer ? 1u : 0u) +
                       texArgSlots + imageCount;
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
                llvm::MDString::get(ctx, "air.arg_type_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_align_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    llvm::Type::getInt32Ty(ctx), 1)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "uchar"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, names[i])}));
        }
    }
    uint32_t mArgSlot =
        leadingArg +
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
            if (isStructVarying(v)) {
                std::string baseTag = varyingIfaceTag(v, 0, has_gs);
                for (const VaryingStructLeaf &leaf : varyingStructLeaves(v)) {
                    std::string tag = baseTag + leaf.suffix;
                    if (uintUsesSplitFloatCarrier(leaf.type, has_gs)) {
                        emitFSVarying(tag + "_lo", leaf.type, mArgSlot++, true);
                        emitFSVarying(tag + "_hi", leaf.type, mArgSlot++, true);
                    } else {
                        emitFSVarying(tag, leaf.type, mArgSlot++, forceFlat,
                                      noPersp);
                    }
                }
            } else if (uintUsesSplitFloatCarrier(v.type, has_gs)) {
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
        if (needFragPos || usesFrontFacing || usesPointCoord ||
            usesPrimitiveId || usesLayer || usesViewportIndex ||
            usesSampleID || usesSamplePosition || usesSampleMaskIn ||
            needParamsBuffer || usesFragmentCullDistance ||
            usesFragmentClipDistance || postDepthMaskIn ||
            advancedBlendEquation >= 0 || !logicTargets.empty()) {
            /* Fragment builtins sit after the varyings and the optional
             * uniform buffer in the arg order; skip that slot once. */
            if (hasBuffer) mArgSlot++;
        }
        if (needFragPos || postDepthMaskIn) {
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
            const unsigned fragParamsArg = mArgSlot++;
            airAddBufferParamAttrs(fn, fragParamsArg, 0u, true, 4u);
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, fragParamsArg)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    i32, kMGLFragCoordParamsBufferIndex)),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, 2)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "constant uchar*"),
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
    if (isGS) {
        uint32_t kSlot = mArgSlot;
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), kSlot++)),
            llvm::MDString::get(ctx, "air.threadgroup_position_in_grid"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint3"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "threadgroup_position_in_grid")}));
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                llvm::Type::getInt32Ty(ctx), kSlot++)),
            llvm::MDString::get(ctx, "air.thread_index_in_threadgroup"),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "thread_index_in_threadgroup")}));
    } else if (isKernel) {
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
            if (isStructVarying(*v)) {
                std::string baseTag = varyingIfaceTag(*v, 0, ifaceGs);
                for (const VaryingStructLeaf &leaf : varyingStructLeaves(*v)) {
                    std::string tag = baseTag + leaf.suffix;
                    if (uintUsesSplitFloatCarrier(leaf.type, ifaceGs)) {
                        MType outTy = floatCarrierType(leaf.type);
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
                        const MType outTy =
                            varyingFieldType(leaf.type, ifaceGs);
                        outNodes.push_back(llvm::MDNode::get(ctx, {
                            llvm::MDString::get(ctx, "air.vertex_output"),
                            llvm::MDString::get(ctx, airGenerated(tag, outTy)),
                            llvm::MDString::get(ctx, "air.arg_type_name"),
                            llvm::MDString::get(ctx, mslTypeName(outTy)),
                            llvm::MDString::get(ctx, "air.arg_name"),
                            llvm::MDString::get(ctx, tag)}));
                    }
                }
            } else if (uintUsesSplitFloatCarrier(v->type, ifaceGs)) {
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
            const std::string elTypeName =
                fragColorRTMSLName(el, mc.cg.fp16ColorOut);
            for (uint32_t i = 0; i < (uint32_t)arrayOut->type.arr; i++) {
                std::string elName = std::string(arrayOut->name) + "_" +
                                     std::to_string(i);
                outNodes.push_back(llvm::MDNode::get(ctx, {
                    llvm::MDString::get(ctx, "air.render_target"),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), arrayOut->location + i)),
                    llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                        llvm::Type::getInt32Ty(ctx), arrayOut->blendIndex)),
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
                    llvm::MDString::get(
                        ctx, fragColorRTMSLName(out->type, mc.cg.fp16ColorOut)),
                    llvm::MDString::get(ctx, "air.arg_name"),
                    llvm::MDString::get(ctx, out->name)}));
            }
        }
        if (usesFragDepth) {
            const char *depthQualMD =
                (tu->layout_depth == MGL_DEPTH_LAYOUT_GREATER) ? "air.greater"
                : (tu->layout_depth == MGL_DEPTH_LAYOUT_LESS) ? "air.less"
                : "air.any";
            outNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::MDString::get(ctx, "air.depth"),
                llvm::MDString::get(ctx, "air.depth_qualifier"),
                llvm::MDString::get(ctx, depthQualMD),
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
            (needsBindlessHeap ? 1u : 0u) -
            (useSamplerArgBuf ? 1u : 0u);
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
        const unsigned psTail = usesPointSizeParams ? 1u : 0u;
        const unsigned drawTail = needsDrawParams ? 1u : 0u;
        const unsigned sparseTail = needsSparseResidency ? 1u : 0u;
        const unsigned bindlessTail = needsBindlessHeap ? 1u : 0u;
        const unsigned smpTableTail = useSamplerArgBuf ? 1u : 0u;
        const unsigned tail =
            psTail + wrapTail + drawTail + lodBiasTail + sparseTail +
            bindlessTail + smpTableTail;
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
            const unsigned drawParamsArg =
                (unsigned)paramTys.size() - 1u - psTail - wrapTail -
                lodBiasTail - sparseTail - bindlessTail - smpTableTail;
            airAddBufferParamAttrs(fn, drawParamsArg, 8u, true, 4u);
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, drawParamsArg)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    i32, kMGLShaderDrawParamsBufferIndex)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
                llvm::MDString::get(ctx, "air.arg_type_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
                llvm::MDString::get(ctx, "air.arg_type_align_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "int2"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_draw_params")}));
        }
        if (usesPointSizeParams) {
            llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
            const unsigned psParamsArg =
                (unsigned)paramTys.size() - 1u - wrapTail - lodBiasTail -
                sparseTail - bindlessTail - smpTableTail;
            airAddBufferParamAttrs(fn, psParamsArg, 8u, true, 4u);
            argNodes.push_back(llvm::MDNode::get(ctx, {
                llvm::ConstantAsMetadata::get(
                    llvm::ConstantInt::get(i32, psParamsArg)),
                llvm::MDString::get(ctx, "air.buffer"),
                llvm::MDString::get(ctx, "air.location_index"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                    i32, kMGLPointSizeBufferIndex)),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
                llvm::MDString::get(ctx, "air.read"),
                llvm::MDString::get(ctx, "air.address_space"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
                llvm::MDString::get(ctx, "air.arg_type_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
                llvm::MDString::get(ctx, "air.arg_type_align_size"),
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
                llvm::MDString::get(ctx, "air.arg_type_name"),
                llvm::MDString::get(ctx, "float2"),
                llvm::MDString::get(ctx, "air.arg_name"),
                llvm::MDString::get(ctx, "mgl_point_size_params")}));
        }
    }
    if (needsSamplerWrapBuf) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        const unsigned lodBiasTail = needsLodBias ? 1u : 0u;
        const unsigned sparseTail = needsSparseResidency ? 1u : 0u;
        const unsigned bindlessTail = needsBindlessHeap ? 1u : 0u;
        const unsigned smpTableTail = useSamplerArgBuf ? 1u : 0u;
        const unsigned wrapArg =
            (unsigned)paramTys.size() - 1u - lodBiasTail - sparseTail -
            bindlessTail - smpTableTail;
        const uint32_t wrapBytes =
            static_cast<uint32_t>(MGL_SAMPLER_WRAP_SLOT_COUNT) * 13u * 4u;
        airAddBufferParamAttrs(fn, wrapArg, wrapBytes, true, 4u);
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, wrapArg)),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, kMGLSamplerWrapBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, wrapBytes)),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "uint"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "mgl_sampler_wrap")}));
    }
    if (needsLodBias) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        const uint32_t packBytes =
            (uint32_t)((kMGLLodBiasPackHeaderFloats + (uint32_t)TEXTURE_UNITS) *
                       sizeof(float));
        const unsigned lodBiasArg =
            (unsigned)paramTys.size() - 1u -
            (needsSparseResidency ? 1u : 0u) -
            (needsBindlessHeap ? 1u : 0u) -
            (useSamplerArgBuf ? 1u : 0u);
        airAddBufferParamAttrs(fn, lodBiasArg, packBytes, true, 4u);
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, lodBiasArg)),
            llvm::MDString::get(ctx, "air.buffer"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, kMGLLodBiasMaxBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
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
                         (needsBindlessHeap ? 1u : 0u) -
                         (useSamplerArgBuf ? 1u : 0u))),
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
                i32, (unsigned)paramTys.size() - 1u -
                         (useSamplerArgBuf ? 1u : 0u))),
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
    if (useSamplerArgBuf && totalSamplerSlots > 0u) {
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        const unsigned tableBytes = totalSamplerSlots * 8u;
        const std::string arrTypeName =
            "array<sampler, " + std::to_string(totalSamplerSlots) + ">";
        auto *smpIndirect = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 0)),
            llvm::MDString::get(ctx, "air.sampler"),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 0)),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, totalSamplerSlots)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, arrTypeName.c_str()),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "s")});
        auto *sti = llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 0)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, tableBytes)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 0)),
            llvm::MDString::get(ctx, arrTypeName.c_str()),
            llvm::MDString::get(ctx, "s"),
            llvm::MDString::get(ctx, "air.indirect_argument"),
            smpIndirect});
        argNodes.push_back(llvm::MDNode::get(ctx, {
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, (unsigned)paramTys.size() - 1u)),
            llvm::MDString::get(ctx, "air.indirect_buffer"),
            llvm::MDString::get(ctx, "air.buffer_size"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, tableBytes)),
            llvm::MDString::get(ctx, "air.location_index"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                i32, kMGLSamplerTableBufferIndex)),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 1)),
            llvm::MDString::get(ctx, "air.read"),
            llvm::MDString::get(ctx, "air.address_space"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 2)),
            llvm::MDString::get(ctx, "air.struct_type_info"),
            sti,
            llvm::MDString::get(ctx, "air.arg_type_size"),
            llvm::ConstantAsMetadata::get(
                llvm::ConstantInt::get(i32, tableBytes)),
            llvm::MDString::get(ctx, "air.arg_type_align_size"),
            llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 8)),
            llvm::MDString::get(ctx, "air.arg_type_name"),
            llvm::MDString::get(ctx, "MglSamplerTable"),
            llvm::MDString::get(ctx, "air.arg_name"),
            llvm::MDString::get(ctx, "mgl_sampler_table")}));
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
    const bool airVerifyEnabled = mglEnvFlagIsEnabled(MGL_ENV_AIR_VERIFY);
    const bool airVerifyFatal = mglEnvFlagIsEnabled(MGL_ENV_AIR_VERIFY_FAIL);
    const char *airVerifyStage = isKernel ? "kernel"
                                          : (isVS ? "vertex"
                                                  : (isTES ? "tess-eval"
                                                           : "fragment"));
    auto runIrVerify = [&](const char *phase) -> bool {
        if (!airVerifyEnabled) return true;
        std::string verifyMsg;
        llvm::raw_string_ostream vos(verifyMsg);
        if (!llvm::verifyModule(module, &vos)) return true;
        fprintf(stderr,
                "MGL AIR VERIFY (%s, %s): llvm::verifyModule reported: %s\n",
                airVerifyStage, phase, verifyMsg.c_str());
        if (!airVerifyFatal) return true;
        std::string firstLine;
        size_t pos = 0;
        while (pos < verifyMsg.size()) {
            size_t nl = verifyMsg.find('\n', pos);
            std::string line = verifyMsg.substr(
                pos, nl == std::string::npos ? std::string::npos : nl - pos);
            size_t start = line.find_first_not_of(" \t\r");
            if (start != std::string::npos) {
                firstLine = line.substr(start);
                break;
            }
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        if (firstLine.empty()) firstLine = "invalid LLVM IR";
        mglAirSetErr(err_buf, err_cap,
                     "AIR IR verification failed (%s): %s",
                     phase, firstLine.c_str());
        return false;
    };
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
        const char *stageName = airVerifyStage;
        const bool fatal = airVerifyFatal;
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
        if (!runIrVerify("pre-opt"))
            return -1;
        if (problems && fatal) {
            mglAirSetErr(err_buf, err_cap,
                         "AIR argument metadata verification failed (%d problem(s);"
                         " see MGL AIR VERIFY messages)", problems);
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
        isGS ? "air.mesh"
             : (isKernel ? "air.kernel"
                         : ((isVS || isTES) ? "air.vertex" : "air.fragment")));
    air->addOperand(llvm::MDNode::get(ctx, stageElems));

    /* !air.version and !air.language_version: the container's per-function VERS
     * tag carries the same numbers, so all stages (including Metal 3.2 Mesh
     * shaders) derive uniformly from mglAirTarget(). */
    mgl::mglAirTargetApplyModuleMetadata(module, mgl::mglAirTarget());
    const bool useFastMath = !astUsesPrecise(tu);
    addModuleFlags(&module, useFastMath);
    /* Alias scopes, !tbaa and the buffer parameter attributes have to be in
     * place before the cleanup pipeline: they are what lets LICM/GVN move a
     * uniform load across a texture call instead of treating it as a
     * barrier. */
    attachAirMemoryMetadata(module);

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
        auto runCleanupPasses = [&](bool fullMidEnd) {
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
            if (fullMidEnd) {
                FPM.addPass(llvm::SCCPPass());
                FPM.addPass(llvm::InstCombinePass());
                FPM.addPass(llvm::LoopSimplifyPass());
                FPM.addPass(llvm::LCSSAPass());
                FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
                    llvm::IndVarSimplifyPass(/*WidenIndVars=*/false)));
                FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
                    llvm::LoopDeletionPass()));
                FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
                    llvm::LICMPass(llvm::LICMOptions()),
                    /*UseMemorySSA=*/true));
                FPM.addPass(llvm::LoopUnrollPass(
                    llvm::LoopUnrollOptions(2, /*OnlyWhenForced=*/false,
                                            /*ForgetSCEV=*/true)
                        .setPartial(false)
                        .setRuntime(false)
                        .setPeeling(false)
                        .setUpperBound(false)
                        .setFullUnrollMaxCount(8)));
                FPM.addPass(llvm::SROAPass());
                FPM.addPass(llvm::GVNPass());
                FPM.addPass(llvm::DSEPass());
                if (useFastMath) FPM.addPass(llvm::ReassociatePass());
                FPM.addPass(llvm::InstCombinePass());
                FPM.addPass(llvm::SinkingPass());
            } else {
                if (useFastMath) FPM.addPass(llvm::ReassociatePass());
                FPM.addPass(llvm::InstCombinePass());
            }
            FPM.addPass(llvm::BDCEPass());
            FPM.addPass(llvm::ADCEPass());
            FPM.addPass(llvm::DCEPass());
            FPM.addPass(llvm::SimplifyCFGPass());
            MPM.addPass(llvm::createModuleToFunctionPassAdaptor(std::move(FPM)));
            MPM.addPass(llvm::GlobalDCEPass());
            MPM.run(module, MAM);
        };

        bool hasInternalHelper = false;
        for (const llvm::Function &f : module) {
            if (&f != fn && !f.isDeclaration() && f.hasInternalLinkage()) {
                hasInternalHelper = true;
                break;
            }
        }

        if (hasInternalHelper) {
            /* Pass 1: clean up every helper function (SROA/CSE/InstCombine) so
             * tiny GLSL helpers shrink to their true IR size before inline scoring. */
            runCleanupPasses(false);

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
                runCleanupPasses(false);
            }
        }

        /* Final pass: run full O2-style scalar/loop optimization (SCCP, LICM,
         * bounded full unroll, GVN, DSE) on the fully inlined module. */
        runCleanupPasses(true);
    }

    if (!runIrVerify("post-opt"))
        return -1;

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
    f.type = isGS ? mgl::MTLB_FN_MESH
                  : (isKernel ? mgl::MTLB_FN_KERNEL
                              : ((isVS || isTES) ? mgl::MTLB_FN_VERTEX
                                                 : mgl::MTLB_FN_FRAGMENT));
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


    return 0;
}

} /* namespace mgl::air */
