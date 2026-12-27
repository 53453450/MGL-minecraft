/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_air_codegen.h
 *
 * Backend-internal Codegen / symbol state shared by mgl_air_backend.cpp and
 * mgl_air_type.cpp (C1b).  Not a public GL ABI.  Do not include from render
 * or ObjC ports.
 */

#ifndef MGL_AIR_CODEGEN_H
#define MGL_AIR_CODEGEN_H

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Value.h"
#include "mgl_glsl_ast.h"
#include "mgl_ir.h"

/* Avoid pulling mgl_shader_abi.h (Mach) via GS/tess ABI headers — type.cpp
 * must Linux-smoke.  Keep defaults aligned with MGL_AIR_PER_VERTEX_STRIDE. */
#ifndef MGL_AIR_CODEGEN_PER_VERTEX_STRIDE
#define MGL_AIR_CODEGEN_PER_VERTEX_STRIDE 112u
#endif

#include <utility>
#include "llvm/IR/Type.h"
#include "llvm/Support/Alignment.h"
#include <cstddef>
#include "mgl_glsl_sema.h"
#include "llvm/ADT/ArrayRef.h"


/* --- Merged from mgl_air_control_flow.h --- */
namespace llvm {
class BasicBlock;
class PHINode;
class Value;
}

struct MGLFragDataBinding;

namespace mgl {
namespace air {

struct LoopCtx {
    llvm::BasicBlock *condBB = nullptr;  /* do-while continue target */
    llvm::BasicBlock *endBB = nullptr;   /* break target */
    llvm::BasicBlock *incrBB = nullptr;  /* merge block; while/for continue target */
    llvm::BasicBlock *condExitBB = nullptr; /* false-condition exit (after side effects) */
    size_t scopeDepth = 0;
    std::map<std::string, llvm::Value *> condExitSnap;
    std::map<std::string, llvm::PHINode *> phis;
    std::vector<std::pair<llvm::BasicBlock *,
                          std::map<std::string, llvm::Value *>>> contSnaps;
};

/* Shared by loops and switch: break jumps to endBB carrying a snapshot
 * of the live values; the owner merges them into phis at endBB. */
struct BreakCtx {
    llvm::BasicBlock *endBB;
    std::vector<std::pair<llvm::BasicBlock *,
                          std::map<std::string, llvm::Value *>>> snaps;
    size_t scopeDepth = 0;
};

struct ControlFlowState {
public:
    void pushLoop(LoopCtx *loop, BreakCtx *breaks) {
        loopStack.push_back(loop);
        breakStack.push_back(breaks);
    }
    void popLoop() {
        loopStack.pop_back();
        breakStack.pop_back();
    }
    void pushBreak(BreakCtx *breaks) { breakStack.push_back(breaks); }
    void popBreak() { breakStack.pop_back(); }

    LoopCtx *currentLoop() {
        return loopStack.empty() ? nullptr : loopStack.back();
    }
    BreakCtx *currentBreak() {
        return breakStack.empty() ? nullptr : breakStack.back();
    }

private:
    std::vector<LoopCtx *> loopStack;
    std::vector<BreakCtx *> breakStack;
};

} // namespace air
} // namespace mgl

/* --- Merged from mgl_air_resource_binding.h --- */
namespace llvm {
class Type;
class Value;
}

struct MGLIRType;

namespace mgl {
namespace air {

/* Function-entry resource values and their Metal binding slots. */
struct ResourceBindingState {
    std::map<std::string, llvm::Value *> ssboPtrs;  /* SSBO instance -> buffer */
    std::map<std::string, llvm::Value *> acPtrs;  /* atomic_uint -> ACBO */
    /* UBO/SSBO instance arrays: element pointers stashed in an entry-block
     * alloca so member reads can index by runtime value. */
    std::map<std::string, llvm::Value *> uboElemSlot;
    std::map<std::string, llvm::Type *> uboElemArrTy;
    std::map<std::string, llvm::Value *> ssboElemSlot;
    std::map<std::string, llvm::Type *> ssboElemArrTy;
    std::map<std::string, uint32_t> ssboSlots;      /* SSBO instance -> Metal slot */
    std::map<std::string, uint32_t> acSlots;        /* atomic_uint -> Metal slot */
    std::map<std::string, llvm::Value *> uboPtrs;   /* uniform block -> buffer */
    std::map<std::string, llvm::Value *> texValues;  /* sampler name -> texture */
    std::map<std::string, llvm::Value *> smpValues;  /* sampler name -> sampler */
    std::map<std::string, uint32_t> texMetalIndex; /* sampler -> Metal tex slot */
    llvm::Value *samplerWrapPtr = nullptr; /* integer gather wrap/border table */
    /* GL 4.6 §8.14.1 packed table at kMGLLodBiasMaxBufferIndex:
     *   float biasmax;
     *   float deriv_scale_x;  // fb_w / viewport_w (Metal→GL dFdx)
     *   float deriv_scale_y;
     *   float _pad;
     *   float bias[TEXTURE_UNITS];  // TEXTURE_LOD_BIAS per Metal tex slot */
    llvm::Value *lodBiasPtr = nullptr;
    llvm::Value *sparseResidencyPtr = nullptr; /* dynamic commit rect table */
    std::map<std::string, std::vector<llvm::Value *>> texArrayValues;
    std::map<std::string, std::vector<llvm::Value *>> smpArrayValues;
    std::map<std::string, const MGLIRType *> samplerIRTypes;
    /* ARB_bindless_texture BindlessHeap argument buffer (air.indirect_buffer).
     * Layout: { texture2d_ptr tex[N]; sampler_ptr smp[N]; } with N =
     * kMGLBindlessHeapCapacity.  Null when the TU did not enable bindless. */
    llvm::Value *bindlessHeapPtr = nullptr;
    llvm::Type *bindlessHeapTy = nullptr; /* struct { tex[N]; smp[N]; } */
    uint32_t bindlessHeapCapacity = 0;
    uint32_t bindlessTexLoc0 = 0; /* first air.texture location_index */
    uint32_t bindlessSmpLoc0 = 0; /* first air.sampler location_index */
};

} // namespace air
} // namespace mgl

/* --- Merged from mgl_air_type.h --- */
namespace mgl {
namespace air {

/* Lightweight type model for codegen.  Mirrors the MGLIR scalar/vector/
 * matrix shapes; the LLVM types are derived on demand. */
struct MType {
    MGLIRScalar scalar = MGLIR_SCALAR_FLOAT;
    uint32_t vec = 0;        /* vector width, 0 = scalar */
    uint32_t cols = 0;       /* matrix columns, 0 = not a matrix */
    uint32_t rows = 0;       /* matrix rows */
    uint32_t arr = 0;        /* array element count, 0 = not an array */

    bool isMatrix() const { return cols != 0; }
    bool isArray() const { return arr != 0; }
    uint32_t matrixCols() const { return isMatrix() ? cols : 1; }
    uint32_t lanes() const { return isMatrix() ? rows : (vec ? vec : 1); }
};

struct Codegen;
struct VarSym;

bool scalarIsFloat(MGLIRScalar s);
bool varyingUsesFloatCarrier(const MType &t, bool has_gs);
bool uintUsesSplitFloatCarrier(const MType &t, bool has_gs);
void encodeUintSplitFloatCarrier(Codegen &cg, llvm::Value *value,
                                 llvm::Value **loOut, llvm::Value **hiOut);
llvm::Value *decodeUintSplitFloatCarrier(Codegen &cg, llvm::Value *loF,
                                         llvm::Value *hiF, llvm::Type *destTy);
llvm::Value *encodeFloatCarrier(Codegen &cg, llvm::Value *value,
                                MGLIRScalar scalar);
llvm::Value *decodeFloatCarrier(Codegen &cg, llvm::Value *arg,
                                MGLIRScalar scalar, llvm::Type *destTy);
MType floatCarrierType(const MType &t);
MType matrixColumnType(const MType &t);
bool varyingNeedsFloatRecordCarrier(const MType &t);
MType attrMetalIfaceType(const MType &t);
llvm::Type *llvmScalar(MGLIRScalar s, llvm::LLVMContext &ctx);
bool irTypeIsVoid(const MGLIRType *t);
llvm::Align bufferLeafAlign(llvm::Type *t);
llvm::Type *llvmType(const MType &t, llvm::LLVMContext &ctx);
bool needsArrayMem(Codegen &cg, const std::string &name, const MType &t);
bool needsLocalArrayMem(Codegen &cg, const std::string &name, const MType &t);
llvm::Value *ensureArrayMem(Codegen &cg, const std::string &name,
                            const MType &t);
llvm::Value *arrayMemGEP(Codegen &cg, const std::string &name,
                         llvm::Value *slot, llvm::Value *idx);
llvm::Type *llvmTypeFromIR(const MGLIRType *t, llvm::LLVMContext &ctx);
/* Implicit GLSL numeric conversion.  `from` optionally carries the SOURCE
 * scalar kind: LLVM's i32 does not encode signedness, so int->float cannot
 * tell `uint` from `int` without it.  Pass MGLIR_SCALAR_UINT where the source
 * is known to be unsigned so the conversion emits UIToFP instead of SIToFP —
 * otherwise every value >= 2^31 converts to a NEGATIVE float
 * (0xFFFFFFFFu -> -1.0).  Default MGLIR_SCALAR_VOID keeps the old behaviour. */
llvm::Value *coerceScalar(Codegen &cg, llvm::Value *v, MGLIRScalar want,
                          MGLIRScalar from = MGLIR_SCALAR_VOID);
std::string airTypeMangle(const MType &t);
std::string airGenerated(const std::string &name, const MType &t);
std::string varyingIfaceTag(const VarSym &v, uint32_t elem = 0,
                            bool forceLocationTag = false);
std::string mslTypeName(const MType &t);
MType typeFromIR(const MGLIRType *t);

} /* namespace air */
} /* namespace mgl */

namespace mgl {
namespace air {

struct Uniform {
    std::string name;
    MType type;
    uint32_t offset;         /* byte offset in the implicit buffer */
    uint32_t size;           /* std140 byte size */
    uint32_t elementStride;  /* bytes between array elements, 0 if scalar */
};

struct VarSym {
    std::string name;
    MType type;
    enum Kind { ATTR, CONTROL_POINT_INPUT, VARYING, OUTPUT, BUFFER, SSBO,
                UBO, TEXTURE, IMAGE, ATOMIC_COUNTER, LOCAL } kind = LOCAL;
    uint32_t bufferOffset = 0;
    uint32_t location = UINT32_MAX;
    bool locationExplicit = false; /* layout(location=N) in source */
    uint32_t component = 0;      /* layout(component=N) */
    uint32_t blendIndex = 0;     /* FS output layout(index=N): dual-source
                                  * blend input 0 or 1 */
    int32_t stream = 0;          /* GS output stream for OUTPUT vars */
    std::string blockName;       /* owning interface block, or empty */
    bool isAnonBlock = false;    /* anonymous block member (global namespace) */
    bool isPatch = false;
    bool isSample = false;       /* `sample in` / `sample out` qualifier */
    bool isFlat = false;
    bool isNoPerspective = false;
    bool noSamplerState = false;   /* texelFetch/textureSize-only sampler */
    bool written = false;
    const MGLIRType *irType = nullptr;     /* full IR type (for struct varyings) */
    const MGLIRType *opaqueType = nullptr; /* nested sampler/image leaf */
};

/* Storage key for cg.lvalues / cg.arrayMem / cg.outPtrs.
 * Named interface-block members (`out Block { vec4 Color; } outData;`) are
 * accessed exclusively via `outData.Color`, so they must be qualified with
 * `blockName` to avoid colliding with freestanding variables of the same name
 * (e.g. `in vec4 Color;` in VS or `out vec4 Color;` in FS).  Anonymous blocks
 * (`out Block { vec4 Color; };`) live in the global namespace and keep `name`. */
inline std::string lvalueStorageKey(const VarSym &v)
{
    if (!v.blockName.empty() && !v.isAnonBlock)
        return v.blockName + "." + v.name;
    return v.name;
}

inline std::string shadowedGlobalKey(const std::string &name)
{
    return std::string(".global.") + name;
}

struct InlineState {
    /* STMT_RETURN captures into retVal instead of emitting CreateRet. */
    bool inliningHelper = false;
    /* Bound recursive inlining even when a subroutine call reaches a cycle
     * that the sema call graph did not reject. */
    uint32_t inlineDepth = 0;
    size_t inlineScopeDepth = 0;
    bool inlineRetHasScalar = false;
    MGLIRScalar inlineRetScalar = MGLIR_SCALAR_VOID;
    llvm::Value *inlineRetVal = nullptr;
    llvm::BasicBlock *inlineExitBB = nullptr;
    llvm::PHINode *inlineRetPhi = nullptr;
    /* Return edges can originate in nested control flow; their live values are
     * merged at inlineExitBB rather than assumed to dominate that block. */
    std::vector<std::pair<llvm::BasicBlock *,
                          std::map<std::string, llvm::Value *>>> inlineExitSnaps;
};

struct ScopeShadow {
    bool shadowsGlobal = false;
    bool hadLocal = false;
    MType localType;
    bool hadLvalue = false;
    llvm::Value *lvalue = nullptr;
    bool hadArrayMem = false;
    llvm::Value *arrayMem = nullptr;
    bool hadArrayMemType = false;
    llvm::Type *arrayMemType = nullptr;
    bool hadLocalIRType = false;
    const MGLIRType *localIRType = nullptr;
};

struct LexicalScope {
    std::map<std::string, ScopeShadow> shadowed;
};

struct Codegen {
    llvm::LLVMContext *ctx;
    llvm::IRBuilder<> *b;
    llvm::Function *fn;
    llvm::Module *mod = nullptr;       /* current LLVM module */
    /* AIR ABI stage of this compile; subroutine-uniform pack names are
     * stage-qualified with the same tag map (mgl_air_backend.cpp). */
    int stage = 0;
    bool isVS = false;
    bool isCompute = false;
    bool isTessControl = false;
    bool isTessEval = false;
    bool isGeometry = false;
    llvm::Value *bufferPtr = nullptr;    /* i8 addrspace(1)* */
    llvm::Value *bufferSizePtr = nullptr; /* constant uint*, buffer(25) */
    llvm::Value *threadPos = nullptr;    /* compute: <3 x i32> grid position */
    llvm::Value *subgroupInvocation = nullptr; /* entry-fixed SIMD lane */
    llvm::Value *localInvocationPos = nullptr; /* compute: <3 x i32> local */
    llvm::Value *localInvocationIndex = nullptr; /* compute: i32 flat local */
    llvm::Value *workGroupPos = nullptr; /* compute: <3 x i32> group position */
    llvm::Value *numWorkGroups = nullptr; /* compute: <3 x i32> dispatch grid */
    /* gl_WorkGroupSize: constant from layout(local_size_*); axes default to 1. */
    uint32_t workGroupSizeX = 1;
    uint32_t workGroupSizeY = 1;
    uint32_t workGroupSizeZ = 1;
    bool hasWorkGroupSize = false;
    llvm::Value *invocationPos = nullptr; /* TCS: <3 x i32> threadgroup position */
    llvm::Value *patchPos = nullptr;      /* TCS: <3 x i32> threadgroup grid position */
    llvm::Value *stageInPtr = nullptr;   /* TCS gl_in replacement, buffer(24) */
    llvm::Value *stageOutPtr = nullptr;  /* TCS gl_out replacement, buffer(28) */
    llvm::Value *tessFactorPtr = nullptr; /* TCS factors, buffer(26) */
    llvm::Value *indirectPtr = nullptr;  /* TCS patch info, buffer(29) */
    uint32_t tcsOutputVertices = 0;
    uint32_t stageInStride = MGL_AIR_CODEGEN_PER_VERTEX_STRIDE;
    uint32_t stageOutStride = MGL_AIR_CODEGEN_PER_VERTEX_STRIDE;
    uint32_t patchInStride = 16;
    uint32_t patchOutStride = 16;
    llvm::Value *geometryInputPtr = nullptr;  /* GS primitive records */
    llvm::Value *geometryOutputPtr = nullptr; /* GS expanded records */
    llvm::Value *geometryCountPtr = nullptr;  /* GS indirect draw args */
    llvm::Value *geometryGatherPtr = nullptr; /* GS indexed gather stream */
    llvm::Value *geometryGatherParamsPtr = nullptr; /* GS gather params    */
    llvm::Value *geometryXfbPtr = nullptr;  /* GS XFB stream, buffer(22)   */
    llvm::Value *geometryXfbMetaPtr = nullptr; /* GS XFB meta, buffer(27)  */
    llvm::Value *geometryXfbVisPtr = nullptr;  /* GS XFB visibility, buffer(30) */
    llvm::Value *tessGatherPtr = nullptr;     /* TES compute gather stream */
    llvm::Value *tessGatherParamsPtr = nullptr; /* TES compute gather params*/
    llvm::Value *xfbOutPtr = nullptr;   /* TES compute XFB stream, buffer(22) */
    llvm::Value *geometryWorkItemId = nullptr;
    llvm::Value *geometryPrimitiveId = nullptr;
    llvm::Value *geometryInvocationId = nullptr;
    uint32_t geometryInputVertices = 3;
    uint32_t geometryOutputType = MGL_AST_GS_OUT_TRIANGLE_STRIP;
    uint32_t geometryMaxVertices = 0;
    uint32_t geometryOutputVertices = 0;
    uint32_t geometryRecordCount = 0;
    /* General AIR 2.9 Mesh Shader GS output state (replaces Compute GS). */
    llvm::Value *meshOut = nullptr;          /* %struct._mesh_t addrspace(7)* */
    llvm::BasicBlock *meshEpilogueBB = nullptr; /* exit block for set_primitive_count_mesh */
    llvm::Value *meshVtxCountPtr = nullptr;  /* alloca i32: emitted mesh vertices */
    llvm::Value *meshPrimCountPtr = nullptr; /* alloca i32: emitted mesh primitives */
    llvm::Value *meshStripCountPtr = nullptr;/* alloca i32: strip verts since EndPrimitive */
    llvm::Value *meshEmitCountPtr = nullptr; /* alloca i32: total EmitVertex calls */
    llvm::Value *meshPrevV0Ptr = nullptr;    /* alloca i32: prev-prev strip vertex idx */
    llvm::Value *meshPrevV1Ptr = nullptr;    /* alloca i32: prev strip vertex idx */
    llvm::Value *meshPrevCull0Ptr = nullptr; /* alloca [8 x float]: prev-prev cull */
    llvm::Value *meshPrevCull1Ptr = nullptr; /* alloca [8 x float]: prev cull */
    llvm::Value *meshFlagsVal = nullptr;     /* cached MGLAIRGSGatherParams::mesh_flags */
    uint32_t meshMaxVertices = 0;            /* clamped 1..256 */
    uint32_t meshMaxPrimitives = 0;          /* clamped 1..512 */
    uint32_t meshPrimIdDataIdx = UINT32_MAX; /* air.mesh_vertex_data idx for mgl_loc_30 */
    uint32_t meshClipDataIdx0 = UINT32_MAX;  /* air.mesh_vertex_data idx for gl_ClipDistance_elm0 */
    uint32_t meshClipCount = 0;              /* activeClipCount for GS outputs */
    bool meshUsesLayer = false;
    bool meshUsesViewport = false;
    bool meshUsesPrimId = false;
    bool meshEmitPointSize = false;
    std::map<uint32_t, uint32_t> meshLocToDataIdx; /* GS out location -> air.mesh_vertex_data idx */
    llvm::Value *patchControlPtr = nullptr; /* TES patch_control_point stage-in */
    llvm::Value *tessCoord = nullptr;    /* TES position_in_patch */
    llvm::Value *patchId = nullptr;      /* TES patch_id */
    llvm::Function *controlPointGetter = nullptr; /* TES stage-in accessor */
    std::map<std::string, uint32_t> controlPointFields;
    bool isTESCompute = false;   /* isolines/point-mode TES kernel: gl_in
                                  * reads come from the stage_in buffer
                                  * instead of the Metal control-point fn */
    bool isTESVertex = false;    /* isolines/point-mode TES compiled as a
                                  * render vertex function that rasterizes
                                  * the seeded domain stream directly. */
    bool isolinesTopology = false; /* TES-vertex: isolines (line) vs point. */
    llvm::Value *captureBuf = nullptr;   /* capture variant: output buffer */
    llvm::Value *vertexId = nullptr;     /* capture variant: vertex_id */
    llvm::Value *instanceId = nullptr;   /* vertex: instance_id */
    llvm::Value *baseInstance = nullptr; /* vertex: base_instance */
    llvm::Value *baseVertex = nullptr;   /* vertex: base_vertex (gl_BaseVertex) */
    llvm::Value *drawId = nullptr;       /* vertex: gl_DrawID (host/ICB) */
    llvm::Value *cullBuffer = nullptr;   /* VS cull-distance source buffer */
    llvm::Value *cullParams = nullptr;   /* VS cull-distance emu parameters */
    bool usesCullDistance = false;
    bool usesPatchCullDistance = false;  /* native TES: cull from gl_in records */
    bool clipDepthZeroToOne = false;     /* skip [-1,1]→[0,1] position.z remap */
    llvm::Value *fragPos = nullptr;      /* fragment: [[position]] (gl_FragCoord) */
    bool hasFragDepth = false;           /* fragment writes gl_FragDepth */
    bool fragDepthInit = false;          /* gl_FragDepth lvalue initialized */
    bool hasSampleMask = false;          /* fragment writes gl_SampleMask */
    /* post_depth_coverage gl_SampleMaskIn under the emulated per-sample
     * loop: copies of the depth/stencil sample planes and the test state. */
    bool hasPostDepthCoverage = false;
    llvm::Value *postDepthTexture = nullptr;  /* depth2d_array, read */
    llvm::Value *postStencilTexture = nullptr; /* texture2d_array<uint> */
    llvm::Value *postDepthParams = nullptr;
    llvm::Value *postDepthPosition = nullptr; /* [[position]], Metal rows */
    llvm::Value *postDepthFrontFacing = nullptr;
    /* Slot 30: {num_samples, sample_buffers}. sample_buffers==0 means
     * non-MSAA FB; GL ignores gl_SampleMask writes in that case. */
    llvm::Value *fragSampleParams = nullptr;
    /* +1 / -1 applied to dFdy: -1 on a window-system target whose rows count
     * downward (see MGL_AIR_BUILTIN_DERIV_Y). Null outside fragment stages. */
    llvm::Value *derivYSign = nullptr;
    const MGLExpr *derivXExpr = nullptr; /* GradClamp: explicit dPdx */
    const MGLExpr *derivYExpr = nullptr; /* GradClamp: explicit dPdy */
    llvm::Value *explicitLodOverride = nullptr; /* Clamp: max(auto, clamp) */
    bool suppressQueryLodBias = false;   /* Avoid double-bias in *ClampARB */
    bool usesClipDistance = false;       /* vertex writes gl_ClipDistance */
    bool emulateClipDiscard = false;     /* FS discards interpolated clip < 0 */
    bool emulateAlphaToCoverage = false; /* FS discards sample plane by alpha */
    bool fp16ColorOut = false; /* FS emits half4 color outputs for 8-bit RTs */
    llvm::Value *a2cNumSamples = nullptr;
    llvm::Value *a2cSampleId = nullptr;
    llvm::Value *a2cActive = nullptr;
    /* Emit ARB_texture_filter_minmax software footprint (select-based). */
    bool softwareSamplerReduction = false;
    /* KHR_blend_equation_advanced variant: equation index (-1: none) and the
     * framebuffer value of color 0 ([[color(0)]]) it blends against. */
    int advancedBlendEquation = -1;
    llvm::Value *advancedBlendDst = nullptr;
    /* Logical-operation variant: GL op minus GL_CLEAR (-1: none) and, per
     * color output it applies to, the return field, the render target's
     * MGL_LOGIC_OP_RT_* class and its framebuffer value ([[color(n)]]). */
    int logicOp = -1;
    struct LogicOpTarget {
        uint32_t field;
        uint8_t targetClass;
        llvm::Value *dst;
    };
    std::vector<LogicOpTarget> logicOpTargets;
    uint32_t cullDistancePassthroughCount = 0; /* VS flat outs / FS ins */
    uint32_t clipDistanceInputCount = 0; /* FS clip varyings (read or emulate) */
    bool pointSize = false;              /* vertex: writes gl_PointSize */
    llvm::Value *pointSizeParams = nullptr; /* VS slot 15: {pointSize, progPointSizeEn} */
    bool layerViewport = false;          /* writes gl_Layer / gl_ViewportIndex */
    bool primitiveIdWritten = false;     /* writes gl_PrimitiveID (GS out) */
    ResourceBindingState resources;
    /* Same-invocation imageStore→imageLoad forwarding (GLSL 4.60 §8.12 /
     * coherent).  Metal texture.fence()+read is not reliable for VS
     * imageBuffer on AGX (CTS advanced-memory-order).  Entries are only
     * reused when the load is still in the store's basic block; cleared on
     * barrier / memoryBarrier* / imageAtomic*.  Load path applies image
     * layout missing-component fill (r32f → (R,0,0,1)). */
    struct ImageStoreFwd {
        llvm::BasicBlock *bb = nullptr;
        llvm::Value *tex = nullptr;
        llvm::Value *coord = nullptr;
        llvm::Value *value = nullptr;
    };
    std::vector<ImageStoreFwd> imageStoreFwd;
    /* Stage outputs living in entry-block allocas so user functions can
     * write them through hidden pointer args (SET_RESULT→helper pattern). */
    std::map<std::string, llvm::Value *> outPtrs;
    /* Local/varying scalar arrays in entry-block memory.  Combined with
     * scalar(vec) peeling in constructors, this avoids illegal
     * store <N x float>, float* and keeps dynamic float[] indexing off
     * SSA select-of-float paths that Metal materializeAll rejects. */
    std::map<std::string, llvm::Value *> arrayMem;
    std::map<std::string, llvm::Type *> arrayMemTypes;
    std::map<std::string, uint32_t> bufferOffsets;  /* uniform name -> byte offset */
    /* Uniform name -> byte stride between array elements in the pack.  The
     * renderer lays the implicit uniform buffer out with the std140 element
     * stride (16 for an array of uints, not 4), and the subroutine dispatch
     * indexes the array with it. */
    std::map<std::string, uint32_t> bufferStrides;
    std::map<std::string, llvm::Value *> lvalues;   /* register values */
    /* AST copies handed to emitters that may retain the pointer. */
    /* Owned ephemeral MGLExpr copies handed to the inliner.  The inliner is
     * synchronous and only borrows them, but a caller that must mutate a node
     * (subroutine dispatch retargets u.call.name) parks the copy here so it
     * outlives the call.  Cleared by the Codegen destructor's owner. */
    std::vector<std::unique_ptr<MGLExpr>> exprPool;
    /* Block-qualified keys of per-vertex varying arrays whose elements a
     * shader stored straight into the stage-out record (TES compute path).
     * storeTessComputeVaryings must not overwrite those slots with undef. */
    std::set<std::string> directRecordVaryings;
    std::vector<VarSym *> varyings;      /* vertex out / fragment in, decl order */
    std::vector<VarSym *> fragOutputs;   /* fragment outputs, return-field order */
    bool has_gs = false;                 /* fragment fed by GS passthrough VS */
    VarSym position;                     /* gl_Position */
    llvm::Type *retTy = nullptr;         /* stage return type */
    std::vector<llvm::Type *> retElems;  /* VS struct fields (incl. position) */
    std::vector<VarSym> *auxSyms = nullptr;  /* all stage symbols (frag output) */
    std::map<std::string, llvm::Function *> *userFns = nullptr;
    std::map<std::string, uint32_t> *userFnHidden = nullptr;
    std::map<std::string, MGLDecl *> *userFnDecls = nullptr;
    bool userFnPassCull = false;
    bool userFnPassClip = false;
    InlineState inlining;
    /* Named user struct types from the TU (`struct S { … };`), used for
     * S(...) / S[](...) constructors and local member ExtractValue. */
    std::map<std::string, MGLIRType *> structTypes;
    std::vector<MGLIRType *> *ownedIRTypes = nullptr;
    std::map<std::string, const MGLIRType *> localIRTypes;
    std::vector<LexicalScope> scopes;
    int err = 0;
    std::string errmsg;                  /* specific diagnostic when set */
    uint32_t exprDepth = 0;              /* recursion guard in emitExpr */
    ControlFlowState controlFlow;
};

} /* namespace air */
} /* namespace mgl */


namespace mgl {
namespace air {

struct AirStmtDeps {
    llvm::Value *(*emitExpr)(Codegen &cg, const MGLExpr *e,
                             const MGLIRModule *mod,
                             const std::map<std::string, MType> &locals);
    MType (*exprType)(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                      const std::map<std::string, MType> &locals);
    llvm::Value *(*assembleReturn)(Codegen &cg);
    MGLIRType *(*cloneIRType)(const MGLIRType *src);
};

void emitStmt(Codegen &cg, const MGLStmt *st, const MGLIRModule *mod,
              std::map<std::string, MType> *locals, const AirStmtDeps &deps);

/* Shader-source attribution for the Metal Shader Profiler.  Enabled with
 * MGL_AIR_DEBUG_LINES=1: the AIR then carries a DICompileUnit, a DISubprogram
 * for the stage entry and a !dbg line on every statement, so the profiler's
 * heat map can name the GLSL line a hot AGX instruction came from.  Off by
 * default (metalfe does not emit it either, and it is only useful while
 * profiling).  Locations are only attached in functions that own a
 * DISubprogram -- GLSL helpers have none, so their instructions stay
 * unattributed rather than claiming the entry's line numbers. */
void mglAirDebugBegin(Codegen &cg);
void mglAirDebugLine(Codegen &cg, uint32_t line);
void mglAirDebugEnd(Codegen &cg);

} /* namespace air */
} /* namespace mgl */


/* --- Merged from mgl_air_expr_support.h --- */
namespace mgl {
namespace air {

const MGLIRSymbol *findSymbol(const MGLIRModule *mod, const char *name);

bool swizzleIndices(const char *field, std::vector<uint32_t> *out);
MType swizzleType(const MType &base, size_t lanes);
llvm::Value *emitSwizzleValue(Codegen &cg, llvm::Value *obj,
                              const std::vector<uint32_t> &idx);

llvm::Value *scalarizeBoolCompare(Codegen &cg, uint32_t op, llvm::Value *cmp);
llvm::Value *tryFoldConst(Codegen &cg, uint32_t op, llvm::Value *l,
                          llvm::Value *r, bool uns);
llvm::Value *emitNumericBinOp(Codegen &cg, uint32_t op, llvm::Value *l,
                              llvm::Value *r, const MType &lt,
                              const MType &rt);
bool sameFloatOperand(const llvm::Value *a, const llvm::Value *b,
                      unsigned depth = 0);
llvm::Value *emitAggregateCompare(Codegen &cg, uint32_t op,
                                  llvm::Value *l, llvm::Value *r);
llvm::Value *broadcastTo(Codegen &cg, llvm::Value *v, llvm::Type *vecTy);
llvm::Value *dotProduct(Codegen &cg, llvm::Value *a, llvm::Value *b);

} /* namespace air */
} /* namespace mgl */

/* --- Merged from mgl_air_math.h --- */
namespace mgl {
namespace air {

/* Backend-provided hooks (anonymous-ns symbols from mgl_air_backend.cpp).
 * The monolith fills this at the thin facade call site. */
struct AirMathDeps {
    llvm::Value *(*emitExpr)(Codegen &cg, const MGLExpr *e,
                             const MGLIRModule *mod,
                             const std::map<std::string, MType> &locals);
    llvm::Value *(*callAirFn)(Codegen &cg, const char *fn, llvm::Type *retTy,
                              llvm::ArrayRef<llvm::Value *> args);
    llvm::Value *(*dotProduct)(Codegen &cg, llvm::Value *a, llvm::Value *b);
    llvm::Value *(*broadcastTo)(Codegen &cg, llvm::Value *v, llvm::Type *vecTy);
    MType (*exprType)(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                      const std::map<std::string, MType> &locals);
    const MGLIRSymbol *(*findSymbol)(const MGLIRModule *mod, const char *name);
    const MGLIRSymbol *(*ssboRootSym)(const MGLExpr *e, const MGLIRModule *mod);
    void (*emitSSBOWrite)(Codegen &cg, const MGLExpr *e, const MGLIRSymbol *sb,
                          const MGLIRModule *mod,
                          const std::map<std::string, MType> &locals,
                          llvm::Value *v);
    llvm::Value *(*updateIndexPath)(
        Codegen &cg, const MGLExpr *lhs, llvm::Value *rootVal, llvm::Value *val,
        const MGLIRModule *mod, const std::map<std::string, MType> &locals);
    bool (*writeLValue)(Codegen &cg, const MGLExpr *lhs, llvm::Value *val,
                        const MGLIRModule *mod,
                        const std::map<std::string, MType> &locals);
};

/* Math builtins: trigonometry, exponentials, rounding, geometric,
 * pack/unpack, integer/bitfield.  Returns nullptr when `name` is not a
 * math builtin handled here. */
llvm::Value *emitMathBuiltin(Codegen &cg, const MGLExpr *e, const char *name,
                             const MGLIRModule *mod,
                             const std::map<std::string, MType> &locals,
                             const AirMathDeps &deps);

} /* namespace air */
} /* namespace mgl */

/* --- Merged from mgl_air_matrix.h --- */
namespace mgl {
namespace air {

/* Backend-provided hooks (anonymous-ns symbols from mgl_air_backend.cpp).
 * The monolith fills this at the thin facade call site. */
struct AirMatrixDeps {
    llvm::Value *(*emitExpr)(Codegen &cg, const MGLExpr *e,
                             const MGLIRModule *mod,
                             const std::map<std::string, MType> &locals);
    llvm::Value *(*dotProduct)(Codegen &cg, llvm::Value *a, llvm::Value *b);
    llvm::Value *(*scalarizeBoolCompare)(Codegen &cg, uint32_t op,
                                         llvm::Value *cmp);
    MType (*exprType)(Codegen &cg, const MGLExpr *e, const MGLIRModule *mod,
                      const std::map<std::string, MType> &locals);
};

/* Matrix builtins: transpose, matrixCompMult, outerProduct, determinant
 * and inverse (square float matrices, sema-typed subset).  Returns nullptr
 * when `name` is not a matrix builtin handled here. */
llvm::Value *emitMatrixBuiltin(Codegen &cg, const MGLExpr *e, const char *name,
                               const MGLIRModule *mod,
                               const std::map<std::string, MType> &locals,
                               const AirMatrixDeps &deps);

/* Matrix binary ops: M*vec, vec*M, M*M, M*scalar, scalar*M, M±M and
 * M±scalar (element-wise).  Column-major storage: the LLVM value is
 * [cols x <rows x float>].  Returns nullptr when neither operand is a
 * matrix, so the caller falls back to the scalar/vector path. */
llvm::Value *emitMatrixBinOp(Codegen &cg, uint32_t op, llvm::Value *l,
                             llvm::Value *r, const AirMatrixDeps &deps);

/* Call a named AIR function (e.g. air.pack.unorm2x16.v2f32); the module
 * declaration is created on first use.  Definition in mgl_air_matrix.cpp
 * (relocated here from mgl_air_backend.cpp by C1f). */
llvm::Value *callAirFn(Codegen &cg, const char *fn, llvm::Type *retTy,
                       llvm::ArrayRef<llvm::Value *> args);

} /* namespace air */
} /* namespace mgl */

/* --- Merged from mgl_air_resource.h --- */
namespace mgl {
namespace air {

const MGLIRType *uniformBlockType(const MGLIRType *type);
uint32_t uniformBlockElementCount(const MGLIRType *type);
bool uniformBlockIsInstanceArray(const MGLIRType *type);

/* One implicit buffer holds every plain uniform, packed with std140
 * alignment in declaration order.  Returns 0 on success. */
int collectUniforms(const MGLIRModule *mod, std::vector<Uniform> *out,
                    uint32_t *bufferSize, char *err, size_t errCap);

/* Flatten sampler/image leaves inside named struct uniforms into TEXTURE /
 * IMAGE VarSyms (`s.c`, `s[0].c`, `s.b.a`) so Metal args and texture()
 * lookups match GL reflection names. */
void appendOpaqueUniformLeaves(std::vector<VarSym> &syms,
                               const MGLIRType *t,
                               const std::string &prefix);

/* Resolve texture()/texelFetch sampler argument to a flattened uniform name
 * (`tex`, `s.c`, `s[1].c`).  Only constant indices are supported. */
bool resolveSamplerAccessName(const MGLExpr *e, std::string *out);

} /* namespace air */
} /* namespace mgl */

/* --- Merged from mgl_air_sparse_residency.h --- */
namespace mgl {
namespace air {

/* Return an i32 GL-style boolean. Nullptr means that this compile variant has
 * no commit table and the caller must not treat that as a resident result. */
llvm::Value *sparseCommitResidency(Codegen &cg, llvm::Value *metal_slot,
                                   llvm::Value *relative_level,
                                   llvm::Value *x, llvm::Value *y,
                                   llvm::Value *z);
llvm::Value *sparseCommitResidency(Codegen &cg, uint32_t metal_slot,
                                   llvm::Value *relative_level,
                                   llvm::Value *x, llvm::Value *y,
                                   llvm::Value *z);

llvm::Value *sparseSampleCount(Codegen &cg, uint32_t metal_slot);

} // namespace air
} // namespace mgl

/* --- Merged from mgl_air_varsym.h --- */
namespace mgl {
namespace air {

/* Match MGL_STAGE_* (mgl_shader_abi.h) without pulling Mach/GL headers. */
enum AirStageId : int {
    AIR_STAGE_VERTEX = 0,
    AIR_STAGE_FRAGMENT = 1,
    AIR_STAGE_COMPUTE = 2,
    AIR_STAGE_TESS_CONTROL = 3,
    AIR_STAGE_TESS_EVALUATION = 4,
    AIR_STAGE_GEOMETRY = 5,
};

/* Thin peer view for FS←GS / TES←TCS location remapping (avoids GLboolean). */
struct AirIfaceLocationPeer {
    const char *name;
    uint32_t location;
    bool isPerPatch;
};

/* GLSL matrix varyings consume one location per column (GL 4.6 §4.4.1). */
uint32_t varyingLocationSpan(const MType &t);

/* glBindAttribLocation binding for `name`; UINT32_MAX = none. */
uint32_t airAttribLocation(const char *name, const char *const *attrib_names,
                           int maxAttribs);

/* Locations of a vertex stage's inputs, parallel to `syms` (UINT32_MAX for
 * symbols that are not vertex attributes).  Priority: layout(location), then
 * glBindAttribLocation, then the first free run at or after the running
 * declaration-order counter that no fixed input occupies. */
std::vector<uint32_t> vsAttribLocations(const std::vector<VarSym> &syms,
                                        const char *const *attrib_names,
                                        int maxAttribs);

/* Classify IR symbols into stage VarSyms (kind/type/qualifiers). Clears *out
 * then fills; flattens opaque leaves inside struct uniforms. */
void collectStageVarSyms(const MGLIRModule *mod, const MGLTranslationUnit *tu,
                         int stage, std::vector<VarSym> *out);

/* Assign input/output (and patch) locations; optional attrib binds, FS frag
 * data bindings, and stage-interface peers. */
void assignStageVarSymLocations(std::vector<VarSym> &syms, int stage,
                                bool isKernel, bool has_gs,
                                const char *const *attrib_names,
                                int maxAttribs,
                                const AirIfaceLocationPeer *peers,
                                uint32_t peerCount,
                                const ::MGLFragDataBinding *fragDataBindings = nullptr,
                                uint32_t fragDataBindingCount = 0u);

/* Max end-of-record byte offset for symbols of `kind` (patch or plain). */
uint32_t stageRecordStride(const std::vector<VarSym> &syms, VarSym::Kind kind,
                           bool patch, uint32_t baseStride);

} /* namespace air */
} /* namespace mgl */

#endif /* MGL_AIR_CODEGEN_H */
