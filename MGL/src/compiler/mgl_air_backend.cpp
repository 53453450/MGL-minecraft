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
#include "mgl_env_flags.h"
#include "mgl_air_codegen.h"

#include "mgl_air_backend_internal.h"

namespace mgl::air {

static_assert(MGL_AIR_CODEGEN_PER_VERTEX_STRIDE == MGL_AIR_PER_VERTEX_STRIDE,
              "mgl_air_codegen.h stride default must match mgl_shader_abi.h");
static_assert((int)MGL_STAGE_VERTEX == (int)mgl::air::AIR_STAGE_VERTEX &&
              (int)MGL_STAGE_FRAGMENT == (int)mgl::air::AIR_STAGE_FRAGMENT &&
              (int)MGL_STAGE_COMPUTE == (int)mgl::air::AIR_STAGE_COMPUTE &&
              (int)MGL_STAGE_TESS_CONTROL == (int)mgl::air::AIR_STAGE_TESS_CONTROL &&
              (int)MGL_STAGE_TESS_EVALUATION == (int)mgl::air::AIR_STAGE_TESS_EVALUATION &&
              (int)MGL_STAGE_GEOMETRY == (int)mgl::air::AIR_STAGE_GEOMETRY,
              "AirStageId must match MGL_STAGE_*");

int compileGLSLImpl(const char *src, const CompileOptions &opt,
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
        (isVS || isTESVertex) &&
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
            (uint32_t)peers.size(),
            opt.frag_data_bindings, opt.frag_data_binding_count);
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
            const bool noSmp = isBuf || v.noSamplerState;
            texArgSlots += elements * (noSmp ? 1u : 2u);
        } else if (v.kind == VarSym::IMAGE) {
            imageCount += v.type.arr > 0 ? (uint32_t)v.type.arr : 1u;
        }
    }
    /* Metal caps direct [[sampler(N)]] slots at 16 per stage.  When a stage
     * needs > 16 active sampler states (e.g. GL_MAX_TEXTURE_IMAGE_UNITS=32),
     * carry all sampler states in a Metal 3 air.indirect_buffer at slot 21. */
    uint32_t totalSamplerSlots = texArgSlots - texCount;
    const bool useSamplerArgBuf = (totalSamplerSlots > 16u);
    if (useSamplerArgBuf) {
        texArgSlots = texCount;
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
    /* TEXTURE_LOD_BIAS pack: only emit when explicitly requested (e.g.
     * lazy MGL_VARIANT_LOD_BIAS when a bound texture/sampler has non-zero
     * GL_TEXTURE_LOD_BIAS). Ordinary shaders omit the pack so texture()
     * emits native 1-instruction hardware implicit-LOD air.sample_texture_2d. */
    const bool needsLodBias = opt.lod_bias && !isKernel && texCount > 0u;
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
    const bool forceLateDepth =
        stage == MGL_STAGE_FRAGMENT &&
        !tu->layout_early_fragment_tests &&
        !tu->layout_post_depth_coverage &&
        tu->layout_depth != MGL_DEPTH_LAYOUT_UNCHANGED &&
        !opt.no_frag_depth &&
        mod.writes_frag_depth == 0 &&
        airModuleHasWritableStorageSideEffects(&mod);
    const bool usesFragDepth =
        !isVS && !isTES && !isKernel &&
        ((mod.writes_frag_depth != 0 &&
          tu->layout_depth != MGL_DEPTH_LAYOUT_UNCHANGED) ||
         forceLateDepth) &&
        !opt.no_frag_depth;
    const bool needFragPos = usesFragCoord || forceLateDepth;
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
    const bool emulateAlphaToCoverage =
        !isVS && !isTES && !isKernel && opt.alpha_to_coverage;
    /* Also emit [[sample_mask]] when FS clip-distance emulation or emulated
     * MSAA alpha-to-coverage needs to kill coverage without
     * air.discard_fragment (see finishFragReturn). */
    const bool usesSampleMask =
        !isVS && !isTES && !isKernel &&
        (mglFrontendBuiltinUsed(&mod, tu, "gl_SampleMask") ||
         (fs_clip_emulate && usesFragmentClipDistance) ||
         emulateAlphaToCoverage);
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
        hasSampleVarying || emulateAlphaToCoverage;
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
        isCompute &&
        (mglFrontendBuiltinUsed(&mod, tu, "gl_LocalInvocationIndex") ||
         mglFrontendBuiltinUsed(&mod, tu, "gl_SubgroupID"));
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
     * declare [[point_size]]; isolines (line topology) must not.
     * Ordinary VS omit [[point_size]] and mgl_point_size_params unless the
     * shader explicitly writes gl_PointSize or the lazy GL_POINTS variant
     * (MGL_AIR_COMPILE_POINT_SIZE) is requested. */
    const bool explicitPointSize =
        (isVS || (isTES && !isTESVertex)) &&
        mglFrontendBuiltinUsed(&mod, tu, "gl_PointSize");
    const bool usesPointSize =
        ((isVS && !isCapture && !isStagePassthrough && !usesLayerViewport &&
          (opt.emit_point_size || explicitPointSize)) ||
         (isTESVertex && tu->layout_point_mode != 0) ||
         explicitPointSize);
    const uint32_t maxUserBufSlot =
        (!uniforms.empty() ? 1u : 0u) + ssboCount + uboCount + acCount;
    const bool usesPointSizeParams =
        usesPointSize && isVS && !isCapture && !isStagePassthrough &&
        !usesLayerViewport &&
        (maxUserBufSlot <= (uint32_t)kMGLPointSizeBufferIndex);
    if (opt.out_uses_point_size_params)
        *opt.out_uses_point_size_params = usesPointSizeParams;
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
                    if (isStructVarying(v)) {
                        for (const VaryingStructLeaf &leaf :
                             varyingStructLeaves(v)) {
                            if (uintUsesSplitFloatCarrier(leaf.type, ifaceGs)) {
                                MType lane = floatCarrierType(leaf.type);
                                retElems.push_back(llvmType(lane, ctx));
                                retElems.push_back(llvmType(lane, ctx));
                            } else {
                                const MType fieldTy =
                                    varyingFieldType(leaf.type, ifaceGs);
                                retElems.push_back(llvmType(fieldTy, ctx));
                            }
                        }
                    } else if (uintUsesSplitFloatCarrier(v.type, ifaceGs)) {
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
        const bool useFp16ColorOut =
            opt.fp16_color_out && logicOp < 0 &&
            opt.advanced_blend_equation < 0 && !emulateAlphaToCoverage;
        if (arrayOutput) {
            /* Fragment output arrays (gl_FragData / out T fragOut[N]): flatten
             * into per-element color outputs.  Element type follows the GLSL
             * scalar (float4 / int4 / uint4) — hardcoding float4 made Metal
             * reject R32UI PSOs (CTS texture_barrier). */
            MType el = arrayOutput->type;
            el.arr = 0;
            llvm::Type *elTy = fragColorRTLLVMType(el, ctx, useFp16ColorOut);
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
                fields.push_back(fragColorRTLLVMType(out->type, ctx, useFp16ColorOut));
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
                ? fragColorRTLLVMType(fragOutputs[0]->type, ctx, useFp16ColorOut)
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
                /* Element i is [[color(location + i), index(blendIndex)]]. */
                if (arrayOutput->blendIndex == 0) {
                    MType el = arrayOutput->type;
                    el.arr = 0;
                    for (uint32_t i = 0; i < (uint32_t)arrayOutput->type.arr; i++)
                        addTarget(i, arrayOutput->location + i, fragColorRTType(el));
                }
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
    llvm::StructType *meshStructTy = isGS
        ? llvm::StructType::create(ctx, "struct._mesh_t")
        : nullptr;
    if (isCapture)
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    if (isGS)
        paramTys.push_back(llvm::PointerType::get(meshStructTy, 7));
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
    uint32_t paramsBufArgIdx = UINT32_MAX;
    uint32_t lodBiasArgIdx = UINT32_MAX;
    if ((isVS || isTES || isKernel) && hasBuffer) {
        hasBufferArgIdx = (uint32_t)paramTys.size();
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
    }
    for (VarSym &v : syms) {
        if (v.kind != VarSym::SSBO) continue;
        const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
        uint32_t nelems = uniformBlockElementCount(us ? us->type : nullptr);
        for (uint32_t k = 0; k < nelems; k++)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    }
    for (VarSym &v : syms) {
        if (v.kind != VarSym::UBO) continue;
        const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
        uint32_t uelems = uniformBlockElementCount(us ? us->type : nullptr);
        for (uint32_t k = 0; k < uelems; k++)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
    }
    for (VarSym &v : syms) {
        if (v.kind != VarSym::ATOMIC_COUNTER) continue;
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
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
            /* texture_buffer, samplerless (texelFetch-only) samplers, and
             * stages using the >16 overflow sampler table have no direct
             * companion sampler argument. */
            if (tk != MGLIR_TEX_BUFFER && !v.noSamplerState && !useSamplerArgBuf)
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
            if (isStructVarying(v)) {
                for (const VaryingStructLeaf &leaf : varyingStructLeaves(v)) {
                    if (uintUsesSplitFloatCarrier(leaf.type, has_gs)) {
                        MType lane = floatCarrierType(leaf.type);
                        paramTys.push_back(llvmType(lane, ctx));
                        paramTys.push_back(llvmType(lane, ctx));
                    } else {
                        const MType argTy = varyingFieldType(leaf.type, has_gs);
                        paramTys.push_back(llvmType(argTy, ctx));
                    }
                }
            } else if (uintUsesSplitFloatCarrier(v.type, has_gs)) {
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
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
        if (usesPointSizeParams)
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
    }
    else if (isGS) {
        /* AIR 2.9 Mesh Shader GS: threadgroup_position_in_grid (uint3) +
         * thread_index_in_threadgroup (uint). */
        paramTys.push_back(llvm::FixedVectorType::get(
            llvm::Type::getInt32Ty(ctx), 3));
        paramTys.push_back(llvm::Type::getInt32Ty(ctx));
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
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
        }
        if (needFragPos || postDepthMaskIn)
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
        if (needParamsBuffer) {
            paramsBufArgIdx = (uint32_t)paramTys.size();
            paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
        }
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
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
    if (needsLodBias) {
        lodBiasArgIdx = (uint32_t)paramTys.size();
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(2));
    }
    if (needsSparseResidency)
        paramTys.push_back(llvm::Type::getInt8Ty(ctx)->getPointerTo(1));
    if (needsBindlessHeap)
        paramTys.push_back(bindlessHeapTy->getPointerTo(2));
    llvm::StructType *samplerTableTy = nullptr;
    uint32_t samplerTableArgIdx = UINT32_MAX;
    if (useSamplerArgBuf) {
        /* Apple's MTLCompilerService requires array<sampler, N> indirect
         * buffers to wrap elements in %"struct.metal::array" /
         * %"struct.metal::sampler"; a bare [N x %struct._sampler_t*] triggers
         * an infinite loop / OOM inside AGX's indirect-argument lowering. */
        llvm::Type *smpPtr = smpTy->getPointerTo(2);
        llvm::StructType *metalSmpTy = llvm::StructType::create(
            ctx, {smpPtr}, "struct.metal::sampler");
        llvm::Type *smpArr = llvm::ArrayType::get(metalSmpTy, totalSamplerSlots);
        llvm::StructType *metalArrTy = llvm::StructType::create(
            ctx, {smpArr}, "struct.metal::array");
        samplerTableTy = llvm::StructType::create(
            ctx, {metalArrTy}, "struct.MglSamplerTable");
        samplerTableArgIdx = (uint32_t)paramTys.size();
        paramTys.push_back(samplerTableTy->getPointerTo(2));
    }
    if (!retTy && mgl_env_flag_enabled("MGL_GS_TRACE")) {
        fprintf(stderr, "MGLGSTRACE site1 NULL retTy isGS=%d isTCS=%d isCompute=%d isTES=%d\n",
                (int)isGS, (int)isTCS, (int)isCompute, (int)isTES);
        fflush(stderr);
    }
    llvm::FunctionType *ft = llvm::FunctionType::get(retTy, paramTys, false);
    llvm::Function *fn = llvm::Function::Create(
        ft, llvm::Function::ExternalLinkage, "main", &module);
    fn->setDoesNotThrow();
    fn->addFnAttr(llvm::Attribute::NoFree);
    fn->addFnAttr(llvm::Attribute::NoRecurse);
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
                    if (isStructVarying(v))
                        bufIdx += varyingStructArgCount(v, has_gs);
                    else if (uintUsesSplitFloatCarrier(v.type, has_gs))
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
            fn->addParamAttr(bufIdx, llvm::Attribute::AttrKind::ReadOnly);
        }
    }
    if (isCapture)
        fn->addParamAttr(0, llvm::Attribute::AttrKind::NoAlias);
    {
        const unsigned leadingArg = (isCapture || isGS) ? 1u : 0u;
        unsigned ssboIdx = leadingArg +
                           (isCapture ? 0 : attrCount) +
                           ((isVS || isTES || isKernel) ? (hasBuffer ? 1 : 0) : 0);
        for (VarSym &v : syms) {
            if (v.kind != VarSym::SSBO) continue;
            const MGLIRSymbol *us = findSymbol(&mod, v.name.c_str());
            uint32_t nelems =
                uniformBlockElementCount(us ? us->type : nullptr);
            const bool ssboRO = airSymbolIsReadOnlyStorage(us);
            for (uint32_t k = 0; k < nelems; k++) {
                fn->addParamAttr(ssboIdx, llvm::Attribute::AttrKind::NoAlias);
                if (ssboRO) {
                    fn->addParamAttr(ssboIdx, llvm::Attribute::AttrKind::ReadOnly);
                }
                ssboIdx++;
            }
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
        const unsigned leadingArg = (isCapture || isGS) ? 1u : 0u;
        unsigned sizeIdx = leadingArg +
                           (isVS && !isCapture ? attrCount : 0) +
                           ((isVS || isTES || isKernel) && hasBuffer ? 1 : 0) +
                           ssboCount + uboCount + acCount;
        fn->addParamAttr(sizeIdx, llvm::Attribute::AttrKind::NoAlias);
        fn->addParamAttr(sizeIdx, llvm::Attribute::AttrKind::ReadOnly);
    }
    if (paramsBufArgIdx != UINT32_MAX) {
        fn->addParamAttr(paramsBufArgIdx, llvm::Attribute::AttrKind::NoAlias);
        fn->addParamAttr(paramsBufArgIdx, llvm::Attribute::AttrKind::ReadOnly);
    }
    if (lodBiasArgIdx != UINT32_MAX) {
        fn->addParamAttr(lodBiasArgIdx, llvm::Attribute::AttrKind::NoAlias);
        fn->addParamAttr(lodBiasArgIdx, llvm::Attribute::AttrKind::ReadOnly);
    }
    if (samplerTableArgIdx != UINT32_MAX) {
        fn->addParamAttr(samplerTableArgIdx, llvm::Attribute::AttrKind::NoAlias);
        fn->addParamAttr(samplerTableArgIdx, llvm::Attribute::AttrKind::ReadOnly);
    }

    llvm::BasicBlock *entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::IRBuilder<> b(entry);
    const bool useFastMath = !astUsesPrecise(tu);
    /* Match Apple metalfe's default fast-math: fdiv/fmul/fadd and FP calls
     * get the `fast` flag so AGX can contract and pick approx libcalls.
     * Shaders declaring `precise` (ARB_gpu_shader5 / GLSL 4.00 §4.7.4) must
     * stay IEEE-strict with no FMA contraction or reassociation. */
    if (useFastMath) {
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
    /* Debug locations are minted while the body is emitted, so the compile
     * unit and the entry subprogram have to exist before the first statement
     * (no-op unless MGL_AIR_DEBUG_LINES is set). */
    mglAirDebugBegin(cg);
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
    cg.emulateAlphaToCoverage = emulateAlphaToCoverage;
    cg.fp16ColorOut = (!isVS && !isKernel && opt.fp16_color_out &&
                       logicOp < 0 && opt.advanced_blend_equation < 0 &&
                       !emulateAlphaToCoverage);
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
    if (isGS)
        cg.meshOut = fn->getArg(argSlot++);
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
        llvm::Type *ptrTy = llvm::Type::getInt8Ty(ctx)->getPointerTo(2);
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
    uint32_t smpTableRun = 0;
    llvm::Value *samplerTableArg =
        (useSamplerArgBuf && samplerTableArgIdx != UINT32_MAX)
            ? fn->getArg(samplerTableArgIdx) : nullptr;
    auto loadOverflowSampler = [&](uint32_t idx) -> llvm::Value * {
        llvm::Value *gep = cg.b->CreateInBoundsGEP(
            samplerTableTy, samplerTableArg,
            {cg.b->getInt64(0), cg.b->getInt32(0), cg.b->getInt32(0),
             cg.b->getInt64(idx), cg.b->getInt32(0)});
        return cg.b->CreateAlignedLoad(smpTy->getPointerTo(2), gep, llvm::Align(8));
    };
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
        const bool noSmp = isBufTex || v.noSamplerState;
        if (v.type.arr == 0) {
            cg.resources.texMetalIndex[v.name] = texLocRun;
            cg.resources.texValues[v.name] = fn->getArg(argSlot++);
            if (!noSmp) {
                cg.resources.smpValues[v.name] = useSamplerArgBuf
                    ? loadOverflowSampler(smpTableRun++)
                    : fn->getArg(argSlot++);
            }
            texLocRun++;
        } else {
            cg.resources.texMetalIndex[v.name] = texLocRun;
            std::vector<llvm::Value *> texes, samplers;
            for (uint32_t k = 0; k < elements; k++) {
                texes.push_back(fn->getArg(argSlot++));
                if (!noSmp) {
                    samplers.push_back(useSamplerArgBuf
                        ? loadOverflowSampler(smpTableRun++)
                        : fn->getArg(argSlot++));
                }
                texLocRun++;
            }
            cg.resources.texArrayValues[v.name] = std::move(texes);
            if (!noSmp)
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
            if (v.kind == VarSym::VARYING && isStructVarying(v)) {
                llvm::Type *aggTy = llvmTypeFromIR(v.irType, ctx);
                llvm::Value *agg = llvm::UndefValue::get(aggTy);
                for (const VaryingStructLeaf &leaf : varyingStructLeaves(v)) {
                    llvm::Value *val = nullptr;
                    if (uintUsesSplitFloatCarrier(leaf.type, has_gs)) {
                        llvm::Value *lo = fn->getArg(argSlot++);
                        llvm::Value *hi = fn->getArg(argSlot++);
                        val = decodeUintSplitFloatCarrier(
                            cg, lo, hi, llvmType(leaf.type, ctx));
                    } else {
                        val = fn->getArg(argSlot++);
                        if (varyingUsesFloatCarrier(leaf.type, has_gs)) {
                            val = decodeFloatCarrier(
                                cg, val, leaf.type.scalar,
                                llvmType(leaf.type, ctx));
                        }
                    }
                    agg = cg.b->CreateInsertValue(agg, val, leaf.indices);
                }
                cg.lvalues[vkey] = agg;
            } else if (isMatrixArray(v.type)) {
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
                        cg.b->CreateAlignedStore(arg, ep,
                                                 bufferLeafAlign(arg->getType()));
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
            if (isStructVarying(v))
                cg.lvalues[vkey] =
                    llvm::UndefValue::get(llvmTypeFromIR(v.irType, ctx));
            else if (needsArrayMem(cg, vkey, v.type))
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
            if (isStructVarying(v))
                cg.lvalues[vkey] =
                    llvm::UndefValue::get(llvmTypeFromIR(v.irType, ctx));
            else if (needsArrayMem(cg, vkey, v.type))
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
    llvm::Value *meshTidInTg = nullptr;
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
                dp, i32->getPointerTo(2));
            cg.drawId = cg.b->CreateAlignedLoad(i32, drawPtr, llvm::Align(4));
            llvm::Value *bvPtr = cg.b->CreateGEP(i32, drawPtr, cg.b->getInt32(1));
            cg.baseVertex =
                cg.b->CreateAlignedLoad(i32, bvPtr, llvm::Align(4));
        }
        if (usesPointSizeParams) {
            cg.pointSizeParams = fn->getArg(argSlot++);
        }
        if (sourceUsesCullDistance &&
            !cg.lvalues.count("gl_CullDistance")) {
            cg.lvalues["gl_CullDistance"] = defaultCullDistances(cg);
        }
    }
    else if (isGS) {
        /* AIR 2.9 Mesh Shader GS: threadgroup_position_in_grid (uint3) +
         * thread_index_in_threadgroup (uint). */
        cg.threadPos = fn->getArg(argSlot++);
        meshTidInTg = fn->getArg(argSlot++);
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
        if (needFragPos || postDepthMaskIn) {
            llvm::Value *position = fn->getArg(argSlot++);
            /* The post-depth tests address the depth copy in Metal rows,
             * before the gl_FragCoord Y fixup below. */
            if (postDepthMaskIn)
                cg.postDepthPosition = position;
            if (needFragPos)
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
                buf, f32->getPointerTo(buf->getType()->getPointerAddressSpace()));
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
                if (cg.emulateAlphaToCoverage) {
                    cg.a2cNumSamples = ns;
                    cg.a2cSampleId = forcedSid;
                    cg.a2cActive = force;
                }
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
                     * Under forced SampleID, expose full GL coverage unless
                     * per-sample shading is active (GL 4.6 §15.2.2), and
                     * intersect with GL_SAMPLE_MASK (fptr[5]). */
                    llvm::Type *i32t = cg.b->getInt32Ty();
                    llvm::Value *effSmBits = cg.b->CreateAlignedLoad(
                        f32,
                        cg.b->CreateGEP(f32, fptr, cg.b->getInt32(5)),
                        llvm::Align(4));
                    llvm::Value *effSm = cg.b->CreateBitCast(effSmBits, i32t);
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
                    llvm::Value *perSampleDyn = cg.b->CreateICmpNE(
                        cg.b->CreateAnd(sb, cg.b->getInt32(0x01000000u)),
                        cg.b->getInt32(0));
                    const bool perSampleStatic =
                        usesSampleID || usesSamplePosition || hasSampleVarying;
                    llvm::Value *isPerSample = perSampleStatic
                        ? cg.b->getTrue()
                        : perSampleDyn;
                    llvm::Value *sidBit = cg.b->CreateShl(
                        cg.b->getInt32(1), sid);
                    llvm::Value *pixelMask =
                        cg.b->CreateSelect(force, full, hwIn);
                    llvm::Value *sampleMask = cg.b->CreateSelect(
                        force, sidBit, cg.b->CreateAnd(hwIn, sidBit));
                    llvm::Value *inMask = cg.b->CreateAnd(
                        cg.b->CreateSelect(isPerSample, sampleMask, pixelMask),
                        effSm);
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
    llvm::BasicBlock *meshRetBB = nullptr;
    if (isGS) {
        const uint32_t invocationCount = tu->layout_invocations > 0
            ? (uint32_t)tu->layout_invocations : 1u;
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        llvm::Type *f32 = llvm::Type::getFloatTy(ctx);
        llvm::Type *cullArrTy = llvm::ArrayType::get(
            f32, MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT);

        /* Allocate Mesh GS emission state in entry block (mem2reg promotes). */
        cg.meshVtxCountPtr = cg.b->CreateAlloca(i32, nullptr, "mesh.vtx_cnt");
        cg.meshPrimCountPtr = cg.b->CreateAlloca(i32, nullptr, "mesh.prim_cnt");
        cg.meshStripCountPtr = cg.b->CreateAlloca(i32, nullptr, "mesh.strip_cnt");
        cg.meshEmitCountPtr = cg.b->CreateAlloca(i32, nullptr, "mesh.emit_cnt");
        cg.meshPrevV0Ptr = cg.b->CreateAlloca(i32, nullptr, "mesh.prev_v0");
        cg.meshPrevV1Ptr = cg.b->CreateAlloca(i32, nullptr, "mesh.prev_v1");
        cg.meshPrevCull0Ptr = cg.b->CreateAlloca(cullArrTy, nullptr, "mesh.prev_cull0");
        cg.meshPrevCull1Ptr = cg.b->CreateAlloca(cullArrTy, nullptr, "mesh.prev_cull1");

        /* Load runtime mesh_flags + primitives_per_instance from gather params. */
        llvm::Value *gp32 = cg.geometryGatherParamsPtr
            ? cg.b->CreateBitCast(cg.geometryGatherParamsPtr, i32->getPointerTo(1))
            : nullptr;
        cg.meshFlagsVal = gp32
            ? static_cast<llvm::Value *>(cg.b->CreateAlignedLoad(
                  i32,
                  cg.b->CreateGEP(i32, gp32,
                                  cg.b->getInt32((uint32_t)(offsetof(MGLAIRGSGatherParams, mesh_flags) / 4u))),
                  llvm::Align(4)))
            : static_cast<llvm::Value *>(cg.b->getInt32(0));

        /* Grid is (primsPerInst, invocations, instances):
         *   tgPos.x = primInInst, tgPos.y = invocId, tgPos.z = instId. */
        llvm::Value *tgX = cg.threadPos
            ? cg.b->CreateExtractElement(cg.threadPos, cg.b->getInt32(0))
            : cg.b->getInt32(0);
        llvm::Value *tgY = cg.threadPos
            ? cg.b->CreateExtractElement(cg.threadPos, cg.b->getInt32(1))
            : cg.b->getInt32(0);
        llvm::Value *tgZ = cg.threadPos
            ? cg.b->CreateExtractElement(cg.threadPos, cg.b->getInt32(2))
            : cg.b->getInt32(0);
        llvm::Value *primsPerInst = gp32
            ? static_cast<llvm::Value *>(cg.b->CreateAlignedLoad(
                  i32, cg.b->CreateGEP(i32, gp32, cg.b->getInt32(1)),
                  llvm::Align(4)))
            : static_cast<llvm::Value *>(cg.b->getInt32(1));
        llvm::Value *safePrims = cg.b->CreateSelect(
            cg.b->CreateICmpEQ(primsPerInst, cg.b->getInt32(0)),
            cg.b->getInt32(1), primsPerInst);
        llvm::Value *globalPrim = cg.b->CreateAdd(
            cg.b->CreateMul(tgZ, safePrims), tgX);
        cg.geometryPrimitiveId = globalPrim;
        cg.geometryInvocationId = tgY;
        cg.geometryWorkItemId = cg.b->CreateAdd(
            cg.b->CreateMul(globalPrim, cg.b->getInt32(invocationCount)), tgY);

        switch (tu->layout_primitive) {
        case MGL_AST_GS_IN_POINTS: cg.geometryInputVertices = 1u; break;
        case MGL_AST_GS_IN_LINES: cg.geometryInputVertices = 2u; break;
        case MGL_AST_GS_IN_LINES_ADJACENCY: cg.geometryInputVertices = 4u; break;
        case MGL_AST_GS_IN_TRIANGLES_ADJACENCY: cg.geometryInputVertices = 6u; break;
        default: cg.geometryInputVertices = 3u; break;
        }
        cg.geometryOutputType = tu->layout_primitive_out;
        /* A zero/unspecified max_vertices GS is a valid no-output program.
         * Keep the zero in geometryMaxVertices so EmitVertex stays a no-op,
         * while Metal's air.mesh_type_info requires >= 1. */
        cg.geometryMaxVertices = tu->layout_max_vertices >= 0
            ? (uint32_t)tu->layout_max_vertices : 0u;
        const MGLAIRGSOutputPrimitive outPrim =
            airGSOutputFromAST(cg.geometryOutputType);
        cg.geometryOutputVertices =
            mglAIRGSExpandedVertices(outPrim, cg.geometryMaxVertices);
        cg.geometryRecordCount =
            mglAIRGSRecordsPerPrimitive(outPrim, cg.geometryMaxVertices);

        uint32_t mMaxV = cg.geometryMaxVertices ? cg.geometryMaxVertices : 1u;
        if (mMaxV > 256u) mMaxV = 256u;
        uint32_t mMaxP = mMaxV;
        if (cg.geometryOutputType == MGL_AST_GS_OUT_LINE_STRIP)
            mMaxP = (mMaxV >= 2u) ? (mMaxV - 1u) : 1u;
        else if (cg.geometryOutputType != MGL_AST_GS_OUT_POINTS)
            mMaxP = (mMaxV >= 3u) ? (mMaxV - 2u) : 1u;
        if (mMaxP == 0u) mMaxP = 1u;
        if (mMaxP > 512u) mMaxP = 512u;
        cg.meshMaxVertices = mMaxV;
        cg.meshMaxPrimitives = mMaxP;
        cg.meshClipCount =
            (irClipCount > 0u ||
             mglFrontendBuiltinUsed(&mod, tu, "gl_ClipDistance") != 0)
                ? MGL_MAX_CLIP_DISTANCES
                : 0u;
        cg.meshUsesLayer = mglFrontendBuiltinUsed(&mod, tu, "gl_Layer") != 0;
        cg.meshUsesViewport = mglFrontendBuiltinUsed(&mod, tu, "gl_ViewportIndex") != 0;

        /* Count builtins first, then assign deterministic 0-based
         * air.mesh_vertex_data indices within Metal's 124-scalar mesh
         * vertex+primitive output limit (matching air_metadata.cpp one-for-one).
         * XFB-only outputs beyond 124 scalars still write to stage-out via
         * storeGeometryVaryings without overflowing the Metal raster limit. */
        const bool gsUsesPrimId = mglFrontendBuiltinUsed(&mod, tu, "gl_PrimitiveID") != 0;
        uint32_t meshScalars = 4u; /* air.position (float4) */
        meshScalars += cg.meshClipCount * 2u; /* air.clip_distance + vertex_data copy */
        if (cg.meshUsesLayer) meshScalars += 1u;
        if (cg.meshUsesViewport) meshScalars += 1u;
        if (gsUsesPrimId) meshScalars += 2u;

        uint32_t nextDataIdx = 0u;
        for (VarSym &v : syms) {
            if (v.kind != VarSym::OUTPUT || v.location == UINT32_MAX ||
                v.stream != 0)
                continue;
            const VaryingExpansion ve = varyingExpansion(v.type);
            const MType outTy = varyingFieldType(ve.fieldType, /*has_gs=*/true);
            const uint32_t w = outTy.lanes() * outTy.matrixCols();
            const uint32_t varScalars = ve.count * w;
            if (meshScalars + varScalars > 124u)
                continue;
            meshScalars += varScalars;
            cg.meshLocToDataIdx[v.location] = nextDataIdx;
            nextDataIdx += ve.count;
        }

        cg.meshEmitPointSize =
            (cg.geometryOutputType == MGL_AST_GS_OUT_POINTS) &&
            (meshScalars + 1u <= 124u);
        if (cg.meshEmitPointSize) {
            meshScalars += 1u;
        } else if (cg.geometryOutputType == MGL_AST_GS_OUT_POINTS) {
            /* Point GS at the 124-scalar Metal mesh limit cannot add air.point_size;
             * emit each point as a 2-triangle quad (4 vertices, 2 tris per point). */
            uint32_t quadV = mMaxV * 4u;
            if (quadV > 256u) quadV = 256u;
            cg.meshMaxVertices = quadV;
            cg.meshMaxPrimitives = (quadV / 4u) * 2u;
            if (cg.meshMaxPrimitives < 2u) cg.meshMaxPrimitives = 2u;
        }
        cg.meshUsesPrimId = gsUsesPrimId || (meshScalars + 2u <= 124u);
        if (cg.meshClipCount > 0u) {
            cg.meshClipDataIdx0 = nextDataIdx;
            nextDataIdx += cg.meshClipCount;
        }
        cg.meshPrimIdDataIdx = cg.meshUsesPrimId ? nextDataIdx++ : UINT32_MAX;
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
        auto addOut = [&](const std::string &name, const MType &ty,
                          const MGLIRType *irTy = nullptr) {
            if (name.empty() || cg.outPtrs.count(name)) return;
            llvm::Type *lty = (irTy && (irTy->kind == MGLIR_TYPE_STRUCT ||
                                        (irTy->kind == MGLIR_TYPE_ARRAY &&
                                         irTy->elem_type &&
                                         irTy->elem_type->kind == MGLIR_TYPE_STRUCT)))
                ? llvmTypeFromIR(irTy, ctx) : llvmType(ty, ctx);
            cg.outPtrs[name] =
                cg.b->CreateAlloca(lty, nullptr, name + ".out");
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
            if (isStageOut) addOut(mgl::air::lvalueStorageKey(v), v.type, v.irType);
        }
        if ((isVS || isTES || isTESCompute) && !isGS) {
            MType pos;
            pos.scalar = MGLIR_SCALAR_FLOAT;
            pos.vec = 4;
            addOut("gl_Position", pos);
        }
        if (usesFragDepth ||
            (stage == MGL_STAGE_FRAGMENT && mod.writes_frag_depth != 0 &&
             opt.no_frag_depth)) {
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
        if (useFastMath) {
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
        fc.bufferStrides = cg.bufferStrides;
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
        if (isConst && gs->type && gs->type->kind == MGLIR_TYPE_ARRAY &&
            gs->type->array_size > 0) {
            if (auto *initConst = llvm::dyn_cast<llvm::Constant>(gv)) {
                auto *cglob = new llvm::GlobalVariable(
                    module, initConst->getType(), /*isConstant=*/true,
                    llvm::GlobalValue::InternalLinkage, initConst,
                    std::string(d->name) + ".const", nullptr,
                    llvm::GlobalValue::NotThreadLocal, /*AddressSpace=*/2);
                cglob->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
                cglob->setAlignment(llvm::Align(16));
                cg.arrayMem[d->name] = cglob;
                cg.arrayMemTypes[d->name] = initConst->getType();
                continue;
            }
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
    if (isGS && meshTidInTg) {
        llvm::BasicBlock *meshWorkBB =
            llvm::BasicBlock::Create(ctx, "mesh.work", fn);
        cg.meshEpilogueBB =
            llvm::BasicBlock::Create(ctx, "mesh.epilogue", fn);
        meshRetBB =
            llvm::BasicBlock::Create(ctx, "mesh.ret", fn);
        b.CreateCondBr(b.CreateICmpEQ(meshTidInTg, b.getInt32(0)),
                       meshWorkBB, meshRetBB);
        b.SetInsertPoint(meshWorkBB);
        b.CreateStore(b.getInt32(0), cg.meshVtxCountPtr);
        b.CreateStore(b.getInt32(0), cg.meshPrimCountPtr);
        b.CreateStore(b.getInt32(0), cg.meshStripCountPtr);
        b.CreateStore(b.getInt32(0), cg.meshEmitCountPtr);
        b.CreateStore(b.getInt32(0), cg.meshPrevV0Ptr);
        b.CreateStore(b.getInt32(0), cg.meshPrevV1Ptr);
        llvm::Value *defCull = defaultCullDistances(cg);
        b.CreateStore(defCull, cg.meshPrevCull0Ptr);
        b.CreateStore(defCull, cg.meshPrevCull1Ptr);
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
    if (isGS && cg.meshEpilogueBB && meshRetBB) {
        if (cg.err != 2 && !b.GetInsertBlock()->getTerminator()) {
            b.CreateBr(cg.meshEpilogueBB);
        }
        b.SetInsertPoint(cg.meshEpilogueBB);
        llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
        llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
        llvm::Type *voidTy = llvm::Type::getVoidTy(ctx);
        if (cg.geometryXfbMetaPtr && cg.geometryCountPtr &&
            cg.geometryWorkItemId && cg.meshFlagsVal) {
            llvm::Value *xfbActiveFlag = b.CreateICmpNE(
                b.CreateAnd(cg.meshFlagsVal,
                            b.getInt32(MGL_AIR_GS_FLAG_XFB_ACTIVE)),
                b.getInt32(0));
            llvm::BasicBlock *xfbCheckBB = llvm::BasicBlock::Create(
                ctx, "gs_mesh_xfb_check", cg.fn);
            llvm::BasicBlock *xfbDoneBB = llvm::BasicBlock::Create(
                ctx, "gs_mesh_xfb_done", cg.fn);
            b.CreateCondBr(xfbActiveFlag, xfbCheckBB, xfbDoneBB);
            b.SetInsertPoint(xfbCheckBB);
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
                    i32, b.CreateGEP(i32, metaBase, b.getInt32(buf * 4u)),
                    llvm::Align(4));
                llvm::Value *on = b.CreateAnd(
                    match, b.CreateICmpNE(bsStride, b.getInt32(0)));
                fedStride[buf] = bsStride;
                fedPred[buf] = on;
                captureOn = captureOn ? b.CreateOr(captureOn, on) : on;
            }
            llvm::BasicBlock *xfbOnBB = llvm::BasicBlock::Create(
                ctx, "gs_xfb_on", cg.fn);
            b.CreateCondBr(captureOn, xfbOnBB, xfbDoneBB);
            b.SetInsertPoint(xfbOnBB);
            llvm::Value *countsBase = b.CreateBitCast(
                cg.geometryCountPtr, i32->getPointerTo(1));
            llvm::Value *countsOff = b.CreateMul(
                b.CreateZExt(cg.geometryWorkItemId, i64),
                b.getInt64(MGL_AIR_GS_COUNTS_RECORD_WORDS));
            llvm::Value *visible = b.CreateAlignedLoad(
                i32, b.CreateGEP(i32, countsBase, countsOff), llvm::Align(4));
            llvm::Value *hasVisible = b.CreateICmpNE(visible, b.getInt32(0));
            llvm::BasicBlock *xfbVisBB = llvm::BasicBlock::Create(
                ctx, "gs_xfb_vis", cg.fn);
            b.CreateCondBr(hasVisible, xfbVisBB, xfbDoneBB);
            b.SetInsertPoint(xfbVisBB);
            if (cg.geometryXfbVisPtr) {
                llvm::Value *visBase = b.CreateBitCast(
                    cg.geometryXfbVisPtr, i32->getPointerTo(1));
                llvm::Value *visRun = b.CreateMul(
                    cg.geometryWorkItemId,
                    b.getInt32(MGL_AIR_GS_MAX_STREAMS));
                for (uint32_t buf = 0; buf < MGL_AIR_GS_MAX_STREAMS; buf++) {
                    llvm::Value *add = b.CreateSelect(
                        fedPred[buf], b.CreateMul(visible, fedStride[buf]),
                        b.getInt32(0));
                    llvm::Value *visPtr = b.CreateGEP(
                        i32, visBase, b.CreateAdd(visRun, b.getInt32(buf)));
                    llvm::Value *cur = b.CreateAlignedLoad(
                        i32, visPtr, llvm::Align(4));
                    b.CreateAlignedStore(b.CreateAdd(cur, add), visPtr,
                                         llvm::Align(4));
                }
            }
            b.CreateBr(xfbDoneBB);
            b.SetInsertPoint(xfbDoneBB);
        }
        /* Finalize Metal Mesh Shader output primitive count. */
        llvm::Value *finalPrims = b.CreateLoad(i32, cg.meshPrimCountPtr);
        llvm::Value *rDiscard = cg.meshFlagsVal
            ? b.CreateICmpNE(
                  b.CreateAnd(cg.meshFlagsVal,
                              b.getInt32(MGL_AIR_GS_FLAG_RASTER_DISCARD)),
                  b.getInt32(0))
            : b.getInt1(false);
        llvm::Value *outPrims = b.CreateSelect(rDiscard, b.getInt32(0),
                                               finalPrims);
        llvm::FunctionCallee setPrimCountFn = module.getOrInsertFunction(
            "air.set_primitive_count_mesh",
            llvm::FunctionType::get(voidTy, {cg.meshOut->getType(), i32},
                                    false));
        b.CreateCall(setPrimCountFn, {cg.meshOut, outPrims});
        b.CreateBr(meshRetBB);
        b.SetInsertPoint(meshRetBB);
        b.CreateRetVoid();
    } else if (cg.err != 2) {
        if (isKernel) {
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
                                : llvm::UndefValue::get(
                                      isStructVarying(*var)
                                          ? llvmTypeFromIR(var->irType, ctx)
                                          : llvmType(var->type, ctx));
                        if (isStructVarying(*var)) {
                            for (const VaryingStructLeaf &leaf :
                                 varyingStructLeaves(*var)) {
                                llvm::Value *lv =
                                    b.CreateExtractValue(base, leaf.indices);
                                rec = b.CreateInsertValue(rec, lv, ri++);
                            }
                        } else if (isMatrixArray(var->type)) {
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
                    if (wasArray && cg.arrayMem.count(vkey)) {
                        auto memIt = cg.arrayMemTypes.find(vkey);
                        if (memIt != cg.arrayMemTypes.end()) {
                            if (auto *aty = llvm::dyn_cast<llvm::ArrayType>(
                                    memIt->second)) {
                                for (uint32_t ei = 0; ei < varying->type.arr;
                                     ++ei) {
                                    llvm::Value *ep = arrayMemGEP(
                                        cg, vkey, cg.arrayMem[vkey],
                                        b.getInt32(ei));
                                    llvm::Value *elem = b.CreateAlignedLoad(
                                        aty->getElementType(), ep,
                                        bufferLeafAlign(aty->getElementType()));
                                    if (mt.isMatrix() && mt.cols > 0) {
                                        MType colTy = matrixColumnType(mt);
                                        for (uint32_t c = 0; c < mt.cols; c++) {
                                            llvm::Value *col =
                                                elem->getType()->isArrayTy()
                                                    ? b.CreateExtractValue(elem,
                                                                           c)
                                                    : elem;
                                            storeRecordSlot(
                                                varying->location +
                                                    ei * mt.cols + c,
                                                colTy, col);
                                        }
                                    } else {
                                        storeRecordSlot(varying->location + ei,
                                                        mt, elem);
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    llvm::Value *value = cg.lvalues.count(vkey)
                        ? cg.lvalues[vkey]
                        : llvm::UndefValue::get(llvmType(varying->type, ctx));
                    if (wasArray) {
                        for (uint32_t ei = 0; ei < varying->type.arr; ++ei) {
                            llvm::Value *elem =
                                value->getType()->isArrayTy()
                                    ? b.CreateExtractValue(value, ei)
                                    : value;
                            if (mt.isMatrix() && mt.cols > 0) {
                                MType colTy = matrixColumnType(mt);
                                for (uint32_t c = 0; c < mt.cols; c++) {
                                    llvm::Value *col =
                                        elem->getType()->isArrayTy()
                                            ? b.CreateExtractValue(elem, c)
                                            : elem;
                                    storeRecordSlot(
                                        varying->location + ei * mt.cols + c,
                                        colTy, col);
                                }
                            } else {
                                storeRecordSlot(varying->location + ei, mt,
                                                elem);
                            }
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

    AirMetadataContext mc = {
        opt, stage, has_gs, advancedBlendEquation, attrib_names,
        tessPatchVertices, sparseResidencyBufferIndex,
        isVS, isTCS, isTES, isGS, isCompute, isCapture, isTessCapture,
        isCullCapture, isTESVertex, ifaceGs, isTESCompute, isKernel,
        tu, mod, needsBufferSizeBuffer, sharedMemoryBytes, hasSharedMem,
        usesCullDistance, needsDrawParams, usesPointSizeParams, activeCullCount,
        usesCullDistancePassthrough, usesFragmentCullDistance,
        activeClipCount, usesFragmentClipDistance,
        runtimeArraySizeBufferIndex, uniforms, bufferSize, syms,
        ssboCount, uboCount, acCount, texCount, imageCount, texArgSlots,
        needsSamplerWrapBuf, needsLodBias, needsSparseResidency,
        needsBindlessHeap, useSamplerArgBuf, totalSamplerSlots,
        tessCaptureStride, vsXfbCaptureStride,
        ctx, module, varyings, fragOutputs, logicTargets,
        usesFragCoord, needFragPos, usesFrontFacing, usesPointCoord, usesFragDepth,
        usesPrimitiveId, primitiveIdFromVarying, usesLayer,
        usesViewportIndex, usesSampleID, usesSamplePosition,
        usesSampleMaskIn, postDepthMaskIn, usesSampleMask,
        needSampleID, needFragCoordParams, needParamsBuffer,
        usesWorkGroupID, usesNumWorkGroups, usesLocalInvocationID,
        usesLocalInvocationIndex, usesLocalInvocation, usesLayerViewport,
        usesPointSize, emitClipDistanceOutputs, usesTesVertexCull,
        retElems, paramTys, hasBuffer, attrCount, slotLayout,
        hasBufferArgIdx, cullBufferArgIdx, cullParamsArgIdx,
        fn, controlPointGetter, cg,
        metallib_out, size_out, err_buf, err_cap,
    };
    mglAirDebugEnd(cg);
    int rc = emitAirMetadataAndSerialize(mc);
    if (own_session)
        mglFrontendSessionDestroy(sess);
    return rc;
}

} /* namespace mgl::air */
