/* SPDX-License-Identifier: LGPL-3.0-only */
/*
 * v2_tess_general.cpp
 * MGL - Pure-v2 general Tessellation executor.
 *
 * Runs VS capture -> optional TCS compute -> Native post-tessellation /
 * TES render-vertex / TES compute (with optional XFB pack, passthrough VS
 * rasterization, or direct Tess -> AIR Mesh GS handoff) directly on r.v2Queue
 * using synced v2 MGLBlock* state.
 * Zero legacy ProcessGLState, zero cb->waitUntilCompleted(), zero glm_context.h.
 */

#ifndef MGL_PLATFORM_SHELL_SMOKE
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#endif

#include "mgl_render_api_v2.h"

#include "encoder_shadow.h"
#include "mgl_air_tess_abi.h"
#include "mgl_buffer_backend.h"
#include "mgl_buffer_slots.h"
#include "mgl_draw_tess.h"
#include "mgl_program_backend.h"
#include "mgl_program_reflection.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_draw.h"
#include "mgl_shader_abi.h"
#include "mgl_state_blocks.h"
#include "mgl_tess_domain.h"
#include "mgl_types_buffer.h"
#include "mgl_types_program.h"
#include "resource_table.h"

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
void mglRecordActivePrimitiveQueryDraw(GLMContext ctx,
                                       GLuint64 generated,
                                       GLuint64 written);
void mglRecordActiveGeometryShaderQueryDraw(GLMContext ctx,
                                            GLuint64 invocations,
                                            GLuint64 primitivesEmitted);
GLboolean mglHasActivePrimitiveQuery(GLMContext ctx);
GLboolean mglHasActiveGeometryShaderQuery(GLMContext ctx);
MGLShaderResource *mglProgramFindStageOutputForXFBName(Program *program,
                                                       int stage,
                                                       const char *name);
GLboolean mglTransformFeedbackArrayElement(const char *name,
                                           GLboolean *outIsElement,
                                           GLuint *outElement);
TransformFeedback *mglContextTransformFeedback(GLMContext ctx);
BufferBaseTarget *mglContextXFBBufferBinding(GLMContext ctx, unsigned index);
}

#ifndef MGL_PLATFORM_SHELL_SMOKE

namespace {

struct V2TessAutoreleaseScope {
    NS::AutoreleasePool *pool;
    V2TessAutoreleaseScope() : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~V2TessAutoreleaseScope() { if (pool) pool->release(); }
};

struct V2TessCaches {
    std::mutex mutex;
    std::unordered_map<uint64_t, MTL::ComputePipelineState *> compute_psos;
    std::unordered_map<uint64_t, MTL::Function *> ptvs_funcs;
    std::unordered_map<uint64_t, MTL::Library *> ptvs_libs;
};

V2TessCaches &tessCaches() {
    static V2TessCaches *s = new V2TessCaches();
    return *s;
}

static MTL::ComputePipelineState *tessGetComputePSO(MTL::Device *device,
                                                    MTL::Function *fn,
                                                    uint64_t key) {
    if (!device || !fn) return nullptr;
    V2TessCaches &c = tessCaches();
    {
        std::lock_guard<std::mutex> lk(c.mutex);
        auto it = c.compute_psos.find(key);
        if (it != c.compute_psos.end()) return it->second;
    }
    NS::Error *err = nullptr;
    MTL::ComputePipelineState *pso = device->newComputePipelineState(fn, &err);
    if (!pso) {
        if (err && std::getenv("MGL_V2_TESS_TRACE")) {
            std::fprintf(stderr, "[V2_TESS] compute PSO error: %s\n",
                         err->localizedDescription() ? err->localizedDescription()->utf8String() : "?");
        }
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(c.mutex);
    auto &slot = c.compute_psos[key];
    if (slot) {
        pso->release();
        return slot;
    }
    slot = pso;
    return pso;
}

static uint16_t floatToHalf(float f) {
    if (std::isnan(f) || f <= 0.0f) return 0u;
    if (f > 64.0f) f = 64.0f;
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static void readFactorRecordExact(const uint8_t *rec,
                                  float outer[4],
                                  float inner[2]) {
    const float *ef = reinterpret_cast<const float *>(
        rec + MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET);
    for (int i = 0; i < 4; ++i) outer[i] = ef[i];
    for (int i = 0; i < 2; ++i) inner[i] = ef[4 + i];
}

static uint32_t tessModeVertsPerPrim(const Program *tes) {
    if (!tes) return 3u;
    if (tes->tess_gen_point_mode) return 1u;
    if (tes->tess_gen_mode == GL_ISOLINES) return 2u;
    return 3u;
}

static uint32_t tessModeMtlPrim(const Program *tes) {
    if (!tes) return 3u; /* Triangle */
    if (tes->tess_gen_point_mode) return 0u; /* Point */
    if (tes->tess_gen_mode == GL_ISOLINES) return 1u; /* Line */
    return 3u; /* Triangle */
}

static void fillTessFactorInput(const Program *tes,
                                const uint8_t *rec,
                                MGLTessFactorInput *out) {
    std::memset(out, 0, sizeof(*out));
    out->gen_mode = tes->tess_gen_mode ? tes->tess_gen_mode : GL_TRIANGLES;
    out->spacing = tes->tess_gen_spacing ? tes->tess_gen_spacing : GL_EQUAL;
    out->winding = tes->tess_gen_vertex_order ? tes->tess_gen_vertex_order : GL_CCW;
    out->point_mode = tes->tess_gen_point_mode ? 1u : 0u;
    readFactorRecordExact(rec, out->outer, out->inner);
}

static uint64_t countGeneratedPrimitives(const Program *tes,
                                         const uint8_t *factorBytes,
                                         uint32_t patchCount,
                                         uint32_t instances) {
    const uint32_t vpp = tessModeVertsPerPrim(tes);
    if (!factorBytes || patchCount == 0u || instances == 0u || vpp == 0u) return 0u;
    uint64_t totalItems = 0u;
    for (uint32_t i = 0u; i < instances; ++i) {
        for (uint32_t p = 0u; p < patchCount; ++p) {
            const uint8_t *rec = factorBytes +
                (static_cast<size_t>(i) * patchCount + p) * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
            MGLTessFactorInput in{};
            fillTessFactorInput(tes, rec, &in);
            totalItems += mglTessDomainVertexCount(&in);
        }
    }
    return totalItems / vpp;
}

static bool isCoreTcsSlot(uint32_t slot) {
    return slot == MGL_AIR_TESS_SLOT_TCS_STAGE_IN ||
           slot == MGL_AIR_TESS_SLOT_TESS_FACTOR ||
           slot == MGL_AIR_TESS_SLOT_PATCH_OUT ||
           slot == MGL_AIR_TESS_SLOT_TCS_OUTPUT ||
           slot == MGL_AIR_TESS_SLOT_INDIRECT;
}

static bool isCoreTesNativeSlot(uint32_t slot) {
    return slot == 0u ||
           slot == MGL_AIR_TESS_SLOT_PATCH_OUT ||
           slot == MGL_AIR_TESS_SLOT_PATCH_INFO ||
           slot == MGL_AIR_TESS_SLOT_GL_IN;
}

static bool isCoreTesVertexSlot(uint32_t slot) {
    return slot == MGL_AIR_TESS_SLOT_TESS_FACTOR ||
           slot == MGL_AIR_TESS_SLOT_PATCH_OUT ||
           slot == MGL_AIR_TESS_SLOT_TCS_OUTPUT ||
           slot == MGL_AIR_TESS_SLOT_INDIRECT ||
           slot == MGL_AIR_TESS_SLOT_GL_IN;
}

static bool isCoreTesComputeSlot(uint32_t slot) {
    return slot == MGL_AIR_TESS_SLOT_XFB_OUT ||
           slot == MGL_AIR_TESS_SLOT_TCS_STAGE_IN ||
           slot == MGL_AIR_TESS_SLOT_GATHER_PARAMS ||
           slot == MGL_AIR_TESS_SLOT_TESS_FACTOR ||
           slot == MGL_AIR_TESS_SLOT_PATCH_OUT ||
           slot == MGL_AIR_TESS_SLOT_TCS_OUTPUT ||
           slot == MGL_AIR_TESS_SLOT_INDIRECT ||
           slot == MGL_AIR_TESS_SLOT_GATHER_INDEX;
}

static void bindStageResourcesCompute(MTL::ComputeCommandEncoder *cenc,
                                      MGLResourceTable *res_tbl,
                                      const MGLBlockResources *rb,
                                      uint8_t stage,
                                      bool (*isReserved)(uint32_t)) {
    if (!cenc || !res_tbl || !rb) return;
    const uint32_t tc = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
        ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
    for (uint32_t i = 0u; i < tc; ++i) {
        const MGLTextureBindingSlot &ts = rb->texture_slots[i];
        if (ts.stage != stage) continue;
        if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (void *mt = mglResourceTableGetObject(res_tbl, ts.texture_id)) {
                cenc->setTexture(static_cast<MTL::Texture *>(mt), ts.metal_slot);
            }
        }
        if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
            if (void *ms = mglResourceTableGetObject(res_tbl, ts.sampler_id)) {
                cenc->setSamplerState(static_cast<MTL::SamplerState *>(ms), ts.metal_slot);
            }
        }
    }
    const uint32_t bc = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
        ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
    for (uint32_t i = 0u; i < bc; ++i) {
        const MGLBufferBindingSlot &bs = rb->buffer_slots[i];
        if (bs.stage != stage) continue;
        if (isReserved && isReserved(bs.metal_slot)) continue;
        if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
            if (void *mb = mglResourceTableGetObject(res_tbl, bs.buffer_id)) {
                cenc->setBuffer(static_cast<MTL::Buffer *>(mb), bs.offset, bs.metal_slot);
            }
        }
    }
}

static void bindStageResourcesVertex(MTL::RenderCommandEncoder *renc,
                                     MGLResourceTable *res_tbl,
                                     const MGLBlockResources *rb,
                                     uint8_t stage,
                                     bool (*isReserved)(uint32_t)) {
    if (!renc || !res_tbl || !rb) return;
    const uint32_t tc = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
        ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
    for (uint32_t i = 0u; i < tc; ++i) {
        const MGLTextureBindingSlot &ts = rb->texture_slots[i];
        if (ts.stage != stage) continue;
        if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (void *mt = mglResourceTableGetObject(res_tbl, ts.texture_id)) {
                renc->setVertexTexture(static_cast<MTL::Texture *>(mt), ts.metal_slot);
            }
        }
        if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
            if (void *ms = mglResourceTableGetObject(res_tbl, ts.sampler_id)) {
                renc->setVertexSamplerState(static_cast<MTL::SamplerState *>(ms), ts.metal_slot);
            }
        }
    }
    const uint32_t bc = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
        ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
    for (uint32_t i = 0u; i < bc; ++i) {
        const MGLBufferBindingSlot &bs = rb->buffer_slots[i];
        if (bs.stage != stage) continue;
        if (isReserved && isReserved(bs.metal_slot)) continue;
        if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
            if (void *mb = mglResourceTableGetObject(res_tbl, bs.buffer_id)) {
                renc->setVertexBuffer(static_cast<MTL::Buffer *>(mb), bs.offset, bs.metal_slot);
            }
        }
    }
}

/* ---- TES compute passthrough VS builder (cached per program version) ---- */

static bool ptvsSkipBuiltin(const MGLShaderResource *r) {
    if (!r || !r->name) return true;
    if (std::strncmp(r->name, "gl_", 3) == 0) return true;
    return r->location >= 0x0fffffffu;
}

static bool ptvsNeedsFlat(GLenum ty) {
    switch (ty) {
        case GL_INT: case GL_INT_VEC2: case GL_INT_VEC3: case GL_INT_VEC4:
        case GL_UNSIGNED_INT: case GL_UNSIGNED_INT_VEC2:
        case GL_UNSIGNED_INT_VEC3: case GL_UNSIGNED_INT_VEC4:
        case GL_BOOL: case GL_BOOL_VEC2: case GL_BOOL_VEC3: case GL_BOOL_VEC4:
            return true;
        default:
            return false;
    }
}

static const char *ptvsFloatType(GLenum ty) {
    switch (ty) {
        case GL_FLOAT: case GL_INT: case GL_UNSIGNED_INT: case GL_BOOL: case GL_DOUBLE:
            return "float";
        case GL_FLOAT_VEC2: case GL_INT_VEC2: case GL_UNSIGNED_INT_VEC2:
        case GL_BOOL_VEC2: case GL_DOUBLE_VEC2:
            return "vec2";
        case GL_FLOAT_VEC3: case GL_INT_VEC3: case GL_UNSIGNED_INT_VEC3:
        case GL_BOOL_VEC3: case GL_DOUBLE_VEC3:
            return "vec3";
        case GL_FLOAT_VEC4: case GL_INT_VEC4: case GL_UNSIGNED_INT_VEC4:
        case GL_BOOL_VEC4: case GL_DOUBLE_VEC4:
            return "vec4";
        default:
            return nullptr;
    }
}

static const char *ptvsSwizzle(GLenum ty) {
    switch (ty) {
        case GL_FLOAT: case GL_INT: case GL_UNSIGNED_INT: case GL_BOOL: case GL_DOUBLE:
            return ".x";
        case GL_FLOAT_VEC2: case GL_INT_VEC2: case GL_UNSIGNED_INT_VEC2:
        case GL_BOOL_VEC2: case GL_DOUBLE_VEC2:
            return ".xy";
        case GL_FLOAT_VEC3: case GL_INT_VEC3: case GL_UNSIGNED_INT_VEC3:
        case GL_BOOL_VEC3: case GL_DOUBLE_VEC3:
            return ".xyz";
        case GL_FLOAT_VEC4: case GL_INT_VEC4: case GL_UNSIGNED_INT_VEC4:
        case GL_BOOL_VEC4: case GL_DOUBLE_VEC4:
            return ".xyzw";
        default:
            return nullptr;
    }
}

static void ptvsMatrixShape(GLenum ty, uint32_t *cols, uint32_t *rows) {
    *cols = 0u; *rows = 0u;
    switch (ty) {
        case GL_FLOAT_MAT2: case GL_DOUBLE_MAT2: *cols = 2u; *rows = 2u; break;
        case GL_FLOAT_MAT3: case GL_DOUBLE_MAT3: *cols = 3u; *rows = 3u; break;
        case GL_FLOAT_MAT4: case GL_DOUBLE_MAT4: *cols = 4u; *rows = 4u; break;
        case GL_FLOAT_MAT2x3: case GL_DOUBLE_MAT2x3: *cols = 2u; *rows = 3u; break;
        case GL_FLOAT_MAT2x4: case GL_DOUBLE_MAT2x4: *cols = 2u; *rows = 4u; break;
        case GL_FLOAT_MAT3x2: case GL_DOUBLE_MAT3x2: *cols = 3u; *rows = 2u; break;
        case GL_FLOAT_MAT3x4: case GL_DOUBLE_MAT3x4: *cols = 3u; *rows = 4u; break;
        case GL_FLOAT_MAT4x2: case GL_DOUBLE_MAT4x2: *cols = 4u; *rows = 2u; break;
        case GL_FLOAT_MAT4x3: case GL_DOUBLE_MAT4x3: *cols = 4u; *rows = 3u; break;
        default: break;
    }
}

static MTL::Function *tesGetOrCompilePassthroughVS(MTL::Device *device,
                                                   const Program *tes,
                                                   uint32_t tesOutStride,
                                                   uint64_t *outKey) {
    if (!device || !tes || tesOutStride == 0u) return nullptr;
    const uint32_t tesBuiltins =
        mglProgramStageBuiltinMask(tes, _TESS_EVALUATION_SHADER);
    const bool writeLayerVp =
        (tesBuiltins & (MGL_AIR_BUILTIN_LAYER | MGL_AIR_BUILTIN_VIEWPORT_INDEX)) != 0u;
    const MGLProgramBackend *pbe = mglProgramBackendView(tes);
    const uint64_t key =
        (pbe ? ((pbe->pipeline_cache_instance_id << 20) ^
                (pbe->pipeline_cache_generation + 1u))
             : reinterpret_cast<uintptr_t>(tes)) ^
        (static_cast<uint64_t>(tesOutStride) << 40) ^
        (static_cast<uint64_t>(tes->tess_cull_distance_count) << 52) ^
        (static_cast<uint64_t>(tes->tess_gen_point_mode ? 1u : 0u) << 56) ^
        (static_cast<uint64_t>(tes->tess_gen_mode == GL_ISOLINES ? 1u : 0u) << 57) ^
        (static_cast<uint64_t>(writeLayerVp ? 1u : 0u) << 58);
    if (outKey) *outKey = key;

    V2TessCaches &c = tessCaches();
    {
        std::lock_guard<std::mutex> lk(c.mutex);
        auto it = c.ptvs_funcs.find(key);
        if (it != c.ptvs_funcs.end()) return it->second;
    }

    const MGLShaderResourceList *outputs =
        &tes->shader_resources_list[_TESS_EVALUATION_SHADER][_STAGE_OUTPUT_RES];
    const uint32_t vec4Stride = tesOutStride / 16u;
    const bool writePointSize = (tes->tess_gen_point_mode != GL_FALSE);
    const bool hasClip = (tes->clip_distance_count > 0u);

    std::string src;
    src.reserve(4096u);
    src += "#version 460 core\n";
    if (writeLayerVp) {
        src += "#extension GL_ARB_shader_viewport_layer_array : enable\n";
    }
    src += "layout(std430, binding = 0) buffer MGLTESOutput {\n"
           "    vec4 records[];\n"
           "} mgl_tes_output;\n";
    if (hasClip) {
        src += "out float gl_ClipDistance[" +
               std::to_string(MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT) + "];\n";
    }

    struct OutDecl {
        uint32_t loc;
        uint32_t cols;
        uint32_t rows;
        uint32_t arrayElems;
        GLenum glType;
    };
    std::vector<OutDecl> decls;
    if (outputs && outputs->list) {
        for (GLuint i = 0u; i < outputs->count; ++i) {
            const MGLShaderResource *o = &outputs->list[i];
            if (o->is_per_patch || ptvsSkipBuiltin(o)) continue;
            uint32_t mc = 0u, mr = 0u;
            ptvsMatrixShape(o->gl_type, &mc, &mr);
            const uint32_t elems = (o->is_array && o->gl_array_size > 1)
                ? static_cast<uint32_t>(o->gl_array_size) : 1u;
            decls.push_back({static_cast<uint32_t>(o->location), mc, mr, elems, o->gl_type});
            if (mc > 0u) {
                const char *colTy = (mr == 2u) ? "vec2" : (mr == 3u ? "vec3" : "vec4");
                for (uint32_t e = 0u; e < elems; ++e) {
                    for (uint32_t col = 0u; col < mc; ++col) {
                        const uint32_t loc = static_cast<uint32_t>(o->location) + e * mc + col;
                        src += "layout(location = " + std::to_string(loc) +
                               ") out " + colTy + " mgl_o_" + std::to_string(i) +
                               "_" + std::to_string(e) + "_c" + std::to_string(col) + ";\n";
                    }
                }
            } else {
                const char *ty = ptvsFloatType(o->gl_type);
                if (!ty) continue;
                const char *flat = ptvsNeedsFlat(o->gl_type) ? "flat " : "";
                for (uint32_t e = 0u; e < elems; ++e) {
                    const uint32_t loc = static_cast<uint32_t>(o->location) + e;
                    src += "layout(location = " + std::to_string(loc) +
                           ") " + flat + "out " + ty + " mgl_o_" +
                           std::to_string(i) + "_" + std::to_string(e) + ";\n";
                }
            }
        }
    }

    src += "void main() {\n"
           "    int mgl_base = gl_VertexID * " + std::to_string(vec4Stride) + ";\n"
           "    gl_Position = mgl_tes_output.records[mgl_base];\n";
    if (writePointSize) {
        src += "    gl_PointSize = mgl_tes_output.records[mgl_base + 1].x;\n";
    }
    if (writeLayerVp) {
        const uint32_t ls = MGL_AIR_PER_VERTEX_LAYER_OFFSET / 16u;
        src += "    vec4 mgl_lv = mgl_tes_output.records[mgl_base + " + std::to_string(ls) + "];\n"
               "    gl_Layer = floatBitsToInt(mgl_lv.y);\n"
               "    gl_ViewportIndex = floatBitsToInt(mgl_lv.z);\n";
    }
    if (hasClip) {
        const uint32_t cs = MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET / 16u;
        src += "    vec4 mgl_clip0 = mgl_tes_output.records[mgl_base + " + std::to_string(cs) + "];\n"
               "    vec4 mgl_clip1 = mgl_tes_output.records[mgl_base + " + std::to_string(cs + 1u) + "];\n"
               "    gl_ClipDistance[0] = mgl_clip0.x;\n"
               "    gl_ClipDistance[1] = mgl_clip0.y;\n"
               "    gl_ClipDistance[2] = mgl_clip0.z;\n"
               "    gl_ClipDistance[3] = mgl_clip0.w;\n"
               "    gl_ClipDistance[4] = mgl_clip1.x;\n"
               "    gl_ClipDistance[5] = mgl_clip1.y;\n"
               "    gl_ClipDistance[6] = mgl_clip1.z;\n"
               "    gl_ClipDistance[7] = mgl_clip1.w;\n";
    }
    if (tes->tess_cull_distance_count > 0u) {
        const bool iso = (tes->tess_gen_mode == GL_ISOLINES && !tes->tess_gen_point_mode);
        if (iso) {
            src += "    int mgl_partner = (gl_VertexID ^ 1) * " + std::to_string(vec4Stride) + ";\n"
                   "    vec4 mgl_p0 = mgl_tes_output.records[mgl_partner + 1];\n"
                   "    vec4 mgl_p1 = mgl_tes_output.records[mgl_partner + 2];\n"
                   "    vec4 mgl_p2 = mgl_tes_output.records[mgl_partner + 3];\n";
        }
        src += "    vec4 mgl_c0 = mgl_tes_output.records[mgl_base + 1];\n"
               "    vec4 mgl_c1 = mgl_tes_output.records[mgl_base + 2];\n"
               "    vec4 mgl_c2 = mgl_tes_output.records[mgl_base + 3];\n"
               "    bool mgl_culled = false\n";
        if (iso) {
            src += "        || (mgl_c0.y < 0.0 && mgl_p0.y < 0.0)\n"
                   "        || (mgl_c0.z < 0.0 && mgl_p0.z < 0.0)\n"
                   "        || (mgl_c0.w < 0.0 && mgl_p0.w < 0.0)\n"
                   "        || (mgl_c1.x < 0.0 && mgl_p1.x < 0.0)\n"
                   "        || (mgl_c1.y < 0.0 && mgl_p1.y < 0.0)\n"
                   "        || (mgl_c1.z < 0.0 && mgl_p1.z < 0.0)\n"
                   "        || (mgl_c1.w < 0.0 && mgl_p1.w < 0.0)\n"
                   "        || (mgl_c2.x < 0.0 && mgl_p2.x < 0.0);\n";
        } else {
            src += "        || mgl_c0.y < 0.0 || mgl_c0.z < 0.0 || mgl_c0.w < 0.0\n"
                   "        || mgl_c1.x < 0.0 || mgl_c1.y < 0.0 || mgl_c1.z < 0.0\n"
                   "        || mgl_c1.w < 0.0 || mgl_c2.x < 0.0;\n";
        }
        src += "    if (mgl_culled) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);\n";
    }

    if (outputs && outputs->list) {
        for (GLuint i = 0u; i < outputs->count; ++i) {
            const MGLShaderResource *o = &outputs->list[i];
            if (o->is_per_patch || ptvsSkipBuiltin(o)) continue;
            uint32_t mc = 0u, mr = 0u;
            ptvsMatrixShape(o->gl_type, &mc, &mr);
            const uint32_t elems = (o->is_array && o->gl_array_size > 1)
                ? static_cast<uint32_t>(o->gl_array_size) : 1u;
            const uint32_t baseSlot = MGL_AIR_PER_VERTEX_STRIDE / 16u + static_cast<uint32_t>(o->location);
            if (mc > 0u) {
                const char *sw = (mr == 2u) ? ".xy" : (mr == 3u ? ".xyz" : ".xyzw");
                for (uint32_t e = 0u; e < elems; ++e) {
                    for (uint32_t col = 0u; col < mc; ++col) {
                        const uint32_t slot = baseSlot + e * mc + col;
                        src += "    mgl_o_" + std::to_string(i) + "_" + std::to_string(e) +
                               "_c" + std::to_string(col) +
                               " = mgl_tes_output.records[mgl_base + " + std::to_string(slot) + "]" + sw + ";\n";
                    }
                }
            } else {
                const char *sw = ptvsSwizzle(o->gl_type);
                if (!sw) continue;
                for (uint32_t e = 0u; e < elems; ++e) {
                    const uint32_t slot = baseSlot + e;
                    src += "    mgl_o_" + std::to_string(i) + "_" + std::to_string(e) +
                           " = mgl_tes_output.records[mgl_base + " + std::to_string(slot) + "]" + sw + ";\n";
                }
            }
        }
    }
    src += "}\n";

    unsigned char *airBytes = nullptr;
    size_t airSize = 0u;
    char errText[512] = {0};
    if (mglShaderCompileGLSL(src.c_str(), MGL_STAGE_VERTEX, &airBytes, &airSize,
                             errText, sizeof(errText)) != 0 ||
        !airBytes || airSize == 0u) {
        if (std::getenv("MGL_V2_TESS_TRACE")) {
            std::fprintf(stderr, "[V2_TESS] passthrough VS compile error: %s\n%s\n",
                         errText, src.c_str());
        }
        mglShaderFree(airBytes);
        return nullptr;
    }

    dispatch_data_t dd = dispatch_data_create(
        airBytes, airSize, dispatch_get_global_queue(0, 0),
        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    mglShaderFree(airBytes);
    if (!dd) return nullptr;
    NS::Error *err = nullptr;
    MTL::Library *lib = device->newLibrary(dd, &err);
    dispatch_release(dd);
    if (!lib) return nullptr;
    MTL::Function *fn = lib->newFunction(NS::String::string("main0", NS::UTF8StringEncoding));
    if (!fn) fn = lib->newFunction(NS::String::string("main", NS::UTF8StringEncoding));
    if (!fn) {
        lib->release();
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(c.mutex);
    auto &fslot = c.ptvs_funcs[key];
    if (fslot) {
        fn->release();
        lib->release();
        return fslot;
    }
    fslot = fn;
    c.ptvs_libs[key] = lib;
    return fn;
}

/* ---- TES XFB packing helpers ---- */

struct TesXfbField {
    uint32_t buffer_index;
    uint32_t dst_offset;
    uint32_t src_offset;
    uint32_t gl_type;
    uint32_t field_bytes;
    uint32_t matrix_cols;
    uint32_t matrix_rows;
};

static bool tesResolveXfbVarying(const Program *tes,
                                 const char *name,
                                 uint32_t *outSrcOff,
                                 uint32_t *outGlType,
                                 uint32_t *outElemBytes,
                                 uint32_t *outArrayCount) {
    if (!tes || !name || !name[0]) return false;
    *outArrayCount = 1u;
    if (std::strcmp(name, "gl_Position") == 0) {
        *outSrcOff = MGL_AIR_PER_VERTEX_POSITION_OFFSET;
        *outGlType = GL_FLOAT_VEC4;
        *outElemBytes = 16u;
        return true;
    }
    if (std::strcmp(name, "gl_PointSize") == 0) {
        *outSrcOff = MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET;
        *outGlType = GL_FLOAT;
        *outElemBytes = 4u;
        return true;
    }
    if (std::strncmp(name, "gl_ClipDistance", 15) == 0) {
        GLboolean isEl = GL_FALSE;
        GLuint el = 0u;
        if (!mglTransformFeedbackArrayElement(name, &isEl, &el)) return false;
        *outSrcOff = MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET + el * 4u;
        *outGlType = GL_FLOAT;
        *outElemBytes = 4u;
        *outArrayCount = isEl ? 1u : (tes->clip_distance_count ? tes->clip_distance_count : 1u);
        return true;
    }
    if (std::strncmp(name, "gl_CullDistance", 15) == 0) {
        GLboolean isEl = GL_FALSE;
        GLuint el = 0u;
        if (!mglTransformFeedbackArrayElement(name, &isEl, &el)) return false;
        *outSrcOff = MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET + el * 4u;
        *outGlType = GL_FLOAT;
        *outElemBytes = 4u;
        *outArrayCount = isEl ? 1u : (tes->tess_cull_distance_count ? tes->tess_cull_distance_count : 1u);
        return true;
    }
    const MGLShaderResource *out = mglProgramFindStageOutputForXFBName(
        const_cast<Program *>(tes), _TESS_EVALUATION_SHADER, name);
    if (!out || out->location >= 0x0fffffffu) return false;
    const uint32_t elemBytes =
        static_cast<uint32_t>(mglRenderTESXFBFieldByteSize(static_cast<uint64_t>(out->gl_type)));
    if (elemBytes == 0u) return false;
    GLboolean isEl = GL_FALSE;
    GLuint el = 0u;
    if (!mglTransformFeedbackArrayElement(name, &isEl, &el)) return false;
    if (isEl && !out->is_array) return false;
    uint32_t mc = 0u, mr = 0u;
    ptvsMatrixShape(out->gl_type, &mc, &mr);
    const uint32_t locSpanPerElem = mc > 0u ? mc : 1u;
    *outSrcOff = MGL_AIR_PER_VERTEX_STRIDE +
                 (static_cast<uint32_t>(out->location) + el * locSpanPerElem) * 16u;
    *outGlType = static_cast<uint32_t>(out->gl_type);
    *outElemBytes = elemBytes;
    if (!isEl && out->is_array && out->gl_array_size > 1) {
        *outArrayCount = static_cast<uint32_t>(out->gl_array_size);
    }
    return true;
}

static void tesExecuteXfbCopyBack(GLMContext ctx,
                                  MGLResourceTable *res_tbl,
                                  const Program *tes,
                                  TransformFeedback *xfbState,
                                  const uint8_t *srcBytes,
                                  uint32_t srcStride,
                                  uint32_t totalVertices,
                                  uint32_t vpp,
                                  uint64_t *outPrimsGen,
                                  uint64_t *outPrimsWritten) {
    const uint64_t totalPrims = vpp ? (totalVertices / vpp) : 0u;
    *outPrimsGen = totalPrims;
    *outPrimsWritten = 0u;
    if (!tes || !xfbState || !srcBytes || srcStride == 0u || totalPrims == 0u ||
        tes->transform_feedback_varying_count <= 0) {
        return;
    }

    uint32_t bufStrides[MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS] = {};
    uint32_t bufCount = 0u;
    std::vector<TesXfbField> fields;

    const bool separate = (tes->transform_feedback_buffer_mode == GL_SEPARATE_ATTRIBS);
    uint32_t curBuf = 0u;
    uint32_t curOff = 0u;

    for (GLsizei vi = 0; vi < tes->transform_feedback_varying_count; ++vi) {
        const char *name = tes->transform_feedback_varying_names[vi];
        if (!name || !name[0]) continue;
        if (std::strcmp(name, "gl_NextBuffer") == 0) {
            if (!separate && curBuf + 1u < MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS) {
                curBuf++;
                curOff = 0u;
            }
            continue;
        }
        if (std::strncmp(name, "gl_SkipComponents", 17) == 0) {
            uint32_t skip = static_cast<uint32_t>(std::atoi(name + 17));
            if (skip >= 1u && skip <= 4u && curBuf < MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS) {
                curOff += skip * 4u;
                if (curOff > bufStrides[curBuf]) bufStrides[curBuf] = curOff;
                if (curBuf + 1u > bufCount) bufCount = curBuf + 1u;
            }
            continue;
        }
        uint32_t bIdx = separate ? static_cast<uint32_t>(vi) : curBuf;
        uint32_t dstOff = separate ? 0u : curOff;
        if (tes->transform_feedback_layout_valid) {
            const MGLTransformFeedbackVaryingPlan &pl = tes->transform_feedback_layout[vi];
            if (pl.buffer_index < MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS) {
                bIdx = pl.buffer_index;
                dstOff = pl.component_offset * 4u;
            }
        }
        if (bIdx >= MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS) continue;

        uint32_t srcOff = 0u, glTy = 0u, elemBytes = 0u, arrCount = 1u;
        if (!tesResolveXfbVarying(tes, name, &srcOff, &glTy, &elemBytes, &arrCount)) {
            continue;
        }
        uint32_t mc = 0u, mr = 0u;
        ptvsMatrixShape(glTy, &mc, &mr);
        const bool isBuiltinClipCull =
            (std::strncmp(name, "gl_ClipDistance", 15) == 0 ||
             std::strncmp(name, "gl_CullDistance", 15) == 0);
        const uint32_t srcElemStep = isBuiltinClipCull ? 4u : ((mc > 0u ? mc : 1u) * 16u);
        for (uint32_t e = 0u; e < arrCount; ++e) {
            TesXfbField f{};
            f.buffer_index = bIdx;
            f.dst_offset = dstOff + e * elemBytes;
            f.src_offset = srcOff + e * srcElemStep;
            f.gl_type = glTy;
            f.field_bytes = elemBytes;
            f.matrix_cols = mc;
            f.matrix_rows = mr;
            fields.push_back(f);
            const uint32_t end = f.dst_offset + f.field_bytes;
            if (end > bufStrides[bIdx]) bufStrides[bIdx] = end;
        }
        if (!separate) {
            curOff = dstOff + arrCount * elemBytes;
        }
        if (bIdx + 1u > bufCount) bufCount = bIdx + 1u;
    }

    if (tes->transform_feedback_layout_valid &&
        tes->transform_feedback_layout_buffer_count > bufCount &&
        tes->transform_feedback_layout_buffer_count <= MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS) {
        bufCount = tes->transform_feedback_layout_buffer_count;
    }
    if (bufCount == 0u) return;

    /* Compute minimum primitive capacity across all active XFB buffers. */
    Buffer *dstGl[MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS] = {};
    MTL::Buffer *dstMtl[MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS] = {};
    uint64_t dstOff[MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS] = {};
    uint64_t primsWritten = totalPrims;

    for (uint32_t b = 0u; b < bufCount; ++b) {
        if (bufStrides[b] == 0u) continue;
        BufferBaseTarget *slot = mglContextXFBBufferBinding(ctx, b);
        if (!slot || !slot->buf) {
            primsWritten = 0u;
            continue;
        }
        const uint32_t rid = mglRenderBufferEnsureV2ResourceId(slot->buf);
        auto *mtl = rid ? static_cast<MTL::Buffer *>(mglResourceTableGetObject(res_tbl, rid)) : nullptr;
        const uint64_t mtlLen = mtl ? static_cast<uint64_t>(mtl->length()) : 0u;
        const uint64_t glLen = slot->buf->size > 0 ? static_cast<uint64_t>(slot->buf->size) : 0u;
        const uint64_t bufLen = mtl ? std::min(mtlLen, glLen) : glLen;
        const uint64_t slotOff = slot->offset > 0 ? static_cast<uint64_t>(slot->offset) : 0u;
        uint64_t vis = (slot->size > 0) ? static_cast<uint64_t>(slot->size)
                                        : (bufLen > slotOff ? bufLen - slotOff : 0u);
        if (slotOff + vis > bufLen) vis = bufLen > slotOff ? bufLen - slotOff : 0u;
        const uint64_t sessOff = static_cast<uint64_t>(xfbState->buffer_write_offsets[b]);
        if (sessOff >= vis) {
            primsWritten = 0u;
            continue;
        }
        const uint64_t rem = vis - sessOff;
        const uint64_t primBytes = static_cast<uint64_t>(vpp) * bufStrides[b];
        const uint64_t capPrims = primBytes ? (rem / primBytes) : 0u;
        if (capPrims < primsWritten) primsWritten = capPrims;
        dstGl[b] = slot->buf;
        dstMtl[b] = mtl;
        dstOff[b] = slotOff + sessOff;
    }

    *outPrimsWritten = primsWritten;
    const uint64_t vertsWritten = primsWritten * vpp;
    if (vertsWritten == 0u) return;

    for (uint32_t b = 0u; b < bufCount; ++b) {
        const uint32_t stride = bufStrides[b];
        if (stride == 0u || !dstGl[b]) continue;
        const uint64_t writeBytes = vertsWritten * stride;
        std::vector<uint8_t> packed(static_cast<size_t>(writeBytes), 0u);

        /* Pre-seed with existing bytes so gl_SkipComponents bytes stay intact. */
        if (dstMtl[b] && dstMtl[b]->contents() &&
            dstOff[b] + writeBytes <= static_cast<uint64_t>(dstMtl[b]->length())) {
            std::memcpy(packed.data(),
                        static_cast<const uint8_t *>(dstMtl[b]->contents()) + dstOff[b],
                        static_cast<size_t>(writeBytes));
        } else if (dstGl[b]->data.buffer_data &&
                   dstOff[b] + writeBytes <= static_cast<uint64_t>(dstGl[b]->size)) {
            std::memcpy(packed.data(),
                        reinterpret_cast<const uint8_t *>(dstGl[b]->data.buffer_data) + dstOff[b],
                        static_cast<size_t>(writeBytes));
        }

        for (uint64_t v = 0u; v < vertsWritten; ++v) {
            const uint8_t *sRec = srcBytes + v * srcStride;
            uint8_t *dRec = packed.data() + v * stride;
            for (const TesXfbField &f : fields) {
                if (f.buffer_index != b) continue;
                if (f.dst_offset + f.field_bytes > stride) continue;
                if (f.matrix_cols > 1u && f.matrix_rows > 0u) {
                    const uint32_t compBytes =
                        (f.gl_type == GL_DOUBLE_MAT2 || f.gl_type == GL_DOUBLE_MAT3 ||
                         f.gl_type == GL_DOUBLE_MAT4 || f.gl_type == GL_DOUBLE_MAT2x3 ||
                         f.gl_type == GL_DOUBLE_MAT2x4 || f.gl_type == GL_DOUBLE_MAT3x2 ||
                         f.gl_type == GL_DOUBLE_MAT3x4 || f.gl_type == GL_DOUBLE_MAT4x2 ||
                         f.gl_type == GL_DOUBLE_MAT4x3) ? 8u : 4u;
                    const uint32_t colBytes = f.matrix_rows * compBytes;
                    for (uint32_t c = 0u; c < f.matrix_cols; ++c) {
                        const uint32_t dOff = f.dst_offset + c * colBytes;
                        const uint32_t sOff = f.src_offset + c * 16u;
                        if (dOff + colBytes > stride || sOff + 16u > srcStride) continue;
                        if (compBytes == 8u) {
                            for (uint32_t r = 0u; r < f.matrix_rows; ++r) {
                                float fv = 0.0f;
                                std::memcpy(&fv, sRec + sOff + r * 4u, 4u);
                                double dv = static_cast<double>(fv);
                                std::memcpy(dRec + dOff + r * 8u, &dv, 8u);
                            }
                        } else {
                            std::memcpy(dRec + dOff, sRec + sOff, colBytes);
                        }
                    }
                } else {
                    if (f.src_offset >= srcStride) continue;
                    mglTessPackXFBFieldFromCarrier(
                        f.gl_type, sRec + f.src_offset, dRec + f.dst_offset, f.field_bytes);
                }
            }
        }

        if (dstMtl[b] && dstMtl[b]->contents() &&
            dstOff[b] + writeBytes <= static_cast<uint64_t>(dstMtl[b]->length())) {
            std::memcpy(static_cast<uint8_t *>(dstMtl[b]->contents()) + dstOff[b],
                        packed.data(), static_cast<size_t>(writeBytes));
        }
        dstGl[b]->ever_written = GL_TRUE;
        if (dstGl[b]->data.buffer_data &&
            dstOff[b] + writeBytes <= static_cast<uint64_t>(dstGl[b]->size)) {
            std::memcpy(reinterpret_cast<uint8_t *>(dstGl[b]->data.buffer_data) + dstOff[b],
                        packed.data(), static_cast<size_t>(writeBytes));
        }
        dstGl[b]->cpu_shadow_pending = GL_FALSE;
        mglRenderMarkBufferCPUWrite(dstGl[b], static_cast<int64_t>(dstOff[b]),
                                    static_cast<int64_t>(writeBytes));
        xfbState->buffer_write_offsets[b] += static_cast<GLuint64>(writeBytes);
    }

    xfbState->primitives_generated += totalPrims;
    xfbState->primitives_written += primsWritten;
}

} // namespace

struct V2TessScratchBuf {
    void *mtl = nullptr;
    void *cpu = nullptr;
    uint64_t cap = 0u;
    uint32_t cls = 0u;

    MTL::Buffer *buf() const { return static_cast<MTL::Buffer *>(mtl); }
    void *contents() const {
        return cpu ? cpu : (buf() ? buf()->contents() : nullptr);
    }
    bool acquire(uint64_t bytes) {
        release(false);
        return mglRenderV2AcquireScratchBuffer(
                   bytes ? bytes : 64u, 1, &mtl, &cpu, &cap, &cls) != 0 &&
               mtl != nullptr;
    }
    void release(bool idle = false) {
        if (mtl) {
            mglRenderV2RecycleScratchBuffer(mtl, cpu, cap, cls, 1, idle ? 1 : 0);
            mtl = nullptr;
            cpu = nullptr;
            cap = 0u;
            cls = 0u;
        }
    }
    ~V2TessScratchBuf() { release(false); }
};

extern "C" int mglRenderV2ExecuteGeneralTess(
    void *ctx_void,
    const MGLV2ExpansionBlocks *blocks,
    void *vs_program,
    void *tcs_program,
    void *tes_program,
    void *gs_program,
    void *fs_program,
    int32_t first,
    int32_t count,
    uint32_t indexed,
    uint32_t index_type,
    uint64_t index_offset,
    int32_t base_vertex,
    uint32_t instances,
    uint32_t base_instance,
    uint32_t patch_vertices,
    const float default_outer[4],
    const float default_inner[2]) {
    auto ctx = static_cast<GLMContext>(ctx_void);
    auto *vs = static_cast<Program *>(vs_program);
    auto *tcs = static_cast<Program *>(tcs_program);
    auto *tes = static_cast<Program *>(tes_program);
    auto *gs = static_cast<Program *>(gs_program);
    if (!ctx || !blocks || !vs || !tes || !tes->shader_slots[_TESS_EVALUATION_SHADER]) {
        return 0;
    }
    if (count <= 0 || instances == 0u || patch_vertices == 0u) return 1;

    const bool hasTcs = (tcs && tcs->shader_slots[_TESS_CONTROL_SHADER]);
    const bool hasGs = (gs && gs->shader_slots[_GEOMETRY_SHADER]);
    const bool trace = (std::getenv("MGL_V2_TESS_TRACE") != nullptr);

    V2TessAutoreleaseScope arp;

    void *dev_raw = nullptr;
    void *res_raw = nullptr;
    if (!mglRenderV2ExpansionGetDeviceAndResources(&dev_raw, &res_raw) ||
        !dev_raw || !res_raw) {
        return 0;
    }
    auto *device = static_cast<MTL::Device *>(dev_raw);
    auto *res_tbl = static_cast<MGLResourceTable *>(res_raw);

    const auto *vtx = static_cast<const MGLBlockVertexInput *>(blocks->vertex_input);
    const auto *rb = static_cast<const MGLBlockResources *>(blocks->resources);
    const auto *uni = static_cast<const MGLBlockUniforms *>(blocks->uniforms);
    const auto *pblk = static_cast<const MGLBlockProgram *>(blocks->program);
    const auto *fb = static_cast<const MGLBlockFramebuffer *>(blocks->framebuffer);
    const auto *blend = static_cast<const MGLBlockBlend *>(blocks->blend);
    const auto *raster = static_cast<const MGLBlockRaster *>(blocks->raster);
    const auto *ds = static_cast<const MGLBlockDepthStencil *>(blocks->depth_stencil);
    const auto *vp = static_cast<const MGLBlockViewport *>(blocks->viewport);
    const auto *misc = static_cast<const MGLBlockMisc *>(blocks->misc);

    TransformFeedback *xfbState = mglContextTransformFeedback(ctx);
    const bool xfbActive = (!hasGs && xfbState && xfbState->active && !xfbState->paused);
    const bool rasterDiscard = raster && ((raster->flags & (1u << 5)) != 0u);
    const bool hasQueries = mglHasActivePrimitiveQuery(ctx) ||
                            mglHasActiveGeometryShaderQuery(ctx);

    /* ---- Stage 0: Patch count, indexed gather, and VS capture ---- */
    uint32_t patchCount = 0u;
    uint32_t *gatherIdx = nullptr;
    uint32_t gatherCount = 0u;
    uint32_t maxIdx = 0u;
    bool restartOn = false;

    if (indexed) {
        if (!vtx || vtx->element_buffer_id == MGL_RESOURCE_ID_INVALID) return 1;
        auto *ibo = static_cast<MTL::Buffer *>(
            mglResourceTableGetObject(res_tbl, vtx->element_buffer_id));
        if (!ibo || !ibo->contents() || index_offset > ibo->length()) return 1;
        const uint8_t *idxBytes = static_cast<const uint8_t *>(ibo->contents()) + index_offset;
        /* GL 4.6 §10.3.6: GL_PRIMITIVE_RESTART_FOR_PATCHES_SUPPORTED is
         * GL_FALSE in MGL, so primitive restart is ignored for GL_PATCHES. */
        restartOn = false;
        const uint32_t restartIdx = 0u;
        if (!mglGeometryGatherIndices(idxBytes, static_cast<GLenum>(index_type),
                                      count, base_vertex, restartOn, restartIdx,
                                      patch_vertices, &gatherIdx, &gatherCount,
                                      &patchCount, &maxIdx) ||
            patchCount == 0u) {
            std::free(gatherIdx);
            return 1;
        }
    } else {
        patchCount = static_cast<uint32_t>(count) / patch_vertices;
        if (patchCount == 0u) return 1;
    }

    MGLTessVertexCapturePlan capPlan{};
    std::memset(&capPlan, 0, sizeof(capPlan));
    const uint32_t capVerts = indexed ? (maxIdx + 1u) : static_cast<uint32_t>(count);
    const uint32_t capFirst = indexed ? 0u : static_cast<uint32_t>(first > 0 ? first : 0);
    if (!mglTessPlanVertexCapture(vs, capVerts, instances, capFirst, base_instance, &capPlan)) {
        std::free(gatherIdx);
        return 1;
    }

    /* When indexed, wait for VS capture so we can compact into sequential
     * per-patch control points (works uniformly for TCS, native drawPatches,
     * TES-vertex, TES-compute, GL_UNSIGNED_BYTE, baseVertex, primitiveRestart). */
    const uint32_t vsIndexedDraw = (indexed && !restartOn) ? 1u : 0u;
    const uint32_t vsDrawCount = vsIndexedDraw ? static_cast<uint32_t>(count) : capVerts;
    void *vsCapRaw = mglRenderV2RunVsCapture(
        vs, static_cast<uint32_t>(MGL_VARIANT_TESS_CAPTURE),
        vtx, rb, uni, pblk,
        capPlan.capture_size, capPlan.params, static_cast<uint32_t>(sizeof(capPlan.params)),
        vsIndexedDraw, capFirst, vsDrawCount,
        vsIndexedDraw ? index_type : 0u, vsIndexedDraw ? index_offset : 0u,
        vsIndexedDraw ? base_vertex : 0,
        instances, base_instance, indexed ? 1u : 0u);
    if (!vsCapRaw) {
        if (trace) std::fprintf(stderr, "[V2_TESS] fail: vsCapRaw=NULL\n");
        std::free(gatherIdx);
        return 1;
    }
    auto *vsCapBuf = static_cast<MTL::Buffer *>(vsCapRaw);
    bool vsCapOwnedRaw = true;
    V2TessScratchBuf compactScratch;
    uint64_t vsBaseOffset = capPlan.capture_offset;
    uint32_t vsInstRecords = capVerts;
    const uint32_t vsStride = capPlan.capture_stride;

    if (indexed) {
        const uint32_t vertsPerInst = patchCount * patch_vertices;
        const uint64_t compactBytes =
            static_cast<uint64_t>(instances) * vertsPerInst * vsStride;
        if (!compactScratch.acquire(compactBytes ? compactBytes : 64u) ||
            !compactScratch.contents() || !vsCapBuf->contents()) {
            vsCapBuf->release();
            std::free(gatherIdx);
            return 1;
        }
        MTL::Buffer *compactBuf = compactScratch.buf();
        const auto *srcBase = static_cast<const uint8_t *>(vsCapBuf->contents()) + vsBaseOffset;
        auto *dstBase = static_cast<uint8_t *>(compactBuf->contents());
        for (uint32_t inst = 0u; inst < instances; ++inst) {
            const uint8_t *srcInst = srcBase + static_cast<size_t>(inst) * vsInstRecords * vsStride;
            uint8_t *dstInst = dstBase + static_cast<size_t>(inst) * vertsPerInst * vsStride;
            for (uint32_t k = 0u; k < vertsPerInst; ++k) {
                const uint32_t idx = gatherIdx[k];
                if (idx < vsInstRecords) {
                    std::memcpy(dstInst + static_cast<size_t>(k) * vsStride,
                                srcInst + static_cast<size_t>(idx) * vsStride,
                                vsStride);
                } else {
                    std::memset(dstInst + static_cast<size_t>(k) * vsStride, 0, vsStride);
                }
            }
        }
        vsCapBuf->release();
        vsCapBuf = compactBuf;
        vsCapOwnedRaw = false;
        vsBaseOffset = 0u;
        vsInstRecords = vertsPerInst;
    }
    std::free(gatherIdx);
    gatherIdx = nullptr;

    /* ---- Stage 1: Default tessellation factors + optional TCS compute ---- */
    const uint32_t totalPatches = patchCount * instances;
    const uint64_t factorBytesLen =
        static_cast<uint64_t>(totalPatches) * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
    V2TessScratchBuf factorScratch;
    if (!factorScratch.acquire(factorBytesLen ? factorBytesLen : 64u) ||
        !factorScratch.contents()) {
        if (vsCapOwnedRaw) vsCapBuf->release();
        return 1;
    }
    MTL::Buffer *factorBuf = factorScratch.buf();
    const float defOut[4] = {
        default_outer ? default_outer[0] : 1.0f,
        default_outer ? default_outer[1] : 1.0f,
        default_outer ? default_outer[2] : 1.0f,
        default_outer ? default_outer[3] : 1.0f,
    };
    const float defIn[2] = {
        default_inner ? default_inner[0] : 1.0f,
        default_inner ? default_inner[1] : 1.0f,
    };
    mglRenderFillDefaultTessFactorBuffer(
        factorBuf->contents(), factorBytesLen, defOut, defIn, totalPatches);

    const uint32_t patchOutStride = hasTcs
        ? mglAIRPatchVaryingStride(
              &tcs->shader_resources_list[_TESS_CONTROL_SHADER][_STAGE_OUTPUT_RES])
        : mglAIRPatchVaryingStride(
              &tes->shader_resources_list[_TESS_EVALUATION_SHADER][_STAGE_INPUT_RES]);
    const uint64_t patchOutBytes =
        static_cast<uint64_t>(totalPatches) * (patchOutStride ? patchOutStride : 16u);
    V2TessScratchBuf patchOutScratch;
    if (!patchOutScratch.acquire(patchOutBytes ? patchOutBytes : 64u) ||
        !patchOutScratch.contents()) {
        if (vsCapOwnedRaw) vsCapBuf->release();
        return 1;
    }
    MTL::Buffer *patchOutBuf = patchOutScratch.buf();
    std::memset(patchOutBuf->contents(), 0, static_cast<size_t>(patchOutBytes ? patchOutBytes : 64u));

    MTL::Buffer *glInBuf = vsCapBuf;
    uint64_t glInBaseOffset = vsBaseOffset;
    uint32_t glInStride = vsStride;
    uint32_t glInVerts = patch_vertices;
    uint32_t glInInstRecords = vsInstRecords;
    V2TessScratchBuf tcsOutScratch;
    MTL::Buffer *tcsOutBuf = nullptr;

    if (hasTcs) {
        char tcsErr[256] = {0};
        auto *tcsFn = static_cast<MTL::Function *>(mglRenderEnsureStageVariantFunction(
            tcs, _TESS_CONTROL_SHADER,
            mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u), tcsErr, sizeof(tcsErr)));
        if (!tcsFn || tcsFn->functionType() != MTL::FunctionTypeKernel) {
            if (trace) std::fprintf(stderr, "[V2_TESS] fail: tcsFn=%p err=%s\n", (void *)tcsFn, tcsErr);
            if (vsCapOwnedRaw) vsCapBuf->release();
            return 0;
        }
        const MGLProgramBackend *tcsPbe = mglProgramBackendView(tcs);
        const uint64_t tcsKey =
            (tcsPbe ? ((tcsPbe->pipeline_cache_instance_id << 16) ^
                       (tcsPbe->pipeline_cache_generation + 1u))
                    : 0ull) ^
            (reinterpret_cast<uintptr_t>(tcsFn) * 0x9E3779B97F4A7C15ull);
        MTL::ComputePipelineState *tcsPso = tessGetComputePSO(device, tcsFn, tcsKey);
        if (!tcsPso) {
            if (vsCapOwnedRaw) vsCapBuf->release();
            return 0;
        }

        const uint32_t tcsOutVerts =
            tcs->tess_control_output_vertices > 0u ? tcs->tess_control_output_vertices : patch_vertices;
        uint32_t tcsOutStride = mglAIRPerVertexStrideForResources(
            &tcs->shader_resources_list[_TESS_CONTROL_SHADER][_STAGE_OUTPUT_RES]);
        if (tcsOutStride < MGL_AIR_PER_VERTEX_STRIDE) tcsOutStride = MGL_AIR_PER_VERTEX_STRIDE;
        const uint64_t tcsOutBytes =
            static_cast<uint64_t>(totalPatches) * tcsOutVerts * tcsOutStride;
        if (!tcsOutScratch.acquire(tcsOutBytes ? tcsOutBytes : 64u) ||
            !tcsOutScratch.contents()) {
            if (vsCapOwnedRaw) vsCapBuf->release();
            return 1;
        }
        tcsOutBuf = tcsOutScratch.buf();
        std::memset(tcsOutBuf->contents(), 0, static_cast<size_t>(tcsOutBytes ? tcsOutBytes : 64u));

        void *cbTcsRaw = mglRenderV2ExpansionBeginCb(nullptr, nullptr);
        if (!cbTcsRaw) {
            if (vsCapOwnedRaw) vsCapBuf->release();
            return 1;
        }
        auto *cbTcs = static_cast<MTL::CommandBuffer *>(cbTcsRaw);
        if (MTL::ComputeCommandEncoder *cenc = cbTcs->computeCommandEncoder()) {
            cenc->setComputePipelineState(tcsPso);
            bindStageResourcesCompute(cenc, res_tbl, rb, MGL_V2_STAGE_TCS, isCoreTcsSlot);
            const uint32_t tcsIndirect[4] = { patch_vertices, instances, patchCount, 0u };
            cenc->setBytes(tcsIndirect, sizeof(tcsIndirect), MGL_AIR_TESS_SLOT_INDIRECT);
            for (uint32_t inst = 0u; inst < instances; ++inst) {
                const uint64_t vsOff = vsBaseOffset + static_cast<uint64_t>(inst) * vsInstRecords * vsStride;
                const uint64_t fOff = static_cast<uint64_t>(inst) * patchCount * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
                const uint64_t pOff = static_cast<uint64_t>(inst) * patchCount * patchOutStride;
                const uint64_t oOff = static_cast<uint64_t>(inst) * patchCount * tcsOutVerts * tcsOutStride;
                cenc->setBuffer(vsCapBuf, static_cast<NS::UInteger>(vsOff), MGL_AIR_TESS_SLOT_TCS_STAGE_IN);
                cenc->setBuffer(factorBuf, static_cast<NS::UInteger>(fOff), MGL_AIR_TESS_SLOT_TESS_FACTOR);
                cenc->setBuffer(patchOutBuf, static_cast<NS::UInteger>(pOff), MGL_AIR_TESS_SLOT_PATCH_OUT);
                cenc->setBuffer(tcsOutBuf, static_cast<NS::UInteger>(oOff), MGL_AIR_TESS_SLOT_TCS_OUTPUT);
                cenc->dispatchThreadgroups(MTL::Size(patchCount, 1u, 1u),
                                           MTL::Size(tcsOutVerts, 1u, 1u));
            }
            cenc->endEncoding();
        }
        /* Wait for TCS so CPU has exact GPU-written tessellation levels for
         * native factor repack / domain expansion / discard checks. */
        mglRenderV2ExpansionCommitCb(cbTcs, 1);

        glInBuf = tcsOutBuf;
        glInBaseOffset = 0u;
        glInStride = tcsOutStride;
        glInVerts = tcsOutVerts;
        glInInstRecords = patchCount * tcsOutVerts;
    }

    const auto *factorBytes = static_cast<const uint8_t *>(factorBuf->contents());

    /* ---- Choose TES execution route ----
     * 1. TES Compute: required when GS follows, XFB active, TES uses_tess_level,
     *    TES uses_cull_distance on isolines/point_mode, or tess_eval_compute
     *    without tess_eval_render_vertex.
     * 2. TES Render-Vertex: isolines / point_mode without GS / XFB / cull.
     * 3. Native Post-Tessellation: triangles / quads without GS / XFB / compute. */
    const bool tesHasSideEffects =
        tes->shader_resources_list[_TESS_EVALUATION_SHADER][_STORAGE_IMAGE_RES].count > 0u ||
        tes->shader_resources_list[_TESS_EVALUATION_SHADER][_STORAGE_BUFFER_RES].count > 0u ||
        tes->shader_resources_list[_TESS_EVALUATION_SHADER][_ATOMIC_COUNTER_RES].count > 0u;
    const bool useTesCompute =
        hasGs || xfbActive ||
        (tes->tess_uses_cull_distance && tes->tess_eval_compute) ||
        (tes->tess_eval_compute && !tes->tess_eval_render_vertex);
    const bool useTesVertex = !useTesCompute && (tes->tess_eval_render_vertex != GL_FALSE);

    auto cleanupStage1 = [&](bool idle = false) {
        tcsOutScratch.release(idle);
        patchOutScratch.release(idle);
        factorScratch.release(idle);
        compactScratch.release(idle);
        if (vsCapOwnedRaw && vsCapBuf) {
            vsCapBuf->release();
            vsCapBuf = nullptr;
            vsCapOwnedRaw = false;
        }
    };

    const MGLProgramBackend *tesPbe = mglProgramBackendView(tes);
    const uint64_t tesBaseKey = tesPbe
        ? ((tesPbe->pipeline_cache_instance_id << 16) ^ (tesPbe->pipeline_cache_generation + 1u))
        : reinterpret_cast<uintptr_t>(tes);

    /* =========================================================================
     * ROUTE A: Native Metal Post-Tessellation (triangles / quads fill)
     * ========================================================================= */
    if (!useTesCompute && !useTesVertex) {
        char tesErr[256] = {0};
        auto *tesFn = static_cast<MTL::Function *>(mglRenderEnsureStageVariantFunction(
            tes, _TESS_EVALUATION_SHADER,
            mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u), tesErr, sizeof(tesErr)));
        if (!tesFn || tesFn->functionType() != MTL::FunctionTypeVertex ||
            tesFn->patchType() == MTL::PatchTypeNone) {
            if (trace) {
                std::fprintf(stderr, "[V2_TESS] fail native tesFn=%p type=%d patch=%d err=%s\n",
                             (void *)tesFn, tesFn ? (int)tesFn->functionType() : -1,
                             tesFn ? (int)tesFn->patchType() : -1, tesErr);
            }
            cleanupStage1();
            return 0;
        }

        const uint64_t primsGen = hasQueries
            ? countGeneratedPrimitives(tes, factorBytes, patchCount, instances) : 0u;

        MGLTessNativeVertexPlan vplan{};
        if (!mglTessPlanNativeVertexDescriptor(tes, glInStride, &vplan)) {
            cleanupStage1();
            return 0;
        }

        /* Repack 36-byte factor records into tightly-packed Metal native half
         * factors (8B/patch for triangles, 12B/patch for quads), zeroing out
         * discarded patches (GL 4.6 §11.2.2: outer <= 0 or NaN). */
        const bool isTri = (tes->tess_gen_mode == GL_TRIANGLES);
        const uint32_t nativeFactorStride =
            isTri ? MGL_AIR_TESS_FACTOR_TRI_HALF_BYTES : MGL_AIR_TESS_FACTOR_QUAD_HALF_BYTES;
        const uint64_t nativeFactorBytes = static_cast<uint64_t>(totalPatches) * nativeFactorStride;
        V2TessScratchBuf nativeFactorScratch;
        if (!nativeFactorScratch.acquire(nativeFactorBytes ? nativeFactorBytes : 64u) ||
            !nativeFactorScratch.contents()) {
            cleanupStage1();
            return 1;
        }
        MTL::Buffer *nativeFactorBuf = nativeFactorScratch.buf();
        auto *dstHalf = static_cast<uint16_t *>(nativeFactorBuf->contents());
        std::vector<uint8_t> patchLive(totalPatches, 0u);
        bool anyLive = false;
        for (uint32_t idx = 0u; idx < totalPatches; ++idx) {
            const uint8_t *rec = factorBytes + static_cast<size_t>(idx) * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
            MGLTessFactorInput fin{};
            fillTessFactorInput(tes, rec, &fin);
            MGLTessNormalizedFactors norm{};
            mglTessNormalizeFactors(&fin, &norm);
            if (isTri) {
                uint16_t *o = dstHalf + static_cast<size_t>(idx) * 4u;
                if (norm.discard) {
                    o[0] = o[1] = o[2] = o[3] = 0u;
                } else {
                    anyLive = true;
                    patchLive[idx] = 1u;
                    o[0] = floatToHalf(norm.outer_clamped[0]);
                    o[1] = floatToHalf(norm.outer_clamped[1]);
                    o[2] = floatToHalf(norm.outer_clamped[2]);
                    o[3] = floatToHalf(norm.inner_clamped[0]);
                }
            } else {
                uint16_t *o = dstHalf + static_cast<size_t>(idx) * 6u;
                if (norm.discard) {
                    o[0] = o[1] = o[2] = o[3] = o[4] = o[5] = 0u;
                } else {
                    anyLive = true;
                    patchLive[idx] = 1u;
                    o[0] = floatToHalf(norm.outer_clamped[0]);
                    o[1] = floatToHalf(norm.outer_clamped[1]);
                    o[2] = floatToHalf(norm.outer_clamped[2]);
                    o[3] = floatToHalf(norm.outer_clamped[3]);
                    o[4] = floatToHalf(norm.inner_clamped[0]);
                    o[5] = floatToHalf(norm.inner_clamped[1]);
                }
            }
        }

        if (anyLive) {
            const uint64_t tesKey = tesBaseKey ^ (reinterpret_cast<uintptr_t>(tesFn) * 0x9E3779B97F4A7C15ull);
            void *cbRaw = mglRenderV2ExpansionBeginCb(nullptr, nullptr);
            void *rencRaw = nullptr;
            if (cbRaw && mglRenderV2ExpansionBeginNativeTess(
                    cbRaw, tesFn, tesKey, &vplan,
                    static_cast<uint32_t>(tes->tess_gen_spacing),
                    static_cast<uint32_t>(tes->tess_gen_vertex_order),
                    pblk, fb, blend, raster, ds, vp, rb, uni, misc, &rencRaw) && rencRaw) {
                auto *renc = static_cast<MTL::RenderCommandEncoder *>(rencRaw);
                bindStageResourcesVertex(renc, res_tbl, rb, MGL_V2_STAGE_TES, isCoreTesNativeSlot);
                if (tes->uses_point_size_params) {
                    const float psp[2] = {
                        (misc && misc->point_size > 0.0f) ? misc->point_size : 1.0f,
                        (misc && (misc->flags & (1u << 1))) ? 1.0f : 0.0f
                    };
                    renc->setVertexBytes(psp, sizeof(psp), kMGLPointSizeBufferIndex);
                }
                renc->setVertexBuffer(glInBuf, 0u, 0u);
                renc->setVertexBuffer(patchOutBuf, 0u, MGL_AIR_TESS_SLOT_PATCH_OUT);
                for (uint32_t inst = 0u; inst < instances; ++inst) {
                    const uint64_t cpOff =
                        glInBaseOffset + static_cast<uint64_t>(inst) * glInInstRecords * glInStride;
                    const uint64_t pOff =
                        static_cast<uint64_t>(inst) * patchCount * patchOutStride;
                    const uint64_t fOff =
                        static_cast<uint64_t>(inst) * patchCount * nativeFactorStride;
                    renc->setVertexBuffer(glInBuf, static_cast<NS::UInteger>(cpOff), MGL_AIR_TESS_SLOT_GL_IN);
                    for (uint32_t p = 0u; p < patchCount; ++p) {
                        if (!patchLive[static_cast<size_t>(inst) * patchCount + p]) continue;
                        const uint64_t patchCpOff = cpOff + static_cast<uint64_t>(p) * glInVerts * glInStride;
                        const uint64_t patchPOff = pOff + static_cast<uint64_t>(p) * patchOutStride;
                        const uint64_t patchFOff = fOff + static_cast<uint64_t>(p) * nativeFactorStride;
                        const uint32_t patchInfo[3] = { patch_vertices, glInVerts, p };
                        renc->setVertexBufferOffset(static_cast<NS::UInteger>(patchCpOff), 0u);
                        renc->setVertexBufferOffset(static_cast<NS::UInteger>(patchPOff), MGL_AIR_TESS_SLOT_PATCH_OUT);
                        renc->setVertexBytes(patchInfo, sizeof(patchInfo), MGL_AIR_TESS_SLOT_PATCH_INFO);
                        renc->setTessellationFactorBuffer(nativeFactorBuf, static_cast<NS::UInteger>(patchFOff), 0u);
                        mglEncoderShadowRawDrawPatches(
                            renc, glInVerts, 0u, 1u, nullptr, 0u, 1u, base_instance + inst);
                    }
                }
                mglRenderV2ExpansionEndRaster(cbRaw, rencRaw, tesHasSideEffects ? 1 : 0);
            } else {
                if (cbRaw) static_cast<MTL::CommandBuffer *>(cbRaw)->release();
            }
        }
        if (hasQueries) mglRecordActivePrimitiveQueryDraw(ctx, primsGen, 0u);
        nativeFactorScratch.release(tesHasSideEffects);
        cleanupStage1(tesHasSideEffects);
        return 1;
    }

    /* =========================================================================
     * Common Domain Expansion Plan for Route B (TES-Vertex) & Route C (TES-Compute)
     * ========================================================================= */
    uint32_t tesOutStride = mglAIRPerVertexStrideForResources(
        &tes->shader_resources_list[_TESS_EVALUATION_SHADER][_STAGE_OUTPUT_RES]);
    if (tesOutStride < MGL_AIR_PER_VERTEX_STRIDE) tesOutStride = MGL_AIR_PER_VERTEX_STRIDE;

    struct PatchSpan {
        uint32_t patchId;
        uint32_t base;
        uint32_t items;
    };
    std::vector<std::vector<PatchSpan>> instSpans(instances);
    uint32_t itemsPerInst = 0u;
    for (uint32_t inst = 0u; inst < instances; ++inst) {
        uint32_t running = 0u;
        for (uint32_t p = 0u; p < patchCount; ++p) {
            const uint8_t *rec = factorBytes +
                (static_cast<size_t>(inst) * patchCount + p) * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
            MGLTessFactorInput fin{};
            fillTessFactorInput(tes, rec, &fin);
            const uint32_t n = mglTessDomainVertexCount(&fin);
            if (n > 0u) {
                instSpans[inst].push_back({p, running, n});
                running += n;
            }
        }
        if (running > itemsPerInst) itemsPerInst = running;
    }

    const uint32_t vpp = tessModeVertsPerPrim(tes);
    const uint32_t mtlPrim = tessModeMtlPrim(tes);
    if (itemsPerInst == 0u) {
        if (hasQueries) {
            if (hasGs) mglRecordActiveGeometryShaderQueryDraw(ctx, 0u, 0u);
            mglRecordActivePrimitiveQueryDraw(ctx, 0u, 0u);
        }
        cleanupStage1();
        return 1;
    }

    const uint64_t totalItems = static_cast<uint64_t>(instances) * itemsPerInst;
    const uint64_t outBytes = totalItems * tesOutStride;
    V2TessScratchBuf outScratch;
    if (!outScratch.acquire(outBytes ? outBytes : 64u) || !outScratch.contents()) {
        cleanupStage1();
        return 1;
    }
    MTL::Buffer *outBuf = outScratch.buf();
    std::memset(outBuf->contents(), 0, static_cast<size_t>(outBytes ? outBytes : 64u));

    /* Seed each record's position.xyz with generated gl_TessCoord. */
    auto *outBase = static_cast<uint8_t *>(outBuf->contents());
    for (uint32_t inst = 0u; inst < instances; ++inst) {
        uint8_t *instBase = outBase + static_cast<size_t>(inst) * itemsPerInst * tesOutStride;
        for (const PatchSpan &sp : instSpans[inst]) {
            const uint8_t *rec = factorBytes +
                (static_cast<size_t>(inst) * patchCount + sp.patchId) * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
            MGLTessFactorInput fin{};
            fillTessFactorInput(tes, rec, &fin);
            mglTessGenerateDomainStrided(
                &fin, instBase + static_cast<size_t>(sp.base) * tesOutStride,
                sp.items, tesOutStride);
        }
    }

    /* =========================================================================
     * ROUTE B: TES Render-Vertex (isolines / point_mode without GS / XFB / cull)
     * ========================================================================= */
    if (useTesVertex) {
        char tesErr[256] = {0};
        auto *tesFn = static_cast<MTL::Function *>(mglRenderEnsureStageVariantFunction(
            tes, _TESS_EVALUATION_SHADER,
            mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u), tesErr, sizeof(tesErr)));
        if (tesFn && tesFn->functionType() == MTL::FunctionTypeVertex &&
            tesFn->patchType() == MTL::PatchTypeNone) {
            uint64_t liveItems = 0u;
            for (uint32_t inst = 0u; inst < instances; ++inst) {
                for (const PatchSpan &sp : instSpans[inst]) liveItems += sp.items;
            }
            const uint64_t primsGen = vpp ? (liveItems / vpp) : 0u;
            {
                const uint64_t tesKey = tesBaseKey ^ (reinterpret_cast<uintptr_t>(tesFn) * 0x9E3779B97F4A7C15ull);
                void *cbRaw = mglRenderV2ExpansionBeginCb(nullptr, nullptr);
                void *rencRaw = nullptr;
                if (cbRaw && mglRenderV2ExpansionBeginRaster(
                        cbRaw, tesFn, tesKey, pblk, fb, blend, raster, ds, vp,
                        rb, uni, misc, mtlPrim, &rencRaw) && rencRaw) {
                    auto *renc = static_cast<MTL::RenderCommandEncoder *>(rencRaw);
                    bindStageResourcesVertex(renc, res_tbl, rb, MGL_V2_STAGE_TES, isCoreTesVertexSlot);
                    if (tes->uses_point_size_params) {
                        const float psp[2] = {
                            (misc && misc->point_size > 0.0f) ? misc->point_size : 1.0f,
                            (misc && (misc->flags & (1u << 1))) ? 1.0f : 0.0f
                        };
                        renc->setVertexBytes(psp, sizeof(psp), kMGLPointSizeBufferIndex);
                    }
                    for (uint32_t inst = 0u; inst < instances; ++inst) {
                        if (instSpans[inst].empty()) continue;
                        const uint64_t seedOff = static_cast<uint64_t>(inst) * itemsPerInst * tesOutStride;
                        const uint64_t cpOff = glInBaseOffset + static_cast<uint64_t>(inst) * glInInstRecords * glInStride;
                        const uint64_t fOff = static_cast<uint64_t>(inst) * patchCount * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
                        const uint64_t pOff = static_cast<uint64_t>(inst) * patchCount * patchOutStride;
                        renc->setVertexBuffer(outBuf, static_cast<NS::UInteger>(seedOff), MGL_AIR_TESS_SLOT_TCS_OUTPUT);
                        renc->setVertexBuffer(glInBuf, static_cast<NS::UInteger>(cpOff), MGL_AIR_TESS_SLOT_GL_IN);
                        renc->setVertexBuffer(factorBuf, static_cast<NS::UInteger>(fOff), MGL_AIR_TESS_SLOT_TESS_FACTOR);
                        renc->setVertexBuffer(patchOutBuf, static_cast<NS::UInteger>(pOff), MGL_AIR_TESS_SLOT_PATCH_OUT);
                        for (const PatchSpan &sp : instSpans[inst]) {
                            const uint32_t ind[4] = { sp.patchId, glInVerts, sp.items, sp.base };
                            renc->setVertexBytes(ind, sizeof(ind), MGL_AIR_TESS_SLOT_INDIRECT);
                            mglEncoderShadowRawDrawPrimitives(
                                renc, mtlPrim, sp.base, sp.items, 1u, base_instance + inst);
                        }
                    }
                    mglRenderV2ExpansionEndRaster(cbRaw, rencRaw, tesHasSideEffects ? 1 : 0);
                } else {
                    if (cbRaw) static_cast<MTL::CommandBuffer *>(cbRaw)->release();
                }
            }
            if (hasQueries) mglRecordActivePrimitiveQueryDraw(ctx, primsGen, 0u);
            outScratch.release(tesHasSideEffects);
            cleanupStage1(tesHasSideEffects);
            return 1;
        }
        /* Fall through to TES compute if vertex variant wasn't available. */
    }

    /* =========================================================================
     * ROUTE C: TES Compute Expansion (+ optional XFB / Tess->GS / Passthrough VS)
     * ========================================================================= */
    char tesErr[256] = {0};
    const bool preferCompVariant = (tes->tess_eval_render_vertex != GL_FALSE) ||
                                   (tes->tess_eval_compute == GL_FALSE);
    const MGLShaderVariantKey tesCompVar = preferCompVariant
        ? mglShaderVariantKeyMake(MGL_VARIANT_TES_COMPUTE, 0u)
        : mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u);
    auto *tesCompFn = static_cast<MTL::Function *>(mglRenderEnsureStageVariantFunction(
        tes, _TESS_EVALUATION_SHADER, tesCompVar, tesErr, sizeof(tesErr)));
    if (!tesCompFn || tesCompFn->functionType() != MTL::FunctionTypeKernel) {
        /* Try the alternate variant key just in case. */
        const MGLShaderVariantKey altVar = preferCompVariant
            ? mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u)
            : mglShaderVariantKeyMake(MGL_VARIANT_TES_COMPUTE, 0u);
        tesCompFn = static_cast<MTL::Function *>(mglRenderEnsureStageVariantFunction(
            tes, _TESS_EVALUATION_SHADER, altVar, tesErr, sizeof(tesErr)));
    }
    if (!tesCompFn || tesCompFn->functionType() != MTL::FunctionTypeKernel) {
        if (trace) {
            std::fprintf(stderr, "[V2_TESS] fail compute tesFn=%p type=%d err=%s\n",
                         (void *)tesCompFn, tesCompFn ? (int)tesCompFn->functionType() : -1, tesErr);
        }
        cleanupStage1();
        return 0;
    }

    const uint64_t tesCompKey =
        tesBaseKey ^ (reinterpret_cast<uintptr_t>(tesCompFn) * 0x9E3779B97F4A7C15ull) ^ 0x7E5C000000000000ull;
    MTL::ComputePipelineState *tesCompPso = tessGetComputePSO(device, tesCompFn, tesCompKey);
    if (!tesCompPso) {
        cleanupStage1();
        return 0;
    }

    V2TessScratchBuf xfbTempScratch;
    MTL::Buffer *gatherDummy = static_cast<MTL::Buffer *>(mglRenderV2ZeroDummyBuffer64());
    if (!xfbTempScratch.acquire(outBytes ? outBytes : 64u) ||
        !xfbTempScratch.contents() || !gatherDummy) {
        cleanupStage1();
        return 1;
    }
    MTL::Buffer *xfbTempBuf = xfbTempScratch.buf();
    std::memset(xfbTempBuf->contents(), 0, static_cast<size_t>(outBytes ? outBytes : 64u));

    void *cbTesRaw = mglRenderV2ExpansionBeginCb(nullptr, nullptr);
    if (!cbTesRaw) {
        cleanupStage1();
        return 1;
    }
    auto *cbTes = static_cast<MTL::CommandBuffer *>(cbTesRaw);
    uint64_t liveItems = 0u;
    if (MTL::ComputeCommandEncoder *cenc = cbTes->computeCommandEncoder()) {
        cenc->setComputePipelineState(tesCompPso);
        bindStageResourcesCompute(cenc, res_tbl, rb, MGL_V2_STAGE_TES, isCoreTesComputeSlot);
        if (tes->uses_point_size_params) {
            const float psp[2] = {
                (misc && misc->point_size > 0.0f) ? misc->point_size : 1.0f,
                (misc && (misc->flags & (1u << 1))) ? 1.0f : 0.0f
            };
            cenc->setBytes(psp, sizeof(psp), kMGLPointSizeBufferIndex);
        }
        cenc->setBuffer(outBuf, 0u, MGL_AIR_TESS_SLOT_TCS_OUTPUT);
        cenc->setBuffer(xfbTempBuf, 0u, MGL_AIR_TESS_SLOT_XFB_OUT);
        cenc->setBuffer(gatherDummy, 0u, MGL_AIR_TESS_SLOT_GATHER_INDEX);

        for (uint32_t inst = 0u; inst < instances; ++inst) {
            if (instSpans[inst].empty()) continue;
            const uint64_t cpOff = glInBaseOffset + static_cast<uint64_t>(inst) * glInInstRecords * glInStride;
            const uint64_t fOff = static_cast<uint64_t>(inst) * patchCount * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
            const uint64_t pOff = static_cast<uint64_t>(inst) * patchCount * patchOutStride;
            cenc->setBuffer(glInBuf, static_cast<NS::UInteger>(cpOff), MGL_AIR_TESS_SLOT_TCS_STAGE_IN);
            cenc->setBuffer(factorBuf, static_cast<NS::UInteger>(fOff), MGL_AIR_TESS_SLOT_TESS_FACTOR);
            cenc->setBuffer(patchOutBuf, static_cast<NS::UInteger>(pOff), MGL_AIR_TESS_SLOT_PATCH_OUT);
            const uint32_t gparams[5] = { glInVerts * patchCount, patchCount, 0u, 0u, inst };
            cenc->setBytes(gparams, sizeof(gparams), MGL_AIR_TESS_SLOT_GATHER_PARAMS);

            for (const PatchSpan &sp : instSpans[inst]) {
                const uint32_t outBaseIdx = inst * itemsPerInst + sp.base;
                const uint32_t ind[4] = { sp.patchId, glInVerts, sp.items, outBaseIdx };
                cenc->setBytes(ind, sizeof(ind), MGL_AIR_TESS_SLOT_INDIRECT);
                const uint32_t groups = (sp.items + 63u) / 64u;
                cenc->dispatchThreadgroups(MTL::Size(groups, 1u, 1u), MTL::Size(64u, 1u, 1u));
                liveItems += sp.items;
            }
        }
        cenc->endEncoding();
    }
    mglRenderV2ExpansionCommitCb(cbTes, xfbActive ? 1 : 0);

    /* XFB copy-back (when TES owns XFB, i.e., no following GS). */
    uint64_t primsGen = vpp ? (liveItems / vpp) : 0u;
    uint64_t primsWritten = 0u;
    if (xfbActive) {
        /* Compact live items if any instance had fewer items than itemsPerInst. */
        const uint8_t *xfbSrc = static_cast<const uint8_t *>(xfbTempBuf->contents());
        if (liveItems == totalItems) {
            tesExecuteXfbCopyBack(ctx, res_tbl, tes, xfbState, xfbSrc, tesOutStride,
                                  static_cast<uint32_t>(liveItems), vpp,
                                  &primsGen, &primsWritten);
        } else {
            std::vector<uint8_t> compactXfb(static_cast<size_t>(liveItems) * tesOutStride);
            size_t dstCursor = 0u;
            for (uint32_t inst = 0u; inst < instances; ++inst) {
                for (const PatchSpan &sp : instSpans[inst]) {
                    const size_t srcOff =
                        (static_cast<size_t>(inst) * itemsPerInst + sp.base) * tesOutStride;
                    const size_t nbytes = static_cast<size_t>(sp.items) * tesOutStride;
                    std::memcpy(compactXfb.data() + dstCursor, xfbSrc + srcOff, nbytes);
                    dstCursor += nbytes;
                }
            }
            tesExecuteXfbCopyBack(ctx, res_tbl, tes, xfbState, compactXfb.data(), tesOutStride,
                                  static_cast<uint32_t>(liveItems), vpp,
                                  &primsGen, &primsWritten);
        }
    }

    int handled = 1;
    if (hasGs) {
        /* Direct Tessellation -> AIR 2.9 Metal Mesh GS handoff! */
        const uint32_t tesPrimsPerInst = vpp ? (itemsPerInst / vpp) : 0u;
        const GLenum tesRasterMode = mglTessRasterGLMode(tes);
        handled = mglRenderV2ExecuteGeneralGs(
            ctx_void, blocks, vs_program, gs_program, fs_program, tes_program,
            static_cast<uint32_t>(tesRasterMode), 0, static_cast<int32_t>(itemsPerInst),
            0u, 0u, 0u, 0, instances, base_instance,
            outBuf, 0u, tesPrimsPerInst, tesOutStride);
    } else {
        if (!rasterDiscard) {
            uint64_t ptvsKey = 0ull;
            MTL::Function *ptvsFn = tesGetOrCompilePassthroughVS(device, tes, tesOutStride, &ptvsKey);
            if (ptvsFn) {
                void *cbR = mglRenderV2ExpansionBeginCb(nullptr, nullptr);
                void *rencR = nullptr;
                if (cbR && mglRenderV2ExpansionBeginRaster(
                        cbR, ptvsFn, ptvsKey, pblk, fb, blend, raster, ds, vp,
                        rb, uni, misc, mtlPrim, &rencR) && rencR) {
                    auto *renc = static_cast<MTL::RenderCommandEncoder *>(rencR);
                    for (uint32_t inst = 0u; inst < instances; ++inst) {
                        uint32_t instItems = 0u;
                        for (const PatchSpan &sp : instSpans[inst]) instItems += sp.items;
                        if (instItems == 0u) continue;
                        const uint64_t instOff =
                            static_cast<uint64_t>(inst) * itemsPerInst * tesOutStride;
                        renc->setVertexBuffer(outBuf, static_cast<NS::UInteger>(instOff), 0u);
                        mglEncoderShadowRawDrawPrimitives(
                            renc, mtlPrim, 0u, instItems, 1u, base_instance + inst);
                    }
                    mglRenderV2ExpansionEndRaster(cbR, rencR, tesHasSideEffects ? 1 : 0);
                } else {
                    if (cbR) static_cast<MTL::CommandBuffer *>(cbR)->release();
                }
            }
        }
        if (hasQueries || xfbActive) {
            mglRecordActivePrimitiveQueryDraw(ctx, primsGen, xfbActive ? primsWritten : 0u);
        }
    }

    const bool stageIdle = (!hasGs && rasterDiscard && xfbActive);
    xfbTempScratch.release(xfbActive);
    outScratch.release(stageIdle);
    cleanupStage1(stageIdle);
    return handled;
}

#else /* MGL_PLATFORM_SHELL_SMOKE */

extern "C" int mglRenderV2ExecuteGeneralTess(
    void *, const MGLV2ExpansionBlocks *, void *, void *, void *, void *, void *,
    int32_t, int32_t, uint32_t, uint32_t, uint64_t, int32_t, uint32_t, uint32_t,
    uint32_t, const float[4], const float[2]) {
    return 0;
}

#endif /* MGL_PLATFORM_SHELL_SMOKE */
