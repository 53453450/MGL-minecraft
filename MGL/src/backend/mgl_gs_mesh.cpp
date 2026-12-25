/* SPDX-License-Identifier: LGPL-3.0-only */
/*
 * mgl_gs_mesh.cpp
 * MGL - Pure-v2 general AIR 2.9 Metal Mesh Shader Geometry Shader executor.
 *
 * Runs VS capture (or accepts TES handoff) -> single-pass AIR 2.9 Metal Mesh
 * Render Pipeline (MTLMeshRenderPipelineDescriptor + drawMeshThreadgroups)
 * directly on r.packetQueue using synced v2 MGLBlock* state, with optional ordered
 * XFB scatter (gs_xfb_scatter aux kernel) and GS/XFB query recording.
 * Zero Compute GS, zero passthrough VS, zero legacy ProcessGLState.
 */

#ifndef MGL_PLATFORM_SHELL_SMOKE
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#endif

#include "mgl_render_api_engine.h"

#include "encoder_shadow.h"
#include "mgl_air_gs_abi.h"
#include "mgl_aux_assets.h"
#include "mgl_buffer_backend.h"
#include "mgl_draw_tess.h"
#include "mgl_program_backend.h"
#include "mgl_program_reflection.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_draw.h"
#include "mgl_shader_abi.h"
#include "mgl_state_blocks.h"
#include "mgl_types_buffer.h"
#include "mgl_types_program.h"
#include "resource_table.h"

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

extern "C" {
void mglRecordActiveGeometryShaderQueryDraw(GLMContext ctx,
                                            GLuint64 invocations,
                                            GLuint64 primitivesEmitted);
void mglRecordActivePrimitiveQueryDraw(GLMContext ctx,
                                       GLuint64 generated,
                                       GLuint64 written);
void mglRecordActivePrimitiveQueryDrawIndexed(GLMContext ctx,
                                              GLuint streamIndex,
                                              GLuint64 generated,
                                              GLuint64 written);
GLboolean mglHasActiveIndexedPrimitiveQuery(GLMContext ctx);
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

struct GsAutoreleaseScope {
    NS::AutoreleasePool *pool;
    GsAutoreleaseScope() : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~GsAutoreleaseScope() { if (pool) pool->release(); }
};

struct GsScatterCache {
    std::mutex mutex;
    MTL::ComputePipelineState *scatter_pso = nullptr;
};

GsScatterCache &gsScatterCache() {
    static GsScatterCache *s = new GsScatterCache();
    return *s;
}

static MTL::ComputePipelineState *gsGetOrCreateScatterPSO(MTL::Device *device) {
    if (!device) return nullptr;
    GsScatterCache &c = gsScatterCache();
    {
        std::lock_guard<std::mutex> lk(c.mutex);
        if (c.scatter_pso) return c.scatter_pso;
    }
    const MGLAuxShaderAsset *asset = mglAuxShaderAssetFind("gs_xfb_scatter");
    if (!asset || !asset->data || asset->size == 0u) return nullptr;
    dispatch_data_t dd = dispatch_data_create(
        asset->data, asset->size, dispatch_get_global_queue(0, 0),
        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (!dd) return nullptr;
    NS::Error *err = nullptr;
    MTL::Library *lib = device->newLibrary(dd, &err);
    dispatch_release(dd);
    if (!lib) return nullptr;
    NS::String *name = NS::String::string("mgl_gs_xfb_scatter", NS::UTF8StringEncoding);
    MTL::Function *fn = lib->newFunction(name);
    lib->release();
    if (!fn) return nullptr;
    MTL::ComputePipelineState *pso = device->newComputePipelineState(fn, &err);
    fn->release();
    if (!pso) return nullptr;
    std::lock_guard<std::mutex> lk(c.mutex);
    if (c.scatter_pso) {
        pso->release();
        return c.scatter_pso;
    }
    c.scatter_pso = pso;
    return pso;
}

static bool gsInputModeAccepts(GLenum gsMode, GLenum drawMode) {
    switch (gsMode) {
        case GL_POINTS:
            return drawMode == GL_POINTS;
        case GL_LINES:
            return drawMode == GL_LINES || drawMode == GL_LINE_STRIP ||
                   drawMode == GL_LINE_LOOP;
        case GL_LINES_ADJACENCY:
            return drawMode == GL_LINES_ADJACENCY ||
                   drawMode == GL_LINE_STRIP_ADJACENCY;
        case GL_TRIANGLES:
            return drawMode == GL_TRIANGLES || drawMode == GL_TRIANGLE_STRIP ||
                   drawMode == GL_TRIANGLE_FAN;
        case GL_TRIANGLES_ADJACENCY:
            return drawMode == GL_TRIANGLES_ADJACENCY ||
                   drawMode == GL_TRIANGLE_STRIP_ADJACENCY;
        default:
            return false;
    }
}

static void gsNormalizeTopology(const Program *gs,
                                GLenum *outInMode,
                                GLenum *outOutMode,
                                uint32_t *outMtlPrim) {
    GLenum inMode = gs ? gs->geometry_input_type : GL_TRIANGLES;
    if (inMode != GL_POINTS && inMode != GL_LINES &&
        inMode != GL_LINES_ADJACENCY && inMode != GL_TRIANGLES &&
        inMode != GL_TRIANGLES_ADJACENCY) {
        inMode = GL_TRIANGLES;
    }
    GLenum outMode = gs ? gs->geometry_output_type : GL_TRIANGLE_STRIP;
    uint32_t prim = 3u; /* Triangle */
    if (outMode == GL_POINTS) {
        prim = 0u; /* Point */
    } else if (outMode == GL_LINE_STRIP) {
        prim = 1u; /* Line */
    } else {
        outMode = GL_TRIANGLE_STRIP;
        prim = 3u; /* Triangle */
    }
    if (outInMode) *outInMode = inMode;
    if (outOutMode) *outOutMode = outMode;
    if (outMtlPrim) *outMtlPrim = prim;
}

static uint32_t gsVertsPerInMode(GLenum inMode) {
    switch (inMode) {
        case GL_POINTS: return 1u;
        case GL_LINES: return 2u;
        case GL_LINES_ADJACENCY: return 4u;
        case GL_TRIANGLES_ADJACENCY: return 6u;
        default: return 3u;
    }
}

static uint32_t gsVertsPerOutPrim(uint32_t outPrim) {
    return (outPrim == 0u) ? 1u : (outPrim == 1u ? 2u : 3u);
}

static uint32_t readIndexElem(const uint8_t *bytes, GLenum indexType, uint32_t i) {
    switch (indexType) {
        case GL_UNSIGNED_BYTE:
            return bytes[i];
        case GL_UNSIGNED_SHORT: {
            uint16_t v;
            std::memcpy(&v, bytes + static_cast<size_t>(i) * 2u, sizeof(v));
            return v;
        }
        case GL_UNSIGNED_INT:
        default: {
            uint32_t v;
            std::memcpy(&v, bytes + static_cast<size_t>(i) * 4u, sizeof(v));
            return v;
        }
    }
}

/* Expand any of the 11 GL primitive modes (with optional index buffer &
 * primitive restart) into flat per-input-primitive vertex index tuples. */
static bool gsGatherTopology(const uint8_t *indexBytes,
                             GLenum indexType,
                             GLsizei count,
                             GLint first,
                             bool indexed,
                             bool restartEnabled,
                             uint32_t restartIndex,
                             GLenum drawMode,
                             std::vector<uint32_t> &outGather,
                             uint32_t *outPrims,
                             uint32_t *outMaxIdx) {
    outGather.clear();
    *outPrims = 0u;
    *outMaxIdx = 0u;
    if (count <= 0) return false;
    if (indexed && !indexBytes) return false;

    std::vector<uint32_t> run;
    run.reserve(static_cast<size_t>(count));
    uint32_t maxIdx = 0u;

    auto pushV = [&](uint32_t v) {
        outGather.push_back(v);
        if (v > maxIdx) maxIdx = v;
    };

    auto emitRun = [&]() {
        const size_t n = run.size();
        if (n == 0u) return;
        switch (drawMode) {
            case GL_POINTS:
                for (size_t i = 0; i < n; ++i) pushV(run[i]);
                break;
            case GL_LINES:
                for (size_t i = 0; i + 1 < n; i += 2) {
                    pushV(run[i]); pushV(run[i + 1]);
                }
                break;
            case GL_LINE_STRIP:
                for (size_t i = 0; i + 1 < n; ++i) {
                    pushV(run[i]); pushV(run[i + 1]);
                }
                break;
            case GL_LINE_LOOP:
                if (n >= 2) {
                    for (size_t i = 0; i + 1 < n; ++i) {
                        pushV(run[i]); pushV(run[i + 1]);
                    }
                    pushV(run[n - 1]); pushV(run[0]);
                }
                break;
            case GL_LINES_ADJACENCY:
                for (size_t i = 0; i + 3 < n; i += 4) {
                    pushV(run[i]); pushV(run[i + 1]);
                    pushV(run[i + 2]); pushV(run[i + 3]);
                }
                break;
            case GL_LINE_STRIP_ADJACENCY:
                for (size_t i = 0; i + 3 < n; ++i) {
                    pushV(run[i]); pushV(run[i + 1]);
                    pushV(run[i + 2]); pushV(run[i + 3]);
                }
                break;
            case GL_TRIANGLES:
                for (size_t i = 0; i + 2 < n; i += 3) {
                    pushV(run[i]); pushV(run[i + 1]); pushV(run[i + 2]);
                }
                break;
            case GL_TRIANGLE_STRIP:
                for (size_t i = 0; i + 2 < n; ++i) {
                    if ((i & 1u) == 0u) {
                        pushV(run[i]); pushV(run[i + 1]); pushV(run[i + 2]);
                    } else {
                        pushV(run[i + 1]); pushV(run[i]); pushV(run[i + 2]);
                    }
                }
                break;
            case GL_TRIANGLE_FAN:
                for (size_t i = 1; i + 1 < n; ++i) {
                    pushV(run[0]); pushV(run[i]); pushV(run[i + 1]);
                }
                break;
            case GL_TRIANGLES_ADJACENCY:
                for (size_t i = 0; i + 5 < n; i += 6) {
                    for (size_t k = 0; k < 6; ++k) pushV(run[i + k]);
                }
                break;
            case GL_TRIANGLE_STRIP_ADJACENCY:
                if (n >= 6) {
                    const size_t nprims = (n - 4) / 2;
                    for (size_t i = 0; i < nprims; ++i) {
                        const size_t b = 2 * i;
                        if (nprims == 1) {
                            pushV(run[0]); pushV(run[1]); pushV(run[2]);
                            pushV(run[5]); pushV(run[4]); pushV(run[3]);
                        } else if (i == 0) {
                            pushV(run[0]); pushV(run[1]); pushV(run[2]);
                            pushV(run[6]); pushV(run[4]); pushV(run[3]);
                        } else if (i + 1 == nprims) {
                            if ((i & 1u) == 1u) {
                                pushV(run[b + 2]); pushV(run[b - 2]); pushV(run[b]);
                                pushV(run[b + 3]); pushV(run[b + 4]); pushV(run[b + 5]);
                            } else {
                                pushV(run[b]); pushV(run[b - 2]); pushV(run[b + 2]);
                                pushV(run[b + 5]); pushV(run[b + 4]); pushV(run[b + 3]);
                            }
                        } else if ((i & 1u) == 1u) {
                            pushV(run[b + 2]); pushV(run[b - 2]); pushV(run[b]);
                            pushV(run[b + 3]); pushV(run[b + 4]); pushV(run[b + 6]);
                        } else {
                            pushV(run[b]); pushV(run[b - 2]); pushV(run[b + 2]);
                            pushV(run[b + 6]); pushV(run[b + 4]); pushV(run[b + 3]);
                        }
                    }
                }
                break;
            default:
                break;
        }
        run.clear();
    };

    for (GLsizei i = 0; i < count; ++i) {
        const uint32_t v = indexed
            ? readIndexElem(indexBytes, indexType, static_cast<uint32_t>(i))
            : static_cast<uint32_t>(first + i);
        if (indexed && restartEnabled && v == restartIndex) {
            emitRun();
            continue;
        }
        run.push_back(v);
    }
    emitRun();

    uint32_t vpp = 3u;
    switch (drawMode) {
        case GL_POINTS: vpp = 1u; break;
        case GL_LINES: case GL_LINE_STRIP: case GL_LINE_LOOP: vpp = 2u; break;
        case GL_LINES_ADJACENCY: case GL_LINE_STRIP_ADJACENCY: vpp = 4u; break;
        case GL_TRIANGLES_ADJACENCY: case GL_TRIANGLE_STRIP_ADJACENCY: vpp = 6u; break;
        default: vpp = 3u; break;
    }
    if (outGather.empty() || vpp == 0u) return false;
    *outPrims = static_cast<uint32_t>(outGather.size() / vpp);
    *outMaxIdx = maxIdx;
    return (*outPrims > 0u);
}

/* Map each GS input varying location to the producer (VS or TES) output slot.
 * Encoding follows mgl_air_gs_abi.h: 0 = unmapped/identity, N + 1 = producer slot N. */
static void gsFillLocationMap(Program *gs, Program *vs, Program *tes, uint32_t locMap[32]) {
    std::memset(locMap, 0, sizeof(uint32_t) * 32u);
    if (!gs) return;
    Program *prod = tes ? tes : vs;
    const int prodStage = tes ? _TESS_EVALUATION_SHADER : _VERTEX_SHADER;
    if (!prod) return;
    const MGLShaderResourceList *gsIns =
        &gs->shader_resources_list[_GEOMETRY_SHADER][_STAGE_INPUT_RES];
    const MGLShaderResourceList *prodOuts =
        &prod->shader_resources_list[prodStage][_STAGE_OUTPUT_RES];
    if (!gsIns->list || !prodOuts->list) return;

    auto stripBlock = [](const char *s) -> const char * {
        if (!s) return "";
        const char *dot = std::strrchr(s, '.');
        return dot ? (dot + 1) : s;
    };
    auto baseLen = [](const char *s) -> size_t {
        if (!s) return 0u;
        const char *br = std::strchr(s, '[');
        return br ? static_cast<size_t>(br - s) : std::strlen(s);
    };

    for (GLuint i = 0u; i < gsIns->count; ++i) {
        const MGLShaderResource &in = gsIns->list[i];
        if (in.is_per_patch || in.location >= 32u || !in.name || !in.name[0]) continue;
        const size_t inLen = baseLen(in.name);
        const char *inShort = stripBlock(in.name);
        const size_t inShortLen = baseLen(inShort);
        for (GLuint j = 0u; j < prodOuts->count; ++j) {
            const MGLShaderResource &out = prodOuts->list[j];
            if (out.is_per_patch || !out.name || !out.name[0]) continue;
            const size_t outLen = baseLen(out.name);
            const char *outShort = stripBlock(out.name);
            const size_t outShortLen = baseLen(outShort);
            const bool match =
                (inLen == outLen && std::strncmp(in.name, out.name, inLen) == 0) ||
                (inShortLen == outShortLen && std::strncmp(inShort, outShort, inShortLen) == 0);
            if (match) {
                GLuint slots = 1u;
                if (out.is_array && out.gl_array_size > 1) {
                    slots = static_cast<GLuint>(out.gl_array_size);
                }
                for (GLuint s = 0u; s < slots && (in.location + s) < 32u; ++s) {
                    locMap[in.location + s] = out.location + s + 1u;
                }
                break;
            }
        }
    }
}

static void gsXfbTypeInfo(GLenum gl_type, uint32_t *cols_out, uint32_t *rows_out,
                          uint32_t *comps_out, bool *is_double_out) {
    uint32_t cols = 1u, rows = 1u, comps = 1u;
    bool is_double = false;
    switch (gl_type) {
        case GL_DOUBLE: is_double = true; comps = 1u; break;
        case GL_DOUBLE_VEC2: is_double = true; comps = 2u; break;
        case GL_DOUBLE_VEC3: is_double = true; comps = 3u; break;
        case GL_DOUBLE_VEC4: is_double = true; comps = 4u; break;
        case GL_FLOAT_VEC2: case GL_INT_VEC2: case GL_UNSIGNED_INT_VEC2: case GL_BOOL_VEC2: comps = 2u; break;
        case GL_FLOAT_VEC3: case GL_INT_VEC3: case GL_UNSIGNED_INT_VEC3: case GL_BOOL_VEC3: comps = 3u; break;
        case GL_FLOAT_VEC4: case GL_INT_VEC4: case GL_UNSIGNED_INT_VEC4: case GL_BOOL_VEC4: comps = 4u; break;
        case GL_FLOAT_MAT2: cols = 2u; rows = 2u; comps = 4u; break;
        case GL_FLOAT_MAT3: cols = 3u; rows = 3u; comps = 9u; break;
        case GL_FLOAT_MAT4: cols = 4u; rows = 4u; comps = 16u; break;
        case GL_FLOAT_MAT2x3: cols = 2u; rows = 3u; comps = 6u; break;
        case GL_FLOAT_MAT2x4: cols = 2u; rows = 4u; comps = 8u; break;
        case GL_FLOAT_MAT3x2: cols = 3u; rows = 2u; comps = 6u; break;
        case GL_FLOAT_MAT3x4: cols = 3u; rows = 4u; comps = 12u; break;
        case GL_FLOAT_MAT4x2: cols = 4u; rows = 2u; comps = 8u; break;
        case GL_FLOAT_MAT4x3: cols = 4u; rows = 3u; comps = 12u; break;
        case GL_DOUBLE_MAT2: is_double = true; cols = 2u; rows = 2u; comps = 4u; break;
        case GL_DOUBLE_MAT3: is_double = true; cols = 3u; rows = 3u; comps = 9u; break;
        case GL_DOUBLE_MAT4: is_double = true; cols = 4u; rows = 4u; comps = 16u; break;
        case GL_DOUBLE_MAT2x3: is_double = true; cols = 2u; rows = 3u; comps = 6u; break;
        case GL_DOUBLE_MAT2x4: is_double = true; cols = 2u; rows = 4u; comps = 8u; break;
        case GL_DOUBLE_MAT3x2: is_double = true; cols = 3u; rows = 2u; comps = 6u; break;
        case GL_DOUBLE_MAT3x4: is_double = true; cols = 3u; rows = 4u; comps = 12u; break;
        case GL_DOUBLE_MAT4x2: is_double = true; cols = 4u; rows = 2u; comps = 8u; break;
        case GL_DOUBLE_MAT4x3: is_double = true; cols = 4u; rows = 3u; comps = 12u; break;
        default: break;
    }
    if (cols_out) *cols_out = cols;
    if (rows_out) *rows_out = rows;
    if (comps_out) *comps_out = comps;
    if (is_double_out) *is_double_out = is_double;
}

static uint32_t gsFillXfbScatterParams(Program *gs, MGLAIRGSXFBScatterParams *out) {
    std::memset(out, 0, sizeof(*out));
    for (uint32_t b = 0u; b < MGL_AIR_GS_MAX_STREAMS; ++b) {
        out->buffer_stream[b] = MGL_AIR_GS_XFB_NO_STREAM;
    }
    if (!gs || gs->transform_feedback_varying_count <= 0) return 0u;
    uint32_t fieldCount = 0u;
    uint32_t xfbBufferCount = 0u;
    /* First pass: compute each buffer's full stride including gl_SkipComponents*
     * entries (which have stream < 0) so trailing skips advance the buffer stride. */
    for (GLsizei vi = 0; vi < gs->transform_feedback_varying_count; ++vi) {
        const MGLTransformFeedbackVaryingPlan *plan = &gs->transform_feedback_layout[vi];
        if (plan->component_count == 0u) continue;
        if (plan->buffer_index >= MGL_AIR_GS_MAX_STREAMS) continue;
        if (plan->buffer_index + 1u > xfbBufferCount) {
            xfbBufferCount = plan->buffer_index + 1u;
        }
        const uint32_t endBytes = (plan->component_offset + plan->component_count) * 4u;
        if (endBytes > out->buffers[plan->buffer_index].stride) {
            out->buffers[plan->buffer_index].stride = endBytes;
        }
    }
    for (uint32_t b = 0u; b < MGL_AIR_GS_MAX_STREAMS; ++b) {
        if (gs->transform_feedback_explicit_stride[b] > out->buffers[b].stride) {
            out->buffers[b].stride = gs->transform_feedback_explicit_stride[b];
        }
    }
    for (uint32_t s = 0u; s < MGL_AIR_GS_MAX_STREAMS; ++s) {
        for (GLsizei vi = 0;
             vi < gs->transform_feedback_varying_count &&
             fieldCount < MGL_AIR_GS_XFB_MAX_FIELDS;
             ++vi) {
            const MGLTransformFeedbackVaryingPlan *plan = &gs->transform_feedback_layout[vi];
            if (plan->component_count == 0u || plan->stream < 0) continue;
            if (static_cast<uint32_t>(plan->stream) != s) continue;
            if (plan->buffer_index >= MGL_AIR_GS_MAX_STREAMS) continue;
            if (plan->buffer_index + 1u > xfbBufferCount) {
                xfbBufferCount = plan->buffer_index + 1u;
            }
            if (out->buffer_stream[plan->buffer_index] == MGL_AIR_GS_XFB_NO_STREAM) {
                out->buffer_stream[plan->buffer_index] = s;
            }
            const uint32_t endBytes = (plan->component_offset + plan->component_count) * 4u;
            if (endBytes > out->buffers[plan->buffer_index].stride) {
                out->buffers[plan->buffer_index].stride = endBytes;
            }
            const char *name = gs->transform_feedback_varying_names[vi];
            if (!name || !name[0]) continue;
            if (std::strncmp(name, "gl_SkipComponents", 17) == 0 ||
                std::strcmp(name, "gl_NextBuffer") == 0) {
                continue;
            }
            char baseName[96];
            std::strncpy(baseName, name, sizeof(baseName) - 1u);
            baseName[sizeof(baseName) - 1u] = '\0';
            if (char *br = std::strchr(baseName, '[')) *br = '\0';

            uint32_t srcOffset = UINT32_MAX;
            if (std::strcmp(baseName, "gl_Position") == 0 && plan->builtin) {
                srcOffset = MGL_AIR_PER_VERTEX_POSITION_OFFSET;
            } else if (std::strcmp(baseName, "gl_PointSize") == 0 && plan->builtin) {
                srcOffset = MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET;
            } else {
                MGLShaderResource *gsOut =
                    mglProgramFindStageOutputForXFBName(gs, _GEOMETRY_SHADER, name);
                if (gsOut) {
                    GLuint elem = 0u;
                    GLboolean isElem = GL_FALSE;
                    if (!mglTransformFeedbackArrayElement(name, &isElem, &elem)) continue;
                    uint32_t cols = 1u, rows = 1u, comps = 1u;
                    bool isDouble = false;
                    gsXfbTypeInfo(gsOut->gl_type, &cols, &rows, &comps, &isDouble);
                    GLuint loc = UINT32_MAX;
                    uint32_t arrCount = 1u;
                    if (isElem && gsOut->is_array) {
                        loc = gsOut->location + elem * (cols > 1u ? cols : 1u);
                    } else if (!isElem) {
                        loc = gsOut->location;
                        if (gsOut->is_array && gsOut->gl_array_size > 0) {
                            arrCount = (uint32_t)gsOut->gl_array_size;
                        }
                    } else {
                        continue;
                    }
                    const uint32_t elemByteUnit = isDouble ? 8u : 4u;
                    if (cols > 1u) {
                        for (uint32_t ae = 0u; ae < arrCount; ++ae) {
                            for (uint32_t c = 0u; c < cols; ++c) {
                                if (fieldCount >= MGL_AIR_GS_XFB_MAX_FIELDS) break;
                                MGLAIRGSXFBFieldDesc *fd = &out->fields[fieldCount++];
                                fd->buffer_index = plan->buffer_index;
                                fd->src_offset = MGL_AIR_PER_VERTEX_STRIDE +
                                                 (loc + ae * cols + c) * 16u;
                                fd->dst_offset = plan->component_offset * 4u +
                                                 (ae * cols + c) * rows * elemByteUnit;
                                fd->byte_count = rows * 4u;
                            }
                        }
                        continue;
                    }
                    if (isDouble || arrCount > 1u) {
                        for (uint32_t ae = 0u; ae < arrCount; ++ae) {
                            if (fieldCount >= MGL_AIR_GS_XFB_MAX_FIELDS) break;
                            MGLAIRGSXFBFieldDesc *fd = &out->fields[fieldCount++];
                            fd->buffer_index = plan->buffer_index;
                            fd->src_offset = MGL_AIR_PER_VERTEX_STRIDE +
                                             (loc + ae) * 16u;
                            fd->dst_offset = plan->component_offset * 4u +
                                             ae * comps * elemByteUnit;
                            fd->byte_count = comps * 4u;
                        }
                        continue;
                    }
                    srcOffset = MGL_AIR_PER_VERTEX_STRIDE + loc * 16u;
                }
            }
            if (srcOffset == UINT32_MAX) continue;
            MGLAIRGSXFBFieldDesc *fd = &out->fields[fieldCount++];
            fd->buffer_index = plan->buffer_index;
            fd->src_offset = srcOffset;
            fd->dst_offset = plan->component_offset * 4u;
            fd->byte_count = plan->component_count * 4u;
        }
    }
    out->field_count = fieldCount;
    out->buffer_count = xfbBufferCount;
    return xfbBufferCount;
}

static bool isCoreGsSlot(uint16_t slot) {
    return slot == MGL_AIR_GS_SLOT_INPUT ||
           slot == MGL_AIR_GS_SLOT_OUTPUT ||
           slot == MGL_AIR_GS_SLOT_COUNTS ||
           slot == MGL_AIR_GS_SLOT_GATHER ||
           slot == MGL_AIR_GS_SLOT_XFB ||
           slot == MGL_AIR_GS_SLOT_XFB_META ||
           slot == MGL_AIR_GS_SLOT_XFB_VIS ||
           slot == MGL_AIR_GS_SLOT_GATHER_PARAMS;
}

} // namespace

struct GsScratchBuf {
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
        return mglRenderAcquireScratchBuffer(
                   bytes ? bytes : 64u, 1, &mtl, &cpu, &cap, &cls) != 0 &&
               mtl != nullptr;
    }
    void release(bool idle = false) {
        if (mtl) {
            mglRenderRecycleScratchBuffer(mtl, cpu, cap, cls, 1, idle ? 1 : 0);
            mtl = nullptr;
            cpu = nullptr;
            cap = 0u;
            cls = 0u;
        }
    }
    ~GsScratchBuf() { release(false); }
};

extern "C" int mglRenderExecuteGeneralGs(
    void *ctx_void,
    const MGLExpansionBlocks *blocks,
    void *vs_program,
    void *gs_program,
    void *fs_program,
    void *tes_program,
    uint32_t gl_mode,
    int32_t first,
    int32_t count,
    uint32_t indexed,
    uint32_t index_type,
    uint64_t index_offset,
    int32_t base_vertex,
    uint32_t instances,
    uint32_t base_instance,
    void *pending_tes_input,
    uint64_t pending_tes_offset,
    uint32_t pending_tes_prims,
    uint32_t pending_tes_stride) {
    (void)fs_program;
    auto ctx = static_cast<GLMContext>(ctx_void);
    auto *vs = static_cast<Program *>(vs_program);
    auto *gs = static_cast<Program *>(gs_program);
    auto *tes = static_cast<Program *>(tes_program);
    if (!ctx || !blocks || !gs || !gs->shader_slots[_GEOMETRY_SHADER]) return 0;
    if (!pending_tes_input && !vs) return 0;
    if (instances == 0u) instances = 1u;

    const bool trace = (std::getenv("MGL_GS_TRACE") != nullptr);
    GLenum gsInMode = GL_TRIANGLES, gsOutMode = GL_TRIANGLE_STRIP;
    uint32_t outPrim = 3u;
    gsNormalizeTopology(gs, &gsInMode, &gsOutMode, &outPrim);
    if (!pending_tes_input && !gsInputModeAccepts(gsInMode, static_cast<GLenum>(gl_mode))) {
        if (trace) std::fprintf(stderr, "[GS_MESH] reject mode gsIn=0x%x gl=0x%x\n", gsInMode, gl_mode);
        return 0;
    }

    GsAutoreleaseScope arp;

    /* Ensure the compiled AIR 2.9 Metal Mesh GS function exists. */
    char fnErr[256] = {0};
    void *gsFnRaw = mglRenderEnsureStageVariantFunction(
        gs, _GEOMETRY_SHADER, mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u),
        fnErr, sizeof(fnErr));
    auto *gsFn = static_cast<MTL::Function *>(gsFnRaw);
    if (!gsFn || gsFn->functionType() != MTL::FunctionTypeMesh) {
        if (trace) {
            std::fprintf(stderr, "[GS_MESH] fail: gsFn=%p type=%d err=%s\n",
                         (void *)gsFn, gsFn ? (int)gsFn->functionType() : -1, fnErr);
        }
        return 0;
    }

    void *dev_raw = nullptr;
    void *res_raw = nullptr;
    if (!mglRenderExpansionGetDeviceAndResources(&dev_raw, &res_raw) ||
        !dev_raw || !res_raw) {
        return 0;
    }
    auto *device = static_cast<MTL::Device *>(dev_raw);
    auto *res_tbl = static_cast<MGLResourceTable *>(res_raw);

    /* Phase 1: Topology gather & VS capture (or pending TES handoff). */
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

    MGLAIRGSGatherParams gparams{};
    std::memset(&gparams, 0, sizeof(gparams));
    GsScratchBuf gatherScratch;
    MTL::Buffer *gatherBuf = nullptr;
    uint32_t gatherPrims = 0u;
    uint32_t gatherMaxIdx = 0u;
    MTL::Buffer *inputBuf = nullptr;
    uint64_t inputOffset = 0u;
    bool inputOwned = false;

    if (pending_tes_input) {
        inputBuf = static_cast<MTL::Buffer *>(pending_tes_input);
        inputOffset = pending_tes_offset;
        gatherPrims = pending_tes_prims;
        if (gatherPrims == 0u) return 1;
        gparams.vertices_per_instance = gatherPrims * gsVertsPerInMode(gsInMode);
        gparams.primitives_per_instance = gatherPrims;
        gparams.first_vertex = 0u;
        gparams.gather_enabled = 0u;
    } else {
        if (count <= 0) return 1;
        const bool needGather = (indexed != 0u) || (static_cast<GLenum>(gl_mode) != gsInMode);
        if (needGather) {
            const uint8_t *idxBytes = nullptr;
            if (indexed) {
                if (vtx->element_buffer_id == MGL_RESOURCE_ID_INVALID) return 1;
                auto *ibo = static_cast<MTL::Buffer *>(
                    mglResourceTableGetObject(res_tbl, vtx->element_buffer_id));
                if (!ibo || !ibo->contents() || index_offset > ibo->length()) return 1;
                idxBytes = static_cast<const uint8_t *>(ibo->contents()) + index_offset;
            }
            const bool fixedRestart = misc && ((misc->flags & (1u << 4)) != 0u);
            const bool restartOn =
                indexed && misc && (misc->primitive_restart_enable != 0u || fixedRestart);
            const uint32_t restartIdx = fixedRestart
                ? (index_type == GL_UNSIGNED_BYTE ? 0xFFu
                   : (index_type == GL_UNSIGNED_SHORT ? 0xFFFFu : 0xFFFFFFFFu))
                : (misc ? misc->primitive_restart_index : 0u);
            std::vector<uint32_t> gatherArr;
            if (!gsGatherTopology(idxBytes, static_cast<GLenum>(index_type),
                                  count, first, indexed != 0u, restartOn, restartIdx,
                                  static_cast<GLenum>(gl_mode), gatherArr,
                                  &gatherPrims, &gatherMaxIdx)) {
                return 1;
            }
            if (indexed && base_vertex != 0) {
                uint32_t newMax = 0u;
                for (uint32_t &v : gatherArr) {
                    const int64_t adj = static_cast<int64_t>(v) + static_cast<int64_t>(base_vertex);
                    if (adj < 0) return 1;
                    v = static_cast<uint32_t>(adj);
                    if (v > newMax) newMax = v;
                }
                gatherMaxIdx = newMax;
            }
            const uint64_t gatherBytes = gatherArr.size() * sizeof(uint32_t);
            if (!gatherScratch.acquire(gatherBytes) || !gatherScratch.contents()) return 1;
            std::memcpy(gatherScratch.contents(), gatherArr.data(), static_cast<size_t>(gatherBytes));
            gatherBuf = gatherScratch.buf();
            gparams.vertices_per_instance = indexed ? (gatherMaxIdx + 1u) : static_cast<uint32_t>(count);
            gparams.primitives_per_instance = gatherPrims;
            gparams.first_vertex = indexed ? 0u : static_cast<uint32_t>(first > 0 ? first : 0);
            gparams.gather_enabled = 1u;
        } else {
            const uint32_t vpp = gsVertsPerInMode(gsInMode);
            gatherPrims = static_cast<uint32_t>(count) / vpp;
            if (gatherPrims == 0u) return 1;
            gparams.vertices_per_instance = static_cast<uint32_t>(count);
            gparams.primitives_per_instance = gatherPrims;
            gparams.first_vertex = static_cast<uint32_t>(first > 0 ? first : 0);
            gparams.gather_enabled = 0u;
        }

        MGLTessVertexCapturePlan capPlan{};
        std::memset(&capPlan, 0, sizeof(capPlan));
        const uint32_t capVerts = indexed ? (gatherMaxIdx + 1u) : static_cast<uint32_t>(count);
        const uint32_t capFirst = indexed ? 0u : static_cast<uint32_t>(first > 0 ? first : 0);
        if (!mglTessPlanVertexCapture(vs, capVerts, instances, capFirst,
                                      base_instance, &capPlan)) {
            return 1;
        }
        void *capRaw = mglRenderRunVsCapture(
            vs, static_cast<uint32_t>(MGL_VARIANT_TESS_CAPTURE),
            vtx, rb, uni, pblk,
            capPlan.capture_size, capPlan.params, static_cast<uint32_t>(sizeof(capPlan.params)),
            indexed, capFirst, static_cast<uint32_t>(count),
            index_type, index_offset, base_vertex,
            instances, base_instance, blocks->draw_id, 0u /* GPU FIFO on r.packetQueue */);
        if (!capRaw) {
            if (trace) std::fprintf(stderr, "[GS_MESH] fail: capRaw=NULL\n");
            return 1;
        }
        inputBuf = static_cast<MTL::Buffer *>(capRaw);
        inputOffset = capPlan.capture_offset;
        inputOwned = true;
    }

    const uint32_t stageInStride = pending_tes_stride > 0u
        ? pending_tes_stride
        : (tes ? mglAIRPerVertexStrideForResources(
                     &tes->shader_resources_list[_TESS_EVALUATION_SHADER][_STAGE_OUTPUT_RES])
               : mglAIRPerVertexStrideForResources(
                     &vs->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES]));
    gparams.stage_in_stride = stageInStride ? stageInStride : MGL_AIR_PER_VERTEX_STRIDE;
    gsFillLocationMap(gs, vs, tes, gparams.loc_map);

    /* Phase 2: Mesh GS runtime flags, dummy/XFB buffers, and XFB meta. */
    const uint32_t invocations =
        (gs->geometry_invocations > 0u && gs->geometry_invocations <= 32u)
            ? gs->geometry_invocations : 1u;
    const uint32_t workItems = gatherPrims * instances * invocations;
    const uint32_t outputStride = mglAIRPerVertexStrideForResources(
        &gs->shader_resources_list[_GEOMETRY_SHADER][_STAGE_OUTPUT_RES]);
    const uint32_t maxVerts = gs->geometry_vertices_out > 0u ? gs->geometry_vertices_out : 1u;
    const MGLAIRGSOutputPrimitive airOut =
        (gsOutMode == GL_POINTS) ? MGL_AIR_GS_OUT_POINTS
        : (gsOutMode == GL_LINE_STRIP ? MGL_AIR_GS_OUT_LINE_STRIP
                                      : MGL_AIR_GS_OUT_TRIANGLE_STRIP);
    const uint32_t expandedVerts = mglAIRGSExpandedVertices(airOut, maxVerts);
    const uint32_t recordsPerPrim = mglAIRGSRecordsPerPrimitive(airOut, maxVerts);

    TransformFeedback *xfbState = mglContextTransformFeedback(ctx);
    const bool xfbActive = xfbState && xfbState->active && !xfbState->paused;
    const bool hasQueries =
        mglHasActiveIndexedPrimitiveQuery(ctx) ||
        mglHasActivePrimitiveQuery(ctx) ||
        mglHasActiveGeometryShaderQuery(ctx);
    const bool rasterDiscard = raster && ((raster->flags & (1u << 5)) != 0u);

    gparams.mesh_flags = 0u;
    if (rasterDiscard) gparams.mesh_flags |= MGL_AIR_GS_FLAG_RASTER_DISCARD;
    if (xfbActive) gparams.mesh_flags |= MGL_AIR_GS_FLAG_XFB_ACTIVE;
    if (hasQueries || xfbActive) gparams.mesh_flags |= MGL_AIR_GS_FLAG_QUERY_ACTIVE;
    gparams.vp_width = (vp && vp->viewports[0].width > 0.0f)
        ? vp->viewports[0].width : static_cast<float>(fb && fb->width ? fb->width : 1u);
    gparams.vp_height = (vp && vp->viewports[0].height > 0.0f)
        ? vp->viewports[0].height : static_cast<float>(fb && fb->height ? fb->height : 1u);

    MTL::Buffer *dummyBuf = static_cast<MTL::Buffer *>(mglRenderZeroDummyBuffer64());
    if (!dummyBuf) {
        if (inputOwned && inputBuf) inputBuf->release();
        return 1;
    }

    GsScratchBuf outputScratch;
    GsScratchBuf countsScratch;
    MTL::Buffer *outputBuf = nullptr;
    MTL::Buffer *countsBuf = nullptr;
    if (xfbActive) {
        const uint64_t outputBytes = static_cast<uint64_t>(workItems) * recordsPerPrim * outputStride;
        const uint64_t countsBytes = static_cast<uint64_t>(workItems) * MGL_AIR_GS_COUNTS_RECORD_BYTES;
        if (!outputScratch.acquire(outputBytes ? outputBytes : 64u) ||
            !countsScratch.acquire(countsBytes ? countsBytes : 64u) ||
            !outputScratch.contents() || !countsScratch.contents()) {
            if (inputOwned && inputBuf) inputBuf->release();
            return 1;
        }
        outputBuf = outputScratch.buf();
        countsBuf = countsScratch.buf();
        std::memset(outputBuf->contents(), 0, static_cast<size_t>(outputBytes ? outputBytes : 64u));
        std::memset(countsBuf->contents(), 0, static_cast<size_t>(countsBytes ? countsBytes : 64u));
        auto *cw = static_cast<uint32_t *>(countsBuf->contents());
        for (uint32_t w = 0u; w < workItems; ++w) {
            cw[w * MGL_AIR_GS_COUNTS_RECORD_WORDS + 1u] = 1u;
        }
    }

    MGLAIRGSXFBScatterParams scatterParams{};
    const uint32_t xfbBufCount = xfbActive ? gsFillXfbScatterParams(gs, &scatterParams) : 0u;
    uint64_t bufCap[MGL_AIR_GS_MAX_STREAMS] = {};
    uint64_t bufPhysBase[MGL_AIR_GS_MAX_STREAMS] = {};
    uint64_t bufDstOff[MGL_AIR_GS_MAX_STREAMS] = {};
    uint64_t bufRem[MGL_AIR_GS_MAX_STREAMS] = {};
    Buffer *bufDstGl[MGL_AIR_GS_MAX_STREAMS] = {};
    MTL::Buffer *bufDstMtl[MGL_AIR_GS_MAX_STREAMS] = {};

    GsScratchBuf xfbTempScratch;
    GsScratchBuf xfbVisScratch;
    GsScratchBuf xfbOffScratch;
    GsScratchBuf xfbWrScratch;
    MTL::Buffer *xfbTempBuf = nullptr;
    MTL::Buffer *xfbVisBuf = nullptr;
    MTL::Buffer *xfbOffBuf = nullptr;
    MTL::Buffer *xfbWrBuf = nullptr;
    MTL::ComputePipelineState *scatterPso = nullptr;

    if (xfbActive && xfbBufCount > 0u) {
        uint64_t physTotal = 0u;
        for (uint32_t b = 0u; b < xfbBufCount; ++b) {
            if (scatterParams.buffers[b].stride == 0u) continue;
            BufferBaseTarget *slot = mglContextXFBBufferBinding(ctx, b);
            if (!slot || !slot->buf) continue;
            const uint32_t rid = mglRenderBufferEnsureResourceId(slot->buf);
            auto *mtl = rid ? static_cast<MTL::Buffer *>(mglResourceTableGetObject(res_tbl, rid)) : nullptr;
            if (!mtl) continue;
            const uint64_t mtlLen = static_cast<uint64_t>(mtl->length());
            const uint64_t bufLen = (slot->buf->size > 0)
                ? std::min(mtlLen, static_cast<uint64_t>(slot->buf->size)) : 0u;
            const uint64_t slotOff = slot->offset > 0 ? static_cast<uint64_t>(slot->offset) : 0u;
            uint64_t vis = (slot->size > 0) ? static_cast<uint64_t>(slot->size)
                                            : (bufLen > slotOff ? bufLen - slotOff : 0u);
            if (slotOff + vis > bufLen) vis = bufLen > slotOff ? bufLen - slotOff : 0u;
            const uint64_t sessOff = static_cast<uint64_t>(xfbState->buffer_write_offsets[b]);
            if (sessOff >= vis) continue;
            const uint64_t rem = vis - sessOff;
            uint64_t maxCap = static_cast<uint64_t>(workItems) * expandedVerts * scatterParams.buffers[b].stride;
            uint64_t cap = std::min(rem, maxCap);
            if (cap > UINT32_MAX) cap = UINT32_MAX;
            bufRem[b] = rem;
            bufDstOff[b] = slotOff + sessOff;
            bufCap[b] = cap;
            bufPhysBase[b] = physTotal;
            bufDstGl[b] = slot->buf;
            bufDstMtl[b] = mtl;
            scatterParams.buffers[b].capacity_bytes = static_cast<uint32_t>(cap);
            scatterParams.buffers[b].capture_base = static_cast<uint32_t>(physTotal);
            physTotal += cap;
        }
        scatterParams.buffer_count = xfbBufCount;
        scatterParams.work_item_count = workItems;
        scatterParams.stage_out_stride = outputStride;
        scatterParams.records_per_primitive = recordsPerPrim;
        scatterParams.vertices_per_primitive = gsVertsPerOutPrim(outPrim);
        scatterParams.expanded_offset_records = MGL_AIR_GS_HEADER_RECORDS;

        if (physTotal > 0u) {
            const uint64_t visBytes = static_cast<uint64_t>(workItems) * MGL_AIR_GS_MAX_STREAMS * sizeof(uint32_t);
            if (xfbTempScratch.acquire(physTotal)) xfbTempBuf = xfbTempScratch.buf();
            if (xfbVisScratch.acquire(visBytes)) xfbVisBuf = xfbVisScratch.buf();
            if (xfbOffScratch.acquire(visBytes)) xfbOffBuf = xfbOffScratch.buf();
            if (xfbWrScratch.acquire(visBytes)) xfbWrBuf = xfbWrScratch.buf();
            scatterPso = gsGetOrCreateScatterPSO(device);
            if (xfbTempBuf && xfbTempBuf->contents()) std::memset(xfbTempBuf->contents(), 0, static_cast<size_t>(physTotal));
            if (xfbVisBuf && xfbVisBuf->contents()) std::memset(xfbVisBuf->contents(), 0, static_cast<size_t>(visBytes));
            if (xfbWrBuf && xfbWrBuf->contents()) std::memset(xfbWrBuf->contents(), 0, static_cast<size_t>(visBytes));
        }
    }

    MGLAIRGSXFBMeta xfbMeta{};
    std::memset(&xfbMeta, 0, sizeof(xfbMeta));
    for (uint32_t s = 0u; s < MGL_AIR_GS_MAX_STREAMS; ++s) {
        const bool cap = xfbTempBuf && bufCap[s] > 0u && scatterParams.buffers[s].stride > 0u;
        xfbMeta.stream[s].stride = cap ? scatterParams.buffers[s].stride : 0u;
        xfbMeta.stream[s].capacity_bytes = static_cast<uint32_t>(bufCap[s]);
        xfbMeta.stream[s].capture_base = static_cast<uint32_t>(bufPhysBase[s]);
        xfbMeta.buffer_stream[s] = xfbActive ? scatterParams.buffer_stream[s] : MGL_AIR_GS_XFB_NO_STREAM;
    }
    GsScratchBuf xfbMetaScratch;
    MTL::Buffer *xfbMetaBuf = nullptr;
    if (xfbMetaScratch.acquire(sizeof(xfbMeta)) && xfbMetaScratch.contents()) {
        std::memcpy(xfbMetaScratch.contents(), &xfbMeta, sizeof(xfbMeta));
        xfbMetaBuf = xfbMetaScratch.buf();
    }

    /* Phase 3: Single-pass AIR 2.9 Metal Mesh Render Pipeline dispatch.
     * Emulated-MS FBOs store each sample in its own 2DArray slice (stride 8):
     * iterate samples 0..msSamples-1, shifting non-layered attachment slices
     * or scaling gl_Layer via MGL_AIR_GS_FLAG_MS_LAYERED for layered MS arrays. */
    const MGLProgramBackend *gsPbe = mglProgramBackendView(gs);
    const uint64_t gsUnique = gsPbe
        ? ((gsPbe->pipeline_cache_instance_id << 16) ^ (gsPbe->pipeline_cache_generation + 1u))
        : 0ull;
    const uint64_t meshKey = gsUnique ^ (reinterpret_cast<uintptr_t>(gsFn) * 0x9E3779B97F4A7C15ull);
    const bool needCpuWait = xfbActive || hasQueries;
    const bool isEmulMS = fb && mglRenderFramebufferIsEmulatedMS(res_tbl, fb) != 0;
    const uint32_t msSamples = (isEmulMS && (*fb).samples > 1u) ? (*fb).samples : 1u;
    bool anyLayered = false;
    if (isEmulMS) {
        for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
            if ((fb->color_attachment_mask & (1u << ci)) != 0u && fb->color[ci].layered) {
                anyLayered = true;
                break;
            }
        }
        if (!anyLayered &&
            ((fb->depth.texture_id != MGL_RESOURCE_ID_INVALID && fb->depth.layered) ||
             (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID && fb->stencil.layered))) {
            anyLayered = true;
        }
    }

    for (uint32_t sampleIdx = 0u; sampleIdx < msSamples; ++sampleIdx) {
        MGLBlockFramebuffer fbSample{};
        const MGLBlockFramebuffer *fbUse = fb;
        MGLAIRGSGatherParams gparamsUse = gparams;
        if (isEmulMS) {
            if (anyLayered) {
                gparamsUse.mesh_flags |=
                    MGL_AIR_GS_FLAG_MS_LAYERED | ((sampleIdx & 0xFu) << 8u);
            } else {
                fbSample = *fb;
                mglRenderFramebufferShiftSampleSlice(res_tbl, &fbSample, sampleIdx);
                fbUse = &fbSample;
            }
            if (sampleIdx > 0u) {
                gparamsUse.mesh_flags &=
                    ~(MGL_AIR_GS_FLAG_XFB_ACTIVE | MGL_AIR_GS_FLAG_QUERY_ACTIVE);
            }
        }
        void *cb_r_raw = mglRenderExpansionBeginCb(nullptr, nullptr);
        void *renc_raw = nullptr;
        if (cb_r_raw && xfbMetaBuf && mglRenderExpansionBeginRasterSample(
                cb_r_raw, gsFn, meshKey, pblk, fbUse, blend, raster, ds, vp,
                rb, uni, misc, outPrim, isEmulMS ? static_cast<int>(sampleIdx) : -1,
                &renc_raw) && renc_raw) {
            auto *renc = static_cast<MTL::RenderCommandEncoder *>(renc_raw);

            /* Core Mesh GS ABI slots (matches air_metadata.cpp / mgl_air_gs_abi.h). */
            renc->setMeshBuffer(inputBuf, static_cast<NS::UInteger>(inputOffset), MGL_AIR_GS_SLOT_INPUT);
            renc->setMeshBuffer(outputBuf ? outputBuf : dummyBuf, 0u, MGL_AIR_GS_SLOT_OUTPUT);
            renc->setMeshBuffer(countsBuf ? countsBuf : dummyBuf, 0u, MGL_AIR_GS_SLOT_COUNTS);
            renc->setMeshBuffer(gatherBuf ? gatherBuf : dummyBuf, 0u, MGL_AIR_GS_SLOT_GATHER);
            renc->setMeshBuffer(xfbTempBuf ? xfbTempBuf : dummyBuf, 0u, MGL_AIR_GS_SLOT_XFB);
            renc->setMeshBuffer(xfbMetaBuf, 0u, MGL_AIR_GS_SLOT_XFB_META);
            renc->setMeshBuffer(xfbVisBuf ? xfbVisBuf : dummyBuf, 0u, MGL_AIR_GS_SLOT_XFB_VIS);
            renc->setMeshBytes(&gparamsUse, sizeof(gparamsUse), MGL_AIR_GS_SLOT_GATHER_PARAMS);

            /* User GS stage resources from MGLBlockResources (stage MGL_ABI_STAGE_GS). */
            if (rb) {
                const uint32_t tc = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
                    ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                uint64_t gs_smp_ids[32] = {};
                uint32_t gs_smp_count = 0u;
                uint64_t gs_first_smp_id = 0u;
                for (uint32_t i = 0u; i < tc; ++i) {
                    const MGLTextureBindingSlot &ts = rb->texture_slots[i];
                    if (ts.stage != MGL_ABI_STAGE_GS) continue;
                    if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
                        if (void *mt = mglResourceTableGetObject(res_tbl, ts.texture_id)) {
                            renc->setMeshTexture(static_cast<MTL::Texture *>(mt), ts.metal_slot);
                        }
                    }
                    if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
                        if (void *ms = mglResourceTableGetObject(res_tbl, ts.sampler_id)) {
                            MTL::SamplerState *smp = static_cast<MTL::SamplerState *>(ms);
                            const uint32_t sslot = ts.sampler_slot;
                            if (sslot < MGL_SHADOW_MAX_SAMPLERS) {
                                renc->setMeshSamplerState(smp, sslot);
                            }
                            if (sslot < 32u) {
                                const uint64_t sid = smp->gpuResourceID()._impl;
                                gs_smp_ids[sslot] = sid;
                                if (gs_first_smp_id == 0u) gs_first_smp_id = sid;
                                if (sslot + 1u > gs_smp_count) gs_smp_count = sslot + 1u;
                            }
                        }
                    }
                }
                if (gs_smp_count > MGL_SHADOW_MAX_SAMPLERS) {
                    for (uint32_t k = 0u; k < gs_smp_count; ++k) {
                        if (gs_smp_ids[k] == 0u) gs_smp_ids[k] = gs_first_smp_id;
                    }
                    renc->setMeshBytes(gs_smp_ids, gs_smp_count * sizeof(uint64_t),
                                       MGL_ABI_SAMPLER_TABLE_BUFFER_INDEX);
                }
                static const MGLSamplerWrapSlot kZeroGsWrap[MGL_SAMPLER_WRAP_SLOT_COUNT] = {};
                renc->setMeshBytes(kZeroGsWrap,
                                   sizeof(MGLSamplerWrapSlot) * MGL_SAMPLER_WRAP_SLOT_COUNT,
                                   MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX);
                const uint32_t bc = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
                    ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
                for (uint32_t i = 0u; i < bc; ++i) {
                    const MGLBufferBindingSlot &bs = rb->buffer_slots[i];
                    if (bs.stage != MGL_ABI_STAGE_GS) continue;
                    if (isCoreGsSlot(bs.metal_slot)) continue;
                    if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
                        if (void *mb = mglResourceTableGetObject(res_tbl, bs.buffer_id)) {
                            renc->setMeshBuffer(static_cast<MTL::Buffer *>(mb), bs.offset, bs.metal_slot);
                        }
                    }
                }
            }

            const uint32_t primsPerInst = gparamsUse.primitives_per_instance ? gparamsUse.primitives_per_instance : 1u;
            mglEncoderShadowRawDrawMeshThreadgroups(renc, primsPerInst, invocations, instances, 1u, 32u);

            const bool waitNow = needCpuWait && (sampleIdx + 1u == msSamples);
            mglRenderExpansionEndRaster(cb_r_raw, renc_raw, waitNow ? 1 : 0);
            if (trace) {
                std::fprintf(stderr, "[GS_MESH] mesh draw OK grid=(%u,%u,%u) outPrim=%u xfb=%d sample=%u/%u "
                             "fb(cmask=0x%x d=%u/%u s=%u/%u) ds(dt=%u dw=%u df=%u st=%u)\n",
                             primsPerInst, invocations, instances, outPrim, xfbActive ? 1 : 0,
                             sampleIdx, msSamples,
                             fbUse ? fbUse->color_attachment_mask : 0u,
                             fbUse ? fbUse->depth.texture_id : 0u, fbUse ? fbUse->depth.layered : 0u,
                             fbUse ? fbUse->stencil.texture_id : 0u, fbUse ? fbUse->stencil.layered : 0u,
                             ds ? ds->depth_test_enable : 0u, ds ? ds->depth_write_enable : 0u,
                             ds ? ds->depth_func : 0u, ds ? ds->stencil_test_enable : 0u);
            }
        } else {
            if (trace) std::fprintf(stderr, "[GS_MESH] fail: beginRaster failed\n");
            if (cb_r_raw) static_cast<MTL::CommandBuffer *>(cb_r_raw)->release();
        }
    }

    /* Phase 4: Ordered XFB scatter & destination copy-back. */
    uint64_t bufWritten[MGL_AIR_GS_MAX_STREAMS] = {};
    if (xfbActive && outputBuf && xfbTempBuf && xfbVisBuf && xfbOffBuf && xfbWrBuf && scatterPso &&
        xfbVisBuf->contents() && xfbOffBuf->contents() && xfbWrBuf->contents()) {
        const auto *vis = static_cast<const uint32_t *>(xfbVisBuf->contents());
        auto *offs = static_cast<uint32_t *>(xfbOffBuf->contents());
        for (uint32_t b = 0u; b < xfbBufCount && b < MGL_AIR_GS_MAX_STREAMS; ++b) {
            uint32_t running = 0u;
            for (uint32_t w = 0u; w < workItems; ++w) {
                const uint32_t idx = w * MGL_AIR_GS_MAX_STREAMS + b;
                offs[idx] = running;
                running += vis[idx];
            }
        }
        void *cb_sc_raw = mglRenderExpansionBeginCb(nullptr, nullptr);
        if (cb_sc_raw) {
            auto *cbSc = static_cast<MTL::CommandBuffer *>(cb_sc_raw);
            if (MTL::ComputeCommandEncoder *senc = cbSc->computeCommandEncoder()) {
                senc->setComputePipelineState(scatterPso);
                senc->setBytes(&scatterParams, sizeof(scatterParams), MGL_AIR_GS_XFB_SCATTER_PARAMS_SLOT);
                senc->setBuffer(xfbVisBuf, 0u, MGL_AIR_GS_XFB_SCATTER_VIS_SLOT);
                senc->setBuffer(xfbOffBuf, 0u, MGL_AIR_GS_XFB_SCATTER_OFFSET_SLOT);
                senc->setBuffer(outputBuf, 0u, MGL_AIR_GS_XFB_SCATTER_STAGE_OUT_SLOT);
                senc->setBuffer(xfbTempBuf, 0u, MGL_AIR_GS_XFB_SCATTER_XFB_SLOT);
                senc->setBuffer(xfbWrBuf, 0u, MGL_AIR_GS_XFB_SCATTER_WRITTEN_SLOT);
                const NS::UInteger tgW = workItems < 32u ? workItems : 32u;
                senc->dispatchThreads(MTL::Size(workItems, 1u, 1u), MTL::Size(tgW, 1u, 1u));
                senc->endEncoding();
            }
            mglRenderExpansionCommitCb(cbSc, 1);
            const auto *wr = static_cast<const uint32_t *>(xfbWrBuf->contents());
            for (uint32_t b = 0u; b < xfbBufCount && b < MGL_AIR_GS_MAX_STREAMS; ++b) {
                uint64_t sum = 0u;
                for (uint32_t w = 0u; w < workItems; ++w) {
                    sum += wr[w * MGL_AIR_GS_MAX_STREAMS + b];
                }
                bufWritten[b] = sum;
            }
        }

        auto *tempBytes = static_cast<uint8_t *>(xfbTempBuf->contents());
        for (uint32_t b = 0u; tempBytes && b < xfbBufCount && b < MGL_AIR_GS_MAX_STREAMS; ++b) {
            const uint32_t stride = scatterParams.buffers[b].stride;
            if (!bufDstMtl[b] || stride == 0u || bufWritten[b] == 0u) continue;
            mglXfbDecodeIntCarriersInBytes(
                tempBytes + bufPhysBase[b], bufWritten[b], stride, gs, b, _GEOMETRY_SHADER);
            const uint64_t copyBytes = std::min(bufWritten[b], bufRem[b]);
            if (copyBytes == 0u) continue;

            /* Preserve uncovered gl_SkipComponents bytes from destination buffer. */
            std::vector<uint8_t> covered(stride, 0u);
            for (GLsizei vi = 0; vi < gs->transform_feedback_varying_count; ++vi) {
                const MGLTransformFeedbackVaryingPlan *pl = &gs->transform_feedback_layout[vi];
                if (pl->buffer_index != b || pl->stream < 0 || pl->component_count == 0u)
                    continue;
                const uint32_t off = pl->component_offset * 4u;
                const uint32_t bytes = pl->component_count * 4u;
                for (uint32_t k = 0u; k < bytes && off + k < stride; ++k) {
                    covered[off + k] = 1u;
                }
            }
            const uint8_t *existing = nullptr;
            if (bufDstMtl[b]->contents() &&
                bufDstOff[b] + copyBytes <= static_cast<uint64_t>(bufDstMtl[b]->length())) {
                existing = static_cast<const uint8_t *>(bufDstMtl[b]->contents()) + bufDstOff[b];
            } else if (bufDstGl[b] && bufDstGl[b]->data.buffer_data &&
                       bufDstOff[b] + copyBytes <= static_cast<uint64_t>(bufDstGl[b]->size)) {
                existing = reinterpret_cast<const uint8_t *>(bufDstGl[b]->data.buffer_data) + bufDstOff[b];
            }
            uint8_t *srcSeg = tempBytes + bufPhysBase[b];
            if (existing) {
                for (uint64_t i = 0u; i < copyBytes; ++i) {
                    if (!covered[i % stride]) srcSeg[i] = existing[i];
                }
            }
            if (bufDstMtl[b]->contents() &&
                bufDstOff[b] + copyBytes <= static_cast<uint64_t>(bufDstMtl[b]->length())) {
                std::memcpy(static_cast<uint8_t *>(bufDstMtl[b]->contents()) + bufDstOff[b],
                            srcSeg, static_cast<size_t>(copyBytes));
            }
            if (bufDstGl[b]) {
                bufDstGl[b]->ever_written = GL_TRUE;
                if (bufDstGl[b]->data.buffer_data &&
                    bufDstOff[b] + copyBytes <= static_cast<uint64_t>(bufDstGl[b]->size)) {
                    std::memcpy(reinterpret_cast<uint8_t *>(bufDstGl[b]->data.buffer_data) + bufDstOff[b],
                                srcSeg, static_cast<size_t>(copyBytes));
                }
                bufDstGl[b]->cpu_shadow_pending = GL_FALSE;
                mglRenderMarkBufferCPUWrite(bufDstGl[b], static_cast<int64_t>(bufDstOff[b]),
                                            static_cast<int64_t>(copyBytes));
            }
            xfbState->buffer_write_offsets[b] += static_cast<GLuint64>(copyBytes);
        }
    }

    /* Phase 5: Record GS & XFB queries. */
    if ((xfbActive || hasQueries) && xfbMetaBuf && xfbMetaBuf->contents()) {
        const auto *meta = static_cast<const MGLAIRGSXFBMeta *>(xfbMetaBuf->contents());
        const uint32_t vppOut = gsVertsPerOutPrim(outPrim);
        uint64_t queryWritten0 = 0u;
        if (xfbActive) {
            bool set = false;
            for (uint32_t b = 0u; b < xfbBufCount && b < MGL_AIR_GS_MAX_STREAMS; ++b) {
                if (meta->buffer_stream[b] != 0u || scatterParams.buffers[b].stride == 0u) continue;
                const uint64_t primBytes = static_cast<uint64_t>(vppOut) * scatterParams.buffers[b].stride;
                const uint64_t w = primBytes ? (bufWritten[b] / primBytes) : 0u;
                if (!set || w < queryWritten0) { queryWritten0 = w; set = true; }
            }
        }
        const uint32_t maxPer = (gsOutMode == GL_POINTS) ? maxVerts
                              : (gsOutMode == GL_LINE_STRIP ? (maxVerts > 1u ? maxVerts - 1u : 0u)
                                                            : (maxVerts > 2u ? maxVerts - 2u : 0u));
        const uint64_t maxGen = static_cast<uint64_t>(workItems) * maxPer;
        uint64_t queryGen0 = meta->stream[0].generated;
        if (queryGen0 > maxGen) {
            if (countsBuf && countsBuf->contents()) {
                const auto *cw = static_cast<const uint32_t *>(countsBuf->contents());
                const uint32_t emitWord = MGL_AIR_GS_COUNTS_ARGS_WORDS + (MGL_AIR_GS_COUNT_EMITTED - 1u);
                uint64_t emitSum = 0u, vertSum = 0u;
                for (uint32_t w = 0u; w < workItems; ++w) {
                    emitSum += cw[w * MGL_AIR_GS_COUNTS_RECORD_WORDS + emitWord];
                    vertSum += cw[w * MGL_AIR_GS_COUNTS_RECORD_WORDS];
                }
                queryGen0 = (gsOutMode == GL_POINTS) ? emitSum : (vppOut ? vertSum / vppOut : 0u);
                if (queryGen0 > maxGen) queryGen0 = 0u;
            } else {
                queryGen0 = 0u;
            }
        }
        if (trace) {
            const float *tf = (xfbTempBuf && xfbTempBuf->contents())
                ? static_cast<const float *>(xfbTempBuf->contents()) : nullptr;
            std::fprintf(stderr, "[GS_MESH] query: metaGen0=%u maxGen=%llu qGen0=%llu qWr0=%llu "
                         "bufCap0=%llu bufRem0=%llu bufWr0=%llu xfbActive=%d fcnt=%u "
                         "f0=(src=%u dst=%u bytes=%u) vals=(%.1f,%.1f,%.1f,%.1f)\n",
                         meta->stream[0].generated, (unsigned long long)maxGen,
                         (unsigned long long)queryGen0, (unsigned long long)queryWritten0,
                         (unsigned long long)bufCap[0], (unsigned long long)bufRem[0],
                         (unsigned long long)bufWritten[0], xfbActive ? 1 : 0,
                         scatterParams.field_count,
                         scatterParams.field_count ? scatterParams.fields[0].src_offset : 0u,
                         scatterParams.field_count ? scatterParams.fields[0].dst_offset : 0u,
                         scatterParams.field_count ? scatterParams.fields[0].byte_count : 0u,
                         tf ? tf[0] : -1.f, tf ? tf[1] : -1.f, tf ? tf[2] : -1.f, tf ? tf[3] : -1.f);
        }
        mglRecordActiveGeometryShaderQueryDraw(ctx, workItems, queryGen0);
        const uint32_t streamCount = gs->geometry_stream_count > 0u
            ? std::min<uint32_t>(gs->geometry_stream_count, MGL_AIR_GS_MAX_STREAMS) : 1u;
        if (streamCount > 1u) {
            for (uint32_t s = 0u; s < streamCount; ++s) {
                uint64_t genS = (s == 0u) ? queryGen0 : static_cast<uint64_t>(meta->stream[s].generated);
                uint64_t wrS = (s == 0u) ? queryWritten0 : 0u;
                if (s > 0u && xfbActive) {
                    bool setS = false;
                    for (uint32_t b = 0u; b < xfbBufCount && b < MGL_AIR_GS_MAX_STREAMS; ++b) {
                        if (meta->buffer_stream[b] != s || scatterParams.buffers[b].stride == 0u) continue;
                        const uint64_t pb = static_cast<uint64_t>(vppOut) * scatterParams.buffers[b].stride;
                        const uint64_t w = pb ? (bufWritten[b] / pb) : 0u;
                        if (!setS || w < wrS) { wrS = w; setS = true; }
                    }
                }
                mglRecordActivePrimitiveQueryDrawIndexed(ctx, s, genS, wrS);
            }
        } else {
            mglRecordActivePrimitiveQueryDraw(ctx, queryGen0, xfbActive ? queryWritten0 : 0u);
        }
        if (xfbActive) {
            xfbState->primitives_generated += queryGen0;
            xfbState->primitives_written += queryWritten0;
        }
    }

    xfbMetaScratch.release(needCpuWait);
    xfbTempScratch.release(needCpuWait);
    xfbVisScratch.release(needCpuWait);
    xfbOffScratch.release(needCpuWait);
    xfbWrScratch.release(needCpuWait);
    outputScratch.release(needCpuWait);
    countsScratch.release(needCpuWait);
    gatherScratch.release(needCpuWait);
    if (inputOwned && inputBuf) inputBuf->release();
    return 1;
}

#else /* MGL_PLATFORM_SHELL_SMOKE */

extern "C" int mglRenderExecuteGeneralGs(void *, const MGLExpansionBlocks *,
                                           void *, void *, void *, void *,
                                           uint32_t, int32_t, int32_t, uint32_t,
                                           uint32_t, uint64_t, int32_t, uint32_t,
                                           uint32_t, void *, uint64_t, uint32_t,
                                           uint32_t) {
    return 0;
}

#endif /* MGL_PLATFORM_SHELL_SMOKE */
