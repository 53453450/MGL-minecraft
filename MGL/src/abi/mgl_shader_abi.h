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
 * mgl_shader_abi.h
 * MGL - pure C ABI boundary between the C/ObjC side and the C++ AIR
 * backend (see docs/AIR_SHADER_BACKEND_DESIGN.md).  C/ObjC code never
 * sees LLVM types; it hands GLSL source to mglShaderCompileGLSL and
 * receives a self-contained .metallib byte blob for newLibraryWithData.
 */

#ifndef MGL_SHADER_ABI_H
#define MGL_SHADER_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct GLMContextRec_t *GLMContext;

#include "mgl_types_program.h"
#include "mgl_subroutine_table.h"

/* ---------------------------------------------------------------------------
 * AIR codegen epoch
 *
 * Bump MGL_AIR_CODEGEN_EPOCH whenever the AIR backend changes what it emits
 * for a given GLSL input: argument order, the flat-uint split-float carrier
 * expansion, air.* metadata argument indices, buffer/attribute layout, ...
 *
 * The value is part of the on-disk pipeline binary archive's file name, so a
 * bump turns every archive written by an older build into a clean miss
 * instead of a silent reuse of PSOs that were compiled from different AIR.
 * Without it, rebuilding MGL after a shader-compiler change still loads the
 * previous run's archive and can put pre-change pipelines back on screen.
 *
 * History:
 *   1 - fragment buffer argument index was "one slot per varying symbol", so a
 *       flat uint expanded into two float carriers left the ubo metadata one
 *       slot too low, colliding with the last varying's argument index.
 *   2 - argument indices derived from the real parameter slots, plus a
 *       structural verification guard over the emitted argument metadata.
 *   5 - subroutine dispatch chain falls through to the first implementation
 *       when the loaded selection matches no implementation (the ARB
 *       default-selection case), instead of executing nothing.
 *   12 - D1-D8 AIR codegen fixes (fragment color <4-component widening to
 *        vec4, refract scalar eta broadcast, roundEven -> air.rint.f32,
 *        unified lvalue writeback, lexical scoping & shadowed-global SSA
 *        dominance); invalidates stale epoch 11 .mglair and PSO archives.
 *   13 - Bare return/discard lvalue snapshot before move, gl_SubgroupID
 *        thread index, 3D sample offset vec3, and exprType() overload fixes.
 *   14 - float->uint / uint64_t coerceScalar uses maxnum(v, 0) + FPToUI so
 *        negative floats clamp to 0u instead of wrapping via FPToSI.
 *   15 - matCxR(vecN) single-vector ctor, block member layout(component) +
 *        qualifiers, matCxR op= scalar sema, logical XOR ^^, double array
 *        extent folding, and compound interface-block member assignment.
 *   16 - out-only parameters preserve matching caller locals or zero-init
 *        (never UndefValue), and uninitialized local SSA slots zero-init so
 *        fast-math cannot fold BSL/Insanity terrain shading to vec3(0).
 *   17 - isnan, isinf, and float self-equality/inequality lower via integer
 *        bitcasts so fast-math (nnan/ninf) does not fold NaN/Inf guards
 *        (e.g., Spooklementary/Complementary TAA) to false.
 *   19 - ordinary VS reads {glPointSize, PROGRAM_POINT_SIZE} from slot 15
 *        (kMGLPointSizeBufferIndex) when user buffers do not occupy it.
 *   20 - late-Z forced for FS with writable storage side effects, expanded
 *        slot-30 frag_params (float[6]) for per-sample gl_SampleMaskIn and
 *        GL_SAMPLE_MASK, and emulated MSAA alpha-to-coverage variant.
 *   21 - sampler2DRect textureGradOffset reads offset from the last argument
 *        and drops dPdx/dPdy instead of passing vec2 dPdy as scalar bias.
 *   22 - A2C explicitly looks up color output location 0 index 0 (skips undef
 *        or non-0 locations), and dropped gradient args preserve side effects.
 *   23 - Wave 1 audit fixes: VS matrix-array capture column split, outerProduct
 *        / matrixCompMult float coercion, mix(d,d,bool) i64 select, do-while/for
 *        short-circuit PHI tail blocks, dynamic r32f image array load PHI type,
 *        and 1D/1DArray textureGrad int widening.
 *   24 - Wave 2A audit fixes: unified software custom border / reduction
 *        filtering (with GL_LINEAR, offset, 2D_RECT, 1D_ARRAY width, bounds
 *        guards), textureQueryLod deriv_scale & ClampARB bias dedup, composable
 *        reduction+lod_bias variant, fragDataLocation reflection/codegen
 *        alignment, and NO_FRAG_DEPTH gl_FragDepth alloca.
 *   25 - Wave 2B audit fixes: GS stream > 0 gl_PointSize store, declaration-
 *        order xfb_buffer/stream defaults, block-level & comma-declarator
 *        xfb_offset propagation.
 *   26 - Wave 4 GPU pass: promote engine constant buffers (point_size_params,
 *        draw_params, sampler_wrap) to addrspace(2) with air-buffer-no-alias
 *        and !invariant.load, plus attrs on lod_bias/fragcoord_params.
 *   27 - Wave 7b P1-4: gate VS [[point_size]] and mgl_point_size_params to
 *        GL_POINTS variant (MGL_VARIANT_POINT_SIZE) or explicit gl_PointSize.
 *   28 - Wave 8 P1-5: opt-in FP16 fragment color output variant
 *        (MGL_VARIANT_FP16_COLOR_OUT) for 8-bit UNORM/SNORM/sRGB render targets.
 *   29 - Wave 9a: reassociate non-precise matrix-matrix-vector chains
 *        ((M1 * M2) * v -> M1 * (M2 * v) and v * (M1 * M2) -> (v * M1) * M2).
 */
/* Plain integer (no u suffix): the pipeline archive key stringizes this macro,
 * and a suffix would end up inside the file name. */
#define MGL_AIR_CODEGEN_EPOCH 29

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLShaderStage {
    MGL_STAGE_VERTEX = 0,
    MGL_STAGE_FRAGMENT,
    MGL_STAGE_COMPUTE,
    /* M3: tessellation + geometry (Metal 4: native tessellation factors +
     * post-tessellation vertex; GS via compute expansion). */
    MGL_STAGE_TESS_CONTROL,
    MGL_STAGE_TESS_EVALUATION,
    MGL_STAGE_GEOMETRY,
} MGLShaderStage;

/* Stage execution metadata needed by the renderer.  Values use GL enums at
 * the C ABI boundary so Program does not depend on parser-private enums. */
/* Builtins a stage's IR/TU references, one bit per builtin.  This is the exact
 * replacement for the ObjC layer's `strstr(shader->src, "gl_X")` scans, which
 * predate IR reflection: every gl_ builtin is filtered out of the reflected
 * resource lists, so the scans were the only way to answer "does this stage
 * touch gl_PointSize / gl_PrimitiveID / gl_Layer / ...".  The frontend already
 * has to know each of these to emit the corresponding store or load, so it
 * publishes the fact here instead of letting callers re-parse the source text
 * (which also matched comments, string literals and longer identifiers). */
enum {
    MGL_AIR_BUILTIN_POINT_SIZE     = 1u << 0,
    MGL_AIR_BUILTIN_PRIMITIVE_ID   = 1u << 1,
    MGL_AIR_BUILTIN_CLIP_DISTANCE  = 1u << 2,
    MGL_AIR_BUILTIN_CULL_DISTANCE  = 1u << 3,
    MGL_AIR_BUILTIN_LAYER          = 1u << 4,
    MGL_AIR_BUILTIN_VIEWPORT_INDEX = 1u << 5,
    MGL_AIR_BUILTIN_TESS_LEVEL     = 1u << 6,
    MGL_AIR_BUILTIN_VERTEX_ID      = 1u << 7,  /* gl_VertexID/gl_VertexIndex */
    MGL_AIR_BUILTIN_FRAG_COORD     = 1u << 8,  /* gl_FragCoord               */
    MGL_AIR_BUILTIN_NUM_SAMPLES    = 1u << 9,  /* gl_NumSamples              */
    MGL_AIR_BUILTIN_SAMPLE_ID      = 1u << 10, /* gl_SampleID                */
    MGL_AIR_BUILTIN_SAMPLE_POSITION = 1u << 11,/* gl_SamplePosition          */
    MGL_AIR_BUILTIN_SAMPLE_MASK    = 1u << 12, /* gl_SampleMask(In)          */
    /* Builtin *functions* the stage calls (see the call-name match in
     * mglFrontendBuiltinUsed), plus the `sample` interpolation qualifier. */
    MGL_AIR_BUILTIN_INTERPOLATE_AT_SAMPLE = 1u << 13,
    MGL_AIR_BUILTIN_INTERPOLATE_AT_OFFSET = 1u << 14,
    MGL_AIR_BUILTIN_SAMPLE_INTERPOLATION  = 1u << 15,
    MGL_AIR_BUILTIN_POINT_COORD    = 1u << 16, /* gl_PointCoord              */
    MGL_AIR_BUILTIN_BASE_VERTEX    = 1u << 17, /* gl_BaseVertex(ARB)         */
    MGL_AIR_BUILTIN_BASE_INSTANCE  = 1u << 18, /* gl_BaseInstance(ARB)       */
    MGL_AIR_BUILTIN_DRAW_ID        = 1u << 19, /* gl_DrawID(ARB)             */
    /* dFdy* / interpolateAtOffset / interpolateAtSample: their Y direction
     * follows the target's row order, which the stage learns at draw time
     * from the fragment parameter buffer. */
    MGL_AIR_BUILTIN_DERIV_Y        = 1u << 20,
    MGL_AIR_BUILTIN_POST_DEPTH_COVERAGE = 1u << 21,
    MGL_AIR_BUILTIN_FRAG_DEPTH     = 1u << 22,
    MGL_AIR_BUILTIN_FLAT_INPUT     = 1u << 23,
};

typedef struct MGLAIRStageInfo {
    /* MGL_AIR_BUILTIN_* mask of the builtins this stage references. */
    uint32_t builtin_mask;
    uint32_t tess_control_output_vertices;
    uint32_t tess_patch_vertices;   /* TES: control points per patch
                                     * (TCS output or glPatchParameteri) */
    uint32_t tess_gen_mode;
    uint32_t tess_gen_spacing;
    uint32_t tess_gen_vertex_order;
    uint32_t tess_gen_point_mode;
    /* 1 if TES source declared triangles/quads/isolines (link requires it). */
    uint32_t tess_gen_mode_specified;
    /* 1 if TES reads gl_TessLevelOuter/Inner (GL 4.6 §11.2.3). Those
     * builtins need the exact float32 factor record, so the TES is compiled
     * as compute rather than Metal post-tessellation. */
    uint32_t uses_tess_level;
    uint32_t geometry_input_type;
    uint32_t geometry_output_type;
    uint32_t geometry_vertices_out;
    uint32_t geometry_max_vertices_specified; /* 1 if layout(max_vertices) present */
    uint32_t geometry_invocations;
    uint32_t uses_cull_distance;
    uint32_t cull_distance_count;
    uint32_t clip_distance_count;
    uint32_t needs_runtime_array_size_buffer;
    uint32_t needs_sparse_residency;
    uint32_t sparse_residency_buffer_index;
    /* 1 when #extension GL_ARB_bindless_texture was enabled for this TU. */
    uint32_t needs_bindless_heap;
    /* 1 when a fragment stage optimizes down to a pure side-effect-free
     * `ret void` (no color/depth/sampleMask outputs, no discard, no memory
     * stores), enabling Metal depth-only pipelines (fragmentFunction = nil). */
    uint32_t is_noop_fragment;
    /* 1 when a VS reads {glPointSize, PROGRAM_POINT_SIZE} from slot 15. */
    uint32_t uses_point_size_params;
    /* FS: blend_support_* qualifiers (MGL_AST_BLEND_SUPPORT_* bits). */
    uint32_t blend_support;
    /* GS multi-stream (GL 4.6 §11.1.3.4): stream 0 is rasterized; streams
     * 1..3 feed transform feedback only and require points output.  The
     * per-stream XFB capture record is position (16B) + that stream's
     * varyings in ascending location order (16B each). */
    uint32_t gs_stream_count;            /* number of streams used (1..4) */
    uint32_t gs_stream_varying_count[4];
    uint32_t gs_stream_xfb_stride[4];
    /* Compute: layout(local_size_*) — 0 means unspecified (dispatch uses 1). */
    uint32_t compute_local_size_x;
    uint32_t compute_local_size_y;
    uint32_t compute_local_size_z;
    uint32_t shared_memory_bytes;
    /* GLSL 4.0: types, implementations and subroutine uniforms of this stage. */
    MGLAIRSubroutineTable subroutines;
} MGLAIRStageInfo;

/* Fixed inter-stage record shared by VS capture, TCS, TES and the GS compute
 * expansion path.  Keeping the offsets in the public C ABI prevents the AIR
 * backend and renderer from silently drifting apart when built separately.
 *
 * Layout version 2 (ARCHITECTURE_AUDIT A04): cull distances no longer alias
 * layer / viewport_index / stream.  Cache keys that embed the per-vertex
 * stride or this version must be bumped together with consumers. */
enum {
    MGL_AIR_PER_VERTEX_LAYOUT_VERSION = 2,
    MGL_AIR_PER_VERTEX_POSITION_OFFSET = 0,
    MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET = 16,
    MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET = 20,
    MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT = 8,
    /* gl_ClipDistance (GL_MAX_CLIP_DISTANCES): plain-VS output array. */
    MGL_MAX_CLIP_DISTANCES = 8,
    /* Full 8 cull floats occupy @20..@51; layer/viewport/stream follow. */
    MGL_AIR_PER_VERTEX_LAYER_OFFSET = 52,
    MGL_AIR_PER_VERTEX_VIEWPORT_INDEX_OFFSET = 56,
    /* GS multi-stream XFB: stream id stamped by EmitStreamVertex so the
     * pass-2 scatter can attribute each record to its stream (GL 4.6
     * §11.1.3.4).  Stream-0 records are identified by region, not stamp. */
    MGL_AIR_PER_VERTEX_STREAM_OFFSET = 60,
    /* GS-written gl_PrimitiveID at a dedicated offset; ferried to the
     * fragment stage through the reserved varying location below. */
    MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET = 64,
    /* gl_ClipDistance array for GS/TCS/TES per-vertex records.  Kept
     * 16-byte aligned for float4 loads in passthrough Metal paths. */
    MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET = 80,
    MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT = MGL_MAX_CLIP_DISTANCES,
    /* Reserved varying location carrying gl_PrimitiveID from the geometry
     * passthrough vertex function to the fragment shader.  It is an internal
     * Metal interface tag (never a GLSL-visible location), so it only has to
     * stay outside the range applications may occupy.  With
     * GL_MAX_VERTEX_OUTPUT_COMPONENTS reported as 128 that range is locations
     * 0..31, so the carrier sits at 32: reserving 31 (as this did while the
     * limit was 64) would collide with the app's own varying at location 31.
     * The id reaches the fragment stage as an interface tag only; the value
     * itself travels in the per-vertex record at
     * MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET, so this does not widen any
     * record or consume a Metal stage-out slot beyond the one attribute. */
    MGL_AIR_PRIMITIVE_ID_LOCATION = 32,
    MGL_AIR_PER_VERTEX_STRIDE = 112,
};

/* Byte layout of one per-vertex record.  The kernel and the renderer
 * address every field through the MGL_AIR_PER_VERTEX_* offsets above;
 * this struct mirrors those constants for documentation and static
 * checking.  Fields are non-overlapping (A04). */
typedef struct MGLAIRPerVertexRecord {
    float position[4];          /* @0                                    */
    float point_size;           /* @16                                   */
    float cull_distance[8];     /* @20 .. @51                            */
    int32_t layer;              /* @52                                   */
    int32_t viewport_index;     /* @56                                   */
    uint32_t stream;            /* @60                                   */
    int32_t primitive_id;       /* @64                                   */
    uint32_t _pad_align_clip[3]; /* @68 .. @79                           */
    float clip_distance[8];     /* @80 .. @111                           */
} MGLAIRPerVertexRecord;

#include <stddef.h>
#if defined(__cplusplus)
#define MGL_AIR_VA_STATIC_ASSERT(c, m) static_assert(c, m)
#else
#define MGL_AIR_VA_STATIC_ASSERT(c, m) _Static_assert(c, m)
#endif
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, position) ==
                  MGL_AIR_PER_VERTEX_POSITION_OFFSET,
              "position offset drift");
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, point_size) ==
                  MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET,
              "point_size offset drift");
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, cull_distance) ==
                  MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET,
              "cull_distance offset drift");
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, layer) ==
                  MGL_AIR_PER_VERTEX_LAYER_OFFSET,
              "layer offset must match the kernel's store offset");
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, viewport_index) ==
                  MGL_AIR_PER_VERTEX_VIEWPORT_INDEX_OFFSET,
              "viewport_index offset must match the kernel's store offset");
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, stream) ==
                  MGL_AIR_PER_VERTEX_STREAM_OFFSET,
              "stream offset must match the kernel's stamp offset");
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, primitive_id) ==
                  MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET,
              "primitive_id offset drift");
MGL_AIR_VA_STATIC_ASSERT(offsetof(MGLAIRPerVertexRecord, clip_distance) ==
                  MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET,
              "clip_distance offset drift");
MGL_AIR_VA_STATIC_ASSERT(sizeof(MGLAIRPerVertexRecord) == MGL_AIR_PER_VERTEX_STRIDE,
              "record size drift");
/* Field ranges must not overlap (ARCHITECTURE_AUDIT A04). */
MGL_AIR_VA_STATIC_ASSERT(
    MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET +
            MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT * 4u ==
        MGL_AIR_PER_VERTEX_LAYER_OFFSET,
    "cull_distance must end where layer begins");
MGL_AIR_VA_STATIC_ASSERT(
    MGL_AIR_PER_VERTEX_LAYER_OFFSET + 4u == MGL_AIR_PER_VERTEX_VIEWPORT_INDEX_OFFSET &&
        MGL_AIR_PER_VERTEX_VIEWPORT_INDEX_OFFSET + 4u == MGL_AIR_PER_VERTEX_STREAM_OFFSET &&
        MGL_AIR_PER_VERTEX_STREAM_OFFSET + 4u == MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET,
    "layer/viewport/stream/primitive_id must be contiguous ints");
MGL_AIR_VA_STATIC_ASSERT(
    (MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET % 16u) == 0u,
    "clip_distance must stay 16-byte aligned");
MGL_AIR_VA_STATIC_ASSERT(
    MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET + 4u <= MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET,
    "built-in ints must not overlap clip_distance");
MGL_AIR_VA_STATIC_ASSERT(
    MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET +
            MGL_AIR_PER_VERTEX_CLIP_DISTANCE_COUNT * 4u ==
        MGL_AIR_PER_VERTEX_STRIDE,
    "clip_distance must fill the end of the record");

static inline uint32_t mglAIRVaryingLocationSpan(GLuint gl_type,
                                                 GLint array_size)
{
    /* GL 4.6 §4.4.1: matrices consume one location per column. */
    uint32_t cols = 1u;
    switch (gl_type) {
        case GL_FLOAT_MAT2:
        case GL_FLOAT_MAT2x3:
        case GL_FLOAT_MAT2x4:
        case GL_DOUBLE_MAT2:
        case GL_DOUBLE_MAT2x3:
        case GL_DOUBLE_MAT2x4:
            cols = 2u;
            break;
        case GL_FLOAT_MAT3:
        case GL_FLOAT_MAT3x2:
        case GL_FLOAT_MAT3x4:
        case GL_DOUBLE_MAT3:
        case GL_DOUBLE_MAT3x2:
        case GL_DOUBLE_MAT3x4:
            cols = 3u;
            break;
        case GL_FLOAT_MAT4:
        case GL_FLOAT_MAT4x2:
        case GL_FLOAT_MAT4x3:
        case GL_DOUBLE_MAT4:
        case GL_DOUBLE_MAT4x2:
        case GL_DOUBLE_MAT4x3:
            cols = 4u;
            break;
        default:
            cols = 1u;
            break;
    }
    uint32_t elems = (array_size > 0) ? (uint32_t)array_size : 1u;
    return cols * elems;
}

/* Number of 16-byte locations a resource occupies: one per array element,
 * one per matrix column.  Per-vertex tessellation / geometry resources report
 * the dimension *inside* the invocation array through gl_element_array_size
 * (gl_array_size holds the invocation size, which codegen strips before
 * assigning slots); everything else falls back to gl_array_size. */
static inline uint32_t mglAIRResourceLocationSpan(
    const MGLShaderResource *resource)
{
    GLint elems = 1;
    if (!resource) {
        return 1u;
    }
    elems = (resource->gl_element_array_size > 0)
                ? resource->gl_element_array_size
                : resource->gl_array_size;
    return mglAIRVaryingLocationSpan(resource->gl_type,
                                     elems > 0 ? elems : 1);
}

static inline uint32_t mglAIRPerVertexStrideForResources(
    const MGLShaderResourceList *resources)
{
    uint32_t stride = MGL_AIR_PER_VERTEX_STRIDE;
    if (!resources || !resources->list) return stride;
    for (uint32_t i = 0; i < resources->count; i++) {
        const MGLShaderResource *resource = &resources->list[i];
        if (resource->is_per_patch || resource->location >= 0x0fffffffu)
            continue;
        uint32_t span = mglAIRResourceLocationSpan(resource);
        uint32_t end = MGL_AIR_PER_VERTEX_STRIDE +
                       (resource->location + span) * 16u;
        if (end > stride) stride = end;
    }
    return stride;
}

/* Parse and semantically validate one stage, then return execution metadata
 * without requiring backend code generation to be available for that stage. */
int mglAirReflectGLSLStageInfo(const char *src, int stage,
                               MGLAIRStageInfo *stage_info,
                               char *err_buf, size_t err_cap);

/* Compile a GLSL source string for one stage into a .metallib byte blob.
 *
 * On success returns 0 and sets *metallib_out to malloc'd bytes
 * (caller frees) and *size_out to its length.
 * On failure returns -1 and writes a NUL-terminated message into err_buf
 * (err_cap bytes) if err_buf is non-NULL.
 */
int mglShaderCompileGLSL(const char *src, int stage,
                         unsigned char **metallib_out, size_t *size_out,
                         char *err_buf, size_t err_cap);

/* XFB capture variant of a vertex shader: the full output record
 * (position + varyings) is written to a device buffer at Metal buffer
 * index 29 with rasterization disabled.  Returns 0 on success. */
/* XFB / rasterization-disabled vertex capture.  Writes the VS output
 * record to Metal buffer index 29.  attrib_names is an optional
 * MAX_ATTRIBS-sized glBindAttribLocation map (same contract as
 * mglAirCompileGLSLWithReflect); pass NULL for declaration-order locations. */
int mglShaderCompileGLSLCapture(const char *src,
                                const char *const *attrib_names,
                                unsigned char **metallib_out,
                                size_t *size_out, char *err_buf,
                                size_t err_cap);

/* Tessellation pre-pass variant of a vertex shader.  It runs as a
 * rasterization-disabled vertex function and writes MGLAIRPerVertexRecord at
 * Metal buffer index 29. */
int mglShaderCompileGLSLTessCapture(const char *src,
                                    const char *const *attrib_names,
                                    unsigned char **metallib_out,
                                    size_t *size_out, char *err_buf,
                                    size_t err_cap);

/* Vertex pre-pass variant for exact primitive-level gl_CullDistance
 * evaluation. The capture record contains the normal vertex outputs followed
 * by float[8] cull distances and is written to buffer index 29. */
int mglShaderCompileGLSLCullDistanceCapture(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    char *err_buf, size_t err_cap);

/* Compile one stage through the self-hosted frontend + AIR backend and
 * export its resource tables: metallib bytes + MGLShaderResourceList.
 * attrib_names is an optional MAX_ATTRIBS-sized array of glBindAttribLocation
 * names (index = desired location); pass NULL for no explicit bindings.
 * Returns 0 on success; lists may be NULL to skip reflection. */
int mglAirCompileGLSLWithReflect(const char *src, int stage,
                                 const char *const *attrib_names,
                                 unsigned char **metallib_out,
                                 size_t *size_out,
                                 MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES],
                                 char *err_buf, size_t err_cap);

int mglAirCompileGLSLWithReflectInfo(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    char *err_buf, size_t err_cap);

/* mglAirCompileGLSLWithReflectInfoEx flags */
enum {
    MGL_AIR_COMPILE_HAS_GEOMETRY_SHADER = 1u << 0,
    /* Force TES to the isolines/point-mode compute expansion even for
     * triangles/quads.  Used when the linked program captures TES outputs
     * via transform feedback (native post-tessellation cannot feed XFB). */
    MGL_AIR_COMPILE_FORCE_TES_COMPUTE = 1u << 1,
    /* Vertex capture variants (rasterization disabled, buffer index 29). */
    MGL_AIR_COMPILE_VS_CAPTURE = 1u << 2,
    MGL_AIR_COMPILE_TESS_CAPTURE = 1u << 3,
    MGL_AIR_COMPILE_CULL_CAPTURE = 1u << 4,
    /* Compile an isolines/point-mode TES as an ordinary vertex function that
     * rasterizes the expanded point/line stream directly (no compute kernel,
     * no passthrough record buffer).  Only meaningful for the TES stage; it
     * must NOT be OR-ed in for XFB / GS-after-TES / uses_tess_level programs
     * (those keep the compute expansion). */
    MGL_AIR_COMPILE_TES_VERTEX = 1u << 5,
    /* Concatenated same-stage shader objects at link. */
    MGL_AIR_COMPILE_STAGE_LINK_MERGE = 1u << 6,
    /* glClipControl(…, GL_ZERO_TO_ONE): leave clip z in [0,w]; skip the
     * default Metal remap z' = 0.5*z + 0.5*w used for NEGATIVE_ONE_TO_ONE. */
    MGL_AIR_COMPILE_CLIP_DEPTH_ZERO_TO_ONE = 1u << 7,
    /* Fragment stage: take interpolated gl_ClipDistance varyings and
     * discard fragments with any distance < 0.  Used when the linked VS
     * writes clip distances — Metal [[clip_distance]] drops whole lines
     * instead of clipping them to the plane (GL 4.6 §13.5). */
    MGL_AIR_COMPILE_FS_CLIP_INTERP = 1u << 8,
    /* Separable VS→FS uses location-tagged user varyings, but no expansion
     * stage supplies the gl_PrimitiveID float carrier.  Keep that interface
     * mode while sourcing the builtin from Metal [[primitive_id]]. */
    MGL_AIR_COMPILE_DIRECT_PRIMITIVE_ID = 1u << 9,
    /* Include ARB_texture_filter_minmax software reduction in this metallib.
     * Ordinary programs omit it; bind the reduction variant only when a
     * MIN/MAX sampler is active. */
    MGL_AIR_COMPILE_SOFTWARE_SAMPLER_REDUCTION = 1u << 10,
    /* Fragment variant that applies one KHR_blend_equation_advanced equation
     * against the framebuffer value of color 0.  The equation index
     * (mglAdvancedBlendEquationIndex) sits in the bits at
     * MGL_AIR_COMPILE_ADVANCED_BLEND_SHIFT. */
    MGL_AIR_COMPILE_ADVANCED_BLEND = 1u << 11,
    MGL_AIR_COMPILE_ADVANCED_BLEND_SHIFT = 12,
    MGL_AIR_COMPILE_ADVANCED_BLEND_MASK = 0xfu << 12,
    /* Emit packed TEXTURE_LOD_BIAS table at slot 14 and use scaled dFdx/dFdy
     * for implicit LOD bias. Disabled on MGL_VARIANT_MAIN so ordinary shaders
     * emit 1-instruction hardware air.sample_texture_2d. */
    MGL_AIR_COMPILE_LOD_BIAS = 1u << 16,
    /* Fragment variant for color-only FBOs: evaluate gl_FragDepth expressions
     * (preserving side effects) but omit the air.depth return output. */
    MGL_AIR_COMPILE_NO_FRAG_DEPTH = 1u << 17,
    /* Fragment variant for emulated MSAA targets with GL_SAMPLE_ALPHA_TO_COVERAGE. */
    MGL_AIR_COMPILE_ALPHA_TO_COVERAGE = 1u << 18,
    /* Vertex variant for GL_POINTS / polygon_mode=GL_POINT: emit [[point_size]]
     * and mgl_point_size_params buffer at slot 15. */
    MGL_AIR_COMPILE_POINT_SIZE = 1u << 19,
    /* Fragment variant for 8-bit UNORM/SNORM/sRGB render targets: emit half4
     * color outputs instead of float4 (gated by MGL_ALLOW_FP16). */
    MGL_AIR_COMPILE_FP16_COLOR_OUT = 1u << 20,
};

enum { MGL_ADVANCED_BLEND_EQUATION_COUNT = 15 };

/* KHR_blend_equation_advanced equations in table X.1/X.2 order; the index is
 * the blend_support_* qualifier bit (MGL_AST_BLEND_SUPPORT_*) and the
 * per-equation fragment variant.  Returns -1 for any other blend equation. */
static inline int mglAdvancedBlendEquationIndex(uint32_t mode)
{
    switch (mode) {
    case 0x9294u: return 0;   /* MULTIPLY_KHR */
    case 0x9295u: return 1;   /* SCREEN_KHR */
    case 0x9296u: return 2;   /* OVERLAY_KHR */
    case 0x9297u: return 3;   /* DARKEN_KHR */
    case 0x9298u: return 4;   /* LIGHTEN_KHR */
    case 0x9299u: return 5;   /* COLORDODGE_KHR */
    case 0x929Au: return 6;   /* COLORBURN_KHR */
    case 0x929Bu: return 7;   /* HARDLIGHT_KHR */
    case 0x929Cu: return 8;   /* SOFTLIGHT_KHR */
    case 0x929Eu: return 9;   /* DIFFERENCE_KHR */
    case 0x92A0u: return 10;  /* EXCLUSION_KHR */
    case 0x92ADu: return 11;  /* HSL_HUE_KHR */
    case 0x92AEu: return 12;  /* HSL_SATURATION_KHR */
    case 0x92AFu: return 13;  /* HSL_COLOR_KHR */
    case 0x92B0u: return 14;  /* HSL_LUMINOSITY_KHR */
    default: return -1;
    }
}

static inline uint32_t mglAdvancedBlendCompileFlags(int equation_index)
{
    return MGL_AIR_COMPILE_ADVANCED_BLEND |
           ((uint32_t)equation_index << MGL_AIR_COMPILE_ADVANCED_BLEND_SHIFT);
}

/* GL 4.6 §17.3.9 logical operation.  A fragment variant applies the
 * operation to every color output against that render target's framebuffer
 * value; the render target's class says how the stored bits relate to the
 * shader value.  A passthrough target (floating point, sRGB with
 * FRAMEBUFFER_SRGB on, or no attachment) keeps the fragment color. */
enum {
    MGL_LOGIC_OP_RT_PASSTHROUGH = 0,
    MGL_LOGIC_OP_RT_UNORM8,
    MGL_LOGIC_OP_RT_UNORM16,
    MGL_LOGIC_OP_RT_UNORM10_10_10_2,
    MGL_LOGIC_OP_RT_UNORM5_6_5,
    MGL_LOGIC_OP_RT_UNORM5_5_5_1,
    MGL_LOGIC_OP_RT_UNORM4_4_4_4,
    MGL_LOGIC_OP_RT_UINT8,
    MGL_LOGIC_OP_RT_UINT16,
    MGL_LOGIC_OP_RT_UINT32,
    MGL_LOGIC_OP_RT_SINT8,
    MGL_LOGIC_OP_RT_SINT16,
    MGL_LOGIC_OP_RT_SINT32,
};

enum { MGL_LOGIC_OP_MAX_TARGETS = 8 };

typedef struct MGLLogicOpVariant {
    /* GL logic op minus GL_CLEAR (0..15). */
    uint32_t op;
    /* MGL_LOGIC_OP_RT_* per fragment output location. */
    uint8_t target_class[MGL_LOGIC_OP_MAX_TARGETS];
} MGLLogicOpVariant;

/* Same as above plus stage-composition flags (bit0: location-tagged producer
 * interface; bit9: direct FS takes gl_PrimitiveID from the rasterizer).
 * iface_location_peers: optional producer-stage outputs (typically GS
 * [_STAGE_OUTPUT_RES]); when has_gs, FS auto-assigned input locations are
 * remapped by name to these so mgl_loc_N tags match the passthrough VS. */
struct MGLTranslationUnit;

typedef struct MGLFragDataBinding {
    const char *name;
    uint32_t color_number;
    uint32_t index;
} MGLFragDataBinding;

int mglAirCompileGLSLWithReflectInfoBindings(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    uint32_t flags, const MGLShaderResourceList *iface_location_peers,
    const MGLFragDataBinding *frag_data_bindings, uint32_t frag_data_binding_count,
    char *err_buf, size_t err_cap, struct MGLTranslationUnit **tu_out,
    uint32_t sparse_residency_buffer_index);

int mglAirCompileGLSLWithReflectInfoEx(
    const char *src, int stage, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], MGLAIRStageInfo *stage_info,
    uint32_t flags, const MGLShaderResourceList *iface_location_peers,
    char *err_buf, size_t err_cap, struct MGLTranslationUnit **tu_out,
    uint32_t sparse_residency_buffer_index);

/* Fragment variant of mglAirCompileGLSLWithReflectInfoEx that applies a
 * logical operation (no reflection outputs). */
int mglAirCompileGLSLLogicOpVariantBindings(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out, uint32_t flags,
    const MGLShaderResourceList *iface_location_peers,
    const MGLFragDataBinding *frag_data_bindings, uint32_t frag_data_binding_count,
    const MGLLogicOpVariant *variant, char *err_buf, size_t err_cap,
    uint32_t sparse_residency_buffer_index);

int mglAirCompileGLSLLogicOpVariant(
    const char *src, const char *const *attrib_names,
    unsigned char **metallib_out, size_t *size_out, uint32_t flags,
    const MGLShaderResourceList *iface_location_peers,
    const MGLLogicOpVariant *variant, char *err_buf, size_t err_cap,
    uint32_t sparse_residency_buffer_index);

/* Free bytes returned by mglShaderCompileGLSL. */
void mglShaderFree(void *bytes);

/* LLVM IR text of a metallib produced by this backend (null when the bitcode
 * cannot be read back).  Free with mglShaderFree. */
char *mglAirMetallibToIRText(const unsigned char *bytes, size_t size);

/* Compare the vertex/fragment shader interfaces: uniforms always, and the
 * VS outputs against the FS inputs when `adjacent` (no geometry or
 * tessellation stage in between).  On success returns 0; on mismatch or a
 * parse/sema failure returns -1 and writes a NUL-terminated message into
 * err_buf (err_cap bytes) if non-NULL. */
int mglShaderInterfaceCheck(const char *vs_src, const char *fs_src,
                            int adjacent, char *err_buf, size_t err_cap);

/* Compare TCS outputs with TES inputs (including patch varyings). */
int mglShaderTessInterfaceCheck(const char *tcs_src, const char *tes_src,
                                char *err_buf, size_t err_cap);

/* Same checks on already-parsed translation units (Shader::frontend_tu). */
int mglShaderInterfaceCheckTU(const struct MGLTranslationUnit *vs_tu,
                              const struct MGLTranslationUnit *fs_tu,
                              int adjacent, char *err_buf, size_t err_cap);
int mglShaderTessInterfaceCheckTU(const struct MGLTranslationUnit *tcs_tu,
                                  const struct MGLTranslationUnit *tes_tu,
                                  char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* MGL_SHADER_ABI_H */
