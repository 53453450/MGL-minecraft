/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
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
 * mgl_types_program.h
 * MGL
 *
 * Shader / program domain type definitions split from glm_context.h.
 */

#ifndef mgl_types_program_h
#define mgl_types_program_h

#include <stddef.h>

#include "mgl_types_buffer.h"
#include "mgl_types_texture.h"
#include "mgl_subroutine_table.h"
#include "mgl_gs_xfb_layout.h"

typedef struct GLMContextRec_t *GLMContext;

struct MGLProgramBackend;

enum {
    _VERTEX_SHADER = 0,
    _TESS_CONTROL_SHADER,
    _TESS_EVALUATION_SHADER,
    _GEOMETRY_SHADER,
    _FRAGMENT_SHADER,
    _COMPUTE_SHADER,
    _MAX_SHADER_TYPES
};

/* Stable resource-type indices into the program reflection tables. */
enum {
    _UNKNOWN_RES = 0,
    _UNIFORM_BUFFER_RES,
    _UNIFORM_CONSTANT_RES,
    _STORAGE_BUFFER_RES,
    _STAGE_INPUT_RES,
    _STAGE_OUTPUT_RES,
    _SUBPASS_INPUT_RES,
    _STORAGE_IMAGE_RES,
    _SAMPLED_IMAGE_RES,
    _ATOMIC_COUNTER_RES,
    _PUSH_CONSTANT_RES,
    _SEPARATE_IMAGE_RES,
    _SEPARATE_SAMPLERS_RES,
    _ACCEL_STRUCT_RES,
    _RAY_QUERY,
    MGL_MAX_SHADER_RESOURCES
};
/* Compatibility alias for the historical SPIR-V-era enumerator name. */
#define _MAX_SPIRV_RES MGL_MAX_SHADER_RESOURCES

/* Texture dimensionality stored in MGLShaderResource::image_dim.  The
 * numeric values intentionally match the historical SPIR-V Dim encoding so
 * existing serialized/reflected resource data remains compatible without
 * importing SPIR-V headers. */
typedef enum MGLImageDimension {
    MGL_IMAGE_DIM_NONE = 0,
    MGL_IMAGE_DIM_1D = 0,
    MGL_IMAGE_DIM_2D = 1,
    MGL_IMAGE_DIM_3D = 2,
    MGL_IMAGE_DIM_CUBE = 3,
    MGL_IMAGE_DIM_RECT = 4,
    MGL_IMAGE_DIM_BUFFER = 5,
    MGL_IMAGE_DIM_SUBPASS_DATA = 6
} MGLImageDimension;

typedef enum MGLShaderTextureDataKind {
    MGL_SHADER_TEXTURE_DATA_UNKNOWN = 0,
    MGL_SHADER_TEXTURE_DATA_FLOAT = 1,
    MGL_SHADER_TEXTURE_DATA_SINT = 2,
    MGL_SHADER_TEXTURE_DATA_UINT = 3,
    MGL_SHADER_TEXTURE_DATA_DEPTH = 4
} MGLShaderTextureDataKind;

#define SHADER_MASK_BIT(_TYPE_)    (0x1 << _TYPE_)
#define VERTEX_SHADER_MASK_BIT  SHADER_MASK_BIT(_VERTEX_SHADER)
#define FRAGMENT_SHADER_MASK_BIT  SHADER_MASK_BIT(_FRAGMENT_SHADER)
#define GEOMETRY_SHADER_MASK_BIT  SHADER_MASK_BIT(_GEOMETRY_SHADER)
#define TESS_CONTROL_SHADER_MASK_BIT  SHADER_MASK_BIT(_TESS_CONTROL_SHADER)
#define TESS_EVALUATION_SHADER_MASK_BIT  SHADER_MASK_BIT(_TESS_EVALUATION_SHADER)
#define COMPUTE_SHADER_MASK_BIT  SHADER_MASK_BIT(_COMPUTE_SHADER)

/* How a program's geometry shader is executed (or whether it can be at
 * all).  Decided at link time; the value also drives the GL_MAX_GEOMETRY_*
 * capability reporting and the glGetProgramiv geometry reflection. */
typedef enum MGLGSRoute {
    MGL_GS_ROUTE_NONE = 0,          /* no GS attached */
    MGL_GS_ROUTE_MESH,              /* Mesh-shader path (single path). */
    MGL_GS_ROUTE_UNSUPPORTED        /* GS attached, no execution path yet */
} MGLGSRoute;

/* A18: ProgramLinkState — link-committed executable vs draft attachment. */
typedef enum MGLProgramLinkState {
    MGL_PROGRAM_LINK_NONE = 0,      /* never successfully linked */
    MGL_PROGRAM_LINK_OK,            /* executable published */
    MGL_PROGRAM_LINK_FAILED         /* last link failed; prior OK may remain */
} MGLProgramLinkState;

/* Incomplete; full definition in mgl_compile_artifact.h. */
struct MGLCompileArtifact;

typedef struct Shader_t {
    GLuint dirty_bits;
    GLuint name;
    GLuint type;
    GLuint glm_type;
    const char *shader_type_name;
    size_t src_len;
    const char *src;
    GLboolean compile_success;
    const char *entry_point;
    char *log;
    int refcount;
    GLboolean delete_status;
    /* R2 FrontendArtifact fields (owned diagnostics). */
    int frontend_stage;
    char *frontend_diagnostics;
    uint32_t frontend_parse_generation;
    GLboolean frontend_valid;
    /* Owned stage CompileArtifact from glCompileShader; link may adopt it
     * when no variant air_flags / iface_peers / attrib remap are required. */
    struct MGLCompileArtifact *cached_artifact;
    /* TU from the compile FrontendSession; SeedUniformInitializers reuses it. */
    struct MGLTranslationUnit *frontend_tu;
    /* ARB_gl_spirv / GL 4.6 SPIR-V binary state. */
    GLboolean spir_v_binary;
    GLboolean spir_v_specialized;
    GLboolean spir_v_nameless; /* module had no OpName/OpMemberName */
    uint32_t *spirv_words;
    size_t spirv_word_count;
    char *debug_label;  /* ObjectLabel, GL 4.6 §20.7; NULL = empty */
} Shader;

/* Per-stage module identity.  What the AIR backend built for the stage (the
 * metallib bytes and the Metal objects made from them) is in
 * Program::backend; see mgl_backend_objects.h. */
typedef struct MGLShaderModule_t {
    GLuint stage;
    char *entry_point;
} MGLShaderModule;
/* Compatibility aliases for the historical SPIR-V-era names. */
typedef MGLShaderModule Spirv;

typedef struct SpirvUBOMember_t {
    const char *name;        /* e.g. "var" inside Block { bool var; }            */
    char       *query_name;  /* Program-interface name, possibly block scoped.   */
    GLuint      gl_type;     /* GL_BOOL, GL_FLOAT_VEC4, etc.                    */
    GLuint      offset;      /* byte offset within the UBO (GL_UNIFORM_OFFSET)  */
    GLint       array_stride;  /* GL_UNIFORM_ARRAY_STRIDE, -1 if not an array   */
    GLint       matrix_stride; /* GL_UNIFORM_MATRIX_STRIDE, -1 if not a matrix  */
    GLboolean   is_row_major;  /* GL_UNIFORM_IS_ROW_MAJOR                       */
    GLint       size;        /* GL_UNIFORM_SIZE (array element count, 1 for scalar, 0 for runtime array) */
    GLint       location_offset; /* Plain struct leaf location relative to parent */
    GLint       explicit_location; /* layout(location), -1 if implicit */
    GLint       top_level_array_size;  /* GL_TOP_LEVEL_ARRAY_SIZE for buffer variables */
    GLint       top_level_array_stride; /* GL_TOP_LEVEL_ARRAY_STRIDE for buffer variables */
} SpirvUBOMember;

typedef struct MGLShaderResource_t {
    GLuint  _id;
    GLuint  base_type_id;
    GLuint  type_id;
    const char *name;
    /* Metal allocates texture and sampler indices in independent namespaces. */
    GLuint  combined_sampler_binding;
    GLboolean resource_active;
    GLboolean has_combined_sampler;
    GLuint  set;
    /* GL client binding point. For UBOs, glUniformBlockBinding updates this. */
    GLuint  gl_binding;
    GLboolean binding_explicit; /* gl_binding came from layout(binding) */
    GLuint  ubo_array_size;
    GLboolean ubo_is_array;
    GLuint  ubo_array_element;
    GLuint *ubo_array_bindings;
    GLboolean ubo_has_instance_name;
    char   *ubo_instance_name;
    /* Metal argument slot parsed from generated MSL after resource repair. */
    GLuint  binding;
    GLuint  location;
    GLuint  location_index; /* dual-source blending index (SpvDecorationIndex) */
    GLuint  gl_type;
    GLint   gl_array_size;
    GLboolean is_array; /* true if the underlying shader type is an array */
    GLuint  num_array_dims; /* number of array dimensions (0 if not array) */
    /* Size of the array *inside* the invocation dimension of a per-vertex
     * tessellation / geometry resource (0 when the resource has no such
     * dimension or it is not an array).
     *
     * gl_array_size keeps the outer (invocation) dimension, because link
     * validation and the GL queries need it (a GS input array must match the
     * input vertex count, a sized TES input array must match the patch size).
     * Location accounting needs the inner shape instead: codegen strips the
     * invocation dimension before assigning record slots
     * (mgl_air_varsym.cpp), so `in vec4 v[][2]` occupies two 16-byte slots
     * per control point and `in mat4 m[]` four.  Host-side stride and
     * descriptor builders must count the same slots, otherwise the record
     * they size or fetch disagrees with what the shader writes. */
    GLint   gl_element_array_size;
    GLint   uniform_location;
    GLint   sampler_unit;
    GLboolean sampler_unit_explicit;
    size_t  required_size;
    GLuint  image_dim;
    GLuint  image_arrayed;
    GLuint  image_multisampled;
    GLuint  texture_data_kind;
    /* True for tessellation patch variables (SpvDecorationPatch). */
    GLboolean is_per_patch;
    /* GS output stream index (GL 4.6 §11.1.3.4); 0 for non-GS stages or
     * stream 0 outputs.  Streams > 0 are transform-feedback only and must
     * be excluded from the rasterizing passthrough vertex function. */
    GLint   stream;
    /* True for interface-block member varyings: their array dimension is
     * an ordinary member array, not the per-input-vertex instance array
     * dimension, so geometry-interface validation must not compare it
     * against the input-vertex count. */
    GLboolean block_member;
    /* UBO member uniforms (only valid for _UNIFORM_BUFFER_RES). */
    SpirvUBOMember       *ubo_members;
    GLuint                ubo_member_count;
    /* When this resource is used as a placeholder during active-uniform
     * enumeration of UBO members, this points to the specific member. */
    const SpirvUBOMember *ubo_member;
} MGLShaderResource;
/* Compatibility alias for the historical SPIR-V-era name. */
typedef MGLShaderResource SpirvResource;

typedef struct MGLShaderResourceList_t {
    GLuint  count;
    MGLShaderResource   *list;
} MGLShaderResourceList;
/* Compatibility alias for the historical SPIR-V-era name. */
typedef MGLShaderResourceList SpirvResourceList;

/* Entry in the cached active-uniform list.  Pointers are into the Program's
 * own shader_resources_list and are valid for the program's link lifetime.
 * Defined here (before Program) because Program holds a pointer to it. */
typedef struct MGLActiveUniformEntry_t {
    MGLShaderResource *res;
    int stage;
    int res_type;
    const SpirvUBOMember *ubo_member;  /* NULL for non-member uniforms */
} MGLActiveUniformEntry;

/* Row of the lazily built plain-uniform location table (glUniform* uploads).
 * gl_type==0 marks an unoccupied location; base is the array/element base
 * location and size its element count (1 for non-arrays). */
typedef struct MGLPlainUniformTypeInfo_t {
    uint32_t gl_type;
    int32_t base;
    int32_t size;
} MGLPlainUniformTypeInfo;

#define MAX_ATTACHED_SHADERS_PER_STAGE 8
/* Forward declaration: full type defined in mgl_buffer_plan.h.  The plan
 * caches static reflection-derived buffer binding data (metal slots, client
 * bindings, struct packing metadata) so per-draw paths can skip repeated name
 * lookups and program resolution.  Built at link end, invalidated on relink
 * and binding mutations, freed at program deletion. */
typedef struct MGLBufferBindingPlan MGLBufferBindingPlan;

#define MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS 4u

/* GL 4.6 §11.1.1 bounds a transform-feedback configuration only through the
 * component budgets: GL_MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS is
 * reported as 128, so one configuration may legitimately name 32 vec4
 * varyings (KHR-GL46.tessellation_shader.tessellation_shader_tessellation.
 * max_in_out_attributes names exactly that many).  These tables therefore
 * need their own bound and must not share MAX_ATTRIBS, which is the *vertex
 * attribute* budget (30) reported as GL_MAX_VERTEX_ATTRIBS and tied to
 * Metal's vertex descriptor layout.  64 leaves headroom for scalar varyings
 * packed into the same 128 components. */
#define MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS MGL_GS_XFB_MAX_FIELDS

/* Link-time transform-feedback scatter plan.  The plan is populated even for
 * the currently unsupported GS SEPARATE_ATTRIBS execution route so that link
 * validation and the eventual capture backend share one authoritative layout. */
typedef struct MGLTransformFeedbackVaryingPlan_t {
    GLuint buffer_index;
    GLuint component_offset;
    GLuint component_count;
    GLint stream;
    GLboolean builtin;
} MGLTransformFeedbackVaryingPlan;

typedef struct Program_t {
    GLuint dirty_bits;
    GLuint name;
    int refcount;
    GLboolean delete_status;
    Shader *shader_slots[_MAX_SHADER_TYPES];
    Shader *attached_shader_slots[_MAX_SHADER_TYPES][MAX_ATTACHED_SHADERS_PER_STAGE];
    GLuint attached_shader_counts[_MAX_SHADER_TYPES];
    GLbitfield attached_shader_mask;
    GLboolean link_success;
    /* GL 4.6 §7.5: result of the last glValidateProgram on this program.
     * Cleared at link start; a program that has never been validated reports
     * GL_FALSE even when it linked. */
    GLboolean validated;
    /* Linked from SPIR-V modules without OpName: ACTIVE_*_MAX_LENGTH is 1. */
    GLboolean spirv_nameless;
    MGLProgramLinkState link_state;
    /* Per-stage MGL_AIR_BUILTIN_* usage mask (exact, from the IR/TU) — the
     * replacement for scanning shader->src for "gl_X" builtins. */
    GLuint air_builtin_mask[_MAX_SHADER_TYPES];
    MGLShaderModule modules[_MAX_SHADER_TYPES];
    MGLShaderResourceList shader_resources_list[_MAX_SHADER_TYPES][MGL_MAX_SHADER_RESOURCES];
    /* GLSL 4.0 subroutine mirror per stage, filled at link from the frontend's
     * translation unit (see mgl_shader_abi.h MGLAIRSubroutineTable). */
    MGLAIRSubroutineTable subroutine_tables[_MAX_SHADER_TYPES];
    struct {
        unsigned x, y, z;
    } local_workgroup_size;
    GLuint shared_memory_bytes;
    GLuint tess_control_output_vertices;  /* from TCS layout(vertices=N) out; */
    /* Geometry shader execution route, decided at link time. */
    MGLGSRoute gs_route;
    /* Set when the mesh shader executes this program's EmitVertex body.
     * Link leaves it 0; AIR bind sets it. */
    unsigned char mesh_gs_body;
    /* Mesh body reads gl_in / attributes. One threadgroup per input point. */
    unsigned char mesh_gs_dynamic;
    /* Tightly packed interleaved XFB stride. 0 keeps capture on Compute GS. */
    GLuint mesh_gs_xfb_stride;
    /* Output primitives one input primitive emits. */
    GLuint mesh_gs_out_prims;
    /* Cull can drop a primitive from the capture. Written is counted on the GPU. */
    unsigned char mesh_gs_xfb_cull;
    /* One plain uniform copied into the mesh params. comps 0 means none. */
    char mesh_gs_plain_name[64];
    unsigned char mesh_gs_plain_comps;
    /* Separate-attribs capture: buffer 1 stride. 0 keeps one interleaved buffer. */
    unsigned char mesh_gs_xfb_separate;
    GLuint mesh_gs_xfb_stride1;
    /* Primitives one input emits on stream 1. 0 means that stream is unused. */
    GLuint mesh_gs_stream1_prims;
    /* 1 when the mesh body increments the binding-0 atomic counter. */
    unsigned char mesh_gs_atomic;
    /* std430 block. 1 load, 2 store, 3 both. binding is 0 or 1. */
    unsigned char mesh_gs_ssbo;
    unsigned char mesh_gs_ssbo_binding;
    /* 1 when the mesh body loads one vec4 uniform block. */
    unsigned char mesh_gs_ubo;
    unsigned char mesh_gs_ubo_binding;
    /* 1 when the mesh body writes image binding 1. */
    unsigned char mesh_gs_image;
    /* 1 when the mesh body samples sampler binding 0. */
    unsigned char mesh_gs_tex;
    /* 1 when the mesh body sums a plain ivec4 array into one uint. */
    unsigned char mesh_gs_usum;
    /* 1 when a level-1 triangle patch is drawn as one mesh triangle. */
    unsigned char mesh_gs_tess;
    /* Control points per patch. 0 means 3. 4 is the quad point mesh. */
    unsigned char mesh_gs_patch_verts;
    /* 1 when mesh tess requires default outer {2,2,2} and inner 2. */
    unsigned char mesh_gs_level_gate;
    GLenum geometry_input_type;
    GLenum geometry_output_type;
    GLuint geometry_vertices_out;
    GLboolean geometry_max_vertices_specified;
    GLuint geometry_invocations;
    /* GS multi-stream XFB layout (GL 4.6 §11.1.3.4): stream s captures to
     * transform-feedback buffer s with a compact position+varyings record
     * of geometry_stream_xfb_stride[s] bytes (stream 0 keeps the full
     * stage-out record at runtime). */
    GLuint geometry_stream_count;           /* streams used: 1..4 */
    GLuint geometry_stream_varying_count[4];
    GLuint geometry_stream_xfb_stride[4];
    /* TES execution mode reflection: layout(...) in; */
    GLenum tess_gen_mode;        /* GL_TRIANGLES / GL_QUADS / GL_ISOLINES */
    GLenum tess_gen_spacing;     /* GL_EQUAL / GL_FRACTIONAL_EVEN / GL_FRACTIONAL_ODD */
    GLenum tess_gen_vertex_order;/* GL_CW / GL_CCW */
    GLboolean tess_gen_point_mode;/* GL_TRUE / GL_FALSE */
    /* TES compiled as AIR compute expansion (isolines, point_mode, or
     * forced for XFB).  Draw/bind paths must use the compute ABI. */
    GLboolean tess_eval_compute;
    /* TES compiled as a Metal render vertex function that rasterizes the
     * expanded isolines / point_mode stream directly (no compute kernel, no
     * passthrough record buffer).  Mutually exclusive with
     * tess_eval_compute; the draw path binds slot 26/27/28/30 in the render
     * encoder and draws with a per-patch drawPrimitives. */
    GLboolean tess_eval_render_vertex;
    /* 1 if the TES compilation unit declared an input primitive mode. */
    GLboolean tess_gen_mode_specified;
    GLint sampler_units[TEXTURE_UNITS];
    GLint sampler_units_by_stage[_MAX_SHADER_TYPES][TEXTURE_UNITS];
    GLboolean sampler_units_explicit[TEXTURE_UNITS];
    GLboolean sampler_units_explicit_by_stage[_MAX_SHADER_TYPES][TEXTURE_UNITS];
    /* Cached bitmap of texture units the program actually samples.
     * Lazily built by mglProgramSamplesTextureUnit on first query and
     * invalidated whenever sampler_units* are modified (glUniform1i,
     * relink).  Eliminates the O(stages * resources) scan per texture
     * unit in the 3 hazard-scan call sites. */
    uint32_t sampled_texture_unit_mask[4];  /* 128 bits */
    uint8_t  sampled_texture_unit_mask_valid;
    /* Precomputed table of which Metal sampler slots are shared across
     * multiple sampler-like resources (across all stages and the 5 sampler
     * resource types).  Built at link time so mglMetalSamplerSlotSharedAcross-
     * Resources can answer in O(1) instead of a full stage×resource scan.
     * sampler_binding_shared_valid gates readers; 0 = not yet built (fall
     * back to full scan).  Invalidated at link start, populated at link end. */
    uint8_t  sampler_binding_shared[TEXTURE_UNITS];
    uint8_t  sampler_binding_shared_valid;
    /* Bitmap of uniform locations that are sampler-like resources.
     * Built at link time so mglSetSamplerUniformUnit can O(1) reject
     * non-sampler locations (the common case for glUniform1i uploading
     * plain ints like FogShape).  Covers locations 0–127; locations
     * outside this range fall back to the full scan. */
    uint64_t sampler_location_bitmap[2];  /* 128 bits */
    uint8_t  sampler_location_bitmap_valid;
    GLboolean uses_vertex_id;
    GLboolean uses_primitive_id;
    GLboolean usesFragCoordParams;
    GLboolean uses_sample_params;
    uint32_t vertexAttribUsageMask;
    GLboolean uses_point_size_params;
    /* VS reads gl_DrawID / gl_BaseVertex from kMGLShaderDrawParamsBufferIndex. */
    GLboolean uses_shader_draw_params;
    /* VS specifically reads gl_BaseVertex (needs CPU expand for indexed indirect). */
    GLboolean uses_base_vertex;
    GLboolean uses_cull_distance;
    uint32_t cull_distance_count;
    uint32_t clip_distance_count;
    /* TES-stage cull distance usage (the TES-written gl_CullDistance drives
     * post-tess culling of isolines/point-mode expansions; the VS-side
     * fields above drive the pre-tess capture path). */
    GLboolean tess_uses_cull_distance;
    uint32_t tess_cull_distance_count;
    GLboolean uses_lod_bias;
    /* Draw-time: bound samplers include MIN/MAX reduction — use the
     * software-reduction metallib variant for VS/FS. */
    GLboolean active_sampler_reduction;
    /* KHR_blend_equation_advanced: blend_support_* qualifiers of the linked
     * FS (MGL_AST_BLEND_SUPPORT_* bits), and the equation index whose
     * framebuffer-fetch FS variant the current draw binds (-1: none). */
    uint32_t fragment_blend_support;
    int32_t active_advanced_blend;
    /* IR-level reflection cache for mglBufferSlotConflictsForProgram.
     * Computed lazily on first call during link-time resource binding, then
     * reused for all subsequent slot checks.  Invalidated at link start. */
    GLboolean ir_cache_valid;
    GLboolean ir_uses_cull_distance;
    GLboolean ir_uses_frag_coord;
    MGLShaderResourceList *validated_resource_lists[_MAX_SHADER_TYPES][MGL_MAX_SHADER_RESOURCES];
    MGLShaderResource *validated_resource_list_storage[_MAX_SHADER_TYPES][MGL_MAX_SHADER_RESOURCES];
    GLuint validated_resource_list_counts[_MAX_SHADER_TYPES][MGL_MAX_SHADER_RESOURCES];
    /* Backend state: the built stages and the pipeline cache validity.
     * Opaque here; see mgl_backend_objects.h and mgl_program_backend.h. */
    struct MGLProgramBackend *backend;
    GLboolean program_separable;
    /* Latched at successful link (GL 4.6 table 23.32 / CTS PipelineApi). */
    GLboolean linked_program_separable;
    BufferBaseTarget plain_uniform_buffers[MAX_PLAIN_UNIFORM_LOCATIONS];
    /* Active-binding bitmap for plain_uniform_buffers: bit i is set iff
     * plain_uniform_buffers[i].buf != NULL. */
    uint64_t plain_uniform_active_mask[MGL_PLAIN_UNIFORM_ACTIVE_WORDS];
    /* Cached uniform locations for the legacy clip-plane derivation
     * uniforms (_mglClipPlane / _mglClipPlaneEnabled); -1 when the program
     * does not use gl_ClipVertex.  Looked up at link end, refreshed per
     * draw from the GL clip-plane state (glClipPlane/glEnable). */
    GLint legacy_clip_plane_loc;
    GLint legacy_clip_plane_enabled_loc;
    char *attrib_location_names[MAX_ATTRIBS];
    GLboolean attrib_location_name_owned[MAX_ATTRIBS];
    /* Pre-link fragment output bindings set via glBindFragDataLocation(Indexed).
     * Applied to fragment stage outputs after reflection. */
    char *frag_data_location_names[MAX_ATTRIBS];
    GLuint frag_data_color_numbers[MAX_ATTRIBS];
    GLuint frag_data_indices[MAX_ATTRIBS];
    GLuint frag_data_location_count;
    GLsizei transform_feedback_varying_count;
    GLenum transform_feedback_buffer_mode;
    char transform_feedback_varying_names[MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS][96];
    MGLTransformFeedbackVaryingPlan transform_feedback_layout[MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS];
    GLuint transform_feedback_layout_buffer_count;
    GLuint transform_feedback_layout_component_count;
    GLboolean transform_feedback_layout_valid;
    /* Built-in variables exposed as active PROGRAM_INPUT / PROGRAM_OUTPUT
     * resources (gl_VertexID, gl_InstanceID, gl_FragDepth, gl_SampleMask, etc.).
     * Stored per-stage so that separate (single-stage) programs can expose
     * their own stage's built-ins.  Kept separate from the main
     * STAGE_INPUT/STAGE_OUTPUT lists so the rendering code (vertex descriptor
     * setup, varyings linking) is unaffected. */
    MGLShaderResource builtin_program_inputs[_MAX_SHADER_TYPES][16];
    GLuint builtin_program_input_count[_MAX_SHADER_TYPES];
    MGLShaderResource builtin_program_outputs[_MAX_SHADER_TYPES][16];
    GLuint builtin_program_output_count[_MAX_SHADER_TYPES];
    /* Cached buffer binding plan (per-stage).  NULL until first build.
     * See mgl_buffer_plan.h for the lifecycle and cache contract. */
    MGLBufferBindingPlan *buffer_binding_plan;
    /* Cached deduplicated active-uniform list, built at link time.
     * Eliminates the O(N³) enumeration in mglProgramActiveUniformCount /
     * mglProgramActiveUniformAt / mglProgramActiveUniformIndexByName /
     * mglProgramActiveUniformMaxNameLength.  Invalidated at link start,
     * populated on successful link.  active_uniform_cache_valid gates
     * readers; GL_FALSE = fall back to original O(N³) path. */
    MGLActiveUniformEntry *active_uniform_cache;
    GLuint active_uniform_cache_count;
    GLint active_uniform_cache_max_name_length;
    GLboolean active_uniform_cache_valid;
    /* Location→type table for plain uniform uploads (mglUniformWithPayload
     * lookup).  Built lazily on first upload after link; freed together with
     * the active-uniform cache wherever uniform reflection is invalidated. */
    MGLPlainUniformTypeInfo *plain_uniform_type_table;
    /* Monotonic counter bumped whenever any default-block (plain) uniform value
     * in this program mutates. Used by inline plain-uniform snapshotting to
     * split batches cleanly when glUniform* updates values without flushing. */
    uint32_t plain_uniform_mutation_epoch;
    char *debug_label;
} Program;
/* Per-object dirty flags for Program and Shader records. */
#define MGL_PROGRAM_DIRTY_BIT 1u
#define MGL_SHADER_DIRTY_BIT  1u

/* Dirty-bit bookkeeping for the program record. */
static inline void mglProgramClearDirtyFlags(Program *program, uint32_t bits)
{
    if (program) program->dirty_bits &= ~bits;
}

static inline uint32_t mglProgramDirtyFlags(const Program *program)
{
    return program ? program->dirty_bits : 0u;
}


GLint mglProgramActiveUniformCount(Program *program);
GLint mglProgramActiveUniformMaxNameLength(Program *program);
MGLShaderResource *mglProgramActiveUniformAt(Program *program, GLuint index, int *stage_out, int *res_type_out);
#ifdef __cplusplus
extern "C" {
#endif
/* Resolve a glTransformFeedbackVaryings name against stage outputs.
 * Accepts bare member names and BlockType.member for named interface
 * blocks (GL 4.6 §11.1.2.1); reflection keeps bare Metal identifiers. */
/* Parse the trailing `[n]` of a transform-feedback varying name: an array
 * element of a varying, or of an arrayed interface-block member (the names
 * CTS uses are `Block.member[n]`).  Callers that turn an XFB name into a
 * per-vertex record slot must add the element index, or every field of the
 * array resolves to the same slot.  Returns false for a malformed name. */
GLboolean mglTransformFeedbackArrayElement(const char *name,
                                           GLboolean *isElement,
                                           GLuint *elementIndex);

MGLShaderResource *mglProgramFindStageOutputForXFBName(Program *program,
                                                       int stage,
                                                       const char *xfb_name);
#ifdef __cplusplus
}
#endif
/* Build the deduplicated active-uniform cache.  Called at link end.
 * Frees any previous cache.  After this, mglProgramActiveUniformCount /
 * mglProgramActiveUniformAt / mglProgramActiveUniformIndexByName /
 * mglProgramActiveUniformMaxNameLength run in O(1) / O(1) / O(N) / O(1). */
void mglBuildActiveUniformCache(Program *program);
/* Free the active-uniform cache.  Called at link start and program free. */
void mglFreeActiveUniformCache(Program *program);
GLint mglProgramActiveUniformIndexByName(Program *program, const GLchar *name);
GLint mglProgramActiveUniformGLType(const MGLShaderResource *res, int res_type);
GLint mglProgramActiveUniformSize(const MGLShaderResource *res, int res_type);
GLsizei mglProgramActiveUniformNameLength(const MGLShaderResource *res);
GLint mglProgramActiveUniformBlockIndex(Program *program, const MGLShaderResource *res);
void mglProgramCopyActiveUniformName(const MGLShaderResource *res, GLsizei bufSize, GLsizei *length, GLchar *name);
GLboolean mglProgramPointerUsableForName(GLMContext ctx, Program *program, GLuint expectedName);
void mglRetainProgramReference(GLMContext ctx, Program *program);
void mglReleaseProgramReference(GLMContext ctx, Program *program);

/* plain_uniform_active_mask helper.  Called at uniform upload / link-time
 * reflection to keep the bitmap in sync with which plain_uniform_buffers
 * slots have buf != NULL.  Draw-command hot paths (hash + hazard tracker)
 * use the bitmap to skip empty slots.  Slots are only ever
 * populated (never cleared) while a program is alive, so this is the only
 * helper the maintenance sites need. */
static inline void mglProgramPlainUniformSetActive(Program *program, GLuint index)
{
    if (!program || index >= MAX_PLAIN_UNIFORM_LOCATIONS) return;
    program->plain_uniform_active_mask[index >> 6] |= (uint64_t)1u << (index & 63u);
}

typedef struct ProgramPipeline_t {
    GLuint name;
    GLboolean created;
    GLboolean validated;
    Program *stage_programs[_MAX_SHADER_TYPES];  // Programs attached to each stage
    Program *active_program;  // ActiveShaderProgram target for Uniform*; retained
    char *debug_label;
} ProgramPipeline;

typedef struct TransformFeedback_t {
    GLuint name;
    GLenum target;
    GLboolean created;
    GLboolean active;
    GLboolean paused;
    GLenum primitive_mode;
    GLuint64 primitives_generated;
    GLuint64 primitives_written;
    /* Byte cursors for the current Begin/End capture session. Begin resets
     * them; pause/resume preserves them so subsequent draws append. */
    GLuint64 buffer_write_offsets[MAX_BINDABLE_BUFFERS];
    BufferBaseTarget buffers[MAX_BINDABLE_BUFFERS];
    /* Vertices recorded per vertex stream in the current session; End
     * latches them into draw_vertices for DrawTransformFeedback*. */
    GLuint64 stream_vertices[4];
    GLuint64 draw_vertices[4];
    GLboolean ended;
    /* VS-only XFB capture already ran this draw; raster VS must not RMW the
     * same atomic counters again. */
    GLboolean vs_capture_replay;
    char *debug_label;
} TransformFeedback;

#endif /* mgl_types_program_h */
