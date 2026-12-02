/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_ABI_AIR_MESH_GS_ABI_H
#define MGL_ABI_AIR_MESH_GS_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define MGL_MESH_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define MGL_MESH_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* Fixed Apple7+ Mesh Shader GS hardware limits (Metal 3/4). */
enum {
    MGL_MESH_GS_MAX_OUTPUT_VERTICES = 256u,
    MGL_MESH_GS_MAX_OUTPUT_PRIMITIVES = 512u,
    MGL_MESH_GS_MAX_OUTPUT_COMPONENTS = 1024u,
    MGL_MESH_GS_MAX_INVOCATIONS = 32u,
    MGL_MESH_GS_MAX_VERTEX_ATTRIBS = 16u,
    MGL_MESH_GS_MAX_OBJECT_PAYLOAD_BYTES = 16384u,
    MGL_MESH_GS_PARAMS_BUFFER_SLOT = 29u,
    MGL_MESH_GS_INDEX_BUFFER_SLOT = 28u,
    MGL_MESH_GS_XFB_BUFFER_SLOT = 27u,
    MGL_MESH_GS_XFB_BUFFER1_SLOT = 26u,
    MGL_MESH_GS_ATOMIC_BUFFER_SLOT = 25u,
    MGL_MESH_GS_SSBO_SLOT = 24u,
    MGL_MESH_GS_IMAGE_SLOT = 23u,
    MGL_MESH_GS_TEX_SLOT = 22u,
    MGL_MESH_GS_SAMPLER_SLOT = 22u,
    MGL_MESH_GS_UBO_SLOT = 21u,
    /* Packed plain-uniform arena. One ivec4 per location, location order. */
    MGL_MESH_GS_USUM_SLOT = 20u,
    MGL_MESH_GS_TESS_RING_BUFFER_SLOT = 30u,
};

enum MGLMeshGSOutputTopology {
    MGL_MESH_GS_OUT_POINTS = 0,
    MGL_MESH_GS_OUT_LINES = 1,
    MGL_MESH_GS_OUT_TRIANGLES = 2,
};

typedef struct MGLMeshVertexAttribPull {
    uint32_t buffer_slot;
    uint32_t stride;
    uint32_t offset;
    uint32_t format_kind; /* float/int/uint/normalized */
    uint32_t components;
    uint32_t divisor;
    uint32_t reserved[2];
} MGLMeshVertexAttribPull;

typedef struct MGLMeshGSParams {
    uint32_t input_prim_mode;
    uint32_t input_vertex_count;
    uint32_t instance_count;
    uint32_t base_instance;
    int32_t  base_vertex;
    uint32_t first_vertex;
    uint32_t indexed;
    uint32_t index_size;
    uint32_t restart_enable;
    uint32_t restart_index;
    uint32_t invocations;
    uint32_t xfb_enable;
    uint32_t raster_discard;
    uint32_t reserved[3];
    MGLMeshVertexAttribPull attribs[MGL_MESH_GS_MAX_VERTEX_ATTRIBS];
    /* First plain uniform, up to an ivec4. 0 when the body does not read one. */
    int32_t plain_i32[4];
} MGLMeshGSParams;

MGL_MESH_STATIC_ASSERT(sizeof(MGLMeshVertexAttribPull) == 32,
                       "MGLMeshVertexAttribPull must be 32 bytes");
MGL_MESH_STATIC_ASSERT(sizeof(MGLMeshGSParams) == 64 + 16 * 32 + 16,
                       "MGLMeshGSParams layout check");

typedef struct MGLMeshGSCompileOptions {
    const char *vs_glsl;      /* Vertex shader GLSL (NULL when from_tess_ring != 0) */
    const char *gs_glsl;      /* Geometry shader GLSL (required) */
    uint32_t xfb_enable;      /* Non-zero to emit XFB capture writes alongside EmitVertex */
    uint32_t raster_discard;  /* Non-zero to force primitive_count = 0 (GL_RASTERIZER_DISCARD) */
    uint32_t from_tess_ring;  /* Non-zero for VS+TCS+TES+GS 4-stage ring-pull mode */
    uint32_t force_object_shader; /* Non-zero to force thin Object Shader even when invocations == 1 */
    /* Interleaved varyings, in capture order. Used only when xfb_enable != 0. */
    const char *const *xfb_names;
    uint32_t xfb_name_count;
    /* 1: each name is its own buffer. Only a points-out body uses this. */
    uint32_t xfb_separate;
} MGLMeshGSCompileOptions;

typedef struct MGLMeshGSCompileResult {
    unsigned char *metallib_bytes; /* Heap-allocated MTLB container (free with mglAirFreeMeshGSResult) */
    size_t metallib_size;
    uint32_t output_topology;      /* enum MGLMeshGSOutputTopology */
    uint32_t max_output_vertices;
    uint32_t max_output_primitives;
    uint32_t invocations;
    uint32_t has_object_shader;    /* 1 if mgl_object_gs_main is included in metallib */
    uint32_t uses_layer;
    uint32_t uses_viewport_index;
    uint32_t uses_primitive_id;
    uint32_t output_varying_count;
    /* 1 when EmitVertex was lowered into mesh outputs. The passthrough
     * copy of input positions leaves this 0. */
    uint32_t body_lowered;
    /* 1 when the body reads the input vertex, so the draw is one
     * threadgroup per point. Constant bodies leave this 0. */
    uint32_t body_dynamic;
    /* Bytes per captured vertex, 0 when this body does not write XFB. */
    uint32_t xfb_vertex_stride;
    /* Output primitives per input primitive. 0 when the body is not dynamic. */
    uint32_t body_prims;
    /* 1 when a kept primitive depends on gl_CullDistance, so written < generated. */
    uint32_t xfb_cull;
    /* One plain uniform the body reads. comps is 0 when it reads none. */
    char plain_uniform[64];
    uint32_t plain_uniform_comps;
    /* 1 when capture uses one buffer per varying. xfb_stride1 is buffer 1. */
    uint32_t xfb_separate;
    uint32_t xfb_stride1;
    /* Primitives emitted on stream 1. 0 when the body has only stream 0. */
    uint32_t xfb_stream1_prims;
    /* 1 when the body increments one binding-0 atomic_uint at offset 0. */
    uint32_t atomic_inc;
    /* std430 block. 1 load, 2 store, 3 both. ssbo_binding is 0 or 1. */
    uint32_t ssbo_access;
    uint32_t ssbo_binding;
    /* 1 when the body loads a nameless binding-0 vec4 uniform block. */
    uint32_t ubo_vec4;
    /* 1 when the body writes image2D binding 1 at ivec2(0). */
    uint32_t image_store;
    /* 1 when the body samples sampler2D binding 0 at vec2(0.5). */
    uint32_t tex_sample;
    /* 1 when the body sums uniform ivec4 a[N] into one uint. */
    uint32_t uniform_sum;
    /* 1 when a level-1 triangle patch was lowered to one mesh triangle. */
    uint32_t tess_level1;
    /* Control points per patch. 4 for the quad point mesh, otherwise 3. */
    uint32_t tess_patch_verts;
    /* 1 when the mesh is only valid for outer {2,2,2} and inner 2. */
    uint32_t tess_level_gate;
    char object_fn_name[64];
    char mesh_fn_name[64];
} MGLMeshGSCompileResult;

/* Compile VS (+ optional TES ring) + GS into an AIR 2.8 Mesh/Object .metallib.
 * Returns 0 on success, -1 on error (writes diagnostic to err_buf if non-NULL). */
int mglAirCompileMeshGS(const MGLMeshGSCompileOptions *opt,
                        MGLMeshGSCompileResult *out_result,
                        char *err_buf,
                        size_t err_cap);

/* Level-1 equal-spacing triangle patch: one mesh triangle of the three
 * control points. Returns -1 when the shaders are any other shape. */
int mglAirCompileMeshTessLevel1(const char *vs_glsl,
                                const char *tcs_glsl,
                                const char *tes_glsl,
                                MGLMeshGSCompileResult *out_result,
                                char *err_buf,
                                size_t err_cap);

void mglAirFreeMeshGSResult(MGLMeshGSCompileResult *result);

#ifdef __cplusplus
}
#endif

#endif /* MGL_ABI_AIR_MESH_GS_ABI_H */
