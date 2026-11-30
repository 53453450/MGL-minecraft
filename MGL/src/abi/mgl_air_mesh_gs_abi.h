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
} MGLMeshGSParams;

MGL_MESH_STATIC_ASSERT(sizeof(MGLMeshVertexAttribPull) == 32,
                       "MGLMeshVertexAttribPull must be 32 bytes");
MGL_MESH_STATIC_ASSERT(sizeof(MGLMeshGSParams) == 64 + 16 * 32,
                       "MGLMeshGSParams layout check");

typedef struct MGLMeshGSCompileOptions {
    const char *vs_glsl;      /* Vertex shader GLSL (NULL when from_tess_ring != 0) */
    const char *gs_glsl;      /* Geometry shader GLSL (required) */
    uint32_t xfb_enable;      /* Non-zero to emit XFB capture writes alongside EmitVertex */
    uint32_t raster_discard;  /* Non-zero to force primitive_count = 0 (GL_RASTERIZER_DISCARD) */
    uint32_t from_tess_ring;  /* Non-zero for VS+TCS+TES+GS 4-stage ring-pull mode */
    uint32_t force_object_shader; /* Non-zero to force thin Object Shader even when invocations == 1 */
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
    char object_fn_name[64];
    char mesh_fn_name[64];
} MGLMeshGSCompileResult;

/* Compile VS (+ optional TES ring) + GS into an AIR 2.8 Mesh/Object .metallib.
 * Returns 0 on success, -1 on error (writes diagnostic to err_buf if non-NULL). */
int mglAirCompileMeshGS(const MGLMeshGSCompileOptions *opt,
                        MGLMeshGSCompileResult *out_result,
                        char *err_buf,
                        size_t err_cap);

void mglAirFreeMeshGSResult(MGLMeshGSCompileResult *result);

#ifdef __cplusplus
}
#endif

#endif /* MGL_ABI_AIR_MESH_GS_ABI_H */
