/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_ABI_AIR_MESH_GS_ABI_H
#define MGL_ABI_AIR_MESH_GS_ABI_H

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

#ifdef __cplusplus
}
#endif

#endif /* MGL_ABI_AIR_MESH_GS_ABI_H */
