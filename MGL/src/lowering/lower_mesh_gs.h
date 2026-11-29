/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_LOWERING_MESH_GS_H
#define MGL_LOWERING_MESH_GS_H

#include "../abi/mgl_air_mesh_gs_abi.h"
#include "../abi/mgl_packet.h"
#include "../abi/mgl_state_blocks.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLMeshGSProgramMeta {
    uint32_t invocations;         /* 1..32 */
    uint32_t max_output_vertices; /* 1..256 */
    uint8_t  xfb_enable;
    uint8_t  raster_discard;
    uint8_t  pad[2];
} MGLMeshGSProgramMeta;

typedef struct MGLMeshGSDrawInput {
    uint8_t  prim_mode;      /* MGLPacketPrimMode */
    uint8_t  indexed;        /* 0 or 1 */
    uint8_t  index_size;     /* 0, 1, 2, or 4 bytes */
    uint8_t  restart_enable; /* 0 or 1 */
    uint32_t vertex_count;   /* vertex or index count */
    uint32_t first_vertex;   /* first (arrays) or index byte offset */
    uint32_t instance_count;
    uint32_t base_instance;
    int32_t  base_vertex;
    uint32_t restart_index;
} MGLMeshGSDrawInput;

typedef struct MGLMeshGSDispatchPlan {
    MGLMeshGSParams params;
    uint32_t        input_primitive_count;
    uint32_t        grid_x;
    uint32_t        grid_y;
    uint32_t        grid_z;
    uint32_t        object_tg_x;
    uint32_t        mesh_tg_x;
    bool            empty_draw;
} MGLMeshGSDispatchPlan;

/* Compute exact input primitive count for any GL primitive topology. */
uint32_t mglLowerMeshGSPrimitiveCount(uint8_t prim_mode, uint32_t vertex_count);

/* Pure C lowering: build the 576-byte MGLMeshGSParams constant buffer and
 * Metal Mesh Shader dispatch grid dimensions from immutable state blocks. */
int mglLowerBuildMeshGSPlan(const MGLMeshGSDrawInput *draw,
                            const MGLBlockVertexInput *vtx,
                            const MGLMeshGSProgramMeta *meta,
                            MGLMeshGSDispatchPlan *out_plan);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_MESH_GS_H */
