/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_LOWERING_TESS_H
#define MGL_LOWERING_TESS_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_packet.h"
#include "../abi/mgl_state_blocks.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLTessDomain {
    MGL_TESS_DOMAIN_TRIANGLES = 0,
    MGL_TESS_DOMAIN_QUADS = 1,
    MGL_TESS_DOMAIN_ISOLINES = 2,
} MGLTessDomain;

typedef enum MGLTessSpacing {
    MGL_TESS_SPACING_EQUAL = 0,          /* MTLTessellationPartitionModeInteger */
    MGL_TESS_SPACING_FRACTIONAL_EVEN = 1,/* MTLTessellationPartitionModeFractionalEven */
    MGL_TESS_SPACING_FRACTIONAL_ODD = 2, /* MTLTessellationPartitionModeFractionalOdd */
} MGLTessSpacing;

typedef enum MGLTessWinding {
    MGL_TESS_WINDING_CCW = 0,
    MGL_TESS_WINDING_CW = 1,
} MGLTessWinding;

typedef struct MGLTessProgramMeta {
    uint8_t  domain;            /* MGLTessDomain */
    uint8_t  spacing;           /* MGLTessSpacing */
    uint8_t  winding;           /* MGLTessWinding */
    uint8_t  has_tcs;           /* 0 = default outer/inner levels, 1 = TCS compute kernel */
    uint8_t  has_gs;            /* 1 = TES writes ring buffer for Mesh GS */
    uint8_t  point_mode;        /* 1 = GL_POINTS tessellation output */
    uint8_t  tcs_out_vertices;  /* 1..32 */
    uint8_t  pad;
    uint32_t max_tess_factor;   /* clamped to [1, 64] (Metal max) */
    uint32_t per_vertex_stride; /* bytes per control point in TCS->TES buffer */
    uint32_t per_patch_stride;  /* bytes per patch in TCS->TES patch-constant buffer */
} MGLTessProgramMeta;

typedef struct MGLTessDrawInput {
    uint32_t vertex_count;
    uint32_t first_vertex;
    uint32_t instance_count;
    uint32_t base_instance;
    uint32_t patch_vertices; /* GL_PATCH_VERTICES (1..32) */
    uint8_t  indexed;
    uint8_t  pad[3];
} MGLTessDrawInput;

typedef struct MGLTessPlan {
    uint32_t patch_count;
    uint32_t instance_count;
    uint32_t total_patches;           /* patch_count * instance_count */
    uint32_t tcs_threads_per_group;   /* max(patch_vertices, tcs_out_vertices) */
    uint32_t tcs_grid_x;              /* total_patches */
    uint32_t factor_stride_bytes;     /* 12 (quad: 6 half) or 8 (tri: 4 half), 4-byte aligned */
    uint64_t factor_buffer_bytes;     /* total_patches * factor_stride_bytes */
    uint64_t control_point_buf_bytes; /* total_patches * tcs_out_vertices * per_vertex_stride */
    uint64_t patch_const_buf_bytes;   /* total_patches * per_patch_stride */
    uint32_t mtl_partition_mode;      /* 0=Integer, 1=FractionalOdd, 2=FractionalEven */
    uint32_t mtl_output_winding;      /* 0=CW, 1=CCW */
    uint32_t clamped_max_factor;      /* 1..64 */
    bool     needs_tcs_dispatch;
    bool     tes_to_mesh_gs_ring;
    bool     empty_draw;
} MGLTessPlan;

/* Pure C lowering: compute Metal native TCS compute + [[patch]] TES render plan. */
int mglLowerBuildTessPlan(const MGLTessDrawInput *draw,
                          const MGLTessProgramMeta *meta,
                          MGLTessPlan *out_plan);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_TESS_H */
