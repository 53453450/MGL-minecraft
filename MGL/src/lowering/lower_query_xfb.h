/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_LOWERING_QUERY_XFB_H
#define MGL_LOWERING_QUERY_XFB_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_packet.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLGpuQueryMechanism {
    MGL_GPU_QUERY_NONE = 0,
    MGL_GPU_QUERY_VISIBILITY_BUFFER = 1,     /* MTLVisibilityResultBuffer (SAMPLES_PASSED / ANY_SAMPLES_PASSED*) */
    MGL_GPU_QUERY_ATOMIC_COUNTER_BLIT = 2,   /* GPU atomic counter -> blit snapshot (PRIMITIVES_GENERATED / XFB_WRITTEN) */
    MGL_GPU_QUERY_COUNTER_SAMPLE_BUFFER = 3, /* MTLCounterSampleBuffer (TIME_ELAPSED / TIMESTAMP) */
} MGLGpuQueryMechanism;

typedef enum MGLGpuVisibilityMode {
    MGL_VISIBILITY_DISABLED = 0,
    MGL_VISIBILITY_BOOLEAN = 1,
    MGL_VISIBILITY_COUNTING = 2,
} MGLGpuVisibilityMode;

typedef struct MGLGpuQueryPlan {
    MGLGpuQueryMechanism mechanism;
    MGLGpuVisibilityMode visibility_mode;
    uint32_t             slot_index;
    uint32_t             result_byte_offset; /* 8-byte aligned offset in visibility/result buffer */
    bool                 needs_begin_sample;
    bool                 needs_end_sample;
    bool                 requires_cpu_flush; /* always false in v2 GPU-side query path */
} MGLGpuQueryPlan;

typedef struct MGLGpuXfbScatterPlan {
    uint32_t input_primitives;
    uint32_t max_output_vertices_per_prim;
    uint32_t vertices_per_out_prim; /* 1=points, 2=lines, 3=triangles */
    uint32_t vertex_stride_bytes;
    uint32_t temp_buffer_bytes;     /* staging slot size for Mesh GS XFB output */
    uint32_t scatter_threads_per_tg;
    uint32_t scatter_grid_x;        /* compute threadgroups for gs_xfb_scatter */
    bool     needs_scatter_compact;
} MGLGpuXfbScatterPlan;

/* Pure C lowering: map a GL query target enum to its GPU-only Metal mechanism. */
int mglLowerBuildGpuQueryPlan(uint32_t gl_query_target,
                              uint32_t query_slot_index,
                              MGLGpuQueryPlan *out_plan);

/* Pure C lowering: compute GPU-side GS+XFB scatter/compact compute dispatch plan
 * and VS-only XFB buffer layout. Zero CPU capture. */
int mglLowerBuildXfbScatterPlan(uint32_t input_primitives,
                                uint32_t max_output_vertices_per_prim,
                                uint32_t output_topology, /* 0=points, 1=lines, 2=triangles */
                                uint32_t vertex_stride_bytes,
                                bool is_mesh_gs,
                                MGLGpuXfbScatterPlan *out_plan);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_QUERY_XFB_H */
