/* SPDX-License-Identifier: LGPL-3.0-only */
#include "lower_query_xfb.h"

#include <string.h>

/* Standard OpenGL query target constants (avoids pulling GL headers into pure lowering). */
enum {
    MGL_GL_SAMPLES_PASSED = 0x8914u,
    MGL_GL_ANY_SAMPLES_PASSED = 0x8C2Fu,
    MGL_GL_ANY_SAMPLES_PASSED_CONSERVATIVE = 0x8D6Au,
    MGL_GL_PRIMITIVES_GENERATED = 0x8C87u,
    MGL_GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN = 0x8C88u,
    MGL_GL_TIME_ELAPSED = 0x88BFu,
    MGL_GL_TIMESTAMP = 0x8E28u,
};

int mglLowerBuildGpuQueryPlan(uint32_t gl_query_target,
                              uint32_t query_slot_index,
                              MGLGpuQueryPlan *out_plan)
{
    if (!out_plan) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->slot_index = query_slot_index;
    out_plan->result_byte_offset = query_slot_index * 8u; /* 64-bit aligned per Metal spec */
    out_plan->requires_cpu_flush = false;

    switch (gl_query_target) {
    case MGL_GL_SAMPLES_PASSED:
        out_plan->mechanism = MGL_GPU_QUERY_VISIBILITY_BUFFER;
        out_plan->visibility_mode = MGL_VISIBILITY_COUNTING;
        out_plan->needs_begin_sample = true;
        out_plan->needs_end_sample = true;
        return 0;
    case MGL_GL_ANY_SAMPLES_PASSED:
    case MGL_GL_ANY_SAMPLES_PASSED_CONSERVATIVE:
        out_plan->mechanism = MGL_GPU_QUERY_VISIBILITY_BUFFER;
        out_plan->visibility_mode = MGL_VISIBILITY_BOOLEAN;
        out_plan->needs_begin_sample = true;
        out_plan->needs_end_sample = true;
        return 0;
    case MGL_GL_PRIMITIVES_GENERATED:
    case MGL_GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN:
        out_plan->mechanism = MGL_GPU_QUERY_ATOMIC_COUNTER_BLIT;
        out_plan->visibility_mode = MGL_VISIBILITY_DISABLED;
        out_plan->needs_begin_sample = true;
        out_plan->needs_end_sample = true;
        return 0;
    case MGL_GL_TIME_ELAPSED:
        out_plan->mechanism = MGL_GPU_QUERY_COUNTER_SAMPLE_BUFFER;
        out_plan->visibility_mode = MGL_VISIBILITY_DISABLED;
        out_plan->needs_begin_sample = true;
        out_plan->needs_end_sample = true;
        return 0;
    case MGL_GL_TIMESTAMP:
        out_plan->mechanism = MGL_GPU_QUERY_COUNTER_SAMPLE_BUFFER;
        out_plan->visibility_mode = MGL_VISIBILITY_DISABLED;
        out_plan->needs_begin_sample = false;
        out_plan->needs_end_sample = true;
        return 0;
    default:
        out_plan->mechanism = MGL_GPU_QUERY_NONE;
        return -1;
    }
}

int mglLowerBuildXfbScatterPlan(uint32_t input_primitives,
                                uint32_t max_output_vertices_per_prim,
                                uint32_t output_topology,
                                uint32_t vertex_stride_bytes,
                                bool is_mesh_gs,
                                MGLGpuXfbScatterPlan *out_plan)
{
    if (!out_plan) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t vpp = 1u;
    if (output_topology == 1u) vpp = 2u;
    else if (output_topology == 2u) vpp = 3u;

    uint32_t stride = vertex_stride_bytes ? vertex_stride_bytes : 16u;
    uint32_t max_v = max_output_vertices_per_prim ? max_output_vertices_per_prim : vpp;
    if (max_v > 256u) max_v = 256u;

    out_plan->input_primitives = input_primitives;
    out_plan->max_output_vertices_per_prim = max_v;
    out_plan->vertices_per_out_prim = vpp;
    out_plan->vertex_stride_bytes = stride;

    if (input_primitives == 0u) {
        out_plan->needs_scatter_compact = false;
        return 0;
    }

    if (!is_mesh_gs) {
        /* VS-only XFB writes directly to the user XFB buffer via GPU atomic offset;
         * no secondary scatter/compact pass is needed. */
        out_plan->needs_scatter_compact = false;
        out_plan->temp_buffer_bytes = 0u;
        return 0;
    }

    uint64_t temp64 = (uint64_t)input_primitives * (uint64_t)max_v * (uint64_t)stride;
    if (temp64 > UINT32_MAX) {
        return -1;
    }
    const uint32_t tg_size = 64u;
    out_plan->temp_buffer_bytes = (uint32_t)temp64;
    out_plan->scatter_threads_per_tg = tg_size;
    out_plan->scatter_grid_x = (input_primitives + tg_size - 1u) / tg_size;
    out_plan->needs_scatter_compact = true;
    return 0;
}
