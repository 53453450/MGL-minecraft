/* SPDX-License-Identifier: LGPL-3.0-only */
#include "lower_tess.h"

#include <string.h>

int mglLowerBuildTessPlan(const MGLTessDrawInput *draw,
                          const MGLTessProgramMeta *meta,
                          MGLTessPlan *out_plan)
{
    if (!draw || !meta || !out_plan) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t pv = draw->patch_vertices;
    if (pv == 0u || pv > 32u) {
        return -1;
    }

    uint32_t instances = draw->instance_count ? draw->instance_count : 1u;
    uint32_t patch_count = draw->vertex_count / pv;
    out_plan->patch_count = patch_count;
    out_plan->instance_count = instances;

    if (patch_count == 0u) {
        out_plan->empty_draw = true;
        return 0;
    }

    uint64_t total64 = (uint64_t)patch_count * (uint64_t)instances;
    if (total64 > UINT32_MAX) {
        return -1;
    }
    uint32_t total_patches = (uint32_t)total64;
    out_plan->total_patches = total_patches;

    uint32_t out_cp = meta->tcs_out_vertices ? meta->tcs_out_vertices : pv;
    if (out_cp > 32u) {
        out_cp = 32u;
    }

    uint32_t tg = pv > out_cp ? pv : out_cp;
    out_plan->tcs_threads_per_group = tg;
    out_plan->tcs_grid_x = total_patches;
    out_plan->needs_tcs_dispatch = (meta->has_tcs != 0u);
    out_plan->tes_to_mesh_gs_ring = (meta->has_gs != 0u);

    /* Metal MTLQuadTessellationFactorsHalf = 6 * half = 12 bytes (quads & isolines).
     * MTLTriangleTessellationFactorsHalf = 4 * half = 8 bytes (triangles). */
    uint32_t factor_stride = (meta->domain == MGL_TESS_DOMAIN_TRIANGLES) ? 8u : 12u;
    out_plan->factor_stride_bytes = factor_stride;
    out_plan->factor_buffer_bytes = (uint64_t)total_patches * (uint64_t)factor_stride;

    uint32_t vtx_stride = meta->per_vertex_stride ? meta->per_vertex_stride : 64u;
    out_plan->control_point_buf_bytes =
        (uint64_t)total_patches * (uint64_t)out_cp * (uint64_t)vtx_stride;
    out_plan->patch_const_buf_bytes =
        (uint64_t)total_patches * (uint64_t)meta->per_patch_stride;

    /* Map GL spacing -> Metal MTLTessellationPartitionMode:
     * 0 = Integer (GL_EQUAL), 1 = FractionalOdd, 2 = FractionalEven. */
    switch (meta->spacing) {
    case MGL_TESS_SPACING_FRACTIONAL_ODD:
        out_plan->mtl_partition_mode = 1u;
        break;
    case MGL_TESS_SPACING_FRACTIONAL_EVEN:
        out_plan->mtl_partition_mode = 2u;
        break;
    case MGL_TESS_SPACING_EQUAL:
    default:
        out_plan->mtl_partition_mode = 0u;
        break;
    }

    /* Metal MTLWinding: 0 = Clockwise, 1 = CounterClockwise. */
    out_plan->mtl_output_winding =
        (meta->winding == MGL_TESS_WINDING_CW) ? 0u : 1u;

    uint32_t max_f = meta->max_tess_factor ? meta->max_tess_factor : 64u;
    if (max_f > 64u) {
        max_f = 64u;
    }
    out_plan->clamped_max_factor = max_f;
    out_plan->empty_draw = false;
    return 0;
}
