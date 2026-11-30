/* SPDX-License-Identifier: LGPL-3.0-only */
#include "lower_quads.h"

#include <string.h>

int mglLowerBuildQuadPlan(uint8_t quad_mode,
                          uint32_t vertex_count,
                          bool provoking_first,
                          MGLQuadPlan *out_plan)
{
    if (!out_plan) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->provoking_first = provoking_first;

    uint32_t quads = 0u;
    if (quad_mode == MGL_QUAD_MODE_QUADS) {
        quads = vertex_count / 4u;
    } else if (quad_mode == MGL_QUAD_MODE_QUAD_STRIP) {
        quads = (vertex_count >= 4u) ? ((vertex_count - 2u) / 2u) : 0u;
    } else {
        return -1;
    }

    if (quads == 0u) {
        out_plan->empty_draw = true;
        return 0;
    }

    if (quads > UINT32_MAX / 6u) {
        return -1;
    }
    uint32_t idx_count = quads * 6u;
    out_plan->quad_count = quads;
    out_plan->triangle_index_count = idx_count;
    out_plan->use_u16 = (vertex_count <= 65535u);
    out_plan->index_bytes_u16 = out_plan->use_u16 ? (idx_count * 2u) : 0u;
    out_plan->index_bytes_u32 = idx_count * 4u;
    out_plan->empty_draw = false;
    return 0;
}

uint32_t mglLowerQuadsFillIndicesU32(uint8_t quad_mode,
                                     uint32_t quad_count,
                                     bool provoking_first,
                                     uint32_t *out_indices,
                                     size_t out_cap)
{
    if (!out_indices || quad_count == 0u || quad_count > UINT32_MAX / 6u) {
        return 0u;
    }
    size_t needed = (size_t)quad_count * 6u;
    if (out_cap < needed) {
        return 0u;
    }
    for (uint32_t q = 0u; q < quad_count; ++q) {
        uint32_t v0, v1, v2, v3;
        if (quad_mode == MGL_QUAD_MODE_QUADS) {
            uint32_t base = q * 4u;
            v0 = base + 0u;
            v1 = base + 1u;
            v2 = base + 2u;
            v3 = base + 3u;
        } else if (quad_mode == MGL_QUAD_MODE_QUAD_STRIP) {
            /* GL_QUAD_STRIP quad q has vertices (2q, 2q+1, 2q+3, 2q+2) in CCW order. */
            uint32_t base = q * 2u;
            v0 = base + 0u;
            v1 = base + 1u;
            v2 = base + 3u;
            v3 = base + 2u;
        } else {
            return 0u;
        }
        uint32_t *dst = out_indices + (size_t)q * 6u;
        if (provoking_first) {
            /* Both triangles start at v0 (first vertex of quad) while keeping winding. */
            dst[0] = v0; dst[1] = v1; dst[2] = v2;
            dst[3] = v0; dst[4] = v2; dst[5] = v3;
        } else {
            /* Both triangles end at v3 (last vertex of quad) while keeping winding. */
            dst[0] = v0; dst[1] = v1; dst[2] = v3;
            dst[3] = v1; dst[4] = v2; dst[5] = v3;
        }
    }
    return (uint32_t)needed;
}

uint32_t mglLowerQuadsFillIndicesU16(uint8_t quad_mode,
                                     uint32_t quad_count,
                                     bool provoking_first,
                                     uint16_t *out_indices,
                                     size_t out_cap)
{
    if (!out_indices || quad_count == 0u || quad_count > UINT32_MAX / 6u) {
        return 0u;
    }
    uint32_t max_v = (quad_mode == MGL_QUAD_MODE_QUADS)
        ? (quad_count * 4u - 1u)
        : (quad_count * 2u + 1u);
    if (max_v > 65535u) {
        return 0u;
    }
    size_t needed = (size_t)quad_count * 6u;
    if (out_cap < needed) {
        return 0u;
    }
    for (uint32_t q = 0u; q < quad_count; ++q) {
        uint16_t v0, v1, v2, v3;
        if (quad_mode == MGL_QUAD_MODE_QUADS) {
            uint16_t base = (uint16_t)(q * 4u);
            v0 = (uint16_t)(base + 0u);
            v1 = (uint16_t)(base + 1u);
            v2 = (uint16_t)(base + 2u);
            v3 = (uint16_t)(base + 3u);
        } else if (quad_mode == MGL_QUAD_MODE_QUAD_STRIP) {
            uint16_t base = (uint16_t)(q * 2u);
            v0 = (uint16_t)(base + 0u);
            v1 = (uint16_t)(base + 1u);
            v2 = (uint16_t)(base + 3u);
            v3 = (uint16_t)(base + 2u);
        } else {
            return 0u;
        }
        uint16_t *dst = out_indices + (size_t)q * 6u;
        if (provoking_first) {
            dst[0] = v0; dst[1] = v1; dst[2] = v2;
            dst[3] = v0; dst[4] = v2; dst[5] = v3;
        } else {
            dst[0] = v0; dst[1] = v1; dst[2] = v3;
            dst[3] = v1; dst[4] = v2; dst[5] = v3;
        }
    }
    return (uint32_t)needed;
}
