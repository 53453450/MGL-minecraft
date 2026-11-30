/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_LOWERING_QUADS_H
#define MGL_LOWERING_QUADS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLQuadMode {
    MGL_QUAD_MODE_QUADS = 0,      /* GL_QUADS: 4 verts/quad -> 6 indices/quad */
    MGL_QUAD_MODE_QUAD_STRIP = 1, /* GL_QUAD_STRIP: 2 + 2*k verts -> 6*k indices */
} MGLQuadMode;

typedef struct MGLQuadPlan {
    uint32_t quad_count;
    uint32_t triangle_index_count; /* quad_count * 6 */
    uint32_t index_bytes_u16;      /* triangle_index_count * 2 (if <= 65535 verts) */
    uint32_t index_bytes_u32;      /* triangle_index_count * 4 */
    bool     use_u16;
    bool     provoking_first;
    bool     empty_draw;
} MGLQuadPlan;

/* Compute triangle expansion plan for GL_QUADS or GL_QUAD_STRIP. */
int mglLowerBuildQuadPlan(uint8_t quad_mode,
                          uint32_t vertex_count,
                          bool provoking_first,
                          MGLQuadPlan *out_plan);

/* Populate a shared cached 32-bit index buffer for `quad_count` quads.
 * Preserves GL provoking vertex convention (first vs last vertex per quad).
 * Returns number of indices written (quad_count * 6), or 0 on error. */
uint32_t mglLowerQuadsFillIndicesU32(uint8_t quad_mode,
                                     uint32_t quad_count,
                                     bool provoking_first,
                                     uint32_t *out_indices,
                                     size_t out_cap);

/* Same as above for 16-bit indices (valid when max vertex index <= 65535). */
uint32_t mglLowerQuadsFillIndicesU16(uint8_t quad_mode,
                                     uint32_t quad_count,
                                     bool provoking_first,
                                     uint16_t *out_indices,
                                     size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_QUADS_H */
