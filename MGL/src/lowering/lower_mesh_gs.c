/* SPDX-License-Identifier: LGPL-3.0-only */
#include "lower_mesh_gs.h"

#include <string.h>

uint32_t mglLowerMeshGSPrimitiveCount(uint8_t prim_mode, uint32_t vertex_count)
{
    switch ((MGLPacketPrimMode)prim_mode) {
    case MGL_PRIM_POINTS:
        return vertex_count;
    case MGL_PRIM_LINES:
        return vertex_count / 2u;
    case MGL_PRIM_LINE_STRIP:
        return (vertex_count >= 2u) ? (vertex_count - 1u) : 0u;
    case MGL_PRIM_LINE_LOOP:
        return (vertex_count >= 2u) ? vertex_count : 0u;
    case MGL_PRIM_TRIANGLES:
        return vertex_count / 3u;
    case MGL_PRIM_TRIANGLE_STRIP:
    case MGL_PRIM_TRIANGLE_FAN:
        return (vertex_count >= 3u) ? (vertex_count - 2u) : 0u;
    case MGL_PRIM_QUADS:
        return (vertex_count / 4u) * 2u;
    case MGL_PRIM_LINES_ADJACENCY:
        return vertex_count / 4u;
    case MGL_PRIM_LINE_STRIP_ADJACENCY:
        return (vertex_count >= 4u) ? (vertex_count - 3u) : 0u;
    case MGL_PRIM_TRIANGLES_ADJACENCY:
        return vertex_count / 6u;
    case MGL_PRIM_TRIANGLE_STRIP_ADJACENCY:
        return (vertex_count >= 6u) ? ((vertex_count - 4u) / 2u) : 0u;
    default:
        return 0u;
    }
}

int mglLowerBuildMeshGSPlan(const MGLMeshGSDrawInput *draw,
                            const MGLBlockVertexInput *vtx,
                            const MGLMeshGSProgramMeta *meta,
                            MGLMeshGSDispatchPlan *out_plan)
{
    if (!draw || !meta || !out_plan) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t invocations = meta->invocations;
    if (invocations == 0u) invocations = 1u;
    if (invocations > MGL_MESH_GS_MAX_INVOCATIONS) {
        invocations = MGL_MESH_GS_MAX_INVOCATIONS;
    }

    uint32_t prims = mglLowerMeshGSPrimitiveCount(draw->prim_mode, draw->vertex_count);
    uint32_t instances = draw->instance_count;
    if (prims == 0u || instances == 0u) {
        out_plan->empty_draw = true;
        return 0;
    }

    MGLMeshGSParams *p = &out_plan->params;
    p->input_prim_mode = draw->prim_mode;
    p->input_vertex_count = draw->vertex_count;
    p->instance_count = instances;
    p->base_instance = draw->base_instance;
    p->base_vertex = draw->base_vertex;
    p->first_vertex = draw->first_vertex;
    p->indexed = draw->indexed ? 1u : 0u;
    p->index_size = draw->index_size;
    p->restart_enable = draw->restart_enable ? 1u : 0u;
    p->restart_index = draw->restart_index;
    p->invocations = invocations;
    p->xfb_enable = meta->xfb_enable ? 1u : 0u;
    p->raster_discard = meta->raster_discard ? 1u : 0u;

    if (vtx) {
        for (uint32_t i = 0u; i < MGL_MESH_GS_MAX_VERTEX_ATTRIBS; i++) {
            const MGLVertexAttribDesc *a = &vtx->attribs[i];
            if ((vtx->enabled_attrib_mask & (1u << i)) == 0u) {
                continue;
            }
            uint32_t bind = a->binding_index;
            if (bind >= MGL_ABI_MAX_VERTEX_BINDINGS) {
                bind = 0u;
            }
            const MGLVertexBindingDesc *b = &vtx->bindings[bind];
            MGLMeshVertexAttribPull *pull = &p->attribs[i];
            pull->buffer_slot = bind;
            pull->stride = b->stride;
            pull->offset = (uint32_t)b->offset + a->relative_offset;
            /* format_kind: 0=float, 1=normalized, 2=integer */
            pull->format_kind = (a->flags & (1u << 2)) ? 2u
                              : ((a->flags & (1u << 1)) ? 1u : 0u);
            pull->components = a->size;
            pull->divisor = b->divisor;
        }
    }

    out_plan->input_primitive_count = prims;
    out_plan->grid_x = prims;
    out_plan->grid_y = invocations;
    out_plan->grid_z = instances;
    out_plan->object_tg_x = 1u;
    /* Apple Silicon SIMD width = 32 threads per mesh threadgroup. */
    out_plan->mesh_tg_x = 32u;
    out_plan->empty_draw = false;
    return 0;
}
