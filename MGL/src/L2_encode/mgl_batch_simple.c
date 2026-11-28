/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_simple.c — the predicate declared in mgl_batch_simple.h.
 * Pure: no state, no env reads, no allocation.
 */

#include "mgl_batch_simple.h"

#include "mgl_batch_path.h" /* MGL_BATCH_SELECT_DIRECT */
#include "mgl_draw_mode.h"  /* mglRenderDrawMode{ProducesPolygons,FullyCulled} */

int mglBatchIsSimple(const MGLBatchSimpleInputs *in)
{
    if (!in) {
        return 0;
    }
    if (!in->draw_defer_enabled) {
        return 0; /* immediate path is the correctness baseline, not simple */
    }
    if (in->is_patches || in->has_geometry_shader ||
        in->uses_shader_draw_params || in->ms_immediate ||
        in->xfb_immediate) {
        return 0;
    }
    if (in->path != (uint8_t)MGL_BATCH_SELECT_DIRECT) {
        return 0;
    }
    return 1;
}

int mglBatchSimpleFullyCulled(int cull_face_enabled,
                              uint32_t cull_face_mode, uint64_t gl_mode)
{
    return mglRenderDrawModeFullyCulled(
               cull_face_enabled, cull_face_mode,
               mglRenderDrawModeProducesPolygons(gl_mode) ? 1 : 0) != 0;
}

int mglBatchWsFreeShapeOk(const MGLBatchWsFreeInputs *in)
{
    if (!in) {
        return 0;
    }
    return in->ops_eligible && in->has_ops && in->ops_count != 0u &&
           !in->uses_cull_distance;
}
