/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_simple.c — the predicate declared in mgl_batch_simple.h.
 * Pure: no state, no env reads, no allocation.
 */

#include "mgl_batch_simple.h"

#include "mgl_draw_mode.h"  /* mglRenderDrawMode{ProducesPolygons,FullyCulled} */

int mglBatchSimpleFullyCulled(int cull_face_enabled,
                              uint32_t cull_face_mode, uint64_t gl_mode)
{
    return mglRenderDrawModeFullyCulled(
               cull_face_enabled, cull_face_mode,
               mglRenderDrawModeProducesPolygons(gl_mode) ? 1 : 0) != 0;
}

int mglBatchOpStreamShapeOk(const MGLBatchOpStreamShapeInputs *in)
{
    if (!in) {
        return 0;
    }
    return in->ops_eligible && in->has_ops && in->ops_count != 0u;
}
