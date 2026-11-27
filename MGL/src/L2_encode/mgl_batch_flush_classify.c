/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_flush_classify.c — see mgl_batch_flush_classify.h.
 */

#include <GL/glcorearb.h> /* GL types consumed by draw_command.h */

#include "mgl_batch_flush_classify.h"

#include "mgl_batch_path.h"
#include "mgl_batch_simple.h"

static int mglBatchClassifyIsDirect(const MGLDrawBatch *batch)
{
    if (!batch) {
        return 0;
    }
    /* The three reasons a batch leaves DIRECT that the record side already
     * tracks.  ICB/MDI capability probes are not consulted here: both stay
     * on the legacy path for the first cut regardless of the switch. */
    if (batch->stream_merged) {
        return 0;
    }
    if (batch->has_dynamic_uniform_bindings ||
        batch->has_dynamic_vertex_bindings ||
        batch->has_dynamic_texture_bindings) {
        return 0;
    }
    if (batch->sampler_snapshots_mixed) {
        return 0;
    }
    return 1;
}

void mglBatchFlushClassify(const MGLDrawBatch *batches, uint32_t count,
                           const MGLBatchFlushClassifyInputs *in,
                           MGLBatchFlushClassifyResult *out)
{
    if (!out) {
        return;
    }
    out->simple_batches = 0;
    out->legacy_batches = 0;
    out->all_simple = 0;
    if (!batches || count == 0u) {
        return;
    }

    const uint8_t draw_defer_enabled = in ? in->draw_defer_enabled : 0u;
    const uint8_t draw_params = in ? in->uses_shader_draw_params : 0u;

    for (uint32_t i = 0; i < count; i++) {
        const MGLDrawBatch *batch = &batches[i];
        if (!mglBatchClassifyIsDirect(batch)) {
            out->legacy_batches++;
            continue;
        }
        MGLBatchSimpleInputs simple;
        simple.draw_defer_enabled = draw_defer_enabled;
        simple.is_patches = 0; /* never recorded: GL_PATCHES draws immediately */
        simple.has_geometry_shader = batch->retained_geometry_program != NULL;
        simple.uses_shader_draw_params = draw_params;
        simple.ms_immediate = 0; /* never recorded: MSAA takes the immediate path */
        simple.xfb_immediate = 0;
        simple.path = (uint8_t)MGL_BATCH_SELECT_DIRECT;
        if (mglBatchIsSimple(&simple)) {
            out->simple_batches++;
        } else {
            out->legacy_batches++;
        }
    }
    out->all_simple =
        (out->legacy_batches == 0u && out->simple_batches > 0u) ? 1u : 0u;
}
