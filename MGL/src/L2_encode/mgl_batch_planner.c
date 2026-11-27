/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_planner.c — see mgl_batch_planner.h.  Pure decision layer.
 */

#include <GL/glcorearb.h> /* GL types consumed by draw_command.h */

#include "mgl_batch_planner.h"

#include "mgl_batch_path.h"
#include "mgl_batch_simple.h"

static int mglBatchPlanPath(const MGLDrawBatch *batch,
                            const MGLBatchPlanInputs *in)
{
    MGLBatchSelectInputs sel;
    /* Zero first: every field the record side does not carry yet must not
     * silently enable a path.  primitive_type = 0xFF keeps ICB out. */
    sel.command_count = batch->command_count;
    sel.sampler_snapshots_mixed = batch->sampler_snapshots_mixed ? 1u : 0u;
    sel.uses_cull_distance = 0u; /* not recorded per batch yet (P2) */
    sel.stream_merged = batch->stream_merged ? 1u : 0u;
    sel.has_dynamic_uniform_bindings =
        batch->has_dynamic_uniform_bindings ? 1u : 0u;
    sel.has_dynamic_vertex_bindings =
        batch->has_dynamic_vertex_bindings ? 1u : 0u;
    sel.has_dynamic_texture_bindings =
        batch->has_dynamic_texture_bindings ? 1u : 0u;
    sel.mdi_compatible = batch->mdi_compatible ? 1u : 0u;
    sel.uses_elements = batch->uses_elements ? 1u : 0u;
    sel.polygon_mode_point = 0u;
    sel.primitive_restart = 0u;
    sel.primitive_type = 0xFFu;      /* unknown -> ICB ineligible */
    sel.icb_os_supported = 0u;       /* device probe belongs to the executor */
    sel.enable_icb = in->icb_enable ? 1u : 0u;
    sel.disable_icb = in->icb_disable ? 1u : 0u;
    sel.disable_mdi = in->disable_mdi ? 1u : 0u;
    return mgl_batch_select_path(&sel);
}

int mglBatchPlanFlush(const MGLDrawBatch *batches, uint32_t count,
                      const MGLBatchPlanInputs *in,
                      MGLBatchPlanStep *steps, uint32_t step_capacity,
                      MGLBatchPlan *out)
{
    if (!out) {
        return 0;
    }
    out->steps = steps;
    out->step_count = 0;
    out->all_simple = 0;
    out->needs_replay_workspace = 0;
    if (!batches || !in || count == 0u || !steps || count > step_capacity) {
        return 0;
    }

    uint32_t simple = 0;
    for (uint32_t i = 0; i < count; i++) {
        const MGLDrawBatch *batch = &batches[i];
        MGLBatchPlanStep *step = &steps[i];
        step->batch_index = i;
        step->path = (uint8_t)mglBatchPlanPath(batch, in);
        step->dirty_mask = 0;
        step->flags = 0;
        step->pipeline_state = NULL;
        step->_pad[0] = step->_pad[1] = step->_pad[2] = 0;

        MGLBatchSimpleInputs simple_in;
        simple_in.draw_defer_enabled = in->draw_defer_enabled ? 1u : 0u;
        simple_in.is_patches = 0;
        simple_in.has_geometry_shader = batch->retained_geometry_program != NULL;
        simple_in.uses_shader_draw_params = 0; /* not recorded yet (P2) */
        simple_in.ms_immediate = 0;
        simple_in.xfb_immediate = 0;
        simple_in.path = step->path;

        /* The simple predicate covers draw-path flags, not binding churn:
         * a batch with dynamic bindings still resolves to DIRECT but must
         * not skip the restore (its bindings change between draws). */
        const int bindings_stable =
            !batch->has_dynamic_uniform_bindings &&
            !batch->has_dynamic_vertex_bindings &&
            !batch->has_dynamic_texture_bindings &&
            !batch->sampler_snapshots_mixed;
        if (bindings_stable && mglBatchIsSimple(&simple_in)) {
            step->restore = MGL_PLAN_RESTORE_NONE;
            step->domain_mask = 0;
            simple++;
        } else {
            /* Domain masking arrives with the state-domain model; until then
             * every non-simple step restores the full snapshot. */
            step->restore = MGL_PLAN_RESTORE_FULL;
            step->domain_mask = MGL_PLAN_DOMAIN_ALL;
        }
        out->step_count++;
    }

    out->all_simple = (simple == count) ? 1u : 0u;
    out->needs_replay_workspace = out->all_simple ? 0u : 1u;
    return 1;
}
