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
    /* Path inputs the record side could not carry yet are now captured per
     * batch at first append (path_* fields); primitive_type comes from the
     * state key.  icb_os_supported stays a caller input — the device probe
     * belongs to whoever owns the plan (shadow: __builtin_available). */
    sel.command_count = batch->command_count;
    sel.sampler_snapshots_mixed = batch->sampler_snapshots_mixed ? 1u : 0u;
    sel.uses_cull_distance = batch->path_uses_cull_distance ? 1u : 0u;
    sel.stream_merged = batch->stream_merged ? 1u : 0u;
    sel.has_dynamic_uniform_bindings =
        batch->has_dynamic_uniform_bindings ? 1u : 0u;
    sel.has_dynamic_vertex_bindings =
        batch->has_dynamic_vertex_bindings ? 1u : 0u;
    sel.has_dynamic_texture_bindings =
        batch->has_dynamic_texture_bindings ? 1u : 0u;
    sel.mdi_compatible = batch->mdi_compatible ? 1u : 0u;
    sel.uses_elements = batch->uses_elements ? 1u : 0u;
    sel.uses_shader_draw_params =
        batch->path_uses_shader_draw_params ? 1u : 0u;
    sel.uses_geometry_shader =
        (batch->path_has_geometry_shader ||
         batch->retained_geometry_program) ? 1u : 0u;
    sel.uses_tessellation = batch->path_is_patches ? 1u : 0u;
    sel.polygon_mode_point = batch->path_polygon_mode_point ? 1u : 0u;
    sel.primitive_restart = batch->path_primitive_restart ? 1u : 0u;
    sel.primitive_type = batch->key.primitive_type;
    sel.icb_os_supported = in->icb_os_supported ? 1u : 0u;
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
        /* The remaining predicate inputs are exact-by-construction, not
         * approximations: the draw dispatch gates keep them out of the
         * deferred buffer entirely —
         *   is_patches:              path_is_patches, set at append when
         *                            cmd->mode == GL_PATCHES (the defer
         *                            gate keeps bracketed patch draws
         *                            immediate, but unbracketed ones DO
         *                            record now — they issue through the
         *                            expansion dispatch);
         *   ms_immediate / xfb_immediate: computed in mglDrawDispatch and
         *                            only !xfb && !ms draws are deferred
         *                            (ms even flushes pending batches
         *                            first).  primitive_type is still read
         *                            from the key as a defensive check.
         * uses_shader_draw_params IS deferred (single draws and, since
         * the op payload landed, multidraw sub-draws carry draw_id); the
         * op stream replays it correctly, but keep such batches out of
         * the all-ws-free flush — that path has no legacy fallback if
         * the per-draw params emit ever fails. */
        simple_in.is_patches = batch->path_is_patches ? 1u : 0u;
        simple_in.has_geometry_shader =
            (batch->path_has_geometry_shader ||
             batch->retained_geometry_program != NULL) ? 1u : 0u;
        simple_in.uses_shader_draw_params =
            batch->path_uses_shader_draw_params ? 1u : 0u;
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
