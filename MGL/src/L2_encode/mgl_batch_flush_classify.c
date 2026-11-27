/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_flush_classify.c — see mgl_batch_flush_classify.h.
 */

#include <GL/glcorearb.h> /* GL types consumed by draw_command.h */

#include "mgl_batch_flush_classify.h"

#include "mgl_batch_path.h"
#include "mgl_batch_planner.h"
#include "mgl_env_flag.h"
#include "mgl_env_flags.h"

/* The flush classifier is a thin read-only view over the planner: path
 * selection (DIRECT / MDI / ICB / stream-merge) and the simple predicate
 * live in exactly one place, so the all_simple gate cannot drift from what
 * the executor would actually do.  Capability probes (ICB OS support, MDI
 * kill switch) are resolved here because the planner stays pure. */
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

    static MGLBatchPlanStep s_steps[MGL_MAX_BATCHES];
    if (count > (uint32_t)MGL_MAX_BATCHES) {
        /* Defensive: the command buffer caps batches at MGL_MAX_BATCHES, so
         * this cannot happen; fail closed by reporting everything legacy. */
        out->legacy_batches = count;
        return;
    }

    MGLBatchIcbConfig icb = mgl_batch_icb_config();
    MGLBatchPlanInputs plan_in;
    plan_in.draw_defer_enabled = in ? in->draw_defer_enabled : 0u;
    plan_in.disable_mdi = mglEnvFlagIsEnabled(MGL_ENV_DISABLE_MDI) ? 1u : 0u;
    plan_in.icb_enable = icb.enable;
    plan_in.icb_disable = icb.disable;
    plan_in.icb_os_supported = 0u;
    if (__builtin_available(macOS 10.14, *)) {
        plan_in.icb_os_supported = 1u;
    }
    plan_in.skip_enabled = 0u;

    MGLBatchPlan plan;
    if (!mglBatchPlanFlush(batches, count, &plan_in, s_steps,
                           (uint32_t)MGL_MAX_BATCHES, &plan)) {
        out->legacy_batches = count;
        return;
    }

    for (uint32_t i = 0; i < plan.step_count; i++) {
        if (plan.steps[i].restore == MGL_PLAN_RESTORE_NONE) {
            out->simple_batches++;
        } else {
            out->legacy_batches++;
        }
    }
    out->all_simple = plan.all_simple;
}
