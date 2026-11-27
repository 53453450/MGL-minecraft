/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_executor.c — see mgl_batch_executor.h.
 */

#include <GL/glcorearb.h> /* GL types via mgl_batch_planner.h */

#include "mgl_batch_executor.h"

int mglBatchExecutePlan(const MGLBatchPlan *plan,
                        const MGLBatchExecuteOps *ops,
                        MGLBatchExecuteResult *out)
{
    if (!plan || !ops || !out) {
        return 0;
    }
    out->executed = 0;
    out->skipped = 0;
    out->failed = 0;
    if (!plan->steps || plan->step_count == 0u) {
        return 0;
    }

    for (uint32_t i = 0; i < plan->step_count; i++) {
        const MGLBatchPlanStep *step = &plan->steps[i];
        if (step->restore == MGL_PLAN_RESTORE_SKIP) {
            out->skipped++;
            if (ops->count) {
                ops->count(ops->ctx, step, 0);
            }
            continue;
        }
        if (ops->restore && !ops->restore(ops->ctx, step)) {
            out->failed++;
            if (ops->count) {
                ops->count(ops->ctx, step, -1);
            }
            return 0;
        }
        if (!ops->issue || !ops->issue(ops->ctx, step)) {
            out->failed++;
            if (ops->count) {
                ops->count(ops->ctx, step, -1);
            }
            return 0;
        }
        out->executed++;
        if (ops->count) {
            ops->count(ops->ctx, step, 1);
        }
    }
    return 1;
}
