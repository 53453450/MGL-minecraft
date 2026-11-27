/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_executor.h — consumes a MGLBatchPlan and does nothing else.
 *
 * This is the shape the flush loop is migrating to: the 20-callback
 * MGLBatchFlushLoopOps becomes three operations (restore / issue / count),
 * and every decision (path, restore kind, skip) is already in the plan.
 * The executor has no policy: it walks the steps, calls restore unless the
 * step is a same-key skip, then issues, and aborts on the first failure.
 *
 * v1 is not wired: no production caller builds a plan for it yet.
 */

#ifndef MGL_BATCH_EXECUTOR_H
#define MGL_BATCH_EXECUTOR_H

#include <stdint.h>

#include "mgl_batch_planner.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBatchExecuteOps {
    void *ctx;
    /* Apply the step's restore kind.  Optional: a plan whose steps are all
     * NONE/SKIP can leave it NULL.  Returns 0 on failure. */
    int (*restore)(void *ctx, const MGLBatchPlanStep *step);
    /* Issue the draw for the step's path.  Returns 0 on failure. */
    int (*issue)(void *ctx, const MGLBatchPlanStep *step);
    /* Optional accounting; result is 1 executed, 0 skipped, -1 failed. */
    void (*count)(void *ctx, const MGLBatchPlanStep *step, int result);
} MGLBatchExecuteOps;

typedef struct MGLBatchExecuteResult {
    uint32_t executed;
    uint32_t skipped;
    uint32_t failed;
} MGLBatchExecuteResult;

/* Walk the plan.  Same-key skip steps are counted and skipped without
 * calling restore/issue.  Returns 1 when every step completed (skips
 * included), 0 when the plan/ops are missing, the plan has no steps, or a
 * restore/issue failed (the loop stops at the failing step). */
int mglBatchExecutePlan(const MGLBatchPlan *plan,
                        const MGLBatchExecuteOps *ops,
                        MGLBatchExecuteResult *out);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_EXECUTOR_H */
