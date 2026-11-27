/*
 * test_batch_executor.c — contract for the plan consumer.
 *
 * The executor must have no policy: skip steps bypass restore/issue, the
 * first failure stops the walk, and the counters reflect exactly what ran.
 */

#include <GL/glcorearb.h> /* GL types via mgl_batch_planner.h */

#include "mgl_batch_executor.h"

#include <stdio.h>
#include <string.h>

static int failures;

#define CHECK(condition, message)                                     \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", message, __FILE__,  \
                    __LINE__);                                        \
            failures++;                                               \
        }                                                             \
    } while (0)

typedef struct {
    int restore_calls;
    int issue_calls;
    int count_calls;
    int fail_restore_at; /* step index, -1 = never */
    int fail_issue_at;
    char order[32];      /* 'r' restore, 'i' issue, 's' skip */
    int order_len;
} FakeCtx;

static int fake_restore(void *ctx, const MGLBatchPlanStep *step)
{
    FakeCtx *f = (FakeCtx *)ctx;
    f->restore_calls++;
    if (f->order_len < (int)sizeof(f->order) - 1) {
        f->order[f->order_len++] = 'r';
    }
    return (int)step->batch_index == f->fail_restore_at ? 0 : 1;
}

static int fake_issue(void *ctx, const MGLBatchPlanStep *step)
{
    FakeCtx *f = (FakeCtx *)ctx;
    f->issue_calls++;
    if (f->order_len < (int)sizeof(f->order) - 1) {
        f->order[f->order_len++] = 'i';
    }
    return (int)step->batch_index == f->fail_issue_at ? 0 : 1;
}

static void fake_count(void *ctx, const MGLBatchPlanStep *step, int result)
{
    FakeCtx *f = (FakeCtx *)ctx;
    (void)step;
    f->count_calls++;
    if (result == 0 && f->order_len < (int)sizeof(f->order) - 1) {
        f->order[f->order_len++] = 's';
    }
}

static void test_restore_then_issue(void)
{
    MGLBatchPlanStep steps[2];
    memset(steps, 0, sizeof(steps));
    steps[0].batch_index = 0;
    steps[0].path = 0;
    steps[0].restore = MGL_PLAN_RESTORE_NONE;
    steps[1].batch_index = 1;
    steps[1].path = 2;
    steps[1].restore = MGL_PLAN_RESTORE_FULL;

    MGLBatchPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.steps = steps;
    plan.step_count = 2;

    FakeCtx f;
    memset(&f, 0, sizeof(f));
    f.fail_restore_at = -1;
    f.fail_issue_at = -1;
    MGLBatchExecuteOps ops = {&f, fake_restore, fake_issue, fake_count};
    MGLBatchExecuteResult res;

    CHECK(mglBatchExecutePlan(&plan, &ops, &res) == 1, "plan completes");
    CHECK(res.executed == 2 && res.skipped == 0 && res.failed == 0,
          "two executed");
    CHECK(f.restore_calls == 2 && f.issue_calls == 2, "restore+issue each");
    CHECK(strcmp(f.order, "riri") == 0, "restore before issue per step");
}

static void test_skip_bypasses_ops(void)
{
    MGLBatchPlanStep steps[1];
    memset(steps, 0, sizeof(steps));
    steps[0].batch_index = 0;
    steps[0].restore = MGL_PLAN_RESTORE_SKIP;

    MGLBatchPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.steps = steps;
    plan.step_count = 1;

    FakeCtx f;
    memset(&f, 0, sizeof(f));
    f.fail_restore_at = -1;
    f.fail_issue_at = -1;
    MGLBatchExecuteOps ops = {&f, fake_restore, fake_issue, fake_count};
    MGLBatchExecuteResult res;

    CHECK(mglBatchExecutePlan(&plan, &ops, &res) == 1, "skip completes");
    CHECK(res.skipped == 1 && res.executed == 0, "skipped counted");
    CHECK(f.restore_calls == 0 && f.issue_calls == 0, "skip bypasses ops");
    CHECK(strcmp(f.order, "s") == 0, "count reported skip");
}

static void test_failures_stop(void)
{
    MGLBatchPlanStep steps[3];
    memset(steps, 0, sizeof(steps));
    for (int i = 0; i < 3; i++) {
        steps[i].batch_index = (uint32_t)i;
        steps[i].restore = MGL_PLAN_RESTORE_FULL;
    }
    MGLBatchPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.steps = steps;
    plan.step_count = 3;

    FakeCtx f;
    memset(&f, 0, sizeof(f));
    f.fail_restore_at = 1;
    f.fail_issue_at = -1;
    MGLBatchExecuteOps ops = {&f, fake_restore, fake_issue, fake_count};
    MGLBatchExecuteResult res;

    CHECK(mglBatchExecutePlan(&plan, &ops, &res) == 0, "restore failure aborts");
    CHECK(res.failed == 1 && res.executed == 1, "stopped at step 1");
    CHECK(f.restore_calls == 2 && f.issue_calls == 1, "no issue after failure");

    memset(&f, 0, sizeof(f));
    f.fail_restore_at = -1;
    f.fail_issue_at = 2;
    CHECK(mglBatchExecutePlan(&plan, &ops, &res) == 0, "issue failure aborts");
    CHECK(res.failed == 1 && res.executed == 2, "two steps completed before");
}

static void test_guards(void)
{
    MGLBatchPlan plan;
    memset(&plan, 0, sizeof(plan));
    MGLBatchExecuteOps ops;
    memset(&ops, 0, sizeof(ops));
    MGLBatchExecuteResult res;

    CHECK(mglBatchExecutePlan(NULL, &ops, &res) == 0, "NULL plan");
    CHECK(mglBatchExecutePlan(&plan, NULL, &res) == 0, "NULL ops");
    CHECK(mglBatchExecutePlan(&plan, &ops, NULL) == 0, "NULL result");
    CHECK(mglBatchExecutePlan(&plan, &ops, &res) == 0, "empty plan");

    MGLBatchPlanStep step;
    memset(&step, 0, sizeof(step));
    plan.steps = &step;
    plan.step_count = 1;
    CHECK(mglBatchExecutePlan(&plan, &ops, &res) == 0, "no issue op");
    CHECK(res.failed == 1, "missing issue is a failure");

    /* A plan of only NONE steps needs no restore callback. */
    ops.issue = fake_issue;
    FakeCtx f;
    memset(&f, 0, sizeof(f));
    f.fail_restore_at = -1;
    f.fail_issue_at = -1;
    ops.ctx = &f;
    step.restore = MGL_PLAN_RESTORE_NONE;
    CHECK(mglBatchExecutePlan(&plan, &ops, &res) == 1,
          "restoreless plan is valid");
    CHECK(res.executed == 1, "executed once");
}

int main(void)
{
    test_restore_then_issue();
    test_skip_bypasses_ops();
    test_failures_stop();
    test_guards();

    if (failures) {
        fprintf(stderr, "test_batch_executor: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_executor: ok\n");
    return 0;
}
