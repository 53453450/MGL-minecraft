/*
 * test_batch_planner.c — contract for the decision layer.
 *
 * The planner must be conservative: a batch it cannot classify is planned
 * as a full legacy restore, and ICB is never selected without a device
 * probe.  These cases pin path selection, restore kind and the all-simple
 * summary that P1 will use to skip the replay workspace.
 */

#include <GL/glcorearb.h> /* GL types consumed by draw_command.h */

#include "mgl_batch_planner.h"
#include "mgl_batch_path.h"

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

static MGLDrawBatch direct_batch(void)
{
    MGLDrawBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.command_count = 1;
    batch.uses_elements = false;
    return batch;
}

static MGLBatchPlanInputs defaults(void)
{
    MGLBatchPlanInputs in;
    memset(&in, 0, sizeof(in));
    in.draw_defer_enabled = 1;
    return in;
}

static void test_all_simple(void)
{
    MGLDrawBatch batches[2] = {direct_batch(), direct_batch()};
    MGLBatchPlanStep steps[2];
    MGLBatchPlan plan;
    MGLBatchPlanInputs in = defaults();

    CHECK(mglBatchPlanFlush(batches, 2, &in, steps, 2, &plan) == 1, "plan");
    CHECK(plan.step_count == 2, "two steps");
    CHECK(plan.all_simple == 1, "all simple");
    CHECK(plan.needs_replay_workspace == 0, "no workspace needed");
    for (int i = 0; i < 2; i++) {
        CHECK(steps[i].batch_index == (uint32_t)i, "index");
        CHECK(steps[i].path == MGL_BATCH_SELECT_DIRECT, "DIRECT path");
        CHECK(steps[i].restore == MGL_PLAN_RESTORE_NONE, "no restore");
        CHECK(steps[i].domain_mask == 0, "no domain");
        CHECK(steps[i].pipeline_state == NULL, "pipeline resolved later");
    }
}

static void test_stream_merge_is_full_restore(void)
{
    MGLDrawBatch batch = direct_batch();
    batch.stream_merged = true;
    MGLBatchPlanStep steps[1];
    MGLBatchPlan plan;
    MGLBatchPlanInputs in = defaults();

    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_STREAM_MERGE, "stream path");
    CHECK(steps[0].restore == MGL_PLAN_RESTORE_FULL, "full restore");
    CHECK(steps[0].domain_mask == MGL_PLAN_DOMAIN_ALL, "all domains");
    CHECK(plan.all_simple == 0 && plan.needs_replay_workspace == 1,
          "workspace needed");
}

static void test_gs_and_dynamic_force_restore(void)
{
    MGLBatchPlanStep steps[1];
    MGLBatchPlan plan;
    MGLBatchPlanInputs in = defaults();

    MGLDrawBatch batch = direct_batch();
    batch.retained_geometry_program = (void *)0x1;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_DIRECT, "GS keeps DIRECT path");
    CHECK(steps[0].restore == MGL_PLAN_RESTORE_FULL, "GS needs restore");

    batch = direct_batch();
    batch.has_dynamic_uniform_bindings = true;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].restore == MGL_PLAN_RESTORE_FULL, "dynamic UBO restore");
}

static void test_mdi_and_icb(void)
{
    MGLBatchPlanStep steps[1];
    MGLBatchPlan plan;
    MGLBatchPlanInputs in = defaults();

    MGLDrawBatch batch = direct_batch();
    batch.command_count = 2;
    batch.mdi_compatible = true;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_MDI, "MDI selected");
    CHECK(steps[0].restore == MGL_PLAN_RESTORE_FULL, "MDI restores");

    in.disable_mdi = 1;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_DIRECT, "MDI disabled -> DIRECT");

    /* ICB never wins without a device probe, even when enabled. */
    in = defaults();
    in.icb_enable = 1;
    batch = direct_batch();
    batch.command_count = 2;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path != MGL_BATCH_SELECT_ICB, "ICB stays out");

    /* With the caller asserting OS support and a known primitive type, ICB
     * is selectable — the probe is an input, not a planner guess. */
    in.icb_os_supported = 1;
    batch.key.primitive_type = 6; /* non-0xFF */
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_ICB, "ICB selected");
}

static void test_recorded_path_inputs(void)
{
    MGLBatchPlanStep steps[1];
    MGLBatchPlan plan;
    MGLBatchPlanInputs in = defaults();

    /* polygon_mode_point vetoes MDI exactly like the scheduler. */
    MGLDrawBatch batch = direct_batch();
    batch.command_count = 2;
    batch.mdi_compatible = true;
    batch.path_polygon_mode_point = 1;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_DIRECT, "poly point -> DIRECT");

    /* primitive_restart on an element batch vetoes MDI the same way. */
    batch = direct_batch();
    batch.command_count = 2;
    batch.mdi_compatible = true;
    batch.uses_elements = true;
    batch.path_primitive_restart = 1;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_DIRECT, "restart -> DIRECT");

    /* cull distance forces DIRECT before stream merge, matching select_path
     * order. */
    batch = direct_batch();
    batch.stream_merged = true;
    batch.path_uses_cull_distance = 1;
    CHECK(mglBatchPlanFlush(&batch, 1, &in, steps, 1, &plan) == 1, "plan");
    CHECK(steps[0].path == MGL_BATCH_SELECT_DIRECT, "cull distance -> DIRECT");
}

static void test_mixed_and_guards(void)
{
    MGLDrawBatch batches[2] = {direct_batch(), direct_batch()};
    batches[1].stream_merged = true;
    MGLBatchPlanStep steps[2];
    MGLBatchPlan plan;
    MGLBatchPlanInputs in = defaults();

    CHECK(mglBatchPlanFlush(batches, 2, &in, steps, 2, &plan) == 1, "plan");
    CHECK(plan.all_simple == 0, "mixed is not all simple");
    CHECK(plan.needs_replay_workspace == 1, "mixed needs workspace");
    CHECK(steps[0].restore == MGL_PLAN_RESTORE_NONE, "simple step first");
    CHECK(steps[1].restore == MGL_PLAN_RESTORE_FULL, "legacy step second");

    CHECK(mglBatchPlanFlush(batches, 2, &in, steps, 1, &plan) == 0,
          "capacity guard");
    CHECK(mglBatchPlanFlush(NULL, 2, &in, steps, 2, &plan) == 0, "NULL batches");
    CHECK(mglBatchPlanFlush(batches, 2, NULL, steps, 2, &plan) == 0,
          "NULL inputs");
    CHECK(mglBatchPlanFlush(batches, 2, &in, NULL, 2, &plan) == 0,
          "NULL steps");
    CHECK(mglBatchPlanFlush(batches, 2, &in, steps, 2, NULL) == 0,
          "NULL plan");
    CHECK(mglBatchPlanFlush(batches, 0, &in, steps, 2, &plan) == 0,
          "empty flush");
}

int main(void)
{
    test_all_simple();
    test_stream_merge_is_full_restore();
    test_gs_and_dynamic_force_restore();
    test_mdi_and_icb();
    test_recorded_path_inputs();
    test_mixed_and_guards();

    if (failures) {
        fprintf(stderr, "test_batch_planner: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_planner: ok\n");
    return 0;
}
