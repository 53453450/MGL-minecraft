/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * Unit tests for mgl_batch_select_path (O2.1). No Metal required.
 */

#include "mgl_batch_path.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails;

static void expect(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        g_fails++;
    }
}

static MGLBatchSelectInputs base_in(void)
{
    MGLBatchSelectInputs in;
    memset(&in, 0, sizeof(in));
    in.command_count = 4u;
    in.mdi_compatible = 1u;
    in.primitive_type = 0u;
    in.icb_os_supported = 1u;
    return in;
}

static void test_empty_and_mixed(void)
{
    MGLBatchSelectInputs in = {0};
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "null/empty→DIRECT");
    in = base_in();
    in.sampler_snapshots_mixed = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "mixed sampler→DIRECT");
}

static void test_cull_forces_direct(void)
{
    MGLBatchSelectInputs in = base_in();
    in.uses_cull_distance = 1u;
    in.stream_merged = 1u;
    in.enable_icb = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "cull_distance beats stream/ICB");
}

static void test_stream_merge(void)
{
    MGLBatchSelectInputs in = base_in();
    in.stream_merged = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_STREAM_MERGE,
           "stream_merged→STREAM_MERGE");
}

static void test_icb(void)
{
    MGLBatchSelectInputs in = base_in();
    in.enable_icb = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_ICB, "ICB when enabled");
    in.disable_icb = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_MDI,
           "DISABLE_ICB falls through to MDI");
    in = base_in();
    in.enable_icb = 1u;
    in.icb_os_supported = 0u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_MDI, "no OS ICB → MDI");
    in = base_in();
    in.enable_icb = 1u;
    in.has_dynamic_uniform_bindings = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_MDI,
           "dynamic UBO blocks ICB");
}

static void test_mdi_and_restart(void)
{
    MGLBatchSelectInputs in = base_in();
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_MDI, "default→MDI");
    in.command_count = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "below MDI min→DIRECT");
    in = base_in();
    in.polygon_mode_point = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "polygon point→DIRECT");
    in = base_in();
    in.uses_elements = 1u;
    in.primitive_restart = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "element restart→DIRECT");
    in = base_in();
    in.disable_mdi = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "DISABLE_MDI→DIRECT");
}

static void test_draw_params_forces_direct(void)
{
    MGLBatchSelectInputs in = base_in();
    in.uses_shader_draw_params = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "draw params beats MDI");
    in.enable_icb = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "draw params beats ICB");
    in.stream_merged = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_STREAM_MERGE,
           "stream merge outranks draw-params veto");
}

static void test_tessellation_forces_direct(void)
{
    /* GL_PATCHES batches run the tessellation host expansion at issue;
     * only the direct legacy path dispatches it (same constraint as GS).
     * key.primitive_type cannot express this — it maps patches to 0xFF
     * with every other emulated mode — so the flag is path_is_patches
     * surfaced as uses_tessellation. */
    MGLBatchSelectInputs in = base_in();
    in.uses_tessellation = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "tessellation beats MDI");
    in.enable_icb = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "tessellation beats ICB");
    in.stream_merged = 1u;
    expect(mgl_batch_select_path(&in) == MGL_BATCH_SELECT_DIRECT,
           "tessellation veto precedes stream merge (unreachable in "
           "practice: merge only accepts GL_TRIANGLES)");
}

static void test_fill_select_inputs(void)
{
    MGLBatchSelectInputs in;
    mgl_batch_fill_select_inputs_from_batch_flags(4, 1, 0, 1, 0, 0, 1, 1, 3u,
                                                  &in);
    if (in.command_count != 4u || !in.sampler_snapshots_mixed ||
        !in.has_dynamic_uniform_bindings || !in.mdi_compatible ||
        !in.uses_elements || in.primitive_type != 3u) {
        fprintf(stderr, "FAIL: fill_select_inputs\n");
        exit(1);
    }
}

int main(void)
{
    test_fill_select_inputs();
    test_empty_and_mixed();
    test_cull_forces_direct();
    test_stream_merge();
    test_draw_params_forces_direct();
    test_tessellation_forces_direct();
    test_icb();
    test_mdi_and_restart();
    if (g_fails) {
        fprintf(stderr, "test_batch_path: %d failure(s)\n", g_fails);
        return 1;
    }
    printf("test_batch_path: ok\n");
    return 0;
}
