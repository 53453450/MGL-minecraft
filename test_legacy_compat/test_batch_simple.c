/*
 * test_batch_simple.c — P0 contract for the simple-batch predicate.
 *
 * The first cut may only skip the replay workspace for batches that satisfy
 * every veto in the redesign TODO §2.3.  This test pins the predicate so a
 * later refactor cannot quietly widen "simple".
 */

#include "mgl_batch_path.h"
#include "mgl_batch_simple.h"
#include "mgl_draw_mode.h"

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

static MGLBatchSimpleInputs simple_base(void)
{
    MGLBatchSimpleInputs in;
    memset(&in, 0, sizeof(in));
    in.draw_defer_enabled = 1;
    in.path = (uint8_t)MGL_BATCH_SELECT_DIRECT;
    return in;
}

static void test_simple_when_all_hold(void)
{
    MGLBatchSimpleInputs in = simple_base();
    CHECK(mglBatchIsSimple(&in) == 1,
          "all conditions hold -> simple");
}

static void test_each_veto_blocks_simple(void)
{
    MGLBatchSimpleInputs in = simple_base();
    in.draw_defer_enabled = 0;
    CHECK(mglBatchIsSimple(&in) == 0, "defer off is never simple");

    in = simple_base();
    in.is_patches = 1;
    CHECK(mglBatchIsSimple(&in) == 0, "GL_PATCHES/TES is never simple");

    in = simple_base();
    in.has_geometry_shader = 1;
    CHECK(mglBatchIsSimple(&in) == 0, "GS expansion is never simple");

    in = simple_base();
    in.uses_shader_draw_params = 1;
    CHECK(mglBatchIsSimple(&in) == 0, "gl_DrawID is never simple");

    in = simple_base();
    in.ms_immediate = 1;
    CHECK(mglBatchIsSimple(&in) == 0, "emulated MSAA is never simple");

    in = simple_base();
    in.xfb_immediate = 1;
    CHECK(mglBatchIsSimple(&in) == 0, "VS-only XFB is never simple");

    in = simple_base();
    in.path = (uint8_t)MGL_BATCH_SELECT_MDI;
    CHECK(mglBatchIsSimple(&in) == 0, "MDI stays on the legacy path");
    in.path = (uint8_t)MGL_BATCH_SELECT_STREAM_MERGE;
    CHECK(mglBatchIsSimple(&in) == 0, "stream-merge stays on the legacy path");
    in.path = (uint8_t)MGL_BATCH_SELECT_ICB;
    CHECK(mglBatchIsSimple(&in) == 0, "ICB stays on the legacy path");
}

static void test_invalid_inputs(void)
{
    CHECK(mglBatchIsSimple(NULL) == 0, "NULL is never simple");

    MGLBatchSimpleInputs in = simple_base();
    in.path = 0xFFu;
    CHECK(mglBatchIsSimple(&in) == 0, "unknown path is never simple");

    MGLBatchSimpleInputs zero;
    memset(&zero, 0, sizeof(zero));
    CHECK(mglBatchIsSimple(&zero) == 0, "zeroed inputs are never simple");
}

static void test_fully_culled_predicate(void)
{
    /* Cull disabled: never culled, whatever the mode. */
    CHECK(mglBatchSimpleFullyCulled(0, GL_FRONT_AND_BACK, GL_TRIANGLES) == 0,
          "cull off is never fully culled");

    /* Cull enabled but not front+back: both faces still rasterize. */
    CHECK(mglBatchSimpleFullyCulled(1, GL_BACK, GL_TRIANGLES) == 0,
          "GL_BACK keeps front faces");
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT, GL_TRIANGLES) == 0,
          "GL_FRONT keeps back faces");

    /* Front+back only culls polygon producers; points/lines survive. */
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT_AND_BACK, GL_POINTS) == 0,
          "points are not culled by face culling");
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT_AND_BACK, GL_LINES) == 0,
          "lines are not culled by face culling");

    /* Polygon-producing modes under front+back culling are skipped. */
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT_AND_BACK, GL_TRIANGLES) == 1,
          "triangles fully culled");
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT_AND_BACK, GL_TRIANGLE_STRIP) == 1,
          "triangle strip fully culled");
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT_AND_BACK, GL_TRIANGLE_FAN) == 1,
          "triangle fan fully culled");
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT_AND_BACK, GL_QUADS) == 1,
          "quads fully culled");

    /* Adjacency modes rasterize polygons through a different assembly
     * path; mglRenderDrawModeProducesPolygons does not claim them, so
     * the predicate must not report them culled. */
    CHECK(mglBatchSimpleFullyCulled(1, GL_FRONT_AND_BACK,
                                    GL_TRIANGLES_ADJACENCY) == 0,
          "adjacency is not claimed polygon-producing");
}

static MGLBatchWsFreeInputs wsfree_base(void)
{
    MGLBatchWsFreeInputs in;
    memset(&in, 0, sizeof(in));
    in.ops_eligible = 1;
    in.has_ops = 1;
    in.ops_count = 4;
    return in;
}

static void test_wsfree_shape(void)
{
    MGLBatchWsFreeInputs in = wsfree_base();
    CHECK(mglBatchWsFreeShapeOk(&in) == 1, "live op stream -> ws-free ok");
    CHECK(mglBatchWsFreeShapeOk(NULL) == 0, "NULL inputs rejected");

    in = wsfree_base();
    in.ops_eligible = 0;
    CHECK(mglBatchWsFreeShapeOk(&in) == 0, "ops_eligible=0 rejected");

    in = wsfree_base();
    in.has_ops = 0;
    CHECK(mglBatchWsFreeShapeOk(&in) == 0, "missing op storage rejected");

    in = wsfree_base();
    in.ops_count = 0;
    CHECK(mglBatchWsFreeShapeOk(&in) == 0, "empty op stream rejected");

    in = wsfree_base();
    in.uses_cull_distance = 1;
    CHECK(mglBatchWsFreeShapeOk(&in) == 0,
          "cull-distance path rejected (separate encode path)");
}

int main(void)
{
    test_simple_when_all_hold();
    test_each_veto_blocks_simple();
    test_invalid_inputs();
    test_fully_culled_predicate();
    test_wsfree_shape();

    if (failures) {
        fprintf(stderr, "test_batch_simple: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_simple: ok\n");
    return 0;
}
