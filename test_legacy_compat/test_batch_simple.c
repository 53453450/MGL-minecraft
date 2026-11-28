/*
 * test_batch_simple.c — unit tests for pure batch predicates
 * (mglBatchSimpleFullyCulled and mglBatchOpStreamShapeOk).
 */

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

static MGLBatchOpStreamShapeInputs op_stream_shape_base(void)
{
    MGLBatchOpStreamShapeInputs in;
    memset(&in, 0, sizeof(in));
    in.ops_eligible = 1;
    in.has_ops = 1;
    in.ops_count = 4;
    return in;
}

static void test_op_stream_shape(void)
{
    MGLBatchOpStreamShapeInputs in = op_stream_shape_base();
    CHECK(mglBatchOpStreamShapeOk(&in) == 1, "live op stream -> eligible");
    CHECK(mglBatchOpStreamShapeOk(NULL) == 0, "NULL inputs rejected");

    in = op_stream_shape_base();
    in.ops_eligible = 0;
    CHECK(mglBatchOpStreamShapeOk(&in) == 0, "ops_eligible=0 rejected");

    in = op_stream_shape_base();
    in.has_ops = 0;
    CHECK(mglBatchOpStreamShapeOk(&in) == 0, "missing op storage rejected");

    in = op_stream_shape_base();
    in.ops_count = 0;
    CHECK(mglBatchOpStreamShapeOk(&in) == 0, "empty op stream rejected");
}

int main(void)
{
    test_fully_culled_predicate();
    test_op_stream_shape();

    if (failures) {
        fprintf(stderr, "test_batch_simple: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_simple: ok\n");
    return 0;
}
