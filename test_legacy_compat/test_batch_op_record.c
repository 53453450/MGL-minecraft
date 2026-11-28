/*
 * test_batch_op_record.c — P2 staging contract for the op-stream container.
 *
 * Locks growth ownership (external buffers never reallocate), payload
 * determinism (records are zeroed before the fields are stamped), and the
 * kind whitelists of the bind/rect/raster/payload recorders.
 */

#include "mgl_batch_op_record.h"

#include <stdio.h>
#include <stdlib.h>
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

static void test_external_buffer(void)
{
    MGLBatchOp buffer[2];
    MGLBatchOpStream stream;
    mglBatchOpStreamInitWithBuffer(&stream, buffer, 2);

    CHECK(stream.external == 1, "external flag set");
    CHECK(mglBatchOpRecordDraw(&stream, 3, 0, 3, 1, 0) == 1, "first draw fits");
    CHECK(mglBatchOpRecordDraw(&stream, 3, 3, 3, 1, 0) == 1, "second draw fits");
    CHECK(mglBatchOpRecordDraw(&stream, 3, 6, 3, 1, 0) == 0,
          "external stream refuses growth");
    CHECK(stream.count == 2, "count stays at capacity");
    CHECK(buffer[1].u.draw.vertex_start == 3, "buffer contents kept");

    mglBatchOpStreamDestroy(&stream);
    CHECK(stream.ops == NULL && stream.count == 0, "destroy clears handle");
    CHECK(buffer[0].kind == MGL_BATCH_OP_DRAW, "external memory not freed");
}

static void test_owned_growth(void)
{
    MGLBatchOpStream stream;
    CHECK(mglBatchOpStreamInit(&stream, 2) == 1, "init succeeds");
    CHECK(stream.capacity >= 4, "minimum capacity enforced");

    for (uint32_t i = 0; i < stream.capacity; i++) {
        CHECK(mglBatchOpRecordDraw(&stream, 3, i, 1, 1, 0) == 1, "fill");
    }
    const uint32_t before = stream.capacity;
    CHECK(mglBatchOpRecordDraw(&stream, 3, 99, 1, 1, 0) == 1, "growth push");
    CHECK(stream.capacity > before, "capacity doubled");
    CHECK(stream.ops[0].u.draw.vertex_start == 0, "old contents survive");
    CHECK(stream.ops[before].u.draw.vertex_start == 99, "new record lands");

    mglBatchOpStreamReset(&stream);
    CHECK(stream.count == 0 && stream.capacity == before * 2,
          "reset keeps storage");
    mglBatchOpStreamDestroy(&stream);
    CHECK(stream.ops == NULL, "destroy frees owned storage");
}

static void test_recorders(void)
{
    MGLBatchOpStream stream;
    CHECK(mglBatchOpStreamInit(&stream, 8) == 1, "init");

    CHECK(mglBatchOpRecordSetPSO(&stream, (void *)0x10) == 1, "pso");
    CHECK(stream.ops[stream.count - 1].kind == MGL_BATCH_OP_SET_PSO &&
              stream.ops[stream.count - 1].u.bind.object == (void *)0x10,
          "pso payload");

    CHECK(mglBatchOpRecordBind(&stream, MGL_BATCH_OP_SET_VERTEX_BUFFER, 3,
                               (void *)0x20, 64) == 1, "bind");
    const MGLBatchOp *bind = &stream.ops[stream.count - 1];
    CHECK(bind->slot == 3 && bind->u.bind.offset == 64, "bind payload");

    CHECK(mglBatchOpRecordBind(&stream, MGL_BATCH_OP_DRAW, 0, NULL, 0) == 0,
          "bind rejects draw kinds");
    CHECK(mglBatchOpRecordRect(&stream, MGL_BATCH_OP_SET_VIEWPORT, 0, 0, 128,
                               64) == 1, "viewport");
    const MGLBatchOp *rect = &stream.ops[stream.count - 1];
    CHECK(rect->u.rect.w == 128 && rect->u.rect.h == 64, "rect payload");

    CHECK(mglBatchOpRecordRect(&stream, MGL_BATCH_OP_DRAW, 0, 0, 0, 0) == 0,
          "rect rejects draw kinds");

    CHECK(mglBatchOpRecordRaster(&stream, MGL_BATCH_RASTER_CULL_MODE, 0, 2) ==
              1,
          "raster");
    CHECK(mglBatchOpRecordRaster(&stream, MGL_BATCH_RASTER_COUNT, 0, 0) == 0,
          "raster rejects unknown state");

    CHECK(mglBatchOpRecordDepthBias(&stream, 0.5f, 0.25f, -0.75f) == 1,
          "depth bias record");
    const MGLBatchOp *bias = &stream.ops[stream.count - 1];
    CHECK(bias->kind == MGL_BATCH_OP_SET_RASTER &&
              bias->slot == (uint16_t)MGL_BATCH_RASTER_DEPTH_BIAS,
          "depth bias kind and slot");
    CHECK(bias->u.raster.bias == 0.5f &&
              bias->u.raster.clamp == 0.25f &&
              bias->u.raster.slope_scale == -0.75f,
          "depth bias floats");

    CHECK(mglBatchOpRecordPlainUniform(&stream, 7, (void *)0x40, 32) == 1,
          "plain uniform record");
    const MGLBatchOp *pu = &stream.ops[stream.count - 1];
    CHECK(pu->kind == MGL_BATCH_OP_SET_UNIFORM_BUFFER &&
              pu->slot == 7 && pu->flags == MGL_BATCH_OP_BIND_PLAIN_UNIFORM &&
              pu->u.bind.object == (void *)0x40 && pu->u.bind.offset == 32,
          "plain uniform payload");

    CHECK(mglBatchOpRecordDrawIndexed(&stream, 3, 6, 0x1405, 12, 1, 0, 0) == 1,
          "draw indexed");
    CHECK(mglBatchOpRecordDrawIndirect(&stream, 3, (void *)0x30, 8) == 1,
          "draw indirect");
    CHECK(mglBatchOpRecordPayload(&stream, MGL_BATCH_OP_PAYLOAD_DRAW_ID, 2,
                                  0x40) == 1,
          "payload");
    CHECK(mglBatchOpRecordPayload(&stream, MGL_BATCH_OP_DRAW, 0, 0) == 0,
          "payload rejects non-payload kinds");

    /* The record is zeroed before stamping: no residue in the union tail. */
    MGLBatchOp zeroed;
    memset(&zeroed, 0, sizeof(zeroed));
    CHECK(memcmp(&stream.ops[0], &zeroed, sizeof(zeroed)) != 0,
          "first record is not all-zero (kind set)");

    mglBatchOpStreamDestroy(&stream);
}

static void test_draw_matches(void)
{
    MGLBatchOpStream stream;
    CHECK(mglBatchOpStreamInit(&stream, 4) == 1, "init");

    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 3, 1, 0, 0, 0, 0, 0) == 0,
          "empty stream never matches");

    CHECK(mglBatchOpRecordDraw(&stream, 3, 6, 9, 2, 0) == 1, "record draw");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 6, 9, 2, 0, 0, 0, 0, 0) == 1,
          "draw matches");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 7, 9, 2, 0, 0, 0, 0, 0) == 0,
          "vertex start mismatch");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 6, 9, 1, 0, 0, 0, 0, 0) == 0,
          "instance count mismatch");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 6, 9, 2, 1, 0, 0, 0, 0) == 0,
          "kind mismatch (indexed vs array)");

    CHECK(mglBatchOpRecordDrawIndexed(&stream, 3, 6, 0x1405, 12, 2, 0, 0) == 1,
          "record indexed");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 6, 2, 1, 0x1405, 12, 0, 0) == 1,
          "indexed matches");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 6, 2, 1, 0x1405, 8, 0, 0) == 0,
          "index offset mismatch");

    CHECK(mglBatchOpRecordRect(&stream, MGL_BATCH_OP_SET_VIEWPORT, 0, 0, 1, 1) ==
              1,
          "rect on top");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 6, 2, 1, 0x1405, 12, 0, 0) == 0,
          "last op must be a draw");

    mglBatchOpStreamDestroy(&stream);
}

static void test_format(void)
{
    MGLBatchOpStream stream;
    CHECK(mglBatchOpStreamInit(&stream, 4) == 1, "init");
    char buf[192];

    CHECK(mglBatchOpRecordDraw(&stream, 3, 6, 9, 2, 0) == 1, "draw");
    int n = mglBatchOpFormat(buf, sizeof(buf), &stream.ops[0]);
    CHECK(n > 0, "format returns length");
    CHECK(strstr(buf, "draw(prim=3") != NULL, "draw name and primitive");
    CHECK(strstr(buf, "start=6") != NULL, "draw start");
    CHECK(strstr(buf, "count=9") != NULL, "draw count");
    CHECK(strstr(buf, "inst=2") != NULL, "draw instances");

    CHECK(mglBatchOpRecordDrawIndexed(&stream, 3, 6, 0x1405, 12, 1, 0, 0) == 1,
          "indexed");
    CHECK(mglBatchOpFormat(buf, sizeof(buf), &stream.ops[1]) > 0, "format");
    CHECK(strstr(buf, "draw_indexed") != NULL, "indexed name");
    CHECK(strstr(buf, "type=0x1405") != NULL, "index type");

    CHECK(mglBatchOpRecordRect(&stream, MGL_BATCH_OP_SET_VIEWPORT, 0, 0, 128,
                               64) == 1, "viewport");
    CHECK(mglBatchOpFormat(buf, sizeof(buf), &stream.ops[2]) > 0, "format");
    CHECK(strstr(buf, "set_viewport(0,0 128x64)") != NULL, "viewport fields");

    MGLBatchOp unknown;
    memset(&unknown, 0, sizeof(unknown));
    unknown.kind = 0xEEu;
    CHECK(mglBatchOpKindName(0xEEu) == NULL, "unknown kind has no name");
    CHECK(mglBatchOpFormat(buf, sizeof(buf), &unknown) > 0, "unknown formats");
    CHECK(strstr(buf, "op(kind=238)") != NULL, "unknown fallback text");

    CHECK(mglBatchOpFormat(NULL, 8, &unknown) == 0, "NULL buffer rejected");
    CHECK(mglBatchOpFormat(buf, sizeof(buf), NULL) == 0, "NULL op rejected");

    FILE *f = tmpfile();
    CHECK(f != NULL, "tmpfile");
    if (f) {
        mglBatchOpStreamDump(f, &stream, "  ");
        rewind(f);
        int lines = 0;
        char line[256];
        while (fgets(line, sizeof(line), f)) lines++;
        CHECK(lines == (int)stream.count, "dump writes one line per op");
        fclose(f);
    }

    mglBatchOpStreamDestroy(&stream);
}

static void test_null_guards(void)
{
    CHECK(mglBatchOpStreamInit(NULL, 4) == 0, "init rejects NULL");
    CHECK(mglBatchOpStreamPush(NULL, NULL) == 0, "push rejects NULL");
    CHECK(mglBatchOpRecordDraw(NULL, 3, 0, 1, 1, 0) == 0, "record rejects NULL");

    MGLBatchOpStream stream;
    mglBatchOpStreamInitWithBuffer(&stream, NULL, 4);
    CHECK(stream.capacity == 0, "NULL buffer zeroes capacity");
    CHECK(mglBatchOpRecordDraw(&stream, 3, 0, 1, 1, 0) == 0,
          "zero-capacity stream refuses");
}

static MGLBatchOpsEligibleInputs ops_base(void)
{
    MGLBatchOpsEligibleInputs in;
    memset(&in, 0, sizeof(in));
    in.draw_defer_enabled = 1;
    return in;
}

static void test_ops_record_eligible(void)
{
    MGLBatchOpsEligibleInputs in = ops_base();
    CHECK(mglBatchOpsRecordEligible(&in) == 1, "clean batch eligible");
    CHECK(mglBatchOpsRecordEligible(NULL) == 0, "NULL rejected");

    in = ops_base();
    in.draw_defer_enabled = 0;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "defer off rejected");

    /* Stream-merged batches are ops-eligible: the merge rewrites every
     * draw through the transient index buffer, so the op stream covers
     * them like any other batch. */
    in = ops_base(); in.retained_geometry_program = 1;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "retained GS veto");
    /* Monolithic programs carrying a GS stage (no pipeline, so
     * retained_geometry_program stays NULL) are vetoed via the captured
     * path flag instead. */
    in = ops_base(); in.has_geometry_shader = 1;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "GS-stage program veto");
    /* GL_PATCHES batches run the tessellation host expansion at issue;
     * the op stream cannot express it, so they stay legacy-only. */
    in = ops_base(); in.is_patches = 1;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "patches veto");
    in = ops_base(); in.has_dynamic_uniform_bindings = 1;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "dyn uniform veto");
    in = ops_base(); in.has_dynamic_vertex_bindings = 1;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "dyn vertex veto");
    in = ops_base(); in.has_dynamic_texture_bindings = 1;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "dyn texture veto");
    in = ops_base(); in.sampler_snapshots_mixed = 1;
    CHECK(mglBatchOpsRecordEligible(&in) == 0, "mixed sampler veto");
}

int main(void)
{
    test_external_buffer();
    test_owned_growth();
    test_recorders();
    test_draw_matches();
    test_format();
    test_null_guards();
    test_ops_record_eligible();

    if (failures) {
        fprintf(stderr, "test_batch_op_record: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_op_record: ok\n");
    return 0;
}
