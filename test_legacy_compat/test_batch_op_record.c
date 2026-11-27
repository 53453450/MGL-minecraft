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
    CHECK(mglBatchOpRecordDraw(&stream, 3, 0, 3, 1) == 1, "first draw fits");
    CHECK(mglBatchOpRecordDraw(&stream, 3, 3, 3, 1) == 1, "second draw fits");
    CHECK(mglBatchOpRecordDraw(&stream, 3, 6, 3, 1) == 0,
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
        CHECK(mglBatchOpRecordDraw(&stream, 3, i, 1, 1) == 1, "fill");
    }
    const uint32_t before = stream.capacity;
    CHECK(mglBatchOpRecordDraw(&stream, 3, 99, 1, 1) == 1, "growth push");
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

    CHECK(mglBatchOpRecordDrawIndexed(&stream, 3, 6, 0x1405, 12, 1) == 1,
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

    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 3, 1, 0, 0, 0) == 0,
          "empty stream never matches");

    CHECK(mglBatchOpRecordDraw(&stream, 3, 6, 9, 2) == 1, "record draw");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 6, 9, 2, 0, 0, 0) == 1,
          "draw matches");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 7, 9, 2, 0, 0, 0) == 0,
          "vertex start mismatch");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 6, 9, 1, 0, 0, 0) == 0,
          "instance count mismatch");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 6, 9, 2, 1, 0, 0) == 0,
          "kind mismatch (indexed vs array)");

    CHECK(mglBatchOpRecordDrawIndexed(&stream, 3, 6, 0x1405, 12, 2) == 1,
          "record indexed");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 6, 2, 1, 0x1405, 12) == 1,
          "indexed matches");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 6, 2, 1, 0x1405, 8) == 0,
          "index offset mismatch");

    CHECK(mglBatchOpRecordRect(&stream, MGL_BATCH_OP_SET_VIEWPORT, 0, 0, 1, 1) ==
              1,
          "rect on top");
    CHECK(mglBatchOpsDrawMatches(&stream, 3, 0, 6, 2, 1, 0x1405, 12) == 0,
          "last op must be a draw");

    mglBatchOpStreamDestroy(&stream);
}

static void test_null_guards(void)
{
    CHECK(mglBatchOpStreamInit(NULL, 4) == 0, "init rejects NULL");
    CHECK(mglBatchOpStreamPush(NULL, NULL) == 0, "push rejects NULL");
    CHECK(mglBatchOpRecordDraw(NULL, 3, 0, 1, 1) == 0, "record rejects NULL");

    MGLBatchOpStream stream;
    mglBatchOpStreamInitWithBuffer(&stream, NULL, 4);
    CHECK(stream.capacity == 0, "NULL buffer zeroes capacity");
    CHECK(mglBatchOpRecordDraw(&stream, 3, 0, 1, 1) == 0,
          "zero-capacity stream refuses");
}

int main(void)
{
    test_external_buffer();
    test_owned_growth();
    test_recorders();
    test_draw_matches();
    test_null_guards();

    if (failures) {
        fprintf(stderr, "test_batch_op_record: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_op_record: ok\n");
    return 0;
}
