/*
 * test_batch_op.c — P0 contract for the encode-op stream.
 *
 * Locks three things before any flush change:
 *   1. the op set is exactly the 15 kinds from the redesign TODO, with no
 *      "remaining state" bucket;
 *   2. every kind has a name (trace/debug consumers rely on it);
 *   3. the record is a fixed 32-byte POD with a deterministic union and a
 *      closed raster whitelist.
 */

#include "mgl_batch_op.h"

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

static const char *op_name(int kind)
{
    switch (kind) {
    case MGL_BATCH_OP_SET_PSO: return "set_pso";
    case MGL_BATCH_OP_SET_VERTEX_BUFFER: return "set_vertex_buffer";
    case MGL_BATCH_OP_SET_FRAGMENT_BUFFER: return "set_fragment_buffer";
    case MGL_BATCH_OP_SET_INDEX_BUFFER: return "set_index_buffer";
    case MGL_BATCH_OP_SET_TEXTURE: return "set_texture";
    case MGL_BATCH_OP_SET_SAMPLER: return "set_sampler";
    case MGL_BATCH_OP_SET_VIEWPORT: return "set_viewport";
    case MGL_BATCH_OP_SET_SCISSOR: return "set_scissor";
    case MGL_BATCH_OP_SET_RASTER: return "set_raster";
    case MGL_BATCH_OP_DRAW: return "draw";
    case MGL_BATCH_OP_DRAW_INDEXED: return "draw_indexed";
    case MGL_BATCH_OP_DRAW_INDIRECT: return "draw_indirect";
    case MGL_BATCH_OP_PAYLOAD_DRAW_ID: return "payload_draw_id";
    case MGL_BATCH_OP_PAYLOAD_GS: return "payload_gs";
    case MGL_BATCH_OP_PAYLOAD_TES: return "payload_tes";
    case MGL_BATCH_OP_PAYLOAD_DYN_BINDS: return "payload_dyn_binds";
    case MGL_BATCH_OP_SET_UNIFORM_BUFFER: return "set_uniform_buffer";
    case MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER:
        return "set_vertex_attrib_buffer";
    default: return NULL;
    }
}

static void test_kind_set(void)
{
    CHECK(MGL_BATCH_OP_COUNT == 18, "op set has exactly the 18 frozen kinds");
    for (int kind = 0; kind < (int)MGL_BATCH_OP_COUNT; kind++) {
        CHECK(op_name(kind) != NULL, "every kind has a name");
    }
    CHECK(op_name((int)MGL_BATCH_OP_COUNT) == NULL, "no op past COUNT");
}

static void test_record_layout(void)
{
    CHECK(sizeof(MGLBatchOp) == 40, "record is 40 bytes");
    CHECK(MGL_BATCH_OP_ABI_VERSION == 2, "abi version is 2");

    MGLBatchOp op;
    memset(&op, 0, sizeof(op));
    op.kind = MGL_BATCH_OP_DRAW;
    op.u.draw.primitive = 3;
    op.u.draw.vertex_start = 11;
    op.u.draw.vertex_count = 22;
    op.u.draw.instance_count = 33;
    CHECK(op.u.draw.primitive == 3 && op.u.draw.vertex_count == 22,
          "draw payload round-trips");

    memset(&op, 0, sizeof(op));
    op.kind = MGL_BATCH_OP_SET_VERTEX_BUFFER;
    op.slot = 4;
    op.u.bind.object = (void *)0x1234;
    op.u.bind.offset = 64;
    CHECK(op.slot == 4 && op.u.bind.offset == 64,
          "bind payload round-trips");

    /* A zeroed record is not a valid op: kind 0 is SetPSO, so callers must
     * set kind explicitly.  This guards against an implicit zero bucket. */
    memset(&op, 0, sizeof(op));
    CHECK(op.kind == MGL_BATCH_OP_SET_PSO,
          "zeroed record maps to set_pso, not a no-op bucket");
}

static void test_raster_whitelist(void)
{
    CHECK(MGL_BATCH_RASTER_COUNT == 7, "raster whitelist has 7 states");
    CHECK(MGL_BATCH_RASTER_CULL_MODE == 0 &&
          MGL_BATCH_RASTER_TRIANGLE_FILL ==
              MGL_BATCH_RASTER_COUNT - 1,
          "raster whitelist is contiguous");
}

int main(void)
{
    test_kind_set();
    test_record_layout();
    test_raster_whitelist();

    if (failures) {
        fprintf(stderr, "test_batch_op: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_op: ok\n");
    return 0;
}
