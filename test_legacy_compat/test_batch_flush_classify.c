/*
 * test_batch_flush_classify.c — P1 staging contract.
 *
 * The classifier is read-only evidence for how often a flush could skip the
 * replay workspace.  It must be strict: any batch that is not provably simple
 * counts as legacy, because the counters gate a future behaviour switch.
 */

#include <GL/glcorearb.h> /* GL types consumed by draw_command.h */

#include "mgl_batch_flush_classify.h"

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
    return batch;
}

static MGLBatchFlushClassifyInputs ok_inputs(void)
{
    MGLBatchFlushClassifyInputs in;
    memset(&in, 0, sizeof(in));
    in.draw_defer_enabled = 1;
    return in;
}

static MGLBatchFlushClassifyResult classify(const MGLDrawBatch *batches,
                                            uint32_t count,
                                            const MGLBatchFlushClassifyInputs *in)
{
    MGLBatchFlushClassifyResult out;
    memset(&out, 0, sizeof(out));
    mglBatchFlushClassify(batches, count, in, &out);
    return out;
}

static void test_empty_and_null(void)
{
    MGLBatchFlushClassifyInputs in = ok_inputs();
    MGLDrawBatch batch = direct_batch();

    MGLBatchFlushClassifyResult out = classify(NULL, 0, &in);
    CHECK(out.simple_batches == 0 && out.legacy_batches == 0 &&
              out.all_simple == 0,
          "NULL array is empty");

    out = classify(&batch, 0, &in);
    CHECK(out.all_simple == 0, "zero batches is not all-simple");
}

static void test_all_direct(void)
{
    MGLBatchFlushClassifyInputs in = ok_inputs();
    MGLDrawBatch batches[3] = {direct_batch(), direct_batch(), direct_batch()};

    MGLBatchFlushClassifyResult out = classify(batches, 3, &in);
    CHECK(out.simple_batches == 3, "three direct batches are simple");
    CHECK(out.legacy_batches == 0, "no legacy batch");
    CHECK(out.all_simple == 1, "all-simple flag is set");
}

static void test_each_legacy_reason(void)
{
    MGLBatchFlushClassifyInputs in = ok_inputs();
    MGLDrawBatch batch = direct_batch();
    MGLBatchFlushClassifyResult out;

    batch.stream_merged = true;
    out = classify(&batch, 1, &in);
    CHECK(out.legacy_batches == 1 && out.all_simple == 0,
          "stream-merged is legacy");

    batch = direct_batch();
    batch.has_dynamic_uniform_bindings = true;
    out = classify(&batch, 1, &in);
    CHECK(out.legacy_batches == 1, "dynamic UBO is legacy");

    batch = direct_batch();
    batch.has_dynamic_vertex_bindings = true;
    out = classify(&batch, 1, &in);
    CHECK(out.legacy_batches == 1, "dynamic vertex binding is legacy");

    batch = direct_batch();
    batch.has_dynamic_texture_bindings = true;
    out = classify(&batch, 1, &in);
    CHECK(out.legacy_batches == 1, "dynamic texture binding is legacy");

    batch = direct_batch();
    batch.sampler_snapshots_mixed = true;
    out = classify(&batch, 1, &in);
    CHECK(out.legacy_batches == 1, "mixed sampler snapshots are legacy");

    batch = direct_batch();
    batch.retained_geometry_program = (void *)0x1;
    out = classify(&batch, 1, &in);
    CHECK(out.legacy_batches == 1, "GS batch is legacy");
}

static void test_defer_and_draw_params_veto(void)
{
    MGLDrawBatch batch = direct_batch();
    MGLBatchFlushClassifyInputs in = ok_inputs();

    in.draw_defer_enabled = 0;
    MGLBatchFlushClassifyResult out = classify(&batch, 1, &in);
    CHECK(out.legacy_batches == 1 && out.all_simple == 0,
          "defer off is legacy");

    /* uses_shader_draw_params is a reserved input: draws that set it are
     * filtered before mglRecordDrawCommand, so no pending batch can carry
     * it.  The field must not influence classification. */
    in = ok_inputs();
    in.uses_shader_draw_params = 1;
    out = classify(&batch, 1, &in);
    CHECK(out.simple_batches == 1 && out.all_simple == 1,
          "reserved draw-params input is ignored");
}

static void test_mixed(void)
{
    MGLBatchFlushClassifyInputs in = ok_inputs();
    MGLDrawBatch batches[3] = {direct_batch(), direct_batch(), direct_batch()};
    batches[2].stream_merged = true;

    MGLBatchFlushClassifyResult out = classify(batches, 3, &in);
    CHECK(out.simple_batches == 2, "two simple batches");
    CHECK(out.legacy_batches == 1, "one legacy batch");
    CHECK(out.all_simple == 0, "mixed flush is not all-simple");
}

int main(void)
{
    test_empty_and_null();
    test_all_direct();
    test_each_legacy_reason();
    test_defer_and_draw_params_veto();
    test_mixed();

    if (failures) {
        fprintf(stderr, "test_batch_flush_classify: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_batch_flush_classify: ok\n");
    return 0;
}
