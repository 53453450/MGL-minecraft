/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_flush_classify.h — P1 staging: how many pending batches could
 * take the op-stream path if the flush entry stopped copying GLMState.
 *
 * This is the *classification* half of P1.  It is deliberately read-only:
 * the flush still runs through the replay workspace, and the counters it
 * feeds are the evidence for when the direct path can be switched on.
 *
 * The classification delegates to mglBatchPlanFlush so path selection and
 * the simple predicate have a single implementation.  Path inputs that an
 * earlier revision approximated (cull distance, polygon mode, primitive
 * restart) are now captured per batch at record time; uses_shader_draw_params
 * is read per batch from path_uses_shader_draw_params — draw-params batches
 * stay out of the all-ws-free flush (no legacy fallback there) but still
 * take the hybrid per-batch ws-free path via their PAYLOAD_DRAW_ID ops.
 */

#ifndef MGL_BATCH_FLUSH_CLASSIFY_H
#define MGL_BATCH_FLUSH_CLASSIFY_H

#include <stdint.h>

#include "draw_command.h" /* MGLDrawBatch */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBatchFlushClassifyInputs {
    uint8_t draw_defer_enabled;
    /* Unused: draw-params batches are classified per batch from
     * path_uses_shader_draw_params inside the planner.  Kept for ABI
     * compatibility. */
    uint8_t uses_shader_draw_params;
} MGLBatchFlushClassifyInputs;

typedef struct MGLBatchFlushClassifyResult {
    uint32_t simple_batches;
    uint32_t legacy_batches;
    /* 1 only when there is at least one batch and every batch is simple. */
    uint8_t all_simple;
} MGLBatchFlushClassifyResult;

/* Classify one flush's pending batches.  Pure: reads the batch array and the
 * inputs, writes the result.  A NULL/empty array yields all_simple = 0. */
void mglBatchFlushClassify(const MGLDrawBatch *batches, uint32_t count,
                           const MGLBatchFlushClassifyInputs *in,
                           MGLBatchFlushClassifyResult *out);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_FLUSH_CLASSIFY_H */
