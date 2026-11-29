/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_op_record.h — P2 staging: the op-stream container and the
 * record-side helpers that fill it.
 *
 * Scope of this cut: the stream itself plus the recorders that need no
 * encoder (rect / draw / bind / payload).  PSO resolution is not recordable
 * here because creating or looking up a pipeline state still needs the
 * render pass and command buffer; that stays a flush-side step until the
 * planner lands.
 *
 * The stream does not touch GLMState: an op carries only the values the
 * encoder needs.
 */

#ifndef MGL_BATCH_OP_RECORD_H
#define MGL_BATCH_OP_RECORD_H

#include <stdint.h>
#include <stdio.h>

#include "mgl_batch_op.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBatchOpStream {
    MGLBatchOp *ops;
    uint32_t count;
    uint32_t capacity;
    /* 1 when `ops` points at caller memory: growth is refused instead of
     * reallocating, so stack/test buffers keep their ownership. */
    uint8_t external;
} MGLBatchOpStream;

/* Caller-owned fixed buffer (tests, scratch).  Does not allocate. */
void mglBatchOpStreamInitWithBuffer(MGLBatchOpStream *stream,
                                    MGLBatchOp *ops, uint32_t capacity);

/* Owned stream; grows by doubling from `initial_capacity` (min 4).  Returns
 * 0 on allocation failure, leaving the stream empty. */
int mglBatchOpStreamInit(MGLBatchOpStream *stream, uint32_t initial_capacity);

/* Append one op.  Returns 0 when full (external) or out of memory. */
int mglBatchOpStreamPush(MGLBatchOpStream *stream, const MGLBatchOp *op);

/* Count := 0; storage is kept for reuse. */
void mglBatchOpStreamReset(MGLBatchOpStream *stream);

/* Free owned storage (no-op for external streams). */
void mglBatchOpStreamDestroy(MGLBatchOpStream *stream);

/* ---- recorders: zero the record, set kind/slot/flags + payload ---- */

int mglBatchOpRecordSetPSO(MGLBatchOpStream *stream, void *pipeline);
int mglBatchOpRecordBind(MGLBatchOpStream *stream, uint16_t kind, uint16_t slot,
                         void *object, uint64_t offset);
int mglBatchOpRecordRect(MGLBatchOpStream *stream, uint16_t kind,
                         int32_t x, int32_t y, int32_t w, int32_t h);
/* Viewport carries the GL_DEPTH_RANGE z-extent the key only hashes. */
int mglBatchOpRecordViewport(MGLBatchOpStream *stream,
                             int32_t x, int32_t y, int32_t w, int32_t h,
                             double znear, double zfar);
int mglBatchOpRecordRaster(MGLBatchOpStream *stream, uint16_t slot,
                           uint32_t state, uint32_t value);
/* DEPTH_BIAS carries three floats; the generic u32 recorders cannot. */
int mglBatchOpRecordDepthBias(MGLBatchOpStream *stream, float bias,
                              float clamp, float slope_scale);
/* Default-block uniform buffer: SET_UNIFORM_BUFFER with the PLAIN_UNIFORM
 * flag; slot is the uniform location, not a GL UBO binding index. */
int mglBatchOpRecordPlainUniform(MGLBatchOpStream *stream, uint16_t location,
                                 void *object, uint64_t offset);
int mglBatchOpRecordPlainUniformInline(MGLBatchOpStream *stream,
                                       uint16_t location,
                                       const void *snapshot_bytes,
                                       uint32_t padded_length);
int mglBatchOpRecordStructPackedUniform(MGLBatchOpStream *stream,
                                        uint16_t entry_index, int is_fragment,
                                        uint32_t element);
int mglBatchOpRecordStructPackedUniformInline(MGLBatchOpStream *stream,
                                              uint16_t metal_slot,
                                              int is_fragment,
                                              const void *snapshot_bytes,
                                              uint32_t padded_length);
int mglBatchOpRecordDraw(MGLBatchOpStream *stream, uint32_t primitive,
                         uint32_t vertex_start, uint32_t vertex_count,
                         uint32_t instance_count, uint32_t base_instance);
int mglBatchOpRecordDrawIndexed(MGLBatchOpStream *stream, uint32_t primitive,
                                uint32_t index_count, uint32_t index_type,
                                uint32_t index_offset,
                                uint32_t instance_count,
                                int32_t base_vertex, uint32_t base_instance);
int mglBatchOpRecordDrawIndirect(MGLBatchOpStream *stream, uint32_t primitive,
                                 void *indirect_buffer, uint64_t offset);
int mglBatchOpRecordPayload(MGLBatchOpStream *stream, uint16_t kind,
                            uint32_t index, uint64_t payload);

/* ---- debug / diff helpers ---- */

/* Stable name for a kind ("set_pso", "draw", ...); NULL when unknown. */
const char *mglBatchOpKindName(uint16_t kind);

/* Format one op into `buf` ("draw(prim=3 start=0 count=3 inst=1)").
 * Returns the number of bytes written (excluding NUL), 0 on bad args. */
int mglBatchOpFormat(char *buf, size_t cap, const MGLBatchOp *op);

/* One line per op, with `prefix` in front.  Debug/diff only. */
void mglBatchOpStreamDump(FILE *out, const MGLBatchOpStream *stream,
                          const char *prefix);

/* Record-side self-check: 1 when the stream's last draw op matches the GL
 * command that produced it.  Debug/CI guard — a mismatch means the recorder
 * and the command disagree, which would make a future direct-encode replay
 * wrong. */
int mglBatchOpsDrawMatches(const MGLBatchOpStream *stream,
                           uint32_t mode, uint32_t first, uint32_t count,
                           uint32_t instances, int uses_elements,
                           uint32_t index_type, uint32_t index_offset,
                           int32_t base_vertex, uint32_t base_instance);

/* Record-side eligibility inputs — the renderer-independent half of
 * mglBatchOpsDisqualified (draw_command.c): defer must be on and none
 * of the batch disqualifiers may be set.  A batch that fails this never
 * carries a live op stream, which caps op-stream replay coverage. */
typedef struct MGLBatchOpsEligibleInputs {
    uint8_t draw_defer_enabled;
    uint8_t has_dynamic_uniform_bindings;
    uint8_t has_dynamic_vertex_bindings;
    uint8_t has_dynamic_texture_bindings;
    uint8_t sampler_snapshots_mixed;
} MGLBatchOpsEligibleInputs;

/* 1 when the batch may record/replay through the op stream.  NULL is
 * never eligible. */
int mglBatchOpsRecordEligible(const MGLBatchOpsEligibleInputs *in);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_OP_RECORD_H */
