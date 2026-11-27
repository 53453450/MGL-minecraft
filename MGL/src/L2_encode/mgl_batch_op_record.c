/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_op_record.c — see mgl_batch_op_record.h.
 */

#include "mgl_batch_op_record.h"

#include <stdlib.h>
#include <string.h>

enum { MGL_BATCH_OP_MIN_CAPACITY = 4 };

void mglBatchOpStreamInitWithBuffer(MGLBatchOpStream *stream,
                                    MGLBatchOp *ops, uint32_t capacity)
{
    if (!stream) {
        return;
    }
    stream->ops = ops;
    stream->count = 0;
    stream->capacity = ops ? capacity : 0u;
    stream->external = 1u;
}

int mglBatchOpStreamInit(MGLBatchOpStream *stream, uint32_t initial_capacity)
{
    if (!stream) {
        return 0;
    }
    uint32_t capacity =
        initial_capacity < MGL_BATCH_OP_MIN_CAPACITY
            ? (uint32_t)MGL_BATCH_OP_MIN_CAPACITY
            : initial_capacity;
    stream->ops = (MGLBatchOp *)calloc(capacity, sizeof(MGLBatchOp));
    if (!stream->ops) {
        stream->count = 0;
        stream->capacity = 0;
        stream->external = 0;
        return 0;
    }
    stream->count = 0;
    stream->capacity = capacity;
    stream->external = 0;
    return 1;
}

int mglBatchOpStreamPush(MGLBatchOpStream *stream, const MGLBatchOp *op)
{
    if (!stream || !op) {
        return 0;
    }
    if (stream->count >= stream->capacity) {
        if (stream->external || stream->capacity == 0u) {
            return 0;
        }
        uint32_t next = stream->capacity * 2u;
        if (next < stream->capacity) {
            return 0; /* overflow */
        }
        MGLBatchOp *grown = (MGLBatchOp *)realloc(
            stream->ops, (size_t)next * sizeof(MGLBatchOp));
        if (!grown) {
            return 0;
        }
        memset(grown + stream->capacity, 0,
               (size_t)(next - stream->capacity) * sizeof(MGLBatchOp));
        stream->ops = grown;
        stream->capacity = next;
    }
    stream->ops[stream->count++] = *op;
    return 1;
}

void mglBatchOpStreamReset(MGLBatchOpStream *stream)
{
    if (stream) {
        stream->count = 0;
    }
}

void mglBatchOpStreamDestroy(MGLBatchOpStream *stream)
{
    if (!stream) {
        return;
    }
    if (!stream->external) {
        free(stream->ops);
    }
    stream->ops = NULL;
    stream->count = 0;
    stream->capacity = 0;
    stream->external = 0;
}

/* ---- recorders ---- */

static int mglBatchOpPushZeroed(MGLBatchOpStream *stream, uint16_t kind,
                                uint16_t slot)
{
    if (!stream) {
        return 0;
    }
    MGLBatchOp op;
    memset(&op, 0, sizeof(op));
    op.kind = kind;
    op.slot = slot;
    return mglBatchOpStreamPush(stream, &op);
}

int mglBatchOpRecordSetPSO(MGLBatchOpStream *stream, void *pipeline)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_PSO, 0)) {
        return 0;
    }
    stream->ops[stream->count - 1].u.bind.object = pipeline;
    return 1;
}

int mglBatchOpRecordBind(MGLBatchOpStream *stream, uint16_t kind, uint16_t slot,
                         void *object, uint64_t offset)
{
    if (kind != MGL_BATCH_OP_SET_VERTEX_BUFFER &&
        kind != MGL_BATCH_OP_SET_FRAGMENT_BUFFER &&
        kind != MGL_BATCH_OP_SET_INDEX_BUFFER &&
        kind != MGL_BATCH_OP_SET_TEXTURE &&
        kind != MGL_BATCH_OP_SET_SAMPLER) {
        return 0;
    }
    if (!mglBatchOpPushZeroed(stream, kind, slot)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.bind.object = object;
    dst->u.bind.offset = offset;
    return 1;
}

int mglBatchOpRecordRect(MGLBatchOpStream *stream, uint16_t kind,
                         int32_t x, int32_t y, int32_t w, int32_t h)
{
    if (kind != MGL_BATCH_OP_SET_VIEWPORT && kind != MGL_BATCH_OP_SET_SCISSOR) {
        return 0;
    }
    if (!mglBatchOpPushZeroed(stream, kind, 0)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.rect.x = x;
    dst->u.rect.y = y;
    dst->u.rect.w = w;
    dst->u.rect.h = h;
    return 1;
}

int mglBatchOpRecordRaster(MGLBatchOpStream *stream, uint16_t slot,
                           uint32_t state, uint32_t value)
{
    if (slot >= (uint16_t)MGL_BATCH_RASTER_COUNT) {
        return 0;
    }
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_RASTER, slot)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.raster.state = state;
    dst->u.raster.value = value;
    return 1;
}

int mglBatchOpRecordDraw(MGLBatchOpStream *stream, uint32_t primitive,
                         uint32_t vertex_start, uint32_t vertex_count,
                         uint32_t instance_count)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_DRAW, 0)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.draw.primitive = primitive;
    dst->u.draw.vertex_start = vertex_start;
    dst->u.draw.vertex_count = vertex_count;
    dst->u.draw.instance_count = instance_count;
    return 1;
}

int mglBatchOpRecordDrawIndexed(MGLBatchOpStream *stream, uint32_t primitive,
                                uint32_t index_count, uint32_t index_type,
                                uint32_t index_offset,
                                uint32_t instance_count)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_DRAW_INDEXED, 0)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.draw_indexed.primitive = primitive;
    dst->u.draw_indexed.index_count = index_count;
    dst->u.draw_indexed.index_type = index_type;
    dst->u.draw_indexed.index_offset = index_offset;
    dst->u.draw_indexed.instance_count = instance_count;
    return 1;
}

int mglBatchOpRecordDrawIndirect(MGLBatchOpStream *stream, uint32_t primitive,
                                 void *indirect_buffer, uint64_t offset)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_DRAW_INDIRECT, 0)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.draw_indirect.primitive = primitive;
    dst->u.draw_indirect.indirect_buffer = indirect_buffer;
    dst->u.draw_indirect.indirect_offset = offset;
    return 1;
}

int mglBatchOpRecordPayload(MGLBatchOpStream *stream, uint16_t kind,
                            uint32_t index, uint64_t payload)
{
    if (kind != MGL_BATCH_OP_PAYLOAD_DRAW_ID &&
        kind != MGL_BATCH_OP_PAYLOAD_GS &&
        kind != MGL_BATCH_OP_PAYLOAD_TES) {
        return 0;
    }
    if (!mglBatchOpPushZeroed(stream, kind, 0)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.payload.index = index;
    dst->u.payload.payload = payload;
    return 1;
}

int mglBatchOpsDrawMatches(const MGLBatchOpStream *stream,
                           uint32_t mode, uint32_t first, uint32_t count,
                           uint32_t instances, int uses_elements,
                           uint32_t index_type, uint32_t index_offset)
{
    if (!stream || stream->count == 0u || !stream->ops) {
        return 0;
    }
    const MGLBatchOp *op = &stream->ops[stream->count - 1u];
    if (uses_elements) {
        if (op->kind != MGL_BATCH_OP_DRAW_INDEXED) {
            return 0;
        }
        return op->u.draw_indexed.primitive == mode &&
               op->u.draw_indexed.index_count == count &&
               op->u.draw_indexed.index_type == index_type &&
               op->u.draw_indexed.index_offset == index_offset &&
               op->u.draw_indexed.instance_count == instances;
    }
    if (op->kind != MGL_BATCH_OP_DRAW) {
        return 0;
    }
    return op->u.draw.primitive == mode &&
           op->u.draw.vertex_start == first &&
           op->u.draw.vertex_count == count &&
           op->u.draw.instance_count == instances;
}
