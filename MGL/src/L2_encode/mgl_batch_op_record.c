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
        kind != MGL_BATCH_OP_SET_SAMPLER &&
        kind != MGL_BATCH_OP_SET_UNIFORM_BUFFER &&
        kind != MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER) {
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

int mglBatchOpRecordViewport(MGLBatchOpStream *stream,
                             int32_t x, int32_t y, int32_t w, int32_t h,
                             double znear, double zfar)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_VIEWPORT, 0)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.rect.x = x;
    dst->u.rect.y = y;
    dst->u.rect.w = w;
    dst->u.rect.h = h;
    dst->u.rect.znear = znear;
    dst->u.rect.zfar = zfar;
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

int mglBatchOpRecordDepthBias(MGLBatchOpStream *stream, float bias,
                              float clamp, float slope_scale)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_RASTER,
                              (uint16_t)MGL_BATCH_RASTER_DEPTH_BIAS)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.raster.state = MGL_BATCH_RASTER_DEPTH_BIAS;
    dst->u.raster.bias = bias;
    dst->u.raster.clamp = clamp;
    dst->u.raster.slope_scale = slope_scale;
    return 1;
}

int mglBatchOpRecordPlainUniform(MGLBatchOpStream *stream, uint16_t location,
                                 void *object, uint64_t offset)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_UNIFORM_BUFFER,
                              location)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->flags = MGL_BATCH_OP_BIND_PLAIN_UNIFORM;
    dst->u.bind.object = object;
    dst->u.bind.offset = offset;
    return 1;
}

int mglBatchOpRecordPlainUniformInline(MGLBatchOpStream *stream,
                                       uint16_t location,
                                       const void *snapshot_bytes,
                                       uint32_t padded_length)
{
    if (!snapshot_bytes || padded_length == 0u) {
        return 0;
    }
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_UNIFORM_BUFFER,
                              location)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->flags = MGL_BATCH_OP_BIND_PLAIN_UNIFORM |
                 MGL_BATCH_OP_BIND_INLINE_SNAPSHOT;
    dst->u.bind.object = (void *)snapshot_bytes;
    dst->u.bind.offset = (uint64_t)padded_length;
    return 1;
}

int mglBatchOpRecordStructPackedUniform(MGLBatchOpStream *stream,
                                        uint16_t entry_index, int is_fragment,
                                        uint32_t element)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_UNIFORM_BUFFER,
                              entry_index)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->flags = MGL_BATCH_OP_BIND_PLAIN_UNIFORM |
                 MGL_BATCH_OP_BIND_STRUCT_PACKED |
                 (is_fragment ? MGL_BATCH_OP_BIND_STAGE_FRAGMENT : 0u);
    dst->u.bind.object = NULL;
    dst->u.bind.offset = (uint64_t)element;
    return 1;
}

int mglBatchOpRecordStructPackedUniformInline(MGLBatchOpStream *stream,
                                              uint16_t metal_slot,
                                              int is_fragment,
                                              const void *snapshot_bytes,
                                              uint32_t padded_length)
{
    if (!snapshot_bytes || padded_length == 0u) {
        return 0;
    }
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_SET_UNIFORM_BUFFER,
                              metal_slot)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->flags = MGL_BATCH_OP_BIND_PLAIN_UNIFORM |
                 MGL_BATCH_OP_BIND_STRUCT_PACKED |
                 MGL_BATCH_OP_BIND_INLINE_SNAPSHOT |
                 (is_fragment ? MGL_BATCH_OP_BIND_STAGE_FRAGMENT : 0u);
    dst->u.bind.object = (void *)snapshot_bytes;
    dst->u.bind.offset = (uint64_t)padded_length;
    return 1;
}

int mglBatchOpRecordDraw(MGLBatchOpStream *stream, uint32_t primitive,
                         uint32_t vertex_start, uint32_t vertex_count,
                         uint32_t instance_count, uint32_t base_instance)
{
    if (!mglBatchOpPushZeroed(stream, MGL_BATCH_OP_DRAW, 0)) {
        return 0;
    }
    MGLBatchOp *dst = &stream->ops[stream->count - 1];
    dst->u.draw.primitive = primitive;
    dst->u.draw.vertex_start = vertex_start;
    dst->u.draw.vertex_count = vertex_count;
    dst->u.draw.instance_count = instance_count;
    dst->u.draw.base_instance = base_instance;
    return 1;
}

int mglBatchOpRecordDrawIndexed(MGLBatchOpStream *stream, uint32_t primitive,
                                uint32_t index_count, uint32_t index_type,
                                uint32_t index_offset,
                                uint32_t instance_count,
                                int32_t base_vertex, uint32_t base_instance)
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
    dst->u.draw_indexed.base_vertex = base_vertex;
    dst->u.draw_indexed.base_instance = base_instance;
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
        kind != MGL_BATCH_OP_PAYLOAD_TES &&
        kind != MGL_BATCH_OP_PAYLOAD_DYN_BINDS) {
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
                           uint32_t index_type, uint32_t index_offset,
                           int32_t base_vertex, uint32_t base_instance)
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
               op->u.draw_indexed.instance_count == instances &&
               op->u.draw_indexed.base_vertex == base_vertex &&
               op->u.draw_indexed.base_instance == base_instance;
    }
    if (op->kind != MGL_BATCH_OP_DRAW) {
        return 0;
    }
    return op->u.draw.primitive == mode &&
           op->u.draw.vertex_start == first &&
           op->u.draw.vertex_count == count &&
           op->u.draw.instance_count == instances &&
           op->u.draw.base_instance == base_instance;
}

const char *mglBatchOpKindName(uint16_t kind)
{
    switch (kind) {
    case MGL_BATCH_OP_SET_PSO: return "set_pso";
    case MGL_BATCH_OP_SET_VERTEX_BUFFER: return "set_vertex_buffer";
    case MGL_BATCH_OP_SET_FRAGMENT_BUFFER: return "set_fragment_buffer";
    case MGL_BATCH_OP_SET_INDEX_BUFFER: return "set_index_buffer";
    case MGL_BATCH_OP_SET_TEXTURE: return "set_texture";
    case MGL_BATCH_OP_SET_SAMPLER: return "set_sampler";
    case MGL_BATCH_OP_SET_UNIFORM_BUFFER: return "set_uniform_buffer";
    case MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER:
        return "set_vertex_attrib_buffer";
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
    default: return NULL;
    }
}

int mglBatchOpFormat(char *buf, size_t cap, const MGLBatchOp *op)
{
    if (!buf || cap == 0 || !op) {
        return 0;
    }
    int n = 0;
    switch (op->kind) {
    case MGL_BATCH_OP_SET_PSO:
        n = snprintf(buf, cap, "set_pso(%p)", op->u.bind.object);
        break;
    case MGL_BATCH_OP_SET_VERTEX_BUFFER:
    case MGL_BATCH_OP_SET_FRAGMENT_BUFFER:
    case MGL_BATCH_OP_SET_INDEX_BUFFER:
    case MGL_BATCH_OP_SET_TEXTURE:
    case MGL_BATCH_OP_SET_SAMPLER:
    case MGL_BATCH_OP_SET_UNIFORM_BUFFER:
    case MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER:
        n = snprintf(buf, cap, "%s(slot=%u obj=%p off=%llu)",
                     mglBatchOpKindName(op->kind) ? mglBatchOpKindName(op->kind)
                                                  : "bind",
                     (unsigned)op->slot, op->u.bind.object,
                     (unsigned long long)op->u.bind.offset);
        break;
    case MGL_BATCH_OP_SET_VIEWPORT:
    case MGL_BATCH_OP_SET_SCISSOR:
        n = snprintf(buf, cap, "%s(%d,%d %dx%d)",
                     mglBatchOpKindName(op->kind), op->u.rect.x,
                     op->u.rect.y, op->u.rect.w, op->u.rect.h);
        break;
    case MGL_BATCH_OP_SET_RASTER:
        if (op->u.raster.state == MGL_BATCH_RASTER_DEPTH_BIAS) {
            n = snprintf(buf, cap,
                         "set_raster(depth_bias=%.6g,%.6g,%.6g)",
                         (double)op->u.raster.bias, (double)op->u.raster.clamp,
                         (double)op->u.raster.slope_scale);
        } else {
            n = snprintf(buf, cap, "set_raster(state=%u value=%u)",
                         op->u.raster.state, op->u.raster.value);
        }
        break;
    case MGL_BATCH_OP_DRAW:
        n = snprintf(buf, cap,
                     "draw(prim=%u start=%u count=%u inst=%u base_inst=%u)",
                     op->u.draw.primitive, op->u.draw.vertex_start,
                     op->u.draw.vertex_count, op->u.draw.instance_count,
                     op->u.draw.base_instance);
        break;
    case MGL_BATCH_OP_DRAW_INDEXED:
        n = snprintf(buf, cap,
                     "draw_indexed(prim=%u count=%u type=0x%x off=%u inst=%u bv=%d bi=%u)",
                     op->u.draw_indexed.primitive,
                     op->u.draw_indexed.index_count,
                     op->u.draw_indexed.index_type,
                     op->u.draw_indexed.index_offset,
                     op->u.draw_indexed.instance_count,
                     (int)op->u.draw_indexed.base_vertex,
                     op->u.draw_indexed.base_instance);
        break;
    case MGL_BATCH_OP_DRAW_INDIRECT:
        n = snprintf(buf, cap, "draw_indirect(prim=%u buf=%p off=%llu)",
                     op->u.draw_indirect.primitive,
                     op->u.draw_indirect.indirect_buffer,
                     (unsigned long long)op->u.draw_indirect.indirect_offset);
        break;
    case MGL_BATCH_OP_PAYLOAD_DRAW_ID:
    case MGL_BATCH_OP_PAYLOAD_GS:
    case MGL_BATCH_OP_PAYLOAD_TES:
    case MGL_BATCH_OP_PAYLOAD_DYN_BINDS:
        n = snprintf(buf, cap, "%s(index=%u payload=0x%llx)",
                     mglBatchOpKindName(op->kind), op->u.payload.index,
                     (unsigned long long)op->u.payload.payload);
        break;
    default:
        n = snprintf(buf, cap, "op(kind=%u)", (unsigned)op->kind);
        break;
    }
    if (n < 0) {
        return 0;
    }
    /* snprintf reports the would-be length; report what actually fit. */
    return (size_t)n < cap ? n : (int)cap - 1;
}

void mglBatchOpStreamDump(FILE *out, const MGLBatchOpStream *stream,
                          const char *prefix)
{
    if (!out || !stream) {
        return;
    }
    const char *lead = prefix ? prefix : "";
    for (uint32_t i = 0; i < stream->count; i++) {
        char line[192];
        (void)mglBatchOpFormat(line, sizeof(line), &stream->ops[i]);
        fprintf(out, "%s[%u] %s\n", lead, i, line);
    }
}

int mglBatchOpsRecordEligible(const MGLBatchOpsEligibleInputs *in)
{
    if (!in || !in->draw_defer_enabled) {
        return 0;
    }
    /* Dynamic uniform/vertex bindings are op-eligible: each command
     * emits PAYLOAD_DYN_BINDS and draws route through the host issue
     * hook, which applies the overrides to the merged state view.
     * Dynamic texture bindings stay vetoed (per-command sampler
     * snapshots are not representable), as do mixed sampler snapshots. */
    return !(in->has_dynamic_texture_bindings ||
             in->sampler_snapshots_mixed);
}
