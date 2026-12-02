/* SPDX-License-Identifier: LGPL-3.0-only */
#include "recorder.h"

#include <stdlib.h>
#include <string.h>

enum {
    MGL_REC_DEFAULT_KICK_THRESHOLD = 512u,
    MGL_REC_DRAW_BLOCKS_MASK = MGL_ALL_BLOCKS_MASK,
    MGL_REC_DISPATCH_BLOCKS_MASK =
        (1u << MGL_BLK_PROGRAM) | (1u << MGL_BLK_RESOURCES) | (1u << MGL_BLK_UNIFORMS),
    MGL_REC_CLEAR_BLOCKS_MASK =
        (1u << MGL_BLK_FRAMEBUFFER) | (1u << MGL_BLK_VIEWPORT) |
        (1u << MGL_BLK_BLEND) | (1u << MGL_BLK_DEPTH_STENCIL) |
        (1u << MGL_BLK_RASTER),
};

static void mglRecorderRetainSV(MGLBlockPool *pool, const MGLStateVector *sv)
{
    if (!pool || !sv) return;
    for (int k = 0; k < MGL_BLK_COUNT; k++) {
        if (sv->blk[k] != MGL_BLOCK_ID_INVALID) {
            mglBlockPoolRetain(pool, (MGLBlockKind)k, sv->blk[k]);
        }
    }
}

static void mglRecorderReleaseChunkSVs(MGLBlockPool *pool, const MGLPacketChunk *chunk)
{
    if (!pool || !chunk) return;
    for (uint32_t i = 0u; i < chunk->packet_count; i++) {
        const MGLStateVector *sv = &chunk->packets[i].sv;
        for (int k = 0; k < MGL_BLK_COUNT; k++) {
            if (sv->blk[k] != MGL_BLOCK_ID_INVALID) {
                mglBlockPoolRelease(pool, (MGLBlockKind)k, sv->blk[k]);
            }
        }
    }
}

MGLRecorder *mglRecorderCreate(MGLBlockPool *pool,
                               MGLChunkDrainFn drain_fn,
                               void *drain_user,
                               bool immediate_flush)
{
    MGLRecorder *rec = (MGLRecorder *)calloc(1, sizeof(*rec));
    if (!rec) return NULL;
    rec->active = (MGLPacketChunk *)calloc(1, sizeof(MGLPacketChunk));
    if (!rec->active) {
        free(rec);
        return NULL;
    }
    rec->pool = pool;
    rec->drain_fn = drain_fn;
    rec->drain_user = drain_user;
    rec->kick_threshold = MGL_REC_DEFAULT_KICK_THRESHOLD;
    rec->immediate_flush = immediate_flush;
    return rec;
}

void mglRecorderDestroy(MGLRecorder *rec)
{
    if (!rec) return;
    mglRecorderFlush(rec);
    free(rec->active);
    free(rec);
}

void mglRecorderFlush(MGLRecorder *rec)
{
    if (!rec || !rec->active || rec->active->packet_count == 0u) {
        return;
    }
    if (rec->drain_fn) {
        rec->drain_fn(rec->drain_user, rec->active, rec->pool);
    }
    mglRecorderReleaseChunkSVs(rec->pool, rec->active);
    rec->active->packet_count = 0u;
    rec->active->payload_used = 0u;
    rec->total_flushes++;
}

int mglRecorderPush(MGLRecorder *rec,
                    const MGLPacket *pkt,
                    const void *payload,
                    uint32_t payload_bytes)
{
    if (!rec || !rec->active || !pkt) {
        return -1;
    }
    if (payload_bytes > MGL_REC_CHUNK_PAYLOAD_BYTES) {
        return -1;
    }
    uint32_t aligned_off = (rec->active->payload_used + 7u) & ~7u;
    if (rec->active->packet_count >= MGL_REC_CHUNK_MAX_PACKETS ||
        (payload_bytes > 0u &&
         (aligned_off > MGL_REC_CHUNK_PAYLOAD_BYTES ||
          payload_bytes > MGL_REC_CHUNK_PAYLOAD_BYTES - aligned_off))) {
        mglRecorderFlush(rec);
        aligned_off = 0u;
    }

    MGLPacket copy = *pkt;
    if (payload && payload_bytes > 0u) {
        memcpy(rec->active->payload + aligned_off, payload, payload_bytes);
        copy.payload_offset = aligned_off;
        rec->active->payload_used = aligned_off + payload_bytes;
    }
    mglRecorderRetainSV(rec->pool, &copy.sv);
    rec->active->packets[rec->active->packet_count++] = copy;
    rec->total_packets++;

    if (rec->immediate_flush || rec->active->packet_count >= rec->kick_threshold) {
        mglRecorderFlush(rec);
    }
    return 0;
}

int mglRecPushDrawFlags(MGLRecorder *rec,
                        MGLFrontendState *fe,
                        uint8_t prim_mode,
                        uint16_t flags,
                        uint32_t first,
                        uint32_t count,
                        uint32_t instances,
                        uint32_t base_instance)
{
    if (!rec || !fe) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_DRAW;
    pkt.prim_mode = prim_mode;
    pkt.flags = flags;
    pkt.sv = mglFePublishStateVector(fe, rec->pool, MGL_REC_DRAW_BLOCKS_MASK);
    pkt.u.draw.first = first;
    pkt.u.draw.count = count;
    pkt.u.draw.instances = instances;
    pkt.u.draw.base_instance = base_instance;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushDraw(MGLRecorder *rec,
                   MGLFrontendState *fe,
                   uint8_t prim_mode,
                   uint32_t first,
                   uint32_t count,
                   uint32_t instances,
                   uint32_t base_instance)
{
    return mglRecPushDrawFlags(rec, fe, prim_mode, 0u, first, count,
                               instances, base_instance);
}

int mglRecPushDrawIndexed(MGLRecorder *rec,
                          MGLFrontendState *fe,
                          uint8_t prim_mode,
                          uint16_t flags,
                          uint32_t count,
                          uint32_t instances,
                          int32_t base_vertex,
                          uint32_t index_offset)
{
    if (!rec || !fe) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_DRAW_INDEXED;
    pkt.prim_mode = prim_mode;
    pkt.flags = flags;
    pkt.sv = mglFePublishStateVector(fe, rec->pool, MGL_REC_DRAW_BLOCKS_MASK);
    pkt.u.indexed.count = count;
    pkt.u.indexed.instances = instances;
    pkt.u.indexed.base_vertex = base_vertex;
    pkt.u.indexed.index_offset = index_offset;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushMultiDraw(MGLRecorder *rec,
                        MGLFrontendState *fe,
                        uint8_t prim_mode,
                        const MGLPayloadMultiDraw *items,
                        uint32_t draw_count,
                        uint32_t base_instance)
{
    if (!rec || !fe || (draw_count > 0u && !items)) return -1;
    if (draw_count == 0u) return 0;
    const uint32_t max_items_per_chunk =
        MGL_REC_CHUNK_PAYLOAD_BYTES / (uint32_t)sizeof(MGLPayloadMultiDraw);
    MGLStateVector sv =
        mglFePublishStateVector(fe, rec->pool, MGL_REC_DRAW_BLOCKS_MASK);
    uint32_t offset = 0u;
    while (offset < draw_count) {
        uint32_t batch = draw_count - offset;
        if (batch > max_items_per_chunk) {
            batch = max_items_per_chunk;
        }
        MGLPacket pkt;
        memset(&pkt, 0, sizeof(pkt));
        pkt.kind = MGL_PKT_MULTI_DRAW;
        pkt.prim_mode = prim_mode;
        pkt.sv = sv;
        pkt.u.multi.draw_count = batch;
        pkt.u.multi.base_instance = base_instance;
        pkt.u.multi.stride = (uint32_t)sizeof(MGLPayloadMultiDraw);
        if (mglRecorderPush(rec, &pkt, items + offset,
                            batch * (uint32_t)sizeof(MGLPayloadMultiDraw)) != 0) {
            return -1;
        }
        offset += batch;
    }
    return 0;
}

int mglRecPushMultiDrawIndexed(MGLRecorder *rec,
                               MGLFrontendState *fe,
                               uint8_t prim_mode,
                               uint16_t flags,
                               const MGLPayloadMultiDrawIndexed *items,
                               uint32_t draw_count,
                               uint32_t base_instance)
{
    if (!rec || !fe || (draw_count > 0u && !items)) return -1;
    if (draw_count == 0u) return 0;
    const uint32_t max_items_per_chunk =
        MGL_REC_CHUNK_PAYLOAD_BYTES / (uint32_t)sizeof(MGLPayloadMultiDrawIndexed);
    MGLStateVector sv =
        mglFePublishStateVector(fe, rec->pool, MGL_REC_DRAW_BLOCKS_MASK);
    uint32_t offset = 0u;
    while (offset < draw_count) {
        uint32_t batch = draw_count - offset;
        if (batch > max_items_per_chunk) {
            batch = max_items_per_chunk;
        }
        MGLPacket pkt;
        memset(&pkt, 0, sizeof(pkt));
        pkt.kind = MGL_PKT_MULTI_DRAW_INDEXED;
        pkt.prim_mode = prim_mode;
        pkt.flags = flags;
        pkt.sv = sv;
        pkt.u.multi.draw_count = batch;
        pkt.u.multi.base_instance = base_instance;
        pkt.u.multi.stride = (uint32_t)sizeof(MGLPayloadMultiDrawIndexed);
        if (mglRecorderPush(rec, &pkt, items + offset,
                            batch * (uint32_t)sizeof(MGLPayloadMultiDrawIndexed)) != 0) {
            return -1;
        }
        offset += batch;
    }
    return 0;
}

int mglRecPushDrawIndirect(MGLRecorder *rec,
                           MGLFrontendState *fe,
                           uint8_t prim_mode,
                           uint16_t flags,
                           MGLResourceId indirect_buf,
                           uint32_t offset,
                           bool indexed)
{
    if (!rec || !fe || indirect_buf == MGL_RESOURCE_ID_INVALID) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_DRAW_INDIRECT;
    pkt.prim_mode = prim_mode;
    pkt.flags = flags;
    pkt.sv = mglFePublishStateVector(fe, rec->pool, MGL_REC_DRAW_BLOCKS_MASK);
    pkt.u.indirect.buf = indirect_buf;
    pkt.u.indirect.offset = offset;
    pkt.u.indirect.max_draws = indexed ? 1u : 0u; /* bit0 = indexed */
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushDispatch(MGLRecorder *rec,
                       MGLFrontendState *fe,
                       uint32_t gx,
                       uint32_t gy,
                       uint32_t gz)
{
    if (!rec || !fe) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_DISPATCH;
    pkt.sv = mglFePublishStateVector(fe, rec->pool, MGL_REC_DISPATCH_BLOCKS_MASK);
    pkt.u.dispatch.groups_x = gx;
    pkt.u.dispatch.groups_y = gy;
    pkt.u.dispatch.groups_z = gz;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushDispatchIndirect(MGLRecorder *rec,
                               MGLFrontendState *fe,
                               MGLResourceId indirect_buf,
                               uint32_t offset)
{
    if (!rec || !fe || indirect_buf == MGL_RESOURCE_ID_INVALID) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_DISPATCH_INDIRECT;
    pkt.sv = mglFePublishStateVector(fe, rec->pool, MGL_REC_DISPATCH_BLOCKS_MASK);
    pkt.u.indirect.buf = indirect_buf;
    pkt.u.indirect.offset = offset;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushClear(MGLRecorder *rec,
                    MGLFrontendState *fe,
                    const MGLPayloadClear *clear_payload)
{
    if (!rec || !fe || !clear_payload) return -1;
    MGLStateVector sv = mglFePublishStateVector(fe, rec->pool, MGL_REC_CLEAR_BLOCKS_MASK);
    /* Coalesce consecutive full-RT clears targeting the exact same framebuffer
     * block (e.g. glClear(COLOR) followed immediately by glClear(DEPTH)) into a
     * single TBDR RenderPass instead of splitting into two passes. */
    if (!rec->immediate_flush && rec->active && rec->active->packet_count > 0u) {
        MGLPacket *prev = &rec->active->packets[rec->active->packet_count - 1u];
        if (prev->kind == MGL_PKT_CLEAR &&
            prev->sv.blk[MGL_BLK_FRAMEBUFFER] == sv.blk[MGL_BLK_FRAMEBUFFER] &&
            prev->payload_offset + sizeof(MGLPayloadClear) <= rec->active->payload_used) {
            MGLPayloadClear *dst =
                (MGLPayloadClear *)(rec->active->payload + prev->payload_offset);
            dst->clear_mask |= clear_payload->clear_mask;
            if (clear_payload->clear_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) {
                for (uint32_t i = 0u; i < 8u; i++) {
                    if (clear_payload->color_buf_mask & (1u << i)) {
                        memcpy(dst->color[i], clear_payload->color[i], sizeof(dst->color[i]));
                    }
                }
                dst->color_buf_mask |= clear_payload->color_buf_mask;
            }
            if (clear_payload->clear_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) {
                dst->depth = clear_payload->depth;
            }
            if (clear_payload->clear_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) {
                dst->stencil = clear_payload->stencil;
            }
            return 0;
        }
    }
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_CLEAR;
    pkt.sv = sv;
    return mglRecorderPush(rec, &pkt, clear_payload, (uint32_t)sizeof(*clear_payload));
}

int mglRecPushCopyBuffer(MGLRecorder *rec,
                         const MGLPayloadCopyBuf64 *copy_payload)
{
    if (!rec || !copy_payload) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_COPY_BUFFER;
    pkt.u.copy_buf.src = copy_payload->src;
    pkt.u.copy_buf.dst = copy_payload->dst;
    return mglRecorderPush(rec, &pkt, copy_payload, (uint32_t)sizeof(*copy_payload));
}

int mglRecPushUpdateBuffer(MGLRecorder *rec,
                           const MGLPayloadCopyBuf64 *copy_payload)
{
    if (!rec || !copy_payload) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_UPDATE_BUFFER;
    pkt.u.copy_buf.src = copy_payload->src;
    pkt.u.copy_buf.dst = copy_payload->dst;
    return mglRecorderPush(rec, &pkt, copy_payload, (uint32_t)sizeof(*copy_payload));
}

int mglRecPushUpdateTexture(MGLRecorder *rec,
                            const MGLPayloadUpdateTex *update_payload)
{
    if (!rec || !update_payload) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_UPDATE_TEXTURE;
    pkt.u.resource.res_id = update_payload->dst_tex;
    return mglRecorderPush(rec, &pkt, update_payload, (uint32_t)sizeof(*update_payload));
}

int mglRecPushGenerateMipmap(MGLRecorder *rec, MGLResourceId tex_id)
{
    if (!rec || tex_id == MGL_RESOURCE_ID_INVALID) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_GENERATE_MIPMAP;
    pkt.u.resource.res_id = tex_id;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushMemoryBarrier(MGLRecorder *rec, bool texture_only, uint32_t scope_bits)
{
    if (!rec) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = texture_only ? MGL_PKT_TEXTURE_BARRIER : MGL_PKT_MEMORY_BARRIER;
    pkt.u.resource.arg0 = scope_bits;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushBlitFramebuffer(MGLRecorder *rec,
                              MGLFrontendState *fe,
                              MGLResourceId src_tex,
                              MGLResourceId dst_tex,
                              const MGLPayloadBlit *blit_payload)
{
    if (!rec || !fe || !blit_payload) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_BLIT_FRAMEBUFFER;
    pkt.sv = mglFePublishStateVector(fe, rec->pool, 1u << MGL_BLK_FRAMEBUFFER);
    pkt.u.copy_buf.src = src_tex;
    pkt.u.copy_buf.dst = dst_tex;
    return mglRecorderPush(rec, &pkt, blit_payload, (uint32_t)sizeof(*blit_payload));
}

int mglRecPushQueryBegin(MGLRecorder *rec,
                         uint32_t query_id,
                         uint32_t target,
                         uint32_t index)
{
    if (!rec) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_QUERY_BEGIN;
    pkt.u.resource.res_id = query_id;
    pkt.u.resource.kind = target;
    pkt.u.resource.arg0 = index;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushQueryEnd(MGLRecorder *rec,
                       uint32_t query_id,
                       uint32_t target,
                       uint32_t index)
{
    if (!rec) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_QUERY_END;
    pkt.u.resource.res_id = query_id;
    pkt.u.resource.kind = target;
    pkt.u.resource.arg0 = index;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushQueryCounter(MGLRecorder *rec,
                           uint32_t query_id,
                           uint32_t target)
{
    if (!rec) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_QUERY_COUNTER;
    pkt.u.resource.res_id = query_id;
    pkt.u.resource.kind = target;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushXfbControl(MGLRecorder *rec,
                         MGLPacketKind xfb_kind,
                         uint32_t prim_mode)
{
    if (!rec) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = (uint8_t)xfb_kind;
    pkt.u.resource.arg0 = prim_mode;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushSignal(MGLRecorder *rec, MGLTimelineValue timeline_value)
{
    if (!rec) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_SIGNAL;
    pkt.u.signal.timeline_value = timeline_value;
    return mglRecorderPush(rec, &pkt, NULL, 0u);
}

int mglRecPushPresent(MGLRecorder *rec, MGLFrontendState *fe)
{
    if (!rec || !fe) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_PRESENT;
    pkt.sv = mglFePublishStateVector(fe, rec->pool, 1u << MGL_BLK_FRAMEBUFFER);
    int rc = mglRecorderPush(rec, &pkt, NULL, 0u);
    mglRecorderFlush(rec);
    return rc;
}
