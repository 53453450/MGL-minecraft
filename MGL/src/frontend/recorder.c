/* SPDX-License-Identifier: LGPL-3.0-only */
#include "recorder.h"

#include <stdlib.h>
#include <string.h>

enum {
    MGL_REC_DEFAULT_KICK_THRESHOLD = 2048u,
    MGL_REC_DRAW_BLOCKS_MASK = MGL_ALL_BLOCKS_MASK,
    MGL_REC_DISPATCH_BLOCKS_MASK =
        (1u << MGL_BLK_PROGRAM) | (1u << MGL_BLK_RESOURCES) | (1u << MGL_BLK_UNIFORMS),
    MGL_REC_CLEAR_BLOCKS_MASK =
        (1u << MGL_BLK_FRAMEBUFFER) | (1u << MGL_BLK_VIEWPORT) |
        (1u << MGL_BLK_BLEND) | (1u << MGL_BLK_DEPTH_STENCIL) |
        (1u << MGL_BLK_RASTER),
};

/* Retain only BlockIds that changed relative to the immediately preceding
 * packet in the same chunk; mglRecorderReleaseChunkSVs mirrors the exact same
 * predicate so every unique BlockId stays retained for the chunk's lifetime. */
static void mglRecorderRetainSVDelta(MGLBlockPool *pool,
                                     const MGLStateVector *sv,
                                     const MGLStateVector *prev_sv)
{
    if (!pool || !sv) return;
    if (!prev_sv) {
        for (int k = 0; k < MGL_BLK_COUNT; k++) {
            if (sv->blk[k] != MGL_BLOCK_ID_INVALID) {
                mglBlockPoolRetain(pool, (MGLBlockKind)k, sv->blk[k]);
            }
        }
        return;
    }
    for (int k = 0; k < MGL_BLK_COUNT; k++) {
        const MGLBlockId id = sv->blk[k];
        if (id != MGL_BLOCK_ID_INVALID && id != prev_sv->blk[k]) {
            mglBlockPoolRetain(pool, (MGLBlockKind)k, id);
        }
    }
}

static void mglRecorderReleaseChunkSVs(MGLBlockPool *pool, const MGLPacketChunk *chunk)
{
    if (!pool || !chunk || chunk->packet_count == 0u) return;
    const MGLStateVector *prev_sv = NULL;
    for (uint32_t i = 0u; i < chunk->packet_count; i++) {
        const MGLStateVector *sv = &chunk->packets[i].sv;
        if (!prev_sv) {
            for (int k = 0; k < MGL_BLK_COUNT; k++) {
                if (sv->blk[k] != MGL_BLOCK_ID_INVALID) {
                    mglBlockPoolRelease(pool, (MGLBlockKind)k, sv->blk[k]);
                }
            }
        } else {
            for (int k = 0; k < MGL_BLK_COUNT; k++) {
                const MGLBlockId id = sv->blk[k];
                if (id != MGL_BLOCK_ID_INVALID && id != prev_sv->blk[k]) {
                    mglBlockPoolRelease(pool, (MGLBlockKind)k, id);
                }
            }
        }
        prev_sv = sv;
    }
}

static MGLPacketChunk *mglRecorderAcquireChunk(MGLRecorder *rec)
{
    MGLPacketChunk *chunk = NULL;
    pthread_mutex_lock(&rec->free_mutex);
    if (rec->free_head) {
        chunk = rec->free_head;
        rec->free_head = chunk->next_free;
        rec->free_count--;
    }
    pthread_mutex_unlock(&rec->free_mutex);
    if (!chunk) {
        chunk = (MGLPacketChunk *)malloc(sizeof(MGLPacketChunk));
        if (!chunk) return NULL;
    }
    chunk->packet_count = 0u;
    chunk->payload_used = 0u;
    chunk->upload_ring_cursor = 0u;
    chunk->overflow_token = 0u;
    chunk->next_free = NULL;
    chunk->pool = rec->pool;
    return chunk;
}

MGLRecorder *mglRecorderCreate(MGLBlockPool *pool,
                               MGLChunkDrainFn drain_fn,
                               void *drain_user,
                               bool immediate_flush)
{
    MGLRecorder *rec = (MGLRecorder *)calloc(1, sizeof(*rec));
    if (!rec) return NULL;
    if (pthread_mutex_init(&rec->free_mutex, NULL) != 0) {
        free(rec);
        return NULL;
    }
    rec->pool = pool;
    rec->drain_fn = drain_fn;
    rec->drain_user = drain_user;
    rec->kick_threshold = MGL_REC_DEFAULT_KICK_THRESHOLD;
    rec->immediate_flush = immediate_flush;
    rec->active = mglRecorderAcquireChunk(rec);
    if (!rec->active) {
        pthread_mutex_destroy(&rec->free_mutex);
        free(rec);
        return NULL;
    }
    return rec;
}

void mglRecorderSetOwnedDrain(MGLRecorder *rec,
                              MGLChunkOwnedDrainFn owned_drain_fn,
                              void *owned_drain_user)
{
    if (!rec) return;
    rec->owned_drain_fn = owned_drain_fn;
    rec->owned_drain_user = owned_drain_user;
}

void mglRecorderSetUploadStampFn(MGLRecorder *rec,
                                 MGLRecorderUploadStampFn fn,
                                 void *user)
{
    if (!rec) return;
    rec->upload_stamp_fn = fn;
    rec->upload_stamp_user = user;
}

static void mglRecorderStampActive(MGLRecorder *rec)
{
    if (!rec || !rec->active || !rec->upload_stamp_fn || rec->batch_depth != 0u) {
        return;
    }
    uint64_t ring_cursor = 0u;
    uint64_t overflow_token = 0u;
    rec->upload_stamp_fn(rec->upload_stamp_user, &ring_cursor, &overflow_token);
    if (ring_cursor > rec->active->upload_ring_cursor) {
        rec->active->upload_ring_cursor = ring_cursor;
    }
    if (overflow_token > rec->active->overflow_token) {
        rec->active->overflow_token = overflow_token;
    }
}

void mglRecorderBeginBatch(MGLRecorder *rec)
{
    if (!rec) return;
    rec->batch_depth++;
}

void mglRecorderEndBatch(MGLRecorder *rec)
{
    if (!rec) return;
    if (rec->batch_depth > 0u) {
        rec->batch_depth--;
        if (rec->batch_depth == 0u) {
            mglRecorderStampActive(rec);
        }
    }
}

void mglRecorderRecycleChunk(MGLRecorder *rec, MGLPacketChunk *chunk)
{
    if (!chunk) return;
    mglRecorderReleaseChunkSVs(chunk->pool ? chunk->pool : (rec ? rec->pool : NULL), chunk);
    chunk->packet_count = 0u;
    chunk->payload_used = 0u;
    chunk->upload_ring_cursor = 0u;
    chunk->overflow_token = 0u;
    chunk->next_free = NULL;
    if (!rec) {
        free(chunk);
        return;
    }
    bool kept = false;
    pthread_mutex_lock(&rec->free_mutex);
    if (rec->free_count < MGL_REC_CHUNK_POOL_MAX_FREE) {
        chunk->next_free = rec->free_head;
        rec->free_head = chunk;
        rec->free_count++;
        kept = true;
    }
    pthread_mutex_unlock(&rec->free_mutex);
    if (!kept) {
        free(chunk);
    }
}

void mglRecorderDestroy(MGLRecorder *rec)
{
    if (!rec) return;
    mglRecorderFlush(rec);
    free(rec->active);
    pthread_mutex_lock(&rec->free_mutex);
    MGLPacketChunk *cur = rec->free_head;
    rec->free_head = NULL;
    rec->free_count = 0u;
    pthread_mutex_unlock(&rec->free_mutex);
    while (cur) {
        MGLPacketChunk *next = cur->next_free;
        free(cur);
        cur = next;
    }
    pthread_mutex_destroy(&rec->free_mutex);
    free(rec);
}

void mglRecorderFlush(MGLRecorder *rec)
{
    if (!rec || !rec->active || rec->active->packet_count == 0u) {
        return;
    }
    if (rec->owned_drain_fn) {
        MGLPacketChunk *handed = rec->active;
        handed->pool = rec->pool;
        if (rec->owned_drain_fn(rec->owned_drain_user, handed, rec->pool)) {
            rec->active = mglRecorderAcquireChunk(rec);
            rec->total_flushes++;
            return;
        }
    } else if (rec->drain_fn) {
        rec->drain_fn(rec->drain_user, rec->active, rec->pool);
    }
    mglRecorderReleaseChunkSVs(rec->pool, rec->active);
    rec->active->packet_count = 0u;
    rec->active->payload_used = 0u;
    rec->active->upload_ring_cursor = 0u;
    rec->active->overflow_token = 0u;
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
        if (!rec->active) return -1;
        aligned_off = 0u;
    }

    MGLPacket copy = *pkt;
    if (payload && payload_bytes > 0u) {
        memcpy(rec->active->payload + aligned_off, payload, payload_bytes);
        copy.payload_offset = aligned_off;
        rec->active->payload_used = aligned_off + payload_bytes;
    }
    const MGLStateVector *prev_sv = rec->active->packet_count > 0u
        ? &rec->active->packets[rec->active->packet_count - 1u].sv
        : NULL;
    mglRecorderRetainSVDelta(rec->pool, &copy.sv, prev_sv);
    rec->active->packets[rec->active->packet_count++] = copy;
    mglRecorderStampActive(rec);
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
    mglRecorderBeginBatch(rec);
    MGLStateVector sv =
        mglFePublishStateVector(fe, rec->pool, MGL_REC_DRAW_BLOCKS_MASK);
    uint32_t offset = 0u;
    int rc = 0;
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
            rc = -1;
            break;
        }
        offset += batch;
    }
    mglRecorderEndBatch(rec);
    return rc;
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
    mglRecorderBeginBatch(rec);
    MGLStateVector sv =
        mglFePublishStateVector(fe, rec->pool, MGL_REC_DRAW_BLOCKS_MASK);
    uint32_t offset = 0u;
    int rc = 0;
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
            rc = -1;
            break;
        }
        offset += batch;
    }
    mglRecorderEndBatch(rec);
    return rc;
}

int mglRecPushDrawIndirectWithId(MGLRecorder *rec,
                                 MGLFrontendState *fe,
                                 uint8_t prim_mode,
                                 uint16_t flags,
                                 MGLResourceId indirect_buf,
                                 uint32_t offset,
                                 bool indexed,
                                 uint32_t draw_id)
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
    pkt.u.indirect.max_draws = (draw_id << 1) | (indexed ? 1u : 0u); /* bit0 = indexed, bits 1..31 = draw_id */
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
    if (!rec->immediate_flush && rec->active && rec->active->packet_count > 0u &&
        (clear_payload->flags & MGL_CLEAR_FLAG_QUAD_DRAW) == 0u) {
        MGLPacket *prev = &rec->active->packets[rec->active->packet_count - 1u];
        if (prev->kind == MGL_PKT_CLEAR &&
            prev->sv.blk[MGL_BLK_FRAMEBUFFER] == sv.blk[MGL_BLK_FRAMEBUFFER] &&
            prev->payload_offset + sizeof(MGLPayloadClear) <= rec->active->payload_used) {
            MGLPayloadClear *dst =
                (MGLPayloadClear *)(rec->active->payload + prev->payload_offset);
            if ((dst->flags & MGL_CLEAR_FLAG_QUAD_DRAW) == 0u) {
                dst->clear_mask |= clear_payload->clear_mask;
                if (clear_payload->clear_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) {
                    for (uint32_t i = 0u; i < 8u; i++) {
                        if (clear_payload->color_buf_mask & (1u << i)) {
                            memcpy(dst->color[i], clear_payload->color[i], sizeof(dst->color[i]));
                            memcpy(dst->icolor[i], clear_payload->icolor[i], sizeof(dst->icolor[i]));
                            memcpy(dst->ucolor[i], clear_payload->ucolor[i], sizeof(dst->ucolor[i]));
                            dst->color_write_mask[i] = clear_payload->color_write_mask[i];
                            dst->color_value_kind[i] = clear_payload->color_value_kind[i];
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
    }
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_CLEAR;
    pkt.sv = sv;
    return mglRecorderPush(rec, &pkt, clear_payload, (uint32_t)sizeof(*clear_payload));
}

int mglRecPushClearFramebuffer(MGLRecorder *rec,
                               const MGLBlockFramebuffer *fb,
                               const MGLPayloadClear *clear_payload)
{
    if (!rec || !rec->pool || !fb || !clear_payload) return -1;
    MGLBlockId fb_id =
        mglBlockPoolIntern(rec->pool, MGL_BLK_FRAMEBUFFER, fb, sizeof(*fb));
    if (fb_id == MGL_BLOCK_ID_INVALID) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_CLEAR;
    pkt.sv.blk[MGL_BLK_FRAMEBUFFER] = fb_id;
    int rc = mglRecorderPush(rec, &pkt, clear_payload,
                             (uint32_t)sizeof(*clear_payload));
    mglBlockPoolRelease(rec->pool, MGL_BLK_FRAMEBUFFER, fb_id);
    return rc;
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

int mglRecPushCopyImage(MGLRecorder *rec,
                        const MGLPayloadCopyImage *copy_payload)
{
    if (!rec || !copy_payload) return -1;
    if (copy_payload->src_tex == MGL_RESOURCE_ID_INVALID ||
        copy_payload->dst_tex == MGL_RESOURCE_ID_INVALID) {
        return -1;
    }
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_COPY_IMAGE;
    pkt.u.copy_buf.src = copy_payload->src_tex;
    pkt.u.copy_buf.dst = copy_payload->dst_tex;
    return mglRecorderPush(rec, &pkt, copy_payload,
                           (uint32_t)sizeof(*copy_payload));
}

int mglRecPushUpdateTexture(MGLRecorder *rec,
                            const MGLPayloadUpdateTex *update_payload)
{
    if (!rec || !update_payload) return -1;
    if (update_payload->dst_tex == MGL_RESOURCE_ID_INVALID ||
        update_payload->src_ring_buf == MGL_RESOURCE_ID_INVALID) {
        return -1;
    }
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_UPDATE_TEXTURE;
    pkt.u.copy_buf.src = update_payload->src_ring_buf;
    pkt.u.copy_buf.dst = update_payload->dst_tex;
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

int mglRecPushInvalidateFramebuffer(MGLRecorder *rec,
                                    const MGLPayloadInvalidate *inv_payload)
{
    if (!rec || !inv_payload) return -1;
    MGLPacket pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = MGL_PKT_INVALIDATE;
    return mglRecorderPush(rec, &pkt, inv_payload, (uint32_t)sizeof(*inv_payload));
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
