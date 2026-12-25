/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_FRONTEND_RECORDER_H
#define MGL_FRONTEND_RECORDER_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_packet.h"
#include "block_pool.h"
#include "fe_state.h"
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    MGL_REC_CHUNK_MAX_PACKETS = 2048u, /* 2048 * 64B = 128 KB */
    MGL_REC_CHUNK_PAYLOAD_BYTES = 256u * 1024u, /* 256 KB */
    MGL_REC_CHUNK_POOL_MAX_FREE = 16u,
};

typedef struct MGLPacketChunk {
    MGLPacket packets[MGL_REC_CHUNK_MAX_PACKETS];
    uint8_t   payload[MGL_REC_CHUNK_PAYLOAD_BYTES];
    uint32_t  packet_count;
    uint32_t  payload_used;
    uint64_t  upload_ring_cursor;
    uint64_t  overflow_token;
    struct MGLPacketChunk *next_free;
    MGLBlockPool *pool;
} MGLPacketChunk;

typedef void (*MGLChunkDrainFn)(void *user,
                                const MGLPacketChunk *chunk,
                                const MGLBlockPool *pool);

/* Ownership-transfer drain callback: returns true if the consumer took
 * ownership of `chunk` (and its retained BlockPool refs) and will return it
 * later via mglRecorderRecycleChunk(). */
typedef bool (*MGLChunkOwnedDrainFn)(void *user,
                                     MGLPacketChunk *chunk,
                                     MGLBlockPool *pool);

typedef void (*MGLRecorderUploadStampFn)(void *user,
                                         uint64_t *out_ring_cursor,
                                         uint64_t *out_overflow_token);

typedef struct MGLRecorder {
    MGLPacketChunk *active;
    MGLChunkDrainFn drain_fn;
    void           *drain_user;
    MGLChunkOwnedDrainFn owned_drain_fn;
    void           *owned_drain_user;
    MGLRecorderUploadStampFn upload_stamp_fn;
    void           *upload_stamp_user;
    uint32_t        batch_depth;
    MGLBlockPool   *pool;
    uint32_t        kick_threshold;
    bool            immediate_flush;
    uint64_t        total_packets;
    uint64_t        total_flushes;
    pthread_mutex_t free_mutex;
    MGLPacketChunk *free_head;
    uint32_t        free_count;
} MGLRecorder;

MGLRecorder *mglRecorderCreate(MGLBlockPool *pool,
                               MGLChunkDrainFn drain_fn,
                               void *drain_user,
                               bool immediate_flush);
void mglRecorderSetOwnedDrain(MGLRecorder *rec,
                              MGLChunkOwnedDrainFn owned_drain_fn,
                              void *owned_drain_user);
void mglRecorderSetUploadStampFn(MGLRecorder *rec,
                                 MGLRecorderUploadStampFn fn,
                                 void *user);
void mglRecorderBeginBatch(MGLRecorder *rec);
void mglRecorderEndBatch(MGLRecorder *rec);
void mglRecorderRecycleChunk(MGLRecorder *rec, MGLPacketChunk *chunk);
void mglRecorderDestroy(MGLRecorder *rec);

void mglRecorderFlush(MGLRecorder *rec);

/* Push a raw packet (optionally with payload bytes copied into the chunk arena).
 * Retains all non-zero BlockIds in pkt->sv until the chunk is drained. */
int mglRecorderPush(MGLRecorder *rec,
                    const MGLPacket *pkt,
                    const void *payload,
                    uint32_t payload_bytes);

int mglRecPushDraw(MGLRecorder *rec,
                   MGLFrontendState *fe,
                   uint8_t prim_mode,
                   uint32_t first,
                   uint32_t count,
                   uint32_t instances,
                   uint32_t base_instance);

int mglRecPushDrawFlags(MGLRecorder *rec,
                        MGLFrontendState *fe,
                        uint8_t prim_mode,
                        uint16_t flags,
                        uint32_t first,
                        uint32_t count,
                        uint32_t instances,
                        uint32_t base_instance);

int mglRecPushDrawIndexed(MGLRecorder *rec,
                          MGLFrontendState *fe,
                          uint8_t prim_mode,
                          uint16_t flags,
                          uint32_t count,
                          uint32_t instances,
                          int32_t base_vertex,
                          uint32_t index_offset);

int mglRecPushMultiDraw(MGLRecorder *rec,
                        MGLFrontendState *fe,
                        uint8_t prim_mode,
                        const MGLPayloadMultiDraw *items,
                        uint32_t draw_count,
                        uint32_t base_instance);

int mglRecPushMultiDrawIndexed(MGLRecorder *rec,
                               MGLFrontendState *fe,
                               uint8_t prim_mode,
                               uint16_t flags,
                               const MGLPayloadMultiDrawIndexed *items,
                               uint32_t draw_count,
                               uint32_t base_instance);

int mglRecPushDrawIndirect(MGLRecorder *rec,
                           MGLFrontendState *fe,
                           uint8_t prim_mode,
                           uint16_t flags,
                           MGLResourceId indirect_buf,
                           uint32_t offset,
                           bool indexed);

int mglRecPushDrawIndirectWithId(MGLRecorder *rec,
                                 MGLFrontendState *fe,
                                 uint8_t prim_mode,
                                 uint16_t flags,
                                 MGLResourceId indirect_buf,
                                 uint32_t offset,
                                 bool indexed,
                                 uint32_t draw_id);

int mglRecPushDispatch(MGLRecorder *rec,
                       MGLFrontendState *fe,
                       uint32_t gx,
                       uint32_t gy,
                       uint32_t gz);

int mglRecPushDispatchIndirect(MGLRecorder *rec,
                               MGLFrontendState *fe,
                               MGLResourceId indirect_buf,
                               uint32_t offset);

int mglRecPushClear(MGLRecorder *rec,
                    MGLFrontendState *fe,
                    const MGLPayloadClear *clear_payload);

int mglRecPushClearFramebuffer(MGLRecorder *rec,
                               const MGLBlockFramebuffer *fb,
                               const MGLPayloadClear *clear_payload);

int mglRecPushCopyBuffer(MGLRecorder *rec,
                         const MGLPayloadCopyBuf64 *copy_payload);

int mglRecPushCopyImage(MGLRecorder *rec,
                        const MGLPayloadCopyImage *copy_payload);

int mglRecPushUpdateTexture(MGLRecorder *rec,
                            const MGLPayloadUpdateTex *update_payload);

int mglRecPushGenerateMipmap(MGLRecorder *rec, MGLResourceId tex_id);

int mglRecPushMemoryBarrier(MGLRecorder *rec, bool texture_only, uint32_t scope_bits);

int mglRecPushInvalidateFramebuffer(MGLRecorder *rec,
                                    const MGLPayloadInvalidate *inv_payload);

int mglRecPushBlitFramebuffer(MGLRecorder *rec,
                              MGLFrontendState *fe,
                              MGLResourceId src_tex,
                              MGLResourceId dst_tex,
                              const MGLPayloadBlit *blit_payload);

int mglRecPushQueryBegin(MGLRecorder *rec,
                         uint32_t query_id,
                         uint32_t target,
                         uint32_t index);

int mglRecPushQueryEnd(MGLRecorder *rec,
                       uint32_t query_id,
                       uint32_t target,
                       uint32_t index);

int mglRecPushQueryCounter(MGLRecorder *rec,
                           uint32_t query_id,
                           uint32_t target);

int mglRecPushXfbControl(MGLRecorder *rec,
                         MGLPacketKind xfb_kind,
                         uint32_t prim_mode);

int mglRecPushSignal(MGLRecorder *rec, MGLTimelineValue timeline_value);
int mglRecPushPresent(MGLRecorder *rec, MGLFrontendState *fe);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_RECORDER_H */
