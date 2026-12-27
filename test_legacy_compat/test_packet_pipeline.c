/* SPDX-License-Identifier: LGPL-3.0-only
 * End-to-end GPU-free v2 pipeline test:
 *   MemoryPool (UMA upload ring + size-class recycling)
 *   Frontend (BlockPool + FrontendState + Recorder)
 *     -> Lowering (lower_packet + lower_pso_key)
 *     -> Backend (Executor + HazardTracker + EncoderShadow + ResourceTable)
 */
#include "block_pool.h"
#include "encoder_shadow.h"
#include "executor.h"
#include "fe_state.h"
#include "hazard_tracker.h"
#include "lower_packet.h"
#include "memory_pool.h"
#include "recorder.h"
#include "resource_table.h"
#include "retire_queue.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Dry-run timeline stubs so test_packet_pipeline links with zero Metal frameworks. */
MGLTimelineValue mglTimelineCompletedValue(const MGLTimeline *tl) {
    (void)tl;
    return 0;
}
bool mglTimelineEncodeSignal(MGLTimeline *tl, void *mtl_cb, MGLTimelineValue val) {
    (void)tl;
    (void)mtl_cb;
    (void)val;
    return true;
}

static void test_memory_pool(void) {
    MGLRetireQueue *rq = mglRetireQueueCreate();
    assert(rq != NULL);

    /* 4 KB ring for wrap + overflow testing (dry-run malloc-backed). */
    MGLMemoryPool *mp = mglMemoryPoolCreate(NULL, 4096, rq);
    assert(mp != NULL);

    MGLUploadSlice s1, s2, s3, s4;
    assert(mglMemoryPoolAllocUpload(mp, 1000, 256, 1, &s1));
    assert(!s1.is_overflow && s1.offset == 0 && s1.cpu_ptr != NULL);
    memset(s1.cpu_ptr, 0xAA, 1000);

    assert(mglMemoryPoolAllocUpload(mp, 2000, 256, 1, &s2));
    assert(!s2.is_overflow && s2.offset == 1024);

    mglMemoryPoolMarkRingFence(mp, 1);

    /* Remaining space in 4096 ring is 4096 - 3072 = 1024; asking 1500 overflows. */
    assert(mglMemoryPoolAllocUpload(mp, 1500, 256, 2, &s3));
    assert(s3.is_overflow && s3.cpu_ptr != NULL);
    assert(mglRetireQueuePendingCount(rq) == 1);

    /* Reclaim timeline 1 -> frees first 3072 bytes; next 1500 wraps to offset 0. */
    mglMemoryPoolReclaim(mp, 1);
    assert(mglMemoryPoolAllocUpload(mp, 1500, 256, 3, &s4));
    assert(!s4.is_overflow && s4.offset == 0);

    /* Size-class buffer acquire + timeline-gated recycle. */
    MGLPoolBuffer b1, b2, b3;
    assert(mglMemoryPoolAcquireBuffer(mp, 5000, true, 1, &b1));
    assert(b1.is_shared && b1.capacity == 8192 && b1.cpu_ptr != NULL);
    mglMemoryPoolRecycleBuffer(mp, &b1, 5);

    /* Before timeline 5 completes, cannot reuse b1 -> miss. */
    assert(mglMemoryPoolAcquireBuffer(mp, 5000, true, 4, &b2));
    assert(b2.mtl_buffer != b1.mtl_buffer);

    /* Once timeline 5 completes, reuses b1 -> hit! */
    assert(mglMemoryPoolAcquireBuffer(mp, 5000, true, 5, &b3));
    assert(b3.mtl_buffer == b1.mtl_buffer);

    mglMemoryPoolRecycleBuffer(mp, &b2, 6);
    mglMemoryPoolRecycleBuffer(mp, &b3, 6);

    MGLMemoryPoolStats st = mglMemoryPoolGetStats(mp);
    assert(st.ring_allocs == 3);
    assert(st.ring_overflows == 1);
    assert(st.ring_wraps >= 1);
    assert(st.pool_hits == 1);
    assert(st.pool_misses == 2);

    mglMemoryPoolDestroy(mp);
    mglRetireQueueDestroy(rq);
    printf("  [PASS] memory_pool (ring wrap/overflow/reclaim + size-class recycle)\n");
}

static void test_memory_pool_cursors_and_encode_ring(void) {
    MGLRetireQueue *rq = mglRetireQueueCreate();
    assert(rq != NULL);

    /* 1. Zero-byte fence on a full ring must NOT falsely free live bytes. */
    MGLMemoryPool *mp = mglMemoryPoolCreate(NULL, 4096, rq);
    assert(mp != NULL);
    mglMemoryPoolMarkRingFenceAt(mp, 1, 0);
    MGLUploadSlice full1, ov1;
    assert(mglMemoryPoolAllocUploadEx(mp, 4096, 16, 2, false, &full1));
    assert(!full1.is_overflow && full1.offset == 0);
    const uint64_t cur_full = mglMemoryPoolGetUploadCursor(mp);
    assert(cur_full == 4096);
    memset(full1.cpu_ptr, 0x5A, 4096);

    /* Reclaiming tl=1 (fenced at cursor 0) leaves [0..4096) live -> must overflow. */
    mglMemoryPoolReclaim(mp, 1);
    assert(mglMemoryPoolAllocUploadEx(mp, 256, 16, 3, false, &ov1));
    assert(ov1.is_overflow && ov1.cpu_ptr != NULL);
    /* Caller owns overflow when retire_overflow_on_pool == false. */
    assert(mglRetireQueuePendingCount(rq) == 0);
    free(ov1.cpu_ptr);

    /* Fence up to cur_full, reclaim, and verify ring is reusable again. */
    mglMemoryPoolMarkRingFenceAt(mp, 2, cur_full);
    mglMemoryPoolReclaim(mp, 2);
    MGLUploadSlice after_full;
    assert(mglMemoryPoolAllocUploadEx(mp, 4096, 16, 4, true, &after_full));
    assert(!after_full.is_overflow && after_full.offset == 0);
    mglMemoryPoolMarkRingFenceAt(mp, 3, mglMemoryPoolGetUploadCursor(mp));
    mglMemoryPoolReclaim(mp, 3);

    /* 2. Partial cursor fence precision: reclaim S1 without overwriting live S2. */
    MGLUploadSlice s1, s2, s3, s4;
    assert(mglMemoryPoolAllocUploadEx(mp, 2048, 16, 4, true, &s1));
    assert(!s1.is_overflow && s1.offset == 0);
    const uint64_t c1 = mglMemoryPoolGetUploadCursor(mp);
    memset(s1.cpu_ptr, 0x11, 2048);

    assert(mglMemoryPoolAllocUploadEx(mp, 2048, 16, 5, true, &s2));
    assert(!s2.is_overflow && s2.offset == 2048);
    const uint64_t c2 = mglMemoryPoolGetUploadCursor(mp);
    memset(s2.cpu_ptr, 0x22, 2048);

    mglMemoryPoolMarkRingFenceAt(mp, 4, c1);
    mglMemoryPoolReclaim(mp, 4);

    /* S1's 2048 bytes are free, S2's [2048..4096) are still live. */
    assert(mglMemoryPoolAllocUploadEx(mp, 2048, 16, 6, true, &s3));
    assert(!s3.is_overflow && s3.offset == 0);
    memset(s3.cpu_ptr, 0x33, 2048);
    /* S2 must be untouched! */
    for (size_t i = 0; i < 2048; ++i) {
        assert(s2.cpu_ptr[i] == 0x22);
    }
    /* Ring is full again (S2 + S3) -> s4 must overflow. */
    assert(mglMemoryPoolAllocUploadEx(mp, 64, 16, 7, true, &s4));
    assert(s4.is_overflow);

    /* Fence S2 (and S3), reclaim, verify encode ring is completely isolated. */
    mglMemoryPoolMarkRingFenceAt(mp, 5, c2);
    mglMemoryPoolReclaim(mp, 5);
    MGLUploadSlice enc1;
    assert(mglMemoryPoolAllocEncodeUpload(mp, 512, 16, 8, &enc1));
    assert(!enc1.is_overflow && enc1.mtl_buffer != s1.mtl_buffer);
    mglMemoryPoolMarkEncodeRingFence(mp, 8);

    mglMemoryPoolDestroy(mp);
    mglRetireQueueDestroy(rq);
    printf("  [PASS] memory_pool_cursors_and_encode_ring (zero-byte fence, partial cursor, overflow ownership, encode isolation)\n");
}

static const void *pool_lookup_cb(const void *store, MGLBlockKind kind, MGLBlockId id) {
    return mglBlockPoolGet((const MGLBlockPool *)store, kind, id);
}

static int dummy_pso_std = 1;
static int dummy_pso_mesh = 2;
static int dummy_ds = 3;

static const void *resolve_pso_cb(void *user, const MGLPsoKey *key, bool is_mesh_gs) {
    (void)user;
    (void)key;
    return is_mesh_gs ? (const void *)&dummy_pso_mesh : (const void *)&dummy_pso_std;
}

static const void *resolve_ds_cb(void *user, const MGLDepthStencilKey *key) {
    (void)user;
    (void)key;
    return (const void *)&dummy_ds;
}

typedef struct DrainBridge {
    MGLExecutor *exec;
    int          status;
} DrainBridge;

static void recorder_drain_cb(void *user,
                              const MGLPacketChunk *chunk,
                              const MGLBlockPool *pool) {
    DrainBridge *br = (DrainBridge *)user;
    int rc = mglExecutorExecutePackets(br->exec,
                                       chunk->packets,
                                       chunk->packet_count,
                                       chunk->payload,
                                       chunk->payload_used,
                                       pool_lookup_cb,
                                       pool);
    if (rc != 0) br->status = rc;
}

static void test_end_to_end_pipeline(void) {
    MGLBlockPool *bp = mglBlockPoolCreate();
    MGLFrontendState fe;
    mglFeStateInit(&fe, false);

    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    MGLRetireQueue *rq = mglRetireQueueCreate();
    MGLMemoryPool *mp = mglMemoryPoolCreate(NULL, 16384, rq);

    int fake_vbo = 10, fake_ebo = 11, fake_rt = 12, fake_uni = 13;
    MGLResourceId vbo_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_vbo, 4096, true);
    MGLResourceId ebo_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_ebo, 2048, true);
    MGLResourceId rt_id  = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &fake_rt, 65536, false);
    MGLResourceId uni_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_uni, 4096, true);

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.resolve_pso = resolve_pso_cb;
    hooks.resolve_ds  = resolve_ds_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, mp, NULL, &hooks);
    assert(exec != NULL);

    DrainBridge bridge = {exec, 0};
    MGLRecorder *rec = mglRecorderCreate(bp, recorder_drain_cb, &bridge, false);
    assert(rec != NULL);

    /* Configure frontend state */
    fe.vertex_input.bindings[0].buffer_id = vbo_id;
    fe.vertex_input.bindings[0].stride = 32;
    fe.vertex_input.used_binding_mask = 1u;
    fe.vertex_input.element_buffer_id = ebo_id;
    fe.framebuffer.is_default_fbo = 0;
    fe.framebuffer.color[0].texture_id = rt_id;
    fe.framebuffer.color_attachment_mask = 1u;
    fe.program.executable_id[0] = 1;
    fe.program.active_stage_mask = (1u << 0) | (1u << 4);
    fe.uniforms.arena_buffer_id = uni_id;
    fe.uniforms.vs_offset = 0u;
    fe.uniforms.vs_size = 64u;
    fe.uniforms.fs_offset = 0u;
    fe.uniforms.fs_size = 64u;
    fe.dirty_block_mask |= (1u << MGL_BLK_VERTEX_INPUT) | (1u << MGL_BLK_FRAMEBUFFER) |
                           (1u << MGL_BLK_PROGRAM) | (1u << MGL_BLK_UNIFORMS);

    mglExecutorBeginCommandBuffer(exec, NULL);

    /* 1. Clear */
    MGLPayloadClear clr;
    memset(&clr, 0, sizeof(clr));
    clr.clear_mask = 0x4000u; /* GL_COLOR_BUFFER_BIT */
    assert(mglRecPushClear(rec, &fe, &clr) == 0);

    /* 2. Sodium MultiDrawIndexed: 4 sub-draws in 1 packet */
    MGLPayloadMultiDrawIndexed items[4] = {
        {36, 0, 0},
        {36, 72, 24},
        {36, 144, 48},
        {36, 216, 72},
    };
    assert(mglRecPushMultiDrawIndexed(rec, &fe, 0x0004, 0, items, 4, 0) == 0);

    /* 3. Second Draw with same PSO -> verifies EncoderShadow PSO dedup! */
    assert(mglRecPushDraw(rec, &fe, 0x0004, 0, 6, 1, 0) == 0);

    /* 4. Switch to GS program -> routed to MGL_OP_RENDER_MESH_GS! */
    fe.program.executable_id[3] = 2;
    fe.program.active_stage_mask |= (1u << 3);
    fe.dirty_block_mask |= (1u << MGL_BLK_PROGRAM);
    assert(mglRecPushDraw(rec, &fe, 0x0004, 0, 12, 1, 0) == 0);

    /* 5. Compute dispatch -> splits Render -> Compute */
    assert(mglRecPushDispatch(rec, &fe, 8, 8, 1) == 0);

    /* 6. Blit copy -> splits Compute -> Blit */
    MGLPayloadCopyBuf64 cp = {vbo_id, ebo_id, 0, 0, 256};
    assert(mglRecPushCopyBuffer(rec, &cp) == 0);

    /* 7. Signal + Present */
    assert(mglRecPushSignal(rec, 1) == 0);
    assert(mglRecPushPresent(rec, &fe) == 0);

    /* Drain all recorded packets into Executor */
    mglRecorderFlush(rec);
    mglExecutorEndCommandBuffer(exec);
    assert(bridge.status == 0);

    MGLExecutorStats st = mglExecutorGetStats(exec);
    assert(st.packets_executed == 8);
    assert(st.multi_draw_batches == 1);
    assert(st.draws_issued == 5);     /* 4 from MultiDraw + 1 Draw */
    assert(st.mesh_gs_draws == 1);    /* 1 Mesh Shader GS draw */
    assert(st.compute_dispatches == 1);
    assert(st.blit_copies == 1);
    assert(st.timeline_signals == 1);
    assert(st.presents == 1);
    assert(st.passes_opened == 3);    /* Render + Compute + Blit */

    const MGLShadowStats sh_stats = mglExecutorGetShadow(exec)->stats;
    assert(sh_stats.pso_set == 2);     /* std PSO + mesh GS PSO */
    assert(sh_stats.pso_skipped == 1); /* second std draw skipped PSO bind */
    assert(sh_stats.buffer_set >= 3);  /* VBO + VS/FS uniform arena */
    assert(sh_stats.buffer_skipped >= 3); /* deduped on subsequent draws */
    assert(sh_stats.draw_calls == 5);
    assert(sh_stats.mesh_draw_calls == 1);

    /* Release frontend state & recorder; verify zero leaked blocks */
    mglRecorderDestroy(rec);
    mglFeStateDestroy(&fe, bp);
    uint32_t live = 999;
    mglBlockPoolStats(bp, NULL, NULL, &live);
    assert(live == 0);

    mglExecutorDestroy(exec);
    mglMemoryPoolDestroy(mp);
    mglRetireQueueDestroy(rq);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    mglBlockPoolDestroy(bp);

    printf("  [PASS] packet_pipeline (packets=%llu, draws=%llu, multi=%llu, mesh_gs=%llu, passes=%llu, pso_skip=%llu)\n",
           (unsigned long long)st.packets_executed,
           (unsigned long long)st.draws_issued,
           (unsigned long long)st.multi_draw_batches,
           (unsigned long long)st.mesh_gs_draws,
           (unsigned long long)st.passes_opened,
           (unsigned long long)sh_stats.pso_skipped);
}

static uint32_t g_tex_updates = 0;
static uint32_t g_mipmaps = 0;
static uint32_t g_barriers = 0;

static void test_blit_update_tex_cb(void *user, void *mtl_blit_encoder,
                                    const void *src_buf_mtl, uint64_t src_off,
                                    uint32_t bytes_per_row, uint32_t bytes_per_image,
                                    const void *dst_tex_mtl,
                                    uint32_t level, uint32_t slice,
                                    uint32_t x, uint32_t y, uint32_t z,
                                    uint32_t w, uint32_t h, uint32_t d) {
    (void)user; (void)mtl_blit_encoder; (void)src_buf_mtl; (void)src_off;
    (void)bytes_per_row; (void)bytes_per_image; (void)dst_tex_mtl;
    (void)level; (void)slice; (void)x; (void)y; (void)z; (void)w; (void)h; (void)d;
    g_tex_updates++;
}

static void test_blit_mipmaps_cb(void *user, void *mtl_blit_encoder, const void *tex_mtl) {
    (void)user; (void)mtl_blit_encoder; (void)tex_mtl;
    g_mipmaps++;
}

static void test_barrier_cb(void *user, MGLPassKind kind, void *mtl_encoder,
                            bool buffers, bool textures) {
    (void)user; (void)kind; (void)mtl_encoder; (void)buffers; (void)textures;
    g_barriers++;
}

static int dummy_enc_tag = 42;
static void *test_begin_render_cb(void *user, void *cb, MGLBlockId fb, bool clr, const MGLPayloadClear *c) {
    (void)user; (void)cb; (void)fb; (void)clr; (void)c;
    return &dummy_enc_tag;
}
static void *test_begin_blit_cb(void *user, void *cb) {
    (void)user; (void)cb;
    return &dummy_enc_tag;
}

static uint32_t g_dispatch_indirect = 0;
static uint32_t g_blit_fb = 0;
static uint32_t g_queries = 0;
static uint32_t g_xfbs = 0;
static void test_dispatch_indirect_cb(void *user, void *mtl_compute_encoder,
                                      const MGLBlockProgram *prog,
                                      const MGLBlockResources *res,
                                      const MGLBlockUniforms *uni,
                                      const void *indirect_buf_mtl,
                                      uint64_t offset) {
    (void)user; (void)mtl_compute_encoder; (void)prog; (void)res; (void)uni;
    (void)indirect_buf_mtl; (void)offset;
    g_dispatch_indirect++;
}
static void test_blit_fb_cb(void *user, void *mtl_blit_encoder,
                            const void *src_tex_mtl, const void *dst_tex_mtl,
                            const MGLPayloadBlit *blit) {
    (void)user; (void)mtl_blit_encoder; (void)src_tex_mtl; (void)dst_tex_mtl; (void)blit;
    g_blit_fb++;
}
static void test_query_cb(void *user, MGLLoweredOpKind kind,
                          void *mtl_cb, void *mtl_encoder,
                          uint32_t query_id, uint32_t target, uint32_t index) {
    (void)user; (void)kind; (void)mtl_cb; (void)mtl_encoder;
    (void)query_id; (void)target; (void)index;
    g_queries++;
}
static void test_xfb_cb(void *user, uint32_t pkt_kind, uint32_t prim_mode) {
    (void)user; (void)pkt_kind; (void)prim_mode;
    g_xfbs++;
}
static void *test_begin_compute_cb(void *user, void *cb) {
    (void)user; (void)cb;
    return &dummy_enc_tag;
}

static void test_extended_packets(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int fake_ring = 1, fake_tex = 2, fake_ind = 3;
    MGLResourceId ring_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_ring, 4096, true);
    MGLResourceId tex_id  = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &fake_tex, 65536, false);
    MGLResourceId ind_id  = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_ind, 256, true);

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.resolve_pso = resolve_pso_cb;
    hooks.begin_render_pass = test_begin_render_cb;
    hooks.begin_compute_pass = test_begin_compute_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    hooks.blit_update_texture = test_blit_update_tex_cb;
    hooks.blit_generate_mipmaps = test_blit_mipmaps_cb;
    hooks.blit_framebuffer = test_blit_fb_cb;
    hooks.query_control = test_query_cb;
    hooks.xfb_control = test_xfb_cb;
    hooks.emit_barrier = test_barrier_cb;
    hooks.dispatch_compute_indirect = test_dispatch_indirect_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    uint8_t payload[1024];
    memset(payload, 0, sizeof(payload));
    MGLPayloadMultiDraw md[2] = {{0, 3}, {3, 6}};
    memcpy(payload, md, sizeof(md));
    MGLPayloadUpdateTex ut;
    memset(&ut, 0, sizeof(ut));
    ut.dst_tex = tex_id;
    ut.src_ring_buf = ring_id;
    ut.width = 16; ut.height = 16; ut.depth = 1;
    ut.bytes_per_row = 64; ut.bytes_per_image = 1024;
    uint32_t ut_off = 64;
    memcpy(payload + ut_off, &ut, sizeof(ut));
    MGLPayloadBlit bl = {
        .src_x0 = 0, .src_y0 = 0, .src_x1 = 16, .src_y1 = 16,
        .dst_x0 = 0, .dst_y0 = 0, .dst_x1 = 16, .dst_y1 = 16,
        .mask = 0x4000u, .filter = 0x2600u,
    };
    uint32_t bl_off = 160;
    memcpy(payload + bl_off, &bl, sizeof(bl));

    MGLPacket pkts[11];
    memset(pkts, 0, sizeof(pkts));
    pkts[0].kind = MGL_PKT_QUERY_BEGIN;
    pkts[0].u.resource.res_id = 1u;

    pkts[1].kind = MGL_PKT_XFB_BEGIN;
    pkts[1].u.resource.arg0 = 0x0004u;

    pkts[2].kind = MGL_PKT_MULTI_DRAW;
    pkts[2].prim_mode = 0x0004;
    pkts[2].payload_offset = 0;
    pkts[2].u.multi.draw_count = 2;

    pkts[3].kind = MGL_PKT_DRAW_INDIRECT;
    pkts[3].prim_mode = 0x0004;
    pkts[3].u.indirect.buf = ind_id;
    pkts[3].u.indirect.offset = 0;

    pkts[4].kind = MGL_PKT_XFB_END;

    pkts[5].kind = MGL_PKT_QUERY_END;
    pkts[5].u.resource.res_id = 1u;

    pkts[6].kind = MGL_PKT_DISPATCH_INDIRECT;
    pkts[6].u.indirect.buf = ind_id;
    pkts[6].u.indirect.offset = 16;

    /* Emit memory barrier inside the compute pass so hooks.emit_barrier is exercised. */
    pkts[7].kind = MGL_PKT_MEMORY_BARRIER;
    pkts[7].u.resource.arg0 = 3u;

    pkts[8].kind = MGL_PKT_UPDATE_TEXTURE;
    pkts[8].payload_offset = ut_off;

    pkts[9].kind = MGL_PKT_GENERATE_MIPMAP;
    pkts[9].u.resource.res_id = tex_id;

    pkts[10].kind = MGL_PKT_BLIT_FRAMEBUFFER;
    pkts[10].payload_offset = bl_off;
    pkts[10].u.copy_buf.src = tex_id;
    pkts[10].u.copy_buf.dst = tex_id;

    g_tex_updates = 0; g_mipmaps = 0; g_barriers = 0; g_dispatch_indirect = 0;
    g_blit_fb = 0; g_queries = 0; g_xfbs = 0;
    mglExecutorBeginCommandBuffer(exec, NULL);
    assert(mglExecutorExecutePackets(exec, pkts, 11, payload, sizeof(payload), NULL, NULL) == 0);
    mglExecutorEndCommandBuffer(exec);

    MGLExecutorStats st = mglExecutorGetStats(exec);
    assert(st.multi_draw_batches == 1);
    assert(st.draws_issued == 3); /* 2 multi_draw + 1 draw_indirect */
    assert(st.compute_dispatches == 1 && g_dispatch_indirect == 1);
    assert(st.barriers_emitted == 1 && g_barriers == 1);
    assert(st.blit_copies == 3 && g_tex_updates == 1 && g_mipmaps == 1 && g_blit_fb == 1);
    assert(st.queries_executed == 2 && g_queries == 2);
    assert(st.xfb_ops == 2 && g_xfbs == 2);
    assert(st.passes_opened == 3); /* Render -> Compute -> Blit */

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] extended_packets (multi_draw + draw/dispatch_indirect + barrier + update_tex + mipmap + blit_fb + query + xfb)\n");
}

static uint32_t g_dispatch_gx = 0, g_dispatch_gy = 0, g_dispatch_gz = 0;
static void test_dispatch_compute_cb(void *user, void *mtl_compute_encoder,
                                     uint32_t gx, uint32_t gy, uint32_t gz) {
    (void)user; (void)mtl_compute_encoder;
    g_dispatch_gx = gx;
    g_dispatch_gy = gy;
    g_dispatch_gz = gz;
}

static void test_null_buffer_guards_and_dispatch_gz(void) {
    /* 1a. Direct EncoderShadow missing-PSO guard (must not dereference encoder). */
    MGLEncoderShadow sh;
    memset(&sh, 0, sizeof(sh));
    mglEncoderShadowReset(&sh, &dummy_enc_tag);
    mglEncoderShadowDrawPrimitives(&sh, 0x0004u, 0u, 3u, 1u, 0u);
    mglEncoderShadowDrawIndexedPrimitives(&sh, 0x0004u, 6u, 0x1403u, &dummy_enc_tag, 0u, 1u, 0, 0u);
    mglEncoderShadowDrawMeshThreadgroups(&sh, 1u, 1u, 1u, 1u, 1u, 1u, 32u, 1u, 1u);
    assert(sh.stats.draw_calls == 0 && sh.stats.mesh_draw_calls == 0);
    assert(sh.stats.draw_skipped_missing_pso == 3);

    /* 1b. Direct EncoderShadow null-buffer guards with valid PSO. */
    assert(mglEncoderShadowSetPSO(&sh, &dummy_pso_std) == true);
    mglEncoderShadowDrawIndexedPrimitives(&sh, 0x0004u, 6u, 0x1403u, NULL, 0u, 1u, 0, 0u);
    mglEncoderShadowDrawPrimitivesIndirect(&sh, 0x0004u, NULL, 0u);
    mglEncoderShadowDrawIndexedPrimitivesIndirect(&sh, 0x0004u, 0x1403u, NULL, 0u, &dummy_enc_tag, 0u);
    mglEncoderShadowDrawIndexedPrimitivesIndirect(&sh, 0x0004u, 0x1403u, &dummy_enc_tag, 0u, NULL, 0u);
    assert(sh.stats.draw_calls == 0);
    assert(sh.stats.draw_skipped_missing_ibo == 2);
    assert(sh.stats.draw_skipped_missing_indirect == 2);

    /* 2. Executor null-IBO / null-indirect guards + MGL_OP_COMPUTE_DISPATCH groups_z. */
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int fake_ind = 99;
    MGLResourceId ind_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_ind, 256, true);

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.resolve_pso = resolve_pso_cb;
    hooks.begin_render_pass = test_begin_render_cb;
    hooks.begin_compute_pass = test_begin_compute_cb;
    hooks.dispatch_compute = test_dispatch_compute_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    MGLPayloadMultiDrawIndexed mdi[2] = {{6, 0, 0}, {6, 12, 4}};
    uint8_t payload[64];
    memset(payload, 0, sizeof(payload));
    memcpy(payload, mdi, sizeof(mdi));

    MGLPacket pkts[5];
    memset(pkts, 0, sizeof(pkts));
    /* Indexed draw with no bound vertex_input / element_buffer_id == 0 */
    pkts[0].kind = MGL_PKT_DRAW_INDEXED;
    pkts[0].prim_mode = 0x0004u;
    pkts[0].flags = MGL_PKT_FLAG_INDEX_U16;
    pkts[0].u.indexed.count = 6;
    pkts[0].u.indexed.instances = 1;

    /* Multi-draw indexed (2 sub-draws) with missing IBO */
    pkts[1].kind = MGL_PKT_MULTI_DRAW_INDEXED;
    pkts[1].prim_mode = 0x0004u;
    pkts[1].flags = MGL_PKT_FLAG_INDEX_U16;
    pkts[1].payload_offset = 0;
    pkts[1].u.multi.draw_count = 2;

    /* Indirect non-indexed draw with missing indirect buffer */
    pkts[2].kind = MGL_PKT_DRAW_INDIRECT;
    pkts[2].prim_mode = 0x0004u;
    pkts[2].u.indirect.buf = 0;

    /* Indirect indexed draw with valid indirect buffer but missing IBO */
    pkts[3].kind = MGL_PKT_DRAW_INDIRECT;
    pkts[3].prim_mode = 0x0004u;
    pkts[3].flags = MGL_PKT_FLAG_INDEX_U16;
    pkts[3].u.indirect.buf = ind_id;
    pkts[3].u.indirect.max_draws = 1u;

    /* Compute dispatch verifying groups_z (op.arg3) forwarding */
    pkts[4].kind = MGL_PKT_DISPATCH;
    pkts[4].u.dispatch.groups_x = 4;
    pkts[4].u.dispatch.groups_y = 5;
    pkts[4].u.dispatch.groups_z = 7;

    g_dispatch_gx = g_dispatch_gy = g_dispatch_gz = 0;
    mglExecutorBeginCommandBuffer(exec, NULL);
    assert(mglExecutorExecutePackets(exec, pkts, 5, payload, sizeof(payload), NULL, NULL) == 0);
    mglExecutorEndCommandBuffer(exec);

    MGLExecutorStats st = mglExecutorGetStats(exec);
    assert(st.draws_issued == 0);
    assert(st.draw_skipped_missing_ibo == 3);      /* 1 draw_indexed + 1 multi_draw_indexed + 1 indirect_indexed */
    assert(st.draw_skipped_missing_indirect == 1); /* 1 indirect missing buf */
    assert(st.compute_dispatches == 1);
    assert(g_dispatch_gx == 4 && g_dispatch_gy == 5 && g_dispatch_gz == 7);

    /* 3. Executor missing-PSO guard when resolve_pso returns NULL. */
    MGLExecutorHooks no_pso_hooks;
    memset(&no_pso_hooks, 0, sizeof(no_pso_hooks));
    no_pso_hooks.begin_render_pass = test_begin_render_cb;
    MGLExecutor *exec_no_pso = mglExecutorCreate(rt, ht, NULL, NULL, &no_pso_hooks);
    assert(exec_no_pso != NULL);
    MGLPacket draw_pkt;
    memset(&draw_pkt, 0, sizeof(draw_pkt));
    draw_pkt.kind = MGL_PKT_DRAW;
    draw_pkt.prim_mode = 0x0004u;
    draw_pkt.u.draw.count = 3;
    draw_pkt.u.draw.instances = 1;
    mglExecutorBeginCommandBuffer(exec_no_pso, NULL);
    assert(mglExecutorExecutePackets(exec_no_pso, &draw_pkt, 1, NULL, 0, NULL, NULL) == 0);
    mglExecutorEndCommandBuffer(exec_no_pso);
    MGLExecutorStats st_no_pso = mglExecutorGetStats(exec_no_pso);
    assert(st_no_pso.draws_issued == 0 && st_no_pso.draw_skipped_missing_pso == 1);
    mglExecutorDestroy(exec_no_pso);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] null_buffer_guards_and_dispatch_gz (pso_skip=%llu, ibo_skip=%llu, ind_skip=%llu, gz=%u)\n",
           (unsigned long long)st_no_pso.draw_skipped_missing_pso,
           (unsigned long long)st.draw_skipped_missing_ibo,
           (unsigned long long)st.draw_skipped_missing_indirect,
           g_dispatch_gz);
}

static void test_render_barrier_splits_and_ro_storage(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int fake_ssbo = 10, fake_img = 11;
    MGLResourceId ssbo_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_ssbo, 4096, true);
    MGLResourceId img_id  = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &fake_img, 4096, false);

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.resolve_pso = resolve_pso_cb;
    hooks.begin_render_pass = test_begin_render_cb;
    hooks.emit_barrier = test_barrier_cb;

    struct {
        MGLBlockResources ro;
        MGLBlockResources rw;
    } blocks;
    memset(&blocks, 0, sizeof(blocks));
    blocks.ro.buffer_slot_count = 1u;
    blocks.ro.buffer_slots[0].buffer_id = ssbo_id;
    blocks.ro.buffer_slots[0].stage = MGL_ABI_STAGE_FS;
    blocks.ro.buffer_slots[0].access_kind = 1u; /* storage_ro */
    blocks.ro.texture_slot_count = 1u;
    blocks.ro.texture_slots[0].texture_id = img_id;
    blocks.ro.texture_slots[0].stage = MGL_ABI_STAGE_FS;
    blocks.ro.texture_slots[0].flags =
        MGL_ABI_TEX_FLAG_STORAGE_IMAGE | MGL_ABI_TEX_FLAG_STORAGE_IMAGE_RO;

    blocks.rw = blocks.ro;
    blocks.rw.buffer_slots[0].access_kind = 2u; /* storage_rw */

    MGLBlockLookupFn lookup = NULL;
    /* Use a tiny static-like helper via test_ro_rw_lookup below. */
    (void)lookup;

    /* 1. Consecutive read-only SSBO + read-only storage image draws:
     *    1 render pass, 0 barriers, 0 emit_barrier calls. */
    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    MGLPacket ro_pkts[2];
    memset(ro_pkts, 0, sizeof(ro_pkts));
    for (int i = 0; i < 2; i++) {
        ro_pkts[i].kind = MGL_PKT_DRAW;
        ro_pkts[i].prim_mode = 0x0004u;
        ro_pkts[i].u.draw.count = 3;
        ro_pkts[i].u.draw.instances = 1;
        ro_pkts[i].sv.blk[MGL_BLK_RESOURCES] = 1u;
    }
    extern const void *test_ro_rw_block_lookup(const void *store, MGLBlockKind kind, MGLBlockId id);
    g_barriers = 0;
    mglExecutorBeginCommandBuffer(exec, NULL);
    assert(mglExecutorExecutePackets(exec, ro_pkts, 2, NULL, 0, test_ro_rw_block_lookup, &blocks) == 0);
    mglExecutorEndCommandBuffer(exec);
    MGLExecutorStats st_ro = mglExecutorGetStats(exec);
    assert(st_ro.passes_opened == 1);
    assert(st_ro.barriers_emitted == 0 && g_barriers == 0);

    /* 2. Draw 0 writes SSBO (access_kind=2), Draw 1 and Draw 2 read it (access_kind=1):
     *    Draw 1 lowers render barrier to a render-pass split (passes_opened == 2,
     *    hooks.emit_barrier NOT called on render encoder), Draw 2 stays in pass 2. */
    MGLPacket rw_pkts[3];
    memset(rw_pkts, 0, sizeof(rw_pkts));
    for (int i = 0; i < 3; i++) {
        rw_pkts[i].kind = MGL_PKT_DRAW;
        rw_pkts[i].prim_mode = 0x0004u;
        rw_pkts[i].u.draw.count = 3;
        rw_pkts[i].u.draw.instances = 1;
        rw_pkts[i].sv.blk[MGL_BLK_RESOURCES] = (i == 0) ? 2u : 1u;
    }
    g_barriers = 0;
    mglExecutorBeginCommandBuffer(exec, NULL);
    assert(mglExecutorExecutePackets(exec, rw_pkts, 3, NULL, 0, test_ro_rw_block_lookup, &blocks) == 0);
    mglExecutorEndCommandBuffer(exec);
    MGLExecutorStats st_rw = mglExecutorGetStats(exec);
    assert(st_rw.passes_opened == st_ro.passes_opened + 2);
    assert(st_rw.barriers_emitted == 1);
    assert(g_barriers == 0); /* Render pass never calls MTLRenderCommandEncoder::memoryBarrier */

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] render_barrier_splits_and_ro_storage (ro_passes=%llu, rw_passes=%llu, render_emit_barriers=%u)\n",
           (unsigned long long)st_ro.passes_opened,
           (unsigned long long)(st_rw.passes_opened - st_ro.passes_opened),
           g_barriers);
}

const void *test_ro_rw_block_lookup(const void *store, MGLBlockKind kind, MGLBlockId id) {
    if (kind != MGL_BLK_RESOURCES || !store) return NULL;
    const MGLBlockResources *arr = (const MGLBlockResources *)store;
    if (id == 1u) return &arr[0];
    if (id == 2u) return &arr[1];
    return NULL;
}

/* Override weak stub in test_executor_stubs.c for TBDR dimension-batching tests. */
typedef struct FakeTexTag {
    uint32_t w;
    uint32_t h;
    uint32_t samples;
} FakeTexTag;

int mglRenderGetTextureDims(const void *mtl_tex,
                            uint32_t level,
                            uint32_t *out_w,
                            uint32_t *out_h,
                            uint32_t *out_samples) {
    (void)level;
    if (!mtl_tex) return 0;
    const FakeTexTag *t = (const FakeTexTag *)mtl_tex;
    if (t->w == 0u || t->h == 0u) return 0;
    if (out_w) *out_w = t->w;
    if (out_h) *out_h = t->h;
    if (out_samples) *out_samples = t->samples ? t->samples : 1u;
    return 1;
}

typedef struct RecordedPassFB {
    MGLBlockFramebuffer fb;
    bool has_clear;
    MGLPayloadClear clr;
} RecordedPassFB;

static RecordedPassFB g_recorded_passes[16];
static uint32_t g_recorded_pass_count = 0u;

static void *test_record_begin_render_fb_cb(void *user,
                                            void *mtl_cb,
                                            const MGLBlockFramebuffer *fb,
                                            bool has_clear,
                                            const MGLPayloadClear *clear_data) {
    (void)user;
    (void)mtl_cb;
    if (g_recorded_pass_count < 16u && fb) {
        RecordedPassFB *dst = &g_recorded_passes[g_recorded_pass_count++];
        dst->fb = *fb;
        dst->has_clear = has_clear;
        if (clear_data) dst->clr = *clear_data;
        else memset(&dst->clr, 0, sizeof(dst->clr));
    }
    return &dummy_enc_tag;
}

typedef struct TbdrBlockStore {
    MGLBlockFramebuffer fbs[8];
    MGLBlockDepthStencil ds;
} TbdrBlockStore;

static const void *tbdr_block_lookup(const void *store, MGLBlockKind kind, MGLBlockId id) {
    const TbdrBlockStore *s = (const TbdrBlockStore *)store;
    if (!s) return NULL;
    if (kind == MGL_BLK_FRAMEBUFFER && id >= 1u && id <= 8u) {
        return &s->fbs[id - 1u];
    }
    if (kind == MGL_BLK_DEPTH_STENCIL && id == 1u) {
        return &s->ds;
    }
    return NULL;
}

static MGLBlockFramebuffer make_offscreen_fb(MGLResourceId color_id,
                                             MGLResourceId depth_id,
                                             MGLResourceId stencil_id,
                                             uint32_t w, uint32_t h) {
    MGLBlockFramebuffer fb;
    memset(&fb, 0, sizeof(fb));
    for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
        fb.color[i].texture_id = MGL_RESOURCE_ID_INVALID;
        fb.draw_buffers[i] = 0xFFu;
    }
    fb.depth.texture_id = MGL_RESOURCE_ID_INVALID;
    fb.stencil.texture_id = MGL_RESOURCE_ID_INVALID;
    fb.width = w;
    fb.height = h;
    fb.samples = 1u;
    if (color_id != MGL_RESOURCE_ID_INVALID) {
        fb.color_attachment_mask = 1u;
        fb.draw_buffer_count = 1u;
        fb.draw_buffers[0] = 0u;
        fb.color[0].texture_id = color_id;
    }
    if (depth_id != MGL_RESOURCE_ID_INVALID) {
        fb.depth.texture_id = depth_id;
    }
    if (stencil_id != MGL_RESOURCE_ID_INVALID) {
        fb.stencil.texture_id = stencil_id;
    }
    return fb;
}

static void test_tbdr_clear_batch_invalidate_and_default_ds(void) {
    MGLResourceTable *rt = mglResourceTableCreate(32);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);

    FakeTexTag tex_tags[6] = {
        {256, 256, 1}, {256, 256, 1}, {256, 256, 1}, {256, 256, 1},
        {128, 128, 1}, /* mismatched dimension */
        {256, 256, 1}, /* depth texture */
    };
    MGLResourceId tids[6];
    for (int i = 0; i < 6; ++i) {
        tids[i] = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[i], 65536, false);
    }
    int fake_ring = 77;
    MGLResourceId ring_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &fake_ring, 4096, true);

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.resolve_pso = resolve_pso_cb;
    hooks.resolve_ds = resolve_ds_cb;
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    hooks.blit_update_texture = test_blit_update_tex_cb;
    hooks.blit_framebuffer = test_blit_fb_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    TbdrBlockStore store;
    memset(&store, 0, sizeof(store));
    for (int i = 0; i < 4; ++i) {
        store.fbs[i] = make_offscreen_fb(tids[i], MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID, 256, 256);
    }
    store.fbs[4] = make_offscreen_fb(tids[4], MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID, 128, 128);
    store.fbs[5] = make_offscreen_fb(tids[0], tids[5], MGL_RESOURCE_ID_INVALID, 256, 256);
    /* Default FBO (id=7, index=6) */
    memset(&store.fbs[6], 0, sizeof(store.fbs[6]));
    store.fbs[6].is_default_fbo = 1u;
    store.fbs[6].width = 256;
    store.fbs[6].height = 256;
    store.fbs[6].samples = 1u;
    store.fbs[6].color_attachment_mask = 1u;
    store.fbs[6].draw_buffer_count = 1u;
    store.fbs[6].draw_buffers[0] = 0u;
    /* Depth/stencil enabled DS block */
    store.ds.depth_test_enable = 1u;
    store.ds.depth_write_enable = 1u;
    store.ds.depth_func = 0x0201u; /* GL_LESS */
    store.ds.stencil_test_enable = 1u;

    int dummy_cb = 1;

    /* 1. Four same-dimension deferred color clears batch into 1 pass (mask=0xFu),
     *    and a 5th mismatched-dimension clear splits into a 2nd pass. */
    {
        uint8_t payload[512];
        memset(payload, 0, sizeof(payload));
        MGLPayloadClear clr;
        memset(&clr, 0, sizeof(clr));
        clr.clear_mask = 0x4000u;
        clr.color_buf_mask = 1u;
        clr.color_write_mask[0] = 0xFu;
        clr.color[0][0] = 0.25f;
        clr.color[0][3] = 1.0f;
        memcpy(payload, &clr, sizeof(clr));

        MGLPacket pkts[5];
        memset(pkts, 0, sizeof(pkts));
        for (int i = 0; i < 5; ++i) {
            pkts[i].kind = MGL_PKT_CLEAR;
            pkts[i].sv.blk[MGL_BLK_FRAMEBUFFER] = (MGLBlockId)(i + 1);
            pkts[i].payload_offset = 0u;
        }

        g_recorded_pass_count = 0u;
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 5, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorFlushPendingClears(exec);
        mglExecutorEndCommandBuffer(exec);

        assert(g_recorded_pass_count == 2u);
        assert(g_recorded_passes[0].has_clear);
        assert(g_recorded_passes[0].fb.color_attachment_mask == 0xFu);
        assert(g_recorded_passes[0].fb.width == 256u && g_recorded_passes[0].fb.height == 256u);
        assert(g_recorded_passes[1].has_clear);
        assert(g_recorded_passes[1].fb.color_attachment_mask == 0x1u);
        assert(g_recorded_passes[1].fb.width == 128u && g_recorded_passes[1].fb.height == 128u);
    }

    /* 2a. MGL_PKT_INVALIDATE sets StoreActionDontCare (bit 0) on preceding pass
     *     and LoadActionDontCare (bit 1) on following pass. */
    {
        uint8_t payload[512];
        memset(payload, 0, sizeof(payload));
        MGLPayloadInvalidate inv;
        memset(&inv, 0, sizeof(inv));
        inv.color_mask = 1u;
        inv.color[0].tex_id = tids[0];
        inv.depth_invalidate = 1u;
        inv.depth.tex_id = tids[5];
        memcpy(payload, &inv, sizeof(inv));

        MGLPacket pkts[4];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3;
        pkts[0].u.draw.instances = 1;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 6u; /* tids[0] + depth tids[5] */
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

        pkts[1].kind = MGL_PKT_INVALIDATE;
        pkts[1].payload_offset = 0u;

        pkts[2].kind = MGL_PKT_DRAW;
        pkts[2].prim_mode = 0x0004u;
        pkts[2].u.draw.count = 3;
        pkts[2].u.draw.instances = 1;
        pkts[2].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u; /* distinct FBO (tids[1]) forces pass split */

        pkts[3] = pkts[0];

        g_recorded_pass_count = 0u;
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 4, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        assert(g_recorded_pass_count == 3u);
        assert((g_recorded_passes[0].fb.color[0].pad[0] & 1u) != 0u);
        assert((g_recorded_passes[0].fb.depth.pad[0] & 1u) != 0u);
        assert((g_recorded_passes[2].fb.color[0].pad[0] & 2u) != 0u);
        assert((g_recorded_passes[2].fb.depth.pad[0] & 2u) != 0u);
    }

    /* 2b. Intervening MGL_PKT_UPDATE_TEXTURE after INVALIDATE clears LoadActionDontCare. */
    {
        uint8_t payload[512];
        memset(payload, 0, sizeof(payload));
        MGLPayloadInvalidate inv;
        memset(&inv, 0, sizeof(inv));
        inv.color_mask = 1u;
        inv.color[0].tex_id = tids[0];
        memcpy(payload, &inv, sizeof(inv));

        MGLPayloadUpdateTex ut;
        memset(&ut, 0, sizeof(ut));
        ut.dst_tex = tids[0];
        ut.src_ring_buf = ring_id;
        ut.width = 16;
        ut.height = 16;
        ut.depth = 1;
        ut.bytes_per_row = 64;
        uint32_t ut_off = 256u;
        memcpy(payload + ut_off, &ut, sizeof(ut));

        MGLPacket pkts[3];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_INVALIDATE;
        pkts[0].payload_offset = 0u;

        pkts[1].kind = MGL_PKT_UPDATE_TEXTURE;
        pkts[1].payload_offset = ut_off;

        pkts[2].kind = MGL_PKT_DRAW;
        pkts[2].prim_mode = 0x0004u;
        pkts[2].u.draw.count = 3;
        pkts[2].u.draw.instances = 1;
        pkts[2].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u; /* tids[0] */

        g_recorded_pass_count = 0u;
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 3, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        assert(g_recorded_pass_count == 1u);
        assert((g_recorded_passes[0].fb.color[0].pad[0] & 2u) == 0u);
    }

    /* 3a. Default FBO depth/stencil before MGL_PKT_PRESENT gets StoreActionDontCare (bit 0). */
    {
        MGLPacket pkts[2];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3;
        pkts[0].u.draw.instances = 1;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 7u; /* default FBO */
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

        pkts[1].kind = MGL_PKT_PRESENT;

        g_recorded_pass_count = 0u;
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, NULL, 0,
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        assert(g_recorded_pass_count == 1u);
        assert((g_recorded_passes[0].fb.depth.pad[0] & 1u) != 0u);
        assert((g_recorded_passes[0].fb.stencil.pad[0] & 1u) != 0u);
        assert((g_recorded_passes[0].fb.color[0].pad[0] & 1u) == 0u);
    }

    /* 3b. Default FBO depth read by BLIT_FRAMEBUFFER (MGL_BLIT_FLAG_SRC_DEFAULT)
     *     before PRESENT preserves StoreActionStore ((pad[0] & 1u) == 0u). */
    {
        uint8_t payload[512];
        memset(payload, 0, sizeof(payload));
        MGLPayloadBlit bl;
        memset(&bl, 0, sizeof(bl));
        bl.src_x1 = 256; bl.src_y1 = 256;
        bl.dst_x1 = 256; bl.dst_y1 = 256;
        bl.mask = 0x0100u; /* GL_DEPTH_BUFFER_BIT */
        bl.flags = MGL_BLIT_FLAG_SRC_DEFAULT;
        bl.depth_dst.tex_id = tids[5];
        memcpy(payload, &bl, sizeof(bl));

        MGLPacket pkts[3];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3;
        pkts[0].u.draw.instances = 1;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 7u; /* default FBO */
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

        pkts[1].kind = MGL_PKT_BLIT_FRAMEBUFFER;
        pkts[1].payload_offset = 0u;
        pkts[1].u.copy_buf.dst = tids[5];

        pkts[2].kind = MGL_PKT_PRESENT;

        g_recorded_pass_count = 0u;
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 3, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        assert(g_recorded_pass_count == 1u);
        assert((g_recorded_passes[0].fb.depth.pad[0] & 1u) == 0u);
    }

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] tbdr_clear_batch_invalidate_and_default_ds\n");
}

typedef struct IdxRangeTestState {
    uint32_t query_calls;
    bool return_valid;
    uint32_t mn;
    uint32_t mx;
    uint32_t uma_copies;
    uint32_t blit_copies;
} IdxRangeTestState;

typedef struct IdxRangeBlockStore {
    MGLBlockVertexInput vtx;
} IdxRangeBlockStore;

static const void *idx_range_block_lookup(const void *store, MGLBlockKind kind, MGLBlockId id) {
    const IdxRangeBlockStore *s = (const IdxRangeBlockStore *)store;
    if (s && kind == MGL_BLK_VERTEX_INPUT && id == 1u) {
        return &s->vtx;
    }
    return NULL;
}

static bool test_query_index_range_cb(void *user,
                                      const void *ibo_mtl,
                                      uint32_t index_bytes,
                                      uint64_t index_offset,
                                      uint32_t index_count,
                                      bool restart_enabled,
                                      uint32_t restart_index,
                                      uint32_t *out_min,
                                      uint32_t *out_max) {
    (void)ibo_mtl; (void)index_bytes; (void)index_offset; (void)index_count;
    (void)restart_enabled; (void)restart_index;
    IdxRangeTestState *st = (IdxRangeTestState *)user;
    st->query_calls++;
    if (!st->return_valid) return false;
    *out_min = st->mn;
    *out_max = st->mx;
    return true;
}

static bool test_uma_copy_cb(void *user,
                             const void *dst_mtl, uint64_t dst_off,
                             const void *src_mtl, uint64_t src_off,
                             uint64_t size) {
    (void)dst_mtl; (void)dst_off; (void)src_mtl; (void)src_off; (void)size;
    IdxRangeTestState *st = (IdxRangeTestState *)user;
    st->uma_copies++;
    return true;
}

static void test_blit_copy_count_cb(void *user, void *enc,
                                    const void *src_mtl, uint64_t src_off,
                                    const void *dst_mtl, uint64_t dst_off,
                                    uint64_t size) {
    (void)enc; (void)src_mtl; (void)src_off; (void)dst_mtl; (void)dst_off; (void)size;
    IdxRangeTestState *st = (IdxRangeTestState *)user;
    st->blit_copies++;
}

static void test_index_range_skip_when_whole_read(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int vbo_tag = 1, ibo_tag = 2, src_tag = 3, dummy_cb = 4;
    MGLResourceId vbo_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &vbo_tag, 4096, false);
    MGLResourceId ibo_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &ibo_tag, 256, false);
    MGLResourceId src_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &src_tag, 256, false);

    IdxRangeTestState st;
    memset(&st, 0, sizeof(st));
    st.return_valid = true;
    st.mn = 0u;
    st.mx = 3u;

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.user = &st;
    hooks.resolve_pso = resolve_pso_cb;
    hooks.resolve_ds = resolve_ds_cb;
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    hooks.query_index_range = test_query_index_range_cb;
    hooks.uma_cpu_copy_buffer = test_uma_copy_cb;
    hooks.blit_copy_buffer = test_blit_copy_count_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    IdxRangeBlockStore store;
    memset(&store, 0, sizeof(store));
    store.vtx.element_buffer_id = ibo_id;
    store.vtx.used_binding_mask = 1u;
    store.vtx.enabled_attrib_mask = 1u;
    store.vtx.bindings[0].buffer_id = vbo_id;
    store.vtx.bindings[0].stride = 16u;
    store.vtx.bindings[0].offset = 0u;
    store.vtx.bindings[0].divisor = 0u;
    store.vtx.attribs[0].binding_index = 0u;
    store.vtx.attribs[0].flags = 1u;
    store.vtx.attribs[0].format = 0x101u;
    store.vtx.attribs[0].relative_offset = 0u;
    store.vtx.attribs[0].gl_type = 0x1406u; /* GL_FLOAT */
    store.vtx.attribs[0].size = 4u;

    MGLPacket draw_pkt;
    memset(&draw_pkt, 0, sizeof(draw_pkt));
    draw_pkt.kind = MGL_PKT_DRAW_INDEXED;
    draw_pkt.prim_mode = 0x0004u;
    draw_pkt.u.indexed.count = 6u;
    draw_pkt.u.indexed.instances = 1u;
    draw_pkt.u.indexed.base_vertex = 0;
    draw_pkt.u.indexed.index_offset = 0u;
    draw_pkt.sv.blk[MGL_BLK_VERTEX_INPUT] = 1u;

    MGLPayloadCopyBuf64 cp;
    memset(&cp, 0, sizeof(cp));
    cp.src = src_id;
    cp.dst = vbo_id;
    cp.src_offset = 0u;
    cp.dst_offset = 1024u;
    cp.size = 64u;
    uint8_t payload[128];
    memset(payload, 0, sizeof(payload));
    memcpy(payload, &cp, sizeof(cp));

    MGLPacket copy_pkt;
    memset(&copy_pkt, 0, sizeof(copy_pkt));
    copy_pkt.kind = MGL_PKT_COPY_BUFFER;
    copy_pkt.payload_offset = 0u;
    copy_pkt.u.copy_buf.src = src_id;
    copy_pkt.u.copy_buf.dst = vbo_id;

    /* 1. VBO not whole-read -> query_index_range IS called and disjoint copy takes UMA path. */
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    MGLPacket seq1[2] = { draw_pkt, copy_pkt };
    assert(mglExecutorExecutePackets(exec, seq1, 2, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.query_calls == 1u);
    assert(st.uma_copies == 1u);
    assert(st.blit_copies == 0u);

    /* 2. Force VBO whole-read by returning false from query_index_range,
     *    then verify subsequent indexed draws skip query_index_range. */
    st.return_valid = false;
    assert(mglExecutorExecutePackets(exec, &draw_pkt, 1, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.query_calls == 2u);

    st.return_valid = true;
    assert(mglExecutorExecutePackets(exec, &draw_pkt, 1, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.query_calls == 2u); /* skipped! */

    /* Overlapping copy after whole-read must fall back to blit. */
    assert(mglExecutorExecutePackets(exec, &copy_pkt, 1, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.blit_copies == 1u);
    mglExecutorEndCommandBuffer(exec);

    /* 3. SmallReadRangeList inline -> overflow transition (>12 disjoint ranges)
     *    + O(1) contained/adjacent merge preserves UMA zero-blit disjoint copy. */
    int vbo2_tag = 5;
    MGLResourceId vbo2_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &vbo2_tag, 4096, false);
    store.vtx.bindings[0].buffer_id = vbo2_id;
    cp.dst = vbo2_id;
    copy_pkt.u.copy_buf.dst = vbo2_id;
    st.uma_copies = 0u;
    st.blit_copies = 0u;
    st.return_valid = true;
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    for (uint32_t i = 0u; i < 14u; ++i) {
        draw_pkt.u.indexed.base_vertex = (int32_t)(i * 16u);
        st.mn = 0u;
        st.mx = 1u;
        assert(mglExecutorExecutePackets(exec, &draw_pkt, 1, payload, sizeof(payload),
                                         idx_range_block_lookup, &store) == 0);
    }
    /* Disjoint copy at offset 3584 (outside all 14 ranges [0..223]*16) -> UMA. */
    cp.dst_offset = 3584u;
    cp.size = 64u;
    memcpy(payload, &cp, sizeof(cp));
    assert(mglExecutorExecutePackets(exec, &copy_pkt, 1, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.uma_copies == 1u);
    assert(st.blit_copies == 0u);
    /* Overlapping copy at offset 16 (inside range i=1? actually i=0 covers [0..32)) -> blit. */
    cp.dst_offset = 16u;
    cp.size = 16u;
    memcpy(payload, &cp, sizeof(cp));
    assert(mglExecutorExecutePackets(exec, &copy_pkt, 1, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.blit_copies == 1u);
    mglExecutorEndCommandBuffer(exec);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] index_range_skip_when_whole_read (queries=%u, uma=%u, blit=%u)\n",
           st.query_calls, st.uma_copies, st.blit_copies);
}

typedef struct DeferredStoreTestState {
    uint32_t resolve_calls;
    uint8_t last_dc_color;
    bool last_dc_depth;
    bool last_dc_stencil;
} DeferredStoreTestState;

static void *ds_test_begin_rp_fb(void *user, void *cb, const MGLBlockFramebuffer *fb,
                                 bool has_clear, const MGLPayloadClear *clr) {
    (void)user; (void)cb; (void)fb; (void)has_clear; (void)clr;
    static int dummy_enc = 0;
    return &dummy_enc;
}

static void ds_test_resolve_stores(void *user, void *enc,
                                   uint8_t dc_color_att_mask,
                                   bool dc_depth,
                                   bool dc_stencil) {
    (void)enc;
    DeferredStoreTestState *st = (DeferredStoreTestState *)user;
    st->resolve_calls++;
    st->last_dc_color = dc_color_att_mask;
    st->last_dc_depth = dc_depth;
    st->last_dc_stencil = dc_stencil;
}

static void test_cross_chunk_store_action_unknown_depth_discard(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int tex_tags[2] = { 1, 2 };
    int dummy_cb = 3;
    MGLResourceId color_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId depth_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);

    TbdrBlockStore store;
    memset(&store, 0, sizeof(store));
    store.ds.depth_test_enable = 1u;
    store.ds.depth_write_enable = 1u;
    store.ds.depth_func = 0x0201u; /* GL_LESS */
    store.fbs[0] = make_offscreen_fb(color_id, depth_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);

    DeferredStoreTestState st;
    memset(&st, 0, sizeof(st));
    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.user = &st;
    hooks.begin_render_pass_fb = ds_test_begin_rp_fb;
    hooks.resolve_render_pass_stores = ds_test_resolve_stores;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    /* Chunk 1: Pass 1 draws color + depth (no lookahead visibility into chunk 2). */
    MGLPacket draw_pkt;
    memset(&draw_pkt, 0, sizeof(draw_pkt));
    draw_pkt.kind = MGL_PKT_DRAW;
    draw_pkt.prim_mode = 0x0004u;
    draw_pkt.u.draw.count = 3u;
    draw_pkt.u.draw.instances = 1u;
    draw_pkt.sv.blk[MGL_BLK_FRAMEBUFFER] = 1u; /* fbs[0] */
    draw_pkt.sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

    /* Chunk 2: Pass 2 clears depth only (0x0100) on the same depth attachment. */
    MGLPayloadClear clr;
    memset(&clr, 0, sizeof(clr));
    clr.clear_mask = 0x0100u; /* GL_DEPTH_BUFFER_BIT */
    clr.depth = 1.0f;
    uint8_t payload[512];
    memset(payload, 0, sizeof(payload));
    memcpy(payload, &clr, sizeof(clr));

    MGLPacket clear_pkt;
    memset(&clear_pkt, 0, sizeof(clear_pkt));
    clear_pkt.kind = MGL_PKT_CLEAR;
    clear_pkt.payload_offset = 0u;
    clear_pkt.sv.blk[MGL_BLK_FRAMEBUFFER] = 1u; /* fb_a */

    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    assert(mglExecutorExecutePackets(exec, &draw_pkt, 1, NULL, 0,
                                     tbdr_block_lookup, &store) == 0);
    assert(st.resolve_calls == 0u);
    assert(mglExecutorExecutePackets(exec, &clear_pkt, 1, payload, sizeof(payload),
                                     tbdr_block_lookup, &store) == 0);
    assert(st.resolve_calls == 1u);
    assert(st.last_dc_color == 0u);
    assert(st.last_dc_depth == true);
    assert(st.last_dc_stencil == false);
    assert(mglExecutorGetStats(exec).deferred_stores_discarded == 1u);
    mglExecutorEndCommandBuffer(exec);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] cross_chunk_store_action_unknown_depth_discard\n");
}

typedef struct MergeBlockStore {
    MGLBlockFramebuffer fbs[2];
    MGLBlockDepthStencil ds[2]; /* 0 = depth off, 1 = depth on */
    MGLBlockResources res[2];   /* 0 = empty, 1 = samples T1 */
} MergeBlockStore;

static const void *merge_block_lookup(const void *store, MGLBlockKind kind, MGLBlockId id) {
    const MergeBlockStore *s = (const MergeBlockStore *)store;
    if (!s) return NULL;
    if (kind == MGL_BLK_FRAMEBUFFER && id >= 1u && id <= 2u) return &s->fbs[id - 1u];
    if (kind == MGL_BLK_DEPTH_STENCIL && id >= 1u && id <= 2u) return &s->ds[id - 1u];
    if (kind == MGL_BLK_RESOURCES && id >= 1u && id <= 2u) return &s->res[id - 1u];
    return NULL;
}

static void test_effective_fb_render_pass_merge(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int tex_tags[2] = { 1, 2 };
    int dummy_cb = 3;
    MGLResourceId color_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId depth_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);

    MergeBlockStore store;
    memset(&store, 0, sizeof(store));
    store.fbs[0] = make_offscreen_fb(color_id, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.fbs[1] = make_offscreen_fb(color_id, depth_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.ds[0].depth_test_enable = 0u;
    store.ds[0].depth_write_enable = 0u;
    store.ds[1].depth_test_enable = 1u;
    store.ds[1].depth_write_enable = 1u;
    store.ds[1].depth_func = 0x0201u; /* GL_LESS */
    store.res[1].texture_slot_count = 1u;
    store.res[1].texture_slots[0].texture_id = color_id;

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.begin_render_pass_fb = ds_test_begin_rp_fb;

    /* Case 1: color-only FBO followed by color+depth FBO (depth off) -> 1 pass, 1 merge. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        mglHazardTrackerBeginCommandBuffer(ht);
        MGLPacket pkts[2];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3u;
        pkts[0].u.draw.instances = 1u;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;
        pkts[1] = pkts[0];
        pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;

        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, NULL, 0, merge_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        MGLExecutorStats st = mglExecutorGetStats(exec);
        assert(st.passes_opened == 1u);
        assert(st.render_passes_merged == 1u);
        mglExecutorDestroy(exec);
    }

    /* Case 2: reverse order (color+depth FBO with depth omitted + color-only FBO) -> 1 pass,
     * then depth-on draw -> splits to 2nd pass, then sampling color -> splits to 3rd pass. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        mglHazardTrackerBeginCommandBuffer(ht);
        MGLPacket pkts[4];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3u;
        pkts[0].u.draw.instances = 1u;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u; /* color+depth, lookahead omits depth */
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;
        pkts[1] = pkts[0];
        pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u; /* color-only -> merges */
        pkts[2] = pkts[0];
        pkts[2].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;
        pkts[2].sv.blk[MGL_BLK_DEPTH_STENCIL] = 2u; /* depth test on -> splits */
        pkts[3] = pkts[0];
        pkts[3].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;
        pkts[3].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;
        pkts[3].sv.blk[MGL_BLK_RESOURCES] = 2u; /* samples T1 -> RAW split */

        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 4, NULL, 0, merge_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        MGLExecutorStats st = mglExecutorGetStats(exec);
        assert(st.passes_opened == 3u);
        assert(st.render_passes_merged == 1u);
        mglExecutorDestroy(exec);
    }

    /* Case 3: cross-chunk reverse order (chunk 1 omits depth, chunk 2 enables depth) -> splits. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        mglHazardTrackerBeginCommandBuffer(ht);
        MGLPacket c1[2];
        memset(c1, 0, sizeof(c1));
        c1[0].kind = MGL_PKT_DRAW;
        c1[0].prim_mode = 0x0004u;
        c1[0].u.draw.count = 3u;
        c1[0].u.draw.instances = 1u;
        c1[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u; /* color+depth, omitted */
        c1[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;
        c1[1] = c1[0];
        c1[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u; /* color-only -> merges */

        MGLPacket c2[1] = { c1[0] };
        c2[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 2u; /* depth test on -> splits */

        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, c1, 2, NULL, 0, merge_block_lookup, &store) == 0);
        assert(mglExecutorExecutePackets(exec, c2, 1, NULL, 0, merge_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        MGLExecutorStats st = mglExecutorGetStats(exec);
        assert(st.passes_opened == 2u);
        assert(st.render_passes_merged == 1u);
        mglExecutorDestroy(exec);
    }

    /* Case 4: non-sRGB GL_RGBA8 with differing pad[1] & 2 (framebuffer_srgb toggle) -> merges;
     * sRGB GL_SRGB8_ALPHA8 with differing pad[1] & 2 -> splits. */
    {
        MergeBlockStore srgb_store = store;
        srgb_store.fbs[0] = make_offscreen_fb(color_id, depth_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);
        srgb_store.fbs[1] = srgb_store.fbs[0];
        srgb_store.fbs[0].color[0].gl_format = 0x8058u; /* GL_RGBA8 */
        srgb_store.fbs[0].color[0].pad[1] = 0u;
        srgb_store.fbs[1].color[0].gl_format = 0x8058u; /* GL_RGBA8 */
        srgb_store.fbs[1].color[0].pad[1] = 2u;         /* !framebuffer_srgb */

        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        mglHazardTrackerBeginCommandBuffer(ht);
        MGLPacket pkts[2];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3u;
        pkts[0].u.draw.instances = 1u;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 2u;
        pkts[1] = pkts[0];
        pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;

        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, NULL, 0, merge_block_lookup, &srgb_store) == 0);
        mglExecutorEndCommandBuffer(exec);
        MGLExecutorStats st = mglExecutorGetStats(exec);
        assert(st.passes_opened == 1u);
        assert(st.render_passes_merged == 1u);
        mglExecutorDestroy(exec);

        /* Now mark both as GL_SRGB8_ALPHA8 -> differing force_linear bit MUST split. */
        srgb_store.fbs[0].color[0].gl_format = 0x8C43u; /* GL_SRGB8_ALPHA8 */
        srgb_store.fbs[1].color[0].gl_format = 0x8C43u; /* GL_SRGB8_ALPHA8 */
        exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, NULL, 0, merge_block_lookup, &srgb_store) == 0);
        mglExecutorEndCommandBuffer(exec);
        st = mglExecutorGetStats(exec);
        assert(st.passes_opened == 2u);
        assert(st.render_passes_merged == 0u);
        mglExecutorDestroy(exec);
    }

    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] effective_fb_render_pass_merge\n");
}

typedef struct InlineClearTestState {
    uint32_t inline_calls;
    uint32_t clear_rect_calls;
    uint32_t resolve_calls;
    bool last_dc_depth;
} InlineClearTestState;

static bool ic_test_clear_inline(void *user, void *enc,
                                 const MGLBlockFramebuffer *fb,
                                 const MGLPayloadClear *clr) {
    (void)enc; (void)fb; (void)clr;
    InlineClearTestState *st = (InlineClearTestState *)user;
    st->inline_calls++;
    return true;
}

static void ic_test_clear_rect(void *user, void *cb,
                               const MGLBlockFramebuffer *fb,
                               const MGLPayloadClear *clr) {
    (void)cb; (void)fb; (void)clr;
    InlineClearTestState *st = (InlineClearTestState *)user;
    st->clear_rect_calls++;
}

static void ic_test_resolve_stores(void *user, void *enc,
                                   uint8_t dc_color, bool dc_depth, bool dc_stencil) {
    (void)enc; (void)dc_color; (void)dc_stencil;
    InlineClearTestState *st = (InlineClearTestState *)user;
    st->resolve_calls++;
    st->last_dc_depth = dc_depth;
}

static void test_inline_depth_clear_keeps_render_pass(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int tex_tags[2] = { 1, 2 };
    int dummy_cb = 3;
    MGLResourceId color_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId depth_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);

    TbdrBlockStore store;
    memset(&store, 0, sizeof(store));
    store.ds.depth_test_enable = 1u;
    store.ds.depth_write_enable = 1u;
    store.ds.depth_func = 0x0201u; /* GL_LESS */
    store.fbs[0] = make_offscreen_fb(color_id, depth_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.fbs[0].color[0].gl_format = 0x8058u; /* GL_RGBA8 */
    store.fbs[0].color[0].pad[1] = 0u;
    store.fbs[1] = store.fbs[0];
    store.fbs[1].color[0].pad[1] = 2u; /* !framebuffer_srgb on linear GL_RGBA8 */
    /* Depth-only FBO (MC pattern): color_attachment_mask=0, same depth subresource. */
    store.fbs[2] = make_offscreen_fb(MGL_RESOURCE_ID_INVALID, depth_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.fbs[2].draw_buffer_count = 1u;
    store.fbs[2].draw_buffers[0] = 0xFFu;

    InlineClearTestState st;
    memset(&st, 0, sizeof(st));
    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.user = &st;
    hooks.begin_render_pass_fb = ds_test_begin_rp_fb;
    hooks.clear_rect_cb = ic_test_clear_rect;
    hooks.clear_inline_in_pass = ic_test_clear_inline;
    hooks.resolve_render_pass_stores = ic_test_resolve_stores;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    MGLPayloadClear clrs[3];
    memset(clrs, 0, sizeof(clrs));
    /* [0]: depth-only mid-pass clear -> inline. */
    clrs[0].clear_mask = 0x0100u;
    clrs[0].depth = 1.0;
    /* [1]: scissored color quad clear -> inline. */
    clrs[1].clear_mask = 0x4000u;
    clrs[1].color_buf_mask = 1u;
    clrs[1].color_write_mask[0] = 0x0Fu;
    clrs[1].flags = MGL_CLEAR_FLAG_QUAD_DRAW | MGL_CLEAR_FLAG_SCISSORED;
    clrs[1].scissor[2] = 64;
    clrs[1].scissor[3] = 64;
    /* [2]: full color+depth clear -> closes pass with StoreActionDontCare & defers. */
    clrs[2].clear_mask = 0x4100u;
    clrs[2].color_buf_mask = 1u;
    clrs[2].color_write_mask[0] = 0x0Fu;
    clrs[2].depth = 1.0;

    uint8_t payload[2048];
    memset(payload, 0, sizeof(payload));
    const uint32_t off0 = 0u;
    const uint32_t off1 = (uint32_t)sizeof(MGLPayloadClear);
    const uint32_t off2 = (uint32_t)(sizeof(MGLPayloadClear) * 2u);
    memcpy(payload + off0, &clrs[0], sizeof(MGLPayloadClear));
    memcpy(payload + off1, &clrs[1], sizeof(MGLPayloadClear));
    memcpy(payload + off2, &clrs[2], sizeof(MGLPayloadClear));

    MGLPacket pkts[7];
    memset(pkts, 0, sizeof(pkts));
    pkts[0].kind = MGL_PKT_DRAW;
    pkts[0].prim_mode = 0x0004u;
    pkts[0].u.draw.count = 3u;
    pkts[0].u.draw.instances = 1u;
    pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
    pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

    pkts[1].kind = MGL_PKT_CLEAR;
    pkts[1].payload_offset = off0;
    pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u; /* differs only by pad[1] & 2 on GL_RGBA8 */

    pkts[2] = pkts[0];

    pkts[3].kind = MGL_PKT_CLEAR;
    pkts[3].payload_offset = off0;
    pkts[3].sv.blk[MGL_BLK_FRAMEBUFFER] = 3u; /* depth-only FBO clearing depth on color+depth pass */

    pkts[4].kind = MGL_PKT_CLEAR;
    pkts[4].payload_offset = off1;
    pkts[4].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;

    pkts[5].kind = MGL_PKT_CLEAR;
    pkts[5].payload_offset = off2;
    pkts[5].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;

    pkts[6] = pkts[0];

    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    assert(mglExecutorExecutePackets(exec, pkts, 5, payload, sizeof(payload),
                                     tbdr_block_lookup, &store) == 0);
    assert(mglExecutorExecutePackets(exec, pkts + 5, 2, payload, sizeof(payload),
                                     tbdr_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);

    MGLExecutorStats es = mglExecutorGetStats(exec);
    assert(es.passes_opened == 2u);
    assert(es.inline_clears == 3u);
    assert(st.inline_calls == 3u);
    assert(st.clear_rect_calls == 0u);
    assert(es.deferred_stores_discarded >= 1u);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] inline_depth_clear_keeps_render_pass\n");
}

typedef struct Wave9BlockStore {
    MGLBlockFramebuffer fbs[4];   /* 1: main(C,D), 2: outline(T), 3: main(C,noD), 4: unused */
    MGLBlockDepthStencil ds[2];   /* 1: depth off, 2: depth on */
    MGLBlockResources res[2];     /* 1: empty, 2: samples T */
    MGLBlockProgram progs[2];     /* 1: normal, 2: writes gl_FragDepth (flag bit 27) */
} Wave9BlockStore;

static const void *wave9_block_lookup(const void *store, MGLBlockKind kind, MGLBlockId id) {
    const Wave9BlockStore *s = (const Wave9BlockStore *)store;
    if (!s) return NULL;
    if (kind == MGL_BLK_FRAMEBUFFER && id >= 1u && id <= 4u) return &s->fbs[id - 1u];
    if (kind == MGL_BLK_DEPTH_STENCIL && id >= 1u && id <= 2u) return &s->ds[id - 1u];
    if (kind == MGL_BLK_RESOURCES && id >= 1u && id <= 2u) return &s->res[id - 1u];
    if (kind == MGL_BLK_PROGRAM && id >= 1u && id <= 2u) return &s->progs[id - 1u];
    return NULL;
}

typedef struct Wave9PsoProbe {
    uint32_t calls;
    MGLResourceId last_depth_id;
    uint8_t last_ds_omit_mask;
} Wave9PsoProbe;

static const void *wave9_resolve_pso(void *user,
                                     const MGLPsoKey *key,
                                     const MGLBlockProgram *prog,
                                     const MGLBlockVertexInput *vtx,
                                     const MGLBlockFramebuffer *fb,
                                     const MGLBlockBlend *blend,
                                     bool is_mesh_gs) {
    (void)prog; (void)vtx; (void)blend; (void)is_mesh_gs;
    Wave9PsoProbe *p = (Wave9PsoProbe *)user;
    if (p) {
        p->calls++;
        p->last_depth_id = fb ? fb->depth.texture_id : MGL_RESOURCE_ID_INVALID;
        p->last_ds_omit_mask = key ? key->ds_omit_mask : 0u;
    }
    return &dummy_enc_tag;
}

static void test_clean_clear_tracking_and_invalidation(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int tex_tags[4] = { 1, 2, 3, 4 };
    int dummy_cb = 9;
    MGLResourceId c_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId d_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);
    MGLResourceId t_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[2], 0, false);

    Wave9BlockStore store;
    memset(&store, 0, sizeof(store));
    store.fbs[0] = make_offscreen_fb(c_id, d_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.fbs[1] = make_offscreen_fb(t_id, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.ds[0].depth_test_enable = 0u;
    store.ds[0].depth_write_enable = 0u;
    store.res[1].texture_slot_count = 1u;
    store.res[1].texture_slots[0].texture_id = t_id;

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.resolve_pso_blocks = wave9_resolve_pso;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    MGLPayloadClear clr0, clr1;
    memset(&clr0, 0, sizeof(clr0));
    clr0.clear_mask = 0x4000u;
    clr0.color_buf_mask = 1u;
    clr0.color_write_mask[0] = 0x0Fu;
    clr1 = clr0;
    clr1.color[0][0] = 1.0f;
    clr1.color[0][3] = 1.0f;

    uint8_t payload[1024];
    memset(payload, 0, sizeof(payload));
    memcpy(payload, &clr0, sizeof(clr0));
    memcpy(payload + sizeof(clr0), &clr1, sizeof(clr1));

    MGLPacket draw_main_sample_t;
    memset(&draw_main_sample_t, 0, sizeof(draw_main_sample_t));
    draw_main_sample_t.kind = MGL_PKT_DRAW;
    draw_main_sample_t.prim_mode = 0x0004u;
    draw_main_sample_t.u.draw.count = 3u;
    draw_main_sample_t.u.draw.instances = 1u;
    draw_main_sample_t.sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
    draw_main_sample_t.sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;
    draw_main_sample_t.sv.blk[MGL_BLK_RESOURCES] = 2u;

    MGLPacket draw_t = draw_main_sample_t;
    draw_t.sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;
    draw_t.sv.blk[MGL_BLK_RESOURCES] = 1u;

    MGLPacket clear_t0;
    memset(&clear_t0, 0, sizeof(clear_t0));
    clear_t0.kind = MGL_PKT_CLEAR;
    clear_t0.payload_offset = 0u;
    clear_t0.sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;

    MGLPacket clear_t1 = clear_t0;
    clear_t1.payload_offset = (uint32_t)sizeof(clr0);

    /* Frame 1: clear T to (0,0,0,0) then sample T -> 1 clear pass + 1 draw pass = 2 passes. */
    g_recorded_pass_count = 0u;
    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    MGLPacket f1[2] = { clear_t0, draw_main_sample_t };
    assert(mglExecutorExecutePackets(exec, f1, 2, payload, sizeof(payload), wave9_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(g_recorded_pass_count == 2u);
    assert(g_recorded_passes[0].has_clear && g_recorded_passes[0].fb.color[0].texture_id == t_id);

    /* Frame 2: redundant clear T to (0,0,0,0) -> skipped! Only 1 draw pass. */
    g_recorded_pass_count = 0u;
    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    assert(mglExecutorExecutePackets(exec, f1, 2, payload, sizeof(payload), wave9_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(g_recorded_pass_count == 1u);
    assert(!g_recorded_passes[0].has_clear);
    assert(mglExecutorGetStats(exec).redundant_clears_skipped == 1u);

    /* Frame 3: clear T to (1,0,0,1) (different value) -> must materialize (2 passes). */
    g_recorded_pass_count = 0u;
    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    MGLPacket f3[2] = { clear_t1, draw_main_sample_t };
    assert(mglExecutorExecutePackets(exec, f3, 2, payload, sizeof(payload), wave9_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(g_recorded_pass_count == 2u);
    assert(g_recorded_passes[0].has_clear);

    /* Frame 4: draw into T invalidates clean state -> re-clear to (1,0,0,1) must materialize. */
    g_recorded_pass_count = 0u;
    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    MGLPacket f4[3] = { draw_t, clear_t1, draw_main_sample_t };
    assert(mglExecutorExecutePackets(exec, f4, 3, payload, sizeof(payload), wave9_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(g_recorded_pass_count == 3u);
    assert(g_recorded_passes[1].has_clear && g_recorded_passes[1].fb.color[0].texture_id == t_id);

    /* Frame 5: external write to unrelated texture must NOT invalidate T;
     * external write to T MUST invalidate T. */
    mglExecutorNoteExternalTextureWrite(&tex_tags[3]);
    g_recorded_pass_count = 0u;
    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    assert(mglExecutorExecutePackets(exec, f3, 2, payload, sizeof(payload), wave9_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(g_recorded_pass_count == 1u);

    mglExecutorNoteExternalTextureWrite(&tex_tags[2]);
    g_recorded_pass_count = 0u;
    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    assert(mglExecutorExecutePackets(exec, f3, 2, payload, sizeof(payload), wave9_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(g_recorded_pass_count == 2u);
    assert(g_recorded_passes[0].has_clear && g_recorded_passes[0].fb.color[0].texture_id == t_id);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] clean_clear_tracking_and_invalidation\n");
}

static void test_pending_depth_clear_no_overlap_on_color_only_pass(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int tex_tags[2] = { 1, 2 };
    int dummy_cb = 11;
    MGLResourceId c_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId d_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);

    Wave9BlockStore store;
    memset(&store, 0, sizeof(store));
    store.fbs[0] = make_offscreen_fb(c_id, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.fbs[1] = make_offscreen_fb(c_id, d_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.ds[0].depth_test_enable = 0u;
    store.ds[0].depth_write_enable = 0u;

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.begin_render_pass_fb = ds_test_begin_rp_fb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    MGLPayloadClear dclr;
    memset(&dclr, 0, sizeof(dclr));
    dclr.clear_mask = 0x0100u; /* depth only */
    dclr.depth = 1.0;

    MGLPacket pkts[3];
    memset(pkts, 0, sizeof(pkts));
    pkts[0].kind = MGL_PKT_DRAW;
    pkts[0].prim_mode = 0x0004u;
    pkts[0].u.draw.count = 3u;
    pkts[0].u.draw.instances = 1u;
    pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u; /* color-only */
    pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

    pkts[1].kind = MGL_PKT_CLEAR;
    pkts[1].payload_offset = 0u;
    pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u; /* defers depth clear on D */

    pkts[2] = pkts[0];
    pkts[2].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u; /* depth-off draw on (C, D) */

    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    assert(mglExecutorExecutePackets(exec, pkts, 3, (const uint8_t *)&dclr, sizeof(dclr),
                                     wave9_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);

    MGLExecutorStats st = mglExecutorGetStats(exec);
    assert(st.passes_opened == 1u);
    assert(st.render_passes_merged == 1u);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] pending_depth_clear_no_overlap_on_color_only_pass\n");
}

static void test_color_only_draw_merges_into_depth_pass(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int tex_tags[2] = { 1, 2 };
    int dummy_cb = 13;
    MGLResourceId c_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId d_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);

    Wave9BlockStore store;
    memset(&store, 0, sizeof(store));
    store.fbs[0] = make_offscreen_fb(c_id, d_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.fbs[1] = make_offscreen_fb(c_id, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID, 256u, 256u);
    store.ds[0].depth_test_enable = 0u;
    store.ds[0].depth_write_enable = 0u;
    store.ds[1].depth_test_enable = 1u;
    store.ds[1].depth_write_enable = 1u;
    store.ds[1].depth_func = 0x0201u; /* GL_LESS */
    store.progs[1].flags = (1u << 27); /* writes gl_FragDepth */

    Wave9PsoProbe probe;
    memset(&probe, 0, sizeof(probe));
    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.user = &probe;
    hooks.begin_render_pass_fb = ds_test_begin_rp_fb;
    hooks.resolve_pso_blocks = wave9_resolve_pso;

    /* Merged case: color+depth (depth on) followed by color-only (depth off). */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        MGLPacket pkts[2];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3u;
        pkts[0].u.draw.instances = 1u;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 2u;
        pkts[0].sv.blk[MGL_BLK_PROGRAM] = 1u;

        pkts[1] = pkts[0];
        pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u; /* color-only */
        pkts[1].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u; /* depth off */

        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, NULL, 0, wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        MGLExecutorStats st = mglExecutorGetStats(exec);
        assert(st.passes_opened == 1u);
        assert(st.render_passes_merged == 1u);
        assert(probe.calls == 2u);
        assert(probe.last_depth_id == d_id);
        assert((probe.last_ds_omit_mask & 4u) != 0u);
        mglExecutorDestroy(exec);
    }

    /* Safety case: color-only draw with gl_FragDepth writer MUST split. */
    {
        memset(&probe, 0, sizeof(probe));
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        MGLPacket pkts[2];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3u;
        pkts[0].u.draw.instances = 1u;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 2u;
        pkts[0].sv.blk[MGL_BLK_PROGRAM] = 1u;

        pkts[1] = pkts[0];
        pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;
        pkts[1].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;
        pkts[1].sv.blk[MGL_BLK_PROGRAM] = 2u; /* writes gl_FragDepth */

        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, NULL, 0, wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        MGLExecutorStats st = mglExecutorGetStats(exec);
        assert(st.passes_opened == 2u);
        assert(st.render_passes_merged == 0u);
        mglExecutorDestroy(exec);
    }

    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] color_only_draw_merges_into_depth_pass\n");
}

static void test_blit_dst_discards_dead_pending_depth_clear(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    FakeTexTag tex_tags[3] = { {256, 256, 1}, {256, 256, 1}, {256, 256, 1} };
    int dummy_cb = 21;
    MGLResourceId c_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId d_src_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);
    MGLResourceId d_dst_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[2], 0, false);

    Wave9BlockStore store;
    memset(&store, 0, sizeof(store));
    store.fbs[0] = make_offscreen_fb(c_id, d_dst_id, MGL_RESOURCE_ID_INVALID, 256u, 256u);

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    hooks.blit_framebuffer = test_blit_fb_cb;

    MGLPayloadClear dclr;
    memset(&dclr, 0, sizeof(dclr));
    dclr.clear_mask = 0x0100u; /* depth only */
    dclr.depth = 1.0;

    MGLPayloadBlit full_blit;
    memset(&full_blit, 0, sizeof(full_blit));
    full_blit.src_x1 = 256; full_blit.src_y1 = 256;
    full_blit.dst_x1 = 256; full_blit.dst_y1 = 256;
    full_blit.mask = 0x0100u;
    full_blit.depth_src.tex_id = d_src_id;
    full_blit.depth_dst.tex_id = d_dst_id;

    MGLPayloadBlit scissored_blit = full_blit;
    scissored_blit.flags = MGL_BLIT_FLAG_SCISSORED;
    scissored_blit.scissor[2] = 64; scissored_blit.scissor[3] = 64;

    MGLPayloadBlit read_src_blit = full_blit;
    read_src_blit.depth_src.tex_id = d_dst_id;
    read_src_blit.depth_dst.tex_id = d_src_id;

    uint8_t payload[2048];
    memset(payload, 0, sizeof(payload));
    const uint32_t off_clr = 0u;
    const uint32_t off_full = (uint32_t)sizeof(dclr);
    const uint32_t off_scis = off_full + (uint32_t)sizeof(full_blit);
    const uint32_t off_rsrc = off_scis + (uint32_t)sizeof(scissored_blit);
    assert(off_rsrc + sizeof(read_src_blit) <= sizeof(payload));
    memcpy(payload + off_clr, &dclr, sizeof(dclr));
    memcpy(payload + off_full, &full_blit, sizeof(full_blit));
    memcpy(payload + off_scis, &scissored_blit, sizeof(scissored_blit));
    memcpy(payload + off_rsrc, &read_src_blit, sizeof(read_src_blit));

    MGLPacket clear_pkt;
    memset(&clear_pkt, 0, sizeof(clear_pkt));
    clear_pkt.kind = MGL_PKT_CLEAR;
    clear_pkt.payload_offset = off_clr;
    clear_pkt.sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;

    MGLPacket blit_pkt;
    memset(&blit_pkt, 0, sizeof(blit_pkt));
    blit_pkt.kind = MGL_PKT_BLIT_FRAMEBUFFER;
    blit_pkt.u.copy_buf.src = d_src_id;
    blit_pkt.u.copy_buf.dst = d_dst_id;

    /* Case 1: full un-scissored depth blit into d_dst discards dead pending depth clear. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        g_recorded_pass_count = 0u;
        blit_pkt.payload_offset = off_full;
        MGLPacket pkts[2] = { clear_pkt, blit_pkt };
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, payload, sizeof(payload),
                                         wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        assert(g_recorded_pass_count == 0u);
        assert(!mglExecutorHasPendingClears(exec));
        assert(mglExecutorGetStats(exec).redundant_clears_skipped >= 1u);
        mglExecutorDestroy(exec);
    }

    /* Case 2: scissored partial depth blit MUST materialize pending depth clear first. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        g_recorded_pass_count = 0u;
        blit_pkt.payload_offset = off_scis;
        MGLPacket pkts[2] = { clear_pkt, blit_pkt };
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, payload, sizeof(payload),
                                         wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        assert(g_recorded_pass_count == 1u);
        assert(g_recorded_passes[0].has_clear);
        mglExecutorDestroy(exec);
    }

    /* Case 3: blit reading d_dst as src MUST materialize pending depth clear first. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        g_recorded_pass_count = 0u;
        blit_pkt.payload_offset = off_rsrc;
        blit_pkt.u.copy_buf.src = d_dst_id;
        blit_pkt.u.copy_buf.dst = d_src_id;
        MGLPacket pkts[2] = { clear_pkt, blit_pkt };
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, payload, sizeof(payload),
                                         wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        assert(g_recorded_pass_count == 1u);
        assert(g_recorded_passes[0].has_clear);
        mglExecutorDestroy(exec);
    }

    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] blit_dst_discards_dead_pending_depth_clear\n");
}

static void test_default_fbo_deferred_clear_discarded_by_full_blit_and_present(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    FakeTexTag src_tag = { 320, 240, 1 };
    int dummy_cb = 23;
    MGLResourceId src_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &src_tag, 0, false);

    Wave9BlockStore store;
    memset(&store, 0, sizeof(store));
    store.fbs[0].is_default_fbo = 1u;
    store.fbs[0].width = 320u;
    store.fbs[0].height = 240u;
    store.fbs[0].samples = 1u;
    store.fbs[0].color[0].texture_id = MGL_RESOURCE_ID_INVALID;
    store.fbs[0].depth.texture_id = MGL_RESOURCE_ID_INVALID;
    store.fbs[0].stencil.texture_id = MGL_RESOURCE_ID_INVALID;
    store.ds[0].depth_test_enable = 1u;
    store.ds[0].depth_write_enable = 1u;
    store.ds[0].depth_func = 0x0201u;

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    hooks.blit_framebuffer = test_blit_fb_cb;

    MGLPayloadClear clr;
    memset(&clr, 0, sizeof(clr));
    clr.clear_mask = 0x4100u; /* color + depth */
    clr.color_buf_mask = 1u;
    clr.color_write_mask[0] = 0x0Fu;
    clr.depth = 1.0;

    MGLPayloadBlit full_to_def;
    memset(&full_to_def, 0, sizeof(full_to_def));
    full_to_def.src_x1 = 320; full_to_def.src_y1 = 240;
    full_to_def.dst_x1 = 320; full_to_def.dst_y1 = 240;
    full_to_def.mask = 0x4000u;
    full_to_def.flags = MGL_BLIT_FLAG_DST_DEFAULT;
    full_to_def.color_src.tex_id = src_id;

    MGLPayloadBlit scis_to_def = full_to_def;
    scis_to_def.flags |= MGL_BLIT_FLAG_SCISSORED;
    scis_to_def.scissor[2] = 64; scis_to_def.scissor[3] = 64;

    uint8_t payload[1024];
    memset(payload, 0, sizeof(payload));
    const uint32_t off_clr = 0u;
    const uint32_t off_full = (uint32_t)sizeof(clr);
    const uint32_t off_scis = off_full + (uint32_t)sizeof(full_to_def);
    assert(off_scis + sizeof(scis_to_def) <= sizeof(payload));
    memcpy(payload + off_clr, &clr, sizeof(clr));
    memcpy(payload + off_full, &full_to_def, sizeof(full_to_def));
    memcpy(payload + off_scis, &scis_to_def, sizeof(scis_to_def));

    MGLPacket clear_pkt;
    memset(&clear_pkt, 0, sizeof(clear_pkt));
    clear_pkt.kind = MGL_PKT_CLEAR;
    clear_pkt.payload_offset = off_clr;
    clear_pkt.sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;

    MGLPacket blit_pkt;
    memset(&blit_pkt, 0, sizeof(blit_pkt));
    blit_pkt.kind = MGL_PKT_BLIT_FRAMEBUFFER;
    blit_pkt.u.copy_buf.src = src_id;
    blit_pkt.u.copy_buf.dst = MGL_RESOURCE_ID_INVALID;

    MGLPacket draw_pkt;
    memset(&draw_pkt, 0, sizeof(draw_pkt));
    draw_pkt.kind = MGL_PKT_DRAW;
    draw_pkt.prim_mode = 0x0004u;
    draw_pkt.u.draw.count = 3u;
    draw_pkt.u.draw.instances = 1u;
    draw_pkt.sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
    draw_pkt.sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

    MGLPacket present_pkt;
    memset(&present_pkt, 0, sizeof(present_pkt));
    present_pkt.kind = MGL_PKT_PRESENT;

    /* Case A: clear(0x4100) -> full blit toDefault(0x4000) -> present => 0 render passes. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        g_recorded_pass_count = 0u;
        blit_pkt.payload_offset = off_full;
        MGLPacket pkts[3] = { clear_pkt, blit_pkt, present_pkt };
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 3, payload, sizeof(payload),
                                         wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        assert(g_recorded_pass_count == 0u);
        assert(!mglExecutorHasPendingClears(exec));
        mglExecutorDestroy(exec);
    }

    /* Case B: clear(0x4100) -> present => 1 pass clearing color only (depth omitted). */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        g_recorded_pass_count = 0u;
        MGLPacket pkts[2] = { clear_pkt, present_pkt };
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, payload, sizeof(payload),
                                         wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        assert(g_recorded_pass_count == 1u);
        assert(g_recorded_passes[0].has_clear);
        assert(g_recorded_passes[0].clr.clear_mask == 0x4000u);
        assert((g_recorded_passes[0].fb.is_default_fbo & 2u) != 0u);
        mglExecutorDestroy(exec);
    }

    /* Case C: clear(0x4100) -> draw on default FBO => 1 pass absorbing 0x4100. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        g_recorded_pass_count = 0u;
        MGLPacket pkts[2] = { clear_pkt, draw_pkt };
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 2, payload, sizeof(payload),
                                         wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        assert(g_recorded_pass_count == 1u);
        assert(g_recorded_passes[0].has_clear);
        assert(g_recorded_passes[0].clr.clear_mask == 0x4100u);
        mglExecutorDestroy(exec);
    }

    /* Case D: clear(0x4100) -> scissored partial blit toDefault => materializes before blit. */
    {
        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);
        g_recorded_pass_count = 0u;
        blit_pkt.payload_offset = off_scis;
        MGLPacket pkts[3] = { clear_pkt, blit_pkt, present_pkt };
        mglHazardTrackerBeginCommandBuffer(ht);
        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 3, payload, sizeof(payload),
                                         wave9_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);
        assert(g_recorded_pass_count == 1u);
        assert(g_recorded_passes[0].has_clear);
        assert(g_recorded_passes[0].clr.clear_mask == 0x4000u);
        mglExecutorDestroy(exec);
    }

    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] default_fbo_deferred_clear_discarded_by_full_blit_and_present\n");
}

static void test_uma_cpu_copy_disjoint_write_range_no_latch(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int dst_tag = 1, src_tag = 2, dummy_cb = 3;
    MGLResourceId dst_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &dst_tag, 65536, false);
    MGLResourceId src_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &src_tag, 65536, false);

    IdxRangeTestState st;
    memset(&st, 0, sizeof(st));

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.user = &st;
    hooks.resolve_pso = resolve_pso_cb;
    hooks.resolve_ds = resolve_ds_cb;
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    hooks.uma_cpu_copy_buffer = test_uma_copy_cb;
    hooks.blit_copy_buffer = test_blit_copy_count_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    IdxRangeBlockStore store;
    memset(&store, 0, sizeof(store));
    store.vtx.used_binding_mask = 1u;
    store.vtx.enabled_attrib_mask = 1u;
    store.vtx.bindings[0].buffer_id = dst_id;
    store.vtx.bindings[0].stride = 16u;
    store.vtx.bindings[0].offset = 0u;
    store.vtx.attribs[0].binding_index = 0u;
    store.vtx.attribs[0].flags = 1u;
    store.vtx.attribs[0].gl_type = 0x1406u;
    store.vtx.attribs[0].size = 4u;

    /* Payloads:
     * 0: copy to dst[0..4096) (will be GPU-blit after draw reads [0..64))
     * 1: copy to dst[8192..12288) (disjoint -> must take UMA CPU copy)
     * 2: copy to dst[4080..4120) (within 64B cache-line of [0..4096) -> must blit) */
    MGLPayloadCopyBuf64 cps[3];
    memset(cps, 0, sizeof(cps));
    cps[0].src = src_id; cps[0].dst = dst_id; cps[0].dst_offset = 0u;    cps[0].size = 4096u;
    cps[1].src = src_id; cps[1].dst = dst_id; cps[1].dst_offset = 8192u; cps[1].size = 4096u;
    cps[2].src = src_id; cps[2].dst = dst_id; cps[2].dst_offset = 4080u; cps[2].size = 40u;

    uint8_t payload[512];
    memset(payload, 0, sizeof(payload));
    memcpy(payload, cps, sizeof(cps));

    MGLPacket draw_pkt;
    memset(&draw_pkt, 0, sizeof(draw_pkt));
    draw_pkt.kind = MGL_PKT_DRAW;
    draw_pkt.prim_mode = 0x0004u;
    draw_pkt.u.draw.first = 0u;
    draw_pkt.u.draw.count = 4u;
    draw_pkt.u.draw.instances = 1u;
    draw_pkt.sv.blk[MGL_BLK_VERTEX_INPUT] = 1u;

    MGLPacket cp_pkts[3];
    memset(cp_pkts, 0, sizeof(cp_pkts));
    for (int i = 0; i < 3; ++i) {
        cp_pkts[i].kind = MGL_PKT_COPY_BUFFER;
        cp_pkts[i].payload_offset = (uint32_t)(i * sizeof(MGLPayloadCopyBuf64));
        cp_pkts[i].u.copy_buf.src = src_id;
        cp_pkts[i].u.copy_buf.dst = dst_id;
    }

    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    MGLPacket seq[4] = { draw_pkt, cp_pkts[0], cp_pkts[1], cp_pkts[2] };
    assert(mglExecutorExecutePackets(exec, seq, 4, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(st.blit_copies == 2u); /* cp[0] and cp[2] */
    assert(st.uma_copies == 1u);  /* cp[1] disjoint */

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] uma_cpu_copy_disjoint_write_range_no_latch\n");
}

typedef struct {
    MGLBlockFramebuffer fb;
    MGLBlockVertexInput vtx;
} HoistWave11Store;

static const void *hoist_wave11_lookup(const void *store, MGLBlockKind kind, uint32_t id) {
    const HoistWave11Store *s = (const HoistWave11Store *)store;
    if (!s || id != 1u) return NULL;
    if (kind == MGL_BLK_FRAMEBUFFER) return &s->fb;
    if (kind == MGL_BLK_VERTEX_INPUT) return &s->vtx;
    return NULL;
}

static void test_hoist_blits_disjoint_draw_and_continue_past_blocked(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int vbo_tag = 1, src_tag = 2, ind_dst_tag = 3, color_tag = 4, dummy_cb = 5;
    MGLResourceId vbo_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &vbo_tag, 65536, false);
    MGLResourceId src_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &src_tag, 65536, false);
    MGLResourceId ind_dst_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &ind_dst_tag, 65536, false);
    MGLResourceId color_id = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &color_tag, 4096, false);

    IdxRangeTestState st;
    memset(&st, 0, sizeof(st));

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.user = &st;
    hooks.resolve_pso = resolve_pso_cb;
    hooks.resolve_ds = resolve_ds_cb;
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    /* No uma_cpu_copy_buffer so all copies go through blit_copy_buffer and reveal pass splits. */
    hooks.blit_copy_buffer = test_blit_copy_count_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    HoistWave11Store store;
    memset(&store, 0, sizeof(store));
    store.fb.width = 64u;
    store.fb.height = 64u;
    store.fb.samples = 1u;
    store.fb.color_attachment_mask = 1u;
    store.fb.color[0].texture_id = color_id;
    store.fb.color[0].gl_format = 0x8058u; /* GL_RGBA8 */

    store.vtx.used_binding_mask = 1u;
    store.vtx.enabled_attrib_mask = 1u;
    store.vtx.bindings[0].buffer_id = vbo_id;
    store.vtx.bindings[0].stride = 16u;
    store.vtx.bindings[0].offset = 0u;
    store.vtx.attribs[0].binding_index = 0u;
    store.vtx.attribs[0].flags = 1u;
    store.vtx.attribs[0].gl_type = 0x1406u;
    store.vtx.attribs[0].size = 4u;

    /* Payloads:
     * 0: disjoint copy to vbo[4096..4160) (draw reads vbo[0..64)) -> HOISTED
     * 1: blocked copy to vbo[0..64) (overlaps draw read) -> NOT hoisted, scan continues!
     * 2: independent copy to ind_dst[0..64) -> HOISTED past blocked copy 1! */
    MGLPayloadCopyBuf64 cps[3];
    memset(cps, 0, sizeof(cps));
    cps[0].src = src_id; cps[0].dst = vbo_id;     cps[0].dst_offset = 4096u; cps[0].size = 64u;
    cps[1].src = src_id; cps[1].dst = vbo_id;     cps[1].dst_offset = 0u;    cps[1].size = 64u;
    cps[2].src = src_id; cps[2].dst = ind_dst_id; cps[2].dst_offset = 0u;    cps[2].size = 64u;

    uint8_t payload[512];
    memset(payload, 0, sizeof(payload));
    memcpy(payload, cps, sizeof(cps));

    MGLPacket draw_pkt;
    memset(&draw_pkt, 0, sizeof(draw_pkt));
    draw_pkt.kind = MGL_PKT_DRAW;
    draw_pkt.prim_mode = 0x0004u;
    draw_pkt.u.draw.first = 0u;
    draw_pkt.u.draw.count = 4u;
    draw_pkt.u.draw.instances = 1u;
    draw_pkt.sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
    draw_pkt.sv.blk[MGL_BLK_VERTEX_INPUT] = 1u;

    MGLPacket cp_pkts[3];
    memset(cp_pkts, 0, sizeof(cp_pkts));
    for (int i = 0; i < 3; ++i) {
        cp_pkts[i].kind = MGL_PKT_COPY_BUFFER;
        cp_pkts[i].payload_offset = (uint32_t)(i * sizeof(MGLPayloadCopyBuf64));
        cp_pkts[i].u.copy_buf.src = src_id;
        cp_pkts[i].u.copy_buf.dst = cps[i].dst;
    }

    g_recorded_pass_count = 0u;
    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);
    MGLPacket seq[6] = { draw_pkt, cp_pkts[0], draw_pkt, cp_pkts[1], cp_pkts[2], draw_pkt };
    assert(mglExecutorExecutePackets(exec, seq, 6, payload, sizeof(payload),
                                     hoist_wave11_lookup, &store) == 0);
    mglExecutorEndCommandBuffer(exec);
    assert(st.blit_copies == 3u);
    /* Only 1 mid-pass split (from blocked cp_pkts[1]) -> 2 render passes total. */
    assert(g_recorded_pass_count == 2u);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] hoist_blits_disjoint_draw_and_continue_past_blocked\n");
}

static void test_read_ranges_gap_merge_preserves_disjoint_slot(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int vbo_tag = 1, src_tag = 2, dummy_cb = 3;
    MGLResourceId vbo_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &vbo_tag, 2u * 1024u * 1024u, false);
    MGLResourceId src_id = mglResourceTableAlloc(rt, MGL_RES_BUFFER, &src_tag, 4096, false);

    IdxRangeTestState st;
    memset(&st, 0, sizeof(st));

    MGLExecutorHooks hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.user = &st;
    hooks.resolve_pso = resolve_pso_cb;
    hooks.resolve_ds = resolve_ds_cb;
    hooks.begin_render_pass_fb = test_record_begin_render_fb_cb;
    hooks.begin_blit_pass = test_begin_blit_cb;
    hooks.uma_cpu_copy_buffer = test_uma_copy_cb;
    hooks.blit_copy_buffer = test_blit_copy_count_cb;

    MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
    assert(exec != NULL);

    IdxRangeBlockStore store;
    memset(&store, 0, sizeof(store));
    store.vtx.used_binding_mask = 1u;
    store.vtx.enabled_attrib_mask = 1u;
    store.vtx.bindings[0].buffer_id = vbo_id;
    store.vtx.bindings[0].stride = 16u;
    store.vtx.bindings[0].offset = 0u;
    store.vtx.attribs[0].binding_index = 0u;
    store.vtx.attribs[0].flags = 1u;
    store.vtx.attribs[0].gl_type = 0x1406u;
    store.vtx.attribs[0].size = 4u;

    mglHazardTrackerBeginCommandBuffer(ht);
    mglExecutorBeginCommandBuffer(exec, &dummy_cb);

    /* Issue 140 disjoint read ranges in [0..560KB) (stride 16, gap of 256 vertices = 4KB). */
    for (uint32_t i = 0u; i < 140u; ++i) {
        MGLPacket draw_pkt;
        memset(&draw_pkt, 0, sizeof(draw_pkt));
        draw_pkt.kind = MGL_PKT_DRAW;
        draw_pkt.prim_mode = 0x0004u;
        draw_pkt.u.draw.first = i * 256u;
        draw_pkt.u.draw.count = 4u;
        draw_pkt.u.draw.instances = 1u;
        draw_pkt.sv.blk[MGL_BLK_VERTEX_INPUT] = 1u;
        assert(mglExecutorExecutePackets(exec, &draw_pkt, 1, NULL, 0u,
                                         idx_range_block_lookup, &store) == 0);
    }

    /* Verify an overlapping copy in [0..64) still detects busy read, while a
     * disjoint copy at 1MB takes UMA CPU copy without whole_read promotion. */
    MGLPayloadCopyBuf64 cp_disjoint;
    memset(&cp_disjoint, 0, sizeof(cp_disjoint));
    cp_disjoint.src = src_id;
    cp_disjoint.dst = vbo_id;
    cp_disjoint.dst_offset = 1024u * 1024u;
    cp_disjoint.size = 4096u;
    MGLPayloadCopyBuf64 cp_overlap = cp_disjoint;
    cp_overlap.dst_offset = 0u;
    cp_overlap.size = 64u;
    uint8_t payload[256];
    memset(payload, 0, sizeof(payload));
    memcpy(payload, &cp_disjoint, sizeof(cp_disjoint));
    memcpy(payload + sizeof(cp_disjoint), &cp_overlap, sizeof(cp_overlap));

    MGLPacket copy_disjoint;
    memset(&copy_disjoint, 0, sizeof(copy_disjoint));
    copy_disjoint.kind = MGL_PKT_COPY_BUFFER;
    copy_disjoint.payload_offset = 0u;
    copy_disjoint.u.copy_buf.src = src_id;
    copy_disjoint.u.copy_buf.dst = vbo_id;

    MGLPacket copy_overlap = copy_disjoint;
    copy_overlap.payload_offset = (uint32_t)sizeof(cp_disjoint);

    assert(mglExecutorExecutePackets(exec, &copy_disjoint, 1, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.uma_copies == 1u);
    assert(st.blit_copies == 0u);
    assert(mglExecutorExecutePackets(exec, &copy_overlap, 1, payload, sizeof(payload),
                                     idx_range_block_lookup, &store) == 0);
    assert(st.blit_copies == 1u);
    mglExecutorEndCommandBuffer(exec);

    mglExecutorDestroy(exec);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] read_ranges_gap_merge_preserves_disjoint_slot\n");
}

typedef struct InlineClearGuardState {
    uint32_t pass_count;
    uint32_t pass_depth_pad0[8];
    bool     pass_is_default[8];
    uint32_t inline_calls;
    uint32_t clear_rect_calls;
    uint32_t resolve_calls;
    bool     resolve_dc_depth[8];
} InlineClearGuardState;

static void *icg_begin_rp_fb(void *user, void *cb, const MGLBlockFramebuffer *fb,
                             bool has_clear, const MGLPayloadClear *clr) {
    (void)cb; (void)has_clear; (void)clr;
    static int dummy_enc = 0;
    InlineClearGuardState *st = (InlineClearGuardState *)user;
    if (st->pass_count < 8u && fb) {
        st->pass_depth_pad0[st->pass_count] = fb->depth.pad[0];
        st->pass_is_default[st->pass_count] = (fb->is_default_fbo != 0u);
    }
    st->pass_count++;
    return &dummy_enc;
}

static bool icg_clear_inline(void *user, void *enc,
                             const MGLBlockFramebuffer *fb,
                             const MGLPayloadClear *clr) {
    (void)enc; (void)fb; (void)clr;
    InlineClearGuardState *st = (InlineClearGuardState *)user;
    st->inline_calls++;
    return true;
}

static void icg_clear_rect(void *user, void *cb,
                           const MGLBlockFramebuffer *fb,
                           const MGLPayloadClear *clr) {
    (void)cb; (void)fb; (void)clr;
    InlineClearGuardState *st = (InlineClearGuardState *)user;
    st->clear_rect_calls++;
}

static void icg_resolve_stores(void *user, void *enc,
                               uint8_t dc_color, bool dc_depth, bool dc_stencil) {
    (void)enc; (void)dc_color; (void)dc_stencil;
    InlineClearGuardState *st = (InlineClearGuardState *)user;
    if (st->resolve_calls < 8u) {
        st->resolve_dc_depth[st->resolve_calls] = dc_depth;
    }
    st->resolve_calls++;
}

static void test_inline_depth_clear_not_discarded_by_dontcare(void) {
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    int tex_tags[3] = { 1, 2, 3 };
    int dummy_cb = 9;
    MGLResourceId main_color = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[0], 0, false);
    MGLResourceId main_depth = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[1], 0, false);
    MGLResourceId other_color = mglResourceTableAlloc(rt, MGL_RES_TEXTURE, &tex_tags[2], 0, false);

    TbdrBlockStore store;
    memset(&store, 0, sizeof(store));
    store.ds.depth_test_enable = 1u;
    store.ds.depth_write_enable = 1u;
    store.ds.depth_func = 0x0203u; /* GL_LEQUAL */
    /* blk 1: main (C+D) */
    store.fbs[0] = make_offscreen_fb(main_color, main_depth, MGL_RESOURCE_ID_INVALID, 128u, 128u);
    /* blk 2: scratch (D-only) */
    store.fbs[1] = make_offscreen_fb(MGL_RESOURCE_ID_INVALID, main_depth, MGL_RESOURCE_ID_INVALID, 128u, 128u);
    store.fbs[1].draw_buffer_count = 1u;
    store.fbs[1].draw_buffers[0] = 0xFFu;
    /* blk 3: other (C-only) */
    store.fbs[2] = make_offscreen_fb(other_color, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID, 128u, 128u);
    /* blk 4: default FBO (C+D) */
    memset(&store.fbs[3], 0, sizeof(store.fbs[3]));
    store.fbs[3].is_default_fbo = 1u;
    store.fbs[3].width = 128u;
    store.fbs[3].height = 128u;
    store.fbs[3].samples = 1u;
    store.fbs[3].color_attachment_mask = 1u;
    store.fbs[3].draw_buffer_count = 1u;
    store.fbs[3].draw_buffers[0] = 0u;

    MGLPayloadClear dclr;
    memset(&dclr, 0, sizeof(dclr));
    dclr.clear_mask = 0x0100u; /* GL_DEPTH_BUFFER_BIT */
    dclr.depth = 1.0;

    MGLPayloadInvalidate inv;
    memset(&inv, 0, sizeof(inv));
    inv.depth_invalidate = 1u;
    inv.depth.tex_id = main_depth;
    inv.depth.level = 0u;
    inv.depth.layer = 0u;

    uint8_t payload[1024];
    memset(payload, 0, sizeof(payload));
    const uint32_t dclr_off = 0u;
    const uint32_t inv_off = (uint32_t)sizeof(MGLPayloadClear);
    memcpy(payload + dclr_off, &dclr, sizeof(dclr));
    memcpy(payload + inv_off, &inv, sizeof(inv));

    /* Case 1: Offscreen Pass B -> depth-only scratch clear -> fboOther -> Pass C */
    {
        InlineClearGuardState st;
        memset(&st, 0, sizeof(st));
        MGLExecutorHooks hooks;
        memset(&hooks, 0, sizeof(hooks));
        hooks.user = &st;
        hooks.begin_render_pass_fb = icg_begin_rp_fb;
        hooks.clear_inline_in_pass = icg_clear_inline;
        hooks.clear_rect_cb = icg_clear_rect;
        hooks.resolve_render_pass_stores = icg_resolve_stores;

        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);

        MGLPacket pkts[4];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3u;
        pkts[0].u.draw.instances = 1u;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

        pkts[1].kind = MGL_PKT_CLEAR;
        pkts[1].payload_offset = dclr_off;
        pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;

        pkts[2] = pkts[0];
        pkts[2].sv.blk[MGL_BLK_FRAMEBUFFER] = 3u;

        pkts[3] = pkts[0];

        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 4, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        MGLExecutorStats es = mglExecutorGetStats(exec);
        assert(st.pass_count == 3u);
        assert((st.pass_depth_pad0[0] & 1u) == 0u);
        assert((st.pass_depth_pad0[0] & 4u) != 0u);
        assert(es.inline_clears == 1u);
        assert(st.inline_calls == 1u);
        assert(st.resolve_calls >= 1u);
        assert(st.resolve_dc_depth[0] == false);
        mglExecutorDestroy(exec);
    }

    /* Case 2: Default FBO draw -> depth-only clear -> offscreen draw -> default FBO draw */
    {
        InlineClearGuardState st;
        memset(&st, 0, sizeof(st));
        MGLExecutorHooks hooks;
        memset(&hooks, 0, sizeof(hooks));
        hooks.user = &st;
        hooks.begin_render_pass_fb = icg_begin_rp_fb;
        hooks.clear_inline_in_pass = icg_clear_inline;
        hooks.clear_rect_cb = icg_clear_rect;
        hooks.resolve_render_pass_stores = icg_resolve_stores;

        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);

        MGLPacket pkts[4];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].kind = MGL_PKT_DRAW;
        pkts[0].prim_mode = 0x0004u;
        pkts[0].u.draw.count = 3u;
        pkts[0].u.draw.instances = 1u;
        pkts[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 4u;
        pkts[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;

        pkts[1].kind = MGL_PKT_CLEAR;
        pkts[1].payload_offset = dclr_off;
        pkts[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 4u;

        pkts[2] = pkts[0];
        pkts[2].sv.blk[MGL_BLK_FRAMEBUFFER] = 3u;

        pkts[3] = pkts[0];

        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, pkts, 4, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        MGLExecutorStats es = mglExecutorGetStats(exec);
        assert(st.pass_count == 3u);
        assert(st.pass_is_default[0]);
        assert((st.pass_depth_pad0[0] & 1u) == 0u);
        assert((st.pass_depth_pad0[0] & 4u) != 0u);
        assert(es.inline_clears == 1u);
        assert(st.inline_calls == 1u);
        assert(st.resolve_calls >= 1u);
        assert(st.resolve_dc_depth[0] == false);
        mglExecutorDestroy(exec);
    }

    /* Case 3: Safety guard - pass already baked StoreActionDontCare (depth.pad[0] & 1u)
     * must refuse inline depth clear rather than discarding it on pass close. */
    {
        InlineClearGuardState st;
        memset(&st, 0, sizeof(st));
        MGLExecutorHooks hooks;
        memset(&hooks, 0, sizeof(hooks));
        hooks.user = &st;
        hooks.begin_render_pass_fb = icg_begin_rp_fb;
        hooks.clear_inline_in_pass = icg_clear_inline;
        hooks.clear_rect_cb = icg_clear_rect;
        hooks.resolve_render_pass_stores = icg_resolve_stores;

        MGLExecutor *exec = mglExecutorCreate(rt, ht, NULL, NULL, &hooks);
        assert(exec != NULL);

        MGLPacket chunk1[2];
        memset(chunk1, 0, sizeof(chunk1));
        chunk1[0].kind = MGL_PKT_DRAW;
        chunk1[0].prim_mode = 0x0004u;
        chunk1[0].u.draw.count = 3u;
        chunk1[0].u.draw.instances = 1u;
        chunk1[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 1u;
        chunk1[0].sv.blk[MGL_BLK_DEPTH_STENCIL] = 1u;
        chunk1[1].kind = MGL_PKT_INVALIDATE;
        chunk1[1].payload_offset = inv_off;

        MGLPacket chunk2[3];
        memset(chunk2, 0, sizeof(chunk2));
        chunk2[0].kind = MGL_PKT_CLEAR;
        chunk2[0].payload_offset = dclr_off;
        chunk2[0].sv.blk[MGL_BLK_FRAMEBUFFER] = 2u;
        chunk2[1] = chunk1[0];
        chunk2[1].sv.blk[MGL_BLK_FRAMEBUFFER] = 3u;
        chunk2[2] = chunk1[0];

        mglExecutorBeginCommandBuffer(exec, &dummy_cb);
        assert(mglExecutorExecutePackets(exec, chunk1, 2, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        assert(mglExecutorExecutePackets(exec, chunk2, 3, payload, sizeof(payload),
                                         tbdr_block_lookup, &store) == 0);
        mglExecutorEndCommandBuffer(exec);

        MGLExecutorStats es = mglExecutorGetStats(exec);
        assert((st.pass_depth_pad0[0] & 1u) != 0u);
        assert(es.inline_clears == 0u);
        assert(st.inline_calls == 0u);
        mglExecutorDestroy(exec);
    }

    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    printf("  [PASS] inline_depth_clear_not_discarded_by_dontcare\n");
}

int main(void) {
    printf("=== test_packet_pipeline ===\n");
    test_memory_pool();
    test_memory_pool_cursors_and_encode_ring();
    test_end_to_end_pipeline();
    test_extended_packets();
    test_null_buffer_guards_and_dispatch_gz();
    test_render_barrier_splits_and_ro_storage();
    test_tbdr_clear_batch_invalidate_and_default_ds();
    test_cross_chunk_store_action_unknown_depth_discard();
    test_effective_fb_render_pass_merge();
    test_inline_depth_clear_keeps_render_pass();
    test_inline_depth_clear_not_discarded_by_dontcare();
    test_clean_clear_tracking_and_invalidation();
    test_pending_depth_clear_no_overlap_on_color_only_pass();
    test_color_only_draw_merges_into_depth_pass();
    test_blit_dst_discards_dead_pending_depth_clear();
    test_default_fbo_deferred_clear_discarded_by_full_blit_and_present();
    test_index_range_skip_when_whole_read();
    test_uma_cpu_copy_disjoint_write_range_no_latch();
    test_hoist_blits_disjoint_draw_and_continue_past_blocked();
    test_read_ranges_gap_merge_preserves_disjoint_slot();
    printf("ALL PACKET PIPELINE TESTS PASSED.\n");
    return 0;
}
