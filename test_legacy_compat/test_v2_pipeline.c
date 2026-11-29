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
#include <string.h>

/* Dry-run timeline stubs so test_v2_pipeline links with zero Metal frameworks. */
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

    printf("  [PASS] v2_pipeline (packets=%llu, draws=%llu, multi=%llu, mesh_gs=%llu, passes=%llu, pso_skip=%llu)\n",
           (unsigned long long)st.packets_executed,
           (unsigned long long)st.draws_issued,
           (unsigned long long)st.multi_draw_batches,
           (unsigned long long)st.mesh_gs_draws,
           (unsigned long long)st.passes_opened,
           (unsigned long long)sh_stats.pso_skipped);
}

int main(void) {
    printf("=== test_v2_pipeline ===\n");
    test_memory_pool();
    test_end_to_end_pipeline();
    printf("ALL V2 PIPELINE TESTS PASSED.\n");
    return 0;
}
