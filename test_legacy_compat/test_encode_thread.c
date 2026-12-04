/* SPDX-License-Identifier: LGPL-3.0-only
 * Multi-threaded GPU-free unit test for backend/encode_thread + spsc_ring
 * streaming chunks from Frontend Recorder -> Async Encode Thread -> Executor.
 */
#include "block_pool.h"
#include "encode_thread.h"
#include "executor.h"
#include "fe_state.h"
#include "hazard_tracker.h"
#include "memory_pool.h"
#include "recorder.h"
#include "resource_table.h"
#include "retire_queue.h"

#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Dry-run timeline stubs so test_encode_thread links with zero Metal frameworks. */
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

typedef struct OwnedChunk {
    MGLPacket *packets;
    uint8_t   *payload;
    uint32_t   packet_count;
    uint32_t   payload_size;
} OwnedChunk;

static atomic_uint g_released_chunks = 0;
static atomic_uint g_cb_begins = 0;
static atomic_uint g_cb_commits = 0;

static void *begin_cb_hook(void *user) {
    (void)user;
    atomic_fetch_add(&g_cb_begins, 1u);
    return (void *)0x1; /* non-null sentinel */
}

static void commit_cb_hook(void *user, void *mtl_cb) {
    (void)user;
    assert(mtl_cb == (void *)0x1);
    atomic_fetch_add(&g_cb_commits, 1u);
}

static void release_chunk_cb(void *chunk_handle, void *user) {
    (void)user;
    OwnedChunk *oc = (OwnedChunk *)chunk_handle;
    free(oc->packets);
    free(oc->payload);
    free(oc);
    atomic_fetch_add(&g_released_chunks, 1u);
}

static const void *pool_lookup_cb(const void *store, MGLBlockKind kind, MGLBlockId id) {
    return mglBlockPoolGet((const MGLBlockPool *)store, kind, id);
}

static void run_encode_mode(bool async_mode) {
    atomic_store(&g_released_chunks, 0u);
    atomic_store(&g_cb_begins, 0u);
    atomic_store(&g_cb_commits, 0u);

    MGLBlockPool *bp = mglBlockPoolCreate();
    MGLFrontendState fe;
    mglFeStateInit(&fe, false);

    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    MGLRetireQueue *rq = mglRetireQueueCreate();
    MGLMemoryPool *mp = mglMemoryPoolCreate(NULL, 16384, rq);
    MGLExecutor *exec = mglExecutorCreate(rt, ht, mp, NULL, NULL);

    MGLEncodeThreadHooks eth = {NULL, begin_cb_hook, commit_cb_hook};
    MGLEncodeThread *et = mglEncodeThreadCreate(exec, async_mode, &eth);
    assert(et != NULL);

    /* Publish one stable state vector for all 128 submitted chunks (exceeds ring cap 64
     * to exercise backpressure!). */
    fe.program.executable_id[0] = 1;
    fe.program.active_stage_mask = (1u << 0) | (1u << 4);
    fe.dirty_block_mask |= (1u << MGL_BLK_PROGRAM);
    MGLStateVector sv = mglFePublishStateVector(&fe, bp, MGL_ALL_BLOCKS_MASK);

    const uint32_t kChunks = 128u;
    const uint32_t kPktsPerChunk = 8u;
    for (uint32_t c = 0; c < kChunks; ++c) {
        OwnedChunk *oc = (OwnedChunk *)calloc(1, sizeof(*oc));
        oc->packet_count = kPktsPerChunk;
        oc->packets = (MGLPacket *)calloc(kPktsPerChunk, sizeof(MGLPacket));
        for (uint32_t p = 0; p < kPktsPerChunk; ++p) {
            oc->packets[p].kind = MGL_PKT_DRAW;
            oc->packets[p].prim_mode = MGL_PRIM_TRIANGLES;
            oc->packets[p].sv = sv;
            oc->packets[p].u.draw.first = 0;
            oc->packets[p].u.draw.count = 3;
            oc->packets[p].u.draw.instances = 1;
        }
        MGLEncodeWorkItem item;
        memset(&item, 0, sizeof(item));
        item.packets = oc->packets;
        item.packet_count = oc->packet_count;
        item.lookup_fn = pool_lookup_cb;
        item.block_store = bp;
        item.chunk_handle = oc;
        item.release_fn = release_chunk_cb;
        item.commit_after = ((c % 32u) == 31u);
        uint64_t seq = mglEncodeThreadSubmit(et, &item);
        assert(seq == c + 1u);
        if ((c % 16u) == 7u) {
            mglEncodeThreadKick(et);
        }
    }

    mglEncodeThreadDrain(et);

    MGLEncodeThreadStats ets = mglEncodeThreadGetStats(et);
    assert(ets.chunks_submitted == kChunks);
    assert(ets.chunks_completed == kChunks);
    assert(atomic_load(&g_released_chunks) == kChunks);
    assert(atomic_load(&g_cb_commits) >= 4u);

    MGLExecutorStats exs = mglExecutorGetStats(exec);
    assert(exs.packets_executed == (uint64_t)kChunks * kPktsPerChunk);
    assert(exs.draws_issued == (uint64_t)kChunks * kPktsPerChunk);

    mglEncodeThreadDestroy(et);
    mglFeStateDestroy(&fe, bp);
    uint32_t live = 999u;
    mglBlockPoolStats(bp, NULL, NULL, &live);
    assert(live == 0u);

    mglExecutorDestroy(exec);
    mglMemoryPoolDestroy(mp);
    mglRetireQueueDestroy(rq);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    mglBlockPoolDestroy(bp);

    printf("  [PASS] encode_thread (%s: chunks=%llu, draws=%llu, commits=%llu, backpressure=%llu)\n",
           async_mode ? "async" : "sync",
           (unsigned long long)ets.chunks_completed,
           (unsigned long long)exs.draws_issued,
           (unsigned long long)ets.commits,
           (unsigned long long)ets.backpressure_waits);
}

typedef struct OwnedDrainBridge {
    MGLEncodeThread *et;
    MGLRecorder     *rec;
} OwnedDrainBridge;

static void recycle_chunk_cb(void *chunk_handle, void *user) {
    mglRecorderRecycleChunk((MGLRecorder *)user, (MGLPacketChunk *)chunk_handle);
    atomic_fetch_add(&g_released_chunks, 1u);
}

static bool owned_drain_cb(void *user, MGLPacketChunk *chunk, MGLBlockPool *pool) {
    OwnedDrainBridge *br = (OwnedDrainBridge *)user;
    MGLEncodeWorkItem item;
    memset(&item, 0, sizeof(item));
    item.packets = chunk->packets;
    item.packet_count = chunk->packet_count;
    item.payload_base = chunk->payload_used > 0u ? chunk->payload : NULL;
    item.payload_size = chunk->payload_used;
    item.lookup_fn = pool_lookup_cb;
    item.block_store = pool;
    item.chunk_handle = chunk;
    item.release_fn = recycle_chunk_cb;
    item.release_user = br->rec;
    mglEncodeThreadSubmit(br->et, &item);
    return true;
}

static void run_owned_chunk_stress(void) {
    atomic_store(&g_released_chunks, 0u);
    atomic_store(&g_cb_begins, 0u);
    atomic_store(&g_cb_commits, 0u);

    MGLBlockPool *bp = mglBlockPoolCreate();
    MGLFrontendState fe;
    mglFeStateInit(&fe, false);
    MGLResourceTable *rt = mglResourceTableCreate(16);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    MGLRetireQueue *rq = mglRetireQueueCreate();
    MGLMemoryPool *mp = mglMemoryPoolCreate(NULL, 16384, rq);
    MGLExecutor *exec = mglExecutorCreate(rt, ht, mp, NULL, NULL);
    MGLEncodeThreadHooks eth = {NULL, begin_cb_hook, commit_cb_hook};
    MGLEncodeThread *et = mglEncodeThreadCreate(exec, true, &eth);
    MGLRecorder *rec = mglRecorderCreate(bp, NULL, NULL, false);
    OwnedDrainBridge br = {et, rec};
    mglRecorderSetOwnedDrain(rec, owned_drain_cb, &br);

    fe.program.executable_id[0] = 1;
    fe.program.active_stage_mask = (1u << 0) | (1u << 4);
    fe.dirty_block_mask |= (1u << MGL_BLK_PROGRAM);

    /* 2000 rapid flushes + periodic drains to stress wake/done synchronization
     * and zero-copy chunk recycling without lost wakeups or refcount leaks. */
    const uint32_t kBatches = 2000u;
    for (uint32_t b = 0; b < kBatches; ++b) {
        for (uint32_t d = 0; d < 4u; ++d) {
            assert(mglRecPushDraw(rec, &fe, MGL_PRIM_TRIANGLES, 0, 3, 1, 0) == 0);
        }
        mglRecorderFlush(rec);
        if ((b % 37u) == 0u) {
            mglEncodeThreadDrain(et);
        }
    }
    mglEncodeThreadDrain(et);

    assert(atomic_load(&g_released_chunks) == kBatches);
    MGLExecutorStats exs = mglExecutorGetStats(exec);
    assert(exs.draws_issued == (uint64_t)kBatches * 4u);

    mglRecorderDestroy(rec);
    mglEncodeThreadDestroy(et);
    mglFeStateDestroy(&fe, bp);
    uint32_t live = 999u;
    mglBlockPoolStats(bp, NULL, NULL, &live);
    assert(live == 0u);

    mglExecutorDestroy(exec);
    mglMemoryPoolDestroy(mp);
    mglRetireQueueDestroy(rq);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    mglBlockPoolDestroy(bp);

    printf("  [PASS] owned_chunk_stress (batches=%u, draws=%llu, live=0)\n",
           kBatches, (unsigned long long)exs.draws_issued);
}

int main(void) {
    printf("=== test_encode_thread ===\n");
    run_encode_mode(false);
    run_encode_mode(true);
    run_owned_chunk_stress();
    printf("ALL ENCODE THREAD TESTS PASSED.\n");
    return 0;
}
