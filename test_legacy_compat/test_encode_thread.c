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
#include <pthread.h>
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

    MGLEncodeThreadHooks eth = {NULL, begin_cb_hook, commit_cb_hook, NULL};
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
    MGLEncodeThreadHooks eth = {NULL, begin_cb_hook, commit_cb_hook, NULL};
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

typedef struct PendingOverflowEntry {
    uint64_t token;
    MGLResourceId rid;
} PendingOverflowEntry;

typedef struct DeferredRetireEntry {
    uint64_t retire_seq;
    MGLResourceId rid;
} DeferredRetireEntry;

typedef struct CopyStreamStress {
    MGLMemoryPool    *mp;
    MGLResourceTable *rt;
    MGLEncodeThread  *et;
    MGLRecorder      *rec;
    atomic_uint_least64_t next_tl;
    atomic_uint_least64_t completed_tl;
    atomic_uint_least64_t verified_copies;
    atomic_uint_least64_t mismatch_copies;
    atomic_uint_least64_t null_src_copies;
    atomic_uint_least64_t overflow_allocs;
    pthread_mutex_t ov_mu;
    uint64_t        ov_next_token;
    PendingOverflowEntry *ov_entries;
    size_t          ov_count;
    size_t          ov_cap;
    pthread_mutex_t def_mu;
    DeferredRetireEntry *def_entries;
    size_t          def_count;
    size_t          def_cap;
    void           *main_ring_buf;
    MGLResourceId   main_ring_rid;
} CopyStreamStress;

static void stress_free_release(void *obj) {
    free(obj);
}

static uint64_t stress_ov_push(CopyStreamStress *st, MGLResourceId rid) {
    pthread_mutex_lock(&st->ov_mu);
    uint64_t tok = ++st->ov_next_token;
    if (st->ov_count == st->ov_cap) {
        size_t ncap = st->ov_cap ? st->ov_cap * 2u : 64u;
        PendingOverflowEntry *n = (PendingOverflowEntry *)realloc(
            st->ov_entries, ncap * sizeof(*n));
        assert(n != NULL);
        st->ov_entries = n;
        st->ov_cap = ncap;
    }
    st->ov_entries[st->ov_count++] = (PendingOverflowEntry){tok, rid};
    pthread_mutex_unlock(&st->ov_mu);
    return tok;
}

static uint64_t stress_ov_token(CopyStreamStress *st) {
    pthread_mutex_lock(&st->ov_mu);
    uint64_t tok = st->ov_next_token;
    pthread_mutex_unlock(&st->ov_mu);
    return tok;
}

static void stress_def_push(CopyStreamStress *st, uint64_t seq, MGLResourceId rid) {
    pthread_mutex_lock(&st->def_mu);
    if (st->def_count == st->def_cap) {
        size_t ncap = st->def_cap ? st->def_cap * 2u : 64u;
        DeferredRetireEntry *n = (DeferredRetireEntry *)realloc(
            st->def_entries, ncap * sizeof(*n));
        assert(n != NULL);
        st->def_entries = n;
        st->def_cap = ncap;
    }
    st->def_entries[st->def_count++] = (DeferredRetireEntry){seq, rid};
    pthread_mutex_unlock(&st->def_mu);
}

static void stress_ov_promote(CopyStreamStress *st, uint64_t max_tok, uint64_t seq) {
    if (max_tok == 0u) return;
    MGLResourceId local[64];
    MGLResourceId *ready = local;
    size_t ready_n = 0u, ready_cap = 64u;
    pthread_mutex_lock(&st->ov_mu);
    size_t w = 0u;
    for (size_t i = 0u; i < st->ov_count; ++i) {
        if (st->ov_entries[i].token <= max_tok) {
            if (ready_n == ready_cap) {
                size_t ncap = ready_cap * 2u;
                MGLResourceId *nb = (ready == local)
                    ? (MGLResourceId *)malloc(ncap * sizeof(*nb))
                    : (MGLResourceId *)realloc(ready, ncap * sizeof(*nb));
                assert(nb != NULL);
                if (ready == local) memcpy(nb, local, ready_n * sizeof(*nb));
                ready = nb;
                ready_cap = ncap;
            }
            ready[ready_n++] = st->ov_entries[i].rid;
        } else {
            if (w != i) st->ov_entries[w] = st->ov_entries[i];
            ++w;
        }
    }
    st->ov_count = w;
    pthread_mutex_unlock(&st->ov_mu);
    for (size_t i = 0u; i < ready_n; ++i) {
        stress_def_push(st, seq, ready[i]);
    }
    if (ready != local) free(ready);
}

static void stress_def_drain(CopyStreamStress *st, uint64_t encoded_seq) {
    MGLResourceId local[64];
    MGLResourceId *ready = local;
    size_t ready_n = 0u, ready_cap = 64u;
    pthread_mutex_lock(&st->def_mu);
    size_t w = 0u;
    for (size_t i = 0u; i < st->def_count; ++i) {
        if (st->def_entries[i].retire_seq <= encoded_seq) {
            if (ready_n == ready_cap) {
                size_t ncap = ready_cap * 2u;
                MGLResourceId *nb = (ready == local)
                    ? (MGLResourceId *)malloc(ncap * sizeof(*nb))
                    : (MGLResourceId *)realloc(ready, ncap * sizeof(*nb));
                assert(nb != NULL);
                if (ready == local) memcpy(nb, local, ready_n * sizeof(*nb));
                ready = nb;
                ready_cap = ncap;
            }
            ready[ready_n++] = st->def_entries[i].rid;
        } else {
            if (w != i) st->def_entries[w] = st->def_entries[i];
            ++w;
        }
    }
    st->def_count = w;
    pthread_mutex_unlock(&st->def_mu);
    for (size_t i = 0u; i < ready_n; ++i) {
        mglResourceTableFreeImmediate(st->rt, ready[i]);
    }
    if (ready != local) free(ready);
}

static void stress_stamp_cb(void *user, uint64_t *out_cursor, uint64_t *out_ov) {
    CopyStreamStress *st = (CopyStreamStress *)user;
    *out_cursor = mglMemoryPoolGetUploadCursor(st->mp);
    *out_ov = stress_ov_token(st);
}

static void *stress_begin_cb(void *user) {
    (void)user;
    return (void *)0x2;
}

static void stress_commit_cb(void *user, void *mtl_cb) {
    CopyStreamStress *st = (CopyStreamStress *)user;
    assert(mtl_cb == (void *)0x2);
    const uint64_t sig = atomic_fetch_add(&st->next_tl, 1u) + 1u;
    MGLEncodeThreadStats ets = mglEncodeThreadGetStats(st->et);
    mglMemoryPoolMarkRingFenceAt(st->mp, sig, ets.encoded_ring_cursor);
    mglMemoryPoolMarkEncodeRingFence(st->mp, sig);
    stress_def_drain(st, ets.chunks_encoded);
    /* Simulate GPU completion of the committed CB immediately on the encode
     * thread so the producer wraps and reclaims aggressively under concurrency. */
    atomic_store(&st->completed_tl, sig);
}

static void *stress_begin_blit(void *user, void *mtl_cb) {
    (void)user;
    (void)mtl_cb;
    return (void *)0x3;
}

static uint8_t stress_pattern_byte(uint64_t copy_id, uint64_t byte_idx) {
    return (uint8_t)(((copy_id * 131u) ^ (byte_idx * 17u) ^ (copy_id >> 8)) & 0xFFu);
}

static void stress_blit_copy_buffer(void *user,
                                    void *enc,
                                    const void *src_mtl,
                                    uint64_t src_off,
                                    const void *dst_mtl,
                                    uint64_t dst_off,
                                    uint64_t size) {
    CopyStreamStress *st = (CopyStreamStress *)user;
    assert(enc == (void *)0x3);
    assert(dst_mtl != NULL);
    if (!src_mtl) {
        atomic_fetch_add(&st->null_src_copies, 1u);
        return;
    }
    const uint8_t *bytes = (const uint8_t *)src_mtl + src_off;
    const uint64_t copy_id = dst_off;
    bool ok = true;
    for (uint64_t i = 0u; i < size; ++i) {
        if (bytes[i] != stress_pattern_byte(copy_id, i)) {
            ok = false;
            break;
        }
    }
    if (ok) {
        atomic_fetch_add(&st->verified_copies, 1u);
    } else {
        atomic_fetch_add(&st->mismatch_copies, 1u);
    }
}

static void stress_recycle_cb(void *chunk_handle, void *user) {
    mglRecorderRecycleChunk((MGLRecorder *)user, (MGLPacketChunk *)chunk_handle);
}

static bool stress_owned_drain_cb(void *user, MGLPacketChunk *chunk, MGLBlockPool *pool) {
    CopyStreamStress *st = (CopyStreamStress *)user;
    MGLEncodeWorkItem item;
    memset(&item, 0, sizeof(item));
    item.packets = chunk->packets;
    item.packet_count = chunk->packet_count;
    item.payload_base = chunk->payload_used > 0u ? chunk->payload : NULL;
    item.payload_size = chunk->payload_used;
    item.lookup_fn = pool_lookup_cb;
    item.block_store = pool;
    item.chunk_handle = chunk;
    item.release_fn = stress_recycle_cb;
    item.release_user = st->rec;
    item.upload_ring_cursor = chunk->upload_ring_cursor;
    item.commit_after = true;
    const uint64_t seq = mglEncodeThreadSubmit(st->et, &item);
    if (seq > 0u && chunk->overflow_token > 0u) {
        stress_ov_promote(st, chunk->overflow_token, seq);
    }
    return true;
}

static void run_async_copy_buffer_stress(void) {
    CopyStreamStress st;
    memset(&st, 0, sizeof(st));
    pthread_mutex_init(&st.ov_mu, NULL);
    pthread_mutex_init(&st.def_mu, NULL);

    MGLBlockPool *bp = mglBlockPoolCreate();
    st.rt = mglResourceTableCreate(64);
    mglResourceTableSetOwnership(st.rt, NULL, stress_free_release);
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    MGLRetireQueue *rq = mglRetireQueueCreate();
    /* Tiny 16 KB upload ring forces heavy wrapping, overflows, and concurrent reclamation. */
    st.mp = mglMemoryPoolCreate(NULL, 16384, rq);

    MGLExecutorHooks exh;
    memset(&exh, 0, sizeof(exh));
    exh.user = &st;
    exh.begin_blit_pass = stress_begin_blit;
    exh.blit_copy_buffer = stress_blit_copy_buffer;
    MGLExecutor *exec = mglExecutorCreate(st.rt, ht, st.mp, NULL, &exh);

    MGLEncodeThreadHooks eth = {&st, stress_begin_cb, stress_commit_cb, NULL};
    st.et = mglEncodeThreadCreate(exec, true, &eth);
    st.rec = mglRecorderCreate(bp, NULL, NULL, false);
    mglRecorderSetOwnedDrain(st.rec, stress_owned_drain_cb, &st);
    mglRecorderSetUploadStampFn(st.rec, stress_stamp_cb, &st);

    uint8_t dummy_dst = 0;
    MGLResourceId dst_rid = mglResourceTableAlloc(st.rt, MGL_RES_BUFFER, &dummy_dst, 4096, true);
    /* Prevent stress_free_release from calling free(&dummy_dst) on teardown by clearing release fn at end. */
    const uint32_t kCopies = 5000u;
    for (uint32_t i = 0u; i < kCopies; ++i) {
        const uint64_t comp = atomic_load(&st.completed_tl);
        if (comp > 0u) {
            mglMemoryPoolReclaim(st.mp, comp);
        }
        /* Mix small/medium ring uploads with occasional oversized (> 16 KB) overflow buffers. */
        uint64_t sz = (i % 73u == 0u) ? 20480u : (uint64_t)(64u + ((i * 37u) % 2048u));
        MGLUploadSlice slice;
        assert(mglMemoryPoolAllocUploadEx(st.mp, sz, 16u, comp + 1u, false, &slice));
        uint8_t *dst_bytes = slice.cpu_ptr;
        for (uint64_t b = 0u; b < sz; ++b) {
            dst_bytes[b] = stress_pattern_byte(i, b);
        }
        MGLResourceId src_rid = MGL_RESOURCE_ID_INVALID;
        if (!slice.is_overflow) {
            if (!st.main_ring_buf) {
                st.main_ring_buf = slice.mtl_buffer;
                st.main_ring_rid = mglResourceTableAlloc(
                    st.rt, MGL_RES_BUFFER, slice.mtl_buffer, 16384u, true);
            }
            assert(st.main_ring_buf == slice.mtl_buffer);
            src_rid = st.main_ring_rid;
        } else {
            atomic_fetch_add(&st.overflow_allocs, 1u);
            src_rid = mglResourceTableAlloc(
                st.rt, MGL_RES_BUFFER, slice.mtl_buffer, sz, true);
            assert(src_rid != MGL_RESOURCE_ID_INVALID);
            (void)stress_ov_push(&st, src_rid);
        }
        MGLPayloadCopyBuf64 cp;
        cp.src = src_rid;
        cp.dst = dst_rid;
        cp.src_offset = slice.offset;
        cp.dst_offset = (uint64_t)i; /* carries expected copy_id to mock blit hook */
        cp.size = sz;
        assert(mglRecPushCopyBuffer(st.rec, &cp) == 0);
        if ((i % 19u) == 0u) {
            mglRecorderFlush(st.rec);
        }
    }
    mglRecorderFlush(st.rec);
    mglEncodeThreadDrain(st.et);
    MGLEncodeThreadStats ets = mglEncodeThreadGetStats(st.et);
    stress_def_drain(&st, ets.chunks_encoded);

    assert(atomic_load(&st.null_src_copies) == 0u);
    assert(atomic_load(&st.mismatch_copies) == 0u);
    assert(atomic_load(&st.verified_copies) == kCopies);
    assert(atomic_load(&st.overflow_allocs) > 0u);
    /* Only dst_rid + main_ring_rid may remain live in the ResourceTable. */
    assert(mglResourceTableLiveCount(st.rt) == 2u);
    assert(st.ov_count == 0u);
    assert(st.def_count == 0u);

    mglRecorderDestroy(st.rec);
    mglEncodeThreadDestroy(st.et);
    mglExecutorDestroy(exec);
    mglMemoryPoolDestroy(st.mp);
    mglRetireQueueDestroy(rq);
    mglHazardTrackerDestroy(ht);
    /* Clear release_fn before destroying table so stack dummy_dst and pool-owned ring aren't freed here. */
    mglResourceTableSetOwnership(st.rt, NULL, NULL);
    mglResourceTableDestroy(st.rt);
    mglBlockPoolDestroy(bp);
    free(st.ov_entries);
    free(st.def_entries);
    pthread_mutex_destroy(&st.ov_mu);
    pthread_mutex_destroy(&st.def_mu);

    printf("  [PASS] async_copy_buffer_stress (copies=%llu, overflows=%llu, mismatches=0, live_rids=2)\n",
           (unsigned long long)kCopies,
           (unsigned long long)atomic_load(&st.overflow_allocs));
}

typedef struct IdleFenceTestState {
    uint32_t cb_begins;
    uint32_t cb_commits;
    uint32_t idle_resolved;
    uint64_t last_ticket;
} IdleFenceTestState;

static void *idle_cb_begin(void *user) {
    IdleFenceTestState *st = (IdleFenceTestState *)user;
    st->cb_begins++;
    return (void *)(uintptr_t)(0x1000u + st->cb_begins);
}

static void idle_cb_commit(void *user, void *cb) {
    (void)cb;
    IdleFenceTestState *st = (IdleFenceTestState *)user;
    st->cb_commits++;
}

static bool idle_resolve_ticket(void *user, uint64_t ticket) {
    IdleFenceTestState *st = (IdleFenceTestState *)user;
    st->idle_resolved++;
    st->last_ticket = ticket;
    return true;
}

static void run_idle_fence_ticket_skips_cb_open(void) {
    IdleFenceTestState st = {0};
    MGLExecutorHooks eh = {0};
    MGLExecutor *exec = mglExecutorCreate(NULL, NULL, NULL, NULL, &eh);
    assert(exec != NULL);

    MGLEncodeThreadHooks th = {0};
    th.user = &st;
    th.begin_command_buffer = idle_cb_begin;
    th.commit_command_buffer = idle_cb_commit;
    th.resolve_idle_fence_ticket = idle_resolve_ticket;
    MGLEncodeThread *et = mglEncodeThreadCreate(exec, false, &th);
    assert(et != NULL);

    /* Submit one normal committed work item so cb_open transitions true -> false. */
    MGLPacket nop = {0};
    nop.kind = MGL_PKT_NOP;
    MGLEncodeWorkItem item1 = {0};
    item1.packets = &nop;
    item1.packet_count = 1u;
    item1.commit_after = true;
    (void)mglEncodeThreadSubmit(et, &item1);
    assert(st.cb_begins == 1u);
    assert(st.cb_commits == 1u);
    assert(st.idle_resolved == 0u);

    /* Now idle: a pure fence-ticket SIGNAL chunk must resolve without opening a CB. */
    const uint64_t ticket = (1ull << 63) | 42ull;
    MGLPacket sig = {0};
    sig.kind = MGL_PKT_SIGNAL;
    sig.u.signal.timeline_value = ticket;
    MGLEncodeWorkItem item2 = {0};
    item2.packets = &sig;
    item2.packet_count = 1u;
    item2.commit_after = false;
    (void)mglEncodeThreadSubmit(et, &item2);

    assert(st.cb_begins == 1u);
    assert(st.cb_commits == 1u);
    assert(st.idle_resolved == 1u);
    assert(st.last_ticket == ticket);

    mglEncodeThreadDestroy(et);
    mglExecutorDestroy(exec);
    printf("  [PASS] idle_fence_ticket_skips_cb_open (begins=%u, commits=%u, resolved=%u)\n",
           st.cb_begins, st.cb_commits, st.idle_resolved);
}

static void test_present_forces_separate_cb(bool async_mode) {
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

    MGLEncodeThreadHooks eth = {NULL, begin_cb_hook, commit_cb_hook, NULL};
    MGLEncodeThread *et = mglEncodeThreadCreate(exec, async_mode, &eth);
    assert(et != NULL);

    fe.program.executable_id[0] = 1;
    fe.program.active_stage_mask = (1u << 0) | (1u << 4);
    fe.dirty_block_mask |= (1u << MGL_BLK_PROGRAM);
    MGLStateVector sv = mglFePublishStateVector(&fe, bp, MGL_ALL_BLOCKS_MASK);

    for (int pass = 0; pass < 2; ++pass) {
        const bool commit_after = (pass == 1);
        atomic_store(&g_cb_begins, 0u);
        atomic_store(&g_cb_commits, 0u);

        const uint32_t kFrames = 4u;
        for (uint32_t f = 0; f < kFrames; ++f) {
            OwnedChunk *oc = (OwnedChunk *)calloc(1, sizeof(*oc));
            oc->packet_count = 2u;
            oc->packets = (MGLPacket *)calloc(2u, sizeof(MGLPacket));
            oc->packets[0].kind = MGL_PKT_DRAW;
            oc->packets[0].prim_mode = MGL_PRIM_TRIANGLES;
            oc->packets[0].sv = sv;
            oc->packets[0].u.draw.count = 3;
            oc->packets[0].u.draw.instances = 1;
            oc->packets[1].kind = MGL_PKT_PRESENT;

            MGLEncodeWorkItem item;
            memset(&item, 0, sizeof(item));
            item.packets = oc->packets;
            item.packet_count = oc->packet_count;
            item.lookup_fn = pool_lookup_cb;
            item.block_store = bp;
            item.chunk_handle = oc;
            item.release_fn = release_chunk_cb;
            item.commit_after = commit_after;
            (void)mglEncodeThreadSubmit(et, &item);
        }
        mglEncodeThreadDrain(et);

        assert(atomic_load(&g_cb_begins) == kFrames);
        assert(atomic_load(&g_cb_commits) == kFrames);
    }

    mglEncodeThreadDestroy(et);
    mglFeStateDestroy(&fe, bp);
    mglExecutorDestroy(exec);
    mglMemoryPoolDestroy(mp);
    mglRetireQueueDestroy(rq);
    mglHazardTrackerDestroy(ht);
    mglResourceTableDestroy(rt);
    mglBlockPoolDestroy(bp);

    printf("  [PASS] present_forces_separate_cb (%s)\n", async_mode ? "async" : "sync");
}

int main(void) {
    printf("=== test_encode_thread ===\n");
    run_encode_mode(false);
    run_encode_mode(true);
    run_owned_chunk_stress();
    run_async_copy_buffer_stress();
    run_idle_fence_ticket_skips_cb_open();
    test_present_forces_separate_cb(false);
    test_present_forces_separate_cb(true);
    printf("ALL ENCODE THREAD TESTS PASSED.\n");
    return 0;
}
