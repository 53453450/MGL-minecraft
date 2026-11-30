/* SPDX-License-Identifier: LGPL-3.0-only
 * GPU-free integration test for MGLV2Runtime (unified Phase 1-6 session).
 */
#include "block_pool.h"
#include "fe_state.h"
#include "v2_runtime.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Dry-run timeline stubs so test_v2_runtime links with zero Metal frameworks. */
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

static int mock_backend(void *user,
                        const MGLCompileJobDesc *desc,
                        uint8_t **out_bytes,
                        size_t *out_size,
                        char **out_error_log) {
    (void)user;
    (void)desc;
    (void)out_error_log;
    uint8_t *b = (uint8_t *)malloc(8);
    memcpy(b, "MTLB_V2!", 8);
    *out_bytes = b;
    *out_size = 8;
    return 0;
}

static const void *lookup_cb(const void *store, MGLBlockKind kind, MGLBlockId id) {
    return mglBlockPoolGet((const MGLBlockPool *)store, kind, id);
}

int main(void) {
    printf("=== test_v2_runtime ===\n");

    MGLV2RuntimeConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mtl_device = NULL; /* dry-run */
    cfg.ring_capacity_bytes = 16384;
    cfg.initial_resource_capacity = 32;
    cfg.async_encode_thread = true;
    cfg.compile_workers = 2;
    cfg.compile_backend_fn = mock_backend;

    MGLV2Runtime *rt = mglV2RuntimeCreate(&cfg);
    assert(rt != NULL);
    assert(mglV2RuntimeResources(rt) != NULL);
    assert(mglV2RuntimeHazard(rt) != NULL);
    assert(mglV2RuntimeMemoryPool(rt) != NULL);
    assert(mglV2RuntimeExecutor(rt) != NULL);
    assert(mglV2RuntimeEncodeThread(rt) != NULL);
    assert(mglV2RuntimeCompiler(rt) != NULL);

    /* 1. Async shader compile through runtime's compiler service + KHR thread control. */
    MGLCompileService *cs = mglV2RuntimeCompiler(rt);
    assert(mglCompileServiceGetMaxThreads(cs) == 2);
    mglCompileServiceSetMaxThreads(cs, 1);
    assert(mglCompileServiceGetMaxThreads(cs) == 1);
    mglCompileServiceSetMaxThreads(cs, 0);
    assert(mglCompileServiceGetMaxThreads(cs) == 2);
    mglCompileServiceSetDiskCacheLimit(cs, 1024u * 1024u);

    const char *glsl = "#version 460 core\nvoid main(){}";
    MGLCompileJobDesc job = {glsl, strlen(glsl), 0, 0, 28};
    MGLCompileTicket tk = mglCompileServiceSubmit(cs, &job);
    MGLCompileResult cres;
    assert(mglCompileServiceWait(cs, tk, &cres));
    assert(cres.success && cres.metallib_size == 8);
    mglCompileResultFree(&cres);

    /* 2. Allocate upload slice + resource handle. */
    MGLUploadSlice sl;
    assert(mglMemoryPoolAllocUpload(mglV2RuntimeMemoryPool(rt), 512, 256, 1, &sl));
    assert(sl.cpu_ptr != NULL);
    int fake_buf = 99;
    MGLResourceId bid = mglResourceTableAlloc(mglV2RuntimeResources(rt),
                                              MGL_RES_BUFFER, &fake_buf, 512, true);
    assert(bid != MGL_RESOURCE_ID_INVALID);

    /* 3. Submit a packet chunk through the async encode thread. */
    MGLBlockPool *bp = mglBlockPoolCreate();
    MGLFrontendState fe;
    mglFeStateInit(&fe, true); /* no_error_context */
    fe.program.executable_id[0] = 1;
    fe.program.active_stage_mask = (1u << 0) | (1u << 4);
    fe.dirty_block_mask |= (1u << MGL_BLK_PROGRAM);
    MGLStateVector sv = mglFePublishStateVector(&fe, bp, MGL_ALL_BLOCKS_MASK);

    MGLPacket pkts[4];
    memset(pkts, 0, sizeof(pkts));
    for (int i = 0; i < 4; ++i) {
        pkts[i].kind = MGL_PKT_DRAW;
        pkts[i].prim_mode = MGL_PRIM_TRIANGLES;
        pkts[i].sv = sv;
        pkts[i].u.draw.count = 3;
        pkts[i].u.draw.instances = 1;
    }

    MGLEncodeWorkItem item;
    memset(&item, 0, sizeof(item));
    item.packets = pkts;
    item.packet_count = 4;
    item.lookup_fn = lookup_cb;
    item.block_store = bp;
    item.commit_after = true;
    assert(mglV2RuntimeSubmitChunk(rt, &item) == 1);
    mglV2RuntimeKick(rt);
    mglV2RuntimeDrain(rt);
    mglV2RuntimeReclaim(rt, 1);

    MGLExecutorStats exs = mglExecutorGetStats(mglV2RuntimeExecutor(rt));
    assert(exs.packets_executed == 4 && exs.draws_issued == 4);

    mglFeStateDestroy(&fe, bp);
    uint32_t live = 999;
    mglBlockPoolStats(bp, NULL, NULL, &live);
    assert(live == 0);
    mglBlockPoolDestroy(bp);

    mglV2RuntimeDestroy(rt);
    printf("  [PASS] v2_runtime (compile + upload + resource + async encode + drain + reclaim)\n");
    printf("ALL V2 RUNTIME TESTS PASSED.\n");
    return 0;
}
