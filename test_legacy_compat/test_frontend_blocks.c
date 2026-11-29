/* SPDX-License-Identifier: LGPL-3.0-only */
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "block_pool.h"
#include "fe_resources.h"
#include "fe_state.h"
#include "fe_validate.h"
#include "uniform_arena.h"

typedef struct ErrLog {
    uint32_t last_err;
    uint32_t count;
} ErrLog;

static void record_err(void *user, uint32_t err, const char *func)
{
    (void)func;
    ErrLog *log = (ErrLog *)user;
    log->last_err = err;
    log->count++;
}

int main(void)
{
    MGLBlockPool *pool = mglBlockPoolCreate();
    assert(pool != NULL);

    MGLFrontendState fe;
    mglFeStateInit(&fe, false);
    assert(fe.dirty_block_mask == MGL_ALL_BLOCKS_MASK);

    /* 1. Initial publish interns all 10 blocks */
    MGLStateVector sv1 = mglFePublishStateVector(&fe, pool, MGL_ALL_BLOCKS_MASK);
    assert(fe.dirty_block_mask == 0u);
    for (int k = 0; k < MGL_BLK_COUNT; k++) {
        assert(sv1.blk[k] != MGL_BLOCK_ID_INVALID);
    }

    /* 2. Mutating raster and retaining a second active StateVector keeps both
     * blocks live; publishing across 100 draws achieves > 90% hit rate. */
    MGLBlockId orig_raster = sv1.blk[MGL_BLK_RASTER];
    fe.raster.cull_mode = 1u;
    mglFeStateMarkDirty(&fe, MGL_BLK_RASTER);
    MGLStateVector sv2 = mglFePublishStateVector(&fe, pool, MGL_ALL_BLOCKS_MASK);
    assert(sv2.blk[MGL_BLK_RASTER] != orig_raster);
    assert(sv2.blk[MGL_BLK_BLEND] == sv1.blk[MGL_BLK_BLEND]);

    /* Retain sv2's raster block (simulating an in-flight packet) and flip. */
    MGLBlockId keep_cull1 = sv2.blk[MGL_BLK_RASTER];
    mglBlockPoolRetain(pool, MGL_BLK_RASTER, keep_cull1);
    fe.raster.cull_mode = 2u;
    mglFeStateMarkDirty(&fe, MGL_BLK_RASTER);
    MGLStateVector sv3 = mglFePublishStateVector(&fe, pool, 1u << MGL_BLK_RASTER);
    MGLBlockId keep_cull2 = sv3.blk[MGL_BLK_RASTER];
    mglBlockPoolRetain(pool, MGL_BLK_RASTER, keep_cull2);

    for (int i = 0; i < 150; i++) {
        fe.raster.cull_mode = (i & 1) ? 1u : 2u;
        mglFeStateMarkDirty(&fe, MGL_BLK_RASTER);
        (void)mglFePublishStateVector(&fe, pool, 1u << MGL_BLK_RASTER);
    }
    mglBlockPoolRelease(pool, MGL_BLK_RASTER, keep_cull1);
    mglBlockPoolRelease(pool, MGL_BLK_RASTER, keep_cull2);
    double hit_rate = mglBlockPoolHitRate(pool);
    assert(hit_rate > 0.90);

    /* 3. Uniform arena bump allocation + alignment */
    uint8_t arena_mem[128];
    MGLUniformArena arena;
    mglUniformArenaInit(&arena, mglResourceIdMake(1u, 1u), arena_mem, sizeof(arena_mem), 16u);
    float u1[3] = {1.0f, 2.0f, 3.0f};
    float u2[4] = {4.0f, 5.0f, 6.0f, 7.0f};
    MGLUniformSlice s1, s2;
    assert(mglUniformArenaPush(&arena, u1, sizeof(u1), &s1) == 0);
    assert(s1.offset == 0u && s1.size == 12u);
    assert(mglUniformArenaPush(&arena, u2, sizeof(u2), &s2) == 0);
    assert(s2.offset == 16u && s2.size == 16u);

    /* 4. Validation + no_error_context fast path */
    ErrLog err = {0, 0};
    assert(mglFeValidateDrawArraysParams(&fe, -1, 10, 1, record_err, &err) == 0);
    assert(err.last_err == 0x0501u && err.count == 1u);
    assert(mglFeValidateDrawMode(&fe, 0xFFFFu, record_err, &err) == 0);
    assert(err.last_err == 0x0500u && err.count == 2u);
    assert(mglFeValidateDrawMode(&fe, 0x0004u, record_err, &err) == 1);
    assert(mglFeValidateClearMask(&fe, 0x0001u, record_err, &err) == 0);
    assert(err.last_err == 0x0501u && err.count == 3u);
    assert(mglFeValidateClearMask(&fe, 0x4100u, record_err, &err) == 1);
    assert(mglFeValidateDispatchSize(&fe, 65536u, 1u, 1u, 65535u, 65535u, 65535u, record_err, &err) == 0);
    assert(err.count == 4u);
    assert(mglFeValidatePositiveFloat(&fe, 0.0f, record_err, &err) == 0);
    assert(err.count == 5u);
    assert(mglFeValidateBlendIndex(&fe, 8u, 8u, record_err, &err) == 0);
    assert(err.count == 6u);

    fe.no_error_context = true;
    assert(mglFeValidateDrawArraysParams(&fe, -1, 10, 1, record_err, &err) == 1);
    assert(mglFeValidateDrawMode(&fe, 0xFFFFu, record_err, &err) == 1);
    assert(mglFeValidateClearMask(&fe, 0x0001u, record_err, &err) == 1);
    assert(mglFeValidateDispatchSize(&fe, 65536u, 1u, 1u, 65535u, 65535u, 65535u, record_err, &err) == 1);
    assert(mglFeValidatePositiveFloat(&fe, -1.0f, record_err, &err) == 1);
    assert(mglFeValidateBlendIndex(&fe, 8u, 8u, record_err, &err) == 1);
    assert(err.count == 6u);

    mglFeStateDestroy(&fe, pool);
    uint64_t hits = 0, misses = 0;
    uint32_t live = 0;
    mglBlockPoolStats(pool, &hits, &misses, &live);
    assert(live == 0u);
    mglBlockPoolDestroy(pool);

    /* 5. Reflection-trimmed MGL_BLK_RESOURCES builder */
    MGLBlockPool *rpool = mglBlockPoolCreate();
    MGLFrontendState rfe;
    mglFeStateInit(&rfe, true);
    MGLFeTextureRef tex_refs[2] = {
        {mglResourceIdMake(10u, 1u), mglResourceIdMake(20u, 1u), 0u, 0u, 0u},
        {mglResourceIdMake(11u, 1u), mglResourceIdMake(21u, 1u), 3u, 1u, 0u},
    };
    MGLFeBufferRef buf_refs[1] = {
        {mglResourceIdMake(30u, 2u), 2u, 1u, 0u, 64u, 256u},
    };
    mglFeBuildResourcesBlock(&rfe, tex_refs, 2u, buf_refs, 1u);
    MGLStateVector rsv = mglFePublishStateVector(&rfe, rpool, 1u << MGL_BLK_RESOURCES);
    const MGLBlockResources *rb = (const MGLBlockResources *)mglBlockPoolGet(
        rpool, MGL_BLK_RESOURCES, rsv.blk[MGL_BLK_RESOURCES]);
    assert(rb != NULL);
    assert(rb->texture_slot_count == 2u && rb->buffer_slot_count == 1u);
    assert(rb->texture_slots[1].metal_slot == 3u);
    assert(rb->buffer_slots[0].offset == 64u && rb->buffer_slots[0].size == 256u);
    mglFeStateDestroy(&rfe, rpool);
    mglBlockPoolDestroy(rpool);

    printf("test-frontend-blocks: PASS (hit_rate=%.3f, hits=%llu, misses=%llu)\n",
           hit_rate, (unsigned long long)hits, (unsigned long long)misses);
    return 0;
}
