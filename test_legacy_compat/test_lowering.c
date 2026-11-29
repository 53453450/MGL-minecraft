/* SPDX-License-Identifier: LGPL-3.0-only */
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "block_pool.h"
#include "fe_resources.h"
#include "fe_state.h"
#include "recorder.h"
#include "lower_packet.h"

typedef struct DrainStats {
    uint32_t chunks;
    uint32_t total_ops;
    uint32_t multi_draw_ops;
    uint32_t mesh_gs_ops;
    uint32_t copy_ops;
    uint32_t signal_ops;
    uint32_t last_multi_count;
} DrainStats;

static const void *pool_lookup(const void *store, MGLBlockKind kind, MGLBlockId id)
{
    return mglBlockPoolGet((const MGLBlockPool *)store, kind, id);
}

static void drain_and_lower(void *user,
                            const MGLPacketChunk *chunk,
                            const MGLBlockPool *pool)
{
    DrainStats *st = (DrainStats *)user;
    st->chunks++;
    for (uint32_t i = 0u; i < chunk->packet_count; i++) {
        MGLLoweredOpList ops;
        int rc = mglLowerPacket(&chunk->packets[i],
                                chunk->payload, chunk->payload_used,
                                pool_lookup, pool, &ops);
        assert(rc == 0);
        for (uint32_t j = 0u; j < ops.count; j++) {
            const MGLLoweredOp *op = &ops.ops[j];
            st->total_ops++;
            if (op->kind == MGL_OP_RENDER_MULTI_DRAW_INDEXED) {
                st->multi_draw_ops++;
                st->last_multi_count = op->arg0;
                assert(op->pso_key.hash != 0u);
                assert(op->usage_count >= 2u); /* EBO + VBO + RT */
            } else if (op->kind == MGL_OP_RENDER_MESH_GS) {
                st->mesh_gs_ops++;
                assert(op->pso_key.is_mesh_gs == 1u);
            } else if (op->kind == MGL_OP_BLIT_COPY_BUFFER) {
                st->copy_ops++;
                assert(op->usage_count == 2u);
            } else if (op->kind == MGL_OP_SIGNAL_TIMELINE) {
                st->signal_ops++;
                assert(op->timeline_value == 42u);
            }
        }
    }
}

int main(void)
{
    MGLBlockPool *pool = mglBlockPoolCreate();
    MGLFrontendState fe;
    mglFeStateInit(&fe, true);

    /* Configure VBO + EBO + FBO color attachment */
    fe.vertex_input.element_buffer_id = mglResourceIdMake(1u, 1u);
    fe.vertex_input.used_binding_mask = 1u;
    fe.vertex_input.bindings[0].buffer_id = mglResourceIdMake(2u, 1u);
    mglFeStateMarkDirty(&fe, MGL_BLK_VERTEX_INPUT);

    fe.framebuffer.is_default_fbo = 0u;
    fe.framebuffer.color_attachment_mask = 1u;
    fe.framebuffer.color[0].texture_id = mglResourceIdMake(3u, 1u);
    mglFeStateMarkDirty(&fe, MGL_BLK_FRAMEBUFFER);

    DrainStats stats = {0};
    MGLRecorder *rec = mglRecorderCreate(pool, drain_and_lower, &stats, false);

    /* 1. First-class Sodium MultiDrawIndexed (1 packet for 32 sections) */
    MGLPayloadMultiDrawIndexed items[32];
    for (uint32_t i = 0u; i < 32u; i++) {
        items[i].count = 36u;
        items[i].index_offset = i * 72u;
        items[i].base_vertex = (int32_t)(i * 24u);
    }
    assert(mglRecPushMultiDrawIndexed(rec, &fe, MGL_PRIM_TRIANGLES,
                                      MGL_PKT_FLAG_INDEX_U16, items, 32u, 0u) == 0);

    /* 2. Geometry Shader program -> single-path MGL_OP_RENDER_MESH_GS */
    fe.program.active_stage_mask = (1u << 0) | (1u << 3) | (1u << 4);
    mglFeStateMarkDirty(&fe, MGL_BLK_PROGRAM);
    assert(mglRecPushDraw(rec, &fe, MGL_PRIM_POINTS, 0u, 16u, 1u, 0u) == 0);

    /* 3. CopyBuffer + Signal */
    MGLPayloadCopyBuf64 cp = {
        mglResourceIdMake(10u, 1u), mglResourceIdMake(11u, 1u), 0u, 256u, 1024u
    };
    assert(mglRecPushCopyBuffer(rec, &cp) == 0);
    assert(mglRecPushSignal(rec, 42u) == 0);

    mglRecorderFlush(rec);
    assert(stats.chunks == 1u);
    assert(stats.total_ops == 4u);
    assert(stats.multi_draw_ops == 1u && stats.last_multi_count == 32u);
    assert(stats.mesh_gs_ops == 1u);
    assert(stats.copy_ops == 1u);
    assert(stats.signal_ops == 1u);

    mglRecorderDestroy(rec);
    mglFeStateDestroy(&fe, pool);
    uint64_t hits = 0, misses = 0;
    uint32_t live = 0;
    mglBlockPoolStats(pool, &hits, &misses, &live);
    assert(live == 0u);
    mglBlockPoolDestroy(pool);

    printf("test-lowering: PASS (chunks=%u, ops=%u, multi_draw=%u, mesh_gs=%u, live=0)\n",
           stats.chunks, stats.total_ops, stats.multi_draw_ops, stats.mesh_gs_ops);
    return 0;
}
