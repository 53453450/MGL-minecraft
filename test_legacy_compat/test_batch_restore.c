/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * Contract tests for the workspace-free flush pass and minimal per-batch
 * host-fallback restore helpers (mgl_batch_restore.c / mgl_batch_public.h).
 * No Metal.
 */

#include "mgl_batch_restore.h"
#include "mgl_dirty_bits.h"

#include <stdio.h>
#include <string.h>

static int g_fails;

static void expect(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        g_fails++;
    }
}

static void test_flush_pass_workspace_free_contract(void)
{
    /* P5 contract: MGLBatchFlushPass no longer embeds a 92KB GLMState
     * replay workspace — it holds only lightweight per-flush metadata and a
     * lazy heap pointer for rare per-batch host fallbacks. */
    expect(sizeof(MGLBatchFlushPass) < 128u,
           "MGLBatchFlushPass must stay lightweight (no embedded GLMState)");
    expect(sizeof(MGLBatchFlushPass) < sizeof(GLMState) / 100u,
           "MGLBatchFlushPass is orders of magnitude smaller than GLMState");
}

static void test_full_dirty_bits(void)
{
    const uint32_t bits = mgl_batch_restore_full_dirty_bits();
    expect((bits & DIRTY_PROGRAM) != 0u, "full dirty includes DIRTY_PROGRAM");
    expect((bits & DIRTY_VAO) != 0u, "full dirty includes DIRTY_VAO");
    expect((bits & DIRTY_RENDER_STATE) != 0u,
           "full dirty includes DIRTY_RENDER_STATE");
    expect((bits & DIRTY_TEX_BINDING) != 0u,
           "full dirty includes DIRTY_TEX_BINDING");
    expect((bits & DIRTY_TEX) != 0u, "full dirty includes DIRTY_TEX");
    expect((bits & DIRTY_TEX_PARAM) != 0u,
           "full dirty includes DIRTY_TEX_PARAM");
    expect((bits & DIRTY_SAMPLER) != 0u, "full dirty includes DIRTY_SAMPLER");
    expect((bits & DIRTY_ALPHA_STATE) != 0u,
           "full dirty includes DIRTY_ALPHA_STATE");
    expect((bits & DIRTY_BUFFER) != 0u, "full dirty includes DIRTY_BUFFER");
    expect((bits & DIRTY_BUFFER_BASE_STATE) != 0u,
           "full dirty includes DIRTY_BUFFER_BASE_STATE");
    expect((bits & DIRTY_IMAGE_UNIT_STATE) != 0u,
           "full dirty includes DIRTY_IMAGE_UNIT_STATE");
}

static int g_key_steps;
static uint32_t g_seen_program;
static uint32_t g_seen_pipeline;
static uint32_t g_seen_vao;
static uint32_t g_seen_fbo;
static int g_seen_scissor_en;

static void key_prog(void *ctx, uint32_t program, uint32_t pipeline)
{
    (void)ctx;
    g_seen_program = program;
    g_seen_pipeline = pipeline;
    g_key_steps += 1;
}
static void key_vao(void *ctx, uint32_t name)
{
    (void)ctx;
    g_seen_vao = name;
    g_key_steps += 2;
}
static void key_fbo(void *ctx, uint32_t name)
{
    (void)ctx;
    g_seen_fbo = name;
    g_key_steps += 4;
}
static void key_sync(void *ctx)
{
    (void)ctx;
    g_key_steps += 8;
}
static void key_vpsc(void *ctx, const int32_t viewport[4], int scissor_enabled,
                     const int32_t scissor[4])
{
    (void)ctx;
    (void)viewport;
    (void)scissor;
    g_seen_scissor_en = scissor_enabled;
    g_key_steps += scissor_enabled ? 16 : 32;
}

static void test_restore_from_key(void)
{
    mgl_batch_restore_apply_from_key(NULL);

    g_key_steps = 0;
    MGLBatchRestoreFromKeyOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.program_name = 11;
    ops.program_pipeline_name = 22;
    ops.vao_name = 33;
    ops.fbo_name = 44;
    ops.scissor_enabled = 1;
    ops.viewport[0] = 1; ops.viewport[1] = 2; ops.viewport[2] = 3; ops.viewport[3] = 4;
    ops.scissor[0] = 5; ops.scissor[1] = 6; ops.scissor[2] = 7; ops.scissor[3] = 8;
    ops.restore_program = key_prog;
    ops.set_vao = key_vao;
    ops.set_fbo = key_fbo;
    ops.sync_fbo_names = key_sync;
    ops.apply_viewport_scissor = key_vpsc;
    mgl_batch_restore_apply_from_key(&ops);
    expect(g_key_steps == (1 + 2 + 4 + 8 + 16), "restore from key scissor on");
    expect(g_seen_program == 11 && g_seen_pipeline == 22 &&
           g_seen_vao == 33 && g_seen_fbo == 44 && g_seen_scissor_en == 1,
           "restore from key forwards identifiers");

    g_key_steps = 0;
    ops.scissor_enabled = 0;
    mgl_batch_restore_apply_from_key(&ops);
    expect(g_key_steps == (1 + 2 + 4 + 8 + 32) && g_seen_scissor_en == 0,
           "restore from key scissor off");
}

int main(void)
{
    test_flush_pass_workspace_free_contract();
    test_full_dirty_bits();
    test_restore_from_key();
    if (g_fails) {
        fprintf(stderr, "test_batch_restore: %d fail(s)\n", g_fails);
        return 1;
    }
    printf("test_batch_restore: ok\n");
    return 0;
}
