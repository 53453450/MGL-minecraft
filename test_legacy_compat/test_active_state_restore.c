/* SPDX-License-Identifier: LGPL-3.0-only */

#include "mgl_renderer_core_state.h"
#include "mgl_encode_context.h"
#include "hash_table.h"

#include <stdio.h>
#include <string.h>

static int failures;

#define CHECK(condition, message)                  \
    do {                                           \
        if (!(condition)) {                        \
            fprintf(stderr, "FAIL: %s\n", message); \
            failures++;                            \
        }                                          \
    } while (0)

int main(void)
{
    GLMContextRec ctx;
    GLMState scratch;
    memset(&ctx, 0, sizeof(ctx));
    memset(&scratch, 0, sizeof(scratch));
    ctx.active_state = &ctx.state;

    mglCoreActivateReplayState(NULL, NULL, NULL);
    mglCoreActivateReplayState(NULL, &ctx, NULL);
    mglCoreRestoreLiveActiveState(NULL, NULL);
    mglCoreSyncTempTablesAndRestoreLive(NULL, NULL);
    CHECK(ctx.active_state == &ctx.state,
          "NULL calls preserve live active_state");

    scratch.dirty_bits = 0x12345678u;
    mglCoreActivateReplayState(NULL, &ctx, &scratch);
    CHECK(ctx.active_state == &scratch, "caller scratch state becomes active");
    CHECK(mglCtxActiveIsReplayWorkspace(&ctx),
          "scratch state is marked non-live");
    CHECK(scratch.dirty_bits == 0x12345678u,
          "caller scratch state is not overwritten on activate");
    {
        MGLEncodeContext enc;
        memset(&enc, 0, sizeof(enc));
        enc.state = ctx.active_state;
        mglEncodeContextRequireReplayState(&enc, &ctx);
    }

    mglCoreRestoreLiveActiveState(NULL, &ctx);
    CHECK(ctx.active_state == &ctx.state, "restore returns to live state");
    CHECK(!mglCtxActiveIsReplayWorkspace(&ctx), "live state is not replay");
    mglCoreAssertDualProxy(NULL, &ctx);

    /* Per-batch host fallback sync: hash tables grown while active on a
     * temporary GLMState must be copied back to live, and dirty-hash latches
     * must OR-merge so live invalidations are never cleared. */
    {
        GLMState tmp;
        memcpy(&tmp, &ctx.state, sizeof(tmp));
        ctx.state.texture_dirty = 1u;
        ctx.state.vertex_layout_dirty = 0u;
        ctx.state.render_state_dirty = 1u;
        ctx.state.uniform_buffer_dirty = 0u;

        tmp.vao_table.size = 0x40;
        tmp.vao_table.count = 0x12;
        tmp.buffer_table.count = 0x34;
        tmp.texture_dirty = 0u;        /* live=1 must survive */
        tmp.vertex_layout_dirty = 1u;  /* tmp=1 must propagate */
        tmp.render_state_dirty = 0u;   /* live=1 must survive */
        tmp.uniform_buffer_dirty = 1u; /* tmp=1 must propagate */

        mglCoreActivateReplayState(NULL, &ctx, &tmp);
        CHECK(ctx.active_state == &tmp, "temp host state activates");

        mglCoreSyncTempTablesAndRestoreLive(&ctx, &tmp);
        CHECK(ctx.active_state == &ctx.state,
              "sync restores live active_state");
        CHECK(ctx.state.vao_table.size == 0x40 &&
              ctx.state.vao_table.count == 0x12 &&
              ctx.state.buffer_table.count == 0x34,
              "sync propagates hash table growth to live");
        CHECK(ctx.state.texture_dirty == 1u &&
              ctx.state.vertex_layout_dirty == 1u &&
              ctx.state.render_state_dirty == 1u &&
              ctx.state.uniform_buffer_dirty == 1u,
              "sync OR-merges dirty-hash latches without clearing live bits");

        /* Exception-unwind path (tmp == NULL falls back to active_state). */
        tmp.sampler_table.count = 0x56;
        mglCoreActivateReplayState(NULL, &ctx, &tmp);
        mglCoreSyncTempTablesAndRestoreLive(&ctx, NULL);
        CHECK(ctx.active_state == &ctx.state,
              "NULL-tmp unwind sync restores live active_state");
        CHECK(ctx.state.sampler_table.count == 0x56,
              "NULL-tmp unwind sync still syncs active_state tables");
    }

    if (failures) {
        return 1;
    }
    printf("test_active_state_restore: ok\n");
    return 0;
}
