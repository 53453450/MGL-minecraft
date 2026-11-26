/* SPDX-License-Identifier: LGPL-3.0-only */

#include "mgl_renderer_core_state.h"
#include "mgl_encode_context.h"
#include "mgl_state_replay.h"
#include "hash_table.h"

#include <stdio.h>
#include <string.h>

/* mgl_renderer_core_state.c also implements MGLStateReplaySession, whose
 * snapshot/teardown paths call the renderer program/pipeline restore.  This
 * test only exercises the active-state helpers, so provide a link stub for
 * that renderer entry (it is never called here). */
void mglRestoreProgramPipelinePair(GLMContext ctx, GLuint programName,
                                   GLuint pipelineName)
{
    (void)ctx;
    (void)programName;
    (void)pipelineName;
}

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
    GLMState workspace;
    memset(&ctx, 0, sizeof(ctx));
    memset(&workspace, 0, sizeof(workspace));
    ctx.active_state = &ctx.state;

    mglCoreActivateReplayState(NULL, NULL, NULL);
    mglCoreRestoreLiveActiveState(NULL, NULL);
    CHECK(ctx.active_state == &ctx.state, "NULL calls preserve live state");

    workspace.dirty_bits = 0x12345678u;
    mglCoreActivateReplayState(NULL, &ctx, &workspace);
    CHECK(ctx.active_state == &workspace, "caller workspace becomes active");
    CHECK(mglCtxActiveIsReplayWorkspace(&ctx), "workspace is marked replay");
    CHECK(workspace.dirty_bits == 0x12345678u,
          "caller workspace is not overwritten by a second copy");
    {
        MGLEncodeContext enc;
        memset(&enc, 0, sizeof(enc));
        enc.state = ctx.active_state;
        mglEncodeContextRequireReplayState(&enc, &ctx);
    }

    mglCoreRestoreLiveActiveState(NULL, &ctx);
    CHECK(ctx.active_state == &ctx.state, "teardown restores live state");
    CHECK(!mglCtxActiveIsReplayWorkspace(&ctx), "live state is not replay");
    mglCoreAssertDualProxy(NULL, &ctx);

    ctx.state.dirty_bits = 0xabcdef01u;
    mglCoreActivateReplayState(NULL, &ctx, NULL);
    CHECK(ctx.active_state == &ctx.replay_state,
          "fallback selects the context replay state");
    CHECK(ctx.replay_state.dirty_bits == ctx.state.dirty_bits,
          "fallback snapshots the live state exactly once");
    mglCoreRestoreLiveActiveState(NULL, &ctx);
    CHECK(ctx.active_state == &ctx.state, "fallback teardown restores live state");

    /* MGLStateReplaySession owns the same workspace lifecycle the flush pass
     * used to drive inline: begin switches active_state to the workspace,
     * apply refreshes hot fields, and the two teardown phases restore live. */
    {
        MGLStateReplaySession session;
        GLMState snap;
        memset(&session, 0, sizeof(session));
        memset(&snap, 0, sizeof(snap));
        ctx.active_state = &ctx.state;

        CHECK(mglStateReplayBegin(&session, &ctx), "session begin succeeds");
        CHECK(ctx.active_state == &session.workspace,
              "session begin activates the workspace");
        CHECK(mglStateReplayReplayError(&session) == GL_NO_ERROR,
              "session replay error starts clean");
        CHECK(mglStateReplayWorkspace(&session) == ctx.active_state,
              "session workspace accessor is the active state");

        /* The workspace tables come from the Begin copy and must not be
         * re-based on the live struct: a replay-time insert can rehash (and
         * free) them, and re-basing would drop those names. */
        const size_t table_size_at_begin = session.workspace.vao_table.size;
        const size_t table_count_at_begin = session.workspace.vao_table.count;
        ctx.state.vao_table.size = 0x111;
        ctx.state.vao_table.count = 0x222;

        mglStateReplayMarkDirty(&session, DIRTY_BUFFER);
        CHECK((session.workspace.dirty_bits & DIRTY_BUFFER) != 0u,
              "session mark dirty sets workspace bits");
        mglStateReplayClearDirty(&session);
        CHECK(session.workspace.dirty_bits == 0u,
              "session clear dirty drops workspace bits");

        snap.dirty_bits = DIRTY_VAO;
        snap.viewport[0] = 17;
        CHECK(mglStateReplayApplySnapshot(&session, &snap, 0) > 0,
              "session apply snapshot copies hot fields");
        CHECK(session.workspace.viewport[0] == 17,
              "session apply snapshot lands in the workspace");
        CHECK(session.workspace.vao_table.size == table_size_at_begin &&
              session.workspace.vao_table.count == table_count_at_begin,
              "session apply snapshot leaves the workspace tables alone");

        /* EnsureActive re-points active_state at the workspace if it moved. */
        ctx.active_state = &ctx.state;
        mglStateReplayEnsureActive(&session);
        CHECK(ctx.active_state == &session.workspace,
              "session ensure active restores the workspace");

        /* The flush check path reports a nonzero error through the session;
         * FinishTeardown propagates it. */
        mglStateReplayNoteError(&session, GL_NO_ERROR);
        CHECK(mglStateReplayReplayError(&session) == GL_NO_ERROR,
              "session note error ignores a clean error");
        mglStateReplayNoteError(&session, GL_INVALID_OPERATION);
        CHECK(mglStateReplayReplayError(&session) == GL_INVALID_OPERATION,
              "session note error records a nonzero error");

        mglStateReplayPrepareTeardown(&session);
        CHECK(ctx.active_state == &ctx.state,
              "session prepare teardown restores live active_state");
        mglStateReplayFinishTeardown(&session);
        CHECK(ctx.active_state == &ctx.state,
              "session finish teardown keeps live active_state");
        CHECK(ctx.state.error == GL_INVALID_OPERATION,
              "session finish teardown propagates replay error to live state");
    }

    if (failures) {
        return 1;
    }
    printf("test_active_state_restore: ok\n");
    return 0;
}
