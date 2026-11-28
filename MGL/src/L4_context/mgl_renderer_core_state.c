/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_renderer_core_state.c — active-state redirect helpers (ARCH-003).
 *
 * Formerly dual-proxy writers for `_core.activeState` + `ctx->active_state`.
 * Phase 2: only `mglContextSetActiveState` mutates the pointer.
 */

#include "mgl_renderer_core_state.h"
#include "mgl_encode_context.h"
#include "mgl_state_replay.h"
#include "mgl_render_api_binding.h"

#include <assert.h>
#include <string.h>

void mglCoreActivateReplayState(MGLRendererCoreState *core, GLMContext ctx,
                                GLMState *workspace)
{
    (void)core;
    if (!ctx) {
        return;
    }
    /* T11-1: prefer a caller-owned workspace (the MGLStateReplaySession
     * workspace) so flush pays one full GLMState copy, not two.  The
     * ctx->replay_state fallback keeps the helpers usable without a session. */
    if (!workspace) {
        workspace = &ctx->replay_state;
        memcpy(workspace, &ctx->state, sizeof(*workspace));
    }
    mglContextSetActiveState(ctx, workspace);
}

void mglCoreRestoreLiveActiveState(MGLRendererCoreState *core, GLMContext ctx)
{
    (void)core;
    if (!ctx) {
        return;
    }
    mglContextSetActiveState(ctx, &ctx->state);
}

/* === MGLStateReplaySession ==============================================
 * The deferred-draw flush needs a scratch GLMState that mirrors the live
 * state, becomes ctx->active_state while batches replay, and is torn back
 * down afterwards.  This session is the single owner of that workspace, the
 * live-state recovery relationship, the replay error slot, hash-table sync
 * and the activate/teardown steps; batch code keeps draw scheduling only. */

/* The replay workspace starts as a memcpy of the live state, so it already
 * owns a shallow copy of every object hash table.  Those tables must never be
 * refreshed from the live struct afterwards: a replay-time insert can rehash
 * the workspace table, which frees the storage the live struct still points
 * at, and copying the live struct back would both resurrect that dangling
 * pointer and drop the names inserted during replay.  Teardown therefore
 * syncs one way, workspace -> live. */

static void mglStateReplaySyncHashTablesFromReplay(GLMState *live,
                                                   const GLMState *replay)
{
    if (!live || !replay) {
        return;
    }
    live->vao_table = replay->vao_table;
    live->buffer_table = replay->buffer_table;
    live->texture_table = replay->texture_table;
    live->shader_table = replay->shader_table;
    live->program_table = replay->program_table;
    live->program_pipeline_table = replay->program_pipeline_table;
    live->transform_feedback_table = replay->transform_feedback_table;
    live->renderbuffer_table = replay->renderbuffer_table;
    live->framebuffer_table = replay->framebuffer_table;
    live->sampler_table = replay->sampler_table;
    live->sync_table = replay->sync_table;
    /* OR dirty latches from the workspace onto live.  Never assign over live
     * bits — that cleared flush-surviving invalidations (test_dirty_hash).
     * Cached digests stay on live; dirty forces recompute. */
    live->texture_dirty =
        (uint8_t)(live->texture_dirty | replay->texture_dirty);
    live->vertex_layout_dirty =
        (uint8_t)(live->vertex_layout_dirty | replay->vertex_layout_dirty);
    live->render_state_dirty =
        (uint8_t)(live->render_state_dirty | replay->render_state_dirty);
    live->uniform_buffer_dirty =
        (uint8_t)(live->uniform_buffer_dirty | replay->uniform_buffer_dirty);
}

int mglStateReplayBegin(MGLStateReplaySession *session, GLMContext ctx)
{
    if (!session || !ctx || !ctx->active_state) {
        return 0;
    }
    session->ctx = ctx;
    /* The pre-flush active state stays untouched on the live side; the
     * workspace is the scratch copy replay mutates. */
    memcpy(&session->workspace, ctx->active_state, sizeof(session->workspace));
    session->saved_error = session->workspace.error;
    session->replay_error = GL_NO_ERROR;
    session->restore_saved = 0;
    mglContextSetActiveState(ctx, &session->workspace);
    mglContextAssertActiveState(ctx);
    return 1;
}

GLMState *mglStateReplayWorkspace(MGLStateReplaySession *session)
{
    return session ? &session->workspace : NULL;
}

void mglStateReplayEnsureActive(MGLStateReplaySession *session)
{
    if (!session || !session->ctx) {
        return;
    }
    if (session->ctx->active_state != &session->workspace) {
        mglContextSetActiveState(session->ctx, &session->workspace);
    }
}

void mglStateReplayClearDirty(MGLStateReplaySession *session)
{
    if (session) {
        mglClearAllRendererDirtyBits(&session->workspace);
    }
}

void mglStateReplayMarkDirty(MGLStateReplaySession *session, GLuint dirty_bits)
{
    if (session) {
        mglMarkRendererDirtyBits(&session->workspace, dirty_bits);
    }
}

size_t mglStateReplayApplySnapshot(MGLStateReplaySession *session,
                                   const GLMState *snapshot,
                                   int skip_volatile_tail)
{
    if (!session || !session->ctx || !snapshot) {
        return 0;
    }
    GLMState *dst = &session->workspace;
    assert(session->ctx->active_state == dst);
    size_t copied =
        skip_volatile_tail
            ? mglCopyHotStateFieldsIfChangedSkipVolatileTail(dst, snapshot)
            : mglCopyHotStateFieldsIfChanged(dst, snapshot);
    mglRestoreProgramPipelinePair(session->ctx, dst->program_name,
                                  dst->var.program_pipeline_binding);
    return copied;
}

void mglStateReplayPrepareTeardown(MGLStateReplaySession *session)
{
    if (!session || !session->ctx) {
        return;
    }
    GLMContext ctx = session->ctx;
    GLMState *active = ctx->active_state;
    /* Matches the old teardown probe: any non-live active state counts as the
     * replay workspace for hash-table sync purposes. */
    session->restore_saved = (!active || active == &ctx->state) ? 1u : 0u;
    if (active && active != &ctx->state) {
        mglStateReplaySyncHashTablesFromReplay(&ctx->state, active);
    }
    mglContextSetActiveState(ctx, &ctx->state);
}

void mglStateReplayFinishTeardown(MGLStateReplaySession *session)
{
    if (!session || !session->ctx) {
        return;
    }
    GLMContext ctx = session->ctx;
    if (session->restore_saved) {
        memcpy(&ctx->state, &session->workspace, sizeof(GLMState));
    }
    mglClearStateDirtyBitsPreservingHashInvalidation(&ctx->state);
    mglRestoreProgramPipelinePair(ctx, ctx->state.program_name,
                                  ctx->state.var.program_pipeline_binding);
    if (session->saved_error == GL_NO_ERROR &&
        session->replay_error != GL_NO_ERROR) {
        ctx->state.error = session->replay_error;
    }
    session->restore_saved = 0;
}

GLenum mglStateReplayReplayError(const MGLStateReplaySession *session)
{
    return session ? session->replay_error : GL_NO_ERROR;
}

void mglStateReplayNoteError(MGLStateReplaySession *session, GLenum error)
{
    /* Mirrors the check path's capture: only a nonzero error is recorded,
     * and a later nonzero error replaces it. */
    if (session && error != GL_NO_ERROR) {
        session->replay_error = error;
    }
}

void mglCoreAssertDualProxy(const MGLRendererCoreState *core, GLMContext ctx)
{
    (void)core;
    mglContextAssertActiveState(ctx);
}

void mglCoreSyncTempTablesAndRestoreLive(GLMContext ctx, const GLMState *tmp)
{
    if (!ctx) {
        return;
    }
    if (tmp && tmp != &ctx->state) {
        mglStateReplaySyncHashTablesFromReplay(&ctx->state, tmp);
    } else if (ctx->active_state && ctx->active_state != &ctx->state) {
        mglStateReplaySyncHashTablesFromReplay(&ctx->state, ctx->active_state);
    }
    mglContextSetActiveState(ctx, &ctx->state);
}

void mglEncodeContextRequireReplayState(const MGLEncodeContext *enc,
                                        GLMContext ctx)
{
    assert(enc && "T0-1: encode context required");
    assert(enc->state && "T0-1: encode context missing explicit GLMState *");
    assert(ctx && enc->state == (void *)ctx->active_state &&
           "T0-1: encode state must be the active replay workspace");
}
