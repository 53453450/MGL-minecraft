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
 * saved/live relationship, replay error slots, hash-table sync and the
 * activate/teardown steps; batch code keeps draw scheduling only. */

/* The replay workspace shares the live state's object hash tables.  Object
 * tables are copied into the workspace for snapshot restores; at teardown the
 * workspace tables (which may have grown through shared storage) are synced
 * back onto the live state. */
static void mglStateReplayCopyObjectHashTables(GLMState *dst,
                                               const GLMState *src)
{
    if (!dst || !src) {
        return;
    }
    dst->vao_table = src->vao_table;
    dst->buffer_table = src->buffer_table;
    dst->texture_table = src->texture_table;
    dst->shader_table = src->shader_table;
    dst->program_table = src->program_table;
    dst->program_pipeline_table = src->program_pipeline_table;
    dst->transform_feedback_table = src->transform_feedback_table;
    dst->renderbuffer_table = src->renderbuffer_table;
    dst->framebuffer_table = src->framebuffer_table;
    dst->sampler_table = src->sampler_table;
}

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
    session->saved_state = ctx->active_state;
    memcpy(&session->workspace, ctx->active_state, sizeof(session->workspace));
    session->saved_error = session->workspace.error;
    session->replay_error = GL_NO_ERROR;
    session->used_workspace = 1;
    session->active = 0;
    session->restore_saved = 0;
    mglContextSetActiveState(ctx, &session->workspace);
    session->active = 1;
    mglContextAssertActiveState(ctx);
    return 1;
}

GLMState *mglStateReplayWorkspace(MGLStateReplaySession *session)
{
    return session ? &session->workspace : NULL;
}

const GLMState *mglStateReplaySavedState(MGLStateReplaySession *session)
{
    return session ? session->saved_state : NULL;
}

void mglStateReplayEnsureActive(MGLStateReplaySession *session)
{
    if (!session || !session->ctx) {
        return;
    }
    if (session->ctx->active_state != &session->workspace) {
        mglContextSetActiveState(session->ctx, &session->workspace);
    }
    session->active = 1;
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
    mglStateReplayCopyObjectHashTables(dst, session->saved_state);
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
    session->active = 0;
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
    session->used_workspace = 0;
    session->active = 0;
    session->restore_saved = 0;
}

GLenum mglStateReplayReplayError(const MGLStateReplaySession *session)
{
    return session ? session->replay_error : GL_NO_ERROR;
}

GLenum *mglStateReplayReplayErrorSlot(MGLStateReplaySession *session)
{
    return session ? &session->replay_error : NULL;
}

void mglCoreAssertDualProxy(const MGLRendererCoreState *core, GLMContext ctx)
{
    (void)core;
    mglContextAssertActiveState(ctx);
}

void mglEncodeContextRequireReplayState(const MGLEncodeContext *enc,
                                        GLMContext ctx)
{
    assert(enc && "T0-1: encode context required");
    assert(enc->state && "T0-1: encode context missing explicit GLMState *");
    assert(ctx && enc->state == (void *)ctx->active_state &&
           "T0-1: encode state must be the active replay workspace");
}
