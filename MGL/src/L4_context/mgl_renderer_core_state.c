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
 * Single authorized owner of ctx->active_state transitions outside live
 * context init (I6).  Used by per-batch host fallback / PSO-build merged
 * state views to temporarily point active_state at a caller-owned scratch
 * GLMState and sync any grown hash tables + dirty latches back onto live
 * &ctx->state upon return or exception unwind.
 */

#include "mgl_renderer_core_state.h"
#include "mgl_encode_context.h"

#include <assert.h>

void mglCoreActivateReplayState(MGLRendererCoreState *core, GLMContext ctx,
                                GLMState *workspace)
{
    (void)core;
    if (!ctx || !workspace) {
        return;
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

/* Sync the 11 embedded object hash tables and 4 dirty-hash latches one way
 * from a temporary GLMState back onto live &ctx->state.  A temporary host
 * state starts as a shallow memcpy of live, so any insert/rehash performed
 * while active frees the old live table storage; syncing one way keeps live
 * pointing at the grown tables and ORs dirty latches so flush-surviving
 * invalidations are never lost. */
static void mglStateSyncHashTablesFromTemp(GLMState *live,
                                           const GLMState *tmp)
{
    if (!live || !tmp || live == tmp) {
        return;
    }
    live->vao_table = tmp->vao_table;
    live->buffer_table = tmp->buffer_table;
    live->texture_table = tmp->texture_table;
    live->shader_table = tmp->shader_table;
    live->program_table = tmp->program_table;
    live->program_pipeline_table = tmp->program_pipeline_table;
    live->transform_feedback_table = tmp->transform_feedback_table;
    live->renderbuffer_table = tmp->renderbuffer_table;
    live->framebuffer_table = tmp->framebuffer_table;
    live->sampler_table = tmp->sampler_table;
    live->sync_table = tmp->sync_table;
    live->texture_dirty =
        (uint8_t)(live->texture_dirty | tmp->texture_dirty);
    live->vertex_layout_dirty =
        (uint8_t)(live->vertex_layout_dirty | tmp->vertex_layout_dirty);
    live->render_state_dirty =
        (uint8_t)(live->render_state_dirty | tmp->render_state_dirty);
    live->uniform_buffer_dirty =
        (uint8_t)(live->uniform_buffer_dirty | tmp->uniform_buffer_dirty);
}

void mglCoreSyncTempTablesAndRestoreLive(GLMContext ctx, const GLMState *tmp)
{
    if (!ctx) {
        return;
    }
    if (tmp && tmp != &ctx->state) {
        mglStateSyncHashTablesFromTemp(&ctx->state, tmp);
    } else if (ctx->active_state && ctx->active_state != &ctx->state) {
        mglStateSyncHashTablesFromTemp(&ctx->state, ctx->active_state);
    }
    mglContextSetActiveState(ctx, &ctx->state);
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
           "T0-1: encode state must match ctx->active_state");
}
