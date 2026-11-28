/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * mgl_batch_restore_host.c — the renderer-side driver of the restore-from-key
 * plan (mgl_batch_restore.c).  It lives in its own TU because the plan file
 * must stay linkable on its own for test_batch_restore, while this driver
 * calls into the renderer / state layer (program-pipeline restore, hashtable
 * lookups, framebuffer-binding sync).
 *
 * Split out of mgl_batch_restore.c, where it first landed and where
 * `make test-all` immediately caught the link failure -- the same lesson the
 * batch RT-mark host TU was created for.
 */

#include "mgl_batch_restore.h"
#include "mgl_draw_command_shared.h" /* mglStateKeysEqualIgnoringUniformRanges */
#include "mgl_render_api_binding.h"
#include "hash_table.h"          /* searchHashTable */
#include "mgl_types_state.h"     /* mglInvalidateStateHashCachesForDirtyBits */
#include "mgl_renderer_state_areas.h" /* MGLRendererStateView / FillStateView */
#include "mgl_render_api_command.h"   /* mglRenderEncoderOwnerHasCurrent */
#include "mgl_render_pass_sync_ops.h"  /* mglRenderPassMatchesCurrentFramebuffer */
#include "mgl_attachment_binding.h"    /* mglRendererBindFramebufferAttachmentTextures */
#include "mgl_types_framebuffer.h"     /* Framebuffer binding-dirty helpers */
#include "mgl_batch_mtl_encode.h"      /* dirty-delta plan + perf notes */
#include "mgl_frame_activity.h"        /* signposts + perf counters */
#include <assert.h>
#include <string.h>

/* Context for the restore-from-key driver. */
typedef struct MGLKeyRestoreCtx_t {
    GLMContext glm;
    GLMState *replay; /* T0-1: explicit workspace; equals glm->active_state */
} MGLKeyRestoreCtx;

/* === Restore-from-key driver ===
 * Former -[MGLRenderer restoreStateFromKey:context:].  Every callback it needs
 * is plain C (program-pipeline pair restore, hashtable lookups, viewport and
 * scissor writes), so the orchestration needs no port at all. */
static void mglKeyRestoreProgram(void *v, uint32_t program, uint32_t pipeline)
{
    mglRestoreProgramPipelinePair(((MGLKeyRestoreCtx *)v)->glm, program, pipeline);
}

static void mglKeyRestoreVao(void *v, uint32_t name)
{
    MGLKeyRestoreCtx *c = (MGLKeyRestoreCtx *)v;
    GLMState *st = c->replay;
    if (name == (st->vao ? st->vao->name : 0)) return;
    st->vao = name ? (VertexArray *)searchHashTable(&st->vao_table, name) : NULL;
}

static void mglKeyRestoreFbo(void *v, uint32_t name)
{
    MGLKeyRestoreCtx *c = (MGLKeyRestoreCtx *)v;
    GLMState *st = c->replay;
    uint32_t cur = st->framebuffer ? st->framebuffer->name : 0;
    if (name == cur) return;
    st->framebuffer = name
        ? (Framebuffer *)searchHashTable(&st->framebuffer_table, name)
        : NULL;
}

static void mglKeyRestoreSyncFboNames(void *v)
{
    mglRendererSyncFramebufferBindingNames(((MGLKeyRestoreCtx *)v)->glm);
}

static void mglKeyRestoreViewportScissor(void *v, const int32_t vp[4], int sc_en,
                                         const int32_t sc[4])
{
    GLMState *st = ((MGLKeyRestoreCtx *)v)->replay;
    for (int i = 0; i < 4; i++) st->viewport[i] = vp[i];
    if (sc_en) {
        st->caps.scissor_test = true;
        for (int i = 0; i < 4; i++) st->var.scissor_box[i] = sc[i];
    } else {
        st->caps.scissor_test = false;
    }
}

void mglBatchRestoreStateFromKeyToState(const MGLStateKey *key,
                                        GLMContext glm_ctx, GLMState *dst)
{
    if (!key || !glm_ctx || !dst) return;
    assert(dst == glm_ctx->active_state);
    MGLKeyRestoreCtx c = {.glm = glm_ctx, .replay = dst};
    MGLBatchRestoreFromKeyOps ops = {
        .ctx = &c, .program_name = key->program_name,
        .program_pipeline_name = key->program_pipeline_name,
        .vao_name = key->vao_name, .fbo_name = key->fbo_name,
        .scissor_enabled = key->scissor_enabled,
        .restore_program = mglKeyRestoreProgram, .set_vao = mglKeyRestoreVao,
        .set_fbo = mglKeyRestoreFbo, .sync_fbo_names = mglKeyRestoreSyncFboNames,
        .apply_viewport_scissor = mglKeyRestoreViewportScissor,
    };
    for (int i = 0; i < 4; i++) {
        ops.viewport[i] = key->viewport[i];
        ops.scissor[i] = key->scissor[i];
    }
    mgl_batch_restore_apply_from_key(&ops);
}

void mglBatchRestoreStateFromKey(const MGLStateKey *key, GLMContext glm_ctx,
                                 MGLStateReplaySession *session)
{
    GLMState *replay = session ? mglStateReplayWorkspace(session) : NULL;
    mglBatchRestoreStateFromKeyToState(key, glm_ctx, replay);
}

/* Validity of the binding-state snapshot (was mglRendererBindingStateIsValidPort;
 * the owner now comes from the state areas, the check is local C).  Shared by
 * the same-key skip fill in the flush driver and the restore path below. */
int mglBatchBindingStateIsValid(void *owner)
{
    uint32_t valid = 0;
    return owner && mglRenderBindingGetValid(owner, &valid) == 0 && valid;
}

void mglBatchRestoreStateForBatch(void *renderer, MGLDrawBatch *batch, GLMContext glm_ctx,
                                 MGLStateReplaySession *session,
                                 const MGLStateKey *prevKey, GLuint forcedDirtyBits)
{
    if (!renderer || !batch || !glm_ctx || !session) return;
    GLMState *replay = mglStateReplayWorkspace(session);
    if (!replay) return;
    /* T0-1: callers must pass the active workspace explicitly. */
    assert(replay == glm_ctx->active_state);
    MGLRendererStateView areas; mglRendererFillStateView(renderer, &areas);
    MGLBatchingState *bs = areas.batching;
    MGL_SIGNPOST_BEGIN(RestoreStateForBatch);
    mglCoreAssertDualProxy(areas.core, glm_ctx);
    if (batch->state_snapshot) {
        const GLMState *snap = (const GLMState *)batch->state_snapshot;
        /* UBO-ring narrow path: prev matches ignoring uniform ranges and this
         * batch has dynamic UBO overrides. Still refresh region 1/3 + hot
         * buffer_base (UBO baseline required by ApplyDynamicBindings
         * save/restore) but skip region 5 volatile tail — the Iris memcpy
         * bulk when only UBO slices change. */
        const int ubo_ring_only =
            prevKey != NULL && batch->has_dynamic_uniform_bindings &&
            mglStateKeysEqualIgnoringUniformRanges(prevKey, &batch->key);
        size_t restoredBytes =
            mglStateReplayApplySnapshot(session, snap, ubo_ring_only);
        MGL_PERF_ADD(g_mglReplayMemcpyCountSinceSwap, restoredBytes);
    } else {
        mglBatchRestoreStateFromKey(&batch->key, glm_ctx, session);
    }
    mglStateReplayEnsureActive(session);
    mglStateReplayClearDirty(session);
    const GLuint kFull = mgl_batch_restore_full_dirty_bits();
    GLuint replayDirtyBits = kFull;
    int prevKeyValid = (prevKey != NULL);
    int canDelta = mgl_batch_restore_can_delta(
                       bs && bs->dirtyKeyDeltaEnabled ? 1 : 0, prevKeyValid,
                       mglRenderEncoderOwnerHasCurrent(
                           areas.command ? areas.command->currentRenderEncoderOwner : NULL),
                       (areas.binding_state_owner &&
                        mglBatchBindingStateIsValid(*areas.binding_state_owner)))
                       ? 1 : 0;
    MGLBatchDirtyDeltaFlags dflags; memset(&dflags, 0, sizeof(dflags));
    if (canDelta) {
        replayDirtyBits = mgl_batch_mtl_restore_plan_delta_dirty(
            1, prevKey, &batch->key, kFull, &dflags);
        mgl_batch_mtl_restore_note_delta_perf(&dflags);
    }
    Framebuffer *replayFBO = replay->framebuffer;
    const int hasEncoder = mglRenderEncoderOwnerHasCurrent(
        areas.command ? areas.command->currentRenderEncoderOwner : NULL) ? 1 : 0;
    const int passMatches =
        mglRenderPassMatchesCurrentFramebuffer(renderer) ? 1 : 0;
    /* Same-pass sticky DIRTY_FBO_BINDING: refresh attaches; only clear the bit
     * on success so fold still forces Sync if bind fails. */
    if (passMatches && hasEncoder && mglFramebufferBindingDirty(replayFBO) &&
        mglRendererBindFramebufferAttachmentTextures(renderer)) {
        mglFramebufferClearBindingDirty(replayFBO);
    }
    const MGLBatchRestoreFboIn fboIn = {
        .fbo_binding_dirty = (uint8_t)mglFramebufferBindingDirty(replayFBO),
        .prev_fbo_differs =
            (prevKeyValid && prevKey->fbo_name != batch->key.fbo_name) ? 1u : 0u,
        .has_encoder = hasEncoder ? 1u : 0u,
        .bind_valid = (areas.binding_state_owner &&
                       mglBatchBindingStateIsValid(*areas.binding_state_owner)) ? 1u : 0u,
        .pass_matches = passMatches ? 1u : 0u,
    };
    replayDirtyBits = mgl_batch_restore_finish_dirty(replayDirtyBits, forcedDirtyBits, kFull,
                                                     DIRTY_FBO, &fboIn);
    mglStateReplayMarkDirty(session, replayDirtyBits);
    MGL_SIGNPOST_END(RestoreStateForBatch);
}
