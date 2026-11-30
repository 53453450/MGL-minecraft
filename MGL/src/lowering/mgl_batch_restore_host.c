/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * mgl_batch_restore_host.c — host driver of the restore-from-key plan
 * (mgl_batch_restore.c), used only when a snapshot-less batch takes the
 * per-batch host issue fallback.  Kept separate from mgl_batch_restore.c so
 * the pure plan TU stays linkable standalone for test_batch_restore.
 */

#include "mgl_batch_restore.h"
#include "mgl_render_api_binding.h"
#include "hash_table.h"          /* searchHashTable */
#include <assert.h>

typedef struct MGLKeyRestoreCtx_t {
    GLMContext glm;
    GLMState *dst;
} MGLKeyRestoreCtx;

static void mglKeyRestoreProgram(void *v, uint32_t program, uint32_t pipeline)
{
    mglRestoreProgramPipelinePair(((MGLKeyRestoreCtx *)v)->glm, program, pipeline);
}

static void mglKeyRestoreVao(void *v, uint32_t name)
{
    MGLKeyRestoreCtx *c = (MGLKeyRestoreCtx *)v;
    GLMState *st = c->dst;
    if (name == (st->vao ? st->vao->name : 0)) return;
    st->vao = name ? (VertexArray *)searchHashTable(&st->vao_table, name) : NULL;
}

static void mglKeyRestoreFbo(void *v, uint32_t name)
{
    MGLKeyRestoreCtx *c = (MGLKeyRestoreCtx *)v;
    GLMState *st = c->dst;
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
    GLMState *st = ((MGLKeyRestoreCtx *)v)->dst;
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
    MGLKeyRestoreCtx c = {.glm = glm_ctx, .dst = dst};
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
