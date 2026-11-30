/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

#include "mgl_batch_restore.h"
#include "mgl_dirty_bits.h"   /* authoritative DIRTY_* masks (no GL deps) */

uint32_t mgl_batch_restore_full_dirty_bits(void)
{
    return (DIRTY_PROGRAM | DIRTY_VAO | DIRTY_RENDER_STATE |
            DIRTY_TEX_BINDING | DIRTY_TEX | DIRTY_TEX_PARAM | DIRTY_SAMPLER |
            DIRTY_ALPHA_STATE | DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE |
            DIRTY_IMAGE_UNIT_STATE);
}

void mgl_batch_restore_apply_from_key(const MGLBatchRestoreFromKeyOps *ops)
{
    if (!ops) {
        return;
    }
    if (ops->restore_program) {
        ops->restore_program(ops->ctx, ops->program_name,
                             ops->program_pipeline_name);
    }
    if (ops->set_vao) {
        ops->set_vao(ops->ctx, ops->vao_name);
    }
    if (ops->set_fbo) {
        ops->set_fbo(ops->ctx, ops->fbo_name);
    }
    if (ops->sync_fbo_names) {
        ops->sync_fbo_names(ops->ctx);
    }
    if (ops->apply_viewport_scissor) {
        ops->apply_viewport_scissor(ops->ctx, ops->viewport,
                                    ops->scissor_enabled ? 1 : 0, ops->scissor);
    }
}
