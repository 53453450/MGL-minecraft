/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

/*
 * mgl_batch_restore.h — minimal per-batch host fallback restore helpers.
 *
 * Pure C, no Metal.  The old flush-wide replay workspace, same-key skip, and
 * dirty-key delta machinery have been retired; only the full dirty mask and
 * snapshot-less restore-from-key helper remain for per-batch host fallback.
 */

#ifndef MGL_BATCH_RESTORE_H
#define MGL_BATCH_RESTORE_H

/* glm_context.h must precede draw_command.h: the latter expects GL base
 * types (GLenum/GLuint/GLintptr/...) to already be declared. */
#include "glm_context.h"
#include "mgl_batch_public.h"
#include "draw_command.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Full dirty-domain mask used when a per-batch host fallback re-syncs state. */
uint32_t mgl_batch_restore_full_dirty_bits(void);

/* restoreStateFromKey orchestration (lookups stay in host callbacks). */
typedef struct MGLBatchRestoreFromKeyOps {
    void *ctx;
    uint32_t program_name;
    uint32_t program_pipeline_name;
    uint32_t vao_name;
    uint32_t fbo_name;
    int32_t viewport[4];
    uint8_t scissor_enabled;
    int32_t scissor[4];
    void (*restore_program)(void *ctx, uint32_t program, uint32_t pipeline);
    void (*set_vao)(void *ctx, uint32_t name);
    void (*set_fbo)(void *ctx, uint32_t name);
    void (*sync_fbo_names)(void *ctx);
    void (*apply_viewport_scissor)(void *ctx, const int32_t viewport[4],
                                   int scissor_enabled, const int32_t scissor[4]);
} MGLBatchRestoreFromKeyOps;

void mgl_batch_restore_apply_from_key(const MGLBatchRestoreFromKeyOps *ops);

/* Host driver (mgl_batch_restore_host.c): restores program/pipeline, VAO, FBO,
 * viewport and scissor from a batch key into `dst` (which must be active). */
void mglBatchRestoreStateFromKeyToState(const MGLStateKey *key,
                                        GLMContext glm_ctx, GLMState *dst);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_RESTORE_H */
