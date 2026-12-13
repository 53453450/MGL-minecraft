/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_render_pass_sync_ops.h - Render-pass synchronization and command-buffer
 * commit entry points.
 */

#ifndef MGL_RENDER_PASS_SYNC_OPS_H
#define MGL_RENDER_PASS_SYNC_OPS_H

#include "glm_context.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 when the current render pass references `texture`. */
int mglRenderPassCurrentRenderPassUsesTexture(void *renderer, void *texture);

/* Returns 1 when there was nothing to do or the wait succeeded, 0 on failure
 * (the caller skips the readback). */
int mglRenderPassSynchronizeForTextureReadback(void *renderer, void *texture,
                                               const char *reason);

void mglRenderPassFlushCommandBuffer(void *renderer, int finish);

/* Commit and wait the current command buffer. Safe from inside a texture
 * upload or render-target blit. */
void mglRenderPassCommitEncodedCommandBuffer(void *renderer);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_PASS_SYNC_OPS_H */
