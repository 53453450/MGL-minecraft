/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/* mgl_render_pass_manager_ops.h — render-pass and command-buffer manager
 * operations driven from the renderer's command state. */

#ifndef MGL_RENDER_PASS_MANAGER_OPS_H
#define MGL_RENDER_PASS_MANAGER_OPS_H

#include "glm_context.h"
#include "mgl_render_api_command.h"
#include "mgl_render_pass_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

void mglRenderPassManagerDiscardCurrentCommandBuffer(void *renderer);
void mglRenderPassManagerClearRenderPassIdentity(void *renderer);

int mglRenderPassNewCommandBufferLocked(void *renderer);
void mglRenderPassMTLSwapBuffersLocked(void *renderer,
                                       GLMContext glm_ctx);
int mglRenderPassTryV2SwapBegin(void *renderer, GLMContext glm_ctx);
void mglRenderPassTryV2SwapFinish(void *renderer, GLMContext glm_ctx, int skip_present);
int mglRenderPassEnsureWritableCommandBufferLocked(void *renderer,
                                                  const char *reason);
void mglRenderPassFlushCommandBufferLocked(void *renderer, int finish);
void mglRenderPassManagerClearCurrentRenderEncoder(void *renderer);
void mglRenderPassManagerEndCurrentRenderEncoder(void *renderer);
int mglRenderPassManagerCommitCommandBufferTransaction(
    void *renderer, void *commandBuffer, void *recoveryOwner,
    int waitForCompletion, MGLRenderCommandBufferTransaction *result);
void mglRenderPassManagerReleaseDetachedCommandBufferIfOwned(
    void *renderer, void *commandBuffer);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_PASS_MANAGER_OPS_H */
