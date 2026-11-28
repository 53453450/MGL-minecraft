/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_command_state.h — the render pass manager's command state, C-visible.
 *
 * The record used to be defined in the Objective-C MGLRenderPassManager.h, so
 * every C caller that needed one field (the render encoder owner, the render
 * pass state owner, the trace-replay identity, the framebuffer name) went
 * through its own shim port.  It is C state now: the manager keeps it as its
 * ivar, one port hands out the address, and C reads the fields directly.  That
 * retired five wrapper ports.
 */

#ifndef MGL_COMMAND_STATE_H
#define MGL_COMMAND_STATE_H

#include "glm_context.h"
#include "mgl_render_fwd.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MGL_ICB_DENIED_PROGRAMS_MAX 128

typedef struct MGLCommandState_t {
    MGLRenderPassIdentityOwner *_Nullable renderPassIdentityOwner;
    MGLRenderPassStateOwner *_Nullable renderPassStateOwner;
    Framebuffer *_Nullable renderPassFramebuffer;
    GLuint renderPassFramebufferName;
    GLenum renderPassDrawBuffer;
    GLsizei renderPassDrawBufferCount;
    GLenum renderPassDrawBuffers[MAX_COLOR_ATTACHMENTS];
    uint64_t traceReplayFlushId;
    uint32_t traceReplayBatchIndex;
    MGLCommandBufferOwner *_Nullable currentCommandBufferOwner;
    void *_Nullable detachedCommandBufferSubmission;
    MGLMDIScratchOwner *_Nullable mdiArgsScratchOwner;
    MGLRenderEncoderOwner *_Nullable currentRenderEncoderOwner;
    MGLPendingEventOwner *_Nullable pendingEventOwner;
    /* Cache for currentRenderPassMatchesCurrentFramebuffer.
     * lastFboMatchFboName == 0 means "invalid cache, recompute".
     * Valid only for non-default FBOs (fbo != NULL && fboName != 0);
     * the default-framebuffer path is never cached because its inputs
     * (drawable, depth/stencil caps, _drawBuffers) change independently
     * of fbo_attachment_generation.
     * Invalidated on encoder install/clear, descriptor install, and
     * render-pass identity update/clear — all signals that the render
     * pass configuration may have changed. */
    GLuint lastFboMatchFboName;
    uint64_t lastFboMatchFboGeneration;
    uint8_t lastFboMatchResult;
    GLMContext _Nullable runtimeContext;
    /* Set by the batch flush loop while a batch scheduled for the ICB path
     * is being checked/issued: pipeline descriptor generation ANDs this
     * into desc->icb_enabled so only ICB-bound program pipelines advertise
     * supportIndirectCommandBuffers (Metal rejects the flag on shaders it
     * deems ICB-incompatible, which would break ordinary rendering). */
    int pipeline_wants_icb;
    /* Programs whose icb-enabled pipeline variant Metal refused to build
     * ("shader cannot be used with indirect command buffers").  The batch
     * scheduler forces these programs onto the DIRECT path so their
     * pipelines are always built without the flag.  Fixed-size, saturating;
     * entries are GL program names (0 = empty slot). */
    GLuint icbDeniedPrograms[MGL_ICB_DENIED_PROGRAMS_MAX];
    uint8_t icbDeniedCount;
    /* Per-command-buffer ICB arena (CODING-F3): batches bump-allocate
     * disjoint command ranges inside one indirect command buffer per
     * (CB, indexedness), retired into a deferred ring at CB boundaries —
     * same lifecycle as mdiArgsScratchOwner.  NULL until first ICB batch. */
    MGLICBOwner *_Nullable icbOwner;
} MGLCommandState;

#ifdef __cplusplus
}
#endif

#endif /* MGL_COMMAND_STATE_H */
