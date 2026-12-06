/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_render_pass_sync_ops.c — render-pass readback synchronization and
 * command-buffer flush wrappers.
 */

#include "mgl_render_pass_sync_ops.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_render_pass_manager_ops.h"
#include "mgl_render_pass_manager.h"
#include "mgl_render_pass_plan.h"
#include "mgl_gpu_recovery.h"
#include "mgl_render_api_command.h"

#include <stdio.h>

static int mglRsPersistentAttachment(const MGLCommandState *commandState,
                                     uint32_t attachmentKind,
                                     uint64_t colorIndex,
                                     MGLRenderPassAttachmentState *attachmentOut)
{
    if (!commandState || !attachmentOut || !commandState->renderPassStateOwner) {
        return 0;
    }
    MGLRenderPassState state = {0};
    if (mglRenderGetRenderPassStateOwner(commandState->renderPassStateOwner,
                                         &state) != 0) {
        return 0;
    }
    switch (mglRenderPassAttachmentClass(attachmentKind)) {
    case 1:
        if (!mglRenderPassColorAttachmentIndexValid((uint32_t)colorIndex,
                                                    MAX_COLOR_ATTACHMENTS)) {
            return 0;
        }
        *attachmentOut = state.color[colorIndex].attachment;
        return 1;
    case 2:
        *attachmentOut = state.depth.attachment;
        return 1;
    case 3:
        *attachmentOut = state.stencil.attachment;
        return 1;
    default:
        return 0;
    }
}

static void *mglRsAttachmentTexture(const MGLCommandState *commandState,
                                    uint32_t attachmentKind,
                                    uint64_t colorIndex)
{
    MGLRenderPassAttachmentState attachment = {0};
    if (!mglRsPersistentAttachment(commandState, attachmentKind, colorIndex,
                                   &attachment)) {
        return NULL;
    }
    return attachment.texture;
}

int mglRenderPassCurrentRenderPassUsesTexture(void *renderer, void *texture)
{
    if (!renderer) {
        return 0;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    MGLCommandState *commandState = areas.command;
    if (!texture || !commandState ||
        mglRenderEncoderOwnerHasCurrent(
            commandState->currentRenderEncoderOwner) != 1) {
        return 0;
    }
    if (!commandState->renderPassStateOwner) {
        return 0;
    }

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
        if (mglRsAttachmentTexture(commandState,
                                   MGL_RENDER_RENDER_PASS_ATTACHMENT_COLOR,
                                   (uint64_t)i) == texture) {
            return 1;
        }
    }
    if (mglRsAttachmentTexture(commandState,
                               MGL_RENDER_RENDER_PASS_ATTACHMENT_DEPTH, 0u) ==
            texture ||
        mglRsAttachmentTexture(commandState,
                               MGL_RENDER_RENDER_PASS_ATTACHMENT_STENCIL, 0u) ==
            texture) {
        return 1;
    }

    return 0;
}

typedef struct MglRsCommitCtx_t {
    void *command_buffer;
} MglRsCommitCtx;

static int mglRsCommitBody(void *renderer, void *rawCtx)
{
    MglRsCommitCtx *ctx = (MglRsCommitCtx *)rawCtx;
    mglRendererCommitCommandBufferWithAGXRecovery(renderer, ctx->command_buffer);
    if (mglRenderWaitCommandBuffer(ctx->command_buffer) != 0) {
        fprintf(stderr, "MGL ERROR: Metal-cpp render-pass wait failed\n");
    }
    return 1;
}

int mglRenderPassSynchronizeForTextureReadback(void *renderer, void *texture,
                                               const char *reason)
{
    if (!renderer) {
        return 0;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    MGLCommandState *commandState = areas.command;

    if (!mglRenderPassCurrentRenderPassUsesTexture(renderer, texture)) {
        return 1;
    }

    mglRendererEndRenderEncodingLocked(renderer);

    MGLRenderCommandBufferState commandStateSnapshot = {0};
    if (!commandState ||
        !mglRenderCommandBufferOwnerHasState(
            commandState->currentCommandBufferOwner, &commandStateSnapshot)) {
        return mglRenderPassNewCommandBufferLocked(renderer) != 0;
    }

    if (commandStateSnapshot.status != MGLCommandBufferStatusNotEnqueued) {
        return mglRenderPassNewCommandBufferLocked(renderer) != 0;
    }

    void *commandBufferToCommit =
        mglPassManagerDetachCurrentCommandBufferForSubmission(
            areas.render_pass_manager);

    char exceptionReason[256] = {0};
    MglRsCommitCtx commitCtx = { commandBufferToCommit };
    if (!mglPlatformShellGuardedCallCtxReason(
            renderer, "render pass texture readback sync", mglRsCommitBody,
            &commitCtx, exceptionReason, sizeof(exceptionReason))) {
        fprintf(stderr,
                "MGL ERROR: failed to synchronize render pass for texture readback (%s): %s\n",
                reason ? reason : "texture_readback",
                exceptionReason[0] ? exceptionReason : "(null)");
        mglRendererRecordGPUError(renderer);
        (void)mglRenderPassNewCommandBufferLocked(renderer);
        return 0;
    }

    MGLRenderCommandBufferState committedState = {0};
    (void)mglRenderGetCommandBufferState(commandBufferToCommit, &committedState);
    if (committedState.has_error) {
        fprintf(stderr,
                "MGL ERROR: render pass texture readback sync failed (%s): %s\n",
                reason ? reason : "texture_readback",
                mglRenderCommandBufferErrorDescription(&committedState));
        mglRendererRecordGPUError(renderer);
        (void)mglRenderPassNewCommandBufferLocked(renderer);
        return 0;
    }

    return mglRenderPassNewCommandBufferLocked(renderer) != 0;
}

void mglRenderPassFlushCommandBuffer(void *renderer, int finish)
{
    if (!renderer) {
        return;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    mglRenderPassFlushCommandBufferLocked(renderer,
                                          finish ? 1 : 0);

    if (finish) {
        MGLRenderCommandBufferState finishState = {0};
        int waitResult = mglPassManagerWaitForLastSubmittedCommandBuffer(
            areas.render_pass_manager, &finishState);
        if (waitResult < 0 || finishState.has_error) {
            fprintf(stderr,
                    "MGL ERROR: owner waitUntilCompleted failed status=%u domain=%s code=%lld\n",
                    finishState.status, finishState.error_domain,
                    (long long)finishState.error_code);
        }
    }
}
