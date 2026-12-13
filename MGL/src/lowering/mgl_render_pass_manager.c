/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_render_pass_manager.c — the MGLRenderPassManager class moved here
 * (P0-1, log 106).  Every method was a forward to the mglRender* facade with
 * `_state` substituted for `manager->state`, so the translation is mechanical:
 * `[self clearFboMatchCache]` -> mglPassManagerClearFboMatchCache(manager), and
 * the three file statics of MGLRenderPassManager.m moved with it.
 */

#include <stdlib.h>
#include <string.h>

#include "mgl_render_pass_manager.h"
#include "mgl_draw_issue.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_readback.h"
#include "mgl_render_api_query.h"
#include "mgl_render_api_lifecycle.h"

/* The C++ CommandBufferOwner is the only command-buffer creation path. */
static void *mglPassManagerCreateCommandBuffer(void **owner, void *command_queue)
{
    if (!owner || !command_queue) {
        return NULL;
    }
    void *command_buffer = NULL;
    int result = *owner
        ? mglRenderResetCommandBufferOwner(*owner, command_queue, &command_buffer)
        : mglRenderCreateCommandBufferOwner(command_queue, owner, &command_buffer);
    return result == 0 && command_buffer ? command_buffer : NULL;
}

static void mglPassManagerSyncRuntimeOwners(MGLCommandState *state)
{
    GLMContext context = state ? state->runtimeContext : NULL;
    if (!context) {
        return;
    }
    mglRenderAttachRuntimeOwners(context,
                                 state->currentCommandBufferOwner,
                                 state->currentRenderEncoderOwner,
                                 state->renderPassStateOwner);
}

static void mglPassManagerSyncIdentityView(
    MGLCommandState *commandState,
    const MGLRenderPassIdentityState *identity)
{
    commandState->renderPassFramebuffer = (Framebuffer *)identity->framebuffer;
    commandState->renderPassFramebufferName = identity->framebuffer_name;
    commandState->renderPassDrawBuffer = identity->draw_buffer;
    commandState->renderPassDrawBufferCount = (GLsizei)identity->draw_buffer_count;
    for (uint32_t index = 0; index < MAX_COLOR_ATTACHMENTS; ++index) {
        commandState->renderPassDrawBuffers[index] = identity->draw_buffers[index];
    }
}

static void mglPassManagerStoreIdentity(
    MGLCommandState *commandState,
    const MGLRenderPassIdentityState *identity)
{
    if (!commandState->renderPassIdentityOwner &&
        mglRenderCreateRenderPassIdentityOwner(
            &commandState->renderPassIdentityOwner) != 0) {
        commandState->renderPassIdentityOwner = NULL;
    }
    if (commandState->renderPassIdentityOwner &&
        mglRenderUpdateRenderPassIdentity(
            commandState->renderPassIdentityOwner, identity) != 0) {
        mglRenderDestroyRenderPassIdentityOwner(
            &commandState->renderPassIdentityOwner);
    }
    mglPassManagerSyncIdentityView(commandState, identity);
}

MGLRenderPassManager *mglPassManagerCreate(void)
{
    MGLRenderPassManager *manager =
        (MGLRenderPassManager *)calloc(1, sizeof(*manager));
    if (!manager) {
        return NULL;
    }
    manager->state = &manager->command_state;
    mglPassManagerClearRenderPassIdentity(manager);
    return manager;
}

void mglPassManagerDestroy(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    mglPassManagerShutdown(manager);
    free(manager);
}

void mglPassManagerSetRuntimeContext(MGLRenderPassManager *manager,
                                     GLMContext context)
{
    if (!manager) {
        return;
    }
    MGLCommandState *state = manager->state;
    if (state->runtimeContext && state->runtimeContext != context) {
        mglRenderDetachRuntimeOwners(state->runtimeContext);
    }
    state->runtimeContext = context;
    mglPassManagerSyncRuntimeOwners(state);
}

void mglPassManagerClearRenderPassIdentity(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    /* render pass ended — invalidate FBO match cache. */
    mglPassManagerClearFboMatchCache(manager);
    MGLRenderPassIdentityState identity = {0};
    for (uint32_t index = 0; index < MAX_COLOR_ATTACHMENTS; index++) {
        identity.draw_buffers[index] = (GLenum)mglRenderEmptyDrawBuffer();
    }
    mglPassManagerStoreIdentity(manager->state, &identity);
}

void *mglPassManagerInstallNewCommandBufferFromQueue(
    MGLRenderPassManager *manager, void *command_queue)
{
    if (!manager) {
        return NULL;
    }
    MGLCommandState *state = manager->state;
    void *command_buffer = NULL;
    if (command_queue) {
        command_buffer = mglPassManagerCreateCommandBuffer(
            &state->currentCommandBufferOwner, command_queue);
    }
    if (!command_buffer) {
        mglRenderDestroyCommandBufferOwner(&state->currentCommandBufferOwner);
    }
    mglPassManagerResetMDIScratch(manager);
    mglPassManagerSyncRuntimeOwners(state);
    return command_buffer;
}

void *mglPassManagerDetachCurrentCommandBufferForSubmission(
    MGLRenderPassManager *manager)
{
    if (!manager) {
        return NULL;
    }
    MGLCommandState *state = manager->state;
    if (!state->currentCommandBufferOwner) {
        return NULL;
    }
    mglRenderDestroyCommandBufferSubmission(
        &state->detachedCommandBufferSubmission);
    void *detachedBuffer = NULL;
    if (mglRenderTakeCommandBufferSubmission(
            state->currentCommandBufferOwner,
            &state->detachedCommandBufferSubmission,
            &detachedBuffer) != 0 || !detachedBuffer) {
        return NULL;
    }
    mglPassManagerSyncRuntimeOwners(state);
    return detachedBuffer;
}

void mglPassManagerDiscardCurrentCommandBuffer(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    MGLCommandState *state = manager->state;
    mglRenderDiscardCommandBufferOwnerCurrent(state->currentCommandBufferOwner);
    mglPassManagerResetMDIScratch(manager);
    mglPassManagerSyncRuntimeOwners(state);
}

int mglPassManagerCommitCommandBufferTransaction(
    MGLRenderPassManager *manager, void *command_buffer,
    MGLCommandBufferRecoveryOwner *recovery_owner,
    int wait_for_completion, MGLRenderCommandBufferTransaction *result)
{
    if (!manager) {
        return -1;
    }
    MGLCommandState *state = manager->state;
    int transactionResult = mglRenderCommitCommandBufferTransaction(
        state->currentCommandBufferOwner,
        &state->detachedCommandBufferSubmission,
        command_buffer,
        recovery_owner,
        wait_for_completion ? 1u : 0u,
        result);
    mglPassManagerSyncRuntimeOwners(state);
    return transactionResult;
}

int mglPassManagerWaitForLastSubmittedCommandBuffer(
    MGLRenderPassManager *manager, MGLRenderCommandBufferState *state)
{
    if (!manager) {
        return -1;
    }
    return mglRenderWaitCommandBufferOwnerLastSubmitted(
        manager->state->currentCommandBufferOwner, state);
}

void *mglPassManagerConsumeTransactionCreatedCurrentCommandBuffer(
    MGLRenderPassManager *manager)
{
    if (!manager) {
        return NULL;
    }
    MGLCommandState *state = manager->state;
    void *command_buffer = NULL;
    if (mglRenderCommandBufferOwnerConsumeTransactionCurrent(
            state->currentCommandBufferOwner, &command_buffer) != 1 ||
        !command_buffer) {
        return NULL;
    }
    mglPassManagerResetMDIScratch(manager);
    mglPassManagerSyncRuntimeOwners(state);
    return command_buffer;
}

void mglPassManagerReleaseDetachedCommandBufferIfOwned(
    MGLRenderPassManager *manager, void *command_buffer)
{
    if (!manager) {
        return;
    }
    MGLCommandState *state = manager->state;
    /* ownership guard via the C++ submission. */
    if (!state->detachedCommandBufferSubmission ||
        (command_buffer &&
         mglRenderCommandBufferSubmissionMatchesBuffer(
             state->detachedCommandBufferSubmission,
             command_buffer) != 1)) {
        return;
    }
    mglRenderDestroyCommandBufferSubmission(
        &state->detachedCommandBufferSubmission);
}

void mglPassManagerClearCurrentCommandBufferSyncListEntries(
    MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    /* entries are never dereferenced — Sync objects are owned by the GL sync
     * lifecycle. */
    MGLCommandState *state = manager->state;
    if (!state->currentCommandBufferOwner) {
        return;
    }
    mglRenderCommandBufferOwnerClearSyncs(state->currentCommandBufferOwner);
}

void *mglPassManagerDetachPendingEventWithSyncName(MGLRenderPassManager *manager,
                                                   uint32_t *sync_name_out)
{
    if (!manager) {
        return NULL;
    }
    /* transfers the owner's reference. */
    GLsizei syncName = 0;
    void *event = NULL;
    mglRenderPendingEventDetach(manager->state->pendingEventOwner, &syncName,
                                &event);
    if (sync_name_out) {
        *sync_name_out = (uint32_t)syncName;
    }
    if (!event) {
        return NULL;
    }
    return event;
}

void mglPassManagerClearCurrentRenderEncoder(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    /* encoder ended — invalidate FBO match cache. */
    mglPassManagerClearFboMatchCache(manager);
    MGLCommandState *state = manager->state;
    mglRenderDestroyRenderEncoderOwner(&state->currentRenderEncoderOwner);
    mglPassManagerSyncRuntimeOwners(state);
}

void mglPassManagerEndCommandBufferCommit(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    mglRenderCommandBufferOwnerEndCommit(
        manager->state->currentCommandBufferOwner);
}

void mglPassManagerResetMDIScratch(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    /* AUDIT-037: CB rotation must not Destroy (immediate release). Reset
     * retires the live scratch into a deferred ring while keeping the owner. */
    if (manager->state->mdiArgsScratchOwner) {
        mglRenderResetMDIScratchOwner(manager->state->mdiArgsScratchOwner);
    }
    /* ICB segments follow the same CB-boundary retirement as MDI scratch:
     * a new CB may overwrite ranges the previous CB is still reading. */
    mglRenderResetICBOwner(manager->state->icbOwner);
}

void mglPassManagerClearFboMatchCache(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    mglRenderClearFboMatchCache(manager->state->renderPassIdentityOwner);
}

void mglPassManagerShutdown(MGLRenderPassManager *manager)
{
    if (!manager) {
        return;
    }
    MGLCommandState *state = manager->state;
    mglRenderDestroyRenderPassStateOwner(&state->renderPassStateOwner);
    mglPassManagerSyncRuntimeOwners(state);
    mglPassManagerClearCurrentRenderEncoder(manager);
    mglPassManagerDiscardCurrentCommandBuffer(manager);
    mglRenderDestroyMDIScratchOwner(&state->mdiArgsScratchOwner);
    mglRenderDestroyICBOwner(&state->icbOwner);
    mglPassManagerReleaseDetachedCommandBufferIfOwned(manager, NULL);
    mglPassManagerEndCommandBufferCommit(manager);
    mglRenderDestroyCommandBufferOwner(&state->currentCommandBufferOwner);
    mglPassManagerClearRenderPassIdentity(manager);
    mglRenderDestroyRenderPassIdentityOwner(&state->renderPassIdentityOwner);

    /* sync tracking list lives inside the C++ owner; its destructor frees it. */
    mglRenderDestroyPendingEventOwner(&state->pendingEventOwner);
}
