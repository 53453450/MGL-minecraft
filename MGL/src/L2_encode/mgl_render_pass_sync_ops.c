/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_render_pass_sync_ops.c - the render-pass sync / close leaves (P0-1,
 * log 191), moved verbatim from MGLRenderer+RenderPass.m:
 *
 *   -currentRenderPassUsesTexture:
 *   -currentRenderPassMatchesCurrentFramebuffer
 *   -endRenderPassIfFramebufferChangedForNonDraw:
 *   -synchronizeRenderPassForTextureReadback:reason:
 *   -syncRenderPassStateForContext:
 *   -rotateRenderEncoderForCurrentFramebufferLocked
 *
 * Three translation notes, all of them the usual ones:
 *   * the attachment-texture helpers of the .m (mglRenderPassAttachmentTextureFor
 *     and its color/depth/stencil wrappers) come back as mglRs* twins;
 *   * `[self endRenderEncoding]` is METAL_LOCK + mglRendererEndRenderEncodingLocked,
 *     so a C caller links straight to the C entry (this is what lets the port go);
 *   * the readback sync's @try/@catch becomes the shell's guarded call with an
 *     exception-reason buffer, so the original log line is replayed verbatim
 *     (rule 58 (b)).
 */

#include "mgl_render_pass_sync_ops.h"

#include "mgl_attachment_binding.h"   /* mglRendererBindFramebufferAttachmentTextures */
#include "mgl_frame_activity.h"       /* MGL_PERF_INC, MGL_ENC_REASON_* */
#include "mgl_gpu_recovery.h"         /* mglPlatformShellGuardedCallCtxReason */
#include "mgl_render_pass_manager.h"  /* mglPassManagerSetFboMatchCacheResult */
#include "mgl_render_encoder_ops.h"  /* mglRenderPassNewRenderEncoderLockedWithReason */
#include "mgl_render_api_lifecycle.h" /* MGLRenderDepthStencilDescriptorState,
                                       * mglRenderLoadAIRMainFunction */
#include "mgl_trace_log.h"           /* kMGLDiagnosticStateLogs */
#include "mgl_vertex_layout.h"       /* mglBindingSet*IfNeeded */
#include "mgl_state_log.h"           /* mglLogRenderStateRepair */
#include "mgl_texture_compat.h"    /* mglTraceTextureName / …Label */
#include "pixel_utils.h"           /* MGLPixelFormatInvalid */
#include "mgl_sync.h"              /* mglLoadActionName / mglStoreActionName */
#include "mgl_readback_policy.h"
#include "mgl_byte_hash.h"
#include "mgl_buffer_map.h"       /* mglRendererMapBuffersToMTL */
#include "mgl_stage_encode_drivers.h" /* mglStageEncodeBind*Buffers */
#include "mgl_metal_ref.h"       /* mglSafeReleaseMetalObj */
#include "mgl_draw_gs.h"         /* mglDrawGsStageShouldBlockDraw */
#include "mgl_renderer_backend.h"  /* mglRendererGetProgramBindingCount */
#include "mgl_state_compat.h"      /* mglMTLCompareFunctionForGL, mglLogRenderStateRepair */
#include "mgl_render_pass_manager_ops.h"
#include "mgl_renderer_ports.h"
#include "mgl_trace_log.h"


#include "mgl_render_api_command.h"


#include "mgl_render_api_binding.h"


#include "mgl_render_api_texture.h"


#include "mgl_render_api_draw.h"


#include "mgl_render_api_query.h"


#include "mgl_render_api_lifecycle.h"
#include "mgl_binding_policy.h"
#include "mgl_pso_format_class.h"
#include "mgl_draw_support.h"

#include <stdio.h>
#include "mgl_program_backend.h"
#include "mgl_raster_orientation_state.h"
#include "mgl_texture_backend.h"

/* Declared in Objective-C headers a .c file cannot include. */
extern int mglEnvFlagEnabled(const char *name);
extern GLuint mglRendererSafeFramebufferName(GLMContext ctx);
extern uint32_t mglMaybeInvertMTLWinding(uint32_t winding, bool inverted);
extern Program *mglResolveProgramFromState(GLMContext ctx);
extern void *mglRenderPassDiscardStubFragmentFunction(uint32_t value_class);
extern Texture *findTexture(GLMContext ctx, GLuint texture);
extern int mglPlatformShellMSSampleInLoop(void *renderer);
extern int mglPlatformShellMSSamplePlaneOffset(void *renderer);

extern Framebuffer *mglRendererGetValidatedFramebuffer(GLMContext ctx,
                                                       const char *where);

/* Declared in the Objective-C MGLRenderer+RenderPass_Private.h (the same
 * restatement mgl_render_pass_manager_ops.c makes). */
extern void mglLogRenderPassLifecycle(const char *tag, uint64_t call,
                                      GLMContext ctx, void *commandBufferOwner,
                                      void *renderEncoderOwner,
                                      void *renderPassStateOwner,
                                      void *drawable,
                                      Framebuffer *renderPassFramebuffer,
                                      uint32_t renderPassFramebufferName,
                                      uint32_t renderPassDrawBuffer,
                                      uint32_t renderPassDrawBufferCount);

/* MGL_STATE() from MGLRenderer_Private.h, in C. */
static GLMState *mglRsStateView(const MGLRendererStateView *view)
{
    return view->ctx ? view->ctx->active_state : NULL;
}

static GLMState *mglRsState(const MGLRendererStateAreas *areas) /* C5-EXEMPT: read helper for the write side */
{
    return areas->ctx ? areas->ctx->active_state : NULL;
}

/* The .m's mglRenderPassGetPersistentAttachmentState, in C. */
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

/* The .m's mglRenderPassColorTextureFor / …DepthTextureFor / …StencilTextureFor. */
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

/* -currentRenderPassUsesTexture: */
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

/* -currentRenderPassMatchesCurrentFramebuffer */
int mglRenderPassMatchesCurrentFramebuffer(void *renderer)
{
    if (!renderer) {
        return 1;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    GLMContext ctx = areas.ctx;
    MGLCommandState *commandState = areas.command;
    if (!ctx || !commandState || !commandState->renderPassStateOwner) {
        return 1;
    }

    Framebuffer *fbo = mglRsStateView(&areas)->framebuffer;
    GLuint fboName = fbo ? fbo->name : 0u;

    if (fbo != NULL && fboName != 0u) {
        MGLRenderFboMatchCacheState cache = {0};
        if (commandState->renderPassIdentityOwner &&
            mglRenderGetFboMatchCache(commandState->renderPassIdentityOwner,
                                      &cache) == 0 &&
            cache.fbo_name == fboName &&
            cache.generation == fbo->fbo_attachment_generation) {
            return cache.result != 0;
        }
    }

    int result =
        mglRenderPassMatchesFramebufferImpl(renderer, fbo, fboName) != 0;

    /* store cache for non-default FBOs only. */
    if (fbo != NULL && fboName != 0u) {
        mglPassManagerSetFboMatchCacheResult(areas.render_pass_manager, result,
                                             fboName,
                                             fbo->fbo_attachment_generation);
    }

    return result;
}

/* -endRenderPassIfFramebufferChangedForNonDraw: */
void mglRenderPassEndIfFramebufferChangedForNonDraw(void *renderer,
                                                    uint64_t processCall)
{
    if (!renderer) {
        return;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    GLMContext ctx = areas.ctx;
    MGLCommandState *commandState = areas.command;
    if (!ctx || !commandState ||
        mglRenderEncoderOwnerHasCurrent(
            commandState->currentRenderEncoderOwner) != 1) {
        return;
    }

    if (mglRenderPassMatchesCurrentFramebuffer(renderer)) {
        return;
    }

    static uint64_t s_nonDrawFboMismatchCount = 0;
    uint64_t hit = ++s_nonDrawFboMismatchCount;
    if (mglTraceLogIsEnabled() && (hit <= 32ull || (hit % 256ull) == 0ull)) {
        Framebuffer *fbo = mglRsStateView(&areas)->framebuffer;
        GLuint fboName = fbo ? fbo->name : 0u;
        mglTraceLog("RENDERPASS_NON_DRAW_MISMATCH processCall=%llu hit=%llu "
                    "ctxFbo=%u(%p) ctxDrawBuf=0x%x rpFbo=%u(%p) rpDrawBuf=0x%x",
                    (unsigned long long)processCall, (unsigned long long)hit,
                    (unsigned)fboName, (void *)fbo,
                    (unsigned)mglRsStateView(&areas)->draw_buffer,
                    (unsigned)commandState->renderPassFramebufferName,
                    commandState->renderPassFramebuffer,
                    (unsigned)commandState->renderPassDrawBuffer);
        mglLogRenderPassLifecycle(
            "non-draw-mismatch-before-end", hit, ctx,
            commandState->currentCommandBufferOwner,
            commandState->currentRenderEncoderOwner,
            commandState->renderPassStateOwner, areas.drawable,
            commandState->renderPassFramebuffer,
            commandState->renderPassFramebufferName,
            commandState->renderPassDrawBuffer,
            commandState->renderPassDrawBufferCount);
    }

    mglRendererEndRenderEncodingLocked(renderer);
    mglMarkRendererDirtyBits(ctx->active_state,
                             DIRTY_FBO | DIRTY_PROGRAM | DIRTY_RENDER_STATE);
}

/* The @try of the readback sync: commit the detached command buffer and wait
 * for it.  A throwing commit is reported by the shell with its exception
 * reason, and the caller replays the original log line. */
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

/* -synchronizeRenderPassForTextureReadback:reason: */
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

/* -syncRenderPassStateForContext: */
int mglRenderPassSyncRenderPassStateForContext(void *renderer,
                                               GLMContext glm_ctx)
{
    if (!renderer) {
        return 0;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    GLMState *state =
        glm_ctx ? glm_ctx->active_state : mglRsStateView(&areas);
    Framebuffer *framebuffer = mglRendererGetValidatedFramebuffer(
        glm_ctx, "processGLState.dirtyFBO");

    /* Refresh attachment bindings before the match test.  DIRTY_FBO_BINDING
     * used to force a rotate even when the live Metal pass already targeted
     * the same textures — BindFramebuffer / DrawBuffers often set the bit
     * without changing the Metal attachment set (MC named-FBO traffic). */
    if (framebuffer && (framebuffer->dirty_bits & DIRTY_FBO_BINDING)) {
        RETURN_FALSE_ON_FAILURE(
            mglRendererBindFramebufferAttachmentTextures(renderer));
        framebuffer = mglRendererGetValidatedFramebuffer(
            glm_ctx, "processGLState.dirtyFBO.afterBind");
        if (framebuffer) {
            framebuffer->dirty_bits &= ~DIRTY_FBO_BINDING;
        }
    }

    if (areas.command &&
        mglRenderEncoderOwnerHasCurrent(
            areas.command->currentRenderEncoderOwner) == 1 &&
        mglRenderPassMatchesCurrentFramebuffer(renderer)) {
        state->dirty_bits &= ~DIRTY_FBO;
        return 1;
    }

    /* instrumentation: an FBO change forced a real encoder rotation
     * (the "already matches" fast path above returned early without counting).
     * newRenderEncoderLocked also bumps g_mglEncoderCreationsSinceSwap, so
     * fboRot <= new always holds; new-minus-fboRot is non-FBO creation.
     *
     * RenderPass Manager: encoder open/close is owned by the RenderPass Manager
     * facade (rotateRenderEncoderForCurrentFramebufferLocked), not by this Sync
     * unit directly.  The Sync layer only decides that a rotation is needed and
     * delegates the lifecycle transition. */
    RETURN_FALSE_ON_FAILURE(
        mglRenderPassRotateRenderEncoderForCurrentFramebufferLocked(renderer));
    return 1;
}

int mglRenderPassSyncRenderPassForBatchView(
    void *renderer, GLMContext glm_ctx,
    const MGLRenderPassBatchSyncView *view)
{
    if (!renderer || !glm_ctx || !glm_ctx->active_state || !view) {
        return 0;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    GLMState *st = glm_ctx->active_state;

    /* Save only the 8 pass-setup fields on active_state (~64 B) instead
     * of copying 92 KB GLMState + 61 KB hot fields from state_snapshot.
     * Pending default-FBO clears stay live on st so consuming them
     * clears default_fbo_clear_bitmask directly. */
    Framebuffer *saved_fbo = st->framebuffer;
    GLenum saved_draw_buffer = st->draw_buffer;
    GLsizei saved_draw_buffer_count = st->draw_buffer_count;
    GLenum saved_draw_buffers[MAX_COLOR_ATTACHMENTS];
    memcpy(saved_draw_buffers, st->draw_buffers, sizeof(saved_draw_buffers));
    bool saved_depth_test = st->caps.depth_test;
    bool saved_stencil_test = st->caps.stencil_test;
    bool saved_blend = st->caps.blend;
    bool saved_srgb = st->caps.framebuffer_srgb;

    st->framebuffer = (Framebuffer *)view->framebuffer;
    st->draw_buffer = (GLenum)view->draw_buffer;
    st->draw_buffer_count = (GLsizei)view->draw_buffer_count;
    if (view->draw_buffers) {
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
            st->draw_buffers[i] = (GLenum)view->draw_buffers[i];
        }
    }
    st->caps.depth_test = view->depth_test ? true : false;
    st->caps.stencil_test = view->stencil_test ? true : false;
    st->caps.blend = view->blend ? true : false;
    st->caps.framebuffer_srgb = view->framebuffer_srgb ? true : false;

    int ok = 1;
    Framebuffer *framebuffer = mglRendererGetValidatedFramebuffer(
        glm_ctx, "opStreamPassSync.dirtyFBO");
    if (framebuffer && (framebuffer->dirty_bits & DIRTY_FBO_BINDING)) {
        if (!mglRendererBindFramebufferAttachmentTextures(renderer)) {
            ok = 0;
        } else {
            framebuffer = mglRendererGetValidatedFramebuffer(
                glm_ctx, "opStreamPassSync.afterBind");
            if (framebuffer) {
                framebuffer->dirty_bits &= ~DIRTY_FBO_BINDING;
            }
        }
    }

    if (ok &&
        !(areas.command &&
          mglRenderEncoderOwnerHasCurrent(
              areas.command->currentRenderEncoderOwner) == 1 &&
          mglRenderPassMatchesCurrentFramebuffer(renderer))) {
        MGL_PERF_INC(g_mglEncoderFBORotationsSinceSwap);
        const GLuint fbo_name = framebuffer ? framebuffer->name : 0u;
        if (fbo_name == 0u) {
            MGL_PERF_INC(g_mglEncoderFboRotDefaultSinceSwap);
        } else {
            MGL_PERF_INC(g_mglEncoderFboRotNamedSinceSwap);
        }
        mglRendererEndRenderEncodingLocked(renderer);
        if (!mglRenderPassNewRenderEncoderForBatchLocked(
                renderer, MGL_ENC_REASON_FBO)) {
            ok = 0;
        }
    }

    st->framebuffer = saved_fbo;
    st->draw_buffer = saved_draw_buffer;
    st->draw_buffer_count = saved_draw_buffer_count;
    memcpy(st->draw_buffers, saved_draw_buffers, sizeof(saved_draw_buffers));
    st->caps.depth_test = saved_depth_test;
    st->caps.stencil_test = saved_stencil_test;
    st->caps.blend = saved_blend;
    st->caps.framebuffer_srgb = saved_srgb;
    return ok;
}

/* -rotateRenderEncoderForCurrentFramebufferLocked */
int mglRenderPassRotateRenderEncoderForCurrentFramebufferLocked(void *renderer)
{
    if (!renderer) {
        return 0;
    }
    MGL_PERF_INC(g_mglEncoderFBORotationsSinceSwap);
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    GLMContext glm_ctx = areas.ctx;
    GLuint fbo_name = 0u;
    if (glm_ctx && glm_ctx->active_state && glm_ctx->active_state->framebuffer) {
        fbo_name = glm_ctx->active_state->framebuffer->name;
    }
    if (fbo_name == 0u) {
        MGL_PERF_INC(g_mglEncoderFboRotDefaultSinceSwap);
    } else {
        MGL_PERF_INC(g_mglEncoderFboRotNamedSinceSwap);
    }
    mglRendererEndRenderEncodingLocked(renderer);
    if (!mglRenderPassNewRenderEncoderLockedWithReason(renderer,
                                                       MGL_ENC_REASON_FBO)) {
        fprintf(stderr, "failure %s:%d\n", __func__, __LINE__);
        return 0;
    }
    return 1;
}


/* === The two encoder-state blocks (log 192) ==============================
 * -updateCurrentRenderEncoder and -updateViewportAndScissorLocked moved
 * verbatim from MGLRenderer+RenderPass.m (327 + 342 lines).  Everything they
 * touch was already C: the depth-stencil value state goes through a new areas
 * bridge (pipeline_cache_depth_stencil_state_for_value_state), the layer facts
 * through one combined port (mglRendererLayerMetrics), and the render-pass
 * attachment/action helpers through the mglRs* twins below.
 */

/* MGLRenderer+RenderPass.m's mglRenderPassTextureInfo(). */
static MGLRenderTextureInfo mglRsTextureInfo(void *texture)
{
    MGLRenderTextureInfo info = {0};
    if (texture) {
        (void)mglRenderGetTextureInfo(texture, &info);
    }
    return info;
}

/* mglRenderPassColorTextureFor / …DepthTextureFor / …StencilTextureFor. */
static void *mglRsColorTextureFor(const MGLCommandState *commandState,
                                  uint64_t colorIndex)
{
    return mglRsAttachmentTexture(commandState,
                                  MGL_RENDER_RENDER_PASS_ATTACHMENT_COLOR,
                                  colorIndex);
}

static void *mglRsDepthTextureFor(const MGLCommandState *commandState)
{
    return mglRsAttachmentTexture(commandState,
                                  MGL_RENDER_RENDER_PASS_ATTACHMENT_DEPTH, 0u);
}

static void *mglRsStencilTextureFor(const MGLCommandState *commandState)
{
    return mglRsAttachmentTexture(commandState,
                                  MGL_RENDER_RENDER_PASS_ATTACHMENT_STENCIL, 0u);
}

/* The .m's mglRenderPassGetPersistentState, in C (mglRsPersistentAttachment
 * above already inlines the same test). */
static int mglRsPersistentState(const MGLCommandState *commandState,
                                MGLRenderPassState *stateOut)
{
    return commandState && stateOut && commandState->renderPassStateOwner &&
           mglRenderGetRenderPassStateOwner(commandState->renderPassStateOwner,
                                            stateOut) == 0;
}

/* mglRenderPassRenderTargetSizeFor / …WidthFor / …HeightFor. */
static int mglRsRenderTargetSizeFor(const MGLCommandState *commandState,
                                    uint64_t *widthOut, uint64_t *heightOut)
{
    MGLRenderPassState state = {0};
    if (!mglRsPersistentState(commandState, &state)) {
        return 0;
    }
    if (widthOut) *widthOut = state.render_target_width;
    if (heightOut) *heightOut = state.render_target_height;
    return 1;
}

static uint64_t mglRsRenderTargetWidthFor(const MGLCommandState *commandState)
{
    uint64_t width = 0;
    if (mglRsRenderTargetSizeFor(commandState, &width, NULL)) {
        return width;
    }
    return 0;
}

static uint64_t mglRsRenderTargetHeightFor(const MGLCommandState *commandState)
{
    uint64_t height = 0;
    if (mglRsRenderTargetSizeFor(commandState, NULL, &height)) {
        return height;
    }
    return 0;
}

/* mglRenderPassSetPersistentDimensions. */
static void mglRsSetPersistentDimensions(const MGLCommandState *commandState,
                                         uint64_t width, uint64_t height)
{
    if (commandState && commandState->renderPassStateOwner) {
        mglRenderSetRenderPassStateDimensions(commandState->renderPassStateOwner,
                                              width, height);
    }
}

/* kMGLDiagnosticStateLogs is in the C-safe mgl_trace_log.h; this one is the
 * Objective-C header's kMGLVerboseFrameLoopLogs. */
static const int kMglRsVerboseFrameLoopLogs = 0;

/* MGLRenderer+RenderPass.m's mglShouldTraceCall, in C. */
static bool mglRsShouldTraceCall(uint64_t count)
{
    if (!kMGLDiagnosticStateLogs) {
        return false;
    }
    return (count <= 80ull) || ((count % 500ull) == 0ull);
}

/* The scissor rectangle value the .m's MGLScissorRectValue restated for C
 * (same shape as mgl_blit_color_paths.c's twin). */
typedef struct MGLScissorRectValue_t {
    uint64_t x;
    uint64_t y;
    uint64_t width;
    uint64_t height;
} MGLScissorRectValue;

static void mglRsUpdateViewportAndScissor(void *renderer);

/* -updateCurrentRenderEncoder */
void mglRenderPassApplyDepthStencilValues( /* C5-EXEMPT: applies DS state through renderer areas */
    void *renderer,
    const MGLRenderDepthStencilValues *vals,
    uint32_t draw_buffer,
    uint32_t fbo_name,
    int stencil_layered,
    GLMState *repair_state)
{
    if (!renderer || !vals) {
        return;
    }
    MGLRendererStateAreas areas;
    mglRendererFillStateAreas(renderer, &areas);
    const MGLPipelineCachePort cache = mglRendererPipelineCachePort(renderer);
    MGLCommandState *commandState = areas.command;
    MGLTessellationState *tessellation = areas.tessellation;
    void *bindingOwner =
        areas.binding_state_owner ? *areas.binding_state_owner : NULL;

    int hasConfiguredRenderPass =
        commandState->renderPassStateOwner != NULL;
    int passHasDepthAttachment =
        (hasConfiguredRenderPass &&
         mglRsDepthTextureFor(commandState) != NULL);
    int passHasStencilAttachment =
        (hasConfiguredRenderPass &&
         mglRsStencilTextureFor(commandState) != NULL);
    int useDepthState = mglRenderUseDepthState(
                             vals->depth_test,
                             passHasDepthAttachment ? 1 : 0) != 0;
    int useStencilState = mglRenderUseStencilState(
                               vals->stencil_test,
                               passHasStencilAttachment ? 1 : 0) != 0;

    if (vals->depth_test ? 1 : 0 && !passHasDepthAttachment) {
        static uint64_t s_missingDepthAttachmentCount = 0;
        uint64_t hit = ++s_missingDepthAttachmentCount;
        if (hit <= 32 || (hit % 256) == 0) {
            fprintf(stderr, "MGL WARNING: depth test/write requested without depth attachment, disabling depth for this pass hit=%llu fbo=%u drawBuf=0x%x\n",
                  (unsigned long long)hit,
                  (unsigned)fbo_name,
                  draw_buffer);
        }
    }

    if (vals->stencil_test ? 1 : 0 && !passHasStencilAttachment) {
        static uint64_t s_missingStencilAttachmentCount = 0;
        uint64_t hit = ++s_missingStencilAttachmentCount;
        if (hit <= 32 || (hit % 256) == 0) {
            fprintf(stderr, "MGL WARNING: stencil test requested without stencil attachment, disabling stencil for this pass hit=%llu fbo=%u drawBuf=0x%x\n",
                  (unsigned long long)hit,
                  (unsigned)fbo_name,
                  draw_buffer);
        }
    }

    if (useDepthState || useStencilState)
    {
        MGLRenderDepthStencilDescriptorState dsDesc = {0};
        /* MTLDepthStencilDescriptor initializes depth comparison to Always.
         * Preserve that default for stencil-only passes; leaving the value
         * zero would map to Never and reject every fragment before stencil. */
        dsDesc.depth_compare_function = MGLCompareFunctionAlways;

        if (useDepthState)
        {
            uint32_t depthFunc = mglRenderRepairDepthFunc(
                (uint32_t)vals->depth_func);
            if (depthFunc != (uint32_t)vals->depth_func) {
                mglLogRenderStateRepair("depth_func", vals->depth_func,
                                        (GLenum)depthFunc);
                if (repair_state) {
                    repair_state->var.depth_func = (GLenum)depthFunc;
                    mglMarkStateDirtyBits(repair_state, DIRTY_RENDER_STATE);
                }
            }

            dsDesc.depth_compare_function = (uint32_t)
                mglMTLCompareFunctionForGL(depthFunc,
                                           MGLCompareFunctionLess,
                                           "depth");
            dsDesc.depth_write_enabled = mglRenderDepthWriteEnabled(
                vals->depth_writemask ? 1 : 0, 0);
        }

        /* GL_RASTERIZER_DISCARD / VS capture: no fragment is produced, so
         * depth/stencil writes must not mutate attachments (color masks are
         * cleared separately in the pipeline descriptor path). */
        const int suppressDepthStencilWrites =
            mglRenderSuppressDepthStencilWrites(
                vals->rasterizer_discard,
                tessellation->tessVertexCaptureActive ? 1 : 0,
                tessellation->cullDistanceCaptureActive ? 1 : 0) != 0;
        if (suppressDepthStencilWrites) {
            dsDesc.depth_write_enabled = mglRenderDepthWriteEnabled(
                vals->depth_writemask ? 1 : 0, 1);
        }

        if (useStencilState)
        {
            if (mglTraceLogIsEnabled()) {
                mglTraceLog("STENCIL_STATE fbo=%u func=0x%x back=0x%x ref=%u backRef=%u readMask=0x%x backReadMask=0x%x writeMask=0x%x attachment=%p layered=%d",
                            (unsigned)(unsigned)fbo_name,
                            (unsigned)vals->stencil_func,
                            (unsigned)vals->stencil_back_func,
                            (unsigned)vals->stencil_ref,
                            (unsigned)vals->stencil_back_ref,
                            (unsigned)vals->stencil_value_mask,
                            (unsigned)vals->stencil_back_value_mask,
                            (unsigned)vals->stencil_writemask,
                            mglRsStencilTextureFor(commandState),
                            (int)(stencil_layered));
            }
            {
                uint32_t stencilFunc = mglRenderRepairStencilFunc(
                    (uint32_t)vals->stencil_func);
                if (stencilFunc != (uint32_t)vals->stencil_func) {
                    mglLogRenderStateRepair("stencil_func", vals->stencil_func,
                                            (GLenum)stencilFunc);
                    if (repair_state) {
                        repair_state->var.stencil_func = (GLenum)stencilFunc;
                        mglMarkStateDirtyBits(repair_state, DIRTY_RENDER_STATE);
                    }
                }

                dsDesc.front.present = 1u;
                dsDesc.front.compare_function = (uint32_t)
                    mglMTLCompareFunctionForGL(stencilFunc,
                                               MGLCompareFunctionAlways,
                                               "front-stencil");
                if (mglEnvFlagEnabled("MGL_FORCE_STENCIL_ALWAYS")) {
                    dsDesc.front.compare_function = MGLCompareFunctionAlways;
                }
                uint32_t failOp = 0u, depthFailOp = 0u, passOp = 0u;
                (void)mglRenderStencilOpFromGL((uint32_t)vals->stencil_fail,
                                               &failOp);
                (void)mglRenderStencilOpFromGL(
                    (uint32_t)vals->stencil_pass_depth_fail, &depthFailOp);
                (void)mglRenderStencilOpFromGL(
                    (uint32_t)vals->stencil_pass_depth_pass, &passOp);
                dsDesc.front.stencil_failure_operation = failOp;
                dsDesc.front.depth_failure_operation = depthFailOp;
                dsDesc.front.depth_stencil_pass_operation = passOp;
                dsDesc.front.write_mask = mglRenderStencilWriteMask(
                    suppressDepthStencilWrites ? 1 : 0,
                    (uint32_t)vals->stencil_writemask);
                dsDesc.front.read_mask = vals->stencil_value_mask;
            }

            {
                uint32_t stencilBack = mglRenderRepairStencilFunc(
                    (uint32_t)vals->stencil_back_func);
                if (stencilBack != (uint32_t)vals->stencil_back_func) {
                    mglLogRenderStateRepair("stencil_back_func",
                                            vals->stencil_back_func,
                                            (GLenum)stencilBack);
                    if (repair_state) {
                        repair_state->var.stencil_back_func = (GLenum)stencilBack;
                        mglMarkStateDirtyBits(repair_state, DIRTY_RENDER_STATE);
                    }
                }

                dsDesc.back.present = 1u;
                dsDesc.back.compare_function = (uint32_t)
                    mglMTLCompareFunctionForGL(stencilBack,
                                               MGLCompareFunctionAlways,
                                               "back-stencil");
                if (mglEnvFlagEnabled("MGL_FORCE_STENCIL_ALWAYS")) {
                    dsDesc.back.compare_function = MGLCompareFunctionAlways;
                }
                uint32_t backFail = 0u, backDepthFail = 0u, backPass = 0u;
                (void)mglRenderStencilOpFromGL(
                    (uint32_t)vals->stencil_back_fail, &backFail);
                (void)mglRenderStencilOpFromGL(
                    (uint32_t)vals->stencil_back_pass_depth_fail,
                    &backDepthFail);
                (void)mglRenderStencilOpFromGL(
                    (uint32_t)vals->stencil_back_pass_depth_pass,
                    &backPass);
                dsDesc.back.stencil_failure_operation = backFail;
                dsDesc.back.depth_failure_operation = backDepthFail;
                dsDesc.back.depth_stencil_pass_operation = backPass;
                dsDesc.back.write_mask = mglRenderStencilWriteMask(
                    suppressDepthStencilWrites ? 1 : 0,
                    (uint32_t)vals->stencil_back_writemask);
                dsDesc.back.read_mask = vals->stencil_back_value_mask;
            }
        }

        void *dsState = NULL;
        if (cache.depth_stencil_state_for_value_state) {
            cache.depth_stencil_state_for_value_state(cache.object, &dsDesc,
                                                      &dsState);
        }

        if (mglRenderBindingSetDepthStencilIfNeededForOwner(
                bindingOwner,
                commandState->currentRenderEncoderOwner,
                dsState) > 0) {
        } else {
            MGL_PERF_INC(g_mglDepthStencilStateSkipsSinceSwap);
        }
        if (useStencilState) {
            mglRenderSetStencilReferenceValuesForOwner(
                commandState->currentRenderEncoderOwner,
                (uint32_t)vals->stencil_ref,
                (uint32_t)vals->stencil_back_ref);
        }
    }
    else
    {
        MGLRenderDepthStencilDescriptorState disabledDSDesc = {0};
        disabledDSDesc.depth_compare_function = MGLCompareFunctionAlways;
        disabledDSDesc.depth_write_enabled = 0u;

        void *disabledDSState = NULL;
        if (cache.depth_stencil_state_for_value_state) {
            cache.depth_stencil_state_for_value_state(cache.object,
                                                      &disabledDSDesc,
                &disabledDSState);
        }
        if (disabledDSState) {
            if (mglRenderBindingSetDepthStencilIfNeededForOwner(
                    bindingOwner,
                    commandState->currentRenderEncoderOwner,
                    disabledDSState) > 0) {
            } else {
                MGL_PERF_INC(g_mglDepthStencilStateSkipsSinceSwap);
            }
        }
    }

    {
        float bcRed   = vals->blend_color[0];
        float bcGreen = vals->blend_color[1];
        float bcBlue  = vals->blend_color[2];
        float bcAlpha = vals->blend_color[3];
        mglRenderBindingSetBlendColorIfNeededForOwner(
            bindingOwner,
            commandState->currentRenderEncoderOwner,
            bcRed, bcGreen, bcBlue, bcAlpha);
    }
}

void mglRenderPassUpdateCurrentRenderEncoder(void *renderer)
{
    if (!renderer) {
        return;
    }
    MGLRendererStateAreas areas;
    mglRendererFillStateAreas(renderer, &areas);
    GLMContext ctx = areas.ctx;
    GLMState *state = mglRsState(&areas);
    MGLCommandState *commandState = areas.command;
    /* areas.binding_state_owner is the ADDRESS of the owner slot (rule 59). */
    void *bindingOwner =
        areas.binding_state_owner ? *areas.binding_state_owner : NULL;
    /* Encoder depth-stencil + blend color: parameterized so the
     * op-stream batch flush can feed per-batch captured GL values
     * (repair_state == state keeps the legacy write-back behavior). */
    {
        GLMState *dsSt = state;
        MGLRenderDepthStencilValues dsVals;
        memset(&dsVals, 0, sizeof(dsVals));
        dsVals.depth_func = (uint32_t)dsSt->var.depth_func;
        dsVals.stencil_func = (uint32_t)dsSt->var.stencil_func;
        dsVals.stencil_fail = (uint32_t)dsSt->var.stencil_fail;
        dsVals.stencil_pass_depth_fail =
            (uint32_t)dsSt->var.stencil_pass_depth_fail;
        dsVals.stencil_pass_depth_pass =
            (uint32_t)dsSt->var.stencil_pass_depth_pass;
        dsVals.stencil_writemask = (uint32_t)dsSt->var.stencil_writemask;
        dsVals.stencil_value_mask = (uint32_t)dsSt->var.stencil_value_mask;
        dsVals.stencil_ref = (uint32_t)dsSt->var.stencil_ref;
        dsVals.stencil_back_func = (uint32_t)dsSt->var.stencil_back_func;
        dsVals.stencil_back_fail = (uint32_t)dsSt->var.stencil_back_fail;
        dsVals.stencil_back_pass_depth_fail =
            (uint32_t)dsSt->var.stencil_back_pass_depth_fail;
        dsVals.stencil_back_pass_depth_pass =
            (uint32_t)dsSt->var.stencil_back_pass_depth_pass;
        dsVals.stencil_back_writemask =
            (uint32_t)dsSt->var.stencil_back_writemask;
        dsVals.stencil_back_value_mask =
            (uint32_t)dsSt->var.stencil_back_value_mask;
        dsVals.stencil_back_ref = (uint32_t)dsSt->var.stencil_back_ref;
        memcpy(dsVals.blend_color, dsSt->var.blend_color,
               sizeof(dsVals.blend_color));
        dsVals.depth_test = state->caps.depth_test ? 1u : 0u;
        dsVals.stencil_test = state->caps.stencil_test ? 1u : 0u;
        dsVals.depth_writemask = state->var.depth_writemask ? 1u : 0u;
        dsVals.rasterizer_discard =
            state->caps.rasterizer_discard ? 1u : 0u;
        mglRenderPassApplyDepthStencilValues(
            renderer, &dsVals, state->draw_buffer,
            mglRendererSafeFramebufferName(ctx),
            state->framebuffer ? state->framebuffer->stencil.layered : 0,
            state);
    }

    /* GL_SAMPLE_MASK: Metal does not expose a per-draw sample mask setter on
     * MTLRenderCommandEncoder.  Sample coverage in Metal is controlled via
     * alpha-to-coverage and shader-side [[sample_mask]], neither of which
     * maps cleanly to GL_SAMPLE_MASK.  This remains a known limitation. */

    mglRsUpdateViewportAndScissor(renderer);

    if (!mglRenderFrontFaceValid((uint32_t)state->var.front_face)) {
        uint32_t repaired = mglRenderFrontFaceOrCCW(
            (uint32_t)state->var.front_face);
        mglLogRenderStateRepair("front_face", state->var.front_face,
                                (GLenum)repaired);
        state->var.front_face = (GLenum)repaired;
        mglMarkStateDirtyBits(state, DIRTY_RENDER_STATE);
    }

    int defaultFramebufferSampledPass =
        mglRenderSkipCullForSampledPass(
            state->framebuffer ? 1 : 0, state->caps.depth_test ? 1 : 0,
            mglRendererGetProgramBindingCount(ctx, _FRAGMENT_SHADER,
                                              _SAMPLED_IMAGE_RES) > 0
                ? 1
                : 0,
            0) != 0;

    uint32_t cull_mode = mglRenderCullModeFromGL(
        (state->caps.cull_face && !defaultFramebufferSampledPass)
            ? 1
            : 0,
        (uint32_t)state->var.cull_face_mode);
    mglRenderBindingSetCullIfNeededForOwner(
        bindingOwner,
        commandState->currentRenderEncoderOwner, cull_mode);
    const MGLRasterOrientationPlan orientation = mglRasterOrientationForState(state);
    uint32_t _winding =
        mglMaybeInvertMTLWinding(mglMTLWindingForGL(state->var.front_face),
                                 orientation.invert_winding != 0);
    mglRenderBindingSetWindingIfNeededForOwner(
        bindingOwner,
        commandState->currentRenderEncoderOwner,
        (uint32_t)_winding);

    if (state->caps.cull_face && defaultFramebufferSampledPass) {
        static uint64_t s_defaultSampledCullBypassCount = 0;
        uint64_t hit = ++s_defaultSampledCullBypassCount;
        if (hit <= 32ull || (hit % 256ull) == 0ull) {
            mglTraceLog("MGL TRACE default sampled pass cull bypass hit=%llu program=%u drawBuf=0x%x",
                  (unsigned long long)hit,
                  (unsigned)(ctx ? state->program_name : 0u),
                  (unsigned)(ctx ? state->draw_buffer : 0u));
        }
    }
    if (state->caps.depth_clamp)
    {
        mglRenderSetDepthClipModeForOwner(
            commandState->currentRenderEncoderOwner,
            mglRenderDepthClipMode(state->caps.depth_clamp ? 1 : 0));
    }

    if (mglRenderPolygonOffsetEnabled(
            state->caps.polygon_offset_fill ? 1 : 0,
            state->caps.polygon_offset_line ? 1 : 0,
            state->caps.polygon_offset_point ? 1 : 0))
    {
        float _bias = state->var.polygon_offset_units;
        float _slope = state->var.polygon_offset_factor;
        float _clamp = state->var.polygon_offset_clamp;
        mglRenderBindingSetDepthBiasIfNeededForOwner(
            bindingOwner,
            commandState->currentRenderEncoderOwner,
            _bias, _clamp, _slope);
    }
    else
    {
        mglRenderBindingSetDepthBiasIfNeededForOwner(
            bindingOwner,
            commandState->currentRenderEncoderOwner,
            0.0f, 0.0f, 0.0f);
    }

    uint32_t triangleFillMode = mglRenderTriangleFillMode(
        (uint32_t)state->var.polygon_mode);
    if (!mglRenderPolygonModeValid((uint32_t)state->var.polygon_mode)) {
        uint32_t repaired = mglRenderPolygonModeOrFill(
            (uint32_t)state->var.polygon_mode);
        mglLogRenderStateRepair("polygon_mode", state->var.polygon_mode,
                                (GLenum)repaired);
        state->var.polygon_mode = (GLenum)repaired;
        mglMarkStateDirtyBits(state, DIRTY_RENDER_STATE);
    }
    mglRenderBindingSetTriangleFillForOwner(
        bindingOwner, commandState->currentRenderEncoderOwner,
        triangleFillMode);
}

/* -updateViewportAndScissorLocked */

static void mglRsUpdateViewportAndScissor(void *renderer)
{
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    GLMContext ctx = areas.ctx;
    GLMState *state = mglRsStateView(&areas);
    const MGLRasterOrientationPlan orientation = mglRasterOrientationForState(state);
    MGLCommandState *commandState = areas.command;
    void *bindingOwner =
        areas.binding_state_owner ? *areas.binding_state_owner : NULL;
    // Metal validates viewport/scissor strictly against the active render pass dimensions.
    // Always derive pass size from the current attachments first (not from window drawable fallback).
    {
        static uint64_t s_encoderStateUpdateCount = 0;
        bool traceEncoderState = kMGLDiagnosticStateLogs || mglRsShouldTraceCall(++s_encoderStateUpdateCount);

        uint64_t passWidth = 0;
        uint64_t passHeight = 0;
        void *passTexture = NULL;

        /* The C++ owner is the authoritative configured-pass signal. */
        int hasConfiguredRenderPass =
            commandState->renderPassStateOwner != NULL;
        if (hasConfiguredRenderPass) {
            passWidth = mglRsRenderTargetWidthFor(commandState);
            passHeight = mglRsRenderTargetHeightFor(commandState);

            if (passWidth == 0 || passHeight == 0) {
                for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
                    void *candidate = mglRsColorTextureFor(commandState, i);
                    if (candidate) {
                        passTexture = candidate;
                        break;
                    }
                }

                if (!passTexture) {
                    passTexture = mglRsDepthTextureFor(commandState);
                }
                if (!passTexture) {
                    passTexture = mglRsStencilTextureFor(commandState);
                }

                if (passTexture) {
                    passWidth = mglRsTextureInfo(passTexture).width;
                    passHeight = mglRsTextureInfo(passTexture).height;
                    mglRsSetPersistentDimensions(
                        commandState, passWidth, passHeight);
                    if (kMglRsVerboseFrameLoopLogs) {
                        fprintf(stderr, "MGL INFO: Resolved render pass size from attachment %lux%lu (rtw/rth were unset)\n",
                              (unsigned long)passWidth, (unsigned long)passHeight);
                    }
                }
            }
        }

        void *drawableTexture = areas.drawable
            ? mglRendererDrawableTexture(renderer)
            : NULL;
        if ((passWidth == 0 || passHeight == 0) && drawableTexture) {
            passWidth = mglRsTextureInfo(drawableTexture).width;
            passHeight = mglRsTextureInfo(drawableTexture).height;
            if (traceEncoderState) {
                fprintf(stderr, "MGL WARNING: Falling back to drawable size for encoder state: %lux%lu\n",
                      (unsigned long)passWidth, (unsigned long)passHeight);
            }
        }

        MGLRendererLayerMetricsValue layerMetrics = {0};
        int hasLayer = mglRendererLayerMetrics(renderer, &layerMetrics) != 0;
        if ((passWidth == 0 || passHeight == 0) && hasLayer) {
            if (layerMetrics.drawable_width > 0 &&
                layerMetrics.drawable_height > 0) {
                passWidth = (uint64_t)layerMetrics.drawable_width;
                passHeight = (uint64_t)layerMetrics.drawable_height;
            } else if (layerMetrics.frame_width > 0 &&
                       layerMetrics.frame_height > 0) {
                passWidth = (uint64_t)layerMetrics.frame_width;
                passHeight = (uint64_t)layerMetrics.frame_height;
            }
            if (traceEncoderState) {
                fprintf(stderr, "MGL WARNING: Falling back to layer size for encoder state: %lux%lu\n",
                      (unsigned long)passWidth, (unsigned long)passHeight);
            }
        }

        if (passWidth > 0 && passHeight > 0) {
            uint64_t scissorPacked[MGL_MAX_VIEWPORTS * 4];
            int emptyScissor[MGL_MAX_VIEWPORTS];
            GLint rawSx = 0;
            GLint rawSy = 0;
            GLint rawSw = (GLint)passWidth;
            GLint rawSh = (GLint)passHeight;
            GLint sx0 = 0;
            GLint sy0 = 0;
            GLint sw0 = (GLint)passWidth;
            GLint sh0 = (GLint)passHeight;
            GLint metalSy0 = 0;

            for (int si = 0; si < MGL_MAX_VIEWPORTS; si++) {
                GLint sx = 0;
                GLint sy = 0;
                GLint sw = (GLint)passWidth;
                GLint sh = (GLint)passHeight;
                emptyScissor[si] = 0;
                if (state->caps.scissor_testi[si]) {
                    sx = state->scissor_box_array[si][0];
                    sy = state->scissor_box_array[si][1];
                    sw = state->scissor_box_array[si][2];
                    sh = state->scissor_box_array[si][3];
                    if (si == 0) {
                        rawSx = sx;
                        rawSy = sy;
                        rawSw = sw;
                        rawSh = sh;
                    }
                    mglRenderClampScissorRect(&sx, &sy, &sw, &sh,
                                              (uint32_t)passWidth,
                                              (uint32_t)passHeight);
                    if (sw <= 0 || sh <= 0) {
                        emptyScissor[si] = 1;
                        sx = 0;
                        sy = 0;
                        sw = (GLint)passWidth;
                        sh = (GLint)passHeight;
                    }
                }
                GLint metalSy = mglRasterPlanScissorY(
                    &orientation, sy, sh, (uint32_t)passHeight);
                scissorPacked[si * 4 + 0] = (uint64_t)sx;
                scissorPacked[si * 4 + 1] = (uint64_t)metalSy;
                scissorPacked[si * 4 + 2] = (uint64_t)sw;
                scissorPacked[si * 4 + 3] = (uint64_t)sh;
                if (si == 0) {
                    sx0 = sx;
                    sy0 = sy;
                    sw0 = sw;
                    sh0 = sh;
                    metalSy0 = metalSy;
                }
            }

            if (traceEncoderState) {
                mglTraceLog("MGL SCISSOR apply pass=%lux%lu scissorEnabled=%d origin=0x%x raw=(%d,%d,%d,%d) glResolved=(%d,%d,%d,%d) metal=(%d,%d,%d,%d)",
                      (unsigned long)passWidth, (unsigned long)passHeight,
                      state->caps.scissor_test ? 1 : 0,
                      state->var.clip_origin,
                      rawSx, rawSy, rawSw, rawSh,
                      sx0, sy0, sw0, sh0,
                      sx0, metalSy0, sw0, sh0);
            }

            mglRenderBindingSetScissorsForOwner(
                bindingOwner, commandState->currentRenderEncoderOwner,
                scissorPacked, (uint64_t)MGL_MAX_VIEWPORTS);

            GLdouble rawVx = (GLdouble)state->viewport[0];
            GLdouble rawVy = (GLdouble)state->viewport[1];
            GLdouble rawVw = (GLdouble)state->viewport[2];
            GLdouble rawVh = (GLdouble)state->viewport[3];

            GLdouble vx = rawVx;
            GLdouble vy = rawVy;
            GLdouble vw = rawVw;
            GLdouble vh = rawVh;
            mglRenderClampViewport(&vx, &vy, &vw, &vh, (uint32_t)passWidth,
                                   (uint32_t)passHeight);
            GLdouble metalVy = vy;
            mglRasterPlanViewportY(&orientation, &metalVy, &vh,
                                   (uint32_t)passHeight);
            /* Per-sample draw: shift the window mapping so pixel-center
             * coverage and interpolants land on that sample's position (see
             * mglDrawShouldOffsetViewportForSampleShading). */
            if (mglPlatformShellMSSampleInLoop(renderer) &&
                mglDrawShouldOffsetViewportForSampleShading(ctx)) {
                Texture *msTex = mglDrawEmulatedMSColor0Texture(ctx);
                Framebuffer *msFbo = state->framebuffer;
                if (!msTex && msFbo) {
                    msTex = mglDrawEmulatedMSAttachmentTexture(ctx, &msFbo->depth);
                }
                if (!msTex && msFbo) {
                    msTex = mglDrawEmulatedMSAttachmentTexture(ctx, &msFbo->stencil);
                }
                uint32_t nSamples =
                    (msTex && msTex->samples > 1u) ? (uint32_t)msTex->samples : 1u;
                uint32_t sIdx =
                    (uint32_t)mglPlatformShellMSSamplePlaneOffset(renderer);
                float sx = 0.5f;
                float sy = 0.5f;
                mglRenderStandardSamplePosition(nSamples, sIdx, &sx, &sy);
                /* Move the primitive so the point at the sample position
                 * lands on the pixel center.  Sample positions are in GL
                 * window space (Y up); rows count down in a Metal-order
                 * target and up in a GL-order one. */
                vx += 0.5 - (GLdouble)sx;
                if (mglRasterTargetStoresGLOrder(state)) {
                    metalVy += 0.5 - (GLdouble)sy;
                } else {
                    metalVy -= 0.5 - (GLdouble)sy;
                }
            }

            int viewportWasClamped = (vx != rawVx || vy != rawVy || vw != rawVw || vh != rawVh);
            int viewportOriginConverted = (metalVy != vy);
            if (traceEncoderState) {
                mglTraceLog("MGL VIEWPORT apply pass=%lux%lu origin=0x%x raw=(%.3f,%.3f,%.3f,%.3f) resolved=(%.3f,%.3f,%.3f,%.3f) metal=(%.3f,%.3f,%.3f,%.3f)",
                              (unsigned long)passWidth, (unsigned long)passHeight,
                              state->var.clip_origin,
                              rawVx, rawVy, rawVw, rawVh,
                              vx, vy, vw, vh,
                              vx, metalVy, vw, vh);
            }

            if (kMGLDiagnosticStateLogs && (viewportWasClamped || viewportOriginConverted)) {
                static uint64_t s_viewportClampDetailCount = 0;
                uint64_t clampHit = ++s_viewportClampDetailCount;
                int logClampDetail = (clampHit <= 80ull || (clampHit % 120ull) == 0ull);

                if (logClampDetail) {
                    Framebuffer *debugFbo = state->framebuffer;
                    int debugFboValid = (debugFbo != NULL);
                    void *rpColor0 = mglRsColorTextureFor(commandState, 0);
                    void *rpDepth = mglRsDepthTextureFor(commandState);
                    void *drawableTexture =
                        areas.drawable ? mglRendererDrawableTexture(renderer) : NULL;

                    mglTraceLog("MGL VIEWPORT CLAMP DETAIL hit=%llu fbo=%p valid=%d fboName=%u drawBuffer=0x%x pass=%lux%lu "
                                  "rpColor0=%p(%lux%lu) rpDepth=%p(%lux%lu) drawable=%p(%lux%lu) raw=(%.3f,%.3f,%.3f,%.3f) "
                                  "resolved=(%.3f,%.3f,%.3f,%.3f) metal=(%.3f,%.3f,%.3f,%.3f)",
                                  (unsigned long long)clampHit,
                                  debugFbo,
                                  debugFboValid ? 1 : 0,
                                  (debugFboValid ? debugFbo->name : 0),
                                  state->draw_buffer,
                                  (unsigned long)passWidth,
                                  (unsigned long)passHeight,
                                  rpColor0,
                                  (unsigned long)(rpColor0 ? mglRsTextureInfo(rpColor0).width : 0),
                                  (unsigned long)(rpColor0 ? mglRsTextureInfo(rpColor0).height : 0),
                                  rpDepth,
                                  (unsigned long)(rpDepth ? mglRsTextureInfo(rpDepth).width : 0),
                                  (unsigned long)(rpDepth ? mglRsTextureInfo(rpDepth).height : 0),
                                  drawableTexture,
                                  (unsigned long)(drawableTexture ? mglRsTextureInfo(drawableTexture).width : 0),
                                  (unsigned long)(drawableTexture ? mglRsTextureInfo(drawableTexture).height : 0),
                                  rawVx, rawVy, rawVw, rawVh,
                                  vx, vy, vw, vh,
                                  vx, metalVy, vw, vh);

                    if (debugFboValid) {
                        for (int attIndex = 0; attIndex < MAX_COLOR_ATTACHMENTS; attIndex++) {
                            FBOAttachment *attachment = &debugFbo->color_attachments[attIndex];
                            if (attachment->texture == 0 && attachment->buf.tex == NULL && attachment->buf.rbo == NULL) {
                                continue;
                            }

                            Texture *attachmentTexture = NULL;
                            if (mglRenderTargetIsRenderbuffer((uint32_t)attachment->textarget)) {
                                attachmentTexture = attachment->buf.rbo ? attachment->buf.rbo->tex : NULL;
                            } else {
                                attachmentTexture = attachment->buf.tex;
                                if (!attachmentTexture && attachment->texture != 0) {
                                    attachmentTexture = findTexture(ctx, attachment->texture);
                                }
                            }

                            void *attachmentMtl = (attachmentTexture && mglTextureMtl(attachmentTexture))
                                ? (void *)(mglTextureMtl(attachmentTexture))
                                : NULL;
                            void *rpAttachment = mglRsColorTextureFor(commandState, attIndex);

                            mglTraceLog("MGL VIEWPORT CLAMP FBO att=%d name=%u textarget=0x%x level=%d layer=%d tex=%p "
                                          "texName=%u texTarget=0x%x texSize=%ux%ux%u mtl=%p(%lux%lu) rpTex=%p(%lux%lu)",
                                          attIndex,
                                          attachment->texture,
                                          attachment->textarget,
                                          attachment->level,
                                          attachment->layer,
                                          attachmentTexture,
                                          attachmentTexture ? attachmentTexture->name : 0,
                                          attachmentTexture ? attachmentTexture->target : 0,
                                          attachmentTexture ? attachmentTexture->width : 0,
                                          attachmentTexture ? attachmentTexture->height : 0,
                                          attachmentTexture ? attachmentTexture->depth : 0,
                                          attachmentMtl,
                                          (unsigned long)(attachmentMtl ? mglRsTextureInfo(attachmentMtl).width : 0),
                                          (unsigned long)(attachmentMtl ? mglRsTextureInfo(attachmentMtl).height : 0),
                                          rpAttachment,
                                          (unsigned long)(rpAttachment ? mglRsTextureInfo(rpAttachment).width : 0),
                                          (unsigned long)(rpAttachment ? mglRsTextureInfo(rpAttachment).height : 0));
                        }
                    }
                }
            }

            /* gl_ViewportIndex: bind all 16 Metal viewports. Indexed slots
             * keep their own depth range; a zero-area scissor is mapped to a
             * zero-size viewport because Metal rejects 0×0 scissor rects. */
            if (state->viewport_array_set) {
                double viewports[MGL_MAX_VIEWPORTS * 6];
                viewports[0] = vx;
                viewports[1] = metalVy;
                viewports[2] = emptyScissor[0] ? 0.0 : vw;
                viewports[3] = emptyScissor[0] ? 0.0 : vh;
                viewports[4] = state->depth_range_array[0][0];
                viewports[5] = state->depth_range_array[0][1];
                for (int vi = 1; vi < MGL_MAX_VIEWPORTS; vi++) {
                    GLdouble avx = state->viewport_array[vi][0];
                    GLdouble avy = state->viewport_array[vi][1];
                    GLdouble avw = state->viewport_array[vi][2];
                    GLdouble avh = state->viewport_array[vi][3];
                    mglRenderClampViewport(&avx, &avy, &avw, &avh,
                                           (uint32_t)passWidth,
                                           (uint32_t)passHeight);
                    GLdouble metalAvy = avy;
                    mglRasterPlanViewportY(&orientation, &metalAvy, &avh,
                                           (uint32_t)passHeight);
                    if (emptyScissor[vi]) {
                        avw = 0.0;
                        avh = 0.0;
                    }
                    viewports[vi * 6 + 0] = avx;
                    viewports[vi * 6 + 1] = metalAvy;
                    viewports[vi * 6 + 2] = avw;
                    viewports[vi * 6 + 3] = avh;
                    viewports[vi * 6 + 4] = state->depth_range_array[vi][0];
                    viewports[vi * 6 + 5] = state->depth_range_array[vi][1];
                }
                mglRenderBindingSetViewportsForOwner(
                    bindingOwner,
                    commandState->currentRenderEncoderOwner,
                    viewports, (uint64_t)MGL_MAX_VIEWPORTS);
            } else {
                double viewports[MGL_MAX_VIEWPORTS * 6];
                for (int vi = 0; vi < MGL_MAX_VIEWPORTS; vi++) {
                    viewports[vi * 6 + 0] = vx;
                    viewports[vi * 6 + 1] = metalVy;
                    viewports[vi * 6 + 2] = emptyScissor[vi] ? 0.0 : vw;
                    viewports[vi * 6 + 3] = emptyScissor[vi] ? 0.0 : vh;
                    viewports[vi * 6 + 4] = state->depth_range_array[vi][0];
                    viewports[vi * 6 + 5] = state->depth_range_array[vi][1];
                }
                mglRenderBindingSetViewportsForOwner(
                    bindingOwner,
                    commandState->currentRenderEncoderOwner,
                    viewports, (uint64_t)MGL_MAX_VIEWPORTS);
            }
        } else {
            if (traceEncoderState) {
                fprintf(stderr, "MGL WARNING: updateCurrentRenderEncoder could not resolve pass size; using raw GL viewport\n");
            }
            mglRenderBindingSetViewportForOwner(
                bindingOwner, commandState->currentRenderEncoderOwner,
                state->viewport[0], state->viewport[1], state->viewport[2],
                state->viewport[3], state->var.depth_range[0],
                state->var.depth_range[1]);
        }
    }
}


/* === The renderer's render-pass close/entry leaves (log 193) ===============
 * The rest of MGLRenderer+RenderPass.m, moved so the file can be deleted:
 * -restoreRenderEncoderAfterTextureUploadForDraw:, -bindMTLProgram: /
 * -bindMTLProgramLocked:, -processGLState:, -flushCommandBuffer:,
 * -prepareRenderPassIfFBOChanged:context:replayError: and
 * -prepareEmulatedIndirectCPURead:label:.
 */

/* The .m's mglRenderPassTextureFromSnapshot, in C. */
static void *mglRsTextureFromSnapshot(const MGLRenderPassState *state,
                                      uint32_t attachmentKind,
                                      uint64_t colorIndex)
{
    if (!state) return NULL;
    switch (mglRenderPassAttachmentClass(attachmentKind)) {
    case 1:
        return mglRenderPassColorAttachmentIndexValid((uint32_t)colorIndex,
                                                      MAX_COLOR_ATTACHMENTS)
                   ? state->color[colorIndex].attachment.texture
                   : NULL;
    case 2:
        return state->depth.attachment.texture;
    case 3:
        return state->stencil.attachment.texture;
    default:
        return NULL;
    }
}

/* The .m's mglRenderPassSetPersistentActions, in C. */
static void mglRsSetPersistentActions(const MGLCommandState *commandState,
                                      uint32_t attachmentKind,
                                      uint64_t colorIndex, uint32_t loadAction,
                                      uint32_t storeAction)
{
    if (!commandState) return;
    MGLRenderPassAttachmentState state = {0};
    if (!mglRsPersistentAttachment(commandState, attachmentKind, colorIndex,
                                   &state)) {
        return;
    }
    if (commandState->renderPassStateOwner) {
        mglRenderSetRenderPassStateAttachmentActions(
            commandState->renderPassStateOwner, attachmentKind,
            (uint32_t)colorIndex, (uint32_t)loadAction, (uint32_t)storeAction,
            state.store_action_options);
    }
}

/* The .m's mglLoadAIRMainFunction: the C++ loader already returns +1 handles
 * ("+1 retained for the caller"), which is exactly what the modules keep, so
 * the Objective-C version's __bridge_transfer / CFBridgingRetain pair
 * collapses into storing them. */
static bool mglRsLoadAIRMainFunction(const unsigned char *bytes, size_t size,
                                     void **libraryOut, void **functionOut,
                                     char *errorText, size_t errorCap)
{
    if (libraryOut) *libraryOut = NULL;
    if (functionOut) *functionOut = NULL;
    if (!bytes || size == 0u || !libraryOut || !functionOut) {
        if (errorText && errorCap) snprintf(errorText, errorCap, "bad args");
        return false;
    }
    void *libraryHandle = NULL;
    void *functionHandle = NULL;
    if (mglRenderLoadAIRMainFunction(bytes, size, &libraryHandle,
                                     &functionHandle, errorText,
                                     errorCap) != 0 ||
        !libraryHandle || !functionHandle) {
        return false;
    }
    *libraryOut = libraryHandle;
    *functionOut = functionHandle;
    return true;
}

/* @try of the encoder create in the restore path (rule 58 (b)). */
typedef struct MglRsCreateEncoderCtx_t {
    void *renderer;
} MglRsCreateEncoderCtx;

static int mglRsCreateRenderEncoderBody(void *renderer, void *rawCtx)
{
    MglRsCreateEncoderCtx *ctx = (MglRsCreateEncoderCtx *)rawCtx;
    MGLRendererStateAreas areas;
    mglRendererFillStateAreas(ctx->renderer, &areas);
    void *renderEncoder =
        mglPassManagerCreateRenderEncoder(areas.render_pass_manager);
    mglPassManagerInstallRenderEncoder(areas.render_pass_manager, renderEncoder);
    (void)renderer;
    return 1;
}

/* @try of the set-pipeline block in the restore path: the body has no failure
 * path, so 0 from the guarded call means "an exception was thrown". */
typedef struct MglRsBindPipelineCtx_t {
    void *binding_owner;
    MGLCommandState *command_state;
    const MGLPipelineCacheState *cache_state;
} MglRsBindPipelineCtx;

static int mglRsBindPipelineBody(void *renderer, void *rawCtx)
{
    MglRsBindPipelineCtx *ctx = (MglRsBindPipelineCtx *)rawCtx;
    if (mglRenderBindingSetPipelineIfNeededForOwner(
            ctx->binding_owner, ctx->command_state->currentRenderEncoderOwner,
            ctx->cache_state ? ctx->cache_state->pipelineState : NULL) > 0) {
        MGL_PERF_INC(g_mglSetRenderPipelineStateCallsSinceSwap);
    } else {
        MGL_PERF_INC(g_mglSetRenderPipelineStateSkipsSinceSwap);
    }
    (void)renderer;
    return 1;
}

/* -restoreRenderEncoderAfterTextureUploadForDraw: */
int mglRenderPassRestoreRenderEncoderAfterTextureUpload(void *renderer,
                                                        const char *reason)
{
    if (!renderer) {
        return 0;
    }
    MGLRendererStateAreas areas;
    mglRendererFillStateAreas(renderer, &areas);
    GLMContext ctx = areas.ctx;
    MGLCommandState *commandState = areas.command;
    const MGLPipelineCacheState *cacheState = areas.pipeline_cache;
    void *bindingOwner =
        areas.binding_state_owner ? *areas.binding_state_owner : NULL;
    if (mglRenderEncoderOwnerHasCurrent(
            commandState->currentRenderEncoderOwner) == 1) {
        return 1;
    }
    MGLRenderPassState passState = {0};
    bool hasPassState =
        mglRsPersistentState(commandState, &passState);
    if (!ctx || !hasPassState) {
        return 0;
    }

    static uint64_t s_restoreAfterTextureUploadCount = 0;
    uint64_t hit = ++s_restoreAfterTextureUploadCount;
    if (hit <= 16ull || (hit % 2048ull) == 0ull) {
        fprintf(stderr, "MGL TEXTURE UPLOAD closed render encoder; restoring for draw reason=%s hit=%llu\n",
              reason ? reason : "(null)",
              (unsigned long long)hit);
    }

    if (!mglRenderPassEnsureWritableCommandBufferLocked(
            renderer,
            reason ? reason : "restore_render_encoder_after_texture_upload")) {
        return 0;
    }

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
        void *texture = mglRsTextureFromSnapshot(
            &passState, MGL_RENDER_RENDER_PASS_ATTACHMENT_COLOR, i);
        if (texture) {
            mglRsSetPersistentActions(
                commandState,
                MGL_RENDER_RENDER_PASS_ATTACHMENT_COLOR, i,
                MGLLoadActionLoad, MGLStoreActionStore);
        }
    }
    void *depthTexture = mglRsTextureFromSnapshot(
        &passState, MGL_RENDER_RENDER_PASS_ATTACHMENT_DEPTH, 0);
    if (depthTexture) {
        mglRsSetPersistentActions(
            commandState,
            MGL_RENDER_RENDER_PASS_ATTACHMENT_DEPTH, 0,
            MGLLoadActionLoad, MGLStoreActionStore);
    }
    void *stencilTexture = mglRsTextureFromSnapshot(
        &passState, MGL_RENDER_RENDER_PASS_ATTACHMENT_STENCIL, 0);
    if (stencilTexture) {
        mglRsSetPersistentActions(
            commandState,
            MGL_RENDER_RENDER_PASS_ATTACHMENT_STENCIL, 0,
            MGLLoadActionLoad, MGLStoreActionStore);
    }

    /* @try of the encoder create: a throwing create must run the catch's
     * recovery instead of escaping into C (rule 58 (b)); the shell hands the
     * exception's reason back so the original log line is replayed verbatim. */
    char exceptionReason[256] = {0};
    MglRsCreateEncoderCtx createCtx = { renderer };
    if (!mglPlatformShellGuardedCallCtxReason(
            renderer, "restore render encoder after texture upload",
            mglRsCreateRenderEncoderBody, &createCtx, exceptionReason,
            sizeof(exceptionReason))) {
        fprintf(stderr,
                "MGL ERROR: restoring render encoder after texture upload failed to create encoder: %s\n",
                exceptionReason[0] ? exceptionReason : "(null)");
        mglPassManagerClearCurrentRenderEncoder(areas.render_pass_manager);
        mglRendererRecordGPUError(renderer);
        return 0;
    }
    if (mglRenderEncoderOwnerHasCurrent(
            commandState->currentRenderEncoderOwner) != 1) {
        fprintf(stderr, "MGL ERROR: restoring render encoder after texture upload returned NULL encoder reason=%s\n",
              reason ? reason : "(null)");
        mglRendererRecordGPUError(renderer);
        return 0;
    }
    mglRenderSetRenderEncoderOwnerLabel(
        commandState->currentRenderEncoderOwner,
        "GL Render Encoder");
    /* When trace is disabled, skip the full-struct memset and trace call
     * and clear only the functional flag fields. */
    if (mglTraceLogIsEnabled()) {
        mglTraceFragmentTextureTraceBindings("CLEAR",
                                             reason ? reason : "restore_render_encoder_after_texture_upload",
                                             areas.fragment_trace_bindings,
                                             TEXTURE_UNITS,
                                             ctx ? mglCurrentRenderProgramKey(ctx) : 0u,
                                             cacheState->pipelineProgramName);
        memset(areas.fragment_trace_bindings, 0,
               sizeof(areas.fragment_trace_bindings));
    } else {
        mglClearFragmentTextureTraceFunctionalFlags(
            areas.fragment_trace_bindings, TEXTURE_UNITS);
    }
    mglPassManagerUpdateRenderPassIdentityForContext(areas.render_pass_manager, ctx);
    mglRenderPassUpdateCurrentRenderEncoder(renderer);

    /* The encoder that closed had every piece of state applied to it; this new
     * one has none of it.  The binding caches (texture slots, viewport, scissor,
     * pipeline, masks) live in MGLBindingState and survive the recreation, so
     * every "set if needed" would answer "already bound" and the new encoder
     * would keep sampling whatever it was created with — with per-draw texture
     * changes that means every draw in the pass sees the last binding.  Full
     * invalidate (not only SetValid(0)): BindVertexBuffers later sets valid=1
     * before BindTextures, so a valid=0-only path would still identity-skip
     * set*Texture against stale slot pointers. */
    if (bindingOwner) {
        mglRenderBindingInvalidate((MGLBindingState *)bindingOwner);
    }
    mglMarkRendererDirtyBits(ctx->active_state, DIRTY_RENDER_STATE);

    if (!cacheState->pipelineState) {
        mglMarkRendererDirtyBits(ctx->active_state,
                                 DIRTY_PROGRAM | DIRTY_VAO |
                                 DIRTY_FBO | DIRTY_RENDER_STATE);
        return 0;
    }

    /* The set-pipeline block has no failure path: 0 from the guarded call
     * means "an exception was thrown" (log 172's convention). */
    MglRsBindPipelineCtx bindCtx = { bindingOwner, commandState, cacheState };
    if (!mglPlatformShellGuardedCallCtxReason(
            renderer, "restore render encoder after texture upload pipeline bind",
            mglRsBindPipelineBody, &bindCtx, exceptionReason,
            sizeof(exceptionReason))) {
        fprintf(stderr,
                "MGL ERROR: restoring render encoder after texture upload failed to bind pipeline: %s\n",
                exceptionReason[0] ? exceptionReason : "(null)");
        mglMarkRendererDirtyBits(ctx->active_state,
                                 DIRTY_PROGRAM | DIRTY_VAO |
                                 DIRTY_FBO | DIRTY_RENDER_STATE);
        return 0;
    }

    RETURN_FALSE_ON_FAILURE(mglRendererMapBuffersToMTL(renderer));
    MGLEncodeContext encCtx = {
        .render_encoder_owner = commandState->currentRenderEncoderOwner,
    };
    RETURN_FALSE_ON_FAILURE(mglStageEncodeBindVertexBuffers(renderer, &encCtx));
    RETURN_FALSE_ON_FAILURE(mglStageEncodeBindFragmentBuffers(renderer, &encCtx));
    return 1;
}

/* -bindMTLProgramLocked: */
int mglRenderPassBindMTLProgramLocked(void *renderer, Program *ptr)
{
    (void)renderer;
    if (!ptr) {
        return 0;
    }
    if (ptr->dirty_bits & DIRTY_PROGRAM)
    {
        /* Metal libraries/functions are linked Program products and are
         * invalidated by clearStageCompileState during relink. DIRTY_PROGRAM
         * also covers pre-link state changes, which must not discard the
         * currently linked executable. */
        ptr->dirty_bits &= ~DIRTY_PROGRAM;
    }

    int failedStage = -1;
    char bindError[256] = {0};
    int bindResult = mglRenderBindAIRProgram(
        ptr, &failedStage, bindError, sizeof(bindError));
    if (bindResult == MGL_RENDER_AIR_PROGRAM_BOUND) {
        return 1;
    }
    if (bindResult == MGL_RENDER_AIR_PROGRAM_ERROR) {
        fprintf(stderr, "MGL ERROR: Failed to bind AIR program=%u stage=%d: %s\n",
              (unsigned)ptr->name, failedStage,
              bindError[0] ? bindError : "?");
        return 0;
    }

	    // Compile linked Program stages on demand.
	    for(int i=_VERTEX_SHADER; i<_MAX_SHADER_TYPES; i++)
	    {
	        Shader *shader;
	        shader = ptr->shader_slots[i];

        if (shader)
        {
            if (mglDrawGsStageShouldBlockDraw(
                    i, (uint32_t)ptr->gs_route, mglProgramModuleView(ptr, i)->metallib_bytes,
                    (uint32_t)mglProgramModuleView(ptr, i)->metallib_size)) {
                static uint64_t s_geometryShaderMetalSkipCount = 0;
                uint64_t hit = ++s_geometryShaderMetalSkipCount;
                if (hit <= 16ull || (hit % 512ull) == 0ull) {
                    fprintf(stderr, "MGL WARNING: Blocking draw for unsupported geometry shader program=%u hit=%llu\n",
                          (unsigned)ptr->name,
                          (unsigned long long)hit);
                }
                return 0;
            }
            if (mglProgramModuleView(ptr, i)->metallib_bytes && mglProgramModuleView(ptr, i)->metallib_size > 0) {
                /* AIR path: the stage was compiled by the self-hosted
                 * frontend into a metallib blob; load it directly. */
                if (mglProgramModuleView(ptr, i)->mtl_library == NULL || mglProgramModuleView(ptr, i)->mtl_function == NULL) {
                    mglSafeReleaseMetalObj((void **)&mglProgramModuleBackend(ptr, i)->mtl_function);
                    mglSafeReleaseMetalObj((void **)&mglProgramModuleBackend(ptr, i)->mtl_library);
                    void *library = NULL;
                    void *function = NULL;
                    char loadError[256] = {0};
                    if (!mglRsLoadAIRMainFunction(
                            mglProgramModuleView(ptr, i)->metallib_bytes,
                            mglProgramModuleView(ptr, i)->metallib_size, &library, &function,
                            loadError, sizeof loadError)) {
                        fprintf(stderr, "MGL ERROR: Failed to load AIR metallib program=%u stage=%d: %s\n",
                              (unsigned)ptr->name, i,
                              loadError[0] ? loadError : "?");
                        return 0;
                    }
                    mglProgramModuleBackend(ptr, i)->mtl_library = library;
                    mglProgramModuleBackend(ptr, i)->mtl_function = function;
                }
                if (mglProgramModuleView(ptr, i)->metallib_bytes_sampler_reduction &&
                    mglProgramModuleView(ptr, i)->metallib_size_sampler_reduction >
                        0u &&
                    (mglProgramModuleView(ptr, i)->mtl_library_sampler_reduction ==
                         NULL ||
                     mglProgramModuleView(ptr, i)
                             ->mtl_function_sampler_reduction == NULL)) {
                    mglSafeReleaseMetalObj(
                        (void **)&mglProgramModuleBackend(ptr, i)
                                      ->mtl_function_sampler_reduction);
                    mglSafeReleaseMetalObj(
                        (void **)&mglProgramModuleBackend(ptr, i)
                                      ->mtl_library_sampler_reduction);
                    void *library = NULL;
                    void *function = NULL;
                    char loadError[256] = {0};
                    if (!mglRsLoadAIRMainFunction(
                            mglProgramModuleView(ptr, i)
                                ->metallib_bytes_sampler_reduction,
                            mglProgramModuleView(ptr, i)
                                ->metallib_size_sampler_reduction,
                            &library, &function, loadError,
                            sizeof loadError)) {
                        fprintf(stderr,
                                "MGL ERROR: Failed to load sampler-reduction "
                                "AIR metallib program=%u stage=%d: %s\n",
                                (unsigned)ptr->name, i,
                                loadError[0] ? loadError : "?");
                        return 0;
                    }
                    mglProgramModuleBackend(ptr, i)
                        ->mtl_library_sampler_reduction = library;
                    mglProgramModuleBackend(ptr, i)
                        ->mtl_function_sampler_reduction = function;
                }
                if (mglRenderVertexCaptureNeedsLoad(
                        i, mglProgramModuleView(ptr, i)->metallib_tess_capture_bytes,
                        mglProgramModuleView(ptr, i)->mtl_tess_capture_library,
                        mglProgramModuleView(ptr, i)->mtl_tess_capture_function)) {
                    void *library = NULL;
                    void *function = NULL;
                    char loadError[256] = {0};
                    if (!mglRsLoadAIRMainFunction(
                            mglProgramModuleView(ptr, i)->metallib_tess_capture_bytes,
                            mglProgramModuleView(ptr, i)->metallib_tess_capture_size,
                            &library, &function, loadError,
                            sizeof loadError)) {
                        fprintf(stderr, "MGL ERROR: Failed to load AIR tess VS capture program=%u: %s\n",
                              (unsigned)ptr->name,
                              loadError[0] ? loadError : "?");
                        return 0;
                    }
                    mglProgramModuleBackend(ptr, i)->mtl_tess_capture_library = library;
                    mglProgramModuleBackend(ptr, i)->mtl_tess_capture_function = function;
                }
                if (mglRenderVertexCaptureNeedsLoad(
                        i, mglProgramModuleView(ptr, i)->metallib_cull_capture_bytes,
                        mglProgramModuleView(ptr, i)->mtl_cull_capture_library,
                        mglProgramModuleView(ptr, i)->mtl_cull_capture_function)) {
                    void *library = NULL;
                    void *function = NULL;
                    char loadError[256] = {0};
                    if (!mglRsLoadAIRMainFunction(
                            mglProgramModuleView(ptr, i)->metallib_cull_capture_bytes,
                            mglProgramModuleView(ptr, i)->metallib_cull_capture_size,
                            &library, &function, loadError,
                            sizeof loadError)) {
                        fprintf(stderr,
                                  "MGL ERROR: Failed to load AIR cull-distance "
                                  "capture program=%u: %s\n",
                              (unsigned)ptr->name,
                              loadError[0] ? loadError : "?");
                        return 0;
                    }
                    mglProgramModuleBackend(ptr, i)->mtl_cull_capture_library = library;
                    mglProgramModuleBackend(ptr, i)->mtl_cull_capture_function = function;
                }
            } else {
                fprintf(stderr, "MGL ERROR: Program %u stage %d has no AIR metallib\n",
                      (unsigned)ptr->name, i);
                return 0;
            }
        }
    }

    return 1;
}

/* -bindMTLProgram: (METAL_LOCK is the thread-affinity assertion only). */
int mglRenderPassBindMTLProgram(void *renderer, Program *ptr)
{
    return mglRenderPassBindMTLProgramLocked(renderer, ptr);
}

/* -processGLState: */
int mglRenderPassProcessGLState(void *renderer, int draw_command)
{
    if (!renderer) {
        return 0;
    }
    bool result = mglRenderPassProcessGLStateLocked(
        renderer, draw_command ? 1 : 0) != 0;
    return result;
}

/* -flushCommandBuffer: */
void mglRenderPassFlushCommandBuffer(void *renderer, int finish)
{
    if (!renderer) {
        return;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    mglRenderPassFlushCommandBufferLocked(renderer,
                                        finish ? 1 : 0);

    /* The C++ command owner retains the last accepted submission. Waiting
     * through its value-state API keeps completion lifetime out of the
     * renderer's ObjC ivar mirror and preserves the old outside-lock wait. */
    if (finish) {
        MGLRenderCommandBufferState finishState = {0};
        int waitResult = mglPassManagerWaitForLastSubmittedCommandBuffer(areas.render_pass_manager, &finishState);
        if (waitResult < 0 || finishState.has_error) {
            fprintf(stderr, "MGL ERROR: owner waitUntilCompleted failed status=%u domain=%s code=%lld\n",
                  finishState.status, finishState.error_domain,
                  (long long)finishState.error_code);
        }
    }
}

/* -prepareRenderPassIfFBOChanged:context:replayError: */
int mglRenderPassPrepareIfFBOChanged(void *renderer, MGLDrawBatch *batch,
                                     GLMContext glm_ctx, GLenum *replayError)
{
    (void)batch;
    if (!renderer || !glm_ctx) {
        return 1;
    }
    if (!(glm_ctx->active_state->dirty_bits & DIRTY_FBO))
        return 1;

    /* Orchestrator-driven FBO rotation (Orchestrator-driven FBO rotation) delegates to the shared
     * RenderPass Sync unit (RenderPass Sync domain), surfacing any GL error as replayError
     * so the batch is skipped rather than drawn against a stale pass. */
    if (!mglRenderPassSyncRenderPassStateForContext(renderer, glm_ctx)) {
        if (!mglRenderErrorIsNone((uint32_t)glm_ctx->state.error))
            *replayError = glm_ctx->state.error;
        return 0;
    }
    return 1;
}

/* -prepareEmulatedIndirectCPURead:label: */
int mglRenderPassPrepareEmulatedIndirectCPURead(void *renderer,
                                                GLMContext drawCtx,
                                                const char *label)
{
    if (!renderer) {
        return 0;
    }
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    MGLCommandState *commandState = areas.command;
    if (!drawCtx) {
        fprintf(stderr, "MGL WARNING: %s skipped because context is NULL\n",
              label ? label : "indirect emulation");
        return 0;
    }

    /* The C draw-indirect frontends already flush pending command buffers before
     * dispatching into these Metal entry points. If processGLState has just
     * rebuilt a render encoder, check whether the CURRENT command buffer already
     * carries GPU work (e.g. a compute culling dispatch whose glMemoryBarrier
     * ended the previous encoder without splitting the CB). If so, commit and
     * wait so the CPU indirect read observes those GPU writes, then reopen the
     * render pass. Otherwise just wait for lastSubmitted. */
    if (mglRenderEncoderOwnerHasCurrent(commandState->currentRenderEncoderOwner) == 1) {
        if (areas.batching && areas.batching->currentCommandBufferHasWork) {
            mglRenderPassFlushCommandBuffer(renderer, 0);
            MGLRenderCommandBufferState sync_state = {0};
            if (commandState &&
                (mglRenderWaitCommandBufferOwnerLastSubmitted(
                     commandState->currentCommandBufferOwner, &sync_state) != 0 ||
                 sync_state.has_error)) {
                fprintf(stderr,
                        "MGL WARNING: %s skipped because GPU work did not complete before CPU-read synchronization\n",
                        label ? label : "indirect emulation");
                return 0;
            }
            if (!mglRenderPassProcessGLState(renderer, 1) ||
                mglRenderEncoderOwnerHasCurrent(commandState->currentRenderEncoderOwner) != 1) {
                fprintf(stderr,
                        "MGL WARNING: %s skipped because GL state could not be restored after CPU-read synchronization\n",
                        label ? label : "indirect emulation");
                return 0;
            }
            return 1;
        }
        MGLRenderCommandBufferState sync_state = {0};
        if (commandState && commandState->currentCommandBufferOwner) {
            int wait_rc = mglRenderWaitCommandBufferOwnerLastSubmitted(
                commandState->currentCommandBufferOwner, &sync_state);
            if (wait_rc < 0 || sync_state.has_error) {
                fprintf(stderr,
                        "MGL WARNING: %s skipped because GPU work did not complete before CPU-read synchronization\n",
                        label ? label : "indirect emulation");
                return 0;
            }
        }
        return 1;
    }

    mglRenderPassFlushCommandBuffer(renderer, 0);
    MGLRenderCommandBufferState sync_state = {0};
    if (commandState &&
        (mglRenderWaitCommandBufferOwnerLastSubmitted(
             commandState->currentCommandBufferOwner, &sync_state) != 0 ||
         sync_state.has_error)) {
        fprintf(stderr,
                "MGL WARNING: %s skipped because GPU work did not complete before CPU-read synchronization\n",
                label ? label : "indirect emulation");
        return 0;
    }
    if (!mglRenderPassProcessGLState(renderer, 1)) {
        fprintf(stderr, "MGL WARNING: %s skipped because GL state could not be restored after CPU-read synchronization\n",
              label ? label : "indirect emulation");
        return 0;
    }
    if (mglRenderEncoderOwnerHasCurrent(commandState->currentRenderEncoderOwner) != 1) {
        fprintf(stderr, "MGL WARNING: %s skipped because CPU-read synchronization left no render encoder\n",
              label ? label : "indirect emulation");
        return 0;
    }
    return 1;
}
