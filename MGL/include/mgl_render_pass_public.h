/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_render_pass_public.h — Batch / Flush 可见的 Pass 窄面（ARCH-004 / Phase 1）。
 *
 * 目标：mgl_batch_* 不得 include mgl_render_pass_manager_ops.h 内部头；
 * 只经本头调用 Prepare / ProcessGLState / Restore 端口。实现仍转调现有 ops。
 */

#ifndef MGL_RENDER_PASS_PUBLIC_H
#define MGL_RENDER_PASS_PUBLIC_H

#include "glm_context_fwd.h" /* G5: Batch/Flush only needs opaque GLMContext */
#include "mgl_state_apply.h" /* mglStateApplyDirtyDomains / MGLResourceSyncWork */

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Draw-state view for pass-match: every GL-state input the comparison
 * needs, so callers can feed either MGLGlMachineState (legacy path) or a batch's
 * record-time capture (op-stream path). */
typedef struct MGLRenderPassDrawStateView_t {
    uint32_t draw_buffer;
    int32_t  draw_buffer_count;
    const uint32_t *draw_buffers; /* MAX_COLOR_ATTACHMENTS entries */
    uint32_t max_color_attachments;
    int      depth_test;
    int      stencil_test;
    int      has_stencil_format;
} MGLRenderPassDrawStateView;

/* Compare the live Metal render pass against `framebuffer` using
 * explicit draw-state inputs instead of reading &ctx->state. */
int mglRenderPassMatchesFramebufferState(void *renderer, void *framebuffer,
                                         unsigned int framebuffer_name,
                                         const MGLRenderPassDrawStateView *dsv);

/* Minimal pass-identity view for op-stream batch pass rotation:
 * replaces the full 92KB MGLGlMachineState merged view with the 8 pass-setup fields
 * mglRenderPassSyncRenderPassStateForContext / encoder creation actually read. */
typedef struct MGLRenderPassBatchSyncView_t {
    void           *framebuffer; /* Framebuffer* (NULL = default FBO) */
    uint32_t        draw_buffer;
    int32_t         draw_buffer_count;
    const uint32_t *draw_buffers; /* MAX_COLOR_ATTACHMENTS entries */
    uint8_t         depth_test;
    uint8_t         stencil_test;
    uint8_t         blend;
    uint8_t         framebuffer_srgb;
} MGLRenderPassBatchSyncView;

/* Sync / rotate the Metal render encoder to match `view` without copying
 * MGLGlMachineState or requiring a batch state_snapshot.  Skips post-encoder state
 * and buffer binds because op-stream batch issue applies them directly. */
int mglRenderPassSyncRenderPassForBatchView(
    void *renderer, GLMContext glm_ctx,
    const MGLRenderPassBatchSyncView *view);

/* Dirty-domain apply inside processGLState (Flush 驱动). */
bool mglRenderPassProcessDirtyStateDomains(void *renderer, int draw_command,
                                           MGLResourceSyncWork *work);

/* Full GL→Metal state sync before encode. */
int mglRenderPassProcessGLStateLocked(void *renderer, int draw_command);

/* After texture upload closed the encoder. */
int mglRenderPassRestoreRenderEncoderAfterTextureUpload(void *renderer,
                                                        const char *reason);

/* End the current encoder before a platform or resource operation. */
void mglRendererEndRenderEncodingLocked(void *renderer);

/* FBO / pass identity prepare (alias of ensure-match for draw). */
int mglRenderPassEnsureCurrentRenderPassMatchesFramebufferForDraw(
    void *renderer);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_PASS_PUBLIC_H */
