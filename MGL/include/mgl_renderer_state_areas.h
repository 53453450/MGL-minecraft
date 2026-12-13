/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Renderer state areas / read-only view (ARCH-010 / Phase 5).
 * L2 drivers that only need FillStateAreas/View include this instead of
 * the wide mgl_renderer_ports.h umbrella.
 */

#ifndef MGL_RENDERER_STATE_AREAS_H
#define MGL_RENDERER_STATE_AREAS_H

#include "glm_context.h"
#include "mgl_renderer_core_state.h"
#include "mgl_command_state.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__APPLE__)
#include <CoreFoundation/CFBase.h>
#endif
#ifndef CFTimeInterval
typedef double CFTimeInterval;
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBatchingState_t {
    /* Set when a flush puts work on the current command buffer. */
    uint8_t currentCommandBufferHasWork;
} MGLBatchingState;

typedef struct MGLGPURecoveryState_t {
    void *commandRecoveryOwner;
    uint32_t interfaceMismatchStreak;
    GLuint programMismatchProgramName;
    CFTimeInterval programMismatchRetryAfter;
    uint32_t programMismatchStreak;
} MGLGPURecoveryState;

typedef struct MGLRendererStateAreas {
    MGLRendererCoreState *core;
    void *backend;
    void *render_pass_manager;
    GLMContext ctx;
    MGLBatchingState *batching;
    MGLCommandState *command;
    void **binding_state_owner;
    void **gpu_recovery_command_owner;
    MGLGPURecoveryState *gpu_recovery;
    void *drawable;
    void *query_state_owner;
    void *layer;
    int32_t swap_interval;
} MGLRendererStateAreas;

void mglRendererFillStateAreas(void *renderer, MGLRendererStateAreas *areas_out);

void mglRendererSetCommandBufferHasWork(void *renderer, int has_work);
void mglRendererRequestDeviceReset(void *renderer);
int mglRendererConsumeDeviceReset(void *renderer);
void mglRendererSetDefaultDrawableWritten(void *renderer, int written);

typedef struct MGLRendererStateView {
    const MGLRendererCoreState *core;
    void *backend;
    void *render_pass_manager;
    GLMContext ctx;
    const MGLBatchingState *batching;
    const MGLCommandState *command;
    void *const *binding_state_owner;
    void *const *gpu_recovery_command_owner;
    const MGLGPURecoveryState *gpu_recovery;
    void *drawable;
    void *query_state_owner;
    void *layer;
    int32_t swap_interval;
} MGLRendererStateView;

void mglRendererStateViewInvalidateCache(void);

static inline void mglRendererFillStateView(void *renderer,
                                            MGLRendererStateView *view_out)
{
    MGLRendererStateAreas areas;
    mglRendererFillStateAreas(renderer, &areas);
    view_out->core = areas.core;
    view_out->backend = areas.backend;
    view_out->render_pass_manager = areas.render_pass_manager;
    view_out->ctx = areas.ctx;
    view_out->batching = areas.batching;
    view_out->command = areas.command;
    view_out->binding_state_owner = areas.binding_state_owner;
    view_out->gpu_recovery_command_owner = areas.gpu_recovery_command_owner;
    view_out->gpu_recovery = areas.gpu_recovery;
    view_out->drawable = areas.drawable;
    view_out->query_state_owner = areas.query_state_owner;
    view_out->layer = areas.layer;
    view_out->swap_interval = areas.swap_interval;
}


#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDERER_STATE_AREAS_H */
