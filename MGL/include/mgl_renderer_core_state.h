/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_renderer_core_state.h — renderer core record + active-state helpers.
 *
 * C/D: workspace switching is retired. Activate/Restore are no-ops that
 * keep callers compiling; live GL state is always `ctx->state`.
 */

#ifndef MGL_RENDERER_CORE_STATE_H
#define MGL_RENDERER_CORE_STATE_H

#include "glm_context.h"
#include "mgl_capability.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    _FRONT = 0,
    _BACK,
    _LEFT,
    _RIGHT,
    _MAX_DRAW_BUFFERS,
};

typedef struct MGLRendererCoreState_t {
    MGLCapability capability;
    uint8_t defaultDrawableWrittenSinceLastSwap;
    /* Lock-free hand-off channels.  Written by the completion-handler thread
     * / main queue, drained (and resynchronized) on the GL thread. */
    _Atomic bool deviceResetRequested;
    _Atomic uint32_t pendingDrawableW;
    _Atomic uint32_t pendingDrawableH;
    _Atomic bool drawableSizeDirty;
} MGLRendererCoreState;

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDERER_CORE_STATE_H */
