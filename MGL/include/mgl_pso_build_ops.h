/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_pso_build_ops.h - Pipeline safe-fallback test hook and raster orientation
 * helpers.
 */

#ifndef MGL_PSO_BUILD_OPS_H
#define MGL_PSO_BUILD_OPS_H

#include "glm_context.h"
#include "mgl_pso_format_class.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Test hook: force the virtualized-AGX safe-fallback branch on the next
 * pipeline build, so the emergency path is exercised deterministically. */
void mglRenderPassForceSafeFallbackForTest(int enabled);
int mglRenderPassSafeFallbackForcedForTest(void);

static inline int mglRasterTargetStoresGLOrder(const MGLFrontendGlState *state)
{
    /* A user framebuffer's attachments; the default framebuffer is the
     * window-system target. */
    return state && state->framebuffer != NULL;
}

static inline MGLRasterOrientationPlan
mglRasterOrientationForState(const MGLFrontendGlState *state)
{
    MGLRasterOrientationInput in;
    in.clip_origin = (uint32_t)state->var.clip_origin;
    in.target_gl_order = mglRasterTargetStoresGLOrder(state);
    MGLRasterOrientationPlan plan;
    (void)mglRasterOrientationPlanBuild(&in, &plan);
    return plan;
}

#ifdef __cplusplus
}
#endif

#endif /* MGL_PSO_BUILD_OPS_H */
