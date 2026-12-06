/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_pso_build_ops.h - C home of -buildPipelineStateOnCacheMissWithState: and
 * -insertPipelineStateIntoCacheWithWords: (P0-1, log 187).
 */

#ifndef MGL_PSO_BUILD_OPS_H
#define MGL_PSO_BUILD_OPS_H

#include "glm_context.h"
#include "mgl_render_api_binding.h" /* MGL_RENDER_PIPELINE_CACHE_KEY_WORDS */

#if defined(__APPLE__)
#include <CoreFoundation/CFBase.h>
#endif
#ifndef CFTimeInterval
typedef double CFTimeInterval;
#endif
#include <stdint.h>
#include "mgl_pso_format_class.h"


#ifdef __cplusplus
extern "C" {
#endif

/* -syncPipelineStateWithDeferredBufferMap: (log 189).  PSO dedup fast path, the
 * program-level and interface-mismatch breakers, the two-level cache lookup and
 * the cache-miss build for the current GL state.  Returns 1 to continue with
 * the draw, 0 when the caller must skip it.  Replaces the
 * mglRendererSyncPipelineStateWithDeferredBufferMapPort wrapper.
 * deferredBufferMapForPipelineBuild is the caller's deferred-buffer-map flag. */
/* Read the pipeline the renderer's cache currently holds (NULL when none).
 *
 * This is the decision half's output: mglRenderPassSyncPipelineState resolves
 * and stores it, callers that only need the handle (a plan step, the
 * set-pipeline body) read it here instead of poking the cache struct. */
void *mglRenderPassResolvedPipelineState(void *renderer);

int mglRenderPassSyncPipelineState(void *renderer,
                                   int deferredBufferMapForPipelineBuild);

/* Flush-time PSO key resolution for the batch op stream: computes the
 * same 7-word pipeline-cache key the sync path would compute for the
 * current &ctx->state, without encoder side effects.  MUST be
 * called while the target batch's state is active (inside the per-batch
 * workspace restore) — record-time calls are unsafe because descriptor
 * generation materializes textures mid-frame.  Returns 1 and fills
 * key_words on success; 0 when no program is bound or the descriptor
 * cannot be generated.  Consumers resolve the words through the
 * pipeline cache (lookup_pipeline) themselves. */
int mglRenderPassPipelineKeyWordsForContext(
    void *renderer,
    uint64_t key_words[MGL_RENDER_PIPELINE_CACHE_KEY_WORDS]);

/* Copies out the pipeline-cache key words the most recent
 * mglRenderPassSyncPipelineState call computed (0 when that call did not
 * reach the key block — no program bound or an early-out fired).  The
 * batch flush reads this right after processGLState to capture the
 * batch's PSO key at zero extra cost. */

struct MGLRenderPipelineDescriptorState;

/* -buildPipelineStateOnCacheMissWithState:vertexFunction:fragmentFunction:
 *  cacheKeyWords:pipelineSig:vertexSig:builtColor0Format:builtDepthFormat:
 *  builtStencilFormat:programName:now: */
int mglRenderPassBuildPipelineStateOnCacheMiss(
    void *renderer, const struct MGLRenderPipelineDescriptorState *pipelineState,
    void *vertexFunction, void *fragmentFunction,
    const uint64_t *pipelineCacheKeyWords, uint64_t pipelineSig,
    uint64_t vertexSig, uint32_t builtColor0Format, uint32_t builtDepthFormat,
    uint32_t builtStencilFormat, unsigned int currentProgramName,
    CFTimeInterval now);

/* -insertPipelineStateIntoCacheWithWords:... */
void mglRenderPassInsertPipelineStateIntoCache(
    void *renderer, const uint64_t *pipelineCacheKeyWords, uint64_t pipelineSig,
    uint64_t vertexSig, const struct MGLRenderPipelineDescriptorState *state,
    void *vertexFunction, void *fragmentFunction, int stateFromCache);

/* Test hook: force the virtualized-AGX safe-fallback branch on the next
 * pipeline build, so the emergency path is exercised deterministically.
 *
 * Deliberately a function rather than an environment variable.  The fallback
 * replaces the program's pipeline with a degenerate stub, so anything that can
 * set it by accident (a stray MGL_* variable exported in a shell profile, a
 * launcher wrapper) would silently turn rendering into "clear color only".
 * The only legitimate caller is the air_pipeline_safe_fallback regression,
 * which links this library directly. */
void mglRenderPassForceSafeFallbackForTest(int enabled);
int mglRenderPassSafeFallbackForcedForTest(void);


/* --- Merged from mgl_raster_orientation_state.h --- */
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
