/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_planner.h — the decision layer: one plan step per pending batch.
 *
 * Why: today the flush loop decides path, skip/restore and issue mode inline
 * while encoding (the 20-callback MGLBatchFlushLoopOps).  That makes the
 * decisions untestable and keeps PSO resolution fused with encoding.
 * The planner owns the decisions; an executor will consume the plan.
 *
 * Survey backing this shape (mgl_render_pass_process_swap.c):
 *   mglRenderProcessGLState        -> coarse plan (rotate/create CB, dirty)
 *   mglRenderProcessGLStateAfterDirty -> booleans (set_pipeline, sync_resources)
 *   mglPdSetPipelineTryBody        -> setPipelineIfNeeded(pipeline_cache->state)
 * PSO *resolution* happens in the pipeline cache and needs the render pass,
 * so a step carries a resolved pipeline handle (NULL until the executor's
 * pass is ready), not a GL-state snapshot.
 *
 * Scope of v1: path / restore kind / domain mask / simple flags.  Same-key
 * skip and absolute-offset dirtiness stay caller inputs until the flush loop
 * stops computing them through callbacks (P3).
 */

#ifndef MGL_BATCH_PLANNER_H
#define MGL_BATCH_PLANNER_H

#include <stdint.h>

#include "draw_command.h" /* MGLDrawBatch */

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLBatchRestoreKind {
    MGL_PLAN_RESTORE_NONE = 0, /* live state already matches (simple) */
    MGL_PLAN_RESTORE_FULL,     /* full snapshot restore */
    MGL_PLAN_RESTORE_DOMAIN,   /* domain-masked restore */
    MGL_PLAN_RESTORE_SKIP      /* same-key skip: nothing to restore */
} MGLBatchRestoreKind;

typedef enum MGLStateDomainBits {
    MGL_PLAN_DOMAIN_PIPELINE = 1u << 0,
    MGL_PLAN_DOMAIN_FRAMEBUFFER = 1u << 1,
    MGL_PLAN_DOMAIN_VERTEX_INPUT = 1u << 2,
    MGL_PLAN_DOMAIN_UNIFORM = 1u << 3,
    MGL_PLAN_DOMAIN_FIXED = 1u << 4,
    MGL_PLAN_DOMAIN_TEXTURE = 1u << 5,
    MGL_PLAN_DOMAIN_ALL = 0x3Fu
} MGLStateDomainBits;

typedef struct MGLBatchPlanStep {
    uint32_t batch_index;
    uint8_t path;          /* MGL_BATCH_SELECT_* */
    uint8_t restore;       /* MGLBatchRestoreKind */
    uint8_t domain_mask;   /* MGLStateDomainBits */
    uint16_t dirty_mask;   /* forced dirty from the caller */
    uint8_t flags;         /* reserved; must be 0 */
    uint8_t _pad[3];
    void *pipeline_state;  /* resolved MTLRenderPipelineState, executor fills */
} MGLBatchPlanStep;

typedef struct MGLBatchPlanInputs {
    uint8_t draw_defer_enabled;
    uint8_t disable_mdi;
    uint8_t icb_enable;  /* mgl_batch_icb_config().enable */
    uint8_t icb_disable; /* mgl_batch_icb_config().disable */
    /* Device capability, supplied by the caller (the planner stays pure):
     * macOS 10.14+ in production, a test knob in unit tests. */
    uint8_t icb_os_supported;
    uint8_t skip_enabled;
} MGLBatchPlanInputs;

typedef struct MGLBatchPlan {
    MGLBatchPlanStep *steps;       /* caller storage, filled by the planner */
    uint32_t step_count;
    uint8_t all_simple;            /* every step is DIRECT + RESTORE_NONE */
    uint8_t needs_replay_workspace; /* !all_simple */
} MGLBatchPlan;

/* Fill `steps[0..count)` and the plan summary.  Pure: reads the batches and
 * inputs, writes caller storage.  Returns 0 when count > step_capacity, when
 * arguments are missing, or when a batch cannot be classified (fail closed:
 * that batch is planned as a full legacy restore).
 *
 * ICB eligibility comes from the caller's icb_os_supported input and the
 * batch key's primitive_type — the planner itself never probes the device. */
int mglBatchPlanFlush(const MGLDrawBatch *batches, uint32_t count,
                      const MGLBatchPlanInputs *in,
                      MGLBatchPlanStep *steps, uint32_t step_capacity,
                      MGLBatchPlan *out);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_PLANNER_H */
