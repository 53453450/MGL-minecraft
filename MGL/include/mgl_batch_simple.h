/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_simple.h — P0 design freeze of the "simple batch" predicate.
 *
 * A simple batch is the only kind the first cut may encode without the
 * replay workspace (no full GLMState copy, no mglCoreActivateReplayState).
 * The rule is a pure function over draw flags and the selected path so it can
 * be unit-tested before the flush entry changes:
 *
 *   simple  ⇔  defer enabled
 *           ∧  not GL_PATCHES / TES
 *           ∧  no GS expansion
 *           ∧  no gl_DrawID (uses_shader_draw_params)
 *           ∧  not emulated-MSAA immediate
 *           ∧  not VS-only XFB immediate
 *           ∧  path == MGL_BATCH_SELECT_DIRECT
 *
 * The first cut deliberately keeps STREAM_MERGE / MDI / ICB out of simple;
 * they migrate onto the same op stream later.  Do not add heuristics such as
 * "looks clean enough" here.
 */

#ifndef MGL_BATCH_SIMPLE_H
#define MGL_BATCH_SIMPLE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBatchSimpleInputs {
    uint8_t draw_defer_enabled;      /* !MGL_DISABLE_DRAW_DEFER */
    uint8_t is_patches;              /* GL_PATCHES / TES in play */
    uint8_t has_geometry_shader;     /* GS expansion in play */
    uint8_t uses_shader_draw_params; /* gl_DrawID path */
    uint8_t ms_immediate;            /* emulated-MS plane target */
    uint8_t xfb_immediate;           /* VS-only transform feedback */
    uint8_t path;                    /* MGL_BATCH_SELECT_* */
} MGLBatchSimpleInputs;

/* 1 when the batch may take the op-stream flush path, 0 otherwise.
 * NULL is never simple.  Unknown path values are never simple. */
int mglBatchIsSimple(const MGLBatchSimpleInputs *in);

/* Workspace-free fully-culled check for the op-stream path: the same
 * inputs the legacy check phase feeds mglDrawModeIsFullyCulled — GL
 * cull-face enable, the GL cull-face mode enum, and the first draw
 * command's GL mode.  Pure; the caller supplies the batch's recorded
 * path_cull_face / path_cull_face_mode / commands[0].mode. */
int mglBatchSimpleFullyCulled(int cull_face_enabled,
                              uint32_t cull_face_mode, uint64_t gl_mode);

/* Workspace-free batch gate — the renderer-independent head of
 * mglBatchFlushWsFreeBatchEligibleEx: the batch must carry a live op
 * stream.  Host-path draws (expansion, cull-distance) ride the same
 * stream through the issue_expansion_draw hook; the all-ws-free flush
 * excludes them separately for lack of a fallback workspace.
 * Pass-match / PSO / bind preflight stay renderer-side. */
typedef struct MGLBatchWsFreeInputs {
    uint8_t ops_eligible;         /* batch->ops_eligible */
    uint8_t has_ops;              /* batch->ops.ops != NULL */
    uint32_t ops_count;           /* batch->ops.count */
} MGLBatchWsFreeInputs;

/* 1 when the batch's recorded state is sufficient for the
 * workspace-free issue path.  NULL is never eligible. */
int mglBatchWsFreeShapeOk(const MGLBatchWsFreeInputs *in);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_SIMPLE_H */
