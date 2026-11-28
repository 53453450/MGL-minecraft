/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_simple.h — pure batch-level predicates (no GL/Metal deps).
 */

#ifndef MGL_BATCH_SIMPLE_H
#define MGL_BATCH_SIMPLE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fully-culled check for the op-stream path: the same inputs the host check
 * phase feeds mglDrawModeIsFullyCulled — GL cull-face enable, the GL
 * cull-face mode enum, and the first draw command's GL mode.  Pure; the
 * caller supplies the batch's recorded path_cull_face / path_cull_face_mode /
 * commands[0].mode. */
int mglBatchSimpleFullyCulled(int cull_face_enabled,
                              uint32_t cull_face_mode, uint64_t gl_mode);

/* Op-stream batch shape gate — the renderer-independent head of
 * mglBatchOpStreamEligible: the batch must carry a live op stream.
 * Pass-match / PSO / bind preflight stay renderer-side. */
typedef struct MGLBatchOpStreamShapeInputs {
    uint8_t ops_eligible;         /* batch->ops_eligible */
    uint8_t has_ops;              /* batch->ops.ops != NULL */
    uint32_t ops_count;           /* batch->ops.count */
} MGLBatchOpStreamShapeInputs;

/* 1 when the batch's recorded op stream is valid for native op-stream issue.
 * NULL is never eligible. */
int mglBatchOpStreamShapeOk(const MGLBatchOpStreamShapeInputs *in);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_SIMPLE_H */
