/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_HAZARD_TRACKER_H
#define MGL_BACKEND_HAZARD_TRACKER_H

#include "../abi/mgl_handles.h"
#include "../lowering/lower_packet.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLPassKind {
    MGL_PASS_NONE = 0,
    MGL_PASS_RENDER = 1,
    MGL_PASS_COMPUTE = 2,
    MGL_PASS_BLIT = 3,
} MGLPassKind;

typedef struct MGLHazardAction {
    bool        need_end_pass;
    bool        need_memory_barrier_buffers;
    bool        need_memory_barrier_textures;
    MGLPassKind target_pass_kind;
    uint32_t    new_pass_id;
} MGLHazardAction;

typedef struct MGLHazardTracker MGLHazardTracker;

MGLHazardTracker *mglHazardTrackerCreate(bool paranoid_mode);
void mglHazardTrackerDestroy(MGLHazardTracker *ht);

void mglHazardTrackerSetParanoid(MGLHazardTracker *ht, bool paranoid_mode);

/* Reset all per-CB tracking when a CommandBuffer is committed/rotated. */
void mglHazardTrackerBeginCommandBuffer(MGLHazardTracker *ht);

/* Notify tracker that the currently open pass was ended out-of-band (e.g.
 * before materializing/deferring a clear on an attached target). */
void mglHazardTrackerEndPass(MGLHazardTracker *ht);

/* Mark the currently open render pass as having a pre-pass feedback snapshot
 * so intra-pass barrier checks know it must split on glTextureBarrier(). */
void mglHazardTrackerNoteFeedbackPass(MGLHazardTracker *ht);

/* Evaluate hazards for `op` against active subresource states in the current CB,
 * update tracking state, and return the required pass split / barrier action. */
MGLHazardAction mglHazardTrackerPrepareOp(MGLHazardTracker *ht,
                                          const MGLLoweredOp *op);


#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_HAZARD_TRACKER_H */
