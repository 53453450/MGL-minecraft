/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_TIMELINE_H
#define MGL_BACKEND_TIMELINE_H

#include "../abi/mgl_handles.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLTimeline MGLTimeline;
typedef void (*MGLTimelineKickFn)(void *user, MGLTimelineValue target_value);

MGLTimeline *mglTimelineCreate(void *mtl_device,
                               MGLTimelineKickFn kick_fn,
                               void *kick_user);
void mglTimelineDestroy(MGLTimeline *tl);

void mglTimelineSetKick(MGLTimeline *tl,
                        MGLTimelineKickFn kick_fn,
                        void *kick_user);

/* Allocate the next monotonically increasing timeline value (App/Encode thread). */
MGLTimelineValue mglTimelineAllocValue(MGLTimeline *tl);
MGLTimelineValue mglTimelineCurrentValue(const MGLTimeline *tl);
MGLTimelineValue mglTimelineCompletedValue(const MGLTimeline *tl);

void mglTimelineMarkSubmitted(MGLTimeline *tl, MGLTimelineValue val);

/* Encode signal on a Metal command buffer (Encode thread). */
bool mglTimelineEncodeSignal(MGLTimeline *tl,
                             void *mtl_command_buffer,
                             MGLTimelineValue val);

/* Encode a GPU-side wait on a Metal command buffer (zero CPU stall). */
bool mglTimelineEncodeWait(MGLTimeline *tl,
                           void *mtl_command_buffer,
                           MGLTimelineValue val);

/* Non-blocking check; invokes kick_fn if val > submitted_value. */
bool mglTimelinePoll(MGLTimeline *tl, MGLTimelineValue val);

/* Blocking wait (up to timeout_ns; UINT64_MAX = wait forever).
 * Allowed ONLY inside sync-point whitelist functions (G-sync). */
bool mglTimelineWait(MGLTimeline *tl,
                     MGLTimelineValue val,
                     uint64_t timeout_ns);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_TIMELINE_H */
