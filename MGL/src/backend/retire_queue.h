/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_RETIRE_QUEUE_H
#define MGL_BACKEND_RETIRE_QUEUE_H

#include "../abi/mgl_handles.h"
#include "timeline.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLRetireQueue MGLRetireQueue;
typedef void (*MGLRetireReleaseFn)(void *obj, void *user);

MGLRetireQueue *mglRetireQueueCreate(void);
void mglRetireQueueDestroy(MGLRetireQueue *rq);

void mglRetireQueuePush(MGLRetireQueue *rq,
                        MGLTimelineValue retire_after,
                        void *obj,
                        MGLRetireReleaseFn release_fn,
                        void *user);

size_t mglRetireQueueDrainCompleted(MGLRetireQueue *rq, const MGLTimeline *tl);
void mglRetireQueueDrainAll(MGLRetireQueue *rq);
size_t mglRetireQueuePendingCount(const MGLRetireQueue *rq);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_RETIRE_QUEUE_H */
