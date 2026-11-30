/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_V2_RUNTIME_H
#define MGL_BACKEND_V2_RUNTIME_H

#include "../abi/mgl_handles.h"
#include "../compiler/compile_service.h"
#include "encode_thread.h"
#include "executor.h"
#include "hazard_tracker.h"
#include "memory_pool.h"
#include "resource_table.h"
#include "retire_queue.h"
#include "timeline.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLV2RuntimeConfig {
    void                  *mtl_device; /* NULL for GPU-free dry-run tests */
    MGLTimeline           *shared_timeline; /* optional borrowed timeline (single SharedEvent) */
    uint64_t               ring_capacity_bytes;
    uint32_t               initial_resource_capacity;
    bool                   async_encode_thread;
    bool                   paranoid_hazard;
    uint32_t               compile_workers;
    const char            *compile_cache_dir;
    MGLCompileBackendFn    compile_backend_fn;
    void                  *compile_backend_user;
    MGLExecutorHooks       executor_hooks;
    MGLEncodeThreadHooks   encode_thread_hooks;
    /* Optional: make the resource table own a reference per registered object
     * so ids stay valid for packets encoded after the owner drops its ref. */
    MGLResourceRetainFn    resource_retain;
    MGLResourceReleaseFn   resource_release;
} MGLV2RuntimeConfig;

typedef struct MGLV2Runtime MGLV2Runtime;

MGLV2Runtime *mglV2RuntimeCreate(const MGLV2RuntimeConfig *cfg);
void mglV2RuntimeDestroy(MGLV2Runtime *rt);

uint64_t mglV2RuntimeSubmitChunk(MGLV2Runtime *rt,
                                 const MGLEncodeWorkItem *item);
void mglV2RuntimeKick(MGLV2Runtime *rt);
void mglV2RuntimeDrain(MGLV2Runtime *rt);

/* Reclaim completed upload ring slices and retired objects up to `completed`. */
void mglV2RuntimeReclaim(MGLV2Runtime *rt, MGLTimelineValue completed);

MGLResourceTable  *mglV2RuntimeResources(MGLV2Runtime *rt);
MGLHazardTracker  *mglV2RuntimeHazard(MGLV2Runtime *rt);
MGLRetireQueue    *mglV2RuntimeRetireQueue(MGLV2Runtime *rt);
MGLTimeline       *mglV2RuntimeTimeline(MGLV2Runtime *rt);
MGLMemoryPool     *mglV2RuntimeMemoryPool(MGLV2Runtime *rt);
MGLExecutor       *mglV2RuntimeExecutor(MGLV2Runtime *rt);
MGLEncodeThread   *mglV2RuntimeEncodeThread(MGLV2Runtime *rt);
MGLCompileService *mglV2RuntimeCompiler(MGLV2Runtime *rt);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_V2_RUNTIME_H */
