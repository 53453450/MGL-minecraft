/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_RUNTIME_H
#define MGL_BACKEND_RUNTIME_H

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

typedef struct MGLRuntimeConfig {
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
    MGLResourceAliasRootFn resource_alias_root;
} MGLRuntimeConfig;

typedef struct MGLRuntime MGLRuntime;

MGLRuntime *mglRuntimeCreate(const MGLRuntimeConfig *cfg);
void mglRuntimeDestroy(MGLRuntime *rt);

uint64_t mglRuntimeSubmitChunk(MGLRuntime *rt,
                                 const MGLEncodeWorkItem *item);
void mglRuntimeKick(MGLRuntime *rt);
void mglRuntimeDrain(MGLRuntime *rt);

/* Reclaim completed upload ring slices and retired objects up to `completed`. */
void mglRuntimeReclaim(MGLRuntime *rt, MGLTimelineValue completed);

MGLResourceTable  *mglRuntimeResources(MGLRuntime *rt);
MGLHazardTracker  *mglRuntimeHazard(MGLRuntime *rt);
MGLTimeline       *mglRuntimeTimeline(MGLRuntime *rt);
MGLMemoryPool     *mglRuntimeMemoryPool(MGLRuntime *rt);
MGLExecutor       *mglRuntimeExecutor(MGLRuntime *rt);
MGLEncodeThread   *mglRuntimeEncodeThread(MGLRuntime *rt);
MGLCompileService *mglRuntimeCompiler(MGLRuntime *rt);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_RUNTIME_H */
