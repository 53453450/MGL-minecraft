/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_runtime.h"

#include <new>

namespace {

void runtimeKickFromTimeline(void* user, MGLTimelineValue /*target_value*/) {
    auto* rt = static_cast<MGLRuntime*>(user);
    if (rt) {
        mglRuntimeKick(rt);
    }
}

}  // namespace

struct MGLRuntime {
    MGLResourceTable  *resources = nullptr;
    MGLHazardTracker  *hazard = nullptr;
    MGLRetireQueue    *retire_queue = nullptr;
    MGLTimeline       *timeline = nullptr;
    bool               owns_timeline = false;
    MGLMemoryPool     *memory_pool = nullptr;
    MGLExecutor       *executor = nullptr;
    MGLEncodeThread   *encode_thread = nullptr;
    MGLCompileService *compiler = nullptr;
};

MGLRuntime* mglRuntimeCreate(const MGLRuntimeConfig* cfg) {
    MGLRuntimeConfig defaults{};
    if (cfg) defaults = *cfg;

    auto* rt = new (std::nothrow) MGLRuntime();
    if (!rt) return nullptr;

    rt->resources = mglResourceTableCreate(
        defaults.initial_resource_capacity ? defaults.initial_resource_capacity : 1024u);
    mglResourceTableSetOwnership(rt->resources, defaults.resource_retain,
                                 defaults.resource_release);
    mglResourceTableSetAliasRootFn(rt->resources, defaults.resource_alias_root);
    rt->hazard = mglHazardTrackerCreate(defaults.paranoid_hazard);
    rt->retire_queue = mglRetireQueueCreate();
#ifndef MGL_RUNTIME_DRY_RUN
    if (defaults.shared_timeline) {
        rt->timeline = defaults.shared_timeline;
        rt->owns_timeline = false;
    } else if (defaults.mtl_device) {
        rt->timeline = mglTimelineCreate(defaults.mtl_device,
                                         &runtimeKickFromTimeline, rt);
        rt->owns_timeline = (rt->timeline != nullptr);
    }
#else
    (void)&runtimeKickFromTimeline;
#endif
    rt->memory_pool = mglMemoryPoolCreate(defaults.mtl_device,
                                          defaults.ring_capacity_bytes,
                                          rt->retire_queue);
    rt->executor = mglExecutorCreate(rt->resources, rt->hazard,
                                     rt->memory_pool, rt->timeline,
                                     &defaults.executor_hooks);
    rt->encode_thread = mglEncodeThreadCreate(rt->executor,
                                              defaults.async_encode_thread,
                                              &defaults.encode_thread_hooks);
    if (defaults.compile_backend_fn || defaults.compile_workers > 0u) {
        rt->compiler = mglCompileServiceCreate(defaults.compile_workers,
                                               defaults.compile_cache_dir,
                                               defaults.compile_backend_fn,
                                               defaults.compile_backend_user);
    }

    if (!rt->resources || !rt->hazard || !rt->retire_queue ||
        !rt->memory_pool || !rt->executor || !rt->encode_thread) {
        mglRuntimeDestroy(rt);
        return nullptr;
    }
    return rt;
}

void mglRuntimeDestroy(MGLRuntime* rt) {
    if (!rt) return;
    /* Teardown in strict reverse dependency order: stop workers first, then
     * drain retire queue and free tables/pools. */
    if (rt->encode_thread) {
        mglEncodeThreadDestroy(rt->encode_thread);
        rt->encode_thread = nullptr;
    }
    if (rt->compiler) {
        mglCompileServiceDestroy(rt->compiler);
        rt->compiler = nullptr;
    }
    if (rt->executor) {
        mglExecutorDestroy(rt->executor);
        rt->executor = nullptr;
    }
    if (rt->memory_pool) {
        mglMemoryPoolDestroy(rt->memory_pool);
        rt->memory_pool = nullptr;
    }
    if (rt->retire_queue) {
        mglRetireQueueDestroy(rt->retire_queue);
        rt->retire_queue = nullptr;
    }
#ifndef MGL_RUNTIME_DRY_RUN
    if (rt->timeline && rt->owns_timeline) {
        mglTimelineDestroy(rt->timeline);
    }
    rt->timeline = nullptr;
    rt->owns_timeline = false;
#endif
    if (rt->hazard) {
        mglHazardTrackerDestroy(rt->hazard);
        rt->hazard = nullptr;
    }
    if (rt->resources) {
        mglResourceTableDestroy(rt->resources);
        rt->resources = nullptr;
    }
    delete rt;
}

uint64_t mglRuntimeSubmitChunk(MGLRuntime* rt,
                                 const MGLEncodeWorkItem* item) {
    if (!rt || !rt->encode_thread || !item) return 0u;
    return mglEncodeThreadSubmit(rt->encode_thread, item);
}

void mglRuntimeKick(MGLRuntime* rt) {
    if (!rt || !rt->encode_thread) return;
    mglEncodeThreadKick(rt->encode_thread);
}

void mglRuntimeDrain(MGLRuntime* rt) {
    if (!rt || !rt->encode_thread) return;
    mglEncodeThreadDrain(rt->encode_thread);
    /* Every queued packet is encoded by now, and the encoders hold their own
     * references, so objects retired while packets were pending can go. */
    if (rt->resources) {
        mglResourceTableDrainDeferred(rt->resources);
    }
}

void mglRuntimeReclaim(MGLRuntime* rt, MGLTimelineValue completed) {
    if (!rt) return;
    if (rt->memory_pool) {
        mglMemoryPoolReclaim(rt->memory_pool, completed);
    }
    if (rt->retire_queue && rt->timeline) {
        mglRetireQueueDrainCompleted(rt->retire_queue, rt->timeline);
    }
}

MGLResourceTable* mglRuntimeResources(MGLRuntime* rt) {
    return rt ? rt->resources : nullptr;
}
MGLHazardTracker* mglRuntimeHazard(MGLRuntime* rt) {
    return rt ? rt->hazard : nullptr;
}
MGLTimeline* mglRuntimeTimeline(MGLRuntime* rt) {
    return rt ? rt->timeline : nullptr;
}
MGLMemoryPool* mglRuntimeMemoryPool(MGLRuntime* rt) {
    return rt ? rt->memory_pool : nullptr;
}
MGLExecutor* mglRuntimeExecutor(MGLRuntime* rt) {
    return rt ? rt->executor : nullptr;
}
MGLEncodeThread* mglRuntimeEncodeThread(MGLRuntime* rt) {
    return rt ? rt->encode_thread : nullptr;
}
MGLCompileService* mglRuntimeCompiler(MGLRuntime* rt) {
    return rt ? rt->compiler : nullptr;
}
