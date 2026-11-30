/* SPDX-License-Identifier: LGPL-3.0-only */
#include "v2_runtime.h"

#include <new>

namespace {

void runtimeKickFromTimeline(void* user, MGLTimelineValue /*target_value*/) {
    auto* rt = static_cast<MGLV2Runtime*>(user);
    if (rt) {
        mglV2RuntimeKick(rt);
    }
}

}  // namespace

struct MGLV2Runtime {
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

MGLV2Runtime* mglV2RuntimeCreate(const MGLV2RuntimeConfig* cfg) {
    MGLV2RuntimeConfig defaults{};
    if (cfg) defaults = *cfg;

    auto* rt = new (std::nothrow) MGLV2Runtime();
    if (!rt) return nullptr;

    rt->resources = mglResourceTableCreate(
        defaults.initial_resource_capacity ? defaults.initial_resource_capacity : 1024u);
    mglResourceTableSetOwnership(rt->resources, defaults.resource_retain,
                                 defaults.resource_release);
    rt->hazard = mglHazardTrackerCreate(defaults.paranoid_hazard);
    rt->retire_queue = mglRetireQueueCreate();
#ifndef MGL_V2_RUNTIME_DRY_RUN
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
        mglV2RuntimeDestroy(rt);
        return nullptr;
    }
    return rt;
}

void mglV2RuntimeDestroy(MGLV2Runtime* rt) {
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
#ifndef MGL_V2_RUNTIME_DRY_RUN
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

uint64_t mglV2RuntimeSubmitChunk(MGLV2Runtime* rt,
                                 const MGLEncodeWorkItem* item) {
    if (!rt || !rt->encode_thread || !item) return 0u;
    return mglEncodeThreadSubmit(rt->encode_thread, item);
}

void mglV2RuntimeKick(MGLV2Runtime* rt) {
    if (!rt || !rt->encode_thread) return;
    mglEncodeThreadKick(rt->encode_thread);
}

void mglV2RuntimeDrain(MGLV2Runtime* rt) {
    if (!rt || !rt->encode_thread) return;
    mglEncodeThreadDrain(rt->encode_thread);
    /* Every queued packet is encoded by now, and the encoders hold their own
     * references, so objects retired while packets were pending can go. */
    if (rt->resources) {
        mglResourceTableDrainDeferred(rt->resources);
    }
}

void mglV2RuntimeReclaim(MGLV2Runtime* rt, MGLTimelineValue completed) {
    if (!rt) return;
    if (rt->memory_pool) {
        mglMemoryPoolReclaim(rt->memory_pool, completed);
    }
    if (rt->retire_queue && rt->timeline) {
        mglRetireQueueDrainCompleted(rt->retire_queue, rt->timeline);
    }
}

MGLResourceTable* mglV2RuntimeResources(MGLV2Runtime* rt) {
    return rt ? rt->resources : nullptr;
}
MGLHazardTracker* mglV2RuntimeHazard(MGLV2Runtime* rt) {
    return rt ? rt->hazard : nullptr;
}
MGLRetireQueue* mglV2RuntimeRetireQueue(MGLV2Runtime* rt) {
    return rt ? rt->retire_queue : nullptr;
}
MGLTimeline* mglV2RuntimeTimeline(MGLV2Runtime* rt) {
    return rt ? rt->timeline : nullptr;
}
MGLMemoryPool* mglV2RuntimeMemoryPool(MGLV2Runtime* rt) {
    return rt ? rt->memory_pool : nullptr;
}
MGLExecutor* mglV2RuntimeExecutor(MGLV2Runtime* rt) {
    return rt ? rt->executor : nullptr;
}
MGLEncodeThread* mglV2RuntimeEncodeThread(MGLV2Runtime* rt) {
    return rt ? rt->encode_thread : nullptr;
}
MGLCompileService* mglV2RuntimeCompiler(MGLV2Runtime* rt) {
    return rt ? rt->compiler : nullptr;
}
