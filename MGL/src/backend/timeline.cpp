/* SPDX-License-Identifier: LGPL-3.0-only */
#include "timeline.h"
#include "mgl_metal.h"

#include <Block.h>
#include <dispatch/dispatch.h>
#include <atomic>
#include <new>

#if defined(__OBJC__)
#define MGL_TL_DISPATCH_RETAIN(x) ((void)(x))
#define MGL_TL_DISPATCH_RELEASE(x) ((void)(x))
#else
#define MGL_TL_DISPATCH_RETAIN(x) dispatch_retain(x)
#define MGL_TL_DISPATCH_RELEASE(x) dispatch_release(x)
#endif

struct MGLTimeline {
    MTL::SharedEvent* event = nullptr;
    MTL::SharedEventListener* listener = nullptr;
    dispatch_queue_t notify_queue = nullptr;
    std::atomic<uint64_t> next_signal_value{1};
    std::atomic<uint64_t> submitted_value{0};
    MGLTimelineKickFn kick_fn = nullptr;
    void* kick_user = nullptr;
};

MGLTimeline* mglTimelineCreate(void* mtl_device,
                               MGLTimelineKickFn kick_fn,
                               void* kick_user) {
    MTL::Device* device = static_cast<MTL::Device*>(mtl_device);
    if (!device) return nullptr;

    MTL::SharedEvent* event = device->newSharedEvent();
    if (!event) return nullptr;

    dispatch_queue_t q = dispatch_queue_create(
        "com.mgl.timeline.notify", DISPATCH_QUEUE_CONCURRENT);
    MTL::SharedEventListener* listener =
        q ? MTL::SharedEventListener::alloc()->init(q) : nullptr;
    if (!listener) {
        if (q) MGL_TL_DISPATCH_RELEASE(q);
        event->release();
        return nullptr;
    }

    auto* tl = new (std::nothrow) MGLTimeline();
    if (!tl) {
        listener->release();
        MGL_TL_DISPATCH_RELEASE(q);
        event->release();
        return nullptr;
    }
    tl->event = event;
    tl->listener = listener;
    tl->notify_queue = q;
    tl->kick_fn = kick_fn;
    tl->kick_user = kick_user;
    return tl;
}

void mglTimelineDestroy(MGLTimeline* tl) {
    if (!tl) return;
    if (tl->listener) {
        tl->listener->release();
        tl->listener = nullptr;
    }
    if (tl->notify_queue) {
        MGL_TL_DISPATCH_RELEASE(tl->notify_queue);
        tl->notify_queue = nullptr;
    }
    if (tl->event) {
        tl->event->release();
        tl->event = nullptr;
    }
    delete tl;
}

void mglTimelineSetKick(MGLTimeline* tl,
                        MGLTimelineKickFn kick_fn,
                        void* kick_user) {
    if (!tl) return;
    tl->kick_fn = kick_fn;
    tl->kick_user = kick_user;
}

MGLTimelineValue mglTimelineAllocValue(MGLTimeline* tl) {
    if (!tl) return 0u;
    return tl->next_signal_value.fetch_add(1u, std::memory_order_relaxed);
}

MGLTimelineValue mglTimelineCurrentValue(const MGLTimeline* tl) {
    if (!tl) return 0u;
    uint64_t next = tl->next_signal_value.load(std::memory_order_relaxed);
    return next > 0u ? (next - 1u) : 0u;
}

MGLTimelineValue mglTimelineCompletedValue(const MGLTimeline* tl) {
    if (!tl || !tl->event) return 0u;
    return tl->event->signaledValue();
}

void mglTimelineMarkSubmitted(MGLTimeline* tl, MGLTimelineValue val) {
    if (!tl || val == 0u) return;
    uint64_t cur = tl->submitted_value.load(std::memory_order_acquire);
    while (cur < val &&
           !tl->submitted_value.compare_exchange_weak(
               cur, val, std::memory_order_release, std::memory_order_acquire)) {
    }
}

bool mglTimelineEncodeSignal(MGLTimeline* tl,
                             void* mtl_command_buffer,
                             MGLTimelineValue val) {
    if (!tl || !tl->event || !mtl_command_buffer || val == 0u) return false;
    MTL::CommandBuffer* cb =
        static_cast<MTL::CommandBuffer*>(mtl_command_buffer);
    cb->encodeSignalEvent(tl->event, val);
    return true;
}

bool mglTimelineEncodeWait(MGLTimeline* tl,
                           void* mtl_command_buffer,
                           MGLTimelineValue val) {
    if (!tl || !tl->event || !mtl_command_buffer || val == 0u) return false;
    MTL::CommandBuffer* cb =
        static_cast<MTL::CommandBuffer*>(mtl_command_buffer);
    cb->encodeWait(tl->event, val);
    return true;
}

bool mglTimelinePoll(MGLTimeline* tl, MGLTimelineValue val) {
    if (!tl || !tl->event) return false;
    if (val == 0u) return true;
    if (tl->event->signaledValue() >= val) {
        return true;
    }
    if (val > tl->submitted_value.load(std::memory_order_acquire) && tl->kick_fn) {
        tl->kick_fn(tl->kick_user, val);
    }
    return tl->event->signaledValue() >= val;
}

bool mglTimelineWait(MGLTimeline* tl,
                     MGLTimelineValue val,
                     uint64_t timeout_ns) {
    if (!tl || !tl->event) return false;
    if (val == 0u) return true;
    if (mglTimelinePoll(tl, val)) {
        return true;
    }
    if (timeout_ns == 0u) {
        return false;
    }
    if (!tl->listener) {
        return mglTimelinePoll(tl, val);
    }

    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    if (!sem) return false;
    MGL_TL_DISPATCH_RETAIN(sem);
    MTL::SharedEventNotificationBlock stackHandler =
        ^(MTL::SharedEvent*, uint64_t) {
            dispatch_semaphore_signal(sem);
            MGL_TL_DISPATCH_RELEASE(sem);
        };
#ifdef __OBJC__
    MTL::SharedEventNotificationBlock block = [stackHandler copy];
#else
    MTL::SharedEventNotificationBlock block = Block_copy(stackHandler);
#endif
    if (!block) {
        MGL_TL_DISPATCH_RELEASE(sem);
        MGL_TL_DISPATCH_RELEASE(sem);
        return false;
    }
    tl->event->notifyListener(tl->listener, val, block);
#ifndef __OBJC__
    Block_release(block);
#endif

    dispatch_time_t deadline =
        (timeout_ns == UINT64_MAX)
            ? DISPATCH_TIME_FOREVER
            : dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(timeout_ns));
    const long rc = dispatch_semaphore_wait(sem, deadline);
    MGL_TL_DISPATCH_RELEASE(sem);
    return (rc == 0) || (tl->event->signaledValue() >= val);
}
