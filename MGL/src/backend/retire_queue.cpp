/* SPDX-License-Identifier: LGPL-3.0-only */
#include "retire_queue.h"

#include <deque>
#include <mutex>
#include <new>

namespace {

struct RetireEntry {
    MGLTimelineValue timeline;
    void* obj;
    MGLRetireReleaseFn release_fn;
    void* user;
};

}  // namespace

struct MGLRetireQueue {
    std::mutex mutex;
    std::deque<RetireEntry> entries;
};

MGLRetireQueue* mglRetireQueueCreate(void) {
    return new (std::nothrow) MGLRetireQueue();
}

void mglRetireQueueDestroy(MGLRetireQueue* rq) {
    if (!rq) return;
    mglRetireQueueDrainAll(rq);
    delete rq;
}

void mglRetireQueuePush(MGLRetireQueue* rq,
                        MGLTimelineValue retire_after,
                        void* obj,
                        MGLRetireReleaseFn release_fn,
                        void* user) {
    if (!rq || !release_fn) return;
    std::lock_guard<std::mutex> lock(rq->mutex);
    rq->entries.push_back(RetireEntry{retire_after, obj, release_fn, user});
}

size_t mglRetireQueueDrainCompleted(MGLRetireQueue* rq, const MGLTimeline* tl) {
    if (!rq || !tl) return 0u;
    const MGLTimelineValue completed = mglTimelineCompletedValue(tl);
    std::deque<RetireEntry> ready;
    {
        std::lock_guard<std::mutex> lock(rq->mutex);
        auto it = rq->entries.begin();
        while (it != rq->entries.end()) {
            if (it->timeline <= completed) {
                ready.push_back(*it);
                it = rq->entries.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const auto& e : ready) {
        e.release_fn(e.obj, e.user);
    }
    return ready.size();
}

void mglRetireQueueDrainAll(MGLRetireQueue* rq) {
    if (!rq) return;
    std::deque<RetireEntry> all;
    {
        std::lock_guard<std::mutex> lock(rq->mutex);
        all.swap(rq->entries);
    }
    for (const auto& e : all) {
        e.release_fn(e.obj, e.user);
    }
}

size_t mglRetireQueuePendingCount(const MGLRetireQueue* rq) {
    if (!rq) return 0u;
    std::lock_guard<std::mutex> lock(const_cast<MGLRetireQueue*>(rq)->mutex);
    return rq->entries.size();
}
