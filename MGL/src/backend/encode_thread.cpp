/* SPDX-License-Identifier: LGPL-3.0-only */
#include "encode_thread.h"
#include "spsc_ring.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <new>
#include <thread>

struct MGLEncodeThread {
    MGLExecutor         *exec = nullptr;
    bool                 async_enabled = true;
    MGLEncodeThreadHooks hooks{};

    MGLSpscRing<MGLEncodeWorkItem, 64u> ring;

    std::atomic<bool>     stop_flag{false};
    std::atomic<uint64_t> kick_req{0};
    std::atomic<uint64_t> kick_done{0};
    std::atomic<uint64_t> drain_flush_req{0};
    std::atomic<uint64_t> drain_flush_done{0};
    std::atomic<uint64_t> submitted_seq{0};
    std::atomic<uint64_t> encoded_seq{0};
    std::atomic<uint64_t> completed_seq{0};
    std::atomic<uint64_t> encoded_ring_cursor{0};
    std::atomic<uint64_t> kicks{0};
    std::atomic<uint64_t> commits{0};
    std::atomic<uint64_t> backpressure_waits{0};
    std::atomic<bool>     worker_sleeping{false};
    std::atomic<uint32_t> drain_waiters{0};

    std::mutex              wake_mutex;
    std::condition_variable wake_cv;
    std::mutex              done_mutex;
    std::condition_variable done_cv;

    void notifyWorkerIfSleeping() {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (worker_sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(wake_mutex);
            wake_cv.notify_one();
        }
    }

    void notifyDrainWaiters() {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (drain_waiters.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(done_mutex);
            done_cv.notify_all();
        }
    }

    std::thread worker;
    void       *active_cb = nullptr;
    bool        cb_open = false;

    void openCbIfNeeded() {
        if (cb_open) return;
        active_cb = hooks.begin_command_buffer
            ? hooks.begin_command_buffer(hooks.user)
            : nullptr;
        mglExecutorBeginCommandBuffer(exec, active_cb);
        cb_open = true;
    }

    void flushPendingClearsForDrain() {
        if (mglExecutorHasPendingClears(exec)) {
            openCbIfNeeded();
            mglExecutorFlushPendingClears(exec);
        }
    }

    void commitCbIfOpen() {
        if (!cb_open) return;
        mglExecutorEndCommandBuffer(exec);
        if (hooks.commit_command_buffer) {
            hooks.commit_command_buffer(hooks.user, active_cb);
        }
        active_cb = nullptr;
        cb_open = false;
        commits.fetch_add(1u, std::memory_order_relaxed);
    }

    void processOne(const MGLEncodeWorkItem& item) {
        if (item.packet_count > 0 && item.packets) {
            bool resolved_idle = false;
            if (!cb_open && hooks.resolve_idle_fence_ticket &&
                !mglExecutorHasPendingClears(exec)) {
                constexpr uint64_t kFenceTicketBit = 1ull << 63;
                bool all_tickets = true;
                for (uint32_t i = 0u; i < item.packet_count; ++i) {
                    if (item.packets[i].kind != MGL_PKT_SIGNAL ||
                        (item.packets[i].u.signal.timeline_value & kFenceTicketBit) == 0u) {
                        all_tickets = false;
                        break;
                    }
                }
                if (all_tickets) {
                    resolved_idle = true;
                    for (uint32_t i = 0u; i < item.packet_count; ++i) {
                        if (!hooks.resolve_idle_fence_ticket(
                                hooks.user, item.packets[i].u.signal.timeline_value)) {
                            resolved_idle = false;
                            break;
                        }
                    }
                }
            }
            if (!resolved_idle) {
                openCbIfNeeded();
                mglExecutorExecutePackets(exec,
                                          item.packets,
                                          item.packet_count,
                                          item.payload_base,
                                          item.payload_size,
                                          item.lookup_fn,
                                          item.block_store);
            }
        }
        if (item.upload_ring_cursor > 0u) {
            uint64_t cur = encoded_ring_cursor.load(std::memory_order_relaxed);
            if (item.upload_ring_cursor > cur) {
                encoded_ring_cursor.store(item.upload_ring_cursor, std::memory_order_release);
            }
        }
        const bool chunk_ends_present =
            (item.packet_count > 0u && item.packets != nullptr &&
             item.packets[item.packet_count - 1u].kind == MGL_PKT_PRESENT);
        encoded_seq.store(item.seq, std::memory_order_release);
        if (item.commit_after || chunk_ends_present) {
            commitCbIfOpen();
        }
        if (item.release_fn) {
            item.release_fn(item.chunk_handle, item.release_user);
        }
        completed_seq.store(item.seq, std::memory_order_release);
    }

    void workerLoop() {
        while (true) {
            MGLEncodeWorkItem item{};
            bool did_work = false;
            /* Sample drain_flush_req and kick_req before draining the ring: any
             * work item pushed before mglEncodeThreadDrain() bumped them is
             * guaranteed to be popped and encoded before pending clears flush
             * and commitCbIfOpen() publishes kick_done. */
            const uint64_t cur_drain_flush = drain_flush_req.load(std::memory_order_acquire);
            const uint64_t cur_kick = kick_req.load(std::memory_order_acquire);
            while (ring.tryPop(item)) {
                did_work = true;
                processOne(item);
            }
            if (cur_drain_flush > drain_flush_done.load(std::memory_order_relaxed)) {
                flushPendingClearsForDrain();
                drain_flush_done.store(cur_drain_flush, std::memory_order_release);
                did_work = true;
            }
            if (cur_kick > kick_done.load(std::memory_order_relaxed)) {
                commitCbIfOpen();
                kick_done.store(cur_kick, std::memory_order_release);
                did_work = true;
            }
            if (did_work) {
                notifyDrainWaiters();
                continue;
            }
            if (stop_flag.load(std::memory_order_acquire) && ring.empty()) {
                commitCbIfOpen();
                notifyDrainWaiters();
                break;
            }
            worker_sleeping.store(true, std::memory_order_seq_cst);
            /* Full fence prevents ARMv8.3 STLR -> LDAPR Store-Load reordering
             * against ring.empty()'s acquire loads, closing the lost-wakeup window. */
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (!ring.empty() ||
                kick_req.load(std::memory_order_seq_cst) >
                    kick_done.load(std::memory_order_relaxed) ||
                stop_flag.load(std::memory_order_seq_cst)) {
                worker_sleeping.store(false, std::memory_order_relaxed);
                continue;
            }
            std::unique_lock<std::mutex> lk(wake_mutex);
            wake_cv.wait(lk, [this]() {
                return !ring.empty() ||
                       kick_req.load(std::memory_order_acquire) >
                           kick_done.load(std::memory_order_relaxed) ||
                       stop_flag.load(std::memory_order_acquire);
            });
            worker_sleeping.store(false, std::memory_order_relaxed);
        }
    }
};

MGLEncodeThread* mglEncodeThreadCreate(MGLExecutor* exec,
                                       bool async_enabled,
                                       const MGLEncodeThreadHooks* hooks) {
    if (!exec) return nullptr;
    auto* et = new (std::nothrow) MGLEncodeThread();
    if (!et) return nullptr;
    et->exec = exec;
    et->async_enabled = async_enabled;
    if (hooks) et->hooks = *hooks;
    if (async_enabled) {
        et->worker = std::thread(&MGLEncodeThread::workerLoop, et);
    }
    return et;
}

void mglEncodeThreadDestroy(MGLEncodeThread* et) {
    if (!et) return;
    if (et->async_enabled) {
        mglEncodeThreadDrain(et);
        et->stop_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(et->wake_mutex);
            et->wake_cv.notify_one();
        }
        if (et->worker.joinable()) {
            et->worker.join();
        }
    } else {
        et->commitCbIfOpen();
    }
    delete et;
}

uint64_t mglEncodeThreadSubmit(MGLEncodeThread* et,
                               const MGLEncodeWorkItem* item) {
    if (!et || !item) return 0u;
    MGLEncodeWorkItem copy = *item;
    const uint64_t seq = et->submitted_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    copy.seq = seq;

    if (!et->async_enabled) {
        et->processOne(copy);
        return seq;
    }

    while (!et->ring.tryPush(copy)) {
        et->backpressure_waits.fetch_add(1u, std::memory_order_relaxed);
        et->notifyWorkerIfSleeping();
        std::this_thread::yield();
    }
    et->notifyWorkerIfSleeping();
    return seq;
}

void mglEncodeThreadKick(MGLEncodeThread* et) {
    if (!et) return;
    et->kicks.fetch_add(1u, std::memory_order_relaxed);
    if (!et->async_enabled) {
        et->commitCbIfOpen();
        return;
    }
    et->kick_req.fetch_add(1u, std::memory_order_seq_cst);
    et->notifyWorkerIfSleeping();
}

void mglEncodeThreadDrain(MGLEncodeThread* et) {
    if (!et) return;
    if (!et->async_enabled) {
        et->flushPendingClearsForDrain();
        et->commitCbIfOpen();
        return;
    }
    const uint64_t target = et->submitted_seq.load(std::memory_order_acquire);
    et->drain_flush_req.fetch_add(1u, std::memory_order_seq_cst);
    const uint64_t target_kick = et->kick_req.fetch_add(1u, std::memory_order_seq_cst) + 1u;
    et->notifyWorkerIfSleeping();
    et->drain_waiters.fetch_add(1u, std::memory_order_seq_cst);
    if (et->completed_seq.load(std::memory_order_seq_cst) < target ||
        et->kick_done.load(std::memory_order_seq_cst) < target_kick) {
        std::unique_lock<std::mutex> lk(et->done_mutex);
        et->done_cv.wait(lk, [et, target, target_kick]() {
            return et->completed_seq.load(std::memory_order_acquire) >= target &&
                   et->kick_done.load(std::memory_order_acquire) >= target_kick;
        });
    }
    et->drain_waiters.fetch_sub(1u, std::memory_order_relaxed);
}

MGLEncodeThreadStats mglEncodeThreadGetStats(const MGLEncodeThread* et) {
    MGLEncodeThreadStats st{};
    if (!et) return st;
    st.chunks_submitted = et->submitted_seq.load(std::memory_order_acquire);
    st.chunks_encoded = et->encoded_seq.load(std::memory_order_acquire);
    st.chunks_completed = et->completed_seq.load(std::memory_order_acquire);
    st.encoded_ring_cursor = et->encoded_ring_cursor.load(std::memory_order_acquire);
    st.kicks = et->kicks.load(std::memory_order_relaxed);
    st.commits = et->commits.load(std::memory_order_relaxed);
    st.backpressure_waits = et->backpressure_waits.load(std::memory_order_relaxed);
    return st;
}
