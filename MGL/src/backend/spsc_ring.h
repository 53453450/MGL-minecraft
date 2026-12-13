/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_SPSC_RING_H
#define MGL_BACKEND_SPSC_RING_H

#include <atomic>
#include <cstddef>
#include <cstdint>

/* Lock-free single-producer single-consumer ring buffer with cache-line
 * padding between producer head and consumer tail to avoid false sharing. */
template <typename T, size_t Capacity>
class MGLSpscRing {
    static_assert((Capacity & (Capacity - 1u)) == 0u && Capacity >= 2u,
                  "MGLSpscRing Capacity must be a power of two >= 2");

public:
    MGLSpscRing() = default;

    bool tryPush(const T& item) {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = (head + 1u) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) {
            return false; /* full */
        }
        slots_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool tryPop(T& out) {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false; /* empty */
        }
        out = slots_[tail];
        tail_.store((tail + 1u) & kMask, std::memory_order_release);
        return true;
    }

    bool empty() const {
        return tail_.load(std::memory_order_acquire) ==
               head_.load(std::memory_order_acquire);
    }

    size_t approxSize() const {
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t t = tail_.load(std::memory_order_acquire);
        return (h - t) & kMask;
    }

    static constexpr size_t maxItems() { return Capacity - 1u; }

private:
    static constexpr size_t kMask = Capacity - 1u;

    alignas(128) std::atomic<size_t> head_{0};
    alignas(128) std::atomic<size_t> tail_{0};
    alignas(128) T slots_[Capacity]{};
};

#endif /* MGL_BACKEND_SPSC_RING_H */
