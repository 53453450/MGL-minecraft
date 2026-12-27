/* SPDX-License-Identifier: LGPL-3.0-only */
#include "resource_table.h"

#include <atomic>
#include <mutex>
#include <new>
#include <vector>

namespace {

constexpr uint32_t kPageShift = 10u;
constexpr uint32_t kPageSize = 1u << kPageShift;
constexpr uint32_t kPageMask = kPageSize - 1u;
constexpr uint32_t kMaxSlots = 1u << MGL_RESOURCE_INDEX_BITS;
constexpr uint32_t kMaxPages = kMaxSlots >> kPageShift;

struct Slot {
    /* (gen << 1) | in_use; published with release on alloc/free so readers
     * observe consistent metadata and reject stale generations lock-free. */
    std::atomic<uint32_t> gen_live{1u << 1};
    std::atomic<void*> mtl_object{nullptr};
    std::atomic<void*> alias_root{nullptr};
    MGLBackendResource res = {};
};

struct Page {
    Slot slots[kPageSize];
};

}  // namespace

struct MGLResourceTable {
    mutable std::mutex mutex; /* guards mutations (alloc/replace/free/drain) */
    std::atomic<Page*> pages[kMaxPages];
    uint32_t next_index = 1u; /* slot 0 reserved as invalid */
    std::vector<uint32_t> free_list;
    std::atomic<uint32_t> live_count{0u};
    std::atomic<uint64_t> replace_epoch{0u};
    MGLResourceRetainFn retain_fn = nullptr;
    MGLResourceReleaseFn release_fn = nullptr;
    MGLResourceAliasRootFn alias_root_fn = nullptr;
    /* Objects replaced/freed while packets may still be queued.  Released by
     * mglResourceTableDrainDeferred() once the encoder has caught up. */
    std::vector<void*> deferred;

    MGLResourceTable() {
        for (uint32_t i = 0u; i < kMaxPages; ++i) {
            pages[i].store(nullptr, std::memory_order_relaxed);
        }
    }

    Slot* ensureSlotLocked(uint32_t idx) {
        const uint32_t page_idx = idx >> kPageShift;
        if (page_idx >= kMaxPages) return nullptr;
        Page* page = pages[page_idx].load(std::memory_order_relaxed);
        if (!page) {
            page = new (std::nothrow) Page();
            if (!page) return nullptr;
            pages[page_idx].store(page, std::memory_order_release);
        }
        return &page->slots[idx & kPageMask];
    }

    Slot* findSlotAcquire(uint32_t idx) const {
        if (idx == 0u || idx >= kMaxSlots) return nullptr;
        Page* page = pages[idx >> kPageShift].load(std::memory_order_acquire);
        if (!page) return nullptr;
        return &page->slots[idx & kPageMask];
    }
};

MGLResourceTable* mglResourceTableCreate(uint32_t initial_capacity) {
    (void)initial_capacity;
    auto* table = new (std::nothrow) MGLResourceTable();
    if (!table) return nullptr;
    if (!table->ensureSlotLocked(0u)) {
        delete table;
        return nullptr;
    }
    return table;
}

void mglResourceTableSetOwnership(MGLResourceTable* table,
                                  MGLResourceRetainFn retain_fn,
                                  MGLResourceReleaseFn release_fn) {
    if (!table) return;
    std::lock_guard<std::mutex> lock(table->mutex);
    table->retain_fn = retain_fn;
    table->release_fn = release_fn;
}

void mglResourceTableSetAliasRootFn(MGLResourceTable* table,
                                    MGLResourceAliasRootFn alias_root_fn) {
    if (!table) return;
    std::lock_guard<std::mutex> lock(table->mutex);
    table->alias_root_fn = alias_root_fn;
}

void mglResourceTableDrainDeferred(MGLResourceTable* table) {
    if (!table) return;
    std::vector<void*> pending;
    MGLResourceReleaseFn release_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(table->mutex);
        pending.swap(table->deferred);
        release_fn = table->release_fn;
    }
    if (release_fn) {
        for (void* object : pending) release_fn(object);
    }
}

void mglResourceTableDestroy(MGLResourceTable* table) {
    if (!table) return;
    std::vector<void*> owned;
    MGLResourceReleaseFn release_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(table->mutex);
        release_fn = table->release_fn;
        for (uint32_t p = 0u; p < kMaxPages; ++p) {
            Page* page = table->pages[p].load(std::memory_order_relaxed);
            if (!page) continue;
            const uint32_t start = (p == 0u) ? 1u : 0u;
            for (uint32_t i = start; i < kPageSize; ++i) {
                Slot& s = page->slots[i];
                const uint32_t gl = s.gen_live.load(std::memory_order_relaxed);
                if ((gl & 1u) != 0u && s.res.mtl_object) {
                    owned.push_back(s.res.mtl_object);
                }
            }
            delete page;
            table->pages[p].store(nullptr, std::memory_order_relaxed);
        }
        owned.insert(owned.end(), table->deferred.begin(), table->deferred.end());
        table->deferred.clear();
        table->free_list.clear();
        table->live_count.store(0u, std::memory_order_relaxed);
    }
    /* Release outside the lock: ObjC dealloc can re-enter other subsystems. */
    if (release_fn) {
        for (void* object : owned) release_fn(object);
    }
    delete table;
}

MGLResourceId mglResourceTableAlloc(MGLResourceTable* table,
                                    MGLResourceKind kind,
                                    void* mtl_object,
                                    uint64_t size_bytes,
                                    bool pin_shared) {
    if (!table || kind == MGL_RES_NONE) {
        return MGL_RESOURCE_ID_INVALID;
    }
    std::lock_guard<std::mutex> lock(table->mutex);
    uint32_t idx = 0u;
    if (!table->free_list.empty()) {
        idx = table->free_list.back();
        table->free_list.pop_back();
    } else {
        if (table->next_index >= kMaxSlots) {
            return MGL_RESOURCE_ID_INVALID;
        }
        idx = table->next_index++;
    }
    Slot* s = table->ensureSlotLocked(idx);
    if (!s) {
        if (idx + 1u == table->next_index) {
            table->next_index--;
        } else {
            table->free_list.push_back(idx);
        }
        return MGL_RESOURCE_ID_INVALID;
    }
    void* retained = (mtl_object && table->retain_fn)
                         ? table->retain_fn(mtl_object)
                         : mtl_object;
    void* root = (kind == MGL_RES_TEXTURE && retained)
                     ? (table->alias_root_fn ? table->alias_root_fn(retained) : retained)
                     : nullptr;
    const uint32_t gen = s->gen_live.load(std::memory_order_relaxed) >> 1;
    s->res.kind = kind;
    s->res.mtl_object = retained;
    s->res.size_bytes = size_bytes;
    s->res.last_used_timeline = 0u;
    s->res.pin_shared = pin_shared;
    s->mtl_object.store(retained, std::memory_order_relaxed);
    s->alias_root.store(root, std::memory_order_relaxed);
    s->gen_live.store((gen << 1) | 1u, std::memory_order_release);
    table->live_count.fetch_add(1u, std::memory_order_relaxed);
    return mglResourceIdMake(idx, gen);
}

MGLBackendResource* mglResourceTableGet(MGLResourceTable* table,
                                        MGLResourceId id) {
    if (!table || id == MGL_RESOURCE_ID_INVALID) return nullptr;
    const uint32_t idx = mglResourceIdIndex(id);
    const uint32_t gen = mglResourceIdGen(id);
    Slot* s = table->findSlotAcquire(idx);
    if (!s) return nullptr;
    if (s->gen_live.load(std::memory_order_acquire) != ((gen << 1) | 1u)) {
        return nullptr;
    }
    return &s->res;
}

void* mglResourceTableGetObject(const MGLResourceTable* table,
                                MGLResourceId id) {
    if (!table || id == MGL_RESOURCE_ID_INVALID) return nullptr;
    const uint32_t idx = mglResourceIdIndex(id);
    const uint32_t gen = mglResourceIdGen(id);
    const Slot* s = table->findSlotAcquire(idx);
    if (!s) return nullptr;
    const uint32_t expected = (gen << 1) | 1u;
    if (s->gen_live.load(std::memory_order_acquire) != expected) {
        return nullptr;
    }
    void* obj = s->mtl_object.load(std::memory_order_acquire);
    if (s->gen_live.load(std::memory_order_acquire) != expected) {
        return nullptr;
    }
    return obj;
}

void* mglResourceTableGetAliasRoot(const MGLResourceTable* table,
                                   MGLResourceId id) {
    if (!table || id == MGL_RESOURCE_ID_INVALID) return nullptr;
    const uint32_t idx = mglResourceIdIndex(id);
    const uint32_t gen = mglResourceIdGen(id);
    const Slot* s = table->findSlotAcquire(idx);
    if (!s) return nullptr;
    const uint32_t expected = (gen << 1) | 1u;
    if (s->gen_live.load(std::memory_order_acquire) != expected) {
        return nullptr;
    }
    void* root = s->alias_root.load(std::memory_order_acquire);
    if (s->gen_live.load(std::memory_order_acquire) != expected) {
        return nullptr;
    }
    return root;
}

uint64_t mglResourceTableReplaceEpoch(const MGLResourceTable* table) {
    if (!table) return 0u;
    return table->replace_epoch.load(std::memory_order_acquire);
}

bool mglResourceTableReplaceObject(MGLResourceTable* table,
                                   MGLResourceId id,
                                   void* new_mtl_object,
                                   uint64_t new_size_bytes,
                                   void** old_mtl_object_out,
                                   MGLTimelineValue* old_timeline_out) {
    if (old_mtl_object_out) *old_mtl_object_out = nullptr;
    if (old_timeline_out) *old_timeline_out = 0u;
    if (!table || id == MGL_RESOURCE_ID_INVALID) return false;
    std::lock_guard<std::mutex> lock(table->mutex);
    const uint32_t idx = mglResourceIdIndex(id);
    const uint32_t gen = mglResourceIdGen(id);
    if (idx == 0u || idx >= table->next_index) return false;
    Slot* s = table->findSlotAcquire(idx);
    if (!s) return false;
    if (s->gen_live.load(std::memory_order_relaxed) != ((gen << 1) | 1u)) {
        return false;
    }
    if (old_timeline_out) *old_timeline_out = s->res.last_used_timeline;
    if (s->res.mtl_object == new_mtl_object && s->res.size_bytes == new_size_bytes) {
        return true;
    }
    void* replaced_object = s->res.mtl_object;
    if (!table->release_fn && old_mtl_object_out) {
        *old_mtl_object_out = replaced_object;
    }
    void* retained = (new_mtl_object && table->retain_fn)
                         ? table->retain_fn(new_mtl_object)
                         : new_mtl_object;
    void* root = (s->res.kind == MGL_RES_TEXTURE && retained)
                     ? (table->alias_root_fn ? table->alias_root_fn(retained) : retained)
                     : nullptr;
    s->res.mtl_object = retained;
    s->res.size_bytes = new_size_bytes;
    s->res.last_used_timeline = 0u;
    s->alias_root.store(root, std::memory_order_release);
    s->mtl_object.store(retained, std::memory_order_release);
    table->replace_epoch.fetch_add(1u, std::memory_order_release);
    if (replaced_object && table->release_fn) {
        /* Keep the outgoing object alive: packets queued before this swap
         * may still dereference it while encoding.  Released by the next
         * drain, after the encoder has caught up. */
        table->deferred.push_back(replaced_object);
    }
    return true;
}

bool mglResourceTableFree(MGLResourceTable* table,
                          MGLResourceId id,
                          void** old_mtl_object_out,
                          MGLTimelineValue* old_timeline_out) {
    if (old_mtl_object_out) *old_mtl_object_out = nullptr;
    if (old_timeline_out) *old_timeline_out = 0u;
    if (!table || id == MGL_RESOURCE_ID_INVALID) return false;
    std::lock_guard<std::mutex> lock(table->mutex);
    const uint32_t idx = mglResourceIdIndex(id);
    const uint32_t gen = mglResourceIdGen(id);
    if (idx == 0u || idx >= table->next_index) return false;
    Slot* s = table->findSlotAcquire(idx);
    if (!s) return false;
    if (s->gen_live.load(std::memory_order_relaxed) != ((gen << 1) | 1u)) {
        return false;
    }
    if (old_timeline_out) *old_timeline_out = s->res.last_used_timeline;
    void* freed_object = s->res.mtl_object;
    if (!table->release_fn && old_mtl_object_out) {
        *old_mtl_object_out = freed_object;
    }
    uint32_t next_gen = (gen + 1u) & MGL_RESOURCE_GEN_MASK;
    if (next_gen == 0u) next_gen = 1u;
    /* Invalidate generation before clearing mtl_object so lock-free readers
     * reject this handle before/during slot retirement. */
    s->gen_live.store(next_gen << 1, std::memory_order_release);
    s->alias_root.store(nullptr, std::memory_order_release);
    s->mtl_object.store(nullptr, std::memory_order_release);
    s->res = {};
    table->free_list.push_back(idx);
    table->live_count.fetch_sub(1u, std::memory_order_relaxed);
    if (freed_object && table->release_fn) {
        table->deferred.push_back(freed_object);
    }
    return true;
}

bool mglResourceTableFreeImmediate(MGLResourceTable* table,
                                   MGLResourceId id) {
    if (!table || id == MGL_RESOURCE_ID_INVALID) return false;
    void* freed_object = nullptr;
    MGLResourceReleaseFn release_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(table->mutex);
        const uint32_t idx = mglResourceIdIndex(id);
        const uint32_t gen = mglResourceIdGen(id);
        if (idx == 0u || idx >= table->next_index) return false;
        Slot* s = table->findSlotAcquire(idx);
        if (!s) return false;
        if (s->gen_live.load(std::memory_order_relaxed) != ((gen << 1) | 1u)) {
            return false;
        }
        freed_object = s->res.mtl_object;
        release_fn = table->release_fn;
        uint32_t next_gen = (gen + 1u) & MGL_RESOURCE_GEN_MASK;
        if (next_gen == 0u) next_gen = 1u;
        s->gen_live.store(next_gen << 1, std::memory_order_release);
        s->alias_root.store(nullptr, std::memory_order_release);
        s->mtl_object.store(nullptr, std::memory_order_release);
        s->res = {};
        table->free_list.push_back(idx);
        table->live_count.fetch_sub(1u, std::memory_order_relaxed);
    }
    if (freed_object && release_fn) {
        release_fn(freed_object);
    }
    return true;
}

uint32_t mglResourceTableLiveCount(const MGLResourceTable* table) {
    if (!table) return 0u;
    return table->live_count.load(std::memory_order_acquire);
}
