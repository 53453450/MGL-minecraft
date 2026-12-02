/* SPDX-License-Identifier: LGPL-3.0-only */
#include "resource_table.h"

#include <deque>
#include <mutex>
#include <new>
#include <vector>

namespace {

struct Slot {
    uint32_t gen = 1u;
    bool in_use = false;
    MGLBackendResource res = {};
};

}  // namespace

struct MGLResourceTable {
    mutable std::mutex mutex;
    std::deque<Slot> slots; /* slot 0 reserved as invalid; deque preserves pointers on growth */
    std::vector<uint32_t> free_list;
    uint32_t live_count = 0u;
    MGLResourceRetainFn retain_fn = nullptr;
    MGLResourceReleaseFn release_fn = nullptr;
    /* Objects replaced/freed while packets may still be queued.  Released by
     * mglResourceTableDrainDeferred() once the encoder has caught up. */
    std::vector<void*> deferred;
};

MGLResourceTable* mglResourceTableCreate(uint32_t initial_capacity) {
    (void)initial_capacity;
    auto* table = new (std::nothrow) MGLResourceTable();
    if (!table) return nullptr;
    table->slots.emplace_back(); /* slot 0 = invalid */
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

void mglResourceTableDrainDeferred(MGLResourceTable* table) {
    if (!table) return;
    std::vector<void*> pending;
    {
        std::lock_guard<std::mutex> lock(table->mutex);
        pending.swap(table->deferred);
    }
    if (table->release_fn) {
        for (void* object : pending) table->release_fn(object);
    }
}

void mglResourceTableDestroy(MGLResourceTable* table) {
    if (!table) return;
    std::vector<void*> owned;
    {
        std::lock_guard<std::mutex> lock(table->mutex);
        for (size_t i = 1u; i < table->slots.size(); ++i) {
            Slot& s = table->slots[i];
            if (s.in_use && s.res.mtl_object) owned.push_back(s.res.mtl_object);
        }
        owned.insert(owned.end(), table->deferred.begin(), table->deferred.end());
        table->deferred.clear();
        table->slots.clear();
        table->free_list.clear();
    }
    /* Release outside the lock: ObjC dealloc can re-enter other subsystems. */
    if (table->release_fn) {
        for (void* object : owned) table->release_fn(object);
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
        if (table->slots.size() >= (1u << MGL_RESOURCE_INDEX_BITS)) {
            return MGL_RESOURCE_ID_INVALID;
        }
        idx = static_cast<uint32_t>(table->slots.size());
        table->slots.emplace_back();
    }
    Slot& s = table->slots[idx];
    s.in_use = true;
    s.res.kind = kind;
    s.res.mtl_object = (mtl_object && table->retain_fn)
                           ? table->retain_fn(mtl_object)
                           : mtl_object;
    s.res.size_bytes = size_bytes;
    s.res.last_used_timeline = 0u;
    s.res.pin_shared = pin_shared;
    table->live_count++;
    return mglResourceIdMake(idx, s.gen);
}

MGLBackendResource* mglResourceTableGet(MGLResourceTable* table,
                                        MGLResourceId id) {
    if (!table || id == MGL_RESOURCE_ID_INVALID) return nullptr;
    std::lock_guard<std::mutex> lock(table->mutex);
    const uint32_t idx = mglResourceIdIndex(id);
    const uint32_t gen = mglResourceIdGen(id);
    if (idx == 0u || idx >= table->slots.size()) return nullptr;
    Slot& s = table->slots[idx];
    if (!s.in_use || s.gen != gen) return nullptr;
    return &s.res;
}

const MGLBackendResource* mglResourceTableGetConst(const MGLResourceTable* table,
                                                   MGLResourceId id) {
    return mglResourceTableGet(const_cast<MGLResourceTable*>(table), id);
}

bool mglResourceTableReplaceObject(MGLResourceTable* table,
                                   MGLResourceId id,
                                   void* new_mtl_object,
                                   uint64_t new_size_bytes,
                                   void** old_mtl_object_out,
                                   MGLTimelineValue* old_timeline_out) {
    /* Owning mode: the outgoing object is parked in the deferred list because
     * packets queued before this swap may still dereference it while encoding;
     * it is released by the next mglResourceTableDrainDeferred(). */
    if (old_mtl_object_out) *old_mtl_object_out = nullptr;
    if (old_timeline_out) *old_timeline_out = 0u;
    if (!table || id == MGL_RESOURCE_ID_INVALID) return false;
    void* replaced_object = nullptr;
    bool replaced = false;
    {
        std::lock_guard<std::mutex> lock(table->mutex);
        const uint32_t idx = mglResourceIdIndex(id);
        const uint32_t gen = mglResourceIdGen(id);
        if (idx == 0u || idx >= table->slots.size()) return false;
        Slot& s = table->slots[idx];
        if (!s.in_use || s.gen != gen) return false;
        if (old_timeline_out) *old_timeline_out = s.res.last_used_timeline;
        if (s.res.mtl_object == new_mtl_object && s.res.size_bytes == new_size_bytes) {
            return true;
        }
        replaced_object = s.res.mtl_object;
        if (!table->release_fn && old_mtl_object_out) {
            /* Borrowed mode: report the object so the owner can retire it. */
            *old_mtl_object_out = replaced_object;
        }
        s.res.mtl_object = (new_mtl_object && table->retain_fn)
                               ? table->retain_fn(new_mtl_object)
                               : new_mtl_object;
        s.res.size_bytes = new_size_bytes;
        s.res.last_used_timeline = 0u;
        if (replaced_object && table->release_fn) {
            /* Keep the outgoing object alive: packets queued before this swap
             * may still dereference it while encoding.  Released by the next
             * drain, after the encoder has caught up. */
            table->deferred.push_back(replaced_object);
        }
        replaced = true;
    }
    return replaced;
}

bool mglResourceTableFree(MGLResourceTable* table,
                          MGLResourceId id,
                          void** old_mtl_object_out,
                          MGLTimelineValue* old_timeline_out) {
    /* Same ownership rule as ReplaceObject: the table drops its reference. */
    if (old_mtl_object_out) *old_mtl_object_out = nullptr;
    if (old_timeline_out) *old_timeline_out = 0u;
    if (!table || id == MGL_RESOURCE_ID_INVALID) return false;
    void* freed_object = nullptr;
    bool freed = false;
    {
        std::lock_guard<std::mutex> lock(table->mutex);
        const uint32_t idx = mglResourceIdIndex(id);
        const uint32_t gen = mglResourceIdGen(id);
        if (idx == 0u || idx >= table->slots.size()) return false;
        Slot& s = table->slots[idx];
        if (!s.in_use || s.gen != gen) return false;
        if (old_timeline_out) *old_timeline_out = s.res.last_used_timeline;
        freed_object = s.res.mtl_object;
        if (!table->release_fn && old_mtl_object_out) {
            *old_mtl_object_out = freed_object;
        }
        s.in_use = false;
        s.res = {};
        s.gen = (s.gen + 1u) & MGL_RESOURCE_GEN_MASK;
        if (s.gen == 0u) s.gen = 1u;
        table->free_list.push_back(idx);
        table->live_count--;
        if (freed_object && table->release_fn) {
            table->deferred.push_back(freed_object);
        }
        freed = true;
    }
    return freed;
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
        if (idx == 0u || idx >= table->slots.size()) return false;
        Slot& s = table->slots[idx];
        if (!s.in_use || s.gen != gen) return false;
        freed_object = s.res.mtl_object;
        release_fn = table->release_fn;
        s.in_use = false;
        s.res = {};
        s.gen = (s.gen + 1u) & MGL_RESOURCE_GEN_MASK;
        if (s.gen == 0u) s.gen = 1u;
        table->free_list.push_back(idx);
        table->live_count--;
    }
    if (freed_object && release_fn) {
        release_fn(freed_object);
    }
    return true;
}

uint32_t mglResourceTableLiveCount(const MGLResourceTable* table) {
    if (!table) return 0u;
    std::lock_guard<std::mutex> lock(table->mutex);
    return table->live_count;
}
