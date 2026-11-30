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
};

MGLResourceTable* mglResourceTableCreate(uint32_t initial_capacity) {
    (void)initial_capacity;
    auto* table = new (std::nothrow) MGLResourceTable();
    if (!table) return nullptr;
    table->slots.emplace_back(); /* slot 0 = invalid */
    return table;
}

void mglResourceTableDestroy(MGLResourceTable* table) {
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
    s.res.mtl_object = mtl_object;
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
    if (old_mtl_object_out) *old_mtl_object_out = nullptr;
    if (old_timeline_out) *old_timeline_out = 0u;
    if (!table || id == MGL_RESOURCE_ID_INVALID) return false;
    std::lock_guard<std::mutex> lock(table->mutex);
    const uint32_t idx = mglResourceIdIndex(id);
    const uint32_t gen = mglResourceIdGen(id);
    if (idx == 0u || idx >= table->slots.size()) return false;
    Slot& s = table->slots[idx];
    if (!s.in_use || s.gen != gen) return false;
    if (old_mtl_object_out) *old_mtl_object_out = s.res.mtl_object;
    if (old_timeline_out) *old_timeline_out = s.res.last_used_timeline;
    s.res.mtl_object = new_mtl_object;
    s.res.size_bytes = new_size_bytes;
    s.res.last_used_timeline = 0u;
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
    if (idx == 0u || idx >= table->slots.size()) return false;
    Slot& s = table->slots[idx];
    if (!s.in_use || s.gen != gen) return false;
    if (old_mtl_object_out) *old_mtl_object_out = s.res.mtl_object;
    if (old_timeline_out) *old_timeline_out = s.res.last_used_timeline;
    s.in_use = false;
    s.res = {};
    s.gen = (s.gen + 1u) & MGL_RESOURCE_GEN_MASK;
    if (s.gen == 0u) s.gen = 1u;
    table->free_list.push_back(idx);
    table->live_count--;
    return true;
}

uint32_t mglResourceTableLiveCount(const MGLResourceTable* table) {
    if (!table) return 0u;
    std::lock_guard<std::mutex> lock(table->mutex);
    return table->live_count;
}
