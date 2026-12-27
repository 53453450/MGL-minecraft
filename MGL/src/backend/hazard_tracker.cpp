/* SPDX-License-Identifier: LGPL-3.0-only */
#include "hazard_tracker.h"

#include <cstdlib>
#include <cstring>
#include <new>

namespace {

struct SubresourceState {
    uint32_t last_write_pass_id = 0u;
    uint32_t last_write_access = 0u;
    uint32_t last_write_barrier_gen = 0u;
    uint32_t last_read_pass_id = 0u;
    uint32_t last_read_access = 0u;
};

struct FlatEntry {
    uint32_t gen; /* matches cb_gen when occupied */
    MGLResourceId res_id;
    uint32_t mip;
    uint32_t layer;
    SubresourceState state;
};

inline uint64_t hashSubresource(MGLResourceId res_id, uint32_t mip, uint32_t layer) {
    uint64_t h = static_cast<uint64_t>(res_id) * 1099511628211ull;
    h ^= (static_cast<uint64_t>(mip) << 32) | layer;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h;
}

constexpr uint32_t kWriteMask =
    MGL_ACCESS_WRITE_RT | MGL_ACCESS_WRITE_DS |
    MGL_ACCESS_WRITE_STORAGE | MGL_ACCESS_BLIT_WRITE;

constexpr uint32_t kReadMask =
    MGL_ACCESS_READ_VS | MGL_ACCESS_READ_FS | MGL_ACCESS_READ_CS |
    MGL_ACCESS_BLIT_READ | MGL_ACCESS_INDIRECT_READ;

MGLPassKind passKindForOp(MGLLoweredOpKind kind) {
    switch (kind) {
    case MGL_OP_RENDER_DRAW:
    case MGL_OP_RENDER_DRAW_INDEXED:
    case MGL_OP_RENDER_MULTI_DRAW:
    case MGL_OP_RENDER_MULTI_DRAW_INDEXED:
    case MGL_OP_RENDER_DRAW_INDIRECT:
    case MGL_OP_RENDER_MESH_GS:
    case MGL_OP_RENDER_TESS:
    case MGL_OP_RENDER_CLEAR:
        return MGL_PASS_RENDER;
    case MGL_OP_COMPUTE_DISPATCH:
    case MGL_OP_COMPUTE_DISPATCH_INDIRECT:
        return MGL_PASS_COMPUTE;
    case MGL_OP_BLIT_COPY_BUFFER:
    case MGL_OP_BLIT_COPY_IMAGE:
    case MGL_OP_BLIT_UPDATE_TEXTURE:
    case MGL_OP_BLIT_GENERATE_MIPMAPS:
    case MGL_OP_BLIT_FRAMEBUFFER:
        return MGL_PASS_BLIT;
    default:
        return MGL_PASS_NONE;
    }
}

constexpr uint32_t kInitialTableCapacity = 256u;

}  // namespace

struct MGLHazardTracker {
    bool paranoid = false;
    MGLPassKind current_pass_kind = MGL_PASS_NONE;
    uint32_t current_pass_id = 0u;
    MGLBlockId current_fb_block = MGL_BLOCK_ID_INVALID;
    bool current_pass_has_storage_write = false;
    bool current_pass_has_feedback_read = false;
    bool current_pass_has_dispatch = false;
    uint32_t compute_barrier_satisfied_mask = 0u;
    uint32_t barrier_gen = 1u;

    FlatEntry* entries = nullptr;
    uint32_t capacity = 0u; /* always power of 2 */
    uint32_t count = 0u;
    uint32_t cb_gen = 1u;

    ~MGLHazardTracker() {
        std::free(entries);
    }

    bool ensureCapacity(uint32_t needed) {
        if (capacity > 0u && (static_cast<uint64_t>(needed) * 10u) < (static_cast<uint64_t>(capacity) * 7u)) {
            return true;
        }
        uint32_t new_cap = capacity ? capacity * 2u : kInitialTableCapacity;
        while ((static_cast<uint64_t>(needed) * 10u) >= (static_cast<uint64_t>(new_cap) * 7u)) {
            if (new_cap >= (1u << 28)) return false;
            new_cap *= 2u;
        }
        auto* next = static_cast<FlatEntry*>(std::calloc(new_cap, sizeof(FlatEntry)));
        if (!next) return false;
        const uint32_t mask = new_cap - 1u;
        for (uint32_t i = 0u; i < capacity; ++i) {
            if (entries[i].gen != cb_gen) continue;
            uint32_t slot = static_cast<uint32_t>(
                hashSubresource(entries[i].res_id, entries[i].mip, entries[i].layer)) & mask;
            while (next[slot].gen == cb_gen) {
                slot = (slot + 1u) & mask;
            }
            next[slot] = entries[i];
        }
        std::free(entries);
        entries = next;
        capacity = new_cap;
        return true;
    }

    uint32_t findOrInsertSlot(MGLResourceId res_id, uint32_t mip, uint32_t layer, bool* existed) {
        const uint32_t mask = capacity - 1u;
        uint32_t slot = static_cast<uint32_t>(hashSubresource(res_id, mip, layer)) & mask;
        while (entries[slot].gen == cb_gen) {
            if (entries[slot].res_id == res_id &&
                entries[slot].mip == mip &&
                entries[slot].layer == layer) {
                *existed = true;
                return slot;
            }
            slot = (slot + 1u) & mask;
        }
        entries[slot].gen = cb_gen;
        entries[slot].res_id = res_id;
        entries[slot].mip = mip;
        entries[slot].layer = layer;
        entries[slot].state = {};
        ++count;
        *existed = false;
        return slot;
    }
};

MGLHazardTracker* mglHazardTrackerCreate(bool paranoid_mode) {
    auto* ht = new (std::nothrow) MGLHazardTracker();
    if (!ht) return nullptr;
    ht->paranoid = paranoid_mode;
    if (!ht->ensureCapacity(1u)) {
        delete ht;
        return nullptr;
    }
    return ht;
}

void mglHazardTrackerDestroy(MGLHazardTracker* ht) {
    delete ht;
}

void mglHazardTrackerSetParanoid(MGLHazardTracker* ht, bool paranoid_mode) {
    if (ht) ht->paranoid = paranoid_mode;
}

void mglHazardTrackerBeginCommandBuffer(MGLHazardTracker* ht) {
    if (!ht) return;
    ht->current_pass_kind = MGL_PASS_NONE;
    ht->current_pass_id = 0u;
    ht->current_fb_block = MGL_BLOCK_ID_INVALID;
    ht->current_pass_has_storage_write = false;
    ht->current_pass_has_feedback_read = false;
    ht->current_pass_has_dispatch = false;
    ht->compute_barrier_satisfied_mask = 0u;
    ht->barrier_gen = 1u;
    ht->count = 0u;
    ht->cb_gen++;
    if (ht->cb_gen == 0u) {
        if (ht->entries && ht->capacity > 0u) {
            std::memset(ht->entries, 0, ht->capacity * sizeof(FlatEntry));
        }
        ht->cb_gen = 1u;
    }
}

void mglHazardTrackerEndPass(MGLHazardTracker* ht) {
    if (!ht) return;
    ht->current_pass_kind = MGL_PASS_NONE;
    ht->current_fb_block = MGL_BLOCK_ID_INVALID;
    ht->current_pass_has_storage_write = false;
    ht->current_pass_has_feedback_read = false;
    ht->current_pass_has_dispatch = false;
    ht->compute_barrier_satisfied_mask = 0u;
}

void mglHazardTrackerNoteFeedbackPass(MGLHazardTracker* ht) {
    if (ht && ht->current_pass_kind == MGL_PASS_RENDER) {
        ht->current_pass_has_feedback_read = true;
    }
}

MGLHazardAction mglHazardTrackerPrepareOp(MGLHazardTracker* ht,
                                          const MGLLoweredOp* op) {
    return mglHazardTrackerPrepareOpEx(ht, op, false);
}

MGLHazardAction mglHazardTrackerPrepareOpEx(MGLHazardTracker* ht,
                                            const MGLLoweredOp* op,
                                            bool fb_compatible) {
    MGLHazardAction action = {};
    if (!ht || !op) return action;

    if (op->kind == MGL_OP_MEMORY_BARRIER) {
        action.target_pass_kind = ht->current_pass_kind;
        action.new_pass_id = ht->current_pass_id;
        if (ht->current_pass_kind == MGL_PASS_RENDER) {
            /* Inside a TBDR RenderPass, only storage writes (imageStore/SSBO/
             * atomic) or explicit GL_FRAMEBUFFER_BARRIER_BIT (bit 2) require a
             * render-pass split. Vertex/buffer-update barriers after CPU/blit
             * uploads are already ordered by Metal's encoder boundaries. */
            const uint32_t bits = op->arg0 ? op->arg0 : 3u;
            if (ht->current_pass_has_storage_write ||
                ht->current_pass_has_feedback_read ||
                ((bits & 4u) != 0u) || ht->paranoid) {
                action.need_memory_barrier_buffers = (bits & 1u) != 0u;
                action.need_memory_barrier_textures = (bits & (2u | 4u)) != 0u;
            }
        } else if (ht->current_pass_kind == MGL_PASS_COMPUTE) {
            const uint32_t bits = op->arg0 ? op->arg0 : 3u;
            if (ht->current_pass_has_dispatch || ht->paranoid) {
                const uint32_t want = bits & 3u;
                const uint32_t needed = ht->paranoid
                    ? want : (want & ~ht->compute_barrier_satisfied_mask);
                action.need_memory_barrier_buffers = (needed & 1u) != 0u;
                action.need_memory_barrier_textures = (needed & 2u) != 0u;
                ht->compute_barrier_satisfied_mask |= needed;
                if ((ht->compute_barrier_satisfied_mask & 3u) == 3u) {
                    if (++ht->barrier_gen == 0u) ht->barrier_gen = 1u;
                }
            }
        }
        return action;
    }
    if (op->kind == MGL_OP_QUERY_BEGIN || op->kind == MGL_OP_QUERY_END ||
        op->kind == MGL_OP_QUERY_COUNTER || op->kind == MGL_OP_XFB_CONTROL) {
        action.target_pass_kind = ht->current_pass_kind;
        action.new_pass_id = ht->current_pass_id;
        return action;
    }

    const MGLPassKind target = passKindForOp(op->kind);
    action.target_pass_kind = target;

    if (target == MGL_PASS_NONE) {
        /* SIGNAL / PRESENT end any active encoder. */
        if (ht->current_pass_kind != MGL_PASS_NONE) {
            action.need_end_pass = true;
            ht->current_pass_kind = MGL_PASS_NONE;
            ht->current_fb_block = MGL_BLOCK_ID_INVALID;
            ht->current_pass_has_storage_write = false;
            ht->current_pass_has_feedback_read = false;
            ht->current_pass_has_dispatch = false;
            ht->compute_barrier_satisfied_mask = 0u;
        }
        action.new_pass_id = ht->current_pass_id;
        return action;
    }

    bool need_split = false;
    uint8_t split_reason = MGL_HZ_SPLIT_NONE;
    if (ht->current_pass_kind != MGL_PASS_NONE &&
        ht->current_pass_kind != target) {
        need_split = true;
        split_reason = MGL_HZ_SPLIT_KIND;
    }
    if (target == MGL_PASS_RENDER && ht->current_pass_kind == MGL_PASS_RENDER) {
        const MGLBlockId fb_blk = op->sv.blk[MGL_BLK_FRAMEBUFFER];
        if (fb_blk != ht->current_fb_block && !fb_compatible) {
            need_split = true;
            if (split_reason == MGL_HZ_SPLIT_NONE) split_reason = MGL_HZ_SPLIT_FB;
        }
        /* glClear is a load action. An open pass already loaded, so the
         * clear has to start a new pass or it never reaches the texture. */
        if (op->kind == MGL_OP_RENDER_CLEAR) {
            need_split = true;
            split_reason = MGL_HZ_SPLIT_CLEAR;
        }
    }
    if (ht->paranoid && ht->current_pass_kind != MGL_PASS_NONE) {
        need_split = true;
        if (split_reason == MGL_HZ_SPLIT_NONE) split_reason = MGL_HZ_SPLIT_PARANOID;
        action.need_memory_barrier_buffers = true;
        action.need_memory_barrier_textures = true;
    }

    const uint32_t usage_count =
        op->usage_count <= MGL_LOWERED_MAX_USAGES ? op->usage_count : MGL_LOWERED_MAX_USAGES;
    uint32_t slots[MGL_LOWERED_MAX_USAGES];
    const bool table_ready = (usage_count > 0u) && ht->ensureCapacity(ht->count + usage_count);

    if (table_ready) {
        for (uint32_t i = 0u; i < usage_count; ++i) {
            const MGLResourceUsage& u = op->usages[i];
            bool existed = false;
            const uint32_t slot = ht->findOrInsertSlot(u.res_id, u.mip, u.layer, &existed);
            slots[i] = slot;
            if (!existed) continue;
            const SubresourceState& st = ht->entries[slot].state;

            const bool op_reads = (u.access_mask & kReadMask) != 0u;
            const bool op_writes = (u.access_mask & kWriteMask) != 0u;
            const bool op_writes_rt_ds =
                (u.access_mask & (MGL_ACCESS_WRITE_RT | MGL_ACCESS_WRITE_DS)) != 0u;
            const bool op_writes_storage =
                (u.access_mask & MGL_ACCESS_WRITE_STORAGE) != 0u;
            const bool already_feedback_in_pass =
                target == MGL_PASS_RENDER &&
                ht->current_pass_kind == MGL_PASS_RENDER &&
                !need_split &&
                op_reads && op_writes_rt_ds && !op_writes_storage &&
                st.last_write_pass_id == ht->current_pass_id &&
                st.last_read_pass_id == ht->current_pass_id &&
                ht->current_pass_id != 0u &&
                ((st.last_write_access & MGL_ACCESS_WRITE_STORAGE) == 0u);

            /* RAW hazard within the same pass */
            if (op_reads && st.last_write_pass_id == ht->current_pass_id &&
                ht->current_pass_id != 0u &&
                ht->current_pass_kind != MGL_PASS_NONE) {
                if ((st.last_write_access & (MGL_ACCESS_WRITE_RT | MGL_ACCESS_WRITE_DS)) != 0u) {
                    /* Render target write -> texture read requires a RenderPass split,
                     * unless consecutive self-feedback draws share the pre-pass snapshot. */
                    if (!already_feedback_in_pass) {
                        need_split = true;
                        split_reason = MGL_HZ_SPLIT_HAZARD;
                    }
                } else if (!need_split &&
                           (st.last_write_access & MGL_ACCESS_WRITE_STORAGE) != 0u &&
                           st.last_write_barrier_gen == ht->barrier_gen) {
                    action.need_memory_barrier_buffers = true;
                    action.need_memory_barrier_textures = true;
                }
            }
            /* WAR / WAW hazard: reading a texture then rendering into it requires split */
            if (op_writes && op_writes_rt_ds &&
                st.last_read_pass_id == ht->current_pass_id &&
                ht->current_pass_id != 0u &&
                !already_feedback_in_pass) {
                need_split = true;
                split_reason = MGL_HZ_SPLIT_HAZARD;
            }
        }
    }

    if (need_split || ht->current_pass_kind == MGL_PASS_NONE) {
        action.need_end_pass = (ht->current_pass_kind != MGL_PASS_NONE);
        action.split_reason = action.need_end_pass ? split_reason : MGL_HZ_SPLIT_NONE;
        if (!ht->paranoid) {
            /* Starting a new Metal encoder already provides full memory
             * visibility for buffers and textures written in previous passes. */
            action.need_memory_barrier_buffers = false;
            action.need_memory_barrier_textures = false;
        }
        ht->current_pass_kind = target;
        ht->current_pass_id++;
        ht->current_fb_block =
            (target == MGL_PASS_RENDER) ? op->sv.blk[MGL_BLK_FRAMEBUFFER]
                                        : MGL_BLOCK_ID_INVALID;
        ht->current_pass_has_storage_write = false;
        ht->current_pass_has_feedback_read = false;
        ht->current_pass_has_dispatch = false;
        ht->compute_barrier_satisfied_mask = 0u;
    } else if (action.need_memory_barrier_buffers && action.need_memory_barrier_textures) {
        /* This intra-pass storage barrier synchronizes all prior storage writes
         * in the current pass so subsequent readers do not re-emit it. */
        if (++ht->barrier_gen == 0u) ht->barrier_gen = 1u;
    }
    action.new_pass_id = ht->current_pass_id;
    if (op->kind == MGL_OP_COMPUTE_DISPATCH ||
        op->kind == MGL_OP_COMPUTE_DISPATCH_INDIRECT) {
        ht->current_pass_has_dispatch = true;
        ht->compute_barrier_satisfied_mask = 0u;
    }

    /* Record this op's usages against current_pass_id using cached slots. */
    if (table_ready) {
        for (uint32_t i = 0u; i < usage_count; ++i) {
            const MGLResourceUsage& u = op->usages[i];
            SubresourceState& st = ht->entries[slots[i]].state;
            if ((u.access_mask & kWriteMask) != 0u) {
                st.last_write_pass_id = ht->current_pass_id;
                st.last_write_access = u.access_mask & kWriteMask;
                st.last_write_barrier_gen = ht->barrier_gen;
                if ((u.access_mask & MGL_ACCESS_WRITE_STORAGE) != 0u) {
                    ht->current_pass_has_storage_write = true;
                }
            }
            if ((u.access_mask & kReadMask) != 0u) {
                st.last_read_pass_id = ht->current_pass_id;
                st.last_read_access = u.access_mask & kReadMask;
                if (target == MGL_PASS_RENDER &&
                    (u.access_mask & (MGL_ACCESS_WRITE_RT | MGL_ACCESS_WRITE_DS)) != 0u) {
                    ht->current_pass_has_feedback_read = true;
                }
            }
        }
    }
    return action;
}
