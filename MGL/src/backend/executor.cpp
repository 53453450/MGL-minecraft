/* SPDX-License-Identifier: LGPL-3.0-only */
#include "executor.h"

#include <cmath>
#include <cstring>
#include <new>
#include <vector>

#include "lower_mesh_gs.h"
#include "v2_tess.h"

#include "mgl_pso_format_class.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_v2.h"

extern "C" void mglRenderV2NoteEmulatedMSColor(void* command_buffer,
                                              const void* texture,
                                              uint32_t base_slice,
                                              uint32_t samples);
extern "C" void mglRenderV2FlushEmulatedMSColor(void* command_buffer);
extern "C" void* mglRenderV2BindBindlessHeap(void* renderer, void* encoder);
extern "C" uint64_t mglRenderV2BindlessEpoch(void);

namespace {

/* Map GL primitive mode to MTLPrimitiveType integer values (0..4). */
uint32_t glPrimToMtl(uint8_t gl_prim) {
    switch (gl_prim) {
        case 0x0000: return 0u; /* GL_POINTS -> Point */
        case 0x0001: return 1u; /* GL_LINES -> Line */
        case 0x0003: return 2u; /* GL_LINE_STRIP -> LineStrip */
        case 0x0005: return 4u; /* GL_TRIANGLE_STRIP -> TriangleStrip */
        case 0x0004:
        default:     return 3u; /* GL_TRIANGLES -> Triangle */
    }
}

bool glPrimNeedsEmulation(uint8_t gl_prim) {
    return gl_prim == 0x0002u /* GL_LINE_LOOP */ ||
           gl_prim == 0x0006u /* GL_TRIANGLE_FAN */ ||
           (gl_prim >= 0x000Au && gl_prim <= 0x000Du); /* GL_*_ADJACENCY */
}

uint32_t flagsToMtlIndexType(uint16_t flags) {
    return (flags & MGL_PKT_FLAG_INDEX_U32) ? 1u : 0u;
}

}  // namespace

struct MGLExecutor {
    MGLResourceTable *resources = nullptr;
    MGLHazardTracker *hazard = nullptr;
    MGLMemoryPool    *memory_pool = nullptr;
    MGLTimeline      *timeline = nullptr;
    MGLExecutorHooks  hooks{};

    void            *current_cb = nullptr;
    void            *active_encoder = nullptr;
    MGLPassKind      active_pass_kind = MGL_PASS_NONE;
    MGLEncoderShadow shadow{};
    MGLExecutorStats stats{};
    bool             wrap_bound_zero[2] = {false, false};
    MGLBlockId       last_wrap_res_blk[2] = {MGL_BLOCK_ID_INVALID, MGL_BLOCK_ID_INVALID};
    bool             active_omit_depth = false;
    bool             active_omit_stencil = false;
    bool             last_bound_valid = false;
    bool             last_bound_pso_valid = false;
    bool             last_bound_pso_mesh_gs = false;
    uint64_t         last_bound_pso_hash = 0u;
    bool             last_bound_ds_valid = false;
    uint64_t         last_bound_ds_hash = 0u;
    bool             last_bound_upper_left = false;
    uint64_t         last_bound_replace_epoch = 0u;
    uint64_t         last_bound_bindless_epoch = 0u;
    uint32_t         last_bound_vtx_buffers = 0u;
    uint32_t         last_bound_res_buffers = 0u;
    uint32_t         last_bound_uni_buffers = 0u;
    MGLStateVector   last_bound_sv{};
    std::vector<uint64_t> pending_fence_tickets;

    void invalidateBoundState() {
        last_bound_valid = false;
        last_bound_pso_valid = false;
        last_bound_ds_valid = false;
        last_bound_upper_left = false;
        last_bound_bindless_epoch = 0u;
        last_bound_vtx_buffers = 0u;
        last_bound_res_buffers = 0u;
        last_bound_uni_buffers = 0u;
        std::memset(&last_bound_sv, 0, sizeof(last_bound_sv));
    }

    template <typename T>
    static const T* opBlock(const MGLLoweredOp& op,
                            MGLBlockKind kind,
                            MGLBlockLookupFn lookup,
                            const void* block_store) {
        if (op.blocks[kind]) {
            return static_cast<const T*>(op.blocks[kind]);
        }
        if (lookup && op.sv.blk[kind] != MGL_BLOCK_ID_INVALID) {
            return static_cast<const T*>(lookup(block_store, kind, op.sv.blk[kind]));
        }
        return nullptr;
    }

    void flushPendingFenceTickets() {
        if (pending_fence_tickets.empty()) return;
        for (uint64_t ticket : pending_fence_tickets) {
            uint64_t sig_val = hooks.resolve_fence_ticket
                ? hooks.resolve_fence_ticket(hooks.user, ticket, current_cb)
                : 0u;
            if (memory_pool && sig_val > 0u) {
                mglMemoryPoolMarkRingFence(memory_pool, sig_val);
            }
        }
        pending_fence_tickets.clear();
    }

    /* Stamp {gl_DrawID, gl_BaseVertex} at vertex buffer slot 13
     * (kMGLShaderDrawParamsBufferIndex) when the bound VS uses them. */
    void stampShaderDrawParams(const MGLLoweredOp& op,
                               MGLBlockLookupFn lookup,
                               const void* block_store,
                               uint32_t draw_id,
                               int32_t base_vertex) {
        const auto* prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        if (!prog || (prog->flags & (1u << 17)) == 0u) return;
        const int32_t draw_params[2] = {
            static_cast<int32_t>(draw_id),
            base_vertex,
        };
        constexpr uint32_t kV2ShaderDrawParamsSlot = 13u;
        mglEncoderShadowSetBytes(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                 kV2ShaderDrawParamsSlot,
                                 draw_params, sizeof(draw_params));
    }

    void closeActivePass() {
        if (active_pass_kind == MGL_PASS_NONE) {
            flushPendingFenceTickets();
            return;
        }
        const bool was_render = active_pass_kind == MGL_PASS_RENDER;
        if (hooks.end_pass && active_encoder) {
            hooks.end_pass(hooks.user, active_pass_kind, active_encoder);
        }
        active_encoder = nullptr;
        active_pass_kind = MGL_PASS_NONE;
        active_omit_depth = false;
        active_omit_stencil = false;
        wrap_bound_zero[0] = false;
        wrap_bound_zero[1] = false;
        last_wrap_res_blk[0] = MGL_BLOCK_ID_INVALID;
        last_wrap_res_blk[1] = MGL_BLOCK_ID_INVALID;
        invalidateBoundState();
        mglEncoderShadowReset(&shadow, nullptr);
        if (was_render)
            mglRenderV2FlushEmulatedMSColor(current_cb);
        flushPendingFenceTickets();
    }

    static bool isAttachmentClearedLaterBeforeUse(
        const MGLPacket* packets,
        uint32_t packet_count,
        uint32_t scan_start,
        const uint8_t* payload_base,
        uint32_t payload_size,
        MGLBlockLookupFn lookup,
        const void* block_store,
        MGLResourceId res_id,
        uint32_t level,
        uint32_t layer,
        int aspect /* 0=color, 1=depth, 2=stencil */) {
        if (!packets || !lookup || res_id == MGL_RESOURCE_ID_INVALID ||
            scan_start >= packet_count) {
            return false;
        }
        for (uint32_t q = scan_start; q < packet_count; ++q) {
            const MGLPacket& qp = packets[q];
            switch (qp.kind) {
                case MGL_PKT_NOP:
                case MGL_PKT_MEMORY_BARRIER:
                case MGL_PKT_TEXTURE_BARRIER:
                case MGL_PKT_QUERY_BEGIN:
                case MGL_PKT_QUERY_END:
                case MGL_PKT_QUERY_COUNTER:
                case MGL_PKT_XFB_BEGIN:
                case MGL_PKT_XFB_PAUSE:
                case MGL_PKT_XFB_RESUME:
                case MGL_PKT_XFB_END:
                case MGL_PKT_RESOURCE_CREATE:
                case MGL_PKT_RESOURCE_DESTROY:
                case MGL_PKT_COPY_BUFFER:
                case MGL_PKT_UPDATE_BUFFER:
                    continue;
                case MGL_PKT_SIGNAL:
                    if ((qp.u.signal.timeline_value & (1ull << 63)) != 0u)
                        continue;
                    return false;
                case MGL_PKT_CLEAR: {
                    if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] == MGL_BLOCK_ID_INVALID)
                        return false;
                    const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                        lookup(block_store, MGL_BLK_FRAMEBUFFER,
                               qp.sv.blk[MGL_BLK_FRAMEBUFFER]));
                    if (!qfb || qfb->is_default_fbo) continue;
                    const MGLPayloadClear* qclr = nullptr;
                    if (payload_base &&
                        qp.payload_offset + sizeof(MGLPayloadClear) <= payload_size) {
                        qclr = reinterpret_cast<const MGLPayloadClear*>(
                            payload_base + qp.payload_offset);
                    }
                    if (!qclr) return false;
                    if ((qclr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) return false;
                    if (aspect == 1) {
                        if (qfb->depth.texture_id == res_id) {
                            if ((qclr->clear_mask & 0x0100u) != 0u &&
                                !qfb->depth.layered &&
                                qfb->depth.level == level &&
                                qfb->depth.layer == layer) {
                                return true;
                            }
                            return false;
                        }
                    } else if (aspect == 2) {
                        if (qfb->stencil.texture_id == res_id) {
                            if ((qclr->clear_mask & 0x0400u) != 0u &&
                                !qfb->stencil.layered &&
                                qfb->stencil.level == level &&
                                qfb->stencil.layer == layer) {
                                return true;
                            }
                            return false;
                        }
                    } else {
                        for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                            if ((qfb->color_attachment_mask & (1u << ci)) == 0u) continue;
                            if (qfb->color[ci].texture_id == res_id) {
                                if ((qclr->clear_mask & 0x4000u) != 0u &&
                                    (qclr->color_buf_mask & (1u << ci)) != 0u &&
                                    !qfb->color[ci].layered &&
                                    qfb->color[ci].level == level &&
                                    qfb->color[ci].layer == layer) {
                                    return true;
                                }
                                return false;
                            }
                        }
                    }
                    continue;
                }
                case MGL_PKT_DRAW:
                case MGL_PKT_DRAW_INDEXED:
                case MGL_PKT_MULTI_DRAW:
                case MGL_PKT_MULTI_DRAW_INDEXED:
                case MGL_PKT_DRAW_INDIRECT:
                case MGL_PKT_MULTI_DRAW_INDIRECT:
                case MGL_PKT_DISPATCH:
                case MGL_PKT_DISPATCH_INDIRECT: {
                    if (qp.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID) {
                        const auto* qr = static_cast<const MGLBlockResources*>(
                            lookup(block_store, MGL_BLK_RESOURCES,
                                   qp.sv.blk[MGL_BLK_RESOURCES]));
                        if (qr) {
                            const uint32_t n = qr->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                                ? qr->texture_slot_count
                                : MGL_ABI_MAX_STAGE_TEXTURES;
                            for (uint32_t ti = 0u; ti < n; ++ti) {
                                if (qr->texture_slots[ti].texture_id == res_id)
                                    return false;
                            }
                        }
                    }
                    if (qp.kind != MGL_PKT_DISPATCH &&
                        qp.kind != MGL_PKT_DISPATCH_INDIRECT &&
                        qp.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID) {
                        const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                            lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                   qp.sv.blk[MGL_BLK_FRAMEBUFFER]));
                        if (qfb && !qfb->is_default_fbo) {
                            if (qfb->depth.texture_id == res_id ||
                                qfb->stencil.texture_id == res_id)
                                return false;
                            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                                if ((qfb->color_attachment_mask & (1u << ci)) != 0u &&
                                    qfb->color[ci].texture_id == res_id)
                                    return false;
                            }
                        }
                    }
                    continue;
                }
                default:
                    /* Blit/copy/mipmap/update-texture/present/invalidate: stop conservatively. */
                    return false;
            }
        }
        return false;
    }

    static void scanRenderPassLookahead(
        const MGLPacket* packets,
        uint32_t packet_count,
        uint32_t start_p,
        MGLBlockLookupFn lookup,
        const void* block_store,
        MGLBlockId fb_blk,
        const MGLBlockFramebuffer* fb_data,
        bool has_clear,
        const MGLPayloadClear* clear_data,
        bool force_keep_ds,
        bool& out_omit_depth,
        bool& out_omit_stencil,
        uint32_t& out_pass_end) {
        out_omit_depth = false;
        out_omit_stencil = false;
        out_pass_end = start_p + 1u;
        if (!packets || !lookup || !fb_data) return;

        const bool has_depth = fb_data->is_default_fbo ||
                               (fb_data->depth.texture_id != MGL_RESOURCE_ID_INVALID);
        const bool has_stencil = fb_data->is_default_fbo ||
                                 (fb_data->stencil.texture_id != MGL_RESOURCE_ID_INVALID);
        const bool depth_only_fbo =
            !fb_data->is_default_fbo && fb_data->color_attachment_mask == 0u;
        bool uses_depth = force_keep_ds || depth_only_fbo || !has_depth ||
                          (has_clear && clear_data && ((clear_data->clear_mask & 0x0100u) != 0u));
        bool uses_stencil = force_keep_ds || depth_only_fbo || !has_stencil ||
                            (has_clear && clear_data && ((clear_data->clear_mask & 0x0400u) != 0u));

        uint32_t q = start_p;
        for (; q < packet_count; ++q) {
            const MGLPacket& qp = packets[q];
            switch (qp.kind) {
                case MGL_PKT_NOP:
                case MGL_PKT_MEMORY_BARRIER:
                case MGL_PKT_TEXTURE_BARRIER:
                case MGL_PKT_QUERY_BEGIN:
                case MGL_PKT_QUERY_END:
                case MGL_PKT_QUERY_COUNTER:
                case MGL_PKT_XFB_BEGIN:
                case MGL_PKT_XFB_PAUSE:
                case MGL_PKT_XFB_RESUME:
                case MGL_PKT_XFB_END:
                case MGL_PKT_RESOURCE_CREATE:
                case MGL_PKT_RESOURCE_DESTROY:
                    continue;
                case MGL_PKT_SIGNAL:
                    if ((qp.u.signal.timeline_value & (1ull << 63)) != 0u)
                        continue;
                    goto done_scan;
                case MGL_PKT_CLEAR:
                    if (q > start_p) goto done_scan;
                    continue;
                case MGL_PKT_DRAW:
                case MGL_PKT_DRAW_INDEXED:
                case MGL_PKT_MULTI_DRAW:
                case MGL_PKT_MULTI_DRAW_INDEXED:
                case MGL_PKT_DRAW_INDIRECT:
                case MGL_PKT_MULTI_DRAW_INDIRECT: {
                    if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] != fb_blk)
                        goto done_scan;
                    if (!uses_depth || !uses_stencil) {
                        if (qp.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                            const auto* prog = static_cast<const MGLBlockProgram*>(
                                lookup(block_store, MGL_BLK_PROGRAM,
                                       qp.sv.blk[MGL_BLK_PROGRAM]));
                            if (prog && (((prog->flags & ((1u << 2) | (1u << 3) | (1u << 11))) != 0u) ||
                                         ((prog->active_stage_mask & (1u << 3)) != 0u))) {
                                uses_depth = true;
                                uses_stencil = true;
                            }
                        }
                        if (!uses_depth || !uses_stencil) {
                            const auto* ds =
                                (qp.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockDepthStencil*>(
                                          lookup(block_store, MGL_BLK_DEPTH_STENCIL,
                                                 qp.sv.blk[MGL_BLK_DEPTH_STENCIL]))
                                    : nullptr;
                            if (!ds) {
                                uses_depth = true;
                                uses_stencil = true;
                            } else {
                                if (ds->depth_test_enable != 0u &&
                                    (ds->depth_write_enable != 0u ||
                                     ds->depth_func != 0x0207u /* GL_ALWAYS */)) {
                                    uses_depth = true;
                                }
                                if (ds->stencil_test_enable != 0u) uses_stencil = true;
                            }
                        }
                    }
                    continue;
                }
                default:
                    goto done_scan;
            }
        }
    done_scan:
        out_pass_end = (q > start_p) ? q : (start_p + 1u);
        out_omit_depth = has_depth && !uses_depth;
        out_omit_stencil = has_stencil && !uses_stencil;
    }

    void ensureRenderPass(MGLHazardAction act,
                          const MGLLoweredOp& op,
                          const MGLPacket* packets,
                          uint32_t packet_count,
                          uint32_t pkt_index,
                          const uint8_t* payload_base,
                          uint32_t payload_size,
                          MGLBlockLookupFn lookup,
                          const void* block_store,
                          const MGLBlockFramebuffer* fb_data,
                          bool has_clear,
                          const MGLPayloadClear* clear_data,
                          bool force_keep_ds = false) {
        if (active_pass_kind == MGL_PASS_RENDER && !act.need_end_pass) {
            const bool op_needs_depth =
                force_keep_ds ||
                (has_clear && clear_data && ((clear_data->clear_mask & 0x0100u) != 0u)) ||
                (op.ds_key.depth_test_enable != 0u &&
                 (op.ds_key.depth_write_enable != 0u ||
                  op.ds_key.depth_func != 0x0207u /* GL_ALWAYS */));
            const bool op_needs_stencil =
                force_keep_ds ||
                (has_clear && clear_data && ((clear_data->clear_mask & 0x0400u) != 0u)) ||
                (op.ds_key.stencil_test_enable != 0u);
            if ((active_omit_depth && op_needs_depth) ||
                (active_omit_stencil && op_needs_stencil)) {
                act.need_end_pass = true;
            }
        }

        const bool opening_new = act.need_end_pass || (active_pass_kind != MGL_PASS_RENDER);
        if (!opening_new || !fb_data) {
            ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, has_clear, clear_data);
            return;
        }

        bool omit_depth = false;
        bool omit_stencil = false;
        uint32_t pass_end = pkt_index + 1u;
        scanRenderPassLookahead(packets, packet_count, pkt_index, lookup, block_store,
                                op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data,
                                has_clear, clear_data, force_keep_ds,
                                omit_depth, omit_stencil, pass_end);

        MGLBlockFramebuffer eff_fb = *fb_data;
        if (eff_fb.is_default_fbo) {
            eff_fb.is_default_fbo = 1u | (omit_depth ? 2u : 0u) | (omit_stencil ? 4u : 0u);
        } else {
            if (omit_depth) eff_fb.depth.texture_id = MGL_RESOURCE_ID_INVALID;
            if (omit_stencil) eff_fb.stencil.texture_id = MGL_RESOURCE_ID_INVALID;
            if (eff_fb.samples <= 1u && pass_end < packet_count) {
                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                    if ((eff_fb.color_attachment_mask & (1u << ci)) == 0u) continue;
                    if (eff_fb.color[ci].texture_id == MGL_RESOURCE_ID_INVALID ||
                        eff_fb.color[ci].layered) continue;
                    if (isAttachmentClearedLaterBeforeUse(
                            packets, packet_count, pass_end, payload_base, payload_size,
                            lookup, block_store, eff_fb.color[ci].texture_id,
                            eff_fb.color[ci].level, eff_fb.color[ci].layer, 0)) {
                        eff_fb.color[ci].pad[0] |= 1u;
                    }
                }
                if (eff_fb.depth.texture_id != MGL_RESOURCE_ID_INVALID &&
                    !eff_fb.depth.layered &&
                    isAttachmentClearedLaterBeforeUse(
                        packets, packet_count, pass_end, payload_base, payload_size,
                        lookup, block_store, eff_fb.depth.texture_id,
                        eff_fb.depth.level, eff_fb.depth.layer, 1)) {
                    eff_fb.depth.pad[0] |= 1u;
                }
                if (eff_fb.stencil.texture_id != MGL_RESOURCE_ID_INVALID &&
                    !eff_fb.stencil.layered &&
                    isAttachmentClearedLaterBeforeUse(
                        packets, packet_count, pass_end, payload_base, payload_size,
                        lookup, block_store, eff_fb.stencil.texture_id,
                        eff_fb.stencil.level, eff_fb.stencil.layer, 2)) {
                    eff_fb.stencil.pad[0] |= 1u;
                }
            }
        }

        ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], &eff_fb, has_clear, clear_data);
        active_omit_depth = omit_depth;
        active_omit_stencil = omit_stencil;
    }

    static void fbSampleParams(const MGLBlockFramebuffer* fb,
                               uint32_t& out_num_samples,
                               uint32_t& out_sample_buffers) {
        out_num_samples = (fb && fb->samples > 1u) ? fb->samples : 1u;
        out_sample_buffers = (out_num_samples > 1u) ? 1u : 0u;
        if (!out_sample_buffers && fb && !fb->is_default_fbo) {
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((fb->color_attachment_mask & (1u << ci)) != 0u &&
                    (fb->color[ci].pad[1] & 1u) != 0u) {
                    out_sample_buffers = 1u;
                    break;
                }
            }
            if (!out_sample_buffers &&
                ((fb->depth.texture_id != MGL_RESOURCE_ID_INVALID &&
                  (fb->depth.pad[1] & 1u) != 0u) ||
                 (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID &&
                  (fb->stencil.pad[1] & 1u) != 0u))) {
                out_sample_buffers = 1u;
            }
        }
    }

    void ensurePass(const MGLHazardAction& act,
                    MGLBlockId fbo_blk,
                    const MGLBlockFramebuffer* fb_data,
                    bool has_clear,
                    const MGLPayloadClear* clear_data,
                    bool allow_emul_ms_broadcast = true) {
        if (act.need_end_pass) {
            closeActivePass();
        }
        if (active_pass_kind != act.target_pass_kind) {
            closeActivePass();
            active_pass_kind = act.target_pass_kind;
            stats.passes_opened++;
            if (act.target_pass_kind == MGL_PASS_RENDER) {
                if (hooks.begin_render_pass_fb) {
                    active_encoder = hooks.begin_render_pass_fb(
                        hooks.user, current_cb, fb_data, has_clear, clear_data);
                } else if (hooks.begin_render_pass) {
                    active_encoder = hooks.begin_render_pass(
                        hooks.user, current_cb, fbo_blk, has_clear, clear_data);
                } else {
                    active_encoder = nullptr;
                }
                mglEncoderShadowReset(&shadow, active_encoder);
            } else if (act.target_pass_kind == MGL_PASS_COMPUTE) {
                active_encoder = hooks.begin_compute_pass
                    ? hooks.begin_compute_pass(hooks.user, current_cb)
                    : nullptr;
            } else if (act.target_pass_kind == MGL_PASS_BLIT) {
                active_encoder = hooks.begin_blit_pass
                    ? hooks.begin_blit_pass(hooks.user, current_cb)
                    : nullptr;
            }
        }
        if (act.target_pass_kind == MGL_PASS_RENDER &&
            allow_emul_ms_broadcast && fb_data && fb_data->samples > 1u &&
            resources && current_cb) {
            if (has_clear && clear_data) {
                const uint32_t cmask = (clear_data->clear_mask & 0x4000u)
                    ? clear_data->color_buf_mask : 0u;
                const int nd = (clear_data->clear_mask & 0x0100u) ? 1 : 0;
                const int ns = (clear_data->clear_mask & 0x0400u) ? 1 : 0;
                mglRenderV2NoteEmulatedMSFramebuffer(
                    current_cb, resources, fb_data, cmask, nd, ns);
            } else {
                mglRenderV2NoteEmulatedMSFramebuffer(
                    current_cb, resources, fb_data, 0xFFu, 1, 1);
            }
        }
        if (act.need_memory_barrier_buffers || act.need_memory_barrier_textures) {
            stats.barriers_emitted++;
            if (hooks.emit_barrier && active_encoder) {
                hooks.emit_barrier(hooks.user, active_pass_kind, active_encoder,
                                   act.need_memory_barrier_buffers,
                                   act.need_memory_barrier_textures);
            }
        }
    }

    bool bindRenderState(const MGLLoweredOp& op,
                         MGLBlockLookupFn lookup,
                         const void* block_store,
                         bool is_mesh_gs,
                         const MGLBlockFramebuffer* fb_for_scissor,
                         bool skip_pso = false,
                         int forced_sample_id = -1) {
        if (resources) {
            const uint64_t cur_rep_epoch = mglResourceTableReplaceEpoch(resources);
            if (last_bound_valid && cur_rep_epoch != last_bound_replace_epoch) {
                /* An existing ResourceId had its Metal object swapped in place:
                 * force re-resolution of resource-backed state blocks. */
                last_bound_sv.blk[MGL_BLK_VERTEX_INPUT] = MGL_BLOCK_ID_INVALID;
                last_bound_sv.blk[MGL_BLK_RESOURCES] = MGL_BLOCK_ID_INVALID;
                last_bound_sv.blk[MGL_BLK_UNIFORMS] = MGL_BLOCK_ID_INVALID;
                last_bound_vtx_buffers = 0u;
                last_bound_res_buffers = 0u;
                last_bound_uni_buffers = 0u;
            }
            last_bound_replace_epoch = cur_rep_epoch;
        }

        const bool sv_valid = last_bound_valid;
        const bool prog_changed = !sv_valid || op.sv.blk[MGL_BLK_PROGRAM] != last_bound_sv.blk[MGL_BLK_PROGRAM];
        const bool vtx_changed = !sv_valid || op.sv.blk[MGL_BLK_VERTEX_INPUT] != last_bound_sv.blk[MGL_BLK_VERTEX_INPUT];
        const bool fb_changed = !sv_valid || op.sv.blk[MGL_BLK_FRAMEBUFFER] != last_bound_sv.blk[MGL_BLK_FRAMEBUFFER];
        const bool blend_changed = !sv_valid || op.sv.blk[MGL_BLK_BLEND] != last_bound_sv.blk[MGL_BLK_BLEND];
        const bool raster_changed = !sv_valid || op.sv.blk[MGL_BLK_RASTER] != last_bound_sv.blk[MGL_BLK_RASTER];
        const bool ds_changed = !sv_valid || op.sv.blk[MGL_BLK_DEPTH_STENCIL] != last_bound_sv.blk[MGL_BLK_DEPTH_STENCIL];
        const bool vp_changed = !sv_valid || op.sv.blk[MGL_BLK_VIEWPORT] != last_bound_sv.blk[MGL_BLK_VIEWPORT];
        const bool res_changed = !sv_valid || op.sv.blk[MGL_BLK_RESOURCES] != last_bound_sv.blk[MGL_BLK_RESOURCES];
        const bool uni_changed = !sv_valid || op.sv.blk[MGL_BLK_UNIFORMS] != last_bound_sv.blk[MGL_BLK_UNIFORMS];
        const bool misc_changed = !sv_valid || op.sv.blk[MGL_BLK_MISC] != last_bound_sv.blk[MGL_BLK_MISC];

        const auto* prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        const auto* vtx = opBlock<MGLBlockVertexInput>(op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
        const auto* fb = fb_for_scissor
            ? fb_for_scissor
            : opBlock<MGLBlockFramebuffer>(op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
        const auto* bl = opBlock<MGLBlockBlend>(op, MGL_BLK_BLEND, lookup, block_store);
        const auto* ds_blk = opBlock<MGLBlockDepthStencil>(op, MGL_BLK_DEPTH_STENCIL, lookup, block_store);

        if (!skip_pso) {
            const uint8_t omit_mask =
                static_cast<uint8_t>((active_omit_depth ? 1u : 0u) |
                                     (active_omit_stencil ? 2u : 0u));
            const uint64_t eff_pso_hash = omit_mask
                ? (op.pso_key.hash ^ (static_cast<uint64_t>(omit_mask) * 0x9e3779b97f4a7c15ull))
                : op.pso_key.hash;
            const bool pso_unchanged =
                last_bound_pso_valid &&
                last_bound_pso_hash == eff_pso_hash &&
                last_bound_pso_mesh_gs == is_mesh_gs &&
                !prog_changed && !vtx_changed && !fb_changed && !blend_changed && !raster_changed;
            if (pso_unchanged) {
                shadow.stats.pso_skipped++;
            } else {
                const void* pso = nullptr;
                if (hooks.resolve_pso_blocks) {
                    if (omit_mask) {
                        MGLPsoKey eff_key = op.pso_key;
                        eff_key.ds_omit_mask = omit_mask;
                        eff_key.hash = eff_pso_hash;
                        MGLBlockFramebuffer eff_fb{};
                        const MGLBlockFramebuffer* pso_fb = fb;
                        if (fb) {
                            eff_fb = *fb;
                            if (eff_fb.is_default_fbo) {
                                eff_fb.is_default_fbo = 1u |
                                    (active_omit_depth ? 2u : 0u) |
                                    (active_omit_stencil ? 4u : 0u);
                            } else {
                                if (active_omit_depth)
                                    eff_fb.depth.texture_id = MGL_RESOURCE_ID_INVALID;
                                if (active_omit_stencil)
                                    eff_fb.stencil.texture_id = MGL_RESOURCE_ID_INVALID;
                            }
                            pso_fb = &eff_fb;
                        }
                        pso = hooks.resolve_pso_blocks(
                            hooks.user, &eff_key, prog, vtx, pso_fb, bl, is_mesh_gs);
                    } else {
                        pso = hooks.resolve_pso_blocks(
                            hooks.user, &op.pso_key, prog, vtx, fb, bl, is_mesh_gs);
                    }
                    if (!pso) return false;
                    mglEncoderShadowSetPSO(&shadow, pso);
                } else if (hooks.resolve_pso) {
                    pso = hooks.resolve_pso(hooks.user, &op.pso_key, is_mesh_gs);
                    if (!pso) return false;
                    mglEncoderShadowSetPSO(&shadow, pso);
                } else if (active_encoder != nullptr) {
                    return false;
                }
                last_bound_pso_hash = eff_pso_hash;
                last_bound_pso_mesh_gs = is_mesh_gs;
                last_bound_pso_valid = true;
            }
        }

        {
            const bool has_depth =
                (!fb || fb->is_default_fbo ||
                 fb->depth.texture_id != MGL_RESOURCE_ID_INVALID);
            const bool has_stencil =
                (!fb || fb->is_default_fbo ||
                 fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID);
            MGLDepthStencilKey eff_ds_key = op.ds_key;
            uint32_t ds_mask_bits = 0u;
            if (!has_depth && (eff_ds_key.depth_test_enable || eff_ds_key.depth_write_enable)) {
                eff_ds_key.depth_test_enable = 0u;
                eff_ds_key.depth_write_enable = 0u;
                eff_ds_key.depth_func = 0x0207u; /* GL_ALWAYS */
                ds_mask_bits |= 1u;
            }
            if (!has_stencil && eff_ds_key.stencil_test_enable) {
                eff_ds_key.stencil_test_enable = 0u;
                ds_mask_bits |= 2u;
            }
            if (ds_mask_bits != 0u) {
                eff_ds_key.hash ^= 0x9e3779b97f4a7c15ULL * (uint64_t)(ds_mask_bits + 4u);
                if (eff_ds_key.hash == 0u) eff_ds_key.hash = 1u;
            }
            if (ds_changed || fb_changed || !last_bound_ds_valid ||
                last_bound_ds_hash != eff_ds_key.hash) {
                if (hooks.resolve_ds_block) {
                    const void* ds = hooks.resolve_ds_block(hooks.user, &eff_ds_key, ds_blk);
                    if (ds) mglEncoderShadowSetDepthStencil(&shadow, ds);
                } else if (hooks.resolve_ds) {
                    const void* ds = hooks.resolve_ds(hooks.user, &eff_ds_key);
                    if (ds) mglEncoderShadowSetDepthStencil(&shadow, ds);
                }
                if (ds_blk) {
                    mglEncoderShadowSetStencilRef(&shadow, ds_blk->front.ref_value, ds_blk->back.ref_value);
                }
                last_bound_ds_hash = eff_ds_key.hash;
                last_bound_ds_valid = true;
            }
        }

        bool upper_left = last_bound_upper_left;
        const bool gl_order = (fb_for_scissor != nullptr && !fb_for_scissor->is_default_fbo);
        if (raster_changed || fb_changed) {
            upper_left = false;
            const auto* r = opBlock<MGLBlockRaster>(op, MGL_BLK_RASTER, lookup, block_store);
            if (r) {
                upper_left = (r->flags & (1u << 7)) != 0u;
                /* Default framebuffer is shifted to the bottom of the Metal
                 * texture so readback's Y flip lands on GL window origin.
                 * Negative height on that same rectangle keeps dFdy along
                 * GL window +y. The shift alone leaves varyings inverted. */
                const bool default_lower_left = !gl_order && !upper_left;
                const bool invert_winding =
                    (upper_left != gl_order) || default_lower_left;
                const uint32_t depth_clip_mode = (r->flags & (1u << 4)) ? 1u : 0u;
                /* GL_CULL_FACE is enabled only when bit 0 of r->flags is set.
                 * MTL::CullMode: 0=None, 1=Front, 2=Back.
                 * MTL::Winding: 0=Clockwise, 1=CounterClockwise; fe->raster.front_face
                 * uses 0=GL_CCW, 1=GL_CW so invert to match Metal, then apply
                 * raster orientation inversion (matches mglRasterOrientationPlanBuild). */
                const uint32_t mtl_cull =
                    (r->flags & 1u)
                        ? (r->cull_mode == 1u ? 1u : (r->cull_mode == 2u ? 2u : 0u))
                        : 0u;
                uint32_t mtl_winding = (r->front_face == 0u) ? 1u : 0u;
                if (invert_winding) {
                    mtl_winding = (mtl_winding == 1u) ? 0u : 1u;
                }
                mglEncoderShadowSetRaster(&shadow, mtl_cull, mtl_winding,
                                          r->polygon_mode, depth_clip_mode);
                if (r->flags & (1u << 1)) {
                    mglEncoderShadowSetDepthBias(&shadow, r->depth_bias_units,
                                                 r->depth_bias_factor, r->depth_bias_clamp);
                } else {
                    mglEncoderShadowSetDepthBias(&shadow, 0.0f, 0.0f, 0.0f);
                }
            }
            last_bound_upper_left = upper_left;
        }

        if (blend_changed && bl) {
            mglEncoderShadowSetBlendColor(&shadow, bl->blend_color[0], bl->blend_color[1],
                                          bl->blend_color[2], bl->blend_color[3]);
        }

        if (vp_changed || fb_changed || raster_changed || forced_sample_id >= 0) {
            const auto* vp = opBlock<MGLBlockViewport>(op, MGL_BLK_VIEWPORT, lookup, block_store);
            if (vp) {
                const bool default_lower_left = !gl_order && !upper_left;
                const bool viewport_from_top = !gl_order;
                const bool scissor_from_top = !gl_order && !upper_left;
                const bool negative_viewport_height =
                    (upper_left != gl_order) || default_lower_left;
                const uint32_t pass_w = fb_for_scissor ? fb_for_scissor->width : 0u;
                const uint32_t pass_h = fb_for_scissor ? fb_for_scissor->height : 0u;
                double vp_dx = 0.0;
                double vp_dy = 0.0;
                if (forced_sample_id >= 0 && fb_for_scissor) {
                    uint32_t ns_vp = 1u;
                    uint32_t sb_vp = 0u;
                    fbSampleParams(fb_for_scissor, ns_vp, sb_vp);
                    const bool need_pdc = prog && ((prog->flags & (1u << 19)) != 0u);
                    const bool prog_per_sample = prog && ((prog->flags & (1u << 18)) != 0u);
                    const auto* misc_vp = opBlock<MGLBlockMisc>(op, MGL_BLK_MISC, lookup, block_store);
                    const bool ss_per_sample =
                        (ns_vp > 1u) && misc_vp &&
                        ((misc_vp->flags & (1u << 2)) != 0u) &&
                        (misc_vp->min_sample_shading > 0.0f) &&
                        (static_cast<int>(std::ceil(misc_vp->min_sample_shading *
                                                    static_cast<float>(ns_vp))) > 1);
                    if (need_pdc || (ss_per_sample && !prog_per_sample)) {
                        float spx = 0.5f;
                        float spy = 0.5f;
                        mglRenderStandardSamplePosition(
                            ns_vp, static_cast<uint32_t>(forced_sample_id), &spx, &spy);
                        vp_dx = 0.5 - static_cast<double>(spx);
                        vp_dy = gl_order ? (0.5 - static_cast<double>(spy))
                                         : -(0.5 - static_cast<double>(spy));
                    }
                }
                auto place = [&](const MGLViewportRect &src, double *out) {
                    double vx = src.x;
                    double vy = src.y;
                    double vw = src.width;
                    double vh = src.height;
                    if (pass_w > 0u && pass_h > 0u) {
                        mglRenderClampViewport(&vx, &vy, &vw, &vh, pass_w, pass_h);
                    }
                    if (viewport_from_top && pass_h > 0u && vh > 0.0) {
                        double my = static_cast<double>(pass_h) - (vy + vh);
                        vy = my < 0.0 ? 0.0 : my;
                    }
                    vx += vp_dx;
                    vy += vp_dy;
                    if (negative_viewport_height && vh != 0.0) {
                        vy = vy + vh;
                        vh = -vh;
                    }
                    out[0] = vx; out[1] = vy; out[2] = vw; out[3] = vh;
                    out[4] = src.znear; out[5] = src.zfar;
                };
                uint32_t vpc = vp->viewport_count;
                if (vpc > MGL_ABI_MAX_VIEWPORTS) vpc = MGL_ABI_MAX_VIEWPORTS;
                if (vpc > 1u) {
                    double packed[MGL_ABI_MAX_VIEWPORTS * 6u];
                    for (uint32_t i = 0; i < vpc; ++i)
                        place(vp->viewports[i], packed + i * 6u);
                    mglEncoderShadowSetViewports(&shadow, packed, vpc);
                } else if (vp->viewports[0].width > 0.0 && vp->viewports[0].height > 0.0) {
                    double vx = vp->viewports[0].x;
                    double vy = vp->viewports[0].y;
                    double vw = vp->viewports[0].width;
                    double vh = vp->viewports[0].height;
                    if (pass_w > 0u && pass_h > 0u) {
                        mglRenderClampViewport(&vx, &vy, &vw, &vh, pass_w, pass_h);
                    }
                    if (viewport_from_top && pass_h > 0u) {
                        double my = static_cast<double>(pass_h) - (vy + vh);
                        vy = my < 0.0 ? 0.0 : my;
                    }
                    vx += vp_dx;
                    vy += vp_dy;
                    if (negative_viewport_height && vh != 0.0) {
                        vy = vy + vh;
                        vh = -vh;
                    }
                    mglEncoderShadowSetViewport(&shadow, vx, vy, vw, vh,
                                                vp->viewports[0].znear, vp->viewports[0].zfar);
                }
                if (vp->scissor_enable_mask & 1u) {
                    uint32_t sx = vp->scissors[0].x;
                    uint32_t sy = vp->scissors[0].y;
                    uint32_t sw = vp->scissors[0].width;
                    uint32_t sh = vp->scissors[0].height;
                    if (fb_for_scissor && fb_for_scissor->width > 0u && fb_for_scissor->height > 0u) {
                        if (sx >= fb_for_scissor->width) { sx = 0u; sw = 0u; }
                        else if (sw > fb_for_scissor->width - sx) { sw = fb_for_scissor->width - sx; }
                        if (sy >= fb_for_scissor->height) { sy = 0u; sh = 0u; }
                        else if (sh > fb_for_scissor->height - sy) { sh = fb_for_scissor->height - sy; }
                    }
                    if (scissor_from_top && pass_h > 0u) {
                        sy = (pass_h > sy + sh) ? (pass_h - (sy + sh)) : 0u;
                    }
                    mglEncoderShadowSetScissor(&shadow, sx, sy, sw, sh);
                } else if (shadow.scissor_valid &&
                           fb_for_scissor && fb_for_scissor->width > 0u && fb_for_scissor->height > 0u) {
                    mglEncoderShadowSetScissor(&shadow, 0u, 0u,
                                               fb_for_scissor->width, fb_for_scissor->height);
                }
            }
        }

        if (resources) {
            if (!vtx_changed) {
                shadow.stats.buffer_skipped += last_bound_vtx_buffers;
            } else {
                uint32_t bound_vtx = 0u;
                if (vtx) {
                    /* MGL's AIR vertex shaders place VAO attribute buffers at
                     * kMGLVertexAttribBufferBase (16..29); bindings 14..15
                     * remap to 13..12 so they don't collide with slot 30
                     * (uniform arena) or overflow Metal's 31-slot limit. */
                    auto vtxSlot = [](uint32_t bi) -> uint32_t {
                        if (bi < 14u) return 16u + bi;
                        return (bi == 14u) ? 13u : 12u;
                    };
                    for (uint32_t i = 0; i < MGL_ABI_MAX_VERTEX_BINDINGS; ++i) {
                        const uint32_t mslot = vtxSlot(i);
                        if (mslot >= MGL_SHADOW_MAX_BUFFERS) continue;
                        if (vtx->bindings[i].buffer_id != MGL_RESOURCE_ID_INVALID) {
                            void* mtl_buf =
                                mglResourceTableGetObject(resources, vtx->bindings[i].buffer_id);
                            if (mtl_buf) {
                                mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                                          mslot, mtl_buf, vtx->bindings[i].offset);
                                if (mslot == 22u /* kMGLBindlessHeapBufferIndex */) {
                                    last_bound_bindless_epoch = 0ull;
                                }
                                bound_vtx++;
                            }
                        }
                    }
                }
                last_bound_vtx_buffers = bound_vtx;
            }
        }

        if (resources) {
            if (!res_changed && !vtx_changed) {
                shadow.stats.buffer_skipped += last_bound_res_buffers;
            } else {
                const auto* rb = opBlock<MGLBlockResources>(op, MGL_BLK_RESOURCES, lookup, block_store);
                if (rb) {
                    const uint32_t tcount = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
                        ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                    uint32_t stage_wrap_mask = 0u;
                    if (res_changed) {
                        for (uint32_t i = 0; i < tcount; ++i) {
                            const MGLTextureBindingSlot& ts = rb->texture_slots[i];
                            if (ts.stage != MGL_V2_STAGE_VS && ts.stage != MGL_V2_STAGE_FS) continue;
                            const MGLShadowStage stg = (ts.stage == MGL_V2_STAGE_VS)
                                ? MGL_SHADOW_STAGE_VERTEX : MGL_SHADOW_STAGE_FRAGMENT;
                            if (ts.flags & MGL_V2_TEX_FLAG_WRAP_TABLE) {
                                stage_wrap_mask |= (ts.stage == MGL_V2_STAGE_VS) ? 1u : 2u;
                            }
                            if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
                                void* mtl_tex = mglResourceTableGetObject(resources, ts.texture_id);
                                if (mtl_tex) {
                                    mglEncoderShadowSetTexture(&shadow, stg, ts.metal_slot, mtl_tex);
                                }
                            }
                            if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
                                void* mtl_smp = mglResourceTableGetObject(resources, ts.sampler_id);
                                if (mtl_smp) {
                                    mglEncoderShadowSetSampler(&shadow, stg, ts.metal_slot, mtl_smp);
                                }
                            }
                        }
                        const uint32_t bcount = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
                            ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
                        uint32_t bound_res = 0u;
                        for (uint32_t i = 0; i < bcount; ++i) {
                            const MGLBufferBindingSlot& bs = rb->buffer_slots[i];
                            if (bs.stage != MGL_V2_STAGE_VS && bs.stage != MGL_V2_STAGE_FS) continue;
                            const MGLShadowStage stg = (bs.stage == MGL_V2_STAGE_FS)
                                ? MGL_SHADOW_STAGE_FRAGMENT : MGL_SHADOW_STAGE_VERTEX;
                            if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
                                void* mtl_buf = mglResourceTableGetObject(resources, bs.buffer_id);
                                if (mtl_buf) {
                                    mglEncoderShadowSetBuffer(&shadow, stg, bs.metal_slot,
                                                              mtl_buf, bs.offset);
                                    bound_res++;
                                }
                            }
                        }
                        last_bound_res_buffers = bound_res;
                    } else {
                        for (uint32_t i = 0; i < tcount; ++i) {
                            const MGLTextureBindingSlot& ts = rb->texture_slots[i];
                            if (ts.stage != MGL_V2_STAGE_VS && ts.stage != MGL_V2_STAGE_FS) continue;
                            if (ts.flags & MGL_V2_TEX_FLAG_WRAP_TABLE) {
                                stage_wrap_mask |= (ts.stage == MGL_V2_STAGE_VS) ? 1u : 2u;
                            }
                        }
                        shadow.stats.buffer_skipped += last_bound_res_buffers;
                    }
                    const size_t wrap_bytes =
                        sizeof(MGLSamplerWrapSlot) * MGL_SAMPLER_WRAP_SLOT_COUNT;
                    const MGLSamplerWrapSlot* wrap_tables[2] = {
                        rb->sampler_wrap_vs, rb->sampler_wrap_fs
                    };
                    const MGLShadowStage wrap_stages[2] = {
                        MGL_SHADOW_STAGE_VERTEX, MGL_SHADOW_STAGE_FRAGMENT
                    };
                    /* Vertex attribute streams also start at slot 16, so
                     * attribute 7 is slot 23. Keep that buffer when it is bound. */
                    bool skip_vs_wrap = false;
                    if (vtx) {
                        const uint32_t attrib_at_wrap =
                            MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX - 16u;
                        if (attrib_at_wrap < MGL_ABI_MAX_VERTEX_BINDINGS &&
                            vtx->bindings[attrib_at_wrap].buffer_id !=
                                MGL_RESOURCE_ID_INVALID) {
                            skip_vs_wrap = true;
                        }
                    }
                    const MGLBlockId cur_res_blk = op.sv.blk[MGL_BLK_RESOURCES];
                    static const MGLSamplerWrapSlot kZeroWrapTable[MGL_SAMPLER_WRAP_SLOT_COUNT] = {};
                    for (uint32_t wi = 0; wi < 2u; ++wi) {
                        if (wi == 0u && skip_vs_wrap) continue;
                        const MGLShadowStage stg = wrap_stages[wi];
                        if ((stage_wrap_mask & (1u << wi)) == 0u) {
                            const MGLShadowBufferSlot& cur =
                                shadow.buffers[stg][MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX];
                            if (wrap_bound_zero[wi] && cur.valid && cur.is_bytes &&
                                cur.offset == wrap_bytes) {
                                shadow.stats.buffer_skipped++;
                                continue;
                            }
                            mglEncoderShadowSetBytes(&shadow, stg,
                                                     MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX,
                                                     kZeroWrapTable, wrap_bytes);
                            wrap_bound_zero[wi] = true;
                            last_wrap_res_blk[wi] = MGL_BLOCK_ID_INVALID;
                        } else {
                            const MGLShadowBufferSlot& cur =
                                shadow.buffers[stg][MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX];
                            if (!wrap_bound_zero[wi] &&
                                cur_res_blk != MGL_BLOCK_ID_INVALID &&
                                last_wrap_res_blk[wi] == cur_res_blk &&
                                cur.valid && cur.is_bytes && cur.offset == wrap_bytes) {
                                shadow.stats.buffer_skipped++;
                                continue;
                            }
                            mglEncoderShadowSetBytes(&shadow, stg,
                                                     MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX,
                                                     wrap_tables[wi], wrap_bytes);
                            wrap_bound_zero[wi] = false;
                            last_wrap_res_blk[wi] = cur_res_blk;
                        }
                    }
                } else {
                    last_bound_res_buffers = 0u;
                }
            }
        }

        if (resources) {
            if (!uni_changed) {
                shadow.stats.buffer_skipped += last_bound_uni_buffers;
            } else {
                uint32_t bound_uni = 0u;
                const auto* uni = opBlock<MGLBlockUniforms>(op, MGL_BLK_UNIFORMS, lookup, block_store);
                if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID) {
                    void* mtl_uni = mglResourceTableGetObject(resources, uni->arena_buffer_id);
                    if (mtl_uni) {
                        constexpr uint32_t kV2UniformArenaSlot = MGL_SHADOW_MAX_BUFFERS - 1u;
                        if (uni->vs_size > 0u) {
                            mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                                      kV2UniformArenaSlot, mtl_uni,
                                                      uni->vs_offset);
                            bound_uni++;
                        }
                        if (uni->fs_size > 0u) {
                            mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_FRAGMENT,
                                                      kV2UniformArenaSlot, mtl_uni,
                                                      uni->fs_offset);
                            bound_uni++;
                        }
                    }
                }
                last_bound_uni_buffers = bound_uni;
            }
        }

        if (fb_for_scissor && resources &&
            (fb_changed || misc_changed || prog_changed || raster_changed ||
             uni_changed || forced_sample_id >= 0)) {
            bool origin_lower = false;
            const auto* misc = opBlock<MGLBlockMisc>(op, MGL_BLK_MISC, lookup, block_store);
            if (misc) origin_lower = (misc->flags & (1u << 3)) != 0u;
            /* Same choice as the legacy pass: flip Metal's point coord when
             * the sprite origin and the framebuffer's GL order disagree. */
            const int point_lower_left = (origin_lower != gl_order) ? 1 : 0;
            const int fragcoord_from_top = (!upper_left && !gl_order) ? 1 : 0;
            uint32_t num_samples = 1u;
            uint32_t sample_buffers = 0u;
            fbSampleParams(fb_for_scissor, num_samples, sample_buffers);
            float frag_params[5];
            mglRenderFillFragCoordSlot(
                1, 1, fb_for_scissor->height, fragcoord_from_top,
                num_samples, sample_buffers,
                forced_sample_id >= 0 ? 1 : 0,
                forced_sample_id >= 0 ? static_cast<uint32_t>(forced_sample_id) : 0u,
                point_lower_left, frag_params);
            mglEncoderShadowSetBytes(&shadow, MGL_SHADOW_STAGE_FRAGMENT,
                                     MGL_ABI_FRAG_COORD_PARAMS_BUFFER_INDEX,
                                     frag_params, sizeof(frag_params));
        }
        if (shadow.encoder && prog && (prog->flags & (1u << 19)) != 0u &&
            forced_sample_id < 0) {
            mglRenderV2PostDepthBind(shadow.encoder, nullptr, nullptr,
                                     ds_blk, fb_for_scissor, 0);
        }

        if (shadow.encoder && prog && (prog->flags & (1u << 16)) != 0u) {
            const uint64_t b_epoch = mglRenderV2BindlessEpoch();
            if (b_epoch != 0ull && b_epoch != last_bound_bindless_epoch) {
                void* bh_buf = mglRenderV2BindBindlessHeap(hooks.user, shadow.encoder);
                if (bh_buf) {
                    constexpr uint32_t kBindlessHeapSlot = 22u;
                    mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_FRAGMENT,
                                              kBindlessHeapSlot, bh_buf, 0u);
                    mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                              kBindlessHeapSlot, bh_buf, 0u);
                    last_bound_bindless_epoch = b_epoch;
                }
            }
        }

        last_bound_sv = op.sv;
        last_bound_valid = true;
        return true;
    }

    template <typename EmitFn>
    void runDrawWithEmulatedMS(const MGLHazardAction& act,
                               const MGLLoweredOp& op,
                               const MGLPacket* packets,
                               uint32_t packet_count,
                               uint32_t pkt_index,
                               const uint8_t* payload_base,
                               uint32_t payload_size,
                               MGLBlockLookupFn lookup,
                               const void* block_store,
                               const MGLBlockFramebuffer* fb_data,
                               bool is_mesh_gs,
                               bool skip_pso,
                               EmitFn&& emit_fn) {
        const auto* prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        const auto* misc = opBlock<MGLBlockMisc>(op, MGL_BLK_MISC, lookup, block_store);
        const auto* ds_blk = opBlock<MGLBlockDepthStencil>(op, MGL_BLK_DEPTH_STENCIL, lookup, block_store);
        uint32_t num_samples = 1u;
        uint32_t sample_buffers = 0u;
        fbSampleParams(fb_data, num_samples, sample_buffers);
        const bool sm_en = misc && ((misc->flags & (1u << 5)) != 0u);
        const uint32_t sm_val = misc ? misc->sample_mask : 0xFFFFFFFFu;
        if (num_samples <= 1u && sm_en && (sm_val & 1u) == 0u) {
            return;
        }
        const bool is_emul_ms =
            (num_samples > 1u) && resources && fb_data &&
            (mglRenderV2FramebufferIsEmulatedMS(resources, fb_data) != 0);
        const uint32_t all_mask =
            (num_samples >= 32u) ? 0xFFFFFFFFu : ((1u << num_samples) - 1u);
        const bool masked = sm_en && ((sm_val & all_mask) != all_mask);
        const bool prog_per_sample =
            prog && ((prog->flags & ((1u << 18) | (1u << 19))) != 0u);
        const bool sample_shading =
            (num_samples > 1u) && misc && ((misc->flags & (1u << 2)) != 0u) &&
            (misc->min_sample_shading > 0.0f) &&
            (static_cast<int>(std::ceil(misc->min_sample_shading *
                                        static_cast<float>(num_samples))) > 1);
        const bool need_post_depth = prog && ((prog->flags & (1u << 19)) != 0u);

        if (is_emul_ms && (prog_per_sample || sample_shading || masked)) {
            closeActivePass();
            if (masked && (sm_val & all_mask) == 0u) {
                return;
            }
            void* depth_snap = nullptr;
            void* stencil_snap = nullptr;
            if (need_post_depth) {
                mglRenderV2PostDepthSnapshotBegin(
                    current_cb, resources, fb_data, &depth_snap, &stencil_snap);
            }
            for (uint32_t s = 0u; s < num_samples; ++s) {
                if (masked && ((sm_val & (1u << s)) == 0u)) continue;
                MGLBlockFramebuffer fb_s = *fb_data;
                mglRenderV2FramebufferShiftSampleSlice(resources, &fb_s, s);
                MGLHazardAction loop_act = act;
                loop_act.need_end_pass = true;
                loop_act.target_pass_kind = MGL_PASS_RENDER;
                ensurePass(loop_act, op.sv.blk[MGL_BLK_FRAMEBUFFER], &fb_s,
                           false, nullptr, false);
                if (!bindRenderState(op, lookup, block_store, is_mesh_gs, &fb_s,
                                     skip_pso, static_cast<int>(s))) {
                    stats.draw_skipped_missing_pso++;
                    closeActivePass();
                    continue;
                }
                if (need_post_depth && shadow.encoder) {
                    mglRenderV2PostDepthBind(shadow.encoder, depth_snap,
                                             stencil_snap, ds_blk, &fb_s, 1);
                }
                emit_fn();
                closeActivePass();
            }
            mglRenderV2PostDepthSnapshotEnd(depth_snap, stencil_snap);
            return;
        }

        ensureRenderPass(act, op, packets, packet_count, pkt_index,
                         payload_base, payload_size, lookup, block_store,
                         fb_data, false, nullptr, is_mesh_gs || skip_pso);
        if (!bindRenderState(op, lookup, block_store, is_mesh_gs, fb_data,
                             skip_pso, -1)) {
            stats.draw_skipped_missing_pso++;
            return;
        }
        emit_fn();
    }
};

MGLExecutor* mglExecutorCreate(MGLResourceTable* resources,
                               MGLHazardTracker* hazard,
                               MGLMemoryPool* memory_pool,
                               MGLTimeline* timeline,
                               const MGLExecutorHooks* hooks) {
    auto* exec = new (std::nothrow) MGLExecutor();
    if (!exec) return nullptr;
    exec->resources = resources;
    exec->hazard = hazard;
    exec->memory_pool = memory_pool;
    exec->timeline = timeline;
    if (hooks) exec->hooks = *hooks;
    mglEncoderShadowReset(&exec->shadow, nullptr);
    return exec;
}

void mglExecutorDestroy(MGLExecutor* exec) {
    if (!exec) return;
    exec->closeActivePass();
    delete exec;
}

void mglExecutorBeginCommandBuffer(MGLExecutor* exec, void* mtl_command_buffer) {
    if (!exec) return;
    exec->closeActivePass();
    exec->current_cb = mtl_command_buffer;
    if (exec->hazard) {
        mglHazardTrackerBeginCommandBuffer(exec->hazard);
    }
}

void mglExecutorEndCommandBuffer(MGLExecutor* exec) {
    if (!exec) return;
    exec->closeActivePass();
    exec->current_cb = nullptr;
}

int mglExecutorExecutePackets(MGLExecutor* exec,
                              const MGLPacket* packets,
                              uint32_t packet_count,
                              const uint8_t* payload_base,
                              uint32_t payload_size,
                              MGLBlockLookupFn lookup,
                              const void* block_store) {
    if (!exec || (!packets && packet_count > 0)) return -1;

    MGLLoweredOpList op_list;
    for (uint32_t p = 0; p < packet_count; ++p) {
        exec->stats.packets_executed++;
        if (mglLowerPacket(&packets[p], payload_base, payload_size,
                           lookup, block_store, &op_list) != 0) {
            return -1;
        }
        for (uint32_t i = 0; i < op_list.count; ++i) {
            const MGLLoweredOp& op = op_list.ops[i];
            exec->stats.ops_executed++;

            switch (op.kind) {
                case MGL_OP_NOP:
                    break;

                case MGL_OP_RENDER_CLEAR: {
                    const MGLPayloadClear* clr = nullptr;
                    if (payload_base &&
                        op.payload_offset + sizeof(MGLPayloadClear) <= payload_size) {
                        clr = reinterpret_cast<const MGLPayloadClear*>(
                            payload_base + op.payload_offset);
                    }
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    if (clr && ((clr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) &&
                        exec->hooks.clear_rect_cb) {
                        exec->closeActivePass();
                        if (exec->current_cb && fb_data) {
                            exec->hooks.clear_rect_cb(exec->hooks.user, exec->current_cb,
                                                      fb_data, clr);
                        }
                        break;
                    }
                    exec->ensureRenderPass(act, op, packets, packet_count, p,
                                           payload_base, payload_size, lookup, block_store,
                                           fb_data, clr != nullptr, clr);
                    break;
                }

                case MGL_OP_RENDER_DRAW: {
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    const uint32_t instances =
                        static_cast<uint32_t>(op.arg2 > 0 ? op.arg2 : 1);
                    const auto* misc_draw = MGLExecutor::opBlock<MGLBlockMisc>(
                        op, MGL_BLK_MISC, lookup, block_store);
                    exec->runDrawWithEmulatedMS(
                        act, op, packets, packet_count, p,
                        payload_base, payload_size, lookup, block_store,
                        fb_data, false, false, [&]() {
                            exec->stampShaderDrawParams(
                                op, lookup, block_store,
                                misc_draw ? misc_draw->draw_id : 0u, 0);
                            if ((op.flags & MGL_PKT_FLAG_CULL_DISTANCE) &&
                                mglRenderV2IssueCullArrayDraw(
                                    &exec->shadow, op.prim_mode, op.arg0, op.arg1,
                                    instances, op.arg3)) {
                                exec->invalidateBoundState();
                                exec->stats.draws_issued++;
                                return;
                            }
                            if (glPrimNeedsEmulation(op.prim_mode) &&
                                mglRenderV2IssueEmulatedArrayDraw(
                                    exec->hooks.user, &exec->shadow, exec->memory_pool,
                                    exec->timeline, op.prim_mode, op.arg0, op.arg1,
                                    instances, op.arg3)) {
                                exec->invalidateBoundState();
                                exec->stats.draws_issued++;
                                return;
                            }
                            mglEncoderShadowDrawPrimitives(&exec->shadow,
                                                           glPrimToMtl(op.prim_mode),
                                                           op.arg0, op.arg1,
                                                           instances,
                                                           op.arg3);
                            exec->stats.draws_issued++;
                        });
                    break;
                }

                case MGL_OP_RENDER_DRAW_INDEXED: {
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    const void* ibo_mtl = nullptr;
                    if (exec->resources) {
                        const auto* vi = MGLExecutor::opBlock<MGLBlockVertexInput>(
                            op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
                        if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                            ibo_mtl = mglResourceTableGetObject(exec->resources, vi->element_buffer_id);
                        }
                    }
                    const uint32_t indexed_instances =
                        op.arg1 > 0 ? static_cast<uint32_t>(op.arg1) : 1u;
                    uint32_t indexed_base_inst = 0u;
                    if ((op.flags & MGL_PKT_FLAG_MESH_BASE) != 0u) {
                        (void)mglRenderV2TakeMeshBase(&indexed_base_inst);
                    }
                    if (!ibo_mtl) {
                        exec->stats.draw_skipped_missing_ibo++;
                        break;
                    }
                    const auto* misc = MGLExecutor::opBlock<MGLBlockMisc>(
                        op, MGL_BLK_MISC, lookup, block_store);
                    const bool restart_fixed = misc && ((misc->flags & (1u << 4)) != 0u);
                    const bool restart_active =
                        misc && (misc->primitive_restart_enable != 0u || restart_fixed);
                    /* Metal native indexed draw only restarts strip primitives with the
                     * fixed all-ones index; GL 4.6 §10.3.6 restarts every mode and
                     * supports arbitrary GL_PRIMITIVE_RESTART_INDEX. */
                    const bool native_strip_mode =
                        (op.prim_mode == 3u /* GL_LINE_STRIP */ ||
                         op.prim_mode == 5u /* GL_TRIANGLE_STRIP */);
                    const bool restart_needs_emul =
                        restart_active && (!native_strip_mode || !restart_fixed);
                    exec->runDrawWithEmulatedMS(
                        act, op, packets, packet_count, p,
                        payload_base, payload_size, lookup, block_store,
                        fb_data, false, false, [&]() {
                            exec->stampShaderDrawParams(
                                op, lookup, block_store,
                                misc ? misc->draw_id : 0u, op.arg2);
                            if ((op.flags & MGL_PKT_FLAG_CULL_DISTANCE) &&
                                mglRenderV2IssueCullIndexedDraw(
                                    &exec->shadow, op.prim_mode, indexed_instances,
                                    indexed_base_inst)) {
                                exec->invalidateBoundState();
                                exec->stats.draws_issued++;
                                return;
                            }
                            if ((glPrimNeedsEmulation(op.prim_mode) ||
                                 restart_needs_emul ||
                                 ((op.flags & MGL_PKT_FLAG_INDEX_U8) != 0u &&
                                  (op.flags & MGL_PKT_FLAG_INDEX_U32) == 0u))) {
                                if (mglRenderV2IssueEmulatedIndexedDraw(
                                        exec->hooks.user, &exec->shadow, exec->memory_pool,
                                        exec->timeline, op.prim_mode, op.flags, ibo_mtl,
                                        op.arg3, op.arg0, indexed_instances, op.arg2,
                                        indexed_base_inst,
                                        misc ? misc->primitive_restart_enable : 0u,
                                        misc ? ((misc->flags >> 4) & 1u) : 0u,
                                        misc ? misc->primitive_restart_index : 0u)) {
                                    exec->invalidateBoundState();
                                    exec->stats.draws_issued++;
                                    return;
                                }
                            }
                            mglEncoderShadowDrawIndexedPrimitives(&exec->shadow,
                                                                  glPrimToMtl(op.prim_mode),
                                                                  op.arg0,
                                                                  flagsToMtlIndexType(op.flags),
                                                                  ibo_mtl,
                                                                  op.arg3,
                                                                  indexed_instances,
                                                                  op.arg2,
                                                                  indexed_base_inst);
                            exec->stats.draws_issued++;
                        });
                    break;
                }

                case MGL_OP_RENDER_MULTI_DRAW_INDEXED: {
                    /* Sodium hot path: single packet, single state bind, tight draw loop. */
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    const void* ibo_mtl = nullptr;
                    if (exec->resources) {
                        const auto* vi = MGLExecutor::opBlock<MGLBlockVertexInput>(
                            op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
                        if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                            ibo_mtl = mglResourceTableGetObject(exec->resources, vi->element_buffer_id);
                        }
                    }
                    if (!ibo_mtl) {
                        exec->stats.draw_skipped_missing_ibo++;
                        break;
                    }
                    const uint32_t draw_count = op.arg0;
                    const uint32_t base_instance = op.arg1;
                    const uint32_t prim = glPrimToMtl(op.prim_mode);
                    const uint32_t idx_type = flagsToMtlIndexType(op.flags);
                    const auto* misc = MGLExecutor::opBlock<MGLBlockMisc>(
                        op, MGL_BLK_MISC, lookup, block_store);
                    const bool multi_restart_fixed = misc && ((misc->flags & (1u << 4)) != 0u);
                    const bool multi_restart_active =
                        misc && (misc->primitive_restart_enable != 0u || multi_restart_fixed);
                    const bool multi_native_strip =
                        (op.prim_mode == 3u /* GL_LINE_STRIP */ ||
                         op.prim_mode == 5u /* GL_TRIANGLE_STRIP */);
                    const bool needs_emul =
                        glPrimNeedsEmulation(op.prim_mode) ||
                        (multi_restart_active && (!multi_native_strip || !multi_restart_fixed)) ||
                        ((op.flags & MGL_PKT_FLAG_INDEX_U8) != 0u &&
                         (op.flags & MGL_PKT_FLAG_INDEX_U32) == 0u);
                    exec->runDrawWithEmulatedMS(
                        act, op, packets, packet_count, p,
                        payload_base, payload_size, lookup, block_store,
                        fb_data, false, false, [&]() {
                            if (payload_base &&
                                op.payload_offset + draw_count * sizeof(MGLPayloadMultiDrawIndexed) <= payload_size) {
                                const auto* items = reinterpret_cast<const MGLPayloadMultiDrawIndexed*>(
                                    payload_base + op.payload_offset);
                                for (uint32_t d = 0; d < draw_count; ++d) {
                                    if (items[d].count == 0) continue;
                                    exec->stampShaderDrawParams(op, lookup, block_store,
                                                                d, items[d].base_vertex);
                                    if (needs_emul &&
                                        mglRenderV2IssueEmulatedIndexedDraw(
                                            exec->hooks.user, &exec->shadow, exec->memory_pool,
                                            exec->timeline, op.prim_mode, op.flags, ibo_mtl,
                                            items[d].index_offset, items[d].count, 1u,
                                            items[d].base_vertex, base_instance,
                                            misc ? misc->primitive_restart_enable : 0u,
                                            misc ? ((misc->flags >> 4) & 1u) : 0u,
                                            misc ? misc->primitive_restart_index : 0u)) {
                                        exec->invalidateBoundState();
                                        exec->stats.draws_issued++;
                                        continue;
                                    }
                                    mglEncoderShadowDrawIndexedPrimitives(&exec->shadow,
                                                                          prim,
                                                                          items[d].count,
                                                                          idx_type,
                                                                          ibo_mtl,
                                                                          items[d].index_offset,
                                                                          1u,
                                                                          items[d].base_vertex,
                                                                          base_instance);
                                    exec->stats.draws_issued++;
                                }
                            }
                        });
                    exec->stats.multi_draw_batches++;
                    break;
                }

                case MGL_OP_RENDER_TESS: {
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    void* device = mglRenderV2MtlDevice(exec->hooks.user);
                    MGLV2TessScratch scratch{};
                    const int needs_tcs =
                        mglV2NativeTessNeedsTcs(&op, lookup, block_store);
                    if (needs_tcs) {
                        MGLHazardAction cact =
                            MGLHazardAction{false, false, false, MGL_PASS_COMPUTE, 1};
                        cact.need_end_pass = (exec->active_pass_kind != MGL_PASS_NONE);
                        exec->ensurePass(cact, MGL_BLOCK_ID_INVALID, nullptr,
                                         false, nullptr);
                        if (!exec->active_encoder ||
                            mglV2DispatchNativeTCS(exec->active_encoder,
                                                   exec->resources, &op, lookup,
                                                   block_store, device,
                                                   &scratch) != 0) {
                            mglV2TessScratchRelease(&scratch);
                            exec->stats.draw_skipped_missing_pso++;
                            break;
                        }
                    }
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    if (needs_tcs) {
                        act.need_end_pass = true;
                        act.need_memory_barrier_buffers = true;
                        act.target_pass_kind = MGL_PASS_RENDER;
                    }
                    exec->ensureRenderPass(act, op, packets, packet_count, p,
                                           payload_base, payload_size, lookup, block_store,
                                           fb_data, false, nullptr, true);
                    if (!exec->bindRenderState(op, lookup, block_store, false,
                                               fb_data, true)) {
                        mglV2TessScratchRelease(&scratch);
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    const int rc = mglV2EncodeNativeTessDraw(
                        &exec->shadow, exec->resources, exec->memory_pool, &op,
                        lookup, block_store, device,
                        needs_tcs ? &scratch : nullptr);
                    exec->invalidateBoundState();
                    mglV2TessScratchRelease(&scratch);
                    if (rc == 0)
                        exec->stats.draws_issued++;
                    else
                        exec->stats.draw_skipped_missing_pso++;
                    break;
                }

                case MGL_OP_RENDER_MESH_GS: {
                    /* Single-path Metal Mesh Shader GS lowering. */
                    int32_t plainWords[4] = {};
                    const bool havePlain =
                        (op.flags & MGL_PKT_FLAG_MESH_PLAIN) != 0u &&
                        mglRenderV2TakeMeshPlain(plainWords) != 0;
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensureRenderPass(act, op, packets, packet_count, p,
                                           payload_base, payload_size, lookup, block_store,
                                           fb_data, false, nullptr, true);
                    if (!exec->bindRenderState(op, lookup, block_store, true, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    exec->invalidateBoundState();
                    /* Bind general GS stage resources (stage 5) from MGLBlockResources
                     * onto MGL_SHADOW_STAGE_MESH (avoiding fixed mesh ABI slots >= 20
                     * when the dynamic mesh body uses them). */
                    if (exec->resources && lookup &&
                        op.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID) {
                        const auto* rb = static_cast<const MGLBlockResources*>(
                            lookup(block_store, MGL_BLK_RESOURCES,
                                   op.sv.blk[MGL_BLK_RESOURCES]));
                        const bool is_dyn_mesh =
                            (op.flags & MGL_PKT_FLAG_MESH_DYNAMIC) != 0u;
                        if (rb) {
                            const uint32_t tc = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
                                ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                            for (uint32_t i = 0u; i < tc; ++i) {
                                const MGLTextureBindingSlot& ts = rb->texture_slots[i];
                                if (ts.stage != MGL_V2_STAGE_GS) continue;
                                if (is_dyn_mesh && ts.metal_slot >= 20u) continue;
                                if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
                                    void* tm = mglResourceTableGetObject(exec->resources, ts.texture_id);
                                    if (tm) mglEncoderShadowSetTexture(&exec->shadow, MGL_SHADOW_STAGE_MESH, ts.metal_slot, tm);
                                }
                                if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
                                    void* sm = mglResourceTableGetObject(exec->resources, ts.sampler_id);
                                    if (sm) mglEncoderShadowSetSampler(&exec->shadow, MGL_SHADOW_STAGE_MESH, ts.metal_slot, sm);
                                }
                            }
                            const uint32_t bc = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
                                ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
                            for (uint32_t i = 0u; i < bc; ++i) {
                                const MGLBufferBindingSlot& bs = rb->buffer_slots[i];
                                if (bs.stage != MGL_V2_STAGE_GS) continue;
                                if (is_dyn_mesh && bs.metal_slot >= 20u) continue;
                                if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
                                    void* bm = mglResourceTableGetObject(exec->resources, bs.buffer_id);
                                    if (bm) mglEncoderShadowSetBuffer(&exec->shadow, MGL_SHADOW_STAGE_MESH, bs.metal_slot, bm, bs.offset);
                                }
                            }
                        }
                    }
                    uint32_t grid_x = 1u;
                    uint32_t grid_z = 1u;
                    if ((op.flags & MGL_PKT_FLAG_MESH_DYNAMIC) != 0u && exec->resources) {
                        const bool indexed = (op.flags & MGL_PKT_FLAG_MESH_INDEXED) != 0u;
                        const auto* vi =
                            (lookup && op.sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID)
                                ? static_cast<const MGLBlockVertexInput*>(
                                      lookup(block_store, MGL_BLK_VERTEX_INPUT,
                                             op.sv.blk[MGL_BLK_VERTEX_INPUT]))
                                : nullptr;
                        MGLMeshGSDrawInput draw{};
                        draw.prim_mode = op.prim_mode;
                        draw.indexed = indexed ? 1u : 0u;
                        draw.index_size = (op.flags & MGL_PKT_FLAG_INDEX_U8) ? 1u
                                        : (op.flags & MGL_PKT_FLAG_INDEX_U16) ? 2u
                                        : 4u;
                        draw.vertex_count = op.arg0;
                        draw.first_vertex = op.arg1;
                        draw.instance_count = indexed
                                            ? (op.arg3 > 0 ? static_cast<uint32_t>(op.arg3) : 1u)
                                            : (op.arg2 > 0 ? static_cast<uint32_t>(op.arg2) : 1u);
                        draw.base_instance = indexed ? 0u : static_cast<uint32_t>(op.arg3);
                        if (indexed && (op.flags & MGL_PKT_FLAG_MESH_BASE) != 0u) {
                            uint32_t noted = 0u;
                            if (mglRenderV2TakeMeshBase(&noted))
                                draw.base_instance = noted;
                        }
                        draw.base_vertex = indexed ? op.arg2 : 0;
                        if (lookup && op.sv.blk[MGL_BLK_MISC] != MGL_BLOCK_ID_INVALID) {
                            const auto* misc = static_cast<const MGLBlockMisc*>(
                                lookup(block_store, MGL_BLK_MISC, op.sv.blk[MGL_BLK_MISC]));
                            const auto* tessProg =
                                (op.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockProgram*>(
                                          lookup(block_store, MGL_BLK_PROGRAM,
                                                 op.sv.blk[MGL_BLK_PROGRAM]))
                                    : nullptr;
                            /* Patches ignore primitive restart:
                             * PRIMITIVE_RESTART_FOR_PATCHES_SUPPORTED is false. */
                            if (misc && misc->primitive_restart_enable &&
                                !(tessProg && (tessProg->flags & (1u << 11)) != 0u)) {
                                draw.restart_enable = 1u;
                                draw.restart_index = misc->primitive_restart_index;
                            }
                        }
                        MGLMeshGSProgramMeta meta{};
                        meta.invocations = 1u;
                        if (lookup && op.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                            const auto* invProg = static_cast<const MGLBlockProgram*>(
                                lookup(block_store, MGL_BLK_PROGRAM,
                                       op.sv.blk[MGL_BLK_PROGRAM]));
                            if (invProg) {
                                const uint64_t pk = invProg->executable_id[0]
                                                        ? invProg->executable_id[0]
                                                        : invProg->content_hash;
                                meta.invocations = mglRenderV2ProgramMeshInvocations(pk);
                                /* A pipeline stores the mesh function on the
                                 * geometry stage key, not the vertex key. */
                                if (meta.invocations == 1u &&
                                    invProg->executable_id[3] != 0u &&
                                    invProg->executable_id[3] != pk)
                                    meta.invocations = mglRenderV2ProgramMeshInvocations(
                                        invProg->executable_id[3]);
                            }
                        }
                        MGLMeshGSDispatchPlan plan{};
                        if (mglLowerBuildMeshGSPlan(&draw, vi, &meta, &plan) == 0 &&
                            !plan.empty_draw) {
                            if ((op.flags & MGL_PKT_FLAG_MESH_XFB) != 0u)
                                plan.params.xfb_enable = 1u;
                            if (lookup && op.sv.blk[MGL_BLK_RASTER] != MGL_BLOCK_ID_INVALID) {
                                const auto* raster = static_cast<const MGLBlockRaster*>(
                                    lookup(block_store, MGL_BLK_RASTER,
                                           op.sv.blk[MGL_BLK_RASTER]));
                                if (raster && (raster->flags & (1u << 5)) != 0u)
                                    plan.params.raster_discard = 1u;
                            }
                            uint32_t res = 0u, off = 0u;
                            void* cpu = nullptr;
                            void* params_cpu = nullptr;
                            if (mglRenderV2AllocUniformSlice(
                                    static_cast<uint32_t>(sizeof(plan.params)), 256u,
                                    &res, &off, &cpu) && cpu) {
                                std::memcpy(cpu, &plan.params, sizeof(plan.params));
                                params_cpu = cpu;
                                if (havePlain) {
                                    std::memcpy(
                                        static_cast<char *>(cpu) +
                                            offsetof(MGLMeshGSParams, plain_i32),
                                        plainWords, sizeof(plainWords));
                                }
                                if ((op.flags & MGL_PKT_FLAG_MESH_XFB_CULL) != 0u) {
                                    mglRenderV2NoteMeshXfbWrittenPtr(
                                        static_cast<char *>(cpu) +
                                        offsetof(MGLMeshGSParams, reserved));
                                }
                                void* pm = mglResourceTableGetObject(exec->resources, res);
                                if (pm) {
                                    mglEncoderShadowSetBuffer(
                                        &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                        MGL_MESH_GS_PARAMS_BUFFER_SLOT,
                                        pm, off);
                                }
                            }
                            if (vi) {
                                for (uint32_t b = 0; b < 2u && b < MGL_ABI_MAX_VERTEX_BINDINGS; ++b) {
                                    if (vi->bindings[b].buffer_id == MGL_RESOURCE_ID_INVALID)
                                        continue;
                                    void* bm = mglResourceTableGetObject(exec->resources,
                                                                         vi->bindings[b].buffer_id);
                                    if (bm) {
                                        mglEncoderShadowSetBuffer(
                                            &exec->shadow, MGL_SHADOW_STAGE_MESH, b,
                                            bm, 0u);
                                    }
                                }
                                if (vi->bindings[1].buffer_id == MGL_RESOURCE_ID_INVALID &&
                                    vi->bindings[0].buffer_id != MGL_RESOURCE_ID_INVALID) {
                                    void* bm = mglResourceTableGetObject(exec->resources,
                                                                         vi->bindings[0].buffer_id);
                                    if (bm) {
                                        mglEncoderShadowSetBuffer(
                                            &exec->shadow, MGL_SHADOW_STAGE_MESH, 1u,
                                            bm, 0u);
                                    }
                                }
                                if (indexed &&
                                    vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                                    void* ibm = mglResourceTableGetObject(exec->resources,
                                                                          vi->element_buffer_id);
                                    if (ibm) {
                                        mglEncoderShadowSetBuffer(
                                            &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                            MGL_MESH_GS_INDEX_BUFFER_SLOT,
                                            ibm, 0u);
                                    }
                                }
                            }
                            if (lookup && exec->resources &&
                                op.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                                const auto* meshProg = static_cast<const MGLBlockProgram*>(
                                    lookup(block_store, MGL_BLK_PROGRAM,
                                           op.sv.blk[MGL_BLK_PROGRAM]));
                                const uint32_t meshFlags = meshProg ? meshProg->flags : 0u;
                                if ((meshFlags & (1u << 6)) != 0u) {
                                    uint32_t sid = 0u, sbytes = 0u;
                                    if (mglRenderV2TakeMeshSsbo(&sid, &sbytes)) {
                                        if (sbytes != 0u && params_cpu) {
                                            *reinterpret_cast<uint32_t *>(
                                                static_cast<char *>(params_cpu) +
                                                offsetof(MGLMeshGSParams, reserved) +
                                                8u) = sbytes;
                                        }
                                        void* bm = mglResourceTableGetObject(exec->resources, sid);
                                        if (bm) {
                                            mglEncoderShadowSetBuffer(
                                                &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                                MGL_MESH_GS_SSBO_SLOT,
                                                bm, 0u);
                                        }
                                    }
                                }
                                if ((meshFlags & (1u << 10)) != 0u && lookup &&
                                    op.sv.blk[MGL_BLK_UNIFORMS] != MGL_BLOCK_ID_INVALID) {
                                    const auto* uni = static_cast<const MGLBlockUniforms*>(
                                        lookup(block_store, MGL_BLK_UNIFORMS,
                                               op.sv.blk[MGL_BLK_UNIFORMS]));
                                    if (uni &&
                                        uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID &&
                                        uni->vs_size > 0u) {
                                        void* um = mglResourceTableGetObject(
                                            exec->resources, uni->arena_buffer_id);
                                        if (um) {
                                            mglEncoderShadowSetBuffer(
                                                &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                                MGL_MESH_GS_USUM_SLOT,
                                                um, uni->vs_offset);
                                        }
                                    }
                                }
                                if ((meshFlags & (1u << 9)) != 0u) {
                                    uint32_t uid = 0u;
                                    if (mglRenderV2TakeMeshUbo(&uid)) {
                                        void* bm = mglResourceTableGetObject(exec->resources, uid);
                                        if (bm) {
                                            mglEncoderShadowSetBuffer(
                                                &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                                MGL_MESH_GS_UBO_SLOT,
                                                bm, 0u);
                                        }
                                    }
                                }
                                if ((meshFlags & ((1u << 12) | (1u << 13))) != 0u) {
                                    const uint32_t slots3[3] = {
                                        MGL_MESH_GS_IMAGE_SLOT, MGL_MESH_GS_TEX_SLOT,
                                        MGL_MESH_GS_SSBO_SLOT};
                                    const uint32_t slots8[8] = {
                                        MGL_MESH_GS_IMAGE_SLOT, MGL_MESH_GS_TEX_SLOT,
                                        MGL_MESH_GS_SSBO_SLOT, MGL_MESH_GS_UBO_SLOT,
                                        MGL_MESH_GS_USUM_SLOT, MGL_MESH_GS_ATOMIC_BUFFER_SLOT,
                                        MGL_MESH_GS_XFB_BUFFER1_SLOT, MGL_MESH_GS_XFB_BUFFER_SLOT};
                                    const uint32_t *slots = (meshFlags & (1u << 13)) ? slots8 : slots3;
                                    const uint32_t nslot = (meshFlags & (1u << 13)) ? 8u : 3u;
                                    for (uint32_t si = 0; si < nslot; ++si) {
                                        uint32_t iid = 0u;
                                        if (!mglRenderV2TakeMeshImage(&iid))
                                            break;
                                        void* tm = mglResourceTableGetObject(exec->resources, iid);
                                        if (tm) {
                                            mglEncoderShadowSetTexture(
                                                &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                                slots[si], tm);
                                        }
                                    }
                                }
                                if ((meshFlags & (1u << 7)) != 0u) {
                                    uint32_t iid = 0u;
                                    if (mglRenderV2TakeMeshImage(&iid)) {
                                        void* tm = mglResourceTableGetObject(exec->resources, iid);
                                        if (tm) {
                                            mglEncoderShadowSetTexture(
                                                &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                                MGL_MESH_GS_IMAGE_SLOT, tm);
                                        }
                                    }
                                }
                                if ((meshFlags & (1u << 8)) != 0u) {
                                    uint32_t tid = 0u, sid = 0u;
                                    if (mglRenderV2TakeMeshTex(&tid, &sid)) {
                                        void* tm = mglResourceTableGetObject(exec->resources, tid);
                                        void* sm = mglResourceTableGetObject(exec->resources, sid);
                                        if (tm) {
                                            mglEncoderShadowSetTexture(
                                                &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                                MGL_MESH_GS_TEX_SLOT, tm);
                                        }
                                        if (sm) {
                                            mglEncoderShadowSetSampler(
                                                &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                                MGL_MESH_GS_SAMPLER_SLOT, sm);
                                        }
                                    }
                                }
                            }
                            if ((op.flags & MGL_PKT_FLAG_MESH_ATOMIC) != 0u && exec->resources) {
                                uint32_t aid = 0u;
                                if (mglRenderV2TakeMeshAtomic(&aid)) {
                                    void* am = mglResourceTableGetObject(exec->resources, aid);
                                    if (am) {
                                        mglEncoderShadowSetBuffer(
                                            &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                            MGL_MESH_GS_ATOMIC_BUFFER_SLOT,
                                            am, 0u);
                                    }
                                }
                            }
                            if ((op.flags & MGL_PKT_FLAG_MESH_XFB_FN) != 0u && exec->resources) {
                                uint32_t xid = 0u, xoff = 0u, xid1 = 0u, xoff1 = 0u;
                                uint32_t xlimit = 0u;
                                const void* xbuf = nullptr;
                                const void* xbuf1 = nullptr;
                                if ((op.flags & MGL_PKT_FLAG_MESH_XFB) != 0u &&
                                    mglRenderV2TakeMeshXfb2(&xid, &xoff, &xid1, &xoff1,
                                                            &xlimit)) {
                                    if (xlimit != 0u && params_cpu) {
                                        *reinterpret_cast<uint32_t *>(
                                            static_cast<char *>(params_cpu) +
                                            offsetof(MGLMeshGSParams, reserved) + 4u) =
                                            xlimit;
                                    }
                                    xbuf = mglResourceTableGetObject(exec->resources, xid);
                                    if (xid1 != 0u) {
                                        xbuf1 = mglResourceTableGetObject(exec->resources, xid1);
                                    }
                                } else if (vi &&
                                           vi->bindings[0].buffer_id != MGL_RESOURCE_ID_INVALID) {
                                    void* bm = mglResourceTableGetObject(
                                        exec->resources, vi->bindings[0].buffer_id);
                                    if (bm) {
                                        xbuf = bm;
                                        xoff = 0u;
                                        if ((op.flags & MGL_PKT_FLAG_MESH_XFB2) != 0u) {
                                            xbuf1 = bm;
                                            xoff1 = 0u;
                                        }
                                    }
                                }
                                if (xbuf) {
                                    mglEncoderShadowSetBuffer(
                                        &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                        MGL_MESH_GS_XFB_BUFFER_SLOT, xbuf, xoff);
                                }
                                if (xbuf1) {
                                    mglEncoderShadowSetBuffer(
                                        &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                        MGL_MESH_GS_XFB_BUFFER1_SLOT, xbuf1, xoff1);
                                }
                            }
                            grid_x = plan.grid_x ? plan.grid_x : 1u;
                            grid_z = plan.grid_z ? plan.grid_z : 1u;
                        }
                    } else if (exec->resources) {
                        /* A dynamic mesh body also runs for indirect draws.
                         * A zero vertex count emits no primitives, so the
                         * compute expansion keeps those pixels. */
                        uint32_t res = 0u, off = 0u;
                        void* cpu = nullptr;
                        if (mglRenderV2AllocUniformSlice(
                                static_cast<uint32_t>(sizeof(MGLMeshGSParams)), 256u,
                                &res, &off, &cpu) && cpu) {
                            std::memset(cpu, 0, sizeof(MGLMeshGSParams));
                            void* pm = mglResourceTableGetObject(exec->resources, res);
                            if (pm) {
                                mglEncoderShadowSetBuffer(
                                    &exec->shadow, MGL_SHADOW_STAGE_MESH,
                                    MGL_MESH_GS_PARAMS_BUFFER_SLOT,
                                    pm, off);
                            }
                        }
                    }
                    mglEncoderShadowDrawMeshThreadgroups(&exec->shadow,
                                                         grid_x, 1u, grid_z,
                                                         1u, 1u, 1u,
                                                         32u, 1u, 1u);
                    exec->stats.mesh_gs_draws++;
                    break;
                }

                case MGL_OP_COMPUTE_DISPATCH: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_COMPUTE, 1};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->active_encoder) {
                        if (exec->hooks.dispatch_compute_blocks) {
                            const auto* prog =
                                (lookup && op.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockProgram*>(
                                          lookup(block_store, MGL_BLK_PROGRAM,
                                                 op.sv.blk[MGL_BLK_PROGRAM]))
                                    : nullptr;
                            const auto* rb =
                                (lookup && op.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockResources*>(
                                          lookup(block_store, MGL_BLK_RESOURCES,
                                                 op.sv.blk[MGL_BLK_RESOURCES]))
                                    : nullptr;
                            const auto* uni =
                                (lookup && op.sv.blk[MGL_BLK_UNIFORMS] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockUniforms*>(
                                          lookup(block_store, MGL_BLK_UNIFORMS,
                                                 op.sv.blk[MGL_BLK_UNIFORMS]))
                                    : nullptr;
                            exec->hooks.dispatch_compute_blocks(
                                exec->hooks.user, exec->active_encoder, prog, rb, uni,
                                op.arg0, op.arg1, op.arg3);
                        } else if (exec->hooks.dispatch_compute) {
                            exec->hooks.dispatch_compute(
                                exec->hooks.user, exec->active_encoder,
                                op.arg0, op.arg1, op.arg3);
                        }
                    }
                    exec->stats.compute_dispatches++;
                    break;
                }

                case MGL_OP_BLIT_COPY_BUFFER: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_copy_buffer && exec->active_encoder &&
                        exec->resources && payload_base &&
                        op.payload_offset + sizeof(MGLPayloadCopyBuf64) <= payload_size) {
                        const auto* cp = reinterpret_cast<const MGLPayloadCopyBuf64*>(
                            payload_base + op.payload_offset);
                        void* src_obj = mglResourceTableGetObject(exec->resources, cp->src);
                        void* dst_obj = mglResourceTableGetObject(exec->resources, cp->dst);
                        if (src_obj && dst_obj && cp->size > 0u) {
                            exec->hooks.blit_copy_buffer(exec->hooks.user, exec->active_encoder,
                                                         src_obj, cp->src_offset,
                                                         dst_obj, cp->dst_offset,
                                                         cp->size);
                        }
                    }
                    exec->stats.blit_copies++;
                    break;
                }

                case MGL_OP_RENDER_MULTI_DRAW: {
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    const uint32_t draw_count = op.arg0;
                    const uint32_t base_instance = op.arg1;
                    const uint32_t prim = glPrimToMtl(op.prim_mode);
                    const bool needs_emul = glPrimNeedsEmulation(op.prim_mode);
                    exec->runDrawWithEmulatedMS(
                        act, op, packets, packet_count, p,
                        payload_base, payload_size, lookup, block_store,
                        fb_data, false, false, [&]() {
                            if (payload_base &&
                                op.payload_offset + draw_count * sizeof(MGLPayloadMultiDraw) <= payload_size) {
                                const auto* items = reinterpret_cast<const MGLPayloadMultiDraw*>(
                                    payload_base + op.payload_offset);
                                for (uint32_t d = 0; d < draw_count; ++d) {
                                    if (items[d].count == 0) continue;
                                    exec->stampShaderDrawParams(op, lookup, block_store, d, 0);
                                    if (needs_emul &&
                                        mglRenderV2IssueEmulatedArrayDraw(
                                            exec->hooks.user, &exec->shadow, exec->memory_pool,
                                            exec->timeline, op.prim_mode, items[d].first,
                                            items[d].count, 1u, base_instance)) {
                                        exec->invalidateBoundState();
                                        exec->stats.draws_issued++;
                                        continue;
                                    }
                                    mglEncoderShadowDrawPrimitives(&exec->shadow,
                                                                   prim,
                                                                   items[d].first,
                                                                   items[d].count,
                                                                   1u,
                                                                   base_instance);
                                    exec->stats.draws_issued++;
                                }
                            }
                        });
                    exec->stats.multi_draw_batches++;
                    break;
                }

                case MGL_OP_BLIT_UPDATE_TEXTURE: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_update_texture && exec->active_encoder &&
                        exec->resources && payload_base &&
                        op.payload_offset + sizeof(MGLPayloadUpdateTex) <= payload_size) {
                        const auto* ut = reinterpret_cast<const MGLPayloadUpdateTex*>(
                            payload_base + op.payload_offset);
                        void* src_obj = mglResourceTableGetObject(exec->resources, ut->src_ring_buf);
                        void* dst_obj = mglResourceTableGetObject(exec->resources, ut->dst_tex);
                        if (src_obj && dst_obj &&
                            ut->width > 0u && ut->height > 0u && ut->depth > 0u) {
                            exec->hooks.blit_update_texture(
                                exec->hooks.user, exec->active_encoder,
                                src_obj, ut->src_offset,
                                ut->bytes_per_row, ut->bytes_per_image,
                                dst_obj, ut->level, ut->slice,
                                ut->x, ut->y, ut->z,
                                ut->width, ut->height, ut->depth);
                        }
                    }
                    exec->stats.blit_copies++;
                    break;
                }

                case MGL_OP_BLIT_GENERATE_MIPMAPS: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_generate_mipmaps && exec->active_encoder &&
                        exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                        void* tm = mglResourceTableGetObject(exec->resources, op.arg0);
                        if (tm) {
                            exec->hooks.blit_generate_mipmaps(
                                exec->hooks.user, exec->active_encoder, tm);
                        }
                    }
                    exec->stats.blit_copies++;
                    break;
                }

                case MGL_OP_MEMORY_BARRIER: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, true, true, exec->active_pass_kind, 0};
                    if (act.need_memory_barrier_buffers || act.need_memory_barrier_textures) {
                        exec->stats.barriers_emitted++;
                        if (exec->active_pass_kind == MGL_PASS_RENDER) {
                            /* On Apple TBDR GPUs, renderCommandEncoder->memoryBarrier
                             * does not flush fragment imageStore/SSBO/atomic writes to
                             * subsequent vertex/fragment draws across tiles. Ending the
                             * active render encoder within the same command buffer gives
                             * full hardware hazard synchronization with zero CPU stall. */
                            exec->closeActivePass();
                        } else if (exec->hooks.emit_barrier && exec->active_encoder) {
                            exec->hooks.emit_barrier(exec->hooks.user, exec->active_pass_kind,
                                                     exec->active_encoder,
                                                     act.need_memory_barrier_buffers,
                                                     act.need_memory_barrier_textures);
                        }
                    }
                    break;
                }

                case MGL_OP_RENDER_DRAW_INDIRECT: {
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    const void* indirect_mtl = nullptr;
                    if (exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                        indirect_mtl = mglResourceTableGetObject(exec->resources, op.arg0);
                    }
                    if (!indirect_mtl) {
                        exec->stats.draw_skipped_missing_indirect++;
                        break;
                    }
                    const void* ibo_mtl = nullptr;
                    if (op.arg2 != 0) {
                        if (exec->resources) {
                            const auto* vi = MGLExecutor::opBlock<MGLBlockVertexInput>(
                                op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
                            if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                                ibo_mtl = mglResourceTableGetObject(exec->resources, vi->element_buffer_id);
                            }
                        }
                        if (!ibo_mtl) {
                            exec->stats.draw_skipped_missing_ibo++;
                            break;
                        }
                    }
                    exec->runDrawWithEmulatedMS(
                        act, op, packets, packet_count, p,
                        payload_base, payload_size, lookup, block_store,
                        fb_data, false, false, [&]() {
                            exec->stampShaderDrawParams(op, lookup, block_store, op.arg3, 0);
                            if (op.arg2 != 0) {
                                mglEncoderShadowDrawIndexedPrimitivesIndirect(
                                    &exec->shadow, glPrimToMtl(op.prim_mode),
                                    flagsToMtlIndexType(op.flags), ibo_mtl, 0u,
                                    indirect_mtl, op.arg1);
                            } else {
                                mglEncoderShadowDrawPrimitivesIndirect(
                                    &exec->shadow, glPrimToMtl(op.prim_mode),
                                    indirect_mtl, op.arg1);
                            }
                            exec->stats.draws_issued++;
                        });
                    break;
                }

                case MGL_OP_COMPUTE_DISPATCH_INDIRECT: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_COMPUTE, 1};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->active_encoder && exec->hooks.dispatch_compute_indirect &&
                        exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                        void* im = mglResourceTableGetObject(exec->resources, op.arg0);
                        if (im) {
                            const auto* prog =
                                (lookup && op.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockProgram*>(
                                          lookup(block_store, MGL_BLK_PROGRAM,
                                                 op.sv.blk[MGL_BLK_PROGRAM]))
                                    : nullptr;
                            const auto* rb =
                                (lookup && op.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockResources*>(
                                          lookup(block_store, MGL_BLK_RESOURCES,
                                                 op.sv.blk[MGL_BLK_RESOURCES]))
                                    : nullptr;
                            const auto* uni =
                                (lookup && op.sv.blk[MGL_BLK_UNIFORMS] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockUniforms*>(
                                          lookup(block_store, MGL_BLK_UNIFORMS,
                                                 op.sv.blk[MGL_BLK_UNIFORMS]))
                                    : nullptr;
                            exec->hooks.dispatch_compute_indirect(
                                exec->hooks.user, exec->active_encoder,
                                prog, rb, uni, im, op.arg1);
                        }
                    }
                    exec->stats.compute_dispatches++;
                    break;
                }

                case MGL_OP_BLIT_FRAMEBUFFER: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1};
                    if (exec->hooks.blit_framebuffer_cb) {
                        (void)act;
                        exec->closeActivePass();
                        if (exec->current_cb && payload_base &&
                            op.payload_offset + sizeof(MGLPayloadBlit) <= payload_size) {
                            const auto* bl = reinterpret_cast<const MGLPayloadBlit*>(
                                payload_base + op.payload_offset);
                            const void* src_mtl = nullptr;
                            const void* dst_mtl = nullptr;
                            if (exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                                src_mtl = mglResourceTableGetObject(exec->resources, op.arg0);
                            }
                            if (exec->resources && op.arg1 != MGL_RESOURCE_ID_INVALID) {
                                dst_mtl = mglResourceTableGetObject(exec->resources, op.arg1);
                            }
                            exec->hooks.blit_framebuffer_cb(exec->hooks.user, exec->current_cb,
                                                            src_mtl, dst_mtl, bl);
                        }
                        exec->stats.blit_copies++;
                        break;
                    }
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_framebuffer && exec->active_encoder &&
                        payload_base &&
                        op.payload_offset + sizeof(MGLPayloadBlit) <= payload_size) {
                        const auto* bl = reinterpret_cast<const MGLPayloadBlit*>(
                            payload_base + op.payload_offset);
                        const void* src_mtl = nullptr;
                        const void* dst_mtl = nullptr;
                        if (exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                            src_mtl = mglResourceTableGetObject(exec->resources, op.arg0);
                        }
                        if (exec->resources && op.arg1 != MGL_RESOURCE_ID_INVALID) {
                            dst_mtl = mglResourceTableGetObject(exec->resources, op.arg1);
                        }
                        exec->hooks.blit_framebuffer(exec->hooks.user, exec->active_encoder,
                                                     src_mtl, dst_mtl, bl);
                    }
                    exec->stats.blit_copies++;
                    break;
                }

                case MGL_OP_QUERY_BEGIN:
                case MGL_OP_QUERY_END:
                case MGL_OP_QUERY_COUNTER: {
                    /* Sample queries require Metal's visibilityResultBuffer to
                     * be attached on MTLRenderPassDescriptor before opening the
                     * render encoder. Close any open pass on QUERY_BEGIN so
                     * subsequent draws open a visibility-enabled pass, and also
                     * close on QUERY_END so we do not call
                     * setVisibilityResultMode(Disabled, 0) mid-encoder (which
                     * zeroes slot 0 on Apple Silicon GPUs). */
                    if ((op.kind == MGL_OP_QUERY_BEGIN || op.kind == MGL_OP_QUERY_END) &&
                        (op.arg1 == 0x8914u /* GL_SAMPLES_PASSED */ ||
                         op.arg1 == 0x8C2Fu /* GL_ANY_SAMPLES_PASSED */ ||
                         op.arg1 == 0x8D6Au /* GL_ANY_SAMPLES_PASSED_CONSERVATIVE */)) {
                        exec->closeActivePass();
                    }
                    if (exec->hooks.query_control) {
                        void* render_enc =
                            (exec->active_pass_kind == MGL_PASS_RENDER)
                                ? exec->active_encoder
                                : nullptr;
                        exec->hooks.query_control(exec->hooks.user, op.kind,
                                                  exec->current_cb, render_enc,
                                                  op.arg0, op.arg1, op.arg3);
                    }
                    exec->stats.queries_executed++;
                    break;
                }

                case MGL_OP_XFB_CONTROL: {
                    if (exec->hooks.xfb_control) {
                        exec->hooks.xfb_control(exec->hooks.user, op.arg0, op.arg1);
                    }
                    exec->stats.xfb_ops++;
                    break;
                }

                case MGL_OP_SIGNAL_TIMELINE: {
                    constexpr uint64_t kFenceTicketBit = 1ull << 63;
                    if ((op.timeline_value & kFenceTicketBit) != 0u) {
                        /* Defer fence-sync tickets until the active pass naturally
                         * closes (or CB ends) so mid-pass glFenceSync calls (e.g.
                         * Sodium) do not split Apple Silicon TBDR RenderPasses. */
                        if (exec->active_pass_kind != MGL_PASS_NONE) {
                            exec->pending_fence_tickets.push_back(op.timeline_value);
                        } else {
                            const uint64_t sig_val = exec->hooks.resolve_fence_ticket
                                ? exec->hooks.resolve_fence_ticket(
                                      exec->hooks.user, op.timeline_value, exec->current_cb)
                                : 0u;
                            if (exec->memory_pool && sig_val > 0u) {
                                mglMemoryPoolMarkRingFence(exec->memory_pool, sig_val);
                            }
                        }
                        exec->stats.timeline_signals++;
                        break;
                    }
                    exec->closeActivePass();
                    const uint64_t sig_val = op.timeline_value;
                    if (exec->timeline && exec->current_cb && sig_val > 0u) {
                        mglTimelineEncodeSignal(exec->timeline, exec->current_cb, sig_val);
                    }
                    if (exec->memory_pool && sig_val > 0u) {
                        mglMemoryPoolMarkRingFence(exec->memory_pool, sig_val);
                    }
                    exec->stats.timeline_signals++;
                    break;
                }

                case MGL_OP_PRESENT: {
                    exec->closeActivePass();
                    if (exec->hooks.present_drawable && exec->current_cb) {
                        exec->hooks.present_drawable(exec->hooks.user, exec->current_cb);
                    }
                    exec->stats.presents++;
                    break;
                }
            }
        }
    }
    return 0;
}

MGLExecutorStats mglExecutorGetStats(const MGLExecutor* exec) {
    if (!exec) return MGLExecutorStats{};
    return exec->stats;
}

const MGLEncoderShadow* mglExecutorGetShadow(const MGLExecutor* exec) {
    if (!exec) return nullptr;
    return &exec->shadow;
}
