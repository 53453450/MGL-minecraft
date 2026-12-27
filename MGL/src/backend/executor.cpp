/* SPDX-License-Identifier: LGPL-3.0-only */
#include "executor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#include "lower_mesh_gs.h"

#include "mgl_pso_format_class.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_engine.h"

extern "C" void mglRenderNoteEmulatedMSColor(void* command_buffer,
                                              const void* texture,
                                              uint32_t base_slice,
                                              uint32_t samples);
extern "C" void mglRenderFlushEmulatedMSColor(void* command_buffer);
extern "C" void* mglRenderBindBindlessHeap(void* renderer, void* encoder);
extern "C" uint64_t mglRenderBindlessEpoch(void);
extern "C" uint64_t mglRenderSamplerGpuResourceId(const void* mtl_sampler);
extern "C" int mglRenderActivePassHasVisibility(void);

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

uint32_t vertexAttribByteSize(uint32_t gl_type, uint8_t size) {
    const uint32_t count = (size == 0u || size > 4u) ? 4u : static_cast<uint32_t>(size);
    switch (gl_type) {
        case 0x1400u: /* GL_BYTE */
        case 0x1401u: /* GL_UNSIGNED_BYTE */
            return count * 1u;
        case 0x1402u: /* GL_SHORT */
        case 0x1403u: /* GL_UNSIGNED_SHORT */
        case 0x140Bu: /* GL_HALF_FLOAT */
            return count * 2u;
        case 0x1404u: /* GL_INT */
        case 0x1405u: /* GL_UNSIGNED_INT */
        case 0x1406u: /* GL_FLOAT */
        case 0x140Cu: /* GL_FIXED */
            return count * 4u;
        case 0x140Au: /* GL_DOUBLE */
            return count * 8u;
        case 0x8368u: /* GL_UNSIGNED_INT_2_10_10_10_REV */
        case 0x8D9Fu: /* GL_INT_2_10_10_10_REV */
        case 0x8C3Bu: /* GL_UNSIGNED_INT_10F_11F_11F_REV */
            return 4u;
        default:
            return 0u;
    }
}

bool computeBindingAttribEnd(const MGLBlockVertexInput* vtx,
                             uint32_t bi,
                             uint64_t* out_max_end) {
    if (!vtx || !out_max_end) return false;
    uint32_t mask = vtx->enabled_attrib_mask;
    uint64_t max_end = 0u;
    bool any = false;
    while (mask != 0u) {
        const uint32_t loc = static_cast<uint32_t>(__builtin_ctz(mask));
        mask &= mask - 1u;
        if (loc >= MGL_ABI_MAX_VERTEX_ATTRIBS) break;
        const MGLVertexAttribDesc& a = vtx->attribs[loc];
        if ((a.flags & 1u) == 0u || a.binding_index != bi) continue;
        const uint32_t bytes = vertexAttribByteSize(a.gl_type, a.size);
        if (bytes == 0u) return false;
        const uint64_t end = static_cast<uint64_t>(a.relative_offset) + bytes;
        if (end < a.relative_offset) return false;
        if (end > max_end) max_end = end;
        any = true;
    }
    if (!any) return false;
    *out_max_end = max_end;
    return true;
}

/* Lock-free-fast-path ring tracking external Metal texture mutations outside
 * the packet stream (replaceRegion, direct slice clears). */
static constexpr uint64_t kExtTexWriteRingSize = 64u;
struct ExtTexWriteEvent {
    uint64_t    seq = 0u;
    const void *mtl_tex = nullptr;
};
static std::atomic<uint64_t> g_ext_tex_write_epoch{0u};
static std::mutex            g_ext_tex_write_mu;
static ExtTexWriteEvent      g_ext_tex_write_ring[kExtTexWriteRingSize];

}  // namespace

extern "C" void mglExecutorNoteExternalTextureWrite(const void *mtl_tex) {
    std::lock_guard<std::mutex> lock(g_ext_tex_write_mu);
    const uint64_t seq = g_ext_tex_write_epoch.load(std::memory_order_relaxed) + 1u;
    ExtTexWriteEvent &slot = g_ext_tex_write_ring[seq & (kExtTexWriteRingSize - 1u)];
    slot.seq = seq;
    slot.mtl_tex = mtl_tex;
    g_ext_tex_write_epoch.store(seq, std::memory_order_release);
}

struct MGLExecutor {
    MGLResourceTable *resources = nullptr;
    MGLHazardTracker *hazard = nullptr;
    MGLMemoryPool    *memory_pool = nullptr;
    MGLTimeline      *timeline = nullptr;
    MGLExecutorHooks  hooks{};

    void            *current_cb = nullptr;
    void            *active_encoder = nullptr;
    MGLPassKind      active_pass_kind = MGL_PASS_NONE;
    MGLBlockId       active_fb_blk = MGL_BLOCK_ID_INVALID;
    MGLEncoderShadow shadow{};
    MGLExecutorStats stats{};
    bool             wrap_bound_zero[2] = {false, false};
    MGLBlockId       last_wrap_res_blk[2] = {MGL_BLOCK_ID_INVALID, MGL_BLOCK_ID_INVALID};
    uint32_t         last_res_stage_wrap_mask = 0u;
    bool             last_frag_params_valid = false;
    float            last_frag_params[6] = {};
    bool             active_omit_depth = false;
    bool             active_omit_stencil = false;
    bool             last_bound_valid = false;
    bool             last_bound_pso_valid = false;
    bool             last_bound_pso_mesh_gs = false;
    MGLPsoKey        last_bound_pso_key{};
    bool             last_bound_ds_valid = false;
    uint64_t         last_bound_ds_hash = 0u;
    bool             last_bound_upper_left = false;
    uint64_t         last_bound_replace_epoch = 0u;
    uint64_t         last_bound_bindless_epoch = 0u;
    uint32_t         last_bound_vtx_buffers = 0u;
    uint32_t         last_bound_res_buffers = 0u;
    uint32_t         last_bound_uni_buffers = 0u;
    MGLStateVector   last_bound_sv{};
    struct PendingAttachmentClear {
        MGLResourceId tex_id = MGL_RESOURCE_ID_INVALID;
        uint32_t      level = 0u;
        uint32_t      layer = 0u;
        uint8_t       aspect = 0u;      /* 0=color, 1=depth, 2=stencil */
        uint8_t       value_kind = 0u;  /* 0=float, 1=sint, 2=uint */
        uint8_t       force_linear = 0u;
        uint8_t       pad = 0u;
        uint32_t      gl_format = 0u;
        float         color[4] = {};
        int32_t       icolor[4] = {};
        uint32_t      ucolor[4] = {};
        float         depth = 1.0f;
        uint32_t      stencil = 0u;
    };

    std::vector<uint64_t> pending_fence_tickets;
    std::vector<uint8_t>  hoisted_skip;
    std::vector<PendingAttachmentClear> pending_clears;
    uint64_t                            pending_clears_gen = 0u;
    MGLBlockId                          last_pclr_checked_res_blk = MGL_BLOCK_ID_INVALID;
    uint64_t                            last_pclr_checked_gen = 0u;
    std::vector<PendingAttachmentClear> clean_cleared;
    bool                pending_default_clear_valid = false;
    MGLBlockFramebuffer pending_default_clear_fb{};
    MGLPayloadClear     pending_default_clear{};
    uint64_t         last_ext_tex_write_epoch = 0u;
    uint64_t         last_clean_replace_epoch = 0u;
    MGLBlockFramebuffer active_fb_snapshot{};
    bool             active_fb_snapshot_valid = false;
    const char      *next_pass_reason = "new";
    uint64_t         last_cb_signal_val = 0u;

    void setNextPassReason(const char* r) {
        if (!r || !r[0]) return;
        if (active_pass_kind == MGL_PASS_NONE && std::strcmp(next_pass_reason, "new") != 0) {
            return;
        }
        next_pass_reason = r;
    }

    static const char* splitReasonName(uint8_t r) {
        switch (r) {
            case MGL_HZ_SPLIT_KIND:     return "kind";
            case MGL_HZ_SPLIT_FB:       return "fb";
            case MGL_HZ_SPLIT_CLEAR:    return "clr";
            case MGL_HZ_SPLIT_HAZARD:   return "hz";
            case MGL_HZ_SPLIT_PARANOID: return "para";
            default:                    return "new";
        }
    }

    static int colorAttForDrawSlot(const MGLBlockFramebuffer* fb, uint32_t slot) {
        if (!fb) return -1;
        if (fb->is_default_fbo) return (slot == 0u) ? 0 : -1;
        if (fb->draw_buffer_count > 0u) {
            if (slot >= fb->draw_buffer_count || slot >= MGL_ABI_MAX_COLOR_ATTACHMENTS)
                return -1;
            const uint8_t att = fb->draw_buffers[slot];
            if (att >= MGL_ABI_MAX_COLOR_ATTACHMENTS) return -1;
            if ((fb->color_attachment_mask & (1u << att)) == 0u) return -1;
            return static_cast<int>(att);
        }
        if (slot >= MGL_ABI_MAX_COLOR_ATTACHMENTS) return -1;
        return ((fb->color_attachment_mask & (1u << slot)) != 0u)
            ? static_cast<int>(slot) : -1;
    }

    static bool passDiagTakeSlot() {
        static const bool kPassDiag =
            std::getenv("MGL_PASS_DIAG") && std::getenv("MGL_PASS_DIAG")[0] == '1';
        if (!kPassDiag) return false;
        static std::atomic<int> s_diag_budget{80};
        return s_diag_budget.fetch_sub(1, std::memory_order_relaxed) > 0;
    }

    static bool isSrgbGlFormat(uint32_t fmt) {
        switch (fmt) {
            case 0x8C40u: /* GL_SRGB */
            case 0x8C41u: /* GL_SRGB8 */
            case 0x8C42u: /* GL_SRGB_ALPHA */
            case 0x8C43u: /* GL_SRGB8_ALPHA8 */
            case 0x8C48u: /* GL_SLUMINANCE_ALPHA */
            case 0x8C4Au: /* GL_SLUMINANCE */
            case 0x8C4Cu: /* GL_COMPRESSED_SRGB */
            case 0x8C4Du: /* GL_COMPRESSED_SRGB_ALPHA */
            case 0x8C4Eu: /* GL_COMPRESSED_SRGB_S3TC_DXT1_EXT */
            case 0x8C4Fu: /* GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT */
            case 0x8E8Du: /* GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM */
            case 0x9275u: /* GL_COMPRESSED_SRGB8_ETC2 */
            case 0x9277u: /* GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2 */
            case 0x9279u: /* GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC */
                return true;
            default:
                return false;
        }
    }

    static bool sameAttachmentSubres(const MGLColorAttachmentDesc& a,
                                     const MGLColorAttachmentDesc& b) {
        if (a.texture_id != b.texture_id ||
            a.level != b.level ||
            a.layer != b.layer ||
            a.layered != b.layered ||
            a.gl_format != b.gl_format ||
            a.srgb != b.srgb ||
            (a.pad[1] & 1u) != (b.pad[1] & 1u)) {
            return false;
        }
        if (isSrgbGlFormat(a.gl_format) &&
            (a.pad[1] & 2u) != (b.pad[1] & 2u)) {
            return false;
        }
        return true;
    }

    static bool activePassHasDepth(const MGLBlockFramebuffer& snap) {
        return snap.is_default_fbo
            ? ((snap.is_default_fbo & 2u) == 0u)
            : (snap.depth.texture_id != MGL_RESOURCE_ID_INVALID);
    }

    static bool activePassHasStencil(const MGLBlockFramebuffer& snap) {
        return snap.is_default_fbo
            ? ((snap.is_default_fbo & 4u) == 0u)
            : (snap.stencil.texture_id != MGL_RESOURCE_ID_INVALID);
    }

    bool opNeedsDepth(const MGLLoweredOp& op,
                      MGLBlockLookupFn lookup,
                      const void* block_store,
                      bool has_clear,
                      const MGLPayloadClear* clear_data,
                      bool force_keep_ds) const {
        if (force_keep_ds) return true;
        if (has_clear && clear_data && ((clear_data->clear_mask & 0x0100u) != 0u)) return true;
        const auto* op_prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        if (op_prog && ((op_prog->flags & (1u << 27)) != 0u)) return true;
        return op.ds_key.depth_test_enable != 0u &&
               (op.ds_key.depth_write_enable != 0u ||
                op.ds_key.depth_func != 0x0207u /* GL_ALWAYS */);
    }

    bool opNeedsStencil(const MGLLoweredOp& op,
                        MGLBlockLookupFn lookup,
                        const void* block_store,
                        bool has_clear,
                        const MGLPayloadClear* clear_data,
                        bool force_keep_ds) const {
        (void)lookup; (void)block_store;
        if (force_keep_ds) return true;
        if (has_clear && clear_data && ((clear_data->clear_mask & 0x0400u) != 0u)) return true;
        return op.ds_key.stencil_test_enable != 0u;
    }

    bool pendingClearsOverlapActiveFB(const MGLBlockFramebuffer* fb_data) const {
        if (!fb_data) return false;
        const bool active_has_d = active_fb_snapshot_valid
            ? activePassHasDepth(active_fb_snapshot)
            : !active_omit_depth;
        const bool active_has_s = active_fb_snapshot_valid
            ? activePassHasStencil(active_fb_snapshot)
            : !active_omit_stencil;
        if (fb_data->is_default_fbo) {
            if (!pending_default_clear_valid) return false;
            const uint32_t m = pending_default_clear.clear_mask;
            return ((m & 0x4000u) != 0u) ||
                   (((m & 0x0100u) != 0u) && active_has_d) ||
                   (((m & 0x0400u) != 0u) && active_has_s);
        }
        if (pending_clears.empty()) return false;
        const uint32_t active_mask = activeColorAttachmentMask(fb_data);
        for (const PendingAttachmentClear& pc : pending_clears) {
            if (pc.aspect == 0u) {
                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                    if ((active_mask & (1u << ci)) != 0u &&
                        texturesAlias(fb_data->color[ci].texture_id, pc.tex_id)) {
                        return true;
                    }
                }
            } else if (pc.aspect == 1u && active_has_d &&
                       texturesAlias(fb_data->depth.texture_id, pc.tex_id)) {
                return true;
            } else if (pc.aspect == 2u && active_has_s &&
                       texturesAlias(fb_data->stencil.texture_id, pc.tex_id)) {
                return true;
            }
        }
        return false;
    }

    static bool sameShapeAsActive(const MGLBlockFramebuffer& snap,
                                  const MGLBlockFramebuffer& fb) {
        return snap.width == fb.width &&
               snap.height == fb.height &&
               snap.samples == fb.samples &&
               snap.default_layers == fb.default_layers &&
               ((snap.is_default_fbo & 1u) != 0u) == ((fb.is_default_fbo & 1u) != 0u);
    }

    bool sameColorAndShapeAsActive(const MGLBlockFramebuffer& snap,
                                   const MGLBlockFramebuffer& fb) const {
        if (!sameShapeAsActive(snap, fb)) {
            return false;
        }
        if (snap.is_default_fbo) {
            return snap.color[0].texture_id == fb.color[0].texture_id;
        }
        bool any_color = false;
        for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
            const int sa = colorAttForDrawSlot(&snap, slot);
            const int fa = colorAttForDrawSlot(&fb, slot);
            const bool sh = (sa >= 0 && snap.color[sa].texture_id != MGL_RESOURCE_ID_INVALID);
            const bool fh = (fa >= 0 && fb.color[fa].texture_id != MGL_RESOURCE_ID_INVALID);
            if (sh != fh) return false;
            if (sh) {
                if (!sameAttachmentSubres(snap.color[sa], fb.color[fa])) return false;
                any_color = true;
            }
        }
        if (!any_color) {
            return activePassHasDepth(snap) &&
                   fb.depth.texture_id != MGL_RESOURCE_ID_INVALID &&
                   sameAttachmentSubres(snap.depth, fb.depth);
        }
        return true;
    }

    static void diagLogFBCompare(const char* tag,
                                 MGLBlockId active_blk,
                                 MGLBlockId new_blk,
                                 const MGLBlockFramebuffer& s,
                                 const MGLBlockFramebuffer& f) {
        if (!passDiagTakeSlot()) return;
        std::fprintf(stderr,
                     "[MGL_PASS_DIAG] %s active_blk=%u new_blk=%u "
                     "s(%ux%u smp=%u dl=%u def=%u cm=0x%x dbc=%u db=%u,%u c0=%u/l%u/z%u/ly%u/fmt=0x%x/srgb=%u/p1=0x%x d=%u/l%u/z%u/fmt=0x%x/p1=0x%x) "
                     "f(%ux%u smp=%u dl=%u def=%u cm=0x%x dbc=%u db=%u,%u c0=%u/l%u/z%u/ly%u/fmt=0x%x/srgb=%u/p1=0x%x d=%u/l%u/z%u/fmt=0x%x/p1=0x%x)\n",
                     tag, active_blk, new_blk,
                     s.width, s.height, s.samples, s.default_layers, s.is_default_fbo,
                     s.color_attachment_mask, s.draw_buffer_count, s.draw_buffers[0], s.draw_buffers[1],
                     s.color[0].texture_id, s.color[0].level, s.color[0].layer, s.color[0].layered,
                     s.color[0].gl_format, s.color[0].srgb, s.color[0].pad[1],
                     s.depth.texture_id, s.depth.level, s.depth.layer, s.depth.gl_format, s.depth.pad[1],
                     f.width, f.height, f.samples, f.default_layers, f.is_default_fbo,
                     f.color_attachment_mask, f.draw_buffer_count, f.draw_buffers[0], f.draw_buffers[1],
                     f.color[0].texture_id, f.color[0].level, f.color[0].layer, f.color[0].layered,
                     f.color[0].gl_format, f.color[0].srgb, f.color[0].pad[1],
                     f.depth.texture_id, f.depth.level, f.depth.layer, f.depth.gl_format, f.depth.pad[1]);
    }

    bool isFBCompatibleWithActivePass(const MGLLoweredOp& op,
                                      const MGLBlockFramebuffer* fb_data,
                                      MGLBlockLookupFn lookup,
                                      const void* block_store,
                                      bool has_clear = false,
                                      const MGLPayloadClear* clear_data = nullptr,
                                      bool force_keep_ds = false,
                                      const char** out_reason = nullptr) const {
        if (active_pass_kind != MGL_PASS_RENDER || has_clear) {
            if (out_reason) *out_reason = has_clear ? "clr" : "fb";
            return false;
        }
        if (!active_fb_snapshot_valid || !fb_data) {
            const bool same_blk = (op.sv.blk[MGL_BLK_FRAMEBUFFER] == active_fb_blk);
            if (!same_blk && out_reason) *out_reason = "fb";
            return same_blk;
        }
        if (pendingClearsOverlapActiveFB(fb_data)) {
            if (out_reason) *out_reason = "pclr";
            if (op.sv.blk[MGL_BLK_FRAMEBUFFER] != active_fb_blk) {
                diagLogFBCompare("compat_fail:pclr", active_fb_blk,
                                 op.sv.blk[MGL_BLK_FRAMEBUFFER], active_fb_snapshot, *fb_data);
            }
            return false;
        }
        const bool need_d = opNeedsDepth(op, lookup, block_store, has_clear, clear_data, force_keep_ds);
        const bool need_s = opNeedsStencil(op, lookup, block_store, has_clear, clear_data, force_keep_ds);
        const bool active_has_d = activePassHasDepth(active_fb_snapshot);
        const bool active_has_s = activePassHasStencil(active_fb_snapshot);
        if ((!active_has_d && need_d) || (!active_has_s && need_s)) {
            if (out_reason) *out_reason = "ds";
            if (op.sv.blk[MGL_BLK_FRAMEBUFFER] != active_fb_blk && passDiagTakeSlot()) {
                std::fprintf(stderr,
                             "[MGL_PASS_DIAG] compat_fail:ds active_blk=%u new_blk=%u act_d=%d need_d=%d act_s=%d need_s=%d\n",
                             active_fb_blk, op.sv.blk[MGL_BLK_FRAMEBUFFER],
                             active_has_d, need_d, active_has_s, need_s);
            }
            return false;
        }
        if (op.sv.blk[MGL_BLK_FRAMEBUFFER] == active_fb_blk) {
            return true;
        }
        if (!sameColorAndShapeAsActive(active_fb_snapshot, *fb_data)) {
            if (out_reason) *out_reason = "fb";
            return false;
        }
        if (active_fb_snapshot.is_default_fbo) {
            if (active_has_d && ((fb_data->is_default_fbo & 2u) != 0u)) {
                if (out_reason) *out_reason = "ds";
                return false;
            }
            if (active_has_s && ((fb_data->is_default_fbo & 4u) != 0u)) {
                if (out_reason) *out_reason = "ds";
                return false;
            }
            return true;
        }
        if (active_has_d) {
            if (fb_data->depth.texture_id == MGL_RESOURCE_ID_INVALID) {
                if (need_d) {
                    if (out_reason) *out_reason = "ds";
                    return false;
                }
                /* Color-only FBO with depth unused: merge into active depth pass;
                 * bindRenderState injects active_fb_snapshot.depth into the PSO key
                 * and forces depth compare=Always, write=false. */
            } else if (!sameAttachmentSubres(active_fb_snapshot.depth, fb_data->depth)) {
                if (out_reason) *out_reason = "ds";
                diagLogFBCompare("compat_fail:depth_subres", active_fb_blk,
                                 op.sv.blk[MGL_BLK_FRAMEBUFFER], active_fb_snapshot, *fb_data);
                return false;
            }
        }
        if (active_has_s) {
            if (fb_data->stencil.texture_id == MGL_RESOURCE_ID_INVALID) {
                if (need_s) {
                    if (out_reason) *out_reason = "ds";
                    return false;
                }
            } else if (!sameAttachmentSubres(active_fb_snapshot.stencil, fb_data->stencil)) {
                if (out_reason) *out_reason = "ds";
                diagLogFBCompare("compat_fail:stencil_subres", active_fb_blk,
                                 op.sv.blk[MGL_BLK_FRAMEBUFFER], active_fb_snapshot, *fb_data);
                return false;
            }
        }
        return true;
    }

    bool isPacketFBCompatibleForHoistSkip(const MGLPacket& pkt,
                                          MGLBlockLookupFn lookup,
                                          const void* block_store) const {
        if (active_pass_kind != MGL_PASS_RENDER || !active_fb_snapshot_valid || !lookup) {
            return false;
        }
        if (pkt.sv.blk[MGL_BLK_FRAMEBUFFER] == active_fb_blk) return true;
        const auto* fb = static_cast<const MGLBlockFramebuffer*>(
            lookup(block_store, MGL_BLK_FRAMEBUFFER, pkt.sv.blk[MGL_BLK_FRAMEBUFFER]));
        if (!fb || !sameColorAndShapeAsActive(active_fb_snapshot, *fb)) return false;
        const auto* prog = (pkt.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID)
            ? static_cast<const MGLBlockProgram*>(
                  lookup(block_store, MGL_BLK_PROGRAM, pkt.sv.blk[MGL_BLK_PROGRAM]))
            : nullptr;
        const bool prog_writes_depth = prog && ((prog->flags & (1u << 27)) != 0u);
        if (activePassHasDepth(active_fb_snapshot)) {
            if (active_fb_snapshot.is_default_fbo) {
                if ((fb->is_default_fbo & 2u) != 0u) return false;
            } else if (fb->depth.texture_id == MGL_RESOURCE_ID_INVALID) {
                if (prog_writes_depth) return false;
                if (pkt.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID) {
                    const auto* ds = static_cast<const MGLBlockDepthStencil*>(
                        lookup(block_store, MGL_BLK_DEPTH_STENCIL, pkt.sv.blk[MGL_BLK_DEPTH_STENCIL]));
                    if (!ds || (ds->depth_test_enable != 0u &&
                                (ds->depth_write_enable != 0u || ds->depth_func != 0x0207u))) {
                        return false;
                    }
                } else {
                    return false;
                }
            } else if (!sameAttachmentSubres(active_fb_snapshot.depth, fb->depth)) {
                return false;
            }
        } else if (prog_writes_depth) {
            return false;
        } else if (pkt.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID) {
            const auto* ds = static_cast<const MGLBlockDepthStencil*>(
                lookup(block_store, MGL_BLK_DEPTH_STENCIL, pkt.sv.blk[MGL_BLK_DEPTH_STENCIL]));
            if (!ds || (ds->depth_test_enable != 0u &&
                        (ds->depth_write_enable != 0u || ds->depth_func != 0x0207u))) {
                return false;
            }
        }
        if (activePassHasStencil(active_fb_snapshot)) {
            if (active_fb_snapshot.is_default_fbo) {
                if ((fb->is_default_fbo & 4u) != 0u) return false;
            } else if (fb->stencil.texture_id == MGL_RESOURCE_ID_INVALID) {
                if (pkt.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID) {
                    const auto* ds = static_cast<const MGLBlockDepthStencil*>(
                        lookup(block_store, MGL_BLK_DEPTH_STENCIL, pkt.sv.blk[MGL_BLK_DEPTH_STENCIL]));
                    if (!ds || ds->stencil_test_enable != 0u) {
                        return false;
                    }
                } else {
                    return false;
                }
            } else if (!sameAttachmentSubres(active_fb_snapshot.stencil, fb->stencil)) {
                return false;
            }
        } else if (pkt.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID) {
            const auto* ds = static_cast<const MGLBlockDepthStencil*>(
                lookup(block_store, MGL_BLK_DEPTH_STENCIL, pkt.sv.blk[MGL_BLK_DEPTH_STENCIL]));
            if (!ds || ds->stencil_test_enable != 0u) return false;
        }
        return true;
    }

    bool isClearFBCompatibleWithActivePass(const MGLBlockFramebuffer& snap,
                                           const MGLBlockFramebuffer& fb,
                                           const MGLPayloadClear& clr,
                                           bool log_diag = false) const {
        const bool want_c = (clr.clear_mask & 0x4000u) != 0u;
        const bool want_d = (clr.clear_mask & 0x0100u) != 0u;
        const bool want_s = (clr.clear_mask & 0x0400u) != 0u;
        if (want_c) {
            if (!sameColorAndShapeAsActive(snap, fb)) {
                if (log_diag) {
                    diagLogFBCompare("inline_clr:shape_or_color", active_fb_blk, 0u, snap, fb);
                }
                return false;
            }
        } else {
            /* Depth/stencil-only clears (e.g. MC's depth-only FBO cm=0x0) only
             * touch depth/stencil and do not require matching color attachments. */
            if (!sameShapeAsActive(snap, fb)) {
                if (log_diag) {
                    diagLogFBCompare("inline_clr:shape", active_fb_blk, 0u, snap, fb);
                }
                return false;
            }
        }
        if (want_d) {
            if (!activePassHasDepth(snap)) {
                if (log_diag && passDiagTakeSlot()) {
                    std::fprintf(stderr,
                                 "[MGL_PASS_DIAG] inline_clr:no_active_depth active_blk=%u mask=0x%x\n",
                                 active_fb_blk, clr.clear_mask);
                }
                return false;
            }
            if (!snap.is_default_fbo &&
                (snap.depth.layered || fb.depth.layered ||
                 !sameAttachmentSubres(snap.depth, fb.depth))) {
                if (log_diag) {
                    diagLogFBCompare("inline_clr:depth_subres", active_fb_blk, 0u, snap, fb);
                }
                return false;
            }
        }
        if (want_s) {
            if (!activePassHasStencil(snap)) {
                if (log_diag && passDiagTakeSlot()) {
                    std::fprintf(stderr,
                                 "[MGL_PASS_DIAG] inline_clr:no_active_stencil active_blk=%u mask=0x%x\n",
                                 active_fb_blk, clr.clear_mask);
                }
                return false;
            }
            if (!snap.is_default_fbo &&
                (snap.stencil.layered || fb.stencil.layered ||
                 !sameAttachmentSubres(snap.stencil, fb.stencil))) {
                if (log_diag) {
                    diagLogFBCompare("inline_clr:stencil_subres", active_fb_blk, 0u, snap, fb);
                }
                return false;
            }
        }
        if (want_c && !snap.is_default_fbo) {
            uint32_t c_slots = 0u;
            for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
                const int sa = colorAttForDrawSlot(&snap, slot);
                if (sa >= 0 && snap.color[sa].texture_id != MGL_RESOURCE_ID_INVALID) {
                    if (snap.color[sa].layered) {
                        if (log_diag && passDiagTakeSlot()) {
                            std::fprintf(stderr,
                                         "[MGL_PASS_DIAG] inline_clr:color_layered active_blk=%u slot=%u\n",
                                         active_fb_blk, slot);
                        }
                        return false;
                    }
                    ++c_slots;
                }
            }
            if (c_slots != 1u) {
                if (log_diag && passDiagTakeSlot()) {
                    std::fprintf(stderr,
                                 "[MGL_PASS_DIAG] inline_clr:color_slots active_blk=%u c_slots=%u\n",
                                 active_fb_blk, c_slots);
                }
                return false;
            }
        }
        return true;
    }

    bool tryInlineClearInActivePass(const MGLBlockFramebuffer* fb_data,
                                    const MGLPayloadClear* clr) {
        if (active_pass_kind != MGL_PASS_RENDER || !active_encoder ||
            !active_fb_snapshot_valid || !hooks.clear_inline_in_pass ||
            !fb_data || !clr) {
            if (active_pass_kind == MGL_PASS_RENDER && clr && passDiagTakeSlot()) {
                std::fprintf(stderr,
                             "[MGL_PASS_DIAG] inline_clr:precond enc=%p snap=%d hook=%p fb=%p mask=0x%x flags=0x%x\n",
                             active_encoder, active_fb_snapshot_valid,
                             reinterpret_cast<void*>(hooks.clear_inline_in_pass),
                             static_cast<const void*>(fb_data),
                             clr->clear_mask, clr->flags);
            }
            return false;
        }
        if (pendingClearsOverlapActiveFB(fb_data)) {
            if (passDiagTakeSlot()) {
                std::fprintf(stderr,
                             "[MGL_PASS_DIAG] inline_clr:pclr_overlap active_blk=%u mask=0x%x flags=0x%x\n",
                             active_fb_blk, clr->clear_mask, clr->flags);
            }
            return false;
        }
        if (!isClearFBCompatibleWithActivePass(active_fb_snapshot, *fb_data, *clr, true)) {
            return false;
        }
        /* Never inline a clear into an attachment whose Metal pass descriptor
         * already baked MTL::StoreActionDontCare (pad[0] & 1u); closing the
         * pass later would discard the inline clear instead of storing it. */
        if ((clr->clear_mask & 0x0100u) != 0u &&
            (active_fb_snapshot.depth.pad[0] & 1u) != 0u) {
            if (passDiagTakeSlot()) {
                std::fprintf(stderr,
                             "[MGL_PASS_DIAG] inline_clr:depth_dontcare active_blk=%u mask=0x%x\n",
                             active_fb_blk, clr->clear_mask);
            }
            return false;
        }
        if ((clr->clear_mask & 0x0400u) != 0u &&
            (active_fb_snapshot.stencil.pad[0] & 1u) != 0u) {
            if (passDiagTakeSlot()) {
                std::fprintf(stderr,
                             "[MGL_PASS_DIAG] inline_clr:stencil_dontcare active_blk=%u mask=0x%x\n",
                             active_fb_blk, clr->clear_mask);
            }
            return false;
        }
        if ((clr->clear_mask & 0x4000u) != 0u) {
            if (active_fb_snapshot.is_default_fbo) {
                if ((clr->color_buf_mask & 1u) != 0u &&
                    (active_fb_snapshot.color[0].pad[0] & 1u) != 0u) {
                    if (passDiagTakeSlot()) {
                        std::fprintf(stderr,
                                     "[MGL_PASS_DIAG] inline_clr:def_color_dontcare active_blk=%u mask=0x%x\n",
                                     active_fb_blk, clr->clear_mask);
                    }
                    return false;
                }
            } else {
                for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
                    const int sa = colorAttForDrawSlot(&active_fb_snapshot, slot);
                    const int fa = colorAttForDrawSlot(fb_data, slot);
                    if (sa >= 0 && fa >= 0 &&
                        (clr->color_buf_mask & (1u << fa)) != 0u &&
                        (active_fb_snapshot.color[sa].pad[0] & 1u) != 0u) {
                        if (passDiagTakeSlot()) {
                            std::fprintf(stderr,
                                         "[MGL_PASS_DIAG] inline_clr:color_dontcare active_blk=%u slot=%u mask=0x%x\n",
                                         active_fb_blk, slot, clr->clear_mask);
                        }
                        return false;
                    }
                }
            }
        }
        if (!hooks.clear_inline_in_pass(hooks.user, active_encoder,
                                        &active_fb_snapshot, clr)) {
            if (passDiagTakeSlot()) {
                std::fprintf(stderr,
                             "[MGL_PASS_DIAG] inline_clr:hook_false active_blk=%u mask=0x%x flags=0x%x\n",
                             active_fb_blk, clr->clear_mask, clr->flags);
            }
            return false;
        }
        invalidateBoundState();
        mglEncoderShadowReset(&shadow, active_encoder);
        wrap_bound_zero[0] = false;
        wrap_bound_zero[1] = false;
        last_wrap_res_blk[0] = MGL_BLOCK_ID_INVALID;
        last_wrap_res_blk[1] = MGL_BLOCK_ID_INVALID;
        invalidateCleanForFB(&active_fb_snapshot, active_omit_depth, active_omit_stencil);
        stats.inline_clears++;
        return true;
    }

    MGLHazardAction prepareRenderDrawHazard(const MGLLoweredOp& op,
                                            const MGLBlockFramebuffer* fb_data,
                                            MGLBlockLookupFn lookup,
                                            const void* block_store) {
        const char* compat_reason = "fb";
        const bool fb_compat = isFBCompatibleWithActivePass(
            op, fb_data, lookup, block_store, false, nullptr, false, &compat_reason);
        MGLHazardAction act = hazard
            ? mglHazardTrackerPrepareOpEx(hazard, &op, fb_compat)
            : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1, MGL_HZ_SPLIT_NONE};
        if (!fb_compat && act.need_end_pass && act.split_reason == MGL_HZ_SPLIT_FB) {
            setNextPassReason(compat_reason);
        }
        if (fb_compat && !act.need_end_pass &&
            op.sv.blk[MGL_BLK_FRAMEBUFFER] != active_fb_blk) {
            stats.render_passes_merged++;
        }
        return act;
    }
    struct FeedbackSnapEntry {
        void* src_tex = nullptr;
        void* snap_tex = nullptr;
    };
    std::vector<FeedbackSnapEntry> active_feedback_snaps;
    MGLBlockId       last_feedback_check_fb_blk = MGL_BLOCK_ID_INVALID;
    MGLBlockId       last_feedback_check_res_blk = MGL_BLOCK_ID_INVALID;

    /* Per-buffer GPU timeline & sub-range read tracking for UMA zero-Blit copies. */
    struct BufferReadRange {
        uint64_t begin = 0u;
        uint64_t end = 0u;
        uint64_t cb_gen = 0u;
        MGLTimelineValue tl = 0u;
    };
    static constexpr size_t kInlineReadRanges = 8u;
    struct SmallReadRangeList {
        BufferReadRange inline_buf[kInlineReadRanges];
        uint32_t inline_count = 0u;
        std::vector<BufferReadRange> overflow;

        size_t size() const noexcept {
            return overflow.empty() ? inline_count : overflow.size();
        }
        bool empty() const noexcept {
            return overflow.empty() ? (inline_count == 0u) : overflow.empty();
        }
        BufferReadRange* data() noexcept {
            return overflow.empty() ? inline_buf : overflow.data();
        }
        const BufferReadRange* data() const noexcept {
            return overflow.empty() ? inline_buf : overflow.data();
        }
        BufferReadRange& operator[](size_t i) noexcept {
            return overflow.empty() ? inline_buf[i] : overflow[i];
        }
        const BufferReadRange& operator[](size_t i) const noexcept {
            return overflow.empty() ? inline_buf[i] : overflow[i];
        }
        void push_back(const BufferReadRange& r) {
            if (overflow.empty()) {
                if (inline_count < kInlineReadRanges) {
                    inline_buf[inline_count++] = r;
                    return;
                }
                overflow.reserve(kInlineReadRanges * 2u);
                overflow.insert(overflow.end(), inline_buf, inline_buf + inline_count);
            }
            overflow.push_back(r);
        }
        void resize(size_t n) {
            if (overflow.empty()) {
                inline_count = static_cast<uint32_t>(n);
                return;
            }
            if (n <= kInlineReadRanges) {
                for (size_t i = 0u; i < n; ++i) {
                    inline_buf[i] = overflow[i];
                }
                overflow.clear();
                inline_count = static_cast<uint32_t>(n);
                return;
            }
            overflow.resize(n);
        }
    };
    struct BufferGpuState {
        uint64_t touched_cb_gen = 0u;
        uint64_t whole_write_cb_gen = 0u;
        MGLTimelineValue last_whole_write_tl = 0u;
        uint64_t whole_read_cb_gen = 0u;
        MGLTimelineValue last_whole_read_tl = 0u;
        MGLTimelineValue last_read_pruned_tl = 0u;
        MGLTimelineValue last_write_pruned_tl = 0u;
        SmallReadRangeList read_ranges;
        SmallReadRangeList write_ranges;
    };
    static constexpr size_t kMaxBufferReadRanges = 128u;
    std::unordered_map<const void*, BufferGpuState> buf_gpu_state;
    std::vector<const void*> cb_touched_bufs;
    uint64_t active_cb_gen = 0u;
    uint64_t bindless_cb_gen = 0u;
    MGLTimelineValue last_bindless_tl = 0u;
    MGLTimelineValue cached_completed_tl = 0u;
    static constexpr size_t kBufStateCacheSize = 8u;
    struct BufStateCacheSlot {
        const void* buf = nullptr;
        BufferGpuState* state = nullptr;
    };
    mutable BufStateCacheSlot buf_state_cache[kBufStateCacheSize];

    static size_t bufStateCacheIdx(const void* buf) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(buf);
        return ((p >> 6) ^ (p >> 12)) & (kBufStateCacheSize - 1u);
    }

    void clearBufStateCache() const {
        std::memset(buf_state_cache, 0, sizeof(buf_state_cache));
    }

    const BufferGpuState* findBufferStateCached(const void* buf) const {
        if (!buf) return nullptr;
        const size_t idx = bufStateCacheIdx(buf);
        if (buf_state_cache[idx].buf == buf) {
            return buf_state_cache[idx].state;
        }
        auto it = buf_gpu_state.find(buf);
        if (it == buf_gpu_state.end()) return nullptr;
        BufferGpuState* ptr = const_cast<BufferGpuState*>(&it->second);
        buf_state_cache[idx] = BufStateCacheSlot{buf, ptr};
        return ptr;
    }

    MGLTimelineValue currentCompletedTimeline() const {
        return timeline ? mglTimelineCompletedValue(timeline) : 0u;
    }

    MGLTimelineValue refreshCompletedTimeline() {
        cached_completed_tl = timeline ? mglTimelineCompletedValue(timeline) : 0u;
        return cached_completed_tl;
    }

    BufferGpuState& touchBufferState(const void* buf) {
        const size_t idx = bufStateCacheIdx(buf);
        BufferGpuState* st_ptr = (buf_state_cache[idx].buf == buf)
            ? buf_state_cache[idx].state
            : nullptr;
        if (!st_ptr) {
            st_ptr = &buf_gpu_state[buf];
            buf_state_cache[idx] = BufStateCacheSlot{buf, st_ptr};
        }
        if (st_ptr->touched_cb_gen != active_cb_gen) {
            st_ptr->touched_cb_gen = active_cb_gen;
            cb_touched_bufs.push_back(buf);
        }
        return *st_ptr;
    }

    void noteBufferGpuWrite(const void* buf) {
        if (!buf) return;
        BufferGpuState& st = touchBufferState(buf);
        st.whole_write_cb_gen = active_cb_gen;
        if (hooks.invalidate_index_range) {
            hooks.invalidate_index_range(hooks.user, buf);
        }
    }

    void noteBufferGpuWholeRead(const void* buf) {
        if (!buf) return;
        BufferGpuState& st = touchBufferState(buf);
        st.whole_read_cb_gen = active_cb_gen;
    }

    void recordBufferRange(SmallReadRangeList& list,
                           uint64_t& whole_cb_gen,
                           MGLTimelineValue& last_pruned_tl,
                           uint64_t begin,
                           uint64_t end) {
        BufferReadRange* ptr = list.data();
        size_t n = list.size();
        if (n > 0u) {
            BufferReadRange& last = ptr[n - 1u];
            if (last.cb_gen == active_cb_gen) {
                if (begin >= last.begin && end <= last.end) return;
                if (begin <= last.end && last.begin <= end) {
                    last.begin = std::min(last.begin, begin);
                    last.end = std::max(last.end, end);
                    return;
                }
            }
            for (size_t i = n - 1u; i-- > 0u; ) {
                BufferReadRange& r = ptr[i];
                if (r.cb_gen == active_cb_gen &&
                    begin <= r.end && r.begin <= end) {
                    r.begin = std::min(r.begin, begin);
                    r.end = std::max(r.end, end);
                    return;
                }
            }
        }
        if (n < kInlineReadRanges) {
            list.push_back(BufferReadRange{begin, end, active_cb_gen, 0u});
            return;
        }
        const MGLTimelineValue completed_tl = cached_completed_tl;
        if (n >= kMaxBufferReadRanges ||
            (n >= kInlineReadRanges && last_pruned_tl != completed_tl)) {
            size_t write_idx = 0u;
            for (size_t i = 0u; i < n; ++i) {
                const BufferReadRange& r = ptr[i];
                if (r.cb_gen != active_cb_gen && r.tl <= completed_tl) {
                    continue;
                }
                if (write_idx != i) ptr[write_idx] = r;
                ++write_idx;
            }
            list.resize(write_idx);
            last_pruned_tl = completed_tl;
            ptr = list.data();
            n = write_idx;
        }
        if (n >= kMaxBufferReadRanges) {
            /* Merge the two closest active-CB ranges to preserve disjointness
             * without collapsing the whole buffer into whole_read/whole_write. */
            size_t best_a = n;
            size_t best_b = n;
            uint64_t best_gap = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0u; i < n; ++i) {
                if (ptr[i].cb_gen != active_cb_gen) continue;
                for (size_t j = i + 1u; j < n; ++j) {
                    if (ptr[j].cb_gen != active_cb_gen) continue;
                    const uint64_t gap =
                        (ptr[i].end < ptr[j].begin) ? (ptr[j].begin - ptr[i].end)
                        : ((ptr[j].end < ptr[i].begin) ? (ptr[i].begin - ptr[j].end) : 0u);
                    if (gap < best_gap) {
                        best_gap = gap;
                        best_a = i;
                        best_b = j;
                        if (gap == 0u) break;
                    }
                }
                if (best_gap == 0u) break;
            }
            if (best_a < n && best_b < n) {
                ptr[best_a].begin = std::min(ptr[best_a].begin, ptr[best_b].begin);
                ptr[best_a].end = std::max(ptr[best_a].end, ptr[best_b].end);
                if (best_b + 1u < n) {
                    ptr[best_b] = ptr[n - 1u];
                }
                list.resize(n - 1u);
                list.push_back(BufferReadRange{begin, end, active_cb_gen, 0u});
                return;
            }
            whole_cb_gen = active_cb_gen;
            return;
        }
        list.push_back(BufferReadRange{begin, end, active_cb_gen, 0u});
    }

    void noteBufferGpuWriteRange(const void* buf, uint64_t begin, uint64_t end) {
        if (!buf || end <= begin) return;
        BufferGpuState& st = touchBufferState(buf);
        if (st.whole_write_cb_gen == active_cb_gen) return;
        recordBufferRange(st.write_ranges, st.whole_write_cb_gen, st.last_write_pruned_tl,
                          begin, end);
    }

    void noteBufferGpuReadRange(const void* buf, uint64_t begin, uint64_t end) {
        if (!buf || end <= begin) return;
        BufferGpuState& st = touchBufferState(buf);
        if (st.whole_read_cb_gen == active_cb_gen) return;
        recordBufferRange(st.read_ranges, st.whole_read_cb_gen, st.last_read_pruned_tl,
                          begin, end);
    }

    bool isBufferWriteRangeBusy(const void* buf,
                                uint64_t begin,
                                uint64_t end,
                                MGLTimelineValue completed_tl) const {
        if (!buf || end <= begin) return false;
        const BufferGpuState* st = findBufferStateCached(buf);
        if (!st) return false;
        if (st->whole_write_cb_gen == active_cb_gen ||
            st->last_whole_write_tl > completed_tl) {
            return true;
        }
        const uint64_t lo = begin & ~63ull;
        const uint64_t hi = (end <= std::numeric_limits<uint64_t>::max() - 63ull)
            ? ((end + 63ull) & ~63ull)
            : std::numeric_limits<uint64_t>::max();
        const BufferReadRange* ptr = st->write_ranges.data();
        const size_t n = st->write_ranges.size();
        for (size_t i = 0u; i < n; ++i) {
            const BufferReadRange& r = ptr[i];
            if (r.cb_gen != active_cb_gen && r.tl <= completed_tl) continue;
            if (lo < r.end && r.begin < hi) return true;
        }
        return false;
    }

    bool isBufferWriteBusy(const void* buf, MGLTimelineValue completed_tl) const {
        const BufferGpuState* st = findBufferStateCached(buf);
        if (!st) return false;
        if (st->whole_write_cb_gen == active_cb_gen ||
            st->last_whole_write_tl > completed_tl) {
            return true;
        }
        const BufferReadRange* ptr = st->write_ranges.data();
        const size_t n = st->write_ranges.size();
        for (size_t i = 0u; i < n; ++i) {
            const BufferReadRange& r = ptr[i];
            if (r.cb_gen == active_cb_gen || r.tl > completed_tl) return true;
        }
        return false;
    }

    bool isBufferReadRangeBusy(const void* buf,
                               uint64_t begin,
                               uint64_t end,
                               MGLTimelineValue completed_tl) const {
        if (!buf || end <= begin) return false;
        if (bindless_cb_gen == active_cb_gen || last_bindless_tl > completed_tl) {
            return true;
        }
        const BufferGpuState* st = findBufferStateCached(buf);
        if (!st) return false;
        if (st->whole_read_cb_gen == active_cb_gen ||
            st->last_whole_read_tl > completed_tl) {
            return true;
        }
        const BufferReadRange* ptr = st->read_ranges.data();
        const size_t n = st->read_ranges.size();
        for (size_t i = 0u; i < n; ++i) {
            const BufferReadRange& r = ptr[i];
            if (r.cb_gen != active_cb_gen && r.tl <= completed_tl) continue;
            if (begin < r.end && r.begin < end) return true;
        }
        return false;
    }

    void beginBufferTrackingForCB() {
        active_cb_gen++;
        if (active_cb_gen == 0u) active_cb_gen = 1u;
        cb_touched_bufs.clear();
        clearBufStateCache();
        const MGLTimelineValue completed_tl = refreshCompletedTimeline();
        if (buf_gpu_state.size() > 1024u) {
            for (auto it = buf_gpu_state.begin(); it != buf_gpu_state.end(); ) {
                BufferGpuState& st = it->second;
                auto pruneList = [completed_tl](SmallReadRangeList& list) {
                    BufferReadRange* ptr = list.data();
                    const size_t n = list.size();
                    size_t w = 0u;
                    for (size_t i = 0u; i < n; ++i) {
                        if (ptr[i].tl > completed_tl) {
                            if (w != i) ptr[w] = ptr[i];
                            ++w;
                        }
                    }
                    list.resize(w);
                };
                pruneList(st.read_ranges);
                pruneList(st.write_ranges);
                if (st.last_whole_write_tl <= completed_tl &&
                    st.last_whole_read_tl <= completed_tl &&
                    st.read_ranges.empty() &&
                    st.write_ranges.empty()) {
                    it = buf_gpu_state.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    void endBufferTrackingForCB() {
        const MGLTimelineValue commit_tl = timeline
            ? (mglTimelineCurrentValue(timeline) + 1u)
            : static_cast<MGLTimelineValue>(active_cb_gen);
        if (bindless_cb_gen == active_cb_gen) {
            last_bindless_tl = std::max(last_bindless_tl, commit_tl);
            bindless_cb_gen = 0u;
        }
        for (const void* buf : cb_touched_bufs) {
            auto it = buf_gpu_state.find(buf);
            if (it == buf_gpu_state.end()) continue;
            BufferGpuState& st = it->second;
            if (st.whole_write_cb_gen == active_cb_gen) {
                st.last_whole_write_tl = std::max(st.last_whole_write_tl, commit_tl);
                st.whole_write_cb_gen = 0u;
            }
            if (st.whole_read_cb_gen == active_cb_gen) {
                st.last_whole_read_tl = std::max(st.last_whole_read_tl, commit_tl);
                st.whole_read_cb_gen = 0u;
            }
            auto stampList = [this, commit_tl](SmallReadRangeList& list) {
                BufferReadRange* ptr = list.data();
                const size_t n = list.size();
                for (size_t i = 0u; i < n; ++i) {
                    BufferReadRange& r = ptr[i];
                    if (r.cb_gen == active_cb_gen) {
                        r.tl = std::max(r.tl, commit_tl);
                        r.cb_gen = 0u;
                    }
                }
            };
            stampList(st.read_ranges);
            stampList(st.write_ranges);
            st.touched_cb_gen = 0u;
        }
        cb_touched_bufs.clear();
        clearBufStateCache();
    }

    void noteCommonStageBuffers(const MGLLoweredOp& op,
                                MGLBlockLookupFn lookup,
                                const void* block_store,
                                bool is_compute) {
        if (!resources) return;
        const auto* prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        if (prog && (prog->flags & (1u << 16)) != 0u) {
            bindless_cb_gen = active_cb_gen;
        }
        const auto* rb = opBlock<MGLBlockResources>(op, MGL_BLK_RESOURCES, lookup, block_store);
        if (rb) {
            const uint32_t bcount = rb->buffer_slot_count <= MGL_ABI_MAX_STAGE_BUFFERS
                ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
            for (uint32_t i = 0u; i < bcount; ++i) {
                const MGLBufferBindingSlot& bs = rb->buffer_slots[i];
                if (bs.buffer_id == MGL_RESOURCE_ID_INVALID) continue;
                void* mtl_buf = mglResourceTableGetObject(resources, bs.buffer_id);
                if (!mtl_buf) continue;
                if (bs.access_kind >= 2u) {
                    noteBufferGpuWrite(mtl_buf);
                } else if (bs.size > 0u && bs.offset <= std::numeric_limits<uint64_t>::max() - bs.size) {
                    noteBufferGpuReadRange(mtl_buf, bs.offset, bs.offset + bs.size);
                } else {
                    noteBufferGpuWholeRead(mtl_buf);
                }
            }
            if (hooks.texture_backing_buffer) {
                const uint32_t tcount = rb->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                    ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                for (uint32_t i = 0u; i < tcount; ++i) {
                    const MGLTextureBindingSlot& ts = rb->texture_slots[i];
                    if (ts.texture_id == MGL_RESOURCE_ID_INVALID) continue;
                    void* mtl_tex = mglResourceTableGetObject(resources, ts.texture_id);
                    if (!mtl_tex) continue;
                    void* tbo_buf = hooks.texture_backing_buffer(hooks.user, mtl_tex);
                    if (!tbo_buf) continue;
                    if ((ts.flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE) != 0u &&
                        (ts.flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE_RO) == 0u) {
                        noteBufferGpuWrite(tbo_buf);
                    } else {
                        noteBufferGpuWholeRead(tbo_buf);
                    }
                }
            }
        }
        const auto* uni = opBlock<MGLBlockUniforms>(op, MGL_BLK_UNIFORMS, lookup, block_store);
        if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID) {
            void* mtl_uni = mglResourceTableGetObject(resources, uni->arena_buffer_id);
            if (mtl_uni) {
                if (is_compute) {
                    if (uni->cs_size > 0u) {
                        noteBufferGpuReadRange(mtl_uni, uni->cs_offset,
                                               static_cast<uint64_t>(uni->cs_offset) + uni->cs_size);
                    }
                } else {
                    if (uni->vs_size > 0u) {
                        noteBufferGpuReadRange(mtl_uni, uni->vs_offset,
                                               static_cast<uint64_t>(uni->vs_offset) + uni->vs_size);
                    }
                    if (uni->fs_size > 0u) {
                        noteBufferGpuReadRange(mtl_uni, uni->fs_offset,
                                               static_cast<uint64_t>(uni->fs_offset) + uni->fs_size);
                    }
                }
            }
        }
    }

    void noteVertexBindingRange(const MGLBlockVertexInput* vtx,
                                uint32_t bi,
                                uint64_t first_elem,
                                uint64_t elem_count,
                                bool force_whole) {
        if (!resources || !vtx || bi >= MGL_ABI_MAX_VERTEX_BINDINGS) return;
        const MGLResourceId bid = vtx->bindings[bi].buffer_id;
        if (bid == MGL_RESOURCE_ID_INVALID) return;
        void* mtl_buf = mglResourceTableGetObject(resources, bid);
        if (!mtl_buf) return;
        const uint64_t stride = vtx->bindings[bi].stride;
        uint64_t max_attrib_end = 0u;
        if (force_whole || elem_count == 0u || stride == 0u ||
            !computeBindingAttribEnd(vtx, bi, &max_attrib_end)) {
            noteBufferGpuWholeRead(mtl_buf);
            return;
        }
        const uint64_t max_span = std::max<uint64_t>(stride, max_attrib_end);
        const uint64_t last_elem = first_elem + (elem_count - 1u);
        if (last_elem < first_elem ||
            first_elem > std::numeric_limits<uint64_t>::max() / stride ||
            last_elem > std::numeric_limits<uint64_t>::max() / stride) {
            noteBufferGpuWholeRead(mtl_buf);
            return;
        }
        const uint64_t base_off = vtx->bindings[bi].offset;
        const uint64_t rel_begin = first_elem * stride;
        const uint64_t rel_last = last_elem * stride;
        if (base_off > std::numeric_limits<uint64_t>::max() - rel_begin ||
            base_off > std::numeric_limits<uint64_t>::max() - rel_last ||
            base_off + rel_last > std::numeric_limits<uint64_t>::max() - max_span) {
            noteBufferGpuWholeRead(mtl_buf);
            return;
        }
        noteBufferGpuReadRange(mtl_buf, base_off + rel_begin, base_off + rel_last + max_span);
    }

    void noteVertexDrawRanges(const MGLLoweredOp& op,
                              MGLBlockLookupFn lookup,
                              const void* block_store,
                              uint64_t first_vert,
                              uint64_t vert_count,
                              uint32_t instances,
                              uint32_t base_instance) {
        if (!resources) return;
        const auto* prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        const bool has_gs_or_tess = prog &&
            ((prog->active_stage_mask & ((1u << 1) | (1u << 2) | (1u << 3))) != 0u);
        const auto* vtx = opBlock<MGLBlockVertexInput>(op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
        if (!vtx) return;
        uint32_t bmask = vtx->used_binding_mask;
        if (bmask == 0u && vtx->enabled_attrib_mask != 0u) {
            bmask = (1u << MGL_ABI_MAX_VERTEX_BINDINGS) - 1u;
        }
        while (bmask != 0u) {
            const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(bmask));
            bmask &= bmask - 1u;
            if (bi >= MGL_ABI_MAX_VERTEX_BINDINGS) break;
            const uint32_t div = vtx->bindings[bi].divisor;
            if (has_gs_or_tess || vert_count == 0u) {
                noteVertexBindingRange(vtx, bi, 0u, 0u, true);
            } else if (div == 0u) {
                noteVertexBindingRange(vtx, bi, first_vert, vert_count, false);
            } else {
                const uint64_t inst_cnt = instances > 0u ? instances : 1u;
                const uint64_t i0 = static_cast<uint64_t>(base_instance) / div;
                const uint64_t i1 = (static_cast<uint64_t>(base_instance) + inst_cnt - 1u) / div;
                noteVertexBindingRange(vtx, bi, i0, i1 - i0 + 1u, false);
            }
        }
    }

    bool isBufferWholeReadThisCB(const void* buf) const {
        const BufferGpuState* st = findBufferStateCached(buf);
        return st != nullptr && st->whole_read_cb_gen == active_cb_gen;
    }

    void noteIndexedDrawRanges(const MGLLoweredOp& op,
                               MGLBlockLookupFn lookup,
                               const void* block_store,
                               MGLResourceId ibo_rid,
                               const void* ibo_mtl,
                               uint32_t idx_bytes,
                               uint64_t index_offset,
                               uint32_t index_count,
                               uint32_t instances,
                               int32_t base_vertex,
                               uint32_t base_instance,
                               bool restart_enabled,
                               uint32_t restart_index) {
        if (!resources || !ibo_mtl) return;
        const uint64_t idx_span = static_cast<uint64_t>(index_count) * idx_bytes;
        if (index_count > 0u && index_offset <= std::numeric_limits<uint64_t>::max() - idx_span) {
            noteBufferGpuReadRange(ibo_mtl, index_offset, index_offset + idx_span);
        } else {
            noteBufferGpuWholeRead(ibo_mtl);
        }
        const auto* prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        const bool has_gs_or_tess = prog &&
            ((prog->active_stage_mask & ((1u << 1) | (1u << 2) | (1u << 3))) != 0u);
        const auto* vtx = opBlock<MGLBlockVertexInput>(op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
        if (!vtx) return;

        uint32_t bmask = vtx->used_binding_mask;
        if (bmask == 0u && vtx->enabled_attrib_mask != 0u) {
            bmask = (1u << MGL_ABI_MAX_VERTEX_BINDINGS) - 1u;
        }

        bool need_vertex_range = false;
        if (!has_gs_or_tess && index_count > 0u && hooks.query_index_range &&
            bindless_cb_gen != active_cb_gen) {
            uint32_t probe_mask = bmask;
            while (probe_mask != 0u) {
                const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(probe_mask));
                probe_mask &= probe_mask - 1u;
                if (bi >= MGL_ABI_MAX_VERTEX_BINDINGS) break;
                if (vtx->bindings[bi].divisor != 0u) continue;
                if (vtx->bindings[bi].stride == 0u) continue;
                const MGLResourceId bid = vtx->bindings[bi].buffer_id;
                if (bid == MGL_RESOURCE_ID_INVALID) continue;
                void* vbo_mtl = mglResourceTableGetObject(resources, bid);
                if (vbo_mtl && !isBufferWholeReadThisCB(vbo_mtl)) {
                    need_vertex_range = true;
                    break;
                }
            }
        }

        bool have_range = false;
        uint64_t first_vert = 0u;
        uint64_t vert_count = 0u;
        if (need_vertex_range) {
            MGLTimelineValue completed_tl = cached_completed_tl;
            const MGLBackendResource* ibo_res =
                (ibo_rid != MGL_RESOURCE_ID_INVALID) ? mglResourceTableGet(resources, ibo_rid) : nullptr;
            const bool idx_span_ok =
                (index_count > 0u && index_offset <= std::numeric_limits<uint64_t>::max() - idx_span);
            bool write_busy = idx_span_ok
                ? isBufferWriteRangeBusy(ibo_mtl, index_offset, index_offset + idx_span, completed_tl)
                : isBufferWriteBusy(ibo_mtl, completed_tl);
            if (write_busy) {
                const MGLTimelineValue max_tl = std::numeric_limits<MGLTimelineValue>::max();
                const bool active_busy = idx_span_ok
                    ? isBufferWriteRangeBusy(ibo_mtl, index_offset, index_offset + idx_span, max_tl)
                    : isBufferWriteBusy(ibo_mtl, max_tl);
                if (!active_busy) {
                    completed_tl = refreshCompletedTimeline();
                    write_busy = idx_span_ok
                        ? isBufferWriteRangeBusy(ibo_mtl, index_offset, index_offset + idx_span, completed_tl)
                        : isBufferWriteBusy(ibo_mtl, completed_tl);
                }
            }
            if (ibo_res && !ibo_res->pin_shared && !write_busy) {
                uint32_t mn = 0u, mx = 0u;
                if (hooks.query_index_range(hooks.user, ibo_mtl, idx_bytes, index_offset,
                                            index_count, restart_enabled, restart_index,
                                            &mn, &mx)) {
                    const int64_t v0 = static_cast<int64_t>(base_vertex) + static_cast<int64_t>(mn);
                    const int64_t v1 = static_cast<int64_t>(base_vertex) + static_cast<int64_t>(mx);
                    if (v0 >= 0 && v1 >= v0) {
                        first_vert = static_cast<uint64_t>(v0);
                        vert_count = static_cast<uint64_t>(v1 - v0) + 1u;
                        have_range = true;
                    }
                }
            }
        }

        while (bmask != 0u) {
            const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(bmask));
            bmask &= bmask - 1u;
            if (bi >= MGL_ABI_MAX_VERTEX_BINDINGS) break;
            const uint32_t div = vtx->bindings[bi].divisor;
            if (div > 0u && !has_gs_or_tess) {
                const uint64_t inst_cnt = instances > 0u ? instances : 1u;
                const uint64_t i0 = static_cast<uint64_t>(base_instance) / div;
                const uint64_t i1 = (static_cast<uint64_t>(base_instance) + inst_cnt - 1u) / div;
                noteVertexBindingRange(vtx, bi, i0, i1 - i0 + 1u, false);
            } else if (have_range) {
                noteVertexBindingRange(vtx, bi, first_vert, vert_count, false);
            } else {
                noteVertexBindingRange(vtx, bi, 0u, 0u, true);
            }
        }
    }

    bool tryExecuteUmaCpuCopyBuffer(const MGLPayloadCopyBuf64* cp) {
        if (!cp || !hooks.uma_cpu_copy_buffer || !resources || cp->size == 0u) {
            return false;
        }
        void* dst_obj = mglResourceTableGetObject(resources, cp->dst);
        if (!dst_obj) return false;
        void* src_obj = (cp->src != MGL_RESOURCE_ID_INVALID)
            ? mglResourceTableGetObject(resources, cp->src)
            : nullptr;
        if (cp->src != MGL_RESOURCE_ID_INVALID && !src_obj) return false;
        if (cp->dst_offset > std::numeric_limits<uint64_t>::max() - cp->size) {
            return false;
        }
        MGLTimelineValue completed_tl = cached_completed_tl;
        const bool src_span_ok =
            (src_obj != nullptr && cp->src_offset <= std::numeric_limits<uint64_t>::max() - cp->size);
        auto isCopyBusy = [&](MGLTimelineValue tl) -> bool {
            const bool src_busy = src_obj
                ? (src_span_ok
                    ? isBufferWriteRangeBusy(src_obj, cp->src_offset, cp->src_offset + cp->size, tl)
                    : isBufferWriteBusy(src_obj, tl))
                : false;
            return src_busy ||
                   isBufferWriteRangeBusy(dst_obj, cp->dst_offset, cp->dst_offset + cp->size, tl) ||
                   isBufferReadRangeBusy(dst_obj, cp->dst_offset, cp->dst_offset + cp->size, tl);
        };
        bool busy = isCopyBusy(completed_tl);
        if (busy) {
            if (!isCopyBusy(std::numeric_limits<MGLTimelineValue>::max())) {
                completed_tl = refreshCompletedTimeline();
                busy = isCopyBusy(completed_tl);
            }
        }
        if (busy) return false;
        if (!hooks.uma_cpu_copy_buffer(hooks.user, src_obj, cp->src_offset,
                                       dst_obj, cp->dst_offset, cp->size)) {
            return false;
        }
        stats.uma_cpu_buffer_copies++;
        stats.uma_cpu_buffer_copy_bytes += cp->size;
        return true;
    }

    void releaseFeedbackSnapshots() {
        for (const FeedbackSnapEntry& e : active_feedback_snaps) {
            if (e.snap_tex) {
                mglRenderFeedbackSnapshotRelease(e.snap_tex);
            }
        }
        active_feedback_snaps.clear();
        last_feedback_check_fb_blk = MGL_BLOCK_ID_INVALID;
        last_feedback_check_res_blk = MGL_BLOCK_ID_INVALID;
    }

    void* resolveFeedbackSnapshot(void* mtl_tex) const {
        if (!mtl_tex || active_feedback_snaps.empty()) return mtl_tex;
        for (const FeedbackSnapEntry& e : active_feedback_snaps) {
            if (e.src_tex == mtl_tex && e.snap_tex) return e.snap_tex;
        }
        return mtl_tex;
    }

    void prepareFeedbackSnapshotsForDraw(MGLHazardAction& act,
                                         const MGLLoweredOp& op,
                                         MGLBlockLookupFn lookup,
                                         const void* block_store,
                                         const MGLBlockFramebuffer* fb_data) {
        if (!resources || !current_cb || !fb_data || fb_data->is_default_fbo) return;
        const MGLBlockId fb_blk = op.sv.blk[MGL_BLK_FRAMEBUFFER];
        const MGLBlockId res_blk = op.sv.blk[MGL_BLK_RESOURCES];
        const bool keeping_pass = (active_pass_kind == MGL_PASS_RENDER && !act.need_end_pass);
        if (keeping_pass &&
            fb_blk != MGL_BLOCK_ID_INVALID &&
            res_blk != MGL_BLOCK_ID_INVALID &&
            fb_blk == last_feedback_check_fb_blk &&
            res_blk == last_feedback_check_res_blk) {
            return;
        }
        const auto* rb = opBlock<MGLBlockResources>(op, MGL_BLK_RESOURCES, lookup, block_store);
        if (!rb || rb->texture_slot_count == 0u) {
            if (keeping_pass) {
                last_feedback_check_fb_blk = fb_blk;
                last_feedback_check_res_blk = res_blk;
            }
            return;
        }

        struct AttInfo {
            MGLResourceId id = MGL_RESOURCE_ID_INVALID;
            void* mtl_tex = nullptr;
            void* alias_root = nullptr;
        };
        AttInfo atts[MGL_ABI_MAX_COLOR_ATTACHMENTS + 2u];
        uint32_t att_count = 0u;
        const uint32_t cmask = activeColorAttachmentMask(fb_data);
        for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
            if ((cmask & (1u << ci)) == 0u) continue;
            const MGLResourceId id = fb_data->color[ci].texture_id;
            if (id == MGL_RESOURCE_ID_INVALID) continue;
            if (void* mt = mglResourceTableGetObject(resources, id)) {
                atts[att_count++] = AttInfo{id, mt, mglResourceTableGetAliasRoot(resources, id)};
            }
        }
        if (!(keeping_pass && active_omit_depth) &&
            fb_data->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (void* mt = mglResourceTableGetObject(resources, fb_data->depth.texture_id)) {
                atts[att_count++] = AttInfo{
                    fb_data->depth.texture_id, mt,
                    mglResourceTableGetAliasRoot(resources, fb_data->depth.texture_id)};
            }
        }
        if (!(keeping_pass && active_omit_stencil) &&
            fb_data->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (void* mt = mglResourceTableGetObject(resources, fb_data->stencil.texture_id)) {
                atts[att_count++] = AttInfo{
                    fb_data->stencil.texture_id, mt,
                    mglResourceTableGetAliasRoot(resources, fb_data->stencil.texture_id)};
            }
        }
        if (att_count == 0u) {
            if (keeping_pass) {
                last_feedback_check_fb_blk = fb_blk;
                last_feedback_check_res_blk = res_blk;
            }
            return;
        }

        void* needed_srcs[MGL_ABI_MAX_STAGE_TEXTURES];
        uint32_t needed_count = 0u;
        const uint32_t tcount = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
            ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
        for (uint32_t i = 0u; i < tcount; ++i) {
            const MGLTextureBindingSlot& ts = rb->texture_slots[i];
            if (ts.stage != MGL_ABI_STAGE_VS && ts.stage != MGL_ABI_STAGE_FS) continue;
            if ((ts.flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE) != 0u) continue;
            if (ts.texture_id == MGL_RESOURCE_ID_INVALID) continue;
            void* mtl_tex = mglResourceTableGetObject(resources, ts.texture_id);
            if (!mtl_tex) continue;
            void* ts_root = mglResourceTableGetAliasRoot(resources, ts.texture_id);
            bool aliases = false;
            for (uint32_t ai = 0u; ai < att_count; ++ai) {
                if (ts.texture_id == atts[ai].id ||
                    mtl_tex == atts[ai].mtl_tex ||
                    (ts_root && ts_root == atts[ai].alias_root)) {
                    aliases = true;
                    break;
                }
            }
            if (!aliases) continue;
            bool dup = false;
            for (uint32_t ni = 0u; ni < needed_count; ++ni) {
                if (needed_srcs[ni] == mtl_tex) {
                    dup = true;
                    break;
                }
            }
            if (!dup && needed_count < MGL_ABI_MAX_STAGE_TEXTURES) {
                needed_srcs[needed_count++] = mtl_tex;
            }
        }

        if (needed_count == 0u) {
            if (keeping_pass) {
                last_feedback_check_fb_blk = fb_blk;
                last_feedback_check_res_blk = res_blk;
            }
            return;
        }

        if (keeping_pass && !active_feedback_snaps.empty()) {
            bool all_present = true;
            for (uint32_t ni = 0u; ni < needed_count; ++ni) {
                bool found = false;
                for (const FeedbackSnapEntry& e : active_feedback_snaps) {
                    if (e.src_tex == needed_srcs[ni] && e.snap_tex) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    all_present = false;
                    break;
                }
            }
            if (all_present) {
                last_feedback_check_fb_blk = fb_blk;
                last_feedback_check_res_blk = res_blk;
                return;
            }
        }

        materializePendingClearsForFB(fb_data, false);
        if (active_pass_kind != MGL_PASS_NONE) {
            closeActivePass();
        } else {
            releaseFeedbackSnapshots();
        }
        act.need_end_pass = false;

        void* snaps[MGL_ABI_MAX_STAGE_TEXTURES] = {};
        (void)mglRenderFeedbackSnapshotCreateBatch(current_cb, needed_srcs, snaps, needed_count);
        for (uint32_t ni = 0u; ni < needed_count; ++ni) {
            if (snaps[ni]) {
                active_feedback_snaps.push_back(FeedbackSnapEntry{needed_srcs[ni], snaps[ni]});
            }
        }
        last_feedback_check_fb_blk = fb_blk;
        last_feedback_check_res_blk = res_blk;
    }

    void invalidateBoundState() {
        last_bound_valid = false;
        last_bound_pso_valid = false;
        last_bound_ds_valid = false;
        last_bound_upper_left = false;
        last_frag_params_valid = false;
        last_res_stage_wrap_mask = 0u;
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
            if (last_cb_signal_val > 0u && hooks.bind_fence_ticket) {
                hooks.bind_fence_ticket(hooks.user, ticket, last_cb_signal_val);
                continue;
            }
            uint64_t sig_val = hooks.resolve_fence_ticket
                ? hooks.resolve_fence_ticket(hooks.user, ticket, current_cb)
                : 0u;
            if (sig_val > 0u) {
                if (sig_val > last_cb_signal_val) last_cb_signal_val = sig_val;
            }
        }
        pending_fence_tickets.clear();
    }

    static uint32_t activeColorAttachmentMask(const MGLBlockFramebuffer* fb) {
        if (!fb || fb->is_default_fbo) return 0u;
        if (fb->draw_buffer_count == 0u) return fb->color_attachment_mask;
        uint32_t mask = 0u;
        const uint32_t n = fb->draw_buffer_count < MGL_ABI_MAX_COLOR_ATTACHMENTS
            ? fb->draw_buffer_count : MGL_ABI_MAX_COLOR_ATTACHMENTS;
        for (uint32_t slot = 0u; slot < n; ++slot) {
            const uint8_t att = fb->draw_buffers[slot];
            if (att < MGL_ABI_MAX_COLOR_ATTACHMENTS &&
                (fb->color_attachment_mask & (1u << att)) != 0u) {
                mask |= (1u << att);
            }
        }
        return mask;
    }

    static bool isClearDeferrable(const MGLBlockFramebuffer* fb,
                                  const MGLPayloadClear* clr) {
        if (!fb || !clr || fb->is_default_fbo || fb->samples > 1u) return false;
        if ((clr->flags & (MGL_CLEAR_FLAG_QUAD_DRAW | MGL_CLEAR_FLAG_NO_DEFER)) != 0u) return false;
        if ((clr->clear_mask & 0x4000u) != 0u) {
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((clr->color_buf_mask & (1u << ci)) == 0u) continue;
                if ((fb->color_attachment_mask & (1u << ci)) == 0u) continue;
                if (fb->color[ci].texture_id == MGL_RESOURCE_ID_INVALID) continue;
                if (fb->color[ci].layered || (fb->color[ci].pad[1] & 1u) != 0u) return false;
                if ((clr->color_write_mask[ci] & 0xFu) != 0xFu) return false;
            }
        }
        if ((clr->clear_mask & 0x0100u) != 0u &&
            fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (fb->depth.layered || (fb->depth.pad[1] & 1u) != 0u) return false;
        }
        if ((clr->clear_mask & 0x0400u) != 0u &&
            fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            if (fb->stencil.layered || (fb->stencil.pad[1] & 1u) != 0u) return false;
            if ((clr->stencil_write_mask & 0xFFu) != 0xFFu) return false;
        }
        return true;
    }

    static bool isDefaultClearDeferrable(const MGLBlockFramebuffer* fb,
                                         const MGLPayloadClear* clr) {
        if (!fb || !clr || (fb->is_default_fbo & 1u) == 0u || fb->samples > 1u) return false;
        if ((clr->flags & (MGL_CLEAR_FLAG_QUAD_DRAW | MGL_CLEAR_FLAG_NO_DEFER)) != 0u) return false;
        if ((clr->clear_mask & 0x4000u) != 0u) {
            if ((clr->color_buf_mask & 1u) == 0u || (clr->color_write_mask[0] & 0xFu) != 0xFu) {
                return false;
            }
        }
        if ((clr->clear_mask & 0x0400u) != 0u) {
            if ((clr->stencil_write_mask & 0xFFu) != 0xFFu) return false;
        }
        return (clr->clear_mask & 0x4500u) != 0u;
    }

    void deferDefaultClear(const MGLBlockFramebuffer* fb, const MGLPayloadClear* clr) {
        if (!pending_default_clear_valid) {
            pending_default_clear_fb = *fb;
            pending_default_clear = *clr;
            pending_default_clear.clear_mask &= 0x4500u;
            pending_default_clear_valid = (pending_default_clear.clear_mask != 0u);
            return;
        }
        pending_default_clear_fb = *fb;
        if ((clr->clear_mask & 0x4000u) != 0u && (clr->color_buf_mask & 1u) != 0u) {
            pending_default_clear.clear_mask |= 0x4000u;
            pending_default_clear.color_buf_mask |= 1u;
            pending_default_clear.color_write_mask[0] = clr->color_write_mask[0];
            pending_default_clear.color_value_kind[0] = clr->color_value_kind[0];
            std::memcpy(pending_default_clear.color[0], clr->color[0], sizeof(clr->color[0]));
            std::memcpy(pending_default_clear.icolor[0], clr->icolor[0], sizeof(clr->icolor[0]));
            std::memcpy(pending_default_clear.ucolor[0], clr->ucolor[0], sizeof(clr->ucolor[0]));
        }
        if ((clr->clear_mask & 0x0100u) != 0u) {
            pending_default_clear.clear_mask |= 0x0100u;
            pending_default_clear.depth = clr->depth;
        }
        if ((clr->clear_mask & 0x0400u) != 0u) {
            pending_default_clear.clear_mask |= 0x0400u;
            pending_default_clear.stencil = clr->stencil;
            pending_default_clear.stencil_write_mask = clr->stencil_write_mask;
        }
    }

    void materializePendingDefaultClear(uint32_t mask_bits = 0x4500u, bool end_hazard_pass = true) {
        if (!pending_default_clear_valid) return;
        const uint32_t run_mask = pending_default_clear.clear_mask & mask_bits;
        if (run_mask == 0u) return;
        MGLPayloadClear run_clr = pending_default_clear;
        run_clr.clear_mask = run_mask;
        pending_default_clear.clear_mask &= ~run_mask;
        if ((pending_default_clear.clear_mask & 0x4500u) == 0u) {
            pending_default_clear_valid = false;
        }
        if (!current_cb || !hooks.begin_render_pass_fb) return;
        MGLBlockFramebuffer run_fb = pending_default_clear_fb;
        if ((run_mask & 0x0100u) == 0u) run_fb.is_default_fbo |= 2u;
        if ((run_mask & 0x0400u) == 0u) run_fb.is_default_fbo |= 4u;
        setNextPassReason("pclr");
        closeActivePass();
        if (end_hazard_pass && hazard) mglHazardTrackerEndPass(hazard);
        void* enc = hooks.begin_render_pass_fb(
            hooks.user, current_cb, &run_fb, true, &run_clr);
        if (enc) {
            last_cb_signal_val = 0u;
            stats.passes_opened++;
            if (hooks.end_pass) {
                hooks.end_pass(hooks.user, MGL_PASS_RENDER, enc);
            }
        }
    }

    bool texturesAlias(MGLResourceId a, MGLResourceId b) const {
        if (a == MGL_RESOURCE_ID_INVALID || b == MGL_RESOURCE_ID_INVALID) return false;
        if (a == b) return true;
        if (!resources) return false;
        void* ra = mglResourceTableGetAliasRoot(resources, a);
        void* rb = mglResourceTableGetAliasRoot(resources, b);
        return ra != nullptr && ra == rb;
    }

    bool clearOverlapsFB(const MGLBlockFramebuffer* clr_fb,
                         const MGLPayloadClear* clr,
                         const MGLBlockFramebuffer* target_fb,
                         bool omit_target_depth,
                         bool omit_target_stencil) const {
        if (!clr_fb || !clr || !target_fb) return true;
        if (target_fb->is_default_fbo) return clr_fb->is_default_fbo != 0u;
        if ((clr->clear_mask & 0x4000u) != 0u) {
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((clr->color_buf_mask & (1u << ci)) == 0u) continue;
                if ((clr_fb->color_attachment_mask & (1u << ci)) == 0u) continue;
                const MGLResourceId tid = clr_fb->color[ci].texture_id;
                if (tid == MGL_RESOURCE_ID_INVALID) continue;
                for (uint32_t tj = 0u; tj < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++tj) {
                    if ((target_fb->color_attachment_mask & (1u << tj)) != 0u &&
                        texturesAlias(target_fb->color[tj].texture_id, tid)) {
                        return true;
                    }
                }
                if (!omit_target_depth && texturesAlias(target_fb->depth.texture_id, tid)) return true;
                if (!omit_target_stencil && texturesAlias(target_fb->stencil.texture_id, tid)) return true;
            }
        }
        if ((clr->clear_mask & 0x0100u) != 0u &&
            clr_fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            const MGLResourceId did = clr_fb->depth.texture_id;
            if (!omit_target_depth && texturesAlias(target_fb->depth.texture_id, did)) return true;
            if (!omit_target_stencil && texturesAlias(target_fb->stencil.texture_id, did)) return true;
            for (uint32_t tj = 0u; tj < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++tj) {
                if ((target_fb->color_attachment_mask & (1u << tj)) != 0u &&
                    texturesAlias(target_fb->color[tj].texture_id, did)) {
                    return true;
                }
            }
        }
        if ((clr->clear_mask & 0x0400u) != 0u &&
            clr_fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            const MGLResourceId sid = clr_fb->stencil.texture_id;
            if (!omit_target_stencil && texturesAlias(target_fb->stencil.texture_id, sid)) return true;
            if (!omit_target_depth && texturesAlias(target_fb->depth.texture_id, sid)) return true;
            for (uint32_t tj = 0u; tj < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++tj) {
                if ((target_fb->color_attachment_mask & (1u << tj)) != 0u &&
                    texturesAlias(target_fb->color[tj].texture_id, sid)) {
                    return true;
                }
            }
        }
        return false;
    }

    static bool sameCleanClearEntry(const PendingAttachmentClear& a,
                                      const PendingAttachmentClear& b) {
        if (a.tex_id != b.tex_id ||
            a.level != b.level ||
            a.layer != b.layer ||
            a.aspect != b.aspect ||
            a.value_kind != b.value_kind ||
            a.force_linear != b.force_linear ||
            a.gl_format != b.gl_format) {
            return false;
        }
        if (a.aspect == 0u) {
            return std::memcmp(a.color, b.color, sizeof(a.color)) == 0 &&
                   std::memcmp(a.icolor, b.icolor, sizeof(a.icolor)) == 0 &&
                   std::memcmp(a.ucolor, b.ucolor, sizeof(a.ucolor)) == 0;
        }
        if (a.aspect == 1u) {
            return std::memcmp(&a.depth, &b.depth, sizeof(a.depth)) == 0;
        }
        return a.stencil == b.stencil;
    }

    void invalidateCleanForTexture(MGLResourceId tex_id) {
        if (clean_cleared.empty() || tex_id == MGL_RESOURCE_ID_INVALID) return;
        size_t w = 0u;
        for (size_t i = 0u; i < clean_cleared.size(); ++i) {
            if (texturesAlias(clean_cleared[i].tex_id, tex_id)) continue;
            if (w != i) clean_cleared[w] = clean_cleared[i];
            ++w;
        }
        clean_cleared.resize(w);
    }

    void invalidateCleanForMtlTexture(const void* mtl_tex) {
        if (clean_cleared.empty()) return;
        if (!mtl_tex || !resources) {
            clean_cleared.clear();
            return;
        }
        const void* target_root = mglRenderTextureAliasRoot(mtl_tex);
        if (!target_root) {
            clean_cleared.clear();
            return;
        }
        size_t w = 0u;
        for (size_t i = 0u; i < clean_cleared.size(); ++i) {
            void* cur_root = mglResourceTableGetAliasRoot(resources, clean_cleared[i].tex_id);
            if (!cur_root || cur_root == target_root) {
                continue;
            }
            if (w != i) clean_cleared[w] = clean_cleared[i];
            ++w;
        }
        clean_cleared.resize(w);
    }

    void invalidateCleanForSubres(MGLResourceId tex_id,
                                  uint32_t level,
                                  uint32_t layer,
                                  uint8_t aspect) {
        if (clean_cleared.empty() || tex_id == MGL_RESOURCE_ID_INVALID) return;
        size_t w = 0u;
        for (size_t i = 0u; i < clean_cleared.size(); ++i) {
            const PendingAttachmentClear& c = clean_cleared[i];
            const bool exact = (c.tex_id == tex_id && c.level == level &&
                                c.layer == layer && c.aspect == aspect);
            const bool alias_other = (c.tex_id != tex_id && texturesAlias(c.tex_id, tex_id));
            if (exact || alias_other) continue;
            if (w != i) clean_cleared[w] = c;
            ++w;
        }
        clean_cleared.resize(w);
    }

    void invalidateCleanForFB(const MGLBlockFramebuffer* fb,
                              bool omit_d = false,
                              bool omit_s = false) {
        if (clean_cleared.empty() || !fb || fb->is_default_fbo) return;
        const uint32_t active_mask = activeColorAttachmentMask(fb);
        for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
            if ((active_mask & (1u << ci)) != 0u &&
                fb->color[ci].texture_id != MGL_RESOURCE_ID_INVALID) {
                invalidateCleanForTexture(fb->color[ci].texture_id);
            }
        }
        if (!omit_d && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            invalidateCleanForTexture(fb->depth.texture_id);
        }
        if (!omit_s && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            invalidateCleanForTexture(fb->stencil.texture_id);
        }
    }

    void recordCleanCleared(const PendingAttachmentClear& pc) {
        if (pc.tex_id == MGL_RESOURCE_ID_INVALID) return;
        if (resources && !mglResourceTableGetObject(resources, pc.tex_id)) return;
        invalidateCleanForSubres(pc.tex_id, pc.level, pc.layer, pc.aspect);
        if (clean_cleared.size() >= 64u) {
            clean_cleared.erase(clean_cleared.begin());
        }
        clean_cleared.push_back(pc);
    }

    void syncExternalTextureWrites() {
        if (resources) {
            const uint64_t rep_epoch = mglResourceTableReplaceEpoch(resources);
            if (rep_epoch != last_clean_replace_epoch) {
                clean_cleared.clear();
                last_clean_replace_epoch = rep_epoch;
            }
        }
        const uint64_t cur = g_ext_tex_write_epoch.load(std::memory_order_acquire);
        if (cur == last_ext_tex_write_epoch) return;
        if (clean_cleared.empty() || (cur - last_ext_tex_write_epoch) > kExtTexWriteRingSize) {
            clean_cleared.clear();
            last_ext_tex_write_epoch = cur;
            return;
        }
        const uint64_t start = last_ext_tex_write_epoch + 1u;
        const uint64_t count = cur - last_ext_tex_write_epoch;
        const void* ptrs[kExtTexWriteRingSize];
        uint64_t n = 0u;
        bool overflow = false;
        {
            std::lock_guard<std::mutex> lock(g_ext_tex_write_mu);
            const uint64_t latest = g_ext_tex_write_epoch.load(std::memory_order_relaxed);
            if ((latest - last_ext_tex_write_epoch) > kExtTexWriteRingSize) {
                overflow = true;
            } else {
                for (uint64_t seq = start; seq <= latest; ++seq) {
                    const ExtTexWriteEvent& ev =
                        g_ext_tex_write_ring[seq & (kExtTexWriteRingSize - 1u)];
                    if (ev.seq != seq) {
                        overflow = true;
                        break;
                    }
                    ptrs[n++] = ev.mtl_tex;
                }
                last_ext_tex_write_epoch = latest;
            }
            if (overflow) {
                last_ext_tex_write_epoch = latest;
            }
        }
        if (overflow) {
            clean_cleared.clear();
            return;
        }
        (void)count;
        for (uint64_t i = 0u; i < n; ++i) {
            invalidateCleanForMtlTexture(ptrs[i]);
            if (clean_cleared.empty()) break;
        }
    }

    void upsertPendingClear(const PendingAttachmentClear& entry) {
        if (!pending_clears.empty()) {
            const MGLResourceId new_tid = entry.tex_id;
            materializePendingClearsMatching([this, new_tid](const PendingAttachmentClear& pc) {
                return pc.tex_id != new_tid && texturesAlias(pc.tex_id, new_tid);
            });
        }
        for (PendingAttachmentClear& cur : pending_clears) {
            if (cur.tex_id == entry.tex_id &&
                cur.level == entry.level &&
                cur.layer == entry.layer &&
                cur.aspect == entry.aspect) {
                cur = entry;
                pending_clears_gen++;
                last_pclr_checked_res_blk = MGL_BLOCK_ID_INVALID;
                invalidateCleanForSubres(entry.tex_id, entry.level, entry.layer, entry.aspect);
                return;
            }
        }
        for (const PendingAttachmentClear& c : clean_cleared) {
            if (sameCleanClearEntry(c, entry)) {
                stats.redundant_clears_skipped++;
                return;
            }
        }
        invalidateCleanForSubres(entry.tex_id, entry.level, entry.layer, entry.aspect);
        pending_clears.push_back(entry);
        pending_clears_gen++;
        last_pclr_checked_res_blk = MGL_BLOCK_ID_INVALID;
    }

    void deferClearForFB(const MGLBlockFramebuffer* fb, const MGLPayloadClear* clr) {
        syncExternalTextureWrites();
        if ((clr->clear_mask & 0x4000u) != 0u) {
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((clr->color_buf_mask & (1u << ci)) == 0u) continue;
                if ((fb->color_attachment_mask & (1u << ci)) == 0u) continue;
                const MGLResourceId tid = fb->color[ci].texture_id;
                if (tid == MGL_RESOURCE_ID_INVALID) continue;
                PendingAttachmentClear pc{};
                pc.tex_id = tid;
                pc.level = fb->color[ci].level;
                pc.layer = fb->color[ci].layer;
                pc.aspect = 0u;
                pc.value_kind = clr->color_value_kind[ci];
                pc.force_linear = (fb->color[ci].pad[1] & (1u << 1)) != 0u ? 1u : 0u;
                pc.gl_format = fb->color[ci].gl_format;
                std::memcpy(pc.color, clr->color[ci], sizeof(pc.color));
                std::memcpy(pc.icolor, clr->icolor[ci], sizeof(pc.icolor));
                std::memcpy(pc.ucolor, clr->ucolor[ci], sizeof(pc.ucolor));
                upsertPendingClear(pc);
            }
        }
        if ((clr->clear_mask & 0x0100u) != 0u &&
            fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            PendingAttachmentClear pc{};
            pc.tex_id = fb->depth.texture_id;
            pc.level = fb->depth.level;
            pc.layer = fb->depth.layer;
            pc.aspect = 1u;
            pc.gl_format = fb->depth.gl_format;
            pc.depth = clr->depth;
            upsertPendingClear(pc);
        }
        if ((clr->clear_mask & 0x0400u) != 0u &&
            fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            PendingAttachmentClear pc{};
            pc.tex_id = fb->stencil.texture_id;
            pc.level = fb->stencil.level;
            pc.layer = fb->stencil.layer;
            pc.aspect = 2u;
            pc.gl_format = fb->stencil.gl_format;
            pc.stencil = clr->stencil;
            upsertPendingClear(pc);
        }
    }

    struct InvalidatedAttachment {
        bool is_default = false;
        MGLResourceId tex_id = MGL_RESOURCE_ID_INVALID;
        uint32_t level = 0u;
        uint32_t layer = 0u;
        uint8_t aspect = 0u; /* 0=color, 1=depth, 2=stencil */
    };
    std::vector<InvalidatedAttachment> invalidated_attachments;

    void recordInvalidated(const InvalidatedAttachment& inv) {
        if (!inv.is_default && inv.tex_id == MGL_RESOURCE_ID_INVALID) return;
        for (const InvalidatedAttachment& e : invalidated_attachments) {
            if (e.is_default == inv.is_default &&
                e.aspect == inv.aspect &&
                (inv.is_default ||
                 (e.tex_id == inv.tex_id && e.level == inv.level && e.layer == inv.layer))) {
                return;
            }
        }
        invalidated_attachments.push_back(inv);
        if (!inv.is_default) {
            size_t w = 0u;
            for (size_t i = 0u; i < pending_clears.size(); ++i) {
                const PendingAttachmentClear& pc = pending_clears[i];
                if (pc.tex_id == inv.tex_id && pc.level == inv.level &&
                    pc.layer == inv.layer && pc.aspect == inv.aspect) {
                    continue;
                }
                if (w != i) pending_clears[w] = pending_clears[i];
                ++w;
            }
            if (w != pending_clears.size()) {
                pending_clears.resize(w);
                pending_clears_gen++;
                last_pclr_checked_res_blk = MGL_BLOCK_ID_INVALID;
            }
        }
    }

    bool consumeInvalidated(bool is_default,
                            MGLResourceId tex_id,
                            uint32_t level,
                            uint32_t layer,
                            uint8_t aspect) {
        if (invalidated_attachments.empty()) return false;
        for (size_t i = 0u; i < invalidated_attachments.size(); ++i) {
            const InvalidatedAttachment& e = invalidated_attachments[i];
            if (e.is_default != is_default || e.aspect != aspect) continue;
            if (is_default ||
                (e.tex_id == tex_id && e.level == level && e.layer == layer)) {
                invalidated_attachments.erase(
                    invalidated_attachments.begin() + static_cast<ptrdiff_t>(i));
                return true;
            }
        }
        return false;
    }

    void clearInvalidatedForTexture(MGLResourceId tex_id) {
        if (invalidated_attachments.empty() || tex_id == MGL_RESOURCE_ID_INVALID) return;
        size_t w = 0u;
        for (size_t i = 0u; i < invalidated_attachments.size(); ++i) {
            const InvalidatedAttachment& e = invalidated_attachments[i];
            if (!e.is_default && texturesAlias(e.tex_id, tex_id)) continue;
            if (w != i) invalidated_attachments[w] = e;
            ++w;
        }
        invalidated_attachments.resize(w);
    }

    void clearInvalidatedForDefaultAspects(uint32_t mask) {
        if (invalidated_attachments.empty() || mask == 0u) return;
        size_t w = 0u;
        for (size_t i = 0u; i < invalidated_attachments.size(); ++i) {
            const InvalidatedAttachment& e = invalidated_attachments[i];
            if (e.is_default &&
                ((e.aspect == 0u && (mask & 0x4000u) != 0u) ||
                 (e.aspect == 1u && (mask & 0x0100u) != 0u) ||
                 (e.aspect == 2u && (mask & 0x0400u) != 0u))) {
                continue;
            }
            if (w != i) invalidated_attachments[w] = e;
            ++w;
        }
        invalidated_attachments.resize(w);
    }

    void applyInvalidatePayload(const MGLPayloadInvalidate& inv) {
        if (active_pass_kind == MGL_PASS_RENDER && active_fb_snapshot_valid) {
            uint8_t dc_color = 0u;
            bool dc_depth = false;
            bool dc_stencil = false;
            if (inv.is_default_fbo) {
                if (active_fb_snapshot.is_default_fbo) {
                    if ((inv.color_mask & 1u) != 0u &&
                        (active_fb_snapshot.color[0].pad[0] & 4u) != 0u) {
                        dc_color |= 1u;
                    }
                    if (inv.depth_invalidate && !active_omit_depth &&
                        (active_fb_snapshot.depth.pad[0] & 4u) != 0u) {
                        dc_depth = true;
                    }
                    if (inv.stencil_invalidate && !active_omit_stencil &&
                        (active_fb_snapshot.stencil.pad[0] & 4u) != 0u) {
                        dc_stencil = true;
                    }
                }
            } else if (!active_fb_snapshot.is_default_fbo) {
                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                    if ((active_fb_snapshot.color_attachment_mask & (1u << ci)) == 0u) continue;
                    const auto& att = active_fb_snapshot.color[ci];
                    if (att.texture_id == MGL_RESOURCE_ID_INVALID || att.layered ||
                        (att.pad[0] & 4u) == 0u) {
                        continue;
                    }
                    for (uint32_t ii = 0u; ii < 8u; ++ii) {
                        if ((inv.color_mask & (1u << ii)) != 0u &&
                            inv.color[ii].tex_id == att.texture_id &&
                            inv.color[ii].level == att.level &&
                            inv.color[ii].layer == att.layer) {
                            dc_color |= static_cast<uint8_t>(1u << ci);
                            break;
                        }
                    }
                }
                if (inv.depth_invalidate &&
                    inv.depth.tex_id != MGL_RESOURCE_ID_INVALID &&
                    !active_omit_depth &&
                    !active_fb_snapshot.depth.layered &&
                    (active_fb_snapshot.depth.pad[0] & 4u) != 0u &&
                    active_fb_snapshot.depth.texture_id == inv.depth.tex_id &&
                    active_fb_snapshot.depth.level == inv.depth.level &&
                    active_fb_snapshot.depth.layer == inv.depth.layer) {
                    dc_depth = true;
                }
                if (inv.stencil_invalidate &&
                    inv.stencil.tex_id != MGL_RESOURCE_ID_INVALID &&
                    !active_omit_stencil &&
                    !active_fb_snapshot.stencil.layered &&
                    (active_fb_snapshot.stencil.pad[0] & 4u) != 0u &&
                    active_fb_snapshot.stencil.texture_id == inv.stencil.tex_id &&
                    active_fb_snapshot.stencil.level == inv.stencil.level &&
                    active_fb_snapshot.stencil.layer == inv.stencil.layer) {
                    dc_stencil = true;
                }
            }
            if (dc_color != 0u || dc_depth || dc_stencil) {
                setNextPassReason("inv");
                closeActivePassWithStoreOverrides(dc_color, dc_depth, dc_stencil);
                if (hazard) mglHazardTrackerEndPass(hazard);
            }
        }
        if (inv.is_default_fbo) {
            if ((inv.color_mask & 1u) != 0u) {
                if (pending_default_clear_valid) {
                    pending_default_clear.clear_mask &= ~0x4000u;
                }
                recordInvalidated(InvalidatedAttachment{true, MGL_RESOURCE_ID_INVALID, 0u, 0u, 0u});
            }
            if (inv.depth_invalidate) {
                if (pending_default_clear_valid) {
                    pending_default_clear.clear_mask &= ~0x0100u;
                }
                recordInvalidated(InvalidatedAttachment{true, MGL_RESOURCE_ID_INVALID, 0u, 0u, 1u});
            }
            if (inv.stencil_invalidate) {
                if (pending_default_clear_valid) {
                    pending_default_clear.clear_mask &= ~0x0400u;
                }
                recordInvalidated(InvalidatedAttachment{true, MGL_RESOURCE_ID_INVALID, 0u, 0u, 2u});
            }
            if (pending_default_clear_valid && (pending_default_clear.clear_mask & 0x4500u) == 0u) {
                pending_default_clear_valid = false;
            }
            return;
        }
        for (uint32_t ci = 0u; ci < 8u; ++ci) {
            if ((inv.color_mask & (1u << ci)) != 0u &&
                inv.color[ci].tex_id != MGL_RESOURCE_ID_INVALID) {
                invalidateCleanForTexture(inv.color[ci].tex_id);
                recordInvalidated(InvalidatedAttachment{
                    false, inv.color[ci].tex_id, inv.color[ci].level, inv.color[ci].layer, 0u});
            }
        }
        if (inv.depth_invalidate && inv.depth.tex_id != MGL_RESOURCE_ID_INVALID) {
            invalidateCleanForTexture(inv.depth.tex_id);
            recordInvalidated(InvalidatedAttachment{
                false, inv.depth.tex_id, inv.depth.level, inv.depth.layer, 1u});
        }
        if (inv.stencil_invalidate && inv.stencil.tex_id != MGL_RESOURCE_ID_INVALID) {
            invalidateCleanForTexture(inv.stencil.tex_id);
            recordInvalidated(InvalidatedAttachment{
                false, inv.stencil.tex_id, inv.stencil.level, inv.stencil.layer, 2u});
        }
    }

    void queryAttachmentDims(MGLResourceId tid, uint32_t level,
                             uint32_t& out_w, uint32_t& out_h, uint32_t& out_samples) const {
        out_w = 0u;
        out_h = 0u;
        out_samples = 1u;
        if (!resources || tid == MGL_RESOURCE_ID_INVALID) return;
        void* obj = mglResourceTableGetObject(resources, tid);
        if (!obj) return;
        (void)mglRenderGetTextureDims(obj, level, &out_w, &out_h, &out_samples);
    }

    template <typename PredFn>
    void materializePendingClearsMatching(PredFn&& pred, bool end_hazard_pass = true) {
        if (pending_clears.empty()) return;
        std::vector<PendingAttachmentClear> to_run;
        size_t keep = 0u;
        for (size_t i = 0u; i < pending_clears.size(); ++i) {
            if (pred(pending_clears[i])) {
                to_run.push_back(pending_clears[i]);
            } else {
                if (keep != i) pending_clears[keep] = pending_clears[i];
                ++keep;
            }
        }
        if (to_run.empty()) return;
        pending_clears.resize(keep);
        pending_clears_gen++;
        last_pclr_checked_res_blk = MGL_BLOCK_ID_INVALID;

        if (!current_cb || !hooks.begin_render_pass_fb) return;
        setNextPassReason("pclr");
        closeActivePass();
        if (end_hazard_pass && hazard) mglHazardTrackerEndPass(hazard);

        std::vector<uint8_t> consumed(to_run.size(), 0u);
        for (size_t i = 0u; i < to_run.size(); ++i) {
            if (consumed[i]) continue;
            consumed[i] = 1u;
            const PendingAttachmentClear& pc = to_run[i];
            if (resources && !mglResourceTableGetObject(resources, pc.tex_id)) {
                continue;
            }
            uint32_t gw = 0u, gh = 0u, gs = 1u;
            queryAttachmentDims(pc.tex_id, pc.level, gw, gh, gs);

            MGLBlockFramebuffer mfb{};
            std::memset(&mfb, 0, sizeof(mfb));
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                mfb.color[ci].texture_id = MGL_RESOURCE_ID_INVALID;
                mfb.draw_buffers[ci] = 0xFFu;
            }
            mfb.depth.texture_id = MGL_RESOURCE_ID_INVALID;
            mfb.stencil.texture_id = MGL_RESOURCE_ID_INVALID;
            mfb.samples = static_cast<uint16_t>(gs > 0u ? gs : 1u);
            mfb.width = gw;
            mfb.height = gh;

            MGLPayloadClear mclr{};
            std::memset(&mclr, 0, sizeof(mclr));

            uint32_t color_count = 0u;
            bool has_depth = false;
            bool has_stencil = false;
            std::vector<PendingAttachmentClear> pass_clears;
            auto addColorSlot = [&](const PendingAttachmentClear& c) {
                const uint32_t slot = color_count++;
                mfb.color_attachment_mask |= (1u << slot);
                mfb.draw_buffers[slot] = static_cast<uint8_t>(slot);
                mfb.color[slot].texture_id = c.tex_id;
                mfb.color[slot].level = c.level;
                mfb.color[slot].layer = c.layer;
                mfb.color[slot].gl_format = c.gl_format;
                if (c.force_linear) mfb.color[slot].pad[1] |= (1u << 1);
                mclr.clear_mask |= 0x4000u;
                mclr.color_buf_mask |= (1u << slot);
                mclr.color_write_mask[slot] = 0xFu;
                mclr.color_value_kind[slot] = c.value_kind;
                std::memcpy(mclr.color[slot], c.color, sizeof(mclr.color[slot]));
                std::memcpy(mclr.icolor[slot], c.icolor, sizeof(mclr.icolor[slot]));
                std::memcpy(mclr.ucolor[slot], c.ucolor, sizeof(mclr.ucolor[slot]));
                clearInvalidatedForTexture(c.tex_id);
                pass_clears.push_back(c);
            };
            auto addDepthSlot = [&](const PendingAttachmentClear& d) {
                has_depth = true;
                mfb.depth.texture_id = d.tex_id;
                mfb.depth.level = d.level;
                mfb.depth.layer = d.layer;
                mfb.depth.gl_format = d.gl_format;
                mclr.clear_mask |= 0x0100u;
                mclr.depth = d.depth;
                clearInvalidatedForTexture(d.tex_id);
                pass_clears.push_back(d);
            };
            auto addStencilSlot = [&](const PendingAttachmentClear& s) {
                has_stencil = true;
                mfb.stencil.texture_id = s.tex_id;
                mfb.stencil.level = s.level;
                mfb.stencil.layer = s.layer;
                mfb.stencil.gl_format = s.gl_format;
                mclr.clear_mask |= 0x0400u;
                mclr.stencil = s.stencil;
                mclr.stencil_write_mask = 0xFFu;
                clearInvalidatedForTexture(s.tex_id);
                pass_clears.push_back(s);
            };

            if (pc.aspect == 0u) addColorSlot(pc);
            else if (pc.aspect == 1u) addDepthSlot(pc);
            else addStencilSlot(pc);

            /* Batch compatible pending clears of identical (width, height, samples)
             * into a single TBDR RenderPass (eliminating back-to-back empty passes). */
            for (size_t j = i + 1u; j < to_run.size(); ++j) {
                if (consumed[j]) continue;
                const PendingAttachmentClear& other = to_run[j];
                if (resources && !mglResourceTableGetObject(resources, other.tex_id)) {
                    continue;
                }
                uint32_t ow = 0u, oh = 0u, os = 1u;
                queryAttachmentDims(other.tex_id, other.level, ow, oh, os);
                if (ow != gw || oh != gh || os != gs) continue;

                if (other.aspect == 0u) {
                    if (color_count >= MGL_ABI_MAX_COLOR_ATTACHMENTS) continue;
                    bool aliases = false;
                    for (uint32_t ci = 0u; ci < color_count; ++ci) {
                        if (texturesAlias(mfb.color[ci].texture_id, other.tex_id)) {
                            aliases = true;
                            break;
                        }
                    }
                    if (!aliases && has_depth && texturesAlias(mfb.depth.texture_id, other.tex_id)) aliases = true;
                    if (!aliases && has_stencil && texturesAlias(mfb.stencil.texture_id, other.tex_id)) aliases = true;
                    if (aliases) continue;
                    consumed[j] = 1u;
                    addColorSlot(other);
                } else if (other.aspect == 1u) {
                    if (has_depth) continue;
                    if (has_stencil &&
                        !(mfb.stencil.texture_id == other.tex_id &&
                          mfb.stencil.level == other.level &&
                          mfb.stencil.layer == other.layer)) {
                        continue;
                    }
                    bool aliases = false;
                    for (uint32_t ci = 0u; ci < color_count; ++ci) {
                        if (texturesAlias(mfb.color[ci].texture_id, other.tex_id)) {
                            aliases = true;
                            break;
                        }
                    }
                    if (aliases) continue;
                    consumed[j] = 1u;
                    addDepthSlot(other);
                } else {
                    if (has_stencil) continue;
                    if (has_depth &&
                        !(mfb.depth.texture_id == other.tex_id &&
                          mfb.depth.level == other.level &&
                          mfb.depth.layer == other.layer)) {
                        continue;
                    }
                    bool aliases = false;
                    for (uint32_t ci = 0u; ci < color_count; ++ci) {
                        if (texturesAlias(mfb.color[ci].texture_id, other.tex_id)) {
                            aliases = true;
                            break;
                        }
                    }
                    if (aliases) continue;
                    consumed[j] = 1u;
                    addStencilSlot(other);
                }
            }
            mfb.draw_buffer_count = color_count;
            void* enc = hooks.begin_render_pass_fb(
                hooks.user, current_cb, &mfb, true, &mclr);
            if (enc) {
                last_cb_signal_val = 0u;
                stats.passes_opened++;
                if (hooks.end_pass) {
                    hooks.end_pass(hooks.user, MGL_PASS_RENDER, enc);
                }
                for (const PendingAttachmentClear& cc : pass_clears) {
                    recordCleanCleared(cc);
                }
            }
        }
    }

    void materializeAllPendingClears() {
        materializePendingClearsMatching([](const PendingAttachmentClear&) { return true; });
        materializePendingDefaultClear();
    }

    void discardPendingClearsForFullBlitDst(const MGLPayloadBlit* bl) {
        if (!bl) return;
        const int32_t dst_min_x = std::min(bl->dst_x0, bl->dst_x1);
        const int32_t dst_max_x = std::max(bl->dst_x0, bl->dst_x1);
        const int32_t dst_min_y = std::min(bl->dst_y0, bl->dst_y1);
        const int32_t dst_max_y = std::max(bl->dst_y0, bl->dst_y1);
        const bool unclipped_origin =
            ((bl->flags & MGL_BLIT_FLAG_SCISSORED) == 0u) &&
            dst_min_x <= 0 && dst_min_y <= 0;

        if (pending_default_clear_valid) {
            if ((bl->flags & MGL_BLIT_FLAG_SRC_DEFAULT) != 0u) {
                materializePendingDefaultClear(bl->mask & 0x4500u);
            }
            if (pending_default_clear_valid && (bl->flags & MGL_BLIT_FLAG_DST_DEFAULT) != 0u) {
                const uint32_t aspect_mask = bl->mask & 0x4500u;
                const bool full_default =
                    unclipped_origin &&
                    pending_default_clear_fb.width > 0u &&
                    pending_default_clear_fb.height > 0u &&
                    dst_max_x >= static_cast<int32_t>(pending_default_clear_fb.width) &&
                    dst_max_y >= static_cast<int32_t>(pending_default_clear_fb.height);
                if (full_default) {
                    pending_default_clear.clear_mask &= ~aspect_mask;
                    if ((pending_default_clear.clear_mask & 0x4500u) == 0u) {
                        pending_default_clear_valid = false;
                    }
                    stats.redundant_clears_skipped++;
                } else if (aspect_mask != 0u) {
                    materializePendingDefaultClear(aspect_mask);
                }
            }
        }

        if (pending_clears.empty() || !unclipped_origin ||
            (bl->flags & MGL_BLIT_FLAG_DST_DEFAULT) != 0u) {
            return;
        }
        auto tryDiscardSubres = [&](MGLResourceId dst_tid, uint32_t dst_lvl,
                                    uint32_t dst_layer, uint8_t aspect,
                                    MGLResourceId src_tid) {
            if (pending_clears.empty() || dst_tid == MGL_RESOURCE_ID_INVALID) return;
            if (src_tid != MGL_RESOURCE_ID_INVALID && texturesAlias(dst_tid, src_tid)) return;
            uint32_t dw = 0u, dh = 0u, ds = 1u;
            queryAttachmentDims(dst_tid, dst_lvl, dw, dh, ds);
            if (dw == 0u || dh == 0u || ds > 1u) return;
            if (dst_max_x < static_cast<int32_t>(dw) ||
                dst_max_y < static_cast<int32_t>(dh)) {
                return;
            }
            size_t w = 0u;
            for (size_t i = 0u; i < pending_clears.size(); ++i) {
                const PendingAttachmentClear& pc = pending_clears[i];
                if (pc.tex_id == dst_tid && pc.level == dst_lvl &&
                    pc.layer == dst_layer && pc.aspect == aspect) {
                    stats.redundant_clears_skipped++;
                    continue;
                }
                if (w != i) pending_clears[w] = pc;
                ++w;
            }
            if (w != pending_clears.size()) {
                pending_clears.resize(w);
                pending_clears_gen++;
                last_pclr_checked_res_blk = MGL_BLOCK_ID_INVALID;
            }
        };
        if ((bl->mask & 0x0100u) != 0u) {
            tryDiscardSubres(bl->depth_dst.tex_id, bl->depth_dst.level,
                             bl->depth_dst.slice, 1u, bl->depth_src.tex_id);
        }
        if ((bl->mask & 0x0400u) != 0u) {
            tryDiscardSubres(bl->stencil_dst.tex_id, bl->stencil_dst.level,
                             bl->stencil_dst.slice, 2u, bl->stencil_src.tex_id);
        }
        if ((bl->mask & 0x4000u) != 0u) {
            const uint32_t cn = bl->color_dst_count <= 8u ? bl->color_dst_count : 8u;
            for (uint32_t ci = 0u; ci < cn; ++ci) {
                tryDiscardSubres(bl->color_dst[ci].tex_id, bl->color_dst[ci].level,
                                 bl->color_dst[ci].slice, 0u, bl->color_src.tex_id);
            }
        }
    }

    void materializePendingClearsForTexture(MGLResourceId tex_id) {
        if (pending_clears.empty() || tex_id == MGL_RESOURCE_ID_INVALID) return;
        materializePendingClearsMatching([this, tex_id](const PendingAttachmentClear& pc) {
            return texturesAlias(pc.tex_id, tex_id);
        });
    }

    void materializePendingClearsForFB(const MGLBlockFramebuffer* fb,
                                       bool end_hazard_pass = true) {
        if (pending_clears.empty() || !fb || fb->is_default_fbo) return;
        materializePendingClearsMatching([this, fb](const PendingAttachmentClear& pc) {
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((fb->color_attachment_mask & (1u << ci)) != 0u &&
                    texturesAlias(fb->color[ci].texture_id, pc.tex_id)) {
                    return true;
                }
            }
            if (texturesAlias(fb->depth.texture_id, pc.tex_id)) return true;
            if (texturesAlias(fb->stencil.texture_id, pc.tex_id)) return true;
            return false;
        }, end_hazard_pass);
    }

    void materializePendingClearsForOpReads(const MGLLoweredOp& op,
                                            MGLBlockLookupFn lookup,
                                            const void* block_store) {
        if (pending_clears.empty()) return;
        const auto* prog = opBlock<MGLBlockProgram>(op, MGL_BLK_PROGRAM, lookup, block_store);
        if (prog && (prog->flags & ((1u << 11) | (1u << 16))) != 0u) {
            materializeAllPendingClears();
            return;
        }
        const bool is_usage_op =
            (op.kind == MGL_OP_BLIT_UPDATE_TEXTURE ||
             op.kind == MGL_OP_BLIT_COPY_IMAGE ||
             op.kind == MGL_OP_BLIT_GENERATE_MIPMAPS ||
             op.kind == MGL_OP_BLIT_FRAMEBUFFER ||
             op.kind == MGL_OP_COMPUTE_DISPATCH ||
             op.kind == MGL_OP_COMPUTE_DISPATCH_INDIRECT);
        const MGLBlockId res_blk = op.sv.blk[MGL_BLK_RESOURCES];
        if (!is_usage_op &&
            res_blk == last_pclr_checked_res_blk &&
            last_pclr_checked_gen == pending_clears_gen) {
            return;
        }
        const auto* res = opBlock<MGLBlockResources>(op, MGL_BLK_RESOURCES, lookup, block_store);
        if (res && res->texture_slot_count > 0u) {
            const uint32_t n = res->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                ? res->texture_slot_count
                : MGL_ABI_MAX_STAGE_TEXTURES;
            materializePendingClearsMatching([this, res, n](const PendingAttachmentClear& pc) {
                void* pc_root = resources ? mglResourceTableGetAliasRoot(resources, pc.tex_id) : nullptr;
                for (uint32_t ti = 0u; ti < n; ++ti) {
                    const MGLResourceId tid = res->texture_slots[ti].texture_id;
                    if (tid == MGL_RESOURCE_ID_INVALID) continue;
                    if (tid == pc.tex_id) return true;
                    if (pc_root && mglResourceTableGetAliasRoot(resources, tid) == pc_root) {
                        return true;
                    }
                }
                return false;
            });
            if (pending_clears.empty()) return;
        }
        if (is_usage_op) {
            const uint32_t ucnt = op.usage_count <= MGL_LOWERED_MAX_USAGES
                ? op.usage_count : MGL_LOWERED_MAX_USAGES;
            materializePendingClearsMatching([this, &op, ucnt](const PendingAttachmentClear& pc) {
                void* pc_root = resources ? mglResourceTableGetAliasRoot(resources, pc.tex_id) : nullptr;
                for (uint32_t ui = 0u; ui < ucnt; ++ui) {
                    const MGLResourceId tid = op.usages[ui].res_id;
                    if (tid == MGL_RESOURCE_ID_INVALID) continue;
                    if (tid == pc.tex_id) return true;
                    if (pc_root && mglResourceTableGetAliasRoot(resources, tid) == pc_root) {
                        return true;
                    }
                }
                return false;
            });
        } else if (!pending_clears.empty()) {
            last_pclr_checked_res_blk = res_blk;
            last_pclr_checked_gen = pending_clears_gen;
        }
    }

    /* Absorb matching pending clears for `fb` into `out_clr` (respecting
     * omit_depth/omit_stencil so omitted attachments stay deferred until used). */
    bool absorbPendingClearsForNewPass(const MGLBlockFramebuffer* fb,
                                       bool omit_depth,
                                       bool omit_stencil,
                                       bool base_has_clear,
                                       const MGLPayloadClear* base_clear,
                                       MGLPayloadClear& out_clr) {
        if (fb && fb->is_default_fbo && fb->samples <= 1u && pending_default_clear_valid) {
            bool has_any = (base_has_clear && base_clear != nullptr);
            if (has_any) {
                out_clr = *base_clear;
            } else {
                std::memset(&out_clr, 0, sizeof(out_clr));
            }
            const uint32_t dm = pending_default_clear.clear_mask;
            if ((dm & 0x4000u) != 0u) {
                if (!((has_any && (out_clr.clear_mask & 0x4000u) != 0u &&
                       (out_clr.color_buf_mask & 1u) != 0u))) {
                    out_clr.clear_mask |= 0x4000u;
                    out_clr.color_buf_mask |= 1u;
                    out_clr.color_write_mask[0] = 0xFu;
                    out_clr.color_value_kind[0] = pending_default_clear.color_value_kind[0];
                    std::memcpy(out_clr.color[0], pending_default_clear.color[0], sizeof(out_clr.color[0]));
                    std::memcpy(out_clr.icolor[0], pending_default_clear.icolor[0], sizeof(out_clr.icolor[0]));
                    std::memcpy(out_clr.ucolor[0], pending_default_clear.ucolor[0], sizeof(out_clr.ucolor[0]));
                    has_any = true;
                }
                pending_default_clear.clear_mask &= ~0x4000u;
            }
            if (!omit_depth && (dm & 0x0100u) != 0u) {
                if (!(has_any && (out_clr.clear_mask & 0x0100u) != 0u)) {
                    out_clr.clear_mask |= 0x0100u;
                    out_clr.depth = pending_default_clear.depth;
                    has_any = true;
                }
                pending_default_clear.clear_mask &= ~0x0100u;
            }
            if (!omit_stencil && (dm & 0x0400u) != 0u) {
                if (!(has_any && (out_clr.clear_mask & 0x0400u) != 0u)) {
                    out_clr.clear_mask |= 0x0400u;
                    out_clr.stencil = pending_default_clear.stencil;
                    out_clr.stencil_write_mask = pending_default_clear.stencil_write_mask;
                    has_any = true;
                }
                pending_default_clear.clear_mask &= ~0x0400u;
            }
            if ((pending_default_clear.clear_mask & 0x4500u) == 0u) {
                pending_default_clear_valid = false;
            }
            return has_any;
        }
        if (pending_clears.empty() || !fb || fb->is_default_fbo || fb->samples > 1u) {
            if (base_has_clear && base_clear) {
                out_clr = *base_clear;
                return true;
            }
            return false;
        }
        const uint32_t active_mask = activeColorAttachmentMask(fb);
        /* First materialize any pending clear that aliases an active attachment
         * of `fb` but cannot be absorbed directly into `fb`'s load action
         * (aliased texture view ID, layered attachment, or sRGB/linear view mismatch). */
        materializePendingClearsMatching([this, fb, active_mask, omit_depth, omit_stencil](
                                             const PendingAttachmentClear& pc) {
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((active_mask & (1u << ci)) == 0u) continue;
                const MGLResourceId tid = fb->color[ci].texture_id;
                if (!texturesAlias(tid, pc.tex_id)) continue;
                if (tid != pc.tex_id || pc.aspect != 0u || fb->color[ci].layered) {
                    return true;
                }
                if (fb->color[ci].level == pc.level &&
                    fb->color[ci].layer == pc.layer) {
                    const uint8_t fb_lin = (fb->color[ci].pad[1] & (1u << 1)) != 0u ? 1u : 0u;
                    if (fb_lin != pc.force_linear) return true;
                }
            }
            if (!omit_depth && texturesAlias(fb->depth.texture_id, pc.tex_id)) {
                if (fb->depth.texture_id != pc.tex_id || pc.aspect == 0u ||
                    (pc.aspect == 1u && fb->depth.layered)) {
                    return true;
                }
            }
            if (!omit_stencil && texturesAlias(fb->stencil.texture_id, pc.tex_id)) {
                if (fb->stencil.texture_id != pc.tex_id || pc.aspect == 0u ||
                    (pc.aspect == 2u && fb->stencil.layered)) {
                    return true;
                }
            }
            return false;
        }, false);

        bool has_any = (base_has_clear && base_clear != nullptr);
        if (has_any) {
            out_clr = *base_clear;
        } else {
            std::memset(&out_clr, 0, sizeof(out_clr));
        }

        auto consumeOne = [&](MGLResourceId tid, uint32_t lvl, uint32_t lyr,
                              uint8_t aspect, PendingAttachmentClear& out) -> bool {
            for (size_t i = 0u; i < pending_clears.size(); ++i) {
                const PendingAttachmentClear& pc = pending_clears[i];
                if (pc.tex_id == tid && pc.level == lvl &&
                    pc.layer == lyr && pc.aspect == aspect) {
                    out = pc;
                    pending_clears.erase(pending_clears.begin() + static_cast<ptrdiff_t>(i));
                    pending_clears_gen++;
                    last_pclr_checked_res_blk = MGL_BLOCK_ID_INVALID;
                    return true;
                }
            }
            return false;
        };

        for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
            if ((active_mask & (1u << ci)) == 0u) continue;
            if (fb->color[ci].texture_id == MGL_RESOURCE_ID_INVALID ||
                fb->color[ci].layered) continue;
            PendingAttachmentClear pc{};
            if (consumeOne(fb->color[ci].texture_id, fb->color[ci].level,
                           fb->color[ci].layer, 0u, pc)) {
                if (!(has_any && (out_clr.clear_mask & 0x4000u) != 0u &&
                      (out_clr.color_buf_mask & (1u << ci)) != 0u)) {
                    out_clr.clear_mask |= 0x4000u;
                    out_clr.color_buf_mask |= (1u << ci);
                    out_clr.color_write_mask[ci] = 0xFu;
                    out_clr.color_value_kind[ci] = pc.value_kind;
                    std::memcpy(out_clr.color[ci], pc.color, sizeof(out_clr.color[ci]));
                    std::memcpy(out_clr.icolor[ci], pc.icolor, sizeof(out_clr.icolor[ci]));
                    std::memcpy(out_clr.ucolor[ci], pc.ucolor, sizeof(out_clr.ucolor[ci]));
                    has_any = true;
                }
            }
        }
        if (!omit_depth && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID &&
            !fb->depth.layered) {
            PendingAttachmentClear pc{};
            if (consumeOne(fb->depth.texture_id, fb->depth.level,
                           fb->depth.layer, 1u, pc)) {
                if (!(has_any && (out_clr.clear_mask & 0x0100u) != 0u)) {
                    out_clr.clear_mask |= 0x0100u;
                    out_clr.depth = pc.depth;
                    has_any = true;
                }
            }
        }
        if (!omit_stencil && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID &&
            !fb->stencil.layered) {
            PendingAttachmentClear pc{};
            if (consumeOne(fb->stencil.texture_id, fb->stencil.level,
                           fb->stencil.layer, 2u, pc)) {
                if (!(has_any && (out_clr.clear_mask & 0x0400u) != 0u)) {
                    out_clr.clear_mask |= 0x0400u;
                    out_clr.stencil = pc.stencil;
                    out_clr.stencil_write_mask = 0xFFu;
                    has_any = true;
                }
            }
        }
        return has_any;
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
        constexpr uint32_t kShaderDrawParamsSlot = 13u;
        mglEncoderShadowSetBytes(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                 kShaderDrawParamsSlot,
                                 draw_params, sizeof(draw_params));
    }

    void closeActivePassWithStoreOverrides(uint8_t dc_color_att_mask,
                                           bool dc_depth,
                                           bool dc_stencil) {
        if (active_pass_kind == MGL_PASS_NONE) {
            flushPendingFenceTickets();
            return;
        }
        const bool was_render = active_pass_kind == MGL_PASS_RENDER;
        if (was_render && active_encoder && hooks.resolve_render_pass_stores) {
            hooks.resolve_render_pass_stores(
                hooks.user, active_encoder,
                dc_color_att_mask, dc_depth, dc_stencil);
            if (dc_color_att_mask != 0u || dc_depth || dc_stencil) {
                stats.deferred_stores_discarded++;
            }
        }
        if (hooks.end_pass && active_encoder) {
            hooks.end_pass(hooks.user, active_pass_kind, active_encoder);
        }
        active_encoder = nullptr;
        active_pass_kind = MGL_PASS_NONE;
        active_fb_blk = MGL_BLOCK_ID_INVALID;
        active_fb_snapshot_valid = false;
        active_omit_depth = false;
        active_omit_stencil = false;
        wrap_bound_zero[0] = false;
        wrap_bound_zero[1] = false;
        last_wrap_res_blk[0] = MGL_BLOCK_ID_INVALID;
        last_wrap_res_blk[1] = MGL_BLOCK_ID_INVALID;
        invalidateBoundState();
        mglEncoderShadowReset(&shadow, nullptr);
        if (was_render)
            mglRenderFlushEmulatedMSColor(current_cb);
        releaseFeedbackSnapshots();
        flushPendingFenceTickets();
    }

    void closeActivePass() {
        closeActivePassWithStoreOverrides(0u, false, false);
    }

    bool isAttachmentClearedLaterBeforeUse(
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
        int aspect /* 0=color, 1=depth, 2=stencil */,
        const uint8_t* skip_mask = nullptr,
        bool is_default_fbo = false) const {
        if (!packets || !lookup || (!is_default_fbo && res_id == MGL_RESOURCE_ID_INVALID) ||
            scan_start >= packet_count) {
            return false;
        }
        bool saw_pass_closing_op = false;
        for (uint32_t q = scan_start; q < packet_count; ++q) {
            if (skip_mask && skip_mask[q]) continue;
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
                case MGL_PKT_PRESENT:
                    if (is_default_fbo && (aspect == 1 || aspect == 2)) {
                        return true;
                    }
                    return false;
                case MGL_PKT_INVALIDATE: {
                    if (!payload_base ||
                        qp.payload_offset + sizeof(MGLPayloadInvalidate) > payload_size) {
                        continue;
                    }
                    MGLPayloadInvalidate inv{};
                    std::memcpy(&inv, payload_base + qp.payload_offset, sizeof(inv));
                    if (is_default_fbo) {
                        if (!inv.is_default_fbo) continue;
                        if (aspect == 0 && (inv.color_mask & 1u) != 0u) return true;
                        if (aspect == 1 && inv.depth_invalidate) return true;
                        if (aspect == 2 && inv.stencil_invalidate) return true;
                    } else if (!inv.is_default_fbo) {
                        if (aspect == 0) {
                            for (uint32_t ci = 0u; ci < 8u; ++ci) {
                                if ((inv.color_mask & (1u << ci)) != 0u &&
                                    inv.color[ci].tex_id == res_id &&
                                    inv.color[ci].level == level &&
                                    inv.color[ci].layer == layer) {
                                    return true;
                                }
                            }
                        } else if (aspect == 1 && inv.depth_invalidate &&
                                   inv.depth.tex_id == res_id &&
                                   inv.depth.level == level &&
                                   inv.depth.layer == layer) {
                            return true;
                        } else if (aspect == 2 && inv.stencil_invalidate &&
                                   inv.stencil.tex_id == res_id &&
                                   inv.stencil.level == level &&
                                   inv.stencil.layer == layer) {
                            return true;
                        }
                    }
                    continue;
                }
                case MGL_PKT_CLEAR: {
                    if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] == MGL_BLOCK_ID_INVALID)
                        return false;
                    const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                        lookup(block_store, MGL_BLK_FRAMEBUFFER,
                               qp.sv.blk[MGL_BLK_FRAMEBUFFER]));
                    if (!qfb) continue;
                    const MGLPayloadClear* qclr = nullptr;
                    if (payload_base &&
                        qp.payload_offset + sizeof(MGLPayloadClear) <= payload_size) {
                        qclr = reinterpret_cast<const MGLPayloadClear*>(
                            payload_base + qp.payload_offset);
                    }
                    if (!qclr) return false;
                    const bool may_inline_ds =
                        !saw_pass_closing_op &&
                        hooks.clear_inline_in_pass != nullptr &&
                        (qclr->clear_mask & 0x4000u) == 0u;
                    if (is_default_fbo) {
                        if (!qfb->is_default_fbo) continue;
                        if ((qclr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) return false;
                        if (aspect == 1 && (qclr->clear_mask & 0x0100u) != 0u)
                            return may_inline_ds ? false : true;
                        if (aspect == 2 && (qclr->clear_mask & 0x0400u) != 0u)
                            return may_inline_ds ? false : true;
                        if (aspect == 0 && (qclr->clear_mask & 0x4000u) != 0u &&
                            (qclr->color_buf_mask & 1u) != 0u) return true;
                        continue;
                    }
                    if (qfb->is_default_fbo) continue;
                    if ((qclr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) return false;
                    if (aspect == 1) {
                        if (qfb->depth.texture_id == res_id) {
                            if ((qclr->clear_mask & 0x0100u) != 0u &&
                                !qfb->depth.layered &&
                                qfb->depth.level == level &&
                                qfb->depth.layer == layer) {
                                return may_inline_ds ? false : true;
                            }
                            return false;
                        }
                        if (texturesAlias(qfb->depth.texture_id, res_id)) return false;
                    } else if (aspect == 2) {
                        if (qfb->stencil.texture_id == res_id) {
                            if ((qclr->clear_mask & 0x0400u) != 0u &&
                                !qfb->stencil.layered &&
                                qfb->stencil.level == level &&
                                qfb->stencil.layer == layer) {
                                return may_inline_ds ? false : true;
                            }
                            return false;
                        }
                        if (texturesAlias(qfb->stencil.texture_id, res_id)) return false;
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
                            if (texturesAlias(qfb->color[ci].texture_id, res_id)) return false;
                        }
                    }
                    continue;
                }
                case MGL_PKT_DRAW:
                case MGL_PKT_DRAW_INDEXED:
                case MGL_PKT_MULTI_DRAW:
                case MGL_PKT_MULTI_DRAW_INDEXED:
                case MGL_PKT_DRAW_INDIRECT:
                case MGL_PKT_MULTI_DRAW_INDIRECT: {
                    auto drawUsesDS = [&](bool& uses_d, bool& uses_s) {
                        uses_d = false;
                        uses_s = false;
                        if (qp.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                            const auto* prog = static_cast<const MGLBlockProgram*>(
                                lookup(block_store, MGL_BLK_PROGRAM,
                                       qp.sv.blk[MGL_BLK_PROGRAM]));
                            if (prog && (((prog->flags & ((1u << 2) | (1u << 3) | (1u << 11))) != 0u) ||
                                         ((prog->active_stage_mask & (1u << 3)) != 0u))) {
                                uses_d = true;
                                uses_s = true;
                                return;
                            }
                        }
                        const auto* ds =
                            (qp.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID)
                                ? static_cast<const MGLBlockDepthStencil*>(
                                      lookup(block_store, MGL_BLK_DEPTH_STENCIL,
                                             qp.sv.blk[MGL_BLK_DEPTH_STENCIL]))
                                : nullptr;
                        if (!ds) {
                            uses_d = true;
                            uses_s = true;
                        } else {
                            if (ds->depth_test_enable != 0u &&
                                (ds->depth_write_enable != 0u ||
                                 ds->depth_func != 0x0207u /* GL_ALWAYS */)) {
                                uses_d = true;
                            }
                            if (ds->stencil_test_enable != 0u) uses_s = true;
                        }
                    };
                    if (is_default_fbo) {
                        if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID) {
                            const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                                lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                       qp.sv.blk[MGL_BLK_FRAMEBUFFER]));
                            if (qfb && qfb->is_default_fbo) {
                                if (aspect == 0) return false;
                                bool ud = false, us = false;
                                drawUsesDS(ud, us);
                                if ((aspect == 1 && ud) || (aspect == 2 && us)) return false;
                            }
                        }
                        continue;
                    }
                    if (qp.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                        const auto* qprog = static_cast<const MGLBlockProgram*>(
                            lookup(block_store, MGL_BLK_PROGRAM,
                                   qp.sv.blk[MGL_BLK_PROGRAM]));
                        if (qprog && (qprog->flags & ((1u << 11) | (1u << 16))) != 0u) {
                            return false;
                        }
                    }
                    if (qp.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID) {
                        const auto* qr = static_cast<const MGLBlockResources*>(
                            lookup(block_store, MGL_BLK_RESOURCES,
                                   qp.sv.blk[MGL_BLK_RESOURCES]));
                        if (qr) {
                            const uint32_t n = qr->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                                ? qr->texture_slot_count
                                : MGL_ABI_MAX_STAGE_TEXTURES;
                            for (uint32_t ti = 0u; ti < n; ++ti) {
                                if (texturesAlias(qr->texture_slots[ti].texture_id, res_id))
                                    return false;
                            }
                        }
                    }
                    if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID) {
                        const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                            lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                   qp.sv.blk[MGL_BLK_FRAMEBUFFER]));
                        if (qfb && !qfb->is_default_fbo) {
                            if (aspect == 0) {
                                const uint32_t amask = activeColorAttachmentMask(qfb);
                                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                                    if ((amask & (1u << ci)) != 0u &&
                                        texturesAlias(qfb->color[ci].texture_id, res_id)) {
                                        return false;
                                    }
                                }
                            } else {
                                bool ud = false, us = false;
                                drawUsesDS(ud, us);
                                if (aspect == 1 && ud &&
                                    texturesAlias(qfb->depth.texture_id, res_id)) {
                                    return false;
                                }
                                if (aspect == 2 && us &&
                                    texturesAlias(qfb->stencil.texture_id, res_id)) {
                                    return false;
                                }
                            }
                        }
                    }
                    continue;
                }
                case MGL_PKT_DISPATCH:
                case MGL_PKT_DISPATCH_INDIRECT: {
                    if (is_default_fbo) {
                        saw_pass_closing_op = true;
                        continue;
                    }
                    if (qp.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                        const auto* qprog = static_cast<const MGLBlockProgram*>(
                            lookup(block_store, MGL_BLK_PROGRAM,
                                   qp.sv.blk[MGL_BLK_PROGRAM]));
                        if (qprog && (qprog->flags & ((1u << 11) | (1u << 16))) != 0u) {
                            return false;
                        }
                    }
                    if (qp.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID) {
                        const auto* qr = static_cast<const MGLBlockResources*>(
                            lookup(block_store, MGL_BLK_RESOURCES,
                                   qp.sv.blk[MGL_BLK_RESOURCES]));
                        if (qr) {
                            const uint32_t n = qr->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                                ? qr->texture_slot_count
                                : MGL_ABI_MAX_STAGE_TEXTURES;
                            for (uint32_t ti = 0u; ti < n; ++ti) {
                                if (texturesAlias(qr->texture_slots[ti].texture_id, res_id))
                                    return false;
                            }
                        }
                    }
                    saw_pass_closing_op = true;
                    continue;
                }
                case MGL_PKT_UPDATE_TEXTURE: {
                    if (is_default_fbo) {
                        saw_pass_closing_op = true;
                        continue;
                    }
                    if (!payload_base ||
                        qp.payload_offset + sizeof(MGLPayloadUpdateTex) > payload_size) {
                        return false;
                    }
                    MGLPayloadUpdateTex ut{};
                    std::memcpy(&ut, payload_base + qp.payload_offset, sizeof(ut));
                    if (texturesAlias(ut.dst_tex, res_id)) return false;
                    saw_pass_closing_op = true;
                    continue;
                }
                case MGL_PKT_COPY_IMAGE: {
                    if (is_default_fbo) {
                        saw_pass_closing_op = true;
                        continue;
                    }
                    if (!payload_base ||
                        qp.payload_offset + sizeof(MGLPayloadCopyImage) > payload_size) {
                        return false;
                    }
                    MGLPayloadCopyImage ci{};
                    std::memcpy(&ci, payload_base + qp.payload_offset, sizeof(ci));
                    if (texturesAlias(ci.src_tex, res_id) ||
                        texturesAlias(ci.dst_tex, res_id)) return false;
                    saw_pass_closing_op = true;
                    continue;
                }
                case MGL_PKT_GENERATE_MIPMAP:
                    if (is_default_fbo) {
                        saw_pass_closing_op = true;
                        continue;
                    }
                    if (texturesAlias(qp.u.resource.res_id, res_id)) return false;
                    saw_pass_closing_op = true;
                    continue;
                case MGL_PKT_BLIT_FRAMEBUFFER: {
                    if (!payload_base ||
                        qp.payload_offset + sizeof(MGLPayloadBlit) > payload_size) {
                        return false;
                    }
                    MGLPayloadBlit bl{};
                    std::memcpy(&bl, payload_base + qp.payload_offset, sizeof(bl));
                    if (is_default_fbo) {
                        const uint32_t aspect_bit = (aspect == 1) ? 0x0100u
                                                  : (aspect == 2) ? 0x0400u : 0x4000u;
                        if (((bl.flags & (MGL_BLIT_FLAG_SRC_DEFAULT | MGL_BLIT_FLAG_DST_DEFAULT)) != 0u) &&
                            (bl.mask & aspect_bit) != 0u) {
                            return false;
                        }
                        saw_pass_closing_op = true;
                        continue;
                    }
                    if (texturesAlias(bl.color_src.tex_id, res_id) ||
                        texturesAlias(bl.depth_src.tex_id, res_id) ||
                        texturesAlias(bl.depth_dst.tex_id, res_id) ||
                        texturesAlias(bl.stencil_src.tex_id, res_id) ||
                        texturesAlias(bl.stencil_dst.tex_id, res_id)) {
                        return false;
                    }
                    const uint32_t cn = bl.color_dst_count <= 8u ? bl.color_dst_count : 8u;
                    for (uint32_t ci = 0u; ci < cn; ++ci) {
                        if (texturesAlias(bl.color_dst[ci].tex_id, res_id)) return false;
                    }
                    saw_pass_closing_op = true;
                    continue;
                }
                default:
                    /* Present/unknown: stop conservatively. */
                    return false;
            }
        }
        return false;
    }

    void scanRenderPassLookahead(
        const MGLPacket* packets,
        uint32_t packet_count,
        uint32_t start_p,
        const uint8_t* payload_base,
        uint32_t payload_size,
        MGLBlockLookupFn lookup,
        const void* block_store,
        MGLBlockId fb_blk,
        const MGLBlockFramebuffer* fb_data,
        bool has_clear,
        const MGLPayloadClear* clear_data,
        bool force_keep_ds,
        bool& out_omit_depth,
        bool& out_omit_stencil,
        uint32_t& out_pass_end,
        const uint8_t* skip_mask = nullptr) const {
        out_omit_depth = false;
        out_omit_stencil = false;
        out_pass_end = start_p + 1u;
        if (!packets || !lookup || !fb_data) return;

        const bool def_has_depth = ((fb_data->is_default_fbo & 1u) != 0u) &&
                                   ((fb_data->is_default_fbo & 2u) == 0u);
        const bool def_has_stencil = ((fb_data->is_default_fbo & 1u) != 0u) &&
                                     ((fb_data->is_default_fbo & 4u) == 0u);
        const bool has_depth = def_has_depth ||
                               (!fb_data->is_default_fbo &&
                                fb_data->depth.texture_id != MGL_RESOURCE_ID_INVALID);
        const bool has_stencil = def_has_stencil ||
                                 (!fb_data->is_default_fbo &&
                                  fb_data->stencil.texture_id != MGL_RESOURCE_ID_INVALID);
        const bool depth_only_fbo =
            !fb_data->is_default_fbo && fb_data->color_attachment_mask == 0u;
        bool uses_depth = force_keep_ds || depth_only_fbo || !has_depth ||
                          (has_clear && clear_data && ((clear_data->clear_mask & 0x0100u) != 0u));
        bool uses_stencil = force_keep_ds || depth_only_fbo || !has_stencil ||
                            (has_clear && clear_data && ((clear_data->clear_mask & 0x0400u) != 0u));
        bool saw_depthless_fb = false;
        bool saw_stencilless_fb = false;

        MGLResourceId deferred_tex[16];
        uint32_t deferred_cnt = 0u;
        auto addDeferredTex = [&](MGLResourceId tid) {
            if (tid == MGL_RESOURCE_ID_INVALID) return;
            for (uint32_t i = 0u; i < deferred_cnt; ++i) {
                if (deferred_tex[i] == tid) return;
            }
            if (deferred_cnt < 16u) deferred_tex[deferred_cnt++] = tid;
        };

        uint32_t q = start_p;
        for (; q < packet_count; ++q) {
            if (skip_mask && skip_mask[q]) continue;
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
                case MGL_PKT_CLEAR: {
                    if (q == start_p) continue;
                    /* A deferrable clear on a disjoint FBO will stay deferred
                     * and will not split this pass unless a later draw in this
                     * pass reads one of its cleared textures. */
                    if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] == MGL_BLOCK_ID_INVALID ||
                        !payload_base ||
                        qp.payload_offset + sizeof(MGLPayloadClear) > payload_size ||
                        deferred_cnt >= 16u) {
                        goto done_scan;
                    }
                    const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                        lookup(block_store, MGL_BLK_FRAMEBUFFER,
                               qp.sv.blk[MGL_BLK_FRAMEBUFFER]));
                    const auto* qclr = reinterpret_cast<const MGLPayloadClear*>(
                        payload_base + qp.payload_offset);
                    if (!isClearDeferrable(qfb, qclr) ||
                        clearOverlapsFB(qfb, qclr, fb_data, !uses_depth, !uses_stencil)) {
                        goto done_scan;
                    }
                    if ((qclr->clear_mask & 0x4000u) != 0u) {
                        for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                            if ((qclr->color_buf_mask & (1u << ci)) != 0u &&
                                (qfb->color_attachment_mask & (1u << ci)) != 0u) {
                                addDeferredTex(qfb->color[ci].texture_id);
                            }
                        }
                    }
                    if ((qclr->clear_mask & 0x0100u) != 0u) addDeferredTex(qfb->depth.texture_id);
                    if ((qclr->clear_mask & 0x0400u) != 0u) addDeferredTex(qfb->stencil.texture_id);
                    continue;
                }
                case MGL_PKT_DRAW:
                case MGL_PKT_DRAW_INDEXED:
                case MGL_PKT_MULTI_DRAW:
                case MGL_PKT_MULTI_DRAW_INDEXED:
                case MGL_PKT_DRAW_INDIRECT:
                case MGL_PKT_MULTI_DRAW_INDIRECT: {
                    if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] != fb_blk) {
                        const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                            lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                   qp.sv.blk[MGL_BLK_FRAMEBUFFER]));
                        if (!qfb || !sameColorAndShapeAsActive(*fb_data, *qfb))
                            goto done_scan;
                        const bool q_has_d = activePassHasDepth(*qfb);
                        const bool q_has_s = activePassHasStencil(*qfb);
                        if (has_depth) {
                            const bool d_match =
                                q_has_d && (fb_data->is_default_fbo ||
                                            sameAttachmentSubres(fb_data->depth, qfb->depth));
                            if (!d_match) {
                                if (uses_depth) goto done_scan;
                                saw_depthless_fb = true;
                            }
                        }
                        if (has_stencil) {
                            const bool s_match =
                                q_has_s && (fb_data->is_default_fbo ||
                                            sameAttachmentSubres(fb_data->stencil, qfb->stencil));
                            if (!s_match) {
                                if (uses_stencil) goto done_scan;
                                saw_stencilless_fb = true;
                            }
                        }
                    }
                    if (deferred_cnt > 0u) {
                        if (qp.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                            const auto* prog = static_cast<const MGLBlockProgram*>(
                                lookup(block_store, MGL_BLK_PROGRAM,
                                       qp.sv.blk[MGL_BLK_PROGRAM]));
                            if (prog && (prog->flags & ((1u << 11) | (1u << 16))) != 0u) goto done_scan;
                        }
                        if (qp.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID) {
                            const auto* qr = static_cast<const MGLBlockResources*>(
                                lookup(block_store, MGL_BLK_RESOURCES,
                                       qp.sv.blk[MGL_BLK_RESOURCES]));
                            if (qr) {
                                const uint32_t n = qr->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                                    ? qr->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                                for (uint32_t ti = 0u; ti < n; ++ti) {
                                    for (uint32_t di = 0u; di < deferred_cnt; ++di) {
                                        if (texturesAlias(qr->texture_slots[ti].texture_id, deferred_tex[di])) {
                                            goto done_scan;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!uses_depth || !uses_stencil) {
                        bool q_needs_depth = false;
                        bool q_needs_stencil = false;
                        if (qp.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                            const auto* prog = static_cast<const MGLBlockProgram*>(
                                lookup(block_store, MGL_BLK_PROGRAM,
                                       qp.sv.blk[MGL_BLK_PROGRAM]));
                            if (prog && (((prog->flags & ((1u << 2) | (1u << 3) | (1u << 11))) != 0u) ||
                                         ((prog->active_stage_mask & (1u << 3)) != 0u))) {
                                q_needs_depth = true;
                                q_needs_stencil = true;
                            } else if (prog && ((prog->flags & (1u << 27)) != 0u)) {
                                q_needs_depth = true;
                            }
                        }
                        if (!q_needs_depth || !q_needs_stencil) {
                            const auto* ds =
                                (qp.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID)
                                    ? static_cast<const MGLBlockDepthStencil*>(
                                          lookup(block_store, MGL_BLK_DEPTH_STENCIL,
                                                 qp.sv.blk[MGL_BLK_DEPTH_STENCIL]))
                                    : nullptr;
                            if (!ds) {
                                q_needs_depth = true;
                                q_needs_stencil = true;
                            } else {
                                if (ds->depth_test_enable != 0u &&
                                    (ds->depth_write_enable != 0u ||
                                     ds->depth_func != 0x0207u /* GL_ALWAYS */)) {
                                    q_needs_depth = true;
                                }
                                if (ds->stencil_test_enable != 0u) q_needs_stencil = true;
                            }
                        }
                        if (q_needs_depth && !uses_depth) {
                            if (saw_depthless_fb || !has_depth) goto done_scan;
                            uses_depth = true;
                        }
                        if (q_needs_stencil && !uses_stencil) {
                            if (saw_stencilless_fb || !has_stencil) goto done_scan;
                            uses_stencil = true;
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
        if (active_pass_kind == MGL_PASS_RENDER && act.need_end_pass &&
            std::strcmp(next_pass_reason, "new") == 0) {
            setNextPassReason(splitReasonName(act.split_reason));
        }
        bool fb_compat = true;
        if (active_pass_kind == MGL_PASS_RENDER && !act.need_end_pass) {
            const char* compat_reason = "fb";
            fb_compat = isFBCompatibleWithActivePass(
                op, fb_data, lookup, block_store, has_clear, clear_data,
                force_keep_ds, &compat_reason);
            if (!fb_compat) {
                act.need_end_pass = true;
                setNextPassReason(compat_reason);
            }
        }

        const bool opening_new = act.need_end_pass || (active_pass_kind != MGL_PASS_RENDER);
        if (!opening_new || !fb_data) {
            ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, has_clear, clear_data,
                       true, fb_compat);
            return;
        }

        bool omit_depth = false;
        bool omit_stencil = false;
        uint32_t pass_end = pkt_index + 1u;
        const uint8_t* skip_ptr =
            (hoisted_skip.size() >= packet_count) ? hoisted_skip.data() : nullptr;
        scanRenderPassLookahead(packets, packet_count, pkt_index,
                                payload_base, payload_size, lookup, block_store,
                                op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data,
                                has_clear, clear_data, force_keep_ds,
                                omit_depth, omit_stencil, pass_end, skip_ptr);

        MGLBlockFramebuffer eff_fb = *fb_data;
        eff_fb.color[0].pad[0] &= ~7u;
        for (uint32_t ci = 1u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
            eff_fb.color[ci].pad[0] &= ~7u;
        }
        eff_fb.depth.pad[0] &= ~7u;
        eff_fb.stencil.pad[0] &= ~7u;

        MGLPayloadClear absorbed_clr{};
        const bool eff_has_clear = absorbPendingClearsForNewPass(
            &eff_fb, omit_depth, omit_stencil, has_clear, clear_data, absorbed_clr);
        const uint32_t eff_clr_mask = eff_has_clear ? absorbed_clr.clear_mask : 0u;

        if (eff_fb.is_default_fbo) {
            eff_fb.is_default_fbo |= (omit_depth ? 2u : 0u) | (omit_stencil ? 4u : 0u);
            if (consumeInvalidated(true, MGL_RESOURCE_ID_INVALID, 0u, 0u, 0u) &&
                !((eff_clr_mask & 0x4000u) != 0u && (absorbed_clr.color_buf_mask & 1u) != 0u)) {
                eff_fb.color[0].pad[0] |= 2u;
            }
            if (!omit_depth &&
                consumeInvalidated(true, MGL_RESOURCE_ID_INVALID, 0u, 0u, 1u) &&
                (eff_clr_mask & 0x0100u) == 0u) {
                eff_fb.depth.pad[0] |= 2u;
            }
            if (!omit_stencil &&
                consumeInvalidated(true, MGL_RESOURCE_ID_INVALID, 0u, 0u, 2u) &&
                (eff_clr_mask & 0x0400u) == 0u) {
                eff_fb.stencil.pad[0] |= 2u;
            }
            if (pass_end < packet_count) {
                if (isAttachmentClearedLaterBeforeUse(
                        packets, packet_count, pass_end, payload_base, payload_size,
                        lookup, block_store, MGL_RESOURCE_ID_INVALID, 0u, 0u, 0,
                        skip_ptr, /*is_default_fbo=*/true)) {
                    eff_fb.color[0].pad[0] |= 1u;
                }
                if (!omit_depth &&
                    isAttachmentClearedLaterBeforeUse(
                        packets, packet_count, pass_end, payload_base, payload_size,
                        lookup, block_store, MGL_RESOURCE_ID_INVALID, 0u, 0u, 1,
                        skip_ptr, /*is_default_fbo=*/true)) {
                    eff_fb.depth.pad[0] |= 1u;
                }
                if (!omit_stencil &&
                    isAttachmentClearedLaterBeforeUse(
                        packets, packet_count, pass_end, payload_base, payload_size,
                        lookup, block_store, MGL_RESOURCE_ID_INVALID, 0u, 0u, 2,
                        skip_ptr, /*is_default_fbo=*/true)) {
                    eff_fb.stencil.pad[0] |= 1u;
                }
            }
            if (hooks.resolve_render_pass_stores != nullptr && eff_fb.samples <= 1u) {
                if ((eff_fb.color[0].pad[0] & 1u) == 0u) eff_fb.color[0].pad[0] |= 4u;
                if (!omit_depth && (eff_fb.depth.pad[0] & 1u) == 0u) eff_fb.depth.pad[0] |= 4u;
                if (!omit_stencil && (eff_fb.stencil.pad[0] & 1u) == 0u) eff_fb.stencil.pad[0] |= 4u;
            }
        } else {
            if (omit_depth) eff_fb.depth.texture_id = MGL_RESOURCE_ID_INVALID;
            if (omit_stencil) eff_fb.stencil.texture_id = MGL_RESOURCE_ID_INVALID;
            for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                if ((eff_fb.color_attachment_mask & (1u << ci)) == 0u) continue;
                if (eff_fb.color[ci].texture_id == MGL_RESOURCE_ID_INVALID) continue;
                if (!eff_fb.color[ci].layered &&
                    consumeInvalidated(false, eff_fb.color[ci].texture_id,
                                       eff_fb.color[ci].level, eff_fb.color[ci].layer, 0u) &&
                    !((eff_clr_mask & 0x4000u) != 0u &&
                      (absorbed_clr.color_buf_mask & (1u << ci)) != 0u)) {
                    eff_fb.color[ci].pad[0] |= 2u;
                } else {
                    clearInvalidatedForTexture(eff_fb.color[ci].texture_id);
                }
            }
            if (eff_fb.depth.texture_id != MGL_RESOURCE_ID_INVALID) {
                if (!eff_fb.depth.layered &&
                    consumeInvalidated(false, eff_fb.depth.texture_id,
                                       eff_fb.depth.level, eff_fb.depth.layer, 1u) &&
                    (eff_clr_mask & 0x0100u) == 0u) {
                    eff_fb.depth.pad[0] |= 2u;
                } else {
                    clearInvalidatedForTexture(eff_fb.depth.texture_id);
                }
            }
            if (eff_fb.stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
                if (!eff_fb.stencil.layered &&
                    consumeInvalidated(false, eff_fb.stencil.texture_id,
                                       eff_fb.stencil.level, eff_fb.stencil.layer, 2u) &&
                    (eff_clr_mask & 0x0400u) == 0u) {
                    eff_fb.stencil.pad[0] |= 2u;
                } else {
                    clearInvalidatedForTexture(eff_fb.stencil.texture_id);
                }
            }
            if (eff_fb.samples <= 1u && pass_end < packet_count) {
                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                    if ((eff_fb.color_attachment_mask & (1u << ci)) == 0u) continue;
                    if (eff_fb.color[ci].texture_id == MGL_RESOURCE_ID_INVALID ||
                        eff_fb.color[ci].layered) continue;
                    if (isAttachmentClearedLaterBeforeUse(
                            packets, packet_count, pass_end, payload_base, payload_size,
                            lookup, block_store, eff_fb.color[ci].texture_id,
                            eff_fb.color[ci].level, eff_fb.color[ci].layer, 0, skip_ptr)) {
                        eff_fb.color[ci].pad[0] |= 1u;
                    }
                }
                if (eff_fb.depth.texture_id != MGL_RESOURCE_ID_INVALID &&
                    !eff_fb.depth.layered &&
                    isAttachmentClearedLaterBeforeUse(
                        packets, packet_count, pass_end, payload_base, payload_size,
                        lookup, block_store, eff_fb.depth.texture_id,
                        eff_fb.depth.level, eff_fb.depth.layer, 1, skip_ptr)) {
                    eff_fb.depth.pad[0] |= 1u;
                }
                if (eff_fb.stencil.texture_id != MGL_RESOURCE_ID_INVALID &&
                    !eff_fb.stencil.layered &&
                    isAttachmentClearedLaterBeforeUse(
                        packets, packet_count, pass_end, payload_base, payload_size,
                        lookup, block_store, eff_fb.stencil.texture_id,
                        eff_fb.stencil.level, eff_fb.stencil.layer, 2, skip_ptr)) {
                    eff_fb.stencil.pad[0] |= 1u;
                }
            }
            if (hooks.resolve_render_pass_stores != nullptr && eff_fb.samples <= 1u) {
                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                    if ((eff_fb.color_attachment_mask & (1u << ci)) == 0u) continue;
                    if (eff_fb.color[ci].texture_id == MGL_RESOURCE_ID_INVALID ||
                        eff_fb.color[ci].layered) continue;
                    if ((eff_fb.color[ci].pad[0] & 1u) == 0u) eff_fb.color[ci].pad[0] |= 4u;
                }
                if (eff_fb.depth.texture_id != MGL_RESOURCE_ID_INVALID &&
                    !eff_fb.depth.layered &&
                    (eff_fb.depth.pad[0] & 1u) == 0u) {
                    eff_fb.depth.pad[0] |= 4u;
                }
                if (eff_fb.stencil.texture_id != MGL_RESOURCE_ID_INVALID &&
                    !eff_fb.stencil.layered &&
                    (eff_fb.stencil.pad[0] & 1u) == 0u) {
                    eff_fb.stencil.pad[0] |= 4u;
                }
            }
        }

        ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], &eff_fb,
                   eff_has_clear, eff_has_clear ? &absorbed_clr : nullptr);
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
                    bool allow_emul_ms_broadcast = true,
                    bool fb_compatible = false) {
        const bool render_storage_barrier =
            (act.need_memory_barrier_buffers || act.need_memory_barrier_textures) &&
            act.target_pass_kind == MGL_PASS_RENDER;
        if (act.need_end_pass ||
            (render_storage_barrier && active_pass_kind == MGL_PASS_RENDER) ||
            (act.target_pass_kind == MGL_PASS_RENDER &&
             active_pass_kind == MGL_PASS_RENDER &&
             active_fb_blk != fbo_blk && !fb_compatible)) {
            if (render_storage_barrier) setNextPassReason("bar");
            closeActivePass();
        }
        if (active_pass_kind != act.target_pass_kind) {
            closeActivePass();
            last_cb_signal_val = 0u;
            active_pass_kind = act.target_pass_kind;
            stats.passes_opened++;
            if (act.target_pass_kind == MGL_PASS_RENDER) {
                active_fb_blk = fbo_blk;
                if (fb_data) {
                    active_fb_snapshot = *fb_data;
                    active_fb_snapshot_valid = true;
                } else {
                    active_fb_snapshot_valid = false;
                }
                if (hooks.note_pass_split_reason) {
                    hooks.note_pass_split_reason(hooks.user, next_pass_reason);
                }
                next_pass_reason = "new";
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
                mglRenderNoteEmulatedMSFramebuffer(
                    current_cb, resources, fb_data, cmask, nd, ns);
            } else {
                mglRenderNoteEmulatedMSFramebuffer(
                    current_cb, resources, fb_data, 0xFFu, 1, 1);
            }
        }
        if (act.need_memory_barrier_buffers || act.need_memory_barrier_textures) {
            stats.barriers_emitted++;
            /* On Apple TBDR GPUs, renderCommandEncoder->memoryBarrier neither
             * flushes fragment imageStore/SSBO/atomic writes across tiles nor
             * is supported by Metal GPU capture replay. Render storage barriers
             * are already lowered to a render-pass split above. */
            if (active_pass_kind != MGL_PASS_RENDER &&
                hooks.emit_barrier && active_encoder) {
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
            const bool active_has_d =
                (active_pass_kind == MGL_PASS_RENDER && active_fb_snapshot_valid)
                    ? activePassHasDepth(active_fb_snapshot)
                    : !active_omit_depth;
            const bool active_has_s =
                (active_pass_kind == MGL_PASS_RENDER && active_fb_snapshot_valid)
                    ? activePassHasStencil(active_fb_snapshot)
                    : !active_omit_stencil;
            const bool fb_has_d = fb && (fb->is_default_fbo
                ? ((fb->is_default_fbo & 2u) == 0u)
                : (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID));
            const bool fb_has_s = fb && (fb->is_default_fbo
                ? ((fb->is_default_fbo & 4u) == 0u)
                : (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID));
            const bool eff_omit_d = active_omit_depth || (!active_has_d && fb_has_d);
            const bool eff_omit_s = active_omit_stencil || (!active_has_s && fb_has_s);
            const bool eff_add_d = (active_pass_kind == MGL_PASS_RENDER && active_fb_snapshot_valid) &&
                                   active_has_d && !fb_has_d;
            const bool eff_add_s = (active_pass_kind == MGL_PASS_RENDER && active_fb_snapshot_valid) &&
                                   active_has_s && !fb_has_s;
            const uint8_t ds_adj_mask =
                static_cast<uint8_t>((eff_omit_d ? 1u : 0u) |
                                     (eff_omit_s ? 2u : 0u) |
                                     (eff_add_d ? 4u : 0u) |
                                     (eff_add_s ? 8u : 0u));
            MGLPsoKey eff_key = op.pso_key;
            if (ds_adj_mask) {
                eff_key.ds_omit_mask = ds_adj_mask;
                if (eff_add_d && !active_fb_snapshot.is_default_fbo) {
                    eff_key.framebuffer_hash ^=
                        (static_cast<uint64_t>(active_fb_snapshot.depth.gl_format) * 0xbf58476d1ce4e5b9ull) ^
                        (static_cast<uint64_t>(active_fb_snapshot.depth.pad[1]) * 0x94d049bb133111ebull);
                }
                if (eff_add_s && !active_fb_snapshot.is_default_fbo) {
                    eff_key.framebuffer_hash ^=
                        (static_cast<uint64_t>(active_fb_snapshot.stencil.gl_format) * 0xd6e8feb86659fd93ull) ^
                        (static_cast<uint64_t>(active_fb_snapshot.stencil.pad[1]) * 0xa24baed4963ee407ull);
                }
                eff_key.hash = op.pso_key.hash ^
                    (static_cast<uint64_t>(ds_adj_mask) * 0x9e3779b97f4a7c15ull) ^
                    (eff_key.framebuffer_hash - op.pso_key.framebuffer_hash);
            }
            const bool pso_unchanged =
                last_bound_pso_valid &&
                last_bound_pso_mesh_gs == is_mesh_gs &&
                std::memcmp(&eff_key, &last_bound_pso_key, sizeof(MGLPsoKey)) == 0;
            if (pso_unchanged) {
                shadow.stats.pso_skipped++;
            } else {
                const void* pso = nullptr;
                if (hooks.resolve_pso_blocks) {
                    if (ds_adj_mask) {
                        MGLBlockFramebuffer eff_fb{};
                        const MGLBlockFramebuffer* pso_fb = fb;
                        if (fb) {
                            eff_fb = *fb;
                            if (eff_fb.is_default_fbo) {
                                eff_fb.is_default_fbo |=
                                    (eff_omit_d ? 2u : 0u) |
                                    (eff_omit_s ? 4u : 0u);
                                if (eff_add_d) eff_fb.is_default_fbo &= ~2u;
                                if (eff_add_s) eff_fb.is_default_fbo &= ~4u;
                            } else {
                                if (eff_omit_d) {
                                    eff_fb.depth.texture_id = MGL_RESOURCE_ID_INVALID;
                                } else if (eff_add_d && !active_fb_snapshot.is_default_fbo) {
                                    eff_fb.depth = active_fb_snapshot.depth;
                                }
                                if (eff_omit_s) {
                                    eff_fb.stencil.texture_id = MGL_RESOURCE_ID_INVALID;
                                } else if (eff_add_s && !active_fb_snapshot.is_default_fbo) {
                                    eff_fb.stencil = active_fb_snapshot.stencil;
                                }
                            }
                            pso_fb = &eff_fb;
                        }
                        pso = hooks.resolve_pso_blocks(
                            hooks.user, &eff_key, prog, vtx, pso_fb, bl, is_mesh_gs);
                    } else {
                        pso = hooks.resolve_pso_blocks(
                            hooks.user, &eff_key, prog, vtx, fb, bl, is_mesh_gs);
                    }
                    if (!pso) return false;
                    mglEncoderShadowSetPSO(&shadow, pso);
                } else if (hooks.resolve_pso) {
                    pso = hooks.resolve_pso(hooks.user, &eff_key, is_mesh_gs);
                    if (!pso) return false;
                    mglEncoderShadowSetPSO(&shadow, pso);
                } else if (active_encoder != nullptr) {
                    return false;
                }
                last_bound_pso_key = eff_key;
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
            if (!last_bound_ds_valid || last_bound_ds_hash != eff_ds_key.hash) {
                if (hooks.resolve_ds_block) {
                    const void* ds = hooks.resolve_ds_block(hooks.user, &eff_ds_key, ds_blk);
                    if (ds) mglEncoderShadowSetDepthStencil(&shadow, ds);
                } else if (hooks.resolve_ds) {
                    const void* ds = hooks.resolve_ds(hooks.user, &eff_ds_key);
                    if (ds) mglEncoderShadowSetDepthStencil(&shadow, ds);
                }
                last_bound_ds_hash = eff_ds_key.hash;
                last_bound_ds_valid = true;
            }
            if ((ds_changed || !sv_valid) && ds_blk) {
                mglEncoderShadowSetStencilRef(&shadow, ds_blk->front.ref_value, ds_blk->back.ref_value);
            }
        }

        bool upper_left = last_bound_upper_left;
        const bool gl_order = (fb_for_scissor != nullptr && !fb_for_scissor->is_default_fbo);
        if (raster_changed || fb_changed) {
            upper_left = false;
            const auto* r = opBlock<MGLBlockRaster>(op, MGL_BLK_RASTER, lookup, block_store);
            if (r) {
                upper_left = (r->flags & (1u << 7)) != 0u;
                /* Match mglRasterOrientationPlanBuild: invert winding only
                 * when clip origin and framebuffer row order disagree (i.e.
                 * when negative viewport height flips handedness). */
                const bool invert_winding = (upper_left != gl_order);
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
                const bool viewport_from_top = !gl_order;
                const bool scissor_from_top = !gl_order && !upper_left;
                const bool negative_viewport_height = (upper_left != gl_order);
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
                if (vp->scissor_enable_mask != 0u) {
                    auto make_sc = [&](uint32_t idx, uint32_t* out) {
                        if ((vp->scissor_enable_mask & (1u << idx)) == 0u) {
                            out[0] = 0u; out[1] = 0u;
                            out[2] = fb_for_scissor ? fb_for_scissor->width : 0u;
                            out[3] = fb_for_scissor ? fb_for_scissor->height : 0u;
                            return;
                        }
                        uint32_t sx = vp->scissors[idx].x;
                        uint32_t sy = vp->scissors[idx].y;
                        uint32_t sw = vp->scissors[idx].width;
                        uint32_t sh = vp->scissors[idx].height;
                        if (fb_for_scissor && fb_for_scissor->width > 0u && fb_for_scissor->height > 0u) {
                            if (sx >= fb_for_scissor->width) { sx = 0u; sw = 0u; }
                            else if (sw > fb_for_scissor->width - sx) { sw = fb_for_scissor->width - sx; }
                            if (sy >= fb_for_scissor->height) { sy = 0u; sh = 0u; }
                            else if (sh > fb_for_scissor->height - sy) { sh = fb_for_scissor->height - sy; }
                        }
                        if (scissor_from_top && pass_h > 0u) {
                            sy = (pass_h > sy + sh) ? (pass_h - (sy + sh)) : 0u;
                        }
                        out[0] = sx; out[1] = sy; out[2] = sw; out[3] = sh;
                    };
                    if (vpc > 1u) {
                        uint32_t packed_sc[MGL_ABI_MAX_VIEWPORTS * 4u];
                        for (uint32_t i = 0; i < vpc; ++i)
                            make_sc(i, packed_sc + i * 4u);
                        mglEncoderShadowSetScissors(&shadow, packed_sc, vpc);
                    } else if (vp->scissor_enable_mask & 1u) {
                        uint32_t sc0[4];
                        make_sc(0u, sc0);
                        mglEncoderShadowSetScissor(&shadow, sc0[0], sc0[1], sc0[2], sc0[3]);
                    } else if (shadow.scissor_valid &&
                               fb_for_scissor && fb_for_scissor->width > 0u && fb_for_scissor->height > 0u) {
                        mglEncoderShadowSetScissor(&shadow, 0u, 0u,
                                                   fb_for_scissor->width, fb_for_scissor->height);
                    }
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
                    uint32_t bmask = vtx->used_binding_mask;
                    if (bmask == 0u && vtx->enabled_attrib_mask != 0u) {
                        bmask = (1u << MGL_ABI_MAX_VERTEX_BINDINGS) - 1u;
                    }
                    while (bmask != 0u) {
                        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bmask));
                        bmask &= bmask - 1u;
                        if (i >= MGL_ABI_MAX_VERTEX_BINDINGS) break;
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
                        uint64_t fs_smp_ids[32] = {};
                        uint32_t fs_smp_count = 0u;
                        uint64_t fs_first_smp_id = 0u;
                        for (uint32_t i = 0; i < tcount; ++i) {
                            const MGLTextureBindingSlot& ts = rb->texture_slots[i];
                            if (ts.stage != MGL_ABI_STAGE_VS && ts.stage != MGL_ABI_STAGE_FS) continue;
                            const MGLShadowStage stg = (ts.stage == MGL_ABI_STAGE_VS)
                                ? MGL_SHADOW_STAGE_VERTEX : MGL_SHADOW_STAGE_FRAGMENT;
                            if (ts.flags & MGL_ABI_TEX_FLAG_WRAP_TABLE) {
                                stage_wrap_mask |= (ts.stage == MGL_ABI_STAGE_VS) ? 1u : 2u;
                            }
                            if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
                                void* mtl_tex = mglResourceTableGetObject(resources, ts.texture_id);
                                if (mtl_tex) {
                                    mtl_tex = resolveFeedbackSnapshot(mtl_tex);
                                    mglEncoderShadowSetTexture(&shadow, stg, ts.metal_slot, mtl_tex);
                                }
                            }
                            if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
                                void* mtl_smp = mglResourceTableGetObject(resources, ts.sampler_id);
                                if (mtl_smp) {
                                    if (ts.sampler_slot < MGL_SHADOW_MAX_SAMPLERS) {
                                        mglEncoderShadowSetSampler(&shadow, stg, ts.sampler_slot, mtl_smp);
                                    }
                                    if (ts.stage == MGL_ABI_STAGE_FS && ts.sampler_slot < 32u) {
                                        const uint64_t sid = mglRenderSamplerGpuResourceId(mtl_smp);
                                        fs_smp_ids[ts.sampler_slot] = sid;
                                        if (fs_first_smp_id == 0u) fs_first_smp_id = sid;
                                        if ((uint32_t)ts.sampler_slot + 1u > fs_smp_count)
                                            fs_smp_count = (uint32_t)ts.sampler_slot + 1u;
                                    }
                                }
                            }
                        }
                        if (fs_smp_count > MGL_SHADOW_MAX_SAMPLERS) {
                            for (uint32_t k = 0u; k < fs_smp_count; ++k) {
                                if (fs_smp_ids[k] == 0u) fs_smp_ids[k] = fs_first_smp_id;
                            }
                            mglEncoderShadowSetBytes(&shadow, MGL_SHADOW_STAGE_FRAGMENT,
                                                     MGL_ABI_SAMPLER_TABLE_BUFFER_INDEX,
                                                     fs_smp_ids,
                                                     fs_smp_count * sizeof(uint64_t));
                        }
                        const uint32_t bcount = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
                            ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
                        uint32_t bound_res = 0u;
                        for (uint32_t i = 0; i < bcount; ++i) {
                            const MGLBufferBindingSlot& bs = rb->buffer_slots[i];
                            if (bs.stage != MGL_ABI_STAGE_VS && bs.stage != MGL_ABI_STAGE_FS) continue;
                            const MGLShadowStage stg = (bs.stage == MGL_ABI_STAGE_FS)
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
                        last_res_stage_wrap_mask = stage_wrap_mask;
                    } else {
                        stage_wrap_mask = last_res_stage_wrap_mask;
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
                        constexpr uint32_t kUniformArenaSlot = MGL_SHADOW_MAX_BUFFERS - 1u;
                        if (uni->vs_size > 0u) {
                            mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                                      kUniformArenaSlot, mtl_uni,
                                                      uni->vs_offset);
                            bound_uni++;
                        }
                        if (uni->fs_size > 0u) {
                            mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_FRAGMENT,
                                                      kUniformArenaSlot, mtl_uni,
                                                      uni->fs_offset);
                            bound_uni++;
                        }
                    }
                }
                last_bound_uni_buffers = bound_uni;
            }
        }

        if (fb_for_scissor && resources &&
            (!last_frag_params_valid || fb_changed || misc_changed ||
             prog_changed || raster_changed || forced_sample_id >= 0)) {
            bool origin_lower = false;
            const auto* misc = opBlock<MGLBlockMisc>(op, MGL_BLK_MISC, lookup, block_store);
            if (misc) origin_lower = (misc->flags & (1u << 3)) != 0u;
            /* Flip Metal's point coord when the sprite origin and the
             * framebuffer's GL order disagree. */
            const int point_lower_left = (origin_lower != gl_order) ? 1 : 0;
            const int fragcoord_from_top = (!upper_left && !gl_order) ? 1 : 0;
            uint32_t num_samples = 1u;
            uint32_t sample_buffers = 0u;
            fbSampleParams(fb_for_scissor, num_samples, sample_buffers);
            const uint32_t all_mask =
                (num_samples >= 32u) ? 0xFFFFFFFFu : ((1u << num_samples) - 1u);
            const bool sm_en = misc && ((misc->flags & (1u << 5)) != 0u);
            const uint32_t eff_sm =
                sm_en ? (misc->sample_mask & all_mask) : all_mask;
            const int ss_active =
                (num_samples > 1u) && misc && ((misc->flags & (1u << 2)) != 0u) &&
                (misc->min_sample_shading > 0.0f) ? 1 : 0;
            float frag_params[6];
            mglRenderFillFragCoordSlot(
                1, 1, fb_for_scissor->height, fragcoord_from_top,
                num_samples, sample_buffers,
                forced_sample_id >= 0 ? 1 : 0,
                forced_sample_id >= 0 ? static_cast<uint32_t>(forced_sample_id) : 0u,
                point_lower_left, ss_active, eff_sm, frag_params);
            if (!last_frag_params_valid ||
                std::memcmp(last_frag_params, frag_params, sizeof(frag_params)) != 0) {
                mglEncoderShadowSetBytes(&shadow, MGL_SHADOW_STAGE_FRAGMENT,
                                         MGL_ABI_FRAG_COORD_PARAMS_BUFFER_INDEX,
                                         frag_params, sizeof(frag_params));
                std::memcpy(last_frag_params, frag_params, sizeof(frag_params));
                last_frag_params_valid = true;
            }
        }
        if (shadow.encoder && prog && (prog->flags & (1u << 24)) != 0u) {
            const auto* misc_ps = opBlock<MGLBlockMisc>(op, MGL_BLK_MISC, lookup, block_store);
            const float psp[2] = {
                (misc_ps && misc_ps->point_size > 0.0f) ? misc_ps->point_size : 1.0f,
                (misc_ps && (misc_ps->flags & (1u << 1))) ? 1.0f : 0.0f,
            };
            mglEncoderShadowSetBytes(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                     15u /* kMGLPointSizeBufferIndex */,
                                     psp, sizeof(psp));
        }
        if (shadow.encoder && prog && (prog->flags & (1u << 19)) != 0u &&
            forced_sample_id < 0) {
            mglRenderPostDepthBind(shadow.encoder, nullptr, nullptr,
                                     ds_blk, fb_for_scissor, 0);
        }

        if (shadow.encoder && prog && (prog->flags & (1u << 16)) != 0u) {
            const uint64_t b_epoch = mglRenderBindlessEpoch();
            if (b_epoch != 0ull && b_epoch != last_bound_bindless_epoch) {
                void* bh_buf = mglRenderBindBindlessHeap(hooks.user, shadow.encoder);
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
            (mglRenderFramebufferIsEmulatedMS(resources, fb_data) != 0);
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
        const bool emul_a2c = prog && ((prog->flags & (1u << 26)) != 0u);

        if (is_emul_ms && (prog_per_sample || sample_shading || masked || emul_a2c)) {
            materializePendingClearsForFB(fb_data);
            closeActivePass();
            if (masked && (sm_val & all_mask) == 0u) {
                return;
            }
            void* depth_snap = nullptr;
            void* stencil_snap = nullptr;
            if (need_post_depth) {
                mglRenderPostDepthSnapshotBegin(
                    current_cb, resources, fb_data, &depth_snap, &stencil_snap);
            }
            for (uint32_t s = 0u; s < num_samples; ++s) {
                if (masked && ((sm_val & (1u << s)) == 0u)) continue;
                MGLBlockFramebuffer fb_s = *fb_data;
                mglRenderFramebufferShiftSampleSlice(resources, &fb_s, s);
                MGLHazardAction loop_act = act;
                loop_act.need_end_pass = true;
                loop_act.target_pass_kind = MGL_PASS_RENDER;
                prepareFeedbackSnapshotsForDraw(loop_act, op, lookup, block_store, &fb_s);
                ensurePass(loop_act, op.sv.blk[MGL_BLK_FRAMEBUFFER], &fb_s,
                           false, nullptr, false);
                if (!active_feedback_snaps.empty() && hazard) {
                    mglHazardTrackerNoteFeedbackPass(hazard);
                }
                if (!bindRenderState(op, lookup, block_store, is_mesh_gs, &fb_s,
                                     skip_pso, static_cast<int>(s))) {
                    stats.draw_skipped_missing_pso++;
                    closeActivePass();
                    continue;
                }
                if (need_post_depth && shadow.encoder) {
                    mglRenderPostDepthBind(shadow.encoder, depth_snap,
                                             stencil_snap, ds_blk, &fb_s, 1);
                }
                invalidateCleanForFB(&fb_s, false, false);
                if (prog && (prog->flags & ((1u << 11) | (1u << 16))) != 0u) {
                    clean_cleared.clear();
                }
                emit_fn();
                closeActivePass();
            }
            mglRenderPostDepthSnapshotEnd(depth_snap, stencil_snap);
            return;
        }

        MGLHazardAction eff_act = act;
        prepareFeedbackSnapshotsForDraw(eff_act, op, lookup, block_store, fb_data);
        ensureRenderPass(eff_act, op, packets, packet_count, pkt_index,
                         payload_base, payload_size, lookup, block_store,
                         fb_data, false, nullptr, is_mesh_gs || skip_pso);
        if (!active_feedback_snaps.empty() && hazard) {
            mglHazardTrackerNoteFeedbackPass(hazard);
        }
        if (!bindRenderState(op, lookup, block_store, is_mesh_gs, fb_data,
                             skip_pso, -1)) {
            stats.draw_skipped_missing_pso++;
            return;
        }
        invalidateCleanForFB(fb_data, active_omit_depth, active_omit_stencil);
        if (prog && (prog->flags & ((1u << 11) | (1u << 16))) != 0u) {
            clean_cleared.clear();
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
    exec->releaseFeedbackSnapshots();
    exec->invalidated_attachments.clear();
    delete exec;
}

void mglExecutorBeginCommandBuffer(MGLExecutor* exec, void* mtl_command_buffer) {
    if (!exec) return;
    exec->closeActivePass();
    exec->releaseFeedbackSnapshots();
    exec->invalidated_attachments.clear();
    exec->current_cb = mtl_command_buffer;
    exec->next_pass_reason = "new";
    exec->last_cb_signal_val = 0u;
    exec->beginBufferTrackingForCB();
    if (exec->hazard) {
        mglHazardTrackerBeginCommandBuffer(exec->hazard);
    }
}

void mglExecutorEndCommandBuffer(MGLExecutor* exec) {
    if (!exec) return;
    exec->closeActivePass();
    exec->releaseFeedbackSnapshots();
    exec->invalidated_attachments.clear();
    exec->endBufferTrackingForCB();
    exec->current_cb = nullptr;
    exec->last_cb_signal_val = 0u;
}

bool mglExecutorHasPendingClears(const MGLExecutor* exec) {
    return exec && (!exec->pending_clears.empty() || exec->pending_default_clear_valid);
}

void mglExecutorFlushPendingClears(MGLExecutor* exec) {
    if (!exec) return;
    exec->materializeAllPendingClears();
}

/* Pre-Pass Blit Hoisting & Coalescing:
 * When a contiguous same-FBO render span is interleaved with mid-pass
 * MGL_PKT_COPY_BUFFER / MGL_PKT_UPDATE_BUFFER / MGL_PKT_UPDATE_TEXTURE packets
 * (e.g. dynamic UBO/VBO ring updates, lightmap/glyph atlas uploads), hoisting
 * hazard-free blits to execute in ONE coalesced BlitCommandEncoder before the
 * RenderCommandEncoder opens eliminates TBDR Tile Store + Load pass splits. */
static void hoistBlitsForRenderPass(MGLExecutor* exec,
                                    const MGLPacket* packets,
                                    uint32_t packet_count,
                                    uint32_t start_p,
                                    const uint8_t* payload_base,
                                    uint32_t payload_size,
                                    MGLBlockLookupFn lookup,
                                    const void* block_store) {
    if (!exec || !packets || !lookup || start_p + 1u >= packet_count) return;
    const MGLBlockId fb_blk = packets[start_p].sv.blk[MGL_BLK_FRAMEBUFFER];
    if (fb_blk == MGL_BLOCK_ID_INVALID) return;
    const auto* fb = static_cast<const MGLBlockFramebuffer*>(
        lookup(block_store, MGL_BLK_FRAMEBUFFER, fb_blk));
    if (!fb || (*fb).samples > 1u) return;

    /* Quick reject: only scan if there is at least one hoistable blit ahead
     * before the span obviously ends. */
    bool has_candidate = false;
    for (uint32_t q = start_p + 1u; q < packet_count; ++q) {
        if (exec->hoisted_skip[q]) continue;
        const MGLPacketKind k = static_cast<MGLPacketKind>(packets[q].kind);
        if (k == MGL_PKT_COPY_BUFFER || k == MGL_PKT_UPDATE_BUFFER ||
            k == MGL_PKT_UPDATE_TEXTURE) {
            has_candidate = true;
            break;
        }
        if (k == MGL_PKT_DRAW || k == MGL_PKT_DRAW_INDEXED ||
            k == MGL_PKT_MULTI_DRAW || k == MGL_PKT_MULTI_DRAW_INDEXED ||
            k == MGL_PKT_DRAW_INDIRECT || k == MGL_PKT_MULTI_DRAW_INDIRECT) {
            if (packets[q].sv.blk[MGL_BLK_FRAMEBUFFER] != fb_blk) break;
            continue;
        }
        if (k == MGL_PKT_CLEAR) {
            if (packets[q].sv.blk[MGL_BLK_FRAMEBUFFER] != fb_blk) break;
            continue;
        }
        if (k == MGL_PKT_NOP || k == MGL_PKT_MEMORY_BARRIER ||
            k == MGL_PKT_XFB_BEGIN || k == MGL_PKT_XFB_PAUSE ||
            k == MGL_PKT_XFB_RESUME || k == MGL_PKT_XFB_END ||
            k == MGL_PKT_RESOURCE_CREATE || k == MGL_PKT_RESOURCE_DESTROY ||
            (k == MGL_PKT_SIGNAL && (packets[q].u.signal.timeline_value & (1ull << 63)) != 0u)) {
            continue;
        }
        break;
    }
    if (!has_candidate) return;

    struct ByteRange {
        MGLResourceId id;
        uint64_t begin;
        uint64_t end;
    };
    std::vector<MGLResourceId> whole_touched;
    std::vector<MGLResourceId> written_res;
    std::vector<ByteRange> read_ranges;
    std::vector<uint32_t> hoist_indices;
    whole_touched.reserve(32u);
    written_res.reserve(16u);
    read_ranges.reserve(32u);
    hoist_indices.reserve(16u);

    auto containsId = [](const std::vector<MGLResourceId>& v, MGLResourceId id) -> bool {
        for (MGLResourceId x : v) {
            if (x == id) return true;
        }
        return false;
    };
    auto containsTextureAlias = [exec](const std::vector<MGLResourceId>& v, MGLResourceId id) -> bool {
        for (MGLResourceId x : v) {
            if (exec->texturesAlias(x, id)) return true;
        }
        return false;
    };
    auto addUnique = [&](std::vector<MGLResourceId>& v, MGLResourceId id) {
        if (id != MGL_RESOURCE_ID_INVALID && !containsId(v, id)) {
            v.push_back(id);
        }
    };
    auto overlapsReadRange = [&](MGLResourceId id, uint64_t off, uint64_t sz) -> bool {
        const uint64_t end = off + sz;
        for (const ByteRange& r : read_ranges) {
            if (r.id == id && off < r.end && r.begin < end) return true;
        }
        return false;
    };

    if (!fb->is_default_fbo) {
        for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
            if ((fb->color_attachment_mask & (1u << ci)) != 0u &&
                fb->color[ci].texture_id != MGL_RESOURCE_ID_INVALID) {
                addUnique(whole_touched, fb->color[ci].texture_id);
                addUnique(written_res, fb->color[ci].texture_id);
            }
        }
        if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            addUnique(whole_touched, fb->depth.texture_id);
            addUnique(written_res, fb->depth.texture_id);
        }
        if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            addUnique(whole_touched, fb->stencil.texture_id);
            addUnique(written_res, fb->stencil.texture_id);
        }
    }

    bool any_draw_seen = false;
    bool any_storage_write = false;
    bool any_bindless_draw = false;

    for (uint32_t q = start_p; q < packet_count; ++q) {
        if (exec->hoisted_skip[q]) continue;
        const MGLPacket& qp = packets[q];
        switch (qp.kind) {
            case MGL_PKT_NOP:
            case MGL_PKT_XFB_BEGIN:
            case MGL_PKT_XFB_PAUSE:
            case MGL_PKT_XFB_RESUME:
            case MGL_PKT_XFB_END:
            case MGL_PKT_RESOURCE_CREATE:
            case MGL_PKT_RESOURCE_DESTROY:
                continue;
            case MGL_PKT_SIGNAL:
                if ((qp.u.signal.timeline_value & (1ull << 63)) != 0u) continue;
                goto done_hoist_scan;
            case MGL_PKT_MEMORY_BARRIER:
                if (any_storage_write || (qp.u.resource.arg0 & 4u) != 0u) {
                    goto done_hoist_scan;
                }
                continue;
            case MGL_PKT_CLEAR: {
                if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] != fb_blk) goto done_hoist_scan;
                if (any_draw_seen) goto done_hoist_scan;
                if (payload_base && qp.payload_offset + sizeof(MGLPayloadClear) <= payload_size) {
                    const auto* qclr = reinterpret_cast<const MGLPayloadClear*>(
                        payload_base + qp.payload_offset);
                    if ((qclr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) goto done_hoist_scan;
                }
                continue;
            }
            case MGL_PKT_DRAW:
            case MGL_PKT_DRAW_INDEXED:
            case MGL_PKT_MULTI_DRAW:
            case MGL_PKT_MULTI_DRAW_INDEXED:
            case MGL_PKT_DRAW_INDIRECT:
            case MGL_PKT_MULTI_DRAW_INDIRECT: {
                if (qp.sv.blk[MGL_BLK_FRAMEBUFFER] != fb_blk) goto done_hoist_scan;
                if (qp.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID) {
                    const auto* prog = static_cast<const MGLBlockProgram*>(
                        lookup(block_store, MGL_BLK_PROGRAM, qp.sv.blk[MGL_BLK_PROGRAM]));
                    if (prog) {
                        /* GS / Tessellation open separate expansion encoders. */
                        if ((prog->active_stage_mask & ((1u << 1) | (1u << 2) | (1u << 3))) != 0u) {
                            goto done_hoist_scan;
                        }
                        if ((prog->flags & (1u << 16)) != 0u) {
                            any_bindless_draw = true;
                        }
                    }
                }
                if (qp.sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID) {
                    const auto* vtx = static_cast<const MGLBlockVertexInput*>(
                        lookup(block_store, MGL_BLK_VERTEX_INPUT, qp.sv.blk[MGL_BLK_VERTEX_INPUT]));
                    if (vtx) {
                        bool have_vtx_range = false;
                        uint64_t draw_first_vert = 0u;
                        uint64_t draw_vert_count = 0u;
                        uint32_t draw_instances = 1u;
                        uint32_t draw_base_inst = 0u;
                        if (qp.kind == MGL_PKT_DRAW) {
                            draw_first_vert = qp.u.draw.first;
                            draw_vert_count = qp.u.draw.count;
                            draw_instances = qp.u.draw.instances > 0u ? qp.u.draw.instances : 1u;
                            draw_base_inst = qp.u.draw.base_instance;
                            have_vtx_range = (draw_vert_count > 0u);
                        } else if (qp.kind == MGL_PKT_DRAW_INDEXED) {
                            const MGLResourceId ibo_id = vtx->element_buffer_id;
                            const uint32_t idx_cnt = qp.u.indexed.count;
                            const uint64_t idx_off = qp.u.indexed.index_offset;
                            const uint32_t idx_bytes = (qp.flags & MGL_PKT_FLAG_INDEX_U32)
                                ? 4u : ((qp.flags & MGL_PKT_FLAG_INDEX_U8) ? 1u : 2u);
                            draw_instances = qp.u.indexed.instances > 0u ? qp.u.indexed.instances : 1u;
                            draw_base_inst = 0u;
                            if (ibo_id != MGL_RESOURCE_ID_INVALID) {
                                if (containsId(written_res, ibo_id)) goto done_hoist_scan;
                                const uint64_t idx_span = static_cast<uint64_t>(idx_cnt) * idx_bytes;
                                const bool idx_span_ok =
                                    (idx_cnt > 0u &&
                                     idx_off <= std::numeric_limits<uint64_t>::max() - idx_span);
                                if (idx_span_ok) {
                                    read_ranges.push_back(ByteRange{ibo_id, idx_off, idx_off + idx_span});
                                } else {
                                    addUnique(whole_touched, ibo_id);
                                }
                                if (idx_span_ok && !any_bindless_draw &&
                                    exec->hooks.query_index_range && exec->resources) {
                                    const MGLBackendResource* ibo_res =
                                        mglResourceTableGet(exec->resources, ibo_id);
                                    void* ibo_mtl = ibo_res ? ibo_res->mtl_object : nullptr;
                                    if (ibo_res && ibo_mtl && !ibo_res->pin_shared &&
                                        !exec->isBufferWriteRangeBusy(ibo_mtl, idx_off,
                                                                      idx_off + idx_span,
                                                                      exec->cached_completed_tl)) {
                                        const auto* qmisc =
                                            (qp.sv.blk[MGL_BLK_MISC] != MGL_BLOCK_ID_INVALID)
                                                ? static_cast<const MGLBlockMisc*>(
                                                      lookup(block_store, MGL_BLK_MISC,
                                                             qp.sv.blk[MGL_BLK_MISC]))
                                                : nullptr;
                                        const bool r_fixed =
                                            qmisc && ((qmisc->flags & (1u << 4)) != 0u);
                                        const bool r_active =
                                            qmisc && (qmisc->primitive_restart_enable != 0u || r_fixed);
                                        const bool r_in_range =
                                            r_fixed || (idx_bytes == 4u) ||
                                            (idx_bytes == 2u && qmisc && qmisc->primitive_restart_index <= 0xFFFFu) ||
                                            (idx_bytes == 1u && qmisc && qmisc->primitive_restart_index <= 0xFFu);
                                        const bool eff_r = r_active && r_in_range;
                                        const uint32_t r_idx = (eff_r && qmisc)
                                            ? (r_fixed
                                                ? (idx_bytes == 4u ? 0xFFFFFFFFu
                                                   : (idx_bytes == 2u ? 0xFFFFu : 0xFFu))
                                                : qmisc->primitive_restart_index)
                                            : 0u;
                                        uint32_t mn = 0u, mx = 0u;
                                        if (exec->hooks.query_index_range(
                                                exec->hooks.user, ibo_mtl, idx_bytes, idx_off,
                                                idx_cnt, eff_r, r_idx, &mn, &mx)) {
                                            const int64_t v0 =
                                                static_cast<int64_t>(qp.u.indexed.base_vertex) +
                                                static_cast<int64_t>(mn);
                                            const int64_t v1 =
                                                static_cast<int64_t>(qp.u.indexed.base_vertex) +
                                                static_cast<int64_t>(mx);
                                            if (v0 >= 0 && v1 >= v0) {
                                                draw_first_vert = static_cast<uint64_t>(v0);
                                                draw_vert_count = static_cast<uint64_t>(v1 - v0) + 1u;
                                                have_vtx_range = true;
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (vtx->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                            if (containsId(written_res, vtx->element_buffer_id)) goto done_hoist_scan;
                            addUnique(whole_touched, vtx->element_buffer_id);
                        }
                        uint32_t mask = vtx->used_binding_mask;
                        while (mask != 0u) {
                            const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(mask));
                            mask &= mask - 1u;
                            if (bi >= MGL_ABI_MAX_VERTEX_BINDINGS) break;
                            const MGLResourceId bid = vtx->bindings[bi].buffer_id;
                            if (bid == MGL_RESOURCE_ID_INVALID) continue;
                            if (containsId(written_res, bid)) goto done_hoist_scan;
                            bool ranged = false;
                            if (have_vtx_range) {
                                const uint64_t stride = vtx->bindings[bi].stride;
                                uint64_t max_attrib_end = 0u;
                                if (stride > 0u && computeBindingAttribEnd(vtx, bi, &max_attrib_end)) {
                                    const uint32_t div = vtx->bindings[bi].divisor;
                                    const uint64_t e0 = (div == 0u)
                                        ? draw_first_vert
                                        : (static_cast<uint64_t>(draw_base_inst) / div);
                                    const uint64_t ecnt = (div == 0u)
                                        ? draw_vert_count
                                        : (((static_cast<uint64_t>(draw_base_inst) + draw_instances - 1u) / div) - e0 + 1u);
                                    const uint64_t max_span = std::max<uint64_t>(stride, max_attrib_end);
                                    const uint64_t elast = e0 + (ecnt - 1u);
                                    const uint64_t base_off = vtx->bindings[bi].offset;
                                    if (ecnt > 0u && elast >= e0 &&
                                        e0 <= std::numeric_limits<uint64_t>::max() / stride &&
                                        elast <= std::numeric_limits<uint64_t>::max() / stride) {
                                        const uint64_t rel0 = e0 * stride;
                                        const uint64_t rell = elast * stride;
                                        if (base_off <= std::numeric_limits<uint64_t>::max() - rel0 &&
                                            base_off <= std::numeric_limits<uint64_t>::max() - rell &&
                                            base_off + rell <= std::numeric_limits<uint64_t>::max() - max_span) {
                                            read_ranges.push_back(ByteRange{
                                                bid, base_off + rel0, base_off + rell + max_span
                                            });
                                            ranged = true;
                                        }
                                    }
                                }
                            }
                            if (!ranged) {
                                addUnique(whole_touched, bid);
                            }
                        }
                    }
                }
                if (qp.kind == MGL_PKT_DRAW_INDIRECT || qp.kind == MGL_PKT_MULTI_DRAW_INDIRECT) {
                    const MGLResourceId ind_id = qp.u.indirect.buf;
                    if (ind_id != MGL_RESOURCE_ID_INVALID) {
                        if (containsId(written_res, ind_id)) goto done_hoist_scan;
                        addUnique(whole_touched, ind_id);
                    }
                    if (qp.kind == MGL_PKT_MULTI_DRAW_INDIRECT &&
                        qp.u.indirect.count_buf != MGL_RESOURCE_ID_INVALID) {
                        const MGLResourceId pid = qp.u.indirect.count_buf;
                        if (containsId(written_res, pid)) goto done_hoist_scan;
                        addUnique(whole_touched, pid);
                    }
                }
                if (qp.sv.blk[MGL_BLK_UNIFORMS] != MGL_BLOCK_ID_INVALID) {
                    const auto* uni = static_cast<const MGLBlockUniforms*>(
                        lookup(block_store, MGL_BLK_UNIFORMS, qp.sv.blk[MGL_BLK_UNIFORMS]));
                    if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID) {
                        if (containsId(written_res, uni->arena_buffer_id)) goto done_hoist_scan;
                        addUnique(whole_touched, uni->arena_buffer_id);
                    }
                }
                if (qp.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID) {
                    const auto* rb = static_cast<const MGLBlockResources*>(
                        lookup(block_store, MGL_BLK_RESOURCES, qp.sv.blk[MGL_BLK_RESOURCES]));
                    if (rb) {
                        const uint32_t tc = rb->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                            ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                        for (uint32_t ti = 0u; ti < tc; ++ti) {
                            const MGLTextureBindingSlot& ts = rb->texture_slots[ti];
                            if (ts.texture_id == MGL_RESOURCE_ID_INVALID) continue;
                            if (containsTextureAlias(written_res, ts.texture_id)) goto done_hoist_scan;
                            addUnique(whole_touched, ts.texture_id);
                            if ((ts.flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE) != 0u &&
                                (ts.flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE_RO) == 0u) {
                                addUnique(written_res, ts.texture_id);
                                any_storage_write = true;
                            }
                        }
                        const uint32_t bc = rb->buffer_slot_count <= MGL_ABI_MAX_STAGE_BUFFERS
                            ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
                        for (uint32_t bi = 0u; bi < bc; ++bi) {
                            const MGLBufferBindingSlot& bs = rb->buffer_slots[bi];
                            if (bs.buffer_id == MGL_RESOURCE_ID_INVALID) continue;
                            if (containsId(written_res, bs.buffer_id)) goto done_hoist_scan;
                            if (bs.access_kind >= 2u) {
                                addUnique(whole_touched, bs.buffer_id);
                                addUnique(written_res, bs.buffer_id);
                                any_storage_write = true;
                            } else if (bs.size > 0u) {
                                read_ranges.push_back(ByteRange{
                                    bs.buffer_id, bs.offset, bs.offset + bs.size
                                });
                            } else {
                                addUnique(whole_touched, bs.buffer_id);
                            }
                        }
                    }
                }
                any_draw_seen = true;
                continue;
            }
            case MGL_PKT_COPY_BUFFER:
            case MGL_PKT_UPDATE_BUFFER: {
                if (!payload_base ||
                    qp.payload_offset + sizeof(MGLPayloadCopyBuf64) > payload_size) {
                    goto done_hoist_scan;
                }
                MGLPayloadCopyBuf64 cp{};
                std::memcpy(&cp, payload_base + qp.payload_offset, sizeof(cp));
                if (cp.src == MGL_RESOURCE_ID_INVALID || cp.dst == MGL_RESOURCE_ID_INVALID) {
                    goto done_hoist_scan;
                }
                if (containsId(written_res, cp.src) ||
                    containsId(written_res, cp.dst) ||
                    containsId(whole_touched, cp.dst) ||
                    overlapsReadRange(cp.dst, cp.dst_offset, cp.size)) {
                    addUnique(written_res, cp.dst);
                    addUnique(whole_touched, cp.dst);
                    addUnique(whole_touched, cp.src);
                    continue;
                }
                hoist_indices.push_back(q);
                continue;
            }
            case MGL_PKT_UPDATE_TEXTURE: {
                if (any_bindless_draw || !payload_base ||
                    qp.payload_offset + sizeof(MGLPayloadUpdateTex) > payload_size) {
                    goto done_hoist_scan;
                }
                MGLPayloadUpdateTex ut{};
                std::memcpy(&ut, payload_base + qp.payload_offset, sizeof(ut));
                if (ut.src_ring_buf == MGL_RESOURCE_ID_INVALID ||
                    ut.dst_tex == MGL_RESOURCE_ID_INVALID) {
                    goto done_hoist_scan;
                }
                if (containsId(written_res, ut.src_ring_buf) ||
                    containsTextureAlias(written_res, ut.dst_tex) ||
                    containsTextureAlias(whole_touched, ut.dst_tex)) {
                    addUnique(written_res, ut.dst_tex);
                    addUnique(whole_touched, ut.dst_tex);
                    addUnique(whole_touched, ut.src_ring_buf);
                    continue;
                }
                hoist_indices.push_back(q);
                continue;
            }
            default:
                goto done_hoist_scan;
        }
    }
done_hoist_scan:
    if (hoist_indices.empty()) return;

    MGLLoweredOpList h_ops;
    for (uint32_t hq : hoist_indices) {
        exec->hoisted_skip[hq] = 1u;
        exec->stats.packets_executed++;
        if (mglLowerPacket(&packets[hq], payload_base, payload_size,
                           lookup, block_store, &h_ops) != 0) {
            continue;
        }
        for (uint32_t hi = 0u; hi < h_ops.count; ++hi) {
            const MGLLoweredOp& hop = h_ops.ops[hi];
            exec->stats.ops_executed++;
            if (hop.kind == MGL_OP_BLIT_COPY_BUFFER) {
                if (payload_base &&
                    hop.payload_offset + sizeof(MGLPayloadCopyBuf64) <= payload_size) {
                    const auto* cp_uma = reinterpret_cast<const MGLPayloadCopyBuf64*>(
                        payload_base + hop.payload_offset);
                    if (exec->tryExecuteUmaCpuCopyBuffer(cp_uma)) {
                        continue;
                    }
                }
                MGLHazardAction act = exec->hazard
                    ? mglHazardTrackerPrepareOp(exec->hazard, &hop)
                    : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1, MGL_HZ_SPLIT_NONE};
                exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                if (exec->hooks.blit_copy_buffer && exec->active_encoder &&
                    exec->resources && payload_base &&
                    hop.payload_offset + sizeof(MGLPayloadCopyBuf64) <= payload_size) {
                    const auto* cp = reinterpret_cast<const MGLPayloadCopyBuf64*>(
                        payload_base + hop.payload_offset);
                    void* src_obj = (cp->src != MGL_RESOURCE_ID_INVALID)
                        ? mglResourceTableGetObject(exec->resources, cp->src)
                        : nullptr;
                    void* dst_obj = mglResourceTableGetObject(exec->resources, cp->dst);
                    if ((src_obj || cp->src == MGL_RESOURCE_ID_INVALID) &&
                        dst_obj && cp->size > 0u) {
                        exec->hooks.blit_copy_buffer(exec->hooks.user, exec->active_encoder,
                                                     src_obj, cp->src_offset,
                                                     dst_obj, cp->dst_offset,
                                                     cp->size);
                        if (src_obj && cp->src_offset <= std::numeric_limits<uint64_t>::max() - cp->size) {
                            exec->noteBufferGpuReadRange(src_obj, cp->src_offset, cp->src_offset + cp->size);
                        } else if (src_obj) {
                            exec->noteBufferGpuWholeRead(src_obj);
                        }
                        if (cp->dst_offset <= std::numeric_limits<uint64_t>::max() - cp->size) {
                            exec->noteBufferGpuWriteRange(dst_obj, cp->dst_offset, cp->dst_offset + cp->size);
                        } else {
                            exec->noteBufferGpuWrite(dst_obj);
                        }
                        if (exec->hooks.invalidate_index_range) {
                            exec->hooks.invalidate_index_range(exec->hooks.user, dst_obj);
                        }
                    }
                }
                exec->stats.blit_copies++;
                exec->stats.blit_buffer_copies++;
            } else if (hop.kind == MGL_OP_BLIT_UPDATE_TEXTURE) {
                if (payload_base &&
                    hop.payload_offset + sizeof(MGLPayloadUpdateTex) <= payload_size) {
                    const auto* ut_pre = reinterpret_cast<const MGLPayloadUpdateTex*>(
                        payload_base + hop.payload_offset);
                    exec->materializePendingClearsForTexture(ut_pre->dst_tex);
                }
                MGLHazardAction act = exec->hazard
                    ? mglHazardTrackerPrepareOp(exec->hazard, &hop)
                    : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1, MGL_HZ_SPLIT_NONE};
                exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                if (exec->hooks.blit_update_texture && exec->active_encoder &&
                    exec->resources && payload_base &&
                    hop.payload_offset + sizeof(MGLPayloadUpdateTex) <= payload_size) {
                    const auto* ut = reinterpret_cast<const MGLPayloadUpdateTex*>(
                        payload_base + hop.payload_offset);
                    void* src_obj = mglResourceTableGetObject(exec->resources, ut->src_ring_buf);
                    void* dst_obj = mglResourceTableGetObject(exec->resources, ut->dst_tex);
                    if (src_obj && dst_obj &&
                        ut->width > 0u && ut->height > 0u && ut->depth > 0u) {
                        exec->invalidateCleanForTexture(ut->dst_tex);
                        exec->hooks.blit_update_texture(
                            exec->hooks.user, exec->active_encoder,
                            src_obj, ut->src_offset,
                            ut->bytes_per_row, ut->bytes_per_image,
                            dst_obj, ut->level, ut->slice,
                            ut->x, ut->y, ut->z,
                            ut->width, ut->height, ut->depth);
                        exec->noteBufferGpuWholeRead(src_obj);
                    }
                }
                exec->stats.blit_copies++;
            }
        }
    }
}

int mglExecutorExecutePackets(MGLExecutor* exec,
                              const MGLPacket* packets,
                              uint32_t packet_count,
                              const uint8_t* payload_base,
                              uint32_t payload_size,
                              MGLBlockLookupFn lookup,
                              const void* block_store) {
    if (!exec || (!packets && packet_count > 0)) return -1;

    exec->syncExternalTextureWrites();
    exec->refreshCompletedTimeline();
    exec->hoisted_skip.assign(packet_count, 0u);
    MGLLoweredOpList op_list;
    for (uint32_t p = 0; p < packet_count; ++p) {
        if (exec->hoisted_skip[p]) continue;
        {
            const MGLPacketKind pk = static_cast<MGLPacketKind>(packets[p].kind);
            const bool is_render_pkt =
                pk == MGL_PKT_CLEAR || pk == MGL_PKT_DRAW ||
                pk == MGL_PKT_DRAW_INDEXED || pk == MGL_PKT_MULTI_DRAW ||
                pk == MGL_PKT_MULTI_DRAW_INDEXED || pk == MGL_PKT_DRAW_INDIRECT ||
                pk == MGL_PKT_MULTI_DRAW_INDIRECT;
            bool skip_hoist_for_inline_clear = false;
            if (pk == MGL_PKT_CLEAR &&
                exec->active_pass_kind == MGL_PASS_RENDER &&
                exec->hooks.clear_inline_in_pass != nullptr &&
                payload_base &&
                packets[p].payload_offset + sizeof(MGLPayloadClear) <= payload_size) {
                const auto* pclr = reinterpret_cast<const MGLPayloadClear*>(
                    payload_base + packets[p].payload_offset);
                if (((pclr->clear_mask & 0x4000u) == 0u ||
                     (pclr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) &&
                    exec->active_fb_snapshot_valid && lookup) {
                    const auto* qfb = static_cast<const MGLBlockFramebuffer*>(
                        lookup(block_store, MGL_BLK_FRAMEBUFFER,
                               packets[p].sv.blk[MGL_BLK_FRAMEBUFFER]));
                    if (qfb && exec->isClearFBCompatibleWithActivePass(
                                   exec->active_fb_snapshot, *qfb, *pclr)) {
                        skip_hoist_for_inline_clear = true;
                    }
                }
            }
            if (is_render_pkt && !skip_hoist_for_inline_clear &&
                (exec->active_pass_kind != MGL_PASS_RENDER ||
                 pk == MGL_PKT_CLEAR ||
                 (packets[p].sv.blk[MGL_BLK_FRAMEBUFFER] != exec->active_fb_blk &&
                  !exec->isPacketFBCompatibleForHoistSkip(packets[p], lookup, block_store)))) {
                hoistBlitsForRenderPass(exec, packets, packet_count, p,
                                        payload_base, payload_size, lookup, block_store);
            }
        }
        exec->stats.packets_executed++;
        if (mglLowerPacket(&packets[p], payload_base, payload_size,
                           lookup, block_store, &op_list) != 0) {
            return -1;
        }
        for (uint32_t i = 0; i < op_list.count; ++i) {
            const MGLLoweredOp& op = op_list.ops[i];
            exec->stats.ops_executed++;

            if (op.kind == MGL_OP_BLIT_FRAMEBUFFER &&
                payload_base &&
                op.payload_offset + sizeof(MGLPayloadBlit) <= payload_size) {
                const auto* bl_pre = reinterpret_cast<const MGLPayloadBlit*>(
                    payload_base + op.payload_offset);
                exec->discardPendingClearsForFullBlitDst(bl_pre);
            }
            if (!exec->pending_clears.empty() &&
                op.kind != MGL_OP_NOP &&
                op.kind != MGL_OP_INVALIDATE_FB &&
                op.kind != MGL_OP_RENDER_CLEAR &&
                op.kind != MGL_OP_BLIT_COPY_BUFFER &&
                op.kind != MGL_OP_QUERY_BEGIN &&
                op.kind != MGL_OP_QUERY_END &&
                op.kind != MGL_OP_QUERY_COUNTER &&
                op.kind != MGL_OP_XFB_CONTROL &&
                op.kind != MGL_OP_MEMORY_BARRIER &&
                op.kind != MGL_OP_SIGNAL_TIMELINE &&
                op.kind != MGL_OP_PRESENT) {
                exec->materializePendingClearsForOpReads(op, lookup, block_store);
            }

            switch (op.kind) {
                case MGL_OP_NOP:
                    break;

                case MGL_OP_INVALIDATE_FB: {
                    if (payload_base &&
                        op.payload_offset + sizeof(MGLPayloadInvalidate) <= payload_size) {
                        MGLPayloadInvalidate inv{};
                        std::memcpy(&inv, payload_base + op.payload_offset, sizeof(inv));
                        exec->applyInvalidatePayload(inv);
                    }
                    break;
                }

                case MGL_OP_RENDER_CLEAR: {
                    const MGLPayloadClear* clr = nullptr;
                    if (payload_base &&
                        op.payload_offset + sizeof(MGLPayloadClear) <= payload_size) {
                        clr = reinterpret_cast<const MGLPayloadClear*>(
                            payload_base + op.payload_offset);
                    }
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    if (clr && ((clr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) &&
                        exec->hooks.clear_rect_cb) {
                        if (fb_data && fb_data->is_default_fbo) {
                            exec->materializePendingDefaultClear();
                        } else {
                            exec->materializePendingClearsForFB(fb_data);
                        }
                        if (exec->tryInlineClearInActivePass(fb_data, clr)) {
                            break;
                        }
                        if (exec->hazard) {
                            (void)mglHazardTrackerPrepareOp(exec->hazard, &op);
                        }
                        exec->setNextPassReason("qclr");
                        exec->closeActivePass();
                        if (exec->current_cb && fb_data) {
                            exec->invalidateCleanForFB(fb_data);
                            exec->last_cb_signal_val = 0u;
                            exec->hooks.clear_rect_cb(exec->hooks.user, exec->current_cb,
                                                      fb_data, clr);
                        }
                        break;
                    }
                    /* Coalesce consecutive full-FBO clears targeting the same
                     * framebuffer block (e.g. glClearBufferfv(0..N) +
                     * glClearBufferfi(DEPTH_STENCIL)) into a single RenderPass
                     * load-action clear instead of N+1 empty TBDR passes. */
                    MGLPayloadClear merged_clr{};
                    const MGLPayloadClear* eff_clr = clr;
                    uint32_t clear_end_p = p;
                    if (clr && (clr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) == 0u &&
                        packets[p].kind == MGL_PKT_CLEAR &&
                        op_list.count == 1u) {
                        const MGLBlockId fb_blk = op.sv.blk[MGL_BLK_FRAMEBUFFER];
                        bool merged_any = false;
                        while (clear_end_p + 1u < packet_count) {
                            if (exec->hoisted_skip[clear_end_p + 1u]) {
                                ++clear_end_p;
                                continue;
                            }
                            const MGLPacket& next_pkt = packets[clear_end_p + 1u];
                            if (next_pkt.kind != MGL_PKT_CLEAR ||
                                next_pkt.sv.blk[MGL_BLK_FRAMEBUFFER] != fb_blk ||
                                !payload_base ||
                                next_pkt.payload_offset + sizeof(MGLPayloadClear) > payload_size) {
                                break;
                            }
                            const auto* next_clr = reinterpret_cast<const MGLPayloadClear*>(
                                payload_base + next_pkt.payload_offset);
                            if ((next_clr->flags & MGL_CLEAR_FLAG_QUAD_DRAW) != 0u) {
                                break;
                            }
                            if (!merged_any) {
                                merged_clr = *clr;
                                merged_any = true;
                            }
                            if ((next_clr->clear_mask & 0x4000u) != 0u) {
                                merged_clr.clear_mask |= 0x4000u;
                                for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                                    if ((next_clr->color_buf_mask & (1u << ci)) != 0u) {
                                        merged_clr.color_buf_mask |= (1u << ci);
                                        std::memcpy(merged_clr.color[ci], next_clr->color[ci], sizeof(merged_clr.color[ci]));
                                        std::memcpy(merged_clr.icolor[ci], next_clr->icolor[ci], sizeof(merged_clr.icolor[ci]));
                                        std::memcpy(merged_clr.ucolor[ci], next_clr->ucolor[ci], sizeof(merged_clr.ucolor[ci]));
                                        merged_clr.color_write_mask[ci] = next_clr->color_write_mask[ci];
                                        merged_clr.color_value_kind[ci] = next_clr->color_value_kind[ci];
                                    }
                                }
                            }
                            if ((next_clr->clear_mask & 0x0100u) != 0u) {
                                merged_clr.clear_mask |= 0x0100u;
                                merged_clr.depth = next_clr->depth;
                            }
                            if ((next_clr->clear_mask & 0x0400u) != 0u) {
                                merged_clr.clear_mask |= 0x0400u;
                                merged_clr.stencil = next_clr->stencil;
                                merged_clr.stencil_write_mask = next_clr->stencil_write_mask;
                            }
                            ++clear_end_p;
                            exec->stats.packets_executed++;
                            exec->stats.ops_executed++;
                        }
                        if (merged_any) {
                            eff_clr = &merged_clr;
                            p = clear_end_p;
                        }
                    }
                    const bool defer_offscreen =
                        MGLExecutor::isClearDeferrable(fb_data, eff_clr);
                    const bool defer_default =
                        !defer_offscreen &&
                        MGLExecutor::isDefaultClearDeferrable(fb_data, eff_clr);
                    if (exec->hooks.begin_render_pass_fb != nullptr &&
                        (defer_offscreen || defer_default)) {
                        if (exec->active_pass_kind == MGL_PASS_RENDER &&
                            exec->active_fb_snapshot_valid &&
                            exec->clearOverlapsFB(
                                fb_data, eff_clr, &exec->active_fb_snapshot,
                                exec->active_omit_depth, exec->active_omit_stencil)) {
                            if ((eff_clr->clear_mask & 0x4000u) == 0u &&
                                exec->tryInlineClearInActivePass(fb_data, eff_clr)) {
                                break;
                            }
                            uint8_t dc_color = 0u;
                            bool dc_depth = false;
                            bool dc_stencil = false;
                            const MGLBlockFramebuffer& snap = exec->active_fb_snapshot;
                            if (snap.is_default_fbo && fb_data->is_default_fbo) {
                                if (((eff_clr->clear_mask & 0x4000u) != 0u) &&
                                    ((eff_clr->color_buf_mask & 1u) != 0u) &&
                                    ((snap.color[0].pad[0] & 4u) != 0u)) {
                                    dc_color |= 1u;
                                }
                                if (!exec->active_omit_depth &&
                                    ((eff_clr->clear_mask & 0x0100u) != 0u) &&
                                    ((snap.depth.pad[0] & 4u) != 0u)) {
                                    dc_depth = true;
                                }
                                if (!exec->active_omit_stencil &&
                                    ((eff_clr->clear_mask & 0x0400u) != 0u) &&
                                    ((snap.stencil.pad[0] & 4u) != 0u)) {
                                    dc_stencil = true;
                                }
                            } else if (!snap.is_default_fbo && !fb_data->is_default_fbo) {
                                if ((eff_clr->clear_mask & 0x4000u) != 0u) {
                                    for (uint32_t ci = 0u; ci < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++ci) {
                                        if ((snap.color_attachment_mask & (1u << ci)) == 0u) continue;
                                        const auto& satt = snap.color[ci];
                                        if (satt.texture_id == MGL_RESOURCE_ID_INVALID ||
                                            satt.layered || (satt.pad[0] & 4u) == 0u) {
                                            continue;
                                        }
                                        for (uint32_t cj = 0u; cj < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++cj) {
                                            if ((eff_clr->color_buf_mask & (1u << cj)) == 0u) continue;
                                            if ((fb_data->color_attachment_mask & (1u << cj)) == 0u) continue;
                                            const auto& catt = fb_data->color[cj];
                                            if (!catt.layered &&
                                                catt.texture_id == satt.texture_id &&
                                                catt.level == satt.level &&
                                                catt.layer == satt.layer) {
                                                dc_color |= static_cast<uint8_t>(1u << ci);
                                                break;
                                            }
                                        }
                                    }
                                }
                                if (!exec->active_omit_depth &&
                                    ((eff_clr->clear_mask & 0x0100u) != 0u) &&
                                    snap.depth.texture_id != MGL_RESOURCE_ID_INVALID &&
                                    !snap.depth.layered &&
                                    !fb_data->depth.layered &&
                                    ((snap.depth.pad[0] & 4u) != 0u) &&
                                    fb_data->depth.texture_id == snap.depth.texture_id &&
                                    fb_data->depth.level == snap.depth.level &&
                                    fb_data->depth.layer == snap.depth.layer) {
                                    dc_depth = true;
                                }
                                if (!exec->active_omit_stencil &&
                                    ((eff_clr->clear_mask & 0x0400u) != 0u) &&
                                    snap.stencil.texture_id != MGL_RESOURCE_ID_INVALID &&
                                    !snap.stencil.layered &&
                                    !fb_data->stencil.layered &&
                                    ((snap.stencil.pad[0] & 4u) != 0u) &&
                                    fb_data->stencil.texture_id == snap.stencil.texture_id &&
                                    fb_data->stencil.level == snap.stencil.level &&
                                    fb_data->stencil.layer == snap.stencil.layer) {
                                    dc_stencil = true;
                                }
                            }
                            exec->setNextPassReason("clr");
                            exec->closeActivePassWithStoreOverrides(dc_color, dc_depth, dc_stencil);
                            if (exec->hazard) mglHazardTrackerEndPass(exec->hazard);
                        }
                        if (defer_default) {
                            exec->deferDefaultClear(fb_data, eff_clr);
                        } else {
                            exec->deferClearForFB(fb_data, eff_clr);
                        }
                        break;
                    }
                    if (exec->active_pass_kind == MGL_PASS_RENDER &&
                        fb_data && eff_clr &&
                        MGLExecutor::passDiagTakeSlot()) {
                        std::fprintf(stderr,
                                     "[MGL_PASS_DIAG] clr_not_deferrable active_blk=%u new_blk=%u def=%u smp=%u mask=0x%x flags=0x%x cwm0=0x%x cp1=0x%x dp1=0x%x\n",
                                     exec->active_fb_blk, op.sv.blk[MGL_BLK_FRAMEBUFFER],
                                     fb_data->is_default_fbo, fb_data->samples,
                                     eff_clr->clear_mask, eff_clr->flags,
                                     eff_clr->color_write_mask[0],
                                     fb_data->color[0].pad[1], fb_data->depth.pad[1]);
                    }
                    if (fb_data && fb_data->is_default_fbo) {
                        exec->materializePendingDefaultClear();
                    } else {
                        exec->materializePendingClearsForFB(fb_data);
                    }
                    exec->invalidateCleanForFB(fb_data);
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1, MGL_HZ_SPLIT_NONE};
                    exec->ensureRenderPass(act, op, packets, packet_count, clear_end_p,
                                           payload_base, payload_size, lookup, block_store,
                                           fb_data, eff_clr != nullptr, eff_clr);
                    break;
                }

                case MGL_OP_RENDER_DRAW: {
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->prepareRenderDrawHazard(
                        op, fb_data, lookup, block_store);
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
                            exec->noteCommonStageBuffers(op, lookup, block_store, false);
                            exec->noteVertexDrawRanges(op, lookup, block_store,
                                                       op.arg0, op.arg1, instances, op.arg3);
                            if ((op.flags & MGL_PKT_FLAG_CULL_DISTANCE) &&
                                mglRenderIssueCullArrayDraw(
                                    &exec->shadow, op.prim_mode, op.arg0, op.arg1,
                                    instances, op.arg3)) {
                                exec->invalidateBoundState();
                                exec->stats.draws_issued++;
                                return;
                            }
                            const auto* prog_draw = MGLExecutor::opBlock<MGLBlockProgram>(
                                op, MGL_BLK_PROGRAM, lookup, block_store);
                            if (prog_draw && ((prog_draw->flags & (1u << 25)) != 0u) &&
                                (!misc_draw || misc_draw->provoking_vertex_first == 0u) &&
                                mglRenderIssueProvokingLastArrayDraw(
                                    &exec->shadow, exec->memory_pool, exec->timeline,
                                    op.prim_mode, op.arg0, op.arg1,
                                    instances, op.arg3)) {
                                exec->stats.draws_issued++;
                                return;
                            }
                            if (glPrimNeedsEmulation(op.prim_mode) &&
                                mglRenderIssueEmulatedArrayDraw(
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
                    MGLHazardAction act = exec->prepareRenderDrawHazard(
                        op, fb_data, lookup, block_store);
                    const void* ibo_mtl = nullptr;
                    MGLResourceId ibo_rid = MGL_RESOURCE_ID_INVALID;
                    if (exec->resources) {
                        const auto* vi = MGLExecutor::opBlock<MGLBlockVertexInput>(
                            op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
                        if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                            ibo_rid = vi->element_buffer_id;
                            ibo_mtl = mglResourceTableGetObject(exec->resources, ibo_rid);
                        }
                    }
                    const uint32_t indexed_instances =
                        op.arg1 > 0 ? static_cast<uint32_t>(op.arg1) : 1u;
                    uint32_t indexed_base_inst = 0u;
                    if ((op.flags & MGL_PKT_FLAG_MESH_BASE) != 0u) {
                        (void)mglRenderTakeMeshBase(&indexed_base_inst);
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
                            const uint32_t idx_bytes = (op.flags & MGL_PKT_FLAG_INDEX_U32)
                                ? 4u : ((op.flags & MGL_PKT_FLAG_INDEX_U8) ? 1u : 2u);
                            const bool restart_in_range =
                                restart_fixed || (idx_bytes == 4u) ||
                                (idx_bytes == 2u && misc && misc->primitive_restart_index <= 0xFFFFu) ||
                                (idx_bytes == 1u && misc && misc->primitive_restart_index <= 0xFFu);
                            const bool eff_restart_active = restart_active && restart_in_range;
                            const uint32_t r_idx = (eff_restart_active && misc)
                                ? (restart_fixed
                                    ? (idx_bytes == 4u ? 0xFFFFFFFFu : (idx_bytes == 2u ? 0xFFFFu : 0xFFu))
                                    : misc->primitive_restart_index)
                                : 0u;
                            exec->noteCommonStageBuffers(op, lookup, block_store, false);
                            exec->noteIndexedDrawRanges(op, lookup, block_store,
                                                        ibo_rid, ibo_mtl, idx_bytes,
                                                        op.arg3, op.arg0, indexed_instances,
                                                        static_cast<int32_t>(op.arg2),
                                                        indexed_base_inst,
                                                        eff_restart_active, r_idx);
                            if ((op.flags & MGL_PKT_FLAG_CULL_DISTANCE) &&
                                mglRenderIssueCullIndexedDraw(
                                    &exec->shadow, op.prim_mode, indexed_instances,
                                    indexed_base_inst)) {
                                exec->invalidateBoundState();
                                exec->stats.draws_issued++;
                                return;
                            }
                            const auto* prog_draw = MGLExecutor::opBlock<MGLBlockProgram>(
                                op, MGL_BLK_PROGRAM, lookup, block_store);
                            const bool ibo_cpu_safe =
                                !exec->isBufferWriteBusy(ibo_mtl, exec->currentCompletedTimeline());
                            if (prog_draw && ((prog_draw->flags & (1u << 25)) != 0u) &&
                                (!misc || misc->provoking_vertex_first == 0u) &&
                                ibo_cpu_safe &&
                                mglRenderIssueProvokingLastIndexedDraw(
                                    exec->hooks.user, &exec->shadow, exec->memory_pool,
                                    exec->timeline, op.prim_mode, op.flags, ibo_mtl,
                                    op.arg3, op.arg0, indexed_instances, op.arg2,
                                    indexed_base_inst,
                                    misc ? misc->primitive_restart_enable : 0u,
                                    misc ? ((misc->flags >> 4) & 1u) : 0u,
                                    misc ? misc->primitive_restart_index : 0u)) {
                                exec->stats.draws_issued++;
                                return;
                            }
                            if ((glPrimNeedsEmulation(op.prim_mode) ||
                                 restart_needs_emul ||
                                 ((op.flags & MGL_PKT_FLAG_INDEX_U8) != 0u &&
                                  (op.flags & MGL_PKT_FLAG_INDEX_U32) == 0u))) {
                                if (mglRenderIssueEmulatedIndexedDraw(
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
                    MGLHazardAction act = exec->prepareRenderDrawHazard(
                        op, fb_data, lookup, block_store);
                    const void* ibo_mtl = nullptr;
                    MGLResourceId multi_ibo_rid = MGL_RESOURCE_ID_INVALID;
                    if (exec->resources) {
                        const auto* vi = MGLExecutor::opBlock<MGLBlockVertexInput>(
                            op, MGL_BLK_VERTEX_INPUT, lookup, block_store);
                        if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                            multi_ibo_rid = vi->element_buffer_id;
                            ibo_mtl = mglResourceTableGetObject(exec->resources, multi_ibo_rid);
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
                                exec->noteCommonStageBuffers(op, lookup, block_store, false);
                                const uint32_t multi_idx_bytes = (op.flags & MGL_PKT_FLAG_INDEX_U32)
                                    ? 4u : ((op.flags & MGL_PKT_FLAG_INDEX_U8) ? 1u : 2u);
                                const bool multi_restart_in_range =
                                    multi_restart_fixed || (multi_idx_bytes == 4u) ||
                                    (multi_idx_bytes == 2u && misc && misc->primitive_restart_index <= 0xFFFFu) ||
                                    (multi_idx_bytes == 1u && misc && misc->primitive_restart_index <= 0xFFu);
                                const bool multi_eff_restart_active =
                                    multi_restart_active && multi_restart_in_range;
                                const uint32_t multi_r_idx = (multi_eff_restart_active && misc)
                                    ? (multi_restart_fixed
                                        ? (multi_idx_bytes == 4u ? 0xFFFFFFFFu : (multi_idx_bytes == 2u ? 0xFFFFu : 0xFFu))
                                        : misc->primitive_restart_index)
                                    : 0u;
                                const auto* multi_prog = MGLExecutor::opBlock<MGLBlockProgram>(
                                    op, MGL_BLK_PROGRAM, lookup, block_store);
                                const bool multi_provoke_last =
                                    multi_prog && ((multi_prog->flags & (1u << 25)) != 0u) &&
                                    (!misc || misc->provoking_vertex_first == 0u);
                                const bool multi_ibo_cpu_safe =
                                    !exec->isBufferWriteBusy(ibo_mtl, exec->currentCompletedTimeline());
                                void* batch_rotated_ibo = nullptr;
                                uint32_t batch_mtl_prim = prim;
                                uint32_t batch_mtl_idx_type = idx_type;
                                uint32_t batch_prim_verts = 0u;
                                uint32_t batch_elem_width = 0u;
                                uint64_t batch_ibo_len = 0u;
                                if (multi_provoke_last && multi_ibo_cpu_safe) {
                                    batch_rotated_ibo = mglRenderAcquireProvokingLastIbo(
                                        exec->hooks.user, op.prim_mode, op.flags, ibo_mtl,
                                        misc ? misc->primitive_restart_enable : 0u,
                                        misc ? ((misc->flags >> 4) & 1u) : 0u,
                                        misc ? misc->primitive_restart_index : 0u,
                                        &batch_mtl_prim, &batch_mtl_idx_type,
                                        &batch_prim_verts, &batch_elem_width,
                                        &batch_ibo_len);
                                }
                                const uint64_t batch_prim_bytes =
                                    static_cast<uint64_t>(batch_prim_verts) * batch_elem_width;
                                const uint64_t batch_aligned_len =
                                    (batch_prim_bytes > 0u)
                                        ? (batch_ibo_len / batch_prim_bytes) * batch_prim_bytes
                                        : 0u;
                                for (uint32_t d = 0; d < draw_count; ++d) {
                                    if (items[d].count == 0) continue;
                                    exec->noteIndexedDrawRanges(op, lookup, block_store,
                                                                multi_ibo_rid, ibo_mtl, multi_idx_bytes,
                                                                items[d].index_offset, items[d].count,
                                                                1u, items[d].base_vertex, base_instance,
                                                                multi_eff_restart_active, multi_r_idx);
                                    exec->stampShaderDrawParams(op, lookup, block_store,
                                                                d, items[d].base_vertex);
                                    if (multi_provoke_last && multi_ibo_cpu_safe) {
                                        if (batch_rotated_ibo && batch_prim_verts > 0u) {
                                            const uint32_t dc =
                                                (items[d].count / batch_prim_verts) * batch_prim_verts;
                                            if (dc == 0u) {
                                                exec->stats.draws_issued++;
                                                continue;
                                            }
                                            const uint64_t off = items[d].index_offset;
                                            const uint64_t bytes =
                                                static_cast<uint64_t>(dc) * batch_elem_width;
                                            if ((off % batch_prim_bytes) == 0u &&
                                                off <= batch_aligned_len &&
                                                bytes <= batch_aligned_len - off) {
                                                mglEncoderShadowDrawIndexedPrimitives(
                                                    &exec->shadow, batch_mtl_prim, dc,
                                                    batch_mtl_idx_type, batch_rotated_ibo,
                                                    items[d].index_offset, 1u,
                                                    items[d].base_vertex, base_instance);
                                                exec->stats.draws_issued++;
                                                continue;
                                            }
                                        }
                                        if (mglRenderIssueProvokingLastIndexedDraw(
                                                exec->hooks.user, &exec->shadow, exec->memory_pool,
                                                exec->timeline, op.prim_mode, op.flags, ibo_mtl,
                                                items[d].index_offset, items[d].count, 1u,
                                                items[d].base_vertex, base_instance,
                                                misc ? misc->primitive_restart_enable : 0u,
                                                misc ? ((misc->flags >> 4) & 1u) : 0u,
                                                misc ? misc->primitive_restart_index : 0u)) {
                                            exec->stats.draws_issued++;
                                            continue;
                                        }
                                    }
                                    if (needs_emul &&
                                        mglRenderIssueEmulatedIndexedDraw(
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
                                if (batch_rotated_ibo) {
                                    mglRenderReleaseProvokingLastIbo(batch_rotated_ibo);
                                }
                            }
                        });
                    exec->stats.multi_draw_batches++;
                    break;
                }

                case MGL_OP_RENDER_TESS: {
                    /* All live GL_PATCHES draws run through mgl_tess_general.cpp. */
                    break;
                }

                case MGL_OP_RENDER_MESH_GS: {
                    /* Live GS draws run through mgl_gs_mesh.cpp; keep minimal hook dispatch
                     * for synthetic lowering/pipeline unit tests. */
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->prepareRenderDrawHazard(
                        op, fb_data, lookup, block_store);
                    exec->prepareFeedbackSnapshotsForDraw(act, op, lookup, block_store, fb_data);
                    exec->ensureRenderPass(act, op, packets, packet_count, p,
                                           payload_base, payload_size, lookup, block_store,
                                           fb_data, false, nullptr, false);
                    if (!exec->active_feedback_snaps.empty() && exec->hazard) {
                        mglHazardTrackerNoteFeedbackPass(exec->hazard);
                    }
                    if (!exec->bindRenderState(op, lookup, block_store, true, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    exec->invalidateCleanForFB(fb_data, exec->active_omit_depth, exec->active_omit_stencil);
                    if (const auto* gs_prog = MGLExecutor::opBlock<MGLBlockProgram>(
                            op, MGL_BLK_PROGRAM, lookup, block_store)) {
                        if ((gs_prog->flags & ((1u << 11) | (1u << 16))) != 0u) {
                            exec->clean_cleared.clear();
                        }
                    }
                    mglEncoderShadowDrawMeshThreadgroups(
                        &exec->shadow, op.arg1 ? op.arg1 : 1u, 1u, 1u,
                        1u, 1u, 1u, 1u, 1u, 1u);
                    exec->stats.mesh_gs_draws++;
                    break;
                }

                case MGL_OP_COMPUTE_DISPATCH: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_COMPUTE, 1, MGL_HZ_SPLIT_NONE};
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
                            exec->noteCommonStageBuffers(op, lookup, block_store, true);
                            if (prog && (prog->flags & (1u << 16)) != 0u) {
                                exec->clean_cleared.clear();
                            } else if (rb) {
                                const uint32_t tn = rb->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                                    ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                                for (uint32_t ti = 0u; ti < tn; ++ti) {
                                    if ((rb->texture_slots[ti].flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE) != 0u) {
                                        exec->invalidateCleanForTexture(rb->texture_slots[ti].texture_id);
                                    }
                                }
                            }
                            const uint32_t ucnt = op.usage_count <= MGL_LOWERED_MAX_USAGES
                                ? op.usage_count : MGL_LOWERED_MAX_USAGES;
                            for (uint32_t ui = 0u; ui < ucnt; ++ui) {
                                exec->invalidateCleanForTexture(op.usages[ui].res_id);
                            }
                        } else if (exec->hooks.dispatch_compute) {
                            exec->hooks.dispatch_compute(
                                exec->hooks.user, exec->active_encoder,
                                op.arg0, op.arg1, op.arg3);
                            exec->noteCommonStageBuffers(op, lookup, block_store, true);
                        }
                    }
                    exec->stats.compute_dispatches++;
                    break;
                }

                case MGL_OP_BLIT_COPY_BUFFER: {
                    if (payload_base &&
                        op.payload_offset + sizeof(MGLPayloadCopyBuf64) <= payload_size) {
                        const auto* cp_uma = reinterpret_cast<const MGLPayloadCopyBuf64*>(
                            payload_base + op.payload_offset);
                        if (exec->tryExecuteUmaCpuCopyBuffer(cp_uma)) {
                            break;
                        }
                    }
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1, MGL_HZ_SPLIT_NONE};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_copy_buffer && exec->active_encoder &&
                        exec->resources && payload_base &&
                        op.payload_offset + sizeof(MGLPayloadCopyBuf64) <= payload_size) {
                        const auto* cp = reinterpret_cast<const MGLPayloadCopyBuf64*>(
                            payload_base + op.payload_offset);
                        void* src_obj = (cp->src != MGL_RESOURCE_ID_INVALID)
                            ? mglResourceTableGetObject(exec->resources, cp->src)
                            : nullptr;
                        void* dst_obj = mglResourceTableGetObject(exec->resources, cp->dst);
                        if ((src_obj || cp->src == MGL_RESOURCE_ID_INVALID) &&
                            dst_obj && cp->size > 0u) {
                            exec->hooks.blit_copy_buffer(exec->hooks.user, exec->active_encoder,
                                                         src_obj, cp->src_offset,
                                                         dst_obj, cp->dst_offset,
                                                         cp->size);
                            if (src_obj && cp->src_offset <= std::numeric_limits<uint64_t>::max() - cp->size) {
                                exec->noteBufferGpuReadRange(src_obj, cp->src_offset, cp->src_offset + cp->size);
                            } else if (src_obj) {
                                exec->noteBufferGpuWholeRead(src_obj);
                            }
                            if (cp->dst_offset <= std::numeric_limits<uint64_t>::max() - cp->size) {
                                exec->noteBufferGpuWriteRange(dst_obj, cp->dst_offset, cp->dst_offset + cp->size);
                            } else {
                                exec->noteBufferGpuWrite(dst_obj);
                            }
                            if (exec->hooks.invalidate_index_range) {
                                exec->hooks.invalidate_index_range(exec->hooks.user, dst_obj);
                            }
                        }
                    }
                    exec->stats.blit_copies++;
                    exec->stats.blit_buffer_copies++;
                    break;
                }

                case MGL_OP_RENDER_MULTI_DRAW: {
                    const auto* fb_data = MGLExecutor::opBlock<MGLBlockFramebuffer>(
                        op, MGL_BLK_FRAMEBUFFER, lookup, block_store);
                    MGLHazardAction act = exec->prepareRenderDrawHazard(
                        op, fb_data, lookup, block_store);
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
                                const auto* multi_prog = MGLExecutor::opBlock<MGLBlockProgram>(
                                    op, MGL_BLK_PROGRAM, lookup, block_store);
                                const auto* multi_misc = MGLExecutor::opBlock<MGLBlockMisc>(
                                    op, MGL_BLK_MISC, lookup, block_store);
                                const bool multi_provoke_last =
                                    multi_prog && ((multi_prog->flags & (1u << 25)) != 0u) &&
                                    (!multi_misc || multi_misc->provoking_vertex_first == 0u);
                                exec->noteCommonStageBuffers(op, lookup, block_store, false);
                                for (uint32_t d = 0; d < draw_count; ++d) {
                                    if (items[d].count == 0) continue;
                                    exec->noteVertexDrawRanges(op, lookup, block_store,
                                                               items[d].first, items[d].count,
                                                               1u, base_instance);
                                    exec->stampShaderDrawParams(op, lookup, block_store, d, 0);
                                    if (multi_provoke_last &&
                                        mglRenderIssueProvokingLastArrayDraw(
                                            &exec->shadow, exec->memory_pool, exec->timeline,
                                            op.prim_mode, items[d].first, items[d].count,
                                            1u, base_instance)) {
                                        exec->stats.draws_issued++;
                                        continue;
                                    }
                                    if (needs_emul &&
                                        mglRenderIssueEmulatedArrayDraw(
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

                case MGL_OP_BLIT_COPY_IMAGE: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1, MGL_HZ_SPLIT_NONE};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_copy_image && exec->active_encoder &&
                        exec->resources && payload_base &&
                        op.payload_offset + sizeof(MGLPayloadCopyImage) <= payload_size) {
                        const auto* ci = reinterpret_cast<const MGLPayloadCopyImage*>(
                            payload_base + op.payload_offset);
                        void* src_obj = mglResourceTableGetObject(exec->resources, ci->src_tex);
                        void* dst_obj = mglResourceTableGetObject(exec->resources, ci->dst_tex);
                        if (src_obj && dst_obj &&
                            ci->width > 0u && ci->height > 0u && ci->depth > 0u &&
                            ci->slice_count > 0u) {
                            exec->clearInvalidatedForTexture(ci->dst_tex);
                            exec->invalidateCleanForTexture(ci->dst_tex);
                            exec->hooks.blit_copy_image(
                                exec->hooks.user, exec->active_encoder,
                                src_obj, dst_obj, ci);
                        }
                    }
                    exec->stats.blit_copies++;
                    break;
                }

                case MGL_OP_BLIT_UPDATE_TEXTURE: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1, MGL_HZ_SPLIT_NONE};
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
                            exec->clearInvalidatedForTexture(ut->dst_tex);
                            exec->invalidateCleanForTexture(ut->dst_tex);
                            exec->hooks.blit_update_texture(
                                exec->hooks.user, exec->active_encoder,
                                src_obj, ut->src_offset,
                                ut->bytes_per_row, ut->bytes_per_image,
                                dst_obj, ut->level, ut->slice,
                                ut->x, ut->y, ut->z,
                                ut->width, ut->height, ut->depth);
                            exec->noteBufferGpuWholeRead(src_obj);
                        }
                    }
                    exec->stats.blit_copies++;
                    break;
                }

                case MGL_OP_BLIT_GENERATE_MIPMAPS: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1, MGL_HZ_SPLIT_NONE};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_generate_mipmaps && exec->active_encoder &&
                        exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                        void* tm = mglResourceTableGetObject(exec->resources, op.arg0);
                        if (tm) {
                            exec->invalidateCleanForTexture(op.arg0);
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
                        : MGLHazardAction{false, true, true, exec->active_pass_kind, 0, MGL_HZ_SPLIT_NONE};
                    if (act.need_memory_barrier_buffers || act.need_memory_barrier_textures) {
                        exec->stats.barriers_emitted++;
                        if (exec->active_pass_kind == MGL_PASS_RENDER) {
                            /* On Apple TBDR GPUs, renderCommandEncoder->memoryBarrier
                             * does not flush fragment imageStore/SSBO/atomic writes to
                             * subsequent vertex/fragment draws across tiles. Ending the
                             * active render encoder within the same command buffer gives
                             * full hardware hazard synchronization with zero CPU stall. */
                            exec->setNextPassReason("bar");
                            exec->closeActivePass();
                            if (exec->hazard) mglHazardTrackerEndPass(exec->hazard);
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
                    MGLHazardAction act = exec->prepareRenderDrawHazard(
                        op, fb_data, lookup, block_store);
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
                            exec->noteCommonStageBuffers(op, lookup, block_store, false);
                            exec->noteBufferGpuWholeRead(indirect_mtl);
                            if (ibo_mtl) exec->noteBufferGpuWholeRead(ibo_mtl);
                            exec->noteVertexDrawRanges(op, lookup, block_store, 0u, 0u, 1u, 0u);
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
                        : MGLHazardAction{true, false, false, MGL_PASS_COMPUTE, 1, MGL_HZ_SPLIT_NONE};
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
                            exec->noteCommonStageBuffers(op, lookup, block_store, true);
                            exec->noteBufferGpuWholeRead(im);
                            if (prog && (prog->flags & (1u << 16)) != 0u) {
                                exec->clean_cleared.clear();
                            } else if (rb) {
                                const uint32_t tn = rb->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
                                    ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                                for (uint32_t ti = 0u; ti < tn; ++ti) {
                                    if ((rb->texture_slots[ti].flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE) != 0u) {
                                        exec->invalidateCleanForTexture(rb->texture_slots[ti].texture_id);
                                    }
                                }
                            }
                            const uint32_t ucnt = op.usage_count <= MGL_LOWERED_MAX_USAGES
                                ? op.usage_count : MGL_LOWERED_MAX_USAGES;
                            for (uint32_t ui = 0u; ui < ucnt; ++ui) {
                                exec->invalidateCleanForTexture(op.usages[ui].res_id);
                            }
                        }
                    }
                    exec->stats.compute_dispatches++;
                    break;
                }

                case MGL_OP_BLIT_FRAMEBUFFER: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1, MGL_HZ_SPLIT_NONE};
                    if (exec->hooks.blit_framebuffer_cb) {
                        (void)act;
                        exec->setNextPassReason("blit");
                        exec->closeActivePass();
                        if (exec->current_cb && payload_base &&
                            op.payload_offset + sizeof(MGLPayloadBlit) <= payload_size) {
                            const auto* bl = reinterpret_cast<const MGLPayloadBlit*>(
                                payload_base + op.payload_offset);
                            if ((bl->flags & MGL_BLIT_FLAG_DST_DEFAULT) != 0u) {
                                exec->clearInvalidatedForDefaultAspects(bl->mask);
                            } else {
                                const uint32_t cn = bl->color_dst_count <= 8u ? bl->color_dst_count : 8u;
                                for (uint32_t ci = 0u; ci < cn; ++ci) {
                                    exec->clearInvalidatedForTexture(bl->color_dst[ci].tex_id);
                                    exec->invalidateCleanForTexture(bl->color_dst[ci].tex_id);
                                }
                                exec->clearInvalidatedForTexture(bl->depth_dst.tex_id);
                                exec->clearInvalidatedForTexture(bl->stencil_dst.tex_id);
                                exec->invalidateCleanForTexture(bl->depth_dst.tex_id);
                                exec->invalidateCleanForTexture(bl->stencil_dst.tex_id);
                                exec->invalidateCleanForTexture(op.arg1);
                            }
                            const void* src_mtl = nullptr;
                            const void* dst_mtl = nullptr;
                            if (exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                                src_mtl = mglResourceTableGetObject(exec->resources, op.arg0);
                            }
                            if (exec->resources && op.arg1 != MGL_RESOURCE_ID_INVALID) {
                                dst_mtl = mglResourceTableGetObject(exec->resources, op.arg1);
                            }
                            exec->last_cb_signal_val = 0u;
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
                        if ((bl->flags & MGL_BLIT_FLAG_DST_DEFAULT) == 0u) {
                            const uint32_t cn = bl->color_dst_count <= 8u ? bl->color_dst_count : 8u;
                            for (uint32_t ci = 0u; ci < cn; ++ci) {
                                exec->invalidateCleanForTexture(bl->color_dst[ci].tex_id);
                            }
                            exec->invalidateCleanForTexture(bl->depth_dst.tex_id);
                            exec->invalidateCleanForTexture(bl->stencil_dst.tex_id);
                        }
                        exec->invalidateCleanForTexture(op.arg1);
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
                     * render encoder. Only close an open pass on QUERY_BEGIN if
                     * that pass does NOT already have visibilityResultBuffer
                     * attached. On QUERY_END (and consecutive queries), keep
                     * the pass open: slot 0 is reserved as a throwaway sink so
                     * setVisibilityResultMode(Disabled, 0) never clobbers a
                     * live query slot. */
                    if (op.kind == MGL_OP_QUERY_BEGIN &&
                        (op.arg1 == 0x8914u /* GL_SAMPLES_PASSED */ ||
                         op.arg1 == 0x8C2Fu /* GL_ANY_SAMPLES_PASSED */ ||
                         op.arg1 == 0x8D6Au /* GL_ANY_SAMPLES_PASSED_CONSERVATIVE */) &&
                        exec->active_pass_kind == MGL_PASS_RENDER &&
                        !mglRenderActivePassHasVisibility()) {
                        exec->setNextPassReason("qry");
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
                        } else if (exec->last_cb_signal_val > 0u && exec->hooks.bind_fence_ticket) {
                            exec->hooks.bind_fence_ticket(
                                exec->hooks.user, op.timeline_value, exec->last_cb_signal_val);
                        } else {
                            const uint64_t sig_val = exec->hooks.resolve_fence_ticket
                                ? exec->hooks.resolve_fence_ticket(
                                      exec->hooks.user, op.timeline_value, exec->current_cb)
                                : 0u;
                            if (sig_val > 0u) {
                                if (sig_val > exec->last_cb_signal_val) {
                                    exec->last_cb_signal_val = sig_val;
                                }
                            }
                        }
                        exec->stats.timeline_signals++;
                        break;
                    }
                    exec->setNextPassReason("sig");
                    exec->closeActivePass();
                    const uint64_t sig_val = op.timeline_value;
                    bool superseded_by_next_signal = false;
                    if (op_list.count == 1u) {
                        for (uint32_t np = p + 1u; np < packet_count; ++np) {
                            if (exec->hoisted_skip[np]) continue;
                            if (packets[np].kind == MGL_PKT_NOP) continue;
                            if (packets[np].kind == MGL_PKT_SIGNAL &&
                                (packets[np].u.signal.timeline_value & kFenceTicketBit) == 0u &&
                                packets[np].u.signal.timeline_value >= sig_val) {
                                superseded_by_next_signal = true;
                            }
                            break;
                        }
                    }
                    if (!superseded_by_next_signal &&
                        exec->timeline && exec->current_cb &&
                        sig_val > exec->last_cb_signal_val) {
                        mglTimelineEncodeSignal(exec->timeline, exec->current_cb, sig_val);
                        exec->last_cb_signal_val = sig_val;
                    }
                    exec->stats.timeline_signals++;
                    break;
                }

                case MGL_OP_PRESENT: {
                    exec->closeActivePass();
                    if (exec->pending_default_clear_valid) {
                        exec->pending_default_clear.clear_mask &= ~0x0500u;
                        if ((exec->pending_default_clear.clear_mask & 0x4000u) != 0u) {
                            exec->materializePendingDefaultClear(0x4000u);
                        } else {
                            exec->pending_default_clear_valid = false;
                        }
                    }
                    if (exec->hooks.present_drawable && exec->current_cb) {
                        exec->last_cb_signal_val = 0u;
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
