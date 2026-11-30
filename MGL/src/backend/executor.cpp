/* SPDX-License-Identifier: LGPL-3.0-only */
#include "executor.h"

#include <cstring>
#include <new>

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

    void closeActivePass() {
        if (active_pass_kind == MGL_PASS_NONE) return;
        if (hooks.end_pass && active_encoder) {
            hooks.end_pass(hooks.user, active_pass_kind, active_encoder);
        }
        active_encoder = nullptr;
        active_pass_kind = MGL_PASS_NONE;
        mglEncoderShadowReset(&shadow, nullptr);
    }

    void ensurePass(const MGLHazardAction& act,
                    MGLBlockId fbo_blk,
                    const MGLBlockFramebuffer* fb_data,
                    bool has_clear,
                    const MGLPayloadClear* clear_data) {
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
                         const MGLBlockFramebuffer* fb_for_scissor) {
        const void* pso = nullptr;
        if (hooks.resolve_pso_blocks) {
            const auto* prog =
                (lookup && op.sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID)
                    ? static_cast<const MGLBlockProgram*>(
                          lookup(block_store, MGL_BLK_PROGRAM,
                                 op.sv.blk[MGL_BLK_PROGRAM]))
                    : nullptr;
            const auto* vtx =
                (lookup && op.sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID)
                    ? static_cast<const MGLBlockVertexInput*>(
                          lookup(block_store, MGL_BLK_VERTEX_INPUT,
                                 op.sv.blk[MGL_BLK_VERTEX_INPUT]))
                    : nullptr;
            const auto* fb =
                (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                    ? static_cast<const MGLBlockFramebuffer*>(
                          lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                 op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                    : nullptr;
            const auto* bl =
                (lookup && op.sv.blk[MGL_BLK_BLEND] != MGL_BLOCK_ID_INVALID)
                    ? static_cast<const MGLBlockBlend*>(
                          lookup(block_store, MGL_BLK_BLEND,
                                 op.sv.blk[MGL_BLK_BLEND]))
                    : nullptr;
            pso = hooks.resolve_pso_blocks(
                hooks.user, &op.pso_key, prog, vtx, fb, bl, is_mesh_gs);
            if (!pso) return false;
            mglEncoderShadowSetPSO(&shadow, pso);
        } else if (hooks.resolve_pso) {
            pso = hooks.resolve_pso(hooks.user, &op.pso_key, is_mesh_gs);
            if (!pso) return false;
            mglEncoderShadowSetPSO(&shadow, pso);
        } else if (active_encoder != nullptr) {
            return false;
        }
        if (hooks.resolve_ds_block) {
            const auto* ds_blk =
                (lookup && op.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID)
                    ? static_cast<const MGLBlockDepthStencil*>(
                          lookup(block_store, MGL_BLK_DEPTH_STENCIL,
                                 op.sv.blk[MGL_BLK_DEPTH_STENCIL]))
                    : nullptr;
            const void* ds = hooks.resolve_ds_block(hooks.user, &op.ds_key, ds_blk);
            if (ds) mglEncoderShadowSetDepthStencil(&shadow, ds);
        } else if (hooks.resolve_ds) {
            const void* ds = hooks.resolve_ds(hooks.user, &op.ds_key);
            if (ds) mglEncoderShadowSetDepthStencil(&shadow, ds);
        }

        bool upper_left = false;
        const bool gl_order = (fb_for_scissor != nullptr && !fb_for_scissor->is_default_fbo);
        if (lookup && op.sv.blk[MGL_BLK_RASTER] != MGL_BLOCK_ID_INVALID) {
            const auto* r = static_cast<const MGLBlockRaster*>(
                lookup(block_store, MGL_BLK_RASTER, op.sv.blk[MGL_BLK_RASTER]));
            if (r) {
                upper_left = (r->flags & (1u << 7)) != 0u;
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
                }
            }
        }

        if (lookup && op.sv.blk[MGL_BLK_DEPTH_STENCIL] != MGL_BLOCK_ID_INVALID) {
            const auto* ds = static_cast<const MGLBlockDepthStencil*>(
                lookup(block_store, MGL_BLK_DEPTH_STENCIL, op.sv.blk[MGL_BLK_DEPTH_STENCIL]));
            if (ds) {
                mglEncoderShadowSetStencilRef(&shadow, ds->front.ref_value, ds->back.ref_value);
            }
        }

        if (lookup && op.sv.blk[MGL_BLK_BLEND] != MGL_BLOCK_ID_INVALID) {
            const auto* bl = static_cast<const MGLBlockBlend*>(
                lookup(block_store, MGL_BLK_BLEND, op.sv.blk[MGL_BLK_BLEND]));
            if (bl) {
                mglEncoderShadowSetBlendColor(&shadow, bl->blend_color[0], bl->blend_color[1],
                                              bl->blend_color[2], bl->blend_color[3]);
            }
        }

        if (lookup && op.sv.blk[MGL_BLK_VIEWPORT] != MGL_BLOCK_ID_INVALID) {
            const auto* vp = static_cast<const MGLBlockViewport*>(
                lookup(block_store, MGL_BLK_VIEWPORT, op.sv.blk[MGL_BLK_VIEWPORT]));
            if (vp) {
                const bool viewport_from_top = !gl_order;
                const bool scissor_from_top = !gl_order && !upper_left;
                const bool negative_viewport_height = (upper_left != gl_order);
                const uint32_t pass_h = fb_for_scissor ? fb_for_scissor->height : 0u;
                if (vp->viewports[0].width > 0.0 && vp->viewports[0].height > 0.0) {
                    double vx = vp->viewports[0].x;
                    double vy = vp->viewports[0].y;
                    double vw = vp->viewports[0].width;
                    double vh = vp->viewports[0].height;
                    if (viewport_from_top && pass_h > 0u) {
                        double my = static_cast<double>(pass_h) - (vy + vh);
                        vy = my < 0.0 ? 0.0 : my;
                    }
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

        if (resources && lookup && op.sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID) {
            const auto* vi = static_cast<const MGLBlockVertexInput*>(
                lookup(block_store, MGL_BLK_VERTEX_INPUT, op.sv.blk[MGL_BLK_VERTEX_INPUT]));
            if (vi) {
                /* MGL's AIR vertex shaders place VAO attribute buffers at
                 * kMGLVertexAttribBufferBase (16..30) so slots 0..15 stay
                 * available for UBOs, SSBOs, plain uniforms and tables. */
                constexpr uint32_t kV2VertexAttribBufferBase = 16u;
                for (uint32_t i = 0; i < MGL_ABI_MAX_VERTEX_BINDINGS; ++i) {
                    if (kV2VertexAttribBufferBase + i >= MGL_SHADOW_MAX_BUFFERS) break;
                    if (vi->bindings[i].buffer_id != MGL_RESOURCE_ID_INVALID) {
                        const MGLBackendResource* r =
                            mglResourceTableGetConst(resources, vi->bindings[i].buffer_id);
                        if (r && r->mtl_object) {
                            mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                                      kV2VertexAttribBufferBase + i,
                                                      r->mtl_object, vi->bindings[i].offset);
                        }
                    }
                }
            }
        }

        if (resources && lookup && op.sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID) {
            const auto* rb = static_cast<const MGLBlockResources*>(
                lookup(block_store, MGL_BLK_RESOURCES, op.sv.blk[MGL_BLK_RESOURCES]));
            if (rb) {
                const uint32_t tcount = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
                    ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
                for (uint32_t i = 0; i < tcount; ++i) {
                    const MGLTextureBindingSlot& ts = rb->texture_slots[i];
                    const MGLShadowStage stg = (ts.stage == 0u)
                        ? MGL_SHADOW_STAGE_VERTEX : MGL_SHADOW_STAGE_FRAGMENT;
                    if (ts.texture_id != MGL_RESOURCE_ID_INVALID) {
                        const MGLBackendResource* tr =
                            mglResourceTableGetConst(resources, ts.texture_id);
                        if (tr && tr->mtl_object) {
                            mglEncoderShadowSetTexture(&shadow, stg, ts.metal_slot, tr->mtl_object);
                        }
                    }
                    if (ts.sampler_id != MGL_RESOURCE_ID_INVALID) {
                        const MGLBackendResource* sr =
                            mglResourceTableGetConst(resources, ts.sampler_id);
                        if (sr && sr->mtl_object) {
                            mglEncoderShadowSetSampler(&shadow, stg, ts.metal_slot, sr->mtl_object);
                        }
                    }
                }
                const uint32_t bcount = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
                    ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
                for (uint32_t i = 0; i < bcount; ++i) {
                    const MGLBufferBindingSlot& bs = rb->buffer_slots[i];
                    const MGLShadowStage stg = (bs.stage == 1u)
                        ? MGL_SHADOW_STAGE_FRAGMENT : MGL_SHADOW_STAGE_VERTEX;
                    if (bs.buffer_id != MGL_RESOURCE_ID_INVALID) {
                        const MGLBackendResource* br =
                            mglResourceTableGetConst(resources, bs.buffer_id);
                        if (br && br->mtl_object) {
                            mglEncoderShadowSetBuffer(&shadow, stg, bs.metal_slot,
                                                      br->mtl_object, bs.offset);
                        }
                    }
                }
            }
        }

        if (resources && lookup && op.sv.blk[MGL_BLK_UNIFORMS] != MGL_BLOCK_ID_INVALID) {
            const auto* uni = static_cast<const MGLBlockUniforms*>(
                lookup(block_store, MGL_BLK_UNIFORMS, op.sv.blk[MGL_BLK_UNIFORMS]));
            if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID) {
                const MGLBackendResource* ur =
                    mglResourceTableGetConst(resources, uni->arena_buffer_id);
                if (ur && ur->mtl_object) {
                    constexpr uint32_t kV2UniformArenaSlot = MGL_SHADOW_MAX_BUFFERS - 1u;
                    if (uni->vs_size > 0u) {
                        mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_VERTEX,
                                                  kV2UniformArenaSlot, ur->mtl_object,
                                                  uni->vs_offset);
                    }
                    if (uni->fs_size > 0u) {
                        mglEncoderShadowSetBuffer(&shadow, MGL_SHADOW_STAGE_FRAGMENT,
                                                  kV2UniformArenaSlot, ur->mtl_object,
                                                  uni->fs_offset);
                    }
                }
            }
        }
        return true;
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
                    const MGLBlockFramebuffer* fb_data =
                        (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                            ? static_cast<const MGLBlockFramebuffer*>(
                                  lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                         op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                            : nullptr;
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data,
                                     clr != nullptr, clr);
                    break;
                }

                case MGL_OP_RENDER_DRAW: {
                    const MGLBlockFramebuffer* fb_data =
                        (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                            ? static_cast<const MGLBlockFramebuffer*>(
                                  lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                         op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                            : nullptr;
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, false, nullptr);
                    if (!exec->bindRenderState(op, lookup, block_store, false, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    mglEncoderShadowDrawPrimitives(&exec->shadow,
                                                   glPrimToMtl(op.prim_mode),
                                                   op.arg0, op.arg1,
                                                   static_cast<uint32_t>(op.arg2 > 0 ? op.arg2 : 1),
                                                   op.arg3);
                    exec->stats.draws_issued++;
                    break;
                }

                case MGL_OP_RENDER_DRAW_INDEXED: {
                    const MGLBlockFramebuffer* fb_data =
                        (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                            ? static_cast<const MGLBlockFramebuffer*>(
                                  lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                         op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                            : nullptr;
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, false, nullptr);
                    if (!exec->bindRenderState(op, lookup, block_store, false, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    const void* ibo_mtl = nullptr;
                    if (exec->resources && lookup &&
                        op.sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID) {
                        const auto* vi = static_cast<const MGLBlockVertexInput*>(
                            lookup(block_store, MGL_BLK_VERTEX_INPUT,
                                   op.sv.blk[MGL_BLK_VERTEX_INPUT]));
                        if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                            const MGLBackendResource* r =
                                mglResourceTableGetConst(exec->resources, vi->element_buffer_id);
                            if (r) ibo_mtl = r->mtl_object;
                        }
                    }
                    if (!ibo_mtl) {
                        exec->stats.draw_skipped_missing_ibo++;
                        break;
                    }
                    mglEncoderShadowDrawIndexedPrimitives(&exec->shadow,
                                                          glPrimToMtl(op.prim_mode),
                                                          op.arg0,
                                                          flagsToMtlIndexType(op.flags),
                                                          ibo_mtl,
                                                          op.arg3,
                                                          op.arg1 > 0 ? op.arg1 : 1u,
                                                          op.arg2,
                                                          0u);
                    exec->stats.draws_issued++;
                    break;
                }

                case MGL_OP_RENDER_MULTI_DRAW_INDEXED: {
                    /* Sodium hot path: single packet, single state bind, tight draw loop. */
                    const MGLBlockFramebuffer* fb_data =
                        (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                            ? static_cast<const MGLBlockFramebuffer*>(
                                  lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                         op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                            : nullptr;
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, false, nullptr);
                    if (!exec->bindRenderState(op, lookup, block_store, false, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    const void* ibo_mtl = nullptr;
                    if (exec->resources && lookup &&
                        op.sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID) {
                        const auto* vi = static_cast<const MGLBlockVertexInput*>(
                            lookup(block_store, MGL_BLK_VERTEX_INPUT,
                                   op.sv.blk[MGL_BLK_VERTEX_INPUT]));
                        if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                            const MGLBackendResource* r =
                                mglResourceTableGetConst(exec->resources, vi->element_buffer_id);
                            if (r) ibo_mtl = r->mtl_object;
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
                    if (payload_base &&
                        op.payload_offset + draw_count * sizeof(MGLPayloadMultiDrawIndexed) <= payload_size) {
                        const auto* items = reinterpret_cast<const MGLPayloadMultiDrawIndexed*>(
                            payload_base + op.payload_offset);
                        for (uint32_t d = 0; d < draw_count; ++d) {
                            if (items[d].count == 0) continue;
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
                    exec->stats.multi_draw_batches++;
                    break;
                }

                case MGL_OP_RENDER_MESH_GS: {
                    /* Single-path Metal Mesh Shader GS lowering. */
                    const MGLBlockFramebuffer* fb_data =
                        (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                            ? static_cast<const MGLBlockFramebuffer*>(
                                  lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                         op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                            : nullptr;
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, false, nullptr);
                    if (!exec->bindRenderState(op, lookup, block_store, true, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    const uint32_t prim_count = op.arg1 > 0 ? op.arg1 : 1u;
                    const uint32_t grid_x = (prim_count + 31u) / 32u;
                    mglEncoderShadowDrawMeshThreadgroups(&exec->shadow,
                                                         grid_x, 1u, 1u,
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
                            exec->hooks.dispatch_compute_blocks(
                                exec->hooks.user, exec->active_encoder, prog, rb,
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
                        const MGLBackendResource* src_r =
                            mglResourceTableGetConst(exec->resources, cp->src);
                        const MGLBackendResource* dst_r =
                            mglResourceTableGetConst(exec->resources, cp->dst);
                        if (src_r && dst_r && src_r->mtl_object && dst_r->mtl_object && cp->size > 0u) {
                            exec->hooks.blit_copy_buffer(exec->hooks.user, exec->active_encoder,
                                                         src_r->mtl_object, cp->src_offset,
                                                         dst_r->mtl_object, cp->dst_offset,
                                                         cp->size);
                        }
                    }
                    exec->stats.blit_copies++;
                    break;
                }

                case MGL_OP_RENDER_MULTI_DRAW: {
                    const MGLBlockFramebuffer* fb_data =
                        (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                            ? static_cast<const MGLBlockFramebuffer*>(
                                  lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                         op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                            : nullptr;
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, false, nullptr);
                    if (!exec->bindRenderState(op, lookup, block_store, false, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    const uint32_t draw_count = op.arg0;
                    const uint32_t base_instance = op.arg1;
                    const uint32_t prim = glPrimToMtl(op.prim_mode);
                    if (payload_base &&
                        op.payload_offset + draw_count * sizeof(MGLPayloadMultiDraw) <= payload_size) {
                        const auto* items = reinterpret_cast<const MGLPayloadMultiDraw*>(
                            payload_base + op.payload_offset);
                        for (uint32_t d = 0; d < draw_count; ++d) {
                            if (items[d].count == 0) continue;
                            mglEncoderShadowDrawPrimitives(&exec->shadow,
                                                           prim,
                                                           items[d].first,
                                                           items[d].count,
                                                           1u,
                                                           base_instance);
                            exec->stats.draws_issued++;
                        }
                    }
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
                        const MGLBackendResource* src_r =
                            mglResourceTableGetConst(exec->resources, ut->src_ring_buf);
                        const MGLBackendResource* dst_r =
                            mglResourceTableGetConst(exec->resources, ut->dst_tex);
                        if (src_r && dst_r && src_r->mtl_object && dst_r->mtl_object &&
                            ut->width > 0u && ut->height > 0u && ut->depth > 0u) {
                            exec->hooks.blit_update_texture(
                                exec->hooks.user, exec->active_encoder,
                                src_r->mtl_object, ut->src_offset,
                                ut->bytes_per_row, ut->bytes_per_image,
                                dst_r->mtl_object, ut->level, ut->slice,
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
                        const MGLBackendResource* tr =
                            mglResourceTableGetConst(exec->resources, op.arg0);
                        if (tr && tr->mtl_object) {
                            exec->hooks.blit_generate_mipmaps(
                                exec->hooks.user, exec->active_encoder, tr->mtl_object);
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
                        if (exec->hooks.emit_barrier && exec->active_encoder) {
                            exec->hooks.emit_barrier(exec->hooks.user, exec->active_pass_kind,
                                                     exec->active_encoder,
                                                     act.need_memory_barrier_buffers,
                                                     act.need_memory_barrier_textures);
                        }
                    }
                    break;
                }

                case MGL_OP_RENDER_DRAW_INDIRECT: {
                    const MGLBlockFramebuffer* fb_data =
                        (lookup && op.sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID)
                            ? static_cast<const MGLBlockFramebuffer*>(
                                  lookup(block_store, MGL_BLK_FRAMEBUFFER,
                                         op.sv.blk[MGL_BLK_FRAMEBUFFER]))
                            : nullptr;
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{false, false, false, MGL_PASS_RENDER, 1};
                    exec->ensurePass(act, op.sv.blk[MGL_BLK_FRAMEBUFFER], fb_data, false, nullptr);
                    if (!exec->bindRenderState(op, lookup, block_store, false, fb_data)) {
                        exec->stats.draw_skipped_missing_pso++;
                        break;
                    }
                    const void* indirect_mtl = nullptr;
                    if (exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                        const MGLBackendResource* ir =
                            mglResourceTableGetConst(exec->resources, op.arg0);
                        if (ir) indirect_mtl = ir->mtl_object;
                    }
                    if (!indirect_mtl) {
                        exec->stats.draw_skipped_missing_indirect++;
                        break;
                    }
                    if (op.arg2 != 0) {
                        const void* ibo_mtl = nullptr;
                        if (exec->resources && lookup &&
                            op.sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID) {
                            const auto* vi = static_cast<const MGLBlockVertexInput*>(
                                lookup(block_store, MGL_BLK_VERTEX_INPUT,
                                       op.sv.blk[MGL_BLK_VERTEX_INPUT]));
                            if (vi && vi->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
                                const MGLBackendResource* r =
                                    mglResourceTableGetConst(exec->resources, vi->element_buffer_id);
                                if (r) ibo_mtl = r->mtl_object;
                            }
                        }
                        if (!ibo_mtl) {
                            exec->stats.draw_skipped_missing_ibo++;
                            break;
                        }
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
                    break;
                }

                case MGL_OP_COMPUTE_DISPATCH_INDIRECT: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_COMPUTE, 1};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->active_encoder && exec->hooks.dispatch_compute_indirect &&
                        exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                        const MGLBackendResource* ir =
                            mglResourceTableGetConst(exec->resources, op.arg0);
                        if (ir && ir->mtl_object) {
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
                            exec->hooks.dispatch_compute_indirect(
                                exec->hooks.user, exec->active_encoder,
                                prog, rb, ir->mtl_object, op.arg1);
                        }
                    }
                    exec->stats.compute_dispatches++;
                    break;
                }

                case MGL_OP_BLIT_FRAMEBUFFER: {
                    MGLHazardAction act = exec->hazard
                        ? mglHazardTrackerPrepareOp(exec->hazard, &op)
                        : MGLHazardAction{true, false, false, MGL_PASS_BLIT, 1};
                    exec->ensurePass(act, MGL_BLOCK_ID_INVALID, nullptr, false, nullptr);
                    if (exec->hooks.blit_framebuffer && exec->active_encoder &&
                        payload_base &&
                        op.payload_offset + sizeof(MGLPayloadBlit) <= payload_size) {
                        const auto* bl = reinterpret_cast<const MGLPayloadBlit*>(
                            payload_base + op.payload_offset);
                        const void* src_mtl = nullptr;
                        const void* dst_mtl = nullptr;
                        if (exec->resources && op.arg0 != MGL_RESOURCE_ID_INVALID) {
                            const MGLBackendResource* sr =
                                mglResourceTableGetConst(exec->resources, op.arg0);
                            if (sr) src_mtl = sr->mtl_object;
                        }
                        if (exec->resources && op.arg1 != MGL_RESOURCE_ID_INVALID) {
                            const MGLBackendResource* dr =
                                mglResourceTableGetConst(exec->resources, op.arg1);
                            if (dr) dst_mtl = dr->mtl_object;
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
                    if (exec->hooks.query_control) {
                        exec->hooks.query_control(exec->hooks.user, op.kind,
                                                  exec->current_cb, exec->active_encoder,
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
                    exec->closeActivePass();
                    if (exec->timeline && exec->current_cb) {
                        mglTimelineEncodeSignal(exec->timeline, exec->current_cb,
                                                op.timeline_value);
                    }
                    if (exec->memory_pool) {
                        mglMemoryPoolMarkRingFence(exec->memory_pool, op.timeline_value);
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
