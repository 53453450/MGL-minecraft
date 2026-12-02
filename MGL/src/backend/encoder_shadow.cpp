/* SPDX-License-Identifier: LGPL-3.0-only */
#include "encoder_shadow.h"

#include <cstring>

#ifndef MGL_ENCODER_SHADOW_DRY_RUN
#include <Metal/Metal.hpp>

namespace {

inline MTL::RenderCommandEncoder* asEncoder(void* p) {
    return static_cast<MTL::RenderCommandEncoder*>(p);
}

}  // namespace
#endif

void mglEncoderShadowReset(MGLEncoderShadow* shadow, void* mtl_render_encoder) {
    if (!shadow) return;
    MGLShadowStats saved_stats = shadow->stats;
    std::memset(shadow, 0, sizeof(*shadow));
    shadow->encoder = mtl_render_encoder;
    shadow->stats = saved_stats;
}

bool mglEncoderShadowSetPSO(MGLEncoderShadow* shadow, const void* mtl_pso) {
    if (!shadow || !mtl_pso) return false;
    if (shadow->pso == mtl_pso) {
        shadow->stats.pso_skipped++;
        return false;
    }
    shadow->pso = mtl_pso;
    shadow->stats.pso_set++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->setRenderPipelineState(
            static_cast<const MTL::RenderPipelineState*>(mtl_pso));
    }
#endif
    return true;
}

bool mglEncoderShadowSetDepthStencil(MGLEncoderShadow* shadow, const void* mtl_ds) {
    if (!shadow) return false;
    if (shadow->depth_stencil == mtl_ds) {
        shadow->stats.ds_skipped++;
        return false;
    }
    shadow->depth_stencil = mtl_ds;
    shadow->stats.ds_set++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->setDepthStencilState(
            static_cast<const MTL::DepthStencilState*>(mtl_ds));
    }
#endif
    return true;
}

bool mglEncoderShadowSetRaster(MGLEncoderShadow* shadow,
                               uint32_t cull_mode,
                               uint32_t front_winding,
                               uint32_t fill_mode,
                               uint32_t depth_clip_mode) {
    if (!shadow) return false;
    bool changed = false;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    auto* enc = asEncoder(shadow->encoder);
#endif

    if (!shadow->raster_valid || shadow->cull_mode != cull_mode) {
        shadow->cull_mode = cull_mode;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
        if (enc) enc->setCullMode(static_cast<MTL::CullMode>(cull_mode));
#endif
        changed = true;
    }
    if (!shadow->raster_valid || shadow->front_winding != front_winding) {
        shadow->front_winding = front_winding;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
        if (enc) enc->setFrontFacingWinding(static_cast<MTL::Winding>(front_winding));
#endif
        changed = true;
    }
    if (!shadow->raster_valid || shadow->fill_mode != fill_mode) {
        shadow->fill_mode = fill_mode;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
        if (enc) enc->setTriangleFillMode(static_cast<MTL::TriangleFillMode>(fill_mode));
#endif
        changed = true;
    }
    if (!shadow->raster_valid || shadow->depth_clip_mode != depth_clip_mode) {
        shadow->depth_clip_mode = depth_clip_mode;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
        if (enc) enc->setDepthClipMode(static_cast<MTL::DepthClipMode>(depth_clip_mode));
#endif
        changed = true;
    }
    shadow->raster_valid = true;
    return changed;
}

bool mglEncoderShadowSetDepthBias(MGLEncoderShadow* shadow,
                                  float bias,
                                  float slope_scale,
                                  float clamp) {
    if (!shadow) return false;
    if (shadow->depth_bias_valid &&
        shadow->depth_bias == bias &&
        shadow->depth_slope_scale == slope_scale &&
        shadow->depth_clamp == clamp) {
        return false;
    }
    shadow->depth_bias = bias;
    shadow->depth_slope_scale = slope_scale;
    shadow->depth_clamp = clamp;
    shadow->depth_bias_valid = true;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->setDepthBias(bias, slope_scale, clamp);
    }
#endif
    return true;
}

bool mglEncoderShadowSetStencilRef(MGLEncoderShadow* shadow,
                                   uint32_t front_ref,
                                   uint32_t back_ref) {
    if (!shadow) return false;
    if (shadow->stencil_ref_valid &&
        shadow->stencil_ref_front == front_ref &&
        shadow->stencil_ref_back == back_ref) {
        return false;
    }
    shadow->stencil_ref_front = front_ref;
    shadow->stencil_ref_back = back_ref;
    shadow->stencil_ref_valid = true;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->setStencilReferenceValues(front_ref, back_ref);
    }
#endif
    return true;
}

bool mglEncoderShadowSetBlendColor(MGLEncoderShadow* shadow,
                                   float r, float g, float b, float a) {
    if (!shadow) return false;
    if (shadow->blend_color_valid &&
        shadow->blend_color[0] == r &&
        shadow->blend_color[1] == g &&
        shadow->blend_color[2] == b &&
        shadow->blend_color[3] == a) {
        return false;
    }
    shadow->blend_color[0] = r;
    shadow->blend_color[1] = g;
    shadow->blend_color[2] = b;
    shadow->blend_color[3] = a;
    shadow->blend_color_valid = true;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->setBlendColor(r, g, b, a);
    }
#endif
    return true;
}

bool mglEncoderShadowSetViewport(MGLEncoderShadow* shadow,
                                 double x, double y, double w, double h,
                                 double znear, double zfar) {
    if (!shadow) return false;
    if (shadow->viewport_valid &&
        shadow->vp_x == x && shadow->vp_y == y &&
        shadow->vp_w == w && shadow->vp_h == h &&
        shadow->vp_znear == znear && shadow->vp_zfar == zfar) {
        return false;
    }
    shadow->vp_x = x;
    shadow->vp_y = y;
    shadow->vp_w = w;
    shadow->vp_h = h;
    shadow->vp_znear = znear;
    shadow->vp_zfar = zfar;
    shadow->viewport_valid = true;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        MTL::Viewport vp{x, y, w, h, znear, zfar};
        enc->setViewport(vp);
    }
#endif
    return true;
}

bool mglEncoderShadowSetViewports(MGLEncoderShadow* shadow,
                                  const double* xyzwh_near_far,
                                  uint32_t count) {
    if (!shadow || !xyzwh_near_far || count == 0u) return false;
    shadow->viewport_valid = false;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        MTL::Viewport vps[16];
        if (count > 16u) count = 16u;
        for (uint32_t i = 0; i < count; ++i) {
            const double *s = xyzwh_near_far + i * 6u;
            vps[i] = {s[0], s[1], s[2], s[3], s[4], s[5]};
        }
        enc->setViewports(vps, count);
    }
#else
    (void)count;
#endif
    return true;
}

bool mglEncoderShadowSetScissor(MGLEncoderShadow* shadow,
                                uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (!shadow) return false;
    if (shadow->scissor_valid &&
        shadow->sc_x == x && shadow->sc_y == y &&
        shadow->sc_w == w && shadow->sc_h == h) {
        return false;
    }
    shadow->sc_x = x;
    shadow->sc_y = y;
    shadow->sc_w = w;
    shadow->sc_h = h;
    shadow->scissor_valid = true;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        MTL::ScissorRect rc{x, y, w, h};
        enc->setScissorRect(rc);
    }
#endif
    return true;
}

bool mglEncoderShadowSetBuffer(MGLEncoderShadow* shadow,
                               MGLShadowStage stage,
                               uint32_t slot,
                               const void* mtl_buffer,
                               uint64_t offset) {
    if (!shadow || stage >= MGL_SHADOW_STAGE_COUNT || slot >= MGL_SHADOW_MAX_BUFFERS) {
        return false;
    }
    MGLShadowBufferSlot* cur = &shadow->buffers[stage][slot];
    if (cur->valid && !cur->is_bytes && cur->buffer == mtl_buffer && cur->offset == offset) {
        shadow->stats.buffer_skipped++;
        return false;
    }
    const bool same_buf = cur->valid && !cur->is_bytes && cur->buffer == mtl_buffer && mtl_buffer != nullptr;
    (void)same_buf;
    cur->buffer = mtl_buffer;
    cur->offset = offset;
    cur->bytes_hash = 0u;
    cur->valid = true;
    cur->is_bytes = false;
    shadow->stats.buffer_set++;

#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        const auto* buf = static_cast<const MTL::Buffer*>(mtl_buffer);
        switch (stage) {
            case MGL_SHADOW_STAGE_VERTEX:
                if (same_buf) enc->setVertexBufferOffset(offset, slot);
                else enc->setVertexBuffer(buf, offset, slot);
                break;
            case MGL_SHADOW_STAGE_FRAGMENT:
                if (same_buf) enc->setFragmentBufferOffset(offset, slot);
                else enc->setFragmentBuffer(buf, offset, slot);
                break;
            case MGL_SHADOW_STAGE_OBJECT:
                if (same_buf) enc->setObjectBufferOffset(offset, slot);
                else enc->setObjectBuffer(buf, offset, slot);
                break;
            case MGL_SHADOW_STAGE_MESH:
                if (same_buf) enc->setMeshBufferOffset(offset, slot);
                else enc->setMeshBuffer(buf, offset, slot);
                break;
            default:
                break;
        }
    }
#endif
    return true;
}

static inline uint64_t shadowHashBytes(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h1 = 0x9e3779b97f4a7c15ull ^ (uint64_t)len;
    uint64_t h2 = 0xbf58476d1ce4e5b9ull + (uint64_t)len;
    uint64_t h3 = 0x94d049bb133111ebull ^ ((uint64_t)len << 17);
    uint64_t h4 = 0xff51afd7ed558ccdull;
    size_t i = 0;
    for (; i + 32u <= len; i += 32u) {
        uint64_t w1, w2, w3, w4;
        std::memcpy(&w1, p + i, sizeof(w1));
        std::memcpy(&w2, p + i + 8u, sizeof(w2));
        std::memcpy(&w3, p + i + 16u, sizeof(w3));
        std::memcpy(&w4, p + i + 24u, sizeof(w4));
        h1 ^= w1 * 0xbf58476d1ce4e5b9ull;
        h1 = ((h1 << 31) | (h1 >> 33)) * 0x94d049bb133111ebull;
        h2 ^= w2 * 0x94d049bb133111ebull;
        h2 = ((h2 << 27) | (h2 >> 37)) * 0xbf58476d1ce4e5b9ull;
        h3 ^= w3 * 0xff51afd7ed558ccdull;
        h3 = ((h3 << 29) | (h3 >> 35)) * 0xc4ceb9fe1a85ec53ull;
        h4 ^= w4 * 0xc4ceb9fe1a85ec53ull;
        h4 = ((h4 << 33) | (h4 >> 31)) * 0xff51afd7ed558ccdull;
    }
    for (; i + 8u <= len; i += 8u) {
        uint64_t w;
        std::memcpy(&w, p + i, sizeof(w));
        h1 ^= w * 0xbf58476d1ce4e5b9ull;
        h1 = ((h1 << 31) | (h1 >> 33)) * 0x94d049bb133111ebull;
    }
    for (; i < len; ++i) {
        h1 ^= p[i];
        h1 *= 1099511628211ull;
    }
    uint64_t h = (h1 ^ (h2 * 0xff51afd7ed558ccdull)) ^
                 ((h3 * 0xc4ceb9fe1a85ec53ull) ^ (h4 >> 17));
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h;
}

bool mglEncoderShadowSetBytes(MGLEncoderShadow* shadow,
                              MGLShadowStage stage,
                              uint32_t slot,
                              const void* bytes,
                              size_t length) {
    if (!shadow || !bytes || length == 0u ||
        stage >= MGL_SHADOW_STAGE_COUNT || slot >= MGL_SHADOW_MAX_BUFFERS) {
        return false;
    }
    const uint64_t h = shadowHashBytes(bytes, length);
    MGLShadowBufferSlot* cur = &shadow->buffers[stage][slot];
    if (cur->valid && cur->is_bytes && cur->offset == length && cur->bytes_hash == h) {
        shadow->stats.buffer_skipped++;
        return false;
    }
    cur->buffer = nullptr;
    cur->offset = length;
    cur->bytes_hash = h;
    cur->valid = true;
    cur->is_bytes = true;
    shadow->stats.buffer_set++;

#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        switch (stage) {
            case MGL_SHADOW_STAGE_VERTEX:
                enc->setVertexBytes(bytes, static_cast<NS::UInteger>(length), slot);
                break;
            case MGL_SHADOW_STAGE_FRAGMENT:
                enc->setFragmentBytes(bytes, static_cast<NS::UInteger>(length), slot);
                break;
            case MGL_SHADOW_STAGE_OBJECT:
                enc->setObjectBytes(bytes, static_cast<NS::UInteger>(length), slot);
                break;
            case MGL_SHADOW_STAGE_MESH:
                enc->setMeshBytes(bytes, static_cast<NS::UInteger>(length), slot);
                break;
            default:
                break;
        }
    }
#endif
    return true;
}

bool mglEncoderShadowSetTexture(MGLEncoderShadow* shadow,
                                MGLShadowStage stage,
                                uint32_t slot,
                                const void* mtl_texture) {
    if (!shadow || stage >= MGL_SHADOW_STAGE_COUNT || slot >= MGL_SHADOW_MAX_TEXTURES) {
        return false;
    }
    if (shadow->texture_valid[stage][slot] && shadow->textures[stage][slot] == mtl_texture) {
        shadow->stats.texture_skipped++;
        return false;
    }
    shadow->textures[stage][slot] = mtl_texture;
    shadow->texture_valid[stage][slot] = true;
    shadow->stats.texture_set++;

#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        const auto* tex = static_cast<const MTL::Texture*>(mtl_texture);
        switch (stage) {
            case MGL_SHADOW_STAGE_VERTEX:
                enc->setVertexTexture(tex, slot);
                break;
            case MGL_SHADOW_STAGE_FRAGMENT:
                enc->setFragmentTexture(tex, slot);
                break;
            case MGL_SHADOW_STAGE_OBJECT:
                enc->setObjectTexture(tex, slot);
                break;
            case MGL_SHADOW_STAGE_MESH:
                enc->setMeshTexture(tex, slot);
                break;
            default:
                break;
        }
    }
#endif
    return true;
}

bool mglEncoderShadowSetSampler(MGLEncoderShadow* shadow,
                                MGLShadowStage stage,
                                uint32_t slot,
                                const void* mtl_sampler) {
    if (!shadow || stage >= MGL_SHADOW_STAGE_COUNT || slot >= MGL_SHADOW_MAX_SAMPLERS) {
        return false;
    }
    if (shadow->sampler_valid[stage][slot] && shadow->samplers[stage][slot] == mtl_sampler) {
        shadow->stats.sampler_skipped++;
        return false;
    }
    shadow->samplers[stage][slot] = mtl_sampler;
    shadow->sampler_valid[stage][slot] = true;
    shadow->stats.sampler_set++;

#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        const auto* samp = static_cast<const MTL::SamplerState*>(mtl_sampler);
        switch (stage) {
            case MGL_SHADOW_STAGE_VERTEX:
                enc->setVertexSamplerState(samp, slot);
                break;
            case MGL_SHADOW_STAGE_FRAGMENT:
                enc->setFragmentSamplerState(samp, slot);
                break;
            case MGL_SHADOW_STAGE_OBJECT:
                enc->setObjectSamplerState(samp, slot);
                break;
            case MGL_SHADOW_STAGE_MESH:
                enc->setMeshSamplerState(samp, slot);
                break;
            default:
                break;
        }
    }
#endif
    return true;
}

void mglEncoderShadowDrawPrimitives(MGLEncoderShadow* shadow,
                                    uint32_t mtl_primitive_type,
                                    uint32_t vertex_start,
                                    uint32_t vertex_count,
                                    uint32_t instance_count,
                                    uint32_t base_instance) {
    if (!shadow || vertex_count == 0u || instance_count == 0u) return;
    if (shadow->encoder && !shadow->pso) {
        shadow->stats.draw_skipped_missing_pso++;
        return;
    }
    shadow->stats.draw_calls++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->drawPrimitives(static_cast<MTL::PrimitiveType>(mtl_primitive_type),
                            vertex_start, vertex_count,
                            instance_count, base_instance);
    }
#else
    (void)mtl_primitive_type;
    (void)vertex_start;
    (void)vertex_count;
    (void)instance_count;
    (void)base_instance;
#endif
}

void mglEncoderShadowDrawIndexedPrimitives(MGLEncoderShadow* shadow,
                                           uint32_t mtl_primitive_type,
                                           uint32_t index_count,
                                           uint32_t mtl_index_type,
                                           const void* mtl_index_buffer,
                                           uint64_t index_buffer_offset,
                                           uint32_t instance_count,
                                           int32_t base_vertex,
                                           uint32_t base_instance) {
    if (!shadow || index_count == 0u || instance_count == 0u) return;
    if (shadow->encoder && !shadow->pso) {
        shadow->stats.draw_skipped_missing_pso++;
        return;
    }
    if (!mtl_index_buffer) {
        shadow->stats.draw_skipped_missing_ibo++;
        return;
    }
    shadow->stats.draw_calls++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->drawIndexedPrimitives(
            static_cast<MTL::PrimitiveType>(mtl_primitive_type),
            index_count,
            static_cast<MTL::IndexType>(mtl_index_type),
            static_cast<const MTL::Buffer*>(mtl_index_buffer),
            index_buffer_offset,
            instance_count,
            base_vertex,
            base_instance);
    }
#else
    (void)mtl_primitive_type;
    (void)index_count;
    (void)mtl_index_type;
    (void)mtl_index_buffer;
    (void)index_buffer_offset;
    (void)instance_count;
    (void)base_vertex;
    (void)base_instance;
#endif
}

void mglEncoderShadowDrawMeshThreadgroups(MGLEncoderShadow* shadow,
                                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                          uint32_t obj_tg_x, uint32_t obj_tg_y, uint32_t obj_tg_z,
                                          uint32_t mesh_tg_x, uint32_t mesh_tg_y, uint32_t mesh_tg_z) {
    if (!shadow) return;
    if (shadow->encoder && !shadow->pso) {
        shadow->stats.draw_skipped_missing_pso++;
        return;
    }
    shadow->stats.mesh_draw_calls++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->drawMeshThreadgroups(
            MTL::Size::Make(grid_x, grid_y, grid_z),
            MTL::Size::Make(obj_tg_x, obj_tg_y, obj_tg_z),
            MTL::Size::Make(mesh_tg_x, mesh_tg_y, mesh_tg_z));
    }
#else
    (void)grid_x; (void)grid_y; (void)grid_z;
    (void)obj_tg_x; (void)obj_tg_y; (void)obj_tg_z;
    (void)mesh_tg_x; (void)mesh_tg_y; (void)mesh_tg_z;
#endif
}

void mglEncoderShadowRawDrawMeshThreadgroups(void* mtl_render_encoder,
                                             uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                             uint32_t obj_tg_x, uint32_t mesh_tg_x) {
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(mtl_render_encoder)) {
        enc->drawMeshThreadgroups(
            MTL::Size::Make(grid_x, grid_y, grid_z),
            MTL::Size::Make(obj_tg_x, 1u, 1u),
            MTL::Size::Make(mesh_tg_x, 1u, 1u));
    }
#else
    (void)mtl_render_encoder;
    (void)grid_x; (void)grid_y; (void)grid_z;
    (void)obj_tg_x; (void)mesh_tg_x;
#endif
}

void mglEncoderShadowDrawPrimitivesIndirect(MGLEncoderShadow* shadow,
                                            uint32_t mtl_primitive_type,
                                            const void* mtl_indirect_buffer,
                                            uint64_t indirect_buffer_offset) {
    if (!shadow) return;
    if (shadow->encoder && !shadow->pso) {
        shadow->stats.draw_skipped_missing_pso++;
        return;
    }
    if (!mtl_indirect_buffer) {
        shadow->stats.draw_skipped_missing_indirect++;
        return;
    }
    shadow->stats.draw_calls++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->drawPrimitives(static_cast<MTL::PrimitiveType>(mtl_primitive_type),
                            static_cast<const MTL::Buffer*>(mtl_indirect_buffer),
                            static_cast<NS::UInteger>(indirect_buffer_offset));
    }
#else
    (void)mtl_primitive_type;
    (void)mtl_indirect_buffer;
    (void)indirect_buffer_offset;
#endif
}

void mglEncoderShadowDrawIndexedPrimitivesIndirect(MGLEncoderShadow* shadow,
                                                   uint32_t mtl_primitive_type,
                                                   uint32_t mtl_index_type,
                                                   const void* mtl_index_buffer,
                                                   uint64_t index_buffer_offset,
                                                   const void* mtl_indirect_buffer,
                                                   uint64_t indirect_buffer_offset) {
    if (!shadow) return;
    if (shadow->encoder && !shadow->pso) {
        shadow->stats.draw_skipped_missing_pso++;
        return;
    }
    if (!mtl_index_buffer) {
        shadow->stats.draw_skipped_missing_ibo++;
        return;
    }
    if (!mtl_indirect_buffer) {
        shadow->stats.draw_skipped_missing_indirect++;
        return;
    }
    shadow->stats.draw_calls++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->drawIndexedPrimitives(
            static_cast<MTL::PrimitiveType>(mtl_primitive_type),
            static_cast<MTL::IndexType>(mtl_index_type),
            static_cast<const MTL::Buffer*>(mtl_index_buffer),
            static_cast<NS::UInteger>(index_buffer_offset),
            static_cast<const MTL::Buffer*>(mtl_indirect_buffer),
            static_cast<NS::UInteger>(indirect_buffer_offset));
    }
#else
    (void)mtl_primitive_type;
    (void)mtl_index_type;
    (void)mtl_index_buffer;
    (void)index_buffer_offset;
    (void)mtl_indirect_buffer;
    (void)indirect_buffer_offset;
#endif
}

void mglEncoderShadowSetTessellationFactorBuffer(MGLEncoderShadow* shadow,
                                                 const void* mtl_factor_buffer,
                                                 uint64_t offset,
                                                 uint64_t instance_stride) {
    if (!shadow || !mtl_factor_buffer) return;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->setTessellationFactorBuffer(
            static_cast<const MTL::Buffer*>(mtl_factor_buffer),
            offset, instance_stride);
    }
#else
    (void)offset;
    (void)instance_stride;
#endif
}

void mglEncoderShadowDrawPatches(MGLEncoderShadow* shadow,
                                 uint32_t control_point_count,
                                 uint32_t patch_start,
                                 uint32_t patch_count,
                                 const void* mtl_patch_index_buffer,
                                 uint64_t patch_index_buffer_offset,
                                 uint32_t instance_count,
                                 uint32_t base_instance) {
    if (!shadow || control_point_count == 0u || patch_count == 0u ||
        instance_count == 0u) {
        return;
    }
    if (shadow->encoder && !shadow->pso) {
        shadow->stats.draw_skipped_missing_pso++;
        return;
    }
    shadow->stats.draw_calls++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->drawPatches(
            control_point_count, patch_start, patch_count,
            static_cast<const MTL::Buffer*>(mtl_patch_index_buffer),
            patch_index_buffer_offset, instance_count, base_instance);
    }
#else
    (void)patch_start;
    (void)base_instance;
    (void)mtl_patch_index_buffer;
    (void)patch_index_buffer_offset;
#endif
}

void mglEncoderShadowDrawIndexedPatches(
    MGLEncoderShadow* shadow, uint32_t control_point_count, uint32_t patch_start,
    uint32_t patch_count, const void* mtl_patch_index_buffer,
    uint64_t patch_index_buffer_offset,
    const void* mtl_control_point_index_buffer,
    uint64_t control_point_index_buffer_offset, uint32_t instance_count,
    uint32_t base_instance) {
    if (!shadow || control_point_count == 0u || patch_count == 0u ||
        instance_count == 0u || !mtl_control_point_index_buffer) {
        return;
    }
    if (shadow->encoder && !shadow->pso) {
        shadow->stats.draw_skipped_missing_pso++;
        return;
    }
    shadow->stats.draw_calls++;
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(shadow->encoder)) {
        enc->drawIndexedPatches(
            control_point_count, patch_start, patch_count,
            static_cast<const MTL::Buffer*>(mtl_patch_index_buffer),
            patch_index_buffer_offset,
            static_cast<const MTL::Buffer*>(mtl_control_point_index_buffer),
            control_point_index_buffer_offset, instance_count, base_instance);
    }
#else
    (void)patch_start;
    (void)base_instance;
    (void)mtl_patch_index_buffer;
    (void)patch_index_buffer_offset;
    (void)control_point_index_buffer_offset;
#endif
}

void mglEncoderShadowRawDrawPatches(void* mtl_render_encoder,
                                    uint64_t control_point_count,
                                    uint64_t patch_start, uint64_t patch_count,
                                    void* mtl_patch_index_buffer,
                                    uint64_t patch_index_buffer_offset,
                                    uint64_t instance_count,
                                    uint64_t base_instance) {
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(mtl_render_encoder)) {
        if (control_point_count == 0u || patch_count == 0u ||
            instance_count == 0u) {
            return;
        }
        enc->drawPatches(
            static_cast<NS::UInteger>(control_point_count),
            static_cast<NS::UInteger>(patch_start),
            static_cast<NS::UInteger>(patch_count),
            static_cast<MTL::Buffer*>(mtl_patch_index_buffer),
            static_cast<NS::UInteger>(patch_index_buffer_offset),
            static_cast<NS::UInteger>(instance_count),
            static_cast<NS::UInteger>(base_instance));
    }
#else
    (void)mtl_render_encoder;
    (void)control_point_count;
    (void)patch_start;
    (void)patch_count;
    (void)mtl_patch_index_buffer;
    (void)patch_index_buffer_offset;
    (void)instance_count;
    (void)base_instance;
#endif
}

void mglEncoderShadowRawDrawIndexedPatches(
    void* mtl_render_encoder, uint64_t control_point_count, uint64_t patch_start,
    uint64_t patch_count, void* mtl_patch_index_buffer,
    uint64_t patch_index_buffer_offset, void* mtl_control_point_index_buffer,
    uint64_t control_point_index_buffer_offset, uint64_t instance_count,
    uint64_t base_instance) {
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(mtl_render_encoder)) {
        if (control_point_count == 0u || patch_count == 0u ||
            instance_count == 0u || !mtl_control_point_index_buffer) {
            return;
        }
        enc->drawIndexedPatches(
            static_cast<NS::UInteger>(control_point_count),
            static_cast<NS::UInteger>(patch_start),
            static_cast<NS::UInteger>(patch_count),
            static_cast<MTL::Buffer*>(mtl_patch_index_buffer),
            static_cast<NS::UInteger>(patch_index_buffer_offset),
            static_cast<MTL::Buffer*>(mtl_control_point_index_buffer),
            static_cast<NS::UInteger>(control_point_index_buffer_offset),
            static_cast<NS::UInteger>(instance_count),
            static_cast<NS::UInteger>(base_instance));
    }
#else
    (void)mtl_render_encoder;
    (void)control_point_count;
    (void)patch_start;
    (void)patch_count;
    (void)mtl_patch_index_buffer;
    (void)patch_index_buffer_offset;
    (void)mtl_control_point_index_buffer;
    (void)control_point_index_buffer_offset;
    (void)instance_count;
    (void)base_instance;
#endif
}

void mglEncoderShadowRawDrawPrimitives(void* mtl_render_encoder,
                                       uint32_t mtl_primitive_type,
                                       uint64_t vertex_start,
                                       uint64_t vertex_count,
                                       uint64_t instance_count,
                                       uint64_t base_instance) {
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(mtl_render_encoder)) {
        enc->drawPrimitives(
            static_cast<MTL::PrimitiveType>(mtl_primitive_type),
            static_cast<NS::UInteger>(vertex_start),
            static_cast<NS::UInteger>(vertex_count),
            static_cast<NS::UInteger>(instance_count),
            static_cast<NS::UInteger>(base_instance));
    }
#else
    (void)mtl_render_encoder; (void)mtl_primitive_type;
    (void)vertex_start; (void)vertex_count;
    (void)instance_count; (void)base_instance;
#endif
}

void mglEncoderShadowRawDrawIndexedPrimitives(void* mtl_render_encoder,
                                              uint32_t mtl_primitive_type,
                                              uint64_t index_count,
                                              uint32_t mtl_index_type,
                                              void* mtl_index_buffer,
                                              uint64_t index_buffer_offset,
                                              uint64_t instance_count,
                                              int64_t base_vertex,
                                              uint64_t base_instance) {
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(mtl_render_encoder)) {
        enc->drawIndexedPrimitives(
            static_cast<MTL::PrimitiveType>(mtl_primitive_type),
            static_cast<NS::UInteger>(index_count),
            static_cast<MTL::IndexType>(mtl_index_type),
            static_cast<MTL::Buffer*>(mtl_index_buffer),
            static_cast<NS::UInteger>(index_buffer_offset),
            static_cast<NS::UInteger>(instance_count),
            static_cast<NS::Integer>(base_vertex),
            static_cast<NS::UInteger>(base_instance));
    }
#else
    (void)mtl_render_encoder; (void)mtl_primitive_type; (void)index_count;
    (void)mtl_index_type; (void)mtl_index_buffer; (void)index_buffer_offset;
    (void)instance_count; (void)base_vertex; (void)base_instance;
#endif
}

void mglEncoderShadowRawDrawPrimitivesIndirect(void* mtl_render_encoder,
                                               uint32_t mtl_primitive_type,
                                               void* mtl_indirect_buffer,
                                               uint64_t indirect_buffer_offset) {
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(mtl_render_encoder)) {
        enc->drawPrimitives(
            static_cast<MTL::PrimitiveType>(mtl_primitive_type),
            static_cast<MTL::Buffer*>(mtl_indirect_buffer),
            static_cast<NS::UInteger>(indirect_buffer_offset));
    }
#else
    (void)mtl_render_encoder; (void)mtl_primitive_type;
    (void)mtl_indirect_buffer; (void)indirect_buffer_offset;
#endif
}

void mglEncoderShadowRawDrawIndexedPrimitivesIndirect(
    void* mtl_render_encoder,
    uint32_t mtl_primitive_type,
    uint32_t mtl_index_type,
    void* mtl_index_buffer,
    uint64_t index_buffer_offset,
    void* mtl_indirect_buffer,
    uint64_t indirect_buffer_offset) {
#ifndef MGL_ENCODER_SHADOW_DRY_RUN
    if (auto* enc = asEncoder(mtl_render_encoder)) {
        enc->drawIndexedPrimitives(
            static_cast<MTL::PrimitiveType>(mtl_primitive_type),
            static_cast<MTL::IndexType>(mtl_index_type),
            static_cast<MTL::Buffer*>(mtl_index_buffer),
            static_cast<NS::UInteger>(index_buffer_offset),
            static_cast<MTL::Buffer*>(mtl_indirect_buffer),
            static_cast<NS::UInteger>(indirect_buffer_offset));
    }
#else
    (void)mtl_render_encoder; (void)mtl_primitive_type; (void)mtl_index_type;
    (void)mtl_index_buffer; (void)index_buffer_offset;
    (void)mtl_indirect_buffer; (void)indirect_buffer_offset;
#endif
}
