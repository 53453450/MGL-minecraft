/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_ENCODER_SHADOW_H
#define MGL_BACKEND_ENCODER_SHADOW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MGL_SHADOW_MAX_BUFFERS  31u
#define MGL_SHADOW_MAX_TEXTURES 32u
#define MGL_SHADOW_MAX_SAMPLERS 16u

typedef enum MGLShadowStage {
    MGL_SHADOW_STAGE_VERTEX   = 0,
    MGL_SHADOW_STAGE_FRAGMENT = 1,
    MGL_SHADOW_STAGE_OBJECT   = 2,
    MGL_SHADOW_STAGE_MESH     = 3,
    MGL_SHADOW_STAGE_COUNT    = 4,
} MGLShadowStage;

typedef struct MGLShadowBufferSlot {
    const void *buffer;
    uint64_t    offset;
    uint64_t    bytes_hash;
    bool        valid;
    bool        is_bytes;
} MGLShadowBufferSlot;

typedef struct MGLShadowStats {
    uint64_t pso_set;
    uint64_t pso_skipped;
    uint64_t ds_set;
    uint64_t ds_skipped;
    uint64_t buffer_set;
    uint64_t buffer_skipped;
    uint64_t texture_set;
    uint64_t texture_skipped;
    uint64_t sampler_set;
    uint64_t sampler_skipped;
    uint64_t draw_calls;
    uint64_t mesh_draw_calls;
    uint64_t draw_skipped_missing_ibo;
    uint64_t draw_skipped_missing_indirect;
    uint64_t draw_skipped_missing_pso;
} MGLShadowStats;

typedef struct MGLEncoderShadow {
    void       *encoder; /* MTL::RenderCommandEncoder* (nullable for dry-run tests) */

    const void *pso;
    const void *depth_stencil;

    uint32_t    cull_mode;
    uint32_t    front_winding;
    uint32_t    fill_mode;
    uint32_t    depth_clip_mode;
    bool        raster_valid;

    float       depth_bias;
    float       depth_slope_scale;
    float       depth_clamp;
    bool        depth_bias_valid;

    uint32_t    stencil_ref_front;
    uint32_t    stencil_ref_back;
    bool        stencil_ref_valid;

    float       blend_color[4];
    bool        blend_color_valid;

    double      vp_x, vp_y, vp_w, vp_h, vp_znear, vp_zfar;
    bool        viewport_valid;

    uint32_t    sc_x, sc_y, sc_w, sc_h;
    bool        scissor_valid;

    MGLShadowBufferSlot buffers[MGL_SHADOW_STAGE_COUNT][MGL_SHADOW_MAX_BUFFERS];
    const void         *textures[MGL_SHADOW_STAGE_COUNT][MGL_SHADOW_MAX_TEXTURES];
    bool                texture_valid[MGL_SHADOW_STAGE_COUNT][MGL_SHADOW_MAX_TEXTURES];
    const void         *samplers[MGL_SHADOW_STAGE_COUNT][MGL_SHADOW_MAX_SAMPLERS];
    bool                sampler_valid[MGL_SHADOW_STAGE_COUNT][MGL_SHADOW_MAX_SAMPLERS];

    MGLShadowStats stats;
} MGLEncoderShadow;

/* Reset all cached encoder state whenever a new MTL::RenderCommandEncoder starts. */
void mglEncoderShadowReset(MGLEncoderShadow *shadow, void *mtl_render_encoder);

bool mglEncoderShadowSetPSO(MGLEncoderShadow *shadow, const void *mtl_pso);
bool mglEncoderShadowSetDepthStencil(MGLEncoderShadow *shadow, const void *mtl_ds);

bool mglEncoderShadowSetRaster(MGLEncoderShadow *shadow,
                               uint32_t cull_mode,
                               uint32_t front_winding,
                               uint32_t fill_mode,
                               uint32_t depth_clip_mode);

bool mglEncoderShadowSetDepthBias(MGLEncoderShadow *shadow,
                                  float bias,
                                  float slope_scale,
                                  float clamp);

bool mglEncoderShadowSetStencilRef(MGLEncoderShadow *shadow,
                                   uint32_t front_ref,
                                   uint32_t back_ref);

bool mglEncoderShadowSetBlendColor(MGLEncoderShadow *shadow,
                                   float r, float g, float b, float a);

bool mglEncoderShadowSetViewport(MGLEncoderShadow *shadow,
                                 double x, double y, double w, double h,
                                 double znear, double zfar);

/* xyzwh_near_far is count * 6 doubles: x, y, width, height, znear, zfar.
 * Replaces the single-viewport cache so the next setViewport is applied. */
bool mglEncoderShadowSetViewports(MGLEncoderShadow *shadow,
                                  const double *xyzwh_near_far,
                                  uint32_t count);

bool mglEncoderShadowSetScissor(MGLEncoderShadow *shadow,
                                uint32_t x, uint32_t y, uint32_t w, uint32_t h);

bool mglEncoderShadowSetBuffer(MGLEncoderShadow *shadow,
                               MGLShadowStage stage,
                               uint32_t slot,
                               const void *mtl_buffer,
                               uint64_t offset);

bool mglEncoderShadowSetBytes(MGLEncoderShadow *shadow,
                              MGLShadowStage stage,
                              uint32_t slot,
                              const void *bytes,
                              size_t length);

bool mglEncoderShadowSetTexture(MGLEncoderShadow *shadow,
                                MGLShadowStage stage,
                                uint32_t slot,
                                const void *mtl_texture);

bool mglEncoderShadowSetSampler(MGLEncoderShadow *shadow,
                                MGLShadowStage stage,
                                uint32_t slot,
                                const void *mtl_sampler);

/* Single draw entry points through the shadow encoder. */
void mglEncoderShadowDrawPrimitives(MGLEncoderShadow *shadow,
                                    uint32_t mtl_primitive_type,
                                    uint32_t vertex_start,
                                    uint32_t vertex_count,
                                    uint32_t instance_count,
                                    uint32_t base_instance);

void mglEncoderShadowDrawIndexedPrimitives(MGLEncoderShadow *shadow,
                                           uint32_t mtl_primitive_type,
                                           uint32_t index_count,
                                           uint32_t mtl_index_type,
                                           const void *mtl_index_buffer,
                                           uint64_t index_buffer_offset,
                                           uint32_t instance_count,
                                           int32_t base_vertex,
                                           uint32_t base_instance);

void mglEncoderShadowDrawMeshThreadgroups(MGLEncoderShadow *shadow,
                                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                          uint32_t obj_tg_x, uint32_t obj_tg_y, uint32_t obj_tg_z,
                                          uint32_t mesh_tg_x, uint32_t mesh_tg_y, uint32_t mesh_tg_z);
void mglEncoderShadowRawDrawMeshThreadgroups(void *mtl_render_encoder,
                                             uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                             uint32_t obj_tg_x, uint32_t mesh_tg_x);

void mglEncoderShadowDrawPrimitivesIndirect(MGLEncoderShadow *shadow,
                                            uint32_t mtl_primitive_type,
                                            const void *mtl_indirect_buffer,
                                            uint64_t indirect_buffer_offset);

void mglEncoderShadowDrawIndexedPrimitivesIndirect(MGLEncoderShadow *shadow,
                                                   uint32_t mtl_primitive_type,
                                                   uint32_t mtl_index_type,
                                                   const void *mtl_index_buffer,
                                                   uint64_t index_buffer_offset,
                                                   const void *mtl_indirect_buffer,
                                                   uint64_t indirect_buffer_offset);

void mglEncoderShadowSetTessellationFactorBuffer(MGLEncoderShadow *shadow,
                                                 const void *mtl_factor_buffer,
                                                 uint64_t offset,
                                                 uint64_t instance_stride);

void mglEncoderShadowDrawPatches(MGLEncoderShadow *shadow,
                                 uint32_t control_point_count,
                                 uint32_t patch_start,
                                 uint32_t patch_count,
                                 const void *mtl_patch_index_buffer,
                                 uint64_t patch_index_buffer_offset,
                                 uint32_t instance_count,
                                 uint32_t base_instance);

void mglEncoderShadowDrawIndexedPatches(MGLEncoderShadow *shadow,
                                        uint32_t control_point_count,
                                        uint32_t patch_start,
                                        uint32_t patch_count,
                                        const void *mtl_patch_index_buffer,
                                        uint64_t patch_index_buffer_offset,
                                        const void *mtl_control_point_index_buffer,
                                        uint64_t control_point_index_buffer_offset,
                                        uint32_t instance_count,
                                        uint32_t base_instance);

void mglEncoderShadowRawDrawPatches(void *mtl_render_encoder,
                                    uint64_t control_point_count,
                                    uint64_t patch_start,
                                    uint64_t patch_count,
                                    void *mtl_patch_index_buffer,
                                    uint64_t patch_index_buffer_offset,
                                    uint64_t instance_count,
                                    uint64_t base_instance);

void mglEncoderShadowRawDrawIndexedPatches(void *mtl_render_encoder,
                                           uint64_t control_point_count,
                                           uint64_t patch_start,
                                           uint64_t patch_count,
                                           void *mtl_patch_index_buffer,
                                           uint64_t patch_index_buffer_offset,
                                           void *mtl_control_point_index_buffer,
                                           uint64_t control_point_index_buffer_offset,
                                           uint64_t instance_count,
                                           uint64_t base_instance);

void mglEncoderShadowRawDrawPrimitives(void *mtl_render_encoder,
                                       uint32_t mtl_primitive_type,
                                       uint64_t vertex_start,
                                       uint64_t vertex_count,
                                       uint64_t instance_count,
                                       uint64_t base_instance);
void mglEncoderShadowRawDrawIndexedPrimitives(void *mtl_render_encoder,
                                              uint32_t mtl_primitive_type,
                                              uint64_t index_count,
                                              uint32_t mtl_index_type,
                                              void *mtl_index_buffer,
                                              uint64_t index_buffer_offset,
                                              uint64_t instance_count,
                                              int64_t base_vertex,
                                              uint64_t base_instance);
void mglEncoderShadowRawDrawPrimitivesIndirect(void *mtl_render_encoder,
                                               uint32_t mtl_primitive_type,
                                               void *mtl_indirect_buffer,
                                               uint64_t indirect_buffer_offset);
void mglEncoderShadowRawDrawIndexedPrimitivesIndirect(
    void *mtl_render_encoder,
    uint32_t mtl_primitive_type,
    uint32_t mtl_index_type,
    void *mtl_index_buffer,
    uint64_t index_buffer_offset,
    void *mtl_indirect_buffer,
    uint64_t indirect_buffer_offset);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_ENCODER_SHADOW_H */
