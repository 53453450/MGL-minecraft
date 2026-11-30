/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_LOWERING_MSAA_H
#define MGL_LOWERING_MSAA_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_packet.h"
#include "../abi/mgl_state_blocks.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLMsaaResolveAction {
    MGL_MSAA_ACTION_NONE = 0,
    MGL_MSAA_ACTION_BLIT_DIRECT = 1,          /* same sample count, direct copy */
    MGL_MSAA_ACTION_METAL_RESOLVE_PASS = 2,   /* MSAA -> 1x color/depth resolve store action */
    MGL_MSAA_ACTION_EMULATED_PLANE_RESOLVE = 3, /* integer/depth/custom resolve via compute/render */
} MGLMsaaResolveAction;

typedef struct MGLMsaaBlitPlan {
    MGLMsaaResolveAction action;
    uint32_t             src_samples;
    uint32_t             dst_samples;
    uint32_t             resolve_width;
    uint32_t             resolve_height;
    uint32_t             mtl_store_action; /* 1=Store, 2=MultisampleResolve, 3=StoreAndMultisampleResolve */
    bool                 preserve_msaa_source;
    bool                 requires_shader_resolve;
    bool                 valid;
} MGLMsaaBlitPlan;

typedef struct MGLMsaaStatePlan {
    uint32_t raster_sample_count; /* clamped to Apple Silicon supported {1, 2, 4, 8} */
    uint32_t effective_sample_mask;
    bool     alpha_to_coverage;
    bool     alpha_to_one;
    bool     sample_shading_enable;
    float    min_sample_shading;
} MGLMsaaStatePlan;

/* Clamp arbitrary GL sample count to Apple Silicon Metal supported set {1, 2, 4, 8}. */
uint32_t mglLowerMsaaClampSamples(uint32_t requested_samples);

/* Pure C lowering: build MSAA rasterization state from immutable state blocks. */
int mglLowerBuildMsaaState(const MGLBlockFramebuffer *fb,
                           const MGLBlockRaster *raster,
                           uint32_t sample_mask,
                           bool alpha_to_coverage,
                           bool alpha_to_one,
                           bool sample_shading,
                           float min_sample_shading,
                           MGLMsaaStatePlan *out_state);

/* Pure C lowering: determine MSAA blit/resolve strategy for glBlitFramebuffer. */
int mglLowerBuildMsaaBlitPlan(const MGLPayloadBlit *blit,
                              uint32_t src_samples,
                              uint32_t dst_samples,
                              bool is_integer_format,
                              bool is_depth_or_stencil,
                              bool preserve_src,
                              MGLMsaaBlitPlan *out_plan);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_MSAA_H */
