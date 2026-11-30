/* SPDX-License-Identifier: LGPL-3.0-only */
#include "lower_msaa.h"

#include <string.h>

uint32_t mglLowerMsaaClampSamples(uint32_t requested_samples)
{
    if (requested_samples <= 1u) return 1u;
    if (requested_samples <= 2u) return 2u;
    if (requested_samples <= 4u) return 4u;
    return 8u;
}

int mglLowerBuildMsaaState(const MGLBlockFramebuffer *fb,
                           const MGLBlockRaster *raster,
                           uint32_t sample_mask,
                           bool alpha_to_coverage,
                           bool alpha_to_one,
                           bool sample_shading,
                           float min_sample_shading,
                           MGLMsaaStatePlan *out_state)
{
    if (!out_state) {
        return -1;
    }
    memset(out_state, 0, sizeof(*out_state));
    (void)raster;

    uint32_t req = (fb && fb->samples > 0u) ? fb->samples : 1u;
    uint32_t samples = mglLowerMsaaClampSamples(req);
    uint32_t valid_bits = (samples >= 32u) ? UINT32_MAX : ((1u << samples) - 1u);

    out_state->raster_sample_count = samples;
    out_state->effective_sample_mask = (sample_mask == 0u) ? valid_bits : (sample_mask & valid_bits);
    out_state->alpha_to_coverage = alpha_to_coverage && (samples > 1u);
    out_state->alpha_to_one = alpha_to_one && (samples > 1u);
    out_state->sample_shading_enable = sample_shading && (samples > 1u);
    if (min_sample_shading < 0.0f) min_sample_shading = 0.0f;
    if (min_sample_shading > 1.0f) min_sample_shading = 1.0f;
    out_state->min_sample_shading = out_state->sample_shading_enable ? min_sample_shading : 0.0f;
    return 0;
}

int mglLowerBuildMsaaBlitPlan(const MGLPayloadBlit *blit,
                              uint32_t src_samples,
                              uint32_t dst_samples,
                              bool is_integer_format,
                              bool is_depth_or_stencil,
                              bool preserve_src,
                              MGLMsaaBlitPlan *out_plan)
{
    if (!blit || !out_plan) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    uint32_t s_src = mglLowerMsaaClampSamples(src_samples);
    uint32_t s_dst = mglLowerMsaaClampSamples(dst_samples);
    int32_t sw = blit->src_x1 - blit->src_x0;
    int32_t sh = blit->src_y1 - blit->src_y0;
    int32_t dw = blit->dst_x1 - blit->dst_x0;
    int32_t dh = blit->dst_y1 - blit->dst_y0;

    out_plan->src_samples = s_src;
    out_plan->dst_samples = s_dst;
    out_plan->preserve_msaa_source = preserve_src;

    if (sw == 0 || sh == 0 || dw == 0 || dh == 0) {
        out_plan->action = MGL_MSAA_ACTION_NONE;
        out_plan->valid = true;
        return 0;
    }

    uint32_t abs_sw = (uint32_t)(sw < 0 ? -sw : sw);
    uint32_t abs_sh = (uint32_t)(sh < 0 ? -sh : sh);
    uint32_t abs_dw = (uint32_t)(dw < 0 ? -dw : dw);
    uint32_t abs_dh = (uint32_t)(dh < 0 ? -dh : dh);
    out_plan->resolve_width = abs_dw;
    out_plan->resolve_height = abs_dh;

    if (s_src == s_dst) {
        out_plan->action = MGL_MSAA_ACTION_BLIT_DIRECT;
        out_plan->mtl_store_action = 1u; /* MTLStoreActionStore */
        out_plan->requires_shader_resolve = false;
        out_plan->valid = true;
        return 0;
    }

    if (s_src > 1u && s_dst == 1u) {
        const bool same_rect = (abs_sw == abs_dw && abs_sh == abs_dh &&
                                sw > 0 && sh > 0 && dw > 0 && dh > 0);
        if (!is_integer_format && !is_depth_or_stencil && same_rect) {
            out_plan->action = MGL_MSAA_ACTION_METAL_RESOLVE_PASS;
            out_plan->mtl_store_action = preserve_src ? 3u : 2u;
            out_plan->requires_shader_resolve = false;
        } else {
            /* Integer textures, depth/stencil resolves, or flipped/scaled MSAA blits
             * use the emulated MSAA plane resolve shader pass. */
            out_plan->action = MGL_MSAA_ACTION_EMULATED_PLANE_RESOLVE;
            out_plan->mtl_store_action = 1u;
            out_plan->requires_shader_resolve = true;
        }
        out_plan->valid = true;
        return 0;
    }

    /* GL spec forbids blitting from 1x -> MSAA or mismatched MSAA counts. */
    out_plan->action = MGL_MSAA_ACTION_NONE;
    out_plan->valid = false;
    return -1;
}
