/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_vertex_layout.c — bodies of -[MGLRenderer generateVertexDescriptorState:]
 * and -updateBlendStateCache, moved out of MGLRenderer+VertexLayout.m.
 *
 * Blend slots come from mglContextLoad/StoreBlendLiveSlots; tessellation
 * inputs and the pipeline-cache object come from the state areas the shell
 * fills; blend upload goes through the cache setter.
 */

#include "mgl_vertex_layout.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_query.h"
#include "mgl_pso_format_class.h"
#include "mgl_state_compat.h"   /* mglLogRenderStateRepair */
#include "mgl_draw_tess.h"

#include <stdio.h>

/* Defined in the C++/C back end; declared in the Objective-C
 * MGLRenderer+VertexLayout_Private.h, which C cannot include. */
extern bool mglRenderGenerateVertexDescriptorState(
    GLMContext ctx, MGLRenderPipelineDescriptorState *state, int nativeTESActive,
    const Program *nativeTESProgram, uint32_t tcsOutputStride,
    int absoluteVertexBindingOffsets, const char *where);

int mglRendererGenerateVertexDescriptorState(
    void *renderer, MGLRenderPipelineDescriptorState *state)
{
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    return mglRenderGenerateVertexDescriptorState(
               areas.ctx,
               state,
               (int)areas.tess_native_tes_active,
               (const Program *)areas.tess_native_tes_program,
               areas.tess_tcs_output_stride,
               (int)(areas.batching ? areas.batching->absoluteVertexBindingOffsets : 0u),
               "generateVertexDescriptorState:") ? 1 : 0;
}

void mglRendererUpdateBlendStateCache(void *renderer)
{
    MGLRendererStateAreas areas;
    mglRendererFillStateAreas(renderer, &areas);
    const MGLPipelineCachePort cache = mglRendererPipelineCachePort(renderer);
    MGLBlendLiveSlot slots[MAX_COLOR_ATTACHMENTS];
    const int slot_count =
        mglContextLoadBlendLiveSlots(areas.ctx, slots, MAX_COLOR_ATTACHMENTS);
    if (slot_count <= 0) {
        return;
    }

    int repairedState = 0;
    for (int i = 0; i < slot_count; i++) {
        uint32_t srcRgb = (uint32_t)slots[i].blend_src_rgb;
        if (mglRenderRepairBlendSrcFactor(&srcRgb)) {
            mglLogRenderStateRepair("blend_src_rgb", slots[i].blend_src_rgb,
                                    (GLenum)srcRgb);
            slots[i].blend_src_rgb = (GLenum)srcRgb;
            repairedState = 1;
        }
        uint32_t srcAlpha = (uint32_t)slots[i].blend_src_alpha;
        if (mglRenderRepairBlendSrcFactor(&srcAlpha)) {
            mglLogRenderStateRepair("blend_src_alpha", slots[i].blend_src_alpha,
                                    (GLenum)srcAlpha);
            slots[i].blend_src_alpha = (GLenum)srcAlpha;
            repairedState = 1;
        }
        uint32_t dstRgb = (uint32_t)slots[i].blend_dst_rgb;
        if (mglRenderRepairBlendDstFactor(&dstRgb)) {
            mglLogRenderStateRepair("blend_dst_rgb", slots[i].blend_dst_rgb,
                                    (GLenum)dstRgb);
            slots[i].blend_dst_rgb = (GLenum)dstRgb;
            repairedState = 1;
        }
        uint32_t dstAlpha = (uint32_t)slots[i].blend_dst_alpha;
        if (mglRenderRepairBlendDstFactor(&dstAlpha)) {
            mglLogRenderStateRepair("blend_dst_alpha", slots[i].blend_dst_alpha,
                                    (GLenum)dstAlpha);
            slots[i].blend_dst_alpha = (GLenum)dstAlpha;
            repairedState = 1;
        }
        uint32_t eqRgb = (uint32_t)slots[i].blend_equation_rgb;
        if (mglRenderRepairBlendEquation(&eqRgb)) {
            mglLogRenderStateRepair("blend_equation_rgb",
                                    slots[i].blend_equation_rgb, (GLenum)eqRgb);
            slots[i].blend_equation_rgb = (GLenum)eqRgb;
            repairedState = 1;
        }
        uint32_t eqAlpha = (uint32_t)slots[i].blend_equation_alpha;
        if (mglRenderRepairBlendEquation(&eqAlpha)) {
            mglLogRenderStateRepair("blend_equation_alpha",
                                    slots[i].blend_equation_alpha,
                                    (GLenum)eqAlpha);
            slots[i].blend_equation_alpha = (GLenum)eqAlpha;
            repairedState = 1;
        }

        uint32_t colorMask_i = mglRenderColorWriteMaskFromChannels(
            slots[i].use_color_mask ? 1 : 0,
            slots[i].color_writemask[0] ? 1 : 0,
            slots[i].color_writemask[1] ? 1 : 0,
            slots[i].color_writemask[2] ? 1 : 0,
            slots[i].color_writemask[3] ? 1 : 0);
        uint32_t srcRgbF = 0u, srcAlphaF = 0u, dstRgbF = 0u, dstAlphaF = 0u;
        uint32_t rgbOp = 0u, alphaOp = 0u;
        (void)mglRenderBlendFactorFromGL((uint32_t)slots[i].blend_src_rgb,
                                         &srcRgbF);
        (void)mglRenderBlendFactorFromGL((uint32_t)slots[i].blend_src_alpha,
                                         &srcAlphaF);
        (void)mglRenderBlendFactorFromGL((uint32_t)slots[i].blend_dst_rgb,
                                         &dstRgbF);
        (void)mglRenderBlendFactorFromGL((uint32_t)slots[i].blend_dst_alpha,
                                         &dstAlphaF);
        (void)mglRenderBlendOperationFromGL(
            (uint32_t)slots[i].blend_equation_rgb, &rgbOp);
        (void)mglRenderBlendOperationFromGL(
            (uint32_t)slots[i].blend_equation_alpha, &alphaOp);

        MGLRenderPipelineBlendState blend = {
            .source_rgb_factor = srcRgbF,
            .destination_rgb_factor = dstRgbF,
            .source_alpha_factor = srcAlphaF,
            .destination_alpha_factor = dstAlphaF,
            .rgb_operation = rgbOp,
            .alpha_operation = alphaOp,
            .color_write_mask = colorMask_i,
        };
        if (cache.set_blend) {
            (void)cache.set_blend(cache.object, (uint32_t)i, &blend);
        }
    }
    mglContextStoreBlendLiveSlots(areas.ctx, slots, slot_count, repairedState);
}
