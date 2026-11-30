/* SPDX-License-Identifier: LGPL-3.0-only */
/*
 * Phase 4.2 pure-C lowering unit test (zero Metal dependency, G-pure).
 * Covers:
 *   1. lower_tess: TCS compute + [[patch]] TES render plan (triangles/quads/isolines, TES->Mesh GS ring)
 *   2. lower_quads: GL_QUADS / GL_QUAD_STRIP shared index expansion + provoking vertex conventions
 *   3. lower_msaa: sample clamping, MSAA state, direct/Metal-resolve/emulated-plane blit plans
 *   4. lower_query_xfb: GPU-only query mechanisms + GS/VS XFB scatter dispatch plans
 */

#include "lower_msaa.h"
#include "lower_quads.h"
#include "lower_query_xfb.h"
#include "lower_tess.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
}

static void test_lower_tess(void)
{
    MGLTessDrawInput draw;
    memset(&draw, 0, sizeof(draw));
    draw.vertex_count = 16u;
    draw.instance_count = 3u;
    draw.patch_vertices = 4u;

    MGLTessProgramMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.domain = MGL_TESS_DOMAIN_QUADS;
    meta.spacing = MGL_TESS_SPACING_FRACTIONAL_EVEN;
    meta.winding = MGL_TESS_WINDING_CCW;
    meta.has_tcs = 1u;
    meta.has_gs = 0u;
    meta.tcs_out_vertices = 8u;
    meta.max_tess_factor = 128u; /* clamped to 64 */
    meta.per_vertex_stride = 64u;
    meta.per_patch_stride = 32u;

    MGLTessPlan plan;
    require(mglLowerBuildTessPlan(&draw, &meta, &plan) == 0, "quad tess plan ok");
    require(!plan.empty_draw, "not empty");
    require(plan.patch_count == 4u, "16/4 == 4 patches");
    require(plan.total_patches == 12u, "4 * 3 == 12 total patches");
    require(plan.tcs_threads_per_group == 8u, "max(4, 8) == 8");
    require(plan.tcs_grid_x == 12u, "12 threadgroups");
    require(plan.factor_stride_bytes == 12u, "quad factor stride == 12");
    require(plan.factor_buffer_bytes == 144u, "12 * 12 == 144");
    require(plan.control_point_buf_bytes == 12u * 8u * 64u, "control point buffer bytes");
    require(plan.patch_const_buf_bytes == 12u * 32u, "patch const buffer bytes");
    require(plan.mtl_partition_mode == 2u, "fractional_even == 2");
    require(plan.mtl_output_winding == 1u, "CCW == 1");
    require(plan.clamped_max_factor == 64u, "clamped to 64");
    require(plan.needs_tcs_dispatch && !plan.tes_to_mesh_gs_ring, "tcs without gs");

    /* Triangle domain + 4-stage TES->Mesh GS ring */
    meta.domain = MGL_TESS_DOMAIN_TRIANGLES;
    meta.spacing = MGL_TESS_SPACING_FRACTIONAL_ODD;
    meta.winding = MGL_TESS_WINDING_CW;
    meta.has_gs = 1u;
    draw.patch_vertices = 3u;
    draw.vertex_count = 9u;
    draw.instance_count = 1u;
    require(mglLowerBuildTessPlan(&draw, &meta, &plan) == 0, "tri tess+gs plan ok");
    require(plan.factor_stride_bytes == 8u, "triangle factor stride == 8");
    require(plan.mtl_partition_mode == 1u, "fractional_odd == 1");
    require(plan.mtl_output_winding == 0u, "CW == 0");
    require(plan.tes_to_mesh_gs_ring, "TES->Mesh GS ring active");

    printf("  [PASS] lower_tess (quad/tri TCS+TES + 4-stage TES->MeshGS ring)\n");
}

static void test_lower_quads(void)
{
    MGLQuadPlan plan;
    require(mglLowerBuildQuadPlan(MGL_QUAD_MODE_QUADS, 12u, false, &plan) == 0, "quad plan");
    require(plan.quad_count == 3u && plan.triangle_index_count == 18u, "3 quads -> 18 indices");
    require(plan.use_u16 && plan.index_bytes_u16 == 36u && plan.index_bytes_u32 == 72u, "sizes");

    uint32_t idx_last[18];
    require(mglLowerQuadsFillIndicesU32(MGL_QUAD_MODE_QUADS, 3u, false, idx_last, 18u) == 18u,
            "fill u32 last");
    /* Quad 0 last-vertex provoking: (0,1,3), (1,2,3) */
    require(idx_last[0] == 0u && idx_last[1] == 1u && idx_last[2] == 3u, "tri0 last");
    require(idx_last[3] == 1u && idx_last[4] == 2u && idx_last[5] == 3u, "tri1 last");

    uint16_t idx_first[12];
    require(mglLowerQuadsFillIndicesU16(MGL_QUAD_MODE_QUAD_STRIP, 2u, true, idx_first, 12u) == 12u,
            "fill u16 quad_strip first");
    /* Quad strip 0: verts (0, 1, 3, 2), first-vertex provoking: (0,1,3), (0,3,2) */
    require(idx_first[0] == 0u && idx_first[1] == 1u && idx_first[2] == 3u, "strip0 tri0");
    require(idx_first[3] == 0u && idx_first[4] == 3u && idx_first[5] == 2u, "strip0 tri1");

    printf("  [PASS] lower_quads (GL_QUADS + GL_QUAD_STRIP + provoking conventions)\n");
}

static void test_lower_msaa(void)
{
    require(mglLowerMsaaClampSamples(0u) == 1u, "clamp 0->1");
    require(mglLowerMsaaClampSamples(3u) == 4u, "clamp 3->4");
    require(mglLowerMsaaClampSamples(16u) == 8u, "clamp 16->8");

    MGLBlockFramebuffer fb;
    memset(&fb, 0, sizeof(fb));
    fb.samples = 4u;
    MGLMsaaStatePlan st;
    require(mglLowerBuildMsaaState(&fb, NULL, 0xFFu, true, false, true, 0.5f, &st) == 0,
            "msaa state ok");
    require(st.raster_sample_count == 4u, "4x samples");
    require(st.effective_sample_mask == 0xFu, "4-bit mask");
    require(st.alpha_to_coverage && !st.alpha_to_one && st.sample_shading_enable, "flags");

    MGLPayloadBlit blit;
    memset(&blit, 0, sizeof(blit));
    blit.src_x1 = 128; blit.src_y1 = 128;
    blit.dst_x1 = 128; blit.dst_y1 = 128;

    MGLMsaaBlitPlan bp;
    require(mglLowerBuildMsaaBlitPlan(&blit, 4u, 1u, false, false, true, &bp) == 0,
            "native resolve ok");
    require(bp.action == MGL_MSAA_ACTION_METAL_RESOLVE_PASS && bp.mtl_store_action == 3u,
            "StoreAndMultisampleResolve");

    require(mglLowerBuildMsaaBlitPlan(&blit, 4u, 1u, true, false, false, &bp) == 0,
            "integer plane resolve ok");
    require(bp.action == MGL_MSAA_ACTION_EMULATED_PLANE_RESOLVE && bp.requires_shader_resolve,
            "emulated plane resolve for integer MSAA");

    require(mglLowerBuildMsaaBlitPlan(&blit, 1u, 4u, false, false, false, &bp) == -1,
            "1x -> 4x rejected per GL spec");

    printf("  [PASS] lower_msaa (sample clamp + state + Metal/emulated-plane resolve)\n");
}

static void test_lower_query_xfb(void)
{
    MGLGpuQueryPlan qp;
    require(mglLowerBuildGpuQueryPlan(0x8914u /* GL_SAMPLES_PASSED */, 5u, &qp) == 0, "samples");
    require(qp.mechanism == MGL_GPU_QUERY_VISIBILITY_BUFFER &&
            qp.visibility_mode == MGL_VISIBILITY_COUNTING &&
            qp.result_byte_offset == 40u && !qp.requires_cpu_flush, "counting visibility");

    require(mglLowerBuildGpuQueryPlan(0x8C2Fu /* GL_ANY_SAMPLES_PASSED */, 2u, &qp) == 0, "any");
    require(qp.visibility_mode == MGL_VISIBILITY_BOOLEAN && qp.result_byte_offset == 16u, "bool");

    require(mglLowerBuildGpuQueryPlan(0x8C88u /* GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN */, 1u, &qp) == 0,
            "xfb prims");
    require(qp.mechanism == MGL_GPU_QUERY_ATOMIC_COUNTER_BLIT && !qp.requires_cpu_flush, "atomic blit");

    require(mglLowerBuildGpuQueryPlan(0x8E28u /* GL_TIMESTAMP */, 3u, &qp) == 0, "timestamp");
    require(qp.mechanism == MGL_GPU_QUERY_COUNTER_SAMPLE_BUFFER &&
            !qp.needs_begin_sample && qp.needs_end_sample, "counter sample buffer");

    MGLGpuXfbScatterPlan xp;
    require(mglLowerBuildXfbScatterPlan(200u, 4u, 2u, 32u, true, &xp) == 0, "gs xfb scatter");
    require(xp.needs_scatter_compact && xp.scatter_grid_x == 4u &&
            xp.temp_buffer_bytes == 200u * 4u * 32u, "scatter grid & staging bytes");

    require(mglLowerBuildXfbScatterPlan(200u, 3u, 2u, 32u, false, &xp) == 0, "vs xfb direct");
    require(!xp.needs_scatter_compact && xp.temp_buffer_bytes == 0u, "no scatter for VS-only XFB");

    printf("  [PASS] lower_query_xfb (GPU visibility/atomic/counter queries + GS/VS XFB)\n");
}

int main(void)
{
    printf("=== test_lowering_p4 ===\n");
    test_lower_tess();
    test_lower_quads();
    test_lower_msaa();
    test_lower_query_xfb();
    printf("ALL PHASE 4.2 PURE LOWERING TESTS PASSED.\n");
    return 0;
}
