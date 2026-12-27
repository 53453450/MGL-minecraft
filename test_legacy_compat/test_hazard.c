/* SPDX-License-Identifier: LGPL-3.0-only
 * GPU-free unit test for backend/resource_table, backend/hazard_tracker,
 * and backend/encoder_shadow (dry-run dedup verification).
 */
#include "encoder_shadow.h"
#include "hazard_tracker.h"
#include "resource_table.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void test_resource_table(void) {
    MGLResourceTable *tbl = mglResourceTableCreate(4);
    assert(tbl != NULL);
    assert(mglResourceTableLiveCount(tbl) == 0);

    int dummy_a = 1, dummy_b = 2, dummy_c = 3;
    MGLResourceId id_a = mglResourceTableAlloc(tbl, MGL_RES_BUFFER, &dummy_a, 1024, true);
    MGLResourceId id_b = mglResourceTableAlloc(tbl, MGL_RES_TEXTURE, &dummy_b, 4096, false);
    assert(id_a != MGL_RESOURCE_ID_INVALID);
    assert(id_b != MGL_RESOURCE_ID_INVALID);
    assert(mglResourceTableLiveCount(tbl) == 2);

    MGLBackendResource *ra = mglResourceTableGet(tbl, id_a);
    assert(ra != NULL);
    assert(ra->kind == MGL_RES_BUFFER);
    assert(ra->mtl_object == &dummy_a);
    assert(mglResourceTableGetObject(tbl, id_a) == &dummy_a);
    assert(ra->size_bytes == 1024);
    assert(ra->pin_shared == true);
    ra->last_used_timeline = 42;

    /* Buffer renaming: swap underlying object on same ResourceId. */
    void *old_obj = NULL;
    MGLTimelineValue old_tl = 0;
    const uint64_t epoch0 = mglResourceTableReplaceEpoch(tbl);
    assert(mglResourceTableReplaceObject(tbl, id_a, &dummy_c, 2048, &old_obj, &old_tl));
    assert(mglResourceTableReplaceEpoch(tbl) == epoch0 + 1u);
    assert(old_obj == &dummy_a);
    assert(old_tl == 42);
    assert(mglResourceTableGet(tbl, id_a)->mtl_object == &dummy_c);
    assert(mglResourceTableGetObject(tbl, id_a) == &dummy_c);
    assert(mglResourceTableGet(tbl, id_a)->size_bytes == 2048);

    /* Free and verify stale generation is rejected. */
    old_obj = NULL;
    old_tl = 0;
    assert(mglResourceTableFree(tbl, id_a, &old_obj, &old_tl));
    assert(old_obj == &dummy_c);
    assert(mglResourceTableLiveCount(tbl) == 1);
    assert(mglResourceTableGet(tbl, id_a) == NULL);
    assert(mglResourceTableGetObject(tbl, id_a) == NULL);

    /* Re-alloc reuses slot with bumped generation. */
    MGLResourceId id_a2 = mglResourceTableAlloc(tbl, MGL_RES_BUFFER, &dummy_a, 512, false);
    assert(id_a2 != MGL_RESOURCE_ID_INVALID);
    assert(mglResourceIdIndex(id_a2) == mglResourceIdIndex(id_a));
    assert(mglResourceIdGen(id_a2) != mglResourceIdGen(id_a));
    assert(mglResourceTableGet(tbl, id_a) == NULL);
    assert(mglResourceTableGet(tbl, id_a2) != NULL);
    assert(mglResourceTableGetObject(tbl, id_a2) == &dummy_a);

    /* Cross-page allocation (>1024 slots) works lock-free. */
    MGLResourceId last_id = MGL_RESOURCE_ID_INVALID;
    for (int i = 0; i < 1200; ++i) {
        last_id = mglResourceTableAlloc(tbl, MGL_RES_BUFFER, &dummy_b, 64, false);
        assert(last_id != MGL_RESOURCE_ID_INVALID);
    }
    assert(mglResourceTableGetObject(tbl, last_id) == &dummy_b);

    mglResourceTableDestroy(tbl);
    printf("  [PASS] resource_table (alloc/rename/stale-gen/reuse)\n");
}

static int g_alias_root_tag = 0;
static void *test_alias_root_fn(void *mtl_obj) {
    /* Odd-valued tags report &g_alias_root_tag as shared root; others report self. */
    if (mtl_obj && ((*(const int *)mtl_obj) & 1) != 0) {
        return &g_alias_root_tag;
    }
    return mtl_obj;
}

static void test_resource_table_alias_root(void) {
    MGLResourceTable *tbl = mglResourceTableCreate(8);
    assert(tbl != NULL);
    mglResourceTableSetAliasRootFn(tbl, test_alias_root_fn);

    int t1 = 1, t2 = 3, t3 = 4, b1 = 5;
    MGLResourceId id_t1 = mglResourceTableAlloc(tbl, MGL_RES_TEXTURE, &t1, 64, false);
    MGLResourceId id_t2 = mglResourceTableAlloc(tbl, MGL_RES_TEXTURE, &t2, 64, false);
    MGLResourceId id_t3 = mglResourceTableAlloc(tbl, MGL_RES_TEXTURE, &t3, 64, false);
    MGLResourceId id_b1 = mglResourceTableAlloc(tbl, MGL_RES_BUFFER, &b1, 64, false);

    assert(mglResourceTableGetAliasRoot(tbl, id_t1) == &g_alias_root_tag);
    assert(mglResourceTableGetAliasRoot(tbl, id_t2) == &g_alias_root_tag);
    assert(mglResourceTableGetAliasRoot(tbl, id_t3) == &t3);
    assert(mglResourceTableGetAliasRoot(tbl, id_b1) == NULL);

    /* ReplaceObject updates cached alias root. */
    void *old_obj = NULL;
    MGLTimelineValue old_tl = 0;
    assert(mglResourceTableReplaceObject(tbl, id_t3, &t2, 128, &old_obj, &old_tl));
    assert(mglResourceTableGetAliasRoot(tbl, id_t3) == &g_alias_root_tag);

    /* Free and FreeImmediate clear cached alias root. */
    assert(mglResourceTableFree(tbl, id_t1, &old_obj, &old_tl));
    assert(mglResourceTableGetAliasRoot(tbl, id_t1) == NULL);
    assert(mglResourceTableFreeImmediate(tbl, id_t2));
    assert(mglResourceTableGetAliasRoot(tbl, id_t2) == NULL);

    mglResourceTableDestroy(tbl);
    printf("  [PASS] resource_table_alias_root\n");
}

static MGLLoweredOp make_render_op(MGLBlockId fbo_id,
                                   MGLResourceId tex_read,
                                   MGLResourceId tex_write,
                                   MGLResourceId ssbo_write,
                                   MGLResourceId ssbo_read) {
    MGLLoweredOp op;
    memset(&op, 0, sizeof(op));
    op.kind = MGL_OP_RENDER_DRAW;
    op.sv.blk[MGL_BLK_FRAMEBUFFER] = fbo_id;
    uint32_t n = 0;
    if (tex_write != MGL_RESOURCE_ID_INVALID) {
        op.usages[n++] = (MGLResourceUsage){tex_write, 0, 0, MGL_ACCESS_WRITE_RT};
    }
    if (tex_read != MGL_RESOURCE_ID_INVALID) {
        op.usages[n++] = (MGLResourceUsage){tex_read, 0, 0, MGL_ACCESS_READ_FS};
    }
    if (ssbo_write != MGL_RESOURCE_ID_INVALID) {
        op.usages[n++] = (MGLResourceUsage){ssbo_write, 0, 0, MGL_ACCESS_WRITE_STORAGE};
    }
    if (ssbo_read != MGL_RESOURCE_ID_INVALID) {
        op.usages[n++] = (MGLResourceUsage){ssbo_read, 0, 0, MGL_ACCESS_READ_VS};
    }
    op.usage_count = n;
    return op;
}

static void test_hazard_tracker(void) {
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    assert(ht != NULL);
    mglHazardTrackerBeginCommandBuffer(ht);

    MGLResourceId rt_tex = mglResourceIdMake(1, 1);
    MGLResourceId ssbo   = mglResourceIdMake(2, 1);
    MGLResourceId vbo    = mglResourceIdMake(3, 1);

    /* 1. First render op: writes rt_tex. Starts pass 1 (no split). */
    MGLLoweredOp op1 = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                      MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction a1 = mglHazardTrackerPrepareOp(ht, &op1);
    assert(!a1.need_end_pass);
    assert(a1.target_pass_kind == MGL_PASS_RENDER);
    assert(a1.new_pass_id == 1);

    /* 2. Same FBO, writes SSBO (no conflict with rt_tex): stays in pass 1. */
    MGLLoweredOp op2 = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                      ssbo, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction a2 = mglHazardTrackerPrepareOp(ht, &op2);
    assert(!a2.need_end_pass);
    assert(!a2.need_memory_barrier_buffers);
    assert(a2.new_pass_id == 1);

    /* 3. Same pass, reads SSBO that op2 wrote: intra-pass buffer memory barrier! */
    MGLLoweredOp op3 = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                      MGL_RESOURCE_ID_INVALID, ssbo);
    MGLHazardAction a3 = mglHazardTrackerPrepareOp(ht, &op3);
    assert(!a3.need_end_pass);
    assert(a3.need_memory_barrier_buffers);
    assert(a3.new_pass_id == 1);

    /* 4. Reads rt_tex as sampled texture (RAW RT -> Sample): MUST split render pass! */
    MGLLoweredOp op4 = make_render_op(10, rt_tex, MGL_RESOURCE_ID_INVALID,
                                      MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction a4 = mglHazardTrackerPrepareOp(ht, &op4);
    assert(a4.need_end_pass);
    assert(a4.target_pass_kind == MGL_PASS_RENDER);
    assert(a4.new_pass_id == 2);

    /* 5. FBO change (10 -> 20): MUST split render pass! */
    MGLLoweredOp op5 = make_render_op(20, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID,
                                      MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction a5 = mglHazardTrackerPrepareOp(ht, &op5);
    assert(a5.need_end_pass);
    assert(a5.new_pass_id == 3);

    /* 6. Compute dispatch after Render: MUST split to Compute pass. */
    MGLLoweredOp comp_op;
    memset(&comp_op, 0, sizeof(comp_op));
    comp_op.kind = MGL_OP_COMPUTE_DISPATCH;
    comp_op.usages[0] = (MGLResourceUsage){vbo, 0, 0, MGL_ACCESS_WRITE_STORAGE};
    comp_op.usage_count = 1;
    MGLHazardAction a6 = mglHazardTrackerPrepareOp(ht, &comp_op);
    assert(a6.need_end_pass);
    assert(a6.target_pass_kind == MGL_PASS_COMPUTE);
    assert(a6.new_pass_id == 4);

    /* 7. Blit copy after Compute: MUST split to Blit pass. */
    MGLLoweredOp blit_op;
    memset(&blit_op, 0, sizeof(blit_op));
    blit_op.kind = MGL_OP_BLIT_COPY_BUFFER;
    blit_op.usages[0] = (MGLResourceUsage){vbo, 0, 0, MGL_ACCESS_BLIT_READ};
    blit_op.usage_count = 1;
    MGLHazardAction a7 = mglHazardTrackerPrepareOp(ht, &blit_op);
    assert(a7.need_end_pass);
    assert(a7.target_pass_kind == MGL_PASS_BLIT);
    assert(a7.new_pass_id == 5);

    /* 8. Paranoid mode: splits every single op. */
    mglHazardTrackerSetParanoid(ht, true);
    MGLLoweredOp op8 = make_render_op(20, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID,
                                      MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction a8 = mglHazardTrackerPrepareOp(ht, &op8);
    assert(a8.need_end_pass);
    MGLHazardAction a9 = mglHazardTrackerPrepareOp(ht, &op8);
    assert(a9.need_end_pass);
    assert(a9.new_pass_id == a8.new_pass_id + 1);

    /* 9. New CB resets flat table via cb_gen; MGL_OP_RENDER_TESS is tracked as MGL_PASS_RENDER. */
    mglHazardTrackerSetParanoid(ht, false);
    mglHazardTrackerBeginCommandBuffer(ht);
    MGLLoweredOp tess1 = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                        MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    tess1.kind = MGL_OP_RENDER_TESS;
    MGLHazardAction at1 = mglHazardTrackerPrepareOp(ht, &tess1);
    assert(!at1.need_end_pass);
    assert(at1.target_pass_kind == MGL_PASS_RENDER);
    assert(at1.new_pass_id == 1);
    MGLLoweredOp tess2 = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                        MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    tess2.kind = MGL_OP_RENDER_TESS;
    MGLHazardAction at2 = mglHazardTrackerPrepareOp(ht, &tess2);
    assert(!at2.need_end_pass);
    assert(at2.target_pass_kind == MGL_PASS_RENDER);
    assert(at2.new_pass_id == 1);
    MGLLoweredOp tess_read = make_render_op(10, rt_tex, MGL_RESOURCE_ID_INVALID,
                                            MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction at3 = mglHazardTrackerPrepareOp(ht, &tess_read);
    assert(at3.need_end_pass);
    assert(at3.new_pass_id == 2);

    /* 10. Self-feedback passes:
     *     - Prior non-feedback WRITE_RT -> self-feedback READ_FS|WRITE_RT splits.
     *     - Consecutive self-feedback READ_FS|WRITE_RT draws stay in one pass.
     *     - MGL_OP_MEMORY_BARRIER with arg0=2u splits/barriers during a feedback pass. */
    mglHazardTrackerBeginCommandBuffer(ht);
    MGLLoweredOp wr_only = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                          MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction af0 = mglHazardTrackerPrepareOp(ht, &wr_only);
    assert(!af0.need_end_pass);
    assert(af0.new_pass_id == 1);

    MGLLoweredOp fb1 = make_render_op(10, rt_tex, rt_tex,
                                      MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID);
    /* Merge into single subresource usage with READ_FS | WRITE_RT like lower_packet does. */
    fb1.usages[0].res_id = rt_tex;
    fb1.usages[0].mip = 0;
    fb1.usages[0].layer = 0;
    fb1.usages[0].access_mask = MGL_ACCESS_READ_FS | MGL_ACCESS_WRITE_RT;
    fb1.usage_count = 1;
    MGLHazardAction af1 = mglHazardTrackerPrepareOp(ht, &fb1);
    assert(af1.need_end_pass);
    assert(af1.new_pass_id == 2);

    MGLHazardAction af2 = mglHazardTrackerPrepareOp(ht, &fb1);
    assert(!af2.need_end_pass);
    assert(af2.new_pass_id == 2);

    MGLLoweredOp tex_bar;
    memset(&tex_bar, 0, sizeof(tex_bar));
    tex_bar.kind = MGL_OP_MEMORY_BARRIER;
    tex_bar.arg0 = 2u; /* GL_TEXTURE_FETCH_BARRIER_BIT */
    MGLHazardAction af_bar = mglHazardTrackerPrepareOp(ht, &tex_bar);
    assert(af_bar.need_memory_barrier_textures);

    /* 11. Barrier precision regressions:
     *     - Pass split (FBO change, Render->Compute, Clear, EndPass) after
     *       WRITE_STORAGE must NOT emit a redundant memory barrier on the new encoder.
     *     - Intra-pass storage RAW emits barrier once; subsequent readers do not re-emit.
     *     - Read-only SSBOs (READ_FS only) across consecutive draws emit zero barriers.
     *     - Compute MGL_OP_MEMORY_BARRIER deduplicates consecutive barriers and skips
     *       barriers before any dispatch has executed in the compute encoder. */
    mglHazardTrackerBeginCommandBuffer(ht);
    MGLLoweredOp w_ssbo = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                         ssbo, MGL_RESOURCE_ID_INVALID);
    MGLHazardAction bp1 = mglHazardTrackerPrepareOp(ht, &w_ssbo);
    assert(!bp1.need_end_pass && !bp1.need_memory_barrier_buffers && !bp1.need_memory_barrier_textures);

    /* FBO switch (10 -> 20) while reading ssbo: splits pass, ZERO memory barrier on new encoder. */
    MGLLoweredOp r_ssbo_fbo20 = make_render_op(20, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID,
                                               MGL_RESOURCE_ID_INVALID, ssbo);
    MGLHazardAction bp2 = mglHazardTrackerPrepareOp(ht, &r_ssbo_fbo20);
    assert(bp2.need_end_pass);
    assert(!bp2.need_memory_barrier_buffers && !bp2.need_memory_barrier_textures);

    /* Consecutive read-only SSBO draws in same pass: zero barriers. */
    MGLHazardAction bp2b = mglHazardTrackerPrepareOp(ht, &r_ssbo_fbo20);
    assert(!bp2b.need_end_pass);
    assert(!bp2b.need_memory_barrier_buffers && !bp2b.need_memory_barrier_textures);

    /* Write ssbo in FBO 20, then Render->Compute reading ssbo: splits pass, ZERO barrier on compute encoder. */
    MGLLoweredOp w_ssbo_fbo20 = make_render_op(20, MGL_RESOURCE_ID_INVALID, MGL_RESOURCE_ID_INVALID,
                                               ssbo, MGL_RESOURCE_ID_INVALID);
    (void)mglHazardTrackerPrepareOp(ht, &w_ssbo_fbo20);
    MGLLoweredOp c_read_ssbo;
    memset(&c_read_ssbo, 0, sizeof(c_read_ssbo));
    c_read_ssbo.kind = MGL_OP_COMPUTE_DISPATCH;
    c_read_ssbo.usages[0] = (MGLResourceUsage){ssbo, 0, 0, MGL_ACCESS_READ_CS};
    c_read_ssbo.usage_count = 1;
    MGLHazardAction bp3 = mglHazardTrackerPrepareOp(ht, &c_read_ssbo);
    assert(bp3.need_end_pass && bp3.target_pass_kind == MGL_PASS_COMPUTE);
    assert(!bp3.need_memory_barrier_buffers && !bp3.need_memory_barrier_textures);

    /* Compute barrier after dispatch emits once; consecutive identical barrier is a no-op. */
    MGLLoweredOp c_bar_all;
    memset(&c_bar_all, 0, sizeof(c_bar_all));
    c_bar_all.kind = MGL_OP_MEMORY_BARRIER;
    c_bar_all.arg0 = 3u;
    MGLHazardAction cb1 = mglHazardTrackerPrepareOp(ht, &c_bar_all);
    assert(cb1.need_memory_barrier_buffers && cb1.need_memory_barrier_textures);
    MGLHazardAction cb2 = mglHazardTrackerPrepareOp(ht, &c_bar_all);
    assert(!cb2.need_memory_barrier_buffers && !cb2.need_memory_barrier_textures);

    /* New dispatch re-arms compute barrier; split buf (1) then tex (2) emits each once. */
    (void)mglHazardTrackerPrepareOp(ht, &c_read_ssbo);
    MGLLoweredOp c_bar_buf = c_bar_all;
    c_bar_buf.arg0 = 1u;
    MGLLoweredOp c_bar_tex = c_bar_all;
    c_bar_tex.arg0 = 2u;
    MGLHazardAction cb3 = mglHazardTrackerPrepareOp(ht, &c_bar_buf);
    assert(cb3.need_memory_barrier_buffers && !cb3.need_memory_barrier_textures);
    MGLHazardAction cb4 = mglHazardTrackerPrepareOp(ht, &c_bar_tex);
    assert(!cb4.need_memory_barrier_buffers && cb4.need_memory_barrier_textures);
    MGLHazardAction cb5 = mglHazardTrackerPrepareOp(ht, &c_bar_all);
    assert(!cb5.need_memory_barrier_buffers && !cb5.need_memory_barrier_textures);

    /* Intra-pass storage RAW: first reader gets barrier, second reader does NOT re-emit. */
    mglHazardTrackerBeginCommandBuffer(ht);
    (void)mglHazardTrackerPrepareOp(ht, &w_ssbo);
    MGLLoweredOp r_ssbo_fbo10 = make_render_op(10, MGL_RESOURCE_ID_INVALID, rt_tex,
                                               MGL_RESOURCE_ID_INVALID, ssbo);
    MGLHazardAction rr1 = mglHazardTrackerPrepareOp(ht, &r_ssbo_fbo10);
    assert(!rr1.need_end_pass && rr1.need_memory_barrier_buffers);
    MGLHazardAction rr2 = mglHazardTrackerPrepareOp(ht, &r_ssbo_fbo10);
    assert(!rr2.need_end_pass && !rr2.need_memory_barrier_buffers && !rr2.need_memory_barrier_textures);

    /* After explicit mglHazardTrackerEndPass(), next op starts a fresh pass with ZERO barrier. */
    (void)mglHazardTrackerPrepareOp(ht, &w_ssbo);
    mglHazardTrackerEndPass(ht);
    MGLHazardAction after_end = mglHazardTrackerPrepareOp(ht, &r_ssbo_fbo10);
    assert(!after_end.need_end_pass);
    assert(!after_end.need_memory_barrier_buffers && !after_end.need_memory_barrier_textures);

    mglHazardTrackerDestroy(ht);
    printf("  [PASS] hazard_tracker (RT->Sample split, feedback pass, SSBO barrier precision, FBO/Compute/Blit/paranoid)\n");
}

static void test_encoder_shadow(void) {
    MGLEncoderShadow sh;
    memset(&sh, 0, sizeof(sh));
    mglEncoderShadowReset(&sh, NULL); /* dry-run mode */

    int pso1 = 1, pso2 = 2, buf1 = 3, tex1 = 4, samp1 = 5;
    assert(mglEncoderShadowSetPSO(&sh, &pso1) == true);
    assert(mglEncoderShadowSetPSO(&sh, &pso1) == false);
    assert(mglEncoderShadowSetPSO(&sh, &pso2) == true);
    assert(sh.stats.pso_set == 2 && sh.stats.pso_skipped == 1);

    assert(mglEncoderShadowSetBuffer(&sh, MGL_SHADOW_STAGE_VERTEX, 0, &buf1, 0) == true);
    assert(mglEncoderShadowSetBuffer(&sh, MGL_SHADOW_STAGE_VERTEX, 0, &buf1, 0) == false);
    assert(mglEncoderShadowSetBuffer(&sh, MGL_SHADOW_STAGE_VERTEX, 0, &buf1, 64) == true);
    assert(sh.stats.buffer_set == 2 && sh.stats.buffer_skipped == 1);

    assert(mglEncoderShadowSetTexture(&sh, MGL_SHADOW_STAGE_FRAGMENT, 0, &tex1) == true);
    assert(mglEncoderShadowSetTexture(&sh, MGL_SHADOW_STAGE_FRAGMENT, 0, &tex1) == false);
    assert(mglEncoderShadowSetSampler(&sh, MGL_SHADOW_STAGE_FRAGMENT, 0, &samp1) == true);
    assert(mglEncoderShadowSetSampler(&sh, MGL_SHADOW_STAGE_FRAGMENT, 0, &samp1) == false);

    mglEncoderShadowDrawPrimitives(&sh, 3, 0, 3, 1, 0);
    mglEncoderShadowDrawMeshThreadgroups(&sh, 4, 1, 1, 1, 1, 1, 32, 1, 1);
    assert(sh.stats.draw_calls == 1 && sh.stats.mesh_draw_calls == 1);

    /* After reset (new encoder), same PSO must be re-bound! */
    mglEncoderShadowReset(&sh, NULL);
    assert(mglEncoderShadowSetPSO(&sh, &pso2) == true);
    assert(sh.stats.pso_set == 3);

    printf("  [PASS] encoder_shadow (PSO/buf/tex/samp dedup + reset + draw entry points)\n");
}

static void test_hazard_fb_compatible_and_split_reason(void) {
    MGLHazardTracker *ht = mglHazardTrackerCreate(false);
    mglHazardTrackerBeginCommandBuffer(ht);

    MGLLoweredOp op1;
    memset(&op1, 0, sizeof(op1));
    op1.kind = MGL_OP_RENDER_DRAW;
    op1.sv.blk[MGL_BLK_FRAMEBUFFER] = 10u;
    op1.usage_count = 1u;
    op1.usages[0].res_id = 100u;
    op1.usages[0].access_mask = MGL_ACCESS_WRITE_RT;
    MGLHazardAction a1 = mglHazardTrackerPrepareOpEx(ht, &op1, false);
    assert(a1.target_pass_kind == MGL_PASS_RENDER);
    assert(a1.need_end_pass == false);

    /* Different fb_blk marked compatible with no hazard keeps same RenderPass. */
    MGLLoweredOp op2;
    memset(&op2, 0, sizeof(op2));
    op2.kind = MGL_OP_RENDER_DRAW;
    op2.sv.blk[MGL_BLK_FRAMEBUFFER] = 20u;
    op2.usage_count = 1u;
    op2.usages[0].res_id = 100u;
    op2.usages[0].access_mask = MGL_ACCESS_WRITE_RT;
    MGLHazardAction a2 = mglHazardTrackerPrepareOpEx(ht, &op2, true);
    assert(a2.need_end_pass == false);
    assert(a2.split_reason == MGL_HZ_SPLIT_NONE);

    /* Reading written RT still splits with MGL_HZ_SPLIT_HAZARD even when fb_compatible. */
    MGLLoweredOp op3;
    memset(&op3, 0, sizeof(op3));
    op3.kind = MGL_OP_RENDER_DRAW;
    op3.sv.blk[MGL_BLK_FRAMEBUFFER] = 30u;
    op3.usage_count = 1u;
    op3.usages[0].res_id = 100u;
    op3.usages[0].access_mask = MGL_ACCESS_READ_FS;
    MGLHazardAction a3 = mglHazardTrackerPrepareOpEx(ht, &op3, true);
    assert(a3.need_end_pass == true);
    assert(a3.split_reason == MGL_HZ_SPLIT_HAZARD);

    mglHazardTrackerDestroy(ht);
    printf("  [PASS] hazard_fb_compatible_and_split_reason\n");
}

int main(void) {
    printf("=== test_hazard ===\n");
    test_resource_table();
    test_resource_table_alias_root();
    test_hazard_tracker();
    test_hazard_fb_compatible_and_split_reason();
    test_encoder_shadow();
    printf("ALL HAZARD / RESOURCE_TABLE / ENCODER_SHADOW TESTS PASSED.\n");
    return 0;
}
