/* SPDX-License-Identifier: LGPL-3.0-only
 * GPU-free unit tests for Phase 4 lower_mesh_gs and Phase 6 compile_service.
 */
#include "compile_service.h"
#include "lower_mesh_gs.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void test_lower_mesh_gs(void) {
    /* Verify primitive counts across all GL topologies. */
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_POINTS, 5) == 5);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_LINES, 7) == 3);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_LINE_STRIP, 5) == 4);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_LINE_LOOP, 5) == 5);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_TRIANGLES, 9) == 3);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_TRIANGLE_STRIP, 5) == 3);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_TRIANGLE_FAN, 5) == 3);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_QUADS, 8) == 4);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_LINES_ADJACENCY, 8) == 2);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_LINE_STRIP_ADJACENCY, 6) == 3);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_TRIANGLES_ADJACENCY, 12) == 2);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_TRIANGLE_STRIP_ADJACENCY, 8) == 2);
    assert(mglLowerMeshGSPrimitiveCount(MGL_PRIM_TRIANGLES, 2) == 0);

    MGLBlockVertexInput vtx;
    memset(&vtx, 0, sizeof(vtx));
    vtx.enabled_attrib_mask = (1u << 0) | (1u << 2);
    vtx.attribs[0].binding_index = 0;
    vtx.attribs[0].size = 3;
    vtx.attribs[0].relative_offset = 0;
    vtx.attribs[0].flags = 1u; /* enabled, float */
    vtx.attribs[2].binding_index = 1;
    vtx.attribs[2].size = 4;
    vtx.attribs[2].relative_offset = 12;
    vtx.attribs[2].flags = (1u << 0) | (1u << 2); /* enabled, integer */
    vtx.bindings[0].stride = 32;
    vtx.bindings[0].offset = 64;
    vtx.bindings[1].stride = 48;
    vtx.bindings[1].offset = 0;
    vtx.bindings[1].divisor = 1;

    MGLMeshGSDrawInput draw = {0};
    draw.prim_mode = MGL_PRIM_TRIANGLES;
    draw.indexed = 1;
    draw.index_size = 4;
    draw.vertex_count = 30;
    draw.instance_count = 2;
    draw.base_vertex = 100;
    draw.base_instance = 3;

    MGLMeshGSProgramMeta meta = {0};
    meta.invocations = 4;
    meta.max_output_vertices = 64;
    meta.xfb_enable = 1;

    MGLMeshGSDispatchPlan plan;
    assert(mglLowerBuildMeshGSPlan(&draw, &vtx, &meta, &plan) == 0);
    assert(!plan.empty_draw);
    assert(plan.input_primitive_count == 10);
    assert(plan.grid_x == 10 && plan.grid_y == 4 && plan.grid_z == 2);
    assert(plan.mesh_tg_x == 32 && plan.object_tg_x == 1);
    assert(plan.params.base_vertex == 100);
    assert(plan.params.invocations == 4);
    assert(plan.params.xfb_enable == 1);
    assert(plan.params.attribs[0].stride == 32 && plan.params.attribs[0].offset == 64);
    assert(plan.params.attribs[0].format_kind == 0 && plan.params.attribs[0].components == 3);
    assert(plan.params.attribs[2].buffer_slot == 1 && plan.params.attribs[2].divisor == 1);
    assert(plan.params.attribs[2].format_kind == 2 && plan.params.attribs[2].offset == 12);

    printf("  [PASS] lower_mesh_gs (12 topologies + MGLMeshGSParams + dispatch grid)\n");
}

static int mock_compile_backend(void *user,
                                const MGLCompileJobDesc *desc,
                                uint8_t **out_bytes,
                                size_t *out_size,
                                char **out_error_log) {
    (void)user;
    if (desc->source && strstr(desc->source, "FAIL") != NULL) {
        *out_error_log = strdup("mock syntax error");
        return -1;
    }
    const size_t n = 16u;
    uint8_t *buf = (uint8_t *)malloc(n);
    memcpy(buf, "MTLB_MOCK_AIR_28", n);
    *out_bytes = buf;
    *out_size = n;
    return 0;
}

static void test_compile_service(void) {
    char tmp_dir[] = "/tmp/mgl_compile_cache_XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);

    /* 1. Fresh service: compiles shader, writes disk cache, hits mem cache on repeat. */
    MGLCompileService *svc1 = mglCompileServiceCreate(2, tmp_dir, mock_compile_backend, NULL);
    assert(svc1 != NULL);

    const char *src_ok = "#version 460 core\nvoid main(){}";
    const char *src_bad = "#version 460 core\nFAIL";
    MGLCompileJobDesc j_ok = {src_ok, strlen(src_ok), 0, 0x1, 28};
    MGLCompileJobDesc j_bad = {src_bad, strlen(src_bad), 4, 0x1, 28};

    MGLCompileTicket t1 = mglCompileServiceSubmit(svc1, &j_ok);
    MGLCompileResult r1;
    assert(mglCompileServiceWait(svc1, t1, &r1));
    assert(r1.success && !r1.from_mem_cache && !r1.from_disk_cache);
    assert(r1.metallib_size == 16 && memcmp(r1.metallib_bytes, "MTLB_MOCK_AIR_28", 16) == 0);
    mglCompileResultFree(&r1);

    /* Repeat same shader -> in-memory cache hit! */
    MGLCompileTicket t2 = mglCompileServiceSubmit(svc1, &j_ok);
    MGLCompileResult r2;
    assert(mglCompileServiceWait(svc1, t2, &r2));
    assert(r2.success && r2.from_mem_cache && !r2.from_disk_cache);
    mglCompileResultFree(&r2);

    /* Failing shader -> error log preserved. */
    MGLCompileTicket t3 = mglCompileServiceSubmit(svc1, &j_bad);
    MGLCompileResult r3;
    assert(mglCompileServiceWait(svc1, t3, &r3));
    assert(!r3.success && r3.error_log && strstr(r3.error_log, "mock syntax error"));
    mglCompileResultFree(&r3);

    MGLCompileServiceStats st1 = mglCompileServiceGetStats(svc1);
    assert(st1.jobs_compiled == 1 && st1.mem_cache_hits == 1 &&
           st1.disk_cache_writes == 1 && st1.compile_failures == 1);
    mglCompileServiceDestroy(svc1);

    /* 2. Cold restart with same disk cache dir -> disk cache hit, 0 compiles! */
    MGLCompileService *svc2 = mglCompileServiceCreate(2, tmp_dir, mock_compile_backend, NULL);
    MGLCompileTicket t4 = mglCompileServiceSubmit(svc2, &j_ok);
    MGLCompileResult r4;
    assert(mglCompileServiceWait(svc2, t4, &r4));
    assert(r4.success && !r4.from_mem_cache && r4.from_disk_cache);
    assert(r4.metallib_size == 16);
    mglCompileResultFree(&r4);

    MGLCompileServiceStats st2 = mglCompileServiceGetStats(svc2);
    assert(st2.jobs_compiled == 0 && st2.disk_cache_hits == 1);

    /* 3. Concurrent duplicate submits for a cold shader coalesce to 1 compile. */
    const char *src_dup = "#version 460\nvoid main() { gl_Position = vec4(1.0); }\n";
    MGLCompileJobDesc j_dup = { src_dup, strlen(src_dup), 0u, 1u, 1u };
    MGLCompileTicket dup_tickets[8];
    for (int i = 0; i < 8; i++) {
        dup_tickets[i] = mglCompileServiceSubmit(svc2, &j_dup);
        assert(dup_tickets[i] != 0u);
    }
    for (int i = 0; i < 8; i++) {
        MGLCompileResult rd;
        assert(mglCompileServiceWait(svc2, dup_tickets[i], &rd));
        assert(rd.success && rd.metallib_size == 16);
        mglCompileResultFree(&rd);
    }
    MGLCompileServiceStats st3 = mglCompileServiceGetStats(svc2);
    assert(st3.jobs_compiled == 1);
    mglCompileServiceDestroy(svc2);

    /* Clean up temporary cache directory */
    char rm_cmd[256];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", tmp_dir);
    (void)system(rm_cmd);

    printf("  [PASS] compile_service (async pool + mem cache + atomic disk cache + error log)\n");
}

int main(void) {
    printf("=== test_mesh_gs_and_compiler ===\n");
    test_lower_mesh_gs();
    test_compile_service();
    printf("ALL MESH GS & COMPILE SERVICE TESTS PASSED.\n");
    return 0;
}
