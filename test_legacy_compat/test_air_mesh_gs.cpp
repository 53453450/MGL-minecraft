/* SPDX-License-Identifier: LGPL-3.0-only */
/*
 * Phase 4.1 unit test: AIR 2.8 Mesh / Object Shader GS backend.
 * Exercises:
 *   1. Points -> Triangle Strip (billboard quad, VS inlined, !air.mesh)
 *   2. Triangles -> Line Strip (per-primitive gl_Layer / gl_ViewportIndex / gl_PrimitiveID)
 *   3. Multi-invocation GS (invocations = 4 -> emits MTLB_FN_OBJECT + MTLB_FN_MESH)
 *   4. GS + XFB + GL_RASTERIZER_DISCARD (atomic XFB store + set_primitive_count(0))
 *   5. VS + TCS + TES + GS 4-stage TES ring-pull mode (from_tess_ring = 1)
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "mgl_air_mesh_gs_abi.h"
#include "mgl_shader_abi.h"

extern "C" int mglSyntheticSamplerUniformLocation(int stage, int res_type,
                                                  unsigned int index) {
    (void)stage;
    (void)res_type;
    (void)index;
    return -1;
}

static void require(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static bool hasSubstr(const std::string &hay, const char *needle) {
    return hay.find(needle) != std::string::npos;
}

static bool hasBytes(const unsigned char *buf, size_t len, const char *needle, size_t nlen) {
    if (nlen == 0 || nlen > len) return false;
    for (size_t i = 0; i + nlen <= len; ++i) {
        if (std::memcmp(buf + i, needle, nlen) == 0) return true;
    }
    return false;
}

static std::string decodeIR(const MGLMeshGSCompileResult &res) {
    char *txt = mglAirMetallibToIRText(res.metallib_bytes, res.metallib_size);
    require(txt != nullptr, "mglAirMetallibToIRText returned null");
    std::string out(txt);
    std::free(txt);
    return out;
}

int main() {
    std::printf("=== test_air_mesh_gs ===\n");

    const char *kSimpleVS = R"GLSL(
#version 410 core
layout(location = 0) in vec4 aPos;
void main() {
    gl_Position = aPos;
}
)GLSL";

    /* 1. Points -> Triangle Strip (billboard quad expansion) */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(triangle_strip, max_vertices = 4) out;
out vec2 vUV;
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = p + vec4(-0.5, -0.5, 0.0, 0.0); vUV = vec2(0.0, 0.0); EmitVertex();
    gl_Position = p + vec4( 0.5, -0.5, 0.0, 0.0); vUV = vec2(1.0, 0.0); EmitVertex();
    gl_Position = p + vec4(-0.5,  0.5, 0.0, 0.0); vUV = vec2(0.0, 1.0); EmitVertex();
    gl_Position = p + vec4( 0.5,  0.5, 0.0, 0.0); vUV = vec2(1.0, 1.0); EmitVertex();
    EndPrimitive();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        int rc = mglAirCompileMeshGS(&opt, &res, err, sizeof(err));
        if (rc != 0) std::fprintf(stderr, "err: %s\n", err);
        require(rc == 0, "billboard GS compile succeeded");
        require(res.metallib_bytes != nullptr && res.metallib_size > 88, "valid metallib size");
        require(std::memcmp(res.metallib_bytes, "MTLB", 4) == 0, "MTLB magic");
        require(res.output_topology == MGL_MESH_GS_OUT_TRIANGLES, "triangle output topology");
        require(res.max_output_vertices == 4u, "max_vertices == 4");
        require(res.max_output_primitives == 2u, "max_primitives == 2");
        require(res.has_object_shader == 0u, "no object shader for invocations == 1");
        require(res.output_varying_count == 1u, "1 output varying (vUV)");
        require(std::strcmp(res.mesh_fn_name, "mgl_mesh_gs_main") == 0, "mesh_fn_name");

        /* Check TYPE tag == 8 (MTLB_FN_MESH) in metallib header records. */
        const char meshTypeTag[7] = {'T', 'Y', 'P', 'E', 1, 0, 8};
        require(hasBytes(res.metallib_bytes, res.metallib_size, meshTypeTag, 7),
                "MTLB TYPE tag == MTLB_FN_MESH (8)");

        std::string ir = decodeIR(res);
        require(hasSubstr(ir, "!air.mesh"), "IR contains !air.mesh");
        require(hasSubstr(ir, "air.mesh.topology.triangle"), "IR has triangle topology");
        require(hasSubstr(ir, "air.mesh.set_vertex"), "IR calls air.mesh.set_vertex");
        require(hasSubstr(ir, "air.mesh.set_index"), "IR calls air.mesh.set_index");
        require(hasSubstr(ir, "air.mesh.set_primitive_count"), "IR calls air.mesh.set_primitive_count");
        require(hasSubstr(ir, "mgl_vs_inlined_helper"), "VS helper inlined in mesh module");
        require(hasSubstr(ir, "air.user_attribute"), "IR has user varying metadata");

        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] billboard_quad (points -> triangle_strip, !air.mesh, VS inlined)\n");
    }

    /* 2. Triangles -> Line Strip with gl_Layer / gl_ViewportIndex / gl_PrimitiveID */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(triangles) in;
layout(line_strip, max_vertices = 4) out;
void main() {
    gl_Layer = 1;
    gl_ViewportIndex = 2;
    gl_PrimitiveID = gl_PrimitiveIDIn;
    for (int i = 0; i < 3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "wireframe GS compile succeeded");
        require(res.output_topology == MGL_MESH_GS_OUT_LINES, "line output topology");
        require(res.uses_layer == 1u && res.uses_viewport_index == 1u && res.uses_primitive_id == 1u,
                "per-primitive builtin detection");
        std::string ir = decodeIR(res);
        require(hasSubstr(ir, "air.mesh.topology.line"), "IR has line topology");
        require(hasSubstr(ir, "air.mesh.set_primitive"), "IR calls air.mesh.set_primitive");
        require(hasSubstr(ir, "air.render_target_array_index"), "IR has layer metadata");
        require(hasSubstr(ir, "air.viewport_array_index"), "IR has viewport metadata");
        require(hasSubstr(ir, "air.primitive_id"), "IR has primitive_id metadata");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] per_primitive_outputs (line_strip + layer/viewport/primitive_id)\n");
    }

    /* 3. Multi-invocation GS -> Object + Mesh dual-function metallib */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(triangles, invocations = 4) in;
layout(triangle_strip, max_vertices = 3) out;
void main() {
    for (int i = 0; i < 3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "multi-invocation GS compile succeeded");
        require(res.invocations == 4u, "invocations == 4");
        require(res.has_object_shader == 1u, "object shader emitted");
        require(std::strcmp(res.object_fn_name, "mgl_object_gs_main") == 0, "object_fn_name");

        const char objTypeTag[7] = {'T', 'Y', 'P', 'E', 1, 0, 7};
        const char meshTypeTag[7] = {'T', 'Y', 'P', 'E', 1, 0, 8};
        require(hasBytes(res.metallib_bytes, res.metallib_size, objTypeTag, 7),
                "MTLB TYPE tag == MTLB_FN_OBJECT (7)");
        require(hasBytes(res.metallib_bytes, res.metallib_size, meshTypeTag, 7),
                "MTLB TYPE tag == MTLB_FN_MESH (8)");

        /* Function 0 in the dual metallib is mgl_object_gs_main. */
        std::string objIR = decodeIR(res);
        require(hasSubstr(objIR, "!air.object"), "object IR contains !air.object");
        require(hasSubstr(objIR, "air.object.set_threadgroups_per_grid"),
                "object IR sets mesh threadgroups");
        require(hasSubstr(objIR, "air.payload"), "object IR declares air.payload");

        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] multi_invocation (invocations=4 -> !air.object + !air.mesh bundle)\n");
    }

    /* 4. GS + XFB + GL_RASTERIZER_DISCARD */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    gl_Position = gl_in[0].gl_Position;
    EmitVertex();
    EndPrimitive();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        opt.xfb_enable = 1u;
        opt.raster_discard = 1u;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "GS+XFB+discard compile succeeded");
        std::string ir = decodeIR(res);
        require(hasSubstr(ir, "air.mesh.topology.point"), "point topology");
        require(hasSubstr(ir, "mgl_mesh_gs_xfb_buf"), "XFB buffer bound");
        require(hasSubstr(ir, "atomicrmw add"), "atomic XFB counter");
        require(hasSubstr(ir, "call void @air.mesh.set_primitive_count(i32 0)"),
                "raster_discard forces primitive_count == 0");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] gs_xfb_discard (atomic XFB capture + set_primitive_count(0))\n");
    }

    /* 5. VS + TCS + TES + GS 4-stage TES ring-pull mode */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
void main() {
    for (int i = 0; i < 3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = nullptr;
        opt.gs_glsl = gs;
        opt.from_tess_ring = 1u;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "TES+GS ring-pull compile succeeded");
        std::string ir = decodeIR(res);
        require(hasSubstr(ir, "mgl_tess_ring_buf"), "TES ring buffer bound at slot 30");
        require(!hasSubstr(ir, "mgl_vs_inlined_helper"), "no VS helper in TES ring-pull mode");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] tess_ring_pull (VS+TCS+TES+GS 4-stage linkage)\n");
    }

    std::printf("ALL AIR 2.8 MESH GS COMPILER TESTS PASSED.\n");
    return 0;
}
