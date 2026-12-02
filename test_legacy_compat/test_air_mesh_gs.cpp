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

        /* Check TYPE tag == 7 (MTLB_FN_MESH / MTLFunctionTypeMesh) in metallib header records. */
        const char meshTypeTag[7] = {'T', 'Y', 'P', 'E', 1, 0, 7};
        require(hasBytes(res.metallib_bytes, res.metallib_size, meshTypeTag, 7),
                "MTLB TYPE tag == MTLB_FN_MESH (7)");

        std::string ir = decodeIR(res);
        require(hasSubstr(ir, "!air.mesh"), "IR contains !air.mesh");
        require(hasSubstr(ir, "air.triangle"), "IR has triangle topology");
        require(hasSubstr(ir, "air.set_position_mesh"), "IR calls air.set_position_mesh");
        require(hasSubstr(ir, "air.set_index_mesh"), "IR calls air.set_index_mesh");
        require(hasSubstr(ir, "air.set_primitive_count_mesh"), "IR calls air.set_primitive_count_mesh");
        require(hasSubstr(ir, "mgl_vs_inlined_helper"), "VS helper inlined in mesh module");
        require(hasSubstr(ir, "air.mesh_vertex_data"), "IR has user varying metadata");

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
        require(res.body_dynamic == 1u, "viewport and primitive id lowered");
        require(res.uses_layer == 1u && res.uses_viewport_index == 1u && res.uses_primitive_id == 1u,
                "per-primitive builtin detection");
        std::string ir = decodeIR(res);
        require(hasSubstr(ir, "air.line"), "IR has line topology");
        require(hasSubstr(ir, "air.set_render_target_array_index_mesh"), "IR calls layer intrinsic");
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
        require(res.body_dynamic == 1u, "passthrough body lowered");
        require(res.has_object_shader == 1u, "object shader emitted");
        require(std::strcmp(res.object_fn_name, "mgl_object_gs_main") == 0, "object_fn_name");

        const char objTypeTag[7] = {'T', 'Y', 'P', 'E', 1, 0, 8};
        const char meshTypeTag[7] = {'T', 'Y', 'P', 'E', 1, 0, 7};
        require(hasBytes(res.metallib_bytes, res.metallib_size, objTypeTag, 7),
                "MTLB TYPE tag == MTLB_FN_OBJECT (8)");
        require(hasBytes(res.metallib_bytes, res.metallib_size, meshTypeTag, 7),
                "MTLB TYPE tag == MTLB_FN_MESH (7)");

        /* Function 0 in the dual metallib is mgl_object_gs_main. */
        std::string objIR = decodeIR(res);
        require(hasSubstr(objIR, "!air.object"), "object IR contains !air.object");
        require(hasSubstr(objIR, "air.object.set_threadgroups_per_grid"),
                "object IR sets mesh threadgroups");
        require(hasSubstr(objIR, "air.payload"), "object IR declares air.payload");

        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] multi_invocation (invocations=4 -> !air.object + !air.mesh bundle)\n");
    }

    /* gl_InvocationID is the mesh grid Y. The body must lower, not fall back. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
void main() {
    gl_Position = gl_in[0].gl_Position + vec4(float(gl_InvocationID), 0.0, 0.0, 0.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "invocation-id GS compile succeeded");
        require(res.body_dynamic == 1u, "invocation id body lowered");
        require(res.invocations == 2u, "invocations == 2");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] invocation_id (gl_InvocationID offsets the point)\n");
    }

    /* Each invocation reads the input vertex with the same index. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(triangles, invocations = 3) in;
layout(points, max_vertices = 1) out;
void main() {
    gl_Position = gl_in[gl_InvocationID].gl_Position;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "gl_in[gl_InvocationID] compile succeeded");
        require(res.body_dynamic == 1u, "invocation index body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] invocation_index (gl_in[gl_InvocationID])\n");
    }

    /* Only invocation 0 emits. The other invocation keeps a zero primitive count. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
void main() {
    if (gl_InvocationID == 0) {
        gl_Position = gl_in[0].gl_Position;
        EmitVertex();
    }
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "conditional emit compile succeeded");
        require(res.body_dynamic == 1u, "conditional emit body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] invocation_if (emit only when gl_InvocationID == 0)\n");
    }

    /* Both sides emit. The else side runs when the condition is false. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
void main() {
    if (gl_InvocationID == 0) {
        gl_Position = gl_in[0].gl_Position;
        EmitVertex();
    } else {
        gl_Position = gl_in[0].gl_Position + vec4(0.5, 0.0, 0.0, 0.0);
        EmitVertex();
    }
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "if/else emit compile succeeded");
        require(res.body_dynamic == 1u, "if/else emit body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] invocation_else (both sides emit)\n");
    }

    /* Both sides assign the same variable. The value is selected, then
     * one EmitVertex outside the branch uses it. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    if (gl_InvocationID == 0)
        p = gl_in[0].gl_Position;
    else
        p = gl_in[0].gl_Position + vec4(0.5, 0.0, 0.0, 0.0);
    gl_Position = p;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "if/else assign compile succeeded");
        require(res.body_dynamic == 1u, "if/else assign body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] invocation_else_select\n");
    }

    /* Lines in, line_strip out. switch on gl_VertexID, and if/else that
     * each end three line strips. */
    {
        const char *vs = R"GLSL(
#version 410 core
layout(location=0) in vec4 position;
out vec4 vs_gs_color[1];
void main() {
    gl_Position = position;
    switch (gl_VertexID) {
        case 0:
        case 4: vs_gs_color[0] = vec4(1.0, 0.0, 0.0, 0.0); break;
        case 1: vs_gs_color[0] = vec4(0.0, 1.0, 0.0, 0.0); break;
        case 2: vs_gs_color[0] = vec4(0.0, 0.0, 1.0, 0.0); break;
        case 3: vs_gs_color[0] = vec4(0.0, 0.0, 0.0, 1.0); break;
        default: vs_gs_color[0] = vec4(0.0); break;
    }
}
)GLSL";
        const char *gs = R"GLSL(
#version 410 core
layout(lines) in;
layout(line_strip, max_vertices = 6) out;
in vec4 vs_gs_color[2];
out vec4 gs_fs_color;
uniform ivec2 renderingTargetSize;
void main() {
    float dx = 2.0 / float(renderingTargetSize.x);
    float dy = 2.0 / float(renderingTargetSize.y);
    vec4 start_pos = gl_in[0].gl_Position;
    vec4 end_pos = gl_in[1].gl_Position;
    vec4 mid_col = mix(vs_gs_color[0], vs_gs_color[1], 0.5);
    if (start_pos.x != end_pos.x) {
        gl_Position = vec4(-1.0, start_pos.y + dy, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex();
        gl_Position = vec4(1.0, end_pos.y + dy, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex(); EndPrimitive();
        gl_Position = vec4(-1.0, start_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex();
        gl_Position = vec4(1.0, end_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex(); EndPrimitive();
        gl_Position = vec4(-1.0, start_pos.y - dy, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex();
        gl_Position = vec4(1.0, end_pos.y - dy, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex(); EndPrimitive();
    } else {
        gl_Position = vec4(start_pos.x - dx, start_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex();
        gl_Position = vec4(end_pos.x - dx, end_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex(); EndPrimitive();
        gl_Position = vec4(start_pos.x, start_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex();
        gl_Position = vec4(end_pos.x, end_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex(); EndPrimitive();
        gl_Position = vec4(start_pos.x + dx, start_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex();
        gl_Position = vec4(end_pos.x + dx, end_pos.y, 0.0, 1.0);
        gs_fs_color = mid_col; EmitVertex(); EndPrimitive();
    }
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = vs;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "line-strip switch compile succeeded");
        require(res.body_dynamic == 1u, "line-strip switch body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] line_strip_switch\n");
    }

    /* >=, <=, >, && and ! gate which invocation emits. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
void main() {
    if (!(gl_InvocationID > 0) && gl_in[0].gl_Position.x >= 0.0
        && gl_InvocationID <= 0) {
        gl_Position = gl_in[0].gl_Position;
        EmitVertex();
    } else {
        gl_Position = gl_in[0].gl_Position + vec4(0.5, 0.0, 0.0, 0.0);
        EmitVertex();
    }
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "compare gate compile succeeded");
        require(res.body_dynamic == 1u, "compare gate body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] compare_gate\n");
    }

    /* Compound assign, including a swizzle of gl_Position. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    p += vec4(float(gl_InvocationID), 0.0, 0.0, 0.0);
    p -= vec4(0.0);
    p *= vec4(1.0);
    p /= vec4(1.0);
    p.x += 0.25;
    gl_Position = p;
    gl_Position.y -= 0.1;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "compound assign compile succeeded");
        require(res.body_dynamic == 1u, "compound assign body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] compound_assign\n");
    }

    /* abs, min, max, clamp and dot on the input position. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = abs(gl_in[0].gl_Position);
    p = min(p, vec4(0.5));
    p = max(p, vec4(-0.5));
    p = clamp(p, vec4(-1.0), vec4(1.0));
    float d = dot(p.xy, vec2(1.0, 0.0));
    gl_Position = p + vec4(d, 0.0, 0.0, 0.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "math builtin compile succeeded");
        require(res.body_dynamic == 1u, "math builtin body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] math_builtin\n");
    }

    /* length, normalize and component-wise sqrt. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    float len = length(p.xy);
    vec2 n = normalize(p.xy);
    gl_Position = vec4(n, sqrt(abs(p.z)), 1.0) + vec4(len, 0.0, 0.0, 0.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "length compile succeeded");
        require(res.body_dynamic == 1u, "length body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] length_normalize\n");
    }

    /* floor, fract, mod, sign, step and cross. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec3 c = cross(p.xyz, vec3(0.0, 0.0, 1.0));
    float s = sign(p.x);
    float f = fract(p.y);
    float m = mod(p.x, 0.5);
    float t = step(0.0, floor(p.x));
    gl_Position = vec4(c, 1.0) + vec4(s, f, m, t);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "floor/cross compile succeeded");
        require(res.body_dynamic == 1u, "floor/cross body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] floor_cross\n");
    }

    /* Vector relational functions, distance and reflect. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec2 r = reflect(p.xy, vec2(0.0, 1.0));
    float d = distance(p.xy, vec2(0.0, 0.0));
    bool gate = any(lessThan(p.xy, vec2(0.0, 0.0))) ||
                any(greaterThan(p.zw, vec2(1.0, 1.0)));
    bool keep = all(lessThanEqual(p.xy, p.xy)) &&
                all(greaterThanEqual(p.zw, vec2(-1.0, -1.0))) &&
                all(equal(p.xy, p.xy)) &&
                !any(notEqual(p.xy, p.xy)) &&
                any(not(lessThan(p.xy, vec2(-2.0, -2.0))));
    if (gate && keep) {
        gl_Position = vec4(r, d, 1.0);
        EmitVertex();
    } else {
        gl_Position = p;
        EmitVertex();
    }
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "relational compile succeeded");
        require(res.body_dynamic == 1u, "relational body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] vector_relational\n");
    }

    /* vec2(s) and vec3(s) repeat the scalar. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec2 a = vec2(p.x);
    vec3 b = vec3(0.25);
    gl_Position = vec4(a, b.x, 1.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "vector splat compile succeeded");
        require(res.body_dynamic == 1u, "vector splat body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] vector_splat\n");
    }

    /* Conditional gl_ViewportIndex and gl_PrimitiveID. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    if (gl_InvocationID > 0)
        gl_ViewportIndex = 2;
    else
        gl_ViewportIndex = 1;
    if (gl_PrimitiveIDIn > 0)
        gl_PrimitiveID = gl_PrimitiveIDIn;
    gl_Position = gl_in[0].gl_Position;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "viewport select compile succeeded");
        require(res.body_dynamic == 1u, "viewport select body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] viewport_select\n");
    }

    /* Vector mix, boolean mix and smoothstep. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec2 m = mix(p.xy, vec2(1.0), vec2(0.25, 0.75));
    vec2 s = smoothstep(vec2(0.0), vec2(1.0), p.xy);
    vec2 b = mix(p.xy, vec2(0.0), lessThan(p.xy, vec2(0.0)));
    gl_Position = vec4(m + s + b, 0.0, 1.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "mix compile succeeded");
        require(res.body_dynamic == 1u, "mix body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] mix_smoothstep\n");
    }

    /* sin, cos, tan, exp, log, pow, radians and degrees. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    float r = radians(p.x);
    float d = degrees(p.y);
    vec2 sc = vec2(sin(r), cos(r));
    float t = tan(r);
    float e = exp(p.z) + exp2(p.z);
    float lg = log(abs(p.y) + 1.0) + log2(abs(p.w) + 1.0);
    float pw = pow(abs(p.x) + 1.0, 2.0);
    gl_Position = vec4(sc, t + e + lg + pw + d, 1.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "trig compile succeeded");
        require(res.body_dynamic == 1u, "trig body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] trig_exp\n");
    }

    /* asin, acos, atan, and atan(y, x). */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec2 a = vec2(asin(p.x), acos(p.y));
    float t = atan(p.z) + atan(p.y, p.x);
    gl_Position = vec4(a, t, 1.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "inverse trig compile succeeded");
        require(res.body_dynamic == 1u, "inverse trig body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] asin_acos_atan\n");
    }

    /* transpose, component-wise matrix multiply, and outer product. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat4 m;
    mat3 n;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec3 q = p.xyz;
    gl_Position = transpose(m) * p + matrixCompMult(m, m) * p +
                  outerProduct(p, p) * p +
                  vec4(transpose(n) * q + matrixCompMult(n, n) * q +
                       outerProduct(q, q) * q, 0.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "matrix builtin compile succeeded");
        require(res.body_dynamic == 1u, "matrix builtin body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] matrix_builtin\n");
    }

    /* determinant and inverse of mat3 and mat4. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat4 m;
    mat3 n;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = inverse(m) * p * determinant(m) +
                  vec4(inverse(n) * p.xyz * determinant(n), 0.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "determinant compile succeeded");
        require(res.body_dynamic == 1u, "determinant body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] matrix_inverse\n");
    }

    /* Hyperbolic functions built from exp, log and sqrt. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
void main() {
    vec4 p = gl_in[0].gl_Position;
    float s = sinh(p.x) + cosh(p.x);
    float t = tanh(p.y) + asinh(p.z);
    float h = acosh(abs(p.w) + 1.0) + atanh(p.y * 0.5);
    gl_Position = vec4(s, t, h, 1.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "hyperbolic compile succeeded");
        require(res.body_dynamic == 1u, "hyperbolic body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] hyperbolic\n");
    }

    /* std140 bool is a uint 0 or 1 and is used as a condition. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    bool flag;
    bvec2 cell;
    vec4 tint;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec2 q = mix(p.xy, tint.xy, cell);
    if (flag) {
        gl_Position = vec4(q, tint.z, 1.0);
        EmitVertex();
    } else {
        gl_Position = p;
        EmitVertex();
    }
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "std140 bool compile succeeded");
        require(res.body_dynamic == 1u, "std140 bool body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_std140_bool\n");
    }

    /* std140 mat4 times a vector, both orders. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat4 m;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = m * p + p * m;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "mat4 compile succeeded");
        require(res.body_dynamic == 1u, "mat4 body lowered");
        require(res.ubo_vec4 == 1u, "mat4 reads the binding-0 block");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] mat4_mul\n");
    }

    /* mat4 * mat4 and a constant column. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat4 m;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = m * m * p + vec4(m[3].xyz, 0.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "mat4 index compile succeeded");
        require(res.body_dynamic == 1u, "mat4 index body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] mat4_index\n");
    }

    /* m[gl_InvocationID] selects a column. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat4 m;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = m[gl_InvocationID] + m * p;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "mat4 dynamic index compile succeeded");
        require(res.body_dynamic == 1u, "mat4 dynamic index lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] mat4_dynamic_index\n");
    }

    /* Two mat4 members and a vec4 in one std140 block. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat4 mvp;
    mat4 model;
    vec4 tint;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = mvp * model * p + tint + model[3];
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "multi ubo compile succeeded");
        require(res.body_dynamic == 1u, "multi ubo body lowered");
        require(res.ubo_vec4 == 1u, "multi ubo reads binding 0");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_members\n");
    }

    /* std140 padding: float, vec2 and vec3 before a mat4. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    float scale;
    vec2 bias;
    vec3 shift;
    mat4 mvp;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = mvp * p * scale + vec4(shift, 0.0) + vec4(bias, 0.0, 0.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "std140 pad compile succeeded");
        require(res.body_dynamic == 1u, "std140 pad body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_std140_pad\n");
    }

    /* std140 array stride is rounded up to 16. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    float w[2];
    vec4 c[2];
    mat4 mvp;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = mvp * p + c[gl_InvocationID] + vec4(w[1]);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "std140 array compile succeeded");
        require(res.body_dynamic == 1u, "std140 array body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_std140_array\n");
    }

    /* std140 int and uint, converted to the float carrier. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    int mode;
    ivec2 cell;
    uvec4 mask;
    mat4 mvp;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = mvp * p + vec4(float(mode), float(cell.x), float(mask.w), 1.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "std140 int compile succeeded");
        require(res.body_dynamic == 1u, "std140 int body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_std140_int\n");
    }

    /* std140 mat3: three columns, 16 bytes each. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat3 n;
    vec3 t;
};
void main() {
    vec4 p = gl_in[0].gl_Position;
    vec3 r = n * n * p.xyz + t + n[1];
    gl_Position = vec4(r, 1.0);
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "mat3 compile succeeded");
        require(res.body_dynamic == 1u, "mat3 body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_mat3\n");
    }

    /* Named block instance: members are read as ub.member. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
layout(std140, binding = 0) uniform Block {
    mat4 mvp;
    vec4 tint;
    vec4 c[2];
} ub;
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = ub.mvp * p + ub.tint + ub.c[gl_InvocationID] + ub.mvp[1];
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "named block compile succeeded");
        require(res.body_dynamic == 1u, "named block body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_instance\n");
    }

    /* std140 struct: align to 16 and pad the tail before the next member. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
struct Inner {
    float a;
    vec3 b;
    vec4 c[2];
};
layout(std140, binding = 0) uniform Block {
    Inner s;
    vec4 tint;
} ub;
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = p + vec4(ub.s.a, ub.s.b) + ub.s.c[gl_InvocationID] + ub.tint;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "std140 struct compile succeeded");
        require(res.body_dynamic == 1u, "std140 struct body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_struct\n");
    }

    /* Array of structs. The stride is the padded struct size. */
    {
        const char *gs = R"GLSL(
#version 410 core
layout(points) in;
layout(points, max_vertices = 1) out;
struct Inner {
    float a;
    vec3 b;
};
layout(std140, binding = 0) uniform Block {
    Inner s[2];
    vec4 tint;
} ub;
void main() {
    vec4 p = gl_in[0].gl_Position;
    gl_Position = p + vec4(ub.s[gl_InvocationID].a, ub.s[0].b) + ub.tint;
    EmitVertex();
}
)GLSL";
        MGLMeshGSCompileOptions opt{};
        opt.vs_glsl = kSimpleVS;
        opt.gs_glsl = gs;
        MGLMeshGSCompileResult res{};
        char err[512] = {};
        require(mglAirCompileMeshGS(&opt, &res, err, sizeof(err)) == 0,
                "struct array compile succeeded");
        require(res.body_dynamic == 1u, "struct array body lowered");
        mglAirFreeMeshGSResult(&res);
        std::printf("  [PASS] ubo_struct_array\n");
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
        require(hasSubstr(ir, "air.point"), "point topology");
        require(hasSubstr(ir, "mgl_mesh_gs_xfb_buf"), "XFB buffer bound");
        require(hasSubstr(ir, "atomicrmw add"), "atomic XFB counter");
        require(hasSubstr(ir, "air.set_primitive_count_mesh"),
                "raster_discard forces primitive_count == 0");
        require(hasSubstr(ir, "i32 0)"),
                "raster_discard primitive count argument is 0");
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

    /* 6. General GLSL 4.60 MGL_STAGE_GEOMETRY -> AIR 2.9 !air.mesh
     *    (dynamic while loop, helper function, early return, UBO, SSBO,
     *     invocations=2, gl_Layer, gl_ViewportIndex, gl_PrimitiveID,
     *     gl_ClipDistance, gl_CullDistance) — proves Compute GS is gone. */
    {
        const char *gs = R"GLSL(
#version 460 core
layout(points, invocations = 2) in;
layout(triangle_strip, max_vertices = 3) out;
layout(std140, binding = 0) uniform Params { vec4 tint; };
layout(std430, binding = 1) buffer Log { uint inv_hits[2]; };
layout(location = 0) out vec4 vColor;
out float gl_ClipDistance[2];
out float gl_CullDistance[2];
void emitTriVert(vec2 xy, vec4 col) {
    gl_Position = vec4(xy, 0.0, 1.0);
    gl_Layer = 0;
    gl_ViewportIndex = 0;
    gl_PrimitiveID = gl_PrimitiveIDIn + gl_InvocationID;
    gl_ClipDistance[0] = 1.0;
    gl_ClipDistance[1] = 1.0;
    gl_CullDistance[0] = 1.0;
    gl_CullDistance[1] = 1.0;
    vColor = col;
    EmitVertex();
}
void main() {
    if (gl_InvocationID == 0) {
        inv_hits[0] = 42u;
        return;
    }
    inv_hits[1] = 99u;
    int k = 0;
    while (k < 3) {
        vec2 p = (k == 0) ? vec2(-1.0, -1.0)
               : (k == 1) ? vec2( 3.0, -1.0)
                          : vec2(-1.0,  3.0);
        emitTriVert(p, tint);
        k++;
    }
    EndPrimitive();
}
)GLSL";
        unsigned char *bytes = nullptr;
        size_t size = 0;
        char err[512] = {};
        require(mglShaderCompileGLSL(gs, MGL_STAGE_GEOMETRY, &bytes, &size,
                                     err, sizeof(err)) == 0,
                "general GLSL 4.60 GS compiles directly to AIR 2.9 mesh");
        require(bytes && size > 0, "general mesh GS metallib non-empty");
        const char meshTypeTag[7] = {'T', 'Y', 'P', 'E', 1, 0, 7};
        require(hasBytes(bytes, size, meshTypeTag, 7),
                "general mesh GS emits MTLB_FN_MESH (7)");
        char *irText = mglAirMetallibToIRText(bytes, size);
        require(irText != nullptr, "general mesh GS IR decodable");
        std::string ir(irText);
        mglShaderFree(irText);
        mglShaderFree(bytes);
        require(hasSubstr(ir, "!air.mesh"), "emits !air.mesh metadata");
        require(!hasSubstr(ir, "!air.kernel"), "never emits !air.kernel for GS");
        require(hasSubstr(ir, "air.set_position_mesh"), "emits set_position_mesh");
        require(hasSubstr(ir, "air.set_vertex_data_mesh"), "emits set_vertex_data_mesh");
        require(hasSubstr(ir, "air.set_clip_distance_mesh"), "emits set_clip_distance_mesh");
        require(hasSubstr(ir, "air.set_render_target_array_index_mesh"), "emits layer");
        require(hasSubstr(ir, "air.set_viewport_array_index_mesh"), "emits viewport");
        require(hasSubstr(ir, "air.set_primitive_id_mesh"), "emits primitive_id");
        require(hasSubstr(ir, "air.set_primitive_count_mesh"), "emits set_primitive_count_mesh");
        std::printf("  [PASS] general_glsl460_mesh_gs (while + helper + early return + UBO + SSBO + invocations)\n");
    }

    std::printf("ALL AIR 2.8 MESH GS COMPILER TESTS PASSED.\n");
    return 0;
}
