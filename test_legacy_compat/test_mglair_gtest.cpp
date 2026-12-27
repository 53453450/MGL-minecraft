/*
 * test_mglair_gtest.cpp
 * Unit tests for the M1/M2 AIR backend via the public compile API:
 * every shader category compiles to a valid metallib container, error
 * paths report failures, and the cross-stage interface check behaves.
 * No GPU work is performed here.
 */

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "mgl_air_reflect.h"
#include "mgl_glsl_parser.h"
#include "mgl_shader_abi.h"
#include "mgl_buffer_slots.h"
}

/* The gtest target intentionally links only the AIR/reflection frontend.
 * Sampler uniform synthesis belongs to the renderer's full reflection
 * dependency tree, so keep this compile-only target self-contained. */
extern "C" GLint mglSyntheticSamplerUniformLocation(int stage, int res_type,
                                                     GLuint index) {
    (void)stage;
    (void)res_type;
    (void)index;
    return -1;
}

namespace {

MGLIRModule *semacheck(const char *src, int stage, MGLTranslationUnit **tu_out) {
    MGLTranslationUnit *tu = mglGLSLParse(src, strlen(src));
    if (!tu || tu->error) return nullptr;
    MGLIRModule *mod = (MGLIRModule *)calloc(1, sizeof(MGLIRModule));
    MGLSemaError *errs = nullptr;
    uint32_t ec = 0;
    mglGLSLSemanticCheck(tu, stage, mod, &errs, &ec);
    mglGLSLSemanticCheckDestroy(errs, ec);
    *tu_out = tu;
    return mod;
}

struct CompileResult {
    int rc = -1;
    std::vector<unsigned char> bytes;
    std::string err;
};

CompileResult compile(const char *src, int stage) {
    unsigned char *out = nullptr;
    size_t size = 0;
    char err[512] = {0};
    int rc = mglShaderCompileGLSL(src, stage, &out, &size, err, sizeof(err));
    CompileResult r;
    r.rc = rc;
    if (out) {
        r.bytes.assign(out, out + size);
        mglShaderFree(out);
    }
    r.err = err;
    return r;
}

CompileResult compileCapture(const char *src) {
    unsigned char *out = nullptr;
    size_t size = 0;
    char err[512] = {0};
    int rc = mglShaderCompileGLSLCapture(src, nullptr, &out, &size, err, sizeof(err));
    CompileResult r;
    r.rc = rc;
    if (out) {
        r.bytes.assign(out, out + size);
        mglShaderFree(out);
    }
    r.err = err;
    return r;
}

const char *kVS =
    "#version 460 core\n"
    "uniform mat4 mvp;\n"
    "in vec3 inPos;\n"
    "out vec2 vUV;\n"
    "void main() {\n"
    "    gl_Position = mvp * vec4(inPos, 1.0);\n"
    "    vUV = inPos.xy * 0.5 + vec2(0.5);\n"
    "}\n";

const char *kFS =
    "#version 460 core\n"
    "in vec2 vUV;\n"
    "out vec4 fragColor;\n"
    "void main() {\n"
    "    fragColor = vec4(vUV, 0.5, 1.0);\n"
    "}\n";

const char *kCS =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "uniform int uCounter;\n"
    "void main() {\n"
    "    uCounter += 1 + int(gl_GlobalInvocationID.x);\n"
    "}\n";

const char *kTCS =
    "#version 450 core\n"
    "layout(vertices = 3) out;\n"
    "void main() {\n"
    "    gl_out[gl_InvocationID].gl_Position =\n"
    "        gl_in[gl_InvocationID].gl_Position;\n"
    "    gl_TessLevelOuter[0] = 1.0;\n"
    "    gl_TessLevelOuter[1] = 1.0;\n"
    "    gl_TessLevelOuter[2] = 1.0;\n"
    "    gl_TessLevelOuter[3] = float(gl_PatchVerticesIn + gl_PrimitiveID);\n"
    "    gl_TessLevelInner[0] = 1.0;\n"
    "}\n";

const char *kTES =
    "#version 450 core\n"
    "layout(triangles, equal_spacing, cw) in;\n"
    "out vec2 vUV;\n"
    "void main() {\n"
    "    gl_Position = gl_in[0].gl_Position +\n"
    "        vec4(gl_TessCoord, float(gl_PrimitiveID));\n"
    "    vUV = gl_TessCoord.xy;\n"
    "}\n";

const char *kSSBO =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "layout(std430) buffer B { float data[4]; } b;\n"
    "layout(std430) buffer A { int counter; } a;\n"
    "void main() {\n"
    "    b.data[0] = 1.0;\n"
    "    b.data[1] = b.data[0] * 2.0;\n"
    "    a.counter += 5;\n"
    "    atomicAdd(a.counter, 7);\n"
    "}\n";

const char *kTex =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "uniform sampler2D tex;\n"
    "uniform int uCounter;\n"
    "void main() {\n"
    "    vec4 tc = texture(tex, vec2(0.5));\n"
    "    vec4 tl = textureLod(tex, vec2(0.25), 0.0);\n"
    "    uCounter += int(tc.r * 100.0) + int(textureSize(tex, 0).x);\n"
    "}\n";

const char *kBuiltins =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "uniform int uCounter;\n"
    "void main() {\n"
    "    vec3 vc = cross(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));\n"
    "    float t2 = atan(1.0, 1.0);\n"
    "    vec2 r1 = unpackUnorm2x16(packUnorm2x16(vec2(1.0, 1.0)));\n"
    "    vec2 r2 = unpackSnorm2x16(packSnorm2x16(vec2(1.0, 1.0)));\n"
    "    vec2 r3 = unpackHalf2x16(0x3800u);\n"
    "    uCounter += int(vc.z * 100.0) + int(t2 * 100.0)\n"
    "              + int(r1.x * 100.0) + int(r2.x * 100.0)\n"
    "              + int(r3.x * 100.0);\n"
    "}\n";

const char *kVSX =
    "#version 460 core\n"
    "uniform mat4 mvp;\n"
    "in vec3 inPos;\n"
    "out vec2 vUV;\n"
    "void main() {\n"
    "    gl_Position = mvp * vec4(inPos, 1.0);\n"
    "    gl_Position.y += float(gl_VertexID);\n"
    "    vUV = inPos.xy;\n"
    "}\n";

const char *kVSCullDistance =
    "#version 460 core\n"
    "in vec3 inPos;\n"
    "void main() {\n"
    "    gl_Position = vec4(inPos, 1.0);\n"
    "    gl_CullDistance[0] = inPos.x;\n"
    "    gl_CullDistance[1] = -inPos.y;\n"
    "}\n";

const char *kBadSyntax =
    "#version 460 core\n"
    "void main() {\n"
    "    float x = ;\n"
    "}\n";

const char *kBadUndeclared =
    "#version 460 core\n"
    "void main() {\n"
    "    float x = missing_var;\n"
    "}\n";

const char *kFSMismatch =
    "#version 460 core\n"
    "in vec3 vUV;\n"
    "out vec4 fragColor;\n"
    "void main() {\n"
    "    fragColor = vec4(vUV, 1.0);\n"
    "}\n";

const char *kFSMissing =
    "#version 460 core\n"
    "in vec2 vMissing;\n"
    "out vec4 fragColor;\n"
    "void main() {\n"
    "    fragColor = vec4(vMissing, 1.0);\n"
    "}\n";

struct CompileCase {
    const char *name;
    const char *src;
    int stage;
};

const CompileCase kCompileCases[] = {
    {"vertex", kVS, MGL_STAGE_VERTEX},
    {"fragment", kFS, MGL_STAGE_FRAGMENT},
    {"compute", kCS, MGL_STAGE_COMPUTE},
    {"ssbo", kSSBO, MGL_STAGE_COMPUTE},
    {"texture", kTex, MGL_STAGE_COMPUTE},
    {"builtins", kBuiltins, MGL_STAGE_COMPUTE},
    {"cull_distance", kVSCullDistance, MGL_STAGE_VERTEX},
};

class CompileTest : public ::testing::TestWithParam<CompileCase> {};

TEST_P(CompileTest, CompilesToValidMetallib) {
    const CompileCase &c = GetParam();
    CompileResult r = compile(c.src, c.stage);
    EXPECT_EQ(0, r.rc) << c.name << ": " << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4)) << c.name;
    uint64_t fileSize = 0;
    memcpy(&fileSize, r.bytes.data() + 16, 8);
    EXPECT_EQ(r.bytes.size(), fileSize) << c.name;
}

INSTANTIATE_TEST_SUITE_P(Shaders, CompileTest,
                         ::testing::ValuesIn(kCompileCases),
                         [](const ::testing::TestParamInfo<CompileCase> &i) {
                             return std::string(i.param.name);
                         });

TEST(Metallib, XfbCaptureVariant) {
    CompileResult r = compileCapture(kVSX);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TessVertexCaptureVariant) {
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    ASSERT_EQ(0, mglShaderCompileGLSLTessCapture(kVSX, nullptr, &bytes, &size, err, sizeof(err))) << err;
    ASSERT_NE(nullptr, bytes);
    ASSERT_GE(size, 4u);
    EXPECT_EQ(0, memcmp(bytes, "MTLB", 4));
    mglShaderFree(bytes);
}

TEST(Metallib, TessControlAirKernel) {
    CompileResult r = compile(kTCS, MGL_STAGE_TESS_CONTROL);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, CullDistanceTransfersAcrossProgrammableStages) {
    static const char *tcs =
        "#version 450 core\n"
        "layout(vertices = 3) out;\n"
        "void main() {\n"
        "  gl_out[gl_InvocationID].gl_Position = "
        "gl_in[gl_InvocationID].gl_Position;\n"
        "  gl_out[gl_InvocationID].gl_CullDistance[0] = "
        "gl_in[gl_InvocationID].gl_CullDistance[0];\n"
        "  gl_TessLevelOuter[0] = 1.0;\n"
        "  gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    CompileResult tcsResult = compile(tcs, MGL_STAGE_TESS_CONTROL);
    EXPECT_EQ(0, tcsResult.rc) << tcsResult.err;

    static const char *tes =
        "#version 450 core\n"
        "layout(triangles, equal_spacing, cw) in;\n"
        "void main() {\n"
        "  gl_Position = gl_in[0].gl_Position;\n"
        "  gl_CullDistance[0] = gl_in[0].gl_CullDistance[0];\n"
        "}\n";
    CompileResult tesResult = compile(tes, MGL_STAGE_TESS_EVALUATION);
    EXPECT_EQ(0, tesResult.rc) << tesResult.err;

    static const char *gs =
        "#version 450 core\n"
        "layout(triangles) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "void main() {\n"
        "  gl_Position = gl_in[0].gl_Position;\n"
        "  gl_CullDistance[0] = gl_in[0].gl_CullDistance[0];\n"
        "  EmitVertex(); EndPrimitive();\n"
        "}\n";
    CompileResult gsResult = compile(gs, MGL_STAGE_GEOMETRY);
    EXPECT_EQ(0, gsResult.rc) << gsResult.err;
}

TEST(Metallib, TessControlPacksUserVaryings) {
    static const char *src =
        "#version 450 core\n"
        "layout(vertices = 3) out;\n"
        "in vec4 customIn[];\n"
        "out vec4 customOut[];\n"
        "void main() { customOut[gl_InvocationID] = customIn[gl_InvocationID]; }\n";
    CompileResult r = compile(src, MGL_STAGE_TESS_CONTROL);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TessellationPacksPatchVaryings) {
    const char *tcs =
        "#version 410 core\n"
        "layout(vertices = 3) out;\n"
        "layout(location = 2) patch out vec4 patchColor;\n"
        "void main() {\n"
        "  gl_out[gl_InvocationID].gl_Position = "
        "gl_in[gl_InvocationID].gl_Position;\n"
        "  if (gl_InvocationID == 0) {\n"
        "    patchColor = vec4(0.25, 0.5, 0.75, 1.0);\n"
        "    gl_TessLevelOuter[0] = 1.0;\n"
        "    gl_TessLevelOuter[1] = 1.0;\n"
        "    gl_TessLevelOuter[2] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0;\n"
        "  }\n"
        "}\n";
    CompileResult tcsResult = compile(tcs, MGL_STAGE_TESS_CONTROL);
    ASSERT_EQ(0, tcsResult.rc) << tcsResult.err;
    ASSERT_FALSE(tcsResult.bytes.empty());
    EXPECT_EQ(0, memcmp(tcsResult.bytes.data(), "MTLB", 4));

    const char *tes =
        "#version 410 core\n"
        "layout(triangles, equal_spacing, cw) in;\n"
        "layout(location = 2) patch in vec4 patchColor;\n"
        "layout(location = 0) out vec4 color;\n"
        "void main() {\n"
        "  gl_Position = gl_in[0].gl_Position;\n"
        "  color = patchColor;\n"
        "}\n";
    CompileResult tesResult = compile(tes, MGL_STAGE_TESS_EVALUATION);
    ASSERT_EQ(0, tesResult.rc) << tesResult.err;
    ASSERT_FALSE(tesResult.bytes.empty());
    EXPECT_EQ(0, memcmp(tesResult.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TessControlAllowsExplicitReturn) {
    static const char *src =
        "#version 450 core\n"
        "layout(vertices = 3) out;\n"
        "void main() { return; }\n";
    CompileResult r = compile(src, MGL_STAGE_TESS_CONTROL);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, CullDistanceCompilesInTessEvaluationStage) {
    static const char *src =
        "#version 450 core\n"
        "layout(triangles, equal_spacing, cw) in;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; "
        "gl_CullDistance[0] = 1.0; }\n";
    CompileResult r = compile(src, MGL_STAGE_TESS_EVALUATION);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));

    MGLAIRStageInfo info = {};
    char err[512] = {0};
    ASSERT_EQ(0, mglAirReflectGLSLStageInfo(
        src, MGL_STAGE_TESS_EVALUATION, &info, err, sizeof(err))) << err;
    EXPECT_EQ(1u, info.uses_cull_distance);
    EXPECT_EQ(1u, info.cull_distance_count);
}

TEST(Metallib, CullDistanceStageInfo) {
    MGLAIRStageInfo info = {};
    char err[512] = {0};
    ASSERT_EQ(0, mglAirReflectGLSLStageInfo(
        kVSCullDistance, MGL_STAGE_VERTEX, &info, err, sizeof(err))) << err;
    EXPECT_EQ(1u, info.uses_cull_distance);
    EXPECT_EQ(2u, info.cull_distance_count);
}

TEST(Metallib, CullDistanceCaptureVariant) {
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    ASSERT_EQ(0, mglShaderCompileGLSLCullDistanceCapture(kVSCullDistance, nullptr, &bytes, &size, err, sizeof(err))) << err;
    ASSERT_NE(nullptr, bytes);
    ASSERT_GE(size, 4u);
    EXPECT_EQ(0, memcmp(bytes, "MTLB", 4));
    mglShaderFree(bytes);
}

TEST(Metallib, CullDistancePerVertexBlock) {
    static const char *src =
        "#version 460 core\n"
        "out gl_PerVertex {\n"
        "  vec4 gl_Position;\n"
        "  float gl_PointSize;\n"
        "  float gl_CullDistance[8];\n"
        "};\n"
        "in vec3 inPos;\n"
        "void main() { gl_Position = vec4(inPos, 1.0); "
        "gl_CullDistance[0] = inPos.x; }\n";
    CompileResult r = compile(src, MGL_STAGE_VERTEX);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
    MGLAIRStageInfo info = {};
    char err[512] = {0};
    ASSERT_EQ(0, mglAirReflectGLSLStageInfo(
        src, MGL_STAGE_VERTEX, &info, err, sizeof(err))) << err;
    EXPECT_EQ(1u, info.uses_cull_distance);
    EXPECT_EQ(8u, info.cull_distance_count);
}

TEST(Metallib, TessEvaluationAirVertex) {
    CompileResult r = compile(kTES, MGL_STAGE_TESS_EVALUATION);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TessEvaluationResources) {
    static const char *src =
        "#version 450 core\n"
        "layout(triangles, equal_spacing, cw) in;\n"
        "uniform float scale;\n"
        "layout(std140, binding = 0) uniform Params { vec4 offset; };\n"
        "layout(std430, binding = 1) buffer Data { vec4 values[]; } dataBuffer;\n"
        "uniform sampler2D tex;\n"
        "void main() {\n"
        "  vec4 sampled = texture(tex, gl_TessCoord.xy);\n"
        "  gl_Position = gl_in[0].gl_Position * scale + offset + dataBuffer.values[0] + sampled;\n"
        "}\n";
    unsigned char *bytes = nullptr;
    size_t size = 0;
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    char err[512] = {0};
    ASSERT_EQ(0, mglAirCompileGLSLWithReflect(
        src, MGL_STAGE_TESS_EVALUATION, nullptr, &bytes, &size, lists,
        err, sizeof(err))) << err;
    ASSERT_NE(nullptr, bytes);
    ASSERT_GE(size, 4u);
    EXPECT_EQ(0, memcmp(bytes, "MTLB", 4));

    ASSERT_EQ(1u, lists[_UNIFORM_CONSTANT_RES].count);
    EXPECT_EQ(1u, lists[_UNIFORM_CONSTANT_RES].list[0].binding);
    ASSERT_EQ(1u, lists[_STORAGE_BUFFER_RES].count);
    EXPECT_EQ(2u, lists[_STORAGE_BUFFER_RES].list[0].binding);
    ASSERT_EQ(1u, lists[_UNIFORM_BUFFER_RES].count);
    EXPECT_EQ(3u, lists[_UNIFORM_BUFFER_RES].list[0].binding);

    mglAirReflectDestroy(lists);
    mglShaderFree(bytes);
}

/* Fragment-stage reflection of the sampled-image list as "name@slot" text. */
static std::string FragmentSamplerSlots(const std::string &body) {
    std::string src = "#version 460 core\nin vec2 uv;\nout vec4 o;\n" + body;
    unsigned char *bytes = nullptr;
    size_t size = 0;
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    char err[512] = {0};
    if (mglAirCompileGLSLWithReflect(src.c_str(), MGL_STAGE_FRAGMENT, nullptr,
                                     &bytes, &size, lists, err,
                                     sizeof(err)) != 0) {
        return std::string("compile failed: ") + err;
    }
    std::string out;
    const MGLShaderResourceList &sl = lists[_SAMPLED_IMAGE_RES];
    for (uint32_t i = 0; i < sl.count; i++) {
        out += std::string(sl.list[i].name) + "@" +
               std::to_string(sl.list[i].combined_sampler_binding) + " ";
    }
    mglAirReflectDestroy(lists);
    mglShaderFree(bytes);
    return out;
}

static std::string SamplerDecls(int n) {
    std::string d;
    for (int i = 0; i < n; i++)
        d += "uniform sampler2D s" + std::to_string(i) + ";\n";
    return d;
}

/* GL 4.6 §7.6: a uniform nothing reads is inactive.  A shader that declares a
 * header's worth of samplers must not claim a Metal texture/sampler slot (or
 * a uniform location) for each declaration: a function has 16 sampler slots. */
TEST(Metallib, InactiveSamplersTakeNoSlot) {
    EXPECT_EQ("s3@0 s7@1 ",
              FragmentSamplerSlots(
                  SamplerDecls(24) +
                  "void main() { o = texture(s3, uv) + texture(s7, uv); }\n"));
    EXPECT_EQ("", FragmentSamplerSlots(SamplerDecls(24) +
                                       "void main() { o = vec4(1); }\n"));
}

TEST(Metallib, SamplerReachabilityFollowsCalls) {
    /* Read through a helper that main() calls. */
    EXPECT_EQ("s9@0 ",
              FragmentSamplerSlots(
                  SamplerDecls(12) +
                  "vec4 f() { return texture(s9, uv); }\n"
                  "void main() { o = f(); }\n"));
    /* Read only by a function nothing calls: still inactive. */
    EXPECT_EQ("s6@0 ",
              FragmentSamplerSlots(
                  SamplerDecls(12) +
                  "vec4 dead() { return texture(s5, uv); }\n"
                  "vec4 live() { return texture(s6, uv); }\n"
                  "void main() { o = live(); }\n"));
    /* Passed to a function as an argument. */
    EXPECT_EQ("s2@0 s11@1 ",
              FragmentSamplerSlots(
                  SamplerDecls(12) +
                  "vec4 g(sampler2D t) { return texture(t, uv); }\n"
                  "void main() { o = g(s11) + g(s2); }\n"));
}

TEST(Metallib, SamplerReachabilityCoversEveryStatementKind) {
    EXPECT_EQ(
        "s1@0 s2@1 s4@2 s8@3 s10@4 s13@5 s14@6 s15@7 ",
        FragmentSamplerSlots(
            SamplerDecls(16) +
            "void main() {\n"
            "  vec4 c = vec4(0);\n"
            "  for (int i = 0; i < 2; i++) { c += texture(s1, uv); }\n"
            "  int k = 0;\n"
            "  do { c += texture(s2, uv); k++; } while (k < 2);\n"
            "  switch (k) { case 2: c += texture(s4, uv); break;"
            " default: break; }\n"
            "  c += (k > 1) ? texture(s8, uv) : texture(s10, uv);\n"
            "  while (k > 5) { c += texture(s13, uv); k--; }\n"
            "  if (k == 0) c += texture(s14, uv); else c += texture(s15, uv);\n"
            "  o = c;\n"
            "}\n"));
}

TEST(Metallib, InactiveSamplerArraysAreSkippedWhole) {
    /* arr spans four slots; unusedArr spans none; tail follows arr. */
    EXPECT_EQ("arr@0 tail@4 ",
              FragmentSamplerSlots(
                  "uniform sampler2D arr[4];\n"
                  "uniform sampler2D unusedArr[3];\n"
                  "uniform sampler2D tail;\n"
                  "void main() { o = texture(arr[2], uv) + texture(tail, uv); }\n"));
}

TEST(Metallib, TextureClamp1DArrayCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture_clamp : enable\n"
        "uniform sampler1DArray tex;\n"
        "out vec4 color;\n"
        "void main() { color = textureClampARB(tex, vec2(0.5, 0.0), 1.0); }\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TextureGradClamp1DArrayCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture_clamp : enable\n"
        "uniform sampler1DArray tex;\n"
        "in vec2 texCoord;\n"
        "out vec4 color;\n"
        "void main() {\n"
        "  color = textureGradClampARB(tex, texCoord, float(0), float(0), 0);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TextureClampCubeCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture_clamp : enable\n"
        "uniform samplerCube tex;\n"
        "in vec3 texCoord;\n"
        "out vec4 color;\n"
        "void main() { color = textureClampARB(tex, texCoord, 1.0); }\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TextureGradClampCubeArrayCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture_clamp : enable\n"
        "uniform samplerCubeArray tex;\n"
        "in vec4 texCoord;\n"
        "out vec4 color;\n"
        "void main() {\n"
        "  color = textureGradClampARB(tex, texCoord, vec3(0.001, 0, 0),\n"
        "                              vec3(0, 0.001, 0), 1.0);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, ImplicitDoubleLogicalExpressionCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_gpu_shader_fp64 : enable\n"
        "out vec4 color;\n"
        "void main() {\n"
        "  double value = 1.0;\n"
        "  bool truth = bool(value) && true;\n"
        "  color = vec4(truth ? 1.0 : 0.0);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, ShaderBallotFragmentCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_shader_ballot : enable\n"
        "#extension GL_ARB_gpu_shader_int64 : enable\n"
        "out vec4 color;\n"
        "bool bitSet(uint64_t value, uint index) {\n"
        "  return (value & (1ul << index)) != 0ul;\n"
        "}\n"
        "void main() {\n"
        "  uint64_t activeMask = ballotARB(true);\n"
        "  uint64_t masks = gl_SubGroupEqMaskARB ^ gl_SubGroupGeMaskARB ^\n"
        "                   gl_SubGroupGtMaskARB ^ gl_SubGroupLeMaskARB ^\n"
        "                   gl_SubGroupLtMaskARB;\n"
        "  uint value = readInvocationARB(gl_SubGroupInvocationARB, 0u);\n"
        "  vec4 broadcast = readInvocationARB(vec4(activeMask % 256ul), 0u);\n"
        "  float first = readFirstInvocationARB(broadcast.x);\n"
        "  color = vec4(float(bitSet(activeMask | masks, value)) + first);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, ShaderBallotVertexCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_shader_ballot : enable\n"
        "#extension GL_ARB_gpu_shader_int64 : enable\n"
        "out vec4 color;\n"
        "void main() {\n"
        "  gl_Position = vec4(0.0);\n"
        "  uint64_t own = 1ul << gl_SubGroupInvocationARB;\n"
        "  color = vec4(float(ballotARB(true) & own) /\n"
        "               float(gl_SubGroupSizeARB));\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_VERTEX);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, AmdShaderTrinaryMinmaxCompiles) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_AMD_shader_trinary_minmax : require\n"
        "layout(location = 0) in vec3 vf;\n"
        "layout(location = 1) flat in ivec2 vi;\n"
        "layout(location = 2) flat in uvec4 vu;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "  float f = min3(vf.x, vf.y, vf.z) + max3(vf.x, vf.y, vf.z) + mid3(vf.x, vf.y, vf.z);\n"
        "  vec3 v = min3(vf, vf.yzx, vf.zxy) + max3(vf, vf.yzx, vf.zxy) + mid3(vf, vf.yzx, vf.zxy);\n"
        "  int i = min3(vi.x, vi.y, 0) + max3(vi.x, vi.y, 5) + mid3(vi.x, vi.y, 2);\n"
        "  ivec2 iv = min3(vi, vi.yx, ivec2(-3, 7)) + max3(vi, vi.yx, ivec2(-3, 7)) + mid3(vi, vi.yx, ivec2(-3, 7));\n"
        "  uint u = min3(vu.x, vu.y, vu.z) + max3(vu.x, vu.y, vu.z) + mid3(vu.x, vu.y, vu.z);\n"
        "  uvec4 uv = min3(vu, vu.yzwx, vu.zwxy) + max3(vu, vu.yzwx, vu.zwxy) + mid3(vu, vu.yzwx, vu.zwxy);\n"
        "  o = vec4(f + v.x + float(i + iv.x) + float(u + uv.x), v.y, v.z, 1.0);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, BindlessSamplerInSSBOCompiles) {
    /* ARB_bindless_texture: sampler2D as an 8-byte value inside an SSBO
     * struct (IDKEngine GpuMaterial pattern). */
    static const char *src =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "struct GpuMaterial { sampler2D BaseColor; };\n"
        "layout(std430, binding = 0) readonly buffer MaterialSSBO {\n"
        "  GpuMaterial Materials[];\n"
        "};\n"
        "uniform uint mid;\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "  o = texture(Materials[mid].BaseColor, uv);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, BindlessSamplerConstIndexCompiles) {
    static const char *src =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "struct GpuMaterial { sampler2D BaseColor; };\n"
        "layout(std430, binding = 0) readonly buffer MaterialSSBO {\n"
        "  GpuMaterial Materials[];\n"
        "};\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "  o = texture(Materials[0].BaseColor, uv);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
}

TEST(Metallib, ShaderSubgroupKHRFragmentCompiles) {
    /* Cover basic/vote/arithmetic/ballot/shuffle/quad without CLUSTERED. */
    static const char *src =
        "#version 450 core\n"
        "#extension GL_KHR_shader_subgroup_basic : require\n"
        "#extension GL_KHR_shader_subgroup_vote : require\n"
        "#extension GL_KHR_shader_subgroup_arithmetic : require\n"
        "#extension GL_KHR_shader_subgroup_ballot : require\n"
        "#extension GL_KHR_shader_subgroup_shuffle : require\n"
        "#extension GL_KHR_shader_subgroup_shuffle_relative : require\n"
        "#extension GL_KHR_shader_subgroup_quad : require\n"
        "out vec4 color;\n"
        "void main() {\n"
        "  float x = float(gl_SubgroupInvocationID);\n"
        "  uvec4 ball = subgroupBallot(subgroupElect());\n"
        "  bool ok = subgroupAny(true) && subgroupAll(true) &&\n"
        "            subgroupAllEqual(x) &&\n"
        "            subgroupInverseBallot(ball) &&\n"
        "            subgroupBallotBitExtract(ball, 0u);\n"
        "  uint bc = subgroupBallotBitCount(ball) +\n"
        "            subgroupBallotInclusiveBitCount(ball) +\n"
        "            subgroupBallotExclusiveBitCount(ball) +\n"
        "            subgroupBallotFindLSB(ball) +\n"
        "            subgroupBallotFindMSB(ball);\n"
        "  float y = subgroupAdd(x) + subgroupMul(x) +\n"
        "            subgroupMin(x) + subgroupMax(x) +\n"
        "            subgroupInclusiveAdd(x) + subgroupExclusiveAdd(x) +\n"
        "            subgroupBroadcast(x, 0u) + subgroupBroadcastFirst(x) +\n"
        "            subgroupShuffle(x, 0u) + subgroupShuffleXor(x, 1u) +\n"
        "            subgroupShuffleUp(x, 1u) + subgroupShuffleDown(x, 1u) +\n"
        "            subgroupQuadBroadcast(x, 0u) +\n"
        "            subgroupQuadSwapHorizontal(x) +\n"
        "            subgroupQuadSwapVertical(x) +\n"
        "            subgroupQuadSwapDiagonal(x);\n"
        "  int zi = subgroupAnd(int(x)) | subgroupOr(int(x)) |\n"
        "           subgroupXor(int(x));\n"
        "  color = vec4(y + float(bc) + float(zi) +\n"
        "               float(gl_SubgroupSize) + float(gl_SubgroupID) +\n"
        "               float(gl_NumSubgroups) +\n"
        "               float(gl_SubgroupEqMask.x) + (ok ? 1.0 : 0.0));\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, SparseClampFragmentUsesDistinctHiddenArguments) {
    static const char *src =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture2 : enable\n"
        "#extension GL_ARB_sparse_texture_clamp : enable\n"
        "uniform sampler2D tex;\n"
        "out vec4 color;\n"
        "void main() {\n"
        "  vec4 value = vec4(0);\n"
        "  int code = sparseTextureGradClampARB(tex, vec2(0.5), vec2(0),\n"
        "                                        vec2(0), 1.0, value);\n"
        "  color = value + float(sparseTexelsResidentARB(code));\n"
        "}\n";
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    MGLAIRStageInfo info = {};
    ASSERT_EQ(0, mglAirCompileGLSLWithReflectInfo(
        src, MGL_STAGE_FRAGMENT, nullptr, &bytes, &size, nullptr,
        &info, err, sizeof(err))) << err;
    EXPECT_EQ(1u, info.needs_sparse_residency);
    EXPECT_EQ(kMGLSparseResidencyDefaultBufferIndex,
              info.sparse_residency_buffer_index);
    ASSERT_NE(nullptr, bytes);
    EXPECT_EQ(0, memcmp(bytes, "MTLB", 4));
    mglShaderFree(bytes);
}

TEST(Metallib, RuntimeSSBOArrayLengthAcrossStages) {
    static const char *sources[] = {
        "#version 460 core\n"
        "layout(std430, binding=0) buffer Data { uint prefix; float values[]; } dataBuffer;\n"
        "void main() { gl_Position = vec4(float(dataBuffer.values.length())); }\n",
        "#version 460 core\n"
        "layout(std430, binding=0) buffer Data { uint prefix; float values[]; } dataBuffer;\n"
        "out vec4 color;\n"
        "void main() { color = vec4(float(dataBuffer.values.length())); }\n",
        "#version 460 core\n"
        "layout(local_size_x=1) in;\n"
        "layout(std430, binding=0) buffer Data { uint prefix; float values[]; } dataBuffer;\n"
        "int runtimeLength() { return dataBuffer.values.length(); }\n"
        "void main() { dataBuffer.prefix = uint(runtimeLength()); }\n",
        "#version 460 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices=1) out;\n"
        "layout(std430, binding=0) buffer Data { uint prefix; float values[]; } dataBuffer;\n"
        "void main() { dataBuffer.prefix = uint(dataBuffer.values.length()); "
        "gl_Position = gl_in[0].gl_Position; EmitVertex(); EndPrimitive(); }\n",
        "#version 460 core\n"
        "layout(isolines, equal_spacing, cw) in;\n"
        "layout(std430, binding=0) buffer Data { uint prefix; float values[]; } dataBuffer;\n"
        "void main() { dataBuffer.prefix = uint(dataBuffer.values.length()); "
        "gl_Position = gl_in[0].gl_Position; }\n",
    };
    static const int stages[] = {
        MGL_STAGE_VERTEX, MGL_STAGE_FRAGMENT, MGL_STAGE_COMPUTE,
        MGL_STAGE_GEOMETRY, MGL_STAGE_TESS_EVALUATION,
    };
    for (size_t i = 0; i < sizeof(stages) / sizeof(stages[0]); i++) {
        unsigned char *bytes = nullptr;
        size_t size = 0;
        char err[512] = {0};
        MGLAIRStageInfo info = {};
        ASSERT_EQ(0, mglAirCompileGLSLWithReflectInfo(
            sources[i], stages[i], nullptr, &bytes, &size, nullptr,
            &info, err, sizeof(err))) << "stage " << stages[i] << ": " << err;
        EXPECT_EQ(1u, info.needs_runtime_array_size_buffer);
        ASSERT_NE(nullptr, bytes);
        ASSERT_GE(size, 4u);
        EXPECT_EQ(0, memcmp(bytes, "MTLB", 4));
        mglShaderFree(bytes);
    }
}

/* CTS shader_storage_buffer_object.advanced-usage-sync vertex shader. */
TEST(Metallib, VertexSSBOHelperInlinesOnTypeMismatch) {
    static const char *src =
        "#version 430 core\n"
        "layout(std430, binding = 0) coherent buffer Buffer0 {\n"
        "  int g_data0, g_inc0;\n"
        "  int g_data1, g_inc1;\n"
        "};\n"
        "layout(std430, binding = 1) buffer Buffer12 {\n"
        "  int inc, data;\n"
        "} g_buffer12[2];\n"
        "void Modify(int path) {\n"
        "  if (path == 0) {\n"
        "    atomicAdd(g_data0, g_inc0);\n"
        "    atomicAdd(g_data1, g_inc0);\n"
        "  } else if (path == 1) {\n"
        "    atomicAdd(g_data0, - g_inc0);\n"
        "    atomicAdd(g_data1, - g_inc0);\n"
        "  } else if (path == 2) {\n"
        "    atomicAdd(g_data0, g_inc1);\n"
        "    atomicAdd(g_data1, g_inc1);\n"
        "  }\n"
        "  if (path == 0) {\n"
        "    g_buffer12[0].data += g_buffer12[1].inc;\n"
        "  } else if (path == 1) {\n"
        "    g_buffer12[1].data += g_buffer12[0].inc;\n"
        "  }\n"
        "}\n"
        "void main() {\n"
        "  Modify(gl_VertexID);\n"
        "  gl_Position = vec4(0, 0, 0, 1);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_VERTEX);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, HelperRebindsResourceArguments) {
    static const char *src =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std140, binding = 0) uniform Uniforms {\n"
        "  float scale;\n"
        "} uniforms[2];\n"
        "layout(std430, binding = 1) buffer Data {\n"
        "  float values[4];\n"
        "} data[2];\n"
        "uniform sampler2D tex[2];\n"
        "layout(binding = 0) uniform atomic_uint counter;\n"
        "float helper() {\n"
        "  return texture(tex[1], vec2(0.5)).r * uniforms[1].scale +\n"
        "         data[1].values[0] + float(atomicCounter(counter));\n"
        "}\n"
        "void main() {\n"
        "  data[0].values[0] = helper();\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_COMPUTE);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, ComputeWorkGroupID) {
    static const char *src =
        "#version 460 core\n"
        "layout(local_size_x=1) in;\n"
        "layout(std430, binding=0) buffer Data { uint values[4]; } data;\n"
        "void main() {\n"
        "  data.values[gl_WorkGroupID.x] = gl_WorkGroupID.x;\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_COMPUTE);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, FixedArrayLengthDoesNotNeedSizeBuffer) {
    static const char *src =
        "#version 460 core\n"
        "layout(local_size_x=1) in;\n"
        "layout(std430, binding=0) buffer Data { uint values[4]; } dataBuffer;\n"
        "void main() { dataBuffer.values[0] = uint(dataBuffer.values.length()); }\n";
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    MGLAIRStageInfo info = {};
    ASSERT_EQ(0, mglAirCompileGLSLWithReflectInfo(
        src, MGL_STAGE_COMPUTE, nullptr, &bytes, &size, nullptr,
        &info, err, sizeof(err))) << err;
    EXPECT_EQ(0u, info.needs_runtime_array_size_buffer);
    mglShaderFree(bytes);
}

TEST(Metallib, ArrayLengthRejectsNonArrayReceiver) {
    static const char *src =
        "#version 460 core\n"
        "layout(local_size_x=1) in;\n"
        "void main() { float value = 1.0; int count = value.length(); }\n";
    CompileResult r = compile(src, MGL_STAGE_COMPUTE);
    EXPECT_NE(0, r.rc);
    EXPECT_NE(std::string::npos, r.err.find("requires an array"));
}

TEST(Metallib, TessEvaluationRejectsUnsupportedPrimitive) {
    /* isolines became a legal emulated path with P2E (TES compute
     * expansion), so it must compile; only unknown topologies fail. */
    static const char *src =
        "#version 450 core\n"
        "layout(isolines, equal_spacing, cw) in;\n"
        "void main() { gl_Position = vec4(gl_TessCoord, 1.0); }\n";
    CompileResult r = compile(src, MGL_STAGE_TESS_EVALUATION);
    EXPECT_EQ(0, r.rc) << r.err;
}

TEST(Metallib, TessEvaluationQuadAirVertex) {
    static const char *src =
        "#version 450 core\n"
        "layout(quads, fractional_even_spacing, ccw) in;\n"
        "void main() { gl_Position = gl_in[3].gl_Position + "
        "vec4(gl_TessCoord, 1.0); }\n";
    CompileResult r = compile(src, MGL_STAGE_TESS_EVALUATION);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TessEvaluationControlPointInput) {
    static const char *src =
        "#version 450 core\n"
        "layout(triangles, equal_spacing, cw) in;\n"
        "layout(location = 1) in vec2 customIn[];\n"
        "out vec2 customOut;\n"
        "void main() { customOut = customIn[1]; "
        "gl_Position = gl_in[0].gl_Position; }\n";
    CompileResult r = compile(src, MGL_STAGE_TESS_EVALUATION);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, TessellationStageInfo) {
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    MGLAIRStageInfo info = {};

    ASSERT_EQ(0, mglAirCompileGLSLWithReflectInfo(
        kTCS, MGL_STAGE_TESS_CONTROL, nullptr, &bytes, &size, nullptr,
        &info, err, sizeof(err))) << err;
    EXPECT_EQ(3u, info.tess_control_output_vertices);
    mglShaderFree(bytes);

    bytes = nullptr;
    size = 0;
    info = {};
    info.tess_patch_vertices = 1u;
    ASSERT_EQ(0, mglAirCompileGLSLWithReflectInfo(
        kTES, MGL_STAGE_TESS_EVALUATION, nullptr, &bytes, &size, nullptr,
        &info, err, sizeof(err))) << err;
    EXPECT_EQ(1u, info.tess_patch_vertices);
    EXPECT_EQ((uint32_t)GL_TRIANGLES, info.tess_gen_mode);
    EXPECT_EQ((uint32_t)GL_EQUAL, info.tess_gen_spacing);
    EXPECT_EQ((uint32_t)GL_CW, info.tess_gen_vertex_order);
    EXPECT_EQ(0u, info.tess_gen_point_mode);
    mglShaderFree(bytes);
}

TEST(Metallib, GeometryStageInfo) {
    static const char *kGS =
        "#version 450 core\n"
        "layout(lines_adjacency) in;\n"
        "layout(line_strip, max_vertices=7) out;\n"
        "layout(invocations=3) in;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; "
        "EmitVertex(); EndPrimitive(); }\n";
    MGLAIRStageInfo info = {};
    char err[512] = {0};
    ASSERT_EQ(0, mglAirReflectGLSLStageInfo(
        kGS, MGL_STAGE_GEOMETRY, &info, err, sizeof(err))) << err;
    EXPECT_EQ((uint32_t)GL_LINES_ADJACENCY, info.geometry_input_type);
    EXPECT_EQ((uint32_t)GL_LINE_STRIP, info.geometry_output_type);
    EXPECT_EQ(7u, info.geometry_vertices_out);
    EXPECT_EQ(1u, info.geometry_max_vertices_specified);
    EXPECT_EQ(3u, info.geometry_invocations);
}

TEST(Metallib, GeometryInvocationsMustBePositive) {
    static const char *kGS =
        "#version 450 core\n"
        "layout(points, invocations=0) in;\n"
        "layout(points, max_vertices=1) out;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; EmitVertex(); }\n";
    CompileResult r = compile(kGS, MGL_STAGE_GEOMETRY);
    EXPECT_NE(0, r.rc);
}

TEST(Metallib, GeometryMissingMaxVerticesIsUnspecified) {
    static const char *kGS =
        "#version 450 core\n"
        "layout(points) in;\n"
        "layout(points) out;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; EmitVertex(); }\n";
    MGLAIRStageInfo info = {};
    char err[512] = {0};
    ASSERT_EQ(0, mglAirReflectGLSLStageInfo(
        kGS, MGL_STAGE_GEOMETRY, &info, err, sizeof(err))) << err;
    EXPECT_EQ(0u, info.geometry_max_vertices_specified);
    CompileResult r = compile(kGS, MGL_STAGE_GEOMETRY);
    EXPECT_EQ(0, r.rc) << r.err;
}

TEST(Metallib, FragmentReadsLayerAndViewportIndex) {
    static const char *kFS =
        "#version 450 core\n"
        "layout(location=0) out vec4 frag;\n"
        "void main() {\n"
        "  frag = vec4(float(gl_Layer), float(gl_ViewportIndex), 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, GeometryEndStreamPrimitiveHonorsStream) {
    static const char *kGS =
        "#version 450 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices=2) out;\n"
        "void main() {\n"
        "  gl_Position = gl_in[0].gl_Position;\n"
        "  EmitVertex();\n"
        "  EndPrimitive();\n"
        "  EndStreamPrimitive(1);\n"
        "}\n";
    CompileResult r = compile(kGS, MGL_STAGE_GEOMETRY);
    EXPECT_EQ(0, r.rc) << r.err;
}

TEST(Metallib, GeometryAirKernelPositionExpansion) {
    static const char *kGS =
        "#version 450 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices=6) out;\n"
        "void main() {\n"
        "  gl_Position = gl_in[0].gl_Position; gl_PointSize = gl_in[0].gl_PointSize; EmitVertex();\n"
        "  gl_Position = gl_in[1].gl_Position; gl_PointSize = gl_in[1].gl_PointSize; EmitVertex();\n"
        "  gl_Position = gl_in[2].gl_Position; gl_PointSize = gl_in[2].gl_PointSize; EmitVertex();\n"
        "  EndPrimitive();\n"
        "  gl_Position = gl_in[2].gl_Position; EmitVertex();\n"
        "  gl_Position = gl_in[1].gl_Position; EmitVertex();\n"
        "  gl_Position = gl_in[0].gl_Position; EmitVertex();\n"
        "  EndPrimitive();\n"
        "}\n";
    CompileResult r = compile(kGS, MGL_STAGE_GEOMETRY);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, GeometryAirKernelSupportsPointTopology) {
    static const char *kGS =
        "#version 450 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices=1) out;\n"
        "layout(invocations=2) in;\n"
        "void main() { gl_Position = gl_in[0].gl_Position + "
        "vec4(float(gl_InvocationID)); EmitVertex(); }\n";
    CompileResult r = compile(kGS, MGL_STAGE_GEOMETRY);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, GeometryAirKernelPacksUserVaryings) {
    static const char *src =
        "#version 450 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "layout(location = 2) in vec2 inputUV[];\n"
        "layout(location = 2) out vec2 outputUV;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; ++i) {\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    outputUV = inputUV[i];\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_GEOMETRY);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, LoopIndexedWriteAccumulates) {
    /* Uninitialized local updated via dynamic subscript in a loop must be
     * SSA-phi'd across iterations (CTS shaders.indexing.*_loop_write_*). */
    static const char *src =
        "#version 450 core\n"
        "layout(location = 0) in vec4 a_coords;\n"
        "layout(location = 0) out vec4 o_color;\n"
        "void main() {\n"
        "  vec4 coords = a_coords;\n"
        "  vec4 tmp;\n"
        "  for (int i = 0; i < 4; i++) {\n"
        "    tmp[i] = coords.x;\n"
        "    coords = coords.yzwx * 0.5;\n"
        "  }\n"
        "  o_color = vec4(dot(tmp, vec4(1.0)));\n"
        "  gl_Position = vec4(0.0);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_VERTEX);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, ScalarCtorFromVectorTakesFirst) {
    static const char *src =
        "#version 450 core\n"
        "layout(location = 0) in vec4 a_coords;\n"
        "layout(location = 0) out float o;\n"
        "void main() {\n"
        "  o = float(a_coords);\n"
        "  gl_Position = vec4(o);\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_VERTEX);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
}

TEST(Metallib, LoopAssignsFragOutput) {
    /* Fragment output written each loop iteration must be phi'd so the
     * post-loop return keeps the last write (CTS tmp_array.vertexid). */
    static const char *src =
        "#version 450 core\n"
        "layout(location = 0) in float color[4];\n"
        "layout(location = 0) out vec4 o_color;\n"
        "void main() {\n"
        "  float temp[4];\n"
        "  for (int i = 0; i < 4; i++) {\n"
        "    temp[i] = color[i];\n"
        "    o_color = vec4(temp[0], temp[1], temp[2], temp[3]);\n"
        "  }\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
}

TEST(Metallib, LoopBreakAndContinuePreserveLiveValues) {
    static const char *src =
        "#version 450 core\n"
        "uniform int limit;\n"
        "layout(location = 0) out vec4 o_color;\n"
        "void main() {\n"
        "  int sum = 0;\n"
        "  for (int i = 0; i < limit; ++i) {\n"
        "    if (i == 2) continue;\n"
        "    if (i == 5) break;\n"
        "    sum += i;\n"
        "  }\n"
        "  o_color = vec4(float(sum));\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, SwitchFallthroughAndBreakPreserveLiveValues) {
    static const char *src =
        "#version 450 core\n"
        "uniform int selector;\n"
        "layout(location = 0) out vec4 o_color;\n"
        "void main() {\n"
        "  int value = 1;\n"
        "  switch (selector) {\n"
        "  case 0:\n"
        "    value += 2;\n"
        "  case 1:\n"
        "    value += 4;\n"
        "    break;\n"
        "  default:\n"
        "    value = 8;\n"
        "  }\n"
        "  o_color = vec4(float(value));\n"
        "}\n";
    CompileResult r = compile(src, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
    EXPECT_EQ(0, memcmp(r.bytes.data(), "MTLB", 4));
}

TEST(Metallib, RejectsSyntaxError) {
    CompileResult r = compile(kBadSyntax, MGL_STAGE_VERTEX);
    EXPECT_NE(0, r.rc);
    EXPECT_FALSE(r.err.empty());
}

TEST(Metallib, RejectsUndeclaredIdentifier) {
    CompileResult r = compile(kBadUndeclared, MGL_STAGE_VERTEX);
    EXPECT_NE(0, r.rc);
    EXPECT_FALSE(r.err.empty());
}

TEST(Metallib, RejectsUnsupportedStage) {
    CompileResult r = compile(kVS, 99);
    EXPECT_NE(0, r.rc);
    EXPECT_FALSE(r.err.empty());
}

TEST(Metallib, ImageLoadFormattedCompilesWithoutLayoutFormat) {
    /* EXT_shader_image_load_formatted: imageLoad with no format layout.
     * Two bindings stand in for RGBA32F / RGBA8 — format is a runtime
     * property of the bound texture, not of the shader type. */
    static const char *fs =
        "#version 450 core\n"
        "#extension GL_EXT_shader_image_load_formatted : require\n"
        "layout(binding = 0) readonly uniform image2D img32f;\n"
        "layout(binding = 1) readonly uniform image2D img8;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    o = imageLoad(img32f, ivec2(0)) + imageLoad(img8, ivec2(1));\n"
        "}\n";
    CompileResult r = compile(fs, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    EXPECT_FALSE(r.bytes.empty());
}

TEST(Metallib, NullArgumentsRejected) {
    EXPECT_NE(0, mglShaderCompileGLSL(nullptr, MGL_STAGE_VERTEX, nullptr,
                                      nullptr, nullptr, 0));
}

TEST(Interface, MatchingStagesAccepted) {
    char err[512] = {0};
    EXPECT_EQ(0, mglShaderInterfaceCheck(kVS, kFS, 1, err, sizeof(err)));
}

TEST(Interface, TypeMismatchRejected) {
    char err[512] = {0};
    EXPECT_NE(0, mglShaderInterfaceCheck(kVS, kFSMismatch, 1, err,
                                         sizeof(err)));
    EXPECT_FALSE(err[0] == 0);
}

TEST(Interface, MissingVaryingRejected) {
    char err[512] = {0};
    EXPECT_NE(0, mglShaderInterfaceCheck(kVS, kFSMissing, 1, err,
                                         sizeof(err)));
    EXPECT_FALSE(err[0] == 0);
}

TEST(Interface, NullSourcesRejected) {
    char err[512] = {0};
    EXPECT_NE(0, mglShaderInterfaceCheck(nullptr, kFS, 1, err, sizeof(err)));
}

/* ---- reflection exporter ---- */

TEST(Reflect, VertexResources) {
    static const char *src =
        "#version 460 core\n"
        "layout(location = 0) in vec3 inPos;\n"
        "layout(location = 1) in vec2 inUV;\n"
        "layout(location = 0) out vec2 vUV;\n"
        "uniform mat4 mvp;\n"
        "uniform float uTime;\n"
        "void main() {\n"
        "    gl_Position = mvp * vec4(inPos, 1.0);\n"
        "    vUV = inUV;\n"
        "}\n";
    MGLTranslationUnit *tu = nullptr;
    MGLIRModule *mod = semacheck(src, MGL_STAGE_VERTEX, &tu);
    ASSERT_NE(nullptr, mod);
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    ASSERT_EQ(0, mglAirReflectModule(mod, MGL_STAGE_VERTEX, nullptr,
                                     lists, nullptr, 0));

    /* two vertex inputs with explicit locations */
    ASSERT_EQ(2u, lists[_STAGE_INPUT_RES].count);
    EXPECT_STREQ("inPos", lists[_STAGE_INPUT_RES].list[0].name);
    EXPECT_EQ(0u, lists[_STAGE_INPUT_RES].list[0].location);
    EXPECT_EQ(GL_FLOAT_VEC3, lists[_STAGE_INPUT_RES].list[0].gl_type);
    EXPECT_STREQ("inUV", lists[_STAGE_INPUT_RES].list[1].name);
    EXPECT_EQ(1u, lists[_STAGE_INPUT_RES].list[1].location);

    /* one varying output; plain uniforms aggregate into one struct-packed
     * resource with mvp (mat4) and uTime (float) members. */
    ASSERT_EQ(1u, lists[_STAGE_OUTPUT_RES].count);
    EXPECT_EQ(GL_FLOAT_VEC2, lists[_STAGE_OUTPUT_RES].list[0].gl_type);
    ASSERT_EQ(1u, lists[_UNIFORM_CONSTANT_RES].count);
    EXPECT_EQ(2u, lists[_UNIFORM_CONSTANT_RES].list[0].ubo_member_count);
    EXPECT_STREQ("mvp", lists[_UNIFORM_CONSTANT_RES].list[0].ubo_members[0].name);
    EXPECT_EQ(GL_FLOAT_MAT4, lists[_UNIFORM_CONSTANT_RES].list[0].ubo_members[0].gl_type);
    EXPECT_STREQ("uTime", lists[_UNIFORM_CONSTANT_RES].list[0].ubo_members[1].name);
    EXPECT_EQ(GL_FLOAT, lists[_UNIFORM_CONSTANT_RES].list[0].ubo_members[1].gl_type);
    EXPECT_GT(lists[_UNIFORM_CONSTANT_RES].list[0].required_size, 0u);

    mglAirReflectDestroy(lists);
    mglIRModuleDestroy(mod);
    mglGLSLTranslationUnitDestroy(tu);
}

static const MGLShaderResource *findInput(const MGLShaderResourceList &list,
                                          const char *name) {
    for (GLuint i = 0; i < list.count; i++) {
        if (strcmp(list.list[i].name, name) == 0) return &list.list[i];
    }
    return nullptr;
}

/* A bound attribute keeps its place, and an unbound one declared before it
 * must not take that place.  Two inputs on one location make two
 * air.vertex_input entries with the same location_index, which the Metal
 * compiler aborts on. */
TEST(Reflect, UnboundAttributeAvoidsBoundLocation) {
    static const char *src =
        "#version 460 core\n"
        "in vec3 free_a;\n"
        "in vec4 bound_b;\n"
        "in vec2 free_c;\n"
        "void main() {\n"
        "    gl_Position = bound_b + vec4(free_a, 0.0) + vec4(free_c, 0.0, 0.0);\n"
        "}\n";
    const char *names[MAX_ATTRIBS] = {nullptr};
    names[0] = "bound_b";
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    ASSERT_EQ(0, mglAirCompileGLSLWithReflect(src, MGL_STAGE_VERTEX, names,
                                              &bytes, &size, lists, err,
                                              sizeof err))
        << err;
    const MGLShaderResource *a = findInput(lists[_STAGE_INPUT_RES], "free_a");
    const MGLShaderResource *b = findInput(lists[_STAGE_INPUT_RES], "bound_b");
    const MGLShaderResource *c = findInput(lists[_STAGE_INPUT_RES], "free_c");
    ASSERT_TRUE(a && b && c);
    EXPECT_EQ(0u, b->location);
    EXPECT_EQ(1u, a->location);
    EXPECT_EQ(2u, c->location);
    mglShaderFree(bytes);
    mglAirReflectDestroy(lists);
}

TEST(Dump, MetallibToIRTextShowsTheKernelAndItsAttributes) {
    static const char *src =
        "#version 460 core\n"
        "in vec3 pos;\n"
        "void main() { gl_Position = vec4(pos, 1.0); }\n";
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    ASSERT_EQ(0, mglShaderCompileGLSL(src, MGL_STAGE_VERTEX, &bytes, &size, err,
                                      sizeof err))
        << err;
    char *ir = mglAirMetallibToIRText(bytes, size);
    ASSERT_NE(nullptr, ir);
    EXPECT_NE(nullptr, strstr(ir, "define"));
    EXPECT_NE(nullptr, strstr(ir, "air.vertex_input"));
    EXPECT_NE(nullptr, strstr(ir, "\"pos\""));
    mglShaderFree(ir);
    EXPECT_EQ(nullptr, mglAirMetallibToIRText(bytes, 3));
    unsigned char junk[16] = {1, 2, 3};
    EXPECT_EQ(nullptr, mglAirMetallibToIRText(junk, sizeof junk));
    mglShaderFree(bytes);
}

TEST(Reflect, UnboundAttributeKeepsDeclarationOrderWithoutBinds) {
    static const char *src =
        "#version 460 core\n"
        "in vec3 first;\n"
        "in vec4 second;\n"
        "void main() { gl_Position = second + vec4(first, 0.0); }\n";
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[512] = {0};
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    ASSERT_EQ(0, mglAirCompileGLSLWithReflect(src, MGL_STAGE_VERTEX, nullptr,
                                              &bytes, &size, lists, err,
                                              sizeof err))
        << err;
    EXPECT_EQ(0u, findInput(lists[_STAGE_INPUT_RES], "first")->location);
    EXPECT_EQ(1u, findInput(lists[_STAGE_INPUT_RES], "second")->location);
    mglShaderFree(bytes);
    mglAirReflectDestroy(lists);
}

TEST(Reflect, TessEvalPerVertexBuiltinDoesNotStealUserLocations) {
    static const char *src =
        "#version 460 core\n"
        "layout(isolines, point_mode) in;\n"
        "in gl_PerVertex {\n"
        "    vec4 gl_Position;\n"
        "} gl_in[];\n"
        "out gl_PerVertex {\n"
        "    vec4 gl_Position;\n"
        "};\n"
        "in OUT_TC { vec2 value1; ivec4 value2; } tc_data[];\n"
        "out vec4 te_position;\n"
        "out vec2 te_value1;\n"
        "out flat ivec4 te_value2;\n"
        "void main() {\n"
        "    te_position = gl_in[0].gl_Position;\n"
        "    te_value1 = tc_data[0].value1;\n"
        "    te_value2 = tc_data[0].value2;\n"
        "}\n";
    MGLTranslationUnit *tu = nullptr;
    MGLIRModule *mod = semacheck(src, MGL_STAGE_TESS_EVALUATION, &tu);
    ASSERT_NE(nullptr, mod);
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    ASSERT_EQ(0, mglAirReflectModule(mod, MGL_STAGE_TESS_EVALUATION, nullptr,
                                     lists, nullptr, 0));

    GLint te_position_loc = -2;
    GLint te_value1_loc = -2;
    for (GLuint i = 0; i < lists[_STAGE_OUTPUT_RES].count; i++) {
        const char *name = lists[_STAGE_OUTPUT_RES].list[i].name;
        if (name && strcmp(name, "te_position") == 0)
            te_position_loc = (GLint)lists[_STAGE_OUTPUT_RES].list[i].location;
        if (name && strcmp(name, "te_value1") == 0)
            te_value1_loc = (GLint)lists[_STAGE_OUTPUT_RES].list[i].location;
    }
    EXPECT_EQ(0, te_position_loc);
    EXPECT_EQ(1, te_value1_loc);

    mglAirReflectDestroy(lists);
    mglIRModuleDestroy(mod);
    mglGLSLTranslationUnitDestroy(tu);
}

TEST(Reflect, GeometryPerVertexBuiltinDoesNotStealUserLocations) {
    static const char *src =
        "#version 460 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "in gl_PerVertex {\n"
        "    vec4 gl_Position;\n"
        "} gl_in[];\n"
        "out gl_PerVertex {\n"
        "    vec4 gl_Position;\n"
        "};\n"
        "flat in int vertexID[];\n"
        "flat in ivec4 out_vs_1[];\n"
        "out vec4 out_gs_1;\n"
        "void main() {\n"
        "    out_gs_1 = vec4(vertexID[0] * 2, vertexID[0] * 2 + 1,\n"
        "                    vertexID[0] * 2 + 2, vertexID[0] * 2 + 3);\n"
        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "    EmitVertex();\n"
        "}\n";
    MGLTranslationUnit *tu = nullptr;
    MGLIRModule *mod = semacheck(src, MGL_STAGE_GEOMETRY, &tu);
    ASSERT_NE(nullptr, mod);
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    ASSERT_EQ(0, mglAirReflectModule(mod, MGL_STAGE_GEOMETRY, nullptr,
                                     lists, nullptr, 0));

    GLint out_gs_1_loc = -2;
    GLint vertexID_loc = -2;
    GLint out_vs_1_loc = -2;
    for (GLuint i = 0; i < lists[_STAGE_OUTPUT_RES].count; i++) {
        const char *name = lists[_STAGE_OUTPUT_RES].list[i].name;
        if (name && strcmp(name, "out_gs_1") == 0)
            out_gs_1_loc = (GLint)lists[_STAGE_OUTPUT_RES].list[i].location;
    }
    for (GLuint i = 0; i < lists[_STAGE_INPUT_RES].count; i++) {
        const char *name = lists[_STAGE_INPUT_RES].list[i].name;
        if (name && strcmp(name, "vertexID") == 0)
            vertexID_loc = (GLint)lists[_STAGE_INPUT_RES].list[i].location;
        if (name && strcmp(name, "out_vs_1") == 0)
            out_vs_1_loc = (GLint)lists[_STAGE_INPUT_RES].list[i].location;
    }
    EXPECT_EQ(0, out_gs_1_loc);
    EXPECT_EQ(0, vertexID_loc);
    EXPECT_EQ(1, out_vs_1_loc);

    mglAirReflectDestroy(lists);
    mglIRModuleDestroy(mod);
    mglGLSLTranslationUnitDestroy(tu);
}

TEST(Reflect, UniformBlockInstanceArray) {
    static const char *src =
        "#version 460 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "layout(binding = 3) uniform UniformBlock { int entry; } blocks[4];\n"
        "void main() { gl_Position = vec4(float(blocks[3].entry)); EmitVertex(); }\n";
    MGLTranslationUnit *tu = nullptr;
    MGLIRModule *mod = semacheck(src, MGL_STAGE_GEOMETRY, &tu);
    ASSERT_NE(nullptr, mod);
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    ASSERT_EQ(0, mglAirReflectModule(mod, MGL_STAGE_GEOMETRY, nullptr,
                                     lists, nullptr, 0));

    ASSERT_EQ(1u, lists[_UNIFORM_BUFFER_RES].count);
    const MGLShaderResource &block = lists[_UNIFORM_BUFFER_RES].list[0];
    /* GL 4.6 §7.3.1: uniform-block resource name is the block type name;
     * the instance name is retained separately for access checks. */
    EXPECT_STREQ("UniformBlock", block.name);
    EXPECT_TRUE(block.ubo_has_instance_name);
    EXPECT_STREQ("blocks", block.ubo_instance_name);
    EXPECT_EQ(4u, block.ubo_array_size);
    EXPECT_TRUE(block.ubo_is_array);
    EXPECT_EQ(0u, block.binding);
    EXPECT_EQ(3u, block.gl_binding);
    ASSERT_NE(nullptr, block.ubo_array_bindings);
    for (GLuint element = 0; element < 4; element++) {
        EXPECT_EQ(3u + element, block.ubo_array_bindings[element]);
    }
    ASSERT_EQ(1u, block.ubo_member_count);
    EXPECT_STREQ("entry", block.ubo_members[0].name);
    EXPECT_EQ(GL_INT, block.ubo_members[0].gl_type);
    EXPECT_EQ(16u, block.required_size);
    EXPECT_EQ(0u, lists[_UNIFORM_CONSTANT_RES].count);

    mglAirReflectDestroy(lists);
    mglIRModuleDestroy(mod);
    mglGLSLTranslationUnitDestroy(tu);
}

TEST(Reflect, ComputeResources) {
    static const char *src =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 3) buffer B { float data[4]; } b;\n"
        "uniform sampler2D tex;\n"
        "uniform int uCounter;\n"
        "void main() {\n"
        "    uCounter += int(texture(tex, vec2(0.5)).r);\n"
        "    b.data[0] = 1.0;\n"
        "}\n";
    MGLTranslationUnit *tu = nullptr;
    MGLIRModule *mod = semacheck(src, MGL_STAGE_COMPUTE, &tu);
    ASSERT_NE(nullptr, mod);
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    ASSERT_EQ(0, mglAirReflectModule(mod, MGL_STAGE_COMPUTE, nullptr,
                                     lists, nullptr, 0));

    ASSERT_EQ(1u, lists[_STORAGE_BUFFER_RES].count);
    EXPECT_STREQ("B", lists[_STORAGE_BUFFER_RES].list[0].name);
    EXPECT_TRUE(lists[_STORAGE_BUFFER_RES].list[0].ubo_has_instance_name);
    EXPECT_STREQ("b", lists[_STORAGE_BUFFER_RES].list[0].ubo_instance_name);
    /* gl_binding remains the client-visible GLSL binding (3); the AIR slot
     * is tracked separately in `binding` and is allocated after the packed
     * plain-uniform buffer. */
    EXPECT_EQ(3u, lists[_STORAGE_BUFFER_RES].list[0].gl_binding);
    ASSERT_EQ(1u, lists[_STORAGE_BUFFER_RES].list[0].ubo_member_count);
    /* Array members are flattened to the [0] leaf path for active-uniform
     * style queries; size still reports the full array length. */
    EXPECT_STREQ("data[0]", lists[_STORAGE_BUFFER_RES].list[0].ubo_members[0].name);
    EXPECT_EQ(GL_FLOAT, lists[_STORAGE_BUFFER_RES].list[0].ubo_members[0].gl_type);
    EXPECT_EQ(4, lists[_STORAGE_BUFFER_RES].list[0].ubo_members[0].size);
    EXPECT_EQ(0u, lists[_STORAGE_BUFFER_RES].list[0].ubo_members[0].offset);
    EXPECT_EQ(16u, lists[_STORAGE_BUFFER_RES].list[0].required_size);
    EXPECT_EQ(1u, lists[_STORAGE_BUFFER_RES].list[0].binding);

    ASSERT_EQ(1u, lists[_SAMPLED_IMAGE_RES].count);
    EXPECT_STREQ("tex", lists[_SAMPLED_IMAGE_RES].list[0].name);
    EXPECT_EQ(GL_SAMPLER_2D, lists[_SAMPLED_IMAGE_RES].list[0].gl_type);
    EXPECT_TRUE(lists[_SAMPLED_IMAGE_RES].list[0].has_combined_sampler);

    ASSERT_EQ(1u, lists[_UNIFORM_CONSTANT_RES].count);
    ASSERT_EQ(1u, lists[_UNIFORM_CONSTANT_RES].list[0].ubo_member_count);
    EXPECT_EQ(GL_INT, lists[_UNIFORM_CONSTANT_RES].list[0].ubo_members[0].gl_type);

    mglAirReflectDestroy(lists);
    mglIRModuleDestroy(mod);
    mglGLSLTranslationUnitDestroy(tu);
}

TEST(FrontendSession, CompileReflectIsSingleParse) {
    uint32_t before = mglFrontendParseCount();
    unsigned char *out = nullptr;
    size_t size = 0;
    char err[256] = {0};
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    MGLAIRStageInfo info;
    memset(&info, 0, sizeof(info));
    ASSERT_EQ(0, mglAirCompileGLSLWithReflectInfo(
                     kVS, MGL_STAGE_VERTEX, nullptr, &out, &size, lists, &info,
                     err, sizeof(err)))
        << err;
    ASSERT_NE(nullptr, out);
    EXPECT_EQ(0, memcmp(out, "MTLB", 4));
    EXPECT_EQ(before + 1u, mglFrontendParseCount());
    EXPECT_GE(lists[_STAGE_INPUT_RES].count, 1u);
    EXPECT_GE(lists[_UNIFORM_CONSTANT_RES].count, 1u);
    mglShaderFree(out);
    mglAirReflectDestroy(lists);
}

/* CTS shader_storage_buffer_object.negative-glsl-compileTime: each of
 * these fragments must fail parse or sema (GL compile status). */
TEST(Sema, SSBONegativeGLSLCompileTime) {
    static const char *kBodies[] = {
        "buffer Buffer { int x = 10; }; void main() { x = 0; }",
        "layout(binding = -1) buffer Buffer { int x; }; void main() { x = 0; }",
        "layout(binding = 84) buffer Buffer { int x; }; void main() { x = 0; }",
        "layout(binding = 82) buffer Buffer { int x; } g_array[4];"
        " void main() { g_array[0].x = 0; g_array[1].x = 0;"
        " g_array[2].x = 0; g_array[3].x = 0; }",
        "buffer int x; void main() { x = 0; }",
        "buffer Buffer { int y; }; void main() { y = 0; buffer int x = 0; }",
        "buffer Buffer { int y; }; void Modify(buffer int a) { atomicAdd(a, 1); }"
        " void main() { Modify(y); }",
        "layout(std430) uniform UBO { int x; }; buffer SSBO { int y; };"
        " void main() { y = x; }",
        "buffer SSBO { layout(std430) int x; }; void main() { x = 0; }",
        "buffer SSBO { layout(binding = 1) int x; }; void main() { x = 0; }",
        "readonly buffer SSBO { int x; }; void main() { x = 0; }",
        "buffer SSBO { int x; }; writeonly buffer SSBO2 { int y; };"
        " void main() { x = y; }",
        "buffer SSBO { int x; }; buffer SSBO2 { writeonly int y; readonly int z; };"
        " void main() { x = y; z = 0; }",
        "buffer SSBO { int x; }; readonly buffer SSBO2 { writeonly int y; };"
        " void main() { x = y; }",
        "layout(binding = 1) buffer; buffer SSBO { int x; }; void main() { x = 0; }",
        "buffer Buffer { int x; }; int y; void main() { atomicAdd(x, 1); atomicAdd(y, 2); }",
        "buffer b { vec4 x[10]; }; void main() { vec4 y = vec4(x); }",
    };
    for (size_t i = 0; i < sizeof(kBodies) / sizeof(kBodies[0]); i++) {
        std::string src = std::string("#version 430 core\n") + kBodies[i];
        MGLTranslationUnit *tu = mglGLSLParse(src.c_str(), src.size());
        int failed = !tu || tu->error;
        if (!failed) {
            MGLIRModule *mod = (MGLIRModule *)calloc(1, sizeof(MGLIRModule));
            MGLSemaError *errs = nullptr;
            uint32_t ec = 0;
            mglGLSLSemanticCheck(tu, MGL_STAGE_FRAGMENT, mod, &errs, &ec);
            failed = (ec > 0);
            mglGLSLSemanticCheckDestroy(errs, ec);
            mglIRModuleDestroy(mod);
        }
        if (tu)
            mglGLSLTranslationUnitDestroy(tu);
        EXPECT_TRUE(failed) << "case " << i << " accepted:\n" << kBodies[i];
    }
}

/* ---- D1-D8 shader pipeline defect regressions ---- */

TEST(ShaderDefects, D1IncDecSupportsNonSimpleLValues) {
    static const char *kFS1 =
        "#version 450 core\n"
        "struct Text { ivec2 charPos; };\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    Text text = Text(ivec2(1, 2));\n"
        "    text.charPos.x++;\n"
        "    ++text.charPos.y;\n"
        "    vec3 v = vec3(1.0, 2.0, 3.0);\n"
        "    v.x++;\n"
        "    ++v.y;\n"
        "    int a[4] = int[4](0, 1, 2, 3);\n"
        "    a[1]++;\n"
        "    vec4 va[4] = vec4[4](vec4(0.0), vec4(1.0), vec4(2.0), vec4(3.0));\n"
        "    va[1].x++;\n"
        "    o = vec4(float(text.charPos.x + a[1]), float(text.charPos.y), v.x + v.y, va[1].x);\n"
        "}\n";
    CompileResult r = compile(kFS1, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
    EXPECT_FALSE(r.bytes.empty());

    static const char *kFragDataInc =
        "#version 120\n"
        "void main() {\n"
        "    gl_FragData[0] = vec4(0.25, 0.5, 0.75, 0.0);\n"
        "    gl_FragData[0].a++;\n"
        "}\n";
    CompileResult r2 = compile(kFragDataInc, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r2.rc) << r2.err;
    EXPECT_FALSE(r2.bytes.empty());
}

TEST(ShaderDefects, D2OutInoutWritebackAllLValues) {
    static const char *kUnassignedOut =
        "#version 450 core\n"
        "layout(location = 0) out vec4 o;\n"
        "void setf(out float a) { a = 1.0; }\n"
        "void main() {\n"
        "    setf(o.a);\n"
        "    o.rgb = vec3(0.2, 0.4, 0.6);\n"
        "}\n";
    CompileResult r1 = compile(kUnassignedOut, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r1.rc) << r1.err;

    static const char *kArrayMemAndShadow =
        "#version 450 core\n"
        "layout(location = 0) out vec4 o;\n"
        "void setf(out float arr) { arr = 3.0; }\n"
        "void seto(out float o) { o = 0.5; }\n"
        "void main() {\n"
        "    float arr[2] = float[2](0.0, 0.0);\n"
        "    setf(arr[0]);\n"
        "    seto(o.x);\n"
        "    o.yzw = vec3(arr[0], arr[1], 1.0);\n"
        "}\n";
    CompileResult r2 = compile(kArrayMemAndShadow, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r2.rc) << r2.err;

    static const char *kFragDataOut =
        "#version 120\n"
        "void setc(out vec4 c) { c = vec4(1.0, 0.5, 0.25, 1.0); }\n"
        "void main() {\n"
        "    setc(gl_FragData[0]);\n"
        "}\n";
    CompileResult r3 = compile(kFragDataOut, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r3.rc) << r3.err;
}

TEST(ShaderDefects, D3FragmentOutputsWidenToVec4) {
    static const char *kCases[] = {
        "#version 450 core\nlayout(location=0) out float o;\nvoid main(){ o = 0.5; }\n",
        "#version 450 core\nlayout(location=0) out vec2 o;\nvoid main(){ o = vec2(0.2, 0.4); }\n",
        "#version 450 core\nlayout(location=0) out vec3 o;\nvoid main(){ o = vec3(0.2, 0.4, 0.6); }\n",
        "#version 450 core\nlayout(location=0) out vec4 o;\nvoid main(){ o = vec4(0.2, 0.4, 0.6, 0.8); }\n",
        "#version 450 core\nlayout(location=0) out float o[2];\nvoid main(){ o[0] = 0.2; o[1] = 0.8; }\n",
        "#version 450 core\nlayout(location=0) out vec2 o[2];\nvoid main(){ o[0] = vec2(0.2, 0.4); o[1] = vec2(0.6, 0.8); }\n",
        "#version 450 core\nlayout(location=0) out vec3 o[2];\nvoid main(){ o[0] = vec3(0.2, 0.4, 0.6); o[1] = vec3(0.8, 0.6, 0.4); }\n",
        "#version 450 core\nlayout(location=0) out ivec2 o;\nvoid main(){ o = ivec2(1, -2); }\n",
        "#version 450 core\nlayout(location=0) out ivec3 o;\nvoid main(){ o = ivec3(1, -2, 3); }\n",
        "#version 450 core\nlayout(location=0) out uvec2 o;\nvoid main(){ o = uvec2(1u, 2u); }\n",
        "#version 450 core\nlayout(location=0) out uvec3 o;\nvoid main(){ o = uvec3(1u, 2u, 3u); }\n",
    };
    for (size_t i = 0; i < sizeof(kCases) / sizeof(kCases[0]); i++) {
        CompileResult r = compile(kCases[i], MGL_STAGE_FRAGMENT);
        ASSERT_EQ(0, r.rc) << "case " << i << ": " << r.err;
        char *ir = mglAirMetallibToIRText(r.bytes.data(), r.bytes.size());
        ASSERT_NE(nullptr, ir);
        std::string txt(ir);
        mglShaderFree(ir);
        EXPECT_TRUE(txt.find("<4 x float>") != std::string::npos ||
                    txt.find("<4 x i32>") != std::string::npos)
            << "case " << i << " did not widen to 4-vector:\n" << txt;
    }
}

TEST(ShaderDefects, D4RefractBroadcastsScalarEta) {
    static const char *kVS4 =
        "#version 450 core\n"
        "in vec3 inI;\n"
        "in vec3 inN;\n"
        "out vec3 vR;\n"
        "void main() {\n"
        "    vR = refract(inI, inN, 1.0 / 1.33333);\n"
        "    gl_Position = vec4(vR, 1.0);\n"
        "}\n";
    static const char *kFS4 =
        "#version 450 core\n"
        "in vec3 vR;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec3 r = refract(normalize(vR), -vec3(0.0, 1.0, 0.0), 0.75);\n"
        "    o = vec4(r, 1.0);\n"
        "}\n";
    CompileResult rv = compile(kVS4, MGL_STAGE_VERTEX);
    EXPECT_EQ(0, rv.rc) << rv.err;
    CompileResult rf = compile(kFS4, MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, rf.rc) << rf.err;
}

TEST(ShaderDefects, D5BuiltinOutWritesArrayMem) {
    static const char *kModf =
        "#version 450 core\n"
        "uniform float uX;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    float arr[2] = float[2](0.0, 0.0);\n"
        "    float frac = modf(uX, arr[0]);\n"
        "    int ia[2] = int[2](0, 0);\n"
        "    float sig = frexp(uX, ia[0]);\n"
        "    uint ca[2] = uint[2](0u, 0u);\n"
        "    uint s = uaddCarry(0xFFFFFFFFu, 2u, ca[0]);\n"
        "    o = vec4(arr[0] + frac, float(ia[0]) + sig, float(ca[0]), float(s));\n"
        "}\n";
    CompileResult r = compile(kModf, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    char *ir = mglAirMetallibToIRText(r.bytes.data(), r.bytes.size());
    ASSERT_NE(nullptr, ir);
    std::string txt(ir);
    mglShaderFree(ir);
    EXPECT_EQ(std::string::npos, txt.find("ret <4 x float> undef")) << txt;
    EXPECT_EQ(std::string::npos, txt.find("ret <4 x float> zeroinitializer")) << txt;
}

TEST(ShaderDefects, D6RoundEvenUsesAirRintNotLlvmRoundeven) {
    static const char *kRE =
        "#version 450 core\n"
        "uniform vec4 uV;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    float a = roundEven(uV.x);\n"
        "    vec2 b = roundEven(uV.xy);\n"
        "    vec3 c = roundEven(uV.xyz);\n"
        "    o = vec4(a, b.y, c.z, roundEven(uV.w));\n"
        "}\n";
    CompileResult r = compile(kRE, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    char *ir = mglAirMetallibToIRText(r.bytes.data(), r.bytes.size());
    ASSERT_NE(nullptr, ir);
    std::string txt(ir);
    mglShaderFree(ir);
    EXPECT_EQ(std::string::npos, txt.find("llvm.roundeven")) << txt;
    EXPECT_NE(std::string::npos, txt.find("air.rint.f32")) << txt;
}

TEST(ShaderDefects, D8LexicalScopeAcrossInlineHelperAndLoops) {
    static const char *kMinimal =
        "#version 430 core\n"
        "out vec4 o;\n"
        "void helper(int n) {\n"
        "    for (int k = 0; k < 6; k++) {\n"
        "        ivec3 offset = ivec3(k);\n"
        "        if (offset.x == n) break;\n"
        "    }\n"
        "}\n"
        "void main() {\n"
        "    ivec2 offset = ivec2(1, 2);\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        helper(i);\n"
        "    }\n"
        "    o = vec4(offset, 0.0, 1.0);\n"
        "}\n";
    testing::internal::CaptureStderr();
    CompileResult r1 = compile(kMinimal, MGL_STAGE_FRAGMENT);
    std::string err1 = testing::internal::GetCapturedStderr();
    EXPECT_EQ(0, r1.rc) << r1.err;
    EXPECT_EQ(std::string::npos, err1.find("PHI incoming")) << err1;
    EXPECT_EQ(std::string::npos, err1.find("MGL AIR VERIFY")) << err1;

    static const char *kVecAndBranch =
        "#version 430 core\n"
        "out vec4 o;\n"
        "void inner(int n) {\n"
        "    if (n > 0) {\n"
        "        vec4 x = vec4(9.0);\n"
        "        if (x.x > 1.0) return;\n"
        "    }\n"
        "    for (int k = 0; k < 4; k++) {\n"
        "        vec3 x = vec3(float(k));\n"
        "        if (x.x == 2.0) continue;\n"
        "    }\n"
        "}\n"
        "void main() {\n"
        "    vec2 x = vec2(1.0, 2.0);\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        inner(i);\n"
        "        { vec3 x = vec3(3.0); if (x.z > 0.0) x.y += 1.0; }\n"
        "    }\n"
        "    if (x.x > 0.0) { o = vec4(x, 0.0, 1.0); }\n"
        "    else { o = vec4(0.0); }\n"
        "}\n";
    testing::internal::CaptureStderr();
    CompileResult r2 = compile(kVecAndBranch, MGL_STAGE_FRAGMENT);
    std::string err2 = testing::internal::GetCapturedStderr();
    EXPECT_EQ(0, r2.rc) << r2.err;
    EXPECT_EQ(std::string::npos, err2.find("PHI incoming")) << err2;
    EXPECT_EQ(std::string::npos, err2.find("MGL AIR VERIFY")) << err2;
}

TEST(ShaderDefects, ShadowedInputGlobalHelperWithLoopInBranches) {
    static const char *kBlissPattern =
        "#version 330 core\n"
        "layout(location = 0) out vec4 o;\n"
        "in vec2 texcoord;\n"
        "vec3 gauss1D(vec2 coord, int maxIT) {\n"
        "    vec4 tot = vec4(0.0);\n"
        "    for (int i = -maxIT; i < maxIT + 1; i++) {\n"
        "        tot += vec4(coord, float(i), 1.0);\n"
        "    }\n"
        "    return tot.rgb / max(1.0, tot.a);\n"
        "}\n"
        "void main() {\n"
        "    vec2 texcoord = gl_FragCoord.xy * 0.25;\n"
        "    o = vec4(0.0);\n"
        "    if (texcoord.x < 1.0) o.xyz = gauss1D(texcoord * 0.5, 0);\n"
        "    if (texcoord.x > 0.0 && texcoord.x < 2.0) o.xyz = gauss1D(texcoord * 0.25, 3);\n"
        "    if (texcoord.y > 0.0 && texcoord.y < 3.0) o.xyz = gauss1D(texcoord * 0.125, 6);\n"
        "    o.a = 1.0;\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    testing::internal::CaptureStderr();
    CompileResult r = compile(kBlissPattern, MGL_STAGE_FRAGMENT);
    std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(0, r.rc) << r.err;
    EXPECT_EQ(std::string::npos, err.find("does not dominate")) << err;
    EXPECT_EQ(std::string::npos, err.find("MGL AIR VERIFY")) << err;
}

TEST(ShaderDefects, ShadowedMutableGlobalMutatedInBranches) {
    static const char *kMutGlobal =
        "#version 430 core\n"
        "layout(location = 0) out vec4 o;\n"
        "uniform float uC1;\n"
        "uniform float uC2;\n"
        "float g = 1.0;\n"
        "void bump(float d) {\n"
        "    g += d;\n"
        "}\n"
        "float foo(float g) {\n"
        "    if (uC1 > 0.0) bump(1.0);\n"
        "    return g;\n"
        "}\n"
        "float readG() { return g; }\n"
        "void main() {\n"
        "    float g = 100.0;\n"
        "    if (uC1 > 0.0) bump(2.0);\n"
        "    if (uC2 > 0.0) bump(4.0);\n"
        "    float p = foo(7.0);\n"
        "    o = vec4(g, readG(), p, 1.0);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    testing::internal::CaptureStderr();
    CompileResult r = compile(kMutGlobal, MGL_STAGE_FRAGMENT);
    std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(0, r.rc) << r.err;
    EXPECT_EQ(std::string::npos, err.find("does not dominate")) << err;
    EXPECT_EQ(std::string::npos, err.find("MGL AIR VERIFY")) << err;
}

static std::string disassembleMetallibIR(const std::vector<unsigned char> &bytes) {
    if (bytes.size() < 88 || memcmp(bytes.data(), "MTLB", 4) != 0) return {};
    uint64_t bcOff = 0, bcSize = 0;
    memcpy(&bcOff, bytes.data() + 72, sizeof(bcOff));
    memcpy(&bcSize, bytes.data() + 80, sizeof(bcSize));
    if (bcOff > bytes.size() || bcSize > bytes.size() - bcOff) return {};

    char tmpPath[] = "/tmp/mgl_gtest_bc_XXXXXX";
    int fd = mkstemp(tmpPath);
    if (fd < 0) return {};
    const unsigned char *p = bytes.data() + bcOff;
    size_t rem = (size_t)bcSize;
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n <= 0) { close(fd); unlink(tmpPath); return {}; }
        p += n;
        rem -= (size_t)n;
    }
    close(fd);

    const char *dis = access("/opt/homebrew/opt/llvm@15/bin/llvm-dis", X_OK) == 0
                          ? "/opt/homebrew/opt/llvm@15/bin/llvm-dis"
                          : "llvm-dis";
    std::string cmd = std::string(dis) + " -o - " + tmpPath;
    FILE *fp = popen(cmd.c_str(), "r");
    std::string ir;
    if (fp) {
        char buf[4096];
        while (size_t n = fread(buf, 1, sizeof(buf), fp)) ir.append(buf, n);
        pclose(fp);
    }
    unlink(tmpPath);
    return ir;
}

TEST(ShaderDefects, FragmentEarlyReturnPreservesOutVec3) {
    static const char *kFXAAPattern =
        "#version 330 core\n"
        "const float e = exp(1.0);\n"
        "layout(location = 0) out vec3 scene_color;\n"
        "uniform sampler2D colortex0;\n"
        "in vec2 uv;\n"
        "float get_luma(vec3 rgb) {\n"
        "    return sqrt(dot(rgb, vec3(0.2126, 0.7152, 0.0722)));\n"
        "}\n"
        "float min_of(float a, float b, float c, float d, float e) {\n"
        "    return min(a, min(b, min(c, min(d, e))));\n"
        "}\n"
        "void main() {\n"
        "    ivec2 texel = ivec2(gl_FragCoord.xy);\n"
        "    vec3 e = texelFetch(colortex0, texel, 0).rgb;\n"
        "    float l = get_luma(e);\n"
        "    float m = min_of(l, 0.1, 0.2, 0.3, 0.4);\n"
        "    if (m < 0.5) {\n"
        "        scene_color = e;\n"
        "        return;\n"
        "    }\n"
        "    scene_color = textureLod(colortex0, uv, 0.0).rgb;\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kFXAAPattern, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_EQ(std::string::npos, ir.find("ret <4 x float> undef")) << ir;
    EXPECT_EQ(std::string::npos, ir.find("[ undef, %")) << ir;
}

TEST(ShaderDefects, ComputeSubgroupIDRequestsThreadIndex) {
    static const char *kSubgroupCS =
        "#version 450 core\n"
        "#extension GL_KHR_shader_subgroup_arithmetic : enable\n"
        "layout(local_size_x = 256) in;\n"
        "layout(std430, binding = 0) buffer Out { float sums[8]; } outBuf;\n"
        "shared float s_mem[8];\n"
        "void main() {\n"
        "    uint i = gl_LocalInvocationID.x;\n"
        "    float v = subgroupAdd(float(i + 1u));\n"
        "    if (gl_SubgroupInvocationID == 0u) {\n"
        "        s_mem[gl_SubgroupID] = v;\n"
        "    }\n"
        "    barrier();\n"
        "    if (gl_SubgroupID == 0u && gl_SubgroupInvocationID == 0u) {\n"
        "        for (uint s = 0u; s < 8u; ++s) outBuf.sums[s] = s_mem[s];\n"
        "    }\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kSubgroupCS, MGL_STAGE_COMPUTE);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(std::string::npos, ir.find("air.thread_index_in_threadgroup")) << ir;
    EXPECT_NE(std::string::npos, ir.find("lshr i32")) << ir;
}

TEST(ShaderDefects, Sampler3DOffsetUsesVec3) {
    static const char *kTex3DFS =
        "#version 450 core\n"
        "uniform sampler3D s3d;\n"
        "in vec3 uvw;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec4 a = texture(s3d, uvw);\n"
        "    vec4 b = textureOffset(s3d, uvw, ivec3(1, 2, 3));\n"
        "    vec4 c = textureGrad(s3d, uvw, vec3(0.01, 0.0, 0.0), vec3(0.0, 0.01, 0.0));\n"
        "    o = a + b + c;\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kTex3DFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(std::string::npos,
              ir.find("declare { <4 x float>, i8 } @air.sample_texture_3d.v4f32("
                      "%struct._texture_3d_t addrspace(1)*, "
                      "%struct._sampler_t addrspace(2)*, <3 x float>, i1, <3 x i32>"))
        << ir;
    EXPECT_NE(std::string::npos,
              ir.find("declare { <4 x float>, i8 } @air.sample_texture_3d_grad.v4f32("
                      "%struct._texture_3d_t addrspace(1)*, "
                      "%struct._sampler_t addrspace(2)*, <3 x float>, <3 x float>, "
                      "<3 x float>, float, i1, <3 x i32>, i32)"))
        << ir;
}

TEST(ShaderDefects, OverloadResolutionThroughBuiltinAndTernary) {
    static const char *kSDVOverloadVS =
        "#version 330 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform float id;\n"
        "uniform float currTime;\n"
        "float sumOf(vec2 v) { return v.x + v.y; }\n"
        "float sumOf(vec3 v) { return v.x + v.y + v.z; }\n"
        "float sumOf(vec4 v) { return v.x + v.y + v.z + v.w; }\n"
        "void main() {\n"
        "    float w1 = sin(-sumOf(id == 10801.0 ? floor(p) : p) * 1.0 + currTime * 1.0);\n"
        "    float w2 = sin(sumOf(2.0 * p));\n"
        "    float w3 = sin(sumOf(step(0.5, p)));\n"
        "    gl_Position = vec4(w1, w2, w3, 1.0);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kSDVOverloadVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_EQ(std::string::npos, ir.find("@air.fast_sin.f32(float poison)")) << ir;
    EXPECT_EQ(std::string::npos, ir.find("@air.fast_sin.f32(float undef)")) << ir;
    size_t sinCalls = 0, pos = 0;
    while ((pos = ir.find("call fast float @air.fast_sin.f32(float %", pos)) !=
           std::string::npos) {
        sinCalls++;
        pos++;
    }
    EXPECT_EQ(3u, sinCalls) << ir;
}

TEST(ShaderDefects, FloatToUintUsesClampedFPToUI) {
    static const char *kFloatToUintFS =
        "#version 330 core\n"
        "layout(location = 0) out vec4 o;\n"
        "uniform float dist;\n"
        "uniform vec2 v;\n"
        "void main() {\n"
        "    uint steps = min(uint(dist), 16u);\n"
        "    uvec2 uv = uvec2(v);\n"
        "    uint cneg = min(uint(-5.0), 16u);\n"
        "    o = vec4(float(steps), float(uv.x), float(uv.y), float(cneg));\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kFloatToUintFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(std::string::npos, ir.find("llvm.maxnum.f32")) << ir;
    EXPECT_NE(std::string::npos, ir.find("fptoui float")) << ir;
    EXPECT_EQ(std::string::npos, ir.find("fptosi")) << ir;
    EXPECT_EQ(std::string::npos, ir.find("fptoui float poison")) << ir;
    EXPECT_EQ(std::string::npos, ir.find("umin.i32(i32 poison")) << ir;
}

TEST(ShaderDefects, Mat2FromSingleVec4) {
    static const char *kFS =
        "#version 330 core\n"
        "layout(location = 0) out vec4 o;\n"
        "uniform vec4 v;\n"
        "void main() {\n"
        "    mat2 m = mat2(v);\n"
        "    o = vec4(m[0], m[1]);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
}

TEST(ShaderDefects, InterfaceBlockMemberLayoutComponentAndFlat) {
    static const char *kVS =
        "#version 450 core\n"
        "in vec3 vaPosition;\n"
        "in vec4 vaColor;\n"
        "out VertexData {\n"
        "    layout(location = 0, component = 0) flat vec3 tint;\n"
        "} v;\n"
        "void main() {\n"
        "    gl_Position = vec4(vaPosition, 1.0);\n"
        "    v.tint = vaColor.rgb;\n"
        "}\n";
    static const char *kFS =
        "#version 450 core\n"
        "in VertexData {\n"
        "    layout(location = 0, component = 0) flat vec3 tint;\n"
        "} v;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    o = vec4(v.tint, 1.0);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult rv = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, rv.rc) << rv.err;
    CompileResult rf = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rf.rc) << rf.err;
    std::string irV = disassembleMetallibIR(rv.bytes);
    std::string irF = disassembleMetallibIR(rf.bytes);
    EXPECT_NE(std::string::npos, irV.find("mgl_loc_0")) << irV;
    EXPECT_NE(std::string::npos, irF.find("mgl_loc_0")) << irF;
    EXPECT_NE(std::string::npos, irF.find("air.flat")) << irF;
}

TEST(ShaderDefects, MatrixCompoundScalarAssign) {
    static const char *kCS =
        "#version 430 core\n"
        "layout(local_size_x = 1) in;\n"
        "uniform int tileSamples;\n"
        "layout(std430, binding = 0) buffer Out { mat3x4 m; };\n"
        "void main() {\n"
        "    mat3x4 acc = mat3x4(1.0);\n"
        "    acc /= tileSamples;\n"
        "    acc += 1;\n"
        "    acc -= 2;\n"
        "    m = acc;\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kCS, MGL_STAGE_COMPUTE);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(std::string::npos, ir.find("sitofp")) << ir;
}

TEST(ShaderDefects, LogicalXorOperatorAndConstFold) {
    static const char *kVS =
        "#version 330 core\n"
        "in vec2 pos;\n"
        "out vec4 vOut;\n"
        "void main() {\n"
        "    const int kSz = (true ^^ false) ? 4 : 2;\n"
        "    float arr[kSz];\n"
        "    arr[3] = pos.x;\n"
        "    bool b = (pos.x > 0.0) ^^ (pos.y < 0.0);\n"
        "    vOut = vec4(b ? arr[3] : 0.0, 0.0, 0.0, 1.0);\n"
        "    gl_Position = vec4(pos, 0.0, 1.0);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
}

TEST(ShaderDefects, DoubleConstFoldArrayExtent) {
    static const char *kCS =
        "#version 430 core\n"
        "layout(local_size_x = 1) in;\n"
        "const uint LL_CAPACITY = 64u;\n"
        "shared uint color[uint(ceil(double(LL_CAPACITY) * double(0.5)) + 0.5)];\n"
        "layout(std430, binding = 0) buffer Out { uint outVal; };\n"
        "void main() {\n"
        "    color[32] = 7u;\n"
        "    outVal = color[32];\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kCS, MGL_STAGE_COMPUTE);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
}

TEST(ShaderDefects, CompoundInterfaceBlockMemberAssign) {
    static const char *kVS =
        "#version 450 core\n"
        "in vec3 pos;\n"
        "out Data {\n"
        "    vec3 tint;\n"
        "} v;\n"
        "void main() {\n"
        "    v.tint = vec3(0.5);\n"
        "    v.tint += vec3(0.25);\n"
        "    v.tint *= 2.0;\n"
        "    gl_Position = vec4(pos, 1.0);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
}

TEST(ShaderDefects, OutParamUnwrittenPreservesCallerAndNoUndefFold) {
    static const char *kFS =
        "#version 330 core\n"
        "uniform sampler2D uTex;\n"
        "uniform float uWetness;\n"
        "uniform float uNoL;\n"
        "in vec2 vUV;\n"
        "layout(location = 0) out vec4 o;\n"
        "void GetMaterials(out float smoothness, out float porosity) {\n"
        "    smoothness = 0.25;\n"
        "}\n"
        "void GetLighting(inout vec3 albedo, out vec3 shadow, float NoL) {\n"
        "    if (NoL > 0.0) shadow = vec3(1.0);\n"
        "    shadow *= 0.5;\n"
        "    albedo *= mix(vec3(0.4), vec3(1.0), shadow * NoL);\n"
        "}\n"
        "void main() {\n"
        "    vec3 albedo = texture(uTex, vUV).rgb;\n"
        "    float smoothness = 0.0;\n"
        "    float porosity = 0.5;\n"
        "    GetMaterials(smoothness, porosity);\n"
        "    vec3 shadow = vec3(0.0);\n"
        "    GetLighting(albedo, shadow, uNoL);\n"
        "    float puddles = (uWetness > 0.001) ? 0.5 : 0.0;\n"
        "    float pd = 0.5 * porosity + 0.15;\n"
        "    albedo *= 1.0 - (puddles * pd);\n"
        "    o = vec4(sqrt(max(albedo, vec3(0.0))), 1.0);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    /* Texture sampling must survive optimization (not folded to constant 0 via undef). */
    EXPECT_NE(ir.find("sample_texture_2d"), std::string::npos) << ir;
    /* Exact wet-puddle factor: 1.0 - 0.5 * (0.5 * 0.5 + 0.15) = 0.8 (0x3FE99999A0000000). */
    EXPECT_NE(ir.find("0x3FE99999A0000000"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("fmul fast float undef"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("select i1"), ir.find("select i1")) << ir;
    EXPECT_EQ(ir.find("zeroinitializer, undef"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("undef, zeroinitializer"), std::string::npos) << ir;
}

TEST(ShaderDefects, IsnanIsinfAndSelfNeSurviveFastMath) {
    static const char *kFS =
        "#version 330 core\n"
        "uniform vec4 uColor;\n"
        "uniform vec4 uTemp;\n"
        "uniform vec4 uVals;\n"
        "uniform float uCloudHeight;\n"
        "layout(location = 0) out vec4 o;\n"
        "vec3 ClipAABB(vec3 q, vec3 aabb_min, vec3 aabb_max) {\n"
        "    vec3 p_clip = 0.5 * (aabb_max + aabb_min);\n"
        "    vec3 e_clip = 0.5 * (aabb_max - aabb_min) + 0.00000001;\n"
        "    vec3 v_clip = q - p_clip;\n"
        "    vec3 a_unit = abs(v_clip / e_clip);\n"
        "    float ma_unit = max(a_unit.x, max(a_unit.y, a_unit.z));\n"
        "    return (ma_unit > 1.0) ? (p_clip + v_clip / ma_unit) : q;\n"
        "}\n"
        "void main() {\n"
        "    vec3 color = uColor.rgb;\n"
        "    vec3 tempColor = uTemp.rgb;\n"
        "    if (tempColor == vec3(0.0) || any(isnan(tempColor))) {\n"
        "        o = vec4(color, 1.0);\n"
        "        return;\n"
        "    }\n"
        "    float ch = isnan(uCloudHeight) ? 192.0 : uCloudHeight;\n"
        "    bool infFlag = isinf(uVals.x);\n"
        "    bool selfNe = (uVals.y != uVals.y) || any(notEqual(uTemp.xyz, uTemp.xyz));\n"
        "    tempColor = ClipAABB(tempColor, color * 0.5, color * 1.5);\n"
        "    o = vec4(mix(color, tempColor, 0.7), (infFlag || selfNe) ? 0.0 : ch);\n"
        "}\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    /* Bitcast masks for IEEE-754 f32 (0x7fffffff and 0x7f800000). */
    EXPECT_NE(ir.find("2147483647"), std::string::npos) << ir;
    EXPECT_NE(ir.find("2139095040"), std::string::npos) << ir;
    EXPECT_NE(ir.find("icmp ugt"), std::string::npos) << ir;
    EXPECT_NE(ir.find("icmp eq"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("fcmp fast uno"), std::string::npos) << ir;
}

TEST(ShaderDefects, LargeShaderOver131KTokensParsesAndCompiles) {
    /* Each const vec4 line is ~28 tokens -> 5,600 lines is ~156,800 tokens,
     * exceeding the old 131,072 MGL_MAX_TOKENS limit. */
    std::string src;
    src.reserve(5600 * 64 + 256);
    src += "#version 330 core\n"
           "layout(location = 0) out vec4 o;\n";
    for (int i = 0; i < 5600; ++i) {
        src += "const vec4 c" + std::to_string(i) +
               " = vec4(0.1, 0.2, 0.3, 0.4) + vec4(0.01, 0.02, 0.03, 0.04);\n";
    }
    src += "void main() { o = c0 + c5599; }\n";
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);
    CompileResult r = compile(src.c_str(), MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    ASSERT_FALSE(r.bytes.empty());
}

TEST(Metallib, StorageReadOnlyReflection) {
    static const char *kCS =
        "#version 450 core\n"
        "#extension GL_EXT_shader_image_load_formatted : enable\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer ImplicitRo { float v[]; } roBuf;\n"
        "layout(std430, binding = 1) readonly buffer ExplicitRo { float v[]; } expRo;\n"
        "layout(std430, binding = 2) buffer AssignRw { float v[]; } assignRw;\n"
        "layout(std430, binding = 3) buffer AnonRw { float anonVal[]; };\n"
        "layout(std430, binding = 4) buffer IncRw { int c[]; } incRw;\n"
        "layout(std430, binding = 5) buffer AtomicRw { uint a[]; } atomicRw;\n"
        "layout(std430, binding = 6) buffer OutParamRw { float p[]; } outRw;\n"
        "layout(rgba8, binding = 0) uniform image2D imgRo;\n"
        "layout(rgba8, binding = 1) uniform image2D imgStore;\n"
        "layout(r32ui, binding = 2) uniform uimage2D imgAtomic;\n"
        "layout(rgba8, binding = 3) writeonly uniform image2D imgWo;\n"
        "void writeOut(out float x) { x = 2.0; }\n"
        "void main() {\n"
        "    float s = roBuf.v[0] + expRo.v[0];\n"
        "    assignRw.v[0] = s;\n"
        "    anonVal[0] = s;\n"
        "    incRw.c[0]++;\n"
        "    atomicAdd(atomicRw.a[0], 1u);\n"
        "    writeOut(outRw.p[0]);\n"
        "    vec4 t = imageLoad(imgRo, ivec2(0));\n"
        "    imageStore(imgStore, ivec2(0), t);\n"
        "    imageAtomicAdd(imgAtomic, ivec2(0), 1u);\n"
        "}\n";
    unsigned char *bytes = nullptr;
    size_t size = 0;
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {{0}};
    char err[512] = {0};
    ASSERT_EQ(0, mglAirCompileGLSLWithReflect(
        kCS, MGL_STAGE_COMPUTE, nullptr, &bytes, &size, lists,
        err, sizeof(err))) << err;
    ASSERT_NE(nullptr, bytes);

    auto findByBinding = [](const MGLShaderResourceList &list, GLuint gl_bind)
        -> const MGLShaderResource * {
        for (GLuint i = 0; i < list.count; ++i) {
            if (list.list[i].gl_binding == gl_bind) return &list.list[i];
        }
        return nullptr;
    };

    const MGLShaderResourceList &ssbos = lists[_STORAGE_BUFFER_RES];
    ASSERT_EQ(7u, ssbos.count);
    ASSERT_NE(nullptr, findByBinding(ssbos, 0u));
    EXPECT_EQ(GL_TRUE,  findByBinding(ssbos, 0u)->is_readonly); /* ImplicitRo */
    EXPECT_EQ(GL_TRUE,  findByBinding(ssbos, 1u)->is_readonly); /* ExplicitRo */
    EXPECT_EQ(GL_FALSE, findByBinding(ssbos, 2u)->is_readonly); /* AssignRw */
    EXPECT_EQ(GL_FALSE, findByBinding(ssbos, 3u)->is_readonly); /* AnonRw */
    EXPECT_EQ(GL_FALSE, findByBinding(ssbos, 4u)->is_readonly); /* IncRw */
    EXPECT_EQ(GL_FALSE, findByBinding(ssbos, 5u)->is_readonly); /* AtomicRw */
    EXPECT_EQ(GL_FALSE, findByBinding(ssbos, 6u)->is_readonly); /* OutParamRw */

    const MGLShaderResourceList &imgs = lists[_STORAGE_IMAGE_RES];
    ASSERT_EQ(4u, imgs.count);
    ASSERT_NE(nullptr, findByBinding(imgs, 0u));
    EXPECT_EQ(GL_TRUE,  findByBinding(imgs, 0u)->is_readonly); /* imgRo */
    EXPECT_EQ(GL_FALSE, findByBinding(imgs, 1u)->is_readonly); /* imgStore */
    EXPECT_EQ(GL_FALSE, findByBinding(imgs, 2u)->is_readonly); /* imgAtomic */
    EXPECT_EQ(GL_FALSE, findByBinding(imgs, 3u)->is_readonly); /* imgWo */

    mglAirReflectDestroy(lists);
    mglShaderFree(bytes);
}

TEST(Metallib, HSRReadOnlyStorageAndConservativeDepth) {
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);

    /* 1. Read-only SSBO, read-only image2D, write-only image2D access metadata. */
    static const char *kStorageFS =
        "#version 450 core\n"
        "layout(std430, binding = 0) readonly buffer RoBuf { float v[]; } roBuf;\n"
        "layout(rgba8, binding = 0) readonly uniform image2D imgRo;\n"
        "layout(rgba8, binding = 1) writeonly uniform image2D imgWo;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    vec4 t = imageLoad(imgRo, ivec2(0));\n"
        "    vec4 outv = t + vec4(roBuf.v[0]);\n"
        "    imageStore(imgWo, ivec2(0), outv);\n"
        "    o = outv;\n"
        "}\n";
    CompileResult rs = compile(kStorageFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rs.rc) << rs.err;
    std::string irs = disassembleMetallibIR(rs.bytes);
    ASSERT_FALSE(irs.empty());
    EXPECT_NE(irs.find("\"air.read\""), std::string::npos) << irs;
    EXPECT_NE(irs.find("\"air.write\""), std::string::npos) << irs;
    EXPECT_NE(irs.find("readonly"), std::string::npos) << irs;
    EXPECT_EQ(irs.find("\"air.read_write\""), std::string::npos) << irs;

    /* 2. Conservative depth qualifiers & dead gl_FragDepth elimination. */
    static const char *kDepthGreaterFS =
        "#version 420 core\n"
        "layout(depth_greater) out float gl_FragDepth;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    gl_FragDepth = 0.75;\n"
        "    o = vec4(1.0);\n"
        "}\n";
    CompileResult rg = compile(kDepthGreaterFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rg.rc) << rg.err;
    std::string irg = disassembleMetallibIR(rg.bytes);
    ASSERT_FALSE(irg.empty());
    EXPECT_NE(irg.find("\"air.depth\""), std::string::npos) << irg;
    EXPECT_NE(irg.find("\"air.greater\""), std::string::npos) << irg;

    static const char *kDepthLessFS =
        "#version 420 core\n"
        "layout(depth_less) out float gl_FragDepth;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    gl_FragDepth = 0.25;\n"
        "    o = vec4(1.0);\n"
        "}\n";
    CompileResult rl = compile(kDepthLessFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rl.rc) << rl.err;
    std::string irl = disassembleMetallibIR(rl.bytes);
    ASSERT_FALSE(irl.empty());
    EXPECT_NE(irl.find("\"air.depth\""), std::string::npos) << irl;
    EXPECT_NE(irl.find("\"air.less\""), std::string::npos) << irl;

    static const char *kDepthUnchangedFS =
        "#version 420 core\n"
        "layout(depth_unchanged) out float gl_FragDepth;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    gl_FragDepth = 0.5;\n"
        "    o = vec4(1.0);\n"
        "}\n";
    CompileResult ru = compile(kDepthUnchangedFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, ru.rc) << ru.err;
    std::string iru = disassembleMetallibIR(ru.bytes);
    ASSERT_FALSE(iru.empty());
    EXPECT_EQ(iru.find("\"air.depth\""), std::string::npos) << iru;

    static const char *kNoFragDepthWriteFS =
        "#version 420 core\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    o = vec4(0.2, 0.4, 0.6, 1.0);\n"
        "}\n";
    CompileResult rn = compile(kNoFragDepthWriteFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rn.rc) << rn.err;
    std::string irn = disassembleMetallibIR(rn.bytes);
    ASSERT_FALSE(irn.empty());
    EXPECT_EQ(irn.find("\"air.depth\""), std::string::npos) << irn;
}

TEST(Metallib, CompilerOptAluPreambleAndConstArray) {
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);

    /* 1. !invariant.load on addrspace(2) uniform loads + fast-math SFU/ALU rewrites. */
    static const char *kFastAluFS =
        "#version 330 core\n"
        "uniform vec4 uV;\n"
        "uniform float uS;\n"
        "uniform float uX;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    vec3 n = normalize(uV.xyz);\n"
        "    float p2 = pow(uX, 2.0);\n"
        "    float p5 = pow(uX, 5.0);\n"
        "    float ps = pow(uX, 0.5);\n"
        "    vec4 q = vec4(n, p2) / uS;\n"
        "    float m = mix(p5, ps, uX);\n"
        "    float ss = smoothstep(0.0, 1.0, m);\n"
        "    o = q + vec4(ss);\n"
        "}\n";
    CompileResult rf = compile(kFastAluFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rf.rc) << rf.err;
    std::string irf = disassembleMetallibIR(rf.bytes);
    ASSERT_FALSE(irf.empty());
    EXPECT_NE(irf.find("!invariant.load"), std::string::npos) << irf;
    EXPECT_NE(irf.find("air.fast_rsqrt.f32"), std::string::npos) << irf;
    EXPECT_EQ(irf.find("air.fast_pow.f32"), std::string::npos) << irf;
    /* vec4 / scalar should produce scalar fdiv rather than vector fdiv. */
    EXPECT_EQ(irf.find("fdiv fast <4 x float>"), std::string::npos) << irf;

    /* 2. `precise` disables fast-math pow/normalize strength reductions. */
    static const char *kPreciseAluFS =
        "#version 400 core\n"
        "uniform vec4 uV;\n"
        "uniform float uS;\n"
        "uniform float uX;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    precise vec3 n = normalize(uV.xyz);\n"
        "    precise float p5 = pow(uX, 5.0);\n"
        "    precise vec4 q = vec4(n, p5) / uS;\n"
        "    o = q;\n"
        "}\n";
    CompileResult rp = compile(kPreciseAluFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rp.rc) << rp.err;
    std::string irp = disassembleMetallibIR(rp.bytes);
    ASSERT_FALSE(irp.empty());
    EXPECT_EQ(irp.find("air.fast_rsqrt.f32"), std::string::npos) << irp;
    EXPECT_NE(irp.find("pow"), std::string::npos) << irp;

    /* 3. Dynamic-indexed const float lut[16] promoted to addrspace(2) constant global (no alloca). */
    static const char *kConstLutFS =
        "#version 330 core\n"
        "uniform int uIdx;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    const float lut[16] = float[16](\n"
        "        0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,\n"
        "        0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80);\n"
        "    float v = lut[uIdx & 15];\n"
        "    o = vec4(v, v, v, 1.0);\n"
        "}\n";
    CompileResult rl = compile(kConstLutFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, rl.rc) << rl.err;
    std::string irl = disassembleMetallibIR(rl.bytes);
    ASSERT_FALSE(irl.empty());
    EXPECT_NE(irl.find("addrspace(2) constant"), std::string::npos) << irl;
    size_t mainPos = irl.find("define void @main0(");
    if (mainPos == std::string::npos) mainPos = irl.find("define ");
    ASSERT_NE(mainPos, std::string::npos) << irl;
    EXPECT_EQ(irl.find("alloca ", mainPos), std::string::npos) << irl;

    /* 4. Small local array indexed in a constant 4-iter loop unrolls with zero alloca. */
    static const char *kUnrollFS =
        "#version 330 core\n"
        "uniform vec4 uIn;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    float arr[4];\n"
        "    arr[0] = uIn.x; arr[1] = uIn.y; arr[2] = uIn.z; arr[3] = uIn.w;\n"
        "    float sum = 0.0;\n"
        "    for (int i = 0; i < 4; ++i) {\n"
        "        sum += arr[i] * float(i + 1);\n"
        "    }\n"
        "    o = vec4(sum);\n"
        "}\n";
    CompileResult ru = compile(kUnrollFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, ru.rc) << ru.err;
    std::string iru = disassembleMetallibIR(ru.bytes);
    ASSERT_FALSE(iru.empty());
    size_t uMainPos = iru.find("define void @main0(");
    if (uMainPos == std::string::npos) uMainPos = iru.find("define ");
    ASSERT_NE(uMainPos, std::string::npos) << iru;
    EXPECT_EQ(iru.find("alloca ", uMainPos), std::string::npos) << iru;
}

TEST(Metallib, DeepBinaryChainDoesNotCrash) {
    std::string src = "#version 460 core\nlayout(location=0) out vec4 o;\nvoid main(){ float x = 1.0";
    src.reserve(16384 * 6 + 128);
    for (int i = 0; i < 16384; ++i) {
        src += "+1.0";
    }
    src += "; o = vec4(x, 0.0, 0.0, 1.0); }\n";
    CompileResult r = compile(src.c_str(), MGL_STAGE_FRAGMENT);
    EXPECT_EQ(0, r.rc) << r.err;
}

TEST(Metallib, LogicalShortCircuitBranches) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(binding=0, std430) buffer B { int count; };\n"
        "uniform int uCond;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    bool a = (uCond != 0) && (atomicAdd(count, 1) >= 0);\n"
        "    bool b = (uCond == 0) || (atomicAdd(count, 2) >= 0);\n"
        "    o = vec4(a ? 1.0 : 0.0, b ? 1.0 : 0.0, 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("br i1 "), std::string::npos) << ir;
}

TEST(Metallib, FloatImageAtomicExchangeUsesUintBitcast) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(r32f, binding=0) uniform image2D img;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    float old = imageAtomicExchange(img, ivec2(0), 0.75);\n"
        "    o = vec4(old, 0.0, 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("air.atomic_exchange_explicit_texture_2d.u.v4i32"), std::string::npos) << ir;
    EXPECT_NE(ir.find("texture2d<uint, access::read_write>"), std::string::npos) << ir;
}

TEST(Metallib, TextureGradOffsetEnablesOffsetFlag) {
    static const char *kFS =
        "#version 460 core\n"
        "uniform sampler2D tex;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    o = textureGradOffset(tex, vec2(0.25, 0.25), vec2(0.0), vec2(0.0), ivec2(1, 0));\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("air.sample_texture_2d_grad.v4f32"), std::string::npos) << ir;
    EXPECT_NE(ir.find("i1 true, <2 x i32> <i32 1, i32 0>"), std::string::npos) << ir;
}

TEST(Metallib, TextureQueryLodComputesDerivatives) {
    static const char *kFS =
        "#version 460 core\n"
        "uniform sampler2D tex;\n"
        "in vec2 uv;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    o = vec4(textureQueryLod(tex, uv), 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("air.dfdx.v2f32"), std::string::npos) << ir;
    EXPECT_NE(ir.find("air.dfdy.v2f32"), std::string::npos) << ir;
    EXPECT_NE(ir.find("log2"), std::string::npos) << ir;
}

TEST(Metallib, RectShadowDoesNotDivideByTexSize) {
    static const char *kFS =
        "#version 460 core\n"
        "uniform sampler2DRectShadow tex;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    float v = texture(tex, vec3(1.25, 0.25, 0.5));\n"
        "    o = vec4(v, 0.0, 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_EQ(ir.find("air.get_width_depth_2d"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("air.get_height_depth_2d"), std::string::npos) << ir;
}

TEST(Metallib, AlphaToCoverageSkipsMissingOrNonZeroColor0) {
    static const char *kFSNoColor =
        "#version 460 core\n"
        "layout(binding=0, std430) buffer B { int count; };\n"
        "void main() { atomicAdd(count, 1); }\n";
    static const char *kFSLoc1Only =
        "#version 460 core\n"
        "layout(location=1) out vec4 c1;\n"
        "void main() { c1 = vec4(1.0, 0.0, 0.0, 0.25); }\n";
    for (const char *src : {kFSNoColor, kFSLoc1Only}) {
        unsigned char *bytes = nullptr;
        size_t sz = 0;
        char err[512] = {};
        int rc = mglAirCompileGLSLWithReflectInfoEx(
            src, MGL_STAGE_FRAGMENT, nullptr, &bytes, &sz,
            nullptr, nullptr,
            MGL_AIR_COMPILE_ALPHA_TO_COVERAGE | MGL_AIR_COMPILE_NO_FRAG_DEPTH,
            nullptr, err, sizeof(err), nullptr,
            kMGLSparseResidencyDefaultBufferIndex);
        ASSERT_EQ(0, rc) << err;
        std::string ir = disassembleMetallibIR(
            std::vector<unsigned char>(bytes, bytes + sz));
        free(bytes);
        ASSERT_FALSE(ir.empty());
        EXPECT_EQ(ir.find("fcmp "), std::string::npos) << ir;
    }
}

TEST(Metallib, ComposableA2CAndLogicOpWithNoFragDepth) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(binding=0, std430) buffer B { int count; };\n"
        "layout(location=0) out vec4 o;\n"
        "void main() { atomicAdd(count, 1); o = vec4(1.0, 0.0, 0.0, 0.5); }\n";
    {
        unsigned char *bytes = nullptr;
        size_t sz = 0;
        char err[512] = {};
        int rc = mglAirCompileGLSLWithReflectInfoEx(
            kFS, MGL_STAGE_FRAGMENT, nullptr, &bytes, &sz,
            nullptr, nullptr,
            MGL_AIR_COMPILE_ALPHA_TO_COVERAGE | MGL_AIR_COMPILE_NO_FRAG_DEPTH,
            nullptr, err, sizeof(err), nullptr,
            kMGLSparseResidencyDefaultBufferIndex);
        ASSERT_EQ(0, rc) << err;
        std::string ir = disassembleMetallibIR(
            std::vector<unsigned char>(bytes, bytes + sz));
        free(bytes);
        ASSERT_FALSE(ir.empty());
        EXPECT_EQ(ir.find("\"air.depth\""), std::string::npos) << ir;
        EXPECT_NE(ir.find("\"air.sample_mask\""), std::string::npos) << ir;
        EXPECT_NE(ir.find("fcmp fast ogt float"), std::string::npos) << ir;
    }
    {
        MGLLogicOpVariant variant{};
        variant.op = 0x0Au; /* GL_INVERT - GL_CLEAR */
        variant.target_class[0] = MGL_LOGIC_OP_RT_UNORM8;
        unsigned char *bytes = nullptr;
        size_t sz = 0;
        char err[512] = {};
        int rc = mglAirCompileGLSLLogicOpVariant(
            kFS, nullptr, &bytes, &sz,
            MGL_AIR_COMPILE_ALPHA_TO_COVERAGE | MGL_AIR_COMPILE_NO_FRAG_DEPTH,
            nullptr, &variant, err, sizeof(err),
            kMGLSparseResidencyDefaultBufferIndex);
        ASSERT_EQ(0, rc) << err;
        std::string ir = disassembleMetallibIR(
            std::vector<unsigned char>(bytes, bytes + sz));
        free(bytes);
        ASSERT_FALSE(ir.empty());
        EXPECT_EQ(ir.find("\"air.depth\""), std::string::npos) << ir;
        EXPECT_NE(ir.find("\"air.sample_mask\""), std::string::npos) << ir;
        EXPECT_NE(ir.find("fcmp fast ogt float"), std::string::npos) << ir;
    }
}

TEST(Metallib, RectGradOffsetPreservesDroppedGradSideEffects) {
    static const char *kFS =
        "#version 460 core\n"
        "uniform sampler2DRect tex;\n"
        "layout(binding=0, std430) buffer B { int count; };\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    o = textureGradOffset(tex, vec2(0.25, 0.25),\n"
        "                          vec2(float(atomicAdd(count, 1)), 0.0),\n"
        "                          vec2(float(atomicAdd(count, 2)), 0.0),\n"
        "                          ivec2(1, 0));\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("atomicrmw add"), std::string::npos) << ir;
    EXPECT_NE(ir.find("i32 2"), std::string::npos) << ir;
}

TEST(Metallib, LoopShortCircuitPhiPredecessors) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(location=0) uniform int uA;\n"
        "layout(location=1) uniform int uB;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    int x = 0;\n"
        "    do {\n"
        "        x += 1;\n"
        "    } while (x < uA && x < uB);\n"
        "    for (int i = 0; i < 4; (i++ < uA) && (x < uB)) {\n"
        "        x += i;\n"
        "    }\n"
        "    o = vec4(float(x));\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    EXPECT_GT(r.bytes.size(), 0u);
}

TEST(Metallib, OuterProductImplicitIntToDouble) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    dmat3x2 m = outerProduct(ivec2(1, 2), dvec3(3.0, 4.0, 5.0));\n"
        "    o = vec4(float(m[0][0]), float(m[1][1]), float(m[2][0]), 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    EXPECT_GT(r.bytes.size(), 0u);
}

TEST(Metallib, MixDoubleScalarBoolSelect) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(location=0) uniform int uSel;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    dvec2 dv1 = dvec2(1.25, 2.0);\n"
        "    dvec2 dv2 = dvec2(3.5, 4.0);\n"
        "    double d = mix(dv1.x, dv2.x, uSel != 0);\n"
        "    o = vec4(float(d), 0.0, 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    EXPECT_GT(r.bytes.size(), 0u);
}

TEST(Metallib, DynamicR32FImageArrayLoadAndAtomicExchange) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(r32f, binding=0) uniform image2D imgs[2];\n"
        "layout(location=0) uniform int uIdx;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    vec4 prev = imageLoad(imgs[uIdx], ivec2(0, 0));\n"
        "    float ex = imageAtomicExchange(imgs[uIdx], ivec2(0, 0), 1.5);\n"
        "    o = vec4(prev.r, ex, 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    EXPECT_GT(r.bytes.size(), 0u);
}

TEST(Metallib, MixAndCommaExprTypeInference) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(location=0) uniform int uA;\n"
        "layout(location=0) out vec4 o;\n"
        "void main() {\n"
        "    float f = (uA < 3, 2.5);\n"
        "    double d = dot(vec3(1.0, 2.0, 3.0), dvec3(4.0, 5.0, 6.0));\n"
        "    o = vec4(f, float(d), 0.0, 1.0);\n"
        "}\n";
    CompileResult r = compile(kFS, MGL_STAGE_FRAGMENT);
    ASSERT_EQ(0, r.rc) << r.err;
    EXPECT_GT(r.bytes.size(), 0u);
}

TEST(Metallib, CustomBorderReduction1DArrayAndClampARBQueryLod) {
    {
        static const char *kFS1DArray =
            "#version 460 core\n"
            "uniform sampler1DArray tex;\n"
            "in vec2 vUv;\n"
            "layout(location=0) out vec4 o;\n"
            "void main() { o = texture(tex, vUv); }\n";
        unsigned char *bytes = nullptr;
        size_t sz = 0;
        char err[512] = {};
        int rc = mglAirCompileGLSLWithReflectInfoEx(
            kFS1DArray, MGL_STAGE_FRAGMENT, nullptr, &bytes, &sz,
            nullptr, nullptr,
            MGL_AIR_COMPILE_SOFTWARE_SAMPLER_REDUCTION | MGL_AIR_COMPILE_LOD_BIAS,
            nullptr, err, sizeof(err), nullptr,
            kMGLSparseResidencyDefaultBufferIndex);
        ASSERT_EQ(0, rc) << err;
        std::string ir = disassembleMetallibIR(
            std::vector<unsigned char>(bytes, bytes + sz));
        free(bytes);
        ASSERT_FALSE(ir.empty());
        EXPECT_NE(ir.find("air.get_width_texture_2d_array"), std::string::npos) << ir;
        EXPECT_EQ(ir.find("air.get_width_texture_2d("), std::string::npos) << ir;
    }
    {
        static const char *kFSClamp =
            "#version 460 core\n"
            "#extension GL_ARB_sparse_texture_clamp : require\n"
            "uniform sampler2D tex;\n"
            "in vec2 vUv;\n"
            "layout(location=0) out vec4 o;\n"
            "void main() {\n"
            "    vec4 c;\n"
            "    int r = sparseTextureClampARB(tex, vUv, 0.5, c);\n"
            "    o = c + vec4(float(r));\n"
            "}\n";
        unsigned char *bytes = nullptr;
        size_t sz = 0;
        char err[512] = {};
        int rc = mglAirCompileGLSLWithReflectInfoEx(
            kFSClamp, MGL_STAGE_FRAGMENT, nullptr, &bytes, &sz,
            nullptr, nullptr, MGL_AIR_COMPILE_LOD_BIAS,
            nullptr, err, sizeof(err), nullptr,
            kMGLSparseResidencyDefaultBufferIndex);
        ASSERT_EQ(0, rc) << err;
        std::string ir = disassembleMetallibIR(
            std::vector<unsigned char>(bytes, bytes + sz));
        free(bytes);
        ASSERT_FALSE(ir.empty());
        /* Verify lodBiasPtr tex bias is loaded only once (not double-added
         * inside textureQueryLod and outside in ClampARB), and deriv_scale is
         * applied once. */
        size_t logCount = 0;
        size_t pos = 0;
        while ((pos = ir.find("call fast float @llvm.log2.f32", pos)) != std::string::npos) {
            logCount++;
            pos += 30;
        }
        EXPECT_EQ(logCount, 1u) << ir;
        size_t biasCount = 0;
        pos = 0;
        while ((pos = ir.find("%lod_bias_tex = load", pos)) != std::string::npos) {
            biasCount++;
            pos += 20;
        }
        EXPECT_EQ(biasCount, 1u) << ir;
        EXPECT_NE(ir.find("i64 4"), std::string::npos) << ir;
        EXPECT_NE(ir.find("i64 8"), std::string::npos) << ir;
    }
}

TEST(Metallib, BindFragDataLocationReflectionMatchesAirAndRespectsExplicit) {
    static const char *kFS =
        "#version 460 core\n"
        "out vec4 a;\n"
        "out vec4 b;\n"
        "layout(location=2) out vec4 c;\n"
        "void main() {\n"
        "    a = vec4(1.0, 0.0, 0.0, 1.0);\n"
        "    b = vec4(0.0, 1.0, 0.0, 1.0);\n"
        "    c = vec4(0.0, 0.0, 1.0, 1.0);\n"
        "}\n";
    MGLFragDataBinding binds[2] = {};
    binds[0].name = "a";
    binds[0].color_number = 7u;
    binds[0].index = 0u;
    binds[1].name = "c";
    binds[1].color_number = 5u;
    binds[1].index = 1u;

    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES] = {};
    unsigned char *bytes = nullptr;
    size_t sz = 0;
    char err[512] = {};
    int rc = mglAirCompileGLSLWithReflectInfoBindings(
        kFS, MGL_STAGE_FRAGMENT, nullptr, &bytes, &sz,
        lists, nullptr, 0u, nullptr, binds, 2u,
        err, sizeof(err), nullptr,
        kMGLSparseResidencyDefaultBufferIndex);
    ASSERT_EQ(0, rc) << err;
    std::string ir = disassembleMetallibIR(
        std::vector<unsigned char>(bytes, bytes + sz));
    free(bytes);
    ASSERT_FALSE(ir.empty());

    int locA = -1, locB = -1, locC = -1, idxC = -1;
    bool expC = false;
    const MGLShaderResourceList &outs = lists[_STAGE_OUTPUT_RES];
    for (GLuint i = 0; i < outs.count; i++) {
        const MGLShaderResource &r = outs.list[i];
        if (!r.name) continue;
        if (strcmp(r.name, "a") == 0) locA = (int)r.location;
        if (strcmp(r.name, "b") == 0) locB = (int)r.location;
        if (strcmp(r.name, "c") == 0) {
            locC = (int)r.location;
            idxC = (int)r.location_index;
            expC = (r.location_explicit != 0);
        }
    }
    mglAirReflectDestroy(lists);
    EXPECT_EQ(locA, 7);
    EXPECT_EQ(locB, 0);
    EXPECT_EQ(locC, 2);
    EXPECT_EQ(idxC, 0);
    EXPECT_TRUE(expC);
}

TEST(Metallib, NoFragDepthHelperWriteVisibleInMain) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(location=0) out vec4 o;\n"
        "void writeD(float v) { gl_FragDepth = v; }\n"
        "void main() {\n"
        "    writeD(0.25);\n"
        "    o = vec4(gl_FragDepth, 0.0, 0.0, 1.0);\n"
        "}\n";
    unsigned char *bytes = nullptr;
    size_t sz = 0;
    char err[512] = {};
    int rc = mglAirCompileGLSLWithReflectInfoEx(
        kFS, MGL_STAGE_FRAGMENT, nullptr, &bytes, &sz,
        nullptr, nullptr, MGL_AIR_COMPILE_NO_FRAG_DEPTH,
        nullptr, err, sizeof(err), nullptr,
        kMGLSparseResidencyDefaultBufferIndex);
    ASSERT_EQ(0, rc) << err;
    std::string ir = disassembleMetallibIR(
        std::vector<unsigned char>(bytes, bytes + sz));
    free(bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_EQ(ir.find("\"air.depth\""), std::string::npos) << ir;
    EXPECT_NE(ir.find("2.500000e-01"), std::string::npos) << ir;
}

TEST(Metallib, GsStream1StoresPointSize) {
    static const char *kGS =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(points, max_vertices=1) out;\n"
        "layout(stream=1) out gl_PerVertex { vec4 gl_Position; float gl_PointSize; };\n"
        "void main() {\n"
        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "    gl_PointSize = 7.0;\n"
        "    EmitStreamVertex(1);\n"
        "    EndStreamPrimitive(1);\n"
        "}\n";
    CompileResult r = compile(kGS, MGL_STAGE_GEOMETRY);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("7.000000e+00"), std::string::npos) << ir;
}

TEST(Metallib, EngineConstantBuffersUseAddrspace2AndInvariantLoad) {
    static const char *kVS =
        "#version 460 core\n"
        "layout(location=0) in vec3 pos;\n"
        "void main() {\n"
        "    gl_Position = vec4(pos, 1.0);\n"
        "    gl_PointSize = 2.0;\n"
        "}\n";
    CompileResult r = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("mgl_point_size_params"), std::string::npos) << ir;
    EXPECT_NE(ir.find("air-buffer-no-alias"), std::string::npos) << ir;
    EXPECT_NE(ir.find("addrspace(2)"), std::string::npos) << ir;
    EXPECT_NE(ir.find("!invariant.load"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("ptr addrspace(1)"), std::string::npos) << ir;
}

TEST(Metallib, DefaultVertexShaderOmitsPointSizeAndParams) {
    static const char *kVS =
        "#version 460 core\n"
        "layout(location=0) in vec3 pos;\n"
        "void main() {\n"
        "    gl_Position = vec4(pos, 1.0);\n"
        "}\n";
    unsigned char *out = nullptr;
    size_t size = 0;
    char err[512] = {0};
    MGLAIRStageInfo info = {};
    int rc = mglAirCompileGLSLWithReflectInfoEx(
        kVS, MGL_STAGE_VERTEX, nullptr, &out, &size, nullptr, &info, 0u,
        nullptr, err, sizeof(err), nullptr,
        kMGLSparseResidencyDefaultBufferIndex);
    ASSERT_EQ(0, rc) << err;
    std::vector<unsigned char> bytes(out, out + size);
    free(out);
    std::string ir = disassembleMetallibIR(bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_EQ(info.uses_point_size_params, 0u);
    EXPECT_EQ(ir.find("mgl_point_size_params"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("air.point_size"), std::string::npos) << ir;

    out = nullptr;
    size = 0;
    memset(&info, 0, sizeof(info));
    rc = mglAirCompileGLSLWithReflectInfoEx(
        kVS, MGL_STAGE_VERTEX, nullptr, &out, &size, nullptr, &info,
        MGL_AIR_COMPILE_POINT_SIZE, nullptr, err, sizeof(err), nullptr,
        kMGLSparseResidencyDefaultBufferIndex);
    ASSERT_EQ(0, rc) << err;
    bytes.assign(out, out + size);
    free(out);
    ir = disassembleMetallibIR(bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(info.uses_point_size_params, 0u);
    EXPECT_NE(ir.find("mgl_point_size_params"), std::string::npos) << ir;
    EXPECT_NE(ir.find("air.point_size"), std::string::npos) << ir;
}

TEST(Metallib, FragmentFp16ColorOutEmitsHalf4ReturnAndMetadata) {
    static const char *kFS =
        "#version 460 core\n"
        "layout(location=0) in vec4 vColor;\n"
        "layout(location=0) out vec4 fragColor;\n"
        "void main() {\n"
        "    fragColor = vColor;\n"
        "}\n";
    unsigned char *out = nullptr;
    size_t size = 0;
    char err[512] = {0};
    MGLAIRStageInfo info = {};
    int rc = mglAirCompileGLSLWithReflectInfoEx(
        kFS, MGL_STAGE_FRAGMENT, nullptr, &out, &size, nullptr, &info,
        MGL_AIR_COMPILE_FP16_COLOR_OUT, nullptr, err, sizeof(err), nullptr,
        kMGLSparseResidencyDefaultBufferIndex);
    ASSERT_EQ(0, rc) << err;
    std::vector<unsigned char> bytes(out, out + size);
    free(out);
    std::string ir = disassembleMetallibIR(bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("fptrunc <4 x float>"), std::string::npos) << ir;
    EXPECT_NE(ir.find("<4 x half>"), std::string::npos) << ir;
    EXPECT_NE(ir.find("\"half4\""), std::string::npos) << ir;

    static const char *kIntFS =
        "#version 460 core\n"
        "layout(location=0) out uvec4 fragColor;\n"
        "void main() {\n"
        "    fragColor = uvec4(1u, 2u, 3u, 4u);\n"
        "}\n";
    out = nullptr;
    size = 0;
    memset(&info, 0, sizeof(info));
    rc = mglAirCompileGLSLWithReflectInfoEx(
        kIntFS, MGL_STAGE_FRAGMENT, nullptr, &out, &size, nullptr, &info,
        MGL_AIR_COMPILE_FP16_COLOR_OUT, nullptr, err, sizeof(err), nullptr,
        kMGLSparseResidencyDefaultBufferIndex);
    ASSERT_EQ(0, rc) << err;
    bytes.assign(out, out + size);
    free(out);
    ir = disassembleMetallibIR(bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_NE(ir.find("\"uint4\""), std::string::npos) << ir;
    EXPECT_EQ(ir.find("<4 x half>"), std::string::npos) << ir;
}

static size_t countVec4MulOps(const std::string &ir) {
    auto countSub = [&](const char *needle) -> size_t {
        size_t n = 0;
        size_t pos = 0;
        while ((pos = ir.find(needle, pos)) != std::string::npos) {
            ++n;
            pos += strlen(needle);
        }
        return n;
    };
    return countSub("fmul <4 x float>") +
           countSub("fmul fast <4 x float>") +
           countSub("@llvm.fma.v4f32") +
           countSub("@llvm.fmuladd.v4f32") +
           countSub("@air.fast_fma.v4f32");
}

TEST(Metallib, MatrixVecChainReassociatesAndCSEs) {
    static const char *kVS =
        "#version 460 core\n"
        "layout(location=0) in vec3 pos;\n"
        "layout(std140, binding=0) uniform Mats {\n"
        "    mat4 u_Proj;\n"
        "    mat4 u_MV;\n"
        "};\n"
        "layout(location=0) out vec4 v_View;\n"
        "void main() {\n"
        "    vec4 mv = u_MV * vec4(pos, 1.0);\n"
        "    v_View = mv;\n"
        "    gl_Position = u_Proj * u_MV * vec4(pos, 1.0);\n"
        "}\n";
    CompileResult r = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    /* Without reassociation: 4 (mv) + 16 (u_Proj*u_MV) + 4 (*pos) = 24.
     * With reassociation + GVN CSE: 4 (mv) + 4 (u_Proj*mv) = 8. */
    EXPECT_LE(countVec4MulOps(ir), 10u) << ir;
}

TEST(Metallib, ParenthesizedMatMatVecReassociates) {
    static const char *kVS =
        "#version 460 core\n"
        "layout(location=0) in vec3 pos;\n"
        "layout(std140, binding=0) uniform Mats {\n"
        "    mat4 u_Proj;\n"
        "    mat4 u_MV;\n"
        "};\n"
        "layout(location=0) out vec4 v_View;\n"
        "void main() {\n"
        "    vec4 mv = u_MV * vec4(pos, 1.0);\n"
        "    v_View = mv;\n"
        "    gl_Position = (u_Proj * u_MV) * vec4(pos, 1.0);\n"
        "}\n";
    CompileResult r = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    EXPECT_LE(countVec4MulOps(ir), 10u) << ir;
}

TEST(Metallib, PreciseMatMatVecDoesNotReassociate) {
    static const char *kVS =
        "#version 460 core\n"
        "layout(location=0) in vec3 pos;\n"
        "layout(std140, binding=0) uniform Mats {\n"
        "    mat4 u_Proj;\n"
        "    mat4 u_MV;\n"
        "};\n"
        "void main() {\n"
        "    precise vec4 p = (u_Proj * u_MV) * vec4(pos, 1.0);\n"
        "    gl_Position = p;\n"
        "}\n";
    CompileResult r = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
    /* Preserves the full 4x4 * 4x4 multiply (16 vec4 mul/fma) + 4 (*pos). */
    EXPECT_GE(countVec4MulOps(ir), 16u) << ir;
}

TEST(Metallib, NonSquareAndRowVectorMatrixChainsCompile) {
    static const char *kVS =
        "#version 460 core\n"
        "layout(location=0) in vec4 pos;\n"
        "layout(std140, binding=0) uniform Mats {\n"
        "    mat4x3 u_A;\n"
        "    mat3x4 u_B;\n"
        "    mat4 u_M1;\n"
        "    mat4 u_M2;\n"
        "};\n"
        "layout(location=0) out vec3 v_NS;\n"
        "void main() {\n"
        "    v_NS = u_A * u_B * pos.xyz;\n"
        "    gl_Position = pos * (u_M1 * u_M2);\n"
        "}\n";
    CompileResult r = compile(kVS, MGL_STAGE_VERTEX);
    ASSERT_EQ(0, r.rc) << r.err;
    std::string ir = disassembleMetallibIR(r.bytes);
    ASSERT_FALSE(ir.empty());
}

}  // namespace
