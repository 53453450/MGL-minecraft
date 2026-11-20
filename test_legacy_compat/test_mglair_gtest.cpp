/*
 * test_mglair_gtest.cpp
 * Unit tests for the M1/M2 AIR backend via the public compile API:
 * every shader category compiles to a valid metallib container, error
 * paths report failures, and the cross-stage interface check behaves.
 * No GPU work is performed here.
 */

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <string>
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

}  // namespace
