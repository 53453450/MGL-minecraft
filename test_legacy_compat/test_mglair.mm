/*
 * test_mglair.mm
 * M1 end-to-end gate: GLSL -> mglShaderCompileGLSL (AST->AIR->metallib)
 * -> newLibraryWithData -> MTLRenderPipelineState, plus a numeric
 * correctness check: render a full-screen triangle with a rotation MVP
 * and compare the readback texture against a CPU reference.
 *
 * Exit 0 = PSO_OK + values match, 1 = any failure.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "mgl_air_gs_abi.h"
#include "mgl_air_tess_abi.h"
#include "mgl_shader_abi.h"

// 独立 AIR 门禁：不链接 mgl_uniform_reflection.c（SPIRV-Cross 依赖树）。
// sampler 合成 GL uniform location 仅 renderer 消费，门禁不校验；返回 -1。
// （产品库中由 mgl_uniform_reflection.c:2149 提供真实实现。头文件在 extern "C" 块内。）
extern "C" GLint mglSyntheticSamplerUniformLocation(int stage, int res_type, GLuint index) {
    (void)stage; (void)res_type; (void)index;
    return -1;
}

static const char *kVS =
    "#version 460 core\n"
    "uniform mat4 mvp;\n"
    "in vec3 inPos;\n"
    "out vec2 vUV;\n"
    "void main() {\n"
    "    vec2 t = vec2(0.0, 0.0);\n"
    "    mat2 A = mat2(1.0, 2.0, 3.0, 4.0);\n"
    "    mat2 B = mat2(5.0, 6.0, 7.0, 8.0);\n"
    "    vec2 x = vec2(2.0, -1.0);\n"
    "    t = t + A * x;\n"
    "    t = t + x * B;\n"
    "    t = t + (A * B) * x;\n"
    "    t = t - (A + 1.0) * x;\n"
    "    mat2 C = A;\n"
    "    C *= B;\n"
    "    t = t - C * x;\n"
    "    t = t - (A - A) * x;\n"
    "    t = t - (2.0 * A - A - A) * x;\n"
    "    mat2 I2 = mat2(1.0, 0.0, 0.0, 1.0);\n"
    "    t = t - (A * inverse(A) - I2) * x;\n"
    "    t = t - (transpose(transpose(A)) - A) * x;\n"
    "    t = t - (matrixCompMult(A, B) - matrixCompMult(A, B)) * x;\n"
    "    t = t - (outerProduct(x, x) - outerProduct(x, x)) * x;\n"
    "    t = t + vec2(determinant(A) + 2.0, determinant(I2) - 1.0);\n"
    "    t = t + (inverse(I2) - I2) * x;\n"
    "    mat3 M3 = mat3(1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);\n"
    "    mat3 I3 = mat3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);\n"
    "    t = t + ((M3 * inverse(M3) - I3) * vec3(1.0)).xy;\n"
    "    mat4 M4 = mat4(1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);\n"
    "    mat4 I4 = mat4(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);\n"
    "    t = t + ((M4 * inverse(M4) - I4) * vec4(1.0)).xy;\n"
    "    int sw = 1;\n"
    "    switch (sw) {\n"
    "    case 1: sw = 2; break;\n"
    "    default: sw = 0;\n"
    "    }\n"
    "    t = t - vec2(float(sw - 2));\n"
    "    vUV = inPos.xy + vec2(t.x - 3.0, t.y - 5.0);\n"
    "    gl_Position = mvp * vec4(inPos, 1.0);\n"
    "}\n";

static const char *kFS =
    "#version 460 core\n"
    "in vec2 vUV;\n"
    "out vec4 fragColor;\n"
    "void main() {\n"
    "    float sel = (vUV.x > 10.0) ? 1.0 : 0.0;\n"
    "    float sel2 = (sel == 0.0) ? 2.0 : 0.0;\n"
    "    vec2 vsel = (vUV.y > 10.0) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);\n"
    "    vec2 vsel2 = (vsel.y == 1.0) ? vec2(3.0, 4.0) : vec2(0.0, 0.0);\n"
    "    int q = 0;\n"
    "    switch (q) {\n"
    "    case 0: q = 5; break;\n"
    "    case 1: q = 6; break;\n"
    "    default: q = 9;\n"
    "    }\n"
    "    q = q - 5;\n"
    "    switch (q) {\n"
    "    case 0: q = 1;\n"
    "    default: q = 2; break;\n"
    "    }\n"
    "    switch (q) {\n"
    "    case 1: q = 4; break;\n"
    "    case 2: q = 0; break;\n"
    "    default: q = 9;\n"
    "    }\n"
    "    switch (q) {\n"
    "    case 0: break;\n"
    "    case 1: q = 4; break;\n"
    "    default: q = 6;\n"
    "    }\n"
    "    switch (q) {\n"
    "    case 5: q = 8; break;\n"
    "    default: q = 3;\n"
    "    }\n"
    "    switch (q) {\n"
    "    case 3:\n"
    "        q = 0;\n"
    "        switch (q) { case 0: q = 2; break; default: q = 9; }\n"
    "        q = q - 2;\n"
    "        break;\n"
    "    default: q = 9;\n"
    "    }\n"
    "    int loopCount = 0;\n"
    "    for (int i = 0; i < 3; i++) {\n"
    "        switch (i) {\n"
    "        case 1: continue;\n"
    "        case 2: loopCount = loopCount + 2; break;\n"
    "        default: loopCount = loopCount + 1;\n"
    "        }\n"
    "        loopCount = loopCount + 1;\n"
    "    }\n"
    "    vec2 dv = vec2(1.0, 2.0);\n"
    "    int di = 1;\n"
    "    dv[di] = 4.0;\n"
    "    dv[0] = 3.0;\n"
    "    dv[di] += 1.0;\n"
    "    float dsum = dv[di] + dv[1];\n"
    "    mat2 dm = mat2(1.0, 2.0, 3.0, 4.0);\n"
    "    dm[di] = vec2(7.0, 8.0);\n"
    "    dm[0] += vec2(1.0, 1.0);\n"
    "    vec2 dcol = dm[di];\n"
    "    dm[1][0] = 9.0;\n"
    "    float delem = dm[1][1];\n"
    "    vec2 lv = vec2(0.0, 0.0);\n"
    "    for (int i = 0; i < 2; i++) {\n"
    "        lv[i] = float(i + 1);\n"
    "    }\n"
    "    float corr2 = dsum + dcol.x + dcol.y + delem + lv[0] + lv[1]\n"
    "                  - 36.0;\n"
    "    vec4 sw = vec4(1.0, 2.0, 3.0, 4.0);\n"
    "    sw.xy = vec2(9.0, 8.0);\n"
    "    sw.z += 1.0;\n"
    "    sw.w = sw.x - 5.0;\n"
    "    sw.yx = vec2(7.0, 6.0);\n"
    "    vec2 swa = sw.zw;\n"
    "    float swb = sw.y;\n"
    "    sw.rgb = vec3(1.0, 2.0, 3.0);\n"
    "    vec3 swc = sw.wzyx.xyz;\n"
    "    mat2 sm = mat2(1.0, 2.0, 3.0, 4.0);\n"
    "    sm[0].x = 5.0;\n"
    "    sm[1] = sm[0].yx;\n"
    "    vec2 sc = sm[0] + sm[1].x;\n"
    "    vec4 lp = vec4(0.0);\n"
    "    for (int i = 0; i < 2; i++) {\n"
    "        lp.xy = vec2(float(i), float(i) + 1.0);\n"
    "    }\n"
    "    float cf = 2.0 * 3.0 + 1.0;\n"
    "    if (true) cf += 1.0;\n"
    "    if (false) cf += 100.0;\n"
    "    if (6 / 2 > 2) cf += 1.0;\n"
    "    float dc = float(loopCount);\n"
    "    if (dc == 5.0) cf += 1.0;\n"
    "    if (dc > 100.0) cf += 1000.0;\n"
    "    while (false) { cf += 100.0; }\n"
    "    for (int zz = 0; false; zz++) cf += 100.0;\n"
    "    do { cf += 1.0; } while (false);\n"
    "    int zw = 0;\n"
    "    while (zw < 3) { cf += 1.0; zw++; }\n"
    "    do { cf += 1.0; zw++; } while (zw < 3);\n"
    "    int bi = -8;\n"
    "    int b1 = bi >> 2;\n"
    "    int b2 = bi << 1;\n"
    "    int b3 = bi & 3;\n"
    "    int b4 = bi | 1;\n"
    "    int b5 = bi ^ 7;\n"
    "    int b6 = ~bi;\n"
    "    int b7 = -8 >> 2;\n"
    "    uint bu = 8u;\n"
    "    int b9 = int(bu >> 1);\n"
    "    int b10 = int(0xF0u & 0x30u);\n"
    "    switch (2) {\n"
    "        case 1: cf += 100.0; break;\n"
    "        case 2: cf += 1.0; break;\n"
    "        default: cf += 100.0;\n"
    "    }\n"
    "    switch (9) {\n"
    "        case 1: cf += 100.0; break;\n"
    "        default: cf += 2.0;\n"
    "    }\n"
    "    switch (7) {\n"
    "        case 1: cf += 100.0; break;\n"
    "        case 2: cf += 100.0;\n"
    "    }\n"
    "    switch (1 + 1) {\n"
    "        case 2: cf += 1.0; break;\n"
    "    }\n"
    "    switch (5) {\n"
    "        case 1: cf += 100.0; break;\n"
    "        case 5: cf += 1.0;\n"
    "        case 6: cf += 2.0; break;\n"
    "        default: cf += 100.0;\n"
    "    }\n"
    "    float swcorr = swa.x + swa.y + swb + swc.x + swc.y + swc.z\n"
    "                   + sc.x + sc.y + lp.x + lp.y + cf\n"
    "                   + float(b1 + b2 + b3 + b4 + b5 + b6 + b7 + b9 + b10)\n"
    "                   - 91.0;\n"
    "    float off = float(q) + float(loopCount - 5);\n"
    "    vec2 corr = vsel2 - vec2(3.0, 4.0);\n"
    "    if (vUV.x > 1000.0) discard;\n"
    "    fragColor = vec4(vUV + corr, 0.5 + (sel2 - 2.0) - off + corr2 + swcorr, 1.0);\n"
    "}\n";

static const char *kFSMultipleTargets =
    "#version 460 core\n"
    "layout(location = 0) out vec4 color0;\n"
    "layout(location = 1) out vec4 color1;\n"
    "void main() { color0 = vec4(1.0); color1 = vec4(0.5); }\n";

static const char *kFSImage2DArray =
    "#version 460 core\n"
    "layout(rgba32i, binding = 0) writeonly uniform highp "
    "iimage2DArray array_image;\n"
    "out vec4 color;\n"
    "void main() {\n"
    "    imageStore(array_image, ivec3(1, 2, 3), ivec4(0, 255, 0, 0));\n"
    "}\n";

static const char *kFSTexelFetch2DArray =
    "#version 460 core\n"
    "layout(binding = 0) uniform sampler2DArray tex;\n"
    "layout(std140) uniform UBO { vec4 refcolour; } ubo;\n"
    "in vec3 texcoords;\n"
    "out vec4 fragColor;\n"
    "void main() {\n"
    "    vec4 colour = texelFetch(tex, ivec3(texcoords), 0);\n"
    "    fragColor = all(lessThan(abs(colour - ubo.refcolour).rgb,\n"
    "                               vec3(0.004))) ? vec4(1.0) : colour;\n"
    "}\n";

static const char *kVSTexelFetch2DArray =
    "#version 460 core\n"
    "out vec3 texcoords;\n"
    "void main() {\n"
    "    texcoords = vec3(0.0, 0.0, float(gl_VertexID));\n"
    "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
    "}\n";

static const char *kCS =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "layout(std430) buffer B { float data[4]; } b;\n"
    "layout(std430) buffer A { int counter; int total; } a;\n"
    "uniform sampler2D tex;\n"
    "uniform int uCounter;\n"
    "void main() {\n"
    "    int total = uCounter;\n"
    "    total += 1 + int(gl_GlobalInvocationID.x);\n"
    "    vec3 vc = cross(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));\n"
    "    float t2 = atan(1.0, 1.0);\n"
    "    vec2 r1 = unpackUnorm2x16(packUnorm2x16(vec2(1.0, 1.0)));\n"
    "    vec2 r2 = unpackSnorm2x16(packSnorm2x16(vec2(1.0, 1.0)));\n"
    "    vec2 r3 = unpackHalf2x16(0x3800u);\n"
    "    b.data[0] = vc.z * 10.0;\n"
    "    b.data[1] = b.data[0] + t2;\n"
    "    b.data[2] = r1.x + r2.y + r3.x;\n"
    "    b.data[3] = b.data[1] + b.data[2];\n"
    "    a.counter += 5;\n"
    "    total += atomicAdd(a.counter, 7);\n"
    "    vec4 tc = texture(tex, vec2(0.5, 0.5));\n"
    "    vec4 tl = textureLod(tex, vec2(0.25, 0.75), 0.0);\n"
    "    total += int(tc.r * 100.0) + int(tl.g * 100.0);\n"
    "    total += int(textureSize(tex, 0).x);\n"
    "    total += int(b.data[3] * 100.0);\n"
    "    a.total = total;\n"
    "}\n";

static const char *kCSRuntimeLength =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "layout(std430) buffer RuntimeData { uint count; float values[]; } dataBuffer;\n"
    "int runtimeLength() { return dataBuffer.values.length(); }\n"
    "void main() { dataBuffer.count = uint(runtimeLength()); }\n";

static const char *kTCS =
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

static const char *kTES =
    "#version 450 core\n"
    "layout(triangles, equal_spacing, cw) in;\n"
    "layout(location = 1) in vec2 cpUV[];\n"
    "out vec2 vUV;\n"
    "void main() {\n"
    "    gl_Position = gl_in[0].gl_Position +\n"
    "        vec4(gl_TessCoord, float(gl_PrimitiveID));\n"
    "    vUV = cpUV[1] + gl_TessCoord.xy;\n"
    "}\n";

static const char *kTESFS =
    "#version 450 core\n"
    "in vec2 vUV;\n"
    "out vec4 fragColor;\n"
    "void main() { fragColor = vec4(1.0, vUV.x, vUV.y, 1.0); }\n";

static const char *kVSCullDistance =
    "#version 460 core\n"
    "in vec3 inPos;\n"
    "void main() {\n"
    "    gl_Position = vec4(inPos, 1.0);\n"
    "    gl_CullDistance[0] = inPos.x;\n"
    "}\n";

static const char *kFSCullDistance =
    "#version 460 core\n"
    "out vec4 fragColor;\n"
    "void main() { fragColor = vec4(1.0); }\n";

static const char *kGS =
    "#version 450 core\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip, max_vertices=6) out;\n"
    "layout(location = 0) out vec4 emitted_value;\n"
    "void emit_input(int i) {\n"
    "    gl_Position = gl_in[i].gl_Position;\n"
    "    emitted_value = vec4(float(i + 1));\n"
    "    gl_PointSize = gl_in[i].gl_PointSize; EmitVertex();\n"
    "}\n"
    "void main() {\n"
    "    for (int i = 0; i < 3; i++) {\n"
    "        emit_input(i);\n"
    "    }\n"
    "    EndPrimitive();\n"
    "    for (int i = 2; i >= 0; i--) {\n"
    "        emit_input(i);\n"
    "    }\n"
    "    EndPrimitive();\n"
    "}\n";

static const char *kGSRuntimeLength =
    "#version 460 core\n"
    "layout(points) in;\n"
    "layout(points, max_vertices=1) out;\n"
    "layout(std430, binding=0) buffer RuntimeData { uint count; float values[]; } dataBuffer;\n"
    "void main() {\n"
    "    dataBuffer.count = uint(dataBuffer.values.length());\n"
    "    gl_Position = gl_in[0].gl_Position;\n"
    "    EmitVertex(); EndPrimitive();\n"
    "}\n";

static const char *kTESComputeRuntimeLength =
    "#version 460 core\n"
    "layout(isolines, equal_spacing, cw) in;\n"
    "layout(std430, binding=0) buffer RuntimeData { uint count; float values[]; } dataBuffer;\n"
    "void main() {\n"
    "    dataBuffer.count = uint(dataBuffer.values.length());\n"
    "    gl_Position = gl_in[0].gl_Position;\n"
    "}\n";

static id<MTLLibrary> loadLibrary(id<MTLDevice> dev, const unsigned char *bytes,
                                  size_t size, const char *tag) {
    NSError *err = nil;
    dispatch_data_t data = dispatch_data_create(bytes, size, NULL,
        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [dev newLibraryWithData:data error:&err];
    if (!lib) {
        fprintf(stderr, "%s: newLibraryWithData FAIL: %s\n", tag,
                err.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    return lib;
}

static int checkValues(id<MTLDevice> dev, id<MTLRenderPipelineState> pso) {
    const int W = 64, H = 64;

    /* Rz(30 deg), column-major (GL storage: column 0 first).  mvp is
     * mat4 (64 bytes); rot3 is mat3 std140: 3 columns at 16-byte stride. */
    const float t = 30.0f * (float)M_PI / 180.0f;
    const float c = cosf(t), s = sinf(t);
    const float ubo[28] = {
         c,  s, 0, 0,   /* mvp col 0 */
        -s,  c, 0, 0,   /* mvp col 1 */
         0,  0, 1, 0,   /* mvp col 2 */
         0,  0, 0, 1,   /* mvp col 3 */
         c,  s, 0, 0,   /* rot3 col 0 (offset 64) */
        -s,  c, 0, 0,   /* rot3 col 1 (offset 80) */
         0,  0, 1, 0,   /* rot3 col 2 (offset 96) */
    };

    /* Full-screen triangle in NDC. */
    const float verts[9] = {
        -1, -1, 0,
         3, -1, 0,
        -1,  3, 0,
    };
    /* Transformed NDC positions (w = 1): p = Rz(30) * v. */
    float ap[3], bp[3], cp[3];
    for (int i = 0; i < 3; i++) {
        float *dst = i == 0 ? ap : (i == 1 ? bp : cp);
        float x = verts[3 * i + 0], y = verts[3 * i + 1];
        dst[0] = c * x - s * y;
        dst[1] = s * x + c * y;
        dst[2] = 0;
    }

    MTLTextureDescriptor *td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
        width:W height:H mipmapped:NO];
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];

    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);

    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:pso];
    [enc setVertexBytes:ubo length:sizeof(ubo) atIndex:0];
    [enc setVertexBytes:verts length:36 atIndex:16];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    uint8_t *px = (uint8_t *)calloc((size_t)W * H * 4, 1);
    [tex getBytes:px bytesPerRow:(NSUInteger)W * 4
        fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];

    /* CPU reference: vUV interpolates the ORIGINAL vertex positions,
     * with barycentric weights computed in the transformed (rasterized)
     * triangle; compare the interior 32x32 block (away from edges). */
    int bad = 0;
    for (int y = 16; y < H - 16; y++) {
        for (int x = 16; x < W - 16; x++) {
            float ndcX = 2.0f * ((float)x + 0.5f) / W - 1.0f;
            float ndcY = 1.0f - 2.0f * ((float)y + 0.5f) / H;
            uint8_t *p = px + ((size_t)y * W + x) * 4;

            float v0x = bp[0] - ap[0], v0y = bp[1] - ap[1];
            float v1x = cp[0] - ap[0], v1y = cp[1] - ap[1];
            float dx = ndcX - ap[0], dy = ndcY - ap[1];
            float den = v0x * v1y - v1x * v0y;
            float lb = (dx * v1y - dy * v1x) / den;
            float lc = (dy * v0x - dx * v0y) / den;
            float la = 1.0f - lb - lc;

            /* Original inPos at the pixel (MVP^{-1} * ndc). */
            float px = la * verts[0] + lb * verts[3] + lc * verts[6];
            float py = la * verts[1] + lb * verts[4] + lc * verts[7];
            /* Matrix ops net to t=(3,5): A*x=(-1,0), x*B=(4,6),
             * (A*B)*x=(15,22), (A+1)*x=(0,1), C*=B then C*x,
             * (A-A) and (2A-A-A) vanish; matrix builtins all cancel:
             * A*inverse(A)-I2, transpose(transpose(A))-A,
             * matrixCompMult self-diff, outerProduct self-diff,
             * det(A)+2, det(I2)-1, inverse(I2)-I2, and
             * (M3*inverse(M3)-I3), (M4*inverse(M4)-I4), so vUV =
             * inPos.xy. */
            float u = px;
            float v = py;
            u = fminf(1.0f, fmaxf(0.0f, u));
            v = fminf(1.0f, fmaxf(0.0f, v));

            float gotU = (float)p[0] / 255.0f;
            float gotV = (float)p[1] / 255.0f;
            if (fabsf(gotU - u) > 0.006f || fabsf(gotV - v) > 0.006f) {
                if (bad < 10)
                    printf("VALUE_MISMATCH (%d,%d): got (%.3f,%.3f) expect (%.3f,%.3f)\n",
                           x, y, gotU, gotV, u, v);
                bad++;
            }
        }
    }
    free(px);
    if (bad) {
        printf("VALUE_CHECK FAIL (%d pixels)\n", bad);
        return 1;
    }
    printf("VALUE_OK\n");
    return 0;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "no Metal device\n");
            return 1;
        }

        unsigned char *vsBytes = NULL, *fsBytes = NULL;
        size_t vsSize = 0, fsSize = 0;
        char err[512];

        if (mglShaderCompileGLSL(kVS, MGL_STAGE_VERTEX, &vsBytes, &vsSize,
                                 err, sizeof err) != 0) {
            fprintf(stderr, "vs compile FAIL: %s\n", err);
            return 1;
        }
        if (mglShaderCompileGLSL(kFS, MGL_STAGE_FRAGMENT, &fsBytes, &fsSize,
                                 err, sizeof err) != 0) {
            fprintf(stderr, "fs compile FAIL: %s\n", err);
            mglShaderFree(vsBytes);
            return 1;
        }
        printf("metallib sizes: vs=%zu fs=%zu\n", vsSize, fsSize);

        if (mglShaderInterfaceCheck(kVS, kFS, 1, err, sizeof err) != 0) {
            fprintf(stderr, "interface check FAIL: %s\n", err);
            return 1;
        }
        /* Negative check: a mismatched fragment interface must be
         * rejected before any GPU work happens. */
        static const char *kFSBad =
            "#version 460 core\n"
            "in vec3 vUV;\n"
            "void main() {\n"
            "}\n";
        if (mglShaderInterfaceCheck(kVS, kFSBad, 1, err, sizeof err) == 0) {
            fprintf(stderr, "interface check accepted a mismatch\n");
            return 1;
        }
        printf("interface mismatch rejected: %s\n", err);

        id<MTLLibrary> vsLib = loadLibrary(dev, vsBytes, vsSize, "vs");
        id<MTLLibrary> fsLib = loadLibrary(dev, fsBytes, fsSize, "fs");
        mglShaderFree(vsBytes);
        mglShaderFree(fsBytes);
        if (!vsLib || !fsLib) {
            return 1;
        }

        id<MTLFunction> vsFn = [vsLib newFunctionWithName:@"main"];
        id<MTLFunction> fsFn = [fsLib newFunctionWithName:@"main"];
        if (!vsFn || !fsFn) {
            fprintf(stderr, "newFunctionWithName FAIL (vs=%d fs=%d)\n",
                    vsFn != nil, fsFn != nil);
            return 1;
        }

        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = vsFn;
        pd.fragmentFunction = fsFn;
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;

        MTLVertexDescriptor *vd = [MTLVertexDescriptor new];
        vd.attributes[0].format = MTLVertexFormatFloat3;
        vd.attributes[0].offset = 0;
        vd.attributes[0].bufferIndex = 16; /* attrs live at kMGLVertexAttribBufferBase */
        vd.layouts[16].stride = 12;
        pd.vertexDescriptor = vd;

        NSError *perr = nil;
        id<MTLRenderPipelineState> pso =
            [dev newRenderPipelineStateWithDescriptor:pd error:&perr];
        if (!pso) {
            fprintf(stderr, "PSO_FAIL: %s\n",
                    perr.localizedDescription.UTF8String ?: "?");
            return 1;
        }
        printf("PSO_OK\n");

        /* pow / sin / cos / tan in a fragment program.  Emitted as the llvm
         * intrinsics they abort the AGX compiler ("unable to legalize
         * instruction") and the pipeline never builds. */
        {
            static const char *kFSTranscendental =
                "#version 330 core\n"
                "uniform vec3 u;\n"
                "in vec2 vUV;\n"
                "out vec4 o;\n"
                "void main() {\n"
                "    o = vec4(pow(u.z * abs(vUV.x), 0.75),\n"
                "             sin(vUV.y * 6.2831853) + cos(u.x),\n"
                "             tan(vUV.x), pow(abs(vUV), vec2(2.2)).y);\n"
                "}\n";
            unsigned char *trBytes = NULL;
            size_t trSize = 0;
            if (mglShaderCompileGLSL(kFSTranscendental, MGL_STAGE_FRAGMENT,
                                     &trBytes, &trSize, err, sizeof err) != 0) {
                fprintf(stderr, "TRANSCENDENTAL_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> trLib =
                loadLibrary(dev, trBytes, trSize, "transcendental-fragment");
            mglShaderFree(trBytes);
            id<MTLFunction> trFn = [trLib newFunctionWithName:@"main"];
            MTLRenderPipelineDescriptor *trPD = [MTLRenderPipelineDescriptor new];
            trPD.vertexFunction = vsFn;
            trPD.fragmentFunction = trFn;
            trPD.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            trPD.vertexDescriptor = vd;
            NSError *trErr = nil;
            id<MTLRenderPipelineState> trPSO =
                [dev newRenderPipelineStateWithDescriptor:trPD error:&trErr];
            if (!trFn || !trPSO) {
                fprintf(stderr, "TRANSCENDENTAL_PSO_FAIL: %s\n",
                        trErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("TRANSCENDENTAL_PSO_OK\n");
        }

        /* An attribute declared before a bound one must not share its
         * location: the duplicate air.location_index aborts the compiler.
         * `freeAttr` is unbound and declared first; `boundAttr` is bound to
         * location 0, so the free one has to move to 1. */
        {
            static const char *kVSBound =
                "#version 330 core\n"
                "in vec3 freeAttr;\n"
                "in vec4 boundAttr;\n"
                "void main() { gl_Position = boundAttr + vec4(freeAttr, 0.0); }\n";
            const char *names[32] = {NULL};
            names[0] = "boundAttr";
            unsigned char *bBytes = NULL;
            size_t bSize = 0;
            if (mglAirCompileGLSLWithReflect(kVSBound, MGL_STAGE_VERTEX, names,
                                             &bBytes, &bSize, NULL, err,
                                             sizeof err) != 0) {
                fprintf(stderr, "BOUND_ATTR_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> bLib = loadLibrary(dev, bBytes, bSize, "bound-attr-vs");
            mglShaderFree(bBytes);
            id<MTLFunction> bFn = [bLib newFunctionWithName:@"main"];
            MTLRenderPipelineDescriptor *bPD = [MTLRenderPipelineDescriptor new];
            static const char *kFSPlain =
                "#version 330 core\n"
                "out vec4 o;\n"
                "void main() { o = vec4(1.0); }\n";
            unsigned char *pBytes = NULL;
            size_t pSize = 0;
            if (mglShaderCompileGLSL(kFSPlain, MGL_STAGE_FRAGMENT, &pBytes,
                                     &pSize, err, sizeof err) != 0) {
                fprintf(stderr, "BOUND_ATTR_FS_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> pLib = loadLibrary(dev, pBytes, pSize, "plain-fs");
            mglShaderFree(pBytes);
            bPD.vertexFunction = bFn;
            bPD.fragmentFunction = [pLib newFunctionWithName:@"main"];
            bPD.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            MTLVertexDescriptor *bVD = [MTLVertexDescriptor new];
            bVD.attributes[0].format = MTLVertexFormatFloat4;
            bVD.attributes[0].bufferIndex = 16;
            bVD.layouts[16].stride = 16;
            bVD.attributes[1].format = MTLVertexFormatFloat3;
            bVD.attributes[1].bufferIndex = 17;
            bVD.layouts[17].stride = 12;
            bPD.vertexDescriptor = bVD;
            NSError *bErr = nil;
            id<MTLRenderPipelineState> bPSO =
                [dev newRenderPipelineStateWithDescriptor:bPD error:&bErr];
            if (!bFn || !bPSO) {
                fprintf(stderr, "BOUND_ATTR_PSO_FAIL: %s\n",
                        bErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("BOUND_ATTR_PSO_OK\n");
        }

        /* Multiple named fragment outputs must become a struct return with one
         * air.render_target entry per explicit layout(location). */
        {
            unsigned char *mrtBytes = NULL;
            size_t mrtSize = 0;
            if (mglShaderCompileGLSL(kFSMultipleTargets, MGL_STAGE_FRAGMENT,
                                     &mrtBytes, &mrtSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "MRT_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> mrtLib = loadLibrary(
                dev, mrtBytes, mrtSize, "mrt-fragment");
            mglShaderFree(mrtBytes);
            id<MTLFunction> mrtFn = [mrtLib newFunctionWithName:@"main"];
            MTLRenderPipelineDescriptor *mrtPD =
                [MTLRenderPipelineDescriptor new];
            mrtPD.vertexFunction = vsFn;
            mrtPD.fragmentFunction = mrtFn;
            mrtPD.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            mrtPD.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA8Unorm;
            mrtPD.vertexDescriptor = vd;
            NSError *mrtErr = nil;
            id<MTLRenderPipelineState> mrtPSO =
                [dev newRenderPipelineStateWithDescriptor:mrtPD error:&mrtErr];
            if (!mrtFn || !mrtPSO) {
                fprintf(stderr, "MRT_PSO_FAIL: %s\n",
                        mrtErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("MRT_PSO_OK\n");
        }

        /* Integer image2DArray writes use a texture2d_array<int, read_write>
         * argument and the signed array-write AIR intrinsic. */
        {
            unsigned char *imageBytes = NULL;
            size_t imageSize = 0;
            if (mglShaderCompileGLSL(kFSImage2DArray, MGL_STAGE_FRAGMENT,
                                     &imageBytes, &imageSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "IMAGE2DA_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> imageLib = loadLibrary(
                dev, imageBytes, imageSize, "image2da-fragment");
            mglShaderFree(imageBytes);
            id<MTLFunction> imageFn = [imageLib newFunctionWithName:@"main"];
            MTLRenderPipelineDescriptor *imagePD =
                [MTLRenderPipelineDescriptor new];
            imagePD.vertexFunction = vsFn;
            imagePD.fragmentFunction = imageFn;
            imagePD.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            imagePD.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            imagePD.vertexDescriptor = vd;
            NSError *imageErr = nil;
            id<MTLRenderPipelineState> imagePSO =
                [dev newRenderPipelineStateWithDescriptor:imagePD
                                                    error:&imageErr];
            if (!imageFn || !imagePSO) {
                fprintf(stderr, "IMAGE2DA_PSO_FAIL: %s\n",
                        imageErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("IMAGE2DA_PSO_OK\n");

            /* Color-only FBO variant omits air.depth via MGL_AIR_COMPILE_NO_FRAG_DEPTH. */
            unsigned char *imageNdBytes = NULL;
            size_t imageNdSize = 0;
            if (mglAirCompileGLSLWithReflectInfoEx(
                    kFSImage2DArray, MGL_STAGE_FRAGMENT, nullptr,
                    &imageNdBytes, &imageNdSize, nullptr, nullptr,
                    MGL_AIR_COMPILE_NO_FRAG_DEPTH, nullptr,
                    err, sizeof err, nullptr, 0u) != 0) {
                fprintf(stderr, "IMAGE2DA_NO_DEPTH_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> imageNdLib = loadLibrary(
                dev, imageNdBytes, imageNdSize, "image2da-fragment-no-depth");
            mglShaderFree(imageNdBytes);
            id<MTLFunction> imageNdFn = [imageNdLib newFunctionWithName:@"main"];
            MTLRenderPipelineDescriptor *imageNdPD =
                [MTLRenderPipelineDescriptor new];
            imageNdPD.vertexFunction = vsFn;
            imageNdPD.fragmentFunction = imageNdFn;
            imageNdPD.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            imageNdPD.vertexDescriptor = vd;
            NSError *imageNdErr = nil;
            id<MTLRenderPipelineState> imageNdPSO =
                [dev newRenderPipelineStateWithDescriptor:imageNdPD
                                                    error:&imageNdErr];
            if (!imageNdFn || !imageNdPSO) {
                fprintf(stderr, "IMAGE2DA_NO_DEPTH_PSO_FAIL: %s\n",
                        imageNdErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("IMAGE2DA_NO_DEPTH_PSO_OK\n");
        }

        {
            unsigned char *tfVsBytes = NULL, *tfFsBytes = NULL;
            size_t tfVsSize = 0, tfFsSize = 0;
            if (mglShaderCompileGLSL(kVSTexelFetch2DArray, MGL_STAGE_VERTEX,
                                     &tfVsBytes, &tfVsSize,
                                     err, sizeof err) != 0 ||
                mglShaderCompileGLSL(kFSTexelFetch2DArray, MGL_STAGE_FRAGMENT,
                                     &tfFsBytes, &tfFsSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "TEXELFETCH2DA_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> tfVsLib = loadLibrary(
                dev, tfVsBytes, tfVsSize, "texel2da-vs");
            id<MTLLibrary> tfFsLib = loadLibrary(
                dev, tfFsBytes, tfFsSize, "texel2da-fs");
            mglShaderFree(tfVsBytes);
            mglShaderFree(tfFsBytes);
            id<MTLFunction> tfVsFn = [tfVsLib newFunctionWithName:@"main"];
            id<MTLFunction> tfFsFn = [tfFsLib newFunctionWithName:@"main"];
            MTLRenderPipelineDescriptor *tfPD =
                [MTLRenderPipelineDescriptor new];
            tfPD.vertexFunction = tfVsFn;
            tfPD.fragmentFunction = tfFsFn;
            tfPD.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            tfPD.vertexDescriptor = vd;
            NSError *tfErr = nil;
            id<MTLRenderPipelineState> tfPSO =
                [dev newRenderPipelineStateWithDescriptor:tfPD error:&tfErr];
            if (!tfVsFn || !tfFsFn || !tfPSO) {
                fprintf(stderr, "TEXELFETCH2DA_PSO_FAIL: %s\n",
                        tfErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("TEXELFETCH2DA_PSO_OK\n");
        }

        /* CullDistance uses two hidden vertex buffers (slots 29/28) and
         * vertex_id metadata.  Building a real PSO catches malformed AIR
         * argument metadata that container-only tests cannot see. */
        unsigned char *cullVsBytes = NULL, *cullFsBytes = NULL;
        size_t cullVsSize = 0, cullFsSize = 0;
        if (mglShaderCompileGLSL(kVSCullDistance, MGL_STAGE_VERTEX,
                                 &cullVsBytes, &cullVsSize,
                                 err, sizeof err) != 0 ||
            mglShaderCompileGLSL(kFSCullDistance, MGL_STAGE_FRAGMENT,
                                 &cullFsBytes, &cullFsSize,
                                 err, sizeof err) != 0) {
            fprintf(stderr, "cull-distance compile FAIL: %s\n", err);
            return 1;
        }
        id<MTLLibrary> cullVsLib = loadLibrary(
            dev, cullVsBytes, cullVsSize, "cull-vs");
        id<MTLLibrary> cullFsLib = loadLibrary(
            dev, cullFsBytes, cullFsSize, "cull-fs");
        mglShaderFree(cullVsBytes);
        mglShaderFree(cullFsBytes);
        id<MTLFunction> cullVsFn = [cullVsLib newFunctionWithName:@"main"];
        id<MTLFunction> cullFsFn = [cullFsLib newFunctionWithName:@"main"];
        MTLRenderPipelineDescriptor *cullPD = [MTLRenderPipelineDescriptor new];
        cullPD.vertexFunction = cullVsFn;
        cullPD.fragmentFunction = cullFsFn;
        cullPD.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        cullPD.vertexDescriptor = vd;
        NSError *cullPErr = nil;
        id<MTLRenderPipelineState> cullPSO =
            [dev newRenderPipelineStateWithDescriptor:cullPD error:&cullPErr];
        if (!cullVsFn || !cullFsFn || !cullPSO) {
            fprintf(stderr, "CULL_DISTANCE_PSO_FAIL: %s\n",
                    cullPErr.localizedDescription.UTF8String ?: "?");
            return 1;
        }
        MTLTextureDescriptor *cullTD = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:8 height:8 mipmapped:NO];
        id<MTLTexture> cullTarget = [dev newTextureWithDescriptor:cullTD];
        id<MTLCommandQueue> cullQueue = [dev newCommandQueue];
        const float cullPositions[9] = {
            -1.0f, -1.0f, 0.0f,
             3.0f, -1.0f, 0.0f,
            -1.0f,  3.0f, 0.0f,
        };
        id<MTLBuffer> cullPositionBuffer = [dev newBufferWithBytes:cullPositions
            length:sizeof(cullPositions) options:MTLResourceStorageModeShared];
        struct CullParams {
            uint32_t primVertexCount, offset, stride, count, firstVertex;
            uint32_t explicitVertexCount, explicitVertices[4];
        } cullParams = {3, 0, 4, 1, 0, 0, {0, 0, 0, 0}};
        auto drawCullCase = ^uint8_t(const float distances[3]) {
            id<MTLBuffer> distanceBuffer = [dev newBufferWithBytes:distances
                length:3 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> commandBuffer = [cullQueue commandBuffer];
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor
                renderPassDescriptor];
            pass.colorAttachments[0].texture = cullTarget;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
            id<MTLRenderCommandEncoder> encoder =
                [commandBuffer renderCommandEncoderWithDescriptor:pass];
            [encoder setRenderPipelineState:cullPSO];
            [encoder setVertexBuffer:cullPositionBuffer offset:0 atIndex:16];
            [encoder setVertexBuffer:distanceBuffer offset:0 atIndex:29];
            [encoder setVertexBytes:&cullParams length:sizeof(cullParams)
                            atIndex:28];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                         vertexStart:0 vertexCount:3];
            [encoder endEncoding];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
            uint8_t pixels[8 * 8 * 4] = {0};
            [cullTarget getBytes:pixels bytesPerRow:8 * 4
                      fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
            uint8_t maxRed = 0;
            for (size_t i = 0; i < sizeof(pixels); i += 4) {
                maxRed = MAX(maxRed, pixels[i]);
            }
            return maxRed;
        };
        const float allNegative[3] = {-1.0f, -1.0f, -1.0f};
        const float onePositive[3] = {-1.0f, 1.0f, -1.0f};
        uint8_t culledPixel = drawCullCase(allNegative);
        uint8_t visiblePixel = drawCullCase(onePositive);
        if (culledPixel != 0 || visiblePixel < 250) {
            fprintf(stderr,
                    "CULL_DISTANCE_VALUE_FAIL: culled=%u visible=%u\n",
                    (unsigned)culledPixel, (unsigned)visiblePixel);
            return 1;
        }
        printf("CULL_DISTANCE_OK\n");

        /* Compute: kernel reads/writes the uniform buffer, two SSBOs
         * (data[] and an atomic counter), a 2D texture, plus
         * gl_GlobalInvocationID and the new builtins; dispatch a single
         * thread and verify every device buffer
         * (41 + 1 + 5 + 100 + 0 + 4 + 1328 -> 1479, data[3] =
         * 13.285..., counter ends at 5+7=12; atomicAdd returns the old
         * value 5 per GLSL). */
        unsigned char *csBytes = NULL;
        size_t csSize = 0;
        if (mglShaderCompileGLSL(kCS, MGL_STAGE_COMPUTE, &csBytes, &csSize,
                                 err, sizeof err) != 0) {
            fprintf(stderr, "cs compile FAIL: %s\n", err);
            return 1;
        }
        id<MTLLibrary> csLib = loadLibrary(dev, csBytes, csSize, "cs");
        mglShaderFree(csBytes);
        if (!csLib) return 1;
        id<MTLFunction> csFn = [csLib newFunctionWithName:@"main"];
        if (!csFn) {
            fprintf(stderr, "newFunctionWithName FAIL (kernel)\n");
            return 1;
        }
        MTLComputePipelineDescriptor *cpd = [MTLComputePipelineDescriptor new];
        cpd.computeFunction = csFn;
        id<MTLComputePipelineState> csPso =
            [dev newComputePipelineStateWithFunction:csFn error:&perr];
        if (!csPso) {
            fprintf(stderr, "CS_PSO_FAIL: %s\n",
                    perr.localizedDescription.UTF8String ?: "?");
            return 1;
        }
        id<MTLBuffer> cbuf = [dev newBufferWithLength:4
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> ssboB = [dev newBufferWithLength:16
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> ssboA = [dev newBufferWithLength:8
                                               options:MTLResourceStorageModeShared];
        MTLTextureDescriptor *td = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:4 height:4 mipmapped:NO];
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        {
            unsigned char px[4 * 4 * 4];
            for (int i = 0; i < 16; i++) {
                px[i * 4 + 0] = 255;  /* red */
                px[i * 4 + 1] = 0;
                px[i * 4 + 2] = 0;
                px[i * 4 + 3] = 255;
            }
            [tex replaceRegion:MTLRegionMake2D(0, 0, 4, 4)
                   mipmapLevel:0 withBytes:px bytesPerRow:16];
        }
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
        ((int *)cbuf.contents)[0] = 41;
        ((int *)ssboA.contents)[0] = 0;
        ((int *)ssboA.contents)[1] = 0;
        id<MTLCommandQueue> cq = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [cq commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:csPso];
        [enc setBuffer:cbuf offset:0 atIndex:0];
        [enc setBuffer:ssboB offset:0 atIndex:1];
        [enc setBuffer:ssboA offset:0 atIndex:2];
        [enc setTexture:tex atIndex:0];
        [enc setSamplerState:smp atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        int csGot = ((int *)ssboA.contents)[1];
        if (csGot != 1479) {
            fprintf(stderr, "COMPUTE_VALUE_FAIL: %d\n", csGot);
            return 1;
        }
        float *bf = (float *)ssboB.contents;
        int *ac = (int *)ssboA.contents;
        if (bf[3] < 13.28 || bf[3] > 13.29) {
            fprintf(stderr, "SSBO_VALUE_FAIL: %f\n", bf[3]);
            return 1;
        }
        if (*ac != 12) {
            fprintf(stderr, "ATOMIC_VALUE_FAIL: %d\n", *ac);
            return 1;
        }
        printf("SSBO_OK ATOMIC_OK\n");

        /* Runtime SSBO .length(): the hidden buffer(25) table contains the
         * visible byte size for Metal slot 0.  The four-byte prefix is
         * excluded before dividing by the std430 float stride. */
        {
            unsigned char *lengthBytes = NULL;
            size_t lengthSize = 0;
            if (mglShaderCompileGLSL(kCSRuntimeLength, MGL_STAGE_COMPUTE,
                                     &lengthBytes, &lengthSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "runtime length compile FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> lengthLib = loadLibrary(
                dev, lengthBytes, lengthSize, "runtime_length");
            mglShaderFree(lengthBytes);
            if (!lengthLib) return 1;
            id<MTLFunction> lengthFn = [lengthLib newFunctionWithName:@"main"];
            NSError *lengthErr = nil;
            id<MTLComputePipelineState> lengthPSO =
                [dev newComputePipelineStateWithFunction:lengthFn
                                                     error:&lengthErr];
            if (!lengthPSO) {
                fprintf(stderr, "RUNTIME_LENGTH_PSO_FAIL: %s\n",
                        lengthErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            const uint32_t visibleSizes[2] = {4u + 7u * 4u, 4u + 4u * 4u};
            for (uint32_t pass = 0; pass < 2; pass++) {
                id<MTLBuffer> runtimeData = [dev newBufferWithLength:visibleSizes[pass]
                    options:MTLResourceStorageModeShared];
                ((uint32_t *)runtimeData.contents)[0] = 1234u;
                uint32_t sizeConstants[31] = {0};
                sizeConstants[0] = visibleSizes[pass];
                id<MTLBuffer> sizeTable = [dev newBufferWithBytes:sizeConstants
                    length:sizeof sizeConstants options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> lengthCB = [cq commandBuffer];
                id<MTLComputeCommandEncoder> lengthEnc =
                    [lengthCB computeCommandEncoder];
                [lengthEnc setComputePipelineState:lengthPSO];
                [lengthEnc setBuffer:runtimeData offset:0 atIndex:0];
                [lengthEnc setBuffer:sizeTable offset:0 atIndex:25];
                [lengthEnc dispatchThreads:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [lengthEnc endEncoding];
                [lengthCB commit];
                [lengthCB waitUntilCompleted];
                uint32_t got = ((uint32_t *)runtimeData.contents)[0];
                uint32_t expected = pass == 0 ? 7u : 4u;
                if (got != expected) {
                    fprintf(stderr,
                            "RUNTIME_LENGTH_VALUE_FAIL: pass=%u got=%u expected=%u status=%lu error=%s\n",
                            pass, got, expected, (unsigned long)lengthCB.status,
                            lengthCB.error.localizedDescription.UTF8String ?: "?");
                    return 1;
                }
            }
            printf("RUNTIME_LENGTH_OK\n");
        }

        /* Geometry P1 compute expansion: one triangle thread reads three
         * fixed input records and expands two separately-ended strips into a
         * six-vertex triangle list.  The user varying check pins the copies
         * from both rolling-cache records, including each triangle's first
         * vertex. */
        {
            unsigned char *gsBytes = NULL;
            size_t gsSize = 0;
            if (mglShaderCompileGLSL(kGS, MGL_STAGE_GEOMETRY,
                                     &gsBytes, &gsSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "gs compile FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> gsLib = loadLibrary(dev, gsBytes, gsSize, "gs");
            mglShaderFree(gsBytes);
            if (!gsLib) return 1;
            id<MTLFunction> gsFn = [gsLib newFunctionWithName:@"main"];
            if (!gsFn) {
                fprintf(stderr, "newFunctionWithName FAIL (gs)\n");
                return 1;
            }
            if (gsFn.functionType != MTLFunctionTypeMesh) {
                fprintf(stderr, "GS_FN_TYPE_FAIL: expected MTLFunctionTypeMesh (%lu), got %lu\n",
                        (unsigned long)MTLFunctionTypeMesh,
                        (unsigned long)gsFn.functionType);
                return 1;
            }
            static const char *kGSFS =
                "#version 450 core\n"
                "layout(location = 0) in vec4 emitted_value;\n"
                "layout(location = 0) out vec4 fragColor;\n"
                "void main() { fragColor = vec4(emitted_value.r * 0.25, 0.5, 1.0, 1.0); }\n";
            unsigned char *gsFsBytes = NULL;
            size_t gsFsSize = 0;
            if (mglShaderCompileGLSL(kGSFS, MGL_STAGE_FRAGMENT,
                                     &gsFsBytes, &gsFsSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "gs-fs compile FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> gsFsLib = loadLibrary(dev, gsFsBytes, gsFsSize, "gs-fs");
            mglShaderFree(gsFsBytes);
            if (!gsFsLib) return 1;
            id<MTLFunction> gsFsFn = [gsFsLib newFunctionWithName:@"main"];
            if (!gsFsFn) {
                fprintf(stderr, "newFunctionWithName FAIL (gs-fs)\n");
                return 1;
            }
            MTLMeshRenderPipelineDescriptor *gsDesc =
                [[MTLMeshRenderPipelineDescriptor alloc] init];
            gsDesc.meshFunction = gsFn;
            gsDesc.fragmentFunction = gsFsFn;
            gsDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            NSError *gsErr = nil;
            id<MTLRenderPipelineState> gsPso =
                [dev newRenderPipelineStateWithMeshDescriptor:gsDesc
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&gsErr];
            if (!gsPso) {
                fprintf(stderr, "GS_MESH_PSO_FAIL: %s\n",
                        gsErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            MTLTextureDescriptor *gsTexDesc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:16
                                                                  height:16
                                                               mipmapped:NO];
            gsTexDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            gsTexDesc.storageMode = MTLStorageModeShared;
            id<MTLTexture> gsRT = [dev newTextureWithDescriptor:gsTexDesc];
            float gsIn[3][MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)] = {
                {-1.0f, -1.0f, 0.0f, 1.0f, 2.0f},
                { 1.0f, -1.0f, 0.0f, 1.0f, 4.0f},
                {-1.0f,  1.0f, 0.0f, 1.0f, 6.0f},
            };
            id<MTLBuffer> gsInput = [dev newBufferWithBytes:gsIn
                                                      length:sizeof gsIn
                                                     options:MTLResourceStorageModeShared];
            const size_t gsStride = MGL_AIR_PER_VERTEX_STRIDE + 16u;
            const size_t gsStrideFloats = gsStride / sizeof(float);
            id<MTLBuffer> gsOutput = [dev newBufferWithLength:
                                                       14 * gsStride
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> gsCount = [dev newBufferWithLength:
                                                      MGL_AIR_GS_COUNTS_RECORD_BYTES
                                                      options:MTLResourceStorageModeShared];
            MGLAIRGSGatherParams gsGatherParams = {};
            gsGatherParams.vertices_per_instance = 3u;
            gsGatherParams.primitives_per_instance = 1u;
            gsGatherParams.stage_in_stride = MGL_AIR_PER_VERTEX_STRIDE;
            gsGatherParams.mesh_flags = MGL_AIR_GS_FLAG_XFB_ACTIVE;
            const uint32_t gsGatherIndices[3] = {0u, 1u, 2u};
            id<MTLBuffer> gsGather = [dev newBufferWithBytes:gsGatherIndices
                                                     length:sizeof gsGatherIndices
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> gsXfb = [dev newBufferWithLength:gsStride
                                                   options:MTLResourceStorageModeShared];
            MGLAIRGSXFBMeta gsXfbMeta = {};
            id<MTLBuffer> gsMeta = [dev newBufferWithBytes:&gsXfbMeta
                                                    length:sizeof gsXfbMeta
                                                   options:MTLResourceStorageModeShared];
            id<MTLBuffer> gsVisibility = [dev newBufferWithLength:4u
                                                          options:MTLResourceStorageModeShared];
            memset(gsOutput.contents, 0, gsOutput.length);
            memset(gsCount.contents, 0, gsCount.length);
            MTLRenderPassDescriptor *gsRpd =
                [MTLRenderPassDescriptor renderPassDescriptor];
            gsRpd.colorAttachments[0].texture = gsRT;
            gsRpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            gsRpd.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
            gsRpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLCommandBuffer> gcb = [cq commandBuffer];
            id<MTLRenderCommandEncoder> genc =
                [gcb renderCommandEncoderWithDescriptor:gsRpd];
            [genc setRenderPipelineState:gsPso];
            [genc setMeshBuffer:gsInput offset:0 atIndex:MGL_AIR_GS_SLOT_INPUT];
            [genc setMeshBuffer:gsOutput offset:0 atIndex:MGL_AIR_GS_SLOT_OUTPUT];
            [genc setMeshBuffer:gsCount offset:0 atIndex:MGL_AIR_GS_SLOT_COUNTS];
            [genc setMeshBuffer:gsGather offset:0 atIndex:MGL_AIR_GS_SLOT_GATHER];
            [genc setMeshBytes:&gsGatherParams length:sizeof gsGatherParams
                       atIndex:MGL_AIR_GS_SLOT_GATHER_PARAMS];
            [genc setMeshBuffer:gsXfb offset:0 atIndex:MGL_AIR_GS_SLOT_XFB];
            [genc setMeshBuffer:gsMeta offset:0 atIndex:MGL_AIR_GS_SLOT_XFB_META];
            [genc setMeshBuffer:gsVisibility offset:0
                        atIndex:MGL_AIR_GS_SLOT_XFB_VIS];
            [genc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
           threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
             threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
            [genc endEncoding];
            [gcb commit];
            [gcb waitUntilCompleted];
            if (gcb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "GS_MESH_DRAW_FAIL: %s\n",
                        gcb.error.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            uint8_t gsPx[4] = {0, 0, 0, 0};
            [gsRT getBytes:gsPx bytesPerRow:16 * 4
                fromRegion:MTLRegionMake2D(2, 13, 1, 1) mipmapLevel:0];
            if (gsPx[2] < 200 || gsPx[3] < 200) {
                fprintf(stderr, "GS_MESH_RASTER_FAIL: px=(%u,%u,%u,%u)\n",
                        gsPx[0], gsPx[1], gsPx[2], gsPx[3]);
                return 1;
            }
            float *gsOut = (float *)gsOutput.contents +
                2 * gsStrideFloats;
            const float expectedX[6] = {-1.0f, 1.0f, -1.0f,
                                        -1.0f, 1.0f, -1.0f};
            const float expectedPoint[6] = {2.0f, 4.0f, 6.0f,
                                            6.0f, 4.0f, 2.0f};
            const float expectedVarying[6] = {1.0f, 2.0f, 3.0f,
                                              3.0f, 2.0f, 1.0f};
            bool gsValuesOK = *(uint32_t *)gsCount.contents == 6u;
            for (size_t vertex = 0; vertex < 6u; vertex++) {
                const float *record = gsOut + vertex * gsStrideFloats;
                gsValuesOK = gsValuesOK &&
                    fabsf(record[0] - expectedX[vertex]) <= 1e-5f &&
                    fabsf(record[4] - expectedPoint[vertex]) <= 1e-5f &&
                    fabsf(record[MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)] -
                          expectedVarying[vertex]) <= 1e-5f;
            }
            if (!gsValuesOK) {
                fprintf(stderr, "GS_VALUE_FAIL: count=%u",
                        *(uint32_t *)gsCount.contents);
                for (size_t vertex = 0; vertex < 6u; vertex++) {
                    const float *record = gsOut + vertex * gsStrideFloats;
                    fprintf(stderr, " p%zu=(%f;%f;%f)", vertex,
                            record[0], record[4],
                            record[MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)]);
                }
                fprintf(stderr, "\n");
                return 1;
            }
            printf("GS_OK\n");
        }

        /* TCS compute kernel: copy two patches of fixed gl_PerVertex records
         * and let the shader's gl_TessLevel* stores land on a factor record
         * the host has already seeded with the patch defaults. */
        {
            unsigned char *tcsBytes = NULL;
            size_t tcsSize = 0;
            if (mglShaderCompileGLSL(kTCS, MGL_STAGE_TESS_CONTROL,
                                     &tcsBytes, &tcsSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "tcs compile FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> tcsLib = loadLibrary(dev, tcsBytes, tcsSize, "tcs");
            mglShaderFree(tcsBytes);
            if (!tcsLib) return 1;
            id<MTLFunction> tcsFn = [tcsLib newFunctionWithName:@"main"];
            if (!tcsFn) {
                fprintf(stderr, "newFunctionWithName FAIL (tcs)\n");
                return 1;
            }
            NSError *tcsErr = nil;
            id<MTLComputePipelineState> tcsPso =
                [dev newComputePipelineStateWithFunction:tcsFn error:&tcsErr];
            if (!tcsPso) {
                fprintf(stderr, "TCS_PSO_FAIL: %s\n",
                        tcsErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }

            float stageIn[6][MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)] = {
                {0.0f, 0.0f, 0.0f, 1.0f},
                {1.0f, 0.0f, 0.0f, 1.0f},
                {0.0f, 1.0f, 0.0f, 1.0f},
                {2.0f, 0.0f, 0.0f, 1.0f},
                {3.0f, 0.0f, 0.0f, 1.0f},
                {2.0f, 1.0f, 0.0f, 1.0f},
            };
            id<MTLBuffer> tcsIn = [dev newBufferWithBytes:stageIn
                                                   length:sizeof stageIn
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> factors = [dev newBufferWithLength:
                2u * MGL_AIR_TESS_FACTOR_RECORD_BYTES
                                                     options:MTLResourceStorageModeShared];
            /* The host owns the patch default levels: GL 4.6 §11.2.2 seeds
             * every record from GL_PATCH_DEFAULT_OUTER_LEVEL /
             * GL_PATCH_DEFAULT_INNER_LEVEL, and the TCS kernel only stores
             * the components the shader actually writes (the codegen skips
             * undef so a silent invocation cannot clobber a peer's store).
             * The renderer pre-fills through mglRenderFillDefaultTessFactorBuffer;
             * this gate deliberately does not link libmgl, so lay the same
             * record down here.  kTCS never writes inner[1], so seeding it
             * with a non-default value proves the host fill survives the
             * kernel instead of decaying to zero. */
            {
                const float outerDefault[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                const float innerDefault[2] = {1.0f, 7.0f};
                uint8_t *record = (uint8_t *)factors.contents;
                for (int patch = 0; patch < 2; patch++) {
                    __fp16 *halfs = (__fp16 *)(record +
                        (size_t)patch * MGL_AIR_TESS_FACTOR_RECORD_BYTES);
                    float *exact = (float *)(record +
                        (size_t)patch * MGL_AIR_TESS_FACTOR_RECORD_BYTES +
                        MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET);
                    for (int i = 0; i < 4; i++) {
                        halfs[i] = (__fp16)outerDefault[i];
                        exact[i] = outerDefault[i];
                    }
                    for (int i = 0; i < 2; i++) {
                        halfs[4 + i] = (__fp16)innerDefault[i];
                        exact[4 + i] = innerDefault[i];
                    }
                }
            }
            id<MTLBuffer> patchOut = [dev newBufferWithLength:32
                                                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> stageOut = [dev newBufferWithLength:sizeof stageIn
                                                      options:MTLResourceStorageModeShared];
            const uint32_t indirectParams[2] = {3u, 1u};
            id<MTLBuffer> indirect = [dev newBufferWithBytes:indirectParams
                                                     length:sizeof indirectParams
                                                    options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> tcb = [cq commandBuffer];
            id<MTLComputeCommandEncoder> tenc = [tcb computeCommandEncoder];
            [tenc setComputePipelineState:tcsPso];
            [tenc setBuffer:tcsIn offset:0 atIndex:24];
            [tenc setBuffer:factors offset:0 atIndex:26];
            [tenc setBuffer:patchOut offset:0 atIndex:27];
            [tenc setBuffer:stageOut offset:0 atIndex:28];
            [tenc setBuffer:indirect offset:0 atIndex:29];
            [tenc dispatchThreadgroups:MTLSizeMake(2, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
            [tenc endEncoding];
            [tcb commit];
            [tcb waitUntilCompleted];
            if (tcb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "TCS_DISPATCH_FAIL: %s\n",
                        tcb.error.localizedDescription.UTF8String ?: "?");
                return 1;
            }

            float *tcsOut = (float *)stageOut.contents;
            for (int vertex = 0; vertex < 6; vertex++) {
                for (int lane = 0; lane < 4; lane++) {
                    if (fabsf(tcsOut[vertex *
                                      (MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)) + lane] -
                              stageIn[vertex][lane]) > 1e-6f) {
                        fprintf(stderr,
                                "TCS_STAGE_OUT_FAIL: vertex=%d lane=%d got=%f expected=%f\n",
                                vertex, lane,
                                tcsOut[vertex *
                                       (MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)) + lane],
                                stageIn[vertex][lane]);
                        return 1;
                    }
                }
            }
            /* Six half factors at the start of each 36-byte factor record:
             * outer[0..3] then inner[0..1].  kTCS writes outer[3] =
             * gl_PatchVerticesIn + gl_PrimitiveID (3 + patch) and inner[0];
             * outer[0..2] are 1.0 and inner[1] keeps the host default (7). */
            const uint16_t expectedHalf[2][6] = {
                {0x3c00u, 0x3c00u, 0x3c00u, 0x4200u, 0x3c00u, 0x4700u},
                {0x3c00u, 0x3c00u, 0x3c00u, 0x4400u, 0x3c00u, 0x4700u},
            };
            for (int patch = 0; patch < 2; patch++) {
                const uint16_t *halfFactors = (const uint16_t *)(
                    (const uint8_t *)factors.contents +
                    (size_t)patch * MGL_AIR_TESS_FACTOR_RECORD_BYTES);
                for (int i = 0; i < 6; i++) {
                    if (halfFactors[i] != expectedHalf[patch][i]) {
                        fprintf(stderr,
                                "TCS_FACTOR_FAIL: patch=%d factor=%d bits=0x%04x\n",
                                patch, i, halfFactors[i]);
                        return 1;
                    }
                }
            }
            /* The exact float32 copy trails the halves and is what TES reads
             * as gl_TessLevel* (a half round-trip misses the CTS 1e-5
             * epsilon).  It must carry the same values, unwritten ones
             * included. */
            for (int patch = 0; patch < 2; patch++) {
                const float *exact = (const float *)(
                    (const uint8_t *)factors.contents +
                    (size_t)patch * MGL_AIR_TESS_FACTOR_RECORD_BYTES +
                    MGL_AIR_TESS_FACTOR_EXACT_FLOAT_OFFSET);
                const float expectedExact[6] = {
                    1.0f, 1.0f, 1.0f, patch == 0 ? 3.0f : 4.0f, 1.0f, 7.0f};
                for (int i = 0; i < 6; i++) {
                    if (fabsf(exact[i] - expectedExact[i]) > 1e-6f) {
                        fprintf(stderr,
                                "TCS_EXACT_FACTOR_FAIL: patch=%d factor=%d "
                                "got=%f expected=%f\n",
                                patch, i, exact[i], expectedExact[i]);
                        return 1;
                    }
                }
            }
            printf("TCS_OK\n");
        }

        /* Native post-tessellation AIR vertex: loading the function must
         * expose the triangle patch ABI and its fixed control-point count. */
        {
            unsigned char *tesBytes = NULL;
            size_t tesSize = 0;
            if (mglShaderCompileGLSL(kTES, MGL_STAGE_TESS_EVALUATION,
                                     &tesBytes, &tesSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "tes compile FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> tesLib = loadLibrary(dev, tesBytes, tesSize, "tes");
            mglShaderFree(tesBytes);
            if (!tesLib) return 1;
            id<MTLFunction> tesFn = [tesLib newFunctionWithName:@"main"];
            if (!tesFn) {
                fprintf(stderr, "newFunctionWithName FAIL (tes)\n");
                return 1;
            }
            /* The metallib TESS tag carries 4*controlPointCount + patchKind;
             * without a TCS the GL default patch size (3) is encoded. */
            if (tesFn.patchType != MTLPatchTypeTriangle ||
                tesFn.patchControlPointCount != 3u) {
                fprintf(stderr,
                        "TES_ABI_FAIL: patchType=%lu controlPoints=%lu\n",
                        (unsigned long)tesFn.patchType,
                        (unsigned long)tesFn.patchControlPointCount);
                return 1;
            }

            unsigned char *tesFsBytes = NULL;
            size_t tesFsSize = 0;
            if (mglShaderCompileGLSL(kTESFS, MGL_STAGE_FRAGMENT,
                                     &tesFsBytes, &tesFsSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "tes fragment compile FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> tesFsLib =
                loadLibrary(dev, tesFsBytes, tesFsSize, "tes-fragment");
            mglShaderFree(tesFsBytes);
            if (!tesFsLib) return 1;
            id<MTLFunction> tesFsFn = [tesFsLib newFunctionWithName:@"main"];

            MTLRenderPipelineDescriptor *tesPd =
                [MTLRenderPipelineDescriptor new];
            tesPd.vertexFunction = tesFn;
            tesPd.fragmentFunction = tesFsFn;
            tesPd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            tesPd.tessellationPartitionMode = MTLTessellationPartitionModeInteger;
            tesPd.maxTessellationFactor = 16;
            tesPd.tessellationFactorScaleEnabled = NO;
            tesPd.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
            tesPd.tessellationControlPointIndexType =
                MTLTessellationControlPointIndexTypeNone;
            tesPd.tessellationFactorStepFunction =
                MTLTessellationFactorStepFunctionConstant;
            tesPd.tessellationOutputWindingOrder = MTLWindingClockwise;
            MTLVertexDescriptor *tesVd = [MTLVertexDescriptor new];
            tesVd.attributes[0].format = MTLVertexFormatFloat4;
            tesVd.attributes[0].offset = 0;
            tesVd.attributes[0].bufferIndex = 0;
            tesVd.attributes[2].format = MTLVertexFormatFloat2;
            tesVd.attributes[2].offset =
                MGL_AIR_PER_VERTEX_STRIDE + 16;
            tesVd.attributes[2].bufferIndex = 0;
            tesVd.layouts[0].stride = MGL_AIR_PER_VERTEX_STRIDE + 32;
            tesVd.layouts[0].stepFunction =
                MTLVertexStepFunctionPerPatchControlPoint;
            tesPd.vertexDescriptor = tesVd;
            NSError *tesPsoErr = nil;
            id<MTLRenderPipelineState> tesPso =
                [dev newRenderPipelineStateWithDescriptor:tesPd
                                                    error:&tesPsoErr];
            if (!tesPso) {
                fprintf(stderr, "TES_PSO_FAIL: %s\n",
                        tesPsoErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }

            float controlPoints[3][(MGL_AIR_PER_VERTEX_STRIDE + 32) / sizeof(float)] = {{0}};
            controlPoints[0][0] = -1.0f;
            controlPoints[0][1] = -1.0f;
            controlPoints[0][3] = 1.0f;
            controlPoints[1][0] = 1.0f;
            controlPoints[1][1] = -1.0f;
            controlPoints[1][3] = 1.0f;
            controlPoints[1][(MGL_AIR_PER_VERTEX_STRIDE + 16) / sizeof(float)] = 0.25f;
            controlPoints[1][(MGL_AIR_PER_VERTEX_STRIDE + 16) / sizeof(float) + 1] = 0.5f;
            controlPoints[2][0] = -1.0f;
            controlPoints[2][1] = 1.0f;
            controlPoints[2][3] = 1.0f;
            const uint16_t triangleFactors[4] = {
                0x3c00u, 0x3c00u, 0x3c00u, 0x3c00u,
            };
            id<MTLBuffer> cpBuf = [dev newBufferWithBytes:controlPoints
                                                   length:sizeof controlPoints
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> tfBuf = [dev newBufferWithBytes:triangleFactors
                                                   length:sizeof triangleFactors
                                                  options:MTLResourceStorageModeShared];
            MTLTextureDescriptor *tesTd = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                             width:16 height:16 mipmapped:NO];
            tesTd.storageMode = MTLStorageModeShared;
            tesTd.usage = MTLTextureUsageRenderTarget;
            id<MTLTexture> tesTarget = [dev newTextureWithDescriptor:tesTd];
            MTLRenderPassDescriptor *tesRp = [MTLRenderPassDescriptor
                renderPassDescriptor];
            tesRp.colorAttachments[0].texture = tesTarget;
            tesRp.colorAttachments[0].loadAction = MTLLoadActionClear;
            tesRp.colorAttachments[0].storeAction = MTLStoreActionStore;
            tesRp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
            id<MTLCommandBuffer> tesCb = [cq commandBuffer];
            id<MTLRenderCommandEncoder> tesEnc =
                [tesCb renderCommandEncoderWithDescriptor:tesRp];
            [tesEnc setRenderPipelineState:tesPso];
            [tesEnc setVertexBuffer:cpBuf offset:0 atIndex:0];
            [tesEnc setVertexBuffer:cpBuf offset:0 atIndex:30];
            const uint32_t patchInfo[2] = {3u, 3u};
            [tesEnc setVertexBytes:patchInfo length:sizeof(patchInfo) atIndex:28];
            [tesEnc setTessellationFactorBuffer:tfBuf
                                         offset:0
                                 instanceStride:0];
            [tesEnc drawPatches:3
                     patchStart:0
                     patchCount:1
               patchIndexBuffer:nil
         patchIndexBufferOffset:0
                  instanceCount:1
                   baseInstance:0];
            [tesEnc endEncoding];
            [tesCb commit];
            [tesCb waitUntilCompleted];
            if (tesCb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "TES_DRAW_FAIL: %s\n",
                        tesCb.error.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            uint8_t tesPixels[16 * 16 * 4] = {0};
            [tesTarget getBytes:tesPixels
                    bytesPerRow:16 * 4
                     fromRegion:MTLRegionMake2D(0, 0, 16, 16)
                    mipmapLevel:0];
            bool sawRed = false;
            for (size_t i = 0; i < sizeof tesPixels; i += 4) {
                if (tesPixels[i] != 0) { sawRed = true; break; }
            }
            if (!sawRed) {
                fprintf(stderr, "TES_DRAW_FAIL: render target stayed clear\n");
                return 1;
            }
            printf("TES_OK\n");
        }

        /* Runtime-array `.length()` in fixed compute ABIs: the size table is
         * bound at slot 23 while GS/TES gather params remain at slot 25. */
        {
            unsigned char *runtimeGSBytes = NULL;
            size_t runtimeGSSize = 0;
            if (mglShaderCompileGLSL(kGSRuntimeLength, MGL_STAGE_GEOMETRY,
                                     &runtimeGSBytes, &runtimeGSSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "GS_RUNTIME_LENGTH_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> runtimeGSLib = loadLibrary(
                dev, runtimeGSBytes, runtimeGSSize, "gs-runtime-length");
            mglShaderFree(runtimeGSBytes);
            if (!runtimeGSLib) return 1;
            id<MTLFunction> runtimeGSFn =
                [runtimeGSLib newFunctionWithName:@"main"];
            if (!runtimeGSFn || runtimeGSFn.functionType != MTLFunctionTypeMesh) {
                fprintf(stderr, "GS_RUNTIME_LENGTH_FN_TYPE_FAIL\n");
                return 1;
            }
            static const char *kRTDummyFS =
                "#version 450 core\n"
                "layout(location = 0) out vec4 c;\n"
                "void main() { c = vec4(1.0); }\n";
            unsigned char *rtFsBytes = NULL;
            size_t rtFsSize = 0;
            if (mglShaderCompileGLSL(kRTDummyFS, MGL_STAGE_FRAGMENT,
                                     &rtFsBytes, &rtFsSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "GS_RUNTIME_LENGTH_FS_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> rtFsLib = loadLibrary(dev, rtFsBytes, rtFsSize, "gs-rt-fs");
            mglShaderFree(rtFsBytes);
            if (!rtFsLib) return 1;
            id<MTLFunction> rtFsFn = [rtFsLib newFunctionWithName:@"main"];
            MTLMeshRenderPipelineDescriptor *rtDesc =
                [[MTLMeshRenderPipelineDescriptor alloc] init];
            rtDesc.meshFunction = runtimeGSFn;
            rtDesc.fragmentFunction = rtFsFn;
            rtDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            NSError *runtimeGSErr = nil;
            id<MTLRenderPipelineState> runtimeGSPSO =
                [dev newRenderPipelineStateWithMeshDescriptor:rtDesc
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&runtimeGSErr];
            if (!runtimeGSPSO) {
                fprintf(stderr, "GS_RUNTIME_LENGTH_PSO_FAIL: %s\n",
                        runtimeGSErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }

            const uint32_t visibleBytes = 4u + 7u * 4u;
            id<MTLBuffer> runtimeData = [dev newBufferWithLength:visibleBytes
                options:MTLResourceStorageModeShared];
            memset(runtimeData.contents, 0, runtimeData.length);
            uint32_t sizeConstants[kMGLMaxMetalUserBufferCount] = {0};
            sizeConstants[0] = visibleBytes;
            id<MTLBuffer> sizeTable = [dev newBufferWithBytes:sizeConstants
                length:sizeof sizeConstants options:MTLResourceStorageModeShared];

            float inputRecord[MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)] = {
                0.0f, 0.0f, 0.0f, 1.0f,
            };
            id<MTLBuffer> input = [dev newBufferWithBytes:inputRecord
                length:sizeof inputRecord options:MTLResourceStorageModeShared];
            id<MTLBuffer> output = [dev newBufferWithLength:
                3u * MGL_AIR_PER_VERTEX_STRIDE
                options:MTLResourceStorageModeShared];
            id<MTLBuffer> counts = [dev newBufferWithLength:
                MGL_AIR_GS_COUNTS_RECORD_BYTES
                options:MTLResourceStorageModeShared];
            const uint32_t gatherIndex = 0u;
            id<MTLBuffer> gather = [dev newBufferWithBytes:&gatherIndex
                length:sizeof gatherIndex options:MTLResourceStorageModeShared];
            MGLAIRGSGatherParams gatherParams = {};
            gatherParams.vertices_per_instance = 1u;
            gatherParams.primitives_per_instance = 1u;
            gatherParams.mesh_flags = MGL_AIR_GS_FLAG_RASTER_DISCARD;
            id<MTLBuffer> xfb = [dev newBufferWithLength:MGL_AIR_PER_VERTEX_STRIDE
                options:MTLResourceStorageModeShared];
            MGLAIRGSXFBMeta xfbMeta = {};
            id<MTLBuffer> meta = [dev newBufferWithBytes:&xfbMeta
                length:sizeof xfbMeta options:MTLResourceStorageModeShared];
            id<MTLBuffer> vis = [dev newBufferWithLength:16u
                options:MTLResourceStorageModeShared];
            memset(output.contents, 0, output.length);
            memset(counts.contents, 0, counts.length);

            MTLTextureDescriptor *rtTexDesc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:4
                                                                  height:4
                                                               mipmapped:NO];
            rtTexDesc.usage = MTLTextureUsageRenderTarget;
            rtTexDesc.storageMode = MTLStorageModePrivate;
            id<MTLTexture> rtTex = [dev newTextureWithDescriptor:rtTexDesc];
            MTLRenderPassDescriptor *rtRpd =
                [MTLRenderPassDescriptor renderPassDescriptor];
            rtRpd.colorAttachments[0].texture = rtTex;
            rtRpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rtRpd.colorAttachments[0].storeAction = MTLStoreActionDontCare;

            id<MTLCommandBuffer> runtimeGSCB = [cq commandBuffer];
            id<MTLRenderCommandEncoder> runtimeGSEnc =
                [runtimeGSCB renderCommandEncoderWithDescriptor:rtRpd];
            [runtimeGSEnc setRenderPipelineState:runtimeGSPSO];
            [runtimeGSEnc setMeshBuffer:runtimeData offset:0 atIndex:0];
            [runtimeGSEnc setMeshBuffer:sizeTable offset:0
                                atIndex:MGL_COMPUTE_ABI_RUNTIME_ARRAY_SIZE_BUFFER_INDEX];
            [runtimeGSEnc setMeshBuffer:input offset:0 atIndex:MGL_AIR_GS_SLOT_INPUT];
            [runtimeGSEnc setMeshBuffer:output offset:0 atIndex:MGL_AIR_GS_SLOT_OUTPUT];
            [runtimeGSEnc setMeshBuffer:counts offset:0 atIndex:MGL_AIR_GS_SLOT_COUNTS];
            [runtimeGSEnc setMeshBuffer:gather offset:0 atIndex:MGL_AIR_GS_SLOT_GATHER];
            [runtimeGSEnc setMeshBytes:&gatherParams length:sizeof gatherParams
                               atIndex:MGL_AIR_GS_SLOT_GATHER_PARAMS];
            [runtimeGSEnc setMeshBuffer:xfb offset:0 atIndex:MGL_AIR_GS_SLOT_XFB];
            [runtimeGSEnc setMeshBuffer:meta offset:0 atIndex:MGL_AIR_GS_SLOT_XFB_META];
            [runtimeGSEnc setMeshBuffer:vis offset:0 atIndex:MGL_AIR_GS_SLOT_XFB_VIS];
            [runtimeGSEnc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
                   threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                     threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
            [runtimeGSEnc endEncoding];
            [runtimeGSCB commit];
            [runtimeGSCB waitUntilCompleted];
            if (runtimeGSCB.status == MTLCommandBufferStatusError ||
                ((uint32_t *)runtimeData.contents)[0] != 7u) {
                fprintf(stderr,
                        "GS_RUNTIME_LENGTH_VALUE_FAIL: got=%u status=%lu error=%s\n",
                        ((uint32_t *)runtimeData.contents)[0],
                        (unsigned long)runtimeGSCB.status,
                        runtimeGSCB.error.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("GS_RUNTIME_LENGTH_OK\n");
        }

        {
            unsigned char *runtimeTESBytes = NULL;
            size_t runtimeTESSize = 0;
            if (mglShaderCompileGLSL(kTESComputeRuntimeLength,
                                     MGL_STAGE_TESS_EVALUATION,
                                     &runtimeTESBytes, &runtimeTESSize,
                                     err, sizeof err) != 0) {
                fprintf(stderr, "TES_RUNTIME_LENGTH_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> runtimeTESLib = loadLibrary(
                dev, runtimeTESBytes, runtimeTESSize, "tes-runtime-length");
            mglShaderFree(runtimeTESBytes);
            if (!runtimeTESLib) return 1;
            id<MTLFunction> runtimeTESFn =
                [runtimeTESLib newFunctionWithName:@"main"];
            NSError *runtimeTESErr = nil;
            id<MTLComputePipelineState> runtimeTESPSO =
                [dev newComputePipelineStateWithFunction:runtimeTESFn
                                                   error:&runtimeTESErr];
            if (!runtimeTESPSO) {
                fprintf(stderr, "TES_RUNTIME_LENGTH_PSO_FAIL: %s\n",
                        runtimeTESErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }

            const uint32_t visibleBytes = 4u + 7u * 4u;
            id<MTLBuffer> runtimeData = [dev newBufferWithLength:visibleBytes
                options:MTLResourceStorageModeShared];
            memset(runtimeData.contents, 0, runtimeData.length);
            uint32_t sizeConstants[kMGLMaxMetalUserBufferCount] = {0};
            sizeConstants[0] = visibleBytes;
            id<MTLBuffer> sizeTable = [dev newBufferWithBytes:sizeConstants
                length:sizeof sizeConstants options:MTLResourceStorageModeShared];
            float stageIn[MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)] = {
                0.0f, 0.0f, 0.0f, 1.0f,
            };
            id<MTLBuffer> stageInBuffer = [dev newBufferWithBytes:stageIn
                length:sizeof stageIn options:MTLResourceStorageModeShared];
            const uint16_t factorsWords[6] = {
                0x3c00u, 0x3c00u, 0x3c00u, 0x3c00u, 0x3c00u, 0x3c00u,
            };
            id<MTLBuffer> factors = [dev newBufferWithBytes:factorsWords
                length:sizeof factorsWords options:MTLResourceStorageModeShared];
            id<MTLBuffer> patchInputs = [dev newBufferWithLength:16u
                options:MTLResourceStorageModeShared];
            id<MTLBuffer> stageOut = [dev newBufferWithLength:MGL_AIR_PER_VERTEX_STRIDE
                options:MTLResourceStorageModeShared];
            const uint32_t contract[4] = {0u, 1u, 1u, 0u};
            const uint32_t gatherIndex = 0u;
            id<MTLBuffer> gather = [dev newBufferWithBytes:&gatherIndex
                length:sizeof gatherIndex options:MTLResourceStorageModeShared];
            const uint32_t gatherParams[5] = {1u, 0u, 0u, 0u, 0u};
            id<MTLBuffer> xfb = [dev newBufferWithLength:MGL_AIR_PER_VERTEX_STRIDE
                options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> runtimeTESCB = [cq commandBuffer];
            id<MTLComputeCommandEncoder> runtimeTESEnc =
                [runtimeTESCB computeCommandEncoder];
            [runtimeTESEnc setComputePipelineState:runtimeTESPSO];
            /* TES user buffers start at slot 1; slot 0 is reserved by the
             * existing native-TES resource ABI (see AIR reflector). */
            [runtimeTESEnc setBuffer:runtimeData offset:0 atIndex:1];
            [runtimeTESEnc setBuffer:sizeTable offset:0
                              atIndex:MGL_COMPUTE_ABI_RUNTIME_ARRAY_SIZE_BUFFER_INDEX];
            [runtimeTESEnc setBuffer:stageInBuffer offset:0
                              atIndex:MGL_AIR_TESS_SLOT_TCS_STAGE_IN];
            [runtimeTESEnc setBuffer:factors offset:0
                              atIndex:MGL_AIR_TESS_SLOT_TESS_FACTOR];
            [runtimeTESEnc setBuffer:patchInputs offset:0
                              atIndex:MGL_AIR_TESS_SLOT_PATCH_OUT];
            [runtimeTESEnc setBuffer:stageOut offset:0
                              atIndex:MGL_AIR_TESS_SLOT_TCS_OUTPUT];
            [runtimeTESEnc setBytes:contract length:sizeof contract
                            atIndex:MGL_AIR_TESS_SLOT_INDIRECT];
            [runtimeTESEnc setBuffer:gather offset:0
                              atIndex:MGL_AIR_TESS_SLOT_GATHER_INDEX];
            [runtimeTESEnc setBytes:gatherParams length:sizeof gatherParams
                            atIndex:MGL_AIR_TESS_SLOT_GATHER_PARAMS];
            [runtimeTESEnc setBuffer:xfb offset:0
                              atIndex:MGL_AIR_TESS_SLOT_XFB_OUT];
            [runtimeTESEnc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [runtimeTESEnc endEncoding];
            [runtimeTESCB commit];
            [runtimeTESCB waitUntilCompleted];
            if (runtimeTESCB.status == MTLCommandBufferStatusError ||
                ((uint32_t *)runtimeData.contents)[0] != 7u) {
                fprintf(stderr,
                        "TES_RUNTIME_LENGTH_VALUE_FAIL: got=%u status=%lu error=%s\n",
                        ((uint32_t *)runtimeData.contents)[0],
                        (unsigned long)runtimeTESCB.status,
                        runtimeTESCB.error.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            printf("TES_RUNTIME_LENGTH_OK\n");
        }

        /* XFB capture variant: vertex outputs (position + varyings) go
         * into a device buffer at index 29, indexed by gl_VertexID.
         * Render 3 vertices with an identity MVP and verify the captured
         * record of vertex 1. */
        {
            static const char *kVSX =
                "#version 460 core\n"
                "uniform mat4 mvp;\n"
                "in vec3 inPos;\n"
                "out vec2 vUV;\n"
                "void main() {\n"
                "    gl_Position = mvp * vec4(inPos, 1.0);\n"
                "    gl_Position.y += float(gl_VertexID);\n"
                "    vUV = inPos.xy;\n"
                "}\n";
            unsigned char *xBytes = NULL;
            size_t xSize = 0;
            if (mglShaderCompileGLSLCapture(kVSX, nullptr, &xBytes, &xSize,
                                            err, sizeof err) != 0) {
                fprintf(stderr, "capture compile FAIL: %s\n", err);
                return 1;
            }
            id<MTLLibrary> xLib = loadLibrary(dev, xBytes, xSize, "xfb");
            mglShaderFree(xBytes);
            if (!xLib) return 1;
            id<MTLFunction> xFn = [xLib newFunctionWithName:@"main"];
            if (!xFn) {
                fprintf(stderr, "newFunctionWithName FAIL (capture)\n");
                return 1;
            }
            MTLRenderPipelineDescriptor *xpd = [MTLRenderPipelineDescriptor new];
            xpd.vertexFunction = xFn;
            xpd.rasterizationEnabled = NO;
            xpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            MTLVertexDescriptor *xvd = [MTLVertexDescriptor new];
            xvd.attributes[0].format = MTLVertexFormatFloat3;
            xvd.attributes[0].offset = 0;
            xvd.attributes[0].bufferIndex = 16;
            xvd.layouts[16].stride = 12;
            xpd.vertexDescriptor = xvd;
            NSError *xerr = nil;
            id<MTLRenderPipelineState> xpso =
                [dev newRenderPipelineStateWithDescriptor:xpd error:&xerr];
            if (!xpso) {
                fprintf(stderr, "XFB_PSO_FAIL: %s\n",
                        xerr.localizedDescription.UTF8String ?: "?");
                NSDictionary *ui = xerr.userInfo;
                for (NSString *k in ui) {
                    fprintf(stderr, "  XFB userInfo[%s] = %s\n",
                            k.UTF8String,
                            [ui[k] description].UTF8String ?: "?");
                }
                return 1;
            }
            /* Identity MVP. */
            id<MTLBuffer> mvpBuf = [dev newBufferWithLength:64
                                                    options:MTLResourceStorageModeShared];
            float *m = (float *)mvpBuf.contents;
            for (int i = 0; i < 16; i++) m[i] = 0.0f;
            m[0] = m[5] = m[10] = m[15] = 1.0f;
            /* 3 vertices: (0,0,0) (1,0,0) (0,1,0). */
            float verts[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
            id<MTLBuffer> vbuf = [dev newBufferWithBytes:verts length:36
                                                 options:MTLResourceStorageModeShared];
            /* One record per vertex: the canonical per-vertex record
             * (MGL_AIR_PER_VERTEX_STRIDE bytes, position first) followed by
             * one 16-byte slot per varying location, vUV at location 0. */
            const size_t xfbStride = MGL_AIR_PER_VERTEX_STRIDE + 16u;
            id<MTLBuffer> capBuf = [dev newBufferWithLength:3 * xfbStride
                                                    options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> xcb = [cq commandBuffer];
            MTLRenderPassDescriptor *xrp =
                [MTLRenderPassDescriptor renderPassDescriptor];
            xrp.colorAttachments[0].texture = tex;
            xrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            xrp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
            id<MTLRenderCommandEncoder> xenc =
                [xcb renderCommandEncoderWithDescriptor:xrp];
            [xenc setRenderPipelineState:xpso];
            [xenc setVertexBuffer:capBuf offset:0 atIndex:29];
            [xenc setVertexBuffer:mvpBuf offset:0 atIndex:0];
            [xenc setVertexBuffer:vbuf offset:0 atIndex:16];
            [xenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [xenc endEncoding];
            [xcb commit];
            [xcb waitUntilCompleted];
            const float *rec1 =
                (const float *)((const char *)capBuf.contents + xfbStride);
            const float *uv1 =
                (const float *)((const char *)rec1 + MGL_AIR_PER_VERTEX_STRIDE);
            /* Vertex 1 holds the raw shader-written clip position (z=0 for
             * the identity-MVP triangle); the Metal [0,1] depth remap is
             * applied where records feed rasterization, not here. */
            if (fabsf(rec1[0] - 1.0f) > 1e-4f || fabsf(rec1[1] - 1.0f) > 1e-4f ||
                fabsf(rec1[2] - 0.0f) > 1e-4f || fabsf(rec1[3] - 1.0f) > 1e-4f ||
                fabsf(uv1[0] - 1.0f) > 1e-4f || fabsf(uv1[1]) > 1e-4f) {
                fprintf(stderr, "XFB_VALUE_FAIL: pos=(%f,%f,%f,%f) uv=(%f,%f)\n",
                        rec1[0], rec1[1], rec1[2], rec1[3], uv1[0], uv1[1]);
                return 1;
            }
            printf("XFB_OK\n");
        }

        /* General GLSL 4.60 Mesh GS GPU execution: while-loop, helper function
         * calling EmitVertex(), early return on invocation 0, UBO + SSBO,
         * invocations = 2, gl_Layer, gl_ViewportIndex, gl_PrimitiveID. */
        {
            static const char *kGeneralMeshGS =
                "#version 460 core\n"
                "layout(points, invocations = 2) in;\n"
                "layout(triangle_strip, max_vertices = 3) out;\n"
                "layout(std140, binding = 0) uniform Params { vec4 tint; };\n"
                "layout(std430, binding = 1) buffer Log { uint hits[2]; };\n"
                "layout(location = 0) out vec4 vColor;\n"
                "void emitTriVert(vec2 xy, vec4 col) {\n"
                "    gl_Position = vec4(xy, 0.0, 1.0);\n"
                "    gl_Layer = 0;\n"
                "    gl_ViewportIndex = 0;\n"
                "    gl_PrimitiveID = gl_PrimitiveIDIn + gl_InvocationID;\n"
                "    vColor = col;\n"
                "    EmitVertex();\n"
                "}\n"
                "void main() {\n"
                "    if (gl_InvocationID == 0) {\n"
                "        hits[0] = 42u;\n"
                "        return;\n"
                "    }\n"
                "    hits[1] = 99u;\n"
                "    int k = 0;\n"
                "    while (k < 3) {\n"
                "        vec2 p = (k == 0) ? vec2(-1.0, -1.0)\n"
                "               : (k == 1) ? vec2( 3.0, -1.0)\n"
                "                          : vec2(-1.0,  3.0);\n"
                "        emitTriVert(p, tint);\n"
                "        k++;\n"
                "    }\n"
                "    EndPrimitive();\n"
                "}\n";
            static const char *kGeneralMeshFS =
                "#version 460 core\n"
                "layout(location = 0) in vec4 vColor;\n"
                "layout(location = 0) out vec4 fragColor;\n"
                "void main() { fragColor = vColor; }\n";
            unsigned char *gmBytes = NULL, *gmFsBytes = NULL;
            size_t gmSize = 0, gmFsSize = 0;
            if (mglShaderCompileGLSL(kGeneralMeshGS, MGL_STAGE_GEOMETRY,
                                     &gmBytes, &gmSize, err, sizeof err) != 0) {
                fprintf(stderr, "GENERAL_MESH_GS_COMPILE_FAIL: %s\n", err);
                return 1;
            }
            if (mglShaderCompileGLSL(kGeneralMeshFS, MGL_STAGE_FRAGMENT,
                                     &gmFsBytes, &gmFsSize, err, sizeof err) != 0) {
                fprintf(stderr, "GENERAL_MESH_FS_COMPILE_FAIL: %s\n", err);
                mglShaderFree(gmBytes);
                return 1;
            }
            id<MTLLibrary> gmLib = loadLibrary(dev, gmBytes, gmSize, "gen-mesh-gs");
            id<MTLLibrary> gmFsLib = loadLibrary(dev, gmFsBytes, gmFsSize, "gen-mesh-fs");
            mglShaderFree(gmBytes);
            mglShaderFree(gmFsBytes);
            if (!gmLib || !gmFsLib) return 1;
            id<MTLFunction> gmFn = [gmLib newFunctionWithName:@"main"];
            id<MTLFunction> gmFsFn = [gmFsLib newFunctionWithName:@"main"];
            if (!gmFn || !gmFsFn || gmFn.functionType != MTLFunctionTypeMesh) {
                fprintf(stderr, "GENERAL_MESH_GS_FN_FAIL\n");
                return 1;
            }
            MTLMeshRenderPipelineDescriptor *gmDesc =
                [[MTLMeshRenderPipelineDescriptor alloc] init];
            gmDesc.meshFunction = gmFn;
            gmDesc.fragmentFunction = gmFsFn;
            gmDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            NSError *gmErr = nil;
            id<MTLRenderPipelineState> gmPso =
                [dev newRenderPipelineStateWithMeshDescriptor:gmDesc
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&gmErr];
            if (!gmPso) {
                fprintf(stderr, "GENERAL_MESH_GS_PSO_FAIL: %s\n",
                        gmErr.localizedDescription.UTF8String ?: "?");
                return 1;
            }
            MTLTextureDescriptor *gmTexDesc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:8
                                                                  height:8
                                                               mipmapped:NO];
            gmTexDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            gmTexDesc.storageMode = MTLStorageModeShared;
            id<MTLTexture> gmRT = [dev newTextureWithDescriptor:gmTexDesc];
            float uboTint[4] = {0.25f, 0.75f, 0.5f, 1.0f};
            id<MTLBuffer> uboBuf = [dev newBufferWithBytes:uboTint length:sizeof uboTint
                                                   options:MTLResourceStorageModeShared];
            uint32_t ssboInit[2] = {0u, 0u};
            id<MTLBuffer> ssboBuf = [dev newBufferWithBytes:ssboInit length:sizeof ssboInit
                                                    options:MTLResourceStorageModeShared];
            float gmIn[MGL_AIR_PER_VERTEX_STRIDE / sizeof(float)] = {0.0f, 0.0f, 0.0f, 1.0f};
            id<MTLBuffer> gmInBuf = [dev newBufferWithBytes:gmIn length:sizeof gmIn
                                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> gmDummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            memset(gmDummy.contents, 0, 64);
            const uint32_t gmGatherIdx = 0u;
            id<MTLBuffer> gmGather = [dev newBufferWithBytes:&gmGatherIdx length:4
                                                     options:MTLResourceStorageModeShared];
            MGLAIRGSGatherParams gmParams = {};
            gmParams.vertices_per_instance = 1u;
            gmParams.primitives_per_instance = 1u;
            gmParams.stage_in_stride = MGL_AIR_PER_VERTEX_STRIDE;
            MTLRenderPassDescriptor *gmRpd = [MTLRenderPassDescriptor renderPassDescriptor];
            gmRpd.colorAttachments[0].texture = gmRT;
            gmRpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            gmRpd.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
            gmRpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLCommandBuffer> gmCB = [cq commandBuffer];
            id<MTLRenderCommandEncoder> gmEnc = [gmCB renderCommandEncoderWithDescriptor:gmRpd];
            [gmEnc setRenderPipelineState:gmPso];
            [gmEnc setMeshBuffer:ssboBuf offset:0 atIndex:0];
            [gmEnc setMeshBuffer:uboBuf offset:0 atIndex:1];
            [gmEnc setMeshBuffer:gmInBuf offset:0 atIndex:MGL_AIR_GS_SLOT_INPUT];
            [gmEnc setMeshBuffer:gmDummy offset:0 atIndex:MGL_AIR_GS_SLOT_OUTPUT];
            [gmEnc setMeshBuffer:gmDummy offset:0 atIndex:MGL_AIR_GS_SLOT_COUNTS];
            [gmEnc setMeshBuffer:gmGather offset:0 atIndex:MGL_AIR_GS_SLOT_GATHER];
            [gmEnc setMeshBytes:&gmParams length:sizeof gmParams
                        atIndex:MGL_AIR_GS_SLOT_GATHER_PARAMS];
            [gmEnc setMeshBuffer:gmDummy offset:0 atIndex:MGL_AIR_GS_SLOT_XFB];
            [gmEnc setMeshBuffer:gmDummy offset:0 atIndex:MGL_AIR_GS_SLOT_XFB_META];
            [gmEnc setMeshBuffer:gmDummy offset:0 atIndex:MGL_AIR_GS_SLOT_XFB_VIS];
            [gmEnc drawMeshThreadgroups:MTLSizeMake(1, 2, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
            [gmEnc endEncoding];
            [gmCB commit];
            [gmCB waitUntilCompleted];
            const uint32_t *hits = (const uint32_t *)ssboBuf.contents;
            uint8_t gmPx[4] = {0, 0, 0, 0};
            [gmRT getBytes:gmPx bytesPerRow:8 * 4
                fromRegion:MTLRegionMake2D(4, 4, 1, 1) mipmapLevel:0];
            if (gmCB.status == MTLCommandBufferStatusError ||
                hits[0] != 42u || hits[1] != 99u ||
                abs((int)gmPx[0] - 64) > 2 || abs((int)gmPx[1] - 191) > 2 ||
                abs((int)gmPx[2] - 128) > 2 || gmPx[3] < 250) {
                fprintf(stderr,
                        "GENERAL_MESH_GS_VALUE_FAIL: status=%lu hits=(%u,%u) px=(%u,%u,%u,%u)\n",
                        (unsigned long)gmCB.status, hits[0], hits[1],
                        gmPx[0], gmPx[1], gmPx[2], gmPx[3]);
                return 1;
            }
            printf("GENERAL_MESH_GS_OK\n");
        }

        return checkValues(dev, pso);
    }
}
