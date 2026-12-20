/*
 * test_air_shader_defects.mm
 * End-to-end Metal PSO and GPU execution regression suite for D1-D8 from
 * docs/SHADER_PIPELINE_DEFECT_REPORT_2026-12-20.md.
 *
 * Verifies compile (with MGL_AIR_VERIFY=1 & MGL_AIR_VERIFY_FAIL=1),
 * Metal pipeline state creation across relevant pixel formats, and
 * readback pixel values from fullscreen triangle draws on the GPU.
 *
 * Exit 0 = all checks passed, 1 = any failure.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "mgl_shader_abi.h"

extern "C" GLint mglSyntheticSamplerUniformLocation(int stage, int res_type,
                                                     GLuint index) {
    (void)stage;
    (void)res_type;
    (void)index;
    return -1;
}

static const char *kFullscreenVS =
    "#version 450 core\n"
    "out vec2 vUV;\n"
    "void main() {\n"
    "    vec2 p = (gl_VertexID == 0) ? vec2(-1.0, -1.0)\n"
    "           : (gl_VertexID == 1) ? vec2( 3.0, -1.0)\n"
    "                                : vec2(-1.0,  3.0);\n"
    "    vUV = p * 0.5 + vec2(0.5);\n"
    "    gl_Position = vec4(p, 0.0, 1.0);\n"
    "}\n";

static id<MTLLibrary> compileToLib(id<MTLDevice> dev, const char *src,
                                   int stage, const char *label) {
    unsigned char *bytes = nullptr;
    size_t size = 0;
    char err[1024] = {0};
    if (mglShaderCompileGLSL(src, stage, &bytes, &size, err, sizeof(err)) != 0) {
        fprintf(stderr, "[FAIL] %s compile: %s\n", label, err);
        return nil;
    }
    dispatch_data_t data = dispatch_data_create(
        bytes, size, dispatch_get_global_queue(0, 0),
        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    mglShaderFree(bytes);
    NSError *merr = nil;
    id<MTLLibrary> lib = [dev newLibraryWithData:data error:&merr];
    if (!lib) {
        fprintf(stderr, "[FAIL] %s newLibraryWithData: %s\n", label,
                merr ? merr.localizedDescription.UTF8String : "?");
        return nil;
    }
    return lib;
}

static id<MTLRenderPipelineState>
makePSO(id<MTLDevice> dev, id<MTLLibrary> vsLib, id<MTLLibrary> fsLib,
        const MTLPixelFormat *fmts, NSUInteger nFmts, const char *label) {
    id<MTLFunction> vsFn = [vsLib newFunctionWithName:@"main"];
    id<MTLFunction> fsFn = [fsLib newFunctionWithName:@"main"];
    if (!vsFn || !fsFn) {
        fprintf(stderr, "[FAIL] %s missing entry function\n", label);
        return nil;
    }
    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vsFn;
    desc.fragmentFunction = fsFn;
    for (NSUInteger i = 0; i < nFmts; i++) {
        desc.colorAttachments[i].pixelFormat = fmts[i];
    }
    NSError *err = nil;
    id<MTLRenderPipelineState> pso =
        [dev newRenderPipelineStateWithDescriptor:desc error:&err];
    if (!pso) {
        fprintf(stderr, "[FAIL] %s PSO: %s\n", label,
                err ? err.localizedDescription.UTF8String : "?");
        return nil;
    }
    return pso;
}

static id<MTLTexture> makeRT(id<MTLDevice> dev, MTLPixelFormat fmt) {
    MTLTextureDescriptor *td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                           width:4
                                                          height:4
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    return [dev newTextureWithDescriptor:td];
}

static bool drawToRTs(id<MTLCommandQueue> cq, id<MTLRenderPipelineState> pso,
                      id<MTLTexture> const *rts, NSUInteger nRts,
                      id<MTLBuffer> fragUbo, const char *label) {
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    for (NSUInteger i = 0; i < nRts; i++) {
        rpd.colorAttachments[i].texture = rts[i];
        rpd.colorAttachments[i].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[i].clearColor = MTLClearColorMake(0, 0, 0, 0);
        rpd.colorAttachments[i].storeAction = MTLStoreActionStore;
    }
    id<MTLCommandBuffer> cb = [cq commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
    [enc setRenderPipelineState:pso];
    if (fragUbo) {
        [enc setFragmentBuffer:fragUbo offset:0 atIndex:0];
    }
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "[FAIL] %s GPU status error: %s\n", label,
                cb.error ? cb.error.localizedDescription.UTF8String : "?");
        return false;
    }
    return true;
}

static void readRGBA32F(id<MTLTexture> tex, float out[4]) {
    [tex getBytes:out
       bytesPerRow:4 * 16
        fromRegion:MTLRegionMake2D(1, 1, 1, 1)
       mipmapLevel:0];
}

static void readRGBA32I(id<MTLTexture> tex, int32_t out[4]) {
    [tex getBytes:out
       bytesPerRow:4 * 16
        fromRegion:MTLRegionMake2D(1, 1, 1, 1)
       mipmapLevel:0];
}

static void readRGBA32U(id<MTLTexture> tex, uint32_t out[4]) {
    [tex getBytes:out
       bytesPerRow:4 * 16
        fromRegion:MTLRegionMake2D(1, 1, 1, 1)
       mipmapLevel:0];
}

static bool approxEq(float a, float b, float eps = 1e-3f) {
    return fabsf(a - b) <= eps;
}

static bool checkFloat4(const char *label, const float got[4],
                        float e0, float e1, float e2, float e3,
                        float eps = 1e-3f) {
    if (!approxEq(got[0], e0, eps) || !approxEq(got[1], e1, eps) ||
        !approxEq(got[2], e2, eps) || !approxEq(got[3], e3, eps)) {
        fprintf(stderr,
                "[FAIL] %s got=(%.5f, %.5f, %.5f, %.5f) expected=(%.5f, %.5f, %.5f, %.5f)\n",
                label, got[0], got[1], got[2], got[3], e0, e1, e2, e3);
        return false;
    }
    printf("[PASS] %s\n", label);
    return true;
}

static bool runFloatTest(id<MTLDevice> dev, id<MTLCommandQueue> cq,
                         id<MTLLibrary> vsLib, const char *fsSrc,
                         const char *label,
                         float e0, float e1, float e2, float e3,
                         id<MTLBuffer> fragUbo = nil,
                         float eps = 1e-3f) {
    id<MTLLibrary> fsLib = compileToLib(dev, fsSrc, MGL_STAGE_FRAGMENT, label);
    if (!fsLib) return false;
    MTLPixelFormat fmt = MTLPixelFormatRGBA32Float;
    id<MTLRenderPipelineState> pso = makePSO(dev, vsLib, fsLib, &fmt, 1, label);
    if (!pso) return false;
    id<MTLTexture> rt = makeRT(dev, fmt);
    if (!drawToRTs(cq, pso, &rt, 1, fragUbo, label)) return false;
    float px[4] = {0};
    readRGBA32F(rt, px);
    return checkFloat4(label, px, e0, e1, e2, e3, eps);
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    setenv("MGL_AIR_VERIFY", "1", 1);
    setenv("MGL_AIR_VERIFY_FAIL", "1", 1);

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[FAIL] no Metal device\n");
            return 1;
        }
        id<MTLCommandQueue> cq = [dev newCommandQueue];
        id<MTLLibrary> vsLib =
            compileToLib(dev, kFullscreenVS, MGL_STAGE_VERTEX, "fullscreen_vs");
        if (!vsLib) return 1;

        int failures = 0;

        /* D1: ++/-- on swizzle, struct member, array element, arrayMem vector swizzle. */
        {
            static const char *kD1FS =
                "#version 450 core\n"
                "struct Text { ivec2 charPos; };\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "    Text text = Text(ivec2(1, 2));\n"
                "    int postX = text.charPos.x++;\n"
                "    int preY = ++text.charPos.y;\n"
                "    vec3 v = vec3(4.0, 5.0, 6.0);\n"
                "    v.x++;\n"
                "    int a[4] = int[4](10, 20, 30, 40);\n"
                "    a[1]++;\n"
                "    vec4 va[4] = vec4[4](vec4(0.0), vec4(1.0, 2.0, 3.0, 4.0), vec4(0.0), vec4(0.0));\n"
                "    va[1].x++;\n"
                "    o = vec4(float(postX * 10 + text.charPos.x),\n"
                "             float(preY * 10 + text.charPos.y),\n"
                "             v.x + float(a[1]),\n"
                "             va[1].x);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kD1FS, "D1_incdec_lvalues",
                              12.0f, 33.0f, 26.0f, 2.0f))
                failures++;
        }

        /* D2: out/inout writeback on unassigned out vec4 component, arrayMem, shadowed param. */
        {
            static const char *kD2UnassignedFS =
                "#version 450 core\n"
                "layout(location = 0) out vec4 o;\n"
                "void setf(out float a) { a = 0.75; }\n"
                "void main() {\n"
                "    setf(o.a);\n"
                "    o.rgb = vec3(0.25, 0.5, 0.125);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kD2UnassignedFS,
                              "D2_out_unassigned_component",
                              0.25f, 0.5f, 0.125f, 0.75f))
                failures++;

            static const char *kD2ArrAndShadowFS =
                "#version 450 core\n"
                "layout(location = 0) out vec4 o;\n"
                "void setf(out float arr) { arr = 7.0; }\n"
                "void addf(inout float x) { x += 2.0; }\n"
                "void main() {\n"
                "    float arr[2] = float[2](1.0, 3.0);\n"
                "    setf(arr[0]);\n"
                "    addf(arr[1]);\n"
                "    o = vec4(arr[0], arr[1], 0.0, 1.0);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kD2ArrAndShadowFS,
                              "D2_out_arraymem_and_shadow",
                              7.0f, 5.0f, 0.0f, 1.0f))
                failures++;
        }

        /* D3: vec2/vec3/float/ivec/uvec fragment outputs and output arrays across RGBA formats. */
        {
            static const char *kD3Formats[] = {
                "RGBA8Unorm", "RGBA16Float", "RGBA16Snorm"
            };
            const MTLPixelFormat kFmts[] = {
                MTLPixelFormatRGBA8Unorm,
                MTLPixelFormatRGBA16Float,
                MTLPixelFormatRGBA16Snorm
            };
            static const char *kD3Vec3FS =
                "#version 450 core\n"
                "layout(location = 0) out vec3 sceneColOut;\n"
                "void main() { sceneColOut = vec3(0.25, 0.5, 0.75); }\n";
            id<MTLLibrary> vec3Lib =
                compileToLib(dev, kD3Vec3FS, MGL_STAGE_FRAGMENT, "D3_vec3_compile");
            if (!vec3Lib) {
                failures++;
            } else {
                for (int i = 0; i < 3; i++) {
                    std::string lbl = std::string("D3_vec3_") + kD3Formats[i];
                    id<MTLRenderPipelineState> pso =
                        makePSO(dev, vsLib, vec3Lib, &kFmts[i], 1, lbl.c_str());
                    if (!pso) {
                        failures++;
                        continue;
                    }
                    printf("[PASS] %s_PSO\n", lbl.c_str());
                }
            }
            if (!runFloatTest(dev, cq, vsLib, kD3Vec3FS, "D3_vec3_values",
                              0.25f, 0.5f, 0.75f, 1.0f))
                failures++;

            static const char *kD3Vec2FS =
                "#version 450 core\n"
                "layout(location = 0) out vec2 o;\n"
                "void main() { o = vec2(0.25, 0.5); }\n";
            if (!runFloatTest(dev, cq, vsLib, kD3Vec2FS, "D3_vec2_values",
                              0.25f, 0.5f, 0.0f, 1.0f))
                failures++;

            /* Output arrays: out float o[2], out vec2 o[2], out vec3 o[2]. */
            const MTLPixelFormat twoRGBA32F[2] = {
                MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA32Float
            };
            static const char *kD3FloatArrFS =
                "#version 450 core\n"
                "layout(location = 0) out float o[2];\n"
                "void main() { o[0] = 0.25; o[1] = 0.75; }\n";
            {
                id<MTLLibrary> lib =
                    compileToLib(dev, kD3FloatArrFS, MGL_STAGE_FRAGMENT, "D3_float_arr");
                id<MTLRenderPipelineState> pso =
                    lib ? makePSO(dev, vsLib, lib, twoRGBA32F, 2, "D3_float_arr") : nil;
                if (!pso) {
                    failures++;
                } else {
                    id<MTLTexture> rts[2] = {
                        makeRT(dev, MTLPixelFormatRGBA32Float),
                        makeRT(dev, MTLPixelFormatRGBA32Float)
                    };
                    if (!drawToRTs(cq, pso, rts, 2, nil, "D3_float_arr")) {
                        failures++;
                    } else {
                        float p0[4] = {0}, p1[4] = {0};
                        readRGBA32F(rts[0], p0);
                        readRGBA32F(rts[1], p1);
                        if (!checkFloat4("D3_float_arr_0", p0, 0.25f, 0.0f, 0.0f, 1.0f))
                            failures++;
                        if (!checkFloat4("D3_float_arr_1", p1, 0.75f, 0.0f, 0.0f, 1.0f))
                            failures++;
                    }
                }
            }

            static const char *kD3Vec3ArrFS =
                "#version 450 core\n"
                "layout(location = 0) out vec3 o[2];\n"
                "void main() {\n"
                "    o[0] = vec3(0.25, 0.5, 0.75);\n"
                "    o[1] = vec3(1.0, 0.25, 0.5);\n"
                "}\n";
            {
                id<MTLLibrary> lib =
                    compileToLib(dev, kD3Vec3ArrFS, MGL_STAGE_FRAGMENT, "D3_vec3_arr");
                id<MTLRenderPipelineState> pso =
                    lib ? makePSO(dev, vsLib, lib, twoRGBA32F, 2, "D3_vec3_arr") : nil;
                if (!pso) {
                    failures++;
                } else {
                    id<MTLTexture> rts[2] = {
                        makeRT(dev, MTLPixelFormatRGBA32Float),
                        makeRT(dev, MTLPixelFormatRGBA32Float)
                    };
                    if (!drawToRTs(cq, pso, rts, 2, nil, "D3_vec3_arr")) {
                        failures++;
                    } else {
                        float p0[4] = {0}, p1[4] = {0};
                        readRGBA32F(rts[0], p0);
                        readRGBA32F(rts[1], p1);
                        if (!checkFloat4("D3_vec3_arr_0", p0, 0.25f, 0.5f, 0.75f, 1.0f))
                            failures++;
                        if (!checkFloat4("D3_vec3_arr_1", p1, 1.0f, 0.25f, 0.5f, 1.0f))
                            failures++;
                    }
                }
            }

            /* Integer ivec3 / uvec2 outputs. */
            static const char *kD3IVec3FS =
                "#version 450 core\n"
                "layout(location = 0) out ivec3 o;\n"
                "void main() { o = ivec3(-3, 7, 11); }\n";
            {
                id<MTLLibrary> lib =
                    compileToLib(dev, kD3IVec3FS, MGL_STAGE_FRAGMENT, "D3_ivec3");
                MTLPixelFormat fmt = MTLPixelFormatRGBA32Sint;
                id<MTLRenderPipelineState> pso =
                    lib ? makePSO(dev, vsLib, lib, &fmt, 1, "D3_ivec3") : nil;
                if (!pso) {
                    failures++;
                } else {
                    id<MTLTexture> rt = makeRT(dev, fmt);
                    if (!drawToRTs(cq, pso, &rt, 1, nil, "D3_ivec3")) {
                        failures++;
                    } else {
                        int32_t px[4] = {0};
                        readRGBA32I(rt, px);
                        if (px[0] != -3 || px[1] != 7 || px[2] != 11 || px[3] != 1) {
                            fprintf(stderr, "[FAIL] D3_ivec3 got=(%d,%d,%d,%d)\n",
                                    px[0], px[1], px[2], px[3]);
                            failures++;
                        } else {
                            printf("[PASS] D3_ivec3_values\n");
                        }
                    }
                }
            }

            static const char *kD3UVec2FS =
                "#version 450 core\n"
                "layout(location = 0) out uvec2 o;\n"
                "void main() { o = uvec2(5u, 13u); }\n";
            {
                id<MTLLibrary> lib =
                    compileToLib(dev, kD3UVec2FS, MGL_STAGE_FRAGMENT, "D3_uvec2");
                MTLPixelFormat fmt = MTLPixelFormatRGBA32Uint;
                id<MTLRenderPipelineState> pso =
                    lib ? makePSO(dev, vsLib, lib, &fmt, 1, "D3_uvec2") : nil;
                if (!pso) {
                    failures++;
                } else {
                    id<MTLTexture> rt = makeRT(dev, fmt);
                    if (!drawToRTs(cq, pso, &rt, 1, nil, "D3_uvec2")) {
                        failures++;
                    } else {
                        uint32_t px[4] = {0};
                        readRGBA32U(rt, px);
                        if (px[0] != 5u || px[1] != 13u || px[2] != 0u || px[3] != 1u) {
                            fprintf(stderr, "[FAIL] D3_uvec2 got=(%u,%u,%u,%u)\n",
                                    px[0], px[1], px[2], px[3]);
                            failures++;
                        } else {
                            printf("[PASS] D3_uvec2_values\n");
                        }
                    }
                }
            }
        }

        /* D4: refract(vec3, vec3, float) in both VS and FS. */
        {
            static const char *kD4VS =
                "#version 450 core\n"
                "out vec3 vRef;\n"
                "void main() {\n"
                "    vec2 p = (gl_VertexID == 0) ? vec2(-1.0, -1.0)\n"
                "           : (gl_VertexID == 1) ? vec2( 3.0, -1.0)\n"
                "                                : vec2(-1.0,  3.0);\n"
                "    vec3 I = normalize(vec3(0.6, -0.8, 0.0));\n"
                "    vec3 N = vec3(0.0, 1.0, 0.0);\n"
                "    vRef = refract(I, N, 0.75);\n"
                "    gl_Position = vec4(p, 0.0, 1.0);\n"
                "}\n";
            static const char *kD4FS =
                "#version 450 core\n"
                "in vec3 vRef;\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "    vec3 I = normalize(vec3(0.6, -0.8, 0.0));\n"
                "    vec3 N = vec3(0.0, 1.0, 0.0);\n"
                "    vec3 fRef = refract(I, N, 0.75);\n"
                "    o = vec4(vRef.x, vRef.y, length(vRef - fRef), 1.0);\n"
                "}\n";
            const float Ix = 0.6f, Iy = -0.8f, eta = 0.75f;
            const float d = Iy;
            const float k = 1.0f - eta * eta * (1.0f - d * d);
            const float ex = eta * Ix;
            const float ey = eta * Iy - (eta * d + sqrtf(k));
            id<MTLLibrary> d4VsLib = compileToLib(dev, kD4VS, MGL_STAGE_VERTEX, "D4_vs");
            if (!d4VsLib) {
                failures++;
            } else if (!runFloatTest(dev, cq, d4VsLib, kD4FS, "D4_refract_vs_fs",
                                     ex, ey, 0.0f, 1.0f, nil, 1e-3f)) {
                failures++;
            }
        }

        /* D5: builtin out-parameters (modf, frexp, uaddCarry) targeting arrayMem. */
        {
            float uVal = 3.75f;
            id<MTLBuffer> ubo = [dev newBufferWithBytes:&uVal
                                                 length:sizeof(uVal)
                                                options:MTLResourceStorageModeShared];
            static const char *kD5FS =
                "#version 450 core\n"
                "uniform float uVal;\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "    float fa[2] = float[2](0.0, 0.0);\n"
                "    float frac = modf(uVal, fa[0]);\n"
                "    int ia[2] = int[2](0, 0);\n"
                "    float sig = frexp(uVal, ia[0]);\n"
                "    uint ca[2] = uint[2](0u, 0u);\n"
                "    uint sum = uaddCarry(0xFFFFFFFFu, 2u, ca[0]);\n"
                "    o = vec4(fa[0] + frac, float(ia[0]) + sig, float(ca[0]), float(sum));\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kD5FS, "D5_builtin_out_arraymem",
                              3.75f, 2.9375f, 1.0f, 1.0f, ubo, 1e-3f))
                failures++;
        }

        /* D6: roundEven ties-to-even (must not crash AGX via llvm.roundeven). */
        {
            static const char *kD6FS =
                "#version 450 core\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "    vec4 v = vec4(2.5, 3.5, -2.5, -3.5);\n"
                "    o = roundEven(v);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kD6FS, "D6_roundEven_ties_to_even",
                              2.0f, 4.0f, -2.0f, -4.0f))
                failures++;
        }

        /* D8: lexical scoping across inlined helper loop + break + different types. */
        {
            static const char *kD8FS =
                "#version 430 core\n"
                "layout(location = 0) out vec4 o;\n"
                "void helper(int n) {\n"
                "    for (int k = 0; k < 6; k++) {\n"
                "        ivec3 offset = ivec3(k, k + 1, k + 2);\n"
                "        if (offset.x == n) break;\n"
                "    }\n"
                "}\n"
                "void main() {\n"
                "    ivec2 offset = ivec2(1, 2);\n"
                "    for (int i = 0; i < 3; i++) {\n"
                "        helper(i);\n"
                "        offset += ivec2(1, 2);\n"
                "    }\n"
                "    o = vec4(vec2(offset), 0.0, 1.0);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kD8FS, "D8_inline_loop_scope_ivec",
                              4.0f, 8.0f, 0.0f, 1.0f))
                failures++;

            static const char *kD8VecFS =
                "#version 430 core\n"
                "layout(location = 0) out vec4 o;\n"
                "void inner(int n) {\n"
                "    if (n > 0) {\n"
                "        vec4 val = vec4(9.0);\n"
                "        if (val.x > 1.0) return;\n"
                "    }\n"
                "    for (int k = 0; k < 4; k++) {\n"
                "        vec3 val = vec3(float(k));\n"
                "        if (val.x == 2.0) continue;\n"
                "    }\n"
                "}\n"
                "void main() {\n"
                "    vec2 val = vec2(3.0, 5.0);\n"
                "    for (int i = 0; i < 2; i++) {\n"
                "        inner(i);\n"
                "        vec3 tmp = vec3(1.0, 2.0, 3.0);\n"
                "        val += tmp.xy;\n"
                "    }\n"
                "    o = vec4(val, 0.0, 1.0);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kD8VecFS, "D8_nested_scope_vec2_vec3_vec4",
                              5.0f, 9.0f, 0.0f, 1.0f))
                failures++;
        }

        /* Issue B: shadowed globals across inlined helper loops & branches. */
        {
            static const char *kBlissVS =
                "#version 330 core\n"
                "out vec2 texcoord;\n"
                "void main() {\n"
                "    vec2 p = (gl_VertexID == 0) ? vec2(-1.0, -1.0)\n"
                "           : (gl_VertexID == 1) ? vec2( 3.0, -1.0)\n"
                "                                : vec2(-1.0,  3.0);\n"
                "    texcoord = p * 0.5 + vec2(0.5);\n"
                "    gl_Position = vec4(p, 0.0, 1.0);\n"
                "}\n";
            static const char *kBlissFS =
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
                "    vec2 texcoord = vec2(0.5, 0.75);\n"
                "    o = vec4(0.0);\n"
                "    if (gl_FragCoord.x > 0.0) o.xyz = gauss1D(texcoord * 0.5, 1);\n"
                "    if (gl_FragCoord.y > 0.0) o.xyz += gauss1D(texcoord * 0.25, 2);\n"
                "    if (gl_FragCoord.x > 1000.0) o.xyz += gauss1D(texcoord, 3);\n"
                "    o.a = 1.0;\n"
                "}\n";
            id<MTLLibrary> blissVsLib =
                compileToLib(dev, kBlissVS, MGL_STAGE_VERTEX, "bliss_shadow_vs");
            if (!blissVsLib) {
                failures++;
            } else if (!runFloatTest(dev, cq, blissVsLib, kBlissFS,
                                     "ShadowedInputGlobal_BlissLoopBranches",
                                     0.375f, 0.5625f, 0.0f, 1.0f)) {
                failures++;
            }

            /* Mutable global shadowed by local, mutated conditionally via helper. */
            float params[2] = {1.0f, 0.0f};
            id<MTLBuffer> uboTaken = [dev newBufferWithBytes:params
                                                      length:sizeof(params)
                                                     options:MTLResourceStorageModeShared];
            float params2[2] = {0.0f, 1.0f};
            id<MTLBuffer> uboSecond = [dev newBufferWithBytes:params2
                                                       length:sizeof(params2)
                                                      options:MTLResourceStorageModeShared];
            static const char *kMutGlobalFS =
                "#version 430 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform float uC1;\n"
                "uniform float uC2;\n"
                "float g = 1.0;\n"
                "void bump(float d) { g += d; }\n"
                "float readG() { return g; }\n"
                "void main() {\n"
                "    float g = 100.0;\n"
                "    if (uC1 > 0.5) bump(2.0);\n"
                "    if (uC2 > 0.5) bump(4.0);\n"
                "    o = vec4(g, readG(), uC1 + uC2, 1.0);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kMutGlobalFS,
                              "ShadowedMutableGlobal_Branch1",
                              100.0f, 3.0f, 1.0f, 1.0f, uboTaken))
                failures++;
            if (!runFloatTest(dev, cq, vsLib, kMutGlobalFS,
                              "ShadowedMutableGlobal_Branch2",
                              100.0f, 5.0f, 1.0f, 1.0f, uboSecond))
                failures++;

            /* Helper parameter shadows mutable global while nested helper mutates global. */
            static const char *kParamShadowFS =
                "#version 430 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform float uC1;\n"
                "uniform float uC2;\n"
                "float g = 10.0;\n"
                "void bump(float d) { g += d; }\n"
                "float foo(float g) {\n"
                "    if (uC1 > 0.5) bump(3.0);\n"
                "    if (uC2 > 0.5) bump(5.0);\n"
                "    return g * 2.0;\n"
                "}\n"
                "float readG() { return g; }\n"
                "void main() {\n"
                "    float g = 100.0;\n"
                "    float p = foo(7.0);\n"
                "    o = vec4(g, readG(), p, 1.0);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kParamShadowFS,
                              "ParamShadowGlobal_Branch1",
                              100.0f, 13.0f, 14.0f, 1.0f, uboTaken))
                failures++;
            if (!runFloatTest(dev, cq, vsLib, kParamShadowFS,
                              "ParamShadowGlobal_Branch2",
                              100.0f, 15.0f, 14.0f, 1.0f, uboSecond))
                failures++;
        }

        /* Photon v1.4 regression: bare early `return;` in FS must preserve `out vec3`
         * (including when a global `const float e` is shadowed by a local `vec3 e`
         * and a helper parameter `float e`, like global.glsl + c21_fxaa.fsh). */
        {
            MTLTextureDescriptor *srcDesc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                   width:4
                                                                  height:4
                                                               mipmapped:NO];
            srcDesc.usage = MTLTextureUsageShaderRead;
            srcDesc.storageMode = MTLStorageModeShared;
            id<MTLTexture> srcTex = [dev newTextureWithDescriptor:srcDesc];
            float srcPixels[4 * 4 * 4];
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 4; ++x) {
                    int idx = (y * 4 + x) * 4;
                    if (x < 2) {
                        /* Dark region -> hits early return branch */
                        srcPixels[idx + 0] = 0.25f;
                        srcPixels[idx + 1] = 0.50f;
                        srcPixels[idx + 2] = 0.75f;
                        srcPixels[idx + 3] = 1.00f;
                    } else {
                        /* Bright region -> falls through */
                        srcPixels[idx + 0] = 0.90f;
                        srcPixels[idx + 1] = 0.20f;
                        srcPixels[idx + 2] = 0.10f;
                        srcPixels[idx + 3] = 1.00f;
                    }
                }
            }
            [srcTex replaceRegion:MTLRegionMake2D(0, 0, 4, 4)
                      mipmapLevel:0
                        withBytes:srcPixels
                      bytesPerRow:4 * 16];

            MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
            sd.minFilter = MTLSamplerMinMagFilterNearest;
            sd.magFilter = MTLSamplerMinMagFilterNearest;
            sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];

            static const char *kEarlyRetFS =
                "#version 330 core\n"
                "const float e = exp(1.0);\n"
                "layout(location = 0) out vec3 scene_color;\n"
                "uniform sampler2D colortex0;\n"
                "in vec2 vUV;\n"
                "float min_of(float a, float b, float e) { return min(a, min(b, e)); }\n"
                "void main() {\n"
                "    ivec2 texel = ivec2(gl_FragCoord.xy);\n"
                "    vec3 e = texelFetch(colortex0, texel, 0).rgb;\n"
                "    float m = min_of(e.r, 1.0, 2.0);\n"
                "    if (m < 0.5) {\n"
                "        scene_color = e;\n"
                "        return;\n"
                "    }\n"
                "    scene_color = vec3(e.b, e.g, e.r);\n"
                "}\n";
            id<MTLLibrary> fsLib =
                compileToLib(dev, kEarlyRetFS, MGL_STAGE_FRAGMENT, "Photon_EarlyReturnOutVec3");
            if (!fsLib) {
                failures++;
            } else {
                MTLPixelFormat fmt = MTLPixelFormatRGBA32Float;
                id<MTLRenderPipelineState> pso =
                    makePSO(dev, vsLib, fsLib, &fmt, 1, "Photon_EarlyReturnOutVec3");
                if (!pso) {
                    failures++;
                } else {
                    id<MTLTexture> rt = makeRT(dev, fmt);
                    MTLRenderPassDescriptor *rpd =
                        [MTLRenderPassDescriptor renderPassDescriptor];
                    rpd.colorAttachments[0].texture = rt;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLCommandBuffer> cb = [cq commandBuffer];
                    id<MTLRenderCommandEncoder> enc =
                        [cb renderCommandEncoderWithDescriptor:rpd];
                    [enc setRenderPipelineState:pso];
                    [enc setFragmentTexture:srcTex atIndex:0];
                    [enc setFragmentSamplerState:smp atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    float pxEarly[4] = {}, pxFall[4] = {};
                    [rt getBytes:pxEarly bytesPerRow:4 * 16
                      fromRegion:MTLRegionMake2D(0, 1, 1, 1) mipmapLevel:0];
                    [rt getBytes:pxFall bytesPerRow:4 * 16
                      fromRegion:MTLRegionMake2D(3, 1, 1, 1) mipmapLevel:0];
                    if (!checkFloat4("Photon_EarlyReturn_Taken", pxEarly,
                                     0.25f, 0.50f, 0.75f, 1.00f))
                        failures++;
                    if (!checkFloat4("Photon_EarlyReturn_Fallthrough", pxFall,
                                     0.10f, 0.20f, 0.90f, 1.00f))
                        failures++;
                }
            }
        }

        /* Photon v1.4 regression: compute `gl_SubgroupID` without `gl_LocalInvocationIndex`
         * must reduce all 8 subgroups (local_size_x = 256) without racing on slot 0. */
        {
            static const char *kSubgroupCS =
                "#version 450 core\n"
                "#extension GL_KHR_shader_subgroup_arithmetic : enable\n"
                "layout(local_size_x = 256) in;\n"
                "layout(std430, binding = 0) buffer OutBuf { float outVal; } dst;\n"
                "shared float shared_mem[32];\n"
                "void main() {\n"
                "    uint i = gl_LocalInvocationID.x;\n"
                "    float sum = subgroupAdd(float(i + 1u));\n"
                "    if (gl_SubgroupInvocationID == 0u) {\n"
                "        shared_mem[gl_SubgroupID] = sum;\n"
                "    }\n"
                "    barrier();\n"
                "    if (gl_SubgroupID != 0u) {\n"
                "        return;\n"
                "    }\n"
                "    float total = 0.0;\n"
                "    for (uint s = gl_SubgroupInvocationID; s < gl_NumSubgroups; s += gl_SubgroupSize) {\n"
                "        total += shared_mem[s];\n"
                "    }\n"
                "    total = subgroupAdd(total);\n"
                "    if (gl_SubgroupInvocationID == 0u) {\n"
                "        dst.outVal = total;\n"
                "    }\n"
                "}\n";
            id<MTLLibrary> csLib =
                compileToLib(dev, kSubgroupCS, MGL_STAGE_COMPUTE, "Photon_SubgroupID_CS");
            if (!csLib) {
                failures++;
            } else {
                id<MTLFunction> fn = [csLib newFunctionWithName:@"main"];
                NSError *err = nil;
                id<MTLComputePipelineState> cps =
                    [dev newComputePipelineStateWithFunction:fn error:&err];
                if (!cps) {
                    fprintf(stderr, "[FAIL] Photon_SubgroupID_CS PSO: %s\n",
                            err ? err.localizedDescription.UTF8String : "?");
                    failures++;
                } else {
                    float zero = -1.0f;
                    id<MTLBuffer> outBuf =
                        [dev newBufferWithBytes:&zero
                                         length:16
                                        options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> cb = [cq commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:cps];
                    [enc setBuffer:outBuf offset:0 atIndex:0];
                    [enc setThreadgroupMemoryLength:128 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status == MTLCommandBufferStatusError) {
                        fprintf(stderr, "[FAIL] Photon_SubgroupID_CS GPU error: %s\n",
                                cb.error ? cb.error.localizedDescription.UTF8String : "?");
                        failures++;
                    }
                    float got = *(const float *)outBuf.contents;
                    float expected = 256.0f * 257.0f * 0.5f; /* 32896.0 */
                    if (!approxEq(got, expected, 1.0f)) {
                        fprintf(stderr,
                                "[FAIL] Photon_SubgroupID_Reduction: got=%.1f expected=%.1f\n",
                                got, expected);
                        failures++;
                    } else {
                        printf("[PASS] Photon_SubgroupID_Reduction: %.1f\n", got);
                    }
                }
            }
        }

        /* Photon v1.4 regression: sampler3D texture() and textureOffset(..., ivec3)
         * must use <3 x i32> offset and read exact 3D texels on GPU. */
        {
            MTLTextureDescriptor *t3dDesc = [[MTLTextureDescriptor alloc] init];
            t3dDesc.textureType = MTLTextureType3D;
            t3dDesc.pixelFormat = MTLPixelFormatRGBA32Float;
            t3dDesc.width = 4;
            t3dDesc.height = 4;
            t3dDesc.depth = 4;
            t3dDesc.usage = MTLTextureUsageShaderRead;
            t3dDesc.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex3d = [dev newTextureWithDescriptor:t3dDesc];
            float vol[4 * 4 * 4 * 4];
            for (int z = 0; z < 4; ++z) {
                for (int y = 0; y < 4; ++y) {
                    for (int x = 0; x < 4; ++x) {
                        int idx = ((z * 4 + y) * 4 + x) * 4;
                        vol[idx + 0] = (float)x / 4.0f;
                        vol[idx + 1] = (float)y / 4.0f;
                        vol[idx + 2] = (float)z / 4.0f;
                        vol[idx + 3] = 1.0f;
                    }
                }
            }
            [tex3d replaceRegion:MTLRegionMake3D(0, 0, 0, 4, 4, 4)
                     mipmapLevel:0
                           slice:0
                       withBytes:vol
                     bytesPerRow:4 * 16
                   bytesPerImage:4 * 4 * 16];

            MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
            sd.minFilter = MTLSamplerMinMagFilterNearest;
            sd.magFilter = MTLSamplerMinMagFilterNearest;
            sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
            id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];

            static const char *kTex3DFS =
                "#version 450 core\n"
                "uniform sampler3D s3d;\n"
                "layout(location = 0) out vec4 o0;\n"
                "layout(location = 1) out vec4 o1;\n"
                "void main() {\n"
                "    vec3 p = vec3(1.5 / 4.0, 2.5 / 4.0, 0.5 / 4.0);\n"
                "    o0 = texture(s3d, p);\n"
                "    o1 = textureOffset(s3d, p, ivec3(1, 0, 2));\n"
                "}\n";
            id<MTLLibrary> fsLib =
                compileToLib(dev, kTex3DFS, MGL_STAGE_FRAGMENT, "Photon_Sampler3DOffset");
            if (!fsLib) {
                failures++;
            } else {
                MTLPixelFormat fmts[2] = {MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA32Float};
                id<MTLRenderPipelineState> pso =
                    makePSO(dev, vsLib, fsLib, fmts, 2, "Photon_Sampler3DOffset");
                if (!pso) {
                    failures++;
                } else {
                    id<MTLTexture> rt0 = makeRT(dev, fmts[0]);
                    id<MTLTexture> rt1 = makeRT(dev, fmts[1]);
                    MTLRenderPassDescriptor *rpd =
                        [MTLRenderPassDescriptor renderPassDescriptor];
                    rpd.colorAttachments[0].texture = rt0;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rpd.colorAttachments[1].texture = rt1;
                    rpd.colorAttachments[1].loadAction = MTLLoadActionClear;
                    rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
                    id<MTLCommandBuffer> cb = [cq commandBuffer];
                    id<MTLRenderCommandEncoder> enc =
                        [cb renderCommandEncoderWithDescriptor:rpd];
                    [enc setRenderPipelineState:pso];
                    [enc setFragmentTexture:tex3d atIndex:0];
                    [enc setFragmentSamplerState:smp atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    float px0[4] = {}, px1[4] = {};
                    readRGBA32F(rt0, px0);
                    readRGBA32F(rt1, px1);
                    if (!checkFloat4("Photon_Sampler3D_Base", px0,
                                     1.0f / 4.0f, 2.0f / 4.0f, 0.0f / 4.0f, 1.0f))
                        failures++;
                    if (!checkFloat4("Photon_Sampler3D_Offset", px1,
                                     2.0f / 4.0f, 2.0f / 4.0f, 2.0f / 4.0f, 1.0f))
                        failures++;
                }
            }
        }

        /* SuperDuperVanilla regression: exprType() must preserve vector shape across
         * builtins (floor/smoothstep), scalar*vector binary ops, and ternary branches
         * so overload resolution selects sumOf(vec2) instead of falling back to sumOf(vec4). */
        {
            float flagVal = 1.0f;
            id<MTLBuffer> uboFlag = [dev newBufferWithBytes:&flagVal
                                                     length:sizeof(flagVal)
                                                    options:MTLResourceStorageModeShared];
            static const char *kSDVOverloadFS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform float uFlag;\n"
                "float sumOf(vec2 v) { return v.x + v.y; }\n"
                "float sumOf(vec3 v) { return 50.0 + v.x + v.y + v.z; }\n"
                "float sumOf(vec4 v) { return 100.0 + v.x + v.y + v.z + v.w; }\n"
                "void main() {\n"
                "    vec2 v = vec2(1.25, 2.75);\n"
                "    float a = sumOf(uFlag > 0.5 ? floor(v) : v);\n"
                "    float b = sumOf(2.0 * v);\n"
                "    float c = sumOf(smoothstep(0.0, 1.0, vec2(0.5, 1.5)));\n"
                "    o = vec4(a, b, c, 1.0);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kSDVOverloadFS,
                              "SDV_OverloadTernaryFloorVec2",
                              3.0f, 8.0f, 1.5f, 1.0f, uboFlag))
                failures++;
        }

        /* SuperDuperVanilla regression: float -> uint must clamp negatives to 0u
         * and preserve [2^31, 2^32) via FPToUI instead of wrapping/saturating via FPToSI. */
        {
            float vals[2] = {-2270.0f, 3000000000.0f};
            id<MTLBuffer> uboF2U = [dev newBufferWithBytes:vals
                                                    length:sizeof(vals)
                                                   options:MTLResourceStorageModeShared];
            static const char *kSDVF2UFS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform float uNeg;\n"
                "uniform float uHigh;\n"
                "void main() {\n"
                "    float r = float(min(uint(uNeg), 16u));\n"
                "    float g = float(uint(uHigh) >> 16u);\n"
                "    uvec2 uv = uvec2(vec2(uNeg, 5.75));\n"
                "    float b = float(uv.x + uv.y);\n"
                "    float a = float(min(uint(-10.0), 16u));\n"
                "    o = vec4(r, g, b, a);\n"
                "}\n";
            if (!runFloatTest(dev, cq, vsLib, kSDVF2UFS,
                              "SDV_FloatToUintNegativeAndHighRange",
                              0.0f, 45776.0f, 5.0f, 0.0f, uboF2U))
                failures++;
        }

        /* Bloop regression: single-vector matrix constructor mat2(vec4) in column-major order. */
        {
            static const char *kMat2FromVec4FS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform vec4 v;\n"
                "void main() {\n"
                "    mat2 m = mat2(v);\n"
                "    o = vec4(m[0][0], m[0][1], m[1][0], m[1][1]);\n"
                "}\n";
            float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            id<MTLBuffer> ubo = [dev newBufferWithBytes:vals
                                                 length:sizeof(vals)
                                                options:MTLResourceStorageModeShared];
            if (!runFloatTest(dev, cq, vsLib, kMat2FromVec4FS,
                              "Bloop_Mat2FromVec4",
                              1.0f, 2.0f, 3.0f, 4.0f, ubo))
                failures++;
        }

        /* FastPBR regression: mat3x4 /= int scalar compound assignment. */
        {
            static const char *kMat3x4DivIntFS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform int tileSamples;\n"
                "void main() {\n"
                "    mat3x4 m = mat3x4(\n"
                "        vec4(4.0, 8.0, 12.0, 16.0),\n"
                "        vec4(20.0, 24.0, 28.0, 32.0),\n"
                "        vec4(36.0, 40.0, 44.0, 48.0));\n"
                "    m /= tileSamples;\n"
                "    o = vec4(m[0][0], m[0][3], m[1][2], m[2][3]);\n"
                "}\n";
            int32_t samples = 4;
            id<MTLBuffer> ubo = [dev newBufferWithBytes:&samples
                                                 length:sizeof(samples)
                                                options:MTLResourceStorageModeShared];
            if (!runFloatTest(dev, cq, vsLib, kMat3x4DivIntFS,
                              "FastPBR_Mat3x4DivAssignInt",
                              1.0f, 4.0f, 7.0f, 12.0f, ubo))
                failures++;
        }

        /* miniature-shader regression: logical XOR ^^ truth table & precedence (|| < ^^ < &&). */
        {
            static const char *kLogicalXorFS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform float a;\n"
                "uniform float b;\n"
                "void main() {\n"
                "    bool t = a > 0.0;\n"
                "    bool f = b > 0.0;\n"
                "    float r = (t ^^ t) ? 1.0 : 0.0;\n"
                "    float g = (t ^^ f) ? 1.0 : 0.0;\n"
                "    float bl = (f || t ^^ t) ? 1.0 : 0.0;\n"
                "    float al = (t && f ^^ t) ? 1.0 : 0.0;\n"
                "    o = vec4(r, g, bl, al);\n"
                "}\n";
            float vals[2] = {1.0f, -1.0f};
            id<MTLBuffer> ubo = [dev newBufferWithBytes:vals
                                                 length:sizeof(vals)
                                                options:MTLResourceStorageModeShared];
            if (!runFloatTest(dev, cq, vsLib, kLogicalXorFS,
                              "Miniature_LogicalXorPrecedence",
                              0.0f, 1.0f, 0.0f, 1.0f, ubo))
                failures++;
        }

        /* Shrimple regression: compound assignment on flattened interface-block output member. */
        {
            static const char *kIfaceCompoundVS =
                "#version 450 core\n"
                "out Block {\n"
                "    layout(location = 0, component = 0) flat vec3 color;\n"
                "} v;\n"
                "void main() {\n"
                "    vec2 p = (gl_VertexID == 0) ? vec2(-1.0, -1.0)\n"
                "           : (gl_VertexID == 1) ? vec2( 3.0, -1.0)\n"
                "                                : vec2(-1.0,  3.0);\n"
                "    v.color = vec3(1.0, 2.0, 3.0);\n"
                "    v.color += vec3(0.5, 1.0, 1.5);\n"
                "    v.color *= 2.0;\n"
                "    gl_Position = vec4(p, 0.0, 1.0);\n"
                "}\n";
            static const char *kIfaceCompoundFS =
                "#version 450 core\n"
                "in Block {\n"
                "    layout(location = 0, component = 0) flat vec3 color;\n"
                "} v;\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "    o = vec4(v.color, 1.0);\n"
                "}\n";
            id<MTLLibrary> cVS = compileToLib(dev, kIfaceCompoundVS, MGL_STAGE_VERTEX,
                                              "Shrimple_Clarity_VS");
            if (!cVS || !runFloatTest(dev, cq, cVS, kIfaceCompoundFS,
                                      "Shrimple_Clarity_IfaceBlockCompoundAndComponent",
                                      3.0f, 6.0f, 9.0f, 1.0f, nil))
                failures++;
        }

        /* Insanity/BSL regression: unwritten `out` parameters preserve caller values
         * instead of folding fast-math terrain lighting to vec3(0). */
        {
            static const char *kOutParamFS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform vec4 uAlbedo;\n"
                "uniform vec4 uParams;\n"
                "void GetMaterials(out float smoothness, out float porosity) {\n"
                "    smoothness = 0.25;\n"
                "}\n"
                "void GetLighting(inout vec3 albedo, out vec3 shadow, float NoL) {\n"
                "    if (NoL > 0.0) shadow = vec3(1.0);\n"
                "    shadow *= 0.5;\n"
                "    albedo *= mix(vec3(0.4), vec3(1.0), shadow * NoL);\n"
                "}\n"
                "void main() {\n"
                "    vec3 albedo = uAlbedo.rgb;\n"
                "    float smoothness = 0.0;\n"
                "    float porosity = 0.5;\n"
                "    GetMaterials(smoothness, porosity);\n"
                "    vec3 shadow = vec3(0.0);\n"
                "    GetLighting(albedo, shadow, uParams.y);\n"
                "    float puddles = (uParams.x > 0.001) ? 0.5 : 0.0;\n"
                "    float pd = 0.5 * porosity + 0.15;\n"
                "    albedo *= 1.0 - (puddles * pd);\n"
                "    o = vec4(sqrt(max(albedo, vec3(0.0))), 1.0);\n"
                "}\n";
            float valsDry[8] = {0.8f, 0.4f, 0.2f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            id<MTLBuffer> uboDry = [dev newBufferWithBytes:valsDry
                                                    length:sizeof(valsDry)
                                                   options:MTLResourceStorageModeShared];
            if (!runFloatTest(dev, cq, vsLib, kOutParamFS,
                              "Insanity_OutParamUnwrittenDry",
                              0.5657f, 0.4000f, 0.2828f, 1.0f, uboDry))
                failures++;

            float valsWet[8] = {0.8f, 0.4f, 0.2f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
            id<MTLBuffer> uboWet = [dev newBufferWithBytes:valsWet
                                                    length:sizeof(valsWet)
                                                   options:MTLResourceStorageModeShared];
            if (!runFloatTest(dev, cq, vsLib, kOutParamFS,
                              "Insanity_OutParamUnwrittenWet",
                              0.5060f, 0.3578f, 0.2530f, 1.0f, uboWet))
                failures++;
        }

        /* Spooklementary/Complementary regression: isnan, isinf, and float self-inequality
         * must survive fast-math (nnan/ninf) on Apple Silicon GPUs so TAA NaN recovery works. */
        {
            static const char *kTaaIsnanFS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform vec4 uColor;\n"
                "uniform vec4 uHistory;\n"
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
                "    vec3 tempColor = uHistory.rgb;\n"
                "    if (tempColor == vec3(0.0) || any(isnan(tempColor))) {\n"
                "        o = vec4(color, 1.0);\n"
                "        return;\n"
                "    }\n"
                "    tempColor = ClipAABB(tempColor, color * 0.5, color * 1.5);\n"
                "    o = vec4(mix(color, tempColor, 0.7), 1.0);\n"
                "}\n";
            float taaVals[8] = {0.6f, 0.5f, 0.4f, 1.0f, 0.2f, NAN, 0.3f, 1.0f};
            id<MTLBuffer> uboTaa = [dev newBufferWithBytes:taaVals
                                                    length:sizeof(taaVals)
                                                   options:MTLResourceStorageModeShared];
            if (!runFloatTest(dev, cq, vsLib, kTaaIsnanFS,
                              "Spooklementary_TAA_IsnanGuardRecoversFromNaN",
                              0.6f, 0.5f, 0.4f, 1.0f, uboTaa))
                failures++;

            static const char *kFpClassFS =
                "#version 330 core\n"
                "layout(location = 0) out vec4 o;\n"
                "uniform vec4 uVals;\n"
                "void main() {\n"
                "    o = vec4(\n"
                "        isnan(uVals.x) ? 1.0 : 0.0,\n"
                "        (isinf(uVals.y) && isinf(uVals.z) && !isinf(uVals.w)) ? 1.0 : 0.0,\n"
                "        (uVals.x != uVals.x && !(uVals.w != uVals.w)) ? 1.0 : 0.0,\n"
                "        isnan(uVals.x) ? 0.75 : uVals.x\n"
                "    );\n"
                "}\n";
            float fpVals[4] = {NAN, INFINITY, -INFINITY, 1.5f};
            id<MTLBuffer> uboFp = [dev newBufferWithBytes:fpVals
                                                   length:sizeof(fpVals)
                                                  options:MTLResourceStorageModeShared];
            if (!runFloatTest(dev, cq, vsLib, kFpClassFS,
                              "Spooklementary_IsnanIsinfSelfNeFastMath",
                              1.0f, 1.0f, 1.0f, 0.75f, uboFp))
                failures++;
        }

        if (failures > 0) {
            fprintf(stderr, "AIR_SHADER_DEFECTS_FAILED (%d)\n", failures);
            return 1;
        }
        printf("AIR_SHADER_DEFECTS_ALL_OK\n");
        return 0;
    }
}
