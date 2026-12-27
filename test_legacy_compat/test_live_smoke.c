/* SPDX-License-Identifier: LGPL-3.0-only
 * End-to-end headless smoke test for MGL v2 packet engine live integration
 * against libmgl.dylib.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include <GL/glcorearb.h>
#include "glm_context.h"
#include "mgl_platform_shell_result.h"
#include "mgl_render_api_engine.h"
#include "mgl_frame_activity.h"
#include "mgl_metal_ref.h"

extern int setenv(const char *name, const char *value, int overwrite);

static GLuint compile_shader(GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);
    GLint ok = 0;
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: shader compile (0x%x): %s\n", (unsigned)type, log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint build_program(void)
{
    static const char *vs_src =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "void main() {\n"
        "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "#version 330 core\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = vec4(0.0, 1.0, 0.0, 1.0);\n"
        "}\n";

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: program link: %s\n", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static GLuint build_color_program(void)
{
    static const char *vs_src =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "layout(location = 1) in vec4 aColor;\n"
        "out vec4 vColor;\n"
        "void main() {\n"
        "  vColor = aColor;\n"
        "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "#version 330 core\n"
        "in vec4 vColor;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = vColor;\n"
        "}\n";

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: color program link: %s\n", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static void pack_stride54_vert(uint8_t *dst, float x, float y,
                               float r, float g, float b, float a)
{
    memset(dst, 0, 54);
    float pos[2] = {x, y};
    float col[4] = {r, g, b, a};
    memcpy(dst + 0, pos, sizeof(pos));
    memcpy(dst + 12, col, sizeof(col));
}

static int test_unaligned_stride54_blit_repack(void)
{
    enum { kStride = 54, kVboBytes = 300 * 1024 };
    GLuint prog = build_color_program();
    if (!prog) return 1;

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, kVboBytes, NULL, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, kStride, (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, kStride, (const void *)12);

    uint8_t triA[3 * kStride];
    uint8_t triB[3 * kStride];
    uint8_t triC[3 * kStride];
    /* A: bottom-left (red) */
    pack_stride54_vert(triA + 0 * kStride, -1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f);
    pack_stride54_vert(triA + 1 * kStride,  0.1f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f);
    pack_stride54_vert(triA + 2 * kStride, -1.0f,  0.1f, 1.0f, 0.0f, 0.0f, 1.0f);
    /* B: right half (green) */
    pack_stride54_vert(triB + 0 * kStride,  0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f);
    pack_stride54_vert(triB + 1 * kStride,  2.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f);
    pack_stride54_vert(triB + 2 * kStride,  0.0f,  2.0f, 0.0f, 1.0f, 0.0f, 1.0f);
    /* C: top-left quadrant (blue) */
    pack_stride54_vert(triC + 0 * kStride, -1.0f,  0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    pack_stride54_vert(triC + 1 * kStride,  0.05f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    pack_stride54_vert(triC + 2 * kStride, -1.0f,  1.5f, 0.0f, 0.0f, 1.0f, 1.0f);

    glUseProgram(prog);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    /* First draw + glFinish seeds mtl->contents() with Triangle A. */
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(triA), triA);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    /* Clear, then update via glBufferSubData (>256KB VBO -> blit path) without
     * glFinish between draws. Repack must read the authoritative CPU shadow,
     * not stale mtl->contents() containing Triangle A. */
    glClear(GL_COLOR_BUFFER_BIT);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(triB), triB);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(triC), triC);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    uint8_t pxB[4] = {0}, pxC[4] = {0}, pxA[4] = {0};
    glReadPixels(48, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pxB);
    glReadPixels(12, 48, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pxC);
    glReadPixels(12, 12, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pxA);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);

    if (pxB[0] > 10 || pxB[1] < 245 || pxB[2] > 10) {
        fprintf(stderr, "FAIL: stride54 triB expected green, got (%u,%u,%u,%u)\n",
                pxB[0], pxB[1], pxB[2], pxB[3]);
        return 1;
    }
    if (pxC[0] > 10 || pxC[1] > 10 || pxC[2] < 245) {
        fprintf(stderr, "FAIL: stride54 triC expected blue, got (%u,%u,%u,%u)\n",
                pxC[0], pxC[1], pxC[2], pxC[3]);
        return 1;
    }
    if (pxA[0] > 10 || pxA[1] > 10 || pxA[2] > 10) {
        fprintf(stderr, "FAIL: stride54 stale triA ghosted at (12,12), got (%u,%u,%u,%u)\n",
                pxA[0], pxA[1], pxA[2], pxA[3]);
        return 1;
    }
    return 0;
}

typedef struct {
    float x, y;
    int32_t r, g, b, a;
} IntColorVert;

static int test_converted_vbo_delete_reuse(void)
{
    GLuint prog = build_color_program();
    if (!prog) return 1;

    IntColorVert red_verts[3] = {
        {-1.0f, -1.0f, INT32_MAX, 0, 0, INT32_MAX},
        { 3.0f, -1.0f, INT32_MAX, 0, 0, INT32_MAX},
        {-1.0f,  3.0f, INT32_MAX, 0, 0, INT32_MAX},
    };
    IntColorVert blue_verts[3] = {
        {-1.0f, -1.0f, 0, 0, INT32_MAX, INT32_MAX},
        { 3.0f, -1.0f, 0, 0, INT32_MAX, INT32_MAX},
        {-1.0f,  3.0f, 0, 0, INT32_MAX, INT32_MAX},
    };

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(red_verts), red_verts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(IntColorVert), (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_INT, GL_TRUE, sizeof(IntColorVert), (const void *)(2 * sizeof(float)));

    glUseProgram(prog);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    uint8_t px1[4] = {0};
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px1);
    if (px1[0] < 245 || px1[1] > 10 || px1[2] > 10) {
        fprintf(stderr, "FAIL: converted vbo first draw expected red, got (%u,%u,%u,%u)\n",
                px1[0], px1[1], px1[2], px1[3]);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        glDeleteProgram(prog);
        return 1;
    }

    glDeleteBuffers(1, &vbo);
    vbo = 0;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(blue_verts), blue_verts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(IntColorVert), (const void *)0);
    glVertexAttribPointer(1, 4, GL_INT, GL_TRUE, sizeof(IntColorVert), (const void *)(2 * sizeof(float)));

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    uint8_t px2[4] = {0};
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px2);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);

    if (px2[0] > 10 || px2[1] > 10 || px2[2] < 245) {
        fprintf(stderr, "FAIL: converted vbo reuse expected blue, got (%u,%u,%u,%u)\n",
                px2[0], px2[1], px2[2], px2[3]);
        return 1;
    }
    return 0;
}

static int test_integer_fbo_blend_no_abort(void)
{
    static const char *vs_src =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "void main() {\n"
        "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "#version 330 core\n"
        "out uvec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = uvec4(7u, 11u, 13u, 17u);\n"
        "}\n";

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 1;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: integer fbo program link: %s\n", log);
        glDeleteProgram(prog);
        return 1;
    }

    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);

    GLuint itex = 0, ifbo = 0;
    glGenTextures(1, &itex);
    glBindTexture(GL_TEXTURE_2D, itex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, 16, 16, 0,
                 GL_RGBA_INTEGER, GL_UNSIGNED_INT, NULL);

    glGenFramebuffers(1, &ifbo);
    glBindFramebuffer(GL_FRAMEBUFFER, ifbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, itex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FAIL: integer FBO incomplete\n");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &ifbo);
        glDeleteTextures(1, &itex);
        glDeleteProgram(prog);
        return 1;
    }

    static const float tri[6] = {
        -1.0f, -1.0f,
         3.0f, -1.0f,
        -1.0f,  3.0f
    };
    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(tri), tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (const void *)0);

    glViewport(0, 0, 16, 16);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    glDisable(GL_BLEND);

    GLenum err = glGetError();
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteFramebuffers(1, &ifbo);
    glDeleteTextures(1, &itex);
    glDeleteProgram(prog);

    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: integer FBO blend GL error 0x%x\n", (unsigned)err);
        return 1;
    }
    return 0;
}

static int test_rt_feedback_r11f_g11f_b10f_no_corruption(void)
{
    static const char *vs_src =
        "#version 330 core\n"
        "layout(location=0) in vec2 aPos;\n"
        "out vec2 vUV;\n"
        "void main() {\n"
        "  vUV = aPos * 0.5 + 0.5;\n"
        "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "#version 330 core\n"
        "in vec2 vUV;\n"
        "uniform sampler2D uColortex4;\n"
        "uniform int uMode;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  vec2 sampleUV = fract(vUV + vec2(0.125, 0.0625));\n"
        "  vec3 s = texture(uColortex4, sampleUV).rgb;\n"
        "  if (uMode == 0) {\n"
        "    FragColor = vec4(s * 0.5 + vec3(0.25, 0.25, 0.25), 1.0);\n"
        "  } else {\n"
        "    FragColor = vec4(s + vec3(0.1, 0.0, 0.0), 1.0);\n"
        "  }\n"
        "}\n";

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 1;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: rt feedback program link: %s\n", log);
        glDeleteProgram(prog);
        return 1;
    }

    const int W = 256;
    const int H = 256;
    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);

    GLuint fbo = 0, tex = 0;
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R11F_G11F_B10F, W, H, 0,
                 GL_RGB, GL_FLOAT, NULL);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FAIL: R11F_G11F_B10F feedback FBO incomplete\n");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
        glDeleteProgram(prog);
        return 1;
    }

    /* 4 horizontal strips covering [0..256]x[0..256] so consecutive draws
     * AND multi-draw share the same feedback snapshot in one render pass. */
    static const float quads[4 * 6 * 2] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -0.5f,
        -1.0f, -1.0f,  1.0f, -0.5f, -1.0f, -0.5f,

        -1.0f, -0.5f,  1.0f, -0.5f,  1.0f,  0.0f,
        -1.0f, -0.5f,  1.0f,  0.0f, -1.0f,  0.0f,

        -1.0f,  0.0f,  1.0f,  0.0f,  1.0f,  0.5f,
        -1.0f,  0.0f,  1.0f,  0.5f, -1.0f,  0.5f,

        -1.0f,  0.5f,  1.0f,  0.5f,  1.0f,  1.0f,
        -1.0f,  0.5f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quads), quads, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (const void *)0);

    glViewport(0, 0, W, H);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "uColortex4"), 0);
    glUniform1i(glGetUniformLocation(prog, "uMode"), 0);

    /* 2 separate draws + 1 multi-draw covering the remaining 2 strips */
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDrawArrays(GL_TRIANGLES, 6, 6);
    GLint firsts[2] = {12, 18};
    GLsizei counts[2] = {6, 6};
    glMultiDrawArrays(GL_TRIANGLES, firsts, counts, 2);

    float *pixels = (float *)malloc((size_t)W * (size_t)H * 4u * sizeof(float));
    if (!pixels) {
        fprintf(stderr, "FAIL: OOM allocating readback buffer\n");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
        glDeleteProgram(prog);
        return 1;
    }

    glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, pixels);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float *p = &pixels[((size_t)y * (size_t)W + (size_t)x) * 4u];
            if (fabsf(p[0] - 0.375f) > 0.02f ||
                fabsf(p[1] - 0.5f) > 0.02f ||
                fabsf(p[2] - 0.625f) > 0.02f) {
                fprintf(stderr,
                        "FAIL: rt feedback pass1 mismatch at (%d,%d): got (%.4f,%.4f,%.4f), expected (0.375,0.500,0.625)\n",
                        x, y, p[0], p[1], p[2]);
                free(pixels);
                glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
                glDeleteVertexArrays(1, &vao);
                glDeleteBuffers(1, &vbo);
                glDeleteFramebuffers(1, &fbo);
                glDeleteTextures(1, &tex);
                glDeleteProgram(prog);
                return 1;
            }
        }
    }

    /* glTextureBarrier() must refresh the snapshot so pass 2 reads pass 1's output. */
    glTextureBarrier();
    glUniform1i(glGetUniformLocation(prog, "uMode"), 1);
    glDrawArrays(GL_TRIANGLES, 0, 24);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, pixels);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float *p = &pixels[((size_t)y * (size_t)W + (size_t)x) * 4u];
            if (fabsf(p[0] - 0.475f) > 0.02f ||
                fabsf(p[1] - 0.5f) > 0.02f ||
                fabsf(p[2] - 0.625f) > 0.02f) {
                fprintf(stderr,
                        "FAIL: rt feedback pass2 after glTextureBarrier mismatch at (%d,%d): got (%.4f,%.4f,%.4f), expected (0.475,0.500,0.625)\n",
                        x, y, p[0], p[1], p[2]);
                free(pixels);
                glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
                glDeleteVertexArrays(1, &vao);
                glDeleteBuffers(1, &vbo);
                glDeleteFramebuffers(1, &fbo);
                glDeleteTextures(1, &tex);
                glDeleteProgram(prog);
                return 1;
            }
        }
    }

    free(pixels);
    GLenum err = glGetError();
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);

    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: rt feedback GL error 0x%x\n", (unsigned)err);
        return 1;
    }
    return 0;
}

static void uma_fill_quad(uint8_t *dst, float x0, float x1, float r, float g, float b)
{
    const float q[4][6] = {
        {x0, -1.0f, r, g, b, 1.0f},
        {x1, -1.0f, r, g, b, 1.0f},
        {x1,  1.0f, r, g, b, 1.0f},
        {x0,  1.0f, r, g, b, 1.0f},
    };
    memcpy(dst, q, sizeof(q));
}

static int test_index_range_cache_many_ibos_and_invalidation(void)
{
    enum { kNumIbos = 96 };
    const size_t kArenaSize = 2u * 1024u * 1024u;
    const size_t kChunkBytes = 64u * 1024u;
    const uint32_t kStride = 6u * sizeof(float);
    const uint32_t kBaseVert1 = 512u * 1024u / kStride;
    const uint32_t kOff1 = kBaseVert1 * kStride;

    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);

    GLuint prog = build_color_program();
    if (!prog) return 1;

    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 64, 32);

    uint8_t *arena = (uint8_t *)calloc(1, kArenaSize);
    uint8_t *stage = (uint8_t *)calloc(1, kChunkBytes);
    if (!arena || !stage) {
        free(arena);
        free(stage);
        return 1;
    }
    uma_fill_quad(arena, -1.0f, 0.0f, 1.0f, 0.0f, 0.0f); /* vertices 0..3: red */
    uma_fill_quad(arena + kOff1, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f); /* kBaseVert1..+3: green */

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)kArenaSize, arena, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, (GLsizei)kStride, (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, (GLsizei)kStride, (const void *)(2 * sizeof(float)));

    GLuint ibos[kNumIbos];
    glGenBuffers(kNumIbos, ibos);
    static const uint16_t small_idx[6] = {0, 1, 2, 0, 2, 3};
    uint16_t med_idx[512];
    for (int j = 0; j < 512; ++j) med_idx[j] = small_idx[j % 6];

    for (int i = 0; i < kNumIbos; ++i) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibos[i]);
        if (i % 2 == 0) {
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(small_idx), small_idx, GL_STATIC_DRAW);
        } else {
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(med_idx), med_idx, GL_STATIC_DRAW);
        }
    }

    glUseProgram(prog);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    /* Warm all 96 distinct IBOs (exceeding old kMaxEntries=64) with small draws. */
    for (int i = 0; i < kNumIbos; ++i) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibos[i]);
        glDrawElementsBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0, 0);
    }
    glFinish();

    /* Exercise cache hits across all 96 IBOs + mid-pass disjoint UMA upload. */
    MGLRenderPerfSnapshot before = {0}, after = {0};
    mglRenderGetPerfSnapshot(&before);

    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < kNumIbos; ++i) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibos[i]);
        const GLsizei cnt = (i % 2 == 0) ? 6 : 300;
        const void *off = (i % 2 == 0) ? (const void *)0 : (const void *)(12 * sizeof(uint16_t));
        glDrawElementsBaseVertex(GL_TRIANGLES, cnt, GL_UNSIGNED_SHORT, off, 0);
    }
    uma_fill_quad(stage, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f); /* blue at kOff1 */
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferSubData(GL_ARRAY_BUFFER, (GLintptr)kOff1, (GLsizeiptr)kChunkBytes, stage);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibos[0]);
    glDrawElementsBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0, (GLint)kBaseVert1);
    glFinish();

    mglRenderGetPerfSnapshot(&after);
    const uint64_t d_uma = after.uma_cpu_buffer_copies - before.uma_cpu_buffer_copies;
    const uint64_t d_blit = after.blit_buffer_copies - before.blit_buffer_copies;

    uint8_t px_left[4] = {0}, px_right[4] = {0};
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_left);
    glReadPixels(48, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_right);

    /* Now invalidate ibos[0] via glBufferSubData so it references kBaseVert1..+3 (blue). */
    uint16_t shifted_idx[6];
    for (int j = 0; j < 6; ++j) shifted_idx[j] = (uint16_t)(small_idx[j] + kBaseVert1);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibos[0]);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof(shifted_idx), shifted_idx);

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElementsBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0, 0);
    glFinish();

    uint8_t px_inv_left[4] = {0}, px_inv_right[4] = {0};
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_inv_left);
    glReadPixels(48, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_inv_right);

    free(arena);
    free(stage);
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(kNumIbos, ibos);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);

    if (px_left[0] < 245 || px_left[2] > 10 || px_right[2] < 245 || px_right[0] > 10) {
        fprintf(stderr, "FAIL: index_range_cache pixels (%u,%u,%u) (%u,%u,%u)\n",
                px_left[0], px_left[1], px_left[2], px_right[0], px_right[1], px_right[2]);
        return 1;
    }
    if (d_uma < 1u || d_blit != 0u) {
        fprintf(stderr, "FAIL: index_range_cache stats uma=%llu blit=%llu\n",
                (unsigned long long)d_uma, (unsigned long long)d_blit);
        return 1;
    }
    if (px_inv_left[0] > 10 || px_inv_left[2] > 10 || px_inv_right[2] < 245) {
        fprintf(stderr, "FAIL: index_range_cache invalidation (%u,%u,%u) (%u,%u,%u)\n",
                px_inv_left[0], px_inv_left[1], px_inv_left[2],
                px_inv_right[0], px_inv_right[1], px_inv_right[2]);
        return 1;
    }
    printf("  [PASS] index_range_cache_many_ibos_and_invalidation (ibos=%d uma=%llu blit=%llu)\n",
           kNumIbos, (unsigned long long)d_uma, (unsigned long long)d_blit);
    return 0;
}

static int test_uma_zero_blit_disjoint_arena_and_copy(void)
{
    const size_t kArenaSize = 2u * 1024u * 1024u;
    const size_t kChunkBytes = 64u * 1024u;
    const uint32_t kStride = 6u * sizeof(float); /* pos2 + color4 */
    const uint32_t kBaseVert1 = 512u * 1024u / kStride;
    const uint32_t kOff1 = kBaseVert1 * kStride;
    const uint32_t kBaseVert2 = 1024u * 1024u / kStride;
    const uint32_t kOff2 = kBaseVert2 * kStride;

    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);

    GLuint prog = build_color_program();
    if (!prog) return 1;

    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 96, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 96, 32);

    uint8_t *arena = (uint8_t *)calloc(1, kArenaSize);
    uint8_t *stage = (uint8_t *)calloc(1, kChunkBytes);
    if (!arena || !stage) {
        free(arena);
        free(stage);
        return 1;
    }

    uma_fill_quad(arena, -1.0f, -1.0f / 3.0f, 1.0f, 0.0f, 0.0f); /* red */

    static const uint16_t indices[6] = {0, 1, 2, 0, 2, 3};

    GLuint vao = 0, vbo = 0, ibo = 0, staging = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)kArenaSize, arena, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, (GLsizei)kStride, (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, (GLsizei)kStride, (const void *)(2 * sizeof(float)));

    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);

    uma_fill_quad(stage, -1.0f / 3.0f, 1.0f / 3.0f, 0.0f, 1.0f, 0.0f); /* green */
    glGenBuffers(1, &staging);
    glBindBuffer(GL_COPY_READ_BUFFER, staging);
    glBufferData(GL_COPY_READ_BUFFER, (GLsizeiptr)kChunkBytes, stage, GL_STREAM_DRAW);

    /* Materialize buffers and IBO before measuring deltas. */
    glUseProgram(prog);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElementsBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0, 0);
    glFinish();

    MGLRenderPerfSnapshot before = {0}, after = {0};
    mglRenderGetPerfSnapshot(&before);

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElementsBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0, 0);

    /* Mid-pass disjoint copy from staging buffer (chunk 1 = green). */
    glBindBuffer(GL_COPY_READ_BUFFER, staging);
    glBindBuffer(GL_COPY_WRITE_BUFFER, vbo);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, kOff1, (GLsizeiptr)kChunkBytes);

    /* Mid-pass disjoint subdata upload (chunk 2 = blue). */
    uma_fill_quad(stage, 1.0f / 3.0f, 1.0f, 0.0f, 0.0f, 1.0f);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferSubData(GL_ARRAY_BUFFER, kOff2, (GLsizeiptr)kChunkBytes, stage);

    const GLsizei counts[3] = {6, 6, 6};
    const void *offs[3] = {(const void *)0, (const void *)0, (const void *)0};
    const GLint base_verts[3] = {0, (GLint)kBaseVert1, (GLint)kBaseVert2};
    glMultiDrawElementsBaseVertex(GL_TRIANGLES, counts, GL_UNSIGNED_SHORT, offs, 3, base_verts);
    glFinish();

    mglRenderGetPerfSnapshot(&after);
    const uint64_t d_uma = after.uma_cpu_buffer_copies - before.uma_cpu_buffer_copies;
    const uint64_t d_blit_buf = after.blit_buffer_copies - before.blit_buffer_copies;

    uint8_t px0[4] = {0}, px1[4] = {0}, px2[4] = {0};
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px0);
    glReadPixels(48, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px1);
    glReadPixels(80, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px2);

    free(arena);
    free(stage);
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &staging);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);

    if (px0[0] < 245 || px0[1] > 10 || px0[2] > 10 ||
        px1[0] > 10 || px1[1] < 245 || px1[2] > 10 ||
        px2[0] > 10 || px2[1] > 10 || px2[2] < 245) {
        fprintf(stderr, "FAIL: uma_disjoint pixels (%u,%u,%u) (%u,%u,%u) (%u,%u,%u)\n",
                px0[0], px0[1], px0[2], px1[0], px1[1], px1[2], px2[0], px2[1], px2[2]);
        return 1;
    }
    if (d_uma < 2u || d_blit_buf != 0u) {
        fprintf(stderr, "FAIL: uma_disjoint stats uma=%llu blitBuf=%llu (want uma>=2, blitBuf==0)\n",
                (unsigned long long)d_uma, (unsigned long long)d_blit_buf);
        return 1;
    }
    printf("  [PASS] uma_zero_blit_disjoint_arena_and_copy (uma=%llu blitBuf=%llu)\n",
           (unsigned long long)d_uma, (unsigned long long)d_blit_buf);
    return 0;
}

static int test_uma_zero_blit_overlapping_write_falls_back(void)
{
    const size_t kArenaSize = 1024u * 1024u;
    const size_t kChunkBytes = 64u * 1024u;
    const uint32_t kStride = 6u * sizeof(float);

    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);

    GLuint prog = build_color_program();
    if (!prog) return 1;

    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 64, 32);

    uint8_t *buf = (uint8_t *)calloc(1, kArenaSize);
    uint8_t *patch = (uint8_t *)calloc(1, kChunkBytes);
    if (!buf || !patch) {
        free(buf);
        free(patch);
        return 1;
    }

    const float red_q[4][6] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    const float green_q[4][6] = {
        {0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {0.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    memcpy(buf, red_q, sizeof(red_q));
    memcpy(patch, green_q, sizeof(green_q));
    static const uint16_t indices[6] = {0, 1, 2, 0, 2, 3};

    GLuint vao = 0, vbo = 0, ibo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)kArenaSize, buf, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, (GLsizei)kStride, (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, (GLsizei)kStride, (const void *)(2 * sizeof(float)));
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);

    /* Materialize resources first. */
    glUseProgram(prog);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
    glFinish();

    MGLRenderPerfSnapshot before = {0}, after = {0};
    mglRenderGetPerfSnapshot(&before);

    glClear(GL_COLOR_BUFFER_BIT);
    /* Draw 0 reads [0..64KB) (red) into left half. */
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
    /* Overwrite overlapping [0..64KB) with green in the SAME CB (no glFinish). */
    glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)kChunkBytes, patch);
    /* Draw 1 reads [0..64KB) (green) into right half. */
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
    glFinish();

    mglRenderGetPerfSnapshot(&after);
    const uint64_t d_blit_buf = after.blit_buffer_copies - before.blit_buffer_copies;

    uint8_t px_l[4] = {0}, px_r[4] = {0};
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_l);
    glReadPixels(48, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_r);

    free(buf);
    free(patch);
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);

    if (px_l[0] < 245 || px_l[1] > 10 || px_r[0] > 10 || px_r[1] < 245) {
        fprintf(stderr, "FAIL: uma_overlap pixels left=(%u,%u,%u) right=(%u,%u,%u)\n",
                px_l[0], px_l[1], px_l[2], px_r[0], px_r[1], px_r[2]);
        return 1;
    }
    if (d_blit_buf < 1u) {
        fprintf(stderr, "FAIL: uma_overlap expected blitBuf>=1, got %llu\n",
                (unsigned long long)d_blit_buf);
        return 1;
    }
    printf("  [PASS] uma_zero_blit_overlapping_write_falls_back (blitBuf=%llu)\n",
           (unsigned long long)d_blit_buf);
    return 0;
}

static GLuint build_compute_write_program(void)
{
    static const char *cs_src =
        "#version 430 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer OutBuf {\n"
        "  uint val;\n"
        "} out_buf;\n"
        "void main() {\n"
        "  out_buf.val = 0x12345678u;\n"
        "}\n";
    GLuint cs = compile_shader(GL_COMPUTE_SHADER, cs_src);
    if (!cs) return 0;
    GLuint prog = glCreateProgram();
    glAttachShader(prog, cs);
    glLinkProgram(prog);
    glDeleteShader(cs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: compute link: %s\n", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static int test_uma_zero_blit_ssbo_write_then_copy_hazard(void)
{
    GLuint prog = build_compute_write_program();
    if (!prog) return 1;

    GLuint bufs[2] = {0, 0};
    glGenBuffers(2, bufs);
    const uint32_t init_zero[16] = {0};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(init_zero), init_zero, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_COPY_WRITE_BUFFER, bufs[1]);
    glBufferData(GL_COPY_WRITE_BUFFER, sizeof(init_zero), init_zero, GL_DYNAMIC_DRAW);

    /* Ensure backing resources exist for BOTH A and B before measuring. */
    glUseProgram(prog);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);
    glDispatchCompute(1, 1, 1);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[1]);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();

    /* Reset A and B to zero and drain. */
    const uint32_t zero_val = 0u;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, 0, sizeof(init_zero),
                         GL_RED_INTEGER, GL_UNSIGNED_INT, &zero_val);
    glBindBuffer(GL_COPY_WRITE_BUFFER, bufs[1]);
    glClearBufferSubData(GL_COPY_WRITE_BUFFER, GL_R32UI, 0, sizeof(init_zero),
                         GL_RED_INTEGER, GL_UNSIGNED_INT, &zero_val);
    glFinish();

    MGLRenderPerfSnapshot before = {0}, after = {0};
    mglRenderGetPerfSnapshot(&before);

    /* Compute writes 0x12345678u to A, then immediately copy A -> B in same CB. */
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    glBindBuffer(GL_COPY_READ_BUFFER, bufs[0]);
    glBindBuffer(GL_COPY_WRITE_BUFFER, bufs[1]);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizeof(uint32_t));
    glFinish();

    mglRenderGetPerfSnapshot(&after);
    const uint64_t d_blit_buf = after.blit_buffer_copies - before.blit_buffer_copies;

    uint32_t out_val = 0u;
    glBindBuffer(GL_COPY_WRITE_BUFFER, bufs[1]);
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(out_val), &out_val);

    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);

    if (out_val != 0x12345678u) {
        fprintf(stderr, "FAIL: uma_ssbo_copy got=0x%08x want=0x12345678\n", out_val);
        return 1;
    }
    if (d_blit_buf < 1u) {
        fprintf(stderr, "FAIL: uma_ssbo_copy expected blitBuf>=1, got %llu\n",
                (unsigned long long)d_blit_buf);
        return 1;
    }
    printf("  [PASS] uma_zero_blit_ssbo_write_then_copy_hazard (blitBuf=%llu)\n",
           (unsigned long long)d_blit_buf);
    return 0;
}

static int test_uma_zero_blit_clear_buffer_idle_vs_busy(void)
{
    const size_t kSize = 1024u * 1024u;
    GLuint prog = build_compute_write_program();
    if (!prog) return 1;

    uint8_t *init_buf = (uint8_t *)malloc(kSize);
    if (!init_buf) return 1;
    memset(init_buf, 0x5Au, kSize);

    GLuint buf = 0;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)kSize, init_buf, GL_DYNAMIC_DRAW);
    free(init_buf);

    /* Materialize MTLBuffer and let GPU go idle. */
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();

    MGLRenderPerfSnapshot before = {0}, after = {0};
    mglRenderGetPerfSnapshot(&before);

    const uint32_t zero_val = 0u;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, 0, 65536,
                         GL_RED_INTEGER, GL_UNSIGNED_INT, &zero_val);
    glFinish();

    mglRenderGetPerfSnapshot(&after);
    const uint64_t idle_uma = after.uma_cpu_buffer_copies - before.uma_cpu_buffer_copies;
    const uint64_t idle_blit = after.blit_buffer_copies - before.blit_buffer_copies;

    uint32_t sample[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(uint32_t), &sample[0]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 65536, sizeof(uint32_t), &sample[1]);
    if (sample[0] != 0u || sample[1] != 0x5A5A5A5Au) {
        fprintf(stderr, "FAIL: uma_clear idle data sample=(0x%08x, 0x%08x)\n",
                sample[0], sample[1]);
        glDeleteBuffers(1, &buf);
        glDeleteProgram(prog);
        return 1;
    }
    if (idle_uma < 1u || idle_blit != 0u) {
        fprintf(stderr, "FAIL: uma_clear idle stats uma=%llu blitBuf=%llu\n",
                (unsigned long long)idle_uma, (unsigned long long)idle_blit);
        glDeleteBuffers(1, &buf);
        glDeleteProgram(prog);
        return 1;
    }

    /* Busy case: compute writes sentinel, then clear [0..64KB) in same CB. */
    mglRenderGetPerfSnapshot(&before);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, 0, 65536,
                         GL_RED_INTEGER, GL_UNSIGNED_INT, &zero_val);
    glFinish();

    mglRenderGetPerfSnapshot(&after);
    const uint64_t busy_blit = after.blit_buffer_copies - before.blit_buffer_copies;
    uint32_t busy_val = 0xFFFFFFFFu;
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(busy_val), &busy_val);

    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);

    if (busy_val != 0u || busy_blit < 1u) {
        fprintf(stderr, "FAIL: uma_clear busy val=0x%08x blitBuf=%llu\n",
                busy_val, (unsigned long long)busy_blit);
        return 1;
    }
    printf("  [PASS] uma_zero_blit_clear_buffer_idle_vs_busy (idleUma=%llu busyBlit=%llu)\n",
           (unsigned long long)idle_uma, (unsigned long long)busy_blit);
    return 0;
}

static int test_gl46_spec_review_fixes(void)
{
    extern void glNamedBufferPageCommitmentARB(GLuint buffer, GLintptr offset,
                                               GLsizeiptr size, GLboolean commit);
    extern void glNamedBufferPageCommitmentEXT(GLuint buffer, GLintptr offset,
                                               GLsizeiptr size, GLboolean commit);
    extern void glDebugMessageCallbackKHR(GLDEBUGPROC callback, const void *userParam);
    extern void glObjectLabelKHR(GLenum identifier, GLuint name, GLsizei length,
                                 const GLchar *label);

    while (glGetError() != GL_NO_ERROR) {
    }

    /* §1.1: GL_NUM_PROGRAM_BINARY_FORMATS must be 0 when GetProgramBinary is unsupported. */
    GLint num_bin_formats = -1;
    glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &num_bin_formats);
    if (num_bin_formats != 0 || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review GL_NUM_PROGRAM_BINARY_FORMATS=%d\n", num_bin_formats);
        return 1;
    }

    /* §1.3: GL_ARB_gl_spirv must be advertised in GL_EXTENSIONS. */
    GLint num_ext = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &num_ext);
    int found_spirv = 0;
    for (GLint i = 0; i < num_ext; i++) {
        const char *ext = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (ext && strcmp(ext, "GL_ARB_gl_spirv") == 0) {
            found_spirv = 1;
            break;
        }
    }
    if (!found_spirv || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review GL_ARB_gl_spirv not advertised (num_ext=%d)\n", num_ext);
        return 1;
    }

    /* §1.4 & §1.5: ARB/EXT named sparse commitment and KHR_debug aliases exported & functional. */
    glNamedBufferPageCommitmentARB(999999u, 0, 0, GL_TRUE);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glNamedBufferPageCommitmentARB expected GL_INVALID_OPERATION\n");
        return 1;
    }
    glNamedBufferPageCommitmentEXT(999999u, 0, 0, GL_TRUE);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glNamedBufferPageCommitmentEXT expected GL_INVALID_OPERATION\n");
        return 1;
    }
    glDebugMessageCallbackKHR(NULL, NULL);
    if (glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review glDebugMessageCallbackKHR failed\n");
        return 1;
    }

    /* §2.1 & §2.2: glBufferData(size<0) & glBufferSubData invalid args must not mutate buffer. */
    GLuint buf = 0;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    const uint32_t init_words[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    glBufferData(GL_ARRAY_BUFFER, sizeof(init_words), init_words, GL_STATIC_DRAW);

    glObjectLabelKHR(GL_BUFFER, buf, -1, "spec-test-buf");
    if (glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review glObjectLabelKHR failed\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    char label_out[64] = {0};
    GLsizei label_len = 0;
    glGetObjectLabel(GL_BUFFER, buf, (GLsizei)sizeof(label_out), &label_len, label_out);
    if (glGetError() != GL_NO_ERROR || strcmp(label_out, "spec-test-buf") != 0) {
        fprintf(stderr, "FAIL: spec_review glObjectLabelKHR readback '%s'\n", label_out);
        glDeleteBuffers(1, &buf);
        return 1;
    }

    uint32_t scratch = 0xDEADBEEFu;
    glBufferData(GL_ARRAY_BUFFER, -1, NULL, GL_STATIC_DRAW);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glBufferData(-1) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glBufferSubData(GL_ARRAY_BUFFER, -4, 4, &scratch);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glBufferSubData(offset=-4) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glBufferSubData(GL_ARRAY_BUFFER, 0, -4, &scratch);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glBufferSubData(size=-4) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glBufferSubData(GL_ARRAY_BUFFER, 0, 4, NULL);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glBufferSubData(data=NULL) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glBufferSubData(GL_ARRAY_BUFFER, 12, 8, &scratch);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glBufferSubData(OOB) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    uint32_t check_words[4] = {0};
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(check_words), check_words);
    if (memcmp(init_words, check_words, sizeof(init_words)) != 0) {
        fprintf(stderr, "FAIL: spec_review buffer mutated after invalid BufferData/SubData\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }

    /* §2.3: glTex{,Sub}Image{1D,2D,3D} invalid target must return early without crash. */
    uint8_t px[4] = {1, 2, 3, 4};
    glTexImage1D(GL_ARRAY_BUFFER, 0, GL_RGBA8, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glTexImage1D(bad target) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glTexImage2D(GL_ARRAY_BUFFER, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glTexImage2D(bad target) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glTexImage3D(GL_ARRAY_BUFFER, 0, GL_RGBA8, 1, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glTexImage3D(bad target) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glTexSubImage1D(GL_ARRAY_BUFFER, 0, 0, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glTexSubImage1D(bad target) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glTexSubImage2D(GL_ARRAY_BUFFER, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glTexSubImage2D(bad target) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glTexSubImage3D(GL_ARRAY_BUFFER, 0, 0, 0, 0, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glTexSubImage3D(bad target) error\n");
        glDeleteBuffers(1, &buf);
        return 1;
    }

    /* §2.4: glMultiDrawArrays with VAO 0 must generate GL_INVALID_OPERATION. */
    GLint prev_vao = 0;
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prev_vao);
    glBindVertexArray(0);
    GLint firsts[1] = {0};
    GLsizei counts[1] = {3};
    glMultiDrawArrays(GL_TRIANGLES, firsts, counts, 1);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glMultiDrawArrays(vao=0) error\n");
        glBindVertexArray((GLuint)prev_vao);
        glDeleteBuffers(1, &buf);
        return 1;
    }

    /* §2.5: VertexAttrib{,I,L}Pointer with invalid type must preserve prior attrib state. */
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, (const void *)0);
    if (glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review valid glVertexAttribPointer setup\n");
        glBindVertexArray((GLuint)prev_vao);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glVertexAttribPointer(0, 2, GL_TEXTURE_2D, GL_FALSE, 8, (const void *)0);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glVertexAttribPointer(bad type) error\n");
        glBindVertexArray((GLuint)prev_vao);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glVertexAttribIPointer(0, 2, GL_FLOAT, 8, (const void *)0);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glVertexAttribIPointer(bad type) error\n");
        glBindVertexArray((GLuint)prev_vao);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glVertexAttribLPointer(0, 2, GL_FLOAT, 8, (const void *)0);
    if (glGetError() != GL_INVALID_ENUM) {
        fprintf(stderr, "FAIL: spec_review glVertexAttribLPointer(bad type) error\n");
        glBindVertexArray((GLuint)prev_vao);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &buf);
        return 1;
    }
    GLint attrib_size = 0, attrib_type = 0;
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_SIZE, &attrib_size);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_TYPE, &attrib_type);
    if (attrib_size != 3 || attrib_type != GL_FLOAT) {
        fprintf(stderr, "FAIL: spec_review attrib state mutated size=%d type=0x%x\n",
                attrib_size, (unsigned)attrib_type);
        glBindVertexArray((GLuint)prev_vao);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &buf);
        return 1;
    }
    glBindVertexArray((GLuint)prev_vao);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &buf);

    /* §2.6 & §2.18: glFramebufferParameteri negative value preserves state;
     * empty named FBO reports 0 for RED/DEPTH/STENCIL bits. */
    GLint prev_fbo = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prev_fbo);
    GLuint empty_fbo = 0;
    glGenFramebuffers(1, &empty_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, empty_fbo);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, 32);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT, 16);
    if (glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review valid glFramebufferParameteri failed\n");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &empty_fbo);
        return 1;
    }
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, -1);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glFramebufferParameteri(width=-1) error\n");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &empty_fbo);
        return 1;
    }
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT, -2);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glFramebufferParameteri(height=-2) error\n");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &empty_fbo);
        return 1;
    }
    GLint def_w = 0, def_h = 0;
    glGetFramebufferParameteriv(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, &def_w);
    glGetFramebufferParameteriv(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT, &def_h);
    if (def_w != 32 || def_h != 16) {
        fprintf(stderr, "FAIL: spec_review FBO default dims mutated (%d,%d)\n", def_w, def_h);
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &empty_fbo);
        return 1;
    }
    GLint r_bits = -1, d_bits = -1, s_bits = -1;
    glGetIntegerv(0x0D52u /* GL_RED_BITS */, &r_bits);
    glGetIntegerv(0x0D56u /* GL_DEPTH_BITS */, &d_bits);
    glGetIntegerv(0x0D57u /* GL_STENCIL_BITS */, &s_bits);
    if (r_bits != 0 || d_bits != 0 || s_bits != 0 || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review empty named FBO bits=(%d,%d,%d)\n",
                r_bits, d_bits, s_bits);
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &empty_fbo);
        return 1;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteFramebuffers(1, &empty_fbo);

    /* §2.7 & §2.8: AttachShader/DetachShader/ValidateProgram error distinction
     * and ValidateProgram sampler unit type conflict detection. */
    static const char *vs_src =
        "#version 330 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *fs_src =
        "#version 330 core\n"
        "uniform sampler2D uTex2D;\n"
        "uniform sampler3D uTex3D;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = texture(uTex2D, vec2(0.5)) + texture(uTex3D, vec3(0.5));\n"
        "}\n";
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    GLuint prog = glCreateProgram();
    if (!vs || !fs || !prog) {
        fprintf(stderr, "FAIL: spec_review shader/program setup\n");
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        if (prog) glDeleteProgram(prog);
        return 1;
    }
    glAttachShader(999999u, vs);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glAttachShader(bad prog) expected INVALID_VALUE\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glAttachShader(vs, vs);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glAttachShader(shader as prog) expected INVALID_OPERATION\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glAttachShader(prog, 999999u);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glAttachShader(bad shader) expected INVALID_VALUE\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glAttachShader(prog, prog);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glAttachShader(prog as shader) expected INVALID_OPERATION\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glDetachShader(999999u, vs);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glDetachShader(bad prog) expected INVALID_VALUE\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glDetachShader(vs, vs);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glDetachShader(shader as prog) expected INVALID_OPERATION\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glDetachShader(prog, 999999u);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glDetachShader(bad shader) expected INVALID_VALUE\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glDetachShader(prog, prog);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glDetachShader(prog as shader) expected INVALID_OPERATION\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glValidateProgram(999999u);
    if (glGetError() != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glValidateProgram(bad prog) expected INVALID_VALUE\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glValidateProgram(vs);
    if (glGetError() != GL_INVALID_OPERATION) {
        fprintf(stderr, "FAIL: spec_review glValidateProgram(shader) expected INVALID_OPERATION\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }

    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    GLint link_ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &link_ok);
    if (!link_ok) {
        fprintf(stderr, "FAIL: spec_review sampler conflict program failed to link\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    /* Both samplers default to texture unit 0 -> different target types must fail validation. */
    GLint valid_status = -1;
    glValidateProgram(prog);
    glGetProgramiv(prog, GL_VALIDATE_STATUS, &valid_status);
    if (valid_status != GL_FALSE) {
        fprintf(stderr, "FAIL: spec_review ValidateProgram missed sampler type conflict on unit 0\n");
        glDeleteShader(vs); glDeleteShader(fs); glDeleteProgram(prog);
        return 1;
    }
    glUseProgram(prog);
    GLint loc2d = glGetUniformLocation(prog, "uTex2D");
    GLint loc3d = glGetUniformLocation(prog, "uTex3D");
    glUniform1i(loc2d, 0);
    glUniform1i(loc3d, 1);
    glValidateProgram(prog);
    glGetProgramiv(prog, GL_VALIDATE_STATUS, &valid_status);
    glUseProgram(0);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteProgram(prog);
    if (valid_status != GL_TRUE || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: spec_review ValidateProgram failed after separating sampler units\n");
        return 1;
    }

    /* §2.12: glClientWaitSync invalid flags must set GL_INVALID_VALUE and return GL_WAIT_FAILED. */
    GLsync sync = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!sync) {
        fprintf(stderr, "FAIL: spec_review glFenceSync returned NULL\n");
        return 1;
    }
    GLenum wait_res = glClientWaitSync(sync, 0xDEADBEEFu, 0);
    GLenum wait_err = glGetError();
    glDeleteSync(sync);
    if (wait_res != GL_WAIT_FAILED || wait_err != GL_INVALID_VALUE) {
        fprintf(stderr, "FAIL: spec_review glClientWaitSync bad flags res=0x%x err=0x%x\n",
                (unsigned)wait_res, (unsigned)wait_err);
        return 1;
    }

    printf("  [PASS] gl46_spec_review_fixes\n");
    return 0;
}

static int test_deferred_clear_aliased_sample_view(void)
{
    /* Regression test for Visual Vibrance green-screen bug:
     * GL_RGB16F uses an RGBA16Float base MTLTexture for FBO attachment/clear
     * and a separate swizzled (R,G,B,1) sample_view MTLTexture (distinct
     * MGLResourceId) for shader sampling.  Executor pending-clear materialization
     * and StoreActionDontCare lookahead MUST resolve underlying texture aliasing. */
    static const char *cs_src =
        "#version 430 core\n"
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(binding = 0) uniform sampler2D uTex;\n"
        "layout(std430, binding = 0) buffer OutBuf { vec4 outColor; };\n"
        "void main() {\n"
        "  outColor = texture(uTex, vec2(0.5, 0.5));\n"
        "}\n";
    static const char *vs_fsq =
        "#version 330 core\n"
        "void main() {\n"
        "  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0,\n"
        "                (gl_VertexID == 2) ? 3.0 : -1.0);\n"
        "  gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_sample =
        "#version 330 core\n"
        "uniform sampler2D uTex;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = texture(uTex, vec2(0.5, 0.5));\n"
        "}\n";
    static const char *fs_const =
        "#version 330 core\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = vec4(0.5, 0.25, 0.75, 1.0);\n"
        "}\n";

    GLuint cs = compile_shader(GL_COMPUTE_SHADER, cs_src);
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_fsq);
    GLuint fss = compile_shader(GL_FRAGMENT_SHADER, fs_sample);
    GLuint fsc = compile_shader(GL_FRAGMENT_SHADER, fs_const);
    if (!cs || !vs || !fss || !fsc) {
        if (cs) glDeleteShader(cs);
        if (vs) glDeleteShader(vs);
        if (fss) glDeleteShader(fss);
        if (fsc) glDeleteShader(fsc);
        return 1;
    }

    GLuint prog_cs = glCreateProgram();
    glAttachShader(prog_cs, cs);
    glLinkProgram(prog_cs);
    GLuint prog_sample = glCreateProgram();
    glAttachShader(prog_sample, vs);
    glAttachShader(prog_sample, fss);
    glLinkProgram(prog_sample);
    GLuint prog_const = glCreateProgram();
    glAttachShader(prog_const, vs);
    glAttachShader(prog_const, fsc);
    glLinkProgram(prog_const);
    glDeleteShader(cs);
    glDeleteShader(vs);
    glDeleteShader(fss);
    glDeleteShader(fsc);

    GLint ok1 = 0, ok2 = 0, ok3 = 0;
    glGetProgramiv(prog_cs, GL_LINK_STATUS, &ok1);
    glGetProgramiv(prog_sample, GL_LINK_STATUS, &ok2);
    glGetProgramiv(prog_const, GL_LINK_STATUS, &ok3);
    if (!ok1 || !ok2 || !ok3) {
        fprintf(stderr, "FAIL: aliased_sample_view program link failed\n");
        glDeleteProgram(prog_cs);
        glDeleteProgram(prog_sample);
        glDeleteProgram(prog_const);
        return 1;
    }

    GLuint tex_rgb = 0, tex_out = 0;
    glGenTextures(1, &tex_rgb);
    glBindTexture(GL_TEXTURE_2D, tex_rgb);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB16F, 16, 16, 0, GL_RGB, GL_HALF_FLOAT, NULL);

    glGenTextures(1, &tex_out);
    glBindTexture(GL_TEXTURE_2D, tex_out);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 16, 16, 0, GL_RGBA, GL_HALF_FLOAT, NULL);

    GLuint fbos[2] = {0, 0};
    glGenFramebuffers(2, fbos);
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_rgb, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[1]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_out, 0);

    GLuint ssbo = 0, empty_vao = 0;
    const float ssbo_init[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(ssbo_init), ssbo_init, GL_DYNAMIC_DRAW);
    glGenVertexArrays(1, &empty_vao);

    glViewport(0, 0, 16, 16);
    glUseProgram(prog_sample);
    glUniform1i(glGetUniformLocation(prog_sample, "uTex"), 0);

    /* Prime tex_rgb with sentinel color and drain. */
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
    glClearColor(0.125f, 0.25f, 0.375f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();

    /* Case 1: Deferred glClear on GL_RGB16F base -> immediately sample via compute
     * shader (uses swizzled sample_view resource ID) in the SAME chunk. */
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
    glClearColor(0.75f, 0.50f, 0.25f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_rgb);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glUseProgram(prog_cs);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    glFinish();

    float cs_out[4] = {0};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(cs_out), cs_out);
    if (fabsf(cs_out[0] - 0.75f) > 0.02f || fabsf(cs_out[1] - 0.50f) > 0.02f ||
        fabsf(cs_out[2] - 0.25f) > 0.02f || fabsf(cs_out[3] - 1.0f) > 0.02f) {
        fprintf(stderr, "FAIL: aliased_sample_view Case1(compute) got=(%.4f,%.4f,%.4f,%.4f) want=(0.75,0.50,0.25,1.0)\n",
                cs_out[0], cs_out[1], cs_out[2], cs_out[3]);
        goto fail;
    }

    /* Case 2: Deferred glClear on GL_RGB16F base -> immediately sample in a
     * render pass targeting another FBO in the SAME chunk. */
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
    glClearColor(0.25f, 0.75f, 0.50f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindFramebuffer(GL_FRAMEBUFFER, fbos[1]);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_rgb);
    glBindVertexArray(empty_vao);
    glUseProgram(prog_sample);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    float rp_out[4] = {0};
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[1]);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_FLOAT, rp_out);
    if (fabsf(rp_out[0] - 0.25f) > 0.02f || fabsf(rp_out[1] - 0.75f) > 0.02f ||
        fabsf(rp_out[2] - 0.50f) > 0.02f || fabsf(rp_out[3] - 1.0f) > 0.02f) {
        fprintf(stderr, "FAIL: aliased_sample_view Case2(render) got=(%.4f,%.4f,%.4f,%.4f) want=(0.25,0.75,0.50,1.0)\n",
                rp_out[0], rp_out[1], rp_out[2], rp_out[3]);
        goto fail;
    }

    /* Case 3: StoreActionDontCare lookahead — draw into GL_RGB16F, sample via
     * sample_view in next pass, then clear GL_RGB16F base in the SAME chunk.
     * Lookahead must see the aliased sample read and NOT discard the draw store. */
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(empty_vao);
    glUseProgram(prog_const);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindFramebuffer(GL_FRAMEBUFFER, fbos[1]);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_rgb);
    glUseProgram(prog_sample);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();

    float dc_out[4] = {0};
    glBindFramebuffer(GL_FRAMEBUFFER, fbos[1]);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_FLOAT, dc_out);
    if (fabsf(dc_out[0] - 0.50f) > 0.02f || fabsf(dc_out[1] - 0.25f) > 0.02f ||
        fabsf(dc_out[2] - 0.75f) > 0.02f || fabsf(dc_out[3] - 1.0f) > 0.02f) {
        fprintf(stderr, "FAIL: aliased_sample_view Case3(dontcare) got=(%.4f,%.4f,%.4f,%.4f) want=(0.50,0.25,0.75,1.0)\n",
                dc_out[0], dc_out[1], dc_out[2], dc_out[3]);
        goto fail;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteVertexArrays(1, &empty_vao);
    glDeleteBuffers(1, &ssbo);
    glDeleteFramebuffers(2, fbos);
    glDeleteTextures(1, &tex_rgb);
    glDeleteTextures(1, &tex_out);
    glDeleteProgram(prog_cs);
    glDeleteProgram(prog_sample);
    glDeleteProgram(prog_const);
    printf("  [PASS] deferred_clear_aliased_sample_view\n");
    return 0;

fail:
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteVertexArrays(1, &empty_vao);
    glDeleteBuffers(1, &ssbo);
    glDeleteFramebuffers(2, fbos);
    glDeleteTextures(1, &tex_rgb);
    glDeleteTextures(1, &tex_out);
    glDeleteProgram(prog_cs);
    glDeleteProgram(prog_sample);
    glDeleteProgram(prog_const);
    return 1;
}

static int test_p0_2_streaming_convert_zero_newbuffer(void)
{
    static const char *vs_int_src =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "layout(location = 1) in ivec3 aIntColor;\n"
        "out vec3 vColor;\n"
        "void main() {\n"
        "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "  vColor = vec3(aIntColor) / 255.0;\n"
        "}\n";
    static const char *fs_rgb_src =
        "#version 330 core\n"
        "in vec3 vColor;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = vec4(vColor, 1.0);\n"
        "}\n";

    static const char *vs_dbl_src =
        "#version 410 core\n"
        "layout(location = 0) in dvec2 aPos;\n"
        "layout(location = 1) in vec4 aColor;\n"
        "out vec3 vColor;\n"
        "void main() {\n"
        "  gl_Position = vec4(vec2(aPos), 0.0, 1.0);\n"
        "  vColor = aColor.rgb;\n"
        "}\n";

    GLuint vs_int = compile_shader(GL_VERTEX_SHADER, vs_int_src);
    GLuint fs_rgb = compile_shader(GL_FRAGMENT_SHADER, fs_rgb_src);
    GLuint vs_dbl = compile_shader(GL_VERTEX_SHADER, vs_dbl_src);
    if (!vs_int || !fs_rgb || !vs_dbl) {
        if (vs_int) glDeleteShader(vs_int);
        if (fs_rgb) glDeleteShader(fs_rgb);
        if (vs_dbl) glDeleteShader(vs_dbl);
        return 1;
    }
    GLuint prog_int = glCreateProgram();
    glAttachShader(prog_int, vs_int);
    glAttachShader(prog_int, fs_rgb);
    glLinkProgram(prog_int);
    GLint ok = 0;
    glGetProgramiv(prog_int, GL_LINK_STATUS, &ok);
    if (!ok) {
        fprintf(stderr, "FAIL: p0_2 int program link failed\n");
        glDeleteShader(vs_int);
        glDeleteShader(fs_rgb);
        glDeleteShader(vs_dbl);
        glDeleteProgram(prog_int);
        return 1;
    }

    GLuint prog_dbl = glCreateProgram();
    glAttachShader(prog_dbl, vs_dbl);
    glAttachShader(prog_dbl, fs_rgb);
    glLinkProgram(prog_dbl);
    glGetProgramiv(prog_dbl, GL_LINK_STATUS, &ok);
    glDeleteShader(vs_int);
    glDeleteShader(fs_rgb);
    glDeleteShader(vs_dbl);
    if (!ok) {
        fprintf(stderr, "FAIL: p0_2 dbl program link failed\n");
        glDeleteProgram(prog_int);
        glDeleteProgram(prog_dbl);
        return 1;
    }

    /* 54-byte unaligned vertex matching Iris entity layout with GL_SHORT->ivec3. */
    typedef struct {
        float x, y;
        uint16_t c[3];
        uint8_t pad[40];
    } __attribute__((packed)) StreamEntityVert;
    _Static_assert(sizeof(StreamEntityVert) == 54, "expected 54-byte stride");

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, 3 * (GLsizeiptr)sizeof(StreamEntityVert), NULL, GL_STREAM_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 54, (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribIPointer(1, 3, GL_UNSIGNED_SHORT, 54, (const void *)8);

    glUseProgram(prog_int);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glViewport(0, 0, 64, 64);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();

    /* 1. GL_STREAM_DRAW: 10 draws in one frame with SubData updates between draws. */
    mglResetPerfCounters();
    for (int i = 0; i < 10; ++i) {
        uint16_t r = (uint16_t)(25 * i + 10);
        uint16_t g = (uint16_t)(250 - 20 * i);
        uint16_t b = (uint16_t)(15 * i + 30);
        StreamEntityVert v[3];
        memset(v, 0, sizeof(v));
        v[0].x = -1.0f; v[0].y = -1.0f;
        v[1].x =  3.0f; v[1].y = -1.0f;
        v[2].x = -1.0f; v[2].y =  3.0f;
        for (int k = 0; k < 3; ++k) {
            v[k].c[0] = r; v[k].c[1] = g; v[k].c[2] = b;
        }
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(v), v);
        glViewport(i * 6, 0, 6, 6);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glFinish();
    MGLPerfCounters c_stream = mglSnapshotPerfCounters();

    for (int i = 0; i < 10; ++i) {
        uint8_t px[4] = {0};
        glReadPixels(i * 6 + 3, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        int er = 25 * i + 10;
        int eg = 250 - 20 * i;
        int eb = 15 * i + 30;
        if (abs((int)px[0] - er) > 2 || abs((int)px[1] - eg) > 2 || abs((int)px[2] - eb) > 2) {
            fprintf(stderr, "FAIL: p0_2 stream tile %d got (%u,%u,%u) expected (%d,%d,%d)\n",
                    i, px[0], px[1], px[2], er, eg, eb);
            glDeleteVertexArrays(1, &vao);
            glDeleteBuffers(1, &vbo);
            glDeleteProgram(prog_int);
            glDeleteProgram(prog_dbl);
            return 1;
        }
    }
    if (mglPerfSummaryEnabled() && c_stream.convert_cache_create != 0u) {
        fprintf(stderr, "FAIL: p0_2 GL_STREAM_DRAW created %llu converted buffers (expected 0)\n",
                (unsigned long long)c_stream.convert_cache_create);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        glDeleteProgram(prog_int);
        glDeleteProgram(prog_dbl);
        return 1;
    }

    /* 2. GL_DYNAMIC_DRAW: warmup 2 draws (may populate/promote), then 8 more draws = 0 creates,
     * plus unchanged double-draw = cache hit. */
    GLuint dyn_vbo = 0;
    glGenBuffers(1, &dyn_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, dyn_vbo);
    glBufferData(GL_ARRAY_BUFFER, 3 * (GLsizeiptr)sizeof(StreamEntityVert), NULL, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 54, (const void *)0);
    glVertexAttribIPointer(1, 3, GL_UNSIGNED_SHORT, 54, (const void *)8);

    glViewport(0, 0, 64, 64);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 2; ++i) {
        StreamEntityVert v[3];
        memset(v, 0, sizeof(v));
        v[0].x = -1.0f; v[0].y = -1.0f;
        v[1].x =  3.0f; v[1].y = -1.0f;
        v[2].x = -1.0f; v[2].y =  3.0f;
        for (int k = 0; k < 3; ++k) {
            v[k].c[0] = (uint16_t)(40 + i * 20);
            v[k].c[1] = 80;
            v[k].c[2] = 120;
        }
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(v), v);
        glViewport(0, 12, 6, 6);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glFinish();

    mglResetPerfCounters();
    for (int i = 0; i < 10; ++i) {
        StreamEntityVert v[3];
        memset(v, 0, sizeof(v));
        v[0].x = -1.0f; v[0].y = -1.0f;
        v[1].x =  3.0f; v[1].y = -1.0f;
        v[2].x = -1.0f; v[2].y =  3.0f;
        for (int k = 0; k < 3; ++k) {
            v[k].c[0] = (uint16_t)(240 - i * 20);
            v[k].c[1] = (uint16_t)(20 + i * 20);
            v[k].c[2] = (uint16_t)(50 + i * 10);
        }
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(v), v);
        glViewport(i * 6, 12, 6, 6);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        if (i == 9) {
            /* Repeat unchanged draw in same chunk to verify ring-slice cache hit. */
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
    }
    glFinish();
    MGLPerfCounters c_dyn = mglSnapshotPerfCounters();

    for (int i = 0; i < 10; ++i) {
        uint8_t px[4] = {0};
        glReadPixels(i * 6 + 3, 15, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        int er = 240 - i * 20;
        int eg = 20 + i * 20;
        int eb = 50 + i * 10;
        if (abs((int)px[0] - er) > 2 || abs((int)px[1] - eg) > 2 || abs((int)px[2] - eb) > 2) {
            fprintf(stderr, "FAIL: p0_2 dynamic tile %d got (%u,%u,%u) expected (%d,%d,%d)\n",
                    i, px[0], px[1], px[2], er, eg, eb);
            glDeleteVertexArrays(1, &vao);
            glDeleteBuffers(1, &vbo);
            glDeleteBuffers(1, &dyn_vbo);
            glDeleteProgram(prog_int);
            glDeleteProgram(prog_dbl);
            return 1;
        }
    }
    if (mglPerfSummaryEnabled() &&
        (c_dyn.convert_cache_create != 0u || c_dyn.convert_cache_hit == 0u)) {
        fprintf(stderr, "FAIL: p0_2 GL_DYNAMIC_DRAW create=%llu (exp 0) hit=%llu (exp >0)\n",
                (unsigned long long)c_dyn.convert_cache_create,
                (unsigned long long)c_dyn.convert_cache_hit);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        glDeleteBuffers(1, &dyn_vbo);
        glDeleteProgram(prog_int);
        glDeleteProgram(prog_dbl);
        return 1;
    }

    /* 3. Streaming GL_DOUBLE (tight repack) + GL_UNSIGNED_INT_2_10_10_10_REV. */
    typedef struct {
        double x, y;
        uint32_t packed_rgb;
    } StreamDblPackedVert;

    GLuint dbl_vao = 0, dbl_vbo = 0;
    glGenVertexArrays(1, &dbl_vao);
    glBindVertexArray(dbl_vao);
    glGenBuffers(1, &dbl_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, dbl_vbo);
    glBufferData(GL_ARRAY_BUFFER, 3 * (GLsizeiptr)sizeof(StreamDblPackedVert), NULL, GL_STREAM_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribLPointer(0, 2, GL_DOUBLE, sizeof(StreamDblPackedVert), (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_INT_2_10_10_10_REV, GL_TRUE,
                          sizeof(StreamDblPackedVert), (const void *)(2 * sizeof(double)));

    glUseProgram(prog_dbl);
    mglResetPerfCounters();
    const uint32_t p_red   = (3u << 30) | (0u << 20) | (0u << 10) | 1023u;
    const uint32_t p_green = (3u << 30) | (0u << 20) | (1023u << 10) | 0u;
    const uint32_t p_blue  = (3u << 30) | (1023u << 20) | (0u << 10) | 0u;
    const uint32_t p_cols[3] = {p_red, p_green, p_blue};
    for (int i = 0; i < 3; ++i) {
        StreamDblPackedVert v[3] = {
            {-1.0, -1.0, p_cols[i]},
            { 3.0, -1.0, p_cols[i]},
            {-1.0,  3.0, p_cols[i]},
        };
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(v), v);
        glViewport(i * 10, 24, 8, 8);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glFinish();
    MGLPerfCounters c_dp = mglSnapshotPerfCounters();
    for (int i = 0; i < 3; ++i) {
        uint8_t px[4] = {0};
        glReadPixels(i * 10 + 4, 28, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        int er = (i == 0) ? 255 : 0;
        int eg = (i == 1) ? 255 : 0;
        int eb = (i == 2) ? 255 : 0;
        if (abs((int)px[0] - er) > 2 || abs((int)px[1] - eg) > 2 || abs((int)px[2] - eb) > 2) {
            fprintf(stderr, "FAIL: p0_2 double+1010102 tile %d got (%u,%u,%u) expected (%d,%d,%d)\n",
                    i, px[0], px[1], px[2], er, eg, eb);
            glDeleteVertexArrays(1, &dbl_vao);
            glDeleteBuffers(1, &dbl_vbo);
            glDeleteVertexArrays(1, &vao);
            glDeleteBuffers(1, &vbo);
            glDeleteBuffers(1, &dyn_vbo);
            glDeleteProgram(prog_int);
            glDeleteProgram(prog_dbl);
            return 1;
        }
    }
    if (mglPerfSummaryEnabled() && c_dp.convert_cache_create != 0u) {
        fprintf(stderr, "FAIL: p0_2 double+1010102 created %llu buffers (expected 0)\n",
                (unsigned long long)c_dp.convert_cache_create);
        glDeleteVertexArrays(1, &dbl_vao);
        glDeleteBuffers(1, &dbl_vbo);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        glDeleteBuffers(1, &dyn_vbo);
        glDeleteProgram(prog_int);
        glDeleteProgram(prog_dbl);
        return 1;
    }

    glDeleteVertexArrays(1, &dbl_vao);
    glDeleteBuffers(1, &dbl_vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &dyn_vbo);
    glDeleteProgram(prog_int);
    glDeleteProgram(prog_dbl);
    glViewport(0, 0, 64, 64);
    printf("  [PASS] p0_2_streaming_convert_zero_newbuffer (streamNew=%llu dynNew=%llu dynHit=%llu dpNew=%llu)\n",
           (unsigned long long)c_stream.convert_cache_create,
           (unsigned long long)c_dyn.convert_cache_create,
           (unsigned long long)c_dyn.convert_cache_hit,
           (unsigned long long)c_dp.convert_cache_create);
    return 0;
}

static int test_p0_2_unaligned_repack_cache_and_padding(void)
{
    static const char *vs_src =
        "#version 330 core\n"
        "layout(location = 0) in vec3 aPos;\n"     /* 12B */
        "layout(location = 1) in vec4 aCol;\n"     /* 16B */
        "layout(location = 2) in vec2 aUV;\n"      /* 8B  */
        "layout(location = 3) in float aScale;\n"  /* 4B  */
        "layout(location = 4) in vec3 aBias;\n"    /* 6B -> padded to 8B */
        "out vec3 vColor;\n"
        "void main() {\n"
        "  gl_Position = vec4(aPos.xy, 0.0, 1.0);\n"
        "  vColor = clamp(aCol.rgb * aScale + aBias + vec3(aUV.x * 0.0, aUV.y * 0.0, 0.0), 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "#version 330 core\n"
        "in vec3 vColor;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "  FragColor = vec4(vColor, 1.0);\n"
        "}\n";

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 1;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        fprintf(stderr, "FAIL: p0_2 repack program link failed\n");
        glDeleteProgram(prog);
        return 1;
    }

    typedef struct {
        float x, y, z;       /* offset 0,  12B */
        float r, g, b, a;    /* offset 12, 16B */
        float u, v;          /* offset 28,  8B */
        float scale;         /* offset 36,  4B */
        int16_t bias[3];     /* offset 40,  6B -> dst_stride 8 */
        uint8_t tail[8];     /* offset 46,  8B */
    } __attribute__((packed)) RepackVert54;
    _Static_assert(sizeof(RepackVert54) == 54, "expected 54-byte stride");

    RepackVert54 v1[3], v2[3];
    memset(v1, 0, sizeof(v1));
    memset(v2, 0, sizeof(v2));
    const float pos[3][2] = {{-1.0f, -1.0f}, {3.0f, -1.0f}, {-1.0f, 3.0f}};
    for (int i = 0; i < 3; ++i) {
        v1[i].x = pos[i][0]; v1[i].y = pos[i][1];
        v1[i].r = 0.5f; v1[i].g = 0.0f; v1[i].b = 0.0f; v1[i].a = 1.0f;
        v1[i].u = 0.25f; v1[i].v = 0.75f;
        v1[i].scale = 1.0f;
        v1[i].bias[0] = 0; v1[i].bias[1] = 16384; v1[i].bias[2] = 0; /* +0.5 green */

        v2[i].x = pos[i][0]; v2[i].y = pos[i][1];
        v2[i].r = 0.0f; v2[i].g = 0.0f; v2[i].b = 0.5f; v2[i].a = 1.0f;
        v2[i].u = 0.5f; v2[i].v = 0.5f;
        v2[i].scale = 2.0f;
        v2[i].bias[0] = 0; v2[i].bias[1] = 0; v2[i].bias[2] = 0;
    }

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(v1), v1, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 54, (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 54, (const void *)12);
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 54, (const void *)28);
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, 54, (const void *)36);
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 3, GL_SHORT, GL_TRUE, 54, (const void *)40);

    glUseProgram(prog);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glViewport(0, 0, 64, 64);
    glClear(GL_COLOR_BUFFER_BIT);
    /* Two unchanged draws -> second hits repack cache. */
    glViewport(0, 0, 16, 16);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glViewport(16, 0, 16, 16);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    /* Mutate via SubData -> must miss repack cache and render blue. */
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(v2), v2);
    glViewport(32, 0, 16, 16);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    uint8_t p1[4] = {0}, p2[4] = {0}, p3[4] = {0};
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p1);
    glReadPixels(24, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p2);
    glReadPixels(40, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p3);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glViewport(0, 0, 64, 64);

    if (abs((int)p1[0] - 128) > 3 || abs((int)p1[1] - 128) > 3 || p1[2] > 5 ||
        abs((int)p2[0] - 128) > 3 || abs((int)p2[1] - 128) > 3 || p2[2] > 5) {
        fprintf(stderr, "FAIL: p0_2 repack v1 p1=(%u,%u,%u) p2=(%u,%u,%u) expected (~128,~128,0)\n",
                p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]);
        return 1;
    }
    if (p3[0] > 5 || p3[1] > 5 || p3[2] < 250) {
        fprintf(stderr, "FAIL: p0_2 repack v2 p3=(%u,%u,%u) expected (0,0,255)\n",
                p3[0], p3[1], p3[2]);
        return 1;
    }
    printf("  [PASS] p0_2_unaligned_repack_cache_and_padding\n");
    return 0;
}

static int test_global_buffer_pool_reuses_regular_buffers_and_cow(void)
{
    enum { kIters = 40, kWarmup = 4, kBufBytes = 128 * 1024 };
    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);

    GLuint prog = build_color_program();
    if (!prog) return 1;

    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 16, 16);

    uint8_t *data = (uint8_t *)calloc(1, kBufBytes);
    if (!data) return 1;
    uma_fill_quad(data, -1.0f, 1.0f, 1.0f, 0.0f, 0.0f);

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);

    glFinish();
    const uint64_t c_start = mglMetalGetCreated(MGLMetalKindBuffer);
    const uint64_t r_start = mglMetalGetReleased(MGLMetalKindBuffer);
    uint64_t c_warm = c_start;
    uint8_t px[4] = {0};
    for (int i = 0; i < kIters; ++i) {
        if (i == kWarmup) {
            glFinish();
            c_warm = mglMetalGetCreated(MGLMetalKindBuffer);
        }
        GLuint vbo = 0;
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, kBufBytes, data, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (const void *)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (const void *)(2 * sizeof(float)));

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4);

        /* Trigger CoW snapshot on a non-transient regular 128 KiB buffer. */
        uma_fill_quad(data, -1.0f, 1.0f, 0.0f, 1.0f, 0.0f);
        glBufferSubData(GL_ARRAY_BUFFER, 0, 96, data);
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
        glFinish();

        if (i == kIters - 1) {
            glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        }
        uma_fill_quad(data, -1.0f, 1.0f, 1.0f, 0.0f, 0.0f);
        glDeleteBuffers(1, &vbo);
    }
    glFinish();
    const uint64_t c1 = mglMetalGetCreated(MGLMetalKindBuffer);
    const uint64_t r1 = mglMetalGetReleased(MGLMetalKindBuffer);
    const int64_t dc_steady = (int64_t)(c1 - c_warm);
    const int64_t dc_total = (int64_t)(c1 - c_start);
    const int64_t dr_total = (int64_t)(r1 - r_start);

    free(data);
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);

    if (px[0] > 10 || px[1] < 245 || px[2] > 10) {
        fprintf(stderr, "FAIL: global_buffer_pool pixels (%u,%u,%u)\n", px[0], px[1], px[2]);
        return 1;
    }
    if (dr_total > dc_total) {
        fprintf(stderr, "FAIL: global_buffer_pool counter underflow +%lld/-%lld\n",
                (long long)dc_total, (long long)dr_total);
        return 1;
    }
    if (dc_steady > 2) {
        fprintf(stderr, "FAIL: global_buffer_pool created +%lld MTL buffers in %d cycles (want <= 2)\n",
                (long long)dc_steady, kIters - kWarmup);
        return 1;
    }
    printf("  [PASS] global_buffer_pool_reuses_regular_buffers_and_cow (cycles=%d steady=+%lld total=+%lld/-%lld)\n",
           kIters - kWarmup, (long long)dc_steady, (long long)dc_total, (long long)dr_total);
    return 0;
}

static int test_p0_2_cow_pool_metal_counter_balance(void)
{
    GLuint prog = build_program();
    if (!prog) return 1;

    uint8_t data[4096];
    memset(data, 0, sizeof(data));
    float tri[6] = {-1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f};
    memcpy(data, tri, sizeof(tri));

    glFinish();
    const uint64_t c0 = mglMetalGetCreated(MGLMetalKindBuffer);
    const uint64_t r0 = mglMetalGetReleased(MGLMetalKindBuffer);

    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(data), data, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (const void *)0);

    glUseProgram(prog);
    glViewport(0, 0, 16, 16);
    for (int i = 0; i < 20; ++i) {
        data[256] = (uint8_t)i;
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(data), data);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glFinish();

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glFinish();

    const uint64_t c1 = mglMetalGetCreated(MGLMetalKindBuffer);
    const uint64_t r1 = mglMetalGetReleased(MGLMetalKindBuffer);
    const int64_t dc = (int64_t)(c1 - c0);
    const int64_t dr = (int64_t)(r1 - r0);
    const int64_t net = dc - dr;
    if (dr > dc || net < 0) {
        fprintf(stderr, "FAIL: p0_2 cow pool buffer counter underflow: created=+%lld released=-%lld net=%lld\n",
                (long long)dc, (long long)dr, (long long)net);
        return 1;
    }
    printf("  [PASS] p0_2_cow_pool_metal_counter_balance (buf=+%lld/-%lld net=%lld)\n",
           (long long)dc, (long long)dr, (long long)net);
    return 0;
}

static GLuint build_vs_fs_program(const char *vs_src, const char *fs_src, const char *label)
{
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        fprintf(stderr, "FAIL: %s shader compile\n", label);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: %s program link: %s\n", label, log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static int test_tbdr_invalidate_and_batched_clears(void)
{
    static const char *kVS =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "void main() { gl_Position = vec4(aPos, 0.0, 1.0); }\n";
    static const char *kFS =
        "#version 330 core\n"
        "layout(location = 0) out vec4 o0;\n"
        "layout(location = 1) out vec4 o1;\n"
        "uniform vec4 uC0;\n"
        "uniform vec4 uC1;\n"
        "void main() { o0 = uC0; o1 = uC1; }\n";

    GLuint prog = build_vs_fs_program(kVS, kFS, "tbdr_mrt");
    if (!prog) return 1;

    GLuint ctex[2] = {0, 0}, dtex = 0, fbo = 0;
    glGenTextures(2, ctex);
    for (int i = 0; i < 2; ++i) {
        glBindTexture(GL_TEXTURE_2D, ctex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    }
    glGenTextures(1, &dtex);
    glBindTexture(GL_TEXTURE_2D, dtex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 32, 32, 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ctex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, ctex[1], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, dtex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FAIL: tbdr FBO incomplete\n");
        return 1;
    }

    glViewport(0, 0, 32, 32);
    /* Separate clears per attachment (deferred & batched into one pass). */
    GLenum b0 = GL_COLOR_ATTACHMENT0, b1 = GL_COLOR_ATTACHMENT1;
    glDrawBuffers(1, &b0);
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawBuffers(1, &b1);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    GLenum both[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, both);

    static const float tri[6] = {-1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f};
    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(tri), tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), NULL);

    /* Draw pass 1, read back both attachments. */
    glFinish();
    uint8_t px0[4] = {0}, px1[4] = {0};
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px0);
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px1);
    if (px0[0] < 245 || px0[1] > 10 || px0[2] > 10 ||
        px1[0] > 10 || px1[1] > 10 || px1[2] < 245) {
        fprintf(stderr, "FAIL: tbdr batched clears got c0=(%u,%u,%u,%u) c1=(%u,%u,%u,%u)\n",
                px0[0], px0[1], px0[2], px0[3], px1[0], px1[1], px1[2], px1[3]);
        return 1;
    }

    /* Invalidate offscreen color0 + color1 + depth, then overwrite via fullscreen draw. */
    GLenum inv_off[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_DEPTH_ATTACHMENT};
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 3, inv_off);
    glUseProgram(prog);
    glUniform4f(glGetUniformLocation(prog, "uC0"), 0.0f, 1.0f, 0.0f, 1.0f);
    glUniform4f(glGetUniformLocation(prog, "uC1"), 1.0f, 1.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px0);
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px1);
    if (px0[0] > 10 || px0[1] < 245 || px0[2] > 10 ||
        px1[0] < 245 || px1[1] < 245 || px1[2] > 10) {
        fprintf(stderr, "FAIL: tbdr post-invalidate draw got c0=(%u,%u,%u,%u) c1=(%u,%u,%u,%u)\n",
                px0[0], px0[1], px0[2], px0[3], px1[0], px1[1], px1[2], px1[3]);
        return 1;
    }

    /* Also exercise glInvalidateFramebuffer on the default FBO without error. */
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    GLenum inv_def[2] = {GL_DEPTH, GL_STENCIL};
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 2, inv_def);
    glFinish();

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: tbdr_invalidate_and_batched_clears GL error 0x%x\n", (unsigned)err);
        return 1;
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, ctex);
    glDeleteTextures(1, &dtex);
    glDeleteProgram(prog);
    printf("  [PASS] tbdr_invalidate_and_batched_clears\n");
    return 0;
}

static int test_hsr_identity_blend_a2c_and_live_air_pso(void)
{
    static const char *kVS =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "void main() { gl_Position = vec4(aPos, 0.0, 1.0); }\n";

    static const float tri[6] = {-1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f};
    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(tri), tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), NULL);

    GLuint ctex = 0, dtex = 0, fbo = 0;
    glGenTextures(1, &ctex);
    glBindTexture(GL_TEXTURE_2D, ctex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glGenTextures(1, &dtex);
    glBindTexture(GL_TEXTURE_2D, dtex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 16, 16, 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ctex, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, dtex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FAIL: hsr FBO incomplete\n");
        return 1;
    }
    glViewport(0, 0, 16, 16);

    /* 1. Identity blend (GL_ONE, GL_ZERO, GL_FUNC_ADD) + single-sample A2C. */
    {
        static const char *kFS =
            "#version 330 core\n"
            "out vec4 o;\n"
            "void main() { o = vec4(0.25, 0.75, 0.5, 0.25); }\n";
        GLuint prog = build_vs_fs_program(kVS, kFS, "hsr_id_blend");
        if (!prog) return 1;
        glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ZERO);
        glBlendEquation(GL_FUNC_ADD);
        glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
        glDisable(GL_BLEND);
        glFinish();

        uint8_t px[4] = {0};
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 64) > 3 || abs((int)px[1] - 191) > 3 ||
            abs((int)px[2] - 128) > 3 || abs((int)px[3] - 64) > 3) {
            fprintf(stderr, "FAIL: hsr identity blend + a2c got (%u,%u,%u,%u)\n",
                    px[0], px[1], px[2], px[3]);
            return 1;
        }
        glDeleteProgram(prog);
    }

    /* 2. Live Apple MTLDevice PSO compile + draw: RO SSBO + RO image2D + WO image2D. */
    {
        static const char *kFS =
            "#version 450 core\n"
            "layout(std430, binding = 0) readonly buffer RoBuf { vec4 v; } roBuf;\n"
            "layout(rgba8, binding = 0) readonly uniform image2D imgRo;\n"
            "layout(rgba8, binding = 1) writeonly uniform image2D imgWo;\n"
            "layout(location = 0) out vec4 o;\n"
            "void main() {\n"
            "    vec4 t = imageLoad(imgRo, ivec2(0, 0));\n"
            "    vec4 res = clamp(t + roBuf.v, 0.0, 1.0);\n"
            "    imageStore(imgWo, ivec2(0, 0), res);\n"
            "    o = res;\n"
            "}\n";
        GLuint prog = build_vs_fs_program(kVS, kFS, "hsr_ro_storage");
        if (!prog) return 1;

        const float ssbo_data[4] = {0.25f, 0.0f, 0.5f, 0.0f};
        GLuint ssbo = 0;
        glGenBuffers(1, &ssbo);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(ssbo_data), ssbo_data, GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

        uint8_t img_in[4] = {64, 255, 0, 255};
        uint8_t img_zero[4] = {0, 0, 0, 0};
        GLuint imgs[2] = {0, 0};
        glGenTextures(2, imgs);
        glBindTexture(GL_TEXTURE_2D, imgs[0]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, img_in);
        glBindTexture(GL_TEXTURE_2D, imgs[1]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, img_zero);
        glBindImageTexture(0, imgs[0], 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
        glBindImageTexture(1, imgs[1], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);

        glUseProgram(prog);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();

        uint8_t px[4] = {0};
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 128) > 3 || px[1] < 250 ||
            abs((int)px[2] - 128) > 3 || px[3] < 250) {
            fprintf(stderr, "FAIL: hsr ro storage draw got (%u,%u,%u,%u)\n",
                    px[0], px[1], px[2], px[3]);
            return 1;
        }
        glDeleteTextures(2, imgs);
        glDeleteBuffers(1, &ssbo);
        glDeleteProgram(prog);
    }

    /* 3. Live Apple MTLDevice PSO compile + draw: depth_greater & depth_unchanged. */
    {
        static const char *kFSGreater =
            "#version 420 core\n"
            "layout(depth_greater) out float gl_FragDepth;\n"
            "layout(location = 0) out vec4 o;\n"
            "void main() { gl_FragDepth = 0.8; o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        static const char *kFSUnchanged =
            "#version 420 core\n"
            "layout(depth_unchanged) out float gl_FragDepth;\n"
            "layout(location = 0) out vec4 o;\n"
            "void main() { gl_FragDepth = 0.5; o = vec4(0.0, 0.0, 1.0, 1.0); }\n";
        GLuint pg = build_vs_fs_program(kVS, kFSGreater, "hsr_depth_greater");
        GLuint pu = build_vs_fs_program(kVS, kFSUnchanged, "hsr_depth_unchanged");
        if (!pg || !pu) return 1;

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClearDepth(1.0);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glUseProgram(pg);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glUseProgram(pu);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDisable(GL_DEPTH_TEST);
        glFinish();

        uint8_t px[4] = {0};
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (px[0] > 5 || px[1] > 5 || px[2] < 250) {
            fprintf(stderr, "FAIL: hsr conservative depth draw got (%u,%u,%u,%u)\n",
                    px[0], px[1], px[2], px[3]);
            return 1;
        }
        glDeleteProgram(pg);
        glDeleteProgram(pu);
    }

    /* 4. Live Apple MTLDevice PSO compile + draw: const float lut[16] addrspace(2) global
     *    + fast-math normalize/pow(x,5)/vec4÷scalar/mix/smoothstep. */
    {
        static const char *kFS =
            "#version 330 core\n"
            "uniform int uIdx;\n"
            "uniform vec3 uDir;\n"
            "uniform float uVal;\n"
            "uniform float uDiv;\n"
            "layout(location = 0) out vec4 o;\n"
            "void main() {\n"
            "    const float lut[16] = float[16](\n"
            "        0.00, 0.06, 0.12, 0.18, 0.25, 0.31, 0.37, 0.43,\n"
            "        0.50, 0.56, 0.62, 0.68, 0.75, 0.81, 0.87, 1.00);\n"
            "    float l = lut[uIdx & 15];\n"
            "    vec3 n = normalize(uDir);\n"
            "    float p5 = pow(uVal, 5.0);\n"
            "    vec4 q = vec4(abs(n.x), l, p5, 1.0) / uDiv;\n"
            "    float m = mix(q.y, smoothstep(0.0, 1.0, q.z), 0.5);\n"
            "    o = vec4(q.x, m, l, 1.0);\n"
            "}\n";
        GLuint prog = build_vs_fs_program(kVS, kFS, "compiler_opt_lut_alu");
        if (!prog) return 1;

        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "uIdx"), 12); /* lut[12] = 0.75 */
        glUniform3f(glGetUniformLocation(prog, "uDir"), 3.0f, 4.0f, 0.0f); /* |n.x|=0.6 */
        glUniform1f(glGetUniformLocation(prog, "uVal"), 1.0f); /* pow(1,5)=1.0 */
        glUniform1f(glGetUniformLocation(prog, "uDiv"), 2.0f); /* q=(0.3, 0.375, 0.5, 0.5) */
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();

        uint8_t px[4] = {0};
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        /* expected: q.x=0.3 (76), m=mix(0.375, smoothstep(0,1,0.5)=0.5, 0.5)=0.4375 (112), l=0.75 (191), a=1.0 (255) */
        if (abs((int)px[0] - 76) > 4 || abs((int)px[1] - 112) > 4 ||
            abs((int)px[2] - 191) > 4 || px[3] < 250) {
            fprintf(stderr, "FAIL: compiler_opt_lut_alu got (%u,%u,%u,%u)\n",
                    px[0], px[1], px[2], px[3]);
            return 1;
        }
        glDeleteProgram(prog);
    }

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: hsr_identity_blend_a2c_and_live_air_pso GL error 0x%x\n", (unsigned)err);
        return 1;
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &ctex);
    glDeleteTextures(1, &dtex);
    printf("  [PASS] hsr_identity_blend_a2c_and_live_air_pso\n");
    return 0;
}

static int test_dynamic_context_and_formats(void)
{
    /* 1. Reject unsupported desktop/ES versions and compatibility profile. */
    {
        struct {
            int profile_es;
            uint32_t major, minor, profile_mask;
            const char *label;
        } bad[] = {
            {0, 4u, 7u, 0u, "desktop 4.7"},
            {0, 3u, 4u, 0u, "desktop 3.4"},
            {0, 2u, 1u, 0u, "desktop 2.1"},
            {0, 4u, 2u, GL_CONTEXT_COMPATIBILITY_PROFILE_BIT, "desktop 4.2 compat"},
            {1, 3u, 3u, 0u, "ES 3.3"},
            {1, 1u, 1u, 0u, "ES 1.1"},
        };
        for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
            MGLContextCreateConfig cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.size = sizeof(cfg);
            cfg.profile_es = bad[i].profile_es;
            cfg.major_version = bad[i].major;
            cfg.minor_version = bad[i].minor;
            cfg.profile_mask = bad[i].profile_mask;
            if (createGLMContextWithConfig(&cfg) != NULL) {
                fprintf(stderr, "FAIL: expected NULL for %s\n", bad[i].label);
                return 1;
            }
        }
    }

    /* 2. Dynamic Desktop GL versions, flags, profile mask, and SL versions. */
    {
        struct {
            uint32_t major, minor;
            const char *ver_str;
            const char *sl_str;
            const char *sl0;
            GLuint expected_profile;
        } desktop[] = {
            {3u, 0u, "3.0.0", "1.30", "140", 0u},
            {3u, 2u, "3.2.0", "1.50", "150 core", GL_CONTEXT_CORE_PROFILE_BIT},
            {3u, 3u, "3.3.0", "3.30", "330 core", GL_CONTEXT_CORE_PROFILE_BIT},
            {4u, 1u, "4.1.0", "4.10", "410 core", GL_CONTEXT_CORE_PROFILE_BIT},
            {4u, 5u, "4.5.0", "4.50", "450 core", GL_CONTEXT_CORE_PROFILE_BIT},
            {4u, 6u, "4.6.0", "4.60", "460 core", GL_CONTEXT_CORE_PROFILE_BIT},
        };
        for (size_t i = 0; i < sizeof(desktop) / sizeof(desktop[0]); i++) {
            MGLContextCreateConfig cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.size = sizeof(cfg);
            cfg.profile_es = 0;
            cfg.major_version = desktop[i].major;
            cfg.minor_version = desktop[i].minor;
            cfg.profile_mask = (desktop[i].major > 3u ||
                                (desktop[i].major == 3u && desktop[i].minor >= 2u))
                                   ? GL_CONTEXT_CORE_PROFILE_BIT
                                   : 0u;
            cfg.context_flags = GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT |
                                GL_CONTEXT_FLAG_DEBUG_BIT |
                                GL_CONTEXT_FLAG_NO_ERROR_BIT;
            GLMContext c = createGLMContextWithConfig(&cfg);
            if (!c) {
                fprintf(stderr, "FAIL: desktop %u.%u create failed\n",
                        desktop[i].major, desktop[i].minor);
                return 1;
            }
            MGLsetCurrentContext(c);
            GLint maj = 0, min = 0, prof = -1, flags = 0, nsl = 0;
            glGetIntegerv(GL_MAJOR_VERSION, &maj);
            glGetIntegerv(GL_MINOR_VERSION, &min);
            glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &prof);
            glGetIntegerv(GL_CONTEXT_FLAGS, &flags);
            glGetIntegerv(GL_NUM_SHADING_LANGUAGE_VERSIONS, &nsl);
            const char *ver = (const char *)glGetString(GL_VERSION);
            const char *sl = (const char *)glGetString(GL_SHADING_LANGUAGE_VERSION);
            const char *sl0 = (const char *)glGetStringi(GL_SHADING_LANGUAGE_VERSION, 0);
            int ok = (maj == (GLint)desktop[i].major &&
                      min == (GLint)desktop[i].minor &&
                      prof == (GLint)desktop[i].expected_profile &&
                      (GLuint)flags == cfg.context_flags &&
                      ver && strcmp(ver, desktop[i].ver_str) == 0 &&
                      sl && strcmp(sl, desktop[i].sl_str) == 0 &&
                      nsl > 0 && sl0 && strcmp(sl0, desktop[i].sl0) == 0);
            MGLsetCurrentContext(NULL);
            destroyGLMContext(c);
            if (!ok) {
                fprintf(stderr,
                        "FAIL: desktop %u.%u mismatch got=%d.%d prof=0x%x flags=0x%x ver='%s' sl='%s' nsl=%d sl0='%s'\n",
                        desktop[i].major, desktop[i].minor, maj, min, prof, flags,
                        ver ? ver : "(null)", sl ? sl : "(null)", nsl,
                        sl0 ? sl0 : "(null)");
                return 1;
            }
        }
    }

    /* 3. Dynamic OpenGL ES versions (incl. ES 2.0 GetString(GL_EXTENSIONS)). */
    {
        struct {
            uint32_t major, minor;
            const char *ver_str;
            const char *sl_str;
        } es[] = {
            {2u, 0u, "OpenGL ES 2.0.0", "OpenGL ES GLSL ES 1.00"},
            {3u, 0u, "OpenGL ES 3.0.0", "OpenGL ES GLSL ES 3.00"},
            {3u, 1u, "OpenGL ES 3.1.0", "OpenGL ES GLSL ES 3.10"},
            {3u, 2u, "OpenGL ES 3.2.0", "OpenGL ES GLSL ES 3.20"},
        };
        for (size_t i = 0; i < sizeof(es) / sizeof(es[0]); i++) {
            MGLContextCreateConfig cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.size = sizeof(cfg);
            cfg.profile_es = 1;
            cfg.major_version = es[i].major;
            cfg.minor_version = es[i].minor;
            GLMContext c = createGLMContextWithConfig(&cfg);
            if (!c) {
                fprintf(stderr, "FAIL: ES %u.%u create failed\n",
                        es[i].major, es[i].minor);
                return 1;
            }
            MGLsetCurrentContext(c);
            GLint maj = 0, min = 0;
            glGetIntegerv(GL_MAJOR_VERSION, &maj);
            glGetIntegerv(GL_MINOR_VERSION, &min);
            const char *ver = (const char *)glGetString(GL_VERSION);
            const char *sl = (const char *)glGetString(GL_SHADING_LANGUAGE_VERSION);
            const GLubyte *exts = glGetString(GL_EXTENSIONS);
            int ext_ok = (es[i].major < 3u) ? (exts != NULL) : (exts == NULL);
            int ok = (maj == (GLint)es[i].major &&
                      min == (GLint)es[i].minor &&
                      ver && strcmp(ver, es[i].ver_str) == 0 &&
                      sl && strcmp(sl, es[i].sl_str) == 0 &&
                      ext_ok);
            MGLsetCurrentContext(NULL);
            destroyGLMContext(c);
            if (!ok) {
                fprintf(stderr,
                        "FAIL: ES %u.%u mismatch got=%d.%d ver='%s' sl='%s' ext_ok=%d\n",
                        es[i].major, es[i].minor, maj, min,
                        ver ? ver : "(null)", sl ? sl : "(null)", ext_ok);
                return 1;
            }
        }
    }

    /* 4. Explicit RGB565 + depth=0 + stencil=0 default FB config. */
    {
        MGLContextCreateConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.size = sizeof(cfg);
        cfg.profile_es = 1;
        cfg.major_version = 3u;
        cfg.minor_version = 0u;
        cfg.color_format = GL_RGB;
        cfg.color_type = GL_UNSIGNED_SHORT_5_6_5;
        cfg.color_bits[0] = 5u;
        cfg.color_bits[1] = 6u;
        cfg.color_bits[2] = 5u;
        cfg.color_bits[3] = 0u;
        cfg.depth_format = 0u;
        cfg.depth_bits = 0u;
        cfg.stencil_format = 0u;
        cfg.stencil_bits = 0u;
        cfg.explicit_fb_config = 1u;
        GLMContext c = createGLMContextWithConfig(&cfg);
        if (!c || !CppCreateMGLRendererHeadless(c)) {
            if (c) destroyGLMContext(c);
            fprintf(stderr, "FAIL: RGB565 no-depth no-stencil context create\n");
            return 1;
        }
        MGLsetCurrentContext(c);
        GLint r = -1, g = -1, b = -1, a = -1, d = -1, s = -1;
        GLint dt = -1, st = -1;
        glGetIntegerv(0x0D52u /* GL_RED_BITS */, &r);
        glGetIntegerv(0x0D53u /* GL_GREEN_BITS */, &g);
        glGetIntegerv(0x0D54u /* GL_BLUE_BITS */, &b);
        glGetIntegerv(0x0D55u /* GL_ALPHA_BITS */, &a);
        glGetIntegerv(0x0D56u /* GL_DEPTH_BITS */, &d);
        glGetIntegerv(0x0D57u /* GL_STENCIL_BITS */, &s);
        glGetFramebufferAttachmentParameteriv(
            GL_FRAMEBUFFER, GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &dt);
        glGetFramebufferAttachmentParameteriv(
            GL_FRAMEBUFFER, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &st);
        glClearColor(0.2f, 0.4f, 0.6f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glFinish();
        GLenum err = glGetError();
        MGLsetCurrentContext(NULL);
        destroyGLMContext(c);
        if (r != 5 || g != 6 || b != 5 || a != 0 || d != 0 || s != 0 ||
            dt != GL_NONE || st != GL_NONE || err != GL_NO_ERROR) {
            fprintf(stderr,
                    "FAIL: RGB565 default FB bits=(%d,%d,%d,%d) d=%d s=%d dt=0x%x st=0x%x err=0x%x\n",
                    r, g, b, a, d, s, (unsigned)dt, (unsigned)st, (unsigned)err);
            return 1;
        }
    }

    /* 5. D16 + S0 default FB config + Renderbuffer format queries. */
    {
        MGLContextCreateConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.size = sizeof(cfg);
        cfg.profile_es = 0;
        cfg.major_version = 4u;
        cfg.minor_version = 6u;
        cfg.profile_mask = GL_CONTEXT_CORE_PROFILE_BIT;
        cfg.color_format = GL_BGRA;
        cfg.color_type = GL_UNSIGNED_INT_8_8_8_8_REV;
        cfg.color_bits[0] = 8u;
        cfg.color_bits[1] = 8u;
        cfg.color_bits[2] = 8u;
        cfg.color_bits[3] = 8u;
        cfg.depth_format = GL_DEPTH_COMPONENT16;
        cfg.depth_type = GL_UNSIGNED_SHORT;
        cfg.depth_bits = 16u;
        cfg.stencil_format = 0u;
        cfg.stencil_bits = 0u;
        cfg.explicit_fb_config = 1u;
        GLMContext c = createGLMContextWithConfig(&cfg);
        if (!c || !CppCreateMGLRendererHeadless(c)) {
            if (c) destroyGLMContext(c);
            fprintf(stderr, "FAIL: D16/S0 context create\n");
            return 1;
        }
        MGLsetCurrentContext(c);
        GLint d = -1, s = -1, dt = -1, st = -1;
        glGetIntegerv(0x0D56u /* GL_DEPTH_BITS */, &d);
        glGetIntegerv(0x0D57u /* GL_STENCIL_BITS */, &s);
        glGetFramebufferAttachmentParameteriv(
            GL_FRAMEBUFFER, GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &dt);
        glGetFramebufferAttachmentParameteriv(
            GL_FRAMEBUFFER, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &st);

        GLuint rbo = 0;
        glGenRenderbuffers(1, &rbo);
        glBindRenderbuffer(GL_RENDERBUFFER, rbo);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_R8, 16, 16);
        GLint rr8 = -1, gr8 = -1, br8 = -1, ar8 = -1;
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_RED_SIZE, &rr8);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_GREEN_SIZE, &gr8);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_BLUE_SIZE, &br8);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_ALPHA_SIZE, &ar8);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB565, 16, 16);
        GLint r5 = -1, g6 = -1, b5 = -1, a0 = -1;
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_RED_SIZE, &r5);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_GREEN_SIZE, &g6);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_BLUE_SIZE, &b5);
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_ALPHA_SIZE, &a0);
        glDeleteRenderbuffers(1, &rbo);

        MGLsetCurrentContext(NULL);
        destroyGLMContext(c);
        if (d != 16 || s != 0 ||
            dt != GL_FRAMEBUFFER_DEFAULT || st != GL_NONE ||
            rr8 != 8 || gr8 != 0 || br8 != 0 || ar8 != 0 ||
            r5 != 5 || g6 != 6 || b5 != 5 || a0 != 0) {
            fprintf(stderr,
                    "FAIL: D16/RBO d=%d s=%d dt=0x%x st=0x%x r8=(%d,%d,%d,%d) 565=(%d,%d,%d,%d)\n",
                    d, s, (unsigned)dt, (unsigned)st,
                    rr8, gr8, br8, ar8, r5, g6, b5, a0);
            return 1;
        }
    }

    /* 6. ES 3.0 default VAO 0 with client-side vertex & index pointers. */
    {
        MGLContextCreateConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.size = sizeof(cfg);
        cfg.profile_es = 1;
        cfg.major_version = 3u;
        cfg.minor_version = 0u;
        cfg.color_format = GL_RGBA;
        cfg.color_type = GL_UNSIGNED_BYTE;
        cfg.color_bits[0] = 8u;
        cfg.color_bits[1] = 8u;
        cfg.color_bits[2] = 8u;
        cfg.color_bits[3] = 8u;
        cfg.depth_format = 0u;
        cfg.depth_bits = 0u;
        cfg.stencil_format = 0u;
        cfg.stencil_bits = 0u;
        cfg.explicit_fb_config = 1u;
        GLMContext c = createGLMContextWithConfig(&cfg);
        if (!c || !CppCreateMGLRendererHeadless(c)) {
            if (c) destroyGLMContext(c);
            fprintf(stderr, "FAIL: ES 3.0 client-pointer context create\n");
            return 1;
        }
        MGLsetCurrentContext(c);
        while (glGetError() != GL_NO_ERROR) {}

        glBindVertexArray(0);
        GLint vao_bind = -1;
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao_bind);

        static const char *kEsVS =
            "#version 300 es\n"
            "precision mediump float;\n"
            "in highp vec4 dEQP_Position;\n"
            "void main() {\n"
            "    float image1DArrayShadow = 1.0;\n"
            "    gl_Position = dEQP_Position * image1DArrayShadow;\n"
            "}\n";
        static const char *kEsFS =
            "#version 300 es\n"
            "precision mediump float;\n"
            "out vec4 o_color;\n"
            "void main() { o_color = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        GLuint vs = glCreateShader(GL_VERTEX_SHADER);
        GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(vs, 1, &kEsVS, NULL);
        glShaderSource(fs, 1, &kEsFS, NULL);
        glCompileShader(vs);
        glCompileShader(fs);
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        GLint linked = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &linked);
        if (!linked) {
            fprintf(stderr, "FAIL: ES 3.0 image1DArrayShadow program link\n");
            MGLsetCurrentContext(NULL);
            destroyGLMContext(c);
            return 1;
        }

        GLuint fbo = 0, tex = 0;
        glGenFramebuffers(1, &fbo);
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, tex, 0);
        glViewport(0, 0, 16, 16);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(prog);

        static const GLfloat kQuadPos[16] = {
            -1.0f, -1.0f, 0.0f, 1.0f,
             1.0f, -1.0f, 0.0f, 1.0f,
            -1.0f,  1.0f, 0.0f, 1.0f,
             1.0f,  1.0f, 0.0f, 1.0f,
        };
        static const GLushort kQuadIdx[6] = { 0, 1, 2, 2, 1, 3 };
        GLint loc = glGetAttribLocation(prog, "dEQP_Position");
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        glVertexAttribPointer((GLuint)loc, 4, GL_FLOAT, GL_FALSE, 0, kQuadPos);
        glEnableVertexAttribArray((GLuint)loc);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, kQuadIdx);
        GLenum draw_err = glGetError();

        void *queried_ptr = NULL;
        GLint vbo_bind = -1, ebo_bind = -1;
        glGetVertexAttribPointerv((GLuint)loc, GL_VERTEX_ATTRIB_ARRAY_POINTER,
                                  &queried_ptr);
        glGetVertexAttribiv((GLuint)loc, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING,
                            &vbo_bind);
        glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &ebo_bind);

        uint8_t px[4] = {0, 0, 0, 0};
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);

        /* Non-zero VAO in ES 3.0 must still reject client pointers with ARRAY_BUFFER == 0. */
        GLuint user_vao = 0;
        glGenVertexArrays(1, &user_vao);
        glBindVertexArray(user_vao);
        while (glGetError() != GL_NO_ERROR) {}
        glVertexAttribPointer((GLuint)loc, 4, GL_FLOAT, GL_FALSE, 0, kQuadPos);
        GLenum nonzero_vao_err = glGetError();
        glDeleteVertexArrays(1, &user_vao);

        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
        glDeleteProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        MGLsetCurrentContext(NULL);
        destroyGLMContext(c);

        if (vao_bind != 0 || loc < 0 || draw_err != GL_NO_ERROR ||
            queried_ptr != (void *)kQuadPos || vbo_bind != 0 || ebo_bind != 0 ||
            px[0] > 5 || px[1] < 250 || px[2] > 5 || px[3] < 250 ||
            nonzero_vao_err != GL_INVALID_OPERATION) {
            fprintf(stderr,
                    "FAIL: ES 3.0 client draw vao=%d loc=%d err=0x%x ptr=%p/%p vbo=%d ebo=%d px=(%u,%u,%u,%u) nzErr=0x%x\n",
                    vao_bind, loc, (unsigned)draw_err, queried_ptr,
                    (const void *)kQuadPos, vbo_bind, ebo_bind,
                    px[0], px[1], px[2], px[3], (unsigned)nonzero_vao_err);
            return 1;
        }
    }

    /* 7. glDeleteSync(0) must be silently ignored (GL 3.2-4.6 Core §4.1.1). */
    {
        MGLContextCreateConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.size = sizeof(cfg);
        cfg.profile_es = 0;
        cfg.major_version = 3u;
        cfg.minor_version = 2u;
        cfg.profile_mask = GL_CONTEXT_CORE_PROFILE_BIT;
        GLMContext c = createGLMContextWithConfig(&cfg);
        if (!c) {
            fprintf(stderr, "FAIL: GL 3.2 sync test context create\n");
            return 1;
        }
        MGLsetCurrentContext(c);
        while (glGetError() != GL_NO_ERROR) {}
        glDeleteSync(NULL);
        GLenum err_zero = glGetError();
        glDeleteSync((GLsync)(uintptr_t)0x1234);
        GLenum err_bad = glGetError();
        MGLsetCurrentContext(NULL);
        destroyGLMContext(c);
        if (err_zero != GL_NO_ERROR || err_bad != GL_INVALID_VALUE) {
            fprintf(stderr,
                    "FAIL: glDeleteSync(0)=0x%x glDeleteSync(bad)=0x%x\n",
                    (unsigned)err_zero, (unsigned)err_bad);
            return 1;
        }
    }

    printf("  [PASS] dynamic_context_and_formats\n");
    return 0;
}

extern void glTexStorage1DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width);
extern void glTexStorage2DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height);
extern void glTexStorage3DEXT(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth);
extern void glColorMaskIndexedEXT(GLuint index, GLboolean r, GLboolean g, GLboolean b, GLboolean a);
extern void glClipPlane(GLenum plane, const GLdouble *equation);

static int test_builtin_state_uniforms(void)
{
    static const char *vs_fsq =
        "#version 450 core\n"
        "void main() {\n"
        "  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0,\n"
        "                (gl_VertexID == 2) ? 3.0 : -1.0);\n"
        "  gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";

    /* 1. Reflection hiding: gl_DepthRange, gl_Point, gl_ClipPlane must not be
     *    active uniforms or return a valid location. */
    {
        static const char *fs_hide =
            "#version 450 core\n"
            "out vec4 o;\n"
            "void main() {\n"
            "  o = vec4(gl_DepthRange.near, gl_Point.size, gl_ClipPlane[0].x, 1.0);\n"
            "}\n";
        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_fsq);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_hide);
        if (!vs || !fs) {
            if (vs) glDeleteShader(vs);
            if (fs) glDeleteShader(fs);
            return 1;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "FAIL: builtin_state hide link: %s\n", log);
            glDeleteProgram(prog);
            return 1;
        }
        GLint active = -1;
        glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &active);
        if (active != 0 ||
            glGetUniformLocation(prog, "gl_DepthRange.near") != -1 ||
            glGetUniformLocation(prog, "gl_Point.size") != -1 ||
            glGetUniformLocation(prog, "gl_ClipPlane[0]") != -1) {
            fprintf(stderr, "FAIL: builtin state uniforms leaked into reflection (active=%d)\n", active);
            glDeleteProgram(prog);
            return 1;
        }
        glDeleteProgram(prog);
    }

    /* 1b. Mixed user uniform + built-in state uniform in same air_uniforms_sN buffer. */
    {
        static const char *fs_mix =
            "#version 450 core\n"
            "uniform float uScale;\n"
            "out vec4 o;\n"
            "void main() {\n"
            "  o = vec4(uScale * gl_DepthRange.diff, 0.0, 0.0, 1.0);\n"
            "}\n";
        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_fsq);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_mix);
        if (!vs || !fs) {
            if (vs) glDeleteShader(vs);
            if (fs) glDeleteShader(fs);
            return 1;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "FAIL: builtin_state mixed link: %s\n", log);
            glDeleteProgram(prog);
            return 1;
        }
        GLint active = -1;
        glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &active);
        GLint locScale = glGetUniformLocation(prog, "uScale");
        if (active != 1 || locScale < 0 ||
            glGetUniformLocation(prog, "gl_DepthRange.near") != -1) {
            fprintf(stderr, "FAIL: mixed reflection active=%d locScale=%d\n", active, locScale);
            glDeleteProgram(prog);
            return 1;
        }
        GLuint vao_m = 0;
        glGenVertexArrays(1, &vao_m);
        glBindVertexArray(vao_m);
        glViewport(0, 0, 16, 16);
        glUseProgram(prog);
        glUniform1f(locScale, 0.5f);
        glDepthRange(0.0, 1.0);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        uint8_t px[4] = {0};
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        glDeleteVertexArrays(1, &vao_m);
        glDeleteProgram(prog);
        if (abs((int)px[0] - 128) > 4) {
            fprintf(stderr, "FAIL: mixed uScale*gl_DepthRange.diff got %u\n", px[0]);
            return 1;
        }
    }

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glViewport(0, 0, 16, 16);

    /* 2. Live gl_DepthRange in FS (with local gl_DepthRangeParameters copy) + VS. */
    {
        static const char *vs_dr =
            "#version 450 core\n"
            "out vec3 vDR;\n"
            "void main() {\n"
            "  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0,\n"
            "                (gl_VertexID == 2) ? 3.0 : -1.0);\n"
            "  gl_DepthRangeParameters dr = gl_DepthRange;\n"
            "  vDR = vec3(dr.near, dr.far, dr.diff);\n"
            "  gl_Position = vec4(p, 0.0, 1.0);\n"
            "}\n";
        static const char *fs_dr =
            "#version 450 core\n"
            "in vec3 vDR;\n"
            "out vec4 o;\n"
            "void main() {\n"
            "  vec3 f = vec3(gl_DepthRange.near, gl_DepthRange.far, gl_DepthRange.diff);\n"
            "  vec3 m = 0.5 * (vDR + f);\n"
            "  o = vec4(m.x, m.y, abs(m.z), 1.0);\n"
            "}\n";
        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_dr);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_dr);
        if (!vs || !fs) {
            if (vs) glDeleteShader(vs);
            if (fs) glDeleteShader(fs);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "FAIL: builtin_state gl_DepthRange link: %s\n", log);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        glUseProgram(prog);

        uint8_t px[4] = {0};
        glDepthRange(0.0, 1.0);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (px[0] > 4 || px[1] < 251 || px[2] < 251) {
            fprintf(stderr, "FAIL: gl_DepthRange(0,1) got (%u,%u,%u)\n", px[0], px[1], px[2]);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }

        glDepthRange(0.25, 0.75);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 64) > 4 || abs((int)px[1] - 191) > 4 || abs((int)px[2] - 128) > 4) {
            fprintf(stderr, "FAIL: gl_DepthRange(0.25,0.75) got (%u,%u,%u)\n", px[0], px[1], px[2]);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }

        glDepthRangeIndexed(0, 0.8, 0.2);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 204) > 4 || abs((int)px[1] - 51) > 4 || abs((int)px[2] - 153) > 4) {
            fprintf(stderr, "FAIL: gl_DepthRangeIndexed(0,0.8,0.2) got (%u,%u,%u)\n", px[0], px[1], px[2]);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        glDepthRange(0.0, 1.0);
        glDeleteProgram(prog);
    }

    /* 3. Live gl_Point. */
    {
        static const char *fs_pt =
            "#version 450 core\n"
            "out vec4 o;\n"
            "void main() {\n"
            "  gl_PointParameters p = gl_Point;\n"
            "  o = vec4(p.size / 8.0, p.fadeThresholdSize / 4.0, p.distanceConstantAttenuation, 1.0);\n"
            "}\n";
        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_fsq);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_pt);
        if (!vs || !fs) {
            if (vs) glDeleteShader(vs);
            if (fs) glDeleteShader(fs);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "FAIL: builtin_state gl_Point link: %s\n", log);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        glUseProgram(prog);

        uint8_t px[4] = {0};
        glPointSize(4.0f);
        glPointParameterf(GL_POINT_FADE_THRESHOLD_SIZE, 2.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 128) > 4 || abs((int)px[1] - 128) > 4 || px[2] < 251) {
            fprintf(stderr, "FAIL: gl_Point(4,2) got (%u,%u,%u)\n", px[0], px[1], px[2]);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }

        glPointSize(2.0f);
        glPointParameterf(GL_POINT_FADE_THRESHOLD_SIZE, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 64) > 4 || abs((int)px[1] - 64) > 4 || px[2] < 251) {
            fprintf(stderr, "FAIL: gl_Point(2,1) got (%u,%u,%u)\n", px[0], px[1], px[2]);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        glPointSize(1.0f);
        glDeleteProgram(prog);
    }

    /* 4. Live gl_ClipPlane + gl_MaxClipPlanes. */
    {
        static const char *fs_cp =
            "#version 450 core\n"
            "out vec4 o;\n"
            "void main() {\n"
            "  vec4 p0 = gl_ClipPlane[0];\n"
            "  vec4 pN = gl_ClipPlane[gl_MaxClipPlanes - 1];\n"
            "  o = vec4(p0.x, p0.y, pN.x, float(gl_MaxClipPlanes) / 16.0);\n"
            "}\n";
        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_fsq);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_cp);
        if (!vs || !fs) {
            if (vs) glDeleteShader(vs);
            if (fs) glDeleteShader(fs);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "FAIL: builtin_state gl_ClipPlane link: %s\n", log);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        glUseProgram(prog);

        const GLdouble p0a[4] = {0.25, 0.5, 0.75, 1.0};
        const GLdouble p7[4]  = {0.5, 0.25, 0.0, 1.0};
        glClipPlane(GL_CLIP_DISTANCE0 + 0, p0a);
        glClipPlane(GL_CLIP_DISTANCE0 + 7, p7);
        uint8_t px[4] = {0};
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 64) > 4 || abs((int)px[1] - 128) > 4 ||
            abs((int)px[2] - 128) > 4 || abs((int)px[3] - 128) > 4) {
            fprintf(stderr, "FAIL: gl_ClipPlane initial got (%u,%u,%u,%u)\n",
                    px[0], px[1], px[2], px[3]);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }

        const GLdouble p0b[4] = {0.75, 0.25, 0.0, 1.0};
        glClipPlane(GL_CLIP_DISTANCE0 + 0, p0b);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (abs((int)px[0] - 191) > 4 || abs((int)px[1] - 64) > 4) {
            fprintf(stderr, "FAIL: gl_ClipPlane updated got (%u,%u,%u,%u)\n",
                    px[0], px[1], px[2], px[3]);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        glDeleteProgram(prog);
    }

    /* 5. Live gl_DepthRange in compute shader. */
    {
        static const char *cs_src =
            "#version 450 core\n"
            "layout(local_size_x = 1) in;\n"
            "layout(std430, binding = 0) buffer Out { vec4 v; };\n"
            "void main() {\n"
            "  v = vec4(gl_DepthRange.near, gl_DepthRange.far, gl_DepthRange.diff, 1.0);\n"
            "}\n";
        GLuint cs = compile_shader(GL_COMPUTE_SHADER, cs_src);
        if (!cs) {
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, cs);
        glLinkProgram(prog);
        glDeleteShader(cs);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "FAIL: builtin_state CS link: %s\n", log);
            glDeleteProgram(prog);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
        GLuint ssbo = 0;
        glGenBuffers(1, &ssbo);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
        const float zero[4] = {0, 0, 0, 0};
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(zero), zero, GL_DYNAMIC_READ);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

        glDepthRange(0.2, 0.6);
        glUseProgram(prog);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glFinish();

        float out[4] = {0, 0, 0, 0};
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(out), out);
        glDepthRange(0.0, 1.0);
        glDeleteBuffers(1, &ssbo);
        glDeleteProgram(prog);
        if (fabsf(out[0] - 0.2f) > 1e-4f || fabsf(out[1] - 0.6f) > 1e-4f ||
            fabsf(out[2] - 0.4f) > 1e-4f || fabsf(out[3] - 1.0f) > 1e-4f) {
            fprintf(stderr, "FAIL: CS gl_DepthRange got (%.4f,%.4f,%.4f,%.4f)\n",
                    out[0], out[1], out[2], out[3]);
            glDeleteVertexArrays(1, &vao);
            return 1;
        }
    }

    glDeleteVertexArrays(1, &vao);
    glViewport(0, 0, 64, 64);
    printf("PASS: test_builtin_state_uniforms\n");
    return 0;
}

static int test_newly_advertised_desktop_extensions(void)
{
    static const char *const kExpected[8] = {
        "GL_EXT_texture_storage",
        "GL_EXT_draw_buffers2",
        "GL_KHR_robustness",
        "GL_ARB_texture_border_clamp",
        "GL_EXT_post_depth_coverage",
        "GL_EXT_texture_compression_rgtc",
        "GL_EXT_framebuffer_sRGB",
        "GL_EXT_texture_swizzle",
    };

    /* 1. Verify extension advertisement and exact count. */
    GLint num_ext = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &num_ext);
    if (num_ext != 158) {
        fprintf(stderr, "FAIL: expected GL_NUM_EXTENSIONS == 158, got %d\n", num_ext);
        return 1;
    }
    int found[8] = {0};
    for (GLint i = 0; i < num_ext; i++) {
        const char *ext = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (!ext) continue;
        for (int j = 0; j < 8; j++) {
            if (strcmp(ext, kExpected[j]) == 0) {
                found[j] = 1;
            }
        }
    }
    for (int j = 0; j < 8; j++) {
        if (!found[j]) {
            fprintf(stderr, "FAIL: missing advertised extension %s\n", kExpected[j]);
            return 1;
        }
    }

    while (glGetError() != GL_NO_ERROR) {}

    /* 2. GL_EXT_texture_storage: glTexStorage{1,2,3}DEXT aliases. */
    GLuint texs[3] = {0, 0, 0};
    glGenTextures(3, texs);
    glBindTexture(GL_TEXTURE_1D, texs[0]);
    glTexStorage1DEXT(GL_TEXTURE_1D, 2, GL_RGBA8, 8);
    GLint imm = 0;
    glGetTexParameteriv(GL_TEXTURE_1D, GL_TEXTURE_IMMUTABLE_FORMAT, &imm);
    if (imm != GL_TRUE || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: glTexStorage1DEXT immutable=%d\n", imm);
        return 1;
    }
    glBindTexture(GL_TEXTURE_2D, texs[1]);
    glTexStorage2DEXT(GL_TEXTURE_2D, 2, GL_RGBA8, 8, 8);
    imm = 0;
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_IMMUTABLE_FORMAT, &imm);
    if (imm != GL_TRUE || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: glTexStorage2DEXT immutable=%d\n", imm);
        return 1;
    }
    glBindTexture(GL_TEXTURE_3D, texs[2]);
    glTexStorage3DEXT(GL_TEXTURE_3D, 2, GL_RGBA8, 4, 4, 4);
    imm = 0;
    glGetTexParameteriv(GL_TEXTURE_3D, GL_TEXTURE_IMMUTABLE_FORMAT, &imm);
    if (imm != GL_TRUE || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: glTexStorage3DEXT immutable=%d\n", imm);
        return 1;
    }

    /* 3. GL_EXT_draw_buffers2: glColorMaskIndexedEXT alias. */
    glColorMaskIndexedEXT(0, GL_TRUE, GL_FALSE, GL_TRUE, GL_FALSE);
    GLboolean mask[4] = {0, 0, 0, 0};
    glGetBooleani_v(GL_COLOR_WRITEMASK, 0, mask);
    if (mask[0] != GL_TRUE || mask[1] != GL_FALSE ||
        mask[2] != GL_TRUE || mask[3] != GL_FALSE ||
        glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: glColorMaskIndexedEXT mask=(%d,%d,%d,%d)\n",
                mask[0], mask[1], mask[2], mask[3]);
        return 1;
    }
    glColorMaskIndexedEXT(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    /* 4. GL_KHR_robustness: reset status, queries, ReadnPixels, GetnUniform*. */
    if (glGetGraphicsResetStatus() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: glGetGraphicsResetStatus != GL_NO_ERROR\n");
        return 1;
    }
    GLint strat = 0;
    glGetIntegerv(GL_RESET_NOTIFICATION_STRATEGY, &strat);
    if (strat != GL_NO_RESET_NOTIFICATION || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL_RESET_NOTIFICATION_STRATEGY got 0x%x\n", (unsigned)strat);
        return 1;
    }
    GLboolean robust = GL_TRUE;
    glGetBooleanv(GL_CONTEXT_ROBUST_ACCESS, &robust);
    if (robust != GL_FALSE || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL_CONTEXT_ROBUST_ACCESS got %d\n", (int)robust);
        return 1;
    }
    {
        uint8_t px[8] = {0xAA, 0xAA, 0xAA, 0xAA, 0xCC, 0xCC, 0xCC, 0xCC};
        glReadnPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, 4, px);
        if (glGetError() != GL_NO_ERROR) {
            fprintf(stderr, "FAIL: glReadnPixels valid bufSize=4 failed\n");
            return 1;
        }
        uint8_t sent[4] = {0x5A, 0x5A, 0x5A, 0x5A};
        glReadnPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, 3, sent);
        if (glGetError() != GL_INVALID_OPERATION ||
            sent[0] != 0x5A || sent[1] != 0x5A || sent[2] != 0x5A || sent[3] != 0x5A) {
            fprintf(stderr, "FAIL: glReadnPixels bufSize=3 did not reject cleanly\n");
            return 1;
        }
    }
    {
        static const char *vs_src =
            "#version 450 core\n"
            "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
        static const char *fs_src =
            "#version 450 core\n"
            "uniform vec4 uF;\n"
            "uniform ivec3 uI;\n"
            "uniform uvec4 uU;\n"
            "uniform double uD;\n"
            "out vec4 o;\n"
            "void main() {\n"
            "  o = uF + vec4(uI, 0.0) + vec4(uU) + vec4(float(uD));\n"
            "}\n";
        GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
        if (!vs || !fs) {
            if (vs) glDeleteShader(vs);
            if (fs) glDeleteShader(fs);
            return 1;
        }
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(prog, sizeof(log), NULL, log);
            fprintf(stderr, "FAIL: robustness uniform program link: %s\n", log);
            glDeleteProgram(prog);
            return 1;
        }
        GLint locF = glGetUniformLocation(prog, "uF");
        GLint locI = glGetUniformLocation(prog, "uI");
        GLint locU = glGetUniformLocation(prog, "uU");
        GLint locD = glGetUniformLocation(prog, "uD");
        if (locF < 0 || locI < 0 || locU < 0 || locD < 0) {
            fprintf(stderr, "FAIL: robustness uniform locations (%d,%d,%d,%d)\n",
                    locF, locI, locU, locD);
            glDeleteProgram(prog);
            return 1;
        }
        const GLfloat valF[4] = {1.5f, -2.25f, 3.75f, 4.0f};
        const GLint   valI[3] = {11, -22, 33};
        const GLuint  valU[4] = {100u, 200u, 300u, 400u};
        const GLdouble valD   = 123456789.125; /* requires >24-bit mantissa precision */
        glUseProgram(prog);
        glUniform4fv(locF, 1, valF);
        glUniform3iv(locI, 1, valI);
        glUniform4uiv(locU, 1, valU);
        glUniform1d(locD, valD);
        if (glGetError() != GL_NO_ERROR) {
            fprintf(stderr, "FAIL: glUniform* setup failed\n");
            glDeleteProgram(prog);
            return 1;
        }

        GLfloat outF[6] = {9, 9, 9, 9, -77.0f, -77.0f};
        glGetnUniformfv(prog, locF, (GLsizei)sizeof(outF), outF);
        if (glGetError() != GL_NO_ERROR ||
            memcmp(outF, valF, sizeof(valF)) != 0 ||
            outF[4] != -77.0f || outF[5] != -77.0f) {
            fprintf(stderr, "FAIL: glGetnUniformfv valid/sentinel check\n");
            glDeleteProgram(prog);
            return 1;
        }
        GLfloat badF[4] = {-1.0f, -2.0f, -3.0f, -4.0f};
        glGetnUniformfv(prog, locF, 3 * (GLsizei)sizeof(GLfloat), badF);
        if (glGetError() != GL_INVALID_OPERATION || badF[0] != -1.0f || badF[3] != -4.0f) {
            fprintf(stderr, "FAIL: glGetnUniformfv short bufSize check\n");
            glDeleteProgram(prog);
            return 1;
        }
        glGetnUniformfv(prog, locF, 3 * (GLsizei)sizeof(GLfloat), NULL);
        if (glGetError() != GL_INVALID_OPERATION) {
            fprintf(stderr, "FAIL: glGetnUniformfv NULL params short bufSize check\n");
            glDeleteProgram(prog);
            return 1;
        }

        GLint outI[5] = {0, 0, 0, 0x5555, 0x5555};
        glGetnUniformiv(prog, locI, (GLsizei)sizeof(outI), outI);
        if (glGetError() != GL_NO_ERROR ||
            memcmp(outI, valI, sizeof(valI)) != 0 ||
            outI[3] != 0x5555 || outI[4] != 0x5555) {
            fprintf(stderr, "FAIL: glGetnUniformiv valid/sentinel check\n");
            glDeleteProgram(prog);
            return 1;
        }
        GLint badI[3] = {7, 8, 9};
        glGetnUniformiv(prog, locI, 2 * (GLsizei)sizeof(GLint), badI);
        if (glGetError() != GL_INVALID_OPERATION || badI[0] != 7 || badI[2] != 9) {
            fprintf(stderr, "FAIL: glGetnUniformiv short bufSize check\n");
            glDeleteProgram(prog);
            return 1;
        }

        GLuint outU[6] = {0, 0, 0, 0, 0xDEADBEEFu, 0xDEADBEEFu};
        glGetnUniformuiv(prog, locU, (GLsizei)sizeof(outU), outU);
        if (glGetError() != GL_NO_ERROR ||
            memcmp(outU, valU, sizeof(valU)) != 0 ||
            outU[4] != 0xDEADBEEFu || outU[5] != 0xDEADBEEFu) {
            fprintf(stderr, "FAIL: glGetnUniformuiv valid/sentinel check\n");
            glDeleteProgram(prog);
            return 1;
        }
        GLuint badU[4] = {1u, 2u, 3u, 4u};
        glGetnUniformuiv(prog, locU, 3 * (GLsizei)sizeof(GLuint), badU);
        if (glGetError() != GL_INVALID_OPERATION || badU[0] != 1u || badU[3] != 4u) {
            fprintf(stderr, "FAIL: glGetnUniformuiv short bufSize check\n");
            glDeleteProgram(prog);
            return 1;
        }

        GLdouble outD[3] = {0.0, -999.0, -999.0};
        glGetnUniformdv(prog, locD, (GLsizei)sizeof(outD), outD);
        if (glGetError() != GL_NO_ERROR ||
            outD[0] != valD || outD[1] != -999.0 || outD[2] != -999.0) {
            fprintf(stderr, "FAIL: glGetnUniformdv precision/sentinel check (got %.17g)\n", outD[0]);
            glDeleteProgram(prog);
            return 1;
        }
        GLdouble badD = -42.0;
        glGetnUniformdv(prog, locD, 4, &badD);
        if (glGetError() != GL_INVALID_OPERATION || badD != -42.0) {
            fprintf(stderr, "FAIL: glGetnUniformdv short bufSize check\n");
            glDeleteProgram(prog);
            return 1;
        }

        glDeleteProgram(prog);
    }

    /* 5. GL_EXT_post_depth_coverage: GLSL extension directive + predefined macro. */
    {
        static const char *pdc_src =
            "#version 450 core\n"
            "#extension GL_EXT_post_depth_coverage : require\n"
            "#ifndef GL_EXT_post_depth_coverage\n"
            "#error missing macro\n"
            "#endif\n"
            "layout(post_depth_coverage) in;\n"
            "out vec4 o;\n"
            "void main(){ o = vec4(1.0); }\n";
        GLuint pdc = compile_shader(GL_FRAGMENT_SHADER, pdc_src);
        if (!pdc) {
            fprintf(stderr, "FAIL: GL_EXT_post_depth_coverage shader compile\n");
            return 1;
        }
        glDeleteShader(pdc);
    }

    /* 6. GL_ARB_texture_border_clamp & 7. GL_EXT_texture_swizzle. */
    glBindTexture(GL_TEXTURE_2D, texs[1]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const GLfloat border[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    GLint ws = 0, wt = 0;
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, &ws);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, &wt);
    if (ws != GL_CLAMP_TO_BORDER || wt != GL_CLAMP_TO_BORDER || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL_ARB_texture_border_clamp wrap=(0x%x,0x%x)\n",
                (unsigned)ws, (unsigned)wt);
        return 1;
    }

    const GLint swz_in[4] = {GL_BLUE, GL_GREEN, GL_RED, GL_ONE};
    GLint swz_out[4] = {0, 0, 0, 0};
    glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swz_in);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swz_out);
    if (memcmp(swz_in, swz_out, sizeof(swz_in)) != 0 || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL_EXT_texture_swizzle mismatch\n");
        return 1;
    }

    /* 8. GL_EXT_framebuffer_sRGB. */
    glEnable(GL_FRAMEBUFFER_SRGB);
    GLboolean srgb_on = glIsEnabled(GL_FRAMEBUFFER_SRGB);
    glDisable(GL_FRAMEBUFFER_SRGB);
    if (srgb_on != GL_TRUE || glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL_EXT_framebuffer_sRGB enabled=%d\n", (int)srgb_on);
        return 1;
    }

    /* 9. GL_EXT_texture_compression_rgtc. */
    GLuint rgtc_tex = 0;
    glGenTextures(1, &rgtc_tex);
    glBindTexture(GL_TEXTURE_2D, rgtc_tex);
    const uint8_t rgtc_block[8] = {0xFF, 0x00, 0, 0, 0, 0, 0, 0};
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           4, 4, 0, sizeof(rgtc_block), rgtc_block);
    if (glGetError() != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL_EXT_texture_compression_rgtc upload failed\n");
        glDeleteTextures(1, &rgtc_tex);
        return 1;
    }
    glDeleteTextures(1, &rgtc_tex);
    glDeleteTextures(3, texs);

    printf("PASS: test_newly_advertised_desktop_extensions\n");
    return 0;
}

static int test_r8_swizzle_bake_and_subimage_updates(void)
{
    enum { kSwzSize = 64 };
    static const char *kVs =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "out vec2 vUv;\n"
        "void main() {\n"
        "  vUv = aPos * 0.5 + 0.5;\n"
        "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *kFs =
        "#version 330 core\n"
        "uniform sampler2D uTex;\n"
        "in vec2 vUv;\n"
        "out vec4 o;\n"
        "void main() { o = texture(uTex, vUv); }\n";
    static const float kQuad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f,
        -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f
    };

    while (glGetError() != GL_NO_ERROR) {
    }

    GLuint vs = compile_shader(GL_VERTEX_SHADER, kVs);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, kFs);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 1;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        glDeleteProgram(prog);
        return 1;
    }

    GLuint color = 0, fbo = 0, vao = 0, vbo = 0;
    glGenTextures(1, &color);
    glBindTexture(GL_TEXTURE_2D, color);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, kSwzSize, kSwzSize, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(kQuad), kQuad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (const void *)0);

    uint8_t ramp[kSwzSize * kSwzSize];
    for (int y = 0; y < kSwzSize; y++) {
        for (int x = 0; x < kSwzSize; x++) {
            ramp[y * kSwzSize + x] = (uint8_t)(x * 4);
        }
    }

    uint8_t px[kSwzSize * kSwzSize * 4];
    int rc = 0;
    GLint loc = glGetUniformLocation(prog, "uTex");
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glViewport(0, 0, kSwzSize, kSwzSize);

    /* Helper macro to sample a texture into px[]. */
#define SWZ_DRAW_AND_READ(t) do { \
    glBindFramebuffer(GL_FRAMEBUFFER, fbo); \
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f); \
    glClear(GL_COLOR_BUFFER_BIT); \
    glUseProgram(prog); \
    glActiveTexture(GL_TEXTURE0); \
    glBindTexture(GL_TEXTURE_2D, (t)); \
    glUniform1i(loc, 0); \
    glBindVertexArray(vao); \
    glDrawArrays(GL_TRIANGLES, 0, 6); \
    glFinish(); \
    memset(px, 0, sizeof(px)); \
    glReadPixels(0, 0, kSwzSize, kSwzSize, GL_RGBA, GL_UNSIGNED_BYTE, px); \
} while (0)

    /* 1. ModernUI exact sequence */
    {
        GLuint t = 0;
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8, kSwzSize, kSwzSize);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_RED);
        glBindTexture(GL_TEXTURE_2D, 0);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
        glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTextureSubImage2D(t, 0, 0, 0, kSwzSize, kSwzSize, GL_RED, GL_UNSIGNED_BYTE, ramp);
        SWZ_DRAW_AND_READ(t);
        for (int x = 0; x < kSwzSize; x += 8) {
            const uint8_t *p = &px[x * 4];
            if (p[0] != 255 || p[1] != 255 || p[2] != 255 || p[3] != (uint8_t)(x * 4)) {
                fprintf(stderr, "FAIL: r8_swz ModernUI x=%d got=(%u,%u,%u,%u) want=(255,255,255,%u)\n",
                        x, p[0], p[1], p[2], p[3], (unsigned)(x * 4));
                rc = 1;
                break;
            }
        }
        glDeleteTextures(1, &t);
    }

    /* 2. Post-bind incremental DSA glyph stitch */
    if (rc == 0) {
        GLuint t = 0;
        uint8_t zeros[kSwzSize * kSwzSize];
        uint8_t patch[16 * 16];
        memset(zeros, 0, sizeof(zeros));
        memset(patch, 200, sizeof(patch));
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8, kSwzSize, kSwzSize);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_RED);
        glBindTexture(GL_TEXTURE_2D, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTextureSubImage2D(t, 0, 0, 0, kSwzSize, kSwzSize, GL_RED, GL_UNSIGNED_BYTE, zeros);
        SWZ_DRAW_AND_READ(t);
        glTextureSubImage2D(t, 0, 16, 16, 16, 16, GL_RED, GL_UNSIGNED_BYTE, patch);
        SWZ_DRAW_AND_READ(t);
        const uint8_t *bg = &px[(4 * kSwzSize + 4) * 4];
        const uint8_t *fg = &px[(20 * kSwzSize + 20) * 4];
        if (bg[0] != 255 || bg[1] != 255 || bg[2] != 255 || bg[3] != 0 ||
            fg[0] != 255 || fg[1] != 255 || fg[2] != 255 || fg[3] != 200) {
            fprintf(stderr, "FAIL: r8_swz stitch bg=(%u,%u,%u,%u) fg=(%u,%u,%u,%u)\n",
                    bg[0], bg[1], bg[2], bg[3], fg[0], fg[1], fg[2], fg[3]);
            rc = 1;
        }
        glDeleteTextures(1, &t);
    }

    /* 3. Swizzle roundtrip on GL_R8: identity -> RRRR -> AAAA -> identity */
    if (rc == 0) {
        GLuint t = 0;
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, kSwzSize, kSwzSize, 0, GL_RED, GL_UNSIGNED_BYTE, ramp);
        glBindTexture(GL_TEXTURE_2D, 0);

        SWZ_DRAW_AND_READ(t);
        for (int x = 0; x < kSwzSize; x += 8) {
            const uint8_t *p = &px[x * 4];
            if (p[0] != (uint8_t)(x * 4) || p[1] != 0 || p[2] != 0 || p[3] != 255) {
                fprintf(stderr, "FAIL: r8_swz roundtrip id1 x=%d got=(%u,%u,%u,%u)\n",
                        x, p[0], p[1], p[2], p[3]);
                rc = 1;
                break;
            }
        }
        if (rc == 0) {
            glBindTexture(GL_TEXTURE_2D, t);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_RED);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_RED);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_RED);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_RED);
            glBindTexture(GL_TEXTURE_2D, 0);
            SWZ_DRAW_AND_READ(t);
            for (int x = 0; x < kSwzSize; x += 8) {
                const uint8_t *p = &px[x * 4];
                const uint8_t v = (uint8_t)(x * 4);
                if (p[0] != v || p[1] != v || p[2] != v || p[3] != v) {
                    fprintf(stderr, "FAIL: r8_swz roundtrip RRRR x=%d got=(%u,%u,%u,%u)\n",
                            x, p[0], p[1], p[2], p[3]);
                    rc = 1;
                    break;
                }
            }
        }
        if (rc == 0) {
            glBindTexture(GL_TEXTURE_2D, t);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_ALPHA);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_ALPHA);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_ALPHA);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_ALPHA);
            glBindTexture(GL_TEXTURE_2D, 0);
            SWZ_DRAW_AND_READ(t);
            const uint8_t *p = &px[16 * 4];
            if (p[0] != 255 || p[1] != 255 || p[2] != 255 || p[3] != 255) {
                fprintf(stderr, "FAIL: r8_swz roundtrip AAAA got=(%u,%u,%u,%u)\n",
                        p[0], p[1], p[2], p[3]);
                rc = 1;
            }
        }
        if (rc == 0) {
            glBindTexture(GL_TEXTURE_2D, t);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_RED);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_GREEN);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_BLUE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_ALPHA);
            glBindTexture(GL_TEXTURE_2D, 0);
            SWZ_DRAW_AND_READ(t);
            for (int x = 0; x < kSwzSize; x += 8) {
                const uint8_t *p = &px[x * 4];
                if (p[0] != (uint8_t)(x * 4) || p[1] != 0 || p[2] != 0 || p[3] != 255) {
                    fprintf(stderr, "FAIL: r8_swz roundtrip id2 x=%d got=(%u,%u,%u,%u)\n",
                            x, p[0], p[1], p[2], p[3]);
                    rc = 1;
                    break;
                }
            }
        }
        glDeleteTextures(1, &t);
    }

    /* 4. Mipmapped GL_R8 (LINEAR_MIPMAP_LINEAR + glGenerateMipmap) with oooR */
    if (rc == 0) {
        GLuint t = 0;
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 6);
        glTexStorage2D(GL_TEXTURE_2D, 7, GL_R8, kSwzSize, kSwzSize);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_ONE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_RED);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, kSwzSize, kSwzSize, GL_RED, GL_UNSIGNED_BYTE, ramp);
        glGenerateMipmap(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, 0);
        SWZ_DRAW_AND_READ(t);
        for (int x = 0; x < kSwzSize; x += 8) {
            const uint8_t *p = &px[x * 4];
            if (p[0] != 255 || p[1] != 255 || p[2] != 255 || p[3] != (uint8_t)(x * 4)) {
                fprintf(stderr, "FAIL: r8_swz mipmap x=%d got=(%u,%u,%u,%u) want=(255,255,255,%u)\n",
                        x, p[0], p[1], p[2], p[3], (unsigned)(x * 4));
                rc = 1;
                break;
            }
        }
        glDeleteTextures(1, &t);
    }

#undef SWZ_DRAW_AND_READ

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: r8_swz GL error 0x%x\n", (unsigned)err);
        rc = 1;
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &color);
    glDeleteProgram(prog);
    if (rc == 0) {
        printf("  [PASS] r8_swizzle_bake_and_subimage_updates\n");
    }
    return rc;
}

static int test_provoking_last_cow_ibo_reuse_no_stale_cache(void)
{
    static const char *vs_src =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "layout(location = 1) in vec4 aColor;\n"
        "flat out vec4 vColor;\n"
        "void main() {\n"
        "    vColor = aColor;\n"
        "    gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "#version 330 core\n"
        "flat in vec4 vColor;\n"
        "out vec4 oColor;\n"
        "void main() {\n"
        "    oColor = vColor;\n"
        "}\n";

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 1;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "FAIL: provoking_last_cow_ibo link: %s\n", log);
        glDeleteProgram(prog);
        return 1;
    }

    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);

    GLuint tex = 0, fbo = 0, vao = 0, vbo = 0, ibo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FAIL: provoking_last_cow_ibo FBO incomplete\n");
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
        glDeleteProgram(prog);
        return 1;
    }

    /* Indices 0..2 cover the viewport with provoking (last) vertex 2 = RED.
     * Indices 3..5 cover the viewport with provoking (last) vertex 5 = GREEN. */
    const float verts[] = {
        /* x,    y,    r,    g,    b,    a */
        -1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
         3.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
        -1.0f,  3.0f, 1.0f, 0.0f, 0.0f, 1.0f,
        -1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
         3.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
        -1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f,
    };
    uint8_t init_ibo[4096];
    memset(init_ibo, 0, sizeof(init_ibo));
    const uint16_t idx_red[3] = {0, 1, 2};
    const uint16_t idx_green[3] = {3, 4, 5};

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (const void *)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (const void *)(2 * sizeof(float)));

    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)sizeof(init_ibo), init_ibo, GL_DYNAMIC_DRAW);

    glUseProgram(prog);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);

    int rc = 0;
    /* Phase A: alternating subdata updates across frames (forces BufferCowPool reuse). */
    glViewport(0, 0, 32, 32);
    for (int iter = 0; iter < 20; ++iter) {
        const int want_green = (iter & 1);
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof(idx_red),
                        want_green ? idx_green : idx_red);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, (const void *)0);
        glFinish();

        uint8_t px[4] = {0};
        glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (want_green) {
            if (px[1] < 245 || px[0] > 10) {
                fprintf(stderr, "FAIL: provoking_last_cow_ibo iter=%d expected GREEN got (%u,%u,%u,%u)\n",
                        iter, px[0], px[1], px[2], px[3]);
                rc = 1;
                break;
            }
        } else {
            if (px[0] < 245 || px[1] > 10) {
                fprintf(stderr, "FAIL: provoking_last_cow_ibo iter=%d expected RED got (%u,%u,%u,%u)\n",
                        iter, px[0], px[1], px[2], px[3]);
                rc = 1;
                break;
            }
        }
    }

    /* Phase B: two back-to-back draws in the same CB with CoW slot rotation. */
    if (rc == 0) {
        for (int iter = 0; iter < 12; ++iter) {
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);

            glViewport(0, 0, 16, 32);
            glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof(idx_red), idx_red);
            glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, (const void *)0);

            glViewport(16, 0, 16, 32);
            glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof(idx_green), idx_green);
            glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();

            uint8_t px_l[4] = {0}, px_r[4] = {0};
            glReadPixels(8, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_l);
            glReadPixels(24, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_r);
            if (px_l[0] < 245 || px_l[1] > 10 || px_r[0] > 10 || px_r[1] < 245) {
                fprintf(stderr,
                        "FAIL: provoking_last_cow_ibo same-CB iter=%d left=(%u,%u,%u) right=(%u,%u,%u)\n",
                        iter, px_l[0], px_l[1], px_l[2], px_r[0], px_r[1], px_r[2]);
                rc = 1;
                break;
            }
        }
    }

    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    if (rc == 0) {
        printf("  [PASS] provoking_last_cow_ibo_reuse_no_stale_cache\n");
    }
    return rc;
}

int main(void)
{
    setenv("MGL_PERF_SUMMARY", "1", 0);

    GLMContext ctx = createGLMContext(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV,
                                      GL_DEPTH_COMPONENT, GL_FLOAT, 0, 0);
    if (!ctx) {
        fprintf(stderr, "FAIL: createGLMContext\n");
        return 1;
    }
    if (!CppCreateMGLRendererHeadless(ctx)) {
        fprintf(stderr, "FAIL: CppCreateMGLRendererHeadless\n");
        return 1;
    }
    MGLsetCurrentContext(ctx);
    while (glGetError() != GL_NO_ERROR) {
    }

    /* Packet engine path is unconditional. */

    /* 1. Buffer copy test (exercises v2 resource registration + CopyBuffer packet) */
    GLuint bufs[2] = {0, 0};
    glGenBuffers(2, bufs);
    uint32_t src_data[16];
    uint32_t dst_data[16];
    for (uint32_t i = 0; i < 16; i++) {
        src_data[i] = 0xA5000000u | i;
        dst_data[i] = 0u;
    }
    glBindBuffer(GL_COPY_READ_BUFFER, bufs[0]);
    glBufferData(GL_COPY_READ_BUFFER, sizeof(src_data), src_data, GL_STATIC_DRAW);
    glBindBuffer(GL_COPY_WRITE_BUFFER, bufs[1]);
    glBufferData(GL_COPY_WRITE_BUFFER, sizeof(dst_data), NULL, GL_STATIC_DRAW);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizeof(src_data));
    glFinish();

    uint32_t readback[16] = {0};
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(readback), readback);
    if (memcmp(src_data, readback, sizeof(src_data)) != 0) {
        fprintf(stderr, "FAIL: glCopyBufferSubData readback mismatch\n");
        return 1;
    }

    /* 2. FBO + Clear + DrawArrays test */
    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FAIL: FBO incomplete\n");
        return 1;
    }

    glViewport(0, 0, 64, 64);
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    GLuint prog = build_program();
    if (!prog) {
        return 1;
    }
    static const float tri[6] = {
        -1.0f, -1.0f,
         3.0f, -1.0f,
        -1.0f,  3.0f
    };
    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(tri), tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (const void *)0);

    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL error 0x%x\n", (unsigned)err);
        return 1;
    }

    uint8_t px[4] = {0, 0, 0, 0};
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (px[0] > 10 || px[1] < 245 || px[2] > 10) {
        fprintf(stderr, "FAIL: expected green pixel, got (%u,%u,%u,%u)\n",
                px[0], px[1], px[2], px[3]);
        return 1;
    }

    MGLRenderPerfSnapshot snap = {0};
    mglRenderGetPerfSnapshot(&snap);
    uint64_t packets = 0, draws = 0, multi = 0, compute = 0, blits = 0;
    mglRenderGetStats(&packets, &draws, &multi, &compute, &blits);
    printf("live_smoke stats: packets=%llu draws=%llu multi=%llu compute=%llu blits=%llu umaBuf=%llu blitBuf=%llu\n",
           (unsigned long long)packets,
           (unsigned long long)draws,
           (unsigned long long)multi,
           (unsigned long long)compute,
           (unsigned long long)blits,
           (unsigned long long)snap.uma_cpu_buffer_copies,
           (unsigned long long)snap.blit_buffer_copies);

    if (packets == 0u || draws == 0u) {
        fprintf(stderr, "FAIL: expected packets>0, draws>0\n");
        return 1;
    }

    if (test_unaligned_stride54_blit_repack() != 0) {
        return 1;
    }
    if (test_converted_vbo_delete_reuse() != 0) {
        return 1;
    }
    if (test_integer_fbo_blend_no_abort() != 0) {
        return 1;
    }
    if (test_rt_feedback_r11f_g11f_b10f_no_corruption() != 0) {
        return 1;
    }
    if (test_uma_zero_blit_disjoint_arena_and_copy() != 0) {
        return 1;
    }
    if (test_uma_zero_blit_overlapping_write_falls_back() != 0) {
        return 1;
    }
    if (test_uma_zero_blit_ssbo_write_then_copy_hazard() != 0) {
        return 1;
    }
    if (test_uma_zero_blit_clear_buffer_idle_vs_busy() != 0) {
        return 1;
    }
    if (test_index_range_cache_many_ibos_and_invalidation() != 0) {
        return 1;
    }
    if (test_gl46_spec_review_fixes() != 0) {
        return 1;
    }
    if (test_deferred_clear_aliased_sample_view() != 0) {
        return 1;
    }
    if (test_p0_2_streaming_convert_zero_newbuffer() != 0) {
        return 1;
    }
    if (test_p0_2_unaligned_repack_cache_and_padding() != 0) {
        return 1;
    }
    if (test_p0_2_cow_pool_metal_counter_balance() != 0) {
        return 1;
    }
    if (test_global_buffer_pool_reuses_regular_buffers_and_cow() != 0) {
        return 1;
    }
    if (test_tbdr_invalidate_and_batched_clears() != 0) {
        return 1;
    }
    if (test_hsr_identity_blend_a2c_and_live_air_pso() != 0) {
        return 1;
    }
    if (test_newly_advertised_desktop_extensions() != 0) {
        return 1;
    }
    if (test_builtin_state_uniforms() != 0) {
        return 1;
    }
    if (test_r8_swizzle_bake_and_subimage_updates() != 0) {
        return 1;
    }
    if (test_provoking_last_cow_ibo_reuse_no_stale_cache() != 0) {
        return 1;
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);

    MGLsetCurrentContext(NULL);
    destroyGLMContext(ctx);
    ctx = NULL;
    if (test_dynamic_context_and_formats() != 0) {
        return 1;
    }

    printf("PASS: test_live_smoke\n");
    return 0;
}
