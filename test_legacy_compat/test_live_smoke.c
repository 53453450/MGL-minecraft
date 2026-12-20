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

int main(void)
{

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

    uint64_t packets = 0, draws = 0, multi = 0, compute = 0, blits = 0;
    mglRenderGetStats(&packets, &draws, &multi, &compute, &blits);
    printf("live_smoke stats: packets=%llu draws=%llu multi=%llu compute=%llu blits=%llu\n",
           (unsigned long long)packets,
           (unsigned long long)draws,
           (unsigned long long)multi,
           (unsigned long long)compute,
           (unsigned long long)blits);

    if (packets == 0u || draws == 0u || blits == 0u) {
        fprintf(stderr, "FAIL: expected packets>0, draws>0, blits>0\n");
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

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);

    printf("PASS: test_live_smoke\n");
    return 0;
}
