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
    if (test_tbdr_invalidate_and_batched_clears() != 0) {
        return 1;
    }
    if (test_hsr_identity_blend_a2c_and_live_air_pso() != 0) {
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
