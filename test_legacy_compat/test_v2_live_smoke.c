/* SPDX-License-Identifier: LGPL-3.0-only
 * End-to-end headless smoke test for MGL v2 packet engine live integration
 * (MGL_V2_PACKET_PATH=1) against libmgl.dylib.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <GL/glcorearb.h>
#include "glm_context.h"
#include "mgl_platform_shell_result.h"
#include "mgl_render_api_v2.h"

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

int main(void)
{
    setenv("MGL_V2_PACKET_PATH", "1", 1);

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

    if (!mglRenderV2PacketPathEnabled()) {
        fprintf(stderr, "FAIL: mglRenderV2PacketPathEnabled() is 0\n");
        return 1;
    }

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
    glBufferData(GL_COPY_WRITE_BUFFER, sizeof(dst_data), dst_data, GL_STATIC_DRAW);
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
    mglRenderV2GetStats(&packets, &draws, &multi, &compute, &blits);
    printf("v2_live_smoke stats: packets=%llu draws=%llu multi=%llu compute=%llu blits=%llu\n",
           (unsigned long long)packets,
           (unsigned long long)draws,
           (unsigned long long)multi,
           (unsigned long long)compute,
           (unsigned long long)blits);

    if (packets == 0u || draws == 0u || blits == 0u) {
        fprintf(stderr, "FAIL: expected packets>0, draws>0, blits>0\n");
        return 1;
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);

    printf("PASS: test_v2_live_smoke\n");
    return 0;
}
