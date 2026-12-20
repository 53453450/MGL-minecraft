/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Multi-threaded OpenGL Context Handoff test modeling Forge/NeoForge
 * earlyWindowControl = true on macOS:
 *   1. Main thread creates window via glfwCreateWindow() (must stay unbound).
 *   2. Worker thread 1 binds context, creates shader/VAO/VBO/FBO/texture,
 *      renders known color to FBO, and releases without swapping.
 *   3. Worker thread 1 runs 6 frames alternating swapInterval 1 and 0, each
 *      doing MakeCurrent(window) -> draw -> SwapBuffers -> MakeCurrent(NULL),
 *      while main thread polls events.
 *   4. Main thread reclaims context, verifies Worker 1's FBO pixels via
 *      glReadPixels, draws with Worker 1's objects, swaps 3 times, releases.
 *   5. Worker thread 2 binds context, clears FBO to a new color, verifies
 *      via glReadPixels, swaps, releases.
 *   6. Main thread destroys window while unbound and terminates GLFW.
 */

#define GLFW_INCLUDE_NONE

#include <GLFW/glfw3.h>
#include <GL/glcorearb.h>
#include <mgl/api.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void check_gl_error(const char *stage)
{
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: GL error 0x%x at %s\n", (unsigned)err, stage);
        exit(1);
    }
}

static void check_pixel_near(const char *stage,
                             const uint8_t px[4],
                             int er, int eg, int eb, int ea,
                             int tol)
{
    int dr = abs((int)px[0] - er);
    int dg = abs((int)px[1] - eg);
    int db = abs((int)px[2] - eb);
    int da = abs((int)px[3] - ea);
    if (dr > tol || dg > tol || db > tol || da > tol) {
        fprintf(stderr,
                "FAIL: pixel mismatch at %s: got (%u,%u,%u,%u), expected (%d,%d,%d,%d) +/- %d\n",
                stage,
                (unsigned)px[0], (unsigned)px[1], (unsigned)px[2], (unsigned)px[3],
                er, eg, eb, ea, tol);
        exit(1);
    }
}

static GLuint compile_shader(GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetShaderInfoLog(sh, (GLsizei)sizeof(log) - 1, NULL, log);
        fprintf(stderr, "FAIL: shader compile error: %s\n", log);
        exit(1);
    }
    return sh;
}

static GLuint create_program(void)
{
    static const char *vs_src =
        "#version 330 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "void main() {\n"
        "    gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "#version 330 core\n"
        "uniform vec4 uColor;\n"
        "out vec4 FragColor;\n"
        "void main() {\n"
        "    FragColor = uColor;\n"
        "}\n";
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetProgramInfoLog(prog, (GLsizei)sizeof(log) - 1, NULL, log);
        fprintf(stderr, "FAIL: program link error: %s\n", log);
        exit(1);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
}

typedef struct SharedObjects {
    GLFWwindow *window;
    GLuint program;
    GLint u_color;
    GLuint vao;
    GLuint vbo;
    GLuint fbo;
    GLuint tex;
    _Atomic int done;
} SharedObjects;

static void draw_quad(const SharedObjects *s, float r, float g, float b, float a)
{
    glUseProgram(s->program);
    glUniform4f(s->u_color, r, g, b, a);
    glBindVertexArray(s->vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static void *worker1_fn(void *arg)
{
    SharedObjects *s = (SharedObjects *)arg;

    /* Phase A: Init without swap (mirrors NeoForge LoadingScreenRenderer.<init>). */
    glfwMakeContextCurrent(s->window);
    if (glfwGetCurrentContext() != s->window || MGLgetCurrentContext() == NULL) {
        fprintf(stderr, "FAIL: worker1 failed to bind context in phase A\n");
        exit(1);
    }
    glfwSwapInterval(1);
    const GLubyte *ver = glGetString(GL_VERSION);
    if (!ver || ver[0] == '\0') {
        fprintf(stderr, "FAIL: glGetString(GL_VERSION) returned empty on worker1\n");
        exit(1);
    }
    fprintf(stderr, "worker1 GL_VERSION: %s\n", (const char *)ver);

    s->program = create_program();
    s->u_color = glGetUniformLocation(s->program, "uColor");

    static const float verts[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f
    };
    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(verts), verts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * (GLsizei)sizeof(float), (void *)0);

    glGenTextures(1, &s->tex);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glGenFramebuffers(1, &s->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FAIL: worker1 FBO incomplete\n");
        exit(1);
    }

    glViewport(0, 0, 64, 64);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    draw_quad(s, 0.25f, 0.50f, 0.75f, 1.0f);
    check_gl_error("worker1 phase A");

    /* Handoff without swapping. */
    glfwMakeContextCurrent(NULL);
    if (glfwGetCurrentContext() != NULL || MGLgetCurrentContext() != NULL) {
        fprintf(stderr, "FAIL: worker1 failed to unbind context in phase A\n");
        exit(1);
    }

    /* Phase B: Per-frame acquire -> draw -> swap -> release (Forge/NeoForge loop). */
    for (int i = 0; i < 6; i++) {
        const int interval = (i < 3) ? 1 : 0;
        glfwMakeContextCurrent(s->window);
        glfwSwapInterval(interval);
        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(s->window, &fbw, &fbh);
        if (fbw < 1) fbw = 1;
        if (fbh < 1) fbh = 1;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, fbw, fbh);
        glClearColor(0.1f * (float)(i + 1), 0.2f, 0.3f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        draw_quad(s, 0.2f, 0.12f * (float)(i + 1), 0.8f, 1.0f);
        check_gl_error("worker1 frame");
        glfwSwapBuffers(s->window);
        glfwMakeContextCurrent(NULL);
    }

    atomic_store_explicit(&s->done, 1, memory_order_release);
    return NULL;
}

static void *worker2_fn(void *arg)
{
    SharedObjects *s = (SharedObjects *)arg;

    glfwMakeContextCurrent(s->window);
    if (glfwGetCurrentContext() != s->window || MGLgetCurrentContext() == NULL) {
        fprintf(stderr, "FAIL: worker2 failed to bind context\n");
        exit(1);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glViewport(0, 0, 64, 64);
    glClearColor(0.75f, 0.25f, 0.50f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    uint8_t px[4] = {0};
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    check_pixel_near("worker2 fbo readback", px, 191, 64, 128, 255, 2);

    int fbw = 0, fbh = 0;
    glfwGetFramebufferSize(s->window, &fbw, &fbh);
    if (fbw < 1) fbw = 1;
    if (fbh < 1) fbh = 1;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, fbw, fbh);
    draw_quad(s, 0.75f, 0.25f, 0.50f, 1.0f);
    check_gl_error("worker2 swap");
    glfwSwapBuffers(s->window);
    glfwMakeContextCurrent(NULL);

    atomic_store_explicit(&s->done, 1, memory_order_release);
    return NULL;
}

static void pump_until_done(SharedObjects *s)
{
    while (atomic_load_explicit(&s->done, memory_order_acquire) == 0) {
        glfwPollEvents();
        usleep(1000);
    }
}

int main(void)
{
    if (!glfwInit()) {
        fprintf(stderr, "FAIL: glfwInit failed\n");
        return 1;
    }
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);

    GLFWwindow *window = glfwCreateWindow(320, 240, "MGL Context Handoff Test", NULL, NULL);
    if (!window) {
        fprintf(stderr, "FAIL: glfwCreateWindow failed\n");
        glfwTerminate();
        return 1;
    }

    /* Standard GLFW contract: context must NOT be current after creation. */
    if (glfwGetCurrentContext() != NULL || MGLgetCurrentContext() != NULL) {
        fprintf(stderr,
                "FAIL: context unexpectedly current after glfwCreateWindow (glfw=%p mgl=%p)\n",
                (void *)glfwGetCurrentContext(), (void *)MGLgetCurrentContext());
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    SharedObjects s;
    memset(&s, 0, sizeof(s));
    s.window = window;
    atomic_init(&s.done, 0);

    pthread_t th1;
    if (pthread_create(&th1, NULL, worker1_fn, &s) != 0) {
        fprintf(stderr, "FAIL: pthread_create worker1 failed\n");
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
    pump_until_done(&s);
    pthread_join(th1, NULL);

    /* Main thread takeover (setupMinecraftWindow pattern). */
    glfwMakeContextCurrent(window);
    if (glfwGetCurrentContext() != window || MGLgetCurrentContext() == NULL) {
        fprintf(stderr, "FAIL: main thread failed to reclaim context\n");
        return 1;
    }
    glfwSwapInterval(0);

    glBindFramebuffer(GL_FRAMEBUFFER, s.fbo);
    uint8_t px[4] = {0};
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    check_pixel_near("main readback worker1 fbo", px, 64, 128, 191, 255, 2);

    int fbw = 0, fbh = 0;
    glfwGetFramebufferSize(window, &fbw, &fbh);
    if (fbw < 1) fbw = 1;
    if (fbh < 1) fbh = 1;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, fbw, fbh);
    for (int i = 0; i < 3; i++) {
        glClearColor(0.2f, 0.6f, 0.4f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        draw_quad(&s, 0.9f, 0.4f, 0.1f, 1.0f);
        check_gl_error("main frame");
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    glfwMakeContextCurrent(NULL);

    /* Worker thread 2 handoff. */
    atomic_store_explicit(&s.done, 0, memory_order_release);
    pthread_t th2;
    if (pthread_create(&th2, NULL, worker2_fn, &s) != 0) {
        fprintf(stderr, "FAIL: pthread_create worker2 failed\n");
        return 1;
    }
    pump_until_done(&s);
    pthread_join(th2, NULL);

    /* Destroy while unbound from main thread. */
    if (glfwGetCurrentContext() != NULL || MGLgetCurrentContext() != NULL) {
        fprintf(stderr, "FAIL: context unexpectedly bound before destroy\n");
        return 1;
    }
    glfwDestroyWindow(window);
    glfwTerminate();

    printf("PASS: test_context_handoff\n");
    return 0;
}
