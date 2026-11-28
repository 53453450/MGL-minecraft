/*
 * test_replay_flush_hash.c — P1 guard for the batch replay session.
 *
 * P1 (review of refactor/batch-state-replay-decoupling): the per-batch
 * snapshot apply copied the 10 object hash tables from the saved live state
 * over the workspace tables.  Before T11-1 the two were distinct objects, so
 * the copy re-based the workspace onto the pre-flush tables.  After T11-1 the
 * workspace is the only copy, so the same copy rolls back any table growth
 * that happened while batches replayed: rehashed storage is freed, the live
 * struct still points at it, and the next apply copies the dangling struct
 * back.  Object names inserted during replay then vanish.
 *
 * The test has two halves:
 *   A. white-box: drive the session the way one flush batch does — begin,
 *      grow the workspace tables through insertHashElement (the trigger
 *      premise), then apply one batch snapshot.  Every name must survive.
 *   B. real flush: build a deferred draw, snapshot the live tables, run
 *      mglFlushPendingDraws (the real mglRendererFlushDrawBufferLocked path),
 *      and require every table to be bit-identical afterwards and every
 *      object still resolvable.  This also proves the trigger premise is not
 *      reachable from the current flush path (counts must not change).
 */

#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>

#include "MGLContext.h"
#include "draw_command.h"
#include "glm_context.h"
#include "hash_table.h"
#include "mgl_platform_shell_result.h"
#include "mgl_batch_public.h"
#include "mgl_renderer_core_state.h"

#include <stdio.h>
#include <string.h>

static int failures;

#define CHECK(condition, message)                                     \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "FAIL: %s (%s:%d)\n", message, __FILE__,  \
                    __LINE__);                                        \
            failures++;                                               \
        }                                                             \
    } while (0)

static void insert_range(GLMState *state, GLuint base, GLuint count,
                         uintptr_t tag)
{
    for (GLuint i = 0; i < count; i++) {
        insertHashElement(&state->vao_table, base + i,
                          (void *)(tag + (uintptr_t)i));
    }
}

static int missing_names(GLMState *state, GLuint base, GLuint count)
{
    int missing = 0;
    for (GLuint i = 0; i < count; i++) {
        if (!searchHashTable(&state->vao_table, base + i)) {
            missing++;
        }
    }
    return missing;
}

/* ---- A: white-box trigger premise ------------------------------------- */

static void test_apply_preserves_replay_growth(void)
{
    CHECK(sizeof(MGLBatchFlushPass) < 128u,
          "MGLBatchFlushPass does not embed a 92KB GLMState workspace");

    GLMContextRec ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.active_state = &ctx.state;
    initHashTable(&ctx.state.vao_table, 4);
    insert_range(&ctx.state, 1u, 6u, 0x1000u);

    GLMState tmp;
    memcpy(&tmp, &ctx.state, sizeof(tmp));
    mglCoreActivateReplayState(NULL, &ctx, &tmp);
    CHECK(ctx.active_state == &tmp,
          "per-batch host scratch activates");

    /* Trigger premise: the temporary host table grows (rehashing and freeing
     * pre-flush storage), then a batch hot-field snapshot is overlaid.
     * Hot-copy must skip the 11 embedded HashTables, and sync must publish
     * the grown table back onto live &ctx.state. */
    insert_range(&tmp, 7u, 200u, 0x2000u);
    CHECK(tmp.vao_table.count == 206u,
          "temp host table records inserts");

    GLMState snapshot;
    memset(&snapshot, 0, sizeof(snapshot));
    snapshot.viewport[0] = 17;
    mglCopyHotStateFields(&tmp, &snapshot);

    CHECK(tmp.vao_table.count == 206u,
          "hot-field copy preserves grown table count");
    CHECK(missing_names(&tmp, 1u, 6u) == 0,
          "hot-field copy keeps pre-flush object names");
    CHECK(missing_names(&tmp, 7u, 200u) == 0,
          "hot-field copy keeps names inserted while temp is active");
    CHECK(tmp.viewport[0] == 17,
          "hot-field copy still lands hot state fields");

    mglCoreSyncTempTablesAndRestoreLive(&ctx, &tmp);
    CHECK(ctx.active_state == &ctx.state,
          "sync restores live active_state");
    CHECK(ctx.state.vao_table.count == 206u &&
          missing_names(&ctx.state, 1u, 206u) == 0,
          "sync publishes grown table back onto live state");
}

/* ---- B: real deferred flush ------------------------------------------ */

typedef struct {
    size_t size;
    size_t count;
    GLuint current_name;
    const void *keys;
    const void *states;
} TableSnapshot;

#define TABLE_COUNT 10

static TableSnapshot snap_one(const HashTable *table)
{
    TableSnapshot snap;
    snap.size = table->size;
    snap.count = table->count;
    snap.current_name = table->current_name;
    snap.keys = (const void *)table->keys;
    snap.states = (const void *)table->states;
    return snap;
}

static void snap_all(GLMContext ctx, TableSnapshot out[TABLE_COUNT])
{
    const GLMState *st = &ctx->state;
    out[0] = snap_one(&st->vao_table);
    out[1] = snap_one(&st->buffer_table);
    out[2] = snap_one(&st->texture_table);
    out[3] = snap_one(&st->shader_table);
    out[4] = snap_one(&st->program_table);
    out[5] = snap_one(&st->program_pipeline_table);
    out[6] = snap_one(&st->transform_feedback_table);
    out[7] = snap_one(&st->renderbuffer_table);
    out[8] = snap_one(&st->framebuffer_table);
    out[9] = snap_one(&st->sampler_table);
}

static const char *const k_table_names[TABLE_COUNT] = {
    "vao", "buffer", "texture", "shader", "program",
    "program_pipeline", "transform_feedback", "renderbuffer",
    "framebuffer", "sampler",
};

static GLuint compile_shader(GLenum type, const char *src)
{
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(shader, (GLsizei)sizeof(log), NULL, log);
        fprintf(stderr, "shader compile failed: %s\n", log);
        return 0;
    }
    return shader;
}

static GLuint link_program(const char *vs_src, const char *fs_src)
{
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        return 0;
    }
    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(program, (GLsizei)sizeof(log), NULL, log);
        fprintf(stderr, "program link failed: %s\n", log);
        return 0;
    }
    return program;
}

static GLuint make_fbo(int w, int h)
{
    GLuint fbo = 0;
    GLuint tex = 0;
    GLuint rbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, tex, 0);
    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                              GL_RENDERBUFFER, rbo);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "FBO incomplete\n");
        return 0;
    }
    return fbo;
}

static void test_real_flush_keeps_tables(void)
{
    static const char *k_vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 aPos;\n"
        "void main() { gl_Position = vec4(aPos, 0.0, 1.0); }\n";
    static const char *k_fs =
        "#version 460 core\n"
        "layout(location = 0) out vec4 oColor;\n"
        "void main() { oColor = vec4(1.0, 0.5, 0.25, 1.0); }\n";
    static const float k_vertices[6] = {
        -1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f,
    };

    GLMContext ctx = createGLMContext(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV,
                                      GL_DEPTH_COMPONENT, GL_FLOAT, 0, 0);
    CHECK(ctx != NULL, "createGLMContext succeeds");
    if (!ctx) {
        return;
    }
    void *renderer = CppCreateMGLRendererHeadless(ctx);
    CHECK(renderer != NULL, "headless renderer is created");
    if (!renderer) {
        return;
    }
    (void)renderer;
    MGLsetCurrentContext(ctx);

    GLuint fbo = make_fbo(128, 128);
    CHECK(fbo != 0, "framebuffer is complete");
    GLuint program = link_program(k_vs, k_fs);
    CHECK(program != 0, "test program links");
    if (!fbo || !program) {
        return;
    }

    GLuint vao = 0;
    GLuint vbo = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)sizeof(k_vertices),
                 k_vertices, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float),
                          (const void *)0);

    glViewport(0, 0, 128, 128);
    glUseProgram(program);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 64, 64);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glScissor(0, 0, 96, 96);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    CHECK(ctx->draw_command_buffer.batch_count >= 1,
          "draws are deferred into batches before the flush");

    while (glGetError() != GL_NO_ERROR) { /* drain setup errors */ }

    TableSnapshot before[TABLE_COUNT];
    snap_all(ctx, before);
    CHECK(before[0].count > 0, "live vao table is populated before flush");
    CHECK(before[4].count > 0, "live program table is populated before flush");

    mglFlushPendingDraws(ctx);

    CHECK(ctx->draw_command_buffer.batch_count == 0,
          "real flush drains the batch buffer");
    CHECK(ctx->active_state == &ctx->state,
          "real flush restores the live active state");

    TableSnapshot after[TABLE_COUNT];
    snap_all(ctx, after);
    for (int i = 0; i < TABLE_COUNT; i++) {
        char message[160];
        snprintf(message, sizeof(message),
                 "real flush leaves the %s table struct untouched", 
                 k_table_names[i]);
        CHECK(before[i].size == after[i].size &&
              before[i].count == after[i].count &&
              before[i].current_name == after[i].current_name &&
              before[i].keys == after[i].keys &&
              before[i].states == after[i].states,
              message);
    }

    CHECK(searchHashTable(&ctx->state.vao_table, vao) != NULL,
          "vao still resolves after the real flush");
    CHECK(searchHashTable(&ctx->state.program_table, program) != NULL,
          "program still resolves after the real flush");
    CHECK(searchHashTable(&ctx->state.framebuffer_table, fbo) != NULL,
          "framebuffer still resolves after the real flush");
    CHECK(glGetError() == GL_NO_ERROR, "real flush leaves no GL error");
}

int main(void)
{
    test_apply_preserves_replay_growth();
    test_real_flush_keeps_tables();

    if (failures) {
        fprintf(stderr, "test_replay_flush_hash: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_replay_flush_hash: ok\n");
    return 0;
}
