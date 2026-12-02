/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * draw_command.h — MGL draw descriptor and v2 packet flush/drain entry points.
 * Legacy deferred batching, state-key, stream-merge, op-stream, and ICB types
 * have been removed; the v2 packet engine (recorder -> lowering -> executor)
 * is the single draw path.
 */

#ifndef draw_command_h
#define draw_command_h

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#include "glcorearb.h"

#ifdef __cplusplus
extern "C" {
#endif

struct GLMContextRec_t;
typedef struct GLMContextRec_t *GLMContext;

/* Immutable sampler key still used by the backend sampler cache. */
typedef struct MGLSamplerSnapshotKey {
    uint32_t target;
    uint32_t min_filter;
    uint32_t mag_filter;
    uint32_t wrap_s;
    uint32_t wrap_t;
    uint32_t wrap_r;
    uint32_t compare_mode;
    uint32_t compare_func;
    float    max_anisotropy;
    float    min_lod;
    float    max_lod;
    float    border_color[4];
} MGLSamplerSnapshotKey;

static inline uint32_t mglSamplerSnapshotTarget(const MGLSamplerSnapshotKey *key)
{
    return key ? (uint32_t)key->target : 0u;
}

typedef enum {
    MGL_CMD_DRAW_ARRAYS = 0,
    MGL_CMD_DRAW_ELEMENTS,
    MGL_CMD_DRAW_ARRAYS_INSTANCED,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED,
    MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX,
    MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE,
} MGLDrawCommandType;

typedef struct {
    MGLDrawCommandType type;
    GLenum   mode;
    GLint    first;
    GLsizei  count;
    GLsizei  instanceCount;
    GLint    baseVertex;
    GLuint   baseInstance;
    GLint    draw_id;
    GLint    shader_base_vertex;
    GLenum   indexType;
    GLuint   indexBufferOffset;
    GLuint   element_buffer_name;
    GLuint   range_start;
    GLuint   range_end;
    uint8_t  has_index_range;
} MGLDrawCommand;

/* Minimal placeholder kept on GLMContext so legacy call sites inspecting
 * batch_count / total_commands always see zero. */
typedef struct {
    uint32_t batch_count;
    uint32_t total_commands;
    bool     flush_active;
    bool     has_deferred_uniform_range_rebind;
} MGLCommandBuffer;

void mglFlushCommandBuffer(GLMContext ctx);
void mglFlushPendingDraws(GLMContext ctx);
void mglFlushCommitEncodedWork(GLMContext ctx);
void mglFlushPendingDrawsForBuffer(GLMContext ctx, void *buffer);
void mglFlushPendingDrawsForBufferRange(GLMContext ctx, void *buffer,
                                        int64_t offset, int64_t size);
void mglFlushPendingDrawsForTexture(GLMContext ctx, void *texture);
void mglFlushPendingDrawsBeforeTextureWrite(GLMContext ctx, void *texture);
void mglFlushPendingDrawsForVertexArray(GLMContext ctx, void *vao);
bool mglPendingDrawsReadBufferRange(GLMContext ctx, void *buffer,
                                    int64_t offset, int64_t size);
bool mglPendingDrawsWriteTexture(GLMContext ctx, void *texture);
bool mglBindNoFlushEnabled(void);
bool mglSamplerSnapshotCanDeferParameter(GLMContext ctx, GLenum pname);
const char *mglDrawCommandTypeName(MGLDrawCommandType type);
bool mglDrawCommandUsesElements(const MGLDrawCommand *cmd);

#ifdef __cplusplus
}
#endif

#endif /* draw_command_h */
