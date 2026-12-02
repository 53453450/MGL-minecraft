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

void mglFlushCommandBuffer(GLMContext ctx);
void mglFlushPendingDraws(GLMContext ctx);
void mglFlushCommitEncodedWork(GLMContext ctx);
void mglFlushPendingDrawsForBufferRange(GLMContext ctx, void *buffer,
                                        int64_t offset, int64_t size);
void mglFlushPendingDrawsBeforeTextureWrite(GLMContext ctx, void *texture);
const char *mglDrawCommandTypeName(MGLDrawCommandType type);
bool mglDrawCommandUsesElements(const MGLDrawCommand *cmd);

#ifdef __cplusplus
}
#endif

#endif /* draw_command_h */
