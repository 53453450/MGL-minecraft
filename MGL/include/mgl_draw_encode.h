/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

/*
 * mgl_draw_encode.h
 * MGL
 *
 * Draw Encode Subsystem.
 *
 * GL primitive-mode emulation encoders that translate non-Metal primitive
 * types (GL_TRIANGLE_FAN, GL_LINE_LOOP, GL_QUADS) and primitive-restart
 * draws into indexed Metal draws (triangle lists / line lists / point lists).
 *
 * All functions take encoder/device/ctx as parameters (no self/ivar access).
 * They depend on mgl_index_buffer.h (index buffer builders) and
 * mgl_draw_mode.h (polygon-mode classification).
 *
 * Dependencies: opaque Metal handles and numeric Metal enum values + glm_context.h
 * (GLMContext, mglDispatchError) + mgl_index_buffer.h + mgl_draw_mode.h.
 */

#ifndef MGL_DRAW_ENCODE_H
#define MGL_DRAW_ENCODE_H

#include "glcorearb.h"

#include <stdbool.h>
#include <string.h>

#include "glm_context.h"
#include "mgl_index_buffer.h"
#include "mgl_draw_mode.h"
#include "mgl_types_program.h"
#include <stdint.h>


#ifdef __cplusplus
extern "C" {
#endif

#ifdef __OBJC__
typedef id MGLDrawMetalHandle;
#else
typedef void *MGLDrawMetalHandle;
#endif

enum {
    MGL_DRAW_PRIMITIVE_POINT = 0,
    MGL_DRAW_PRIMITIVE_LINE = 1,
    MGL_DRAW_PRIMITIVE_LINE_STRIP = 2,
    MGL_DRAW_PRIMITIVE_TRIANGLE = 3,
    MGL_DRAW_PRIMITIVE_TRIANGLE_STRIP = 4,
};

enum {
    MGL_DRAW_INDEX_UINT16 = 0,
    MGL_DRAW_INDEX_UINT32 = 1,
};

/* Metal indirect-draw buffer layout expressed as pure C value-state. */
typedef struct MGLDrawPrimitivesIndirectArguments_t {
    uint32_t vertexCount;
    uint32_t instanceCount;
    uint32_t vertexStart;
    uint32_t baseInstance;
} MGLDrawPrimitivesIndirectArguments;

typedef struct MGLDrawIndexedPrimitivesIndirectArguments_t {
    uint32_t indexCount;
    uint32_t instanceCount;
    uint32_t indexStart;
    int32_t baseVertex;
    uint32_t baseInstance;
} MGLDrawIndexedPrimitivesIndirectArguments;

/* Result of primitive-restart encoding. */
typedef enum MGLPrimitiveRestartEncodeResult {
    MGLPrimitiveRestartEncodeNotNeeded = 0,
    MGLPrimitiveRestartEncodeHandled = 1,
    MGLPrimitiveRestartEncodeFailed = 2,
} MGLPrimitiveRestartEncodeResult;

/* The complete set of MGLGlMachineState fields the draw-encode expansion tree reads:
 * polygon_mode (point/line emulation) and the primitive-restart triple.
 * Op-stream replay supplies these from recorded batch inputs instead of a
 * replay workspace; mglDrawEncodeStateFromCtx extracts them for the legacy
 * ctx-driven entry points. */
typedef struct MGLDrawEncodeState {
    GLenum polygon_mode;
    int primitive_restart;
    int primitive_restart_fixed;
    uint32_t primitive_restart_index;
} MGLDrawEncodeState;

static inline MGLDrawEncodeState mglDrawEncodeStateFromCtx(GLMContext ctx)
{
    MGLDrawEncodeState st;
    memset(&st, 0, sizeof(st));
    if (ctx) {
        st.polygon_mode = ctx->state.var.polygon_mode;
        st.primitive_restart = ctx->caps.primitive_restart ? 1 : 0;
        st.primitive_restart_fixed =
            ctx->caps.primitive_restart_fixed_index ? 1 : 0;
        st.primitive_restart_index = ctx->state.var.primitive_restart_index;
    }
    return st;
}

/* Owner-aware primitive emulation. C++ resolves the active encoder from
 * renderEncoderOwner; no borrowed render encoder crosses this API. */
bool mglEncodeArrayLineLoopForRenderEncoderOwner(
    void *renderEncoderOwner,
    GLMContext drawCtx, MGLDrawMetalHandle device, GLsizei count,
    GLint firstVertex, size_t instanceCount, size_t baseInstance,
    const char *label);
bool mglEncodeArrayTriangleFanForRenderEncoderOwner(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, GLsizei count, GLint baseVertex,
    size_t instanceCount, size_t baseInstance, const char *label);
bool mglEncodeArrayQuadsForRenderEncoderOwner(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, GLsizei count, GLint baseVertex,
    size_t instanceCount, size_t baseInstance, bool lineMode,
    const char *label);
bool mglEncodeArrayPolygonPointForRenderEncoderOwner(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, GLenum mode, GLint first, GLsizei count,
    size_t instanceCount, size_t baseInstance, const char *label);
bool mglEncodeElementLineLoopForRenderEncoderOwner(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer, GLenum glIndexType,
    size_t indexOffset, GLsizei count, size_t instanceCount,
    int64_t baseVertex, size_t baseInstance, const char *label);
bool mglEncodeElementTriangleFanForRenderEncoderOwner(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer, GLenum glIndexType,
    size_t indexOffset, GLsizei count, size_t instanceCount,
    int64_t baseVertex, size_t baseInstance, const char *label);
bool mglEncodeElementQuadsForRenderEncoderOwner(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer, GLenum glIndexType,
    size_t indexOffset, GLsizei count, size_t instanceCount,
    int64_t baseVertex, size_t baseInstance, bool lineMode,
    const char *label);
bool mglEncodeElementPolygonPointForRenderEncoderOwner(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer, GLenum mode, GLenum glIndexType,
    uint32_t metalIndexType, size_t indexOffset, GLsizei count,
    size_t instanceCount, int64_t baseVertex,
    size_t baseInstance, const char *label);

/* State-value variants: identical behaviour driven by an explicit
 * MGLDrawEncodeState instead of a live GLMContext. The ctx-based entries
 * above forward through mglDrawEncodeStateFromCtx. */
MGLPrimitiveRestartEncodeResult
mglEncodePrimitiveRestartedElementDrawForRenderEncoderOwnerWithState(
    void *renderEncoderOwner,
    MGLDrawMetalHandle device, const MGLDrawEncodeState *st,
    Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer, GLenum mode,
    uint32_t primitiveType, GLenum glIndexType,
    uint32_t metalIndexType, size_t indexOffset, GLsizei count,
    size_t instanceCount, int64_t baseVertex,
    size_t baseInstance, const char *label);

/* Prepared array/element draw: polygon-mode / fan / loop / quads / restart /
 * Metal primitives. Cull-distance expansion stays in the ObjC caller. */
bool mglEncodeDrawArraysForRenderEncoderOwner(
    void *renderEncoderOwner,
    GLMContext ctx,
    MGLDrawMetalHandle device,
    GLenum mode,
    GLint first,
    GLsizei count,
    size_t instanceCount,
    size_t baseInstance,
    const char *label);

bool mglEncodeDrawElementsForRenderEncoderOwner(
    void *renderEncoderOwner,
    GLMContext ctx,
    MGLDrawMetalHandle device,
    Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer,
    GLenum mode,
    GLenum glIndexType,
    size_t indexOffset,
    GLsizei count,
    size_t instanceCount,
    int64_t baseVertex,
    size_t baseInstance,
    const char *label);

bool mglEncodeDrawArraysForRenderEncoderOwnerWithState(
    void *renderEncoderOwner,
    const MGLDrawEncodeState *st,
    MGLDrawMetalHandle device,
    GLenum mode,
    GLint first,
    GLsizei count,
    size_t instanceCount,
    size_t baseInstance,
    const char *label);

bool mglEncodeDrawElementsForRenderEncoderOwnerWithState(
    void *renderEncoderOwner,
    const MGLDrawEncodeState *st,
    MGLDrawMetalHandle device,
    Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer,
    GLenum mode,
    GLenum glIndexType,
    size_t indexOffset,
    GLsizei count,
    size_t instanceCount,
    int64_t baseVertex,
    size_t baseInstance,
    const char *label);

bool mglEncodeDrawArraysIndirectForRenderEncoderOwner(
    void *renderEncoderOwner,
    GLMContext ctx,
    GLenum mode,
    MGLDrawMetalHandle indirectBuffer,
    size_t indirectOffset,
    const char *label);

bool mglEncodeDrawArraysIndirectForRenderEncoderOwnerWithState(
    void *renderEncoderOwner,
    const MGLDrawEncodeState *st,
    GLenum mode,
    MGLDrawMetalHandle indirectBuffer,
    size_t indirectOffset,
    const char *label);

bool mglEncodeDrawElementsIndirectForRenderEncoderOwnerWithState(
    void *renderEncoderOwner,
    const MGLDrawEncodeState *st,
    MGLDrawMetalHandle device,
    Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer,
    GLenum mode,
    GLenum glIndexType,
    MGLDrawMetalHandle indirectBuffer,
    size_t indirectOffset,
    const char *label);

bool mglEncodeDrawElementsIndirectForRenderEncoderOwner(
    void *renderEncoderOwner,
    GLMContext ctx,
    MGLDrawMetalHandle device,
    Buffer *glElementBuffer,
    MGLDrawMetalHandle metalElementBuffer,
    GLenum mode,
    GLenum glIndexType,
    MGLDrawMetalHandle indirectBuffer,
    size_t indirectOffset,
    const char *label);

/* === Indirect-draw skip checks === */

bool mglSkipIndirectElementDrawWhenPrimitiveRestartEnabled(GLMContext ctx,
                                                            GLenum glIndexType,
                                                            const char *label);

bool mglSkipIndirectDrawWhenPolygonPointEmulationNeeded(GLMContext ctx,
                                                         GLenum mode,
                                                         const char *label);

typedef void (*MGLCullDistanceBindFn)(
    void *renderer, const void *encode_context, GLenum mode,
    GLuint first_vertex, const uint32_t *explicit_vertices,
    uint32_t explicit_vertex_count);

/* true = split issued or empty-handled. false = not a split mode. */
bool mglEncodeCullDistanceArraySplitForRenderEncoderOwner(
    void *renderEncoderOwner, MGLDrawMetalHandle device, GLenum mode,
    GLint first, GLsizei count, size_t instanceCount, size_t baseInstance,
    void *bind_renderer, const void *bind_encode_context,
    MGLCullDistanceBindFn bind);


/* --- Merged from mgl_draw_cull.h --- */
/* O1.4 residual: cull-distance capture / encode orchestration in C++;
 * ObjC supplies thin MTL HostOps (buffer create / processGL / bind emu).
 * enc_ctx is the host MGLEncodeContext* (opaque here). */

typedef struct MGLCullDistanceHostOps {
    void *renderer;
    int (*bind_mtl_program)(void *renderer, Program *program);
    void *(*create_buffer)(void *renderer, uint64_t length);
    void (*set_ctx)(void *renderer, GLMContext ctx);
    void (*clear_cull_capture)(void *renderer);
    void (*set_cull_capture_active)(void *renderer, int active);
    void (*store_cull_capture)(void *renderer, void *buf, uint32_t first_instance,
                               uint32_t instance_stride);
    void *(*load_cull_capture)(void *renderer);
    void (*mark_dirty_all)(void *ctx);
    int (*process_gl_state)(void *renderer);
    int (*encoder_has_current)(void *renderer);
    void *(*encoder_owner)(void *renderer);
    void *(*device)(void *renderer);
    void (*mark_cb_has_work)(void *renderer);
    void (*end_render_encoding)(void *renderer);
    void (*bind_cull_emu)(void *renderer, GLenum mode, GLuint first_vertex,
                          const uint32_t *explicit_vertices,
                          uint32_t explicit_vertex_count, const void *enc_ctx);
    int (*try_array_split_encode)(void *renderer, void *device, void *encoder_owner,
                                  GLenum mode, GLint first, GLsizei count,
                                  uint64_t instance_count, uint64_t base_instance,
                                  const void *enc_ctx);
    void (*draw_indexed_primitives)(void *encoder_owner, uint32_t primitive_type,
                                    uint64_t index_count, uint32_t index_type,
                                    void *index_buffer, uint64_t index_offset,
                                    uint64_t instance_count, int32_t base_vertex,
                                    uint64_t base_instance);
    int (*encode_context_active)(const void *enc_ctx);
    int (*primitive_restart)(GLMContext ctx, GLenum index_type,
                             uint32_t *out_restart_index);
} MGLCullDistanceHostOps;

/* 1 = captured, 0 = failed / not applicable. */
int mglDrawRunCullDistanceArrayCapture(GLMContext ctx, GLint first, GLsizei count,
                                       GLsizei instanceCount, GLuint baseInstance,
                                       const MGLCullDistanceHostOps *ops);

int mglDrawRunCullDistanceElementCapture(GLMContext ctx, const uint8_t *indexBytes,
                                         GLenum indexType, GLsizei count,
                                         GLint baseVertex, GLsizei instanceCount,
                                         GLuint baseInstance,
                                         const MGLCullDistanceHostOps *ops);

/* 1 = handled (encoded or early-ok), 0 = fall through to normal encode. */
int mglDrawEncodeCullDistanceArray(GLMContext ctx, GLenum mode, GLint first,
                                   GLsizei count, GLsizei instanceCount,
                                   GLuint baseInstance, const void *enc_ctx,
                                   const MGLCullDistanceHostOps *ops);

int mglDrawEncodeCullDistanceElement(GLMContext ctx, GLenum mode,
                                     const uint8_t *indexBytes, GLenum indexType,
                                     GLsizei count, GLint baseVertex,
                                     GLsizei instanceCount, GLuint baseInstance,
                                     int polygon_line_mode, const void *enc_ctx,
                                     const MGLCullDistanceHostOps *ops);

/* 1 = cull path handled draw (caller skips normal encode), 0 = N/A. */
int mglDrawPrepareAndEncodeCullDistanceElement(
    GLMContext ctx, GLenum mode, const uint8_t *indexBytes, GLenum indexType,
    GLsizei count, GLint baseVertex, GLsizei instanceCount, GLuint baseInstance,
    int polygon_line_mode, const MGLCullDistanceHostOps *ops);

#ifdef __cplusplus
}
#endif

#endif /* MGL_DRAW_ENCODE_H */
