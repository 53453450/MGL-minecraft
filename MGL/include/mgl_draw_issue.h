/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

#ifndef MGL_DRAW_ISSUE_H
#define MGL_DRAW_ISSUE_H

#include "glcorearb.h"
#include "glm_context.h"
#include "mgl_draw_validate.h"

#include <stdbool.h>
#include <stdint.h>
#include "mgl_types_buffer.h"
#include "mgl_encode_context.h"
#include "mgl_render_api_lifecycle.h"


#ifdef __cplusplus
extern "C" {
#endif

/* C++ owns tess/GS/XFB → state → encode sequencing. renderer is MGLRenderer*. */

void mglIssueDrawArrays(GLMContext ctx, void *renderer, GLenum mode,
                        GLint first, GLsizei count, GLsizei instanceCount,
                        GLuint baseInstance, const char *label);

void mglIssueDrawElements(GLMContext ctx, void *renderer, GLenum mode,
                          GLsizei count, GLenum type, const void *indices,
                          GLsizei instanceCount, GLint baseVertex,
                          GLuint baseInstance, const char *label);

void mglIssueMultiDrawArrays(GLMContext ctx, void *renderer, GLenum mode,
                             const GLint *first, const GLsizei *count,
                             GLsizei drawcount, const char *label);

void mglIssueMultiDrawElements(GLMContext ctx, void *renderer, GLenum mode,
                               const GLsizei *count, GLenum type,
                               const void *const *indices, GLsizei drawcount,
                               const GLint *basevertex, const char *label);

void mglIssueDrawArraysIndirect(GLMContext ctx, void *renderer, GLenum mode,
                                const void *indirect, const char *label);

void mglIssueDrawElementsIndirect(GLMContext ctx, void *renderer, GLenum mode,
                                  GLenum type, const void *indirect,
                                  const char *label);

/* Emits the reserved {gl_DrawID, gl_BaseVertex} vertex-bytes block when
 * the current VS uses shader draw params.  Self-gates on the program
 * flag; callers stamp ctx->shader_draw_id / ctx->shader_base_vertex
 * first.  Used per draw by the immediate issue path and by the legacy
 * batch issue paths that bypass mglIssueDraw*. */
void mglIssueStampShaderDrawParams(GLMContext ctx, void *renderer);

void mglIssueMultiDrawArraysIndirect(GLMContext ctx, void *renderer,
                                     GLenum mode, const void *indirect,
                                     GLsizei drawcount, GLsizei stride,
                                     const char *label);

void mglIssueMultiDrawElementsIndirect(GLMContext ctx, void *renderer,
                                       GLenum mode, GLenum type,
                                       const void *indirect, GLsizei drawcount,
                                       GLsizei stride, const char *label);

bool mglDrawHostBindContext(void *renderer, GLMContext ctx);
void mglDrawHostSetLastPrimitiveMode(void *renderer, GLenum mode);
bool mglDrawHostHandleTessellation(void *renderer, GLMContext ctx,
                                   GLenum *mode, GLint first, GLsizei count,
                                   GLenum indexType, const void *indices,
                                   GLint baseVertex, GLsizei instanceCount,
                                   GLuint baseInstance, const char *label);
bool mglDrawHostHandleGeometry(void *renderer, GLMContext ctx, GLenum mode,
                               GLint first, GLsizei count, GLenum indexType,
                               const void *indices, GLint baseVertex,
                               GLsizei instanceCount, GLuint baseInstance,
                               const char *label);
bool mglDrawHostHandleXFB(void *renderer, GLMContext ctx, GLenum mode,
                          GLint first, GLsizei count, GLsizei instanceCount,
                          GLuint baseInstance);
bool mglDrawHostHandleXFBElements(void *renderer, GLMContext ctx, GLenum mode,
                                  GLsizei count, GLenum indexType,
                                  const void *indices, GLint baseVertex,
                                  GLsizei instanceCount, GLuint baseInstance);
bool mglDrawHostCaptureCullDistanceArray(void *renderer, GLMContext ctx,
                                         GLint first, GLsizei count,
                                         GLsizei instanceCount,
                                         GLuint baseInstance);
/* Capture buffer plus the instance base/stride stored with it.
 * The buffer stays owned by the renderer. */
bool mglDrawHostCopyCullCapture(void *renderer, void **buffer,
                                uint32_t *first_instance,
                                uint32_t *instance_stride);
/* Capture the bound element buffer and build the per-primitive index plan.
 * On success *plan_out owns *index_buf_out; destroy with
 * mglRenderDestroyCullDistanceIndexPlan. */
bool mglDrawHostPrepareCullDistanceElement(void *renderer, GLMContext ctx,
                                           GLenum mode, GLenum indexType,
                                           GLsizei count, GLint baseVertex,
                                           GLsizei instanceCount,
                                           GLuint baseInstance,
                                           uint32_t indexOffset,
                                           void **plan_out,
                                           void **index_buf_out);
bool mglDrawHostCaptureCullDistanceElement(void *renderer, GLMContext ctx,
                                           const uint8_t *indexBytes,
                                           GLenum indexType, GLsizei count,
                                           GLint baseVertex,
                                           GLsizei instanceCount,
                                           GLuint baseInstance);
bool mglDrawHostProcessGLStateLocked(void *renderer, bool draw_command);
bool mglDrawHostRasterizationIsEmpty(void *renderer);
bool mglDrawHostModeFullyCulled(void *renderer, GLenum mode);
void mglDrawHostApplyPolygonOffset(void *renderer, GLenum mode);
bool mglDrawHostEnsureRasterEncoder(void *renderer);
bool mglDrawHostValidateArrayVertexInputs(void *renderer, GLMContext ctx,
                                          GLenum mode, GLint first,
                                          GLsizei count);
bool mglDrawHostEncodeCullDistanceArray(void *renderer, GLenum mode,
                                        GLint first, GLsizei count,
                                        GLsizei instanceCount,
                                        GLuint baseInstance);
void *mglDrawHostEncoderOwner(void *renderer);
void *mglDrawHostDevice(void *renderer);
void mglDrawHostRecordArraySubmitted(void *renderer, GLenum mode,
                                     uint64_t vertexCount);
void mglDrawHostWatchdogArrays(void *renderer, GLMContext ctx);

bool mglDrawHostEncodeCullDistanceElements(void *renderer, GLenum mode,
                                           GLenum type, const void *indices,
                                           GLsizei count, GLint baseVertex,
                                           GLsizei instanceCount,
                                           GLuint baseInstance);
/* The MGLCullDistanceBindFn the cull-distance split encoder calls back into;
 * defined next to the other draw host ports (mgl_draw_metal_port.m). */
/* single source: mglRendererBindCullDistanceEmu (C TUs and the ObjC private headers both
 * resolve it from here; the private copies were duplicates) */
void mglRendererBindCullDistanceEmu(void *renderer, const void *encode_context,
                                    GLenum mode, GLuint first_vertex,
                                    const uint32_t *explicit_vertices,
                                    uint32_t explicit_vertex_count);
bool mglDrawHostResolveElementBuffer(void *renderer, GLMContext ctx,
                                     const char *label, Buffer **glBufferOut,
                                     void **metalBufferOut);
void mglDrawHostRecordElementSubmitted(void *renderer, GLenum mode,
                                       uint64_t indexCount);
void mglDrawHostWatchdogElements(void *renderer, GLMContext ctx);

bool mglDrawHostResolveIndirectBufferSpan(void *renderer, GLMContext ctx,
                                          const char *label, uint64_t offset,
                                          uint64_t need_bytes,
                                          Buffer **glBufferOut,
                                          void **metalBufferOut);
bool mglDrawHostPrepareIndirectCPURead(void *renderer, GLMContext ctx,
                                       const char *label);
bool mglDrawHostHasGeometry(GLMContext ctx);
bool mglDrawHostUsesCullDistance(GLMContext ctx);
void *mglDrawHostRunVertexCaptureArray(void *renderer, GLMContext ctx,
                                      GLint first, GLsizei count,
                                      GLsizei instanceCount,
                                      GLuint baseInstance,
                                      uint64_t *out_offset);
void *mglDrawHostRunVertexCaptureIndexed(
    void *renderer, GLMContext ctx, void *index_mtl, uint64_t index_type,
    uint64_t index_offset, GLsizei count, GLint baseVertex,
    GLsizei instanceCount, GLuint baseInstance, uint32_t maxIndex,
    uint64_t *out_offset);

/* O1.4 residual: drawArrays VBO-range validation HostOps runner. */
typedef struct MGLValidateArraysAttribInfo {
    uint32_t attrib_index;
    uint32_t buffer_name;
    int64_t binding_offset;
    int64_t relativeoffset;
    uint32_t stride;
    uint32_t divisor;
    uint32_t attrib_type;
    uint32_t attrib_size;
    int64_t vbo_size;
    int has_drawable;
    int64_t written_min;
    int64_t written_max;
    uint32_t last_init_source;
    uint32_t mapped;
    uint32_t access;
    uint32_t access_flags;
    uint32_t has_initialized_data;
    int64_t last_write_offset;
    int64_t last_write_size;
    const void *last_write_src_ptr;
    uint64_t last_write_src_hash;
    void *buffer_obj; /* Buffer* borrowed */
    void *mtl_data; /* borrowed */
} MGLValidateArraysAttribInfo;

typedef struct MGLValidateArraysHostOps {
    void *renderer;
    void *(*get_validated_vao)(GLMContext ctx, const char *where);
    int (*attrib_enabled)(void *vao, uint32_t attrib);
    int (*resolve_attrib)(GLMContext ctx, void *vao, uint32_t attrib,
                          const char *where, MGLValidateArraysAttribInfo *out);
    int (*ensure_mtl_buffer)(void *renderer, MGLValidateArraysAttribInfo *info);
    uint64_t (*mtl_buffer_length)(void *mtl_data);
    uint32_t (*max_attribs)(void);
    uint32_t (*current_program_key)(GLMContext ctx);
    int (*should_inspect)(uint64_t draw_call, uint32_t program_key);
    void (*log_line)(const char *msg);
} MGLValidateArraysHostOps;

/* 1 = inputs OK (or validation disabled), 0 = block draw. */
int mglDrawValidateArraysVertexInputs(GLMContext ctx, GLenum mode, GLint first,
                                      GLsizei count, uint64_t draw_call,
                                      int validation_enabled,
                                      const MGLValidateArraysHostOps *ops);

/* O1.5: ObjC mtlDrawArrays/Elements one-liners → lock/MS host then mglIssue*. */
void mglDrawHostGuardIssueArrays(void *renderer, GLMContext ctx, GLenum mode,
                                 GLint first, GLsizei count,
                                 GLsizei instanceCount, GLuint baseInstance,
                                 const char *label, int with_ms);
void mglDrawHostGuardIssueElements(void *renderer, GLMContext ctx, GLenum mode,
                                   GLsizei count, GLenum type,
                                   const void *indices, GLsizei instanceCount,
                                   GLint baseVertex, GLuint baseInstance,
                                   const char *label, int with_ms);

typedef void (*MGLDrawErrorDispatcher)(GLMContext ctx, const char *where, GLenum err);
void mglDrawHostSetErrorDispatcher(MGLDrawErrorDispatcher fn);
void mglDrawHostReportError(GLMContext ctx, const char *where, GLenum err);



/* --- Merged from mgl_draw_support.h --- */
/* Indirect (draw-indirect) buffer for the draw about to be encoded: fills the
 * GL buffer and, when it has one, the Metal buffer.  0 when there is none. */

/* Same as Resolve, plus an optional Metal span check (AUDIT-032). Pass
 * need_bytes == 0 to skip the span check. */
int mglDrawResolveIndirectBufferSpan(void *renderer, const char *label,
                                     GLMContext ctx, uint64_t offset,
                                     uint64_t need_bytes, Buffer **gl_out,
                                     void **mtl_out);

/* True when the current viewport/scissor and render-pass attachments leave no
 * rasterizable pixels. */
int mglDrawRasterizationIsEmpty(void *renderer);

/* Apply the polygon-offset decision for `mode` (PolygonMode repair, triangle
 * fill mode, depth bias) to the live binding state. */
void mglDrawApplyPolygonOffset(void *renderer, uint32_t mode);

/* True when `mode`'s primitives are all culled by the current cull state. */
int mglDrawModeIsFullyCulled(void *renderer, uint32_t mode);

/* KHR_blend_equation_advanced equation index the current draw applies to
 * color output 0 (mglAdvancedBlendEquationIndex), or -1 when draw buffer 0
 * blends with a fixed-function equation or not at all. */
int mglDrawAdvancedBlendEquation(GLMContext ctx);

/* True when the current fragment program needs per-sample MS values. */
int mglDrawFragmentNeedsPerSampleMSValues(GLMContext ctx);

/* Shift the viewport by the current sample position so coverage, depth and
 * varyings evaluate at that location: SAMPLE_SHADING with min>0 when the FS
 * has no SampleID, and every post_depth_coverage draw. */
int mglDrawShouldOffsetViewportForSampleShading(GLMContext ctx);

/* The color attachment 0 of the bound FBO when it is an emulated-MS texture
 * (used by the per-sample draw loop), else NULL. */
Texture *mglDrawEmulatedMSColor0Texture(GLMContext ctx);

/* `att`'s texture when it is an emulated-MS texture, else NULL. */
Texture *mglDrawEmulatedMSAttachmentTexture(GLMContext ctx, FBOAttachment *att);

/* True when SAMPLE_MASK is enabled and clears any of the first `samples`
 * bits. */
int mglDrawSampleMaskExcludesSamples(GLMContext ctx, GLint samples);

/* Binds the cull-distance emulation buffers for a draw mode. */
void mglDrawBindCullDistanceEmulationBuffers(void *renderer, uint32_t mode,
                                             uint32_t firstVertex,
                                             const uint32_t *explicitVertices,
                                             uint32_t explicitVertexCount,
                                             const MGLEncodeContext *encCtx);

/* --- Merged from mgl_draw_buffer.h --- */
#ifdef __OBJC__
#endif



/* The GL-side vocabulary for draw/read buffers, as small inline helpers: the
 * backend asks "which attachment is this?" and "is this the default buffer?"
 * without doing GL enum arithmetic of its own. */
static inline bool mglDrawBufferIsNone(uint32_t e) { return e == GL_NONE; }
static inline bool mglDrawBufferIsFrontAndBack(uint32_t e)
{
    return e == GL_FRONT_AND_BACK;
}
static inline uint32_t mglDrawBufferNoneEnum(void) { return GL_NONE; }
static inline uint32_t mglDrawBufferFrontEnum(void) { return GL_FRONT; }
static inline uint32_t mglDrawBufferColorAttachmentEnum(uint32_t index)
{
    return GL_COLOR_ATTACHMENT0 + index;
}
/* Index of a GL_COLOR_ATTACHMENTi enum; false when `e` is below the base. */
static inline bool mglDrawBufferColorAttachmentIndex(uint32_t e, uint32_t *index)
{
    if (e < GL_COLOR_ATTACHMENT0) {
        return false;
    }
    if (index) {
        *index = e - GL_COLOR_ATTACHMENT0;
    }
    return true;
}
/* Read buffer of the default framebuffer -> canonical slot: FRONT/BACK -> 0,
 * *LEFT -> 2, *RIGHT -> 3.  False for anything else. */
static inline bool mglDrawBufferDefaultSlot(uint32_t e, uint32_t *out)
{
    switch (e) {
        case GL_FRONT:
        case GL_BACK: *out = 0u; return true;
        case GL_FRONT_LEFT:
        case GL_BACK_LEFT:
        case GL_LEFT: *out = 2u; return true;
        case GL_FRONT_RIGHT:
        case GL_BACK_RIGHT:
        case GL_RIGHT: *out = 3u; return true;
        default: *out = 0u; return false;
    }
}
GLuint mglDefaultDrawBufferIndexForGL(GLenum drawBuffer);
GLsizei mglMetalDrawBufferCount(GLMContext drawCtx);
GLenum mglMetalDrawBufferAt(GLMContext drawCtx, GLuint slot);
bool mglMetalResolveFboDrawAttachmentIndex(GLMContext drawCtx,
                                           GLenum drawBuffer,
                                           GLuint *attachmentIndex);
GLuint mglMetalColorSlotForDrawBuffer(GLMContext drawCtx, GLuint drawBufferSlot);

/* --- Merged from mgl_ms_sample_loop.h --- */
/* Runs `draw_once(draw_ctx)` once per emulated sample plane.  Returns 1 when the
 * loop ran (the caller must not issue the plain draw), 0 when it did not apply. */
int mglRendererRunEmulatedMSSampleDrawLoopIfNeeded(
    void *renderer, GLMContext ctx, void (*draw_once)(void *), void *draw_ctx);

/* Binds the depth/stencil sample-plane copies and test state a
 * post_depth_coverage fragment program reads (1 also when the program needs
 * none); 0 when the active render encoder could not take them. */
int mglRendererBindPostDepthCoverageInputsValues(
    void *renderer, Program *fragment_program,
    const MGLRenderDepthStencilValues *ds, int target_gl_order);
int mglRendererBindPostDepthCoverageInputs(void *renderer, GLMContext ctx,
                                           Program *fragment_program);

/* Copies plane 0 to every other plane when per-sample draws did not fill them. */
void mglRendererBroadcastEmulatedMSSamplePlanesAfterDrawIfNeeded(void *renderer,
                                                                 GLMContext ctx);

#ifdef __cplusplus
}
#endif

#endif /* MGL_DRAW_ISSUE_H */
