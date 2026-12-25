/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

#ifndef MGL_DRAW_TESS_H
#define MGL_DRAW_TESS_H

#include "glcorearb.h"
#include "glm_context.h"
#include "glm_limits.h"
#include "mgl_air_tess_abi.h"
#include "mgl_types_program.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

bool mglXfbPrimitiveModeAccepts(GLenum xfb_mode, GLenum draw_mode);
bool mglXfbVsOnlyEligible(const Program *program);

typedef struct MGLXfbVsField {
    uint32_t buffer_index;
    uint32_t source_offset;
    uint32_t component_offset;
    uint32_t component_count;
    uint32_t gl_type;
    uint8_t has_source;
    /* Matrix varyings: the record keeps one 16-byte slot per column, so the
     * capture has to walk columns instead of copying component_count floats
     * contiguously.  Zero means "not a matrix". */
    uint8_t matrix_columns;
    uint8_t matrix_rows;
} MGLXfbVsField;

typedef struct MGLXfbVsPlan {
    uint32_t buffer_count;
    uint32_t field_count;
    uint32_t capture_stride;
    uint32_t buffer_stride[MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS];
    MGLXfbVsField fields[MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS];
} MGLXfbVsPlan;

bool mglXfbPlanVsCapture(const Program *program, MGLXfbVsPlan *out);

typedef struct MGLXfbVsBufferDest {
    uint8_t skip;
    uint32_t written_records;
    uint32_t written_bytes;
    uint32_t destination_offset;
} MGLXfbVsBufferDest;

bool mglXfbPlanVsBufferDest(uint32_t record_count, uint32_t stride,
                            int has_buffer, int64_t slot_offset,
                            uint64_t session_offset, uint64_t visible_bytes,
                            MGLXfbVsBufferDest *out);

uint32_t mglXfbPackVsRecords(const MGLXfbVsPlan *plan, uint32_t buffer,
                             const void *src, uint64_t src_offset,
                             uint32_t src_stride, uint32_t record_count,
                             void *dst, uint32_t dst_stride);

GLenum mglTessRasterGLMode(const Program *tes);

typedef struct MGLTessNativeAttribPlan {
    uint32_t index;
    uint32_t format;
    uint32_t offset;
} MGLTessNativeAttribPlan;

typedef struct MGLTessNativeVertexPlan {
    uint32_t attrib_count;
    uint32_t n_attribs;
    uint32_t stride;
    MGLTessNativeAttribPlan attribs[32];
} MGLTessNativeVertexPlan;

int mglTessPlanNativeVertexDescriptor(const Program *tes,
                                      uint32_t tcs_output_stride,
                                      MGLTessNativeVertexPlan *out);

void mglTessPackXFBFieldFromCarrier(uint32_t gl_type, const void *src,
                                    void *dst, uint32_t field_bytes);
void mglXfbDecodeIntCarriersInBytes(void *bytes, uint64_t nbytes,
                                    uint32_t stride, const Program *program,
                                    uint32_t buffer_index, int stage);
uint64_t mglXfbSessionOffsetOr(uint64_t write_offset, uint64_t fallback);
int mglXfbRecordCountFits(uint64_t records);

void mglTessFillCaptureParams(uint32_t first, uint32_t records_per_instance,
                              uint32_t base_instance, uint32_t out[3]);

typedef struct MGLTessVertexCapturePlan {
    uint32_t records_per_instance;
    uint32_t capture_stride;
    uint64_t capture_size;
    uint64_t capture_offset;
    uint32_t params[3];
} MGLTessVertexCapturePlan;

bool mglTessPlanVertexCapture(Program *vs, uint32_t records_per_instance,
                              uint32_t instance_count, uint32_t first,
                              uint32_t base_instance,
                              MGLTessVertexCapturePlan *out);

/* GL_ISOLINES is the one-parameter tessellation mode. */
static inline int mglTessGenModeIsIsolines(uint32_t tess_gen_mode)
{
    return tess_gen_mode == GL_ISOLINES ? 1 : 0;
}

bool mglGeometryGatherIndices(const uint8_t *indexBytes, GLenum indexType,
                              GLsizei count, int32_t baseVertex,
                              bool restartEnabled, uint32_t restartIndex,
                              uint32_t inputVertices, uint32_t **outGather,
                              uint32_t *outGatherCount,
                              uint32_t *outPrimitiveCount,
                              uint32_t *outMaxIndex);

typedef struct MGLXfbVsDrawHostOps {
    void *renderer;
    void *(*capture_vs_positions)(void *renderer, GLMContext ctx, GLint first,
                                  GLsizei count, GLsizei instanceCount,
                                  GLuint baseInstance, uint64_t *out_offset);
    void *(*capture_vs_indexed)(void *renderer, GLMContext ctx, void *index_mtl,
                                GLenum indexType, uint64_t index_offset,
                                GLsizei count, GLint baseVertex,
                                GLsizei instanceCount, GLuint baseInstance,
                                uint32_t maxIndex, uint64_t *out_offset);
    void *(*capture_vs_filtered_indices)(void *renderer, GLMContext ctx,
                                         const uint32_t *indices,
                                         uint32_t index_count,
                                         GLint baseVertex,
                                         GLsizei instanceCount,
                                         GLuint baseInstance,
                                         uint32_t maxIndex,
                                         uint64_t *out_offset);
    void (*mark_cb_has_work)(void *renderer);
    void (*flush_command_buffer)(void *renderer, int wait);
    void *(*buffer_contents)(void *buffer);
    void (*dispatch_error)(GLMContext ctx, const char *where, GLenum err);
} MGLXfbVsDrawHostOps;

/* Returns 1 if XFB handled the draw (caller must skip raster), 0 if N/A. */
int mglXfbRunVsOnlyDraw(GLMContext ctx, GLenum mode, GLint first, GLsizei count,
                        GLsizei instanceCount, GLuint baseInstance,
                        const MGLXfbVsDrawHostOps *ops);

/* Indexed DrawElements counterpart of mglXfbRunVsOnlyDraw. */
int mglXfbRunVsOnlyDrawElements(GLMContext ctx, GLenum mode, GLsizei count,
                                GLenum indexType, uint64_t index_offset,
                                GLint baseVertex, GLsizei instanceCount,
                                GLuint baseInstance, void *index_mtl,
                                const MGLXfbVsDrawHostOps *ops);

#ifdef __cplusplus
}
#endif

#endif /* MGL_DRAW_TESS_H */
