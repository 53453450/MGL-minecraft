/* SPDX-License-Identifier: LGPL-3.0-only */
#include "fe_validate.h"

enum {
    MGL_GL_INVALID_ENUM = 0x0500u,
    MGL_GL_INVALID_VALUE = 0x0501u,
    MGL_GL_UNSIGNED_BYTE = 0x1401u,
    MGL_GL_UNSIGNED_SHORT = 0x1403u,
    MGL_GL_UNSIGNED_INT = 0x1405u,
};

int mglFeValidateDrawArraysParams(const MGLFrontendState *state,
                                  int32_t first,
                                  int32_t count,
                                  int32_t instance_count,
                                  MGLFeErrorSink sink,
                                  void *user)
{
    MGL_FE_VALIDATE(state, first >= 0 && count >= 0 && instance_count >= 0,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

int mglFeValidateDrawElementsParams(const MGLFrontendState *state,
                                    int32_t count,
                                    int32_t instance_count,
                                    uint32_t index_type,
                                    MGLFeErrorSink sink,
                                    void *user)
{
    MGL_FE_VALIDATE(state, count >= 0 && instance_count >= 0,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    MGL_FE_VALIDATE(state,
                    index_type == MGL_GL_UNSIGNED_BYTE ||
                        index_type == MGL_GL_UNSIGNED_SHORT ||
                        index_type == MGL_GL_UNSIGNED_INT,
                    MGL_GL_INVALID_ENUM, sink, user, 0);
    return 1;
}

int mglFeValidateViewportSize(const MGLFrontendState *state,
                              double width,
                              double height,
                              MGLFeErrorSink sink,
                              void *user)
{
    MGL_FE_VALIDATE(state, width >= 0.0 && height >= 0.0,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

int mglFeValidateScissorSize(const MGLFrontendState *state,
                             int32_t width,
                             int32_t height,
                             MGLFeErrorSink sink,
                             void *user)
{
    MGL_FE_VALIDATE(state, width >= 0 && height >= 0,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

int mglFeValidateDrawMode(const MGLFrontendState *state,
                          uint32_t mode,
                          MGLFeErrorSink sink,
                          void *user)
{
    int ok = (mode == 0x0000u /* GL_POINTS */ ||
              mode == 0x0001u /* GL_LINES */ ||
              mode == 0x0002u /* GL_LINE_LOOP */ ||
              mode == 0x0003u /* GL_LINE_STRIP */ ||
              mode == 0x0004u /* GL_TRIANGLES */ ||
              mode == 0x0005u /* GL_TRIANGLE_STRIP */ ||
              mode == 0x0006u /* GL_TRIANGLE_FAN */ ||
              mode == 0x000Au /* GL_LINES_ADJACENCY */ ||
              mode == 0x000Bu /* GL_LINE_STRIP_ADJACENCY */ ||
              mode == 0x000Cu /* GL_TRIANGLES_ADJACENCY */ ||
              mode == 0x000Du /* GL_TRIANGLE_STRIP_ADJACENCY */ ||
              mode == 0x000Eu /* GL_PATCHES */);
    MGL_FE_VALIDATE(state, ok, MGL_GL_INVALID_ENUM, sink, user, 0);
    return 1;
}

int mglFeValidateClearMask(const MGLFrontendState *state,
                           uint32_t mask,
                           MGLFeErrorSink sink,
                           void *user)
{
    const uint32_t kAllowed = 0x0100u /* DEPTH */ | 0x0400u /* STENCIL */ | 0x4000u /* COLOR */;
    MGL_FE_VALIDATE(state, (mask & ~kAllowed) == 0u,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

int mglFeValidateDispatchSize(const MGLFrontendState *state,
                              uint32_t gx,
                              uint32_t gy,
                              uint32_t gz,
                              uint32_t max_x,
                              uint32_t max_y,
                              uint32_t max_z,
                              MGLFeErrorSink sink,
                              void *user)
{
    MGL_FE_VALIDATE(state, gx <= max_x && gy <= max_y && gz <= max_z,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

int mglFeValidatePositiveFloat(const MGLFrontendState *state,
                               float value,
                               MGLFeErrorSink sink,
                               void *user)
{
    MGL_FE_VALIDATE(state, value > 0.0f, MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

int mglFeValidateBlendIndex(const MGLFrontendState *state,
                            uint32_t index,
                            uint32_t max_attachments,
                            MGLFeErrorSink sink,
                            void *user)
{
    MGL_FE_VALIDATE(state, index < max_attachments,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

enum {
    MGL_GL_INVALID_OPERATION = 0x0502u,
    MGL_GL_POINTS = 0x0000u,
    MGL_GL_LINES = 0x0001u,
    MGL_GL_LINE_LOOP = 0x0002u,
    MGL_GL_LINE_STRIP = 0x0003u,
    MGL_GL_TRIANGLES = 0x0004u,
    MGL_GL_TRIANGLE_STRIP = 0x0005u,
    MGL_GL_TRIANGLE_FAN = 0x0006u,
    MGL_GL_LINES_ADJACENCY = 0x000Au,
    MGL_GL_LINE_STRIP_ADJACENCY = 0x000Bu,
    MGL_GL_TRIANGLES_ADJACENCY = 0x000Cu,
    MGL_GL_TRIANGLE_STRIP_ADJACENCY = 0x000Du,
    MGL_GL_PATCHES = 0x000Eu,
    MGL_GL_NEAREST = 0x2600u,
    MGL_GL_LINEAR = 0x2601u,
};

int mglFeValidateGeometryInputMode(const MGLFrontendState *state,
                                   uint32_t gs_input_mode,
                                   uint32_t draw_mode,
                                   MGLFeErrorSink sink,
                                   void *user)
{
    int ok = 0;
    switch (gs_input_mode) {
    case MGL_GL_POINTS:
        ok = (draw_mode == MGL_GL_POINTS);
        break;
    case MGL_GL_LINES:
        ok = (draw_mode == MGL_GL_LINES ||
              draw_mode == MGL_GL_LINE_STRIP ||
              draw_mode == MGL_GL_LINE_LOOP);
        break;
    case MGL_GL_LINES_ADJACENCY:
        ok = (draw_mode == MGL_GL_LINES_ADJACENCY ||
              draw_mode == MGL_GL_LINE_STRIP_ADJACENCY);
        break;
    case MGL_GL_TRIANGLES:
        ok = (draw_mode == MGL_GL_TRIANGLES ||
              draw_mode == MGL_GL_TRIANGLE_STRIP ||
              draw_mode == MGL_GL_TRIANGLE_FAN);
        break;
    case MGL_GL_TRIANGLES_ADJACENCY:
        ok = (draw_mode == MGL_GL_TRIANGLES_ADJACENCY ||
              draw_mode == MGL_GL_TRIANGLE_STRIP_ADJACENCY);
        break;
    default:
        ok = 0;
        break;
    }
    MGL_FE_VALIDATE(state, ok, MGL_GL_INVALID_OPERATION, sink, user, 0);
    return 1;
}

int mglFeValidateTessDrawMode(const MGLFrontendState *state,
                              int has_tcs,
                              int has_tes,
                              uint32_t draw_mode,
                              MGLFeErrorSink sink,
                              void *user)
{
    /* GL 4.6 §11.2: GL_PATCHES with TCS but no TES is INVALID_OPERATION. */
    MGL_FE_VALIDATE(state, !(draw_mode == MGL_GL_PATCHES && has_tcs && !has_tes),
                    MGL_GL_INVALID_OPERATION, sink, user, 0);
    return 1;
}

int mglFeValidateVertexStagePresent(const MGLFrontendState *state,
                                    int has_program,
                                    int has_vs,
                                    MGLFeErrorSink sink,
                                    void *user)
{
    MGL_FE_VALIDATE(state, !has_program || has_vs,
                    MGL_GL_INVALID_OPERATION, sink, user, 0);
    return 1;
}

int mglFeValidateXfbDrawMode(const MGLFrontendState *state,
                             int xfb_capturing,
                             uint32_t xfb_primitive_mode,
                             int has_gs_or_tess,
                             uint32_t draw_mode,
                             MGLFeErrorSink sink,
                             void *user)
{
    if (!xfb_capturing || has_gs_or_tess) {
        return 1;
    }
    int ok = 0;
    switch (xfb_primitive_mode) {
    case MGL_GL_POINTS:
        ok = (draw_mode == MGL_GL_POINTS);
        break;
    case MGL_GL_LINES:
        ok = (draw_mode == MGL_GL_LINES ||
              draw_mode == MGL_GL_LINE_STRIP ||
              draw_mode == MGL_GL_LINE_LOOP);
        break;
    case MGL_GL_TRIANGLES:
        ok = (draw_mode == MGL_GL_TRIANGLES ||
              draw_mode == MGL_GL_TRIANGLE_STRIP ||
              draw_mode == MGL_GL_TRIANGLE_FAN);
        break;
    default:
        ok = 0;
        break;
    }
    MGL_FE_VALIDATE(state, ok, MGL_GL_INVALID_OPERATION, sink, user, 0);
    return 1;
}

int mglFeValidateIndirectBufferRange(const MGLFrontendState *state,
                                     int has_buffer,
                                     int non_persistent_mapped,
                                     int64_t offset,
                                     int32_t drawcount,
                                     int32_t stride,
                                     int64_t cmd_size,
                                     int64_t buffer_size,
                                     MGLFeErrorSink sink,
                                     void *user)
{
    MGL_FE_VALIDATE(state, has_buffer != 0, MGL_GL_INVALID_OPERATION, sink, user, 0);
    MGL_FE_VALIDATE(state, non_persistent_mapped == 0, MGL_GL_INVALID_OPERATION, sink, user, 0);
    MGL_FE_VALIDATE(state, offset >= 0 && (offset & 3) == 0,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    MGL_FE_VALIDATE(state, drawcount >= 0 && stride >= 0 && (stride & 3) == 0,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    if (drawcount == 0) {
        return 1;
    }
    MGL_FE_VALIDATE(state, cmd_size > 0 && buffer_size >= 0 && offset <= buffer_size,
                    MGL_GL_INVALID_OPERATION, sink, user, 0);
    int64_t eff_stride = stride ? (int64_t)stride : cmd_size;
    if (drawcount > 1 && eff_stride > 0) {
        MGL_FE_VALIDATE(state,
                        (int64_t)(drawcount - 1) <= (INT64_MAX - offset) / eff_stride,
                        MGL_GL_INVALID_OPERATION, sink, user, 0);
    }
    int64_t last_off = offset + (int64_t)(drawcount - 1) * eff_stride;
    MGL_FE_VALIDATE(state, last_off <= buffer_size && cmd_size <= buffer_size - last_off,
                    MGL_GL_INVALID_OPERATION, sink, user, 0);
    return 1;
}

int mglFeValidateMultiDrawCount(const MGLFrontendState *state,
                                int32_t drawcount,
                                int require_positive,
                                int32_t stride,
                                MGLFeErrorSink sink,
                                void *user)
{
    MGL_FE_VALIDATE(state,
                    (require_positive ? (drawcount > 0) : (drawcount >= 0)) &&
                        stride >= 0 && (stride & 3) == 0,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    return 1;
}

int mglFeValidateBlitParams(const MGLFrontendState *state,
                            uint32_t mask,
                            uint32_t filter,
                            uint32_t read_samples,
                            uint32_t draw_samples,
                            int32_t src_w,
                            int32_t src_h,
                            int32_t dst_w,
                            int32_t dst_h,
                            MGLFeErrorSink sink,
                            void *user)
{
    const uint32_t kAllowed = 0x0100u /* DEPTH */ | 0x0400u /* STENCIL */ | 0x4000u /* COLOR */;
    MGL_FE_VALIDATE(state, (mask & ~kAllowed) == 0u,
                    MGL_GL_INVALID_VALUE, sink, user, 0);
    MGL_FE_VALIDATE(state, filter == MGL_GL_NEAREST || filter == MGL_GL_LINEAR,
                    MGL_GL_INVALID_ENUM, sink, user, 0);
    MGL_FE_VALIDATE(state,
                    ((mask & (0x0100u | 0x0400u)) == 0u) || filter == MGL_GL_NEAREST,
                    MGL_GL_INVALID_OPERATION, sink, user, 0);
    if (read_samples > 0u || draw_samples > 0u) {
        MGL_FE_VALIDATE(state, src_w == dst_w && src_h == dst_h,
                        MGL_GL_INVALID_OPERATION, sink, user, 0);
    }
    if (read_samples > 0u && draw_samples > 0u) {
        MGL_FE_VALIDATE(state, read_samples == draw_samples,
                        MGL_GL_INVALID_OPERATION, sink, user, 0);
    }
    return 1;
}
