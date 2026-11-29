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
