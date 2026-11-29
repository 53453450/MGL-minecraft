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
