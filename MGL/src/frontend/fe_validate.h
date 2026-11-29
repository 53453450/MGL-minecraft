/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_FRONTEND_FE_VALIDATE_H
#define MGL_FRONTEND_FE_VALIDATE_H

#include "fe_state.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*MGLFeErrorSink)(void *user, uint32_t gl_error, const char *func);

/* Skip non-structural GL validation when running on a GL_KHR_no_error context. */
#define MGL_FE_VALIDATE(fe_state, cond, gl_err, sink, user, ret_val)         \
    do {                                                                     \
        if (!(fe_state) || !(fe_state)->no_error_context) {                  \
            if (!(cond)) {                                                   \
                if (sink) {                                                  \
                    (sink)((user), (gl_err), __func__);                      \
                }                                                            \
                return (ret_val);                                            \
            }                                                                \
        }                                                                    \
    } while (0)

int mglFeValidateDrawArraysParams(const MGLFrontendState *state,
                                  int32_t first,
                                  int32_t count,
                                  int32_t instance_count,
                                  MGLFeErrorSink sink,
                                  void *user);

int mglFeValidateDrawElementsParams(const MGLFrontendState *state,
                                    int32_t count,
                                    int32_t instance_count,
                                    uint32_t index_type,
                                    MGLFeErrorSink sink,
                                    void *user);

int mglFeValidateViewportSize(const MGLFrontendState *state,
                              double width,
                              double height,
                              MGLFeErrorSink sink,
                              void *user);

int mglFeValidateScissorSize(const MGLFrontendState *state,
                             int32_t width,
                             int32_t height,
                             MGLFeErrorSink sink,
                             void *user);

int mglFeValidateDrawMode(const MGLFrontendState *state,
                          uint32_t mode,
                          MGLFeErrorSink sink,
                          void *user);

int mglFeValidateClearMask(const MGLFrontendState *state,
                           uint32_t mask,
                           MGLFeErrorSink sink,
                           void *user);

int mglFeValidateDispatchSize(const MGLFrontendState *state,
                              uint32_t gx,
                              uint32_t gy,
                              uint32_t gz,
                              uint32_t max_x,
                              uint32_t max_y,
                              uint32_t max_z,
                              MGLFeErrorSink sink,
                              void *user);

int mglFeValidatePositiveFloat(const MGLFrontendState *state,
                               float value,
                               MGLFeErrorSink sink,
                               void *user);

int mglFeValidateBlendIndex(const MGLFrontendState *state,
                            uint32_t index,
                            uint32_t max_attachments,
                            MGLFeErrorSink sink,
                            void *user);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_FE_VALIDATE_H */
