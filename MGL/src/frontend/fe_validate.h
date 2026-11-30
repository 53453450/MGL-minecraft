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

/* Phase 1.2: Frontend-centralized GL draw/dispatch/blit validation. */
int mglFeValidateGeometryInputMode(const MGLFrontendState *state,
                                   uint32_t gs_input_mode,
                                   uint32_t draw_mode,
                                   MGLFeErrorSink sink,
                                   void *user);

int mglFeValidateTessDrawMode(const MGLFrontendState *state,
                              int has_tcs,
                              int has_tes,
                              uint32_t draw_mode,
                              MGLFeErrorSink sink,
                              void *user);

int mglFeValidateVertexStagePresent(const MGLFrontendState *state,
                                    int has_program,
                                    int has_vs,
                                    MGLFeErrorSink sink,
                                    void *user);

int mglFeValidateXfbDrawMode(const MGLFrontendState *state,
                             int xfb_capturing,
                             uint32_t xfb_primitive_mode,
                             int has_gs_or_tess,
                             uint32_t draw_mode,
                             MGLFeErrorSink sink,
                             void *user);

int mglFeValidateIndirectBufferRange(const MGLFrontendState *state,
                                     int has_buffer,
                                     int non_persistent_mapped,
                                     int64_t offset,
                                     int32_t drawcount,
                                     int32_t stride,
                                     int64_t cmd_size,
                                     int64_t buffer_size,
                                     MGLFeErrorSink sink,
                                     void *user);

int mglFeValidateMultiDrawCount(const MGLFrontendState *state,
                                int32_t drawcount,
                                int require_positive,
                                int32_t stride,
                                MGLFeErrorSink sink,
                                void *user);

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
                            void *user);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_FE_VALIDATE_H */
