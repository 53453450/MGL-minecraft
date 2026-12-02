/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_rt_write_mark.h — render-target attachment write tracking for draws and clears.
 */

#ifndef MGL_RT_WRITE_MARK_H
#define MGL_RT_WRITE_MARK_H

#include <stdint.h>
#include "glcorearb.h"

struct GLMContextRec_t;
typedef struct GLMContextRec_t *GLMContext;

#ifdef __cplusplus
extern "C" {
#endif

void mglBatchRtMarkColorAttachmentWritten(void *renderer, GLMContext ctx,
                                          uint32_t attachment_index);
void mglBatchRtMarkCurrentFramebufferDrawAttachments(void *renderer,
                                                     GLMContext ctx);
void mglBatchRecordArrayDrawSubmitted(void *renderer, GLMContext ctx,
                                      GLenum mode, uint64_t vertex_count);
void mglBatchRecordElementDrawSubmitted(void *renderer, GLMContext ctx,
                                        GLenum mode, uint64_t index_count);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RT_WRITE_MARK_H */
