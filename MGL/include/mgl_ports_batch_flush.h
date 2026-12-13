/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Batch flush / buffer-process ports (ARCH-010 / Phase 5).
 * Split from mgl_renderer_ports.h so flush drivers avoid the full umbrella.
 */

#ifndef MGL_PORTS_BATCH_FLUSH_H
#define MGL_PORTS_BATCH_FLUSH_H

#include "glm_context.h"
#include "mgl_types_buffer.h" /* Buffer, BufferMapList */
#include "mgl_command_state.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const MGLCommandState *mglRendererCommandStateFor(void *renderer);
bool mglRenderUpdateDirtyBaseBufferList(GLMContext ctx,
                                        BufferMapList *buffer_map_list,
                                        const char *where);
int mglRendererProcessBuffer(void *renderer, Buffer *buffer);
void mglRendererFlushDrawBufferLocked(void *renderer, GLMContext ctx);
void mglRendererBindMTLBuffer(void *renderer, Buffer *buffer);

#ifdef __cplusplus
}
#endif

#endif /* MGL_PORTS_BATCH_FLUSH_H */
