/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_FRONTEND_FE_STATE_H
#define MGL_FRONTEND_FE_STATE_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_state_blocks.h"
#include "block_pool.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MGL_ALL_BLOCKS_MASK ((1u << MGL_BLK_COUNT) - 1u)

typedef struct MGLFrontendState {
    MGLBlockRaster       raster;
    MGLBlockDepthStencil depth_stencil;
    MGLBlockBlend        blend;
    MGLBlockViewport     viewport;
    MGLBlockVertexInput  vertex_input;
    MGLBlockProgram      program;
    MGLBlockResources    resources;
    MGLBlockUniforms     uniforms;
    MGLBlockFramebuffer  framebuffer;
    MGLBlockMisc         misc;

    uint32_t             dirty_block_mask;
    MGLStateVector       current_sv;
    bool                 no_error_context;
} MGLFrontendState;

void mglFeStateInit(MGLFrontendState *state, bool no_error_context);
void mglFeStateDestroy(MGLFrontendState *state, MGLBlockPool *pool);

static inline void mglFeStateMarkDirty(MGLFrontendState *state, MGLBlockKind kind)
{
    if (state && (int)kind >= 0 && kind < MGL_BLK_COUNT) {
        state->dirty_block_mask |= (1u << (uint32_t)kind);
    }
}

/* Lazy publish: only interns blocks in (dirty_block_mask & needed_block_mask).
 * Returns the updated MGLStateVector. */
MGLStateVector mglFePublishStateVector(MGLFrontendState *state,
                                       MGLBlockPool *pool,
                                       uint32_t needed_block_mask);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_FE_STATE_H */
