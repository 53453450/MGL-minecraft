/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_LOWERING_PSO_KEY_H
#define MGL_LOWERING_PSO_KEY_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_state_blocks.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLPsoKey {
    uint64_t hash;
    uint64_t program_hash;
    uint64_t vertex_hash;
    uint64_t framebuffer_hash;
    uint64_t blend_hash;
    uint32_t raster_flags;
    uint32_t samples;
    uint8_t  is_mesh_gs;
    uint8_t  is_depth_only;
    uint8_t  pad[6];
} MGLPsoKey;

typedef struct MGLDepthStencilKey {
    uint64_t hash;
    uint32_t depth_test_enable;
    uint32_t depth_write_enable;
    uint32_t depth_func;
    uint32_t stencil_test_enable;
} MGLDepthStencilKey;

void mglLowerComputePsoKey(const MGLBlockProgram *prog,
                           const MGLBlockVertexInput *vtx,
                           const MGLBlockFramebuffer *fb,
                           const MGLBlockBlend *blend,
                           const MGLBlockRaster *raster,
                           MGLPsoKey *out_key);

void mglLowerComputeDepthStencilKey(const MGLBlockDepthStencil *ds,
                                    MGLDepthStencilKey *out_key);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_PSO_KEY_H */
