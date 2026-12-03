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
    /* 1 = point class. An unspecified-class pipeline drops point draws.
     * Triangle draws stay unspecified: a vertex function that writes
     * gl_PointSize is rejected against a triangle class. */
    uint8_t  input_topology;
    uint8_t  ds_omit_mask; /* bit 0 = omit depth, bit 1 = omit stencil */
    uint8_t  pad[4];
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
                           uint8_t prim_mode,
                           MGLPsoKey *out_key);

void mglLowerComputeDepthStencilKey(const MGLBlockDepthStencil *ds,
                                    MGLDepthStencilKey *out_key);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_PSO_KEY_H */
