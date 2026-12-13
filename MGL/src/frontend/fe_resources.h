/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_FRONTEND_FE_RESOURCES_H
#define MGL_FRONTEND_FE_RESOURCES_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_state_blocks.h"
#include "fe_state.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLFeTextureRef {
    MGLResourceId texture_id;
    MGLResourceId sampler_id;
    uint8_t       metal_slot;
    uint8_t       sampler_slot;
    uint8_t       stage;
    uint8_t       flags;
} MGLFeTextureRef;

typedef struct MGLFeBufferRef {
    MGLResourceId buffer_id;
    uint16_t      metal_slot;
    uint8_t       stage;
    uint8_t       access_kind;
    uint64_t      offset;
    uint64_t      size;
} MGLFeBufferRef;

/* Build MGL_BLK_RESOURCES trimmed to only slots referenced by the active
 * Program's reflection (avoids O(128) full-unit scans). */
void mglFeBuildResourcesBlock(MGLFrontendState *state,
                              const MGLFeTextureRef *textures,
                              uint32_t texture_count,
                              const MGLFeBufferRef *buffers,
                              uint32_t buffer_count);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_FE_RESOURCES_H */
