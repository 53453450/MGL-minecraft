/* SPDX-License-Identifier: LGPL-3.0-only */
#include "fe_resources.h"

#include <string.h>

void mglFeBuildResourcesBlock(MGLFrontendState *state,
                              const MGLFeTextureRef *textures,
                              uint32_t texture_count,
                              const MGLFeBufferRef *buffers,
                              uint32_t buffer_count)
{
    if (!state) {
        return;
    }
    MGLBlockResources next;
    memset(&next, 0, sizeof(next));

    uint32_t tc = texture_count;
    if (tc > MGL_ABI_MAX_STAGE_TEXTURES) {
        tc = MGL_ABI_MAX_STAGE_TEXTURES;
    }
    if (textures && tc > 0u) {
        next.texture_slot_count = tc;
        for (uint32_t i = 0u; i < tc; i++) {
            next.texture_slots[i].texture_id = textures[i].texture_id;
            next.texture_slots[i].sampler_id = textures[i].sampler_id;
            next.texture_slots[i].metal_slot = textures[i].metal_slot;
            next.texture_slots[i].sampler_slot = textures[i].sampler_slot;
            next.texture_slots[i].stage = textures[i].stage;
            next.texture_slots[i].flags = textures[i].flags;
        }
    }

    uint32_t bc = buffer_count;
    if (bc > MGL_ABI_MAX_STAGE_BUFFERS) {
        bc = MGL_ABI_MAX_STAGE_BUFFERS;
    }
    if (buffers && bc > 0u) {
        next.buffer_slot_count = bc;
        for (uint32_t i = 0u; i < bc; i++) {
            next.buffer_slots[i].buffer_id = buffers[i].buffer_id;
            next.buffer_slots[i].metal_slot = buffers[i].metal_slot;
            next.buffer_slots[i].stage = buffers[i].stage;
            next.buffer_slots[i].access_kind = buffers[i].access_kind;
            next.buffer_slots[i].offset = buffers[i].offset;
            next.buffer_slots[i].size = buffers[i].size;
        }
    }

    state->resources = next;
    mglFeStateMarkDirty(state, MGL_BLK_RESOURCES);
}
