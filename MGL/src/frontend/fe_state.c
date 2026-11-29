/* SPDX-License-Identifier: LGPL-3.0-only */
#include "fe_state.h"

#include <string.h>

void mglFeStateInit(MGLFrontendState *state, bool no_error_context)
{
    if (!state) {
        return;
    }
    memset(state, 0, sizeof(*state));
    state->no_error_context = no_error_context;
    state->dirty_block_mask = MGL_ALL_BLOCKS_MASK;

    /* GL defaults for key blocks */
    state->raster.front_face = 0u;   /* GL_CCW */
    state->raster.cull_mode = 2u;    /* GL_BACK */
    state->raster.polygon_mode = 0u; /* GL_FILL */

    state->depth_stencil.depth_func = 0x0201u; /* GL_LESS */
    state->depth_stencil.depth_write_enable = 1u;
    state->depth_stencil.front.compare_func = 0x0207u; /* GL_ALWAYS */
    state->depth_stencil.front.read_mask = 0xFFFFFFFFu;
    state->depth_stencil.front.write_mask = 0xFFFFFFFFu;
    state->depth_stencil.back = state->depth_stencil.front;

    for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; i++) {
        state->blend.attachments[i].write_mask = 0xFu;
        state->blend.attachments[i].src_rgb = 1u;   /* GL_ONE */
        state->blend.attachments[i].src_alpha = 1u; /* GL_ONE */
    }

    state->viewport.viewport_count = 1u;
    for (uint32_t i = 0u; i < MGL_ABI_MAX_VIEWPORTS; i++) {
        state->viewport.viewports[i].znear = 0.0;
        state->viewport.viewports[i].zfar = 1.0;
    }

    state->framebuffer.is_default_fbo = 1u;
    state->framebuffer.draw_buffer_count = 1u;
    state->framebuffer.draw_buffers[0] = 0u;

    state->misc.patch_vertices = 3u;
    state->misc.point_size = 1.0f;
    state->misc.line_width = 1.0f;
    state->misc.sample_mask = 0xFFFFFFFFu;
}

void mglFeStateDestroy(MGLFrontendState *state, MGLBlockPool *pool)
{
    if (!state) {
        return;
    }
    if (pool) {
        for (int k = 0; k < MGL_BLK_COUNT; k++) {
            if (state->current_sv.blk[k] != MGL_BLOCK_ID_INVALID) {
                mglBlockPoolRelease(pool, (MGLBlockKind)k, state->current_sv.blk[k]);
                state->current_sv.blk[k] = MGL_BLOCK_ID_INVALID;
            }
        }
    }
}

static void mglFeKindWorkingPtr(const MGLFrontendState *state,
                                MGLBlockKind kind,
                                const void **ptr_out,
                                size_t *size_out)
{
    switch (kind) {
    case MGL_BLK_RASTER:
        *ptr_out = &state->raster;
        *size_out = sizeof(state->raster);
        break;
    case MGL_BLK_DEPTH_STENCIL:
        *ptr_out = &state->depth_stencil;
        *size_out = sizeof(state->depth_stencil);
        break;
    case MGL_BLK_BLEND:
        *ptr_out = &state->blend;
        *size_out = sizeof(state->blend);
        break;
    case MGL_BLK_VIEWPORT:
        *ptr_out = &state->viewport;
        *size_out = sizeof(state->viewport);
        break;
    case MGL_BLK_VERTEX_INPUT:
        *ptr_out = &state->vertex_input;
        *size_out = sizeof(state->vertex_input);
        break;
    case MGL_BLK_PROGRAM:
        *ptr_out = &state->program;
        *size_out = sizeof(state->program);
        break;
    case MGL_BLK_RESOURCES:
        *ptr_out = &state->resources;
        *size_out = sizeof(state->resources);
        break;
    case MGL_BLK_UNIFORMS:
        *ptr_out = &state->uniforms;
        *size_out = sizeof(state->uniforms);
        break;
    case MGL_BLK_FRAMEBUFFER:
        *ptr_out = &state->framebuffer;
        *size_out = sizeof(state->framebuffer);
        break;
    case MGL_BLK_MISC:
        *ptr_out = &state->misc;
        *size_out = sizeof(state->misc);
        break;
    default:
        *ptr_out = NULL;
        *size_out = 0u;
        break;
    }
}

MGLStateVector mglFePublishStateVector(MGLFrontendState *state,
                                       MGLBlockPool *pool,
                                       uint32_t needed_block_mask)
{
    if (!state || !pool) {
        MGLStateVector empty;
        memset(&empty, 0, sizeof(empty));
        return empty;
    }

    uint32_t publish_mask = state->dirty_block_mask & needed_block_mask;
    if (publish_mask == 0u) {
        return state->current_sv;
    }

    for (int k = 0; k < MGL_BLK_COUNT; k++) {
        uint32_t bit = 1u << (uint32_t)k;
        if ((publish_mask & bit) == 0u) {
            continue;
        }
        const void *ptr = NULL;
        size_t sz = 0u;
        mglFeKindWorkingPtr(state, (MGLBlockKind)k, &ptr, &sz);
        if (!ptr || sz == 0u) {
            continue;
        }
        MGLBlockId new_id = mglBlockPoolIntern(pool, (MGLBlockKind)k, ptr, sz);
        if (new_id != MGL_BLOCK_ID_INVALID) {
            if (state->current_sv.blk[k] != MGL_BLOCK_ID_INVALID) {
                mglBlockPoolRelease(pool, (MGLBlockKind)k, state->current_sv.blk[k]);
            }
            state->current_sv.blk[k] = new_id;
            state->dirty_block_mask &= ~bit;
        }
    }
    return state->current_sv;
}
