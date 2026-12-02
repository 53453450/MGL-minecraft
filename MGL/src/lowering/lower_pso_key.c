/* SPDX-License-Identifier: LGPL-3.0-only */
#include "lower_pso_key.h"

#include <string.h>

static uint64_t mglLowerMix64(uint64_t h, uint64_t v)
{
    h ^= v;
    h *= 1099511628211ull;
    h ^= h >> 33;
    return h;
}

void mglLowerComputePsoKey(const MGLBlockProgram *prog,
                           const MGLBlockVertexInput *vtx,
                           const MGLBlockFramebuffer *fb,
                           const MGLBlockBlend *blend,
                           const MGLBlockRaster *raster,
                           uint8_t prim_mode,
                           MGLPsoKey *out_key)
{
    if (!out_key) {
        return;
    }
    memset(out_key, 0, sizeof(*out_key));
    out_key->program_hash = prog ? prog->content_hash : 0u;
    out_key->vertex_hash = vtx ? vtx->content_hash : 0u;
    out_key->framebuffer_hash = fb ? fb->content_hash : 0u;
    out_key->blend_hash = blend ? blend->content_hash : 0u;
    out_key->raster_flags = raster ? (raster->flags & ((1u << 5) | (1u << 6) | (1u << 7))) : 0u;
    out_key->samples = fb ? (fb->samples ? fb->samples : 1u) : 1u;
    /* Stage bit 3 = _GEOMETRY_SHADER -> single-path Mesh Shader GS pipeline */
    out_key->is_mesh_gs = (prog && ((prog->active_stage_mask & (1u << 3)) != 0u ||
                                     (prog->flags & (1u << 11)) != 0u)) ? 1u : 0u;
    out_key->is_depth_only =
        (fb && !fb->is_default_fbo && fb->color_attachment_mask == 0u) ? 1u : 0u;
    /* GL_POINTS and MGL_PRIM_POINTS are both 0. */
    out_key->input_topology = (prim_mode == 0u) ? 1u : 0u;

    uint64_t h = 14695981039346656037ull;
    h = mglLowerMix64(h, out_key->program_hash);
    h = mglLowerMix64(h, out_key->vertex_hash);
    h = mglLowerMix64(h, out_key->framebuffer_hash);
    h = mglLowerMix64(h, out_key->blend_hash);
    h = mglLowerMix64(h, ((uint64_t)out_key->raster_flags << 32) | out_key->samples);
    h = mglLowerMix64(h, ((uint64_t)out_key->is_mesh_gs << 8) | out_key->is_depth_only |
                             ((uint64_t)out_key->input_topology << 16));
    out_key->hash = h ? h : 1ull;
}

void mglLowerComputeDepthStencilKey(const MGLBlockDepthStencil *ds,
                                    MGLDepthStencilKey *out_key)
{
    if (!out_key) {
        return;
    }
    memset(out_key, 0, sizeof(*out_key));
    if (!ds) {
        out_key->hash = 1ull;
        return;
    }
    out_key->depth_test_enable = ds->depth_test_enable;
    out_key->depth_write_enable = ds->depth_write_enable;
    out_key->depth_func = ds->depth_func;
    out_key->stencil_test_enable = ds->stencil_test_enable;

    uint64_t h = 14695981039346656037ull;
    h = mglLowerMix64(h, ds->content_hash);
    out_key->hash = h ? h : 1ull;
}
