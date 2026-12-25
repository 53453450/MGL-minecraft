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

static int mglLowerColorAttForDrawSlot(const MGLBlockFramebuffer *fb, uint32_t slot)
{
    if (!fb) return -1;
    if (fb->is_default_fbo) return (slot == 0u) ? 0 : -1;
    if (fb->draw_buffer_count > 0u) {
        if (slot >= fb->draw_buffer_count || slot >= MGL_ABI_MAX_COLOR_ATTACHMENTS)
            return -1;
        const uint8_t att = fb->draw_buffers[slot];
        if (att >= MGL_ABI_MAX_COLOR_ATTACHMENTS) return -1;
        if ((fb->color_attachment_mask & (1u << att)) == 0u) return -1;
        return (int)att;
    }
    if (slot >= MGL_ABI_MAX_COLOR_ATTACHMENTS) return -1;
    return ((fb->color_attachment_mask & (1u << slot)) != 0u) ? (int)slot : -1;
}

/* Hash ONLY vertex descriptor fields that affect MTLRenderPipelineDescriptor
 * (excludes element_buffer_id, bindings[i].buffer_id, bindings[i].offset,
 * and disabled attributes). */
static uint64_t mglLowerHashVertexLayout(const MGLBlockVertexInput *vtx)
{
    if (!vtx || vtx->enabled_attrib_mask == 0u) return 0ull;
    uint64_t h = 14695981039346656037ull;
    uint32_t mask = vtx->enabled_attrib_mask;
    h = mglLowerMix64(h, mask);
    while (mask != 0u) {
        const uint32_t i = (uint32_t)__builtin_ctz(mask);
        mask &= mask - 1u;
        if (i >= MGL_ABI_MAX_VERTEX_ATTRIBS) break;
        const MGLVertexAttribDesc *a = &vtx->attribs[i];
        h = mglLowerMix64(h,
            ((uint64_t)a->gl_type << 32) |
            ((uint64_t)a->size << 24) |
            ((uint64_t)a->flags << 16) |
            ((uint64_t)a->binding_index << 8) | i);
        h = mglLowerMix64(h, a->relative_offset);
        if (a->binding_index < MGL_ABI_MAX_VERTEX_BINDINGS) {
            const MGLVertexBindingDesc *bd = &vtx->bindings[a->binding_index];
            h = mglLowerMix64(h,
                ((uint64_t)bd->stride << 32) |
                ((uint64_t)bd->divisor << 8) |
                (bd->reserved & 0xFFu));
        }
    }
    return h ? h : 1ull;
}

/* Hash ONLY framebuffer format/sample/layered state that affects
 * MTLRenderPipelineDescriptor (excludes texture_id, width, height, level, layer). */
static uint64_t mglLowerHashFramebufferFormat(const MGLBlockFramebuffer *fb)
{
    if (!fb) return 0ull;
    uint64_t h = 14695981039346656037ull;
    h = mglLowerMix64(h, ((uint64_t)fb->is_default_fbo << 16) | fb->samples);
    if (fb->is_default_fbo) {
        h = mglLowerMix64(h, ((uint64_t)fb->draw_buffers[0] << 8) |
                             (fb->color[0].pad[1] & (1u << 1)));
        return h ? h : 1ull;
    }
    uint8_t layered_any = 0u;
    for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++slot) {
        const int att_idx = mglLowerColorAttForDrawSlot(fb, slot);
        if (att_idx < 0) continue;
        const MGLColorAttachmentDesc *c = &fb->color[att_idx];
        h = mglLowerMix64(h,
            ((uint64_t)c->gl_format << 16) |
            ((uint64_t)c->pad[1] << 8) |
            ((uint64_t)(c->layered ? 1u : 0u) << 4) | slot);
        if (c->layered) layered_any = 1u;
    }
    if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        h = mglLowerMix64(h, 0xD000000000000001ull |
                             ((uint64_t)fb->depth.gl_format << 16) |
                             ((uint64_t)fb->depth.pad[1] << 8) |
                             (fb->depth.layered ? 2u : 0u));
        if (fb->depth.layered) layered_any = 1u;
    }
    if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        h = mglLowerMix64(h, 0x5000000000000001ull |
                             ((uint64_t)fb->stencil.gl_format << 16) |
                             ((uint64_t)fb->stencil.pad[1] << 8) |
                             (fb->stencil.layered ? 2u : 0u));
        if (fb->stencil.layered) layered_any = 1u;
    }
    h = mglLowerMix64(h, layered_any);
    return h ? h : 1ull;
}

/* Hash ONLY blend state baked into MTLRenderPipelineDescriptor (excludes
 * dynamic blend_color[4], inactive slots, and disabled src/dst/op fields). */
static uint64_t mglLowerHashBlendPsoState(const MGLBlockBlend *blend,
                                          const MGLBlockFramebuffer *fb)
{
    if (!blend) return 0ull;
    uint64_t h = 14695981039346656037ull;
    h = mglLowerMix64(h,
        ((uint64_t)blend->advanced_blend_eq << 32) |
        ((uint64_t)blend->alpha_to_coverage_and_one << 16) |
        ((uint64_t)blend->logic_op_enable << 8) |
        (blend->logic_op_enable ? (blend->logic_op_mode & 0xFFFFu) : 0u));
    if (blend->logic_op_enable != 0u) {
        h = mglLowerMix64(h, blend->logic_op_key);
    }
    const uint32_t max_slots = (fb && fb->is_default_fbo) ? 1u : MGL_ABI_MAX_COLOR_ATTACHMENTS;
    for (uint32_t slot = 0u; slot < max_slots; ++slot) {
        if (fb && !fb->is_default_fbo && mglLowerColorAttForDrawSlot(fb, slot) < 0)
            continue;
        const MGLAttachmentBlendDesc *ab = &blend->attachments[slot];
        const uint32_t is_adv = (ab->op_rgb >= 0x9294u && ab->op_rgb <= 0x92B0u) ? 1u : 0u;
        const uint32_t is_lo = (blend->logic_op_enable != 0u &&
            (((blend->logic_op_key >> (4u + 4u * slot)) & 0xfu) != 0u)) ? 1u : 0u;
        const uint32_t en = (ab->enable != 0u && !is_adv && !is_lo) ? 1u : 0u;
        h = mglLowerMix64(h, ((uint64_t)slot << 16) | ((uint64_t)en << 8) | ab->write_mask);
        if (en) {
            h = mglLowerMix64(h, ((uint64_t)ab->src_rgb << 32) | ab->dst_rgb);
            h = mglLowerMix64(h, ((uint64_t)ab->op_rgb << 32) | ab->op_alpha);
            h = mglLowerMix64(h, ((uint64_t)ab->src_alpha << 32) | ab->dst_alpha);
        }
    }
    return h ? h : 1ull;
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
    out_key->vertex_hash = mglLowerHashVertexLayout(vtx);
    out_key->framebuffer_hash = mglLowerHashFramebufferFormat(fb);
    out_key->blend_hash = mglLowerHashBlendPsoState(blend, fb);
    /* Only bit 5 (rasterizer_discard) affects MTLRenderPipelineDescriptor. */
    out_key->raster_flags = raster ? (raster->flags & (1u << 5)) : 0u;
    out_key->samples = fb ? (fb->samples ? fb->samples : 1u) : 1u;
    /* Stage bit 3 = _GEOMETRY_SHADER -> single-path Mesh Shader GS pipeline */
    out_key->is_mesh_gs = (prog && ((prog->active_stage_mask & (1u << 3)) != 0u ||
                                     (prog->flags & (1u << 11)) != 0u)) ? 1u : 0u;
    out_key->is_depth_only = 0u;
    if (fb && !fb->is_default_fbo) {
        if (fb->color_attachment_mask == 0u) {
            out_key->is_depth_only = 1u;
        } else if (fb->draw_buffer_count > 0u) {
            uint32_t active_color = 0u;
            const uint32_t n = fb->draw_buffer_count < MGL_ABI_MAX_COLOR_ATTACHMENTS
                ? fb->draw_buffer_count : MGL_ABI_MAX_COLOR_ATTACHMENTS;
            for (uint32_t i = 0u; i < n; ++i) {
                const uint8_t att = fb->draw_buffers[i];
                if (att < MGL_ABI_MAX_COLOR_ATTACHMENTS &&
                    (fb->color_attachment_mask & (1u << att)) != 0u) {
                    active_color = 1u;
                    break;
                }
            }
            if (!active_color) out_key->is_depth_only = 1u;
        }
    }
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
    out_key->depth_test_enable = ds->depth_test_enable ? 1u : 0u;
    out_key->depth_write_enable = (ds->depth_test_enable && ds->depth_write_enable) ? 1u : 0u;
    out_key->depth_func = ds->depth_test_enable ? ds->depth_func : 0x0207u /* GL_ALWAYS */;
    out_key->stencil_test_enable = ds->stencil_test_enable ? 1u : 0u;

    /* Hash ONLY normalized MTLDepthStencilDescriptor fields (excludes dynamic
     * front/back ref_value and inactive depth/stencil state). */
    uint64_t h = 14695981039346656037ull;
    h = mglLowerMix64(h,
        ((uint64_t)out_key->depth_func << 16) |
        ((uint64_t)out_key->depth_test_enable << 2) |
        ((uint64_t)out_key->depth_write_enable << 1) |
        out_key->stencil_test_enable);
    if (out_key->stencil_test_enable) {
        h = mglLowerMix64(h, ((uint64_t)ds->front.compare_func << 32) | ds->front.fail_op);
        h = mglLowerMix64(h, ((uint64_t)ds->front.depth_fail_op << 32) | ds->front.pass_op);
        h = mglLowerMix64(h, ((uint64_t)ds->front.read_mask << 32) | ds->front.write_mask);
        h = mglLowerMix64(h, ((uint64_t)ds->back.compare_func << 32) | ds->back.fail_op);
        h = mglLowerMix64(h, ((uint64_t)ds->back.depth_fail_op << 32) | ds->back.pass_op);
        h = mglLowerMix64(h, ((uint64_t)ds->back.read_mask << 32) | ds->back.write_mask);
    }
    out_key->hash = h ? h : 1ull;
}
