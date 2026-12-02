/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Frontend-owned pass helpers formerly in mgl_render_pass_manager_ops.c.
 * Backend TUs must not name MGLGlMachineState / active_state; these helpers may.
 */

#include "mgl_render_pass_ops_shared.h"

#include "mgl_buffer_slots.h"
#include "mgl_program_resource.h"
#include "mgl_pso_format_class.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_sampler_compat.h"
#include "mgl_shader_abi.h"
#include "mgl_texture_compat.h"
#include "mgl_raster_orientation_state.h"
#include "mgl_render_api_binding.h"

#include <math.h>
#include <string.h>

enum { kMGLLodBiasPackHeaderFloats = 4 };

void mglFillLodBiasPackFromUnits(GLMContext ctx, Program *prog, int stage,
                                 Framebuffer *fbo,
                                 const int32_t viewport[4],
                                 float max_texture_lod_bias,
                                 Texture *const *unit_textures,
                                 Sampler *const *unit_samplers,
                                 float *pack /* [4 + TEXTURE_UNITS] */)
{
    GLuint fb_w = 1u, fb_h = 1u;
    memset(pack, 0,
           (size_t)(kMGLLodBiasPackHeaderFloats + TEXTURE_UNITS) *
               sizeof(float));
    pack[0] = max_texture_lod_bias > 0.0f ? max_texture_lod_bias : 14.0f;
    pack[1] = 1.0f;
    pack[2] = 1.0f;
    if (viewport) {
        GLint vp_w = viewport[2] < 1 ? 1 : viewport[2];
        GLint vp_h = viewport[3] < 1 ? 1 : viewport[3];
        if (ctx && fbo &&
            mglFramebufferPrimaryColorSize(ctx, fbo, &fb_w, &fb_h) &&
            fb_w != 0u && fb_h != 0u) {
            double cx = viewport[0];
            double cy = viewport[1];
            double cw = vp_w, ch = vp_h;
            mglRenderClampViewport(&cx, &cy, &cw, &ch, fb_w, fb_h);
            pack[1] = (float)(cw / (double)vp_w);
            pack[2] = (float)(ch / (double)vp_h);
        }
    }
    if (!prog || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        return;
    }
    MGLShaderResourceList *resources =
        &prog->shader_resources_list[stage][_SAMPLED_IMAGE_RES];
    for (GLuint ri = 0u; resources->list && ri < resources->count; ri++) {
        MGLShaderResource *res = &resources->list[ri];
        const GLint elements = res->gl_array_size > 0 ? res->gl_array_size : 1;
        const GLuint baseUnit =
            mglTextureUnitForSampledResource(res, prog, res->binding, stage);
        for (GLint el = 0; el < elements; el++) {
            const GLuint slot = res->binding + (GLuint)el;
            const GLuint unit = baseUnit + (GLuint)el;
            if (slot >= TEXTURE_UNITS || unit >= TEXTURE_UNITS) {
                break;
            }
            Sampler *smp = unit_samplers ? unit_samplers[unit] : NULL;
            Texture *tex = unit_textures ? unit_textures[unit] : NULL;
            pack[kMGLLodBiasPackHeaderFloats + slot] =
                smp ? smp->params.lod_bias
                    : (tex ? tex->params.lod_bias : 0.0f);
        }
    }
}

void mglFillLodBiasPack(GLMContext ctx, Program *prog, int stage,
                        float *pack /* [4 + TEXTURE_UNITS] */)
{
    GLuint slot;
    const GLfloat biasmax =
        (ctx)
            ? ctx->state.var.max_texture_lod_bias
            : 0.0f;
    GLint vp_w = 1, vp_h = 1;
    GLuint fb_w = 1u, fb_h = 1u;
    memset(pack, 0,
           (size_t)(kMGLLodBiasPackHeaderFloats + TEXTURE_UNITS) *
               sizeof(float));
    pack[0] = biasmax > 0.0f ? biasmax : 14.0f;
    pack[1] = 1.0f;
    pack[2] = 1.0f;
    if (ctx) {
        vp_w = ctx->state.viewport[2];
        vp_h = ctx->state.viewport[3];
        if (vp_w < 1)
            vp_w = 1;
        if (vp_h < 1)
            vp_h = 1;
        if (mglFramebufferPrimaryColorSize(ctx, ctx->state.framebuffer,
                                           &fb_w, &fb_h) &&
            fb_w != 0u && fb_h != 0u) {
            double cx = ctx->state.viewport[0];
            double cy = ctx->state.viewport[1];
            double cw = vp_w, ch = vp_h;
            mglRenderClampViewport(&cx, &cy, &cw, &ch, fb_w, fb_h);
            pack[1] = (float)(cw / (double)vp_w);
            pack[2] = (float)(ch / (double)vp_h);
        }
    }
    if (!ctx || !prog)
        return;
    for (slot = 0; slot < TEXTURE_UNITS; slot++) {
        GLint unit = prog->sampler_units_by_stage[stage][slot];
        Texture *tex;
        Sampler *smp;
        if (unit < 0)
            unit = (GLint)slot;
        if (unit >= TEXTURE_UNITS)
            continue;
        smp = ctx->state.texture_samplers[unit];
        tex = ctx->state.active_textures[unit];
        pack[kMGLLodBiasPackHeaderFloats + slot] =
            smp ? smp->params.lod_bias : (tex ? tex->params.lod_bias : 0.0f);
    }
}

static int mglSamplerWrapTargetIndex(const MGLShaderResource *resource)
{
    if (!resource) return -1;
    switch ((MGLImageDimension)resource->image_dim) {
        case MGL_IMAGE_DIM_1D:
            return resource->image_arrayed ? _TEXTURE_1D_ARRAY : _TEXTURE_1D;
        case MGL_IMAGE_DIM_2D:
            if (resource->image_multisampled) {
                return resource->image_arrayed
                    ? _TEXTURE_2D_MULTISAMPLE_ARRAY : _TEXTURE_2D_MULTISAMPLE;
            }
            return resource->image_arrayed ? _TEXTURE_2D_ARRAY : _TEXTURE_2D;
        case MGL_IMAGE_DIM_3D:
            return _TEXTURE_3D;
        case MGL_IMAGE_DIM_CUBE:
            return resource->image_arrayed
                ? _TEXTURE_CUBE_MAP_ARRAY : _TEXTURE_CUBE_MAP;
        case MGL_IMAGE_DIM_RECT:
            return _TEXTURE_RECTANGLE;
        case MGL_IMAGE_DIM_BUFFER:
            return _TEXTURE_BUFFER_TARGET;
        default:
            return -1;
    }
}

int mglProgramBoundSamplersNeedReduction(GLMContext ctx, Program *prog,
                                        int stage)
{
    int i;
    if (!ctx || !prog || stage < 0 || stage >= _MAX_SHADER_TYPES)
        return 0;
    if (!mglProgramStageHasSamplers(prog, stage))
        return 0;
    for (i = 0; i < MGL_SAMPLER_WRAP_SLOT_COUNT; i++) {
        GLint unit = prog->sampler_units_by_stage[stage][i];
        Sampler *smp;
        Texture *tex;
        TextureParameter *p;
        MGLShaderResource *resource;
        int target_index;
        if (unit < 0)
            unit = 0;
        if (unit >= TEXTURE_UNITS)
            continue;
        smp = ctx->state.texture_samplers[unit];
        resource =
            mglFindSamplerResourceForMetalBinding(prog, stage, (GLuint)i);
        target_index = mglSamplerWrapTargetIndex(resource);
        if (target_index >= 0 && target_index < _MAX_TEXTURE_TYPES) {
            tex = ctx->state.texture_units[unit].textures[target_index];
        } else {
            tex = ctx->state.active_textures[unit];
            if (!tex)
                tex = ctx->state.texture_units[unit].textures[_TEXTURE_1D];
            if (!tex)
                tex = ctx->state.texture_units[unit]
                          .textures[_TEXTURE_1D_ARRAY];
            if (!tex)
                tex = ctx->state.texture_units[unit].textures[_TEXTURE_2D];
            if (!tex)
                tex = ctx->state.texture_units[unit]
                          .textures[_TEXTURE_2D_ARRAY];
            if (!tex)
                tex = ctx->state.texture_units[unit].textures[_TEXTURE_3D];
            if (!tex)
                tex = ctx->state.texture_units[unit]
                          .textures[_TEXTURE_CUBE_MAP];
        }
        p = smp ? &smp->params : (tex ? &tex->params : NULL);
        if (p && (p->reduction_mode == GL_MIN || p->reduction_mode == GL_MAX))
            return 1;
        if (!smp) {
            int t;
            for (t = 0; t < _MAX_TEXTURE_TYPES; t++) {
                Texture *cand =
                    ctx->state.texture_units[unit].textures[t];
                if (cand && (cand->params.reduction_mode == GL_MIN ||
                             cand->params.reduction_mode == GL_MAX))
                    return 1;
            }
        }
    }
    return 0;
}

void mglFillSamplerWrapTableFromUnits(Program *prog, int stage,
                                      Texture *const *unit_textures,
                                      Sampler *const *unit_samplers,
                                      MGLSamplerWrapSlot *slots)
{
    memset(slots, 0, sizeof(MGLSamplerWrapSlot) * MGL_SAMPLER_WRAP_SLOT_COUNT);
    for (int i = 0; i < MGL_SAMPLER_WRAP_SLOT_COUNT; i++) {
        slots[i].wrap_s = (int32_t)GL_REPEAT;
        slots[i].wrap_t = (int32_t)GL_REPEAT;
        slots[i].wrap_r = (int32_t)GL_REPEAT;
    }
    if (!prog || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        return;
    }
    MGLShaderResourceList *resources =
        &prog->shader_resources_list[stage][_SAMPLED_IMAGE_RES];
    for (GLuint ri = 0u; resources->list && ri < resources->count; ri++) {
        MGLShaderResource *res = &resources->list[ri];
        const GLint elements = res->gl_array_size > 0 ? res->gl_array_size : 1;
        const GLuint baseUnit =
            mglTextureUnitForSampledResource(res, prog, res->binding, stage);
        for (GLint el = 0; el < elements; el++) {
            const GLuint slot = res->binding + (GLuint)el;
            const GLuint unit = baseUnit + (GLuint)el;
            if (slot >= MGL_SAMPLER_WRAP_SLOT_COUNT || unit >= TEXTURE_UNITS) {
                break;
            }
            Sampler *smp = unit_samplers ? unit_samplers[unit] : NULL;
            Texture *tex = unit_textures ? unit_textures[unit] : NULL;
            TextureParameter *p = smp ? &smp->params : (tex ? &tex->params : NULL);
            if (!p) {
                continue;
            }
            slots[slot].wrap_s = (int32_t)p->wrap_s;
            slots[slot].wrap_t = (int32_t)p->wrap_t;
            slots[slot].wrap_r = (int32_t)p->wrap_r;
            slots[slot].reduction_mode = p->reduction_mode == GL_MIN ? 1u
                                         : p->reduction_mode == GL_MAX ? 2u : 0u;
            slots[slot].filters = ((uint32_t)p->min_filter & 0xffffu) |
                                  ((uint32_t)p->mag_filter << 16);
            for (int c = 0; c < 4; c++) {
                memcpy(&slots[slot].border_float[c], &p->border_color[c],
                       sizeof(slots[slot].border_float[c]));
            }
            for (int c = 0; c < 4; c++) {
                if (p->border_color_type == GL_INT)
                    slots[slot].border[c] = p->border_color_i[c];
                else if (p->border_color_type == GL_UNSIGNED_INT)
                    slots[slot].border[c] = (int32_t)p->border_color_ui[c];
                else
                    slots[slot].border[c] = (int32_t)lrintf(p->border_color[c]);
            }
        }
    }
}

void mglFillSamplerWrapTable(GLMContext ctx, Program *prog, int stage,
                             MGLSamplerWrapSlot *slots)
{
    int i;
    memset(slots, 0, sizeof(MGLSamplerWrapSlot) * MGL_SAMPLER_WRAP_SLOT_COUNT);
    if (!ctx || !prog || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        for (i = 0; i < MGL_SAMPLER_WRAP_SLOT_COUNT; i++) {
            slots[i].wrap_s = (int32_t)GL_REPEAT;
            slots[i].wrap_t = (int32_t)GL_REPEAT;
            slots[i].wrap_r = (int32_t)GL_REPEAT;
        }
        return;
    }
    const MGLShaderResourceList *rlist =
        &prog->shader_resources_list[stage][_SAMPLED_IMAGE_RES];
    if (rlist->list && rlist->count > 0u) {
        for (i = 0; i < MGL_SAMPLER_WRAP_SLOT_COUNT; i++) {
            slots[i].wrap_s = (int32_t)GL_REPEAT;
            slots[i].wrap_t = (int32_t)GL_REPEAT;
            slots[i].wrap_r = (int32_t)GL_REPEAT;
        }
        for (GLuint ri = 0u; ri < rlist->count; ri++) {
            const MGLShaderResource *resource = &rlist->list[ri];
            const GLint elems =
                (resource->gl_array_size > 1) ? resource->gl_array_size : 1;
            const int target_index = mglSamplerWrapTargetIndex(resource);
            for (GLint el = 0; el < elems; el++) {
                const uint32_t slot =
                    (uint32_t)resource->binding + (uint32_t)el;
                if (slot >= MGL_SAMPLER_WRAP_SLOT_COUNT)
                    continue;
                GLint unit = prog->sampler_units_by_stage[stage][slot];
                if (unit < 0)
                    unit = (resource->sampler_unit >= 0)
                        ? (resource->sampler_unit + el)
                        : ((GLint)resource->gl_binding + el);
                if (unit < 0 || unit >= TEXTURE_UNITS)
                    unit = 0;
                Sampler *smp = ctx->state.texture_samplers[unit];
                Texture *tex = NULL;
                if (!smp) {
                    if (target_index >= 0 && target_index < _MAX_TEXTURE_TYPES) {
                        tex = ctx->state.texture_units[unit]
                                  .textures[target_index];
                    } else {
                        tex = ctx->state.active_textures[unit];
                    }
                }
                const TextureParameter *p =
                    smp ? &smp->params : (tex ? &tex->params : NULL);
                if (!p)
                    continue;
                slots[slot].wrap_s = (int32_t)p->wrap_s;
                slots[slot].wrap_t = (int32_t)p->wrap_t;
                slots[slot].wrap_r = (int32_t)p->wrap_r;
                slots[slot].reduction_mode = p->reduction_mode == GL_MIN ? 1u
                                           : p->reduction_mode == GL_MAX ? 2u
                                                                        : 0u;
                slots[slot].filters = ((uint32_t)p->min_filter & 0xffffu) |
                                      ((uint32_t)p->mag_filter << 16);
                memcpy(slots[slot].border_float, p->border_color,
                       sizeof(slots[slot].border_float));
                if (p->border_color_type == GL_INT) {
                    memcpy(slots[slot].border, p->border_color_i,
                           sizeof(slots[slot].border));
                } else if (p->border_color_type == GL_UNSIGNED_INT) {
                    for (int c = 0; c < 4; c++)
                        slots[slot].border[c] = (int32_t)p->border_color_ui[c];
                } else {
                    for (int c = 0; c < 4; c++) {
                        float bc = p->border_color[c];
                        slots[slot].border[c] =
                            (bc == 0.0f) ? 0 : (int32_t)lrintf(bc);
                    }
                }
            }
        }
        return;
    }
    for (i = 0; i < MGL_SAMPLER_WRAP_SLOT_COUNT; i++) {
        GLint unit;
        Sampler *smp;
        Texture *tex;
        TextureParameter *p;
        int c;
        slots[i].wrap_s = (int32_t)GL_REPEAT;
        slots[i].wrap_t = (int32_t)GL_REPEAT;
        slots[i].wrap_r = (int32_t)GL_REPEAT;
        unit = prog->sampler_units_by_stage[stage][i];
        if (unit < 0)
            unit = 0;
        if (unit >= TEXTURE_UNITS)
            continue;
        smp = ctx->state.texture_samplers[unit];
        MGLShaderResource *resource =
            mglFindSamplerResourceForMetalBinding(prog, stage, (GLuint)i);
        int target_index = mglSamplerWrapTargetIndex(resource);
        if (target_index >= 0 && target_index < _MAX_TEXTURE_TYPES) {
            tex = ctx->state.texture_units[unit].textures[target_index];
        } else {
            tex = ctx->state.active_textures[unit];
            if (!tex)
                tex = ctx->state.texture_units[unit].textures[_TEXTURE_1D];
            if (!tex)
                tex = ctx->state.texture_units[unit]
                          .textures[_TEXTURE_1D_ARRAY];
            if (!tex)
                tex = ctx->state.texture_units[unit].textures[_TEXTURE_2D];
            if (!tex)
                tex = ctx->state.texture_units[unit]
                          .textures[_TEXTURE_2D_ARRAY];
            if (!tex)
                tex = ctx->state.texture_units[unit].textures[_TEXTURE_3D];
            if (!tex)
                tex = ctx->state.texture_units[unit]
                          .textures[_TEXTURE_CUBE_MAP];
        }
        p = smp ? &smp->params : (tex ? &tex->params : NULL);
        if (!p)
            continue;
        slots[i].wrap_s = (int32_t)p->wrap_s;
        slots[i].wrap_t = (int32_t)p->wrap_t;
        slots[i].wrap_r = (int32_t)p->wrap_r;
        slots[i].reduction_mode = p->reduction_mode == GL_MIN ? 1u
                                  : p->reduction_mode == GL_MAX ? 2u : 0u;
        slots[i].filters = ((uint32_t)p->min_filter & 0xffffu) |
                           ((uint32_t)p->mag_filter << 16);
        for (c = 0; c < 4; c++) {
            memcpy(&slots[i].border_float[c], &p->border_color[c],
                   sizeof(slots[i].border_float[c]));
        }
        for (c = 0; c < 4; c++) {
            if (p->border_color_type == GL_INT)
                slots[i].border[c] = p->border_color_i[c];
            else if (p->border_color_type == GL_UNSIGNED_INT)
                slots[i].border[c] = (int32_t)p->border_color_ui[c];
            else
                slots[i].border[c] = (int32_t)lrintf(p->border_color[c]);
        }
    }
}

MGLGlMachineState *mglPdState(const MGLRendererStateAreas *areas) /* C5-EXEMPT */
{
    return (areas && areas->ctx) ? &areas->ctx->state : NULL;
}

MGLGlMachineState *mglPdStateView(const MGLRendererStateView *view)
{
    return (view && view->ctx) ? &view->ctx->state : NULL;
}

int mglRenderPassBindDrawBuiltinSlots(void *renderer, GLMContext ctx,
                                      Program *fragmentProgram,
                                      int draw_command)
{
    if (!mglContextHasLiveState(ctx)) {
        return 0;
    }
    MGLDrawBuiltinSlotsView view;
    memset(&view, 0, sizeof(view));
    view.vertex_program = mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    view.fragment_program = fragmentProgram;
    view.framebuffer = mglContextFramebuffer(ctx);
    /* viewport pointer must remain valid for the call; borrow live state. */
    view.viewport = ctx->state.viewport;
    view.max_texture_lod_bias = ctx->state.var.max_texture_lod_bias;
    view.clip_origin = (uint32_t)ctx->state.var.clip_origin;
    view.point_sprite_coord_origin =
        (uint32_t)ctx->state.var.point_sprite_coord_origin;
    view.target_gl_order =
        mglRasterTargetStoresGLOrder(&ctx->state) ? 1 : 0;
    view.use_unit_tables = 0;
    return mglRenderPassBindDrawBuiltinSlotsWithView(renderer, ctx, &view,
                                                     draw_command);
}
