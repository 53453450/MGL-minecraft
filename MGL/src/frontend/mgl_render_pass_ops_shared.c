/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Frontend-owned pass helpers formerly in mgl_render_pass_manager_ops.c.
 * Backend TUs must not name MGLFrontendGlState / active_state; these helpers may.
 */

#include "mgl_render_pass_ops_shared.h"

#include "mgl_buffer_slots.h"
#include "mgl_program_reflection.h"
#include "mgl_pso_format_class.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_sampler_compat.h"
#include "mgl_shader_abi.h"
#include "mgl_texture_compat.h"
#include "mgl_pso_build_ops.h"
#include "mgl_render_api_binding.h"

#include <math.h>
#include <string.h>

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

static int mglSamplerHasCustomBorderColor(const TextureParameter *p)
{
    if (!p)
        return 0;
    if (p->wrap_s != GL_CLAMP_TO_BORDER &&
        p->wrap_t != GL_CLAMP_TO_BORDER &&
        p->wrap_r != GL_CLAMP_TO_BORDER)
        return 0;
    const float r = p->border_color[0];
    const float g = p->border_color[1];
    const float b = p->border_color[2];
    const float a = p->border_color[3];
    if (r == 0.0f && g == 0.0f && b == 0.0f && a == 0.0f)
        return 0;
    if (r == 0.0f && g == 0.0f && b == 0.0f && a == 1.0f)
        return 0;
    if (r == 1.0f && g == 1.0f && b == 1.0f && a == 1.0f)
        return 0;
    return 1;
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
        if (p && (p->reduction_mode == GL_MIN || p->reduction_mode == GL_MAX ||
                  mglSamplerHasCustomBorderColor(p)))
            return 1;
        if (!smp) {
            int t;
            for (t = 0; t < _MAX_TEXTURE_TYPES; t++) {
                Texture *cand =
                    ctx->state.texture_units[unit].textures[t];
                if (cand && (cand->params.reduction_mode == GL_MIN ||
                             cand->params.reduction_mode == GL_MAX ||
                             mglSamplerHasCustomBorderColor(&cand->params)))
                    return 1;
            }
        }
    }
    return 0;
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
