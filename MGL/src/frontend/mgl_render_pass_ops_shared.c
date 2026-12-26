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
#include "mgl_render_api_texture.h"
#include "mgl_pixel_format.h"
#include "pixel_utils.h"

#include <math.h>
#include <string.h>

static int mglBorderInternalFormatIsSnorm(GLenum fmt)
{
    switch (fmt) {
        case GL_R8_SNORM:
        case GL_RG8_SNORM:
        case GL_RGB8_SNORM:
        case GL_RGBA8_SNORM:
        case GL_R16_SNORM:
        case GL_RG16_SNORM:
        case GL_RGB16_SNORM:
        case GL_RGBA16_SNORM:
            return 1;
        default:
            return 0;
    }
}

static float mglApplyBorderSwizzleComp(GLenum swz, const float masked[4], int def_idx)
{
    switch (swz) {
        case GL_RED:   return masked[0];
        case GL_GREEN: return masked[1];
        case GL_BLUE:  return masked[2];
        case GL_ALPHA: return masked[3];
        case GL_ZERO:  return 0.0f;
        case GL_ONE:   return 1.0f;
        default:       return masked[def_idx];
    }
}

static void mglFillEffectiveFloatBorder(const Texture *tex,
                                        const TextureParameter *p,
                                        float out_bc[4],
                                        uint32_t *out_custom_flag)
{
    if (!tex || !p ||
        !mglTextureSamplingComplete(tex, p->min_filter, p->mag_filter)) {
        out_bc[0] = 0.0f;
        out_bc[1] = 0.0f;
        out_bc[2] = 0.0f;
        out_bc[3] = 1.0f;
        *out_custom_flag = 0u;
        return;
    }
    float masked[4] = {
        p->border_color[0],
        p->border_color[1],
        p->border_color[2],
        p->border_color[3],
    };
    const GLenum ifmt = (GLenum)tex->internalformat;
    if (ifmt != 0u) {
        const int is_snorm = mglBorderInternalFormatIsSnorm(ifmt);
        const int is_float = mglInternalFormatIsFloat(ifmt) ? 1 : 0;
        const int is_int = mglInternalFormatIsInteger((GLint)ifmt) ? 1 : 0;
        if (is_snorm) {
            for (int c = 0; c < 4; c++) {
                if (masked[c] < -1.0f) masked[c] = -1.0f;
                else if (masked[c] > 1.0f) masked[c] = 1.0f;
            }
        } else if (!is_float && !is_int) {
            for (int c = 0; c < 4; c++) {
                if (masked[c] < 0.0f) masked[c] = 0.0f;
                else if (masked[c] > 1.0f) masked[c] = 1.0f;
            }
        }
        const uint32_t comps = mglRenderStoredColorComponents((uint32_t)ifmt);
        if (comps == 1u) {
            masked[1] = 0.0f;
            masked[2] = 0.0f;
            masked[3] = 1.0f;
        } else if (comps == 2u) {
            masked[2] = 0.0f;
            masked[3] = 1.0f;
        } else if (comps == 3u) {
            masked[3] = 1.0f;
        }
    }
    out_bc[0] = mglApplyBorderSwizzleComp(tex->params.swizzle_r, masked, 0);
    out_bc[1] = mglApplyBorderSwizzleComp(tex->params.swizzle_g, masked, 1);
    out_bc[2] = mglApplyBorderSwizzleComp(tex->params.swizzle_b, masked, 2);
    out_bc[3] = mglApplyBorderSwizzleComp(tex->params.swizzle_a, masked, 3);
    const int is_clamp_border =
        (p->wrap_s == GL_CLAMP_TO_BORDER ||
         p->wrap_t == GL_CLAMP_TO_BORDER ||
         p->wrap_r == GL_CLAMP_TO_BORDER);
    const int is_native_border =
        ((out_bc[0] == 0.0f && out_bc[1] == 0.0f && out_bc[2] == 0.0f &&
          (out_bc[3] == 0.0f || out_bc[3] == 1.0f)) ||
         (out_bc[0] == 1.0f && out_bc[1] == 1.0f && out_bc[2] == 1.0f &&
          out_bc[3] == 1.0f));
    *out_custom_flag = (is_clamp_border && !is_native_border)
        ? MGL_SAMPLER_WRAP_FLAG_CUSTOM_BORDER
        : 0u;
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
    if (!ctx || !prog || stage < 0 || stage >= _MAX_SHADER_TYPES)
        return 0;
    const int res_types[2] = { _SAMPLED_IMAGE_RES, _SEPARATE_SAMPLERS_RES };
    for (int rt = 0; rt < 2; rt++) {
        const MGLShaderResourceList *rlist =
            &prog->shader_resources_list[stage][res_types[rt]];
        if (!rlist->list || rlist->count == 0u)
            continue;
        const int is_sampled_img = (res_types[rt] == _SAMPLED_IMAGE_RES);
        for (GLuint ri = 0u; ri < rlist->count; ri++) {
            const MGLShaderResource *res = &rlist->list[ri];
            const GLint elems = (res->gl_array_size > 1) ? res->gl_array_size : 1;
            const uint32_t base_unit = (res->sampler_unit >= 0)
                ? (uint32_t)res->sampler_unit : (uint32_t)res->gl_binding;
            const int target_index =
                is_sampled_img ? mglSamplerWrapTargetIndex(res) : -1;
            for (GLint el = 0; el < elems; el++) {
                const uint32_t mslot = (uint32_t)res->binding + (uint32_t)el;
                const uint32_t u =
                    (mslot < TEXTURE_UNITS &&
                     prog->sampler_units_explicit_by_stage[stage][mslot])
                        ? (uint32_t)prog->sampler_units_by_stage[stage][mslot]
                        : (base_unit + (uint32_t)el);
                if (u >= TEXTURE_UNITS)
                    continue;
                Sampler *smp = ctx->state.texture_samplers[u];
                if (smp) {
                    if (smp->params.reduction_mode == GL_MIN ||
                        smp->params.reduction_mode == GL_MAX ||
                        mglSamplerHasCustomBorderColor(&smp->params))
                        return 1;
                    continue;
                }
                if (is_sampled_img) {
                    Texture *tex = NULL;
                    if (target_index >= 0 && target_index < _MAX_TEXTURE_TYPES) {
                        tex = ctx->state.texture_units[u].textures[target_index];
                    }
                    if (!tex) {
                        tex = ctx->state.active_textures[u];
                    }
                    if (tex && (tex->params.reduction_mode == GL_MIN ||
                                tex->params.reduction_mode == GL_MAX ||
                                mglSamplerHasCustomBorderColor(&tex->params)))
                        return 1;
                }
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
                if (target_index >= 0 && target_index < _MAX_TEXTURE_TYPES) {
                    tex = ctx->state.texture_units[unit]
                              .textures[target_index];
                } else {
                    tex = ctx->state.active_textures[unit];
                }
                const TextureParameter *p =
                    smp ? &smp->params : (tex ? &tex->params : NULL);
                if (!p)
                    continue;
                slots[slot].wrap_s = (int32_t)p->wrap_s;
                slots[slot].wrap_t = (int32_t)p->wrap_t;
                slots[slot].wrap_r = (int32_t)p->wrap_r;
                uint32_t custom_flag = 0u;
                float eff_bc[4];
                mglFillEffectiveFloatBorder(tex, p, eff_bc, &custom_flag);
                slots[slot].reduction_mode =
                    (p->reduction_mode == GL_MIN ? 1u
                     : p->reduction_mode == GL_MAX ? 2u : 0u) | custom_flag;
                slots[slot].filters = ((uint32_t)p->min_filter & 0xffffu) |
                                      ((uint32_t)p->mag_filter << 16);
                memcpy(slots[slot].border_float, eff_bc,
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
        uint32_t custom_flag = 0u;
        float eff_bc[4];
        mglFillEffectiveFloatBorder(tex, p, eff_bc, &custom_flag);
        slots[i].reduction_mode =
            (p->reduction_mode == GL_MIN ? 1u
             : p->reduction_mode == GL_MAX ? 2u : 0u) | custom_flag;
        slots[i].filters = ((uint32_t)p->min_filter & 0xffffu) |
                           ((uint32_t)p->mag_filter << 16);
        for (c = 0; c < 4; c++) {
            memcpy(&slots[i].border_float[c], &eff_bc[c],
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
