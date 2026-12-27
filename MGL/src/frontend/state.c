/*
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * state.c
 * MGL
 *
 */

#include <stdlib.h>

#include "mgl_shader_abi.h"  /* mglAdvancedBlendEquationIndex */
#include "mgl.h"
#include "glm_context.h"
#include "mgl_safety.h"
#include "glm_limits.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_program.h"
#include "mgl_program_reflection.h"
#include "mgl_render_api_engine.h"
#include "mgl_texture_sampler.h"
#include "mgl_texture_compat.h"
#include "mgl_texture_plan.h"
#include "mgl_binding_policy.h"
#include "mgl_pixel_format.h"
#include "mgl_render_values.h"
#include "mgl_ports_present.h"
#include "mgl_pso_format_class.h"
#include "mgl_vertex_format.h"
#include "mgl_renderer_backend.h"
#include "mgl_sparse_residency.h"
#include "mgl_buffer_plan.h"
#include "mgl_buffer_slots.h"
#include "mgl_env_flags.h"

void mglFillSamplerWrapTable(GLMContext ctx, Program *prog, int stage,
                             MGLSamplerWrapSlot *slots);
int mglProgramBoundSamplersNeedReduction(GLMContext ctx, Program *prog,
                                         int stage);
#include "../frontend/fe_state.h"
#include "../frontend/fe_validate.h"
#include "recorder.h"

/* The sampler type selects the texture target on the unit. active_textures
 * is whichever target was bound last, so a 2D bind must not hide the
 * multisample texture an isampler2DMS still samples. */
/* Emulated multisample storage is a 2D array with a fixed stride of 8
 * planes per GL layer. The framebuffer block's layer is the Metal slice. */
static uint32_t mglStateAttachmentSlice(const Texture *tex, GLenum textarget,
                                        uint32_t layer)
{
    if (textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X &&
        textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) {
        return (uint32_t)(textarget - GL_TEXTURE_CUBE_MAP_POSITIVE_X);
    }
    const uint32_t target = (textarget == GL_RENDERBUFFER || textarget == 0u)
        ? (tex ? tex->target : textarget)
        : textarget;
    if (mglTextureTargetIsMultisample(target) ||
        (tex && mglTextureTargetIsMultisample(tex->target))) {
        return layer * MGL_TEXTURE_MS_PLANE_STRIDE;
    }
    return layer;
}

static int mglStateSamplerTargetIndex(const MGLShaderResource *resource)
{
    if (!resource) return -1;
    switch ((MGLImageDimension)resource->image_dim) {
        case MGL_IMAGE_DIM_1D:
            return resource->image_arrayed ? _TEXTURE_1D_ARRAY : _TEXTURE_1D;
        case MGL_IMAGE_DIM_2D:
            if (resource->image_multisampled) {
                return resource->image_arrayed
                    ? _TEXTURE_2D_MULTISAMPLE_ARRAY
                    : _TEXTURE_2D_MULTISAMPLE;
            }
            return resource->image_arrayed ? _TEXTURE_2D_ARRAY : _TEXTURE_2D;
        case MGL_IMAGE_DIM_3D:
            return _TEXTURE_3D;
        case MGL_IMAGE_DIM_CUBE:
            return resource->image_arrayed
                ? _TEXTURE_CUBE_MAP_ARRAY
                : _TEXTURE_CUBE_MAP;
        case MGL_IMAGE_DIM_RECT:
            return _TEXTURE_RECTANGLE;
        case MGL_IMAGE_DIM_BUFFER:
            return _TEXTURE_BUFFER_TARGET;
        default:
            return -1;
    }
}

static uint32_t mglStateIncompleteSampleResource(GLMContext ctx,
                                                 uint32_t expected_type,
                                                 uint32_t data_kind)
{
    static uint32_t ids[10][5];
    static uint32_t cached_epoch = 0u;
    if (!ctx || !ctx->platform_renderer_shell) return 0u;
    const uint32_t epoch = mglRenderRuntimeEpoch();
    if (epoch != cached_epoch) {
        memset(ids, 0, sizeof(ids));
        cached_epoch = epoch;
    }
    if (expected_type >= 10u) expected_type = MGLTextureType2D;
    if (data_kind >= 5u) data_kind = MGLTextureDataKindFloat;
    uint32_t *slot = &ids[expected_type][data_kind];
    if (*slot != 0u) return *slot;
    /* §11.1.3.5: an incomplete texture samples as (0,0,0,1) matching the
     * shader's expected Metal texture type and component data kind. The
     * fallback cache requires the renderer lease. */
    MGLRendererBackendLease lease = {NULL, 0};
    const int began = mglRendererBackendBeginContext(ctx, &lease);
    void *mtl = mglSampledFallbackTextureForExpectedType(
        ctx->platform_renderer_shell, expected_type, data_kind);
    if (began == 0) mglRendererBackendEnd(&lease);
    if (!mtl) return 0u;
    *slot = mglRenderRegisterResource(MGL_RENDER_RES_TEXTURE, mtl, 0u, false);
    return *slot;
}

static uint32_t mglStateFallbackSamplerResource(GLMContext ctx)
{
    static uint32_t sampler_id = 0u;
    static uint32_t cached_epoch = 0u;
    if (!ctx || !ctx->platform_renderer_shell) return 0u;
    const uint32_t epoch = mglRenderRuntimeEpoch();
    if (epoch != cached_epoch) {
        sampler_id = 0u;
        cached_epoch = epoch;
    }
    if (sampler_id != 0u) return sampler_id;
    MGLRendererBackendLease lease = {NULL, 0};
    const int began = mglRendererBackendBeginContext(ctx, &lease);
    void *smp = mglTextureFallbackSamplerState(ctx->platform_renderer_shell);
    if (began == 0) mglRendererBackendEnd(&lease);
    if (!smp) return 0u;
    sampler_id = mglRenderRegisterResource(MGL_RENDER_RES_SAMPLER, smp, 0u, false);
    return sampler_id;
}

static void mglStateDrainBeforeTextureUpload(GLMContext ctx)
{
    if (!ctx || !ctx->fe_recorder)
        return;
    /* Prior packets still name this texture. Finish them before a CPU
     * upload replaces its bytes. */
    mglRecorderFlush(ctx->fe_recorder);
    mglRenderDrain();
}

static void mglStateSyncVertexBufferForCpuRead(GLMContext ctx, Buffer *vbuf)
{
    if (!ctx || !vbuf) return;
    const bool shadow_authoritative =
        vbuf->data.buffer_data != 0 && vbuf->size > 0 &&
        (vbuf->cpu_shadow_pending ||
         (!vbuf->gpu_write_target && mglRenderBufferOwnsCPUStorage(vbuf) == 0));
    if (!shadow_authoritative &&
        (vbuf->pending_blit_write ||
         (vbuf->gpu_write_target && !vbuf->cpu_shadow_pending))) {
        if (ctx->fe_recorder) {
            mglRecorderFlush(ctx->fe_recorder);
        }
        mglRenderDrain();
        vbuf->pending_blit_write = 0u;
    }
}

static bool mglStateTextureNeedsStorageDrain(Texture *tex)
{
    const uint32_t storage_dirty =
        DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_ACCESS;
    void *mtl = mglRenderTextureHandle(tex);
    if (!mtl || (tex->dirty_bits & storage_dirty) != 0u ||
        tex->view_root != NULL || tex->view_count > 0u) {
        return true;
    }
    const bool needs_pfv =
        tex->needs_pixel_format_view || tex->params.swizzled ||
        (tex->params.depth_stencil_mode == GL_STENCIL_INDEX);
    if (!tex->is_render_target && !tex->needs_shader_write && !needs_pfv) {
        return false;
    }
    MGLRenderTextureInfo info;
    memset(&info, 0, sizeof(info));
    if (mglRenderGetTextureInfo(mtl, &info) != 0) {
        return true;
    }
    uint64_t req_usage = 0ull;
    if (tex->is_render_target) req_usage |= (1ull << 2) | (1ull << 0);
    if (tex->needs_shader_write) req_usage |= (1ull << 1);
    if (needs_pfv) req_usage |= (1ull << 4);
    if ((info.usage & req_usage) != req_usage) {
        return true;
    }
    if (tex->is_render_target && tex->target != GL_RENDERBUFFER && tex->samples <= 1u) {
        uint64_t req_mips =
            (tex->num_levels > 1u)
                ? (uint64_t)tex->num_levels
                : ((tex->mipmap_levels > 1u) ? (uint64_t)tex->mipmap_levels : 1u);
        if (req_mips > 1u && info.width > 0u) {
            uint64_t max_dim = info.width;
            if (info.texture_type != MGLTextureType1D &&
                info.texture_type != MGLTextureType1DArray &&
                info.height > max_dim) {
                max_dim = info.height;
            }
            if (info.texture_type == MGLTextureType3D &&
                info.depth > max_dim) {
                max_dim = info.depth;
            }
            uint64_t max_valid_mips = 1u;
            while (max_dim > 1u) {
                max_dim >>= 1u;
                max_valid_mips++;
            }
            if (req_mips > max_valid_mips) {
                req_mips = max_valid_mips;
            }
        }
        if (req_mips > info.mipmap_level_count ||
            (tex->num_levels > 1u && req_mips < info.mipmap_level_count)) {
            return true;
        }
    }
    return false;
}

static uint32_t mglStateEnsureTextureResourceId(GLMContext ctx, Texture *tex)
{
    if (!tex) return 0u;
    const uint32_t dirty_mask = DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA |
                                DIRTY_TEXTURE_ACCESS | DIRTY_TEXTURE_PARAM;
    uint32_t rid = mglRenderTextureResourceId(tex);
    const bool root_dirty =
        (tex->view_root && !tex->view_root->view_root_deleted &&
         ((tex->view_root->dirty_bits & dirty_mask) != 0u ||
          mglRenderTextureResourceId(tex->view_root) == 0u));
    bool tbo_buf_dirty = false;
    if (tex->target == GL_TEXTURE_BUFFER && tex->texture_buffer != NULL) {
        Buffer *sb = tex->texture_buffer;
        void *bound_src = mglRenderTextureTboSourceMtl(tex);
        if ((sb->data.dirty_bits & (DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR)) != 0u) {
            tbo_buf_dirty = true;
        } else if (bound_src != NULL) {
            if (mglRenderBufferHandle(sb) != bound_src) {
                tbo_buf_dirty = true;
            }
        } else if (rid != 0u &&
                   sb->content_version != mglRenderTextureTboSourceVersion(tex)) {
            tbo_buf_dirty = true;
        }
    }
    if (rid == 0u || (tex->dirty_bits & dirty_mask) != 0u || root_dirty || tbo_buf_dirty) {
        /* Pure sampler/view parameter updates (glTexParameteri filter/wrap/lod)
         * publish distinct immutable v2 sampler/view resource IDs without
         * mutating the backing MTLTexture, so they must not flush/drain the
         * active Command Buffer mid-frame. */
        if (tex->target == GL_TEXTURE_BUFFER) {
            if (tex->texture_buffer != NULL &&
                (tex->texture_buffer->pending_blit_write ||
                 (tex->texture_buffer->gpu_write_target &&
                  mglInternalFormatNeedsWideChannelExpansion((uint32_t)tex->internalformat)))) {
                mglStateDrainBeforeTextureUpload(ctx);
                tex->texture_buffer->pending_blit_write = 0u;
            }
        } else if (rid == 0u || root_dirty || mglStateTextureNeedsStorageDrain(tex)) {
            mglStateDrainBeforeTextureUpload(ctx);
        }
        mglRendererBindTexture(ctx, tex);
        rid = mglRenderTextureResourceId(tex);
    }
    return rid;
}

/* FBO attachments must exist as Metal render targets before a packet is
 * recorded. A texture created by glTexImage has no render-target usage, so
 * promote it here before a later pass stores into it. */
static void mglStateMarkAttachmentRenderable(Texture *tex)
{
    if (!tex || tex->is_render_target)
        return;
    tex->is_render_target = true;
    tex->dirty_bits |= DIRTY_TEXTURE_PARAM;
}

static void mglStateFeErrorSink(void *user, uint32_t gl_error, const char *func)
{
    mglDispatchError((GLMContext)user, func, (GLenum)gl_error);
}

static uint32_t mglCapFeBlockMask(GLenum cap)
{
    switch (cap) {
        case GL_CULL_FACE:
        case GL_POLYGON_OFFSET_POINT:
        case GL_POLYGON_OFFSET_LINE:
        case GL_POLYGON_OFFSET_FILL:
        case GL_DEPTH_CLAMP:
        case GL_RASTERIZER_DISCARD:
            return 1u << MGL_BLK_RASTER;
        case GL_DEPTH_TEST:
        case GL_STENCIL_TEST:
            return 1u << MGL_BLK_DEPTH_STENCIL;
        case GL_BLEND:
        case GL_COLOR_LOGIC_OP:
        case GL_SAMPLE_ALPHA_TO_COVERAGE:
        case GL_SAMPLE_ALPHA_TO_ONE:
            return 1u << MGL_BLK_BLEND;
        case GL_SCISSOR_TEST:
            return 1u << MGL_BLK_VIEWPORT;
        case GL_FRAMEBUFFER_SRGB:
            return (1u << MGL_BLK_MISC) | (1u << MGL_BLK_FRAMEBUFFER);
        case GL_PRIMITIVE_RESTART:
        case GL_PRIMITIVE_RESTART_FIXED_INDEX:
        case GL_PROGRAM_POINT_SIZE:
        case GL_SAMPLE_SHADING:
        case GL_SAMPLE_MASK:
            return 1u << MGL_BLK_MISC;
        default:
            return 0u;
    }
}

static inline void mglFeCommitBlockIfChanged(MGLFrontendState *fe,
                                             MGLBlockKind kind,
                                             void *dst,
                                             const void *src,
                                             size_t size)
{
    if (fe->current_sv.blk[kind] == MGL_BLOCK_ID_INVALID ||
        memcmp((const uint8_t *)dst + sizeof(uint64_t),
               (const uint8_t *)src + sizeof(uint64_t),
               size - sizeof(uint64_t)) != 0) {
        memcpy((uint8_t *)dst + sizeof(uint64_t),
               (const uint8_t *)src + sizeof(uint64_t),
               size - sizeof(uint64_t));
        mglFeStateMarkDirty(fe, kind);
    }
}

static uint8_t mglStateFboHasEmulMS(const Framebuffer *fbo)
{
    if (!fbo) return 0u;
    for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; i++) {
        if (((fbo->color_attachment_bitfield >> i) & 1u) == 0u) continue;
        const FBOAttachment *att = &fbo->color_attachments[i];
        Texture *t = (att->textarget == GL_RENDERBUFFER)
            ? (att->buf.rbo ? att->buf.rbo->tex : NULL)
            : att->buf.tex;
        if (t && (t->samples > 1 ||
                  t->target == GL_TEXTURE_2D_MULTISAMPLE ||
                  t->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY)) {
            return 1u;
        }
    }
    return 0u;
}

static uint8_t mglFboEligibleForFp16ColorOut(const Framebuffer *fbo)
{
    if (!mglEnvFlagIsEnabled(MGL_ENV_ALLOW_FP16)) {
        return 0u;
    }
    if (!fbo) {
        const uint32_t pf = mglRenderGetDefaultFramebufferColorPixelFormat();
        switch (pf) {
        case 0u:
        case 70u /* MTLPixelFormatRGBA8Unorm */:
        case 71u /* MTLPixelFormatRGBA8Unorm_sRGB */:
        case 80u /* MTLPixelFormatBGRA8Unorm */:
        case 81u /* MTLPixelFormatBGRA8Unorm_sRGB */:
            return 1u;
        default:
            return 0u;
        }
    }
    uint32_t attached_count = 0u;
    for (uint32_t slot = 0u; slot < MGL_ABI_MAX_COLOR_ATTACHMENTS; slot++) {
        const GLenum db = fbo->draw_buffers[slot];
        if (db < GL_COLOR_ATTACHMENT0 ||
            db >= GL_COLOR_ATTACHMENT0 + MGL_ABI_MAX_COLOR_ATTACHMENTS) {
            continue;
        }
        const uint32_t att_idx = (uint32_t)(db - GL_COLOR_ATTACHMENT0);
        if (((fbo->color_attachment_bitfield >> att_idx) & 1u) == 0u) {
            continue;
        }
        const FBOAttachment *att = &fbo->color_attachments[att_idx];
        Texture *t = (att->textarget == GL_RENDERBUFFER)
            ? (att->buf.rbo ? att->buf.rbo->tex : NULL)
            : att->buf.tex;
        if (!t) {
            continue;
        }
        switch ((GLenum)t->internalformat) {
        case GL_RGBA8:
        case GL_RGBA:
        case GL_RGB8:
        case GL_RGB:
        case GL_BGRA:
        case GL_SRGB8_ALPHA8:
        case GL_SRGB8:
        case GL_R8:
        case GL_RG8:
        case GL_RGBA8_SNORM:
        case GL_RGB8_SNORM:
        case GL_RG8_SNORM:
        case GL_R8_SNORM:
            attached_count++;
            break;
        default:
            return 0u;
        }
    }
    return attached_count > 0u ? 1u : 0u;
}

static uint32_t mglLogicOpClassForGLInternalFormat(GLenum fmt, int srgb_enabled)
{
    switch (fmt) {
    case GL_RGBA8:
    case GL_RGB8:
    case GL_RG8:
    case GL_R8:
    case GL_RGBA:
    case GL_RGB:
    case GL_RG:
    case GL_RED:
    case GL_BGRA:
        return MGL_LOGIC_OP_RT_UNORM8;
    case GL_SRGB8_ALPHA8:
    case GL_SRGB8:
    case GL_SRGB:
    case GL_SRGB_ALPHA:
        return srgb_enabled ? MGL_LOGIC_OP_RT_PASSTHROUGH : MGL_LOGIC_OP_RT_UNORM8;
    case GL_RGBA16:
    case GL_RGB16:
    case GL_RG16:
    case GL_R16:
        return MGL_LOGIC_OP_RT_UNORM16;
    case GL_RGB10_A2:
        return MGL_LOGIC_OP_RT_UNORM10_10_10_2;
    case GL_RGB565:
        return MGL_LOGIC_OP_RT_UNORM5_6_5;
    case GL_RGB5_A1:
        return MGL_LOGIC_OP_RT_UNORM5_5_5_1;
    case GL_RGBA4:
        return MGL_LOGIC_OP_RT_UNORM4_4_4_4;
    case GL_RGBA8UI:
    case GL_RGB8UI:
    case GL_RG8UI:
    case GL_R8UI:
        return MGL_LOGIC_OP_RT_UINT8;
    case GL_RGBA16UI:
    case GL_RGB16UI:
    case GL_RG16UI:
    case GL_R16UI:
        return MGL_LOGIC_OP_RT_UINT16;
    case GL_RGBA32UI:
    case GL_RGB32UI:
    case GL_RG32UI:
    case GL_R32UI:
        return MGL_LOGIC_OP_RT_UINT32;
    case GL_RGBA8I:
    case GL_RGB8I:
    case GL_RG8I:
    case GL_R8I:
        return MGL_LOGIC_OP_RT_SINT8;
    case GL_RGBA16I:
    case GL_RGB16I:
    case GL_RG16I:
    case GL_R16I:
        return MGL_LOGIC_OP_RT_SINT16;
    case GL_RGBA32I:
    case GL_RGB32I:
    case GL_RG32I:
    case GL_R32I:
        return MGL_LOGIC_OP_RT_SINT32;
    default:
        return MGL_LOGIC_OP_RT_PASSTHROUGH;
    }
}

static uint32_t mglLogicOpClassForDefaultFBO(int srgb_enabled)
{
    const uint32_t pf = mglRenderGetDefaultFramebufferColorPixelFormat();
    switch (pf) {
    case 80u /* MTLPixelFormatBGRA8Unorm */:
    case 70u /* MTLPixelFormatRGBA8Unorm */:
    case 0u:
        return MGL_LOGIC_OP_RT_UNORM8;
    case 81u /* MTLPixelFormatBGRA8Unorm_sRGB */:
    case 71u /* MTLPixelFormatRGBA8Unorm_sRGB */:
        return srgb_enabled ? MGL_LOGIC_OP_RT_PASSTHROUGH : MGL_LOGIC_OP_RT_UNORM8;
    case 90u /* MTLPixelFormatRGB10A2Unorm */:
    case 94u /* MTLPixelFormatBGR10A2Unorm */:
        return MGL_LOGIC_OP_RT_UNORM10_10_10_2;
    case 92u /* MTLPixelFormatRG11B10Float */:
    case 115u /* MTLPixelFormatRGBA16Float */:
    case 125u /* MTLPixelFormatRGBA32Float */:
        return MGL_LOGIC_OP_RT_PASSTHROUGH;
    default:
        return MGL_LOGIC_OP_RT_UNORM8;
    }
}

static uint64_t mglComputeLogicOpKey(GLMContext ctx, int no_frag_depth, int emul_a2c)
{
    if (!ctx || !(ctx->caps).color_logic_op) return 0ull;
    const GLenum mode = (ctx->state.var).logic_op_mode;
    if (mode < GL_CLEAR || mode > GL_SET) return 0ull;
    const uint32_t op = (uint32_t)(mode - GL_CLEAR);
    const int srgb_on = (ctx->caps).framebuffer_srgb ? 1 : 0;
    uint32_t classes[MGL_LOGIC_OP_MAX_TARGETS];
    memset(classes, 0, sizeof(classes));
    int any_active = 0;
    Framebuffer *fbo = (ctx->state.framebuffer);
    if (!fbo) {
        const uint32_t cls = mglLogicOpClassForDefaultFBO(srgb_on);
        classes[0] = cls;
        if (cls != MGL_LOGIC_OP_RT_PASSTHROUGH) any_active = 1;
    } else {
        for (uint32_t slot = 0u; slot < MGL_LOGIC_OP_MAX_TARGETS; slot++) {
            const GLenum db = fbo->draw_buffers[slot];
            if (db < GL_COLOR_ATTACHMENT0 ||
                db >= GL_COLOR_ATTACHMENT0 + MGL_ABI_MAX_COLOR_ATTACHMENTS) {
                continue;
            }
            const uint32_t att_idx = (uint32_t)(db - GL_COLOR_ATTACHMENT0);
            if (((fbo->color_attachment_bitfield >> att_idx) & 1u) == 0u) {
                continue;
            }
            const FBOAttachment *att = &fbo->color_attachments[att_idx];
            Texture *t = (att->textarget == GL_RENDERBUFFER)
                ? (att->buf.rbo ? att->buf.rbo->tex : NULL)
                : att->buf.tex;
            if (!t) continue;
            const uint32_t cls = mglLogicOpClassForGLInternalFormat(
                (GLenum)t->internalformat, srgb_on);
            classes[slot] = cls;
            if (cls != MGL_LOGIC_OP_RT_PASSTHROUGH) any_active = 1;
        }
    }
    if (!any_active) return 0ull;
    uint64_t key = mglShaderVariantKeyPackLogicOp(op, classes, MGL_LOGIC_OP_MAX_TARGETS);
    if (no_frag_depth) key |= MGL_LOGIC_OP_KEY_FLAG_NO_FRAG_DEPTH;
    if (emul_a2c) key |= MGL_LOGIC_OP_KEY_FLAG_A2C;
    return key;
}

void mglContextSyncFeBlocks(GLMContext ctx, uint32_t blk_mask)
{
    if (!ctx || !ctx->fe_state || (blk_mask & MGL_ALL_BLOCKS_MASK) == 0u) {
        return;
    }
    MGLFrontendState *fe = ctx->fe_state;
    if (blk_mask & (1u << MGL_BLK_RASTER)) {
        MGLBlockRaster tmp;
        memset(&tmp, 0, sizeof(tmp));
        tmp.cull_mode = ((ctx->state.var).cull_face_mode == GL_FRONT) ? 1u
            : ((ctx->state.var).cull_face_mode == GL_FRONT_AND_BACK ? 3u : 2u);
        tmp.front_face = ((ctx->state.var).front_face == GL_CW) ? 1u : 0u;
        tmp.polygon_mode = ((ctx->state.var).polygon_mode == GL_LINE) ? 1u
            : ((ctx->state.var).polygon_mode == GL_POINT ? 2u : 0u);
        uint32_t rflags = 0u;
        if ((ctx->caps).cull_face) rflags |= 1u << 0;
        if ((ctx->caps).polygon_offset_fill) rflags |= 1u << 1;
        if ((ctx->caps).polygon_offset_line) rflags |= 1u << 2;
        if ((ctx->caps).polygon_offset_point) rflags |= 1u << 3;
        if ((ctx->caps).depth_clamp) rflags |= 1u << 4;
        if ((ctx->caps).rasterizer_discard) rflags |= 1u << 5;
        if ((ctx->state.var).clip_depth_mode == GL_ZERO_TO_ONE) rflags |= 1u << 6;
        if ((ctx->state.var).clip_origin == GL_UPPER_LEFT) rflags |= 1u << 7;
        tmp.flags = rflags;
        tmp.depth_bias_factor = (ctx->state.var).polygon_offset_factor;
        tmp.depth_bias_units = (ctx->state.var).polygon_offset_units;
        tmp.depth_bias_clamp = (ctx->state.var).polygon_offset_clamp;
        mglFeCommitBlockIfChanged(fe, MGL_BLK_RASTER, &fe->raster, &tmp, sizeof(tmp));
    }
    if (blk_mask & (1u << MGL_BLK_DEPTH_STENCIL)) {
        MGLBlockDepthStencil tmp;
        memset(&tmp, 0, sizeof(tmp));
        tmp.depth_test_enable = (ctx->caps).depth_test ? 1u : 0u;
        tmp.depth_write_enable = (ctx->state.var).depth_writemask ? 1u : 0u;
        tmp.depth_func = (uint32_t)(ctx->state.var).depth_func;
        tmp.stencil_test_enable = (ctx->caps).stencil_test ? 1u : 0u;
        tmp.front.compare_func = (uint32_t)(ctx->state.var).stencil_func;
        tmp.front.fail_op = (uint32_t)(ctx->state.var).stencil_fail;
        tmp.front.depth_fail_op = (uint32_t)(ctx->state.var).stencil_pass_depth_fail;
        tmp.front.pass_op = (uint32_t)(ctx->state.var).stencil_pass_depth_pass;
        tmp.front.read_mask = (uint32_t)(ctx->state.var).stencil_value_mask;
        tmp.front.write_mask = (uint32_t)(ctx->state.var).stencil_writemask;
        tmp.front.ref_value = (uint32_t)(ctx->state.var).stencil_ref;
        tmp.back.compare_func = (uint32_t)(ctx->state.var).stencil_back_func;
        tmp.back.fail_op = (uint32_t)(ctx->state.var).stencil_back_fail;
        tmp.back.depth_fail_op = (uint32_t)(ctx->state.var).stencil_back_pass_depth_fail;
        tmp.back.pass_op = (uint32_t)(ctx->state.var).stencil_back_pass_depth_pass;
        tmp.back.read_mask = (uint32_t)(ctx->state.var).stencil_back_value_mask;
        tmp.back.write_mask = (uint32_t)(ctx->state.var).stencil_back_writemask;
        tmp.back.ref_value = (uint32_t)(ctx->state.var).stencil_back_ref;
        mglFeCommitBlockIfChanged(fe, MGL_BLK_DEPTH_STENCIL, &fe->depth_stencil, &tmp, sizeof(tmp));
    }
    {
        Framebuffer *fbo_pre = (ctx->state.framebuffer);
        const uint8_t nd_pre =
            (fbo_pre ? (fbo_pre->depth.texture == 0u)
                     : !glmDefaultFramebufferHasDepth(ctx)) ? 1u : 0u;
        const uint8_t a2c_pre =
            ((ctx->caps).sample_alpha_to_coverage &&
             mglStateFboHasEmulMS(fbo_pre)) ? 1u : 0u;
        const int prog_fs_changed =
            (nd_pre != ctx->fe_synced_prog_no_depth ||
             a2c_pre != ctx->fe_synced_prog_emul_a2c);
        if ((ctx->caps).color_logic_op &&
            ((blk_mask & ((1u << MGL_BLK_FRAMEBUFFER) |
                          (1u << MGL_BLK_MISC) |
                          (1u << MGL_BLK_PROGRAM))) ||
             prog_fs_changed)) {
            blk_mask |= (1u << MGL_BLK_BLEND);
        }
        if ((ctx->caps).blendi[0] && prog_fs_changed &&
            mglAdvancedBlendEquationIndex((ctx->state.var).blend_equation_rgb[0]) >= 0) {
            blk_mask |= (1u << MGL_BLK_BLEND);
        }
    }
    if (blk_mask & (1u << MGL_BLK_BLEND)) {
        MGLBlockBlend tmp;
        memset(&tmp, 0, sizeof(tmp));
        for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; i++) {
            tmp.attachments[i].enable = (ctx->caps).blendi[i] ? 1u : 0u;
            tmp.attachments[i].src_rgb = (uint32_t)(ctx->state.var).blend_src_rgb[i];
            tmp.attachments[i].dst_rgb = (uint32_t)(ctx->state.var).blend_dst_rgb[i];
            tmp.attachments[i].op_rgb = (uint32_t)(ctx->state.var).blend_equation_rgb[i];
            tmp.attachments[i].src_alpha = (uint32_t)(ctx->state.var).blend_src_alpha[i];
            tmp.attachments[i].dst_alpha = (uint32_t)(ctx->state.var).blend_dst_alpha[i];
            tmp.attachments[i].op_alpha = (uint32_t)(ctx->state.var).blend_equation_alpha[i];
            tmp.attachments[i].write_mask = (uint8_t)mglRenderColorWriteMaskFromChannels(
                1,
                (ctx->state.var).color_writemask[i][0] != 0,
                (ctx->state.var).color_writemask[i][1] != 0,
                (ctx->state.var).color_writemask[i][2] != 0,
                (ctx->state.var).color_writemask[i][3] != 0);
        }
        for (int c = 0; c < 4; c++) {
            tmp.blend_color[c] = (ctx->state.var).blend_color[c];
        }
        tmp.logic_op_enable = (ctx->caps).color_logic_op ? 1u : 0u;
        tmp.logic_op_mode = (uint32_t)(ctx->state.var).logic_op_mode;
        Program *blend_fsp = (ctx->state.program);
        if (!blend_fsp && (ctx->state.program_pipeline)) {
            blend_fsp = (ctx->state.program_pipeline)->stage_programs[_FRAGMENT_SHADER];
        }
        Framebuffer *blend_fbo = (ctx->state.framebuffer);
        const uint8_t blend_no_depth =
            (blend_fbo ? (blend_fbo->depth.texture == 0u)
                       : !glmDefaultFramebufferHasDepth(ctx)) ? 1u : 0u;
        const int blend_fs_no_depth =
            (blend_no_depth && blend_fsp &&
             blend_fsp->shader_slots[_FRAGMENT_SHADER] &&
             mglProgramStageUsesBuiltin(blend_fsp, _FRAGMENT_SHADER,
                                        MGL_AIR_BUILTIN_FRAG_DEPTH)) ? 1 : 0;
        const int blend_emul_a2c =
            ((ctx->caps).sample_alpha_to_coverage &&
             mglStateFboHasEmulMS(blend_fbo)) ? 1 : 0;
        int adv_eq = -1;
        if ((ctx->caps).blendi[0]) {
            adv_eq = mglAdvancedBlendEquationIndex((ctx->state.var).blend_equation_rgb[0]);
        }
        tmp.advanced_blend_eq = (adv_eq >= 0) ? (uint32_t)(adv_eq + 1) : 0u;
        if (adv_eq >= 0 && blend_fsp) {
            mglRenderEnsureProgramAdvancedBlendFunction(
                blend_fsp, (uint32_t)adv_eq, blend_fs_no_depth);
        }
        uint32_t aflags = 0u;
        if ((ctx->caps).sample_alpha_to_coverage) aflags |= 1u << 0;
        if ((ctx->caps).sample_alpha_to_one) aflags |= 1u << 1;
        tmp.alpha_to_coverage_and_one = aflags;
        tmp.logic_op_key = mglComputeLogicOpKey(ctx, blend_fs_no_depth, blend_emul_a2c);
        if (tmp.logic_op_key != 0ull && blend_fsp) {
            mglRenderEnsureProgramLogicOpFunction(blend_fsp, tmp.logic_op_key);
        }
        mglFeCommitBlockIfChanged(fe, MGL_BLK_BLEND, &fe->blend, &tmp, sizeof(tmp));
    }
    if (blk_mask & (1u << MGL_BLK_VIEWPORT)) {
        MGLBlockViewport tmp;
        memset(&tmp, 0, sizeof(tmp));
        uint32_t smask = 0u;
        bool multi_vp = (ctx->state.viewport_array_set) != GL_FALSE;
        for (uint32_t i = 0u; i < MGL_ABI_MAX_VIEWPORTS; i++) {
            if ((ctx->caps).scissor_testi[i]) smask |= 1u << i;
            if ((ctx->state.viewport_array_set)) {
                tmp.viewports[i].x = (ctx->state.viewport_array)[i][0];
                tmp.viewports[i].y = (ctx->state.viewport_array)[i][1];
                tmp.viewports[i].width = (ctx->state.viewport_array)[i][2];
                tmp.viewports[i].height = (ctx->state.viewport_array)[i][3];
            } else {
                tmp.viewports[i].x = (double)(ctx->state.viewport)[0];
                tmp.viewports[i].y = (double)(ctx->state.viewport)[1];
                tmp.viewports[i].width = (double)(ctx->state.viewport)[2];
                tmp.viewports[i].height = (double)(ctx->state.viewport)[3];
            }
            tmp.viewports[i].znear = (ctx->state.depth_range_array)[i][0];
            tmp.viewports[i].zfar = (ctx->state.depth_range_array)[i][1];
            int32_t sc_x = (ctx->state.scissor_box_array)[i][0];
            int32_t sc_y = (ctx->state.scissor_box_array)[i][1];
            int32_t sc_w = (ctx->state.scissor_box_array)[i][2];
            int32_t sc_h = (ctx->state.scissor_box_array)[i][3];
            if (sc_x < 0) { sc_w = (sc_w > -sc_x) ? (sc_w + sc_x) : 0; sc_x = 0; }
            if (sc_y < 0) { sc_h = (sc_h > -sc_y) ? (sc_h + sc_y) : 0; sc_y = 0; }
            if (sc_w < 0) sc_w = 0;
            if (sc_h < 0) sc_h = 0;
            tmp.scissors[i].x = (uint32_t)sc_x;
            tmp.scissors[i].y = (uint32_t)sc_y;
            tmp.scissors[i].width = (uint32_t)sc_w;
            tmp.scissors[i].height = (uint32_t)sc_h;
            if (i > 0u && !multi_vp) {
                if (tmp.viewports[i].znear != tmp.viewports[0].znear ||
                    tmp.viewports[i].zfar != tmp.viewports[0].zfar ||
                    tmp.scissors[i].x != tmp.scissors[0].x ||
                    tmp.scissors[i].y != tmp.scissors[0].y ||
                    tmp.scissors[i].width != tmp.scissors[0].width ||
                    tmp.scissors[i].height != tmp.scissors[0].height ||
                    ((ctx->caps).scissor_testi[i] != (ctx->caps).scissor_testi[0])) {
                    multi_vp = true;
                }
            }
        }
        tmp.viewport_count = multi_vp ? MGL_ABI_MAX_VIEWPORTS : 1u;
        tmp.scissor_enable_mask = smask;
        mglFeCommitBlockIfChanged(fe, MGL_BLK_VIEWPORT, &fe->viewport, &tmp, sizeof(tmp));
    }
    if (blk_mask & (1u << MGL_BLK_MISC)) {
        MGLBlockMisc tmp;
        memset(&tmp, 0, sizeof(tmp));
        tmp.primitive_restart_enable = (ctx->caps).primitive_restart ? 1u : 0u;
        tmp.primitive_restart_index = (ctx->state.var).primitive_restart_index;
        tmp.provoking_vertex_first =
            ((ctx->state.var).provoking_vertex == GL_FIRST_VERTEX_CONVENTION) ? 1u : 0u;
        tmp.patch_vertices = (ctx->state.var).patch_vertices;
        tmp.point_size = (ctx->state.var).point_size;
        tmp.line_width = (ctx->state.var).line_width;
        tmp.sample_mask = (ctx->state.var).sample_mask_value;
        uint32_t mflags = 0u;
        if ((ctx->caps).framebuffer_srgb) mflags |= 1u << 0;
        if ((ctx->caps).program_point_size) mflags |= 1u << 1;
        if ((ctx->caps).sample_shading) mflags |= 1u << 2;
        if ((ctx->state.var).point_sprite_coord_origin == GL_LOWER_LEFT) mflags |= 1u << 3;
        if ((ctx->caps).primitive_restart_fixed_index) mflags |= 1u << 4;
        if ((ctx->caps).sample_mask) mflags |= 1u << 5;
        tmp.flags = mflags;
        for (uint32_t pi = 0u; pi < 4u; pi++) {
            tmp.patch_default_outer_level[pi] =
                (ctx->state.var).patch_default_outer_level[pi];
        }
        for (uint32_t pi = 0u; pi < 2u; pi++) {
            tmp.patch_default_inner_level[pi] =
                (ctx->state.var).patch_default_inner_level[pi];
        }
        tmp.min_sample_shading = (ctx->state.var).min_sample_shading;
        tmp.draw_id = (uint32_t)ctx->shader_draw_id;
        mglFeCommitBlockIfChanged(fe, MGL_BLK_MISC, &fe->misc, &tmp, sizeof(tmp));
    }
    if (blk_mask & (1u << MGL_BLK_VERTEX_INPUT)) {
        VertexArray *vao = (ctx->state.vao);
        Program *vprog = (ctx->state.program);
        if (!vprog && (ctx->state.program_pipeline)) {
            vprog = (ctx->state.program_pipeline)->stage_programs[_VERTEX_SHADER];
        }
        const bool vi_can_fast_ebo =
            (vao != NULL &&
             vao == (VertexArray *)ctx->fe_synced_vao &&
             vprog == (Program *)ctx->fe_synced_vi_prog &&
             !ctx->fe_vi_has_generic_attribs &&
             !(ctx->fe_sync_dirty_mask & (1u << MGL_BLK_VERTEX_INPUT)) &&
             !(ctx->state.vertex_layout_dirty) &&
             fe->current_sv.blk[MGL_BLK_VERTEX_INPUT] != MGL_BLOCK_ID_INVALID);
        if (vi_can_fast_ebo) {
            const MGLResourceId new_ebo = vao->element_array.buffer
                ? (MGLResourceId)mglRenderBufferEnsureResourceId(vao->element_array.buffer)
                : MGL_RESOURCE_ID_INVALID;
            if (new_ebo != fe->vertex_input.element_buffer_id) {
                fe->vertex_input.element_buffer_id = new_ebo;
                mglFeStateMarkDirty(fe, MGL_BLK_VERTEX_INPUT);
            }
            uint32_t um = fe->vertex_input.used_binding_mask;
            while (um) {
                const uint32_t bi = (uint32_t)__builtin_ctz(um);
                um &= um - 1u;
                Buffer *vbuf = vao->bindings[bi].buffer;
                if (!vbuf) {
                    uint32_t em = (uint32_t)(vao->enabled_attribs & ((1u << MGL_ABI_MAX_VERTEX_ATTRIBS) - 1u));
                    while (em) {
                        uint32_t ai = (uint32_t)__builtin_ctz(em);
                        em &= em - 1u;
                        if (vao->attrib[ai].buffer_bindingindex == bi && vao->attrib[ai].buffer) {
                            vbuf = vao->attrib[ai].buffer;
                            break;
                        }
                    }
                }
                if (vbuf) {
                    const MGLResourceId nid =
                        (MGLResourceId)mglRenderBufferEnsureResourceId(vbuf);
                    if (nid != fe->vertex_input.bindings[bi].buffer_id) {
                        fe->vertex_input.bindings[bi].buffer_id = nid;
                        mglFeStateMarkDirty(fe, MGL_BLK_VERTEX_INPUT);
                    }
                }
            }
        } else {
            memset(&fe->vertex_input, 0, sizeof(fe->vertex_input));
            bool has_generic = false;
            if (vao) {
                if (vao->element_array.buffer) {
                    fe->vertex_input.element_buffer_id =
                        (MGLResourceId)mglRenderBufferEnsureResourceId(vao->element_array.buffer);
                }
                const uint32_t attrib_mask_limit = (1u << MGL_ABI_MAX_VERTEX_ATTRIBS) - 1u;
                fe->vertex_input.enabled_attrib_mask = (uint32_t)(vao->enabled_attribs & attrib_mask_limit);
                uint32_t used_mask = 0u;
                for (uint32_t i = 0u; i < MGL_ABI_MAX_VERTEX_ATTRIBS; i++) {
                    const VertexAttrib *a = &vao->attrib[i];
                    fe->vertex_input.attribs[i].binding_index = (uint8_t)a->buffer_bindingindex;
                    uint8_t aflags = 0u;
                    if (vao->enabled_attribs & (1u << i)) aflags |= 1u << 0;
                    if (a->normalized) aflags |= 1u << 1;
                    if (a->integer) aflags |= 1u << 2;
                    if (a->size == GL_BGRA) aflags |= 1u << 3;
                    fe->vertex_input.attribs[i].flags = aflags;
                    fe->vertex_input.attribs[i].relative_offset = (uint32_t)a->relativeoffset;
                    fe->vertex_input.attribs[i].gl_type = (uint32_t)a->type;
                    fe->vertex_input.attribs[i].size =
                        (a->size == GL_BGRA) ? 4u : (uint8_t)a->size;
                }
                const VertexAttrib *fallback_attrib[MGL_MAX_VERTEX_ATTRIB_BINDINGS];
                memset(fallback_attrib, 0, sizeof(fallback_attrib));
                {
                    uint32_t em = (uint32_t)(vao->enabled_attribs & attrib_mask_limit);
                    while (em) {
                        uint32_t ai = (uint32_t)__builtin_ctz(em);
                        em &= em - 1u;
                        const VertexAttrib *a = &vao->attrib[ai];
                        uint32_t bi = (uint32_t)a->buffer_bindingindex;
                        if (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS && a->buffer && !fallback_attrib[bi]) {
                            fallback_attrib[bi] = a;
                        }
                    }
                }
                for (uint32_t i = 0u; i < MGL_ABI_MAX_VERTEX_BINDINGS; i++) {
                    const BufferBinding *b = &vao->bindings[i];
                    Buffer *vbuf = b->buffer;
                    uint32_t vstride = (uint32_t)b->stride;
                    uint32_t vdivisor = b->divisor;
                    uint64_t voffset = (uint64_t)b->offset;
                    if (!vbuf && fallback_attrib[i]) {
                        const VertexAttrib *fa = fallback_attrib[i];
                        vbuf = fa->buffer;
                        if (vstride == 0u) vstride = (uint32_t)fa->stride;
                        if (vdivisor == 0u) vdivisor = fa->divisor;
                        if (voffset == 0u) voffset = (uint64_t)fa->binding_offset;
                    }
                    if (vbuf) {
                        fe->vertex_input.bindings[i].buffer_id =
                            (MGLResourceId)mglRenderBufferEnsureResourceId(vbuf);
                        used_mask |= (1u << i);
                    }
                    fe->vertex_input.bindings[i].stride = vstride;
                    fe->vertex_input.bindings[i].divisor = vdivisor;
                    fe->vertex_input.bindings[i].offset = voffset;
                    /* GL 4.6 §10.3.1: glBindVertexBuffer with stride=0 repeats
                     * element 0 for every vertex (glVertexAttribPointer sets a
                     * non-zero tight stride in bindings[i].stride). */
                    if (vbuf && b->buffer != NULL && vstride == 0u) {
                        fe->vertex_input.bindings[i].reserved = 1u;
                    }
                }
                /* Disabled shader inputs take the current generic attribute.
                 * Pack ALL disabled inputs into ONE shared constant binding
                 * (stride=sizeof(gen_packed), reserved=1, per-attrib
                 * relative_offset = loc*16) so 30-attrib shaders never exhaust
                 * Metal vertex buffer slots 16..27 or collide with capture
                 * slots 28..30. Enabled attributes needing CPU format
                 * conversion (GL_DOUBLE, GL_FIXED, int->float, packed
                 * 10_10_10_2 / 10F_11F_11F, BGRA, integer sign) are converted
                 * into per-attrib v2 slices and compacted cleanly with active
                 * bindings. */
                MGLVertexBindingDesc conv_bindings[MGL_ABI_MAX_VERTEX_ATTRIBS];
                memset(conv_bindings, 0, sizeof(conv_bindings));
                uint32_t conv_attrib_mask = 0u;
                if (vprog && vprog->shader_slots[_VERTEX_SHADER]) {
                    const MGLShaderResourceList *ins =
                        &vprog->shader_resources_list[_VERTEX_SHADER][_STAGE_INPUT_RES];
                    if (ins->list) {
                        uint8_t gen_packed[MGL_ABI_MAX_VERTEX_ATTRIBS * 16u];
                        uint32_t gen_type[MGL_ABI_MAX_VERTEX_ATTRIBS] = {0};
                        uint32_t gen_size[MGL_ABI_MAX_VERTEX_ATTRIBS] = {0};
                        int gen_int[MGL_ABI_MAX_VERTEX_ATTRIBS] = {0};
                        uint32_t gen_mask = 0u;
                        for (GLuint ri = 0u; ri < ins->count; ri++) {
                            const MGLShaderResource *res = &ins->list[ri];
                            uint32_t arr_elems = (res->is_array && res->gl_array_size > 0)
                                ? (uint32_t)res->gl_array_size : 1u;
                            uint32_t type_slots = 1u;
                            switch (res->gl_type) {
                                case GL_FLOAT_MAT2:
                                case GL_FLOAT_MAT2x3:
                                case GL_FLOAT_MAT2x4:
                                case GL_DOUBLE_MAT2:
                                case GL_DOUBLE_MAT2x3:
                                case GL_DOUBLE_MAT2x4:
                                    type_slots = 2u; break;
                                case GL_FLOAT_MAT3:
                                case GL_FLOAT_MAT3x2:
                                case GL_FLOAT_MAT3x4:
                                case GL_DOUBLE_MAT3:
                                case GL_DOUBLE_MAT3x2:
                                case GL_DOUBLE_MAT3x4:
                                    type_slots = 3u; break;
                                case GL_FLOAT_MAT4:
                                case GL_FLOAT_MAT4x2:
                                case GL_FLOAT_MAT4x3:
                                case GL_DOUBLE_MAT4:
                                case GL_DOUBLE_MAT4x2:
                                case GL_DOUBLE_MAT4x3:
                                    type_slots = 4u; break;
                                default:
                                    type_slots = 1u; break;
                            }
                            const uint32_t total_slots = arr_elems * type_slots;
                            for (uint32_t si = 0u; si < total_slots; si++) {
                            const uint32_t loc = res->location + si;
                            if (loc >= MGL_ABI_MAX_VERTEX_ATTRIBS) break;
                            if ((vao->enabled_attribs & (1u << loc)) != 0u) {
                                const VertexAttrib *a = &vao->attrib[loc];
                                uint32_t planned_fmt = 0u;
                                int needs_conv = 0, planned_norm = 0, conv_kind = MGL_ATTRIB_CONV_NONE;
                                mglRenderPlanVertexAttribFormat(
                                    (uint32_t)a->type, (uint32_t)a->size,
                                    a->integer ? 1 : 0, a->normalized ? 1 : 0,
                                    0, (uint32_t)res->gl_type,
                                    &planned_fmt, &needs_conv, &planned_norm, &conv_kind);
                                if (needs_conv && conv_kind != MGL_ATTRIB_CONV_NONE) {
                                    const uint32_t bi = (uint32_t)a->buffer_bindingindex;
                                    Buffer *vbuf = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? vao->bindings[bi].buffer : NULL;
                                    uint32_t vstride = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? (uint32_t)vao->bindings[bi].stride : 0u;
                                    uint32_t vdivisor = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? vao->bindings[bi].divisor : 0u;
                                    uint64_t voffset = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? (uint64_t)vao->bindings[bi].offset : 0u;
                                    if (!vbuf && a->buffer) {
                                        vbuf = a->buffer;
                                        if (vstride == 0u) vstride = (uint32_t)a->stride;
                                        if (vdivisor == 0u) vdivisor = a->divisor;
                                        if (voffset == 0u) voffset = (uint64_t)a->binding_offset;
                                    }
                                    const uint32_t sk = mglVertexFormatClassKind(
                                        mglRenderVertexFormatClass(res->gl_type));
                                    const int dst_signed = (sk == 2u) ? 1 : 0;
                                    MGLRenderVertexConversion conv;
                                    if (vbuf &&
                                        mglRenderFillVertexConversionFromAttribKind(
                                            conv_kind, (uint32_t)a->size, (uint32_t)a->type,
                                            planned_norm, dst_signed, &conv) == 0) {
                                        conv.stride = vstride;
                                        conv.binding_offset = (int64_t)voffset;
                                        conv.relative_offset = (int64_t)a->relativeoffset;
                                        uint32_t cres = 0u, coff = 0u, cstride = 0u;
                                        mglStateSyncVertexBufferForCpuRead(ctx, vbuf);
                                        if (mglRenderConvertVertexBufferSlice(
                                                vbuf, &conv, &cres, &coff, &cstride)) {
                                            conv_bindings[loc].buffer_id = (MGLResourceId)cres;
                                            conv_bindings[loc].stride = cstride;
                                            conv_bindings[loc].divisor = vdivisor;
                                            conv_bindings[loc].offset = coff;
                                            conv_bindings[loc].reserved =
                                                (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS &&
                                                 vao->bindings[bi].buffer != NULL &&
                                                 vstride == 0u) ? 1u : 0u;
                                            conv_attrib_mask |= (1u << loc);
                                            if (conv_kind == MGL_ATTRIB_CONV_INTEGER_SIGN) {
                                                fe->vertex_input.attribs[loc].gl_type =
                                                    dst_signed ? (uint32_t)GL_INT : (uint32_t)GL_UNSIGNED_INT;
                                                fe->vertex_input.attribs[loc].size = (uint8_t)a->size;
                                                fe->vertex_input.attribs[loc].relative_offset = 0u;
                                                fe->vertex_input.attribs[loc].flags = (uint8_t)(1u | (1u << 2));
                                            } else {
                                                const uint8_t csize =
                                                    (conv_kind == MGL_ATTRIB_CONV_UINT_10F11F11F) ? 3u
                                                    : ((conv_kind == MGL_ATTRIB_CONV_UINT_1010102 ||
                                                        conv_kind == MGL_ATTRIB_CONV_REV2101010) ? 4u
                                                       : (uint8_t)a->size);
                                                fe->vertex_input.attribs[loc].gl_type = (uint32_t)GL_FLOAT;
                                                fe->vertex_input.attribs[loc].size = csize;
                                                fe->vertex_input.attribs[loc].relative_offset = 0u;
                                                fe->vertex_input.attribs[loc].flags = 1u;
                                            }
                                            has_generic = true;
                                            continue;
                                        }
                                    }
                                }
                                /* Metal requires 4-byte-aligned stride & offset for 4-byte-component
                                 * vertex formats (and 2-byte alignment for 2-byte formats). Repack
                                 * unaligned GL bindings (e.g. stride=62) into an aligned v2 slice. */
                                {
                                    const uint32_t bi = (uint32_t)a->buffer_bindingindex;
                                    Buffer *vbuf = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? vao->bindings[bi].buffer : NULL;
                                    uint32_t vstride = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? (uint32_t)vao->bindings[bi].stride : 0u;
                                    uint32_t vdivisor = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? vao->bindings[bi].divisor : 0u;
                                    uint64_t voffset = (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS)
                                        ? (uint64_t)vao->bindings[bi].offset : 0u;
                                    if (!vbuf && a->buffer) {
                                        vbuf = a->buffer;
                                        if (vstride == 0u) vstride = (uint32_t)a->stride;
                                        if (vdivisor == 0u) vdivisor = a->divisor;
                                        if (voffset == 0u) voffset = (uint64_t)a->binding_offset;
                                    }
                                    const uint32_t comp_sz =
                                        mglRenderVertexAttribComponentSize((uint64_t)a->type);
                                    const uint32_t comps = (a->size == GL_BGRA) ? 4u : (uint32_t)a->size;
                                    const uint32_t elem_bytes =
                                        (a->type == GL_INT_2_10_10_10_REV ||
                                         a->type == GL_UNSIGNED_INT_2_10_10_10_REV ||
                                         a->type == GL_UNSIGNED_INT_10F_11F_11F_REV)
                                            ? 4u : (comps * comp_sz);
                                    const uint32_t req_align =
                                        (comp_sz >= 4u || elem_bytes >= 4u) ? 4u : comp_sz;
                                    if (vbuf && vstride > 0u && req_align >= 2u &&
                                        ((vstride % req_align) != 0u ||
                                         ((uint32_t)a->relativeoffset % req_align) != 0u)) {
                                        uint32_t rres = 0u, roff = 0u, rstride = 0u;
                                        mglStateSyncVertexBufferForCpuRead(ctx, vbuf);
                                        if (mglRenderRepackAlignedVertexSlice(
                                                vbuf, voffset, (uint32_t)a->relativeoffset,
                                                vstride, elem_bytes, &rres, &roff, &rstride)) {
                                            conv_bindings[loc].buffer_id = (MGLResourceId)rres;
                                            conv_bindings[loc].stride = rstride;
                                            conv_bindings[loc].divisor = vdivisor;
                                            conv_bindings[loc].offset = roff;
                                            conv_bindings[loc].reserved = 0u;
                                            conv_attrib_mask |= (1u << loc);
                                            fe->vertex_input.attribs[loc].relative_offset = 0u;
                                            has_generic = true;
                                        }
                                    }
                                }
                                /* Metal strictly requires vertex-descriptor format
                                 * signedness and integer class to match the shader's
                                 * input type, whereas GL 4.6 allows reading e.g.
                                 * GL_UNSIGNED_SHORT into ivec3 (Iris mc_Entity/UV). */
                                const uint32_t shader_kind = mglVertexFormatClassKind(
                                    mglRenderVertexFormatClass(res->gl_type));
                                if (shader_kind == 2u /* signed integer */) {
                                    uint32_t gt = fe->vertex_input.attribs[loc].gl_type;
                                    if (gt == GL_UNSIGNED_BYTE) gt = GL_BYTE;
                                    else if (gt == GL_UNSIGNED_SHORT || gt == GL_HALF_FLOAT) gt = GL_SHORT;
                                    else if (gt == GL_UNSIGNED_INT || gt == GL_FLOAT) gt = GL_INT;
                                    fe->vertex_input.attribs[loc].gl_type = gt;
                                    fe->vertex_input.attribs[loc].flags = (uint8_t)(
                                        (fe->vertex_input.attribs[loc].flags & ~(1u << 1)) |
                                        (1u << 2));
                                } else if (shader_kind == 3u /* unsigned integer */) {
                                    uint32_t gt = fe->vertex_input.attribs[loc].gl_type;
                                    if (gt == GL_BYTE) gt = GL_UNSIGNED_BYTE;
                                    else if (gt == GL_SHORT || gt == GL_HALF_FLOAT) gt = GL_UNSIGNED_SHORT;
                                    else if (gt == GL_INT || gt == GL_FLOAT) gt = GL_UNSIGNED_INT;
                                    fe->vertex_input.attribs[loc].gl_type = gt;
                                    fe->vertex_input.attribs[loc].flags = (uint8_t)(
                                        (fe->vertex_input.attribs[loc].flags & ~(1u << 1)) |
                                        (1u << 2));
                                }
                                continue;
                            }
                            if ((gen_mask & (1u << loc)) == 0u) {
                                const CurrentVertexAttrib *cur =
                                    &(ctx->state.current_vertex_attrib)[loc];
                                uint32_t pack_type = (uint32_t)GL_FLOAT;
                                uint32_t pack_size = 4u;
                                int pack_integer = 0;
                                mglRenderPlanCurrentAttribFromShader(
                                    (uint32_t)res->gl_type, &pack_type, &pack_size,
                                    &pack_integer);
                                memset(gen_packed + loc * 16u, 0, 16u);
                                (void)mglRenderBuildCurrentVertexAttribBytes(
                                    pack_type, pack_size, cur->i, cur->u, cur->f,
                                    gen_packed + loc * 16u);
                                gen_type[loc] = pack_type;
                                gen_size[loc] = pack_size;
                                gen_int[loc] = pack_integer;
                                gen_mask |= (1u << loc);
                            }
                            }
                        }
                        if (gen_mask != 0u) {
                            has_generic = true;
                            /* Pick a binding slot not referenced by any enabled attrib,
                             * or store in conv_bindings for compaction if all 16 are busy. */
                            uint32_t ref_mask = 0u;
                            for (uint32_t ai = 0u; ai < MGL_ABI_MAX_VERTEX_ATTRIBS; ai++) {
                                if ((fe->vertex_input.enabled_attrib_mask & (1u << ai)) != 0u) {
                                    uint32_t bi = fe->vertex_input.attribs[ai].binding_index;
                                    if (bi < MGL_ABI_MAX_VERTEX_BINDINGS)
                                        ref_mask |= (1u << bi);
                                }
                            }
                            uint32_t gen_bidx = MGL_ABI_MAX_VERTEX_BINDINGS;
                            for (uint32_t b = 0u; b < MGL_ABI_MAX_VERTEX_BINDINGS; b++) {
                                if ((ref_mask & (1u << b)) == 0u) {
                                    gen_bidx = b;
                                    break;
                                }
                            }
                            uint32_t res_id = 0u, slice_off = 0u;
                            void *cpu = NULL;
                            if (mglRenderAllocUniformSlice(sizeof(gen_packed), 16u,
                                                             &res_id, &slice_off, &cpu) &&
                                cpu && res_id != 0u) {
                                memcpy(cpu, gen_packed, sizeof(gen_packed));
                                MGLVertexBindingDesc gbd;
                                memset(&gbd, 0, sizeof(gbd));
                                gbd.buffer_id = (MGLResourceId)res_id;
                                gbd.stride = sizeof(gen_packed);
                                gbd.offset = slice_off;
                                gbd.divisor = 0u;
                                gbd.reserved = 1u;
                                if (gen_bidx < MGL_ABI_MAX_VERTEX_BINDINGS) {
                                    fe->vertex_input.bindings[gen_bidx] = gbd;
                                    used_mask |= (1u << gen_bidx);
                                }
                                for (uint32_t loc = 0u; loc < MGL_ABI_MAX_VERTEX_ATTRIBS; loc++) {
                                    if ((gen_mask & (1u << loc)) == 0u) continue;
                                    if (gen_bidx < MGL_ABI_MAX_VERTEX_BINDINGS) {
                                        fe->vertex_input.attribs[loc].binding_index = (uint8_t)gen_bidx;
                                    } else {
                                        conv_bindings[loc] = gbd;
                                        conv_attrib_mask |= (1u << loc);
                                    }
                                    fe->vertex_input.attribs[loc].gl_type = gen_type[loc];
                                    fe->vertex_input.attribs[loc].size = (uint8_t)gen_size[loc];
                                    fe->vertex_input.attribs[loc].relative_offset = loc * 16u;
                                    fe->vertex_input.attribs[loc].flags =
                                        (uint8_t)(1u | (gen_int[loc] ? (1u << 2) : 0u));
                                    fe->vertex_input.enabled_attrib_mask |= (1u << loc);
                                }
                            }
                        }
                    }
                }
                /* If any converted attribute exists OR any active attribute
                 * references a GL binding index >= 12 (which maps to Metal slot
                 * 16+bidx >= 28 and collides with capture/uniform slots 28..30
                 * or overflows >= 16), compact active bindings into consecutive
                 * low indices 0..N-1 and coalesce bindings sharing the same
                 * (buffer_id, stride, divisor, reserved) by folding offset
                 * deltas into attrib.relative_offset. */
                bool need_compact = (conv_attrib_mask != 0u);
                for (uint32_t ai = 0u; !need_compact && ai < MGL_ABI_MAX_VERTEX_ATTRIBS; ai++) {
                    if ((fe->vertex_input.enabled_attrib_mask & (1u << ai)) != 0u &&
                        fe->vertex_input.attribs[ai].binding_index >= 12u) {
                        need_compact = true;
                    }
                }
                if (need_compact) {
                    MGLVertexBindingDesc compact_b[MGL_ABI_MAX_VERTEX_BINDINGS];
                    memset(compact_b, 0, sizeof(compact_b));
                    uint32_t compact_n = 0u;
                    uint32_t new_used = 0u;
                    bool compact_overflow = false;
                    MGLVertexBindingDesc orig_src[MGL_ABI_MAX_VERTEX_ATTRIBS];
                    memset(orig_src, 0, sizeof(orig_src));
                    uint32_t orig_rel[MGL_ABI_MAX_VERTEX_ATTRIBS];
                    memset(orig_rel, 0, sizeof(orig_rel));
                    Buffer *orig_gl_buf[MGL_ABI_MAX_VERTEX_ATTRIBS];
                    memset(orig_gl_buf, 0, sizeof(orig_gl_buf));
                    for (uint32_t ai = 0u; ai < MGL_ABI_MAX_VERTEX_ATTRIBS; ai++) {
                        if ((fe->vertex_input.enabled_attrib_mask & (1u << ai)) == 0u) continue;
                        MGLVertexBindingDesc src_val;
                        const MGLVertexBindingDesc *src = NULL;
                        orig_rel[ai] = fe->vertex_input.attribs[ai].relative_offset;
                        if ((conv_attrib_mask & (1u << ai)) != 0u) {
                            src = &conv_bindings[ai];
                        } else {
                            const uint32_t old_bi = fe->vertex_input.attribs[ai].binding_index;
                            if (old_bi < MGL_ABI_MAX_VERTEX_BINDINGS) {
                                src = &fe->vertex_input.bindings[old_bi];
                                if (old_bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                                    orig_gl_buf[ai] = vao->bindings[old_bi].buffer
                                        ? vao->bindings[old_bi].buffer
                                        : (fallback_attrib[old_bi] ? fallback_attrib[old_bi]->buffer : NULL);
                                }
                            } else if (old_bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                                memset(&src_val, 0, sizeof(src_val));
                                const BufferBinding *b = &vao->bindings[old_bi];
                                Buffer *vbuf = b->buffer;
                                uint32_t vstride = (uint32_t)b->stride;
                                uint32_t vdivisor = b->divisor;
                                uint64_t voffset = (uint64_t)b->offset;
                                if (!vbuf && fallback_attrib[old_bi]) {
                                    const VertexAttrib *fa = fallback_attrib[old_bi];
                                    vbuf = fa->buffer;
                                    if (vstride == 0u) vstride = (uint32_t)fa->stride;
                                    if (vdivisor == 0u) vdivisor = fa->divisor;
                                    if (voffset == 0u) voffset = (uint64_t)fa->binding_offset;
                                }
                                if (vbuf) {
                                    src_val.buffer_id =
                                        (MGLResourceId)mglRenderBufferEnsureResourceId(vbuf);
                                    orig_gl_buf[ai] = vbuf;
                                }
                                src_val.stride = vstride;
                                src_val.divisor = vdivisor;
                                src_val.offset = voffset;
                                if (vbuf && b->buffer != NULL && vstride == 0u) {
                                    src_val.reserved = 1u;
                                }
                                src = &src_val;
                            } else {
                                continue;
                            }
                        }
                        orig_src[ai] = *src;
                        uint32_t mapped = MGL_ABI_MAX_VERTEX_BINDINGS;
                        uint32_t cur_rel = fe->vertex_input.attribs[ai].relative_offset;
                        for (uint32_t ci = 0u; ci < compact_n; ci++) {
                            if (compact_b[ci].buffer_id == src->buffer_id &&
                                compact_b[ci].stride == src->stride &&
                                compact_b[ci].divisor == src->divisor &&
                                compact_b[ci].reserved == src->reserved) {
                                if (compact_b[ci].offset == src->offset) {
                                    mapped = ci;
                                    break;
                                }
                                /* Coalesce bindings into one Metal buffer slot when
                                 * offset delta fits safely in attribute relative_offset. */
                                if (src->offset >= compact_b[ci].offset) {
                                    const uint64_t delta = src->offset - compact_b[ci].offset;
                                    if (delta + cur_rel <= 65535ull) {
                                        fe->vertex_input.attribs[ai].relative_offset =
                                            (uint32_t)(cur_rel + delta);
                                        mapped = ci;
                                        break;
                                    }
                                } else {
                                    const uint64_t delta = compact_b[ci].offset - src->offset;
                                    bool can_shift = true;
                                    for (uint32_t prev = 0u; prev < ai; prev++) {
                                        if ((fe->vertex_input.enabled_attrib_mask & (1u << prev)) == 0u) continue;
                                        if (fe->vertex_input.attribs[prev].binding_index != ci) continue;
                                        if (delta + fe->vertex_input.attribs[prev].relative_offset > 65535ull) {
                                            can_shift = false;
                                            break;
                                        }
                                    }
                                    if (can_shift) {
                                        for (uint32_t prev = 0u; prev < ai; prev++) {
                                            if ((fe->vertex_input.enabled_attrib_mask & (1u << prev)) == 0u) continue;
                                            if (fe->vertex_input.attribs[prev].binding_index == ci) {
                                                fe->vertex_input.attribs[prev].relative_offset += (uint32_t)delta;
                                            }
                                        }
                                        compact_b[ci].offset = src->offset;
                                        mapped = ci;
                                        break;
                                    }
                                }
                            }
                        }
                        if (mapped == MGL_ABI_MAX_VERTEX_BINDINGS) {
                            if (compact_n < MGL_ABI_MAX_VERTEX_BINDINGS) {
                                mapped = compact_n++;
                                compact_b[mapped] = *src;
                            } else {
                                compact_overflow = true;
                            }
                        }
                        if (mapped < MGL_ABI_MAX_VERTEX_BINDINGS) {
                            fe->vertex_input.attribs[ai].binding_index = (uint8_t)mapped;
                            if (compact_b[mapped].buffer_id != 0u)
                                new_used |= (1u << mapped);
                        }
                    }
                    if (compact_overflow || compact_n > 12u) {
                        /* Metal capture slots 0..11 map cleanly to buffer(16..27).
                         * When >12 distinct bindings are active (e.g. 30 GL_DOUBLE
                         * attributes after per-attrib conversion), interleave
                         * groups sharing (divisor, reserved) into single slices. */
                        MGLVertexBindingDesc il_b[MGL_ABI_MAX_VERTEX_BINDINGS];
                        MGLVertexAttribDesc il_attribs[MGL_ABI_MAX_VERTEX_ATTRIBS];
                        memset(il_b, 0, sizeof(il_b));
                        memcpy(il_attribs, fe->vertex_input.attribs,
                               sizeof(il_attribs));
                        uint32_t il_n = 0u;
                        uint32_t il_used = 0u;
                        uint32_t done_mask = 0u;
                        bool il_ok = true;
                        for (uint32_t ai = 0u; ai < MGL_ABI_MAX_VERTEX_ATTRIBS && il_ok; ai++) {
                            if ((fe->vertex_input.enabled_attrib_mask & (1u << ai)) == 0u) continue;
                            if ((done_mask & (1u << ai)) != 0u) continue;
                            if (orig_src[ai].buffer_id == 0u) continue;
                            if (il_n >= 12u) {
                                il_ok = false;
                                break;
                            }
                            const uint32_t gdiv = orig_src[ai].divisor;
                            const uint32_t gres = orig_src[ai].reserved;
                            uint32_t gattrs[MGL_ABI_MAX_VERTEX_ATTRIBS];
                            MGLRenderInterleaveSource gsrcs[MGL_ABI_MAX_VERTEX_ATTRIBS];
                            uint32_t gcount = 0u;
                            uint32_t pack_off = 0u;
                            for (uint32_t aj = ai; aj < MGL_ABI_MAX_VERTEX_ATTRIBS; aj++) {
                                if ((fe->vertex_input.enabled_attrib_mask & (1u << aj)) == 0u) continue;
                                if ((done_mask & (1u << aj)) != 0u) continue;
                                if (orig_src[aj].buffer_id == 0u) continue;
                                if (orig_src[aj].divisor != gdiv || orig_src[aj].reserved != gres) continue;
                                if ((conv_attrib_mask & (1u << aj)) == 0u && orig_gl_buf[aj]) {
                                    mglStateSyncVertexBufferForCpuRead(ctx, orig_gl_buf[aj]);
                                }
                                const uint32_t gt = fe->vertex_input.attribs[aj].gl_type;
                                const uint32_t sz = fe->vertex_input.attribs[aj].size;
                                const uint32_t comp_sz =
                                    mglRenderVertexAttribComponentSize((uint64_t)gt);
                                const uint32_t comps = (sz == GL_BGRA) ? 4u : sz;
                                const uint32_t elem_bytes =
                                    (gt == GL_INT_2_10_10_10_REV ||
                                     gt == GL_UNSIGNED_INT_2_10_10_10_REV ||
                                     gt == GL_UNSIGNED_INT_10F_11F_11F_REV)
                                        ? 4u : (comps * comp_sz);
                                gattrs[gcount] = aj;
                                gsrcs[gcount].buffer_id = (uint32_t)orig_src[aj].buffer_id;
                                gsrcs[gcount].offset = orig_src[aj].offset;
                                gsrcs[gcount].stride =
                                    (gres == 1u) ? 0u : orig_src[aj].stride;
                                gsrcs[gcount].relative_offset = orig_rel[aj];
                                gsrcs[gcount].elem_bytes = elem_bytes;
                                gsrcs[gcount].dst_rel_offset = pack_off;
                                pack_off = (pack_off + elem_bytes + 3u) & ~3u;
                                gcount++;
                                done_mask |= (1u << aj);
                            }
                            uint32_t ires = 0u, ioff = 0u, istride = 0u;
                            if (!mglRenderInterleaveVertexBindings(
                                    gsrcs, gcount, &ires, &ioff, &istride)) {
                                il_ok = false;
                                break;
                            }
                            const uint32_t slot = il_n++;
                            il_b[slot].buffer_id = (MGLResourceId)ires;
                            il_b[slot].stride = istride;
                            il_b[slot].offset = ioff;
                            il_b[slot].divisor = gdiv;
                            il_b[slot].reserved = gres;
                            il_used |= (1u << slot);
                            for (uint32_t k = 0u; k < gcount; k++) {
                                const uint32_t aj = gattrs[k];
                                il_attribs[aj].binding_index = (uint8_t)slot;
                                il_attribs[aj].relative_offset = gsrcs[k].dst_rel_offset;
                            }
                        }
                        if (il_ok) {
                            memcpy(compact_b, il_b, sizeof(compact_b));
                            memcpy(fe->vertex_input.attribs, il_attribs,
                                   sizeof(il_attribs));
                            new_used = il_used;
                        }
                    }
                    memcpy(fe->vertex_input.bindings, compact_b, sizeof(compact_b));
                    used_mask = new_used;
                    has_generic = true; /* disable 1:1 fast-ebo path while compacted */
                }
                fe->vertex_input.used_binding_mask = used_mask;
            }
            (ctx->state.vertex_layout_dirty) = 0;
            ctx->fe_synced_vao = vao;
            ctx->fe_synced_vi_prog = vprog;
            ctx->fe_vi_has_generic_attribs = has_generic;
            ctx->fe_sync_dirty_mask &= ~(1u << MGL_BLK_VERTEX_INPUT);
            mglFeStateMarkDirty(fe, MGL_BLK_VERTEX_INPUT);
        }
    }
    if (blk_mask & (1u << MGL_BLK_RESOURCES)) {
        Program *mono_prog = (ctx->state.program);
        ProgramPipeline *res_pipe = (!mono_prog && (ctx->state.program_name) == 0u)
            ? (ctx->state.program_pipeline) : NULL;
        const int gl_stages[6] = {
            _VERTEX_SHADER,
            _FRAGMENT_SHADER,
            _COMPUTE_SHADER,
            _TESS_CONTROL_SHADER,
            _TESS_EVALUATION_SHADER,
            _GEOMETRY_SHADER
        };
        const uint8_t abi_stages[6] = {
            MGL_ABI_STAGE_VS,
            MGL_ABI_STAGE_FS,
            MGL_ABI_STAGE_CS,
            MGL_ABI_STAGE_TCS,
            MGL_ABI_STAGE_TES,
            MGL_ABI_STAGE_GS
        };
        const uint64_t cur_res_gen = ctx->state.fe_res_gen;
        const uint32_t cur_rt_epoch = mglRenderRuntimeEpoch();
        uint64_t cur_uni_epoch = 0ull;
        if (mono_prog) {
            cur_uni_epoch = mono_prog->plain_uniform_mutation_epoch;
        } else if (res_pipe) {
            for (uint32_t si = 0u; si < 6u; si++) {
                Program *sp = res_pipe->stage_programs[gl_stages[si]];
                if (sp) cur_uni_epoch += sp->plain_uniform_mutation_epoch * (uint64_t)(si + 1u);
            }
        }
        const uint64_t cur_commit_epoch =
            ctx->fe_res_uses_arena ? mglRenderCommitEpoch() : 0ull;
        const uint64_t cur_res_fbo_gen = ctx->state.fe_fbo_gen;
        const bool lod_vp_changed =
            ((ctx->fe_lod_bias_mask & 0x3u) != 0u) &&
            (ctx->fe_synced_res_fbo_gen != cur_res_fbo_gen ||
             ctx->fe_synced_res_vp[0] != (ctx->state.viewport)[0] ||
             ctx->fe_synced_res_vp[1] != (ctx->state.viewport)[1] ||
             ctx->fe_synced_res_vp[2] != (ctx->state.viewport)[2] ||
             ctx->fe_synced_res_vp[3] != (ctx->state.viewport)[3]);
        const bool resources_unchanged =
            (fe->current_sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID &&
             !ctx->fe_res_has_sparse &&
             !ctx->fe_res_has_coherent_mapped &&
             !lod_vp_changed &&
             ctx->fe_synced_res_prog == (void *)mono_prog &&
             ctx->fe_synced_res_pipe == (void *)res_pipe &&
             ctx->fe_synced_res_gen == cur_res_gen &&
             (!ctx->fe_res_uses_plain_uniforms ||
              ctx->fe_synced_res_uni_epoch == cur_uni_epoch) &&
             ctx->fe_synced_res_rt_epoch == cur_rt_epoch &&
             (!ctx->fe_res_builtin_mask ||
              ctx->fe_synced_res_builtin_epoch == ctx->builtin_uniform_state_epoch) &&
             (!ctx->fe_res_uses_arena ||
              ctx->fe_synced_res_commit_epoch == cur_commit_epoch));
        if (!resources_unchanged) {
        MGLBlockResources tmp;
        const uint32_t prev_tcount = fe->resources.texture_slot_count;
        const uint32_t prev_bcount = fe->resources.buffer_slot_count;
        uint32_t tcount = 0u;
        uint32_t bcount = 0u;
        bool stage_needs_wrap[6] = { false, false, false, false, false, false };
        bool stage_needs_lod_bias[2] = { false, false };
        bool stage_needs_reduction[2] = { false, false };
        bool stage_checked_reflected_samplers[2] = { false, false };
        float stage_lod_bias[2][TEXTURE_UNITS];
        memset(stage_lod_bias, 0, sizeof(stage_lod_bias));
        bool used_reflected_tex = false;
        bool used_reflected_buf = false;
        bool res_uses_arena = false;
        bool res_uses_plain_uniforms = false;
        uint8_t res_builtin_mask = 0u;
        bool res_has_sparse = false;
        bool res_has_coherent_mapped = false;
        for (uint32_t si = 0u; si < 6u; si++) {
            Program *sp_prog = mono_prog ? mono_prog
                : (res_pipe ? res_pipe->stage_programs[gl_stages[si]] : NULL);
            if (!sp_prog || !sp_prog->shader_slots[gl_stages[si]]) continue;
            /* Reflected textures & images -> exact Metal texture/sampler slots. */
            const int tex_res_types[3] = {
                _SAMPLED_IMAGE_RES, _STORAGE_IMAGE_RES, _SEPARATE_IMAGE_RES
            };
            bool stage_sampled_img_complete =
                (tcount < MGL_ABI_MAX_STAGE_TEXTURES) ||
                (sp_prog->shader_resources_list[gl_stages[si]][_SAMPLED_IMAGE_RES].count == 0u);
            const bool stage_has_sep_samplers =
                (sp_prog->shader_resources_list[gl_stages[si]][_SEPARATE_SAMPLERS_RES].count > 0u);
            for (uint32_t tr = 0u; tr < 3u && tcount < MGL_ABI_MAX_STAGE_TEXTURES; tr++) {
                const MGLShaderResourceList *rlist =
                    &sp_prog->shader_resources_list[gl_stages[si]][tex_res_types[tr]];
                if (!rlist->list || rlist->count == 0u) continue;
                used_reflected_tex = true;
                for (GLuint ri = 0u; ri < rlist->count; ri++) {
                    if (tcount >= MGL_ABI_MAX_STAGE_TEXTURES) {
                        if (tex_res_types[tr] == _SAMPLED_IMAGE_RES)
                            stage_sampled_img_complete = false;
                        break;
                    }
                    const MGLShaderResource *res = &rlist->list[ri];
                    if (tex_res_types[tr] == _SAMPLED_IMAGE_RES && !stage_needs_wrap[si]) {
                        const GLenum gt = res->gl_type;
                        if (gt == GL_INT_SAMPLER_2D || gt == GL_INT_SAMPLER_2D_ARRAY ||
                            gt == GL_INT_SAMPLER_3D || gt == GL_UNSIGNED_INT_SAMPLER_2D ||
                            gt == GL_UNSIGNED_INT_SAMPLER_2D_ARRAY ||
                            gt == GL_UNSIGNED_INT_SAMPLER_3D) {
                            stage_needs_wrap[si] = true;
                        }
                    }
                    const GLint elems = (res->gl_array_size > 1) ? res->gl_array_size : 1;
                    const uint32_t base_unit = (res->sampler_unit >= 0)
                        ? (uint32_t)res->sampler_unit : (uint32_t)res->gl_binding;
                    for (GLint el = 0; el < elems; el++) {
                        if (tcount >= MGL_ABI_MAX_STAGE_TEXTURES) {
                            if (tex_res_types[tr] == _SAMPLED_IMAGE_RES)
                                stage_sampled_img_complete = false;
                            break;
                        }
                        const uint32_t mslot = (uint32_t)res->binding + (uint32_t)el;
                        const uint32_t u =
                            (mslot < TEXTURE_UNITS &&
                             sp_prog->sampler_units_explicit_by_stage[gl_stages[si]][mslot])
                                ? (uint32_t)sp_prog->sampler_units_by_stage[gl_stages[si]][mslot]
                                : (base_unit + (uint32_t)el);
                        if (u >= TEXTURE_UNITS) continue;
                        Texture *tex = NULL;
                        if (tex_res_types[tr] == _STORAGE_IMAGE_RES) {
                            tex = (ctx->state.image_units)[u].tex;
                            if (!tex) continue;
                            if (tex->target != GL_TEXTURE_BUFFER &&
                                tex->internalformat == GL_R32F &&
                                res->texture_data_kind == MGL_SHADER_TEXTURE_DATA_UINT &&
                                tex->image_metal_format != GL_R32UI) {
                                tex->image_metal_format = GL_R32UI;
                                tex->dirty_bits |= DIRTY_TEXTURE_LEVEL;
                                if (!tex->metal_data_authoritative) {
                                    tex->dirty_bits |= DIRTY_TEXTURE_DATA;
                                }
                            }
                        } else {
                            const int tindex = mglStateSamplerTargetIndex(res);
                            if (tindex >= 0)
                                tex = (ctx->state.texture_units)[u].textures[tindex];
                            if (!tex)
                                tex = (ctx->state.active_textures)[u];
                            if (!tex && tex_res_types[tr] != _SAMPLED_IMAGE_RES)
                                continue;
                        }
                        uint32_t rid = tex ? mglStateEnsureTextureResourceId(ctx, tex) : 0u;
                        if (tex_res_types[tr] != _SAMPLED_IMAGE_RES && rid == 0u) continue;
                        if (tex_res_types[tr] == _STORAGE_IMAGE_RES) {
                            rid = mglRenderImageUnitResourceIdEx(
                                &(ctx->state.image_units)[u], rid,
                                res->texture_data_kind ==
                                        MGL_SHADER_TEXTURE_DATA_UINT
                                    ? 1
                                    : 0);
                            if (rid == 0u) continue;
                        }
                        uint32_t sid = 0u;
                        if (tex_res_types[tr] == _SAMPLED_IMAGE_RES) {
                            Sampler *smp = (ctx->state.texture_samplers)[u];
                            const GLenum min_filter = smp ? smp->params.min_filter
                                                          : (tex ? tex->params.min_filter
                                                                 : GL_NEAREST_MIPMAP_LINEAR);
                            const GLenum mag_filter = smp ? smp->params.mag_filter
                                                          : (tex ? tex->params.mag_filter
                                                                 : GL_LINEAR);
                            /* §8.17 / §11.1.3.5: an incomplete or unbound texture
                             * samples as (0,0,0,1). */
                            const bool tex_complete =
                                (tex != NULL && rid != 0u &&
                                 mglTextureSamplingComplete(tex, min_filter, mag_filter));
                            if (!tex_complete) {
                                uint32_t kind = res->texture_data_kind;
                                if (kind >= 5u) kind = MGLTextureDataKindFloat;
                                if (kind == MGLTextureDataKindFloat && tex &&
                                    tex->internalformat != 0 &&
                                    mglInternalFormatIsInteger(tex->internalformat)) {
                                    kind = mglInternalFormatIsUnsignedInteger(
                                               tex->internalformat)
                                               ? MGLTextureDataKindUint
                                               : MGLTextureDataKindSint;
                                }
                                const uint32_t expected_type =
                                    mglRenderTextureTypeForShaderResource(
                                        1u, res->image_dim, res->image_arrayed,
                                        res->image_multisampled);
                                uint32_t fallback =
                                    mglStateIncompleteSampleResource(
                                        ctx, expected_type, kind);
                                if (fallback != 0u) rid = fallback;
                            } else {
                                uint32_t sample = mglRenderTextureSampleId(tex);
                                if (sample != 0u) rid = sample;
                            }
                            if (rid == 0u) continue;
                            if (smp)
                                mglSamplerEnsureCurrentState(smp, tex ? tex->target : 0u);
                            {
                                const TextureParameter *tp = smp ? &smp->params
                                    : (tex ? &tex->params : NULL);
                                const GLenum red = tp ? tp->reduction_mode
                                                      : GL_WEIGHTED_AVERAGE_EXT;
                                int custom_border = 0;
                                if (tex_complete && tp &&
                                    (tp->wrap_s == GL_CLAMP_TO_BORDER ||
                                     tp->wrap_t == GL_CLAMP_TO_BORDER ||
                                     tp->wrap_r == GL_CLAMP_TO_BORDER)) {
                                    const float br = tp->border_color[0];
                                    const float bg = tp->border_color[1];
                                    const float bb = tp->border_color[2];
                                    const float ba = tp->border_color[3];
                                    if (!((br == 0.0f && bg == 0.0f && bb == 0.0f &&
                                           (ba == 0.0f || ba == 1.0f)) ||
                                          (br == 1.0f && bg == 1.0f && bb == 1.0f &&
                                           ba == 1.0f))) {
                                        custom_border = 1;
                                    }
                                }
                                if (red == GL_MIN || red == GL_MAX || custom_border) {
                                    stage_needs_wrap[si] = true;
                                    if (si < 2u) stage_needs_reduction[si] = true;
                                }
                            }
                            const float lb = smp ? smp->params.lod_bias
                                                 : (tex ? tex->params.lod_bias : 0.0f);
                            if (si < 2u && mslot < TEXTURE_UNITS && lb != 0.0f) {
                                stage_lod_bias[si][mslot] = lb;
                                stage_needs_lod_bias[si] = true;
                            }
                            if (res->has_combined_sampler) {
                                sid = smp ? mglRenderSamplerResourceId(smp)
                                          : (tex ? mglRenderTextureSamplerId(tex) : 0u);
                                if (sid == 0u)
                                    sid = mglStateFallbackSamplerResource(ctx);
                            }
                        } else if (tex_res_types[tr] == _SEPARATE_IMAGE_RES) {
                            uint32_t sample = mglRenderTextureSampleId(tex);
                            if (sample != 0u) rid = sample;
                        }
                        tmp.texture_slots[tcount].texture_id = (MGLResourceId)rid;
                        tmp.texture_slots[tcount].sampler_id = (MGLResourceId)sid;
                        tmp.texture_slots[tcount].metal_slot = (uint8_t)(res->binding + (uint32_t)el);
                        tmp.texture_slots[tcount].sampler_slot =
                            (tex_res_types[tr] == _SAMPLED_IMAGE_RES && res->has_combined_sampler)
                                ? (uint8_t)(res->combined_sampler_binding + (uint32_t)el)
                                : 0u;
                        tmp.texture_slots[tcount].stage = abi_stages[si];
                        {
                            uint8_t tflags = 0u;
                            if (tex_res_types[tr] == _STORAGE_IMAGE_RES) {
                                tflags = (uint8_t)MGL_ABI_TEX_FLAG_STORAGE_IMAGE;
                                if (res->is_readonly) {
                                    tflags |= (uint8_t)MGL_ABI_TEX_FLAG_STORAGE_IMAGE_RO;
                                }
                            }
                            tmp.texture_slots[tcount].flags = tflags;
                        }
                        tcount++;
                    }
                }
            }
            if (si < 2u && stage_sampled_img_complete && !stage_has_sep_samplers) {
                stage_checked_reflected_samplers[si] = true;
            }
            /* Reflected separate samplers -> sampler-only binding slots. */
            {
                const MGLShaderResourceList *slist =
                    &sp_prog->shader_resources_list[gl_stages[si]][_SEPARATE_SAMPLERS_RES];
                if (slist->list && slist->count > 0u) {
                    used_reflected_tex = true;
                    for (GLuint ri = 0u; ri < slist->count && tcount < MGL_ABI_MAX_STAGE_TEXTURES; ri++) {
                        const MGLShaderResource *res = &slist->list[ri];
                        const GLint elems = (res->gl_array_size > 1) ? res->gl_array_size : 1;
                        const uint32_t base_unit = (res->sampler_unit >= 0)
                            ? (uint32_t)res->sampler_unit : (uint32_t)res->gl_binding;
                        for (GLint el = 0; el < elems && tcount < MGL_ABI_MAX_STAGE_TEXTURES; el++) {
                            const uint32_t u = base_unit + (uint32_t)el;
                            if (u >= TEXTURE_UNITS) continue;
                            Sampler *smp = (ctx->state.texture_samplers)[u];
                            Texture *tex = (ctx->state.active_textures)[u];
                            if (smp && tex) mglSamplerEnsureCurrentState(smp, tex->target);
                            uint32_t sid = smp ? mglRenderSamplerResourceId(smp)
                                               : (tex ? mglRenderTextureSamplerId(tex) : 0u);
                            if (sid == 0u) continue;
                            tmp.texture_slots[tcount].texture_id = MGL_RESOURCE_ID_INVALID;
                            tmp.texture_slots[tcount].sampler_id = (MGLResourceId)sid;
                            tmp.texture_slots[tcount].metal_slot = (uint8_t)(res->binding + (uint32_t)el);
                            tmp.texture_slots[tcount].sampler_slot = (uint8_t)(res->binding + (uint32_t)el);
                            tmp.texture_slots[tcount].stage = abi_stages[si];
                            tmp.texture_slots[tcount].flags = 0u;
                            tcount++;
                        }
                    }
                }
            }
            /* Reflected UBOs, SSBOs, atomic counters & plain uniforms via MGLBufferBindingPlan. */
            uint32_t stage_size_constants[31];
            const bool stage_needs_sizes =
                mglRenderProgramModuleNeedsRuntimeArraySizeBuffer(sp_prog, gl_stages[si]) != 0;
            const uint32_t stage_size_slot = stage_needs_sizes
                ? (uint32_t)mglRuntimeArraySizeBufferIndexForProgram(sp_prog, gl_stages[si])
                : 0u;
            if (stage_needs_sizes) {
                memset(stage_size_constants, 0, sizeof(stage_size_constants));
            }
            const MGLBufferBindingPlan *bplan = mglBufferBindingPlanEnsureBuilt(sp_prog);
            const MGLStageBufferPlan *splan = mglStageBufferPlan(bplan, gl_stages[si]);
            if (splan && splan->valid && splan->entry_count > 0u) {
                used_reflected_buf = true;
                for (uint32_t pi = 0u; pi < splan->entry_count && bcount < MGL_ABI_MAX_STAGE_BUFFERS; pi++) {
                    const MGLBufferPlanEntry *ent = &splan->entries[pi];
                    if (ent->flags & MGL_BP_FLAG_STRUCT_PACKED) {
                        res_uses_arena = true;
                        res_uses_plain_uniforms = true;
                        const uint32_t struct_size = ent->struct_size;
                        if (struct_size == 0u || !ent->struct_members) continue;
                        res_builtin_mask |= ent->builtin_state_mask;
                        const uint64_t cur_commit_epoch = mglRenderCommitEpoch();
                        const uint32_t cur_rt_epoch = mglRenderRuntimeEpoch();
                        const uint64_t cur_uni_epoch = sp_prog->plain_uniform_mutation_epoch;
                        const uint64_t cur_builtin_epoch = ent->builtin_state_mask
                            ? ctx->builtin_uniform_state_epoch : 0ull;
                        for (GLuint el = 0u; el < ent->element_count && bcount < MGL_ABI_MAX_STAGE_BUFFERS; el++) {
                            const uint32_t cache_key =
                                ((uint32_t)si << 16) | ((pi & 0xffu) << 8) | (el & 0xffu);
                            const uint32_t cache_idx =
                                ((uint32_t)sp_prog->name ^ (cache_key * 2654435761u >> 16)) & 15u;
                            uint32_t res_id = 0u;
                            uint32_t slice_off = 0u;
                            if (ctx->fe_struct_packed_cache[cache_idx].commit_epoch == cur_commit_epoch &&
                                ctx->fe_struct_packed_cache[cache_idx].runtime_epoch == cur_rt_epoch &&
                                ctx->fe_struct_packed_cache[cache_idx].uniform_epoch == cur_uni_epoch &&
                                ctx->fe_struct_packed_cache[cache_idx].builtin_epoch == cur_builtin_epoch &&
                                ctx->fe_struct_packed_cache[cache_idx].prog_name == sp_prog->name &&
                                ctx->fe_struct_packed_cache[cache_idx].key == cache_key &&
                                ctx->fe_struct_packed_cache[cache_idx].struct_size == struct_size &&
                                ctx->fe_struct_packed_cache[cache_idx].res_id != MGL_RESOURCE_ID_INVALID) {
                                res_id = ctx->fe_struct_packed_cache[cache_idx].res_id;
                                slice_off = ctx->fe_struct_packed_cache[cache_idx].slice_off;
                            } else {
                                void *cpu_ptr = NULL;
                                if (!mglRenderAllocUniformSlice(struct_size, 16u, &res_id, &slice_off, &cpu_ptr) ||
                                    !cpu_ptr || res_id == MGL_RESOURCE_ID_INVALID) {
                                    continue;
                                }
                                uint8_t *packed = (uint8_t *)cpu_ptr;
                                memset(packed, 0, struct_size);
                                const GLuint elem_loc_start = el * ent->loc_step;
                                const GLuint elem_loc_end = (el + 1u) * ent->loc_step;
                                const GLuint elem_byte_start = el * struct_size;
                                for (GLuint m = 0u; m < ent->struct_member_count; m++) {
                                    const MGLBufferPlanStructMember *sm = &ent->struct_members[m];
                                    if (sm->member_loc_off < elem_loc_start ||
                                        sm->member_loc_off >= elem_loc_end) continue;
                                    if (sm->member_offset_in_elem < elem_byte_start) continue;
                                    const uint32_t moff = sm->member_offset_in_elem - elem_byte_start;
                                    if (moff >= struct_size) continue;
                                    if (sm->builtin_state_kind == MGL_BP_BUILTIN_DEPTH_RANGE) {
                                        const float near_v = (float)(ctx->state.var).depth_range[0];
                                        const float far_v  = (float)(ctx->state.var).depth_range[1];
                                        const float val = (sm->builtin_state_index == 0u) ? near_v
                                            : (sm->builtin_state_index == 1u) ? far_v
                                            : (far_v - near_v);
                                        if (moff + sizeof(float) <= struct_size) {
                                            memcpy(packed + moff, &val, sizeof(float));
                                        }
                                        continue;
                                    }
                                    if (sm->builtin_state_kind == MGL_BP_BUILTIN_POINT) {
                                        const float size_max = ((ctx->state.var).point_size_range[1] > 0.0f)
                                            ? (ctx->state.var).point_size_range[1] : 511.0f;
                                        const float pvals[7] = {
                                            (ctx->state.var).point_size,
                                            0.0f,
                                            size_max,
                                            (ctx->state.var).point_fade_threshold_size,
                                            1.0f,
                                            0.0f,
                                            0.0f,
                                        };
                                        if (sm->builtin_state_index < 7u &&
                                            moff + sizeof(float) <= struct_size) {
                                            memcpy(packed + moff, &pvals[sm->builtin_state_index],
                                                   sizeof(float));
                                        }
                                        continue;
                                    }
                                    if (sm->builtin_state_kind == MGL_BP_BUILTIN_CLIP_PLANE) {
                                        const uint32_t estride = sm->member_array_stride
                                            ? sm->member_array_stride : 16u;
                                        uint32_t count = sm->member_size > 0u
                                            ? sm->member_size : (uint32_t)MAX_CLIP_DISTANCES;
                                        if (count > (uint32_t)MAX_CLIP_DISTANCES)
                                            count = (uint32_t)MAX_CLIP_DISTANCES;
                                        for (uint32_t ai = 0u; ai < count; ai++) {
                                            const size_t doff = (size_t)moff + (size_t)ai * (size_t)estride;
                                            if (doff + 4u * sizeof(float) > struct_size) break;
                                            float plane[4];
                                            for (int kc = 0; kc < 4; kc++) {
                                                plane[kc] = (float)(ctx->state.var).clip_planes[ai][kc];
                                            }
                                            memcpy(packed + doff, plane, sizeof(plane));
                                        }
                                        continue;
                                    }
                                    if (sm->member_loc < 0 || sm->member_loc >= MAX_PLAIN_UNIFORM_LOCATIONS) continue;
                                    if (sm->is_array_member) {
                                        const uint32_t estride = sm->member_array_stride;
                                        const uint32_t sstride = sm->member_src_stride ? sm->member_src_stride : estride;
                                        for (GLint ai = 0; ai < (GLint)sm->member_size; ai++) {
                                            const GLint eloc = sm->member_loc + ai;
                                            if (eloc < 0 || eloc >= MAX_PLAIN_UNIFORM_LOCATIONS) continue;
                                            const BufferBaseTarget *mb = &sp_prog->plain_uniform_buffers[eloc];
                                            if (!mb->buf || !mb->buf->data.buffer_data || mb->buf->size <= 0) continue;
                                            const uint8_t *src = (const uint8_t *)(uintptr_t)mb->buf->data.buffer_data;
                                            if (ai == 0 && (uint64_t)mb->buf->size >= (uint64_t)sm->member_size * sstride) {
                                                if (estride == sstride) {
                                                    size_t csz = (size_t)mb->buf->size;
                                                    if (csz > (size_t)(struct_size - moff)) csz = (size_t)(struct_size - moff);
                                                    memcpy(packed + moff, src, csz);
                                                } else {
                                                    for (GLint sj = 0; sj < (GLint)sm->member_size; sj++) {
                                                        size_t doff = (size_t)moff + (size_t)sj * (size_t)estride;
                                                        if (doff >= struct_size) break;
                                                        size_t csz = sstride;
                                                        if (csz > (size_t)struct_size - doff) csz = (size_t)struct_size - doff;
                                                        memcpy(packed + doff, src + (size_t)sj * sstride, csz);
                                                    }
                                                }
                                                break;
                                            }
                                            size_t doff = (size_t)moff + (size_t)ai * (size_t)estride;
                                            if (doff >= struct_size) continue;
                                            size_t csz = (size_t)mb->buf->size;
                                            if (csz > sstride) csz = sstride;
                                            if (csz > (size_t)struct_size - doff) csz = (size_t)struct_size - doff;
                                            memcpy(packed + doff, src, csz);
                                        }
                                    } else {
                                        const BufferBaseTarget *mb = &sp_prog->plain_uniform_buffers[sm->member_loc];
                                        if (!mb->buf || !mb->buf->data.buffer_data || mb->buf->size <= 0) continue;
                                        size_t csz = (size_t)mb->buf->size;
                                        if (csz > (size_t)(struct_size - moff)) csz = (size_t)(struct_size - moff);
                                        memcpy(packed + moff, (const void *)(uintptr_t)mb->buf->data.buffer_data, csz);
                                    }
                                }
                                ctx->fe_struct_packed_cache[cache_idx].commit_epoch = cur_commit_epoch;
                                ctx->fe_struct_packed_cache[cache_idx].runtime_epoch = cur_rt_epoch;
                                ctx->fe_struct_packed_cache[cache_idx].uniform_epoch = cur_uni_epoch;
                                ctx->fe_struct_packed_cache[cache_idx].builtin_epoch = cur_builtin_epoch;
                                ctx->fe_struct_packed_cache[cache_idx].prog_name = sp_prog->name;
                                ctx->fe_struct_packed_cache[cache_idx].key = cache_key;
                                ctx->fe_struct_packed_cache[cache_idx].struct_size = struct_size;
                                ctx->fe_struct_packed_cache[cache_idx].res_id = res_id;
                                ctx->fe_struct_packed_cache[cache_idx].slice_off = slice_off;
                            }
                            const GLuint mslot = mglBufferPlanMetalBindingForElement(ent, el);
                            tmp.buffer_slots[bcount].buffer_id = (MGLResourceId)res_id;
                            tmp.buffer_slots[bcount].metal_slot = (uint16_t)mslot;
                            tmp.buffer_slots[bcount].stage = abi_stages[si];
                            tmp.buffer_slots[bcount].access_kind = 0u;
                            tmp.buffer_slots[bcount].offset = (uint64_t)slice_off;
                            tmp.buffer_slots[bcount].size = (uint64_t)struct_size;
                            bcount++;
                        }
                        continue;
                    }
                    const int rtype = (int)ent->resource_type;
                    const MGLShaderResourceList *rlist =
                        &sp_prog->shader_resources_list[gl_stages[si]][rtype];
                    if (!rlist->list || ent->resource_index >= rlist->count) continue;
                    const MGLShaderResource *res = &rlist->list[ent->resource_index];
                    const BufferBaseTarget *btgt_arr = NULL;
                    uint32_t cap = 0u;
                    uint8_t akind = 0u;
                    if (rtype == _UNIFORM_CONSTANT_RES) {
                        res_uses_plain_uniforms = true;
                        btgt_arr = sp_prog->plain_uniform_buffers;
                        cap = MAX_PLAIN_UNIFORM_LOCATIONS;
                        akind = 0u;
                    } else if (rtype == _UNIFORM_BUFFER_RES) {
                        btgt_arr = (ctx->state.buffer_base)[_UNIFORM_BUFFER].buffers;
                        cap = MAX_BINDABLE_BUFFERS;
                        akind = 0u;
                    } else if (rtype == _STORAGE_BUFFER_RES) {
                        btgt_arr = (ctx->state.buffer_base)[_SHADER_STORAGE_BUFFER].buffers;
                        cap = MAX_BINDABLE_BUFFERS;
                        akind = res->is_readonly ? 1u : 2u;
                    } else if (rtype == _ATOMIC_COUNTER_RES) {
                        btgt_arr = (ctx->state.buffer_base)[_ATOMIC_COUNTER_BUFFER].buffers;
                        cap = MAX_BINDABLE_BUFFERS;
                        akind = 2u;
                    } else {
                        continue;
                    }
                    for (GLuint el = 0u; el < ent->element_count && bcount < MGL_ABI_MAX_STAGE_BUFFERS; el++) {
                        const GLuint mslot = mglBufferPlanMetalBindingForElement(ent, el);
                        const GLuint cbind = mglBufferPlanClientBindingForElement(ent, res, el);
                        if (cbind >= cap) continue;
                        const BufferBaseTarget *tgt = &btgt_arr[cbind];
                        uint32_t rid = 0u;
                        uint64_t bind_off = 0u;
                        uint64_t bind_sz = 0u;
                        if (rtype == _UNIFORM_CONSTANT_RES &&
                            res->gl_array_size > 1 && ent->element_count == 1u) {
                            /* Plain uniform arrays store each element in its own
                             * plain_uniform_buffers[cbind + ai] slot (or bulk at
                             * cbind when cbind + arraySize exceeds cap). Pack
                             * into one contiguous Metal-strided slice. */
                            const uint32_t arr_n = (uint32_t)res->gl_array_size;
                            uint32_t pack_sz = (res->required_size > 0u)
                                ? (uint32_t)res->required_size
                                : (arr_n * 16u);
                            uint32_t elem_stride = pack_sz / arr_n;
                            if (elem_stride == 0u) {
                                elem_stride = 16u;
                                pack_sz = arr_n * elem_stride;
                            }
                            bool any_set = false;
                            for (uint32_t ai = 0u; ai < arr_n && (cbind + ai) < cap; ai++) {
                                if (btgt_arr[cbind + ai].buf &&
                                    btgt_arr[cbind + ai].buf->data.buffer_data &&
                                    btgt_arr[cbind + ai].buf->size > 0) {
                                    any_set = true;
                                    break;
                                }
                            }
                            if (!any_set) continue;
                            uint32_t s_rid = 0u, s_off = 0u;
                            void *s_cpu = NULL;
                            if (!mglRenderAllocUniformSlice(pack_sz, 16u, &s_rid, &s_off, &s_cpu) ||
                                !s_cpu || s_rid == MGL_RESOURCE_ID_INVALID) {
                                continue;
                            }
                            memset(s_cpu, 0, pack_sz);
                            uint8_t *dst = (uint8_t *)s_cpu;
                            const BufferBaseTarget *b0 = &btgt_arr[cbind];
                            if (cbind + arr_n > cap && b0->buf && b0->buf->data.buffer_data &&
                                b0->buf->size > 0) {
                                const uint8_t *src =
                                    (const uint8_t *)(uintptr_t)b0->buf->data.buffer_data;
                                const uint64_t src_stride = (uint64_t)b0->buf->size / arr_n;
                                for (uint32_t ai = 0u; ai < arr_n; ai++) {
                                    const uint64_t soff = (uint64_t)ai * src_stride;
                                    if (soff >= (uint64_t)b0->buf->size) break;
                                    uint64_t cpy = src_stride;
                                    if (cpy > elem_stride) cpy = elem_stride;
                                    if (soff + cpy > (uint64_t)b0->buf->size)
                                        cpy = (uint64_t)b0->buf->size - soff;
                                    memcpy(dst + (size_t)ai * elem_stride, src + soff, (size_t)cpy);
                                }
                            } else {
                                for (uint32_t ai = 0u; ai < arr_n && (cbind + ai) < cap; ai++) {
                                    const BufferBaseTarget *mb = &btgt_arr[cbind + ai];
                                    if (!mb->buf || !mb->buf->data.buffer_data || mb->buf->size <= 0)
                                        continue;
                                    const uint8_t *src =
                                        (const uint8_t *)(uintptr_t)mb->buf->data.buffer_data;
                                    if (ai == 0u && (uint64_t)mb->buf->size >= (uint64_t)pack_sz) {
                                        memcpy(dst, src, pack_sz);
                                        break;
                                    }
                                    size_t cpy = (size_t)mb->buf->size;
                                    if (cpy > elem_stride) cpy = elem_stride;
                                    memcpy(dst + (size_t)ai * elem_stride, src, cpy);
                                }
                            }
                            rid = s_rid;
                            bind_off = s_off;
                            bind_sz = pack_sz;
                            res_uses_arena = true;
                        } else {
                            if (!tgt->buf) continue;
                            bind_off = (uint64_t)(tgt->offset > 0 ? tgt->offset : 0);
                            bind_sz = (uint64_t)(tgt->size > 0 ? tgt->size : (tgt->buf->size > 0 ? tgt->buf->size : 0));
                        }
                        if (rtype == _ATOMIC_COUNTER_RES &&
                            gl_stages[si] == _VERTEX_SHADER &&
                            ctx->state.transform_feedback &&
                            ctx->state.transform_feedback->vs_capture_replay) {
                            /* VS-only XFB capture already executed this VS
                             * (including atomicCounter RMW). Bind a throwaway
                             * slice for the raster replay so counters are not
                             * incremented twice. */
                            uint32_t iso_sz = (bind_sz > 0u && bind_sz <= 65536u)
                                ? (uint32_t)bind_sz : 256u;
                            if (iso_sz < 64u) iso_sz = 64u;
                            uint32_t s_rid = 0u, s_off = 0u;
                            void *s_cpu = NULL;
                            if (mglRenderAllocUniformSlice(iso_sz, 16u, &s_rid, &s_off, &s_cpu) &&
                                s_cpu && s_rid != MGL_RESOURCE_ID_INVALID) {
                                memset(s_cpu, 0, iso_sz);
                                if (tgt->buf->data.buffer_data &&
                                    tgt->buf->data.buffer_size > bind_off) {
                                    uint64_t avail = tgt->buf->data.buffer_size - bind_off;
                                    size_t cpy = (avail < iso_sz) ? (size_t)avail : (size_t)iso_sz;
                                    memcpy(s_cpu,
                                           (const uint8_t *)(uintptr_t)tgt->buf->data.buffer_data + bind_off,
                                           cpy);
                                }
                                rid = s_rid;
                                bind_off = s_off;
                                bind_sz = iso_sz;
                                res_uses_arena = true;
                            }
                        }
                        if (rid == 0u) {
                            rid = mglRenderBufferEnsureResourceId(tgt->buf);
                            if (rid == 0u) continue;
                            if ((tgt->buf->mapped &&
                                 (tgt->buf->access_flags & GL_MAP_COHERENT_BIT) != 0u) ||
                                (tgt->buf->data.dirty_bits & DIRTY_BUFFER_DATA) != 0u) {
                                res_has_coherent_mapped = true;
                            }
                        }
                        tmp.buffer_slots[bcount].buffer_id = (MGLResourceId)rid;
                        tmp.buffer_slots[bcount].metal_slot = (uint16_t)mslot;
                        tmp.buffer_slots[bcount].stage = abi_stages[si];
                        tmp.buffer_slots[bcount].access_kind = akind;
                        tmp.buffer_slots[bcount].offset = bind_off;
                        tmp.buffer_slots[bcount].size = bind_sz;
                        if (stage_needs_sizes && mslot < 31u && mslot != stage_size_slot) {
                            uint64_t vis = tmp.buffer_slots[bcount].size;
                            if (tgt->buf && tgt->buf->size > 0 && tmp.buffer_slots[bcount].offset < (uint64_t)tgt->buf->size) {
                                uint64_t rem = (uint64_t)tgt->buf->size - tmp.buffer_slots[bcount].offset;
                                if (vis == 0u || vis > rem) vis = rem;
                            }
                            stage_size_constants[mslot] = (uint32_t)vis;
                        }
                        bcount++;
                    }
                }
            }
            if (stage_needs_sizes && bcount < MGL_ABI_MAX_STAGE_BUFFERS) {
                res_uses_arena = true;
                uint32_t s_res_id = 0u, s_slice_off = 0u;
                void *s_cpu = NULL;
                if (mglRenderAllocUniformSlice((uint32_t)sizeof(stage_size_constants), 16u,
                                                 &s_res_id, &s_slice_off, &s_cpu) &&
                    s_cpu && s_res_id != MGL_RESOURCE_ID_INVALID) {
                    memcpy(s_cpu, stage_size_constants, sizeof(stage_size_constants));
                    tmp.buffer_slots[bcount].buffer_id = (MGLResourceId)s_res_id;
                    tmp.buffer_slots[bcount].metal_slot = (uint16_t)stage_size_slot;
                    tmp.buffer_slots[bcount].stage = abi_stages[si];
                    tmp.buffer_slots[bcount].access_kind = 0u;
                    tmp.buffer_slots[bcount].offset = (uint64_t)s_slice_off;
                    tmp.buffer_slots[bcount].size = (uint64_t)sizeof(stage_size_constants);
                    bcount++;
                }
            }
            if (mglRenderProgramModuleNeedsSparseResidency(sp_prog, gl_stages[si]) &&
                bcount < MGL_ABI_MAX_STAGE_BUFFERS) {
                res_uses_arena = true;
                res_has_sparse = true;
                MGLSparseResidencySlot slots[TEXTURE_UNITS];
                MGLSparseResidencyRect *rects = NULL;
                size_t rectCount = 0u, rectCap = 0u;
                int build_ok = 1;
                mglSparseResidencyResetSlots(slots, TEXTURE_UNITS);
                for (uint32_t tr = 0u; tr < 2u && build_ok; tr++) {
                    const MGLShaderResourceList *rlist =
                        &sp_prog->shader_resources_list[gl_stages[si]][tex_res_types[tr]];
                    if (!rlist->list || rlist->count == 0u) continue;
                    for (GLuint ri = 0u; ri < rlist->count && build_ok; ri++) {
                        const MGLShaderResource *res = &rlist->list[ri];
                        const GLint elems = (res->gl_array_size > 1) ? res->gl_array_size : 1;
                        const uint32_t base_unit = (res->sampler_unit >= 0)
                            ? (uint32_t)res->sampler_unit : (uint32_t)res->gl_binding;
                        for (GLint el = 0; el < elems; el++) {
                            const uint32_t metalSlot = (uint32_t)res->binding + (uint32_t)el;
                            if (metalSlot >= TEXTURE_UNITS) break;
                            const uint32_t u =
                                sp_prog->sampler_units_explicit_by_stage[gl_stages[si]][metalSlot]
                                    ? (uint32_t)sp_prog->sampler_units_by_stage[gl_stages[si]][metalSlot]
                                    : (base_unit + (uint32_t)el);
                            if (u >= TEXTURE_UNITS) continue;
                            if (tex_res_types[tr] == _STORAGE_IMAGE_RES) {
                                const ImageUnit *iu = &(ctx->state.image_units)[u];
                                if (!iu->tex) continue;
                                if (mglSparseResidencyBuildSlot(
                                        iu->tex, iu, &slots[metalSlot],
                                        &rects, &rectCount, &rectCap) != 0) {
                                    build_ok = 0;
                                    break;
                                }
                            } else {
                                Texture *tex = NULL;
                                const int tindex = mglStateSamplerTargetIndex(res);
                                if (tindex >= 0)
                                    tex = (ctx->state.texture_units)[u].textures[tindex];
                                if (!tex)
                                    tex = (ctx->state.active_textures)[u];
                                if (!tex) continue;
                                if (mglSparseResidencyBuildSlot(
                                        tex, NULL, &slots[metalSlot],
                                        &rects, &rectCount, &rectCap) != 0) {
                                    build_ok = 0;
                                    break;
                                }
                            }
                        }
                    }
                }
                const size_t headerBytes = sizeof(slots);
                if (build_ok && rectCount <= (SIZE_MAX - headerBytes) / sizeof(*rects)) {
                    const size_t packBytes = headerBytes + rectCount * sizeof(*rects);
                    if (packBytes <= UINT32_MAX) {
                        uint32_t res_id = 0u, slice_off = 0u;
                        void *cpu_ptr = NULL;
                        if (mglRenderAllocUniformSlice((uint32_t)packBytes, 16u,
                                                         &res_id, &slice_off, &cpu_ptr) &&
                            cpu_ptr && res_id != MGL_RESOURCE_ID_INVALID) {
                            memcpy(cpu_ptr, slots, headerBytes);
                            if (rectCount > 0u) {
                                memcpy((uint8_t *)cpu_ptr + headerBytes,
                                       rects, rectCount * sizeof(*rects));
                            }
                            tmp.buffer_slots[bcount].buffer_id = (MGLResourceId)res_id;
                            tmp.buffer_slots[bcount].metal_slot =
                                (uint16_t)mglRenderProgramModuleSparseResidencyBufferIndex(
                                    sp_prog, gl_stages[si]);
                            tmp.buffer_slots[bcount].stage = abi_stages[si];
                            tmp.buffer_slots[bcount].access_kind = 0u;
                            tmp.buffer_slots[bcount].offset = (uint64_t)slice_off;
                            tmp.buffer_slots[bcount].size = (uint64_t)packBytes;
                            bcount++;
                        }
                    }
                }
                free(rects);
            }
        }
        if (!used_reflected_tex && tcount == 0u) {
            const uint32_t *sampled_mask = NULL;
            if (mono_prog && mono_prog->sampled_texture_unit_mask_valid) {
                sampled_mask = mono_prog->sampled_texture_unit_mask;
            } else if ((ctx->state.active_sampled_texture_unit_mask_valid)) {
                sampled_mask = (ctx->state.active_sampled_texture_unit_mask);
            }
            for (uint32_t w = 0u; w < 4u && tcount < MGL_ABI_MAX_STAGE_TEXTURES; w++) {
                unsigned mask = (ctx->state.active_texture_mask)[w];
                if (sampled_mask) mask &= sampled_mask[w];
                while (mask && tcount < MGL_ABI_MAX_STAGE_TEXTURES) {
                    uint32_t bit = (uint32_t)__builtin_ctz(mask);
                    mask &= mask - 1u;
                    uint32_t u = w * 32u + bit;
                    if (u >= TEXTURE_UNITS) break;
                    Texture *tex = (ctx->state.active_textures)[u];
                    if (!tex) continue;
                    uint32_t rid = mglStateEnsureTextureResourceId(ctx, tex);
                    if (rid == 0u) continue;
                    uint32_t sample = mglRenderTextureSampleId(tex);
                    if (sample != 0u) rid = sample;
                    Sampler *smp = (ctx->state.texture_samplers)[u];
                    if (smp)
                        mglSamplerEnsureCurrentState(smp, tex->target);
                    {
                        const GLenum red = smp ? smp->params.reduction_mode
                                               : tex->params.reduction_mode;
                        if (red == GL_MIN || red == GL_MAX) {
                            stage_needs_wrap[1] = true;
                            stage_needs_reduction[1] = true;
                        } else if (!stage_needs_wrap[1] &&
                                   mglInternalFormatIsInteger(tex->internalformat)) {
                            stage_needs_wrap[1] = true;
                        }
                    }
                    const float lb = smp ? smp->params.lod_bias : tex->params.lod_bias;
                    if (u < TEXTURE_UNITS && lb != 0.0f) {
                        stage_lod_bias[1][u] = lb;
                        stage_needs_lod_bias[1] = true;
                    }
                    uint32_t sid = smp ? mglRenderSamplerResourceId(smp)
                                       : mglRenderTextureSamplerId(tex);
                    tmp.texture_slots[tcount].texture_id = (MGLResourceId)rid;
                    tmp.texture_slots[tcount].sampler_id = (MGLResourceId)sid;
                    tmp.texture_slots[tcount].metal_slot = (uint8_t)u;
                    tmp.texture_slots[tcount].sampler_slot = (uint8_t)u;
                    tmp.texture_slots[tcount].stage = 1u;
                    tmp.texture_slots[tcount].flags = 0u;
                    tcount++;
                }
            }
        }
        if (!used_reflected_buf && bcount == 0u) {
            const uint32_t btypes[2] = { _UNIFORM_BUFFER, _SHADER_STORAGE_BUFFER };
            const uint8_t bkinds[2] = { 0u, 2u };
            for (uint32_t bt = 0u; bt < 2u && bcount < MGL_ABI_MAX_STAGE_BUFFERS; bt++) {
                const BufferBase *bb = &(ctx->state.buffer_base)[btypes[bt]];
                for (uint32_t w = 0u; w < MGL_BUFFER_BASE_ACTIVE_WORDS && bcount < MGL_ABI_MAX_STAGE_BUFFERS; w++) {
                    uint64_t m = bb->active_mask[w];
                    while (m && bcount < MGL_ABI_MAX_STAGE_BUFFERS) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        m &= m - 1ull;
                        uint32_t slot = w * 64u + bit;
                        if (slot >= MAX_BINDABLE_BUFFERS) break;
                        const BufferBaseTarget *tgt = &bb->buffers[slot];
                        if (!tgt->buf) continue;
                        uint32_t rid = mglRenderBufferEnsureResourceId(tgt->buf);
                        if (rid == 0u) continue;
                        if ((tgt->buf->mapped &&
                             (tgt->buf->access_flags & GL_MAP_COHERENT_BIT) != 0u) ||
                            (tgt->buf->data.dirty_bits & DIRTY_BUFFER_DATA) != 0u) {
                            res_has_coherent_mapped = true;
                        }
                        tmp.buffer_slots[bcount].buffer_id = (MGLResourceId)rid;
                        tmp.buffer_slots[bcount].metal_slot = (uint16_t)slot;
                        tmp.buffer_slots[bcount].stage = 0u;
                        tmp.buffer_slots[bcount].access_kind = bkinds[bt];
                        tmp.buffer_slots[bcount].offset = (uint64_t)(tgt->offset > 0 ? tgt->offset : 0);
                        tmp.buffer_slots[bcount].size = (uint64_t)(tgt->size > 0 ? tgt->size : (tgt->buf->size > 0 ? tgt->buf->size : 0));
                        bcount++;
                    }
                }
            }
        }
        uint8_t new_lod_bias_mask = 0u;
        if (stage_needs_lod_bias[0] || stage_needs_lod_bias[1]) {
            res_uses_arena = true;
            const float max_bias = ((ctx->state.var).max_texture_lod_bias > 0.0f)
                ? (float)(ctx->state.var).max_texture_lod_bias : 14.0f;
            float deriv_scale_x = 1.0f;
            float deriv_scale_y = 1.0f;
            {
                const int32_t *vp = ctx->state.viewport;
                GLint vp_w = vp[2] < 1 ? 1 : vp[2];
                GLint vp_h = vp[3] < 1 ? 1 : vp[3];
                GLuint fb_w = 0u, fb_h = 0u;
                Framebuffer *draw_fbo = ctx->state.framebuffer;
                if (draw_fbo &&
                    mglFramebufferPrimaryColorSize(ctx, draw_fbo, &fb_w, &fb_h) &&
                    fb_w != 0u && fb_h != 0u) {
                    double cx = vp[0], cy = vp[1], cw = vp_w, ch = vp_h;
                    mglRenderClampViewport(&cx, &cy, &cw, &ch, fb_w, fb_h);
                    deriv_scale_x = (float)(cw / (double)vp_w);
                    deriv_scale_y = (float)(ch / (double)vp_h);
                }
            }
            const uint32_t lod_pack_bytes = (4u + (uint32_t)TEXTURE_UNITS) * (uint32_t)sizeof(float);
            const uint64_t cur_commit_epoch = mglRenderCommitEpoch();
            const uint32_t cur_rt_epoch = mglRenderRuntimeEpoch();
            for (uint32_t si = 0u; si < 2u; si++) {
                if (!stage_needs_lod_bias[si] || bcount >= MGL_ABI_MAX_STAGE_BUFFERS) continue;
                Program *sp_prog = mono_prog ? mono_prog
                    : (res_pipe ? res_pipe->stage_programs[gl_stages[si]] : NULL);
                if (sp_prog) {
                    (void)mglRenderEnsureProgramLodBiasFunctions(
                        sp_prog, si == 0u, si == 1u);
                }
                uint32_t res_id = 0u;
                uint32_t slice_off = 0u;
                if (ctx->fe_lod_bias_cache[si].commit_epoch == cur_commit_epoch &&
                    ctx->fe_lod_bias_cache[si].runtime_epoch == cur_rt_epoch &&
                    ctx->fe_lod_bias_cache[si].res_id != MGL_RESOURCE_ID_INVALID &&
                    ctx->fe_lod_bias_cache[si].max_bias == max_bias &&
                    ctx->fe_lod_bias_cache[si].deriv_scale_x == deriv_scale_x &&
                    ctx->fe_lod_bias_cache[si].deriv_scale_y == deriv_scale_y &&
                    memcmp(ctx->fe_lod_bias_cache[si].biases, stage_lod_bias[si],
                           sizeof(stage_lod_bias[si])) == 0) {
                    res_id = ctx->fe_lod_bias_cache[si].res_id;
                    slice_off = ctx->fe_lod_bias_cache[si].slice_off;
                } else {
                    void *cpu_ptr = NULL;
                    if (!mglRenderAllocUniformSlice(lod_pack_bytes, 16u, &res_id, &slice_off, &cpu_ptr) ||
                        !cpu_ptr || res_id == MGL_RESOURCE_ID_INVALID) {
                        continue;
                    }
                    float pack[4 + TEXTURE_UNITS];
                    pack[0] = max_bias;
                    pack[1] = deriv_scale_x;
                    pack[2] = deriv_scale_y;
                    pack[3] = 0.0f;
                    memcpy(&pack[4], stage_lod_bias[si], sizeof(stage_lod_bias[si]));
                    memcpy(cpu_ptr, pack, sizeof(pack));
                    ctx->fe_lod_bias_cache[si].commit_epoch = cur_commit_epoch;
                    ctx->fe_lod_bias_cache[si].runtime_epoch = cur_rt_epoch;
                    ctx->fe_lod_bias_cache[si].res_id = res_id;
                    ctx->fe_lod_bias_cache[si].slice_off = slice_off;
                    ctx->fe_lod_bias_cache[si].max_bias = max_bias;
                    ctx->fe_lod_bias_cache[si].deriv_scale_x = deriv_scale_x;
                    ctx->fe_lod_bias_cache[si].deriv_scale_y = deriv_scale_y;
                    memcpy(ctx->fe_lod_bias_cache[si].biases, stage_lod_bias[si],
                           sizeof(stage_lod_bias[si]));
                }
                tmp.buffer_slots[bcount].buffer_id = (MGLResourceId)res_id;
                tmp.buffer_slots[bcount].metal_slot = 14u;
                tmp.buffer_slots[bcount].stage = abi_stages[si];
                tmp.buffer_slots[bcount].access_kind = 0u;
                tmp.buffer_slots[bcount].offset = (uint64_t)slice_off;
                tmp.buffer_slots[bcount].size = lod_pack_bytes;
                bcount++;
                new_lod_bias_mask |= (uint8_t)(1u << si);
            }
        }
        for (uint32_t si = 0u; si < 2u; si++) {
            Program *sp_prog = mono_prog ? mono_prog
                : (res_pipe ? res_pipe->stage_programs[gl_stages[si]] : NULL);
            if (!stage_needs_reduction[si] && !stage_checked_reflected_samplers[si] &&
                sp_prog &&
                mglProgramBoundSamplersNeedReduction(ctx, sp_prog, gl_stages[si])) {
                stage_needs_reduction[si] = true;
                stage_needs_wrap[si] = true;
            }
            if (!stage_needs_reduction[si]) continue;
            if (sp_prog) {
                mglRenderEnsureProgramReductionFunctionsEx(
                    sp_prog, si == 0u, si == 1u,
                    stage_needs_lod_bias[0] ? 1 : 0,
                    stage_needs_lod_bias[1] ? 1 : 0);
            }
            new_lod_bias_mask |= (uint8_t)(1u << (si + 2u));
        }
        if (new_lod_bias_mask != ctx->fe_lod_bias_mask) {
            ctx->fe_lod_bias_mask = new_lod_bias_mask;
            blk_mask |= (1u << MGL_BLK_PROGRAM);
        }
        uint32_t stage_wrap_mask = 0u;
        for (uint32_t ti = 0u; ti < tcount; ti++) {
            const uint8_t stg = tmp.texture_slots[ti].stage;
            if (stg < 2u && stage_needs_wrap[stg]) {
                tmp.texture_slots[ti].flags |= (uint8_t)MGL_ABI_TEX_FLAG_WRAP_TABLE;
                stage_wrap_mask |= (1u << stg);
            }
        }
        if (stage_wrap_mask & 1u) {
            Program *vs_prog = mono_prog ? mono_prog
                : (res_pipe ? res_pipe->stage_programs[_VERTEX_SHADER] : NULL);
            mglFillSamplerWrapTable(ctx, vs_prog, _VERTEX_SHADER, tmp.sampler_wrap_vs);
        }
        if (stage_wrap_mask & 2u) {
            Program *fs_prog = mono_prog ? mono_prog
                : (res_pipe ? res_pipe->stage_programs[_FRAGMENT_SHADER] : NULL);
            mglFillSamplerWrapTable(ctx, fs_prog, _FRAGMENT_SHADER, tmp.sampler_wrap_fs);
        }
        const bool res_unchanged =
            (fe->current_sv.blk[MGL_BLK_RESOURCES] != MGL_BLOCK_ID_INVALID &&
             fe->resources.texture_slot_count == tcount &&
             fe->resources.buffer_slot_count == bcount &&
             (tcount == 0u || memcmp(fe->resources.texture_slots, tmp.texture_slots,
                                     (size_t)tcount * sizeof(MGLTextureBindingSlot)) == 0) &&
             (bcount == 0u || memcmp(fe->resources.buffer_slots, tmp.buffer_slots,
                                     (size_t)bcount * sizeof(MGLBufferBindingSlot)) == 0) &&
             (!(stage_wrap_mask & 1u) ||
              memcmp(fe->resources.sampler_wrap_vs, tmp.sampler_wrap_vs,
                     sizeof(tmp.sampler_wrap_vs)) == 0) &&
             (!(stage_wrap_mask & 2u) ||
              memcmp(fe->resources.sampler_wrap_fs, tmp.sampler_wrap_fs,
                     sizeof(tmp.sampler_wrap_fs)) == 0));
        if (!res_unchanged) {
            if (tcount > 0u) {
                memcpy(fe->resources.texture_slots, tmp.texture_slots,
                       (size_t)tcount * sizeof(MGLTextureBindingSlot));
            }
            if (tcount < prev_tcount && prev_tcount <= MGL_ABI_MAX_STAGE_TEXTURES) {
                memset(&fe->resources.texture_slots[tcount], 0,
                       (size_t)(prev_tcount - tcount) * sizeof(MGLTextureBindingSlot));
            }
            if (bcount > 0u) {
                memcpy(fe->resources.buffer_slots, tmp.buffer_slots,
                       (size_t)bcount * sizeof(MGLBufferBindingSlot));
            }
            if (bcount < prev_bcount && prev_bcount <= MGL_ABI_MAX_STAGE_BUFFERS) {
                memset(&fe->resources.buffer_slots[bcount], 0,
                       (size_t)(prev_bcount - bcount) * sizeof(MGLBufferBindingSlot));
            }
            fe->resources.texture_slot_count = tcount;
            fe->resources.buffer_slot_count = bcount;
            if (stage_wrap_mask & 1u) {
                memcpy(fe->resources.sampler_wrap_vs, tmp.sampler_wrap_vs,
                       sizeof(fe->resources.sampler_wrap_vs));
                ctx->fe_res_had_wrap_vs = true;
            } else if (ctx->fe_res_had_wrap_vs) {
                memset(fe->resources.sampler_wrap_vs, 0,
                       sizeof(fe->resources.sampler_wrap_vs));
                ctx->fe_res_had_wrap_vs = false;
            }
            if (stage_wrap_mask & 2u) {
                memcpy(fe->resources.sampler_wrap_fs, tmp.sampler_wrap_fs,
                       sizeof(fe->resources.sampler_wrap_fs));
                ctx->fe_res_had_wrap_fs = true;
            } else if (ctx->fe_res_had_wrap_fs) {
                memset(fe->resources.sampler_wrap_fs, 0,
                       sizeof(fe->resources.sampler_wrap_fs));
                ctx->fe_res_had_wrap_fs = false;
            }
            mglFeStateMarkDirty(fe, MGL_BLK_RESOURCES);
        }
        ctx->fe_synced_res_prog = (void *)mono_prog;
        ctx->fe_synced_res_pipe = (void *)res_pipe;
        ctx->fe_synced_res_gen = cur_res_gen;
        ctx->fe_synced_res_uni_epoch = cur_uni_epoch;
        ctx->fe_synced_res_rt_epoch = cur_rt_epoch;
        ctx->fe_res_builtin_mask = res_builtin_mask;
        ctx->fe_synced_res_builtin_epoch = ctx->builtin_uniform_state_epoch;
        ctx->fe_res_uses_arena = res_uses_arena;
        ctx->fe_res_uses_plain_uniforms = res_uses_plain_uniforms;
        ctx->fe_res_has_sparse = res_has_sparse;
        ctx->fe_res_has_coherent_mapped = res_has_coherent_mapped;
        ctx->fe_synced_res_fbo_gen = cur_res_fbo_gen;
        memcpy(ctx->fe_synced_res_vp, ctx->state.viewport,
               sizeof(ctx->fe_synced_res_vp));
        ctx->fe_synced_res_commit_epoch =
            res_uses_arena ? mglRenderCommitEpoch() : 0ull;
        }
    }
    {
        Framebuffer *cur_fbo_chk = (ctx->state.framebuffer);
        const uint8_t cur_no_depth_chk =
            (cur_fbo_chk ? (cur_fbo_chk->depth.texture == 0u)
                         : !glmDefaultFramebufferHasDepth(ctx)) ? 1u : 0u;
        const uint8_t cur_emul_a2c_chk =
            ((ctx->caps).sample_alpha_to_coverage &&
             mglStateFboHasEmulMS(cur_fbo_chk)) ? 1u : 0u;
        const uint8_t cur_point_size_chk =
            (ctx->fe_draw_wants_point_size ||
             (ctx->state.var).polygon_mode == GL_POINT) ? 1u : 0u;
        const uint8_t cur_fp16_out_chk =
            (mglFboEligibleForFp16ColorOut(cur_fbo_chk) &&
             !fe->blend.logic_op_enable &&
             fe->blend.advanced_blend_eq == 0u &&
             !cur_emul_a2c_chk) ? 1u : 0u;
        if (cur_no_depth_chk != ctx->fe_synced_prog_no_depth ||
            cur_emul_a2c_chk != ctx->fe_synced_prog_emul_a2c ||
            cur_point_size_chk != ctx->fe_synced_prog_point_size ||
            cur_fp16_out_chk != ctx->fe_synced_prog_fp16_color_out) {
            blk_mask |= (1u << MGL_BLK_PROGRAM);
        }
    }
    if (blk_mask & (1u << MGL_BLK_PROGRAM)) {
        Program *prog = (ctx->state.program);
        ProgramPipeline *pipe = (ctx->state.program_pipeline);
        Framebuffer *cur_fbo = (ctx->state.framebuffer);
        const uint8_t cur_no_depth =
            (cur_fbo ? (cur_fbo->depth.texture == 0u)
                     : !glmDefaultFramebufferHasDepth(ctx)) ? 1u : 0u;
        const uint8_t cur_emul_a2c =
            ((ctx->caps).sample_alpha_to_coverage &&
             mglStateFboHasEmulMS(cur_fbo)) ? 1u : 0u;
        const uint8_t cur_point_size =
            (ctx->fe_draw_wants_point_size ||
             (ctx->state.var).polygon_mode == GL_POINT) ? 1u : 0u;
        const uint8_t cur_fp16_out =
            (mglFboEligibleForFp16ColorOut(cur_fbo) &&
             !fe->blend.logic_op_enable &&
             fe->blend.advanced_blend_eq == 0u &&
             !cur_emul_a2c) ? 1u : 0u;
        const uint64_t cur_prog_gen = ctx->state.fe_prog_gen;
        const uint32_t cur_rt_epoch = mglRenderRuntimeEpoch();
        const bool prog_unchanged =
            (fe->current_sv.blk[MGL_BLK_PROGRAM] != MGL_BLOCK_ID_INVALID &&
             ctx->fe_synced_prog == (void *)prog &&
             ctx->fe_synced_pipe == (void *)pipe &&
             ctx->fe_synced_prog_gen == cur_prog_gen &&
             ctx->fe_synced_prog_rt_epoch == cur_rt_epoch &&
             ctx->fe_synced_prog_lod_bias_mask == ctx->fe_lod_bias_mask &&
             ctx->fe_synced_prog_no_depth == cur_no_depth &&
             ctx->fe_synced_prog_emul_a2c == cur_emul_a2c &&
             ctx->fe_synced_prog_point_size == cur_point_size &&
             ctx->fe_synced_prog_fp16_color_out == cur_fp16_out);
        if (!prog_unchanged) {
        MGLBlockProgram tmp;
        memset(&tmp, 0, sizeof(tmp));
        if (prog) {
            const uint64_t pk = mglRenderProgramEnsureKey(prog);
            tmp.active_stage_mask = (uint32_t)prog->attached_shader_mask;
            for (uint32_t s = 0u; s < MGL_ABI_MAX_STAGES && s < _MAX_SHADER_TYPES; s++) {
                if (prog->shader_slots[s]) {
                    tmp.executable_id[s] =
                        ((uint64_t)prog->name << 8) | (uint64_t)(s + 1u);
                }
            }
            if (pk != 0u) {
                tmp.executable_id[0] = pk;
                if (prog->shader_slots[_COMPUTE_SHADER]) {
                    tmp.executable_id[_COMPUTE_SHADER] = pk;
                }
            }
            uint32_t pflags = 0u;
            if (prog->linked_program_separable) pflags |= 1u << 0;
            if (prog->shader_slots[_GEOMETRY_SHADER]) pflags |= 1u << 1;
            if (prog->shader_slots[_TESS_CONTROL_SHADER] ||
                prog->shader_slots[_TESS_EVALUATION_SHADER]) pflags |= 1u << 2;
            if (ctx->fe_lod_bias_mask & 1u) pflags |= 1u << 14;
            if (ctx->fe_lod_bias_mask & 2u) pflags |= 1u << 15;
            if (ctx->fe_lod_bias_mask & 4u) pflags |= 1u << 20;
            if (ctx->fe_lod_bias_mask & 8u) pflags |= 1u << 21;
            if ((prog->shader_slots[_VERTEX_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(prog, _VERTEX_SHADER)) ||
                (prog->shader_slots[_FRAGMENT_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(prog, _FRAGMENT_SHADER)) ||
                (prog->shader_slots[_TESS_CONTROL_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(prog, _TESS_CONTROL_SHADER)) ||
                (prog->shader_slots[_TESS_EVALUATION_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(prog, _TESS_EVALUATION_SHADER)) ||
                (prog->shader_slots[_GEOMETRY_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(prog, _GEOMETRY_SHADER))) {
                pflags |= 1u << 16;
            }
            if (prog->uses_shader_draw_params) {
                pflags |= 1u << 17;
            }
            if (prog->uses_point_size_params) {
                pflags |= 1u << 24;
            } else if (cur_point_size && prog->shader_slots[_VERTEX_SHADER] &&
                       !prog->shader_slots[_GEOMETRY_SHADER] &&
                       !prog->shader_slots[_TESS_CONTROL_SHADER] &&
                       !prog->shader_slots[_TESS_EVALUATION_SHADER]) {
                mglRenderEnsureProgramPointSizeFunction(
                    prog, (ctx->fe_lod_bias_mask & 1u) ? 1 : 0,
                    (ctx->fe_lod_bias_mask & 4u) ? 1 : 0);
                pflags |= 1u << 28;
                if (prog->point_size_variant_uses_params) {
                    pflags |= 1u << 24;
                }
            }
            if (mglProgramStageUsesBuiltin(prog, _VERTEX_SHADER,
                                           MGL_AIR_BUILTIN_LAYER | MGL_AIR_BUILTIN_VIEWPORT_INDEX) ||
                mglProgramStageUsesBuiltin(prog, _TESS_EVALUATION_SHADER,
                                           MGL_AIR_BUILTIN_LAYER | MGL_AIR_BUILTIN_VIEWPORT_INDEX)) {
                pflags |= 1u << 22;
            }
            if (prog->shader_slots[_FRAGMENT_SHADER]) {
                if (mglRenderFragmentNeedsPerSampleMSValues(prog)) {
                    pflags |= 1u << 18;
                }
                if (mglProgramStageUsesBuiltin(prog, _FRAGMENT_SHADER,
                                               MGL_AIR_BUILTIN_POST_DEPTH_COVERAGE)) {
                    pflags |= 1u << 19;
                }
                int fs_no_depth_flag = 0;
                if (mglProgramStageUsesBuiltin(prog, _FRAGMENT_SHADER,
                                               MGL_AIR_BUILTIN_FRAG_DEPTH)) {
                    if (cur_no_depth) {
                        fs_no_depth_flag = 1;
                        mglRenderEnsureProgramNoFragDepthFunction(prog);
                        pflags |= 1u << 23;
                    } else {
                        pflags |= 1u << 27;
                    }
                }
                if (mglProgramStageUsesBuiltin(prog, _FRAGMENT_SHADER,
                                               MGL_AIR_BUILTIN_FLAT_INPUT)) {
                    pflags |= 1u << 25;
                }
                if (cur_emul_a2c) {
                    mglRenderEnsureProgramAlphaToCoverageFunction(prog, fs_no_depth_flag);
                    pflags |= 1u << 26;
                }
                if (fe->blend.logic_op_enable && fe->blend.logic_op_key != 0ull) {
                    mglRenderEnsureProgramLogicOpFunction(prog, fe->blend.logic_op_key);
                }
                if (fe->blend.advanced_blend_eq > 0u && fe->blend.advanced_blend_eq <= 15u) {
                    mglRenderEnsureProgramAdvancedBlendFunction(
                        prog, fe->blend.advanced_blend_eq - 1u, fs_no_depth_flag);
                }
                if (cur_fp16_out) {
                    mglRenderEnsureProgramFp16ColorOutFunction(
                        prog, (ctx->fe_lod_bias_mask & 2u) ? 1 : 0,
                        (ctx->fe_lod_bias_mask & 8u) ? 1 : 0, fs_no_depth_flag);
                    pflags |= 1u << 29;
                }
            }
            tmp.flags = pflags;
        } else if (pipe) {
            uint32_t smask = 0u;
            uint32_t pflags = 1u << 0; /* separable */
            for (uint32_t s = 0u; s < MGL_ABI_MAX_STAGES && s < _MAX_SHADER_TYPES; s++) {
                Program *sp = pipe->stage_programs[s];
                if (sp && sp->shader_slots[s]) {
                    smask |= (1u << s);
                    const uint64_t spk = mglRenderProgramEnsureKey(sp);
                    tmp.executable_id[s] = spk != 0u
                        ? spk
                        : (((uint64_t)sp->name << 8) | (uint64_t)(s + 1u));
                }
            }
            if (smask & (1u << _GEOMETRY_SHADER)) pflags |= 1u << 1;
            if (smask & ((1u << _TESS_CONTROL_SHADER) | (1u << _TESS_EVALUATION_SHADER))) {
                pflags |= 1u << 2;
            }
            if (ctx->fe_lod_bias_mask & 1u) pflags |= 1u << 14;
            if (ctx->fe_lod_bias_mask & 2u) pflags |= 1u << 15;
            if (ctx->fe_lod_bias_mask & 4u) pflags |= 1u << 20;
            if (ctx->fe_lod_bias_mask & 8u) pflags |= 1u << 21;
            if ((pipe->stage_programs[_VERTEX_SHADER] &&
                 mglProgramStageUsesBuiltin(pipe->stage_programs[_VERTEX_SHADER], _VERTEX_SHADER,
                                            MGL_AIR_BUILTIN_LAYER | MGL_AIR_BUILTIN_VIEWPORT_INDEX)) ||
                (pipe->stage_programs[_TESS_EVALUATION_SHADER] &&
                 mglProgramStageUsesBuiltin(pipe->stage_programs[_TESS_EVALUATION_SHADER], _TESS_EVALUATION_SHADER,
                                            MGL_AIR_BUILTIN_LAYER | MGL_AIR_BUILTIN_VIEWPORT_INDEX))) {
                pflags |= 1u << 22;
            }
            if ((pipe->stage_programs[_VERTEX_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(
                     pipe->stage_programs[_VERTEX_SHADER], _VERTEX_SHADER)) ||
                (pipe->stage_programs[_FRAGMENT_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(
                     pipe->stage_programs[_FRAGMENT_SHADER], _FRAGMENT_SHADER)) ||
                (pipe->stage_programs[_TESS_CONTROL_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(
                     pipe->stage_programs[_TESS_CONTROL_SHADER], _TESS_CONTROL_SHADER)) ||
                (pipe->stage_programs[_TESS_EVALUATION_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(
                     pipe->stage_programs[_TESS_EVALUATION_SHADER], _TESS_EVALUATION_SHADER)) ||
                (pipe->stage_programs[_GEOMETRY_SHADER] &&
                 mglRenderProgramModuleNeedsBindlessHeap(
                     pipe->stage_programs[_GEOMETRY_SHADER], _GEOMETRY_SHADER))) {
                pflags |= 1u << 16;
            }
            if (pipe->stage_programs[_VERTEX_SHADER] &&
                pipe->stage_programs[_VERTEX_SHADER]->uses_shader_draw_params) {
                pflags |= 1u << 17;
            }
            if (pipe->stage_programs[_VERTEX_SHADER] &&
                pipe->stage_programs[_VERTEX_SHADER]->uses_point_size_params) {
                pflags |= 1u << 24;
            } else if (cur_point_size &&
                       pipe->stage_programs[_VERTEX_SHADER] &&
                       pipe->stage_programs[_VERTEX_SHADER]->shader_slots[_VERTEX_SHADER] &&
                       !(smask & (1u << _GEOMETRY_SHADER)) &&
                       !(smask & ((1u << _TESS_CONTROL_SHADER) | (1u << _TESS_EVALUATION_SHADER)))) {
                Program *vsp = pipe->stage_programs[_VERTEX_SHADER];
                mglRenderEnsureProgramPointSizeFunction(
                    vsp, (ctx->fe_lod_bias_mask & 1u) ? 1 : 0,
                    (ctx->fe_lod_bias_mask & 4u) ? 1 : 0);
                pflags |= 1u << 28;
                if (vsp->point_size_variant_uses_params) {
                    pflags |= 1u << 24;
                }
            }
            if (pipe->stage_programs[_FRAGMENT_SHADER] &&
                pipe->stage_programs[_FRAGMENT_SHADER]->shader_slots[_FRAGMENT_SHADER]) {
                Program *fsp = pipe->stage_programs[_FRAGMENT_SHADER];
                if (mglRenderFragmentNeedsPerSampleMSValues(fsp)) {
                    pflags |= 1u << 18;
                }
                if (mglProgramStageUsesBuiltin(fsp, _FRAGMENT_SHADER,
                                               MGL_AIR_BUILTIN_POST_DEPTH_COVERAGE)) {
                    pflags |= 1u << 19;
                }
                int fs_no_depth_flag = 0;
                if (mglProgramStageUsesBuiltin(fsp, _FRAGMENT_SHADER,
                                               MGL_AIR_BUILTIN_FRAG_DEPTH)) {
                    if (cur_no_depth) {
                        fs_no_depth_flag = 1;
                        mglRenderEnsureProgramNoFragDepthFunction(fsp);
                        pflags |= 1u << 23;
                    } else {
                        pflags |= 1u << 27;
                    }
                }
                if (mglProgramStageUsesBuiltin(fsp, _FRAGMENT_SHADER,
                                               MGL_AIR_BUILTIN_FLAT_INPUT)) {
                    pflags |= 1u << 25;
                }
                if (cur_emul_a2c) {
                    mglRenderEnsureProgramAlphaToCoverageFunction(fsp, fs_no_depth_flag);
                    pflags |= 1u << 26;
                }
                if (fe->blend.logic_op_enable && fe->blend.logic_op_key != 0ull) {
                    mglRenderEnsureProgramLogicOpFunction(fsp, fe->blend.logic_op_key);
                }
                if (fe->blend.advanced_blend_eq > 0u && fe->blend.advanced_blend_eq <= 15u) {
                    mglRenderEnsureProgramAdvancedBlendFunction(
                        fsp, fe->blend.advanced_blend_eq - 1u, fs_no_depth_flag);
                }
                if (cur_fp16_out) {
                    mglRenderEnsureProgramFp16ColorOutFunction(
                        fsp, (ctx->fe_lod_bias_mask & 2u) ? 1 : 0,
                        (ctx->fe_lod_bias_mask & 8u) ? 1 : 0, fs_no_depth_flag);
                    pflags |= 1u << 29;
                }
            }
            tmp.active_stage_mask = smask;
            tmp.flags = pflags;
        }
        mglFeCommitBlockIfChanged(fe, MGL_BLK_PROGRAM, &fe->program, &tmp, sizeof(tmp));
        ctx->fe_synced_prog = (void *)prog;
        ctx->fe_synced_pipe = (void *)pipe;
        ctx->fe_synced_prog_gen = cur_prog_gen;
        ctx->fe_synced_prog_rt_epoch = cur_rt_epoch;
        ctx->fe_synced_prog_lod_bias_mask = ctx->fe_lod_bias_mask;
        ctx->fe_synced_prog_no_depth = cur_no_depth;
        ctx->fe_synced_prog_emul_a2c = cur_emul_a2c;
        ctx->fe_synced_prog_point_size = cur_point_size;
        ctx->fe_synced_prog_fp16_color_out = cur_fp16_out;
        }
    }
    if (blk_mask & (1u << MGL_BLK_UNIFORMS)) {
        /* Plain uniforms are bound per-slot via MGLBlockResources
         * (_UNIFORM_CONSTANT_RES); slot 30 on FS is reserved for
         * MGL_ABI_FRAG_COORD_PARAMS_BUFFER_INDEX. Keep MGL_BLK_UNIFORMS
         * published as a zero-initialized singleton so we avoid double-packing
         * plain uniforms into the upload ring under 3 mutexes and forcing
         * 100% BlockPool misses on every glUniform*. */
        if (fe->current_sv.blk[MGL_BLK_UNIFORMS] == MGL_BLOCK_ID_INVALID) {
            MGLBlockUniforms tmp;
            memset(&tmp, 0, sizeof(tmp));
            mglFeCommitBlockIfChanged(fe, MGL_BLK_UNIFORMS, &fe->uniforms, &tmp, sizeof(tmp));
        }
    }
    if (blk_mask & (1u << MGL_BLK_FRAMEBUFFER)) {
        Framebuffer *fbo = (ctx->state.framebuffer);
        const uint64_t cur_fbo_gen = ctx->state.fe_fbo_gen;
        const uint32_t cur_rt_epoch = mglRenderRuntimeEpoch();
        const uint64_t cur_def_fb_epoch =
            !fbo ? mglRenderDefaultFramebufferEpoch() : 0ull;
        const bool need_drawable_check =
            (!fbo && ctx->platform_renderer_shell != NULL);
        const bool fbo_unchanged =
            (fe->current_sv.blk[MGL_BLK_FRAMEBUFFER] != MGL_BLOCK_ID_INVALID &&
             ctx->fe_synced_fbo == (void *)fbo &&
             ctx->fe_synced_fbo_gen == cur_fbo_gen &&
             ctx->fe_synced_fbo_rt_epoch == cur_rt_epoch &&
             (fbo != NULL ||
              (ctx->fe_synced_def_fb_epoch == cur_def_fb_epoch &&
               (!need_drawable_check ||
                (ctx->fe_synced_fbo_has_drawable &&
                 !mglRendererHasPendingDrawableSize(ctx->platform_renderer_shell))))));
        if (!fbo_unchanged) {
        MGLBlockFramebuffer tmp;
        memset(&tmp, 0, sizeof(tmp));
        bool synced_has_drawable = false;
        if (!fbo) {
            /* Acquire and publish the window drawable before a default-FBO
             * clear or draw is recorded so ReadPixels sees the same texture. */
            if (ctx && ctx->platform_renderer_shell) {
                void *renderer = ctx->platform_renderer_shell;
                mglRendererApplyPendingDrawableSize(renderer);
                void *tex = mglRendererDrawableTexture(renderer);
                if (!tex) {
                    mglRendererNextDrawable(renderer);
                    tex = mglRendererDrawableTexture(renderer);
                }
                if (tex) {
                    mglRenderSetDefaultFramebufferColorTexture(tex);
                    tmp.color[0].texture_id =
                        (MGLResourceId)mglRenderGetDrawableResourceId(tex);
                    synced_has_drawable = (tmp.color[0].texture_id != 0u);
                }
            }
            uint32_t def_w = 0u, def_h = 0u;
            mglRenderGetDefaultFramebufferSize(&def_w, &def_h);
            uint32_t def_flags = 1u;
            if (!glmDefaultFramebufferHasDepth(ctx)) {
                def_flags |= 2u;
            }
            if (!glmDefaultFramebufferHasStencil(ctx)) {
                def_flags |= 4u;
            }
            tmp.is_default_fbo = def_flags;
            tmp.width = def_w;
            tmp.height = def_h;
            tmp.draw_buffer_count = (uint32_t)((ctx->state.draw_buffer_count) > 0
                ? (ctx->state.draw_buffer_count) : 1);
            for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; i++) {
                tmp.draw_buffers[i] =
                    ((ctx->state.draw_buffers)[i] != GL_NONE) ? (uint8_t)i : 0xFFu;
            }
            if (!(ctx->caps).framebuffer_srgb) {
                tmp.color[0].pad[1] |= (1u << 1);
            }
        } else {
            tmp.is_default_fbo = 0u;
            tmp.width = (uint32_t)(fbo->default_width > 0 ? fbo->default_width : 0);
            tmp.height = (uint32_t)(fbo->default_height > 0 ? fbo->default_height : 0);
            const bool fbo_has_att = (fbo->color_attachment_bitfield != 0u ||
                                      fbo->depth.texture != 0u ||
                                      fbo->stencil.texture != 0u);
            tmp.samples = (!fbo_has_att && fbo->default_samples > 0)
                ? (uint16_t)fbo->default_samples : 0u;
            tmp.default_layers = (uint16_t)(fbo->default_layers > 0 ? fbo->default_layers : 0);
            tmp.color_attachment_mask = (uint32_t)fbo->color_attachment_bitfield;
            tmp.draw_buffer_count = (uint32_t)(fbo->draw_buffer_count > 0
                ? fbo->draw_buffer_count : 0);
            for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; i++) {
                if ((fbo->color_attachment_bitfield >> i) & 1u) {
                    const FBOAttachment *att = &fbo->color_attachments[i];
                    Texture *t = (att->textarget == GL_RENDERBUFFER)
                        ? (att->buf.rbo ? att->buf.rbo->tex : NULL)
                        : att->buf.tex;
                    mglStateMarkAttachmentRenderable(t);
                    tmp.color[i].texture_id =
                        (MGLResourceId)mglStateEnsureTextureResourceId(ctx, t);
                    tmp.color[i].level = att->level;
                    tmp.color[i].layer =
                        mglStateAttachmentSlice(t, att->textarget, att->layer);
                    tmp.color[i].layered = att->layered ? 1u : 0u;
                    if (t) {
                        uint32_t ns = 1u, sb = 0u;
                        (void)mglRenderTextureSampleParams(
                            (uint32_t)t->target, t->samples, &ns, &sb);
                        tmp.color[i].gl_format = (uint32_t)t->internalformat;
                        if (sb) tmp.color[i].pad[1] |= 1u;
                        if (!(ctx->caps).framebuffer_srgb) tmp.color[i].pad[1] |= (1u << 1);
                        if (tmp.width == 0u) tmp.width = t->width;
                        if (tmp.height == 0u) tmp.height = t->height;
                        if (ns > tmp.samples) tmp.samples = (uint16_t)ns;
                        if (t->samples > tmp.samples) tmp.samples = (uint16_t)t->samples;
                    }
                }
                GLenum db = fbo->draw_buffers[i];
                tmp.draw_buffers[i] =
                    (db >= GL_COLOR_ATTACHMENT0 &&
                     db < GL_COLOR_ATTACHMENT0 + MGL_ABI_MAX_COLOR_ATTACHMENTS)
                        ? (uint8_t)(db - GL_COLOR_ATTACHMENT0)
                        : 0xFFu;
            }
            if (fbo->depth.texture != 0u) {
                Texture *dt = (fbo->depth.textarget == GL_RENDERBUFFER)
                    ? (fbo->depth.buf.rbo ? fbo->depth.buf.rbo->tex : NULL)
                    : fbo->depth.buf.tex;
                mglStateMarkAttachmentRenderable(dt);
                tmp.depth.texture_id = (MGLResourceId)mglStateEnsureTextureResourceId(ctx, dt);
                tmp.depth.level = fbo->depth.level;
                tmp.depth.layer = mglStateAttachmentSlice(
                    dt, fbo->depth.textarget, fbo->depth.layer);
                tmp.depth.layered = fbo->depth.layered ? 1u : 0u;
                if (dt) {
                    uint32_t ns = 1u, sb = 0u;
                    (void)mglRenderTextureSampleParams(
                        (uint32_t)dt->target, dt->samples, &ns, &sb);
                    tmp.depth.gl_format = (uint32_t)dt->internalformat;
                    if (sb) tmp.depth.pad[1] |= 1u;
                    if (tmp.width == 0u) tmp.width = dt->width;
                    if (tmp.height == 0u) tmp.height = dt->height;
                    if (ns > tmp.samples) tmp.samples = (uint16_t)ns;
                    if (dt->samples > tmp.samples) tmp.samples = (uint16_t)dt->samples;
                }
            }
            if (fbo->stencil.texture != 0u) {
                Texture *st = (fbo->stencil.textarget == GL_RENDERBUFFER)
                    ? (fbo->stencil.buf.rbo ? fbo->stencil.buf.rbo->tex : NULL)
                    : fbo->stencil.buf.tex;
                mglStateMarkAttachmentRenderable(st);
                tmp.stencil.texture_id = (MGLResourceId)mglStateEnsureTextureResourceId(ctx, st);
                tmp.stencil.level = fbo->stencil.level;
                tmp.stencil.layer = mglStateAttachmentSlice(
                    st, fbo->stencil.textarget, fbo->stencil.layer);
                tmp.stencil.layered = fbo->stencil.layered ? 1u : 0u;
                if (st) {
                    uint32_t ns = 1u, sb = 0u;
                    (void)mglRenderTextureSampleParams(
                        (uint32_t)st->target, st->samples, &ns, &sb);
                    tmp.stencil.gl_format = (uint32_t)st->internalformat;
                    if (sb) tmp.stencil.pad[1] |= 1u;
                    if (tmp.width == 0u) tmp.width = st->width;
                    if (tmp.height == 0u) tmp.height = st->height;
                    if (ns > tmp.samples) tmp.samples = (uint16_t)ns;
                    if (st->samples > tmp.samples) tmp.samples = (uint16_t)st->samples;
                }
            }
        }
        mglFeCommitBlockIfChanged(fe, MGL_BLK_FRAMEBUFFER, &fe->framebuffer, &tmp, sizeof(tmp));
        ctx->fe_synced_fbo = (void *)fbo;
        ctx->fe_synced_fbo_gen = cur_fbo_gen;
        ctx->fe_synced_fbo_rt_epoch = cur_rt_epoch;
        ctx->fe_synced_def_fb_epoch =
            !fbo ? mglRenderDefaultFramebufferEpoch() : 0ull;
        ctx->fe_synced_fbo_has_drawable = synced_has_drawable;
        }
    }
}

#define ENABLE_CAP(_cap_)   (ctx->caps)._cap_ = true; break
#define DISABLE_CAP(_cap_)   (ctx->caps)._cap_ = false; break

static Framebuffer *mglGetSafeDrawFramebuffer(GLMContext ctx, const char *where);

static void mglSetAllBlendEnables(GLMContext ctx, GLboolean enabled)
{
    if (!ctx)
        return;

    for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->caps).blendi[i] = enabled ? GL_TRUE : GL_FALSE;
    }
    (ctx->caps).blend = enabled ? GL_TRUE : GL_FALSE;
}

static GLuint mglEffectiveMaxViewports(GLMContext ctx)
{
    GLuint max_viewports = ctx ? (ctx->state.var).max_viewports : 1u;
    if (max_viewports == 0u || max_viewports > MGL_MAX_VIEWPORTS)
        max_viewports = MGL_MAX_VIEWPORTS;
    return max_viewports ? max_viewports : 1u;
}

static void mglSetAllScissorEnables(GLMContext ctx, GLboolean enabled)
{
    if (!ctx)
        return;

    for (GLuint i = 0; i < MGL_MAX_VIEWPORTS; i++)
    {
        (ctx->caps).scissor_testi[i] = enabled ? GL_TRUE : GL_FALSE;
    }
    (ctx->caps).scissor_test = enabled ? GL_TRUE : GL_FALSE;
}

static void mglUpdateGlobalScissorEnableFromIndexZero(GLMContext ctx)
{
    if (!ctx)
        return;

    (ctx->caps).scissor_test = (ctx->caps).scissor_testi[0] ? GL_TRUE : GL_FALSE;
}

static Framebuffer *mglGetSafeDrawFramebuffer(GLMContext ctx, const char *where)
{
    Framebuffer *fbo;

    if (!ctx)
        return NULL;

    fbo = (ctx->state.framebuffer);
    if (!fbo)
        return NULL;

    /* Table membership implies live memory (framebuffers leave the table
     * before free), so no readability probe is needed on the hit path. */
    if (!mglObjectPointerLooksPlausible(fbo) ||
        !mglHashTableContainsData(&(ctx->objects.framebuffer_table), fbo))
    {
        fprintf(stderr, "MGL WARNING: %s dropping invalid draw framebuffer pointer %p\n",
                where ? where : "state",
                (void *)fbo);
        if ((ctx->state.readbuffer) == fbo)
            (ctx->state.readbuffer) = NULL;
        (ctx->state.framebuffer) = NULL;
        return NULL;
    }

    return fbo;
}

static void mglRecomputeGlobalBlendEnable(GLMContext ctx)
{
    GLboolean enabled = GL_FALSE;

    if (!ctx)
        return;

    for (GLuint i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        if ((ctx->caps).blendi[i])
        {
            enabled = GL_TRUE;
            break;
        }
    }

    (ctx->caps).blend = enabled;
}

static GLboolean mglClipDistanceIndex(GLMContext ctx, GLenum cap, GLuint *index)
{
    if (cap < GL_CLIP_DISTANCE0 || cap > GL_CLIP_DISTANCE7)
        return GL_FALSE;

    GLuint idx = (GLuint)(cap - GL_CLIP_DISTANCE0);
    GLuint limit = ctx ? (ctx->state.var).max_clip_distances : MAX_CLIP_DISTANCES;
    if (limit == 0 || limit > MAX_CLIP_DISTANCES)
        limit = MAX_CLIP_DISTANCES;
    if (idx >= limit)
        return GL_FALSE;

    if (index)
        *index = idx;
    return GL_TRUE;
}

void mglDisable(GLMContext ctx, GLenum cap)
{
    GLuint clipIndex = 0;

    if (mglClipDistanceIndex(ctx, cap, &clipIndex))
    {
        (ctx->caps).clip_distances[clipIndex] = GL_FALSE;
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
        return;
    }

    switch(cap)
    {
        case GL_BLEND:
            mglSetAllBlendEnables(ctx, GL_FALSE);
            break;
        case GL_LINE_SMOOTH: DISABLE_CAP(line_smooth);
        case GL_POLYGON_SMOOTH: DISABLE_CAP(polygon_smooth);
        case GL_CULL_FACE: DISABLE_CAP(cull_face);
        case GL_DEPTH_TEST: DISABLE_CAP(depth_test);
        case GL_STENCIL_TEST: DISABLE_CAP(stencil_test);
        case GL_DITHER: DISABLE_CAP(dither);
        case GL_SCISSOR_TEST:
            mglSetAllScissorEnables(ctx, GL_FALSE);
            break;
        case GL_COLOR_LOGIC_OP: DISABLE_CAP(color_logic_op);
        case GL_POLYGON_OFFSET_POINT: DISABLE_CAP(polygon_offset_point);
        case GL_POLYGON_OFFSET_LINE: DISABLE_CAP(polygon_offset_line);
        case GL_POLYGON_OFFSET_FILL: DISABLE_CAP(polygon_offset_fill);
        case GL_MULTISAMPLE: DISABLE_CAP(multisample);
        case GL_SAMPLE_ALPHA_TO_COVERAGE: DISABLE_CAP(sample_alpha_to_coverage);
        case GL_SAMPLE_ALPHA_TO_ONE: DISABLE_CAP(sample_alpha_to_one);
        case GL_SAMPLE_COVERAGE: DISABLE_CAP(sample_coverage);
        case GL_RASTERIZER_DISCARD: DISABLE_CAP(rasterizer_discard);
        case GL_FRAMEBUFFER_SRGB: DISABLE_CAP(framebuffer_srgb);
        case GL_PRIMITIVE_RESTART: DISABLE_CAP(primitive_restart);
        case GL_DEPTH_CLAMP: DISABLE_CAP(depth_clamp);
        case GL_TEXTURE_CUBE_MAP_SEAMLESS: DISABLE_CAP(texture_cube_map_seamless);
        case GL_SAMPLE_MASK: DISABLE_CAP(sample_mask);
        case GL_SAMPLE_SHADING: DISABLE_CAP(sample_shading);
        case GL_PRIMITIVE_RESTART_FIXED_INDEX: DISABLE_CAP(primitive_restart_fixed_index);
        case GL_DEBUG_OUTPUT_SYNCHRONOUS: DISABLE_CAP(debug_output_synchronous);
        case GL_DEBUG_OUTPUT: DISABLE_CAP(debug_output);
        case GL_PROGRAM_POINT_SIZE: DISABLE_CAP(program_point_size);
        case GL_BLEND_ADVANCED_COHERENT_KHR: DISABLE_CAP(blend_advanced_coherent);
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    if (cap == GL_BLEND ||
        cap == GL_COLOR_LOGIC_OP ||
        cap == GL_SAMPLE_ALPHA_TO_COVERAGE ||
        cap == GL_SAMPLE_ALPHA_TO_ONE) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    }
    if (cap == GL_DEPTH_TEST || cap == GL_STENCIL_TEST || cap == GL_FRAMEBUFFER_SRGB) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
        Framebuffer *fbo = mglGetSafeDrawFramebuffer(ctx, __FUNCTION__);
        if (fbo) {
            fbo->dirty_bits |= DIRTY_FBO_BINDING;
        }
    }
    mglContextSyncFeBlocks(ctx, mglCapFeBlockMask(cap));
}

void mglEnable(GLMContext ctx, GLenum cap)
{
    GLuint clipIndex = 0;

    if (mglClipDistanceIndex(ctx, cap, &clipIndex))
    {
        (ctx->caps).clip_distances[clipIndex] = GL_TRUE;
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
        return;
    }

    switch(cap)
    {
        case GL_BLEND:
            mglSetAllBlendEnables(ctx, GL_TRUE);
            break;
        case GL_LINE_SMOOTH: ENABLE_CAP(line_smooth);
        case GL_POLYGON_SMOOTH: ENABLE_CAP(polygon_smooth);
        case GL_CULL_FACE: ENABLE_CAP(cull_face);
        case GL_DEPTH_TEST: ENABLE_CAP(depth_test);
        case GL_STENCIL_TEST: ENABLE_CAP(stencil_test);
        case GL_DITHER: ENABLE_CAP(dither);
        case GL_SCISSOR_TEST:
            mglSetAllScissorEnables(ctx, GL_TRUE);
            break;
        case GL_COLOR_LOGIC_OP: ENABLE_CAP(color_logic_op);
        case GL_POLYGON_OFFSET_POINT: ENABLE_CAP(polygon_offset_point);
        case GL_POLYGON_OFFSET_LINE: ENABLE_CAP(polygon_offset_line);
        case GL_POLYGON_OFFSET_FILL: ENABLE_CAP(polygon_offset_fill);
        case GL_PROGRAM_POINT_SIZE: ENABLE_CAP(program_point_size);
        case GL_MULTISAMPLE: ENABLE_CAP(multisample);
        case GL_SAMPLE_ALPHA_TO_COVERAGE: ENABLE_CAP(sample_alpha_to_coverage);
        case GL_SAMPLE_ALPHA_TO_ONE: ENABLE_CAP(sample_alpha_to_one);
        case GL_SAMPLE_COVERAGE: ENABLE_CAP(sample_coverage);
        case GL_RASTERIZER_DISCARD: ENABLE_CAP(rasterizer_discard);
        case GL_FRAMEBUFFER_SRGB: ENABLE_CAP(framebuffer_srgb);
        case GL_PRIMITIVE_RESTART: ENABLE_CAP(primitive_restart);
        case GL_DEPTH_CLAMP: ENABLE_CAP(depth_clamp);
        case GL_TEXTURE_CUBE_MAP_SEAMLESS: ENABLE_CAP(texture_cube_map_seamless);
        case GL_SAMPLE_MASK: ENABLE_CAP(sample_mask);
        case GL_SAMPLE_SHADING: ENABLE_CAP(sample_shading);
        case GL_PRIMITIVE_RESTART_FIXED_INDEX: ENABLE_CAP(primitive_restart_fixed_index);
        case GL_DEBUG_OUTPUT_SYNCHRONOUS: ENABLE_CAP(debug_output_synchronous);
        case GL_DEBUG_OUTPUT: ENABLE_CAP(debug_output);
        case GL_BLEND_ADVANCED_COHERENT_KHR: ENABLE_CAP(blend_advanced_coherent);
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    if (cap == GL_BLEND ||
        cap == GL_COLOR_LOGIC_OP ||
        cap == GL_SAMPLE_ALPHA_TO_COVERAGE ||
        cap == GL_SAMPLE_ALPHA_TO_ONE) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    }
    if (cap == GL_DEPTH_TEST || cap == GL_STENCIL_TEST || cap == GL_FRAMEBUFFER_SRGB) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_FRAMEBUFFER);
        Framebuffer *fbo = mglGetSafeDrawFramebuffer(ctx, __FUNCTION__);
        if (fbo) {
            fbo->dirty_bits |= DIRTY_FBO_BINDING;
        }
    }
    mglContextSyncFeBlocks(ctx, mglCapFeBlockMask(cap));
}

void mglCullFace(GLMContext ctx, GLenum mode)
{
    switch(mode)
    {
        case GL_FRONT:
        case GL_BACK:
        case GL_FRONT_AND_BACK:
            (ctx->state.var).cull_face_mode = mode;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_RASTER);
}

void mglFrontFace(GLMContext ctx, GLenum mode)
{
    switch(mode)
    {
        case GL_CW:
        case GL_CCW:
            (ctx->state.var).front_face = mode;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_RASTER);
}

#define HINT(_target_) (ctx->misc.hints)._target_ = mode; break;
void mglHint(GLMContext ctx, GLenum target, GLenum mode)
{
    switch(target)
    {
        case GL_LINE_SMOOTH_HINT: HINT(line_smooth_hint);
        case GL_POLYGON_SMOOTH_HINT: HINT(polygon_smooth_hint)
        case GL_TEXTURE_COMPRESSION_HINT: HINT(texture_compression_hint);
        case GL_FRAGMENT_SHADER_DERIVATIVE_HINT: HINT(fragment_shader_derivative_hint);
            break;

        case 0x8192: /* GL_GENERATE_MIPMAP_HINT -- ES-only enum, not in glcorearb */
            /* GLES 3.2 keeps this one (it is the ES default hint target) and it
             * has no effect on this backend -- the hint only selects a mipmap
             * generation quality MGL does not vary.  Accept it instead of
             * rejecting an enum ES clients are allowed to pass. */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
}

void mglLineWidth(GLMContext ctx, GLfloat width)
{
    if (!mglFeValidatePositiveFloat(ctx ? ctx->fe_state : NULL, width,
                                    mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.var).line_width = width;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_MISC);
}

void mglPointSize(GLMContext ctx, GLfloat size)
{
    if (!mglFeValidatePositiveFloat(ctx ? ctx->fe_state : NULL, size,
                                    mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.var).point_size = size;
    ctx->builtin_uniform_state_epoch++;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_MISC);
}

void mglPolygonMode(GLMContext ctx, GLenum face, GLenum mode)
{
    if (face != GL_FRONT_AND_BACK)
    {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    switch(mode)
    {
        case GL_POINT:
        case GL_LINE:
        case GL_FILL:
            (ctx->state.var).polygon_mode = mode;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_RASTER);
}

void mglScissor(GLMContext ctx, GLint x, GLint y, GLsizei width, GLsizei height)
{
    if (!mglFeValidateScissorSize(ctx ? ctx->fe_state : NULL, width, height,
                                  mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.var).scissor_box[0] = x;
    (ctx->state.var).scissor_box[1] = y;
    (ctx->state.var).scissor_box[2] = width;
    (ctx->state.var).scissor_box[3] = height;
    for (int i = 0; i < MGL_MAX_VIEWPORTS; i++) {
        (ctx->state.scissor_box_array)[i][0] = x;
        (ctx->state.scissor_box_array)[i][1] = y;
        (ctx->state.scissor_box_array)[i][2] = width;
        (ctx->state.scissor_box_array)[i][3] = height;
    }
    (ctx->state.scissor_box_defined) = GL_TRUE;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_VIEWPORT);
}

void mglLogicOp(GLMContext ctx, GLenum opcode)
{
    switch(opcode)
    {
        case GL_CLEAR:
        case GL_SET:
        case GL_COPY:
        case GL_COPY_INVERTED:
        case GL_NOOP:
        case GL_AND:
        case GL_NAND:
        case GL_OR:
        case GL_NOR:
        case GL_XOR:
        case GL_EQUIV:
        case GL_INVERT:
        case GL_AND_REVERSE:
        case GL_AND_INVERTED:
        case GL_OR_REVERSE:
        case GL_OR_INVERTED:
            (ctx->state.var).logic_op_mode = opcode;
            (ctx->state.var).logic_op = opcode;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglStencilFunc(GLMContext ctx, GLenum func, GLint ref, GLuint mask)
{
    switch(func)
    {
        case GL_LEQUAL:
        case GL_GEQUAL:
        case GL_LESS:
        case GL_GREATER:
        case GL_EQUAL:
        case GL_NOTEQUAL:
        case GL_ALWAYS:
        case GL_NEVER:
            (ctx->state.var).stencil_func = func;
            (ctx->state.var).stencil_back_func = func;
            (ctx->state.var).stencil_ref = ref;
            (ctx->state.var).stencil_back_ref = ref;
            (ctx->state.var).stencil_value_mask = mask;
            (ctx->state.var).stencil_back_value_mask = mask;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}

static bool validStencilOpSeparate(GLMContext ctx, GLenum op)
{
    switch(op)
    {
        case GL_KEEP:
        case GL_ZERO:
        case GL_REPLACE:
        case GL_INCR:
        case GL_INCR_WRAP:
        case GL_DECR:
        case GL_DECR_WRAP:
        case GL_INVERT:
            return true;
    }

    return false;
}

void mglStencilOp(GLMContext ctx, GLenum fail, GLenum zfail, GLenum zpass)
{
    ERROR_CHECK_RETURN(validStencilOpSeparate(ctx, fail), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(validStencilOpSeparate(ctx, zfail), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(validStencilOpSeparate(ctx, zpass), GL_INVALID_ENUM);

    (ctx->state.var).stencil_fail = fail;
    (ctx->state.var).stencil_pass_depth_fail = zfail;
    (ctx->state.var).stencil_pass_depth_pass = zpass;
    (ctx->state.var).stencil_back_fail = fail;
    (ctx->state.var).stencil_back_pass_depth_fail = zfail;
    (ctx->state.var).stencil_back_pass_depth_pass = zpass;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}


void mglStencilMask(GLMContext ctx, GLuint mask)
{
    (ctx->state.var).stencil_writemask = mask;
    (ctx->state.var).stencil_back_writemask = mask;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}

void mglColorMask(GLMContext ctx, GLboolean red, GLboolean green, GLboolean blue, GLboolean alpha)
{
    if (!ctx) {
        return;
    }

    red = red ? GL_TRUE : GL_FALSE;
    green = green ? GL_TRUE : GL_FALSE;
    blue = blue ? GL_TRUE : GL_FALSE;
    alpha = alpha ? GL_TRUE : GL_FALSE;

    if (red == GL_FALSE || green == GL_FALSE || blue == GL_FALSE || alpha == GL_FALSE)
    {
        for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
        {
            (ctx->caps.use_color_mask[i]) = true;

            (ctx->state.var).color_writemask[i][0] = red;
            (ctx->state.var).color_writemask[i][1] = green;
            (ctx->state.var).color_writemask[i][2] = blue;
            (ctx->state.var).color_writemask[i][3] = alpha;

        }
    }
    else
    {
        for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
        {
            (ctx->caps.use_color_mask[i]) = false;

            (ctx->state.var).color_writemask[i][0] = GL_TRUE;
            (ctx->state.var).color_writemask[i][1] = GL_TRUE;
            (ctx->state.var).color_writemask[i][2] = GL_TRUE;
            (ctx->state.var).color_writemask[i][3] = GL_TRUE;
        }
    }

    // Metal color write masks are baked into MTLRenderPipelineState, not a
    // dynamic encoder state. Rebuild the pipeline whenever GL_COLOR_WRITEMASK
    // changes; otherwise a depth-only pass can poison later color draws.
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglDepthMask(GLMContext ctx, GLboolean flag)
{
    (ctx->state.var).depth_writemask = flag ? GL_TRUE : GL_FALSE;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}

void mglStencilOpSeparate(GLMContext ctx, GLenum face, GLenum sfail, GLenum dpfail, GLenum dppass)
{
    ERROR_CHECK_RETURN(validStencilOpSeparate(ctx, sfail), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(validStencilOpSeparate(ctx, dpfail), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(validStencilOpSeparate(ctx, dppass), GL_INVALID_ENUM);

    switch(face)
    {
        case GL_FRONT:
            (ctx->state.var).stencil_fail = sfail;
            (ctx->state.var).stencil_pass_depth_fail = dpfail;
            (ctx->state.var).stencil_pass_depth_pass = dppass;
            break;

        case GL_BACK:
            (ctx->state.var).stencil_back_fail = sfail;
            (ctx->state.var).stencil_back_pass_depth_fail = dpfail;
            (ctx->state.var).stencil_back_pass_depth_pass = dppass;
            break;

        case GL_FRONT_AND_BACK:
            (ctx->state.var).stencil_fail = sfail;
            (ctx->state.var).stencil_pass_depth_fail = dpfail;
            (ctx->state.var).stencil_pass_depth_pass = dppass;
            (ctx->state.var).stencil_back_fail = sfail;
            (ctx->state.var).stencil_back_pass_depth_fail = dpfail;
            (ctx->state.var).stencil_back_pass_depth_pass = dppass;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}

void mglStencilFuncSeparate(GLMContext ctx, GLenum face, GLenum func, GLint ref, GLuint mask)
{
    switch(func)
    {
        case GL_LEQUAL:
        case GL_GEQUAL:
        case GL_LESS:
        case GL_GREATER:
        case GL_EQUAL:
        case GL_NOTEQUAL:
        case GL_ALWAYS:
        case GL_NEVER:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    switch(face)
    {
        case GL_FRONT:
            (ctx->state.var).stencil_func = func;
            (ctx->state.var).stencil_ref = ref;
            (ctx->state.var).stencil_value_mask = mask;
            break;

        case GL_BACK:
            (ctx->state.var).stencil_back_func = func;
            (ctx->state.var).stencil_back_ref = ref;
            (ctx->state.var).stencil_back_value_mask = mask;
            break;

        case GL_FRONT_AND_BACK:
            (ctx->state.var).stencil_func = func;
            (ctx->state.var).stencil_ref = ref;
            (ctx->state.var).stencil_value_mask = mask;
            (ctx->state.var).stencil_back_func = func;
            (ctx->state.var).stencil_back_ref = ref;
            (ctx->state.var).stencil_back_value_mask = mask;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}

void mglStencilMaskSeparate(GLMContext ctx, GLenum face, GLuint mask)
{
    switch(face)
    {
        case GL_FRONT:
            (ctx->state.var).stencil_writemask = mask;
            break;

        case GL_BACK:
            (ctx->state.var).stencil_back_writemask = mask;
            break;

        case GL_FRONT_AND_BACK:
            (ctx->state.var).stencil_writemask = mask;
            (ctx->state.var).stencil_back_writemask = mask;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}

void mglDepthFunc(GLMContext ctx, GLenum func)
{
    switch(func)
    {
        case GL_LEQUAL:
        case GL_GEQUAL:
        case GL_LESS:
        case GL_GREATER:
        case GL_EQUAL:
        case GL_NOTEQUAL:
        case GL_ALWAYS:
        case GL_NEVER:
            (ctx->state.var).depth_func = func;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_DEPTH_STENCIL);
}

static GLdouble _clamp(GLdouble a)
{
    if (a < 0.0)
        a = 0.0;
    else if (a > 1.0)
        a = 1.0;

    return a;
}

void mglDepthRange(GLMContext ctx, GLdouble n, GLdouble f)
{
    n = _clamp(n);
    f = _clamp(f);

    (ctx->state.var).depth_range[0] = n;
    (ctx->state.var).depth_range[1] = f;
    for (int i = 0; i < MGL_MAX_VIEWPORTS; i++) {
        (ctx->state.depth_range_array)[i][0] = n;
        (ctx->state.depth_range_array)[i][1] = f;
    }
    ctx->builtin_uniform_state_epoch++;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_VIEWPORT);
}

void mglViewport(GLMContext ctx, GLint x, GLint y, GLsizei width, GLsizei height)
{
    if (!mglFeValidateViewportSize(ctx ? ctx->fe_state : NULL,
                                   (double)width, (double)height,
                                   mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.viewport)[0] = x;
    (ctx->state.viewport)[1] = y;
    (ctx->state.viewport)[2] = width;
    (ctx->state.viewport)[3] = height;
    /* GL 4.6 §13.6.1: Viewport() writes every viewport index. */
    for (int i = 0; i < MGL_MAX_VIEWPORTS; i++) {
        (ctx->state.viewport_array)[i][0] = (GLfloat)x;
        (ctx->state.viewport_array)[i][1] = (GLfloat)y;
        (ctx->state.viewport_array)[i][2] = (GLfloat)width;
        (ctx->state.viewport_array)[i][3] = (GLfloat)height;
    }
    /* First window-sized Viewport() is the attach: seed scissor to match
     * (§14.9.2) so a later surface size (CTS FBO 256) is not left at the
     * dummy CGL 1024×768 from context alloc. glScissor sets the flag. */
    if (!(ctx->state.scissor_box_defined)) {
        (ctx->state.var).scissor_box[0] = x;
        (ctx->state.var).scissor_box[1] = y;
        (ctx->state.var).scissor_box[2] = width;
        (ctx->state.var).scissor_box[3] = height;
        for (int i = 0; i < MGL_MAX_VIEWPORTS; i++) {
            (ctx->state.scissor_box_array)[i][0] = x;
            (ctx->state.scissor_box_array)[i][1] = y;
            (ctx->state.scissor_box_array)[i][2] = width;
            (ctx->state.scissor_box_array)[i][3] = height;
        }
        (ctx->state.scissor_box_defined) = GL_TRUE;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_VIEWPORT);
}

#define RET_CAP(_CAP_)  *enabled = (ctx->caps)._CAP_; return GL_TRUE

static inline const MGLFrontendState *mglStateFeRead(GLMContext ctx)
{
    return (ctx && ctx->fe_state) ? ctx->fe_state : NULL;
}

GLboolean mglGetCapState(GLMContext ctx, GLenum cap, GLboolean *enabled)
{
    GLuint clipIndex = 0;
    if (mglClipDistanceIndex(ctx, cap, &clipIndex))
    {
        *enabled = (ctx->caps).clip_distances[clipIndex];
        return GL_TRUE;
    }

    const MGLFrontendState *fe = mglStateFeRead(ctx);
    if (fe) {
        switch (cap) {
            case GL_BLEND: {
                GLboolean any_blend = GL_FALSE;
                for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; i++) {
                    if (fe->blend.attachments[i].enable) {
                        any_blend = GL_TRUE;
                        break;
                    }
                }
                *enabled = any_blend;
                return GL_TRUE;
            }
            case GL_COLOR_LOGIC_OP: *enabled = fe->blend.logic_op_enable ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_CULL_FACE: *enabled = (fe->raster.flags & (1u << 0)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_POLYGON_OFFSET_FILL: *enabled = (fe->raster.flags & (1u << 1)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_POLYGON_OFFSET_LINE: *enabled = (fe->raster.flags & (1u << 2)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_POLYGON_OFFSET_POINT: *enabled = (fe->raster.flags & (1u << 3)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_DEPTH_CLAMP: *enabled = (fe->raster.flags & (1u << 4)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_RASTERIZER_DISCARD: *enabled = (fe->raster.flags & (1u << 5)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_DEPTH_TEST: *enabled = fe->depth_stencil.depth_test_enable ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_STENCIL_TEST: *enabled = fe->depth_stencil.stencil_test_enable ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_SAMPLE_ALPHA_TO_COVERAGE: *enabled = (fe->blend.alpha_to_coverage_and_one & (1u << 0)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_SAMPLE_ALPHA_TO_ONE: *enabled = (fe->blend.alpha_to_coverage_and_one & (1u << 1)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_SCISSOR_TEST: *enabled = (fe->viewport.scissor_enable_mask & 1u) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_FRAMEBUFFER_SRGB: *enabled = (fe->misc.flags & (1u << 0)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_PROGRAM_POINT_SIZE: *enabled = (fe->misc.flags & (1u << 1)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_SAMPLE_SHADING: *enabled = (fe->misc.flags & (1u << 2)) ? GL_TRUE : GL_FALSE; return GL_TRUE;
            case GL_PRIMITIVE_RESTART: *enabled = fe->misc.primitive_restart_enable ? GL_TRUE : GL_FALSE; return GL_TRUE;
            default: break;
        }
    }

    switch(cap)
    {
        case GL_BLEND: RET_CAP(blend);
        case GL_COLOR_LOGIC_OP: RET_CAP(color_logic_op);
        case GL_CULL_FACE: RET_CAP(cull_face);
        case GL_DEPTH_CLAMP: RET_CAP(depth_clamp);
        case GL_DEBUG_OUTPUT: RET_CAP(debug_output);
        case GL_DEBUG_OUTPUT_SYNCHRONOUS: RET_CAP(debug_output_synchronous);
        case GL_DEPTH_TEST: RET_CAP(depth_test);
        case GL_DITHER: RET_CAP(dither);
        case GL_FRAMEBUFFER_SRGB: RET_CAP(framebuffer_srgb);
        case GL_LINE_SMOOTH: RET_CAP(line_smooth);
        case GL_MULTISAMPLE: RET_CAP(multisample);
        case GL_POLYGON_SMOOTH: RET_CAP(polygon_smooth);
        case GL_POLYGON_OFFSET_FILL: RET_CAP(polygon_offset_fill);
        case GL_POLYGON_OFFSET_LINE: RET_CAP(polygon_offset_line);
        case GL_POLYGON_OFFSET_POINT: RET_CAP(polygon_offset_point);
        case GL_PROGRAM_POINT_SIZE: RET_CAP(program_point_size);
        case GL_PRIMITIVE_RESTART: RET_CAP(primitive_restart);
        case GL_PRIMITIVE_RESTART_FIXED_INDEX: RET_CAP(primitive_restart_fixed_index);
        case GL_SAMPLE_ALPHA_TO_COVERAGE: RET_CAP(sample_alpha_to_coverage);
        case GL_SAMPLE_ALPHA_TO_ONE: RET_CAP(sample_alpha_to_one);
        case GL_SAMPLE_COVERAGE: RET_CAP(sample_coverage);
        case GL_SAMPLE_MASK: RET_CAP(sample_mask);
        case GL_SAMPLE_SHADING: RET_CAP(sample_shading);
        case GL_SCISSOR_TEST: RET_CAP(scissor_test);
        case GL_STENCIL_TEST: RET_CAP(stencil_test);
        case GL_TEXTURE_CUBE_MAP_SEAMLESS: RET_CAP(texture_cube_map_seamless);
        case GL_RASTERIZER_DISCARD: RET_CAP(rasterizer_discard);
        case GL_BLEND_ADVANCED_COHERENT_KHR: RET_CAP(blend_advanced_coherent);
    }

    return GL_FALSE;
}

GLboolean mglIsEnabled(GLMContext ctx, GLenum cap)
{
    GLboolean enabled = GL_FALSE;
    if (!mglGetCapState(ctx, cap, &enabled))
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, GL_FALSE);
    return enabled;
}

void mglEnablei(GLMContext ctx, GLenum target, GLuint index)
{
    if (!ctx)
        return;

    if (target == GL_BLEND)
    {
        if (index < MAX_COLOR_ATTACHMENTS)
        {
            (ctx->caps).blendi[index] = GL_TRUE;
            mglRecomputeGlobalBlendEnable(ctx);
            mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
            mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
            return;
        }

        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (target == GL_SCISSOR_TEST)
    {
        if (index < mglEffectiveMaxViewports(ctx))
        {
            (ctx->caps).scissor_testi[index] = GL_TRUE;
            if (index == 0)
                mglUpdateGlobalScissorEnableFromIndexZero(ctx);
            mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
            mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_VIEWPORT);
            return;
        }

        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    ERROR_RETURN(GL_INVALID_ENUM);
}

void mglDisablei(GLMContext ctx, GLenum target, GLuint index)
{
    if (!ctx)
        return;

    if (target == GL_BLEND)
    {
        if (index < MAX_COLOR_ATTACHMENTS)
        {
            (ctx->caps).blendi[index] = GL_FALSE;
            mglRecomputeGlobalBlendEnable(ctx);
            mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
            mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
            return;
        }

        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (target == GL_SCISSOR_TEST)
    {
        if (index < mglEffectiveMaxViewports(ctx))
        {
            (ctx->caps).scissor_testi[index] = GL_FALSE;
            if (index == 0)
                mglUpdateGlobalScissorEnableFromIndexZero(ctx);
            mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
            mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_VIEWPORT);
            return;
        }

        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    ERROR_RETURN(GL_INVALID_ENUM);
}

GLboolean mglIsEnabledi(GLMContext ctx, GLenum target, GLuint index)
{
    if (!ctx)
        return GL_FALSE;

    const MGLFrontendState *fe = mglStateFeRead(ctx);
    if (target == GL_BLEND)
    {
        if (index < MAX_COLOR_ATTACHMENTS)
        {
            if (fe && index < MGL_ABI_MAX_COLOR_ATTACHMENTS) {
                return fe->blend.attachments[index].enable ? GL_TRUE : GL_FALSE;
            }
            return (ctx->caps).blendi[index];
        }

        ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
    }

    if (target == GL_SCISSOR_TEST)
    {
        if (index < mglEffectiveMaxViewports(ctx))
        {
            if (fe && index < MGL_ABI_MAX_VIEWPORTS) {
                return ((fe->viewport.scissor_enable_mask >> index) & 1u) ? GL_TRUE : GL_FALSE;
            }
            return (ctx->caps).scissor_testi[index];
        }

        ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
    }

    ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
}

void mglClearDepthf(GLMContext ctx, GLfloat d)
{
    (ctx->state.var).depth_clear_value = _clamp(d);
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
}

void mglBlendColor(GLMContext ctx, GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha)
{
    (ctx->state.var).blend_color[0] = red;
    (ctx->state.var).blend_color[1] = green;
    (ctx->state.var).blend_color[2] = blue;
    (ctx->state.var).blend_color[3] = alpha;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

/* KHR_blend_equation_advanced extends BlendEquation(i) only; the
 * BlendEquationSeparate(i) <modeRGB>/<modeAlpha> lists are unchanged. */
static GLboolean mglIsBlendEquationMode(GLenum mode)
{
    switch (mode)
    {
        case GL_FUNC_ADD:
        case GL_FUNC_SUBTRACT:
        case GL_FUNC_REVERSE_SUBTRACT:
        case GL_MIN:
        case GL_MAX:
            return GL_TRUE;
        default:
            return mglAdvancedBlendEquationIndex(mode) >= 0 ? GL_TRUE
                                                            : GL_FALSE;
    }
}

void mglBlendEquation(GLMContext ctx, GLenum mode)
{
    if (!mglIsBlendEquationMode(mode))
    {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->state.var).blend_equation_rgb[i] = mode;
        (ctx->state.var).blend_equation_alpha[i] = mode;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglBlendEquationi(GLMContext ctx, GLuint buf, GLenum mode)
{
    if (!mglIsBlendEquationMode(mode))
    {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    if (!mglFeValidateBlendIndex(ctx ? ctx->fe_state : NULL, buf, MAX_COLOR_ATTACHMENTS,
                                 mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.var).blend_equation_rgb[buf] = mode;
    (ctx->state.var).blend_equation_alpha[buf] = mode;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglBlendEquationSeparatei(GLMContext ctx, GLuint buf, GLenum modeRGB, GLenum modeAlpha)
{
    switch(modeRGB)
    {
        case GL_FUNC_ADD:
        case GL_FUNC_SUBTRACT:
        case GL_FUNC_REVERSE_SUBTRACT:
        case GL_MIN:
        case GL_MAX:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(modeAlpha)
    {
        case GL_FUNC_ADD:
        case GL_FUNC_SUBTRACT:
        case GL_FUNC_REVERSE_SUBTRACT:
        case GL_MIN:
        case GL_MAX:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    if (!mglFeValidateBlendIndex(ctx ? ctx->fe_state : NULL, buf, MAX_COLOR_ATTACHMENTS,
                                 mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.var).blend_equation_rgb[buf] = modeRGB;
    (ctx->state.var).blend_equation_alpha[buf] = modeAlpha;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglBlendFunc(GLMContext ctx, GLenum sfactor, GLenum dfactor)
{
    switch(sfactor)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC_ALPHA_SATURATE:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(dfactor)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->state.var).blend_src_rgb[i] = sfactor;
        (ctx->state.var).blend_src_alpha[i] = sfactor;
        (ctx->state.var).blend_dst_rgb[i] = dfactor;
        (ctx->state.var).blend_dst_alpha[i] = dfactor;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglBlendFunci(GLMContext ctx, GLuint buf, GLenum sfactor, GLenum dfactor)
{
    switch(sfactor)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC_ALPHA_SATURATE:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(dfactor)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    if (!mglFeValidateBlendIndex(ctx ? ctx->fe_state : NULL, buf, MAX_COLOR_ATTACHMENTS,
                                 mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.var).blend_src_rgb[buf] = sfactor;
    (ctx->state.var).blend_src_alpha[buf] = sfactor;
    (ctx->state.var).blend_dst_rgb[buf] = dfactor;
    (ctx->state.var).blend_dst_alpha[buf] = dfactor;

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglBlendFuncSeparatei(GLMContext ctx, GLuint buf, GLenum srcRGB, GLenum dstRGB, GLenum srcAlpha, GLenum dstAlpha)
{
    switch(srcRGB)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC_ALPHA_SATURATE:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(dstRGB)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(srcAlpha)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC_ALPHA_SATURATE:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(dstAlpha)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    if (!mglFeValidateBlendIndex(ctx ? ctx->fe_state : NULL, buf, MAX_COLOR_ATTACHMENTS,
                                 mglStateFeErrorSink, ctx)) {
        return;
    }

    (ctx->state.var).blend_src_rgb[buf] = srcRGB;
    (ctx->state.var).blend_dst_rgb[buf] = dstRGB;
    (ctx->state.var).blend_src_alpha[buf] = srcAlpha;
    (ctx->state.var).blend_dst_alpha[buf] = dstAlpha;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglBlendEquationSeparate(GLMContext ctx, GLenum modeRGB, GLenum modeAlpha)
{
    switch(modeRGB)
    {
        case GL_FUNC_ADD:
        case GL_FUNC_SUBTRACT:
        case GL_FUNC_REVERSE_SUBTRACT:
        case GL_MIN:
        case GL_MAX:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(modeAlpha)
    {
        case GL_FUNC_ADD:
        case GL_FUNC_SUBTRACT:
        case GL_FUNC_REVERSE_SUBTRACT:
        case GL_MIN:
        case GL_MAX:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->state.var).blend_equation_rgb[i] = modeRGB;
        (ctx->state.var).blend_equation_alpha[i] = modeAlpha;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}


void mglGetPointerv(GLMContext ctx, GLenum pname, void **params)
{
    if (!params)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    switch (pname)
    {
        case GL_DEBUG_CALLBACK_FUNCTION:
            *params = (void *)ctx->debug_callback;
            return;
        case GL_DEBUG_CALLBACK_USER_PARAM:
            *params = (void *)ctx->debug_callback_user;
            return;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
}

void mglPolygonOffset(GLMContext ctx, GLfloat factor, GLfloat units)
{
    if (!ctx)
        return;

    (ctx->state.var).polygon_offset_factor = factor;
    (ctx->state.var).polygon_offset_units = units;
    (ctx->state.var).polygon_offset_clamp = 0.0f;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_RASTER);
}

void mglBlendFuncSeparate(GLMContext ctx, GLenum sfactorRGB, GLenum dfactorRGB, GLenum sfactorAlpha, GLenum dfactorAlpha)
{
    switch(sfactorRGB)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC_ALPHA_SATURATE:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(dfactorRGB)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(sfactorAlpha)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC_ALPHA_SATURATE:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    switch(dfactorAlpha)
    {
        case GL_ZERO:
        case GL_ONE:
        case GL_SRC_COLOR:
        case GL_ONE_MINUS_SRC_COLOR:
        case GL_DST_COLOR:
        case GL_ONE_MINUS_DST_COLOR:
        case GL_SRC_ALPHA:
        case GL_ONE_MINUS_SRC_ALPHA:
        case GL_DST_ALPHA:
        case GL_ONE_MINUS_DST_ALPHA:
        case GL_CONSTANT_COLOR:
        case GL_ONE_MINUS_CONSTANT_COLOR:
        case GL_CONSTANT_ALPHA:
        case GL_ONE_MINUS_CONSTANT_ALPHA:
        case GL_SRC1_COLOR:
        case GL_ONE_MINUS_SRC1_COLOR:
        case GL_SRC1_ALPHA:
        case GL_ONE_MINUS_SRC1_ALPHA:
            /* GL 4.0+ dual-source blending, requires dualSourceBlendingEnabled */
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        (ctx->state.var).blend_src_rgb[i] = sfactorRGB;
        (ctx->state.var).blend_dst_rgb[i] = dfactorRGB;
        (ctx->state.var).blend_src_alpha[i] = sfactorAlpha;
        (ctx->state.var).blend_dst_alpha[i] = dfactorAlpha;
    }

    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
    mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_BLEND);
}

void mglPointParameterf(GLMContext ctx, GLenum pname, GLfloat param)
{
    switch (pname)
    {
        case GL_POINT_FADE_THRESHOLD_SIZE:
            if (param < 0.0f)
                ERROR_RETURN(GL_INVALID_VALUE);
            else {
                (ctx->state.var).point_fade_threshold_size = param;
                ctx->builtin_uniform_state_epoch++;
            }
            return;
        case GL_POINT_SPRITE_COORD_ORIGIN:
            mglPointParameteri(ctx, pname, (GLint)param);
            return;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
}

void mglPointParameterfv(GLMContext ctx, GLenum pname, const GLfloat *params)
{
    if (!params)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglPointParameterf(ctx, pname, *params);
}

void mglPointParameteri(GLMContext ctx, GLenum pname, GLint param)
{
    switch (pname)
    {
        case GL_POINT_FADE_THRESHOLD_SIZE:
            mglPointParameterf(ctx, pname, (GLfloat)param);
            return;
        case GL_POINT_SPRITE_COORD_ORIGIN:
            if (param != GL_LOWER_LEFT && param != GL_UPPER_LEFT)
                ERROR_RETURN(GL_INVALID_ENUM);
            else {
                (ctx->state.var).point_sprite_coord_origin = (GLenum)param;
                mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
                mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_MISC);
            }
            return;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
}

void mglPointParameteriv(GLMContext ctx, GLenum pname, const GLint *params)
{
    if (!params)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglPointParameteri(ctx, pname, *params);
}
