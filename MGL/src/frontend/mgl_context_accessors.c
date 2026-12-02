/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Live MGLGlMachineState accessors for backend/lowering TUs that must not name
 * active_state. C/D: always read/write the embedded ctx->state.
 */

#include "glm_context.h"
#include "mgl_render_pass_ops_shared.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_render_pass_public.h"
#include "mgl_raster_orientation_state.h"
#include "mgl_dirty_bits.h"
#include "mgl_types_state.h"

#include <string.h>

void mglContextMarkDirtyAll(GLMContext ctx)
{
    if (ctx) {
        ctx->state.dirty_bits = DIRTY_ALL;
    }
}

void mglContextSetDirtyBits(GLMContext ctx, unsigned bits)
{
    if (ctx) {
        ctx->state.dirty_bits = bits;
    }
}

void mglContextOrDirtyBits(GLMContext ctx, unsigned bits)
{
    if (ctx) {
        ctx->state.dirty_bits |= bits;
    }
}

void mglContextAndNotDirtyBits(GLMContext ctx, unsigned clear_mask)
{
    if (ctx) {
        ctx->state.dirty_bits &= ~clear_mask;
    }
}

unsigned mglContextDirtyBits(GLMContext ctx)
{
    return ctx ? ctx->state.dirty_bits : 0u;
}

void mglContextMarkRendererDirtyBits(GLMContext ctx, unsigned bits)
{
    if (ctx) {
        mglMarkRendererDirtyBits(&ctx->state, (GLuint)bits);
    }
}

void mglContextMarkStateDirtyBits(GLMContext ctx, unsigned bits)
{
    if (ctx) {
        mglMarkStateDirtyBits(&ctx->state, (GLuint)bits);
    }
}

void mglContextSetDirtyBitsAll(GLMContext ctx)
{
    mglContextSetDirtyBits(ctx, DIRTY_ALL);
}

void mglContextInvalidateHashCachesForDirtyBits(GLMContext ctx, unsigned bits)
{
    if (ctx) {
        mglInvalidateStateHashCachesForDirtyBits(&ctx->state, (GLuint)bits);
    }
}

int mglContextHasLiveState(GLMContext ctx)
{
    return ctx ? 1 : 0;
}

TransformFeedback *mglContextTransformFeedback(GLMContext ctx)
{
    return ctx ? ctx->state.transform_feedback : NULL;
}

int mglContextRasterizerDiscardEnabled(GLMContext ctx)
{
    return (ctx && ctx->caps.rasterizer_discard) ? 1 : 0;
}

GLuint mglContextProgramName(GLMContext ctx)
{
    return ctx ? ctx->state.program_name : 0u;
}

Texture *mglContextActiveTexture(GLMContext ctx, unsigned unit)
{
    if (!ctx || unit >= TEXTURE_UNITS) {
        return NULL;
    }
    return ctx->state.active_textures[unit];
}

Texture *mglContextTextureUnitTexture(GLMContext ctx, unsigned unit,
                                      unsigned type_index)
{
    if (!ctx || unit >= TEXTURE_UNITS || type_index >= _MAX_TEXTURE_TYPES) {
        return NULL;
    }
    return ctx->state.texture_units[unit].textures[type_index];
}

Sampler *mglContextTextureSampler(GLMContext ctx, unsigned unit)
{
    if (!ctx || unit >= TEXTURE_UNITS) {
        return NULL;
    }
    return ctx->state.texture_samplers[unit];
}

unsigned mglContextActiveTextureMaskWord(GLMContext ctx, unsigned word)
{
    if (!ctx || word >= 4u) {
        return 0u;
    }
    return ctx->state.active_texture_mask[word];
}

void mglContextClearActiveTextureMaskBit(GLMContext ctx, unsigned unit)
{
    if (!ctx || unit >= TEXTURE_UNITS) {
        return;
    }
    const unsigned w = unit / 32u;
    const unsigned bit = unit % 32u;
    ctx->state.active_texture_mask[w] &= ~(1u << bit);
    mglInvalidateStateHashCachesForDirtyBits(&ctx->state, DIRTY_TEX_BINDING);
}

GLbitfield mglContextDefaultFboClearBitmask(GLMContext ctx)
{
    return ctx ? ctx->state.default_fbo_clear_bitmask : 0u;
}

void mglContextSetDefaultFboClearBitmask(GLMContext ctx, GLbitfield mask)
{
    if (ctx) {
        ctx->state.default_fbo_clear_bitmask = mask;
    }
}

void mglContextDefaultClearColor(GLMContext ctx, float out_rgba[4])
{
    if (!out_rgba) {
        return;
    }
    if (!ctx) {
        out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 0.0f;
        return;
    }
    for (int i = 0; i < 4; i++) {
        out_rgba[i] = (float)ctx->state.default_clear_color[i];
    }
}

double mglContextDepthClearValue(GLMContext ctx)
{
    return ctx ? ctx->state.var.depth_clear_value : 0.0;
}

GLint mglContextStencilClearValue(GLMContext ctx)
{
    return ctx ? ctx->state.var.stencil_clear_value : 0;
}

void mglContextSetDepthFunc(GLMContext ctx, GLenum func)
{
    if (ctx) {
        ctx->state.var.depth_func = func;
        mglMarkStateDirtyBits(&ctx->state, DIRTY_RENDER_STATE);
    }
}

void mglContextSetStencilFunc(GLMContext ctx, GLenum func)
{
    if (ctx) {
        ctx->state.var.stencil_func = func;
        mglMarkStateDirtyBits(&ctx->state, DIRTY_RENDER_STATE);
    }
}

void mglContextSetStencilBackFunc(GLMContext ctx, GLenum func)
{
    if (ctx) {
        ctx->state.var.stencil_back_func = func;
        mglMarkStateDirtyBits(&ctx->state, DIRTY_RENDER_STATE);
    }
}

void mglContextSetFrontFace(GLMContext ctx, GLenum face)
{
    if (ctx) {
        ctx->state.var.front_face = face;
        mglMarkStateDirtyBits(&ctx->state, DIRTY_RENDER_STATE);
    }
}

void mglContextSetPolygonMode(GLMContext ctx, GLenum mode)
{
    if (ctx) {
        ctx->state.var.polygon_mode = mode;
        mglMarkStateDirtyBits(&ctx->state, DIRTY_RENDER_STATE);
    }
}

void mglContextPatchDefaultLevels(GLMContext ctx, float outer[4], float inner[2])
{
    if (outer) {
        if (ctx) {
            for (int i = 0; i < 4; i++) {
                outer[i] = ctx->state.var.patch_default_outer_level[i];
            }
        } else {
            outer[0] = outer[1] = outer[2] = outer[3] = 1.0f;
        }
    }
    if (inner) {
        if (ctx) {
            inner[0] = ctx->state.var.patch_default_inner_level[0];
            inner[1] = ctx->state.var.patch_default_inner_level[1];
        } else {
            inner[0] = inner[1] = 1.0f;
        }
    }
}

GLuint mglContextPatchVertices(GLMContext ctx)
{
    if (!ctx) {
        return 1u;
    }
    GLuint n = (GLuint)ctx->state.var.patch_vertices;
    return n < 1u ? 1u : n;
}

BufferBaseTarget *mglContextXFBBufferBinding(GLMContext ctx, unsigned index)
{
    if (!ctx || index >= MAX_BINDABLE_BUFFERS) {
        return NULL;
    }
    return &ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[index];
}

Framebuffer *mglContextFramebuffer(GLMContext ctx)
{
    return ctx ? ctx->state.framebuffer : NULL;
}

Framebuffer *mglContextReadFramebuffer(GLMContext ctx)
{
    return ctx ? ctx->state.readbuffer : NULL;
}

GLenum mglContextDrawBuffer(GLMContext ctx)
{
    return ctx ? ctx->state.draw_buffer : 0u;
}

GLenum mglContextReadBuffer(GLMContext ctx)
{
    return ctx ? ctx->state.read_buffer : 0u;
}

int mglContextScissorTestEnabled(GLMContext ctx)
{
    return (ctx && ctx->caps.scissor_test) ? 1 : 0;
}

void mglContextScissorBox(GLMContext ctx, int32_t out_box[4])
{
    if (!out_box) {
        return;
    }
    if (!ctx) {
        out_box[0] = out_box[1] = out_box[2] = out_box[3] = 0;
        return;
    }
    out_box[0] = (int32_t)ctx->state.var.scissor_box[0];
    out_box[1] = (int32_t)ctx->state.var.scissor_box[1];
    out_box[2] = (int32_t)ctx->state.var.scissor_box[2];
    out_box[3] = (int32_t)ctx->state.var.scissor_box[3];
}

ImageUnit *mglContextImageUnit(GLMContext ctx, unsigned unit)
{
    if (!ctx || unit >= ctx->state.var.max_image_units) {
        return NULL;
    }
    return &ctx->state.image_units[unit];
}

GLuint mglContextMaxImageUnits(GLMContext ctx)
{
    return ctx ? ctx->state.var.max_image_units : 0u;
}

BufferMapList *mglContextVertexBufferMapList(GLMContext ctx)
{
    return ctx ? &ctx->state.vertex_buffer_map_list : NULL;
}

BufferMapList *mglContextFragmentBufferMapList(GLMContext ctx)
{
    return ctx ? &ctx->state.fragment_buffer_map_list : NULL;
}

BufferMapList *mglContextComputeBufferMapList(GLMContext ctx)
{
    return ctx ? &ctx->state.compute_buffer_map_list : NULL;
}

VertexArray *mglContextVAO(GLMContext ctx)
{
    return ctx ? ctx->state.vao : NULL;
}

int mglContextCurrentVertexAttrib(GLMContext ctx, unsigned attrib,
                                  float out_xyzw[4])
{
    if (!out_xyzw) {
        return 0;
    }
    if (!ctx || attrib >= MAX_ATTRIBS) {
        out_xyzw[0] = out_xyzw[1] = out_xyzw[2] = 0.0f;
        out_xyzw[3] = 1.0f;
        return 0;
    }
    const GLfloat *f = ctx->state.current_vertex_attrib[attrib].f;
    out_xyzw[0] = f[0];
    out_xyzw[1] = f[1];
    out_xyzw[2] = f[2];
    out_xyzw[3] = f[3];
    return 1;
}

float mglContextPointSize(GLMContext ctx)
{
    return ctx ? (float)ctx->state.var.point_size : 1.0f;
}

int mglContextProgramPointSizeEnabled(GLMContext ctx)
{
    return (ctx && ctx->caps.program_point_size) ? 1 : 0;
}

GLuint mglContextSampleMaskValue(GLMContext ctx)
{
    return ctx ? (GLuint)ctx->state.var.sample_mask_value : 0u;
}

GLuint mglContextMaxColorAttachments(GLMContext ctx)
{
    return ctx ? ctx->state.max_color_attachments : 0u;
}

GLsizei mglContextDrawBufferCount(GLMContext ctx)
{
    return ctx ? ctx->state.draw_buffer_count : 0;
}

GLenum mglContextDrawBufferAt(GLMContext ctx, unsigned slot)
{
    if (!ctx || slot >= (unsigned)ctx->state.draw_buffer_count ||
        slot >= MAX_COLOR_ATTACHMENTS) {
        return 0u;
    }
    return ctx->state.draw_buffers[slot];
}

int mglContextTargetStoresGLOrder(GLMContext ctx)
{
    return mglContextFramebuffer(ctx) != NULL ? 1 : 0;
}

void mglContextFillDepthStencilValues(GLMContext ctx,
                                      MGLRenderDepthStencilValues *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!ctx) {
        return;
    }
    const MGLGlMachineState *st = &ctx->state;
    out->depth_func = (uint32_t)st->var.depth_func;
    out->stencil_func = (uint32_t)st->var.stencil_func;
    out->stencil_fail = (uint32_t)st->var.stencil_fail;
    out->stencil_pass_depth_fail = (uint32_t)st->var.stencil_pass_depth_fail;
    out->stencil_pass_depth_pass = (uint32_t)st->var.stencil_pass_depth_pass;
    out->stencil_writemask = (uint32_t)st->var.stencil_writemask;
    out->stencil_value_mask = (uint32_t)st->var.stencil_value_mask;
    out->stencil_ref = (uint32_t)st->var.stencil_ref;
    out->stencil_back_func = (uint32_t)st->var.stencil_back_func;
    out->stencil_back_fail = (uint32_t)st->var.stencil_back_fail;
    out->stencil_back_pass_depth_fail =
        (uint32_t)st->var.stencil_back_pass_depth_fail;
    out->stencil_back_pass_depth_pass =
        (uint32_t)st->var.stencil_back_pass_depth_pass;
    out->stencil_back_writemask = (uint32_t)st->var.stencil_back_writemask;
    out->stencil_back_value_mask = (uint32_t)st->var.stencil_back_value_mask;
    out->stencil_back_ref = (uint32_t)st->var.stencil_back_ref;
    memcpy(out->blend_color, st->var.blend_color, sizeof(out->blend_color));
    out->depth_test = ctx->caps.depth_test ? 1u : 0u;
    out->stencil_test = ctx->caps.stencil_test ? 1u : 0u;
    out->depth_writemask = st->var.depth_writemask ? 1u : 0u;
    out->rasterizer_discard = ctx->caps.rasterizer_discard ? 1u : 0u;
}

void mglContextFillRasterOrientation(GLMContext ctx,
                                     MGLRasterOrientationPlan *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!ctx) {
        return;
    }
    *out = mglRasterOrientationForState(&ctx->state);
}

void mglContextFillRenderPassDrawStateView(GLMContext ctx,
                                           MGLRenderPassDrawStateView *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!ctx) {
        return;
    }
    const MGLGlMachineState *st = &ctx->state;
    out->draw_buffer = (uint32_t)st->draw_buffer;
    out->draw_buffer_count = (int32_t)st->draw_buffer_count;
    out->draw_buffers = (const uint32_t *)st->draw_buffers;
    out->max_color_attachments = st->max_color_attachments;
    out->depth_test = ctx->caps.depth_test ? 1 : 0;
    out->stencil_test = ctx->caps.stencil_test ? 1 : 0;
    out->has_stencil_format = 0;
}

void mglContextFillPipelineDescLiveView(GLMContext ctx,
                                        MGLPipelineDescLiveView *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!ctx) {
        return;
    }
    const MGLGlMachineState *st = &ctx->state;
    out->framebuffer = st->framebuffer;
    out->max_color_attachments = st->max_color_attachments;
    out->program_name = st->program_name;
    out->program_pipeline_binding = st->var.program_pipeline_binding;
    out->logic_op_mode = (GLenum)st->var.logic_op_mode;
    out->rasterizer_discard = ctx->caps.rasterizer_discard ? 1u : 0u;
    out->sample_alpha_to_coverage =
        ctx->caps.sample_alpha_to_coverage ? 1u : 0u;
    out->sample_alpha_to_one = ctx->caps.sample_alpha_to_one ? 1u : 0u;
    out->color_logic_op = ctx->caps.color_logic_op ? 1u : 0u;
    out->framebuffer_srgb = ctx->caps.framebuffer_srgb ? 1u : 0u;
    {
        const uint32_t n = st->max_color_attachments < MAX_COLOR_ATTACHMENTS
                               ? st->max_color_attachments
                               : (uint32_t)MAX_COLOR_ATTACHMENTS;
        for (uint32_t i = 0; i < n; i++) {
            out->blendi[i] = ctx->caps.blendi[i] ? 1u : 0u;
        }
    }
}

void mglContextFillRtWriteMarkView(GLMContext ctx, MGLRtWriteMarkView *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!ctx) {
        return;
    }
    const MGLGlMachineState *st = &ctx->state;
    out->framebuffer = st->framebuffer;
    out->depth_test = ctx->caps.depth_test ? 1u : 0u;
    out->depth_writemask = st->var.depth_writemask ? 1u : 0u;
    out->stencil_test = ctx->caps.stencil_test ? 1u : 0u;
    out->stencil_writemask = st->var.stencil_writemask;
    out->stencil_back_writemask = st->var.stencil_back_writemask;
}

void mglContextApplyPassSetupView(GLMContext ctx,
                                  const MGLRenderPassBatchSyncView *view,
                                  MGLPassSetupSaved *saved)
{
    if (!ctx || !view || !saved) {
        return;
    }
    MGLGlMachineState *st = &ctx->state;
    saved->framebuffer = st->framebuffer;
    saved->draw_buffer = st->draw_buffer;
    saved->draw_buffer_count = st->draw_buffer_count;
    memcpy(saved->draw_buffers, st->draw_buffers, sizeof(saved->draw_buffers));
    saved->depth_test = ctx->caps.depth_test ? 1u : 0u;
    saved->stencil_test = ctx->caps.stencil_test ? 1u : 0u;
    saved->blend = ctx->caps.blend ? 1u : 0u;
    saved->framebuffer_srgb = ctx->caps.framebuffer_srgb ? 1u : 0u;

    st->framebuffer = (Framebuffer *)view->framebuffer;
    st->draw_buffer = (GLenum)view->draw_buffer;
    st->draw_buffer_count = (GLsizei)view->draw_buffer_count;
    if (view->draw_buffers) {
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
            st->draw_buffers[i] = (GLenum)view->draw_buffers[i];
        }
    }
    ctx->caps.depth_test = view->depth_test ? true : false;
    ctx->caps.stencil_test = view->stencil_test ? true : false;
    ctx->caps.blend = view->blend ? true : false;
    ctx->caps.framebuffer_srgb = view->framebuffer_srgb ? true : false;
}

void mglContextRestorePassSetup(GLMContext ctx, const MGLPassSetupSaved *saved)
{
    if (!ctx || !saved) {
        return;
    }
    MGLGlMachineState *st = &ctx->state;
    st->framebuffer = saved->framebuffer;
    st->draw_buffer = saved->draw_buffer;
    st->draw_buffer_count = saved->draw_buffer_count;
    memcpy(st->draw_buffers, saved->draw_buffers, sizeof(st->draw_buffers));
    ctx->caps.depth_test = saved->depth_test ? true : false;
    ctx->caps.stencil_test = saved->stencil_test ? true : false;
    ctx->caps.blend = saved->blend ? true : false;
    ctx->caps.framebuffer_srgb = saved->framebuffer_srgb ? true : false;
}

int mglContextLoadBlendLiveSlots(GLMContext ctx, MGLBlendLiveSlot *slots,
                                 int max_slots)
{
    if (!ctx || !slots || max_slots <= 0) {
        return 0;
    }
    const int n =
        max_slots < MAX_COLOR_ATTACHMENTS ? max_slots : MAX_COLOR_ATTACHMENTS;
    const MGLGlMachineState *st = &ctx->state;
    for (int i = 0; i < n; i++) {
        slots[i].blend_src_rgb = st->var.blend_src_rgb[i];
        slots[i].blend_src_alpha = st->var.blend_src_alpha[i];
        slots[i].blend_dst_rgb = st->var.blend_dst_rgb[i];
        slots[i].blend_dst_alpha = st->var.blend_dst_alpha[i];
        slots[i].blend_equation_rgb = st->var.blend_equation_rgb[i];
        slots[i].blend_equation_alpha = st->var.blend_equation_alpha[i];
        slots[i].use_color_mask = ctx->caps.use_color_mask[i] ? 1u : 0u;
        for (int c = 0; c < 4; c++) {
            slots[i].color_writemask[c] =
                st->var.color_writemask[i][c] ? 1u : 0u;
        }
    }
    return n;
}

void mglContextStoreBlendLiveSlots(GLMContext ctx, const MGLBlendLiveSlot *slots,
                                   int slot_count, int repaired)
{
    if (!ctx || !slots || slot_count <= 0) {
        return;
    }
    MGLGlMachineState *st = &ctx->state;
    const int n =
        slot_count < MAX_COLOR_ATTACHMENTS ? slot_count : MAX_COLOR_ATTACHMENTS;
    for (int i = 0; i < n; i++) {
        st->var.blend_src_rgb[i] = slots[i].blend_src_rgb;
        st->var.blend_src_alpha[i] = slots[i].blend_src_alpha;
        st->var.blend_dst_rgb[i] = slots[i].blend_dst_rgb;
        st->var.blend_dst_alpha[i] = slots[i].blend_dst_alpha;
        st->var.blend_equation_rgb[i] = slots[i].blend_equation_rgb;
        st->var.blend_equation_alpha[i] = slots[i].blend_equation_alpha;
        ctx->caps.use_color_mask[i] = slots[i].use_color_mask ? true : false;
        for (int c = 0; c < 4; c++) {
            st->var.color_writemask[i][c] =
                slots[i].color_writemask[c] ? GL_TRUE : GL_FALSE;
        }
    }
    if (repaired) {
        mglMarkStateDirtyBits(st, DIRTY_RENDER_STATE);
    }
}
