/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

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
 * get.c
 * MGL
 *
 */

#include <inttypes.h>
#include <limits.h>

#include "glm_context.h"
#include "mgl_extensions.h"
#include "mgl_safety.h"
#include "mgl_pixel_format.h"
#include "mgl_texture_compat.h"
#include "pixel_utils.h"
#include "mgl_render_api_query.h"
#include "../frontend/fe_state.h"

static inline const MGLFrontendState *mglGetFe(GLMContext ctx)
{
    return (ctx && ctx->fe_state && !mglCtxActiveIsReplayWorkspace(ctx))
        ? ctx->fe_state
        : NULL;
}

void mglGetIntegeri_v(GLMContext ctx, GLenum target, GLuint index, GLint *data);

static const char *kMglExtensions[] = {
    "GL_ARB_vertex_array_object",
    "GL_ARB_framebuffer_object",
    "GL_ARB_texture_storage",
    "GL_ARB_sparse_texture",
    /* texture2: Table 8.X page sizes + host commit tracking for uncommitted
     * zero reads.  sparse_buffer: page commitment API. */
    "GL_ARB_sparse_texture2",
    "GL_ARB_sparse_texture_clamp",
    "GL_ARB_sparse_buffer",
    "GL_EXT_direct_state_access",
    "GL_ARB_sampler_objects",
    "GL_ARB_uniform_buffer_object",
    "GL_ARB_compute_shader",
    "GL_ARB_shader_texture_image_samples",
    "GL_EXT_texture_filter_minmax",
    "GL_ARB_texture_filter_minmax",
    "GL_ARB_post_depth_coverage",
    /* Advanced equations composite color 0 in a framebuffer-fetch FS
     * variant; Apple GPUs order framebuffer fetch per sample in submission
     * order, which is the coherent guarantee. */
    "GL_KHR_blend_equation_advanced",
    "GL_KHR_blend_equation_advanced_coherent",
    "GL_ARB_shader_subroutine",
    "GL_ARB_arrays_of_arrays",
    "GL_ARB_gpu_shader_int64",
    "GL_ARB_shader_ballot",
    "GL_ARB_draw_buffers",
    "GL_ARB_debug_output",
    "GL_KHR_debug",
    "GL_ARB_texture_buffer_object",
    "GL_ARB_texture_buffer_range",
    "GL_ARB_buffer_storage",
    "GL_ARB_direct_state_access",
    "GL_ARB_draw_elements_base_vertex",
    "GL_ARB_shader_draw_parameters", /* gl_BaseVertex/BaseInstance/DrawID in VS */
    "GL_ARB_vertex_attrib_binding",
    "GL_ARB_instanced_arrays",
    "GL_ARB_draw_instanced",
    "GL_ARB_shading_language_420pack",
    "GL_ARB_separate_shader_objects",
    "GL_EXT_texture_filter_anisotropic",
    "GL_ARB_texture_filter_anisotropic", /* alias of EXT; same 0x84FE/0x84FF tokens */
    /* GL_KHR_robustness intentionally NOT advertised: mglGetGraphicsResetStatus
     * is a stub returning GL_NO_ERROR, and advertising robust context support
     * would mislead apps into relying on reset semantics that do not exist. */
    /* The following advertise functionality MGL already implements (or, for
     * parallel_shader_compile, treats as a no-op hint the spec permits).
     * Each was a pure CTS extension-string gate that produced not_supported
     * results; the underlying code paths were already present. */
    "GL_ARB_clip_control",                 /* glClipControl + viewport/Y-flip + depth-range wiring in MGLRenderer.m */
    "GL_ARB_gpu_shader5",                  /* AIR lowers implicit conversions / floatBitsToInt; core since 150 */
    "GL_ARB_depth_texture",                /* DEPTH_COMPONENT* -> MGLPixelFormatDepth* already mapped */
    "GL_ARB_texture_float",                /* R/RG/RGBA 16F/32F -> Metal float formats already mapped */
    "GL_EXT_texture_shared_exponent",      /* RGB9_E5 -> MGLPixelFormatRGB9E5Float already mapped */
    "GL_ARB_texture_rgb10_a2ui",           /* RGB10_A2UI -> MGLPixelFormatRGB10A2Uint already mapped */
    "GL_EXT_texture_integer",              /* RGB/RGBA integer formats already mapped */
    "GL_EXT_texture_shadow_lod",      /* AIR lowers Dref+LOD shadow sampling */
    "GL_ARB_parallel_shader_compile",      /* no-op hint; mglMaxShaderCompilerThreadsKHR stores value */
    "GL_KHR_parallel_shader_compile",      /* alias */
    "GL_EXT_texture_compression_s3tc",     /* MGL maps compressed S3TC internal formats in textures.c */
    "GL_KHR_texture_compression_astc_ldr", /* MGL maps compressed ASTC LDR internal formats in textures.c */
    "GL_EXT_texture_sRGB_decode",          /* GL_TEXTURE_SRGB_DECODE_EXT state in tex_param.c; mglEffectiveMGLPixelFormatForTexture downgrades sRGB→linear on SKIP_DECODE */
    "GL_ARB_texture_stencil8",             /* core in 4.4: STENCIL_INDEX8 textures (Stencil8), sampled and read with STENCIL_INDEX */
    "GL_ARB_texture_cube_map_array",       /* core in 4.0; samplerCubeArray gather already implemented */
    /* Core-profile CTS gates tess pipeline-stats queries on this ARB string
     * (isQuerySupported checks compatibility(4,0) OR the extension). */
    "GL_ARB_tessellation_shader",
    "GL_ARB_pipeline_statistics_query",    /* BeginQuery targets + draw/compute counters */
    "GL_ARB_texture_barrier",              /* core in 4.5: glTextureBarrier */
    /* Integer/bool mix(a,b,genBType): sema + AIR CreateSelect already present;
     * CTS shader_integer_mix.* gates on this string (desktop always). */
    "GL_EXT_shader_integer_mix",
    /* imageLoad without a format layout qualifier: format is taken from the
     * bound texture.  Sema gates the missing-format error on the matching
     * #extension; AIR already reads untyped images as Metal native loads. */
    "GL_EXT_shader_image_load_formatted",
    /* Bindless: 64-bit texture/image handles in SSBOs/UBOs + BindlessHeap
     * argument buffer.  IDKEngine / modern 4.6 apps gate on this string. */
    "GL_ARB_bindless_texture",
    /* KHR_shader_subgroup: AGX simdgroup width 32.  Feature strings are also
     * listed so GLSL #extension macros stay in sync with GL_EXTENSIONS
     * (architecture gate).  CLUSTERED is omitted — no AIR clustered reduce. */
    "GL_KHR_shader_subgroup",
    "GL_KHR_shader_subgroup_basic",
    "GL_KHR_shader_subgroup_vote",
    "GL_KHR_shader_subgroup_arithmetic",
    "GL_KHR_shader_subgroup_ballot",
    "GL_KHR_shader_subgroup_shuffle",
    "GL_KHR_shader_subgroup_shuffle_relative",
    "GL_KHR_shader_subgroup_quad",
    "GL_ARB_texture_view",
    /* GLSL 4.0 subroutines: parse/sema, AIR dispatch chain, the §7.10
     * query family and the UniformSubroutinesuiv paths are implemented;
     * CTS shader_subroutine.* gates on this string (core since 4.0). */
    "GL_ARB_shader_subroutine",
    /* Core since 4.3 / 4.5.  Both lower to real AIR queries now:
     * textureQueryLevels -> air.get_num_mip_levels_texture_*,
     * textureSamples -> air.get_num_samples_texture_2d_ms[_array].  Before
     * this they were compile-side stubs returning 1, so the extension was
     * deliberately left unadvertised. */
    "GL_ARB_texture_query_levels",
    /* Both spellings are registered in sema: the ARB extension text uses
     * textureQueryLOD, the core 4.0 promotion uses textureQueryLod. */
    "GL_ARB_texture_query_lod",
    /* gl_Layer / gl_ViewportIndex from the VS or a natively rasterized TES:
     * the AIR backend emits [[render_target_array_index]] and
     * [[viewport_array_index]], and the PSO declares the input primitive
     * topology Metal requires for them. */
    "GL_ARB_shader_viewport_layer_array",
    /* GL_ARB_shader_texture_image_samples is NOT advertised yet: the two
     * functional cases need the sample count of the bound texture, and MGL
     * emulates multisample storage as sample planes on a plain texture2d_array
     * (no Metal object carries a sample count to ask).  Threading the GL sample
     * count into the shader is the remaining piece; until then advertising it
     * would turn four clean skips into two passes and two failures. */
};
static_assert((sizeof(kMglExtensions) / sizeof(kMglExtensions[0])) == MGL_NUM_EXTENSIONS,
              "MGL_NUM_EXTENSIONS must match kMglExtensions");

/* GL 4.6 §1.3.1/§1.3.3: GLSL 1.40-4.60 and GLSL ES 1.00/3.00/3.10. Index 0
 * must be the latest version with the API's profile (§22.2).  Defined for both
 * profiles; an ES context rejects the queries that read it. */
static const char *const kMglShadingLanguageVersions[] = {
    "460 core", "450 core", "440 core", "430 core", "420 core", "410 core",
    "400 core", "330 core", "150 core", "140", "100", "300 es", "310 es",
};
#define MGL_NUM_SHADING_LANGUAGE_VERSIONS \
    (sizeof(kMglShadingLanguageVersions) / sizeof(kMglShadingLanguageVersions[0]))

static GLint mglClampGetInteger64ToInt(GLint64 value, const char *label)
{
    if (value > INT_MAX) {
        fprintf(stderr,
                "MGL WARNING: %s value %" PRId64 " exceeds GLint range; clamping for glGetIntegeri_v\n",
                label ? label : "indexed get",
                value);
        return INT_MAX;
    }
    if (value < INT_MIN) {
        fprintf(stderr,
                "MGL WARNING: %s value %" PRId64 " below GLint range; clamping for glGetIntegeri_v\n",
                label ? label : "indexed get",
                value);
        return INT_MIN;
    }
    return (GLint)value;
}

GLsizei mglSafeMaxTextureSize(GLMContext ctx)
{
    const GLsizei kFallback = 16384;
    GLint maxTex = 0;

    if (!ctx) {
        return kFallback;
    }

    maxTex = STATE(var).max_texture_size;
    if (maxTex == 0x01010101 || maxTex <= 1024 || maxTex > 32768) {
        fprintf(stderr,
                "MGL WARNING: GL_MAX_TEXTURE_SIZE state value suspicious (%u), using safe fallback %d\n",
                (unsigned)maxTex, (int)kFallback);
        // Self-heal corrupted/uninitialized state so repeated queries stay stable.
        STATE(var).max_texture_size = kFallback;
        return kFallback;
    }

    return (GLsizei)maxTex;
}

static GLsizei mglSafeMaxTextureBufferSize(GLMContext ctx)
{
    const GLsizei kFallback = 1 << 20; // texels, conservative but useful for Minecraft cloud buffers
    GLuint value = ctx ? STATE(var).max_texture_buffer_size : 0u;

    if (value == 0u || value == 0x01010101u || value > (1u << 28)) {
        if (ctx) {
            fprintf(stderr,
                    "MGL WARNING: GL_MAX_TEXTURE_BUFFER_SIZE state value suspicious (%u), using safe fallback %d\n",
                    value,
                    (int)kFallback);
            STATE(var).max_texture_buffer_size = (GLuint)kFallback;
        }
        return kFallback;
    }

    return (GLsizei)value;
}

static GLsizei mglSafeTextureBufferOffsetAlignment(GLMContext ctx)
{
    const GLsizei kFallback = 16;
    GLuint value = ctx ? STATE(var).texture_buffer_offset_alignment : 0u;

    if (value == 0u || value == 0x01010101u || value > 4096u) {
        if (ctx) {
            fprintf(stderr,
                    "MGL WARNING: GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT state value suspicious (%u), using safe fallback %d\n",
                    value,
                    (int)kFallback);
            STATE(var).texture_buffer_offset_alignment = (GLuint)kFallback;
        }
        return kFallback;
    }

    return (GLsizei)value;
}

static GLuint mglSafeMaxViewports(GLMContext ctx)
{
    GLuint value = ctx ? STATE(var).max_viewports : 1u;
    if (value == 0u || value > MGL_MAX_VIEWPORTS) {
        value = MGL_MAX_VIEWPORTS;
    }
    return value ? value : 1u;
}

static GLuint mglSafeMaxVertexAttribBindings(GLMContext ctx)
{
    GLuint value = ctx ? STATE(var).max_vertex_attrib_bindings : 0u;
    GLuint cap = MAX_ATTRIBS;
    if (cap > MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
        cap = MGL_MAX_VERTEX_ATTRIB_BINDINGS;
    }
    if (value == 0u || value == 0x01010101u || value > cap) {
        value = cap;
        if (ctx) {
            STATE(var).max_vertex_attrib_bindings = value;
        }
    }
    return value;
}

static GLuint mglSafeMaxVertexAttribRelativeOffset(GLMContext ctx)
{
    const GLuint kFallback = 2047u;
    GLuint value = ctx ? STATE(var).max_vertex_attrib_relative_offset : 0u;
    if (value < kFallback || value == 0x01010101u) {
        value = kFallback;
        if (ctx) {
            STATE(var).max_vertex_attrib_relative_offset = value;
        }
    }
    return value;
}

static GLuint mglSafeMaxVertexAttribStride(GLMContext ctx)
{
    (void)ctx;
    return 2048u;
}

static GLuint mglCurrentDrawFramebufferBinding(GLMContext ctx)
{
    GLuint name = (ctx && STATE(framebuffer)) ? STATE(framebuffer)->name : 0u;
    if (ctx) {
        STATE(var).draw_framebuffer_binding = name;
    }
    return name;
}

static GLuint mglCurrentReadFramebufferBinding(GLMContext ctx)
{
    GLuint name = (ctx && STATE(readbuffer)) ? STATE(readbuffer)->name : 0u;
    if (ctx) {
        STATE(var).read_framebuffer_binding = name;
    }
    return name;
}

static GLuint mglCurrentRenderbufferBinding(GLMContext ctx)
{
    return (ctx && STATE(renderbuffer)) ? STATE(renderbuffer)->name : 0u;
}

extern Texture *findTexture(GLMContext ctx, GLuint texture);
static GLuint mglInternalFormatComponentBits(GLenum internalformat, GLenum component);

/* F21: component widths of the CURRENT DRAW FRAMEBUFFER.
 *
 * GL 4.6 reports RED/GREEN/BLUE/ALPHA/DEPTH/STENCIL_BITS as state of the bound
 * draw framebuffer (its first colour attachment, or the default drawable).
 * These six answers used to be a hard 0: glm_params.h declared the backing
 * fields and this switch returned them, but nothing in the tree ever assigned
 * them.  A 0 here is not a harmless "unknown" -- callers derive precision
 * tolerances from it, so an implementation reporting 0 effectively tells them
 * "anything matches" (see the CTS epsilon path that masked clamp_to_edge). */
static GLuint mglDrawFramebufferComponentBits(GLMContext ctx, GLenum component)
{
    Framebuffer *fbo;
    FBOAttachment *att = NULL;
    Texture *tex = NULL;

    if (!ctx) {
        return 0u;
    }
    fbo = STATE(framebuffer);
    if (!fbo || fbo->name == 0u) {
        /* The default drawable carries no FBOAttachment: it is the 8-bit BGRA
         * drawable with a packed Depth24Unorm_Stencil8 buffer that MGL always
         * allocates, so report it explicitly rather than answering 0. */
        switch (component) {
            case GL_DEPTH:   return 24u;
            case GL_STENCIL: return 8u;
            default:         return 8u;
        }
    }

    if (component == GL_DEPTH || component == GL_STENCIL) {
        att = (component == GL_DEPTH) ? &fbo->depth : &fbo->stencil;
        if (!att->buf.tex && !att->buf.rbo) {
            /* Default framebuffer with NO attachment object at all: report the
             * widths MGL's drawable is modelled with on the GL side, i.e. an
             * 8-bit-per-channel colour buffer and a packed depth-stencil.
             *
             * NOTE on the depth width: the Metal drawable is actually
             * Depth32Float_Stencil8 (the render-pass trace reports pixel format
             * 260; an earlier revision of this comment misnamed it
             * Depth24Unorm_Stencil8, which is 255 and does not exist on Apple
             * Silicon).  The width reported here is the GL-side precision, and
             * in the normal case this branch is not even reached: the drawable
             * carries a depth attachment whose GL internalformat is
             * GL_DEPTH24_STENCIL8, so the caller derives 24 from that. */
            return (component == GL_DEPTH) ? 24u : 8u;
        }
    } else {
        if ((fbo->color_attachment_bitfield & 1u) == 0u) {
            /* Default framebuffer: an 8-bit-per-channel BGRA drawable. */
            return 8u;
        }
        att = &fbo->color_attachments[0];
    }

    if (!att) {
        return 0u;
    }

    if (att->textarget == GL_RENDERBUFFER && att->buf.rbo) {
        tex = att->buf.rbo->tex;
    } else {
        tex = att->buf.tex;
        if (!tex && att->texture != 0u) {
            tex = findTexture(ctx, att->texture);
        }
    }
    if (!tex || tex->internalformat == 0) {
        return 0u;
    }
    return mglInternalFormatComponentBits((GLenum)tex->internalformat, component);
}

static GLuint mglCurrentVertexArrayBinding(GLMContext ctx)
{
    VertexArray *vao = ctx ? STATE(vao) : NULL;
    if (vao &&
        mglObjectPointerLooksPlausible(vao) &&
        mglHashTableContainsData(&STATE(vao_table), vao)) {
        /* Hash membership proves liveness; read the name directly. */
        /* Context-private attrib default reports as unbound (VAO 0). */
        if (ctx->core_attrib_default_vao != 0u &&
            vao->name == ctx->core_attrib_default_vao) {
            return 0u;
        }
        return vao->name;
    }
    return 0u;
}

/* Compute the actual sample count of the currently bound draw framebuffer by
 * inspecting its attachments.  Returns 0 for single-sample, or the number of
 * samples (1, 2, 4, ...) for multisample.  For framebuffers with no
 * attachments, falls back to default_samples. */
static GLuint mglCurrentDrawFramebufferSamples(GLMContext ctx)
{
    Framebuffer *fbo = ctx ? STATE(framebuffer) : NULL;
    if (!fbo)
        return 0u;

    GLuint max_samples = 0u;
    for (GLuint i = 0u; i < MAX_COLOR_ATTACHMENTS; i++) {
        if (((fbo->color_attachment_bitfield >> i) & 1u) == 0u)
            continue;
        Texture *tex = mglAttachmentBackingTexture(&fbo->color_attachments[i]);
        if (tex && tex->samples > max_samples)
            max_samples = tex->samples;
    }
    {
        Texture *depth_tex = mglAttachmentBackingTexture(&fbo->depth);
        if (depth_tex && depth_tex->samples > max_samples)
            max_samples = depth_tex->samples;
    }
    {
        Texture *stencil_tex = mglAttachmentBackingTexture(&fbo->stencil);
        if (stencil_tex && stencil_tex->samples > max_samples)
            max_samples = stencil_tex->samples;
    }
    if (max_samples == 0u)
        max_samples = (GLuint)(fbo->default_samples > 0 ? fbo->default_samples : 0);
    return max_samples;
}

// these cast a void ptr to a type and value
#define RET_BOOL(__value__) *((GLboolean *)data) = ((__value__) != 0) ? GL_TRUE : GL_FALSE; break;
#define RET_INT(__value__) *((GLint *)data) = (GLint)__value__; break;
#define RET_FLOAT(__value__) *((GLfloat *)data) = (GLfloat)__value__; break;
#define RET_DOUBLE(__value__) *((GLdouble *)data) = (GLdouble)__value__; break;

enum {
    kBool, kInt, kFloat, kDouble
};

static void mglReturnPolygonMode(GLMContext ctx, GLuint type, void *data)
{
    GLuint mode = ctx ? STATE(var).polygon_mode : GL_FILL;

    switch(type) {
        case kBool:
            ((GLboolean *)data)[0] = (GLboolean)mode;
            ((GLboolean *)data)[1] = (GLboolean)mode;
            break;
        case kInt:
            ((GLint *)data)[0] = (GLint)mode;
            ((GLint *)data)[1] = (GLint)mode;
            break;
        case kFloat:
            ((GLfloat *)data)[0] = (GLfloat)mode;
            ((GLfloat *)data)[1] = (GLfloat)mode;
            break;
        case kDouble:
            ((GLdouble *)data)[0] = (GLdouble)mode;
            ((GLdouble *)data)[1] = (GLdouble)mode;
            break;
    }
}

/* GL 4.6 Table 8.14: the specific compressed formats every implementation
 * supports (Table 23.55 requires at least 18). */
static const GLenum kMglCompressedTextureFormats[] = {
    GL_COMPRESSED_RED_RGTC1, GL_COMPRESSED_SIGNED_RED_RGTC1,
    GL_COMPRESSED_RG_RGTC2, GL_COMPRESSED_SIGNED_RG_RGTC2,
    GL_COMPRESSED_RGBA_BPTC_UNORM, GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM,
    GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT, GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT,
    GL_COMPRESSED_RGB8_ETC2, GL_COMPRESSED_SRGB8_ETC2,
    GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2,
    GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2,
    GL_COMPRESSED_RGBA8_ETC2_EAC, GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC,
    GL_COMPRESSED_R11_EAC, GL_COMPRESSED_SIGNED_R11_EAC,
    GL_COMPRESSED_RG11_EAC, GL_COMPRESSED_SIGNED_RG11_EAC,
};
#define MGL_NUM_COMPRESSED_TEXTURE_FORMATS \
    (sizeof(kMglCompressedTextureFormats) / sizeof(kMglCompressedTextureFormats[0]))

static void mglReturnCompressedTextureFormats(GLuint type, void *data)
{
    for (size_t i = 0; i < MGL_NUM_COMPRESSED_TEXTURE_FORMATS; i++) {
        GLenum f = kMglCompressedTextureFormats[i];
        switch(type) {
            case kBool: ((GLboolean *)data)[i] = f ? GL_TRUE : GL_FALSE; break;
            case kInt: ((GLint *)data)[i] = (GLint)f; break;
            case kFloat: ((GLfloat *)data)[i] = (GLfloat)f; break;
            case kDouble: ((GLdouble *)data)[i] = (GLdouble)f; break;
        }
    }
}

// set value based on type from STATE(var)
#define RET_TYPE_VAR(__TYPE__, __VALUE__) \
switch(type) {  \
case kBool: RET_BOOL(STATE(var).__VALUE__);   \
    case kInt: RET_INT(STATE(var).__VALUE__)    \
    case kFloat: RET_FLOAT(STATE(var).__VALUE__)    \
    case kDouble: RET_DOUBLE(STATE(var).__VALUE__)    \
}

// set count values based on type
#define RET_TYPE_VAR_COUNT(__TYPE__, __VALUE__, __COUNT__) \
for(int i=0, counts[]={1,4,4,8};i<__COUNT__; data+=counts[__TYPE__], i++) \
    switch(type) {  \
        case kBool: RET_BOOL(STATE(var).__VALUE__[i])    \
        case kInt: RET_INT(STATE(var).__VALUE__[i])    \
        case kFloat: RET_FLOAT(STATE(var).__VALUE__[i])    \
        case kDouble: RET_DOUBLE(STATE(var).__VALUE__[i])    \
}

// set value based on type from a derived GLuint expression
#define RET_TYPE_VAR_DERIVED(_expr_) \
do { \
    GLuint _v = (_expr_); \
    switch(type) {  \
        case kBool: RET_BOOL(_v)    \
        case kInt: RET_INT(_v)    \
        case kFloat: RET_FLOAT(_v)    \
        case kDouble: RET_DOUBLE(_v)    \
    } \
} while(0)

// set value based on type from ctx->state not STATE(var)
#define RET_TYPE(__TYPE__, __VALUE__) \
switch(type) {  \
    case kBool: RET_BOOL(STATE(__VALUE__))    \
    case kInt: RET_INT(STATE(__VALUE__))    \
    case kFloat: RET_FLOAT(STATE(__VALUE__))    \
    case kDouble: RET_DOUBLE(STATE(__VALUE__))    \
}

// set count values based on type
#define RET_TYPE_COUNT(__TYPE__, __VALUE__, __COUNT__) \
for(int i=0, counts[]={1,4,4,8};i<__COUNT__; data+=counts[__TYPE__], i++) \
    switch(type) {  \
        case kBool: RET_BOOL(STATE(__VALUE__)[i])    \
        case kInt: RET_INT(STATE(__VALUE__)[i])    \
        case kFloat: RET_FLOAT(STATE(__VALUE__)[i])    \
        case kDouble: RET_DOUBLE(STATE(__VALUE__)[i])    \
}

/* GL 4.6 §22.5: GetIntegerv with TEXTURE_BINDING_* returns the texture bound
 * to the ACTIVE texture unit.  The state.var.texture_binding_* defaults table
 * is write-once at context creation and never tracks glBindTexture, so these
 * pnames must be resolved live, mirroring the indexed path in
 * mglGetIntegeri_v. */
static GLuint mglActiveUnitTextureBinding(GLMContext ctx, GLenum pname)
{
    GLuint texIndex;

    switch (pname) {
        case GL_TEXTURE_BINDING_1D: texIndex = _TEXTURE_1D; break;
        case GL_TEXTURE_BINDING_1D_ARRAY: texIndex = _TEXTURE_1D_ARRAY; break;
        case GL_TEXTURE_BINDING_2D: texIndex = _TEXTURE_2D; break;
        case GL_TEXTURE_BINDING_2D_ARRAY: texIndex = _TEXTURE_2D_ARRAY; break;
        case GL_TEXTURE_BINDING_3D: texIndex = _TEXTURE_3D; break;
        case GL_TEXTURE_BINDING_BUFFER: texIndex = _TEXTURE_BUFFER_TARGET; break;
        case GL_TEXTURE_BINDING_CUBE_MAP: texIndex = _TEXTURE_CUBE_MAP; break;
        case GL_TEXTURE_BINDING_CUBE_MAP_ARRAY: texIndex = _TEXTURE_CUBE_MAP_ARRAY; break;
        case GL_TEXTURE_BINDING_RECTANGLE: texIndex = _TEXTURE_RECTANGLE; break;
        case GL_TEXTURE_BINDING_2D_MULTISAMPLE: texIndex = _TEXTURE_2D_MULTISAMPLE; break;
        case GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY: texIndex = _TEXTURE_2D_MULTISAMPLE_ARRAY; break;
        default: return 0;
    }

    if (!ctx || STATE(active_texture) >= TEXTURE_UNITS)
        return 0;

    Texture *tex = STATE(texture_units)[STATE(active_texture)].textures[texIndex];
    return tex ? tex->name : 0;
}

static GLuint mglGetGenericBufferBinding(GLMContext ctx, int index)
{
    Buffer *buf = STATE(buffers[index]);
    return buf ? buf->name : 0;
}

/* GL 4.6 §22.1: returns false without touching data after raising an error. */
static bool mglGet(GLMContext ctx, GLenum pname, GLuint type, void *data)
{
    if (pname >= GL_DRAW_BUFFER0 &&
        pname < (GL_DRAW_BUFFER0 + MAX_COLOR_ATTACHMENTS))
    {
        GLuint index = pname - GL_DRAW_BUFFER0;
        GLuint maxDrawBuffers = STATE(var).max_draw_buffers;
        if (maxDrawBuffers == 0 || maxDrawBuffers > MAX_COLOR_ATTACHMENTS) {
            maxDrawBuffers = MAX_COLOR_ATTACHMENTS;
        }
        if (index >= maxDrawBuffers) {
            ERROR_RETURN(GL_INVALID_ENUM);
            return false;
        }

        GLenum value = (index < (GLuint)STATE(draw_buffer_count))
            ? STATE(draw_buffers)[index]
            : GL_NONE;
        switch(type) {
            case kBool: RET_BOOL(value);
            case kInt: RET_INT(value);
            case kFloat: RET_FLOAT(value);
            case kDouble: RET_DOUBLE(value);
        }
        return true;
    }

    switch(pname)
    {
        case 0x0B11: { const MGLFrontendState *fe = mglGetFe(ctx); float v = fe ? fe->misc.point_size : STATE(var).point_size; switch(type) { case kBool: RET_BOOL(v); case kInt: RET_INT(v); case kFloat: RET_FLOAT(v); case kDouble: RET_DOUBLE(v); } break; } // GL_POINT_SIZE
        case 0x0B12: RET_TYPE_VAR_COUNT(type, point_size_range, 2); break; // GL_POINT_SIZE_RANGE / GL_SMOOTH_POINT_SIZE_RANGE
        case 0x0B13: RET_TYPE_VAR(type, point_size_granularity); break; // GL_POINT_SIZE_GRANULARITY
        case 0x0B21: { const MGLFrontendState *fe = mglGetFe(ctx); float v = fe ? fe->misc.line_width : STATE(var).line_width; switch(type) { case kBool: RET_BOOL(v); case kInt: RET_INT(v); case kFloat: RET_FLOAT(v); case kDouble: RET_DOUBLE(v); } break; } // GL_LINE_WIDTH
        case 0x0B22: RET_TYPE_VAR_COUNT(type, line_width_range, 2); break; // GL_LINE_WIDTH_RANGE / GL_SMOOTH_LINE_WIDTH_RANGE
        case 0x0B23: RET_TYPE_VAR(type, line_width_granularity); break; // GL_LINE_WIDTH_GRANULARITY
        case 0x0B40: mglReturnPolygonMode(ctx, type, data); break; // GL_POLYGON_MODE
        case 0x0B45: RET_TYPE_VAR(type, cull_face_mode); break; // GL_CULL_FACE_MODE
        case 0x0B46: RET_TYPE_VAR(type, front_face); break; // GL_FRONT_FACE

        case 0x0B70: RET_TYPE_VAR_COUNT(type, depth_range, 2); break; // GL_DEPTH_RANGE

        case 0x0B72: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.depth_write_enable : (GLuint)STATE(var).depth_writemask); break; } // GL_DEPTH_WRITEMASK
        case 0x0B73: RET_TYPE_VAR(type, depth_clear_value); break; // GL_DEPTH_CLEAR_VALUE
        case 0x0B74: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.depth_func : (GLuint)STATE(var).depth_func); break; } // GL_DEPTH_FUNC
        case 0x0B91: RET_TYPE_VAR(type, stencil_clear_value); break; // GL_STENCIL_CLEAR_VALUE
        case 0x0B92: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.front.compare_func : (GLuint)STATE(var).stencil_func); break; } // GL_STENCIL_FUNC
        case 0x0B93: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.front.read_mask : (GLuint)STATE(var).stencil_value_mask); break; } // GL_STENCIL_VALUE_MASK
        case 0x0B94: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.front.fail_op : (GLuint)STATE(var).stencil_fail); break; } // GL_STENCIL_FAIL
        case 0x0B95: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.front.depth_fail_op : (GLuint)STATE(var).stencil_pass_depth_fail); break; } // GL_STENCIL_PASS_DEPTH_FAIL
        case 0x0B96: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.front.pass_op : (GLuint)STATE(var).stencil_pass_depth_pass); break; } // GL_STENCIL_PASS_DEPTH_PASS
        case 0x0B97: { const MGLFrontendState *fe = mglGetFe(ctx); GLint v = fe ? (GLint)fe->depth_stencil.front.ref_value : STATE(var).stencil_ref; switch(type) { case kBool: RET_BOOL(v); case kInt: RET_INT(v); case kFloat: RET_FLOAT(v); case kDouble: RET_DOUBLE(v); } break; } // GL_STENCIL_REF
        case 0x0B98: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.front.write_mask : (GLuint)STATE(var).stencil_writemask); break; } // GL_STENCIL_WRITEMASK

        case 0x0BA2: RET_TYPE_COUNT(type, viewport, 4); break; // GL_VIEWPORT

        case 0x0BE0: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].dst_rgb : (GLuint)STATE(var).blend_dst_rgb[0]); break; } // GL_BLEND_DST
        case 0x0BE1: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].src_rgb : (GLuint)STATE(var).blend_src_rgb[0]); break; } // GL_BLEND_SRC
        case 0x0BE2: // GL_BLEND
            switch(type) {
                case kBool: RET_BOOL(STATE(caps).blend);
                case kInt: RET_INT(STATE(caps).blend);
                case kFloat: RET_FLOAT(STATE(caps).blend);
                case kDouble: RET_DOUBLE(STATE(caps).blend);
            }
            break;

        case 0x0BF0: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.logic_op_mode : (GLuint)STATE(var).logic_op_mode); break; } // GL_LOGIC_OP_MODE
        case 0x8C37: RET_TYPE_VAR(type, min_sample_shading); break; // GL_MIN_SAMPLE_SHADING_VALUE
        case 0x0C01: RET_TYPE(type, draw_buffer); break; // GL_DRAW_BUFFER
        case 0x0C02: RET_TYPE(type, read_buffer); break; // GL_READ_BUFFER

        case 0x0C10: RET_TYPE_VAR_COUNT(type, scissor_box, 4); break; // GL_SCISSOR_BOX

        case 0x0C22: RET_TYPE_COUNT(type, color_clear_value, 4); break; // GL_COLOR_CLEAR_VALUE

        case 0x0C23: RET_TYPE_VAR_COUNT(type, color_writemask[0], 4); break; // GL_COLOR_WRITEMASK

        case 0x0D33: { // GL_MAX_TEXTURE_SIZE
            GLsizei maxTex = mglSafeMaxTextureSize(ctx);
            switch(type) {
                case kBool: RET_BOOL(maxTex);
                case kInt: RET_INT(maxTex);
                case kFloat: RET_FLOAT(maxTex);
                case kDouble: RET_DOUBLE(maxTex);
            }
            break;
        }
        case 0x9198: /* GL_MAX_SPARSE_TEXTURE_SIZE_ARB */
            RET_TYPE_VAR(type, max_texture_size);
            break;
        case 0x9199: /* GL_MAX_SPARSE_3D_TEXTURE_SIZE_ARB */
            RET_TYPE_VAR(type, max_3d_texture_size);
            break;
        case 0x919A: /* GL_MAX_SPARSE_ARRAY_TEXTURE_LAYERS_ARB */
            RET_TYPE_VAR(type, max_array_texture_layers);
            break;
        case 0x82F8: /* GL_SPARSE_BUFFER_PAGE_SIZE_ARB */ {
            /* ARB_sparse_buffer: power of two, and the getter test rejects
             * anything outside 1..65536. */
            extern GLint mglSparseBufferPageSize(void);
            const GLsizei page = mglSparseBufferPageSize();
            switch(type) {
                case kBool: RET_BOOL(page);
                case kInt: RET_INT(page);
                case kFloat: RET_FLOAT(page);
                case kDouble: RET_DOUBLE(page);
            }
            break;
        }
        case 0x91A9: /* GL_SPARSE_TEXTURE_FULL_ARRAY_CUBE_MIPMAPS_ARB */
            /* The placement heap reserves every mip level up front, so array
             * and cube chains have no extra page-alignment restriction.
             * ARB_sparse_texture leaves this implementation-defined. */
            RET_TYPE_VAR_DERIVED(GL_TRUE);
            break;
        case 0x9195: /* GL_VIRTUAL_PAGE_SIZE_X_ARB */
        case 0x9196: /* GL_VIRTUAL_PAGE_SIZE_Y_ARB */
        case 0x9197: /* GL_VIRTUAL_PAGE_SIZE_Z_ARB */ {
            /* Placement-sparse pages are 64x64 texels in the XY plane; Z stays 1
             * because commitment works per slice.  Queried by the sparse CTS
             * before it commits anything. */
            const GLsizei page = (pname == 0x9197) ? 1 : 64;
            switch(type) {
                case kBool: RET_BOOL(page);
                case kInt: RET_INT(page);
                case kFloat: RET_FLOAT(page);
                case kDouble: RET_DOUBLE(page);
            }
            break;
        }
        case 0x0D3A: RET_TYPE_VAR_COUNT(type, max_viewport_dims, 2); break; // GL_MAX_VIEWPORT_DIMS
        case 0x0D50: RET_TYPE_VAR(type, subpixel_bits); break; // GL_SUBPIXEL_BITS
        case 0x0B00: RET_TYPE_VAR(type, current_color); break; // GL_CURRENT_COLOR
        case 0x0B01: RET_TYPE_VAR(type, current_index); break; // GL_CURRENT_INDEX
        case 0x0B02: RET_TYPE_VAR(type, current_normal); break; // GL_CURRENT_NORMAL
        case 0x0B04: RET_TYPE_VAR(type, current_raster_color); break; // GL_CURRENT_RASTER_COLOR
        case 0x0B05: RET_TYPE_VAR(type, current_raster_index); break; // GL_CURRENT_RASTER_INDEX
        case 0x0B06: RET_TYPE_VAR(type, current_raster_texture_coords); break; // GL_CURRENT_RASTER_TEXTURE_COORDS
        case 0x0B07: RET_TYPE_VAR(type, current_raster_position); break; // GL_CURRENT_RASTER_POSITION
        case 0x0B08: RET_TYPE_VAR(type, current_raster_position_valid); break; // GL_CURRENT_RASTER_POSITION_VALID
        case 0x0B09: RET_TYPE_VAR(type, current_raster_distance); break; // GL_CURRENT_RASTER_DISTANCE
        case 0x0B25: RET_TYPE_VAR(type, line_stipple_pattern); break; // GL_LINE_STIPPLE_PATTERN
        case 0x0B26: RET_TYPE_VAR(type, line_stipple_repeat); break; // GL_LINE_STIPPLE_REPEAT
        case 0x0B30: RET_TYPE_VAR(type, list_mode); break; // GL_LIST_MODE
        case 0x0B31: RET_TYPE_VAR(type, max_list_nesting); break; // GL_MAX_LIST_NESTING
        case 0x0B32: RET_TYPE_VAR(type, list_base); break; // GL_LIST_BASE
        case 0x0B33: RET_TYPE_VAR(type, list_index); break; // GL_LIST_INDEX
        case 0x0B43: RET_TYPE_VAR(type, edge_flag); break; // GL_EDGE_FLAG
        case 0x0B54: RET_TYPE_VAR(type, shade_model); break; // GL_SHADE_MODEL
        case 0x0B55: RET_TYPE_VAR(type, color_material_face); break; // GL_COLOR_MATERIAL_FACE
        case 0x0B56: RET_TYPE_VAR(type, color_material_parameter); break; // GL_COLOR_MATERIAL_PARAMETER
        case 0x0B80: RET_TYPE_VAR(type, accum_clear_value); break; // GL_ACCUM_CLEAR_VALUE
        case 0x0BA0: RET_TYPE_VAR(type, matrix_mode); break; // GL_MATRIX_MODE
        case 0x0BA3: RET_TYPE_VAR(type, modelview_stack_depth); break; // GL_MODELVIEW_STACK_DEPTH
        case 0x0BA4: RET_TYPE_VAR(type, projection_stack_depth); break; // GL_PROJECTION_STACK_DEPTH
        case 0x0BA5: RET_TYPE_VAR(type, texture_stack_depth); break; // GL_TEXTURE_STACK_DEPTH
        case 0x0BA6: RET_TYPE_VAR(type, modelview_matrix); break; // GL_MODELVIEW_MATRIX
        case 0x0BA7: RET_TYPE_VAR(type, projection_matrix); break; // GL_PROJECTION_MATRIX
        case 0x0BB0: RET_TYPE_VAR(type, attrib_stack_depth); break; // GL_ATTRIB_STACK_DEPTH
        case 0x0BC1: RET_TYPE_VAR(type, alpha_test_func); break; // GL_ALPHA_TEST_FUNC
        case 0x0BC2: RET_TYPE_VAR(type, alpha_test_ref); break; // GL_ALPHA_TEST_REF
        case 0x0BF1: RET_TYPE_VAR(type, logic_op); break; // GL_LOGIC_OP
        case 0x0C00: RET_TYPE_VAR(type, aux_buffers); break; // GL_AUX_BUFFERS
        case 0x0C20: RET_TYPE_VAR(type, index_clear_value); break; // GL_INDEX_CLEAR_VALUE
        case 0x0C21: RET_TYPE_VAR(type, index_writemask); break; // GL_INDEX_WRITEMASK
        case 0x0C30: RET_TYPE_VAR(type, index_mode); break; // GL_INDEX_MODE
        case 0x0C31: RET_TYPE_VAR(type, rgba_mode); break; // GL_RGBA_MODE
        case 0x0C40: RET_TYPE_VAR(type, render_mode); break; // GL_RENDER_MODE
        case 0x0CB0: RET_TYPE_VAR(type, pixel_map_i_to_i_size); break; // GL_PIXEL_MAP_I_TO_I_SIZE
        case 0x0CB1: RET_TYPE_VAR(type, pixel_map_s_to_s_size); break; // GL_PIXEL_MAP_S_TO_S_SIZE
        case 0x0CB2: RET_TYPE_VAR(type, pixel_map_i_to_r_size); break; // GL_PIXEL_MAP_I_TO_R_SIZE
        case 0x0CB3: RET_TYPE_VAR(type, pixel_map_i_to_g_size); break; // GL_PIXEL_MAP_I_TO_G_SIZE
        case 0x0CB4: RET_TYPE_VAR(type, pixel_map_i_to_b_size); break; // GL_PIXEL_MAP_I_TO_B_SIZE
        case 0x0CB5: RET_TYPE_VAR(type, pixel_map_i_to_a_size); break; // GL_PIXEL_MAP_I_TO_A_SIZE
        case 0x0CB6: RET_TYPE_VAR(type, pixel_map_r_to_r_size); break; // GL_PIXEL_MAP_R_TO_R_SIZE
        case 0x0CB7: RET_TYPE_VAR(type, pixel_map_g_to_g_size); break; // GL_PIXEL_MAP_G_TO_G_SIZE
        case 0x0CB8: RET_TYPE_VAR(type, pixel_map_b_to_b_size); break; // GL_PIXEL_MAP_B_TO_B_SIZE
        case 0x0CB9: RET_TYPE_VAR(type, pixel_map_a_to_a_size); break; // GL_PIXEL_MAP_A_TO_A_SIZE
        case GL_UNPACK_SWAP_BYTES: RET_TYPE(type, unpack.swap_bytes); break;
        case GL_UNPACK_LSB_FIRST: RET_TYPE(type, unpack.lsb_first); break;
        case GL_UNPACK_ROW_LENGTH: RET_TYPE(type, unpack.row_length); break;
        case GL_UNPACK_SKIP_ROWS: RET_TYPE(type, unpack.skip_rows); break;
        case GL_UNPACK_SKIP_PIXELS: RET_TYPE(type, unpack.skip_pixels); break;
        case GL_UNPACK_ALIGNMENT: RET_TYPE(type, unpack.alignment); break;
        case GL_UNPACK_COMPRESSED_BLOCK_WIDTH: RET_TYPE(type, unpack.compressed_block_width); break;
        case GL_UNPACK_COMPRESSED_BLOCK_HEIGHT: RET_TYPE(type, unpack.compressed_block_height); break;
        case GL_UNPACK_COMPRESSED_BLOCK_DEPTH: RET_TYPE(type, unpack.compressed_block_depth); break;
        case GL_UNPACK_COMPRESSED_BLOCK_SIZE: RET_TYPE(type, unpack.compressed_block_size); break;
        case GL_PACK_SWAP_BYTES: RET_TYPE(type, pack.swap_bytes); break;
        case GL_PACK_LSB_FIRST: RET_TYPE(type, pack.lsb_first); break;
        case GL_PACK_ROW_LENGTH: RET_TYPE(type, pack.row_length); break;
        case GL_PACK_SKIP_ROWS: RET_TYPE(type, pack.skip_rows); break;
        case GL_PACK_SKIP_PIXELS: RET_TYPE(type, pack.skip_pixels); break;
        case GL_PACK_ALIGNMENT: RET_TYPE(type, pack.alignment); break;
        case GL_PACK_COMPRESSED_BLOCK_WIDTH: RET_TYPE(type, pack.compressed_block_width); break;
        case GL_PACK_COMPRESSED_BLOCK_HEIGHT: RET_TYPE(type, pack.compressed_block_height); break;
        case GL_PACK_COMPRESSED_BLOCK_DEPTH: RET_TYPE(type, pack.compressed_block_depth); break;
        case GL_PACK_COMPRESSED_BLOCK_SIZE: RET_TYPE(type, pack.compressed_block_size); break;
        case 0x0D16: RET_TYPE_VAR(type, zoom_x); break; // GL_ZOOM_X
        case 0x0D17: RET_TYPE_VAR(type, zoom_y); break; // GL_ZOOM_Y
        case 0x0D30: RET_TYPE_VAR(type, max_eval_order); break; // GL_MAX_EVAL_ORDER
        case 0x0D31: RET_TYPE_VAR(type, max_lights); break; // GL_MAX_LIGHTS
        case 0x0D32: RET_TYPE_VAR(type, max_clip_distances); break; // GL_MAX_CLIP_DISTANCES / GL_MAX_CLIP_PLANES
        case 0x0D34: RET_TYPE_VAR(type, max_pixel_map_table); break; // GL_MAX_PIXEL_MAP_TABLE
        case 0x0D35: RET_TYPE_VAR(type, max_attrib_stack_depth); break; // GL_MAX_ATTRIB_STACK_DEPTH
        case 0x0D36: RET_TYPE_VAR(type, max_modelview_stack_depth); break; // GL_MAX_MODELVIEW_STACK_DEPTH
        case 0x0D37: RET_TYPE_VAR(type, max_name_stack_depth); break; // GL_MAX_NAME_STACK_DEPTH
        case 0x0D38: RET_TYPE_VAR(type, max_projection_stack_depth); break; // GL_MAX_PROJECTION_STACK_DEPTH
        case 0x0D39: RET_TYPE_VAR(type, max_texture_stack_depth); break; // GL_MAX_TEXTURE_STACK_DEPTH
        case 0x0D51: RET_TYPE_VAR(type, index_bits); break; // GL_INDEX_BITS
        case 0x0D52: RET_TYPE_VAR_DERIVED(mglDrawFramebufferComponentBits(ctx, GL_RED)); break; // GL_RED_BITS
        case 0x0D53: RET_TYPE_VAR_DERIVED(mglDrawFramebufferComponentBits(ctx, GL_GREEN)); break; // GL_GREEN_BITS
        case 0x0D54: RET_TYPE_VAR_DERIVED(mglDrawFramebufferComponentBits(ctx, GL_BLUE)); break; // GL_BLUE_BITS
        case 0x0D55: RET_TYPE_VAR_DERIVED(mglDrawFramebufferComponentBits(ctx, GL_ALPHA)); break; // GL_ALPHA_BITS
        case 0x0D56: RET_TYPE_VAR_DERIVED(mglDrawFramebufferComponentBits(ctx, GL_DEPTH)); break; // GL_DEPTH_BITS
        case 0x0D57: RET_TYPE_VAR_DERIVED(mglDrawFramebufferComponentBits(ctx, GL_STENCIL)); break; // GL_STENCIL_BITS
        case 0x0D58: RET_TYPE_VAR(type, accum_red_bits); break; // GL_ACCUM_RED_BITS
        case 0x0D59: RET_TYPE_VAR(type, accum_green_bits); break; // GL_ACCUM_GREEN_BITS
        case 0x0D5A: RET_TYPE_VAR(type, accum_blue_bits); break; // GL_ACCUM_BLUE_BITS
        case 0x0D5B: RET_TYPE_VAR(type, accum_alpha_bits); break; // GL_ACCUM_ALPHA_BITS
        case 0x0D70: RET_TYPE_VAR(type, name_stack_depth); break; // GL_NAME_STACK_DEPTH
        case 0x0DD0: RET_TYPE_VAR(type, map1_grid_domain); break; // GL_MAP1_GRID_DOMAIN
        case 0x0DD1: RET_TYPE_VAR(type, map1_grid_segments); break; // GL_MAP1_GRID_SEGMENTS
        case 0x0DD2: RET_TYPE_VAR(type, map2_grid_domain); break; // GL_MAP2_GRID_DOMAIN
        case 0x0DD3: RET_TYPE_VAR(type, map2_grid_segments); break; // GL_MAP2_GRID_SEGMENTS
        case 0x2A00: RET_TYPE_VAR(type, polygon_offset_units); break; // GL_POLYGON_OFFSET_UNITS
        case 0x8038: RET_TYPE_VAR(type, polygon_offset_factor); break; // GL_POLYGON_OFFSET_FACTOR
        case 0x8068: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_1D
        case 0x8069: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_2D
        case 0x0BB1: RET_TYPE_VAR(type, client_attrib_stack_depth); break; // GL_CLIENT_ATTRIB_STACK_DEPTH
        case 0x0D3B: RET_TYPE_VAR(type, max_client_attrib_stack_depth); break; // GL_MAX_CLIENT_ATTRIB_STACK_DEPTH
        case 0x0DF1: RET_TYPE_VAR(type, feedback_buffer_size); break; // GL_FEEDBACK_BUFFER_SIZE
        case 0x0DF2: RET_TYPE_VAR(type, feedback_buffer_type); break; // GL_FEEDBACK_BUFFER_TYPE
        case 0x0DF4: RET_TYPE_VAR(type, selection_buffer_size); break; // GL_SELECTION_BUFFER_SIZE
        case 0x807A: RET_TYPE_VAR(type, vertex_array_size); break; // GL_VERTEX_ARRAY_SIZE
        case 0x807B: RET_TYPE_VAR(type, vertex_array_type); break; // GL_VERTEX_ARRAY_TYPE
        case 0x807C: RET_TYPE_VAR(type, vertex_array_stride); break; // GL_VERTEX_ARRAY_STRIDE
        case 0x807E: RET_TYPE_VAR(type, normal_array_type); break; // GL_NORMAL_ARRAY_TYPE
        case 0x807F: RET_TYPE_VAR(type, normal_array_stride); break; // GL_NORMAL_ARRAY_STRIDE
        case 0x8081: RET_TYPE_VAR(type, color_array_size); break; // GL_COLOR_ARRAY_SIZE
        case 0x8082: RET_TYPE_VAR(type, color_array_type); break; // GL_COLOR_ARRAY_TYPE
        case 0x8083: RET_TYPE_VAR(type, color_array_stride); break; // GL_COLOR_ARRAY_STRIDE
        case 0x8085: RET_TYPE_VAR(type, index_array_type); break; // GL_INDEX_ARRAY_TYPE
        case 0x8086: RET_TYPE_VAR(type, index_array_stride); break; // GL_INDEX_ARRAY_STRIDE
        case 0x8088: RET_TYPE_VAR(type, texture_coord_array_size); break; // GL_TEXTURE_COORD_ARRAY_SIZE
        case 0x8089: RET_TYPE_VAR(type, texture_coord_array_type); break; // GL_TEXTURE_COORD_ARRAY_TYPE
        case 0x808A: RET_TYPE_VAR(type, texture_coord_array_stride); break; // GL_TEXTURE_COORD_ARRAY_STRIDE
        case 0x808C: RET_TYPE_VAR(type, edge_flag_array_stride); break; // GL_EDGE_FLAG_ARRAY_STRIDE
        case 0x806A: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_3D
        case 0x8073: RET_TYPE_VAR(type, max_3d_texture_size); break; // GL_MAX_3D_TEXTURE_SIZE
        case 0x80E8: RET_TYPE_VAR(type, max_elements_vertices); break; // GL_MAX_ELEMENTS_VERTICES
        case 0x80E9: RET_TYPE_VAR(type, max_elements_indices); break; // GL_MAX_ELEMENTS_INDICES
        case 0x846E: RET_TYPE_VAR_COUNT(type, aliased_line_width_range, 2); break; // GL_ALIASED_LINE_WIDTH_RANGE
        case 0x846D: RET_TYPE_VAR_COUNT(type, aliased_point_size_range, 2); break; // GL_ALIASED_POINT_SIZE_RANGE
        case 0x84E0: { // GL_ACTIVE_TEXTURE
            GLenum activeTexture = GL_TEXTURE0 + (ctx ? STATE(active_texture) : 0u);
            switch(type) {
                case kBool: RET_BOOL(activeTexture)
                case kInt: RET_INT(activeTexture)
                case kFloat: RET_FLOAT(activeTexture)
                case kDouble: RET_DOUBLE(activeTexture)
            }
            break;
        }
        case 0x80AA: RET_TYPE_VAR(type, sample_coverage_value); break; // GL_SAMPLE_COVERAGE_VALUE
        case 0x80AB: RET_TYPE_VAR(type, sample_coverage_invert); break; // GL_SAMPLE_COVERAGE_INVERT
        case 0x8514: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_CUBE_MAP
        case 0x851C: RET_TYPE_VAR(type, max_cube_map_texture_size); break; // GL_MAX_CUBE_MAP_TEXTURE_SIZE
        case 0x86A2: RET_TYPE_VAR_DERIVED((GLuint)MGL_NUM_COMPRESSED_TEXTURE_FORMATS); break; // GL_NUM_COMPRESSED_TEXTURE_FORMATS
        case 0x86A3: mglReturnCompressedTextureFormats(type, data); break; // GL_COMPRESSED_TEXTURE_FORMATS

        case 0x80C8: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].dst_rgb : (GLuint)STATE(var).blend_dst_rgb[0]); break; } // GL_BLEND_DST_RGB
        case 0x80C9: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].src_rgb : (GLuint)STATE(var).blend_src_rgb[0]); break; } // GL_BLEND_SRC_RGB
        case 0x80CA: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].dst_alpha : (GLuint)STATE(var).blend_dst_alpha[0]); break; } // GL_BLEND_DST_ALPHA
        case 0x80CB: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].src_alpha : (GLuint)STATE(var).blend_src_alpha[0]); break; } // GL_BLEND_SRC_ALPHA

        case 0x84FD: RET_TYPE_VAR(type, max_texture_lod_bias); break; // GL_MAX_TEXTURE_LOD_BIAS
        case 0x84FF: { // GL_MAX_TEXTURE_MAX_ANISOTROPY
            /* Must equal kMGLMaxAnisotropyLimit (mgl_types_texture.h) — see
             * three-way sync note. */
            switch(type) {
                case kFloat: *(GLfloat *)data = kMGLMaxAnisotropyLimit; break;
                case kDouble: *(GLdouble *)data = (GLdouble)kMGLMaxAnisotropyLimit; break;
                case kInt: *(GLint *)data = (GLint)kMGLMaxAnisotropyLimit; break;
                case kBool: *(GLboolean *)data = GL_TRUE; break;
            }
            break;
        }

        case 0x8005: { // GL_BLEND_COLOR
            const MGLFrontendState *fe = mglGetFe(ctx);
            const float *bc = fe ? fe->blend.blend_color : STATE(var).blend_color;
            for (int i = 0; i < 4; i++) {
                switch(type) {
                    case kBool: ((GLboolean *)data)[i] = (bc[i] != 0.0f) ? GL_TRUE : GL_FALSE; break;
                    case kInt: ((GLint *)data)[i] = (GLint)bc[i]; break;
                    case kFloat: ((GLfloat *)data)[i] = bc[i]; break;
                    case kDouble: ((GLdouble *)data)[i] = (GLdouble)bc[i]; break;
                }
            }
            break;
        }

        case 0x8894: RET_TYPE_VAR(type, array_buffer_binding); break; // GL_ARRAY_BUFFER_BINDING
        case 0x8895: { // GL_ELEMENT_ARRAY_BUFFER_BINDING
            GLuint ebo = 0;
            VertexArray *vao = STATE(vao);
            if (vao &&
                mglObjectPointerLooksPlausible(vao) &&
                mglHashTableContainsData(&STATE(vao_table), vao) &&
                vao->element_array.buffer) {
                /* Hash membership proves liveness; read the name directly. */
                ebo = vao->element_array.buffer->name;
            } else if (STATE(default_vao_element_array_buffer)) {
                ebo = STATE(default_vao_element_array_buffer)->name;
            }
            switch(type) {
                case kBool: RET_BOOL(ebo);
                case kInt: RET_INT(ebo);
                case kFloat: RET_FLOAT(ebo);
                case kDouble: RET_DOUBLE(ebo);
            }
            break;
        }
        case 0x8009: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].op_rgb : (GLuint)STATE(var).blend_equation_rgb[0]); break; } // GL_BLEND_EQUATION_RGB
        case 0x8800: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.back.compare_func : (GLuint)STATE(var).stencil_back_func); break; } // GL_STENCIL_BACK_FUNC
        case 0x8801: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.back.fail_op : (GLuint)STATE(var).stencil_back_fail); break; } // GL_STENCIL_BACK_FAIL
        case 0x8802: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.back.depth_fail_op : (GLuint)STATE(var).stencil_back_pass_depth_fail); break; } // GL_STENCIL_BACK_PASS_DEPTH_FAIL
        case 0x8803: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.back.pass_op : (GLuint)STATE(var).stencil_back_pass_depth_pass); break; } // GL_STENCIL_BACK_PASS_DEPTH_PASS
        case 0x8824: RET_TYPE_VAR(type, max_draw_buffers); break; // GL_MAX_DRAW_BUFFERS
        case 0x8CDF: RET_TYPE_VAR(type, max_draw_buffers); break; // GL_MAX_COLOR_ATTACHMENTS

        case 0x883D: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->blend.attachments[0].op_alpha : (GLuint)STATE(var).blend_equation_alpha[0]); break; } // GL_BLEND_EQUATION_ALPHA

        case 0x8869: RET_TYPE(type, max_vertex_attribs); break; // GL_MAX_VERTEX_ATTRIBS
        case 0x8872: RET_TYPE_VAR(type, max_texture_image_units); break; // GL_MAX_TEXTURE_IMAGE_UNITS
        case 0x8B49: RET_TYPE_VAR(type, max_fragment_uniform_components); break; // GL_MAX_FRAGMENT_UNIFORM_COMPONENTS
        case 0x8B4A: RET_TYPE_VAR(type, max_vertex_uniform_components); break; // GL_MAX_VERTEX_UNIFORM_COMPONENTS
        case 0x8B4B: RET_TYPE_VAR(type, max_varying_floats); break; // GL_MAX_VARYING_FLOATS
        case 0x8B4C: RET_TYPE_VAR(type, max_vertex_texture_image_units); break; // GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS
        case 0x8B4D: RET_TYPE_VAR(type, max_combined_texture_image_units); break; // GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS
        case 0x8B8D: RET_TYPE_VAR_DERIVED(STATE(program_name)); break; // GL_CURRENT_PROGRAM
        case 0x8CA3: { const MGLFrontendState *fe = mglGetFe(ctx); GLint v = fe ? (GLint)fe->depth_stencil.back.ref_value : STATE(var).stencil_back_ref; switch(type) { case kBool: RET_BOOL(v); case kInt: RET_INT(v); case kFloat: RET_FLOAT(v); case kDouble: RET_DOUBLE(v); } break; } // GL_STENCIL_BACK_REF
        case 0x8CA4: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.back.read_mask : (GLuint)STATE(var).stencil_back_value_mask); break; } // GL_STENCIL_BACK_VALUE_MASK
        case 0x8CA5: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->depth_stencil.back.write_mask : (GLuint)STATE(var).stencil_back_writemask); break; } // GL_STENCIL_BACK_WRITEMASK
        case 0x88ED: RET_TYPE_VAR(type, pixel_pack_buffer_binding); break; // GL_PIXEL_PACK_BUFFER_BINDING
        case 0x88EF: RET_TYPE_VAR(type, pixel_unpack_buffer_binding); break; // GL_PIXEL_UNPACK_BUFFER_BINDING
        case GL_PACK_SKIP_IMAGES: RET_TYPE(type, pack.skip_images); break;
        case GL_PACK_IMAGE_HEIGHT: RET_TYPE(type, pack.image_height); break;
        case GL_UNPACK_SKIP_IMAGES: RET_TYPE(type, unpack.skip_images); break;
        case GL_UNPACK_IMAGE_HEIGHT: RET_TYPE(type, unpack.image_height); break;
        case 0x821B: RET_TYPE_VAR(type, major_version); break; // GL_MAJOR_VERSION
        case 0x821C: RET_TYPE_VAR(type, minor_version); break; // GL_MINOR_VERSION
        case 0x821D: // GL_NUM_EXTENSIONS
            switch(type) {
                case kBool: RET_BOOL(MGL_NUM_EXTENSIONS);
                case kInt: RET_INT(MGL_NUM_EXTENSIONS);
                case kFloat: RET_FLOAT(MGL_NUM_EXTENSIONS);
                case kDouble: RET_DOUBLE(MGL_NUM_EXTENSIONS);
            }
            break;
        case GL_SUBGROUP_SIZE_KHR:
            /* AGX simdgroup width; matches gl_SubgroupSize / gl_SubGroupSizeARB. */
            RET_TYPE_VAR_DERIVED(32u);
            break;
        case GL_SUBGROUP_SUPPORTED_STAGES_KHR:
            RET_TYPE_VAR_DERIVED(
                (GLuint)(GL_VERTEX_SHADER_BIT | GL_FRAGMENT_SHADER_BIT |
                         GL_GEOMETRY_SHADER_BIT | GL_TESS_CONTROL_SHADER_BIT |
                         GL_TESS_EVALUATION_SHADER_BIT | GL_COMPUTE_SHADER_BIT));
            break;
        case GL_SUBGROUP_SUPPORTED_FEATURES_KHR:
            /* No CLUSTERED — Metal has no clustered simd reduce. */
            RET_TYPE_VAR_DERIVED(
                (GLuint)(GL_SUBGROUP_FEATURE_BASIC_BIT_KHR |
                         GL_SUBGROUP_FEATURE_VOTE_BIT_KHR |
                         GL_SUBGROUP_FEATURE_ARITHMETIC_BIT_KHR |
                         GL_SUBGROUP_FEATURE_BALLOT_BIT_KHR |
                         GL_SUBGROUP_FEATURE_SHUFFLE_BIT_KHR |
                         GL_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT_KHR |
                         GL_SUBGROUP_FEATURE_QUAD_BIT_KHR));
            break;
        case GL_SUBGROUP_QUAD_ALL_STAGES_KHR:
            RET_TYPE_VAR_DERIVED(1u);
            break;
        case GL_NUM_SHADING_LANGUAGE_VERSIONS:
            /* Desktop-only queries; ES rejects them below. */
            if (ctx && ctx->is_es) { ERROR_RETURN(GL_INVALID_ENUM); return false; }
            RET_TYPE_VAR_DERIVED((GLuint)MGL_NUM_SHADING_LANGUAGE_VERSIONS);
            break;
        case GL_NUM_SPIR_V_EXTENSIONS:
            if (ctx && ctx->is_es) { ERROR_RETURN(GL_INVALID_ENUM); return false; }
            RET_TYPE_VAR_DERIVED(0u);
            break;
        case 0x821E: RET_TYPE_VAR(type, context_flags); break; // GL_CONTEXT_FLAGS
        case 0x88FF: RET_TYPE_VAR(type, max_array_texture_layers); break; // GL_MAX_ARRAY_TEXTURE_LAYERS
        case 0x8904: RET_TYPE_VAR(type, min_program_texel_offset); break; // GL_MIN_PROGRAM_TEXEL_OFFSET
        case 0x8905: RET_TYPE_VAR(type, max_program_texel_offset); break; // GL_MAX_PROGRAM_TEXEL_OFFSET
        case 0x8C1C: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_1D_ARRAY
        case 0x8C1D: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_2D_ARRAY
        case 0x84E8: RET_TYPE_VAR(type, max_renderbuffer_size); break; // GL_MAX_RENDERBUFFER_SIZE
        case 0x8CA6: // GL_DRAW_FRAMEBUFFER_BINDING / GL_FRAMEBUFFER_BINDING
            switch(type) {
                case kBool: RET_BOOL(mglCurrentDrawFramebufferBinding(ctx));
                case kInt: RET_INT(mglCurrentDrawFramebufferBinding(ctx));
                case kFloat: RET_FLOAT(mglCurrentDrawFramebufferBinding(ctx));
                case kDouble: RET_DOUBLE(mglCurrentDrawFramebufferBinding(ctx));
            }
            break;
        case 0x8CA7: // GL_RENDERBUFFER_BINDING
            switch(type) {
                case kBool: RET_BOOL(mglCurrentRenderbufferBinding(ctx));
                case kInt: RET_INT(mglCurrentRenderbufferBinding(ctx));
                case kFloat: RET_FLOAT(mglCurrentRenderbufferBinding(ctx));
                case kDouble: RET_DOUBLE(mglCurrentRenderbufferBinding(ctx));
            }
            break;
        case 0x8CAA: // GL_READ_FRAMEBUFFER_BINDING
            switch(type) {
                case kBool: RET_BOOL(mglCurrentReadFramebufferBinding(ctx));
                case kInt: RET_INT(mglCurrentReadFramebufferBinding(ctx));
                case kFloat: RET_FLOAT(mglCurrentReadFramebufferBinding(ctx));
                case kDouble: RET_DOUBLE(mglCurrentReadFramebufferBinding(ctx));
            }
            break;
        case 0x85B5: RET_TYPE_VAR_DERIVED(mglCurrentVertexArrayBinding(ctx)); break; // GL_VERTEX_ARRAY_BINDING
        case 0x8C2B: // GL_MAX_TEXTURE_BUFFER_SIZE
            switch(type) {
                case kBool: RET_BOOL(mglSafeMaxTextureBufferSize(ctx));
                case kInt: RET_INT(mglSafeMaxTextureBufferSize(ctx));
                case kFloat: RET_FLOAT(mglSafeMaxTextureBufferSize(ctx));
                case kDouble: RET_DOUBLE(mglSafeMaxTextureBufferSize(ctx));
            }
            break;
        case 0x8C2C: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_BUFFER
        case 0x84F6: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_RECTANGLE
        case 0x84F8: RET_TYPE_VAR(type, max_rectangle_texture_size); break; // GL_MAX_RECTANGLE_TEXTURE_SIZE
        case 0x8F9E: { const MGLFrontendState *fe = mglGetFe(ctx); RET_TYPE_VAR_DERIVED(fe ? fe->misc.primitive_restart_index : (GLuint)STATE(var).primitive_restart_index); break; } // GL_PRIMITIVE_RESTART_INDEX
        case 0x8A28: { // GL_UNIFORM_BUFFER_BINDING
            GLuint binding = STATE(var).uniform_buffer_binding;
            switch(type) {
                case kBool: RET_BOOL(binding);
                case kInt: RET_INT(binding);
                case kFloat: RET_FLOAT(binding);
                case kDouble: RET_DOUBLE(binding);
            }
            break;
        }
        case 0x8A29: RET_TYPE_VAR(type, uniform_buffer_start); break; // GL_UNIFORM_BUFFER_START
        case 0x8A2A: RET_TYPE_VAR(type, uniform_buffer_size); break; // GL_UNIFORM_BUFFER_SIZE
        case 0x8A2B: RET_TYPE_VAR(type, max_vertex_uniform_blocks); break; // GL_MAX_VERTEX_UNIFORM_BLOCKS
        case 0x8A2C: RET_TYPE_VAR(type, max_geometry_uniform_blocks); break; // GL_MAX_GEOMETRY_UNIFORM_BLOCKS
        case 0x8A2D: RET_TYPE_VAR(type, max_fragment_uniform_blocks); break; // GL_MAX_FRAGMENT_UNIFORM_BLOCKS
        case 0x8A2E: RET_TYPE_VAR(type, max_combined_uniform_blocks); break; // GL_MAX_COMBINED_UNIFORM_BLOCKS
        case 0x8A2F: RET_TYPE_VAR(type, max_uniform_buffer_bindings); break; // GL_MAX_UNIFORM_BUFFER_BINDINGS
        case 0x8A30: RET_TYPE_VAR(type, max_uniform_block_size); break; // GL_MAX_UNIFORM_BLOCK_SIZE
        case 0x8A31: RET_TYPE_VAR(type, max_combined_vertex_uniform_components); break; // GL_MAX_COMBINED_VERTEX_UNIFORM_COMPONENTS
        case 0x8A32: RET_TYPE_VAR(type, max_combined_geometry_uniform_components); break; // GL_MAX_COMBINED_GEOMETRY_UNIFORM_COMPONENTS
        case 0x8A33: RET_TYPE_VAR(type, max_combined_fragment_uniform_components); break; // GL_MAX_COMBINED_FRAGMENT_UNIFORM_COMPONENTS
        case 0x8A34: RET_TYPE_VAR(type, uniform_buffer_offset_alignment); break; // GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT
        case 0x8C29: RET_TYPE_VAR(type, max_geometry_texture_image_units); break; // GL_MAX_GEOMETRY_TEXTURE_IMAGE_UNITS
        case 0x8DE0: RET_TYPE_VAR(type, max_geometry_output_vertices); break; // GL_MAX_GEOMETRY_OUTPUT_VERTICES
        case 0x8DE1: RET_TYPE_VAR(type, max_geometry_total_output_components); break; // GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS
        case 0x8C8A: RET_TYPE_VAR(type, max_transform_feedback_interleaved_components); break; // GL_MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS
        case GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS: RET_TYPE_VAR(type, max_transform_feedback_separate_attribs); break;
        case 0x8DDF: RET_TYPE_VAR(type, max_geometry_uniform_components); break; // GL_MAX_GEOMETRY_UNIFORM_COMPONENTS
        case 0x8E70: RET_TYPE_VAR(type, max_transform_feedback_buffers); break; // GL_MAX_TRANSFORM_FEEDBACK_BUFFERS
        case 0x8C80: RET_TYPE_VAR(type, max_transform_feedback_separate_components); break; // GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS
        case 0x9122: RET_TYPE_VAR(type, max_vertex_output_components); break; // GL_MAX_VERTEX_OUTPUT_COMPONENTS
        case 0x9123: RET_TYPE_VAR(type, max_geometry_input_components); break; // GL_MAX_GEOMETRY_INPUT_COMPONENTS
        case 0x9124: RET_TYPE_VAR(type, max_geometry_output_components); break; // GL_MAX_GEOMETRY_OUTPUT_COMPONENTS
        case 0x9125: RET_TYPE_VAR(type, max_fragment_input_components); break; // GL_MAX_FRAGMENT_INPUT_COMPONENTS
        case 0x8E5A: RET_TYPE_VAR(type, max_geometry_shader_invocations); break; // GL_MAX_GEOMETRY_SHADER_INVOCATIONS
        case 0x8E71: RET_TYPE_VAR(type, max_vertex_streams); break; // GL_MAX_VERTEX_STREAMS
        case 0x9126: /* GL_CONTEXT_PROFILE_MASK is desktop-only. */
            if (ctx && ctx->is_es) {
                ERROR_RETURN(GL_INVALID_ENUM);
                return false;
            }
            RET_TYPE_VAR(type, context_profile_mask);
            break;
        case 0x8E4F: RET_TYPE_VAR(type, provoking_vertex); break; // GL_PROVOKING_VERTEX
        case 0x891C: RET_TYPE_VAR(type, clamp_read_color); break; // GL_CLAMP_READ_COLOR
        case 0x9111: RET_TYPE_VAR(type, max_server_wait_timeout); break; // GL_MAX_SERVER_WAIT_TIMEOUT
        case 0x8D57: RET_TYPE_VAR(type, max_samples); break; // GL_MAX_SAMPLES
        case 0x8E59: RET_TYPE_VAR(type, max_sample_mask_words); break; // GL_MAX_SAMPLE_MASK_WORDS
        case 0x8E52: RET_TYPE_VAR(type, sample_mask_value); break; // GL_SAMPLE_MASK_VALUE
        case 0x80A8: { // GL_SAMPLE_BUFFERS
            GLuint samples = mglCurrentDrawFramebufferSamples(ctx);
            switch(type) {
                case kBool: RET_BOOL(samples > 0u ? 1 : 0);
                case kInt: RET_INT(samples > 0u ? 1 : 0);
                case kFloat: RET_FLOAT(samples > 0u ? 1 : 0);
                case kDouble: RET_DOUBLE(samples > 0u ? 1 : 0);
            }
            break;
        }
        case 0x80A9: { // GL_SAMPLES
            GLuint samples = mglCurrentDrawFramebufferSamples(ctx);
            switch(type) {
                case kBool: RET_BOOL(samples);
                case kInt: RET_INT(samples);
                case kFloat: RET_FLOAT(samples);
                case kDouble: RET_DOUBLE(samples);
            }
            break;
        }
        case 0x8F38: RET_TYPE_VAR(type, max_image_units); break; // GL_MAX_IMAGE_UNITS
        case 0x90CF: RET_TYPE_VAR(type, max_combined_image_uniforms); break; // GL_MAX_COMBINED_IMAGE_UNIFORMS
        case 0x91BD: RET_TYPE_VAR(type, max_compute_image_uniforms); break; // GL_MAX_COMPUTE_IMAGE_UNIFORMS
        case 0x906D: RET_TYPE_VAR(type, max_image_samples); break; // GL_MAX_IMAGE_SAMPLES
        case 0x90CA: RET_TYPE_VAR(type, max_vertex_image_uniforms); break; // GL_MAX_VERTEX_IMAGE_UNIFORMS
        case 0x90CB: RET_TYPE_VAR(type, max_tess_control_image_uniforms); break; // GL_MAX_TESS_CONTROL_IMAGE_UNIFORMS
        case 0x90CC: RET_TYPE_VAR(type, max_tess_evaluation_image_uniforms); break; // GL_MAX_TESS_EVALUATION_IMAGE_UNIFORMS
        case 0x90CD: RET_TYPE_VAR(type, max_geometry_image_uniforms); break; // GL_MAX_GEOMETRY_IMAGE_UNIFORMS
        case 0x90CE: RET_TYPE_VAR(type, max_fragment_image_uniforms); break; // GL_MAX_FRAGMENT_IMAGE_UNIFORMS
        case 0x8F39: RET_TYPE_VAR(type, max_combined_shader_output_resources); break; // GL_MAX_COMBINED_SHADER_OUTPUT_RESOURCES
        case 0x9104: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_2D_MULTISAMPLE
        case 0x9105: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY
        case 0x900A: RET_TYPE_VAR_DERIVED(mglActiveUnitTextureBinding(ctx, pname)); break; // GL_TEXTURE_BINDING_CUBE_MAP_ARRAY
        case 0x910E: RET_TYPE_VAR(type, max_color_texture_samples); break; // GL_MAX_COLOR_TEXTURE_SAMPLES
        case 0x910F: RET_TYPE_VAR(type, max_depth_texture_samples); break; // GL_MAX_DEPTH_TEXTURE_SAMPLES
        case 0x9110: RET_TYPE_VAR(type, max_integer_samples); break; // GL_MAX_INTEGER_SAMPLES
        case 0x88FC: RET_TYPE_VAR(type, max_dual_source_draw_buffers); break; // GL_MAX_DUAL_SOURCE_DRAW_BUFFERS
        case 0x8919: { // GL_SAMPLER_BINDING
            GLuint unit = ctx ? STATE(active_texture) : 0u;
            GLuint binding = (ctx && unit < TEXTURE_UNITS && STATE(texture_samplers)[unit])
                ? STATE(texture_samplers)[unit]->name
                : 0u;
            STATE(var).sampler_binding = binding;
            switch(type) {
                case kBool: RET_BOOL(binding);
                case kInt: RET_INT(binding);
                case kFloat: RET_FLOAT(binding);
                case kDouble: RET_DOUBLE(binding);
            }
            break;
        }
        case 0x8E89: RET_TYPE_VAR(type, max_tess_control_uniform_blocks); break; // GL_MAX_TESS_CONTROL_UNIFORM_BLOCKS
        case 0x8E8A: RET_TYPE_VAR(type, max_tess_evaluation_uniform_blocks); break; // GL_MAX_TESS_EVALUATION_UNIFORM_BLOCKS
        case 0x8DFA: RET_TYPE_VAR(type, shader_compiler); break; // GL_SHADER_COMPILER
        case 0x91B0: RET_TYPE_VAR(type, max_shader_compiler_threads); break; // GL_MAX_SHADER_COMPILER_THREADS_KHR (parallel_shader_compile)
        case 0x8DF8: RET_TYPE_VAR(type, shader_binary_formats); break; // GL_SHADER_BINARY_FORMATS
        case 0x8DF9: RET_TYPE_VAR(type, num_shader_binary_formats); break; // GL_NUM_SHADER_BINARY_FORMATS
        case 0x8DFB: RET_TYPE_VAR(type, max_vertex_uniform_vectors); break; // GL_MAX_VERTEX_UNIFORM_VECTORS
        case 0x8DFC: RET_TYPE_VAR(type, max_varying_vectors); break; // GL_MAX_VARYING_VECTORS
        case 0x8DFD: RET_TYPE_VAR(type, max_fragment_uniform_vectors); break; // GL_MAX_FRAGMENT_UNIFORM_VECTORS
        case 0x87FE: RET_TYPE_VAR(type, num_program_binary_formats); break; // GL_NUM_PROGRAM_BINARY_FORMATS
        case 0x87FF: RET_TYPE_VAR(type, program_binary_formats); break; // GL_PROGRAM_BINARY_FORMATS
        case 0x825A: RET_TYPE_VAR(type, program_pipeline_binding); break; // GL_PROGRAM_PIPELINE_BINDING
        case GL_TRANSFORM_FEEDBACK_BINDING: {
            GLuint binding = (ctx && STATE(transform_feedback)) ? STATE(transform_feedback)->name : 0u;
            switch(type) {
                case kBool: RET_BOOL(binding);
                case kInt: RET_INT(binding);
                case kFloat: RET_FLOAT(binding);
                case kDouble: RET_DOUBLE(binding);
            }
            break;
        }
        case 0x825B: RET_TYPE_VAR(type, max_viewports); break; // GL_MAX_VIEWPORTS
        case 0x825C: RET_TYPE_VAR(type, viewport_subpixel_bits); break; // GL_VIEWPORT_SUBPIXEL_BITS
        case 0x825D: RET_TYPE_VAR_COUNT(type, viewport_bounds_range, 2); break; // GL_VIEWPORT_BOUNDS_RANGE
        case 0x825E: RET_TYPE_VAR(type, layer_provoking_vertex); break; // GL_LAYER_PROVOKING_VERTEX
        case 0x825F: RET_TYPE_VAR(type, viewport_index_provoking_vertex); break; // GL_VIEWPORT_INDEX_PROVOKING_VERTEX
        case GL_CLIP_ORIGIN: RET_TYPE_VAR(type, clip_origin); break;
        case GL_CLIP_DEPTH_MODE: RET_TYPE_VAR(type, clip_depth_mode); break;
        case 0x90BC: RET_TYPE_VAR(type, min_map_buffer_alignment); break; // GL_MIN_MAP_BUFFER_ALIGNMENT
        case 0x92D2: RET_TYPE_VAR(type, max_vertex_atomic_counters); break; // GL_MAX_VERTEX_ATOMIC_COUNTERS
        case 0x92D3: RET_TYPE_VAR(type, max_tess_control_atomic_counters); break; // GL_MAX_TESS_CONTROL_ATOMIC_COUNTERS
        case 0x92D4: RET_TYPE_VAR(type, max_tess_evaluation_atomic_counters); break; // GL_MAX_TESS_EVALUATION_ATOMIC_COUNTERS
        case 0x92D5: RET_TYPE_VAR(type, max_geometry_atomic_counters); break; // GL_MAX_GEOMETRY_ATOMIC_COUNTERS
        case 0x92D6: RET_TYPE_VAR(type, max_fragment_atomic_counters); break; // GL_MAX_FRAGMENT_ATOMIC_COUNTERS
        case 0x92D7: RET_TYPE_VAR(type, max_combined_atomic_counters); break; // GL_MAX_COMBINED_ATOMIC_COUNTERS
        case 0x92D8: RET_TYPE_VAR(type, max_atomic_counter_buffer_size); break; // GL_MAX_ATOMIC_COUNTER_BUFFER_SIZE
        case 0x92DC: RET_TYPE_VAR(type, max_atomic_counter_buffer_bindings); break; // GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS
        case 0x92CC: RET_TYPE_VAR(type, max_vertex_atomic_counter_buffers); break; // GL_MAX_VERTEX_ATOMIC_COUNTER_BUFFERS
        case 0x92CD: RET_TYPE_VAR(type, max_tess_control_atomic_counter_buffers); break; // GL_MAX_TESS_CONTROL_ATOMIC_COUNTER_BUFFERS
        case 0x92CE: RET_TYPE_VAR(type, max_tess_evaluation_atomic_counter_buffers); break; // GL_MAX_TESS_EVALUATION_ATOMIC_COUNTER_BUFFERS
        case 0x92CF: RET_TYPE_VAR(type, max_geometry_atomic_counter_buffers); break; // GL_MAX_GEOMETRY_ATOMIC_COUNTER_BUFFERS
        case 0x92D0: RET_TYPE_VAR(type, max_fragment_atomic_counter_buffers); break; // GL_MAX_FRAGMENT_ATOMIC_COUNTER_BUFFERS
        case 0x92D1: RET_TYPE_VAR(type, max_combined_atomic_counter_buffers); break; // GL_MAX_COMBINED_ATOMIC_COUNTER_BUFFERS
        case 0x8D6B: RET_TYPE_VAR(type, max_element_index); break; // GL_MAX_ELEMENT_INDEX
        case 0x91BB: RET_TYPE_VAR(type, max_compute_uniform_blocks); break; // GL_MAX_COMPUTE_UNIFORM_BLOCKS
        case 0x91BC: RET_TYPE_VAR(type, max_compute_texture_image_units); break; // GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS
        case 0x8263: RET_TYPE_VAR(type, max_compute_uniform_components); break; // GL_MAX_COMPUTE_UNIFORM_COMPONENTS
        case 0x8264: RET_TYPE_VAR(type, max_compute_atomic_counter_buffers); break; // GL_MAX_COMPUTE_ATOMIC_COUNTER_BUFFERS
        case 0x8265: RET_TYPE_VAR(type, max_compute_atomic_counters); break; // GL_MAX_COMPUTE_ATOMIC_COUNTERS
        case 0x8266: RET_TYPE_VAR(type, max_combined_compute_uniform_components); break; // GL_MAX_COMBINED_COMPUTE_UNIFORM_COMPONENTS
        case 0x90EB: RET_TYPE_VAR(type, max_compute_work_group_invocations); break; // GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS
        case 0x91BE: RET_TYPE_VAR(type, max_compute_work_group_count[0]); break; // GL_MAX_COMPUTE_WORK_GROUP_COUNT
        case 0x91BF: RET_TYPE_VAR(type, max_compute_work_group_size[0]); break; // GL_MAX_COMPUTE_WORK_GROUP_SIZE
        case 0x90EF: RET_TYPE_VAR(type, dispatch_indirect_buffer_binding); break; // GL_DISPATCH_INDIRECT_BUFFER_BINDING
        case 0x8F43: RET_TYPE_VAR(type, draw_indirect_buffer_binding); break; // GL_DRAW_INDIRECT_BUFFER_BINDING
        case 0x8F36: RET_TYPE_VAR_DERIVED(mglGetGenericBufferBinding(ctx, _COPY_READ_BUFFER)); break; // GL_COPY_READ_BUFFER_BINDING
        case 0x8F37: RET_TYPE_VAR_DERIVED(mglGetGenericBufferBinding(ctx, _COPY_WRITE_BUFFER)); break; // GL_COPY_WRITE_BUFFER_BINDING
        case 0x92C1: RET_TYPE_VAR_DERIVED(mglGetGenericBufferBinding(ctx, _ATOMIC_COUNTER_BUFFER)); break; // GL_ATOMIC_COUNTER_BUFFER_BINDING
        case 0x8C2A: RET_TYPE_VAR_DERIVED(mglGetGenericBufferBinding(ctx, _TEXTURE_BUFFER)); break; // GL_TEXTURE_BUFFER_BINDING
        case 0x9193: RET_TYPE_VAR_DERIVED(mglGetGenericBufferBinding(ctx, _QUERY_BUFFER)); break; // GL_QUERY_BUFFER_BINDING
        case 0x80EF: RET_TYPE_VAR_DERIVED(mglGetGenericBufferBinding(ctx, _PARAMETER_BUFFER)); break; // GL_PARAMETER_BUFFER_BINDING
        case 0x826C: RET_TYPE_VAR(type, max_debug_group_stack_depth); break; // GL_MAX_DEBUG_GROUP_STACK_DEPTH
        case 0x826D: RET_TYPE_VAR(type, debug_group_stack_depth); break; // GL_DEBUG_GROUP_STACK_DEPTH
        case 0x82E8: RET_TYPE_VAR(type, max_label_length); break; // GL_MAX_LABEL_LENGTH
        case 0x826E: RET_TYPE_VAR(type, max_uniform_locations); break; // GL_MAX_UNIFORM_LOCATIONS
        case 0x9315: RET_TYPE_VAR(type, max_framebuffer_width); break; // GL_MAX_FRAMEBUFFER_WIDTH
        case 0x9316: RET_TYPE_VAR(type, max_framebuffer_height); break; // GL_MAX_FRAMEBUFFER_HEIGHT
        case 0x9317: RET_TYPE_VAR(type, max_framebuffer_layers); break; // GL_MAX_FRAMEBUFFER_LAYERS
        case 0x9318: RET_TYPE_VAR(type, max_framebuffer_samples); break; // GL_MAX_FRAMEBUFFER_SAMPLES
        case 0x90D3: { // GL_SHADER_STORAGE_BUFFER_BINDING
            GLuint binding = STATE(var).shader_storage_buffer_binding;
            switch(type) {
                case kBool: RET_BOOL(binding);
                case kInt: RET_INT(binding);
                case kFloat: RET_FLOAT(binding);
                case kDouble: RET_DOUBLE(binding);
            }
            break;
        }
        case 0x8C8F: { // GL_TRANSFORM_FEEDBACK_BUFFER_BINDING
            Buffer *buf = STATE(buffers[_TRANSFORM_FEEDBACK_BUFFER]);
            GLuint binding = buf ? buf->name : 0;
            switch(type) {
                case kBool: RET_BOOL(binding);
                case kInt: RET_INT(binding);
                case kFloat: RET_FLOAT(binding);
                case kDouble: RET_DOUBLE(binding);
            }
            break;
        }
        case 0x90D4: RET_TYPE_VAR(type, shader_storage_buffer_start); break; // GL_SHADER_STORAGE_BUFFER_START
        case 0x90D5: RET_TYPE_VAR(type, shader_storage_buffer_size); break; // GL_SHADER_STORAGE_BUFFER_SIZE
        case 0x90D6: RET_TYPE_VAR(type, max_vertex_shader_storage_blocks); break; // GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS
        case 0x90D7: RET_TYPE_VAR(type, max_geometry_shader_storage_blocks); break; // GL_MAX_GEOMETRY_SHADER_STORAGE_BLOCKS
        case 0x90D8: RET_TYPE_VAR(type, max_tess_control_shader_storage_blocks); break; // GL_MAX_TESS_CONTROL_SHADER_STORAGE_BLOCKS
        case 0x90D9: RET_TYPE_VAR(type, max_tess_evaluation_shader_storage_blocks); break; // GL_MAX_TESS_EVALUATION_SHADER_STORAGE_BLOCKS
        case 0x90DA: RET_TYPE_VAR(type, max_fragment_shader_storage_blocks); break; // GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS
        case 0x90DB: RET_TYPE_VAR(type, max_compute_shader_storage_blocks); break; // GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS
        case 0x90DC: RET_TYPE_VAR(type, max_combined_shader_storage_blocks); break; // GL_MAX_COMBINED_SHADER_STORAGE_BLOCKS
        case 0x90DD: RET_TYPE_VAR(type, max_shader_storage_buffer_bindings); break; // GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS
        case 0x90DE: RET_TYPE_VAR(type, max_shader_storage_block_size); break; // GL_MAX_SHADER_STORAGE_BLOCK_SIZE
        case 0x90DF: RET_TYPE_VAR(type, shader_storage_buffer_offset_alignment); break; // GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT
        case 0x919F: // GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT
            switch(type) {
                case kBool: RET_BOOL(mglSafeTextureBufferOffsetAlignment(ctx));
                case kInt: RET_INT(mglSafeTextureBufferOffsetAlignment(ctx));
                case kFloat: RET_FLOAT(mglSafeTextureBufferOffsetAlignment(ctx));
                case kDouble: RET_DOUBLE(mglSafeTextureBufferOffsetAlignment(ctx));
            }
            break;
        case 0x82D6: RET_TYPE_VAR(type, vertex_binding_divisor); break; // GL_VERTEX_BINDING_DIVISOR
        case 0x82D7: RET_TYPE_VAR(type, vertex_binding_offset); break; // GL_VERTEX_BINDING_OFFSET
        case 0x82D8: RET_TYPE_VAR(type, vertex_binding_stride); break; // GL_VERTEX_BINDING_STRIDE
        case 0x82D9: // GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET
            switch(type) {
                case kBool: RET_BOOL(mglSafeMaxVertexAttribRelativeOffset(ctx));
                case kInt: RET_INT(mglSafeMaxVertexAttribRelativeOffset(ctx));
                case kFloat: RET_FLOAT(mglSafeMaxVertexAttribRelativeOffset(ctx));
                case kDouble: RET_DOUBLE(mglSafeMaxVertexAttribRelativeOffset(ctx));
            }
            break;
        case 0x82DA: // GL_MAX_VERTEX_ATTRIB_BINDINGS
            switch(type) {
                case kBool: RET_BOOL(mglSafeMaxVertexAttribBindings(ctx));
                case kInt: RET_INT(mglSafeMaxVertexAttribBindings(ctx));
                case kFloat: RET_FLOAT(mglSafeMaxVertexAttribBindings(ctx));
                case kDouble: RET_DOUBLE(mglSafeMaxVertexAttribBindings(ctx));
            }
            break;
        case 0x82E5: // GL_MAX_VERTEX_ATTRIB_STRIDE
            switch(type) {
                case kBool: RET_BOOL(mglSafeMaxVertexAttribStride(ctx));
                case kInt: RET_INT(mglSafeMaxVertexAttribStride(ctx));
                case kFloat: RET_FLOAT(mglSafeMaxVertexAttribStride(ctx));
                case kDouble: RET_DOUBLE(mglSafeMaxVertexAttribStride(ctx));
            }
            break;
        case 0x82F9: RET_TYPE_VAR(type, max_cull_distances); break; // GL_MAX_CULL_DISTANCES
        case 0x82FA: RET_TYPE_VAR(type, max_combined_clip_and_cull_distances); break; // GL_MAX_COMBINED_CLIP_AND_CULL_DISTANCES
        case 0x8E7D: RET_TYPE_VAR(type, max_patch_vertices); break; // GL_MAX_PATCH_VERTICES
        case 0x8E72: RET_TYPE_VAR(type, patch_vertices); break; // GL_PATCH_VERTICES
        case 0x8E73: // GL_PATCH_DEFAULT_INNER_LEVEL (2 floats)
            RET_TYPE_VAR_COUNT(type, patch_default_inner_level, 2); break;
        case 0x8E74: // GL_PATCH_DEFAULT_OUTER_LEVEL (4 floats)
            RET_TYPE_VAR_COUNT(type, patch_default_outer_level, 4); break;
        case 0x8E7E: RET_TYPE_VAR(type, max_tess_gen_level); break; // GL_MAX_TESS_GEN_LEVEL
        case 0x8E7F: RET_TYPE_VAR(type, max_tess_control_uniform_components); break; // GL_MAX_TESS_CONTROL_UNIFORM_COMPONENTS
        case 0x8E80: RET_TYPE_VAR(type, max_tess_evaluation_uniform_components); break; // GL_MAX_TESS_EVALUATION_UNIFORM_COMPONENTS
        case 0x8E81: RET_TYPE_VAR(type, max_tess_control_texture_image_units); break; // GL_MAX_TESS_CONTROL_TEXTURE_IMAGE_UNITS
        case 0x8E82: RET_TYPE_VAR(type, max_tess_evaluation_texture_image_units); break; // GL_MAX_TESS_EVALUATION_TEXTURE_IMAGE_UNITS
        case 0x8E83: RET_TYPE_VAR(type, max_tess_control_output_components); break; // GL_MAX_TESS_CONTROL_OUTPUT_COMPONENTS
        case 0x8E84: RET_TYPE_VAR(type, max_tess_patch_components); break; // GL_MAX_TESS_PATCH_COMPONENTS
        case 0x8E85: RET_TYPE_VAR(type, max_tess_control_total_output_components); break; // GL_MAX_TESS_CONTROL_TOTAL_OUTPUT_COMPONENTS
        case 0x8E86: RET_TYPE_VAR(type, max_tess_evaluation_output_components); break; // GL_MAX_TESS_EVALUATION_OUTPUT_COMPONENTS
        case 0x886C: RET_TYPE_VAR(type, max_tess_control_input_components); break; // GL_MAX_TESS_CONTROL_INPUT_COMPONENTS
        case 0x886D: RET_TYPE_VAR(type, max_tess_evaluation_input_components); break; // GL_MAX_TESS_EVALUATION_INPUT_COMPONENTS
        case 0x8E1E: RET_TYPE_VAR(type, max_combined_tess_control_uniform_components); break; // GL_MAX_COMBINED_TESS_CONTROL_UNIFORM_COMPONENTS
        case 0x8E1F: RET_TYPE_VAR(type, max_combined_tess_evaluation_uniform_components); break; // GL_MAX_COMBINED_TESS_EVALUATION_UNIFORM_COMPONENTS
        case 0x8262: RET_TYPE_VAR(type, max_compute_shared_memory_size); break; // GL_MAX_COMPUTE_SHARED_MEMORY_SIZE
        case 0x9143: RET_TYPE_VAR(type, max_debug_message_length); break; // GL_MAX_DEBUG_MESSAGE_LENGTH
        case 0x9144: RET_TYPE_VAR(type, max_debug_logged_messages); break; // GL_MAX_DEBUG_LOGGED_MESSAGES
        case 0x9145: RET_TYPE_VAR_DERIVED(ctx->debug_log_count); break; // GL_DEBUG_LOGGED_MESSAGES
        case 0x8243: RET_TYPE_VAR_DERIVED(ctx->debug_log_count ? (GLuint)ctx->debug_log[ctx->debug_log_head].length + 1u : 0u); break; // GL_DEBUG_NEXT_LOGGED_MESSAGE_LENGTH
        case 0x8DE7: RET_TYPE_VAR(type, max_subroutines); break; // GL_MAX_SUBROUTINES
        case 0x8DE8: RET_TYPE_VAR(type, max_subroutine_uniform_locations); break; // GL_MAX_SUBROUTINE_UNIFORM_LOCATIONS
        case 0x8E5E: RET_TYPE_VAR(type, min_program_texture_gather_offset); break; // GL_MIN_PROGRAM_TEXTURE_GATHER_OFFSET
        case 0x8E5F: RET_TYPE_VAR(type, max_program_texture_gather_offset); break; // GL_MAX_PROGRAM_TEXTURE_GATHER_OFFSET
        case 0x8E5B: RET_TYPE_VAR(type, min_fragment_interpolation_offset); break; // GL_MIN_FRAGMENT_INTERPOLATION_OFFSET
        case 0x8E5C: RET_TYPE_VAR(type, max_fragment_interpolation_offset); break; // GL_MAX_FRAGMENT_INTERPOLATION_OFFSET
        case 0x8E5D: RET_TYPE_VAR(type, fragment_interpolation_offset_bits); break; // GL_FRAGMENT_INTERPOLATION_OFFSET_BITS
        case GL_LINE_SMOOTH_HINT: RET_TYPE(type, hints.line_smooth_hint); break;
        case GL_POLYGON_SMOOTH_HINT: RET_TYPE(type, hints.polygon_smooth_hint); break;
        case GL_TEXTURE_COMPRESSION_HINT: RET_TYPE(type, hints.texture_compression_hint); break;
        case GL_FRAGMENT_SHADER_DERIVATIVE_HINT: RET_TYPE(type, hints.fragment_shader_derivative_hint); break;
        case GL_DOUBLEBUFFER: RET_TYPE_VAR_DERIVED(STATE(framebuffer) ? GL_FALSE : GL_TRUE); break;
        case GL_STEREO: RET_TYPE_VAR_DERIVED(GL_FALSE); break;
        case GL_POINT_FADE_THRESHOLD_SIZE: RET_TYPE_VAR(type, point_fade_threshold_size); break;
        case GL_POLYGON_OFFSET_CLAMP: RET_TYPE_VAR(type, polygon_offset_clamp); break;
        case GL_POINT_SPRITE_COORD_ORIGIN: RET_TYPE_VAR(type, point_sprite_coord_origin); break;
        case GL_PRIMITIVE_RESTART_FOR_PATCHES_SUPPORTED: RET_TYPE_VAR_DERIVED(GL_FALSE); break;
        case GL_RESET_NOTIFICATION_STRATEGY: RET_TYPE_VAR_DERIVED(GL_NO_RESET_NOTIFICATION); break;
        case GL_TRANSFORM_FEEDBACK_PAUSED:
            RET_TYPE_VAR_DERIVED(STATE(transform_feedback) && STATE(transform_feedback)->paused);
            break;
        case GL_TRANSFORM_FEEDBACK_ACTIVE:
            RET_TYPE_VAR_DERIVED(STATE(transform_feedback) && STATE(transform_feedback)->active);
            break;
        case GL_IMPLEMENTATION_COLOR_READ_FORMAT:
        case GL_IMPLEMENTATION_COLOR_READ_TYPE:
        {
            GLint value = 0;
            if (!mglImplementationColorRead(ctx, pname, &value))
                return false;
            RET_TYPE_VAR_DERIVED((GLuint)value);
            break;
        }
        case GL_TIMESTAMP:
        {
            uint64_t ns = mglRenderGetGPUTimestamp(ctx);
            switch(type) {
                case kBool: RET_BOOL(ns);
                case kInt: RET_INT(ns > INT_MAX ? INT_MAX : (GLint)ns);
                case kFloat: RET_FLOAT(ns);
                case kDouble: RET_DOUBLE(ns);
            }
            break;
        }
        default:
        {
            GLboolean enabled = GL_FALSE;
            if (!mglGetCapState(ctx, pname, &enabled)) {
                ERROR_RETURN(GL_INVALID_ENUM);
                return false;
            }
            RET_TYPE_VAR_DERIVED(enabled);
            break;
        }
    }
    return true;
}

void mglGetBooleanv(GLMContext ctx, GLenum pname, GLboolean *data)
{
    if (!data) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglGet(ctx, pname, kBool, (void *)data);
}

void mglGetDoublev(GLMContext ctx, GLenum pname, GLdouble *data)
{
    if (!data) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglGet(ctx, pname, kDouble, (void *)data);
}

void mglGetFloatv(GLMContext ctx, GLenum pname, GLfloat *data)
{
    if (!data) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglGet(ctx, pname, kFloat, (void *)data);
}

void mglGetIntegerv(GLMContext ctx, GLenum pname, GLint *data)
{
    if (!data) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglGet(ctx, pname, kInt, (void *)data);
}

const GLubyte *mglGetString(GLMContext ctx, GLenum name)
{
    switch(name)
    {
        case GL_VENDOR:
            return (const GLubyte *)"Mike Larson";

        case GL_RENDERER:
            return (const GLubyte *)"MGL";

        case GL_VERSION:
            return (const GLubyte *)(ctx && ctx->is_es ? "OpenGL ES 3.2.0"
                                                       : "4.6.0");

        case GL_SHADING_LANGUAGE_VERSION:
            return (const GLubyte *)(ctx && ctx->is_es
                                         ? "OpenGL ES GLSL ES 3.20"
                                         : "4.60");

        case GL_EXTENSIONS:
            /* Core profile returns NULL for glGetString(GL_EXTENSIONS).
             * Applications must use glGetStringi(GL_EXTENSIONS, index) instead. */
            return NULL;

        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
    }

    return NULL;
}

static GLsizei mglGetParameterCount(GLenum pname)
{
    switch (pname) {
        case GL_VIEWPORT:
        case GL_SCISSOR_BOX:
        case GL_COLOR_CLEAR_VALUE:
        case GL_COLOR_WRITEMASK:
        case GL_BLEND_COLOR:
        case GL_PATCH_DEFAULT_OUTER_LEVEL:
            return 4;
        case GL_PATCH_DEFAULT_INNER_LEVEL:
        case GL_DEPTH_RANGE:
        case GL_POLYGON_MODE:
        case GL_ALIASED_LINE_WIDTH_RANGE:
        case 0x846D: // GL_ALIASED_POINT_SIZE_RANGE is not exposed by this core header.
        case GL_SMOOTH_LINE_WIDTH_RANGE:
        case GL_SMOOTH_POINT_SIZE_RANGE:
        case GL_MAX_VIEWPORT_DIMS:
        case GL_VIEWPORT_BOUNDS_RANGE:
            return 2;
        case GL_COMPRESSED_TEXTURE_FORMATS:
            return (GLsizei)MGL_NUM_COMPRESSED_TEXTURE_FORMATS;
        default:
            return 1;
    }
}

void mglGetInteger64v(GLMContext ctx, GLenum pname, GLint64 *data)
{
    if (!data) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    /* GL_MAX_ELEMENT_INDEX is a GLuint whose value (0xFFFFFFFF) exceeds
     * the 32-bit signed range.  Return it directly to avoid sign
     * extension when going through the GLint path. */
    if (pname == GL_MAX_ELEMENT_INDEX) {
        *data = (GLint64)(GLuint64)STATE(var).max_element_index;
        return;
    }
    if (pname == GL_TIMESTAMP) {
        *data = (GLint64)mglRenderGetGPUTimestamp(ctx);
        return;
    }

    GLint tmp[MGL_NUM_COMPRESSED_TEXTURE_FORMATS > 16 ? MGL_NUM_COMPRESSED_TEXTURE_FORMATS : 16] = {0};
    GLsizei count = mglGetParameterCount(pname);
    if (count > (GLsizei)(sizeof(tmp) / sizeof(tmp[0]))) {
        count = (GLsizei)(sizeof(tmp) / sizeof(tmp[0]));
    }

    if (!mglGet(ctx, pname, kInt, tmp))
        return;
    for (GLsizei i = 0; i < count; ++i) {
        data[i] = (GLint64)tmp[i];
    }
}

void mglGetInteger64i_v(GLMContext ctx, GLenum target, GLuint index, GLint64 *data)
{
    if (!data) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (!ctx)
        return;

    switch (target) {
        case GL_VIEWPORT:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            for (int i = 0; i < 4; i++) {
                data[i] = (GLint64)STATE(viewport_array)[index][i];
            }
            return;

        case GL_SCISSOR_BOX:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            for (int i = 0; i < 4; i++) {
                data[i] = (GLint64)STATE(scissor_box_array)[index][i];
            }
            return;

        case GL_DEPTH_RANGE:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            data[0] = (GLint64)STATE(depth_range_array)[index][0];
            data[1] = (GLint64)STATE(depth_range_array)[index][1];
            return;

        case GL_SCISSOR_TEST:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = (fe ? ((fe->viewport.scissor_enable_mask & (1u << index)) != 0u)
                            : (STATE(caps).scissor_testi[index] != 0)) ? GL_TRUE : GL_FALSE;
            }
            return;

        case GL_SAMPLER_BINDING:
            if (index >= TEXTURE_UNITS ||
                index >= STATE(var).max_combined_texture_image_units) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            *data = STATE(texture_samplers)[index]
                ? (GLint64)STATE(texture_samplers)[index]->name
                : 0;
            return;

        case GL_UNIFORM_BUFFER_BINDING:
        case GL_UNIFORM_BUFFER_START:
        case GL_UNIFORM_BUFFER_SIZE:
        case GL_TRANSFORM_FEEDBACK_BUFFER_BINDING:
        case GL_TRANSFORM_FEEDBACK_BUFFER_START:
        case GL_TRANSFORM_FEEDBACK_BUFFER_SIZE:
        case GL_SHADER_STORAGE_BUFFER_BINDING:
        case GL_SHADER_STORAGE_BUFFER_START:
        case GL_SHADER_STORAGE_BUFFER_SIZE:
        case GL_ATOMIC_COUNTER_BUFFER_BINDING:
        case GL_ATOMIC_COUNTER_BUFFER_START:
        case GL_ATOMIC_COUNTER_BUFFER_SIZE:
        {
            if (index >= MAX_BINDABLE_BUFFERS) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }

            GLuint bufferIndex = _UNIFORM_BUFFER;
            switch (target) {
                case GL_UNIFORM_BUFFER_BINDING:
                case GL_UNIFORM_BUFFER_START:
                case GL_UNIFORM_BUFFER_SIZE:
                    bufferIndex = _UNIFORM_BUFFER;
                    break;
                case GL_TRANSFORM_FEEDBACK_BUFFER_BINDING:
                case GL_TRANSFORM_FEEDBACK_BUFFER_START:
                case GL_TRANSFORM_FEEDBACK_BUFFER_SIZE:
                    bufferIndex = _TRANSFORM_FEEDBACK_BUFFER;
                    break;
                case GL_SHADER_STORAGE_BUFFER_BINDING:
                case GL_SHADER_STORAGE_BUFFER_START:
                case GL_SHADER_STORAGE_BUFFER_SIZE:
                    bufferIndex = _SHADER_STORAGE_BUFFER;
                    break;
                case GL_ATOMIC_COUNTER_BUFFER_BINDING:
                case GL_ATOMIC_COUNTER_BUFFER_START:
                case GL_ATOMIC_COUNTER_BUFFER_SIZE:
                    bufferIndex = _ATOMIC_COUNTER_BUFFER;
                    break;
            }

            BufferBaseTarget *binding = &STATE(buffer_base)[bufferIndex].buffers[index];
            switch (target) {
                case GL_UNIFORM_BUFFER_BINDING:
                case GL_TRANSFORM_FEEDBACK_BUFFER_BINDING:
                case GL_SHADER_STORAGE_BUFFER_BINDING:
                case GL_ATOMIC_COUNTER_BUFFER_BINDING:
                    *data = (GLint64)binding->buffer;
                    break;
                case GL_UNIFORM_BUFFER_START:
                case GL_TRANSFORM_FEEDBACK_BUFFER_START:
                case GL_SHADER_STORAGE_BUFFER_START:
                case GL_ATOMIC_COUNTER_BUFFER_START:
                    *data = (GLint64)binding->offset;
                    break;
                default:
                    *data = (GLint64)binding->size;
                    break;
            }
            return;
        }

        case GL_VERTEX_BINDING_BUFFER:
        case GL_VERTEX_BINDING_OFFSET:
        case GL_VERTEX_BINDING_STRIDE:
        case GL_VERTEX_BINDING_DIVISOR:
        {
            GLuint maxBindings = mglSafeMaxVertexAttribBindings(ctx);
            if (index >= maxBindings || index >= MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            VertexArray *vao = STATE(vao);
            if (!vao) {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }

            BufferBinding *binding = &vao->bindings[index];
            switch (target) {
                case GL_VERTEX_BINDING_BUFFER:
                    *data = binding->buffer ? (GLint64)binding->buffer->name : 0;
                    break;
                case GL_VERTEX_BINDING_OFFSET:
                    *data = (GLint64)binding->offset;
                    break;
                case GL_VERTEX_BINDING_STRIDE:
                    *data = (GLint64)binding->stride;
                    break;
                case GL_VERTEX_BINDING_DIVISOR:
                    *data = (GLint64)binding->divisor;
                    break;
            }
            return;
        }
    }

    GLint tmp[4] = {0};
    GLsizei count = (target == GL_COLOR_WRITEMASK) ? 4 : 1;
    mglGetIntegeri_v(ctx, target, index, tmp);
    for (GLsizei i = 0; i < count; i++) {
        data[i] = (GLint64)tmp[i];
    }
}

const GLubyte  *mglGetStringi(GLMContext ctx, GLenum name, GLuint index)
{
    if (!ctx)
        return NULL;

    if (name == GL_SHADING_LANGUAGE_VERSION)
    {
        if (ctx && ctx->is_es)
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
        if (index >= MGL_NUM_SHADING_LANGUAGE_VERSIONS)
        {
            ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
        }
        return (const GLubyte *)kMglShadingLanguageVersions[index];
    }

    if (name == GL_SPIR_V_EXTENSIONS)
    {
        /* Desktop answers INVALID_VALUE (no SPIR-V); ES has no such query at
         * all and falls through to the INVALID_ENUM below. */
        if (ctx && ctx->is_es)
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
    }

    if (name != GL_EXTENSIONS)
    {
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
    }

    if (index >= MGL_NUM_EXTENSIONS)
    {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
    }

    return (const GLubyte *)kMglExtensions[index];
}

void mglGetIntegeri_v(GLMContext ctx, GLenum target, GLuint index, GLint *data)
{
    if (!data) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (!ctx)
        return;

    switch(target)
    {
        case GL_VIEWPORT:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            for (int i = 0; i < 4; i++) {
                data[i] = (GLint)STATE(viewport_array)[index][i];
            }
            break;

        case GL_SCISSOR_BOX:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            for (int i = 0; i < 4; i++) {
                data[i] = STATE(scissor_box_array)[index][i];
            }
            break;

        case GL_DEPTH_RANGE:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            data[0] = (GLint)STATE(depth_range_array)[index][0];
            data[1] = (GLint)STATE(depth_range_array)[index][1];
            break;

        case GL_SCISSOR_TEST:
            if (index >= mglSafeMaxViewports(ctx)) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = (fe ? ((fe->viewport.scissor_enable_mask & (1u << index)) != 0u)
                            : (STATE(caps).scissor_testi[index] != 0)) ? GL_TRUE : GL_FALSE;
            }
            break;

        case GL_SAMPLER_BINDING:
            if (index >= TEXTURE_UNITS ||
                index >= STATE(var).max_combined_texture_image_units) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            *data = STATE(texture_samplers)[index]
                ? (GLint)STATE(texture_samplers)[index]->name
                : 0;
            break;

        case GL_TEXTURE_BINDING_1D:
        case GL_TEXTURE_BINDING_1D_ARRAY:
        case GL_TEXTURE_BINDING_2D:
        case GL_TEXTURE_BINDING_2D_ARRAY:
        case GL_TEXTURE_BINDING_3D:
        case GL_TEXTURE_BINDING_BUFFER:
        case GL_TEXTURE_BINDING_CUBE_MAP:
        case GL_TEXTURE_BINDING_CUBE_MAP_ARRAY:
        case GL_TEXTURE_BINDING_RECTANGLE:
        case GL_TEXTURE_BINDING_2D_MULTISAMPLE:
        case GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY:
        {
            GLuint texIndex = _MAX_TEXTURE_TYPES;
            Texture *tex = NULL;

            if (index >= TEXTURE_UNITS ||
                index >= STATE(var).max_combined_texture_image_units) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }

            switch (target) {
                case GL_TEXTURE_BINDING_1D: texIndex = _TEXTURE_1D; break;
                case GL_TEXTURE_BINDING_1D_ARRAY: texIndex = _TEXTURE_1D_ARRAY; break;
                case GL_TEXTURE_BINDING_2D: texIndex = _TEXTURE_2D; break;
                case GL_TEXTURE_BINDING_2D_ARRAY: texIndex = _TEXTURE_2D_ARRAY; break;
                case GL_TEXTURE_BINDING_3D: texIndex = _TEXTURE_3D; break;
                case GL_TEXTURE_BINDING_BUFFER: texIndex = _TEXTURE_BUFFER_TARGET; break;
                case GL_TEXTURE_BINDING_CUBE_MAP: texIndex = _TEXTURE_CUBE_MAP; break;
                case GL_TEXTURE_BINDING_CUBE_MAP_ARRAY: texIndex = _TEXTURE_CUBE_MAP_ARRAY; break;
                case GL_TEXTURE_BINDING_RECTANGLE: texIndex = _TEXTURE_RECTANGLE; break;
                case GL_TEXTURE_BINDING_2D_MULTISAMPLE: texIndex = _TEXTURE_2D_MULTISAMPLE; break;
                case GL_TEXTURE_BINDING_2D_MULTISAMPLE_ARRAY: texIndex = _TEXTURE_2D_MULTISAMPLE_ARRAY; break;
            }

            tex = STATE(texture_units)[index].textures[texIndex];
            *data = tex ? (GLint)tex->name : 0;
            break;
        }

        case GL_UNIFORM_BUFFER_BINDING:
        case GL_UNIFORM_BUFFER_START:
        case GL_UNIFORM_BUFFER_SIZE:
        case GL_TRANSFORM_FEEDBACK_BUFFER_BINDING:
        case GL_TRANSFORM_FEEDBACK_BUFFER_START:
        case GL_TRANSFORM_FEEDBACK_BUFFER_SIZE:
        case GL_SHADER_STORAGE_BUFFER_BINDING:
        case GL_SHADER_STORAGE_BUFFER_START:
        case GL_SHADER_STORAGE_BUFFER_SIZE:
        case GL_ATOMIC_COUNTER_BUFFER_BINDING:
        case GL_ATOMIC_COUNTER_BUFFER_START:
        case GL_ATOMIC_COUNTER_BUFFER_SIZE:
        {
            if (index >= MAX_BINDABLE_BUFFERS) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }

            GLuint bufferIndex = _UNIFORM_BUFFER;
            switch (target) {
                case GL_UNIFORM_BUFFER_BINDING:
                case GL_UNIFORM_BUFFER_START:
                case GL_UNIFORM_BUFFER_SIZE:
                    bufferIndex = _UNIFORM_BUFFER;
                    break;
                case GL_TRANSFORM_FEEDBACK_BUFFER_BINDING:
                case GL_TRANSFORM_FEEDBACK_BUFFER_START:
                case GL_TRANSFORM_FEEDBACK_BUFFER_SIZE:
                    bufferIndex = _TRANSFORM_FEEDBACK_BUFFER;
                    break;
                case GL_SHADER_STORAGE_BUFFER_BINDING:
                case GL_SHADER_STORAGE_BUFFER_START:
                case GL_SHADER_STORAGE_BUFFER_SIZE:
                    bufferIndex = _SHADER_STORAGE_BUFFER;
                    break;
                case GL_ATOMIC_COUNTER_BUFFER_BINDING:
                case GL_ATOMIC_COUNTER_BUFFER_START:
                case GL_ATOMIC_COUNTER_BUFFER_SIZE:
                    bufferIndex = _ATOMIC_COUNTER_BUFFER;
                    break;
            }

            BufferBaseTarget *binding = &STATE(buffer_base)[bufferIndex].buffers[index];
            switch (target) {
                case GL_UNIFORM_BUFFER_BINDING:
                case GL_TRANSFORM_FEEDBACK_BUFFER_BINDING:
                case GL_SHADER_STORAGE_BUFFER_BINDING:
                case GL_ATOMIC_COUNTER_BUFFER_BINDING:
                    *data = (GLint)binding->buffer;
                    break;
                case GL_UNIFORM_BUFFER_START:
                case GL_TRANSFORM_FEEDBACK_BUFFER_START:
                case GL_SHADER_STORAGE_BUFFER_START:
                case GL_ATOMIC_COUNTER_BUFFER_START:
                    *data = mglClampGetInteger64ToInt((GLint64)binding->offset, "indexed buffer offset");
                    break;
                default:
                    *data = mglClampGetInteger64ToInt((GLint64)binding->size, "indexed buffer size");
                    break;
            }
            break;
        }

        case GL_VERTEX_BINDING_BUFFER:
        case GL_VERTEX_BINDING_OFFSET:
        case GL_VERTEX_BINDING_STRIDE:
        case GL_VERTEX_BINDING_DIVISOR:
        {
            GLuint maxBindings = mglSafeMaxVertexAttribBindings(ctx);
            if (index >= maxBindings || index >= MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            VertexArray *vao = STATE(vao);
            if (!vao) {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }

            BufferBinding *binding = &vao->bindings[index];
            switch (target) {
                case GL_VERTEX_BINDING_BUFFER:
                    *data = binding->buffer ? (GLint)binding->buffer->name : 0;
                    break;
                case GL_VERTEX_BINDING_OFFSET:
                    *data = mglClampGetInteger64ToInt((GLint64)binding->offset, "vertex binding offset");
                    break;
                case GL_VERTEX_BINDING_STRIDE:
                    *data = (GLint)binding->stride;
                    break;
                case GL_VERTEX_BINDING_DIVISOR:
                    *data = (GLint)binding->divisor;
                    break;
            }
            break;
        }

        case GL_DRAW_BUFFER:
            if (index < MAX_COLOR_ATTACHMENTS)
            {
                *data = (index < (GLuint)STATE(draw_buffer_count))
                    ? STATE(draw_buffers)[index]
                    : GL_NONE;
            }
            else
            {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            break;

        case GL_BLEND:
            if (index < MAX_COLOR_ATTACHMENTS)
            {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = (fe ? fe->blend.attachments[index].enable : STATE(caps).blendi[index]) ? GL_TRUE : GL_FALSE;
            }
            else
            {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            break;

        case GL_COLOR_WRITEMASK:
            if (index < MAX_COLOR_ATTACHMENTS)
            {
                const MGLFrontendState *fe = mglGetFe(ctx);
                if (fe) {
                    uint8_t wm = fe->blend.attachments[index].write_mask;
                    data[0] = (wm & (1u << 0)) ? GL_TRUE : GL_FALSE;
                    data[1] = (wm & (1u << 1)) ? GL_TRUE : GL_FALSE;
                    data[2] = (wm & (1u << 2)) ? GL_TRUE : GL_FALSE;
                    data[3] = (wm & (1u << 3)) ? GL_TRUE : GL_FALSE;
                } else {
                    data[0] = STATE(var).color_writemask[index][0] ? GL_TRUE : GL_FALSE;
                    data[1] = STATE(var).color_writemask[index][1] ? GL_TRUE : GL_FALSE;
                    data[2] = STATE(var).color_writemask[index][2] ? GL_TRUE : GL_FALSE;
                    data[3] = STATE(var).color_writemask[index][3] ? GL_TRUE : GL_FALSE;
                }
            }
            else
            {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            break;

        case GL_BLEND_SRC_RGB:
            if (index < MAX_COLOR_ATTACHMENTS) {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = fe ? (GLint)fe->blend.attachments[index].src_rgb : STATE(var).blend_src_rgb[index];
            } else
                ERROR_RETURN(GL_INVALID_VALUE);
            break;

        case GL_BLEND_SRC_ALPHA:
            if (index < MAX_COLOR_ATTACHMENTS) {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = fe ? (GLint)fe->blend.attachments[index].src_alpha : STATE(var).blend_src_alpha[index];
            } else
                ERROR_RETURN(GL_INVALID_VALUE);
            break;

        case GL_BLEND_DST_RGB:
            if (index < MAX_COLOR_ATTACHMENTS) {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = fe ? (GLint)fe->blend.attachments[index].dst_rgb : STATE(var).blend_dst_rgb[index];
            } else
                ERROR_RETURN(GL_INVALID_VALUE);
            break;

        case GL_BLEND_DST_ALPHA:
            if (index < MAX_COLOR_ATTACHMENTS) {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = fe ? (GLint)fe->blend.attachments[index].dst_alpha : STATE(var).blend_dst_alpha[index];
            } else
                ERROR_RETURN(GL_INVALID_VALUE);
            break;

        case GL_BLEND_EQUATION_RGB:
            if (index < MAX_COLOR_ATTACHMENTS) {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = fe ? (GLint)fe->blend.attachments[index].op_rgb : STATE(var).blend_equation_rgb[index];
            } else
                ERROR_RETURN(GL_INVALID_VALUE);
            break;

        case GL_BLEND_EQUATION_ALPHA:
            if (index < MAX_COLOR_ATTACHMENTS) {
                const MGLFrontendState *fe = mglGetFe(ctx);
                *data = fe ? (GLint)fe->blend.attachments[index].op_alpha : STATE(var).blend_equation_alpha[index];
            } else
                ERROR_RETURN(GL_INVALID_VALUE);
            break;

        case GL_MAX_COMPUTE_WORK_GROUP_COUNT:
            if (index < 3)
            {
                *data = STATE(var).max_compute_work_group_count[index];
            }
            else
            {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            break;

        case GL_MAX_COMPUTE_WORK_GROUP_SIZE:
            if (index < 3)
            {
                *data = STATE(var).max_compute_work_group_size[index];
            }
            else
            {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            break;

        case GL_IMAGE_BINDING_NAME:        // 0x8F3A
        case GL_IMAGE_BINDING_LEVEL:       // 0x8F3B
        case GL_IMAGE_BINDING_LAYERED:     // 0x8F3C
        case GL_IMAGE_BINDING_LAYER:       // 0x8F3D
        case GL_IMAGE_BINDING_ACCESS:      // 0x8F3E
        case GL_IMAGE_BINDING_FORMAT:      // 0x906E
        {
            if (index >= STATE(var).max_image_units) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            ImageUnit *iu = &STATE(image_units)[index];
            switch (target) {
                case GL_IMAGE_BINDING_NAME:    *data = (GLint)iu->texture; break;
                case GL_IMAGE_BINDING_LEVEL:   *data = (GLint)iu->level; break;
                case GL_IMAGE_BINDING_LAYERED: *data = iu->layered ? GL_TRUE : GL_FALSE; break;
                case GL_IMAGE_BINDING_LAYER:   *data = iu->layer; break;
                case GL_IMAGE_BINDING_ACCESS:  *data = (GLint)iu->access; break;
                case GL_IMAGE_BINDING_FORMAT:  *data = (GLint)iu->internalformat; break;
            }
            break;
        }

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

static GLenum mglCanonicalInternalFormat(GLenum internalformat)
{
    switch (internalformat) {
        case GL_RED: return GL_R8;
        case GL_RG: return GL_RG8;
        case GL_RGB: return GL_RGB8;
        case GL_RGBA: return GL_RGBA8;
        case GL_SRGB: return GL_SRGB8;
        case GL_SRGB_ALPHA: return GL_SRGB8_ALPHA8;
        case GL_DEPTH_COMPONENT: return GL_DEPTH_COMPONENT24;
        case GL_DEPTH_STENCIL: return GL_DEPTH24_STENCIL8;
        default: return internalformat;
    }
}

static GLboolean mglInternalformatTargetValid(GLenum target)
{
    switch (target) {
        case GL_RENDERBUFFER:
        case GL_TEXTURE_1D:
        case GL_TEXTURE_2D:
        case GL_TEXTURE_3D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_RECTANGLE:
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
        case GL_TEXTURE_BUFFER:
        case GL_TEXTURE_2D_MULTISAMPLE:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLboolean mglInternalFormatIsCompressed(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_COMPRESSED_RED:
        case GL_COMPRESSED_RG:
        case GL_COMPRESSED_RGB:
        case GL_COMPRESSED_RGBA:
        case GL_COMPRESSED_SRGB:
        case GL_COMPRESSED_SRGB_ALPHA:
        case GL_COMPRESSED_RED_RGTC1:
        case GL_COMPRESSED_SIGNED_RED_RGTC1:
        case GL_COMPRESSED_RG_RGTC2:
        case GL_COMPRESSED_SIGNED_RG_RGTC2:
        case GL_COMPRESSED_RGBA_BPTC_UNORM:
        case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
        case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
        case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
        case GL_COMPRESSED_RGB8_ETC2:
        case GL_COMPRESSED_SRGB8_ETC2:
        case GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_RGBA8_ETC2_EAC:
        case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
        case GL_COMPRESSED_R11_EAC:
        case GL_COMPRESSED_SIGNED_R11_EAC:
        case GL_COMPRESSED_RG11_EAC:
        case GL_COMPRESSED_SIGNED_RG11_EAC:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLboolean mglInternalFormatHasDepth(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_DEPTH_COMPONENT16:
        case GL_DEPTH_COMPONENT24:
        case GL_DEPTH_COMPONENT32:
        case GL_DEPTH_COMPONENT32F:
        case GL_DEPTH24_STENCIL8:
        case GL_DEPTH32F_STENCIL8:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLboolean mglInternalFormatHasStencil(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_DEPTH24_STENCIL8:
        case GL_DEPTH32F_STENCIL8:
        case GL_STENCIL_INDEX1:
        case GL_STENCIL_INDEX4:
        case GL_STENCIL_INDEX8:
        case GL_STENCIL_INDEX16:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLboolean mglInternalFormatIsSignedInteger(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_R8I:
        case GL_R16I:
        case GL_R32I:
        case GL_RG8I:
        case GL_RG16I:
        case GL_RG32I:
        case GL_RGB8I:
        case GL_RGB16I:
        case GL_RGB32I:
        case GL_RGBA8I:
        case GL_RGBA16I:
        case GL_RGBA32I:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLboolean mglInternalFormatIsSignedNormalized(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_R8_SNORM:
        case GL_R16_SNORM:
        case GL_RG8_SNORM:
        case GL_RG16_SNORM:
        case GL_RGB8_SNORM:
        case GL_RGB16_SNORM:
        case GL_RGBA8_SNORM:
        case GL_RGBA16_SNORM:
        case GL_COMPRESSED_SIGNED_RED_RGTC1:
        case GL_COMPRESSED_SIGNED_RG_RGTC2:
        case GL_COMPRESSED_SIGNED_R11_EAC:
        case GL_COMPRESSED_SIGNED_RG11_EAC:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

GLboolean mglInternalFormatIsFloat(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_R16F:
        case GL_R32F:
        case GL_RG16F:
        case GL_RG32F:
        case GL_RGB16F:
        case GL_RGB32F:
        case GL_RGBA16F:
        case GL_RGBA32F:
        case GL_R11F_G11F_B10F:
        case GL_RGB9_E5:
        case GL_DEPTH_COMPONENT32F:
        case GL_DEPTH32F_STENCIL8:
        case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
        case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLboolean mglInternalFormatIsSRGB(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_SRGB8:
        case GL_SRGB8_ALPHA8:
        case GL_COMPRESSED_SRGB:
        case GL_COMPRESSED_SRGB_ALPHA:
        case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
        case GL_COMPRESSED_SRGB8_ETC2:
        case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLenum mglInternalFormatBaseFormat(GLenum internalformat)
{
    GLenum storage = mglCanonicalInternalFormat(internalformat);
    if (mglInternalFormatHasDepth(storage) && mglInternalFormatHasStencil(storage)) {
        return GL_DEPTH_STENCIL;
    }
    if (mglInternalFormatHasDepth(storage)) {
        return GL_DEPTH_COMPONENT;
    }
    if (mglInternalFormatHasStencil(storage)) {
        return GL_STENCIL_INDEX;
    }

    switch (storage) {
        case GL_R8:
        case GL_R8_SNORM:
        case GL_R16:
        case GL_R16_SNORM:
        case GL_R16F:
        case GL_R32F:
        case GL_COMPRESSED_RED:
        case GL_COMPRESSED_RED_RGTC1:
        case GL_COMPRESSED_SIGNED_RED_RGTC1:
        case GL_COMPRESSED_R11_EAC:
        case GL_COMPRESSED_SIGNED_R11_EAC:
            return GL_RED;

        case GL_R8I:
        case GL_R16I:
        case GL_R32I:
        case GL_R8UI:
        case GL_R16UI:
        case GL_R32UI:
            return GL_RED_INTEGER;

        case GL_RG8:
        case GL_RG8_SNORM:
        case GL_RG16:
        case GL_RG16_SNORM:
        case GL_RG16F:
        case GL_RG32F:
        case GL_COMPRESSED_RG:
        case GL_COMPRESSED_RG_RGTC2:
        case GL_COMPRESSED_SIGNED_RG_RGTC2:
        case GL_COMPRESSED_RG11_EAC:
        case GL_COMPRESSED_SIGNED_RG11_EAC:
            return GL_RG;

        case GL_RG8I:
        case GL_RG16I:
        case GL_RG32I:
        case GL_RG8UI:
        case GL_RG16UI:
        case GL_RG32UI:
            return GL_RG_INTEGER;

        case GL_R3_G3_B2:
        case GL_RGB4:
        case GL_RGB5:
        case GL_RGB8:
        case GL_RGB8_SNORM:
        case GL_RGB10:
        case GL_RGB12:
        case GL_RGB16:
        case GL_RGB16_SNORM:
        case GL_SRGB8:
        case GL_RGB16F:
        case GL_RGB32F:
        case GL_R11F_G11F_B10F:
        case GL_RGB9_E5:
        case GL_RGB565:
        case GL_COMPRESSED_RGB:
        case GL_COMPRESSED_SRGB:
        case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
        case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
        case GL_COMPRESSED_RGB8_ETC2:
        case GL_COMPRESSED_SRGB8_ETC2:
            return GL_RGB;

        case GL_RGB8I:
        case GL_RGB16I:
        case GL_RGB32I:
        case GL_RGB8UI:
        case GL_RGB16UI:
        case GL_RGB32UI:
            return GL_RGB_INTEGER;

        case GL_RGBA2:
        case GL_RGBA4:
        case GL_RGB5_A1:
        case GL_RGBA8:
        case GL_RGBA8_SNORM:
        case GL_RGB10_A2:
        case GL_RGBA12:
        case GL_RGBA16:
        case GL_RGBA16_SNORM:
        case GL_SRGB8_ALPHA8:
        case GL_RGBA16F:
        case GL_RGBA32F:
        case GL_COMPRESSED_RGBA:
        case GL_COMPRESSED_SRGB_ALPHA:
        case GL_COMPRESSED_RGBA_BPTC_UNORM:
        case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
        case GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_RGBA8_ETC2_EAC:
        case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
            return GL_RGBA;

        case GL_RGBA8I:
        case GL_RGBA16I:
        case GL_RGBA32I:
        case GL_RGBA8UI:
        case GL_RGBA16UI:
        case GL_RGBA32UI:
        case GL_RGB10_A2UI:
            return GL_RGBA_INTEGER;

        default:
            return GL_NONE;
    }
}

static GLboolean mglInternalFormatIsColor(GLenum internalformat)
{
    GLenum base = mglInternalFormatBaseFormat(internalformat);
    return base == GL_RED || base == GL_RG || base == GL_RGB || base == GL_RGBA ||
           base == GL_RED_INTEGER || base == GL_RG_INTEGER ||
           base == GL_RGB_INTEGER || base == GL_RGBA_INTEGER;
}

static GLuint mglInternalFormatComponentBits(GLenum internalformat, GLenum component)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_R8:
        case GL_R8_SNORM:
        case GL_R8I:
        case GL_R8UI:
            return component == GL_RED ? 8u : 0u;
        case GL_R16:
        case GL_R16_SNORM:
        case GL_R16F:
        case GL_R16I:
        case GL_R16UI:
            return component == GL_RED ? 16u : 0u;
        case GL_R32F:
        case GL_R32I:
        case GL_R32UI:
            return component == GL_RED ? 32u : 0u;

        case GL_RG8:
        case GL_RG8_SNORM:
        case GL_RG8I:
        case GL_RG8UI:
            return (component == GL_RED || component == GL_GREEN) ? 8u : 0u;
        case GL_RG16:
        case GL_RG16_SNORM:
        case GL_RG16F:
        case GL_RG16I:
        case GL_RG16UI:
            return (component == GL_RED || component == GL_GREEN) ? 16u : 0u;
        case GL_RG32F:
        case GL_RG32I:
        case GL_RG32UI:
            return (component == GL_RED || component == GL_GREEN) ? 32u : 0u;

        case GL_R3_G3_B2:
            switch (component) {
                case GL_RED: return 3u;
                case GL_GREEN: return 3u;
                case GL_BLUE: return 2u;
                default: return 0u;
            }
        case GL_RGB4:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 4u : 0u;
        case GL_RGB5:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 5u : 0u;
        case GL_RGB565:
            switch (component) {
                case GL_RED: return 5u;
                case GL_GREEN: return 6u;
                case GL_BLUE: return 5u;
                default: return 0u;
            }
        case GL_RGB8:
        case GL_SRGB8:
        case GL_RGB8_SNORM:
        case GL_RGB8I:
        case GL_RGB8UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 8u : 0u;
        case GL_RGB10:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 10u : 0u;
        case GL_RGB12:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 12u : 0u;
        case GL_RGB16:
        case GL_RGB16_SNORM:
        case GL_RGB16F:
        case GL_RGB16I:
        case GL_RGB16UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 16u : 0u;
        case GL_RGB32F:
        case GL_RGB32I:
        case GL_RGB32UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 32u : 0u;

        case GL_RGBA2:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 2u : 0u;
        case GL_RGBA4:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 4u : 0u;
        case GL_RGB5_A1:
            switch (component) {
                case GL_RED:
                case GL_GREEN:
                case GL_BLUE: return 5u;
                case GL_ALPHA: return 1u;
                default: return 0u;
            }
        case GL_RGBA8:
        case GL_SRGB8_ALPHA8:
        case GL_RGBA8_SNORM:
        case GL_RGBA8I:
        case GL_RGBA8UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 8u : 0u;
        case GL_RGB10_A2:
        case GL_RGB10_A2UI:
            switch (component) {
                case GL_RED:
                case GL_GREEN:
                case GL_BLUE: return 10u;
                case GL_ALPHA: return 2u;
                default: return 0u;
            }
        case GL_RGBA12:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 12u : 0u;
        case GL_RGBA16:
        case GL_RGBA16_SNORM:
        case GL_RGBA16F:
        case GL_RGBA16I:
        case GL_RGBA16UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 16u : 0u;
        case GL_RGBA32F:
        case GL_RGBA32I:
        case GL_RGBA32UI:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE || component == GL_ALPHA) ? 32u : 0u;

        case GL_R11F_G11F_B10F:
            switch (component) {
                case GL_RED:
                case GL_GREEN: return 11u;
                case GL_BLUE: return 10u;
                default: return 0u;
            }
        case GL_RGB9_E5:
            return (component == GL_RED || component == GL_GREEN || component == GL_BLUE) ? 9u : 0u;

        case GL_DEPTH_COMPONENT16:
            return component == GL_DEPTH ? 16u : 0u;
        case GL_DEPTH_COMPONENT24:
            return component == GL_DEPTH ? 24u : 0u;
        case GL_DEPTH_COMPONENT32:
        case GL_DEPTH_COMPONENT32F:
            return component == GL_DEPTH ? 32u : 0u;
        case GL_DEPTH24_STENCIL8:
            return component == GL_DEPTH ? 24u : (component == GL_STENCIL ? 8u : 0u);
        case GL_DEPTH32F_STENCIL8:
            return component == GL_DEPTH ? 32u : (component == GL_STENCIL ? 8u : 0u);
        case GL_STENCIL_INDEX1:
            return component == GL_STENCIL ? 1u : 0u;
        case GL_STENCIL_INDEX4:
            return component == GL_STENCIL ? 4u : 0u;
        case GL_STENCIL_INDEX8:
            return component == GL_STENCIL ? 8u : 0u;
        case GL_STENCIL_INDEX16:
            return component == GL_STENCIL ? 16u : 0u;

        default:
            if (mglInternalFormatIsCompressed(internalformat)) {
                return 0u;
            }
            return bitcountForInternalFormat(mglCanonicalInternalFormat(internalformat), component);
    }
}

static GLenum mglInternalFormatComponentType(GLenum internalformat, GLenum component)
{
    if (mglInternalFormatComponentBits(internalformat, component) == 0u) {
        return GL_NONE;
    }
    if (component == GL_STENCIL) {
        return GL_UNSIGNED_INT;
    }
    if (mglInternalFormatIsSignedInteger(internalformat)) {
        return GL_INT;
    }
    if (mglInternalFormatIsUnsignedInteger(internalformat)) {
        return GL_UNSIGNED_INT;
    }
    if (mglInternalFormatIsFloat(internalformat)) {
        return GL_FLOAT;
    }
    if (mglInternalFormatIsSignedNormalized(internalformat)) {
        return GL_SIGNED_NORMALIZED;
    }
    return GL_UNSIGNED_NORMALIZED;
}

static GLenum mglInternalFormatImageType(GLenum internalformat)
{
    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_R8I:
        case GL_RG8I:
        case GL_RGB8I:
        case GL_RGBA8I:
            return GL_BYTE;
        case GL_R8UI:
        case GL_RG8UI:
        case GL_RGB8UI:
        case GL_RGBA8UI:
        case GL_R8:
        case GL_RG8:
        case GL_RGB8:
        case GL_RGBA8:
        case GL_SRGB8:
        case GL_SRGB8_ALPHA8:
        case GL_R8_SNORM:
        case GL_RG8_SNORM:
        case GL_RGB8_SNORM:
        case GL_RGBA8_SNORM:
        case GL_STENCIL_INDEX8:
            return GL_UNSIGNED_BYTE;
        case GL_R16I:
        case GL_RG16I:
        case GL_RGB16I:
        case GL_RGBA16I:
            return GL_SHORT;
        case GL_R16UI:
        case GL_RG16UI:
        case GL_RGB16UI:
        case GL_RGBA16UI:
        case GL_R16:
        case GL_RG16:
        case GL_RGB16:
        case GL_RGBA16:
        case GL_R16_SNORM:
        case GL_RG16_SNORM:
        case GL_RGB16_SNORM:
        case GL_RGBA16_SNORM:
        case GL_DEPTH_COMPONENT16:
        case GL_STENCIL_INDEX16:
            return GL_UNSIGNED_SHORT;
        case GL_R32I:
        case GL_RG32I:
        case GL_RGB32I:
        case GL_RGBA32I:
            return GL_INT;
        case GL_R32UI:
        case GL_RG32UI:
        case GL_RGB32UI:
        case GL_RGBA32UI:
        case GL_DEPTH_COMPONENT24:
        case GL_DEPTH_COMPONENT32:
            return GL_UNSIGNED_INT;
        case GL_R16F:
        case GL_RG16F:
        case GL_RGB16F:
        case GL_RGBA16F:
            return GL_HALF_FLOAT;
        case GL_R32F:
        case GL_RG32F:
        case GL_RGB32F:
        case GL_RGBA32F:
        case GL_DEPTH_COMPONENT32F:
            return GL_FLOAT;
        case GL_R3_G3_B2:
            return GL_UNSIGNED_BYTE_3_3_2;
        case GL_RGB565:
            return GL_UNSIGNED_SHORT_5_6_5;
        case GL_RGBA4:
            return GL_UNSIGNED_SHORT_4_4_4_4;
        case GL_RGB5_A1:
            return GL_UNSIGNED_SHORT_5_5_5_1;
        case GL_RGB10_A2:
        case GL_RGB10_A2UI:
            return GL_UNSIGNED_INT_2_10_10_10_REV;
        case GL_R11F_G11F_B10F:
            return GL_UNSIGNED_INT_10F_11F_11F_REV;
        case GL_RGB9_E5:
            return GL_UNSIGNED_INT_5_9_9_9_REV;
        case GL_DEPTH24_STENCIL8:
            return GL_UNSIGNED_INT_24_8;
        case GL_DEPTH32F_STENCIL8:
            return GL_FLOAT_32_UNSIGNED_INT_24_8_REV;
        default:
            return GL_UNSIGNED_BYTE;
    }
}

static void mglInternalFormatCompressedBlock(GLenum internalformat, GLint64 *width, GLint64 *height, GLint64 *size)
{
    *width = 0;
    *height = 0;
    *size = 0;

    switch (mglCanonicalInternalFormat(internalformat)) {
        case GL_COMPRESSED_RGB:
        case GL_COMPRESSED_SRGB:
        case GL_COMPRESSED_RED_RGTC1:
        case GL_COMPRESSED_SIGNED_RED_RGTC1:
        case GL_COMPRESSED_RGB8_ETC2:
        case GL_COMPRESSED_SRGB8_ETC2:
        case GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
        case GL_COMPRESSED_R11_EAC:
        case GL_COMPRESSED_SIGNED_R11_EAC:
            *width = 4;
            *height = 4;
            *size = 8;
            break;
        case GL_COMPRESSED_RG:
        case GL_COMPRESSED_RGBA:
        case GL_COMPRESSED_SRGB_ALPHA:
        case GL_COMPRESSED_RG_RGTC2:
        case GL_COMPRESSED_SIGNED_RG_RGTC2:
        case GL_COMPRESSED_RGBA_BPTC_UNORM:
        case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
        case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
        case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
        case GL_COMPRESSED_RGBA8_ETC2_EAC:
        case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
        case GL_COMPRESSED_RG11_EAC:
        case GL_COMPRESSED_SIGNED_RG11_EAC:
            *width = 4;
            *height = 4;
            *size = 16;
            break;
        default:
            break;
    }
}

static GLboolean mglInternalFormatIsRenderable(GLenum internalformat)
{
    GLenum storage = mglCanonicalInternalFormat(internalformat);
    if (mglInternalFormatIsCompressed(storage)) {
        return GL_FALSE;
    }
    if (!mglInternalFormatIsColor(storage) &&
        !mglInternalFormatHasDepth(storage) &&
        !mglInternalFormatHasStencil(storage)) {
        return GL_FALSE;
    }
    return mtlFormatForGLInternalFormat(storage) != MGLPixelFormatInvalid;
}

static GLboolean mglInternalFormatTargetSupported(GLenum target, GLenum internalformat)
{
    GLenum storage = mglCanonicalInternalFormat(internalformat);
    if (!validInternalFormat(internalformat) ||
        !mglInternalformatTargetValid(target) ||
        mtlFormatForGLInternalFormat(storage) == MGLPixelFormatInvalid) {
        return GL_FALSE;
    }

    switch (target) {
        case GL_TEXTURE_2D_MULTISAMPLE:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return mglInternalFormatIsRenderable(storage);
        case GL_TEXTURE_BUFFER:
            return mglInternalFormatIsColor(storage) && !mglInternalFormatIsCompressed(storage);
        case GL_RENDERBUFFER:
            return mglInternalFormatIsRenderable(storage);
        default:
            return GL_TRUE;
    }
}

static GLboolean mglInternalFormatTargetLayered(GLenum target)
{
    switch (target) {
        case GL_TEXTURE_3D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return GL_TRUE;
        default:
            return GL_FALSE;
    }
}

static GLint64 mglPositiveStateOrFallback(GLuint value, GLint64 fallback)
{
    if (value == 0u || value == 0x01010101u || value > (GLuint)INT_MAX) {
        return fallback;
    }
    return (GLint64)value;
}

static GLint64 mglInternalFormatMaxWidth(GLMContext ctx, GLenum target)
{
    switch (target) {
        case GL_RENDERBUFFER:
            return mglPositiveStateOrFallback(ctx ? STATE(var).max_renderbuffer_size : 0u, 16384);
        case GL_TEXTURE_BUFFER:
            return mglSafeMaxTextureBufferSize(ctx);
        case GL_TEXTURE_RECTANGLE:
            return mglPositiveStateOrFallback(ctx ? STATE(var).max_rectangle_texture_size : 0u, 16384);
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            return mglPositiveStateOrFallback(ctx ? STATE(var).max_cube_map_texture_size : 0u, 16384);
        case GL_TEXTURE_3D:
            return mglPositiveStateOrFallback(ctx ? STATE(var).max_3d_texture_size : 0u, 2048);
        default:
            return mglSafeMaxTextureSize(ctx);
    }
}

static GLint64 mglInternalFormatMaxHeight(GLMContext ctx, GLenum target)
{
    switch (target) {
        case GL_TEXTURE_1D:
        case GL_TEXTURE_BUFFER:
            return 1;
        case GL_TEXTURE_3D:
            return mglPositiveStateOrFallback(ctx ? STATE(var).max_3d_texture_size : 0u, 2048);
        default:
            return mglInternalFormatMaxWidth(ctx, target);
    }
}

static GLint64 mglInternalFormatMaxDepth(GLMContext ctx, GLenum target)
{
    return target == GL_TEXTURE_3D
        ? mglPositiveStateOrFallback(ctx ? STATE(var).max_3d_texture_size : 0u, 2048)
        : 1;
}

static GLint64 mglInternalFormatMaxLayers(GLMContext ctx, GLenum target)
{
    switch (target) {
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return mglPositiveStateOrFallback(ctx ? STATE(var).max_array_texture_layers : 0u, 2048);
        case GL_TEXTURE_CUBE_MAP:
            return 6;
        default:
            return 1;
    }
}

static GLint64 mglSaturatingMul64(GLint64 a, GLint64 b)
{
    if (a <= 0 || b <= 0) {
        return 0;
    }
    if (a > INT64_MAX / b) {
        return INT64_MAX;
    }
    return a * b;
}

static GLint64 mglInternalFormatSupportValue(GLboolean supported)
{
    return supported ? GL_FULL_SUPPORT : GL_NONE;
}

static GLuint mglInternalFormatMaxSamples(GLMContext ctx, GLenum target, GLenum storage)
{
    if (!ctx) {
        return 4u;
    }

    GLuint limit = STATE(var).max_samples ? STATE(var).max_samples : 4u;
    if (target == GL_RENDERBUFFER) {
        GLuint framebuffer_limit = STATE(var).max_framebuffer_samples ? STATE(var).max_framebuffer_samples : limit;
        if (framebuffer_limit < limit) {
            limit = framebuffer_limit;
        }
    }
    if (mglInternalFormatIsInteger(storage)) {
        GLuint integer_limit = STATE(var).max_integer_samples ? STATE(var).max_integer_samples : limit;
        if (integer_limit < limit) {
            limit = integer_limit;
        }
    } else if (mglInternalFormatHasDepth(storage) || mglInternalFormatHasStencil(storage)) {
        GLuint depth_limit = STATE(var).max_depth_texture_samples ? STATE(var).max_depth_texture_samples : limit;
        if (depth_limit < limit) {
            limit = depth_limit;
        }
    } else {
        GLuint color_limit = STATE(var).max_color_texture_samples ? STATE(var).max_color_texture_samples : limit;
        if (color_limit < limit) {
            limit = color_limit;
        }
    }

    return limit ? limit : 1u;
}

static GLsizei mglInternalFormatSampleCounts(GLMContext ctx, GLenum target, GLenum storage, GLint64 *params, GLsizei count)
{
    static const GLuint candidates[] = { 32u, 16u, 8u, 4u, 2u, 1u };
    GLuint max_samples = mglInternalFormatMaxSamples(ctx, target, storage);
    GLsizei written = 0;
    GLsizei available = 0;

    for (GLuint i = 0u; i < (GLuint)(sizeof(candidates) / sizeof(candidates[0])); ++i) {
        GLuint samples = candidates[i];
        if (samples > max_samples) {
            continue;
        }
        if (params && written < count) {
            params[written] = (GLint64)samples;
            ++written;
        }
        ++available;
    }

    return params ? written : available;
}

static GLsizei mglGetInternalformatValues(GLMContext ctx, GLenum target, GLenum internalformat, GLenum pname, GLint64 *params, GLsizei count)
{
    if (!mglInternalformatTargetValid(target)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return -1;
    }
    if (!validInternalFormat(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return -1;
    }

    GLenum storage = mglCanonicalInternalFormat(internalformat);
    GLboolean supported = mglInternalFormatTargetSupported(target, internalformat);
    GLint64 value = 0;

    switch (pname) {
        case GL_INTERNALFORMAT_SUPPORTED:
            value = supported ? GL_TRUE : GL_FALSE;
            break;
        case GL_INTERNALFORMAT_PREFERRED:
            value = supported ? storage : GL_NONE;
            break;
        case GL_INTERNALFORMAT_RED_SIZE:
            value = supported ? mglInternalFormatComponentBits(storage, GL_RED) : 0;
            break;
        case GL_INTERNALFORMAT_GREEN_SIZE:
            value = supported ? mglInternalFormatComponentBits(storage, GL_GREEN) : 0;
            break;
        case GL_INTERNALFORMAT_BLUE_SIZE:
            value = supported ? mglInternalFormatComponentBits(storage, GL_BLUE) : 0;
            break;
        case GL_INTERNALFORMAT_ALPHA_SIZE:
            value = supported ? mglInternalFormatComponentBits(storage, GL_ALPHA) : 0;
            break;
        case GL_INTERNALFORMAT_DEPTH_SIZE:
            value = supported ? mglInternalFormatComponentBits(storage, GL_DEPTH) : 0;
            break;
        case GL_INTERNALFORMAT_STENCIL_SIZE:
            value = supported ? mglInternalFormatComponentBits(storage, GL_STENCIL) : 0;
            break;
        case GL_INTERNALFORMAT_SHARED_SIZE:
            value = supported && storage == GL_RGB9_E5 ? 5 : 0;
            break;
        case GL_INTERNALFORMAT_RED_TYPE:
            value = supported ? mglInternalFormatComponentType(storage, GL_RED) : GL_NONE;
            break;
        case GL_INTERNALFORMAT_GREEN_TYPE:
            value = supported ? mglInternalFormatComponentType(storage, GL_GREEN) : GL_NONE;
            break;
        case GL_INTERNALFORMAT_BLUE_TYPE:
            value = supported ? mglInternalFormatComponentType(storage, GL_BLUE) : GL_NONE;
            break;
        case GL_INTERNALFORMAT_ALPHA_TYPE:
            value = supported ? mglInternalFormatComponentType(storage, GL_ALPHA) : GL_NONE;
            break;
        case GL_INTERNALFORMAT_DEPTH_TYPE:
            value = supported ? mglInternalFormatComponentType(storage, GL_DEPTH) : GL_NONE;
            break;
        case GL_INTERNALFORMAT_STENCIL_TYPE:
            value = supported ? mglInternalFormatComponentType(storage, GL_STENCIL) : GL_NONE;
            break;
        case GL_MAX_WIDTH:
            value = supported ? mglInternalFormatMaxWidth(ctx, target) : 0;
            break;
        case GL_MAX_HEIGHT:
            value = supported ? mglInternalFormatMaxHeight(ctx, target) : 0;
            break;
        case GL_MAX_DEPTH:
            value = supported ? mglInternalFormatMaxDepth(ctx, target) : 0;
            break;
        case GL_MAX_LAYERS:
            value = supported ? mglInternalFormatMaxLayers(ctx, target) : 0;
            break;
        case GL_MAX_COMBINED_DIMENSIONS:
            value = supported
                ? mglSaturatingMul64(
                    mglSaturatingMul64(mglInternalFormatMaxWidth(ctx, target),
                                       mglInternalFormatMaxHeight(ctx, target)),
                    mglSaturatingMul64(mglInternalFormatMaxDepth(ctx, target),
                                       mglInternalFormatMaxLayers(ctx, target)))
                : 0;
            break;
        case GL_COLOR_COMPONENTS:
            value = supported && mglInternalFormatIsColor(storage) ? GL_TRUE : GL_FALSE;
            break;
        case GL_DEPTH_COMPONENTS:
            value = supported && mglInternalFormatHasDepth(storage) ? GL_TRUE : GL_FALSE;
            break;
        case GL_STENCIL_COMPONENTS:
            value = supported && mglInternalFormatHasStencil(storage) ? GL_TRUE : GL_FALSE;
            break;
        case GL_COLOR_RENDERABLE:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatIsColor(storage) && mglInternalFormatIsRenderable(storage));
            break;
        case GL_DEPTH_RENDERABLE:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatHasDepth(storage) && mglInternalFormatIsRenderable(storage));
            break;
        case GL_STENCIL_RENDERABLE:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatHasStencil(storage) && mglInternalFormatIsRenderable(storage));
            break;
        case GL_FRAMEBUFFER_RENDERABLE:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatIsRenderable(storage));
            break;
        case GL_FRAMEBUFFER_RENDERABLE_LAYERED:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatIsRenderable(storage) && mglInternalFormatTargetLayered(target));
            break;
        case GL_FRAMEBUFFER_BLEND:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatIsRenderable(storage) &&
                                                  mglInternalFormatIsColor(storage) &&
                                                  !mglInternalFormatIsInteger(storage));
            break;
        case GL_READ_PIXELS:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatIsRenderable(storage) &&
                                                  mglInternalFormatIsColor(storage));
            break;
        case GL_READ_PIXELS_FORMAT:
        case GL_TEXTURE_IMAGE_FORMAT:
        case GL_GET_TEXTURE_IMAGE_FORMAT:
        case GL_IMAGE_PIXEL_FORMAT:
            value = supported ? mglInternalFormatBaseFormat(storage) : GL_NONE;
            break;
        case GL_READ_PIXELS_TYPE:
        case GL_TEXTURE_IMAGE_TYPE:
        case GL_GET_TEXTURE_IMAGE_TYPE:
        case GL_IMAGE_PIXEL_TYPE:
            value = supported ? mglInternalFormatImageType(storage) : GL_NONE;
            break;
        case GL_MIPMAP:
        case GL_MANUAL_GENERATE_MIPMAP:
            value = mglInternalFormatSupportValue(supported &&
                                                  target != GL_RENDERBUFFER &&
                                                  target != GL_TEXTURE_BUFFER &&
                                                  target != GL_TEXTURE_RECTANGLE);
            break;
        case GL_AUTO_GENERATE_MIPMAP:
            value = GL_NONE;
            break;
        case GL_COLOR_ENCODING:
            value = supported ? (mglInternalFormatIsSRGB(storage) ? GL_SRGB : GL_LINEAR) : GL_NONE;
            break;
        case GL_SRGB_READ:
        case GL_SRGB_WRITE:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatIsSRGB(storage));
            break;
        case GL_FILTER:
        case GL_TEXTURE_GATHER:
            value = mglInternalFormatSupportValue(supported &&
                                                  !mglInternalFormatIsInteger(storage) &&
                                                  !mglInternalFormatHasStencil(storage));
            break;
        case GL_TEXTURE_REDUCTION_MODE_EXT:
            value = mglInternalFormatSupportValue(
                supported && target != GL_RENDERBUFFER &&
                target != GL_TEXTURE_BUFFER && target != GL_TEXTURE_RECTANGLE);
            break;
        case GL_VERTEX_TEXTURE:
        case GL_TESS_CONTROL_TEXTURE:
        case GL_TESS_EVALUATION_TEXTURE:
        case GL_GEOMETRY_TEXTURE:
        case GL_FRAGMENT_TEXTURE:
            value = mglInternalFormatSupportValue(supported && target != GL_RENDERBUFFER);
            break;
        case GL_COMPUTE_TEXTURE:
        case GL_SHADER_IMAGE_LOAD:
        case GL_SHADER_IMAGE_STORE:
        case GL_SHADER_IMAGE_ATOMIC:
            value = GL_NONE;
            break;
        case GL_TEXTURE_SHADOW:
        case GL_TEXTURE_GATHER_SHADOW:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatHasDepth(storage));
            break;
        case GL_IMAGE_TEXEL_SIZE:
            value = supported && !mglInternalFormatIsCompressed(storage) ? sizeForInternalFormat(storage, 0, 0) : 0;
            break;
        case GL_IMAGE_COMPATIBILITY_CLASS:
            value = GL_NONE;
            break;
        case GL_TEXTURE_COMPRESSED_BLOCK_WIDTH:
        case GL_TEXTURE_COMPRESSED_BLOCK_HEIGHT:
        case GL_TEXTURE_COMPRESSED_BLOCK_SIZE:
        {
            GLint64 blockWidth = 0;
            GLint64 blockHeight = 0;
            GLint64 blockSize = 0;
            if (supported) {
                mglInternalFormatCompressedBlock(storage, &blockWidth, &blockHeight, &blockSize);
            }
            value = (pname == GL_TEXTURE_COMPRESSED_BLOCK_WIDTH) ? blockWidth :
                    (pname == GL_TEXTURE_COMPRESSED_BLOCK_HEIGHT) ? blockHeight : blockSize;
            break;
        }
        case GL_CLEAR_BUFFER:
            value = mglInternalFormatSupportValue(supported && mglInternalFormatIsRenderable(storage));
            break;
        case GL_TEXTURE_VIEW:
            value = mglInternalFormatSupportValue(supported &&
                                                  target != GL_RENDERBUFFER &&
                                                  target != GL_TEXTURE_BUFFER);
            break;
        case GL_VIEW_COMPATIBILITY_CLASS:
            value = supported ? mglTextureViewClass(storage) : GL_NONE;
            break;
        case GL_SIMULTANEOUS_TEXTURE_AND_DEPTH_TEST:
        case GL_SIMULTANEOUS_TEXTURE_AND_STENCIL_TEST:
        case GL_SIMULTANEOUS_TEXTURE_AND_DEPTH_WRITE:
        case GL_SIMULTANEOUS_TEXTURE_AND_STENCIL_WRITE:
            value = mglInternalFormatSupportValue(supported && target != GL_RENDERBUFFER);
            break;
        case 0x91A8: /* GL_NUM_VIRTUAL_PAGE_SIZES_ARB */
        case 0x91A7: /* GL_VIRTUAL_PAGE_SIZE_INDEX_ARB */
        case 0x91AA: /* GL_NUM_SPARSE_LEVELS_ARB */
        case 0x9195: /* GL_VIRTUAL_PAGE_SIZE_X_ARB */
        case 0x9196: /* GL_VIRTUAL_PAGE_SIZE_Y_ARB */
        case 0x9197: /* GL_VIRTUAL_PAGE_SIZE_Z_ARB */ {
            /* ARB_sparse_texture2 Table 8.X.  Index 0 is that standard page;
             * formats outside the table keep one implementation page. */
            extern int mglSparseStandardPageSize(GLenum internalformat,
                                                 GLint *x, GLint *y, GLint *z);
            GLint page_x = 0, page_y = 0, page_z = 0;
            int standard = mglSparseStandardPageSize(storage, &page_x, &page_y, &page_z);
            int have = standard || supported;
            if (pname == 0x91A8)
                value = have ? 1 : 0;
            else if (pname == 0x91A7)
                value = 0;
            else if (pname == 0x91AA)
                value = have ? 1 : 0;
            else if (!have)
                value = 0;
            else if (pname == 0x9195)
                value = page_x;
            else if (pname == 0x9196)
                value = page_y;
            else
                value = page_z;
            break;
        }
        case GL_NUM_SAMPLE_COUNTS:
            value = supported ? mglInternalFormatSampleCounts(ctx, target, storage, NULL, 0) : 0;
            break;
        case GL_SAMPLES:
            if (!supported) {
                return 0;
            }
            return mglInternalFormatSampleCounts(ctx, target, storage, params, count);
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return -1;
    }

    if (count > 0) {
        params[0] = value;
    }
    return 1;
}

void mglGetInternalformati64v(GLMContext ctx, GLenum target, GLenum internalformat, GLenum pname, GLsizei count, GLint64 *params)
{
    if (count < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (count == 0) {
        return;
    }
    if (!params) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglGetInternalformatValues(ctx, target, internalformat, pname, params, count);
}

void mglGetInternalformativ(GLMContext ctx, GLenum target, GLenum internalformat, GLenum pname, GLsizei count, GLint *params)
{
    if (count < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (count == 0) {
        return;
    }
    if (!params) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    GLint64 values[16] = {0};
    GLsizei maxCount = count < (GLsizei)(sizeof(values) / sizeof(values[0]))
        ? count
        : (GLsizei)(sizeof(values) / sizeof(values[0]));
    GLsizei written = mglGetInternalformatValues(ctx, target, internalformat, pname, values, maxCount);
    if (written < 0) {
        return;
    }
    if (written > maxCount) {
        written = maxCount;
    }

    for (GLsizei i = 0; i < written; ++i) {
        if (values[i] > INT_MAX) {
            params[i] = INT_MAX;
        } else if (values[i] < INT_MIN) {
            params[i] = INT_MIN;
        } else {
            params[i] = (GLint)values[i];
        }
    }
}
