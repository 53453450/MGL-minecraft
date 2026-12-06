/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_draw_support.c — bodies of -[MGLRenderer resolveIndirectBufferForDraw:],
 * -currentDrawRasterizationIsEmpty, -applyPolygonOffsetForDrawMode: and
 * -currentDrawModeIsFullyCulled:.
 *
 * Every step was already C (mglRenderRasterizationIsEmpty,
 * mglRenderPolygonOffsetDecision, mglRenderDrawModeFullyCulled,
 * mglRenderBinding*ForOwner, mglRendererProcessBuffer); the Objective-C state
 * they read arrives through the state areas now.  The NSLog diagnostics became
 * fprintf on the same stderr sink with the same fields.
 */

#include "mgl_renderer_backend.h"
#include "mgl_draw_issue.h"
#include "mgl_renderer_attachment.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_draw.h"
#include "mgl_render_api_query.h"
#include "mgl_render_values.h"
#include "mgl_program_reflection.h"
#include "mgl_shader_abi.h"

#include <math.h>
#include "mgl_texture_backend.h"

static int mglDrawSampleShadingRequiresPerSampleMS(GLMContext ctx)
{
    MGLGlMachineState *st;
    Texture *tex;
    GLint samples;
    GLint unique;
    GLfloat minv;

    if (!ctx) {
        return 0;
    }
    st = &ctx->state;
    if (!ctx->caps.sample_shading) {
        return 0;
    }
    minv = st->var.min_sample_shading;
    if (minv <= 0.0f) {
        return 0;
    }
    tex = mglDrawEmulatedMSColor0Texture(ctx);
    if (!tex) {
        return 0;
    }
    samples = tex->samples > 1 ? (GLint)tex->samples : 1;
    if (samples <= 1) {
        return 0;
    }
    unique = (GLint)ceilf(minv * (GLfloat)samples);
    if (unique < 1) {
        unique = 1;
    }
    if (unique > samples) {
        unique = samples;
    }
    return unique > 1;
}

int mglDrawAdvancedBlendEquation(GLMContext ctx)
{
    const MGLGlMachineState *st = ctx ? &ctx->state : NULL;
    /* Draw validation limits an advanced equation to draw buffer 0. */
    if (!st || !ctx->caps.blendi[0] ||
        mglDrawBufferIsNone((uint32_t)mglMetalDrawBufferAt(ctx, 0u))) {
        return -1;
    }
    return mglAdvancedBlendEquationIndex(st->var.blend_equation_rgb[0]);
}

/* Body of the former -[MGLRenderer fragmentNeedsPerSampleMSValuesForContext:].
 * post_depth_coverage needs every plane drawn as well: each plane's
 * gl_SampleMaskIn depends on that plane's own depth/stencil results. */
int mglDrawFragmentNeedsPerSampleMSValues(GLMContext ctx)
{
    Program *fp = mglResolveProgramForStageFromState(ctx, _FRAGMENT_SHADER);
    int shader_ps =
        (fp && (mglRenderFragmentNeedsPerSampleMSValues(fp) ||
                mglProgramStageUsesBuiltin(fp, _FRAGMENT_SHADER,
                                           MGL_AIR_BUILTIN_POST_DEPTH_COVERAGE)))
            ? 1 : 0;
    return shader_ps || mglDrawSampleShadingRequiresPerSampleMS(ctx);
}

int mglDrawShouldOffsetViewportForSampleShading(GLMContext ctx)
{
    Program *fp = mglResolveProgramForStageFromState(ctx, _FRAGMENT_SHADER);

    /* Each plane of a post_depth_coverage draw has to be covered, depth
     * tested and stencil tested at its own sample position. */
    if (fp && mglProgramStageUsesBuiltin(fp, _FRAGMENT_SHADER,
                                         MGL_AIR_BUILTIN_POST_DEPTH_COVERAGE)) {
        return 1;
    }
    if (!mglDrawSampleShadingRequiresPerSampleMS(ctx)) {
        return 0;
    }
    if (fp && mglRenderFragmentNeedsPerSampleMSValues(fp)) {
        return 0;
    }
    return 1;
}

/* Body of the former -[MGLRenderer emulatedMSColor0TextureForContext:].  The
 * attachment texture comes from the C port, so nothing here needs Objective-C. */
Texture *mglDrawEmulatedMSColor0Texture(GLMContext ctx)
{
    if (!ctx) {
        return NULL;
    }
    Framebuffer *fbo = ctx->state.framebuffer;
    if (!fbo || (fbo->color_attachment_bitfield & 1u) == 0u) {
        return NULL;
    }
    return mglDrawEmulatedMSAttachmentTexture(ctx, &fbo->color_attachments[0]);
}

int mglDrawSampleMaskExcludesSamples(GLMContext ctx, GLint samples)
{
    if (!ctx || !ctx->caps.sample_mask ||
        samples < 1 || samples > 32) {
        return 0;
    }
    const GLuint all = samples == 32 ? ~0u : ((1u << samples) - 1u);
    return (ctx->state.var.sample_mask_value & all) != all;
}

Texture *mglDrawEmulatedMSAttachmentTexture(GLMContext ctx, FBOAttachment *att)
{
    if (!ctx || !att) {
        return NULL;
    }
    Texture *tex = mglRendererAttachmentTextureFor(ctx, att);
    if (!tex) {
        return NULL;
    }
    if (!mglRenderIsEmulatedMSPlaneTarget((uint32_t)tex->target,
                                          (int32_t)tex->samples)) {
        return NULL;
    }
    /* Metal backing is created during processGLState; before the first draw
     * mtl_data may still be nil. All MS targets are emulated as array sample
     * planes (a multisample renderbuffer's backing included), so the GL
     * target/samples check is sufficient. */
    if (mglTextureMtl(tex)) {
        MGLRenderTextureInfo info = {0};
        (void)mglRenderGetTextureInfo(mglTextureMtl(tex), &info);
        if (info.texture_type != MGLTextureType2DArray) {
            return NULL;
        }
    }
    return tex;
}
