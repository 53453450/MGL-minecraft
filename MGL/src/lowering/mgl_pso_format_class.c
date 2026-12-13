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
 * mgl_pso_format_class.c — C1 / O3.2 strip from mgl_render.cpp.
 * Format-class PSO builder: topology / tess modes / attachment format-class
 * / blend·stencil·cull maps / scissor·viewport clamps (CTS Batch 4).
 * Pure C; GL enums via glcorearb.h; Metal value ABI via mgl_render_values.h.
 * ObjC RenderPass / PipelineCache stay thin apply ports — do not grow them.
 */

#include "mgl_pso_format_class.h"

#include "mgl_program_reflection.h"
#include "mgl_render_api_texture.h" /* mglRenderPixelFormatIsDepthOrStencil */
#include "mgl_shader_abi.h"        /* MGL_AIR_BUILTIN_* */

#include "glcorearb.h"
#include "mgl_render_values.h"

#include <stdint.h>
#include <string.h>

int mglRenderColorFormatNeedsFallback(uint32_t format) {
    return format == 0u ? 1 : 0;
}

uint32_t mglRenderDefaultColorPixelFormat(void) {
    return 80u; /* BGRA8Unorm */
}

uint32_t mglRenderColorFormatOrBGRA(uint32_t format) {
    return format == 0u ? mglRenderDefaultColorPixelFormat() : format;
}

int mglRenderPixelFormatIsInvalid(uint32_t format) {
    return format == 0u ? 1 : 0;
}

uint32_t mglRenderInvalidPixelFormat(void) {
    return 0u;
}


int mglRenderDrawBufferIsNone(uint32_t draw_buffer) {
    return draw_buffer == GL_NONE ? 1 : 0;
}

int mglRenderColorAttachmentBitSet(uint32_t bitfield, uint32_t index) {
    return ((bitfield >> index) & 1u) != 0u ? 1 : 0;
}

int mglRenderApplyBlendRepair(int valid, uint32_t *value, uint32_t fallback) {
    if (valid || !value) {
        return 0;
    }
    *value = fallback;
    return 1;
}

uint32_t mglRenderColorWriteMaskFromChannels(int use_mask, int r, int g, int b,
                                            int a) {
    if (!use_mask) {
        return MGLColorWriteMaskAll;
    }
    uint32_t mask = MGLColorWriteMaskNone;
    if (r) {
        mask |= MGLColorWriteMaskRed;
    }
    if (g) {
        mask |= MGLColorWriteMaskGreen;
    }
    if (b) {
        mask |= MGLColorWriteMaskBlue;
    }
    if (a) {
        mask |= MGLColorWriteMaskAlpha;
    }
    return mask;
}

int mglRenderBlendFactorFromGL(uint32_t gl_blend, uint32_t *out) {
    uint32_t factor = MGLBlendFactorZero;
    int known = 1;
    switch (gl_blend) {
    case GL_ZERO:
        factor = MGLBlendFactorZero;
        break;
    case GL_ONE:
        factor = MGLBlendFactorOne;
        break;
    case GL_SRC_COLOR:
        factor = MGLBlendFactorSourceColor;
        break;
    case GL_ONE_MINUS_SRC_COLOR:
        factor = MGLBlendFactorOneMinusSourceColor;
        break;
    case GL_DST_COLOR:
        factor = MGLBlendFactorDestinationColor;
        break;
    case GL_ONE_MINUS_DST_COLOR:
        factor = MGLBlendFactorOneMinusDestinationColor;
        break;
    case GL_SRC_ALPHA:
        factor = MGLBlendFactorSourceAlpha;
        break;
    case GL_ONE_MINUS_SRC_ALPHA:
        factor = MGLBlendFactorOneMinusSourceAlpha;
        break;
    case GL_DST_ALPHA:
        factor = MGLBlendFactorDestinationAlpha;
        break;
    case GL_ONE_MINUS_DST_ALPHA:
        factor = MGLBlendFactorOneMinusDestinationAlpha;
        break;
    case GL_CONSTANT_COLOR:
        factor = MGLBlendFactorBlendColor;
        break;
    case GL_ONE_MINUS_CONSTANT_COLOR:
        factor = MGLBlendFactorOneMinusBlendColor;
        break;
    case GL_CONSTANT_ALPHA:
        factor = MGLBlendFactorBlendAlpha;
        break;
    case GL_ONE_MINUS_CONSTANT_ALPHA:
        factor = MGLBlendFactorOneMinusBlendAlpha;
        break;
    case GL_SRC_ALPHA_SATURATE:
        factor = MGLBlendFactorSourceAlphaSaturated;
        break;
    case GL_SRC1_COLOR:
        factor = MGLBlendFactorSource1Color;
        break;
    case GL_ONE_MINUS_SRC1_COLOR:
        factor = MGLBlendFactorOneMinusSource1Color;
        break;
    case GL_SRC1_ALPHA:
        factor = MGLBlendFactorSource1Alpha;
        break;
    case GL_ONE_MINUS_SRC1_ALPHA:
        factor = MGLBlendFactorOneMinusSource1Alpha;
        break;
    default:
        known = 0;
        factor = MGLBlendFactorZero;
        break;
    }
    if (out) {
        *out = factor;
    }
    return known;
}

int mglRenderBlendOperationFromGL(uint32_t gl_op, uint32_t *out) {
    uint32_t op = MGLBlendOperationAdd;
    int known = 1;
    switch (gl_op) {
    case GL_FUNC_ADD:
        op = MGLBlendOperationAdd;
        break;
    case GL_FUNC_SUBTRACT:
        op = MGLBlendOperationSubtract;
        break;
    case GL_FUNC_REVERSE_SUBTRACT:
        op = MGLBlendOperationReverseSubtract;
        break;
    case GL_MIN:
        op = MGLBlendOperationMin;
        break;
    case GL_MAX:
        op = MGLBlendOperationMax;
        break;
    default:
        known = 0;
        op = MGLBlendOperationAdd;
        break;
    }
    if (out) {
        *out = op;
    }
    return known;
}

int mglRenderFrontFaceValid(uint32_t front_face) {
    return front_face == GL_CW || front_face == GL_CCW ? 1 : 0;
}

uint32_t mglRenderFrontFaceOrCCW(uint32_t front_face) {
    return mglRenderFrontFaceValid(front_face) ? front_face : (uint32_t)GL_CCW;
}

int mglRenderPolygonModeValid(uint32_t mode) {
    return mode == GL_FILL || mode == GL_LINE || mode == GL_POINT ? 1 : 0;
}

int32_t mglRenderMetalScissorY(int32_t y, int32_t h, uint32_t pass_h,
                               uint32_t clip_origin) {
    if (clip_origin == GL_UPPER_LEFT) {
        return y;
    }
    int32_t metal_y = (int32_t)pass_h - (y + h);
    return metal_y < 0 ? 0 : metal_y;
}

void mglRenderClampViewport(double *x, double *y, double *w, double *h,
                            uint32_t pass_w, uint32_t pass_h) {
    if (!x || !y || !w || !h) {
        return;
    }
    double vx = *x;
    double vy = *y;
    double vw = *w;
    double vh = *h;
    double pw = (double)pass_w;
    double ph = (double)pass_h;
    if (vw <= 0.0 || vh <= 0.0) {
        *x = 0.0;
        *y = 0.0;
        *w = pw;
        *h = ph;
        return;
    }
    if (vx < 0.0) {
        vw += vx;
        vx = 0.0;
    }
    if (vy < 0.0) {
        vh += vy;
        vy = 0.0;
    }
    if (vx >= pw || vy >= ph) {
        *x = 0.0;
        *y = 0.0;
        *w = pw;
        *h = ph;
        return;
    }
    double max_w = pw - vx;
    double max_h = ph - vy;
    if (vw > max_w) {
        vw = max_w;
    }
    if (vh > max_h) {
        vh = max_h;
    }
    if (vw <= 0.0 || vh <= 0.0) {
        *x = 0.0;
        *y = 0.0;
        *w = pw;
        *h = ph;
        return;
    }
    *x = vx;
    *y = vy;
    *w = vw;
    *h = vh;
}

double mglRenderMetalViewportY(double y, double h, uint32_t pass_h) {
    double metal_y = (double)pass_h - (y + h);
    return metal_y < 0.0 ? 0.0 : metal_y;
}

void mglRenderStandardSamplePosition(uint32_t samples, uint32_t index,
                                     float *x, float *y) {
    static const float s2[2][2] = {{0.25f, 0.25f}, {0.75f, 0.75f}};
    static const float s4[4][2] = {{0.375f, 0.125f}, {0.875f, 0.375f},
                                   {0.125f, 0.875f}, {0.625f, 0.625f}};
    static const float s8[8][2] = {
        {0.5625f, 0.3125f}, {0.4375f, 0.6875f}, {0.8125f, 0.5625f}, {0.3125f, 0.1875f},
        {0.1875f, 0.8125f}, {0.0625f, 0.4375f}, {0.6875f, 0.9375f}, {0.9375f, 0.0625f}};
    if (!x || !y) {
        return;
    }
    *x = 0.5f;
    *y = 0.5f;
    if (samples == 2u && index < 2u) {
        *x = s2[index][0];
        *y = s2[index][1];
    } else if (samples == 4u && index < 4u) {
        *x = s4[index][0];
        *y = s4[index][1];
    } else if (samples == 8u && index < 8u) {
        *x = s8[index][0];
        *y = s8[index][1];
    }
}

/* ARB_clip_control UPPER_LEFT negates clip-space Y (GL 4.6 §13.5).  Metal
 * accepts a negative viewport height to invert that axis without a VS
 * rewrite; pair with the existing winding invert for UPPER_LEFT. */
void mglRenderApplyClipOriginToViewport(double *metal_y, double *h,
                                        uint32_t clip_origin) {
    if (!metal_y || !h) {
        return;
    }
    if (clip_origin == GL_UPPER_LEFT && *h != 0.0) {
        *metal_y = *metal_y + *h;
        *h = -*h;
    }
}

uint32_t mglRenderCompareFuncOrFallback(uint32_t func, int valid,
                                        uint32_t fallback) {
    return valid ? func : fallback;
}

int mglRenderPixelFormatIsPackedDepthStencil(uint32_t pixel_format) {
    return pixel_format == 255u /* Depth24Unorm_Stencil8 */ ||
                   pixel_format == 260u /* Depth32Float_Stencil8 */
               ? 1
               : 0;
}

uint32_t mglRenderDefaultDepthPixelFormat(void) {
    return 252u; /* Depth32Float */
}

