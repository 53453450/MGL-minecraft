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
 * mgl_pso_format_class.h
 *
 * C1 / O3.2 domain strip from mgl_render.cpp — format-class PSO builder
 * policy (CTS Batch 4 / OBJC O3.2). Topology class, tessellation PSO
 * modes, color/depth/stencil format-class selection, blend/stencil/cull
 * GL→Metal maps, and pass scissor/viewport clamps. Pure classification
 * + maps; no Metal-cpp, no renderer instance.
 *
 * Do not sink these helpers back into mgl_render.cpp.
 * Do not grow +Binding.m / +RenderPass.m into thick shells — ObjC stays
 * a thin apply / materialize port.
 *
 * Callers historically went through mgl_render.h; that header includes
 * this one so RenderPass / PipelineCache keep call sites.
 */

#ifndef MGL_PSO_FORMAT_CLASS_H
#define MGL_PSO_FORMAT_CLASS_H

#include <stdint.h>
#include "glcorearb.h"

/* `Program` is used only as an opaque pointer below (mglRenderVSWritesLayer),
 * so forward-declare it instead of pulling glm_context.h -- which reaches
 * mgl_renderer_backend.h -> mgl_render.h (3,796 lines, 724 decls) and was one
 * edge of the only project include cycle.  The forward-declaration form is the
 * established convention here (see mgl_batch_replay.h / mgl_buffer_slots.h). */
struct Program_t;
typedef struct Program_t Program;

#ifdef __cplusplus
extern "C" {
#endif

int mglRenderNeedsExplicitTopology(int geometry_expansion, uint32_t last_draw_mode,
                                   int vs_writes_layer);
uint32_t mglRenderPrimitiveTopologyClass(uint32_t gl_mode);
uint32_t mglRenderTessPartitionMode(uint32_t tess_gen_spacing);
uint32_t mglRenderTessOutputWinding(uint32_t tess_gen_vertex_order);
uint32_t mglRenderTessControlPointIndexType(int indexed_draw);
int mglRenderRasterizationEnabled(int rasterizer_discard, int has_fragment);
int mglRenderPipelineFunctionsReady(int has_vs, int has_fs, int rasterizer_discard);
/* Does the rasterized vertex stage (`stage`: VS, or a native TES) emit
 * [[render_target_array_index]]?  It does whenever it writes gl_Layer or
 * gl_ViewportIndex.  Read from the exact per-stage builtin mask. */
int mglRenderVSWritesLayer(const Program *vertex_program, int stage);
/* MGL_LOGIC_OP_RT_* class of a color attachment's MTLPixelFormat for the
 * logical operation: how its stored bits relate to the fragment value.
 * Floating-point formats, and sRGB ones while FRAMEBUFFER_SRGB converts,
 * are passthrough (GL 4.6 §17.3.9). */
uint8_t mglRenderLogicOpTargetClass(uint32_t mtl_pixel_format,
                                    int framebuffer_srgb);
/* Index of a GL logic op mode in table 17.3 (GL_CLEAR = 0 ... GL_SET = 15). */
uint32_t mglRenderLogicOpIndex(uint32_t gl_logic_op);
uint32_t mglRenderDepthFormatOrFallback(uint32_t format);
uint32_t mglRenderStencilFormatOrFallback(uint32_t format);
int mglRenderColorAttachmentBitfieldDone(uint32_t bitfield, int index);
uint32_t mglRenderMaxTessellationFactor(void);
uint32_t mglRenderDefaultFBOStencilFormat(uint32_t format);
int mglRenderColor0IntentionallyDisabled(int has_fbo, uint32_t draw_buffer0);
int mglRenderColorFormatNeedsFallback(uint32_t format);
uint32_t mglRenderDefaultColorPixelFormat(void);
uint32_t mglRenderColorFormatOrBGRA(uint32_t format);
int mglRenderPipelineFormatCompatible(uint32_t cached, uint32_t built);
int mglRenderSkipInvalidColorAttachment(uint32_t format);
int mglRenderPixelFormatIsInvalid(uint32_t format);
uint32_t mglRenderInvalidPixelFormat(void);
int mglRenderPassUnifyPackedDS(uint32_t depth_format, uint32_t stencil_format,
                               uint32_t *out_format);
int mglRenderClearRectPipelineReady(int writes_color, uint32_t color_format,
                                    int writes_depth, uint32_t depth_format);
int mglRenderDrawBufferIsNone(uint32_t draw_buffer);
uint32_t mglRenderBlendingEnabledMaskBit(int blend_enabled, int index);
int mglRenderClearColorWriteMasks(int rasterizer_discard, int tess_capture,
                                  int cull_capture);
int mglRenderNeedsVertexDescriptor(int geometry_expansion, int tess_compute);
int mglRenderColorAttachmentBitSet(uint32_t bitfield, uint32_t index);
int mglRenderNativeAttribIndexValid(uint32_t index);
uint32_t mglRenderNativeAttribStepFunction(void);
int mglRenderSkipUnboundAttrib(int uses_current, int has_binding);
int mglRenderAttribFormatMapped(uint32_t format);
int mglRenderVertexBufferIndexValid(int index, uint32_t max);
void mglRenderAttribStepFromDivisor(int uses_current, uint32_t divisor,
                                    uint32_t *step_fn, uint32_t *step_rate);
uint32_t mglRenderAttribCountAfter(uint32_t current, uint32_t index);
int mglRenderApplyBlendRepair(int valid, uint32_t *value, uint32_t fallback);
uint32_t mglRenderColorWriteMaskFromChannels(int use_mask, int r, int g, int b,
                                            int a);
int mglRenderBlendFactorFromGL(uint32_t gl_blend, uint32_t *out);
int mglRenderBlendOperationFromGL(uint32_t gl_op, uint32_t *out);
int mglRenderStencilOpFromGL(uint32_t gl_op, uint32_t *out);
int mglRenderFrontFaceValid(uint32_t front_face);

/* Counter-clockwise winding, for callers that must pass the enum value. */
static inline uint32_t mglFrontFaceCCWValue(void) { return GL_CCW; }
uint32_t mglRenderFrontFaceOrCCW(uint32_t front_face);
int mglRenderSkipCullForSampledPass(int has_fbo, int depth_test, int fs_sampled,
                                    int rt_copy);
uint32_t mglRenderCullModeFromGL(int cull_enabled, uint32_t cull_face_mode);
uint32_t mglRenderDepthClipMode(int depth_clamp);
int mglRenderPolygonOffsetEnabled(int fill, int line, int point);
uint32_t mglRenderTriangleFillMode(uint32_t polygon_mode);
int mglRenderPolygonModeValid(uint32_t mode);
uint32_t mglRenderPolygonModeOrFill(uint32_t mode);
int mglRenderUseDepthState(int depth_test, int pass_has_depth);
int mglRenderUseStencilState(int stencil_test, int pass_has_stencil);
int mglRenderSuppressDepthStencilWrites(int rasterizer_discard, int tess_capture,
                                        int cull_capture);
uint32_t mglRenderStencilWriteMask(int suppress, uint32_t mask);
void mglRenderClampScissorRect(int32_t *x, int32_t *y, int32_t *w, int32_t *h,
                               uint32_t pass_w, uint32_t pass_h);
int32_t mglRenderMetalScissorY(int32_t y, int32_t h, uint32_t pass_h,
                               uint32_t clip_origin);
void mglRenderClampViewport(double *x, double *y, double *w, double *h,
                            uint32_t pass_w, uint32_t pass_h);
double mglRenderMetalViewportY(double y, double h, uint32_t pass_h);
void mglRenderApplyClipOriginToViewport(double *metal_y, double *h,
                                        uint32_t clip_origin);
/* Metal standard sample locations; matches glGetMultisamplefv / gl_SamplePosition. */
void mglRenderStandardSamplePosition(uint32_t samples, uint32_t index,
                                     float *x, float *y);
uint32_t mglRenderCompareFuncOrFallback(uint32_t func, int valid,
                                        uint32_t fallback);
uint32_t mglRenderDepthWriteEnabled(int writemask, int suppress);
/* mglRenderDrawModeFullyCulled moved to mgl_draw_mode.h/.c — it is a
 * draw-mode predicate, and keeping it here forced unit tests that only
 * need draw-mode helpers to link the whole PSO format table. */

/* Format-class helpers required by DepthFormatOrFallback / PassUnifyPackedDS
 * (also used by later depth-blit residual in mgl_render.cpp). */
int mglRenderPixelFormatIsPackedDepthStencil(uint32_t pixel_format);
uint32_t mglRenderDefaultDepthPixelFormat(void);


/* --- Merged from mgl_raster_orientation_plan.h --- */
typedef struct MGLRasterOrientationInput {
    uint32_t clip_origin;  /* GL_LOWER_LEFT or GL_UPPER_LEFT */
    int target_gl_order;   /* the draw target stores GL row order (an FBO
                              attachment under the redesign); 0 = window-system
                              target in Metal row order */
} MGLRasterOrientationInput;

typedef struct MGLRasterOrientationPlan {
    int scissor_from_top;          /* scissor y = pass_h - (y + h) */
    int viewport_from_top;         /* viewport y = pass_h - (y + h), clamped at 0 */
    int negative_viewport_height;  /* origin moves to the far edge, height negates */
    int invert_winding;            /* flip the Metal front-face winding */
    int fragcoord_from_top;        /* gl_FragCoord.y is the row counted from the
                                      top and must become pass_h - y (a
                                      window-system target with a lower-left
                                      clip origin) */
} MGLRasterOrientationPlan;

/* Plan a draw's orientation.  Returns 0; -1 for a NULL argument. */
int mglRasterOrientationPlanBuild(const MGLRasterOrientationInput *in,
                                  MGLRasterOrientationPlan *out);

/* Metal scissor Y for a GL scissor box (y, h) in a pass of height pass_h. */
int32_t mglRasterPlanScissorY(const MGLRasterOrientationPlan *plan, int32_t y,
                              int32_t h, uint32_t pass_h);

/* Metal viewport origin Y and height for a GL viewport (y, h), in place. */
void mglRasterPlanViewportY(const MGLRasterOrientationPlan *plan, double *y,
                            double *h, uint32_t pass_h);

#ifdef __cplusplus
}
#endif

#endif /* MGL_PSO_FORMAT_CLASS_H */
