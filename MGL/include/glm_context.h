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
 * glm_context.h
 * MGL
 *
 */

#ifndef glm_context_h
#define glm_context_h

#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#include <pthread.h>

#include "glm_dispatch.h"

#include "draw_command.h"
#include "hash_table.h"

// defines above set sizes in glm_params
#include "glm_params.h"

#ifdef DEBUG
#define DEBUG_LEVEL 3
#endif

#if defined(DEBUG_LEVEL) && DEBUG_LEVEL > 0
 #define DEBUG_PRINT(fmt, args...) fprintf(stderr, "DEBUG: %s:%d: " fmt, \
    __func__, __LINE__, ##args)
#else
 #define DEBUG_PRINT(fmt, args...) /* Don't do anything in release builds */
#endif


// macros because I get tired of write if this and that then return
#define RETURN_ON_FAILURE(_expr_) if (_expr_ == false) { fprintf(stderr, "failure %s:%d\n",__FUNCTION__,__LINE__); return; }
#define RETURN_FALSE_ON_FAILURE(_expr_) if (_expr_ == false) { fprintf(stderr, "failure %s:%d\n",__FUNCTION__,__LINE__); return false; }
#define RETURN_FALSE_ON_NULL(_expr_) if (_expr_ == NULL) { fprintf(stderr, "failure %s:%d\n",__FUNCTION__,__LINE__); return false; }
#define RETURN_NULL_ON_FAILURE(_expr_) if (_expr_ == false) { fprintf(stderr, "failure %s:%d\n",__FUNCTION__,__LINE__); return NULL; }
#define RETURN_ON_NULL(_expr_) if (_expr_ == NULL) { fprintf(stderr, "failure %s:%d\n",__FUNCTION__,__LINE__); return; }

/* D: STATE()/VAO() macros deleted — call sites use ctx->state.* directly.
 * C: workspace switching is retired; do not reintroduce active_state redirects. */

#ifdef __cplusplus
extern "C"
#endif
/* --- error API (single source) -------------------------------------------
 *
 * The ERROR_RETURN* macros below expand to mglDispatchError, so this header
 * must declare it; this header cannot include error.h (error.h includes this
 * one, so the reverse would cycle).  Declaration therefore lives here and
 * error.h / mgl.h must NOT repeat it.  Parameter is named `error` to match the
 * definition in error.c; it used to read `type` here, which contradicted both
 * error.h and the definition. */
void mglDispatchError(GLMContext ctx, const char *func, GLenum error);

#define ERROR_RETURN(_type_) do { mglDispatchError(ctx, __FUNCTION__, (_type_)); } while(0)
#define ERROR_RETURN_VALUE(_type_, _val_) do { mglDispatchError(ctx, __FUNCTION__, (_type_)); return (_val_); } while(0)
#define ERROR_CHECK_RETURN(_expr_, _type_) do { if ((_expr_) == false) { mglDispatchError(ctx, __FUNCTION__, (_type_)); return; } } while(0)
#define ERROR_CHECK_RETURN_VALUE(_expr_, _type_, _val_) do { if ((_expr_) == false) { mglDispatchError(ctx, __FUNCTION__, (_type_)); return (_val_); } } while(0)

// Type definitions (pulled in from the split headers)
#include "mgl_types_buffer.h"
#include "mgl_types_texture.h"
#include "mgl_types_vertex.h"
#include "mgl_types_program.h"
#include "mgl_types_framebuffer.h"

struct MGLBlockPool;
struct MGLFrontendState;
struct MGLRecorder;
#include "mgl_types_sync.h"
#include "mgl_types_state.h"
#include "mgl_renderer_backend.h"
#include "mgl_bindless.h"

static_assert(_TEXTURE_BUFFER == _TEXTURE_BUFFER_TARGET, "_TEXTURE_BUFFER != _TEXTURE_BUFFER_TARGET");

static_assert(TEXTURE_UNITS == 128, "active_texture_mask relies on this");

/* Query objects and active slots are context-local (GL 4.6 §2.1 / §4.2).
 * Do not place them in shareable MGLGlMachineState / ShareGroup tables (A02). */
#define MGL_QUERY_TARGET_SLOT_COUNT 20u
#define MGL_QUERY_MAX_INDEX 4u

typedef struct GLMContextRec_t *GLMContext;

/* One DebugMessageControl call (GL 4.6 §20.4); has_id rules come from ids[]. */
typedef struct MGLDebugControlRule {
    GLenum    source;
    GLenum    type;
    GLenum    severity;
    GLuint    id;
    GLboolean has_id;
    GLboolean enabled;
} MGLDebugControlRule;

typedef struct GLMContextRec_t {
    GLuint      context_flags;
    /* Runtime profile flag.  Stage 1 of the single-library work: the two builds
     * still differ at compile time, so this is a constant that mirrors the
     * build, but every behaviour check below reads it instead of testing the
     * macro.  Stage 2 fills it from the creation request so one image can serve
     * both profiles. */
    int         is_es;

    /* One table for both profiles: the ES dispatch fills its 238 entries and
     * leaves the desktop-only slots NULL (nothing calls them from an ES
     * context), so a single image can carry either kind of context. */
    struct GLMDispatchTable dispatch;

    MGLGlMachineState    state;
    /* D: GL object name tables (moved out of the machine-state blob). */
    MGLGlObjectTables    objects;
    /* D: GL error queue (was inside the machine-state blob). */
    MGLGlErrorQueue      errors;
    /* D: pixel pack/unpack store. */
    MGLGlPixelStore      pixel;
    /* D: hints / conditional-render / sync naming. */
    MGLGlMisc            misc;
    /* D: enable/disable caps (was inside machine-state blob). */
    GLMCaps              caps;
    GLboolean   assert_on_error;

    PixelFormat pixel_format;
    PixelFormat depth_format;
    PixelFormat stencil_format;
    GLboolean   default_framebuffer_srgb_capable;
    GLuint      default_framebuffer_linear_mtl_pixel_format;
    GLuint      default_framebuffer_srgb_mtl_pixel_format;

    /* Scratch ELEMENT_ARRAY_BUFFER used when DrawElements is given a
     * client-memory index pointer (no EBO bound).  Core GL forbids that,
     * but Khronos GL46 transform_feedback capture tests still pass one. */
    GLuint       client_element_array_buffer;

    /* Private non-zero VAO bound at context creation so core-profile
     * EnableVertexAttribArray works for CTS cases that never Gen/Bind a
     * VAO (e.g. get_uniform).  VERTEX_ARRAY_BINDING reports 0 while this
     * VAO is current, and draws reject it (core: no user VAO bound). */
    GLuint       core_attrib_default_vao;

    bool            sync_strict;

    /* Deferred full-surface clears on user FBOs awaiting next draw on that FBO
     * (merged into MTLLoadActionClear) or a consumer barrier (materialized
     * once as a single combined clear pass). */
    Framebuffer    *pending_clear_fbos[8];
    uint32_t        pending_clear_fbo_count;
    uint8_t         clearing_fbo_in_progress;
    /* Coalesced contiguous full-slice glClearTexSubImage clears (e.g., 6
     * per-face cubemap clears -> 1 layered Metal render pass). */
    struct {
        Texture    *tex;
        uint32_t    level;
        uint32_t    slice_start;
        uint32_t    slice_count;
        int         is_3d;
        int         is_depth;
        int         is_stencil;
        double      cr;
        double      cg;
        double      cb;
        double      ca;
        double      cdepth;
        uint32_t    cstencil;
        uint8_t     active;
    } pending_tex_clear;
    /* Monotonic epoch bumped on non-draw texture/FBO mutations so
     * glInvalidateFramebuffer DontCare hints expire safely if redefined. */
    uint64_t        tex_write_epoch;

    /* Recycled transient batch scratch (stream-merge vertex/index), owned by
     * the context so it survives the per-flush command-buffer reset (see
     * draw_command.c mglRecycleTransientBatchBuffer).  A per-draw batch
     * stream would otherwise calloc and Metal-allocate one pair per draw;
     * a pooled buffer only leaves the pool once the commit that last read
     * it has completed (generation fence).  [0]=ARRAY [1]=ELEMENT_ARRAY. */
    void           *transient_pool[2];
    uint32_t        transient_pool_count[2];

    /* Sync handles may be queried/deleted from different client threads.
     * Protect the context-local sync table and lookup-to-retain/delete
     * protocol; GPU waits happen after this lock is released. */
    pthread_mutex_t sync_lock;
    GLboolean       sync_lock_initialized;
    pthread_cond_t  sync_cond;
    GLboolean       sync_cond_initialized;
    /* Number of fence API calls that may still dereference this context or
     * one of its Sync objects.  Context teardown blocks new entries and waits
     * for this count to reach zero before destroying the backend/context. */
    GLuint          sync_active_ops;
    GLboolean       sync_destroying;

    /* Context-owned query registry (ARCHITECTURE_AUDIT A02). */
    HashTable   query_table;
    GLuint      active_query_by_target[MGL_QUERY_TARGET_SLOT_COUNT][MGL_QUERY_MAX_INDEX];
    GLuint64    query_timestamp_counter;

    /* GL 4.6 Core chapter 20 Debug Output — context-owned ring, not snapshot. */
#define MGL_DEBUG_LOG_CAP 16
#define MGL_DEBUG_MSG_MAX 1024
    GLDEBUGPROC debug_callback;
    const void *debug_callback_user;
    GLuint      debug_log_count;
    GLuint      debug_log_head;
    struct {
        GLenum source;
        GLenum type;
        GLenum severity;
        GLuint id;
        GLsizei length;
        char msg[MGL_DEBUG_MSG_MAX];
    } debug_log[MGL_DEBUG_LOG_CAP];
    /* Index i holds the group pushed at stack depth i; 0 is the default group.
     * Each group carries the volume-control rules in effect inside it, applied
     * in order over the default (everything but DEBUG_SEVERITY_LOW enabled). */
#define MGL_DEBUG_GROUP_MAX 64
#define MGL_DEBUG_RULE_MAX 32
    struct {
        GLenum source;
        GLuint id;
        GLsizei length;
        char msg[MGL_DEBUG_MSG_MAX];
        GLuint rule_count;
        MGLDebugControlRule rules[MGL_DEBUG_RULE_MAX];
    } debug_groups[MGL_DEBUG_GROUP_MAX];

    /* Renderer roots. The backend owns Metal state; the context retains the
     * platform renderer shell until backend teardown is complete.
     * renderer_backend_lock covers publish/detach of renderer_backend so
     * BeginContext can load the handle and increment active_leases without
     * racing Destroy's delete. */
    pthread_mutex_t renderer_backend_lock;
    GLboolean       renderer_backend_lock_initialized;
    void *renderer_backend;
    void *platform_renderer_shell;

    void (* error_func)(GLMContext ctx, const char *func, GLenum type);

    /* Current gl_DrawID for MultiDraw* (and single draws = 0).  Stamped into
     * kMGLShaderDrawParamsBufferIndex before each draw when the VS uses it. */
    GLint shader_draw_id;
    /* Current GL baseVertex for DrawElements*BaseVertex (0 otherwise). */
    GLint shader_base_vertex;
    /* ARB_bindless_texture: handle → BindlessHeap slot table. */
    MGLBindlessState bindless;
    /* v2 immutable state block intern pool, mutable working copy, and recorder. */
    struct MGLBlockPool *fe_pool;
    struct MGLFrontendState *fe_state;
    struct MGLRecorder *fe_recorder;
    /* Lightweight frontend sync cache to skip redundant block rebuilds/interns. */
    uint32_t fe_sync_dirty_mask;
    GLuint   fe_synced_uniform_prog_name;
    uint64_t fe_synced_uniform_epoch;
    void    *fe_synced_vao;
    void    *fe_synced_vi_prog;
    bool     fe_vi_has_generic_attribs;
    bool     fe_res_had_wrap_vs;
    bool     fe_res_had_wrap_fs;
    bool     fe_res_uses_arena;
    bool     fe_res_has_sparse;
    bool     fe_res_has_coherent_mapped;
    uint8_t  fe_lod_bias_mask;
    void    *fe_synced_res_prog;
    void    *fe_synced_res_pipe;
    uint64_t fe_synced_res_gen;
    uint64_t fe_synced_res_uni_epoch;
    uint64_t fe_synced_res_commit_epoch;
    uint32_t fe_synced_res_rt_epoch;
    uint64_t fe_synced_res_fbo_gen;
    int32_t  fe_synced_res_vp[4];
    void    *fe_synced_prog;
    void    *fe_synced_pipe;
    uint64_t fe_synced_prog_gen;
    uint32_t fe_synced_prog_rt_epoch;
    uint8_t  fe_synced_prog_lod_bias_mask;
    void    *fe_synced_fbo;
    uint64_t fe_synced_fbo_gen;
    uint64_t fe_synced_def_fb_epoch;
    uint32_t fe_synced_fbo_rt_epoch;
    bool     fe_synced_fbo_has_drawable;
    struct {
        uint64_t commit_epoch;
        uint32_t runtime_epoch;
        uint32_t res_id;
        uint32_t slice_off;
        float    max_bias;
        float    deriv_scale_x;
        float    deriv_scale_y;
        float    biases[TEXTURE_UNITS];
    } fe_lod_bias_cache[2];
    struct {
        uint64_t commit_epoch;
        uint64_t uniform_epoch;
        uint32_t runtime_epoch;
        GLuint   prog_name;
        uint32_t key;
        uint32_t struct_size;
        uint32_t res_id;
        uint32_t slice_off;
    } fe_struct_packed_cache[16];
} GLMContextRec;

/* C/D: workspace switching deleted — always live ctx->state. */
static inline int mglCtxActiveIsReplayWorkspace(GLMContext ctx)
{
    (void)ctx;
    return 0;
}

/* Forward decls for backend-facing fill helpers (defs in public/ops headers). */
typedef struct MGLRenderPassDrawStateView_t MGLRenderPassDrawStateView;
typedef struct MGLPipelineDescLiveView_t MGLPipelineDescLiveView;

#ifdef __cplusplus
extern "C" {
#endif
/* Synchronize modified GL state into ctx->fe_state working copy blocks. */
void mglContextSyncFeBlocks(GLMContext ctx, uint32_t blk_mask);

/* Mark the live GL state fully dirty. Backend code uses this instead of
 * writing ctx->state.dirty_bits = DIRTY_ALL. */
void mglContextMarkDirtyAll(GLMContext ctx);

/* Assign dirty_bits without backend TUs touching MGLGlMachineState directly. */
void mglContextSetDirtyBits(GLMContext ctx, unsigned bits);

/* Fill a pass-match draw-state view from the context's live GL state. */
void mglContextFillRenderPassDrawStateView(GLMContext ctx,
                                           MGLRenderPassDrawStateView *out);

/* Fill pipeline-desc live inputs from the context's live GL state. */
void mglContextFillPipelineDescLiveView(GLMContext ctx,
                                        MGLPipelineDescLiveView *out);

/* Narrow live-state accessors for Mesh GS (live ctx->state accessors). */
TransformFeedback *mglContextTransformFeedback(GLMContext ctx);
int mglContextRasterizerDiscardEnabled(GLMContext ctx);
GLuint mglContextProgramName(GLMContext ctx);
Texture *mglContextActiveTexture(GLMContext ctx, unsigned unit);
Texture *mglContextTextureUnitTexture(GLMContext ctx, unsigned unit, unsigned type_index);
Sampler *mglContextTextureSampler(GLMContext ctx, unsigned unit);
GLbitfield mglContextDefaultFboClearBitmask(GLMContext ctx);
void mglContextSetDefaultFboClearBitmask(GLMContext ctx, GLbitfield mask);
void mglContextDefaultClearColor(GLMContext ctx, float out_rgba[4]);
double mglContextDepthClearValue(GLMContext ctx);
void mglContextSetDepthFunc(GLMContext ctx, GLenum func);
void mglContextSetStencilFunc(GLMContext ctx, GLenum func);
void mglContextSetStencilBackFunc(GLMContext ctx, GLenum func);
void mglContextSetFrontFace(GLMContext ctx, GLenum face);
void mglContextSetPolygonMode(GLMContext ctx, GLenum mode);
unsigned mglContextActiveTextureMaskWord(GLMContext ctx, unsigned word);
void mglContextClearActiveTextureMaskBit(GLMContext ctx, unsigned unit);
void mglContextPatchDefaultLevels(GLMContext ctx, float outer[4], float inner[2]);
GLuint mglContextPatchVertices(GLMContext ctx);
void mglContextSetDirtyBitsAll(GLMContext ctx);
BufferBaseTarget *mglContextXFBBufferBinding(GLMContext ctx, unsigned index);

Framebuffer *mglContextFramebuffer(GLMContext ctx);
Framebuffer *mglContextReadFramebuffer(GLMContext ctx);
GLenum mglContextDrawBuffer(GLMContext ctx);
GLenum mglContextReadBuffer(GLMContext ctx);
int mglContextScissorTestEnabled(GLMContext ctx);
void mglContextScissorBox(GLMContext ctx, int32_t out_box[4]);
ImageUnit *mglContextImageUnit(GLMContext ctx, unsigned unit);
GLuint mglContextMaxImageUnits(GLMContext ctx);
BufferMapList *mglContextVertexBufferMapList(GLMContext ctx);
BufferMapList *mglContextFragmentBufferMapList(GLMContext ctx);
VertexArray *mglContextVAO(GLMContext ctx);
int mglContextCurrentVertexAttrib(GLMContext ctx, unsigned attrib,
                                  float out_xyzw[4]);
int mglContextHasLiveState(GLMContext ctx);

/* Live-state pointers for backend TUs that must not spell MGLGlMachineState.
 * Call sites should bind with __typeof__(mglPdState(...)) to keep the
 * G-no-glmstate-backend gate clean. */
struct MGLRendererStateAreas;
struct MGLRendererStateView;
MGLGlMachineState *mglPdState(const struct MGLRendererStateAreas *areas);
MGLGlMachineState *mglPdStateView(const struct MGLRendererStateView *view);

typedef struct MGLPassSetupSaved_t {
    Framebuffer *framebuffer;
    GLenum draw_buffer;
    GLsizei draw_buffer_count;
    GLenum draw_buffers[MAX_COLOR_ATTACHMENTS];
    uint8_t depth_test;
    uint8_t stencil_test;
    uint8_t blend;
    uint8_t framebuffer_srgb;
} MGLPassSetupSaved;

typedef struct MGLRenderPassBatchSyncView_t MGLRenderPassBatchSyncView;
void mglContextApplyPassSetupView(GLMContext ctx,
                                  const MGLRenderPassBatchSyncView *view,
                                  MGLPassSetupSaved *saved);
void mglContextRestorePassSetup(GLMContext ctx,
                                const MGLPassSetupSaved *saved);

float mglContextPointSize(GLMContext ctx);
int mglContextProgramPointSizeEnabled(GLMContext ctx);

typedef struct MGLRtWriteMarkView_t {
    Framebuffer *framebuffer;
    uint8_t depth_test;
    uint8_t depth_writemask;
    uint8_t stencil_test;
    GLuint stencil_writemask;
    GLuint stencil_back_writemask;
} MGLRtWriteMarkView;
void mglContextFillRtWriteMarkView(GLMContext ctx, MGLRtWriteMarkView *out);

typedef struct MGLBlendLiveSlot_t {
    GLenum blend_src_rgb;
    GLenum blend_src_alpha;
    GLenum blend_dst_rgb;
    GLenum blend_dst_alpha;
    GLenum blend_equation_rgb;
    GLenum blend_equation_alpha;
    uint8_t use_color_mask;
    uint8_t color_writemask[4];
} MGLBlendLiveSlot;
int mglContextLoadBlendLiveSlots(GLMContext ctx, MGLBlendLiveSlot *slots,
                                 int max_slots);
void mglContextStoreBlendLiveSlots(GLMContext ctx, const MGLBlendLiveSlot *slots,
                                   int slot_count, int repaired);

void mglContextMarkRendererDirtyBits(GLMContext ctx, unsigned bits);
void mglContextMarkStateDirtyBits(GLMContext ctx, unsigned bits);
void mglContextAndNotDirtyBits(GLMContext ctx, unsigned clear_mask);
unsigned mglContextDirtyBits(GLMContext ctx);
GLuint mglContextSampleMaskValue(GLMContext ctx);
GLuint mglContextMaxColorAttachments(GLMContext ctx);
GLsizei mglContextDrawBufferCount(GLMContext ctx);
GLenum mglContextDrawBufferAt(GLMContext ctx, unsigned slot);

typedef struct MGLRenderDepthStencilValues_t MGLRenderDepthStencilValues;
void mglContextFillDepthStencilValues(GLMContext ctx,
                                      MGLRenderDepthStencilValues *out);
int mglContextTargetStoresGLOrder(GLMContext ctx);

typedef struct MGLRasterOrientationPlan MGLRasterOrientationPlan;
void mglContextFillRasterOrientation(GLMContext ctx,
                                     MGLRasterOrientationPlan *out);
#ifdef __cplusplus
}
#endif

/* Profile selector.  A build still has one default profile (the ES image
 * defaults to ES so libmgl_es.dylib keeps working), but the caller can now ask
 * for either one explicitly -- that is what lets a single image serve both. */
#define MGL_PROFILE_DEFAULT (-1)
GLMContext createGLMContextProfile(int profile_es, GLenum format, GLenum type,
                                   GLenum depth_format, GLenum depth_type,
                                   GLenum stencil_format, GLenum stencil_type);

GLMContext createGLMContext(GLenum format, GLenum type,
                            GLenum depth_format, GLenum depth_type,
                            GLenum stencil_format, GLenum stencil_type);

void MGLsetDefaultFramebufferSRGBCapable(GLMContext ctx, GLboolean capable);
void mgl_lazy_init(void);
GLboolean mglShouldSkipConditionalRender(GLMContext ctx);
void mglRecordActiveSampleQueryDraw(GLMContext ctx);
void mglRecordActivePipelineStatisticsQueryDraw(GLMContext ctx, GLenum mode,
                                                GLsizei count,
                                                GLsizei instanceCount,
                                                GLboolean indexed);
void mglRecordActiveComputeShaderQueryDispatch(GLMContext ctx,
                                               GLuint64 invocations);

void MGLsetCurrentContext(GLMContext ctx);
void destroyGLMContext(GLMContext ctx);

/* Set every GL_MAX_*_SAMPLES limit from the backend device's largest
 * multisample count (floored at the GL 4.6 minimum).  Called once the backend
 * has published its capability snapshot; glm_params.c cannot know it earlier
 * because the context is created before the device. */
#ifdef __cplusplus
extern "C" {
#endif
void mglApplyBackendSampleLimits(GLMContext ctx, uint64_t max_sample_count);

/* Does the window-system framebuffer have a depth / stencil attachment?  The
 * GL entry points ask this instead of reading the storage pixel format, which
 * is the context's business (docs/AUDIT_LAYERING_2026-10-17.md LY-03). */
GLboolean glmDefaultFramebufferHasDepth(GLMContext ctx);
GLboolean glmDefaultFramebufferHasStencil(GLMContext ctx);
#ifdef __cplusplus
}
#endif
/* GL error query.  Owned here so error.h / mgl.h stop duplicating it; it is
 * part of the context surface every GL TU includes anyway. */
GLenum  mglGetError(GLMContext ctx);
/* Free context-local query objects; called from destroyGLMContext. */
void mglDestroyContextQueries(GLMContext ctx);

/* Debug labels (GL 4.6 §20.7 / §20.9).  Replace frees the old label and
 * stores a copy of n characters (NULL for an empty label); GL_FALSE on OOM. */
GLboolean mglDebugLabelReplace(char **slot, const GLchar *label, size_t n);
void mglDebugLabelCopyOut(const char *stored, GLsizei bufSize, GLsizei *length,
                          GLchar *label);
/* Sync labels are read and written under sync_lock; GL_FALSE if `sync` is not
 * a live sync object (or, for Set, *oom on allocation failure). */
GLboolean mglSyncSetDebugLabel(GLMContext ctx, GLsync sync, const GLchar *label,
                               size_t n, GLboolean *oom);
GLboolean mglSyncGetDebugLabel(GLMContext ctx, GLsync sync, GLsizei bufSize,
                               GLsizei *length, GLchar *label);

#include "mgl_context_enums.h"

#ifdef __cplusplus
extern "C" {
#endif

GLuint sizeForFormatType(GLenum format, GLenum type);
GLuint bicountForFormatType(GLenum format, GLenum type, GLenum component);
GLMContext MGLgetCurrentContext(void);
void MGLget(GLMContext ctx, GLenum param, GLuint *data);
bool pixelConvertToInternalFormat(GLMContext ctx, GLenum internalformat, GLenum format, GLenum type, const void *src, void *dst, size_t len);

bool createTextureLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLboolean is_array, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, void *pixels, GLboolean proxy);
void mglInvalidateTextureBaseLevelView(GLMContext ctx, Texture *tex);

Framebuffer *findFrameBuffer(GLMContext ctx, GLuint framebuffer);
GLboolean mglFramebufferPrimaryColorSize(GLMContext ctx, Framebuffer *fbo, GLuint *outWidth, GLuint *outHeight);
Texture *mglAttachmentBackingTexture(const FBOAttachment *a);
bool mglValidateReadFramebuffer(GLMContext ctx);
/* GL 4.6 §9.4.4 / §10.4 / §17.4.3: draw/clear on an incomplete draw FBO. */
bool mglValidateDrawFramebuffer(GLMContext ctx);
bool mglImplementationColorRead(GLMContext ctx, GLenum pname, GLint *value);
GLboolean mglGetCapState(GLMContext ctx, GLenum cap, GLboolean *enabled);
void mglRegisterPendingClearFBO(GLMContext ctx, Framebuffer *fbo);
void mglUnregisterPendingClearFBO(GLMContext ctx, Framebuffer *fbo);
void mglFlushPendingFBOClearsOnly(GLMContext ctx, Framebuffer *except_fbo);
void mglFlushPendingFBOClears(GLMContext ctx, Framebuffer *except_fbo);
void mglFlushPendingTexSliceClear(GLMContext ctx);


#ifdef __cplusplus
};
#endif

#endif /* glm_context_h */
