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

/* STATE() / STATE_VAR() / VAO() redirect through ctx->active_state.
 * During batch flush, active_state points at the flush workspace
 * (the MGLStateReplaySession workspace; T11-1).  GL error_queue must never use STATE() — see
 * LIVE_STATE / T0-2. */
#define STATE(_VAR_)     ctx->active_state->_VAR_
#define STATE_VAR(_VAR_) ctx->active_state->var._VAR_

/* Always the embedded live GLMState. Use for error_queue / glGetError. */
#define LIVE_STATE(_VAR_) (ctx->state._VAR_)

#define VAO()   ctx->active_state->vao
#define VAO_STATE(_val_)   ctx->active_state->vao->_val_
#define VAO_ATTRIB_STATE(_index_) ctx->active_state->vao->attrib[_index_]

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
#include "glm_state.h" /* GLMState (+ mgl_types_state.h); G5 split */
#include "mgl_renderer_backend.h"
#include "mgl_bindless.h"

static_assert(_TEXTURE_BUFFER == _TEXTURE_BUFFER_TARGET, "_TEXTURE_BUFFER != _TEXTURE_BUFFER_TARGET");

static_assert(TEXTURE_UNITS == 128, "active_texture_mask relies on this");

/* Query objects and active slots are context-local (GL 4.6 §2.1 / §4.2).
 * Do not place them in shareable GLMState / ShareGroup tables (A02). */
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

    GLMState    state;
    /* Pointer to the currently active GLMState.  Defaults to &state; batch
     * replay may later redirect to replay_state once remaining ctx->state
     * readers migrate (ARCHITECTURE_AUDIT R3). */
    GLMState   *active_state;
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

    MGLCommandBuffer draw_command_buffer;
    bool            draw_defer_enabled;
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

    /* Bump-allocator arena for batch snapshot allocations (Task 4).
     * NULL when MGL_ARENA_SNAPSHOT is not enabled; otherwise points to the
     * MGLRenderer-owned MGLBatchArena ivar.  Accessed from draw_command.c. */
    MGLBatchArena  *batch_arena;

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
    /* Temporary inline uniform snapshot overrides active only during
     * mglBatchFlushHostIssueBatch when a batch with record-time inline
     * uniform snapshots falls back to host issue. */
    const MGLBatchOp *inline_uniform_override_ops;
    uint32_t inline_uniform_override_count;
    /* v2 immutable state block intern pool, mutable working copy, and recorder. */
    struct MGLBlockPool *fe_pool;
    struct MGLFrontendState *fe_state;
    struct MGLRecorder *fe_recorder;
} GLMContextRec;

/* 1 when a per-batch host helper has temporarily redirected active_state away
 * from live ctx->state. */
static inline int mglCtxActiveIsReplayWorkspace(GLMContext ctx)
{
    return ctx && ctx->active_state && ctx->active_state != &ctx->state;
}

/* ARCH-003 / Phase 2: single write path for the active GLMState pointer. */
static inline void mglContextSetActiveState(GLMContext ctx, GLMState *state)
{
    if (ctx) {
        ctx->active_state = state;
    }
}

static inline void mglContextAssertActiveState(GLMContext ctx)
{
    assert(ctx && ctx->active_state &&
           "ARCH-003: ctx->active_state must be non-NULL");
}

/* Synchronize modified GL state into ctx->fe_state working copy blocks. */
void mglContextSyncFeBlocks(GLMContext ctx, uint32_t blk_mask);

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
