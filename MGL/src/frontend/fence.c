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
 * fence.c
 * MGL
 *
 */

#include <strings.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>

#include "glm_context.h"
#include "draw_command.h"
#include "mgl.h" /* mglFlush for ClientWaitSync FLUSH_COMMANDS_BIT */
#include "mgl_render_api_v2.h"
#include "../frontend/recorder.h"

Sync *newSync(GLMContext ctx)
{
    Sync *ptr;

    ptr = (Sync *)malloc(sizeof(Sync));
    // CRITICAL SECURITY FIX: Check malloc result instead of using assert()
    if (!ptr) {
        fprintf(stderr, "MGL SECURITY ERROR: Failed to allocate memory for Sync\n");
        return NULL;
    }

    bzero(ptr, sizeof(Sync));

    /* Fence calls can run concurrently on one context.  Reserve the name
     * under sync_lock when the object is published, rather than racing on the
     * context-local counter during allocation. */
    (void)ctx;
    ptr->name = 0;

    /* initial reference owned by the caller's GLsync handle. */
    atomic_store_explicit(&ptr->refcount, 1, memory_order_relaxed);
    atomic_store_explicit(&ptr->delete_status, GL_FALSE, memory_order_relaxed);

    return ptr;
}

/* Release a reference.  When refcount hits zero and delete_status is set,
 * release Metal resources and free the shell.  Mirrors the Buffer/Program
 * refcount pattern. */
static void mglReleaseSyncReference(GLMContext ctx, Sync *sync)
{
    if (!sync) return;
    int prev = atomic_fetch_sub_explicit(&sync->refcount, 1, memory_order_acq_rel);
    if (prev == 1) {
        /* Last reference dropped. Check delete_status with acquire semantics to
         * synchronize with the store in glDeleteSync. */
        GLboolean should_delete = atomic_load_explicit(&sync->delete_status,
                                                        memory_order_acquire);
        if (should_delete) {
            /* glDeleteSync was called: release Metal resources and free. */
            if (ctx) {
                mglRendererReleaseSync(ctx, sync);
            }
            free(sync->debug_label);
            free(sync);
        }
    }
}

typedef struct {
    const void *needle;
    Sync *found;
} MGLSyncLookup;

static void mglFindSyncByPointer(GLuint name, void *data, void *user)
{
    (void)name;
    MGLSyncLookup *lookup = (MGLSyncLookup *)user;
    if (lookup && data == lookup->needle) {
        lookup->found = (Sync *)data;
    }
}

/* Find by pointer identity without dereferencing the caller's handle.  A
 * stale GLsync may already have been freed, so reading sync->name before the
 * membership check is itself unsafe. */
static Sync *mglFindSyncLocked(GLMContext ctx, GLsync handle)
{
    if (!ctx || !handle) {
        return NULL;
    }

    MGLSyncLookup lookup = { handle, NULL };
    mglHashTableForEach(&(ctx->objects.sync_table), mglFindSyncByPointer, &lookup);
    return lookup.found;
}

/* Atomically acquire a sync handle with respect to glDeleteSync.  The table
 * lock covers both pointer lookup and the refcount increment; after this
 * function returns the caller owns one reference and may touch Metal state. */
static Sync *mglAcquireSync(GLMContext ctx, GLsync handle)
{
    if (!ctx || !handle || !ctx->sync_lock_initialized ||
        pthread_mutex_lock(&ctx->sync_lock) != 0) {
        return NULL;
    }

    Sync *sync = mglFindSyncLocked(ctx, handle);
    if (sync && atomic_load_explicit(&sync->refcount, memory_order_acquire) > 0 &&
        !atomic_load_explicit(&sync->delete_status, memory_order_acquire)) {
        atomic_fetch_add_explicit(&sync->refcount, 1, memory_order_relaxed);
    } else {
        sync = NULL;
    }

    (void)pthread_mutex_unlock(&ctx->sync_lock);
    return sync;
}

/* Remove a sync from the name table and mark it deleted while holding the
 * same lock used by mglAcquireSync.  The returned pointer still owns its GL
 * handle reference, which the caller must release. */
static Sync *mglDetachSyncForDelete(GLMContext ctx, GLsync handle)
{
    if (!ctx || !handle || !ctx->sync_lock_initialized ||
        pthread_mutex_lock(&ctx->sync_lock) != 0) {
        return NULL;
    }

    Sync *sync = mglFindSyncLocked(ctx, handle);
    if (sync) {
        deleteHashElement(&(ctx->objects.sync_table), sync->name);
        atomic_store_explicit(&sync->delete_status, GL_TRUE,
                              memory_order_release);
    }

    (void)pthread_mutex_unlock(&ctx->sync_lock);
    return sync;
}

/* Register a fence API operation before touching the context or backend.
 * destroyGLMContext closes this gate and waits for the count to reach zero
 * before freeing either object. */
static GLboolean mglSyncOperationEnter(GLMContext ctx)
{
    if (!ctx || !ctx->sync_lock_initialized ||
        pthread_mutex_lock(&ctx->sync_lock) != 0) {
        return GL_FALSE;
    }

    if (ctx->sync_destroying) {
        (void)pthread_mutex_unlock(&ctx->sync_lock);
        return GL_FALSE;
    }

    ctx->sync_active_ops++;
    (void)pthread_mutex_unlock(&ctx->sync_lock);
    return GL_TRUE;
}

static void mglSyncOperationLeave(GLMContext ctx)
{
    if (!ctx || !ctx->sync_lock_initialized ||
        pthread_mutex_lock(&ctx->sync_lock) != 0) {
        return;
    }

    if (ctx->sync_active_ops != 0) {
        ctx->sync_active_ops--;
    }
    if (ctx->sync_destroying && ctx->sync_active_ops == 0 &&
        ctx->sync_cond_initialized) {
        (void)pthread_cond_signal(&ctx->sync_cond);
    }
    (void)pthread_mutex_unlock(&ctx->sync_lock);
}

GLboolean mglSyncSetDebugLabel(GLMContext ctx, GLsync handle, const GLchar *label,
                               size_t n, GLboolean *oom)
{
    *oom = GL_FALSE;
    if (!ctx || !handle || !ctx->sync_lock_initialized ||
        pthread_mutex_lock(&ctx->sync_lock) != 0) {
        return GL_FALSE;
    }
    Sync *sync = mglFindSyncLocked(ctx, handle);
    if (sync && !mglDebugLabelReplace(&sync->debug_label, label, n)) {
        *oom = GL_TRUE;
        sync = NULL;
    }
    (void)pthread_mutex_unlock(&ctx->sync_lock);
    return sync != NULL ? GL_TRUE : GL_FALSE;
}

GLboolean mglSyncGetDebugLabel(GLMContext ctx, GLsync handle, GLsizei bufSize,
                               GLsizei *length, GLchar *label)
{
    if (!ctx || !handle || !ctx->sync_lock_initialized ||
        pthread_mutex_lock(&ctx->sync_lock) != 0) {
        return GL_FALSE;
    }
    Sync *sync = mglFindSyncLocked(ctx, handle);
    if (sync) {
        mglDebugLabelCopyOut(sync->debug_label, bufSize, length, label);
    }
    (void)pthread_mutex_unlock(&ctx->sync_lock);
    return sync != NULL ? GL_TRUE : GL_FALSE;
}

int isSync(GLMContext ctx, GLsync sync)
{
    /* Membership is checked by pointer identity under the same lock used by
     * mglAcquireSync/mglDetachSyncForDelete.  This is a validity probe only;
     * callers that dereference the handle must use mglAcquireSync instead. */
    if (!ctx || !sync || !ctx->sync_lock_initialized ||
        pthread_mutex_lock(&ctx->sync_lock) != 0) {
        return 0;
    }
    Sync *found = mglFindSyncLocked(ctx, sync);
    (void)pthread_mutex_unlock(&ctx->sync_lock);
    return found != NULL ? 1 : 0;
}

GLsync mglFenceSync(GLMContext ctx, GLenum condition, GLbitfield flags)
{
    Sync *ptr;

    if (!mglSyncOperationEnter(ctx)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return NULL;
    }

    /* GL 4.6 §5.3: condition must be GL_SYNC_GPU_COMMANDS_COMPLETE */
    if (condition != GL_SYNC_GPU_COMMANDS_COMPLETE)
    {
        ERROR_RETURN(GL_INVALID_ENUM);
        mglSyncOperationLeave(ctx);
        return NULL;
    }

    /* GL 4.6 §5.3: flags must be zero */
    if (flags != 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        mglSyncOperationLeave(ctx);
        return NULL;
    }

    ptr = newSync(ctx);
    if (!ptr) {
        mglSyncOperationLeave(ctx);
        return NULL;
    }

    /* In v2, glFenceSync is 100% non-blocking on both GPU and encode thread:
     * allocate a fence ticket, push MGL_PKT_SIGNAL into the packet stream,
     * flush the recorder chunk asynchronously without forcing a mid-frame CB
     * commit, and attach the ticket to the Sync object. */
    if (mglRenderV2PacketPathEnabled() && ctx->fe_recorder) {
        const uint64_t ticket = mglRenderV2AllocFenceTicket();
        if (mglRecPushSignal(ctx->fe_recorder, ticket) == 0) {
            mglRecorderFlush(ctx->fe_recorder);
            mglRendererAttachSyncTimeline(ctx, ptr, ticket);
        } else {
            mglRecorderFlush(ctx->fe_recorder);
            const uint64_t tl_val = mglRenderV2FlushCpuAndGetTimeline();
            if (tl_val > 0u) {
                mglRendererAttachSyncTimeline(ctx, ptr, tl_val);
            } else {
                mglRendererGetSync(ctx, ptr);
                mglFlushCommitEncodedWork(ctx);
            }
        }
    } else {
        mglFlushPendingDraws(ctx);
        mglRendererGetSync(ctx, ptr);
        mglFlushCommitEncodedWork(ctx);
    }

    /* Register in sync_table so destroyGLMContext can release Metal resources.
     * Publication is locked so a concurrent wait cannot observe a half-built
     * entry. */
    if (!ctx->sync_lock_initialized || pthread_mutex_lock(&ctx->sync_lock) != 0) {
        mglRendererReleaseSync(ctx, ptr);
        free(ptr);
        ERROR_RETURN(GL_INVALID_OPERATION);
        mglSyncOperationLeave(ctx);
        return NULL;
    }
    ptr->name = (ctx->misc.sync_name)++;
    insertHashElement(&(ctx->objects.sync_table), ptr->name, ptr);
    (void)pthread_mutex_unlock(&ctx->sync_lock);

    mglSyncOperationLeave(ctx);
    return ptr;
}


GLboolean mglIsSync(GLMContext ctx, GLsync sync)
{
    if (sync == NULL)
    {
        return false;
    }

    if (!mglSyncOperationEnter(ctx)) {
        return GL_FALSE;
    }
    GLboolean result = isSync(ctx, sync);
    mglSyncOperationLeave(ctx);
    return result;
}

void mglDeleteSync(GLMContext ctx, GLsync sync)
{
    if (!mglSyncOperationEnter(ctx)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    Sync *owned = mglDetachSyncForDelete(ctx, sync);
    if (!owned)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        mglSyncOperationLeave(ctx);
        return;
    }

    /* mark for deletion and release the caller's reference. If a
     * concurrent mglClientWaitSync/mglWaitSync holds a reference, the shell
     * survives until the last release frees it. mtl_data is released only in
     * mglReleaseSyncReference (or mglDestroyContextSync for never-deleted
     * syncs at context destroy time). Use release semantics to synchronize
     * with the acquire load in mglReleaseSyncReference. */
    mglReleaseSyncReference(ctx, owned);
    mglSyncOperationLeave(ctx);
}

static void mglSyncEnsureV2Committed(GLMContext ctx, Sync *owned)
{
    if (!mglRenderV2PacketPathEnabled() || !owned) {
        return;
    }
    const uint64_t ticket = mglRendererGetSyncTimelineValue(owned);
    if (ticket != 0u && !mglRenderV2FenceTicketIsCommitted(ticket)) {
        if (ctx && ctx->fe_recorder) {
            mglRecorderFlush(ctx->fe_recorder);
        }
        mglRenderV2Kick();
    }
}

GLenum  mglClientWaitSync(GLMContext ctx, GLsync sync, GLbitfield flags, GLuint64 timeout)
{
    GLenum result = GL_INVALID_VALUE;

    if (!mglSyncOperationEnter(ctx)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return GL_WAIT_FAILED;
    }

    if (flags & ~GL_SYNC_FLUSH_COMMANDS_BIT)
    {
        // CRITICAL FIX: Handle invalid flags gracefully instead of crashing
        fprintf(stderr, "MGL ERROR: Invalid sync flags 0x%x, only GL_SYNC_FLUSH_COMMANDS_BIT allowed\n", flags);
        mglSyncOperationLeave(ctx);
        return GL_INVALID_VALUE;
    }

    Sync *owned = mglAcquireSync(ctx, sync);
    if (!owned)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        mglSyncOperationLeave(ctx);
        return GL_WAIT_FAILED;
    }

    /* GL 4.6 §5.2.2: FLUSH_COMMANDS_BIT flushes the context so the fence can
     * complete. Without this, ClientWait can time out forever (AUDIT-045). */
    if (flags & GL_SYNC_FLUSH_COMMANDS_BIT) {
        mglFlush(ctx);
    }

    /* GL_ALREADY_SIGNALED: the fence had already completed at call time, so no
     * wait is performed. The backend status query reports GL_SIGNALED when the retained
     * command buffer has completed or when there is no CB to wait on. */
    if (mglRendererGetSyncStatus(ctx, owned) == GL_SIGNALED)
    {
        result = GL_ALREADY_SIGNALED;
        goto cleanup;
    }

    /* timeout == 0 is a non-blocking probe: kick v2 encode thread ONLY when
     * the fence's CB has not been committed yet, so polling an already-committed
     * fence (e.g. Sodium) never forces mid-frame CB splits. */
    if (timeout == 0)
    {
        mglSyncEnsureV2Committed(ctx, owned);
        result = GL_TIMEOUT_EXPIRED;
        goto cleanup;
    }

    mglSyncEnsureV2Committed(ctx, owned);

    /* Finite timeout: the backend wait blocks until completion (which has no
     * timeout), so to honor a bounded timeout we poll the non-blocking status
     * with short sleeps up to the timeout, returning GL_TIMEOUT_EXPIRED if the
     * fence does not complete in time. */
    const uint64_t poll_interval_ns = 500000; /* 0.5 ms */
    uint64_t elapsed_ns = 0;

    while (elapsed_ns < timeout)
    {
        if (mglRendererGetSyncStatus(ctx, owned) == GL_SIGNALED)
        {
            result = GL_CONDITION_SATISFIED;
            goto cleanup;
        }

        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = (long)poll_interval_ns;
        nanosleep(&ts, NULL);

        elapsed_ns += poll_interval_ns;
    }

    if (mglRendererGetSyncStatus(ctx, owned) == GL_SIGNALED)
    {
        result = GL_CONDITION_SATISFIED;
        goto cleanup;
    }

    result = GL_TIMEOUT_EXPIRED;

cleanup:
    mglReleaseSyncReference(ctx, owned);
    mglSyncOperationLeave(ctx);
    return result;
}

void mglWaitSync(GLMContext ctx, GLsync sync, GLbitfield flags, GLuint64 timeout)
{
    if (!mglSyncOperationEnter(ctx)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    /* GL 4.6 §5.3: flags must be zero. */
    if (flags != 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        mglSyncOperationLeave(ctx);
        return;
    }

    if (timeout != GL_TIMEOUT_IGNORED) {
        ERROR_RETURN(GL_INVALID_VALUE);
        mglSyncOperationLeave(ctx);
        return;
    }

    Sync *owned = mglAcquireSync(ctx, sync);
    if (!owned)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        mglSyncOperationLeave(ctx);
        return;
    }

    /* The backend blocks on the retained command
     * buffer, satisfying the GL spec requirement that glWaitSync block until the
     * fence's insertion-point-prior commands have completed on the GPU.
     *
     * MGL_SYNC_STRICT: fence wait already performs conservative sync via
     * the same completion wait; no extra strict branch is needed. */
    mglSyncEnsureV2Committed(ctx, owned);
    mglRendererWaitForSync(ctx, owned);

    mglReleaseSyncReference(ctx, owned);
    mglSyncOperationLeave(ctx);
}

void mglGetSynciv(GLMContext ctx, GLsync sync, GLenum pname, GLsizei count, GLsizei *length, GLint *values)
{
    if (!mglSyncOperationEnter(ctx)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        if (length) *length = 0;
        return;
    }
    // CRITICAL FIX: count is the number of elements the caller allocated in values.
    // Per OpenGL spec, only one value is returned per pname. length is an OUTPUT parameter.
    if (!count || count < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        if (length) *length = 0;
        mglSyncOperationLeave(ctx);
        return;
    }
    if (!values) {
        ERROR_RETURN(GL_INVALID_VALUE);
        if (length) *length = 0;
        mglSyncOperationLeave(ctx);
        return;
    }

    Sync *owned = mglAcquireSync(ctx, sync);
    if (!owned)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        if (length) *length = 0;
        mglSyncOperationLeave(ctx);
        return;
    }

    // Only write one value per pname per the OpenGL spec
    switch(pname)
    {
        case GL_OBJECT_TYPE:
            *values = GL_SYNC_FENCE;
            break;

        case GL_SYNC_STATUS:
            *values = mglRendererGetSyncStatus(ctx, owned);
            if (*values == GL_UNSIGNALED) {
                mglSyncEnsureV2Committed(ctx, owned);
            }
            break;

        case GL_SYNC_CONDITION:
            *values = GL_SYNC_GPU_COMMANDS_COMPLETE;
            break;

        case GL_SYNC_FLAGS:
            *values = 0;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            if (length) *length = 0;
            mglReleaseSyncReference(ctx, owned);
            mglSyncOperationLeave(ctx);
            return;
    }

    if (length) *length = 1;

    mglReleaseSyncReference(ctx, owned);
    mglSyncOperationLeave(ctx);
}

void mglTextureBarrier(GLMContext ctx)
{
    if (!ctx) {
        return;
    }
    if (ctx->fe_recorder && mglRenderV2PacketPathEnabled()) {
        (void)mglRecPushMemoryBarrier(ctx->fe_recorder, true, 2u);
    }

    /* GL 4.6 §9.3.1: texels written before the barrier must be visible to
     * later fetches.  Ending the render pass refreshes the sampled RT copies
     * that feedback draws read; no CPU wait is needed. */
    mglRendererTextureBarrier(ctx);
}

void mglMemoryBarrier(GLMContext ctx, GLbitfield barriers)
{
    const GLbitfield valid_barriers =
        GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
        GL_ELEMENT_ARRAY_BARRIER_BIT |
        GL_UNIFORM_BARRIER_BIT |
        GL_TEXTURE_FETCH_BARRIER_BIT |
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
        GL_COMMAND_BARRIER_BIT |
        GL_PIXEL_BUFFER_BARRIER_BIT |
        GL_TEXTURE_UPDATE_BARRIER_BIT |
        GL_BUFFER_UPDATE_BARRIER_BIT |
        GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT |
        GL_FRAMEBUFFER_BARRIER_BIT |
        GL_TRANSFORM_FEEDBACK_BARRIER_BIT |
        GL_ATOMIC_COUNTER_BARRIER_BIT |
        GL_SHADER_STORAGE_BARRIER_BIT;

    if (barriers != GL_ALL_BARRIER_BITS && (barriers & ~valid_barriers))
    {
        // extra bits...
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (!ctx) {
        return;
    }
    if (ctx->fe_recorder && mglRenderV2PacketPathEnabled()) {
        uint32_t scope = 0u;
        if (barriers == GL_ALL_BARRIER_BITS) {
            scope = 3u;
        } else {
            const GLbitfield buf_bits =
                GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                GL_ELEMENT_ARRAY_BARRIER_BIT |
                GL_UNIFORM_BARRIER_BIT |
                GL_COMMAND_BARRIER_BIT |
                GL_PIXEL_BUFFER_BARRIER_BIT |
                GL_BUFFER_UPDATE_BARRIER_BIT |
                GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT |
                GL_TRANSFORM_FEEDBACK_BARRIER_BIT |
                GL_ATOMIC_COUNTER_BARRIER_BIT |
                GL_SHADER_STORAGE_BARRIER_BIT;
            const GLbitfield tex_bits =
                GL_TEXTURE_FETCH_BARRIER_BIT |
                GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                GL_TEXTURE_UPDATE_BARRIER_BIT |
                GL_FRAMEBUFFER_BARRIER_BIT;
            if (barriers & buf_bits) scope |= 1u;
            if (barriers & tex_bits) scope |= 2u;
        }
        if (scope != 0u) {
            (void)mglRecPushMemoryBarrier(ctx->fe_recorder, false, scope);
        }
    }

    /*
     * Metal command buffers provide the actual visibility boundary for compute
     * writes consumed by later GL reads or draws. This conservative barrier
     * gives SSBO/image/texture updates GL ordering semantics until finer-grain
     * encoder hazards are implemented.
     *
     * Compute encoder coverage: MGL does NOT keep a long-lived compute encoder
     * across GL calls — every glDispatchCompute / tessellation dispatch creates
     * a local MTLComputeCommandEncoder via [_currentCommandBuffer
     * computeCommandEncoder] and calls endEncoding() before returning (see
     * mtlDispatchCompute and the TCS/TES dispatch paths in MGLRenderer.m). Thus
     * no open compute encoder exists when mglMemoryBarrier is reached, and the
     * flush path below (mglFlushCommandBuffer -> mtlFlush -> flushCommandBuffer:
     * -> endRenderEncoding + commit + waitUntilCompleted) is sufficient: it
     * commits the current CB (which already contains all encoded compute
     * dispatches) and waits for completion, making compute writes visible to
     * subsequent GL draws/reads. No explicit endComputeEncoding is needed here.
     */
    mglFlushCommandBuffer(ctx);
    /* GL 4.6 §7.13.2: Only CLIENT_MAPPED_BUFFER_BARRIER_BIT (or GL_ALL_BARRIER_BITS
     * / MGL_SYNC_STRICT) makes GPU writes visible to a persistently mapped CPU
     * pointer without another GL API call; every other GL readback / CPU update
     * path (GetBufferSubData, MapBuffer, CopyBufferSubData, GetTexImage,
     * BufferSubData, ClearTexSubImage) either synchronizes on demand or encodes
     * a GPU-ordered blit/pass in the same Metal command buffer.
     *
     * On Metal with default MTLHazardTrackingModeTracked, consecutive encoders
     * within the SAME MTLCommandBuffer are already hardware-synchronized.
     * Ending the active render encoder (without splitting the CB) establishes
     * full GPU visibility across compute/render/blit passes with zero stalls. */
    const GLbitfield cpu_visible_bits =
        GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT;
    if (ctx->sync_strict ||
        barriers == GL_ALL_BARRIER_BITS ||
        (barriers & cpu_visible_bits)) {
        mglRendererFlush(ctx, true);
    } else {
        mglRendererInvalidateRenderPass(ctx);
    }
    /* MGL_SYNC_STRICT: mglFlushCommandBuffer + mtlFlush(ctx, true)
     * (commit + waitUntilCompleted) already ran here, a conservative path
     * that needs no extra strict branch. */

    /* GL 4.6 §7.13.2 TEXTURE_FETCH_BARRIER_BIT: Metal TextureBuffer shares the
     * attached MTLBuffer, so the GPU flush above is sufficient — no packed-2D
     * rebuild.

     * Storage image (imageStore) writes go directly to the GPU Metal texture.
     * Without marking the texture/level as metal_data_authoritative, subsequent
     * glGetTexImage calls read stale CPU cached data (lvl->data) instead of
     * the GPU-written pixels.  Per the GL 4.6 spec, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
     * and GL_TEXTURE_UPDATE_BARRIER_BIT both guarantee that later texture reads
     * observe prior shader image writes, so flip the authoritative flag on
     * every currently-bound image unit's texture here.  The flag is cleared
     * again by any subsequent CPU-side texture upload (glTexSubImage/glTexImage).
     *
     * TEXTURE_BUFFER has no mip faces; imageStores write a TextureBuffer that
     * aliases the attached Buffer, so SyncTextureBufferFromImage is a no-op
     * for that path. */
    GLbitfield image_relevant_bits =
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
        GL_TEXTURE_UPDATE_BARRIER_BIT |
        GL_BUFFER_UPDATE_BARRIER_BIT |
        GL_COMMAND_BARRIER_BIT |
        GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
        GL_ELEMENT_ARRAY_BARRIER_BIT |
        GL_TEXTURE_FETCH_BARRIER_BIT;
    if (barriers == GL_ALL_BARRIER_BITS || (barriers & image_relevant_bits))
    {
        GLuint max_units = (ctx->state.var).max_image_units;
        for (GLuint i = 0; i < max_units && i < TEXTURE_UNITS; i++) {
            ImageUnit *iu = &(ctx->state.image_units)[i];
            Texture *tex = iu->tex;
            if (!tex) {
                continue;
            }
            if (tex->target == GL_TEXTURE_BUFFER) {
                tex->metal_data_authoritative = GL_TRUE;
                mglRendererSyncTextureBufferFromImage(ctx, tex);
                continue;
            }
            if (!tex->faces[0].levels) {
                continue;
            }
            if (iu->level >= (GLint)tex->num_levels) {
                continue;
            }
            tex->metal_data_authoritative = GL_TRUE;
            tex->faces[0].levels[iu->level].metal_data_authoritative = GL_TRUE;
            mglRendererFlushImageUnitSlice(ctx, i);
        }
    }
}

void mglMemoryBarrierByRegion(GLMContext ctx, GLbitfield barriers)
{
    const GLbitfield valid_barriers =
        GL_ATOMIC_COUNTER_BARRIER_BIT |
        GL_FRAMEBUFFER_BARRIER_BIT |
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
        GL_SHADER_STORAGE_BARRIER_BIT |
        GL_TEXTURE_FETCH_BARRIER_BIT |
        GL_UNIFORM_BARRIER_BIT;

    /* GL 4.5+ / ES 3.1: ALL_BARRIER_BITS is legal; any other bits outside
     * the region set are INVALID_VALUE (CTS basic-api-barrier-byRegion). */
    if (barriers != GL_ALL_BARRIER_BITS && (barriers & ~valid_barriers))
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    mglMemoryBarrier(ctx, barriers);
}
