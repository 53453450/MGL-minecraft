/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_renderer_ports.c — C ports of renderer accessors (ObjC-zeroing T4).
 *
 * mglRendererAttachmentTextureFor() is the exact behaviour of the Objective-C
 * -[MGLRenderer framebufferAttachmentTexture:] it replaced: a renderbuffer
 * attachment resolves through rbo->tex, a texture attachment through the cached
 * buf.tex or a findTexture() lookup that is then cached, and both a NULL
 * attachment and an attachment without a texture are reported on stderr.
 * -[MGLRenderer framebufferAttachmentTexture:] forwards here, so the ~27 ObjC
 * call sites keep their behaviour.
 */

#include "mgl_renderer_ports.h"
#include "mgl_gpu_recovery.h"
#include <stdatomic.h>
#include "mgl_render_api_command.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_query.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_renderer_backend.h" /* mglRendererBackendGetDevice, sampler cache */
#include "mgl_texture_sampler.h"  /* mglTextureCreateSamplerForTexParam */
#include "draw_command.h"         /* MGLDrawCommand */
#include "error.h"                /* mglDispatchError */

#include <stdint.h>
#include <stdio.h>
#include "mgl_buffer_backend.h"

/* Defined in textures.c (C); declared here like framebuffers.c does. */
extern Texture *findTexture(GLMContext ctx, GLuint texture);

Texture *mglRendererAttachmentTextureFor(GLMContext ctx, FBOAttachment *att)
{
    Texture *tex = NULL;

    if (!att) {
        fprintf(stderr,
                "MGL ERROR: framebufferAttachmentTexture called with NULL attachment\n");
        return NULL;
    }

    if (mglRenderTargetIsRenderbuffer((uint32_t)att->textarget)) {
        if (att->buf.rbo) {
            tex = att->buf.rbo->tex;
        }
    } else {
        tex = att->buf.tex;
        if (!tex && att->texture != 0 && ctx) {
            tex = findTexture(ctx, att->texture);
            if (tex) {
                att->buf.tex = tex;
            }
        }
    }
    if (!tex && (att->textarget != 0 || att->texture != 0)) {
        static _Atomic uint32_t s_warn_count = 0;
        uint32_t n = atomic_fetch_add_explicit(&s_warn_count, 1u,
                                               memory_order_relaxed);
        if (n < 16u) {
            fprintf(stderr,
                    "MGL WARN: framebuffer attachment has no texture (target=0x%x)\n",
                    (unsigned)att->textarget);
        }
    }

    return tex;
}

/* The manager's command state, reached through the state areas.  Replaces the
 * former mglRendererCommandStatePort wrapper (the areas already carry the
 * pointer, so the shim does not need an entry point of its own). */
const MGLCommandState *mglRendererCommandStateFor(void *renderer)
{
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    return areas.command;
}

/* === processBuffer ======================================================= */

extern int mglRenderUpdateDirtyBuffer(Buffer *ptr, char *err, size_t errcap);
extern int mglRenderBindBufferStorage(Buffer *buffer, char *err, size_t errcap);

int mglRendererProcessBuffer(void *renderer, Buffer *buffer)
{
    if (!buffer) {
        fprintf(stderr, "MGL Error: processBuffer failed\n");
        return 0;
    }

    if (mglBufferMetalStore(buffer) == NULL) {
        /* The bind takes METAL_LOCK, so it stays the shim port. */
        mglRendererBindMTLBuffer(renderer, buffer);
        if (mglBufferMetalStore(buffer) == NULL) {
            return 0;
        }
    }

    if (mglBufferHasPendingUpdate(buffer)) {
        char error[256] = {0};
        int result = mglRenderUpdateDirtyBuffer(buffer, error, sizeof(error));
        if (result != MGL_RENDER_BUFFER_OPERATION_HANDLED) {
            fprintf(stderr,
                    "MGL BUFFER ERROR: Metal-cpp dirty update failed buffer=%u: %s\n",
                    buffer ? (unsigned)buffer->name : 0u,
                    error[0] ? error : "?");
            return 0;
        }
    }

    return 1;
}

/* Body of the former -[MGLRenderer bindMTLBuffer:] (+ its Locked half).
 * METAL_LOCK() is only MGL_ASSERT_GL_THREAD() (the mutex was removed long ago),
 * so the whole bind is C: mglRenderBindBufferStorage plus the same diagnostic. */
void mglRendererBindMTLBuffer(void *renderer, Buffer *buffer)
{
    (void)renderer;
    char bindError[256] = {0};
    int bindResult = mglRenderBindBufferStorage(buffer, bindError, sizeof(bindError));
    if (bindResult != MGL_RENDER_BUFFER_BOUND) {
        fprintf(stderr, "MGL ERROR: Metal-cpp buffer bind failed buffer=%u: %s\n",
                buffer ? (unsigned)buffer->name : 0u,
                bindError[0] ? bindError : "?");
    }
}

/* ---- setter ports ---------------------------------------------------------- */

void mglRendererSetCommandBufferHasWork(void *renderer, int has_work)
{
    MGLRendererStateAreas areas; /* C5-EXEMPT: writes through the areas */
    mglRendererFillStateAreas(renderer, &areas);
    if (areas.batching) {
        areas.batching->currentCommandBufferHasWork = has_work ? 1u : 0u;
    }
}

void mglRendererRequestDeviceReset(void *renderer)
{
    MGLRendererStateAreas areas; /* C5-EXEMPT: writes through the areas */
    mglRendererFillStateAreas(renderer, &areas);
    if (areas.core) {
        atomic_store_explicit(&areas.core->deviceResetRequested, true,
                              memory_order_release);
    }
}

int mglRendererConsumeDeviceReset(void *renderer)
{
    MGLRendererStateAreas areas; /* C5-EXEMPT: writes through the areas */
    mglRendererFillStateAreas(renderer, &areas);
    return areas.core &&
           atomic_exchange_explicit(&areas.core->deviceResetRequested, false,
                                    memory_order_acq_rel);
}

void mglRendererSetDefaultDrawableWritten(void *renderer, int written)
{
    MGLRendererStateAreas areas; /* C5-EXEMPT: writes through the areas */
    mglRendererFillStateAreas(renderer, &areas);
    if (areas.core) {
        areas.core->defaultDrawableWrittenSinceLastSwap = written ? 1u : 0u;
    }
}

