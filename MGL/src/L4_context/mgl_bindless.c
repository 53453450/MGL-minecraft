/* SPDX-License-Identifier: LGPL-3.0-only */

#include "mgl_bindless.h"

#include "glm_context.h"
#include "mgl_texture_backend.h"
#include "mgl_texture_bind.h"
#include "mgl_sampler_backend.h"
#include "mgl_texture_sampler.h"

#include <string.h>

extern Texture *findTexture(GLMContext ctx, GLuint texture);
extern Sampler *findSampler(GLMContext ctx, GLuint sampler);

void mglBindlessStateInit(MGLBindlessState *state)
{
    if (!state) {
        return;
    }
    memset(state, 0, sizeof(*state));
    state->next_generation = 1u;
}

void mglBindlessForgetTexture(GLMContext ctx, GLuint texture)
{
    if (!ctx || texture == 0u) {
        return;
    }
    for (GLuint i = 0; i < kMGLBindlessHeapCapacity; i++) {
        MGLBindlessSlot *slot = &ctx->bindless.slots[i];
        if (slot->texture != texture) {
            continue;
        }
        if (slot->resident && ctx->bindless.resident_count > 0u) {
            ctx->bindless.resident_count--;
        }
        memset(slot, 0, sizeof(*slot));
    }
}

static MGLBindlessSlot *mglBindlessLookup(GLMContext ctx, GLuint64 handle)
{
    if (!ctx || handle == 0ull) {
        return NULL;
    }
    const GLuint slot_index = mglBindlessHandleSlot(handle);
    const GLuint generation = mglBindlessHandleGeneration(handle);
    MGLBindlessSlot *slot = &ctx->bindless.slots[slot_index];
    if (slot->texture == 0u || slot->generation != generation) {
        return NULL;
    }
    return slot;
}

static GLuint64 mglBindlessAllocHandle(GLMContext ctx, GLuint texture,
                                       GLuint sampler)
{
    /* Reuse an existing (texture, sampler) handle. */
    for (GLuint i = 0; i < kMGLBindlessHeapCapacity; i++) {
        MGLBindlessSlot *slot = &ctx->bindless.slots[i];
        if (slot->texture == texture && slot->sampler == sampler &&
            slot->generation != 0u) {
            return mglBindlessMakeHandle(i, slot->generation);
        }
    }

    GLuint free_slot = kMGLBindlessHeapCapacity;
    for (GLuint i = 0; i < kMGLBindlessHeapCapacity; i++) {
        if (ctx->bindless.slots[i].texture == 0u) {
            free_slot = i;
            break;
        }
    }
    if (free_slot >= kMGLBindlessHeapCapacity) {
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, 0ull);
    }

    GLuint gen = ctx->bindless.next_generation++;
    if (gen == 0u) {
        gen = ctx->bindless.next_generation++;
    }
    MGLBindlessSlot *slot = &ctx->bindless.slots[free_slot];
    slot->texture = texture;
    slot->sampler = sampler;
    slot->generation = gen;
    slot->resident = GL_FALSE;
    return mglBindlessMakeHandle(free_slot, gen);
}

GLuint64 mglGetTextureHandleARB(GLMContext ctx, GLuint texture)
{
    if (!ctx) {
        return 0ull;
    }
    Texture *tex = findTexture(ctx, texture);
    if (!tex) {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, 0ull);
    }
    /* ARB_bindless_texture: handle requires immutable storage. */
    if (!tex->immutable_storage) {
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, 0ull);
    }
    return mglBindlessAllocHandle(ctx, texture, 0u);
}

GLuint64 mglGetTextureSamplerHandleARB(GLMContext ctx, GLuint texture,
                                       GLuint sampler)
{
    if (!ctx) {
        return 0ull;
    }
    Texture *tex = findTexture(ctx, texture);
    if (!tex) {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, 0ull);
    }
    if (!tex->immutable_storage) {
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, 0ull);
    }
    if (sampler != 0u && !findSampler(ctx, sampler)) {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, 0ull);
    }
    return mglBindlessAllocHandle(ctx, texture, sampler);
}

void mglMakeTextureHandleResidentARB(GLMContext ctx, GLuint64 handle)
{
    if (!ctx) {
        return;
    }
    MGLBindlessSlot *slot = mglBindlessLookup(ctx, handle);
    if (!slot) {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }
    if (slot->resident) {
        return;
    }

    Texture *tex = findTexture(ctx, slot->texture);
    if (!tex) {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }
    if (slot->sampler != 0u && !findSampler(ctx, slot->sampler)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    /* Ensure Metal texture exists so draw-time heap encode can read GPU IDs. */
    void *renderer = ctx->platform_renderer_shell;
    if (renderer && !mglTextureMtl(tex)) {
        if (!mglRendererBindMTLTexture(renderer, tex)) {
            ERROR_RETURN(GL_OUT_OF_MEMORY);
        }
    }
    if (!mglTextureSamplerState(tex)) {
        void *smp = mglTextureCreateSamplerForTexParam(&tex->params, tex->target);
        if (smp) {
            mglTextureBackendEnsure(tex)->sampler_state = smp;
        }
    }
    if (slot->sampler != 0u) {
        Sampler *samp = findSampler(ctx, slot->sampler);
        if (samp && !mglSamplerBackendState(samp)) {
            void *smp = mglTextureCreateSamplerForTexParam(&samp->params,
                                                          tex->target);
            if (smp) {
                mglSamplerBackendSetState(samp, smp);
            }
        }
    }

    slot->resident = GL_TRUE;
    ctx->bindless.resident_count++;
}

void mglMakeTextureHandleNonResidentARB(GLMContext ctx, GLuint64 handle)
{
    if (!ctx) {
        return;
    }
    MGLBindlessSlot *slot = mglBindlessLookup(ctx, handle);
    if (!slot) {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }
    if (!slot->resident) {
        return;
    }
    slot->resident = GL_FALSE;
    if (ctx->bindless.resident_count > 0u) {
        ctx->bindless.resident_count--;
    }
}

GLboolean mglIsTextureHandleResidentARB(GLMContext ctx, GLuint64 handle)
{
    MGLBindlessSlot *slot = mglBindlessLookup(ctx, handle);
    return (slot && slot->resident) ? GL_TRUE : GL_FALSE;
}
