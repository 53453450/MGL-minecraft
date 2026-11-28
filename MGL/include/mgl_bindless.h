/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BINDLESS_H
#define MGL_BINDLESS_H

/*
 * ARB_bindless_texture host state: 64-bit handles index a per-context
 * BindlessHeap slot (shader does handle & (capacity-1)).  Resident slots are
 * encoded into an air.indirect_buffer each draw.
 */

#include <GL/glcorearb.h>
#include "mgl_buffer_slots.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GLMContextRec_t *GLMContext;
struct Program_t;
struct Texture_t;

typedef struct MGLBindlessSlot {
    GLuint texture;   /* GL texture name; 0 = free */
    GLuint sampler;   /* 0 = texture's own sampler params */
    GLuint generation;
    GLboolean resident;
} MGLBindlessSlot;

typedef struct MGLBindlessState {
    MGLBindlessSlot slots[kMGLBindlessHeapCapacity];
    GLuint next_generation; /* non-zero; bumped per allocation */
    GLuint resident_count;
} MGLBindlessState;

/* Handle layout: low 6 bits = slot, high 32 bits = generation. */
static inline GLuint mglBindlessHandleSlot(GLuint64 handle)
{
    return (GLuint)(handle & (GLuint64)(kMGLBindlessHeapCapacity - 1u));
}

static inline GLuint mglBindlessHandleGeneration(GLuint64 handle)
{
    return (GLuint)(handle >> 32);
}

static inline GLuint64 mglBindlessMakeHandle(GLuint slot, GLuint generation)
{
    return ((GLuint64)generation << 32) | (GLuint64)(slot & (kMGLBindlessHeapCapacity - 1u));
}

void mglBindlessStateInit(MGLBindlessState *state);
void mglBindlessForgetTexture(GLMContext ctx, GLuint texture);
/* Gather backend texture/sampler handles for every resident bindless slot so
 * L1_backend/mgl_bindless_heap.cpp stays independent of GLMContext internals. */
void mglBindlessGatherResidentHandles(GLMContext ctx, void *renderer,
                                      void **tex_handles_out,
                                      void **smp_handles_out,
                                      unsigned capacity);

GLuint64 mglGetTextureHandleARB(GLMContext ctx, GLuint texture);
GLuint64 mglGetTextureSamplerHandleARB(GLMContext ctx, GLuint texture,
                                       GLuint sampler);
void mglMakeTextureHandleResidentARB(GLMContext ctx, GLuint64 handle);
void mglMakeTextureHandleNonResidentARB(GLMContext ctx, GLuint64 handle);
GLboolean mglIsTextureHandleResidentARB(GLMContext ctx, GLuint64 handle);

/* Encode resident GPU resource IDs into BindlessHeap and bind slot 11 for
 * every linked stage that compiled with GL_ARB_bindless_texture.  Returns 0
 * on success, -1 on failure. */
int mglRenderBindBindlessHeap(void *renderer, GLMContext ctx,
                              struct Program_t *vertex_program,
                              struct Program_t *fragment_program);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BINDLESS_H */
