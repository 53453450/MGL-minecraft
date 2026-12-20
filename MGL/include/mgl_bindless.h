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
    GLboolean is_image; /* GL_TRUE when allocated via glGetImageHandleARB */
} MGLBindlessSlot;

enum {
    kMGLBindlessFlagCube  = 1u << 0,
    kMGLBindlessFlagDepth = 1u << 1,
    kMGLBindlessFlagImage = 1u << 2,
};

typedef struct MGLBindlessState {
    MGLBindlessSlot slots[kMGLBindlessHeapCapacity];
    GLuint next_generation; /* non-zero; bumped per allocation */
    GLuint resident_count;
    GLuint max_slot_used;   /* high-water mark + 1 of allocated slots */
    uint64_t resident_epoch;
} MGLBindlessState;

/* Handle layout: low bits = slot, high 32 bits = generation. */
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
/* Build/publish the immutable bindless argument buffer and update the Metal
 * 3.2 MTLResidencySet on the GL thread so the encode thread never touches
 * GL-thread hash tables or rebuilds the heap per render pass. */
void mglBindlessPublishSnapshot(GLMContext ctx);
/* Gather backend texture/sampler handles and kind flags for every resident
 * bindless slot so L1_backend/mgl_bindless_heap.cpp stays independent of
 * GLMContext internals. */
void mglBindlessGatherResidentHandles(GLMContext ctx, void *renderer,
                                      void **tex_handles_out,
                                      void **smp_handles_out,
                                      uint8_t *flags_out,
                                      unsigned capacity);
uint32_t mglBindlessResidentCount(GLMContext ctx);
uint64_t mglBindlessResidentEpoch(GLMContext ctx);

GLuint64 mglGetTextureHandleARB(GLMContext ctx, GLuint texture);
GLuint64 mglGetTextureSamplerHandleARB(GLMContext ctx, GLuint texture,
                                       GLuint sampler);
void mglMakeTextureHandleResidentARB(GLMContext ctx, GLuint64 handle);
void mglMakeTextureHandleNonResidentARB(GLMContext ctx, GLuint64 handle);
GLboolean mglIsTextureHandleResidentARB(GLMContext ctx, GLuint64 handle);

GLuint64 mglGetImageHandleARB(GLMContext ctx, GLuint texture, GLint level,
                              GLboolean layered, GLint layer, GLenum format);
void mglMakeImageHandleResidentARB(GLMContext ctx, GLuint64 handle,
                                   GLenum access);
void mglMakeImageHandleNonResidentARB(GLMContext ctx, GLuint64 handle);
GLboolean mglIsImageHandleResidentARB(GLMContext ctx, GLuint64 handle);

void mglUniformHandleui64ARB(GLMContext ctx, GLint location, GLuint64 value);
void mglUniformHandleui64vARB(GLMContext ctx, GLint location, GLsizei count, const GLuint64 *value);
void mglProgramUniformHandleui64ARB(GLMContext ctx, GLuint program, GLint location, GLuint64 value);
void mglProgramUniformHandleui64vARB(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint64 *value);
void mglVertexAttribL1ui64ARB(GLMContext ctx, GLuint index, GLuint64EXT x);
void mglVertexAttribL1ui64vARB(GLMContext ctx, GLuint index, const GLuint64EXT *v);
void mglGetVertexAttribLui64vARB(GLMContext ctx, GLuint index, GLenum pname, GLuint64EXT *params);

void mglBindlessHeapCacheShutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BINDLESS_H */
