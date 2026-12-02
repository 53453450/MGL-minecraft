/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holder.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

/*
 * mgl_dirty_bits.h — the authoritative MGLGlMachineState dirty-bit masks.
 *
 * Single source (STATE_MACHINE_REVIEW 4.2 / M0): included by mgl_types_state.h
 * (renderer-facing consumers, MGLGlMachineState.dirty_bits) and pure-C state/plan TUs.
 *
 * Deliberately dependency-free: no GL types, no other MGL headers, so pure-C
 * plan/invariant TUs can include it standalone.
 *
 * Numbering convention: existing bits 0..14 remain stable; append any new
 * dirty-domain bits before maxDirtyState (bits 15..30 are available) rather
 * than renumbering earlier entries.
 */

#ifndef MGL_DIRTY_BITS_H
#define MGL_DIRTY_BITS_H

#ifdef __cplusplus
extern "C" {
#endif

enum {
    dirtyVAO = 0,
    dirtyState,
    dirtyBuffer,
    dirtyTexture,
    dirtyTexParam,
    dirtyTexBinding,
    dirtySampler,
    dirtyShader,
    dirtyProgram,
    dirtyFBO,
    dirtyDrawable,
    dirtyRenderState,
    dirtyAlphaState,
    dirtyImageUnit,
    dirtyBufferBase,
    maxDirtyState,
    dirtyAllBit = 31
};

#define DIRTY_VAO       (0x1 << dirtyVAO)
#define DIRTY_STATE     (0x1 << dirtyState)
#define DIRTY_BUFFER    (0x1 << dirtyBuffer)
#define DIRTY_TEX       (0x1 << dirtyTexture)
#define DIRTY_TEX_PARAM   (0x1 << dirtyTexParam)
#define DIRTY_TEX_BINDING (0x1 << dirtyTexBinding)
#define DIRTY_SAMPLER (0x1 << dirtySampler)
#define DIRTY_SHADER    (0x1 << dirtyShader)
#define DIRTY_PROGRAM   (0x1 << dirtyProgram)
#define DIRTY_FBO       (0x1 << dirtyFBO)
/* DIRTY_DRAWABLE: written by createGLMContext sRGB path (glm_context.c).
 * DIRTY_SHADER: also used on Shader_t.dirty_bits (shaders.c); MGLGlMachineState restore
 * plans do not fold either bit (STATE_DATAFLOW T8 — keep, do not delete). */
#define DIRTY_DRAWABLE      (0x1 << dirtyDrawable)
#define DIRTY_RENDER_STATE  (0x1 << dirtyRenderState)
#define DIRTY_ALPHA_STATE   (0x1 << dirtyAlphaState)
#define DIRTY_IMAGE_UNIT_STATE   (0x1 << dirtyImageUnit)
#define DIRTY_BUFFER_BASE_STATE   (0x1 << dirtyBufferBase)
#define DIRTY_ALL_BIT   ((unsigned)0x1 << dirtyAllBit)    // so we know the dirty all was set.
#define DIRTY_ALL       (0xFFFFFFFF)

/* Structural bound: all domain bits must fit below DIRTY_ALL_BIT (bit 31). */
_Static_assert(maxDirtyState <= dirtyAllBit,
               "MGLGlMachineState dirty bits overflow into DIRTY_ALL_BIT");

#ifdef __cplusplus
}
#endif

#endif /* MGL_DIRTY_BITS_H */
