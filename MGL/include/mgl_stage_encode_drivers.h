/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_stage_encode_drivers.h — the vertex/fragment stage binding drivers moved
 * out of MGLRenderer+BindingState.m (P0-1, log 131).
 *
 *   -bindVertexBuffersToCurrentRenderEncoder:  -> mglStageEncodeBindVertexBuffers
 *   -bindVertexAttributesFromVAO:…             -> mglStageEncodeBindVertexAttributes
 *   -bindPointSizeParamsIfNeeded:…             -> mglStageEncodeBindPointSizeParams
 *   -bindFragmentBuffersToCurrentRenderEncoder:-> mglStageEncodeBindFragmentBuffers
 *   -finalizeStageBufferPresentMask:…          -> mglStageEncodeFinalizePresentMask
 *
 * The vertex and fragment drivers replace the shell ports
 * mglRendererBindVertexBuffersToCurrentRenderEncoderPort and
 * mglRendererBindFragmentBuffersToCurrentRenderEncoderPort (retired in the same
 * cut), so the C draw host calls these entries directly.
 */

#ifndef MGL_STAGE_ENCODE_DRIVERS_H
#define MGL_STAGE_ENCODE_DRIVERS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "glm_context.h"         /* GLMContext */
#include "mgl_encode_context.h"  /* MGLEncodeContext */
#include "mgl_render_fwd.h"
#include "mgl_types_buffer.h"    /* MAX_BINDABLE_BUFFERS */
#include "mgl_types_program.h"   /* Program */
#include "mgl_render_api_binding.h"
#include "mgl_binding_stage.h" /* MGLStageBindingCopyBackList */
#include "mgl_render_api_command.h"
#include "mgl_binding_stage.h"
#include "mgl_types_texture.h"  /* Texture */
#include "mgl_types_framebuffer.h"


#ifdef __cplusplus
extern "C" {
#endif

/* Vertex stage: mapped buffers, VAO attributes, fallback fill and the
 * present-mask finalize. */
bool mglStageEncodeBindVertexBuffers(void *renderer,
                                     const MGLEncodeContext *enc_ctx);

/* Fragment stage: mapped buffers, fallback fill and the present-mask finalize. */
bool mglStageEncodeBindFragmentBuffers(void *renderer,
                                       const MGLEncodeContext *enc_ctx);


/* --- Merged from mgl_stage_buffer_bind.h --- */
/* Bind one stage's mapped buffers.  Returns false when the validated buffer
 * lookup or the copy-back recording failed — the same failures the method
 * reported. */
bool mglBindingStateBindStageBufferMapEntries(
    void *renderer, int shader_stage, int is_fragment, BufferMapList *map_list,
    bool *any_binding_present, bool *base_binding_present,
    const bool *attrib_binding_reserved, const MGLEncodeContext *enc_ctx,
    MGLRenderBindingSnapshot *binding_snapshot, uint8_t *byte_scratch,
    size_t *byte_scratch_used, size_t byte_scratch_capacity, int use_snapshot,
    uint32_t max_metal_slots, int allow_isolate_when_gpu,
    int needs_copy_back_on_isolate);

/* Fill every unbound slot of one stage with the backend's fallback buffer.
 * The all-slot fill is unconditional: the ObjC constant that used to gate it
 * (kMGLEnableVertexAllSlotFallback) was always YES. */
void mglBindingStateBindStageFallbackBuffers(
    void *renderer, int shader_stage, int is_fragment, Program *active_program,
    bool *any_binding_present, bool *base_binding_present,
    const MGLEncodeContext *enc_ctx, MGLRenderBindingSnapshot *binding_snapshot,
    int use_snapshot, uint32_t max_metal_slots);

/* --- Merged from mgl_stage_copy_back.h --- */
/* Record one copy-back slot and flush the whole list (P0-1, log 159). */
bool mglRecordStageBindingCopyBack(void *renderer,
                                   MGLStageBindingCopyBackList *copy_backs,
                                   size_t index, void *temporary,
                                   void *destination,
                                   Buffer *destination_buffer,
                                   size_t destination_offset, size_t length);
bool mglFlushStageBindingCopyBacks(void *renderer,
                                   MGLStageBindingCopyBackList *copy_backs,
                                   int require_cpu_visibility);

void mglClearStageBindingCopyBacks(void *renderer,
                                   MGLStageBindingCopyBackList *copy_backs);
void mglClearStageBindingCopyBackAtIndex(void *renderer,
                                         MGLStageBindingCopyBackList *copy_backs,
                                         size_t index);

/* --- Merged from mgl_compute_bind.h --- */
/* Bind the stage's buffer maps either straight to `encoder` or into `plan`
 * (exactly one of the two is used; `encoder` may be NULL when a plan is given).
 * `temporaries` is the keep-alive set from mglRendererTemporariesCreate. */
bool mglComputeBindBuffersToEncoder(void *renderer, int stage, void *encoder,
                                    MGLStageBindingCopyBackList *copy_backs,
                                    MGLRenderComputeExecutionPlan *plan,
                                    void *temporaries);

/* Bind the stage's sampled/storage textures and their samplers, with the same
 * encoder/plan rule and the same keep-alive set.  This also clears
 * DIRTY_TEX_BINDING | DIRTY_SAMPLER | DIRTY_IMAGE_UNIT_STATE. */
bool mglComputeBindTexturesToEncoder(void *renderer, int stage, void *encoder,
                                     MGLRenderComputeExecutionPlan *plan,
                                     void *temporaries);

/* --- Merged from mgl_storage_image_bind.h --- */
/* Bind (or ensure) one stage's storage images.  Returns false on the same
 * failures the method reported. */
bool mglBindingStateBindStorageImagesForStage(void *renderer, int shader_stage,
                                              Program *program,
                                              uint32_t metal_bind_stage);

/* Bind the storage images of the vertex pair (vertex/TES + fragment). */
bool mglBindingStateBindStorageImagesForVertexProgram(void *renderer,
                                                      Program *vertex_program,
                                                      Program *fragment_program);

/* --- Merged from mgl_sampled_sampler.h --- */
/* Bind every texture/sampler/storage-image the current encoder needs (the
 * whole per-encoder binding pass).  Was -bindTexturesToCurrentRenderEncoder:;
 * replaces mglRendererBindTexturesToCurrentRenderEncoderPort (log 157). */
bool mglBindTexturesToCurrentRenderEncoder(void *renderer,
                                           const MGLEncodeContext *enc_ctx);

/* Bind every sampled texture of one stage (gate plan, depth recovery, RT copy
 * plan, compat fallback, sampler materialize, resource queueing, diagnostics).
 * Was -bindSampledTexturesForStage:isFragmentStage:….  Returns false when the
 * caller must abandon the stage. */
bool mglSampledBindTexturesForStage(
    void *renderer, int shader_stage, int is_fragment, Program *program,
    GLuint program_name, GLuint vertex_program_name,
    GLuint fragment_program_name, void *default_sampler, uint64_t bind_call,
    int trace_bind, GLuint *bound_count, GLuint *fallback_count,
    GLuint *nil_count, GLuint *sampler_count, GLuint *sampled_count_out);

/* Sampled-binding diagnostics emission (focused/trace-file logs + readback
 * trace).  Was -emitSampledDiagPortsForProgram:stage:…. */
void mglSampledEmitDiagPorts(
    void *renderer, Program *program, const char *stage, int stage_is_fragment,
    const char *sampled_name, GLuint program_binding, GLuint texture_unit,
    MGLShaderResource *sampled_resource, Texture *ptr, void *texture,
    void *sampler, int used_fallback, uint32_t expected_type,
    uint32_t lookup_type, uint64_t bind_call, GLuint program_name,
    GLuint vertex_program_name, GLuint fragment_program_name,
    void *direct_texture_for_trace, uint64_t *focused_counter,
    uint64_t *trace_file_counter);

/* Separate samplers (fragment) plus array-element textures/samplers for both
 * stages.  Was -bindSeparateSamplersAndArrayTextures:fragmentProgram:
 * fragmentProgramName:vertexProgramName:defaultSampler:bindCall:traceBind:
 * separateSamplerCount:boundSeparateSamplers:.  Returns false when the caller
 * must abandon the stage. */
bool mglSampledBindSeparateSamplersAndArrayTextures(
    void *renderer, Program *vertex_program, Program *fragment_program,
    GLuint fragment_program_name, GLuint vertex_program_name,
    void *default_sampler, uint64_t bind_call, int trace_bind,
    GLuint *separate_sampler_count, GLuint *bound_separate_samplers);

/* Compat fallback plan for a sampled texture whose type/kind does not match the
 * shader.  Was -applySampledCompatFallbackPlan:texture:expectedType:
 * expectedKind:stage:programName:spirvBinding:sampleProgram:usedFallbackOut:.
 * Returns a BORROWED handle (the passed texture, or the cached fallback
 * texture) — the method's +0 `id` return. */
void *mglSampledCompatFallbackPlan(void *renderer, Texture *ptr, void *texture,
                                   uint32_t expected_type, uint32_t expected_kind,
                                   const char *stage, GLuint program_name,
                                   GLuint program_binding, void *sample_program,
                                   int *used_fallback_out);

void *mglSampledSamplerMaterialize(void *renderer, Texture *ptr,
                                   GLuint texture_unit, void *default_sampler,
                                   int force_default, GLuint sampler_target,
                                   GLuint program_name, GLuint program_binding,
                                   const char *stage, void *texture);

/* --- Merged from mgl_attachment_binding.h --- */
/* Bind one attachment's texture (marks it a render target for draw buffers).
 * Returns 0 when the Metal bind failed.  A missing texture is not an error. */
int mglRendererBindFramebufferTexture(void *renderer, FBOAttachment *attachment,
                                      int is_draw_buffer);

/* Bind every attachment of `fbo`.  Returns 0 on a NULL/invalid framebuffer, or
 * when one attachment fails to bind. */
int mglRendererBindFramebufferAttachmentTextures(void *renderer,
                                                 Framebuffer *fbo);

#ifdef __cplusplus
}
#endif

#endif /* MGL_STAGE_ENCODE_DRIVERS_H */
