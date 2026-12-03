/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_tess_dispatch.h — the TCS dispatch entry moved out of
 * MGLRenderer+Tessellation.m (P0-1, log 126).
 *
 * It replaces the Objective-C method
 * -[MGLRenderer(Tessellation) dispatchTessControlShader:program:contract:] and
 * the shell port mglRendererDispatchTessControlShaderPort that forwarded to it
 * (retired in the same cut), so the C draw host calls this function directly.
 */

#ifndef MGL_TESS_DISPATCH_H
#define MGL_TESS_DISPATCH_H

#include <stdbool.h>

#include "glm_context.h"        /* GLMContext */
#include "mgl_air_tess_abi.h"   /* MGLAIRTessDrawContract */
#include "mgl_types_program.h"  /* Program */

#include "mgl_draw_tess.h"
#include "mgl_render_api_command.h"
#include <stddef.h>
#include <stdint.h>
#include "mgl_binding_stage.h"   /* MGLStageBindingCopyBackList */
#include "mgl_size_constants.h"  /* kMGLMaxBufferSlots */
#include "mgl_types_buffer.h"    /* Buffer, BufferMapList */


#ifdef __cplusplus
extern "C" {
#endif

/* Runs the TCS kernel as a compute dispatch.  Returns true when the dispatch
 * was encoded; every failure path reports on stderr exactly like the method. */
bool mglTessDispatchControlShader(void *renderer, GLMContext glm_ctx,
                                  Program *tcs_program,
                                  const MGLAIRTessDrawContract *contract);

/* Isolines / point-mode TES expanded by the AIR TES compute kernel, one
 * dispatch per patch.  Was -dispatchAIRTessEvalCompute:program:contract:
 * patchCount:instanceCount:baseInstance: (log 128). */
bool mglTessDispatchAIRTessEvalCompute(
    void *renderer, GLMContext glm_ctx, Program *tes_program,
    const MGLAIRTessDrawContract *contract, GLuint patch_count,
    GLsizei instance_count, GLuint base_instance);

/* Isolines / point-mode TES as a render vertex function: the CPU domain
 * expansion seeds TessCoord records once, then the render encoder replays a
 * per-patch drawPrimitives with the TES compiled as the vertex stage.
 * Was -dispatchAIRTessEvalVertexRender:program:contract:patchCount:
 * instanceCount:baseInstance: (log 127). */
bool mglTessDispatchAIRTessEvalVertexRender(
    void *renderer, GLMContext glm_ctx, Program *tes_program,
    const MGLAIRTessDrawContract *contract, GLuint patch_count,
    GLsizei instance_count, GLuint base_instance);


/* Materialize the Metal texture of every bind that does not have one yet. */
int mglTessEnsureTextureMetalData(void *renderer,
                                  const MGLTessTextureBind *binds,
                                  uint32_t count, GLMContext draw_ctx);

/* Append a bytes binding (kind 1) to the plan, keeping `bytes` alive in
 * `temporaries` (the keep-alive set; required). */
bool mglTessAppendComputeBytesOp(MGLRenderComputeExecutionPlan *plan,
                                 void *temporaries, const void *bytes,
                                 size_t length, size_t index);

/* Point-size uniforms of the tessellation path, appended as a bytes binding
 * when the program uses them. */
void mglTessBindPointSizeParamsToComputeEncoder(
    void *renderer, Program *program, int stage,
    MGLRenderComputeExecutionPlan *plan, void *temporaries);


/* --- Merged from mgl_tess_stage_bind.h --- */
/* One Metal buffer bound for a tessellation stage, with the source range of
 * the ordered GPU copy that initializes an isolated binding. */
typedef struct MGLTessStageBufferBinding_t {
    void *buffer;
    size_t offset;
    void *initialization_source;
    size_t initialization_source_offset;
    size_t initialization_length;
    int valid;
} MGLTessStageBufferBinding;

typedef struct MGLTessStageBufferBindingList_t {
    MGLTessStageBufferBinding slots[kMGLMaxBufferSlots];
    void *size_buffer;
    GLuint size_buffer_index;
} MGLTessStageBufferBindingList;

/* Was -prepareTessStageBufferBindings:stage:copyBacks:. */
bool mglTessPrepareStageBufferBindings(void *renderer,
                                       MGLTessStageBufferBindingList *bindings,
                                       int stage,
                                       MGLStageBindingCopyBackList *copy_backs);

/* Was -flushTessStageBindingInitializationBlit:. */
bool mglTessFlushStageBindingInitializationBlit(
    void *renderer, MGLTessStageBufferBindingList *bindings);

/* Was -bindTessStageBufferBindingsToRenderEncoderOwner:bindings:. */
bool mglTessBindStageBufferBindingsToRenderEncoderOwner(
    void *render_encoder_owner, const MGLTessStageBufferBindingList *bindings);

/* Was -bindPreparedTessStageBufferBindings:toComputeEncoder:executionPlan:
 * temporaries:.  The compute encoder argument was already unused. */
bool mglTessBindPreparedStageBufferBindings(
    const MGLTessStageBufferBindingList *bindings, void *compute_command_encoder,
    MGLRenderComputeExecutionPlan *execution_plan, void *temporaries);

/* Was -planTessTextureBinds:count:ctx:plan:temporaries:. */
bool mglTessPlanTextureBinds(void *renderer, const MGLTessTextureBind *binds,
                             uint32_t count, GLMContext ctx,
                             MGLRenderComputeExecutionPlan *plan,
                             void *temporaries);

#ifdef __cplusplus
}
#endif

#endif /* MGL_TESS_DISPATCH_H */
