/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_render_api_program.h — FE-safe Program backend facade (ARCH-007 / G1).
 *
 * Must not include mgl_backend_objects.h / mgl_program_backend.h.
 */

#ifndef MGL_RENDER_API_PROGRAM_H
#define MGL_RENDER_API_PROGRAM_H

#include "mgl_render_fwd.h"
#include "mgl_shader_variant_key.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque blob large enough for one Program's per-stage module backends. */
enum { MGL_RENDER_PROGRAM_MODULE_BACKEND_BLOB = 4096 };

void mglRenderProgramReleaseBackend(Program *program);
uint64_t mglRenderProgramPipelineCacheInstanceId(const Program *program);
uint64_t mglRenderProgramEnsureKey(Program *program);
void mglRenderProgramAssignPipelineCacheInstanceId(Program *program,
                                                   uint64_t instance_id);
void mglRenderProgramBumpPipelineCacheGeneration(Program *program);

/* Steal / restore stage metallib backends into an opaque FE blob (A16). */
void mglRenderProgramCaptureModuleBackends(Program *program, void *blob,
                                           size_t blob_bytes);
void mglRenderProgramClearModuleBackends(Program *program);
void mglRenderProgramRestoreModuleBackends(Program *program, const void *blob,
                                           size_t blob_bytes);
void mglRenderProgramClearCapturedModuleBackend(void *blob, size_t blob_bytes,
                                                int stage);

/* Unified VariantKey facade (FE-safe). */
int mglRenderProgramPublishVariantMetallib(Program *program, int stage,
                                           MGLShaderVariantKey key,
                                           unsigned char *bytes, size_t size);
int mglRenderProgramHasVariant(const Program *program, int stage,
                               MGLShaderVariantKey key);
int mglRenderProgramSetStageRecipe(Program *program, int stage,
                                   const char *source, uint32_t air_flags,
                                   const void *iface_peers,
                                   uint32_t sparse_index,
                                   uint32_t tess_patch_vertices,
                                   const char *const *attrib_names,
                                   uint32_t attrib_name_count);
int mglRenderProgramSetStageRecipeFragBindings(Program *program, int stage,
                                               const char *const *names,
                                               const uint32_t *color_numbers,
                                               const uint32_t *indices,
                                               uint32_t count);

void mglRenderProgramSetModuleNeedsRuntimeArraySizeBuffer(Program *program,
                                                          int stage, int needs);
void mglRenderProgramSetModuleNeedsSparseResidency(Program *program,
                                                   int stage, int needs,
                                                   uint32_t buffer_index);
void mglRenderProgramSetModuleNeedsBindlessHeap(Program *program, int stage,
                                                int needs);
void mglRenderProgramSetModuleIsNoopFragment(Program *program, int stage,
                                             int is_noop);
int mglRenderProgramModuleNeedsSparseResidency(const Program *program,
                                               int stage);
uint32_t mglRenderProgramModuleSparseResidencyBufferIndex(const Program *program,
                                                          int stage);
int mglRenderProgramModuleNeedsBindlessHeap(const Program *program, int stage);
int mglRenderProgramModuleNeedsRuntimeArraySizeBuffer(const Program *program,
                                                      int stage);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_API_PROGRAM_H */
