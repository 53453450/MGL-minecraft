/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_RENDER_API_V2_H
#define MGL_RENDER_API_V2_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef const void *(*MGLRenderV2BlockLookupFn)(const void *block_store,
                                                uint32_t kind,
                                                uint32_t block_id);
typedef void (*MGLRenderV2ChunkReleaseFn)(void *chunk_handle, void *user);

/* Returns true when MGL_V2_PACKET_PATH=1 is set in the environment. */
bool mglRenderV2PacketPathEnabled(void);

/* Returns true when MGL_IMMEDIATE_FLUSH=1 is set (MooGL-style per-packet inline drain). */
bool mglRenderV2ImmediateFlushEnabled(void);

/* Returns true only when v2 owns drawable presentation (MGL_V2_PRESENT=1).
 * In default shadow mode the legacy swap path owns CAMetalDrawable. */
bool mglRenderV2OwnsPresent(void);

/* Returns true only when v2 owns GPU command buffer submission
 * (MGL_V2_COMMIT=1, MGL_V2_PRESENT=1, or MGL_V2_ONLY=1). In default shadow
 * mode v2 avoids allocating uncommitted MTLCommandBuffers from v2Queue so it
 * neither deadlocks the queue semaphore nor races with legacy FBO writes. */
bool mglRenderV2OwnsCommit(void);

/* Returns true when MGL_V2_PACKET_PATH=1 and MGL_V2_ONLY=1 are both set:
 * standard draws/clears return after recording v2 packets so legacy does not
 * double-draw onto the same FBO. */
bool mglRenderV2OnlyEnabled(void);

/* Submit an immutable packet slice to the renderer's MGLV2Runtime.
 * Caller retains ownership of chunk memory until `release_fn(chunk_handle, release_user)`
 * runs on the encode thread (or inline when MGL_ENCODE_THREAD=0).
 * Returns the assigned encode sequence number, or 0 if v2 runtime is inactive. */
uint64_t mglRenderV2SubmitPackets(const void *packets,
                                  uint32_t packet_count,
                                  const uint8_t *payload_base,
                                  uint32_t payload_size,
                                  MGLRenderV2BlockLookupFn lookup_fn,
                                  const void *block_store,
                                  void *chunk_handle,
                                  MGLRenderV2ChunkReleaseFn release_fn,
                                  void *release_user,
                                  bool commit_after);

/* Non-blocking wake of the v2 encode thread (glFlush / glClientWaitSync(0)). */
void mglRenderV2Kick(void);

/* Wait until all submitted v2 chunks have been encoded. */
void mglRenderV2Drain(void);

/* Reclaim completed UMA upload ring slices & retired Metal objects. */
void mglRenderV2Reclaim(uint64_t completed_timeline_value);

typedef enum MGLRenderV2ResourceKind {
    MGL_RENDER_V2_RES_NONE = 0,
    MGL_RENDER_V2_RES_BUFFER = 1,
    MGL_RENDER_V2_RES_TEXTURE = 2,
    MGL_RENDER_V2_RES_SAMPLER = 3,
    MGL_RENDER_V2_RES_QUERY_POOL = 4,
} MGLRenderV2ResourceKind;

/* Register/replace/unregister a Metal object in the v2 MGLResourceTable. */
uint32_t mglRenderV2RegisterResource(uint32_t kind,
                                     void *mtl_object,
                                     uint64_t size_bytes,
                                     bool pin_shared);
uint32_t mglRenderV2SyncResource(uint32_t current_id,
                                 uint32_t kind,
                                 void *mtl_object,
                                 uint64_t size_bytes,
                                 bool pin_shared);
void mglRenderV2UnregisterResource(uint32_t resource_id);

/* Register/unregister compiled Metal shader functions for v2 PSO resolution. */
void mglRenderV2RegisterProgramFunctions(uint64_t program_key,
                                         void *vs_function,
                                         void *fs_function,
                                         void *cs_function);
void mglRenderV2SetProgramComputeLocalSize(uint64_t program_key,
                                           uint32_t lx,
                                           uint32_t ly,
                                           uint32_t lz);
void mglRenderV2RegisterProgramMeshFunctions(uint64_t program_key,
                                             void *object_function,
                                             void *mesh_function,
                                             void *fs_function);
void mglRenderV2UnregisterProgramFunctions(uint64_t program_key);

/* Hand a Metal drawable to be presented by the next MGL_OP_PRESENT on v2Queue. */
void mglRenderV2SetPendingPresentDrawable(void *drawable);

/* Provide the live default framebuffer Metal textures (color/depth/stencil)
 * so v2BeginRenderPassFB can encode passes targeting fb->is_default_fbo. */
void mglRenderV2SetDefaultFramebufferTextures(void *color_tex,
                                              void *depth_tex,
                                              void *stencil_tex);
void mglRenderV2GetDefaultFramebufferSize(uint32_t *out_width,
                                          uint32_t *out_height);

/* Allocate a slice from the v2 UMA Shared upload ring for MGL_BLK_UNIFORMS.
 * Returns true on success with the registered MGLResourceId, byte offset,
 * and CPU-writable pointer. */
bool mglRenderV2AllocUniformSlice(uint32_t size,
                                  uint32_t align,
                                  uint32_t *out_res_id,
                                  uint32_t *out_offset,
                                  void **out_cpu_ptr);

/* Control v2 async shader compiler concurrency (glMaxShaderCompilerThreadsKHR). */
void mglRenderV2SetMaxShaderCompilerThreads(uint32_t count);

/* Query live v2 executor counters for diagnostics / regression tests. */
void mglRenderV2GetStats(uint64_t *packets_executed,
                         uint64_t *draws_issued,
                         uint64_t *multi_draw_batches,
                         uint64_t *compute_dispatches,
                         uint64_t *blit_copies);

/* Query live v2 skipped-draw miss counters (missing IBO / indirect buffer). */
void mglRenderV2GetSkipStats(uint64_t *exec_missing_ibo,
                             uint64_t *exec_missing_indirect,
                             uint64_t *shadow_missing_ibo,
                             uint64_t *shadow_missing_indirect);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_API_V2_H */
