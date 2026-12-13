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

/* Returns true (v2 packet engine is the sole draw/clear/compute execution path). */
bool mglRenderV2PacketPathEnabled(void);

/* Returns true when MGL_IMMEDIATE_FLUSH=1 is set (MooGL-style per-packet inline drain). */
bool mglRenderV2ImmediateFlushEnabled(void);

/* Returns true only when v2 owns drawable presentation (MGL_V2_PRESENT=1).
 * In default mode the platform swap path owns CAMetalDrawable. */
bool mglRenderV2OwnsPresent(void);

/* Returns true (v2 runtime owns GPU command buffer submission). */
bool mglRenderV2OwnsCommit(void);

/* Returns true (v2 packet engine is the sole execution path; legacy batch path removed). */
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

/* Wait until all submitted v2 chunks have been encoded and GPU-completed. */
void mglRenderV2Drain(void);

/* Wait until all submitted v2 chunks have been encoded and committed on the
 * CPU encode thread WITHOUT blocking on GPU completion. Returns the last
 * committed timeline value (0 if no v2 CB has been committed yet). */
uint64_t mglRenderV2FlushCpuAndGetTimeline(void);
void mglRenderV2WaitAfterTimeline(uint64_t timeline_value);

/* Non-blocking v2 fence tickets (high bit set): allocated on the frontend,
 * resolved to a strictly monotonic MTLSharedEvent timeline value on the
 * encode thread when MGL_PKT_SIGNAL executes. */
uint64_t mglRenderV2AllocFenceTicket(void);
uint64_t mglRenderV2LookupFenceTicket(uint64_t ticket);
bool mglRenderV2FenceTicketIsCommitted(uint64_t ticket);

typedef struct MGLRenderV2PerfSnapshot {
    uint64_t passes_opened;
    uint64_t draws_issued;
    uint64_t multi_draw_batches;
    uint64_t blit_copies;
    uint64_t barriers_emitted;
    uint64_t timeline_signals;
    uint64_t pso_skips;
    uint64_t commits;
    uint64_t gpu_time_us;
    uint64_t gpu_cb_count;
} MGLRenderV2PerfSnapshot;

void mglRenderV2GetPerfSnapshot(MGLRenderV2PerfSnapshot *out);
uint64_t mglRenderV2CommitEpoch(void);

/* Reclaim completed UMA upload ring slices & retired Metal objects. */
void mglRenderV2Reclaim(uint64_t completed_timeline_value);

/* Publish or query the active GLMContext for encode-thread callbacks
 * (MGLgetCurrentContext() is TLS and returns NULL off the App thread). */
void mglRenderV2SetActiveContext(void *ctx);
void *mglRenderV2ActiveContext(void);

typedef enum MGLRenderV2ResourceKind {
    MGL_RENDER_V2_RES_NONE = 0,
    MGL_RENDER_V2_RES_BUFFER = 1,
    MGL_RENDER_V2_RES_TEXTURE = 2,
    MGL_RENDER_V2_RES_SAMPLER = 3,
    MGL_RENDER_V2_RES_QUERY_POOL = 4,
} MGLRenderV2ResourceKind;

/* Register/replace/unregister a Metal object in the v2 MGLResourceTable. */
uint32_t mglRenderV2RuntimeEpoch(void);
uint32_t mglRenderV2RegisterResource(uint32_t kind,
                                     void *mtl_object,
                                     uint64_t size_bytes,
                                     bool pin_shared);
uint32_t mglRenderV2SyncResource(uint32_t current_id,
                                 uint32_t kind,
                                 void *mtl_object,
                                 uint64_t size_bytes,
                                 bool pin_shared);
/* Sampler states are immutable snapshots. A new Metal sampler keeps the
 * previous id so an already recorded draw still samples with the old wrap. */
uint32_t mglRenderV2PublishDistinctResource(uint32_t current_id,
                                            uint32_t kind,
                                            void *mtl_object);
void mglRenderV2UnregisterResource(uint32_t resource_id);
/* Non-blocking deferred retirement of a v2 resource ID after the next
 * submitted packet chunk completes on the encode thread. */
void mglRenderV2RetireResource(uint32_t resource_id);

/* Register/unregister compiled Metal shader functions for v2 PSO resolution. */
void mglRenderV2RegisterProgramFunctions(uint64_t program_key,
                                         void *vs_function,
                                         void *fs_function,
                                         void *cs_function);
void mglRenderV2RegisterProgramLodBiasFunctions(uint64_t program_key,
                                                void *vs_lod_bias_fn,
                                                void *fs_lod_bias_fn);
void mglRenderV2EnsureProgramLodBiasFunctions(void *program,
                                              int vs_lod_bias,
                                              int fs_lod_bias);
void mglRenderV2RegisterProgramReductionFunctions(uint64_t program_key,
                                                  void *vs_reduction_fn,
                                                  void *fs_reduction_fn);
void mglRenderV2EnsureProgramReductionFunctions(void *program,
                                                int vs_reduction,
                                                int fs_reduction);
void mglRenderV2RegisterProgramAdvancedBlendFunction(uint64_t program_key,
                                                     uint32_t eq_index,
                                                     void *fs_blend_fn);
void mglRenderV2EnsureProgramAdvancedBlendFunction(void *program,
                                                   uint32_t eq_index);
void mglRenderV2RegisterProgramTessFunctions(uint64_t program_key,
                                             void *tes_function,
                                             void *tcs_function,
                                             uint8_t domain,
                                             uint8_t spacing,
                                             uint8_t winding,
                                             uint8_t point_mode,
                                             uint8_t has_tcs,
                                             uint8_t tcs_out_vertices,
                                             uint32_t per_vertex_stride);
void mglRenderV2SetProgramTessLayout(uint64_t program_key,
                                     uint32_t per_vertex_stride,
                                     uint32_t patch_stride,
                                     uint32_t attrib_count,
                                     const uint32_t *attrib_indices,
                                     const uint32_t *attrib_formats,
                                     const uint32_t *attrib_offsets);
void mglRenderV2SetProgramComputeLocalSize(uint64_t program_key,
                                           uint32_t lx,
                                           uint32_t ly,
                                           uint32_t lz,
                                           uint32_t threadgroup_bytes);
void mglRenderV2RegisterProgramMeshFunctions(uint64_t program_key,
                                             void *object_function,
                                             void *mesh_function,
                                             void *fs_function);
void mglRenderV2SetProgramMeshInvocations(uint64_t program_key,
                                          uint32_t invocations);
uint32_t mglRenderV2ProgramMeshInvocations(uint64_t program_key);
void mglRenderV2UnregisterProgramFunctions(uint64_t program_key);

/* Hand a Metal drawable to be presented by the next MGL_OP_PRESENT on v2Queue. */
void mglRenderV2SetPendingPresentDrawable(void *drawable);

/* Provide the live default framebuffer Metal textures (color/depth/stencil)
 * so v2BeginRenderPassFB can encode passes targeting fb->is_default_fbo. */
void mglRenderV2SetDefaultFramebufferTextures(void *color_tex,
                                              void *depth_tex,
                                              void *stencil_tex);
void mglRenderV2SetDefaultFramebufferColorTexture(void *color_tex);
uint64_t mglRenderV2DefaultFramebufferEpoch(void);
uint32_t mglRenderV2GetDrawableResourceId(void *drawable_tex);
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

/* Convert a GL vertex buffer attribute (GL_DOUBLE, GL_FIXED, int->float,
 * packed 10_10_10_2 / 10F_11F_11F, BGRA, integer sign) into a v2 UMA upload
 * slice using mglRenderConvertVertexBuffer. Returns true on success. */
bool mglRenderV2ConvertVertexBufferSlice(void *source_buffer,
                                         const void *conversion,
                                         uint32_t *out_res_id,
                                         uint32_t *out_offset,
                                         uint32_t *out_stride);

/* Repack an unaligned-stride/offset GL vertex attribute into a 4-byte-aligned
 * v2 UMA upload slice so Metal vertex descriptors accept arbitrary GL strides. */
bool mglRenderV2RepackAlignedVertexSlice(void *source_buffer,
                                         uint64_t binding_offset,
                                         uint32_t relative_offset,
                                         uint32_t src_stride,
                                         uint32_t elem_bytes,
                                         uint32_t *out_res_id,
                                         uint32_t *out_offset,
                                         uint32_t *out_stride);

/* Control v2 async shader compiler concurrency (glMaxShaderCompilerThreadsKHR). */
void mglRenderV2SetMaxShaderCompilerThreads(uint32_t count);

/* Query live v2 executor counters for diagnostics / regression tests. */
void mglRenderV2GetStats(uint64_t *packets_executed,
                         uint64_t *draws_issued,
                         uint64_t *multi_draw_batches,
                         uint64_t *compute_dispatches,
                         uint64_t *blit_copies);

/* Poll or wait for a v2 query result (sample / timer / timestamp) by ticket.
 * Returns true if the ticket is tracked by v2; sets *out_ready and *out_value. */
bool mglRenderV2QueryPoll(uint32_t ticket,
                          bool wait,
                          bool *out_ready,
                          uint64_t *out_value);
void mglRenderV2QueryRelease(uint32_t ticket);

/* The next mesh XFB draw binds this buffer at `byte_offset`. */
void mglRenderV2NoteMeshXfb(uint32_t resource_id, uint32_t byte_offset);

/* Pop one note. Returns 1 when a note was waiting. */

/* Clear the pending written-primitive counter, then point it at a GPU word. */
void mglRenderV2ArmMeshXfbWritten(void);
void mglRenderV2NoteMeshXfbWrittenPtr(void *word);
/* Read the counter after the mesh draw's command buffer has completed. */
uint32_t mglRenderV2ReadMeshXfbWritten(void);

/* Queue the plain-uniform words a mesh draw reads from params.plain_i32. */
void mglRenderV2NoteMeshPlain(const int32_t words[4]);
int mglRenderV2TakeMeshPlain(int32_t words[4]);

/* Indexed mesh draws have no base-instance field. Queue it beside the packet. */
void mglRenderV2NoteMeshBase(uint32_t base_instance);
int mglRenderV2TakeMeshBase(uint32_t *base_instance);

/* Queue the atomic-counter buffer a mesh draw increments. */
void mglRenderV2NoteMeshAtomic(uint32_t resource_id);
int mglRenderV2TakeMeshAtomic(uint32_t *resource_id);

/* Queue the SSBO, UBO, image, and sampler a mesh GS body uses.
 * byte_size is the bound range. The length store reads it from params. */
void mglRenderV2NoteMeshSsbo(uint32_t resource_id, uint32_t byte_size);
int mglRenderV2TakeMeshSsbo(uint32_t *resource_id, uint32_t *byte_size);
void mglRenderV2NoteMeshUbo(uint32_t resource_id);
int mglRenderV2TakeMeshUbo(uint32_t *resource_id);
void mglRenderV2NoteMeshImage(uint32_t resource_id);
int mglRenderV2TakeMeshImage(uint32_t *resource_id);
void mglRenderV2NoteMeshTex(uint32_t texture_id, uint32_t sampler_id);
int mglRenderV2TakeMeshTex(uint32_t *texture_id, uint32_t *sampler_id);

/* Queue two XFB buffers. The second id is 0 when the draw has one buffer. */
void mglRenderV2NoteMeshXfb2(uint32_t id0, uint32_t off0,
                             uint32_t id1, uint32_t off1);
int mglRenderV2TakeMeshXfb2(uint32_t *id0, uint32_t *off0,
                            uint32_t *id1, uint32_t *off1,
                            uint32_t *prim_limit);
/* Cap the last queued capture at this many primitives. 0 keeps every one. */
void mglRenderV2NoteMeshXfbLimit(uint32_t prim_limit);

/* Queue the cull-distance capture a v2-only draw will bind at slots 28/29.
 * `buffer` is retained until the matching draw executes. */
void mglRenderV2NoteCullCapture(void *buffer,
                                uint32_t first_instance,
                                uint32_t instance_stride,
                                uint32_t distance_count,
                                void *index_plan,
                                void *index_buf);

/* Resolve a registered v2 MGLResourceId to its opaque backend object handle. */
void *mglRenderV2GetResourceHandle(uint32_t resource_id);

/* Run a VS vertex-capture pass (MGL_VARIANT_TESS_CAPTURE or MGL_VARIANT_CULL_CAPTURE)
 * directly on the v2 command queue using the synced v2 frontend state blocks.
 * Returns a retained Shared Metal buffer on success (NULL on failure). */
void *mglRenderV2RunVsCapture(void *vs_program,
                              uint32_t variant_kind,
                              const void *vtx_block,
                              const void *res_block,
                              const void *uni_block,
                              const void *prog_block,
                              uint64_t capture_size,
                              const void *slot29_params,
                              uint32_t slot29_bytes,
                              uint32_t indexed,
                              uint32_t first,
                              uint32_t count,
                              uint32_t index_type,
                              uint64_t index_offset,
                              int32_t base_vertex,
                              uint32_t instances,
                              uint32_t base_instance,
                              uint32_t wait_for_cpu);

/* Run gl_CullDistance vertex capture directly on the v2 queue (zero legacy CB
 * commit) and enqueue the capture note for the immediately following v2 draw.
 * Returns 1 if captured and noted, 0 otherwise. */
int mglRenderV2PrepareCullCapture(void *vs_program,
                                  uint32_t cull_distance_count,
                                  const void *vtx_block,
                                  const void *res_block,
                                  const void *uni_block,
                                  const void *prog_block,
                                  uint32_t gl_mode,
                                  uint32_t indexed,
                                  uint32_t first,
                                  uint32_t count,
                                  uint32_t index_type,
                                  uint64_t index_offset,
                                  int32_t base_vertex,
                                  uint32_t instances,
                                  uint32_t base_instance,
                                  uint32_t restart_enable,
                                  uint32_t restart_index);

/* Bind the noted capture and, for strips/fans, issue the split draws.
 * `shadow` is the MGLEncoderShadow for the open render encoder.
 * Returns 1 when this call issued the draw. Returns 0 when the caller
 * should issue its own draw; slots 28/29 are already bound in that case. */
int mglRenderV2IssueCullArrayDraw(void *shadow,
                                  uint32_t gl_mode,
                                  uint32_t first,
                                  uint32_t count,
                                  uint32_t instances,
                                  uint32_t base_instance);

/* Indexed form. Uses the index plan stored with the note. */
int mglRenderV2IssueCullIndexedDraw(void *shadow,
                                    uint32_t gl_mode,
                                    uint32_t instances,
                                    uint32_t base_instance);

/* Emulate non-native GL primitive topologies (GL_TRIANGLE_FAN, GL_LINE_LOOP,
 * adjacency modes) and GL_UNSIGNED_BYTE index streams directly inside the v2
 * render encoder without draining to the legacy host path.
 * Returns 1 when handled (including valid degenerate no-ops), 0 if the caller
 * should issue the native draw. */
int mglRenderV2IssueEmulatedArrayDraw(void *renderer_user,
                                      void *shadow,
                                      void *memory_pool,
                                      void *timeline,
                                      uint32_t gl_mode,
                                      uint32_t first,
                                      uint32_t count,
                                      uint32_t instances,
                                      uint32_t base_instance);

int mglRenderV2IssueEmulatedIndexedDraw(void *renderer_user,
                                        void *shadow,
                                        void *memory_pool,
                                        void *timeline,
                                        uint32_t gl_mode,
                                        uint16_t pkt_flags,
                                        const void *ibo_mtl,
                                        uint32_t index_offset,
                                        uint32_t count,
                                        uint32_t instances,
                                        int32_t base_vertex,
                                        uint32_t base_instance,
                                        uint32_t restart_enable,
                                        uint32_t restart_fixed,
                                        uint32_t restart_index);

/* Query live v2 skipped-draw miss counters (missing IBO / indirect buffer). */

/* Native tessellation helpers for the v2 encode path. */
typedef struct MGLV2TessProgramInfo {
    void *tes_function; /* MTL::Function* post-tessellation vertex */
    void *tcs_function; /* MTL::Function* TCS compute, or NULL */
    void *fs_function;  /* MTL::Function* fragment, or NULL */
    uint8_t domain;
    uint8_t spacing;
    uint8_t winding;
    uint8_t point_mode;
    uint8_t has_tcs;
    uint8_t tcs_out_vertices;
    uint32_t per_vertex_stride;
    uint32_t patch_stride;
} MGLV2TessProgramInfo;

int mglRenderV2LookupTessProgram(uint64_t program_key, MGLV2TessProgramInfo *out);
/* hooks.user from the v2 executor is &mgl::Renderer — return its MTL device. */
void *mglRenderV2MtlDevice(void *renderer_user);
const void *mglRenderV2ResolveTessPSO(void *mtl_device,
                                      void *resources_tbl,
                                      uint64_t tes_key,
                                      uint64_t fs_key,
                                      const void *fb_block,
                                      const void *blend_block,
                                      const void *raster_block,
                                      uint8_t domain, uint8_t spacing,
                                      uint8_t winding, uint32_t max_factor,
                                      uint32_t control_point_count,
                                      uint32_t per_instance_factors);
const void *mglRenderV2ResolveTessComputePSO(void *mtl_device,
                                             uint64_t program_key);

/* Present hook for optional MGL_MAILBOX_PRESENT=1 offscreen swapchain
 * drawables. Returns 1 if `drawable` is a mailbox drawable (completion handler
 * attached to `mtl_command_buffer` to publish to the async present thread);
 * returns 0 for normal CAMetalDrawable handles. */
int mglPlatformShellPresentMailboxDrawable(void *drawable,
                                           void *mtl_command_buffer);

/* Shared pure-v2 expansion helpers (used by v2_gs.cpp and v2_tess.cpp).
 * All work executes FIFO on r.v2Queue with MGLTimeline synchronization. */
void *mglRenderV2ExpansionBeginCb(void **out_device, void **out_resources);
void mglRenderV2ExpansionCommitCb(void *mtl_cb, int wait_for_cpu);
int mglRenderV2ExpansionBeginRaster(void *mtl_cb,
                                    void *ptvs_fn,
                                    uint64_t ptvs_key,
                                    const void *prog_block,
                                    const void *fb_block,
                                    const void *blend_block,
                                    const void *raster_block,
                                    const void *ds_block,
                                    const void *vp_block,
                                    const void *res_block,
                                    const void *uni_block,
                                    const void *misc_block,
                                    uint32_t output_primitive,
                                    void **out_renc);
int mglRenderV2ExpansionBeginRasterSample(void *mtl_cb,
                                          void *ptvs_fn,
                                          uint64_t ptvs_key,
                                          const void *prog_block,
                                          const void *fb_block,
                                          const void *blend_block,
                                          const void *raster_block,
                                          const void *ds_block,
                                          const void *vp_block,
                                          const void *res_block,
                                          const void *uni_block,
                                          const void *misc_block,
                                          uint32_t output_primitive,
                                          int forced_sample_id,
                                          void **out_renc);
int mglRenderV2ExpansionBeginNativeTess(void *mtl_cb,
                                        void *tes_fn,
                                        uint64_t tes_key,
                                        const void *vertex_plan,
                                        uint32_t tess_gen_spacing,
                                        uint32_t tess_gen_vertex_order,
                                        const void *prog_block,
                                        const void *fb_block,
                                        const void *blend_block,
                                        const void *raster_block,
                                        const void *ds_block,
                                        const void *vp_block,
                                        const void *res_block,
                                        const void *uni_block,
                                        const void *misc_block,
                                        void **out_renc);
void mglRenderV2ExpansionEndRaster(void *mtl_cb, void *mtl_renc, int wait_for_cpu);

typedef struct MGLV2ExpansionBlocks {
    const void *vertex_input;
    const void *resources;
    const void *uniforms;
    const void *program;
    const void *framebuffer;
    const void *blend;
    const void *raster;
    const void *depth_stencil;
    const void *viewport;
    const void *misc;
} MGLV2ExpansionBlocks;

/* Execute a general Geometry Shader draw (AIR 2.9 Metal Mesh Shader + optional
 * XFB scatter) directly on the v2 queue using the synced v2 frontend state
 * blocks. Optional pending_tes_input allows Tessellation -> GS handoff without
 * a second VS capture.
 * Returns 1 if handled, 0 if not eligible. */
int mglRenderV2ExecuteGeneralGs(void *glm_ctx,
                                const MGLV2ExpansionBlocks *blocks,
                                void *vs_program,
                                void *gs_program,
                                void *fs_program,
                                void *tes_program,
                                uint32_t gl_mode,
                                int32_t first,
                                int32_t count,
                                uint32_t indexed,
                                uint32_t index_type,
                                uint64_t index_offset,
                                int32_t base_vertex,
                                uint32_t instances,
                                uint32_t base_instance,
                                void *pending_tes_input,
                                uint64_t pending_tes_offset,
                                uint32_t pending_tes_prims,
                                uint32_t pending_tes_stride);

/* Execute a general Tessellation draw (VS capture + optional TCS compute +
 * native post-tessellation / TES render-vertex / TES compute + optional XFB
 * or direct Tess -> GS handoff) directly on the v2 queue using synced v2 state
 * blocks. Returns 1 if handled, 0 if not eligible. */
int mglRenderV2ExecuteGeneralTess(void *glm_ctx,
                                  const MGLV2ExpansionBlocks *blocks,
                                  void *vs_program,
                                  void *tcs_program,
                                  void *tes_program,
                                  void *gs_program,
                                  void *fs_program,
                                  int32_t first,
                                  int32_t count,
                                  uint32_t indexed,
                                  uint32_t index_type,
                                  uint64_t index_offset,
                                  int32_t base_vertex,
                                  uint32_t instances,
                                  uint32_t base_instance,
                                  uint32_t patch_vertices,
                                  const float default_outer[4],
                                  const float default_inner[2]);

/* Emulated MSAA (TextureType2DArray slice = sample) and ARB_post_depth_coverage
 * helpers used by the v2 packet executor. */
int mglRenderV2FramebufferIsEmulatedMS(void *resources_tbl, const void *fb_block);
void mglRenderV2FramebufferShiftSampleSlice(void *resources_tbl,
                                            void *fb_block_inout,
                                            uint32_t sample_slice);
void mglRenderV2NoteEmulatedMSFramebuffer(void *command_buffer,
                                          void *resources_tbl,
                                          const void *fb_block,
                                          uint32_t color_mask,
                                          int note_depth,
                                          int note_stencil);
void mglRenderV2PostDepthSnapshotBegin(void *command_buffer,
                                       void *resources_tbl,
                                       const void *fb_block,
                                       void **out_depth_snap,
                                       void **out_stencil_snap);
void mglRenderV2PostDepthBind(void *mtl_renc,
                              void *depth_snap,
                              void *stencil_snap,
                              const void *ds_block,
                              const void *fb_block,
                              int in_sample_loop);
void mglRenderV2PostDepthSnapshotEnd(void *depth_snap, void *stencil_snap);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_API_V2_H */
