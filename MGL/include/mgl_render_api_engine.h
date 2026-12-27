/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_RENDER_API_ENGINE_H
#define MGL_RENDER_API_ENGINE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef const void *(*MGLRenderBlockLookupFn)(const void *block_store,
                                                uint32_t kind,
                                                uint32_t block_id);
typedef void (*MGLRenderChunkReleaseFn)(void *chunk_handle, void *user);

/* Returns true when MGL_IMMEDIATE_FLUSH=1 is set (MooGL-style per-packet inline drain). */
bool mglRenderImmediateFlushEnabled(void);

/* Returns true when the packet engine owns drawable presentation (default on;
 * set MGL_PACKET_PRESENT=0 to disable). */
bool mglRenderOwnsPresent(void);

/* Sample the current monotonic main-ring cursor and pending overflow token
 * so recorder chunks record exact upload watermarks for safe reclamation. */
void mglRenderGetUploadWatermarks(uint64_t *out_ring_cursor,
                                  uint64_t *out_overflow_token);

/* Submit an immutable packet slice to the renderer's MGLRuntime.
 * Caller retains ownership of chunk memory until `release_fn(chunk_handle, release_user)`
 * runs on the encode thread (or inline when MGL_ENCODE_THREAD=0).
 * Returns the assigned encode sequence number, or 0 if v2 runtime is inactive. */
uint64_t mglRenderSubmitPackets(const void *packets,
                                  uint32_t packet_count,
                                  const uint8_t *payload_base,
                                  uint32_t payload_size,
                                  MGLRenderBlockLookupFn lookup_fn,
                                  const void *block_store,
                                  void *chunk_handle,
                                  MGLRenderChunkReleaseFn release_fn,
                                  void *release_user,
                                  bool commit_after);

uint64_t mglRenderSubmitPacketsWithWatermarks(const void *packets,
                                              uint32_t packet_count,
                                              const uint8_t *payload_base,
                                              uint32_t payload_size,
                                              MGLRenderBlockLookupFn lookup_fn,
                                              const void *block_store,
                                              void *chunk_handle,
                                              MGLRenderChunkReleaseFn release_fn,
                                              void *release_user,
                                              bool commit_after,
                                              uint64_t upload_ring_cursor,
                                              uint64_t overflow_token);

/* Non-blocking wake of the v2 encode thread (glFlush / glClientWaitSync(0)). */
void mglRenderKick(void);

/* Wait until all submitted v2 chunks have been encoded and GPU-completed. */
void mglRenderDrain(void);

/* Wait until all submitted v2 chunks have been encoded and committed on the
 * CPU encode thread WITHOUT blocking on GPU completion. Returns the last
 * committed timeline value (0 if no v2 CB has been committed yet). */
uint64_t mglRenderFlushCpuAndGetTimeline(void);

/* Non-blocking v2 fence tickets (high bit set): allocated on the frontend,
 * resolved to a strictly monotonic MTLSharedEvent timeline value on the
 * encode thread when MGL_PKT_SIGNAL executes. */
uint64_t mglRenderAllocFenceTicket(void);
uint64_t mglRenderLookupFenceTicket(uint64_t ticket);
bool mglRenderFenceTicketIsCommitted(uint64_t ticket);

typedef struct MGLRenderPerfSnapshot {
    uint64_t passes_opened;
    uint64_t draws_issued;
    uint64_t multi_draw_batches;
    uint64_t blit_copies;
    uint64_t uma_cpu_buffer_copies;
    uint64_t blit_buffer_copies;
    uint64_t barriers_emitted;
    uint64_t timeline_signals;
    uint64_t pso_skips;
    uint64_t commits;
    uint64_t gpu_time_us;
    uint64_t gpu_cb_count;
} MGLRenderPerfSnapshot;

void mglRenderGetPerfSnapshot(MGLRenderPerfSnapshot *out);
uint64_t mglRenderCommitEpoch(void);

/* Reclaim completed UMA upload ring slices & retired Metal objects. */
void mglRenderReclaim(uint64_t completed_timeline_value);

/* Publish or query the active GLMContext for encode-thread callbacks
 * (MGLgetCurrentContext() is TLS and returns NULL off the App thread). */
void mglRenderSetActiveContext(void *ctx);
void *mglRenderActiveContext(void);

typedef enum MGLRenderResourceKind {
    MGL_RENDER_RES_NONE = 0,
    MGL_RENDER_RES_BUFFER = 1,
    MGL_RENDER_RES_TEXTURE = 2,
    MGL_RENDER_RES_SAMPLER = 3,
    MGL_RENDER_RES_QUERY_POOL = 4,
} MGLRenderResourceKind;

/* Register/replace/unregister a Metal object in the v2 MGLResourceTable. */
uint32_t mglRenderRuntimeEpoch(void);
uint32_t mglRenderRegisterResource(uint32_t kind,
                                     void *mtl_object,
                                     uint64_t size_bytes,
                                     bool pin_shared);
uint32_t mglRenderSyncResource(uint32_t current_id,
                                 uint32_t kind,
                                 void *mtl_object,
                                 uint64_t size_bytes,
                                 bool pin_shared);
/* Sampler states are immutable snapshots. A new Metal sampler keeps the
 * previous id so an already recorded draw still samples with the old wrap. */
uint32_t mglRenderPublishDistinctResource(uint32_t current_id,
                                            uint32_t kind,
                                            void *mtl_object);
void mglRenderUnregisterResource(uint32_t resource_id);
/* Non-blocking deferred retirement of a v2 resource ID after the next
 * submitted packet chunk completes on the encode thread. */
void mglRenderRetireResource(uint32_t resource_id);

/* Register/unregister compiled Metal shader functions for v2 PSO resolution. */
void mglRenderRegisterProgramFunctions(uint64_t program_key,
                                         void *vs_function,
                                         void *fs_function,
                                         void *cs_function);
void mglRenderRegisterProgramLodBiasFunctions(uint64_t program_key,
                                                void *vs_lod_bias_fn,
                                                void *fs_lod_bias_fn);
void mglRenderEnsureProgramLodBiasFunctions(void *program,
                                              int vs_lod_bias,
                                              int fs_lod_bias);
void mglRenderRegisterProgramReductionFunctions(uint64_t program_key,
                                                  void *vs_reduction_fn,
                                                  void *fs_reduction_fn);
void mglRenderRegisterProgramReductionFunctionsEx(uint64_t program_key,
                                                    void *vs_reduction_fn,
                                                    void *fs_reduction_fn,
                                                    int vs_lod_bias,
                                                    int fs_lod_bias);
void mglRenderEnsureProgramReductionFunctions(void *program,
                                                int vs_reduction,
                                                int fs_reduction);
void mglRenderEnsureProgramReductionFunctionsEx(void *program,
                                                  int vs_reduction,
                                                  int fs_reduction,
                                                  int vs_lod_bias,
                                                  int fs_lod_bias);
void mglRenderRegisterProgramAdvancedBlendFunction(uint64_t program_key,
                                                   uint32_t eq_index,
                                                   int no_frag_depth,
                                                   void *fs_blend_fn);
void mglRenderEnsureProgramAdvancedBlendFunction(void *program,
                                                 uint32_t eq_index,
                                                 int no_frag_depth);
void mglRenderRegisterProgramNoFragDepthFunction(uint64_t program_key,
                                                   void *fs_no_depth_fn);
void mglRenderEnsureProgramNoFragDepthFunction(void *program);
void mglRenderRegisterProgramAlphaToCoverageFunction(uint64_t program_key,
                                                     int no_frag_depth,
                                                     void *fs_a2c_fn);
void mglRenderEnsureProgramAlphaToCoverageFunction(void *program,
                                                   int no_frag_depth);
void mglRenderRegisterProgramPointSizeFunction(uint64_t program_key,
                                               int vs_lod_bias,
                                               int vs_reduction,
                                               void *vs_ps_fn);
void mglRenderEnsureProgramPointSizeFunction(void *program,
                                             int vs_lod_bias,
                                             int vs_reduction);
void mglRenderRegisterProgramFp16ColorOutFunction(uint64_t program_key,
                                                  uint32_t combo_mask,
                                                  void *fs_fp16_fn);
void mglRenderEnsureProgramFp16ColorOutFunction(void *program,
                                                int fs_lod_bias,
                                                int fs_reduction,
                                                int no_frag_depth);
void mglRenderRegisterProgramLogicOpFunction(uint64_t program_key,
                                             uint64_t logic_op_key,
                                             void *fs_logic_op_fn);
void mglRenderEnsureProgramLogicOpFunction(void *program,
                                           uint64_t logic_op_key);
int mglRenderIssueProvokingLastArrayDraw(void *shadow_ptr,
                                         void *memory_pool_ptr,
                                         void *timeline_ptr,
                                         uint32_t gl_mode,
                                         uint32_t first,
                                         uint32_t count,
                                         uint32_t instances,
                                         uint32_t base_instance);
int mglRenderIssueProvokingLastIndexedDraw(void *renderer_user,
                                           void *shadow_ptr,
                                           void *memory_pool_ptr,
                                           void *timeline_ptr,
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
void *mglRenderAcquireProvokingLastIbo(void *renderer_user,
                                       uint32_t gl_mode,
                                       uint16_t pkt_flags,
                                       const void *ibo_mtl,
                                       uint32_t restart_enable,
                                       uint32_t restart_fixed,
                                       uint32_t restart_index,
                                       uint32_t *out_mtl_prim,
                                       uint32_t *out_mtl_idx_type,
                                       uint32_t *out_prim_verts,
                                       uint32_t *out_elem_width,
                                       uint64_t *out_ibo_len);
void mglRenderReleaseProvokingLastIbo(void *rotated_mtl_buf);
uint32_t mglRenderGetDefaultFramebufferColorPixelFormat(void);
void mglRenderSetProgramComputeLocalSize(uint64_t program_key,
                                           uint32_t lx,
                                           uint32_t ly,
                                           uint32_t lz,
                                           uint32_t threadgroup_bytes);
void mglRenderUnregisterProgramFunctions(uint64_t program_key);

/* Hand a Metal drawable to be presented by the next MGL_OP_PRESENT on packetQueue. */
void mglRenderSetPendingPresentDrawable(void *drawable);

/* Provide the live default framebuffer Metal textures (color/depth/stencil)
 * so engBeginRenderPassFB can encode passes targeting fb->is_default_fbo. */
void mglRenderSetDefaultFramebufferTextures(void *color_tex,
                                              void *depth_tex,
                                              void *stencil_tex);
void mglRenderSetDefaultFramebufferColorTexture(void *color_tex);
void mglRenderSetDefaultFramebufferFormats(uint32_t color_pf,
                                           uint32_t depth_pf,
                                           uint32_t stencil_pf);
void mglRenderThrottleFramePacing(void);
uint64_t mglRenderDefaultFramebufferEpoch(void);
uint32_t mglRenderGetDrawableResourceId(void *drawable_tex);
void mglRenderGetDefaultFramebufferSize(uint32_t *out_width,
                                          uint32_t *out_height);

/* Allocate a slice from the v2 UMA Shared upload ring for MGL_BLK_UNIFORMS.
 * Returns true on success with the registered MGLResourceId, byte offset,
 * and CPU-writable pointer. */
bool mglRenderAllocUniformSlice(uint32_t size,
                                  uint32_t align,
                                  uint32_t *out_res_id,
                                  uint32_t *out_offset,
                                  void **out_cpu_ptr);

/* Convert a GL vertex buffer attribute (GL_DOUBLE, GL_FIXED, int->float,
 * packed 10_10_10_2 / 10F_11F_11F, BGRA, integer sign) into a v2 UMA upload
 * slice using mglRenderConvertVertexBuffer. Returns true on success. */
bool mglRenderConvertVertexBufferSlice(void *source_buffer,
                                         const void *conversion,
                                         uint32_t *out_res_id,
                                         uint32_t *out_offset,
                                         uint32_t *out_stride);

/* Repack an unaligned-stride/offset GL vertex attribute into a 4-byte-aligned
 * v2 UMA upload slice so Metal vertex descriptors accept arbitrary GL strides. */
bool mglRenderRepackAlignedVertexSlice(void *source_buffer,
                                         uint64_t binding_offset,
                                         uint32_t relative_offset,
                                         uint32_t src_stride,
                                         uint32_t elem_bytes,
                                         uint32_t *out_res_id,
                                         uint32_t *out_offset,
                                         uint32_t *out_stride);

/* Control v2 async shader compiler concurrency (glMaxShaderCompilerThreadsKHR). */
void mglRenderSetMaxShaderCompilerThreads(uint32_t count);

/* Query live v2 executor counters for diagnostics / regression tests. */
void mglRenderGetStats(uint64_t *packets_executed,
                         uint64_t *draws_issued,
                         uint64_t *multi_draw_batches,
                         uint64_t *compute_dispatches,
                         uint64_t *blit_copies);

/* Poll or wait for a v2 query result (sample / timer / timestamp) by ticket.
 * Returns true if the ticket is tracked by v2; sets *out_ready and *out_value. */
bool mglRenderQueryPoll(uint32_t ticket,
                          bool wait,
                          bool *out_ready,
                          uint64_t *out_value);
bool mglRenderQueryIsCommitted(uint32_t ticket);
void mglRenderQueryRelease(uint32_t ticket);

/* The next mesh XFB draw binds this buffer at `byte_offset`. */
void mglRenderNoteMeshBase(uint32_t base_instance);
int mglRenderTakeMeshBase(uint32_t *base_instance);

/* Queue the atomic-counter buffer a mesh draw increments. */
void mglRenderNoteCullCapture(void *buffer,
                                uint32_t first_instance,
                                uint32_t instance_stride,
                                uint32_t distance_count,
                                void *index_plan,
                                void *index_buf);

/* Resolve a registered v2 MGLResourceId to its opaque backend object handle. */
void *mglRenderGetResourceHandle(uint32_t resource_id);

/* Run a VS vertex-capture pass (MGL_VARIANT_TESS_CAPTURE or MGL_VARIANT_CULL_CAPTURE)
 * directly on the v2 command queue using the synced v2 frontend state blocks.
 * Returns a retained Shared Metal buffer on success (NULL on failure). */
void *mglRenderRunVsCaptureWithIndices(void *vs_program,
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
                                         uint32_t draw_id,
                                         uint32_t wait_for_cpu,
                                         const uint32_t *override_indices,
                                         uint32_t override_index_count);

void *mglRenderRunVsCapture(void *vs_program,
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
                              uint32_t draw_id,
                              uint32_t wait_for_cpu);

/* Run gl_CullDistance vertex capture directly on the v2 queue (zero legacy CB
 * commit) and enqueue the capture note for the immediately following v2 draw.
 * Returns 1 if captured and noted, 0 otherwise. */
int mglRenderPrepareCullCapture(void *vs_program,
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
int mglRenderIssueCullArrayDraw(void *shadow,
                                  uint32_t gl_mode,
                                  uint32_t first,
                                  uint32_t count,
                                  uint32_t instances,
                                  uint32_t base_instance);

/* Indexed form. Uses the index plan stored with the note. */
int mglRenderIssueCullIndexedDraw(void *shadow,
                                    uint32_t gl_mode,
                                    uint32_t instances,
                                    uint32_t base_instance);

/* Emulate non-native GL primitive topologies (GL_TRIANGLE_FAN, GL_LINE_LOOP,
 * adjacency modes) and GL_UNSIGNED_BYTE index streams directly inside the v2
 * render encoder without draining to the legacy host path.
 * Returns 1 when handled (including valid degenerate no-ops), 0 if the caller
 * should issue the native draw. */
int mglRenderIssueEmulatedArrayDraw(void *renderer_user,
                                      void *shadow,
                                      void *memory_pool,
                                      void *timeline,
                                      uint32_t gl_mode,
                                      uint32_t first,
                                      uint32_t count,
                                      uint32_t instances,
                                      uint32_t base_instance);

int mglRenderIssueEmulatedIndexedDraw(void *renderer_user,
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
/* Shared expansion helpers (used by mgl_gs_mesh.cpp and mgl_tess_general.cpp).
 * All work executes FIFO on r.packetQueue with MGLTimeline synchronization. */
void *mglRenderExpansionBeginCb(void **out_device, void **out_resources);
int mglRenderExpansionGetDeviceAndResources(void **out_device, void **out_resources);
void *mglRenderZeroDummyBuffer64(void);
int mglRenderAcquireScratchBuffer(uint64_t min_bytes,
                                    int pin_shared,
                                    void **out_mtl_buffer,
                                    void **out_cpu_ptr,
                                    uint64_t *out_capacity,
                                    uint32_t *out_size_class);
void mglRenderRecycleScratchBuffer(void *mtl_buffer,
                                     void *cpu_ptr,
                                     uint64_t capacity,
                                     uint32_t size_class,
                                     int pin_shared,
                                     int already_idle);
void mglRenderExpansionCommitCb(void *mtl_cb, int wait_for_cpu);
int mglRenderExpansionBeginRaster(void *mtl_cb,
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
int mglRenderExpansionBeginRasterSample(void *mtl_cb,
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
int mglRenderExpansionBeginNativeTess(void *mtl_cb,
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
void mglRenderExpansionEndRaster(void *mtl_cb, void *mtl_renc, int wait_for_cpu);

typedef struct MGLExpansionBlocks {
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
    uint32_t draw_id;
} MGLExpansionBlocks;

/* Execute a general Geometry Shader draw (AIR 2.9 Metal Mesh Shader + optional
 * XFB scatter) directly on the v2 queue using the synced v2 frontend state
 * blocks. Optional pending_tes_input allows Tessellation -> GS handoff without
 * a second VS capture.
 * Returns 1 if handled, 0 if not eligible. */
int mglRenderExecuteGeneralGs(void *glm_ctx,
                                const MGLExpansionBlocks *blocks,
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
int mglRenderExecuteGeneralTess(void *glm_ctx,
                                  const MGLExpansionBlocks *blocks,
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
int mglRenderFramebufferIsEmulatedMS(void *resources_tbl, const void *fb_block);
void mglRenderFramebufferShiftSampleSlice(void *resources_tbl,
                                            void *fb_block_inout,
                                            uint32_t sample_slice);
void mglRenderNoteEmulatedMSFramebuffer(void *command_buffer,
                                          void *resources_tbl,
                                          const void *fb_block,
                                          uint32_t color_mask,
                                          int note_depth,
                                          int note_stencil);
void mglRenderPostDepthSnapshotBegin(void *command_buffer,
                                       void *resources_tbl,
                                       const void *fb_block,
                                       void **out_depth_snap,
                                       void **out_stencil_snap);
void mglRenderPostDepthBind(void *mtl_renc,
                              void *depth_snap,
                              void *stencil_snap,
                              const void *ds_block,
                              const void *fb_block,
                              int in_sample_loop);
void mglRenderPostDepthSnapshotEnd(void *depth_snap, void *stencil_snap);
int mglRenderTexturesAliasUnderlying(const void *mtl_tex_a, const void *mtl_tex_b);
const void *mglRenderTextureAliasRoot(const void *mtl_tex);
int mglRenderGetTextureDims(const void *mtl_tex,
                            uint32_t level,
                            uint32_t *out_w,
                            uint32_t *out_h,
                            uint32_t *out_samples);
uint32_t mglRenderFeedbackSnapshotCreateBatch(void *command_buffer,
                                              void *const *mtl_src_texs,
                                              void **out_snap_texs,
                                              uint32_t count);
void mglRenderFeedbackSnapshotRelease(void *mtl_snap_tex);
void mglRenderInvalidateIndexRangeCacheForMtlBuffer(const void *mtl_buf);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_API_ENGINE_H */
