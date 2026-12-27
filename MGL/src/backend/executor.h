/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_EXECUTOR_H
#define MGL_BACKEND_EXECUTOR_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_packet.h"
#include "../lowering/lower_packet.h"
#include "encoder_shadow.h"
#include "hazard_tracker.h"
#include "memory_pool.h"
#include "resource_table.h"
#include "timeline.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional backend hooks for PSO/DS/Pass creation when executing against a live
 * Metal command buffer. All callbacks may be NULL in dry-run unit-test mode. */
typedef struct MGLExecutorHooks {
    void *user;
    const void *(*resolve_pso)(void *user, const MGLPsoKey *key, bool is_mesh_gs);
    const void *(*resolve_pso_blocks)(void *user,
                                      const MGLPsoKey *key,
                                      const MGLBlockProgram *prog,
                                      const MGLBlockVertexInput *vtx,
                                      const MGLBlockFramebuffer *fb,
                                      const MGLBlockBlend *blend,
                                      bool is_mesh_gs);
    const void *(*resolve_ds)(void *user, const MGLDepthStencilKey *key);
    const void *(*resolve_ds_block)(void *user,
                                    const MGLDepthStencilKey *key,
                                    const MGLBlockDepthStencil *ds);
    void *(*begin_render_pass)(void *user, void *mtl_cb, MGLBlockId fbo_blk,
                               bool has_clear, const MGLPayloadClear *clear_data);
    void *(*begin_render_pass_fb)(void *user, void *mtl_cb,
                                  const MGLBlockFramebuffer *fb,
                                  bool has_clear, const MGLPayloadClear *clear_data);
    void (*clear_rect_cb)(void *user, void *mtl_cb,
                          const MGLBlockFramebuffer *fb,
                          const MGLPayloadClear *clear_data);
    void *(*begin_compute_pass)(void *user, void *mtl_cb);
    void *(*begin_blit_pass)(void *user, void *mtl_cb);
    void (*end_pass)(void *user, MGLPassKind kind, void *mtl_encoder);
    void (*resolve_render_pass_stores)(void *user, void *mtl_encoder,
                                       uint8_t dontcare_color_att_mask,
                                       bool dontcare_depth,
                                       bool dontcare_stencil);
    void (*note_pass_split_reason)(void *user, const char *reason);
    bool (*clear_inline_in_pass)(void *user, void *mtl_render_encoder,
                                 const MGLBlockFramebuffer *active_fb,
                                 const MGLPayloadClear *clear_data);
    void (*emit_barrier)(void *user, MGLPassKind kind, void *mtl_encoder,
                         bool buffers, bool textures);
    void (*dispatch_compute)(void *user, void *mtl_compute_encoder,
                             uint32_t gx, uint32_t gy, uint32_t gz);
    void (*dispatch_compute_blocks)(void *user, void *mtl_compute_encoder,
                                    const MGLBlockProgram *prog,
                                    const MGLBlockResources *res,
                                    const MGLBlockUniforms *uni,
                                    uint32_t gx, uint32_t gy, uint32_t gz);
    void (*dispatch_compute_indirect)(void *user, void *mtl_compute_encoder,
                                      const MGLBlockProgram *prog,
                                      const MGLBlockResources *res,
                                      const MGLBlockUniforms *uni,
                                      const void *indirect_buf_mtl,
                                      uint64_t offset);
    void (*blit_copy_buffer)(void *user, void *mtl_blit_encoder,
                             const void *src_mtl, uint64_t src_off,
                             const void *dst_mtl, uint64_t dst_off,
                             uint64_t size);
    bool (*uma_cpu_copy_buffer)(void *user,
                                const void *src_mtl, uint64_t src_off,
                                const void *dst_mtl, uint64_t dst_off,
                                uint64_t size);
    void *(*texture_backing_buffer)(void *user, const void *tex_mtl);
    bool (*query_index_range)(void *user, const void *ibo_mtl,
                              uint32_t index_bytes, uint64_t index_offset,
                              uint32_t index_count, bool restart_enabled,
                              uint32_t restart_index,
                              uint32_t *out_min_index,
                              uint32_t *out_max_index);
    void (*invalidate_index_range)(void *user, const void *buf_mtl);
    void (*blit_copy_image)(void *user, void *mtl_blit_encoder,
                            const void *src_tex_mtl, const void *dst_tex_mtl,
                            const MGLPayloadCopyImage *copy);
    void (*blit_update_texture)(void *user, void *mtl_blit_encoder,
                                const void *src_buf_mtl, uint64_t src_off,
                                uint32_t bytes_per_row, uint32_t bytes_per_image,
                                const void *dst_tex_mtl,
                                uint32_t level, uint32_t slice,
                                uint32_t x, uint32_t y, uint32_t z,
                                uint32_t w, uint32_t h, uint32_t d);
    void (*blit_generate_mipmaps)(void *user, void *mtl_blit_encoder,
                                  const void *tex_mtl);
    void (*blit_framebuffer)(void *user, void *mtl_blit_encoder,
                             const void *src_tex_mtl, const void *dst_tex_mtl,
                             const MGLPayloadBlit *blit);
    void (*blit_framebuffer_cb)(void *user, void *mtl_cb,
                                const void *src_tex_mtl, const void *dst_tex_mtl,
                                const MGLPayloadBlit *blit);
    void (*query_control)(void *user, MGLLoweredOpKind kind,
                          void *mtl_cb, void *mtl_encoder,
                          uint32_t query_id, uint32_t target, uint32_t index);
    void (*xfb_control)(void *user, uint32_t pkt_kind, uint32_t prim_mode);
    uint64_t (*resolve_fence_ticket)(void *user, uint64_t ticket, void *mtl_cb);
    void (*bind_fence_ticket)(void *user, uint64_t ticket, uint64_t sig_val);
    void (*present_drawable)(void *user, void *mtl_cb);
} MGLExecutorHooks;

typedef struct MGLExecutorStats {
    uint64_t packets_executed;
    uint64_t ops_executed;
    uint64_t passes_opened;
    uint64_t barriers_emitted;
    uint64_t draws_issued;
    uint64_t multi_draw_batches;
    uint64_t mesh_gs_draws;
    uint64_t compute_dispatches;
    uint64_t blit_copies;
    uint64_t uma_cpu_buffer_copies;
    uint64_t uma_cpu_buffer_copy_bytes;
    uint64_t blit_buffer_copies;
    uint64_t queries_executed;
    uint64_t xfb_ops;
    uint64_t timeline_signals;
    uint64_t presents;
    uint64_t draw_skipped_missing_ibo;
    uint64_t draw_skipped_missing_indirect;
    uint64_t draw_skipped_missing_pso;
    uint64_t deferred_stores_discarded;
    uint64_t render_passes_merged;
    uint64_t inline_clears;
    uint64_t redundant_clears_skipped;
} MGLExecutorStats;

typedef struct MGLExecutor MGLExecutor;

MGLExecutor *mglExecutorCreate(MGLResourceTable *resources,
                               MGLHazardTracker *hazard,
                               MGLMemoryPool *memory_pool,
                               MGLTimeline *timeline,
                               const MGLExecutorHooks *hooks);
void mglExecutorDestroy(MGLExecutor *exec);

/* Begin/End a Metal command buffer scope on the executor. */
void mglExecutorBeginCommandBuffer(MGLExecutor *exec, void *mtl_command_buffer);
void mglExecutorEndCommandBuffer(MGLExecutor *exec);
bool mglExecutorHasPendingClears(const MGLExecutor *exec);
void mglExecutorFlushPendingClears(MGLExecutor *exec);

/* Notify executors that a Metal texture was mutated outside the packet stream
 * (e.g. direct replaceRegion or direct clear-slices). Pass NULL to conservatively
 * invalidate all clean-clear tracking. */
void mglExecutorNoteExternalTextureWrite(const void *mtl_tex);

/* Execute a contiguous slice of v2 MGLPackets through:
 *   mglLowerPacket -> mglHazardTrackerPrepareOp -> MGLEncoderShadow -> Metal. */
int mglExecutorExecutePackets(MGLExecutor *exec,
                              const MGLPacket *packets,
                              uint32_t packet_count,
                              const uint8_t *payload_base,
                              uint32_t payload_size,
                              MGLBlockLookupFn lookup,
                              const void *block_store);

MGLExecutorStats mglExecutorGetStats(const MGLExecutor *exec);
const MGLEncoderShadow *mglExecutorGetShadow(const MGLExecutor *exec);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_EXECUTOR_H */
