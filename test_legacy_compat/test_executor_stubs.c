/* SPDX-License-Identifier: LGPL-3.0-only
 * Dry-run stubs for standalone headless v2 executor tests
 * (test_packet_pipeline, test_encode_thread, test_runtime).
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

void mglRenderNoteEmulatedMSColor(void *command_buffer,
                                    const void *texture,
                                    uint32_t base_slice,
                                    uint32_t samples) {
    (void)command_buffer; (void)texture; (void)base_slice; (void)samples;
}

void mglRenderFlushEmulatedMSColor(void *command_buffer) {
    (void)command_buffer;
}

uint64_t mglRenderBindlessEpoch(void) {
    return 0u;
}

uint64_t mglRenderSamplerGpuResourceId(const void *mtl_sampler) {
    (void)mtl_sampler;
    return 0u;
}

void mglRenderBindBindlessHeap(void *renderer, void *encoder) {
    (void)renderer; (void)encoder;
}

int mglRenderActivePassHasVisibility(void) {
    return 0;
}


bool mglRenderAllocUniformSlice(uint32_t size,
                                  uint32_t align,
                                  uint32_t *out_res_id,
                                  uint32_t *out_offset,
                                  void **out_cpu_ptr) {
    (void)size; (void)align; (void)out_res_id; (void)out_offset; (void)out_cpu_ptr;
    return false;
}


int mglRenderTakeMeshBase(uint32_t *base_instance) { (void)base_instance; return 0; }
int mglRenderIssueCullArrayDraw(void *shadow, uint32_t gl_mode,
                                  uint32_t first, uint32_t count,
                                  uint32_t instances, uint32_t base_instance) {
    (void)shadow; (void)gl_mode; (void)first; (void)count;
    (void)instances; (void)base_instance;
    return 0;
}
int mglRenderIssueCullIndexedDraw(void *shadow, uint32_t gl_mode,
                                    uint32_t instances, uint32_t base_instance) {
    (void)shadow; (void)gl_mode; (void)instances; (void)base_instance;
    return 0;
}
int mglRenderIssueEmulatedArrayDraw(void *renderer_user, void *shadow,
                                      void *memory_pool, void *timeline,
                                      uint32_t gl_mode, uint32_t first,
                                      uint32_t count, uint32_t instances,
                                      uint32_t base_instance) {
    (void)renderer_user; (void)shadow; (void)memory_pool; (void)timeline;
    (void)gl_mode; (void)first; (void)count; (void)instances; (void)base_instance;
    return 0;
}
int mglRenderIssueEmulatedIndexedDraw(void *renderer_user, void *shadow,
                                        void *memory_pool, void *timeline,
                                        uint32_t gl_mode, uint16_t pkt_flags,
                                        const void *ibo_mtl, uint32_t index_offset,
                                        uint32_t count, uint32_t instances,
                                        int32_t base_vertex, uint32_t base_instance,
                                        uint32_t restart_enable, uint32_t restart_fixed,
                                        uint32_t restart_index) {
    (void)renderer_user; (void)shadow; (void)memory_pool; (void)timeline;
    (void)gl_mode; (void)pkt_flags; (void)ibo_mtl; (void)index_offset;
    (void)count; (void)instances; (void)base_vertex; (void)base_instance;
    (void)restart_enable; (void)restart_fixed; (void)restart_index;
    return 0;
}
int mglRenderIssueProvokingLastArrayDraw(void *shadow_ptr,
                                         void *memory_pool_ptr,
                                         void *timeline_ptr,
                                         uint32_t gl_mode,
                                         uint32_t first,
                                         uint32_t count,
                                         uint32_t instances,
                                         uint32_t base_instance) {
    (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)first; (void)count;
    (void)instances; (void)base_instance;
    return 0;
}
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
                                           uint32_t restart_index) {
    (void)renderer_user; (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)pkt_flags; (void)ibo_mtl; (void)index_offset;
    (void)count; (void)instances; (void)base_vertex; (void)base_instance;
    (void)restart_enable; (void)restart_fixed; (void)restart_index;
    return 0;
}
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
                                       uint64_t *out_ibo_len) {
    (void)renderer_user; (void)gl_mode; (void)pkt_flags; (void)ibo_mtl;
    (void)restart_enable; (void)restart_fixed; (void)restart_index;
    (void)out_mtl_prim; (void)out_mtl_idx_type; (void)out_prim_verts;
    (void)out_elem_width; (void)out_ibo_len;
    return (void *)0;
}
void mglRenderReleaseProvokingLastIbo(void *rotated_mtl_buf) {
    (void)rotated_mtl_buf;
}
const void *mglRenderTextureAliasRoot(const void *mtl_tex) {
    return mtl_tex;
}
void mglRenderFillFragCoordSlot(int use_fragcoord, int use_sample,
                                uint32_t pass_height, int lower_left,
                                uint32_t num_samples, uint32_t sample_buffers,
                                int ms_loop, uint32_t forced_sample_id,
                                int point_coord_lower_left,
                                int sample_shading_active,
                                uint32_t effective_sample_mask,
                                float out[6]) {
    (void)use_fragcoord; (void)use_sample; (void)pass_height; (void)lower_left;
    (void)num_samples; (void)sample_buffers; (void)ms_loop;
    (void)forced_sample_id; (void)point_coord_lower_left;
    (void)sample_shading_active; (void)effective_sample_mask;
    if (out) memset(out, 0, sizeof(float) * 6u);
}

void *mglRenderMtlDevice(void *renderer_user) {
    (void)renderer_user;
    return NULL;
}

void mglRenderClampViewport(double x, double y, double w, double h,
                            uint32_t rt_w, uint32_t rt_h,
                            double *ox, double *oy, double *ow, double *oh) {
    (void)rt_w; (void)rt_h;
    if (ox) *ox = x;
    if (oy) *oy = y;
    if (ow) *ow = w;
    if (oh) *oh = h;
}

void mglRenderStandardSamplePosition(uint32_t num_samples, uint32_t sample_index,
                                     float *out_x, float *out_y) {
    (void)num_samples; (void)sample_index;
    if (out_x) *out_x = 0.5f;
    if (out_y) *out_y = 0.5f;
}

int mglRenderFramebufferIsEmulatedMS(void *resources_tbl, const void *fb_block) {
    (void)resources_tbl; (void)fb_block;
    return 0;
}

void mglRenderFramebufferShiftSampleSlice(void *resources_tbl, void *fb_block,
                                            uint32_t sample_index) {
    (void)resources_tbl; (void)fb_block; (void)sample_index;
}

void mglRenderNoteEmulatedMSFramebuffer(void *resources_tbl, const void *fb_block) {
    (void)resources_tbl; (void)fb_block;
}

void mglRenderPostDepthSnapshotBegin(void *mtl_cb, void *resources_tbl,
                                       const void *fb_block) {
    (void)mtl_cb; (void)resources_tbl; (void)fb_block;
}

void mglRenderPostDepthBind(void *mtl_render_encoder, void *resources_tbl,
                              const void *fb_block) {
    (void)mtl_render_encoder; (void)resources_tbl; (void)fb_block;
}

void mglRenderPostDepthSnapshotEnd(void) {}

int mglRenderTexturesAliasUnderlying(const void *mtl_tex_a, const void *mtl_tex_b) {
    return (mtl_tex_a && mtl_tex_a == mtl_tex_b) ? 1 : 0;
}

__attribute__((weak))
int mglRenderGetTextureDims(const void *mtl_tex,
                            uint32_t level,
                            uint32_t *out_w,
                            uint32_t *out_h,
                            uint32_t *out_samples) {
    (void)mtl_tex; (void)level;
    if (out_w) *out_w = 0u;
    if (out_h) *out_h = 0u;
    if (out_samples) *out_samples = 1u;
    return 0;
}

uint32_t mglRenderFeedbackSnapshotCreateBatch(void *command_buffer,
                                              void *const *mtl_src_texs,
                                              void **out_snap_texs,
                                              uint32_t count) {
    (void)command_buffer;
    (void)mtl_src_texs;
    if (out_snap_texs && count > 0u) {
        memset(out_snap_texs, 0, count * sizeof(void *));
    }
    return 0u;
}

void mglRenderFeedbackSnapshotRelease(void *mtl_snap_tex) {
    (void)mtl_snap_tex;
}

void mglRenderInvalidateIndexRangeCacheForMtlBuffer(const void *mtl_buf) {
    (void)mtl_buf;
}

uint64_t mglTimelineCurrentValue(const void *tl) {
    (void)tl;
    return 0u;
}

