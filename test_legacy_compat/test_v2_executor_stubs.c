/* SPDX-License-Identifier: LGPL-3.0-only
 * Dry-run stubs for standalone headless v2 executor tests
 * (test_v2_pipeline, test_encode_thread, test_v2_runtime).
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

void mglRenderV2NoteEmulatedMSColor(void *command_buffer,
                                    const void *texture,
                                    uint32_t base_slice,
                                    uint32_t samples) {
    (void)command_buffer; (void)texture; (void)base_slice; (void)samples;
}

void mglRenderV2FlushEmulatedMSColor(void *command_buffer) {
    (void)command_buffer;
}

uint64_t mglRenderV2BindlessEpoch(void) {
    return 0u;
}

void mglRenderV2BindBindlessHeap(void *renderer, void *encoder) {
    (void)renderer; (void)encoder;
}

uint32_t mglRenderV2ProgramMeshInvocations(uint64_t program_key) {
    (void)program_key;
    return 1u;
}

bool mglRenderV2AllocUniformSlice(uint32_t size,
                                  uint32_t align,
                                  uint32_t *out_res_id,
                                  uint32_t *out_offset,
                                  void **out_cpu_ptr) {
    (void)size; (void)align; (void)out_res_id; (void)out_offset; (void)out_cpu_ptr;
    return false;
}

void mglRenderV2NoteMeshXfbWrittenPtr(void *word) { (void)word; }

int mglRenderV2TakeMeshPlain(int32_t words[4]) { (void)words; return 0; }
int mglRenderV2TakeMeshBase(uint32_t *base_instance) { (void)base_instance; return 0; }
int mglRenderV2TakeMeshAtomic(uint32_t *resource_id) { (void)resource_id; return 0; }
int mglRenderV2TakeMeshSsbo(uint32_t *resource_id, uint32_t *byte_size) {
    (void)resource_id; (void)byte_size; return 0;
}
int mglRenderV2TakeMeshUbo(uint32_t *resource_id) { (void)resource_id; return 0; }
int mglRenderV2TakeMeshImage(uint32_t *resource_id) { (void)resource_id; return 0; }
int mglRenderV2TakeMeshTex(uint32_t *texture_id, uint32_t *sampler_id) {
    (void)texture_id; (void)sampler_id; return 0;
}
int mglRenderV2TakeMeshXfb2(uint32_t *id0, uint32_t *off0,
                            uint32_t *id1, uint32_t *off1,
                            uint32_t *prim_limit) {
    (void)id0; (void)off0; (void)id1; (void)off1; (void)prim_limit;
    return 0;
}
int mglRenderV2IssueCullArrayDraw(void *shadow, uint32_t gl_mode,
                                  uint32_t first, uint32_t count,
                                  uint32_t instances, uint32_t base_instance) {
    (void)shadow; (void)gl_mode; (void)first; (void)count;
    (void)instances; (void)base_instance;
    return 0;
}
int mglRenderV2IssueCullIndexedDraw(void *shadow, uint32_t gl_mode,
                                    uint32_t instances, uint32_t base_instance) {
    (void)shadow; (void)gl_mode; (void)instances; (void)base_instance;
    return 0;
}
int mglRenderV2IssueEmulatedArrayDraw(void *renderer_user, void *shadow,
                                      void *memory_pool, void *timeline,
                                      uint32_t gl_mode, uint32_t first,
                                      uint32_t count, uint32_t instances,
                                      uint32_t base_instance) {
    (void)renderer_user; (void)shadow; (void)memory_pool; (void)timeline;
    (void)gl_mode; (void)first; (void)count; (void)instances; (void)base_instance;
    return 0;
}
int mglRenderV2IssueEmulatedIndexedDraw(void *renderer_user, void *shadow,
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
void mglRenderFillFragCoordSlot(int use_fragcoord, int use_sample,
                                uint32_t pass_height, int lower_left,
                                uint32_t num_samples, uint32_t sample_buffers,
                                int ms_loop, uint32_t forced_sample_id,
                                int point_coord_lower_left, float out[5]) {
    (void)use_fragcoord; (void)use_sample; (void)pass_height; (void)lower_left;
    (void)num_samples; (void)sample_buffers; (void)ms_loop;
    (void)forced_sample_id; (void)point_coord_lower_left;
    if (out) memset(out, 0, sizeof(float) * 5u);
}

void *mglRenderV2MtlDevice(void *renderer_user) {
    (void)renderer_user;
    return NULL;
}

void mglV2TessScratchRelease(void *scratch) { (void)scratch; }

int mglV2NativeTessNeedsTcs(const void *op, void *lookup, const void *block_store) {
    (void)op; (void)lookup; (void)block_store;
    return 0;
}

int mglV2DispatchNativeTCS(void *enc, void *resources, const void *op,
                           void *lookup, const void *block_store, void *device,
                           void *out_scratch) {
    (void)enc; (void)resources; (void)op; (void)lookup; (void)block_store;
    (void)device; (void)out_scratch;
    return -1;
}

int mglV2EncodeNativeTessDraw(void *shadow, void *resources, void *pool,
                              const void *op, void *lookup,
                              const void *block_store, void *mtl_device,
                              const void *scratch) {
    (void)shadow; (void)resources; (void)pool; (void)op; (void)lookup;
    (void)block_store; (void)mtl_device; (void)scratch;
    return -1;
}

int mglV2ExecuteNativeTess(void *shadow, void *resources, void *pool,
                           const void *op, void *lookup, const void *block_store,
                           void *mtl_device) {
    (void)shadow; (void)resources; (void)pool; (void)op; (void)lookup;
    (void)block_store; (void)mtl_device;
    return -1;
}

const void *mglRenderV2ResolveTessComputePSO(void *mtl_device, uint64_t program_key) {
    (void)mtl_device; (void)program_key;
    return NULL;
}
