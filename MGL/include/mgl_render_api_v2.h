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

/* Register/unregister a Metal object in the v2 MGLResourceTable. */
uint32_t mglRenderV2RegisterResource(uint32_t kind,
                                     void *mtl_object,
                                     uint64_t size_bytes,
                                     bool pin_shared);
void mglRenderV2UnregisterResource(uint32_t resource_id);

/* Query live v2 executor counters for diagnostics / regression tests. */
void mglRenderV2GetStats(uint64_t *packets_executed,
                         uint64_t *draws_issued,
                         uint64_t *multi_draw_batches,
                         uint64_t *compute_dispatches,
                         uint64_t *blit_copies);

#ifdef __cplusplus
}
#endif

#endif /* MGL_RENDER_API_V2_H */
