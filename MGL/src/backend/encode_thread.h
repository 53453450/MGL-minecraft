/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_ENCODE_THREAD_H
#define MGL_BACKEND_ENCODE_THREAD_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_packet.h"
#include "../lowering/lower_packet.h"
#include "executor.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*MGLEncodeChunkReleaseFn)(void *chunk_handle, void *user);

typedef struct MGLEncodeWorkItem {
    const MGLPacket        *packets;
    uint32_t                packet_count;
    const uint8_t          *payload_base;
    uint32_t                payload_size;
    MGLBlockLookupFn        lookup_fn;
    const void             *block_store;
    void                   *chunk_handle;
    MGLEncodeChunkReleaseFn release_fn;
    void                   *release_user;
    uint64_t                seq;
    uint64_t                upload_ring_cursor;
    bool                    commit_after;
} MGLEncodeWorkItem;

typedef struct MGLEncodeThreadHooks {
    void *user;
    void *(*begin_command_buffer)(void *user);
    void (*commit_command_buffer)(void *user, void *mtl_cb);
    bool (*resolve_idle_fence_ticket)(void *user, uint64_t ticket);
} MGLEncodeThreadHooks;

typedef struct MGLEncodeThreadStats {
    uint64_t chunks_submitted;
    uint64_t chunks_encoded;
    uint64_t chunks_completed;
    uint64_t encoded_ring_cursor;
    uint64_t kicks;
    uint64_t commits;
    uint64_t backpressure_waits;
} MGLEncodeThreadStats;

typedef struct MGLEncodeThread MGLEncodeThread;

/* Create an encode thread bound to `exec`. Pass `async_enabled = false` for
 * synchronous inline execution (e.g. MGL_ENCODE_THREAD=0 debugging). */
MGLEncodeThread *mglEncodeThreadCreate(MGLExecutor *exec,
                                       bool async_enabled,
                                       const MGLEncodeThreadHooks *hooks);

void mglEncodeThreadDestroy(MGLEncodeThread *et);

/* Submit a chunk of MGLPackets to the encode thread. Blocks briefly on
 * backpressure if the SPSC ring is full. Returns the assigned sequence ID. */
uint64_t mglEncodeThreadSubmit(MGLEncodeThread *et,
                               const MGLEncodeWorkItem *item);

/* Non-blocking wake/kick (used by glFlush and glClientWaitSync(0) auto-kick). */
void mglEncodeThreadKick(MGLEncodeThread *et);

/* Wait until all submitted chunks (up to current submitted seq) have been
 * encoded and their release callbacks invoked. */
void mglEncodeThreadDrain(MGLEncodeThread *et);

MGLEncodeThreadStats mglEncodeThreadGetStats(const MGLEncodeThread *et);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_ENCODE_THREAD_H */
