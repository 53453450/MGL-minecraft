/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_FRONTEND_BLOCK_POOL_H
#define MGL_FRONTEND_BLOCK_POOL_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_state_blocks.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBlockPool MGLBlockPool;

MGLBlockPool *mglBlockPoolCreate(void);
void mglBlockPoolDestroy(MGLBlockPool *pool);

/* Compute 64-bit content hash over block bytes (skipping the first 8-byte
 * content_hash field). */
uint64_t mglBlockHashBytes(const void *block_data, size_t size);

/* Intern an immutable block. Returns MGL_BLOCK_ID_INVALID on error.
 * Increments the returned block's refcount by 1. */
MGLBlockId mglBlockPoolIntern(MGLBlockPool *pool,
                              MGLBlockKind kind,
                              const void *block_data,
                              size_t size);

void mglBlockPoolRetain(MGLBlockPool *pool, MGLBlockKind kind, MGLBlockId id);
void mglBlockPoolRelease(MGLBlockPool *pool, MGLBlockKind kind, MGLBlockId id);

const void *mglBlockPoolGet(const MGLBlockPool *pool,
                            MGLBlockKind kind,
                            MGLBlockId id);

void mglBlockPoolStats(const MGLBlockPool *pool,
                       uint64_t *hits_out,
                       uint64_t *misses_out,
                       uint32_t *live_blocks_out);

void mglBlockPoolKindStats(const MGLBlockPool *pool,
                           MGLBlockKind kind,
                           uint64_t *hits_out,
                           uint64_t *misses_out,
                           uint32_t *live_blocks_out);

const char *mglBlockKindName(MGLBlockKind kind);

double mglBlockPoolHitRate(const MGLBlockPool *pool);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_BLOCK_POOL_H */
