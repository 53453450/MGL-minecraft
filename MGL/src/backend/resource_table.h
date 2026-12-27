/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_RESOURCE_TABLE_H
#define MGL_BACKEND_RESOURCE_TABLE_H

#include "../abi/mgl_handles.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBackendResource {
    MGLResourceKind  kind;
    void            *mtl_object;
    uint64_t         size_bytes;
    MGLTimelineValue last_used_timeline;
    bool             pin_shared; /* Persistent/map-write/TBO: never promote to Private */
} MGLBackendResource;

typedef struct MGLResourceTable MGLResourceTable;

/* Optional ownership hooks.  The table is a borrowed registry by default.
 * When a retain/release pair is installed the table keeps one strong reference
 * per registered object, so an id stays dereferenceable for packets that are
 * still queued or encoded in flight even after the owning GL object drops its
 * own reference.  The table releases that reference on replace / free / destroy;
 * callers keep owning their own reference either way. */
typedef void *(*MGLResourceRetainFn)(void *mtl_object);
typedef void (*MGLResourceReleaseFn)(void *mtl_object);
typedef void *(*MGLResourceAliasRootFn)(void *mtl_object);

MGLResourceTable *mglResourceTableCreate(uint32_t initial_capacity);
void mglResourceTableDestroy(MGLResourceTable *table);

void mglResourceTableSetOwnership(MGLResourceTable *table,
                                  MGLResourceRetainFn retain_fn,
                                  MGLResourceReleaseFn release_fn);
void mglResourceTableSetAliasRootFn(MGLResourceTable *table,
                                    MGLResourceAliasRootFn alias_root_fn);

/* Allocate a fresh generation-tagged MGLResourceId in O(1). */
MGLResourceId mglResourceTableAlloc(MGLResourceTable *table,
                                    MGLResourceKind kind,
                                    void *mtl_object,
                                    uint64_t size_bytes,
                                    bool pin_shared);

/* Lookup slot in O(1); returns NULL if id is invalid or generation is stale. */
MGLBackendResource *mglResourceTableGet(MGLResourceTable *table,
                                        MGLResourceId id);

const MGLBackendResource *mglResourceTableGetConst(const MGLResourceTable *table,
                                                   MGLResourceId id);

/* Lock-free O(1) lookup returning the slot's Metal object pointer by value. */
void *mglResourceTableGetObject(const MGLResourceTable *table,
                                MGLResourceId id);

/* Lock-free O(1) lookup returning the cached root Metal texture pointer for
 * texture handles (NULL for non-textures or invalid/stale handles). */
void *mglResourceTableGetAliasRoot(const MGLResourceTable *table,
                                   MGLResourceId id);

/* Monotonic counter incremented whenever ReplaceObject swaps an existing id's
 * underlying Metal object, allowing encoder caches to detect in-place swaps. */
uint64_t mglResourceTableReplaceEpoch(const MGLResourceTable *table);

/* Buffer renaming: swap the underlying Metal object on an existing ResourceId.
 * Owning mode (release hook installed): the table retains the incoming object
 * and parks the previous one until the next drain, so `old_mtl_object_out`
 * stays NULL.  Borrowed mode: the previous object is reported for retirement. */
bool mglResourceTableReplaceObject(MGLResourceTable *table,
                                   MGLResourceId id,
                                   void *new_mtl_object,
                                   uint64_t new_size_bytes,
                                   void **old_mtl_object_out,
                                   MGLTimelineValue *old_timeline_out);

/* Free a handle slot and bump its generation.  Owning mode parks the object for
 * the next drain and reports NULL; borrowed mode hands the object back. */
bool mglResourceTableFree(MGLResourceTable *table,
                          MGLResourceId id,
                          void **old_mtl_object_out,
                          MGLTimelineValue *old_timeline_out);

/* Free a handle slot and release the underlying object immediately (outside the
 * table lock) without parking it in the deferred backlog.  Caller guarantees no
 * queued packets still reference `id` (e.g. DeferredRetireQueue after the
 * encode thread has encoded past `retire_after_seq`). */
bool mglResourceTableFreeImmediate(MGLResourceTable *table,
                                   MGLResourceId id);

uint32_t mglResourceTableLiveCount(const MGLResourceTable *table);

/* Release objects that were replaced/freed while packets were still queued.
 * Call once the encoder has caught up (runtime drain / teardown); before that
 * point a deferred object may still be referenced by an in-flight packet. */
void mglResourceTableDrainDeferred(MGLResourceTable *table);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_RESOURCE_TABLE_H */
