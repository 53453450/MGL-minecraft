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

MGLResourceTable *mglResourceTableCreate(uint32_t initial_capacity);
void mglResourceTableDestroy(MGLResourceTable *table);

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

/* Buffer renaming: swap the underlying Metal object on an existing ResourceId
 * and return the previous object + its last_used_timeline for RetireQueue. */
bool mglResourceTableReplaceObject(MGLResourceTable *table,
                                   MGLResourceId id,
                                   void *new_mtl_object,
                                   uint64_t new_size_bytes,
                                   void **old_mtl_object_out,
                                   MGLTimelineValue *old_timeline_out);

/* Free a handle slot and bump its generation; returns the old mtl_object so
 * the caller can push it to MGLRetireQueue. */
bool mglResourceTableFree(MGLResourceTable *table,
                          MGLResourceId id,
                          void **old_mtl_object_out,
                          MGLTimelineValue *old_timeline_out);

uint32_t mglResourceTableLiveCount(const MGLResourceTable *table);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_RESOURCE_TABLE_H */
