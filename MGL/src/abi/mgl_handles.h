/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_ABI_HANDLES_H
#define MGL_ABI_HANDLES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define MGL_ABI_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define MGL_ABI_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* 32-bit opaque backend resource handle: index:20 | gen:12 (0 = invalid). */
typedef uint32_t MGLResourceId;
typedef uint32_t MGLBlockId;
typedef uint64_t MGLTimelineValue;

#define MGL_RESOURCE_ID_INVALID ((MGLResourceId)0u)
#define MGL_BLOCK_ID_INVALID ((MGLBlockId)0u)
#define MGL_RESOURCE_INDEX_BITS 20u
#define MGL_RESOURCE_INDEX_MASK ((1u << MGL_RESOURCE_INDEX_BITS) - 1u)
#define MGL_RESOURCE_GEN_MASK 0xFFFu

typedef enum MGLResourceKind {
    MGL_RES_NONE = 0,
    MGL_RES_BUFFER = 1,
    MGL_RES_TEXTURE = 2,
    MGL_RES_SAMPLER = 3,
    MGL_RES_QUERY_POOL = 4,
} MGLResourceKind;

static inline MGLResourceId mglResourceIdMake(uint32_t index, uint32_t gen)
{
    uint32_t g = gen & MGL_RESOURCE_GEN_MASK;
    if (g == 0u) {
        g = 1u;
    }
    return (g << MGL_RESOURCE_INDEX_BITS) | (index & MGL_RESOURCE_INDEX_MASK);
}

static inline uint32_t mglResourceIdIndex(MGLResourceId id)
{
    return id & MGL_RESOURCE_INDEX_MASK;
}

static inline uint32_t mglResourceIdGen(MGLResourceId id)
{
    return (id >> MGL_RESOURCE_INDEX_BITS) & MGL_RESOURCE_GEN_MASK;
}

typedef enum MGLBlockKind {
    MGL_BLK_RASTER = 0,
    MGL_BLK_DEPTH_STENCIL = 1,
    MGL_BLK_BLEND = 2,
    MGL_BLK_VIEWPORT = 3,
    MGL_BLK_VERTEX_INPUT = 4,
    MGL_BLK_PROGRAM = 5,
    MGL_BLK_RESOURCES = 6,
    MGL_BLK_UNIFORMS = 7,
    MGL_BLK_FRAMEBUFFER = 8,
    MGL_BLK_MISC = 9,
    MGL_BLK_COUNT = 10
} MGLBlockKind;

typedef struct MGLStateVector {
    MGLBlockId blk[MGL_BLK_COUNT];
} MGLStateVector;

MGL_ABI_STATIC_ASSERT(sizeof(MGLResourceId) == 4, "MGLResourceId must be 4 bytes");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockId) == 4, "MGLBlockId must be 4 bytes");
MGL_ABI_STATIC_ASSERT(sizeof(MGLTimelineValue) == 8, "MGLTimelineValue must be 8 bytes");
MGL_ABI_STATIC_ASSERT(sizeof(MGLStateVector) == 40, "MGLStateVector must be 40 bytes");

#ifdef __cplusplus
}
#endif

#endif /* MGL_ABI_HANDLES_H */
