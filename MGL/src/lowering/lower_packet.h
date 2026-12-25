/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_LOWERING_PACKET_H
#define MGL_LOWERING_PACKET_H

#include "../abi/mgl_handles.h"
#include "../abi/mgl_packet.h"
#include "../abi/mgl_state_blocks.h"
#include "lower_pso_key.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef const void *(*MGLBlockLookupFn)(const void *store,
                                        MGLBlockKind kind,
                                        MGLBlockId id);

enum {
    MGL_ACCESS_READ_VS = 1u << 0,
    MGL_ACCESS_READ_FS = 1u << 1,
    MGL_ACCESS_READ_CS = 1u << 2,
    MGL_ACCESS_WRITE_RT = 1u << 3,
    MGL_ACCESS_WRITE_DS = 1u << 4,
    MGL_ACCESS_WRITE_STORAGE = 1u << 5,
    MGL_ACCESS_BLIT_READ = 1u << 6,
    MGL_ACCESS_BLIT_WRITE = 1u << 7,
    MGL_ACCESS_INDIRECT_READ = 1u << 8,
};

typedef struct MGLResourceUsage {
    MGLResourceId res_id;
    uint32_t      mip;
    uint32_t      layer;
    uint32_t      access_mask;
} MGLResourceUsage;

typedef enum MGLLoweredOpKind {
    MGL_OP_NOP = 0,
    MGL_OP_RENDER_DRAW = 1,
    MGL_OP_RENDER_DRAW_INDEXED = 2,
    MGL_OP_RENDER_MULTI_DRAW_INDEXED = 3,
    MGL_OP_RENDER_MESH_GS = 4,
    MGL_OP_COMPUTE_DISPATCH = 5,
    MGL_OP_RENDER_CLEAR = 6,
    MGL_OP_BLIT_COPY_BUFFER = 7,
    MGL_OP_SIGNAL_TIMELINE = 8,
    MGL_OP_PRESENT = 9,
    MGL_OP_RENDER_MULTI_DRAW = 10,
    MGL_OP_BLIT_UPDATE_TEXTURE = 11,
    MGL_OP_BLIT_GENERATE_MIPMAPS = 12,
    MGL_OP_MEMORY_BARRIER = 13,
    MGL_OP_RENDER_DRAW_INDIRECT = 14,
    MGL_OP_COMPUTE_DISPATCH_INDIRECT = 15,
    MGL_OP_BLIT_FRAMEBUFFER = 16,
    MGL_OP_QUERY_BEGIN = 17,
    MGL_OP_QUERY_END = 18,
    MGL_OP_QUERY_COUNTER = 19,
    MGL_OP_XFB_CONTROL = 20,
    /* Native Metal tessellation: TCS compute (optional) + drawPatches. */
    MGL_OP_RENDER_TESS = 21,
    MGL_OP_BLIT_COPY_IMAGE = 22,
    MGL_OP_INVALIDATE_FB = 23,
} MGLLoweredOpKind;

enum {
    MGL_LOWERED_MAX_USAGES = 64u,
    MGL_LOWERED_MAX_OPS = 16u,
};

typedef struct MGLLoweredOp {
    MGLLoweredOpKind kind;
    uint8_t          prim_mode;
    uint16_t         flags;
    MGLPsoKey        pso_key;
    MGLDepthStencilKey ds_key;
    MGLStateVector   sv;
    const void      *blocks[MGL_BLK_COUNT];
    uint32_t         payload_offset;
    uint32_t         arg0;
    uint32_t         arg1;
    int32_t          arg2;
    uint32_t         arg3;
    uint64_t         timeline_value;
    uint32_t         usage_count;
    MGLResourceUsage usages[MGL_LOWERED_MAX_USAGES];
} MGLLoweredOp;

typedef struct MGLLoweredOpList {
    uint32_t     count;
    MGLLoweredOp ops[MGL_LOWERED_MAX_OPS];
} MGLLoweredOpList;

/* Pure lowering: (MGLPacket, BlockStore) -> MGLLoweredOpList with exact
 * resource read/write usage sets. Zero Metal calls, zero GL errors. */
int mglLowerPacket(const MGLPacket *pkt,
                   const uint8_t *payload_base,
                   uint32_t payload_size,
                   MGLBlockLookupFn lookup,
                   const void *block_store,
                   MGLLoweredOpList *out_ops);

#ifdef __cplusplus
}
#endif

#endif /* MGL_LOWERING_PACKET_H */
