/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_ABI_PACKET_H
#define MGL_ABI_PACKET_H

#include "mgl_handles.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLPacketKind {
    MGL_PKT_NOP = 0,
    MGL_PKT_DRAW = 1,
    MGL_PKT_DRAW_INDEXED = 2,
    MGL_PKT_MULTI_DRAW = 3,
    MGL_PKT_MULTI_DRAW_INDEXED = 4,
    MGL_PKT_DRAW_INDIRECT = 5,
    MGL_PKT_MULTI_DRAW_INDIRECT = 6,
    MGL_PKT_DISPATCH = 7,
    MGL_PKT_DISPATCH_INDIRECT = 8,
    MGL_PKT_CLEAR = 9,
    MGL_PKT_BLIT_FRAMEBUFFER = 10,
    MGL_PKT_COPY_BUFFER = 11,
    MGL_PKT_COPY_IMAGE = 12,
    MGL_PKT_UPDATE_BUFFER = 13,
    MGL_PKT_UPDATE_TEXTURE = 14,
    MGL_PKT_GENERATE_MIPMAP = 15,
    MGL_PKT_INVALIDATE = 16,
    MGL_PKT_QUERY_BEGIN = 17,
    MGL_PKT_QUERY_END = 18,
    MGL_PKT_QUERY_COUNTER = 19,
    MGL_PKT_XFB_BEGIN = 20,
    MGL_PKT_XFB_PAUSE = 21,
    MGL_PKT_XFB_RESUME = 22,
    MGL_PKT_XFB_END = 23,
    MGL_PKT_MEMORY_BARRIER = 24,
    MGL_PKT_TEXTURE_BARRIER = 25,
    MGL_PKT_RESOURCE_CREATE = 26,
    MGL_PKT_RESOURCE_DESTROY = 27,
    MGL_PKT_SIGNAL = 28,
    MGL_PKT_PRESENT = 29,
} MGLPacketKind;

typedef enum MGLPacketPrimMode {
    MGL_PRIM_POINTS = 0,
    MGL_PRIM_LINES = 1,
    MGL_PRIM_LINE_LOOP = 2,
    MGL_PRIM_LINE_STRIP = 3,
    MGL_PRIM_TRIANGLES = 4,
    MGL_PRIM_TRIANGLE_STRIP = 5,
    MGL_PRIM_TRIANGLE_FAN = 6,
    MGL_PRIM_QUADS = 7,
    MGL_PRIM_LINES_ADJACENCY = 8,
    MGL_PRIM_LINE_STRIP_ADJACENCY = 9,
    MGL_PRIM_TRIANGLES_ADJACENCY = 10,
    MGL_PRIM_TRIANGLE_STRIP_ADJACENCY = 11,
    MGL_PRIM_PATCHES = 12,
} MGLPacketPrimMode;

enum {
    MGL_PKT_FLAG_INDEX_U8 = 1u << 0,
    MGL_PKT_FLAG_INDEX_U16 = 1u << 1,
    MGL_PKT_FLAG_INDEX_U32 = 1u << 2,
    MGL_PKT_FLAG_USES_DRAW_ID = 1u << 3,
    MGL_PKT_FLAG_PRIMITIVE_RESTART = 1u << 4,
    MGL_PKT_FLAG_INDIRECT_COUNT = 1u << 5,
    /* VS writes gl_CullDistance. The draw reads the capture buffer. */
    MGL_PKT_FLAG_CULL_DISTANCE = 1u << 6,
    /* Mesh GS body reads the input vertex. arg0..arg3 carry the draw. */
    MGL_PKT_FLAG_MESH_DYNAMIC = 1u << 7,
    /* Set by lowering when the mesh draw is indexed. */
    MGL_PKT_FLAG_MESH_INDEXED = 1u << 8,
    /* The mesh function has an XFB buffer argument. */
    MGL_PKT_FLAG_MESH_XFB_FN = 1u << 9,
    /* This draw captures into that buffer. */
    MGL_PKT_FLAG_MESH_XFB = 1u << 10,
    /* Capture can drop culled primitives. The GPU counts how many were written. */
    MGL_PKT_FLAG_MESH_XFB_CULL = 1u << 11,
    /* The mesh body reads params.plain_i32. The draw noted those words. */
    MGL_PKT_FLAG_MESH_PLAIN = 1u << 12,
    /* The mesh function has a second XFB buffer argument. */
    MGL_PKT_FLAG_MESH_XFB2 = 1u << 13,
    /* Indexed mesh draw. base_instance is the next noted word, not arg3. */
    MGL_PKT_FLAG_MESH_BASE = 1u << 14,
    /* The mesh function increments the noted atomic-counter buffer. */
    MGL_PKT_FLAG_MESH_ATOMIC = 1u << 15,
};

typedef struct MGLPacket {
    uint8_t        kind;
    uint8_t        prim_mode;
    uint16_t       flags;
    uint32_t       payload_offset;
    MGLStateVector sv;
    union {
        struct {
            uint32_t first;
            uint32_t count;
            uint32_t instances;
            uint32_t base_instance;
        } draw;
        struct {
            uint32_t count;
            uint32_t instances;
            int32_t  base_vertex;
            uint32_t index_offset;
        } indexed;
        struct {
            uint32_t draw_count;
            uint32_t base_instance;
            uint32_t stride;
            uint32_t flags2;
        } multi;
        struct {
            MGLResourceId buf;
            MGLResourceId count_buf;
            uint32_t      offset;
            uint32_t      max_draws;
        } indirect;
        struct {
            uint32_t groups_x;
            uint32_t groups_y;
            uint32_t groups_z;
            uint32_t reserved;
        } dispatch;
        struct {
            MGLResourceId src;
            MGLResourceId dst;
            uint32_t      src_off;
            uint32_t      dst_off;
        } copy_buf;
        struct {
            MGLResourceId res_id;
            uint32_t      kind;
            uint32_t      arg0;
            uint32_t      arg1;
        } resource;
        struct {
            uint64_t timeline_value;
            uint64_t aux;
        } signal;
    } u;
} MGLPacket;

MGL_ABI_STATIC_ASSERT(sizeof(MGLPacket) == 64, "MGLPacket must be exactly 64 bytes");

/* Compact payload items for first-class MultiDraw (e.g. Sodium GLDrawBatch). */
typedef struct MGLPayloadMultiDrawIndexed {
    uint32_t count;
    uint32_t index_offset;
    int32_t  base_vertex;
} MGLPayloadMultiDrawIndexed;

typedef struct MGLPayloadMultiDraw {
    uint32_t first;
    uint32_t count;
} MGLPayloadMultiDraw;

#define MGL_CLEAR_FLAG_QUAD_DRAW       (1u << 0) /* Scissored, masked, or layered 3D clear */
#define MGL_CLEAR_FLAG_SCISSORED       (1u << 1) /* Apply scissor[0..3] (GL bottom-left coords) */
#define MGL_CLEAR_FLAG_SCISSOR_FROM_TOP (1u << 2) /* Flip scissor Y for default FBO lower-left */
#define MGL_CLEAR_FLAG_NO_DEFER        (1u << 3) /* Execute in-stream immediately (e.g. glClearTexImage) */

typedef struct MGLPayloadClear {
    uint32_t clear_mask;     /* color | depth | stencil */
    uint32_t color_buf_mask;
    float    color[8][4];
    int32_t  icolor[8][4];
    uint32_t ucolor[8][4];
    double   depth;
    int32_t  stencil;
    uint32_t flags;          /* MGL_CLEAR_FLAG_* */
    uint8_t  color_write_mask[8]; /* 4-bit RGBA mask per color attachment */
    uint8_t  color_value_kind[8]; /* 0=float, 1=sint (icolor), 2=uint (ucolor) */
    uint32_t stencil_write_mask;  /* front stencil write mask (GL 4.6 §17.4.2) */
    int32_t  scissor[4];          /* {x, y, w, h} in GL window coordinates */
} MGLPayloadClear;

#define MGL_BLIT_FLAG_SRC_DEFAULT      (1u << 0)
#define MGL_BLIT_FLAG_DST_DEFAULT      (1u << 1)
#define MGL_BLIT_FLAG_SCISSORED        (1u << 2)
#define MGL_BLIT_FLAG_SCISSOR_FROM_TOP (1u << 3)
#define MGL_BLIT_FLAG_SRC_EMUL_MS      (1u << 4)
#define MGL_BLIT_FLAG_DST_EMUL_MS      (1u << 5)

typedef struct MGLBlitSubres {
    MGLResourceId tex_id;
    uint16_t      level;
    uint16_t      slice;
    uint16_t      depth_plane;
    uint16_t      samples; /* GL sample count (for emulated MSAA 2DArray planes) */
} MGLBlitSubres;

typedef struct MGLPayloadBlit {
    int32_t  src_x0, src_y0, src_x1, src_y1;
    int32_t  dst_x0, dst_y0, dst_x1, dst_y1;
    uint32_t mask;
    uint32_t filter;
    uint32_t flags;        /* MGL_BLIT_FLAG_* */
    int32_t  scissor[4];   /* {x, y, w, h} in GL window coordinates */
    MGLBlitSubres color_src;
    uint32_t      color_dst_count; /* up to 8 broadcast draw buffers */
    MGLBlitSubres color_dst[8];
    MGLBlitSubres depth_src;
    MGLBlitSubres depth_dst;
    MGLBlitSubres stencil_src;
    MGLBlitSubres stencil_dst;
} MGLPayloadBlit;

typedef struct MGLPayloadCopyBuf64 {
    MGLResourceId src;
    MGLResourceId dst;
    uint64_t      src_offset;
    uint64_t      dst_offset;
    uint64_t      size;
} MGLPayloadCopyBuf64;

typedef struct MGLPayloadUpdateTex {
    MGLResourceId dst_tex;
    MGLResourceId src_ring_buf;
    uint64_t      src_offset;
    uint32_t      level;
    uint32_t      slice;
    uint32_t      x, y, z;
    uint32_t      width, height, depth;
    uint32_t      bytes_per_row;
    uint32_t      bytes_per_image;
} MGLPayloadUpdateTex;

#define MGL_COPY_IMAGE_FLAG_SRC_3D (1u << 0)
#define MGL_COPY_IMAGE_FLAG_DST_3D (1u << 1)

typedef struct MGLPayloadCopyImage {
    MGLResourceId src_tex;
    MGLResourceId dst_tex;
    uint16_t      src_level;
    uint16_t      dst_level;
    uint16_t      src_slice;
    uint16_t      dst_slice;
    uint32_t      src_x, src_y, src_z;
    uint32_t      dst_x, dst_y, dst_z;
    uint32_t      width, height, depth;
    uint16_t      slice_count;
    uint16_t      flags; /* MGL_COPY_IMAGE_FLAG_* */
} MGLPayloadCopyImage;

typedef struct MGLInvalidateAttachment {
    MGLResourceId tex_id;
    uint32_t      level;
    uint32_t      layer;
} MGLInvalidateAttachment;

typedef struct MGLPayloadInvalidate {
    uint32_t                is_default_fbo;
    uint32_t                color_mask;
    uint8_t                 depth_invalidate;
    uint8_t                 stencil_invalidate;
    uint16_t                reserved;
    MGLInvalidateAttachment color[8];
    MGLInvalidateAttachment depth;
    MGLInvalidateAttachment stencil;
} MGLPayloadInvalidate;

typedef struct MGLPayloadResourceCreate {
    MGLResourceId res_id;
    uint32_t      res_kind;
    uint32_t      flags;      /* pin_shared, etc. */
    uint32_t      format;
    uint64_t      size_bytes;
    uint32_t      width, height, depth;
    uint32_t      levels, layers, samples;
} MGLPayloadResourceCreate;

MGL_ABI_STATIC_ASSERT(sizeof(MGLPayloadMultiDrawIndexed) == 12,
                      "MGLPayloadMultiDrawIndexed must be 12 bytes");
MGL_ABI_STATIC_ASSERT(sizeof(MGLPayloadMultiDraw) == 8,
                      "MGLPayloadMultiDraw must be 8 bytes");
MGL_ABI_STATIC_ASSERT(sizeof(MGLPayloadCopyBuf64) == 32,
                      "MGLPayloadCopyBuf64 must be 32 bytes");

#ifdef __cplusplus
}
#endif

#endif /* MGL_ABI_PACKET_H */
