/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_ABI_STATE_BLOCKS_H
#define MGL_ABI_STATE_BLOCKS_H

#include "mgl_handles.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef MGL_SAMPLER_WRAP_SLOT_DEFINED
#define MGL_SAMPLER_WRAP_SLOT_DEFINED
#define MGL_SAMPLER_WRAP_SLOT_COUNT 32
typedef struct MGLSamplerWrapSlot {
    int32_t  wrap_s;
    int32_t  wrap_t;
    int32_t  wrap_r;
    uint32_t reduction_mode;  /* 0=average, 1=min, 2=max */
    int32_t  border[4];
    uint32_t filters;         /* min_filter | (mag_filter << 16) */
    uint32_t border_float[4]; /* IEEE754 float border, independent of int view */
} MGLSamplerWrapSlot;
#endif
enum {
    MGL_ABI_SAMPLER_TABLE_BUFFER_INDEX     = 21u,
    MGL_ABI_SAMPLER_WRAP_BUFFER_INDEX      = 23u,
    MGL_ABI_FRAG_COORD_PARAMS_BUFFER_INDEX = 30u,
};

MGL_ABI_STATIC_ASSERT(sizeof(MGLSamplerWrapSlot) == 52, "MGLSamplerWrapSlot layout check");

#define MGL_ABI_MAX_COLOR_ATTACHMENTS 8u
#define MGL_ABI_MAX_VIEWPORTS 16u
#define MGL_ABI_MAX_VERTEX_ATTRIBS 30u
#define MGL_ABI_MAX_VERTEX_BINDINGS 16u
#define MGL_ABI_MAX_STAGES 6u
#define MGL_ABI_MAX_STAGE_TEXTURES 96u
#define MGL_ABI_MAX_STAGE_BUFFERS 128u

/* Stage tag carried in MGLTextureBindingSlot.stage and MGLBufferBindingSlot.stage. */
enum {
    MGL_ABI_STAGE_VS  = 0u,
    MGL_ABI_STAGE_FS  = 1u,
    MGL_ABI_STAGE_CS  = 2u,
    MGL_ABI_STAGE_TCS = 3u,
    MGL_ABI_STAGE_TES = 4u,
    MGL_ABI_STAGE_GS  = 5u,
};

/* MGLTextureBindingSlot.flags bits. */
enum {
    MGL_ABI_TEX_FLAG_WRAP_TABLE       = 1u << 0,
    MGL_ABI_TEX_FLAG_STORAGE_IMAGE    = 1u << 1,
    MGL_ABI_TEX_FLAG_STORAGE_IMAGE_RO = 1u << 2,
};

typedef struct MGLBlockRaster {
    uint64_t content_hash;
    uint32_t cull_mode;          /* 0=none, 1=front, 2=back */
    uint32_t front_face;         /* 0=CCW, 1=CW */
    uint32_t polygon_mode;       /* 0=fill, 1=line, 2=point */
    uint32_t flags;              /* cull_enable, poly_offset_fill/line/point, depth_clamp, raster_discard, clip_zero_to_one, origin_upper_left */
    float    depth_bias_factor;
    float    depth_bias_units;
    float    depth_bias_clamp;
    uint32_t reserved;
} MGLBlockRaster;

typedef struct MGLStencilFaceDesc {
    uint32_t compare_func;
    uint32_t fail_op;
    uint32_t depth_fail_op;
    uint32_t pass_op;
    uint32_t read_mask;
    uint32_t write_mask;
    uint32_t ref_value;
    uint32_t reserved;
} MGLStencilFaceDesc;

typedef struct MGLBlockDepthStencil {
    uint64_t           content_hash;
    uint32_t           depth_test_enable;
    uint32_t           depth_write_enable;
    uint32_t           depth_func;
    uint32_t           stencil_test_enable;
    MGLStencilFaceDesc front;
    MGLStencilFaceDesc back;
} MGLBlockDepthStencil;

typedef struct MGLAttachmentBlendDesc {
    uint32_t enable;
    uint32_t src_rgb;
    uint32_t dst_rgb;
    uint32_t op_rgb;
    uint32_t src_alpha;
    uint32_t dst_alpha;
    uint32_t op_alpha;
    uint8_t  write_mask;
    uint8_t  pad[3];
} MGLAttachmentBlendDesc;

typedef struct MGLBlockBlend {
    uint64_t               content_hash;
    MGLAttachmentBlendDesc attachments[MGL_ABI_MAX_COLOR_ATTACHMENTS];
    float                  blend_color[4];
    uint32_t               logic_op_enable;
    uint32_t               logic_op_mode;
    uint32_t               advanced_blend_eq;
    uint32_t               alpha_to_coverage_and_one;
    uint64_t               logic_op_key;
} MGLBlockBlend;

typedef struct MGLViewportRect {
    double x;
    double y;
    double width;
    double height;
    double znear;
    double zfar;
} MGLViewportRect;

typedef struct MGLScissorRect {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} MGLScissorRect;

typedef struct MGLBlockViewport {
    uint64_t        content_hash;
    uint32_t        viewport_count;
    uint32_t        scissor_enable_mask;
    MGLViewportRect viewports[MGL_ABI_MAX_VIEWPORTS];
    MGLScissorRect  scissors[MGL_ABI_MAX_VIEWPORTS];
} MGLBlockViewport;

typedef struct MGLVertexAttribDesc {
    uint16_t format;          /* MTLVertexFormat ABI value */
    uint8_t  binding_index;
    uint8_t  flags;           /* enabled, normalized, integer, converted */
    uint32_t relative_offset;
    uint32_t gl_type;
    uint8_t  size;
    uint8_t  pad[3];
} MGLVertexAttribDesc;

typedef struct MGLVertexBindingDesc {
    MGLResourceId buffer_id;
    uint32_t      stride;
    uint32_t      divisor;
    uint32_t      reserved;
    uint64_t      offset;
} MGLVertexBindingDesc;

typedef struct MGLBlockVertexInput {
    uint64_t             content_hash;
    MGLResourceId        element_buffer_id;
    uint32_t             reserved_pad;
    uint32_t             enabled_attrib_mask;
    uint32_t             used_binding_mask;
    MGLVertexAttribDesc  attribs[MGL_ABI_MAX_VERTEX_ATTRIBS];
    MGLVertexBindingDesc bindings[MGL_ABI_MAX_VERTEX_BINDINGS];
} MGLBlockVertexInput;

typedef struct MGLBlockProgram {
    uint64_t   content_hash;
    uint64_t   executable_id[MGL_ABI_MAX_STAGES];
    uint32_t   active_stage_mask;
    uint32_t   flags;         /* separable, gs_present, tess_present, etc. */
} MGLBlockProgram;

typedef struct MGLTextureBindingSlot {
    MGLResourceId texture_id;
    MGLResourceId sampler_id;
    uint8_t       metal_slot;
    uint8_t       sampler_slot;
    uint8_t       stage;
    uint8_t       flags;
} MGLTextureBindingSlot;

typedef struct MGLBufferBindingSlot {
    MGLResourceId buffer_id;
    uint16_t      metal_slot;
    uint8_t       stage;
    uint8_t       access_kind; /* uniform, storage_ro, storage_rw, atomic */
    uint64_t      offset;
    uint64_t      size;
} MGLBufferBindingSlot;

typedef struct MGLBlockResources {
    uint64_t              content_hash;
    uint32_t              texture_slot_count;
    uint32_t              buffer_slot_count;
    MGLTextureBindingSlot texture_slots[MGL_ABI_MAX_STAGE_TEXTURES];
    MGLBufferBindingSlot  buffer_slots[MGL_ABI_MAX_STAGE_BUFFERS];
    /* Integer textureGather reads wrap and border from buffer slot 23.
     * One table per stage; the shader indexes by its texture slot. */
    MGLSamplerWrapSlot    sampler_wrap_vs[MGL_SAMPLER_WRAP_SLOT_COUNT];
    MGLSamplerWrapSlot    sampler_wrap_fs[MGL_SAMPLER_WRAP_SLOT_COUNT];
} MGLBlockResources;

typedef struct MGLBlockUniforms {
    uint64_t      content_hash;
    MGLResourceId arena_buffer_id;
    uint32_t      reserved;
    uint32_t      vs_offset;
    uint32_t      vs_size;
    uint32_t      fs_offset;
    uint32_t      fs_size;
    uint32_t      cs_offset;
    uint32_t      cs_size;
} MGLBlockUniforms;

typedef struct MGLColorAttachmentDesc {
    MGLResourceId texture_id;
    uint32_t      level;
    uint32_t      layer;
    uint32_t      gl_format;
    uint8_t       srgb;
    uint8_t       layered;
    /* pad[0]: bit 0 = StoreActionDontCare, bit 1 = LoadActionDontCare.
     * pad[1]: bit 0 = emulated MSAA, bit 1 = force linear view. */
    uint8_t       pad[2];
} MGLColorAttachmentDesc;

typedef struct MGLBlockFramebuffer {
    uint64_t               content_hash;
    uint32_t               is_default_fbo;
    uint32_t               width;
    uint32_t               height;
    uint16_t               samples;
    uint16_t               default_layers;
    uint32_t               color_attachment_mask;
    uint32_t               draw_buffer_count;
    MGLColorAttachmentDesc color[MGL_ABI_MAX_COLOR_ATTACHMENTS];
    MGLColorAttachmentDesc depth;
    MGLColorAttachmentDesc stencil;
    uint8_t                draw_buffers[MGL_ABI_MAX_COLOR_ATTACHMENTS];
} MGLBlockFramebuffer;

typedef struct MGLBlockMisc {
    uint64_t content_hash;
    uint32_t primitive_restart_enable;
    uint32_t primitive_restart_index;
    uint32_t provoking_vertex_first;
    uint32_t patch_vertices;
    float    point_size;
    float    line_width;
    uint32_t sample_mask;
    uint32_t flags; /* framebuffer_srgb, program_point_size, sample_shading */
    /* GL_PATCH_DEFAULT_OUTER_LEVEL / INNER_LEVEL (GL 4.6 §11.2.2). Used when
     * TCS is absent or leaves a tess level undefined. */
    float    patch_default_outer_level[4];
    float    patch_default_inner_level[2];
    float    min_sample_shading;
    uint32_t draw_id;
} MGLBlockMisc;

MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockRaster) == 40, "MGLBlockRaster layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockDepthStencil) == 88, "MGLBlockDepthStencil layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockBlend) == 304, "MGLBlockBlend layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockViewport) == 1040, "MGLBlockViewport layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockVertexInput) == 888, "MGLBlockVertexInput layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockProgram) == 64, "MGLBlockProgram layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockResources) == 7568, "MGLBlockResources layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockUniforms) == 40, "MGLBlockUniforms layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockFramebuffer) == 240, "MGLBlockFramebuffer layout check");
MGL_ABI_STATIC_ASSERT(sizeof(MGLBlockMisc) == 72, "MGLBlockMisc layout check");

#ifdef __cplusplus
}
#endif

#endif /* MGL_ABI_STATE_BLOCKS_H */
