/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_backend_objects.h -- state the Metal backend keeps for a GL object.
 *
 * A GL object (Sync, Buffer, ...) carries one `struct MGL<Object>Backend *`
 * that the GL layer only stores and never dereferences: the type is
 * incomplete in the GL type headers (mgl_types_*.h).  The backend allocates it
 * the first time it has something to keep, and releases it through the
 * matching mglRenderRelease*() entry, which also frees the struct.
 *
 * Include this header from backend code (mgl_render*.cpp and tests that look
 * at backend state), not from the GL layer.
 */

#ifndef MGL_BACKEND_OBJECTS_H
#define MGL_BACKEND_OBJECTS_H

#include <stddef.h>
#include <stdint.h>

#include "mgl_shader_variant_key.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Sync: the command buffer holding every GL command issued before the fence.
 * The wait blocks on its completion. */
struct MGLSyncBackend {
    void *command_buffer; /* retained MTL::CommandBuffer, or NULL */
    /* 1 when the fence is known complete with no CB to wait on (empty
     * command stream at FenceSync). Distinguishes "vacuous SIGNALED" from
     * "GetSync failed / no backend" which must stay UNSIGNALED (AUDIT-044). */
    int completed;
    uint64_t timeline_value; /* MGLTimeline value signaled by this fence */
};

/* KHR_blend_equation_advanced equation count; mgl_shader_abi.h asserts it
 * matches MGL_ADVANCED_BLEND_EQUATION_COUNT. */
#define MGL_BACKEND_ADVANCED_BLEND_SLOTS 15

/* Max cached logical-operation FS variants per program (LRU/ring eviction). */
#define MGL_BACKEND_LOGIC_OP_SLOTS 4

/* One compiled/loaded variant entry inside MGLShaderModuleBackend::variants. */
struct MGLShaderVariantEntry {
    MGLShaderVariantKey key;
    unsigned char      *metallib_bytes; /* freed immediately after LOADED */
    size_t              metallib_size;
    void               *mtl_library;    /* retained MTL::Library*, or NULL */
    void               *mtl_function;   /* retained MTL::Function*, or NULL */
    uint8_t             state;          /* MGLShaderVariantState */
};

/* On-demand compile recipe kept for variants that depend on draw-time state
 * (e.g. GL_COLOR_LOGIC_OP target classes) or lazy variant compilation. */
struct MGLStageCompileRecipe {
    char       *source;              /* owned GLSL source */
    uint32_t    air_flags;           /* base compile flags from link */
    uint32_t    sparse_index;        /* relocated sparse residency slot */
    uint32_t    tess_patch_vertices; /* TES patch control point count */
    const void *iface_peers;         /* borrowed stage interface peer list */
    char      **attrib_names;        /* optional owned attrib name array */
    uint32_t    attrib_name_count;
};

/* Program: what the AIR backend built for one linked stage.  All primary and
 * auxiliary variants live in `variants[]` keyed by MGLShaderVariantKey;
 * variants[0] holds MGL_VARIANT_MAIN when present. */
struct MGLShaderModuleBackend {
    struct MGLShaderVariantEntry *variants;
    uint32_t                      variant_count;
    uint32_t                      variant_cap;
    uint32_t                      logic_op_next;
    struct MGLStageCompileRecipe *recipe;
    uint8_t                       needs_runtime_array_size_buffer;
    uint8_t                       needs_sparse_residency;
    uint8_t                       sparse_residency_buffer_index;
    /* 1 when the TU enabled GL_ARB_bindless_texture (BindlessHeap at slot 11). */
    uint8_t                       needs_bindless_heap;
    /* 1 when a fragment shader has zero outputs and zero side effects. */
    uint8_t                       is_noop_fragment;
};

/* One slot per shader stage (_MAX_SHADER_TYPES; checked in
 * mgl_program_backend.h). */
#define MGL_PROGRAM_BACKEND_STAGES 6

struct MGLProgramBackend {
    struct MGLShaderModuleBackend modules[MGL_PROGRAM_BACKEND_STAGES];
    /* Pipeline cache validity for this program: the cache instance that
     * last built for it and the generation of that build. */
    uint64_t pipeline_cache_instance_id;
    uint64_t pipeline_cache_generation;
    /* Registered v2 program key in V2ProgramRegistry (0 = unregistered). */
    uint64_t v2_program_key;
};

/* Sampler: the MTLSamplerState built from the sampler's parameters. */
struct MGLSamplerBackend {
    void *state; /* retained MTLSamplerState, or NULL until it is first needed */
    /* Registered v2 MGLResourceId in MGLV2Runtime (0 = unregistered). */
    uint32_t v2_resource_id;
};

/* Texture: the base-level view of the texture's Metal texture.
 * newTextureViewWithPixelFormat: is expensive and would run per draw whenever
 * base_level != 0, so the view is kept, keyed on (source texture, base level,
 * max level, swizzle); a mismatch on any of them rebuilds it. */
struct MGLBaseLevelViewCache {
    void *view;   /* retained MTL::Texture, or NULL */
    void *source; /* the Metal texture the view was made from (identity only) */
    uint32_t base;
    uint32_t max;
    uint32_t swizzle_r;
    uint32_t swizzle_g;
    uint32_t swizzle_b;
    uint32_t swizzle_a;
};

struct MGLTextureBackend {
    /* The texture's Metal texture (retained), or NULL until the backend first
     * creates it. */
    void *mtl_data;
    /* The texture's own MTLSamplerState, built from its parameters and
     * rebuilt when they change; retained. */
    void *sampler_state;
    struct MGLBaseLevelViewCache base_level_view;
    /* A texture view's Metal texture is a view of its owner's; this is the
     * retained owner texture the view was last built from, compared to see
     * whether the view must be rebuilt. */
    void *view_parent;
    /* The current Metal texture is the fallback texture, not real storage. */
    uint8_t storage_is_fallback;
    /* Generation of the last render-pass write (0 = never written). */
    uint32_t render_target_write_version;
    /* Registered v2 MGLResourceId in MGLV2Runtime (0 = unregistered).
     * This is the storage texture. Render targets must use it. */
    uint32_t v2_resource_id;
    /* Sampled view (swizzle / base level / stencil aspect). 0 means sampling
     * uses v2_resource_id. */
    uint32_t v2_sample_resource_id;
    /* Registered v2 sampler MGLResourceId for embedded sampler_state (0 = unregistered). */
    uint32_t v2_sampler_id;
};

/* Image unit: the Metal texture view (or 3D slice staging texture) bound for
 * non-layered or mip image access; released on rebind or reset so the GPU can
 * finish with the previous one. */
struct MGLImageUnitBackend {
    void *view; /* retained MTL::Texture, or NULL */
    /* Registered v2 MGLResourceId for `view` in MGLV2Runtime (0 = unregistered). */
    uint32_t v2_view_resource_id;
};

/* Buffer: cold state that is not the buffer's own MTLBuffer. */
struct MGLBufferBackend {
    /* The buffer's Metal buffer (retained), or NULL until the backend first
     * creates it. */
    void *mtl_data;
    /* Copy-on-write snapshot pool: an opaque C++ allocation (mgl::BufferCowPool),
     * not a CF object. */
    void *cow_pool;
    /* UInt16 copy of an unsigned-byte element buffer, for APIs without
     * 8-bit indices.  Valid while uint16_expanded_src_hash equals the buffer's
     * last_write_src_hash and the byte count matches; the same invalidation
     * contract as the drawElements index-range scan cache.  Never kept for
     * persistent-mapped buffers or buffers without CPU-side data: their bytes
     * can change without a GL call.  Retained MTL::Buffer. */
    void *uint16_expanded_data;
    uint64_t uint16_expanded_src_hash;
    size_t uint16_expanded_byte_count;
    /* Primitive-restart / draw-mode element emulation (line loop, fan, …).
     * Keyed on content_version + byte offset + count + type + kind + mode +
     * restart index; same eligibility as uint16_expanded_data. */
    void *element_emulation_data;
    uint64_t element_emulation_content_version;
    size_t element_emulation_byte_offset;
    size_t element_emulation_index_count;
    uint32_t element_emulation_type;
    uint32_t element_emulation_kind;
    uint32_t element_emulation_mode;
    uint32_t element_emulation_restart_index;
    size_t element_emulation_out_index_count;
    /* The no-copy MTLBuffer's deallocator owns the CPU range in BufferData. */
    uint8_t owns_cpu_storage;
    /* Set when a recycled transient_batch_buffer's Metal store is provably
     * idle (node->generation <= completed), letting UpdateDirty overwrite it
     * in place once instead of CoW-cloning.  Cleared on first write/encode. */
    uint8_t transient_mtl_idle;
    /* Generation of the last encode that referenced mtl_data (0 = never).
     * Lets unpooled Shared stores take the same idle in-place upload path as
     * CoW pool slots once gBufferCompletedGeneration catches up. */
    uint64_t mtl_last_use_generation;
    /* GPU encode epoch at which mtl_data was freshly CoW-allocated by SubData.
     * While equal to current GPU encode epoch, zero GPU commands have seen
     * mtl_data yet, so consecutive SubData calls write in place with zero CoW. */
    uint64_t cow_fresh_epoch;
    /* Registered v2 MGLResourceId in MGLV2Runtime (0 = unregistered). */
    uint32_t v2_resource_id;
    uint32_t v2_synced_epoch;
    void *v2_synced_mtl;
    uint64_t v2_synced_size;
    /* 1 when v2_resource_id is owned by a BufferCowPool slot (released when
     * the pool is destroyed, never individually unregistered). */
    uint8_t v2_resource_id_is_pooled;
};

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_OBJECTS_H */
