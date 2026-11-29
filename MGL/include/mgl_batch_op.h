/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_batch_op.h — the resolved encode-op stream (P0 design freeze).
 *
 * One op expresses one action on the *current* Metal encoder and nothing
 * else.  The recording side resolves GL state into these ops; the flush side
 * only replays them in order.  Forbidden in the stream:
 *   - a "remaining GL state" bucket (there is deliberately no OTHER op);
 *   - compiling a pipeline or running processGLState/AfterDirty at flush;
 *   - carrying a GLMState or hot-field copy as an op payload.
 *
 * Adding an op is a design change: propose it against
 * docs/MGL-BATCH-REPLAY-REDESIGN-TODO-2026-11-27.md §2.1 first, and extend
 * test_batch_op.c's expected-kind list with it.
 */

#ifndef MGL_BATCH_OP_H
#define MGL_BATCH_OP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLBatchOpKind {
    /* Pipeline is already resolved; flush must not build one. */
    MGL_BATCH_OP_SET_PSO = 0,
    /* Buffer/texture/sampler binds: skip when last-bound already matches. */
    MGL_BATCH_OP_SET_VERTEX_BUFFER,
    MGL_BATCH_OP_SET_FRAGMENT_BUFFER,
    MGL_BATCH_OP_SET_INDEX_BUFFER,
    MGL_BATCH_OP_SET_TEXTURE,
    MGL_BATCH_OP_SET_SAMPLER,
    /* Metal setViewport/setScissor, not a whole DIRTY_RENDER_STATE domain. */
    MGL_BATCH_OP_SET_VIEWPORT,
    MGL_BATCH_OP_SET_SCISSOR,
    /* Whitelisted raster state that is not baked into the PSO (cull mode,
     * winding, depth bias, ...).  Add cases here instead of widening it. */
    MGL_BATCH_OP_SET_RASTER,
    /* Draws: DIRECT today, the MDI encoding strategy later. */
    MGL_BATCH_OP_DRAW,
    MGL_BATCH_OP_DRAW_INDEXED,
    MGL_BATCH_OP_DRAW_INDIRECT,
    /* Later stages: gl_DrawID table / GS / TES resolved payloads. */
    MGL_BATCH_OP_PAYLOAD_DRAW_ID,
    MGL_BATCH_OP_PAYLOAD_GS,
    MGL_BATCH_OP_PAYLOAD_TES,
    /* GL uniform-buffer binding point (slot = GL binding index, object =
     * GL Buffer*).  Appended last so existing kind values stay stable; a
     * single kind covers both shader stages — the consumer splits them via
     * the program's resource reflection.  flags ==
     * MGL_BATCH_OP_BIND_PLAIN_UNIFORM marks default-block uniform buffers:
     * those are per-program tables indexed by uniform location (slot), a
     * namespace disjoint from GL UBO binding indices. */
    MGL_BATCH_OP_SET_UNIFORM_BUFFER,
    /* Vertex attribs bound through the direct attrib->buffer path
     * (no binding-table index): slot = GL attribute index, object =
     * GL Buffer*, offset = the attrib's absolute binding offset.  The
     * consumer maps (attrib -> BufferMap stream) through the binding
     * plan, which knows which Metal slot each attrib stream landed on. */
    MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER,
    /* Per-command dynamic binding override marker: u.payload.index is the
     * index into batch->commands whose dynamic_vertex/uniform/texture
     * binding lists the consumer must apply before the next draw op
     * (same per-command apply the legacy direct issue runs).  The lists
     * themselves live on the command — the op only carries the index so
     * the fixed-size record stays 40B. */
    MGL_BATCH_OP_PAYLOAD_DYN_BINDS,
    MGL_BATCH_OP_COUNT
} MGLBatchOpKind;

/* Fixed-size record so a batch's stream is a flat array.  Zero-initialise
 * before writing: the union leaves the tail bytes undefined otherwise and
 * trace comparison would see residue. */
typedef struct MGLBatchOp {
    uint16_t kind;   /* MGLBatchOpKind */
    uint16_t slot;   /* buffer/texture/sampler/raster slot, 0 for draws */
    uint32_t flags;  /* op-specific, see the payload comments */
    union {
        struct {
            uint32_t primitive;   /* GL enum mode; consumer resolves expansion */
            uint32_t vertex_start;
            uint32_t vertex_count;
            uint32_t instance_count;
            uint32_t base_instance;
            uint32_t _pad;
        } draw;
        struct {
            uint32_t primitive;   /* GL enum mode; consumer resolves expansion */
            uint32_t index_count;
            uint32_t index_type;  /* GL enum index type */
            uint32_t index_offset;/* same units the legacy issue path passes */
            uint32_t instance_count;
            int32_t  base_vertex;
            uint32_t base_instance;
        } draw_indexed;
        struct {
            uint32_t primitive;
            uint32_t _pad;
            void *indirect_buffer;
            uint64_t indirect_offset;
        } draw_indirect;
        struct {
            void *object;         /* MTLBuffer / MTLTexture / MTLSamplerState */
            uint64_t offset;      /* buffer offset, 0 for textures/samplers */
        } bind;
        struct {
            int32_t x, y, w, h;
            /* Viewport z-range (GL_DEPTH_RANGE); scissor ops leave these 0.
             * The batch key hashes depth_range but does not store it, so the
             * op stream must carry the value for GLT-independent replay. */
            double znear, zfar;
        } rect;
        struct {
            uint32_t state;       /* MGLBatchRasterState */
            uint32_t value;
            /* DEPTH_BIAS payload: polygon-offset bias/clamp/slope as floats
             * (a u32 `value` cannot carry them).  Zero for other states. */
            float bias;
            float slope_scale;
            float clamp;
        } raster;
        struct {
            uint32_t index;       /* gl_DrawID index / payload slot */
            uint32_t _pad;
            uint64_t payload;     /* resolved table or buffer handle */
        } payload;
    } u;
} MGLBatchOp;

/* Raster whitelist for MGL_BATCH_OP_SET_RASTER.  Anything not listed here
 * belongs in the PSO key, not in a raster op. */
typedef enum MGLBatchRasterState {
    MGL_BATCH_RASTER_CULL_MODE = 0,
    MGL_BATCH_RASTER_FRONT_FACE,
    MGL_BATCH_RASTER_DEPTH_BIAS,
    MGL_BATCH_RASTER_DEPTH_SLOPE_SCALE,
    MGL_BATCH_RASTER_DEPTH_BIAS_CLAMP,
    MGL_BATCH_RASTER_DEPTH_CLIP,
    /* Resolved MTLTriangleFillMode from mglRenderPolygonOffsetDecision —
     * the legacy check phase sets it per batch via
     * mglDrawApplyPolygonOffset; without this op the encoder keeps
     * whatever fill mode the previous batch left. */
    MGL_BATCH_RASTER_TRIANGLE_FILL,
    MGL_BATCH_RASTER_COUNT
} MGLBatchRasterState;

/* Bumped when the record layout changes; trace consumers compare it. */
#define MGL_BATCH_OP_ABI_VERSION 2

/* u.bind.flags for MGL_BATCH_OP_SET_UNIFORM_BUFFER:
 *  - PLAIN_UNIFORM: default-block (plain) uniform buffer from the program's
 *    per-location table rather than a GL UBO binding point.
 *  - STRUCT_PACKED: packed default-block uniform struct entry (slot = index
 *    in stage's MGLStageBufferPlan when non-inline, or Metal slot when
 *    INLINE_SNAPSHOT is also set).
 *  - STAGE_FRAGMENT: stage selector for STRUCT_PACKED (0 = VS, 1 = FS).
 *  - INLINE_SNAPSHOT: uniform bytes were snapshotted into ctx->batch_arena at
 *    draw-record time (object = byte ptr, offset = padded length). */
#define MGL_BATCH_OP_BIND_PLAIN_UNIFORM   0x1u
#define MGL_BATCH_OP_BIND_STRUCT_PACKED   0x2u
#define MGL_BATCH_OP_BIND_STAGE_FRAGMENT  0x4u
#define MGL_BATCH_OP_BIND_INLINE_SNAPSHOT 0x8u

/* The stream is a flat array of fixed-size records; a size change is an ABI
 * change and must bump MGL_BATCH_OP_ABI_VERSION. */
#if defined(__cplusplus)
static_assert(sizeof(MGLBatchOp) == 40, "MGLBatchOp layout changed");
#else
_Static_assert(sizeof(MGLBatchOp) == 40, "MGLBatchOp layout changed");
#endif

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_OP_H */
