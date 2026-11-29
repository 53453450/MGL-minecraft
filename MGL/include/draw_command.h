/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

/*
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * draw_command.h
 * MGL
 *
 */

#ifndef draw_command_h
#define draw_command_h

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "mgl_backend_handles.h"
#include "glm_limits.h"           /* MAX_COLOR_ATTACHMENTS */
#include "mgl_render_api_lifecycle.h" /* MGLRenderDepthStencilValues */
#include "mgl_batch_arena.h"
#include "mgl_batch_op_record.h"

#ifdef __cplusplus
extern "C" {
#endif

struct GLMContextRec_t;
typedef struct GLMContextRec_t *GLMContext;

#define MGL_MAX_DRAWS_PER_BATCH   4096
#define MGL_MAX_BATCHES           128
#define MGL_MDI_MIN_BATCH_SIZE    2
#define MGL_MAX_PENDING_BUFFER_RANGES 4096
#define MGL_BUFFER_RANGE_BUCKET_SIZE  1024  /* power of two; chains per buffer-ptr hash */
#define MGL_BUFFER_RANGE_BUCKET_MASK  (MGL_BUFFER_RANGE_BUCKET_SIZE - 1)
#define MGL_MAX_PENDING_TEXTURE_WRITES 256
#define MGL_MAX_PENDING_TEXTURE_READS 512
#define MGL_MAX_DYNAMIC_UNIFORM_BINDINGS 8
#define MGL_MAX_DYNAMIC_TEXTURE_BINDINGS 8
#define MGL_MAX_DYNAMIC_VERTEX_BINDINGS 8
#define MGL_MAX_SAMPLER_SNAPSHOT_KEYS 128
#define MGL_MAX_SAMPLER_SNAPSHOT_SETS 256
#define MGL_MAX_SAMPLER_SNAPSHOT_ENTRIES 8
#define MGL_SAMPLER_SNAPSHOT_KEY_INDEX_SIZE 256
#define MGL_SAMPLER_SNAPSHOT_SET_INDEX_SIZE 512
#define MGL_INVALID_SAMPLER_SNAPSHOT_ID UINT16_MAX
#define MGL_FALLBACK_SAMPLER_KEY_INDEX UINT16_MAX

/* open-addressing hash-set index sizes (2× the array capacity, rounded
 * up to a power of two, so load factor stays ≤ 0.5 for O(1) probe length).
 * Each slot stores (array_index + 1); 0 means empty.  The backing object
 * arrays remain the source of truth for iteration — the index only accelerates
 * dedup (mglTrackPendingTexture*) and membership (mglPendingDrawsWrite/ReadTexture). */
#define MGL_MAX_PENDING_VAO_REFS  128   /* ≤ MGL_MAX_BATCHES; unique VAO ptrs */
#define MGL_TEX_WRITE_INDEX_SIZE  512   /* 2 × MGL_MAX_PENDING_TEXTURE_WRITES */
#define MGL_TEX_READ_INDEX_SIZE   1024  /* 2 × MGL_MAX_PENDING_TEXTURE_READS */
#define MGL_VAO_REF_INDEX_SIZE    256   /* 2 × MGL_MAX_PENDING_VAO_REFS */
#define MGL_TEX_WRITE_INDEX_MASK  (MGL_TEX_WRITE_INDEX_SIZE - 1)
#define MGL_TEX_READ_INDEX_MASK   (MGL_TEX_READ_INDEX_SIZE - 1)
#define MGL_VAO_REF_INDEX_MASK    (MGL_VAO_REF_INDEX_SIZE - 1)
/* M2 snapshot donor open-address tables (batch_index+1; 0=empty).  Exact
 * keys and UBO-range-tolerant keys each get a table so share is O(1) instead
 * of scanning the donor window. */
#define MGL_SNAPSHOT_DONOR_INDEX_SIZE 256
#define MGL_SNAPSHOT_DONOR_INDEX_MASK (MGL_SNAPSHOT_DONOR_INDEX_SIZE - 1)

typedef enum {
    MGL_CMD_DRAW_ARRAYS = 0,
    MGL_CMD_DRAW_ELEMENTS,
    MGL_CMD_DRAW_ARRAYS_INSTANCED,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED,
    MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX,
    MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE,
    MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE,
} MGLDrawCommandType;

typedef struct {
    uint16_t binding_index;
    GLintptr offset;
    GLsizeiptr size;
} MGLDynamicUniformBinding;

typedef struct {
    uint8_t unit;
    uint8_t target_index;
    uint8_t is_active;
    GLuint  texture_name;
} MGLDynamicTextureBinding;

/* Per-draw vertex binding override for BindNoFlush merges.
 * `offset` is the absolute VERTEX_BINDING_OFFSET (GL 4.6 Table 23.4) for
 * this draw — not a delta vs the batch VAO snapshot. Storing absolute
 * offsets keeps BuildDynamicVertexArray and the direct Metal rebind path
 * consistent when the batch base slice is non-zero. */
typedef struct {
    GLuint   buffer_name;
    uint32_t offset;
    uint8_t  binding_index;
    uint8_t  reserved[3];
} MGLDynamicVertexBinding;

/* Immutable value key for the subset of TextureParameter represented by an
 * MTLSamplerState. Keeping this type independent of mgl_types_texture.h
 * avoids the glm_context.h / mgl_types_state.h include cycle. */
typedef struct MGLSamplerSnapshotKey {
    uint32_t target;
    uint32_t min_filter;
    uint32_t mag_filter;
    uint32_t wrap_s;
    uint32_t wrap_t;
    uint32_t wrap_r;
    uint32_t compare_mode;
    uint32_t compare_func;
    float    max_anisotropy;
    float    min_lod;
    float    max_lod;
    float    border_color[4];
} MGLSamplerSnapshotKey;

/* The texture target the snapshot was keyed on. */
static inline uint32_t mglSamplerSnapshotTarget(const MGLSamplerSnapshotKey *key)
{
    return key ? (uint32_t)key->target : 0u;
}

typedef struct {
    uint16_t key_index;
    uint8_t  stage;
    uint8_t  metal_slot;
    uint8_t  texture_unit;
    uint8_t  target_index;
} MGLSamplerSnapshotEntry;

typedef struct {
    uint8_t count;
    uint8_t reserved;
    MGLSamplerSnapshotEntry entries[MGL_MAX_SAMPLER_SNAPSHOT_ENTRIES];
} MGLSamplerSnapshotSet;

typedef struct {
    MGLDrawCommandType type;
    GLenum   mode;
    GLint    first;
    GLsizei  count;
    GLsizei  instanceCount;
    GLint    baseVertex;
    GLuint   baseInstance;
    /* gl_DrawID for programs using shader draw params.  MultiDraw*
     * sub-draws stamp their index here when deferred; single draws and
     * non-multidraw sources leave it 0 (memset-initialized). */
    GLint    draw_id;
    /* gl_BaseVertex the shader must observe.  Normally equals
     * baseVertex, but stream-merge bakes the source baseVertex into the
     * transposed indices and stores baseVertex=0 — this field keeps the
     * original for the draw-params payload. */
    GLint    shader_base_vertex;
    GLenum   indexType;
    GLuint   indexBufferOffset;
    GLuint   element_buffer_name;
    /* AUDIT-034: DrawRangeElements* index span [range_start, range_end].
     * has_index_range=0 for ordinary DrawElements (scan the index stream). */
    GLuint   range_start;
    GLuint   range_end;
    uint8_t  has_index_range;
    uint8_t  dynamic_vertex_binding_count;
    MGLDynamicVertexBinding
             dynamic_vertex_bindings[MGL_MAX_DYNAMIC_VERTEX_BINDINGS];
    uint8_t  dynamic_uniform_binding_count;
    MGLDynamicUniformBinding
             dynamic_uniform_bindings[MGL_MAX_DYNAMIC_UNIFORM_BINDINGS];
    uint8_t  dynamic_texture_binding_count;
    MGLDynamicTextureBinding
             dynamic_texture_bindings[MGL_MAX_DYNAMIC_TEXTURE_BINDINGS];
    uint16_t sampler_snapshot_id;
} MGLDrawCommand;

typedef enum {
    MGL_BATCH_PATH_DIRECT = 0,
    MGL_BATCH_PATH_MDI,
    MGL_BATCH_PATH_STREAM_MERGE,
    MGL_BATCH_PATH_ICB,
    MGL_BATCH_PATH_COUNT,
} MGLBatchPath;

typedef struct {
    uint32_t program_name;
    uint32_t program_pipeline_name;
    uint32_t vertex_program_name;
    uint32_t fragment_program_name;
    uint32_t vao_name;
    uint32_t fbo_name;
    int32_t  viewport[4];
    int32_t  scissor[4];
    uint8_t  scissor_enabled;
    uint8_t  primitive_type;
    uint16_t caps_flags;
    /* Explicit padding (the gap texture_hash's alignment requires anyway).
     * mglStateKeysEqual() is memcmp over the whole struct and the key is
     * built on the stack (mglComputeStateKey), so an unnamed gap here held
     * uninitialized residue: the same logical state could compare unequal
     * by chance.  Naming the field lets mglComputeStateKey zero it with the
     * other conditionally-written fields, making the byte sequence
     * deterministic for equality and any future bytewise hashing. */
    uint32_t _padding;
    uint64_t texture_hash;
    uint64_t render_state_hash;
    uint64_t uniform_buffer_hash;
    uint64_t vertex_layout_hash;
} MGLStateKey;

/* Draw-identity layout contract (STATE_MACHINE_REVIEW §4.1/M0).  These
 * offsets are what makes the memcmp in mglStateKeysEqual correct; a field
 * insertion that moves them must revisit mglComputeStateKey's fixed-zero
 * list (and the explicit _padding above). */
_Static_assert(offsetof(MGLStateKey, caps_flags) == 58,
               "MGLStateKey head layout changed; the memcmp-equality contract "
               "and mglComputeStateKey's fixed-zero list must be revisited");
_Static_assert(offsetof(MGLStateKey, _padding) == 60,
               "MGLStateKey padding moved; it must stay the only unnamed-value "
               "gap and stay zeroed by mglComputeStateKey");
_Static_assert(offsetof(MGLStateKey, texture_hash) == 64,
               "MGLStateKey hash block misaligned; memcmp equality would read "
               "a different gap");
_Static_assert(sizeof(MGLStateKey) == 96,
               "MGLStateKey size changed; tail padding would need the same "
               "explicit-field treatment as _padding");

typedef struct {
    MGLStateKey     key;
    uint64_t        vertex_layout_nodatamove_hash;
    uint32_t        command_count;
    uint32_t        command_capacity;
    MGLDrawCommand *commands;
    void           *state_snapshot;
    void           *vao_snapshot;
    void           *source_vao;
    void           *retained_program;
    void           *retained_vertex_program;
    void           *retained_fragment_program;
    void           *retained_geometry_program;
    void           *retained_tess_control_program;
    void           *retained_tess_eval_program;
    void           *retained_compute_program;
    void           *stream_vertex_buffer;
    void           *stream_index_buffer;
    size_t          stream_vertex_bytes;
    size_t          stream_index_bytes;
    size_t          stream_index_count;
    size_t          stream_vertex_stride;
    uint64_t        stream_layout_hash;
    uint16_t        sampler_snapshot_id;
    bool            mdi_compatible;
    bool            uses_elements;
    bool            stream_merged;
    bool            has_dynamic_uniform_bindings;
    bool            has_dynamic_vertex_bindings;
    bool            has_dynamic_texture_bindings;
    bool            has_sampler_snapshots;
    bool            sampler_snapshots_mixed;
    bool            arena_managed;  /* snapshot/commands allocated from arena */
    /* M2 snapshot dedup: this batch points at an earlier equal-key batch's
     * state_snapshot/vao_snapshot instead of owning a capture.  It must not
     * free them; the donor does.  See mglInitializeOrShareBatchStateSnapshot. */
    bool            snapshot_shared;
    /* P2 staging: resolved encode ops for the DIRECT path.  Recorded but not
     * consumed yet (the flush still restores and issues through the legacy
     * path); ops_eligible marks that the stream was built for this batch. */
    MGLBatchOpStream ops;
    bool            ops_eligible;
    /* Arena-allocated bitmask (MGL_PLAIN_UNIFORM_ACTIVE_WORDS uint64_t words)
     * of plain uniform locations whose bytes were snapshotted inline into
     * batch->ops at record time (so subsequent glUniform* mutations do not
     * require a bufR draw-batch flush). NULL when none were inlined. */
    uint64_t       *inline_plain_mask;
    uint32_t        recorded_plain_uniform_epoch;
    /* Per-batch path inputs captured at the first appended command, from the
     * same live state mglBatchScheduleDrawBatch reads at flush time.  The
     * planner consumes these instead of re-deriving them (cull distance is a
     * program property, polygon-mode-point and primitive-restart are draw
     * state the record side already sees). */
    uint8_t         path_uses_cull_distance;
    /* VS program reads gl_DrawID / gl_BaseVertex via the reserved
     * shader-draw-params vertex slot; the op stream carries it as
     * PAYLOAD_DRAW_ID ops. */
    uint8_t         path_uses_shader_draw_params;
    /* Program has a geometry-shader stage: draws go through the GS
     * expansion host path (mglDrawHostHandleGeometry), which rotates
     * encoders — such batches must stay DIRECT + legacy issue and are
     * op-ineligible. */
    uint8_t         path_has_geometry_shader;
    uint8_t         path_polygon_mode_point;
    uint8_t         path_polygon_mode_line;
    uint8_t         path_primitive_restart;
    /* Batch contains a GL_PATCHES draw: key.primitive_type collapses
     * patches into 0xFF with every other emulated mode, so the batch
     * needs its own flag.  Such batches route DIRECT and issue through
     * mglIssueDraw* (tess host expansion), same as GS. */
    uint8_t         path_is_patches;
    /* GL cull state for the op-stream fully-culled check
     * (mglRenderDrawModeFullyCulled needs the GL enum, not the resolved
     * MTLCullMode the raster op carries). */
    uint8_t         path_cull_face;
    uint8_t         path_cull_face_pad[1];
    /* Any image unit bound at record time (glBindImageTexture).  ICB
     * batches with image state are vetoed from the indirect path: the
     * storage-image encoder binding is suspected of not surviving
     * executeCommandsInBuffer state inheritance (black draws + readback
     * faults under MGL_ENABLE_ICB). */
    uint8_t         path_uses_images;
    uint32_t        path_cull_face_mode;
    /* Draw-buffer selection captured at record time.  glDrawBuffer(s)
     * state is per-FBO (stored on the FBO object for named FBOs, in
     * default_draw_buffer* for the default framebuffer); op-stream
     * pass-match needs the batch's own values rather than whatever is
     * live at consume time. */
    uint32_t        path_draw_buffer;
    int32_t         path_draw_buffer_count;
    uint32_t        path_draw_buffers[MAX_COLOR_ATTACHMENTS];
    /* Remaining pass-match inputs: whether depth/stencil attachments are
     * expected, and the max color attachment count. */
    uint8_t         path_depth_test;
    uint8_t         path_stencil_test;
    uint8_t         path_has_stencil_format;
    uint8_t         path_max_color_attachments;
    /* Write masks feeding op-stream RT-write marks: host-fallback
     * mglBatchRtMarkCurrentFramebufferDrawAttachments gates the depth and
     * stencil marks on these; capture them with the rest of the path
     * inputs so RT marking stays snapshot-free. */
    uint8_t         path_depth_writemask;
    uint8_t         path_stencil_writemask;
    uint8_t         path_stencil_back_writemask;
    uint8_t         path_blend;
    uint8_t         path_framebuffer_srgb;
    /* Bit0: VS bound sampler uses GL_MIN/GL_MAX reduction; Bit1: FS. */
    uint8_t         path_sampler_reduction;
    /* GL clip origin (GL_LOWER_LEFT / GL_UPPER_LEFT) and point-sprite
     * coord origin feeding the raster-orientation / fragCoord-slot
     * calculations on the op-stream path. */
    uint32_t        path_clip_origin;
    uint32_t        path_point_sprite_coord_origin;
    /* Raw draw-expansion inputs captured at the same point: enough to build
     * an MGLDrawEncodeState per draw op without a GLMState (polygon_mode +
     * the primitive-restart triple).  The path_* booleans above are the
     * scheduler-facing projections of these. */
    uint32_t        draw_polygon_mode;
    uint8_t         draw_primitive_restart;
    uint8_t         draw_primitive_restart_fixed;
    uint16_t        _draw_pad;
    uint32_t        draw_primitive_restart_index;
    /* Encoder depth-stencil descriptor inputs + blend color + stencil
     * refs, captured at record time.  The op-stream flush applies these
     * per batch (they are encoder state, not PSO and not recorded ops). */
    MGLRenderDepthStencilValues ds_values;
} MGLDrawBatch;

typedef struct {
    void     *buffer;
    uint64_t  start;
    uint64_t  end;
} MGLBufferReadRange;

typedef struct {
    MGLDrawBatch batches[MGL_MAX_BATCHES];
    uint32_t     batch_count;
    /* Re-entrancy guard: batches stay in the buffer for the whole flush,
     * so a nested flush triggered by expansion host paths (tess/GS
     * issue calling back into GL entries that flush) would re-issue the
     * batch currently being consumed — infinite recursion.  Set for the
     * duration of mglRendererFlushDrawBufferLocked; nested calls no-op
     * (the outer flush already drains everything in order). */
    bool         flush_active;
    uint32_t     total_commands;
    void        *mdi_scratch_buffer;
    size_t       mdi_scratch_capacity;
    uint32_t     array_cmd_count;
    uint32_t     element_cmd_count;
    bool         has_deferred_uniform_range_rebind;
    bool         sampler_snapshot_incomplete;
    /* T12-1: sampler payload arrays are heap-backed (grow up to max).
     * Key/set indexes stay inline (fixed power-of-two hash tables). */
    MGLSamplerSnapshotKey *sampler_snapshot_keys;
    uint16_t     sampler_snapshot_key_capacity;
    uint16_t     sampler_snapshot_key_count;
    uint16_t     sampler_snapshot_key_index[MGL_SAMPLER_SNAPSHOT_KEY_INDEX_SIZE];
    MGLSamplerSnapshotSet *sampler_snapshot_sets;
    uint16_t     sampler_snapshot_set_capacity;
    uint16_t     sampler_snapshot_set_count;
    uint16_t     sampler_snapshot_set_index[MGL_SAMPLER_SNAPSHOT_SET_INDEX_SIZE];
    /* T12-1: range table is heap-backed and grows up to
     * MGL_MAX_PENDING_BUFFER_RANGES.  bucket[] stays inline (4 KiB).  Reset
     * must free the heap pointers before the whole-struct memset. */
    MGLBufferReadRange *buffer_read_ranges;
    uint32_t     *buffer_read_range_next;
    uint32_t     buffer_read_range_capacity;
    uint32_t     buffer_read_range_count;
    bool         buffer_read_range_overflow;
    /* Hash index over buffer_read_ranges bucketed by buffer pointer so
     * insert/query walk only that buffer's ranges instead of all of them.
     * bucket holds (range_index + 1) of the newest entry, 0 = empty; entries
     * chain via buffer_read_range_next (same +1 encoding). */
    uint32_t     buffer_read_range_bucket[MGL_BUFFER_RANGE_BUCKET_SIZE];
    void        **texture_write_objects;
    uint32_t     texture_write_capacity;
    uint32_t     texture_write_count;
    bool         texture_write_overflow;
    /* hash-set index for O(1) dedup/membership on texture_write_objects.
     * Slot value is (array_index + 1); 0 = empty. Zeroed by memset in reset. */
    uint32_t     texture_write_index[MGL_TEX_WRITE_INDEX_SIZE];
    void        **texture_read_objects;
    uint32_t     texture_read_capacity;
    uint32_t     texture_read_count;
    bool         texture_read_overflow;
    /* hash-set index for O(1) dedup/membership on texture_read_objects. */
    uint32_t     texture_read_index[MGL_TEX_READ_INDEX_SIZE];
    /* VAO → pending non-stream batch reverse index (T13-4).
     * Pointer set covers source_vao / snapshot->vao; name set covers the
     * no-snapshot key.vao_name fallback.  stream_merged batches are never
     * registered.  Zeroed by the whole-struct memset in reset. */
    void        *pending_vao_refs[MGL_MAX_PENDING_VAO_REFS];
    uint32_t     pending_vao_ref_count;
    bool         pending_vao_ref_overflow;
    uint32_t     pending_vao_ref_index[MGL_VAO_REF_INDEX_SIZE];
    uint32_t     pending_vao_names[MGL_MAX_PENDING_VAO_REFS];
    uint32_t     pending_vao_name_count;
    bool         pending_vao_name_overflow;
    uint32_t     pending_vao_name_index[MGL_VAO_REF_INDEX_SIZE];
    /* Latest snapshot-owning donor per key (exact / UBO-tolerant). Zeroed by
     * the whole-struct memset in reset. */
    uint32_t     snapshot_donor_exact[MGL_SNAPSHOT_DONOR_INDEX_SIZE];
    uint32_t     snapshot_donor_ubo[MGL_SNAPSHOT_DONOR_INDEX_SIZE];
} MGLCommandBuffer;

/* GL API -> DrawCommand Recorder -> DrawCommandBuffer. */
void mglInitCommandBuffer(MGLCommandBuffer *cb);
void mglResetCommandBufferForContext(GLMContext ctx, MGLCommandBuffer *cb);
/* Context teardown: destroy pooled transient scratch (see GLMContext
 * transient_pool).  Never called by the per-flush reset. */
void mglDrainTransientPoolForContext(GLMContext ctx);
void mglComputeStateKey(GLMContext ctx, GLenum mode, bool uses_elements, MGLStateKey *out);
bool mglStateKeysEqual(const MGLStateKey *a, const MGLStateKey *b);
void mglRecordDrawCommand(GLMContext ctx, const MGLDrawCommand *cmd);
void mglRecordMultiDrawElementsBaseVertex(GLMContext ctx, GLenum mode,
                                          const GLsizei *count, GLenum type,
                                          const void *const *indices,
                                          GLsizei drawcount,
                                          const GLint *basevertex,
                                          GLuint element_buffer_name);
void mglFlushCommandBuffer(GLMContext ctx);
void mglFlushPendingDraws(GLMContext ctx);
/* MGL_EAGER_COMMIT: submit the command buffer once work is already
 * encoded (call after mglFlushPendingDraws at explicit sync points). */
void mglFlushCommitEncodedWork(GLMContext ctx);
bool mglPendingDrawsReadBufferRange(GLMContext ctx, void *buffer, int64_t offset, int64_t size);
bool mglPendingDrawsWriteTexture(GLMContext ctx, void *texture);
bool mglPendingDrawsReadTexture(GLMContext ctx, void *texture);
void mglFlushPendingDrawsForBuffer(GLMContext ctx, void *buffer);
void mglFlushPendingDrawsForBufferRange(GLMContext ctx, void *buffer, int64_t offset, int64_t size);
void mglFlushPendingDrawsForVertexArray(GLMContext ctx, void *vao);
void mglFlushPendingDrawsForTexture(GLMContext ctx, void *texture);
void mglFlushPendingDrawsBeforeTextureWrite(GLMContext ctx, void *texture);
void mglFlushPendingDrawsForActiveTextures(GLMContext ctx);

/* MGL_BIND_NO_FLUSH (default ON; =0 off): pure texture/buffer rebinds skip
 * unconditional full flush; content mutation paths still flush. */
int mglBindNoFlushEnabled(void);

/* Per-draw sampler snapshots are default-on and can be disabled with
 * MGL_DRAW_SAMPLER_SNAPSHOT=0. The parameter query returns true only when
 * every pending draw has a complete immutable sampler snapshot. */
int mglSamplerSnapshotEnabled(void);
bool mglSamplerSnapshotCanDeferParameter(GLMContext ctx, GLenum pname);

/* Draw command classification helpers (pure functions, no ctx dependency). */

/* Human-readable name for a draw command type, or "unknown" for
 * unrecognized values.  Used by diagnostic/trace logging. */
const char *mglDrawCommandTypeName(MGLDrawCommandType type);

/* Returns true if `cmd->type` is an indexed (glDrawElements*) variant,
 * false for array (glDrawArrays*) variants or NULL cmd. */
bool mglDrawCommandUsesElements(const MGLDrawCommand *cmd);

/* Resolve CommandIR object names against the live hash tables. Deleted
 * names fail closed (NULL) instead of retaining stale pointers. */
struct Buffer_t;
struct Texture_t;
struct Buffer_t *mglDrawCommandElementBuffer(GLMContext ctx,
                                             const MGLDrawCommand *cmd);
struct Buffer_t *mglNamedBuffer(GLMContext ctx, GLuint name);
struct Texture_t *mglNamedTexture(GLMContext ctx, GLuint name);

/* T12: process-lifetime peak occupancy of the inline command-buffer tables.
 * Updated on insert; not cleared by flush/reset (only by the reset API). */
typedef struct {
    uint32_t buffer_read_ranges;
    uint32_t texture_writes;
    uint32_t texture_reads;
    uint32_t sampler_snapshot_keys;
    uint32_t sampler_snapshot_sets;
    uint32_t pending_vao_refs;
    uint32_t pending_vao_names;
} MGLCommandBufferOccupancyPeaks;

void mglGetCommandBufferOccupancyPeaks(MGLCommandBufferOccupancyPeaks *out);

#ifdef __cplusplus
}
#endif

#endif /* draw_command_h */
