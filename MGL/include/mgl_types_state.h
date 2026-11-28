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
 * mgl_types_state.h
 * MGL
 *
 * GL state (GLMState) and dirty-bit definitions split from glm_context.h.
 */

#ifndef mgl_types_state_h
#define mgl_types_state_h

#include <string.h>
#include <stddef.h>

#include "mgl_types_buffer.h"
#include "mgl_types_texture.h"
#include "mgl_types_vertex.h"
#include "mgl_types_program.h"
#include "mgl_types_framebuffer.h"
#include "mgl_types_sync.h"
#include "hash_table.h"
#include "draw_command.h"

/* Authoritative dirty-bit masks (single source: mgl_dirty_bits.h, shared
 * with the pure-C batch restore plan so the two can never drift again). */
#include "mgl_dirty_bits.h"
#include "mgl_state_identity_table.h"

/* State-key hash domains. Keep invalidation and recomputation on the same
 * masks so renderer-side dirty-bit consumption cannot silently stale a cache. */
#define MGL_TEXTURE_HASH_DIRTY_BITS \
    (DIRTY_TEX_BINDING | DIRTY_SAMPLER | DIRTY_IMAGE_UNIT_STATE)
#define MGL_VERTEX_LAYOUT_HASH_DIRTY_BITS (DIRTY_VAO)
#define MGL_RENDER_STATE_HASH_DIRTY_BITS \
    (DIRTY_RENDER_STATE | DIRTY_BUFFER_BASE_STATE | DIRTY_PROGRAM)

typedef struct {
    GLuint dirty_bits;

    // clear request clear_bitmask from glClear to Metal
    // NOTE: clear_bitmask is deprecated - clears are recorded per-FBO/attachment
    GLbitfield  clear_bitmask;

    // Default framebuffer clear state (used when framebuffer == NULL)
    GLbitfield  default_fbo_clear_bitmask;
    GLfloat     default_clear_color[4];

    // opengl state

    // keep these out of the var struct for debugging and access

    /* Error queue — per GL 4.6 spec, the error queue must hold at least 16
     * distinct errors.  When the queue is full, new errors are dropped (the
     * spec guarantees at least 16 are retained).  error_head is the index of
     * the next error to return from glGetError; error_count is the number of
     * queued errors.  The legacy `error` field mirrors the head for backwards
     * compatibility with code that reads/writes it directly. */
    #define MGL_ERROR_QUEUE_SIZE 16
    GLenum error;   // glGetError (mirrors error_queue[error_head] for legacy code)
    GLenum error_queue[MGL_ERROR_QUEUE_SIZE];
    GLuint error_head;
    GLuint error_count;
    GLuint error_raises;   // every raised error, including codes already queued

    GLuint draw_buffer; // GL_DRAW_BUFFER / GL_DRAW_BUFFER0
    GLsizei draw_buffer_count;
    GLenum draw_buffers[MAX_COLOR_ATTACHMENTS];
    GLuint read_buffer; // GL_READ_BUFFER
    GLuint default_draw_buffer;
    GLsizei default_draw_buffer_count;
    GLenum default_draw_buffers[MAX_COLOR_ATTACHMENTS];
    GLuint default_read_buffer;
    GLuint max_color_attachments; // GL_MAX_COLOR_ATTACHMENTS
    GLuint max_vertex_attribs; // GL_MAX_VERTEX_ATTRIBS
    GLint viewport[4]; // GL_VIEWPORT
    GLfloat viewport_array[MGL_MAX_VIEWPORTS][4];
    GLboolean viewport_array_set; // glViewportIndexedf* set any slot > 0
    GLint scissor_box_array[MGL_MAX_VIEWPORTS][4];
    GLboolean scissor_box_defined; // set by glScissor or the first window attach
    GLdouble depth_range_array[MGL_MAX_VIEWPORTS][2];
    GLfloat color_clear_value[4]; // GL_COLOR_CLEAR_VALUE

    Buffer *buffers[MAX_BINDABLE_BUFFERS];
    // Compatibility slot for VAO 0 element-array binding.
    Buffer *default_vao_element_array_buffer;
    // Proxy texture probe state per texture target/index (capability query, no allocation).
    ProxyTextureQueryState proxy_texture_query[_MAX_TEXTURE_TYPES];

    VertexArray *vao;
    Texture     *tex;
    Renderbuffer *renderbuffer;
    Framebuffer *framebuffer;
    Framebuffer *readbuffer;

    GLuint      active_texture; // GL_ACTIVE_TEXTURE
    unsigned    active_texture_mask[4];
    Texture     *active_textures[TEXTURE_UNITS];
    TextureUnit texture_units[TEXTURE_UNITS];
    Sampler     *texture_samplers[TEXTURE_UNITS];
    ImageUnit   image_units[TEXTURE_UNITS];

    GLsizei sync_name;

    /* tracks live Sync objects so destroyGLMContext can release
     * their Metal resources. Placed in the HashTable block (skipped by
     * mglCopyHotStateFields) because internal keys/states arrays may be
     * reallocated, making shallow snapshot copies unsafe. */
    HashTable sync_table;

    HashTable vao_table;
    HashTable buffer_table;
    HashTable texture_table;
    HashTable shader_table;
    HashTable program_table;
    HashTable program_pipeline_table;
    HashTable transform_feedback_table;
    HashTable renderbuffer_table;
    HashTable framebuffer_table;
    HashTable sampler_table;

    Shader      *shaders[_MAX_SHADER_TYPES];
    Program     *program;
    GLuint      program_name;
    ProgramPipeline *program_pipeline;
    TransformFeedback *transform_feedback;

    BufferBase  buffer_base[_MAX_BUFFER_TYPES];

    // pixel pack unpack
    PixelStore  pack;
    PixelStore  unpack;
    
    // metal buffer mappings
    BufferMapList vertex_buffer_map_list;

    CurrentVertexAttrib current_vertex_attrib[MAX_ATTRIBS];
    BufferMapList fragment_buffer_map_list;
    BufferMapList compute_buffer_map_list;

    // enable / disable caps
    GLMCaps     caps;

    GLboolean conditional_render_active;
    GLboolean conditional_render_skip;
    GLuint    conditional_render_query;
    GLenum    conditional_render_mode;
    GLboolean query_depth_known;
    GLfloat   query_depth_value;

    // hints
    GLMHints    hints;

    /* Dirty-Flag Hash Optimization
     * Cache hash values to avoid recomputing on every draw when state unchanged.
     * dirty flags indicate which hashes need recomputation. */
    uint64_t cached_texture_hash;
    uint64_t cached_vertex_layout_hash;
    uint64_t cached_vertex_layout_nodatamove_hash;
    uint64_t cached_render_state_hash;
    uint64_t cached_uniform_buffer_hash;
    uint8_t  texture_dirty;
    uint8_t  vertex_layout_dirty;
    uint8_t  render_state_dirty;
    uint8_t  uniform_buffer_dirty;
    /* Lazily-built OR of program/pipeline vertex+fragment
     * sampled_texture_unit_mask.  Built on first query per draw and
     * invalidated whenever DIRTY_PROGRAM is signaled (glUseProgram /
     * glUseProgramStages / uniform sampler uploads / relink).
     * Turns the 128-unit per-draw scan in mglCaptureDynamicTextureBindings
     * and the per-unit mglStateSamplesTextureUnit calls in
     * mglFlushPendingDrawsForActiveTextures / mglTrackPendingSampledTextureReads
     * from O(128) program queries into O(1) bit tests.  When no program and
     * no pipeline is bound, the mask is set to all-ones to preserve the
     * legacy conservative "return true" semantics of mglStateSamplesTextureUnit. */
    uint32_t active_sampled_texture_unit_mask[4];  /* 128 bits */
    uint8_t  active_sampled_texture_unit_mask_valid;
    uint8_t  _hash_cache_padding[2];

    // put at end, big chunk of yuck
    GLMParams   var;
} GLMState;

/* State-key invalidation is latched when a live mutation is made. Renderer
 * consumption of the legacy bits must not alter those independent flags. */
static inline void mglInvalidateStateHashCachesForDirtyBits(GLMState *state,
                                                            GLuint dirty_bits)
{
    if (!state || dirty_bits == 0u) return;

    if ((dirty_bits & MGL_TEXTURE_HASH_DIRTY_BITS) != 0u)
        state->texture_dirty = 1;
    if ((dirty_bits & MGL_VERTEX_LAYOUT_HASH_DIRTY_BITS) != 0u)
        state->vertex_layout_dirty = 1;
    if ((dirty_bits & MGL_RENDER_STATE_HASH_DIRTY_BITS) != 0u) {
        state->render_state_dirty = 1;
        /* uniform_buffer_hash inputs (buffer_base[_UNIFORM_BUFFER]) are a
         * strict subset of render_state_hash inputs, so the same dirty bits
         * invalidate both.  Kept as a separate cache field because
         * mglStateKeysEqualIgnoringUniformRanges XORs it back out of
         * render_state_hash during batch merge comparisons. */
        state->uniform_buffer_dirty = 1;
    }
    /* DIRTY_PROGRAM invalidates the merged active_sampled_texture_unit_mask
     * because the underlying program/pipeline sampler-resource → texture-unit
     * resolution changes (glUseProgram, glUseProgramStages, glUniform1i on a
     * sampler location, relink).  Lazy rebuild happens on next query. */
    if ((dirty_bits & DIRTY_PROGRAM) != 0u) {
        state->active_sampled_texture_unit_mask_valid = 0u;
    }
}

static inline void mglMarkRendererDirtyBits(GLMState *state, GLuint dirty_bits)
{
    if (!state || dirty_bits == 0u) return;
    state->dirty_bits |= dirty_bits;
}

/* The renderer has consumed `dirty_bits`; drop them. */
static inline void mglClearRendererDirtyBits(GLMState *state, GLuint dirty_bits)
{
    if (!state) return;
    state->dirty_bits &= ~dirty_bits;
}

/* The renderer has consumed every pending change. */
static inline void mglClearAllRendererDirtyBits(GLMState *state)
{
    if (!state) return;
    state->dirty_bits = 0;
}

/* State-key input mutations preserve the renderer's legacy dirty bits and
 * also invalidate every cache domain fed by those bits. */
static inline void mglMarkStateDirtyBits(GLMState *state, GLuint dirty_bits)
{
    mglMarkRendererDirtyBits(state, dirty_bits);
    mglInvalidateStateHashCachesForDirtyBits(state, dirty_bits);
}

static inline void mglClearStateDirtyBitsPreservingHashInvalidation(GLMState *state)
{
    if (!state) return;
    state->dirty_bits = 0;
}

/* === Selective state snapshot helpers ===
 *
 * GLMState is 92KB (measured 91,952 B on arm64), but only ~61KB of fields
 * (measured 61,240 B) are read by the Metal encoder during batch replay.
 * The cold regions are:
 *   - 11 embedded HashTables (sync_table + 10 others, ~1KB): restored from savedState at replay time
 *     (snapshot copies are stale — internal keys/states arrays may have been
 *     reallocated)
 *   - 11 of 16 buffer_base types (29.7KB): never read by the encoder during
 *     graphics replay.  Only _UNIFORM_BUFFER, _UNIFORM_CONSTANT,
 *     _SHADER_STORAGE_BUFFER, _TRANSFORM_FEEDBACK_BUFFER, and
 *     _ATOMIC_COUNTER_BUFFER are accessed by mapShaderBufferResourcesToBufferMap.
 *
 * Using mglCopyHotStateFields instead of full sizeof(GLMState) memcpy saves
 * ~33.4% (30.7KB) per snapshot creation and per restore.
 *
 * Cold buffer_base types need no restore: the hot copy skips them and
 * nothing in replay writes them, so active_state keeps the live values.
 * Only the HashTables are fixed up at the restore call site. */

/* Actual bytes mglCopyHotStateFields writes per snapshot: the whole struct
 * minus the two skipped cold regions.  The same regions are pinned by the
 * _Static_asserts below, so this stays honest as the struct evolves. */
static inline size_t mglSnapshotHotStateBytes(void)
{
    return sizeof(GLMState)
         /* 11 embedded HashTables (sync_table + 10 others) */
         - 11 * sizeof(HashTable)
         /* the cold buffer_base types, counted from the X-macro list */
         - (size_t)kMGLSnapshotColdBufferBaseCount * sizeof(BufferBase);
}

/* Alias used by STATE_DATAFLOW G3 / comments that still say mglHotStateCopyBytes. */
static inline size_t mglHotStateCopyBytes(void)
{
    return mglSnapshotHotStateBytes();
}

/* mglCopyHotStateFields copies GLMState in memcpy regions that identify the
 * skipped ranges (the embedded HashTable block and the cold buffer_base
 * slots) purely by offsetof arithmetic.  A field reorder or insertion in
 * those ranges would silently drop data from the snapshot, so lock the
 * layout assumptions into compile errors. */

/* The gap [sync_table, shaders) skipped by region 2 must be exactly the 11
 * embedded HashTables; a hot field inserted there would not be copied. */
_Static_assert(offsetof(GLMState, shaders) - offsetof(GLMState, sync_table)
               == 11 * sizeof(HashTable),
               "GLMState HashTable block changed; revisit mglCopyHotStateFields region boundaries");

/* The gap [buffer_base, pack) skipped between regions 4 and 5 must be exactly
 * buffer_base[_MAX_BUFFER_TYPES]; region 5 assumes pack follows the array. */
_Static_assert(offsetof(GLMState, pack) - offsetof(GLMState, buffer_base)
               == _MAX_BUFFER_TYPES * sizeof(BufferBase),
               "field inserted between buffer_base and pack; revisit mglCopyHotStateFields region 5");

/* The hot list (mglCopyHotStateFields) and cold list are both expanded from
 * the X-macros in mgl_types_buffer.h; this checks that together they cover
 * every buffer_base type exactly once, so adding a type without classifying
 * it hot or cold breaks the build. */
_Static_assert(kMGLSnapshotHotBufferBaseCount + kMGLSnapshotColdBufferBaseCount
               == _MAX_BUFFER_TYPES,
               "buffer type added without classifying it hot or cold; update "
               "MGL_SNAPSHOT_HOT/COLD_BUFFER_BASE_TYPES in mgl_types_buffer.h");

static inline void mglCopyHotStateFields(GLMState *dst, const GLMState *src)
{
    if (!dst || !src || dst == src) return;

    /* T9-1: hot snapshot is an explicit region table plus the hot
     * buffer_base X-macro.  Which GLMState members belong in key / hash /
     * hot is named by MGL_STATE_IDENTITY_ROWS (mgl_state_identity_table.h);
     * G4 CHECK 1b enforces key↔table bijection.  Hot *copy* stays region
     * memcpy (not per-field) for speed. */
    static const struct {
        size_t start;
        size_t end; /* exclusive; sizeof(GLMState) for the trailing region */
    } kHotRegions[] = {
        /* Region 1: [0, sync_table) — everything before the HashTable block. */
        { 0, offsetof(GLMState, sync_table) },
        /* Region 3: [shaders, buffer_base) — skip 11 HashTables (region 2). */
        { offsetof(GLMState, shaders), offsetof(GLMState, buffer_base) },
        /* Region 5: [pack, end) — everything after buffer_base. */
        { offsetof(GLMState, pack), sizeof(GLMState) },
    };

    for (size_t i = 0; i < sizeof(kHotRegions) / sizeof(kHotRegions[0]); i++) {
        size_t start = kHotRegions[i].start;
        size_t end = kHotRegions[i].end;
        if (end <= start) continue;
        memcpy((char *)dst + start, (char *)src + start, end - start);
    }

    /* Region 4: copy only the hot buffer_base types read by the encoder.
     * The hot set is defined once in mgl_types_buffer.h and expanded here. */
#define MGL_SNAPSHOT_COPY_HOT(_t_) dst->buffer_base[_t_] = src->buffer_base[_t_];
    MGL_SNAPSHOT_HOT_BUFFER_BASE_TYPES(MGL_SNAPSHOT_COPY_HOT)
#undef MGL_SNAPSHOT_COPY_HOT
}

/* Two-level compare-copy: 1KB blocks, refined to 64B granules inside
 * mismatching blocks.  Compare reads are cheaper than the write traffic of
 * an unconditional copy, and a region whose only change is a pointer or a
 * binding value rewrites just its own granule instead of the whole region.
 * Skipping the copy of bytes that already match is behaviorally identical
 * to copying them, so this is a pure no-op elimination.  Returns the bytes
 * actually written. */
static inline size_t mglCopyRegionBlocksIfChanged(char *dst, const char *src,
                                                  size_t len)
{
    size_t copied = 0;
    size_t off = 0;
    while (off < len) {
        const size_t blk = (len - off < 1024) ? len - off : 1024;
        if (memcmp(dst + off, src + off, blk) == 0) {
            off += blk;
            continue;
        }
        size_t g = 0;
        while (g < blk) {
            const size_t gran = (blk - g < 64) ? blk - g : 64;
            if (memcmp(dst + off + g, src + off + g, gran) != 0) {
                memcpy(dst + off + g, src + off + g, gran);
                copied += gran;
            }
            g += gran;
        }
        off += blk;
    }
    return copied;
}

/* Block-wise copy of the hot state that skips bytes already present in dst.
 * It exists because consecutive batches in a flush usually differ only in a
 * handful of scattered fields (buffer pointers, UBO slice offsets, binding
 * mirrors); region-granular compares let one changed byte pin a whole
 * 22KB region into a permanent mismatch.  dirty_bits is copied unconditionally
 * because the restore recomputes it right after this call.  Returns the
 * bytes actually written (the restore-cost metric). */
static inline size_t mglCopyHotStateFieldsIfChanged(GLMState *dst, const GLMState *src)
{
    if (!dst || !src || dst == src) return 0;

    size_t copied = sizeof(GLuint);
    if (dst->dirty_bits != src->dirty_bits) {
        dst->dirty_bits = src->dirty_bits;
    }

    /* Region 1 tail: [dirty_bits, sync_table) — error queue, bindings,
     * texture unit state. */
    copied += mglCopyRegionBlocksIfChanged(
        (char *)dst + sizeof(GLuint),
        (const char *)src + sizeof(GLuint),
        offsetof(GLMState, sync_table) - sizeof(GLuint));
    /* Region 3: [shaders, buffer_base) — skip the 11 HashTables. */
    copied += mglCopyRegionBlocksIfChanged(
        (char *)dst + offsetof(GLMState, shaders),
        (const char *)src + offsetof(GLMState, shaders),
        offsetof(GLMState, buffer_base) - offsetof(GLMState, shaders));
    /* Region 5: [pack, end) — map lists, caps, the volatile hash-cache
     * block and the binding-mirror-laden var tail. */
    copied += mglCopyRegionBlocksIfChanged(
        (char *)dst + offsetof(GLMState, pack),
        (const char *)src + offsetof(GLMState, pack),
        sizeof(GLMState) - offsetof(GLMState, pack));

    /* Region 4: the hot buffer_base slots carry the per-draw UBO slice
     * offsets; a changed slice rewrites only its slot's granules. */
#define MGL_SNAPSHOT_COPY_HOT_IF_CHANGED(_t_)                           \
    copied += mglCopyRegionBlocksIfChanged(                             \
        (char *)&dst->buffer_base[_t_],                                 \
        (const char *)&src->buffer_base[_t_],                           \
        sizeof(BufferBase));
    MGL_SNAPSHOT_HOT_BUFFER_BASE_TYPES(MGL_SNAPSHOT_COPY_HOT_IF_CHANGED)
#undef MGL_SNAPSHOT_COPY_HOT_IF_CHANGED

    return copied;
}

/* Like mglCopyHotStateFieldsIfChanged, but skips region 5 ([pack, end) —
 * volatile hash-cache / binding-mirror var tail). Used when prev/cur keys
 * match ignoring uniform ranges: that tail is recomputed from live state and
 * is the bulk of Iris restore memcpy when only UBO slices change. Region 1/3
 * and hot buffer_base (including UBO baseline for ApplyDynamicBindings) still
 * refresh. */
static inline size_t
mglCopyHotStateFieldsIfChangedSkipVolatileTail(GLMState *dst,
                                               const GLMState *src)
{
    if (!dst || !src || dst == src) return 0;

    size_t copied = sizeof(GLuint);
    if (dst->dirty_bits != src->dirty_bits) {
        dst->dirty_bits = src->dirty_bits;
    }

    copied += mglCopyRegionBlocksIfChanged(
        (char *)dst + sizeof(GLuint),
        (const char *)src + sizeof(GLuint),
        offsetof(GLMState, sync_table) - sizeof(GLuint));
    copied += mglCopyRegionBlocksIfChanged(
        (char *)dst + offsetof(GLMState, shaders),
        (const char *)src + offsetof(GLMState, shaders),
        offsetof(GLMState, buffer_base) - offsetof(GLMState, shaders));

#define MGL_SNAPSHOT_COPY_HOT_IF_CHANGED_NO_TAIL(_t_)                   \
    copied += mglCopyRegionBlocksIfChanged(                             \
        (char *)&dst->buffer_base[_t_],                                 \
        (const char *)&src->buffer_base[_t_],                           \
        sizeof(BufferBase));
    MGL_SNAPSHOT_HOT_BUFFER_BASE_TYPES(MGL_SNAPSHOT_COPY_HOT_IF_CHANGED_NO_TAIL)
#undef MGL_SNAPSHOT_COPY_HOT_IF_CHANGED_NO_TAIL

    return copied;
}

#endif /* mgl_types_state_h */
