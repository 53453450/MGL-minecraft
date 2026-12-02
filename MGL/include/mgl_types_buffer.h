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
 * mgl_types_buffer.h
 * MGL
 *
 * Buffer domain type definitions split from glm_context.h.
 */

#ifndef mgl_types_buffer_h
#define mgl_types_buffer_h

#include <mach/vm_types.h>
#include "glm_params.h"
#include "glm_context_fwd.h" /* GLMContext — G5: types headers stay off full Rec */

enum {
    _TEXTURE_BUFFER = 0, // duplicate of _TEXTURE_BUFFER_TARGET
    _ARRAY_BUFFER,
    _ELEMENT_ARRAY_BUFFER,
    _UNIFORM_BUFFER,
    _UNIFORM_CONSTANT,
    _SHADER_STORAGE_BUFFER,
    _TRANSFORM_FEEDBACK_BUFFER,
    _QUERY_BUFFER,
    _PIXEL_PACK_BUFFER,
    _PIXEL_UNPACK_BUFFER,
    _ATOMIC_COUNTER_BUFFER,
    _COPY_READ_BUFFER,
    _COPY_WRITE_BUFFER,
    _DISPATCH_INDIRECT_BUFFER,
    _DRAW_INDIRECT_BUFFER,
    _PARAMETER_BUFFER,
    _MAX_BUFFER_TYPES
};

/* Single source of truth for the batch-snapshot hot/cold buffer_base split.
 * Two sites must agree on this partition: mglCopyHotStateFields copies the
 * hot set into the snapshot (the cold set stays live in active_state through
 * replay, since nothing in replay writes it), and kMGLSnapshotBufferBaseTypes
 * retains/releases the hot set.  Expanding these X-macro lists at each site
 * keeps them in lockstep.  See mgl_types_state.h. */
#define MGL_SNAPSHOT_HOT_BUFFER_BASE_TYPES(_X_) \
    _X_(_UNIFORM_BUFFER) \
    _X_(_UNIFORM_CONSTANT) \
    _X_(_SHADER_STORAGE_BUFFER) \
    _X_(_TRANSFORM_FEEDBACK_BUFFER) \
    _X_(_ATOMIC_COUNTER_BUFFER)

#define MGL_SNAPSHOT_COLD_BUFFER_BASE_TYPES(_X_) \
    _X_(_TEXTURE_BUFFER) \
    _X_(_ARRAY_BUFFER) \
    _X_(_ELEMENT_ARRAY_BUFFER) \
    _X_(_QUERY_BUFFER) \
    _X_(_PIXEL_PACK_BUFFER) \
    _X_(_PIXEL_UNPACK_BUFFER) \
    _X_(_COPY_READ_BUFFER) \
    _X_(_COPY_WRITE_BUFFER) \
    _X_(_DISPATCH_INDIRECT_BUFFER) \
    _X_(_DRAW_INDIRECT_BUFFER) \
    _X_(_PARAMETER_BUFFER)

enum {
    kMGLSnapshotHotBufferBaseCount = 0
#define MGL_SNAPSHOT_COUNT_ONE(_t_) + 1
        MGL_SNAPSHOT_HOT_BUFFER_BASE_TYPES(MGL_SNAPSHOT_COUNT_ONE),
    kMGLSnapshotColdBufferBaseCount = 0
        MGL_SNAPSHOT_COLD_BUFFER_BASE_TYPES(MGL_SNAPSHOT_COUNT_ONE),
#undef MGL_SNAPSHOT_COUNT_ONE
};

enum {
    _UNIFORM_BASE = 0,
    _TRANSFORM_FEEDBACK_BASE,
    _SHADER_STORAGE_BASE,
    _ATOMIC_COUNTER_BASE,
    _MAX_BASE_TARGET
};

#define DIRTY_BUFFER_DATA   0x1
#define DIRTY_BUFFER_ADDR   (DIRTY_BUFFER_DATA << 1)

typedef struct {
    unsigned int  count;
    unsigned int  instanceCount;
    unsigned int  first;
    unsigned int  baseInstance;
} DrawArraysIndirectCommand;

typedef struct {
    unsigned int  count;
    unsigned int  instanceCount;
    unsigned int  first;
    int  baseVertex;
    unsigned int  baseInstance;
} DrawElementsIndirectCommand;

typedef struct BufferData_t {
    GLuint          dirty_bits;
    size_t          buffer_size;
    vm_address_t    buffer_data;
} BufferData;

#define BUFFER_IMMUTABLE_STORAGE_FLAG   0x1
#define BUFFER_MAP_PERSISTENT_BIT       (BUFFER_IMMUTABLE_STORAGE_FLAG << 1)

typedef enum MGLBufferInitSource_t {
    kInitNone = 0,
    kInitBufferDataNull,
    kInitBufferDataCopy,
    kInitBufferSubData,
    kInitCopyBufferSubData,
    kInitReadPixels,
    kInitMapWrite
} MGLBufferInitSource;

struct MGLBufferBackend;

typedef struct Buffer_t {
    GLuint name;
    GLenum target;
    GLuint index;
    GLsizeiptr size;
    GLenum usage;
    GLenum access;
    GLbitfield access_flags;
    GLboolean immutable_storage; // GL_BUFFER_IMMUTABLE_STORAGE
    GLboolean mapped;
    GLuint storage_flags; // GL_BUFFER_STORAGE_FLAGS
    GLsizeiptr mapped_offset;
    GLsizeiptr mapped_length;
    BufferData data;
    GLboolean has_initialized_data;
    GLboolean ever_written;
    /* CPU shadow holds map-write bytes not yet uploaded to the Metal buffer.
     * Set on unmap after a writable map; cleared when encoding uploads the
     * shadow or a GPU write is copied back into it.  Read-map refresh from
     * Metal is skipped while set (GL 4.6 §6.3). */
    GLboolean cpu_shadow_pending;
    /* Sticky: the buffer has been bound to a target a shader may write
     * (SSBO/atomic counter/transform feedback), so the Metal store — not the
     * CPU shadow — is authoritative outside the CPU-written range.  Uploads
     * preserve the rest instead of overwriting it from the shadow. */
    GLboolean gpu_write_target;
    GLintptr written_min;
    GLintptr written_max; // exclusive byte offset, -1 when unknown/unwritten
    /* Bumped by every CPU-side content mutation (mglBufferMarkWrite and the
     * allocate-uninitialized reset).  Consumers that snapshot derived facts
     * about the bytes (index scans) key their cache on this version instead
     * of re-deriving validity from the write parameters. */
    uint64_t content_version;
    MGLBufferInitSource last_init_source;
    GLintptr last_write_offset;
    GLsizeiptr last_write_size;
    const void *last_write_src_ptr;
    uint64_t last_write_src_hash;
    /* Cached drawElements index-range scans (min/max), shared by the hazard
     * vertex-range walk and the stream-merge candidate walk.
     * Keyed on content_version + (offset,count,type,restart).  Multi-slot
     * exact match only (covering/superset hits over-mark hazards on MC).
     * Mapped / persistent / GPU-write targets still rescan every draw. */
/* Iris hitch frames thrash small RR caches (PERF elScan miss≈1.7k @16).
 * 128 exact slots stay Spec-safe (same keying; still no covering hits). */
#define MGL_ELEMENT_SCAN_CACHE_SLOTS 128
    struct {
        uint32_t min_index;       /* restart-excluding min */
        uint32_t max_index;       /* restart-excluding max */
        uint32_t all_min_index;   /* min over every index */
        uint32_t all_max_index;   /* max over every index */
        uint64_t content_version;
        uint64_t offset;
        uint32_t count;
        GLenum   type;
        uint32_t restart_index;
        uint8_t  restart_enabled;
        uint8_t  valid;
        uint8_t  live_valid;      /* scan saw a non-restart index */
    } scan_cache[MGL_ELEMENT_SCAN_CACHE_SLOTS];
    uint8_t     scan_cache_insert; /* next round-robin store slot */
    /* Cached structural index-buffer pattern (validated once per
     * content_version): 0=unchecked, 1=none, 2=quad-6 (group q has
     * min=4q, max=4q+3), 3=linear (index[i]==i). Enables O(1) exact
     * min/max bounds without thrashing scan_cache on quad EBOs. */
    uint64_t    index_pattern_version;
    GLenum      index_pattern_type;
    uint8_t     index_pattern_kind;
    /* PERF-024: skip restart-index rescans when this draw range had no restart
     * markers (Metal has no HW primitive restart; encode splits segments). */
    uint64_t    restart_absent_encode_key;
    uint8_t     restart_absent_encode_valid;
    /* Backend state kept beside the buffer's own storage (CoW snapshot pool,
     * expanded index copy).  Opaque here; see mgl_backend_objects.h.  Release
     * only through mglRenderReleaseBufferBackend. */
    struct MGLBufferBackend *backend;
    void *mapped_ptr;
    GLboolean transient_batch_buffer;
    /* Program-owned storage for a default-block (glUniform*) location.  Small
     * slots are bound with set*Bytes straight from the CPU shadow, so no
     * MTLBuffer is materialized up front; consumers that need one (compute,
     * isolated stage bindings) create it lazily from the current shadow.
     * See updateDirtyBuffer and bindVertexBuffersToCurrentRenderEncoder. */
    GLboolean plain_uniform_slot;
    /* reference count for deferred buffer lifetime management.
     * Follows the Program refcount pattern (program.c:441-475).
     * - newBuffer sets refcount=1 (caller holds initial reference)
     * - mglRetainBufferReference increments
     * - mglReleaseBufferReference decrements; when refcount==0 && delete_status,
     *   releases mtl_data + buffer_data and frees the shell
     * - mglDeleteBuffers sets delete_status=GL_TRUE and calls release; if
     *   refcount>0 (in-flight batch holds reference), shell becomes tombstone
     *   until the last release frees it */
    int refcount;
    GLboolean delete_status;
    char *debug_label;  /* ObjectLabel, GL 4.6 §20.7; NULL = empty */
    /* ARB_sparse_buffer: one byte per SPARSE_BUFFER_PAGE_SIZE_ARB page.
     * Non-zero = committed.  NULL when the buffer is not sparse.  Decommit
     * clears bits and zeros the CPU shadow (and Metal store) so later reads
     * see a defined zero rather than stale fully-resident contents. */
    uint8_t *sparse_page_committed;
    GLuint sparse_page_count;
    /* Set when a GPU-ordered v2 MGL_PKT_COPY_BUFFER upload is queued to this
     * buffer; cleared after encode-thread drain on respecify or readback. */
    uint8_t v2_pending_blit_write;
} Buffer;

/* Dirty-bit bookkeeping for the buffer record, so the backend asks instead of
 * reading the field. */
static inline uint32_t mglBufferDirtyBitsOf(const Buffer *buf)
{
    return buf ? buf->data.dirty_bits : 0u;
}

static inline void mglBufferSetDirtyBitsOf(Buffer *buf, uint32_t bits)
{
    if (buf) buf->data.dirty_bits |= bits;
}

static inline void mglBufferClearDirtyBitsOf(Buffer *buf, uint32_t bits)
{
    if (buf) buf->data.dirty_bits &= ~bits;
}

static inline void mglBufferAssignDirtyBitsOf(Buffer *buf, uint32_t bits)
{
    if (buf) buf->data.dirty_bits = bits;
}

static inline void mglBufferResetDirtyBitsOf(Buffer *buf)
{
    if (buf) buf->data.dirty_bits = 0u;
}


/* Buffer reference counting (mirrors Program refcount pattern).
 * Declared here alongside the Buffer type, matching how Program refcount
 * helpers are declared in mgl_types_program.h. */
void mglRetainBufferReference(Buffer *buf);
void mglReleaseBufferReference(GLMContext ctx, Buffer *buf);
void mglReleaseBufferStorage(Buffer *buf);

typedef struct BufferBaseTarget_t {
    GLuint      buffer;
    GLsizeiptr  offset;
    GLsizeiptr  size;
    Buffer      *buf;
} BufferBaseTarget;

#define MAX_BINDABLE_BUFFERS    84
/* Default-block uniform locations (GL 4.6 §7.6.1 / MAX_UNIFORM_LOCATIONS).
 * Distinct from MAX_BINDABLE_BUFFERS, which is UBO/SSBO/atomic binding points. */
#define MAX_PLAIN_UNIFORM_LOCATIONS 1024
#define MGL_PLAIN_UNIFORM_ACTIVE_WORDS \
    ((MAX_PLAIN_UNIFORM_LOCATIONS + 63u) / 64u)
#define MGL_MAX_VERTEX_ATTRIB_BINDINGS MAX_VERTEX_BUFFER_BINDINGS
#define MGL_RUNTIME_ARRAY_SIZE_BUFFER_INDEX 25u  /* Metal buffer slot for spvBufferSizeConstants */

/* Active-binding bitmap: 84 bits fit in 2 × uint64_t.  Bit i is set iff
 * buffers[i].buf != NULL.  Maintained at bind/unbind/delete time so that
 * mglTrackPendingBaseBufferReads can skip the ~84-slot scan per target and
 * only visit active slots (typically single digits in Minecraft). */
#define MGL_BUFFER_BASE_ACTIVE_WORDS 2u

typedef struct BufferBase_t {
    BufferBaseTarget    buffers[MAX_BINDABLE_BUFFERS];
    uint64_t            active_mask[MGL_BUFFER_BASE_ACTIVE_WORDS];
} BufferBase;

/* Active-binding bitmap helpers.  Called at bind/unbind/delete time to keep
 * active_mask in sync with which slots have buf != NULL.  mglTrackPending-
 * BaseBufferReads uses the bitmap to skip empty slots without scanning. */
static inline void mglBufferBaseSetActive(BufferBase *base, GLuint index)
{
    if (!base || index >= MAX_BINDABLE_BUFFERS) return;
    base->active_mask[index >> 6] |= (uint64_t)1u << (index & 63u);
}

static inline void mglBufferBaseClearActive(BufferBase *base, GLuint index)
{
    if (!base || index >= MAX_BINDABLE_BUFFERS) return;
    base->active_mask[index >> 6] &= ~((uint64_t)1u << (index & 63u));
}

/* Rebuild the bitmap from scratch by scanning buffers[].  Used after bulk
 * operations (e.g. delete cleanup) that may clear multiple slots. */
static inline void mglBufferBaseRebuildActiveMask(BufferBase *base)
{
    if (!base) return;
    base->active_mask[0] = 0u;
    base->active_mask[1] = 0u;
    for (GLuint i = 0; i < MAX_BINDABLE_BUFFERS; i++) {
        if (base->buffers[i].buf) {
            mglBufferBaseSetActive(base, i);
        }
    }
}

typedef struct BufferMap_t {
    GLuint      buffer_base_index;
    GLuint      attribute_mask;
    GLuint      resource_type;
    GLuint      resource_index;
    GLuint      metal_binding_index;
    GLboolean   has_metal_binding;
    Buffer      *buf;
    GLintptr    offset;
    GLsizeiptr  size;
} BufferMap;

static inline GLsizeiptr mglBufferMapStorageRemaining(const BufferMap *map)
{
    if (!map || !map->buf || map->offset < 0 ||
        map->buf->size <= map->offset) {
        return 0;
    }

    return map->buf->size - map->offset;
}

static inline size_t mglBufferMapAvailableBackingBytes(const BufferMap *map,
                                                       size_t backing_size)
{
    if (!map || map->offset < 0 || (size_t)map->offset >= backing_size) {
        return 0;
    }

    GLsizeiptr storage_remaining = mglBufferMapStorageRemaining(map);
    size_t backing_remaining = backing_size - (size_t)map->offset;
    if (storage_remaining <= 0 || (size_t)storage_remaining > backing_remaining) {
        return storage_remaining > 0 ? backing_remaining : 0;
    }
    return (size_t)storage_remaining;
}

/* OpenGL 4.2+ permits an indexed range to extend beyond the buffer's current
 * data store.  The usable range is resolved when the buffer is consumed;
 * size == 0 is the BindBufferBase sentinel for the whole current store. */
static inline GLsizeiptr mglBufferMapVisibleSize(const BufferMap *map)
{
    GLsizeiptr visible = mglBufferMapStorageRemaining(map);

    if (visible > 0 && map->size > 0 && map->size < visible) {
        visible = map->size;
    }
    return visible;
}

/* Minecraft 1.21.11 binds ChunkSection with glBindBufferRange size=64 while
 * writing the full 96-byte std140 block (TextureSize lives at offset 72).
 * Desktop GL commonly still serves the trailing store; Metal only exposes the
 * bound length.  Extend readonly UBO ranges up to the reflected block size
 * when the underlying buffer still holds those bytes. */
static inline GLsizeiptr mglBufferMapExtendUniformRange(GLsizeiptr bound_size,
                                                        GLsizeiptr buffer_size,
                                                        GLsizeiptr offset,
                                                        size_t reflected_required)
{
    if (bound_size <= 0 || reflected_required == 0 ||
        (size_t)bound_size >= reflected_required ||
        buffer_size <= offset) {
        return bound_size;
    }

    GLsizeiptr remaining = buffer_size - offset;
    GLsizeiptr want = (GLsizeiptr)reflected_required;
    if (remaining < want) {
        want = remaining;
    }
    return want > bound_size ? want : bound_size;
}

static inline size_t mglBufferMapVisibleBackingBytes(const BufferMap *map,
                                                      size_t backing_size)
{
    size_t backed = mglBufferMapAvailableBackingBytes(map, backing_size);
    GLsizeiptr visible = mglBufferMapVisibleSize(map);

    if (visible <= 0) {
        return 0;
    }
    return (size_t)visible < backed ? (size_t)visible : backed;
}

typedef struct BufferMapList_t {
    GLuint      count;
    BufferMap   buffers[MAX_MAPPED_BUFFERS];
} BufferMapList;

/* The buffer has CPU-side changes the Metal store has not seen yet. */
static inline int mglBufferHasPendingUpdate(const Buffer *buffer)
{
    return buffer && buffer->data.dirty_bits ? 1 : 0;
}

/* The Metal store absorbed the CPU range.  A persistently-coherent mapping
 * keeps its data pending; otherwise the CPU shadow and written range are
 * dropped so a later GPU-write copy-on-write does not re-apply them. */
static inline void mglBufferMarkAbsorbedByMetal(Buffer *buffer, int coherent)
{
    if (!buffer) return;
    if (coherent) {
        buffer->data.dirty_bits = DIRTY_BUFFER_DATA;
        return;
    }
    buffer->data.dirty_bits &= ~(DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);
    buffer->cpu_shadow_pending = GL_FALSE;
    buffer->written_min = -1;
    buffer->written_max = -1;
}

/* The Metal store was rewritten from the whole CPU copy: nothing is pending. */
static inline void mglBufferMarkSyncedToMetal(Buffer *buffer)
{
    if (!buffer) return;
    buffer->data.dirty_bits = 0;
    buffer->cpu_shadow_pending = GL_FALSE;
    buffer->written_min = -1;
    buffer->written_max = -1;
}

/* A backend-made uniform buffer standing in for packed plain uniforms (the
 * draw path binds Buffer objects).  Create returns a zeroed object with the
 * GL-visible fields set; Adopt installs a Metal store and returns the handle
 * it replaces (NULL the first time) for the caller to release. */
#ifdef __cplusplus
extern "C" {
#endif
Buffer *mglBufferTransientCreate(GLuint name);
void *mglBufferTransientAdopt(Buffer *buffer, void *mtl_buffer,
                              size_t padded_size);
#ifdef __cplusplus
}
#endif

#endif /* mgl_types_buffer_h */
