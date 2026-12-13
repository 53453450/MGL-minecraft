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
 * textures.c
 * MGL
 *
 */

#include <mach/mach_vm.h>
#include <mach/mach_init.h>
#include <mach/vm_map.h>
#include <mach/mach_time.h>

#include <errno.h>
#include <execinfo.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#include <Accelerate/Accelerate.h>

#include "pixel_utils.h"
#include "utils.h"
#include "glm_context.h"
#include "draw_command.h"
#include "mgl_frame_activity.h"
#include "mgl_pixel_format.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_texture_compat.h"
#include "mgl_readback_policy.h"
#include "mgl_rt_sync.h"

extern void *getBufferData(GLMContext ctx, Buffer *ptr);
extern Buffer *findBuffer(GLMContext ctx, GLuint buffer);
extern GLsizei mglSafeMaxTextureSize(GLMContext ctx);
extern GLuint textureIndexFromTarget(GLMContext ctx, GLenum target);
extern void mglReadPixels(GLMContext ctx, GLint x, GLint y, GLsizei width,
                          GLsizei height, GLenum format, GLenum type,
                          void *pixels);
extern bool getParam(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLint *iparam, GLfloat *fparam);
#include "mgl_trace_log.h"
#include "mgl_textures_internal.h"
#include "mgl_render_api_engine.h"
#include "mgl_render_pass_sync_ops.h"
#include "recorder.h"
#include "mgl_texture_backend.h"

void mglTexStorage1D(GLMContext ctx, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width)
{
    Texture *tex;
    GLboolean proxy;

    proxy = false;

    switch(target)
    {
        case GL_TEXTURE_1D:
            break;

        case GL_PROXY_TEXTURE_1D:
            proxy = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(mglTexStorageInternalFormatValid(internalformat), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(checkMaxLevels(levels, width, 1, 1), GL_INVALID_OPERATION);

    if (proxy)
    {
        mglHandleProxyTexImageQuery(ctx, target, 0, internalformat, width, 1, 1, 0);
        return;
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(!tex->immutable_storage, GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels, false, internalformat, width, 1, 1, proxy);
}

void mglTextureStorage1D(GLMContext ctx, GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width)
{
    Texture *tex;

    if (!mglTexStorageInternalFormatValid(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(checkMaxLevels(levels, width, 1, 1), GL_INVALID_OPERATION);

    tex = getTex(ctx, texture, 0);
    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_1D, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(!tex->immutable_storage, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels, false, internalformat, width, 1, 1, false);
}

void mglTexStorage2D(GLMContext ctx, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height)
{
    Texture *tex;
    GLboolean is_array;
    GLboolean proxy;
    GLuint num_faces;

    is_array = false;
    proxy = false;
    num_faces = 1;

    switch(target)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_RECTANGLE:
            break;

        case GL_PROXY_TEXTURE_2D:
        case GL_PROXY_TEXTURE_RECTANGLE:
            proxy = true;
            break;

        case GL_TEXTURE_CUBE_MAP:
            num_faces = 6;
            proxy = false;
            break;

        case GL_PROXY_TEXTURE_CUBE_MAP:
            num_faces = 6;
            proxy = true;
            break;

        case GL_TEXTURE_1D_ARRAY:
            is_array = true;
            break;

        case GL_PROXY_TEXTURE_1D_ARRAY:
            is_array = true;
            proxy = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(mglTexStorageInternalFormatValid(internalformat), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);

    if (target == GL_TEXTURE_RECTANGLE || target == GL_PROXY_TEXTURE_RECTANGLE) {
        ERROR_CHECK_RETURN(levels == 1, GL_INVALID_OPERATION);
    } else if (target == GL_TEXTURE_1D_ARRAY || target == GL_PROXY_TEXTURE_1D_ARRAY) {
        ERROR_CHECK_RETURN(checkMaxLevels(levels, width, 1, 1), GL_INVALID_OPERATION);
    } else {
        ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, 1), GL_INVALID_OPERATION);
    }

    if (proxy)
    {
        mglHandleProxyTexImageQuery(ctx, target, 0, internalformat, width, height, 1, 0);
        return;
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(!tex->immutable_storage, GL_INVALID_OPERATION);

    texStorage(ctx, tex, num_faces, levels, is_array, internalformat, width, height, 1, proxy);
}


static void mglSparseHeapResetTracking(Texture *tex)
{
    if (!tex) return;
    tex->sparse_heap_next_tile = 0u;
    tex->sparse_heap_range_count = 0u;
    if (tex->sparse_heap_used && tex->sparse_heap_used_cap > 0u) {
        memset(tex->sparse_heap_used, 0, (size_t)tex->sparse_heap_used_cap);
    }
}

static int mglSparseHeapEnsureUsedBitmap(Texture *tex, uint64_t tile_cap)
{
    if (!tex || tile_cap == 0u) return 0;
    if (tex->sparse_heap_used && tex->sparse_heap_used_cap >= tile_cap)
        return 1;
    uint8_t *grown = (uint8_t *)realloc(tex->sparse_heap_used, (size_t)tile_cap);
    if (!grown) return 0;
    if (tile_cap > tex->sparse_heap_used_cap) {
        memset(grown + tex->sparse_heap_used_cap, 0,
               (size_t)(tile_cap - tex->sparse_heap_used_cap));
    }
    tex->sparse_heap_used = grown;
    tex->sparse_heap_used_cap = tile_cap;
    return 1;
}

static int mglSparseHeapAllocOneTile(Texture *tex, uint64_t tile_cap,
                                     uint64_t *cursor, uint64_t *slot_out)
{
    if (!tex || !tex->sparse_heap_used || tile_cap == 0u || !slot_out)
        return 0;
    if (tex->sparse_heap_next_tile < tile_cap &&
        !tex->sparse_heap_used[tex->sparse_heap_next_tile]) {
        const uint64_t s = tex->sparse_heap_next_tile++;
        tex->sparse_heap_used[s] = 1;
        *slot_out = s;
        return 1;
    }
    uint64_t start = cursor ? *cursor : 0u;
    if (start >= tile_cap) start = 0u;
    for (uint64_t i = start; i < tile_cap; i++) {
        if (!tex->sparse_heap_used[i]) {
            tex->sparse_heap_used[i] = 1;
            if (i + 1u > tex->sparse_heap_next_tile)
                tex->sparse_heap_next_tile = i + 1u;
            if (cursor) *cursor = i + 1u;
            *slot_out = i;
            return 1;
        }
    }
    for (uint64_t i = 0u; i < start; i++) {
        if (!tex->sparse_heap_used[i]) {
            tex->sparse_heap_used[i] = 1;
            if (i + 1u > tex->sparse_heap_next_tile)
                tex->sparse_heap_next_tile = i + 1u;
            if (cursor) *cursor = i + 1u;
            *slot_out = i;
            return 1;
        }
    }
    return 0;
}

static int mglSparseHeapAppendRange(Texture *tex, GLint level,
                                    GLint x, GLint y, GLint z,
                                    GLint w, GLint h, GLint d,
                                    uint64_t heap_offset,
                                    uint64_t tile_count)
{
    if (tex->sparse_heap_range_count == tex->sparse_heap_range_cap) {
        const GLuint cap =
            tex->sparse_heap_range_cap ? tex->sparse_heap_range_cap * 2u : 16u;
        MGLSparseHeapRange *grown = (MGLSparseHeapRange *)realloc(
            tex->sparse_heap_ranges, (size_t)cap * sizeof(*grown));
        if (!grown) return 0;
        tex->sparse_heap_ranges = grown;
        tex->sparse_heap_range_cap = cap;
    }
    tex->sparse_heap_ranges[tex->sparse_heap_range_count++] =
        (MGLSparseHeapRange){level, x, y, z, w, h, d, heap_offset, tile_count};
    return 1;
}

static void mglSparseHeapTrimNextTile(Texture *tex)
{
    if (!tex || !tex->sparse_heap_used) return;
    while (tex->sparse_heap_next_tile > 0u &&
           tex->sparse_heap_next_tile <= tex->sparse_heap_used_cap &&
           !tex->sparse_heap_used[tex->sparse_heap_next_tile - 1u]) {
        tex->sparse_heap_next_tile--;
    }
}

/* Open-addressed hash set of Metal tile coordinates (level, tx, ty, tz_or_s)
 * used during commit/replay so an already-mapped Metal tile is never mapped
 * twice or charged a second heap slot (e.g. 3D slice-by-slice commits or
 * sub-tile splits). */
typedef struct MGLSparseTileKey_t {
    uint32_t level;
    uint32_t tx;
    uint32_t ty;
    uint32_t tz_or_s;
} MGLSparseTileKey;

typedef struct MGLSparseTileSet_t {
    MGLSparseTileKey *keys;
    uint8_t *used;
    size_t cap; /* power of 2 */
    size_t count;
} MGLSparseTileSet;

static uint64_t mglSparseTileHash(MGLSparseTileKey k)
{
    uint64_t h = ((uint64_t)k.level << 48) ^ ((uint64_t)k.tz_or_s << 32) ^
                 ((uint64_t)k.ty << 16) ^ (uint64_t)k.tx;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

static int mglSparseTileSetInit(MGLSparseTileSet *set, size_t initial_cap)
{
    size_t cap = 64u;
    while (cap < initial_cap * 2u && cap < (1u << 26)) cap <<= 1;
    set->keys = (MGLSparseTileKey *)malloc(cap * sizeof(*set->keys));
    set->used = (uint8_t *)calloc(cap, 1u);
    if (!set->keys || !set->used) {
        free(set->keys);
        free(set->used);
        set->keys = NULL;
        set->used = NULL;
        set->cap = 0u;
        set->count = 0u;
        return 0;
    }
    set->cap = cap;
    set->count = 0u;
    return 1;
}

static void mglSparseTileSetDestroy(MGLSparseTileSet *set)
{
    free(set->keys);
    free(set->used);
    set->keys = NULL;
    set->used = NULL;
    set->cap = 0u;
    set->count = 0u;
}

static int mglSparseTileSetGrow(MGLSparseTileSet *set)
{
    const size_t new_cap = set->cap ? set->cap * 2u : 64u;
    MGLSparseTileKey *nk = (MGLSparseTileKey *)malloc(new_cap * sizeof(*nk));
    uint8_t *nu = (uint8_t *)calloc(new_cap, 1u);
    if (!nk || !nu) {
        free(nk);
        free(nu);
        return 0;
    }
    const size_t mask = new_cap - 1u;
    for (size_t i = 0u; i < set->cap; i++) {
        if (!set->used[i]) continue;
        size_t idx = (size_t)(mglSparseTileHash(set->keys[i]) & mask);
        while (nu[idx]) idx = (idx + 1u) & mask;
        nu[idx] = 1;
        nk[idx] = set->keys[i];
    }
    free(set->keys);
    free(set->used);
    set->keys = nk;
    set->used = nu;
    set->cap = new_cap;
    return 1;
}

/* Returns 1 if inserted (was not present), 0 if already present, -1 on OOM. */
static int mglSparseTileSetInsert(MGLSparseTileSet *set, MGLSparseTileKey k)
{
    if ((set->count + 1u) * 2u >= set->cap) {
        if (!mglSparseTileSetGrow(set)) return -1;
    }
    const size_t mask = set->cap - 1u;
    size_t idx = (size_t)(mglSparseTileHash(k) & mask);
    while (set->used[idx]) {
        const MGLSparseTileKey cur = set->keys[idx];
        if (cur.level == k.level && cur.tx == k.tx &&
            cur.ty == k.ty && cur.tz_or_s == k.tz_or_s) {
            return 0;
        }
        idx = (idx + 1u) & mask;
    }
    set->used[idx] = 1;
    set->keys[idx] = k;
    set->count++;
    return 1;
}

/* Drop stray mappings on pages that are not in the CPU commit list.  Metal
 * may keep tiles mapped after a write to an uncommitted region; Unmap makes
 * subsequent reads return zero and matches ARB_sparse_texture2. */
int mglSparsePageIntersectsCommit(const Texture *tex, GLint level,
                                         GLint x, GLint y, GLint z,
                                         GLint w, GLint h, GLint d)
{
    GLuint i;
    const int ms = tex->target == GL_TEXTURE_2D_MULTISAMPLE ||
                   tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
    for (i = 0; i < tex->sparse_commit_count; i++) {
        const MGLSparseCommit *c = &tex->sparse_commits[i];
        GLint cz = c->z, cd = c->d;
        if (c->level != level)
            continue;
        /* MS commitment is recorded in GL layer space; scrub/ranges walk Metal
         * sample-plane slices.  Map plane -> layer for the Z test. */
        if (ms) {
            const GLint stride = 8;
            if (tex->target == GL_TEXTURE_2D_MULTISAMPLE) {
                cz = 0;
                cd = stride;
            } else {
                cz = c->z * stride;
                cd = c->d * stride;
            }
        }
        if (x < c->x + c->w && x + w > c->x &&
            y < c->y + c->h && y + h > c->y &&
            z < cz + cd && z + d > cz)
            return 1;
    }
    return 0;
}

/* Map all not-yet-mapped Metal tiles covered by `boxes[0..box_count-1]` in a
 * single batched MTL4 updateTextureMappings call, deduplicating against
 * owner->sparse_heap_ranges so live heap usage can never exceed metal_tiles.
 * Returns GL_NO_ERROR on success, or GL_OUT_OF_MEMORY / GL_INVALID_OPERATION. */
static GLenum mglSparseMapBoxesDeduplicated(Texture *owner, void *tex_handle,
                                            const MGLSparseCommit *boxes,
                                            GLuint box_count,
                                            uint32_t tile_x, uint32_t tile_y,
                                            uint32_t tile_z)
{
    if (!owner || !owner->sparse_heap || !tex_handle || box_count == 0u)
        return GL_NO_ERROR;
    if (tile_x == 0u || tile_y == 0u) return GL_INVALID_OPERATION;
    if (tile_z == 0u) tile_z = 1u;

    const uint64_t tile_cap =
        mglRenderSparseTextureGetHeapTileCapacity(owner->sparse_heap);
    if (tile_cap == 0u || !mglSparseHeapEnsureUsedBitmap(owner, tile_cap)) {
        fprintf(stderr,
                "MGL ERROR: sparse heap capacity unavailable tex=%u cap=%llu\n",
                (unsigned)owner->name, (unsigned long long)tile_cap);
        return GL_OUT_OF_MEMORY;
    }

    const int is_3d = (owner->target == GL_TEXTURE_3D);
    const uint32_t ms_stride = 8u; /* MGL_TEXTURE_MS_PLANE_STRIDE */

    MGLSparseTileSet mapped;
    if (!mglSparseTileSetInit(&mapped, (size_t)owner->sparse_heap_range_count + 64u)) {
        return GL_OUT_OF_MEMORY;
    }
    for (GLuint i = 0u; i < owner->sparse_heap_range_count; i++) {
        const MGLSparseHeapRange r = owner->sparse_heap_ranges[i];
        MGLSparseTileKey k = {
            (uint32_t)r.level,
            (uint32_t)r.x / tile_x,
            (uint32_t)r.y / tile_y,
            is_3d ? ((uint32_t)r.z / tile_z) : (uint32_t)r.z
        };
        if (mglSparseTileSetInsert(&mapped, k) < 0) {
            mglSparseTileSetDestroy(&mapped);
            return GL_OUT_OF_MEMORY;
        }
    }

    MGLSparseMapTileOp *ops = NULL;
    uint32_t op_count = 0u, op_cap = 0u;
    uint64_t alloc_cursor = 0u;
    GLenum err = GL_NO_ERROR;

    for (GLuint b = 0u; b < box_count && err == GL_NO_ERROR; b++) {
        const MGLSparseCommit u = boxes[b];
        if (u.w <= 0 || u.h <= 0 || u.d <= 0) continue;
        const uint32_t tx0 = (uint32_t)u.x / tile_x;
        const uint32_t tx1 = (uint32_t)(u.x + u.w - 1) / tile_x;
        const uint32_t ty0 = (uint32_t)u.y / tile_y;
        const uint32_t ty1 = (uint32_t)(u.y + u.h - 1) / tile_y;
        uint32_t tz0 = 0u, tz1 = 0u;
        uint32_t s0 = 0u, s1 = 0u;
        if (is_3d) {
            tz0 = (uint32_t)u.z / tile_z;
            tz1 = (uint32_t)(u.z + u.d - 1) / tile_z;
        } else if (owner->target == GL_TEXTURE_2D_MULTISAMPLE) {
            s0 = 0u;
            s1 = ms_stride - 1u;
        } else if (owner->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
            s0 = (uint32_t)u.z * ms_stride;
            s1 = (uint32_t)(u.z + u.d) * ms_stride - 1u;
        } else {
            s0 = (uint32_t)u.z;
            s1 = (uint32_t)(u.z + u.d - 1);
        }

        for (uint32_t s = s0; s <= s1 && err == GL_NO_ERROR; s++) {
            for (uint32_t tz = tz0; tz <= tz1 && err == GL_NO_ERROR; tz++) {
                for (uint32_t ty = ty0; ty <= ty1 && err == GL_NO_ERROR; ty++) {
                    for (uint32_t tx = tx0; tx <= tx1; tx++) {
                        MGLSparseTileKey k = {
                            (uint32_t)u.level, tx, ty, is_3d ? tz : s
                        };
                        const int ins = mglSparseTileSetInsert(&mapped, k);
                        if (ins < 0) {
                            err = GL_OUT_OF_MEMORY;
                            break;
                        }
                        if (ins == 0) {
                            /* Metal tile is already mapped in sparse_heap_ranges. */
                            continue;
                        }
                        uint64_t slot = 0u;
                        if (!mglSparseHeapAllocOneTile(owner, tile_cap,
                                                       &alloc_cursor, &slot)) {
                            fprintf(stderr,
                                    "MGL ERROR: sparse heap exhausted tex=%u target=0x%x ifmt=0x%x level=%d live=%u pending=%u cap=%llu\n",
                                    (unsigned)owner->name,
                                    (unsigned)owner->target,
                                    (unsigned)owner->internalformat,
                                    (int)u.level,
                                    (unsigned)owner->sparse_heap_range_count,
                                    (unsigned)op_count,
                                    (unsigned long long)tile_cap);
                            err = GL_OUT_OF_MEMORY;
                            break;
                        }
                        if (op_count == op_cap) {
                            const uint32_t ncap = op_cap ? op_cap * 2u : 64u;
                            MGLSparseMapTileOp *grown =
                                (MGLSparseMapTileOp *)realloc(
                                    ops, (size_t)ncap * sizeof(*grown));
                            if (!grown) {
                                owner->sparse_heap_used[slot] = 0;
                                err = GL_OUT_OF_MEMORY;
                                break;
                            }
                            ops = grown;
                            op_cap = ncap;
                        }
                        ops[op_count++] = (MGLSparseMapTileOp){
                            tx, ty, is_3d ? tz : 0u, is_3d ? 0u : s,
                            (uint32_t)u.level, slot
                        };
                    }
                }
            }
        }
    }

    mglSparseTileSetDestroy(&mapped);

    if (err != GL_NO_ERROR) {
        for (uint32_t i = 0u; i < op_count; i++) {
            if (ops[i].heap_offset < owner->sparse_heap_used_cap) {
                owner->sparse_heap_used[ops[i].heap_offset] = 0;
            }
        }
        mglSparseHeapTrimNextTile(owner);
        free(ops);
        return err;
    }

    if (op_count == 0u) {
        free(ops);
        return GL_NO_ERROR;
    }

    if (mglRenderSparseTextureMapTiles(owner->sparse_heap, tex_handle,
                                       ops, op_count) != 0) {
        fprintf(stderr,
                "MGL ERROR: sparse tile map failed tex=%u ops=%u heap=%p\n",
                (unsigned)owner->name, (unsigned)op_count, owner->sparse_heap);
        for (uint32_t i = 0u; i < op_count; i++) {
            if (ops[i].heap_offset < owner->sparse_heap_used_cap) {
                owner->sparse_heap_used[ops[i].heap_offset] = 0;
            }
        }
        mglSparseHeapTrimNextTile(owner);
        free(ops);
        return GL_INVALID_OPERATION;
    }

    const GLuint prev_range_count = owner->sparse_heap_range_count;
    for (uint32_t i = 0u; i < op_count; i++) {
        const MGLSparseMapTileOp op = ops[i];
        const GLint rx = (GLint)(op.tile_x * tile_x);
        const GLint ry = (GLint)(op.tile_y * tile_y);
        const GLint rz = is_3d ? (GLint)(op.tile_z * tile_z) : (GLint)op.slice;
        const GLint rd = is_3d ? (GLint)tile_z : 1;
        if (!mglSparseHeapAppendRange(owner, (GLint)op.level, rx, ry, rz,
                                      (GLint)tile_x, (GLint)tile_y, rd,
                                      op.heap_offset, 1u)) {
            owner->sparse_heap_range_count = prev_range_count;
            MGLSparseUnmapRegion *unmaps =
                (MGLSparseUnmapRegion *)malloc((size_t)op_count * sizeof(*unmaps));
            if (unmaps) {
                for (uint32_t j = 0u; j < op_count; j++) {
                    const MGLSparseMapTileOp uop = ops[j];
                    unmaps[j] = (MGLSparseUnmapRegion){
                        uop.tile_x * tile_x,
                        uop.tile_y * tile_y,
                        is_3d ? (uop.tile_z * tile_z) : uop.slice,
                        tile_x, tile_y, is_3d ? tile_z : 1u,
                        uop.level
                    };
                }
                (void)mglRenderSparseTextureUnmapRegions(
                    owner->sparse_heap, tex_handle, unmaps, op_count);
                free(unmaps);
            }
            for (uint32_t j = 0u; j < op_count; j++) {
                if (ops[j].heap_offset < owner->sparse_heap_used_cap) {
                    owner->sparse_heap_used[ops[j].heap_offset] = 0;
                }
            }
            mglSparseHeapTrimNextTile(owner);
            free(ops);
            return GL_OUT_OF_MEMORY;
        }
    }

    free(ops);
    return GL_NO_ERROR;
}

/* Reclaim and GPU-unmap every tracked Metal tile that no longer intersects any
 * committed box in tex->sparse_commits.  Tiles that still share committed
 * texels (e.g. another Z slice inside a 3D tile) stay mapped. */
static int mglSparseReclaimAndUnmapUnusedTiles(Texture *tex, void *tex_handle)
{
    if (!tex) return 0;
    if (tex->sparse_heap_range_count == 0u) {
        if (tex->sparse_commit_count == 0u)
            mglSparseHeapResetTracking(tex);
        return 0;
    }

    MGLSparseUnmapRegion *unmaps = NULL;
    uint32_t unmap_count = 0u, unmap_cap = 0u;
    uint8_t *remove_flags = (uint8_t *)calloc(tex->sparse_heap_range_count, 1u);
    if (!remove_flags) return -1;

    for (GLuint i = 0u; i < tex->sparse_heap_range_count; i++) {
        const MGLSparseHeapRange r = tex->sparse_heap_ranges[i];
        if (mglSparsePageIntersectsCommit(tex, r.level, r.x, r.y, r.z,
                                          r.w, r.h, r.d)) {
            continue;
        }
        remove_flags[i] = 1u;
        if (tex_handle && tex->sparse_heap) {
            if (unmap_count == unmap_cap) {
                const uint32_t ncap = unmap_cap ? unmap_cap * 2u : 64u;
                MGLSparseUnmapRegion *grown = (MGLSparseUnmapRegion *)realloc(
                    unmaps, (size_t)ncap * sizeof(*grown));
                if (!grown) {
                    free(unmaps);
                    free(remove_flags);
                    return -1;
                }
                unmaps = grown;
                unmap_cap = ncap;
            }
            unmaps[unmap_count++] = (MGLSparseUnmapRegion){
                (uint32_t)r.x, (uint32_t)r.y, (uint32_t)r.z,
                (uint32_t)r.w, (uint32_t)r.h, (uint32_t)r.d,
                (uint32_t)r.level
            };
        }
    }

    /* Execute GPU unmap BEFORE mutating CPU range/used tracking so a GPU
     * unmap failure leaves physical heap ownership intact without aliasing. */
    if (unmap_count > 0u && tex_handle && tex->sparse_heap) {
        const int rc = mglRenderSparseTextureUnmapRegions(
            tex->sparse_heap, tex_handle, unmaps, unmap_count);
        if (rc != 0) {
            free(unmaps);
            free(remove_flags);
            return rc;
        }
    }

    GLuint write_idx = 0u;
    for (GLuint i = 0u; i < tex->sparse_heap_range_count; i++) {
        const MGLSparseHeapRange r = tex->sparse_heap_ranges[i];
        if (!remove_flags[i]) {
            tex->sparse_heap_ranges[write_idx++] = r;
            continue;
        }
        if (tex->sparse_heap_used &&
            r.heap_offset <= tex->sparse_heap_used_cap &&
            r.tile_count <= tex->sparse_heap_used_cap - r.heap_offset) {
            memset(tex->sparse_heap_used + r.heap_offset, 0,
                   (size_t)r.tile_count);
        }
    }
    tex->sparse_heap_range_count = write_idx;
    if (tex->sparse_commit_count == 0u) {
        mglSparseHeapResetTracking(tex);
    } else {
        mglSparseHeapTrimNextTile(tex);
    }

    free(unmaps);
    free(remove_flags);
    return 0;
}

/* ARB_sparse_texture: commit or decommit pages of a sparse texture.  GL states
 * the region in texels and requires page alignment; the renderer converts to the
 * tile-space region Metal takes. */
void mglCommitSparsePages(GLMContext ctx, Texture *tex, GLint level,
                                 GLint xoffset, GLint yoffset, GLint zoffset,
                                 GLsizei width, GLsizei height, GLsizei depth,
                                 GLboolean commit)
{
    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    Texture *owner = tex->view_root ? tex->view_root : tex;
    ERROR_CHECK_RETURN(tex->params.sparse || owner->params.sparse, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->immutable_storage && owner->immutable_storage, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(owner->sparse_heap != NULL, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN((GLuint)level < tex->num_levels, GL_INVALID_OPERATION);
    if (tex->view_root) {
        ERROR_CHECK_RETURN((GLuint)level < tex->view_num_levels, GL_INVALID_OPERATION);
    }

    const GLint page_x = tex->sparse_page_x > 0 ? tex->sparse_page_x : owner->sparse_page_x;
    const GLint page_y = tex->sparse_page_y > 0 ? tex->sparse_page_y : owner->sparse_page_y;

    /* Page granularity is GL_VIRTUAL_PAGE_SIZE_{X,Y}, Z = 1.
     * Offsets must be page-aligned (INVALID_VALUE).  Sizes must be page
     * multiples unless they end exactly on the level edge, and the region
     * must lie inside the level (INVALID_OPERATION).  A cube map is a
     * six-layer array for commitment. */
    ERROR_CHECK_RETURN(page_x > 0 && page_y > 0, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN((xoffset % page_x) == 0 &&
                       (yoffset % page_y) == 0, GL_INVALID_VALUE);

    /* Normalize depth == 0 so CPU commit tracking and GPU mapping never desync:
     * 2D multisample allows depth == 0 as its single layer; other targets treat
     * a zero-depth region as a valid no-op after bounds validation. */
    const GLsizei effective_depth =
        (depth == 0 && tex->target == GL_TEXTURE_2D_MULTISAMPLE) ? 1 : depth;

    {
        GLuint level_w = tex->width;
        GLuint level_h = tex->height;
        GLuint level_d = tex->depth ? tex->depth : 1u;
        GLuint z_extent;
        TextureLevel *lvl = NULL;

        if (tex->faces[0].levels && (GLuint)level < tex->num_levels)
            lvl = &tex->faces[0].levels[level];
        if (lvl && lvl->width)
            level_w = lvl->width;
        if (lvl && lvl->height)
            level_h = lvl->height;
        if (lvl && lvl->depth)
            level_d = lvl->depth;

        if (tex->target == GL_TEXTURE_CUBE_MAP)
            z_extent = 6u;
        else if (tex->target == GL_TEXTURE_3D ||
                 tex->target == GL_TEXTURE_2D_ARRAY ||
                 tex->target == GL_TEXTURE_CUBE_MAP_ARRAY ||
                 tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY)
            z_extent = level_d ? level_d : 1u;
        else
            z_extent = 1u;

        if (((GLuint)width % (GLuint)page_x) != 0u &&
            (GLuint)xoffset + (GLuint)width != level_w) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
        if (((GLuint)height % (GLuint)page_y) != 0u &&
            (GLuint)yoffset + (GLuint)height != level_h) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
        /* Page Z is 1, so depth is always a multiple. */
        if ((uint64_t)xoffset + (uint64_t)width > (uint64_t)level_w ||
            (uint64_t)yoffset + (uint64_t)height > (uint64_t)level_h ||
            (uint64_t)zoffset + (uint64_t)effective_depth > (uint64_t)z_extent) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
    }

    if (effective_depth <= 0) {
        return;
    }

    const GLint owner_level = level + (GLint)tex->view_min_level;
    const GLint owner_zoffset = zoffset + (GLint)tex->view_min_layer;
    ERROR_CHECK_RETURN(owner_level >= 0 && (GLuint)owner_level < owner->num_levels,
                       GL_INVALID_OPERATION);

    uint32_t sparse_tile_x = 0u, sparse_tile_y = 0u, sparse_tile_z = 1u;
    if (mglRenderSparseTextureGetTileSize(mglRenderTextureHandle(owner),
                                          &sparse_tile_x,
                                          &sparse_tile_y,
                                          &sparse_tile_z) != 0) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (sparse_tile_z == 0u) sparse_tile_z = 1u;

    void *tex_handle = mglRenderTextureHandle(owner);

    if (commit) {
        /* ARB_sparse_texture: committing already-committed pages is a no-op
         * and must not overwrite existing GPU data or consume extra heap tiles.
         * Decompose against existing commits so only uncovered sub-boxes are
         * recorded, and deduplicate by Metal tile so shared tiles are mapped once. */
        MGLSparseCommit *uncovered = NULL;
        GLuint uncovered_count = 0u;
        if (!mglSparseCommitCollectUncovered(owner, owner_level,
                                             xoffset, yoffset, owner_zoffset,
                                             width, height, effective_depth,
                                             &uncovered, &uncovered_count)) {
            ERROR_RETURN(GL_OUT_OF_MEMORY);
            return;
        }
        if (uncovered_count == 0u) {
            free(uncovered);
            return;
        }

        const GLenum map_err = mglSparseMapBoxesDeduplicated(
            owner, tex_handle, uncovered, uncovered_count,
            sparse_tile_x, sparse_tile_y, sparse_tile_z);
        if (map_err != GL_NO_ERROR) {
            free(uncovered);
            ERROR_RETURN(map_err);
            return;
        }

        const GLuint saved_commit_count = owner->sparse_commit_count;
        for (GLuint idx = 0u; idx < uncovered_count; idx++) {
            const MGLSparseCommit u = uncovered[idx];
            if (!mglSparseCommitAppend(owner, owner_level,
                                       u.x, u.y, u.z, u.w, u.h, u.d)) {
                owner->sparse_commit_count = saved_commit_count;
                (void)mglSparseReclaimAndUnmapUnusedTiles(owner, tex_handle);
                free(uncovered);
                ERROR_RETURN(GL_OUT_OF_MEMORY);
                return;
            }
        }

        free(uncovered);
        mglFlushCommandBuffer(ctx);
        mglRendererFlush(ctx, true);
        mglSparseScrubTextureLevel(owner, owner_level, 0);
        return;
    }

    MGLSparseCommit *saved_commits = NULL;
    const GLuint saved_commit_count = owner->sparse_commit_count;
    if (saved_commit_count > 0u) {
        const size_t bytes = (size_t)saved_commit_count * sizeof(*saved_commits);
        saved_commits = malloc(bytes);
        if (!saved_commits) {
            ERROR_RETURN(GL_OUT_OF_MEMORY);
            return;
        }
        memcpy(saved_commits, owner->sparse_commits, bytes);
    }

    if (!mglSparseCommitSubtract(owner, owner_level, xoffset, yoffset, owner_zoffset,
                                 width, height, effective_depth)) {
        free(owner->sparse_commits);
        owner->sparse_commits = saved_commits;
        owner->sparse_commit_count = saved_commit_count;
        owner->sparse_commit_cap = saved_commit_count;
        ERROR_RETURN(GL_OUT_OF_MEMORY);
        return;
    }

    if (mglSparseReclaimAndUnmapUnusedTiles(owner, tex_handle) != 0) {
        fprintf(stderr,
                "MGL ERROR: sparse texture unmap failed tex=%u level=%d heap=%p\n",
                (unsigned)owner->name, (int)owner_level, owner->sparse_heap);
        free(owner->sparse_commits);
        owner->sparse_commits = saved_commits;
        owner->sparse_commit_count = saved_commit_count;
        owner->sparse_commit_cap = saved_commit_count;
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    free(saved_commits);
    /* Drain the renderer's CB so later compute imageStore / sample on
     * this texture cannot race the mapping update. */
    mglFlushCommandBuffer(ctx);
    mglRendererFlush(ctx, true);
    /* Unmap only — nothing written yet.  Clear+Unmap after stores. */
    mglSparseScrubTextureLevel(owner, owner_level, 0);
}

int mglSparseReplayCommitments(Texture *tex, void *texture)
{
    if (!tex || !tex->params.sparse) return 0;
    if (!tex->sparse_heap || !texture) return -1;
    uint32_t tile_x = 0u, tile_y = 0u, tile_z = 1u;
    if (mglRenderSparseTextureGetTileSize(texture, &tile_x, &tile_y,
                                          &tile_z) != 0 ||
        tile_x == 0u || tile_y == 0u) {
        return -1;
    }
    if (tile_z == 0u) tile_z = 1u;

    mglSparseHeapResetTracking(tex);
    if (tex->sparse_commit_count == 0u) return 0;
    const GLenum err = mglSparseMapBoxesDeduplicated(
        tex, texture, tex->sparse_commits, tex->sparse_commit_count,
        tile_x, tile_y, tile_z);
    if (err != GL_NO_ERROR) {
        fprintf(stderr,
                "MGL ERROR: sparse commitment replay failed tex=%u err=0x%x\n",
                (unsigned)tex->name, (unsigned)err);
        return -1;
    }
    return 0;
}

void mglSparseScrubTextureLevel(Texture *tex, GLint level, int clear)
{
    TextureLevel *lvl;
    GLint page_x, page_y, page_z;
    GLint width, height, depth;
    GLint x, y, z;
    MGLSparseUnmapRegion *regions = NULL;
    uint32_t region_count = 0u, region_cap = 0u;
    void *mtl;

    if (!tex || !tex->params.sparse || !tex->sparse_heap)
        return;
    if (level < 0 || (GLuint)level >= tex->num_levels || !tex->faces[0].levels)
        return;
    lvl = &tex->faces[0].levels[level];
    if (!lvl || lvl->width == 0)
        return;
    mtl = mglRenderTextureHandle(tex);
    if (!mtl)
        return;

    page_x = tex->sparse_page_x > 0 ? tex->sparse_page_x : 64;
    page_y = tex->sparse_page_y > 0 ? tex->sparse_page_y : 64;
    page_z = tex->sparse_page_z > 0 ? tex->sparse_page_z : 1;
    uint32_t tile_x = (uint32_t)page_x, tile_y = (uint32_t)page_y, tile_z = 1u;
    if (mglRenderSparseTextureGetTileSize(mtl, &tile_x, &tile_y, &tile_z) != 0 ||
        tile_x == 0u || tile_y == 0u) {
        tile_x = (uint32_t)page_x;
        tile_y = (uint32_t)page_y;
        tile_z = 1u;
    }
    if (tile_z == 0u) tile_z = 1u;
    const int is_3d = (tex->target == GL_TEXTURE_3D);

    width = (GLint)lvl->width;
    height = (GLint)MAX(lvl->height, 1u);
    if (tex->target == GL_TEXTURE_CUBE_MAP)
        depth = 6;
    else if (tex->target == GL_TEXTURE_2D_MULTISAMPLE)
        depth = 8; /* MGL_TEXTURE_MS_PLANE_STRIDE sample planes */
    else if (tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY)
        depth = (GLint)MAX(lvl->depth, 1u) * 8;
    else
        depth = (GLint)MAX(lvl->depth, 1u);

    if (clear) {
        for (z = 0; z < depth; z += page_z) {
            GLint pd = page_z;
            if (z + pd > depth) pd = depth - z;
            for (y = 0; y < height; y += page_y) {
                GLint ph = page_y;
                if (y + ph > height) ph = height - y;
                for (x = 0; x < width; x += page_x) {
                    GLint pw = page_x;
                    if (x + pw > width) pw = width - x;
                    if (mglSparsePageIntersectsCommit(tex, level, x, y, z, pw, ph, pd))
                        continue;
                    (void)mglRenderSparseTextureClearRegion(
                        mtl, (uint32_t)x, (uint32_t)y, (uint32_t)z,
                        (uint32_t)pw, (uint32_t)ph, (uint32_t)pd,
                        (uint32_t)level);
                }
            }
        }
    }

    /* Only unmap whole Metal tiles that contain zero committed texels, so a
     * partially-committed 3D or sub-tile Metal tile is never stripped. */
    const GLint step_x = (GLint)tile_x;
    const GLint step_y = (GLint)tile_y;
    const GLint step_z = is_3d ? (GLint)tile_z : 1;
    for (z = 0; z < depth; z += step_z) {
        GLint td = step_z;
        if (z + td > depth) td = depth - z;
        for (y = 0; y < height; y += step_y) {
            GLint th = step_y;
            if (y + th > height) th = height - y;
            for (x = 0; x < width; x += step_x) {
                GLint tw = step_x;
                if (x + tw > width) tw = width - x;
                if (mglSparsePageIntersectsCommit(tex, level, x, y, z, tw, th, td))
                    continue;
                if (region_count == region_cap) {
                    uint32_t ncap = region_cap ? region_cap * 2u : 64u;
                    MGLSparseUnmapRegion *nregs = (MGLSparseUnmapRegion *)realloc(
                        regions, (size_t)ncap * sizeof(*nregs));
                    if (!nregs) {
                        free(regions);
                        return;
                    }
                    regions = nregs;
                    region_cap = ncap;
                }
                regions[region_count].x = (uint32_t)x;
                regions[region_count].y = (uint32_t)y;
                regions[region_count].z = (uint32_t)z;
                regions[region_count].width = (uint32_t)tw;
                regions[region_count].height = (uint32_t)th;
                regions[region_count].depth = (uint32_t)td;
                regions[region_count].level = (uint32_t)level;
                region_count++;
            }
        }
    }
    if (region_count > 0u)
        (void)mglRenderSparseTextureUnmapRegions(tex->sparse_heap, mtl, regions,
                                                 region_count);
    free(regions);
}

void mglTexPageCommitmentARB(GLMContext ctx, GLenum target, GLint level,
                             GLint xoffset, GLint yoffset, GLint zoffset,
                             GLsizei width, GLsizei height, GLsizei depth,
                             GLboolean commit)
{
    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(xoffset >= 0 && yoffset >= 0 && zoffset >= 0, GL_INVALID_VALUE);
    /* depth may be 0 for targets whose minDepth is 0 (2D multisample).
     * A too-large width must still report INVALID_OPERATION, not VALUE. */
    ERROR_CHECK_RETURN(width > 0 && height > 0 && depth >= 0, GL_INVALID_VALUE);

    mglCommitSparsePages(ctx, getTex(ctx, 0, target), level, xoffset, yoffset,
                         zoffset, width, height, depth, commit);
}

void mglTexturePageCommitmentEXT(GLMContext ctx, GLuint texture, GLint level,
                                 GLint xoffset, GLint yoffset, GLint zoffset,
                                 GLsizei width, GLsizei height, GLsizei depth,
                                 GLboolean commit)
{
    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(xoffset >= 0 && yoffset >= 0 && zoffset >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width > 0 && height > 0 && depth >= 0, GL_INVALID_VALUE);

    mglCommitSparsePages(ctx, findTexture(ctx, texture), level, xoffset, yoffset,
                         zoffset, width, height, depth, commit);
}

void mglTextureStorage2D(GLMContext ctx, GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height)
{
    Texture *tex;
    GLboolean is_array = GL_FALSE;
    GLuint faces = 1u;

    if (!mglTexStorageInternalFormatValid(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);
    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    switch (tex->target) {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_RECTANGLE:
            break;
        case GL_TEXTURE_CUBE_MAP:
            faces = 6u;
            break;
        case GL_TEXTURE_1D_ARRAY:
            is_array = GL_TRUE;
            ERROR_CHECK_RETURN(checkMaxLevels(levels, width, 1, 1), GL_INVALID_OPERATION);
            break;
        default:
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
    }
    if (tex->target != GL_TEXTURE_1D_ARRAY) {
        if (tex->target == GL_TEXTURE_RECTANGLE) {
            ERROR_CHECK_RETURN(levels == 1, GL_INVALID_OPERATION);
        } else {
            ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, 1), GL_INVALID_OPERATION);
        }
    }
    ERROR_CHECK_RETURN(!tex->immutable_storage, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    texStorage(ctx, tex, faces, levels, is_array, internalformat, width, height, 1, false);
}

void mglTextureStorage2DMultisample(GLMContext ctx, GLuint texture, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLboolean fixedsamplelocations)
{
    Texture *tex;

    if (!mglTexStorageInternalFormatValid(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (samples < 1 || width <= 0 || height <= 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if ((GLuint)width > (ctx->state.var).max_texture_size ||
        (GLuint)height > (ctx->state.var).max_texture_size) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    /* DSA TextureStorage*Multisample: samples > MAX_SAMPLES is an
     * INVALID_OPERATION error; the shared helper serves the legacy entries. */
    {
        GLenum sample_err = mglMultisampleCountValidationError(ctx, samples);
        if (sample_err != GL_NO_ERROR) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
    }

    tex = getTex(ctx, texture, 0);
    if (!tex || tex->target != GL_TEXTURE_2D_MULTISAMPLE) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (tex->immutable_storage) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (!checkInternalFormatForMetal(ctx, internalformat)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    (void)mglTextureStorageMultisampleMetadata(ctx, tex, GL_TEXTURE_2D_MULTISAMPLE, samples, internalformat, width, height, 1, fixedsamplelocations, GL_FALSE);
}

void mglTexStorage3D(GLMContext ctx, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth)
{
    Texture *tex;
    GLboolean is_array;
    GLboolean proxy;

    is_array = false;
    proxy = false;

    switch(target)
    {
        case GL_TEXTURE_3D:
            break;

        case GL_PROXY_TEXTURE_3D:
            proxy = true;
            break;

        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            is_array = true;
            break;

        case GL_PROXY_TEXTURE_2D_ARRAY:
        case GL_PROXY_TEXTURE_CUBE_MAP_ARRAY: // keep proxy case explicit (no duplicate GL_TEXTURE_CUBE_MAP_ARRAY here)
            is_array = true;
            proxy = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(mglTexStorageInternalFormatValid(internalformat), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(depth > 0, GL_INVALID_VALUE);
    if (target == GL_TEXTURE_3D || target == GL_PROXY_TEXTURE_3D) {
        ERROR_CHECK_RETURN(!mglInternalFormatIsRGTC(internalformat), GL_INVALID_OPERATION);
    }
    if (target == GL_TEXTURE_CUBE_MAP_ARRAY ||
        target == GL_PROXY_TEXTURE_CUBE_MAP_ARRAY) {
        ERROR_CHECK_RETURN(width == height, GL_INVALID_VALUE);
        ERROR_CHECK_RETURN((depth % 6) == 0, GL_INVALID_VALUE);
    }

    if (target == GL_TEXTURE_2D_ARRAY ||
        target == GL_TEXTURE_CUBE_MAP_ARRAY ||
        target == GL_PROXY_TEXTURE_2D_ARRAY ||
        target == GL_PROXY_TEXTURE_CUBE_MAP_ARRAY) {
        ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, 1), GL_INVALID_OPERATION);
    } else {
        ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, depth), GL_INVALID_OPERATION);
    }

    if (proxy)
    {
        mglHandleProxyTexImageQuery(ctx, target, 0, internalformat, width, height, depth, 0);
        return;
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(!tex->immutable_storage, GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels, is_array, internalformat, width, height, depth, proxy);
}

void mglTextureStorage3D(GLMContext ctx, GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth)
{
    Texture *tex;
    GLboolean is_array = GL_FALSE;

    if (!mglTexStorageInternalFormatValid(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(depth > 0, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);
    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    switch (tex->target) {
        case GL_TEXTURE_3D:
            ERROR_CHECK_RETURN(!mglInternalFormatIsRGTC(internalformat), GL_INVALID_OPERATION);
            ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, depth), GL_INVALID_OPERATION);
            break;
        case GL_TEXTURE_2D_ARRAY:
            is_array = GL_TRUE;
            ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, 1), GL_INVALID_OPERATION);
            break;
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            is_array = GL_TRUE;
            ERROR_CHECK_RETURN(width == height, GL_INVALID_VALUE);
            ERROR_CHECK_RETURN((depth % 6) == 0, GL_INVALID_VALUE);
            ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, 1), GL_INVALID_OPERATION);
            break;
        default:
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
    }
    ERROR_CHECK_RETURN(!tex->immutable_storage, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels, is_array, internalformat, width, height, depth, false);
}

void mglTextureStorage3DMultisample(GLMContext ctx, GLuint texture, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations)
{
    Texture *tex;

    if (!mglTexStorageInternalFormatValid(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (samples < 1 || width <= 0 || height <= 0 || depth <= 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if ((GLuint)width > (ctx->state.var).max_texture_size ||
        (GLuint)height > (ctx->state.var).max_texture_size ||
        (GLuint)depth > (ctx->state.var).max_array_texture_layers) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    {
        GLenum sample_err = mglMultisampleCountValidationError(ctx, samples);
        if (sample_err != GL_NO_ERROR) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
    }

    tex = getTex(ctx, texture, 0);
    if (!tex || tex->target != GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (tex->immutable_storage) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (!checkInternalFormatForMetal(ctx, internalformat)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    mglTextureStorageMultisampleMetadata(ctx, tex, GL_TEXTURE_2D_MULTISAMPLE_ARRAY, samples, internalformat, width, height, depth, fixedsamplelocations, GL_FALSE);
}


void mglFlushPendingTexSliceClear(GLMContext ctx)
{
    if (!ctx || !ctx->pending_tex_clear.active) {
        return;
    }
    Texture *tex = ctx->pending_tex_clear.tex;
    const uint32_t level = ctx->pending_tex_clear.level;
    const uint32_t slice_start = ctx->pending_tex_clear.slice_start;
    const uint32_t slice_count = ctx->pending_tex_clear.slice_count;
    const int is_3d = ctx->pending_tex_clear.is_3d;
    const int is_depth = ctx->pending_tex_clear.is_depth;
    const int is_stencil = ctx->pending_tex_clear.is_stencil;
    const double cr = ctx->pending_tex_clear.cr;
    const double cg = ctx->pending_tex_clear.cg;
    const double cb = ctx->pending_tex_clear.cb;
    const double ca = ctx->pending_tex_clear.ca;
    const double cdepth = ctx->pending_tex_clear.cdepth;
    const uint32_t cstencil = ctx->pending_tex_clear.cstencil;
    ctx->pending_tex_clear.active = 0u;
    ctx->pending_tex_clear.tex = NULL;
    if (!tex || slice_count == 0u) {
        return;
    }
    mglFlushCommandBuffer(ctx);
    if (mglRendererClearTextureSlicesGPU(
            ctx, tex, level, slice_start, slice_count,
            is_3d, is_depth, is_stencil, cr, cg, cb, ca, cdepth, cstencil)) {
        if (tex->target == GL_TEXTURE_CUBE_MAP) {
            for (uint32_t f = slice_start; f < slice_start + slice_count && f < 6u; ++f) {
                if (tex->faces[f].levels && level < tex->num_levels) {
                    tex->faces[f].levels[level].metal_data_authoritative = GL_TRUE;
                }
            }
        } else if (tex->faces[0].levels && level < tex->num_levels) {
            tex->faces[0].levels[level].metal_data_authoritative = GL_TRUE;
        }
    }
}

#pragma mark clear tex image
static bool mglTryClearTexSubImageGPU(GLMContext ctx, Texture *tex,
                                      TextureLevel *lvl, GLint level,
                                      GLint xoffset, GLint yoffset,
                                      GLint zoffset, GLsizei width,
                                      GLsizei height, GLsizei depth,
                                      GLenum format, GLenum type,
                                      const void *data,
                                      bool *out_error_emitted)
{
    if (out_error_emitted) *out_error_emitted = false;
    if (ctx->sync_strict ||
        tex->params.sparse ||
        (tex->dirty_bits & DIRTY_TEXTURE_DATA) ||
        tex->params.swizzled ||
        xoffset != 0 || yoffset != 0 ||
        (GLuint)width != lvl->width || (GLuint)height != lvl->height) {
        return false;
    }
    if (tex->target != GL_TEXTURE_2D &&
        tex->target != GL_TEXTURE_2D_ARRAY &&
        tex->target != GL_TEXTURE_CUBE_MAP &&
        tex->target != GL_TEXTURE_CUBE_MAP_ARRAY &&
        tex->target != GL_TEXTURE_3D) {
        return false;
    }

    int is_3d = (tex->target == GL_TEXTURE_3D) ? 1 : 0;
    uint32_t slice_start = 0u;
    uint32_t slice_count = 0u;
    if (tex->target == GL_TEXTURE_CUBE_MAP) {
        if (zoffset < 0 || zoffset + depth > 6) {
            ERROR_RETURN(GL_INVALID_VALUE);
            if (out_error_emitted) *out_error_emitted = true;
            return false;
        }
        for (GLint f = zoffset; f < zoffset + depth; f++) {
            if (!tex->faces[f].levels || !tex->faces[f].levels[level].complete) {
                ERROR_RETURN(GL_INVALID_OPERATION);
                if (out_error_emitted) *out_error_emitted = true;
                return false;
            }
        }
        slice_start = (uint32_t)zoffset;
        slice_count = (uint32_t)depth;
    } else if (tex->target == GL_TEXTURE_2D) {
        if (zoffset != 0 || depth != 1) {
            return false;
        }
        slice_start = 0u;
        slice_count = 1u;
    } else {
        if (zoffset < 0 || (GLuint)zoffset > lvl->depth ||
            (GLuint)depth > lvl->depth - (GLuint)zoffset) {
            return false;
        }
        slice_start = (uint32_t)zoffset;
        slice_count = (uint32_t)depth;
    }

    bool is_srgb =
        tex->internalformat == GL_SRGB ||
        tex->internalformat == GL_SRGB8 ||
        tex->internalformat == GL_SRGB_ALPHA ||
        tex->internalformat == GL_SRGB8_ALPHA8;
    bool is_rgb_emulated =
        tex->internalformat == GL_RGB ||
        tex->internalformat == GL_RGB8 ||
        tex->internalformat == GL_RGB8_SNORM ||
        tex->internalformat == GL_RGB16 ||
        tex->internalformat == GL_RGB16_SNORM ||
        tex->internalformat == GL_RGB16F ||
        tex->internalformat == GL_RGB32F ||
        tex->internalformat == GL_RGB8I ||
        tex->internalformat == GL_RGB8UI ||
        tex->internalformat == GL_RGB16I ||
        tex->internalformat == GL_RGB16UI ||
        tex->internalformat == GL_RGB32I ||
        tex->internalformat == GL_RGB32UI;
    if ((is_srgb && data != NULL) || is_rgb_emulated) {
        return false;
    }

    bool can_gpu_clear = false;
    int is_depth = 0;
    int is_stencil = 0;
    double cr = 0.0, cg = 0.0, cb = 0.0, ca = 0.0;
    double cdepth = 0.0;
    uint32_t cstencil = 0u;

    if (format == GL_DEPTH_COMPONENT) {
        is_depth = 1;
        if (data == NULL) {
            cdepth = 0.0;
            can_gpu_clear = true;
        } else if (type == GL_FLOAT) {
            float d = 0.0f;
            memcpy(&d, data, sizeof(d));
            cdepth = (double)d;
            if (cdepth < 0.0) cdepth = 0.0;
            if (cdepth > 1.0) cdepth = 1.0;
            can_gpu_clear = true;
        } else if (type == GL_UNSIGNED_INT) {
            uint32_t d = 0u;
            memcpy(&d, data, sizeof(d));
            cdepth = (double)d / 4294967295.0;
            can_gpu_clear = true;
        } else if (type == GL_UNSIGNED_SHORT) {
            uint16_t d = 0u;
            memcpy(&d, data, sizeof(d));
            cdepth = (double)d / 65535.0;
            can_gpu_clear = true;
        }
    } else if (format == GL_STENCIL_INDEX) {
        is_stencil = 1;
        if (data == NULL) {
            cstencil = 0u;
            can_gpu_clear = true;
        } else if (type == GL_UNSIGNED_BYTE) {
            cstencil = (uint32_t)(*(const uint8_t *)data);
            can_gpu_clear = true;
        } else if (type == GL_UNSIGNED_INT) {
            uint32_t s = 0u;
            memcpy(&s, data, sizeof(s));
            cstencil = s & 0xffu;
            can_gpu_clear = true;
        }
    } else if (format == GL_DEPTH_STENCIL) {
        is_depth = 1;
        is_stencil = 1;
        if (data == NULL) {
            cdepth = 0.0;
            cstencil = 0u;
            can_gpu_clear = true;
        } else if (type == GL_UNSIGNED_INT_24_8) {
            uint32_t packed = 0u;
            memcpy(&packed, data, sizeof(packed));
            cdepth = (double)(packed >> 8) / 16777215.0;
            cstencil = packed & 0xffu;
            can_gpu_clear = true;
        } else if (type == GL_FLOAT_32_UNSIGNED_INT_24_8_REV) {
            float d = 0.0f;
            uint32_t s = 0u;
            memcpy(&d, data, sizeof(d));
            memcpy(&s, (const uint8_t *)data + 4, sizeof(s));
            cdepth = (double)d;
            if (cdepth < 0.0) cdepth = 0.0;
            if (cdepth > 1.0) cdepth = 1.0;
            cstencil = s & 0xffu;
            can_gpu_clear = true;
        }
    } else if (data == NULL) {
        can_gpu_clear = true;
    } else {
        int comps = 0;
        bool is_bgra = false;
        switch (format) {
            case GL_RED:
            case GL_RED_INTEGER:
                comps = 1;
                break;
            case GL_RG:
            case GL_RG_INTEGER:
                comps = 2;
                break;
            case GL_RGB:
            case GL_RGB_INTEGER:
                comps = 3;
                break;
            case GL_RGBA:
            case GL_RGBA_INTEGER:
                comps = 4;
                break;
            case GL_BGRA:
            case GL_BGRA_INTEGER:
                comps = 4;
                is_bgra = true;
                break;
            default:
                comps = 0;
                break;
        }
        if (comps > 0) {
            double vals[4] = {0.0, 0.0, 0.0, 1.0};
            bool decoded = true;
            const bool is_int_fmt =
                format == GL_RED_INTEGER || format == GL_RG_INTEGER ||
                format == GL_RGB_INTEGER || format == GL_RGBA_INTEGER ||
                format == GL_BGRA_INTEGER;
            for (int c = 0; c < comps; c++) {
                if (type == GL_FLOAT && !is_int_fmt) {
                    float v = 0.0f;
                    memcpy(&v, (const uint8_t *)data + (size_t)c * 4u, 4u);
                    vals[c] = (double)v;
                } else if (type == GL_UNSIGNED_BYTE) {
                    uint8_t v = ((const uint8_t *)data)[c];
                    vals[c] = is_int_fmt ? (double)v : ((double)v / 255.0);
                } else if (type == GL_BYTE) {
                    int8_t v = ((const int8_t *)data)[c];
                    vals[c] = is_int_fmt ? (double)v
                                         : fmax(-1.0, (double)v / 127.0);
                } else if (type == GL_UNSIGNED_SHORT) {
                    uint16_t v = 0u;
                    memcpy(&v, (const uint8_t *)data + (size_t)c * 2u, 2u);
                    vals[c] = is_int_fmt ? (double)v : ((double)v / 65535.0);
                } else if (type == GL_SHORT) {
                    int16_t v = 0;
                    memcpy(&v, (const uint8_t *)data + (size_t)c * 2u, 2u);
                    vals[c] = is_int_fmt ? (double)v
                                         : fmax(-1.0, (double)v / 32767.0);
                } else if (type == GL_UNSIGNED_INT) {
                    uint32_t v = 0u;
                    memcpy(&v, (const uint8_t *)data + (size_t)c * 4u, 4u);
                    vals[c] = is_int_fmt ? (double)v
                                         : ((double)v / 4294967295.0);
                } else if (type == GL_INT) {
                    int32_t v = 0;
                    memcpy(&v, (const uint8_t *)data + (size_t)c * 4u, 4u);
                    vals[c] = is_int_fmt ? (double)v
                                         : fmax(-1.0, (double)v / 2147483647.0);
                } else {
                    decoded = false;
                    break;
                }
            }
            if (decoded) {
                if (is_bgra) {
                    double t = vals[0];
                    vals[0] = vals[2];
                    vals[2] = t;
                }
                cr = vals[0];
                cg = vals[1];
                cb = vals[2];
                ca = vals[3];
                can_gpu_clear = true;
            }
        }
    }

    if (!can_gpu_clear) {
        if (ctx->pending_tex_clear.active) {
            mglFlushPendingTexSliceClear(ctx);
        }
        return false;
    }

    /* Coalesce consecutive full-slice clears on Cube/2DArray/CubeArray into a
     * single layered Metal render pass (e.g. 6 cubemap face clears -> 1 pass). */
    const bool can_coalesce_slices =
        !is_3d &&
        (tex->target == GL_TEXTURE_CUBE_MAP ||
         tex->target == GL_TEXTURE_2D_ARRAY ||
         tex->target == GL_TEXTURE_CUBE_MAP_ARRAY);
    if (can_coalesce_slices) {
        if (ctx->pending_tex_clear.active) {
            const bool same_params =
                ctx->pending_tex_clear.tex == tex &&
                ctx->pending_tex_clear.level == (uint32_t)level &&
                ctx->pending_tex_clear.is_3d == is_3d &&
                ctx->pending_tex_clear.is_depth == is_depth &&
                ctx->pending_tex_clear.is_stencil == is_stencil &&
                ctx->pending_tex_clear.cr == cr &&
                ctx->pending_tex_clear.cg == cg &&
                ctx->pending_tex_clear.cb == cb &&
                ctx->pending_tex_clear.ca == ca &&
                ctx->pending_tex_clear.cdepth == cdepth &&
                ctx->pending_tex_clear.cstencil == cstencil;
            if (same_params &&
                slice_start == ctx->pending_tex_clear.slice_start +
                                   ctx->pending_tex_clear.slice_count) {
                ctx->pending_tex_clear.slice_count += slice_count;
                return true;
            }
            if (same_params &&
                slice_start + slice_count == ctx->pending_tex_clear.slice_start) {
                ctx->pending_tex_clear.slice_start = slice_start;
                ctx->pending_tex_clear.slice_count += slice_count;
                return true;
            }
            mglFlushPendingTexSliceClear(ctx);
        }
        /* Only defer once the texture is GPU-authoritative and RT-capable;
         * the very first clear runs synchronously so CPU fallback still works. */
        if ((tex->is_render_target || is_depth || is_stencil) &&
            lvl->metal_data_authoritative) {
            ctx->pending_tex_clear.tex = tex;
            ctx->pending_tex_clear.level = (uint32_t)level;
            ctx->pending_tex_clear.slice_start = slice_start;
            ctx->pending_tex_clear.slice_count = slice_count;
            ctx->pending_tex_clear.is_3d = is_3d;
            ctx->pending_tex_clear.is_depth = is_depth;
            ctx->pending_tex_clear.is_stencil = is_stencil;
            ctx->pending_tex_clear.cr = cr;
            ctx->pending_tex_clear.cg = cg;
            ctx->pending_tex_clear.cb = cb;
            ctx->pending_tex_clear.ca = ca;
            ctx->pending_tex_clear.cdepth = cdepth;
            ctx->pending_tex_clear.cstencil = cstencil;
            ctx->pending_tex_clear.active = 1u;
            return true;
        }
    } else if (ctx->pending_tex_clear.active) {
        mglFlushPendingTexSliceClear(ctx);
    }

    /* Fast-path: when the texture already has a clean RT-capable Metal handle
     * (non-3D, non-MSAA, no views), push in-stream MGL_PKT_CLEAR packets so
     * glClearTexImage / glClearTexSubImage stays inside the active Command
     * Buffer with zero GPU pipeline drain or CB split. */
    if (!is_3d && ctx->fe_recorder &&
        !tex->view_root && tex->view_count == 0u && tex->samples <= 1u &&
        (tex->dirty_bits & (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_ACCESS)) == 0u &&
        (!ctx->pending_tex_clear.active)) {
        void *mtl = mglRenderTextureHandle(tex);
        const uint32_t rid = mtl ? mglRenderTextureResourceId(tex) : MGL_RESOURCE_ID_INVALID;
        MGLRenderTextureInfo tinfo = {0};
        if (mtl && rid != MGL_RESOURCE_ID_INVALID &&
            mglRenderGetTextureInfo(mtl, &tinfo) == 0 &&
            (tinfo.usage & (1ull << 2)) != 0ull &&
            tinfo.sample_count <= 1u &&
            (uint32_t)level < tinfo.mipmap_level_count) {
            MGLPayloadClear clr;
            memset(&clr, 0, sizeof(clr));
            clr.flags = MGL_CLEAR_FLAG_NO_DEFER;
            if (is_depth) {
                clr.clear_mask |= 0x0100u; /* GL_DEPTH_BUFFER_BIT */
                clr.depth = cdepth;
            }
            if (is_stencil) {
                clr.clear_mask |= 0x0400u; /* GL_STENCIL_BUFFER_BIT */
                clr.stencil = (int32_t)cstencil;
                clr.stencil_write_mask = 0xFFu;
            }
            if (!is_depth && !is_stencil) {
                clr.clear_mask |= 0x4000u; /* GL_COLOR_BUFFER_BIT */
                clr.color_buf_mask = 1u;
                clr.color_write_mask[0] = 0xFu;
                if (mglInternalFormatIsInteger(tex->internalformat)) {
                    if (mglInternalFormatIsUnsignedInteger(tex->internalformat)) {
                        clr.color_value_kind[0] = 2u;
                        clr.ucolor[0][0] = (uint32_t)cr;
                        clr.ucolor[0][1] = (uint32_t)cg;
                        clr.ucolor[0][2] = (uint32_t)cb;
                        clr.ucolor[0][3] = (uint32_t)ca;
                    } else {
                        clr.color_value_kind[0] = 1u;
                        clr.icolor[0][0] = (int32_t)cr;
                        clr.icolor[0][1] = (int32_t)cg;
                        clr.icolor[0][2] = (int32_t)cb;
                        clr.icolor[0][3] = (int32_t)ca;
                    }
                } else {
                    clr.color_value_kind[0] = 0u;
                    clr.color[0][0] = (float)cr;
                    clr.color[0][1] = (float)cg;
                    clr.color[0][2] = (float)cb;
                    clr.color[0][3] = (float)ca;
                }
            }
            bool pushed_all = true;
            for (uint32_t s = 0u; s < slice_count; ++s) {
                MGLBlockFramebuffer fb;
                memset(&fb, 0, sizeof(fb));
                fb.width = lvl->width;
                fb.height = MAX(lvl->height, 1u);
                fb.samples = 1u;
                fb.default_layers = 1u;
                const uint16_t cur_layer = (uint16_t)(slice_start + s);
                if (!is_depth && !is_stencil) {
                    fb.color_attachment_mask = 1u;
                    fb.draw_buffer_count = 1u;
                    fb.draw_buffers[0] = 0u;
                    fb.color[0].texture_id = (MGLResourceId)rid;
                    fb.color[0].level = (uint16_t)level;
                    fb.color[0].layer = cur_layer;
                    fb.color[0].gl_format = (uint32_t)tex->internalformat;
                }
                if (is_depth) {
                    fb.depth.texture_id = (MGLResourceId)rid;
                    fb.depth.level = (uint16_t)level;
                    fb.depth.layer = cur_layer;
                    fb.depth.gl_format = (uint32_t)tex->internalformat;
                }
                if (is_stencil) {
                    fb.stencil.texture_id = (MGLResourceId)rid;
                    fb.stencil.level = (uint16_t)level;
                    fb.stencil.layer = cur_layer;
                    fb.stencil.gl_format = (uint32_t)tex->internalformat;
                }
                if (mglRecPushClearFramebuffer(ctx->fe_recorder, &fb, &clr) != 0) {
                    pushed_all = false;
                    break;
                }
            }
            if (pushed_all) {
                tex->metal_data_authoritative = GL_TRUE;
                if (tex->target == GL_TEXTURE_CUBE_MAP) {
                    for (GLint f = zoffset; f < zoffset + depth; f++) {
                        tex->faces[f].levels[level].metal_data_authoritative = GL_TRUE;
                    }
                } else {
                    lvl->metal_data_authoritative = GL_TRUE;
                }
                mglTextureBumpWriteVersion(tex);
                return true;
            }
        }
    }

    mglFlushPendingDrawsBeforeTextureWrite(ctx, tex);
    mglFlushCommandBuffer(ctx);
    if (!mglRendererClearTextureSlicesGPU(
            ctx, tex, (uint32_t)level, slice_start, slice_count,
            is_3d, is_depth, is_stencil, cr, cg, cb, ca, cdepth,
            cstencil)) {
        return false;
    }
    if (ctx->platform_renderer_shell) {
        /* The clear is on the legacy command buffer. A later v2 draw
         * samples this texture, so the clear has to finish first. */
        mglRenderPassCommitEncodedCommandBuffer(ctx->platform_renderer_shell);
    }
    if (tex->target == GL_TEXTURE_CUBE_MAP) {
        for (GLint f = zoffset; f < zoffset + depth; f++) {
            tex->faces[f].levels[level].metal_data_authoritative = GL_TRUE;
        }
    } else {
        lvl->metal_data_authoritative = GL_TRUE;
    }
    return true;
}

void mglClearTexImage(GLMContext ctx, GLuint texture, GLint level, GLenum format, GLenum type, const void *data)
{
    if (texture == 0u) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    
    Texture *tex = getTex(ctx, texture, 0);
    if (!tex) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (level < 0 || level >= (GLint)tex->num_levels ||
        !tex->faces[0].levels ||
        !tex->faces[0].levels[level].complete) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (sizeForFormatType(format, type) == 0u) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    TextureLevel *lvl = &tex->faces[0].levels[level];
    if (mglTextureHasCompressedInternalFormat(tex)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    GLenum compatibility_error = mglClearTexFormatCompatibilityError(tex->internalformat, format);
    if (compatibility_error != GL_NO_ERROR) {
        ERROR_RETURN(compatibility_error);
        return;
    }
    ctx->tex_write_epoch++;

    /* MGL_SYNC_STRICT: force a full flush + commit + waitUntilCompleted for regression triage */
    if (ctx->sync_strict) {
        mglFlushPendingDrawsBeforeTextureWrite(ctx, tex);
        mglFlushCommandBuffer(ctx);
        mglRendererFlush(ctx, true);
    }

    GLsizei width = (GLsizei)lvl->width;
    GLsizei height = (GLsizei)MAX(lvl->height, 1u);
    GLsizei depth = (tex->target == GL_TEXTURE_CUBE_MAP)
        ? 6
        : (GLsizei)MAX(lvl->depth, 1u);
    {
        bool gpu_clear_err = false;
        if (mglTryClearTexSubImageGPU(ctx, tex, lvl, level, 0, 0, 0,
                                      width, height, depth, format, type,
                                      data, &gpu_clear_err) ||
            gpu_clear_err) {
            return;
        }
    }
    mglFlushPendingDrawsBeforeTextureWrite(ctx, tex);
    depth = (GLsizei)MAX(lvl->depth, 1u);
    if (mglClearTextureLevelCPU(lvl, tex->internalformat, 0, 0, 0, width, height, depth, format, type, data)) {
        if (tex->params.sparse) {
            mglSparseZeroUncommitted(tex, 0, level, 0, 0, 0, width, height, depth);
        }
        tex->dirty_bits |= DIRTY_TEXTURE_DATA;
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES | MGL_FE_DIRTY_FRAMEBUFFER);
        return;
    }
    
    // For now, use texSubImage to clear - fill with the clear data
    width = tex->width >> level;
    height = tex->height >> level;
    if (width < 1) width = 1;
    if (height < 1) height = 1;
    
    // If data is NULL, clear to zero
    if (data == NULL) {
        size_t pixel_size = sizeForFormatType(format, type);

        // CRITICAL SECURITY FIX: Prevent integer overflow in texture clear allocation
        if (width > SIZE_MAX / height / pixel_size) {
            fprintf(stderr, "MGL SECURITY ERROR: Texture clear allocation would overflow: %dx%dx%zu\n", width, height, pixel_size);
            mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
            return;
        }

        size_t size = width * height * pixel_size;
        void *clear_data = calloc(1, size);
        if (clear_data) {
            texSubImage(ctx, tex, 0, level, 0, 0, 0, width, height, 1, format, type, clear_data);
            free(clear_data);
        }
    } else {
        // Fill entire texture with the provided clear value
        size_t pixel_size = sizeForFormatType(format, type);

        // CRITICAL SECURITY FIX: Prevent integer overflow in texture fill allocation
        if (width > SIZE_MAX / height / pixel_size) {
            fprintf(stderr, "MGL SECURITY ERROR: Texture fill allocation would overflow: %dx%dx%zu\n", width, height, pixel_size);
            mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
            return;
        }

        size_t size = width * height * pixel_size;
        void *fill_data = malloc(size);
        if (fill_data) {
            // Replicate the clear value across the entire buffer
            for (size_t i = 0; i < width * height; i++) {
                memcpy((char*)fill_data + i * pixel_size, data, pixel_size);
            }
            texSubImage(ctx, tex, 0, level, 0, 0, 0, width, height, 1, format, type, fill_data);
            free(fill_data);
        }
    }
}

void mglClearTexSubImage(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const void *data)
{
    if (texture == 0u) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    
    Texture *tex = getTex(ctx, texture, 0);
    if (!tex) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (width < 0 || height < 0 || depth < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (level < 0 || level >= (GLint)tex->num_levels ||
        !tex->faces[0].levels ||
        !tex->faces[0].levels[level].complete) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (sizeForFormatType(format, type) == 0u) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    TextureLevel *lvl = &tex->faces[0].levels[level];
    if (mglTextureHasCompressedInternalFormat(tex)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    GLenum compatibility_error = mglClearTexFormatCompatibilityError(tex->internalformat, format);
    if (compatibility_error != GL_NO_ERROR) {
        ERROR_RETURN(compatibility_error);
        return;
    }
    ctx->tex_write_epoch++;

    if (width == 0 || height == 0 || depth == 0) {
        return;
    }

    /* MGL_SYNC_STRICT: force a full flush + commit + waitUntilCompleted for regression triage */
    if (ctx->sync_strict) {
        mglFlushPendingDrawsBeforeTextureWrite(ctx, tex);
        mglFlushCommandBuffer(ctx);
        mglRendererFlush(ctx, true);
    }

    {
        bool gpu_clear_err = false;
        if (mglTryClearTexSubImageGPU(ctx, tex, lvl, level, xoffset, yoffset,
                                      zoffset, width, height, depth, format,
                                      type, data, &gpu_clear_err) ||
            gpu_clear_err) {
            return;
        }
    }
    mglFlushPendingDrawsBeforeTextureWrite(ctx, tex);

    if (tex->target == GL_TEXTURE_CUBE_MAP) {
        if (zoffset < 0 || zoffset + depth > 6) {
            ERROR_RETURN(GL_INVALID_VALUE);
            return;
        }
        bool all_cpu = true;
        for (GLint f = zoffset; f < zoffset + depth; f++) {
            if (!tex->faces[f].levels || !tex->faces[f].levels[level].complete) {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
            if (!mglClearTextureLevelCPU(&tex->faces[f].levels[level],
                                         tex->internalformat, xoffset, yoffset,
                                         0, width, height, 1, format, type,
                                         data)) {
                all_cpu = false;
            }
        }
        if (all_cpu) {
            if (tex->params.sparse) {
                for (GLint f = zoffset; f < zoffset + depth; f++) {
                    mglSparseZeroUncommitted(tex, (GLuint)f, level,
                                             xoffset, yoffset, 0,
                                             width, height, 1);
                }
            }
            tex->dirty_bits |= DIRTY_TEXTURE_DATA;
            mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES | MGL_FE_DIRTY_FRAMEBUFFER);
            return;
        }
    } else if (mglClearTextureLevelCPU(lvl, tex->internalformat, xoffset, yoffset, zoffset, width, height, depth, format, type, data)) {
        if (tex->params.sparse) {
            mglSparseZeroUncommitted(tex, 0, level, xoffset, yoffset, zoffset,
                                     width, height, depth);
        }
        tex->dirty_bits |= DIRTY_TEXTURE_DATA;
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES | MGL_FE_DIRTY_FRAMEBUFFER);
        return;
    }

    size_t pixel_size = sizeForFormatType(format, type);
    const GLsizei upload_depth =
        (tex->target == GL_TEXTURE_CUBE_MAP) ? 1 : depth;

    // CRITICAL SECURITY FIX: Prevent integer overflow in texture subimage allocation
    if (width > SIZE_MAX / height / upload_depth / pixel_size) {
        fprintf(stderr, "MGL SECURITY ERROR: Texture subimage allocation would overflow: %dx%dx%dx%zu\n", width, height, upload_depth, pixel_size);
        mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return;
    }

    size_t size = (size_t)width * (size_t)height * (size_t)upload_depth * pixel_size;

    /* GL 4.6 §8.11: ClearTexSubImage reads from client memory, never from
     * GL_PIXEL_UNPACK_BUFFER, and ignores pixel unpack row/alignment state. */
    Buffer *saved_unpack_buf = (ctx->state.buffers[_PIXEL_UNPACK_BUFFER]);
    (ctx->state.buffers[_PIXEL_UNPACK_BUFFER]) = NULL;

    void *tmp_data = NULL;
    if (data == NULL) {
        tmp_data = calloc(1, size);
    } else {
        tmp_data = malloc(size);
        if (tmp_data) {
            const size_t n_px =
                (size_t)width * (size_t)height * (size_t)upload_depth;
            for (size_t i = 0; i < n_px; i++) {
                memcpy((char *)tmp_data + i * pixel_size, data, pixel_size);
            }
        }
    }
    if (tmp_data) {
        if (tex->target == GL_TEXTURE_CUBE_MAP) {
            for (GLint f = zoffset; f < zoffset + depth; f++) {
                texSubImage(ctx, tex, (GLuint)f, level, xoffset, yoffset, 0,
                            width, height, 1, format, type, tmp_data);
            }
        } else {
            texSubImage(ctx, tex, 0, level, xoffset, yoffset, zoffset,
                        width, height, depth, format, type, tmp_data);
        }
        free(tmp_data);
    }

    (ctx->state.buffers[_PIXEL_UNPACK_BUFFER]) = saved_unpack_buf;
}

#pragma mark compressed tex image


