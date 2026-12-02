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
#include "mgl_texture_debug.h"
#include "mgl_texture_transfer.h"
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
#include "mgl_render_api_v2.h"
#include "mgl_render_pass_sync_ops.h"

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


/* ARB_sparse_texture: commit or decommit pages of a sparse texture.  GL states
 * the region in texels and requires page alignment; the renderer converts to the
 * tile-space region Metal takes. */
void mglCommitSparsePages(GLMContext ctx, Texture *tex, GLint level,
                                 GLint xoffset, GLint yoffset, GLint zoffset,
                                 GLsizei width, GLsizei height, GLsizei depth,
                                 GLboolean commit)
{
    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->params.sparse, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->immutable_storage, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->sparse_heap != NULL, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN((GLuint)level < tex->num_levels, GL_INVALID_OPERATION);

    /* Page granularity is GL_VIRTUAL_PAGE_SIZE_{X,Y} = 64, Z = 1.
     * Offsets must be page-aligned (INVALID_VALUE).  Sizes must be page
     * multiples unless they end exactly on the level edge, and the region
     * must lie inside the level (INVALID_OPERATION).  A cube map is a
     * six-layer array for commitment. */
    ERROR_CHECK_RETURN(tex->sparse_page_x > 0 && tex->sparse_page_y > 0, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN((xoffset % tex->sparse_page_x) == 0 &&
                       (yoffset % tex->sparse_page_y) == 0, GL_INVALID_VALUE);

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

        if (((GLuint)width % (GLuint)tex->sparse_page_x) != 0u &&
            (GLuint)xoffset + (GLuint)width != level_w) {
            ERROR_RETURN(GL_INVALID_OPERATION);
        }
        if (((GLuint)height % (GLuint)tex->sparse_page_y) != 0u &&
            (GLuint)yoffset + (GLuint)height != level_h) {
            ERROR_RETURN(GL_INVALID_OPERATION);
        }
        /* Page Z is 1, so depth is always a multiple. */
        if ((uint64_t)xoffset + (uint64_t)width > (uint64_t)level_w ||
            (uint64_t)yoffset + (uint64_t)height > (uint64_t)level_h ||
            (uint64_t)zoffset + (uint64_t)depth > (uint64_t)z_extent) {
            ERROR_RETURN(GL_INVALID_OPERATION);
        }
    }

    uint32_t sparse_tile_x = 0u, sparse_tile_y = 0u;
    if (mglRenderSparseTextureGetTileSize(mglRenderTextureHandle(tex),
                                          &sparse_tile_x,
                                          &sparse_tile_y) != 0) {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    MGLSparseCommit *saved_commits = NULL;
    const GLuint saved_commit_count = tex->sparse_commit_count;
    const GLuint saved_commit_cap = tex->sparse_commit_cap;
    if (saved_commit_count > 0u) {
        const size_t bytes = (size_t)saved_commit_count * sizeof(*saved_commits);
        saved_commits = malloc(bytes);
        if (!saved_commits) {
            ERROR_RETURN(GL_OUT_OF_MEMORY);
        }
        memcpy(saved_commits, tex->sparse_commits, bytes);
    }

    {
        int host_ok;
        if (commit) {
            host_ok = mglSparseCommitAppend(tex, level, xoffset, yoffset, zoffset,
                                            width, height, depth);
        } else {
            host_ok = mglSparseCommitSubtract(tex, level, xoffset, yoffset, zoffset,
                                              width, height, depth);
        }
        if (!host_ok) {
            free(tex->sparse_commits);
            tex->sparse_commits = saved_commits;
            tex->sparse_commit_count = saved_commit_count;
            tex->sparse_commit_cap = saved_commit_cap;
            ERROR_RETURN(GL_OUT_OF_MEMORY);
        }
    }

    {
        /* Match the backend tile walk with the device's actual tile size:
         * ceil(w/tile_x)*ceil(h/tile_y) per slice (2D/array/cube) or *depth
         * (3D).  MS is emulated as a 2D array of sample planes (stride 8);
         * GL commitment applies to every sample, so expand depth to cover
         * those Metal slices. */
        const uint32_t ms_stride = 8u; /* MGL_TEXTURE_MS_PLANE_STRIDE */
        uint64_t tiles_x = ((uint64_t)width + sparse_tile_x - 1u) / sparse_tile_x;
        uint64_t tiles_y = ((uint64_t)height + sparse_tile_y - 1u) / sparse_tile_y;
        uint64_t slices;
        uint64_t heap_off = 0;
        uint32_t commit_z = (uint32_t)zoffset;
        uint32_t commit_d = (uint32_t)(depth > 0 ? depth : 1);
        if (tex->target == GL_TEXTURE_3D)
            slices = commit_d;
        else if (tex->target == GL_TEXTURE_2D_MULTISAMPLE) {
            commit_z = 0u;
            commit_d = ms_stride;
            slices = commit_d;
        } else if (tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
            commit_z = (uint32_t)zoffset * ms_stride;
            commit_d = (uint32_t)(depth > 0 ? depth : 1) * ms_stride;
            slices = commit_d;
        } else
            slices = commit_d;
        if (commit) {
            heap_off = tex->sparse_heap_next_tile;
        }
        const int map_result = mglRenderSparseTextureCommit(
            tex->sparse_heap, mglRenderTextureHandle(tex),
            (uint32_t)xoffset, (uint32_t)yoffset, commit_z,
            (uint32_t)width, (uint32_t)height, commit_d,
            (uint32_t)level, commit ? 1 : 0, heap_off);
        if (map_result != 0) {
            fprintf(stderr,
                    "MGL ERROR: sparse texture mapping failed tex=%u level=%d commit=%d result=%d heap=%p\n",
                    (unsigned)tex->name, (int)level, commit ? 1 : 0,
                    map_result, tex->sparse_heap);
            free(tex->sparse_commits);
            tex->sparse_commits = saved_commits;
            tex->sparse_commit_count = saved_commit_count;
            tex->sparse_commit_cap = saved_commit_cap;
            ERROR_RETURN(GL_INVALID_OPERATION);
        }
        free(saved_commits);
        if (commit) {
            tex->sparse_heap_next_tile += tiles_x * tiles_y * slices;
        }
        /* Drain the renderer's CB so later compute imageStore / sample on
         * this texture cannot race the mapping update. */
        mglFlushCommandBuffer(ctx);
        mglRendererFlush(ctx, true);
        /* Unmap only — nothing written yet.  Clear+Unmap after stores. */
        mglSparseScrubTextureLevel(tex, level, 0);
    }
}

int mglSparseReplayCommitments(Texture *tex, void *texture)
{
    if (!tex || !tex->params.sparse) return 0;
    if (!tex->sparse_heap || !texture) return -1;
    uint32_t tile_x = 0u, tile_y = 0u;
    if (mglRenderSparseTextureGetTileSize(texture, &tile_x, &tile_y) != 0 ||
        tile_x == 0u || tile_y == 0u) {
        return -1;
    }

    tex->sparse_heap_next_tile = 0u;
    for (GLuint i = 0u; i < tex->sparse_commit_count; i++) {
        const MGLSparseCommit *commit = &tex->sparse_commits[i];
        const uint32_t width = (uint32_t)commit->w;
        const uint32_t height = (uint32_t)commit->h;
        const uint32_t depth = (uint32_t)(commit->d > 0 ? commit->d : 1);
        const uint64_t tiles_x =
            ((uint64_t)width + tile_x - 1u) / tile_x;
        const uint64_t tiles_y =
            ((uint64_t)height + tile_y - 1u) / tile_y;
        const uint32_t ms_stride = 8u;
        uint64_t slices = depth;
        uint32_t commit_z = (uint32_t)commit->z;
        uint32_t commit_d = depth;
        if (tex->target == GL_TEXTURE_2D_MULTISAMPLE) {
            commit_z = 0u;
            commit_d = ms_stride;
            slices = commit_d;
        } else if (tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
            commit_z *= ms_stride;
            commit_d *= ms_stride;
            slices = commit_d;
        }
        const uint64_t heap_offset = tex->sparse_heap_next_tile;
        if (mglRenderSparseTextureCommit(
                tex->sparse_heap, texture,
                (uint32_t)commit->x, (uint32_t)commit->y, commit_z,
                width, height, commit_d, (uint32_t)commit->level, 1,
                heap_offset) != 0) {
            fprintf(stderr,
                    "MGL ERROR: sparse commitment replay failed tex=%u level=%d index=%u\n",
                    (unsigned)tex->name, commit->level, (unsigned)i);
            return -1;
        }
        tex->sparse_heap_next_tile += tiles_x * tiles_y * slices;
    }
    return 0;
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
        /* MS commitment is recorded in GL layer space; scrub walks Metal
         * sample-plane slices.  Map plane → layer for the Z test. */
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

    for (z = 0; z < depth; z += page_z) {
        GLint pd = page_z;
        if (z + pd > depth)
            pd = depth - z;
        for (y = 0; y < height; y += page_y) {
            GLint ph = page_y;
            if (y + ph > height)
                ph = height - y;
            for (x = 0; x < width; x += page_x) {
                GLint pw = page_x;
                if (x + pw > width)
                    pw = width - x;
                if (mglSparsePageIntersectsCommit(tex, level, x, y, z, pw, ph, pd))
                    continue;
                /* clear≠0 after imageStore/SubImage remaps; GPU-zero while
                 * mapped then Unmap.  Skip clear on commit-only scrub
                 * (unmapped pages — blit would fault). */
                if (clear)
                    (void)mglRenderSparseTextureClearRegion(
                        mtl, (uint32_t)x, (uint32_t)y, (uint32_t)z,
                        (uint32_t)pw, (uint32_t)ph, (uint32_t)pd,
                        (uint32_t)level);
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
                regions[region_count].width = (uint32_t)pw;
                regions[region_count].height = (uint32_t)ph;
                regions[region_count].depth = (uint32_t)pd;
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

    mglFlushCommandBuffer(ctx);
    if (!mglRendererClearTextureSlicesGPU(
            ctx, tex, (uint32_t)level, slice_start, slice_count,
            is_3d, is_depth, is_stencil, cr, cg, cb, ca, cdepth,
            cstencil)) {
        return false;
    }
    if (mglRenderV2OnlyEnabled() && ctx->platform_renderer_shell) {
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
    mglFlushPendingFBOClearsOnly(ctx, NULL);
    ctx->tex_write_epoch++;

    mglFlushPendingDrawsBeforeTextureWrite(ctx, tex);

    /* MGL_SYNC_STRICT: force a full flush + commit + waitUntilCompleted for regression triage */
    if (ctx->sync_strict) {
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
    depth = (GLsizei)MAX(lvl->depth, 1u);
    if (mglClearTextureLevelCPU(lvl, tex->internalformat, 0, 0, 0, width, height, depth, format, type, data)) {
        tex->dirty_bits |= DIRTY_TEXTURE_DATA;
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
    mglFlushPendingFBOClearsOnly(ctx, NULL);
    ctx->tex_write_epoch++;

    if (width == 0 || height == 0 || depth == 0) {
        return;
    }

    mglFlushPendingDrawsBeforeTextureWrite(ctx, tex);

    /* MGL_SYNC_STRICT: force a full flush + commit + waitUntilCompleted for regression triage */
    if (ctx->sync_strict) {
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
            tex->dirty_bits |= DIRTY_TEXTURE_DATA;
            return;
        }
    } else if (mglClearTextureLevelCPU(lvl, tex->internalformat, xoffset, yoffset, zoffset, width, height, depth, format, type, data)) {
        tex->dirty_bits |= DIRTY_TEXTURE_DATA;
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


