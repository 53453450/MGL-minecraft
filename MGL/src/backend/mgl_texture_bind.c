/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_texture_bind.c — -[MGLRenderer bindMTLTextureLocked:] moved out of
 * MGLRenderer+Binding.m (P0-1, log 100).
 *
 * The method was 339 lines of struct-field arithmetic with exactly four
 * Objective-C steps in it; those are ports now:
 *   -createMTLTextureFromGLTexture:      mglRendererCreateMTLTextureFromGLTexturePort
 *   -createFallbackMTLTexture:           mglRendererCreateFallbackMTLTexturePort
 *   -uploadFullCPUTextureDataIntoTexture:metal:reason:
 *                                        mglRendererUploadFullCPUTextureDataPort
 *   -uploadDirtyCPUTextureData:...       mglRendererUploadDirtyCPUTextureDataPort
 * Everything else (dirty bits, render-target usage/mip reconciliation, the GPU
 * preservation blit, the sampler cascade, the AGX fallback circuit breaker and
 * the MIP_DIAG state signature) reads C storage directly.
 *
 * Ownership notes, because ARC is not available here:
 *   - both creation ports return +1 (the shell bridges the method result), so
 *     the value stored in tex->mtl_data / tex->params.mtl_data owns exactly one
 *     reference and mglSafeReleaseMetalObj balances it;
 *   - the old texture kept alive across the preservation blit is a plain
 *     CFRetain / CFRelease pair, NOT mglSafeReleaseMetalObj: it was already
 *     counted when it was created, and counting a second release would skew
 *     mglMetalGetCreated/Released.
 */

#include <stddef.h>              /* size_t, for mgl_types_buffer.h (no stddef of its own) */
#include <stdio.h>

#include "glm_context.h"         /* GLMContext, before the type headers that need it */
#include "mgl_render_api_engine.h"
#include "mgl_render_pass_sync_ops.h"
#include "mgl_texture_upload_ops.h"
#include "mgl_texture_bind.h"
#include "mgl_texture_plan.h" /* MGL_TEXTURE_MS_PLANE_STRIDE */
#include "mgl_ports_batch_flush.h"
#include "mgl_renderer_state_areas.h"  /* state areas + creation/upload ports */
#include "mgl_render_api_pixel.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_pass_manager_ops.h" /* mglRendererEndRenderEncodingLocked */
#include "mgl_texture_compat.h"  /* sampled-copy release, swizzle predicate */
#include "mgl_texture_sampler.h" /* mglTextureCreateSamplerForTexParam */
#include "mgl_metal_ref.h"       /* mglSafeReleaseMetalObj */
#include "mgl_env_flags.h"
#include "mgl_trace_log.h"       /* mglTraceLog / kMGLDiagnosticStateLogs */

#include <CoreFoundation/CoreFoundation.h>  /* CFRetain / CFRelease for the aliases */
#include <time.h>                /* clock_gettime for the fallback circuit breaker */
#include "mgl_buffer_backend.h"
#include "mgl_texture_backend.h"

/* Wall clock in UNIX seconds: the C twin of [[NSDate date]
 * timeIntervalSince1970], which gates the fallback-texture circuit breaker. */
static double mglTextureBindNowSeconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

/* +1 default sampler, the twin of the file-local mglBindingCreateDefaultSampler
 * of MGLRenderer+Binding.m (and of mgl_texture_sampler.c's private helper). */
static void *mglTextureBindCreateDefaultSampler(void)
{
    void *sampler = NULL;
    if (mglRenderCreateDefaultSampler(&sampler) == 0 && sampler) {
        return sampler;
    }
    return NULL;
}

/* Temporary +1 alias of a Metal object that is already accounted for: no
 * MGLMetalKind create/release counters, unlike mglSafeReleaseMetalObj. */
static void *mglTextureBindRetainAlias(void *object)
{
    return object ? (void *)CFRetain((CFTypeRef)object) : NULL;
}

static void mglTextureBindReleaseAlias(void *object)
{
    if (object) {
        CFRelease((CFTypeRef)object);
    }
}

/* Minimum of the Metal level count and the populated GL level count, kept as an
 * explicit comparison (utils.h's MIN is unparenthesized, so `(GLuint)MIN(a, b)`
 * casts the comparison result rather than the chosen value). */
static uint32_t mglTextureBindUploadLevelCount(uint64_t metal_levels,
                                               uint32_t gl_levels)
{
    const uint64_t wanted = gl_levels ? (uint64_t)gl_levels : 1u;
    return (uint32_t)(metal_levels < wanted ? metal_levels : wanted);
}

extern uint32_t mtlPixelFormatForGLTex(Texture *tex);

/* Numeric IF values (avoid GL_* in this L3 TU — check_layering C2). */
enum {
    MGL_IF_BPTC_RGB_SFLOAT = 0x8E8Eu, /* GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT */
    MGL_IF_BPTC_RGB_UFLOAT = 0x8E8Fu  /* GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT */
};

static int mglInternalFormatIsBPTCFloat(GLenum internalformat)
{
    return internalformat == (GLenum)MGL_IF_BPTC_RGB_SFLOAT ||
           internalformat == (GLenum)MGL_IF_BPTC_RGB_UFLOAT;
}

/* Apple Metal newTextureView between BC6H_RGBFloat and BC6H_RGBUfloat does
 * not reliably reinterpret block bits the way GL TextureView requires.  Clone
 * the root's compressed CPU shadow into an independent Metal texture in the
 * view's format instead. */
static bool mglTextureBindBPTCFloatCloneStorage(void *renderer, Texture *tex,
                                                Texture *root)
{
    if (!renderer || !tex || !root) {
        return false;
    }
    if (!mglRendererBindMTLTexture(renderer, root) || !mglTextureMtl(root)) {
        return false;
    }

    TextureLevel *root_lvl =
        (root->faces[0].levels && root->num_levels > 0u)
            ? &root->faces[0].levels[0]
            : NULL;
    if (!root_lvl || !root_lvl->data || root_lvl->pitch == 0u ||
        root_lvl->data_size == 0u) {
        return false;
    }

    /* Already cloned into the view format? */
    if (mglTextureMtl(tex) && mglTextureViewParent(tex) == NULL) {
        MGLRenderTextureInfo info = {0};
        const uint32_t want = mtlPixelFormatForGLTex(tex);
        if (mglRenderGetTextureInfo(mglTextureMtl(tex), &info) == 0 &&
            info.pixel_format == want) {
            return true;
        }
    }

    /* Point the view's level-0 CPU shadow at the root so create-from-GL and
     * dirty upload see the compressed blocks under the view's IF. */
    if (!tex->faces[0].levels || tex->num_levels == 0u) {
        return false;
    }
    TextureLevel *view_lvl = &tex->faces[0].levels[0];
    view_lvl->width = root_lvl->width;
    view_lvl->height = root_lvl->height;
    view_lvl->depth = root_lvl->depth;
    view_lvl->pitch = root_lvl->pitch;
    view_lvl->data = root_lvl->data;
    view_lvl->data_size = root_lvl->data_size;
    view_lvl->complete = 1;
    view_lvl->has_initialized_data = 1;
    view_lvl->ever_written = 1;
    view_lvl->metal_data_authoritative = 0;
    tex->compressed_internalformat = (GLenum)tex->internalformat;
    mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA);

    mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(tex)->mtl_data);
    if (mglTextureViewParent(tex)) {
        mglTextureBindReleaseAlias(mglTextureViewParent(tex));
        mglTextureBackendEnsure(tex)->view_parent = NULL;
    }

    void *cloned = mglTextureCreateFromGLTexture(renderer, tex, NULL);
    if (!cloned) {
        view_lvl->data = 0;
        view_lvl->data_size = 0u;
        view_lvl->pitch = 0u;
        return false;
    }
    /* create-from-GL may skip compressed uploads; push the root blocks now. */
    const int uploaded = mglTextureUploadSliceViaBlit(
        renderer, cloned, tex->name, (GLenum)mglTextureTargetOf(tex),
        (const void *)(uintptr_t)root_lvl->data, root_lvl->pitch,
        root_lvl->data_size, root_lvl->width, root_lvl->height, 1u, 0u, 0u, 0);
    mglTextureBackendEnsure(tex)->mtl_data = cloned;
    mglTextureBackendSyncResource(tex);
    mglTextureClearDirtyBits(tex, DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA);
    tex->metal_data_authoritative = 1;
    view_lvl->metal_data_authoritative = 1;
    /* Drop the borrowed CPU pointer so the view does not free the root's
     * shadow on delete; GetTexImage still redirects via view_root. */
    view_lvl->data = 0;
    view_lvl->data_size = 0u;
    view_lvl->pitch = root_lvl->pitch;
    if (!uploaded) {
        fprintf(stderr,
                "MGL WARNING: BPTC float view %u clone upload failed "
                "(root=%u %ux%u pitch=%zu)\n",
                tex->name, root->name, root_lvl->width, root_lvl->height,
                root_lvl->pitch);
    }
    return true;
}

/* §8.18: a view never owns storage.  Its Metal texture is a view of the
 * owner's, rebuilt only when the owner's Metal texture is replaced. */
static bool mglTextureBindViewStorage(void *renderer, Texture *tex)
{
    Texture *root = tex->view_root;
    void *source = mglTextureViewParent(tex);
    if (!root->view_root_deleted) {
        if (!mglRendererBindMTLTexture(renderer, root) || !mglTextureMtl(root)) {
            return false;
        }
        /* BPTC float signed↔unsigned: clone instead of Metal format view. */
        if (mglInternalFormatIsBPTCFloat((GLenum)tex->internalformat) &&
            mglInternalFormatIsBPTCFloat((GLenum)root->internalformat) &&
            (GLenum)tex->internalformat != (GLenum)root->internalformat) {
            return mglTextureBindBPTCFloatCloneStorage(renderer, tex, root);
        }
        /* Any view may become an attachment, and a Metal view inherits its
         * parent's usage.  is_render_target is raised only for the
         * content-preserving rebuild: left set, a later upload would bump the
         * render-target write version and claim GPU content that no pass
         * wrote. */
        MGLRenderTextureInfo rootInfo = {0};
        if (!mglTextureIsRenderTarget(root) &&
            mglRenderGetTextureInfo(mglTextureMtl(root), &rootInfo) == 0 &&
            (rootInfo.usage & (1ull << 2)) == 0 &&
            mglRenderMetalCompressedBlockHeight(rootInfo.pixel_format) <= 1u) {
            mglTextureSetRenderTarget(root, true);
            const bool rebound = mglRendererBindMTLTexture(renderer, root);
            mglTextureSetRenderTarget(root, false);
            if (!rebound || !mglTextureMtl(root)) {
                return false;
            }
        }
        source = mglTextureMtl(root);
    }
    if (mglTextureMtl(tex) && source == mglTextureViewParent(tex)) {
        return true;
    }

    MGLRenderTextureInfo info = {0};
    MGLRenderTextureTargetPlan plan = {0};
    if (!source || mglRenderGetTextureInfo(source, &info) != 0 ||
        mglRenderTextureTargetPlan((uint32_t)mglTextureTargetOf(tex), (uint32_t)mglTextureSamplesOf(tex),
                                   &plan) != 0) {
        return false;
    }
    uint32_t pixelFormat = info.pixel_format;
    if (tex->internalformat != root->internalformat) {
        int converted = 0;
        pixelFormat = mglRenderAGXCompatiblePixelFormat(
            mtlPixelFormatForGLTex(tex), &converted);
    }
    /* MS GL targets are often backed as Texture2DArray sample planes. Metal
     * rejects viewing a 2DArray as Texture2DMultisample* — match the source. */
    uint32_t view_type = plan.texture_type;
    if ((view_type == MGLTextureType2DMultisample ||
         view_type == MGLTextureType2DMultisampleArray) &&
        info.texture_type != view_type) {
        view_type = info.texture_type;
    }
    /* GL view_{min,num}_layer count array layers.  Emulated MS storage packs
     * sample planes into Metal array slices with a fixed stride of 8 per GL
     * layer (non-array MS = one layer) — see mglRenderEmulateMSAsArray /
     * AIR texelFetch.  Expand the Metal slice range accordingly. */
    uint64_t slice_loc = tex->view_min_layer;
    uint64_t slice_len = tex->view_num_layers;
    const GLenum root_target = mglTextureTargetOf(root);
    const int root_ms =
        mglTextureTargetIsMultisample(root_target);
    const int view_ms =
        mglTextureTargetIsMultisample((uint32_t)mglTextureTargetOf(tex));
    if ((root_ms || view_ms) &&
        info.texture_type == MGLTextureType2DArray && slice_len > 0u) {
        const uint64_t stride = MGL_TEXTURE_MS_PLANE_STRIDE;
        if (mglTextureTargetIsMultisample(root_target)) {
            slice_loc = (uint64_t)tex->view_min_layer * stride;
            slice_len = (uint64_t)tex->view_num_layers * stride;
        }
        if (slice_loc >= info.array_length) {
            slice_loc = 0u;
            slice_len = 0u;
        } else if (slice_loc + slice_len > info.array_length) {
            slice_len = info.array_length - slice_loc;
        }
    }
    void *view = NULL;
    if (mglRenderCreateTextureViewRange(source, pixelFormat, view_type,
                                        tex->view_min_level, tex->view_num_levels,
                                        slice_loc, slice_len,
                                        0, 0u, 0u, 0u, 0u, &view) != 0) {
        fprintf(stderr,
                "MGL ERROR: TextureView %u: Metal view creation failed "
                "(format=%u type=%u levels=%u+%u layers=%u+%u "
                "metalSlices=%llu+%llu)\n",
                tex->name, pixelFormat, view_type, tex->view_min_level,
                tex->view_num_levels, tex->view_min_layer, tex->view_num_layers,
                (unsigned long long)slice_loc, (unsigned long long)slice_len);
        return false;
    }
    mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(tex)->mtl_data);
    mglTextureBackendEnsure(tex)->mtl_data = view;
    mglTextureBackendSyncResource(tex);
    if (source != mglTextureViewParent(tex)) {
        mglTextureBindReleaseAlias(mglTextureViewParent(tex));
        mglTextureBackendEnsure(tex)->view_parent =
            mglTextureBindRetainAlias(source);
    }
    return true;
}

static bool mglTextureSwizzleStorageFormatMismatch(Texture *tex,
                                                   uint32_t existingPixelFormat)
{
    if (!tex || existingPixelFormat == 0u || mglTextureIsRenderTarget(tex)) {
        return false;
    }
    const uint32_t baseFmt = mtlPixelFormatForGLTex(tex);
    if (baseFmt == 0u) {
        return false;
    }
    const uint32_t singleFmt =
        mglRenderSingleChannelSwizzleStoragePixelFormat((uint32_t)tex->internalformat);
    const uint32_t wantedSwzFmt = mglRenderResolveUploadSwizzlePixelFormat(
        baseFmt,
        mglTextureUploadNeedsSingleChannelSwizzle(tex) ? 1 : 0,
        singleFmt,
        mglTextureUploadNeedsIntegerMultiChannelSwizzleBake(tex) ? 1 : 0,
        mglRenderIntegerMultiChannelSwizzleStoragePixelFormat((uint32_t)tex->internalformat),
        mglTextureUploadNeedsStencilSwizzleBake(tex) ? 1 : 0,
        mglRenderStencilSwizzleStoragePixelFormat(),
        mglTextureUploadNeedsDepthStencilDepthSwizzleBake(tex) ? 1 : 0,
        singleFmt);
    if (wantedSwzFmt != baseFmt) {
        return existingPixelFormat != wantedSwzFmt;
    }
    if (existingPixelFormat != baseFmt &&
        ((singleFmt != 0u && existingPixelFormat == singleFmt) ||
         mglRenderTextureSwizzleUsesUploadBake(
             (uint32_t)tex->internalformat, 1, existingPixelFormat) != 0)) {
        return true;
    }
    return false;
}

static bool mglRendererBindMTLTextureImpl(void *renderer, Texture *tex,
                                         bool *out_contents_undefined)
{
    if (out_contents_undefined) {
        *out_contents_undefined = false;
    }
    if (!renderer || !tex) {
        return false;
    }

    /* Hot-path: stable Metal storage + sampler already match GL.  Skip for
     * TextureViews (view_root rebuild) and render targets (usage/mip
     * reconciliation still needs Metal queries). */
    const bool is_tbo_with_buf =
        mglRenderIsTextureBufferTarget(mglTextureTargetOf(tex)) &&
        tex->texture_buffer != NULL;
    bool tbo_backing_stale = false;
    if (is_tbo_with_buf) {
        void *src_mtl = mglTextureBackendEnsure(tex)->tbo_source_mtl;
        if (src_mtl != NULL) {
            tbo_backing_stale = (mglBufferMtl(tex->texture_buffer) != src_mtl);
        } else {
            tbo_backing_stale =
                (tex->texture_buffer->content_version !=
                 mglTextureBackendEnsure(tex)->tbo_source_version);
        }
    }
    if (!tex->view_root && !mglTextureIsRenderTarget(tex) && mglTextureMtl(tex) &&
        mglTextureSamplerState(tex) &&
        (mglTextureDirtyBits(tex) &
         (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_ACCESS |
          DIRTY_TEXTURE_PARAM)) == 0 &&
        !tbo_backing_stale &&
        !mglRenderTextureBufferNeedsDirty(
            mglRenderIsTextureBufferTarget(mglTextureTargetOf(tex)),
            tex->texture_buffer ? 1 : 0, mglTextureBufferDirtyBits(tex))) {
        return true;
    }

    if (tex->view_root) {
        if (!mglTextureBindViewStorage(renderer, tex)) {
            return false;
        }
        mglTextureClearDirtyBits(tex, (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA |
                             DIRTY_TEXTURE_ACCESS));
        if ((mglTextureDirtyBits(tex) & DIRTY_TEXTURE_PARAM) && mglTextureSamplerState(tex)) {
            mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(tex)->sampler_state);
        }
        if (!mglTextureSamplerState(tex)) {
            mglTextureBackendEnsure(tex)->sampler_state =
                mglTextureCreateSamplerForTexParam(&tex->params, mglTextureTargetOf(tex));
        }
        if (mglTextureSamplerState(tex)) {
            mglTextureClearDirtyBits(tex, DIRTY_TEXTURE_PARAM);
        }
        mglTextureBackendSyncResource(tex);
        return true;
    }

    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);

    if (is_tbo_with_buf) {
        if (mglTextureMtl(tex) &&
            (mglTextureDirtyBits(tex) & DIRTY_TEXTURE_LEVEL) == 0 &&
            mglTextureBackendEnsure(tex)->tbo_source_mtl != NULL) {
            if (mglRenderTextureBufferNeedsDirty(1, 1, mglTextureBufferDirtyBits(tex))) {
                (void)mglRendererProcessBuffer(renderer, tex->texture_buffer);
            }
            if (mglBufferMtl(tex->texture_buffer) ==
                mglTextureBackendEnsure(tex)->tbo_source_mtl) {
                mglTextureClearDirtyBits(tex, DIRTY_TEXTURE_DATA);
                mglTextureBackendEnsure(tex)->tbo_source_version =
                    tex->texture_buffer->content_version;
            } else {
                mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_LEVEL);
            }
        } else if (mglRenderTextureBufferNeedsDirty(1, 1, mglTextureBufferDirtyBits(tex)) ||
                   (mglTextureMtl(tex) &&
                    mglTextureBackendEnsure(tex)->tbo_source_mtl == NULL &&
                    tex->texture_buffer->content_version !=
                        mglTextureBackendEnsure(tex)->tbo_source_version)) {
            /* The in-place upload paths read texture levels, not the buffer
             * store; rebuild so the texel copy reflects the buffer (§8.9). */
            mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_LEVEL);
        }
    }

    if (mglTextureMtl(tex) &&
        mglRenderTextureNeedsArrayLengthCheck((uint32_t)mglTextureTargetOf(tex))) {
        MGLRenderTextureInfo existingInfo = {0};
        if (mglRenderGetTextureInfo(mglTextureMtl(tex), &existingInfo) == 0) {
            /* Metal cube-array arrayLength is cube count; GL depth is usually
             * face count (cubes * 6). Comparing raw depth forced a rebuild that
             * wiped imageStore results on the next bind. */
            uint64_t expectedLayers = mglRenderExpectedArrayLayers(
                mglTextureTargetOf(tex), mglTextureDepthOf(tex));
            if (existingInfo.array_length < expectedLayers ||
                existingInfo.width != (uint64_t)tex->width ||
                existingInfo.height != (uint64_t)tex->height) {
                mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA);
            }
        }
    }

    /* Reconcile swizzle-expanded storage format before usage/PFV checks so
     * enabling or clearing a baked single-channel/integer/DS swizzle rebuilds
     * cleanly with CPU data instead of issuing a cross-format GPU blit. */
    if (mglTextureMtl(tex) && !mglTextureIsRenderTarget(tex)) {
        MGLRenderTextureInfo swzInfo = {0};
        if (mglRenderGetTextureInfo(mglTextureMtl(tex), &swzInfo) == 0 &&
            mglTextureSwizzleStorageFormatMismatch(tex, (uint32_t)swzInfo.pixel_format)) {
            for (GLuint vi = 0u; vi < tex->view_count; vi++) {
                Texture *v = tex->views[vi];
                if (!v) {
                    continue;
                }
                mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(v)->mtl_data);
                if (mglTextureViewParent(v)) {
                    mglTextureBindReleaseAlias(mglTextureViewParent(v));
                    mglTextureBackendEnsure(v)->view_parent = NULL;
                }
                mglTextureBackendSyncResource(v);
                mglTextureSetDirtyBits(v, DIRTY_TEXTURE_LEVEL);
            }
            mglRenderTextureDropBaseLevelView(areas.ctx, tex);
            mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(tex)->mtl_data);
            mglTextureBackendSyncResource(tex);
            mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA);
        }
    }

    /* If this texture is now used as a render target, storage image, or
     * reinterpreted view, but was previously created without the required
     * Metal usage flags (e.g., FBC-optimized RT omitting ShaderWrite or
     * PixelFormatView), recreate with the expanded usage and preserve GPU
     * contents via a GPU-to-GPU blit. */
    const bool needs_pfv =
        tex->needs_pixel_format_view || tex->params.swizzled ||
        (tex->params.depth_stencil_mode == GL_STENCIL_INDEX);
    if (mglTextureMtl(tex) &&
        (mglTextureIsRenderTarget(tex) || tex->needs_shader_write ||
         needs_pfv)) {
        void *existingTexture = mglTextureMtl(tex);
        MGLRenderTextureInfo existingInfo = {0};
        bool hasExistingInfo = existingTexture &&
            mglRenderGetTextureInfo(existingTexture, &existingInfo) == 0;
        if (existingTexture && !hasExistingInfo) {
            fprintf(stderr,
                    "MGL ERROR: Failed to query texture %u metadata before render-target transition\n",
                    tex->name);
            return false;
        }
        uint64_t requiredUsage = 0ull;
        if (mglTextureIsRenderTarget(tex)) {
            requiredUsage |= (1ull << 2) | (1ull << 0);
        }
        if (tex->needs_shader_write) {
            requiredUsage |= (1ull << 1);
        }
        if (needs_pfv) {
            requiredUsage |= (1ull << 4);
        }
        /* Prefer populated num_levels over allocation capacity (mipmap_levels).
         * Capacity-only sizing recreated MC atlases as 11-level Metal textures
         * when only 2 GL levels were uploaded. */
        uint64_t requiredMipLevels =
            (mglRenderTargetIsRenderbuffer((uint32_t)mglTextureTargetOf(tex)) || mglTextureSamplesOf(tex) > 1u)
                ? 1u
                : (tex->num_levels > 1u
                       ? (uint64_t)tex->num_levels
                       : ((tex->mipmap_levels > 1u) ? (uint64_t)tex->mipmap_levels : 1u));
        if (requiredMipLevels > 1u && hasExistingInfo && existingInfo.width > 0u) {
            uint64_t max_dim = existingInfo.width;
            if (existingInfo.texture_type != MGLTextureType1D &&
                existingInfo.texture_type != MGLTextureType1DArray &&
                existingInfo.height > max_dim) {
                max_dim = existingInfo.height;
            }
            if (existingInfo.texture_type == MGLTextureType3D &&
                existingInfo.depth > max_dim) {
                max_dim = existingInfo.depth;
            }
            uint64_t max_valid_mips = 1u;
            while (max_dim > 1u) {
                max_dim >>= 1u;
                max_valid_mips++;
            }
            if (requiredMipLevels > max_valid_mips) {
                requiredMipLevels = max_valid_mips;
            }
        }
        bool usageMismatch = hasExistingInfo &&
            ((existingInfo.usage & requiredUsage) != requiredUsage);
        /* Grow when RT needs more mips; also shrink when populated num_levels
         * is known and smaller than an over-allocated Metal chain (atlas case). */
        bool mipCountMismatch = hasExistingInfo && mglTextureIsRenderTarget(tex) &&
            (requiredMipLevels > existingInfo.mipmap_level_count ||
             (tex->num_levels > 1u &&
              requiredMipLevels < existingInfo.mipmap_level_count));
        if (existingTexture && (usageMismatch || mipCountMismatch)) {
            fprintf(stderr,
                    "MGL WARNING: Recreating texture %u for render-target use "
                    "(old usage=0x%lx oldMips=%lu requiredMips=%lu "
                    "views=%u)\n",
                    tex->name,
                    (unsigned long)existingInfo.usage,
                    (unsigned long)existingInfo.mipmap_level_count,
                    (unsigned long)requiredMipLevels,
                    (unsigned)tex->view_count);

            /* Existing TextureViews alias the old store; drop their Metal
             * views so the next bind rebuilds against the replacement. */
            for (GLuint vi = 0u; vi < tex->view_count; vi++) {
                Texture *v = tex->views[vi];
                if (!v) {
                    continue;
                }
                mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(v)->mtl_data);
                if (mglTextureViewParent(v)) {
                    mglTextureBindReleaseAlias(mglTextureViewParent(v));
                    mglTextureBackendEnsure(v)->view_parent = NULL;
                }
                mglTextureBackendSyncResource(v);
                mglTextureSetDirtyBits(v, DIRTY_TEXTURE_LEVEL);
            }

            /* Keep the old texture alive so its GPU data can be blitted to the
             * new one after tex->mtl_data is released. */
            void *oldTexture = mglTextureBindRetainAlias(existingTexture);

            mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(tex)->mtl_data);

            /* Create a new texture with correct usage.  Don't set
             * DIRTY_TEXTURE_DATA so that createMTLTextureFromGLTexture
             * skips CPU data upload — we'll blit GPU data instead. */
            void *newTexture =
                mglTextureCreateFromGLTexture(renderer, tex, NULL);
            MGLRenderTextureInfo newInfo = {0};
            bool dimensionsMatch = newTexture &&
                mglRenderGetTextureInfo(newTexture, &newInfo) == 0 &&
                newInfo.width == existingInfo.width &&
                newInfo.height == existingInfo.height &&
                newInfo.depth == existingInfo.depth;
            if (oldTexture && dimensionsMatch) {
                /* The creation port's +1 moves into the texture slot. */
                mglTextureBackendEnsure(tex)->mtl_data = newTexture;
                mglTextureBackendSyncResource(tex);
                const void *metalTexture = newTexture;
                newTexture = NULL;
                const bool formatsMatch =
                    (newInfo.pixel_format == existingInfo.pixel_format);
                const bool packedDepthStencil =
                    mglRenderPackedDepthStencilFormat(
                        (uint32_t)tex->internalformat) != 0;
                if (packedDepthStencil) {
                    const bool isArray =
                        mglRenderTextureTargetIsLayeredUpload(
                            (uint32_t)mglTextureTargetOf(tex)) != 0;
                    int allLevelsUploaded = 1;
                    const uint32_t levelCount = mglTextureBindUploadLevelCount(
                        newInfo.mipmap_level_count,
                        tex->num_levels ? tex->num_levels : 1u);
                    if (mglTextureUploadDirty(
                            renderer, tex, (void *)metalTexture,
                            (uint32_t)newInfo.pixel_format, 1, levelCount,
                            isArray ? 1 : 0,
                            mglRenderTextureTargetIs1D((uint32_t)mglTextureTargetOf(tex)) ? 1 : 0,
                            mglRenderTextureTargetIs1DArray((uint32_t)mglTextureTargetOf(tex)) ? 1 : 0,
                            (uint32_t)newInfo.texture_type,
                            &allLevelsUploaded) && allLevelsUploaded) {
                        mglTextureClearDirtyBits(tex, DIRTY_TEXTURE_DATA);
                    } else {
                        mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_DATA);
                    }
                } else if (!formatsMatch) {
                    /* Storage pixel format changed (e.g. R8Unorm -> RGBA8Unorm
                     * swizzle bake): do not issue an illegal cross-format GPU
                     * copyFromTexture over the newly created/uploaded storage. */
                    mglTextureMaskDirtyBits(tex, DIRTY_TEXTURE_DATA |
                                            DIRTY_TEXTURE_PARAM);
                } else {
                    /* Blit GPU data from old texture to new texture to preserve
                     * any writes (e.g. imageStore) that occurred before the
                     * is_render_target transition. */
                    mglRendererEndRenderEncodingLocked(renderer);
                    if (mglRenderPassEnsureWritableCommandBufferLocked(
                            renderer, "is_render_target_blit")) {
                        void *owner = areas.command
                                          ? areas.command->currentCommandBufferOwner
                                          : NULL;
                        if (mglRenderCopyMatchingTextureSubresourcesForCommandBufferOwner(
                                owner, oldTexture, (void *)metalTexture) != 0) {
                            fprintf(stderr,
                                    "MGL ERROR: Metal-cpp render-target preservation blit failed texture=%u\n",
                                    tex->name);
                            mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_DATA);
                            mglTextureBindReleaseAlias(oldTexture);
                            return false;
                        }
                        /* v2-only clears and draws are a different command
                         * buffer. Wait for the preservation blit before those
                         * packets run, or v2 reads an uncopied texture. */
                        mglRenderPassFlushCommandBuffer(renderer, 1);
                    }
                    /* CPU levels respecified since the old texture was built
                     * still need their upload. */
                    mglTextureMaskDirtyBits(tex, DIRTY_TEXTURE_DATA |
                                            DIRTY_TEXTURE_PARAM);
                }
            } else {
                /* Fallback: use the old CPU-data-upload path */
                mglTextureSetDirtyBits(tex, DIRTY_TEXTURE_DATA);
            }
            if (newTexture) {
                /* Not stored: the port's +1 is ours to release. */
                mglSafeReleaseMetalObj(&newTexture);
            }
            mglTextureBindReleaseAlias(oldTexture);
        }
    }

    if (mglTextureDirtyBits(tex))
    {
        /* LEVEL/ACCESS require a new Metal texture object. DATA-only dirty
         * should upload in place; destroying an existing texture here wipes
         * GPU imageStore results when cube-array CPU uploads stay incomplete. */
        const bool storageShapeChanged =
            (mglTextureDirtyBits(tex) & (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_ACCESS)) != 0;
        bool textureNeedsRebuild = storageShapeChanged;
        bool samplerNeedsRebuild =
            storageShapeChanged ||
            ((mglTextureDirtyBits(tex) & (DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_PARAM)) != 0);

        if (mglTextureMtl(tex) &&
            !storageShapeChanged &&
            (mglTextureDirtyBits(tex) & DIRTY_TEXTURE_DATA) != 0) {
            void *existingTexture = mglTextureMtl(tex);
            bool uploadedDirty = false;
            if (existingTexture && !tex->metal_data_authoritative) {
                if (mglRenderTextureTargetIs2D((uint32_t)mglTextureTargetOf(tex))) {
                    MGLRenderTextureInfo metalInfo = {0};
                    if (mglRenderGetTextureInfo(existingTexture, &metalInfo) == 0 &&
                        metalInfo.texture_type == MGLTextureType2D &&
                        !mglTextureUploadNeedsSwizzleBake(tex)) {
                        uploadedDirty =
                            mglTextureUploadFullCPUData(
                                renderer, tex, existingTexture,
                                "bindMTLTexture.dirtyData") != 0;
                    }
                }
                if (!uploadedDirty) {
                    MGLRenderTextureInfo metalInfo = {0};
                    if (mglRenderGetTextureInfo(existingTexture, &metalInfo) == 0) {
                        const bool isArray =
                            mglRenderTextureTargetIsLayeredUpload(
                                (uint32_t)mglTextureTargetOf(tex)) != 0;
                        const bool texture1DBackedBy2D =
                            mglRenderTextureTargetIs1D((uint32_t)mglTextureTargetOf(tex)) != 0;
                        const bool texture1DArrayBackedBy2DArray =
                            mglRenderTextureTargetIs1DArray((uint32_t)mglTextureTargetOf(tex)) != 0;
                        int allLevelsUploaded = 1;
                        const uint32_t levelCount = mglTextureBindUploadLevelCount(
                            metalInfo.mipmap_level_count,
                            tex->num_levels ? tex->num_levels : 1u);
                        uploadedDirty =
                            mglTextureUploadDirty(
                                renderer, tex, existingTexture,
                                (uint32_t)metalInfo.pixel_format, 1, levelCount,
                                isArray ? 1 : 0,
                                texture1DBackedBy2D ? 1 : 0,
                                texture1DArrayBackedBy2DArray ? 1 : 0,
                                (uint32_t)metalInfo.texture_type,
                                &allLevelsUploaded) != 0 &&
                            allLevelsUploaded != 0;
                    }
                }
            }
            if (uploadedDirty || tex->metal_data_authoritative) {
                /* Successful CPU upload, or GPU is source of truth after
                 * imageStore / MemoryBarrier — drop DATA dirty without
                 * releasing mtl_data. */
                mglTextureClearDirtyBits(tex, DIRTY_TEXTURE_DATA);
            }
            samplerNeedsRebuild =
                storageShapeChanged ||
                ((mglTextureDirtyBits(tex) & (DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_PARAM)) != 0);
        }

        /* Texture parameter changes only affect the Metal sampler object. Do
         * not throw away texture storage for wrap/filter/lod updates; doing so
         * can turn Minecraft's frequent sampler changes into render-pass and
         * upload storms. */
        if (mglTextureMtl(tex))
        {
            if (textureNeedsRebuild) {
                void *oldTexture = NULL;
                MGLRenderTextureInfo oldInfo = {0};
                const bool preserveR32FToU32 =
                    tex->image_metal_format == GL_R32UI &&
                    tex->internalformat == GL_R32F &&
                    tex->metal_data_authoritative &&
                    mglRenderGetTextureInfo(mglTextureMtl(tex), &oldInfo) == 0 &&
                    oldInfo.pixel_format == 55u /* MGLPixelFormatR32Float */;
                if (preserveR32FToU32) {
                    oldTexture = mglTextureBindRetainAlias(mglTextureMtl(tex));
                }
                mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(tex)->mtl_data);
                if (oldTexture) {
                    void *newTexture =
                        mglTextureCreateFromGLTexture(renderer, tex, NULL);
                    MGLRenderTextureInfo newInfo = {0};
                    if (newTexture &&
                        mglRenderGetTextureInfo(newTexture, &newInfo) == 0 &&
                        newInfo.width == oldInfo.width &&
                        newInfo.height == oldInfo.height &&
                        newInfo.depth == oldInfo.depth) {
                        mglTextureBackendEnsure(tex)->mtl_data = newTexture;
                        mglTextureBackendSyncResource(tex);
                        mglRendererEndRenderEncodingLocked(renderer);
                        if (mglRenderPassEnsureWritableCommandBufferLocked(
                                renderer, "r32f_to_r32u_blit")) {
                            void *owner = areas.command
                                              ? areas.command->currentCommandBufferOwner
                                              : NULL;
                            if (mglRenderCopyMatchingTextureSubresourcesForCommandBufferOwner(
                                    owner, oldTexture, newTexture) == 0) {
                                mglRenderPassFlushCommandBuffer(renderer, 1);
                            } else {
                                fprintf(stderr,
                                        "MGL ERROR: r32f->r32u preservation blit failed texture=%u\n",
                                        tex->name);
                            }
                        }
                        mglTextureClearDirtyBits(tex, DIRTY_TEXTURE_DATA |
                                                      DIRTY_TEXTURE_LEVEL |
                                                      DIRTY_TEXTURE_ACCESS);
                    } else if (newTexture) {
                        mglSafeReleaseMetalObj(&newTexture);
                    }
                    mglTextureBindReleaseAlias(oldTexture);
                }
            }
        }

        if (samplerNeedsRebuild && mglTextureSamplerState(tex))
        {
            mglSafeReleaseMetalObj((void **)&mglTextureBackendEnsure(tex)->sampler_state);
        }
    }

    if (mglTextureMtl(tex) == NULL)
    {
        mglTextureBackendEnsure(tex)->mtl_data = mglTextureCreateFromGLTexture(
            renderer, tex, out_contents_undefined);

        /* AGX-SAFE: Handle NULL texture gracefully when in GPU recovery mode */
        if (!mglTextureMtl(tex)) {
            /* Circuit breaker: limit fallback texture creations to prevent
             * infinite loops. */
            static int s_fallbackTextureCount = 0;
            static double s_fallbackTextureWindowStart = 0;
            const double now = mglTextureBindNowSeconds();
            if (now - s_fallbackTextureWindowStart > 5.0) {
                s_fallbackTextureCount = 0;
                s_fallbackTextureWindowStart = now;
            }
            if (s_fallbackTextureCount >= 4096) {
                fprintf(stderr,
                        "MGL AGX: Fallback texture limit reached (%d in %.1fs), suppressing further fallbacks\n",
                        s_fallbackTextureCount, now - s_fallbackTextureWindowStart);
                mglTextureBackendEnsure(tex)->mtl_data = NULL;
                mglTextureResetDirtyBits(tex);
            } else {
                s_fallbackTextureCount++;
                /* F22/P32: keep a cumulative count so the degradation is
                 * visible in aggregate, not only when someone enables tracing.
                 * The stable "MGL TEXTURE FALLBACK" token makes it greppable. */
                static unsigned long long s_fallbackTotal = 0;
                s_fallbackTotal++;
                fprintf(stderr,
                        "MGL TEXTURE FALLBACK: primary texture creation returned NULL, "
                        "substituting gradient tex=%u total=%llu window=%d/4096\n",
                        (unsigned)tex->name,
                        s_fallbackTotal,
                        s_fallbackTextureCount);
                /* Create a simple fallback texture to prevent crashes */
                mglTextureBackendEnsure(tex)->mtl_data =
                    mglTextureCreateFallback(renderer, tex);

                if (mglTextureMtl(tex)) {
                    fprintf(stderr,
                            "MGL SUCCESS: Fallback texture created successfully (tex=%u degraded)\n",
                            (unsigned)tex->name);
                    /* F25/P37: do NOT clear the dirty bits wholesale -- that made
                     * the degradation permanent, so a caller that later fixes the
                     * condition (re-specifies the missing level, repairs the FBO)
                     * would never get a rebuild.  Drop only what the substitute
                     * already satisfies and record that we are degraded. */
                    mglTextureSetStorageIsFallback(tex, 1);
                    mglTextureClearDirtyBits(tex, (DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_PARAM));
                } else {
                    fprintf(stderr,
                            "MGL ERROR: Even fallback texture creation failed - this texture will remain NULL\n");
                }
            }
        } else {
            mglTextureSetStorageIsFallback(tex, 0);
            if (kMGLDiagnosticStateLogs) {
                mglTraceLog("MGL SUCCESS: Primary texture created successfully");
            }
        }
    }

    if ((mglTextureDirtyBits(tex) & DIRTY_TEXTURE_PARAM) &&
        mglTextureSamplerState(tex)) {
        mglSafeReleaseMetalObj(
            (void **)&mglTextureBackendEnsure(tex)->sampler_state);
    }
    if (mglTextureSamplerState(tex) == NULL)
    {
        mglTextureBackendEnsure(tex)->sampler_state =
            mglTextureCreateSamplerForTexParam(&tex->params, mglTextureTargetOf(tex));
        /* Sampler creation should not fail even in recovery mode */
        if (!mglTextureSamplerState(tex)) {
            fprintf(stderr, "MGL WARNING: Sampler creation failed, using default\n");
            mglTextureBackendEnsure(tex)->sampler_state = mglTextureBindCreateDefaultSampler();
        }
        if ((tex->name == 21u || tex->name == 27u) &&
            mgl_env_flag_enabled("MGL_TRACE_TEXTURE_NAMES")) {
            mglTraceLog("SAMPLER_CREATE tex=%u minFilter=0x%x magFilter=0x%x mipFilter=%d minLod=%.3f maxLod=%.3f base=%u max=%u mips=%u",
                        (unsigned)tex->name,
                        (unsigned)tex->params.min_filter,
                        (unsigned)tex->params.mag_filter,
                        (tex->params.min_filter >= 0x2700) ? 1 : 0,
                        (double)tex->params.min_lod,
                        (double)tex->params.max_lod,
                        (unsigned)tex->params.base_level,
                        (unsigned)tex->params.max_level,
                        (unsigned)tex->mipmap_levels);
        }
    }

    if (mglTextureSamplerState(tex)) {
        mglTextureClearDirtyBits(tex, DIRTY_TEXTURE_PARAM);
    }
    mglTextureBackendSyncResource(tex);

    if (mglMipDiagEnabled()) {
        void *mtlTex = mglTextureMtl(tex);
        MGLRenderTextureInfo textureInfo = {0};
        bool hasTextureInfo = mtlTex &&
            mglRenderGetTextureInfo(mtlTex, &textureInfo) == 0;
        uint64_t signature = 1469598103934665603ULL;
        signature = mglMipDiagMixState(signature,
                                    (uint64_t)(uintptr_t)mglTextureMtl(tex));
        signature = mglMipDiagMixState(
            signature, hasTextureInfo ? textureInfo.mipmap_level_count : 0u);
        signature = mglMipDiagMixState(signature, tex->num_levels);
        signature = mglMipDiagMixState(signature, tex->mipmap_levels);
        signature = mglMipDiagMixState(signature, tex->params.base_level);
        signature = mglMipDiagMixState(signature, tex->params.max_level);
        signature = mglMipDiagMixState(signature, tex->mipmapped ? 1u : 0u);
        signature = mglMipDiagMixState(signature, tex->genmipmaps ? 1u : 0u);

        /* Direct-mapped by name; a collision only costs an extra line. */
        static uint64_t s_textureState[128];
        if (mglMipDiagStateChanged(&s_textureState[tex->name & 127u], signature)) {
            fprintf(stderr,
                    "MGL MIP_DIAG texture glTex=%u target=0x%x size=%ux%u "
                    "glLevels=%u mipmapLevels=%u mtlLevels=%lu base=%u max=%u "
                    "mipmapped=%d genmipmaps=%d renderTarget=%d mtlTex=%p\n",
                    (unsigned)tex->name,
                    (unsigned)mglTextureTargetOf(tex),
                    (unsigned)tex->width,
                    (unsigned)tex->height,
                    (unsigned)tex->num_levels,
                    (unsigned)tex->mipmap_levels,
                    (unsigned long)(hasTextureInfo ? textureInfo.mipmap_level_count : 0u),
                    (unsigned)tex->params.base_level,
                    (unsigned)tex->params.max_level,
                    tex->mipmapped ? 1 : 0,
                    tex->genmipmaps ? 1 : 0,
                    mglTextureIsRenderTarget(tex) ? 1 : 0,
                    mtlTex);
        }
    }

    return true;
}

bool mglRendererBindMTLTexture(void *renderer, Texture *tex)
{
    return mglRendererBindMTLTextureImpl(renderer, tex, NULL);
}

