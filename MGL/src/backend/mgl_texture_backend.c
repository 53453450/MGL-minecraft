/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_texture_backend.c -- release of the backend state of a Texture.
 */

#include "mgl_texture_backend.h"
#include "mgl_render_api_lifecycle.h" /* mglRenderReleaseMetalObject */
#include "mgl_render_api_texture.h"
#include "mgl_render_api_engine.h"
#include "mgl_render_values.h"
#include "mgl_renderer_backend.h"
#include "mgl_sampler_backend.h"
#include "mgl_binding_texture.h"
#include "mgl_texture_compat.h"
#include "pixel_utils.h"

void *mglRenderTextureHandle(const Texture *texture)
{
    return mglTextureMtl(texture);
}

uint32_t mglRenderTextureResourceId(const Texture *texture)
{
    return (texture && texture->backend) ? texture->backend->resource_id : 0u;
}

uint32_t mglRenderTextureSampleId(const Texture *texture)
{
    if (!texture || !texture->backend)
        return 0u;
    uint32_t sample = texture->backend->sample_resource_id;
    return sample != 0u ? sample : texture->backend->resource_id;
}

uint32_t mglRenderTextureSamplerId(const Texture *texture)
{
    return (texture && texture->backend) ? texture->backend->sampler_id : 0u;
}

void *mglRenderTextureSamplerHandle(const Texture *texture)
{
    return mglTextureSamplerState(texture);
}

void *mglRenderTextureViewParentHandle(const Texture *texture)
{
    return mglTextureViewParent(texture);
}

void mglRenderTextureForgetHandle(Texture *texture)
{
    if (texture && texture->backend && texture->backend->resource_id != 0u) {
        mglRenderRetireResource(texture->backend->resource_id);
        texture->backend->resource_id = 0u;
    }
    if (texture && texture->backend && texture->backend->sample_resource_id != 0u) {
        mglRenderRetireResource(texture->backend->sample_resource_id);
        texture->backend->sample_resource_id = 0u;
    }
    if (texture && texture->backend) {
        texture->backend->tbo_source_mtl = NULL;
        texture->backend->tbo_source_version = 0u;
    }
    mglTextureForgetMtlData(texture);
}

void mglRenderTextureClearSamplerHandle(Texture *texture)
{
    if (texture) {
        struct MGLTextureBackend *backend = mglTextureBackendEnsure(texture);
        if (backend->sampler_id != 0u) {
            mglRenderUnregisterResource(backend->sampler_id);
            backend->sampler_id = 0u;
        }
        backend->sampler_state = NULL;
    }
}

void mglRenderTextureClearViewParentHandle(Texture *texture)
{
    if (texture) {
        mglTextureBackendEnsure(texture)->view_parent = NULL;
    }
}

void mglRenderTextureDropBaseLevelView(GLMContext ctx, Texture *texture)
{
    mglTextureBackendDropBaseLevelView(ctx, texture);
}

void mglRenderTextureReleaseBackend(GLMContext ctx, Texture *texture)
{
    mglTextureBackendRelease(ctx, texture);
}

int mglRenderTextureStorageIsFallback(const Texture *texture)
{
    return mglTextureStorageIsFallback(texture);
}

uint32_t mglRenderTextureWriteVersion(const Texture *texture)
{
    return mglTextureWriteVersion(texture);
}

void *mglRenderTextureTboSourceMtl(const Texture *texture)
{
    return (texture && texture->backend) ? texture->backend->tbo_source_mtl : NULL;
}

uint64_t mglRenderTextureTboSourceVersion(const Texture *texture)
{
    return (texture && texture->backend) ? texture->backend->tbo_source_version : 0u;
}

void mglTextureBackendDropBaseLevelView(GLMContext ctx, Texture *texture)
{
    if (!texture || !texture->backend ||
        !texture->backend->base_level_view.view) {
        return;
    }
    if (ctx) {
        mglRendererDeleteMetalObject(ctx, texture->backend->base_level_view.view);
    }
    memset(&texture->backend->base_level_view, 0,
           sizeof(texture->backend->base_level_view));
}

void mglTextureBackendSyncResource(Texture *texture)
{
    if (!texture) {
        return;
    }
    struct MGLTextureBackend *backend = mglTextureBackendEnsure(texture);
    void *base = backend->mtl_data;
    if (mglRenderIsTextureBufferTarget((uint32_t)texture->target)) {
        if (base != NULL) {
            backend->resource_id = mglRenderPublishDistinctResource(
                backend->resource_id, MGL_RENDER_RES_TEXTURE, base);
        } else if (backend->resource_id != 0u) {
            mglRenderRetireResource(backend->resource_id);
            backend->resource_id = 0u;
        }
    } else {
        backend->resource_id = mglRenderSyncResource(
            backend->resource_id, MGL_RENDER_RES_TEXTURE,
            base, 0u, false);
    }
    void *sampled = base;
    if (base) {
        void *view = NULL;
        (void)mglRenderSampledTextureViewForBaseLevel(texture, base, &view);
        if (view)
            sampled = view;
    }
    if (sampled && sampled != base) {
        backend->sample_resource_id = mglRenderPublishDistinctResource(
            backend->sample_resource_id, MGL_RENDER_RES_TEXTURE,
            sampled);
    } else if (backend->sample_resource_id != 0u) {
        mglRenderRetireResource(backend->sample_resource_id);
        backend->sample_resource_id = 0u;
    }
    if (backend->sampler_state) {
        backend->sampler_id = mglRenderPublishDistinctResource(
            backend->sampler_id, MGL_RENDER_RES_SAMPLER,
            backend->sampler_state);
    } else if (backend->sampler_id != 0u) {
        mglRenderRetireResource(backend->sampler_id);
        backend->sampler_id = 0u;
    }
}

void mglTextureBackendRelease(GLMContext ctx, Texture *texture)
{
    if (!texture || !texture->backend) {
        return;
    }
    if (texture->backend->resource_id != 0u) {
        mglRenderUnregisterResource(texture->backend->resource_id);
        texture->backend->resource_id = 0u;
    }
    if (texture->backend->sample_resource_id != 0u) {
        mglRenderUnregisterResource(texture->backend->sample_resource_id);
        texture->backend->sample_resource_id = 0u;
    }
    if (texture->backend->sampler_id != 0u) {
        mglRenderUnregisterResource(texture->backend->sampler_id);
        texture->backend->sampler_id = 0u;
    }
    mglTextureBackendDropBaseLevelView(ctx, texture);
    free(texture->backend);
    texture->backend = NULL;
}

void mglImageUnitSetView(ImageUnit *unit, void *view)
{
    if (!unit) {
        return;
    }
    if (unit->backend && unit->backend->view_resource_id != 0u) {
        mglRenderUnregisterResource(unit->backend->view_resource_id);
        unit->backend->view_resource_id = 0u;
    }
    if (unit->backend && unit->backend->view) {
        mglRenderReleaseMetalObject(unit->backend->view);
        unit->backend->view = NULL;
    }
    if (!view) {
        return;
    }
    if (!unit->backend) {
        unit->backend = (struct MGLImageUnitBackend *)calloc(
            1, sizeof(*unit->backend));
        if (!unit->backend) {
            mglRenderReleaseMetalObject(view);
            return;
        }
    }
    unit->backend->view = view;
}

static MGLRenderTextureInfo mglTbTextureInfo(void *texture)
{
    MGLRenderTextureInfo info = {0};
    if (texture) {
        (void)mglRenderGetTextureInfo(texture, &info);
    }
    return info;
}

static void *mglTbCacheImageUnitView(ImageUnit *iu, void *fallback, void *view)
{
    if (!view) {
        return fallback;
    }
    mglImageUnitSetView(iu, view); /* +1 from newTextureView */
    return view;
}

static uint32_t mglTbImageBindPixelFormat(const ImageUnit *iu,
                                          uint32_t native_format,
                                          int want_uint_atomic)
{
    if (!iu) {
        return native_format;
    }
    if (iu->tex && iu->tex->internalformat == GL_R32F &&
        iu->internalformat == GL_R32F &&
        native_format == 53u /* MGLPixelFormatR32Uint */) {
        return want_uint_atomic
            ? 53u /* MGLPixelFormatR32Uint */
            : 55u /* MGLPixelFormatR32Float */;
    }
    if (iu->tex && iu->tex->target == GL_TEXTURE_BUFFER &&
        iu->tex->internalformat == GL_R32F &&
        iu->internalformat == GL_R32F &&
        want_uint_atomic) {
        return 53u /* MGLPixelFormatR32Uint */;
    }
    const uint32_t bind_format = mtlFormatForGLInternalFormat(iu->internalformat);
    const uint32_t mapped = mglRenderImageBindPixelFormat(
        iu->internalformat, native_format, bind_format);
    if (mapped != native_format &&
        mglMetalPixelFormatIsDepthOrStencil(native_format) !=
            mglMetalPixelFormatIsDepthOrStencil(mapped)) {
        return native_format;
    }
    return mapped;
}

void *mglRendererStorageImageTextureEx(void *base_texture, ImageUnit *iu,
                                       int want_uint_atomic)
{
    void *texture = base_texture;
    if (!texture || !iu) {
        return base_texture;
    }
    if (mglImageUnitView(iu)) {
        const MGLRenderTextureInfo baseInfo = mglTbTextureInfo(texture);
        const uint32_t expectedFmt =
            mglTbImageBindPixelFormat(iu, baseInfo.pixel_format,
                                      want_uint_atomic);
        const MGLRenderTextureInfo viewInfo =
            mglTbTextureInfo(mglImageUnitView(iu));
        if (viewInfo.width != 0u && viewInfo.pixel_format == expectedFmt) {
            return mglImageUnitView(iu);
        }
        mglImageUnitSetView(iu, NULL);
    }
    const MGLRenderTextureInfo info = mglTbTextureInfo(texture);
    if (info.width == 0u) {
        return base_texture;
    }
    const size_t level = (size_t)iu->level;
    if (!mglRenderImageLevelInRange((uint32_t)level,
                                    (uint32_t)info.mipmap_level_count)) {
        return NULL;
    }
    const uint32_t srcType = info.texture_type;
    const uint32_t bindFormat =
        mglTbImageBindPixelFormat(iu, info.pixel_format, want_uint_atomic);
    if (srcType == (uint32_t)MGLTextureTypeTextureBuffer &&
        bindFormat != info.pixel_format) {
        void *view = NULL;
        if (mglRenderCreateTextureBufferFormatView(
                base_texture, bindFormat, &view) == 0 && view) {
            return mglTbCacheImageUnitView(iu, texture, view);
        }
    }
    const GLenum glTarget = iu->tex ? iu->tex->target : (GLenum)0;
    const int isMsTarget = mglRenderImageTargetIsMultisample((uint32_t)glTarget);
    if (iu->layered &&
        (srcType == (uint32_t)MGLTextureTypeCube ||
         srcType == (uint32_t)MGLTextureTypeCubeArray)) {
        const uint64_t slice_count = mglRenderImageViewSliceCount(
            srcType, info.array_length);
        void *view = NULL;
        if (mglRenderCreateTextureViewRange(
                base_texture, bindFormat, (uint32_t)MGLTextureType2DArray,
                level, 1u, 0u, slice_count, 0, 0, 0, 0, 0, &view) == 0 &&
            view) {
            return mglTbCacheImageUnitView(iu, texture, view);
        }
    }
    uint32_t dstType = 0u;
    if (mglRenderImageNeedsNonLayeredSlice(iu->layered ? 1 : 0, isMsTarget,
                                           srcType, &dstType)) {
        void *view = NULL;
        int rc = mglRenderCreateTextureViewRange(
            base_texture, bindFormat, dstType,
            level, 1u, (uint64_t)iu->layer, 1u,
            0, 0, 0, 0, 0, &view);
        if (rc == 0 && view) {
            return mglTbCacheImageUnitView(iu, texture, view);
        }
    }
    if (mglRenderImageNeedsFormatOrMipView(level, bindFormat,
                                           info.pixel_format)) {
        size_t slice_count = (size_t)mglRenderImageViewSliceCount(
            srcType, info.array_length);
        void *view = NULL;
        if (mglRenderCreateTextureViewRange(
                base_texture, bindFormat,
                info.texture_type, level, 1u, 0u, slice_count,
                0, 0, 0, 0, 0, &view) == 0 && view) {
            return mglTbCacheImageUnitView(iu, texture, view);
        }
    }
    return base_texture;
}

void *mglRendererStorageImageTexture(void *base_texture, ImageUnit *iu)
{
    return mglRendererStorageImageTextureEx(base_texture, iu, 0);
}

uint32_t mglRenderImageUnitResourceIdEx(ImageUnit *unit, uint32_t base_res_id,
                                        int want_uint_atomic)
{
    if (!unit || !unit->tex) {
        return base_res_id;
    }
    void *base = mglTextureMtl(unit->tex);
    if (!base) {
        return base_res_id;
    }
    void *img = mglRendererStorageImageTextureEx(base, unit, want_uint_atomic);
    if (!img) {
        if (unit->backend && unit->backend->view_resource_id != 0u) {
            mglRenderUnregisterResource(unit->backend->view_resource_id);
            unit->backend->view_resource_id = 0u;
        }
        return 0u;
    }
    if (img == base) {
        if (unit->backend && unit->backend->view_resource_id != 0u) {
            mglRenderUnregisterResource(unit->backend->view_resource_id);
            unit->backend->view_resource_id = 0u;
        }
        return base_res_id;
    }
    if (!unit->backend) {
        unit->backend = (struct MGLImageUnitBackend *)calloc(
            1, sizeof(*unit->backend));
        if (!unit->backend) {
            return base_res_id;
        }
    }
    unit->backend->view_resource_id = mglRenderSyncResource(
        unit->backend->view_resource_id, MGL_RENDER_RES_TEXTURE,
        img, 0u, false);
    return unit->backend->view_resource_id != 0u
        ? unit->backend->view_resource_id
        : base_res_id;
}

uint32_t mglRenderImageUnitResourceId(ImageUnit *unit, uint32_t base_res_id)
{
    return mglRenderImageUnitResourceIdEx(unit, base_res_id, 0);
}

void mglImageUnitBackendRelease(ImageUnit *unit)
{
    if (!unit || !unit->backend) {
        return;
    }
    mglImageUnitSetView(unit, NULL);
    free(unit->backend);
    unit->backend = NULL;
}
