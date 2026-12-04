/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_texture_backend.c -- release of the backend state of a Texture.
 */

#include "mgl_texture_backend.h"
#include "mgl_render_api_lifecycle.h" /* mglRenderReleaseMetalObject */
#include "mgl_render_api_texture.h"
#include "mgl_render_api_v2.h"
#include "mgl_renderer_backend.h"
#include "mgl_texture_binding_resolve.h"

void *mglRenderTextureHandle(const Texture *texture)
{
    return mglTextureMtl(texture);
}

uint32_t mglRenderTextureV2ResourceId(const Texture *texture)
{
    return (texture && texture->backend) ? texture->backend->v2_resource_id : 0u;
}

uint32_t mglRenderTextureV2SampleId(const Texture *texture)
{
    if (!texture || !texture->backend)
        return 0u;
    uint32_t sample = texture->backend->v2_sample_resource_id;
    return sample != 0u ? sample : texture->backend->v2_resource_id;
}

uint32_t mglRenderTextureV2SamplerId(const Texture *texture)
{
    return (texture && texture->backend) ? texture->backend->v2_sampler_id : 0u;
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
    if (texture && texture->backend && texture->backend->v2_resource_id != 0u) {
        mglRenderV2UnregisterResource(texture->backend->v2_resource_id);
        texture->backend->v2_resource_id = 0u;
    }
    if (texture && texture->backend && texture->backend->v2_sample_resource_id != 0u) {
        mglRenderV2UnregisterResource(texture->backend->v2_sample_resource_id);
        texture->backend->v2_sample_resource_id = 0u;
    }
    mglTextureForgetMtlData(texture);
}

void mglRenderTextureClearSamplerHandle(Texture *texture)
{
    if (texture) {
        struct MGLTextureBackend *backend = mglTextureBackendEnsure(texture);
        if (backend->v2_sampler_id != 0u) {
            mglRenderV2UnregisterResource(backend->v2_sampler_id);
            backend->v2_sampler_id = 0u;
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

void mglTextureBackendSyncV2Resource(Texture *texture)
{
    if (!texture || !mglRenderV2PacketPathEnabled()) {
        return;
    }
    struct MGLTextureBackend *backend = mglTextureBackendEnsure(texture);
    void *base = backend->mtl_data;
    backend->v2_resource_id = mglRenderV2SyncResource(
        backend->v2_resource_id, MGL_RENDER_V2_RES_TEXTURE,
        base, 0u, false);
    void *sampled = base;
    if (base) {
        void *view = NULL;
        (void)mglRenderSampledTextureViewForBaseLevel(texture, base, &view);
        if (view)
            sampled = view;
    }
    if (sampled && sampled != base) {
        backend->v2_sample_resource_id = mglRenderV2SyncResource(
            backend->v2_sample_resource_id, MGL_RENDER_V2_RES_TEXTURE,
            sampled, 0u, false);
    } else if (backend->v2_sample_resource_id != 0u) {
        mglRenderV2UnregisterResource(backend->v2_sample_resource_id);
        backend->v2_sample_resource_id = 0u;
    }
    if (backend->sampler_state) {
        backend->v2_sampler_id = mglRenderV2PublishDistinctResource(
            backend->v2_sampler_id, MGL_RENDER_V2_RES_SAMPLER,
            backend->sampler_state);
    } else if (backend->v2_sampler_id != 0u) {
        mglRenderV2UnregisterResource(backend->v2_sampler_id);
        backend->v2_sampler_id = 0u;
    }
}

void mglTextureBackendRelease(GLMContext ctx, Texture *texture)
{
    if (!texture || !texture->backend) {
        return;
    }
    if (texture->backend->v2_resource_id != 0u) {
        mglRenderV2UnregisterResource(texture->backend->v2_resource_id);
        texture->backend->v2_resource_id = 0u;
    }
    if (texture->backend->v2_sample_resource_id != 0u) {
        mglRenderV2UnregisterResource(texture->backend->v2_sample_resource_id);
        texture->backend->v2_sample_resource_id = 0u;
    }
    if (texture->backend->v2_sampler_id != 0u) {
        mglRenderV2UnregisterResource(texture->backend->v2_sampler_id);
        texture->backend->v2_sampler_id = 0u;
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
    if (unit->backend && unit->backend->v2_view_resource_id != 0u) {
        mglRenderV2UnregisterResource(unit->backend->v2_view_resource_id);
        unit->backend->v2_view_resource_id = 0u;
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

uint32_t mglRenderImageUnitV2ResourceId(ImageUnit *unit, uint32_t base_v2_id)
{
    if (!unit || !unit->tex || !mglRenderV2PacketPathEnabled()) {
        return base_v2_id;
    }
    void *base = mglTextureMtl(unit->tex);
    if (!base) {
        return base_v2_id;
    }
    void *img = mglRendererStorageImageTexture(base, unit);
    if (!img) {
        if (unit->backend && unit->backend->v2_view_resource_id != 0u) {
            mglRenderV2UnregisterResource(unit->backend->v2_view_resource_id);
            unit->backend->v2_view_resource_id = 0u;
        }
        return 0u;
    }
    if (img == base) {
        if (unit->backend && unit->backend->v2_view_resource_id != 0u) {
            mglRenderV2UnregisterResource(unit->backend->v2_view_resource_id);
            unit->backend->v2_view_resource_id = 0u;
        }
        return base_v2_id;
    }
    if (!unit->backend) {
        unit->backend = (struct MGLImageUnitBackend *)calloc(
            1, sizeof(*unit->backend));
        if (!unit->backend) {
            return base_v2_id;
        }
    }
    unit->backend->v2_view_resource_id = mglRenderV2SyncResource(
        unit->backend->v2_view_resource_id, MGL_RENDER_V2_RES_TEXTURE,
        img, 0u, false);
    return unit->backend->v2_view_resource_id != 0u
        ? unit->backend->v2_view_resource_id
        : base_v2_id;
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
