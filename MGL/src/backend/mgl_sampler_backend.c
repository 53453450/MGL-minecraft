/* SPDX-License-Identifier: LGPL-3.0-only */

#include "mgl_sampler_backend.h"

#include "mgl_backend_objects.h"
#include "mgl_metal_ref.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_v2.h"
#include "mgl_texture_sampler.h"

#include <stdlib.h>

void *mglSamplerBackendState(const Sampler *sampler)
{
    return sampler && sampler->backend ? sampler->backend->state : NULL;
}

uint32_t mglRenderSamplerV2ResourceId(const Sampler *sampler)
{
    return (sampler && sampler->backend) ? sampler->backend->v2_resource_id : 0u;
}

void mglSamplerBackendResetState(Sampler *sampler)
{
    if (sampler && sampler->backend) {
        if (sampler->backend->v2_resource_id != 0u) {
            mglRenderV2UnregisterResource(sampler->backend->v2_resource_id);
            sampler->backend->v2_resource_id = 0u;
        }
        mglSafeReleaseMetalObj(&sampler->backend->state);
    }
}

void mglSamplerBackendEnsureCurrent(Sampler *sampler, unsigned int target)
{
    if (!sampler) {
        return;
    }
    if (sampler->backend && sampler->backend->state && !sampler->dirty_bits) {
        return;
    }
    if (target == 0u) {
        target = 0x0DE1u; /* GL_TEXTURE_2D */
    }
    void *state = mglTextureCreateSamplerForTexParam(
        &sampler->params, (GLenum)target);
    if (!state) {
        return;
    }
    mglSamplerBackendSetState(sampler, state);
    sampler->dirty_bits = 0;
}

void mglSamplerBackendSetState(Sampler *sampler, void *state)
{
    if (!sampler) {
        return;
    }
    if (!sampler->backend) {
        sampler->backend = (struct MGLSamplerBackend *)calloc(
            1, sizeof(*sampler->backend));
        if (!sampler->backend) {
            mglSafeReleaseMetalObj(&state);
            return;
        }
    }
    mglSafeReleaseMetalObj(&sampler->backend->state);
    sampler->backend->state = state;
    if (mglRenderV2PacketPathEnabled()) {
        sampler->backend->v2_resource_id = mglRenderV2PublishDistinctResource(
            sampler->backend->v2_resource_id, MGL_RENDER_V2_RES_SAMPLER,
            sampler->backend->state);
    }
}

void mglSamplerBackendRelease(Sampler *sampler)
{
    if (!sampler || !sampler->backend) {
        return;
    }
    if (sampler->backend->v2_resource_id != 0u) {
        mglRenderV2UnregisterResource(sampler->backend->v2_resource_id);
        sampler->backend->v2_resource_id = 0u;
    }
    mglSafeReleaseMetalObj(&sampler->backend->state);
    free(sampler->backend);
    sampler->backend = NULL;
}
