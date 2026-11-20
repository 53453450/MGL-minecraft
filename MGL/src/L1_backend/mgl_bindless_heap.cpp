/* SPDX-License-Identifier: LGPL-3.0-only */

#include "mgl_metal.h"

#include <CoreFoundation/CoreFoundation.h>

extern "C" {
#include "mgl_bindless.h"
#include "glm_context.h"
#include "mgl_program_backend.h"
#include "mgl_texture_backend.h"
#include "mgl_sampler_backend.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_command.h"
#include "mgl_ports_present.h"
#include "mgl_texture_bind.h"
}

#include <cstring>
#include <cstdint>

extern "C" Texture *findTexture(GLMContext ctx, GLuint texture);
extern "C" Sampler *findSampler(GLMContext ctx, GLuint sampler);

enum {
    kMGLBindlessUsageSampleRead =
        (int)MTL::ResourceUsageRead | (int)MTL::ResourceUsageSample,
    kMGLBindlessStagesVF =
        (int)MTL::RenderStageVertex | (int)MTL::RenderStageFragment,
};

static uint64_t mglBindlessGpuIdFromTexture(MTL::Texture *tex)
{
    if (!tex) {
        return 0ull;
    }
    return tex->gpuResourceID()._impl;
}

static uint64_t mglBindlessGpuIdFromSampler(MTL::SamplerState *smp)
{
    if (!smp) {
        return 0ull;
    }
    return smp->gpuResourceID()._impl;
}

static int mglBindlessStageNeedsHeap(Program *program, int stage)
{
    if (!program || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        return 0;
    }
    return mglProgramModuleView(program, stage)->needs_bindless_heap ? 1 : 0;
}

extern "C" int mglRenderBindBindlessHeap(void *renderer, GLMContext ctx,
                                         Program *vertex_program,
                                         Program *fragment_program)
{
    if (!ctx || !renderer) {
        return 0;
    }
    const int need_vs = mglBindlessStageNeedsHeap(vertex_program, _VERTEX_SHADER);
    const int need_fs =
        mglBindlessStageNeedsHeap(fragment_program, _FRAGMENT_SHADER);
    if (!need_vs && !need_fs) {
        return 0;
    }

    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    MGLRenderEncoderOwner *encoderOwner =
        areas.command ? areas.command->currentRenderEncoderOwner : NULL;
    if (!encoderOwner) {
        return -1;
    }

    /* Layout matches AIR mgl.BindlessHeap: tex[N] then smp[N], 8 bytes each. */
    uint64_t heap[kMGLBindlessHeapCapacity * 2u];
    std::memset(heap, 0, sizeof(heap));
    uint64_t *tex_ids = heap;
    uint64_t *smp_ids = heap + kMGLBindlessHeapCapacity;

    void *resources[kMGLBindlessHeapCapacity];
    unsigned resource_count = 0u;

    for (GLuint i = 0; i < kMGLBindlessHeapCapacity; i++) {
        const MGLBindlessSlot *slot = &ctx->bindless.slots[i];
        if (!slot->resident || slot->texture == 0u) {
            continue;
        }
        Texture *tex = findTexture(ctx, slot->texture);
        if (!tex) {
            continue;
        }
        if (!mglTextureMtl(tex)) {
            if (!mglRendererBindMTLTexture(renderer, tex)) {
                continue;
            }
        }
        MTL::Texture *mtl_tex =
            static_cast<MTL::Texture *>(mglTextureMtl(tex));
        tex_ids[i] = mglBindlessGpuIdFromTexture(mtl_tex);

        void *smp_obj = NULL;
        if (slot->sampler != 0u) {
            Sampler *samp = findSampler(ctx, slot->sampler);
            smp_obj = samp ? mglSamplerBackendState(samp) : NULL;
        }
        if (!smp_obj) {
            smp_obj = mglTextureSamplerState(tex);
        }
        smp_ids[i] = mglBindlessGpuIdFromSampler(
            static_cast<MTL::SamplerState *>(smp_obj));

        if (mtl_tex && resource_count < kMGLBindlessHeapCapacity) {
            resources[resource_count++] = mtl_tex;
        }
    }

    void *buffer = NULL;
    if (mglRenderCreateBufferWithBytes(heap, sizeof(heap), 0u, NULL, &buffer) !=
            0 ||
        !buffer) {
        return -1;
    }

    int rc = 0;
    if (need_fs) {
        if (mglRenderSetRenderBufferForOwner(
                encoderOwner, buffer, 0u, MGL_RENDER_BINDING_STAGE_FRAGMENT,
                kMGLBindlessHeapBufferIndex) != 0) {
            rc = -1;
        }
    }
    if (rc == 0 && need_vs) {
        if (mglRenderSetRenderBufferForOwner(
                encoderOwner, buffer, 0u, MGL_RENDER_BINDING_STAGE_VERTEX,
                kMGLBindlessHeapBufferIndex) != 0) {
            rc = -1;
        }
    }

    if (rc == 0) {
        for (unsigned r = 0; r < resource_count; r++) {
            (void)mglRenderUseRenderResourceForOwner(
                encoderOwner, resources[r], (uint32_t)kMGLBindlessUsageSampleRead,
                (uint32_t)kMGLBindlessStagesVF);
        }
    }

    void *temporaries = mglRendererTemporariesCreate();
    if (!temporaries) {
        CFRelease((CFTypeRef)buffer);
        return -1;
    }
    mglRendererTemporariesAdd(temporaries, buffer);
    CFRelease((CFTypeRef)buffer);
    void *commandBuffer = mglRenderCommandBufferOwnerGetCurrent(
        areas.command ? areas.command->currentCommandBufferOwner : NULL);
    mglRendererTemporariesReleaseOnCommandBuffer(temporaries, commandBuffer);
    return rc;
}
