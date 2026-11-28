/* SPDX-License-Identifier: LGPL-3.0-only */

#include "mgl_metal.h"

#include <CoreFoundation/CoreFoundation.h>

extern "C" {
#include "mgl_bindless.h"
#include "mgl_types_program.h"
#include "mgl_program_backend.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_command.h"
#include "mgl_ports_present.h"
}

#include <cstring>
#include <cstdint>

enum {
    kMGLBindlessUsageSampleRead =
        (int)MTL::ResourceUsageRead | (int)MTL::ResourceUsageSample,
    kMGLBindlessUsageSampleReadWrite =
        (int)MTL::ResourceUsageRead | (int)MTL::ResourceUsageWrite |
        (int)MTL::ResourceUsageSample,
    kMGLBindlessStagesVF =
        (int)MTL::RenderStageVertex | (int)MTL::RenderStageFragment,
    kMGLBindlessHeapArrayCount = 5u,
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

static unsigned mglBindlessPopulateHeap(
    void *renderer, GLMContext ctx,
    uint64_t heap[kMGLBindlessHeapCapacity * kMGLBindlessHeapArrayCount],
    void *resources[kMGLBindlessHeapCapacity],
    uint32_t usages[kMGLBindlessHeapCapacity])
{
    /* Layout matches AIR mgl.BindlessHeap:
     *   [0] tex[N]   (texture2d<float, sample>)
     *   [1] smp[N]   (sampler)
     *   [2] img[N]   (texture2d<float, read_write>)
     *   [3] cube[N]  (texturecube<float, sample>)
     *   [4] dcube[N] (depthcube<float, sample>) */
    std::memset(heap, 0,
                sizeof(uint64_t) * kMGLBindlessHeapCapacity *
                    kMGLBindlessHeapArrayCount);
    uint64_t *tex_ids = heap;
    uint64_t *smp_ids = heap + kMGLBindlessHeapCapacity;
    uint64_t *img_ids = heap + kMGLBindlessHeapCapacity * 2u;
    uint64_t *cube_ids = heap + kMGLBindlessHeapCapacity * 3u;
    uint64_t *dcube_ids = heap + kMGLBindlessHeapCapacity * 4u;

    void *tex_handles[kMGLBindlessHeapCapacity];
    void *smp_handles[kMGLBindlessHeapCapacity];
    uint8_t flags[kMGLBindlessHeapCapacity];
    mglBindlessGatherResidentHandles(ctx, renderer, tex_handles, smp_handles,
                                     flags, (unsigned)kMGLBindlessHeapCapacity);

    unsigned resource_count = 0u;
    for (GLuint i = 0; i < kMGLBindlessHeapCapacity; i++) {
        MTL::Texture *mtl_tex = static_cast<MTL::Texture *>(tex_handles[i]);
        if (!mtl_tex) {
            continue;
        }
        const uint64_t tid = mglBindlessGpuIdFromTexture(mtl_tex);
        const uint64_t sid = mglBindlessGpuIdFromSampler(
            static_cast<MTL::SamplerState *>(smp_handles[i]));
        smp_ids[i] = sid;
        if (flags[i] & kMGLBindlessFlagCube) {
            cube_ids[i] = tid;
            dcube_ids[i] = tid;
        } else {
            tex_ids[i] = tid;
            img_ids[i] = tid;
        }
        if (resource_count < kMGLBindlessHeapCapacity) {
            resources[resource_count] = mtl_tex;
            usages[resource_count] =
                (flags[i] & kMGLBindlessFlagImage)
                    ? (uint32_t)kMGLBindlessUsageSampleReadWrite
                    : (uint32_t)kMGLBindlessUsageSampleRead;
            resource_count++;
        }
    }
    return resource_count;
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

    uint64_t heap[kMGLBindlessHeapCapacity * kMGLBindlessHeapArrayCount];
    void *resources[kMGLBindlessHeapCapacity];
    uint32_t usages[kMGLBindlessHeapCapacity];
    const unsigned resource_count =
        mglBindlessPopulateHeap(renderer, ctx, heap, resources, usages);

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
                encoderOwner, resources[r], usages[r],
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

extern "C" int mglRenderBindComputeBindlessHeap(void *renderer, GLMContext ctx,
                                                Program *compute_program,
                                                void *plan_void,
                                                void *temporaries)
{
    if (!ctx || !renderer || !plan_void) {
        return 0;
    }
    if (!mglBindlessStageNeedsHeap(compute_program, _COMPUTE_SHADER)) {
        return 0;
    }

    MGLRenderComputeExecutionPlan *plan =
        static_cast<MGLRenderComputeExecutionPlan *>(plan_void);
    uint64_t heap[kMGLBindlessHeapCapacity * kMGLBindlessHeapArrayCount];
    void *resources[kMGLBindlessHeapCapacity];
    uint32_t usages[kMGLBindlessHeapCapacity];
    const unsigned resource_count =
        mglBindlessPopulateHeap(renderer, ctx, heap, resources, usages);

    void *buffer = NULL;
    if (mglRenderCreateBufferWithBytes(heap, sizeof(heap), 0u, NULL, &buffer) !=
            0 ||
        !buffer) {
        return -1;
    }

    if (plan->binding_op_count + 1u + resource_count >
        MGL_RENDER_COMPUTE_EXECUTION_MAX_OPS) {
        CFRelease((CFTypeRef)buffer);
        return -1;
    }

    MGLRenderComputeBindingOp *buf_op =
        &plan->binding_ops[plan->binding_op_count++];
    std::memset(buf_op, 0, sizeof(*buf_op));
    buf_op->kind = 0u;
    buf_op->index = kMGLBindlessHeapBufferIndex;
    buf_op->offset = 0u;
    buf_op->buffer = buffer;

    for (unsigned r = 0; r < resource_count; r++) {
        MGLRenderComputeBindingOp *use_op =
            &plan->binding_ops[plan->binding_op_count++];
        std::memset(use_op, 0, sizeof(*use_op));
        use_op->kind = 4u;
        use_op->index = usages[r];
        use_op->buffer = resources[r];
    }

    if (temporaries) {
        mglRendererTemporariesAdd(temporaries, buffer);
    }
    CFRelease((CFTypeRef)buffer);
    return 0;
}
