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
#include "mgl_render_api_v2.h"
}

#include <cstring>
#include <cstdint>
#include <mutex>

enum {
    kMGLBindlessUsageSampleRead =
        (int)MTL::ResourceUsageRead | (int)MTL::ResourceUsageSample,
    kMGLBindlessUsageSampleReadWrite =
        (int)MTL::ResourceUsageRead | (int)MTL::ResourceUsageWrite |
        (int)MTL::ResourceUsageSample,
    kMGLBindlessStagesVF =
        (int)MTL::RenderStageVertex | (int)MTL::RenderStageFragment,
    kMGLBindlessHeapArrayCount = 5u,
    kMGLBindlessHeapWordCount =
        kMGLBindlessHeapCapacity * kMGLBindlessHeapArrayCount,
};

namespace {

struct BindlessHeapCache {
    std::mutex mutex;
    uint64_t heap[kMGLBindlessHeapWordCount] = {};
    void *buffer = nullptr;
    bool valid = false;
    void *computeReadResources[kMGLBindlessHeapCapacity] = {};
    void *computeRwResources[kMGLBindlessHeapCapacity] = {};
};

BindlessHeapCache &bindlessHeapCache()
{
    static BindlessHeapCache *s_cache = new BindlessHeapCache();
    return *s_cache;
}

void releaseOldBindlessBuffer(void *oldBuffer, void *commandBuffer)
{
    if (!oldBuffer) {
        return;
    }
    if (commandBuffer) {
        void *temporaries = mglRendererTemporariesCreate();
        if (temporaries) {
            mglRendererTemporariesAdd(temporaries, oldBuffer);
            CFRelease((CFTypeRef)oldBuffer);
            mglRendererTemporariesReleaseOnCommandBuffer(temporaries,
                                                         commandBuffer);
            return;
        }
    }
    CFRelease((CFTypeRef)oldBuffer);
}

} // namespace

extern "C" void mglBindlessHeapCacheShutdown(void)
{
    BindlessHeapCache &cache = bindlessHeapCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.buffer) {
        CFRelease((CFTypeRef)cache.buffer);
        cache.buffer = nullptr;
    }
    cache.valid = false;
}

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

static void mglBindlessPopulateHeapSplit(
    void *renderer, GLMContext ctx,
    uint64_t heap[kMGLBindlessHeapWordCount],
    void *read_resources[kMGLBindlessHeapCapacity],
    unsigned *read_count_out,
    void *rw_resources[kMGLBindlessHeapCapacity],
    unsigned *rw_count_out)
{
    /* Layout matches AIR mgl.BindlessHeap:
     *   [0] tex[N]   (texture2d<float, sample>)
     *   [1] smp[N]   (sampler)
     *   [2] img[N]   (texture2d<float, read_write>)
     *   [3] cube[N]  (texturecube<float, sample>)
     *   [4] dcube[N] (depthcube<float, sample>) */
    std::memset(heap, 0, sizeof(uint64_t) * kMGLBindlessHeapWordCount);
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

    unsigned read_count = 0u;
    unsigned rw_count = 0u;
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
        if (flags[i] & kMGLBindlessFlagImage) {
            if (rw_count < kMGLBindlessHeapCapacity) {
                rw_resources[rw_count++] = mtl_tex;
            }
        } else {
            if (read_count < kMGLBindlessHeapCapacity) {
                read_resources[read_count++] = mtl_tex;
            }
        }
    }
    *read_count_out = read_count;
    *rw_count_out = rw_count;
}

static void *mglBindlessAcquireHeapBuffer(
    const uint64_t heap[kMGLBindlessHeapWordCount],
    void *commandBuffer)
{
    BindlessHeapCache &cache = bindlessHeapCache();
    void *oldBuffer = nullptr;
    void *result = nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.valid && cache.buffer &&
            std::memcmp(cache.heap, heap,
                        sizeof(uint64_t) * kMGLBindlessHeapWordCount) == 0) {
            return cache.buffer;
        }
        void *newBuf = nullptr;
        if (mglRenderCreateBufferWithBytes(
                heap, sizeof(uint64_t) * kMGLBindlessHeapWordCount, 0u,
                "MGL.bindless_heap", &newBuf) != 0 ||
            !newBuf) {
            return nullptr;
        }
        oldBuffer = cache.buffer;
        cache.buffer = newBuf;
        std::memcpy(cache.heap, heap,
                    sizeof(uint64_t) * kMGLBindlessHeapWordCount);
        cache.valid = true;
        result = cache.buffer;
    }
    if (oldBuffer) {
        releaseOldBindlessBuffer(oldBuffer, commandBuffer);
    }
    return result;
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

    uint64_t heap[kMGLBindlessHeapWordCount];
    void *read_resources[kMGLBindlessHeapCapacity];
    void *rw_resources[kMGLBindlessHeapCapacity];
    unsigned read_count = 0u;
    unsigned rw_count = 0u;
    mglBindlessPopulateHeapSplit(renderer, ctx, heap, read_resources,
                                 &read_count, rw_resources, &rw_count);

    void *commandBuffer = mglRenderCommandBufferOwnerGetCurrent(
        areas.command ? areas.command->currentCommandBufferOwner : NULL);
    void *buffer = mglBindlessAcquireHeapBuffer(heap, commandBuffer);
    if (!buffer) {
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
        if (read_count > 0u) {
            (void)mglRenderUseRenderResourcesForOwner(
                encoderOwner, read_resources, read_count,
                (uint32_t)kMGLBindlessUsageSampleRead,
                (uint32_t)kMGLBindlessStagesVF);
        }
        if (rw_count > 0u) {
            (void)mglRenderUseRenderResourcesForOwner(
                encoderOwner, rw_resources, rw_count,
                (uint32_t)kMGLBindlessUsageSampleReadWrite,
                (uint32_t)kMGLBindlessStagesVF);
        }
    }
    return rc;
}

extern "C" uint64_t mglRenderV2BindlessEpoch(void)
{
    GLMContext ctx = static_cast<GLMContext>(mglRenderV2ActiveContext());
    if (!ctx || mglBindlessResidentCount(ctx) == 0u) {
        return 0ull;
    }
    return (mglBindlessResidentEpoch(ctx) << 1) | 1ull;
}

extern "C" void mglRenderV2BindBindlessHeap(void *renderer, void *encoder)
{
    (void)renderer;
    GLMContext ctx = static_cast<GLMContext>(mglRenderV2ActiveContext());
    if (!ctx || !encoder || mglBindlessResidentCount(ctx) == 0u) {
        return;
    }
    uint64_t heap[kMGLBindlessHeapWordCount];
    void *read_resources[kMGLBindlessHeapCapacity];
    void *rw_resources[kMGLBindlessHeapCapacity];
    unsigned read_count = 0u;
    unsigned rw_count = 0u;
    mglBindlessPopulateHeapSplit(nullptr, ctx, heap, read_resources,
                                 &read_count, rw_resources, &rw_count);
    void *buffer = mglBindlessAcquireHeapBuffer(heap, nullptr);
    if (!buffer) {
        return;
    }
    auto *enc = static_cast<MTL::RenderCommandEncoder *>(encoder);
    auto *buf = static_cast<MTL::Buffer *>(buffer);
    enc->setFragmentBuffer(buf, 0u, kMGLBindlessHeapBufferIndex);
    enc->setVertexBuffer(buf, 0u, kMGLBindlessHeapBufferIndex);
    const MTL::ResourceUsage read_usage = static_cast<MTL::ResourceUsage>(
        kMGLBindlessUsageSampleRead);
    const MTL::ResourceUsage rw_usage = static_cast<MTL::ResourceUsage>(
        kMGLBindlessUsageSampleReadWrite);
    const MTL::RenderStages stages =
        static_cast<MTL::RenderStages>(kMGLBindlessStagesVF);
    if (read_count > 0u) {
        enc->useResources(
            reinterpret_cast<const MTL::Resource *const *>(read_resources),
            static_cast<NS::UInteger>(read_count), read_usage, stages);
    }
    if (rw_count > 0u) {
        enc->useResources(
            reinterpret_cast<const MTL::Resource *const *>(rw_resources),
            static_cast<NS::UInteger>(rw_count), rw_usage, stages);
    }
}

extern "C" int mglRenderBindComputeBindlessHeap(void *renderer, GLMContext ctx,
                                                Program *compute_program,
                                                void *plan_void,
                                                void *temporaries)
{
    (void)temporaries;
    if (!ctx || !renderer || !plan_void) {
        return 0;
    }
    if (!mglBindlessStageNeedsHeap(compute_program, _COMPUTE_SHADER)) {
        return 0;
    }

    MGLRenderComputeExecutionPlan *plan =
        static_cast<MGLRenderComputeExecutionPlan *>(plan_void);
    uint64_t heap[kMGLBindlessHeapWordCount];
    BindlessHeapCache &cache = bindlessHeapCache();
    unsigned read_count = 0u;
    unsigned rw_count = 0u;
    mglBindlessPopulateHeapSplit(renderer, ctx, heap,
                                 cache.computeReadResources, &read_count,
                                 cache.computeRwResources, &rw_count);

    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    void *commandBuffer = mglRenderCommandBufferOwnerGetCurrent(
        areas.command ? areas.command->currentCommandBufferOwner : NULL);
    void *buffer = mglBindlessAcquireHeapBuffer(heap, commandBuffer);
    if (!buffer) {
        return -1;
    }

    const uint32_t ops_needed =
        1u + (read_count > 0u ? 1u : 0u) + (rw_count > 0u ? 1u : 0u);
    if (plan->binding_op_count + ops_needed >
        MGL_RENDER_COMPUTE_EXECUTION_MAX_OPS) {
        return -1;
    }

    MGLRenderComputeBindingOp *buf_op =
        &plan->binding_ops[plan->binding_op_count++];
    std::memset(buf_op, 0, sizeof(*buf_op));
    buf_op->kind = 0u;
    buf_op->index = kMGLBindlessHeapBufferIndex;
    buf_op->offset = 0u;
    buf_op->buffer = buffer;

    if (read_count > 0u) {
        MGLRenderComputeBindingOp *use_op =
            &plan->binding_ops[plan->binding_op_count++];
        std::memset(use_op, 0, sizeof(*use_op));
        use_op->kind = 5u;
        use_op->index = (uint32_t)kMGLBindlessUsageSampleRead;
        use_op->bytes = cache.computeReadResources;
        use_op->length = read_count;
    }
    if (rw_count > 0u) {
        MGLRenderComputeBindingOp *use_op =
            &plan->binding_ops[plan->binding_op_count++];
        std::memset(use_op, 0, sizeof(*use_op));
        use_op->kind = 5u;
        use_op->index = (uint32_t)kMGLBindlessUsageSampleReadWrite;
        use_op->bytes = cache.computeRwResources;
        use_op->length = rw_count;
    }
    return 0;
}
