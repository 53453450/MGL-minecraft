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
#include "mgl_render_api_engine.h"
}

#include <cstring>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

extern "C" void *mglRenderDeviceHandle(void);
extern "C" void mglRenderAttachResidencySet(void *residency_set);
extern "C" void mglRenderDetachResidencySet(void *residency_set);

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
    std::deque<void *> retired_buffers;
    std::vector<MTL::Resource *> rw_resources;
    MTL::ResidencySet *residency_set = nullptr;
    MTL::Device *residency_device = nullptr;
    uint64_t published_epoch = 0ull;
    bool valid = false;
};

BindlessHeapCache &bindlessHeapCache()
{
    static BindlessHeapCache *s_cache = new BindlessHeapCache();
    return *s_cache;
}

} // namespace

extern "C" void mglBindlessHeapCacheShutdown(void)
{
    BindlessHeapCache &cache = bindlessHeapCache();
    MTL::ResidencySet *rset = nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.buffer) {
            CFRelease((CFTypeRef)cache.buffer);
            cache.buffer = nullptr;
        }
        for (void *oldBuf : cache.retired_buffers) {
            if (oldBuf) CFRelease((CFTypeRef)oldBuf);
        }
        cache.retired_buffers.clear();
        for (MTL::Resource *r : cache.rw_resources) {
            if (r) r->release();
        }
        cache.rw_resources.clear();
        rset = cache.residency_set;
        cache.residency_set = nullptr;
        cache.residency_device = nullptr;
        cache.published_epoch = 0ull;
        cache.valid = false;
    }
    if (rset) {
        mglRenderDetachResidencySet(rset);
        rset->endResidency();
        rset->release();
    }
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

extern "C" uint64_t mglRenderSamplerGpuResourceId(const void *mtl_sampler)
{
    if (!mtl_sampler) {
        return 0ull;
    }
    return static_cast<const MTL::SamplerState *>(mtl_sampler)->gpuResourceID()._impl;
}

extern "C" void mglBindlessPublishSnapshot(GLMContext ctx)
{
    if (!ctx) {
        return;
    }
    const uint64_t epoch = (mglBindlessResidentEpoch(ctx) << 1) | 1ull;
    uint64_t heap[kMGLBindlessHeapWordCount];
    std::memset(heap, 0, sizeof(heap));
    uint64_t *tex_ids = heap;
    uint64_t *smp_ids = heap + kMGLBindlessHeapCapacity;
    uint64_t *img_ids = heap + kMGLBindlessHeapCapacity * 2u;
    uint64_t *cube_ids = heap + kMGLBindlessHeapCapacity * 3u;
    uint64_t *dcube_ids = heap + kMGLBindlessHeapCapacity * 4u;

    void *tex_handles[kMGLBindlessHeapCapacity];
    void *smp_handles[kMGLBindlessHeapCapacity];
    uint8_t flags[kMGLBindlessHeapCapacity];
    mglBindlessGatherResidentHandles(ctx, nullptr, tex_handles, smp_handles,
                                     flags, (unsigned)kMGLBindlessHeapCapacity);

    const MTL::Allocation *allocs[kMGLBindlessHeapCapacity];
    NS::UInteger alloc_count = 0u;
    std::vector<MTL::Resource *> new_rw;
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
        if (alloc_count < kMGLBindlessHeapCapacity) {
            allocs[alloc_count++] = static_cast<const MTL::Allocation *>(mtl_tex);
        }
        if (flags[i] & kMGLBindlessFlagImage) {
            mtl_tex->retain();
            new_rw.push_back(mtl_tex);
        }
    }

    MTL::Device *dev = static_cast<MTL::Device *>(mglRenderDeviceHandle());
    BindlessHeapCache &cache = bindlessHeapCache();
    MTL::ResidencySet *created_rset = nullptr;
    MTL::ResidencySet *old_rset = nullptr;
    std::vector<MTL::Resource *> old_rw;
    void *old_to_free = nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        const bool same_bytes = cache.valid && cache.buffer &&
            std::memcmp(cache.heap, heap, sizeof(heap)) == 0;
        if (!same_bytes) {
            void *newBuf = nullptr;
            if (mglRenderCreateBufferWithBytes(
                    heap, sizeof(heap), 0u,
                    "MGL.bindless_heap", &newBuf) == 0 && newBuf) {
                if (cache.buffer) {
                    cache.retired_buffers.push_back(cache.buffer);
                    if (cache.retired_buffers.size() > 8u) {
                        old_to_free = cache.retired_buffers.front();
                        cache.retired_buffers.pop_front();
                    }
                }
                cache.buffer = newBuf;
                std::memcpy(cache.heap, heap, sizeof(heap));
                cache.valid = true;
            }
        }
        old_rw.swap(cache.rw_resources);
        cache.rw_resources = std::move(new_rw);
        cache.published_epoch = epoch;

        if (dev) {
            if (cache.residency_set && cache.residency_device != dev) {
                old_rset = cache.residency_set;
                cache.residency_set = nullptr;
                cache.residency_device = nullptr;
            }
            if (!cache.residency_set) {
                MTL::ResidencySetDescriptor *rdesc =
                    MTL::ResidencySetDescriptor::alloc()->init();
                if (rdesc) {
                    rdesc->setInitialCapacity(kMGLBindlessHeapCapacity);
                    NS::Error *rerr = nullptr;
                    cache.residency_set = dev->newResidencySet(rdesc, &rerr);
                    rdesc->release();
                    if (cache.residency_set) {
                        cache.residency_device = dev;
                        cache.residency_set->requestResidency();
                        created_rset = cache.residency_set;
                        created_rset->retain();
                    }
                }
            }
            if (cache.residency_set) {
                cache.residency_set->removeAllAllocations();
                if (alloc_count > 0u) {
                    cache.residency_set->addAllocations(allocs, alloc_count);
                }
                cache.residency_set->commit();
            }
        }
    }
    if (old_rset) {
        mglRenderDetachResidencySet(old_rset);
        old_rset->endResidency();
        old_rset->release();
    }
    if (created_rset) {
        mglRenderAttachResidencySet(created_rset);
        created_rset->release();
    }
    for (MTL::Resource *r : old_rw) {
        if (r) r->release();
    }
    if (old_to_free) {
        CFRelease((CFTypeRef)old_to_free);
    }
}

extern "C" uint64_t mglRenderBindlessEpoch(void)
{
    GLMContext ctx = static_cast<GLMContext>(mglRenderActiveContext());
    if (!ctx || mglBindlessResidentCount(ctx) == 0u) {
        return 0ull;
    }
    return (mglBindlessResidentEpoch(ctx) << 1) | 1ull;
}

extern "C" void *mglRenderBindBindlessHeap(void *renderer, void *encoder)
{
    (void)renderer;
    BindlessHeapCache &cache = bindlessHeapCache();
    void *buffer = nullptr;
    std::vector<MTL::Resource *> rw_snap;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (!cache.valid || !cache.buffer) {
            return nullptr;
        }
        buffer = cache.buffer;
        if (!cache.rw_resources.empty()) {
            rw_snap = cache.rw_resources;
            for (MTL::Resource *r : rw_snap) {
                if (r) r->retain();
            }
        }
    }
    /* Sampled bindless textures are resident queue-wide via Metal 3.2
     * MTLResidencySet (zero per-pass useResources). Keep useResources only
     * when read-write bindless storage images are active for hazard tracking. */
    if (encoder && !rw_snap.empty()) {
        auto *enc = static_cast<MTL::RenderCommandEncoder *>(encoder);
        const MTL::ResourceUsage rw_usage = static_cast<MTL::ResourceUsage>(
            kMGLBindlessUsageSampleReadWrite);
        const MTL::RenderStages stages =
            static_cast<MTL::RenderStages>(kMGLBindlessStagesVF);
        enc->useResources(
            reinterpret_cast<const MTL::Resource *const *>(rw_snap.data()),
            static_cast<NS::UInteger>(rw_snap.size()), rw_usage, stages);
    }
    for (MTL::Resource *r : rw_snap) {
        if (r) r->release();
    }
    return buffer;
}
