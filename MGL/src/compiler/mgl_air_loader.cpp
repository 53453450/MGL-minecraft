/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

//------------------------------------------------------------------------------------------------
// AIR metallib -> MTL::Library -> PSO implementation using metal-cpp.
//
// This TU does not define the metal-cpp implementation macros. They belong to
// mgl_render.cpp; this file only consumes the shared declarations.
//
// This loader creates render and compute PSOs, maintains the render-pipeline
// cache, and handles optional binary-archive lookups.
//------------------------------------------------------------------------------------------------
#include "mgl_metal.h"
#include "mgl_air_loader.h"
#include "mgl_buffer_slots.h"
#include "mgl_env_flags.h"
#include "mgl_trace_log.h"

#include <atomic>
#include <dispatch/dispatch.h>
#include <cstdint>
#include <cstring>
#include <list>
#include <unordered_map>
#include <mutex>

namespace {

// The cache is process-lifetime storage. Explicit shutdown releases its Metal
// objects before clearing it, avoiding static-destruction ordering hazards.
// Callers hold their own PSO references, so eviction only drops the cache's.
// The limit stays well above the pipeline-cache owner's 256 entries so its
// evictions still hit here.
constexpr size_t kPSOCacheLimit = 1024;

struct PipelineKeyColor {
    uint32_t format;
    uint32_t write_mask;
    uint32_t src_rgb;
    uint32_t dst_rgb;
    uint32_t src_alpha;
    uint32_t dst_alpha;
    uint32_t rgb_op;
    uint32_t alpha_op;
};

struct PipelineKeyAttrib {
    uint32_t format;
    uint32_t offset;
    uint32_t stride;
    uint32_t buffer_index;
    uint32_t step_function;
    uint32_t step_rate;
};

struct PipelineKey {
    uintptr_t device;
    uintptr_t vs;
    uintptr_t fs;
    uint64_t vertex_program_instance;
    uint64_t vertex_program_generation;
    uint64_t fragment_program_instance;
    uint64_t fragment_program_generation;
    uint32_t depth_format;
    uint32_t stencil_format;
    uint32_t rasterization_enabled;
    uint32_t alpha_to_coverage_enabled;
    uint32_t alpha_to_one_enabled;
    uint32_t input_primitive_topology;
    uint32_t blending_enabled_mask;
    uint32_t raster_sample_count;
    uint32_t tessellation_partition_mode;
    uint32_t max_tessellation_factor;
    uint32_t tessellation_factor_scale_enabled;
    uint32_t tessellation_factor_format;
    uint32_t tessellation_control_point_index_type;
    uint32_t tessellation_factor_step_function;
    uint32_t tessellation_output_winding_order;
    uint8_t  color_count;
    uint8_t  attrib_count;
    size_t   hash;
    PipelineKeyColor  colors[8];
    PipelineKeyAttrib attribs[32];

    bool operator==(const PipelineKey& o) const {
        if (hash != o.hash ||
            device != o.device || vs != o.vs || fs != o.fs ||
            vertex_program_instance != o.vertex_program_instance ||
            vertex_program_generation != o.vertex_program_generation ||
            fragment_program_instance != o.fragment_program_instance ||
            fragment_program_generation != o.fragment_program_generation ||
            depth_format != o.depth_format ||
            stencil_format != o.stencil_format ||
            rasterization_enabled != o.rasterization_enabled ||
            alpha_to_coverage_enabled != o.alpha_to_coverage_enabled ||
            alpha_to_one_enabled != o.alpha_to_one_enabled ||
            input_primitive_topology != o.input_primitive_topology ||
            blending_enabled_mask != o.blending_enabled_mask ||
            raster_sample_count != o.raster_sample_count ||
            tessellation_partition_mode != o.tessellation_partition_mode ||
            max_tessellation_factor != o.max_tessellation_factor ||
            tessellation_factor_scale_enabled != o.tessellation_factor_scale_enabled ||
            tessellation_factor_format != o.tessellation_factor_format ||
            tessellation_control_point_index_type != o.tessellation_control_point_index_type ||
            tessellation_factor_step_function != o.tessellation_factor_step_function ||
            tessellation_output_winding_order != o.tessellation_output_winding_order ||
            color_count != o.color_count ||
            attrib_count != o.attrib_count) {
            return false;
        }
        if (color_count > 0 &&
            std::memcmp(colors, o.colors,
                        static_cast<size_t>(color_count) * sizeof(PipelineKeyColor)) != 0) {
            return false;
        }
        if (attrib_count > 0 &&
            std::memcmp(attribs, o.attribs,
                        static_cast<size_t>(attrib_count) * sizeof(PipelineKeyAttrib)) != 0) {
            return false;
        }
        return true;
    }
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey& k) const noexcept { return k.hash; }
};

static inline uint64_t fnv1aMixBytes(uint64_t h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

template <typename T>
static inline uint64_t fnv1aMixValue(uint64_t h, T v) {
    return fnv1aMixBytes(h, &v, sizeof(v));
}

struct PSOCacheEntry {
    void* pso;
    std::list<const PipelineKey*>::iterator lru;
};

struct PSOCache {
    std::unordered_map<PipelineKey, PSOCacheEntry, PipelineKeyHash> entries;
    std::list<const PipelineKey*> lru; // front = least recently used
};

static std::mutex &psoCacheMutex()
{
    static std::mutex *m = new std::mutex();
    return *m;
}

PSOCache& psoCache() {
    static PSOCache* cache = new PSOCache();
    return *cache;
}

PipelineKey makePipelineKey(const void* device, const void* vs, const void* fs,
                            const MGLRenderPipelineDescriptorState* d) {
    PipelineKey key{};
    key.device = reinterpret_cast<uintptr_t>(device);
    key.vs = reinterpret_cast<uintptr_t>(vs);
    key.fs = reinterpret_cast<uintptr_t>(fs);
    key.vertex_program_instance = d->vertex_program_instance;
    key.vertex_program_generation = d->vertex_program_generation;
    key.fragment_program_instance = d->fragment_program_instance;
    key.fragment_program_generation = d->fragment_program_generation;
    key.depth_format = d->depth_format;
    key.stencil_format = d->stencil_format;
    key.rasterization_enabled = d->rasterization_enabled;
    key.alpha_to_coverage_enabled = d->alpha_to_coverage_enabled;
    key.alpha_to_one_enabled = d->alpha_to_one_enabled;
    key.input_primitive_topology = d->input_primitive_topology;
    key.blending_enabled_mask = d->blending_enabled_mask;
    key.raster_sample_count = d->raster_sample_count;
    key.tessellation_partition_mode = d->tessellation_partition_mode;
    key.max_tessellation_factor = d->max_tessellation_factor;
    key.tessellation_factor_scale_enabled = d->tessellation_factor_scale_enabled;
    key.tessellation_factor_format = d->tessellation_factor_format;
    key.tessellation_control_point_index_type = d->tessellation_control_point_index_type;
    key.tessellation_factor_step_function = d->tessellation_factor_step_function;
    key.tessellation_output_winding_order = d->tessellation_output_winding_order;
    const uint32_t cc = d->color_count < 8u ? d->color_count : 8u;
    const uint32_t ac = d->attrib_count < 32u ? d->attrib_count : 32u;
    key.color_count = static_cast<uint8_t>(cc);
    key.attrib_count = static_cast<uint8_t>(ac);

    uint64_t h = 14695981039346656037ull;
    h = fnv1aMixValue(h, key.device);
    h = fnv1aMixValue(h, key.vs);
    h = fnv1aMixValue(h, key.fs);
    h = fnv1aMixValue(h, key.vertex_program_instance);
    h = fnv1aMixValue(h, key.vertex_program_generation);
    h = fnv1aMixValue(h, key.fragment_program_instance);
    h = fnv1aMixValue(h, key.fragment_program_generation);
    h = fnv1aMixValue(h, key.depth_format);
    h = fnv1aMixValue(h, key.stencil_format);
    h = fnv1aMixValue(h, key.rasterization_enabled);
    h = fnv1aMixValue(h, key.alpha_to_coverage_enabled);
    h = fnv1aMixValue(h, key.alpha_to_one_enabled);
    h = fnv1aMixValue(h, key.input_primitive_topology);
    h = fnv1aMixValue(h, key.blending_enabled_mask);
    h = fnv1aMixValue(h, key.raster_sample_count);
    h = fnv1aMixValue(h, key.tessellation_partition_mode);
    h = fnv1aMixValue(h, key.max_tessellation_factor);
    h = fnv1aMixValue(h, key.tessellation_factor_scale_enabled);
    h = fnv1aMixValue(h, key.tessellation_factor_format);
    h = fnv1aMixValue(h, key.tessellation_control_point_index_type);
    h = fnv1aMixValue(h, key.tessellation_factor_step_function);
    h = fnv1aMixValue(h, key.tessellation_output_winding_order);
    h = fnv1aMixValue(h, key.color_count);
    h = fnv1aMixValue(h, key.attrib_count);

    for (uint32_t i = 0; i < cc; ++i) {
        key.colors[i].format = d->color_format[i];
        key.colors[i].write_mask = d->color_write_mask[i];
        if (d->blending_enabled_mask & (1u << i)) {
            key.colors[i].src_rgb = d->source_rgb_blend_factor[i];
            key.colors[i].dst_rgb = d->destination_rgb_blend_factor[i];
            key.colors[i].src_alpha = d->source_alpha_blend_factor[i];
            key.colors[i].dst_alpha = d->destination_alpha_blend_factor[i];
            key.colors[i].rgb_op = d->rgb_blend_operation[i];
            key.colors[i].alpha_op = d->alpha_blend_operation[i];
        }
    }
    if (cc > 0u) {
        h = fnv1aMixBytes(h, key.colors, static_cast<size_t>(cc) * sizeof(PipelineKeyColor));
    }

    for (uint32_t i = 0; i < ac; ++i) {
        key.attribs[i].format = d->attrib_format[i];
        key.attribs[i].offset = d->attrib_offset[i];
        key.attribs[i].stride = d->attrib_stride[i];
        key.attribs[i].buffer_index = d->attrib_buffer_index[i];
        key.attribs[i].step_function = d->attrib_step_function[i];
        key.attribs[i].step_rate = d->attrib_step_rate[i];
    }
    if (ac > 0u) {
        h = fnv1aMixBytes(h, key.attribs, static_cast<size_t>(ac) * sizeof(PipelineKeyAttrib));
    }

    key.hash = static_cast<size_t>(h);
    return key;
}

void copyError(NS::Error* e, char* err, size_t errcap) {
    if (!err || errcap == 0) return;
    if (!e) {
        snprintf(err, errcap, "unknown Metal error");
        return;
    }
    const char* message = nullptr;
    if (e->localizedDescription())
        message = e->localizedDescription()->utf8String();
    const char* domain = nullptr;
    if (e->domain()) domain = e->domain()->utf8String();
    const char* reason = nullptr;
    if (e->localizedFailureReason())
        reason = e->localizedFailureReason()->utf8String();
    const char* info = nullptr;
    if (NS::Dictionary* userInfo = e->userInfo()) {
        if (NS::String* desc = userInfo->description())
            info = desc->utf8String();
    }
    if (message && message[0] && (domain || reason || info)) {
        snprintf(err, errcap,
                 "%s (domain=%s code=%ld reason=%s userInfo=%s)",
                 message, domain ? domain : "?", (long)e->code(),
                 reason && reason[0] ? reason : "-",
                 info && info[0] ? info : "-");
        return;
    }
    if (message && message[0]) {
        snprintf(err, errcap, "%s", message);
        return;
    }
    snprintf(err, errcap, "unknown Metal error (domain=%s code=%ld)",
             domain ? domain : "?", (long)e->code());
}

// MTL::PixelFormat packed depth-stencil predicate.
bool isPackedDepthStencil(uint32_t format) {
    return format == static_cast<uint32_t>(MTL::PixelFormatDepth24Unorm_Stencil8) ||
           format == static_cast<uint32_t>(MTL::PixelFormatDepth32Float_Stencil8);
}

// Normalizes depth and stencil formats when one attachment uses a packed
// format. Metal requires both attachments to reference the shared format.
void normalizeDepthStencilFormats(MGLRenderPipelineDescriptorState* desc) {
    uint32_t depth = desc->depth_format;
    uint32_t stencil = desc->stencil_format;
    if (depth == static_cast<uint32_t>(MTL::PixelFormatInvalid) ||
        stencil == static_cast<uint32_t>(MTL::PixelFormatInvalid) ||
        depth == stencil) {
        return;
    }
    const bool depthPacked = isPackedDepthStencil(depth);
    const bool stencilPacked = isPackedDepthStencil(stencil);
    if (!depthPacked && !stencilPacked) {
        return;
    }
    const uint32_t packed = stencilPacked ? stencil : depth;
    desc->depth_format = packed;
    desc->stencil_format = packed;
}

// Builds a render-pipeline descriptor from value-state. Valid color
// attachments receive their write-mask and blend state; indirect command
// buffers are enabled only when explicitly requested by the caller.
MTL::RenderPipelineDescriptor* buildRenderPipelineDescriptor(
    const MGLRenderPipelineDescriptorState* desc) {
    MTL::RenderPipelineDescriptor* rpd =
        MTL::RenderPipelineDescriptor::alloc()->init();
    if (!rpd) {
        return nullptr;
    }
    rpd->setLabel(
        NS::String::string("GLSL Pipeline", NS::UTF8StringEncoding));

    rpd->setRasterizationEnabled(desc->rasterization_enabled ? true : false);
    rpd->setAlphaToCoverageEnabled(desc->alpha_to_coverage_enabled ? true : false);
    rpd->setAlphaToOneEnabled(desc->alpha_to_one_enabled ? true : false);
    rpd->setInputPrimitiveTopology(
        (MTL::PrimitiveTopologyClass)desc->input_primitive_topology);
    if (desc->raster_sample_count > 0) {
        rpd->setRasterSampleCount(desc->raster_sample_count);
    }

    for (uint32_t i = 0; i < desc->color_count && i < 8; i++) {
        MTL::RenderPipelineColorAttachmentDescriptor* ca =
            rpd->colorAttachments()->object(i);
        ca->setPixelFormat((MTL::PixelFormat)desc->color_format[i]);
        /* Untouched (invalid-format) attachments keep Metal defaults —
         * writeMask All, blending off — exactly like the ObjC descriptor
         * that never touched them. */
        if (desc->color_format[i] !=
            static_cast<uint32_t>(MTL::PixelFormatInvalid)) {
            ca->setWriteMask((MTL::ColorWriteMask)desc->color_write_mask[i]);
            if (desc->blending_enabled_mask & (1u << i)) {
                ca->setBlendingEnabled(true);
                ca->setSourceRGBBlendFactor(
                    (MTL::BlendFactor)desc->source_rgb_blend_factor[i]);
                ca->setDestinationRGBBlendFactor(
                    (MTL::BlendFactor)desc->destination_rgb_blend_factor[i]);
                ca->setSourceAlphaBlendFactor(
                    (MTL::BlendFactor)desc->source_alpha_blend_factor[i]);
                ca->setDestinationAlphaBlendFactor(
                    (MTL::BlendFactor)desc->destination_alpha_blend_factor[i]);
                ca->setRgbBlendOperation(
                    (MTL::BlendOperation)desc->rgb_blend_operation[i]);
                ca->setAlphaBlendOperation(
                    (MTL::BlendOperation)desc->alpha_blend_operation[i]);
            }
        }
    }

    rpd->setDepthAttachmentPixelFormat((MTL::PixelFormat)desc->depth_format);
    rpd->setStencilAttachmentPixelFormat((MTL::PixelFormat)desc->stencil_format);

    if (desc->attrib_count > 0) {
        MTL::VertexDescriptor* vd = MTL::VertexDescriptor::alloc()->init();
        /* AUDIT-023: sparse GL locations leave Invalid holes (e.g. only
         * location=1 enabled).  Keep holes Invalid — do not clone another
         * attribute's buffer/offset into them (that leaked foreign vertex
         * data into unused slots).  Shader [[attribute(N)]] only references
         * bound locations; Metal accepts Invalid for the rest. */
        for (uint32_t i = 0; i < desc->attrib_count && i < 32; i++) {
            uint32_t fmt = desc->attrib_format[i];
            uint32_t off = desc->attrib_offset[i];
            uint32_t bufIdx = desc->attrib_buffer_index[i];
            uint32_t stride = desc->attrib_stride[i];
            uint32_t step = desc->attrib_step_function[i];
            uint32_t rate = desc->attrib_step_rate[i];
            /* AUDIT-019: refuse out-of-range Metal vertex buffer indices
             * before layouts()->object(bufIdx). */
            if (fmt == static_cast<uint32_t>(MTL::VertexFormatInvalid) ||
                bufIdx > (uint32_t)kMGLMaxMetalVertexBufferIndex) {
                vd->attributes()->object(i)->setFormat(
                    MTL::VertexFormatInvalid);
                continue;
            }
            vd->attributes()->object(i)->setFormat(
                (MTL::VertexFormat)fmt);
            vd->attributes()->object(i)->setOffset(off);
            vd->attributes()->object(i)->setBufferIndex(bufIdx);
            vd->layouts()->object(bufIdx)->setStride(stride);
            vd->layouts()->object(bufIdx)->setStepFunction(
                (MTL::VertexStepFunction)step);
            vd->layouts()->object(bufIdx)->setStepRate(rate);
        }
        rpd->setVertexDescriptor(vd);
        vd->release();
    }

    rpd->setTessellationPartitionMode(
        (MTL::TessellationPartitionMode)desc->tessellation_partition_mode);
    /* Metal defaults maxTessellationFactor to 64. A zero state means unset;
     * skip it to avoid passing an invalid value to Metal. */
    if (desc->max_tessellation_factor > 0) {
        rpd->setMaxTessellationFactor(desc->max_tessellation_factor);
    }
    rpd->setTessellationFactorScaleEnabled(
        desc->tessellation_factor_scale_enabled ? true : false);
    rpd->setTessellationFactorFormat(
        (MTL::TessellationFactorFormat)desc->tessellation_factor_format);
    rpd->setTessellationControlPointIndexType(
        (MTL::TessellationControlPointIndexType)
            desc->tessellation_control_point_index_type);
    rpd->setTessellationFactorStepFunction(
        (MTL::TessellationFactorStepFunction)
            desc->tessellation_factor_step_function);
    rpd->setTessellationOutputWindingOrder(
        (MTL::Winding)desc->tessellation_output_winding_order);

    return rpd;
}

MTL::MeshRenderPipelineDescriptor* buildMeshRenderPipelineDescriptor(
    const MGLRenderPipelineDescriptorState* desc) {
    MTL::MeshRenderPipelineDescriptor* mpd =
        MTL::MeshRenderPipelineDescriptor::alloc()->init();
    if (!mpd) {
        return nullptr;
    }
    mpd->setLabel(
        NS::String::string("GLSL Mesh GS Pipeline", NS::UTF8StringEncoding));
    mpd->setAlphaToCoverageEnabled(desc->alpha_to_coverage_enabled ? true : false);
    mpd->setAlphaToOneEnabled(desc->alpha_to_one_enabled ? true : false);
    if (desc->raster_sample_count > 0) {
        mpd->setRasterSampleCount(desc->raster_sample_count);
    }
    for (uint32_t i = 0; i < desc->color_count && i < 8; i++) {
        MTL::RenderPipelineColorAttachmentDescriptor* ca =
            mpd->colorAttachments()->object(i);
        ca->setPixelFormat((MTL::PixelFormat)desc->color_format[i]);
        if (desc->color_format[i] !=
            static_cast<uint32_t>(MTL::PixelFormatInvalid)) {
            ca->setWriteMask((MTL::ColorWriteMask)desc->color_write_mask[i]);
            if (desc->blending_enabled_mask & (1u << i)) {
                ca->setBlendingEnabled(true);
                ca->setSourceRGBBlendFactor(
                    (MTL::BlendFactor)desc->source_rgb_blend_factor[i]);
                ca->setDestinationRGBBlendFactor(
                    (MTL::BlendFactor)desc->destination_rgb_blend_factor[i]);
                ca->setSourceAlphaBlendFactor(
                    (MTL::BlendFactor)desc->source_alpha_blend_factor[i]);
                ca->setDestinationAlphaBlendFactor(
                    (MTL::BlendFactor)desc->destination_alpha_blend_factor[i]);
                ca->setRgbBlendOperation(
                    (MTL::BlendOperation)desc->rgb_blend_operation[i]);
                ca->setAlphaBlendOperation(
                    (MTL::BlendOperation)desc->alpha_blend_operation[i]);
            }
        }
    }
    mpd->setDepthAttachmentPixelFormat((MTL::PixelFormat)desc->depth_format);
    mpd->setStencilAttachmentPixelFormat((MTL::PixelFormat)desc->stencil_format);
    return mpd;
}

static MTL::RenderPipelineState* mglMetalRPSAsyncWait(
    MTL::Device* device, MTL::RenderPipelineDescriptor* rpd, NS::Error** err_out) {
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTL::RenderPipelineState* pso = nullptr;
    NS::Error* err = nullptr;
    device->newRenderPipelineState(
        rpd, MTL::NewRenderPipelineStateCompletionHandlerFunction{
                 [&](MTL::RenderPipelineState* s, NS::Error* e) {
                     if (s) {
                         s->retain();
                     }
                     if (e) {
                         err = (NS::Error*)e->retain();
                     }
                     pso = s;
                     dispatch_semaphore_signal(sem);
                 }});
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    dispatch_release(sem);
    if (err_out) {
        *err_out = err;
    }
    return pso;
}

// Shared PSO creation. Complete pipelines query the archive first and add a
// newly compiled state only on a miss, keeping archive updates incremental.
int createRenderPipelineInternal(
    MTL::Device* dev, MTL::Function* vsFn, MTL::Function* fsFn,
    const MGLRenderPipelineDescriptorState* desc, MTL::BinaryArchive* archive,
    void** pso_out, char* err, size_t errcap) {
    if (pso_out) *pso_out = nullptr;
    if (!dev || !vsFn || !desc || !pso_out) {
        if (err && errcap) snprintf(err, errcap, "bad args");
        return -1;
    }

    MGLRenderPipelineDescriptorState state = *desc;
    normalizeDepthStencilFormats(&state);

    PipelineKey key = makePipelineKey(dev, vsFn, fsFn, &state);
    const bool archiveEligible = archive && vsFn && fsFn;
    {
        std::lock_guard<std::mutex> lock(psoCacheMutex());
        PSOCache& cache = psoCache();
        auto it = cache.entries.find(key);
        if (it != cache.entries.end()) {
            cache.lru.splice(cache.lru.end(), cache.lru, it->second.lru);
            static_cast<MTL::RenderPipelineState*>(it->second.pso)->retain();
            *pso_out = it->second.pso;
            return 0;
        }
    }

    NS::Error* nsErr = nullptr;
    MTL::RenderPipelineState* pso = nullptr;
    const bool isMeshFn = (vsFn->functionType() == MTL::FunctionTypeMesh);
    if (isMeshFn) {
        MTL::MeshRenderPipelineDescriptor* mpd =
            buildMeshRenderPipelineDescriptor(&state);
        if (!mpd) {
            if (err && errcap) snprintf(err, errcap, "mesh descriptor alloc failed");
            return -1;
        }
        mpd->setMeshFunction(vsFn);
        if (fsFn) {
            mpd->setFragmentFunction(fsFn);
        }
        /* Mesh-without-object AIR 2.9 pipelines are cached in psoCache() in
         * memory; keep them out of MTLBinaryArchive because Apple's
         * gpuarchiver rejects serializing object-less mesh pipelines. */
        pso = dev->newRenderPipelineState(
            mpd, MTL::PipelineOptionNone, nullptr, &nsErr);
        if (!pso) {
            copyError(nsErr, err, errcap);
            mpd->release();
            return -1;
        }
        mpd->release();
    } else {
        MTL::RenderPipelineDescriptor* rpd =
            buildRenderPipelineDescriptor(&state);
        if (!rpd) {
            if (err && errcap) snprintf(err, errcap, "descriptor alloc failed");
            return -1;
        }
        rpd->setVertexFunction(vsFn);
        if (fsFn) {
            rpd->setFragmentFunction(fsFn);
        }
        /* Metal accepts incomplete render pipelines used by capture/discard
         * paths, but MTLBinaryArchive rejects either missing stage when it later
         * serializes.  Match the ObjC archive gate and keep both vertex-only and
         * fragment-only PSOs out of the archive. */
        if (archiveEligible) {
            rpd->setBinaryArchives(NS::Array::array(archive));
        }

        bool nsErrRetained = false;
        if (archiveEligible) {
            pso = dev->newRenderPipelineState(
                rpd, MTL::PipelineOptionFailOnBinaryArchiveMiss,
                nullptr, &nsErr);
        }
        const bool archiveMiss = archiveEligible && !pso;
        if (!pso) {
            nsErr = nullptr;
            /* PERF-029: async compile via completionHandler; GL waits on semaphore. */
            pso = mglMetalRPSAsyncWait(dev, rpd, &nsErr);
            nsErrRetained = (nsErr != nullptr);
        }
        if (archiveMiss && mglTraceLogIsEnabled()) {
            static std::atomic<int> s_loggedArchiveMiss{0};
            if (s_loggedArchiveMiss.exchange(1) == 0) {
                mglTraceLog("MGL TRACE: binary archive PSO miss; compiled synchronously\n");
            }
        }
        if (!pso) {
            copyError(nsErr, err, errcap);
            if (nsErrRetained) nsErr->release();
            rpd->release();
            return -1;
        }
        if (nsErrRetained) nsErr->release();
        if (archiveMiss) {
            NS::Error* addErr = nullptr;
            if (!archive->addRenderPipelineFunctions(rpd, &addErr)) {
                char addMessage[512] = {0};
                copyError(addErr, addMessage, sizeof(addMessage));
                fprintf(stderr,
                        "MGL BINARY ARCHIVE: addRenderPipeline warning: %s\n",
                        addMessage[0] ? addMessage : "unknown error");
            }
        }
        rpd->release();
    }

    {
        std::lock_guard<std::mutex> lock(psoCacheMutex());
        PSOCache& cache = psoCache();
        auto it = cache.entries.find(key);
        if (it != cache.entries.end()) {
            /* Another thread compiled the same key while this one was in
             * Metal. Keep one cache entry and return a fresh caller ref. */
            pso->release();
            static_cast<MTL::RenderPipelineState*>(it->second.pso)->retain();
            *pso_out = it->second.pso;
            return 0;
        }
        if (cache.entries.size() >= kPSOCacheLimit) {
            for (size_t n = cache.entries.size() / 4; n > 0; --n) {
                const PipelineKey* oldestKey = cache.lru.front();
                cache.lru.pop_front();
                auto oldest = cache.entries.find(*oldestKey);
                if (oldest != cache.entries.end()) {
                    static_cast<MTL::RenderPipelineState*>(oldest->second.pso)
                        ->release();
                    cache.entries.erase(oldest);
                }
            }
        }
        pso->retain(); // The cache holds a long-lived reference.
        auto inserted = cache.entries.emplace(
            key, PSOCacheEntry{pso, cache.lru.end()});
        cache.lru.push_back(&inserted.first->first);
        inserted.first->second.lru = std::prev(cache.lru.end());
    }
    *pso_out = pso; // The caller owns a reference released with mglAirRelease.
    return 0;
}

} // namespace

extern "C" {

int mglAirLoadLibrary(const void* device, const unsigned char* bytes, size_t size,
                      void** library_out, char* err, size_t errcap) {
    if (!device || !bytes || size == 0 || !library_out) {
        if (err && errcap) snprintf(err, errcap, "bad args");
        return -1;
    }
    *library_out = nullptr;
    MTL::Device* dev = static_cast<MTL::Device*>(const_cast<void*>(device));

    // Match the Objective-C path: dispatch_data_create -> newLibrary.
    dispatch_data_t data = dispatch_data_create(bytes, size, nullptr,
                                                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (!data) {
        if (err && errcap) snprintf(err, errcap, "dispatch_data_create failed");
        return -1;
    }
    NS::Error* nsErr = nullptr;
    /* PERF-029: sync newLibrary; renderer.mutex is not held by callers. */
    MTL::Library* lib = dev->newLibrary(data, &nsErr);
    dispatch_release(data);
    if (!lib) {
        copyError(nsErr, err, errcap);
        return -1;
    }
    *library_out = lib; // Owned by the caller.
    return 0;
}

int mglAirCreateRenderPipeline(const void* device, void* vs_function, void* fs_function,
                               const MGLPipelineDescriptorState* desc, void** pso_out,
                               char* err, size_t errcap) {
    if (!device || !vs_function || !desc || !pso_out) {
        if (err && errcap) snprintf(err, errcap, "bad args");
        return -1;
    }
    return createRenderPipelineInternal(
        static_cast<MTL::Device*>(const_cast<void*>(device)),
        static_cast<MTL::Function*>(vs_function),
        fs_function ? static_cast<MTL::Function*>(fs_function) : nullptr,
        desc, nullptr /* archive */, pso_out, err, errcap);
}

int mglAirCreateRenderPipelineWithArchive(
    const void* device, void* vs_function, void* fs_function,
    const MGLRenderPipelineDescriptorState* desc, void* binary_archive,
    void** pso_out, char* err, size_t errcap) {
    if (!device || !vs_function || !desc || !pso_out) {
        if (err && errcap) snprintf(err, errcap, "bad args");
        return -1;
    }
    return createRenderPipelineInternal(
        static_cast<MTL::Device*>(const_cast<void*>(device)),
        static_cast<MTL::Function*>(vs_function),
        fs_function ? static_cast<MTL::Function*>(fs_function) : nullptr,
        desc, static_cast<MTL::BinaryArchive*>(binary_archive),
        pso_out, err, errcap);
}

int mglAirCreateRenderPipelineStateAsyncWait(void* device, void* descriptor,
                                             void** pso_out, char* err,
                                             size_t errcap) {
    if (pso_out) {
        *pso_out = nullptr;
    }
    if (!device || !descriptor || !pso_out) {
        if (err && errcap) {
            snprintf(err, errcap, "bad args");
        }
        return -1;
    }
    NS::Error* nsErr = nullptr;
    MTL::RenderPipelineState* pso = mglMetalRPSAsyncWait(
        static_cast<MTL::Device*>(device),
        static_cast<MTL::RenderPipelineDescriptor*>(descriptor), &nsErr);
    if (!pso) {
        copyError(nsErr, err, errcap);
        if (nsErr) {
            nsErr->release();
        }
        return -1;
    }
    if (nsErr) {
        nsErr->release();
    }
    *pso_out = pso;
    return 0;
}

void mglAirRelease(void* obj) {
    if (obj) {
        static_cast<NS::Object*>(obj)->release();
    }
}

void mglAirLoaderShutdown(void) {
    std::lock_guard<std::mutex> lock(psoCacheMutex());
    PSOCache& cache = psoCache();
    for (auto &entry : cache.entries) {
        if (entry.second.pso) {
            static_cast<MTL::RenderPipelineState*>(entry.second.pso)->release();
        }
    }
    cache.entries.clear();
    cache.lru.clear();
}

} // extern "C"
