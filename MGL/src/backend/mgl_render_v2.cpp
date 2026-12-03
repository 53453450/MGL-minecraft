/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_metal.h"
#include "mgl_air_loader.h"
#include "mgl_env_flags.h"
#include "mgl_render_internal.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_draw.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_render_api_pixel.h"
#include "mgl_aux_assets.h"
#include "mgl_blit_plan.h"
#include "mgl_pso_build_ops.h"
#include "mgl_buffer_slots.h"
#include "encoder_shadow.h"

#include <cstdlib>
#include <cstring>
#include <deque>
#include <dispatch/dispatch.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

bool envFlagTrueDefault(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    if (v[0] == '0' && v[1] == '\0') return false;
    return true;
}

#ifndef MGL_PLATFORM_SHELL_SMOKE

static_assert(static_cast<uint32_t>(MGL_RENDER_V2_RES_BUFFER) == static_cast<uint32_t>(MGL_RES_BUFFER),
              "MGLRenderV2ResourceKind buffer mismatch");
static_assert(static_cast<uint32_t>(MGL_RENDER_V2_RES_TEXTURE) == static_cast<uint32_t>(MGL_RES_TEXTURE),
              "MGLRenderV2ResourceKind texture mismatch");
static_assert(static_cast<uint32_t>(MGL_RENDER_V2_RES_SAMPLER) == static_cast<uint32_t>(MGL_RES_SAMPLER),
              "MGLRenderV2ResourceKind sampler mismatch");

struct V2DepthStencilCache {
    std::mutex mutex;
    std::unordered_map<uint64_t, MTL::DepthStencilState*> states;

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& kv : states) {
            if (kv.second) kv.second->release();
        }
        states.clear();
    }
};

V2DepthStencilCache& v2DepthStencilCache() {
    static V2DepthStencilCache* instance = new V2DepthStencilCache();
    return *instance;
}

struct V2ProgramFunctions {
    MTL::Function* vs = nullptr;
    MTL::Function* fs = nullptr;
    MTL::Function* cs = nullptr;
    MTL::Function* tes = nullptr; /* post-tessellation vertex (TES) */
    MTL::Function* tcs = nullptr; /* TCS compute kernel */
    MTL::Function* object_fn = nullptr;
    MTL::Function* mesh_fn = nullptr;
    uint32_t local_size_x = 1u;
    uint32_t local_size_y = 1u;
    uint32_t local_size_z = 1u;
    uint32_t threadgroup_memory_length = 0u;
    uint32_t mesh_invocations = 1u;
    /* Tessellation program meta for native Metal path (GL 4.6 §11.2). */
    uint8_t tess_domain = 0u;       /* 0=tri, 1=quad, 2=isoline */
    uint8_t tess_spacing = 0u;      /* 0=equal, 1=frac_even, 2=frac_odd */
    uint8_t tess_winding = 0u;      /* 0=ccw, 1=cw */
    uint8_t tess_point_mode = 0u;
    uint8_t tess_has_tcs = 0u;
    uint8_t tcs_out_vertices = 0u;
    uint16_t tess_pad = 0u;
    uint32_t per_vertex_stride = 0u;
};

struct V2ProgramRegistry {
    std::mutex mutex;
    std::unordered_map<uint64_t, V2ProgramFunctions> entries;

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& kv : entries) {
            if (kv.second.vs) kv.second.vs->release();
            if (kv.second.fs) kv.second.fs->release();
            if (kv.second.cs) kv.second.cs->release();
            if (kv.second.tes) kv.second.tes->release();
            if (kv.second.tcs) kv.second.tcs->release();
            if (kv.second.object_fn) kv.second.object_fn->release();
            if (kv.second.mesh_fn) kv.second.mesh_fn->release();
        }
        entries.clear();
    }
};

V2ProgramRegistry& v2ProgramRegistry() {
    static V2ProgramRegistry* instance = new V2ProgramRegistry();
    return *instance;
}

struct V2PipelineCache {
    std::mutex mutex;
    std::unordered_map<uint64_t, MTL::RenderPipelineState*> render_psos;
    std::unordered_map<uint64_t, MTL::ComputePipelineState*> compute_psos;
    MTL::RenderPipelineState* safe_fallback_pso = nullptr;
    MTL::Library* scaled_blit_lib = nullptr;
    std::unordered_map<uint32_t, MTL::RenderPipelineState*> scaled_blit_psos;
    MTL::SamplerState* scaled_blit_samplers[2] = {nullptr, nullptr};

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& kv : render_psos) {
            if (kv.second) kv.second->release();
        }
        render_psos.clear();
        if (safe_fallback_pso) {
            safe_fallback_pso->release();
            safe_fallback_pso = nullptr;
        }
        for (auto& kv : compute_psos) {
            if (kv.second) kv.second->release();
        }
        compute_psos.clear();
        for (auto& kv : scaled_blit_psos) {
            if (kv.second) kv.second->release();
        }
        scaled_blit_psos.clear();
        for (int i = 0; i < 2; ++i) {
            if (scaled_blit_samplers[i]) {
                scaled_blit_samplers[i]->release();
                scaled_blit_samplers[i] = nullptr;
            }
        }
        if (scaled_blit_lib) {
            scaled_blit_lib->release();
            scaled_blit_lib = nullptr;
        }
    }
};

V2PipelineCache& v2PipelineCache() {
    static V2PipelineCache* instance = new V2PipelineCache();
    return *instance;
}

struct V2BinaryArchiveCache {
    std::mutex mutex;
    MTL::BinaryArchive* archive = nullptr;
    std::string path;
    bool dirty = false;

    void init(MTL::Device* device) {
        if (!device || !envFlagTrueDefault("MGL_V2_PSO_CACHE", true)) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (archive) return;
        const char* home = std::getenv("HOME");
        if (!home || !home[0]) return;
        std::string lib_dir = std::string(home) + "/Library/Caches";
        std::string mgl_dir = lib_dir + "/MGL";
        (void)::mkdir(lib_dir.c_str(), 0755);
        (void)::mkdir(mgl_dir.c_str(), 0755);
        path = mgl_dir + "/pso_v2.metallib";

        MTL::BinaryArchiveDescriptor* desc = MTL::BinaryArchiveDescriptor::alloc()->init();
        if (!desc) return;
        struct stat st {};
        const bool exists = (::stat(path.c_str(), &st) == 0 && st.st_size > 0);
        NS::Error* err = nullptr;
        if (exists) {
            NS::URL* url = NS::URL::fileURLWithPath(
                NS::String::string(path.c_str(), NS::UTF8StringEncoding));
            desc->setUrl(url);
            archive = device->newBinaryArchive(desc, &err);
        }
        if (!archive) {
            desc->setUrl(nullptr);
            err = nullptr;
            archive = device->newBinaryArchive(desc, &err);
        }
        desc->release();
        dirty = false;
    }

    MTL::BinaryArchive* retainArchive() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive) return nullptr;
        archive->retain();
        return archive;
    }

    void addRender(const MTL::RenderPipelineDescriptor* desc) {
        if (!desc) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive) return;
        NS::Error* err = nullptr;
        if (archive->addRenderPipelineFunctions(desc, &err)) {
            dirty = true;
        }
    }

    void addMesh(const MTL::MeshRenderPipelineDescriptor* desc) {
        if (!desc) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive) return;
        NS::Error* err = nullptr;
        if (archive->addMeshRenderPipelineFunctions(desc, &err)) {
            dirty = true;
        }
    }

    void addCompute(const MTL::ComputePipelineDescriptor* desc) {
        if (!desc) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!archive) return;
        NS::Error* err = nullptr;
        if (archive->addComputePipelineFunctions(desc, &err)) {
            dirty = true;
        }
    }

    void flushAndClear() {
        std::lock_guard<std::mutex> lock(mutex);
        if (archive) {
            if (dirty && !path.empty()) {
                NS::URL* url = NS::URL::fileURLWithPath(
                    NS::String::string(path.c_str(), NS::UTF8StringEncoding));
                NS::Error* err = nullptr;
                (void)archive->serializeToURL(url, &err);
            }
            archive->release();
            archive = nullptr;
        }
        dirty = false;
    }
};

V2BinaryArchiveCache& v2BinaryArchiveCache() {
    static V2BinaryArchiveCache* instance = new V2BinaryArchiveCache();
    return *instance;
}

struct V2PresentState {
    std::mutex mutex;
    std::deque<MTL::Drawable*> queue;

    void set(MTL::Drawable* d) {
        if (!d) return;
        d->retain();
        std::lock_guard<std::mutex> lock(mutex);
        queue.push_back(d);
    }

    MTL::Drawable* take() {
        std::lock_guard<std::mutex> lock(mutex);
        if (queue.empty()) return nullptr;
        MTL::Drawable* d = queue.front();
        queue.pop_front();
        return d;
    }

    void clear() {
        std::deque<MTL::Drawable*> old;
        {
            std::lock_guard<std::mutex> lock(mutex);
            old.swap(queue);
        }
        for (MTL::Drawable* d : old) {
            if (d) d->release();
        }
    }
};

V2PresentState& v2PresentState() {
    static V2PresentState* instance = new V2PresentState();
    return *instance;
}

struct V2DefaultFBState {
    std::mutex mutex;
    MTL::Texture* color = nullptr;
    MTL::Texture* depth = nullptr;
    MTL::Texture* stencil = nullptr;
    uint32_t cached_width = 0u;
    uint32_t cached_height = 0u;
    MTL::PixelFormat cached_color_format = MTL::PixelFormatBGRA8Unorm;

    void set(MTL::Texture* c, MTL::Texture* d, MTL::Texture* s) {
        if (c) c->retain();
        if (d) d->retain();
        if (s) s->retain();
        MTL::Texture* old_c = nullptr;
        MTL::Texture* old_d = nullptr;
        MTL::Texture* old_s = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            old_c = color; color = c;
            old_d = depth; depth = d;
            old_s = stencil; stencil = s;
            if (c) {
                cached_width = static_cast<uint32_t>(c->width());
                cached_height = static_cast<uint32_t>(c->height());
                cached_color_format = c->pixelFormat();
            } else if (!d && !s) {
                cached_width = 0u;
                cached_height = 0u;
            }
        }
        if (old_c) old_c->release();
        if (old_d) old_d->release();
        if (old_s) old_s->release();
    }

    void setColor(MTL::Texture* c) {
        MTL::Texture* old_c = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (color == c) return;
            if (c) {
                c->retain();
                cached_width = static_cast<uint32_t>(c->width());
                cached_height = static_cast<uint32_t>(c->height());
                cached_color_format = c->pixelFormat();
            }
            old_c = color;
            color = c;
        }
        if (old_c) old_c->release();
    }

    void snapshot(MTL::Texture*& c, MTL::Texture*& d, MTL::Texture*& s) {
        std::lock_guard<std::mutex> lock(mutex);
        c = color; if (c) c->retain();
        d = depth; if (d) d->retain();
        s = stencil; if (s) s->retain();
    }

    MTL::PixelFormat colorPixelFormat() {
        std::lock_guard<std::mutex> lock(mutex);
        return color ? color->pixelFormat() : cached_color_format;
    }

    void getSize(uint32_t* out_w, uint32_t* out_h) {
        std::lock_guard<std::mutex> lock(mutex);
        if (out_w) *out_w = color ? static_cast<uint32_t>(color->width()) : cached_width;
        if (out_h) *out_h = color ? static_cast<uint32_t>(color->height()) : cached_height;
    }

    void clear() { set(nullptr, nullptr, nullptr); }
};

V2DefaultFBState& v2DefaultFBState() {
    static V2DefaultFBState* instance = new V2DefaultFBState();
    return *instance;
}

struct V2UploadRingRegistry {
    std::mutex mutex;
    std::unordered_map<void*, uint32_t> buf_to_id;

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        buf_to_id.clear();
    }
};

V2UploadRingRegistry& v2UploadRingRegistry() {
    static V2UploadRingRegistry* instance = new V2UploadRingRegistry();
    return *instance;
}

std::atomic<uint64_t> g_v2_last_committed_tl{0u};
std::atomic<uint64_t> g_v2_last_submitted_seq{0u};
std::atomic<uint64_t> g_v2_commit_epoch{1u};
std::atomic<uint64_t> g_v2_gpu_time_us{0u};
std::atomic<uint64_t> g_v2_gpu_cb_count{0u};
std::atomic<bool> g_v2_async_encode{true};

struct V2DeferredRetireQueue {
    std::mutex mutex;
    std::vector<std::pair<uint64_t, uint32_t>> pending;

    void push(uint64_t retire_after_seq, uint32_t res_id) {
        if (res_id == MGL_RESOURCE_ID_INVALID) return;
        std::lock_guard<std::mutex> lock(mutex);
        pending.emplace_back(retire_after_seq, res_id);
    }

    void drain(MGLResourceTable* tbl, uint64_t completed_seq, bool drain_all) {
        if (!tbl) return;
        std::vector<uint32_t> ready;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (pending.empty()) return;
            size_t write = 0u;
            for (size_t i = 0u; i < pending.size(); ++i) {
                if (drain_all || pending[i].first <= completed_seq) {
                    ready.push_back(pending[i].second);
                } else {
                    if (write != i) pending[write] = pending[i];
                    ++write;
                }
            }
            pending.resize(write);
        }
        for (uint32_t rid : ready) {
            (void)mglResourceTableFreeImmediate(tbl, rid);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        pending.clear();
    }
};

V2DeferredRetireQueue& v2DeferredRetireQueue() {
    static V2DeferredRetireQueue* instance = new V2DeferredRetireQueue();
    return *instance;
}

struct V2GenFenceEntry {
    uint64_t gen = 0u;
    uint64_t need_seq = 0u;
};

static void v2BufferGenCompletedHandler(void* context,
                                        const MGLRenderCommandBufferState* state) {
    if (state && state->gpu_duration_ms > 0.0) {
        g_v2_gpu_time_us.fetch_add(
            static_cast<uint64_t>(state->gpu_duration_ms * 1000.0 + 0.5),
            std::memory_order_relaxed);
        g_v2_gpu_cb_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const uint64_t gen = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(context));
    if (gen > 0u) {
        mglRenderRecordBufferGenerationCompleted(gen);
    }
}

struct V2GenFenceQueue {
    std::mutex mutex;
    std::vector<V2GenFenceEntry> entries;

    void noteMainThreadCommitSubmitted(uint64_t commit_seq) {
        if (commit_seq == 0u) return;
        const uint64_t prev_gen = mglRenderCurrentBufferGeneration();
        (void)mglRenderAdvanceBufferGeneration();
        std::lock_guard<std::mutex> lock(mutex);
        entries.push_back(V2GenFenceEntry{prev_gen, commit_seq});
    }

    uint64_t prepareForCommit(uint64_t submitted_seq,
                              uint64_t encoded_seq,
                              bool async_mode) {
        if (!async_mode) {
            const uint64_t prev_gen = mglRenderCurrentBufferGeneration();
            (void)mglRenderAdvanceBufferGeneration();
            std::lock_guard<std::mutex> lock(mutex);
            uint64_t ready_gen = prev_gen;
            for (const V2GenFenceEntry& e : entries) {
                if (e.gen > ready_gen) ready_gen = e.gen;
            }
            entries.clear();
            return ready_gen;
        }
        uint64_t ready_gen = 0u;
        std::lock_guard<std::mutex> lock(mutex);
        size_t write = 0u;
        for (size_t i = 0u; i < entries.size(); ++i) {
            const V2GenFenceEntry& e = entries[i];
            if (e.need_seq <= encoded_seq) {
                if (e.gen > ready_gen) ready_gen = e.gen;
            } else {
                if (write != i) entries[write] = e;
                ++write;
            }
        }
        entries.resize(write);
        if (ready_gen == 0u) {
            const uint64_t prev_gen = mglRenderCurrentBufferGeneration();
            (void)mglRenderAdvanceBufferGeneration();
            entries.push_back(V2GenFenceEntry{prev_gen, submitted_seq + 1u});
        }
        return ready_gen;
    }

    void onDrainIdle() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            entries.clear();
        }
        /* Maintain the strict invariant completed < currentFrameGen so slots
         * retired after this drain cannot appear already-completed before
         * their command buffer commits and finishes on GPU. */
        const uint64_t finished_gen = mglRenderCurrentBufferGeneration();
        (void)mglRenderAdvanceBufferGeneration();
        mglRenderRecordBufferGenerationCompleted(finished_gen);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        entries.clear();
    }
};

V2GenFenceQueue& v2GenFenceQueue() {
    static V2GenFenceQueue* instance = new V2GenFenceQueue();
    return *instance;
}

struct V2DrawableRidCache {
    std::mutex mutex;
    void* last_tex = nullptr;
    uint32_t last_epoch = 0u;
    uint32_t last_rid = 0u;

    void retireAtSeq(uint64_t exact_seq) {
        uint32_t old_rid = 0u;
        const uint32_t cur_epoch = mglRenderV2RuntimeEpoch();
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (last_epoch == cur_epoch && last_rid != 0u) {
                old_rid = last_rid;
            }
            last_tex = nullptr;
            last_rid = 0u;
        }
        if (old_rid != 0u) {
            v2DeferredRetireQueue().push(exact_seq, old_rid);
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        last_tex = nullptr;
        last_epoch = 0u;
        last_rid = 0u;
    }
};

V2DrawableRidCache& v2DrawableRidCache() {
    static V2DrawableRidCache* instance = new V2DrawableRidCache();
    return *instance;
}

MTL::CompareFunction glCompareToMtl(uint32_t gl_func) {
    switch (gl_func) {
    case 0x0200: return MTL::CompareFunctionNever;
    case 0x0201: return MTL::CompareFunctionLess;
    case 0x0202: return MTL::CompareFunctionEqual;
    case 0x0203: return MTL::CompareFunctionLessEqual;
    case 0x0204: return MTL::CompareFunctionGreater;
    case 0x0205: return MTL::CompareFunctionNotEqual;
    case 0x0206: return MTL::CompareFunctionGreaterEqual;
    case 0x0207:
    default:     return MTL::CompareFunctionAlways;
    }
}

MTL::StencilOperation glStencilOpToMtl(uint32_t gl_op) {
    switch (gl_op) {
    case 0x0000: return MTL::StencilOperationZero;
    case 0x1E01: return MTL::StencilOperationReplace;
    case 0x1E02: return MTL::StencilOperationIncrementClamp;
    case 0x1E03: return MTL::StencilOperationDecrementClamp;
    case 0x150A: return MTL::StencilOperationInvert;
    case 0x8507: return MTL::StencilOperationIncrementWrap;
    case 0x8508: return MTL::StencilOperationDecrementWrap;
    case 0x1E00:
    default:     return MTL::StencilOperationKeep;
    }
}

MTL::BlendFactor glBlendFactorToMtl(uint32_t f) {
    switch (f) {
    case 0x0000: return MTL::BlendFactorZero;
    case 0x0001: return MTL::BlendFactorOne;
    case 0x0300: return MTL::BlendFactorSourceColor;
    case 0x0301: return MTL::BlendFactorOneMinusSourceColor;
    case 0x0302: return MTL::BlendFactorSourceAlpha;
    case 0x0303: return MTL::BlendFactorOneMinusSourceAlpha;
    case 0x0304: return MTL::BlendFactorDestinationAlpha;
    case 0x0305: return MTL::BlendFactorOneMinusDestinationAlpha;
    case 0x0306: return MTL::BlendFactorDestinationColor;
    case 0x0307: return MTL::BlendFactorOneMinusDestinationColor;
    case 0x0308: return MTL::BlendFactorSourceAlphaSaturated;
    case 0x8001: return MTL::BlendFactorBlendColor;
    case 0x8002: return MTL::BlendFactorOneMinusBlendColor;
    case 0x8003: return MTL::BlendFactorBlendAlpha;
    case 0x8004: return MTL::BlendFactorOneMinusBlendAlpha;
    default:     return MTL::BlendFactorOne;
    }
}

MTL::BlendOperation glBlendOpToMtl(uint32_t op) {
    switch (op) {
    case 0x800A: return MTL::BlendOperationSubtract;
    case 0x800B: return MTL::BlendOperationReverseSubtract;
    case 0x8007: return MTL::BlendOperationMin;
    case 0x8008: return MTL::BlendOperationMax;
    case 0x8006:
    default:     return MTL::BlendOperationAdd;
    }
}

uint32_t glVertexAttribTightStride(uint32_t gl_type, uint8_t size) {
    const uint32_t comps = (size >= 1u && size <= 4u) ? static_cast<uint32_t>(size) : 4u;
    switch (gl_type) {
    case 0x1400: /* GL_BYTE */
    case 0x1401: /* GL_UNSIGNED_BYTE */
        return comps * 1u;
    case 0x1402: /* GL_SHORT */
    case 0x1403: /* GL_UNSIGNED_SHORT */
    case 0x140B: /* GL_HALF_FLOAT */
        return comps * 2u;
    case 0x1404: /* GL_INT */
    case 0x1405: /* GL_UNSIGNED_INT */
    case 0x1406: /* GL_FLOAT */
    case 0x140C: /* GL_FIXED */
        return comps * 4u;
    case 0x140A: /* GL_DOUBLE */
        return comps * 8u;
    case 0x8368: /* GL_UNSIGNED_INT_2_10_10_10_REV */
    case 0x8D9F: /* GL_INT_2_10_10_10_REV */
    case 0x8C3B: /* GL_UNSIGNED_INT_10F_11F_11F_REV */
        return 4u;
    default:
        return comps * 4u;
    }
}

MTL::VertexFormat glVertexFormatToMtl(uint32_t gl_type, uint8_t size, uint8_t flags) {
    const bool normalized = (flags & (1u << 1)) != 0u;
    switch (gl_type) {
    case 0x1406: /* GL_FLOAT */
        switch (size) {
        case 1: return MTL::VertexFormatFloat;
        case 2: return MTL::VertexFormatFloat2;
        case 3: return MTL::VertexFormatFloat3;
        default: return MTL::VertexFormatFloat4;
        }
    case 0x140B: /* GL_HALF_FLOAT */
        switch (size) {
        case 1: return MTL::VertexFormatHalf;
        case 2: return MTL::VertexFormatHalf2;
        case 3: return MTL::VertexFormatHalf3;
        default: return MTL::VertexFormatHalf4;
        }
    case 0x1400: /* GL_BYTE */
        if (normalized) {
            switch (size) {
            case 1: return MTL::VertexFormatCharNormalized;
            case 2: return MTL::VertexFormatChar2Normalized;
            case 3: return MTL::VertexFormatChar3Normalized;
            default: return MTL::VertexFormatChar4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatChar;
        case 2: return MTL::VertexFormatChar2;
        case 3: return MTL::VertexFormatChar3;
        default: return MTL::VertexFormatChar4;
        }
    case 0x1401: /* GL_UNSIGNED_BYTE */
        if (normalized) {
            switch (size) {
            case 1: return MTL::VertexFormatUCharNormalized;
            case 2: return MTL::VertexFormatUChar2Normalized;
            case 3: return MTL::VertexFormatUChar3Normalized;
            default: return MTL::VertexFormatUChar4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatUChar;
        case 2: return MTL::VertexFormatUChar2;
        case 3: return MTL::VertexFormatUChar3;
        default: return MTL::VertexFormatUChar4;
        }
    case 0x1402: /* GL_SHORT */
        if (normalized) {
            switch (size) {
            case 1: return MTL::VertexFormatShortNormalized;
            case 2: return MTL::VertexFormatShort2Normalized;
            case 3: return MTL::VertexFormatShort3Normalized;
            default: return MTL::VertexFormatShort4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatShort;
        case 2: return MTL::VertexFormatShort2;
        case 3: return MTL::VertexFormatShort3;
        default: return MTL::VertexFormatShort4;
        }
    case 0x1403: /* GL_UNSIGNED_SHORT */
        if (normalized) {
            switch (size) {
            case 1: return MTL::VertexFormatUShortNormalized;
            case 2: return MTL::VertexFormatUShort2Normalized;
            case 3: return MTL::VertexFormatUShort3Normalized;
            default: return MTL::VertexFormatUShort4Normalized;
            }
        }
        switch (size) {
        case 1: return MTL::VertexFormatUShort;
        case 2: return MTL::VertexFormatUShort2;
        case 3: return MTL::VertexFormatUShort3;
        default: return MTL::VertexFormatUShort4;
        }
    case 0x1404: /* GL_INT */
        switch (size) {
        case 1: return MTL::VertexFormatInt;
        case 2: return MTL::VertexFormatInt2;
        case 3: return MTL::VertexFormatInt3;
        default: return MTL::VertexFormatInt4;
        }
    case 0x1405: /* GL_UNSIGNED_INT */
        switch (size) {
        case 1: return MTL::VertexFormatUInt;
        case 2: return MTL::VertexFormatUInt2;
        case 3: return MTL::VertexFormatUInt3;
        default: return MTL::VertexFormatUInt4;
        }
    case 0x8368: /* GL_UNSIGNED_INT_2_10_10_10_REV */
        return MTL::VertexFormatUInt1010102Normalized;
    case 0x8D9F: /* GL_INT_2_10_10_10_REV */
        return MTL::VertexFormatInt1010102Normalized;
    case 0x8C3B: /* GL_UNSIGNED_INT_10F_11F_11F_REV */
        return MTL::VertexFormatFloatRG11B10;
    default:
        return MTL::VertexFormatFloat4;
    }
}

enum class V2ShaderAttribKind : uint8_t {
    Unknown = 0,
    Float = 1,
    SInt = 2,
    UInt = 3,
};

V2ShaderAttribKind v2ClassifyShaderAttribType(MTL::DataType dt) {
    switch (dt) {
    case MTL::DataTypeInt:
    case MTL::DataTypeInt2:
    case MTL::DataTypeInt3:
    case MTL::DataTypeInt4:
    case MTL::DataTypeShort:
    case MTL::DataTypeShort2:
    case MTL::DataTypeShort3:
    case MTL::DataTypeShort4:
    case MTL::DataTypeChar:
    case MTL::DataTypeChar2:
    case MTL::DataTypeChar3:
    case MTL::DataTypeChar4:
        return V2ShaderAttribKind::SInt;
    case MTL::DataTypeUInt:
    case MTL::DataTypeUInt2:
    case MTL::DataTypeUInt3:
    case MTL::DataTypeUInt4:
    case MTL::DataTypeUShort:
    case MTL::DataTypeUShort2:
    case MTL::DataTypeUShort3:
    case MTL::DataTypeUShort4:
    case MTL::DataTypeUChar:
    case MTL::DataTypeUChar2:
    case MTL::DataTypeUChar3:
    case MTL::DataTypeUChar4:
        return V2ShaderAttribKind::UInt;
    case MTL::DataTypeFloat:
    case MTL::DataTypeFloat2:
    case MTL::DataTypeFloat3:
    case MTL::DataTypeFloat4:
    case MTL::DataTypeHalf:
    case MTL::DataTypeHalf2:
    case MTL::DataTypeHalf3:
    case MTL::DataTypeHalf4:
        return V2ShaderAttribKind::Float;
    default:
        return V2ShaderAttribKind::Unknown;
    }
}

/* OpenGL 4.6 §10.2.1 permits reading unsigned integer vertex buffers into
 * signed integer shader inputs (e.g. GL_UNSIGNED_SHORT -> ivec3 in Iris) and
 * vice versa, as well as stale float formats on integer attribute slots.
 * Metal strictly requires vertex-descriptor format signedness and integer
 * class to match the vertex function's [[attribute(i)]] DataType. */
MTL::VertexFormat v2CoerceVertexFormatForShader(MTL::VertexFormat fmt,
                                                V2ShaderAttribKind kind) {
    if (kind == V2ShaderAttribKind::SInt) {
        switch (fmt) {
        case MTL::VertexFormatUChar:
        case MTL::VertexFormatUCharNormalized:
        case MTL::VertexFormatCharNormalized:
            return MTL::VertexFormatChar;
        case MTL::VertexFormatUChar2:
        case MTL::VertexFormatUChar2Normalized:
        case MTL::VertexFormatChar2Normalized:
            return MTL::VertexFormatChar2;
        case MTL::VertexFormatUChar3:
        case MTL::VertexFormatUChar3Normalized:
        case MTL::VertexFormatChar3Normalized:
            return MTL::VertexFormatChar3;
        case MTL::VertexFormatUChar4:
        case MTL::VertexFormatUChar4Normalized:
        case MTL::VertexFormatChar4Normalized:
        case MTL::VertexFormatUChar4Normalized_BGRA:
            return MTL::VertexFormatChar4;
        case MTL::VertexFormatUShort:
        case MTL::VertexFormatUShortNormalized:
        case MTL::VertexFormatShortNormalized:
        case MTL::VertexFormatHalf:
            return MTL::VertexFormatShort;
        case MTL::VertexFormatUShort2:
        case MTL::VertexFormatUShort2Normalized:
        case MTL::VertexFormatShort2Normalized:
        case MTL::VertexFormatHalf2:
            return MTL::VertexFormatShort2;
        case MTL::VertexFormatUShort3:
        case MTL::VertexFormatUShort3Normalized:
        case MTL::VertexFormatShort3Normalized:
        case MTL::VertexFormatHalf3:
            return MTL::VertexFormatShort3;
        case MTL::VertexFormatUShort4:
        case MTL::VertexFormatUShort4Normalized:
        case MTL::VertexFormatShort4Normalized:
        case MTL::VertexFormatHalf4:
            return MTL::VertexFormatShort4;
        case MTL::VertexFormatUInt:
        case MTL::VertexFormatFloat:
            return MTL::VertexFormatInt;
        case MTL::VertexFormatUInt2:
        case MTL::VertexFormatFloat2:
            return MTL::VertexFormatInt2;
        case MTL::VertexFormatUInt3:
        case MTL::VertexFormatFloat3:
            return MTL::VertexFormatInt3;
        case MTL::VertexFormatUInt4:
        case MTL::VertexFormatFloat4:
            return MTL::VertexFormatInt4;
        default:
            return fmt;
        }
    }
    if (kind == V2ShaderAttribKind::UInt) {
        switch (fmt) {
        case MTL::VertexFormatChar:
        case MTL::VertexFormatCharNormalized:
        case MTL::VertexFormatUCharNormalized:
            return MTL::VertexFormatUChar;
        case MTL::VertexFormatChar2:
        case MTL::VertexFormatChar2Normalized:
        case MTL::VertexFormatUChar2Normalized:
            return MTL::VertexFormatUChar2;
        case MTL::VertexFormatChar3:
        case MTL::VertexFormatChar3Normalized:
        case MTL::VertexFormatUChar3Normalized:
            return MTL::VertexFormatUChar3;
        case MTL::VertexFormatChar4:
        case MTL::VertexFormatChar4Normalized:
        case MTL::VertexFormatUChar4Normalized:
        case MTL::VertexFormatUChar4Normalized_BGRA:
            return MTL::VertexFormatUChar4;
        case MTL::VertexFormatShort:
        case MTL::VertexFormatShortNormalized:
        case MTL::VertexFormatUShortNormalized:
        case MTL::VertexFormatHalf:
            return MTL::VertexFormatUShort;
        case MTL::VertexFormatShort2:
        case MTL::VertexFormatShort2Normalized:
        case MTL::VertexFormatUShort2Normalized:
        case MTL::VertexFormatHalf2:
            return MTL::VertexFormatUShort2;
        case MTL::VertexFormatShort3:
        case MTL::VertexFormatShort3Normalized:
        case MTL::VertexFormatUShort3Normalized:
        case MTL::VertexFormatHalf3:
            return MTL::VertexFormatUShort3;
        case MTL::VertexFormatShort4:
        case MTL::VertexFormatShort4Normalized:
        case MTL::VertexFormatUShort4Normalized:
        case MTL::VertexFormatHalf4:
            return MTL::VertexFormatUShort4;
        case MTL::VertexFormatInt:
        case MTL::VertexFormatFloat:
            return MTL::VertexFormatUInt;
        case MTL::VertexFormatInt2:
        case MTL::VertexFormatFloat2:
            return MTL::VertexFormatUInt2;
        case MTL::VertexFormatInt3:
        case MTL::VertexFormatFloat3:
            return MTL::VertexFormatUInt3;
        case MTL::VertexFormatInt4:
        case MTL::VertexFormatFloat4:
            return MTL::VertexFormatUInt4;
        default:
            return fmt;
        }
    }
    return fmt;
}

struct V2AutoreleaseScope {
    NS::AutoreleasePool* pool = nullptr;
    V2AutoreleaseScope() : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~V2AutoreleaseScope() {
        if (pool) pool->release();
    }
};

MTL::Texture* v2DepthOnlyColor(MTL::Device* device, uint32_t width, uint32_t height) {
    static MTL::Texture* tex = nullptr;
    static uint32_t have_w = 0u;
    static uint32_t have_h = 0u;
    if (!device || width == 0u || height == 0u) return nullptr;
    if (tex && have_w == width && have_h == height) return tex;
    if (tex) {
        tex->release();
        tex = nullptr;
    }
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
    if (!desc) return nullptr;
    desc->setTextureType(MTL::TextureType2D);
    desc->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
    desc->setWidth(width);
    desc->setHeight(height);
    desc->setStorageMode(MTL::StorageModeMemoryless);
    desc->setUsage(MTL::TextureUsageRenderTarget);
    tex = device->newTexture(desc);
    desc->release();
    have_w = width;
    have_h = height;
    return tex;
}

static std::atomic<uint64_t> g_v2_pending_wait_tl{0u};

void* v2BeginCommandBuffer(void* user) {
    if (!mglRenderV2OwnsCommit()) return nullptr;
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->v2Queue) return nullptr;
    V2AutoreleaseScope arp;
    MTL::CommandBuffer* cb = r->v2Queue->commandBuffer();
    if (cb) {
        cb->retain();
        const uint64_t wait_tl = g_v2_pending_wait_tl.exchange(0u, std::memory_order_acq_rel);
        MGLTimeline* tl = (r->v2Runtime) ? mglV2RuntimeTimeline(r->v2Runtime) : r->timeline;
        if (wait_tl > 0u && tl) {
            (void)mglTimelineEncodeWait(tl, cb, wait_tl);
        }
    }
    return cb;
}

void v2CommitCommandBuffer(void* user, void* mtl_cb) {
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!cb) return;
    V2AutoreleaseScope arp;
    if (mglRenderV2OwnsCommit()) {
        auto* r = static_cast<mgl::Renderer*>(user);
        MGLTimeline* tl = (r && r->v2Runtime) ? mglV2RuntimeTimeline(r->v2Runtime) : nullptr;
        MGLTimelineValue sig_val = 0u;
        if (tl) {
            sig_val = mglTimelineAllocValue(tl);
            if (!mglTimelineEncodeSignal(tl, cb, sig_val)) {
                sig_val = 0u;
            }
        }
        MGLMemoryPool* pool = (r && r->v2Runtime) ? mglV2RuntimeMemoryPool(r->v2Runtime) : nullptr;
        if (pool && sig_val > 0u) {
            mglMemoryPoolMarkRingFence(pool, sig_val);
        }
        MGLEncodeThread* et = (r && r->v2Runtime) ? mglV2RuntimeEncodeThread(r->v2Runtime) : nullptr;
        const MGLEncodeThreadStats et_stats = et ? mglEncodeThreadGetStats(et) : MGLEncodeThreadStats{};
        const uint64_t ready_gen = v2GenFenceQueue().prepareForCommit(
            et_stats.chunks_submitted, et_stats.chunks_encoded,
            g_v2_async_encode.load(std::memory_order_acquire));
        (void)mglRenderAddCommandBufferCompletion(
            cb, v2BufferGenCompletedHandler,
            reinterpret_cast<void*>(static_cast<uintptr_t>(ready_gen)),
            nullptr);
        cb->commit();
        const MGLTimelineValue completed_tl = tl ? mglTimelineCompletedValue(tl) : 0u;
        if (tl && sig_val > 0u) {
            mglTimelineMarkSubmitted(tl, sig_val);
            g_v2_last_committed_tl.store(sig_val, std::memory_order_release);
            mglV2RuntimeReclaim(r->v2Runtime, completed_tl);
        }
        if (r && r->v2Runtime) {
            v2DeferredRetireQueue().drain(
                mglV2RuntimeResources(r->v2Runtime), et_stats.chunks_encoded, false);
        }
    }
    cb->release();
}

const void* v2ResolveDSBlock(void* user,
                             const MGLDepthStencilKey* key,
                             const MGLBlockDepthStencil* ds_blk) {
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->device || !key) return nullptr;
    V2DepthStencilCache& cache = v2DepthStencilCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.states.find(key->hash);
        if (it != cache.states.end()) {
            return it->second;
        }
    }
    MTL::DepthStencilDescriptor* desc = MTL::DepthStencilDescriptor::alloc()->init();
    if (!desc) return nullptr;
    desc->setDepthCompareFunction(key->depth_test_enable
                                      ? glCompareToMtl(key->depth_func)
                                      : MTL::CompareFunctionAlways);
    desc->setDepthWriteEnabled(key->depth_test_enable && key->depth_write_enable);
    if (key->stencil_test_enable && ds_blk) {
        auto fillFace = [](const MGLStencilFaceDesc& f) -> MTL::StencilDescriptor* {
            MTL::StencilDescriptor* sd = MTL::StencilDescriptor::alloc()->init();
            if (!sd) return nullptr;
            sd->setStencilCompareFunction(glCompareToMtl(f.compare_func));
            sd->setStencilFailureOperation(glStencilOpToMtl(f.fail_op));
            sd->setDepthFailureOperation(glStencilOpToMtl(f.depth_fail_op));
            sd->setDepthStencilPassOperation(glStencilOpToMtl(f.pass_op));
            sd->setReadMask(f.read_mask);
            sd->setWriteMask(f.write_mask);
            return sd;
        };
        MTL::StencilDescriptor* front = fillFace(ds_blk->front);
        MTL::StencilDescriptor* back = fillFace(ds_blk->back);
        if (front) {
            desc->setFrontFaceStencil(front);
            front->release();
        }
        if (back) {
            desc->setBackFaceStencil(back);
            back->release();
        }
    }
    MTL::DepthStencilState* state = r->device->newDepthStencilState(desc);
    desc->release();
    if (!state) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.states.emplace(key->hash, state);
    if (!inserted) {
        state->release();
        return it->second;
    }
    return state;
}

static void v2SetAttachmentTexture(MTL::RenderPassAttachmentDescriptor* att,
                             MTL::Texture* tex,
                             uint32_t level,
                             uint32_t layer) {
    att->setTexture(tex);
    att->setLevel(level);
    /* glFramebufferTextureLayer's layer is an array slice, except on a 3D
     * texture where Metal selects the plane with depthPlane. */
    if (tex->textureType() == MTL::TextureType3D)
        att->setDepthPlane(layer);
    else
        att->setSlice(layer);
}

extern "C" int mglRenderV2QueryVisibility(void **buffer_out,
                                         uint32_t *mode_out,
                                         uint64_t *offset_out);

struct V2VisibilityBind {
    MTL::Buffer *buf = nullptr;
    uint32_t mode = 0u;
    uint64_t offset = 0u;
    bool active = false;
};

static V2VisibilityBind v2TakeVisibility() {
    V2VisibilityBind v;
    void *buf = nullptr;
    if (mglRenderV2QueryVisibility(&buf, &v.mode, &v.offset) == 0 && buf) {
        v.buf = static_cast<MTL::Buffer *>(buf);
        v.active = true;
    }
    return v;
}

static void v2AttachVisibility(MTL::RenderPassDescriptor *rp,
                               const V2VisibilityBind &v) {
    if (v.active && rp)
        rp->setVisibilityResultBuffer(v.buf);
}

static void v2ArmVisibility(MTL::RenderCommandEncoder *enc,
                            const V2VisibilityBind &v) {
    if (v.active && enc) {
        enc->setVisibilityResultMode(
            static_cast<MTL::VisibilityResultMode>(v.mode), v.offset);
    }
}

void* v2BeginRenderPassFB(void* user,
                          void* mtl_cb,
                          const MGLBlockFramebuffer* fb,
                          bool has_clear,
                          const MGLPayloadClear* clear_data) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!r || !r->v2Runtime || !cb || !fb) return nullptr;
    V2AutoreleaseScope arp;
    MGLResourceTable* res_tbl = mglV2RuntimeResources(r->v2Runtime);
    if (!res_tbl) return nullptr;

    MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::alloc()->init();
    if (!rp) return nullptr;

    bool has_any_attachment = false;
    uint32_t layered_len = 1u;
    const uint32_t clr_mask = (has_clear && clear_data) ? clear_data->clear_mask : 0u;

    if (fb->is_default_fbo) {
        const bool omit_def_d = (fb->is_default_fbo & 2u) != 0u;
        const bool omit_def_s = (fb->is_default_fbo & 4u) != 0u;
        MTL::Texture* def_c = nullptr;
        MTL::Texture* def_d = nullptr;
        MTL::Texture* def_s = nullptr;
        v2DefaultFBState().snapshot(def_c, def_d, def_s);
        if (fb->color[0].texture_id != MGL_RESOURCE_ID_INVALID) {
            const MGLBackendResource* res =
                mglResourceTableGetConst(res_tbl, fb->color[0].texture_id);
            if (res && res->mtl_object) {
                if (def_c) def_c->release();
                def_c = static_cast<MTL::Texture*>(res->mtl_object);
                def_c->retain();
            }
        }
        if (def_c) {
            auto* att = rp->colorAttachments()->object(0);
            att->setTexture(def_c);
            if ((clr_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) &&
                (clear_data->color_buf_mask & 1u)) {
                att->setLoadAction(MTL::LoadActionClear);
                att->setClearColor(MTL::ClearColor::Make(
                    clear_data->color[0][0], clear_data->color[0][1],
                    clear_data->color[0][2], clear_data->color[0][3]));
            } else {
                att->setLoadAction(MTL::LoadActionLoad);
            }
            att->setStoreAction(MTL::StoreActionStore);
            has_any_attachment = true;
        }
        if (def_d && !omit_def_d) {
            auto* datt = rp->depthAttachment();
            datt->setTexture(def_d);
            if (clr_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) {
                datt->setLoadAction(MTL::LoadActionClear);
                datt->setClearDepth(clear_data->depth);
            } else {
                datt->setLoadAction(MTL::LoadActionLoad);
            }
            datt->setStoreAction(MTL::StoreActionStore);
            has_any_attachment = true;
        }
        if (def_s && !omit_def_s) {
            auto* satt = rp->stencilAttachment();
            satt->setTexture(def_s);
            if (clr_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) {
                satt->setLoadAction(MTL::LoadActionClear);
                satt->setClearStencil(clear_data->stencil);
            } else {
                satt->setLoadAction(MTL::LoadActionLoad);
            }
            satt->setStoreAction(MTL::StoreActionStore);
            has_any_attachment = true;
        }
        V2VisibilityBind vis;
        if (has_any_attachment) vis = v2TakeVisibility();
        v2AttachVisibility(rp, vis);
        MTL::RenderCommandEncoder* enc = has_any_attachment ? cb->renderCommandEncoder(rp) : nullptr;
        if (enc) {
            enc->retain();
            v2ArmVisibility(enc, vis);
        }
        rp->release();
        if (def_c) def_c->release();
        if (def_d) def_d->release();
        if (def_s) def_s->release();
        return enc;
    }

    for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
        if ((fb->color_attachment_mask & (1u << i)) == 0u) continue;
        MGLResourceId tex_id = fb->color[i].texture_id;
        if (tex_id == MGL_RESOURCE_ID_INVALID) continue;
        const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, tex_id);
        if (!res || !res->mtl_object) continue;
        auto* att = rp->colorAttachments()->object(i);
        auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
        v2SetAttachmentTexture(att, tex, fb->color[i].level, fb->color[i].layer);
        if (fb->color[i].layered && tex->textureType() != MTL::TextureType3D) {
            uint32_t n = static_cast<uint32_t>(tex->arrayLength());
            if (tex->textureType() == MTL::TextureTypeCube) n = 6u;
            else if (tex->textureType() == MTL::TextureTypeCubeArray) n *= 6u;
            if (n > layered_len) layered_len = n;
        }
        if ((clr_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) &&
            (clear_data->color_buf_mask & (1u << i))) {
            att->setLoadAction(MTL::LoadActionClear);
            att->setClearColor(MTL::ClearColor::Make(
                clear_data->color[i][0], clear_data->color[i][1],
                clear_data->color[i][2], clear_data->color[i][3]));
        } else {
            att->setLoadAction(MTL::LoadActionLoad);
        }
        att->setStoreAction((fb->color[i].pad[0] & 1u)
                                ? MTL::StoreActionDontCare
                                : MTL::StoreActionStore);
        has_any_attachment = true;
    }

    if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->depth.texture_id);
        if (res && res->mtl_object) {
            auto* datt = rp->depthAttachment();
            auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
            v2SetAttachmentTexture(datt, tex, fb->depth.level, fb->depth.layer);
            if (clr_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) {
                datt->setLoadAction(MTL::LoadActionClear);
                datt->setClearDepth(clear_data->depth);
            } else {
                datt->setLoadAction(MTL::LoadActionLoad);
            }
            datt->setStoreAction((fb->depth.pad[0] & 1u)
                                     ? MTL::StoreActionDontCare
                                     : MTL::StoreActionStore);
            has_any_attachment = true;
        }
    }

    if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->stencil.texture_id);
        if (res && res->mtl_object) {
            auto* satt = rp->stencilAttachment();
            auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
            v2SetAttachmentTexture(satt, tex, fb->stencil.level, fb->stencil.layer);
            if (clr_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) {
                satt->setLoadAction(MTL::LoadActionClear);
                satt->setClearStencil(clear_data->stencil);
            } else {
                satt->setLoadAction(MTL::LoadActionLoad);
            }
            satt->setStoreAction((fb->stencil.pad[0] & 1u)
                                     ? MTL::StoreActionDontCare
                                     : MTL::StoreActionStore);
            has_any_attachment = true;
        }
    }

    if (has_any_attachment && fb->color_attachment_mask == 0u && r->device) {
        MTL::Texture* dummy = v2DepthOnlyColor(r->device, fb->width, fb->height);
        if (dummy) {
            auto* att = rp->colorAttachments()->object(0);
            att->setTexture(dummy);
            att->setLoadAction(MTL::LoadActionDontCare);
            att->setStoreAction(MTL::StoreActionDontCare);
        }
    }

    if (layered_len > 1u)
        rp->setRenderTargetArrayLength(layered_len);

    V2VisibilityBind vis;
    if (has_any_attachment) vis = v2TakeVisibility();
    v2AttachVisibility(rp, vis);

    MTL::RenderCommandEncoder* enc = nullptr;
    if (has_any_attachment) {
        enc = cb->renderCommandEncoder(rp);
        if (enc) {
            enc->retain();
            v2ArmVisibility(enc, vis);
        }
    }
    rp->release();
    return enc;
}

void* v2BeginComputePass(void* /*user*/, void* mtl_cb) {
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!cb) return nullptr;
    V2AutoreleaseScope arp;
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    if (enc) enc->retain();
    return enc;
}

void* v2BeginBlitPass(void* /*user*/, void* mtl_cb) {
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!cb) return nullptr;
    V2AutoreleaseScope arp;
    MTL::BlitCommandEncoder* enc = cb->blitCommandEncoder();
    if (enc) enc->retain();
    return enc;
}

/* Emulated multisample storage is a texture2d_array: slice = sample.
 * A render pass attaches only the base slice, so the other samples stay
 * empty and texelFetch(sampler, P, sample) reads zeros. */
struct V2PendingMSPlanes {
    MTL::CommandBuffer* cb = nullptr;
    MTL::Texture* tex = nullptr;
    uint32_t base_slice = 0;
    uint32_t samples = 1;
};
static V2PendingMSPlanes g_v2_pending_ms;

void v2NoteEmulatedMSColor(void* command_buffer,
                         const void* texture,
                         uint32_t base_slice,
                         uint32_t samples) {
    g_v2_pending_ms = {};
    auto* tex = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(texture));
    if (!command_buffer || !tex || samples <= 1u) return;
    if (tex->textureType() != MTL::TextureType2DArray) return;
    if (base_slice >= tex->arrayLength()) return;
    g_v2_pending_ms.cb = static_cast<MTL::CommandBuffer*>(command_buffer);
    g_v2_pending_ms.tex = tex;
    g_v2_pending_ms.base_slice = base_slice;
    g_v2_pending_ms.samples = samples;
}

void v2FlushEmulatedMSColor(void* command_buffer) {
    V2PendingMSPlanes pending = g_v2_pending_ms;
    g_v2_pending_ms = {};
    if (!pending.tex || !pending.cb || pending.cb != command_buffer) return;
    uint32_t count = pending.samples;
    if (pending.base_slice >= pending.tex->arrayLength()) return;
    if (pending.base_slice + count > pending.tex->arrayLength())
        count = (uint32_t)pending.tex->arrayLength() - pending.base_slice;
    if (count <= 1u) return;
    MTL::BlitCommandEncoder* enc = pending.cb->blitCommandEncoder();
    if (!enc) return;
    const NS::UInteger w = pending.tex->width();
    const NS::UInteger h = pending.tex->height();
    for (uint32_t s = 1; s < count; ++s) {
        enc->copyFromTexture(pending.tex, pending.base_slice, 0u,
                             MTL::Origin::Make(0, 0, 0),
                             MTL::Size::Make(w, h, 1),
                             pending.tex, pending.base_slice + s, 0u,
                             MTL::Origin::Make(0, 0, 0));
    }
    enc->endEncoding();
    enc->release();
}

void v2EndPass(void* /*user*/, MGLPassKind kind, void* mtl_encoder) {
    if (!mtl_encoder) return;
    V2AutoreleaseScope arp;
    switch (kind) {
    case MGL_PASS_RENDER: {
        auto* enc = static_cast<MTL::RenderCommandEncoder*>(mtl_encoder);
        enc->endEncoding();
        enc->release();
        break;
    }
    case MGL_PASS_COMPUTE: {
        auto* enc = static_cast<MTL::ComputeCommandEncoder*>(mtl_encoder);
        enc->endEncoding();
        enc->release();
        break;
    }
    case MGL_PASS_BLIT: {
        auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_encoder);
        enc->endEncoding();
        enc->release();
        break;
    }
    case MGL_PASS_NONE:
    default:
        break;
    }
}

void v2EmitBarrier(void* /*user*/,
                   MGLPassKind kind,
                   void* mtl_encoder,
                   bool buffers,
                   bool textures) {
    if (!mtl_encoder || (!buffers && !textures)) return;
    MTL::BarrierScope scope = static_cast<MTL::BarrierScope>(0);
    if (buffers) scope |= MTL::BarrierScopeBuffers;
    if (textures) scope |= MTL::BarrierScopeTextures;
    if (kind == MGL_PASS_RENDER) {
        const MTL::RenderStages stages =
            MTL::RenderStageVertex | MTL::RenderStageFragment |
            MTL::RenderStageObject | MTL::RenderStageMesh;
        static_cast<MTL::RenderCommandEncoder*>(mtl_encoder)->memoryBarrier(
            scope, stages, stages);
    } else if (kind == MGL_PASS_COMPUTE) {
        static_cast<MTL::ComputeCommandEncoder*>(mtl_encoder)->memoryBarrier(scope);
    }
}

void v2BlitCopyBuffer(void* /*user*/,
                      void* mtl_blit_encoder,
                      const void* src_mtl,
                      uint64_t src_off,
                      const void* dst_mtl,
                      uint64_t dst_off,
                      uint64_t size) {
    if (!mtl_blit_encoder || !src_mtl || !dst_mtl || size == 0u) return;
    auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
    enc->copyFromBuffer(static_cast<const MTL::Buffer*>(src_mtl),
                        static_cast<NS::UInteger>(src_off),
                        const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(dst_mtl)),
                        static_cast<NS::UInteger>(dst_off),
                        static_cast<NS::UInteger>(size));
}

void v2BlitUpdateTexture(void* /*user*/,
                         void* mtl_blit_encoder,
                         const void* src_buf_mtl,
                         uint64_t src_off,
                         uint32_t bytes_per_row,
                         uint32_t bytes_per_image,
                         const void* dst_tex_mtl,
                         uint32_t level,
                         uint32_t slice,
                         uint32_t x,
                         uint32_t y,
                         uint32_t z,
                         uint32_t w,
                         uint32_t h,
                         uint32_t d) {
    if (!mtl_blit_encoder || !src_buf_mtl || !dst_tex_mtl || w == 0u || h == 0u || d == 0u) return;
    auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
    enc->copyFromBuffer(static_cast<const MTL::Buffer*>(src_buf_mtl),
                        static_cast<NS::UInteger>(src_off),
                        static_cast<NS::UInteger>(bytes_per_row),
                        static_cast<NS::UInteger>(bytes_per_image),
                        MTL::Size::Make(w, h, d),
                        const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(dst_tex_mtl)),
                        static_cast<NS::UInteger>(slice),
                        static_cast<NS::UInteger>(level),
                        MTL::Origin::Make(x, y, z));
}

void v2BlitGenerateMipmaps(void* /*user*/,
                           void* mtl_blit_encoder,
                           const void* tex_mtl) {
    if (!mtl_blit_encoder || !tex_mtl) return;
    auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
    enc->generateMipmaps(const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(tex_mtl)));
}

struct V2ScaledBlitParams {
    float uvRect[4];
    float forceOpaqueAlpha;
    float _align_pad[3];
    float _padding[4];
};
static_assert(sizeof(V2ScaledBlitParams) == 48u, "MSL float3 alignment");

MTL::RenderPipelineState* v2GetScaledBlitPSO(MTL::Device* device,
                                             MTL::PixelFormat dst_format) {
    if (!device || dst_format == MTL::PixelFormatInvalid) return nullptr;
    const uint32_t fmt_key = static_cast<uint32_t>(dst_format);
    V2PipelineCache& cache = v2PipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.scaled_blit_psos.find(fmt_key);
        if (it != cache.scaled_blit_psos.end()) return it->second;
    }

    MTL::Library* lib = nullptr;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.scaled_blit_lib) {
            lib = cache.scaled_blit_lib;
            lib->retain();
        }
    }
    if (!lib) {
        const MGLAuxShaderAsset* asset = mglAuxShaderAssetFind("scaled_blit");
        if (!asset || !asset->data || asset->size == 0u) return nullptr;
        dispatch_data_t dd = dispatch_data_create(
            asset->data, asset->size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        if (!dd) return nullptr;
        NS::Error* err = nullptr;
        lib = device->newLibrary(dd, &err);
        dispatch_release(dd);
        if (!lib) return nullptr;
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (!cache.scaled_blit_lib) {
            cache.scaled_blit_lib = lib;
            cache.scaled_blit_lib->retain();
        }
    }

    MTL::Function* vs = lib->newFunction(
        NS::String::string("mgl_scaled_blit_vs", NS::UTF8StringEncoding));
    MTL::Function* fs = lib->newFunction(
        NS::String::string("mgl_scaled_blit_fs", NS::UTF8StringEncoding));
    lib->release();
    if (!vs || !fs) {
        if (vs) vs->release();
        if (fs) fs->release();
        return nullptr;
    }

    MTL::RenderPipelineDescriptor* desc =
        MTL::RenderPipelineDescriptor::alloc()->init();
    if (!desc) {
        vs->release();
        fs->release();
        return nullptr;
    }
    desc->setVertexFunction(vs);
    desc->setFragmentFunction(fs);
    desc->setRasterSampleCount(1u);
    auto* ca = desc->colorAttachments()->object(0);
    ca->setPixelFormat(dst_format);
    ca->setBlendingEnabled(false);
    ca->setWriteMask(MTL::ColorWriteMaskAll);

    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso = device->newRenderPipelineState(desc, &err);
    desc->release();
    vs->release();
    fs->release();
    if (!pso) return nullptr;

    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.scaled_blit_psos.emplace(fmt_key, pso);
    if (!inserted) {
        pso->release();
        return it->second;
    }
    return pso;
}

MTL::SamplerState* v2GetScaledBlitSampler(MTL::Device* device, bool nearest) {
    if (!device) return nullptr;
    const int idx = nearest ? 0 : 1;
    V2PipelineCache& cache = v2PipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.scaled_blit_samplers[idx]) return cache.scaled_blit_samplers[idx];
    }
    MTL::SamplerDescriptor* sd = MTL::SamplerDescriptor::alloc()->init();
    if (!sd) return nullptr;
    const MTL::SamplerMinMagFilter f = nearest
        ? MTL::SamplerMinMagFilterNearest
        : MTL::SamplerMinMagFilterLinear;
    sd->setMinFilter(f);
    sd->setMagFilter(f);
    sd->setMipFilter(MTL::SamplerMipFilterNotMipmapped);
    sd->setSAddressMode(MTL::SamplerAddressModeClampToEdge);
    sd->setTAddressMode(MTL::SamplerAddressModeClampToEdge);
    MTL::SamplerState* smp = device->newSamplerState(sd);
    sd->release();
    if (!smp) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.scaled_blit_samplers[idx]) {
        smp->release();
        return cache.scaled_blit_samplers[idx];
    }
    cache.scaled_blit_samplers[idx] = smp;
    return smp;
}

void v2BlitFramebufferCB(void* user,
                         void* mtl_cb,
                         const void* src_tex_mtl,
                         const void* dst_tex_mtl,
                         const MGLPayloadBlit* blit) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* cb = static_cast<MTL::CommandBuffer*>(mtl_cb);
    if (!r || !r->device || !cb || !blit) return;
    V2AutoreleaseScope arp;

    const bool src_is_default =
        ((blit->mask & (1u << 24)) != 0u) || (src_tex_mtl == nullptr);
    const bool dst_is_default =
        ((blit->mask & (1u << 25)) != 0u) || (dst_tex_mtl == nullptr);

    MTL::Texture* def_c = nullptr;
    MTL::Texture* def_d = nullptr;
    MTL::Texture* def_s = nullptr;
    if (src_is_default || dst_is_default) {
        v2DefaultFBState().snapshot(def_c, def_d, def_s);
    }
    const MTL::Texture* src = src_tex_mtl
        ? static_cast<const MTL::Texture*>(src_tex_mtl)
        : def_c;
    MTL::Texture* dst = dst_tex_mtl
        ? const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(dst_tex_mtl))
        : def_c;

    if (src && dst) {
        const uint32_t src_tex_w = static_cast<uint32_t>(src->width());
        const uint32_t src_tex_h = static_cast<uint32_t>(src->height());
        const uint32_t dst_tex_w = static_cast<uint32_t>(dst->width());
        const uint32_t dst_tex_h = static_cast<uint32_t>(dst->height());
        MGLBlitAxis axis_x = {
            static_cast<double>(blit->src_x0), static_cast<double>(blit->src_x1),
            static_cast<double>(blit->dst_x0), static_cast<double>(blit->dst_x1)
        };
        MGLBlitAxis axis_y = {
            static_cast<double>(blit->src_y0), static_cast<double>(blit->src_y1),
            static_cast<double>(blit->dst_y0), static_cast<double>(blit->dst_y1)
        };
        if (src_tex_w > 0u && src_tex_h > 0u && dst_tex_w > 0u && dst_tex_h > 0u &&
            mglClipBlitAxis(&axis_x, static_cast<double>(src_tex_w), static_cast<double>(dst_tex_w)) &&
            mglClipBlitAxis(&axis_y, static_cast<double>(src_tex_h), static_cast<double>(dst_tex_h))) {
            const int needs_fmt_or_opaque =
                (src->pixelFormat() != dst->pixelFormat() ||
                 src->sampleCount() != dst->sampleCount() ||
                 dst_is_default) ? 1 : 0;
            MGLRenderBlitFramebufferPlan plan{};
            if (mglRenderBlitFramebufferPlan(
                    axis_x.src0, axis_x.src1, axis_y.src0, axis_y.src1,
                    axis_x.dst0, axis_x.dst1, axis_y.dst0, axis_y.dst1,
                    src_tex_w, src_tex_h, dst_tex_w, dst_tex_h,
                    needs_fmt_or_opaque, 0, 0, &plan) == 0) {
                const int src_gl_order = src_is_default ? 0 : 1;
                const int dst_gl_order = dst_is_default ? 0 : 1;
                mglRenderBlitPlanApplyStorageOrder(&plan, src_gl_order, dst_gl_order);

                if (!plan.needs_scaled_blit && !dst_is_default &&
                    src->pixelFormat() == dst->pixelFormat() &&
                    src->sampleCount() == dst->sampleCount() &&
                    plan.copy_w > 0 && plan.copy_h > 0) {
                    MTL::BlitCommandEncoder* benc = cb->blitCommandEncoder();
                    if (benc) {
                        benc->copyFromTexture(
                            src, 0u, 0u,
                            MTL::Origin::Make(plan.copy_src_x, plan.src_metal_y, 0u),
                            MTL::Size::Make(plan.copy_w, plan.copy_h, 1u),
                            dst, 0u, 0u,
                            MTL::Origin::Make(plan.copy_dst_x, plan.dst_metal_y, 0u));
                        benc->endEncoding();
                    }
                } else {
                    MTL::RenderPipelineState* pso =
                        v2GetScaledBlitPSO(r->device, dst->pixelFormat());
                    const bool nearest = (blit->filter != 0x2601u /* GL_LINEAR */);
                    MTL::SamplerState* smp =
                        v2GetScaledBlitSampler(r->device, nearest);
                    if (pso && smp) {
                        double uv_src_min_y = plan.src_min_y;
                        double uv_src_max_y = plan.src_max_y;
                        int uv_src_y_forward = plan.src_y_forward ? 1 : 0;
                        int uv_dst_y_forward = plan.dst_y_forward ? 1 : 0;
                        if (src_gl_order) {
                            uv_src_min_y = static_cast<double>(src_tex_h) - plan.src_max_y;
                            uv_src_max_y = static_cast<double>(src_tex_h) - plan.src_min_y;
                            uv_src_y_forward = !uv_src_y_forward;
                        }
                        if (dst_gl_order) {
                            uv_dst_y_forward = !uv_dst_y_forward;
                        }
                        MGLRenderScaledBlitUVs uvs{};
                        mglRenderScaledBlitUVs(
                            src_tex_w, src_tex_h,
                            plan.src_min_x, plan.src_max_x,
                            uv_src_min_y, uv_src_max_y,
                            plan.src_x_forward ? 1 : 0, uv_src_y_forward,
                            plan.dst_x_forward ? 1 : 0, uv_dst_y_forward, &uvs);
                        V2ScaledBlitParams params{};
                        params.uvRect[0] = uvs.uv_left;
                        params.uvRect[1] = uvs.uv_top;
                        params.uvRect[2] = uvs.uv_right;
                        params.uvRect[3] = uvs.uv_bottom;
                        params.forceOpaqueAlpha = dst_is_default ? 1.0f : 0.0f;

                        MGLRenderBlitScissorRect srect{};
                        mglRenderBlitScissorRect(
                            plan.dst_min_x, plan.dst_max_x,
                            plan.scaled_dst_metal_y, plan.dst_h,
                            dst_tex_w, dst_tex_h, &srect);
                        if (srect.x1 > srect.x0 && srect.y1 > srect.y0) {
                            const bool full_dst =
                                (srect.x0 == 0 && srect.y0 == 0 &&
                                 static_cast<uint32_t>(srect.x1) == dst_tex_w &&
                                 static_cast<uint32_t>(srect.y1) == dst_tex_h);
                            MTL::RenderPassDescriptor* rp =
                                MTL::RenderPassDescriptor::alloc()->init();
                            if (rp) {
                                auto* ca = rp->colorAttachments()->object(0);
                                ca->setTexture(dst);
                                ca->setLevel(0u);
                                ca->setSlice(0u);
                                ca->setLoadAction(full_dst ? MTL::LoadActionDontCare
                                                           : MTL::LoadActionLoad);
                                ca->setStoreAction(MTL::StoreActionStore);
                                MTL::RenderCommandEncoder* renc = cb->renderCommandEncoder(rp);
                                if (renc) {
                                    MGLEncoderShadow bshadow{};
                                    mglEncoderShadowReset(&bshadow, renc);
                                    mglEncoderShadowSetPSO(&bshadow, pso);
                                    renc->setVertexBytes(&params, sizeof(params), 0u);
                                    renc->setFragmentBytes(&params, sizeof(params), 0u);
                                    renc->setFragmentTexture(src, 0u);
                                    renc->setFragmentSamplerState(smp, 0u);
                                    MTL::Viewport vp{
                                        plan.dst_min_x, plan.scaled_dst_metal_y,
                                        plan.dst_w, plan.dst_h, 0.0, 1.0
                                    };
                                    renc->setViewport(vp);
                                    MTL::ScissorRect sc{
                                        static_cast<NS::UInteger>(srect.x0),
                                        static_cast<NS::UInteger>(srect.y0),
                                        static_cast<NS::UInteger>(srect.x1 - srect.x0),
                                        static_cast<NS::UInteger>(srect.y1 - srect.y0)
                                    };
                                    renc->setScissorRect(sc);
                                    mglEncoderShadowDrawPrimitives(
                                        &bshadow, 4u /* MTLPrimitiveTypeTriangleStrip */,
                                        0u, 4u, 1u, 0u);
                                    renc->endEncoding();
                                }
                                rp->release();
                            }
                        }
                    }
                }
            }
        }
    }

    if (def_c) def_c->release();
    if (def_d) def_d->release();
    if (def_s) def_s->release();
}

void v2BlitFramebuffer(void* /*user*/,
                       void* mtl_blit_encoder,
                       const void* src_tex_mtl,
                       const void* dst_tex_mtl,
                       const MGLPayloadBlit* blit) {
    if (!mtl_blit_encoder || !blit) return;
    MTL::Texture* def_c = nullptr;
    MTL::Texture* def_d = nullptr;
    MTL::Texture* def_s = nullptr;
    const MTL::Texture* src = static_cast<const MTL::Texture*>(src_tex_mtl);
    MTL::Texture* dst = const_cast<MTL::Texture*>(static_cast<const MTL::Texture*>(dst_tex_mtl));
    if (!src || !dst) {
        v2DefaultFBState().snapshot(def_c, def_d, def_s);
        if (!src) src = def_c;
        if (!dst) dst = def_c;
    }
    if (src && dst &&
        src->pixelFormat() == dst->pixelFormat() &&
        src->sampleCount() == dst->sampleCount()) {
        const int32_t sw = blit->src_x1 - blit->src_x0;
        const int32_t sh = blit->src_y1 - blit->src_y0;
        const int32_t dw = blit->dst_x1 - blit->dst_x0;
        const int32_t dh = blit->dst_y1 - blit->dst_y0;
        if (sw > 0 && sh > 0 && sw == dw && sh == dh &&
            blit->src_x0 >= 0 && blit->src_y0 >= 0 &&
            blit->dst_x0 >= 0 && blit->dst_y0 >= 0 &&
            static_cast<NS::UInteger>(blit->src_x0 + sw) <= src->width() &&
            static_cast<NS::UInteger>(blit->src_y0 + sh) <= src->height() &&
            static_cast<NS::UInteger>(blit->dst_x0 + dw) <= dst->width() &&
            static_cast<NS::UInteger>(blit->dst_y0 + dh) <= dst->height()) {
            auto* enc = static_cast<MTL::BlitCommandEncoder*>(mtl_blit_encoder);
            enc->copyFromTexture(src, 0u, 0u,
                                 MTL::Origin::Make(blit->src_x0, blit->src_y0, 0u),
                                 MTL::Size::Make(sw, sh, 1u),
                                 dst, 0u, 0u,
                                 MTL::Origin::Make(blit->dst_x0, blit->dst_y0, 0u));
        }
    }
    if (def_c) def_c->release();
    if (def_d) def_d->release();
    if (def_s) def_s->release();
}

extern "C" void* mglRenderPassDiscardStubFragmentFunction(uint32_t value_class);
extern "C" uint32_t mglRenderMetalPixelFormatValueClass(uint32_t pixel_format);

/* AGX drops vertex image stores when rasterization is off, and Metal
 * rejects that mode unless the vertex return type is void. Keep
 * rasterization on and attach the same empty fragment function the
 * legacy path uses. Color writes stay masked off. */
static MTL::Function* v2DiscardStubForFormat(MTL::PixelFormat fmt) {
    if (fmt == MTL::PixelFormatInvalid)
        fmt = MTL::PixelFormatBGRA8Unorm;
    return static_cast<MTL::Function*>(mglRenderPassDiscardStubFragmentFunction(
        mglRenderMetalPixelFormatValueClass(static_cast<uint32_t>(fmt))));
}

static void v2ForceNoColorWrite(MTL::RenderPipelineColorAttachmentDescriptorArray* colors) {
    if (!colors) return;
    for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i)
        colors->object(i)->setWriteMask(MTL::ColorWriteMaskNone);
}

void applyBlendAttachment(MTL::RenderPipelineColorAttachmentDescriptor* ca,
                          const MGLAttachmentBlendDesc& ab) {
    ca->setBlendingEnabled(ab.enable != 0u);
    ca->setWriteMask(static_cast<MTL::ColorWriteMask>(ab.write_mask));
    if (ab.enable != 0u) {
        ca->setRgbBlendOperation(glBlendOpToMtl(ab.op_rgb));
        ca->setAlphaBlendOperation(glBlendOpToMtl(ab.op_alpha));
        ca->setSourceRGBBlendFactor(glBlendFactorToMtl(ab.src_rgb));
        ca->setDestinationRGBBlendFactor(glBlendFactorToMtl(ab.dst_rgb));
        ca->setSourceAlphaBlendFactor(glBlendFactorToMtl(ab.src_alpha));
        ca->setDestinationAlphaBlendFactor(glBlendFactorToMtl(ab.dst_alpha));
    }
}

const void* v2ResolvePSOBlocks(void* user,
                               const MGLPsoKey* key,
                               const MGLBlockProgram* prog,
                               const MGLBlockVertexInput* vtx,
                               const MGLBlockFramebuffer* fb,
                               const MGLBlockBlend* blend,
                               bool is_mesh_gs) {
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->device || !key || !prog) return nullptr;

    V2PipelineCache& cache = v2PipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.render_psos.find(key->hash);
        if (it != cache.render_psos.end()) {
            return it->second;
        }
    }

    const uint64_t prog_key = prog->executable_id[0] ? prog->executable_id[0] : prog->content_hash;
    if (prog_key == 0u) return nullptr;
    /* Tessellation programs (TCS/TES active) use post-tessellation pipelines,
     * not VS+FS graphics pipelines; skip building a mismatched VS+FS PSO. */
    if (!is_mesh_gs && (prog->flags & (1u << 2)) != 0u) {
        return nullptr;
    }
    MGLResourceTable* res_tbl = r->v2Runtime ? mglV2RuntimeResources(r->v2Runtime) : nullptr;
    const MGLPsoKey pso_key = *key;
    MTL::BinaryArchive* archive = v2BinaryArchiveCache().retainArchive();
    MTL::RenderPipelineState* pso = nullptr;
    /* The test hook builds a degenerate pipeline and must not file it under
     * the program key: the next draw of that program uses the real shaders. */
    bool use_safe_vs = false;

    if (is_mesh_gs) {
        MTL::Function* obj_fn = nullptr;
        MTL::Function* mesh_fn = nullptr;
        MTL::Function* fs = nullptr;
        {
            V2ProgramRegistry& reg = v2ProgramRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            auto take = [&](uint64_t key) {
                auto it = reg.entries.find(key);
                if (it == reg.entries.end() || !it->second.mesh_fn)
                    return false;
                obj_fn = it->second.object_fn;
                if (obj_fn) obj_fn->retain();
                mesh_fn = it->second.mesh_fn;
                mesh_fn->retain();
                if (it->second.fs) {
                    fs = it->second.fs;
                    fs->retain();
                }
                return true;
            };
            /* A separable tess program keeps the mesh function on the
             * control-shader key. executable_id[0] is the vertex stage. */
            if (!take(prog_key) && (prog->flags & 1u) != 0u) {
                const uint64_t tcs_key = prog->executable_id[1];
                if (tcs_key != 0u && tcs_key != prog_key)
                    take(tcs_key);
            }
            if (!mesh_fn) {
                if (archive) archive->release();
                return nullptr;
            }
            if (!fs && (prog->flags & 1u) != 0u) {
                const uint64_t fs_key = prog->executable_id[4];
                if (fs_key != 0u && fs_key != prog_key) {
                    auto fit = reg.entries.find(fs_key);
                    if (fit != reg.entries.end() && fit->second.fs) {
                        fs = fit->second.fs;
                        fs->retain();
                    }
                }
            }
        }
        MTL::MeshRenderPipelineDescriptor* mdesc = MTL::MeshRenderPipelineDescriptor::alloc()->init();
        if (!mdesc) {
            if (obj_fn) obj_fn->release();
            mesh_fn->release();
            if (fs) fs->release();
            if (archive) archive->release();
            return nullptr;
        }
        const bool mesh_use_stub = ((pso_key.raster_flags & (1u << 5)) != 0u) || !fs;
        if (obj_fn) mdesc->setObjectFunction(obj_fn);
        mdesc->setMeshFunction(mesh_fn);
        if (!mesh_use_stub && fs)
            mdesc->setFragmentFunction(fs);
        NS::UInteger raster_samples = 1u;

        if (fb && !fb->is_default_fbo) {
            for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
                if ((fb->color_attachment_mask & (1u << i)) == 0u) continue;
                MTL::PixelFormat pf = MTL::PixelFormatBGRA8Unorm;
                if (res_tbl && fb->color[i].texture_id != MGL_RESOURCE_ID_INVALID) {
                    const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->color[i].texture_id);
                    if (res && res->mtl_object) {
                        auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
                        pf = tex->pixelFormat();
                        if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                    }
                }
                auto* ca = mdesc->colorAttachments()->object(i);
                ca->setPixelFormat(pf);
                if (blend) applyBlendAttachment(ca, blend->attachments[i]);
            }
            if (res_tbl && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
                const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->depth.texture_id);
                if (res && res->mtl_object) {
                    auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
                    mdesc->setDepthAttachmentPixelFormat(tex->pixelFormat());
                    if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                }
            }
            if (res_tbl && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
                const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->stencil.texture_id);
                if (res && res->mtl_object) {
                    auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
                    mdesc->setStencilAttachmentPixelFormat(tex->pixelFormat());
                    if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                }
            }
            if (key->is_depth_only) {
                mdesc->colorAttachments()->object(0)->setPixelFormat(
                    MTL::PixelFormatBGRA8Unorm);
            }
        } else {
            const bool omit_def_d = fb && ((fb->is_default_fbo & 2u) != 0u);
            const bool omit_def_s = fb && ((fb->is_default_fbo & 4u) != 0u);
            MTL::Texture* def_c = nullptr;
            MTL::Texture* def_d = nullptr;
            MTL::Texture* def_s = nullptr;
            v2DefaultFBState().snapshot(def_c, def_d, def_s);
            if (!key->is_depth_only) {
                auto* ca = mdesc->colorAttachments()->object(0);
                ca->setPixelFormat(def_c ? def_c->pixelFormat() : v2DefaultFBState().colorPixelFormat());
                if (blend) applyBlendAttachment(ca, blend->attachments[0]);
                if (def_c && def_c->sampleCount() > raster_samples) raster_samples = def_c->sampleCount();
            }
            if (def_d && !omit_def_d) {
                mdesc->setDepthAttachmentPixelFormat(def_d->pixelFormat());
                if (def_d->sampleCount() > raster_samples) raster_samples = def_d->sampleCount();
            }
            if (def_s && !omit_def_s) {
                mdesc->setStencilAttachmentPixelFormat(def_s->pixelFormat());
                if (def_s->sampleCount() > raster_samples) raster_samples = def_s->sampleCount();
            }
            if (def_c) def_c->release();
            if (def_d) def_d->release();
            if (def_s) def_s->release();
        }
        mdesc->setRasterSampleCount(raster_samples);
        if (mesh_use_stub) {
            MTL::Function* stub = v2DiscardStubForFormat(
                mdesc->colorAttachments()->object(0)->pixelFormat());
            if (stub)
                mdesc->setFragmentFunction(stub);
            v2ForceNoColorWrite(mdesc->colorAttachments());
        }

        NS::Error* err = nullptr;
        if (archive) {
            mdesc->setBinaryArchives(NS::Array::array(archive));
            pso = r->device->newRenderPipelineState(
                mdesc, MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
        }
        const bool archive_miss = (archive != nullptr && pso == nullptr);
        if (!pso) {
            err = nullptr;
            pso = r->device->newRenderPipelineState(
                mdesc, MTL::PipelineOptionNone, nullptr, &err);
            if (pso && archive_miss) {
                v2BinaryArchiveCache().addMesh(mdesc);
            }
        }
        mdesc->release();
        if (obj_fn) obj_fn->release();
        mesh_fn->release();
        if (fs) fs->release();
        if (archive) archive->release();
        if (!pso) {
            static std::atomic<uint64_t> s_mesh_pso_fail{0u};
            const uint64_t hit = s_mesh_pso_fail.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if (hit <= 8u) {
                const char* msg = (err && err->localizedDescription())
                    ? err->localizedDescription()->utf8String()
                    : "unknown";
                fprintf(stderr, "MGL WARN: v2ResolvePSOBlocks(mesh) failed prog=0x%llx hit=%llu err=%s\n",
                        static_cast<unsigned long long>(prog_key),
                        static_cast<unsigned long long>(hit), msg);
            }
            return nullptr;
        }
    } else {
        MTL::Function* vs = nullptr;
        MTL::Function* fs = nullptr;
        {
            V2ProgramRegistry& reg = v2ProgramRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            auto it = reg.entries.find(prog_key);
            if (it == reg.entries.end() || !it->second.vs) {
                if (archive) archive->release();
                return nullptr;
            }
            vs = it->second.vs;
            vs->retain();
            /* A program pipeline stores each stage under its own key.
             * executable_id follows the GL stage enum, so the fragment
             * program is slot 4, not the second entry. */
            MTL::Function* stage_fs = it->second.fs;
            const uint64_t fs_key = prog->executable_id[4];
            if ((prog->flags & 1u) != 0u &&
                fs_key != 0u && fs_key != prog_key) {
                auto fit = reg.entries.find(fs_key);
                if (fit != reg.entries.end() && fit->second.fs)
                    stage_fs = fit->second.fs;
            }
            if (stage_fs) {
                fs = stage_fs;
                fs->retain();
            }
        }
        if (mglRenderPassSafeFallbackForcedForTest()) {
            const MGLAuxShaderAsset* safe = mglAuxShaderAssetFind("safe_fallback");
            void* safe_vs = nullptr;
            void* unused_fs = nullptr;
            char lib_err[128] = {};
            if (safe && safe->data && safe->size > 0 &&
                mglRenderCreateAuxFunctions(
                    safe->data, safe->size, safe->hash,
                    "mgl_safe_fallback_vs", "mgl_safe_fallback_fs",
                    &safe_vs, &unused_fs, lib_err, sizeof(lib_err)) == 0 &&
                safe_vs) {
                if (unused_fs)
                    static_cast<MTL::Function*>(unused_fs)->release();
                vs->release();
                vs = static_cast<MTL::Function*>(safe_vs);
                if (fs) {
                    fs->release();
                    fs = nullptr;
                }
                use_safe_vs = true;
            }
        }

        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        if (!desc) {
            vs->release();
            if (fs) fs->release();
            if (archive) archive->release();
            return nullptr;
        }
        const bool std_use_stub = ((pso_key.raster_flags & (1u << 5)) != 0u) || !fs;
        desc->setVertexFunction(vs);
        if (!std_use_stub && fs)
            desc->setFragmentFunction(fs);
        NS::UInteger raster_samples = 1u;

        if (!use_safe_vs && vtx && vtx->enabled_attrib_mask != 0u) {
            V2ShaderAttribKind expected_kind[MGL_ABI_MAX_VERTEX_ATTRIBS] = {};
            if (vs) {
                NS::Array* vs_attrs = vs->vertexAttributes();
                if (vs_attrs) {
                    const NS::UInteger n = vs_attrs->count();
                    for (NS::UInteger ai = 0u; ai < n; ++ai) {
                        auto* va = static_cast<MTL::VertexAttribute*>(vs_attrs->object(ai));
                        if (!va || !va->isActive()) continue;
                        const NS::UInteger idx = va->attributeIndex();
                        if (idx < MGL_ABI_MAX_VERTEX_ATTRIBS) {
                            expected_kind[idx] = v2ClassifyShaderAttribType(va->attributeType());
                        }
                    }
                }
            }
            MTL::VertexDescriptor* vd = MTL::VertexDescriptor::alloc()->init();
            if (vd) {
                constexpr uint32_t kV2VertexAttribBufferBase = 16u;
                constexpr uint32_t kV2MaxMetalVertexBuffers = 31u;
                uint16_t layout_mask = 0u;
                for (uint32_t i = 0; i < MGL_ABI_MAX_VERTEX_ATTRIBS; ++i) {
                    if ((vtx->enabled_attrib_mask & (1u << i)) == 0u) continue;
                    const MGLVertexAttribDesc& a = vtx->attribs[i];
                    const uint32_t bidx = a.binding_index;
                    if (bidx >= MGL_ABI_MAX_VERTEX_BINDINGS ||
                        kV2VertexAttribBufferBase + bidx >= kV2MaxMetalVertexBuffers) {
                        continue;
                    }
                    auto* attr = vd->attributes()->object(i);
                    const MTL::VertexFormat raw_fmt =
                        glVertexFormatToMtl(a.gl_type, a.size, a.flags);
                    attr->setFormat(
                        v2CoerceVertexFormatForShader(raw_fmt, expected_kind[i]));
                    attr->setOffset(a.relative_offset);
                    attr->setBufferIndex(kV2VertexAttribBufferBase + bidx);
                    layout_mask |= static_cast<uint16_t>(1u << bidx);
                }
                for (uint32_t b = 0; b < MGL_ABI_MAX_VERTEX_BINDINGS; ++b) {
                    if ((layout_mask & (1u << b)) == 0u) continue;
                    if (kV2VertexAttribBufferBase + b >= kV2MaxMetalVertexBuffers) break;
                    const MGLVertexBindingDesc& bd = vtx->bindings[b];
                    uint32_t stride = bd.stride;
                    if (stride == 0u) {
                        for (uint32_t ai = 0; ai < MGL_ABI_MAX_VERTEX_ATTRIBS; ++ai) {
                            if ((vtx->enabled_attrib_mask & (1u << ai)) == 0u) continue;
                            if (vtx->attribs[ai].binding_index != b) continue;
                            const uint32_t end_off =
                                vtx->attribs[ai].relative_offset +
                                glVertexAttribTightStride(vtx->attribs[ai].gl_type, vtx->attribs[ai].size);
                            if (end_off > stride) stride = end_off;
                        }
                        if (stride == 0u) stride = 16u;
                    }
                    auto* lay = vd->layouts()->object(kV2VertexAttribBufferBase + b);
                    lay->setStride(stride);
                    if (bd.reserved == 1u) {
                        /* Current generic attribute: one value for every vertex.
                         * Metal rejects a zero stride, so the layout stride stays
                         * the element size while the step function ignores it. */
                        lay->setStepFunction(MTL::VertexStepFunctionConstant);
                        lay->setStepRate(0u);
                    } else if (bd.divisor != 0u) {
                        lay->setStepFunction(MTL::VertexStepFunctionPerInstance);
                        lay->setStepRate(bd.divisor);
                    } else {
                        lay->setStepFunction(MTL::VertexStepFunctionPerVertex);
                        lay->setStepRate(1u);
                    }
                }
                desc->setVertexDescriptor(vd);
                vd->release();
            }
        }

        if (fb && !fb->is_default_fbo) {
            for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
                if ((fb->color_attachment_mask & (1u << i)) == 0u) continue;
                MTL::PixelFormat pf = MTL::PixelFormatBGRA8Unorm;
                if (res_tbl && fb->color[i].texture_id != MGL_RESOURCE_ID_INVALID) {
                    const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->color[i].texture_id);
                    if (res && res->mtl_object) {
                        auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
                        pf = tex->pixelFormat();
                        if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                    }
                }
                auto* ca = desc->colorAttachments()->object(i);
                ca->setPixelFormat(pf);
                if (blend) applyBlendAttachment(ca, blend->attachments[i]);
            }
            if (res_tbl && fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
                const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->depth.texture_id);
                if (res && res->mtl_object) {
                    auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
                    desc->setDepthAttachmentPixelFormat(tex->pixelFormat());
                    if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                }
            }
            if (res_tbl && fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
                const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->stencil.texture_id);
                if (res && res->mtl_object) {
                    auto* tex = static_cast<MTL::Texture*>(res->mtl_object);
                    desc->setStencilAttachmentPixelFormat(tex->pixelFormat());
                    if (tex->sampleCount() > raster_samples) raster_samples = tex->sampleCount();
                }
            }
            /* A depth-only target still runs the fragment shader so
             * gl_FragDepth and discard apply. The pass carries a memoryless
             * color attachment of this format; its texels are not stored. */
            if (key->is_depth_only) {
                desc->colorAttachments()->object(0)->setPixelFormat(
                    MTL::PixelFormatBGRA8Unorm);
            }
        } else {
            const bool omit_def_d = fb && ((fb->is_default_fbo & 2u) != 0u);
            const bool omit_def_s = fb && ((fb->is_default_fbo & 4u) != 0u);
            MTL::Texture* def_c = nullptr;
            MTL::Texture* def_d = nullptr;
            MTL::Texture* def_s = nullptr;
            v2DefaultFBState().snapshot(def_c, def_d, def_s);
            if (!key->is_depth_only) {
                auto* ca = desc->colorAttachments()->object(0);
                ca->setPixelFormat(def_c ? def_c->pixelFormat() : v2DefaultFBState().colorPixelFormat());
                if (blend) applyBlendAttachment(ca, blend->attachments[0]);
                if (def_c && def_c->sampleCount() > raster_samples) raster_samples = def_c->sampleCount();
            }
            if (def_d && !omit_def_d) {
                desc->setDepthAttachmentPixelFormat(def_d->pixelFormat());
                if (def_d->sampleCount() > raster_samples) raster_samples = def_d->sampleCount();
            }
            if (def_s && !omit_def_s) {
                desc->setStencilAttachmentPixelFormat(def_s->pixelFormat());
                if (def_s->sampleCount() > raster_samples) raster_samples = def_s->sampleCount();
            }
            if (def_c) def_c->release();
            if (def_d) def_d->release();
            if (def_s) def_s->release();
        }
        desc->setRasterSampleCount(raster_samples);
        bool layered_target = false;
        if (fb && !fb->is_default_fbo) {
            for (uint32_t i = 0; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; ++i) {
                if ((fb->color_attachment_mask & (1u << i)) != 0u &&
                    fb->color[i].layered)
                    layered_target = true;
            }
        }
        /* Unspecified topology silently drops point draws. A triangle class
         * rejects a vertex function that writes gl_PointSize, so only points
         * take an explicit class. gl_Layer still needs one; point wins when
         * the draw itself is points. */
        if (key->input_topology == 1u)
            desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassPoint);
        else if (layered_target)
            desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassTriangle);
        if (std_use_stub) {
            MTL::Function* stub = v2DiscardStubForFormat(
                desc->colorAttachments()->object(0)->pixelFormat());
            if (stub)
                desc->setFragmentFunction(stub);
            v2ForceNoColorWrite(desc->colorAttachments());
        }

        NS::Error* err = nullptr;
        if (archive && (fs || std_use_stub)) {
            desc->setBinaryArchives(NS::Array::array(archive));
            pso = r->device->newRenderPipelineState(
                desc, MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
        }
        const bool archive_miss = (archive != nullptr && (fs != nullptr || std_use_stub) && pso == nullptr);
        if (!pso) {
            err = nullptr;
            pso = r->device->newRenderPipelineState(desc, &err);
            if (pso && archive_miss) {
                v2BinaryArchiveCache().addRender(desc);
            }
        }
        if (!pso && layered_target && key->input_topology != 1u) {
            desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassUnspecified);
            err = nullptr;
            pso = r->device->newRenderPipelineState(desc, &err);
        }
        desc->release();
        vs->release();
        if (fs) fs->release();
        if (archive) archive->release();
        if (!pso) {
            static std::atomic<uint64_t> s_std_pso_fail{0u};
            const uint64_t hit = s_std_pso_fail.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if (hit <= 8u) {
                const char* msg = (err && err->localizedDescription())
                    ? err->localizedDescription()->utf8String()
                    : "unknown";
                fprintf(stderr, "MGL WARN: v2ResolvePSOBlocks(std) failed prog=0x%llx depthOnly=%u colorMask=0x%x samples=%u hit=%llu err=%s\n",
                        static_cast<unsigned long long>(prog_key),
                        static_cast<unsigned>(key->is_depth_only),
                        fb ? static_cast<unsigned>(fb->color_attachment_mask) : 0u,
                        static_cast<unsigned>(raster_samples),
                        static_cast<unsigned long long>(hit), msg);
            }
            return nullptr;
        }
    }

    if (use_safe_vs) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.safe_fallback_pso && cache.safe_fallback_pso != pso)
            cache.safe_fallback_pso->release();
        cache.safe_fallback_pso = pso;
        return pso;
    }

    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.render_psos.emplace(key->hash, pso);
    if (!inserted) {
        pso->release();
        return it->second;
    }
    return pso;
}

MTL::ComputePipelineState* v2ResolveComputePSO(mgl::Renderer* r, uint64_t prog_key) {
    if (!r || !r->device || prog_key == 0u) return nullptr;
    V2PipelineCache& cache = v2PipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.compute_psos.find(prog_key);
        if (it != cache.compute_psos.end()) {
            return it->second;
        }
    }
    MTL::Function* cs = nullptr;
    {
        V2ProgramRegistry& reg = v2ProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(prog_key);
        if (it != reg.entries.end() && it->second.cs) {
            cs = it->second.cs;
            cs->retain();
        }
    }
    if (!cs) return nullptr;
    MTL::BinaryArchive* archive = v2BinaryArchiveCache().retainArchive();
    MTL::ComputePipelineState* created = nullptr;
    NS::Error* err = nullptr;
    if (archive) {
        MTL::ComputePipelineDescriptor* cdesc = MTL::ComputePipelineDescriptor::alloc()->init();
        if (cdesc) {
            cdesc->setComputeFunction(cs);
            cdesc->setBinaryArchives(NS::Array::array(archive));
            created = r->device->newComputePipelineState(
                cdesc, MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
            if (!created) {
                err = nullptr;
                created = r->device->newComputePipelineState(
                    cdesc, MTL::PipelineOptionNone, nullptr, &err);
                if (created) v2BinaryArchiveCache().addCompute(cdesc);
            }
            cdesc->release();
        }
        archive->release();
    }
    if (!created) {
        err = nullptr;
        created = r->device->newComputePipelineState(cs, &err);
    }
    cs->release();
    if (!created) return nullptr;
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto [it, inserted] = cache.compute_psos.emplace(prog_key, created);
    if (!inserted) {
        created->release();
        return it->second;
    }
    return created;
}

void v2BindComputeResources(mgl::Renderer* r,
                            MTL::ComputeCommandEncoder* enc,
                            const MGLBlockResources* rb) {
    MGLResourceTable* res_tbl = r->v2Runtime ? mglV2RuntimeResources(r->v2Runtime) : nullptr;
    if (!res_tbl || !rb) return;
    const uint32_t tcount = rb->texture_slot_count < MGL_ABI_MAX_STAGE_TEXTURES
        ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
    for (uint32_t i = 0; i < tcount; ++i) {
        if (rb->texture_slots[i].texture_id == MGL_RESOURCE_ID_INVALID) continue;
        const MGLBackendResource* tr =
            mglResourceTableGetConst(res_tbl, rb->texture_slots[i].texture_id);
        if (tr && tr->mtl_object) {
            enc->setTexture(static_cast<MTL::Texture*>(tr->mtl_object),
                            rb->texture_slots[i].metal_slot);
        }
    }
    const uint32_t bcount = rb->buffer_slot_count < MGL_ABI_MAX_STAGE_BUFFERS
        ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
    for (uint32_t i = 0; i < bcount; ++i) {
        if (rb->buffer_slots[i].buffer_id == MGL_RESOURCE_ID_INVALID) continue;
        const MGLBackendResource* br =
            mglResourceTableGetConst(res_tbl, rb->buffer_slots[i].buffer_id);
        if (br && br->mtl_object) {
            enc->setBuffer(static_cast<MTL::Buffer*>(br->mtl_object),
                           static_cast<NS::UInteger>(rb->buffer_slots[i].offset),
                           rb->buffer_slots[i].metal_slot);
        }
    }
}

void v2LookupComputeLocalSize(uint64_t prog_key, uint32_t& lx, uint32_t& ly,
                              uint32_t& lz, uint32_t& threadgroup_bytes) {
    lx = 1u; ly = 1u; lz = 1u;
    threadgroup_bytes = 0u;
    V2ProgramRegistry& reg = v2ProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(prog_key);
    if (it != reg.entries.end()) {
        lx = it->second.local_size_x ? it->second.local_size_x : 1u;
        ly = it->second.local_size_y ? it->second.local_size_y : 1u;
        lz = it->second.local_size_z ? it->second.local_size_z : 1u;
        threadgroup_bytes = it->second.threadgroup_memory_length;
    }
}

void v2DispatchComputeBlocks(void* user,
                             void* mtl_compute_encoder,
                             const MGLBlockProgram* prog,
                             const MGLBlockResources* rb,
                             uint32_t gx,
                             uint32_t gy,
                             uint32_t gz) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* enc = static_cast<MTL::ComputeCommandEncoder*>(mtl_compute_encoder);
    if (!r || !r->device || !enc || !prog || gx == 0u || gy == 0u || gz == 0u) return;
    const uint64_t prog_key = prog->executable_id[0] ? prog->executable_id[0] : prog->content_hash;
    MTL::ComputePipelineState* cpso = v2ResolveComputePSO(r, prog_key);
    if (!cpso) return;
    uint32_t lx = 1u, ly = 1u, lz = 1u, tg = 0u;
    v2LookupComputeLocalSize(prog_key, lx, ly, lz, tg);
    enc->setComputePipelineState(cpso);
    v2BindComputeResources(r, enc, rb);
    /* GLSL shared[] is the threadgroup buffer at index 0. */
    if (tg != 0u)
        enc->setThreadgroupMemoryLength(static_cast<NS::UInteger>(tg), 0);
    enc->dispatchThreadgroups(MTL::Size::Make(gx, gy, gz), MTL::Size::Make(lx, ly, lz));
}

void v2DispatchComputeIndirect(void* user,
                               void* mtl_compute_encoder,
                               const MGLBlockProgram* prog,
                               const MGLBlockResources* rb,
                               const void* indirect_buf_mtl,
                               uint64_t offset) {
    auto* r = static_cast<mgl::Renderer*>(user);
    auto* enc = static_cast<MTL::ComputeCommandEncoder*>(mtl_compute_encoder);
    if (!r || !r->device || !enc || !prog || !indirect_buf_mtl) return;
    const uint64_t prog_key = prog->executable_id[0] ? prog->executable_id[0] : prog->content_hash;
    MTL::ComputePipelineState* cpso = v2ResolveComputePSO(r, prog_key);
    if (!cpso) return;
    uint32_t lx = 1u, ly = 1u, lz = 1u, tg = 0u;
    v2LookupComputeLocalSize(prog_key, lx, ly, lz, tg);
    enc->setComputePipelineState(cpso);
    v2BindComputeResources(r, enc, rb);
    if (tg != 0u)
        enc->setThreadgroupMemoryLength(static_cast<NS::UInteger>(tg), 0);
    enc->dispatchThreadgroups(static_cast<const MTL::Buffer*>(indirect_buf_mtl),
                              static_cast<NS::UInteger>(offset),
                              MTL::Size::Make(lx, ly, lz));
}

void v2PresentDrawable(void* /*user*/, void* mtl_cb) {
    MTL::Drawable* drawable = v2PresentState().take();
    if (!drawable) return;
    if (mtl_cb && mglRenderV2OwnsPresent()) {
        if (mglPlatformShellPresentMailboxDrawable(drawable, mtl_cb) == 0) {
            static_cast<MTL::CommandBuffer*>(mtl_cb)->presentDrawable(drawable);
        }
    }
    drawable->release();
}

/* The v2 resource table keeps a strong reference per registered id so a packet
 * encoded after the GL owner drops its own reference still sees a live object.
 * Without this the COW swap released the buffer while a queued packet (or an
 * in-flight command buffer) still referenced it; Metal's completion handler then
 * over-released it (objc_release on AGXG16GFamilyBuffer). */
void* v2ResourceRetain(void* mtl_object) {
    if (mtl_object) static_cast<NS::Object*>(mtl_object)->retain();
    return mtl_object;
}

void v2ResourceRelease(void* mtl_object) {
    if (mtl_object) static_cast<NS::Object*>(mtl_object)->release();
}

#endif /* !MGL_PLATFORM_SHELL_SMOKE */

}  // namespace

#ifndef MGL_PLATFORM_SHELL_SMOKE
extern "C" void mglRenderV2NoteEmulatedMSColor(void* command_buffer,
                                              const void* texture,
                                              uint32_t base_slice,
                                              uint32_t samples) {
    v2NoteEmulatedMSColor(command_buffer, texture, base_slice, samples);
}

extern "C" void mglRenderV2FlushEmulatedMSColor(void* command_buffer) {
    v2FlushEmulatedMSColor(command_buffer);
}
#else
extern "C" void mglRenderV2NoteEmulatedMSColor(void* command_buffer,
                                              const void* texture,
                                              uint32_t base_slice,
                                              uint32_t samples) {
    (void)command_buffer;
    (void)texture;
    (void)base_slice;
    (void)samples;
}

extern "C" void mglRenderV2FlushEmulatedMSColor(void* command_buffer) {
    (void)command_buffer;
}
#endif

static std::atomic<uint32_t> g_v2_runtime_epoch{1u};

constexpr uint64_t kV2FenceTicketBit = 1ull << 63;
constexpr size_t kV2FenceTableSize = 1024u;
struct V2FenceTicketSlot {
    std::atomic<uint64_t> ticket{0u};
    std::atomic<uint64_t> tl_val{0u};
};
static V2FenceTicketSlot g_v2_fence_slots[kV2FenceTableSize];
static std::atomic<uint64_t> g_v2_next_fence_ticket{1u};

static uint64_t v2ResolveFenceTicket(void* user, uint64_t ticket, void* mtl_cb) {
    auto* r = static_cast<mgl::Renderer*>(user);
    MGLTimeline* tl = (r && r->v2Runtime) ? mglV2RuntimeTimeline(r->v2Runtime)
                                          : (r ? r->timeline : nullptr);
    uint64_t sig_val = 0u;
    if (tl && mtl_cb) {
        sig_val = mglTimelineAllocValue(tl);
        if (!mglTimelineEncodeSignal(tl, mtl_cb, sig_val)) {
            sig_val = 0u;
        }
    }
    V2FenceTicketSlot& slot = g_v2_fence_slots[ticket & (kV2FenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) == ticket) {
        slot.tl_val.store(sig_val ? sig_val : 1u, std::memory_order_release);
    }
    return sig_val;
}

uint64_t mglRenderV2AllocFenceTicket(void) {
    const uint64_t seq = g_v2_next_fence_ticket.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t ticket = seq | kV2FenceTicketBit;
    V2FenceTicketSlot& slot = g_v2_fence_slots[ticket & (kV2FenceTableSize - 1u)];
    slot.tl_val.store(0u, std::memory_order_relaxed);
    slot.ticket.store(ticket, std::memory_order_release);
    return ticket;
}

uint64_t mglRenderV2LookupFenceTicket(uint64_t ticket) {
    if ((ticket & kV2FenceTicketBit) == 0u) return ticket;
    const V2FenceTicketSlot& slot = g_v2_fence_slots[ticket & (kV2FenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) != ticket) {
        /* Over 1024 fences ago — already long completed. */
        return 1u;
    }
    return slot.tl_val.load(std::memory_order_acquire);
}

bool mglRenderV2FenceTicketIsCommitted(uint64_t ticket) {
    if (ticket == 0u) return true;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint64_t committed = g_v2_last_committed_tl.load(std::memory_order_acquire);
    if ((ticket & kV2FenceTicketBit) == 0u) {
        return ticket <= committed;
    }
    const V2FenceTicketSlot& slot = g_v2_fence_slots[ticket & (kV2FenceTableSize - 1u)];
    if (slot.ticket.load(std::memory_order_acquire) != ticket) {
        return true;
    }
    const uint64_t tl_val = slot.tl_val.load(std::memory_order_acquire);
    if (tl_val == 0u) return false;
    return tl_val <= committed;
#else
    return true;
#endif
}

uint32_t mglRenderV2RuntimeEpoch(void) {
    return g_v2_runtime_epoch.load(std::memory_order_acquire);
}

void mglRenderV2InitLocked(mgl::Renderer& renderer) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!mglRenderV2PacketPathEnabled() || !renderer.device || renderer.v2Runtime) {
        return;
    }
    g_v2_runtime_epoch.fetch_add(1u, std::memory_order_acq_rel);
    v2BinaryArchiveCache().init(renderer.device);
    if (!renderer.v2Queue) {
        renderer.v2Queue = renderer.device->newCommandQueue();
    }
    std::string shader_cache_dir;
    if (envFlagTrueDefault("MGL_V2_SHADER_CACHE", true)) {
        const char* home = std::getenv("HOME");
        if (home && home[0]) {
            shader_cache_dir = std::string(home) + "/Library/Caches/MGL/shaders_v2";
        }
    }
    MGLV2RuntimeConfig cfg{};
    cfg.mtl_device = renderer.device;
    cfg.shared_timeline = renderer.timeline;
    cfg.ring_capacity_bytes = 16u * 1024u * 1024u;
    cfg.initial_resource_capacity = 1024u;
    cfg.async_encode_thread = envFlagTrueDefault("MGL_ENCODE_THREAD", true);
    g_v2_async_encode.store(cfg.async_encode_thread, std::memory_order_release);
    cfg.paranoid_hazard = mgl_env_flag_enabled("MGL_HAZARD_STRICT_PARANOID") != 0;
    cfg.compile_workers = 4u;
    cfg.compile_cache_dir = shader_cache_dir.empty() ? nullptr : shader_cache_dir.c_str();
    cfg.encode_thread_hooks.user = &renderer;
    cfg.encode_thread_hooks.begin_command_buffer = &v2BeginCommandBuffer;
    cfg.encode_thread_hooks.commit_command_buffer = &v2CommitCommandBuffer;
    cfg.executor_hooks.user = &renderer;
    cfg.resource_retain = &v2ResourceRetain;
    cfg.resource_release = &v2ResourceRelease;
    cfg.executor_hooks.resolve_pso_blocks = &v2ResolvePSOBlocks;
    cfg.executor_hooks.resolve_ds_block = &v2ResolveDSBlock;
    cfg.executor_hooks.begin_render_pass_fb = &v2BeginRenderPassFB;
    cfg.executor_hooks.begin_compute_pass = &v2BeginComputePass;
    cfg.executor_hooks.begin_blit_pass = &v2BeginBlitPass;
    cfg.executor_hooks.end_pass = &v2EndPass;
    cfg.executor_hooks.emit_barrier = &v2EmitBarrier;
    cfg.executor_hooks.dispatch_compute_blocks = &v2DispatchComputeBlocks;
    cfg.executor_hooks.dispatch_compute_indirect = &v2DispatchComputeIndirect;
    cfg.executor_hooks.blit_copy_buffer = &v2BlitCopyBuffer;
    cfg.executor_hooks.blit_update_texture = &v2BlitUpdateTexture;
    cfg.executor_hooks.blit_generate_mipmaps = &v2BlitGenerateMipmaps;
    cfg.executor_hooks.blit_framebuffer = &v2BlitFramebuffer;
    cfg.executor_hooks.blit_framebuffer_cb = &v2BlitFramebufferCB;
    cfg.executor_hooks.resolve_fence_ticket = &v2ResolveFenceTicket;
    cfg.executor_hooks.present_drawable = &v2PresentDrawable;
    renderer.v2Runtime = mglV2RuntimeCreate(&cfg);
#else
    (void)renderer;
#endif
}

void mglRenderV2ShutdownLocked(mgl::Renderer& renderer) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (renderer.v2Runtime) {
        mglV2RuntimeDestroy(renderer.v2Runtime);
        renderer.v2Runtime = nullptr;
    }
    g_v2_runtime_epoch.fetch_add(1u, std::memory_order_acq_rel);
    g_v2_last_committed_tl.store(0u, std::memory_order_release);
    g_v2_last_submitted_seq.store(0u, std::memory_order_release);
    g_v2_pending_wait_tl.store(0u, std::memory_order_release);
    v2DeferredRetireQueue().clear();
    v2GenFenceQueue().clear();
    v2DrawableRidCache().clear();
    v2BinaryArchiveCache().flushAndClear();
    v2UploadRingRegistry().clear();
    v2DefaultFBState().clear();
    v2PresentState().clear();
    v2PipelineCache().clear();
    v2ProgramRegistry().clear();
    v2DepthStencilCache().clear();
    if (renderer.v2Queue) {
        renderer.v2Queue->release();
        renderer.v2Queue = nullptr;
    }
#else
    (void)renderer;
#endif
}

static std::atomic<void*> g_v2_active_context{nullptr};

extern "C" {

void mglRenderV2SetActiveContext(void* ctx) {
    g_v2_active_context.store(ctx, std::memory_order_release);
}

void* mglRenderV2ActiveContext(void) {
    return g_v2_active_context.load(std::memory_order_acquire);
}

bool mglRenderV2PacketPathEnabled(void) {
    return true;
}

bool mglRenderV2ImmediateFlushEnabled(void) {
    return mgl_env_flag_enabled("MGL_IMMEDIATE_FLUSH") != 0;
}

bool mglRenderV2OwnsPresent(void) {
    return envFlagTrueDefault("MGL_V2_PRESENT", true);
}

bool mglRenderV2OwnsCommit(void) {
    return true;
}

bool mglRenderV2OnlyEnabled(void) {
    return true;
}

uint64_t mglRenderV2SubmitPackets(const void* packets,
                                  uint32_t packet_count,
                                  const uint8_t* payload_base,
                                  uint32_t payload_size,
                                  MGLRenderV2BlockLookupFn lookup_fn,
                                  const void* block_store,
                                  void* chunk_handle,
                                  MGLRenderV2ChunkReleaseFn release_fn,
                                  void* release_user,
                                  bool commit_after) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        if (!r.v2Runtime && r.device && mglRenderV2PacketPathEnabled()) {
            mglRenderV2InitLocked(r);
        }
        rt = r.v2Runtime;
    }
    if (!rt || !packets || packet_count == 0u) {
        if (release_fn) release_fn(chunk_handle, release_user);
        return 0u;
    }
    MGLEncodeWorkItem item{};
    item.packets = static_cast<const MGLPacket*>(packets);
    item.packet_count = packet_count;
    item.payload_base = payload_base;
    item.payload_size = payload_size;
    item.lookup_fn = reinterpret_cast<MGLBlockLookupFn>(lookup_fn);
    item.block_store = block_store;
    item.chunk_handle = chunk_handle;
    item.release_fn = release_fn;
    item.release_user = release_user;
    item.commit_after = commit_after;
    const uint64_t seq = mglV2RuntimeSubmitChunk(rt, &item);
    if (seq > 0u) {
        uint64_t cur = g_v2_last_submitted_seq.load(std::memory_order_relaxed);
        while (seq > cur &&
               !g_v2_last_submitted_seq.compare_exchange_weak(
                   cur, seq, std::memory_order_release, std::memory_order_relaxed)) {
        }
        if (commit_after) {
            g_v2_commit_epoch.fetch_add(1u, std::memory_order_acq_rel);
            if (g_v2_async_encode.load(std::memory_order_acquire)) {
                v2GenFenceQueue().noteMainThreadCommitSubmitted(seq);
            }
            v2DrawableRidCache().retireAtSeq(seq);
        }
    }
    return seq;
#else
    (void)packets;
    (void)packet_count;
    (void)payload_base;
    (void)payload_size;
    (void)lookup_fn;
    (void)block_store;
    (void)commit_after;
    if (release_fn) release_fn(chunk_handle, release_user);
    return 0u;
#endif
}

void mglRenderV2Kick(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (rt) mglV2RuntimeKick(rt);
#endif
}

void mglRenderV2Drain(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (rt) {
        mglV2RuntimeDrain(rt);
        v2DeferredRetireQueue().drain(mglV2RuntimeResources(rt), 0u, true);
        const MGLTimelineValue target =
            g_v2_last_committed_tl.load(std::memory_order_acquire);
        if (target > 0u) {
            MGLTimeline* tl = mglV2RuntimeTimeline(rt);
            if (tl) {
                mglRenderWaitTimeline(tl, target);
            }
        }
        v2GenFenceQueue().onDrainIdle();
        g_v2_commit_epoch.fetch_add(1u, std::memory_order_acq_rel);
    }
#endif
}

uint64_t mglRenderV2FlushCpuAndGetTimeline(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (!rt) return 0u;
    mglV2RuntimeDrain(rt);
    v2DeferredRetireQueue().drain(mglV2RuntimeResources(rt), 0u, true);
    return g_v2_last_committed_tl.load(std::memory_order_acquire);
#else
    return 0u;
#endif
}

void mglRenderV2WaitAfterTimeline(uint64_t timeline_value) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (timeline_value == 0u) return;
    uint64_t cur = g_v2_pending_wait_tl.load(std::memory_order_acquire);
    while (cur < timeline_value &&
           !g_v2_pending_wait_tl.compare_exchange_weak(
               cur, timeline_value, std::memory_order_release, std::memory_order_acquire)) {
    }
#else
    (void)timeline_value;
#endif
}

void mglRenderV2Reclaim(uint64_t completed_timeline_value) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (rt) mglV2RuntimeReclaim(rt, completed_timeline_value);
#else
    (void)completed_timeline_value;
#endif
}

uint32_t mglRenderV2RegisterResource(uint32_t kind,
                                     void* mtl_object,
                                     uint64_t size_bytes,
                                     bool pin_shared) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.v2Runtime && r.device && mglRenderV2PacketPathEnabled()) {
        mglRenderV2InitLocked(r);
    }
    if (!r.v2Runtime) return MGL_RESOURCE_ID_INVALID;
    MGLResourceTable* tbl = mglV2RuntimeResources(r.v2Runtime);
    if (!tbl) return MGL_RESOURCE_ID_INVALID;
    return mglResourceTableAlloc(tbl, static_cast<MGLResourceKind>(kind),
                                 mtl_object, size_bytes, pin_shared);
#else
    (void)kind;
    (void)mtl_object;
    (void)size_bytes;
    (void)pin_shared;
    return 0u;
#endif
}

uint32_t mglRenderV2SyncResource(uint32_t current_id,
                                 uint32_t kind,
                                 void* mtl_object,
                                 uint64_t size_bytes,
                                 bool pin_shared) {
    if (!mglRenderV2PacketPathEnabled()) {
        return current_id;
    }
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.v2Runtime && r.device) {
        mglRenderV2InitLocked(r);
    }
    if (!r.v2Runtime) return MGL_RESOURCE_ID_INVALID;
    MGLResourceTable* tbl = mglV2RuntimeResources(r.v2Runtime);
    if (!tbl) return MGL_RESOURCE_ID_INVALID;
    if (!mtl_object) {
        if (current_id != MGL_RESOURCE_ID_INVALID) {
            void* old_obj = nullptr;
            MGLTimelineValue old_tl = 0u;
            (void)mglResourceTableFree(tbl, current_id, &old_obj, &old_tl);
        }
        return MGL_RESOURCE_ID_INVALID;
    }
    if (current_id != MGL_RESOURCE_ID_INVALID) {
        void* old_obj = nullptr;
        MGLTimelineValue old_tl = 0u;
        if (mglResourceTableReplaceObject(tbl, current_id, mtl_object, size_bytes,
                                          &old_obj, &old_tl)) {
            return current_id;
        }
    }
    return mglResourceTableAlloc(tbl, static_cast<MGLResourceKind>(kind),
                                 mtl_object, size_bytes, pin_shared);
#else
    (void)kind;
    (void)mtl_object;
    (void)size_bytes;
    (void)pin_shared;
    return current_id;
#endif
}

uint32_t mglRenderV2PublishDistinctResource(uint32_t current_id,
                                            uint32_t kind,
                                            void* mtl_object) {
    if (!mglRenderV2PacketPathEnabled() || !mtl_object) {
        return current_id;
    }
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.v2Runtime && r.device) {
        mglRenderV2InitLocked(r);
    }
    if (!r.v2Runtime) return MGL_RESOURCE_ID_INVALID;
    MGLResourceTable* tbl = mglV2RuntimeResources(r.v2Runtime);
    if (!tbl) return MGL_RESOURCE_ID_INVALID;
    if (current_id != MGL_RESOURCE_ID_INVALID) {
        const MGLBackendResource* cur = mglResourceTableGetConst(tbl, current_id);
        if (cur && cur->mtl_object == mtl_object)
            return current_id;
    }
    return mglResourceTableAlloc(tbl, static_cast<MGLResourceKind>(kind),
                                 mtl_object, 0u, false);
#else
    (void)kind;
    return current_id;
#endif
}

void mglRenderV2UnregisterResource(uint32_t resource_id) {
    if (resource_id == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (!rt) return;
    /* Drain encode thread before unregistering so in-flight packets finish
     * reading the Metal object before the caller releases it. */
    mglV2RuntimeDrain(rt);
    MGLResourceTable* tbl = mglV2RuntimeResources(rt);
    if (!tbl) return;
    void* old_obj = nullptr;
    MGLTimelineValue old_tl = 0u;
    (void)mglResourceTableFree(tbl, resource_id, &old_obj, &old_tl);
#else
    (void)resource_id;
#endif
}

void mglRenderV2RetireResource(uint32_t resource_id) {
    if (resource_id == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    const uint64_t retire_after =
        g_v2_last_submitted_seq.load(std::memory_order_acquire) + 1u;
    v2DeferredRetireQueue().push(retire_after, resource_id);
#else
    (void)resource_id;
#endif
}

void mglRenderV2RegisterProgramFunctions(uint64_t program_key,
                                         void* vs_function,
                                         void* fs_function,
                                         void* cs_function) {
    if (program_key == 0u || !mglRenderV2PacketPathEnabled()) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* vs = static_cast<MTL::Function*>(vs_function);
    auto* fs = static_cast<MTL::Function*>(fs_function);
    auto* cs = static_cast<MTL::Function*>(cs_function);
    if (vs) vs->retain();
    if (fs) fs->retain();
    if (cs) cs->retain();
    V2ProgramFunctions old{};
    {
        V2ProgramRegistry& reg = v2ProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old.vs = it->second.vs;
            old.fs = it->second.fs;
            old.cs = it->second.cs;
            it->second.vs = vs;
            it->second.fs = fs;
            it->second.cs = cs;
        } else {
            V2ProgramFunctions entry{};
            entry.vs = vs;
            entry.fs = fs;
            entry.cs = cs;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old.vs) old.vs->release();
    if (old.fs) old.fs->release();
    if (old.cs) old.cs->release();
#else
    (void)vs_function;
    (void)fs_function;
    (void)cs_function;
#endif
}

void mglRenderV2RegisterProgramTessFunctions(uint64_t program_key,
                                             void* tes_function,
                                             void* tcs_function,
                                             uint8_t domain,
                                             uint8_t spacing,
                                             uint8_t winding,
                                             uint8_t point_mode,
                                             uint8_t has_tcs,
                                             uint8_t tcs_out_vertices,
                                             uint32_t per_vertex_stride) {
    if (program_key == 0u || !mglRenderV2PacketPathEnabled()) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* tes = static_cast<MTL::Function*>(tes_function);
    auto* tcs = static_cast<MTL::Function*>(tcs_function);
    if (tes) tes->retain();
    if (tcs) tcs->retain();
    V2ProgramFunctions old{};
    {
        V2ProgramRegistry& reg = v2ProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it == reg.entries.end()) {
            V2ProgramFunctions entry{};
            entry.tes = tes;
            entry.tcs = tcs;
            entry.tess_domain = domain;
            entry.tess_spacing = spacing;
            entry.tess_winding = winding;
            entry.tess_point_mode = point_mode;
            entry.tess_has_tcs = has_tcs;
            entry.tcs_out_vertices = tcs_out_vertices;
            entry.per_vertex_stride = per_vertex_stride;
            reg.entries.emplace(program_key, entry);
        } else {
            old.tes = it->second.tes;
            old.tcs = it->second.tcs;
            it->second.tes = tes;
            it->second.tcs = tcs;
            it->second.tess_domain = domain;
            it->second.tess_spacing = spacing;
            it->second.tess_winding = winding;
            it->second.tess_point_mode = point_mode;
            it->second.tess_has_tcs = has_tcs;
            it->second.tcs_out_vertices = tcs_out_vertices;
            it->second.per_vertex_stride = per_vertex_stride;
        }
    }
    if (old.tes) old.tes->release();
    if (old.tcs) old.tcs->release();
#else
    (void)tes_function;
    (void)tcs_function;
    (void)domain;
    (void)spacing;
    (void)winding;
    (void)point_mode;
    (void)has_tcs;
    (void)tcs_out_vertices;
    (void)per_vertex_stride;
#endif
}

void mglRenderV2SetProgramComputeLocalSize(uint64_t program_key,
                                           uint32_t lx,
                                           uint32_t ly,
                                           uint32_t lz,
                                           uint32_t threadgroup_bytes) {
    if (program_key == 0u || !mglRenderV2PacketPathEnabled()) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    V2ProgramRegistry& reg = v2ProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(program_key);
    if (it != reg.entries.end()) {
        it->second.local_size_x = lx ? lx : 1u;
        it->second.local_size_y = ly ? ly : 1u;
        it->second.local_size_z = lz ? lz : 1u;
        it->second.threadgroup_memory_length = threadgroup_bytes;
    }
#else
    (void)lx;
    (void)ly;
    (void)lz;
    (void)threadgroup_bytes;
#endif
}

void mglRenderV2SetProgramMeshInvocations(uint64_t program_key,
                                          uint32_t invocations) {
    if (program_key == 0u || !mglRenderV2PacketPathEnabled()) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    V2ProgramRegistry& reg = v2ProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(program_key);
    if (it != reg.entries.end())
        it->second.mesh_invocations = invocations ? invocations : 1u;
#else
    (void)invocations;
#endif
}

uint32_t mglRenderV2ProgramMeshInvocations(uint64_t program_key) {
    if (program_key == 0u) return 1u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    V2ProgramRegistry& reg = v2ProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(program_key);
    if (it == reg.entries.end() || it->second.mesh_invocations == 0u)
        return 1u;
    return it->second.mesh_invocations > 32u ? 32u
                                             : it->second.mesh_invocations;
#else
    return 1u;
#endif
}

void mglRenderV2RegisterProgramMeshFunctions(uint64_t program_key,
                                             void* object_function,
                                             void* mesh_function,
                                             void* fs_function) {
    if (program_key == 0u || !mglRenderV2PacketPathEnabled()) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* obj_fn = static_cast<MTL::Function*>(object_function);
    auto* mesh_fn = static_cast<MTL::Function*>(mesh_function);
    auto* fs = static_cast<MTL::Function*>(fs_function);
    if (obj_fn) obj_fn->retain();
    if (mesh_fn) mesh_fn->retain();
    if (fs) fs->retain();
    V2ProgramFunctions old{};
    {
        V2ProgramRegistry& reg = v2ProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old.object_fn = it->second.object_fn;
            old.mesh_fn = it->second.mesh_fn;
            it->second.object_fn = obj_fn;
            it->second.mesh_fn = mesh_fn;
            if (fs) {
                old.fs = it->second.fs;
                it->second.fs = fs;
            }
        } else {
            V2ProgramFunctions entry{};
            entry.fs = fs;
            entry.object_fn = obj_fn;
            entry.mesh_fn = mesh_fn;
            reg.entries.emplace(program_key, entry);
        }
    }
    if (old.object_fn) old.object_fn->release();
    if (old.mesh_fn) old.mesh_fn->release();
    if (old.fs) old.fs->release();
#else
    (void)object_function;
    (void)mesh_function;
    (void)fs_function;
#endif
}

int mglRenderV2LookupTessProgram(uint64_t program_key, MGLV2TessProgramInfo* out) {
    if (!out || program_key == 0u) return 0;
    memset(out, 0, sizeof(*out));
#ifndef MGL_PLATFORM_SHELL_SMOKE
    V2ProgramRegistry& reg = v2ProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(program_key);
    if (it == reg.entries.end() || !it->second.tes) return 0;
    out->tes_function = it->second.tes;
    out->tcs_function = it->second.tcs;
    out->fs_function = it->second.fs;
    out->domain = it->second.tess_domain;
    out->spacing = it->second.tess_spacing;
    out->winding = it->second.tess_winding;
    out->point_mode = it->second.tess_point_mode;
    out->has_tcs = it->second.tess_has_tcs;
    out->tcs_out_vertices = it->second.tcs_out_vertices;
    out->per_vertex_stride = it->second.per_vertex_stride
                                 ? it->second.per_vertex_stride
                                 : 64u;
    return 1;
#else
    return 0;
#endif
}

void* mglRenderV2MtlDevice(void* renderer_user) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!renderer_user) return nullptr;
    return static_cast<mgl::Renderer*>(renderer_user)->device;
#else
    (void)renderer_user;
    return nullptr;
#endif
}

const void* mglRenderV2ResolveTessComputePSO(void* mtl_device,
                                             uint64_t program_key) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* device = static_cast<MTL::Device*>(mtl_device);
    if (!device || program_key == 0u) return nullptr;

    const uint64_t cache_key = program_key ^ 0x7C55000000000000ull;
    V2PipelineCache& cache = v2PipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.compute_psos.find(cache_key);
        if (it != cache.compute_psos.end()) return it->second;
    }

    MTL::Function* tcs = nullptr;
    {
        V2ProgramRegistry& reg = v2ProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it == reg.entries.end() || !it->second.tcs) return nullptr;
        tcs = it->second.tcs;
        tcs->retain();
    }

    NS::Error* err = nullptr;
    MTL::ComputePipelineState* pso =
        device->newComputePipelineState(tcs, &err);
    tcs->release();
    if (!pso) return nullptr;

    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto& slot = cache.compute_psos[cache_key];
        if (slot) {
            pso->release();
            return slot;
        }
        slot = pso;
    }
    return pso;
#else
    (void)mtl_device;
    (void)program_key;
    return nullptr;
#endif
}

const void* mglRenderV2ResolveTessPSO(void* mtl_device, uint64_t program_key,
                                      uint32_t color_format, uint32_t sample_count,
                                      uint8_t domain, uint8_t spacing,
                                      uint8_t winding, uint32_t max_factor,
                                      uint32_t control_point_count) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* device = static_cast<MTL::Device*>(mtl_device);
    if (!device || program_key == 0u) return nullptr;

    uint64_t cache_key = program_key;
    cache_key ^= (uint64_t)color_format << 1;
    cache_key ^= (uint64_t)sample_count << 33;
    cache_key ^= (uint64_t)domain << 41;
    cache_key ^= (uint64_t)spacing << 43;
    cache_key ^= (uint64_t)winding << 45;
    cache_key ^= (uint64_t)control_point_count << 48;
    cache_key ^= 0x7E55000000000000ull; /* tag tess PSOs away from VS+FS keys */

    V2PipelineCache& cache = v2PipelineCache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.render_psos.find(cache_key);
        if (it != cache.render_psos.end()) return it->second;
    }

    MTL::Function* tes = nullptr;
    MTL::Function* fs = nullptr;
    {
        V2ProgramRegistry& reg = v2ProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it == reg.entries.end() || !it->second.tes) return nullptr;
        tes = it->second.tes;
        tes->retain();
        if (it->second.fs) {
            fs = it->second.fs;
            fs->retain();
        }
    }

    MTL::RenderPipelineDescriptor* desc =
        MTL::RenderPipelineDescriptor::alloc()->init();
    if (!desc) {
        tes->release();
        if (fs) fs->release();
        return nullptr;
    }
    desc->setVertexFunction(tes);
    if (fs) desc->setFragmentFunction(fs);
    desc->setRasterSampleCount(sample_count ? sample_count : 1u);
    if (auto* ca = desc->colorAttachments()->object(0)) {
        ca->setPixelFormat(static_cast<MTL::PixelFormat>(
            color_format ? color_format
                         : (uint32_t)MTL::PixelFormatBGRA8Unorm));
        ca->setBlendingEnabled(false);
    }
    /* spacing matches lower_tess: 0=Integer, 1=FractionalOdd, 2=FractionalEven. */
    MTL::TessellationPartitionMode part = MTL::TessellationPartitionModeInteger;
    if (spacing == 1u)
        part = MTL::TessellationPartitionModeFractionalOdd;
    else if (spacing == 2u)
        part = MTL::TessellationPartitionModeFractionalEven;
    (void)domain;
    desc->setTessellationPartitionMode(part);
    desc->setMaxTessellationFactor(max_factor ? max_factor : 64u);
    desc->setTessellationFactorFormat(MTL::TessellationFactorFormatHalf);
    desc->setTessellationControlPointIndexType(
        MTL::TessellationControlPointIndexTypeNone);
    desc->setTessellationFactorStepFunction(
        MTL::TessellationFactorStepFunctionPerPatch);
    desc->setTessellationOutputWindingOrder(
        winding == 1u ? MTL::WindingClockwise : MTL::WindingCounterClockwise);

    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso =
        device->newRenderPipelineState(desc, &err);
    desc->release();
    tes->release();
    if (fs) fs->release();
    if (!pso) return nullptr;

    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto& slot = cache.render_psos[cache_key];
        if (slot) {
            pso->release();
            return slot;
        }
        slot = pso;
    }
    return pso;
#else
    (void)mtl_device;
    (void)program_key;
    (void)color_format;
    (void)sample_count;
    (void)domain;
    (void)spacing;
    (void)winding;
    (void)max_factor;
    (void)control_point_count;
    return nullptr;
#endif
}

void mglRenderV2UnregisterProgramFunctions(uint64_t program_key) {
    if (program_key == 0u) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    V2ProgramFunctions old{};
    {
        V2ProgramRegistry& reg = v2ProgramRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        auto it = reg.entries.find(program_key);
        if (it != reg.entries.end()) {
            old = it->second;
            reg.entries.erase(it);
        }
    }
    if (old.vs) old.vs->release();
    if (old.fs) old.fs->release();
    if (old.cs) old.cs->release();
    if (old.tes) old.tes->release();
    if (old.tcs) old.tcs->release();
    if (old.object_fn) old.object_fn->release();
    if (old.mesh_fn) old.mesh_fn->release();
#endif
}

void mglRenderV2SetPendingPresentDrawable(void* drawable) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    v2PresentState().set(static_cast<MTL::Drawable*>(drawable));
#else
    (void)drawable;
#endif
}

void mglRenderV2SetDefaultFramebufferTextures(void* color_tex,
                                              void* depth_tex,
                                              void* stencil_tex) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    v2DefaultFBState().set(static_cast<MTL::Texture*>(color_tex),
                           static_cast<MTL::Texture*>(depth_tex),
                           static_cast<MTL::Texture*>(stencil_tex));
#else
    (void)color_tex;
    (void)depth_tex;
    (void)stencil_tex;
#endif
}

void mglRenderV2SetDefaultFramebufferColorTexture(void* color_tex) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    v2DefaultFBState().setColor(static_cast<MTL::Texture*>(color_tex));
#else
    (void)color_tex;
#endif
}

uint32_t mglRenderV2GetDrawableResourceId(void* drawable_tex) {
    if (!drawable_tex || !mglRenderV2PacketPathEnabled()) return 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    V2DrawableRidCache& cache = v2DrawableRidCache();
    const uint32_t cur_epoch = mglRenderV2RuntimeEpoch();
    uint32_t old_rid = 0u;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.last_tex == drawable_tex && cache.last_epoch == cur_epoch && cache.last_rid != 0u) {
            return cache.last_rid;
        }
        if (cache.last_epoch == cur_epoch && cache.last_rid != 0u) {
            old_rid = cache.last_rid;
        }
        cache.last_tex = nullptr;
        cache.last_rid = 0u;
    }
    if (old_rid != 0u) {
        mglRenderV2RetireResource(old_rid);
    }
    const uint32_t rid = mglRenderV2PublishDistinctResource(
        0u, MGL_RENDER_V2_RES_TEXTURE, drawable_tex);
    if (rid != 0u) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.last_tex = drawable_tex;
        cache.last_epoch = cur_epoch;
        cache.last_rid = rid;
    }
    return rid;
#else
    return 0u;
#endif
}

void mglRenderV2GetDefaultFramebufferSize(uint32_t* out_width,
                                          uint32_t* out_height) {
    if (out_width) *out_width = 0u;
    if (out_height) *out_height = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    v2DefaultFBState().getSize(out_width, out_height);
#endif
}

bool mglRenderV2AllocUniformSlice(uint32_t size,
                                  uint32_t align,
                                  uint32_t* out_res_id,
                                  uint32_t* out_offset,
                                  void** out_cpu_ptr) {
    if (out_res_id) *out_res_id = 0u;
    if (out_offset) *out_offset = 0u;
    if (out_cpu_ptr) *out_cpu_ptr = nullptr;
    if (size == 0u || !mglRenderV2PacketPathEnabled()) return false;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.v2Runtime && r.device) {
        mglRenderV2InitLocked(r);
    }
    if (!r.v2Runtime) return false;
    MGLMemoryPool* pool = mglV2RuntimeMemoryPool(r.v2Runtime);
    MGLResourceTable* tbl = mglV2RuntimeResources(r.v2Runtime);
    MGLTimeline* tl = mglV2RuntimeTimeline(r.v2Runtime);
    if (!pool || !tbl) return false;
    const MGLTimelineValue cur_tl = tl ? mglTimelineCurrentValue(tl) : 0u;
    MGLUploadSlice slice{};
    if (!mglMemoryPoolAllocUpload(pool, size, align ? align : 256u, cur_tl, &slice)) {
        return false;
    }
    if (!slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
        return false;
    }
    uint32_t res_id = MGL_RESOURCE_ID_INVALID;
    V2UploadRingRegistry& reg = v2UploadRingRegistry();
    {
        std::lock_guard<std::mutex> rlock(reg.mutex);
        auto it = reg.buf_to_id.find(slice.mtl_buffer);
        if (it != reg.buf_to_id.end()) {
            res_id = it->second;
        }
    }
    if (res_id == MGL_RESOURCE_ID_INVALID) {
        res_id = mglResourceTableAlloc(tbl, MGL_RES_BUFFER, slice.mtl_buffer,
                                       slice.offset + slice.size, true);
        if (res_id == MGL_RESOURCE_ID_INVALID) return false;
        if (!slice.is_overflow) {
            std::lock_guard<std::mutex> rlock(reg.mutex);
            reg.buf_to_id.emplace(slice.mtl_buffer, res_id);
        }
    }
    if (out_res_id) *out_res_id = res_id;
    if (out_offset) *out_offset = static_cast<uint32_t>(slice.offset);
    if (out_cpu_ptr) *out_cpu_ptr = slice.cpu_ptr;
    return true;
#else
    (void)align;
    return false;
#endif
}

void mglRenderV2SetMaxShaderCompilerThreads(uint32_t count) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (rt) {
        MGLCompileService* svc = mglV2RuntimeCompiler(rt);
        if (svc) mglCompileServiceSetMaxThreads(svc, count);
    }
#else
    (void)count;
#endif
}

namespace {

struct V2CullNote {
    void* buffer = nullptr;
    uint32_t first_instance = 0;
    uint32_t instance_stride = 0;
    uint32_t distance_count = 0;
    void* index_plan = nullptr;
    void* index_buf = nullptr;
};

constexpr uint32_t kV2CullNotes = 8u;
V2CullNote g_v2_cull_notes[kV2CullNotes];
uint32_t g_v2_cull_w = 0;
uint32_t g_v2_cull_r = 0;
std::mutex g_v2_cull_mu;

void v2CullRelease(void* buffer) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (buffer) static_cast<MTL::Buffer*>(buffer)->release();
#else
    (void)buffer;
#endif
}

void v2CullReleasePlan(void* plan) {
    if (!plan) return;
    auto* typed = static_cast<MGLCullDistanceIndexPlan*>(plan);
    mglRenderDestroyCullDistanceIndexPlan(&typed);
}

}  // namespace

namespace {
struct V2XfbNote {
    uint32_t resource_id = 0;
    uint32_t byte_offset = 0;
    uint32_t resource_id_1 = 0;
    uint32_t byte_offset_1 = 0;
    uint32_t prim_limit = 0;
};
constexpr uint32_t kV2XfbNotes = 64u;
V2XfbNote g_v2_xfb_notes[kV2XfbNotes];
uint32_t g_v2_xfb_w = 0;
uint32_t g_v2_xfb_r = 0;
std::mutex g_v2_xfb_mu;
}

std::atomic<uint32_t *> g_v2_xfb_written{nullptr};

void mglRenderV2ArmMeshXfbWritten(void) {
    g_v2_xfb_written.store(nullptr, std::memory_order_release);
}

void mglRenderV2NoteMeshXfbWrittenPtr(void *word) {
    g_v2_xfb_written.store(static_cast<uint32_t *>(word), std::memory_order_release);
}

uint32_t mglRenderV2ReadMeshXfbWritten(void) {
    uint32_t *word = g_v2_xfb_written.load(std::memory_order_acquire);
    return word ? *word : 0u;
}

struct V2PlainNote {
    int32_t words[4];
};
constexpr uint32_t kV2PlainNotes = 64u;
V2PlainNote g_v2_plain_notes[kV2PlainNotes];
uint32_t g_v2_plain_w = 0;
uint32_t g_v2_plain_r = 0;
std::mutex g_v2_plain_mu;

void mglRenderV2NoteMeshPlain(const int32_t words[4]) {
    if (!words) return;
    std::lock_guard<std::mutex> lock(g_v2_plain_mu);
    if (g_v2_plain_w - g_v2_plain_r >= kV2PlainNotes) g_v2_plain_r++;
    V2PlainNote& n = g_v2_plain_notes[g_v2_plain_w % kV2PlainNotes];
    std::memcpy(n.words, words, sizeof(n.words));
    g_v2_plain_w++;
}

int mglRenderV2TakeMeshPlain(int32_t words[4]) {
    if (!words) return 0;
    std::lock_guard<std::mutex> lock(g_v2_plain_mu);
    if (g_v2_plain_r == g_v2_plain_w) return 0;
    const V2PlainNote& n = g_v2_plain_notes[g_v2_plain_r % kV2PlainNotes];
    std::memcpy(words, n.words, sizeof(n.words));
    g_v2_plain_r++;
    return 1;
}

constexpr uint32_t kV2BaseNotes = 64u;
uint32_t g_v2_base_notes[kV2BaseNotes];
uint32_t g_v2_base_w = 0;
uint32_t g_v2_base_r = 0;
std::mutex g_v2_base_mu;

void mglRenderV2NoteMeshBase(uint32_t base_instance) {
    std::lock_guard<std::mutex> lock(g_v2_base_mu);
    if (g_v2_base_w - g_v2_base_r >= kV2BaseNotes) g_v2_base_r++;
    g_v2_base_notes[g_v2_base_w % kV2BaseNotes] = base_instance;
    g_v2_base_w++;
}

int mglRenderV2TakeMeshBase(uint32_t *base_instance) {
    if (!base_instance) return 0;
    std::lock_guard<std::mutex> lock(g_v2_base_mu);
    if (g_v2_base_r == g_v2_base_w) return 0;
    *base_instance = g_v2_base_notes[g_v2_base_r % kV2BaseNotes];
    g_v2_base_r++;
    return 1;
}

constexpr uint32_t kV2AtomicNotes = 64u;
uint32_t g_v2_atomic_notes[kV2AtomicNotes];
uint32_t g_v2_atomic_w = 0;
uint32_t g_v2_atomic_r = 0;
std::mutex g_v2_atomic_mu;

void mglRenderV2NoteMeshAtomic(uint32_t resource_id) {
    std::lock_guard<std::mutex> lock(g_v2_atomic_mu);
    if (g_v2_atomic_w - g_v2_atomic_r >= kV2AtomicNotes) g_v2_atomic_r++;
    g_v2_atomic_notes[g_v2_atomic_w % kV2AtomicNotes] = resource_id;
    g_v2_atomic_w++;
}

int mglRenderV2TakeMeshAtomic(uint32_t *resource_id) {
    if (!resource_id) return 0;
    std::lock_guard<std::mutex> lock(g_v2_atomic_mu);
    if (g_v2_atomic_r == g_v2_atomic_w) return 0;
    *resource_id = g_v2_atomic_notes[g_v2_atomic_r % kV2AtomicNotes];
    g_v2_atomic_r++;
    return 1;
}

constexpr uint32_t kV2ResNotes = 64u;
uint32_t g_v2_ssbo_notes[kV2ResNotes];
uint32_t g_v2_ssbo_sizes[kV2ResNotes];
uint32_t g_v2_ssbo_w = 0;
uint32_t g_v2_ssbo_r = 0;
std::mutex g_v2_ssbo_mu;
uint32_t g_v2_ubo_notes[kV2ResNotes];
uint32_t g_v2_ubo_w = 0;
uint32_t g_v2_ubo_r = 0;
std::mutex g_v2_ubo_mu;
uint32_t g_v2_image_notes[kV2ResNotes];
uint32_t g_v2_image_w = 0;
uint32_t g_v2_image_r = 0;
std::mutex g_v2_image_mu;
uint32_t g_v2_tex_notes[kV2ResNotes];
uint32_t g_v2_smp_notes[kV2ResNotes];
uint32_t g_v2_tex_w = 0;
uint32_t g_v2_tex_r = 0;
std::mutex g_v2_tex_mu;

void mglRenderV2NoteMeshSsbo(uint32_t resource_id, uint32_t byte_size) {
    std::lock_guard<std::mutex> lock(g_v2_ssbo_mu);
    if (g_v2_ssbo_w - g_v2_ssbo_r >= kV2ResNotes) g_v2_ssbo_r++;
    g_v2_ssbo_notes[g_v2_ssbo_w % kV2ResNotes] = resource_id;
    g_v2_ssbo_sizes[g_v2_ssbo_w % kV2ResNotes] = byte_size;
    g_v2_ssbo_w++;
}

int mglRenderV2TakeMeshSsbo(uint32_t *resource_id, uint32_t *byte_size) {
    if (!resource_id || !byte_size) return 0;
    std::lock_guard<std::mutex> lock(g_v2_ssbo_mu);
    if (g_v2_ssbo_r == g_v2_ssbo_w) return 0;
    *resource_id = g_v2_ssbo_notes[g_v2_ssbo_r % kV2ResNotes];
    *byte_size = g_v2_ssbo_sizes[g_v2_ssbo_r % kV2ResNotes];
    g_v2_ssbo_r++;
    return 1;
}

void mglRenderV2NoteMeshUbo(uint32_t resource_id) {
    std::lock_guard<std::mutex> lock(g_v2_ubo_mu);
    if (g_v2_ubo_w - g_v2_ubo_r >= kV2ResNotes) g_v2_ubo_r++;
    g_v2_ubo_notes[g_v2_ubo_w % kV2ResNotes] = resource_id;
    g_v2_ubo_w++;
}

int mglRenderV2TakeMeshUbo(uint32_t *resource_id) {
    if (!resource_id) return 0;
    std::lock_guard<std::mutex> lock(g_v2_ubo_mu);
    if (g_v2_ubo_r == g_v2_ubo_w) return 0;
    *resource_id = g_v2_ubo_notes[g_v2_ubo_r % kV2ResNotes];
    g_v2_ubo_r++;
    return 1;
}

void mglRenderV2NoteMeshImage(uint32_t resource_id) {
    std::lock_guard<std::mutex> lock(g_v2_image_mu);
    if (g_v2_image_w - g_v2_image_r >= kV2ResNotes) g_v2_image_r++;
    g_v2_image_notes[g_v2_image_w % kV2ResNotes] = resource_id;
    g_v2_image_w++;
}

int mglRenderV2TakeMeshImage(uint32_t *resource_id) {
    if (!resource_id) return 0;
    std::lock_guard<std::mutex> lock(g_v2_image_mu);
    if (g_v2_image_r == g_v2_image_w) return 0;
    *resource_id = g_v2_image_notes[g_v2_image_r % kV2ResNotes];
    g_v2_image_r++;
    return 1;
}

void mglRenderV2NoteMeshTex(uint32_t texture_id, uint32_t sampler_id) {
    std::lock_guard<std::mutex> lock(g_v2_tex_mu);
    if (g_v2_tex_w - g_v2_tex_r >= kV2ResNotes) g_v2_tex_r++;
    g_v2_tex_notes[g_v2_tex_w % kV2ResNotes] = texture_id;
    g_v2_smp_notes[g_v2_tex_w % kV2ResNotes] = sampler_id;
    g_v2_tex_w++;
}

int mglRenderV2TakeMeshTex(uint32_t *texture_id, uint32_t *sampler_id) {
    if (!texture_id || !sampler_id) return 0;
    std::lock_guard<std::mutex> lock(g_v2_tex_mu);
    if (g_v2_tex_r == g_v2_tex_w) return 0;
    *texture_id = g_v2_tex_notes[g_v2_tex_r % kV2ResNotes];
    *sampler_id = g_v2_smp_notes[g_v2_tex_r % kV2ResNotes];
    g_v2_tex_r++;
    return 1;
}

void mglRenderV2NoteMeshXfb(uint32_t resource_id, uint32_t byte_offset) {
    std::lock_guard<std::mutex> lock(g_v2_xfb_mu);
    if (g_v2_xfb_w - g_v2_xfb_r >= kV2XfbNotes) g_v2_xfb_r++;
    V2XfbNote& n = g_v2_xfb_notes[g_v2_xfb_w % kV2XfbNotes];
    n.resource_id = resource_id;
    n.byte_offset = byte_offset;
    n.resource_id_1 = 0u;
    n.byte_offset_1 = 0u;
    n.prim_limit = 0u;
    g_v2_xfb_w++;
}

void mglRenderV2NoteMeshXfb2(uint32_t id0, uint32_t off0,
                             uint32_t id1, uint32_t off1) {
    std::lock_guard<std::mutex> lock(g_v2_xfb_mu);
    if (g_v2_xfb_w - g_v2_xfb_r >= kV2XfbNotes) g_v2_xfb_r++;
    V2XfbNote& n = g_v2_xfb_notes[g_v2_xfb_w % kV2XfbNotes];
    n.resource_id = id0;
    n.byte_offset = off0;
    n.resource_id_1 = id1;
    n.byte_offset_1 = off1;
    n.prim_limit = 0u;
    g_v2_xfb_w++;
}

void mglRenderV2NoteMeshXfbLimit(uint32_t prim_limit) {
    std::lock_guard<std::mutex> lock(g_v2_xfb_mu);
    if (g_v2_xfb_r == g_v2_xfb_w) return;
    g_v2_xfb_notes[(g_v2_xfb_w - 1u) % kV2XfbNotes].prim_limit = prim_limit;
}

int mglRenderV2TakeMeshXfb2(uint32_t *id0, uint32_t *off0,
                            uint32_t *id1, uint32_t *off1,
                            uint32_t *prim_limit) {
    std::lock_guard<std::mutex> lock(g_v2_xfb_mu);
    if (g_v2_xfb_r == g_v2_xfb_w) return 0;
    const V2XfbNote& n = g_v2_xfb_notes[g_v2_xfb_r % kV2XfbNotes];
    if (id0) *id0 = n.resource_id;
    if (off0) *off0 = n.byte_offset;
    if (id1) *id1 = n.resource_id_1;
    if (off1) *off1 = n.byte_offset_1;
    if (prim_limit) *prim_limit = n.prim_limit;
    g_v2_xfb_r++;
    return 1;
}

int mglRenderV2TakeMeshXfb(uint32_t* resource_id, uint32_t* byte_offset) {
    std::lock_guard<std::mutex> lock(g_v2_xfb_mu);
    if (g_v2_xfb_r == g_v2_xfb_w) return 0;
    const V2XfbNote& n = g_v2_xfb_notes[g_v2_xfb_r % kV2XfbNotes];
    if (resource_id) *resource_id = n.resource_id;
    if (byte_offset) *byte_offset = n.byte_offset;
    g_v2_xfb_r++;
    return 1;
}

void mglRenderV2NoteCullCapture(void* buffer, uint32_t first_instance,
                                uint32_t instance_stride,
                                uint32_t distance_count, void* index_plan,
                                void* index_buf) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (buffer) static_cast<MTL::Buffer*>(buffer)->retain();
#endif
    std::lock_guard<std::mutex> lock(g_v2_cull_mu);
    if (g_v2_cull_w - g_v2_cull_r >= kV2CullNotes) {
        V2CullNote& old = g_v2_cull_notes[g_v2_cull_r % kV2CullNotes];
        v2CullRelease(old.buffer);
        v2CullReleasePlan(old.index_plan);
        g_v2_cull_r++;
    }
    V2CullNote& n = g_v2_cull_notes[g_v2_cull_w % kV2CullNotes];
    n.buffer = buffer;
    n.first_instance = first_instance;
    n.instance_stride = instance_stride;
    n.distance_count = distance_count;
    n.index_plan = index_plan;
    n.index_buf = index_buf;
    g_v2_cull_w++;
}

int mglRenderV2IssueCullArrayDraw(void* shadow_ptr, uint32_t gl_mode,
                                  uint32_t first, uint32_t count,
                                  uint32_t instances, uint32_t base_instance) {
    V2CullNote note{};
    {
        std::lock_guard<std::mutex> lock(g_v2_cull_mu);
        if (g_v2_cull_r == g_v2_cull_w) return 0;
        note = g_v2_cull_notes[g_v2_cull_r % kV2CullNotes];
        g_v2_cull_r++;
    }
#ifndef MGL_PLATFORM_SHELL_SMOKE
    struct ReleaseNote {
        void* buffer;
        void* plan;
        ~ReleaseNote() {
            v2CullRelease(buffer);
            v2CullReleasePlan(plan);
        }
    } release{note.buffer, note.index_plan};
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!note.buffer || !shadow || !shadow->encoder || count == 0u || instances == 0u)
        return 0;
    auto* enc = static_cast<MTL::RenderCommandEncoder*>(shadow->encoder);
    const uint32_t distances =
        note.distance_count > 8u ? 8u : note.distance_count;
    auto bind = [&](uint32_t prim_first, const uint32_t* expl, uint32_t expl_n) {
        enc->setVertexBuffer(static_cast<MTL::Buffer*>(note.buffer), 0u,
                             kMGLCullDistanceVertexBufferIndex);
        MGLCullDistanceEmuParams params;
        mglRenderFillCullDistanceEmuParams(
            mglRenderPrimitiveVertexCountForMode(gl_mode), prim_first, expl,
            expl_n, 0u, 32u, distances, note.first_instance,
            note.instance_stride, &params);
        enc->setVertexBytes(&params, sizeof(params),
                            kMGLCullDistanceParamsBufferIndex);
    };
    void* device = nullptr;
    {
        mgl::Renderer& r = mgl::renderer();
        std::lock_guard<std::mutex> lock(r.mutex);
        device = r.device;
    }
    MGLCullDistanceIndexPlan* plan = nullptr;
    void* index_buf = nullptr;
    uint64_t prim_count = 0u;
    const int rc = mglRenderCreateCullDistanceArrayPlan(
        device, gl_mode, static_cast<int32_t>(first), count, &plan, &index_buf,
        &prim_count);
    if (rc != 0 || !plan) {
        bind(first, nullptr, 0u);
        if (plan) mglRenderDestroyCullDistanceIndexPlan(&plan);
        return 0;
    }
    for (uint64_t i = 0u; i < prim_count; ++i) {
        MGLRenderCullDistancePrimitive prim{};
        if (mglRenderGetCullDistanceIndexPrimitive(plan, i, &prim) != 0) break;
        if (prim.index_count == 0u) {
            bind(prim.vertices[0], nullptr, 0u);
            mglEncoderShadowDrawPrimitives(shadow, prim.primitive_type,
                                           prim.vertices[0], 2u, instances,
                                           base_instance);
        } else if (index_buf) {
            bind(first, prim.vertices, prim.vertex_count);
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, prim.primitive_type, prim.index_count, 1u, index_buf,
                prim.index_buffer_offset, instances, 0, base_instance);
        }
    }
    mglRenderDestroyCullDistanceIndexPlan(&plan);
    return 1;
#else
    (void)shadow_ptr;
    (void)gl_mode;
    (void)first;
    (void)count;
    (void)instances;
    (void)base_instance;
    v2CullRelease(note.buffer);
    v2CullReleasePlan(note.index_plan);
    return 0;
#endif
}

int mglRenderV2IssueCullIndexedDraw(void* shadow_ptr, uint32_t gl_mode,
                                    uint32_t instances,
                                    uint32_t base_instance) {
    V2CullNote note{};
    {
        std::lock_guard<std::mutex> lock(g_v2_cull_mu);
        if (g_v2_cull_r == g_v2_cull_w) return 0;
        note = g_v2_cull_notes[g_v2_cull_r % kV2CullNotes];
        g_v2_cull_r++;
    }
#ifndef MGL_PLATFORM_SHELL_SMOKE
    struct ReleaseNote {
        void* buffer;
        void* plan;
        ~ReleaseNote() {
            v2CullRelease(buffer);
            v2CullReleasePlan(plan);
        }
    } release{note.buffer, note.index_plan};
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!note.buffer || !shadow || !shadow->encoder || !note.index_plan ||
        instances == 0u)
        return 0;
    auto* enc = static_cast<MTL::RenderCommandEncoder*>(shadow->encoder);
    const uint32_t distances =
        note.distance_count > 8u ? 8u : note.distance_count;
    auto* plan = static_cast<MGLCullDistanceIndexPlan*>(note.index_plan);
    for (uint64_t i = 0u; i < 1048576u; ++i) {
        MGLRenderCullDistancePrimitive prim{};
        if (mglRenderGetCullDistanceIndexPrimitive(plan, i, &prim) != 0)
            break;
        if (prim.index_count == 0u) {
            enc->setVertexBuffer(static_cast<MTL::Buffer*>(note.buffer), 0u,
                                 kMGLCullDistanceVertexBufferIndex);
            MGLCullDistanceEmuParams params;
            mglRenderFillCullDistanceEmuParams(
                mglRenderPrimitiveVertexCountForMode(gl_mode), prim.vertices[0],
                nullptr, 0u, 0u, 32u, distances, note.first_instance,
                note.instance_stride, &params);
            enc->setVertexBytes(&params, sizeof(params),
                                kMGLCullDistanceParamsBufferIndex);
            mglEncoderShadowDrawPrimitives(shadow, prim.primitive_type,
                                           prim.vertices[0], 2u, instances,
                                           base_instance);
        } else if (note.index_buf) {
            enc->setVertexBuffer(static_cast<MTL::Buffer*>(note.buffer), 0u,
                                 kMGLCullDistanceVertexBufferIndex);
            MGLCullDistanceEmuParams params;
            mglRenderFillCullDistanceEmuParams(
                mglRenderPrimitiveVertexCountForMode(gl_mode), 0u, prim.vertices,
                prim.vertex_count, 0u, 32u, distances, note.first_instance,
                note.instance_stride, &params);
            enc->setVertexBytes(&params, sizeof(params),
                                kMGLCullDistanceParamsBufferIndex);
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, prim.primitive_type, prim.index_count, 1u,
                static_cast<MTL::Buffer*>(note.index_buf),
                prim.index_buffer_offset, instances, 0, base_instance);
        }
    }
    return 1;
#else
    (void)shadow_ptr;
    (void)gl_mode;
    (void)instances;
    (void)base_instance;
    v2CullRelease(note.buffer);
    v2CullReleasePlan(note.index_plan);
    return 0;
#endif
}

extern "C" {
void* mglNewTriangleFanArrayIndexBuffer(void* device,
                                        size_t vertex_count,
                                        size_t* out_count);
void* mglNewAdjacencyArrayIndexBuffer(void* device,
                                      uint32_t mode,
                                      size_t vertex_count,
                                      size_t* out_count);
}

int mglRenderV2IssueEmulatedArrayDraw(void* renderer_user,
                                      void* shadow_ptr,
                                      void* memory_pool_ptr,
                                      void* timeline_ptr,
                                      uint32_t gl_mode,
                                      uint32_t first,
                                      uint32_t count,
                                      uint32_t instances,
                                      uint32_t base_instance) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!shadow || !shadow->encoder) return 0;
    void* device = mglRenderV2MtlDevice(renderer_user);
    if (!device) return 0;
    auto* pool = static_cast<MGLMemoryPool*>(memory_pool_ptr);
    auto* tl = static_cast<MGLTimeline*>(timeline_ptr);

    if (gl_mode == 0x0006u /* GL_TRIANGLE_FAN */) {
        if (count < 3u || instances == 0u) return 1;
        const uint32_t tri_count = count - 2u;
        const uint64_t out_indices = static_cast<uint64_t>(tri_count) * 3u;
        if (out_indices > UINT32_MAX) return 1;
        size_t cached_count = 0u;
        void* fan_buf = mglNewTriangleFanArrayIndexBuffer(device, count, &cached_count);
        if (fan_buf && cached_count == static_cast<size_t>(out_indices)) {
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 3u /* MTLPrimitiveTypeTriangle */,
                static_cast<uint32_t>(out_indices), 1u /* UInt32 */,
                fan_buf, 0u, instances, static_cast<int32_t>(first), base_instance);
            return 1;
        }
        if (pool) {
            const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;
            MGLUploadSlice slice{};
            if (mglMemoryPoolAllocUpload(pool, out_indices * sizeof(uint32_t), 4u, cur_tl, &slice) &&
                slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
                auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
                for (uint32_t t = 0u; t < tri_count; ++t) {
                    dst[t * 3u + 0u] = 0u;
                    dst[t * 3u + 1u] = t + 1u;
                    dst[t * 3u + 2u] = t + 2u;
                }
                mglEncoderShadowDrawIndexedPrimitives(
                    shadow, 3u /* MTLPrimitiveTypeTriangle */,
                    static_cast<uint32_t>(out_indices), 1u /* UInt32 */,
                    slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                    instances, static_cast<int32_t>(first), base_instance);
                return 1;
            }
        }
        return 1;
    }

    if (gl_mode == 0x0002u /* GL_LINE_LOOP */) {
        if (count < 2u || instances == 0u) return 1;
        const uint64_t out_indices = static_cast<uint64_t>(count) + 1u;
        if (out_indices > UINT32_MAX || !pool) return 1;
        const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;
        MGLUploadSlice slice{};
        if (mglMemoryPoolAllocUpload(pool, out_indices * sizeof(uint32_t), 4u, cur_tl, &slice) &&
            slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
            auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
            for (uint32_t i = 0u; i < count; ++i) dst[i] = i;
            dst[count] = 0u;
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 2u /* MTLPrimitiveTypeLineStrip */,
                static_cast<uint32_t>(out_indices), 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, static_cast<int32_t>(first), base_instance);
        }
        return 1;
    }

    if (gl_mode >= 0x000Au && gl_mode <= 0x000Du) {
        if (count == 0u || instances == 0u) return 1;
        const uint32_t mtl_prim = mglRenderAdjacencyMetalPrimitiveType(gl_mode);
        if (mtl_prim == 0xFFFFFFFFu) return 1;
        size_t adj_count = 0u;
        void* adj_buf = mglNewAdjacencyArrayIndexBuffer(device, gl_mode, count, &adj_count);
        if (!adj_buf || adj_count == 0u || adj_count > UINT32_MAX) return 1;
        mglEncoderShadowDrawIndexedPrimitives(
            shadow, mtl_prim, static_cast<uint32_t>(adj_count), 1u /* UInt32 */,
            adj_buf, 0u, instances, static_cast<int32_t>(first), base_instance);
        return 1;
    }
    return 0;
#else
    (void)renderer_user; (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)first; (void)count; (void)instances; (void)base_instance;
    return 0;
#endif
}

int mglRenderV2IssueEmulatedIndexedDraw(void* renderer_user,
                                        void* shadow_ptr,
                                        void* memory_pool_ptr,
                                        void* timeline_ptr,
                                        uint32_t gl_mode,
                                        uint16_t pkt_flags,
                                        const void* ibo_mtl,
                                        uint32_t index_offset,
                                        uint32_t count,
                                        uint32_t instances,
                                        int32_t base_vertex,
                                        uint32_t base_instance,
                                        uint32_t restart_enable,
                                        uint32_t restart_fixed,
                                        uint32_t restart_index) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    auto* shadow = static_cast<MGLEncoderShadow*>(shadow_ptr);
    if (!shadow || !shadow->encoder || !ibo_mtl) return 0;
    auto* pool = static_cast<MGLMemoryPool*>(memory_pool_ptr);
    if (!pool) return 0;
    (void)renderer_user;

    const bool is_u32 = (pkt_flags & MGL_PKT_FLAG_INDEX_U32) != 0u;
    const bool is_u8 = !is_u32 && (pkt_flags & MGL_PKT_FLAG_INDEX_U8) != 0u;
    const uint32_t elem_width = is_u32 ? 4u : (is_u8 ? 1u : 2u);
    const bool is_emulated_mode =
        (gl_mode == 0x0002u /* GL_LINE_LOOP */ ||
         gl_mode == 0x0006u /* GL_TRIANGLE_FAN */ ||
         (gl_mode >= 0x000Au && gl_mode <= 0x000Du));
    if (!is_emulated_mode && !is_u8) return 0;
    if (count == 0u || instances == 0u) return 1;

    auto* ibo = const_cast<MTL::Buffer*>(static_cast<const MTL::Buffer*>(ibo_mtl));
    const uint8_t* ibo_bytes = static_cast<const uint8_t*>(ibo->contents());
    const uint64_t ibo_len = static_cast<uint64_t>(ibo->length());
    const uint64_t needed = static_cast<uint64_t>(count) * elem_width;
    if (!ibo_bytes || index_offset > ibo_len || needed > ibo_len - index_offset) {
        return 1;
    }
    const uint8_t* src = ibo_bytes + index_offset;
    auto read_idx = [&](uint32_t i) -> uint32_t {
        if (elem_width == 1u) return static_cast<uint32_t>(src[i]);
        if (elem_width == 2u) {
            uint16_t v = 0u;
            std::memcpy(&v, src + static_cast<size_t>(i) * 2u, sizeof(v));
            return static_cast<uint32_t>(v);
        }
        uint32_t v = 0u;
        std::memcpy(&v, src + static_cast<size_t>(i) * 4u, sizeof(v));
        return v;
    };

    const bool has_restart =
        ((pkt_flags & MGL_PKT_FLAG_PRIMITIVE_RESTART) != 0u) ||
        restart_enable != 0u || restart_fixed != 0u;
    const uint32_t fixed_val =
        (elem_width == 1u) ? 0xFFu : ((elem_width == 2u) ? 0xFFFFu : 0xFFFFFFFFu);
    const uint32_t ridx = restart_fixed
        ? fixed_val
        : (elem_width == 1u ? (restart_index & 0xFFu)
                            : (elem_width == 2u ? (restart_index & 0xFFFFu) : restart_index));
    auto* tl = static_cast<MGLTimeline*>(timeline_ptr);
    const MGLTimelineValue cur_tl = tl ? (mglTimelineCurrentValue(tl) + 1u) : 1u;

    if (gl_mode == 0x0006u /* GL_TRIANGLE_FAN */) {
        if (count < 3u) return 1;
        const uint64_t max_out = static_cast<uint64_t>(count - 2u) * 3u;
        if (max_out > UINT32_MAX) return 1;
        MGLUploadSlice slice{};
        if (!mglMemoryPoolAllocUpload(pool, max_out * sizeof(uint32_t), 4u, cur_tl, &slice) ||
            !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
            return 1;
        }
        auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
        uint32_t out_count = 0u;
        if (!has_restart) {
            const uint32_t c = read_idx(0u);
            const uint32_t tri_count = count - 2u;
            for (uint32_t t = 0u; t < tri_count; ++t) {
                dst[out_count++] = c;
                dst[out_count++] = read_idx(t + 1u);
                dst[out_count++] = read_idx(t + 2u);
            }
        } else {
            uint32_t fan_len = 0u;
            uint32_t fan_center = 0u;
            uint32_t fan_prev = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t v = read_idx(i);
                if (v == ridx) {
                    fan_len = 0u;
                    continue;
                }
                if (fan_len == 0u) {
                    fan_center = v;
                    fan_len = 1u;
                } else if (fan_len == 1u) {
                    fan_prev = v;
                    fan_len = 2u;
                } else {
                    dst[out_count++] = fan_center;
                    dst[out_count++] = fan_prev;
                    dst[out_count++] = v;
                    fan_prev = v;
                    fan_len++;
                }
            }
        }
        if (out_count > 0u) {
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 3u /* MTLPrimitiveTypeTriangle */, out_count, 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
        }
        return 1;
    }

    if (gl_mode == 0x0002u /* GL_LINE_LOOP */) {
        if (count < 2u) return 1;
        if (!has_restart) {
            const uint64_t out_count = static_cast<uint64_t>(count) + 1u;
            if (out_count > UINT32_MAX) return 1;
            MGLUploadSlice slice{};
            if (!mglMemoryPoolAllocUpload(pool, out_count * sizeof(uint32_t), 4u, cur_tl, &slice) ||
                !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
                return 1;
            }
            auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
            for (uint32_t i = 0u; i < count; ++i) dst[i] = read_idx(i);
            dst[count] = dst[0];
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 2u /* MTLPrimitiveTypeLineStrip */,
                static_cast<uint32_t>(out_count), 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
            return 1;
        }
        const uint64_t max_out = static_cast<uint64_t>(count) * 2u;
        if (max_out > UINT32_MAX) return 1;
        MGLUploadSlice slice{};
        if (!mglMemoryPoolAllocUpload(pool, max_out * sizeof(uint32_t), 4u, cur_tl, &slice) ||
            !slice.mtl_buffer || !slice.cpu_ptr || slice.offset > UINT32_MAX) {
            return 1;
        }
        auto* dst = reinterpret_cast<uint32_t*>(slice.cpu_ptr);
        uint32_t out_count = 0u;
        uint32_t loop_len = 0u;
        uint32_t loop_first = 0u;
        uint32_t loop_prev = 0u;
        auto close_loop = [&]() {
            if (loop_len >= 2u) {
                dst[out_count++] = loop_prev;
                dst[out_count++] = loop_first;
            }
            loop_len = 0u;
        };
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t v = read_idx(i);
            if (v == ridx) {
                close_loop();
                continue;
            }
            if (loop_len == 0u) {
                loop_first = v;
                loop_prev = v;
                loop_len = 1u;
            } else {
                dst[out_count++] = loop_prev;
                dst[out_count++] = v;
                loop_prev = v;
                loop_len++;
            }
        }
        close_loop();
        if (out_count > 0u) {
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, 1u /* MTLPrimitiveTypeLine */, out_count, 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
        }
        return 1;
    }

    if (gl_mode >= 0x000Au && gl_mode <= 0x000Du) {
        const uint32_t mtl_prim = mglRenderAdjacencyMetalPrimitiveType(gl_mode);
        if (mtl_prim == 0xFFFFFFFFu) return 1;
        uint32_t* expanded = nullptr;
        uint64_t expanded_count = 0u;
        if (mglRenderExpandAdjacencyElementIndices(
                gl_mode, src, elem_width, count, &expanded, &expanded_count) != 0 ||
            !expanded || expanded_count == 0u || expanded_count > UINT32_MAX) {
            std::free(expanded);
            return 1;
        }
        MGLUploadSlice slice{};
        if (mglMemoryPoolAllocUpload(pool, expanded_count * sizeof(uint32_t), 4u, cur_tl, &slice) &&
            slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
            std::memcpy(slice.cpu_ptr, expanded,
                        static_cast<size_t>(expanded_count) * sizeof(uint32_t));
            mglEncoderShadowDrawIndexedPrimitives(
                shadow, mtl_prim, static_cast<uint32_t>(expanded_count), 1u /* UInt32 */,
                slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
                instances, base_vertex, base_instance);
        }
        std::free(expanded);
        return 1;
    }

    /* Native primitive mode with GL_UNSIGNED_BYTE indices: widen u8 -> u16. */
    MGLUploadSlice slice{};
    if (mglMemoryPoolAllocUpload(pool, static_cast<uint64_t>(count) * sizeof(uint16_t),
                                 4u, cur_tl, &slice) &&
        slice.mtl_buffer && slice.cpu_ptr && slice.offset <= UINT32_MAX) {
        auto* dst16 = reinterpret_cast<uint16_t*>(slice.cpu_ptr);
        for (uint32_t i = 0u; i < count; ++i) {
            const uint8_t b = src[i];
            dst16[i] = (has_restart && static_cast<uint32_t>(b) == ridx)
                ? static_cast<uint16_t>(0xFFFFu)
                : static_cast<uint16_t>(b);
        }
        uint32_t mtl_prim = 3u;
        switch (gl_mode) {
            case 0x0000u: mtl_prim = 0u; break;
            case 0x0001u: mtl_prim = 1u; break;
            case 0x0003u: mtl_prim = 2u; break;
            case 0x0005u: mtl_prim = 4u; break;
            default:      mtl_prim = 3u; break;
        }
        mglEncoderShadowDrawIndexedPrimitives(
            shadow, mtl_prim, count, 0u /* UInt16 */,
            slice.mtl_buffer, static_cast<uint32_t>(slice.offset),
            instances, base_vertex, base_instance);
    }
    return 1;
#else
    (void)renderer_user; (void)shadow_ptr; (void)memory_pool_ptr; (void)timeline_ptr;
    (void)gl_mode; (void)pkt_flags; (void)ibo_mtl; (void)index_offset;
    (void)count; (void)instances; (void)base_vertex; (void)base_instance;
    (void)restart_enable; (void)restart_fixed; (void)restart_index;
    return 0;
#endif
}

void mglRenderV2GetStats(uint64_t* packets_executed,
                         uint64_t* draws_issued,
                         uint64_t* multi_draw_batches,
                         uint64_t* compute_dispatches,
                         uint64_t* blit_copies) {
    if (packets_executed) *packets_executed = 0u;
    if (draws_issued) *draws_issued = 0u;
    if (multi_draw_batches) *multi_draw_batches = 0u;
    if (compute_dispatches) *compute_dispatches = 0u;
    if (blit_copies) *blit_copies = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (!rt) return;
    MGLExecutor* exec = mglV2RuntimeExecutor(rt);
    if (!exec) return;
    MGLExecutorStats st = mglExecutorGetStats(exec);
    if (packets_executed) *packets_executed = st.packets_executed;
    if (draws_issued) *draws_issued = st.draws_issued;
    if (multi_draw_batches) *multi_draw_batches = st.multi_draw_batches;
    if (compute_dispatches) *compute_dispatches = st.compute_dispatches;
    if (blit_copies) *blit_copies = st.blit_copies;
#endif
}

void mglRenderV2GetPerfSnapshot(MGLRenderV2PerfSnapshot* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (!rt) return;
    if (MGLExecutor* exec = mglV2RuntimeExecutor(rt)) {
        const MGLExecutorStats st = mglExecutorGetStats(exec);
        out->passes_opened = st.passes_opened;
        out->draws_issued = st.draws_issued;
        out->multi_draw_batches = st.multi_draw_batches;
        out->blit_copies = st.blit_copies;
        out->barriers_emitted = st.barriers_emitted;
        out->timeline_signals = st.timeline_signals;
        out->pso_skips = st.draw_skipped_missing_pso;
    }
    if (MGLEncodeThread* et = mglV2RuntimeEncodeThread(rt)) {
        out->commits = mglEncodeThreadGetStats(et).commits;
    }
    out->gpu_time_us = g_v2_gpu_time_us.load(std::memory_order_relaxed);
    out->gpu_cb_count = g_v2_gpu_cb_count.load(std::memory_order_relaxed);
#endif
}

uint64_t mglRenderV2CommitEpoch(void) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    return g_v2_commit_epoch.load(std::memory_order_acquire);
#else
    return 1u;
#endif
}

void mglRenderV2GetSkipStats(uint64_t* exec_missing_ibo,
                             uint64_t* exec_missing_indirect,
                             uint64_t* shadow_missing_ibo,
                             uint64_t* shadow_missing_indirect) {
    if (exec_missing_ibo) *exec_missing_ibo = 0u;
    if (exec_missing_indirect) *exec_missing_indirect = 0u;
    if (shadow_missing_ibo) *shadow_missing_ibo = 0u;
    if (shadow_missing_indirect) *shadow_missing_indirect = 0u;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    mgl::Renderer& r = mgl::renderer();
    MGLV2Runtime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        rt = r.v2Runtime;
    }
    if (!rt) return;
    MGLExecutor* exec = mglV2RuntimeExecutor(rt);
    if (!exec) return;
    MGLExecutorStats st = mglExecutorGetStats(exec);
    if (exec_missing_ibo) *exec_missing_ibo = st.draw_skipped_missing_ibo;
    if (exec_missing_indirect) *exec_missing_indirect = st.draw_skipped_missing_indirect;
    const MGLEncoderShadow* sh = mglExecutorGetShadow(exec);
    if (sh) {
        if (shadow_missing_ibo) *shadow_missing_ibo = sh->stats.draw_skipped_missing_ibo;
        if (shadow_missing_indirect) *shadow_missing_indirect = sh->stats.draw_skipped_missing_indirect;
    }
#endif
}

}  // extern "C"
