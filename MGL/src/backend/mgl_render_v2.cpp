/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_metal.h"
#include "mgl_air_loader.h"
#include "mgl_env_flag.h"
#include "mgl_render_internal.h"

#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <unordered_map>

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
    MTL::Function* object_fn = nullptr;
    MTL::Function* mesh_fn = nullptr;
    uint32_t local_size_x = 1u;
    uint32_t local_size_y = 1u;
    uint32_t local_size_z = 1u;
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

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& kv : render_psos) {
            if (kv.second) kv.second->release();
        }
        render_psos.clear();
        for (auto& kv : compute_psos) {
            if (kv.second) kv.second->release();
        }
        compute_psos.clear();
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
    MTL::Drawable* pending = nullptr;

    void set(MTL::Drawable* d) {
        if (d) d->retain();
        MTL::Drawable* old = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex);
            old = pending;
            pending = d;
        }
        if (old) old->release();
    }

    MTL::Drawable* take() {
        std::lock_guard<std::mutex> lock(mutex);
        MTL::Drawable* d = pending;
        pending = nullptr;
        return d;
    }

    void clear() {
        MTL::Drawable* d = take();
        if (d) d->release();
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
        }
        if (old_c) old_c->release();
        if (old_d) old_d->release();
        if (old_s) old_s->release();
    }

    void snapshot(MTL::Texture*& c, MTL::Texture*& d, MTL::Texture*& s) {
        std::lock_guard<std::mutex> lock(mutex);
        c = color; if (c) c->retain();
        d = depth; if (d) d->retain();
        s = stencil; if (s) s->retain();
    }

    void getSize(uint32_t* out_w, uint32_t* out_h) {
        std::lock_guard<std::mutex> lock(mutex);
        if (out_w) *out_w = color ? static_cast<uint32_t>(color->width()) : 0u;
        if (out_h) *out_h = color ? static_cast<uint32_t>(color->height()) : 0u;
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
    default:
        return MTL::VertexFormatFloat4;
    }
}

struct V2AutoreleaseScope {
    NS::AutoreleasePool* pool = nullptr;
    V2AutoreleaseScope() : pool(NS::AutoreleasePool::alloc()->init()) {}
    ~V2AutoreleaseScope() {
        if (pool) pool->release();
    }
};

void* v2BeginCommandBuffer(void* user) {
    if (!mglRenderV2OwnsCommit()) return nullptr;
    auto* r = static_cast<mgl::Renderer*>(user);
    if (!r || !r->v2Queue) return nullptr;
    V2AutoreleaseScope arp;
    MTL::CommandBuffer* cb = r->v2Queue->commandBuffer();
    if (cb) cb->retain();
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
        cb->commit();
        if (tl && sig_val > 0u) {
            mglTimelineMarkSubmitted(tl, sig_val);
            g_v2_last_committed_tl.store(sig_val, std::memory_order_release);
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
    const uint32_t clr_mask = (has_clear && clear_data) ? clear_data->clear_mask : 0u;

    if (fb->is_default_fbo) {
        MTL::Texture* def_c = nullptr;
        MTL::Texture* def_d = nullptr;
        MTL::Texture* def_s = nullptr;
        v2DefaultFBState().snapshot(def_c, def_d, def_s);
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
        if (def_d) {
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
        if (def_s) {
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
        MTL::RenderCommandEncoder* enc = has_any_attachment ? cb->renderCommandEncoder(rp) : nullptr;
        if (enc) enc->retain();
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
        att->setTexture(static_cast<MTL::Texture*>(res->mtl_object));
        att->setLevel(fb->color[i].level);
        att->setSlice(fb->color[i].layer);
        if ((clr_mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) &&
            (clear_data->color_buf_mask & (1u << i))) {
            att->setLoadAction(MTL::LoadActionClear);
            att->setClearColor(MTL::ClearColor::Make(
                clear_data->color[i][0], clear_data->color[i][1],
                clear_data->color[i][2], clear_data->color[i][3]));
        } else {
            att->setLoadAction(MTL::LoadActionLoad);
        }
        att->setStoreAction(MTL::StoreActionStore);
        has_any_attachment = true;
    }

    if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
        const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->depth.texture_id);
        if (res && res->mtl_object) {
            auto* datt = rp->depthAttachment();
            datt->setTexture(static_cast<MTL::Texture*>(res->mtl_object));
            datt->setLevel(fb->depth.level);
            datt->setSlice(fb->depth.layer);
            if (clr_mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) {
                datt->setLoadAction(MTL::LoadActionClear);
                datt->setClearDepth(clear_data->depth);
            } else {
                datt->setLoadAction(MTL::LoadActionLoad);
            }
            datt->setStoreAction(MTL::StoreActionStore);
            has_any_attachment = true;
        }
    }

    if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
        const MGLBackendResource* res = mglResourceTableGetConst(res_tbl, fb->stencil.texture_id);
        if (res && res->mtl_object) {
            auto* satt = rp->stencilAttachment();
            satt->setTexture(static_cast<MTL::Texture*>(res->mtl_object));
            satt->setLevel(fb->stencil.level);
            satt->setSlice(fb->stencil.layer);
            if (clr_mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) {
                satt->setLoadAction(MTL::LoadActionClear);
                satt->setClearStencil(clear_data->stencil);
            } else {
                satt->setLoadAction(MTL::LoadActionLoad);
            }
            satt->setStoreAction(MTL::StoreActionStore);
            has_any_attachment = true;
        }
    }

    MTL::RenderCommandEncoder* enc = nullptr;
    if (has_any_attachment) {
        enc = cb->renderCommandEncoder(rp);
        if (enc) enc->retain();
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
        static_cast<MTL::RenderCommandEncoder*>(mtl_encoder)->memoryBarrier(
            scope,
            MTL::RenderStageVertex | MTL::RenderStageFragment,
            MTL::RenderStageVertex | MTL::RenderStageFragment);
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

    if (is_mesh_gs) {
        MTL::Function* obj_fn = nullptr;
        MTL::Function* mesh_fn = nullptr;
        MTL::Function* fs = nullptr;
        {
            V2ProgramRegistry& reg = v2ProgramRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            auto it = reg.entries.find(prog_key);
            if (it == reg.entries.end() || !it->second.mesh_fn) {
                if (archive) archive->release();
                return nullptr;
            }
            obj_fn = it->second.object_fn;
            if (obj_fn) obj_fn->retain();
            mesh_fn = it->second.mesh_fn;
            mesh_fn->retain();
            if (!key->is_depth_only && it->second.fs) {
                fs = it->second.fs;
                fs->retain();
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
        const bool mesh_raster_disabled = ((pso_key.raster_flags & (1u << 5)) != 0u) || !fs;
        if (obj_fn) mdesc->setObjectFunction(obj_fn);
        mdesc->setMeshFunction(mesh_fn);
        if (mesh_raster_disabled) {
            mdesc->setRasterizationEnabled(false);
        } else {
            mdesc->setFragmentFunction(fs);
        }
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
        } else {
            MTL::Texture* def_c = nullptr;
            MTL::Texture* def_d = nullptr;
            MTL::Texture* def_s = nullptr;
            v2DefaultFBState().snapshot(def_c, def_d, def_s);
            if (!key->is_depth_only) {
                auto* ca = mdesc->colorAttachments()->object(0);
                ca->setPixelFormat(def_c ? def_c->pixelFormat() : MTL::PixelFormatBGRA8Unorm);
                if (blend) applyBlendAttachment(ca, blend->attachments[0]);
                if (def_c && def_c->sampleCount() > raster_samples) raster_samples = def_c->sampleCount();
            }
            if (def_d) {
                mdesc->setDepthAttachmentPixelFormat(def_d->pixelFormat());
                if (def_d->sampleCount() > raster_samples) raster_samples = def_d->sampleCount();
            }
            if (def_s) {
                mdesc->setStencilAttachmentPixelFormat(def_s->pixelFormat());
                if (def_s->sampleCount() > raster_samples) raster_samples = def_s->sampleCount();
            }
            if (def_c) def_c->release();
            if (def_d) def_d->release();
            if (def_s) def_s->release();
        }
        mdesc->setRasterSampleCount(raster_samples);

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
        if (!pso) return nullptr;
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
            if (!key->is_depth_only && it->second.fs) {
                fs = it->second.fs;
                fs->retain();
            }
        }

        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        if (!desc) {
            vs->release();
            if (fs) fs->release();
            if (archive) archive->release();
            return nullptr;
        }
        const bool std_raster_disabled = ((pso_key.raster_flags & (1u << 5)) != 0u) || (!fs && !key->is_depth_only);
        desc->setVertexFunction(vs);
        if (std_raster_disabled) {
            desc->setRasterizationEnabled(false);
        } else if (fs) {
            desc->setFragmentFunction(fs);
        }
        NS::UInteger raster_samples = 1u;

        if (vtx && vtx->enabled_attrib_mask != 0u) {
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
                    attr->setFormat(glVertexFormatToMtl(a.gl_type, a.size, a.flags));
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
                    if (bd.divisor != 0u) {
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
        } else {
            MTL::Texture* def_c = nullptr;
            MTL::Texture* def_d = nullptr;
            MTL::Texture* def_s = nullptr;
            v2DefaultFBState().snapshot(def_c, def_d, def_s);
            if (!key->is_depth_only) {
                auto* ca = desc->colorAttachments()->object(0);
                ca->setPixelFormat(def_c ? def_c->pixelFormat() : MTL::PixelFormatBGRA8Unorm);
                if (blend) applyBlendAttachment(ca, blend->attachments[0]);
                if (def_c && def_c->sampleCount() > raster_samples) raster_samples = def_c->sampleCount();
            }
            if (def_d) {
                desc->setDepthAttachmentPixelFormat(def_d->pixelFormat());
                if (def_d->sampleCount() > raster_samples) raster_samples = def_d->sampleCount();
            }
            if (def_s) {
                desc->setStencilAttachmentPixelFormat(def_s->pixelFormat());
                if (def_s->sampleCount() > raster_samples) raster_samples = def_s->sampleCount();
            }
            if (def_c) def_c->release();
            if (def_d) def_d->release();
            if (def_s) def_s->release();
        }
        desc->setRasterSampleCount(raster_samples);

        NS::Error* err = nullptr;
        if (archive && fs) {
            desc->setBinaryArchives(NS::Array::array(archive));
            pso = r->device->newRenderPipelineState(
                desc, MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
        }
        const bool archive_miss = (archive != nullptr && fs != nullptr && pso == nullptr);
        if (!pso) {
            err = nullptr;
            pso = r->device->newRenderPipelineState(desc, &err);
            if (pso && archive_miss) {
                v2BinaryArchiveCache().addRender(desc);
            }
        }
        desc->release();
        vs->release();
        if (fs) fs->release();
        if (archive) archive->release();
        if (!pso) return nullptr;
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

void v2LookupComputeLocalSize(uint64_t prog_key, uint32_t& lx, uint32_t& ly, uint32_t& lz) {
    lx = 1u; ly = 1u; lz = 1u;
    V2ProgramRegistry& reg = v2ProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(prog_key);
    if (it != reg.entries.end()) {
        lx = it->second.local_size_x ? it->second.local_size_x : 1u;
        ly = it->second.local_size_y ? it->second.local_size_y : 1u;
        lz = it->second.local_size_z ? it->second.local_size_z : 1u;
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
    uint32_t lx = 1u, ly = 1u, lz = 1u;
    v2LookupComputeLocalSize(prog_key, lx, ly, lz);
    enc->setComputePipelineState(cpso);
    v2BindComputeResources(r, enc, rb);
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
    uint32_t lx = 1u, ly = 1u, lz = 1u;
    v2LookupComputeLocalSize(prog_key, lx, ly, lz);
    enc->setComputePipelineState(cpso);
    v2BindComputeResources(r, enc, rb);
    enc->dispatchThreadgroups(static_cast<const MTL::Buffer*>(indirect_buf_mtl),
                              static_cast<NS::UInteger>(offset),
                              MTL::Size::Make(lx, ly, lz));
}

void v2PresentDrawable(void* /*user*/, void* mtl_cb) {
    MTL::Drawable* drawable = v2PresentState().take();
    if (!drawable) return;
    if (mtl_cb && mglRenderV2OwnsPresent()) {
        static_cast<MTL::CommandBuffer*>(mtl_cb)->presentDrawable(drawable);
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

void mglRenderV2InitLocked(mgl::Renderer& renderer) {
#ifndef MGL_PLATFORM_SHELL_SMOKE
    if (!mglRenderV2PacketPathEnabled() || !renderer.device || renderer.v2Runtime) {
        return;
    }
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
    cfg.ring_capacity_bytes = 4u * 1024u * 1024u;
    cfg.initial_resource_capacity = 1024u;
    cfg.async_encode_thread = envFlagTrueDefault("MGL_ENCODE_THREAD", true);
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
    g_v2_last_committed_tl.store(0u, std::memory_order_release);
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

extern "C" {

bool mglRenderV2PacketPathEnabled(void) {
    return mgl_env_flag_enabled("MGL_V2_PACKET_PATH") != 0;
}

bool mglRenderV2ImmediateFlushEnabled(void) {
    return mgl_env_flag_enabled("MGL_IMMEDIATE_FLUSH") != 0;
}

bool mglRenderV2OwnsPresent(void) {
    return mglRenderV2PacketPathEnabled() &&
           (mgl_env_flag_enabled("MGL_V2_PRESENT") != 0);
}

bool mglRenderV2OwnsCommit(void) {
    return mglRenderV2PacketPathEnabled() &&
           ((mgl_env_flag_enabled("MGL_V2_COMMIT") != 0) ||
            (mgl_env_flag_enabled("MGL_V2_PRESENT") != 0) ||
            (mgl_env_flag_enabled("MGL_V2_ONLY") != 0));
}

bool mglRenderV2OnlyEnabled(void) {
    return mglRenderV2PacketPathEnabled() &&
           (mgl_env_flag_enabled("MGL_V2_ONLY") != 0);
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
    return mglV2RuntimeSubmitChunk(rt, &item);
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
        const MGLTimelineValue target =
            g_v2_last_committed_tl.load(std::memory_order_acquire);
        if (target > 0u) {
            MGLTimeline* tl = mglV2RuntimeTimeline(rt);
            if (tl) {
                mglRenderWaitTimeline(tl, target);
            }
        }
    }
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
            reg.entries.emplace(program_key, V2ProgramFunctions{vs, fs, cs, nullptr, nullptr, 1u, 1u, 1u});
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

void mglRenderV2SetProgramComputeLocalSize(uint64_t program_key,
                                           uint32_t lx,
                                           uint32_t ly,
                                           uint32_t lz) {
    if (program_key == 0u || !mglRenderV2PacketPathEnabled()) return;
#ifndef MGL_PLATFORM_SHELL_SMOKE
    V2ProgramRegistry& reg = v2ProgramRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.entries.find(program_key);
    if (it != reg.entries.end()) {
        it->second.local_size_x = lx ? lx : 1u;
        it->second.local_size_y = ly ? ly : 1u;
        it->second.local_size_z = lz ? lz : 1u;
    }
#else
    (void)lx;
    (void)ly;
    (void)lz;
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
            reg.entries.emplace(program_key, V2ProgramFunctions{nullptr, fs, nullptr, obj_fn, mesh_fn, 1u, 1u, 1u});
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
