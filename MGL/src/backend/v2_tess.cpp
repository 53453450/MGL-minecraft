/* SPDX-License-Identifier: LGPL-3.0-only */
#include "v2_tess.h"

#include "mgl_air_tess_abi.h"
#include "mgl_metal.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_draw.h"
#include "mgl_render_api_v2.h"
#include "../lowering/lower_tess.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

#ifndef MGL_PLATFORM_SHELL_SMOKE

namespace {

struct DrawArgs {
    int indexed = 0;
    uint32_t first = 0u;
    uint32_t count = 0u;
    uint32_t instances = 1u;
    uint32_t base_instance = 0u;
    int32_t base_vertex = 0;
    uint64_t index_offset = 0u;
    uint32_t index_size = 4u;
};

bool parseDrawArgs(const MGLLoweredOp* op, DrawArgs* out)
{
    if (!op || !out) return false;
    out->indexed = (op->flags & MGL_PKT_FLAG_MESH_INDEXED) != 0;
    if (out->indexed) {
        out->count = op->arg0;
        out->instances = op->arg1 > 0 ? (uint32_t)op->arg1 : 1u;
        out->base_vertex = op->arg2;
        out->index_offset = (uint64_t)(uint32_t)op->arg3;
        if (op->flags & MGL_PKT_FLAG_INDEX_U16) out->index_size = 2u;
        else if (op->flags & MGL_PKT_FLAG_INDEX_U8) out->index_size = 1u;
    } else {
        out->first = op->arg0;
        out->count = op->arg1;
        out->instances = op->arg2 > 0 ? (uint32_t)op->arg2 : 1u;
        out->base_instance = op->arg3;
    }
    return out->count != 0u && out->instances != 0u;
}

struct V2TessRepackParams {
    uint32_t patch_count;
    uint32_t is_triangle;
};

static MTL::ComputePipelineState* getTessFactorRepackPipeline(MTL::Device* device)
{
    static std::mutex s_mu;
    static MTL::Device* s_device = nullptr;
    static MTL::ComputePipelineState* s_pso = nullptr;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_device == device && s_pso) return s_pso;
    if (!device) return nullptr;
    static const char* kRepackMSL =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct RepackParams { uint patch_count; uint is_triangle; };\n"
        "kernel void mgl_v2_repack_tess_factors(\n"
        "    device const ushort* src [[buffer(0)]],\n"
        "    device ushort* dst [[buffer(1)]],\n"
        "    constant RepackParams& p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "  if (gid >= p.patch_count) return;\n"
        "  device const ushort* in = src + gid * 24u;\n"
        "  if (p.is_triangle != 0u) {\n"
        "    device ushort* out = dst + gid * 4u;\n"
        "    out[0] = in[0]; out[1] = in[1]; out[2] = in[2]; out[3] = in[4];\n"
        "  } else {\n"
        "    device ushort* out = dst + gid * 6u;\n"
        "    out[0] = in[0]; out[1] = in[1]; out[2] = in[2];\n"
        "    out[3] = in[3]; out[4] = in[4]; out[5] = in[5];\n"
        "  }\n"
        "}\n";
    NS::AutoreleasePool* arp = NS::AutoreleasePool::alloc()->init();
    NS::Error* err = nullptr;
    NS::String* src = NS::String::string(kRepackMSL, NS::UTF8StringEncoding);
    MTL::Library* lib = device->newLibrary(src, nullptr, &err);
    if (!lib) {
        if (arp) arp->release();
        return nullptr;
    }
    NS::String* fn_name =
        NS::String::string("mgl_v2_repack_tess_factors", NS::UTF8StringEncoding);
    MTL::Function* fn = lib->newFunction(fn_name);
    lib->release();
    if (!fn) {
        if (arp) arp->release();
        return nullptr;
    }
    err = nullptr;
    MTL::ComputePipelineState* pso = device->newComputePipelineState(fn, &err);
    fn->release();
    if (arp) arp->release();
    if (!pso) return nullptr;
    if (s_pso) s_pso->release();
    s_device = device;
    s_pso = pso;
    return s_pso;
}

bool packControlPoints(const MGLBlockVertexInput* vtx,
                       MGLResourceTable* resources,
                       uint32_t first, uint32_t count, int indexed,
                       const void* ibo_mtl, uint64_t ibo_off, uint32_t index_size,
                       int32_t base_vertex, uint32_t stride_out,
                       std::vector<uint8_t>* out)
{
    if (!vtx || !resources || !out || count == 0u || stride_out < 16u)
        return false;
    if ((vtx->enabled_attrib_mask & 1u) == 0u) return false;

    const uint32_t max_attrs =
        std::min<uint32_t>(MGL_ABI_MAX_VERTEX_ATTRIBS, stride_out / 16u);
    struct AttrSrc {
        const uint8_t* base = nullptr;
        uint64_t buf_len = 0u;
        uint64_t binding_offset = 0u;
        uint32_t stride = 16u;
        uint32_t rel_offset = 0u;
        uint32_t comps = 4u;
        bool active = false;
    };
    AttrSrc srcs[MGL_ABI_MAX_VERTEX_ATTRIBS];
    for (uint32_t ai = 0u; ai < max_attrs; ++ai) {
        if ((vtx->enabled_attrib_mask & (1u << ai)) == 0u) continue;
        const MGLVertexAttribDesc& a = vtx->attribs[ai];
        const uint32_t bi = a.binding_index;
        if (bi >= MGL_ABI_MAX_VERTEX_BINDINGS) continue;
        if ((vtx->used_binding_mask & (1u << bi)) == 0u) continue;
        const MGLVertexBindingDesc& b = vtx->bindings[bi];
        if (b.buffer_id == MGL_RESOURCE_ID_INVALID) continue;
        void* bobj = mglResourceTableGetObject(resources, b.buffer_id);
        if (!bobj) continue;
        auto* buf = static_cast<MTL::Buffer*>(bobj);
        if (buf->storageMode() != MTL::StorageModeShared) continue;
        const uint8_t* base = static_cast<const uint8_t*>(buf->contents());
        if (!base) continue;
        srcs[ai].base = base;
        srcs[ai].buf_len = buf->length();
        srcs[ai].binding_offset = b.offset;
        srcs[ai].stride = b.stride ? b.stride : 16u;
        srcs[ai].rel_offset = a.relative_offset;
        srcs[ai].comps = (a.size >= 1u && a.size <= 4u) ? a.size : 4u;
        srcs[ai].active = true;
    }
    if (!srcs[0].active) return false;

    out->assign((size_t)count * stride_out, 0);
    uint8_t* dst = out->data();

    auto readIndex = [&](uint32_t i) -> uint32_t {
        if (!indexed) return first + i;
        const uint8_t* ib =
            static_cast<const uint8_t*>(
                static_cast<MTL::Buffer*>(const_cast<void*>(ibo_mtl))->contents()) +
            ibo_off;
        if (index_size == 4u) {
            uint32_t v;
            memcpy(&v, ib + (size_t)i * 4u, 4u);
            return (uint32_t)((int32_t)v + base_vertex);
        }
        if (index_size == 2u) {
            uint16_t v;
            memcpy(&v, ib + (size_t)i * 2u, 2u);
            return (uint32_t)((int32_t)v + base_vertex);
        }
        return (uint32_t)((int32_t)ib[i] + base_vertex);
    };

    for (uint32_t i = 0u; i < count; i++) {
        const uint32_t vi = readIndex(i);
        uint8_t* row = dst + (size_t)i * stride_out;
        for (uint32_t ai = 0u; ai < max_attrs; ++ai) {
            if (!srcs[ai].active) continue;
            const uint64_t off =
                srcs[ai].binding_offset + (uint64_t)vi * srcs[ai].stride +
                srcs[ai].rel_offset;
            float val[4] = {0.f, 0.f, 0.f, 1.f};
            if (off + srcs[ai].comps * sizeof(float) <= srcs[ai].buf_len) {
                memcpy(val, srcs[ai].base + off, srcs[ai].comps * sizeof(float));
                if (srcs[ai].comps < 4u) val[3] = 1.f;
            }
            memcpy(row + (size_t)ai * 16u, val, 16u);
        }
    }
    return true;
}

bool packNativeFactors(const uint8_t* canonical, uint64_t canon_bytes,
                       uint32_t patch_count, uint32_t factor_stride,
                       std::vector<uint8_t>* out)
{
    if (!canonical || !out || patch_count == 0u || factor_stride == 0u)
        return false;
    if (factor_stride == MGL_AIR_TESS_FACTOR_TRI_HALF_BYTES) {
        const uint64_t tri_bytes =
            (uint64_t)patch_count * (uint64_t)MGL_AIR_TESS_FACTOR_TRI_HALF_BYTES;
        out->assign((size_t)tri_bytes, 0);
        return mglRenderRepackTessFactorTriangles(
                   canonical, canon_bytes, out->data(), tri_bytes,
                   patch_count) == 0;
    }
    const uint64_t need =
        (uint64_t)patch_count * (uint64_t)MGL_AIR_TESS_FACTOR_QUAD_HALF_BYTES;
    out->assign((size_t)need, 0);
    for (uint32_t p = 0u; p < patch_count; p++) {
        const uint64_t src =
            (uint64_t)p * (uint64_t)MGL_AIR_TESS_FACTOR_RECORD_BYTES;
        if (src + MGL_AIR_TESS_FACTOR_QUAD_HALF_BYTES > canon_bytes)
            return false;
        memcpy(out->data() + (size_t)p * MGL_AIR_TESS_FACTOR_QUAD_HALF_BYTES,
               canonical + src, MGL_AIR_TESS_FACTOR_QUAD_HALF_BYTES);
    }
    return true;
}

bool lookupProg(const MGLLoweredOp* op, MGLBlockLookupFn lookup,
                const void* block_store, const MGLBlockProgram** out_prog,
                uint64_t* out_key, MGLV2TessProgramInfo* out_info)
{
    if (!op || !lookup || !out_prog || !out_key || !out_info) return false;
    *out_prog = static_cast<const MGLBlockProgram*>(
        lookup(block_store, MGL_BLK_PROGRAM, op->sv.blk[MGL_BLK_PROGRAM]));
    if (!*out_prog) return false;
    *out_key = (*out_prog)->executable_id[0]
                   ? (*out_prog)->executable_id[0]
                   : (*out_prog)->content_hash;
    return mglRenderV2LookupTessProgram(*out_key, out_info) != 0 &&
           out_info->tes_function != nullptr;
}

const void* resolveIbo(const MGLBlockVertexInput* vtx, MGLResourceTable* resources)
{
    if (!vtx || vtx->element_buffer_id == MGL_RESOURCE_ID_INVALID) return nullptr;
    void* iobj = mglResourceTableGetObject(resources, vtx->element_buffer_id);
    if (!iobj) return nullptr;
    auto* ib = static_cast<MTL::Buffer*>(iobj);
    if (ib->storageMode() != MTL::StorageModeShared) return nullptr;
    return iobj;
}

}  // namespace

void mglV2TessScratchRelease(MGLV2TessScratch* scratch)
{
    if (!scratch) return;
    if (scratch->cp_mtl)
        static_cast<MTL::Buffer*>(scratch->cp_mtl)->release();
    if (scratch->factor_mtl)
        static_cast<MTL::Buffer*>(scratch->factor_mtl)->release();
    if (scratch->patch_mtl)
        static_cast<MTL::Buffer*>(scratch->patch_mtl)->release();
    memset(scratch, 0, sizeof(*scratch));
}

int mglV2NativeTessNeedsTcs(const MGLLoweredOp* op, MGLBlockLookupFn lookup,
                            const void* block_store)
{
    const MGLBlockProgram* prog = nullptr;
    uint64_t key = 0u;
    MGLV2TessProgramInfo info{};
    if (!lookupProg(op, lookup, block_store, &prog, &key, &info)) return 0;
    return info.has_tcs ? 1 : 0;
}

int mglV2DispatchNativeTCS(void* mtl_compute_encoder,
                           MGLResourceTable* resources,
                           const MGLLoweredOp* op,
                           MGLBlockLookupFn lookup,
                           const void* block_store,
                           void* mtl_device,
                           MGLV2TessScratch* out_scratch)
{
    if (!mtl_compute_encoder || !resources || !op || !lookup || !mtl_device ||
        !out_scratch)
        return -1;
    memset(out_scratch, 0, sizeof(*out_scratch));

    const MGLBlockProgram* prog = nullptr;
    uint64_t prog_key = 0u;
    MGLV2TessProgramInfo info{};
    if (!lookupProg(op, lookup, block_store, &prog, &prog_key, &info) ||
        !info.has_tcs || !info.tcs_function)
        return -1;

    const auto* misc = static_cast<const MGLBlockMisc*>(
        lookup(block_store, MGL_BLK_MISC, op->sv.blk[MGL_BLK_MISC]));
    const auto* vtx = static_cast<const MGLBlockVertexInput*>(
        lookup(block_store, MGL_BLK_VERTEX_INPUT, op->sv.blk[MGL_BLK_VERTEX_INPUT]));
    if (!misc || !vtx) return -1;

    DrawArgs args{};
    if (!parseDrawArgs(op, &args)) return 0;

    const uint32_t patch_vertices =
        misc->patch_vertices ? misc->patch_vertices : 3u;
    const uint32_t tcs_out =
        info.tcs_out_vertices ? info.tcs_out_vertices : patch_vertices;
    const uint32_t pv_stride =
        info.per_vertex_stride ? info.per_vertex_stride : 64u;
    const uint32_t patch_stride = 16u; /* minimal patch-out until reflection */

    MGLTessDrawInput draw{};
    draw.vertex_count = args.count;
    draw.first_vertex = args.first;
    draw.instance_count = args.instances;
    draw.base_instance = args.base_instance;
    draw.patch_vertices = patch_vertices;
    draw.indexed = args.indexed ? 1u : 0u;

    MGLTessProgramMeta meta{};
    meta.domain = info.domain;
    meta.spacing = info.spacing;
    meta.winding = info.winding;
    meta.has_tcs = 1u;
    meta.point_mode = info.point_mode;
    meta.tcs_out_vertices = (uint8_t)tcs_out;
    meta.max_tess_factor = 64u;
    meta.per_vertex_stride = pv_stride;
    meta.per_patch_stride = patch_stride;

    MGLTessPlan plan{};
    if (mglLowerBuildTessPlan(&draw, &meta, &plan) != 0 || plan.empty_draw)
        return plan.empty_draw ? 0 : -1;

    const void* ibo_mtl =
        args.indexed ? resolveIbo(vtx, resources) : nullptr;
    if (args.indexed && !ibo_mtl) return -1;

    std::vector<uint8_t> stage_in;
    if (!packControlPoints(vtx, resources, args.first, args.count, args.indexed,
                           ibo_mtl, args.index_offset, args.index_size,
                           args.base_vertex, pv_stride, &stage_in))
        return -1;

    const uint64_t factor_canon_bytes =
        (uint64_t)plan.total_patches * (uint64_t)MGL_AIR_TESS_FACTOR_RECORD_BYTES;
    std::vector<uint8_t> factors((size_t)factor_canon_bytes, 0);
    if (mglRenderFillDefaultTessFactorBuffer(
            factors.data(), factor_canon_bytes, misc->patch_default_outer_level,
            misc->patch_default_inner_level, plan.total_patches) != 0)
        return -1;

    auto* device = static_cast<MTL::Device*>(mtl_device);
    const void* cpso =
        mglRenderV2ResolveTessComputePSO(mtl_device, prog_key);
    if (!cpso) return -1;

    MTL::Buffer* stage_buf = device->newBuffer(
        stage_in.data(), stage_in.size(), MTL::ResourceStorageModeShared);
    MTL::Buffer* out_buf = device->newBuffer(
        plan.control_point_buf_bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer* patch_buf = device->newBuffer(
        plan.patch_const_buf_bytes ? plan.patch_const_buf_bytes : 16u,
        MTL::ResourceStorageModeShared);
    MTL::Buffer* fac_buf = device->newBuffer(
        factors.data(), factors.size(), MTL::ResourceStorageModeShared);
    uint32_t indirect[4] = {patch_vertices, args.instances, plan.patch_count, 0u};
    MTL::Buffer* ind_buf = device->newBuffer(
        indirect, sizeof(indirect), MTL::ResourceStorageModeShared);
    if (!stage_buf || !out_buf || !patch_buf || !fac_buf || !ind_buf) {
        if (stage_buf) stage_buf->release();
        if (out_buf) out_buf->release();
        if (patch_buf) patch_buf->release();
        if (fac_buf) fac_buf->release();
        if (ind_buf) ind_buf->release();
        return -1;
    }

    auto* enc = static_cast<MTL::ComputeCommandEncoder*>(mtl_compute_encoder);
    enc->setComputePipelineState(
        static_cast<const MTL::ComputePipelineState*>(cpso));
    enc->setBuffer(out_buf, 0u, MGL_AIR_TESS_SLOT_TCS_OUTPUT);
    enc->setBuffer(patch_buf, 0u, MGL_AIR_TESS_SLOT_PATCH_OUT);
    enc->setBuffer(ind_buf, 0u, MGL_AIR_TESS_SLOT_INDIRECT);
    enc->setBuffer(fac_buf, 0u, MGL_AIR_TESS_SLOT_TESS_FACTOR);
    enc->setBuffer(stage_buf, 0u, MGL_AIR_TESS_SLOT_TCS_STAGE_IN);
    enc->dispatchThreadgroups(
        MTL::Size(plan.patch_count, args.instances, 1u),
        MTL::Size(tcs_out, 1u, 1u));

    /* Repack TCS-written canonical 48-byte factor records into Metal's tightly
     * packed half-float hardware tessellation factor buffer on the GPU in the
     * same compute encoder (zero CPU wait, honors dynamic TCS gl_TessLevel*). */
    const uint64_t native_fac_bytes =
        (uint64_t)plan.total_patches * (uint64_t)plan.factor_stride_bytes;
    MTL::Buffer* native_fac = device->newBuffer(
        native_fac_bytes ? native_fac_bytes : 16u,
        MTL::ResourceStorageModeShared);
    MTL::ComputePipelineState* repack_pso =
        native_fac ? getTessFactorRepackPipeline(device) : nullptr;
    if (native_fac && repack_pso) {
        V2TessRepackParams rp{};
        rp.patch_count = plan.total_patches;
        rp.is_triangle =
            (plan.factor_stride_bytes == MGL_AIR_TESS_FACTOR_TRI_HALF_BYTES) ? 1u : 0u;
        enc->memoryBarrier(MTL::BarrierScopeBuffers);
        enc->setComputePipelineState(repack_pso);
        enc->setBuffer(fac_buf, 0u, 0u);
        enc->setBuffer(native_fac, 0u, 1u);
        enc->setBytes(&rp, sizeof(rp), 2u);
        const NS::UInteger tg = plan.total_patches < 64u ? plan.total_patches : 64u;
        enc->dispatchThreads(MTL::Size(plan.total_patches, 1u, 1u),
                             MTL::Size(tg ? tg : 1u, 1u, 1u));
    } else if (native_fac) {
        std::vector<uint8_t> native_factors;
        if (packNativeFactors(factors.data(), factor_canon_bytes, plan.total_patches,
                              plan.factor_stride_bytes, &native_factors)) {
            memcpy(native_fac->contents(), native_factors.data(),
                   native_factors.size());
        }
    }

    stage_buf->release();
    ind_buf->release();
    fac_buf->release(); /* retained by the active compute command buffer */
    if (!native_fac) {
        out_buf->release();
        patch_buf->release();
        return -1;
    }

    out_scratch->cp_mtl = out_buf;
    out_scratch->factor_mtl = native_fac;
    out_scratch->patch_mtl = patch_buf;
    out_scratch->control_point_count = tcs_out;
    out_scratch->patch_count = plan.patch_count;
    out_scratch->instances = args.instances;
    out_scratch->base_instance = args.base_instance;
    out_scratch->factor_instance_stride =
        (uint64_t)plan.patch_count * (uint64_t)plan.factor_stride_bytes;
    out_scratch->domain = info.domain;
    out_scratch->spacing = info.spacing;
    out_scratch->winding = info.winding;
    out_scratch->max_factor = plan.clamped_max_factor;
    out_scratch->prog_key = prog_key;
    return 0;
}

int mglV2EncodeNativeTessDraw(MGLEncoderShadow* shadow,
                              MGLResourceTable* resources,
                              MGLMemoryPool* pool,
                              const MGLLoweredOp* op,
                              MGLBlockLookupFn lookup,
                              const void* block_store,
                              void* mtl_device,
                              const MGLV2TessScratch* scratch)
{
    if (!shadow || !op || !lookup || !resources || !mtl_device) return -1;

    const auto* misc = static_cast<const MGLBlockMisc*>(
        lookup(block_store, MGL_BLK_MISC, op->sv.blk[MGL_BLK_MISC]));
    const auto* vtx = static_cast<const MGLBlockVertexInput*>(
        lookup(block_store, MGL_BLK_VERTEX_INPUT, op->sv.blk[MGL_BLK_VERTEX_INPUT]));
    const auto* fb = static_cast<const MGLBlockFramebuffer*>(
        lookup(block_store, MGL_BLK_FRAMEBUFFER, op->sv.blk[MGL_BLK_FRAMEBUFFER]));
    if (!misc || !vtx) return -1;

    uint64_t prog_key = 0u;
    uint8_t domain = 0u, spacing = 0u, winding = 0u;
    uint32_t max_factor = 64u;
    uint32_t cpc = misc->patch_vertices ? misc->patch_vertices : 3u;
    uint32_t patch_count = 0u;
    uint32_t instances = 1u;
    uint32_t base_instance = 0u;
    uint64_t factor_instance_stride = 0u;
    MTL::Buffer* cp_buf = nullptr;
    MTL::Buffer* fac_buf = nullptr;
    int release_local = 0;

    if (scratch && scratch->cp_mtl && scratch->factor_mtl) {
        prog_key = scratch->prog_key;
        domain = scratch->domain;
        spacing = scratch->spacing;
        winding = scratch->winding;
        max_factor = scratch->max_factor;
        cpc = scratch->control_point_count;
        patch_count = scratch->patch_count;
        instances = scratch->instances;
        base_instance = scratch->base_instance;
        factor_instance_stride = scratch->factor_instance_stride;
        cp_buf = static_cast<MTL::Buffer*>(scratch->cp_mtl);
        fac_buf = static_cast<MTL::Buffer*>(scratch->factor_mtl);
        if (scratch->patch_mtl) {
            mglEncoderShadowSetBuffer(shadow, MGL_SHADOW_STAGE_VERTEX,
                                      MGL_AIR_TESS_SLOT_PATCH_OUT,
                                      scratch->patch_mtl, 0u);
        }
    } else {
        const MGLBlockProgram* prog = nullptr;
        MGLV2TessProgramInfo info{};
        if (!lookupProg(op, lookup, block_store, &prog, &prog_key, &info))
            return -1;
        if (info.has_tcs) return -1; /* caller must run TCS first */

        DrawArgs args{};
        if (!parseDrawArgs(op, &args)) return 0;

        MGLTessDrawInput draw{};
        draw.vertex_count = args.count;
        draw.first_vertex = args.first;
        draw.instance_count = args.instances;
        draw.base_instance = args.base_instance;
        draw.patch_vertices = cpc;
        draw.indexed = args.indexed ? 1u : 0u;

        MGLTessProgramMeta meta{};
        meta.domain = info.domain;
        meta.spacing = info.spacing;
        meta.winding = info.winding;
        meta.has_tcs = 0u;
        meta.point_mode = info.point_mode;
        meta.tcs_out_vertices = (uint8_t)cpc;
        meta.max_tess_factor = 64u;
        meta.per_vertex_stride = info.per_vertex_stride;
        meta.per_patch_stride = 0u;

        MGLTessPlan plan{};
        if (mglLowerBuildTessPlan(&draw, &meta, &plan) != 0 || plan.empty_draw)
            return plan.empty_draw ? 0 : -1;

        const void* ibo_mtl =
            args.indexed ? resolveIbo(vtx, resources) : nullptr;
        if (args.indexed && !ibo_mtl) return -1;

        std::vector<uint8_t> cps;
        if (!packControlPoints(vtx, resources, args.first, args.count,
                               args.indexed, ibo_mtl, args.index_offset,
                               args.index_size, args.base_vertex,
                               info.per_vertex_stride, &cps))
            return -1;

        const uint64_t canon_bytes =
            (uint64_t)plan.total_patches *
            (uint64_t)MGL_AIR_TESS_FACTOR_RECORD_BYTES;
        std::vector<uint8_t> canonical((size_t)canon_bytes, 0);
        if (mglRenderFillDefaultTessFactorBuffer(
                canonical.data(), canon_bytes, misc->patch_default_outer_level,
                misc->patch_default_inner_level, plan.total_patches) != 0)
            return -1;
        std::vector<uint8_t> native_factors;
        if (!packNativeFactors(canonical.data(), canon_bytes, plan.total_patches,
                               plan.factor_stride_bytes, &native_factors))
            return -1;

        auto* device = static_cast<MTL::Device*>(mtl_device);
        cp_buf = device->newBuffer(cps.data(), cps.size(),
                                   MTL::ResourceStorageModeShared);
        fac_buf = device->newBuffer(native_factors.data(), native_factors.size(),
                                    MTL::ResourceStorageModeShared);
        if (!cp_buf || !fac_buf) {
            if (cp_buf) cp_buf->release();
            if (fac_buf) fac_buf->release();
            return -1;
        }
        release_local = 1;
        domain = info.domain;
        spacing = info.spacing;
        winding = info.winding;
        max_factor = plan.clamped_max_factor;
        patch_count = plan.patch_count;
        instances = args.instances;
        base_instance = args.base_instance;
        factor_instance_stride =
            (uint64_t)plan.patch_count * (uint64_t)plan.factor_stride_bytes;
    }

    uint32_t color_fmt = 0u;
    uint32_t samples = fb && fb->samples ? fb->samples : 1u;
    const void* pso = mglRenderV2ResolveTessPSO(
        mtl_device, prog_key, color_fmt, samples, domain, spacing, winding,
        max_factor, cpc);
    if (!pso) {
        if (release_local) {
            cp_buf->release();
            fac_buf->release();
        }
        return -1;
    }

    mglEncoderShadowSetPSO(shadow, pso);
    mglEncoderShadowSetTessellationFactorBuffer(shadow, fac_buf, 0u,
                                                factor_instance_stride);
    mglEncoderShadowSetBuffer(shadow, MGL_SHADOW_STAGE_VERTEX, 0u, cp_buf, 0u);
    mglEncoderShadowSetBuffer(shadow, MGL_SHADOW_STAGE_VERTEX,
                              MGL_AIR_TESS_SLOT_GL_IN, cp_buf, 0u);
    uint32_t patch_info[2] = {cpc, cpc};
    mglEncoderShadowSetBytes(shadow, MGL_SHADOW_STAGE_VERTEX,
                             MGL_AIR_TESS_SLOT_PATCH_INFO, patch_info,
                             sizeof(patch_info));

    mglEncoderShadowDrawPatches(shadow, cpc, 0u, patch_count, nullptr, 0u,
                                instances, base_instance);

    if (release_local) {
        cp_buf->release();
        fac_buf->release();
    }
    (void)pool;
    return 0;
}

int mglV2ExecuteNativeTess(MGLEncoderShadow* shadow,
                           MGLResourceTable* resources,
                           MGLMemoryPool* pool,
                           const MGLLoweredOp* op,
                           MGLBlockLookupFn lookup,
                           const void* block_store,
                           void* mtl_device)
{
    return mglV2EncodeNativeTessDraw(shadow, resources, pool, op, lookup,
                                     block_store, mtl_device, nullptr);
}

#else /* MGL_PLATFORM_SHELL_SMOKE */

void mglV2TessScratchRelease(MGLV2TessScratch* scratch)
{
    if (scratch) memset(scratch, 0, sizeof(*scratch));
}

int mglV2NativeTessNeedsTcs(const MGLLoweredOp*, MGLBlockLookupFn, const void*)
{
    return 0;
}

int mglV2DispatchNativeTCS(void*, MGLResourceTable*, const MGLLoweredOp*,
                           MGLBlockLookupFn, const void*, void*,
                           MGLV2TessScratch*)
{
    return -1;
}

int mglV2EncodeNativeTessDraw(MGLEncoderShadow*, MGLResourceTable*,
                              MGLMemoryPool*, const MGLLoweredOp*,
                              MGLBlockLookupFn, const void*, void*,
                              const MGLV2TessScratch*)
{
    return -1;
}

int mglV2ExecuteNativeTess(MGLEncoderShadow*, MGLResourceTable*, MGLMemoryPool*,
                           const MGLLoweredOp*, MGLBlockLookupFn, const void*,
                           void*)
{
    return -1;
}

#endif
