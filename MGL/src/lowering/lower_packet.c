/* SPDX-License-Identifier: LGPL-3.0-only */
#include "lower_packet.h"

#include "mgl_env_flags.h"

#include <string.h>

static void mglLowerPushUsage(MGLLoweredOp *op,
                              MGLResourceId res_id,
                              uint32_t mip,
                              uint32_t layer,
                              uint32_t access_mask)
{
    if (!op || res_id == MGL_RESOURCE_ID_INVALID || access_mask == 0u) {
        return;
    }
    for (uint32_t i = 0u; i < op->usage_count; i++) {
        if (op->usages[i].res_id == res_id &&
            op->usages[i].mip == mip &&
            op->usages[i].layer == layer) {
            op->usages[i].access_mask |= access_mask;
            return;
        }
    }
    if (op->usage_count < MGL_LOWERED_MAX_USAGES) {
        MGLResourceUsage *u = &op->usages[op->usage_count++];
        u->res_id = res_id;
        u->mip = mip;
        u->layer = layer;
        u->access_mask = access_mask;
    }
}

static void mglLowerCollectDrawUsages(MGLLoweredOp *op,
                                      const MGLBlockVertexInput *vtx,
                                      const MGLBlockResources *res,
                                      const MGLBlockUniforms *uni,
                                      const MGLBlockFramebuffer *fb,
                                      int indexed)
{
    if (vtx) {
        if (indexed && vtx->element_buffer_id != MGL_RESOURCE_ID_INVALID) {
            mglLowerPushUsage(op, vtx->element_buffer_id, 0u, 0u, MGL_ACCESS_READ_VS);
        }
        uint32_t mask = vtx->used_binding_mask;
        while (mask != 0u) {
            uint32_t i = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1u;
            if (i >= MGL_ABI_MAX_VERTEX_BINDINGS) break;
            if (vtx->bindings[i].buffer_id != MGL_RESOURCE_ID_INVALID) {
                mglLowerPushUsage(op, vtx->bindings[i].buffer_id, 0u, 0u, MGL_ACCESS_READ_VS);
            }
        }
    }
    if (uni && uni->arena_buffer_id != MGL_RESOURCE_ID_INVALID) {
        uint32_t mask = 0u;
        if (uni->vs_size > 0u) mask |= MGL_ACCESS_READ_VS;
        if (uni->fs_size > 0u) mask |= MGL_ACCESS_READ_FS;
        if (uni->cs_size > 0u) mask |= MGL_ACCESS_READ_CS;
        mglLowerPushUsage(op, uni->arena_buffer_id, 0u, 0u, mask);
    }
    if (res) {
        for (uint32_t i = 0u; i < res->texture_slot_count && i < MGL_ABI_MAX_STAGE_TEXTURES; i++) {
            const uint8_t st = res->texture_slots[i].stage;
            uint32_t access = MGL_ACCESS_READ_FS;
            if (st == MGL_ABI_STAGE_VS || st == MGL_ABI_STAGE_GS) {
                access = MGL_ACCESS_READ_VS;
            } else if (st == MGL_ABI_STAGE_FS) {
                access = MGL_ACCESS_READ_FS;
            } else if (st == MGL_ABI_STAGE_CS || st == MGL_ABI_STAGE_TCS) {
                access = MGL_ACCESS_READ_CS;
            } else if (st == MGL_ABI_STAGE_TES) {
                access = MGL_ACCESS_READ_VS | MGL_ACCESS_READ_CS;
            }
            if ((res->texture_slots[i].flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE) != 0u &&
                (res->texture_slots[i].flags & MGL_ABI_TEX_FLAG_STORAGE_IMAGE_RO) == 0u) {
                access |= MGL_ACCESS_WRITE_STORAGE;
            }
            mglLowerPushUsage(op, res->texture_slots[i].texture_id, 0u, 0u, access);
        }
        for (uint32_t i = 0u; i < res->buffer_slot_count && i < MGL_ABI_MAX_STAGE_BUFFERS; i++) {
            const uint8_t st = res->buffer_slots[i].stage;
            uint32_t read_access = MGL_ACCESS_READ_FS;
            if (st == MGL_ABI_STAGE_VS || st == MGL_ABI_STAGE_GS) {
                read_access = MGL_ACCESS_READ_VS;
            } else if (st == MGL_ABI_STAGE_FS) {
                read_access = MGL_ACCESS_READ_FS;
            } else if (st == MGL_ABI_STAGE_CS || st == MGL_ABI_STAGE_TCS) {
                read_access = MGL_ACCESS_READ_CS;
            } else if (st == MGL_ABI_STAGE_TES) {
                read_access = MGL_ACCESS_READ_VS | MGL_ACCESS_READ_CS;
            }
            uint32_t access = (res->buffer_slots[i].access_kind >= 2u)
                ? (read_access | MGL_ACCESS_WRITE_STORAGE)
                : read_access;
            mglLowerPushUsage(op, res->buffer_slots[i].buffer_id, 0u, 0u, access);
        }
    }
    if (fb && !fb->is_default_fbo) {
        for (uint32_t i = 0u; i < MGL_ABI_MAX_COLOR_ATTACHMENTS; i++) {
            if ((fb->color_attachment_mask & (1u << i)) != 0u) {
                mglLowerPushUsage(op, fb->color[i].texture_id,
                                  fb->color[i].level, fb->color[i].layer,
                                  MGL_ACCESS_WRITE_RT);
            }
        }
        if (fb->depth.texture_id != MGL_RESOURCE_ID_INVALID) {
            mglLowerPushUsage(op, fb->depth.texture_id,
                              fb->depth.level, fb->depth.layer,
                              MGL_ACCESS_WRITE_DS);
        }
        if (fb->stencil.texture_id != MGL_RESOURCE_ID_INVALID) {
            mglLowerPushUsage(op, fb->stencil.texture_id,
                              fb->stencil.level, fb->stencil.layer,
                              MGL_ACCESS_WRITE_DS);
        }
    }
}

static inline const void *mglLowerLookupBlock(MGLLoweredOp *op,
                                              MGLBlockLookupFn lookup,
                                              const void *block_store,
                                              MGLBlockKind kind)
{
    if (!lookup || op->sv.blk[kind] == MGL_BLOCK_ID_INVALID) {
        return NULL;
    }
    const void *ptr = lookup(block_store, kind, op->sv.blk[kind]);
    op->blocks[kind] = ptr;
    return ptr;
}

int mglLowerPacket(const MGLPacket *pkt,
                   const uint8_t *payload_base,
                   uint32_t payload_size,
                   MGLBlockLookupFn lookup,
                   const void *block_store,
                   MGLLoweredOpList *out_ops)
{
    if (!pkt || !out_ops) {
        return -1;
    }
    out_ops->count = 0u;
    MGLLoweredOp *op = &out_ops->ops[0];
    memset(op, 0, offsetof(MGLLoweredOp, usages));

    op->sv = pkt->sv;
    op->prim_mode = pkt->prim_mode;
    op->flags = pkt->flags;
    op->payload_offset = pkt->payload_offset;

    switch (pkt->kind) {
    case MGL_PKT_DRAW:
    case MGL_PKT_DRAW_INDEXED:
    case MGL_PKT_MULTI_DRAW:
    case MGL_PKT_MULTI_DRAW_INDEXED: {
        const MGLBlockRaster *raster = (const MGLBlockRaster *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_RASTER);
        const MGLBlockDepthStencil *ds = (const MGLBlockDepthStencil *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_DEPTH_STENCIL);
        const MGLBlockBlend *blend = (const MGLBlockBlend *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_BLEND);
        const MGLBlockVertexInput *vtx = (const MGLBlockVertexInput *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_VERTEX_INPUT);
        const MGLBlockProgram *prog = (const MGLBlockProgram *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_PROGRAM);
        const MGLBlockResources *res = (const MGLBlockResources *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_RESOURCES);
        const MGLBlockUniforms *uni = (const MGLBlockUniforms *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_UNIFORMS);
        const MGLBlockFramebuffer *fb = (const MGLBlockFramebuffer *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_FRAMEBUFFER);
        mglLowerComputePsoKey(prog, vtx, fb, blend, raster, pkt->prim_mode, &op->pso_key);
        mglLowerComputeDepthStencilKey(ds, &op->ds_key);
        int indexed = (pkt->kind == MGL_PKT_DRAW_INDEXED ||
                       pkt->kind == MGL_PKT_MULTI_DRAW_INDEXED);
        mglLowerCollectDrawUsages(op, vtx, res, uni, fb, indexed);
        /* Native tess: TCS/TES present (flags bit 2) and not mesh_gs_tess
         * (bit 11). Packet prim is GL_PATCHES (0x000E) or MGL_PRIM_PATCHES. */
        const int is_native_tess =
            prog && (prog->flags & (1u << 2)) != 0u &&
            (prog->flags & (1u << 11)) == 0u &&
            (pkt->prim_mode == (uint8_t)0x000Eu ||
             pkt->prim_mode == (uint8_t)MGL_PRIM_PATCHES);
        if (op->pso_key.is_mesh_gs) {
            op->kind = MGL_OP_RENDER_MESH_GS;
            if (prog && (prog->flags & (1u << 3)) != 0u)
                op->flags = (uint16_t)(op->flags | MGL_PKT_FLAG_MESH_XFB_FN);
            if (prog && (prog->flags & (1u << 4)) != 0u)
                op->flags = (uint16_t)(op->flags | MGL_PKT_FLAG_MESH_XFB2);
            if (pkt->kind == MGL_PKT_DRAW) {
                op->arg0 = pkt->u.draw.count;
                op->arg1 = pkt->u.draw.first;
                op->arg2 = (int32_t)pkt->u.draw.instances;
                op->arg3 = pkt->u.draw.base_instance;
            } else if (pkt->kind == MGL_PKT_DRAW_INDEXED) {
                op->flags = (uint16_t)(op->flags | MGL_PKT_FLAG_MESH_INDEXED);
                op->arg0 = pkt->u.indexed.count;
                op->arg1 = pkt->u.indexed.index_offset;
                op->arg2 = pkt->u.indexed.base_vertex;
                op->arg3 = (int32_t)pkt->u.indexed.instances;
            }
        } else if (is_native_tess) {
            op->kind = MGL_OP_RENDER_TESS;
            if (pkt->kind == MGL_PKT_DRAW) {
                op->arg0 = pkt->u.draw.first;
                op->arg1 = pkt->u.draw.count;
                op->arg2 = (int32_t)pkt->u.draw.instances;
                op->arg3 = pkt->u.draw.base_instance;
            } else if (pkt->kind == MGL_PKT_DRAW_INDEXED) {
                op->flags = (uint16_t)(op->flags | MGL_PKT_FLAG_MESH_INDEXED);
                op->arg0 = pkt->u.indexed.count;
                op->arg1 = pkt->u.indexed.instances;
                op->arg2 = pkt->u.indexed.base_vertex;
                op->arg3 = pkt->u.indexed.index_offset;
            } else {
                /* Multi-draw patches: not yet; leave as NOP-sized empty. */
                op->kind = MGL_OP_NOP;
            }
        } else if (pkt->kind == MGL_PKT_DRAW) {
            op->kind = MGL_OP_RENDER_DRAW;
            op->arg0 = pkt->u.draw.first;
            op->arg1 = pkt->u.draw.count;
            op->arg2 = (int32_t)pkt->u.draw.instances;
            op->arg3 = pkt->u.draw.base_instance;
        } else if (pkt->kind == MGL_PKT_DRAW_INDEXED) {
            op->kind = MGL_OP_RENDER_DRAW_INDEXED;
            op->arg0 = pkt->u.indexed.count;
            op->arg1 = pkt->u.indexed.instances;
            op->arg2 = pkt->u.indexed.base_vertex;
            op->arg3 = pkt->u.indexed.index_offset;
        } else if (pkt->kind == MGL_PKT_MULTI_DRAW) {
            op->kind = MGL_OP_RENDER_MULTI_DRAW;
            op->arg0 = pkt->u.multi.draw_count;
            op->arg1 = pkt->u.multi.base_instance;
            op->arg3 = pkt->u.multi.stride;
        } else {
            op->kind = MGL_OP_RENDER_MULTI_DRAW_INDEXED;
            op->arg0 = pkt->u.multi.draw_count;
            op->arg1 = pkt->u.multi.base_instance;
            op->arg3 = pkt->u.multi.stride;
        }
        out_ops->count = 1u;
        return 0;
    }
    case MGL_PKT_DRAW_INDIRECT: {
        const MGLBlockRaster *raster = (const MGLBlockRaster *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_RASTER);
        const MGLBlockDepthStencil *ds = (const MGLBlockDepthStencil *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_DEPTH_STENCIL);
        const MGLBlockBlend *blend = (const MGLBlockBlend *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_BLEND);
        const MGLBlockVertexInput *vtx = (const MGLBlockVertexInput *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_VERTEX_INPUT);
        const MGLBlockProgram *prog = (const MGLBlockProgram *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_PROGRAM);
        const MGLBlockResources *res = (const MGLBlockResources *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_RESOURCES);
        const MGLBlockUniforms *uni = (const MGLBlockUniforms *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_UNIFORMS);
        const MGLBlockFramebuffer *fb = (const MGLBlockFramebuffer *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_FRAMEBUFFER);
        int indexed = (pkt->u.indirect.max_draws & 1u) != 0u;
        mglLowerComputePsoKey(prog, vtx, fb, blend, raster, pkt->prim_mode, &op->pso_key);
        mglLowerComputeDepthStencilKey(ds, &op->ds_key);
        mglLowerCollectDrawUsages(op, vtx, res, uni, fb, indexed);
        mglLowerPushUsage(op, pkt->u.indirect.buf, 0u, 0u, MGL_ACCESS_INDIRECT_READ);
        op->kind = MGL_OP_RENDER_DRAW_INDIRECT;
        op->arg0 = pkt->u.indirect.buf;
        op->arg1 = pkt->u.indirect.offset;
        op->arg2 = indexed ? 1 : 0;
        op->arg3 = pkt->u.indirect.max_draws >> 1;
        out_ops->count = 1u;
        return 0;
    }
    case MGL_PKT_DISPATCH: {
        const MGLBlockResources *res = (const MGLBlockResources *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_RESOURCES);
        const MGLBlockUniforms *uni = (const MGLBlockUniforms *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_UNIFORMS);
        op->kind = MGL_OP_COMPUTE_DISPATCH;
        op->arg0 = pkt->u.dispatch.groups_x;
        op->arg1 = pkt->u.dispatch.groups_y;
        op->arg3 = pkt->u.dispatch.groups_z;
        mglLowerCollectDrawUsages(op, NULL, res, uni, NULL, 0);
        out_ops->count = 1u;
        return 0;
    }
    case MGL_PKT_DISPATCH_INDIRECT: {
        const MGLBlockResources *res = (const MGLBlockResources *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_RESOURCES);
        const MGLBlockUniforms *uni = (const MGLBlockUniforms *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_UNIFORMS);
        op->kind = MGL_OP_COMPUTE_DISPATCH_INDIRECT;
        op->arg0 = pkt->u.indirect.buf;
        op->arg1 = pkt->u.indirect.offset;
        mglLowerCollectDrawUsages(op, NULL, res, uni, NULL, 0);
        mglLowerPushUsage(op, pkt->u.indirect.buf, 0u, 0u, MGL_ACCESS_INDIRECT_READ);
        out_ops->count = 1u;
        return 0;
    }
    case MGL_PKT_CLEAR: {
        const MGLBlockFramebuffer *fb = (const MGLBlockFramebuffer *)
            mglLowerLookupBlock(op, lookup, block_store, MGL_BLK_FRAMEBUFFER);
        op->kind = MGL_OP_RENDER_CLEAR;
        mglLowerCollectDrawUsages(op, NULL, NULL, NULL, fb, 0);
        out_ops->count = 1u;
        return 0;
    }
    case MGL_PKT_COPY_BUFFER:
    case MGL_PKT_UPDATE_BUFFER:
        op->kind = MGL_OP_BLIT_COPY_BUFFER;
        if (payload_base &&
            pkt->payload_offset + sizeof(MGLPayloadCopyBuf64) <= payload_size) {
            MGLPayloadCopyBuf64 cp;
            memcpy(&cp, payload_base + pkt->payload_offset, sizeof(cp));
            mglLowerPushUsage(op, cp.src, 0u, 0u, MGL_ACCESS_BLIT_READ);
            mglLowerPushUsage(op, cp.dst, 0u, 0u, MGL_ACCESS_BLIT_WRITE);
        } else {
            mglLowerPushUsage(op, pkt->u.copy_buf.src, 0u, 0u, MGL_ACCESS_BLIT_READ);
            mglLowerPushUsage(op, pkt->u.copy_buf.dst, 0u, 0u, MGL_ACCESS_BLIT_WRITE);
        }
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_COPY_IMAGE:
        op->kind = MGL_OP_BLIT_COPY_IMAGE;
        if (payload_base &&
            pkt->payload_offset + sizeof(MGLPayloadCopyImage) <= payload_size) {
            MGLPayloadCopyImage ci;
            memcpy(&ci, payload_base + pkt->payload_offset, sizeof(ci));
            mglLowerPushUsage(op, ci.src_tex, ci.src_level, ci.src_slice,
                              MGL_ACCESS_BLIT_READ);
            mglLowerPushUsage(op, ci.dst_tex, ci.dst_level, ci.dst_slice,
                              MGL_ACCESS_BLIT_WRITE);
        } else {
            mglLowerPushUsage(op, pkt->u.copy_buf.src, 0u, 0u, MGL_ACCESS_BLIT_READ);
            mglLowerPushUsage(op, pkt->u.copy_buf.dst, 0u, 0u, MGL_ACCESS_BLIT_WRITE);
        }
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_UPDATE_TEXTURE:
        op->kind = MGL_OP_BLIT_UPDATE_TEXTURE;
        if (payload_base &&
            pkt->payload_offset + sizeof(MGLPayloadUpdateTex) <= payload_size) {
            MGLPayloadUpdateTex ut;
            memcpy(&ut, payload_base + pkt->payload_offset, sizeof(ut));
            mglLowerPushUsage(op, ut.src_ring_buf, 0u, 0u, MGL_ACCESS_BLIT_READ);
            mglLowerPushUsage(op, ut.dst_tex, ut.level, ut.slice, MGL_ACCESS_BLIT_WRITE);
        }
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_GENERATE_MIPMAP:
        op->kind = MGL_OP_BLIT_GENERATE_MIPMAPS;
        op->arg0 = pkt->u.resource.res_id;
        mglLowerPushUsage(op, pkt->u.resource.res_id, 0u, 0u,
                          MGL_ACCESS_BLIT_READ | MGL_ACCESS_BLIT_WRITE);
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_MEMORY_BARRIER:
    case MGL_PKT_TEXTURE_BARRIER:
        op->kind = MGL_OP_MEMORY_BARRIER;
        op->arg0 = (pkt->kind == MGL_PKT_TEXTURE_BARRIER)
            ? 2u /* textures */
            : (pkt->u.resource.arg0 ? pkt->u.resource.arg0 : 3u /* buffers + textures */);
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_INVALIDATE:
        op->kind = MGL_OP_INVALIDATE_FB;
        op->payload_offset = pkt->payload_offset;
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_BLIT_FRAMEBUFFER:
        op->kind = MGL_OP_BLIT_FRAMEBUFFER;
        op->arg0 = pkt->u.copy_buf.src;
        op->arg1 = pkt->u.copy_buf.dst;
        if (payload_base &&
            pkt->payload_offset + sizeof(MGLPayloadBlit) <= payload_size) {
            MGLPayloadBlit bl;
            memcpy(&bl, payload_base + pkt->payload_offset, sizeof(bl));
            int pushed_any = 0;
            if (bl.mask & 0x4000u /* GL_COLOR_BUFFER_BIT */) {
                if (bl.color_src.tex_id != MGL_RESOURCE_ID_INVALID) {
                    mglLowerPushUsage(op, bl.color_src.tex_id, bl.color_src.level,
                                      bl.color_src.slice, MGL_ACCESS_BLIT_READ);
                    pushed_any = 1;
                }
                const uint32_t n = bl.color_dst_count <= 8u ? bl.color_dst_count : 8u;
                for (uint32_t i = 0u; i < n; ++i) {
                    if (bl.color_dst[i].tex_id != MGL_RESOURCE_ID_INVALID) {
                        mglLowerPushUsage(op, bl.color_dst[i].tex_id, bl.color_dst[i].level,
                                          bl.color_dst[i].slice, MGL_ACCESS_BLIT_WRITE);
                        pushed_any = 1;
                    }
                }
            }
            if (bl.mask & 0x0100u /* GL_DEPTH_BUFFER_BIT */) {
                if (bl.depth_src.tex_id != MGL_RESOURCE_ID_INVALID) {
                    mglLowerPushUsage(op, bl.depth_src.tex_id, bl.depth_src.level,
                                      bl.depth_src.slice, MGL_ACCESS_BLIT_READ);
                    pushed_any = 1;
                }
                if (bl.depth_dst.tex_id != MGL_RESOURCE_ID_INVALID) {
                    mglLowerPushUsage(op, bl.depth_dst.tex_id, bl.depth_dst.level,
                                      bl.depth_dst.slice, MGL_ACCESS_BLIT_WRITE);
                    pushed_any = 1;
                }
            }
            if (bl.mask & 0x0400u /* GL_STENCIL_BUFFER_BIT */) {
                if (bl.stencil_src.tex_id != MGL_RESOURCE_ID_INVALID) {
                    mglLowerPushUsage(op, bl.stencil_src.tex_id, bl.stencil_src.level,
                                      bl.stencil_src.slice, MGL_ACCESS_BLIT_READ);
                    pushed_any = 1;
                }
                if (bl.stencil_dst.tex_id != MGL_RESOURCE_ID_INVALID) {
                    mglLowerPushUsage(op, bl.stencil_dst.tex_id, bl.stencil_dst.level,
                                      bl.stencil_dst.slice, MGL_ACCESS_BLIT_WRITE);
                    pushed_any = 1;
                }
            }
            if (!pushed_any) {
                mglLowerPushUsage(op, pkt->u.copy_buf.src, 0u, 0u, MGL_ACCESS_BLIT_READ);
                mglLowerPushUsage(op, pkt->u.copy_buf.dst, 0u, 0u, MGL_ACCESS_BLIT_WRITE);
            }
        } else {
            mglLowerPushUsage(op, pkt->u.copy_buf.src, 0u, 0u, MGL_ACCESS_BLIT_READ);
            mglLowerPushUsage(op, pkt->u.copy_buf.dst, 0u, 0u, MGL_ACCESS_BLIT_WRITE);
        }
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_QUERY_BEGIN:
        op->kind = MGL_OP_QUERY_BEGIN;
        op->arg0 = pkt->u.resource.res_id;
        op->arg1 = pkt->u.resource.kind;
        op->arg3 = pkt->u.resource.arg0;
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_QUERY_END:
        op->kind = MGL_OP_QUERY_END;
        op->arg0 = pkt->u.resource.res_id;
        op->arg1 = pkt->u.resource.kind;
        op->arg3 = pkt->u.resource.arg0;
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_QUERY_COUNTER:
        op->kind = MGL_OP_QUERY_COUNTER;
        op->arg0 = pkt->u.resource.res_id;
        op->arg1 = pkt->u.resource.kind;
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_XFB_BEGIN:
    case MGL_PKT_XFB_PAUSE:
    case MGL_PKT_XFB_RESUME:
    case MGL_PKT_XFB_END:
        op->kind = MGL_OP_XFB_CONTROL;
        op->arg0 = pkt->kind;
        op->arg1 = pkt->u.resource.arg0;
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_SIGNAL:
        op->kind = MGL_OP_SIGNAL_TIMELINE;
        op->timeline_value = pkt->u.signal.timeline_value;
        out_ops->count = 1u;
        return 0;
    case MGL_PKT_PRESENT:
        op->kind = MGL_OP_PRESENT;
        out_ops->count = 1u;
        return 0;
    default:
        op->kind = MGL_OP_NOP;
        out_ops->count = 0u;
        return 0;
    }
}
