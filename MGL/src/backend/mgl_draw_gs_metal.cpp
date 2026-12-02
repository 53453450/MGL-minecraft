/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

/*
 * General AIR 2.9 Metal Mesh Shader Geometry Shader execution path.
 *
 * Replaces the legacy Compute GS + Passthrough VS expansion with direct
 * MTLMeshRenderPipelineDescriptor + drawMeshThreadgroups execution inside
 * the active render pass. Zero Compute GS pipeline, zero passthrough VS,
 * zero intermediate GS output buffer on non-XFB draws.
 */

#include "mgl_draw_gs.h"
#include "mgl_env_flags.h"

#include "glm_limits.h"

#include "mgl_air_gs_abi.h"
#include "mgl_aux_assets.h"
#include "mgl_draw_encode.h"
#include "mgl_draw_tess.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_readback.h"
#include "mgl_render_api_query.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_shader_abi.h"
#include "mgl_types_buffer.h"
#include "mgl_dirty_bits.h"

#include <CoreFoundation/CoreFoundation.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" Program *mglResolveProgramForStageFromState(GLMContext ctx, int stage);
extern "C" GLboolean mglHasActiveIndexedPrimitiveQuery(GLMContext ctx);
extern "C" GLboolean mglHasActivePrimitiveQuery(GLMContext ctx);
extern "C" GLboolean mglHasActiveGeometryShaderQuery(GLMContext ctx);
extern "C" int mglTessCommandBufferNeedsNew(int has_state, uint32_t status);

namespace {

constexpr uint32_t kMglGsRasterSuccessDirty =
    DIRTY_VAO | DIRTY_BUFFER | DIRTY_TEX | DIRTY_TEX_BINDING | DIRTY_SAMPLER |
    DIRTY_PROGRAM | DIRTY_RENDER_STATE | DIRTY_BUFFER_BASE_STATE | DIRTY_FBO;

struct OwnedList {
    const MGLGsMetalExpansionHostOps *ops = nullptr;
    std::vector<void *> items;
    void track(void *p)
    {
        if (p) {
            items.push_back(p);
        }
    }
    ~OwnedList()
    {
        if (!ops || !ops->release) {
            for (void *p : items) {
                if (p) {
                    CFRelease(p);
                }
            }
            return;
        }
        for (void *p : items) {
            if (p) {
                ops->release(p);
            }
        }
    }
};

static void gs_log(const MGLGsMetalExpansionHostOps *ops, const char *msg)
{
    if (ops && ops->log_diag && msg) {
        ops->log_diag(msg);
    } else if (msg) {
        std::fputs(msg, stderr);
        std::fputc('\n', stderr);
    }
}

static void gs_logf(const MGLGsMetalExpansionHostOps *ops, const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    gs_log(ops, buf);
}

static int gs_ops_ready(const MGLGsMetalExpansionHostOps *ops)
{
    return ops && ops->renderer && ops->create_buffer &&
           ops->create_buffer_with_bytes && ops->buffer_contents &&
           ops->buffer_length && ops->ensure_command_buffer &&
           ops->bind_draw_textures && ops->mtl_for_buffer &&
           ops->fill_compute_bindings && ops->command_buffer_owner &&
           ops->recovery_owner && ops->set_expansion && ops->mark_cb_has_work &&
           ops->begin_blit && ops->blit_copy && ops->end_blit &&
           ops->process_gl_state && ops->encoder_has_current &&
           ops->raster_empty && ops->fully_culled &&
           ops->apply_polygon_offset && ops->binding_state_owner &&
           ops->rebind_fragment_after_gs && ops->encoder_owner &&
           ops->flush_command_buffer && ops->record_queries;
}

} // namespace

extern "C" int mglDrawGsExecuteMetalExpansion(
    GLMContext ctx, GLenum mode, GLint first, GLsizei count, GLenum indexType,
    const void *indices, GLint baseVertex, GLsizei instanceCount,
    GLuint baseInstance, const char *label, Program *program,
    GLenum gs_input_mode, GLenum gs_output_mode, uint32_t output_primitive,
    int indexed, void *gather_buf, const void *gparams_in,
    uint32_t gparams_bytes, const MGLGsComputeLayout *layout, void *input,
    uint64_t input_offset, Program *capture_vs, Program *capture_tes,
    uint32_t pending_stride, const MGLGsMetalExpansionHostOps *ops)
{
    (void)mode;
    (void)first;
    (void)count;
    (void)indexType;
    (void)indices;
    (void)baseVertex;
    (void)baseInstance;
    (void)label;
    (void)gs_input_mode;
    (void)indexed;
    (void)pending_stride;
    (void)gparams_bytes;
    (void)capture_vs;
    (void)capture_tes;

    if (!gs_ops_ready(ops) || !ctx || !program || !layout || !gparams_in) {
        return 1;
    }

    OwnedList owned;
    owned.ops = ops;

    MGLAIRGSGatherParams gparams;
    std::memcpy(&gparams, gparams_in, sizeof(gparams));
    const MGLGsComputeLayout gsLayout = *layout;
    const GLuint workItemCount = gsLayout.work_item_count;
    const uint64_t outputStride = gsLayout.output_stride;
    const uint64_t expandedVertices = gsLayout.expanded_vertices;
    const uint64_t recordsPerPrimitive = gsLayout.records_per_primitive;
    const uint32_t maxVertices =
        mglDrawGsMaxVerticesOut(program->geometry_vertices_out);

    MGLRenderCommandBufferState commandState = {0};
    const int hasCommandState = mglRenderCommandBufferOwnerHasState(
        reinterpret_cast<MGLCommandBufferOwner *>(
            ops->command_buffer_owner(ops->renderer)),
        &commandState);
    if (mglTessCommandBufferNeedsNew(hasCommandState, commandState.status)) {
        if (!ops->ensure_command_buffer(ops->renderer)) {
            ctx->active_state->dirty_bits = DIRTY_ALL;
            return 1;
        }
    }

    TransformFeedback *xfbState = ctx->active_state->transform_feedback;
    const bool xfbActive =
        mglDrawGsXFBActive(xfbState != NULL, xfbState && xfbState->active,
                           xfbState && xfbState->paused) != 0;
    const bool hasActiveQuery =
        mglHasActiveIndexedPrimitiveQuery(ctx) ||
        mglHasActivePrimitiveQuery(ctx) ||
        mglHasActiveGeometryShaderQuery(ctx);
    const bool rasterDiscard =
        ctx->active_state->caps.rasterizer_discard != 0;
    const int xfbDiag = std::getenv("MGL_GS_XFB_DIAG") != NULL;

    /* Set Mesh GS runtime flags on MGLAIRGSGatherParams. */
    gparams.mesh_flags = 0u;
    if (rasterDiscard) {
        gparams.mesh_flags |= MGL_AIR_GS_FLAG_RASTER_DISCARD;
    }
    if (xfbActive) {
        gparams.mesh_flags |= MGL_AIR_GS_FLAG_XFB_ACTIVE;
    }
    if (hasActiveQuery || xfbActive) {
        gparams.mesh_flags |= MGL_AIR_GS_FLAG_QUERY_ACTIVE;
    }

    /* Non-XFB Mesh GS draws need ZERO output/counts buffers — only a tiny
     * 64-byte dummy buffer for unused ABI buffer slots. */
    void *dummyBuf = ops->create_buffer(ops->renderer, 64u);
    owned.track(dummyBuf);
    if (!dummyBuf || !ops->buffer_contents(dummyBuf)) {
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return -1;
    }
    std::memset(ops->buffer_contents(dummyBuf), 0, 64u);

    void *output = dummyBuf;
    void *counts = dummyBuf;
    if (xfbActive) {
        const uint64_t outputSize = (uint64_t)gsLayout.output_bytes;
        output = ops->create_buffer(ops->renderer, outputSize);
        owned.track(output);
        counts = ops->create_buffer(ops->renderer, (uint64_t)gsLayout.counts_bytes);
        owned.track(counts);
        if (!output || !counts || !ops->buffer_contents(output) ||
            !ops->buffer_contents(counts)) {
            ctx->active_state->dirty_bits = DIRTY_ALL;
            return -1;
        }
        std::memset(ops->buffer_contents(counts), 0,
                    (size_t)workItemCount * (size_t)MGL_AIR_GS_COUNTS_RECORD_BYTES);
        std::memset(ops->buffer_contents(output), 0, (size_t)outputSize);
        mglDrawGsPresetCounts(ops->buffer_contents(counts), workItemCount);
    }

    MGLAIRGSXFBScatterParams scatterParams;
    std::memset(&scatterParams, 0, sizeof(scatterParams));
    uint32_t xfbBufferCount =
        mglDrawGsFillXFBScatterParams(xfbActive ? program : NULL, &scatterParams);
    uint64_t bufferCapBytes[MGL_AIR_GS_MAX_STREAMS] = {0};
    uint64_t bufferPhysBase[MGL_AIR_GS_MAX_STREAMS] = {0};
    uint64_t bufferDstOffset[MGL_AIR_GS_MAX_STREAMS] = {0};
    uint64_t bufferRemaining[MGL_AIR_GS_MAX_STREAMS] = {0};
    void *bufferDstMTL[MGL_AIR_GS_MAX_STREAMS] = {NULL};

    void *xfbTemporary = NULL;
    void *xfbCaptureBuffer = NULL;
    void *xfbVisBuffer = NULL;
    void *xfbOffsetBuffer = NULL;
    void *xfbWrittenBuffer = NULL;
    void *scatterPipeline = NULL;

    if (xfbActive) {
        MGLGsXFBBufferBinding xfbBindings[MGL_AIR_GS_MAX_STREAMS];
        std::memset(xfbBindings, 0, sizeof(xfbBindings));
        for (uint32_t b = 0u; b < xfbBufferCount; b++) {
            if (scatterParams.buffers[b].stride == 0u) {
                continue;
            }
            BufferBaseTarget *slot =
                &ctx->active_state->buffer_base[_TRANSFORM_FEEDBACK_BUFFER]
                     .buffers[b];
            if (!slot->buf) {
                continue;
            }
            void *mtl = ops->mtl_for_buffer(ops->renderer, slot->buf);
            if (!mtl) {
                continue;
            }
            BufferMap map = {0};
            map.buf = slot->buf;
            map.offset = slot->offset;
            map.size = slot->size;
            const uint64_t mtlLen =
                ops->buffer_length ? ops->buffer_length(mtl)
                                   : (uint64_t)slot->buf->size;
            uint64_t visible = (uint64_t)mglBufferMapVisibleBackingBytes(
                &map, (size_t)mtlLen);
            uint64_t sessionOffset = mglXfbSessionOffsetOr(
                (uint64_t)xfbState->buffer_write_offsets[b], 0u);
            xfbBindings[b].bound = 1u;
            xfbBindings[b].slot_offset = slot->offset;
            xfbBindings[b].session_offset = sessionOffset;
            xfbBindings[b].visible_bytes = visible;
            bufferDstMTL[b] = mtl;
        }
        MGLGsXFBDestPlan destPlan = {0};
        mglDrawGsPlanXFBDestinations(&scatterParams, xfbBufferCount,
                                     (uint32_t)workItemCount,
                                     (uint32_t)expandedVertices, xfbBindings,
                                     &destPlan);
        uint64_t physTotal = destPlan.phys_total;
        for (uint32_t b = 0u; b < xfbBufferCount; b++) {
            if (!destPlan.buffers[b].valid) {
                continue;
            }
            bufferRemaining[b] = destPlan.buffers[b].remaining;
            bufferDstOffset[b] = destPlan.buffers[b].dst_offset;
            bufferCapBytes[b] = destPlan.buffers[b].cap_bytes;
            bufferPhysBase[b] = destPlan.buffers[b].phys_base;
        }
        mglDrawGsFillXFBScatterRuntime(
            &scatterParams, xfbBufferCount, (uint32_t)workItemCount,
            (uint32_t)outputStride, (uint32_t)recordsPerPrimitive,
            output_primitive);

        if (physTotal > 0u && xfbBufferCount > 0u) {
            xfbTemporary = ops->create_buffer(ops->renderer, physTotal);
            owned.track(xfbTemporary);
            if (xfbTemporary && ops->buffer_contents(xfbTemporary)) {
                std::memset(ops->buffer_contents(xfbTemporary), 0,
                            (size_t)physTotal);
                xfbCaptureBuffer = xfbTemporary;
            }
            const uint64_t visBytes =
                mglDrawGsXFBVisBytes((uint32_t)workItemCount);
            xfbVisBuffer = ops->create_buffer(ops->renderer, visBytes);
            xfbOffsetBuffer = ops->create_buffer(ops->renderer, visBytes);
            xfbWrittenBuffer = ops->create_buffer(ops->renderer, visBytes);
            owned.track(xfbVisBuffer);
            owned.track(xfbOffsetBuffer);
            owned.track(xfbWrittenBuffer);
            if (xfbVisBuffer && ops->buffer_contents(xfbVisBuffer)) {
                std::memset(ops->buffer_contents(xfbVisBuffer), 0,
                            (size_t)visBytes);
            }
            if (xfbWrittenBuffer && ops->buffer_contents(xfbWrittenBuffer)) {
                std::memset(ops->buffer_contents(xfbWrittenBuffer), 0,
                            (size_t)visBytes);
            }
            const MGLAuxShaderAsset *scatterAsset =
                mglAuxShaderAssetFind("gs_xfb_scatter");
            if (scatterAsset && scatterAsset->data) {
                void *scatterHandle = NULL;
                char scatterError[256] = {0};
                if (mglRenderGetOrCreateAuxComputePipelineFromMetallib(
                        scatterAsset->data, scatterAsset->size,
                        scatterAsset->hash, "mgl_gs_xfb_scatter",
                        MGL_RENDER_AUX_COMPUTE_GS_XFB_SCATTER, 0u,
                        &scatterHandle, scatterError,
                        sizeof(scatterError)) == 0 &&
                    scatterHandle) {
                    scatterPipeline = scatterHandle;
                    owned.track(scatterPipeline);
                } else {
                    gs_logf(ops, "MGL GS XFB ERROR: scatter pipeline failed: %s",
                            scatterError[0] ? scatterError : "unknown");
                }
            }
            if (!xfbTemporary || !xfbVisBuffer || !xfbOffsetBuffer ||
                !xfbWrittenBuffer || !scatterPipeline) {
                ctx->active_state->dirty_bits = DIRTY_ALL;
                return -1;
            }
        }
    }

    uint64_t bufferStride[MGL_AIR_GS_MAX_STREAMS] = {0};
    for (uint32_t b = 0u; b < MGL_AIR_GS_MAX_STREAMS; b++) {
        bufferStride[b] = scatterParams.buffers[b].stride;
    }
    const uint32_t gsStreamCount =
        mglDrawGsStreamCount(program->geometry_stream_count);

    MGLGsXFBDestPlan destForMeta = {0};
    uint32_t capBytesU32[MGL_AIR_GS_MAX_STREAMS] = {0};
    uint32_t physBaseU32[MGL_AIR_GS_MAX_STREAMS] = {0};
    for (uint32_t b = 0u; b < MGL_AIR_GS_MAX_STREAMS; b++) {
        capBytesU32[b] = (uint32_t)bufferCapBytes[b];
        physBaseU32[b] = (uint32_t)bufferPhysBase[b];
    }
    mglDrawGsFillXFBDestForMeta(capBytesU32, physBaseU32, MGL_AIR_GS_MAX_STREAMS,
                                &destForMeta);
    MGLAIRGSXFBMeta xfbMeta;
    mglDrawGsFillXFBMetaFromDest(&scatterParams, &destForMeta, &xfbMeta);
    mglDrawGsClearXFBMetaIfNoCapture(xfbCaptureBuffer ? 1 : 0, &xfbMeta);
    void *xfbMetaBuf = ops->create_buffer_with_bytes(ops->renderer, &xfbMeta,
                                                     sizeof(xfbMeta));
    owned.track(xfbMetaBuf);
    if (!xfbMetaBuf) {
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return -1;
    }

    if (!ops->bind_draw_textures(ops->renderer, ctx)) {
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return 1;
    }

    /* Assemble GS Mesh-stage bindings (8 ABI slots + all GS user UBOs, SSBOs,
     * atomics, default uniforms, buffer sizes, textures, samplers, images). */
    MGLRenderComputeExecutionPlan meshBindPlan = {0};
    if (!mglDrawGsAppendCoreBindings(
            &meshBindPlan, input, input_offset, output, counts,
            gather_buf ? gather_buf : dummyBuf,
            xfbCaptureBuffer ? xfbCaptureBuffer : dummyBuf, xfbMetaBuf,
            xfbVisBuffer ? xfbVisBuffer : dummyBuf, &gparams,
            (uint32_t)sizeof(gparams))) {
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return -1;
    }

    MGLRenderCopyBackEntry copyBackEntries[31] = {{0}};
    uint32_t copyBackEntryCount = 0u;
    void *gsBindingTemporaries = NULL;
    const int fillOK =
        ops->fill_compute_bindings(ops->renderer, ctx, &meshBindPlan,
                                   copyBackEntries, 31u, &copyBackEntryCount,
                                   &gsBindingTemporaries);
    owned.track(gsBindingTemporaries);
    if (!fillOK) {
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return 1;
    }

    /* Bind the MTLMeshRenderPipelineState (meshFunction = GS AIR 2.9 !air.mesh,
     * fragmentFunction = FS or discard stub) and prepare the active RenderPass. */
    ops->set_expansion(ops->renderer, program, 1,
                       mglDrawGsLastDrawMode(output_primitive));
    if (!ops->process_gl_state(ops->renderer) ||
        !ops->encoder_has_current(ops->renderer)) {
        ops->set_expansion(ops->renderer, NULL, 0, 0);
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return 1;
    }

    if (!mglEnvFlagIsEnabled(MGL_ENV_ABLATE_GS_REBIND)) {
        void *binding = ops->binding_state_owner(ops->renderer);
        if (binding) {
            for (uint32_t slot = 0u; slot < 31u; slot++) {
                (void)mglRenderBindingClearFragmentBuffer(
                    reinterpret_cast<MGLBindingState *>(binding), slot);
            }
            const uint32_t tex_slots = (uint32_t)TEXTURE_UNITS;
            for (uint32_t slot = 0u; slot < tex_slots; slot++) {
                (void)mglRenderBindingClearFragmentTexture(
                    reinterpret_cast<MGLBindingState *>(binding), slot);
            }
        }
        if (!ops->rebind_fragment_after_gs(ops->renderer, ctx)) {
            ops->set_expansion(ops->renderer, NULL, 0, 0);
            ctx->active_state->dirty_bits = DIRTY_ALL;
            return 1;
        }
    }
    ops->apply_polygon_offset(ops->renderer, gs_output_mode);

    if (ops->gpu_capture_start) {
        ops->gpu_capture_start(ops->renderer);
    }

    /* Dispatch the Geometry Shader directly as a Metal Mesh Shader!
     * Grid = (primsPerInst, invocations, instances), tg = (32, 1, 1). */
    const uint32_t primsPerInst =
        gparams.primitives_per_instance ? gparams.primitives_per_instance : 1u;
    const uint32_t invocations =
        (program->geometry_invocations > 0u &&
         program->geometry_invocations <= 32u)
            ? program->geometry_invocations
            : 1u;
    const uint32_t instances =
        instanceCount > 0 ? (uint32_t)instanceCount : 1u;
    char meshErr[256] = {0};
    if (mglRenderEncodeMeshDrawForRenderEncoderOwner(
            reinterpret_cast<MGLRenderEncoderOwner *>(
                ops->encoder_owner(ops->renderer)),
            meshBindPlan.binding_ops, meshBindPlan.binding_op_count,
            primsPerInst, invocations, instances, 32u,
            meshErr, sizeof(meshErr)) != 0) {
        gs_logf(ops, "MGL MESH GS ERROR: drawMeshThreadgroups failed: %s",
                meshErr[0] ? meshErr : "unknown");
        ops->set_expansion(ops->renderer, NULL, 0, 0);
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return 1;
    }

    ops->mark_cb_has_work(ops->renderer);

    /* Copy back any isolated writable buffers written by the Mesh GS. */
    if (copyBackEntryCount > 0u) {
        void *cbBlit = ops->begin_blit(ops->renderer);
        if (cbBlit) {
            for (uint32_t ci = 0u; ci < copyBackEntryCount; ++ci) {
                const MGLRenderCopyBackEntry &e = copyBackEntries[ci];
                if (e.temporary && e.destination && e.length > 0u) {
                    ops->blit_copy(cbBlit, const_cast<void *>(e.temporary), 0u,
                                   const_cast<void *>(e.destination),
                                   e.destination_offset, e.length);
                }
            }
            ops->end_blit(cbBlit);
        }
    }

    const int requireCPUVisibility = mglDrawGsNeedCPUVisibility(
        xfbActive ? 1 : 0, hasActiveQuery ? 1 : 0);
    if (requireCPUVisibility || xfbActive || copyBackEntryCount > 0u ||
        mglEnvFlagIsEnabled(MGL_ENV_GS_DIAG)) {
        ops->flush_command_buffer(ops->renderer, 1);
    }

    /* Ordered multi-stream XFB scatter (only when XFB is active). */
    uint64_t bufferWritten[MGL_AIR_GS_MAX_STREAMS] = {0};
    if (xfbActive && xfbVisBuffer && xfbOffsetBuffer && xfbWrittenBuffer &&
        scatterPipeline && xfbCaptureBuffer &&
        ops->buffer_contents(xfbVisBuffer) &&
        ops->buffer_contents(xfbOffsetBuffer) &&
        ops->buffer_contents(xfbWrittenBuffer)) {
        uint32_t *vis = (uint32_t *)ops->buffer_contents(xfbVisBuffer);
        uint32_t *offsets = (uint32_t *)ops->buffer_contents(xfbOffsetBuffer);
        if (xfbDiag && counts && ops->buffer_contents(counts)) {
            const uint32_t *cw =
                (const uint32_t *)ops->buffer_contents(counts);
            gs_logf(ops, "MGL MESH GS XFB DIAG vertex_count=%u vis[0]=%u",
                    cw[0], vis[0]);
        }
        mglDrawGsExclusivePrefixSum(vis, offsets, (uint32_t)workItemCount,
                                    xfbBufferCount);
        MGLRenderComputeExecutionPlan scatterPlan = {0};
        if (!mglDrawGsFillXFBScatterPlan(
                &scatterPlan, scatterPipeline, &scatterParams,
                (uint32_t)sizeof(scatterParams), xfbVisBuffer, xfbOffsetBuffer,
                output, xfbCaptureBuffer, xfbWrittenBuffer,
                (uint32_t)workItemCount)) {
            ctx->active_state->dirty_bits = DIRTY_ALL;
            ops->set_expansion(ops->renderer, NULL, 0, 0);
            return -1;
        }
        MGLRenderComputeExecutionResult scatterResult = {0};
        char scatterError[256] = {0};
        if (mglRenderExecuteComputeExecutionPlan(
                reinterpret_cast<MGLCommandBufferOwner *>(
                    ops->command_buffer_owner(ops->renderer)),
                reinterpret_cast<MGLCommandBufferRecoveryOwner *>(
                    ops->recovery_owner(ops->renderer)),
                &scatterPlan, NULL, 0u, 1u, &scatterResult, scatterError,
                sizeof(scatterError)) != 0) {
            if (scatterResult.transaction.device_reset_requested &&
                ops->note_device_reset) {
                ops->note_device_reset(ops->renderer);
            }
            gs_logf(ops, "MGL GS XFB ERROR: scatter transaction failed: %s",
                    scatterError[0] ? scatterError : "unknown error");
            ctx->active_state->dirty_bits = DIRTY_ALL;
            ops->set_expansion(ops->renderer, NULL, 0, 0);
            return 1;
        }
        const uint32_t *written =
            (const uint32_t *)ops->buffer_contents(xfbWrittenBuffer);
        for (uint32_t b = 0u; b < xfbBufferCount; b++) {
            bufferWritten[b] = mglDrawGsReduceBufferWritten(
                written, (uint32_t)workItemCount, b);
        }
    }

    uint64_t queryGenerated = 0u;
    uint64_t queryWritten = 0u;
    const MGLAIRGSXFBMeta *queryMeta = NULL;
    if (xfbActive && xfbMetaBuf && ops->buffer_contents(xfbMetaBuf)) {
        const MGLAIRGSXFBMeta *meta =
            (const MGLAIRGSXFBMeta *)ops->buffer_contents(xfbMetaBuf);
        queryMeta = meta;
        if (xfbTemporary) {
            void *xfbBlit = NULL;
            uint8_t *xfbTempBytes =
                (uint8_t *)ops->buffer_contents(xfbTemporary);
            if (xfbTempBytes) {
                for (uint32_t b = 0u; b < xfbBufferCount; b++) {
                    if (scatterParams.buffers[b].stride == 0u) {
                        continue;
                    }
                    uint64_t region = bufferWritten[b];
                    if (region == 0u) {
                        continue;
                    }
                    mglXfbDecodeIntCarriersInBytes(
                        xfbTempBytes + bufferPhysBase[b], region,
                        scatterParams.buffers[b].stride, program, b,
                        _GEOMETRY_SHADER);
                }
            }
            for (uint32_t b = 0u; b < xfbBufferCount; b++) {
                if (!mglDrawGsXFBCopyReady(bufferDstMTL[b] ? 1 : 0,
                                           scatterParams.buffers[b].stride,
                                           bufferWritten[b])) {
                    continue;
                }
                uint64_t copyBytes = mglDrawGsClampXFBCopy(
                    bufferWritten[b], bufferRemaining[b]);
                if (copyBytes == 0u) {
                    continue;
                }
                if (!xfbBlit) {
                    xfbBlit = ops->begin_blit(ops->renderer);
                    if (!xfbBlit) {
                        ops->set_expansion(ops->renderer, NULL, 0, 0);
                        ctx->active_state->dirty_bits = DIRTY_ALL;
                        return 1;
                    }
                }
                BufferBaseTarget *slot =
                    &ctx->active_state
                         ->buffer_base[_TRANSFORM_FEEDBACK_BUFFER]
                         .buffers[b];
                if (xfbTempBytes && slot->buf) {
                    const uint32_t stride = scatterParams.buffers[b].stride;
                    std::vector<uint8_t> covered(stride, 0u);
                    for (uint32_t f = 0u; f < scatterParams.field_count; f++) {
                        const MGLAIRGSXFBFieldDesc &fd = scatterParams.fields[f];
                        if (fd.buffer_index != b) continue;
                        for (uint32_t k = 0u; k < fd.byte_count &&
                                              fd.dst_offset + k < stride; k++) {
                            covered[fd.dst_offset + k] = 1u;
                        }
                    }
                    const uint8_t *existing = NULL;
                    const bool shadowNewer = slot->buf->cpu_shadow_pending ||
                        (slot->buf->data.dirty_bits & DIRTY_BUFFER_DATA);
                    MGLRenderBufferInfo existingInfo = {0};
                    if (!shadowNewer &&
                        mglRenderGetBufferInfo(bufferDstMTL[b],
                                               &existingInfo) == 0 &&
                        bufferDstOffset[b] + copyBytes <=
                            existingInfo.length) {
                        existing = (const uint8_t *)ops->buffer_contents(
                            bufferDstMTL[b]);
                    }
                    if (!existing &&
                        mglXfbCPUShadowFits(
                            slot->buf->data.buffer_data ? 1 : 0,
                            slot->buf->size, bufferDstOffset[b], copyBytes)) {
                        existing =
                            (const uint8_t *)slot->buf->data.buffer_data;
                    }
                    if (existing) {
                        existing += bufferDstOffset[b];
                        uint8_t *tmp = xfbTempBytes + bufferPhysBase[b];
                        for (uint64_t i = 0u; i < copyBytes; i++) {
                            if (!covered[i % stride]) tmp[i] = existing[i];
                        }
                    }
                }
                ops->blit_copy(xfbBlit, xfbTemporary, bufferPhysBase[b],
                               bufferDstMTL[b], bufferDstOffset[b], copyBytes);
                if (slot->buf) {
                    slot->buf->ever_written =
                        (GLboolean)mglRenderGLBoolean(1);
                    if (xfbTempBytes &&
                        mglXfbCPUShadowFits(
                            slot->buf->data.buffer_data ? 1 : 0,
                            slot->buf->size, bufferDstOffset[b], copyBytes)) {
                        std::memcpy(
                            (uint8_t *)slot->buf->data.buffer_data +
                                bufferDstOffset[b],
                            xfbTempBytes + bufferPhysBase[b],
                            (size_t)copyBytes);
                        mglRenderMarkBufferCPUWrite(
                            slot->buf, (int64_t)bufferDstOffset[b],
                            (int64_t)copyBytes);
                    }
                    uint8_t *liveBase =
                        (uint8_t *)ops->buffer_contents(bufferDstMTL[b]);
                    if (xfbTempBytes && liveBase) {
                        MGLRenderBufferInfo liveInfo = {0};
                        if (mglRenderGetBufferInfo(bufferDstMTL[b],
                                                   &liveInfo) == 0 &&
                            bufferDstOffset[b] + copyBytes <= liveInfo.length) {
                            std::memcpy(liveBase + bufferDstOffset[b],
                                        xfbTempBytes + bufferPhysBase[b],
                                        (size_t)copyBytes);
                        }
                    }
                }
                xfbState->buffer_write_offsets[b] = mglXfbAdvanceWriteOffset(
                    xfbState->buffer_write_offsets[b], copyBytes);
            }
            if (xfbBlit) {
                ops->end_blit(xfbBlit);
            }
        }
        bool queryWrittenSet = false;
        for (uint32_t b = 0u; b < xfbBufferCount; b++) {
            if (meta->buffer_stream[b] != 0u ||
                scatterParams.buffers[b].stride == 0u) {
                continue;
            }
            uint64_t w = mglDrawGsQueryWritten(output_primitive,
                                               scatterParams.buffers[b].stride,
                                               bufferWritten[b]);
            if (!queryWrittenSet || w < queryWritten) {
                queryWritten = w;
                queryWrittenSet = true;
            }
        }
    }
    if (!queryMeta && xfbMetaBuf && ops->buffer_contents(xfbMetaBuf) &&
        hasActiveQuery) {
        queryMeta =
            (const MGLAIRGSXFBMeta *)ops->buffer_contents(xfbMetaBuf);
    }
    if (queryMeta) {
        queryGenerated = mglDrawGsReduceGeneratedPrimitives(
            gs_output_mode, (uint32_t)workItemCount, maxVertices,
            xfbActive ? (const uint32_t *)ops->buffer_contents(counts) : NULL,
            queryMeta);
    }

    if (ops->gpu_capture_stop && std::getenv("MGL_GPU_CAPTURE")) {
        ops->flush_command_buffer(ops->renderer, 1);
        ops->gpu_capture_stop(ops->renderer);
        gs_log(ops, "MGL GPU capture stopped");
    }

    ops->record_queries(ctx, queryGenerated, queryWritten,
                        xfbActive ? 1 : 0, queryMeta, gsStreamCount,
                        bufferWritten, bufferStride, workItemCount);
    ops->set_expansion(ops->renderer, NULL, 0, 0);
    ctx->active_state->dirty_bits = kMglGsRasterSuccessDirty;
    return 1;
}
