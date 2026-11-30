/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

#include "mgl_draw_tess.h"

#include "glcorearb.h"
#include "glm_limits.h"
#include "mgl_draw_encode.h"
#include "mgl_program_resource.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_draw.h"
#include "mgl_render_api_query.h"
#include "mgl_render_api_lifecycle.h"
#include "mgl_renderer_backend.h"
#include "mgl_shader_abi.h"
#include "mgl_shader_resource.h"
#include "mgl_buffer_slots.h"
#include "mgl_env_flag.h"
#include "mgl_env_flags.h"

#include <cstdint>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <CoreFoundation/CoreFoundation.h>
#include "mgl_program_backend.h"
#include "mgl_buffer_backend.h"

extern "C" Program *mglResolveProgramForStageFromState(GLMContext ctx, int stage);

#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

extern "C" MGLTessDrawClass mglTessClassifyDraw(GLMContext ctx, GLenum mode,
                                                GLsizei count,
                                                GLsizei instanceCount,
                                                Program *tcs, Program *tes,
                                                const char *label)
{
    if (mode != GL_PATCHES) {
        return MGL_TESS_DRAW_NOT_APPLICABLE;
    }
    if (!ctx || count <= 0) {
        return MGL_TESS_DRAW_NOOP_HANDLED;
    }
    if (tcs && !tcs->shader_slots[_TESS_CONTROL_SHADER]) {
        tcs = NULL;
    }
    if (tes && !tes->shader_slots[_TESS_EVALUATION_SHADER]) {
        tes = NULL;
    }
    if (!tcs && !tes) {
        return MGL_TESS_DRAW_NOT_APPLICABLE;
    }
    if (tcs && !tes) {
        /* A separable TCS-only program is valid while it is being exercised
         * by shader-execution CTS cases.  There is no patch draw to execute
         * until a TES is paired with it; leave the draw as a handled no-op so
         * the following buffer readback does not observe a stale GL error. */
        return MGL_TESS_DRAW_NOOP_HANDLED;
    }
    if (instanceCount <= 0) {
        return MGL_TESS_DRAW_NOOP_HANDLED;
    }
    if (!ctx->active_state) {
        return MGL_TESS_DRAW_NOOP_HANDLED;
    }
    const GLuint patchVertices =
        MAX(1u, (GLuint)ctx->active_state->var.patch_vertices);
    const GLuint patchCount = (GLuint)count / patchVertices;
    if (patchCount == 0u) {
        return MGL_TESS_DRAW_NOOP_HANDLED;
    }
    return MGL_TESS_DRAW_ACTIVE;
}

extern "C" void mglTessFillDrawContract(MGLAIRTessDrawContract *contract,
                                        GLMContext ctx, Program *tcs,
                                        Program *tes, Program *vs, GLint first,
                                        GLsizei count, GLenum indexType,
                                        const void *indices, GLint baseVertex,
                                        GLsizei instanceCount,
                                        GLuint baseInstance)
{
    if (!contract) {
        return;
    }
    memset(contract, 0, sizeof(*contract));
    if (!ctx || !ctx->active_state) {
        return;
    }
    if (tcs && !tcs->shader_slots[_TESS_CONTROL_SHADER]) {
        tcs = NULL;
    }
    if (tes && !tes->shader_slots[_TESS_EVALUATION_SHADER]) {
        tes = NULL;
    }

    const GLuint patchVertices =
        MAX(1u, (GLuint)ctx->active_state->var.patch_vertices);
    const GLuint patchCount = (GLuint)count / patchVertices;

    contract->patch_vertices = patchVertices;
    contract->vertex_count = (uint32_t)count;
    contract->patch_count = patchCount;
    contract->instance_count =
        instanceCount > 0 ? (uint32_t)instanceCount : 1u;
    contract->base_instance = baseInstance;
    contract->first = first;
    contract->index_type = indexType;
    contract->index_source = (uint64_t)(uintptr_t)indices;
    contract->index_count = indexType != 0u ? (uint64_t)count : 0u;
    contract->base_vertex = baseVertex;
    /* PRIMITIVE_RESTART_FOR_PATCHES_SUPPORTED is FALSE: restart is treated as
     * disabled for PATCHES (GL 4.6 §10.3.6). */
    contract->primitive_restart = 0u;
    contract->restart_index = 0u;
    contract->tess_factor_bytes_per_patch = MGL_AIR_TESS_FACTOR_RECORD_BYTES;
    contract->tess_gen_mode =
        tes ? (uint32_t)tes->tess_gen_mode : (uint32_t)GL_TRIANGLES;
    contract->point_mode = tes ? (uint32_t)tes->tess_gen_point_mode : 0u;
    contract->tcs_out_vertices =
        tcs && tcs->tess_control_output_vertices > 0u
            ? tcs->tess_control_output_vertices
            : patchVertices;
    contract->per_vertex_out_stride =
        vs ? mglAIRPerVertexStrideForResources(
                 &vs->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES])
           : MGL_AIR_PER_VERTEX_STRIDE;
    /* Per-patch record stride of the TCS patch-out buffer.  The buffer is
     * written by the TCS at the span of its patch-qualified stage outputs
     * (stageRecordStride in codegen counts every location a member spans), so
     * the consumers of this field -- the TES-vertex render path and the
     * native post-tessellation encode -- must use that same span.  A
     * hardcoded 16 mis-addressed every patch but the first as soon as a patch
     * varying spanned more than one location.  Without a TCS there are no
     * patch inputs at all and the 16-byte minimum record stands. */
    contract->patch_out_stride = mglTessNativePatchOutStride(
        tcs != NULL,
        tcs ? mglAIRPatchVaryingStride(
                  &tcs->shader_resources_list[_TESS_CONTROL_SHADER]
                                             [_STAGE_OUTPUT_RES])
            : 0u);
}

extern "C" bool mglTessNativeInterfaceSupported(Program *tcs, Program *tes)
{
    if (!tes) {
        return false;
    }
    const MGLShaderVariantKey mainKey =
        mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u);
    const struct MGLShaderModuleBackend *tesMod =
        mglProgramModuleView(tes, _TESS_EVALUATION_SHADER);
    const struct MGLShaderModuleBackend *tcsMod =
        tcs ? mglProgramModuleView(tcs, _TESS_CONTROL_SHADER) : NULL;
    return mglRenderNativeTESInterfaceSupported(
               mglRenderEnsureStageVariantFunction(
                   tes, _TESS_EVALUATION_SHADER, mainKey, NULL, 0u),
               mglShaderModuleHasVariant(tesMod, mainKey),
               (uint32_t)tes->tess_gen_point_mode,
               (uint32_t)tes->transform_feedback_varying_count,
               (uint32_t)tes->tess_gen_mode,
               tcs ? mglRenderEnsureStageVariantFunction(
                         tcs, _TESS_CONTROL_SHADER, mainKey, NULL, 0u)
                   : NULL,
               tcsMod ? mglShaderModuleHasVariant(tcsMod, mainKey) : 0,
               tcs ? (uint32_t)tcs->tess_control_output_vertices : 0u) != 0;
}

extern "C" bool mglTessNativeBlockedByGeometry(Program *gs)
{
    return gs && (gs->attached_shader_mask & GEOMETRY_SHADER_MASK_BIT) &&
           gs->shader_slots[_GEOMETRY_SHADER];
}

/* Image/buffer stores from a long-running render vertex function were observed
 * to stop partway without a command buffer error; the compute expansion
 * completes them. */
static bool mglTessEvalHasStorageWrites(const Program *tes)
{
    const MGLShaderResourceList *res =
        tes->shader_resources_list[_TESS_EVALUATION_SHADER];
    return res[_STORAGE_IMAGE_RES].count || res[_STORAGE_BUFFER_RES].count ||
           res[_ATOMIC_COUNTER_RES].count;
}

static int mglTessEvalUsesRenderVertex(const Program *tes)
{
    return tes && tes->tess_eval_render_vertex &&
                   !mglTessEvalHasStorageWrites(tes)
               ? 1
               : 0;
}

extern "C" bool mglTessPlanDrawPath(GLMContext ctx, GLenum mode, GLsizei count,
                                    GLsizei instanceCount, Program *tcs,
                                    Program *tes, Program *gs, GLenum indexType,
                                    const char *label, MGLTessDrawPathPlan *out)
{
    if (!out) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->classify =
        mglTessClassifyDraw(ctx, mode, count, instanceCount, tcs, tes, label);
    if (out->classify != MGL_TESS_DRAW_ACTIVE) {
        return true;
    }
    if (tcs && !tcs->shader_slots[_TESS_CONTROL_SHADER]) {
        tcs = NULL;
    }
    if (tes && !tes->shader_slots[_TESS_EVALUATION_SHADER]) {
        tes = NULL;
    }
    out->has_tcs = tcs ? 1u : 0u;
    out->has_tes = tes ? 1u : 0u;
    out->air_tes =
        tes && mglShaderModuleHasVariant(
                   mglProgramModuleView(tes, _TESS_EVALUATION_SHADER),
                   mglShaderVariantKeyMake(MGL_VARIANT_MAIN, 0u))
            ? 1u
            : 0u;
    out->indexed = indexType != 0u ? 1u : 0u;
    out->native_ok =
        (mglTessNativeInterfaceSupported(tcs, tes) &&
         !mglTessNativeBlockedByGeometry(gs))
            ? 1u
            : 0u;
    if (out->native_ok || out->air_tes) {
        if (out->indexed && out->has_tcs) {
            out->capture = MGL_TESS_CAPTURE_INDEXED_COMPACT;
        } else if (out->indexed) {
            out->capture = MGL_TESS_CAPTURE_INDEXED_GATHER;
        } else {
            out->capture = MGL_TESS_CAPTURE_ARRAY;
        }
    }
    out->need_default_factors =
        !out->has_tcs && (out->native_ok || out->air_tes) ? 1u : 0u;
    out->need_tcs = out->has_tcs;
    if (out->native_ok) {
        out->exec = MGL_TESS_EXEC_NATIVE;
    } else if (out->air_tes) {
        /* The tess_eval_render_vertex / tess_eval_compute split is decided at
         * link time (program.c).  isolines / point_mode with no XFB and no GS
         * compile the TES as a render vertex function; the default-on
         * MGL_TES_VERTEX_RENDER flag gates that path for risk containment and
         * A/B comparison. */
        const int rasterizer_discard =
            ctx && ctx->active_state && ctx->active_state->caps.rasterizer_discard
                ? 1
                : 0;
        const int needs_partner_cull =
            tes && tes->tess_cull_distance_count > 0u &&
                    mglTessGenModeIsIsolines((uint32_t)tes->tess_gen_mode) &&
                    !tes->tess_gen_point_mode
                ? 1
                : 0;
        out->exec = (MGLTessExecKind)mglTessSelectAirExec(
            mglTessEvalUsesRenderVertex(tes),
            tes && tes->tess_eval_compute ? 1 : 0, out->indexed ? 1 : 0,
            mgl_env_flag_enabled_default_on("MGL_TES_VERTEX_RENDER") ? 1 : 0,
            rasterizer_discard, needs_partner_cull,
            mglTessNativeBlockedByGeometry(gs) ? 1 : 0);
    }
    return true;
}

extern "C" void mglTessApplyGatherToContract(MGLAIRTessDrawContract *contract,
                                             uint32_t gather_count,
                                             uint32_t gather_primitives)
{
    if (!contract) {
        return;
    }
    contract->patch_count = gather_primitives;
    contract->vertex_count = gather_count;
}

extern "C" void mglTessEncodeNativePatches(const MGLTessNativeEncodeState *state)
{
    if (!state || !state->encoder_owner || !state->tcs_output_buffer ||
        !state->native_factors || state->patch_count == 0u ||
        state->instance_count == 0u) {
        return;
    }
    uint32_t tcsOut = state->tcs_out_vertices;
    if (tcsOut == 0u) {
        tcsOut = state->patch_vertices;
    }
    const uint64_t instanceStrideBytes =
        state->tess_instance_records * state->tcs_output_stride;
    const uint64_t nativeFactorStride =
        state->tess_gen_mode == GL_QUADS
            ? (uint64_t)MGL_AIR_TESS_FACTOR_RECORD_BYTES
            : (uint64_t)MGL_AIR_TESS_FACTOR_TRI_HALF_BYTES;
    /* The pipeline uses the PerPatch step function, for which Metal requires
     * a zero instance stride. */
    (void)mglRenderSetTessellationFactorBufferForOwner(
        reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), state->native_factors, 0u, 0u);

    for (uint32_t i = 0u; i < state->instance_count; i++) {
        const uint64_t instanceOffset =
            state->tess_vertex_capture_offset +
            (uint64_t)i * instanceStrideBytes;
        (void)mglRenderSetRenderBufferForOwner(
            reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), state->tcs_output_buffer, instanceOffset,
            MGL_RENDER_BINDING_STAGE_VERTEX, 0u);
        (void)mglRenderSetRenderBufferForOwner(
            reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), state->tcs_output_buffer, instanceOffset,
            MGL_RENDER_BINDING_STAGE_VERTEX, 30u);
        GLuint patchInfo[2] = {state->patch_vertices, tcsOut};
        (void)mglRenderSetRenderBytesForOwner(
            reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), patchInfo, sizeof(patchInfo),
            MGL_RENDER_BINDING_STAGE_VERTEX, 28u);
        const uint32_t perPatchNative =
            (state->tcs_patch_out_buffer != NULL) ? 1u : 0u;
        if (state->tess_indexed_draw) {
            MGLRenderDrawPlan plan = {};
            plan.kind = MGL_RENDER_DRAW_INDEXED_PATCHES;
            plan.primitive_type = (uint32_t)MGL_DRAW_PRIMITIVE_TRIANGLE;
            plan.control_point_count = tcsOut;
            plan.patch_start = 0u;
            plan.patch_count = state->patch_count;
            plan.control_point_index_buffer =
                state->control_point_index_buffer;
            plan.instance_count = 1u;
            plan.base_instance =
                (uint64_t)state->base_instance + (uint64_t)i;
            (void)mglRenderEncodeDrawForRenderEncoderOwner(
                reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), &plan, NULL, 0);
            continue;
        }
        const uint64_t cpcStride =
            (uint64_t)tcsOut * state->tcs_output_stride;
        for (uint32_t p = 0u; p < state->patch_count; p++) {
            const uint64_t patchOffset =
                instanceOffset + (uint64_t)p * cpcStride;
            (void)mglRenderSetRenderBufferForOwner(
                reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), state->tcs_output_buffer, patchOffset,
                MGL_RENDER_BINDING_STAGE_VERTEX, 0u);
            GLuint patchInfoWords[3] = {state->patch_vertices, tcsOut, p};
            (void)mglRenderSetRenderBytesForOwner(
                reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), patchInfoWords, sizeof(patchInfoWords),
                MGL_RENDER_BINDING_STAGE_VERTEX, 28u);
            if (perPatchNative) {
                (void)mglRenderSetRenderBufferForOwner(
                    reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), state->tcs_patch_out_buffer,
                    (uint64_t)p * (uint64_t)state->patch_out_stride,
                    MGL_RENDER_BINDING_STAGE_VERTEX, 27u);
                (void)mglRenderSetTessellationFactorBufferForOwner(
                    reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), state->native_factors,
                    (uint64_t)p * nativeFactorStride, 0u);
                MGLRenderDrawPlan plan = {};
                plan.kind = MGL_RENDER_DRAW_PATCHES;
                plan.primitive_type = (uint32_t)MGL_DRAW_PRIMITIVE_TRIANGLE;
                plan.control_point_count = tcsOut;
                plan.patch_start = 0u;
                plan.patch_count = 1u;
                plan.instance_count = 1u;
                plan.base_instance =
                    (uint64_t)state->base_instance + (uint64_t)i;
                (void)mglRenderEncodeDrawForRenderEncoderOwner(
                    reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), &plan, NULL, 0);
            } else {
                MGLRenderDrawPlan plan = {};
                plan.kind = MGL_RENDER_DRAW_PATCHES;
                plan.primitive_type = (uint32_t)MGL_DRAW_PRIMITIVE_TRIANGLE;
                plan.control_point_count = tcsOut;
                plan.patch_start = p;
                plan.patch_count = 1u;
                plan.instance_count = 1u;
                plan.base_instance =
                    (uint64_t)state->base_instance + (uint64_t)i;
                (void)mglRenderEncodeDrawForRenderEncoderOwner(
                    reinterpret_cast<MGLRenderEncoderOwner*>(state->encoder_owner), &plan, NULL, 0);
            }
        }
    }
}

static bool mglTessPlanAppendBuffer(MGLRenderComputeExecutionPlan *plan,
                                    void *buffer, uint64_t offset,
                                    uint32_t index)
{
    if (!plan || !buffer) {
        return false;
    }
    if (plan->binding_op_count >= MGL_RENDER_COMPUTE_EXECUTION_MAX_OPS) {
        return false;
    }
    plan->binding_ops[plan->binding_op_count++] = {
        .kind = 0u,
        .index = index,
        .offset = offset,
        .buffer = buffer,
        .bytes = NULL,
        .length = 0u,
    };
    return true;
}

extern "C" bool mglTessComputeTCSCoreLayout(
    Program *tcs, const MGLAIRTessDrawContract *contract,
    MGLTessTCSCoreLayout *out)
{
    if (!tcs || !contract || !out) {
        return false;
    }
    const uint32_t patchVertices = MAX(1u, contract->patch_vertices);
    /* AUDIT-054: one patch-count for output/patch/factor sizes. Prefer the
     * contract's patch_count (draw/gather), fall back to vertex_count/pv. */
    uint32_t patchCount = contract->patch_count;
    if (patchCount == 0u) {
        patchCount = contract->vertex_count / patchVertices;
    }
    if (patchCount == 0u) {
        patchCount = 1u;
    }
    const uint32_t instanceCount = MAX(1u, contract->instance_count);
    if (patchCount > UINT32_MAX / instanceCount) {
        return false;
    }
    uint32_t tcsOutVertices = tcs->tess_control_output_vertices;
    if (tcsOutVertices == 0u) {
        tcsOutVertices = patchVertices;
    }
    uint32_t outputStride = mglAIRPerVertexStrideForResources(
        &tcs->shader_resources_list[_TESS_CONTROL_SHADER][_STAGE_OUTPUT_RES]);
    uint32_t patchStride = mglAIRPatchVaryingStride(
        &tcs->shader_resources_list[_TESS_CONTROL_SHADER][_STAGE_OUTPUT_RES]);
    if (outputStride == 0u || patchStride == 0u) {
        return false;
    }
    if ((uint64_t)patchCount > UINT64_MAX / tcsOutVertices ||
        (uint64_t)patchCount * tcsOutVertices > UINT64_MAX / outputStride ||
        (uint64_t)patchCount > UINT64_MAX / patchStride ||
        (uint64_t)patchCount > UINT64_MAX / MGL_AIR_TESS_FACTOR_RECORD_BYTES) {
        return false;
    }
    const uint64_t per_inst_output =
        (uint64_t)patchCount * tcsOutVertices * outputStride;
    const uint64_t per_inst_patch = (uint64_t)patchCount * patchStride;
    const uint64_t per_inst_factor =
        (uint64_t)patchCount * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
    /* AUDIT-050: multi-instance TCS must size stores by instance_count. */
    if (per_inst_output > UINT64_MAX / instanceCount ||
        per_inst_patch > UINT64_MAX / instanceCount ||
        per_inst_factor > UINT64_MAX / instanceCount) {
        return false;
    }
    *out = {};
    out->patch_vertices = patchVertices;
    out->patch_count = patchCount;
    out->instance_count = instanceCount;
    out->tcs_out_vertices = tcsOutVertices;
    out->output_stride = outputStride;
    out->patch_stride = patchStride;
    out->output_bytes = per_inst_output * instanceCount;
    out->patch_out_bytes = per_inst_patch * instanceCount;
    out->factor_bytes = per_inst_factor * instanceCount;
    return true;
}

extern "C" bool mglTessAppendTCSCoreBindings(
    MGLRenderComputeExecutionPlan *plan, void *output, void *patch_out,
    void *indirect, void *factors, void *stage_in, uint64_t stage_in_offset,
    const MGLTessTCSCoreLayout *layout)
{
    if (!plan || !output || !patch_out || !indirect || !factors || !stage_in ||
        !layout) {
        return false;
    }
    if (!mglTessPlanAppendBuffer(plan, output, 0u,
                                 MGL_AIR_TESS_SLOT_TCS_OUTPUT) ||
        !mglTessPlanAppendBuffer(plan, patch_out, 0u,
                                 MGL_AIR_TESS_SLOT_PATCH_OUT) ||
        !mglTessPlanAppendBuffer(plan, indirect, 0u,
                                 MGL_AIR_TESS_SLOT_INDIRECT) ||
        !mglTessPlanAppendBuffer(plan, factors, 0u,
                                 MGL_AIR_TESS_SLOT_TESS_FACTOR) ||
        !mglTessPlanAppendBuffer(plan, stage_in, stage_in_offset,
                                 MGL_AIR_TESS_SLOT_TCS_STAGE_IN)) {
        return false;
    }
    MGLRenderComputePlan dispatch = {};
    dispatch.dispatch_kind = MGL_RENDER_COMPUTE_DISPATCH_DIRECT;
    dispatch.groups_x = layout->patch_count;
    dispatch.groups_y = layout->instance_count;
    dispatch.groups_z = 1u;
    dispatch.local_x = layout->tcs_out_vertices;
    dispatch.local_y = 1u;
    dispatch.local_z = 1u;
    return mglRenderAppendComputeDispatchToPlan(plan, &dispatch, NULL, 0) == 0;
}

extern "C" uint32_t mglTessEvalItemsPerPatch(Program *tes,
                                             const void *factor_record)
{
    return mglRenderTessEvalItemsPerPatch(
        factor_record,
        (uint32_t)(tes ? tes->tess_gen_mode : GL_TRIANGLES),
        (uint32_t)(tes ? tes->tess_gen_spacing : 0),
        (uint32_t)(tes ? tes->tess_gen_point_mode : 0));
}

extern "C" uint64_t mglTessEvalItemsPerInstance(Program *tes,
                                                const void *factor_bytes,
                                                uint32_t patch_count)
{
    if (!factor_bytes || patch_count == 0u) {
        return 0u;
    }
    uint64_t total = 0u;
    const uint8_t *base = (const uint8_t *)factor_bytes;
    for (uint32_t p = 0u; p < patch_count; p++) {
        total += mglTessEvalItemsPerPatch(
            tes, base + (uint64_t)p * MGL_AIR_TESS_FACTOR_RECORD_BYTES);
    }
    return total;
}

extern "C" bool mglTessPlanEvalCompute(Program *tes, const void *factor_bytes,
                                       uint64_t factor_byte_count,
                                       uint32_t patch_count,
                                       uint32_t instance_count,
                                       MGLTessEvalComputePlan *out)
{
    if (!out || !tes || !factor_bytes || patch_count == 0u ||
        instance_count == 0u) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    uint64_t need = 0u;
    if (__builtin_mul_overflow((uint64_t)patch_count,
                               (uint64_t)instance_count, &need) ||
        __builtin_mul_overflow(need,
                               (uint64_t)MGL_AIR_TESS_FACTOR_RECORD_BYTES,
                               &need) ||
        factor_byte_count < need) {
        return false;
    }
    uint64_t items = 0u;
    uint64_t total_items = 0u;
    const uint8_t *factors = (const uint8_t *)factor_bytes;
    for (uint32_t inst = 0u; inst < instance_count; ++inst) {
        const uint64_t inst_items = mglTessEvalItemsPerInstance(
            tes, factors + (uint64_t)inst * patch_count *
                           MGL_AIR_TESS_FACTOR_RECORD_BYTES,
            patch_count);
        if (inst_items > items) {
            items = inst_items;
        }
        total_items += inst_items;
    }
    if (items == 0u) {
        out->empty = 1u;
        out->instance_count = instance_count;
        return true;
    }
    if (items > 0xffffffffull) {
        return false;
    }
    uint32_t stride = mglAIRPerVertexStrideForResources(
        &tes->shader_resources_list[_TESS_EVALUATION_SHADER]
                                   [_STAGE_OUTPUT_RES]);
    if (stride < MGL_AIR_PER_VERTEX_STRIDE) {
        stride = MGL_AIR_PER_VERTEX_STRIDE;
    }
    uint64_t instance_bytes = 0u;
    uint64_t out_size = 0u;
    if (__builtin_mul_overflow(items, (uint64_t)stride, &instance_bytes) ||
        __builtin_mul_overflow(instance_bytes, (uint64_t)instance_count,
                               &out_size)) {
        return false;
    }
    out->items_per_instance = (uint32_t)items;
    out->instance_count = instance_count;
    out->out_stride = stride;
    out->instance_bytes = instance_bytes;
    out->out_size = out_size;
    out->total_items = total_items;
    return true;
}

extern "C" int mglTessEvalInputsReady(int has_gl_in, int has_factors)
{
    return has_gl_in && has_factors ? 1 : 0;
}

extern "C" uint32_t mglTessPlanEvalXFBSlot(int xfb_active, int size_ok)
{
    if (xfb_active) {
        return size_ok ? MGL_TESS_EVAL_XFB_CAPTURE : MGL_TESS_EVAL_XFB_SKIP;
    }
    return MGL_TESS_EVAL_XFB_DUMMY;
}

extern "C" int mglTessEvalXFBDestReady(int has_metal, int has_buf,
                                       int dest_valid)
{
    return has_metal && has_buf && dest_valid ? 1 : 0;
}

extern "C" int mglTessKeepNativeTESOnly(int native_ok, int has_tcs,
                                        int has_capture, int has_factors)
{
    if (!native_ok) {
        return 0;
    }
    if (has_tcs) {
        return 1;
    }
    return has_capture && has_factors ? 1 : 0;
}

extern "C" int mglTessPassthroughFailIsXFBSuccess(int xfb_active)
{
    return xfb_active ? 1 : 0;
}

extern "C" int mglXfbShouldAdvanceWriteOffset(int xfb_active, uint64_t written)
{
    return xfb_active && written > 0u ? 1 : 0;
}

extern "C" uint64_t mglTessPassthroughInstanceOffset(uint32_t instance,
                                                     uint32_t items,
                                                     uint32_t stride)
{
    return (uint64_t)instance * (uint64_t)items * (uint64_t)stride;
}

extern "C" bool mglTessEvalOwnsXFB(GLMContext ctx, Program *gs)
{
    if (!ctx || !ctx->active_state) {
        return false;
    }
    if (mglTessNativeBlockedByGeometry(gs)) {
        return false;
    }
    TransformFeedback *xfb = ctx->active_state->transform_feedback;
    return xfb && xfb->active && !xfb->paused;
}

extern "C" bool mglTessFillEvalPatchItemBases(Program *tes,
                                              const void *factor_bytes,
                                              uint32_t patch_count,
                                              uint32_t *bases_out)
{
    if (!factor_bytes || !bases_out || patch_count == 0u) {
        return false;
    }
    uint32_t base = 0u;
    const uint8_t *bytes = (const uint8_t *)factor_bytes;
    for (uint32_t p = 0u; p < patch_count; p++) {
        bases_out[p] = base;
        const uint32_t items = mglTessEvalItemsPerPatch(
            tes, bytes + (uint64_t)p * MGL_AIR_TESS_FACTOR_RECORD_BYTES);
        if (base > UINT32_MAX - items) {
            return false;
        }
        base += items;
    }
    bases_out[patch_count] = base;
    return true;
}

extern "C" uint32_t mglTessBuildEvalVertexPatches(
    Program *tes, const void *factor_bytes, uint32_t patch_count,
    MGLTessEvalVertexPatch *patches_out, uint32_t *contract_words)
{
    if (!factor_bytes || !patches_out || patch_count == 0u) {
        return 0u;
    }
    uint32_t base = 0u;
    uint32_t live = 0u;
    const uint8_t *bytes = (const uint8_t *)factor_bytes;
    for (uint32_t p = 0u; p < patch_count; p++) {
        const uint32_t items = mglTessEvalItemsPerPatch(
            tes, bytes + (uint64_t)p * MGL_AIR_TESS_FACTOR_RECORD_BYTES);
        if (items != 0u) {
            patches_out[live].items = items;
            patches_out[live].base = base;
            if (contract_words) {
                contract_words[live * 4u + 0u] = p;
                /* word 1 (vertices_per_patch) is filled by the caller, which
                 * owns glInVertices; word 2 is the patch item count; word 3
                 * is the patch's record base (= the draw's vertexStart),
                 * needed by the TES-vertex isolines cull-distance partner
                 * rule (see mgl_air_backend.cpp cull block). */
                contract_words[live * 4u + 2u] = items;
                contract_words[live * 4u + 3u] = base;
            }
            live++;
        }
        if (base > UINT32_MAX - items) {
            return 0u;
        }
        base += items;
    }
    return live;
}

extern "C" uint32_t mglTessVerticesPerPrimitive(const Program *tes)
{
    if (!tes) {
        return 3u;
    }
    if (tes->tess_gen_point_mode) {
        return 1u;
    }
    if (tes->tess_gen_mode == GL_ISOLINES) {
        return 2u;
    }
    return 3u;
}

extern "C" uint64_t mglTessPrimitivesFromItems(const Program *tes,
                                               uint64_t items)
{
    const uint32_t vpp = mglTessVerticesPerPrimitive(tes);
    return vpp ? items / vpp : 0u;
}

extern "C" uint64_t mglTessGeneratedPrimitiveCount(Program *tes,
                                                   const void *factor_bytes,
                                                   uint32_t patch_count,
                                                   uint32_t instance_count)
{
    if (!tes || !factor_bytes || patch_count == 0u || instance_count == 0u) {
        return 0u;
    }
    const uint64_t items =
        mglTessEvalItemsPerInstance(tes, factor_bytes, patch_count);
    const uint64_t prims = mglTessPrimitivesFromItems(tes, items);
    if (instance_count && prims > UINT64_MAX / instance_count) {
        return UINT64_MAX;
    }
    return prims * (uint64_t)instance_count;
}

extern "C" GLenum mglTessRasterGLMode(const Program *tes)
{
    if (!tes) {
        return GL_TRIANGLES;
    }
    if (tes->tess_gen_point_mode) {
        return GL_POINTS;
    }
    if (tes->tess_gen_mode == GL_ISOLINES) {
        return GL_LINES;
    }
    return GL_TRIANGLES;
}

extern "C" uint32_t mglTessRasterPrimitiveType(const Program *tes)
{
    const GLenum mode = mglTessRasterGLMode(tes);
    if (mode == GL_POINTS) {
        return MGL_TESS_PRIMITIVE_POINT;
    }
    if (mode == GL_LINES) {
        return MGL_TESS_PRIMITIVE_LINE;
    }
    return MGL_TESS_PRIMITIVE_TRIANGLE;
}

extern "C" void mglTessPlanRasterQuery(const Program *tes,
                                       uint64_t instance_count,
                                       uint64_t items_per_instance,
                                       int xfb_active,
                                       uint64_t xfb_written_bytes,
                                       uint32_t xfb_compact_stride,
                                       MGLTessRasterQueryPlan *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    const uint64_t prims_per =
        mglTessPrimitivesFromItems(tes, items_per_instance);
    uint64_t prims = prims_per;
    if (instance_count && prims_per > UINT64_MAX / instance_count) {
        prims = UINT64_MAX;
    } else {
        prims = prims_per * instance_count;
    }
    uint64_t written = prims;
    if (xfb_active) {
        const uint64_t vpp = mglTessVerticesPerPrimitive(tes);
        const uint64_t stride =
            xfb_compact_stride > 0u ? (uint64_t)xfb_compact_stride : 1u;
        const uint64_t denom = stride * (vpp ? vpp : 1u);
        const uint64_t xfb_prims = denom ? xfb_written_bytes / denom : 0u;
        if (xfb_prims < written) {
            written = xfb_prims;
        }
    }
    out->prims = prims;
    out->written = written;
}

extern "C" int mglTessSelectAirExec(int tes_vertex, int tes_compute, int indexed,
                                    int vertex_gate_on, int rasterizer_discard,
                                    int needs_partner_cull, int has_gs)
{
    /* TES-vertex only sees its own gl_CullDistance. Isolines need both
     * endpoints (partner = vertexId^1) before discarding a segment, so
     * force the compute expansion + passthrough VS that already implements
     * that rule. point_mode keeps TES-vertex (per-vertex own < 0) unless a
     * following GS needs the compute→record handoff (SSO GS is a separate
     * PO, so link-time tess_eval_render_vertex stays set). */
    if (!has_gs && tes_vertex && vertex_gate_on && !indexed &&
        !needs_partner_cull && !(rasterizer_discard && tes_compute)) {
        return MGL_TESS_EXEC_TES_VERTEX;
    }
    if (tes_compute) {
        return MGL_TESS_EXEC_TES_COMPUTE;
    }
    return MGL_TESS_EXEC_UNSUPPORTED;
}

extern "C" int mglTessPlanEvalAfterCompute(int has_gs, int rasterizer_discard,
                                           uint32_t items_per_instance,
                                           uint32_t instance_count,
                                           MGLTessEvalAfterComputePlan *out)
{
    if (!out) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (has_gs) {
        const uint64_t n =
            (uint64_t)items_per_instance * (uint64_t)instance_count;
        out->action = MGL_TESS_AFTER_COMPUTE_GS;
        if (n == 0u || n > (uint64_t)INT32_MAX) {
            out->gs_empty = 1u;
            return 1;
        }
        out->gs_vertex_count = (uint32_t)n;
        return 1;
    }
    if (rasterizer_discard) {
        out->action = MGL_TESS_AFTER_COMPUTE_DISCARD;
        return 1;
    }
    out->action = MGL_TESS_AFTER_COMPUTE_PASSTHROUGH;
    return 1;
}

extern "C" int mglTessPassthroughRasterReady(int state_ready, int has_encoder,
                                             int raster_empty)
{
    return state_ready && has_encoder == 1 && !raster_empty ? 1 : 0;
}

extern "C" int mglTessNativePipelineReady(int state_ready, int has_encoder)
{
    return state_ready && has_encoder == 1 ? 1 : 0;
}

extern "C" int mglTessNativeShouldDraw(int raster_empty, int fully_culled)
{
    return !raster_empty && !fully_culled ? 1 : 0;
}

extern "C" uint32_t mglTessNativeRasterDrawMode(void)
{
    /* Native Metal tessellator path is triangles-only (isolines / point_mode
     * take the AIR compute TES route). */
    return GL_TRIANGLES;
}

extern "C" int mglTessTextureBindIsStorage(uint32_t kind)
{
    return kind == MGL_TESS_BIND_STORAGE_IMAGE ? 1 : 0;
}

extern "C" int mglTessTextureBindNeedsSampler(uint32_t kind,
                                              uint32_t combined_slot)
{
    return kind == MGL_TESS_BIND_SAMPLED_IMAGE &&
                   combined_slot != UINT32_MAX
               ? 1
               : 0;
}

extern "C" int mglTessPlanNativeVertexDescriptor(
    const Program *tes, uint32_t tcs_output_stride,
    MGLTessNativeVertexPlan *out)
{
    if (!out || tcs_output_stride == 0u) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    out->stride = tcs_output_stride;
    out->attribs[0].index = 0u;
    out->attribs[0].format = mglRenderDoubleVertexAttribFloatFormat(4u);
    out->attribs[0].offset = 0u;
    out->n_attribs = 1u;
    out->attrib_count = 1u;
    const MGLShaderResourceList *inputs =
        tes ? &tes->shader_resources_list[_TESS_EVALUATION_SHADER]
                                        [_STAGE_INPUT_RES]
            : NULL;
    if (!inputs || !inputs->list) {
        return 1;
    }
    for (GLuint i = 0; i < inputs->count; i++) {
        const MGLShaderResource *input = &inputs->list[i];
        if (input->is_per_patch || input->location >= 30u) {
            continue;
        }
        /* One attribute per 16-byte location: a control-point input that is an
         * array or a matrix spans several record slots (one per element or
         * column, see mglAIRResourceLocationSpan), and the post-tessellation
         * function declares the same split through
         * air.patch_control_point_input.  Declaring a single attribute for the
         * aggregate base location made Metal reject the pipeline with
         * "Unsupported attribute type", and even when accepted left the
         * element slots unaddressable. */
        const uint32_t format =
            mglRenderTessControlPointLocationFormat((uint64_t)input->gl_type);
        if (format == 0u) {
            return 0;
        }
        const uint32_t span = mglAIRResourceLocationSpan(input);
        for (uint32_t element = 0u; element < span; element++) {
            const uint32_t attribute =
                (uint32_t)input->location + 1u + element;
            if (attribute >= 32u) {
                break;
            }
            if (out->n_attribs >= 32u) {
                return 0;
            }
            out->attribs[out->n_attribs].index = attribute;
            out->attribs[out->n_attribs].format = format;
            out->attribs[out->n_attribs].offset =
                MGL_AIR_PER_VERTEX_STRIDE +
                ((uint32_t)input->location + element) * 16u;
            out->n_attribs++;
            if (attribute + 1u > out->attrib_count) {
                out->attrib_count = attribute + 1u;
            }
        }
    }
    return 1;
}

extern "C" uint32_t mglTessSeedEvalOutputRecords(
    Program *tes, const void *factor_bytes, uint32_t patch_count,
    uint32_t instance_count, void *records, uint64_t records_bytes,
    uint32_t stride)
{
    if (!tes || !factor_bytes || !records || patch_count == 0u ||
        instance_count == 0u || stride < MGL_AIR_PER_VERTEX_STRIDE) {
        return 0u;
    }
    const uint8_t *factors = (const uint8_t *)factor_bytes;
    uint64_t items = 0u;
    for (uint32_t inst = 0u; inst < instance_count; ++inst) {
        const uint64_t inst_items = mglTessEvalItemsPerInstance(
            tes, factors + (uint64_t)inst * patch_count *
                           MGL_AIR_TESS_FACTOR_RECORD_BYTES,
            patch_count);
        if (inst_items > items) {
            items = inst_items;
        }
    }
    if (items == 0u || items > UINT32_MAX) {
        return 0u;
    }
    uint64_t instance_bytes = 0u;
    uint64_t total_bytes = 0u;
    if (mglRenderCheckedProduct(items, stride, &instance_bytes) != 0 ||
        mglRenderCheckedProduct(instance_bytes, instance_count, &total_bytes) !=
            0 ||
        total_bytes > records_bytes) {
        return 0u;
    }
    uint8_t *base = (uint8_t *)records;
    memset(base, 0, (size_t)total_bytes);
    for (uint32_t inst = 0u; inst < instance_count; ++inst) {
        const uint8_t *inst_factors =
            factors + (uint64_t)inst * patch_count *
                          MGL_AIR_TESS_FACTOR_RECORD_BYTES;
        uint8_t *inst_base = base + (uint64_t)inst * instance_bytes;
        uint64_t item_base = 0u;
        for (uint32_t p = 0u; p < patch_count; p++) {
            const void *record =
                inst_factors + (uint64_t)p * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
            const uint32_t patch_items = mglTessEvalItemsPerPatch(tes, record);
            if (mglRenderSeedTessDomain(
                    record, (uint32_t)tes->tess_gen_mode,
                    (uint32_t)tes->tess_gen_spacing,
                    (uint32_t)tes->tess_gen_point_mode,
                    (uint32_t)tes->tess_gen_vertex_order,
                    inst_base + item_base * stride, patch_items,
                    stride) != patch_items) {
                return 0u;
            }
            item_base += patch_items;
        }
    }
    return (uint32_t)items;
}

extern "C" void mglTessPackXFBFieldFromCarrier(uint32_t gl_type, const void *src,
                                               void *dst, uint32_t field_bytes)
{
    if (!src || !dst || field_bytes == 0u) {
        return;
    }
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    const uint32_t comps = field_bytes / sizeof(uint32_t);
    if (gl_type == GL_INT || gl_type == GL_INT_VEC2 || gl_type == GL_INT_VEC3 ||
        gl_type == GL_INT_VEC4) {
        for (uint32_t c = 0u; c < comps && c < 4u; c++) {
            float f = 0.f;
            memcpy(&f, in + c * 4u, sizeof(f));
            const int32_t iv = (int32_t)f;
            memcpy(out + c * 4u, &iv, sizeof(iv));
        }
        return;
    }
    if (gl_type == GL_UNSIGNED_INT || gl_type == GL_UNSIGNED_INT_VEC2 ||
        gl_type == GL_UNSIGNED_INT_VEC3 || gl_type == GL_UNSIGNED_INT_VEC4) {
        /* uvecN rides a float carrier via bitcast (encodeFloatCarrier);
         * reinterpret the bits.  Casting (uint32_t)f would round values
         * above 2^24 (CTS structure_parameters_program_binary).  Scalar
         * uint still uses UIToFP when the split-lane path is unavailable,
         * so only vector types bitcast here. */
        const int bitcast = (gl_type != GL_UNSIGNED_INT);
        for (uint32_t c = 0u; c < comps && c < 4u; c++) {
            float f = 0.f;
            memcpy(&f, in + c * 4u, sizeof(f));
            uint32_t uv;
            if (bitcast)
                memcpy(&uv, &f, sizeof(uv));
            else
                uv = (uint32_t)f;
            memcpy(out + c * 4u, &uv, sizeof(uv));
        }
        return;
    }
    if (gl_type == GL_DOUBLE || gl_type == GL_DOUBLE_VEC2 ||
        gl_type == GL_DOUBLE_VEC3 || gl_type == GL_DOUBLE_VEC4) {
        const uint32_t dcomps = field_bytes / (uint32_t)sizeof(double);
        for (uint32_t c = 0u; c < dcomps && c < 4u; c++) {
            float f = 0.f;
            memcpy(&f, in + c * 4u, sizeof(f));
            const double dv = (double)f;
            memcpy(out + c * sizeof(double), &dv, sizeof(dv));
        }
        return;
    }
    if (gl_type == GL_FLOAT_MAT2) {
        memcpy(out + 0u, in + 0u, 8u);
        memcpy(out + 8u, in + 16u, 8u);
        return;
    }
    if (gl_type == GL_FLOAT_MAT3) {
        memcpy(out + 0u, in + 0u, 12u);
        memcpy(out + 12u, in + 16u, 12u);
        memcpy(out + 24u, in + 32u, 12u);
        return;
    }
    if (gl_type == GL_FLOAT_MAT4) {
        memcpy(out + 0u, in + 0u, 16u);
        memcpy(out + 16u, in + 16u, 16u);
        memcpy(out + 32u, in + 32u, 16u);
        memcpy(out + 48u, in + 48u, 16u);
        return;
    }
    memcpy(out, in, field_bytes);
}

extern "C" void mglXfbDecodeIntCarriersInBytes(void *bytes, uint64_t nbytes,
                                               uint32_t stride,
                                               const Program *program,
                                               uint32_t buffer_index, int stage)
{
    if (!bytes || !program || stride == 0u || nbytes < stride) {
        return;
    }
    uint8_t *base = (uint8_t *)bytes;
    for (uint64_t off = 0u; off + stride <= nbytes; off += stride) {
        uint8_t *record = base + off;
        for (GLsizei vi = 0; vi < program->transform_feedback_varying_count;
             vi++) {
            const MGLTransformFeedbackVaryingPlan *plan =
                &program->transform_feedback_layout[vi];
            if (plan->buffer_index != buffer_index ||
                plan->component_count == 0u) {
                continue;
            }
            const char *name = program->transform_feedback_varying_names[vi];
            if (!name || !name[0]) {
                continue;
            }
            const MGLShaderResource *out_res =
                mglProgramFindStageOutputForXFBName(
                    const_cast<Program *>(program), stage, name);
            if (!out_res || out_res->gl_type == 0u) {
                continue;
            }
            const uint32_t field_off = plan->component_offset * 4u;
            const uint32_t field_bytes = plan->component_count * 4u;
            if ((uint64_t)field_off + field_bytes > stride) {
                continue;
            }
            mglTessPackXFBFieldFromCarrier(out_res->gl_type,
                                           record + field_off,
                                           record + field_off, field_bytes);
        }
    }
}

extern "C" int mglXfbSeparateAttribs(uint32_t buffer_mode)
{
    return buffer_mode == GL_SEPARATE_ATTRIBS ? 1 : 0;
}

extern "C" int mglTessXFBCopyBackReady(uint64_t written, int has_temp,
                                       int has_dest)
{
    return written > 0u && has_temp && has_dest ? 1 : 0;
}

extern "C" int mglXfbVaryingSlotValid(uint32_t varying)
{
    return varying < MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS ? 1 : 0;
}

extern "C" int mglXfbCPUShadowFits(int has_cpu, int64_t buf_size,
                                   uint64_t dest_offset, uint64_t written)
{
    if (!has_cpu || buf_size <= 0 || written == 0u) {
        return 0;
    }
    if (dest_offset > (uint64_t)buf_size) {
        return 0;
    }
    return dest_offset + written <= (uint64_t)buf_size ? 1 : 0;
}

extern "C" uint64_t mglXfbSessionOffsetOr(uint64_t write_offset,
                                          uint64_t fallback)
{
    return write_offset <= (uint64_t)UINTPTR_MAX ? write_offset : fallback;
}

extern "C" int mglXfbRecordCountFits(uint64_t records)
{
    return records <= (uint64_t)UINTPTR_MAX ? 1 : 0;
}

extern "C" int mglTessStageInAttribInRange(uint32_t attrib)
{
    return attrib < (uint32_t)MAX_ATTRIBS ? 1 : 0;
}

extern "C" int mglTessTCSStageInEmptyOK(uint32_t member_count)
{
    return member_count == 0u ? 1 : 0;
}

extern "C" int mglTessResolveXFBSource(const Program *program, const char *name,
                                       uint32_t *offset_out,
                                       uint32_t *gl_type_out,
                                       uint32_t *bytes_out)
{
    if (!program || !name || !offset_out || !gl_type_out || !bytes_out) {
        return 0;
    }
    if (strcmp(name, "gl_Position") == 0) {
        *offset_out = 0u;
        *gl_type_out = GL_FLOAT_VEC4;
        *bytes_out = 16u;
        return 1;
    }
    if (strcmp(name, "gl_PointSize") == 0) {
        *offset_out = 16u;
        *gl_type_out = GL_FLOAT;
        *bytes_out = 4u;
        return 1;
    }
    const MGLShaderResource *output = mglProgramFindStageOutputForXFBName(
        const_cast<Program *>(program), _TESS_EVALUATION_SHADER, name);
    if (!output) {
        return 0;
    }
    const uint32_t field_bytes =
        (uint32_t)mglRenderTESXFBFieldByteSize((uint64_t)output->gl_type);
    if (field_bytes == 0u) {
        return 0;
    }
    /* Array members and array varyings name one element: each element owns a
     * record slot, so the slot is (base location + element).  Dropping the
     * element made every `Block.member[i]` resolve to element 0, which
     * KHR-GL46.tessellation_shader.tessellation_shader_tessellation.
     * max_in_out_attributes caught by comparing field 1 onwards. */
    GLuint element = 0u;
    GLboolean isElement = GL_FALSE;
    if (!mglTransformFeedbackArrayElement(name, &isElement, &element))
        return 0;
    if (isElement && !output->is_array)
        return 0;
    *offset_out = MGL_AIR_PER_VERTEX_STRIDE +
                  (uint32_t)(output->location + element) * 16u;
    *gl_type_out = (uint32_t)output->gl_type;
    *bytes_out = field_bytes;
    return 1;
}

extern "C" uint32_t mglTessPackXFBInterleaved(const Program *tes, const void *src,
                                              uint32_t src_stride,
                                              uint32_t vertex_count, void *dst,
                                              uint32_t dst_stride)
{
    if (!tes || !src || !dst || src_stride == 0u || dst_stride == 0u) {
        return 0u;
    }
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    for (uint32_t vertex = 0u; vertex < vertex_count; vertex++) {
        uint32_t compact = 0u;
        for (GLsizei varying = 0;
             varying < tes->transform_feedback_varying_count; varying++) {
            const char *name = tes->transform_feedback_varying_names[varying];
            uint32_t record_offset = 0u, gl_type = 0u, field_bytes = 0u;
            if (!mglTessResolveXFBSource(tes, name, &record_offset, &gl_type,
                                         &field_bytes) ||
                compact > dst_stride || field_bytes > dst_stride - compact) {
                continue;
            }
            mglTessPackXFBFieldFromCarrier(
                gl_type, in + (uint64_t)vertex * src_stride + record_offset,
                out + (uint64_t)vertex * dst_stride + compact, field_bytes);
            compact += field_bytes;
        }
    }
    return vertex_count;
}

extern "C" uint32_t mglTessPackXFBSeparate(const Program *tes, const char *name,
                                           const void *src, uint32_t src_stride,
                                           uint32_t vertex_count, void *dst)
{
    uint32_t record_offset = 0u, gl_type = 0u, field_bytes = 0u;
    if (!tes || !name || !src || !dst || src_stride == 0u ||
        !mglTessResolveXFBSource(tes, name, &record_offset, &gl_type,
                                 &field_bytes) ||
        field_bytes == 0u) {
        return 0u;
    }
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    for (uint32_t vertex = 0u; vertex < vertex_count; vertex++) {
        mglTessPackXFBFieldFromCarrier(
            gl_type, in + (uint64_t)vertex * src_stride + record_offset,
            out + (uint64_t)vertex * field_bytes, field_bytes);
    }
    return vertex_count;
}

extern "C" int mglTessPlanXFBDestination(uint32_t items_per_instance,
                                         uint32_t instance_count,
                                         uint32_t compact_stride,
                                         uint32_t vertices_per_primitive,
                                         uint64_t session_offset,
                                         int64_t slot_offset,
                                         uint64_t visible_bytes,
                                         MGLTessXFBDestPlan *out)
{
    if (!out) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (items_per_instance == 0u || instance_count == 0u ||
        compact_stride == 0u || vertices_per_primitive == 0u ||
        slot_offset < 0) {
        return 0;
    }
    uint64_t capture_vertices = 0u;
    uint64_t primitive_bytes = 0u;
    if (__builtin_mul_overflow((uint64_t)items_per_instance,
                               (uint64_t)instance_count, &capture_vertices) ||
        __builtin_mul_overflow((uint64_t)vertices_per_primitive,
                               (uint64_t)compact_stride, &primitive_bytes) ||
        primitive_bytes == 0u) {
        return 0;
    }
    const uint64_t capture_primitives =
        capture_vertices / (uint64_t)vertices_per_primitive;
    if (session_offset > visible_bytes ||
        (uint64_t)slot_offset > UINT64_MAX - session_offset) {
        return 0;
    }
    const uint64_t remaining = visible_bytes - session_offset;
    uint64_t copied_primitives = remaining / primitive_bytes;
    if (copied_primitives > capture_primitives) {
        copied_primitives = capture_primitives;
    }
    uint64_t copied_vertices = 0u;
    uint64_t written_bytes = 0u;
    if (__builtin_mul_overflow(copied_primitives,
                               (uint64_t)vertices_per_primitive,
                               &copied_vertices) ||
        __builtin_mul_overflow(copied_primitives, primitive_bytes,
                               &written_bytes) ||
        copied_vertices > UINT32_MAX || written_bytes > UINT32_MAX) {
        return 0;
    }
    out->copied_vertices = (uint32_t)copied_vertices;
    out->written_bytes = (uint32_t)written_bytes;
    out->destination_offset = (uint32_t)((uint64_t)slot_offset + session_offset);
    out->valid = 1u;
    return 1;
}

extern "C" int mglTessPlanEvalXfbCapture(uint32_t items_per_instance,
                                         uint32_t instance_count,
                                         uint32_t out_stride,
                                         uint32_t compact_stride,
                                         uint32_t *capture_vertices,
                                         uint32_t *required_bytes)
{
    if (!capture_vertices || !required_bytes || compact_stride == 0u ||
        out_stride == 0u || items_per_instance == 0u || instance_count == 0u) {
        return 0;
    }
    uint64_t verts = 0u;
    uint64_t bytes = 0u;
    if (mglRenderCheckedProduct(items_per_instance, instance_count, &verts) !=
            0 ||
        mglRenderCheckedProduct(verts, out_stride, &bytes) != 0 || verts == 0u ||
        bytes == 0u || verts > UINT32_MAX || bytes > UINT32_MAX) {
        return 0;
    }
    *capture_vertices = (uint32_t)verts;
    *required_bytes = (uint32_t)bytes;
    return 1;
}

extern "C" void mglTessPlanEvalGather(int indexed, uint32_t instance_records,
                                      uint32_t patch_vertices,
                                      uint32_t patch_count,
                                      uint32_t *verts_per_instance,
                                      uint32_t *prims_per_instance)
{
    if (verts_per_instance) {
        if (indexed) {
            *verts_per_instance = instance_records;
        } else {
            *verts_per_instance = patch_vertices > 0u ? patch_vertices : 1u;
        }
    }
    if (prims_per_instance) {
        *prims_per_instance = indexed ? patch_count : 0u;
    }
}

extern "C" uint64_t mglTessDummyXfbBytes(uint64_t out_size)
{
    return out_size > 0u ? out_size : 1u;
}

extern "C" void mglTessFillEvalPerPatchSpec(
    void *gl_in_buffer, uint64_t gl_in_offset, uint64_t gl_in_instance_stride,
    void *gather_buffer, uint32_t gather_verts, uint32_t gather_prims,
    int indexed, uint32_t gl_in_vertices, uint32_t patch_count,
    uint32_t instance_count, uint32_t items_per_instance,
    MGLTessEvalPerPatchDispatchSpec *out)
{
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->gl_in_buffer = gl_in_buffer;
    out->gl_in_offset = gl_in_offset;
    out->gl_in_instance_stride = gl_in_instance_stride;
    out->gather_buffer = indexed ? gather_buffer : NULL;
    out->gather_verts_per_instance = gather_verts;
    out->gather_prims_per_instance = gather_prims;
    out->gather_first_vertex = 0u;
    out->indexed = indexed ? 1u : 0u;
    out->gl_in_vertices = gl_in_vertices;
    out->patch_count = patch_count;
    out->instance_count = instance_count;
    out->items_per_instance = items_per_instance;
}

static bool mglTessKeepAppend(uint8_t *keep, size_t *used, size_t cap,
                              const void *src, size_t len, const void **out_ptr)
{
    if (!keep || !used || !src || !out_ptr || len == 0u) {
        return false;
    }
    const size_t aligned = (*used + 3u) & ~size_t{3};
    if (aligned > cap || cap - aligned < len) {
        return false;
    }
    memcpy(keep + aligned, src, len);
    *out_ptr = keep + aligned;
    *used = aligned + len;
    return true;
}

static bool mglTessPlanAppendBytes(MGLRenderComputeExecutionPlan *plan,
                                   uint8_t *keep, size_t *used, size_t cap,
                                   const void *src, uint32_t len, uint32_t index)
{
    const void *stored = NULL;
    if (!plan || !mglTessKeepAppend(keep, used, cap, src, len, &stored)) {
        return false;
    }
    if (plan->binding_op_count >= MGL_RENDER_COMPUTE_EXECUTION_MAX_OPS) {
        return false;
    }
    plan->binding_ops[plan->binding_op_count++] = {
        .kind = 1u,
        .index = index,
        .offset = 0u,
        .buffer = NULL,
        .bytes = stored,
        .length = len,
    };
    return true;
}

static bool mglTessPlanAppendDirectDispatch(MGLRenderComputeExecutionPlan *plan,
                                            uint32_t groups_x, uint32_t local_x)
{
    MGLRenderComputePlan dispatch = {};
    dispatch.dispatch_kind = MGL_RENDER_COMPUTE_DISPATCH_DIRECT;
    dispatch.groups_x = groups_x;
    dispatch.groups_y = 1u;
    dispatch.groups_z = 1u;
    dispatch.local_x = local_x;
    dispatch.local_y = 1u;
    dispatch.local_z = 1u;
    return mglRenderAppendComputeDispatchToPlan(plan, &dispatch, NULL, 0) == 0;
}

/* Per-patch TES expansion: one dispatch per input patch, all of them replayed
 * inside a single compute encoder.
 *
 * Memory independence (why the plan leaves dispatch_barrier_scope at NONE):
 * each dispatch writes row range [inst * items_per_instance + patchBases[p],
 * + items_p) of the TES output stream and the matching slice of the XFB
 * stream, and every read it performs comes from data written before this
 * encoder (host-seeded factors/domain records, the TCS encode, or the gather
 * encode).  patchBases is a cumulative sum of the per-patch item counts, so
 * the ranges are disjoint by construction and no dispatch observes another's
 * writes.  A caller that hands over an items_per_instance smaller than that
 * sum would break the invariant, so the ranges are re-checked here and the
 * dispatch boundaries are fenced in that case instead of racing. */
extern "C" bool mglTessAppendEvalPerPatchDispatches(
    MGLRenderComputeExecutionPlan *plan, Program *tes, const void *factor_bytes,
    const MGLTessEvalPerPatchDispatchSpec *spec, void **out_keep_alive)
{
    if (out_keep_alive) {
        *out_keep_alive = NULL;
    }
    if (!plan || !tes || !factor_bytes || !spec || !out_keep_alive ||
        !spec->gl_in_buffer || spec->patch_count == 0u ||
        spec->instance_count == 0u || spec->items_per_instance == 0u) {
        return false;
    }
    if (spec->indexed && !spec->gather_buffer) {
        return false;
    }

    /* PERF-028: reuse TLS scratch for per-patch base table (hot tess path). */
    static thread_local std::vector<uint32_t> s_tessPatchBasesScratch;
    s_tessPatchBasesScratch.resize((size_t)spec->patch_count + 1u);
    uint32_t *patchBases = s_tessPatchBasesScratch.data();

    const uint64_t cap64 =
        (uint64_t)spec->instance_count *
        (32u + (uint64_t)spec->patch_count * 16u);
    if (cap64 == 0u || cap64 > SIZE_MAX) {
        return false;
    }
    uint8_t *keep = (uint8_t *)malloc((size_t)cap64);
    if (!keep) {
        return false;
    }
    size_t used = 0u;

    const uint8_t *factors = (const uint8_t *)factor_bytes;
    for (uint32_t inst = 0u; inst < spec->instance_count; inst++) {
        const uint8_t *instFactors =
            factors + (uint64_t)inst * spec->patch_count *
                          MGL_AIR_TESS_FACTOR_RECORD_BYTES;
        if (!mglTessFillEvalPatchItemBases(tes, instFactors,
                                           spec->patch_count, patchBases)) {
            free(keep);
            return false;
        }
        if (patchBases[spec->patch_count] > spec->items_per_instance) {
            plan->dispatch_barrier_scope |= MGL_RENDER_COMPUTE_BARRIER_BUFFERS;
        }
        if (spec->factor_buffer &&
            !mglTessPlanAppendBuffer(
                plan, spec->factor_buffer,
                (uint64_t)inst * spec->factor_instance_stride,
                MGL_AIR_TESS_SLOT_TESS_FACTOR)) {
            free(keep);
            return false;
        }
        if (spec->patch_in_buffer &&
            !mglTessPlanAppendBuffer(
                plan, spec->patch_in_buffer,
                (uint64_t)inst * spec->patch_in_instance_stride,
                MGL_AIR_TESS_SLOT_PATCH_OUT)) {
            free(keep);
            return false;
        }
        const uint64_t instGlInOffset =
            spec->indexed
                ? 0u
                : spec->gl_in_offset +
                      (uint64_t)inst * spec->gl_in_instance_stride;
        if (!mglTessPlanAppendBuffer(plan, spec->gl_in_buffer, instGlInOffset,
                                     MGL_AIR_TESS_SLOT_TCS_STAGE_IN)) {
            free(keep);
            return false;
        }
        /* The kernel declares the gather slot even when gather is off. */
        if (!mglTessPlanAppendBuffer(plan,
                                     spec->gather_buffer ? spec->gather_buffer
                                                         : spec->gl_in_buffer,
                                     0u, MGL_AIR_TESS_SLOT_GATHER_INDEX)) {
            free(keep);
            return false;
        }
        const uint32_t gatherParams[5] = {
            spec->gather_verts_per_instance, spec->gather_prims_per_instance,
            spec->gather_first_vertex, spec->indexed ? 1u : 0u, inst,
        };
        if (!mglTessPlanAppendBytes(plan, keep, &used, (size_t)cap64,
                                    gatherParams, sizeof(gatherParams),
                                    MGL_AIR_TESS_SLOT_GATHER_PARAMS)) {
            free(keep);
            return false;
        }
        for (uint32_t p = 0u; p < spec->patch_count; p++) {
            const void *record =
                instFactors + (uint64_t)p * MGL_AIR_TESS_FACTOR_RECORD_BYTES;
            const uint32_t items = mglTessEvalItemsPerPatch(tes, record);
            if (items == 0u) {
                continue;
            }
            const uint32_t contractWords[4] = {
                p,
                spec->gl_in_vertices,
                items,
                inst * spec->items_per_instance + patchBases[p],
            };
            if (!mglTessPlanAppendBytes(plan, keep, &used, (size_t)cap64,
                                        contractWords, sizeof(contractWords),
                                        MGL_AIR_TESS_SLOT_INDIRECT) ||
                !mglTessPlanAppendDirectDispatch(plan, (items + 63u) / 64u,
                                                 64u)) {
                free(keep);
                return false;
            }
        }
    }
    *out_keep_alive = keep;
    return true;
}

static uint32_t mglTessGLUnitForResource(const MGLShaderResource *resource,
                                         uint32_t fallback)
{
    if (!resource) {
        return fallback;
    }
    if (resource->sampler_unit >= 0) {
        return (uint32_t)resource->sampler_unit;
    }
    return resource->gl_binding;
}

static uint32_t mglTessCollectTextureBindsOfType(
    GLMContext ctx, Program *program, int stage, int resource_type,
    uint32_t kind, MGLTessTextureBind *out, uint32_t cap, uint32_t filled)
{
    const int32_t count =
        ctx ? mglRendererGetProgramBindingCount(ctx, stage, resource_type)
            : (program && stage >= 0 && stage < _MAX_SHADER_TYPES &&
                       resource_type >= 0 &&
                       resource_type < MGL_MAX_SHADER_RESOURCES
                   ? (int32_t)program->shader_resources_list[stage][resource_type]
                         .count
                   : 0);
    for (int32_t i = 0; i < count; i++) {
        const MGLShaderResource *resource = NULL;
        if (program && stage >= 0 && stage < _MAX_SHADER_TYPES &&
            resource_type >= 0 && resource_type < MGL_MAX_SHADER_RESOURCES &&
            (uint32_t)i <
                program->shader_resources_list[stage][resource_type].count) {
            resource =
                &program->shader_resources_list[stage][resource_type].list[i];
        }
        const uint32_t fallback_gl =
            ctx ? (uint32_t)mglRendererGetProgramGLBinding(ctx, stage,
                                                           resource_type, i)
                : 0u;
        const uint32_t metal_slot =
            resource ? mglMetalResourceSlot(resource)
                     : (ctx ? (uint32_t)mglRendererGetProgramBinding(
                                  ctx, stage, resource_type, i)
                            : 0u);
        const uint32_t gl_unit = mglTessGLUnitForResource(resource, fallback_gl);
        if (metal_slot >= TEXTURE_UNITS || gl_unit >= TEXTURE_UNITS) {
            continue;
        }
        if (filled >= cap) {
            return filled;
        }
        out[filled].kind = kind;
        out[filled].metal_slot = metal_slot;
        out[filled].gl_unit = gl_unit;
        out[filled].combined_sampler_slot = UINT32_MAX;
        if (kind == MGL_TESS_BIND_SAMPLED_IMAGE && resource &&
            resource->has_combined_sampler) {
            out[filled].combined_sampler_slot =
                mglMetalCombinedSamplerSlot(resource);
        }
        filled++;
    }
    return filled;
}

extern "C" uint32_t mglTessCollectTextureBinds(GLMContext ctx, Program *program,
                                               int stage, MGLTessTextureBind *out,
                                               uint32_t cap)
{
    if (!program || !out || cap == 0u) {
        return 0u;
    }
    uint32_t filled = mglTessCollectTextureBindsOfType(
        ctx, program, stage, _STORAGE_IMAGE_RES, MGL_TESS_BIND_STORAGE_IMAGE,
        out, cap, 0u);
    return mglTessCollectTextureBindsOfType(
        ctx, program, stage, _SAMPLED_IMAGE_RES, MGL_TESS_BIND_SAMPLED_IMAGE,
        out, cap, filled);
}

extern "C" bool mglTessInitStageInDefaults(void *dst, uint64_t vertices,
                                           uint64_t stride)
{
    if (!dst || vertices == 0u || stride < MGL_AIR_PER_VERTEX_STRIDE ||
        vertices > SIZE_MAX / stride) {
        return false;
    }
    memset(dst, 0, (size_t)(vertices * stride));
    const float one = 1.0f;
    uint8_t *base = (uint8_t *)dst;
    for (uint64_t v = 0u; v < vertices; v++) {
        uint8_t *record = base + v * stride;
        memcpy(record + MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET, &one, sizeof(one));
        for (uint32_t d = 0u; d < MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT; d++) {
            memcpy(record + MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET +
                       (uint64_t)d * sizeof(float),
                   &one, sizeof(one));
        }
    }
    return true;
}

extern "C" bool mglTessCompactSparseCapture(
    const void *sparse, uint64_t sparse_offset, uint32_t sparse_records,
    uint32_t stride, const uint32_t *gather, uint32_t gather_count,
    uint32_t instance_count, void *continuous, uint64_t continuous_bytes)
{
    if (!sparse || !gather || !continuous || stride == 0u ||
        gather_count == 0u || instance_count == 0u || sparse_records == 0u) {
        return false;
    }
    if ((uint64_t)gather_count > UINT64_MAX / stride ||
        (uint64_t)instance_count > UINT64_MAX / ((uint64_t)gather_count * stride)) {
        return false;
    }
    const uint64_t need =
        (uint64_t)instance_count * (uint64_t)gather_count * stride;
    if (need != continuous_bytes) {
        return false;
    }
    memset(continuous, 0, (size_t)continuous_bytes);
    const uint8_t *src = (const uint8_t *)sparse;
    uint8_t *dst = (uint8_t *)continuous;
    for (uint32_t inst = 0u; inst < instance_count; inst++) {
        const uint64_t sparseInstBase =
            sparse_offset + (uint64_t)inst * sparse_records * stride;
        const uint64_t contInstBase =
            (uint64_t)inst * gather_count * stride;
        for (uint32_t gi = 0u; gi < gather_count; gi++) {
            const uint32_t vid = gather[gi];
            if (vid >= sparse_records) {
                continue;
            }
            memcpy(dst + contInstBase + (uint64_t)gi * stride,
                   src + sparseInstBase + (uint64_t)vid * stride, stride);
        }
    }
    return true;
}

extern "C" double mglDecodeVertexAttribComponent(const uint8_t *src,
                                                 GLenum type,
                                                 GLboolean normalized,
                                                 unsigned long component);

static void mglTessWriteStageInComponent(uint8_t *destination,
                                         const MGLTessStageInMember *member,
                                         uint32_t component, double value)
{
    if (!destination || !member || component >= member->components ||
        member->component_bytes == 0u) {
        return;
    }
    uint8_t *component_destination =
        destination + member->offset +
        (uint64_t)component * member->component_bytes;
    const size_t copy_bytes = MIN(member->component_bytes, sizeof(int32_t));
    if (member->base_type == MGL_TESS_STAGE_IN_INT) {
        int32_t converted = (int32_t)value;
        memcpy(component_destination, &converted, copy_bytes);
    } else if (member->base_type == MGL_TESS_STAGE_IN_UINT) {
        uint32_t converted = value < 0.0 ? 0u : (uint32_t)value;
        memcpy(component_destination, &converted, copy_bytes);
    } else {
        float converted = (float)value;
        memcpy(component_destination, &converted, copy_bytes);
    }
}

extern "C" bool mglTessPackStageInRecords(
    void *dst, uint64_t vertices, uint64_t stride, GLint first, GLsizei count,
    const uint8_t *index_bytes, GLenum index_type, bool restart_enabled,
    uint32_t restart_index, GLint base_vertex, GLuint base_instance,
    const MGLTessStageInMember *members, uint32_t member_count,
    const MGLTessStageInAttribSrc *srcs)
{
    if (!dst || !members || !srcs || vertices == 0u || stride == 0u ||
        member_count == 0u || count <= 0) {
        return false;
    }
    if (vertices > SIZE_MAX / stride) {
        return false;
    }
    const uint32_t index_width =
        index_bytes ? mglRenderGLIndexElementSize((uint64_t)index_type) : 0u;
    if (index_bytes && index_width == 0u) {
        return false;
    }
    uint8_t *base = (uint8_t *)dst;
    const uint64_t live = MIN(vertices, (uint64_t)count);
    for (uint64_t v = 0u; v < live; v++) {
        int64_t vertexIndex64 = (int64_t)first + (int64_t)v;
        if (index_bytes) {
            const uint32_t rawIndex =
                mglRenderReadGLIndexValue(index_bytes, index_width, v);
            if (restart_enabled && rawIndex == restart_index) {
                continue;
            }
            vertexIndex64 = (int64_t)rawIndex + (int64_t)base_vertex;
        }
        if (vertexIndex64 < 0) {
            continue;
        }
        uint8_t *dstVertex = base + v * stride;
        for (uint32_t m = 0u; m < member_count; m++) {
            const MGLTessStageInMember *member = &members[m];
            const MGLTessStageInAttribSrc *src = &srcs[m];
            if (member->offset >= stride ||
                member->size > stride - member->offset) {
                continue;
            }
            double values[4] = {0.0, 0.0, 0.0, 1.0};
            if (src->use_current) {
                if (src->current_valid) {
                    const uint32_t comps = MIN(src->attrib_size, 4u);
                    for (uint32_t c = 0u; c < comps; c++) {
                        values[c] = mglDecodeVertexAttribComponent(
                            src->current, (GLenum)src->type,
                            (GLboolean)src->normalized, (unsigned long)c);
                    }
                }
            } else if (src->bytes) {
                const uint64_t element_bytes = mglRenderVertexAttribElementBytes(
                    (uint64_t)src->type, src->attrib_size);
                uint32_t stride_bytes = src->stride;
                if (stride_bytes == 0u) {
                    stride_bytes = (uint32_t)element_bytes;
                }
                uint64_t attribIndex = (uint64_t)vertexIndex64;
                if (src->divisor > 0u) {
                    attribIndex = (uint64_t)(base_instance / src->divisor);
                }
                if (element_bytes > 0u && stride_bytes > 0u &&
                    src->binding_offset >= 0 && src->relativeoffset >= 0) {
                    const uint64_t baseOffset =
                        (uint64_t)src->binding_offset +
                        (uint64_t)src->relativeoffset;
                    if (attribIndex <= (UINT64_MAX - baseOffset) / stride_bytes) {
                        const uint64_t vertexOffset =
                            baseOffset + attribIndex * stride_bytes;
                        if (vertexOffset <= src->buffer_size &&
                            (src->buffer_size - vertexOffset) >= element_bytes) {
                            const uint8_t *elem = src->bytes + vertexOffset;
                            const uint32_t comps = MIN(src->attrib_size, 4u);
                            for (uint32_t c = 0u; c < comps; c++) {
                                values[c] = mglDecodeVertexAttribComponent(
                                    elem, (GLenum)src->type,
                                    (GLboolean)src->normalized,
                                    (unsigned long)c);
                            }
                        }
                    }
                }
            }
            for (uint32_t c = 0u; c < member->components && c < 4u; c++) {
                mglTessWriteStageInComponent(dstVertex, member, c, values[c]);
            }
        }
    }
    return true;
}

extern "C" bool mglTessSanitizeRestartIndices(void *dst, const void *src,
                                              uint32_t count, GLenum index_type,
                                              uint32_t restart_index)
{
    if (!dst || !src || count == 0u) {
        return false;
    }
    const uint32_t width = mglRenderGLIndexElementSize((uint64_t)index_type);
    if (width == 0u) {
        return false;
    }
    if (dst != src) {
        memcpy(dst, src, (size_t)count * width);
    }
    if (width == 1u) {
        uint8_t *bytes = (uint8_t *)dst;
        const uint8_t marker = (uint8_t)restart_index;
        for (uint32_t i = 0u; i < count; i++) {
            if (bytes[i] == marker) {
                bytes[i] = 0u;
            }
        }
    } else if (width == 2u) {
        uint16_t *words = (uint16_t *)dst;
        const uint16_t marker = (uint16_t)restart_index;
        for (uint32_t i = 0u; i < count; i++) {
            if (words[i] == marker) {
                words[i] = 0u;
            }
        }
    } else {
        uint32_t *words = (uint32_t *)dst;
        for (uint32_t i = 0u; i < count; i++) {
            if (words[i] == restart_index) {
                words[i] = 0u;
            }
        }
    }
    return true;
}

extern "C" void mglTessFillCaptureParams(uint32_t first,
                                         uint32_t records_per_instance,
                                         uint32_t base_instance,
                                         uint32_t out[3]) {
    if (!out) {
        return;
    }
    out[0] = first;
    out[1] = records_per_instance;
    out[2] = base_instance;
}

extern "C" void mglTessBindCaptureSlots(void* encoder_owner,
                                        void* capture_buffer,
                                        const uint32_t params[3]) {
    if (!encoder_owner || !capture_buffer || !params) {
        return;
    }
    (void)mglRenderSetRenderBufferForOwner(
        reinterpret_cast<MGLRenderEncoderOwner*>(encoder_owner), capture_buffer, 0u, MGL_RENDER_BINDING_STAGE_VERTEX,
        kMGLCullDistanceVertexBufferIndex);
    (void)mglRenderSetRenderBytesForOwner(
        reinterpret_cast<MGLRenderEncoderOwner*>(encoder_owner), params, 3u * sizeof(uint32_t),
        MGL_RENDER_BINDING_STAGE_VERTEX, kMGLCullDistanceParamsBufferIndex);
}

extern "C" void mglTessEncodeCaptureArray(void *encoder_owner, uint32_t first,
                                          uint32_t count,
                                          uint32_t instance_count,
                                          uint32_t base_instance)
{
    if (!encoder_owner || count == 0u || instance_count == 0u) {
        return;
    }
    MGLRenderDrawPlan plan = {};
    plan.kind = MGL_RENDER_DRAW_ARRAY;
    plan.primitive_type = MGL_DRAW_PRIMITIVE_POINT;
    plan.vertex_start = first;
    plan.vertex_count = count;
    plan.instance_count = instance_count;
    plan.base_instance = base_instance;
    (void)mglRenderEncodeDrawForRenderEncoderOwner(reinterpret_cast<MGLRenderEncoderOwner*>(encoder_owner), &plan, NULL,
                                                   0);
}

extern "C" void mglTessEncodeCaptureIndexed(
    void *encoder_owner, void *index_buffer, uint32_t index_type,
    uint64_t index_offset, uint32_t count, int32_t base_vertex,
    uint32_t instance_count, uint32_t base_instance)
{
    if (!encoder_owner || !index_buffer || count == 0u ||
        instance_count == 0u) {
        return;
    }
    MGLRenderDrawPlan plan = {};
    plan.kind = MGL_RENDER_DRAW_INDEXED;
    plan.primitive_type = MGL_DRAW_PRIMITIVE_POINT;
    plan.index_count = count;
    plan.index_type = index_type;
    plan.index_buffer = index_buffer;
    plan.index_buffer_offset = index_offset;
    plan.instance_count = instance_count;
    plan.base_vertex = base_vertex;
    plan.base_instance = base_instance;
    (void)mglRenderEncodeDrawForRenderEncoderOwner(reinterpret_cast<MGLRenderEncoderOwner*>(encoder_owner), &plan, NULL,
                                                   0);
}

extern "C" int mglTessWritePointSize(uint32_t tess_gen_point_mode) {
    return tess_gen_point_mode != GL_FALSE ? 1 : 0;
}

extern "C" int mglTessArrayCaptureInputsOk(int32_t first, int32_t count,
                                          int32_t instance_count) {
    return (first >= 0 && count > 0 && instance_count > 0) ? 1 : 0;
}

extern "C" int mglTessCaptureSessionHostReady(int process_ok,
                                             int encoder_has_current) {
    return (process_ok && encoder_has_current == 1) ? 1 : 0;
}

extern "C" bool mglTessPlanIndexedCaptureIndexPrep(
    uint32_t gl_index_type, uint64_t index_offset, uint32_t count,
    uint64_t index_buffer_length, int contents_readable, int restart_enabled,
    uint32_t restart_index, MGLTessIndexedCaptureIndexPrep *out) {
    if (!out || count == 0u) {
        return false;
    }
    std::memset(out, 0, sizeof(*out));
    const uint32_t elem_bytes = mglRenderGLIndexElementSize((uint64_t)gl_index_type);
    if (elem_bytes == 0u) {
        return false;
    }
    out->elem_bytes = elem_bytes;
    out->stream_bytes = (uint64_t)count * (uint64_t)elem_bytes;
    out->stream_fits =
        mglRenderIndexStreamFits(index_offset, (uint64_t)count, elem_bytes,
                                 index_buffer_length)
            ? 1u
            : 0u;
    out->restart_index = restart_index;
    out->need_sanitize =
        (restart_enabled && contents_readable && out->stream_fits) ? 1u : 0u;
    const uint32_t mtl = mglRenderMTLIndexTypeForGLType(gl_index_type);
    out->mtl_index_type = mtl;
    out->need_metal_index_prep = (mtl != 0xFFFFFFFFu) ? 1u : 0u;
    return true;
}

extern "C" bool mglTessPlanVertexCapture(Program *vs,
                                         uint32_t records_per_instance,
                                         uint32_t instance_count, uint32_t first,
                                         uint32_t base_instance,
                                         MGLTessVertexCapturePlan *out)
{
    if (!out || records_per_instance == 0u || instance_count == 0u) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    uint32_t stride = MGL_AIR_PER_VERTEX_STRIDE;
    if (vs) {
        stride = mglAIRPerVertexStrideForResources(
            &vs->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES]);
        if (stride < MGL_AIR_PER_VERTEX_STRIDE) {
            stride = MGL_AIR_PER_VERTEX_STRIDE;
        }
    }
    uint64_t size = 0u;
    uint64_t offset = 0u;
    if (mglRenderCheckedTessCaptureSize(
            (int64_t)records_per_instance, (int64_t)instance_count,
            (uint64_t)stride, (uint64_t)MGL_AIR_PER_VERTEX_STRIDE, &size,
            &offset) != 0) {
        return false;
    }
    out->records_per_instance = records_per_instance;
    out->capture_stride = stride;
    out->capture_size = size;
    out->capture_offset = offset;
    mglTessFillCaptureParams(first, records_per_instance, base_instance,
                             out->params);
    return true;
}

extern "C" bool mglTessResolveEvalGlIn(
    const MGLAIRTessDrawContract *contract, int has_tcs_output,
    uint64_t tcs_output_offset, uint64_t tcs_output_stride,
    uint32_t tcs_out_vertices, int has_capture, uint64_t capture_offset,
    int indexed_draw, uint32_t instance_records, uint32_t instance_count,
    MGLTessEvalGlInPlan *out)
{
    if (!out || !contract) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    if (!has_tcs_output && !has_capture) {
        return false;
    }
    if (indexed_draw && instance_records == 0u) {
        return false;
    }
    if (has_tcs_output) {
        out->from_tcs = 1u;
        out->gl_in_offset = tcs_output_offset;
        out->gl_in_stride = tcs_output_stride;
        out->gl_in_vertices = tcs_out_vertices;
    } else {
        out->gl_in_offset = capture_offset;
        out->gl_in_stride = contract->per_vertex_out_stride;
        out->gl_in_vertices = contract->patch_vertices > 0u
                                  ? contract->patch_vertices
                                  : 1u;
    }
    if (out->gl_in_stride < MGL_AIR_PER_VERTEX_STRIDE) {
        out->gl_in_stride = MGL_AIR_PER_VERTEX_STRIDE;
    }
    if (out->gl_in_vertices == 0u) {
        out->gl_in_vertices =
            contract->patch_vertices > 0u ? contract->patch_vertices : 1u;
    }
    if (out->from_tcs) {
        out->gl_in_instance_stride =
            (uint64_t)contract->patch_count * out->gl_in_vertices *
            out->gl_in_stride;
    } else if (!indexed_draw) {
        out->gl_in_instance_stride =
            (uint64_t)instance_records * out->gl_in_stride;
    }
    (void)instance_count;
    return true;
}

extern "C" bool mglTessPlanTCSStageIn(uint32_t patch_vertices,
                                     uint32_t patch_count, GLsizei vertex_count,
                                     MGLTessTCSStageInPlan *out)
{
    if (!out || patch_count == 0u) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    const uint32_t verts_per_patch = patch_vertices > 0u ? patch_vertices : 1u;
    uint64_t vertices = 0u;
    if (__builtin_mul_overflow((uint64_t)patch_count, (uint64_t)verts_per_patch,
                               &vertices)) {
        return false;
    }
    if (vertex_count > 0 && vertices < (uint64_t)vertex_count) {
        vertices = (uint64_t)vertex_count;
    }
    if (vertices == 0u ||
        vertices > UINT64_MAX / (uint64_t)MGL_AIR_PER_VERTEX_STRIDE) {
        return false;
    }
    out->vertices = vertices;
    out->stride = MGL_AIR_PER_VERTEX_STRIDE;
    out->bytes = vertices * out->stride;
    out->members[0].attribute = 0u;
    out->members[0].offset = 0u;
    out->members[0].size = 16u;
    out->members[0].component_bytes = 4u;
    out->members[0].components = 4u;
    out->members[0].base_type = MGL_TESS_STAGE_IN_FLOAT;
    out->member_count = 1u;
    return true;
}

extern "C" int mglTessPlanIndexedStageIn(uint32_t index_type,
                                         uint64_t index_offset, int32_t count,
                                         int64_t ebo_size,
                                         MGLTessIndexedStageInPlan *out)
{
    if (!out) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (index_type == 0u) {
        out->status = MGL_TESS_INDEXED_STAGE_IN_ARRAY;
        return 1;
    }
    const uint32_t stride = mglRenderGLIndexElementSize(index_type);
    if (stride == 0u || count <= 0) {
        out->status = MGL_TESS_INDEXED_STAGE_IN_BAD;
        return 1;
    }
    const uint64_t need = (uint64_t)count * (uint64_t)stride;
    if (index_offset > UINT64_MAX - need) {
        out->status = MGL_TESS_INDEXED_STAGE_IN_BAD;
        return 1;
    }
    const uint64_t ebo = ebo_size >= 0 ? (uint64_t)ebo_size : 0u;
    if (index_offset > ebo || ebo - index_offset < need) {
        out->status = MGL_TESS_INDEXED_STAGE_IN_BAD;
        return 1;
    }
    out->status = MGL_TESS_INDEXED_STAGE_IN_OK;
    out->index_stride = stride;
    out->bytes_needed = need;
    return 1;
}

extern "C" int mglTessCommandBufferNeedsNew(int has_state, uint32_t status)
{
    return !has_state || status >= 2u ? 1 : 0;
}

extern "C" int mglTessCommandBufferCanInitBlit(int has_state, uint32_t status)
{
    return has_state && status == 0u ? 1 : 0;
}

extern "C" int mglTessStageHasCompiledFunction(int has_shader,
                                               int has_mtl_function)
{
    return has_shader && has_mtl_function ? 1 : 0;
}

extern "C" int mglTessMustEndRenderBeforeCompute(int has_render_encoder)
{
    return has_render_encoder == 1 ? 1 : 0;
}

extern "C" int mglTessComputePipelineReady(int create_ok, int has_handle)
{
    return create_ok == 0 && has_handle ? 1 : 0;
}

extern "C" int mglTessIsolatedNeedsCopyBack(int writable, int has_source,
                                            uint32_t init_length)
{
    return writable && has_source && init_length > 0u ? 1 : 0;
}

extern "C" int mglTessStageInUseCurrentValue(uint32_t enabled_attribs,
                                             uint32_t attrib, int has_binding)
{
    if (attrib >= 32u) {
        return 0;
    }
    const uint32_t bit = 0x1u << attrib;
    if ((enabled_attribs & bit) != 0u) {
        return 0;
    }
    if (enabled_attribs == 0u && has_binding) {
        return 0;
    }
    return 1;
}

extern "C" bool mglTessPlanIsolatedBinding(
    int has_buffer, int64_t offset, uint64_t buffer_length,
    int64_t storage_remaining, uint64_t available_bytes,
    uint32_t required_bytes, int resource_type,
    MGLTessIsolatedBindingPlan *out)
{
    if (!out) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    if (offset < 0) {
        return false;
    }
    if (resource_type == _ATOMIC_COUNTER_RES &&
        required_bytes < sizeof(uint32_t)) {
        required_bytes = sizeof(uint32_t);
    }
    const int isolated =
        !has_buffer || storage_remaining <= 0 ||
        (uint64_t)offset >= buffer_length || available_bytes == 0u ||
        (required_bytes > 0u && available_bytes < required_bytes);
    const uint32_t fallback =
        required_bytes > sizeof(uint32_t) ? required_bytes : sizeof(uint32_t);
    out->isolated = isolated ? 1u : 0u;
    out->writable = (resource_type == _STORAGE_BUFFER_RES ||
                     resource_type == _ATOMIC_COUNTER_RES)
                        ? 1u
                        : 0u;
    out->fallback_length = isolated ? fallback : 0u;
    if (isolated && has_buffer && available_bytes > 0u) {
        out->init_length = available_bytes < fallback
                               ? (uint32_t)available_bytes
                               : fallback;
    }
    return true;
}

extern "C" uint32_t mglTessRequiredBindingBytes(int resource_type,
                                                uint32_t required_bytes)
{
    if (resource_type == _ATOMIC_COUNTER_RES &&
        required_bytes < sizeof(uint32_t)) {
        return sizeof(uint32_t);
    }
    return required_bytes;
}

extern "C" void mglTessFillRuntimeArraySizeConstants(
    const BufferMap *maps, uint32_t map_count, uint32_t size_buffer_index,
    uint32_t *out, uint32_t out_cap)
{
    if (!out || out_cap == 0u) {
        return;
    }
    memset(out, 0, sizeof(uint32_t) * out_cap);
    if (!maps) {
        return;
    }
    for (uint32_t i = 0u; i < map_count; i++) {
        const BufferMap *map = &maps[i];
        if (!map->buf) {
            continue;
        }
        const uint32_t slot = map->has_metal_binding
                                  ? map->metal_binding_index
                                  : map->buffer_base_index;
        if (slot >= out_cap || slot == size_buffer_index) {
            continue;
        }
        const GLsizeiptr visible = mglBufferMapVisibleSize(map);
        if (visible > 0) {
            out[slot] = visible > (GLsizeiptr)UINT32_MAX ? UINT32_MAX
                                                         : (uint32_t)visible;
        }
    }
}

extern "C" void mglTessFillPointSizeParams(float point_size,
                                           int program_point_size,
                                           float out[2])
{
    if (!out) {
        return;
    }
    out[0] = point_size > 0.0f ? point_size : 1.0f;
    out[1] = program_point_size ? 1.0f : 0.0f;
}

extern "C" int mglTessNativeBuffersReady(int has_factors, int has_tcs_out,
                                         uint32_t tcs_stride)
{
    return has_factors && has_tcs_out &&
           tcs_stride >= MGL_AIR_PER_VERTEX_STRIDE;
}

extern "C" int mglTessPlanNativeFactor(uint32_t tess_gen_mode,
                                       uint64_t canonical_bytes,
                                       uint32_t patch_count,
                                       uint32_t *out_bytes)
{
    if (out_bytes) {
        *out_bytes = 0u;
    }
    if (patch_count == 0u) {
        return MGL_TESS_NATIVE_FACTOR_NONE;
    }
    const uint64_t need =
        (uint64_t)patch_count * (uint64_t)MGL_AIR_TESS_FACTOR_RECORD_BYTES;
    if (canonical_bytes < need) {
        return MGL_TESS_NATIVE_FACTOR_NONE;
    }
    if (tess_gen_mode == GL_QUADS) {
        return MGL_TESS_NATIVE_FACTOR_REUSE;
    }
    if (tess_gen_mode == GL_TRIANGLES) {
        const uint64_t tri_bytes =
            (uint64_t)patch_count * (uint64_t)MGL_AIR_TESS_FACTOR_TRI_HALF_BYTES;
        if (tri_bytes > UINT32_MAX) {
            return MGL_TESS_NATIVE_FACTOR_NONE;
        }
        if (out_bytes) {
            *out_bytes = (uint32_t)tri_bytes;
        }
        return MGL_TESS_NATIVE_FACTOR_REPACK_TRI;
    }
    return MGL_TESS_NATIVE_FACTOR_NONE;
}

extern "C" uint32_t mglTessNativePatchOutStride(int has_tcs,
                                                uint32_t tcs_patch_stride)
{
    if (has_tcs && tcs_patch_stride > 0u) {
        return tcs_patch_stride;
    }
    return 16u;
}

extern "C" int mglTessEvalIndexedGatherReady(int indexed, int has_gather,
                                             uint32_t instance_records)
{
    if (!indexed) {
        return 1;
    }
    return has_gather && instance_records > 0u ? 1 : 0;
}

extern "C" uint32_t mglTessTCSCaptureStageInStride(Program *tcs)
{
    if (!tcs) {
        return 0u;
    }
    return mglAIRPerVertexStrideForResources(
        &tcs->shader_resources_list[_TESS_CONTROL_SHADER][_STAGE_INPUT_RES]);
}

extern "C" int mglTessPlanTCSStageInSource(int has_capture, Program *tcs,
                                           MGLTessTCSStageInSourcePlan *out)
{
    if (!out) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (has_capture) {
        out->kind = MGL_TESS_TCS_STAGE_IN_CAPTURE;
        out->stride = mglTessTCSCaptureStageInStride(tcs);
        return 1;
    }
    out->kind = MGL_TESS_TCS_STAGE_IN_PACK;
    return 1;
}

extern "C" void mglTessFillTCSIndirectParams(uint32_t patch_vertices,
                                             uint32_t instance_count,
                                             uint32_t patch_count,
                                             uint32_t out[4])
{
    if (!out) {
        return;
    }
    out[0] = patch_vertices;
    out[1] = instance_count;
    out[2] = patch_count;
    out[3] = 0u;
}

extern "C" void mglTessFillDefaultFactorLevels(const float outer[4],
                                               const float inner[2],
                                               float out[6])
{
    if (!out) {
        return;
    }
    out[0] = outer ? outer[0] : 1.f;
    out[1] = outer ? outer[1] : 1.f;
    out[2] = outer ? outer[2] : 1.f;
    out[3] = outer ? outer[3] : 1.f;
    out[4] = inner ? inner[0] : 1.f;
    out[5] = inner ? inner[1] : 1.f;
}

extern "C" int mglTessPlanDefaultFactorBytes(uint32_t patch_count,
                                             uint64_t *out_bytes)
{
    if (!out_bytes || patch_count == 0u) {
        return 0;
    }
    uint64_t bytes = 0u;
    if (__builtin_mul_overflow((uint64_t)patch_count,
                               (uint64_t)MGL_AIR_TESS_FACTOR_RECORD_BYTES,
                               &bytes)) {
        return 0;
    }
    *out_bytes = bytes;
    return 1;
}

extern "C" bool mglXfbPrimitiveModeAccepts(GLenum xfb_mode, GLenum draw_mode)
{
    if (xfb_mode == GL_POINTS) {
        return draw_mode == GL_POINTS;
    }
    if (xfb_mode == GL_LINES) {
        return draw_mode == GL_LINES || draw_mode == GL_LINE_LOOP ||
               draw_mode == GL_LINE_STRIP;
    }
    if (xfb_mode == GL_TRIANGLES) {
        return draw_mode == GL_TRIANGLES || draw_mode == GL_TRIANGLE_STRIP ||
               draw_mode == GL_TRIANGLE_FAN;
    }
    return false;
}

static uint32_t mglXfbVerticesPerPrimitive(GLenum xfb_mode)
{
    return xfb_mode == GL_POINTS ? 1u : (xfb_mode == GL_LINES ? 2u : 3u);
}

/* GL 4.6 §13.3.2: lines and triangles of strips, fans and loops are recorded
 * as independent primitives (strip triangles in the vertex A / B / current
 * order of §10.1.6) and incomplete primitives are dropped.  Returns the
 * primitive count of one instance of `count` vertices; when `order` is
 * non-null it receives the source vertex of each recorded vertex. */
static uint32_t mglXfbVsDecompose(GLenum mode, uint32_t count, uint32_t *order)
{
    uint32_t prims = 0u;
    switch (mode) {
        case GL_POINTS: prims = count; break;
        case GL_LINES: prims = count / 2u; break;
        case GL_LINE_STRIP: prims = count > 1u ? count - 1u : 0u; break;
        case GL_LINE_LOOP: prims = count > 1u ? count : 0u; break;
        case GL_TRIANGLES: prims = count / 3u; break;
        case GL_TRIANGLE_STRIP:
        case GL_TRIANGLE_FAN: prims = count > 2u ? count - 2u : 0u; break;
        default: return 0u;
    }
    for (uint32_t p = 0u; order && p < prims; p++) {
        switch (mode) {
            case GL_POINTS: *order++ = p; break;
            case GL_LINES: *order++ = 2u * p; *order++ = 2u * p + 1u; break;
            case GL_LINE_STRIP: *order++ = p; *order++ = p + 1u; break;
            case GL_LINE_LOOP: *order++ = p; *order++ = (p + 1u) % count; break;
            case GL_TRIANGLES:
                *order++ = 3u * p; *order++ = 3u * p + 1u; *order++ = 3u * p + 2u;
                break;
            case GL_TRIANGLE_STRIP:
                *order++ = (p & 1u) ? p + 1u : p;
                *order++ = (p & 1u) ? p : p + 1u;
                *order++ = p + 2u;
                break;
            case GL_TRIANGLE_FAN:
                *order++ = 0u; *order++ = p + 1u; *order++ = p + 2u;
                break;
        }
    }
    return prims;
}

extern "C" bool mglXfbVsOnlyEligible(const Program *program)
{
    return program && !program->shader_slots[_GEOMETRY_SHADER] &&
           !program->shader_slots[_TESS_CONTROL_SHADER] &&
           !program->shader_slots[_TESS_EVALUATION_SHADER] &&
           program->transform_feedback_layout_valid &&
           program->transform_feedback_varying_count > 0;
}

/* GLSL matrix typing: mat<C>x<R> is C columns of R rows; the square and
 * vec-matrix spellings are the same enum family.  Returns false for anything
 * that is not a matrix, which keeps the caller on the contiguous path. */
static bool mglXfbMatrixShape(uint32_t gl_type, uint32_t *columns,
                              uint32_t *rows)
{
    switch (gl_type) {
    case GL_FLOAT_MAT2: *columns = 2; *rows = 2; return true;
    case GL_FLOAT_MAT3: *columns = 3; *rows = 3; return true;
    case GL_FLOAT_MAT4: *columns = 4; *rows = 4; return true;
    case GL_FLOAT_MAT2x3: *columns = 2; *rows = 3; return true;
    case GL_FLOAT_MAT2x4: *columns = 2; *rows = 4; return true;
    case GL_FLOAT_MAT3x2: *columns = 3; *rows = 2; return true;
    case GL_FLOAT_MAT3x4: *columns = 3; *rows = 4; return true;
    case GL_FLOAT_MAT4x2: *columns = 4; *rows = 2; return true;
    case GL_FLOAT_MAT4x3: *columns = 4; *rows = 3; return true;
    case GL_DOUBLE_MAT2: *columns = 2; *rows = 2; return true;
    case GL_DOUBLE_MAT3: *columns = 3; *rows = 3; return true;
    case GL_DOUBLE_MAT4: *columns = 4; *rows = 4; return true;
    case GL_DOUBLE_MAT2x3: *columns = 2; *rows = 3; return true;
    case GL_DOUBLE_MAT2x4: *columns = 2; *rows = 4; return true;
    case GL_DOUBLE_MAT3x2: *columns = 3; *rows = 2; return true;
    case GL_DOUBLE_MAT3x4: *columns = 3; *rows = 4; return true;
    case GL_DOUBLE_MAT4x2: *columns = 4; *rows = 2; return true;
    case GL_DOUBLE_MAT4x3: *columns = 4; *rows = 3; return true;
    default: return false;
    }
}

extern "C" bool mglXfbPlanVsCapture(const Program *program, MGLXfbVsPlan *out)
{
    if (!out || !mglXfbVsOnlyEligible(program)) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    const uint32_t buffer_count = program->transform_feedback_layout_buffer_count;
    if (buffer_count == 0u ||
        buffer_count > MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS) {
        return false;
    }
    out->buffer_count = buffer_count;
    out->capture_stride = mglAIRPerVertexStrideForResources(
        &program->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES]);
    const GLsizei varying_count = program->transform_feedback_varying_count;
    if (varying_count < 0 ||
        (uint32_t)varying_count > MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS) {
        return false;
    }
    out->field_count = (uint32_t)varying_count;
    for (GLsizei varying = 0; varying < varying_count; varying++) {
        const MGLTransformFeedbackVaryingPlan *layout =
            &program->transform_feedback_layout[varying];
        MGLXfbVsField *field = &out->fields[varying];
        field->buffer_index = layout->buffer_index;
        field->component_offset = layout->component_offset;
        field->component_count = layout->component_count;
        if (layout->buffer_index >= buffer_count || layout->stream > 0) {
            return false;
        }
        const char *name = program->transform_feedback_varying_names[varying];
        if (layout->component_count == 0u || layout->stream < 0) {
            continue;
        }
        if (!name || !name[0]) {
            return false;
        }
        if (strcmp(name, "gl_Position") == 0 && layout->builtin) {
            field->source_offset = MGL_AIR_PER_VERTEX_POSITION_OFFSET;
            field->gl_type = GL_FLOAT_VEC4;
            field->has_source = 1u;
        } else if (strcmp(name, "gl_PointSize") == 0 && layout->builtin) {
            field->source_offset = MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET;
            field->gl_type = GL_FLOAT;
            field->has_source = 1u;
        } else {
            const char *bracket = strchr(name, '[');
            GLuint array_element = 0u;
            if (bracket) {
                char *end = NULL;
                const unsigned long parsed = strtoul(bracket + 1, &end, 10);
                if (!end || *end != ']' || end[1] != '\0') {
                    return false;
                }
                array_element = (GLuint)parsed;
            }
            const MGLShaderResource *output =
                mglProgramFindStageOutputForXFBName(
                    const_cast<Program *>(program), _VERTEX_SHADER, name);
            if (!output || output->location >= 0x0fffffffu) {
                return false;
            }
            uint32_t record_slot = (uint32_t)output->location;
            if (bracket) {
                const GLuint array_size =
                    output->gl_array_size > 0 ? (GLuint)output->gl_array_size
                                              : 1u;
                if (!output->is_array || array_element >= array_size) {
                    return false;
                }
                record_slot += array_element;
            } else if (output->is_array) {
                return false;
            }
            field->source_offset =
                MGL_AIR_PER_VERTEX_STRIDE + record_slot * 16u;
            field->gl_type = (uint32_t)output->gl_type;
            field->has_source = 1u;
        }
        {
            /* A matrix varying is several locations wide: one 16-byte record
             * slot per column.  component_count still reports the total the
             * buffer must reserve, but the copy walks columns. */
            uint32_t cols = 0u, rows = 0u;
            if (mglXfbMatrixShape(field->gl_type, &cols, &rows)) {
                if (cols == 0u || rows == 0u ||
                    cols * rows != layout->component_count) {
                    return false;
                }
                field->matrix_columns = (uint8_t)cols;
                field->matrix_rows = (uint8_t)rows;
            } else if (layout->component_count > 4u) {
                return false;
            }
        }
        if (getenv("MGL_TRACE_XFB")) {
            fprintf(stderr,
                    "MGL XFB FIELD '%s' type=0x%x comps=%u srcOff=%u cols=%u rows=%u\n",
                    name ? name : "?", (unsigned)field->gl_type,
                    (unsigned)field->component_count,
                    (unsigned)field->source_offset,
                    (unsigned)field->matrix_columns,
                    (unsigned)field->matrix_rows);
        }
        const uint32_t comp_bytes =
            (field->gl_type == GL_DOUBLE || field->gl_type == GL_DOUBLE_VEC2 ||
             field->gl_type == GL_DOUBLE_VEC3 ||
             field->gl_type == GL_DOUBLE_VEC4)
                ? (uint32_t)sizeof(double)
                : (uint32_t)sizeof(uint32_t);
        const uint32_t end =
            (layout->component_offset + layout->component_count) * comp_bytes;
        if (end > out->buffer_stride[layout->buffer_index]) {
            out->buffer_stride[layout->buffer_index] = end;
        }
    }
    return true;
}

extern "C" bool mglXfbPlanVsBufferDest(uint32_t record_count, uint32_t stride,
                                       int has_buffer, int64_t slot_offset,
                                       uint64_t session_offset,
                                       uint64_t visible_bytes,
                                       MGLXfbVsBufferDest *out)
{
    if (!out) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    if (!has_buffer || slot_offset < 0 || stride == 0u) {
        out->skip = 1u;
        return true;
    }
    if (session_offset >= visible_bytes) {
        out->skip = 1u;
        return true;
    }
    const uint64_t capacity = (visible_bytes - session_offset) / stride;
    uint64_t written = record_count < capacity ? record_count : capacity;
    if (written == 0u || written > UINT32_MAX / stride) {
        out->skip = 1u;
        return true;
    }
    const uint64_t dest = (uint64_t)slot_offset + session_offset;
    if (dest > UINT32_MAX) {
        out->skip = 1u;
        return true;
    }
    out->written_records = (uint32_t)written;
    out->written_bytes = (uint32_t)written * stride;
    out->destination_offset = (uint32_t)dest;
    return true;
}

extern "C" bool mglXfbPlanVsBufferDestOrUnbacked(uint32_t record_count,
                                                uint32_t stride, int has_metal,
                                                int64_t slot_offset,
                                                uint64_t session_offset,
                                                uint64_t visible_bytes,
                                                MGLXfbVsBufferDest *out)
{
    if (has_metal && slot_offset >= 0) {
        return mglXfbPlanVsBufferDest(record_count, stride, 1, slot_offset,
                                      session_offset, visible_bytes, out);
    }
    if (!out) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    if (record_count == 0u || stride == 0u ||
        record_count > UINT32_MAX / stride) {
        out->skip = 1u;
        return true;
    }
    out->written_records = record_count;
    out->written_bytes = record_count * stride;
    out->destination_offset = 0u;
    return true;
}

extern "C" uint32_t mglXfbPackVsRecords(const MGLXfbVsPlan *plan, uint32_t buffer,
                                        const void *src, uint64_t src_offset,
                                        uint32_t src_stride,
                                        uint32_t record_count, void *dst,
                                        uint32_t dst_stride)
{
    if (!plan || !src || !dst || src_stride == 0u || dst_stride == 0u ||
        buffer >= plan->buffer_count) {
        return 0u;
    }
    const uint8_t *in = (const uint8_t *)src + src_offset;
    uint8_t *out = (uint8_t *)dst;
    for (uint32_t record = 0u; record < record_count; record++) {
        const uint8_t *src_record = in + (uint64_t)record * src_stride;
        uint8_t *dst_record = out + (uint64_t)record * dst_stride;
        for (uint32_t varying = 0u; varying < plan->field_count; varying++) {
            const MGLXfbVsField *field = &plan->fields[varying];
            if (field->buffer_index != buffer || !field->has_source) {
                continue;
            }
            const uint32_t dst_elem =
                (field->gl_type == GL_DOUBLE ||
                 field->gl_type == GL_DOUBLE_VEC2 ||
                 field->gl_type == GL_DOUBLE_VEC3 ||
                 field->gl_type == GL_DOUBLE_VEC4)
                    ? (uint32_t)sizeof(double)
                    : (uint32_t)sizeof(uint32_t);
            if (field->matrix_columns > 1u) {
                /* Column-major record: rows floats per 16-byte slot. */
                const uint32_t row_bytes =
                    (uint32_t)field->matrix_rows * dst_elem;
                for (uint32_t c = 0u; c < field->matrix_columns; c++) {
                    const uint32_t dst_off =
                        (field->component_offset +
                         c * (uint32_t)field->matrix_rows) *
                        dst_elem;
                    /* AUDIT-041: do not write past the destination record. */
                    if (dst_off >= dst_stride ||
                        row_bytes > dst_stride - dst_off) {
                        continue;
                    }
                    memcpy(dst_record + dst_off,
                           src_record + field->source_offset + c * 16u,
                           row_bytes);
                }
                continue;
            }
            const uint32_t field_bytes = field->component_count * dst_elem;
            const uint32_t dst_off = field->component_offset * dst_elem;
            if (dst_off >= dst_stride || field_bytes > dst_stride - dst_off) {
                continue;
            }
            mglTessPackXFBFieldFromCarrier(
                field->gl_type, src_record + field->source_offset,
                dst_record + dst_off, field_bytes);
        }
    }
    return record_count;
}

extern "C" bool mglTessRunCaptureSession(void *capture, const uint32_t *params,
                                         const MGLTessCaptureSessionHostOps *ops) {
    if (!capture || !params || !ops || !ops->ctx || !ops->renderer ||
        !ops->mark_dirty_all || !ops->process_gl_state ||
        !ops->encoder_has_current || !ops->bind_capture_slots ||
        !ops->set_capture_active) {
        return false;
    }
    ops->set_capture_active(ops->renderer, 1);
    for (int pass = 0; pass < 2; ++pass) {
        ops->mark_dirty_all(ops->ctx);
        const int process_ok = ops->process_gl_state(ops->renderer);
        const int enc = ops->encoder_has_current(ops->renderer);
        if (!mglTessCaptureSessionHostReady(process_ok, enc)) {
            ops->set_capture_active(ops->renderer, 0);
            return false;
        }
        ops->bind_capture_slots(ops->renderer, capture, params);
    }
    return true;
}

namespace {

static int vertex_capture_ops_ready(const MGLTessVertexCaptureHostOps *ops)
{
    return ops && ops->renderer && ops->bind_mtl_program && ops->create_buffer &&
           ops->mark_dirty_all && ops->process_gl_state &&
           ops->encoder_has_current && ops->bind_capture_slots &&
           ops->set_capture_active && ops->encoder_owner &&
           ops->mark_cb_has_work && ops->end_render_encoding;
}

static bool run_vertex_capture_session(GLMContext ctx, void *capture,
                                       const uint32_t *params,
                                       const MGLTessVertexCaptureHostOps *ops)
{
    MGLTessCaptureSessionHostOps session = {
        .ctx = ctx,
        .renderer = ops->renderer,
        .mark_dirty_all = ops->mark_dirty_all,
        .process_gl_state = ops->process_gl_state,
        .encoder_has_current = ops->encoder_has_current,
        .bind_capture_slots = ops->bind_capture_slots,
        .set_capture_active = ops->set_capture_active,
    };
    return mglTessRunCaptureSession(capture, params, &session);
}

} // namespace

extern "C" void *mglTessRunVertexCaptureArray(
    GLMContext ctx, GLint first, GLsizei count, GLsizei instanceCount,
    GLuint baseInstance, uint64_t *out_offset,
    const MGLTessVertexCaptureHostOps *ops)
{
    if (out_offset) {
        *out_offset = 0u;
    }
    if (!vertex_capture_ops_ready(ops) || !ctx ||
        !mglTessArrayCaptureInputsOk(first, count, instanceCount)) {
        return nullptr;
    }
    Program *vertexProgram = mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    if (!vertexProgram || !ops->bind_mtl_program(ops->renderer, vertexProgram) ||
        !mglRenderEnsureStageVariantFunction(
            vertexProgram, _VERTEX_SHADER,
            mglShaderVariantKeyMake(MGL_VARIANT_TESS_CAPTURE, 0u), NULL, 0u)) {
        return nullptr;
    }
    MGLTessVertexCapturePlan plan = {};
    if (!mglTessPlanVertexCapture(vertexProgram, (uint32_t)count,
                                  (uint32_t)instanceCount, (uint32_t)first,
                                  baseInstance, &plan)) {
        return nullptr;
    }
    void *capture = ops->create_buffer(ops->renderer, plan.capture_size);
    if (!capture) {
        return nullptr;
    }
    if (!run_vertex_capture_session(ctx, capture, plan.params, ops)) {
        CFRelease(capture);
        return nullptr;
    }
    if (ops->log_gs_diag && mglEnvFlagIsEnabled(MGL_ENV_GS_DIAG)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "MGL GS DIAG capture-draw POINT first=%d count=%d "
                      "instances=%d baseInst=%u stride=%u size=%llu",
                      (int)first, (int)count, (int)instanceCount, baseInstance,
                      (unsigned)plan.capture_stride,
                      (unsigned long long)plan.capture_size);
        ops->log_gs_diag(buf);
    }
    mglTessEncodeCaptureArray(ops->encoder_owner(ops->renderer), (uint32_t)first,
                              (uint32_t)count, (uint32_t)instanceCount,
                              baseInstance);
    ops->mark_cb_has_work(ops->renderer);
    ops->end_render_encoding(ops->renderer);
    ops->set_capture_active(ops->renderer, 0);
    ops->mark_dirty_all(ctx);
    if (out_offset) {
        *out_offset = plan.capture_offset;
    }
    return capture;
}

extern "C" void *mglTessRunVertexCaptureIndexed(
    GLMContext ctx, void *index_mtl, uint64_t index_type, uint64_t index_offset,
    GLsizei count, GLint baseVertex, GLsizei instanceCount, GLuint baseInstance,
    uint32_t maxIndex, uint64_t *out_offset,
    const MGLTessVertexCaptureHostOps *ops)
{
    if (out_offset) {
        *out_offset = 0u;
    }
    if (!vertex_capture_ops_ready(ops) || !ctx || count <= 0 ||
        instanceCount <= 0 || !index_mtl) {
        return nullptr;
    }
    Program *vertexProgram = mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    if (!vertexProgram || !ops->bind_mtl_program(ops->renderer, vertexProgram) ||
        !mglRenderEnsureStageVariantFunction(
            vertexProgram, _VERTEX_SHADER,
            mglShaderVariantKeyMake(MGL_VARIANT_TESS_CAPTURE, 0u), NULL, 0u)) {
        return nullptr;
    }
    MGLTessVertexCapturePlan plan = {};
    if (!mglTessPlanVertexCapture(vertexProgram, maxIndex + 1u,
                                  (uint32_t)instanceCount, 0u, baseInstance,
                                  &plan)) {
        return nullptr;
    }
    void *capture = ops->create_buffer(ops->renderer, plan.capture_size);
    if (!capture) {
        return nullptr;
    }
    if (!run_vertex_capture_session(ctx, capture, plan.params, ops)) {
        CFRelease(capture);
        return nullptr;
    }

    void *sanitizedIndexBuffer = index_mtl;
    uint64_t sanitizedIndexOffset = index_offset;
    uint32_t restartIndex = 0u;
    const int restartEnabled =
        ops->primitive_restart
            ? ops->primitive_restart(ctx, (GLenum)index_type, &restartIndex)
            : 0;
    /* Only a restart index beyond the captured range must be rewritten; one
     * inside it may be a real vertex (patches ignore restart). */
    const int restartOutOfRange = restartEnabled && restartIndex > maxIndex;
    const int contentsReadable =
        (ops->buffer_contents && ops->buffer_contents(index_mtl)) ? 1 : 0;
    MGLTessIndexedCaptureIndexPrep prep = {};
    if (!ops->buffer_length ||
        !mglTessPlanIndexedCaptureIndexPrep(
            (uint32_t)index_type, index_offset, (uint32_t)count,
            ops->buffer_length(index_mtl), contentsReadable,
            restartOutOfRange, restartIndex, &prep)) {
        ops->set_capture_active(ops->renderer, 0);
        CFRelease(capture);
        return nullptr;
    }
    if (prep.need_sanitize && ops->create_buffer_with_bytes &&
        ops->buffer_contents) {
        uint8_t *copy = (uint8_t *)std::malloc((size_t)prep.stream_bytes);
        if (copy) {
            const uint8_t *src =
                (const uint8_t *)ops->buffer_contents(index_mtl) + index_offset;
            if (mglTessSanitizeRestartIndices(copy, src, (uint32_t)count,
                                              (GLenum)index_type,
                                              prep.restart_index)) {
                void *clean = ops->create_buffer_with_bytes(
                    ops->renderer, copy, prep.stream_bytes);
                if (clean) {
                    sanitizedIndexBuffer = clean;
                    sanitizedIndexOffset = 0u;
                }
            }
            std::free(copy);
        }
    }
    void *drawIndexBuffer = sanitizedIndexBuffer;
    uint64_t drawIndexOffset = sanitizedIndexOffset;
    uint64_t mtlIndexType = (uint64_t)prep.mtl_index_type;
    if (prep.need_metal_index_prep && ops->prepare_element_index) {
        uint64_t preparedOffset = sanitizedIndexOffset;
        uint64_t preparedType = mtlIndexType;
        void *prepared = ops->prepare_element_index(
            ops->renderer, sanitizedIndexBuffer, (GLenum)index_type,
            &preparedOffset, &preparedType);
        if (prepared) {
            drawIndexBuffer = prepared;
            drawIndexOffset = preparedOffset;
            mtlIndexType = preparedType;
        }
    }
    mglTessEncodeCaptureIndexed(
        ops->encoder_owner(ops->renderer), drawIndexBuffer, (uint32_t)mtlIndexType,
        drawIndexOffset, (uint32_t)count, (int32_t)baseVertex,
        (uint32_t)instanceCount, baseInstance);
    if (sanitizedIndexBuffer != index_mtl) {
        CFRelease(sanitizedIndexBuffer);
    }
    ops->mark_cb_has_work(ops->renderer);
    ops->end_render_encoding(ops->renderer);
    ops->set_capture_active(ops->renderer, 0);
    ops->mark_dirty_all(ctx);
    if (out_offset) {
        *out_offset = plan.capture_offset;
    }
    return capture;
}


#include "mgl_air_tess_abi.h"

extern "C" Program *mglResolveProgramForStageFromState(GLMContext ctx, int stage);
extern "C" Buffer *getElementBuffer(GLMContext ctx);
extern "C" void mglRecordActivePrimitiveQueryDraw(GLMContext ctx, GLuint64 generated,
                                                  GLuint64 written);

extern "C" bool mglGeometryGatherIndices(const uint8_t *indexBytes,
                                         GLenum indexType, GLsizei count,
                                         int32_t baseVertex, bool restartEnabled,
                                         uint32_t restartIndex,
                                         uint32_t inputVertices,
                                         uint32_t **outGather,
                                         uint32_t *outGatherCount,
                                         uint32_t *outPrimitiveCount,
                                         uint32_t *outMaxIndex)
{
    if (!outGather || !outGatherCount || !outPrimitiveCount || !outMaxIndex) {
        return false;
    }
    const uint32_t elemBytes = mglRenderGLIndexElementSize((uint64_t)indexType);
    if (elemBytes == 0u || count <= 0 ||
        (uint64_t)elemBytes > UINT64_MAX / (uint64_t)(uint32_t)count) {
        return false;
    }
    const uint64_t bytesLen = (uint64_t)elemBytes * (uint64_t)(uint32_t)count;
    MGLRenderGeometryGatherResult result = {0};
    if (mglRenderGeometryGatherIndices(
            indexBytes, elemBytes, (uint32_t)count, bytesLen,
            restartEnabled ? 1 : 0, restartIndex, inputVertices, &result) != 0) {
        return false;
    }
    /* DrawElements*BaseVertex: Metal [[vertex_id]] / capture slots are
     * index+baseVertex.  Gather must use the same address space so compact /
     * TCS lookups hit the VS capture records. */
    if (baseVertex != 0 && result.gather && result.gather_count > 0u) {
        uint32_t newMax = 0u;
        for (uint32_t i = 0u; i < result.gather_count; i++) {
            const int64_t v =
                (int64_t)result.gather[i] + (int64_t)baseVertex;
            if (v < 0) {
                free(result.gather);
                return false;
            }
            result.gather[i] = (uint32_t)v;
            if ((uint32_t)v > newMax) {
                newMax = (uint32_t)v;
            }
        }
        result.max_index = newMax;
    }
    *outGather = result.gather;
    *outGatherCount = result.gather_count;
    *outPrimitiveCount = result.primitive_count;
    *outMaxIndex = result.max_index;
    return true;
}

/* Pack captured VS records into bound XFB buffers.  capture_pitch is the
 * per-instance record count in the capture buffer (draw count for arrays,
 * maxIndex+1 for indexed).  draw_to_record maps a draw-order vertex index to
 * a capture record index within the instance; NULL means identity. */
static int mglXfbFinishVsOnlyCapture(GLMContext ctx, GLenum mode, GLsizei count,
                                     GLsizei instanceCount,
                                     const MGLXfbVsPlan *plan, void *capture,
                                     uint64_t captureOffset,
                                     uint32_t capture_pitch,
                                     const uint32_t *draw_to_record,
                                     void *(*buffer_contents)(void *buffer),
                                     void (*dispatch_error)(GLMContext ctx,
                                                            const char *where,
                                                            GLenum err))
{
    TransformFeedback *xfb = ctx->active_state->transform_feedback;
    const uint8_t *captureBytes =
        (const uint8_t *)buffer_contents(capture);
    const uint32_t vpp = mglXfbVerticesPerPrimitive(xfb->primitive_mode);
    const uint32_t primsPerInstance =
        mglXfbVsDecompose(mode, (uint32_t)count, NULL);
    const uint64_t primsTotal64 =
        (uint64_t)primsPerInstance * (uint64_t)(uint32_t)instanceCount;
    if (!captureBytes || capture_pitch == 0u ||
        !mglXfbRecordCountFits(primsTotal64 * vpp)) {
        CFRelease(capture);
        return 1;
    }
    const uint32_t primsTotal = (uint32_t)primsTotal64;

    /* GL 4.6 §13.3.2: a primitive that does not fit in every bound buffer
     * is recorded in none of them. */
    MGLXfbVsBufferDest dests[MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS] = {};
    uint32_t primsWritten = primsTotal;
    for (GLuint buffer = 0u; buffer < plan->buffer_count; buffer++) {
        if (plan->buffer_stride[buffer] == 0u) {
            continue;
        }
        BufferBaseTarget *slot =
            &ctx->active_state
                 ->buffer_base[_TRANSFORM_FEEDBACK_BUFFER]
                 .buffers[buffer];
        BufferMap map = {0};
        map.buf = slot->buf;
        map.offset = slot->offset;
        map.size = slot->size;
        uint64_t visible =
            slot->buf ? mglBufferMapVisibleBackingBytes(
                            &map, slot->buf->size > 0 ? (size_t)slot->buf->size
                                                     : 0u)
                      : 0u;
        uint64_t sessionOffset = mglXfbSessionOffsetOr(
            (uint64_t)xfb->buffer_write_offsets[buffer], visible);
        MGLXfbVsBufferDest *dest = &dests[buffer];
        if (!mglXfbPlanVsBufferDest(primsTotal * vpp,
                                    plan->buffer_stride[buffer],
                                    slot->buf != NULL, slot->offset,
                                    sessionOffset, visible, dest) ||
            dest->skip) {
            primsWritten = 0u;
        } else if (dest->written_records / vpp < primsWritten) {
            primsWritten = dest->written_records / vpp;
        }
    }

    const uint32_t recordsWritten = primsWritten * vpp;
    uint8_t *gathered = NULL;
    uint32_t *order = NULL;
    if (recordsWritten > 0u) {
        gathered = (uint8_t *)malloc((size_t)recordsWritten *
                                     plan->capture_stride);
        order = (uint32_t *)malloc((size_t)primsPerInstance * vpp *
                                   sizeof(uint32_t));
        if (!gathered || !order) {
            free(gathered);
            free(order);
            if (dispatch_error) {
                dispatch_error(ctx, "vertexTransformFeedback",
                               (GLenum)mglRenderErrorOutOfMemory());
            }
            CFRelease(capture);
            return 1;
        }
        mglXfbVsDecompose(mode, (uint32_t)count, order);
        const uint32_t perInstance = primsPerInstance * vpp;
        for (uint32_t r = 0u; r < recordsWritten; r++) {
            const uint32_t drawIdx = order[r % perInstance];
            const uint32_t recordIdx =
                draw_to_record ? draw_to_record[drawIdx] : drawIdx;
            const uint64_t src =
                (uint64_t)(r / perInstance) * (uint64_t)capture_pitch +
                (uint64_t)recordIdx;
            memcpy(gathered + (size_t)r * plan->capture_stride,
                   captureBytes + captureOffset + src * plan->capture_stride,
                   plan->capture_stride);
        }
        free(order);
    }

    for (GLuint buffer = 0u; recordsWritten > 0u && buffer < plan->buffer_count;
         buffer++) {
        if (plan->buffer_stride[buffer] == 0u) {
            continue;
        }
        BufferBaseTarget *slot =
            &ctx->active_state
                 ->buffer_base[_TRANSFORM_FEEDBACK_BUFFER]
                 .buffers[buffer];
        const uint32_t writtenBytes =
            recordsWritten * plan->buffer_stride[buffer];
        uint8_t *packed = (uint8_t *)calloc(1u, writtenBytes);
        if (!packed) {
            free(gathered);
            if (dispatch_error) {
                dispatch_error(ctx, "vertexTransformFeedback",
                               (GLenum)mglRenderErrorOutOfMemory());
            }
            CFRelease(capture);
            return 1;
        }
        const uint32_t destinationOffset = dests[buffer].destination_offset;
        /* GL 4.6 §11.1.2.1: gl_SkipComponents leave buffer contents
         * unmodified, so pack over the existing bytes. */
        {
            const uint8_t *existing = NULL;
            MGLRenderBufferInfo existingInfo = {0};
            const bool shadowNewer = slot->buf->cpu_shadow_pending ||
                (slot->buf->data.dirty_bits & DIRTY_BUFFER_DATA);
            if (!shadowNewer && mglBufferMtl(slot->buf) &&
                mglRenderGetBufferInfo(mglBufferMtl(slot->buf),
                                       &existingInfo) == 0 &&
                destinationOffset + writtenBytes <= existingInfo.length) {
                existing = (const uint8_t *)buffer_contents(
                    mglBufferMtl(slot->buf));
            }
            if (existing) {
                memcpy(packed, existing + destinationOffset, writtenBytes);
            } else if (slot->buf->data.buffer_data &&
                       (size_t)slot->buf->size >=
                           destinationOffset + writtenBytes) {
                memcpy(packed,
                       (const uint8_t *)slot->buf->data.buffer_data +
                           destinationOffset,
                       writtenBytes);
            }
        }
        mglXfbPackVsRecords(plan, buffer, gathered, 0u, plan->capture_stride,
                            recordsWritten, packed,
                            plan->buffer_stride[buffer]);
        mglRendererBufferSubData(ctx, slot->buf, destinationOffset, writtenBytes,
                                 packed);
        if (mglBufferMtl(slot->buf)) {
            MGLRenderBufferInfo liveInfo = {0};
            if (mglRenderGetBufferInfo(mglBufferMtl(slot->buf), &liveInfo) ==
                    0 &&
                destinationOffset + writtenBytes <= liveInfo.length) {
                uint8_t *liveBase =
                    (uint8_t *)buffer_contents(mglBufferMtl(slot->buf));
                if (liveBase) {
                    memcpy(liveBase + destinationOffset, packed, writtenBytes);
                }
            }
        }
        if (slot->buf->data.buffer_data &&
            (size_t)slot->buf->size >= destinationOffset + writtenBytes) {
            memcpy((uint8_t *)slot->buf->data.buffer_data + destinationOffset,
                   packed, writtenBytes);
        }
        mglRenderMarkBufferCPUWrite(slot->buf, (int64_t)destinationOffset,
                                    (int64_t)writtenBytes);
        free(packed);
        xfb->buffer_write_offsets[buffer] = mglXfbAdvanceWriteOffset(
            xfb->buffer_write_offsets[buffer], (uint64_t)writtenBytes);
    }
    free(gathered);

    xfb->primitives_generated += (GLuint64)primsTotal;
    xfb->primitives_written += (GLuint64)primsWritten;
    mglRecordActivePrimitiveQueryDraw(ctx, (GLuint64)primsTotal,
                                      (GLuint64)primsWritten);
    ctx->active_state->dirty_bits = DIRTY_ALL;
    CFRelease(capture);
    /* VS-only capture is not rasterizer_discard: GL 4.6 §13.2 still emits
     * fragments unless discard is enabled. */
    if (ctx->active_state->caps.rasterizer_discard) {
        return 1;
    }
    xfb->vs_capture_replay = GL_TRUE;
    return 0;
}

static bool mglXfbVsOnlyDrawPrelude(GLMContext ctx, GLenum mode, GLsizei count,
                                    GLsizei instanceCount,
                                    const MGLXfbVsDrawHostOps *ops,
                                    MGLXfbVsPlan *planOut)
{
    if (!ops || !ops->renderer || !ops->flush_command_buffer ||
        !ops->buffer_contents || !ops->mark_cb_has_work || !planOut) {
        return false;
    }
    if (!ctx || count <= 0 || instanceCount <= 0) {
        return false;
    }
    TransformFeedback *xfb = ctx->active_state->transform_feedback;
    if (!xfb || !xfb->active || xfb->paused) {
        return false;
    }
    if (!mglXfbPrimitiveModeAccepts(xfb->primitive_mode, mode)) {
        return false;
    }
    Program *program =
        mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    memset(planOut, 0, sizeof(*planOut));
    return mglXfbPlanVsCapture(program, planOut);
}

extern "C" int mglXfbRunVsOnlyDraw(GLMContext ctx, GLenum mode, GLint first,
                                   GLsizei count, GLsizei instanceCount,
                                   GLuint baseInstance,
                                   const MGLXfbVsDrawHostOps *ops)
{
    if (!ops || !ops->capture_vs_positions || first < 0) {
        return 0;
    }
    MGLXfbVsPlan plan = {0};
    if (!mglXfbVsOnlyDrawPrelude(ctx, mode, count, instanceCount, ops,
                                 &plan)) {
        return 0;
    }

    uint64_t captureOffset = 0u;
    void *capture = ops->capture_vs_positions(ops->renderer, ctx, first, count,
                                              instanceCount, baseInstance,
                                              &captureOffset);
    if (!capture) {
        return 0;
    }
    ops->mark_cb_has_work(ops->renderer);
    ops->flush_command_buffer(ops->renderer, 1);
    return mglXfbFinishVsOnlyCapture(ctx, mode, count, instanceCount, &plan,
                                     capture, captureOffset, (uint32_t)count,
                                     NULL, ops->buffer_contents,
                                     ops->dispatch_error);
}

static bool mglXfbReadDrawIndex(const uint8_t *bytes, GLenum indexType,
                                uint32_t drawIdx, uint32_t *outIndex)
{
    if (!bytes || !outIndex) {
        return false;
    }
    switch (indexType) {
        case GL_UNSIGNED_BYTE:
            *outIndex = bytes[drawIdx];
            return true;
        case GL_UNSIGNED_SHORT:
            *outIndex = ((const uint16_t *)(const void *)bytes)[drawIdx];
            return true;
        case GL_UNSIGNED_INT:
            *outIndex = ((const uint32_t *)(const void *)bytes)[drawIdx];
            return true;
        default:
            return false;
    }
}

extern "C" int mglXfbRunVsOnlyDrawElements(GLMContext ctx, GLenum mode,
                                           GLsizei count, GLenum indexType,
                                           uint64_t index_offset,
                                           GLint baseVertex,
                                           GLsizei instanceCount,
                                           GLuint baseInstance, void *index_mtl,
                                           const MGLXfbVsDrawHostOps *ops)
{
    if (!ops || !ops->capture_vs_indexed || !index_mtl) {
        return 0;
    }
    MGLXfbVsPlan plan = {0};
    if (!mglXfbVsOnlyDrawPrelude(ctx, mode, count, instanceCount, ops,
                                 &plan)) {
        return 0;
    }

    const uint8_t *indexBytes =
        (const uint8_t *)ops->buffer_contents(index_mtl);
    if (!indexBytes) {
        return 0;
    }
    indexBytes += index_offset;
    uint32_t *draw_to_record =
        (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    if (!draw_to_record) {
        if (ops->dispatch_error) {
            ops->dispatch_error(ctx, "vertexTransformFeedback",
                                (GLenum)mglRenderErrorOutOfMemory());
        }
        return 1;
    }
    uint32_t maxIndex = 0u;
    for (GLsizei i = 0; i < count; i++) {
        uint32_t idx = 0u;
        if (!mglXfbReadDrawIndex(indexBytes, indexType, (uint32_t)i, &idx)) {
            free(draw_to_record);
            return 0;
        }
        const int64_t attrib = (int64_t)idx + (int64_t)baseVertex;
        if (attrib < 0) {
            free(draw_to_record);
            return 0;
        }
        draw_to_record[i] = (uint32_t)attrib;
        if ((uint32_t)attrib > maxIndex) {
            maxIndex = (uint32_t)attrib;
        }
    }

    uint64_t captureOffset = 0u;
    void *capture = ops->capture_vs_indexed(
        ops->renderer, ctx, index_mtl, indexType, index_offset, count,
        baseVertex, instanceCount, baseInstance, maxIndex, &captureOffset);
    if (!capture) {
        free(draw_to_record);
        return 0;
    }
    ops->mark_cb_has_work(ops->renderer);
    ops->flush_command_buffer(ops->renderer, 1);
    const int result = mglXfbFinishVsOnlyCapture(
        ctx, mode, count, instanceCount, &plan, capture, captureOffset,
        maxIndex + 1u, draw_to_record, ops->buffer_contents,
        ops->dispatch_error);
    free(draw_to_record);
    return result;
}

extern "C" int mglTessRunPatchDraw(GLMContext ctx, GLenum *mode, GLint first,
                                   GLsizei count, GLenum indexType,
                                   const void *indices, GLint baseVertex,
                                   GLsizei instanceCount, GLuint baseInstance,
                                   const char *label,
                                   const MGLTessPatchDrawHostOps *ops)
{
    if (!ops || !ops->renderer || !mode || !ctx) {
        return 0;
    }
#define TESS_NEED(fn) if (!ops->fn) return 0
    TESS_NEED(bind_mtl_program);
    TESS_NEED(capture_array);
    TESS_NEED(capture_indexed);
    TESS_NEED(process_buffer);
    TESS_NEED(flush_command_buffer);
    TESS_NEED(mark_cb_has_work);
    TESS_NEED(create_buffer);
    TESS_NEED(create_buffer_with_bytes);
    TESS_NEED(buffer_contents);
    TESS_NEED(cached_default_factors);
    TESS_NEED(native_factor_buffer);
    TESS_NEED(dispatch_tcs);
    TESS_NEED(dispatch_air_tes);
    TESS_NEED(dispatch_air_tes_vertex);
    TESS_NEED(process_gl_state);
    TESS_NEED(encoder_has_current);
    TESS_NEED(raster_empty);
    TESS_NEED(fully_culled);
    TESS_NEED(apply_polygon_offset);
    TESS_NEED(end_render_encoding);
    TESS_NEED(clear_native_copybacks);
    TESS_NEED(flush_native_copybacks);
    TESS_NEED(begin_native_tes);
    TESS_NEED(end_native_tes);
    TESS_NEED(reset_tess_draw_state);
    TESS_NEED(set_tess_vertex_capture);
    TESS_NEED(set_control_point_index_buffer);
    TESS_NEED(adopt_capture_as_tcs_output);
    TESS_NEED(set_current_factors);
    TESS_NEED(get_tess_vertex_capture);
    TESS_NEED(get_tcs_output);
    TESS_NEED(get_current_factors);
    TESS_NEED(get_tcs_patch_out);
    TESS_NEED(get_control_point_index);
    TESS_NEED(encoder_owner);
    TESS_NEED(get_tcs_out_vertices);
    TESS_NEED(get_tcs_output_stride);
    TESS_NEED(get_tess_capture_offset);
    TESS_NEED(get_tess_instance_records);
    TESS_NEED(get_tess_indexed_draw);
    TESS_NEED(native_primitive_count);
    TESS_NEED(record_primitive_query);
#undef TESS_NEED

    Program *tcsProgram =
        mglResolveProgramForStageFromState(ctx, _TESS_CONTROL_SHADER);
    Program *tesProgram =
        mglResolveProgramForStageFromState(ctx, _TESS_EVALUATION_SHADER);
    Program *gsProgram =
        mglResolveProgramForStageFromState(ctx, _GEOMETRY_SHADER);
    MGLTessDrawPathPlan path = {};  /* C++: {} value-init (first member is an enum) */
    if (!mglTessPlanDrawPath(ctx, *mode, count, instanceCount, tcsProgram,
                             tesProgram, gsProgram, indexType, label, &path)) {
        return 0;
    }
    if (path.classify == MGL_TESS_DRAW_NOT_APPLICABLE) {
        return 0;
    }
    if (path.classify != MGL_TESS_DRAW_ACTIVE) {
        return 1;
    }
    if (mgl_env_flag_enabled("MGL_TESS_PATH_TRACE")) {
        fprintf(stderr,
                "MGL TESS path native=%u air=%u exec=%d capture=%d has_tcs=%u "
                "has_tes=%u\n",
                path.native_ok, path.air_tes, (int)path.exec,
                (int)path.capture, path.has_tcs, path.has_tes);
    }
    if (!path.has_tcs) {
        tcsProgram = NULL;
    }
    if (!path.has_tes) {
        tesProgram = NULL;
    }

    if (tcsProgram && tcsProgram->dirty_bits) {
        (void)ops->bind_mtl_program(ops->renderer, tcsProgram);
    }
    if (tesProgram && tesProgram->dirty_bits) {
        (void)ops->bind_mtl_program(ops->renderer, tesProgram);
    }

    const int airTES = path.air_tes != 0u;
    int nativeTES = path.native_ok != 0u;

    Program *vertexProgram =
        mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    MGLAIRTessDrawContract contract;
    mglTessFillDrawContract(&contract, ctx, tcsProgram, tesProgram,
                            vertexProgram, first, count, indexType, indices,
                            baseVertex, instanceCount, baseInstance);
    GLuint patchVertices = contract.patch_vertices;
    GLuint patchCount = contract.patch_count;
    const bool restartEnabled = contract.primitive_restart != 0u;
    const uint32_t restartIndex = contract.restart_index;

    ops->reset_tess_draw_state(ops->renderer);

    if (path.capture == MGL_TESS_CAPTURE_INDEXED_COMPACT) {
        int sparseCompactOk = 0;
        Buffer *ebo = getElementBuffer(ctx);
        if (ebo && ops->process_buffer(ops->renderer, ebo) &&
            mglBufferMtl(ebo)) {
            void *eboMetal = mglBufferMtl(ebo);
            const uint64_t indexOffsetBytes = (uint64_t)(uintptr_t)indices;
            const uint8_t *indexBytes = mglElementIndexSourceForDraw(
                ebo, eboMetal, indexType, indexOffsetBytes, count);
            uint32_t *gatherArray = NULL;
            uint32_t gatherCount = 0u;
            uint32_t gatherPrimitives = 0u;
            uint32_t gatherMaxIndex = 0u;
            if (indexBytes &&
                mglGeometryGatherIndices(indexBytes, indexType, count,
                                         baseVertex, restartEnabled,
                                         restartIndex, patchVertices,
                                         &gatherArray, &gatherCount,
                                         &gatherPrimitives, &gatherMaxIndex) &&
                gatherCount > 0u && gatherPrimitives > 0u) {
                uint64_t captureOffset = 0u;
                void *sparseCapture = ops->capture_indexed(
                    ops->renderer, ctx, eboMetal, indexType, indexOffsetBytes,
                    count, baseVertex, instanceCount, baseInstance,
                    gatherMaxIndex, &captureOffset);
                Program *captureVS =
                    mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
                MGLTessVertexCapturePlan compactPlan = {0};
                const GLsizei instCount =
                    instanceCount > 0 ? instanceCount : 1;
                const uint32_t sparseRecords = gatherMaxIndex + 1u;
                if (sparseCapture &&
                    mglTessPlanVertexCapture(captureVS, gatherCount,
                                             (uint32_t)instCount, 0u, 0u,
                                             &compactPlan)) {
                    const uint32_t captureStride = compactPlan.capture_stride;
                    const uint64_t continuousSize = compactPlan.capture_size;
                    ops->mark_cb_has_work(ops->renderer);
                    ops->flush_command_buffer(ops->renderer, 1);
                    const uint8_t *sparseBytes =
                        (const uint8_t *)ops->buffer_contents(sparseCapture);
                    void *continuous =
                        ops->create_buffer(ops->renderer, continuousSize);
                    uint8_t *continuousBytes =
                        continuous
                            ? (uint8_t *)ops->buffer_contents(continuous)
                            : NULL;
                    if (sparseBytes && continuousBytes &&
                        mglTessCompactSparseCapture(
                            sparseBytes, captureOffset, sparseRecords,
                            captureStride, gatherArray, gatherCount,
                            (uint32_t)instCount, continuousBytes,
                            continuousSize)) {
                        ops->set_tess_vertex_capture(ops->renderer, continuous,
                                                     0u, gatherCount, 0);
                        CFRelease(continuous);
                        continuous = NULL;
                        patchCount = gatherPrimitives;
                        mglTessApplyGatherToContract(&contract, gatherCount,
                                                     gatherPrimitives);
                        sparseCompactOk = 1;
                    }
                    if (continuous) {
                        CFRelease(continuous);
                    }
                }
                free(gatherArray);
            } else {
                free(gatherArray);
            }
        }
        if (!sparseCompactOk) {
            if (ops->log_error) {
                ops->log_error(
                    "MGL TESS ERROR: indexed TCS sparse capture failed");
            }
            if (ops->dispatch_error) {
                ops->dispatch_error(ctx, label ? label : "tessellationDraw",
                                    (GLenum)mglRenderErrorInvalidOperation());
            }
            ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
            ctx->active_state->dirty_bits = DIRTY_ALL;
            return 1;
        }
    } else if (path.capture == MGL_TESS_CAPTURE_INDEXED_GATHER) {
        Buffer *ebo = getElementBuffer(ctx);
        if (!ebo || !ops->process_buffer(ops->renderer, ebo) ||
            !mglBufferMtl(ebo)) {
            nativeTES = 0;
        } else {
            void *eboMetal = mglBufferMtl(ebo);
            const uint64_t indexOffsetBytes = (uint64_t)(uintptr_t)indices;
            const uint8_t *indexBytes = mglElementIndexSourceForDraw(
                ebo, eboMetal, indexType, indexOffsetBytes, count);
            uint32_t *gatherArray = NULL;
            uint32_t gatherCount = 0u;
            uint32_t gatherPrimitives = 0u;
            uint32_t gatherMaxIndex = 0u;
            if (!indexBytes ||
                !mglGeometryGatherIndices(indexBytes, indexType, count,
                                          baseVertex, restartEnabled,
                                          restartIndex, patchVertices,
                                          &gatherArray, &gatherCount,
                                          &gatherPrimitives,
                                          &gatherMaxIndex)) {
                nativeTES = 0;
            } else {
                void *gatherBuf = ops->create_buffer_with_bytes(
                    ops->renderer, gatherArray,
                    (uint64_t)gatherCount * 4u);
                free(gatherArray);
                if (!gatherBuf) {
                    nativeTES = 0;
                } else {
                    uint64_t captureOffset = 0u;
                    void *capture = ops->capture_indexed(
                        ops->renderer, ctx, eboMetal, indexType,
                        indexOffsetBytes, count, baseVertex, instanceCount,
                        baseInstance, gatherMaxIndex, &captureOffset);
                    if (!capture) {
                        CFRelease(gatherBuf);
                        nativeTES = 0;
                    } else {
                        ops->set_tess_vertex_capture(
                            ops->renderer, capture, captureOffset,
                            (uint64_t)gatherMaxIndex + 1u, 1);
                        CFRelease(capture);
                        capture = NULL;
                        ops->set_control_point_index_buffer(ops->renderer,
                                                            gatherBuf);
                        CFRelease(gatherBuf);
                        gatherBuf = NULL;
                        patchCount = gatherPrimitives;
                        contract.patch_count = patchCount;
                    }
                }
            }
        }
    } else if (path.capture == MGL_TESS_CAPTURE_ARRAY) {
        uint64_t captureOffset = 0u;
        void *capture =
            ops->capture_array(ops->renderer, ctx, first, count, instanceCount,
                               baseInstance, &captureOffset);
        if (!capture) {
            nativeTES = 0;
        } else {
            ops->set_tess_vertex_capture(ops->renderer, capture, captureOffset,
                                         (uint64_t)count, 0);
            CFRelease(capture);
            capture = NULL;
        }
    }

    if (nativeTES && !tcsProgram) {
        void *tessVertexCaptureBuffer =
            ops->get_tess_vertex_capture(ops->renderer);
        ops->adopt_capture_as_tcs_output(ops->renderer,
                                         contract.per_vertex_out_stride,
                                         patchVertices);
        void *tessFactorBuffer = ops->cached_default_factors(
            ops->renderer, ctx, patchCount);
        ops->set_current_factors(ops->renderer, tessFactorBuffer);
        if (!mglTessKeepNativeTESOnly(nativeTES ? 1 : 0, 0,
                                      tessVertexCaptureBuffer ? 1 : 0,
                                      tessFactorBuffer ? 1 : 0)) {
            nativeTES = 0;
        }
    }

    if (path.need_default_factors) {
        uint64_t factorPatchCount = 0u;
        if (__builtin_mul_overflow((uint64_t)patchCount,
                                   (uint64_t)instanceCount,
                                   &factorPatchCount) ||
            factorPatchCount > UINT32_MAX) {
            return 1;
        }
        void *tessFactorBuffer = ops->cached_default_factors(
            ops->renderer, ctx, (uint32_t)factorPatchCount);
        ops->set_current_factors(ops->renderer, tessFactorBuffer);
    }

    if (path.need_tcs) {
        if (!ops->dispatch_tcs(ops->renderer, ctx, tcsProgram, &contract)) {
            ctx->active_state->dirty_bits = DIRTY_ALL;
            ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
            return 1;
        }
    }

    void *tcsOutputBuffer = ops->get_tcs_output(ops->renderer);
    void *tessFactorBuffer = ops->get_current_factors(ops->renderer);

    if (nativeTES) {
        void *nativeFactors = ops->native_factor_buffer(
            ops->renderer, tessFactorBuffer, tesProgram->tess_gen_mode,
            patchCount);
        if (!mglTessNativeBuffersReady(
                nativeFactors != NULL, tcsOutputBuffer != NULL,
                ops->get_tcs_output_stride(ops->renderer))) {
            if (ops->log_error) {
                ops->log_error("MGL TESS ERROR: invalid native TES buffers");
            }
            if (nativeFactors) {
                CFRelease(nativeFactors);
            }
            if (ops->dispatch_error) {
                ops->dispatch_error(ctx, label ? label : "tessellationDraw",
                                    (GLenum)mglRenderErrorOutOfMemory());
            }
            ctx->active_state->dirty_bits = DIRTY_ALL;
            ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
            return 1;
        }

        ops->begin_native_tes(ops->renderer, tesProgram);
        ops->clear_native_copybacks(ops->renderer);
        ctx->active_state->dirty_bits = DIRTY_ALL;

        const int stateReady = ops->process_gl_state(ops->renderer);
        if (!mglTessNativePipelineReady(
                stateReady, ops->encoder_has_current(ops->renderer))) {
            ops->end_native_tes(ops->renderer);
            ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
            ctx->active_state->dirty_bits = DIRTY_ALL;
            return 1;
        }

        GLenum nativeRasterMode = (GLenum)mglTessNativeRasterDrawMode();
        if (mglTessNativeShouldDraw(ops->raster_empty(ops->renderer),
                                    ops->fully_culled(ops->renderer,
                                                      nativeRasterMode))) {
            ops->apply_polygon_offset(ops->renderer, nativeRasterMode);
            void *tcsPatchOutBuffer = ops->get_tcs_patch_out(ops->renderer);
            uint32_t patchOutStride = mglTessNativePatchOutStride(
                tcsProgram != NULL,
                tcsPatchOutBuffer && tcsProgram
                    ? mglAIRPatchVaryingStride(
                          &tcsProgram->shader_resources_list
                               [_TESS_CONTROL_SHADER][_STAGE_OUTPUT_RES])
                    : 0u);
            MGLTessNativeEncodeState nativeEncode;
            memset(&nativeEncode, 0, sizeof(nativeEncode));
            nativeEncode.encoder_owner = ops->encoder_owner(ops->renderer);
            nativeEncode.tcs_output_buffer = tcsOutputBuffer;
            nativeEncode.native_factors = nativeFactors;
            nativeEncode.control_point_index_buffer =
                ops->get_control_point_index(ops->renderer);
            nativeEncode.tcs_patch_out_buffer = tcsPatchOutBuffer;
            nativeEncode.patch_vertices = patchVertices;
            nativeEncode.patch_count = patchCount;
            nativeEncode.instance_count = (uint32_t)instanceCount;
            nativeEncode.base_instance = baseInstance;
            nativeEncode.tess_gen_mode = (uint32_t)tesProgram->tess_gen_mode;
            nativeEncode.tcs_out_vertices =
                ops->get_tcs_out_vertices(ops->renderer);
            nativeEncode.tcs_output_stride =
                ops->get_tcs_output_stride(ops->renderer);
            nativeEncode.tess_vertex_capture_offset =
                ops->get_tess_capture_offset(ops->renderer);
            nativeEncode.tess_instance_records =
                ops->get_tess_instance_records(ops->renderer);
            nativeEncode.tess_indexed_draw =
                ops->get_tess_indexed_draw(ops->renderer) ? 1u : 0u;
            nativeEncode.patch_out_stride = patchOutStride;
            mglTessEncodeNativePatches(&nativeEncode);
            ops->mark_cb_has_work(ops->renderer);

            GLuint64 primitives = ops->native_primitive_count(
                tessFactorBuffer, tesProgram, patchCount,
                (uint32_t)instanceCount);
            ops->record_primitive_query(ctx, primitives, primitives);
        }

        ops->end_render_encoding(ops->renderer);
        if (!ops->flush_native_copybacks(ops->renderer)) {
            if (ops->log_error) {
                ops->log_error("MGL TESS ERROR: failed to copy isolated native "
                               "TES writable buffer prefixes");
            }
            if (ops->dispatch_error) {
                ops->dispatch_error(ctx, label ? label : "tessellationDraw",
                                    (GLenum)mglRenderErrorOutOfMemory());
            }
        }

        if (nativeFactors) {
            CFRelease(nativeFactors);
            nativeFactors = NULL;
        }
        ops->end_native_tes(ops->renderer);
        ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
        ops->set_control_point_index_buffer(ops->renderer, NULL);
        ctx->active_state->dirty_bits = DIRTY_ALL;
        return 1;
    }

    if (airTES) {
        const int rasterizer_discard =
            ctx && ctx->active_state &&
                    ctx->active_state->caps.rasterizer_discard
                ? 1
                : 0;
        const int needs_partner_cull =
            tesProgram && tesProgram->tess_cull_distance_count > 0u &&
                    mglTessGenModeIsIsolines(
                        (uint32_t)tesProgram->tess_gen_mode) &&
                    !tesProgram->tess_gen_point_mode
                ? 1
                : 0;
        const int air_exec = mglTessSelectAirExec(
            mglTessEvalUsesRenderVertex(tesProgram),
            tesProgram && tesProgram->tess_eval_compute ? 1 : 0,
            path.indexed ? 1 : 0,
            mgl_env_flag_enabled_default_on("MGL_TES_VERTEX_RENDER") ? 1 : 0,
            rasterizer_discard, needs_partner_cull,
            mglTessNativeBlockedByGeometry(gsProgram) ? 1 : 0);
        if (air_exec == MGL_TESS_EXEC_TES_VERTEX) {
            const int dispatched = ops->dispatch_air_tes_vertex(
                ops->renderer, ctx, tesProgram, &contract, patchCount,
                instanceCount, baseInstance);
            if (!dispatched && ops->dispatch_error) {
                ops->dispatch_error(ctx, label ? label : "tessellationDraw",
                                    (GLenum)mglRenderErrorInvalidOperation());
            }
            ctx->active_state->dirty_bits = DIRTY_ALL;
            ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
            return 1;
        }
        if (air_exec == MGL_TESS_EXEC_TES_COMPUTE && tesProgram &&
            tesProgram->tess_eval_compute) {
            const int dispatched = ops->dispatch_air_tes(
                ops->renderer, ctx, tesProgram, &contract, patchCount,
                instanceCount, baseInstance);
            if (!dispatched && ops->dispatch_error) {
                ops->dispatch_error(ctx, label ? label : "tessellationDraw",
                                    (GLenum)mglRenderErrorInvalidOperation());
            }
            ctx->active_state->dirty_bits = DIRTY_ALL;
            ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
            return 1;
        }
        if (ops->log_error) {
            ops->log_error(
                "MGL TESS ERROR: native AIR TES interface unsupported");
        }
        ctx->active_state->dirty_bits = DIRTY_ALL;
        ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
        return 1;
    }

    if (tesProgram) {
        if (ops->log_error) {
            ops->log_error("MGL TESS ERROR: Metal native TES interface unsupported");
        }
    }

    ctx->active_state->dirty_bits = DIRTY_ALL;
    ops->set_tess_vertex_capture(ops->renderer, NULL, 0u, 0u, 0);
    (void)label;
    return 1;
}
