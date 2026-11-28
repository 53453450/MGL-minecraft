/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * A3 encode-fold: MTL draw/ICB ports for batch encode ObjC thinning.
 */
#include "mgl_batch_mtl_encode.h"
#include "mgl_draw_encode.h"
#include "mgl_batch_replay.h"
#include "mgl_batch_issue.h"
#include "mgl_frame_activity.h"
#include "mgl_index_buffer.h"
#include "mgl_buffer_slots.h"
#include "mgl_batch_binding_plan.h"
#include "mgl_renderer_binding_ops.h"
#include "mgl_buffer_map.h"   /* mglNoteBufferEncoded */

#include "mgl_batch_restore.h"
/* draw_command.h expects GL base types (GLenum/GLuint/...) to already be
 * declared; pull in the canonical dispatch chain first. */
#include "glm_dispatch.h"
#include "draw_command.h"
#include "mgl_render_api_command.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_draw.h"
#include "mgl_binding_policy.h"

#include <stddef.h>
#include <string.h>

extern "C" int mgl_batch_mtl_draw_indexed(void *render_encoder_owner,
                                          uint32_t primitive_type,
                                          uint64_t index_count,
                                          uint32_t index_type,
                                          void *index_buffer,
                                          uint64_t index_buffer_offset,
                                          uint64_t instance_count,
                                          int64_t base_vertex,
                                          uint64_t base_instance)
{
    const MGLRenderDrawPlan plan = {
        .kind = MGL_RENDER_DRAW_INDEXED,
        .primitive_type = primitive_type,
        .index_count = index_count,
        .index_type = index_type,
        .index_buffer = index_buffer,
        .index_buffer_offset = index_buffer_offset,
        .instance_count = instance_count,
        .base_vertex = base_vertex,
        .base_instance = base_instance,
    };
    return mglRenderEncodeDrawForRenderEncoderOwner(reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), &plan,
                                                    NULL, 0);
}

extern "C" int mgl_batch_mtl_draw_array_indirect(void *render_encoder_owner,
                                                 uint32_t primitive_type,
                                                 void *indirect_buffer,
                                                 uint64_t indirect_buffer_offset)
{
    const MGLRenderDrawPlan plan = {
        .kind = MGL_RENDER_DRAW_ARRAY_INDIRECT,
        .primitive_type = primitive_type,
        .indirect_buffer = indirect_buffer,
        .indirect_buffer_offset = indirect_buffer_offset,
    };
    return mglRenderEncodeDrawForRenderEncoderOwner(reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), &plan,
                                                    NULL, 0);
}

extern "C" int mgl_batch_mtl_draw_indexed_indirect(
    void *render_encoder_owner, uint32_t primitive_type, uint32_t index_type,
    void *index_buffer, uint64_t index_buffer_offset, void *indirect_buffer,
    uint64_t indirect_buffer_offset)
{
    const MGLRenderDrawPlan plan = {
        .kind = MGL_RENDER_DRAW_INDEXED_INDIRECT,
        .primitive_type = primitive_type,
        .index_type = index_type,
        .index_buffer = index_buffer,
        .index_buffer_offset = index_buffer_offset,
        .indirect_buffer = indirect_buffer,
        .indirect_buffer_offset = indirect_buffer_offset,
    };
    return mglRenderEncodeDrawForRenderEncoderOwner(reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), &plan,
                                                    NULL, 0);
}

extern "C" void *mgl_batch_mtl_create_icb(int indexed,
                                          uint64_t max_command_count)
{
    void *buffer = NULL;
    const uint32_t command_types = indexed ? 2u : 1u;
    if (mglRenderCreateIndirectCommandBuffer(command_types, 1, 1, 0, 0,
                                             max_command_count, 32u,
                                             &buffer) == 0 &&
        buffer) {
        return buffer;
    }
    return NULL;
}

extern "C" int mgl_batch_mtl_reset_icb(void *icb, uint64_t location,
                                       uint64_t length)
{
    return mglRenderResetIndirectCommandBuffer(icb, location, length);
}

extern "C" void *mgl_batch_mtl_icb_command(void *icb, uint64_t index)
{
    void *command = NULL;
    if (mglRenderGetIndirectRenderCommand(icb, index, &command) == 0) {
        return command;
    }
    return NULL;
}

extern "C" int mgl_batch_mtl_set_icb_draw_indexed(
    void *command, uint32_t primitive_type, uint64_t index_count,
    uint32_t index_type, void *index_buffer, uint64_t index_buffer_offset,
    uint64_t instance_count, int64_t base_vertex, uint64_t base_instance)
{
    return mglRenderSetIndirectDrawIndexed(
        command, primitive_type, index_count, index_type, index_buffer,
        index_buffer_offset, instance_count, base_vertex, base_instance);
}

extern "C" int mgl_batch_mtl_set_icb_draw(void *command, uint32_t primitive_type,
                                          uint64_t vertex_start,
                                          uint64_t vertex_count,
                                          uint64_t instance_count,
                                          uint64_t base_instance)
{
    return mglRenderSetIndirectDraw(command, primitive_type, vertex_start,
                                    vertex_count, instance_count, base_instance);
}

extern "C" int mgl_batch_mtl_use_render_resource(void *render_encoder_owner,
                                                 void *resource, uint32_t usage,
                                                 uint32_t stages)
{
    return mglRenderUseRenderResourceForOwner(reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), resource,
                                              usage, stages);
}

extern "C" int mgl_batch_mtl_execute_icb(void *render_encoder_owner, void *icb,
                                         uint64_t location, uint64_t length)
{
    return mglRenderExecuteIndirectCommandsForOwner(reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), icb,
                                                    location, length);
}

extern "C" void mgl_batch_mtl_issue_mdi_array_draws(
    void *render_encoder_owner, uint32_t primitive_type, void *indirect_buffer,
    uint64_t args_base_offset, uint64_t arg_size, uint32_t command_count,
    const MGLBatchMtlCmdTraceOps *trace)
{
    for (uint32_t i = 0; i < command_count; i++) {
        (void)mgl_batch_mtl_draw_array_indirect(
            render_encoder_owner, primitive_type, indirect_buffer,
            args_base_offset + (uint64_t)i * arg_size);
        if (trace && trace->on_submit) {
            trace->on_submit(trace->ctx, i, "mdi_arrays");
        }
    }
}

extern "C" void mgl_batch_mtl_issue_stream_mdi_draws(
    void *render_encoder_owner, uint32_t primitive_type, uint32_t index_type,
    void *index_buffer, const uint32_t *index_buffer_offsets,
    void *indirect_buffer, uint64_t args_base_offset, uint64_t arg_size,
    uint32_t command_count, const MGLBatchMtlCmdTraceOps *trace)
{
    if (!index_buffer_offsets) {
        return;
    }
    for (uint32_t i = 0; i < command_count; i++) {
        (void)mgl_batch_mtl_draw_indexed_indirect(
            render_encoder_owner, primitive_type, index_type, index_buffer,
            index_buffer_offsets[i], indirect_buffer,
            args_base_offset + (uint64_t)i * arg_size);
        if (trace && trace->on_submit) {
            trace->on_submit(trace->ctx, i, "stream_mdi_indexed");
        }
    }
}

extern "C" void mgl_batch_state_key_view_from_key(const void *state_key,
                                                  MGLBatchStateKeyView *out)
{
    const MGLStateKey *key = (const MGLStateKey *)state_key;
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (!key) {
        return;
    }
    out->program_name = key->program_name;
    out->program_pipeline_name = key->program_pipeline_name;
    out->vertex_program_name = key->vertex_program_name;
    out->fragment_program_name = key->fragment_program_name;
    out->vao_name = key->vao_name;
    out->vertex_layout_hash = key->vertex_layout_hash;
    out->texture_hash = key->texture_hash;
    out->render_state_hash = key->render_state_hash;
    out->uniform_buffer_hash = key->uniform_buffer_hash;
    out->caps_flags = key->caps_flags;
    out->scissor_enabled = key->scissor_enabled;
    out->primitive_type = key->primitive_type;
    memcpy(out->viewport, key->viewport, sizeof(out->viewport));
    memcpy(out->scissor, key->scissor, sizeof(out->scissor));
}



extern "C" int mgl_batch_mtl_encode_buffer_binds(void *binding_state_owner,
                                                 void *render_encoder_owner,
                                                 const MGLBatchBufferBindReq *reqs,
                                                 uint32_t count)
{
    if (!reqs || count == 0u) {
        return 0;
    }
    MGLRenderBindingSnapshot snapshot = {0};
    for (uint32_t i = 0; i < count; i++) {
        const MGLBatchBufferBindReq *r = &reqs[i];
        if (!r->mtl_buffer) {
            continue;
        }
        const uint32_t stage = r->is_vertex_stage
                                   ? MGL_RENDER_BINDING_STAGE_VERTEX
                                   : MGL_RENDER_BINDING_STAGE_FRAGMENT;
        void *cur = NULL;
        uint64_t cur_off = 0;
        uint32_t valid_flag = 0;
        const int owner_valid =
            binding_state_owner &&
            mglRenderBindingGetValid(reinterpret_cast<MGLBindingState*>(binding_state_owner), &valid_flag) == 0 &&
            valid_flag != 0u;
        const int matches =
            owner_valid &&
            mglRenderBindingGetBuffer(reinterpret_cast<MGLBindingState*>(binding_state_owner), stage, r->metal_slot,
                                      &cur, &cur_off) == 0 &&
            cur == r->mtl_buffer && cur_off == r->offset;
        if (!matches) {
            if (r->is_vertex_stage) {
                mglRenderBindingUpdateVertexBuffer(reinterpret_cast<MGLBindingState*>(binding_state_owner),
                                                   r->mtl_buffer, r->offset,
                                                   r->metal_slot);
                MGL_PERF_INC(g_mglSetVertexBufferCallsSinceSwap);
                if (snapshot.vertex_op_count <
                    MGL_RENDER_BINDING_SNAPSHOT_MAX_OPS) {
                    snapshot.vertex_ops[snapshot.vertex_op_count++] =
                        (MGLRenderBindingOp){0u, r->metal_slot, r->offset,
                                             r->mtl_buffer, NULL, 0u};
                }
            } else {
                mglRenderBindingUpdateFragmentBuffer(reinterpret_cast<MGLBindingState*>(binding_state_owner),
                                                     r->mtl_buffer, r->offset,
                                                     r->metal_slot);
                MGL_PERF_INC(g_mglSetFragmentBufferCallsSinceSwap);
                if (snapshot.fragment_op_count <
                    MGL_RENDER_BINDING_SNAPSHOT_MAX_OPS) {
                    snapshot.fragment_ops[snapshot.fragment_op_count++] =
                        (MGLRenderBindingOp){0u, r->metal_slot, r->offset,
                                             r->mtl_buffer, NULL, 0u};
                }
            }
            if (r->gl_buffer) {
                mglNoteBufferEncoded((Buffer *)r->gl_buffer);
            }
        } else if (r->is_vertex_stage) {
            MGL_PERF_INC(g_mglSetVertexBufferSkipsSinceSwap);
        } else {
            MGL_PERF_INC(g_mglSetFragmentBufferSkipsSinceSwap);
        }
    }
    if (snapshot.vertex_op_count > 0 || snapshot.fragment_op_count > 0) {
        (void)mglRenderEncodeBindingSnapshotForRenderEncoderOwner(
            reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), &snapshot, NULL, 0);
    }
    return 0;
}

extern "C" int mgl_batch_mtl_encode_resource_binds(
    void *binding_state_owner, void *render_encoder_owner,
    const MGLBatchResourceBindReq *reqs, uint32_t count)
{
    if (!reqs) {
        return 0;
    }
    MGLRenderResourceBindingSnapshot snapshot = {0};
    for (uint32_t i = 0; i < count; i++) {
        const MGLBatchResourceBindReq *r = &reqs[i];
        if (!r->resource) {
            return 0;
        }
        if (!mgl_batch_replay_collect_resource_binding(
                &snapshot, r->binding_stage, r->kind, r->resource,
                r->metal_slot)) {
            return 0;
        }
    }
    return mglRenderEncodeResourceBindingSnapshotForRenderEncoderOwner(
               reinterpret_cast<MGLBindingState*>(binding_state_owner), reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), &snapshot, NULL,
               0) == 0;
}

extern "C" uint32_t mgl_batch_mtl_restore_plan_delta_dirty(
    int can_delta, const void *prev_key, const void *cur_key,
    uint32_t full_bits, MGLBatchDirtyDeltaFlags *flags_out)
{
    MGLBatchDirtyDomainMasks masks;
    mgl_batch_restore_default_domain_masks(&masks);
    MGLBatchStateKeyView prevView;
    MGLBatchStateKeyView curView;
    mgl_batch_state_key_view_from_key(prev_key, &prevView);
    mgl_batch_state_key_view_from_key(cur_key, &curView);
    return mgl_batch_compute_key_delta_dirty_bits(
        can_delta, can_delta ? &prevView : NULL, &curView, full_bits, &masks,
        flags_out);
}

extern "C" void mgl_batch_mtl_restore_note_delta_perf(
    const MGLBatchDirtyDeltaFlags *flags)
{
    if (!flags) {
        return;
    }
    if (flags->domain_program) {
        MGL_PERF_INC(g_mglDeltaDomainProgramSinceSwap);
    }
    if (flags->domain_vao) {
        MGL_PERF_INC(g_mglDeltaDomainVAOSinceSwap);
    }
    if (flags->domain_texture) {
        MGL_PERF_INC(g_mglDeltaDomainTextureSinceSwap);
    }
    if (flags->domain_render_state_ubo_only) {
        MGL_PERF_INC(g_mglDeltaDomainRenderStateUboOnlySinceSwap);
    } else if (flags->domain_render_state) {
        MGL_PERF_INC(g_mglDeltaDomainRenderStateSinceSwap);
    }
    if (flags->narrowed) {
        MGL_PERF_INC(g_mglDirtyKeyDeltaNarrowSinceSwap);
    }
}

extern "C" void mgl_batch_mtl_restore_note_skip_fail_perf(int skip_dec)
{
    switch (skip_dec) {
    case MGL_BATCH_SAME_KEY_FAIL_NO_ENCODER:
        MGL_PERF_INC(g_mglSkipFailNoEncoderSinceSwap);
        break;
    case MGL_BATCH_SAME_KEY_FAIL_BIND:
        MGL_PERF_INC(g_mglSkipFailBindInvalidSinceSwap);
        break;
    case MGL_BATCH_SAME_KEY_FAIL_KEY:
        MGL_PERF_INC(g_mglSkipFailKeyDifferSinceSwap);
        break;
    case MGL_BATCH_SAME_KEY_FAIL_PASS:
        MGL_PERF_INC(g_mglSkipFailPassMismatchSinceSwap);
        break;
    default:
        break;
    }
}

static void mgl_batch_mtl_trace_mdi(const MGLBatchMdiIssueOps *ops, uint32_t i,
                                    const char *phase, const char *reason)
{
    if (ops && ops->on_trace) {
        ops->on_trace(ops->ctx, i, phase, reason);
    }
}

static void mgl_batch_mtl_trace_smdi(const MGLBatchStreamMdiIssueOps *ops,
                                     uint32_t i, const char *phase,
                                     const char *reason)
{
    if (ops && ops->on_trace) {
        ops->on_trace(ops->ctx, i, phase, reason);
    }
}

static void mgl_batch_mtl_trace_icb(const MGLBatchIcbIssueOps *ops, uint32_t i,
                                    const char *phase, const char *reason)
{
    if (ops && ops->on_trace) {
        ops->on_trace(ops->ctx, i, phase, reason);
    }
}

extern "C" void mgl_batch_mtl_issue_mdi_batch(const void *batch_void,
                                              int disable_mdi,
                                              void *render_encoder_owner,
                                              const MGLBatchMdiIssueOps *ops)
{
    const MGLDrawBatch *batch = (const MGLDrawBatch *)batch_void;
    if (!ops) {
        return;
    }
    size_t argSize = 0;
    size_t neededBytesRaw = 0;
    const int mdiGate =
        mgl_batch_replay_mdi_gate(batch, disable_mdi, &argSize, &neededBytesRaw);
    if (mdiGate != MGL_BATCH_MDI_OK) {
        if (mdiGate == MGL_BATCH_MDI_FALLBACK_EMPTY) {
            return;
        }
        /* Observable: MDI could not be used for this batch. */
        MGL_PERF_INC(g_mglMdiFallbackSinceSwap);
        if (mdiGate != MGL_BATCH_MDI_FALLBACK_DISABLED && batch &&
            batch->command_count > 0u) {
            mgl_batch_mtl_trace_mdi(ops, 0, "FALLBACK",
                                    mgl_batch_replay_mdi_gate_reason(mdiGate));
        }
        if (ops->issue_direct) {
            ops->issue_direct(ops->ctx);
        }
        return;
    }

    if (!ops->alloc_scratch || !ops->map_scratch) {
        if (ops->issue_direct) {
            ops->issue_direct(ops->ctx);
        }
        return;
    }

    uint64_t indirectArgsOffset = 0;
    void *indirectArgsBuffer = ops->alloc_scratch(
        ops->ctx, (uint64_t)neededBytesRaw, &indirectArgsOffset);
    if (!indirectArgsBuffer) {
        if (batch->command_count > 0u) {
            mgl_batch_mtl_trace_mdi(ops, 0, "FALLBACK", "mdi_args_alloc");
        }
        if (ops->issue_direct) {
            ops->issue_direct(ops->ctx);
        }
        return;
    }

    void *argsBase = NULL;
    if (!ops->map_scratch(ops->ctx, indirectArgsBuffer, indirectArgsOffset,
                          (uint64_t)neededBytesRaw, &argsBase) ||
        !argsBase) {
        if (ops->issue_direct) {
            ops->issue_direct(ops->ctx);
        }
        return;
    }

    const uint32_t primType = (uint32_t)batch->key.primitive_type;
    if (batch->uses_elements) {
        const uint32_t glIdxType = (uint32_t)batch->commands[0].indexType;
        MGLDrawIndexedPrimitivesIndirectArguments *args =
            (MGLDrawIndexedPrimitivesIndirectArguments *)argsBase;
        if (!mgl_batch_replay_fill_mdi_indexed_args(batch, args)) {
            mgl_batch_mtl_trace_mdi(ops, 0, "FALLBACK", "mdi_mixed_index_type");
            if (ops->issue_direct) {
                ops->issue_direct(ops->ctx);
            }
            return;
        }
        if (!ops->resolve_index) {
            if (ops->issue_direct) {
                ops->issue_direct(ops->ctx);
            }
            return;
        }
        for (uint32_t i = 0; i < batch->command_count; i++) {
            const MGLDrawCommand *cmd = &batch->commands[i];
            void *mtlIndex = NULL;
            uint64_t drawIndexOffset = (uint64_t)cmd->indexBufferOffset;
            uint32_t drawIndexType = 0u;
            if (!ops->resolve_index(ops->ctx, i, glIdxType, &mtlIndex,
                                    &drawIndexOffset, &drawIndexType)) {
                mgl_batch_mtl_trace_mdi(ops, i, "SKIP", "mdi_resolve_element");
                continue;
            }
            if (!mtlIndex || drawIndexType == 0xFFFFFFFFu) {
                mgl_batch_mtl_trace_mdi(ops, i, "SKIP", "mdi_prepared_index");
                continue;
            }
            (void)mgl_batch_mtl_draw_indexed_indirect(
                render_encoder_owner, primType, drawIndexType, mtlIndex,
                drawIndexOffset, indirectArgsBuffer,
                indirectArgsOffset + (uint64_t)i * argSize);
            mgl_batch_mtl_trace_mdi(ops, i, "SUBMIT", "mdi_indexed");
        }
        return;
    }

    MGLDrawPrimitivesIndirectArguments *args =
        (MGLDrawPrimitivesIndirectArguments *)argsBase;
    mgl_batch_replay_fill_mdi_array_args(batch, args);
    for (uint32_t i = 0; i < batch->command_count; i++) {
        (void)mgl_batch_mtl_draw_array_indirect(
            render_encoder_owner, primType, indirectArgsBuffer,
            indirectArgsOffset + (uint64_t)i * argSize);
        mgl_batch_mtl_trace_mdi(ops, i, "SUBMIT", "mdi_arrays");
    }
}

extern "C" int mgl_batch_mtl_issue_stream_mdi_batch(
    const void *batch_void, int disable_mdi, void *render_encoder_owner,
    const MGLBatchStreamMdiIssueOps *ops)
{
    const MGLDrawBatch *batch = (const MGLDrawBatch *)batch_void;
    if (!ops || !batch) {
        return 0;
    }
    size_t neededBytesRaw = 0;
    MGLBatchStreamMdiGateIn gateIn = {
        .stream_merged = (uint8_t)(batch->stream_merged ? 1u : 0u),
        .has_encoder = (uint8_t)(render_encoder_owner ? 1u : 0u),
        .disable_mdi = (uint8_t)(disable_mdi ? 1u : 0u),
        .primitive_type = batch->key.primitive_type,
        .command_count = batch->command_count,
        .stream_index_count = (uint32_t)batch->stream_index_count,
        .arg_size = sizeof(MGLDrawIndexedPrimitivesIndirectArguments),
    };
    /* has_encoder: prefer live check via render_encoder_owner presence;
     * ObjC still gates with mglRenderEncoderOwnerHasCurrent before call. */
    if (render_encoder_owner) {
        gateIn.has_encoder =
            mglRenderEncoderOwnerHasCurrent(reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner)) ? 1u : 0u;
    }
    const int gate = mgl_batch_issue_stream_mdi_gate(&gateIn, &neededBytesRaw);
    if (gate != MGL_BATCH_STREAM_MDI_OK) {
        if (gate == MGL_BATCH_STREAM_MDI_FAIL_OVERFLOW &&
            batch->command_count > 0u) {
            mgl_batch_mtl_trace_smdi(
                ops, 0, "FALLBACK",
                mgl_batch_issue_stream_mdi_gate_reason(gate));
        }
        return 0;
    }

    if (!ops->resolve_stream_index || !ops->alloc_scratch || !ops->map_scratch) {
        return 0;
    }
    void *mtlIndex = ops->resolve_stream_index(ops->ctx);
    if (!mtlIndex) {
        /* ObjC resolve traces specific FALLBACK reason before returning NULL. */
        return 0;
    }

    uint64_t indirectArgsOffset = 0;
    void *indirectArgsBuffer = ops->alloc_scratch(
        ops->ctx, (uint64_t)neededBytesRaw, &indirectArgsOffset);
    if (!indirectArgsBuffer) {
        if (batch->command_count > 0u) {
            mgl_batch_mtl_trace_smdi(ops, 0, "FALLBACK", "stream_mdi_args_alloc");
        }
        return 0;
    }
    void *argsBase = NULL;
    if (!ops->map_scratch(ops->ctx, indirectArgsBuffer, indirectArgsOffset,
                          (uint64_t)neededBytesRaw, &argsBase) ||
        !argsBase) {
        return 0;
    }

    MGLDrawIndexedPrimitivesIndirectArguments *args =
        (MGLDrawIndexedPrimitivesIndirectArguments *)argsBase;
    mgl_batch_replay_fill_stream_mdi_indexed_args(batch, args);

    const uint32_t primType = (uint32_t)batch->key.primitive_type;
    const size_t argSize = sizeof(MGLDrawIndexedPrimitivesIndirectArguments);
    for (uint32_t i = 0; i < batch->command_count; i++) {
        (void)mgl_batch_mtl_draw_indexed_indirect(
            render_encoder_owner, primType, MGL_DRAW_INDEX_UINT32, mtlIndex,
            (uint64_t)batch->commands[i].indexBufferOffset, indirectArgsBuffer,
            indirectArgsOffset + (uint64_t)i * argSize);
        mgl_batch_mtl_trace_smdi(ops, i, "SUBMIT", "stream_mdi_indexed");
    }
    return 1;
}

extern "C" int mgl_batch_mtl_issue_icb_batch(
    const void *batch_void, int has_device, int has_encoder, int icb_enable,
    int icb_disable, int os_supported, void *render_encoder_owner,
    const MGLBatchIcbIssueOps *ops)
{
    const MGLDrawBatch *batch = (const MGLDrawBatch *)batch_void;
    if (!ops || !batch) {
        return 0;
    }
    const int icbGate = mgl_batch_replay_icb_gate(
        batch, has_device, has_encoder, icb_enable, icb_disable);
    if (icbGate != MGL_BATCH_ICB_OK) {
        if (icbGate != MGL_BATCH_ICB_DISABLED && batch->command_count > 0u) {
            mgl_batch_mtl_trace_icb(ops, 0, "FALLBACK",
                                    mgl_batch_replay_icb_gate_reason(icbGate));
        }
        return 0;
    }
    if (!os_supported) {
        return 0;
    }
    if (!ops->create_icb) {
        return 0;
    }

    const int indexed = batch->uses_elements ? 1 : 0;
    uint64_t icbBase = 0;
    void *icb =
        ops->create_icb(ops->ctx, indexed, (uint64_t)batch->command_count,
                        &icbBase);
    if (!icb) {
        /* create_icb traces FALLBACK itself on exception/nil. */
        return 0;
    }

    (void)mgl_batch_mtl_reset_icb(icb, icbBase, (uint64_t)batch->command_count);
    const uint32_t primType = (uint32_t)batch->key.primitive_type;

    if (indexed) {
        if (!ops->resolve_index) {
            return 0;
        }
        for (uint32_t i = 0; i < batch->command_count; i++) {
            const MGLDrawCommand *cmd = &batch->commands[i];
            if (mglRenderIndexTypeIsU8((uint32_t)cmd->indexType)) {
                mgl_batch_mtl_trace_icb(ops, i, "FALLBACK", "icb_u8_index");
                return 0;
            }
            void *mtlIndex = NULL;
            uint64_t drawIndexOffset = (uint64_t)cmd->indexBufferOffset;
            uint32_t drawIndexType = 0u;
            if (!ops->resolve_index(ops->ctx, i, (uint32_t)cmd->indexType,
                                    &mtlIndex, &drawIndexOffset,
                                    &drawIndexType) ||
                !mtlIndex || drawIndexType == 0xFFFFFFFFu) {
                mgl_batch_mtl_trace_icb(
                    ops, i, "FALLBACK",
                    !mtlIndex ? "icb_resolve_element" : "icb_prepared_index");
                return 0;
            }
            void *indirectCommand =
                mgl_batch_mtl_icb_command(icb, icbBase + (uint64_t)i);
            if (!indirectCommand) {
                mgl_batch_mtl_trace_icb(ops, i, "FALLBACK", "icb_command_nil");
                return 0;
            }
            (void)mgl_batch_mtl_set_icb_draw_indexed(
                indirectCommand, primType, (uint64_t)cmd->count, drawIndexType,
                mtlIndex, drawIndexOffset, (uint64_t)cmd->instanceCount,
                (int64_t)cmd->baseVertex, (uint64_t)cmd->baseInstance);
            (void)mgl_batch_mtl_use_render_resource(render_encoder_owner,
                                                    mtlIndex, 1u, 1u);
        }
    } else {
        for (uint32_t i = 0; i < batch->command_count; i++) {
            const MGLDrawCommand *cmd = &batch->commands[i];
            void *indirectCommand =
                mgl_batch_mtl_icb_command(icb, icbBase + (uint64_t)i);
            if (!indirectCommand) {
                mgl_batch_mtl_trace_icb(ops, i, "FALLBACK", "icb_command_nil");
                return 0;
            }
            MGLBatchIcbArrayDrawParams ap;
            mgl_batch_issue_icb_array_draw_params(
                (uint32_t)cmd->first, (uint32_t)cmd->count,
                (uint32_t)cmd->instanceCount, (uint32_t)cmd->baseInstance, &ap);
            (void)mgl_batch_mtl_set_icb_draw(indirectCommand, primType,
                                             ap.vertex_start, ap.vertex_count,
                                             ap.instance_count, ap.base_instance);
        }
    }

    (void)mgl_batch_mtl_use_render_resource(render_encoder_owner, icb, 1u, 1u);
    (void)mgl_batch_mtl_execute_icb(render_encoder_owner, icb, icbBase,
                                    (uint64_t)batch->command_count);
    for (uint32_t i = 0; i < batch->command_count; i++) {
        mgl_batch_mtl_trace_icb(ops, i, "SUBMIT", "icb");
    }
    return 1;
}


extern "C" int mgl_batch_mtl_issue_simple_replay(
    const void *batch_void, void *render_encoder_owner,
    const MGLBatchSimpleReplayOps *ops)
{
    const MGLDrawBatch *batch = (const MGLDrawBatch *)batch_void;
    if (!batch || !ops || batch->command_count == 0u ||
        batch->command_count > MGL_RENDER_REPLAY_BATCH_MAX_COMMANDS) {
        return 0;
    }
    MGLRenderReplayBatchCommand cmds[MGL_RENDER_REPLAY_BATCH_MAX_COMMANDS];
    for (uint32_t i = 0; i < batch->command_count; i++) {
        const MGLDrawCommand *cmd = &batch->commands[i];
        MGLRenderReplayBatchCommand *out = &cmds[i];
        mgl_batch_replay_fill_simple_cmd_common(cmd, out);
        if (mgl_batch_replay_cmd_is_array_draw((uint32_t)cmd->type)) {
            continue;
        }
        if (!mgl_batch_replay_cmd_is_elements_draw((uint32_t)cmd->type)) {
            return 0;
        }
        if (!ops->resolve_index) {
            return 0;
        }
        void *mtlIndex = NULL;
        uint64_t idxOff = (uint64_t)cmd->indexBufferOffset;
        uint32_t mtlType = 0u;
        if (!ops->resolve_index(ops->ctx, i, (uint32_t)cmd->indexType, &mtlIndex,
                                &idxOff, &mtlType) ||
            !mtlIndex || mtlType == 0xFFFFFFFFu) {
            return 0;
        }
        out->index_type = mtlType;
        out->index_buffer_offset = (uint32_t)idxOff;
        out->index_buffer = mtlIndex;
    }
    MGLRenderReplayBatch replayBatch = {
        .primitive_type = (uint32_t)batch->key.primitive_type,
        .command_count = batch->command_count,
        .commands = cmds,
    };
    return mglRenderReplayBatchDrawsForRenderEncoderOwner(
               reinterpret_cast<MGLRenderEncoderOwner*>(render_encoder_owner), &replayBatch, NULL, 0) ==
           MGL_RENDER_REPLAY_BATCH_OK;
}


extern "C" int mgl_batch_mtl_encode_resolved_samplers(
    void *binding_state_owner, void *render_encoder_owner,
    const MGLBatchResolvedSamplerBind *items, uint32_t count)
{
    if (!items && count > 0u) {
        return 0;
    }
    MGLBatchResourceBindReq reqs[MGL_BATCH_MTL_RESOURCE_BIND_MAX];
    uint32_t req_count = 0u;
    for (uint32_t i = 0; i < count; i++) {
        if (!items[i].sampler) {
            return 0;
        }
        uint32_t binding_stage = 0u;
        if (!mglRenderSamplerBindingStageForShader(items[i].shader_stage,
                                                   &binding_stage)) {
            return 0;
        }
        if (req_count >= MGL_BATCH_MTL_RESOURCE_BIND_MAX) {
            return 0;
        }
        reqs[req_count].resource = items[i].sampler;
        reqs[req_count].metal_slot = items[i].metal_slot;
        reqs[req_count].binding_stage = binding_stage;
        reqs[req_count].kind = MGL_RENDER_RESOURCE_BINDING_SAMPLER;
        req_count++;
    }
    return mgl_batch_mtl_encode_resource_binds(binding_state_owner,
                                               render_encoder_owner, reqs,
                                               req_count);
}

extern "C" int mgl_batch_mtl_apply_sampler_snapshot(
    const MGLBatchSamplerSnapshotApplyOps *ops)
{
    if (!ops || !ops->resolve_entry) {
        return 0;
    }
    if (ops->entry_count > MGL_BATCH_MTL_SAMPLER_SNAPSHOT_MAX) {
        return 0;
    }
    MGLBatchResolvedSamplerBind items[MGL_BATCH_MTL_SAMPLER_SNAPSHOT_MAX];
    uint32_t n = 0u;
    for (uint32_t i = 0; i < ops->entry_count; i++) {
        MGLBatchResolvedSamplerBind bind;
        memset(&bind, 0, sizeof(bind));
        if (!ops->resolve_entry(ops->ctx, i, &bind) || !bind.sampler) {
            return 0;
        }
        if (!mgl_batch_replay_sampler_slot_ok(bind.metal_slot,
                                              ops->max_sampler_slots)) {
            return 0;
        }
        if (ops->after_resolved) {
            ops->after_resolved(ops->ctx, i, &bind);
        }
        items[n++] = bind;
    }
    return mgl_batch_mtl_encode_resolved_samplers(
        ops->binding_state_owner, ops->render_encoder_owner, items, n);
}


/* ---- P1: op-stream replay ----
 *
 * The walker consumes batch->ops in order.  Bind ops are resolved through
 * ops->resolve_bind into the existing buffer/resource bind request shapes
 * and flushed through mgl_batch_mtl_encode_{buffer,resource}_binds so the
 * encoder-side last-bound skip keeps working.  Draw ops rebuild an
 * MGLDrawEncodeState from ops->draw_state (recorded per batch) and go
 * through the *WithState encode entries — no GLMState is read here. */

extern "C" int mgl_batch_mtl_replay_ops(const void *batch_void,
                                        const MGLBatchOpReplayOps *ops)
{
    const MGLDrawBatch *batch = (const MGLDrawBatch *)batch_void;
    if (!batch || !ops || !ops->resolve_bind || !ops->draw_state ||
        !ops->render_encoder_owner || batch->ops.count == 0u ||
        !batch->ops.ops) {
        return 0;
    }
    MGLBindingState *binding =
        reinterpret_cast<MGLBindingState *>(ops->binding_state_owner);
    MGLRenderEncoderOwner *enc =
        reinterpret_cast<MGLRenderEncoderOwner *>(ops->render_encoder_owner);
    const MGLDrawEncodeState *dst = ops->draw_state;
    const MGLBatchOpStream *stream = &batch->ops;

    /* Host-path batches (geometry shader / tessellation patches /
     * cull-distance emulation / dynamic bindings) route their draw ops
     * through the host issue path: it reads ctx->active_state
     * (installed as the merged batch-state view by the hook), runs the
     * expansion/capture/dyn-apply machinery, and may rotate the render
     * encoder — the direct encode entries cannot express any of that.
     * Fail closed when the host did not supply the hook: the caller
     * falls back to legacy issue. */
    const int is_expansion = batch->path_has_geometry_shader ||
                             batch->retained_geometry_program ||
                             batch->path_is_patches ||
                             batch->path_uses_cull_distance;
    const int has_dyn_binds =
        batch->has_dynamic_uniform_bindings ||
        batch->has_dynamic_vertex_bindings;
    const int can_native_dyn =
        !is_expansion && ops->resolve_dyn_binds != NULL &&
        (!batch->has_dynamic_vertex_bindings || ops->dyn_vertex_direct_ok);
    const int use_host_draw =
        is_expansion || (has_dyn_binds && !can_native_dyn);
    if (use_host_draw && !ops->issue_expansion_draw) {
        return 0;
    }

    /* Pending resolved binds, flushed before any state/draw op so encoder
     * order matches the recorded stream. */
    MGLBatchBufferBindReq bufReqs[MGL_BATCH_MTL_BUFFER_BIND_MAX];
    uint32_t nbuf = 0u;
    MGLBatchResourceBindReq resReqs[MGL_BATCH_MTL_RESOURCE_BIND_MAX];
    uint32_t nres = 0u;
    /* Most recent SET_INDEX_BUFFER resolution feeds DRAW_INDEXED. */
    void *indexGL = NULL;
    void *indexMTL = NULL;
    /* PAYLOAD_DRAW_ID ops arm the per-draw shader-draw-params block
     * ({draw_id, base_vertex} at kMGLShaderDrawParamsBufferIndex).  The
     * payload carries both values — the draw op's own base_vertex is
     * 0 for stream-merged elements (the source value is baked into the
     * transposed indices), while gl_BaseVertex still needs the
     * original. */
    int32_t pendingDrawId = 0;
    int32_t pendingBaseVertex = 0;
    int haveDrawIdPayload = 0;
    /* PAYLOAD_DYN_BINDS carries the command index into the batch's
     * command array; the next draw op consumes it (the hook runs the
     * per-command dynamic-binding/sampler apply). */
    int32_t pendingDynCmd = -1;
    int32_t lastParamsId = INT32_MIN;
    int32_t lastParamsBaseVertex = INT32_MIN;
    const auto emitDrawParams = [&]() -> int {
        if (!haveDrawIdPayload) {
            return 1;
        }
        const int32_t params[2] = {pendingDrawId, pendingBaseVertex};
        if (params[0] == lastParamsId && params[1] == lastParamsBaseVertex) {
            return 1;
        }
        if (mglRenderSetRenderBytesForOwner(
                enc, params, sizeof(params), MGL_RENDER_BINDING_STAGE_VERTEX,
                kMGLShaderDrawParamsBufferIndex) != 0) {
            return 0;
        }
        MGLBatchBindResolveCtx *rc =
            (MGLBatchBindResolveCtx *)ops->ctx;
        if (rc && rc->renderer) {
            mglRendererBindingInvalidateLastBoundVertexBufferAtIndex(
                rc->renderer, kMGLShaderDrawParamsBufferIndex);
        }
        mglRenderBindingOrVertexBufferMask(
            binding, 1u << kMGLShaderDrawParamsBufferIndex);
        lastParamsId = params[0];
        lastParamsBaseVertex = params[1];
        return 1;
    };

    const auto flushBinds = [&]() -> int {
        if (nbuf > 0u) {
            if (mgl_batch_mtl_encode_buffer_binds(binding, enc, bufReqs, nbuf) != 0) {
                return 0;
            }
            nbuf = 0u;
        }
        if (nres > 0u) {
            if (!mgl_batch_mtl_encode_resource_binds(binding, enc, resReqs, nres)) {
                return 0;
            }
            nres = 0u;
        }
        return 1;
    };

    /* Native per-command dynamic binding apply: returns 1 on success,
     * 0 to skip this single draw (legacy `continue` semantics), or -1
     * to abort the batch (caller falls back to legacy). */
    const auto applyNativeDynBinds = [&]() -> int {
        if (!has_dyn_binds) {
            return 1;
        }
        MGLBatchOpBindResolution dynRs[MGL_BATCH_MTL_BUFFER_BIND_MAX];
        void *dynGl[MGL_BATCH_MTL_BUFFER_BIND_MAX];
        const int dn = ops->resolve_dyn_binds(
            ops->ctx, pendingDynCmd, dynRs, dynGl,
            (uint32_t)MGL_BATCH_MTL_BUFFER_BIND_MAX);
        if (dn == -2) {
            return 0;
        }
        if (dn < 0) {
            return -1;
        }
        for (int k = 0; k < dn; k++) {
            if (!dynRs[k].mtl_object) {
                return -1;
            }
            if (nbuf >= MGL_BATCH_MTL_BUFFER_BIND_MAX && !flushBinds()) {
                return -1;
            }
            bufReqs[nbuf].mtl_buffer = dynRs[k].mtl_object;
            bufReqs[nbuf].gl_buffer = dynGl[k];
            bufReqs[nbuf].offset = dynRs[k].offset;
            bufReqs[nbuf].metal_slot = dynRs[k].metal_slot;
            bufReqs[nbuf].is_vertex_stage = dynRs[k].is_vertex_stage;
            nbuf++;
        }
        return 1;
    };

    for (uint32_t i = 0; i < stream->count; i++) {
        const MGLBatchOp *op = &stream->ops[i];
        switch (op->kind) {
        case MGL_BATCH_OP_SET_VIEWPORT: {
            MGLBatchOp xop;
            const MGLBatchOp *use = op;
            if (ops->xform_rect &&
                ops->xform_rect(ops->ctx, op, &xop) > 0) {
                use = &xop;
            } else if (ops->xform_rect) {
                return 0;
            }
            if (!flushBinds() ||
                mglRenderBindingSetViewportForOwner(
                    binding, enc,
                    (double)use->u.rect.x, (double)use->u.rect.y,
                    (double)use->u.rect.w, (double)use->u.rect.h,
                    use->u.rect.znear, use->u.rect.zfar) < 0) {
                return 0;
            }
            break;
        }
        case MGL_BATCH_OP_SET_SCISSOR: {
            MGLBatchOp xop;
            const MGLBatchOp *use = op;
            if (ops->xform_rect &&
                ops->xform_rect(ops->ctx, op, &xop) > 0) {
                use = &xop;
            } else if (ops->xform_rect) {
                return 0;
            }
            if (!flushBinds() ||
                mglRenderBindingSetScissorForOwner(
                    binding, enc,
                    (uint64_t)(uint32_t)use->u.rect.x,
                    (uint64_t)(uint32_t)use->u.rect.y,
                    (uint64_t)(uint32_t)use->u.rect.w,
                    (uint64_t)(uint32_t)use->u.rect.h) < 0) {
                return 0;
            }
            break;
        }
        case MGL_BATCH_OP_SET_RASTER:
            if (!flushBinds()) {
                return 0;
            }
            switch ((MGLBatchRasterState)op->u.raster.state) {
            case MGL_BATCH_RASTER_CULL_MODE:
                if (mglRenderBindingSetCullIfNeededForOwner(
                        binding, enc, op->u.raster.value) < 0) {
                    return 0;
                }
                break;
            case MGL_BATCH_RASTER_FRONT_FACE:
                if (mglRenderBindingSetWindingIfNeededForOwner(
                        binding, enc, op->u.raster.value) < 0) {
                    return 0;
                }
                break;
            case MGL_BATCH_RASTER_DEPTH_BIAS:
                if (mglRenderBindingSetDepthBiasIfNeededForOwner(
                        binding, enc, op->u.raster.bias,
                        op->u.raster.clamp,
                        op->u.raster.slope_scale) < 0) {
                    return 0;
                }
                break;
            case MGL_BATCH_RASTER_TRIANGLE_FILL:
                if (mglRenderBindingSetTriangleFillForOwner(
                        binding, enc, op->u.raster.value) < 0) {
                    return 0;
                }
                break;
            case MGL_BATCH_RASTER_DEPTH_CLIP:
                if (mglRenderSetDepthClipModeForOwner(enc,
                                                      op->u.raster.value) < 0) {
                    return 0;
                }
                break;
            default:
                /* DEPTH_BIAS_CLAMP / DEPTH_SLOPE_SCALE are carried inside
                 * the single DEPTH_BIAS op; anything else is not replayable. */
                return 0;
            }
            break;
        case MGL_BATCH_OP_SET_PSO:
            /* PSO payload is resolved executor-side; the recorded object is
             * applied directly when present. */
            if (!flushBinds() ||
                mglRenderBindingSetPipelineIfNeededForOwner(
                    binding, enc, op->u.bind.object) < 0) {
                return 0;
            }
            break;
        case MGL_BATCH_OP_SET_VERTEX_BUFFER:
        case MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER:
        case MGL_BATCH_OP_SET_FRAGMENT_BUFFER:
        case MGL_BATCH_OP_SET_UNIFORM_BUFFER: {
            MGLBatchOpBindResolution rs[8];
            const int n = ops->resolve_bind(
                ops->ctx, op, rs,
                (uint32_t)(sizeof(rs) / sizeof(rs[0])));
            if (n < 0) {
                return 0;
            }
            for (int k = 0; k < n; k++) {
                if (nbuf >= MGL_BATCH_MTL_BUFFER_BIND_MAX ||
                    !rs[k].mtl_object) {
                    return 0;
                }
                bufReqs[nbuf].mtl_buffer = rs[k].mtl_object;
                bufReqs[nbuf].gl_buffer = op->u.bind.object;
                bufReqs[nbuf].offset = rs[k].offset;
                bufReqs[nbuf].metal_slot = rs[k].metal_slot;
                bufReqs[nbuf].is_vertex_stage = rs[k].is_vertex_stage;
                nbuf++;
            }
            break;
        }
        case MGL_BATCH_OP_SET_TEXTURE:
        case MGL_BATCH_OP_SET_SAMPLER: {
            MGLBatchOpBindResolution rs[8];
            const int n = ops->resolve_bind(
                ops->ctx, op, rs,
                (uint32_t)(sizeof(rs) / sizeof(rs[0])));
            if (n < 0) {
                return 0;
            }
            for (int k = 0; k < n; k++) {
                if (nres >= MGL_BATCH_MTL_RESOURCE_BIND_MAX ||
                    !rs[k].mtl_object) {
                    return 0;
                }
                resReqs[nres].resource = rs[k].mtl_object;
                resReqs[nres].metal_slot = rs[k].metal_slot;
                resReqs[nres].binding_stage = rs[k].binding_stage;
                resReqs[nres].kind = rs[k].resource_kind;
                nres++;
            }
            break;
        }
        case MGL_BATCH_OP_SET_INDEX_BUFFER: {
            if (use_host_draw) {
                /* The host issue path resolves the GL element buffer
                 * itself (mglIssueDrawElements → host resolve); the
                 * walker's MTL index binding goes unused, so skip a
                 * resolve that could fail on transient buffers. */
                indexGL = op->u.bind.object;
                indexMTL = NULL;
                break;
            }
            MGLBatchOpBindResolution r;
            memset(&r, 0, sizeof(r));
            const int n = ops->resolve_bind(ops->ctx, op, &r, 1u);
            if (n <= 0 || !r.mtl_object) {
                return 0;
            }
            indexGL = op->u.bind.object;
            indexMTL = r.mtl_object;
            break;
        }
        case MGL_BATCH_OP_PAYLOAD_DYN_BINDS:
            pendingDynCmd = (int32_t)op->u.payload.index;
            break;
        case MGL_BATCH_OP_PAYLOAD_DRAW_ID:
            pendingDrawId = (int32_t)op->u.payload.index;
            pendingBaseVertex = (int32_t)(int64_t)op->u.payload.payload;
            haveDrawIdPayload = 1;
            break;
        case MGL_BATCH_OP_DRAW: {
            if (use_host_draw) {
                if (!flushBinds()) {
                    return 0;
                }
                void *newEnc = ops->issue_expansion_draw(
                    ops->ctx, op, pendingDrawId, pendingBaseVertex,
                    haveDrawIdPayload, pendingDynCmd);
                if (!newEnc) {
                    return 0;
                }
                enc = (MGLRenderEncoderOwner *)newEnc;
                pendingDynCmd = -1;
                break;
            }
            const int dynRc = applyNativeDynBinds();
            pendingDynCmd = -1;
            if (dynRc < 0) {
                return 0;
            }
            if (dynRc == 0) {
                break;
            }
            if (!flushBinds() || !emitDrawParams() ||
                !mglEncodeDrawArraysForRenderEncoderOwnerWithState(
                    enc, dst, ops->device, (GLenum)op->u.draw.primitive,
                    (GLint)op->u.draw.vertex_start,
                    (GLsizei)op->u.draw.vertex_count,
                    op->u.draw.instance_count,
                    op->u.draw.base_instance, "batchOps")) {
                return 0;
            }
            break;
        }
        case MGL_BATCH_OP_DRAW_INDEXED: {
            if (use_host_draw) {
                if (!flushBinds()) {
                    return 0;
                }
                void *newEnc = ops->issue_expansion_draw(
                    ops->ctx, op, pendingDrawId, pendingBaseVertex,
                    haveDrawIdPayload, pendingDynCmd);
                if (!newEnc) {
                    return 0;
                }
                enc = (MGLRenderEncoderOwner *)newEnc;
                pendingDynCmd = -1;
                break;
            }
            const int dynRc = applyNativeDynBinds();
            pendingDynCmd = -1;
            if (dynRc < 0) {
                return 0;
            }
            if (dynRc == 0) {
                break;
            }
            if (!indexGL || !indexMTL || !flushBinds() ||
                !emitDrawParams() ||
                !mglEncodeDrawElementsForRenderEncoderOwnerWithState(
                    enc, dst, ops->device, (Buffer *)indexGL,
                    (MGLDrawMetalHandle)indexMTL,
                    (GLenum)op->u.draw_indexed.primitive,
                    (GLenum)op->u.draw_indexed.index_type,
                    (size_t)op->u.draw_indexed.index_offset,
                    (GLsizei)op->u.draw_indexed.index_count,
                    op->u.draw_indexed.instance_count,
                    (int64_t)op->u.draw_indexed.base_vertex,
                    op->u.draw_indexed.base_instance, "batchOps")) {
                return 0;
            }
            break;
        }
        default:
            /* PAYLOAD_* / DRAW_INDIRECT are not part of the simple op
             * contract; an unrecognized op fails closed. */
            return 0;
        }
    }
    return flushBinds();
}
