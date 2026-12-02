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
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * draw_command.c
 * MGL
 *
 */

#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdatomic.h>

#include "glm_context.h"
#include "draw_command.h"
#include "mgl_byte_hash.h"
#include "mgl_safety.h"
#include "mgl_frame_activity.h"
#include "mgl_trace_log.h"
#include "mgl_sampler_compat.h"
#include "mgl_texture_compat.h"
#include "mgl_texture_binding_resolve.h"
#include "mgl_texture_bind.h"
#include "mgl_sampled_fallback.h"
#include "mgl_texture_sampler.h"
#include "mgl_batch_hazard.h"
#include "mgl_batch_path.h"
#include "mgl_batch_binding_plan.h"
#include "mgl_batch_mtl_encode.h"
#include "mgl_buffer_plan.h"
#include "mgl_env_flag.h"
#include "mgl_env_flags.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_binding.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_pixel.h"
#include "mgl_buffer_backend.h"
#include "mgl_buffer_map.h"
#include "mgl_ports_batch_flush.h"
#include "mgl_render_pass_sync_ops.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_batching_state.h"
#include "mgl_draw_command_shared.h"
#include "mgl_draw_mode.h"
#include "mgl_render_api_draw.h"
#include "mgl_index_buffer.h"
#include "mgl_pso_format_class.h"
#include "mgl_raster_orientation_state.h"
#include "mgl_state_compat.h"
#include "mgl_vertex_format.h"
#include "mgl_vertex_attrib_binding.h" /* mglRendererResolveVertexAttribBinding */
#include "mgl_renderer_backend.h"
#include "mgl_render_api_v2.h"
#include "recorder.h"

extern Buffer *findBuffer(GLMContext ctx, GLuint buffer);
extern Texture *findTexture(GLMContext ctx, GLuint texture);


/* Transient pool implemented in mgl_draw_stream_merge.c */

/* T12 peak occupancy watermarks (process lifetime). */
uint32_t s_peak_buffer_read_ranges;
uint32_t s_peak_texture_writes;
uint32_t s_peak_texture_reads;
uint32_t s_peak_sampler_snapshot_keys;
uint32_t s_peak_sampler_snapshot_sets;
uint32_t s_peak_pending_vao_refs;
uint32_t s_peak_pending_vao_names;


void mglGetCommandBufferOccupancyPeaks(MGLCommandBufferOccupancyPeaks *out)
{
    if (!out) return;
    out->buffer_read_ranges = s_peak_buffer_read_ranges;
    out->texture_writes = s_peak_texture_writes;
    out->texture_reads = s_peak_texture_reads;
    out->sampler_snapshot_keys = s_peak_sampler_snapshot_keys;
    out->sampler_snapshot_sets = s_peak_sampler_snapshot_sets;
    out->pending_vao_refs = s_peak_pending_vao_refs;
    out->pending_vao_names = s_peak_pending_vao_names;
}


/* === Task 4: Snapshot Arena (bump allocator) === */

#define MGL_ARENA_INITIAL_CAPACITY  (4u * 1024u * 1024u)  /* 4 MB */

struct MGLBatchArenaChunk {
    struct MGLBatchArenaChunk *next;
    size_t                     offset;
    size_t                     capacity;
    unsigned char              data[];
};

static MGLBatchArenaChunk *mglNewBatchArenaChunk(size_t capacity)
{
    if (capacity == 0 || capacity > SIZE_MAX - sizeof(MGLBatchArenaChunk)) {
        return NULL;
    }

    MGLBatchArenaChunk *chunk = malloc(sizeof(*chunk) + capacity);
    if (!chunk) {
        return NULL;
    }

    chunk->next = NULL;
    chunk->offset = 0;
    chunk->capacity = capacity;
    return chunk;
}

bool mglInitBatchArena(MGLBatchArena *arena, size_t initial_capacity)
{
    if (!arena) {
        return false;
    }

    memset(arena, 0, sizeof(*arena));
    size_t capacity = initial_capacity ? initial_capacity : MGL_ARENA_INITIAL_CAPACITY;
    MGLBatchArenaChunk *chunk = mglNewBatchArenaChunk(capacity);
    if (!chunk) {
        return false;
    }

    arena->head = chunk;
    arena->current = chunk;
    arena->initial_capacity = capacity;
    arena->enabled = 1;
    return true;
}

void *arenaAlloc(MGLBatchArena *arena, size_t size)
{
    if (!arena || !arena->enabled || size == 0) {
        return NULL;
    }

    /* Align to 16 bytes */
    if (size > SIZE_MAX - 15u) {
        return NULL;
    }
    size_t aligned = (size + 15u) & ~(size_t)15u;

    MGLBatchArenaChunk *chunk = arena->current;
    if (!chunk || aligned > chunk->capacity - chunk->offset) {
        MGLBatchArenaChunk *next = chunk ? chunk->next : arena->head;
        while (next && aligned > next->capacity - next->offset) {
            next = next->next;
        }
        if (next) {
            chunk = next;
        } else {
            size_t capacity = chunk ? chunk->capacity : arena->initial_capacity;
            if (capacity == 0) {
                capacity = MGL_ARENA_INITIAL_CAPACITY;
            }
            while (capacity < aligned) {
                if (capacity > SIZE_MAX / 2u) {
                    capacity = aligned;
                    break;
                }
                capacity *= 2u;
            }
            next = mglNewBatchArenaChunk(capacity);
            if (!next) {
                return NULL;
            }
            if (chunk) {
                MGLBatchArenaChunk *tail = chunk;
                while (tail->next) {
                    tail = tail->next;
                }
                tail->next = next;
            } else if (!arena->head) {
                arena->head = next;
            }
            chunk = next;
        }
        arena->current = chunk;
    }

    void *ptr = chunk->data + chunk->offset;
    chunk->offset += aligned;
    return ptr;
}

void *mglBatchArenaAlloc(MGLBatchArena *arena, size_t size)
{
    return arenaAlloc(arena, size);
}

void mglResetBatchArena(MGLBatchArena *arena)
{
    if (!arena) return;
    for (MGLBatchArenaChunk *chunk = arena->head; chunk; chunk = chunk->next) {
        chunk->offset = 0;
    }
    arena->current = arena->head;
}

void mglDestroyBatchArena(MGLBatchArena *arena)
{
    if (!arena) return;

    MGLBatchArenaChunk *chunk = arena->head;
    while (chunk) {
        MGLBatchArenaChunk *next = chunk->next;
        free(chunk);
        chunk = next;
    }
    memset(arena, 0, sizeof(*arena));
}

void mglInitCommandBuffer(MGLCommandBuffer *cb)
{
    if (!cb) return;
    memset(cb, 0, sizeof(*cb));
}

void mglDestroyTransientBuffer(GLMContext ctx, Buffer *buffer)
{
    if (!buffer) return;

    if (ctx)
        mglRendererReleaseBufferMetalData(ctx, buffer);
    if (buffer->data.buffer_data) {
        free((void *)(uintptr_t)buffer->data.buffer_data);
        buffer->data.buffer_data = 0;
        buffer->data.buffer_size = 0;
    }

    free(buffer);
}

/* Buffer_base types that batch snapshots must retain/release.
 * Only the 5 "hot" types are in the snapshot (mglCopyHotStateFields Region 4);
 * the 11 cold types stay live in active_state through replay (never written).
 * Retaining cold types would dereference stale arena pointers → SIGSEGV.
 * MUST stay in sync with mglCopyHotStateFields Region 4. */
static const int kMGLSnapshotBufferBaseTypes[] = {
#define MGL_SNAPSHOT_LIST_HOT(_t_) _t_,
    MGL_SNAPSHOT_HOT_BUFFER_BASE_TYPES(MGL_SNAPSHOT_LIST_HOT)
#undef MGL_SNAPSHOT_LIST_HOT
};
static const size_t kMGLSnapshotBufferBaseTypeCount =
    sizeof(kMGLSnapshotBufferBaseTypes) / sizeof(kMGLSnapshotBufferBaseTypes[0]);

static void mglRetainVAOBufferReferences(const VertexArray *vao)
{
    if (!vao)
        return;
    for (size_t i = 0; i < MGL_MAX_VERTEX_ATTRIB_BINDINGS; i++) {
        if (vao->bindings[i].buffer)
            mglRetainBufferReference(vao->bindings[i].buffer);
    }
    for (size_t i = 0; i < MAX_ATTRIBS; i++) {
        if (vao->attrib[i].buffer)
            mglRetainBufferReference(vao->attrib[i].buffer);
    }
    if (vao->element_array.buffer)
        mglRetainBufferReference(vao->element_array.buffer);
}

static void mglReleaseVAOBufferReferences(GLMContext ctx, const VertexArray *vao)
{
    if (!vao)
        return;
    for (size_t i = 0; i < MGL_MAX_VERTEX_ATTRIB_BINDINGS; i++) {
        if (vao->bindings[i].buffer)
            mglReleaseBufferReference(ctx, vao->bindings[i].buffer);
    }
    for (size_t i = 0; i < MAX_ATTRIBS; i++) {
        if (vao->attrib[i].buffer)
            mglReleaseBufferReference(ctx, vao->attrib[i].buffer);
    }
    if (vao->element_array.buffer)
        mglReleaseBufferReference(ctx, vao->element_array.buffer);
}

void mglRetainBatchBufferReferences(MGLDrawBatch *batch)
{
    if (!batch) return;
    GLMState *snap = (GLMState *)batch->state_snapshot;
    if (snap) {
        for (size_t t = 0; t < kMGLSnapshotBufferBaseTypeCount; t++) {
            BufferBaseTarget *slots = snap->buffer_base[kMGLSnapshotBufferBaseTypes[t]].buffers;
            for (size_t i = 0; i < MAX_BINDABLE_BUFFERS; i++) {
                if (slots[i].buf) mglRetainBufferReference(slots[i].buf);
            }
        }
    }
    /* VAO snapshot is a shallow copy — retain every Buffer it still points at
     * so DeleteBuffers cannot free shells before deferred replay (A14). */
    mglRetainVAOBufferReferences((const VertexArray *)batch->vao_snapshot);
}

/* Must be called BEFORE state_snapshot / ops are freed, since it reads
 * buf pointers from the snapshot (or op stream for snapshot-less batches). */
static void mglReleaseBatchBufferReferences(GLMContext ctx, MGLDrawBatch *batch)
{
    if (!batch) return;
    GLMState *snap = (GLMState *)batch->state_snapshot;
    if (snap) {
        for (size_t t = 0; t < kMGLSnapshotBufferBaseTypeCount; t++) {
            BufferBaseTarget *slots = snap->buffer_base[kMGLSnapshotBufferBaseTypes[t]].buffers;
            for (size_t i = 0; i < MAX_BINDABLE_BUFFERS; i++) {
                if (slots[i].buf) mglReleaseBufferReference(ctx, slots[i].buf);
            }
        }
    } else if (batch->ops.ops) {
        /* Snapshot-less op-stream batch: release UBO / plain-uniform buffers
         * retained when recording the op-stream state prefix. */
        for (uint32_t i = 0; i < batch->ops.count; i++) {
            const MGLBatchOp *op = &batch->ops.ops[i];
            if (op->kind == MGL_BATCH_OP_DRAW ||
                op->kind == MGL_BATCH_OP_DRAW_INDEXED ||
                op->kind == MGL_BATCH_OP_DRAW_INDIRECT) {
                break;
            }
            if (op->kind == MGL_BATCH_OP_SET_UNIFORM_BUFFER &&
                (op->flags & (MGL_BATCH_OP_BIND_STRUCT_PACKED |
                              MGL_BATCH_OP_BIND_INLINE_SNAPSHOT)) == 0u &&
                op->u.bind.object) {
                mglReleaseBufferReference(ctx, (Buffer *)op->u.bind.object);
            }
        }
    }
    mglReleaseVAOBufferReferences(ctx, (const VertexArray *)batch->vao_snapshot);
}

/* Phase A of batch release: drop the batch's object references.  Reads buf
 * pointers from the (possibly shared) snapshot, so in the command-buffer
 * reset loop every batch must run this phase BEFORE any batch frees a
 * snapshot (see mglResetCommandBufferForContext). */
static void mglReleaseBatchReferences(GLMContext ctx, MGLDrawBatch *batch)
{
    if (!batch) return;
    mglReleaseBatchBufferReferences(ctx, batch);
    if (batch->retained_program) {
        mglReleaseProgramReference(ctx, (Program *)batch->retained_program);
        batch->retained_program = NULL;
    }
    if (batch->retained_vertex_program) {
        mglReleaseProgramReference(ctx, (Program *)batch->retained_vertex_program);
        batch->retained_vertex_program = NULL;
    }
    if (batch->retained_fragment_program) {
        mglReleaseProgramReference(ctx, (Program *)batch->retained_fragment_program);
        batch->retained_fragment_program = NULL;
    }
    if (batch->retained_geometry_program) {
        mglReleaseProgramReference(ctx, (Program *)batch->retained_geometry_program);
        batch->retained_geometry_program = NULL;
    }
    if (batch->retained_tess_control_program) {
        mglReleaseProgramReference(ctx, (Program *)batch->retained_tess_control_program);
        batch->retained_tess_control_program = NULL;
    }
    if (batch->retained_tess_eval_program) {
        mglReleaseProgramReference(ctx, (Program *)batch->retained_tess_eval_program);
        batch->retained_tess_eval_program = NULL;
    }
    if (batch->retained_compute_program) {
        mglReleaseProgramReference(ctx, (Program *)batch->retained_compute_program);
        batch->retained_compute_program = NULL;
    }
    if (batch->stream_vertex_buffer) {
        mglRecycleTransientBatchBuffer(ctx, (Buffer *)batch->stream_vertex_buffer);
        batch->stream_vertex_buffer = NULL;
    }
    if (batch->stream_index_buffer) {
        mglRecycleTransientBatchBuffer(ctx, (Buffer *)batch->stream_index_buffer);
        batch->stream_index_buffer = NULL;
    }
}

/* Phase B of batch release: free the batch's own memory.  A batch sharing an
 * equal-key donor's snapshot (M2 dedup) must not free it - the donor owns
 * it; the reset loop only reaches here after every batch's reference phase
 * is done, so no snapshot is read after a free. */
static void mglReleaseBatchMemory(MGLDrawBatch *batch)
{
    if (!batch) return;

    /* Arena-managed allocations (commands, state_snapshot, vao_snapshot) are
     * freed collectively via arena reset (mglResetBatchArena), not
     * individually.  Only free them on the non-arena path.
     *
     * snapshot_shared only forgives the two SNAPSHOT pointers (the donor owns
     * them).  `commands` is always this batch's own realloc'd array
     * (draw_command.c ~4351), so a sharer must still free it - otherwise every
     * shared batch leaks its command array on the non-arena path. */
    if (batch->snapshot_shared) {
        batch->state_snapshot = NULL;
        batch->vao_snapshot = NULL;
        if (!batch->arena_managed && batch->commands) {
            free(batch->commands);
        }
        batch->commands = NULL;
    } else if (!batch->arena_managed) {
        /* Reached only when snapshot_shared is false AND not arena-managed,
         * so these frees are the owner's; state_machine_invariants.py I7
         * checks the enclosing condition for exactly those two terms. */
        if (batch->commands) {
            free(batch->commands);
            batch->commands = NULL;
        }
        if (batch->state_snapshot) {
            free(batch->state_snapshot);
            batch->state_snapshot = NULL;
        }
        if (batch->vao_snapshot) {
            free(batch->vao_snapshot);
            batch->vao_snapshot = NULL;
        }
    } else {
        batch->commands = NULL;
        batch->state_snapshot = NULL;
        batch->vao_snapshot = NULL;
    }
    batch->source_vao = NULL;
    mglBatchOpStreamDestroy(&batch->ops);
}

void mglReleaseBatch(GLMContext ctx, MGLDrawBatch *batch)
{
    mglReleaseBatchReferences(ctx, batch);
    mglReleaseBatchMemory(batch);
}

static Program *mglRetainBatchProgram(GLMContext ctx, MGLDrawBatch *batch, Program *program, GLuint expectedName, void **slot)
{
    if (!ctx || !batch || !program || !slot) {
        return NULL;
    }

    /* Callers pass the known name for every program they hand over (state
     * binding name or a retained pipeline stage's own name); name==0 with a
     * non-NULL program is an inconsistent state — fail closed (D6). */
    if (expectedName == 0u ||
        !mglProgramPointerUsableForName(ctx, program, expectedName)) {
        return NULL;
    }

    /* UsableForName just proved the pointer live and matching; retain
     * directly rather than re-validating via mglRetainProgramReference. */
    program->refcount++;
    *slot = program;
    return program;
}

/* Retain every pipeline stage program replay may dereference.  The set of
 * retained slots is generated from ProgramPipeline.stage_programs so adding
 * a replay consumer cannot silently skip retain. */
void mglRetainBatchProgramReferences(GLMContext ctx, MGLDrawBatch *batch)
{
    if (!ctx || !batch) {
        return;
    }

    (void)mglRetainBatchProgram(ctx,
                                batch,
                                ctx->active_state->program,
                                ctx->active_state->program_name,
                                &batch->retained_program);

    if (ctx->active_state->program_name != 0u || !ctx->active_state->program_pipeline) {
        return;
    }

    /* The state holds a reference on the pipeline (UseProgramStages retained
     * its stage programs), so the pointer is dereferenceable. */
    ProgramPipeline *pipeline = ctx->active_state->program_pipeline;
    if (!mglObjectPointerLooksPlausible(pipeline)) {
        return;
    }

    (void)mglRetainBatchProgram(ctx,
                                batch,
                                pipeline->stage_programs[_VERTEX_SHADER],
                                pipeline->stage_programs[_VERTEX_SHADER]
                                    ? pipeline->stage_programs[_VERTEX_SHADER]->name
                                    : 0u,
                                &batch->retained_vertex_program);
    (void)mglRetainBatchProgram(ctx,
                                batch,
                                pipeline->stage_programs[_FRAGMENT_SHADER],
                                pipeline->stage_programs[_FRAGMENT_SHADER]
                                    ? pipeline->stage_programs[_FRAGMENT_SHADER]->name
                                    : 0u,
                                &batch->retained_fragment_program);
    (void)mglRetainBatchProgram(ctx,
                                batch,
                                pipeline->stage_programs[_GEOMETRY_SHADER],
                                pipeline->stage_programs[_GEOMETRY_SHADER]
                                    ? pipeline->stage_programs[_GEOMETRY_SHADER]->name
                                    : 0u,
                                &batch->retained_geometry_program);
    (void)mglRetainBatchProgram(ctx,
                                batch,
                                pipeline->stage_programs[_TESS_CONTROL_SHADER],
                                pipeline->stage_programs[_TESS_CONTROL_SHADER]
                                    ? pipeline->stage_programs[_TESS_CONTROL_SHADER]->name
                                    : 0u,
                                &batch->retained_tess_control_program);
    (void)mglRetainBatchProgram(ctx,
                                batch,
                                pipeline->stage_programs[_TESS_EVALUATION_SHADER],
                                pipeline->stage_programs[_TESS_EVALUATION_SHADER]
                                    ? pipeline->stage_programs[_TESS_EVALUATION_SHADER]->name
                                    : 0u,
                                &batch->retained_tess_eval_program);
    (void)mglRetainBatchProgram(ctx,
                                batch,
                                pipeline->stage_programs[_COMPUTE_SHADER],
                                pipeline->stage_programs[_COMPUTE_SHADER]
                                    ? pipeline->stage_programs[_COMPUTE_SHADER]->name
                                    : 0u,
                                &batch->retained_compute_program);
}

/* Check whether any sampled unit of VS/FS uses GL_MIN/GL_MAX reduction
 * (bit0 = VS, bit1 = FS) AND optionally whether all sampled textures are
 * non-RT, non-array, unambiguous (safe for snapshot-less op-stream replay). */
static uint8_t mglBatchInspectLiveSampledState(GLMContext ctx,
                                               int *out_op_stream_sampled_ok)
{
    uint8_t red_mask = 0u;
    int sampled_ok = 1;
    const int stages[2] = {_VERTEX_SHADER, _FRAGMENT_SHADER};
    for (int s = 0; s < 2; s++) {
        Program *prog = mglResolveProgramForStageFromState(ctx, stages[s]);
        if (!prog) {
            continue;
        }
        MGLShaderResourceList *list =
            &prog->shader_resources_list[stages[s]][_SAMPLED_IMAGE_RES];
        for (GLuint ri = 0; list->list && ri < list->count; ri++) {
            MGLShaderResource *res = &list->list[ri];
            if (res->is_array) {
                sampled_ok = 0;
                continue;
            }
            const GLuint unit = mglTextureUnitForSampledResource(
                res, prog, res->binding, stages[s]);
            if (unit >= TEXTURE_UNITS) {
                continue;
            }
            Sampler *smp = ctx->active_state->texture_samplers[unit];
            const uint32_t lookup_type =
                (uint32_t)mglDeclaredTextureTypeFromResource(res);
            const uint32_t expected_type =
                (uint32_t)mglExpectedTextureTypeForResource(
                    prog, stages[s], res);
            Texture *tex = mglTextureForSampledResource(
                ctx, res, res->binding, stages[s],
                lookup_type ? lookup_type : expected_type, unit);
            const TextureParameter *p =
                smp ? &smp->params : (tex ? &tex->params : NULL);
            if (p && (p->reduction_mode == GL_MIN ||
                      p->reduction_mode == GL_MAX)) {
                red_mask |= (uint8_t)(1u << s);
            }
            if (!smp) {
                for (int t = 0; t < _MAX_TEXTURE_TYPES; t++) {
                    Texture *cand =
                        ctx->active_state->texture_units[unit].textures[t];
                    if (cand && (cand->params.reduction_mode == GL_MIN ||
                                 cand->params.reduction_mode == GL_MAX)) {
                        red_mask |= (uint8_t)(1u << s);
                        break;
                    }
                }
            }
            if (tex && out_op_stream_sampled_ok) {
                MGLTextureSampledFacts facts;
                mglTextureSampledFacts(tex, &facts);
                if (facts.is_rt) {
                    sampled_ok = 0;
                }
            }
        }
    }
    if (out_op_stream_sampled_ok) {
        *out_op_stream_sampled_ok = sampled_ok;
    }
    return red_mask;
}

bool mglBatchCanSkipStateSnapshot(GLMContext ctx, const MGLStateKey *key)
{
    if (!ctx || !key || !ctx->draw_defer_enabled) {
        return false;
    }
    if (mglEnvFlagIsEnabled(MGL_ENV_DISABLE_OP_STREAM) ||
        mgl_batch_icb_support_indirect_command_buffers()) {
        return false;
    }
    int sampled_ok = 1;
    const uint8_t red_mask = mglBatchInspectLiveSampledState(ctx, &sampled_ok);
    if (!sampled_ok) {
        return false;
    }
    return mglBatchPsoKeyCacheIsOpStreamVerified(ctx, key, 0, red_mask) != 0;
}

bool mglInitializeBatchStateSnapshot(GLMContext ctx, MGLDrawBatch *batch)
{
    MGL_SIGNPOST_BEGIN(InitBatchSnapshot);
    if (!ctx || !batch) {
        MGL_SIGNPOST_END(InitBatchSnapshot);
        return false;
    }

    MGLBatchArena *arena = ctx->batch_arena;
    if (arena && arena->enabled) {
        batch->state_snapshot = arenaAlloc(arena, sizeof(GLMState));
        batch->vao_snapshot = arenaAlloc(arena, sizeof(VertexArray));
        batch->arena_managed = true;
    } else {
        batch->state_snapshot = malloc(sizeof(GLMState));
        batch->vao_snapshot = malloc(sizeof(VertexArray));
        batch->arena_managed = false;
    }
    if (!batch->state_snapshot || !batch->vao_snapshot) {
        MGL_SIGNPOST_END(InitBatchSnapshot);
        return false;
    }
    /* Selective snapshot: only copy hot fields (~61KB vs 92KB full).
     * Cold fields (HashTables + unused buffer_base types) are skipped;
     * they are restored from savedState at replay time. */
    mglCopyHotStateFields((GLMState *)batch->state_snapshot, ctx->active_state);
    batch->source_vao = ctx->active_state->vao;
    if (ctx->active_state->vao) {
        memcpy(batch->vao_snapshot, ctx->active_state->vao, sizeof(VertexArray));
        ((VertexArray *)batch->vao_snapshot)->transient_batch_vao = GL_TRUE;
        ((GLMState *)batch->state_snapshot)->vao = (VertexArray *)batch->vao_snapshot;
    } else {
        if (!batch->arena_managed) {
            free(batch->vao_snapshot);
        }
        batch->vao_snapshot = NULL;
    }

    MGL_PERF_INC(g_mglSnapshotAllocationCountSinceSwap);
    /* Report the bytes actually written (hot state copy + VAO freeze), not
     * the allocation size: this counter is the snapshot-cost metric the
     * state-machine migration tracks (STATE_MACHINE_REVIEW 4.3).  The
     * allocation itself remains sizeof(GLMState)+sizeof(VertexArray) per
     * batch regardless. */
    MGL_PERF_ADD(g_mglSnapshotBytesAllocatedSinceSwap,
                 mglSnapshotHotStateBytes() +
                 (batch->vao_snapshot ? sizeof(VertexArray) : 0));

    mglRetainBatchProgramReferences(ctx, batch);
    mglRetainBatchBufferReferences(batch);
    MGL_SIGNPOST_END(InitBatchSnapshot);
    return true;
}

/* T13-4: register VAO pointers/names referenced by a non-stream pending batch
 * so mglPendingDrawsReferenceVertexArray is O(1) instead of scanning all
 * batches and dereferencing snapshots. */
static void mglRegisterPendingVaoRef(MGLCommandBuffer *cb, void *vao)
{
    if (!cb || !vao || cb->pending_vao_ref_overflow) return;

    uint32_t slot = (uint32_t)(((uintptr_t)vao >> 4) & MGL_VAO_REF_INDEX_MASK);
    for (;;) {
        uint32_t entry = cb->pending_vao_ref_index[slot];
        if (entry == 0) break;
        if (cb->pending_vao_refs[entry - 1] == vao) return;
        slot = (slot + 1) & MGL_VAO_REF_INDEX_MASK;
    }

    if (cb->pending_vao_ref_count >= MGL_MAX_PENDING_VAO_REFS) {
        cb->pending_vao_ref_overflow = true;
        return;
    }

    uint32_t idx = cb->pending_vao_ref_count++;
    cb->pending_vao_refs[idx] = vao;
    cb->pending_vao_ref_index[slot] = idx + 1;
    mglNoteOccupancyPeak(&s_peak_pending_vao_refs, cb->pending_vao_ref_count);
}

static void mglRegisterPendingVaoName(MGLCommandBuffer *cb, uint32_t name)
{
    if (!cb || name == 0 || cb->pending_vao_name_overflow) return;

    uint32_t slot = (name * 2654435761u) & MGL_VAO_REF_INDEX_MASK;
    for (;;) {
        uint32_t entry = cb->pending_vao_name_index[slot];
        if (entry == 0) break;
        if (cb->pending_vao_names[entry - 1] == name) return;
        slot = (slot + 1) & MGL_VAO_REF_INDEX_MASK;
    }

    if (cb->pending_vao_name_count >= MGL_MAX_PENDING_VAO_REFS) {
        cb->pending_vao_name_overflow = true;
        return;
    }

    uint32_t idx = cb->pending_vao_name_count++;
    cb->pending_vao_names[idx] = name;
    cb->pending_vao_name_index[slot] = idx + 1;
    mglNoteOccupancyPeak(&s_peak_pending_vao_names, cb->pending_vao_name_count);
}

static void mglRegisterBatchVaoHazard(MGLCommandBuffer *cb, MGLDrawBatch *batch)
{
    if (!cb || !batch || batch->stream_merged) return;

    mglRegisterPendingVaoRef(cb, batch->source_vao);
    if (batch->state_snapshot) {
        GLMState *snapshot = (GLMState *)batch->state_snapshot;
        mglRegisterPendingVaoRef(cb, snapshot->vao);
    }
    mglRegisterPendingVaoName(cb, batch->key.vao_name);
}

/* M2 (STATE_MACHINE_REVIEW 3.1/M2): dedup snapshots by key.  Equal keys
 * already share one snapshot through last-batch reuse; this extends the same
 * invariant (equal key => equal captured state; hash collisions ~2^-51, the
 * same basis the batch merger relies on) to any earlier batch in the current
 * command buffer, so a draw sequence that revisits a state pays one capture
 * instead of one per batch.  Stream-merged snapshots are specialized
 * (patched buffer/element pointers) and never donate.  A sharer owns no
 * snapshot memory: it must not free the shared pointers (snapshot_shared),
 * and it re-retains program/buffer references for itself from the live state
 * and the shared snapshot.
 *
 * UBO ring offsets (MC BindBufferRange per draw) change the full key without
 * changing any frozen payload other than buffer_base ranges.  When first_cmd
 * is provided, a donor that matches ignoring uniform ranges can still share:
 * the command stores the live ranges as dynamic overrides (same path as the
 * adjacent-batch UBO merge). */
static uint32_t mglSnapshotDonorExactSlot(const MGLStateKey *key)
{
    return (uint32_t)mglHashBytesFNV1a(key, sizeof(*key)) &
           (uint32_t)MGL_SNAPSHOT_DONOR_INDEX_MASK;
}

static uint32_t mglSnapshotDonorUboSlot(const MGLStateKey *key)
{
    /* Same non-UBO identity EqualIgnoringUniformRanges uses: XOR UBO out of
     * render_state_hash and zero uniform_buffer_hash before hashing. */
    MGLStateKey stripped = *key;
    stripped.render_state_hash ^= stripped.uniform_buffer_hash;
    stripped.uniform_buffer_hash = 0;
    return (uint32_t)mglHashBytesFNV1a(&stripped, sizeof(stripped)) &
           (uint32_t)MGL_SNAPSHOT_DONOR_INDEX_MASK;
}

static void mglSnapshotDonorRegister(MGLCommandBuffer *cb, MGLDrawBatch *donor)
{
    if (!cb || !donor) {
        return;
    }
    /* Called before the caller's batch_count++; index is donor - batches. */
    const ptrdiff_t batch_index = donor - cb->batches;
    if (batch_index < 0 ||
        batch_index >= (ptrdiff_t)MGL_MAX_BATCHES) {
        return;
    }
    if (donor->stream_merged || !donor->state_snapshot || donor->snapshot_shared) {
        /* Sharers do not own memory; only owning donors register. */
        return;
    }
    const uint32_t encoded = (uint32_t)batch_index + 1u;
    cb->snapshot_donor_exact[mglSnapshotDonorExactSlot(&donor->key)] = encoded;
    cb->snapshot_donor_ubo[mglSnapshotDonorUboSlot(&donor->key)] = encoded;
}

static MGLDrawBatch *mglSnapshotDonorLookupExact(MGLCommandBuffer *cb,
                                                 const MGLStateKey *key,
                                                 const MGLDrawBatch *self)
{
    if (!cb || !key) {
        return NULL;
    }
    uint32_t slot = mglSnapshotDonorExactSlot(key);
    for (uint32_t probe = 0; probe < 8u; probe++) {
        const uint32_t enc =
            cb->snapshot_donor_exact[(slot + probe) &
                                     (uint32_t)MGL_SNAPSHOT_DONOR_INDEX_MASK];
        if (enc == 0u) {
            return NULL;
        }
        const uint32_t idx = enc - 1u;
        /* Donors were registered before batch_count++ so idx may equal the
         * current count only for the batch being initialized (self). */
        if (idx > cb->batch_count || idx >= (uint32_t)MGL_MAX_BATCHES) {
            continue;
        }
        MGLDrawBatch *donor = &cb->batches[idx];
        if (donor == self || donor->stream_merged || !donor->state_snapshot) {
            continue;
        }
        if (idx == cb->batch_count) {
            continue; /* not yet committed */
        }
        if (mglStateKeysEqual(&donor->key, key)) {
            return donor;
        }
    }
    return NULL;
}

static MGLDrawBatch *mglSnapshotDonorLookupUbo(MGLCommandBuffer *cb,
                                               const MGLStateKey *key,
                                               const MGLDrawBatch *self)
{
    if (!cb || !key) {
        return NULL;
    }
    uint32_t slot = mglSnapshotDonorUboSlot(key);
    for (uint32_t probe = 0; probe < 8u; probe++) {
        const uint32_t enc =
            cb->snapshot_donor_ubo[(slot + probe) &
                                   (uint32_t)MGL_SNAPSHOT_DONOR_INDEX_MASK];
        if (enc == 0u) {
            return NULL;
        }
        const uint32_t idx = enc - 1u;
        if (idx > cb->batch_count || idx >= (uint32_t)MGL_MAX_BATCHES) {
            continue;
        }
        MGLDrawBatch *donor = &cb->batches[idx];
        if (donor == self || donor->stream_merged || !donor->state_snapshot) {
            continue;
        }
        if (idx == cb->batch_count) {
            continue;
        }
        if (mglStateKeysEqualIgnoringUniformRanges(&donor->key, key)) {
            return donor;
        }
    }
    return NULL;
}

bool mglInitializeOrShareBatchStateSnapshot(GLMContext ctx,
                                                   MGLCommandBuffer *cb,
                                                   MGLDrawBatch *batch,
                                                   MGLDrawCommand *first_cmd)
{
    if (ctx && cb && batch) {
        MGLDrawBatch *exact =
            mglSnapshotDonorLookupExact(cb, &batch->key, batch);
        if (exact) {
            batch->state_snapshot = exact->state_snapshot;
            batch->vao_snapshot = exact->vao_snapshot;
            batch->source_vao = ctx->active_state->vao;
            batch->snapshot_shared = true;
            batch->arena_managed =
                (ctx->batch_arena && ctx->batch_arena->enabled) ? true
                                                               : false;
            MGL_PERF_INC(g_mglSnapshotShareHitsSinceSwap);
            mglRetainBatchProgramReferences(ctx, batch);
            mglRetainBatchBufferReferences(batch);
            mglRegisterBatchVaoHazard(cb, batch);
            return true;
        }
        if (first_cmd) {
            MGLDrawBatch *ubo_donor =
                mglSnapshotDonorLookupUbo(cb, &batch->key, batch);
            if (ubo_donor) {
                batch->state_snapshot = ubo_donor->state_snapshot;
                batch->vao_snapshot = ubo_donor->vao_snapshot;
                batch->source_vao = ctx->active_state->vao;
                batch->snapshot_shared = true;
                batch->has_dynamic_uniform_bindings = true;
                batch->mdi_compatible = false;
                batch->arena_managed =
                    (ctx->batch_arena && ctx->batch_arena->enabled) ? true
                                                                   : false;
                if (mglCaptureDynamicUniformRanges(ctx, batch, first_cmd,
                                                   true)) {
                    MGL_PERF_INC(g_mglSnapshotShareHitsSinceSwap);
                    mglRetainBatchProgramReferences(ctx, batch);
                    mglRetainBatchBufferReferences(batch);
                    mglRegisterBatchVaoHazard(cb, batch);
                    return true;
                }
                batch->state_snapshot = NULL;
                batch->vao_snapshot = NULL;
                batch->snapshot_shared = false;
                batch->has_dynamic_uniform_bindings = false;
            }
        }
    }
    if (!mglInitializeBatchStateSnapshot(ctx, batch)) {
        return false;
    }
    mglRegisterBatchVaoHazard(cb, batch);
    mglSnapshotDonorRegister(cb, batch);
    return true;
}

void mglResetCommandBufferForContext(GLMContext ctx, MGLCommandBuffer *cb)
{
    if (!cb) return;

    /* Two phases so equal-key shared snapshots (M2 dedup) cannot be freed
     * while another batch still reads them: every batch first drops its
     * object references (which read snapshot memory), then memory is freed.
     * Batches are released in index order, so a donor would otherwise free
     * its snapshot before a sharer's reference phase ran. */
    for (uint32_t i = 0; i < cb->batch_count; i++) {
        mglReleaseBatchReferences(ctx, &cb->batches[i]);
    }
    for (uint32_t i = 0; i < cb->batch_count; i++) {
        mglReleaseBatchMemory(&cb->batches[i]);
    }

    /* T12-1: free heap-backed hazard / sampler tables before memset. */
    free(cb->buffer_read_ranges);
    free(cb->buffer_read_range_next);
    free(cb->sampler_snapshot_keys);
    free(cb->sampler_snapshot_sets);
    free(cb->texture_write_objects);
    free(cb->texture_read_objects);

    /* The transient scratch pool intentionally survives this reset — it is
     * context-owned (ctx->transient_pool) and drains only at context
     * teardown (mglDrainTransientPool from destroyGLMContext). */
    memset(cb, 0, sizeof(*cb));
}



/* P2 staging: record the op stream for batches that can later take the
 * direct-encode path.  Only values that need no encoder are recorded here;
 * PSO and buffer/texture resolution stay flush-side until the planner lands.
 * Recording is per command, at the append point: the first command of a
 * batch also emits the state prefix (viewport + sampled textures — identical
 * for every command in the batch because the state key matches), and every
 * command then appends its own draw op.  A batch that gains a
 * disqualifying flag mid-merge (mixed sampler snapshots) has its
 * partial stream destroyed and ops_eligible cleared, so the flag always
 * means "the stream covers every command in this batch".  Expansion
 * batches (GS / GL_PATCHES) are eligible: their draw ops are consumed by
 * the expansion issue hook, not the direct encode entries. */
static int mglBatchOpsDisqualified(GLMContext ctx, const MGLDrawBatch *batch)
{
    if (!ctx || !batch) {
        return 1;
    }
    /* MGL_BATCH_OP_SET_VIEWPORT / SET_SCISSOR only encode slot 0.  Multi-
     * viewport array state (glViewportIndexedf*, glViewportArrayv) must take
     * per-batch host issue so mglRenderPassUpdateCurrentRenderEncoder uploads
     * all 16 Metal viewports/scissor rects. */
    if (ctx->active_state && ctx->active_state->viewport_array_set) {
        return 1;
    }
    MGLBatchOpsEligibleInputs in;
    memset(&in, 0, sizeof(in));
    in.draw_defer_enabled = ctx->draw_defer_enabled ? 1u : 0u;
    in.has_dynamic_uniform_bindings =
        batch->has_dynamic_uniform_bindings ? 1u : 0u;
    in.has_dynamic_vertex_bindings =
        batch->has_dynamic_vertex_bindings ? 1u : 0u;
    in.has_dynamic_texture_bindings =
        batch->has_dynamic_texture_bindings ? 1u : 0u;
    in.sampler_snapshots_mixed = batch->sampler_snapshots_mixed ? 1u : 0u;
    return !mglBatchOpsRecordEligible(&in);
}

static void mglPackStructUniformElement(const MGLBufferPlanEntry *entry,
                                        const BufferBaseTarget *buffers,
                                        uint32_t element,
                                        uint8_t *packed,
                                        uint32_t padded_size)
{
    memset(packed, 0, padded_size);
    const uint32_t struct_size = entry->struct_size;
    const GLuint loc_step = entry->loc_step;
    const GLuint elem_loc_start = element * loc_step;
    const GLuint elem_loc_end = (element + 1u) * loc_step;
    const GLuint elem_byte_start = element * struct_size;

    for (GLuint m = 0; m < entry->struct_member_count; m++) {
        const MGLBufferPlanStructMember *sm = &entry->struct_members[m];
        if (!mglRenderStructMemberInElementRange(
                sm->member_loc_off, elem_loc_start, elem_loc_end)) {
            continue;
        }
        const GLuint member_offset = mglRenderMemberOffsetInElement(
            sm->member_offset_in_elem, elem_byte_start);
        if (!mglRenderMemberOffsetInStruct(member_offset, struct_size)) {
            continue;
        }
        const GLint member_loc = sm->member_loc;
        if (!mglRenderBindableLocValid(member_loc,
                                       MAX_PLAIN_UNIFORM_LOCATIONS)) {
            continue;
        }
        if (sm->is_array_member) {
            const GLuint elem_stride = sm->member_array_stride;
            const GLuint src_stride = mglRenderStructPackSrcStride(
                sm->member_src_stride, elem_stride);
            for (GLint ai = 0; ai < (GLint)sm->member_size; ai++) {
                const GLint elem_loc = member_loc + ai;
                if (!mglRenderBindableLocValid(elem_loc,
                                               MAX_PLAIN_UNIFORM_LOCATIONS)) {
                    continue;
                }
                Buffer *mbuf = buffers[elem_loc].buf;
                if (!mbuf ||
                    !mglRenderCPUShadowReadable(
                        (const void *)(uintptr_t)mbuf->data.buffer_data,
                        mbuf->size)) {
                    continue;
                }
                if (mglRenderStructPackUseBulk(
                        ai, mbuf->size, sm->member_size, src_stride)) {
                    if (elem_stride == src_stride) {
                        const size_t copy_size =
                            (size_t)mglRenderClampCopyToStruct(
                                (uint64_t)member_offset, (uint64_t)mbuf->size,
                                (uint64_t)struct_size);
                        if (copy_size > 0) {
                            memcpy(packed + member_offset,
                                   (const void *)(uintptr_t)mbuf->data.buffer_data,
                                   copy_size);
                        }
                    } else {
                        const uint8_t *src =
                            (const uint8_t *)(uintptr_t)mbuf->data.buffer_data;
                        for (GLint sj = 0; sj < (GLint)sm->member_size; sj++) {
                            const size_t dest_off =
                                (size_t)member_offset +
                                (size_t)sj * (size_t)elem_stride;
                            const size_t copy_size =
                                (size_t)mglRenderClampCopyToStruct(
                                    (uint64_t)dest_off, (uint64_t)src_stride,
                                    (uint64_t)struct_size);
                            if (copy_size == 0) {
                                break;
                            }
                            memcpy(packed + dest_off,
                                   src + (size_t)sj * src_stride, copy_size);
                        }
                    }
                    break;
                }
                const size_t dest_off =
                    (size_t)member_offset + (size_t)ai * (size_t)elem_stride;
                size_t copy_size = (size_t)mbuf->size;
                if (copy_size > (size_t)src_stride) {
                    copy_size = (size_t)src_stride;
                }
                copy_size = (size_t)mglRenderClampCopyToStruct(
                    (uint64_t)dest_off, (uint64_t)copy_size,
                    (uint64_t)struct_size);
                if (copy_size > 0) {
                    memcpy(packed + dest_off,
                           (const void *)(uintptr_t)mbuf->data.buffer_data,
                           copy_size);
                }
            }
        } else {
            Buffer *mbuf = buffers[member_loc].buf;
            if (!mbuf ||
                !mglRenderCPUShadowReadable(
                    (const void *)(uintptr_t)mbuf->data.buffer_data,
                    mbuf->size)) {
                continue;
            }
            const size_t copy_size = (size_t)mglRenderClampCopyToStruct(
                (uint64_t)member_offset, (uint64_t)mbuf->size,
                (uint64_t)struct_size);
            if (copy_size > 0) {
                memcpy(packed + member_offset,
                       (const void *)(uintptr_t)mbuf->data.buffer_data,
                       copy_size);
            }
        }
    }
}

static void mglBatchOpsRecordStatePrefix(GLMContext ctx, MGLDrawBatch *batch,
                                         GLenum first_mode)
{
    mglBatchOpStreamDestroy(&batch->ops);
    if (!mglBatchOpStreamInit(&batch->ops, 8u)) {
        return;
    }

    /* The prefix describes the batch key — the same snapshot the legacy
     * restore applies — not whatever live state happens to be at append
     * time. */
    (void)mglBatchOpRecordViewport(&batch->ops,
                                   batch->key.viewport[0], batch->key.viewport[1],
                                   batch->key.viewport[2], batch->key.viewport[3],
                                   ctx->active_state->var.depth_range[0],
                                   ctx->active_state->var.depth_range[1]);
    /* SET_SCISSOR is emitted only when the key has scissor enabled; its
     * absence tells the consumer to leave the full-drawable rect (or track
     * last scissor) — GL_SCISSOR_TEST off has no Metal equivalent op. */
    if (batch->key.scissor_enabled) {
        (void)mglBatchOpRecordRect(&batch->ops, MGL_BATCH_OP_SET_SCISSOR,
                                   batch->key.scissor[0], batch->key.scissor[1],
                                   batch->key.scissor[2], batch->key.scissor[3]);
    }

    /* Sampled texture units the stage programs actually read.  Every
     * sampled unit gets ops — including units with no bound texture
     * (object=NULL) — so the consumer emits the fallback texture and
     * sampler instead of leaving whatever a previous batch bound in the
     * slot.  `slot` is the GL texture unit; mapping to Metal stage/slot
     * is the consumer's job via program sampler-resource reflection.
     * Array resources cannot be mapped per-element — disqualify. */
    {
        uint32_t sampled_units[TEXTURE_UNITS / 32] = {0};
        int sampled_array = 0;
        const int stages[2] = {_VERTEX_SHADER, _FRAGMENT_SHADER};
        for (int s = 0; s < 2; s++) {
            Program *prog = mglResolveProgramForStageFromState(ctx, stages[s]);
            if (!prog) {
                continue;
            }
            MGLShaderResourceList *list =
                &prog->shader_resources_list[stages[s]][_SAMPLED_IMAGE_RES];
            for (GLuint i = 0; i < list->count; i++) {
                MGLShaderResource *res = &list->list[i];
                if (res->is_array) {
                    sampled_array = 1;
                    continue;
                }
                const GLuint unit = mglTextureUnitForSampledResource(
                    res, prog, res->binding, stages[s]);
                if (unit < TEXTURE_UNITS) {
                    sampled_units[unit >> 5] |= 1u << (unit & 31u);
                }
            }
        }
        if (sampled_array) {
            mglBatchOpStreamDestroy(&batch->ops);
            batch->ops_eligible = false;
            return;
        }
        for (uint32_t w = 0; w < TEXTURE_UNITS / 32u; w++) {
            uint32_t mask = sampled_units[w];
            while (mask) {
                const uint32_t bit = (uint32_t)__builtin_ctz(mask);
                const uint32_t unit = w * 32u + bit;
                mask &= mask - 1u;
                /* A texture unit keeps one binding per GL target, and a
                 * unit can feed several sampled resources of different
                 * types (e.g. sampler2D + sampler2DMS —
                 * mglTextureForSampledResource has dedicated per-target
                 * resolution for exactly this).  active_textures[unit]
                 * only tracks the most recently bound object, so resolve
                 * each resource on this unit the same way the legacy
                 * sampled-bind path does.  The op carries a single
                 * object per unit: when the resources disagree (or mix a
                 * texture with no binding) the stream cannot represent
                 * the state — disqualify and let the legacy issue run. */
                Texture *unit_tex = NULL;
                int unit_tex_set = 0;
                int unit_tex_ambiguous = 0;
                for (int s = 0; s < 2 && !unit_tex_ambiguous; s++) {
                    Program *prog =
                        mglResolveProgramForStageFromState(ctx, stages[s]);
                    if (!prog) {
                        continue;
                    }
                    MGLShaderResourceList *rlist =
                        &prog->shader_resources_list[stages[s]]
                             [_SAMPLED_IMAGE_RES];
                    for (GLuint ri = 0; ri < rlist->count; ri++) {
                        MGLShaderResource *res = &rlist->list[ri];
                        if (res->is_array ||
                            mglTextureUnitForSampledResource(
                                res, prog, res->binding, stages[s]) !=
                                unit) {
                            continue;
                        }
                        const uint32_t lookup_type =
                            (uint32_t)mglDeclaredTextureTypeFromResource(res);
                        const uint32_t expected_type =
                            (uint32_t)mglExpectedTextureTypeForResource(
                                prog, stages[s], res);
                        Texture *resolved = mglTextureForSampledResource(
                            ctx, res, res->binding, stages[s],
                            lookup_type ? lookup_type : expected_type,
                            unit);
                        if (!unit_tex_set) {
                            unit_tex = resolved;
                            unit_tex_set = 1;
                        } else if (unit_tex != resolved) {
                            unit_tex_ambiguous = 1;
                            break;
                        }
                    }
                }
                if (unit_tex_ambiguous) {
                    mglBatchOpStreamDestroy(&batch->ops);
                    batch->ops_eligible = false;
                    return;
                }
                (void)mglBatchOpRecordBind(
                    &batch->ops, MGL_BATCH_OP_SET_TEXTURE, (uint16_t)unit,
                    unit_tex, 0);
                (void)mglBatchOpRecordBind(
                    &batch->ops, MGL_BATCH_OP_SET_SAMPLER, (uint16_t)unit,
                    ctx->active_state->texture_samplers[unit], 0);
            }
        }
    }

    /* Vertex buffer binding table: `slot` is the GL binding index and
     * `object` the GL Buffer* — mapping both to a Metal buffer index is the
     * consumer's job (the pipeline's vertex descriptor decides, the same
     * resolution the flush-side VBIND pass does).  stride/divisor are
     * vertex-descriptor state baked into the PSO, not bind-op payload.
     * Stream-merged batches draw from the transient vao_snapshot (its
     * bindings/attribs point at stream_vertex_buffer), not the live VAO. */
    const VertexArray *vao =
        batch->stream_merged
            ? (const VertexArray *)batch->vao_snapshot
            : ctx->active_state->vao;
    if (vao) {
        for (uint32_t i = 0; i < MGL_MAX_VERTEX_ATTRIB_BINDINGS; i++) {
            const BufferBinding *vb = &vao->bindings[i];
            if (vb->buffer) {
                (void)mglBatchOpRecordBind(&batch->ops,
                                           MGL_BATCH_OP_SET_VERTEX_BUFFER,
                                           (uint16_t)i, vb->buffer,
                                           (uint64_t)vb->offset);
            }
        }
        /* Attribs fed through the direct attrib->buffer path (no
         * binding-table index) get their own op kind: slot = attribute
         * index, object = the attrib's GL Buffer*.  The consumer maps
         * attribute -> BufferMap stream via the binding plan. */
        for (uint32_t att = 0; att < MAX_ATTRIBS; att++) {
            MGLResolvedVertexAttribBinding ra;
            memset(&ra, 0, sizeof(ra));
            if (mglRendererResolveVertexAttribBinding(
                    ctx, (VertexArray *)vao, att,
                    "batchRecordVertexAttribs", &ra) != 0 &&
                !ra.uses_binding_table && ra.buffer) {
                (void)mglBatchOpRecordBind(
                    &batch->ops, MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER,
                    (uint16_t)att, ra.buffer,
                    (uint64_t)ra.binding_offset);
            }
        }
    }

    /* Uniform buffer binding points: slot is the GL binding index and one
     * op kind covers both shader stages — which stage(s) a binding feeds
     * is the consumer's job via the program's resource reflection.  The
     * active_mask bitmap keeps this to the slots that are actually bound. */
    const BufferBase *ubo = &ctx->active_state->buffer_base[_UNIFORM_BUFFER];
    for (uint32_t w = 0; w < MGL_BUFFER_BASE_ACTIVE_WORDS; w++) {
        uint64_t mask = ubo->active_mask[w];
        while (mask) {
            const uint32_t bit = (uint32_t)__builtin_ctzll(mask);
            const uint32_t i = w * 64u + bit;
            mask &= mask - 1u;
            if (i >= MAX_BINDABLE_BUFFERS) {
                continue;
            }
            const BufferBaseTarget *t = &ubo->buffers[i];
            if (t->buf) {
                if (mglBatchOpRecordBind(&batch->ops,
                                         MGL_BATCH_OP_SET_UNIFORM_BUFFER,
                                         (uint16_t)i, t->buf,
                                         (uint64_t)t->offset) &&
                    !batch->state_snapshot) {
                    mglRetainBufferReference(t->buf);
                }
            }
        }
    }

    /* Default-block (plain) uniforms: per-program buffer tables indexed by
     * uniform location — the common glUniform* path, disjoint from the GL
     * UBO binding indices above, so these carry the PLAIN_UNIFORM flag and
     * the consumer resolves stage + Metal slot through program reflection.
     * Separable pipelines resolve each stage's own program; identical
     * program pointers are walked once. */
    {
        Program *progs[2] = {NULL, NULL};
        uint32_t nprogs = 0;
        const int stages[2] = {_VERTEX_SHADER, _FRAGMENT_SHADER};
        Program *stage_progs[2] = {NULL, NULL};
        uint32_t plain_epoch = 0u;
        for (uint32_t s = 0; s < 2u; s++) {
            Program *prog =
                mglResolveProgramForStageFromState(ctx, stages[s]);
            stage_progs[s] = prog;
            if (!prog) {
                continue;
            }
            uint32_t dup = 0;
            for (uint32_t p = 0; p < nprogs; p++) {
                if (progs[p] == prog) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) {
                progs[nprogs++] = prog;
                plain_epoch += prog->plain_uniform_mutation_epoch;
            }
        }
        bool can_inline_snap =
            (nprogs == 1u && ctx->batch_arena && ctx->batch_arena->enabled);
        if (can_inline_snap) {
            Program *p0 = progs[0];
            if (p0->shader_slots[_GEOMETRY_SHADER] ||
                p0->shader_slots[_TESS_CONTROL_SHADER] ||
                p0->shader_slots[_TESS_EVALUATION_SHADER]) {
                can_inline_snap = false;
            }
        }

        uint64_t struct_member_mask[MGL_PLAIN_UNIFORM_ACTIVE_WORDS];
        uint64_t inline_mask_local[MGL_PLAIN_UNIFORM_ACTIVE_WORDS];
        uint64_t failed_plain_mask[MGL_PLAIN_UNIFORM_ACTIVE_WORDS];
        memset(struct_member_mask, 0, sizeof(struct_member_mask));
        memset(inline_mask_local, 0, sizeof(inline_mask_local));
        memset(failed_plain_mask, 0, sizeof(failed_plain_mask));

        for (uint32_t s = 0; s < 2u; s++) {
            Program *prog = stage_progs[s];
            if (!prog) {
                continue;
            }
            /* Struct-packed default-block uniforms (including AIR's
             * air_uniforms_s0/s4 aggregate): pack into ctx->batch_arena at
             * draw-record time so subsequent glUniform* mutations (such as
             * iris_ChunkOffset) split batches cleanly without flushing the
             * command buffer. */
            const MGLBufferBindingPlan *bplan =
                mglBufferBindingPlanEnsureBuilt(prog);
            const MGLStageBufferPlan *splan =
                bplan ? mglStageBufferPlan(bplan, stages[s]) : NULL;
            if (!splan) {
                continue;
            }
            const int is_frag = (stages[s] == _FRAGMENT_SHADER) ? 1 : 0;
            for (uint32_t e = 0; e < splan->entry_count; e++) {
                const MGLBufferPlanEntry *entry = &splan->entries[e];
                if (entry->resource_type != _UNIFORM_CONSTANT_RES ||
                    !mglRenderBufferPlanIsStructPacked(entry->flags)) {
                    continue;
                }
                const uint32_t struct_size = entry->struct_size;
                const uint32_t padded_size =
                    (struct_size < 16u) ? 16u : struct_size;
                const bool can_pack_inline =
                    can_inline_snap && struct_size > 0u &&
                    struct_size <= 4096u;
                bool entry_all_inlined = can_pack_inline;
                for (uint32_t el = 0; el < entry->element_count; el++) {
                    bool el_inlined = false;
                    if (can_pack_inline) {
                        void *packed = arenaAlloc(ctx->batch_arena, padded_size);
                        if (packed) {
                            mglPackStructUniformElement(
                                entry, prog->plain_uniform_buffers, el,
                                (uint8_t *)packed, padded_size);
                            const uint32_t metal_slot =
                                mglBufferPlanMetalBindingForElement(entry, el);
                            if (metal_slot <= 65535u &&
                                mglBatchOpRecordStructPackedUniformInline(
                                    &batch->ops, (uint16_t)metal_slot, is_frag,
                                    packed, padded_size)) {
                                el_inlined = true;
                            }
                        }
                    }
                    if (!el_inlined) {
                        entry_all_inlined = false;
                        (void)mglBatchOpRecordStructPackedUniform(
                            &batch->ops, (uint16_t)e, is_frag, el);
                    }
                }
                for (GLuint m = 0; m < entry->struct_member_count; m++) {
                    const MGLBufferPlanStructMember *sm =
                        &entry->struct_members[m];
                    const GLint base_mloc = sm->member_loc;
                    const GLuint mcount =
                        (sm->is_array_member && sm->member_size > 1u)
                            ? sm->member_size
                            : 1u;
                    for (GLuint ai = 0; ai < mcount; ai++) {
                        const GLint loc = base_mloc + (GLint)ai;
                        if (loc >= 0 &&
                            loc < (GLint)MAX_PLAIN_UNIFORM_LOCATIONS) {
                            const uint32_t wi = (uint32_t)loc >> 6;
                            const uint64_t bm = 1ull << ((uint32_t)loc & 63u);
                            struct_member_mask[wi] |= bm;
                            if (entry_all_inlined) {
                                inline_mask_local[wi] |= bm;
                            } else {
                                failed_plain_mask[wi] |= bm;
                            }
                        }
                    }
                }
            }
        }

        for (uint32_t p = 0; p < nprogs; p++) {
            Program *prog = progs[p];
            for (uint32_t w = 0; w < MGL_PLAIN_UNIFORM_ACTIVE_WORDS; w++) {
                uint64_t mask = prog->plain_uniform_active_mask[w];
                while (mask) {
                    const uint32_t bit = (uint32_t)__builtin_ctzll(mask);
                    const uint32_t i = w * 64u + bit;
                    mask &= mask - 1u;
                    if (i >= MAX_PLAIN_UNIFORM_LOCATIONS) {
                        continue;
                    }
                    /* Already covered by a STRUCT_PACKED op above. */
                    if ((struct_member_mask[w] & (1ull << bit)) != 0ull) {
                        continue;
                    }
                    const BufferBaseTarget *t =
                        &prog->plain_uniform_buffers[i];
                    if (t->buf) {
                        if (can_inline_snap && t->buf->plain_uniform_slot &&
                            t->buf->data.buffer_data &&
                            t->buf->size > 0 && t->buf->size <= 256) {
                            const uint32_t sz = (uint32_t)t->buf->size;
                            const uint32_t pad = (sz < 16u) ? 16u : sz;
                            void *snap_bytes =
                                arenaAlloc(ctx->batch_arena, pad);
                            if (snap_bytes) {
                                memcpy(snap_bytes,
                                       (const void *)(uintptr_t)
                                           t->buf->data.buffer_data,
                                       sz);
                                if (pad > sz) {
                                    memset((uint8_t *)snap_bytes + sz, 0,
                                           pad - sz);
                                }
                                if (mglBatchOpRecordPlainUniformInline(
                                        &batch->ops, (uint16_t)i, snap_bytes,
                                        pad)) {
                                    inline_mask_local[w] |= (1ull << bit);
                                    continue;
                                }
                            }
                        }
                        failed_plain_mask[w] |= (1ull << bit);
                        if (mglBatchOpRecordPlainUniform(
                                &batch->ops, (uint16_t)i, t->buf,
                                (uint64_t)t->offset) &&
                            !batch->state_snapshot) {
                            mglRetainBufferReference(t->buf);
                        }
                    }
                }
            }
        }

        bool any_inlined = false;
        for (uint32_t w = 0; w < MGL_PLAIN_UNIFORM_ACTIVE_WORDS; w++) {
            inline_mask_local[w] &= ~failed_plain_mask[w];
            if (inline_mask_local[w] != 0ull) {
                any_inlined = true;
            }
        }
        batch->inline_plain_mask = NULL;
        if (any_inlined) {
            uint64_t *arena_mask = (uint64_t *)arenaAlloc(
                ctx->batch_arena, sizeof(inline_mask_local));
            if (arena_mask) {
                memcpy(arena_mask, inline_mask_local, sizeof(inline_mask_local));
                batch->inline_plain_mask = arena_mask;
            }
        }
        batch->recorded_plain_uniform_epoch = plain_epoch;
    }

    /* Encoder raster state that is not baked into the PSO, resolved with
     * the same helpers the flush sync (mgl_render_pass_sync_ops.c) uses so
     * the stream carries Metal-ready values.  Blend/depth-test/stencil/
     * fill-mode stay PSO material and are deliberately absent. */
    {
        GLMState *st = ctx->active_state;
        const int fs_sampled =
            mglRendererGetProgramBindingCount(ctx, _FRAGMENT_SHADER,
                                              _SAMPLED_IMAGE_RES) > 0
                ? 1
                : 0;
        const int sampled_pass =
            mglRenderSkipCullForSampledPass(st->framebuffer ? 1 : 0,
                                            st->caps.depth_test ? 1 : 0,
                                            fs_sampled, 0) != 0;
        const uint32_t cull = mglRenderCullModeFromGL(
            (st->caps.cull_face && !sampled_pass) ? 1 : 0,
            (uint32_t)st->var.cull_face_mode);
        (void)mglBatchOpRecordRaster(&batch->ops, MGL_BATCH_RASTER_CULL_MODE,
                                     MGL_BATCH_RASTER_CULL_MODE, cull);

        /* Same repair-then-resolve order as the sync path: an invalid
         * front_face falls back to CCW before the winding lookup. */
        const uint32_t front_face =
            mglRenderFrontFaceOrCCW((uint32_t)st->var.front_face);
        const MGLRasterOrientationPlan orient =
            mglRasterOrientationForState(st);
        const uint32_t winding = mglMaybeInvertMTLWinding(
            mglMTLWindingForGL((GLenum)front_face),
            orient.invert_winding != 0);
        (void)mglBatchOpRecordRaster(&batch->ops, MGL_BATCH_RASTER_FRONT_FACE,
                                     MGL_BATCH_RASTER_FRONT_FACE, winding);

        (void)mglBatchOpRecordRaster(
            &batch->ops, MGL_BATCH_RASTER_DEPTH_CLIP,
            MGL_BATCH_RASTER_DEPTH_CLIP,
            mglRenderDepthClipMode(st->caps.depth_clamp ? 1 : 0));

        /* Same per-mode decision the legacy check phase runs in
         * mglDrawApplyPolygonOffset (commands[0].mode): it yields the
         * encoder triangle-fill mode AND whether depth bias applies for
         * this draw mode — the coarse "any polygon-offset cap enabled"
         * check would wrongly bias point/line draws. */
        MGLRenderPolygonOffsetDecision poff = {0};
        (void)mglRenderPolygonOffsetDecision(
            (uint32_t)first_mode, 1,
            mglRenderDrawModeProducesPolygons((uint64_t)first_mode) ? 1 : 0,
            (uint32_t)st->var.polygon_mode,
            st->caps.polygon_offset_point ? 1 : 0,
            st->caps.polygon_offset_line ? 1 : 0,
            st->caps.polygon_offset_fill ? 1 : 0,
            &poff);
        (void)mglBatchOpRecordRaster(
            &batch->ops, MGL_BATCH_RASTER_TRIANGLE_FILL,
            MGL_BATCH_RASTER_TRIANGLE_FILL,
            (uint32_t)poff.triangle_fill_mode);
        if (poff.enable_depth_bias) {
            (void)mglBatchOpRecordDepthBias(
                &batch->ops, st->var.polygon_offset_units,
                st->var.polygon_offset_clamp, st->var.polygon_offset_factor);
        } else {
            (void)mglBatchOpRecordDepthBias(&batch->ops, 0.0f, 0.0f, 0.0f);
        }
    }
    batch->ops_eligible = true;
    MGL_PERF_INC(g_mglBatchOpsRecordedSinceSwap);
}

static void mglBatchOpsRecordCommand(GLMContext ctx, MGLDrawBatch *batch,
                                     const MGLDrawCommand *cmd,
                                     bool cmd_uses_elements,
                                     GLint payload_base_vertex)
{
    if (!ctx || !batch || !cmd) {
        return;
    }
    if (mglBatchOpsDisqualified(ctx, batch)) {
        if (batch->ops_eligible || batch->ops.ops) {
            mglBatchOpStreamDestroy(&batch->ops);
            batch->ops_eligible = false;
            batch->inline_plain_mask = NULL;
        }
        return;
    }
    if (batch->command_count == 0u) {
        mglBatchOpsRecordStatePrefix(ctx, batch, cmd->mode);
        if (!batch->ops_eligible) {
            return;
        }
    } else if (!batch->ops_eligible) {
        return;
    }

    /* Programs reading gl_DrawID need the reserved draw-params vertex
     * block re-emitted per draw; the op stream carries it as a payload
     * op the consumer writes before the draw.  base_vertex travels in
     * the payload (not the draw op) because stream-merge bakes the
     * source baseVertex into the transposed indices and stores 0 —
     * gl_BaseVertex still needs the original value. */
    if (batch->path_uses_shader_draw_params) {
        (void)mglBatchOpRecordPayload(
            &batch->ops, MGL_BATCH_OP_PAYLOAD_DRAW_ID,
            (uint32_t)cmd->draw_id, (uint64_t)(int64_t)payload_base_vertex);
    }
    /* PAYLOAD_DYN_BINDS marks which command the next draw belongs to.
     * Two consumers need it: dynamic-binding batches (uniform/vertex
     * range overrides applied to the merged state view) and indexed
     * draws whose element_buffer_name differs from the batch-base VAO
     * binding (host-path draws swap it into a transient VAO).  The
     * native encode path ignores the payload — it already gets the
     * element buffer from the per-command SET_INDEX_BUFFER op.  Batch
     * flags are updated by the merge before this runs; element_buffer_
     * name is a per-command field.  command_count is still the
     * pre-append index here (incremented after RecordCommand returns). */
    if (batch->has_dynamic_uniform_bindings ||
        batch->has_dynamic_vertex_bindings ||
        batch->has_dynamic_texture_bindings ||
        cmd->dynamic_vertex_binding_count > 0 ||
        cmd->dynamic_uniform_binding_count > 0 ||
        cmd->dynamic_texture_binding_count > 0 ||
        cmd->element_buffer_name != 0u) {
        (void)mglBatchOpRecordPayload(
            &batch->ops, MGL_BATCH_OP_PAYLOAD_DYN_BINDS,
            batch->command_count, 0);
    }
    if (cmd_uses_elements) {
        /* The element buffer is a per-command field (element_buffer_name),
         * so it is recorded per command, not in the batch prefix.  The GL
         * Buffer* is stored; resolving it to MTLBuffer stays consumer-side
         * like the texture binds above. */
        Buffer *ebo = mglDrawCommandElementBuffer(ctx, cmd);
        if (!ebo && batch->stream_index_buffer) {
            /* Stream-merge stores its transposed index data in a pooled
             * transient buffer whose name is 0, so the name lookup above
             * cannot resolve it; the batch field is the authoritative
             * source (same one the legacy stream issue consumes). */
            ebo = (Buffer *)batch->stream_index_buffer;
        }
        if (ebo) {
            (void)mglBatchOpRecordBind(&batch->ops, MGL_BATCH_OP_SET_INDEX_BUFFER,
                                       0, ebo, 0);
        }
        (void)mglBatchOpRecordDrawIndexed(&batch->ops, cmd->mode, cmd->count,
                                          cmd->indexType, cmd->indexBufferOffset,
                                          cmd->instanceCount,
                                          (int32_t)cmd->baseVertex,
                                          cmd->baseInstance);
    } else {
        (void)mglBatchOpRecordDraw(&batch->ops, cmd->mode, cmd->first,
                                   cmd->count, cmd->instanceCount,
                                   cmd->baseInstance);
    }

    /* The stream must describe the command that produced it; a mismatch
     * means a future direct-encode replay would draw something else. */
    if (!mglBatchOpsDrawMatches(&batch->ops, cmd->mode, cmd->first, cmd->count,
                                cmd->instanceCount, cmd_uses_elements ? 1 : 0,
                                cmd->indexType, cmd->indexBufferOffset,
                                (int32_t)cmd->baseVertex, cmd->baseInstance)) {
        MGL_PERF_INC(g_mglBatchOpsMismatchSinceSwap);
    }
}

/* Per-batch path inputs for the planner, captured once at the first
 * appended command.  These mirror exactly what mglBatchScheduleDrawBatch
 * derives at flush time (program cull distance, polygon-mode point for the
 * first draw mode, primitive restart for the first index type), so the
 * plan and the scheduler read the same inputs instead of the planner
 * guessing with zeroed fields. */
/* True when the draw's program carries a geometry-shader stage — same
 * predicate mglIssueGsIfNeeded applies (resolved stage program must own
 * the GS slot; covers monolithic programs and separable pipelines). */
static int mglBatchProgramHasGeometryStage(GLMContext ctx)
{
    Program *gs = mglResolveProgramForStageFromState(ctx, _GEOMETRY_SHADER);
    return (gs && gs->shader_slots[_GEOMETRY_SHADER]) ? 1 : 0;
}

static void mglBatchCapturePathInputs(GLMContext ctx, MGLDrawBatch *batch,
                                      const MGLDrawCommand *cmd)
{
    Program *p = mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    batch->path_uses_cull_distance = (p && p->uses_cull_distance) ? 1u : 0u;
    batch->path_uses_shader_draw_params =
        (p && p->uses_shader_draw_params) ? 1u : 0u;
    batch->path_has_geometry_shader =
        (uint8_t)mglBatchProgramHasGeometryStage(ctx);
    batch->path_polygon_mode_point =
        mglPolygonModePointForDrawMode(ctx, cmd->mode) ? 1u : 0u;
    /* Line mode drives the same draw-expansion decision tree in
     * mgl_draw_encode.cpp; the op consumer needs both bits. */
    batch->path_polygon_mode_line =
        mglPolygonModeLineForDrawMode(ctx, cmd->mode) ? 1u : 0u;
    uint32_t restart_index = 0u;
    batch->path_primitive_restart =
        (batch->uses_elements &&
         mglPrimitiveRestartIndexForType(ctx, cmd->indexType, &restart_index))
            ? 1u
            : 0u;

    /* Raw expansion inputs for op-stream replay: the consumer rebuilds an
     * MGLDrawEncodeState per draw op from these instead of reading
     * ctx->active_state at flush time. */
    batch->draw_polygon_mode = ctx->active_state->var.polygon_mode;
    batch->draw_primitive_restart =
        ctx->active_state->caps.primitive_restart ? 1u : 0u;
    batch->draw_primitive_restart_fixed =
        ctx->active_state->caps.primitive_restart_fixed_index ? 1u : 0u;
    batch->draw_primitive_restart_index =
        ctx->active_state->var.primitive_restart_index;
    batch->path_cull_face = ctx->active_state->caps.cull_face ? 1u : 0u;
    batch->path_cull_face_mode =
        (uint32_t)ctx->active_state->var.cull_face_mode;
    /* Draw-buffer selection is per-FBO state; capture the values the
     * bound FBO (or the default framebuffer's saved set) resolved to at
     * record time for the op-stream pass-match. */
    batch->path_draw_buffer = ctx->active_state->draw_buffer;
    batch->path_draw_buffer_count = ctx->active_state->draw_buffer_count;
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
        batch->path_draw_buffers[i] = ctx->active_state->draw_buffers[i];
    }
    batch->path_depth_test = ctx->active_state->caps.depth_test ? 1u : 0u;
    batch->path_stencil_test =
        ctx->active_state->caps.stencil_test ? 1u : 0u;
    batch->path_has_stencil_format = ctx->stencil_format.format ? 1u : 0u;
    batch->path_max_color_attachments =
        (uint8_t)ctx->active_state->max_color_attachments;
    batch->path_depth_writemask =
        ctx->active_state->var.depth_writemask ? 1u : 0u;
    batch->path_stencil_writemask =
        ctx->active_state->var.stencil_writemask ? 1u : 0u;
    batch->path_stencil_back_writemask =
        ctx->active_state->var.stencil_back_writemask ? 1u : 0u;
    batch->path_blend = ctx->active_state->caps.blend ? 1u : 0u;
    batch->path_framebuffer_srgb =
        ctx->active_state->caps.framebuffer_srgb ? 1u : 0u;
    batch->path_sampler_reduction = mglBatchInspectLiveSampledState(ctx, NULL);
    batch->path_clip_origin = (uint32_t)ctx->active_state->var.clip_origin;
    batch->path_point_sprite_coord_origin =
        (uint32_t)ctx->active_state->var.point_sprite_coord_origin;
    /* Encoder depth-stencil descriptor inputs + blend color + stencil
     * refs for the op-stream flush: these live on the encoder, not
     * in the PSO or the op stream, so each batch must carry its own
     * copy. */
    {
        GLMState *st = ctx->active_state;
        MGLRenderDepthStencilValues *dv = &batch->ds_values;
        memset(dv, 0, sizeof(*dv));
        dv->depth_func = (uint32_t)st->var.depth_func;
        dv->depth_writemask = st->var.depth_writemask ? 1u : 0u;
        dv->depth_test = st->caps.depth_test ? 1u : 0u;
        dv->stencil_test = st->caps.stencil_test ? 1u : 0u;
        dv->rasterizer_discard = st->caps.rasterizer_discard ? 1u : 0u;
        dv->stencil_func = (uint32_t)st->var.stencil_func;
        dv->stencil_fail = (uint32_t)st->var.stencil_fail;
        dv->stencil_pass_depth_fail =
            (uint32_t)st->var.stencil_pass_depth_fail;
        dv->stencil_pass_depth_pass =
            (uint32_t)st->var.stencil_pass_depth_pass;
        dv->stencil_writemask = (uint32_t)st->var.stencil_writemask;
        dv->stencil_value_mask = (uint32_t)st->var.stencil_value_mask;
        dv->stencil_ref = (uint32_t)st->var.stencil_ref;
        dv->stencil_back_func = (uint32_t)st->var.stencil_back_func;
        dv->stencil_back_fail = (uint32_t)st->var.stencil_back_fail;
        dv->stencil_back_pass_depth_fail =
            (uint32_t)st->var.stencil_back_pass_depth_fail;
        dv->stencil_back_pass_depth_pass =
            (uint32_t)st->var.stencil_back_pass_depth_pass;
        dv->stencil_back_writemask =
            (uint32_t)st->var.stencil_back_writemask;
        dv->stencil_back_value_mask =
            (uint32_t)st->var.stencil_back_value_mask;
        dv->stencil_back_ref = (uint32_t)st->var.stencil_back_ref;
        memcpy(dv->blend_color, st->var.blend_color,
               sizeof(dv->blend_color));
    }
}

void mglRecordDrawCommand(GLMContext ctx, const MGLDrawCommand *cmd)
{
    MGL_SIGNPOST_BEGIN(RecordDrawCommand);
    if (!ctx || !cmd) {
        MGL_SIGNPOST_END(RecordDrawCommand);
        return;
    }

    /* DrawCommand Recorder: keep the GL entry points shallow and capture a
     * validated draw into the deferred command buffer.  The Batch Builder and
     * Batch Queue stages below decide whether the command joins a direct batch
     * or a stream-merge batch. */
    mglFlushPendingDrawsForActiveTextures(ctx);
    mglFlushPendingDrawsBeforeFramebufferTextureWrites(ctx);

    MGLCommandBuffer *cb = &ctx->draw_command_buffer;
    uint32_t maxDrawsPerBatch = mglRuntimeMaxDrawsPerBatch();
    uint32_t maxBatchCount = mglRuntimeMaxBatchCount();
    bool cmd_uses_elements =
        (cmd->type != MGL_CMD_DRAW_ARRAYS &&
         cmd->type != MGL_CMD_DRAW_ARRAYS_INSTANCED &&
         cmd->type != MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE);

    /* A short snapshot ID is only valid for the current command buffer.
     * Avoid a later capacity flush invalidating an ID captured below. */
    if (cb->batch_count >= maxBatchCount) {
        MGL_PERF_INC(g_mglFlushReasonCapacitySinceSwap);
        mglFlushCommandBuffer(ctx);
    }

    MGLDrawCommand stored_cmd = *cmd;
    stored_cmd.sampler_snapshot_id = MGL_INVALID_SAMPLER_SNAPSHOT_ID;
    if (mglSamplerSnapshotEnabled() && !cb->sampler_snapshot_incomplete) {
        bool captured =
            mglCaptureSamplerSnapshot(ctx, &stored_cmd.sampler_snapshot_id);
        if (!captured && cb->total_commands > 0) {
            mglFlushCommandBuffer(ctx);
            captured =
                mglCaptureSamplerSnapshot(ctx, &stored_cmd.sampler_snapshot_id);
        }
        if (!captured) {
            cb->sampler_snapshot_incomplete = true;
            stored_cmd.sampler_snapshot_id = MGL_INVALID_SAMPLER_SNAPSHOT_ID;
        }
    }

    MGLStateKey key;
    mglComputeStateKey(ctx, cmd->mode, cmd_uses_elements, &key);
    const uint64_t cur_nodatamove_hash =
        ctx->active_state->cached_vertex_layout_nodatamove_hash;
    uint32_t cur_plain_epoch = 0u;
    {
        Program *vp = mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
        Program *fp = mglResolveProgramForStageFromState(ctx, _FRAGMENT_SHADER);
        if (vp) cur_plain_epoch += vp->plain_uniform_mutation_epoch;
        if (fp && fp != vp) cur_plain_epoch += fp->plain_uniform_mutation_epoch;
    }

    MGLStreamMergeCandidate streamCandidate;
    bool can_stream_merge = false;
    /* Cheap structural gate + early demotion check before paying for
     * mglPrepareStreamMergeCandidate (attrib walk + element index scan).
     * When the previous batch already differs only in UBO/VAO/EBO data
     * movement or sampler snapshot, demoting up front avoids preparing a
     * stream candidate that would immediately be discarded (~75% of MC draws). */
    bool stream_merge_demoted = false;
    if (mglStreamMergeCannotMergeCached(ctx)) {
        MGL_PERF_INC(g_mglStreamMergePrepareNegHitsSinceSwap);
    } else if (!mglEnvFlagIsEnabled(MGL_ENV_DISABLE_STREAM_MERGE) &&
               cmd->mode == GL_TRIANGLES && cmd->count > 0 &&
               cmd->instanceCount == 1 && cmd->baseInstance == 0 &&
               ctx->active_state->var.polygon_mode == GL_FILL &&
               !mglBatchProgramHasGeometryStage(ctx)) {
        if (cb->batch_count > 0) {
            MGLDrawBatch *last = &cb->batches[cb->batch_count - 1];
            bool last_keys_match = mglStateKeysEqual(&last->key, &key);
            if (last_keys_match &&
                (last->sampler_snapshots_mixed ||
                 last->sampler_snapshot_id != stored_cmd.sampler_snapshot_id)) {
                /* Once sampler state changes, keep subsequent draws in one
                 * mixed direct batch instead of consuming a stream batch per
                 * snapshot. */
                stream_merge_demoted = true;
            } else if (!last_keys_match) {
                const VertexArray *last_real_vao =
                    (const VertexArray *)(last->stream_merged
                                              ? last->source_vao
                                              : last->vao_snapshot);
                const CurrentVertexAttrib *last_attribs =
                    last->state_snapshot
                        ? (const CurrentVertexAttrib *)
                              &((const GLMState *)last->state_snapshot)
                                   ->current_vertex_attrib[0]
                        : ctx->active_state->current_vertex_attrib;
                bool tolerant_equal =
                    mglStateKeysEqualIgnoringUniformRanges(&last->key, &key) ||
                    mglStateKeysEqualIgnoringUniformAndElementRanges(
                        &last->key, &key, last_real_vao,
                        ctx->active_state->vao, last_attribs,
                        ctx->active_state->current_vertex_attrib,
                        cmd_uses_elements,
                        last->vertex_layout_nodatamove_hash,
                        cur_nodatamove_hash);
                if (tolerant_equal) {
                    /* Keys differ only in uniform-range identity or per-section
                     * data movement (per-draw UBO offsets / EBOs / vertex slices
                     * — MC 1.21.11 dynamic transforms and terrain sections).
                     * Demote to a direct draw so the dynamic-capture merge path
                     * can absorb it instead. */
                    stream_merge_demoted = true;
                    MGL_PERF_INC(g_mglStreamDemotedToDirectSinceSwap);
                }
            }
        }
        if (!stream_merge_demoted) {
            MGL_PERF_INC(g_mglStreamMergePrepareCallsSinceSwap);
            can_stream_merge =
                mglPrepareStreamMergeCandidate(ctx, cmd, cmd_uses_elements,
                                               &streamCandidate);
            if (can_stream_merge) {
                MGL_PERF_INC(g_mglStreamMergePrepareOkSinceSwap);
            }
        }
    }
    /*
     * Batch reuse is decoupled from stream-merge.  When keys match, non-
     * stream-merged draws can share a batch — each draw keeps its own
     * MGLDrawCommand (first/count/baseVertex) but reuses the shared
     * state_snapshot.  Hazard detection (mglFlushPendingDrawsForBuffer/
     * VertexArray/Texture) flushes the batch before any state change that
     * would invalidate the snapshot, so reuse is safe.
     */
    bool can_reuse_batch = true;

    /* Find matching batch (check last first for spatial locality).
     *
     * Batch matching uses memcmp on the full MGLStateKey struct (via
     * mglStateKeysEqual).  The key contains hash fields for texture
     * bindings, render state (blend/depth/stencil/etc.), and vertex layout.
     * A hash collision would cause two different states to be falsely merged
     * into one batch, resulting in the second draw using the first draw's
     * render or vertex state during replay.
     *
     * Collision probability: for N=128 batches, P(collision) ≈ N²/2^65
     * ≈ 2^-51, which is negligible.  The hash incorporates pointer
     * addresses (for textures) and ~50 state fields (for render state),
     * making intentional collision infeasible.  If correctness is ever
     * questioned, enable MGL_DEBUG_STREAM_MERGE to log batch merges. */
    MGLDrawBatch *batch = NULL;
    if (can_reuse_batch && cb->batch_count > 0) {
        MGLDrawBatch *last = &cb->batches[cb->batch_count - 1];
        const bool plain_epoch_matches =
            (!last->inline_plain_mask ||
             last->recorded_plain_uniform_epoch == cur_plain_epoch);
        bool keys_match = plain_epoch_matches &&
                          mglStateKeysEqual(&last->key, &key);
        if (keys_match &&
            last->uses_elements == cmd_uses_elements &&
            last->stream_merged == can_stream_merge &&
            (!can_stream_merge ||
             (last->stream_layout_hash == streamCandidate.layout_hash &&
              !last->sampler_snapshots_mixed &&
              last->sampler_snapshot_id == stored_cmd.sampler_snapshot_id)) &&
            last->command_count < maxDrawsPerBatch &&
            (!last->has_dynamic_uniform_bindings ||
             mglCaptureDynamicUniformRanges(ctx, last, &stored_cmd, true)) &&
            (!last->has_dynamic_texture_bindings ||
             mglCaptureDynamicTextureBindings(ctx, last, &stored_cmd)) &&
            (!last->has_dynamic_vertex_bindings ||
             mglCaptureDynamicVertexBindings(ctx, last, &stored_cmd))) {
            batch = last;
        } else if (plain_epoch_matches && !keys_match && !can_stream_merge &&
                   !last->stream_merged &&
                   last->uses_elements == cmd_uses_elements &&
                   last->command_count < maxDrawsPerBatch &&
                   mglStateKeysEqualIgnoringUniformRanges(&last->key, &key) &&
                   mglCaptureDynamicUniformRanges(
                       ctx, last, &stored_cmd,
                       last->has_dynamic_uniform_bindings) &&
                   (!last->has_dynamic_texture_bindings ||
                    mglCaptureDynamicTextureBindings(ctx, last, &stored_cmd)) &&
                   (!last->has_dynamic_vertex_bindings ||
                    mglCaptureDynamicVertexBindings(ctx, last, &stored_cmd))) {
            batch = last;
            batch->has_dynamic_uniform_bindings = true;
            batch->mdi_compatible = false;
        } else if (plain_epoch_matches && !keys_match &&
                   mglBindNoFlushEnabled() &&
                   !can_stream_merge && !last->stream_merged &&
                   last->uses_elements == cmd_uses_elements &&
                   last->command_count < maxDrawsPerBatch &&
                   mglStateKeysEqualIgnoringDynamicBindings(&last->key, &key)) {
            if (mglCaptureDynamicDrawBindings(ctx, last, &key, &stored_cmd)) {
                batch = last;
                if (stored_cmd.dynamic_vertex_binding_count > 0) {
                    batch->has_dynamic_vertex_bindings = true;
                }
                if (stored_cmd.dynamic_uniform_binding_count > 0) {
                    batch->has_dynamic_uniform_bindings = true;
                }
                if (stored_cmd.dynamic_texture_binding_count > 0) {
                    batch->has_dynamic_texture_bindings = true;
                }
                batch->mdi_compatible = false;
            } else {
                /* Compatible except VAO/UBO/texture bindings, but capture
                 * could not materialize a safe per-draw override. */
                MGL_PERF_INC(g_mglMergeRejectDynamicCaptureSinceSwap);
            }
        } else if (!keys_match) {
            MGL_PERF_INC(g_mglMergeRejectStateDiffersSinceSwap);
        } else if (last->command_count >= maxDrawsPerBatch) {
            MGL_PERF_INC(g_mglMergeRejectAppendFailedSinceSwap);
        }
    }
    if (!batch) {
        if (cb->batch_count >= maxBatchCount) {
            MGL_PERF_INC(g_mglFlushReasonCapacitySinceSwap);
            mglFlushCommandBuffer(ctx);
            if (cb->batch_count >= maxBatchCount) {
                /* The flush above did not free a batch slot (it is a no-op when
                 * the renderer handle is gone), so this draw cannot be stored.
                 * Report it: a silently dropped draw is indistinguishable from
                 * missing geometry and never reaches any PERF counter. */
                fprintf(stderr, "MGL Error: mglAppendDrawCommand: batch buffer full after flush\n");
                mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
                MGL_SIGNPOST_END(RecordDrawCommand);
                return;
            }
        }
        batch = &cb->batches[cb->batch_count];
        memset(batch, 0, sizeof(*batch));
        batch->sampler_snapshot_id = MGL_INVALID_SAMPLER_SNAPSHOT_ID;
        batch->key = key;
        batch->vertex_layout_nodatamove_hash = cur_nodatamove_hash;
        batch->uses_elements = cmd_uses_elements;
        /* The frontend command is zero-initialized and does not own the
         * command-buffer-local snapshot ID.  Check the normalized copy so a
         * draw without a sampler snapshot is not mistaken for snapshot 0. */
        batch->mdi_compatible = mglBatchInitMDICompatible(batch, &stored_cmd);

        if (can_stream_merge) {
            if (!mglInitializeStreamMergedBatch(ctx, batch, &streamCandidate)) {
                static unsigned long long s_streamMergeInitFailCount = 0;
                unsigned long long smInitHit = ++s_streamMergeInitFailCount;
                if (smInitHit <= 64ull || (smInitHit % 512ull) == 0ull) {
                    fprintf(stderr, "MGL Warning: stream merged batch init failed; falling back to normal deferred draw (hit=%llu)\n",
                            smInitHit);
                }
                mglReleaseBatch(ctx, batch);
                memset(batch, 0, sizeof(*batch));
                batch->sampler_snapshot_id = MGL_INVALID_SAMPLER_SNAPSHOT_ID;
                batch->key = key;
                batch->vertex_layout_nodatamove_hash = cur_nodatamove_hash;
                batch->mdi_compatible = false;
                batch->uses_elements = cmd_uses_elements;
                can_stream_merge = false;
            }
        }

        if (!can_stream_merge) {
            if (!mglInitializeOrShareBatchStateSnapshot(ctx, cb, batch,
                                                        &stored_cmd)) {
                fprintf(stderr, "MGL Error: mglAppendDrawCommand: state snapshot alloc failed\n");
                mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
                mglReleaseBatch(ctx, batch);
                memset(batch, 0, sizeof(*batch));
                MGL_SIGNPOST_END(RecordDrawCommand);
                return;
            }
        }

        cb->batch_count++;
    }

    if (can_stream_merge) {
        if (!mglAppendStreamMergedData(batch, &streamCandidate, cmd, &stored_cmd)) {
            MGL_PERF_INC(g_mglMergeRejectAppendFailedSinceSwap);
            static unsigned long long s_streamMergeAppendFailCount = 0;
            unsigned long long smAppendHit = ++s_streamMergeAppendFailCount;
            if (smAppendHit <= 64ull || (smAppendHit % 512ull) == 0ull) {
                fprintf(stderr, "MGL Warning: stream merged append failed; falling back to normal deferred draw (hit=%llu)\n",
                        smAppendHit);
            }
            if (batch->command_count == 0 &&
                cb->batch_count > 0 &&
                batch == &cb->batches[cb->batch_count - 1]) {
                mglReleaseBatch(ctx, batch);
                memset(batch, 0, sizeof(*batch));
                cb->batch_count--;
            }
            can_stream_merge = false;
            batch = NULL;
            if (!batch) {
                if (cb->batch_count >= maxBatchCount) {
                    MGL_PERF_INC(g_mglFlushReasonCapacitySinceSwap);
                    mglFlushCommandBuffer(ctx);
                    if (cb->batch_count >= maxBatchCount) {
                        fprintf(stderr, "MGL Error: mglAppendDrawCommand: fallback batch buffer full after flush\n");
                        mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
                        MGL_SIGNPOST_END(RecordDrawCommand);
                        return;
                    }
                }
                batch = &cb->batches[cb->batch_count];
                memset(batch, 0, sizeof(*batch));
                batch->sampler_snapshot_id = MGL_INVALID_SAMPLER_SNAPSHOT_ID;
                batch->key = key;
                batch->vertex_layout_nodatamove_hash = cur_nodatamove_hash;
                batch->mdi_compatible = false;
                batch->uses_elements = cmd_uses_elements;
                if (!mglInitializeOrShareBatchStateSnapshot(ctx, cb, batch,
                                                            &stored_cmd)) {
                    fprintf(stderr, "MGL Error: mglAppendDrawCommand: fallback state snapshot alloc failed\n");
                    mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
                    mglReleaseBatch(ctx, batch);
                    memset(batch, 0, sizeof(*batch));
                    MGL_SIGNPOST_END(RecordDrawCommand);
                    return;
                }
                cb->batch_count++;
            }
            uint16_t sampler_snapshot_id = stored_cmd.sampler_snapshot_id;
            stored_cmd = *cmd;
            stored_cmd.sampler_snapshot_id = sampler_snapshot_id;
        }
    }

    if (batch->command_count >= batch->command_capacity) {
        uint32_t newCapacity = batch->command_capacity ? batch->command_capacity * 2u : 64u;
        if (newCapacity < batch->command_capacity || newCapacity > maxDrawsPerBatch) {
            newCapacity = maxDrawsPerBatch;
        }
        if (newCapacity <= batch->command_count) {
            fprintf(stderr, "MGL Error: mglAppendDrawCommand: command capacity exhausted\n");
            mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
            MGL_SIGNPOST_END(RecordDrawCommand);
            return;
        }
        size_t newBytes = (size_t)newCapacity * sizeof(MGLDrawCommand);
        MGLDrawCommand *new_cmds;
        if (batch->arena_managed && ctx->batch_arena && ctx->batch_arena->enabled) {
            /* Arena path: allocate new block and copy; old block is
             * reclaimed on arena reset (no individual free). */
            new_cmds = (MGLDrawCommand *)arenaAlloc(ctx->batch_arena, newBytes);
            if (new_cmds && batch->commands && batch->command_count > 0) {
                memcpy(new_cmds, batch->commands,
                       (size_t)batch->command_count * sizeof(MGLDrawCommand));
            }
        } else {
            new_cmds = (MGLDrawCommand *)realloc(batch->commands, newBytes);
        }
        if (!new_cmds) {
            fprintf(stderr, "MGL Error: mglAppendDrawCommand: realloc failed\n");
            mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
            if (batch->command_count == 0 &&
                cb->batch_count > 0 &&
                batch == &cb->batches[cb->batch_count - 1]) {
                mglReleaseBatch(ctx, batch);
                memset(batch, 0, sizeof(*batch));
                cb->batch_count--;
            }
            MGL_SIGNPOST_END(RecordDrawCommand);
            return;
        }
        batch->commands = new_cmds;
        batch->command_capacity = newCapacity;
    }
    mglUpdateBatchSamplerSnapshotState(batch, stored_cmd.sampler_snapshot_id);
    /* gl_BaseVertex for the shader draw-params block: the source
     * command's baseVertex, preserved even when stream-merge baked it
     * into the transposed indices and zeroed stored_cmd->baseVertex. */
    stored_cmd.shader_base_vertex = cmd->baseVertex;
    if (batch->command_count == 0u) {
        mglBatchCapturePathInputs(ctx, batch, &stored_cmd);
    }
    /* Mode-derived flag updated per command, not just at capture: the
     * state key collapses every emulated mode (patches, fans, quads,
     * adjacency) into primitive_type 0xFF, so a batch could in principle
     * mix GL_PATCHES with another emulated mode — flag it if ANY
     * appended draw is GL_PATCHES. */
    batch->path_is_patches |= (stored_cmd.mode == GL_PATCHES) ? 1u : 0u;
    /* Image binds flush pending draws, so the flag is uniform within a
     * batch in practice; still OR per command for safety. */
    if (!batch->path_uses_images && ctx->active_state) {
        GLMState *st = ctx->active_state;
        GLuint miu = st->var.max_image_units;
        if (miu > TEXTURE_UNITS) miu = TEXTURE_UNITS;
        for (GLuint iu = 0; iu < miu; iu++) {
            if (st->image_units[iu].tex) {
                batch->path_uses_images = 1u;
                break;
            }
        }
    }
    /* Stream-merged appends record ops too: stored_cmd already carries
     * the merged index buffer + byte offset, and merged output is always
     * indexed (the merge rewrites every draw through stream_index_buffer)
     * regardless of the source command's element flag. */
    mglBatchOpsRecordCommand(ctx, batch, &stored_cmd,
                             cmd_uses_elements || can_stream_merge,
                             stored_cmd.shader_base_vertex);
    batch->commands[batch->command_count] = stored_cmd;
    batch->command_count++;
    cb->total_commands++;

    mglBatchUpdateMDIOnAppend(batch, &stored_cmd);

    if (batch->uses_elements) {
        cb->element_cmd_count++;
    } else {
        cb->array_cmd_count++;
    }

    const uint64_t *inline_plain_mask =
        batch->ops_eligible ? batch->inline_plain_mask : NULL;
    if (can_stream_merge) {
        mglTrackPendingBaseBufferReads(ctx, inline_plain_mask);
    } else {
        mglTrackPendingDrawBufferReads(ctx, cmd, cmd_uses_elements,
                                       inline_plain_mask);
    }
    mglTrackPendingSampledTextureReads(ctx);
    mglTrackPendingFramebufferTextureWrites(ctx);
    MGL_SIGNPOST_END(RecordDrawCommand);
}

/* Batch-record glMultiDrawElementsBaseVertex: GL state is invariant across
 * all sub-draws in one MultiDraw call, so run full mglRecordDrawCommand on
 * the first non-zero sub-draw (hazard flushes, sampler snapshot, state key,
 * op-stream prefix, base-buffer & texture hazard tracking) and fast-append
 * the remaining sub-draws into the same direct/MDI batch without re-hashing
 * samplers, recomputing keys, or probing stream-merge per sub-draw. */
void mglRecordMultiDrawElementsBaseVertex(GLMContext ctx, GLenum mode,
                                          const GLsizei *count, GLenum type,
                                          const void *const *indices,
                                          GLsizei drawcount,
                                          const GLint *basevertex,
                                          GLuint element_buffer_name)
{
    if (!ctx || !count || !indices || !basevertex || drawcount <= 0) {
        return;
    }
    const uint32_t maxDrawsPerBatch = mglRuntimeMaxDrawsPerBatch();
    MGLCommandBuffer *cb = &ctx->draw_command_buffer;

    MGLDrawBatch *fast_batch = NULL;
    uint16_t fast_sampler_id = MGL_INVALID_SAMPLER_SNAPSHOT_ID;
    uint32_t fast_hazard_start = 0u;

    for (GLsizei i = 0; i < drawcount; i++) {
        if (count[i] == 0) {
            continue;
        }
        MGLDrawCommand cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.type = MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX;
        cmd.mode = mode;
        cmd.count = count[i];
        cmd.indexType = type;
        cmd.indexBufferOffset = (GLuint)(uintptr_t)indices[i];
        cmd.element_buffer_name = element_buffer_name;
        cmd.baseVertex = basevertex[i];
        cmd.instanceCount = 1;
        cmd.draw_id = (GLint)i;

        if (fast_batch &&
            cb->batch_count > 0 &&
            fast_batch == &cb->batches[cb->batch_count - 1] &&
            fast_batch->command_count < maxDrawsPerBatch) {
            if (fast_batch->command_count >= fast_batch->command_capacity) {
                uint32_t remaining = (uint32_t)(drawcount - i);
                uint32_t desired = fast_batch->command_count + remaining;
                if (desired < fast_batch->command_count ||
                    desired > maxDrawsPerBatch) {
                    desired = maxDrawsPerBatch;
                }
                uint32_t newCap = fast_batch->command_capacity
                                      ? fast_batch->command_capacity * 2u
                                      : 64u;
                while (newCap < desired && newCap < maxDrawsPerBatch) {
                    newCap *= 2u;
                }
                if (newCap > maxDrawsPerBatch) {
                    newCap = maxDrawsPerBatch;
                }
                size_t newBytes = (size_t)newCap * sizeof(MGLDrawCommand);
                MGLDrawCommand *new_cmds = NULL;
                if (fast_batch->arena_managed && ctx->batch_arena &&
                    ctx->batch_arena->enabled) {
                    new_cmds =
                        (MGLDrawCommand *)arenaAlloc(ctx->batch_arena, newBytes);
                    if (new_cmds && fast_batch->commands &&
                        fast_batch->command_count > 0) {
                        memcpy(new_cmds, fast_batch->commands,
                               (size_t)fast_batch->command_count *
                                   sizeof(MGLDrawCommand));
                    }
                } else {
                    new_cmds = (MGLDrawCommand *)realloc(fast_batch->commands,
                                                         newBytes);
                }
                if (!new_cmds) {
                    if (fast_batch->command_count > fast_hazard_start) {
                        mglTrackPendingMultiDrawVertexIndexReads(
                            ctx, type, element_buffer_name,
                            fast_batch->commands, fast_hazard_start,
                            fast_batch->command_count - fast_hazard_start);
                    }
                    fast_batch = NULL;
                    fast_hazard_start = 0u;
                    mglRecordDrawCommand(ctx, &cmd);
                    continue;
                }
                fast_batch->commands = new_cmds;
                fast_batch->command_capacity = newCap;
            }
            cmd.sampler_snapshot_id = fast_sampler_id;
            cmd.shader_base_vertex = cmd.baseVertex;
            mglBatchOpsRecordCommand(ctx, fast_batch, &cmd, true,
                                     cmd.shader_base_vertex);
            fast_batch->commands[fast_batch->command_count++] = cmd;
            cb->total_commands++;
            cb->element_cmd_count++;
            mglBatchUpdateMDIOnAppend(fast_batch, &cmd);
            continue;
        }

        if (fast_batch && fast_batch->command_count > fast_hazard_start) {
            mglTrackPendingMultiDrawVertexIndexReads(
                ctx, type, element_buffer_name, fast_batch->commands,
                fast_hazard_start,
                fast_batch->command_count - fast_hazard_start);
        }
        mglRecordDrawCommand(ctx, &cmd);
        fast_batch = NULL;
        fast_hazard_start = 0u;
        if (cb->batch_count > 0) {
            MGLDrawBatch *cur = &cb->batches[cb->batch_count - 1];
            if (cur->uses_elements &&
                !cur->stream_merged &&
                !cur->has_dynamic_uniform_bindings &&
                !cur->has_dynamic_vertex_bindings &&
                !cur->has_dynamic_texture_bindings &&
                !cur->sampler_snapshots_mixed &&
                cur->command_count > 0) {
                fast_batch = cur;
                fast_sampler_id = cur->commands[cur->command_count - 1]
                                      .sampler_snapshot_id;
                fast_hazard_start = cur->command_count;
            }
        }
    }
    if (fast_batch && fast_batch->command_count > fast_hazard_start) {
        mglTrackPendingMultiDrawVertexIndexReads(
            ctx, type, element_buffer_name, fast_batch->commands,
            fast_hazard_start, fast_batch->command_count - fast_hazard_start);
    }
}


/*
 * mglFlushCommandBuffer — lowest-level flush, submitting the deferred draw
 * buffer to Metal
 *
 * Trigger: when batch_count > 0, submit the encoded deferred draws to the
 * Metal backend for execution via mglRendererFlushDrawBuffer(ctx).
 * Guarantee: final rendezvous of every hazard-detection flush; after the call
 * all per-CB read/write tracking arrays are cleared.
 * Overflow degradation: none (this function performs no hazard detection; it
 * only submits).
 */
void mglFlushCommandBuffer(GLMContext ctx)
{
    if (!ctx) return;

    MGLCommandBuffer *cb = &ctx->draw_command_buffer;
    if (cb->batch_count == 0) return;

    MGL_PERF_INC(g_mglFlushTotalSinceSwap);
    mglRendererFlushDrawBuffer(ctx);
    ctx->tex_write_epoch++;
}

/*
 * mglFlushPendingDraws — unconditional full flush (no hazard detection)
 *
 * Trigger: unconditionally call mglFlushCommandBuffer when draw_defer_enabled
 * is set; no hazard detection is performed.
 * Guarantee: used for any state change that could broadly invalidate pending
 * draws (e.g. broad GL state resets); conservatively guarantees all encoded
 * draws are submitted before later operations proceed.
 * Overflow degradation: this function is itself a full flush, equivalent to
 * the final behavior after overflow degradation.
 */
void mglFlushPendingDraws(GLMContext ctx)
{
    if (!ctx) return;
    if (mglRenderV2OnlyEnabled() && ctx->fe_recorder) {
        /* The draw that still owns the read framebuffer is in the packet
         * stream, not the legacy batch. Finish it before a copy or read. */
        mglRecorderFlush(ctx->fe_recorder);
        mglRenderV2Drain();
    }
    if (!ctx->draw_defer_enabled) return;
    mglFlushCommandBuffer(ctx);
}

/* MooGL-style eager submit (MGL_EAGER_COMMIT): commit the current command
 * buffer once work is already encoded instead of waiting for the next
 * pass boundary or swap.  Callers must have drained pending draws first
 * (mglFlushPendingDraws) — FlushCommandBuffer's own draw drain then
 * no-ops, and deferred batches stay deferred for callers that skip the
 * drain.  Gates on currentCommandBufferHasWork so an empty CB is never
 * committed. */
void mglFlushCommitEncodedWork(GLMContext ctx)
{
    if (!ctx || !mglEnvFlagIsEnabled(MGL_ENV_EAGER_COMMIT)) {
        return;
    }
    MGLRendererBackendLease backend_lease = {};
    if (mglRendererBackendBeginContext(ctx, &backend_lease) != 0) {
        return;
    }
    void *renderer = ctx->platform_renderer_shell;
    if (renderer) {
        MGLRendererStateView areas;
        mglRendererFillStateView(renderer, &areas);
        if (areas.batching && areas.batching->currentCommandBufferHasWork) {
            mglRenderPassFlushCommandBuffer(renderer, 0);
        }
    }
    mglRendererBackendEnd(&backend_lease);
}

const char *mglDrawCommandTypeName(MGLDrawCommandType type)
{
    switch (type) {
        case MGL_CMD_DRAW_ARRAYS: return "draw_arrays";
        case MGL_CMD_DRAW_ELEMENTS: return "draw_elements";
        case MGL_CMD_DRAW_ARRAYS_INSTANCED: return "draw_arrays_instanced";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED: return "draw_elements_instanced";
        case MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX: return "draw_elements_base_vertex";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX: return "draw_elements_instanced_base_vertex";
        case MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE: return "draw_arrays_instanced_base_instance";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE: return "draw_elements_instanced_base_instance";
        case MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE: return "draw_elements_instanced_base_vertex_base_instance";
        default: return "unknown";
    }
}

bool mglDrawCommandUsesElements(const MGLDrawCommand *cmd)
{
    if (!cmd) {
        return false;
    }

    switch (cmd->type) {
        case MGL_CMD_DRAW_ARRAYS:
        case MGL_CMD_DRAW_ARRAYS_INSTANCED:
        case MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE:
            return false;
        default:
            return true;
    }
}

Buffer *mglDrawCommandElementBuffer(GLMContext ctx, const MGLDrawCommand *cmd)
{
    if (!ctx || !cmd || cmd->element_buffer_name == 0u)
        return NULL;
    return findBuffer(ctx, cmd->element_buffer_name);
}

Buffer *mglNamedBuffer(GLMContext ctx, GLuint name)
{
    if (!ctx || name == 0u)
        return NULL;
    return findBuffer(ctx, name);
}

Texture *mglNamedTexture(GLMContext ctx, GLuint name)
{
    if (!ctx || name == 0u)
        return NULL;
    return findTexture(ctx, name);
}

/* ---- op-stream consume side: bind resolution ----
 *
 * mgl_batch_mtl_replay_ops resolves every bind op through an injected
 * callback; this is the batch-aware implementation the flush-side
 * materialization pass installs.  It runs with the live GLMContext (for
 * object tables and program lookup) plus the batch being replayed (for
 * key-derived program/VAO identity) — it must NOT read
 * ctx->active_state as the batch's state source.
 *
 * Coverage is incremental: SET_INDEX_BUFFER resolves today via
 * mglBufferMtl (the backend materializes lazily; the pre-materialization
 * pass is expected to have touched the buffer already).  The remaining
 * kinds need the per-batch binding plan (GL slot -> Metal slot) that the
 * buffer-map external-binding-source refactor produces; until then they
 * return 0 and the caller falls back to the legacy path. */
/* Resolve a GL UBO binding point or plain-uniform location into one
 * buffer bind per consuming (stage, element).  The program's cached
 * MGLBufferBindingPlan maps client bindings (GL binding index for UBOs,
 * uniform location for plain uniforms) to Metal argument slots; the op
 * already carries the recorded GL Buffer* + offset, which is the same
 * BufferBaseTarget/plain_uniform_buffers slot the plan path reads.
 * Returns the number of resolutions written, or -1 on failure. */
/* Mirror the legacy stage-bind buffer preparation
 * (mgl_stage_buffer_bind.c): materialize the backend MTLBuffer on first
 * bind, then flush CPU-dirty shadow data through the CoW path so the
 * snapshot bound here carries the content as of this draw — the
 * op-stream flush has no bind stage to do it. */
static void *mglBatchResolveBufferMtl(MGLBatchBindResolveCtx *rc,
                                      Buffer *glBuf)
{
    if (!glBuf || !rc->renderer) {
        return NULL;
    }
    if (!mglBufferMtl(glBuf)) {
        mglRendererBindMTLBuffer(rc->renderer, glBuf);
    }
    if (!mglBufferMtl(glBuf)) {
        /* Transient stream-merge buffers materialize through the
         * process-buffer port (same call the legacy stream issue makes
         * before binding stream_index_buffer), not BindMTLBuffer. */
        (void)mglRendererProcessBuffer(rc->renderer, glBuf);
    }
    if (mglBufferMtl(glBuf) &&
        mglRenderBufferHasCPUDirty(glBuf->data.dirty_bits)) {
        (void)mglRendererUpdateDirtyBuffer(rc->renderer, glBuf);
    }
    return mglBufferMtl(glBuf);
}

static int mglBatchResolveStructPackedUniform(
    MGLBatchBindResolveCtx *rc, const MGLBatchOp *op,
    MGLBatchOpBindResolution *out, uint32_t max_out)
{
    if (!rc || !op || !out || max_out == 0u) {
        return -1;
    }
    const int stage = (op->flags & MGL_BATCH_OP_BIND_STAGE_FRAGMENT)
                          ? _FRAGMENT_SHADER
                          : _VERTEX_SHADER;
    if ((op->flags & MGL_BATCH_OP_BIND_INLINE_SNAPSHOT) != 0u &&
        op->u.bind.object && op->u.bind.offset > 0u) {
        memset(&out[0], 0, sizeof(out[0]));
        out[0].inline_bytes = op->u.bind.object;
        out[0].inline_length = (uint32_t)op->u.bind.offset;
        out[0].metal_slot = (uint32_t)op->slot;
        out[0].is_vertex_stage = (stage == _VERTEX_SHADER) ? 1u : 0u;
        return 1;
    }
    const uint16_t entry_idx = op->slot;
    const uint32_t element = (uint32_t)op->u.bind.offset;

    /* Cache hit: preflight already packed this (stage, entry, element) into
     * rc->inline_pack_buf; replay reuses the exact bytes with zero work. */
    for (uint8_t ci = 0; ci < rc->struct_pack_count; ci++) {
        if (rc->struct_pack_cache[ci].stage == (uint8_t)stage &&
            rc->struct_pack_cache[ci].entry_index == entry_idx &&
            rc->struct_pack_cache[ci].element == element) {
            memset(&out[0], 0, sizeof(out[0]));
            out[0].inline_bytes =
                rc->inline_pack_buf + rc->struct_pack_cache[ci].offset;
            out[0].inline_length = rc->struct_pack_cache[ci].length;
            out[0].metal_slot = rc->struct_pack_cache[ci].metal_slot;
            out[0].is_vertex_stage = (stage == _VERTEX_SHADER) ? 1u : 0u;
            return 1;
        }
    }

    Program *prog = rc->vplan.stage_programs[stage];
    if (!prog) {
        g_mglBatchOpsFailWhy = "binds:plain_struct";
        return -1;
    }
    const MGLBufferBindingPlan *bplan = mglBufferBindingPlanEnsureBuilt(prog);
    const MGLStageBufferPlan *splan =
        bplan ? mglStageBufferPlan(bplan, stage) : NULL;
    if (!splan || entry_idx >= splan->entry_count) {
        g_mglBatchOpsFailWhy = "binds:plain_struct";
        return -1;
    }
    const MGLBufferPlanEntry *entry = &splan->entries[entry_idx];
    if (entry->resource_type != _UNIFORM_CONSTANT_RES ||
        !mglRenderBufferPlanIsStructPacked(entry->flags) ||
        element >= entry->element_count || entry->struct_size == 0u ||
        entry->struct_size > 4096u) {
        g_mglBatchOpsFailWhy = "binds:plain_struct";
        return -1;
    }

    const uint32_t struct_size = entry->struct_size;
    const uint32_t padded_size = (struct_size < 16u) ? 16u : struct_size;
    const uint32_t aligned_off = (rc->inline_pack_used + 15u) & ~15u;
    if (aligned_off + padded_size > sizeof(rc->inline_pack_buf) ||
        rc->struct_pack_count >=
            (uint8_t)(sizeof(rc->struct_pack_cache) /
                      sizeof(rc->struct_pack_cache[0]))) {
        g_mglBatchOpsFailWhy = "binds:plain_struct_ovf";
        return -1;
    }

    uint8_t *packed = rc->inline_pack_buf + aligned_off;
    mglPackStructUniformElement(entry, prog->plain_uniform_buffers, element,
                                packed, padded_size);

    const uint32_t metal_slot =
        mglBufferPlanMetalBindingForElement(entry, element);
    const uint8_t ci = rc->struct_pack_count++;
    rc->struct_pack_cache[ci].stage = (uint8_t)stage;
    rc->struct_pack_cache[ci].entry_index = entry_idx;
    rc->struct_pack_cache[ci].element = element;
    rc->struct_pack_cache[ci].metal_slot = metal_slot;
    rc->struct_pack_cache[ci].offset = aligned_off;
    rc->struct_pack_cache[ci].length = padded_size;
    rc->inline_pack_used = aligned_off + padded_size;

    memset(&out[0], 0, sizeof(out[0]));
    out[0].inline_bytes = packed;
    out[0].inline_length = padded_size;
    out[0].metal_slot = metal_slot;
    out[0].is_vertex_stage = (stage == _VERTEX_SHADER) ? 1u : 0u;
    return 1;
}

static int mglBatchResolveStageBufferBinds(
    MGLBatchBindResolveCtx *rc, const MGLBatchOp *op,
    int wantPlainUniform, MGLBatchOpBindResolution *out, uint32_t max_out)
{
    if (wantPlainUniform &&
        (op->flags & MGL_BATCH_OP_BIND_STRUCT_PACKED) != 0u) {
        return mglBatchResolveStructPackedUniform(rc, op, out, max_out);
    }
    const MGLBatchVertexBindingPlan *vplan = &rc->vplan;
    const int rtype =
        wantPlainUniform ? _UNIFORM_CONSTANT_RES : _UNIFORM_BUFFER_RES;
    int n = 0;
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        Program *prog = vplan->stage_programs[stage];
        if (!prog) {
            continue;
        }
        const MGLBufferBindingPlan *bplan =
            mglBufferBindingPlanEnsureBuilt(prog);
        const MGLStageBufferPlan *splan =
            bplan ? mglStageBufferPlan(bplan, stage) : NULL;
        if (!splan) {
            continue;
        }
        if (wantPlainUniform) {
            if (!splan->plain_loc_metal_slot ||
                op->slot >= MAX_PLAIN_UNIFORM_LOCATIONS) {
                continue;
            }
            const int16_t metal_slot = splan->plain_loc_metal_slot[op->slot];
            if (metal_slot < 0) {
                continue;
            }
            if (n >= (int)max_out) {
                return -1;
            }
            if ((op->flags & MGL_BATCH_OP_BIND_INLINE_SNAPSHOT) != 0u &&
                op->u.bind.object && op->u.bind.offset > 0u) {
                memset(&out[n], 0, sizeof(out[n]));
                out[n].inline_bytes = op->u.bind.object;
                out[n].inline_length = (uint32_t)op->u.bind.offset;
                out[n].metal_slot = (uint32_t)metal_slot;
                out[n].is_vertex_stage = (stage == _VERTEX_SHADER) ? 1u : 0u;
                n++;
                continue;
            }
            Buffer *glBuf = (Buffer *)op->u.bind.object;
            if (glBuf && glBuf->plain_uniform_slot && !mglBufferMtl(glBuf) &&
                glBuf->data.buffer_data && glBuf->size > 0 &&
                glBuf->size <= 4096) {
                const uint32_t sz = (uint32_t)glBuf->size;
                const uint32_t pad = (sz < 16u) ? 16u : sz;
                const void *src =
                    (const void *)(uintptr_t)glBuf->data.buffer_data;
                const void *bind_ptr = src;
                if (pad > sz) {
                    const uint32_t aoff = (rc->inline_pack_used + 15u) & ~15u;
                    if (aoff + pad <= sizeof(rc->inline_pack_buf)) {
                        uint8_t *dst = rc->inline_pack_buf + aoff;
                        memset(dst, 0, pad);
                        memcpy(dst, src, sz);
                        rc->inline_pack_used = aoff + pad;
                        bind_ptr = dst;
                    } else {
                        bind_ptr = NULL;
                    }
                }
                if (bind_ptr) {
                    memset(&out[n], 0, sizeof(out[n]));
                    out[n].inline_bytes = bind_ptr;
                    out[n].inline_length = pad;
                    out[n].metal_slot = (uint32_t)metal_slot;
                    out[n].is_vertex_stage =
                        (stage == _VERTEX_SHADER) ? 1u : 0u;
                    n++;
                    continue;
                }
            }
            void *mtl = mglBatchResolveBufferMtl(rc, glBuf);
            if (!mtl) {
                g_mglBatchOpsFailWhy =
                    glBuf ? "binds:plain_nomtl" : "binds:plain_null";
                return -1;
            }
            memset(&out[n], 0, sizeof(out[n]));
            out[n].mtl_object = mtl;
            out[n].offset = op->u.bind.offset;
            out[n].metal_slot = (uint32_t)metal_slot;
            out[n].is_vertex_stage = (stage == _VERTEX_SHADER) ? 1u : 0u;
            n++;
            continue;
        }
        for (uint32_t e = 0; e < splan->entry_count; e++) {
            const MGLBufferPlanEntry *entry = &splan->entries[e];
            if ((int)entry->resource_type != rtype ||
                entry->resource_index >=
                    prog->shader_resources_list[stage][rtype].count) {
                continue;
            }
            /* Struct-packed plain uniforms are emitted and resolved by their
             * own MGL_BATCH_OP_BIND_STRUCT_PACKED op; skip member ops here. */
            if (wantPlainUniform &&
                mglRenderBufferPlanIsStructPacked(entry->flags)) {
                continue;
            }
            MGLShaderResource *res =
                &prog->shader_resources_list[stage][rtype]
                     .list[entry->resource_index];
            for (uint32_t el = 0; el < entry->element_count; el++) {
                if (mglBufferPlanClientBindingForElement(entry, res, el) !=
                    op->slot) {
                    continue;
                }
                if (n >= (int)max_out) {
                    return -1;
                }
                Buffer *glBuf = (Buffer *)op->u.bind.object;
                if (wantPlainUniform && glBuf && glBuf->plain_uniform_slot &&
                    !mglBufferMtl(glBuf) && glBuf->data.buffer_data &&
                    glBuf->size > 0 && glBuf->size <= 4096) {
                    const uint32_t sz = (uint32_t)glBuf->size;
                    const uint32_t pad = (sz < 16u) ? 16u : sz;
                    const void *src =
                        (const void *)(uintptr_t)glBuf->data.buffer_data;
                    const void *bind_ptr = src;
                    if (pad > sz) {
                        const uint32_t aoff =
                            (rc->inline_pack_used + 15u) & ~15u;
                        if (aoff + pad <= sizeof(rc->inline_pack_buf)) {
                            uint8_t *dst = rc->inline_pack_buf + aoff;
                            memset(dst, 0, pad);
                            memcpy(dst, src, sz);
                            rc->inline_pack_used = aoff + pad;
                            bind_ptr = dst;
                        } else {
                            bind_ptr = NULL;
                        }
                    }
                    if (bind_ptr) {
                        memset(&out[n], 0, sizeof(out[n]));
                        out[n].inline_bytes = bind_ptr;
                        out[n].inline_length = pad;
                        out[n].metal_slot =
                            mglBufferPlanMetalBindingForElement(entry, el);
                        out[n].is_vertex_stage =
                            (stage == _VERTEX_SHADER) ? 1u : 0u;
                        n++;
                        continue;
                    }
                }
                void *mtl = mglBatchResolveBufferMtl(rc, glBuf);
                if (!mtl) {
                    g_mglBatchOpsFailWhy = wantPlainUniform
                        ? (glBuf ? "binds:plain_nomtl" : "binds:plain_null")
                        : (glBuf ? "binds:ubo_nomtl" : "binds:ubo_null");
                    return -1;
                }
                memset(&out[n], 0, sizeof(out[n]));
                out[n].mtl_object = mtl;
                out[n].offset = op->u.bind.offset;
                out[n].metal_slot =
                    mglBufferPlanMetalBindingForElement(entry, el);
                out[n].is_vertex_stage =
                    (stage == _VERTEX_SHADER) ? 1u : 0u;
                n++;
            }
        }
    }
    return n;
}

/* Resolve a SET_TEXTURE / SET_SAMPLER op: `op->slot` is the GL texture
 * unit; every stage program whose sampler resources read that unit gets
 * one resolution at the resource's Metal slot.  Texture resolution
 * mirrors mglDynSampledResolve's object selection (bound texture ->
 * sampled view, else the per-(type,kind) fallback); a dirty or
 * render-target texture fails the batch closed.  Sampler resolution
 * prefers the explicitly bound Sampler, then the paired texture's own
 * param sampler (cached by the preceding SET_TEXTURE resolve), then the
 * renderer fallback sampler state. */
static int mglBatchFboAttachesTexture(const Framebuffer *fbo,
                                      const Texture *tex)
{
    if (!fbo || !tex) {
        return 0;
    }
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
        const FBOAttachment *att = &fbo->color_attachments[i];
        const Texture *t = (att->textarget == GL_RENDERBUFFER)
                               ? (att->buf.rbo ? att->buf.rbo->tex : NULL)
                               : att->buf.tex;
        if (t == tex) {
            return 1;
        }
    }
    const Texture *dt = (fbo->depth.textarget == GL_RENDERBUFFER)
                            ? (fbo->depth.buf.rbo ? fbo->depth.buf.rbo->tex : NULL)
                            : fbo->depth.buf.tex;
    if (dt == tex) {
        return 1;
    }
    const Texture *st = (fbo->stencil.textarget == GL_RENDERBUFFER)
                            ? (fbo->stencil.buf.rbo ? fbo->stencil.buf.rbo->tex : NULL)
                            : fbo->stencil.buf.tex;
    return st == tex ? 1 : 0;
}

static int mglBatchResolveSampledBinds(MGLBatchBindResolveCtx *rc,
                                       const MGLBatchOp *op,
                                       int wantSampler,
                                       MGLBatchOpBindResolution *out,
                                       uint32_t max_out)
{
    const GLuint unit = op->slot;
    int n = 0;
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        if (stage != _VERTEX_SHADER && stage != _FRAGMENT_SHADER) {
            continue;
        }
        Program *prog = rc->vplan.stage_programs[stage];
        if (!prog) {
            continue;
        }
        MGLShaderResourceList *list =
            &prog->shader_resources_list[stage][_SAMPLED_IMAGE_RES];
        for (GLuint i = 0; i < list->count; i++) {
            MGLShaderResource *res = &list->list[i];
            if (res->is_array) {
                g_mglBatchOpsFailWhy = "binds:tex_array";
                return -1;
            }
            const GLuint resUnit = mglTextureUnitForSampledResource(
                res, prog, res->binding, stage);
            if (resUnit != unit) {
                continue;
            }
            if (n >= (int)max_out) {
                return -1;
            }
            memset(&out[n], 0, sizeof(out[n]));
            out[n].binding_stage =
                (stage == _VERTEX_SHADER)
                    ? MGL_RENDER_BINDING_STAGE_VERTEX
                    : MGL_RENDER_BINDING_STAGE_FRAGMENT;
            out[n].is_vertex_stage = (stage == _VERTEX_SHADER) ? 1u : 0u;
            if (!wantSampler) {
                Texture *tex = (Texture *)op->u.bind.object;
                MGLTextureSampledFacts facts;
                mglTextureSampledFacts(tex, &facts);
                if (tex && rc->renderer &&
                    (!facts.has_mtl || facts.dirty)) {
                    /* Dirty/missing Metal texture: run the same
                     * materialize+upload entry the legacy sampled bind
                     * uses, then re-read facts.  Without this a texture
                     * with pending CPU uploads would silently bind the
                     * fallback texture. */
                    (void)mglRendererBindMTLTexture(rc->renderer, tex);
                    mglTextureSampledFacts(tex, &facts);
                }
                /* Cache for the paired SET_SAMPLER resolve. */
                if (unit < TEXTURE_UNITS) {
                    rc->tex_facts[unit] = facts;
                    rc->tex_facts_set[unit >> 5] |= 1u << (unit & 31u);
                }
                void *texture = NULL;
                if (tex && facts.has_mtl && !facts.dirty) {
                    if (facts.is_rt) {
                        /* Reject only true feedback loops (sampling a texture
                         * attached to this batch's own draw FBO) or stencil-
                         * view mode; normal post-pass sampling of prior FBO
                         * render targets is safe because pass rotation ended
                         * the writing render encoder. */
                        Framebuffer *drawFbo =
                            (rc->batch && rc->batch->key.fbo_name != 0u)
                                ? mglBatchKeyFramebuffer(rc->ctx,
                                                         &rc->batch->key)
                                : NULL;
                        if (mglBatchFboAttachesTexture(drawFbo, tex) ||
                            tex->params.depth_stencil_mode == GL_STENCIL_INDEX) {
                            g_mglBatchOpsFailWhy = "binds:tex_rt";
                            return -1;
                        }
                    }
                    /* §11.1.3.5 / §8.17: an incomplete texture samples
                     * as (0,0,0,1) — the same fallback the legacy
                     * sampled-bind path selects.  Effective filters
                     * come from the unit's bound Sampler when present,
                     * else the texture's own params (mirrors
                     * mgl_sampled_sampler.c). */
                    GLenum min_filter = tex->params.min_filter;
                    GLenum mag_filter = tex->params.mag_filter;
                    if (unit < TEXTURE_UNITS &&
                        rc->unit_samplers[unit]) {
                        min_filter = rc->unit_samplers[unit]->params.min_filter;
                        mag_filter = rc->unit_samplers[unit]->params.mag_filter;
                    }
                    if (mglTextureSamplingComplete(tex, min_filter,
                                                   mag_filter)) {
                        void *cand = mglSampledTextureViewForBaseLevel(
                            tex, facts.mtl_texture);
                        if (cand) {
                            MGLRenderTextureInfo tinfo;
                            memset(&tinfo, 0, sizeof(tinfo));
                            const uint32_t exp_type =
                                (uint32_t)mglExpectedTextureTypeForResource(
                                    prog, stage, res);
                            const uint32_t exp_kind =
                                (uint32_t)mglExpectedTextureDataKindForResource(
                                    prog, stage, res);
                            if (mglRenderGetTextureInfo(cand, &tinfo) == 0 &&
                                (exp_type == 0u ||
                                 tinfo.texture_type == exp_type) &&
                                mglTexturePixelFormatCompatibleWithExpectedDataKind(
                                    tinfo.pixel_format, exp_kind)) {
                                texture = cand;
                            }
                        }
                    }
                }
                if (!texture) {
                    if (!rc->renderer) {
                        return -1;
                    }
                    texture = mglSampledFallbackTextureForExpectedType(
                        rc->renderer,
                        mglExpectedTextureTypeForResource(prog, stage, res),
                        mglExpectedTextureDataKindForResource(
                            prog, stage, res));
                }
                if (!texture) {
                    return -1;
                }
                out[n].mtl_object = texture;
                out[n].metal_slot = mglMetalResourceSlotForElement(res, 0);
                out[n].resource_kind = MGL_RENDER_RESOURCE_BINDING_TEXTURE;
            } else {
                const uint32_t metal_slot = mglMetalCombinedSamplerSlot(res);
                void *sampler = NULL;
                /* Prefer the per-batch captured sampler snapshot when present:
                 * deferred glSamplerParameter/glTexParameter mutations can
                 * change the live Sampler/Texture object after the draw was
                 * recorded, so the snapshot is the authoritative state. */
                if (rc->renderer && rc->ctx && rc->batch &&
                    !rc->batch->sampler_snapshots_mixed &&
                    rc->batch->sampler_snapshot_id !=
                        MGL_INVALID_SAMPLER_SNAPSHOT_ID) {
                    const MGLCommandBuffer *cb = &rc->ctx->draw_command_buffer;
                    if (rc->batch->sampler_snapshot_id <
                        cb->sampler_snapshot_set_count) {
                        const MGLSamplerSnapshotSet *set =
                            &cb->sampler_snapshot_sets
                                 [rc->batch->sampler_snapshot_id];
                        for (uint32_t ei = 0;
                             ei < set->count &&
                             ei < MGL_MAX_SAMPLER_SNAPSHOT_ENTRIES;
                             ei++) {
                            const MGLSamplerSnapshotEntry *entry =
                                &set->entries[ei];
                            if ((int)entry->stage == stage &&
                                (uint32_t)entry->metal_slot == metal_slot) {
                                if (entry->key_index ==
                                    MGL_FALLBACK_SAMPLER_KEY_INDEX) {
                                    sampler = mglTextureFallbackSamplerState(
                                        rc->renderer);
                                } else if (entry->key_index <
                                           cb->sampler_snapshot_key_count) {
                                    sampler =
                                        mglRendererSamplerStateForSnapshotKey(
                                            rc->renderer,
                                            &cb->sampler_snapshot_keys
                                                 [entry->key_index]);
                                }
                                break;
                            }
                        }
                    }
                }
                if (!sampler) {
                    Sampler *smp = (Sampler *)op->u.bind.object;
                    if (smp) {
                        sampler = mglSamplerCleanMtl(smp);
                        if (!sampler) {
                            /* Bound GL Sampler object is dirty/unmaterialized:
                             * fail closed rather than silently falling back
                             * to the texture's sampler or default sampler. */
                            g_mglBatchOpsFailWhy = "binds:smp_dirty";
                            return -1;
                        }
                    } else {
                        if (unit < TEXTURE_UNITS &&
                            ((rc->tex_facts_set[unit >> 5] >> (unit & 31u)) &
                             1u) != 0u) {
                            sampler = rc->tex_facts[unit].param_sampler_mtl;
                        }
                        if (!sampler && rc->renderer) {
                            sampler =
                                mglTextureFallbackSamplerState(rc->renderer);
                        }
                    }
                }
                if (!sampler) {
                    return -1;
                }
                out[n].mtl_object = sampler;
                out[n].metal_slot = metal_slot;
                out[n].resource_kind = MGL_RENDER_RESOURCE_BINDING_SAMPLER;
            }
            n++;
        }
    }
    return n;
}

/* Returns the number of resolutions written to `out` (up to max_out),
 * 0 when the op legitimately binds nothing, -1 when the caller must
 * fall back to the legacy path. */
int mglBatchOpResolveBind(void *resolve_ctx_v,
                          const MGLBatchOp *op,
                          MGLBatchOpBindResolution *out, uint32_t max_out)
{
    MGLBatchBindResolveCtx *rc = (MGLBatchBindResolveCtx *)resolve_ctx_v;
    if (!rc || !rc->ctx || !rc->batch || !op || !out || max_out == 0u) {
        return -1;
    }
    GLMContext ctx = rc->ctx;
    const MGLBatchVertexBindingPlan *vplan = &rc->vplan;
    (void)ctx;
    memset(out, 0, sizeof(*out) * max_out);

    /* The binding plan gates the whole stream: unbuilt or failed means
     * the op stream is known-incomplete for this batch, so every bind
     * (including the index buffer) must fall back to legacy. */
    if (!vplan || vplan->state != 1) {
        return -1;
    }

    switch (op->kind) {
    case MGL_BATCH_OP_SET_INDEX_BUFFER: {
        Buffer *glBuf = (Buffer *)op->u.bind.object;
        void *mtl = mglBatchResolveBufferMtl(rc, glBuf);
        if (!mtl) {
            return -1;
        }
        out->mtl_object = mtl;
        out->offset = op->u.bind.offset;
        return 1;
    }
    case MGL_BATCH_OP_SET_VERTEX_BUFFER: {
        /* GL binding index -> Metal slot + bind offset via the
         * per-batch attrib plan (0 in the normal descriptor convention;
         * the attribute offset already carries the absolute position). */
        uint32_t slot = 0;
        int64_t planOffset = 0;
        if (!vplan ||
            !mglBatchVertexPlanLookup(vplan, op->slot, &slot, &planOffset)) {
            return -1;
        }
        Buffer *glBuf = (Buffer *)op->u.bind.object;
        void *mtl = mglBatchResolveBufferMtl(rc, glBuf);
        if (!mtl) {
            return -1;
        }
        out->mtl_object = mtl;
        /* In absolute-offset mode (dynamic vertex bindings), the vertex
         * descriptor holds relative attribute offsets only and Metal
         * needs the recorded per-batch base binding offset (not the
         * live VAO's mutated offset).  In normal mode planOffset is 0. */
        out->offset = rc->batch->has_dynamic_vertex_bindings
                          ? op->u.bind.offset
                          : (uint64_t)planOffset;
        out->metal_slot = slot;
        out->is_vertex_stage = 1;
        return 1;
    }
    case MGL_BATCH_OP_SET_VERTEX_ATTRIB_BUFFER: {
        /* Direct attrib->buffer path: slot is the GL attribute index;
         * the plan maps it to the BufferMap stream (Metal slot +
         * stream offset) and lends the GL Buffer* for mtlBufferMtl. */
        uint32_t slot = 0;
        int64_t planOffset = 0;
        Buffer *glBuf = NULL;
        if (!vplan ||
            !mglBatchVertexPlanLookupAttrib(vplan, op->slot, &slot,
                                            &planOffset, &glBuf) ||
            !glBuf) {
            return -1;
        }
        void *mtl = mglBatchResolveBufferMtl(rc, glBuf);
        if (!mtl) {
            return -1;
        }
        out->mtl_object = mtl;
        /* In absolute-offset mode (dynamic vertex bindings), the vertex
         * descriptor holds relative attribute offsets only and Metal
         * needs the recorded per-batch base binding offset (not the
         * live VAO's mutated offset).  In normal mode planOffset is 0. */
        out->offset = rc->batch->has_dynamic_vertex_bindings
                          ? op->u.bind.offset
                          : (uint64_t)planOffset;
        out->metal_slot = slot;
        out->is_vertex_stage = 1;
        return 1;
    }
    case MGL_BATCH_OP_SET_FRAGMENT_BUFFER:
        /* Recorded for completeness; no producer emits it yet — the
         * stage-buffer reflection below covers VS/FS uniformly. */
        return 0;
    case MGL_BATCH_OP_SET_UNIFORM_BUFFER:
        return mglBatchResolveStageBufferBinds(
            rc, op,
            (op->flags & MGL_BATCH_OP_BIND_PLAIN_UNIFORM) != 0u,
            out, max_out);
    case MGL_BATCH_OP_SET_TEXTURE:
        return mglBatchResolveSampledBinds(rc, op, 0, out, max_out);
    case MGL_BATCH_OP_SET_SAMPLER:
        return mglBatchResolveSampledBinds(rc, op, 1, out, max_out);
    default:
        return -1;
    }
}

int mglBatchOpResolveDynBinds(void *resolve_ctx_v, int32_t cmd_index,
                              MGLBatchOpBindResolution *out,
                              void **out_gl_bufs, uint32_t max_out)
{
    MGLBatchBindResolveCtx *rc = (MGLBatchBindResolveCtx *)resolve_ctx_v;
    if (!rc || !rc->ctx || !rc->batch || !out || !out_gl_bufs ||
        max_out == 0u || rc->vplan.state != 1) {
        return -1;
    }
    const MGLDrawBatch *batch = rc->batch;
    const MGLDrawCommand *cmd = NULL;
    if (cmd_index >= 0) {
        if ((uint32_t)cmd_index >= batch->command_count) {
            return -1;
        }
        cmd = &batch->commands[cmd_index];
    }

    int n = 0;

    /* 1. Restore any UBO slot dirtied by an earlier command in this batch
     *    that the current command does not override. */
    for (uint8_t di = 0; di < rc->dyn_ubo_dirty_count; di++) {
        const uint8_t bi = rc->dyn_ubo_dirty_slots[di];
        int still_overridden = 0;
        if (cmd) {
            for (uint8_t j = 0; j < cmd->dynamic_uniform_binding_count; j++) {
                if (cmd->dynamic_uniform_bindings[j].binding_index == bi) {
                    still_overridden = 1;
                    break;
                }
            }
        }
        if (still_overridden || bi >= MAX_BINDABLE_BUFFERS ||
            !rc->base_ubo_buf[bi]) {
            continue;
        }
        MGLBatchOp syn;
        memset(&syn, 0, sizeof(syn));
        syn.kind = MGL_BATCH_OP_SET_UNIFORM_BUFFER;
        syn.slot = bi;
        syn.u.bind.object = rc->base_ubo_buf[bi];
        syn.u.bind.offset = rc->base_ubo_off[bi];
        const int k = mglBatchResolveStageBufferBinds(
            rc, &syn, 0, &out[n], max_out - (uint32_t)n);
        if (k < 0) {
            return -1;
        }
        for (int m = 0; m < k; m++) {
            out_gl_bufs[n + m] = rc->base_ubo_buf[bi];
        }
        n += k;
    }

    /* 2. Restore any vertex binding slot dirtied by an earlier command
     *    that the current command does not override. */
    for (uint8_t di = 0; di < rc->dyn_vb_dirty_count; di++) {
        const uint8_t bi = rc->dyn_vb_dirty_slots[di];
        int still_overridden = 0;
        if (cmd) {
            for (uint8_t j = 0; j < cmd->dynamic_vertex_binding_count; j++) {
                if (cmd->dynamic_vertex_bindings[j].binding_index == bi) {
                    still_overridden = 1;
                    break;
                }
            }
        }
        if (still_overridden || bi >= MGL_MAX_VERTEX_ATTRIB_BINDINGS ||
            !rc->base_vb_buf[bi]) {
            continue;
        }
        uint32_t slot = 0;
        int64_t planOffset = 0;
        if (!mglBatchVertexPlanLookup(&rc->vplan, bi, &slot, &planOffset)) {
            continue;
        }
        void *mtl = mglBatchResolveBufferMtl(rc, rc->base_vb_buf[bi]);
        if (!mtl || (uint32_t)n >= max_out) {
            return -1;
        }
        memset(&out[n], 0, sizeof(out[n]));
        out[n].mtl_object = mtl;
        out[n].offset = rc->base_vb_off[bi];
        out[n].metal_slot = slot;
        out[n].is_vertex_stage = 1;
        out_gl_bufs[n] = rc->base_vb_buf[bi];
        n++;
    }

    uint8_t next_ubo_dirty[MGL_MAX_DYNAMIC_UNIFORM_BINDINGS];
    uint8_t next_ubo_count = 0;
    uint8_t next_vb_dirty[MGL_MAX_DYNAMIC_VERTEX_BINDINGS];
    uint8_t next_vb_count = 0;

    if (cmd) {
        /* 3. Dynamic uniform range overrides (same GL Buffer*, new offset). */
        for (uint8_t i = 0; i < cmd->dynamic_uniform_binding_count; i++) {
            const MGLDynamicUniformBinding *ov =
                &cmd->dynamic_uniform_bindings[i];
            if (ov->binding_index >= MAX_BINDABLE_BUFFERS ||
                ov->offset < 0 || ov->size <= 0) {
                return -2;
            }
            Buffer *glBuf = rc->base_ubo_buf[ov->binding_index];
            if (!glBuf) {
                return -2;
            }
            void *mtl = mglBatchResolveBufferMtl(rc, glBuf);
            MGLRenderBufferInfo info;
            memset(&info, 0, sizeof(info));
            if (!mtl || mglRenderGetBufferInfo(mtl, &info) != 0 ||
                (uint64_t)ov->offset > info.length ||
                (uint64_t)ov->size > info.length - (uint64_t)ov->offset) {
                return -2;
            }
            MGLBatchOp syn;
            memset(&syn, 0, sizeof(syn));
            syn.kind = MGL_BATCH_OP_SET_UNIFORM_BUFFER;
            syn.slot = ov->binding_index;
            syn.u.bind.object = glBuf;
            syn.u.bind.offset = (uint64_t)ov->offset;
            const int k = mglBatchResolveStageBufferBinds(
                rc, &syn, 0, &out[n], max_out - (uint32_t)n);
            if (k < 0) {
                return -1;
            }
            for (int m = 0; m < k; m++) {
                out_gl_bufs[n + m] = glBuf;
            }
            n += k;
            if (next_ubo_count < MGL_MAX_DYNAMIC_UNIFORM_BINDINGS) {
                next_ubo_dirty[next_ubo_count++] = (uint8_t)ov->binding_index;
            }
        }

        /* 4. Dynamic vertex buffer overrides (direct binding-table slots). */
        for (uint8_t i = 0; i < cmd->dynamic_vertex_binding_count; i++) {
            const MGLDynamicVertexBinding *ov =
                &cmd->dynamic_vertex_bindings[i];
            if (!ov->buffer_name ||
                ov->binding_index >= MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                return -2;
            }
            Buffer *vb = mglNamedBuffer(rc->ctx, ov->buffer_name);
            if (!vb) {
                return -2;
            }
            uint32_t slot = 0;
            int64_t planOffset = 0;
            if (!mglBatchVertexPlanLookup(&rc->vplan, ov->binding_index, &slot,
                                          &planOffset)) {
                /* Unused binding index on this program; nothing to rebind. */
                continue;
            }
            void *mtl = mglBatchResolveBufferMtl(rc, vb);
            MGLRenderBufferInfo info;
            memset(&info, 0, sizeof(info));
            if (!mtl || mglRenderGetBufferInfo(mtl, &info) != 0 ||
                (uint64_t)ov->offset > info.length) {
                return -2;
            }
            if ((uint32_t)n >= max_out) {
                return -1;
            }
            memset(&out[n], 0, sizeof(out[n]));
            out[n].mtl_object = mtl;
            out[n].offset = (uint64_t)ov->offset;
            out[n].metal_slot = slot;
            out[n].is_vertex_stage = 1;
            out_gl_bufs[n] = vb;
            n++;
            if (next_vb_count < MGL_MAX_DYNAMIC_VERTEX_BINDINGS) {
                next_vb_dirty[next_vb_count++] = ov->binding_index;
            }
        }
    }

    memcpy(rc->dyn_ubo_dirty_slots, next_ubo_dirty, next_ubo_count);
    rc->dyn_ubo_dirty_count = next_ubo_count;
    memcpy(rc->dyn_vb_dirty_slots, next_vb_dirty, next_vb_count);
    rc->dyn_vb_dirty_count = next_vb_count;
    return n;
}
