/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * A3 encode-fold: C++ MTL draw / ICB / dyn-bind ports. ObjC one-liners.
 * Not mgl_render.cpp / mgl_draw_metal_port.m / mgl_batch_replay_trace.m.
 */
#ifndef MGL_BATCH_MTL_ENCODE_H
#define MGL_BATCH_MTL_ENCODE_H

#include "mgl_batch_restore.h"
#include "mgl_batch_op.h"
#include "mgl_draw_encode.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int mgl_batch_mtl_draw_indexed(void *render_encoder_owner,
                               uint32_t primitive_type, uint64_t index_count,
                               uint32_t index_type, void *index_buffer,
                               uint64_t index_buffer_offset,
                               uint64_t instance_count, int64_t base_vertex,
                               uint64_t base_instance);

int mgl_batch_mtl_draw_array_indirect(void *render_encoder_owner,
                                      uint32_t primitive_type,
                                      void *indirect_buffer,
                                      uint64_t indirect_buffer_offset);

int mgl_batch_mtl_draw_indexed_indirect(void *render_encoder_owner,
                                        uint32_t primitive_type,
                                        uint32_t index_type,
                                        void *index_buffer,
                                        uint64_t index_buffer_offset,
                                        void *indirect_buffer,
                                        uint64_t indirect_buffer_offset);


int mgl_batch_mtl_reset_icb(void *icb, uint64_t location, uint64_t length);
void *mgl_batch_mtl_icb_command(void *icb, uint64_t index);
int mgl_batch_mtl_set_icb_draw_indexed(void *command, uint32_t primitive_type,
                                       uint64_t index_count, uint32_t index_type,
                                       void *index_buffer,
                                       uint64_t index_buffer_offset,
                                       uint64_t instance_count,
                                       int64_t base_vertex,
                                       uint64_t base_instance);
int mgl_batch_mtl_set_icb_draw(void *command, uint32_t primitive_type,
                               uint64_t vertex_start, uint64_t vertex_count,
                               uint64_t instance_count, uint64_t base_instance);
int mgl_batch_mtl_use_render_resource(void *render_encoder_owner,
                                      void *resource, uint32_t usage,
                                      uint32_t stages);
int mgl_batch_mtl_execute_icb(void *render_encoder_owner, void *icb,
                               uint64_t location, uint64_t length);

/* Issue MDI array draws: plan+encode loop in C++; ObjC supplies trace hook. */
typedef struct MGLBatchMtlCmdTraceOps {
    void *ctx;
    void (*on_submit)(void *ctx, uint32_t cmd_index, const char *reason);
} MGLBatchMtlCmdTraceOps;

void mgl_batch_mtl_issue_mdi_array_draws(void *render_encoder_owner,
                                         uint32_t primitive_type,
                                         void *indirect_buffer,
                                         uint64_t args_base_offset,
                                         uint64_t arg_size,
                                         uint32_t command_count,
                                         const MGLBatchMtlCmdTraceOps *trace);

void mgl_batch_mtl_issue_stream_mdi_draws(
    void *render_encoder_owner, uint32_t primitive_type, uint32_t index_type,
    void *index_buffer, const uint32_t *index_buffer_offsets,
    void *indirect_buffer, uint64_t args_base_offset, uint64_t arg_size,
    uint32_t command_count, const MGLBatchMtlCmdTraceOps *trace);

/* ---- A3 encode-fold: whole MDI / stream-MDI / ICB issue loops ---- */

typedef struct MGLBatchMdiIssueOps {
    void *ctx;
    void (*on_trace)(void *ctx, uint32_t cmd_index, const char *phase,
                     const char *reason);
    void (*issue_direct)(void *ctx);
    /* Alloc indirect-args scratch; return MTLBuffer* or NULL. */
    void *(*alloc_scratch)(void *ctx, uint64_t length, uint64_t *offset_out);
    /* Map scratch; *contents_out = base+offset. Return 1 if range ok. */
    int (*map_scratch)(void *ctx, void *buffer, uint64_t offset, uint64_t needed,
                       void **contents_out);
    /* Indexed: prepare index for cmd i. Return 1 on success. */
    int (*resolve_index)(void *ctx, uint32_t cmd_index, uint32_t gl_index_type,
                         void **mtl_index_out, uint64_t *index_offset_inout,
                         uint32_t *mtl_index_type_out);
} MGLBatchMdiIssueOps;

/* Full MDI path: gate + scratch + fill + draw loop. batch is MGLDrawBatch*. */
void mgl_batch_mtl_issue_mdi_batch(const void *batch, int disable_mdi,
                                   void *render_encoder_owner,
                                   const MGLBatchMdiIssueOps *ops);

typedef struct MGLBatchStreamMdiIssueOps {
    void *ctx;
    void (*on_trace)(void *ctx, uint32_t cmd_index, const char *phase,
                     const char *reason);
    /* Process stream index buffer → MTL index (or NULL). */
    void *(*resolve_stream_index)(void *ctx);
    void *(*alloc_scratch)(void *ctx, uint64_t length, uint64_t *offset_out);
    int (*map_scratch)(void *ctx, void *buffer, uint64_t offset, uint64_t needed,
                       void **contents_out);
} MGLBatchStreamMdiIssueOps;

/* Stream-merged MDI. Returns 1 on success, 0 → caller falls back. */
int mgl_batch_mtl_issue_stream_mdi_batch(const void *batch, int disable_mdi,
                                         void *render_encoder_owner,
                                         const MGLBatchStreamMdiIssueOps *ops);

typedef struct MGLBatchIcbIssueOps {
    void *ctx;
    void (*on_trace)(void *ctx, uint32_t cmd_index, const char *phase,
                     const char *reason);
    /* Create/obtain the ICB for this batch.  On success returns the buffer
     * and writes the command-range base index to *base_out (when non-NULL);
     * the batch's commands occupy [base, base + command_count).  Returns
     * NULL → caller falls back. */
    void *(*create_icb)(void *ctx, int indexed, uint64_t command_count,
                        uint64_t *base_out);
    int (*resolve_index)(void *ctx, uint32_t cmd_index, uint32_t gl_index_type,
                         void **mtl_index_out, uint64_t *index_offset_inout,
                         uint32_t *mtl_index_type_out);
} MGLBatchIcbIssueOps;

/* Full ICB path. Returns 1 on success, 0 → caller falls back to direct. */
int mgl_batch_mtl_issue_icb_batch(const void *batch, int has_device,
                                  int has_encoder, int icb_enable,
                                  int icb_disable, int os_supported,
                                  void *render_encoder_owner,
                                  const MGLBatchIcbIssueOps *ops);


/* Simple replay: eligibility checked by caller; fill+encode loop in C++. */
typedef struct MGLBatchSimpleReplayOps {
    void *ctx;
    /* Elements cmds only: prepare index. Return 1 ok. */
    int (*resolve_index)(void *ctx, uint32_t cmd_index, uint32_t gl_index_type,
                         void **mtl_index_out, uint64_t *index_offset_inout,
                         uint32_t *mtl_index_type_out);
} MGLBatchSimpleReplayOps;

/* Returns 1 on success. Caller must ensure simple_eligible. */
int mgl_batch_mtl_issue_simple_replay(const void *batch,
                                      void *render_encoder_owner,
                                      const MGLBatchSimpleReplayOps *ops);

/* ---- A3 residual: dyn-bind set*Buffer / resource ports ---- */

enum { MGL_BATCH_MTL_BUFFER_BIND_MAX = 64 };

typedef struct MGLBatchBufferBindReq {
    void *mtl_buffer;
    void *gl_buffer; /* optional; mglNoteBufferEncoded when encoded */
    uint64_t offset;
    uint32_t metal_slot;
    uint8_t is_vertex_stage; /* 1 = VS, 0 = FS */
} MGLBatchBufferBindReq;

/* Dedup via binding_state, update owner, encode snapshot, bump set*Buffer
 * perf counters, note encoded GL buffers. Returns 0 on success. */
int mgl_batch_mtl_encode_buffer_binds(void *binding_state_owner,
                                      void *render_encoder_owner,
                                      const MGLBatchBufferBindReq *reqs,
                                      uint32_t count);

enum { MGL_BATCH_MTL_RESOURCE_BIND_MAX = 64 };

typedef struct MGLBatchResourceBindReq {
    void *resource; /* MTLTexture* or MTLSamplerState* */
    uint32_t metal_slot;
    uint32_t binding_stage; /* MGL_RENDER_BINDING_STAGE_* */
    uint32_t kind;          /* MGL_RENDER_RESOURCE_BINDING_* */
} MGLBatchResourceBindReq;

/* Collect + encode resource binding snapshot. Returns 1 on success. */
int mgl_batch_mtl_encode_resource_binds(void *binding_state_owner,
                                        void *render_encoder_owner,
                                        const MGLBatchResourceBindReq *reqs,
                                        uint32_t count);

/* Dirty-key delta from MGLStateKey* (renderer). */
uint32_t mgl_batch_mtl_restore_plan_delta_dirty(int can_delta,
                                                const void *prev_key,
                                                const void *cur_key,
                                                uint32_t full_bits,
                                                MGLBatchDirtyDeltaFlags *flags_out);

void mgl_batch_mtl_restore_note_delta_perf(const MGLBatchDirtyDeltaFlags *flags);
void mgl_batch_mtl_restore_note_skip_fail_perf(int skip_dec);

/* Resolved sampler snapshot entries → resource binds (loop in C++). */
typedef struct MGLBatchResolvedSamplerBind {
    void *sampler;
    uint32_t metal_slot;
    int shader_stage; /* _VERTEX_SHADER / _FRAGMENT_SHADER / … */
} MGLBatchResolvedSamplerBind;

int mgl_batch_mtl_encode_resolved_samplers(void *binding_state_owner,
                                           void *render_encoder_owner,
                                           const MGLBatchResolvedSamplerBind *items,
                                           uint32_t count);

/* A3: applySamplerSnapshot loop — resolve entries in ObjC, encode in C++. */
enum { MGL_BATCH_MTL_SAMPLER_SNAPSHOT_MAX = 8 };

typedef struct MGLBatchSamplerSnapshotApplyOps {
    void *ctx;
    void *binding_state_owner;
    void *render_encoder_owner;
    uint32_t entry_count;
    uint32_t max_sampler_slots;
    /* 0 fail; 1 ok. Fills out. */
    int (*resolve_entry)(void *ctx, uint32_t i, MGLBatchResolvedSamplerBind *out);
    /* Optional mip-diag hook after a successful resolve. */
    void (*after_resolved)(void *ctx, uint32_t i,
                           const MGLBatchResolvedSamplerBind *bind);
} MGLBatchSamplerSnapshotApplyOps;

int mgl_batch_mtl_apply_sampler_snapshot(
    const MGLBatchSamplerSnapshotApplyOps *ops);

/* ---- P1: op-stream replay ----
 * Consume a batch's recorded MGLBatchOpStream and emit the equivalent
 * encoder calls.  The walker owns op sequencing and the encoder-side
 * last-bound skip (via the *ForOwner entries); every GL→Metal resolution
 * is injected through resolve_bind so this layer never reads GLMState.
 * Return 1 on success; 0 means the caller must fall back to the legacy
 * restore+issue path (unresolvable bind, missing index buffer, encode
 * failure). */

typedef struct MGLBatchOpBindResolution {
    void *mtl_object;        /* MTLBuffer / MTLTexture / MTLSamplerState */
    uint64_t offset;         /* buffer offset after resolution (0 for tex) */
    uint32_t metal_slot;     /* resolved Metal binding slot */
    uint32_t binding_stage;  /* MGL_RENDER_BINDING_STAGE_* */
    uint32_t resource_kind;  /* MGL_RENDER_RESOURCE_BINDING_* */
    uint8_t  is_vertex_stage;/* buffer binds: 1 = VS, 0 = FS */
} MGLBatchOpBindResolution;

typedef struct MGLBatchOpReplayOps {
    void *ctx;
    void *binding_state_owner;
    void *render_encoder_owner;
    MGLDrawMetalHandle device;
    /* Expansion inputs for draw ops, built by the caller from the batch's
     * recorded draw_* fields (same shape mglDrawEncodeStateFromCtx fills). */
    const MGLDrawEncodeState *draw_state;
    /* Resolve one bind op's recorded GL payload (op->u.bind.object is the
     * GL Buffer/Texture/Sampler object; op->slot/flags carry the GL-side
     * slot).  Fills up to max_out resolutions — one op can fan out to
     * several stage binds (e.g. a UBO consumed by both shader stages).
     * Returns the number of resolutions written; -1 aborts the batch
     * (caller falls back to legacy), 0 means the op legitimately binds
     * nothing and is skipped. */
    int (*resolve_bind)(void *ctx, const MGLBatchOp *op,
                        MGLBatchOpBindResolution *out, uint32_t max_out);
    /* Optional viewport/scissor transform: recorded rects are GL-space;
     * the encoder needs Metal space (orientation Y-flip + pass-extent
     * clamp).  Given the recorded op, write the transformed op to
     * out_op and return 1; return <=0 to abort the batch (caller falls
     * back).  NULL = apply the recorded rect verbatim. */
    int (*xform_rect)(void *ctx, const MGLBatchOp *op, MGLBatchOp *out_op);
    /* Expansion batches only (batch->path_has_geometry_shader /
     * retained_geometry_program / path_is_patches): DRAW/DRAW_INDEXED
     * ops route here instead of the direct encode entries.  The hook
     * runs the host issue path (mglIssueDrawArrays/Elements → tess/GS
     * expansion), which reads ctx->active_state — the implementation
     * installs the merged batch-state view around the call.  draw_id /
     * draw_base_vertex carry the pending PAYLOAD_DRAW_ID values
     * (have_draw_params=0 when none armed); the hook stamps them into
     * ctx->shader_draw_id / shader_base_vertex itself.  Must return the
     * current render encoder owner after the draw — expansion rotates
     * encoders, so it may differ from the incoming one — or NULL to
     * abort the batch (caller falls back to legacy).  NULL hook on an
     * expansion batch fails closed. */
    /* Host-path draw hook: routes a DRAW/DRAW_INDEXED op through the
     * host issue path (mglIssueDrawArrays/Elements).  Used for
     * expansion batches (GS / tessellation / cull-distance) AND for
     * batches with dynamic bindings, whose per-command overrides the
     * direct encode entries cannot express.
     * cmd_index is the PAYLOAD_DYN_BINDS command index (-1 when the
     * draw carries none): the hook must then run the same per-command
     * dynamic-binding + sampler-snapshot apply the legacy direct issue
     * runs before issuing the draw, mirroring
     * mglBatchIssueDirectBatchExpansion — apply failure skips the draw
     * (legacy `continue` semantics), not the batch.
     * The host path reads ctx->active_state, so the caller must invoke
     * this only where active_state already holds the batch state (the
     * hook installs the merged batch-state view itself).
     * Dynamic binds can rotate the render encoder (texture uploads
     * close/reopen it), so like the expansion path the hook MUST
     * return the current encoder owner after the call — NULL aborts
     * the batch (caller falls back). */
    void *(*issue_expansion_draw)(void *ctx, const MGLBatchOp *op,
                                  int32_t draw_id, int32_t draw_base_vertex,
                                  int have_draw_params,
                                  int32_t cmd_index);
    /* Native per-command dynamic binding resolver (non-expansion batches):
     * emits dynamic UBO range / vertex buffer overrides for `cmd_index`
     * (and restores any slot dirtied by an earlier command in this batch)
     * directly into `out[0..max_out)` / `out_gl_bufs[0..max_out)`.
     * Returns count >= 0 on success, -2 to skip this single draw (legacy
     * `continue` semantics), or -1 to abort the batch (caller falls back). */
    int (*resolve_dyn_binds)(void *ctx, int32_t cmd_index,
                             MGLBatchOpBindResolution *out,
                             void **out_gl_bufs, uint32_t max_out);
    /* 1 when a batch with has_dynamic_vertex_bindings can safely rebind
     * its vertex buffers directly on the native op-walker path. */
    uint8_t dyn_vertex_direct_ok;
} MGLBatchOpReplayOps;

/* `batch` supplies the op stream (batch->ops) and is otherwise unused —
 * draw expansion state comes from ops->draw_state. */
int mgl_batch_mtl_replay_ops(const void *batch,
                             const MGLBatchOpReplayOps *ops);

/* Batch-aware resolve_bind implementation (draw_command.c): resolves the
 * op's recorded GL payload using the live context's object tables plus
 * the batch's key-derived identity.  `resolve_ctx` is a
 * MGLBatchBindResolveCtx* (mgl_batch_binding_plan.h) carrying the ctx,
 * batch, per-batch vertex binding plan and renderer.  Returns the
 * number of resolutions written; -1 means fall back to legacy. */
int mglBatchOpResolveBind(void *resolve_ctx, const MGLBatchOp *op,
                          MGLBatchOpBindResolution *out,
                          uint32_t max_out);

int mglBatchOpResolveDynBinds(void *resolve_ctx, int32_t cmd_index,
                              MGLBatchOpBindResolution *out,
                              void **out_gl_bufs, uint32_t max_out);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_MTL_ENCODE_H */
