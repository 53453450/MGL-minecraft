#ifndef MGL_BATCH_BINDING_PLAN_H
#define MGL_BATCH_BINDING_PLAN_H

/* Per-batch binding plan for op-stream replay.
 *
 * The recorded bind ops carry GL objects and GL-side slots; the Metal
 * slots come from program/VAO reflection that the flush path normally
 * reads out of the replay workspace.  This module resolves those inputs
 * once per batch from the batch key's object names (the object tables
 * are shared between live and replay state, so ctx->state lookups are
 * valid without a workspace) and answers the consumer's queries:
 *
 *  - vertex: GL binding index -> Metal vertex buffer slot + offset, via
 *    mglRenderPlanVertexAttribBuffers (attribs grouped by
 *    buffer/stride/divisor — not a trivial index map);
 *  - stage programs: key -> Program* per shader stage, used by
 *    mglBatchOpResolveBind for UBO / plain-uniform reflection through
 *    the program's cached MGLBufferBindingPlan;
 *  - coverage: resource types the op stream does not record (SSBO,
 *    images, separate image/sampler, non-vertex-stage inputs, ...) mark
 *    the plan failed so the caller falls back to legacy rather than
 *    silently dropping binds.
 *
 * The plan fails closed throughout: any mapped attribute stream that is
 * only reachable through the non-table attrib->buffer path, or any
 * program resource type without a recorded op, fails the whole plan. */

#include "glm_context.h"
#include "glm_limits.h"         /* TEXTURE_UNITS */
#include "draw_command.h"         /* MGLDrawBatch, MGLStateKey */
#include "mgl_types_buffer.h"   /* BufferMapList */
#include "mgl_types_program.h"  /* Program, _MAX_SHADER_TYPES */
#include "mgl_types_vertex.h"   /* MGL_MAX_VERTEX_ATTRIB_BINDINGS */
#include "mgl_types_framebuffer.h" /* Framebuffer */
#include "mgl_texture_binding_resolve.h" /* MGLTextureSampledFacts */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBatchVertexBindingPlan {
    int      state;          /* 0 = unbuilt, 1 = built, -1 = failed */
    uint32_t vao_name;       /* key identity the plan was built for */
    uint32_t program_name;   /* vertex-stage program name used */
    BufferMapList map;       /* attrib-stream entries; buffer_base_index
                              * is the Metal vertex buffer slot */
    /* Borrowed per-stage program pointers resolved from the key
     * (monolithic program_name covers every stage; a separable pipeline
     * contributes stage_programs[]).  NULL = no program bound for that
     * stage. */
    Program *stage_programs[_MAX_SHADER_TYPES];
    struct {
        uint32_t metal_slot;
        int64_t  offset;     /* Metal setVertexBuffer offset: 0 in the
                              * normal descriptor convention (attribute
                              * offsets are absolute), the stream's
                              * binding offset only under
                              * absoluteVertexBindingOffsets mode */
        uint8_t  valid;
    } binding[MGL_MAX_VERTEX_ATTRIB_BINDINGS];
    /* Direct attrib->buffer attribs (no binding-table index) are
     * recorded as SET_VERTEX_ATTRIB_BUFFER ops keyed by attribute
     * index; this table maps attribute index -> the BufferMap stream
     * it landed on (Metal slot + Metal bind offset + GL Buffer*). */
    struct {
        uint32_t metal_slot;
        int64_t  offset;
        Buffer  *buffer;
        uint8_t  valid;
    } attrib_bind[MAX_ATTRIBS];
    /* 1 when every enabled/consumed vertex attribute on the batch VAO
     * uses a dedicated binding-table Metal slot and can bind directly
     * without CPU format conversion — allowing PAYLOAD_DYN_BINDS to
     * rebind dynamic vertex buffers natively in the op walker. */
    uint8_t dyn_vertex_direct_ok;
} MGLBatchVertexBindingPlan;

/* Resolve context handed to mglBatchOpResolveBind through the replay
 * ops->ctx pointer.  `vplan` is built once per batch by the caller;
 * `renderer` is needed for fallback texture/sampler materialization.
 * tex_facts caches the last resolved texture facts per GL unit so the
 * SET_SAMPLER op that follows each SET_TEXTURE can reach the texture's
 * own param sampler when no explicit sampler was bound (the record
 * emits texture→sampler pairs per unit in order). */
typedef struct MGLBatchBindResolveCtx {
    GLMContext ctx;
    const MGLDrawBatch *batch;
    MGLBatchVertexBindingPlan vplan;
    void *renderer;
    MGLTextureSampledFacts tex_facts[TEXTURE_UNITS];
    uint32_t tex_facts_set[TEXTURE_UNITS / 32];
    /* Sampler objects recorded by the stream's SET_SAMPLER ops, filled
     * by the preflight scan before any resolve runs, so the texture
     * resolve can compute the effective min/mag filter for the
     * completeness check without reading live sampler state. */
    Sampler *unit_samplers[TEXTURE_UNITS];
    /* Prefix UBO / vertex buffer bindings captured from the op stream so
     * native PAYLOAD_DYN_BINDS can rebind overridden offsets and restore
     * slots when a later command reverts to the batch base. */
    Buffer  *base_ubo_buf[MAX_BINDABLE_BUFFERS];
    uint64_t base_ubo_off[MAX_BINDABLE_BUFFERS];
    uint8_t  dyn_ubo_dirty_slots[MGL_MAX_DYNAMIC_UNIFORM_BINDINGS];
    uint8_t  dyn_ubo_dirty_count;
    Buffer  *base_vb_buf[MGL_MAX_VERTEX_ATTRIB_BINDINGS];
    uint64_t base_vb_off[MGL_MAX_VERTEX_ATTRIB_BINDINGS];
    uint8_t  dyn_vb_dirty_slots[MGL_MAX_DYNAMIC_VERTEX_BINDINGS];
    uint8_t  dyn_vb_dirty_count;
    /* Per-batch scratch for struct-packed plain uniforms & small inline
     * plain uniforms resolved during preflight and reused during op replay
     * via Metal setVertexBytes/setFragmentBytes (zero MTL::Buffer allocs). */
    uint8_t  inline_pack_buf[4096];
    uint32_t inline_pack_used;
    struct {
        uint8_t  stage;
        uint16_t entry_index;
        uint32_t element;
        uint32_t metal_slot;
        uint32_t offset;
        uint32_t length;
    } struct_pack_cache[16];
    uint8_t  struct_pack_count;
} MGLBatchBindResolveCtx;

/* Resolve the program bound to `stage` from the batch key via the
 * shared live object tables (no replay workspace needed). */
Program *mglBatchKeyProgramForStage(GLMContext ctx,
                                    const MGLStateKey *key, int stage);

/* Resolve the batch key's FBO name to the shared Framebuffer object
 * (object tables are shared between live and replay state).  Returns
 * NULL for the default framebuffer (fbo_name == 0) and for names that
 * no longer resolve — callers must treat NULL+nonzero-name as
 * "unknown", not "default". */
Framebuffer *mglBatchKeyFramebuffer(GLMContext ctx, const MGLStateKey *key);

/* Render-pass size for the batch key's FBO, derived from the shared
 * Framebuffer object's attachments (GL requires uniform attachment
 * dimensions); for the default framebuffer (fbo_name == 0) the layer
 * drawable size is used unless the selected draw buffer is an offscreen
 * default attachment.  Returns 0 when the size is not derivable —
 * unresolvable name, offscreen default draw buffer, or an
 * attachment-less FBO without default dimensions; callers must treat
 * that as "unknown", never as zero-size. */
int mglBatchOpsPassSize(void *renderer, GLMContext ctx,
                        const MGLDrawBatch *batch,
                        uint32_t *width, uint32_t *height);

/* Workspace-free empty-rasterization check: viewport + scissor come
 * from the batch key, pass size from mglBatchOpsPassSize, and the core
 * test is the shared pure mglRenderRasterizationIsEmpty.  Returns 1
 * only when the batch provably rasterizes zero pixels; unknown pass
 * size returns 0 (never skip on a guess). */
int mglBatchOpsRasterizationEmpty(void *renderer, GLMContext ctx,
                                  const MGLDrawBatch *batch);

/* Workspace-free pass-match: resolves the batch key's FBO through the
 * shared object table and compares the live render pass against it using
 * the batch's record-time draw-state capture (path_draw_buffer*,
 * path_depth_test, path_stencil_test, path_has_stencil_format,
 * path_max_color_attachments).  Returns what
 * mglRenderPassMatchesFramebufferState returns; returns 1 ("match" —
 * conservative, i.e. do not rotate) when the FBO name cannot be
 * resolved, since an unresolvable target cannot be proven different. */
int mglBatchOpsPassMatches(void *renderer, GLMContext ctx,
                           const MGLDrawBatch *batch);

/* PSO activation record: the values cache.activate() would have been
 * called with for this batch's state, captured at flush time next to
 * the key words.  The op-stream consume path replays them so
 * MGLPipelineCacheState mirrors what the sync path leaves behind. */
typedef struct MGLBatchPsoActivation_t {
    uint64_t color0_format;
    uint64_t depth_format;
    uint64_t stencil_format;
    uint32_t program_name;
    uint32_t _pad;
    void *vertex_function;
    void *fragment_function;
} MGLBatchPsoActivation;

/* PSO key cache: MGLStateKey -> the 7-word pipeline-cache key the sync
 * path computed for that state plus the activation record that
 * accompanied it.  Populated during pipeline sync (zero extra cost —
 * both come out of the sync itself) and consulted by the op-stream
 * consume path.  Lookup misses and collisions only mean "not eligible",
 * never wrong. */
void mglBatchPsoKeyCacheStore(GLMContext ctx,
                              const MGLStateKey *key,
                              int absolute_offsets,
                              uint8_t reduction_mask,
                              const uint64_t *words,
                              const MGLBatchPsoActivation *activation);
int mglBatchPsoKeyCacheLookup(GLMContext ctx,
                              const MGLStateKey *key,
                              int absolute_offsets,
                              uint8_t reduction_mask,
                              uint64_t *words_out);
void mglBatchPsoKeyCacheMarkOpStreamVerified(GLMContext ctx,
                                             const MGLStateKey *key,
                                             int absolute_offsets,
                                             uint8_t reduction_mask);
int mglBatchPsoKeyCacheIsOpStreamVerified(GLMContext ctx,
                                          const MGLStateKey *key,
                                          int absolute_offsets,
                                          uint8_t reduction_mask);

/* Capture the current MGLPipelineCacheState activation fields (the
 * values the last cache.activate stored).  Returns 0 when the cache
 * state is unavailable. */
int mglBatchPsoCaptureActivation(void *renderer,
                                 MGLBatchPsoActivation *activation_out);

/* Workspace-free PSO resolve for `batch`: key cache -> words ->
 * MGLPipelineCachePort.lookup_pipeline.  No side effects; the preflight
 * uses this to prove a live pipeline exists for the batch's key. */
int mglBatchPsoLookupPipeline(void *renderer, GLMContext ctx,
                              const MGLDrawBatch *batch,
                              void **pipeline_out);

/* lookup_pipeline + cache.activate with the stored activation record,
 * leaving MGLPipelineCacheState exactly as the sync path would have.
 * Returns the resolved pipeline for SetPipelineIfNeededForOwner. */
int mglBatchPsoActivateForBatch(void *renderer, GLMContext ctx,
                                const MGLDrawBatch *batch,
                                void **pipeline_out);

void mglBatchVertexBindingPlanInit(MGLBatchVertexBindingPlan *plan);

/* Diagnostic: string literal naming the most recent op-stream plan /
 * preflight failure (render thread only).  Cleared by the eligibility
 * check before preflight; read for the PERF7 reject tally. */
extern const char *g_mglBatchOpsFailWhy;

/* Build the plan for `batch` (uses batch->key.vao_name plus the key's
 * program/pipeline names).  Returns 1 when the plan is usable
 * (plan->state == 1, possibly with zero entries — a program with no
 * stage inputs legitimately maps nothing), 0 on failure
 * (plan->state == -1, including unrecorded resource coverage). */
int mglBatchBuildVertexBindingPlan(GLMContext ctx,
                                   const MGLDrawBatch *batch,
                                   MGLBatchVertexBindingPlan *plan);

/* Resolve one recorded GL binding index.  Returns 1 and fills
 * *metal_slot / *offset on success; 0 when the index has no mapped
 * stream (caller falls back to legacy). */
int mglBatchVertexPlanLookup(const MGLBatchVertexBindingPlan *plan,
                             uint32_t gl_binding_index,
                             uint32_t *metal_slot,
                             int64_t *offset);

/* Attribute-index variant for SET_VERTEX_ATTRIB_BUFFER ops: fills
 * metal_slot/offset and returns the GL Buffer* through `buffer_out`
 * (caller runs mglBufferMtl on it at resolve time). */
int mglBatchVertexPlanLookupAttrib(const MGLBatchVertexBindingPlan *plan,
                                   uint32_t attribute_index,
                                   uint32_t *metal_slot,
                                   int64_t *offset,
                                   Buffer **buffer_out);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_BINDING_PLAN_H */
