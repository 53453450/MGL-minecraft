/* Per-batch vertex binding plan for op-stream replay — see
 * mgl_batch_binding_plan.h for the contract. */

#include "mgl_batch_binding_plan.h"

#include <string.h>

#include "draw_command.h"
#include "hash_table.h"
#include "mgl_buffer_backend.h"       /* mglBufferMtl (plan diagnostics) */
#include "mgl_buffer_plan.h"          /* MGLBufferBindingPlan, struct-packed flag */
#include "mgl_render_api_buffer.h"   /* mglRenderBufferPlanIsStructPacked */
#include "mgl_render_api_draw.h"     /* mglRenderRasterizationIsEmpty */
#include "mgl_render_pass_public.h"  /* MGLRenderPassDrawStateView */
#include "mgl_render_api_binding.h"    /* MGL_RENDER_PIPELINE_CACHE_KEY_WORDS */
#include "mgl_render_api_texture.h"  /* mglRenderGetTextureInfo */
#include "mgl_types_program.h"        /* Program, mglProgramPointerUsableForName */
#include "mgl_vertex_attrib_plan.h"
#include "mgl_vertex_attrib_binding.h"
#include "mgl_vertex_attrib_query.h"
#include "mgl_renderer_state_areas.h"  /* MGLPipelineCachePort */
#include "mgl_pipeline_cache_state.h"
#include "mgl_draw_buffer.h"           /* mglDefaultDrawBufferIndexForGL */
#include "mgl_ports_present.h"         /* mglRendererLayerMetrics */
#include "mgl_renderer_core_state.h"   /* _MAX_DRAW_BUFFERS */
#include "mgl_batch_replay.h"          /* mgl_batch_replay_attrib_can_bind_directly */

const char *g_mglBatchOpsFailWhy = NULL;

#define MGL_PLAN_FAIL(plan, why) \
    do { (plan)->state = -1; g_mglBatchOpsFailWhy = (why); return 0; } while (0)

static const char *const kMGLPlanUncoveredWhy[MGL_MAX_SHADER_RESOURCES] = {
    "vplan:res_unknown", "vplan:res_ubo_stage", "vplan:res_plain_stage",
    "vplan:res_ssbo", "vplan:res_in", "vplan:res_out", "vplan:res_subpass",
    "vplan:res_image", "vplan:res_sampled_stage", "vplan:res_atomic",
    "vplan:res_push", "vplan:res_sep_image", "vplan:res_sep_sampler",
    "vplan:res_accel", "vplan:res_rayq",
};

void mglBatchVertexBindingPlanInit(MGLBatchVertexBindingPlan *plan)
{
    if (!plan) {
        return;
    }
    memset(plan, 0, sizeof(*plan));
    plan->state = 0;
}

/* Resolve the program bound to `stage` from the batch key without
 * touching ctx->active_state: a monolithic program_name covers every
 * stage; a separable pipeline contributes stage_programs[stage].
 * Mirrors mglResolveProgramForStageFromState's precedence. */
Program *mglBatchKeyProgramForStage(GLMContext ctx,
                                    const MGLStateKey *key, int stage)
{
    if (!ctx || !key || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        return NULL;
    }
    Program *program = NULL;
    if (key->program_name != 0u) {
        program = (Program *)searchHashTable(&ctx->state.program_table,
                                             key->program_name);
        if (program &&
            !mglProgramPointerUsableForName(ctx, program, key->program_name)) {
            program = NULL;
        }
    } else if (key->program_pipeline_name != 0u) {
        ProgramPipeline *pipeline =
            (ProgramPipeline *)searchHashTable(
                &ctx->state.program_pipeline_table,
                key->program_pipeline_name);
        if (pipeline && pipeline->stage_programs[stage] &&
            mglProgramPointerUsableForName(
                ctx, pipeline->stage_programs[stage],
                pipeline->stage_programs[stage]->name)) {
            program = pipeline->stage_programs[stage];
        }
    }
    return program;
}

typedef struct MGLBatchPlanResolveCtx {
    GLMContext ctx;
    VertexArray *vao;
} MGLBatchPlanResolveCtx;

static int mglBatchResolveVertexAttribForPlan(void *user, GLuint attribute,
                                              MGLResolvedVertexAttribBinding *out)
{
    const MGLBatchPlanResolveCtx *rc = (const MGLBatchPlanResolveCtx *)user;
    if (!rc) {
        return 1;
    }
    return mglRendererResolveVertexAttribBinding(
               rc->ctx, rc->vao, attribute, "batchVertexBindingPlan", out)
               ? 0
               : 1;
}

Framebuffer *mglBatchKeyFramebuffer(GLMContext ctx, const MGLStateKey *key)
{
    if (!ctx || !key || key->fbo_name == 0u) {
        /* name 0 = default framebuffer. */
        return NULL;
    }
    Framebuffer *fbo = (Framebuffer *)searchHashTable(
        &ctx->state.framebuffer_table, key->fbo_name);
    if (!fbo || fbo->name != key->fbo_name) {
        return NULL;
    }
    return fbo;
}

/* Backing texture of one FBO attachment (renderbuffers wrap a Texture). */
static Texture *mglBatchFboAttachmentTexture(const FBOAttachment *att)
{
    if (!att) {
        return NULL;
    }
    if (att->textarget == GL_RENDERBUFFER) {
        return att->buf.rbo ? att->buf.rbo->tex : NULL;
    }
    return att->buf.tex;
}

static int mglBatchTextureSize(void *tex_v, uint32_t *width, uint32_t *height)
{
    /* GL-side dimensions: mglRenderGetTextureInfo takes an MTL::Texture*,
     * not the GL Texture object — reading width/height off the GL struct
     * avoids materializing (or touching) the Metal handle here. */
    const Texture *tex = (const Texture *)tex_v;
    if (!tex || tex->width == 0 || tex->height == 0) {
        return 0;
    }
    *width = (uint32_t)tex->width;
    *height = (uint32_t)tex->height;
    return 1;
}

int mglBatchOpsPassSize(void *renderer, GLMContext ctx,
                        const MGLDrawBatch *batch,
                        uint32_t *width, uint32_t *height)
{
    if (!ctx || !batch || !width || !height) {
        return 0;
    }
    Framebuffer *fbo = mglBatchKeyFramebuffer(ctx, &batch->key);
    if (!fbo) {
        if (!renderer || batch->key.fbo_name != 0) {
            /* Unresolvable named FBO: pass size not derivable. */
            return 0;
        }
        /* Default framebuffer: the pass extent is the layer drawable,
         * unless the selected draw buffer targets an offscreen default
         * attachment whose size is not derivable here — never guess. */
        const GLuint idx =
            mglDefaultDrawBufferIndexForGL((GLenum)batch->path_draw_buffer);
        if (mglRenderDefaultDrawBufferIsOffscreen(idx, _MAX_DRAW_BUFFERS)) {
            return 0;
        }
        MGLRendererLayerMetricsValue metrics;
        if (mglRendererLayerMetrics(renderer, &metrics) != 0 ||
            metrics.drawable_width <= 0.0 || metrics.drawable_height <= 0.0) {
            return 0;
        }
        *width = (uint32_t)metrics.drawable_width;
        *height = (uint32_t)metrics.drawable_height;
        return 1;
    }
    /* GL requires every attachment of an FBO to share the render-target
     * dimensions, so the first attachment with a texture gives the pass
     * size (same fallback order as the legacy pass-size probe: color,
     * depth, stencil). */
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++) {
        if (mglBatchTextureSize(
                mglBatchFboAttachmentTexture(&fbo->color_attachments[i]),
                width, height)) {
            return 1;
        }
    }
    if (mglBatchTextureSize(mglBatchFboAttachmentTexture(&fbo->depth),
                            width, height) ||
        mglBatchTextureSize(mglBatchFboAttachmentTexture(&fbo->stencil),
                            width, height)) {
        return 1;
    }
    /* Attachment-less FBO: the default width/height is the target size. */
    if (fbo->default_width > 0 && fbo->default_height > 0) {
        *width = (uint32_t)fbo->default_width;
        *height = (uint32_t)fbo->default_height;
        return 1;
    }
    return 0;
}

int mglBatchOpsRasterizationEmpty(void *renderer, GLMContext ctx,
                                  const MGLDrawBatch *batch)
{
    if (!ctx || !batch) {
        return 0;
    }
    uint32_t pass_w = 0, pass_h = 0;
    if (!mglBatchOpsPassSize(renderer, ctx, batch, &pass_w, &pass_h)) {
        /* Unknown pass size means "not provably empty" — never skip on
         * a guess. */
        return 0;
    }
    const MGLStateKey *key = &batch->key;
    return mglRenderRasterizationIsEmpty(
               key->viewport[0], key->viewport[1],
               key->viewport[2], key->viewport[3],
               pass_w, pass_h, key->scissor_enabled ? 1 : 0,
               key->scissor[0], key->scissor[1],
               key->scissor[2], key->scissor[3]) != 0;
}

int mglBatchBuildVertexBindingPlan(GLMContext ctx,
                                   const MGLDrawBatch *batch,
                                   MGLBatchVertexBindingPlan *plan)
{
    if (!ctx || !batch || !plan) {
        return 0;
    }
    mglBatchVertexBindingPlanInit(plan);
    plan->vao_name = batch->key.vao_name;

    /* Prefer the batch's recorded vao_snapshot over live vao_table:
     * for dynamic-vertex-binding batches the live VAO has already been
     * mutated by later draws in the batch, and for stream-merged batches
     * vao_snapshot points at the transient stream VBO. */
    VertexArray *vao = NULL;
    if (batch->vao_snapshot) {
        vao = (VertexArray *)batch->vao_snapshot;
    } else if (batch->key.vao_name != 0u) {
        vao = (VertexArray *)searchHashTable(&ctx->state.vao_table,
                                             batch->key.vao_name);
    }
    if (!vao || vao->magic != MGL_VAO_MAGIC) {
        /* No VAO identity: nothing to plan.  Mark built-empty so resolve
         * simply finds no bindings (caller falls back per-op). */
        plan->state = 1;
        return 1;
    }

    /* Resolve every stage's program up front: the vertex attrib plan
     * needs the VS program, and resolve_bind needs all of them for
     * UBO/plain-uniform reflection. */
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        plan->stage_programs[stage] =
            mglBatchKeyProgramForStage(ctx, &batch->key, stage);
    }
    Program *vertexProgram = plan->stage_programs[_VERTEX_SHADER];
    plan->program_name = vertexProgram ? vertexProgram->name : 0u;

    /* Same candidate mask as mglRendererMapGLBuffersToMTLBufferMap:
     * VAO-enabled (or all when the VAO has no explicit mask) attribs that
     * the vertex program actually consumes.  If the vertex program reads
     * a disabled (generic glVertexAttrib*) attribute, the op stream does
     * not carry current_vertex_attrib[] constant-buffer binds — fail the
     * plan closed so the batch falls back to the stage vertex-bind path. */
    const bool explicitAttribMask = (vao->enabled_attribs != 0u);
    uint32_t candidateMask = 0u;
    for (GLuint att = 0u; att < MAX_ATTRIBS; att++) {
        if (!mglRendererProgramUsesVertexAttrib(vertexProgram, att)) {
            continue;
        }
        if (explicitAttribMask &&
            (vao->enabled_attribs & (0x1u << att)) == 0u) {
            MGL_PLAN_FAIL(plan, "vplan:attrib_disabled");
        }
        candidateMask |= (0x1u << att);
    }

    const int stage_input_count =
        vertexProgram
            ? (int)vertexProgram->shader_resources_list[_VERTEX_SHADER]
                  [_STAGE_INPUT_RES]
                  .count
            : 0;

    MGLBatchPlanResolveCtx resolveCtx = {ctx, vao};
    MGLVertexAttribBufferPlanInput planInput = {0};
    planInput.candidate_mask = candidateMask;
    planInput.stage_input_count = stage_input_count;
    planInput.stage = _VERTEX_SHADER;
    planInput.map_capacity = MAX_MAPPED_BUFFERS;
    planInput.vao = (const void *)vao;
    Buffer *drawIndexBuffer = vao->element_array.buffer;
    planInput.index_buffer_metal =
        drawIndexBuffer ? mglBufferMtl(drawIndexBuffer) : NULL;
    planInput.resolve = mglBatchResolveVertexAttribForPlan;
    planInput.resolve_user = (void *)&resolveCtx;

    plan->map.count = 0;
    if (mglRenderPlanVertexAttribBuffers(&plan->map, &planInput) != 0) {
        MGL_PLAN_FAIL(plan, "vplan:attrib_plan");
    }

    /* Resolve every attribute once, then derive both bind maps:
     * binding-table attribs -> plan->binding[gl_index], direct
     * attrib->buffer attribs -> plan->attrib_bind[att] (recorded as
     * SET_VERTEX_ATTRIB_BUFFER ops).  Every mapped stream must be
     * reachable through one of the two recorded paths — a stream with
     * neither would silently lose its buffer bind, so fail the plan. */
    MGLResolvedVertexAttribBinding attResolved[MAX_ATTRIBS];
    uint8_t attOk[MAX_ATTRIBS / 8 + 1];
    memset(attResolved, 0, sizeof(attResolved));
    memset(attOk, 0, sizeof(attOk));
    for (GLuint att = 0u; att < MAX_ATTRIBS; att++) {
        if (mglRendererResolveVertexAttribBinding(
                ctx, vao, att, "batchVertexBindingPlanDerive",
                &attResolved[att]) != 0) {
            attOk[att >> 3] |= (uint8_t)(1u << (att & 7u));
        } else if ((candidateMask & (0x1u << att)) != 0u) {
            /* Consumed attribute has no bound vertex buffer (e.g.
             * enabled_attribs==0 generic constant attrib): op stream
             * cannot emit current_vertex_attrib[] — fail closed. */
            MGL_PLAN_FAIL(plan, "vplan:attrib_unbound");
        }
    }
    /* Vertex attrib buffers bind at offset 0 in the normal descriptor
     * convention: mglRenderPlanVertexAttribOffset bakes the absolute
     * binding_offset+relativeoffset into each attribute, so binding the
     * stream base would double-count (fetch = bind_off + attr_off).
     * Only absoluteVertexBindingOffsets mode (per-draw BindVertexBuffer
     * overrides, which disqualify op recording) splits the offset into
     * the bind — mirror want_abs = has_dynamic_vertex_bindings so a
     * future eligible variant still resolves correctly. */
    const int absoluteOffsets = batch->has_dynamic_vertex_bindings ? 1 : 0;
    plan->dyn_vertex_direct_ok = 1u;
    for (GLuint i = 0; i < plan->map.count; i++) {
        BufferMap *entry = &plan->map.buffers[i];
        int entry_covered = 0;
        int entry_binding_index = -1;
        for (GLuint att = 0u; att < MAX_ATTRIBS; att++) {
            if ((entry->attribute_mask & (0x1u << att)) == 0u ||
                !(attOk[att >> 3] & (uint8_t)(1u << (att & 7u)))) {
                continue;
            }
            const MGLResolvedVertexAttribBinding *ra = &attResolved[att];
            if (ra->uses_binding_table) {
                entry_covered = 1;
                const GLuint bi = ra->binding_index;
                if (entry_binding_index < 0) {
                    entry_binding_index = (int)bi;
                } else if (entry_binding_index != (int)bi) {
                    /* Two GL binding indices share one Metal slot:
                     * overriding one would clobber the other. */
                    plan->dyn_vertex_direct_ok = 0u;
                }
                if (batch->has_dynamic_vertex_bindings &&
                    !mgl_batch_replay_attrib_can_bind_directly(
                        vertexProgram, att, &vao->attrib[att])) {
                    plan->dyn_vertex_direct_ok = 0u;
                }
                if (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS &&
                    !plan->binding[bi].valid) {
                    plan->binding[bi].valid = 1;
                    plan->binding[bi].metal_slot =
                        entry->buffer_base_index;
                    plan->binding[bi].offset = absoluteOffsets
                        ? (int64_t)entry->offset : 0;
                }
            } else if (ra->buffer) {
                entry_covered = 1;
                plan->dyn_vertex_direct_ok = 0u;
                if (!plan->attrib_bind[att].valid) {
                    plan->attrib_bind[att].valid = 1;
                    plan->attrib_bind[att].metal_slot =
                        entry->buffer_base_index;
                    plan->attrib_bind[att].offset = absoluteOffsets
                        ? (int64_t)entry->offset : 0;
                    plan->attrib_bind[att].buffer = ra->buffer;
                }
            }
        }
        if (!entry_covered && entry->buf != NULL) {
            MGL_PLAN_FAIL(plan, "vplan:stream_uncovered");
        }
    }

    /* Coverage check: the op stream only records vertex attrib binds,
     * GL UBO binding points, plain uniforms, texture/sampler units and
     * the index buffer.  Any other program resource would be silently
     * unbound on the op path — fail the plan so the caller falls back.
     * (Texture-sampled resources are still unresolved consumer-side, so
     * they count as uncovered until that lands.) */
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        Program *prog = plan->stage_programs[stage];
        if (!prog) {
            continue;
        }
        for (int type = 0; type < MGL_MAX_SHADER_RESOURCES; type++) {
            if (prog->shader_resources_list[stage][type].count == 0) {
                continue;
            }
            /* Buffer binds only express VS/FS stages (the bind request
             * carries a single is_vertex_stage flag); UBO/plain-uniform
             * and sampled-image resources in TES/GS programs are
             * uncovered. */
            const int bufferStage =
                (stage == _VERTEX_SHADER || stage == _FRAGMENT_SHADER);
            /* Stage inputs/outputs are not resource binds: VS inputs are
             * the vertex attribs (covered by the attrib plan), other
             * stages' inputs are pipeline varyings, and outputs feed the
             * rasterizer — none need an op-stream bind. */
            const int covered =
                ((type == _UNIFORM_BUFFER_RES ||
                  type == _UNIFORM_CONSTANT_RES ||
                  type == _SAMPLED_IMAGE_RES) &&
                 bufferStage) ||
                type == _STAGE_INPUT_RES ||
                type == _STAGE_OUTPUT_RES;
            if (!covered) {
                MGL_PLAN_FAIL(plan, kMGLPlanUncoveredWhy[type]);
            }
            /* Sampled-image arrays cannot be mapped per-element; the
             * record side also disqualifies them, this is defensive. */
            if (type == _SAMPLED_IMAGE_RES) {
                MGLShaderResourceList *list =
                    &prog->shader_resources_list[stage][type];
                for (GLuint ri = 0; ri < list->count; ri++) {
                    if (list->list[ri].is_array) {
                        MGL_PLAN_FAIL(plan, "vplan:sampled_array");
                    }
                }
            }
        }
        /* Struct-packed plain uniforms up to 4KB are packed into the
         * resolve context's inline scratch and bound via set*Bytes on the
         * op-stream path; only oversized (>4KB) structs stay on host. */
        const MGLBufferBindingPlan *bplan =
            mglBufferBindingPlanEnsureBuilt(prog);
        const MGLStageBufferPlan *splan =
            bplan ? mglStageBufferPlan(bplan, stage) : NULL;
        if (splan) {
            for (uint32_t e = 0; e < splan->entry_count; e++) {
                if (splan->entries[e].resource_type ==
                        _UNIFORM_CONSTANT_RES &&
                    mglRenderBufferPlanIsStructPacked(
                        splan->entries[e].flags)) {
                    if (splan->entries[e].struct_size == 0u ||
                        splan->entries[e].struct_size > 4096u ||
                        splan->entries[e].element_count == 0u) {
                        MGL_PLAN_FAIL(plan, "vplan:struct_packed_uniform");
                    }
                }
            }
        }
    }

    plan->state = 1;
    return 1;
}

int mglBatchVertexPlanLookup(const MGLBatchVertexBindingPlan *plan,
                             uint32_t gl_binding_index,
                             uint32_t *metal_slot,
                             int64_t *offset)
{
    if (!plan || plan->state != 1 ||
        gl_binding_index >= MGL_MAX_VERTEX_ATTRIB_BINDINGS ||
        !plan->binding[gl_binding_index].valid) {
        return 0;
    }
    if (metal_slot) {
        *metal_slot = plan->binding[gl_binding_index].metal_slot;
    }
    if (offset) {
        *offset = plan->binding[gl_binding_index].offset;
    }
    return 1;
}

int mglBatchVertexPlanLookupAttrib(const MGLBatchVertexBindingPlan *plan,
                                   uint32_t attribute_index,
                                   uint32_t *metal_slot,
                                   int64_t *offset,
                                   Buffer **buffer_out)
{
    if (!plan || plan->state != 1 ||
        attribute_index >= MAX_ATTRIBS ||
        !plan->attrib_bind[attribute_index].valid) {
        return 0;
    }
    if (metal_slot) {
        *metal_slot = plan->attrib_bind[attribute_index].metal_slot;
    }
    if (offset) {
        *offset = plan->attrib_bind[attribute_index].offset;
    }
    if (buffer_out) {
        *buffer_out = plan->attrib_bind[attribute_index].buffer;
    }
    return 1;
}

int mglBatchOpsPassMatches(void *renderer, GLMContext ctx,
                           const MGLDrawBatch *batch)
{
    if (!renderer || !ctx || !batch) {
        return 1;
    }
    const MGLStateKey *key = &batch->key;
    Framebuffer *fbo = NULL;
    if (key->fbo_name != 0) {
        fbo = mglBatchKeyFramebuffer(ctx, key);
        if (!fbo) {
            /* Named FBO that no longer resolves: cannot prove the pass
             * differs, so report "match" (do not rotate on a guess). */
            return 1;
        }
    }
    MGLRenderPassDrawStateView dsv;
    memset(&dsv, 0, sizeof(dsv));
    dsv.draw_buffer = batch->path_draw_buffer;
    dsv.draw_buffer_count = batch->path_draw_buffer_count;
    dsv.draw_buffers = batch->path_draw_buffers;
    dsv.max_color_attachments = batch->path_max_color_attachments;
    dsv.depth_test = batch->path_depth_test ? 1 : 0;
    dsv.stencil_test = batch->path_stencil_test ? 1 : 0;
    dsv.has_stencil_format = batch->path_has_stencil_format ? 1 : 0;
    return mglRenderPassMatchesFramebufferState(renderer, fbo,
                                                key->fbo_name, &dsv);
}



/* === PSO key cache: PSO-relevant key projection -> pipeline key words ===
 * Keyed on the exact fields that can affect a Metal RenderPipelineState:
 * program/pipeline names, VAO/vertex layout + absolute_offsets, FBO name
 * + attachment generation, primitive type, caps, render-state hash with
 * uniform_buffer_hash XORed out (UBO ring offsets never change the PSO),
 * and soft minmax sampler-reduction mask (the only texture/sampler state
 * that alters PSO functions).  2-way set-associative (1024 sets x 2 ways
 * = 2048 entries) — collapses MC's UBO-ring + per-entity-texture churn
 * into ~12-30 steady-state entries with zero thrash. */

#define MGL_BATCH_PSO_KEY_CACHE_SETS 1024u
#define MGL_BATCH_PSO_KEY_CACHE_WAYS 2u

typedef struct MGLBatchPsoCacheKey_t {
    uint32_t program_name;
    uint32_t program_pipeline_name;
    uint32_t vertex_program_name;
    uint32_t fragment_program_name;
    uint32_t vao_name;
    uint32_t fbo_name;
    uint64_t fbo_gen;
    uint64_t rs_no_ubo_hash;
    uint64_t vertex_layout_hash;
    uint16_t caps_flags;
    uint8_t  primitive_type;
    uint8_t  absolute_offsets;
    uint8_t  reduction_mask;
    uint8_t  _pad[3];
} MGLBatchPsoCacheKey;

typedef struct MGLBatchPsoKeyEntry_t {
    MGLBatchPsoCacheKey pkey;
    uint64_t            words[MGL_RENDER_PIPELINE_CACHE_KEY_WORDS];
    MGLBatchPsoActivation activation;
    uint8_t             valid;
    uint8_t             activation_valid;
    uint8_t             op_stream_verified;
    uint8_t             _pad[5];
} MGLBatchPsoKeyEntry;

static MGLBatchPsoKeyEntry
    g_mglBatchPsoKeyCache[MGL_BATCH_PSO_KEY_CACHE_SETS]
                         [MGL_BATCH_PSO_KEY_CACHE_WAYS];
static uint8_t g_mglBatchPsoKeyCacheNextWay[MGL_BATCH_PSO_KEY_CACHE_SETS];

static uint64_t mglBatchPsoKeyFboGen(GLMContext ctx, const MGLStateKey *key)
{
    if (!ctx || !key || key->fbo_name == 0u) {
        return 0u;
    }
    Framebuffer *fbo = mglBatchKeyFramebuffer(ctx, key);
    return fbo ? fbo->fbo_attachment_generation : UINT64_MAX;
}

static void mglBatchBuildPsoCacheKey(GLMContext ctx, const MGLStateKey *key,
                                     int absolute_offsets,
                                     uint8_t reduction_mask,
                                     MGLBatchPsoCacheKey *out)
{
    memset(out, 0, sizeof(*out));
    out->program_name = key->program_name;
    out->program_pipeline_name = key->program_pipeline_name;
    out->vertex_program_name = key->vertex_program_name;
    out->fragment_program_name = key->fragment_program_name;
    out->vao_name = key->vao_name;
    out->fbo_name = key->fbo_name;
    out->fbo_gen = mglBatchPsoKeyFboGen(ctx, key);
    out->rs_no_ubo_hash = key->render_state_hash ^ key->uniform_buffer_hash;
    out->vertex_layout_hash = key->vertex_layout_hash;
    out->caps_flags = key->caps_flags;
    out->primitive_type = key->primitive_type;
    out->absolute_offsets = absolute_offsets ? 1u : 0u;
    out->reduction_mask = reduction_mask & 0x3u;
}

static int mglBatchPsoKeyProgramsClean(GLMContext ctx, const MGLStateKey *key)
{
    if (!ctx || !key) {
        return 0;
    }
    Program *vs = mglBatchKeyProgramForStage(ctx, key, _VERTEX_SHADER);
    Program *fs = mglBatchKeyProgramForStage(ctx, key, _FRAGMENT_SHADER);
    if ((vs && (vs->dirty_bits & DIRTY_PROGRAM) != 0u) ||
        (fs && (fs->dirty_bits & DIRTY_PROGRAM) != 0u)) {
        return 0;
    }
    return 1;
}

static uint32_t mglBatchPsoKeyHash(const MGLBatchPsoCacheKey *pkey)
{
    const unsigned char *p = (const unsigned char *)pkey;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < sizeof(*pkey); i++) {
        h = (h ^ p[i]) * 16777619u;
    }
    return h;
}

static MGLBatchPsoKeyEntry *mglBatchPsoKeyCacheFindMut(
    GLMContext ctx, const MGLStateKey *key, int absolute_offsets,
    uint8_t reduction_mask)
{
    if (!key) {
        return NULL;
    }
    if (ctx && !mglBatchPsoKeyProgramsClean(ctx, key)) {
        return NULL;
    }
    MGLBatchPsoCacheKey pkey;
    mglBatchBuildPsoCacheKey(ctx, key, absolute_offsets, reduction_mask, &pkey);
    const uint32_t set =
        mglBatchPsoKeyHash(&pkey) & (MGL_BATCH_PSO_KEY_CACHE_SETS - 1u);
    for (uint32_t w = 0; w < MGL_BATCH_PSO_KEY_CACHE_WAYS; w++) {
        MGLBatchPsoKeyEntry *e = &g_mglBatchPsoKeyCache[set][w];
        if (e->valid && memcmp(&e->pkey, &pkey, sizeof(pkey)) == 0) {
            return e;
        }
    }
    return NULL;
}

void mglBatchPsoKeyCacheStore(GLMContext ctx,
                              const MGLStateKey *key,
                              int absolute_offsets,
                              uint8_t reduction_mask,
                              const uint64_t *words,
                              const MGLBatchPsoActivation *activation)
{
    if (!key || !words) {
        return;
    }
    MGLBatchPsoCacheKey pkey;
    mglBatchBuildPsoCacheKey(ctx, key, absolute_offsets, reduction_mask, &pkey);
    const uint32_t set =
        mglBatchPsoKeyHash(&pkey) & (MGL_BATCH_PSO_KEY_CACHE_SETS - 1u);
    MGLBatchPsoKeyEntry *e = NULL;
    for (uint32_t w = 0; w < MGL_BATCH_PSO_KEY_CACHE_WAYS; w++) {
        MGLBatchPsoKeyEntry *cand = &g_mglBatchPsoKeyCache[set][w];
        if (!cand->valid || memcmp(&cand->pkey, &pkey, sizeof(pkey)) == 0) {
            e = cand;
            break;
        }
    }
    if (!e) {
        const uint8_t way =
            g_mglBatchPsoKeyCacheNextWay[set] &
            (MGL_BATCH_PSO_KEY_CACHE_WAYS - 1u);
        g_mglBatchPsoKeyCacheNextWay[set] = (uint8_t)(way + 1u);
        e = &g_mglBatchPsoKeyCache[set][way];
    }
    const int same_entry =
        e->valid && memcmp(&e->pkey, &pkey, sizeof(pkey)) == 0 &&
        memcmp(e->words, words, sizeof(e->words)) == 0;
    e->pkey = pkey;
    memcpy(e->words, words, sizeof(e->words));
    if (activation) {
        e->activation = *activation;
        e->activation_valid = 1;
    } else {
        memset(&e->activation, 0, sizeof(e->activation));
        e->activation_valid = 0;
    }
    if (!same_entry) {
        e->op_stream_verified = 0;
    }
    e->valid = 1;
}

int mglBatchPsoKeyCacheLookup(GLMContext ctx,
                              const MGLStateKey *key,
                              int absolute_offsets,
                              uint8_t reduction_mask,
                              uint64_t *words_out)
{
    if (!key || !words_out) {
        return 0;
    }
    const MGLBatchPsoKeyEntry *e =
        mglBatchPsoKeyCacheFindMut(ctx, key, absolute_offsets, reduction_mask);
    if (!e) {
        return 0;
    }
    memcpy(words_out, e->words, sizeof(e->words));
    return 1;
}

void mglBatchPsoKeyCacheMarkOpStreamVerified(GLMContext ctx,
                                             const MGLStateKey *key,
                                             int absolute_offsets,
                                             uint8_t reduction_mask)
{
    MGLBatchPsoKeyEntry *e =
        mglBatchPsoKeyCacheFindMut(ctx, key, absolute_offsets, reduction_mask);
    if (e && e->activation_valid) {
        e->op_stream_verified = 1u;
    }
}

int mglBatchPsoKeyCacheIsOpStreamVerified(GLMContext ctx,
                                          const MGLStateKey *key,
                                          int absolute_offsets,
                                          uint8_t reduction_mask)
{
    const MGLBatchPsoKeyEntry *e =
        mglBatchPsoKeyCacheFindMut(ctx, key, absolute_offsets, reduction_mask);
    return (e && e->activation_valid && e->op_stream_verified) ? 1 : 0;
}

int mglBatchPsoCaptureActivation(void *renderer,
                                 MGLBatchPsoActivation *activation_out)
{
    if (!renderer || !activation_out) {
        return 0;
    }
    MGLPipelineCachePort cache = mglRendererPipelineCachePort(renderer);
    const MGLPipelineCacheState *state = cache.state;
    if (!state) {
        return 0;
    }
    memset(activation_out, 0, sizeof(*activation_out));
    activation_out->color0_format = state->pipelineColor0Format;
    activation_out->depth_format = state->pipelineDepthFormat;
    activation_out->stencil_format = state->pipelineStencilFormat;
    activation_out->program_name = state->pipelineProgramName;
    activation_out->vertex_function = state->pipelineVertexFunction;
    activation_out->fragment_function = state->pipelineFragmentFunction;
    return 1;
}

static int mglBatchPsoLookupEntryPipeline(void *renderer,
                                          const MGLBatchPsoKeyEntry *entry,
                                          void **pipeline_out,
                                          void **vertex_function_out,
                                          void **fragment_function_out)
{
    if (pipeline_out) *pipeline_out = NULL;
    if (vertex_function_out) *vertex_function_out = NULL;
    if (fragment_function_out) *fragment_function_out = NULL;
    if (!renderer || !entry) {
        return 0;
    }
    MGLPipelineCachePort cache = mglRendererPipelineCachePort(renderer);
    if (!cache.lookup_pipeline) {
        return 0;
    }
    void *pipeline = NULL, *vfn = NULL, *ffn = NULL;
    if (!cache.lookup_pipeline(cache.object, entry->words, &pipeline,
                               &vfn, &ffn) ||
        !pipeline) {
        return 0;
    }
    if (pipeline_out) *pipeline_out = pipeline;
    if (vertex_function_out) *vertex_function_out = vfn;
    if (fragment_function_out) *fragment_function_out = ffn;
    return 1;
}

int mglBatchPsoLookupPipeline(void *renderer, GLMContext ctx,
                              const MGLDrawBatch *batch,
                              void **pipeline_out)
{
    if (!batch) {
        return 0;
    }
    return mglBatchPsoLookupEntryPipeline(
        renderer,
        mglBatchPsoKeyCacheFindMut(ctx, &batch->key,
                                   batch->has_dynamic_vertex_bindings ? 1 : 0,
                                   batch->path_sampler_reduction),
        pipeline_out, NULL, NULL);
}

int mglBatchPsoActivateForBatch(void *renderer, GLMContext ctx,
                                const MGLDrawBatch *batch,
                                void **pipeline_out)
{
    if (pipeline_out) {
        *pipeline_out = NULL;
    }
    if (!renderer || !batch) {
        return 0;
    }
    const MGLBatchPsoKeyEntry *entry = mglBatchPsoKeyCacheFindMut(
        ctx, &batch->key, batch->has_dynamic_vertex_bindings ? 1 : 0,
        batch->path_sampler_reduction);
    if (!entry || !entry->activation_valid) {
        return 0;
    }
    void *pipeline = NULL, *vfn = NULL, *ffn = NULL;
    if (!mglBatchPsoLookupEntryPipeline(renderer, entry, &pipeline, &vfn,
                                        &ffn)) {
        return 0;
    }
    MGLPipelineCachePort cache = mglRendererPipelineCachePort(renderer);
    if (cache.activate) {
        /* Same fallback order as the sync path: prefer the functions the
         * lookup returned, fall back to the recorded pair when the cache
         * entry carries no function metadata. */
        cache.activate(
            cache.object, pipeline,
            (uint32_t)entry->activation.color0_format,
            (uint32_t)entry->activation.depth_format,
            (uint32_t)entry->activation.stencil_format,
            entry->activation.program_name,
            vfn ? vfn : entry->activation.vertex_function,
            ffn ? ffn : entry->activation.fragment_function);
    }
    if (pipeline_out) {
        *pipeline_out = pipeline;
    }
    return 1;
}
