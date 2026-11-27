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
#include "mgl_render_pass_manager_ops.h" /* MGLRenderPassDrawStateView */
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
static Program *mglBatchKeyProgramForStage(GLMContext ctx,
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

static int mglBatchTextureSize(void *tex, uint32_t *width, uint32_t *height)
{
    if (!tex) {
        return 0;
    }
    MGLRenderTextureInfo info;
    memset(&info, 0, sizeof(info));
    if (mglRenderGetTextureInfo(tex, &info) != 0 ||
        info.width == 0 || info.height == 0) {
        return 0;
    }
    *width = (uint32_t)info.width;
    *height = (uint32_t)info.height;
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

    VertexArray *vao = batch->key.vao_name != 0u
        ? (VertexArray *)searchHashTable(&ctx->state.vao_table,
                                         batch->key.vao_name)
        : NULL;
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
     * the vertex program actually consumes. */
    const bool explicitAttribMask = (vao->enabled_attribs != 0u);
    uint32_t candidateMask = 0u;
    for (GLuint att = 0u; att < MAX_ATTRIBS; att++) {
        if (explicitAttribMask &&
            (vao->enabled_attribs & (0x1u << att)) == 0u) {
            continue;
        }
        if (!mglRendererProgramUsesVertexAttrib(vertexProgram, att)) {
            continue;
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
        plan->state = -1;
        return 0;
    }

    /* Derive GL binding index -> (Metal slot, offset).  Every mapped
     * stream must be reachable through a binding-table index: streams
     * served only by the non-table attrib->buffer path have no recorded
     * SET_VERTEX_BUFFER op and would silently lose their buffer bind.
     * Fail the whole plan instead. */
    for (GLuint i = 0; i < plan->map.count; i++) {
        BufferMap *entry = &plan->map.buffers[i];
        int entry_has_table_attrib = 0;
        for (GLuint att = 0u; att < MAX_ATTRIBS; att++) {
            if ((entry->attribute_mask & (0x1u << att)) == 0u) {
                continue;
            }
            MGLResolvedVertexAttribBinding resolved;
            memset(&resolved, 0, sizeof(resolved));
            if (mglRendererResolveVertexAttribBinding(
                    ctx, vao, att, "batchVertexBindingPlanDerive",
                    &resolved) != 0) {
                continue;
            }
            if (!resolved.uses_binding_table) {
                continue;
            }
            entry_has_table_attrib = 1;
            const GLuint bi = resolved.binding_index;
            if (bi < MGL_MAX_VERTEX_ATTRIB_BINDINGS &&
                !plan->binding[bi].valid) {
                plan->binding[bi].valid = 1;
                plan->binding[bi].metal_slot = entry->buffer_base_index;
                plan->binding[bi].offset = (int64_t)entry->offset;
            }
        }
        if (!entry_has_table_attrib && entry->buf != NULL) {
            plan->state = -1;
            return 0;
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
            const int covered =
                ((type == _UNIFORM_BUFFER_RES ||
                  type == _UNIFORM_CONSTANT_RES ||
                  type == _SAMPLED_IMAGE_RES) &&
                 bufferStage) ||
                (type == _STAGE_INPUT_RES && stage == _VERTEX_SHADER);
            if (!covered) {
                plan->state = -1;
                return 0;
            }
            /* Sampled-image arrays cannot be mapped per-element; the
             * record side also disqualifies them, this is defensive. */
            if (type == _SAMPLED_IMAGE_RES) {
                MGLShaderResourceList *list =
                    &prog->shader_resources_list[stage][type];
                for (GLuint ri = 0; ri < list->count; ri++) {
                    if (list->list[ri].is_array) {
                        plan->state = -1;
                        return 0;
                    }
                }
            }
        }
        /* Struct-packed plain uniforms bind a freshly packed buffer per
         * draw — not the recorded per-location GL buffers — so they
         * need the buffer-map packing path and stay uncovered. */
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
                    plan->state = -1;
                    return 0;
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



/* === PSO key cache: MGLStateKey -> pipeline-cache key words ============
 * Populated for free during the legacy per-batch flush (the sync already
 * computed the words; cProc copies them out via
 * mglRenderPassLastPipelineKeyWords).  The workspace-free consume path
 * consults this so a batch whose state was seen in an earlier flush can
 * skip the workspace entirely.  Direct-mapped; collisions and misses
 * simply mean "not workspace-free eligible" — never wrong, only slower. */

#define MGL_BATCH_PSO_KEY_CACHE_SIZE 256u

typedef struct MGLBatchPsoKeyEntry_t {
    MGLStateKey key;
    uint64_t    words[MGL_RENDER_PIPELINE_CACHE_KEY_WORDS];
    MGLBatchPsoActivation activation;
    uint8_t     valid;
    uint8_t     activation_valid;
    uint8_t     _pad[6];
} MGLBatchPsoKeyEntry;

static MGLBatchPsoKeyEntry g_mglBatchPsoKeyCache[MGL_BATCH_PSO_KEY_CACHE_SIZE];

static uint32_t mglBatchPsoKeyHash(const MGLStateKey *key)
{
    /* FNV-1a over the whole key — mglStateKeysEqual is memcmp, so any
     * deterministic byte hash is consistent with it. */
    const unsigned char *p = (const unsigned char *)key;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < sizeof(*key); i++) {
        h = (h ^ p[i]) * 16777619u;
    }
    return h;
}

void mglBatchPsoKeyCacheStore(const MGLStateKey *key,
                              const uint64_t *words,
                              const MGLBatchPsoActivation *activation)
{
    if (!key || !words) {
        return;
    }
    MGLBatchPsoKeyEntry *e =
        &g_mglBatchPsoKeyCache[mglBatchPsoKeyHash(key) &
                               (MGL_BATCH_PSO_KEY_CACHE_SIZE - 1u)];
    memcpy(&e->key, key, sizeof(e->key));
    memcpy(e->words, words, sizeof(e->words));
    if (activation) {
        e->activation = *activation;
        e->activation_valid = 1;
    } else {
        memset(&e->activation, 0, sizeof(e->activation));
        e->activation_valid = 0;
    }
    e->valid = 1;
}

int mglBatchPsoKeyCacheLookup(const MGLStateKey *key,
                              uint64_t *words_out)
{
    if (!key || !words_out) {
        return 0;
    }
    const MGLBatchPsoKeyEntry *e =
        &g_mglBatchPsoKeyCache[mglBatchPsoKeyHash(key) &
                               (MGL_BATCH_PSO_KEY_CACHE_SIZE - 1u)];
    if (!e->valid || memcmp(&e->key, key, sizeof(e->key)) != 0) {
        return 0;
    }
    memcpy(words_out, e->words, sizeof(e->words));
    return 1;
}

static const MGLBatchPsoKeyEntry *mglBatchPsoKeyCacheFind(
    const MGLStateKey *key)
{
    if (!key) {
        return NULL;
    }
    const MGLBatchPsoKeyEntry *e =
        &g_mglBatchPsoKeyCache[mglBatchPsoKeyHash(key) &
                               (MGL_BATCH_PSO_KEY_CACHE_SIZE - 1u)];
    if (!e->valid || memcmp(&e->key, key, sizeof(e->key)) != 0) {
        return NULL;
    }
    return e;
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

int mglBatchPsoLookupPipeline(void *renderer, const MGLDrawBatch *batch,
                              void **pipeline_out)
{
    if (!batch) {
        return 0;
    }
    return mglBatchPsoLookupEntryPipeline(
        renderer, mglBatchPsoKeyCacheFind(&batch->key), pipeline_out,
        NULL, NULL);
}

int mglBatchPsoActivateForBatch(void *renderer, const MGLDrawBatch *batch,
                                void **pipeline_out)
{
    if (pipeline_out) {
        *pipeline_out = NULL;
    }
    if (!renderer || !batch) {
        return 0;
    }
    const MGLBatchPsoKeyEntry *entry =
        mglBatchPsoKeyCacheFind(&batch->key);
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
