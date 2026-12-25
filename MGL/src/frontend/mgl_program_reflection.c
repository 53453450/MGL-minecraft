/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

#include "mgl_shader_abi.h"   /* MGL_ADVANCED_BLEND_EQUATION_COUNT */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_program_reflection.h"
#include "mgl.h"
#include "mgl_glsl_ast.h" /* MGLTranslationUnit / MGLDecl: gl_PerVertex redeclarations */
#include "mgl_render_api_lifecycle.h" /* mglRenderReleaseMetalObject */
#include "mgl_program_backend.h"
#include "mgl_render_api_program.h"
#include "mgl_render_api_engine.h"

_Static_assert(sizeof(((struct MGLProgramBackend *)0)->modules) <=
                   (size_t)MGL_RENDER_PROGRAM_MODULE_BACKEND_BLOB,
               "MGL_RENDER_PROGRAM_MODULE_BACKEND_BLOB too small");
_Static_assert(MGL_PROGRAM_BACKEND_STAGES == _MAX_SHADER_TYPES,
               "program backend stage count must match shader types");

_Static_assert(MGL_BACKEND_ADVANCED_BLEND_SLOTS ==
                   MGL_ADVANCED_BLEND_EQUATION_COUNT,
               "one backend slot per advanced blend equation");

static void mglShaderVariantEntryClear(struct MGLShaderVariantEntry *entry)
{
    if (!entry) {
        return;
    }
    free(entry->metallib_bytes);
    if (entry->mtl_function) {
        mglRenderReleaseMetalObject(entry->mtl_function);
        entry->mtl_function = NULL;
    }
    if (entry->mtl_library) {
        mglRenderReleaseMetalObject(entry->mtl_library);
        entry->mtl_library = NULL;
    }
    memset(entry, 0, sizeof(*entry));
}

static void mglStageCompileRecipeFree(struct MGLStageCompileRecipe *recipe)
{
    if (!recipe) {
        return;
    }
    free(recipe->source);
    if (recipe->attrib_names) {
        for (uint32_t i = 0; i < recipe->attrib_name_count; i++) {
            free(recipe->attrib_names[i]);
        }
        free(recipe->attrib_names);
    }
    if (recipe->frag_data_names) {
        for (uint32_t i = 0; i < recipe->frag_data_count; i++) {
            free(recipe->frag_data_names[i]);
        }
        free(recipe->frag_data_names);
    }
    free(recipe->frag_data_color_numbers);
    free(recipe->frag_data_indices);
    free(recipe);
}

void mglShaderModuleBackendClear(struct MGLShaderModuleBackend *module)
{
    if (!module) {
        return;
    }
    if (module->variants) {
        for (uint32_t i = 0; i < module->variant_count; i++) {
            mglShaderVariantEntryClear(&module->variants[i]);
        }
        free(module->variants);
    }
    mglStageCompileRecipeFree(module->recipe);
    memset(module, 0, sizeof(*module));
}

void mglProgramBackendRelease(Program *program)
{
    if (!program || !program->backend) {
        return;
    }
    if (program->backend->program_key != 0u) {
        mglRenderUnregisterProgramFunctions(program->backend->program_key);
        program->backend->program_key = 0u;
    }
    for (int stage = 0; stage < MGL_PROGRAM_BACKEND_STAGES; stage++) {
        mglShaderModuleBackendClear(&program->backend->modules[stage]);
    }
    free(program->backend);
    program->backend = NULL;
}

void clearStageCompileState(Program *program, int stage)
{
    if (!program || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        return;
    }

    MGLShaderModule *compiled = &program->modules[stage];
    free(compiled->entry_point);
    compiled->entry_point = NULL;
    if (program->backend) {
        mglShaderModuleBackendClear(&program->backend->modules[stage]);
    }

    for (int type = 0; type < MGL_MAX_SHADER_RESOURCES; type++) {
        MGLShaderResourceList *list = &program->shader_resources_list[stage][type];
        for (GLuint i = 0; i < list->count; i++) {
            mglFreeMGLShaderResourceOwnedFields(&list->list[i]);
        }
        free(list->list);
        list->list = NULL;
        list->count = 0;
    }
}

GLboolean mglProgramPerVertexSignature(Program *program, int stage,
                                       unsigned *signature)
{
    if (signature) {
        *signature = 0;
    }
    if (!program || !signature || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        return GL_FALSE;
    }

    /* A gl_PerVertex redeclaration is a normal block declaration in the parsed
     * TU (type name "gl_PerVertex", members = the redeclared builtins), so the
     * signature is read from the declaration instead of scanning the source
     * text for the block and its member tokens: a commented-out or similarly
     * named struct is no longer mistaken for a redeclaration, and a stage
     * without a TU simply has no signature.  The instance name is irrelevant -
     * `out gl_PerVertex { ... } vs_out;` declares the same interface. */
    Shader *shader = program->shader_slots[stage];
    MGLTranslationUnit *tu = shader ? shader->frontend_tu : NULL;
    if (!tu) {
        return GL_FALSE;
    }

    unsigned result = 0;
    GLboolean found = GL_FALSE;
    for (uint32_t i = 0; i < tu->decl_count; i++) {
        for (MGLDecl *decl = tu->decls[i]; decl; decl = decl->next_declarator) {
            if (!decl->type || !decl->type->name ||
                strcmp(decl->type->name, "gl_PerVertex") != 0) {
                continue;
            }
            for (uint32_t m = 0; m < decl->struct_member_count; m++) {
                const MGLDecl *member = decl->struct_members[m];
                const char *name = member ? member->name : NULL;
                if (!name) {
                    continue;
                }
                if (strcmp(name, "gl_Position") == 0) {
                    result |= 1u << 0;
                } else if (strcmp(name, "gl_PointSize") == 0) {
                    result |= 1u << 1;
                } else if (strcmp(name, "gl_ClipDistance") == 0) {
                    result |= 1u << 2;
                } else if (strcmp(name, "gl_CullDistance") == 0) {
                    result |= 1u << 3;
                }
            }
            found = GL_TRUE;
        }
    }

    if (found) {
        *signature = result;
    }
    return found;
}

GLboolean mglProgramPipelinePerVertexCompatible(
    Program *const *stage_programs)
{
    unsigned reference = 0;
    GLboolean have_reference = GL_FALSE;
    if (!stage_programs) {
        return GL_TRUE;
    }

    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        Program *program = stage_programs[stage];
        unsigned signature = 0;
        if (!program || !program->shader_slots[stage] ||
            !mglProgramPerVertexSignature(program, stage, &signature)) {
            continue;
        }
        if (!have_reference) {
            reference = signature;
            have_reference = GL_TRUE;
        } else if (signature != reference) {
            return GL_FALSE;
        }
    }
    return GL_TRUE;
}

GLboolean mglProgramPipelineHasOrphanedLinkedStages(
    Program *const *stage_programs)
{
    if (!stage_programs) {
        return GL_FALSE;
    }
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        Program *program = stage_programs[stage];
        if (!program) {
            continue;
        }
        for (int other = 0; other < _MAX_SHADER_TYPES; other++) {
            if (program->shader_slots[other] &&
                stage_programs[other] != program) {
                return GL_TRUE;
            }
        }
    }
    return GL_FALSE;
}

GLboolean mglLinkedProgramPerVertexCompatible(Program *program)
{
    Program *stages[_MAX_SHADER_TYPES] = {0};
    if (!program) {
        return GL_TRUE;
    }
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        if ((program->attached_shader_mask & (1u << stage)) &&
            program->shader_slots[stage]) {
            stages[stage] = program;
        }
    }
    return mglProgramPipelinePerVertexCompatible(stages);
}

void applyFragmentOutputLocationIndices(Program *program)
{
    if (!program || program->frag_data_location_count == 0) return;
    MGLShaderResourceList *outputs =
        &program->shader_resources_list[_FRAGMENT_SHADER][_STAGE_OUTPUT_RES];
    for (GLuint i = 0; i < outputs->count; i++) {
        MGLShaderResource *output = &outputs->list[i];
        if (!output->name || output->location_explicit) continue;
        for (GLuint j = 0; j < program->frag_data_location_count; j++) {
            if (program->frag_data_location_names[j] &&
                strcmp(program->frag_data_location_names[j], output->name) == 0) {
                output->location = program->frag_data_color_numbers[j];
                output->location_index = program->frag_data_indices[j];
                break;
            }
        }
    }
}

GLboolean mglProgramVaryingTypesCompatible(const MGLShaderResource *a,
                                           const MGLShaderResource *b)
{
    if (!a || !b) return GL_FALSE;
    if (a->gl_type && b->gl_type && a->gl_type != b->gl_type) {
        return GL_FALSE;
    }
    if (a->gl_array_size > 0 && b->gl_array_size > 0 &&
        a->gl_array_size != b->gl_array_size) {
        return GL_FALSE;
    }
    return GL_TRUE;
}

MGLShaderResource *mglFindVaryingByName(MGLShaderResourceList *list,
                                    const char *name,
                                    const MGLShaderResource *type_peer)
{
    if (!list || !name) return NULL;
    for (GLuint i = 0; i < list->count; i++) {
        MGLShaderResource *candidate = &list->list[i];
        if (candidate->name && strcmp(candidate->name, name) == 0 &&
            (!type_peer || mglProgramVaryingTypesCompatible(candidate,
                                                            type_peer))) {
            return candidate;
        }
    }
    return NULL;
}

MGLShaderResource *mglFindVaryingByLocation(MGLShaderResourceList *list,
                                        GLuint location,
                                        const MGLShaderResource *type_peer)
{
    if (!list) return NULL;
    for (GLuint i = 0; i < list->count; i++) {
        MGLShaderResource *candidate = &list->list[i];
        if (candidate->location == location &&
            (!type_peer || mglProgramVaryingTypesCompatible(candidate,
                                                            type_peer))) {
            return candidate;
        }
    }
    return NULL;
}

static void mglAlignInputsToOutputs(MGLShaderResourceList *outputs,
                                    MGLShaderResourceList *inputs)
{
    if (!outputs || !inputs) return;
    for (GLuint i = 0; i < inputs->count; i++) {
        MGLShaderResource *input = &inputs->list[i];
        MGLShaderResource *output = mglFindVaryingByName(outputs, input->name,
                                                     input);
        if (!output) {
            output = mglFindVaryingByLocation(outputs, input->location, input);
        }
        if (output) {
            input->location = output->location;
        }
    }
}

void alignFragmentInputLocationsToVertexOutputs(Program *program)
{
    if (!program) return;
    mglAlignInputsToOutputs(
        &program->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES],
        &program->shader_resources_list[_FRAGMENT_SHADER][_STAGE_INPUT_RES]);
}

void mglBridgeSkippedGeometryShaderVaryings(Program *program)
{
    if (!program || !program->shader_slots[_GEOMETRY_SHADER]) return;
    mglAlignInputsToOutputs(
        &program->shader_resources_list[_GEOMETRY_SHADER][_STAGE_OUTPUT_RES],
        &program->shader_resources_list[_FRAGMENT_SHADER][_STAGE_INPUT_RES]);
}

void mglRenderProgramReleaseBackend(Program *program)
{
    mglProgramBackendRelease(program);
}

uint64_t mglRenderProgramPipelineCacheInstanceId(const Program *program)
{
    return mglProgramBackendView(program)->pipeline_cache_instance_id;
}

void mglRenderProgramAssignPipelineCacheInstanceId(Program *program,
                                                   uint64_t instance_id)
{
    mglProgramBackendEnsure(program)->pipeline_cache_instance_id = instance_id;
}

void mglRenderProgramBumpPipelineCacheGeneration(Program *program)
{
    mglProgramBackendEnsure(program)->pipeline_cache_generation++;
}

void mglRenderProgramCaptureModuleBackends(Program *program, void *blob,
                                           size_t blob_bytes)
{
    size_t need = sizeof(((struct MGLProgramBackend *)0)->modules);
    if (!blob || blob_bytes < need) {
        return;
    }
    memset(blob, 0, blob_bytes);
    if (program && program->backend) {
        memcpy(blob, program->backend->modules, need);
        memset(program->backend->modules, 0, need);
    }
}

void mglRenderProgramClearModuleBackends(Program *program)
{
    if (program && program->backend) {
        memset(program->backend->modules, 0,
               sizeof(program->backend->modules));
    }
}

void mglRenderProgramRestoreModuleBackends(Program *program, const void *blob,
                                           size_t blob_bytes)
{
    size_t need = sizeof(((struct MGLProgramBackend *)0)->modules);
    if (!program || !blob || blob_bytes < need) {
        return;
    }
    memcpy(mglProgramBackendEnsure(program)->modules, blob, need);
}

void mglRenderProgramClearCapturedModuleBackend(void *blob, size_t blob_bytes,
                                                int stage)
{
    size_t one = sizeof(struct MGLShaderModuleBackend);
    size_t need = one * (size_t)MGL_PROGRAM_BACKEND_STAGES;
    if (!blob || blob_bytes < need || stage < 0 ||
        stage >= MGL_PROGRAM_BACKEND_STAGES) {
        return;
    }
    mglShaderModuleBackendClear(
        (struct MGLShaderModuleBackend *)((unsigned char *)blob +
                                          (size_t)stage * one));
}

static struct MGLShaderVariantEntry *
mglShaderModuleUpsertVariant(struct MGLShaderModuleBackend *mod,
                             MGLShaderVariantKey key)
{
    if (!mod) {
        return NULL;
    }
    struct MGLShaderVariantEntry *existing =
        mglShaderModuleFindVariant(mod, key);
    if (existing) {
        return existing;
    }
    if (mod->variant_count >= mod->variant_cap) {
        uint32_t new_cap = mod->variant_cap ? mod->variant_cap * 2u : 4u;
        struct MGLShaderVariantEntry *grown =
            (struct MGLShaderVariantEntry *)realloc(
                mod->variants, (size_t)new_cap * sizeof(*grown));
        if (!grown) {
            return NULL;
        }
        mod->variants = grown;
        mod->variant_cap = new_cap;
    }
    uint32_t insert_idx = mod->variant_count++;
    /* Keep MGL_VARIANT_MAIN at slot 0 for O(1) hot-path lookup. */
    if (key.kind == MGL_VARIANT_MAIN && insert_idx > 0u) {
        memmove(&mod->variants[1], &mod->variants[0],
                (size_t)insert_idx * sizeof(mod->variants[0]));
        insert_idx = 0u;
    }
    struct MGLShaderVariantEntry *entry = &mod->variants[insert_idx];
    memset(entry, 0, sizeof(*entry));
    entry->key = key;
    return entry;
}

int mglRenderProgramPublishVariantMetallib(Program *program, int stage,
                                           MGLShaderVariantKey key,
                                           unsigned char *bytes, size_t size)
{
    if (!program || stage < 0 || stage >= MGL_PROGRAM_BACKEND_STAGES) {
        free(bytes);
        return -1;
    }
    struct MGLShaderModuleBackend *mod = mglProgramModuleBackend(program, stage);
    struct MGLShaderVariantEntry *entry = mglShaderModuleUpsertVariant(mod, key);
    if (!entry) {
        free(bytes);
        return -1;
    }
    mglShaderVariantEntryClear(entry);
    entry->key = key;
    entry->metallib_bytes = bytes;
    entry->metallib_size = bytes ? size : 0u;
    entry->state = (bytes && size > 0u) ? MGL_VARIANT_STATE_HAS_BYTES
                                        : MGL_VARIANT_STATE_EMPTY;
    return 0;
}

int mglRenderProgramHasVariant(const Program *program, int stage,
                               MGLShaderVariantKey key)
{
    return mglShaderModuleHasVariant(mglProgramModuleView(program, stage), key);
}

int mglRenderProgramSetStageRecipe(Program *program, int stage,
                                   const char *source, uint32_t air_flags,
                                   const void *iface_peers,
                                   uint32_t sparse_index,
                                   uint32_t tess_patch_vertices,
                                   const char *const *attrib_names,
                                   uint32_t attrib_name_count)
{
    if (!program || stage < 0 || stage >= MGL_PROGRAM_BACKEND_STAGES) {
        return -1;
    }
    struct MGLShaderModuleBackend *mod = mglProgramModuleBackend(program, stage);
    /* Drop any previously cached on-demand logic-op variants built from older inputs. */
    if (mod->variants) {
        uint32_t w = 0u;
        for (uint32_t i = 0; i < mod->variant_count; i++) {
            if (mod->variants[i].key.kind == MGL_VARIANT_LOGIC_OP) {
                mglShaderVariantEntryClear(&mod->variants[i]);
                continue;
            }
            if (w != i) {
                mod->variants[w] = mod->variants[i];
            }
            w++;
        }
        mod->variant_count = w;
    }
    mod->logic_op_next = 0u;
    mglStageCompileRecipeFree(mod->recipe);
    mod->recipe = NULL;
    if (!source) {
        return 0;
    }
    struct MGLStageCompileRecipe *recipe =
        (struct MGLStageCompileRecipe *)calloc(1, sizeof(*recipe));
    if (!recipe) {
        return -1;
    }
    recipe->source = strdup(source);
    if (!recipe->source) {
        free(recipe);
        return -1;
    }
    recipe->air_flags = air_flags;
    recipe->iface_peers = iface_peers;
    recipe->sparse_index = sparse_index;
    recipe->tess_patch_vertices = tess_patch_vertices;
    if (attrib_names && attrib_name_count > 0u) {
        recipe->attrib_names = (char **)calloc(attrib_name_count, sizeof(char *));
        if (recipe->attrib_names) {
            recipe->attrib_name_count = attrib_name_count;
            for (uint32_t i = 0; i < attrib_name_count; i++) {
                if (attrib_names[i]) {
                    recipe->attrib_names[i] = strdup(attrib_names[i]);
                }
            }
        }
    }
    mod->recipe = recipe;
    return 0;
}

int mglRenderProgramSetStageRecipeFragBindings(Program *program, int stage,
                                               const char *const *names,
                                               const uint32_t *color_numbers,
                                               const uint32_t *indices,
                                               uint32_t count)
{
    if (!program || stage < 0 || stage >= MGL_PROGRAM_BACKEND_STAGES) {
        return -1;
    }
    struct MGLShaderModuleBackend *mod = mglProgramModuleBackend(program, stage);
    struct MGLStageCompileRecipe *recipe = mod->recipe;
    if (!recipe || count == 0u || !names || !color_numbers || !indices) {
        return 0;
    }
    if (recipe->frag_data_names) {
        for (uint32_t i = 0; i < recipe->frag_data_count; i++) {
            free(recipe->frag_data_names[i]);
        }
        free(recipe->frag_data_names);
        recipe->frag_data_names = NULL;
    }
    free(recipe->frag_data_color_numbers);
    free(recipe->frag_data_indices);
    recipe->frag_data_color_numbers = NULL;
    recipe->frag_data_indices = NULL;
    recipe->frag_data_count = 0u;

    recipe->frag_data_names = (char **)calloc(count, sizeof(char *));
    recipe->frag_data_color_numbers = (uint32_t *)calloc(count, sizeof(uint32_t));
    recipe->frag_data_indices = (uint32_t *)calloc(count, sizeof(uint32_t));
    if (!recipe->frag_data_names || !recipe->frag_data_color_numbers ||
        !recipe->frag_data_indices) {
        free(recipe->frag_data_names);
        free(recipe->frag_data_color_numbers);
        free(recipe->frag_data_indices);
        recipe->frag_data_names = NULL;
        recipe->frag_data_color_numbers = NULL;
        recipe->frag_data_indices = NULL;
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (names[i]) {
            recipe->frag_data_names[i] = strdup(names[i]);
        }
        recipe->frag_data_color_numbers[i] = color_numbers[i];
        recipe->frag_data_indices[i] = indices[i];
    }
    recipe->frag_data_count = count;
    return 0;
}

void mglRenderProgramSetModuleNeedsRuntimeArraySizeBuffer(Program *program,
                                                          int stage, int needs)
{
    mglProgramModuleBackend(program, stage)->needs_runtime_array_size_buffer =
        needs ? 1u : 0u;
}

void mglRenderProgramSetModuleNeedsSparseResidency(Program *program,
                                                   int stage, int needs,
                                                   uint32_t buffer_index)
{
    struct MGLShaderModuleBackend *mod = mglProgramModuleBackend(program, stage);
    mod->needs_sparse_residency = needs ? 1u : 0u;
    mod->sparse_residency_buffer_index = needs ? (uint8_t)buffer_index : 0u;
}

void mglRenderProgramSetModuleNeedsBindlessHeap(Program *program, int stage,
                                                int needs)
{
    mglProgramModuleBackend(program, stage)->needs_bindless_heap =
        needs ? 1u : 0u;
}

void mglRenderProgramSetModuleIsNoopFragment(Program *program, int stage,
                                             int is_noop)
{
    mglProgramModuleBackend(program, stage)->is_noop_fragment =
        is_noop ? 1u : 0u;
}

int mglRenderProgramModuleNeedsSparseResidency(const Program *program,
                                               int stage)
{
    return mglProgramModuleView(program, stage)->needs_sparse_residency != 0u;
}

uint32_t mglRenderProgramModuleSparseResidencyBufferIndex(const Program *program,
                                                          int stage)
{
    return (uint32_t)mglProgramModuleView(program, stage)
        ->sparse_residency_buffer_index;
}

int mglRenderProgramModuleNeedsBindlessHeap(const Program *program, int stage)
{
    return mglProgramModuleView(program, stage)->needs_bindless_heap != 0u;
}

int mglRenderProgramModuleNeedsRuntimeArraySizeBuffer(const Program *program,
                                                      int stage)
{
    return mglProgramModuleView(program, stage)->needs_runtime_array_size_buffer != 0u;
}

/* Evaluate a GLSL constant initializer into up to 16 x 32-bit words.
 * Covers scalar / small-vector literals and constructors used as uniform
 * defaults (CTS `uniform uint id = 2;`). Returns word count, or 0. */
static uint32_t mglEvalConstUniformInit(const MGLExpr *e, uint32_t words[16],
                                        uint32_t *out_base)
{
    if (!e || !words || !out_base) {
        return 0u;
    }
    if (e->kind == MGL_EXPR_LITERAL) {
        *out_base = e->u.literal.base;
        switch (e->u.literal.base) {
        case MGL_AST_TYPE_BOOL:
        case MGL_AST_TYPE_INT: {
            GLint v = (GLint)e->u.literal.value;
            memcpy(words, &v, sizeof(v));
            return 1u;
        }
        case MGL_AST_TYPE_UINT: {
            GLuint v = (GLuint)e->u.literal.value;
            memcpy(words, &v, sizeof(v));
            return 1u;
        }
        case MGL_AST_TYPE_FLOAT: {
            GLfloat v = (GLfloat)e->u.literal.value;
            memcpy(words, &v, sizeof(v));
            return 1u;
        }
        default:
            return 0u;
        }
    }
    if (e->kind == MGL_EXPR_UNARY && e->u.unary.op == MGL_OP_SUB &&
        e->u.unary.operand) {
        uint32_t base = 0u;
        uint32_t n = mglEvalConstUniformInit(e->u.unary.operand, words, &base);
        if (n != 1u) {
            return 0u;
        }
        *out_base = base;
        if (base == MGL_AST_TYPE_FLOAT) {
            GLfloat v;
            memcpy(&v, words, sizeof(v));
            v = -v;
            memcpy(words, &v, sizeof(v));
            return 1u;
        }
        if (base == MGL_AST_TYPE_INT || base == MGL_AST_TYPE_BOOL) {
            GLint v;
            memcpy(&v, words, sizeof(v));
            v = -v;
            memcpy(words, &v, sizeof(v));
            return 1u;
        }
        return 0u;
    }
    if (e->kind == MGL_EXPR_CALL && e->u.call.name && e->u.call.arg_count > 0u &&
        e->u.call.arg_count <= 16u) {
        /* Scalar/vector constructors and array ctors: int(x), uint[8](...),
         * int[](...). */
        const char *name = e->u.call.name;
        uint32_t expect_base = 0u;
        uint32_t expect_comps = 1u;
        const int is_arr = e->u.call.is_array_ctor;
        if (strcmp(name, "int") == 0) {
            expect_base = MGL_AST_TYPE_INT;
            expect_comps = is_arr ? e->u.call.arg_count : 1u;
        } else if (strcmp(name, "uint") == 0) {
            expect_base = MGL_AST_TYPE_UINT;
            expect_comps = is_arr ? e->u.call.arg_count : 1u;
        } else if (strcmp(name, "float") == 0) {
            expect_base = MGL_AST_TYPE_FLOAT;
            expect_comps = is_arr ? e->u.call.arg_count : 1u;
        } else if (strcmp(name, "bool") == 0) {
            expect_base = MGL_AST_TYPE_BOOL;
            expect_comps = is_arr ? e->u.call.arg_count : 1u;
        } else if (strcmp(name, "ivec2") == 0 || strcmp(name, "ivec3") == 0 ||
                   strcmp(name, "ivec4") == 0) {
            expect_base = MGL_AST_TYPE_INT;
            expect_comps = (uint32_t)(name[4] - '0');
        } else if (strcmp(name, "uvec2") == 0 || strcmp(name, "uvec3") == 0 ||
                   strcmp(name, "uvec4") == 0) {
            expect_base = MGL_AST_TYPE_UINT;
            expect_comps = (uint32_t)(name[4] - '0');
        } else if (strcmp(name, "vec2") == 0 || strcmp(name, "vec3") == 0 ||
                   strcmp(name, "vec4") == 0) {
            expect_base = MGL_AST_TYPE_FLOAT;
            expect_comps = (uint32_t)(name[3] - '0');
        } else if (strncmp(name, "mat", 3) == 0 && name[3] >= '2' &&
                   name[3] <= '4') {
            expect_base = MGL_AST_TYPE_FLOAT;
            if (name[4] == '\0') {
                uint32_t d = (uint32_t)(name[3] - '0');
                expect_comps = d * d;
            } else if (name[4] == 'x' && name[5] >= '2' && name[5] <= '4' &&
                       name[6] == '\0') {
                expect_comps = (uint32_t)(name[3] - '0') *
                               (uint32_t)(name[5] - '0');
            } else {
                return 0u;
            }
        } else {
            return 0u;
        }
        if (is_arr) {
            expect_comps = e->u.call.arg_count;
        }
        if (expect_comps == 0u || expect_comps > 16u) {
            return 0u;
        }
        *out_base = expect_base;
        uint32_t woff = 0u;
        const int splat = !is_arr && e->u.call.arg_count == 1u &&
            expect_comps > 1u && strncmp(name, "mat", 3) != 0;
        for (uint32_t ai = 0u; ai < e->u.call.arg_count; ai++) {
            uint32_t ab = 0u;
            uint32_t tmp[16];
            uint32_t na = mglEvalConstUniformInit(e->u.call.args[ai], tmp, &ab);
            if (na == 0u) {
                return 0u;
            }
            if (splat) {
                if (na != 1u) {
                    return 0u;
                }
                na = expect_comps;
                for (uint32_t k = 1u; k < na; k++) {
                    tmp[k] = tmp[0];
                }
            }
            if (woff + na > expect_comps) {
                return 0u;
            }
            for (uint32_t k = 0u; k < na; k++) {
                uint32_t src = tmp[splat ? 0u : k];
                if (expect_base == MGL_AST_TYPE_FLOAT &&
                    ab != MGL_AST_TYPE_FLOAT) {
                    GLfloat fv = 0.0f;
                    if (ab == MGL_AST_TYPE_INT || ab == MGL_AST_TYPE_BOOL) {
                        GLint iv;
                        memcpy(&iv, &src, sizeof(iv));
                        fv = (GLfloat)iv;
                    } else if (ab == MGL_AST_TYPE_UINT) {
                        GLuint uv;
                        memcpy(&uv, &src, sizeof(uv));
                        fv = (GLfloat)uv;
                    } else {
                        return 0u;
                    }
                    memcpy(&words[woff], &fv, sizeof(fv));
                } else if (expect_base != MGL_AST_TYPE_FLOAT &&
                           ab == MGL_AST_TYPE_FLOAT) {
                    GLfloat fv;
                    memcpy(&fv, &src, sizeof(fv));
                    if (expect_base == MGL_AST_TYPE_UINT) {
                        GLuint uv = (GLuint)fv;
                        memcpy(&words[woff], &uv, sizeof(uv));
                    } else {
                        GLint iv = (GLint)fv;
                        memcpy(&words[woff], &iv, sizeof(iv));
                    }
                } else {
                    words[woff] = src;
                }
                if (expect_base == MGL_AST_TYPE_BOOL) {
                    GLint bv;
                    memcpy(&bv, &words[woff], sizeof(bv));
                    bv = bv ? 1 : 0;
                    memcpy(&words[woff], &bv, sizeof(bv));
                }
                woff++;
            }
            if (splat) {
                break;
            }
        }
        if (woff != expect_comps) {
            return 0u;
        }
        return expect_comps;
    }
    return 0u;
}

/* Seed plain-uniform CPU slots from GLSL default initializers so the first
 * draw sees defaults without SSA-folding them (which would ignore glUniform*). */
void mglSeedUniformInitializers(GLMContext ctx, Program *pptr)
{
    if (!ctx || !pptr) {
        return;
    }
    Program *prev_prog = (ctx->state.program);
    GLuint prev_name = (ctx->state.program_name);
    (ctx->state.program) = pptr;
    (ctx->state.program_name) = pptr->name;

    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        Shader *shader = pptr->shader_slots[stage];
        if (!shader || !shader->src) {
            continue;
        }
        MGLTranslationUnit *tu = shader->frontend_tu;
        if (!tu) {
            continue;
        }
        for (uint32_t di = 0; di < tu->decl_count; di++) {
            for (MGLDecl *d = tu->decls[di]; d; d = d->next_declarator) {
                if (!d->name || !d->init || d->body) {
                    continue;
                }
                if (!(d->qualifiers & MGL_AST_Q_UNIFORM) ||
                    (d->qualifiers & MGL_AST_Q_BUFFER) ||
                    (d->qualifiers & MGL_AST_Q_CONST)) {
                    continue;
                }
                /* Skip interface blocks / opaque types. */
                if (d->struct_members ||
                    (d->type && (d->type->base == MGL_AST_TYPE_SAMPLER ||
                                 d->type->base == MGL_AST_TYPE_IMAGE ||
                                 d->type->base == MGL_AST_TYPE_ATOMIC_UINT ||
                                 d->type->base == MGL_AST_TYPE_STRUCT))) {
                    continue;
                }
                GLint loc = mglGetUniformLocation(ctx, pptr->name, d->name);
                if (loc < 0) {
                    continue;
                }
                uint32_t words_local[16];
                uint32_t *words = words_local;
                uint32_t *words_heap = NULL;
                uint32_t base = 0u;
                uint32_t n = 0u;
                const int is_init_list = (d->init->kind == MGL_EXPR_INIT_LIST);
                const int is_arr_ctor =
                    (d->init->kind == MGL_EXPR_CALL &&
                     d->init->u.call.is_array_ctor);
                if (is_init_list || is_arr_ctor) {
                    uint32_t argc = is_init_list
                        ? d->init->u.init_list.arg_count
                        : d->init->u.call.arg_count;
                    MGLExpr **args = is_init_list
                        ? d->init->u.init_list.args
                        : d->init->u.call.args;
                    if (argc == 0u || !args) {
                        continue;
                    }
                    uint32_t elem_comps = 1u;
                    if (d->type && d->type->vec_size > 1)
                        elem_comps = (uint32_t)d->type->vec_size;
                    uint32_t cap = argc * elem_comps;
                    if (cap < argc)
                        cap = argc;
                    if (cap > 16u) {
                        words_heap = (uint32_t *)calloc(cap, sizeof(uint32_t));
                        if (!words_heap) {
                            continue;
                        }
                        words = words_heap;
                    }
                    int ok = 1;
                    uint32_t want = (d->type && d->type->base)
                        ? d->type->base : 0u;
                    uint32_t woff = 0u;
                    for (uint32_t ei = 0u; ei < argc; ei++) {
                        uint32_t tmp[16];
                        uint32_t ab = 0u;
                        uint32_t nw = mglEvalConstUniformInit(args[ei], tmp,
                                                              &ab);
                        if (nw == 0u || woff + nw > cap) {
                            ok = 0;
                            break;
                        }
                        if (ei == 0u) {
                            base = want ? want : ab;
                        }
                        for (uint32_t k = 0u; k < nw; k++) {
                            if (want == MGL_AST_TYPE_FLOAT &&
                                ab != MGL_AST_TYPE_FLOAT) {
                                GLfloat fv = 0.0f;
                                if (ab == MGL_AST_TYPE_INT ||
                                    ab == MGL_AST_TYPE_BOOL) {
                                    GLint iv;
                                    memcpy(&iv, tmp + k, sizeof(iv));
                                    fv = (GLfloat)iv;
                                } else if (ab == MGL_AST_TYPE_UINT) {
                                    GLuint uv;
                                    memcpy(&uv, tmp + k, sizeof(uv));
                                    fv = (GLfloat)uv;
                                }
                                memcpy(&words[woff], &fv, sizeof(fv));
                            } else {
                                words[woff] = tmp[k];
                            }
                            woff++;
                        }
                    }
                    if (!ok) {
                        free(words_heap);
                        continue;
                    }
                    n = woff;
                    if (want) {
                        base = want;
                    }
                } else {
                    n = mglEvalConstUniformInit(d->init, words, &base);
                }
                if (n == 0u) {
                    static int s_seedFailLogged;
                    if (!s_seedFailLogged) {
                        fprintf(stderr,
                                "MGL WARNING: uniform initializer seeding "
                                "failed (first: '%s' program=%u); defaults "
                                "may be zero\n",
                                d->name, (unsigned)pptr->name);
                        s_seedFailLogged = 1;
                    }
                    free(words_heap);
                    continue;
                }
                const int is_array = (d->array_count > 0u) ||
                    (d->init && d->init->kind == MGL_EXPR_INIT_LIST) ||
                    (d->init && d->init->kind == MGL_EXPR_CALL &&
                     d->init->u.call.is_array_ctor);
                const uint32_t vsz = (d->type && d->type->vec_size >= 2 &&
                                      d->type->vec_size <= 4)
                    ? (uint32_t)d->type->vec_size : 1u;
                switch (base) {
                case MGL_AST_TYPE_BOOL:
                case MGL_AST_TYPE_INT:
                    if (is_array) {
                        if (vsz == 4u && (n % 4u) == 0u)
                            mglUniform4iv(ctx, loc, (GLsizei)(n / 4u), (const GLint *)words);
                        else if (vsz == 3u && (n % 3u) == 0u)
                            mglUniform3iv(ctx, loc, (GLsizei)(n / 3u), (const GLint *)words);
                        else if (vsz == 2u && (n % 2u) == 0u)
                            mglUniform2iv(ctx, loc, (GLsizei)(n / 2u), (const GLint *)words);
                        else
                            mglUniform1iv(ctx, loc, (GLsizei)n, (const GLint *)words);
                    } else if (n > 4u) {
                        mglUniform1iv(ctx, loc, (GLsizei)n, (const GLint *)words);
                    } else if (n == 1u) {
                        GLint v;
                        memcpy(&v, words, sizeof(v));
                        mglUniform1i(ctx, loc, v);
                    } else if (n == 2u) {
                        mglUniform2iv(ctx, loc, 1, (const GLint *)words);
                    } else if (n == 3u) {
                        mglUniform3iv(ctx, loc, 1, (const GLint *)words);
                    } else if (n == 4u) {
                        mglUniform4iv(ctx, loc, 1, (const GLint *)words);
                    }
                    break;
                case MGL_AST_TYPE_UINT:
                    if (is_array) {
                        if (vsz == 4u && (n % 4u) == 0u)
                            mglUniform4uiv(ctx, loc, (GLsizei)(n / 4u), (const GLuint *)words);
                        else if (vsz == 3u && (n % 3u) == 0u)
                            mglUniform3uiv(ctx, loc, (GLsizei)(n / 3u), (const GLuint *)words);
                        else if (vsz == 2u && (n % 2u) == 0u)
                            mglUniform2uiv(ctx, loc, (GLsizei)(n / 2u), (const GLuint *)words);
                        else
                            mglUniform1uiv(ctx, loc, (GLsizei)n, (const GLuint *)words);
                    } else if (n > 4u) {
                        mglUniform1uiv(ctx, loc, (GLsizei)n,
                                       (const GLuint *)words);
                    } else if (n == 1u) {
                        GLuint v;
                        memcpy(&v, words, sizeof(v));
                        mglUniform1ui(ctx, loc, v);
                    } else if (n == 2u) {
                        mglUniform2uiv(ctx, loc, 1, (const GLuint *)words);
                    } else if (n == 3u) {
                        mglUniform3uiv(ctx, loc, 1, (const GLuint *)words);
                    } else if (n == 4u) {
                        mglUniform4uiv(ctx, loc, 1, (const GLuint *)words);
                    }
                    break;
                case MGL_AST_TYPE_FLOAT:
                    if (is_array) {
                        if (vsz == 4u && (n % 4u) == 0u)
                            mglUniform4fv(ctx, loc, (GLsizei)(n / 4u), (const GLfloat *)words);
                        else if (vsz == 3u && (n % 3u) == 0u)
                            mglUniform3fv(ctx, loc, (GLsizei)(n / 3u), (const GLfloat *)words);
                        else if (vsz == 2u && (n % 2u) == 0u)
                            mglUniform2fv(ctx, loc, (GLsizei)(n / 2u), (const GLfloat *)words);
                        else
                            mglUniform1fv(ctx, loc, (GLsizei)n, (const GLfloat *)words);
                    } else if (n > 4u) {
                        mglUniform1fv(ctx, loc, (GLsizei)n,
                                      (const GLfloat *)words);
                    } else if (n == 1u) {
                        GLfloat v;
                        memcpy(&v, words, sizeof(v));
                        mglUniform1f(ctx, loc, v);
                    } else if (n == 2u) {
                        mglUniform2fv(ctx, loc, 1, (const GLfloat *)words);
                    } else if (n == 3u) {
                        mglUniform3fv(ctx, loc, 1, (const GLfloat *)words);
                    } else if (n == 4u) {
                        mglUniform4fv(ctx, loc, 1, (const GLfloat *)words);
                    }
                    break;
                default:
                    break;
                }
                free(words_heap);
            }
        }
    }

    (ctx->state.program) = prev_prog;
    (ctx->state.program_name) = prev_name;
}
