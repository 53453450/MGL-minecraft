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
 * mgl_buffer_plan.c
 * MGL
 *
 * Implementation of the Buffer Binding Plan Subsystem.
 * See mgl_buffer_plan.h for the API contract and design rationale.
 */

#include "mgl_buffer_plan.h"

#include "mgl_sampler_compat.h"
#include "mgl_program_reflection.h"

#include <stdlib.h>
#include <string.h>

/* The four shader resource types whose bindings are resolved each draw
 * in mapShaderBufferResourcesToBufferMap.  Matches the mapped_types[]
 * table in that function. */
static const int kMappedSpvcTypes[4] = {
    _UNIFORM_BUFFER_RES,
    _UNIFORM_CONSTANT_RES,
    _STORAGE_BUFFER_RES,
    _ATOMIC_COUNTER_RES
};

/* ------------------------------------------------------------------ */
/* Internal: free a single stage's storage                             */
/* ------------------------------------------------------------------ */
static void mglStageBufferPlanFree(MGLStageBufferPlan *stage_plan)
{
    if (!stage_plan) {
        return;
    }
    if (stage_plan->entries) {
        for (uint32_t i = 0; i < stage_plan->entry_count; i++) {
            if (stage_plan->entries[i].struct_members) {
                free(stage_plan->entries[i].struct_members);
                stage_plan->entries[i].struct_members = NULL;
            }
        }
        free(stage_plan->entries);
        stage_plan->entries = NULL;
    }
    if (stage_plan->plain_loc_metal_slot) {
        free(stage_plan->plain_loc_metal_slot);
        stage_plan->plain_loc_metal_slot = NULL;
    }
    stage_plan->entry_count = 0;
    stage_plan->valid = GL_FALSE;
}

/* ------------------------------------------------------------------ */
/* Internal: count total resources across the 4 mapped types for a stage */
/* ------------------------------------------------------------------ */
static uint32_t mglCountStageEntries(Program *program, int stage)
{
    uint32_t total = 0;
    for (int t = 0; t < 4; t++) {
        int spvc_type = kMappedSpvcTypes[t];
        if (spvc_type < 0 || spvc_type >= MGL_MAX_SHADER_RESOURCES) {
            continue;
        }
        if (stage < 0 || stage >= _MAX_SHADER_TYPES) {
            continue;
        }
        total += program->shader_resources_list[stage][spvc_type].count;
    }
    return total;
}

/* ------------------------------------------------------------------ */
/* Internal: populate one plan entry from a MGLShaderResource              */
/* ------------------------------------------------------------------ */
static void mglBuildPlanEntry(MGLBufferPlanEntry *entry,
                             Program *program,
                             int stage,
                             int spvc_type,
                             GLuint resource_index,
                             const MGLShaderResource *resource)
{
    memset(entry, 0, sizeof(*entry));

    entry->resource_type   = (uint16_t)spvc_type;
    entry->resource_index  = (uint16_t)resource_index;
    entry->element_count   = (uint16_t)mglStageBufferResourceElementCount(spvc_type, resource);
    entry->required_size   = (uint32_t)resource->required_size;
    entry->metal_binding_base = (uint32_t)mglMetalResourceSlot(resource);
    entry->client_binding_base = (uint32_t)mglClientBufferBindingForResource(spvc_type, resource);
    entry->struct_size     = (uint32_t)resource->required_size;

    uint32_t flags = 0u;

    /* Detect plain uniform struct packing path (mirrors
     * mapShaderBufferResourcesToBufferMap lines 775-778). */
    GLboolean is_struct_packed = GL_FALSE;
    if (spvc_type == _UNIFORM_CONSTANT_RES &&
        resource->ubo_members && resource->ubo_member_count > 0 &&
        resource->required_size > 0 &&
        !mglRendererResourceLooksSamplerLike(resource, spvc_type)) {
        is_struct_packed = GL_TRUE;
        flags |= MGL_BP_FLAG_STRUCT_PACKED;
    }

    /* UBO/SSBO arrays may have a per-element bindings table
     * (ubo_array_bindings).  When present, the draw path reads it live so
     * that glUniformBlockBinding / glShaderStorageBlockBinding mutations
     * are visible without plan invalidation. */
    if (resource->ubo_array_bindings && resource->ubo_array_size > 1u) {
        flags |= MGL_BP_FLAG_UBO_ARRAY_TABLE;
    }

    entry->flags = flags;

    if (is_struct_packed) {
        entry->loc_step = mglPlainStructLocStep(resource);
        GLint base_loc = resource->uniform_location;
        if (base_loc < 0) {
            base_loc = (GLint)resource->location;
        }
        entry->base_loc = base_loc;
        entry->struct_member_count = (uint16_t)resource->ubo_member_count;

        if (resource->ubo_member_count > 0) {
            size_t alloc_sz = (size_t)resource->ubo_member_count *
                              sizeof(MGLBufferPlanStructMember);
            MGLBufferPlanStructMember *members =
                (MGLBufferPlanStructMember *)malloc(alloc_sz);
            if (members) {
                memset(members, 0, alloc_sz);

                for (GLuint m = 0; m < resource->ubo_member_count; m++) {
                    const SpirvUBOMember *src = &resource->ubo_members[m];
                    MGLBufferPlanStructMember *dst = &members[m];

                    dst->member_loc_off = (GLuint)src->location_offset;

                    GLuint member_offset = src->offset;
                    /* For array elements, member->offset is absolute across
                     * the whole array.  The draw path computes the relative
                     * offset per element; store the raw offset and let the
                     * draw path subtract elem_byte_start (matching the
                     * original logic).  For single-element resources
                     * (element_count == 1), elem_byte_start == 0, so the
                     * raw offset is the relative offset. */
                    dst->member_offset_in_elem = member_offset;

                    dst->member_size = (GLuint)src->size;
                    /* Packed default-block members live in the AIR std140
                     * blob; use the reflected ArrayStride so vec3/mat
                     * arrays land on 16-byte columns. */
                    dst->member_src_stride =
                        mglGLTypeElementByteSize(src->gl_type);
                    if (dst->member_src_stride == 0)
                        dst->member_src_stride = 4u;
                    dst->member_array_stride = dst->member_src_stride;
                    if (src->array_stride > (GLint)dst->member_array_stride)
                        dst->member_array_stride = (GLuint)src->array_stride;
                    GLuint matBytes =
                        mglPlainUniformMatrixElementBytes(src->gl_type);
                    if (matBytes) {
                        dst->member_src_stride = matBytes;
                        if (dst->member_array_stride < matBytes)
                            dst->member_array_stride = matBytes;
                    }
                    dst->member_loc = base_loc + (GLint)src->location_offset;
                    dst->is_array_member = (src->size > 1) ? GL_TRUE : GL_FALSE;
                    {
                        const char *qname = src->query_name ? src->query_name : src->name;
                        if (qname) {
                            if (strcmp(qname, "gl_DepthRange.near") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_DEPTH_RANGE;
                                dst->builtin_state_index = 0u;
                            } else if (strcmp(qname, "gl_DepthRange.far") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_DEPTH_RANGE;
                                dst->builtin_state_index = 1u;
                            } else if (strcmp(qname, "gl_DepthRange.diff") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_DEPTH_RANGE;
                                dst->builtin_state_index = 2u;
                            } else if (strcmp(qname, "gl_Point.size") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_POINT;
                                dst->builtin_state_index = 0u;
                            } else if (strcmp(qname, "gl_Point.sizeMin") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_POINT;
                                dst->builtin_state_index = 1u;
                            } else if (strcmp(qname, "gl_Point.sizeMax") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_POINT;
                                dst->builtin_state_index = 2u;
                            } else if (strcmp(qname, "gl_Point.fadeThresholdSize") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_POINT;
                                dst->builtin_state_index = 3u;
                            } else if (strcmp(qname, "gl_Point.distanceConstantAttenuation") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_POINT;
                                dst->builtin_state_index = 4u;
                            } else if (strcmp(qname, "gl_Point.distanceLinearAttenuation") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_POINT;
                                dst->builtin_state_index = 5u;
                            } else if (strcmp(qname, "gl_Point.distanceQuadraticAttenuation") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_POINT;
                                dst->builtin_state_index = 6u;
                            } else if (strcmp(qname, "gl_ClipPlane") == 0 ||
                                       strcmp(qname, "gl_ClipPlane[0]") == 0) {
                                dst->builtin_state_kind = MGL_BP_BUILTIN_CLIP_PLANE;
                                dst->builtin_state_index = 0u;
                            }
                            if (dst->builtin_state_kind != MGL_BP_BUILTIN_NONE) {
                                entry->builtin_state_mask |=
                                    (uint8_t)(1u << (dst->builtin_state_kind - 1u));
                            }
                        }
                    }
                }
                entry->struct_members = members;
            } else {
                /* Allocation failed — mark as not struct-packed so the
                 * draw path falls back to the original resource-reading
                 * code, which still works (just slower). */
                flags &= ~MGL_BP_FLAG_STRUCT_PACKED;
                entry->flags = flags;
                entry->struct_member_count = 0;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

void mglBufferBindingPlanBuild(Program *program)
{
    if (!program) {
        return;
    }

    /* Free any previously built plan. */
    mglBufferBindingPlanDestroy(program);

    MGLBufferBindingPlan *plan =
        (MGLBufferBindingPlan *)calloc(1, sizeof(MGLBufferBindingPlan));
    if (!plan) {
        return;
    }
    program->buffer_binding_plan = plan;

    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
        MGLStageBufferPlan *stage_plan = &plan->stages[stage];

        uint32_t total = mglCountStageEntries(program, stage);
        if (total == 0) {
            stage_plan->valid = GL_TRUE;
            stage_plan->entry_count = 0;
            stage_plan->entries = NULL;
            continue;
        }

        stage_plan->entries = (MGLBufferPlanEntry *)calloc(total,
                                                           sizeof(MGLBufferPlanEntry));
        if (!stage_plan->entries) {
            /* Leave this stage invalid; other stages may still succeed. */
            stage_plan->valid = GL_FALSE;
            stage_plan->entry_count = 0;
            continue;
        }

        uint32_t idx = 0;
        for (int t = 0; t < 4; t++) {
            int spvc_type = kMappedSpvcTypes[t];
            if (spvc_type < 0 || spvc_type >= MGL_MAX_SHADER_RESOURCES) {
                continue;
            }
            MGLShaderResourceList *rl = &program->shader_resources_list[stage][spvc_type];
            for (GLuint i = 0; i < rl->count; i++) {
                if (idx >= total) {
                    break;
                }
                mglBuildPlanEntry(&stage_plan->entries[idx],
                                  program, stage, spvc_type, i,
                                  &rl->list[i]);
                idx++;
            }
        }

        stage_plan->entry_count = idx;

        /* Build O(1) plain-uniform location -> Metal slot lookup table for
         * non-struct _UNIFORM_CONSTANT_RES entries. */
        bool has_plain_direct = false;
        for (uint32_t e = 0; e < idx; e++) {
            const MGLBufferPlanEntry *ent = &stage_plan->entries[e];
            if (ent->resource_type == _UNIFORM_CONSTANT_RES &&
                !(ent->flags & MGL_BP_FLAG_STRUCT_PACKED)) {
                has_plain_direct = true;
                break;
            }
        }
        if (has_plain_direct) {
            int16_t *lut = (int16_t *)malloc(
                (size_t)MAX_PLAIN_UNIFORM_LOCATIONS * sizeof(int16_t));
            if (lut) {
                for (uint32_t loc = 0; loc < MAX_PLAIN_UNIFORM_LOCATIONS; loc++) {
                    lut[loc] = -1;
                }
                MGLShaderResourceList *uc_rl =
                    &program->shader_resources_list[stage][_UNIFORM_CONSTANT_RES];
                for (uint32_t e = 0; e < idx; e++) {
                    const MGLBufferPlanEntry *ent = &stage_plan->entries[e];
                    if (ent->resource_type != _UNIFORM_CONSTANT_RES ||
                        (ent->flags & MGL_BP_FLAG_STRUCT_PACKED) ||
                        ent->resource_index >= uc_rl->count) {
                        continue;
                    }
                    const MGLShaderResource *res =
                        &uc_rl->list[ent->resource_index];
                    for (uint32_t el = 0; el < ent->element_count; el++) {
                        GLuint loc = mglBufferPlanClientBindingForElement(
                            ent, res, el);
                        if (loc < MAX_PLAIN_UNIFORM_LOCATIONS) {
                            GLuint slot =
                                mglBufferPlanMetalBindingForElement(ent, el);
                            if (slot <= 32767u) {
                                lut[loc] = (int16_t)slot;
                            }
                        }
                    }
                }
                stage_plan->plain_loc_metal_slot = lut;
            }
        }

        stage_plan->valid = GL_TRUE;
    }
}

void mglBufferBindingPlanInvalidate(Program *program)
{
    if (!program || !program->buffer_binding_plan) {
        return;
    }
    for (int s = 0; s < _MAX_SHADER_TYPES; s++) {
        program->buffer_binding_plan->stages[s].valid = GL_FALSE;
    }
}

void mglBufferBindingPlanDestroy(Program *program)
{
    if (!program || !program->buffer_binding_plan) {
        return;
    }
    for (int s = 0; s < _MAX_SHADER_TYPES; s++) {
        mglStageBufferPlanFree(&program->buffer_binding_plan->stages[s]);
    }
    free(program->buffer_binding_plan);
    program->buffer_binding_plan = NULL;
}

const MGLBufferBindingPlan *mglBufferBindingPlanEnsureBuilt(Program *program)
{
    if (!program) {
        return NULL;
    }
    if (!program->buffer_binding_plan ||
        !program->buffer_binding_plan->stages[_VERTEX_SHADER].valid) {
        mglBufferBindingPlanBuild(program);
    }
    return program->buffer_binding_plan;
}

const MGLStageBufferPlan *mglStageBufferPlan(const MGLBufferBindingPlan *plan,
                                             int stage)
{
    if (!plan || stage < 0 || stage >= _MAX_SHADER_TYPES) {
        return NULL;
    }
    return &plan->stages[stage];
}

GLuint mglBufferPlanClientBindingForElement(const MGLBufferPlanEntry *entry,
                                            const MGLShaderResource *resource,
                                            GLuint element)
{
    if (!entry) {
        return 0u;
    }

    /* For UBO/SSBO arrays with a per-element bindings table, read the
     * live value from the resource so glUniformBlockBinding /
     * glShaderStorageBlockBinding mutations are visible without plan
     * invalidation. */
    if ((entry->flags & MGL_BP_FLAG_UBO_ARRAY_TABLE) &&
        resource && resource->ubo_array_bindings &&
        element < resource->ubo_array_size) {
        return resource->ubo_array_bindings[element];
    }

    return entry->client_binding_base + element;
}
