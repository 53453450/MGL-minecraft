/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * Compile / frontend / layout artifact contracts (ARCHITECTURE_AUDIT R2).
 * Temporary owners hold code + reflection + layout; publish only on full
 * success so callers never bind a half-built program executable.
 */

#ifndef MGL_COMPILE_ARTIFACT_H
#define MGL_COMPILE_ARTIFACT_H

#include <stddef.h>
#include <stdint.h>

#include "mgl_shader_abi.h"
#include "mgl_types_program.h"

struct MGLTranslationUnit;
typedef struct MGLTranslationUnit MGLTranslationUnit;
#include <stdbool.h>


#ifdef __cplusplus
extern "C" {
#endif

/* --- Merged from mgl_compile_plan.h --- */
typedef struct MGLCompilePlan {
    const char *source;                 /* borrowed */
    int stage;                          /* MGL_STAGE_* */
    const char *const *attrib_names;    /* borrowed MAX_ATTRIBS array */
    const void *iface_peers;            /* borrowed MGLShaderResourceList */
    const MGLFragDataBinding *frag_data_bindings; /* borrowed FS output binds */
    uint32_t frag_data_binding_count;
    uint32_t air_flags;
    uint32_t tess_patch_vertices;
    uint32_t sparse_residency_buffer_index;
} MGLCompilePlan;

void mglCompilePlanInit(MGLCompilePlan *plan, const char *source, int stage,
                        const char *const *attrib_names);

/* Apply decisions shared by raster stages.  GS/TES execution-mode selection
 * remains an explicit input; this function only maps it to the AIR ABI flags. */
void mglCompilePlanApplyRasterVariant(
    MGLCompilePlan *plan, int gl_stage, bool has_geometry,
    bool program_separable, bool tess_eval_compute,
    bool tess_eval_render_vertex, bool clip_depth_zero_to_one,
    uint32_t clip_distance_count);


/* Immutable frontend snapshot for one shader source + stage. */
typedef struct MGLFrontendArtifact {
    const char *source;          /* borrowed; not owned */
    int stage;                   /* MGL_STAGE_* */
    uint32_t layout_version;     /* MGL_AIR_PER_VERTEX_LAYOUT_VERSION */
    char *diagnostics;           /* owned NUL-terminated message or NULL */
    uint32_t builtin_use_mask;   /* reserved for counted frontend reuse */
} MGLFrontendArtifact;

/* Shared resource / stage-record layout plan consumed by reflection,
 * AIR metadata, and buffer binding plans. */
typedef struct MGLResourceLayoutPlan {
    uint32_t layout_version;
    uint32_t per_vertex_stride;
    uint32_t layer_offset;
    uint32_t viewport_index_offset;
    uint32_t stream_offset;
    uint32_t primitive_id_offset;
    uint32_t clip_distance_offset;
    uint32_t cull_distance_offset;
    uint32_t cull_distance_count;
} MGLResourceLayoutPlan;

/* Single-stage compile product: metallib bytes + reflection lists.
 * Owned until mglCompileArtifactDestroy or successful publish into Program. */
typedef struct MGLCompileArtifact {
    MGLFrontendArtifact frontend;
    MGLResourceLayoutPlan layout;
    unsigned char *metallib_bytes; /* owned */
    size_t metallib_size;
    struct MGLTranslationUnit *tu; /* owned; stolen from FrontendSession */
    MGLShaderResourceList resources[MGL_MAX_SHADER_RESOURCES]; /* owned lists */
    MGLAIRStageInfo stage_info;
    int complete; /* non-zero only when code and reflection both succeeded */
} MGLCompileArtifact;

static inline void mglResourceLayoutPlanInitDefault(MGLResourceLayoutPlan *plan)
{
    if (!plan) {
        return;
    }
    plan->layout_version = (uint32_t)MGL_AIR_PER_VERTEX_LAYOUT_VERSION;
    plan->per_vertex_stride = (uint32_t)MGL_AIR_PER_VERTEX_STRIDE;
    plan->layer_offset = (uint32_t)MGL_AIR_PER_VERTEX_LAYER_OFFSET;
    plan->viewport_index_offset =
        (uint32_t)MGL_AIR_PER_VERTEX_VIEWPORT_INDEX_OFFSET;
    plan->stream_offset = (uint32_t)MGL_AIR_PER_VERTEX_STREAM_OFFSET;
    plan->primitive_id_offset =
        (uint32_t)MGL_AIR_PER_VERTEX_PRIMITIVE_ID_OFFSET;
    plan->clip_distance_offset =
        (uint32_t)MGL_AIR_PER_VERTEX_CLIP_DISTANCE_OFFSET;
    plan->cull_distance_offset =
        (uint32_t)MGL_AIR_PER_VERTEX_CULL_DISTANCE_OFFSET;
    plan->cull_distance_count =
        (uint32_t)MGL_AIR_PER_VERTEX_CULL_DISTANCE_COUNT;
}

void mglCompileArtifactInit(MGLCompileArtifact *art);
void mglCompileArtifactDestroy(MGLCompileArtifact *art);
MGLCompileArtifact *mglCompileArtifactCreate(void);
void mglCompileArtifactFree(MGLCompileArtifact *art);

/* Compile one GLSL stage into a temporary artifact. Returns 0 on full
 * success (complete!=0); on failure *art is cleaned and complete==0.
 * Variant flags/peers still go through CompileArtifact so link stays atomic.
 *
 * tess_patch_vertices is the per-patch control-point count the TES metallib
 * must encode (the TCS layout(vertices = N), or the GL default when there is
 * no TCS).  It is an input to codegen -- the tessellation tag Metal reads to
 * size the per-patch control-point offset -- so it has to be passed in, not
 * recovered from reflection afterwards.  0 means "unspecified" and keeps the
 * GL default of 3. */
int mglCompileArtifactFromPlan(const MGLCompilePlan *plan,
                               MGLCompileArtifact *art_out,
                               char *err_buf, size_t err_cap);
int mglCompileArtifactFromGLSLEx(const char *src, int stage,
                                 const char *const *attrib_names,
                                 uint32_t air_flags,
                                 const void *iface_peers,
                                 uint32_t tess_patch_vertices,
                                 uint32_t sparse_residency_buffer_index,
                                 MGLCompileArtifact *art_out,
                                 char *err_buf, size_t err_cap);
int mglCompileArtifactFromGLSL(const char *src, int stage,
                               const char *const *attrib_names,
                               MGLCompileArtifact *art_out,
                               char *err_buf, size_t err_cap);

/* Parse/sema only (no AIR). Used when CompileShader must succeed for a
 * multi-TU stage before link merges definitions (GLSL 4.60 §1.2.1).
 * On success *tu_out is owned; free with mglCompileTranslationUnitDestroy. */
int mglCompileArtifactParseGLSL(const char *src, int stage,
                                struct MGLTranslationUnit **tu_out,
                                char *err_buf, size_t err_cap);

void mglCompileTranslationUnitDestroy(struct MGLTranslationUnit *tu);
uint32_t mglCompileFrontendParseCount(void);
void mglCompileFrontendNoteReuse(void);

/* True when a CompileShader-cached artifact can be published at link
 * without recompiling (no variant flags, peers, or VS attrib remaps). */
int mglCompileArtifactCanReuseAtLink(const MGLCompileArtifact *art,
                                     int air_stage,
                                     uint32_t air_flags,
                                     const void *iface_peers,
                                     const char *const *attrib_names);

/* Opaque TranslationUnit queries for FE (no mgl_glsl_ast.h). */
int mglCompileTUHasNamedFunction(const struct MGLTranslationUnit *tu,
                                 const char *name);
void mglCompileTUGetComputeLocalSize(const struct MGLTranslationUnit *tu,
                                     int32_t *x, int32_t *y, int32_t *z);
int mglCompileTUBuiltinUsed(const struct MGLTranslationUnit *tu,
                            const char *name);

#ifdef __cplusplus
}
#endif

#endif /* MGL_COMPILE_ARTIFACT_H */
