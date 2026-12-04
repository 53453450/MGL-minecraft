/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * FrontendSession: legacy rewrite with a growing buffer, then one parse+sema.
 */

#include "mgl_frontend_session.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_glsl_parser.h"
#include "mgl_legacy_compat.h"
#include "mgl_shader_abi.h"
#include "glcorearb.h"

static GLuint mglFrontendStageToGLShaderType(int air_stage)
{
    switch (air_stage) {
    case MGL_STAGE_VERTEX:
        return GL_VERTEX_SHADER;
    case MGL_STAGE_FRAGMENT:
        return GL_FRAGMENT_SHADER;
    case MGL_STAGE_TESS_CONTROL:
        return GL_TESS_CONTROL_SHADER;
    case MGL_STAGE_TESS_EVALUATION:
        return GL_TESS_EVALUATION_SHADER;
    case MGL_STAGE_GEOMETRY:
        return GL_GEOMETRY_SHADER;
    case MGL_STAGE_COMPUTE:
        return GL_COMPUTE_SHADER;
    default:
        return 0;
    }
}

static int mglFrontendGLSLVersionOf(const char *src)
{
    if (!src)
        return 110;
    const char *v = strstr(src, "#version");
    if (!v)
        return 110;
    int ver = 0;
    char prof[32] = {0};
    if (sscanf(v + 8, "%d %31s", &ver, prof) >= 1 && ver > 0)
        return ver;
    return 110;
}

/* 0 = no rewrite (out NULL), 1 = *out owned rewritten source, -1 = fail. */
int mglFrontendRewriteLegacy(const char *src, int air_stage,
                                      char **out, char *err, size_t err_cap)
{
    if (out)
        *out = NULL;
    if (!src || !out)
        return 0;

    mgl_legacy_features_t features;
    memset(&features, 0, sizeof(features));
    mgl_legacy_detect(src, &features);
    if (!features.needs_translation)
        return 0;

    const GLuint shader_type = mglFrontendStageToGLShaderType(air_stage);
    const int version = mglFrontendGLSLVersionOf(src);
    const size_t len = strlen(src);
    size_t cap = len + 4096u;
    const size_t cap_max = (size_t)16u * 1024u * 1024u;

    for (;;) {
        char *buf = (char *)malloc(cap);
        if (!buf) {
            if (err && err_cap)
                snprintf(err, err_cap, "legacy GLSL translation: out of memory");
            return -1;
        }
        memcpy(buf, src, len + 1u);
        int ret = mgl_translate_legacy_glsl(buf, cap, shader_type, version,
                                            &features);
        if (ret == -2) {
            free(buf);
            if (cap >= cap_max) {
                if (err && err_cap)
                    snprintf(err, err_cap,
                             "legacy GLSL translation overflow (source %zu bytes)",
                             len);
                return -1;
            }
            cap *= 2u;
            if (cap > cap_max)
                cap = cap_max;
            continue;
        }
        if (ret < 0) {
            free(buf);
            if (err && err_cap)
                snprintf(err, err_cap, "legacy GLSL translation failed");
            return -1;
        }
        if (ret == 0) {
            free(buf);
            return 0;
        }
        *out = buf;
        return 1;
    }
}

void mglFrontendSessionInit(MGLFrontendSession *s)
{
    if (!s)
        return;
    memset(s, 0, sizeof(*s));
}

void mglFrontendSessionDestroy(MGLFrontendSession *s)
{
    if (!s)
        return;
    mglIRModuleDestroy(&s->mod);
    mglGLSLTranslationUnitDestroy(s->tu);
    s->tu = NULL;
    free(s->legacy_src);
    s->legacy_src = NULL;
    s->src = NULL;
    s->ready = 0;
    s->stage = 0;
}

MGLTranslationUnit *mglFrontendSessionStealTU(MGLFrontendSession *s)
{
    MGLTranslationUnit *tu;
    if (!s)
        return NULL;
    tu = s->tu;
    s->tu = NULL;
    return tu;
}

uint32_t mglFrontendIRBuiltinArrayCount(const MGLIRModule *mod,
                                        const char *name)
{
    if (!mod || !name)
        return 0u;
    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        const MGLIRSymbol *sym = mod->symbols[i];
        if (!sym || !sym->name || sym->is_function)
            continue;
        if (strcmp(sym->name, name) != 0)
            continue;
        if (sym->type && sym->type->kind == MGLIR_TYPE_ARRAY)
            return sym->type->array_size > 0u ? sym->type->array_size : 8u;
        return 8u;
    }
    return 0u;
}

enum {
    MGL_BI_GL_POINT_SIZE = 0,
    MGL_BI_GL_PRIMITIVE_ID,
    MGL_BI_GL_CLIP_DISTANCE,
    MGL_BI_GL_CULL_DISTANCE,
    MGL_BI_GL_LAYER,
    MGL_BI_GL_VIEWPORT_INDEX,
    MGL_BI_GL_VERTEX_ID,
    MGL_BI_GL_VERTEX_INDEX,
    MGL_BI_GL_BASE_VERTEX,
    MGL_BI_GL_BASE_VERTEX_ARB,
    MGL_BI_GL_BASE_INSTANCE,
    MGL_BI_GL_BASE_INSTANCE_ARB,
    MGL_BI_GL_DRAW_ID,
    MGL_BI_GL_DRAW_ID_ARB,
    MGL_BI_GL_FRAG_COORD,
    MGL_BI_GL_FRONT_FACING,
    MGL_BI_GL_POINT_COORD,
    MGL_BI_GL_FRAG_DEPTH,
    MGL_BI_GL_NUM_SAMPLES,
    MGL_BI_GL_SAMPLE_ID,
    MGL_BI_GL_SAMPLE_POSITION,
    MGL_BI_GL_SAMPLE_MASK,
    MGL_BI_GL_SAMPLE_MASK_IN,
    MGL_BI_GL_WORK_GROUP_ID,
    MGL_BI_GL_NUM_WORK_GROUPS,
    MGL_BI_GL_LOCAL_INVOCATION_ID,
    MGL_BI_GL_LOCAL_INVOCATION_INDEX,
    MGL_BI_GL_TESS_LEVEL_OUTER,
    MGL_BI_GL_TESS_LEVEL_INNER,
    MGL_BI_INTERPOLATE_AT_SAMPLE,
    MGL_BI_INTERPOLATE_AT_OFFSET,
    MGL_BI_DFDY,
    MGL_BI_DFDY_FINE,
    MGL_BI_DFDY_COARSE,
    MGL_BI_SPARSE_TEXTURE_ARB,
    MGL_BI_SPARSE_TEXTURE_LOD_ARB,
    MGL_BI_SPARSE_TEXTURE_OFFSET_ARB,
    MGL_BI_SPARSE_TEXTURE_LOD_OFFSET_ARB,
    MGL_BI_SPARSE_TEXTURE_GRAD_ARB,
    MGL_BI_SPARSE_TEXTURE_GRAD_OFFSET_ARB,
    MGL_BI_SPARSE_TEXTURE_GATHER_ARB,
    MGL_BI_SPARSE_TEXTURE_GATHER_OFFSET_ARB,
    MGL_BI_SPARSE_TEXTURE_GATHER_OFFSETS_ARB,
    MGL_BI_SPARSE_TEXEL_FETCH_ARB,
    MGL_BI_SPARSE_TEXEL_FETCH_OFFSET_ARB,
    MGL_BI_SPARSE_IMAGE_LOAD_ARB,
    MGL_BI_SPARSE_TEXTURE_CLAMP_ARB,
    MGL_BI_SPARSE_TEXTURE_OFFSET_CLAMP_ARB,
    MGL_BI_SPARSE_TEXTURE_GRAD_CLAMP_ARB,
    MGL_BI_SPARSE_TEXTURE_GRAD_OFFSET_CLAMP_ARB,
    MGL_BI_TEXTURE_CLAMP_ARB,
    MGL_BI_TEXTURE_OFFSET_CLAMP_ARB,
    MGL_BI_TEXTURE_GRAD_CLAMP_ARB,
    MGL_BI_TEXTURE_GRAD_OFFSET_CLAMP_ARB,
    MGL_BI_IMAGE_LOAD,
    MGL_BI_IMAGE_STORE,
    MGL_BI_IMAGE_ATOMIC_ADD,
    MGL_BI_IMAGE_ATOMIC_MIN,
    MGL_BI_IMAGE_ATOMIC_MAX,
    MGL_BI_IMAGE_ATOMIC_AND,
    MGL_BI_IMAGE_ATOMIC_OR,
    MGL_BI_IMAGE_ATOMIC_XOR,
    MGL_BI_IMAGE_ATOMIC_EXCHANGE,
    MGL_BI_IMAGE_ATOMIC_COMP_SWAP,
    MGL_BI_IMAGE_ATOMIC_INC_WRAP,
    MGL_BI_IMAGE_ATOMIC_DEC_WRAP,
    MGL_BI_TEXTURE_SAMPLES,
    MGL_BI_IMAGE_SAMPLES,
    MGL_BI_COUNT
};

static int mglFrontendTrackedBuiltinIndex(const char *name)
{
    if (!name)
        return -1;
    switch (name[0]) {
    case 'g':
        if (name[1] != 'l' || name[2] != '_')
            return -1;
        {
            const char *s = name + 3;
            if (strcmp(s, "PointSize") == 0) return MGL_BI_GL_POINT_SIZE;
            if (strcmp(s, "PrimitiveID") == 0) return MGL_BI_GL_PRIMITIVE_ID;
            if (strcmp(s, "ClipDistance") == 0) return MGL_BI_GL_CLIP_DISTANCE;
            if (strcmp(s, "CullDistance") == 0) return MGL_BI_GL_CULL_DISTANCE;
            if (strcmp(s, "Layer") == 0) return MGL_BI_GL_LAYER;
            if (strcmp(s, "ViewportIndex") == 0) return MGL_BI_GL_VIEWPORT_INDEX;
            if (strcmp(s, "VertexID") == 0) return MGL_BI_GL_VERTEX_ID;
            if (strcmp(s, "VertexIndex") == 0) return MGL_BI_GL_VERTEX_INDEX;
            if (strcmp(s, "BaseVertex") == 0) return MGL_BI_GL_BASE_VERTEX;
            if (strcmp(s, "BaseVertexARB") == 0) return MGL_BI_GL_BASE_VERTEX_ARB;
            if (strcmp(s, "BaseInstance") == 0) return MGL_BI_GL_BASE_INSTANCE;
            if (strcmp(s, "BaseInstanceARB") == 0) return MGL_BI_GL_BASE_INSTANCE_ARB;
            if (strcmp(s, "DrawID") == 0) return MGL_BI_GL_DRAW_ID;
            if (strcmp(s, "DrawIDARB") == 0) return MGL_BI_GL_DRAW_ID_ARB;
            if (strcmp(s, "FragCoord") == 0) return MGL_BI_GL_FRAG_COORD;
            if (strcmp(s, "FrontFacing") == 0) return MGL_BI_GL_FRONT_FACING;
            if (strcmp(s, "PointCoord") == 0) return MGL_BI_GL_POINT_COORD;
            if (strcmp(s, "FragDepth") == 0) return MGL_BI_GL_FRAG_DEPTH;
            if (strcmp(s, "NumSamples") == 0) return MGL_BI_GL_NUM_SAMPLES;
            if (strcmp(s, "SampleID") == 0) return MGL_BI_GL_SAMPLE_ID;
            if (strcmp(s, "SamplePosition") == 0) return MGL_BI_GL_SAMPLE_POSITION;
            if (strcmp(s, "SampleMask") == 0) return MGL_BI_GL_SAMPLE_MASK;
            if (strcmp(s, "SampleMaskIn") == 0) return MGL_BI_GL_SAMPLE_MASK_IN;
            if (strcmp(s, "WorkGroupID") == 0) return MGL_BI_GL_WORK_GROUP_ID;
            if (strcmp(s, "NumWorkGroups") == 0) return MGL_BI_GL_NUM_WORK_GROUPS;
            if (strcmp(s, "LocalInvocationID") == 0) return MGL_BI_GL_LOCAL_INVOCATION_ID;
            if (strcmp(s, "LocalInvocationIndex") == 0) return MGL_BI_GL_LOCAL_INVOCATION_INDEX;
            if (strcmp(s, "TessLevelOuter") == 0) return MGL_BI_GL_TESS_LEVEL_OUTER;
            if (strcmp(s, "TessLevelInner") == 0) return MGL_BI_GL_TESS_LEVEL_INNER;
        }
        return -1;
    case 'd':
        if (name[1] != 'F' || name[2] != 'd' || name[3] != 'y')
            return -1;
        if (name[4] == '\0') return MGL_BI_DFDY;
        if (strcmp(name + 4, "Fine") == 0) return MGL_BI_DFDY_FINE;
        if (strcmp(name + 4, "Coarse") == 0) return MGL_BI_DFDY_COARSE;
        return -1;
    case 'i':
        if (strncmp(name, "image", 5) == 0) {
            const char *s = name + 5;
            if (strcmp(s, "Load") == 0) return MGL_BI_IMAGE_LOAD;
            if (strcmp(s, "Store") == 0) return MGL_BI_IMAGE_STORE;
            if (strcmp(s, "Samples") == 0) return MGL_BI_IMAGE_SAMPLES;
            if (strncmp(s, "Atomic", 6) == 0) {
                const char *a = s + 6;
                if (strcmp(a, "Add") == 0) return MGL_BI_IMAGE_ATOMIC_ADD;
                if (strcmp(a, "Min") == 0) return MGL_BI_IMAGE_ATOMIC_MIN;
                if (strcmp(a, "Max") == 0) return MGL_BI_IMAGE_ATOMIC_MAX;
                if (strcmp(a, "And") == 0) return MGL_BI_IMAGE_ATOMIC_AND;
                if (strcmp(a, "Or") == 0) return MGL_BI_IMAGE_ATOMIC_OR;
                if (strcmp(a, "Xor") == 0) return MGL_BI_IMAGE_ATOMIC_XOR;
                if (strcmp(a, "Exchange") == 0) return MGL_BI_IMAGE_ATOMIC_EXCHANGE;
                if (strcmp(a, "CompSwap") == 0) return MGL_BI_IMAGE_ATOMIC_COMP_SWAP;
                if (strcmp(a, "IncWrap") == 0) return MGL_BI_IMAGE_ATOMIC_INC_WRAP;
                if (strcmp(a, "DecWrap") == 0) return MGL_BI_IMAGE_ATOMIC_DEC_WRAP;
            }
            return -1;
        }
        if (strcmp(name, "interpolateAtSample") == 0) return MGL_BI_INTERPOLATE_AT_SAMPLE;
        if (strcmp(name, "interpolateAtOffset") == 0) return MGL_BI_INTERPOLATE_AT_OFFSET;
        return -1;
    case 's':
        if (strncmp(name, "sparse", 6) != 0)
            return -1;
        {
            const char *s = name + 6;
            if (strcmp(s, "TextureARB") == 0) return MGL_BI_SPARSE_TEXTURE_ARB;
            if (strcmp(s, "TextureLodARB") == 0) return MGL_BI_SPARSE_TEXTURE_LOD_ARB;
            if (strcmp(s, "TextureOffsetARB") == 0) return MGL_BI_SPARSE_TEXTURE_OFFSET_ARB;
            if (strcmp(s, "TextureLodOffsetARB") == 0) return MGL_BI_SPARSE_TEXTURE_LOD_OFFSET_ARB;
            if (strcmp(s, "TextureGradARB") == 0) return MGL_BI_SPARSE_TEXTURE_GRAD_ARB;
            if (strcmp(s, "TextureGradOffsetARB") == 0) return MGL_BI_SPARSE_TEXTURE_GRAD_OFFSET_ARB;
            if (strcmp(s, "TextureGatherARB") == 0) return MGL_BI_SPARSE_TEXTURE_GATHER_ARB;
            if (strcmp(s, "TextureGatherOffsetARB") == 0) return MGL_BI_SPARSE_TEXTURE_GATHER_OFFSET_ARB;
            if (strcmp(s, "TextureGatherOffsetsARB") == 0) return MGL_BI_SPARSE_TEXTURE_GATHER_OFFSETS_ARB;
            if (strcmp(s, "TexelFetchARB") == 0) return MGL_BI_SPARSE_TEXEL_FETCH_ARB;
            if (strcmp(s, "TexelFetchOffsetARB") == 0) return MGL_BI_SPARSE_TEXEL_FETCH_OFFSET_ARB;
            if (strcmp(s, "ImageLoadARB") == 0) return MGL_BI_SPARSE_IMAGE_LOAD_ARB;
            if (strcmp(s, "TextureClampARB") == 0) return MGL_BI_SPARSE_TEXTURE_CLAMP_ARB;
            if (strcmp(s, "TextureOffsetClampARB") == 0) return MGL_BI_SPARSE_TEXTURE_OFFSET_CLAMP_ARB;
            if (strcmp(s, "TextureGradClampARB") == 0) return MGL_BI_SPARSE_TEXTURE_GRAD_CLAMP_ARB;
            if (strcmp(s, "TextureGradOffsetClampARB") == 0) return MGL_BI_SPARSE_TEXTURE_GRAD_OFFSET_CLAMP_ARB;
        }
        return -1;
    case 't':
        if (strncmp(name, "texture", 7) != 0)
            return -1;
        {
            const char *s = name + 7;
            if (strcmp(s, "Samples") == 0) return MGL_BI_TEXTURE_SAMPLES;
            if (strcmp(s, "ClampARB") == 0) return MGL_BI_TEXTURE_CLAMP_ARB;
            if (strcmp(s, "OffsetClampARB") == 0) return MGL_BI_TEXTURE_OFFSET_CLAMP_ARB;
            if (strcmp(s, "GradClampARB") == 0) return MGL_BI_TEXTURE_GRAD_CLAMP_ARB;
            if (strcmp(s, "GradOffsetClampARB") == 0) return MGL_BI_TEXTURE_GRAD_OFFSET_CLAMP_ARB;
        }
        return -1;
    default:
        return -1;
    }
}

static void mglFrontendRecordTrackedBuiltin(MGLTranslationUnit *tu,
                                            const char *name,
                                            uint32_t array_need)
{
    int idx = mglFrontendTrackedBuiltinIndex(name);
    if (idx < 0)
        return;
    tu->builtin_scan_mask[idx >> 6] |= (1ull << (idx & 63));
    if (array_need > 0u) {
        if (idx == MGL_BI_GL_CLIP_DISTANCE && array_need > tu->builtin_clip_dist_max)
            tu->builtin_clip_dist_max = array_need;
        else if (idx == MGL_BI_GL_CULL_DISTANCE && array_need > tu->builtin_cull_dist_max)
            tu->builtin_cull_dist_max = array_need;
        else if (idx == MGL_BI_GL_TESS_LEVEL_OUTER && array_need > tu->builtin_tess_outer_max)
            tu->builtin_tess_outer_max = array_need;
        else if (idx == MGL_BI_GL_TESS_LEVEL_INNER && array_need > tu->builtin_tess_inner_max)
            tu->builtin_tess_inner_max = array_need;
    }
}

static void mglFrontendScanExpr(MGLTranslationUnit *tu, const MGLExpr *e);
static void mglFrontendScanStmt(MGLTranslationUnit *tu, const MGLStmt *st);

static void mglFrontendScanDecl(MGLTranslationUnit *tu, const MGLDecl *d,
                                int top_level)
{
    for (; d; d = d->next_declarator) {
        if (top_level && (d->qualifiers & MGL_AST_Q_SAMPLE))
            tu->builtin_has_sample_qual = 1u;
        if (d->name) {
            uint32_t dim = (d->array_count > 0u && d->array_dims)
                ? d->array_dims[0] : 0u;
            mglFrontendRecordTrackedBuiltin(tu, d->name, dim);
        }
        if (d->init)
            mglFrontendScanExpr(tu, d->init);
        if (d->body)
            mglFrontendScanStmt(tu, d->body);
        for (uint32_t i = 0; i < d->struct_member_count; i++)
            mglFrontendScanDecl(tu, d->struct_members[i], top_level);
        for (uint32_t i = 0; i < d->param_count; i++)
            mglFrontendScanDecl(tu, d->params[i], top_level);
    }
}

static void mglFrontendScanExpr(MGLTranslationUnit *tu, const MGLExpr *e)
{
    if (!e)
        return;
    switch (e->kind) {
    case MGL_EXPR_VAR_REF:
        if (e->u.var_ref.name)
            mglFrontendRecordTrackedBuiltin(tu, e->u.var_ref.name, 0u);
        break;
    case MGL_EXPR_MEMBER:
        mglFrontendScanExpr(tu, e->u.member.object);
        if (e->u.member.field)
            mglFrontendRecordTrackedBuiltin(tu, e->u.member.field, 0u);
        break;
    case MGL_EXPR_INDEX:
        if (e->u.index.object &&
            e->u.index.index &&
            e->u.index.index->kind == MGL_EXPR_LITERAL) {
            const uint32_t need =
                (uint32_t)e->u.index.index->u.literal.value + 1u;
            if (e->u.index.object->kind == MGL_EXPR_VAR_REF &&
                e->u.index.object->u.var_ref.name) {
                mglFrontendRecordTrackedBuiltin(
                    tu, e->u.index.object->u.var_ref.name, need);
            } else if (e->u.index.object->kind == MGL_EXPR_MEMBER &&
                       e->u.index.object->u.member.field) {
                mglFrontendRecordTrackedBuiltin(
                    tu, e->u.index.object->u.member.field, need);
            }
        }
        mglFrontendScanExpr(tu, e->u.index.object);
        mglFrontendScanExpr(tu, e->u.index.index);
        break;
    case MGL_EXPR_CALL:
        if (e->u.call.name)
            mglFrontendRecordTrackedBuiltin(tu, e->u.call.name, 0u);
        for (uint32_t i = 0; i < e->u.call.arg_count; i++)
            mglFrontendScanExpr(tu, e->u.call.args[i]);
        mglFrontendScanExpr(tu, e->u.call.subroutine_index_expr);
        for (uint32_t i = 0; i < 8u; ++i)
            mglFrontendScanExpr(tu, e->u.call.subroutine_index_exprs[i]);
        break;
    case MGL_EXPR_UNARY:
        mglFrontendScanExpr(tu, e->u.unary.operand);
        break;
    case MGL_EXPR_BINARY:
        mglFrontendScanExpr(tu, e->u.binary.lhs);
        mglFrontendScanExpr(tu, e->u.binary.rhs);
        break;
    case MGL_EXPR_ASSIGN:
        mglFrontendScanExpr(tu, e->u.assign.lhs);
        mglFrontendScanExpr(tu, e->u.assign.rhs);
        break;
    case MGL_EXPR_TERNARY:
        mglFrontendScanExpr(tu, e->u.ternary.cond);
        mglFrontendScanExpr(tu, e->u.ternary.then);
        mglFrontendScanExpr(tu, e->u.ternary.else_);
        break;
    case MGL_EXPR_INIT_LIST:
        for (uint32_t i = 0; i < e->u.init_list.arg_count; i++)
            mglFrontendScanExpr(tu, e->u.init_list.args[i]);
        break;
    default:
        break;
    }
}

static void mglFrontendScanStmt(MGLTranslationUnit *tu, const MGLStmt *st)
{
    if (!st)
        return;
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++)
            mglFrontendScanStmt(tu, st->u.compound.stmts[i]);
        break;
    case MGL_STMT_EXPR:
        mglFrontendScanExpr(tu, st->u.expr.expr);
        break;
    case MGL_STMT_DECL:
        mglFrontendScanDecl(tu, st->u.decl.decl, 0);
        break;
    case MGL_STMT_IF:
        mglFrontendScanExpr(tu, st->u.ifs.cond);
        mglFrontendScanStmt(tu, st->u.ifs.then);
        mglFrontendScanStmt(tu, st->u.ifs.else_);
        break;
    case MGL_STMT_FOR:
        mglFrontendScanStmt(tu, st->u.loop.init);
        mglFrontendScanExpr(tu, st->u.loop.cond);
        mglFrontendScanExpr(tu, st->u.loop.incr);
        mglFrontendScanStmt(tu, st->u.loop.body);
        break;
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        mglFrontendScanExpr(tu, st->u.whilex.cond);
        mglFrontendScanStmt(tu, st->u.whilex.body);
        break;
    case MGL_STMT_SWITCH:
        mglFrontendScanExpr(tu, st->u.switchx.cond);
        mglFrontendScanStmt(tu, st->u.switchx.body);
        break;
    case MGL_STMT_CASE:
        mglFrontendScanExpr(tu, st->u.casex.value);
        break;
    case MGL_STMT_RETURN:
        mglFrontendScanExpr(tu, st->u.ret.value);
        break;
    default:
        break;
    }
}

static void mglFrontendEnsureBuiltinScan(MGLTranslationUnit *tu)
{
    if (!tu || tu->builtin_scan_valid)
        return;
    tu->builtin_scan_mask[0] = 0ull;
    tu->builtin_scan_mask[1] = 0ull;
    tu->builtin_clip_dist_max = 0u;
    tu->builtin_cull_dist_max = 0u;
    tu->builtin_tess_outer_max = 0u;
    tu->builtin_tess_inner_max = 0u;
    tu->builtin_has_sample_qual = 0u;
    for (uint32_t i = 0; i < tu->decl_count; i++)
        mglFrontendScanDecl(tu, tu->decls[i], 1);
    tu->builtin_scan_valid = 1u;
}

static void mglFrontendNoteBuiltinUse(const MGLExpr *e, const char *name,
                                      int *used, uint32_t *max_need);

static void mglFrontendNoteBuiltinStmt(const MGLStmt *st, const char *name,
                                       int *used, uint32_t *max_need);

static void mglFrontendNoteBuiltinDecl(const MGLDecl *d, const char *name,
                                       int *used, uint32_t *max_need)
{
    for (; d; d = d->next_declarator) {
        if (d->name && strcmp(d->name, name) == 0) {
            *used = 1;
            if (d->array_count > 0u && d->array_dims && d->array_dims[0] > *max_need)
                *max_need = d->array_dims[0];
        }
        if (d->init)
            mglFrontendNoteBuiltinUse(d->init, name, used, max_need);
        if (d->body)
            mglFrontendNoteBuiltinStmt(d->body, name, used, max_need);
        for (uint32_t i = 0; i < d->struct_member_count; i++)
            mglFrontendNoteBuiltinDecl(d->struct_members[i], name, used,
                                       max_need);
        for (uint32_t i = 0; i < d->param_count; i++)
            mglFrontendNoteBuiltinDecl(d->params[i], name, used, max_need);
    }
}

static void mglFrontendNoteBuiltinUse(const MGLExpr *e, const char *name,
                                      int *used, uint32_t *max_need)
{
    if (!e)
        return;
    switch (e->kind) {
    case MGL_EXPR_VAR_REF:
        if (e->u.var_ref.name && strcmp(e->u.var_ref.name, name) == 0)
            *used = 1;
        break;
    case MGL_EXPR_MEMBER:
        mglFrontendNoteBuiltinUse(e->u.member.object, name, used, max_need);
        if (e->u.member.field && strcmp(e->u.member.field, name) == 0)
            *used = 1;
        break;
    case MGL_EXPR_INDEX:
        if (e->u.index.object &&
            e->u.index.object->kind == MGL_EXPR_VAR_REF &&
            e->u.index.object->u.var_ref.name &&
            strcmp(e->u.index.object->u.var_ref.name, name) == 0) {
            *used = 1;
            if (e->u.index.index &&
                e->u.index.index->kind == MGL_EXPR_LITERAL) {
                uint32_t need =
                    (uint32_t)e->u.index.index->u.literal.value + 1u;
                if (need > *max_need)
                    *max_need = need;
            }
        } else if (e->u.index.object &&
                   e->u.index.object->kind == MGL_EXPR_MEMBER &&
                   e->u.index.object->u.member.field &&
                   strcmp(e->u.index.object->u.member.field, name) == 0) {
            *used = 1;
            if (e->u.index.index &&
                e->u.index.index->kind == MGL_EXPR_LITERAL) {
                uint32_t need =
                    (uint32_t)e->u.index.index->u.literal.value + 1u;
                if (need > *max_need)
                    *max_need = need;
            }
        }
        mglFrontendNoteBuiltinUse(e->u.index.object, name, used, max_need);
        mglFrontendNoteBuiltinUse(e->u.index.index, name, used, max_need);
        break;
    case MGL_EXPR_CALL:
        /* Builtin *functions* (interpolateAtSample / interpolateAtOffset) are
         * called, not declared, so the callee name is the usage signal. */
        if (e->u.call.name && strcmp(e->u.call.name, name) == 0) {
            *used = 1;
            if (*max_need == 0u)
                *max_need = 1u;
        }
        for (uint32_t i = 0; i < e->u.call.arg_count; i++)
            mglFrontendNoteBuiltinUse(e->u.call.args[i], name, used, max_need);
        /* An arrayed subroutine uniform indexed with a run-time expression
         * (e.g. Compute[gl_WorkGroupID.x]()) hides the builtin in the
         * subscript, which is not an argument. */
        mglFrontendNoteBuiltinUse(e->u.call.subroutine_index_expr, name, used,
                                  max_need);
        for (uint32_t i = 0; i < 8u; ++i)
            mglFrontendNoteBuiltinUse(e->u.call.subroutine_index_exprs[i],
                                      name, used, max_need);
        break;
    case MGL_EXPR_UNARY:
        mglFrontendNoteBuiltinUse(e->u.unary.operand, name, used, max_need);
        break;
    case MGL_EXPR_BINARY:
        mglFrontendNoteBuiltinUse(e->u.binary.lhs, name, used, max_need);
        mglFrontendNoteBuiltinUse(e->u.binary.rhs, name, used, max_need);
        break;
    case MGL_EXPR_ASSIGN:
        mglFrontendNoteBuiltinUse(e->u.assign.lhs, name, used, max_need);
        mglFrontendNoteBuiltinUse(e->u.assign.rhs, name, used, max_need);
        break;
    case MGL_EXPR_TERNARY:
        mglFrontendNoteBuiltinUse(e->u.ternary.cond, name, used, max_need);
        mglFrontendNoteBuiltinUse(e->u.ternary.then, name, used, max_need);
        mglFrontendNoteBuiltinUse(e->u.ternary.else_, name, used, max_need);
        break;
    case MGL_EXPR_INIT_LIST:
        for (uint32_t i = 0; i < e->u.init_list.arg_count; i++)
            mglFrontendNoteBuiltinUse(e->u.init_list.args[i], name, used,
                                      max_need);
        break;
    default:
        break;
    }
}

static void mglFrontendNoteBuiltinStmt(const MGLStmt *st, const char *name,
                                       int *used, uint32_t *max_need)
{
    if (!st)
        return;
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++)
            mglFrontendNoteBuiltinStmt(st->u.compound.stmts[i], name, used,
                                       max_need);
        break;
    case MGL_STMT_EXPR:
        mglFrontendNoteBuiltinUse(st->u.expr.expr, name, used, max_need);
        break;
    case MGL_STMT_DECL:
        mglFrontendNoteBuiltinDecl(st->u.decl.decl, name, used, max_need);
        break;
    case MGL_STMT_IF:
        mglFrontendNoteBuiltinUse(st->u.ifs.cond, name, used, max_need);
        mglFrontendNoteBuiltinStmt(st->u.ifs.then, name, used, max_need);
        mglFrontendNoteBuiltinStmt(st->u.ifs.else_, name, used, max_need);
        break;
    case MGL_STMT_FOR:
        mglFrontendNoteBuiltinStmt(st->u.loop.init, name, used, max_need);
        mglFrontendNoteBuiltinUse(st->u.loop.cond, name, used, max_need);
        mglFrontendNoteBuiltinUse(st->u.loop.incr, name, used, max_need);
        mglFrontendNoteBuiltinStmt(st->u.loop.body, name, used, max_need);
        break;
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        mglFrontendNoteBuiltinUse(st->u.whilex.cond, name, used, max_need);
        mglFrontendNoteBuiltinStmt(st->u.whilex.body, name, used, max_need);
        break;
    case MGL_STMT_SWITCH:
        mglFrontendNoteBuiltinUse(st->u.switchx.cond, name, used, max_need);
        mglFrontendNoteBuiltinStmt(st->u.switchx.body, name, used, max_need);
        break;
    case MGL_STMT_CASE:
        mglFrontendNoteBuiltinUse(st->u.casex.value, name, used, max_need);
        break;
    case MGL_STMT_RETURN:
        mglFrontendNoteBuiltinUse(st->u.ret.value, name, used, max_need);
        break;
    default:
        break;
    }
}

uint32_t mglFrontendBuiltinArrayCount(const MGLIRModule *mod,
                                      const MGLTranslationUnit *tu,
                                      const char *name)
{
    uint32_t ir = mglFrontendIRBuiltinArrayCount(mod, name);
    if (ir > 0u)
        return ir;
    if (!tu || !name)
        return 0u;
    int idx = mglFrontendTrackedBuiltinIndex(name);
    if (idx >= 0) {
        if (!tu->builtin_scan_valid)
            mglFrontendEnsureBuiltinScan((MGLTranslationUnit *)tu);
        if ((tu->builtin_scan_mask[idx >> 6] & (1ull << (idx & 63))) == 0ull)
            return 0u;
        uint32_t need = 0u;
        if (idx == MGL_BI_GL_CLIP_DISTANCE)
            need = tu->builtin_clip_dist_max;
        else if (idx == MGL_BI_GL_CULL_DISTANCE)
            need = tu->builtin_cull_dist_max;
        else if (idx == MGL_BI_GL_TESS_LEVEL_OUTER)
            need = tu->builtin_tess_outer_max;
        else if (idx == MGL_BI_GL_TESS_LEVEL_INNER)
            need = tu->builtin_tess_inner_max;
        else
            return 1u;
        return need > 0u ? need : 8u;
    }
    int used = 0;
    uint32_t need = 0u;
    for (uint32_t i = 0; i < tu->decl_count; i++)
        mglFrontendNoteBuiltinDecl(tu->decls[i], name, &used, &need);
    if (!used)
        return 0u;
    return need > 0u ? need : 8u;
}

int mglFrontendStageUsesSampleInterpolation(const MGLIRModule *mod,
                                            const MGLTranslationUnit *tu)
{
    if (mod) {
        for (uint32_t i = 0; i < mod->symbol_count; i++) {
            const MGLIRSymbol *sym = mod->symbols[i];
            if (sym && !sym->is_function &&
                (sym->qualifiers & MGL_AST_Q_SAMPLE))
                return 1;
        }
    }
    if (!tu)
        return 0;
    if (!tu->builtin_scan_valid)
        mglFrontendEnsureBuiltinScan((MGLTranslationUnit *)tu);
    return tu->builtin_has_sample_qual ? 1 : 0;
}

/* ---- Reference query over a stage's declaration bodies ---- */
/* Answers "does this stage's code reference <name> / <instance>.<member>?"
 * from the parsed TU instead of scanning the GLSL text.  Declarations never
 * count (the queries ask whether the stage USES the resource) and every
 * function body is walked, so a helper called from the entry point counts.
 * The retired source-text scan had to cut the source at the first "void main"
 * (a helper defined above main was invisible) and had to special-case comments
 * and string literals, which could fake a reference; it also matched only the
 * LEAF of a member name ("d[0]"), so an unrelated object with a member of the
 * same name counted as a use.
 *
 * Both sides are compared component-wise:
 *
 *   component := name ( '[' index ']' )*      index := literal | '?'
 *
 * The AST flattens to components (VAR_REF/MEMBER add a name, INDEX appends an
 * index to the last component) and a reflected query name ("colors[0]",
 * "a[0].b[0].d[0]") parses to the same shape.  A query matches an access when
 * its components appear as an aligned contiguous run, so the access may select
 * deeper (query "colors[0]" vs access "colors[0].rgb"), the query may omit the
 * trailing index (query "colors" vs access "colors[0]"), a dynamic index ('?',
 * from a non-literal subscript) is a wildcard, while two literal indices must
 * agree - "colors[1]" never matches an access to colors[0]. */

#define MGL_FRONTEND_REF_MAX_COMPONENTS 16u
#define MGL_FRONTEND_REF_MAX_INDICES 8u
#define MGL_FRONTEND_REF_NAME_CAP 64u

typedef struct MGLFrontendRefComponent {
    char name[MGL_FRONTEND_REF_NAME_CAP];
    uint32_t index_count;
    long long indices[MGL_FRONTEND_REF_MAX_INDICES]; /* -1 == '?' (dynamic) */
} MGLFrontendRefComponent;

typedef struct MGLFrontendRefPath {
    uint32_t count;
    MGLFrontendRefComponent comps[MGL_FRONTEND_REF_MAX_COMPONENTS];
} MGLFrontendRefPath;

typedef struct MGLFrontendRefQuery {
    const MGLFrontendRefPath *path; /* components to look for, in order */
    int hit;
} MGLFrontendRefQuery;

/* Parse a dotted, subscripted name into path components.  With `append` the
 * parsed components extend what `out` already holds (building "<instance>.<member>");
 * on any malformed input `out` is left with the component count it had. */
static int mglFrontendRefParseInto(const char *s, MGLFrontendRefPath *out,
                                   int append)
{
    const uint32_t base = append ? out->count : 0u;
    uint32_t count = base;
    if (!s || !s[0])
        return 0;
    for (;;) {
        const char *start = s;
        while (*s && *s != '.' && *s != '[')
            s++;
        const size_t n = (size_t)(s - start);
        if (n == 0u || n + 1u > MGL_FRONTEND_REF_NAME_CAP ||
            count == MGL_FRONTEND_REF_MAX_COMPONENTS)
            goto fail;
        MGLFrontendRefComponent *c = &out->comps[count++];
        memcpy(c->name, start, n);
        c->name[n] = '\0';
        c->index_count = 0u;
        while (*s == '[') {
            s++;
            long long v = -1;
            if (*s == '?') {
                s++;
            } else {
                int neg = 0;
                if (*s == '-') {
                    neg = 1;
                    s++;
                }
                if (*s < '0' || *s > '9')
                    goto fail;
                long long acc = 0;
                while (*s >= '0' && *s <= '9')
                    acc = acc * 10 + (*s++ - '0');
                v = neg ? -acc : acc;
            }
            if (*s != ']' || c->index_count == MGL_FRONTEND_REF_MAX_INDICES)
                goto fail;
            s++;
            c->indices[c->index_count++] = v;
        }
        if (*s == '.') {
            s++;
            continue;
        }
        if (*s == '\0') {
            out->count = count;
            return 1;
        }
        goto fail;
    }
fail:
    out->count = base;
    return 0;
}

static int mglFrontendRefAppendIndex(MGLFrontendRefPath *out, long long v)
{
    if (!out || out->count == 0u)
        return 0;
    MGLFrontendRefComponent *c = &out->comps[out->count - 1u];
    if (c->index_count == MGL_FRONTEND_REF_MAX_INDICES)
        return 0;
    c->indices[c->index_count++] = v;
    return 1;
}

/* Inverse of sema's ast_flat_index: int(row)*N + int(k) becomes the
 * original row subscripts followed by k. */
static int mglFrontendRefUnpackIndexExpr(const MGLExpr *e,
                                         MGLFrontendRefPath *out)
{
    if (!e)
        return 0;
    if (e->kind == MGL_EXPR_CALL && e->u.call.name &&
        (strcmp(e->u.call.name, "int") == 0 ||
         strcmp(e->u.call.name, "uint") == 0) &&
        e->u.call.arg_count == 1u)
        return mglFrontendRefUnpackIndexExpr(e->u.call.args[0], out);
    if (e->kind == MGL_EXPR_BINARY && e->u.binary.op == MGL_OP_ADD) {
        const MGLExpr *lhs = e->u.binary.lhs;
        const MGLExpr *rhs = e->u.binary.rhs;
        if (lhs && lhs->kind == MGL_EXPR_BINARY &&
            lhs->u.binary.op == MGL_OP_MUL && lhs->u.binary.rhs &&
            lhs->u.binary.rhs->kind == MGL_EXPR_LITERAL)
            return mglFrontendRefUnpackIndexExpr(lhs->u.binary.lhs, out) &&
                   mglFrontendRefUnpackIndexExpr(rhs, out);
    }
    if (e->kind == MGL_EXPR_LITERAL &&
        (e->u.literal.base == MGL_AST_TYPE_INT ||
         e->u.literal.base == MGL_AST_TYPE_UINT))
        return mglFrontendRefAppendIndex(out, (long long)e->u.literal.value);
    return mglFrontendRefAppendIndex(out, -1);
}

/* Flatten an expression into its access path; 0 when it is not a plain path
 * (a call result, a literal, ...). */
static int mglFrontendRefFlatten(const MGLExpr *e, MGLFrontendRefPath *out)
{
    if (!e)
        return 0;
    switch (e->kind) {
    case MGL_EXPR_VAR_REF:
        /* The frontend may keep a block-instance member access as one
         * qualified symbol name, so the name text is parsed into components
         * too; a path always starts at a variable reference. */
        return (out->count == 0u)
                   ? mglFrontendRefParseInto(e->u.var_ref.name, out, 1)
                   : 0;
    case MGL_EXPR_MEMBER:
        return mglFrontendRefFlatten(e->u.member.object, out) &&
               mglFrontendRefParseInto(e->u.member.field, out, 1);
    case MGL_EXPR_INDEX: {
        if (!mglFrontendRefFlatten(e->u.index.object, out) || out->count == 0u)
            return 0;
        /* Sema rewrites a[i][j][k] into a[int(i)*N+int(j)*M+int(k)] and
         * sets index.flat.  Unpack that tree back into GLSL subscripts so
         * a query for "a[2][1][0]" still matches. */
        if (e->u.index.flat)
            return mglFrontendRefUnpackIndexExpr(e->u.index.index, out);
        MGLFrontendRefComponent *c = &out->comps[out->count - 1u];
        const MGLExpr *ix = e->u.index.index;
        long long v = -1;
        if (ix && ix->kind == MGL_EXPR_LITERAL &&
            (ix->u.literal.base == MGL_AST_TYPE_INT ||
             ix->u.literal.base == MGL_AST_TYPE_UINT))
            v = (long long)ix->u.literal.value;
        if (c->index_count == MGL_FRONTEND_REF_MAX_INDICES)
            return 0;
        c->indices[c->index_count++] = v;
        return 1;
    }
    default:
        return 0;
    }
}

static int mglFrontendRefComponentMatches(const MGLFrontendRefComponent *q,
                                          const MGLFrontendRefComponent *p,
                                          int last_query_comp)
{
    if (strcmp(q->name, p->name) != 0)
        return 0;
    for (uint32_t i = 0; i < q->index_count; i++) {
        if (i >= p->index_count)
            return 0; /* the access is indexed shallower than the query: the
                       * path lost an index (the walker does not match the
                       * unindexed prefix of an indexed access), so a query for
                       * one element must not answer for its siblings */
        const long long qi = q->indices[i];
        const long long pi = p->indices[i];
        /* GL 4.6 §7.3.1.1 names an array of basic types as `name[0]` with
         * ARRAY_SIZE covering every element, so a query whose last index is
         * that postfix matches any access index.  A non-zero last index, or
         * an index on an earlier component, stays exact. */
        if (last_query_comp && i + 1u == q->index_count && qi == 0)
            continue;
        if (qi >= 0 && pi >= 0 && qi != pi)
            return 0;
    }
    return 1;
}

/* True when the query's components appear in the access path as an aligned
 * contiguous run. */
static int mglFrontendRefPathMatches(const MGLFrontendRefPath *path,
                                     const MGLFrontendRefPath *query)
{
    if (path->count == 0u || query->count == 0u ||
        query->count > path->count)
        return 0;
    /* The query is a prefix of the access (`tint` vs `tint.xyzw`,
     * `colors[0]` vs `colors[0].rgb`).  Matching in the middle would treat
     * `j.b` / `l[2].a.c` as uses of the unrelated uniforms `b` / `a`. */
    uint32_t i = 0;
    for (; i < query->count; i++) {
        if (!mglFrontendRefComponentMatches(&query->comps[i],
                                            &path->comps[i],
                                            i + 1u == query->count))
            break;
    }
    return i == query->count;
}

/* Walk every expression of a body.  `match_self` is 0 for a path that dropped
 * an index on the way up (an indexed object seen from its parent), where the
 * prefix path must not be matched against the query. */
static void mglFrontendRefWalkExpr(const MGLExpr *e, MGLFrontendRefQuery *q,
                                   int match_self)
{
    if (!e || q->hit)
        return;
    if (match_self) {
        MGLFrontendRefPath path;
        path.count = 0u;
        if (mglFrontendRefFlatten(e, &path) &&
            mglFrontendRefPathMatches(&path, q->path))
            q->hit = 1;
    }
    switch (e->kind) {
    case MGL_EXPR_MEMBER:
    case MGL_EXPR_VAR_REF:
        /* The object chain keeps the parent's suppression state. */
        mglFrontendRefWalkExpr(e->kind == MGL_EXPR_MEMBER ? e->u.member.object
                                                          : NULL,
                               q, match_self);
        break;
    case MGL_EXPR_INDEX:
        /* The indexed object's own path is a prefix that dropped this index
         * ("blk.colors" under "blk.colors[0]"): it must not match on its own,
         * or a query for one element would answer for its siblings.  It is
         * still walked for expressions of its own (its subscripts, calls). */
        mglFrontendRefWalkExpr(e->u.index.object, q, 0);
        mglFrontendRefWalkExpr(e->u.index.index, q, 1);
        break;
    case MGL_EXPR_CALL:
        for (uint32_t i = 0; i < e->u.call.arg_count; i++)
            mglFrontendRefWalkExpr(e->u.call.args[i], q, 1);
        break;
    case MGL_EXPR_UNARY:
        mglFrontendRefWalkExpr(e->u.unary.operand, q, 1);
        break;
    case MGL_EXPR_BINARY:
        mglFrontendRefWalkExpr(e->u.binary.lhs, q, 1);
        mglFrontendRefWalkExpr(e->u.binary.rhs, q, 1);
        break;
    case MGL_EXPR_ASSIGN:
        mglFrontendRefWalkExpr(e->u.assign.lhs, q, 1);
        mglFrontendRefWalkExpr(e->u.assign.rhs, q, 1);
        break;
    case MGL_EXPR_TERNARY:
        mglFrontendRefWalkExpr(e->u.ternary.cond, q, 1);
        mglFrontendRefWalkExpr(e->u.ternary.then, q, 1);
        mglFrontendRefWalkExpr(e->u.ternary.else_, q, 1);
        break;
    case MGL_EXPR_INIT_LIST:
        for (uint32_t i = 0; i < e->u.init_list.arg_count; i++)
            mglFrontendRefWalkExpr(e->u.init_list.args[i], q, 1);
        break;
    default:
        break;
    }
}

static void mglFrontendRefWalkStmt(const MGLStmt *st, MGLFrontendRefQuery *q)
{
    if (!st || q->hit)
        return;
    switch (st->kind) {
    case MGL_STMT_COMPOUND:
        for (uint32_t i = 0; i < st->u.compound.count; i++)
            mglFrontendRefWalkStmt(st->u.compound.stmts[i], q);
        break;
    case MGL_STMT_EXPR:
        mglFrontendRefWalkExpr(st->u.expr.expr, q, 1);
        break;
    case MGL_STMT_DECL:
        if (st->u.decl.decl && st->u.decl.decl->init)
            mglFrontendRefWalkExpr(st->u.decl.decl->init, q, 1);
        break;
    case MGL_STMT_IF:
        mglFrontendRefWalkExpr(st->u.ifs.cond, q, 1);
        mglFrontendRefWalkStmt(st->u.ifs.then, q);
        mglFrontendRefWalkStmt(st->u.ifs.else_, q);
        break;
    case MGL_STMT_FOR:
        mglFrontendRefWalkStmt(st->u.loop.init, q);
        mglFrontendRefWalkExpr(st->u.loop.cond, q, 1);
        mglFrontendRefWalkExpr(st->u.loop.incr, q, 1);
        mglFrontendRefWalkStmt(st->u.loop.body, q);
        break;
    case MGL_STMT_WHILE:
    case MGL_STMT_DO_WHILE:
        /* The parser fills do-while through whilex as well; u.body aliases
         * whilex.cond, so reading it would walk an expression as a statement. */
        mglFrontendRefWalkExpr(st->u.whilex.cond, q, 1);
        mglFrontendRefWalkStmt(st->u.whilex.body, q);
        break;
    case MGL_STMT_SWITCH:
        mglFrontendRefWalkExpr(st->u.switchx.cond, q, 1);
        mglFrontendRefWalkStmt(st->u.switchx.body, q);
        break;
    case MGL_STMT_CASE:
        mglFrontendRefWalkExpr(st->u.casex.value, q, 1);
        break;
    case MGL_STMT_RETURN:
        mglFrontendRefWalkExpr(st->u.ret.value, q, 1);
        break;
    default:
        break;
    }
}

static int mglFrontendStageHasPath(const MGLTranslationUnit *tu,
                                   const MGLFrontendRefPath *query)
{
    if (!tu || query->count == 0u)
        return 0;
    MGLFrontendRefQuery q;
    q.path = query;
    q.hit = 0;
    for (uint32_t i = 0; i < tu->decl_count && !q.hit; i++) {
        for (const MGLDecl *d = tu->decls[i]; d && !q.hit;
             d = d->next_declarator)
            mglFrontendRefWalkStmt(d->body, &q);
    }
    return q.hit ? 1 : 0;
}

int mglFrontendStageReferencesName(const MGLTranslationUnit *tu,
                                   const char *name)
{
    MGLFrontendRefPath query;
    query.count = 0u;
    if (!tu || !name || !name[0] ||
        !mglFrontendRefParseInto(name, &query, 0))
        return 0;
    return mglFrontendStageHasPath(tu, &query);
}

int mglFrontendStageReferencesMember(const MGLTranslationUnit *tu,
                                     const char *instance,
                                     const char *member)
{
    MGLFrontendRefPath query;
    query.count = 0u;
    if (!tu || !member || !member[0])
        return 0;
    /* The query path is "<instance>.<member>"; the instance is optional (an
     * unnamed block interface leaves only the member name to match on). */
    if (instance && instance[0] &&
        !mglFrontendRefParseInto(instance, &query, 0))
        return 0;
    if (!mglFrontendRefParseInto(member, &query, 1))
        return 0;
    return mglFrontendStageHasPath(tu, &query);
}

int mglFrontendBuiltinUsed(const MGLIRModule *mod,
                           const MGLTranslationUnit *tu, const char *name)
{
    return mglFrontendBuiltinArrayCount(mod, tu, name) > 0u ? 1 : 0;
}

int mglFrontendSessionBuild(MGLFrontendSession *s, const char *src, int stage,
                            char *err, size_t err_cap)
{
    if (!s || !src) {
        if (err && err_cap)
            snprintf(err, err_cap, "FrontendSession: bad args");
        return -1;
    }
    int allow_matching_redecl = s->allow_matching_redecl;
    mglFrontendSessionDestroy(s);
    mglFrontendSessionInit(s);
    s->stage = stage;
    s->allow_matching_redecl = allow_matching_redecl;

    char *translated = NULL;
    if (mglFrontendRewriteLegacy(src, stage, &translated, err, err_cap) < 0)
        return -1;
    s->legacy_src = translated;
    s->src = translated ? translated : src;

    s->tu = mglGLSLParse(s->src, strlen(s->src));
    if (!s->tu) {
        if (err && err_cap)
            snprintf(err, err_cap, "parse: out of memory");
        mglFrontendSessionDestroy(s);
        return -1;
    }
    if (s->tu->error) {
        if (err && err_cap)
            snprintf(err, err_cap, "parse line %u: %s", s->tu->error_line,
                     s->tu->error);
        mglFrontendSessionDestroy(s);
        return -1;
    }
    s->tu->allow_matching_redecl = s->allow_matching_redecl;

    MGLSemaError *errors = NULL;
    uint32_t error_count = 0;
    int hard = mglGLSLSemanticCheck(s->tu, stage, &s->mod, &errors,
                                    &error_count);
    if (hard) {
        if (err && err_cap && errors && error_count)
            snprintf(err, err_cap, "line %u: %s", errors[0].line,
                     errors[0].message);
        mglGLSLSemanticCheckDestroy(errors, error_count);
        mglFrontendSessionDestroy(s);
        return -1;
    }
    mglGLSLSemanticCheckDestroy(errors, error_count);
    mglFrontendEnsureBuiltinScan(s->tu);
    s->ready = 1;
    return 0;
}
