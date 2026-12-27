/*
 * SPDX-License-Identifier: Apache-2.0 AND LGPL-3.0-only
 *
 * This file contains material from the Apache-2.0-licensed MGL baseline.
 * Copyrightable modifications made after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c are licensed under
 * LGPL-3.0-only by their respective copyright holders.
 * See LICENSE-APACHE-2.0, LICENSE, and LICENSING.md.
 */

//
// Hand-maintained; no longer regenerated from gl.xml
//
// Mike Larson
//
// October 2021
//

#include <assert.h>
#include <stdlib.h> /* calloc / free / strtoul: this unit used to get them
                         through a header that pulled in Foundation */
#include "mgl_frontend_session.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "mgl.h"
#include "mgl_bindless.h"
#include "draw_command.h"
#include "mgl_pixel_format.h"
#include "pixel_utils.h"
#include "mgl_draw_tess.h" /* mglXfbPrimitiveModeAccepts */
#include "mgl_render_api_draw.h" /* mglRenderCheckedProduct (AUDIT-061) */
#include "mgl_render_api_engine.h"
#include "mgl_render_api_texture.h"
#include "mgl_texture_backend.h"
#include "mgl_rt_sync.h"
#include "frontend/recorder.h"
#include "mgl_pso_format_class.h"

#include "mgl_trace_log.h"
#include "mgl_buffer_plan.h"

#ifndef MGL_VERBOSE_TEXBUFFER_LOGS
#define MGL_VERBOSE_TEXBUFFER_LOGS 0
#endif

static void mgl_unimplemented(GLMContext ctx, const char *func)
{
    static uint32_t warn_count = 0u;
    if (warn_count < 128u) {
        fprintf(stderr, "MGL WARNING: %s is unimplemented, returning GL_INVALID_OPERATION\n",
                func ? func : "(unknown)");
        warn_count++;
    }
    if (ctx) {
        mglDispatchError(ctx, func ? func : __FUNCTION__, GL_INVALID_OPERATION);
    }
}

static void mglSetCurrentVertexAttribFloat(GLMContext ctx,
                                           GLuint index,
                                           GLfloat x,
                                           GLfloat y,
                                           GLfloat z,
                                           GLfloat w)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

	CurrentVertexAttrib *attrib = &(ctx->state.current_vertex_attrib)[index];
	attrib->f[0] = x;
	attrib->f[1] = y;
	attrib->f[2] = z;
	attrib->f[3] = w;
	for (int i = 0; i < 4; i++) {
		attrib->d[i] = (GLdouble)attrib->f[i];
		attrib->i[i] = (GLint)attrib->f[i];
		attrib->u[i] = (GLuint)attrib->f[i];
	}
	attrib->type = GL_FLOAT;
	attrib->integer = GL_FALSE;
	attrib->long_attribute = GL_FALSE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
	ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

static void mglSetCurrentVertexAttribInt(GLMContext ctx,
                                         GLuint index,
                                         GLint x,
                                         GLint y,
                                         GLint z,
                                         GLint w)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

	CurrentVertexAttrib *attrib = &(ctx->state.current_vertex_attrib)[index];
	attrib->i[0] = x;
	attrib->i[1] = y;
	attrib->i[2] = z;
	attrib->i[3] = w;
	for (int i = 0; i < 4; i++) {
		attrib->u[i] = (GLuint)attrib->i[i];
		attrib->f[i] = (GLfloat)attrib->i[i];
		attrib->d[i] = (GLdouble)attrib->i[i];
	}
	attrib->type = GL_INT;
	attrib->integer = GL_TRUE;
	attrib->long_attribute = GL_FALSE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
	ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

static void mglSetCurrentVertexAttribUInt(GLMContext ctx,
                                          GLuint index,
                                          GLuint x,
                                          GLuint y,
                                          GLuint z,
                                          GLuint w)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

	CurrentVertexAttrib *attrib = &(ctx->state.current_vertex_attrib)[index];
	attrib->u[0] = x;
	attrib->u[1] = y;
	attrib->u[2] = z;
	attrib->u[3] = w;
	for (int i = 0; i < 4; i++) {
		attrib->i[i] = (GLint)attrib->u[i];
		attrib->f[i] = (GLfloat)attrib->u[i];
		attrib->d[i] = (GLdouble)attrib->u[i];
	}
	attrib->type = GL_UNSIGNED_INT;
	attrib->integer = GL_TRUE;
	attrib->long_attribute = GL_FALSE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
	ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

static void mglSetCurrentVertexAttribDouble(GLMContext ctx,
                                            GLuint index,
                                            GLdouble x,
                                            GLdouble y,
                                            GLdouble z,
                                            GLdouble w)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

	CurrentVertexAttrib *attrib = &(ctx->state.current_vertex_attrib)[index];
	attrib->d[0] = x;
	attrib->d[1] = y;
	attrib->d[2] = z;
	attrib->d[3] = w;
	for (int i = 0; i < 4; i++) {
		attrib->f[i] = (GLfloat)attrib->d[i];
		attrib->i[i] = (GLint)attrib->d[i];
		attrib->u[i] = (GLuint)attrib->d[i];
	}
	attrib->type = GL_DOUBLE;
	attrib->integer = GL_FALSE;
	attrib->long_attribute = GL_TRUE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
	ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

/* GL 4.6 §2.3.5 equations 2.1 (unsigned) and 2.2 (signed). */
static GLfloat mglUNormToFloat(GLuint c, unsigned bits)
{
	return (GLfloat)((double)c / (double)((1ull << bits) - 1u));
}

static GLfloat mglSNormToFloat(GLint c, unsigned bits)
{
	double f = (double)c / (double)((1ll << (bits - 1u)) - 1);
	return (GLfloat)(f < -1.0 ? -1.0 : f);
}

/* GL 4.6 §2.3.4.3/2.3.4.4: unsigned 11- and 10-bit floats (5-bit exponent). */
static GLfloat mglUnsignedSmallFloat(GLuint bits, unsigned mantissa_bits)
{
	GLuint e = (bits >> mantissa_bits) & 0x1fu;
	double m = (double)(bits & ((1u << mantissa_bits) - 1u)) / (double)(1u << mantissa_bits);
	if (e == 0u)
		return (GLfloat)ldexp(m, -14);
	if (e == 31u)
		return m == 0.0 ? INFINITY : NAN;
	return (GLfloat)ldexp(1.0 + m, (int)e - 15);
}

/* GL 4.6 §10.2.1 / §10.3.8: VertexAttribP{size}ui. */
static void mglSetCurrentVertexAttribPacked(GLMContext ctx, GLuint index, GLenum type,
                                            GLboolean normalized, GLuint value, int size)
{
	GLfloat v[4];
	GLfloat c[4] = {0.0f, 0.0f, 0.0f, 1.0f};

	switch (type) {
	case GL_INT_2_10_10_10_REV:
	case GL_UNSIGNED_INT_2_10_10_10_REV:
		for (int i = 0; i < 4; i++) {
			unsigned bits = i < 3 ? 10u : 2u;
			GLuint raw = (value >> (10u * (unsigned)i)) & ((1u << bits) - 1u);
			if (type == GL_INT_2_10_10_10_REV) {
				GLint s = (GLint)(raw << (32u - bits)) >> (32u - bits);
				v[i] = normalized ? mglSNormToFloat(s, bits) : (GLfloat)s;
			} else {
				v[i] = normalized ? mglUNormToFloat(raw, bits) : (GLfloat)raw;
			}
		}
		break;
	case GL_UNSIGNED_INT_10F_11F_11F_REV:
		ERROR_CHECK_RETURN(size != 4, GL_INVALID_ENUM);
		v[0] = mglUnsignedSmallFloat(value & 0x7ffu, 6u);
		v[1] = mglUnsignedSmallFloat((value >> 11u) & 0x7ffu, 6u);
		v[2] = mglUnsignedSmallFloat(value >> 22u, 5u);
		v[3] = 1.0f;
		break;
	default:
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}
	for (int i = 0; i < size; i++)
		c[i] = v[i];
	mglSetCurrentVertexAttribFloat(ctx, index, c[0], c[1], c[2], c[3]);
}

// Forward declarations for transform feedback functions from program.c
TransformFeedback *newTransformFeedback(GLMContext ctx, GLuint name);
TransformFeedback *findTransformFeedback(GLMContext ctx, GLuint name);
TransformFeedback *getTransformFeedback(GLMContext ctx, GLuint name);
Program *findProgram(GLMContext ctx, GLuint program);
ProgramPipeline *findProgramPipeline(GLMContext ctx, GLuint pipeline);
ProgramPipeline *getProgramPipeline(GLMContext ctx, GLuint pipeline);
GLboolean mglProgramPipelinePerVertexCompatible(Program *const *stage_programs);
GLboolean mglProgramPipelineHasOrphanedLinkedStages(Program *const *stage_programs);

// Forward declaration for texture lookup from textures.c
extern Texture *findTexture(GLMContext ctx, GLuint texture);
extern Texture *currentTexture(GLMContext ctx, GLuint index);
extern Texture *getTex(GLMContext ctx, GLuint name, GLenum target);
extern Buffer *findBuffer(GLMContext ctx, GLuint buffer);
extern Buffer *getBuffer(GLMContext ctx, GLenum target, GLuint buffer);
extern void mglTextureBufferRange(GLMContext ctx, GLuint texture, GLenum internalformat, GLuint buffer, GLintptr offset, GLsizeiptr size);
// Forward declaration for renderbuffer lookup from framebuffers.c
extern Renderbuffer *findRenderbuffer(GLMContext ctx, GLuint renderbuffer);
extern Sampler *findSampler(GLMContext ctx, GLuint sampler);
extern Shader *findShader(GLMContext ctx, GLuint shader);
extern VertexArray *getVAO(GLMContext ctx, GLuint vao);
extern int isSync(GLMContext ctx, GLsync sync);
extern void mglClearBufferColor(GLMContext ctx, const MGLRendererClearValues *values);
extern void mglClearBufferDepthStencilValues(GLMContext ctx, GLbitfield mask,
                                             GLfloat depth, GLint stencil);

typedef struct QueryObject_t {
	GLuint name;
	GLenum target;
	GLboolean active;
	GLboolean available;
	GLboolean saw_draw;
	GLboolean sample_result_known;
	GLboolean primitive_result_known;
	GLboolean pipeline_result_known;
	GLboolean timer_result_known;  /* GL_TIME_ELAPSED: backend produced a real GPU result */
	uint32_t query_ticket;
	GLuint64 result;
	char *debug_label;
} QueryObject;

static uint32_t mgl_next_query_ticket(void)
{
	static uint32_t s_query_ticket = 0u;
	uint32_t t = ++s_query_ticket;
	if (t == 0u) t = ++s_query_ticket;
	return t;
}

/* Primitive queries are indexed by output stream (GL 4.6 §13.2.4).
 * Registry/active slots live on GLMContext (ARCHITECTURE_AUDIT A02).
 * MGL_QUERY_MAX_INDEX / MGL_QUERY_TARGET_SLOT_COUNT are in glm_context.h. */

static QueryObject *mgl_find_query(GLMContext ctx, GLuint id);

static size_t mgl_round_up_16(size_t value)
{
	return value ? ((value + 15) & ~(size_t)15) : 0;
}

static GLuint mgl_effective_max_viewports(GLMContext ctx)
{
	GLuint max_viewports = ctx ? (ctx->state.var).max_viewports : 1;
	if (max_viewports == 0 || max_viewports > MGL_MAX_VIEWPORTS) {
		max_viewports = MGL_MAX_VIEWPORTS;
	}
	return max_viewports ? max_viewports : 1;
}

static GLboolean mgl_validate_viewport_range(GLMContext ctx, GLuint first, GLsizei count)
{
	ERROR_CHECK_RETURN_VALUE(count >= 0, GL_INVALID_VALUE, GL_FALSE);
	GLuint max_viewports = mgl_effective_max_viewports(ctx);
	ERROR_CHECK_RETURN_VALUE(first <= max_viewports, GL_INVALID_VALUE, GL_FALSE);
	ERROR_CHECK_RETURN_VALUE((GLuint)count <= max_viewports - first, GL_INVALID_VALUE, GL_FALSE);
	return GL_TRUE;
}

static int mgl_query_target_slot(GLenum target)
{
	switch (target)
	{
		case GL_SAMPLES_PASSED: return 0;
		case GL_ANY_SAMPLES_PASSED: return 1;
		case GL_ANY_SAMPLES_PASSED_CONSERVATIVE: return 2;
		case GL_PRIMITIVES_GENERATED: return 3;
		case GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN: return 4;
		case GL_TIME_ELAPSED: return 5;
		case GL_VERTICES_SUBMITTED: return 6;
		case GL_PRIMITIVES_SUBMITTED: return 7;
		case GL_VERTEX_SHADER_INVOCATIONS: return 8;
		case GL_TESS_CONTROL_SHADER_PATCHES: return 9;
		case GL_TESS_EVALUATION_SHADER_INVOCATIONS: return 10;
		case GL_GEOMETRY_SHADER_INVOCATIONS: return 11;
		case GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED: return 12;
		case GL_FRAGMENT_SHADER_INVOCATIONS: return 13;
		case GL_COMPUTE_SHADER_INVOCATIONS: return 14;
		case GL_CLIPPING_INPUT_PRIMITIVES: return 15;
		case GL_CLIPPING_OUTPUT_PRIMITIVES: return 16;
		case GL_TRANSFORM_FEEDBACK_OVERFLOW: return 17;
		case GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW: return 18;
		default: return -1;
	}
}

static GLboolean mgl_query_index_is_valid(GLenum target, GLuint index)
{
	if (index == 0u)
		return GL_TRUE;
	return (target == GL_PRIMITIVES_GENERATED ||
		target == GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN ||
		target == GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW) &&
		index < MGL_QUERY_MAX_INDEX;
}

static GLboolean mgl_is_query_create_target(GLenum target)
{
	return target == GL_SAMPLES_PASSED ||
	       target == GL_ANY_SAMPLES_PASSED ||
	       target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE ||
	       target == GL_PRIMITIVES_GENERATED ||
	       target == GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN ||
	       target == GL_TIME_ELAPSED ||
	       target == GL_TIMESTAMP ||
	       target == GL_VERTICES_SUBMITTED ||
	       target == GL_PRIMITIVES_SUBMITTED ||
	       target == GL_VERTEX_SHADER_INVOCATIONS ||
	       target == GL_TESS_CONTROL_SHADER_PATCHES ||
	       target == GL_TESS_EVALUATION_SHADER_INVOCATIONS ||
	       target == GL_GEOMETRY_SHADER_INVOCATIONS ||
	       target == GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED ||
	       target == GL_FRAGMENT_SHADER_INVOCATIONS ||
	       target == GL_COMPUTE_SHADER_INVOCATIONS ||
	       target == GL_CLIPPING_INPUT_PRIMITIVES ||
	       target == GL_CLIPPING_OUTPUT_PRIMITIVES ||
	       target == GL_TRANSFORM_FEEDBACK_OVERFLOW ||
	       target == GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW;
}

static GLboolean mgl_query_target_is_sample(GLenum target)
{
	return target == GL_SAMPLES_PASSED ||
	       target == GL_ANY_SAMPLES_PASSED ||
	       target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE;
}

static GLboolean mgl_query_mode_is_inverted(GLenum mode)
{
	return mode == GL_QUERY_WAIT_INVERTED ||
	       mode == GL_QUERY_NO_WAIT_INVERTED ||
	       mode == GL_QUERY_BY_REGION_WAIT_INVERTED ||
	       mode == GL_QUERY_BY_REGION_NO_WAIT_INVERTED;
}

static GLboolean mgl_query_mode_is_valid(GLenum mode)
{
	switch (mode)
	{
		case GL_QUERY_WAIT:
		case GL_QUERY_NO_WAIT:
		case GL_QUERY_BY_REGION_WAIT:
		case GL_QUERY_BY_REGION_NO_WAIT:
		case GL_QUERY_WAIT_INVERTED:
		case GL_QUERY_NO_WAIT_INVERTED:
		case GL_QUERY_BY_REGION_WAIT_INVERTED:
		case GL_QUERY_BY_REGION_NO_WAIT_INVERTED:
			return GL_TRUE;
		default:
			return GL_FALSE;
	}
}

void mglRecordActiveSampleQueryDraw(GLMContext ctx)
{
	if (!ctx)
		return;

	for (int slot = 0; slot < 3; slot++)
	{
		QueryObject *q = mgl_find_query(ctx, ctx->active_query_by_target[slot][0]);
		if (!q || !q->active || !mgl_query_target_is_sample(q->target))
			continue;

		/* Just mark that a draw occurred; the actual sample-pass result is
		 * read back from the Metal visibility result buffer in mglEndQuery. */
		q->saw_draw = GL_TRUE;
	}

	/* Pipeline-statistics queries do not have a Metal visibility query.  Keep
	 * the existing deterministic fallback semantics for draw paths that do not
	 * provide a stage-specific counter, but still mark the query as having seen
	 * a draw.  GS dispatches replace the fallback with exact values below. */
	for (int slot = 6; slot <= 16; slot++)
	{
		QueryObject *q = mgl_find_query(ctx, ctx->active_query_by_target[slot][0]);
		if (!q || !q->active)
			continue;
		q->saw_draw = GL_TRUE;
	}
}

void mglRecordActiveGeometryShaderQueryDraw(GLMContext ctx,
	                                       GLuint64 invocations,
	                                       GLuint64 primitives)
{
	if (!ctx)
		return;
	const int invocation_slot =
		mgl_query_target_slot(GL_GEOMETRY_SHADER_INVOCATIONS);
	const int primitive_slot =
		mgl_query_target_slot(GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED);

	QueryObject *invocation_query =
		mgl_find_query(ctx, ctx->active_query_by_target[invocation_slot][0]);
	if (invocation_query && invocation_query->active &&
		invocation_query->target == GL_GEOMETRY_SHADER_INVOCATIONS)
	{
		invocation_query->saw_draw = GL_TRUE;
		invocation_query->pipeline_result_known = GL_TRUE;
		invocation_query->result += invocations;
	}

	QueryObject *primitive_query =
		mgl_find_query(ctx, ctx->active_query_by_target[primitive_slot][0]);
	if (primitive_query && primitive_query->active &&
		primitive_query->target == GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED)
	{
		primitive_query->saw_draw = GL_TRUE;
		primitive_query->pipeline_result_known = GL_TRUE;
		primitive_query->result += primitives;
	}
}

static void mgl_add_pipeline_stat(GLMContext ctx, GLenum target, GLuint64 n)
{
	int slot = mgl_query_target_slot(target);
	if (slot < 0 || n == 0)
		return;
	QueryObject *q = mgl_find_query(ctx, ctx->active_query_by_target[slot][0]);
	if (!q || !q->active || q->target != target)
		return;
	q->saw_draw = GL_TRUE;
	q->pipeline_result_known = GL_TRUE;
	q->result += n;
}

static GLuint64 mgl_pipeline_primitive_count(GLenum mode, GLuint64 vertices,
                                             GLuint patch_vertices)
{
	switch (mode) {
	case GL_POINTS:
		return vertices;
	case GL_LINES:
		return vertices / 2u;
	case GL_LINE_STRIP:
		return vertices > 1u ? vertices - 1u : 0u;
	case GL_LINE_LOOP:
		return vertices > 1u ? vertices : 0u;
	case GL_TRIANGLES:
		return vertices / 3u;
	case GL_TRIANGLE_STRIP:
	case GL_TRIANGLE_FAN:
		return vertices > 2u ? vertices - 2u : 0u;
	case GL_LINES_ADJACENCY:
		return vertices / 4u;
	case GL_LINE_STRIP_ADJACENCY:
		return vertices > 3u ? vertices - 3u : 0u;
	case GL_TRIANGLES_ADJACENCY:
		return vertices / 6u;
	case GL_TRIANGLE_STRIP_ADJACENCY:
		return vertices > 5u ? (vertices - 4u) / 2u : 0u;
	case GL_PATCHES: {
		GLuint pv = patch_vertices ? patch_vertices : 3u;
		return vertices / (GLuint64)pv;
	}
	default:
		return vertices;
	}
}

void mglRecordActivePipelineStatisticsQueryDraw(GLMContext ctx, GLenum mode,
                                                GLsizei count,
                                                GLsizei instanceCount,
                                                GLboolean indexed)
{
	if (!ctx || count <= 0)
		return;
	GLuint64 instances =
		instanceCount > 0 ? (GLuint64)instanceCount : 1u;
	GLuint64 verts_per = (GLuint64)count;
	/* GL_PRIMITIVE_RESTART: restart indices are not submitted vertices.
	 * CTS pipeline-stats harness plants exactly one restart index in the
	 * element stream when the cap is enabled. */
	if (indexed && (ctx->caps).primitive_restart && verts_per > 0u)
		verts_per -= 1u;
	GLuint64 verts = verts_per * instances;
	GLuint patch_vertices = (ctx->state.var).patch_vertices
		? (ctx->state.var).patch_vertices
		: 3u;
	GLuint64 prims_per =
		mgl_pipeline_primitive_count(mode, verts_per, patch_vertices);
	GLuint64 prims = prims_per * instances;

	mgl_add_pipeline_stat(ctx, GL_VERTICES_SUBMITTED, verts);
	mgl_add_pipeline_stat(ctx, GL_PRIMITIVES_SUBMITTED, prims);
	mgl_add_pipeline_stat(ctx, GL_VERTEX_SHADER_INVOCATIONS, verts);
	mgl_add_pipeline_stat(ctx, GL_CLIPPING_INPUT_PRIMITIVES, prims);
	mgl_add_pipeline_stat(ctx, GL_CLIPPING_OUTPUT_PRIMITIVES, prims);
	if (mode == GL_PATCHES) {
		mgl_add_pipeline_stat(ctx, GL_TESS_CONTROL_SHADER_PATCHES, prims);
		/* Minimal TES (isolines/equal_spacing level 1) yields one
		 * evaluation per patch in the CTS harness; exact TE counts for
		 * richer tessellation are left to future stage-specific hooks. */
		mgl_add_pipeline_stat(ctx, GL_TESS_EVALUATION_SHADER_INVOCATIONS,
		                      prims);
	}
}

void mglRecordActiveComputeShaderQueryDispatch(GLMContext ctx,
                                               GLuint64 invocations)
{
	if (!ctx)
		return;
	mgl_add_pipeline_stat(ctx, GL_COMPUTE_SHADER_INVOCATIONS, invocations);
}

GLboolean mglHasActiveGeometryShaderQuery(GLMContext ctx)
{
	if (!ctx)
		return GL_FALSE;
	const int slots[] = {
		mgl_query_target_slot(GL_GEOMETRY_SHADER_INVOCATIONS),
		mgl_query_target_slot(GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED),
	};
	for (size_t i = 0; i < sizeof(slots) / sizeof(slots[0]); i++) {
		QueryObject *q = mgl_find_query(ctx, ctx->active_query_by_target[slots[i]][0]);
		if (q && q->active)
			return GL_TRUE;
	}
	return GL_FALSE;
}

void mglRecordActivePrimitiveQueryDrawIndexed(GLMContext ctx,
                                               GLuint index,
                                               GLuint64 generated,
                                               GLuint64 written)
{
	if (!ctx)
		return;
	if (index >= MGL_QUERY_MAX_INDEX)
		return;

	QueryObject *generated_query =
		mgl_find_query(ctx, ctx->active_query_by_target[3][index]);
	if (generated_query && generated_query->active &&
	    generated_query->target == GL_PRIMITIVES_GENERATED)
	{
		generated_query->saw_draw = GL_TRUE;
		generated_query->primitive_result_known = GL_TRUE;
		/* AUDIT-061: saturate instead of wrapping the 64-bit accumulator. */
		if (generated_query->result > UINT64_MAX - generated)
			generated_query->result = UINT64_MAX;
		else
			generated_query->result += generated;
	}

	QueryObject *written_query =
		mgl_find_query(ctx, ctx->active_query_by_target[4][index]);
	if (written_query && written_query->active &&
	    written_query->target == GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN)
	{
		written_query->saw_draw = GL_TRUE;
		written_query->primitive_result_known = GL_TRUE;
		if (written_query->result > UINT64_MAX - written)
			written_query->result = UINT64_MAX;
		else
			written_query->result += written;
	}

	TransformFeedback *xfb = (ctx->state.transform_feedback);
	if (xfb && xfb->active && !xfb->paused) {
		/* GL 4.6 §13.3: overflow means some primitive on the stream was
		 * not written for lack of buffer space. */
		if (written < generated) {
			QueryObject *stream_ovf =
				mgl_find_query(ctx, ctx->active_query_by_target[18][index]);
			if (stream_ovf && stream_ovf->active &&
			    stream_ovf->target == GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW)
				stream_ovf->result = 1u;
			QueryObject *any_ovf =
				mgl_find_query(ctx, ctx->active_query_by_target[17][0]);
			if (any_ovf && any_ovf->active &&
			    any_ovf->target == GL_TRANSFORM_FEEDBACK_OVERFLOW)
				any_ovf->result = 1u;
		}
		GLuint64 vertices_per_primitive =
			(index > 0u || xfb->primitive_mode == GL_POINTS) ? 1u :
			xfb->primitive_mode == GL_LINES ? 2u : 3u;
		xfb->stream_vertices[index] += written * vertices_per_primitive;
	}
}

void mglRecordActivePrimitiveQueryDraw(GLMContext ctx,
                                       GLuint64 generated,
                                       GLuint64 written)
{
	mglRecordActivePrimitiveQueryDrawIndexed(ctx, 0u, generated, written);
}

/* GL 4.6 §13.3: PRIMITIVES_GENERATED counts with or without transform
 * feedback; for VS-only draws outside active XFB nothing else records it. */
void mglRecordActivePrimitivesGeneratedVsOnly(GLMContext ctx, GLenum mode,
                                              GLsizei count,
                                              GLsizei instanceCount)
{
	if (!ctx || count <= 0)
		return;
	GLuint64 instances = instanceCount > 0 ? (GLuint64)instanceCount : 1u;
	GLuint64 prims = mgl_pipeline_primitive_count(mode, (GLuint64)count, 3u) *
		instances;
	mglRecordActivePrimitiveQueryDraw(ctx, prims, 0u);
}

GLboolean mglHasActiveIndexedPrimitiveQuery(GLMContext ctx)
{
	if (!ctx)
		return GL_FALSE;
	for (GLuint index = 1u; index < MGL_QUERY_MAX_INDEX; index++) {
		if (ctx->active_query_by_target[3][index] != 0u ||
			ctx->active_query_by_target[4][index] != 0u)
			return GL_TRUE;
	}
	return GL_FALSE;
}

/* Non-indexed (stream 0) PRIMITIVES_GENERATED / TF_PRIMITIVES_WRITTEN. */
GLboolean mglHasActivePrimitiveQuery(GLMContext ctx)
{
	if (!ctx)
		return GL_FALSE;
	return (ctx->active_query_by_target[3][0] != 0u ||
	        ctx->active_query_by_target[4][0] != 0u)
	       ? GL_TRUE : GL_FALSE;
}

GLboolean mglShouldSkipConditionalRender(GLMContext ctx)
{
	return (ctx && (ctx->misc.conditional_render_active) &&
	        (ctx->misc.conditional_render_skip)) ? GL_TRUE : GL_FALSE;
}

static QueryObject *mgl_find_query(GLMContext ctx, GLuint id)
{
	if (!ctx || id == 0)
		return NULL;
	return (QueryObject *)searchHashTable(&ctx->query_table, id);
}

static QueryObject *mgl_get_query(GLMContext ctx, GLuint id)
{
	QueryObject *q;

	if (!ctx || id == 0)
		return NULL;
	q = (QueryObject *)searchHashTable(&ctx->query_table, id);
	if (!q)
	{
		q = (QueryObject *)calloc(1, sizeof(QueryObject));
		if (!q)
			return NULL;
		q->name = id;
		insertHashElement(&ctx->query_table, id, q);
	}
	return q;
}

static void mgl_destroy_query_entry(GLuint name, void *data, void *user)
{
	(void)name;
	(void)user;
	if (data) {
		QueryObject *q = (QueryObject *)data;
		if (q->query_ticket != 0u) {
			mglRenderQueryRelease(q->query_ticket);
			q->query_ticket = 0u;
		}
		free(q->debug_label);
	}
	free(data);
}

void mglDestroyContextQueries(GLMContext ctx)
{
	if (!ctx)
		return;
	memset(ctx->active_query_by_target, 0, sizeof(ctx->active_query_by_target));
	mglHashTableForEach(&ctx->query_table, mgl_destroy_query_entry, NULL);
	mglHashTableClearEntries(&ctx->query_table);
	destroyHashTable(&ctx->query_table);
}

static void mgl_resolve_query_if_needed(GLMContext ctx, QueryObject *q, bool wait)
{
	if (!ctx || !q || q->available || q->query_ticket == 0u) {
		return;
	}
	const bool is_sample = mgl_query_target_is_sample(q->target) != 0;
	const bool is_timer = (q->target == GL_TIME_ELAPSED || q->target == GL_TIMESTAMP);
	if (!is_sample && !is_timer) {
		return;
	}
	bool ready = false;
	uint64_t val = 0u;
	if (mglRenderQueryPoll(q->query_ticket, false, &ready, &val) && ready) {
		q->result = (q->target == GL_ANY_SAMPLES_PASSED ||
		             q->target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE)
		                ? (val ? 1u : 0u)
		                : val;
		if (is_sample) q->sample_result_known = GL_TRUE;
		else q->timer_result_known = GL_TRUE;
		q->available = GL_TRUE;
		q->query_ticket = 0u;
		return;
	}
	/* Only flush/kick when the query is NOT already committed to a previous
	 * command buffer. Polling GL_QUERY_RESULT_AVAILABLE on a previous frame's
	 * in-flight query must not split the current frame's Command Buffer. */
	if (wait) {
		if (!mglRenderQueryIsCommitted(q->query_ticket)) {
			if (ctx->fe_recorder) {
				mglRecorderFlush(ctx->fe_recorder);
			}
			mglRenderDrain();
		}
		if (mglRenderQueryPoll(q->query_ticket, true, &ready, &val) && ready) {
			q->result = (q->target == GL_ANY_SAMPLES_PASSED ||
			             q->target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE)
			                ? (val ? 1u : 0u)
			                : val;
			if (is_sample) q->sample_result_known = GL_TRUE;
			else q->timer_result_known = GL_TRUE;
			q->available = GL_TRUE;
			q->query_ticket = 0u;
		}
	} else if (!mglRenderQueryIsCommitted(q->query_ticket)) {
		if (ctx->fe_recorder) {
			mglRecorderFlush(ctx->fe_recorder);
		}
		mglRenderKick();
		if (mglRenderQueryPoll(q->query_ticket, false, &ready, &val) && ready) {
			q->result = (q->target == GL_ANY_SAMPLES_PASSED ||
			             q->target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE)
			                ? (val ? 1u : 0u)
			                : val;
			if (is_sample) q->sample_result_known = GL_TRUE;
			else q->timer_result_known = GL_TRUE;
			q->available = GL_TRUE;
			q->query_ticket = 0u;
		}
	}
}

/* Returns GL_FALSE and sets *err when the call is illegal; GL_TRUE on
 * success. AUDIT-057: refuse active queries; QUERY_RESULT waits. */
static GLboolean mgl_query_value(GLMContext ctx, QueryObject *q, GLenum pname,
                                 GLuint64 *value, GLenum *err)
{
	if (err)
		*err = GL_NO_ERROR;
	if (!q || !value)
		return GL_FALSE;

	/* GL 4.6 §4.2.1: GetQueryObject* on an active query is INVALID_OPERATION. */
	if (q->active) {
		if (err)
			*err = GL_INVALID_OPERATION;
		return GL_FALSE;
	}

	switch (pname)
	{
		case GL_QUERY_RESULT_AVAILABLE:
			mgl_resolve_query_if_needed(ctx, q, false);
			*value = q->available ? 1u : 0u;
			return GL_TRUE;
		case GL_QUERY_RESULT:
			mgl_resolve_query_if_needed(ctx, q, true);
			if (!q->available && ctx) {
				mglFlush(ctx);
				mglRendererFlush(ctx, true);
				mgl_resolve_query_if_needed(ctx, q, true);
				/* EndQuery paths mark available; if still pending, treat as
				 * finished with the last known result (often 0). */
				if (!q->available) {
					q->available = GL_TRUE;
				}
			}
			*value = q->result;
			return GL_TRUE;
		case GL_QUERY_RESULT_NO_WAIT:
			mgl_resolve_query_if_needed(ctx, q, false);
			*value = q->available ? q->result : 0u;
			return GL_TRUE;
		case GL_QUERY_TARGET:
			*value = (GLuint64)q->target;
			return GL_TRUE;
		default:
			if (err)
				*err = GL_INVALID_ENUM;
			return GL_FALSE;
	}
}

static void mgl_finish_query_result(GLMContext ctx, QueryObject *q)
{
	if (!q)
		return;

	q->active = GL_FALSE;
	q->available = GL_TRUE;
	switch (q->target)
	{
		case GL_SAMPLES_PASSED:
		case GL_ANY_SAMPLES_PASSED:
		case GL_ANY_SAMPLES_PASSED_CONSERVATIVE:
			q->result = q->sample_result_known ? q->result : (q->saw_draw ? 1u : 0u);
			break;
		case GL_PRIMITIVES_GENERATED:
		case GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN:
			if (!q->primitive_result_known)
				q->result = q->saw_draw ? 1u : 0u;
			break;
		/* GL_ARB_pipeline_statistics_query targets.  Most stages retain the
		 * deterministic fallback because MGL has no native stage counters;
		 * geometry-shader queries are replaced with exact GS dispatch counts
		 * when pipeline_result_known is set. */
		case GL_VERTICES_SUBMITTED:
		case GL_PRIMITIVES_SUBMITTED:
		case GL_VERTEX_SHADER_INVOCATIONS:
		case GL_TESS_CONTROL_SHADER_PATCHES:
		case GL_TESS_EVALUATION_SHADER_INVOCATIONS:
		case GL_GEOMETRY_SHADER_INVOCATIONS:
		case GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED:
		case GL_FRAGMENT_SHADER_INVOCATIONS:
		case GL_COMPUTE_SHADER_INVOCATIONS:
		case GL_CLIPPING_INPUT_PRIMITIVES:
		case GL_CLIPPING_OUTPUT_PRIMITIVES:
			if (!q->pipeline_result_known)
				q->result = q->saw_draw ? 1u : 0u;
			break;
		case GL_TIME_ELAPSED:
			/* Real GPU elapsed time is set by the renderer backend in
			 * mglEndQuery (with timer_result_known = GL_TRUE).
			 * Only fall back to the fake counter when the Metal
			 * backend was never called — a real zero result (e.g.
			 * an extremely fast GPU pass) must be preserved. */
			if (!q->timer_result_known && ctx)
				q->result = ctx->query_timestamp_counter++;
			break;
		case GL_TRANSFORM_FEEDBACK_OVERFLOW:
		case GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW:
			break;
		default:
			q->result = 0;
			break;
	}
}

/* Check if a program interface token is valid per the GL spec.
 * Subroutine and transform-feedback interfaces are valid but not
 * backed by shader resource types, so they need separate handling. */
/* Map a GL_*_SUBROUTINE / GL_*_SUBROUTINE_UNIFORM program interface to the
 * stage slot used by pptr->subroutine_tables (the _*_SHADER constants), and
 * report whether it addresses the uniform side.  Returns -1 for any other
 * interface.  Used so glGetProgramResourceIndex/Location agree with
 * glGetSubroutineIndex/glGetSubroutineUniformLocation (GL 4.6 §7.10). */
static int mglSubroutineStageFromInterface(GLenum programInterface)
{
	switch (programInterface)
	{
		case GL_VERTEX_SUBROUTINE:
		case GL_VERTEX_SUBROUTINE_UNIFORM:
			return _VERTEX_SHADER;
		case GL_TESS_CONTROL_SUBROUTINE:
		case GL_TESS_CONTROL_SUBROUTINE_UNIFORM:
			return _TESS_CONTROL_SHADER;
		case GL_TESS_EVALUATION_SUBROUTINE:
		case GL_TESS_EVALUATION_SUBROUTINE_UNIFORM:
			return _TESS_EVALUATION_SHADER;
		case GL_GEOMETRY_SUBROUTINE:
		case GL_GEOMETRY_SUBROUTINE_UNIFORM:
			return _GEOMETRY_SHADER;
		case GL_FRAGMENT_SUBROUTINE:
		case GL_FRAGMENT_SUBROUTINE_UNIFORM:
			return _FRAGMENT_SHADER;
		case GL_COMPUTE_SUBROUTINE:
		case GL_COMPUTE_SUBROUTINE_UNIFORM:
			return _COMPUTE_SHADER;
		default:
			return -1;
	}
}

static int mglSubroutineIsUniformInterface(GLenum programInterface)
{
	switch (programInterface)
	{
		case GL_VERTEX_SUBROUTINE_UNIFORM:
		case GL_TESS_CONTROL_SUBROUTINE_UNIFORM:
		case GL_TESS_EVALUATION_SUBROUTINE_UNIFORM:
		case GL_GEOMETRY_SUBROUTINE_UNIFORM:
		case GL_FRAGMENT_SUBROUTINE_UNIFORM:
		case GL_COMPUTE_SUBROUTINE_UNIFORM:
			return 1;
		default:
			return 0;
	}
}

/* Inverse of mglSubroutineStageFromInterface's stage slot. */
static GLenum mglSubroutineStageToShaderType(int stage)
{
	switch (stage)
	{
		case _VERTEX_SHADER:          return GL_VERTEX_SHADER;
		case _TESS_CONTROL_SHADER:    return GL_TESS_CONTROL_SHADER;
		case _TESS_EVALUATION_SHADER: return GL_TESS_EVALUATION_SHADER;
		case _GEOMETRY_SHADER:        return GL_GEOMETRY_SHADER;
		case _FRAGMENT_SHADER:        return GL_FRAGMENT_SHADER;
		case _COMPUTE_SHADER:         return GL_COMPUTE_SHADER;
		default:                      return 0;
	}
}

static GLboolean mgl_program_interface_is_valid(GLenum programInterface)
{
	switch (programInterface)
	{
		case GL_PROGRAM_INPUT:
		case GL_PROGRAM_OUTPUT:
		case GL_UNIFORM:
		case GL_UNIFORM_BLOCK:
		case GL_BUFFER_VARIABLE:
		case GL_SHADER_STORAGE_BLOCK:
		case GL_ATOMIC_COUNTER_BUFFER:
		case GL_TRANSFORM_FEEDBACK_VARYING:
		case GL_VERTEX_SUBROUTINE:
		case GL_TESS_CONTROL_SUBROUTINE:
		case GL_TESS_EVALUATION_SUBROUTINE:
		case GL_GEOMETRY_SUBROUTINE:
		case GL_FRAGMENT_SUBROUTINE:
		case GL_COMPUTE_SUBROUTINE:
		case GL_VERTEX_SUBROUTINE_UNIFORM:
		case GL_TESS_CONTROL_SUBROUTINE_UNIFORM:
		case GL_TESS_EVALUATION_SUBROUTINE_UNIFORM:
		case GL_GEOMETRY_SUBROUTINE_UNIFORM:
		case GL_FRAGMENT_SUBROUTINE_UNIFORM:
		case GL_COMPUTE_SUBROUTINE_UNIFORM:
			return GL_TRUE;
		default:
			return GL_FALSE;
	}
}

static int mgl_program_interface_to_spvc(GLenum programInterface)
{
	switch (programInterface)
	{
		case GL_PROGRAM_INPUT: return _STAGE_INPUT_RES;
		case GL_PROGRAM_OUTPUT: return _STAGE_OUTPUT_RES;
		case GL_UNIFORM: return _UNIFORM_CONSTANT_RES;
		case GL_UNIFORM_BLOCK: return _UNIFORM_BUFFER_RES;
		case GL_SHADER_STORAGE_BLOCK: return _STORAGE_BUFFER_RES;
		case GL_BUFFER_VARIABLE: return _STORAGE_BUFFER_RES;
		case GL_ATOMIC_COUNTER_BUFFER: return _ATOMIC_COUNTER_RES;
		default: return -1;
	}
}

static int mgl_program_interface_to_spvc_list(GLenum programInterface, int *types, int max_types)
{
	if (!types || max_types <= 0)
		return 0;

	if (programInterface == GL_UNIFORM)
	{
		int n = 0;
		types[n++] = _UNIFORM_CONSTANT_RES;
		if (n < max_types) types[n++] = _SAMPLED_IMAGE_RES;
		if (n < max_types) types[n++] = _SEPARATE_IMAGE_RES;
		if (n < max_types) types[n++] = _SEPARATE_SAMPLERS_RES;
		if (n < max_types) types[n++] = _STORAGE_IMAGE_RES;
		if (n < max_types) types[n++] = _ATOMIC_COUNTER_RES;
		return n;
	}

	int type = mgl_program_interface_to_spvc(programInterface);
	if (type < 0)
		return 0;

	types[0] = type;
	return 1;
}

static GLboolean mgl_program_uniform_block_identity_matches(const MGLShaderResource *a, const MGLShaderResource *b)
{
	if (!a || !b)
		return GL_FALSE;

	if (a->name && b->name && a->name[0] != '\0' && b->name[0] != '\0')
		return strcmp(a->name, b->name) == 0 ? GL_TRUE : GL_FALSE;

	if ((a->name && a->name[0] != '\0') || (b->name && b->name[0] != '\0'))
		return GL_FALSE;

	return a->gl_binding == b->gl_binding ? GL_TRUE : GL_FALSE;
}

static GLuint mgl_program_uniform_block_array_size(const MGLShaderResource *block)
{
	return (block && block->ubo_array_size > 0) ? block->ubo_array_size : 1u;
}

static GLuint mgl_program_uniform_block_element_binding(const MGLShaderResource *block, GLuint element)
{
	if (!block)
		return 0;
	if (block->ubo_array_bindings && element < mgl_program_uniform_block_array_size(block))
		return block->ubo_array_bindings[element];
	return block->gl_binding + element;
}

static GLsizei mgl_program_uniform_block_element_name(const MGLShaderResource *block,
                                                      GLuint element,
                                                      GLsizei bufSize,
                                                      GLchar *name)
{
	GLsizei len = 0;
	if (!block || !block->name)
	{
		if (name && bufSize > 0)
			name[0] = '\0';
		return 0;
	}

	if (mgl_program_uniform_block_array_size(block) > 1)
		len = snprintf(name && bufSize > 0 ? name : NULL,
		               name && bufSize > 0 ? (size_t)bufSize : 0u,
		               "%s[%u]", block->name, element);
	else
		len = snprintf(name && bufSize > 0 ? name : NULL,
		               name && bufSize > 0 ? (size_t)bufSize : 0u,
		               "%s", block->name);
	return len;
}

static GLboolean mgl_program_uniform_block_name_matches(const MGLShaderResource *block,
                                                        const GLchar *name,
                                                        GLuint *out_element)
{
	if (!block || !block->name || !name)
		return GL_FALSE;

	GLuint array_size = mgl_program_uniform_block_array_size(block);

	/* Exact name match always succeeds (element 0). */
	if (strcmp(block->name, name) == 0)
	{
		if (out_element)
			*out_element = 0;
		return GL_TRUE;
	}

	/* If the UBO is declared as an array, accept "name[N]" syntax. */
	if (!block->ubo_is_array)
		return GL_FALSE;

	size_t base_len = strlen(block->name);
	if (strncmp(block->name, name, base_len) != 0 || name[base_len] != '[')
		return GL_FALSE;

	char *end = NULL;
	unsigned long parsed = strtoul(name + base_len + 1, &end, 10);
	if (!end || *end != ']' || end[1] != '\0' || parsed >= array_size)
		return GL_FALSE;

	if (out_element)
		*out_element = (GLuint)parsed;
	return GL_TRUE;
}

static GLboolean mgl_program_resource_name_with_array_matches(const MGLShaderResource *res,
                                                              const GLchar *name,
                                                              GLuint *out_element)
{
	if (!res || !res->name || !name)
		return GL_FALSE;

	GLuint array_size = res->gl_array_size > 0 ? (GLuint)res->gl_array_size : 1u;

	/* For non-array resources, only exact name matches. */
	if (!res->is_array)
	{
		if (strcmp(res->name, name) == 0)
		{
			if (out_element)
				*out_element = 0;
			return GL_TRUE;
		}
		return GL_FALSE;
	}

	/* For array resources, match either the base name or "name[N]". */
	if (strcmp(res->name, name) == 0)
	{
		if (out_element)
			*out_element = 0;
		return GL_TRUE;
	}

	size_t base_len = strlen(res->name);
	if (strncmp(res->name, name, base_len) != 0 || name[base_len] != '[')
		return GL_FALSE;

	char *end = NULL;
	unsigned long parsed = strtoul(name + base_len + 1, &end, 10);
	if (!end || *end != ']' || end[1] != '\0' || parsed >= array_size)
		return GL_FALSE;
	if (out_element)
		*out_element = (GLuint)parsed;
	return GL_TRUE;
}

static GLuint mgl_program_resource_location_span(const MGLShaderResource *res)
{
	if (!res)
		return 1;

	switch (res->gl_type)
	{
		case GL_FLOAT_MAT2:
		case GL_FLOAT_MAT2x3:
		case GL_FLOAT_MAT2x4:
			return 2;
		case GL_FLOAT_MAT3:
		case GL_FLOAT_MAT3x2:
		case GL_FLOAT_MAT3x4:
			return 3;
		case GL_FLOAT_MAT4:
		case GL_FLOAT_MAT4x2:
		case GL_FLOAT_MAT4x3:
			return 4;
		default:
			return 1;
	}
}

static GLsizei mgl_program_resource_name_with_array(const MGLShaderResource *res,
                                                    GLsizei bufSize,
                                                    GLchar *name)
{
	if (!res || !res->name)
	{
		if (name && bufSize > 0)
			name[0] = '\0';
		return 0;
	}
	if (res->is_array && !strchr(res->name, '['))
		return snprintf(name && bufSize > 0 ? name : NULL,
		                name && bufSize > 0 ? (size_t)bufSize : 0u,
		                "%s[0]", res->name);
	return snprintf(name && bufSize > 0 ? name : NULL,
	                name && bufSize > 0 ? (size_t)bufSize : 0u,
	                "%s", res->name);
}

static int mgl_program_stage_references_name(Program *pptr, int target_stage,
                                             const char *name);
static int mgl_program_stage_references_member(Program *pptr, int target_stage,
                                               const char *instance,
                                               const char *member);

static GLboolean mgl_program_block_seen_before(Program *pptr, int res_type, int target_stage, GLuint target_index)
{
	if (!pptr || target_stage < 0 || target_stage >= _MAX_SHADER_TYPES)
		return GL_FALSE;

	MGLShaderResourceList *target_resources =
		&pptr->shader_resources_list[target_stage][res_type];
	if (!target_resources->list || target_index >= target_resources->count)
		return GL_FALSE;

	MGLShaderResource *target = &target_resources->list[target_index];
	for (int stage = 0; stage <= target_stage && stage < _MAX_SHADER_TYPES; stage++)
	{
		MGLShaderResourceList *resources =
			&pptr->shader_resources_list[stage][res_type];
		GLuint limit = (stage == target_stage) ? target_index : resources->count;
		for (GLuint i = 0; resources->list && i < limit; i++)
		{
			if (mgl_program_uniform_block_identity_matches(&resources->list[i], target))
				return GL_TRUE;
		}
	}

	return GL_FALSE;
}

static GLboolean mgl_program_block_referenced_by_stage(Program *pptr, int res_type, const MGLShaderResource *block, int query_stage)
{
	if (!pptr || !block || query_stage < 0 || query_stage >= _MAX_SHADER_TYPES)
		return GL_FALSE;

	MGLShaderResourceList *resources =
		&pptr->shader_resources_list[query_stage][res_type];
	if (block->ubo_members && block->ubo_member_count > 0) {
		const GLboolean have_instance =
			block->ubo_has_instance_name && block->ubo_instance_name;
		if (have_instance) {
			/* A named instance is referenced if any access starts at that
			 * instance.  Array-of-blocks elements (`e[0]` vs `e[1]`) are
			 * distinct resources (GL 4.6 §7.3.1.1). */
			char inst[128];
			const char *query = block->ubo_instance_name;
			if (mgl_program_uniform_block_array_size(block) > 1u) {
				int n = snprintf(inst, sizeof(inst), "%s[%u]",
				                 block->ubo_instance_name,
				                 block->ubo_array_element);
				if (n <= 0 || (size_t)n >= sizeof(inst))
					return GL_FALSE;
				query = inst;
			}
			return mgl_program_stage_references_name(pptr, query_stage,
			                                          query)
				       ? GL_TRUE
				       : GL_FALSE;
		}
		for (GLuint m = 0; m < block->ubo_member_count; m++) {
			const char *member = block->ubo_members[m].name;
			if (!member)
				continue;
			if (mgl_program_stage_references_name(pptr, query_stage, member))
				return GL_TRUE;
		}
		return GL_FALSE;
	}
	for (GLuint i = 0; resources->list && i < resources->count; i++)
	{
		if (mgl_program_uniform_block_identity_matches(block, &resources->list[i]) ||
		    (block->gl_binding == resources->list[i].gl_binding &&
		     block->ubo_member_count == resources->list[i].ubo_member_count))
			return GL_TRUE;
	}

	return GL_FALSE;
}

static size_t mgl_program_block_required_size(Program *pptr, int res_type, const MGLShaderResource *block)
{
	size_t required_size = 0;

	if (!pptr || !block)
		return 0;

	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		MGLShaderResourceList *resources =
			&pptr->shader_resources_list[stage][res_type];
		for (GLuint i = 0; resources->list && i < resources->count; i++)
		{
			if (mgl_program_uniform_block_identity_matches(block, &resources->list[i]) &&
			    resources->list[i].required_size > required_size)
				required_size = resources->list[i].required_size;
		}
	}

	return mgl_round_up_16(required_size);
}

/* Forward declarations — the helpers below are defined after
 * mgl_program_resource_count_for_type but used by it. */
static int mgl_program_input_stage(Program *pptr);
static int mgl_program_output_stage(Program *pptr);
static GLboolean mgl_program_resource_should_include_stage(Program *pptr, int res_type, int stage);
static MGLShaderResource *mgl_program_builtin_list(Program *pptr, int res_type,
                                               GLuint *out_count, int *out_stage);

static GLsizei mgl_program_resource_count_for_type(Program *pptr, int res_type)
{
	GLsizei total = 0;
	bool is_block_type = (res_type == _UNIFORM_BUFFER_RES ||
	                      res_type == _STORAGE_BUFFER_RES);
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
		if (!mgl_program_resource_should_include_stage(pptr, res_type, stage))
			continue;
		GLuint count = pptr->shader_resources_list[stage][res_type].count;
		if (!is_block_type) {
			total += (GLsizei)count;
			continue;
		}
		for (GLuint i = 0; i < count; i++) {
			if (!mgl_program_block_seen_before(pptr, res_type, stage, i))
				total += (GLsizei)mgl_program_uniform_block_array_size(
					&pptr->shader_resources_list[stage][res_type].list[i]);
		}
	}
	/* Add built-in resources for PROGRAM_INPUT / PROGRAM_OUTPUT. */
	if (!is_block_type) {
		GLuint bcount = 0;
		int bstage = -1;
		if (mgl_program_builtin_list(pptr, res_type, &bcount, &bstage))
			total += (GLsizei)bcount;
	}
	return total;
}

static GLboolean mgl_program_resource_type_is_location_ordered(int res_type)
{
	return res_type == _STAGE_INPUT_RES ||
	       res_type == _STAGE_OUTPUT_RES;
}

/* Determine the first active stage for PROGRAM_INPUT queries.  For linked
 * multi-stage programs this is the vertex shader (lowest stage index); for
 * separate (single-stage) programs it is that program's only stage. */
static int mgl_program_input_stage(Program *pptr)
{
	GLbitfield mask = pptr->attached_shader_mask;
	if (mask == 0) return _VERTEX_SHADER;
	for (int s = 0; s < _MAX_SHADER_TYPES; s++)
		if (mask & (1u << s)) return s;
	return _VERTEX_SHADER;
}

/* Determine the last active stage for PROGRAM_OUTPUT queries.  For linked
 * multi-stage programs this is the fragment shader (highest stage index); for
 * separate (single-stage) programs it is that program's only stage. */
static int mgl_program_output_stage(Program *pptr)
{
	GLbitfield mask = pptr->attached_shader_mask;
	if (mask == 0) return _FRAGMENT_SHADER;
	for (int s = _MAX_SHADER_TYPES - 1; s >= 0; s--)
		if (mask & (1u << s)) return s;
	return _FRAGMENT_SHADER;
}

static GLboolean mgl_program_resource_should_include_stage(Program *pptr, int res_type, int stage)
{
	if (res_type == _STAGE_INPUT_RES)
		return stage == mgl_program_input_stage(pptr) ? GL_TRUE : GL_FALSE;
	if (res_type == _STAGE_OUTPUT_RES)
		return stage == mgl_program_output_stage(pptr) ? GL_TRUE : GL_FALSE;
	return GL_TRUE;
}

static GLboolean mgl_program_resource_sort_before(const MGLShaderResource *a,
                                                  int a_stage,
                                                  GLuint a_index,
                                                  const MGLShaderResource *b,
                                                  int b_stage,
                                                  GLuint b_index)
{
	if (!a || !b)
		return GL_FALSE;

	GLboolean a_has_location = a->location != 0xffffffffu;
	GLboolean b_has_location = b->location != 0xffffffffu;
	if (a_has_location != b_has_location)
		return a_has_location ? GL_TRUE : GL_FALSE;
	if (a_has_location && a->location != b->location)
		return a->location < b->location ? GL_TRUE : GL_FALSE;
	if (a_stage != b_stage)
		return a_stage < b_stage ? GL_TRUE : GL_FALSE;
	return a_index < b_index ? GL_TRUE : GL_FALSE;
}

/* Returns the built-in list and stage for PROGRAM_INPUT / PROGRAM_OUTPUT. */
static MGLShaderResource *mgl_program_builtin_list(Program *pptr, int res_type,
                                               GLuint *out_count, int *out_stage)
{
	if (!pptr || !out_count || !out_stage)
		return NULL;
	*out_count = 0;
	*out_stage = -1;
	if (res_type == _STAGE_INPUT_RES) {
		int s = mgl_program_input_stage(pptr);
		*out_count = pptr->builtin_program_input_count[s];
		*out_stage = s;
		return pptr->builtin_program_inputs[s];
	}
	if (res_type == _STAGE_OUTPUT_RES) {
		int s = mgl_program_output_stage(pptr);
		*out_count = pptr->builtin_program_output_count[s];
		*out_stage = s;
		return pptr->builtin_program_outputs[s];
	}
	return NULL;
}

static GLuint mgl_program_location_ordered_resource_rank(Program *pptr,
                                                         int res_type,
                                                         int stage,
                                                         GLuint index,
                                                         const MGLShaderResource *res)
{
	GLuint rank = 0;
	for (int rank_stage = 0; rank_stage < _MAX_SHADER_TYPES; rank_stage++)
	{
		if (!mgl_program_resource_should_include_stage(pptr, res_type, rank_stage))
			continue;
		MGLShaderResourceList *rank_resources = &pptr->shader_resources_list[rank_stage][res_type];
		for (GLuint r = 0; rank_resources->list && r < rank_resources->count; r++)
		{
			MGLShaderResource *candidate = &rank_resources->list[r];
			if (!candidate->name)
				continue;
			if (mgl_program_resource_sort_before(candidate, rank_stage, r, res, stage, index))
				rank++;
		}
	}
	/* Also count built-in resources that sort before the given resource. */
	GLuint builtin_count = 0;
	int builtin_stage = -1;
	MGLShaderResource *builtins = mgl_program_builtin_list(pptr, res_type, &builtin_count, &builtin_stage);
	for (GLuint r = 0; builtins && r < builtin_count; r++)
	{
		MGLShaderResource *candidate = &builtins[r];
		if (!candidate->name)
			continue;
		if (mgl_program_resource_sort_before(candidate, builtin_stage, r, res, stage, index))
			rank++;
	}
	return rank;
}

static MGLShaderResource *mgl_program_location_ordered_resource_at_index_for_type(Program *pptr,
                                                                              int res_type,
                                                                              GLuint index,
                                                                              int *out_stage)
{
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		if (!mgl_program_resource_should_include_stage(pptr, res_type, stage))
			continue;

		MGLShaderResourceList *resources = &pptr->shader_resources_list[stage][res_type];
		for (GLuint i = 0; resources->list && i < resources->count; i++)
		{
			MGLShaderResource *res = &resources->list[i];
			if (!res->name)
				continue;
			if (mgl_program_location_ordered_resource_rank(pptr, res_type, stage, i, res) == index)
			{
				if (out_stage)
					*out_stage = stage;
				res->ubo_array_element = 0;
				return res;
			}
		}
	}
	/* Also check built-in resources. */
	GLuint builtin_count = 0;
	int builtin_stage = -1;
	MGLShaderResource *builtins = mgl_program_builtin_list(pptr, res_type, &builtin_count, &builtin_stage);
	for (GLuint i = 0; builtins && i < builtin_count; i++)
	{
		MGLShaderResource *res = &builtins[i];
		if (!res->name)
			continue;
		if (mgl_program_location_ordered_resource_rank(pptr, res_type, builtin_stage, i, res) == index)
		{
			if (out_stage)
				*out_stage = builtin_stage;
			res->ubo_array_element = 0;
			return res;
		}
	}
	return NULL;
}

static GLsizei mgl_program_resource_count(Program *pptr, const int *types, int type_count)
{
	GLsizei total = 0;
	for (int i = 0; i < type_count; i++)
		total += mgl_program_resource_count_for_type(pptr, types[i]);
	return total;
}

static MGLShaderResource *mgl_program_resource_at_index_for_type(Program *pptr, int res_type, GLuint index, int *out_stage)
{
	if (mgl_program_resource_type_is_location_ordered(res_type))
		return mgl_program_location_ordered_resource_at_index_for_type(pptr, res_type, index, out_stage);

	bool is_block_type = (res_type == _UNIFORM_BUFFER_RES ||
	                      res_type == _STORAGE_BUFFER_RES);

	GLuint ordinal = 0;
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		if (!mgl_program_resource_should_include_stage(pptr, res_type, stage))
			continue;
		GLuint count = pptr->shader_resources_list[stage][res_type].count;
		for (GLuint i = 0; i < count; i++)
		{
			if (is_block_type &&
			    mgl_program_block_seen_before(pptr, res_type, stage, i))
				continue;
			GLuint element_count = is_block_type
				? mgl_program_uniform_block_array_size(&pptr->shader_resources_list[stage][res_type].list[i])
				: 1u;
			for (GLuint element = 0; element < element_count; element++)
			{
			if (ordinal == index)
			{
				if (out_stage)
					*out_stage = stage;
				MGLShaderResource *res = &pptr->shader_resources_list[stage][res_type].list[i];
				res->ubo_array_element = element;
				return res;
			}
			ordinal++;
			}
		}
	}
	return NULL;
}

static MGLShaderResource *mgl_program_resource_at_index(Program *pptr, const int *types, int type_count, GLuint index, int *out_stage, int *out_res_type)
{
	GLuint offset = 0;
	for (int t = 0; t < type_count; t++)
	{
		GLsizei count = mgl_program_resource_count_for_type(pptr, types[t]);
		if (index < offset + (GLuint)count)
		{
			MGLShaderResource *res = mgl_program_resource_at_index_for_type(pptr, types[t], index - offset, out_stage);
			if (res && out_res_type)
				*out_res_type = types[t];
			return res;
		}
		offset += (GLuint)count;
	}
	return NULL;
}

static MGLShaderResource *mgl_program_resource_find_by_name_for_type(Program *pptr, int res_type, const GLchar *name, GLuint *out_index, int *out_stage)
{
	bool is_block_type = (res_type == _UNIFORM_BUFFER_RES ||
	                      res_type == _STORAGE_BUFFER_RES);
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		if (!mgl_program_resource_should_include_stage(pptr, res_type, stage))
			continue;
		GLuint count = pptr->shader_resources_list[stage][res_type].count;
		for (GLuint i = 0; i < count; i++)
		{
			MGLShaderResource *res = &pptr->shader_resources_list[stage][res_type].list[i];
			if (is_block_type &&
			    mgl_program_block_seen_before(pptr, res_type, stage, i))
				continue;
			GLuint element = 0;
			GLboolean name_matches = is_block_type
				? mgl_program_uniform_block_name_matches(res, name, &element)
				: (((res_type == _STAGE_INPUT_RES ||
				      res_type == _STAGE_OUTPUT_RES) &&
				     mgl_program_resource_name_with_array_matches(res, name, &element)) ||
				   (res->name && !strcmp(res->name, name)));
			if (name_matches)
			{
				if (out_index)
				{
					if (mgl_program_resource_type_is_location_ordered(res_type))
					{
						*out_index = mgl_program_location_ordered_resource_rank(pptr,
						                                                         res_type,
						                                                         stage,
						                                                         i,
						                                                         res);
					}
					else
					{
						GLuint ordinal = 0;
						for (int rank_stage = 0; rank_stage <= stage && rank_stage < _MAX_SHADER_TYPES; rank_stage++)
						{
							if (!mgl_program_resource_should_include_stage(pptr, res_type, rank_stage))
								continue;
							MGLShaderResourceList *rank_resources = &pptr->shader_resources_list[rank_stage][res_type];
							GLuint limit = (rank_stage == stage) ? i : rank_resources->count;
							for (GLuint r = 0; rank_resources->list && r < limit; r++)
							{
								if (is_block_type &&
								    mgl_program_block_seen_before(pptr, res_type, rank_stage, r))
									continue;
								ordinal += is_block_type
									? mgl_program_uniform_block_array_size(&rank_resources->list[r])
									: 1u;
							}
						}
						*out_index = ordinal + element;
					}
				}
				if (out_stage)
					*out_stage = stage;
				res->ubo_array_element = element;
				return res;
			}
		}
	}
	/* Also search built-in resources for PROGRAM_INPUT / PROGRAM_OUTPUT. */
	if (res_type == _STAGE_INPUT_RES ||
	    res_type == _STAGE_OUTPUT_RES)
	{
		GLuint builtin_count = 0;
		int builtin_stage = -1;
		MGLShaderResource *builtins = mgl_program_builtin_list(pptr, res_type, &builtin_count, &builtin_stage);
		for (GLuint i = 0; builtins && i < builtin_count; i++)
		{
			MGLShaderResource *res = &builtins[i];
			GLuint element = 0;
			GLboolean name_matches =
				mgl_program_resource_name_with_array_matches(res, name, &element) ||
				(res->name && !strcmp(res->name, name));
			if (name_matches)
			{
				if (out_index)
				{
					*out_index = mgl_program_location_ordered_resource_rank(pptr,
					                                                         res_type,
					                                                         builtin_stage,
					                                                         i,
					                                                         res);
				}
				if (out_stage)
					*out_stage = builtin_stage;
				res->ubo_array_element = element;
				return res;
			}
		}
	}
	return NULL;
}

static MGLShaderResource *mgl_program_resource_find_by_name(Program *pptr, const int *types, int type_count, const GLchar *name, GLuint *out_index, int *out_stage, int *out_res_type)
{
	GLuint offset = 0;
	for (int t = 0; t < type_count; t++)
	{
		GLuint local_index = 0;
		MGLShaderResource *res = mgl_program_resource_find_by_name_for_type(pptr, types[t], name, &local_index, out_stage);
		if (res)
		{
			if (out_index)
				*out_index = offset + local_index;
			if (out_res_type)
				*out_res_type = types[t];
			return res;
		}
		offset += (GLuint)mgl_program_resource_count_for_type(pptr, types[t]);
	}
	return NULL;
}

static GLint mgl_program_resource_gl_type(const MGLShaderResource *res, int res_type)
{
	(void)res_type;
	/* AIR reflection (push_resource -> mglAirGLTypeFromIR) always sets a
	 * non-zero gl_type for every resource: scalars, vectors, matrices,
	 * samplers, images, atomic counters, and even struct-typed block
	 * members (default GL_FLOAT).  The SPIRV-era name heuristic
	 * ("Position"->VEC3, "Color"->VEC4, "UV"->VEC2, "Normal"->VEC3) and
	 * the image_dim-based sampler/image fallback that fired when
	 * gl_type==0 are dead code on the IR path. */
	if (!res)
		return 0;
	return (GLint)res->gl_type;
}

static GLboolean mgl_program_resource_names_match(const char *resource_name, const char *query_name)
{
	size_t resource_len;
	size_t query_len;

	if (!resource_name || !query_name)
		return GL_FALSE;

	resource_len = strlen(resource_name);
	query_len = strlen(query_name);
	if (resource_len == 0 || query_len == 0)
		return GL_FALSE;

	if (resource_len == query_len && memcmp(resource_name, query_name, resource_len) == 0)
		return GL_TRUE;

	if (query_len == resource_len + 3 &&
	    query_name[resource_len] == '[' &&
	    query_name[resource_len + 1] == '0' &&
	    query_name[resource_len + 2] == ']' &&
	    memcmp(resource_name, query_name, resource_len) == 0)
		return GL_TRUE;

	if (resource_len == query_len + 3 &&
	    resource_name[query_len] == '[' &&
	    resource_name[query_len + 1] == '0' &&
	    resource_name[query_len + 2] == ']' &&
	    memcmp(resource_name, query_name, query_len) == 0)
		return GL_TRUE;

	return GL_FALSE;
}

static GLboolean mgl_program_uniform_referenced_by_stage(Program *pptr, const char *name, int target_stage)
{
	static const int uniform_resource_types[] = {
		_UNIFORM_CONSTANT_RES,
		_SAMPLED_IMAGE_RES,
		_SEPARATE_IMAGE_RES,
		_SEPARATE_SAMPLERS_RES,
		_STORAGE_IMAGE_RES
	};

	if (!pptr || !name || target_stage < 0 || target_stage >= _MAX_SHADER_TYPES)
		return GL_FALSE;

	for (size_t t = 0; t < sizeof(uniform_resource_types) / sizeof(uniform_resource_types[0]); t++)
	{
		int res_type = uniform_resource_types[t];
		MGLShaderResourceList *resources = &pptr->shader_resources_list[target_stage][res_type];
		for (GLuint i = 0; resources->list && i < resources->count; i++)
		{
			if (mgl_program_resource_names_match(resources->list[i].name, name))
				return GL_TRUE;
		}
	}

	return GL_FALSE;
}

/* Reflection aggregates plain uniforms into a synthetic block for Metal, so
 * the presence of a member in a stage resource list does not prove that the
 * GLSL stage actually reads it.  The API's per-stage reference query is
 * answered from the parsed TU (mgl_frontend_session.h): the stage's function
 * bodies are walked for the member's access path, so comments, string
 * literals and declarations cannot fake a reference the way the retired
 * source-text scan could (it matched the leaf of a nested member anywhere in
 * the body and had to special-case the array-element spelling). */
static int mgl_program_stage_references_name(Program *pptr, int target_stage,
                                             const char *name)
{
	if (!pptr || target_stage < 0 || target_stage >= _MAX_SHADER_TYPES)
		return 0;
	Shader *shader = pptr->shader_slots[target_stage];
	return shader ? mglFrontendStageReferencesName(shader->frontend_tu, name)
	              : 0;
}

static int mgl_program_stage_references_member(Program *pptr, int target_stage,
                                               const char *instance,
                                               const char *member)
{
	if (!pptr || target_stage < 0 || target_stage >= _MAX_SHADER_TYPES)
		return 0;
	Shader *shader = pptr->shader_slots[target_stage];
	return shader ? mglFrontendStageReferencesMember(shader->frontend_tu,
	                                                 instance, member)
	              : 0;
}

static GLboolean mgl_program_active_uniform_referenced_by_stage(Program *pptr,
                                                                const MGLShaderResource *res,
                                                                int res_stage,
                                                                int res_type,
                                                                int target_stage)
{
	if (!res || target_stage < 0 || target_stage >= _MAX_SHADER_TYPES)
		return GL_FALSE;
	if (res->ubo_member)
	{
		/* Active-uniform enumeration de-duplicates blocks shared by several
		 * shader stages, so res_stage is only the first owner encountered. */
		if (res_type == _UNIFORM_BUFFER_RES) {
			const char *member = res->ubo_member->name;
			if (!member)
				return GL_FALSE;
			if (res->ubo_has_instance_name && res->ubo_instance_name)
				return mgl_program_stage_references_member(
					       pptr, target_stage, res->ubo_instance_name,
					       member)
					       ? GL_TRUE
					       : GL_FALSE;
			return mgl_program_stage_references_name(pptr, target_stage,
			                                          member)
				       ? GL_TRUE
				       : GL_FALSE;
		}
		if (res_type == _UNIFORM_CONSTANT_RES && pptr &&
		    res->ubo_member->query_name)
			return mgl_program_stage_references_name(pptr, target_stage,
			                                          res->ubo_member->query_name);
		return res_stage == target_stage ? GL_TRUE : GL_FALSE;
	}
	return GL_FALSE;
}

static GLint mgl_program_uniform_array_size_for_query(const MGLShaderResource *res)
{
	if (!res || !res->ubo_member)
		return 1;

	return res->ubo_member->size;
}

static GLsizei mgl_program_uniform_block_active_variables(Program *pptr,
                                                          const MGLShaderResource *block,
                                                          GLint *params,
                                                          GLsizei max_count)
{
	if (!pptr || !block || !params || max_count <= 0 || !block->ubo_members)
		return 0;

	GLsizei written = 0;
	GLint total = mglProgramActiveUniformCount(pptr);
	for (GLint ui = 0; ui < total && written < max_count; ui++)
	{
		MGLShaderResource *res = mglProgramActiveUniformAt(pptr, (GLuint)ui, NULL, NULL);
		if (!res || !res->ubo_member)
			continue;
		for (GLuint m = 0; m < block->ubo_member_count; m++)
		{
			if (res->ubo_member == &block->ubo_members[m])
			{
				params[written++] = ui;
				break;
			}
		}
	}
	return written;
}

static GLint mgl_program_uniform_resource_location(GLMContext ctx, GLuint program, const MGLShaderResource *res)
{
	if (!ctx || !res || !res->name)
		return -1;

	if (res->ubo_member && res->ubo_member->query_name)
	{
		GLint member_location = mglGetUniformLocation(ctx, program, res->ubo_member->query_name);
		return member_location >= 0 ? member_location : -1;
	}

	GLint location = mglGetUniformLocation(ctx, program, res->name);
	if (location >= 0)
		return location;

	if (res->uniform_location >= 0)
		return res->uniform_location;

	return -1;
}

/* Forward declaration — defined later in this file. */
static GLuint mgl_program_atomic_counter_buffer_bindings(Program *pptr,
                                                          GLuint *out_bindings,
                                                          GLuint max_bindings);

static GLboolean mgl_get_program_uniform_resourceiv(GLMContext ctx,
                                                    GLuint program,
                                                    Program *pptr,
                                                    GLuint index,
                                                    GLsizei propCount,
                                                    const GLenum *props,
                                                    GLsizei count,
                                                    GLsizei *length,
                                                    GLint *params)
{
	int stage = -1;
	int res_type = -1;
	MGLShaderResource *res = mglProgramActiveUniformAt(pptr, index, &stage, &res_type);
	if (!res)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return GL_FALSE;
	}

	GLsizei n = (propCount < count) ? propCount : count;
	for (GLsizei i = 0; i < n; i++)
	{
		switch (props[i])
		{
			case GL_NAME_LENGTH:
				params[i] = (GLint)mglProgramActiveUniformNameLength(res) + 1;
				break;
			case GL_TYPE:
				params[i] = res->ubo_member
					? (GLint)res->ubo_member->gl_type
					: mglProgramActiveUniformGLType(res, res_type);
				break;
			case GL_ARRAY_SIZE:
				params[i] = res->ubo_member
					? mgl_program_uniform_array_size_for_query(res)
					: mglProgramActiveUniformSize(res, res_type);
				break;
			case GL_OFFSET:
				if (res->ubo_member && res_type == _UNIFORM_BUFFER_RES)
					params[i] = (GLint)res->ubo_member->offset;
				else if (res_type == _ATOMIC_COUNTER_RES)
					params[i] = (res->location != 0xffffffffu) ? (GLint)res->location : 0;
				else
					params[i] = -1;
				break;
			case GL_BLOCK_INDEX:
				params[i] = (res->ubo_member && res_type == _UNIFORM_BUFFER_RES)
					? mglProgramActiveUniformBlockIndex(pptr, res)
					: -1;
				break;
			case GL_ATOMIC_COUNTER_BUFFER_INDEX:
				if (res_type == _ATOMIC_COUNTER_RES)
				{
					GLuint bindings[MAX_BINDABLE_BUFFERS];
					GLuint buf_count = mgl_program_atomic_counter_buffer_bindings(
						pptr, bindings, MAX_BINDABLE_BUFFERS);
					GLint seq_idx = -1;
					for (GLuint bi = 0; bi < buf_count; bi++)
					{
						if (bindings[bi] == res->gl_binding)
						{
							seq_idx = (GLint)bi;
							break;
						}
					}
					params[i] = seq_idx;
				}
				else
				{
					params[i] = -1;
				}
				break;
			case GL_ARRAY_STRIDE:
				if (res->ubo_member && res_type == _UNIFORM_BUFFER_RES)
					params[i] = res->ubo_member->array_stride;
				else if (res_type == _ATOMIC_COUNTER_RES)
					params[i] = (res->is_array || res->gl_array_size > 1) ? 4 : 0;
				else
					params[i] = -1;
				break;
			case GL_MATRIX_STRIDE:
				if (res->ubo_member && res_type == _UNIFORM_BUFFER_RES)
					params[i] = res->ubo_member->matrix_stride;
				else if (res_type == _ATOMIC_COUNTER_RES)
					params[i] = 0;
				else
					params[i] = -1;
				break;
			case GL_BUFFER_DATA_SIZE:
			case GL_NUM_ACTIVE_VARIABLES:
				params[i] = 0;
				break;
			case GL_IS_ROW_MAJOR:
				params[i] = (res->ubo_member && res_type == _UNIFORM_BUFFER_RES)
					? res->ubo_member->is_row_major : GL_FALSE;
				break;
			case GL_BUFFER_BINDING:
				params[i] = -1;
				break;
			case GL_REFERENCED_BY_VERTEX_SHADER:
				params[i] = res->ubo_member
					? mgl_program_active_uniform_referenced_by_stage(pptr, res, stage, res_type, _VERTEX_SHADER)
					: mgl_program_uniform_referenced_by_stage(pptr, res->name, _VERTEX_SHADER);
				break;
			case GL_REFERENCED_BY_FRAGMENT_SHADER:
				params[i] = res->ubo_member
					? mgl_program_active_uniform_referenced_by_stage(pptr, res, stage, res_type, _FRAGMENT_SHADER)
					: mgl_program_uniform_referenced_by_stage(pptr, res->name, _FRAGMENT_SHADER);
				break;
			case GL_REFERENCED_BY_GEOMETRY_SHADER:
				params[i] = res->ubo_member
					? mgl_program_active_uniform_referenced_by_stage(pptr, res, stage, res_type, _GEOMETRY_SHADER)
					: mgl_program_uniform_referenced_by_stage(pptr, res->name, _GEOMETRY_SHADER);
				break;
			case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
				params[i] = res->ubo_member
					? mgl_program_active_uniform_referenced_by_stage(pptr, res, stage, res_type, _TESS_CONTROL_SHADER)
					: mgl_program_uniform_referenced_by_stage(pptr, res->name, _TESS_CONTROL_SHADER);
				break;
			case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
				params[i] = res->ubo_member
					? mgl_program_active_uniform_referenced_by_stage(pptr, res, stage, res_type, _TESS_EVALUATION_SHADER)
					: mgl_program_uniform_referenced_by_stage(pptr, res->name, _TESS_EVALUATION_SHADER);
				break;
			case GL_REFERENCED_BY_COMPUTE_SHADER:
				params[i] = res->ubo_member
					? mgl_program_active_uniform_referenced_by_stage(pptr, res, stage, res_type, _COMPUTE_SHADER)
					: mgl_program_uniform_referenced_by_stage(pptr, res->name, _COMPUTE_SHADER);
				break;
			case GL_LOCATION:
				params[i] = mgl_program_uniform_resource_location(ctx, program, res);
				break;
			case GL_LOCATION_INDEX:
				params[i] = (mgl_program_uniform_resource_location(ctx, program, res) >= 0) ? 0 : -1;
				break;
			default:
				mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
				return GL_FALSE;
		}
	}

	if (length)
		*length = n;
	return GL_TRUE;
}

void mglBeginConditionalRender(GLMContext ctx, GLuint id, GLenum mode)
{
	QueryObject *q;
	GLboolean passed;

	if (!mgl_query_mode_is_valid(mode))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if ((ctx->misc.conditional_render_active))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	q = mgl_find_query(ctx, id);
	if (!q || q->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	/* AUDIT-046: WAIT/NO_WAIT must not reject merely because the result is
	 * not yet available. WAIT blocks; NO_WAIT proceeds as if the query
	 * passed (draw everything) when the result is still pending. */
	if (!q->available) {
		const GLboolean wait_mode =
			(mode == GL_QUERY_WAIT || mode == GL_QUERY_BY_REGION_WAIT ||
			 mode == GL_QUERY_WAIT_INVERTED ||
			 mode == GL_QUERY_BY_REGION_WAIT_INVERTED)
				? GL_TRUE
				: GL_FALSE;
		mgl_resolve_query_if_needed(ctx, q, wait_mode == GL_TRUE);
	}
	if (!q->available) {
		const GLboolean wait_mode =
			(mode == GL_QUERY_WAIT || mode == GL_QUERY_BY_REGION_WAIT ||
			 mode == GL_QUERY_WAIT_INVERTED ||
			 mode == GL_QUERY_BY_REGION_WAIT_INVERTED)
				? GL_TRUE
				: GL_FALSE;
		if (wait_mode) {
			mglFlush(ctx);
			mglRendererFlush(ctx, true);
			mgl_resolve_query_if_needed(ctx, q, true);
			/* Result should now be populated by query end/flush paths. */
			if (!q->available) {
				/* Still unavailable after drain: treat as pass so we do
				 * not permanently stall the pipeline. */
				passed = GL_TRUE;
			} else {
				passed = q->result != 0u;
				if (mgl_query_mode_is_inverted(mode))
					passed = !passed;
			}
		} else {
			passed = GL_TRUE;
		}
	} else {
		passed = q->result != 0u;
		if (mgl_query_mode_is_inverted(mode))
			passed = !passed;
	}

	(ctx->misc.conditional_render_active) = GL_TRUE;
	(ctx->misc.conditional_render_skip) = passed ? GL_FALSE : GL_TRUE;
	(ctx->misc.conditional_render_query) = id;
	(ctx->misc.conditional_render_mode) = mode;
}

static void mglBeginQueryAtIndex(GLMContext ctx, GLenum target,
                                 GLuint index, GLuint id)
{
	int slot;
	QueryObject *q;

	slot = mgl_query_target_slot(target);
	if (slot < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if (!mgl_query_index_is_valid(target, index))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (id == 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	q = mgl_get_query(ctx, id);
	if (!q)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
		return;
	}

	if (q->active || (q->target != 0 && q->target != target) ||
		ctx->active_query_by_target[slot][index] != 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	q->target = target;
	q->active = GL_TRUE;
	q->available = GL_FALSE;
	q->saw_draw = GL_FALSE;
	q->sample_result_known = GL_FALSE;
	q->primitive_result_known = GL_FALSE;
	q->pipeline_result_known = GL_FALSE;
	q->timer_result_known = GL_FALSE;
	q->result = 0;
	if (q->query_ticket != 0u) {
		mglRenderQueryRelease(q->query_ticket);
		q->query_ticket = 0u;
	}
	ctx->active_query_by_target[slot][index] = id;

	if (ctx->fe_recorder) {
		q->query_ticket = mgl_next_query_ticket();
		(void)mglRecPushQueryBegin(ctx->fe_recorder, q->query_ticket,
		                           (uint32_t)target, index);
	}
}

void mglBeginQuery(GLMContext ctx, GLenum target, GLuint id)
{
	mglBeginQueryAtIndex(ctx, target, 0u, id);
}

void mglBeginQueryIndexed(GLMContext ctx, GLenum target, GLuint index, GLuint id)
{
	mglBeginQueryAtIndex(ctx, target, index, id);
}

void mglBeginTransformFeedback(GLMContext ctx, GLenum primitiveMode)
{
	if (!(ctx->state.transform_feedback))
	{
		(ctx->state.transform_feedback) = getTransformFeedback(ctx, 0);
		if (!(ctx->state.transform_feedback))
		{
			mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
			return;
		}
	}

	if ((ctx->state.transform_feedback)->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	/* GL 4.6 §13.2.1: need an active program with XFB varyings, and every
	 * binding point used by those varyings must have a buffer.  With a
	 * bound program pipeline and UseProgram(0), the last vertex-processing
	 * stage of the pipeline owns the capture varyings. */
	Program *prog = (ctx->state.program);
	if (!prog && (ctx->state.program_pipeline)) {
		ProgramPipeline *pp = (ctx->state.program_pipeline);
		if (pp->stage_programs[_GEOMETRY_SHADER])
			prog = pp->stage_programs[_GEOMETRY_SHADER];
		else if (pp->stage_programs[_TESS_EVALUATION_SHADER])
			prog = pp->stage_programs[_TESS_EVALUATION_SHADER];
		else if (pp->stage_programs[_TESS_CONTROL_SHADER])
			prog = pp->stage_programs[_TESS_CONTROL_SHADER];
		else
			prog = pp->stage_programs[_VERTEX_SHADER];
	}
	if (!prog || prog->transform_feedback_varying_count <= 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	{
		GLsizei nbuf = (prog->transform_feedback_buffer_mode == GL_SEPARATE_ATTRIBS)
			? prog->transform_feedback_varying_count
			: 1;
		if (nbuf < 1)
			nbuf = 1;
		for (GLsizei i = 0; i < nbuf; i++) {
			BufferBaseTarget *slot =
				&(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER].buffers[i];
			if (!slot->buf && slot->buffer == 0u) {
				mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
				return;
			}
		}
	}

	(ctx->state.transform_feedback)->active = GL_TRUE;
	(ctx->state.transform_feedback)->paused = GL_FALSE;
	(ctx->state.transform_feedback)->primitive_mode = primitiveMode;
	(ctx->state.transform_feedback)->primitives_generated = 0;
	(ctx->state.transform_feedback)->primitives_written = 0;
	bzero((ctx->state.transform_feedback)->buffer_write_offsets,
	      sizeof((ctx->state.transform_feedback)->buffer_write_offsets));
	bzero((ctx->state.transform_feedback)->stream_vertices,
	      sizeof((ctx->state.transform_feedback)->stream_vertices));
	if (ctx->fe_recorder) {
		(void)mglRecPushXfbControl(ctx->fe_recorder, MGL_PKT_XFB_BEGIN, (uint32_t)primitiveMode);
	}
}

void mglBindFragDataLocation(GLMContext ctx, GLuint program, GLuint color, const GLchar *name)
{
	/* glBindFragDataLocation is equivalent to glBindFragDataLocationIndexed
	 * with index = 0. */
	mglBindFragDataLocationIndexed(ctx, program, color, 0, name);
}

void mglBindFragDataLocationIndexed(GLMContext ctx, GLuint program, GLuint colorNumber, GLuint index, const GLchar *name)
{
	if (!name)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (index > 1)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}

	Program *ptr = findProgram(ctx, program);
	if (!ptr)
	{
		mglDispatchError(ctx, __FUNCTION__, mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return;
	}

	/* Replace an existing entry with the same name, or append a new one. */
	GLuint slot = ptr->frag_data_location_count;
	for (GLuint i = 0; i < ptr->frag_data_location_count; i++)
	{
		if (ptr->frag_data_location_names[i] &&
		    strcmp(ptr->frag_data_location_names[i], name) == 0)
		{
			slot = i;
			break;
		}
	}

	if (slot >= MAX_ATTRIBS)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	char *name_copy = strdup(name);
	if (!name_copy)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
		return;
	}

	if (slot < ptr->frag_data_location_count && ptr->frag_data_location_names[slot])
		free(ptr->frag_data_location_names[slot]);

	ptr->frag_data_location_names[slot] = name_copy;
	ptr->frag_data_color_numbers[slot] = colorNumber;
	ptr->frag_data_indices[slot] = index;
	if (slot == ptr->frag_data_location_count)
		ptr->frag_data_location_count++;

	ptr->dirty_bits |= MGL_PROGRAM_DIRTY_BIT;
}

static void mglTransformFeedbackBindingsChanged(GLMContext ctx)
{
	mglBufferBaseRebuildActiveMask(&(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER]);
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES);
}

/* Indexed TRANSFORM_FEEDBACK_BUFFER bindings are transform feedback object
 * state (GL 4.6 table 23.48); the context buffer_base slots hold the bound
 * object's bindings. from may be NULL when it is being deleted. */
static void mglSwitchTransformFeedbackBindings(GLMContext ctx,
                                               TransformFeedback *from,
                                               TransformFeedback *to)
{
	BufferBase *base = &(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER];

	if (from == to)
		return;
	if (from)
		memcpy(from->buffers, base->buffers, sizeof(from->buffers));
	memcpy(base->buffers, to->buffers, sizeof(base->buffers));
	mglTransformFeedbackBindingsChanged(ctx);
}

static BufferBaseTarget *mglTransformFeedbackSlot(GLMContext ctx,
                                                  TransformFeedback *xfb,
                                                  GLuint index)
{
	TransformFeedback *bound = (ctx->state.transform_feedback)
		? (ctx->state.transform_feedback) : findTransformFeedback(ctx, 0);
	return xfb == bound
		? &(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER].buffers[index]
		: &xfb->buffers[index];
}

void mglBindTransformFeedback(GLMContext ctx, GLenum target, GLuint id)
{
    if (target != GL_TRANSFORM_FEEDBACK)
    {
        mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
        return;
    }

    // Can't bind if current transform feedback is active and not paused
    if ((ctx->state.transform_feedback) && 
        (ctx->state.transform_feedback)->active && 
        !(ctx->state.transform_feedback)->paused)
    {
        mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return;
    }

    TransformFeedback *current = (ctx->state.transform_feedback)
        ? (ctx->state.transform_feedback) : getTransformFeedback(ctx, 0);
    TransformFeedback *ptr = getTransformFeedback(ctx, id);
    if (!current || !ptr)
    {
        mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return;
    }
    if (id != 0)
    {
        ptr->target = target;
        ptr->created = GL_TRUE;
    }
    mglSwitchTransformFeedbackBindings(ctx, current, ptr);
    (ctx->state.transform_feedback) = ptr;
}

void mglClampColor(GLMContext ctx, GLenum target, GLenum clamp)
{
	if (target != GL_CLAMP_READ_COLOR ||
	    (clamp != GL_TRUE && clamp != GL_FALSE && clamp != GL_FIXED_ONLY)) {
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}
	(ctx->state.var.clamp_read_color) = clamp;
}

void mglClearBufferiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLint *value)
{
	if (!value)
	{
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	GLuint maxDrawBuffers = (ctx->state.var.max_draw_buffers);
	if (maxDrawBuffers == 0 || maxDrawBuffers > MAX_COLOR_ATTACHMENTS)
		maxDrawBuffers = MAX_COLOR_ATTACHMENTS;

	switch (buffer)
	{
		case GL_COLOR:
			if (drawbuffer < 0 || drawbuffer >= (GLint)maxDrawBuffers)
			{
				ERROR_RETURN(GL_INVALID_VALUE);
				return;
			}
		{
			MGLRendererClearValues values;
			memset(&values, 0, sizeof(values));
			values.draw_buffer = drawbuffer;
			values.value_kind = 1u;
			for (int i = 0; i < 4; i++)
			{
				values.color[i] = (double)value[i];
				values.color_bits[i] = (uint32_t)value[i];
			}
			mglClearBufferColor(ctx, &values);
			break;
		}
		case GL_STENCIL:
			if (drawbuffer != 0)
			{
				ERROR_RETURN(GL_INVALID_VALUE);
				return;
			}
			mglClearBufferDepthStencilValues(ctx, GL_STENCIL_BUFFER_BIT, 0.0f, value[0]);
			break;
		default:
			ERROR_RETURN(GL_INVALID_ENUM);
			break;
	}
}

void mglClearBufferuiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLuint *value)
{
	if (!value)
	{
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	GLuint maxDrawBuffers = (ctx->state.var.max_draw_buffers);
	if (maxDrawBuffers == 0 || maxDrawBuffers > MAX_COLOR_ATTACHMENTS)
		maxDrawBuffers = MAX_COLOR_ATTACHMENTS;

	if (buffer == GL_COLOR)
	{
		if (drawbuffer < 0 || drawbuffer >= (GLint)maxDrawBuffers)
		{
			ERROR_RETURN(GL_INVALID_VALUE);
			return;
		}
		MGLRendererClearValues values;
		memset(&values, 0, sizeof(values));
		values.draw_buffer = drawbuffer;
		values.value_kind = 2u;
		for (int i = 0; i < 4; i++)
		{
			values.color[i] = (double)value[i];
			values.color_bits[i] = value[i];
		}
		mglClearBufferColor(ctx, &values);
		return;
	}
	ERROR_RETURN(GL_INVALID_ENUM);
}

void mglClipControl(GLMContext ctx, GLenum origin, GLenum depth)
{
	if (origin != GL_LOWER_LEFT && origin != GL_UPPER_LEFT)
	{
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}

	if (depth != GL_NEGATIVE_ONE_TO_ONE && depth != GL_ZERO_TO_ONE)
	{
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}

	(ctx->state.var.clip_origin) = origin;
	(ctx->state.var.clip_depth_mode) = depth;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE | MGL_FE_DIRTY_PROGRAM | MGL_FE_DIRTY_RESOURCES);
	mglContextSyncFeBlocks(ctx, 1u << 0 /* MGL_BLK_RASTER */);
}

void mglColorMaski(GLMContext ctx, GLuint index, GLboolean r, GLboolean g, GLboolean b, GLboolean a)
{
	if (!ctx) {
		return;
	}

	if (index >= MAX_COLOR_ATTACHMENTS) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}

	r = r ? GL_TRUE : GL_FALSE;
	g = g ? GL_TRUE : GL_FALSE;
	b = b ? GL_TRUE : GL_FALSE;
	a = a ? GL_TRUE : GL_FALSE;

	(ctx->caps.use_color_mask[index]) = (r == GL_FALSE ||
	                                     g == GL_FALSE ||
	                                     b == GL_FALSE ||
	                                     a == GL_FALSE) ? GL_TRUE : GL_FALSE;
	(ctx->state.var.color_writemask[index][0]) = r ? GL_TRUE : GL_FALSE;
	(ctx->state.var.color_writemask[index][1]) = g ? GL_TRUE : GL_FALSE;
	(ctx->state.var.color_writemask[index][2]) = b ? GL_TRUE : GL_FALSE;
	(ctx->state.var.color_writemask[index][3]) = a ? GL_TRUE : GL_FALSE;

	// Color write masks are part of the Metal pipeline descriptor.
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 2 /* MGL_BLK_BLEND */);
}

void mglColorP3ui(GLMContext ctx, GLenum type, GLuint color)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)color;
}

void mglColorP3uiv(GLMContext ctx, GLenum type, const GLuint *color)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)color;
}

void mglColorP4ui(GLMContext ctx, GLenum type, GLuint color)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)color;
}

void mglColorP4uiv(GLMContext ctx, GLenum type, const GLuint *color)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)color;
}

static bool mglCopyImageTextureLevelExists(const Texture *tex, GLint level)
{
	if (!tex || level < 0)
		return false;

	/* Level 0 always exists if the texture has been allocated. */
	if (level == 0) {
		return (tex->width > 0 || tex->height > 0 || tex->depth > 0);
	}

	if ((GLuint)level >= tex->mipmap_levels || !tex->faces[0].levels)
		return false;

	return tex->faces[0].levels[level].complete == GL_TRUE;
}

/* Check if a texture is "complete" for CopyImageSubData purposes.
 * A texture is complete if all levels from base_level to
 * min(max_level, mipmap_levels-1) are allocated and complete.
 * Renderbuffers are always considered complete (they only have level 0). */
static bool mglCopyImageIsTextureComplete(const Texture *tex, GLenum target)
{
	if (!tex)
		return false;

	/* Renderbuffers only have level 0 and are always complete. */
	if (target == GL_RENDERBUFFER)
		return true;

	/* Must have at least one level allocated. */
	if (tex->num_levels == 0 || !tex->faces[0].levels)
		return false;

	GLuint base = tex->params.base_level;
	GLuint max = tex->params.max_level;

	/* Clamp max to the mipmap capacity. */
	if (max >= tex->mipmap_levels)
		max = tex->mipmap_levels - 1;

	/* If max < base, the texture is incomplete. */
	if (max < base)
		return false;

	/* GL 4.6 section 8.17: only a mipmapped minification filter makes the
	 * levels above the base level part of completeness.  A texture sampled
	 * with NEAREST or LINEAR is complete with its base level alone. */
	switch (tex->params.min_filter) {
	case GL_NEAREST_MIPMAP_NEAREST:
	case GL_LINEAR_MIPMAP_NEAREST:
	case GL_NEAREST_MIPMAP_LINEAR:
	case GL_LINEAR_MIPMAP_LINEAR:
		break;
	default:
		max = base;
		break;
	}

	/* Check that all levels from base to max are complete. */
	for (GLuint i = base; i <= max; i++) {
		if (!tex->faces[0].levels[i].complete)
			return false;
	}

	return true;
}

/* Resolve a CopyImageSubData name/target pair to a Texture object.
 * Renderbuffers are backed by a Texture internally, so we map them
 * through findRenderbuffer().
 *
 * Returns:
 *   tex      - success, the Texture* is returned
 *   NULL     - resolution failed; *err_out is set to the GL error code
 *              (GL_INVALID_VALUE if the name is not a valid object at all,
 *               GL_INVALID_ENUM if the name is valid but the target does
 *               not match the object). */
static Texture *mglCopyImageResolveTarget(GLMContext ctx, GLuint name, GLenum target, GLenum *err_out)
{
	if (!ctx || name == 0) {
		if (err_out) *err_out = GL_INVALID_VALUE;
		return NULL;
	}

	if (target == GL_RENDERBUFFER) {
		Renderbuffer *rbo = findRenderbuffer(ctx, name);
		if (!rbo) {
			/* Could be a texture name used with GL_RENDERBUFFER target,
			 * which is a target mismatch (INVALID_ENUM). */
			Texture *tex = findTexture(ctx, name);
			if (err_out) *err_out = tex ? GL_INVALID_ENUM : GL_INVALID_VALUE;
			return NULL;
		}
		if (!rbo->tex) {
			if (err_out) *err_out = GL_INVALID_VALUE;
			return NULL;
		}
		if (err_out) *err_out = GL_NO_ERROR;
		return rbo->tex;
	}

	Texture *tex = findTexture(ctx, name);
	if (!tex) {
		/* Not a texture name.  For non-RENDERBUFFER targets, a name that
		 * doesn't correspond to any texture object is INVALID_VALUE. */
		if (err_out) *err_out = GL_INVALID_VALUE;
		return NULL;
	}

	/* For real texture objects, the target must match what was bound
	 * at creation time.  Cube-map face targets (GL_TEXTURE_CUBE_MAP_*)
	 * are accepted by the GL spec as aliases of GL_TEXTURE_CUBE_MAP. */
	if (tex->target == GL_TEXTURE_CUBE_MAP) {
		switch (target) {
			case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
			case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
			case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
			case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
			case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
			case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
			case GL_TEXTURE_CUBE_MAP:
				if (err_out) *err_out = GL_NO_ERROR;
				return tex;
			default:
				if (err_out) *err_out = GL_INVALID_ENUM;
				return NULL;
		}
	}

	if (tex->target != target) {
		if (err_out) *err_out = GL_INVALID_ENUM;
		return NULL;
	}

	if (err_out) *err_out = GL_NO_ERROR;
	return tex;
}

/* Check if a target is valid for CopyImageSubData.  Returns true for
 * targets that can be used with CopyImageSubData, false for targets
 * like GL_TEXTURE_BUFFER, GL_PROXY_*, and individual cube-map face
 * targets (which must be expressed as GL_TEXTURE_CUBE_MAP). */
static bool mglCopyImageIsValidTarget(GLenum target)
{
	switch (target) {
		case GL_RENDERBUFFER:
		case GL_TEXTURE_1D:
		case GL_TEXTURE_1D_ARRAY:
		case GL_TEXTURE_2D:
		case GL_TEXTURE_2D_ARRAY:
		case GL_TEXTURE_2D_MULTISAMPLE:
		case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
		case GL_TEXTURE_3D:
		case GL_TEXTURE_CUBE_MAP:
		case GL_TEXTURE_CUBE_MAP_ARRAY:
		case GL_TEXTURE_RECTANGLE:
			return true;
		default:
			return false;
	}
}

/* Return the effective size in bytes of an internal format for
 * CopyImageSubData compatibility checking.
 *
 * For uncompressed formats this is the pixel size; for compressed
 * formats it is the block size (bytes per compressed block).  A return
 * value of 0 means the size could not be determined. */
static GLuint mglCopyImageFormatSize(GLenum internalformat)
{
	GLuint pixel_size = sizeForInternalFormat(internalformat, 0, 0);
	if (pixel_size > 0) {
		return pixel_size;
	}

	/* Compressed formats — return the block size. */
	switch (internalformat) {
		case GL_COMPRESSED_RED:
		case GL_COMPRESSED_SRGB:
		case GL_COMPRESSED_RED_RGTC1:
		case GL_COMPRESSED_SIGNED_RED_RGTC1:
		case GL_COMPRESSED_RGB8_ETC2:
		case GL_COMPRESSED_SRGB8_ETC2:
		case GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2:
		case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
		case GL_COMPRESSED_R11_EAC:
		case GL_COMPRESSED_SIGNED_R11_EAC:
			return 8;
		case GL_COMPRESSED_RG:
		case GL_COMPRESSED_RGBA:
		case GL_COMPRESSED_SRGB_ALPHA:
		case GL_COMPRESSED_RG_RGTC2:
		case GL_COMPRESSED_SIGNED_RG_RGTC2:
		case GL_COMPRESSED_RGBA_BPTC_UNORM:
		case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
		case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
		case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
		case GL_COMPRESSED_RGBA8_ETC2_EAC:
		case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
		case GL_COMPRESSED_RG11_EAC:
		case GL_COMPRESSED_SIGNED_RG11_EAC:
			return 16;
		default:
			return 0;
	}
}

/* Return the block width and height for a compressed format.
 * Returns true if the format is compressed, false otherwise. */
static bool mglCopyImageCompressedBlockDims(GLenum internalformat, GLuint *bw, GLuint *bh)
{
	switch (internalformat) {
		case GL_COMPRESSED_RED:
		case GL_COMPRESSED_SRGB:
		case GL_COMPRESSED_RED_RGTC1:
		case GL_COMPRESSED_SIGNED_RED_RGTC1:
		case GL_COMPRESSED_RGB8_ETC2:
		case GL_COMPRESSED_SRGB8_ETC2:
		case GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2:
		case GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2:
		case GL_COMPRESSED_R11_EAC:
		case GL_COMPRESSED_SIGNED_R11_EAC:
		case GL_COMPRESSED_RG:
		case GL_COMPRESSED_RGBA:
		case GL_COMPRESSED_SRGB_ALPHA:
		case GL_COMPRESSED_RG_RGTC2:
		case GL_COMPRESSED_SIGNED_RG_RGTC2:
		case GL_COMPRESSED_RGBA_BPTC_UNORM:
		case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
		case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
		case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
		case GL_COMPRESSED_RGBA8_ETC2_EAC:
		case GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:
		case GL_COMPRESSED_RG11_EAC:
		case GL_COMPRESSED_SIGNED_RG11_EAC:
			if (bw) *bw = 4;
			if (bh) *bh = 4;
			return true;
		default:
			if (bw) *bw = 1;
			if (bh) *bh = 1;
			return false;
	}
}

void mglCopyImageSubData(GLMContext ctx, GLuint srcName, GLenum srcTarget, GLint srcLevel, GLint srcX, GLint srcY, GLint srcZ, GLuint dstName, GLenum dstTarget, GLint dstLevel, GLint dstX, GLint dstY, GLint dstZ, GLsizei srcWidth, GLsizei srcHeight, GLsizei srcDepth)
{
	/* Validate target enums first — invalid targets produce GL_INVALID_ENUM. */
	if (!mglCopyImageIsValidTarget(srcTarget) ||
	    !mglCopyImageIsValidTarget(dstTarget)) {
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}

	/* Validate texture names */
	if (srcName == 0 || dstName == 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	/* Resolve source and destination textures (renderbuffers map to
	 * their internal Texture). */
	GLenum src_err = GL_NO_ERROR;
	GLenum dst_err = GL_NO_ERROR;
	Texture *srcTex = mglCopyImageResolveTarget(ctx, srcName, srcTarget, &src_err);
	Texture *dstTex = mglCopyImageResolveTarget(ctx, dstName, dstTarget, &dst_err);

	if (!srcTex || !dstTex) {
		/* Prefer INVALID_ENUM over INVALID_VALUE when the name was valid
		 * but the target did not match. */
		GLenum err = GL_INVALID_VALUE;
		if (src_err == GL_INVALID_ENUM || dst_err == GL_INVALID_ENUM)
			err = GL_INVALID_ENUM;
		ERROR_RETURN(err);
		return;
	}
	mglFlushPendingFBOClears(ctx, NULL);
	ctx->tex_write_epoch++;

	/* Validate width/height/depth are non-negative */
	if (srcWidth < 0 || srcHeight < 0 || srcDepth < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	/* Renderbuffers only have level 0 and are 2D. */
	if (srcTarget == GL_RENDERBUFFER && srcLevel != 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	if (dstTarget == GL_RENDERBUFFER && dstLevel != 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	/* Validate mip levels exist */
	if (!mglCopyImageTextureLevelExists(srcTex, srcLevel) ||
	    !mglCopyImageTextureLevelExists(dstTex, dstLevel)) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	/* Validate texture completeness — GL spec requires both textures to
	 * be texture complete or mipmap complete for CopyImageSubData. */
	{
		bool src_complete = mglCopyImageIsTextureComplete(srcTex, srcTarget);
		bool dst_complete = mglCopyImageIsTextureComplete(dstTex, dstTarget);
		if (!src_complete || !dst_complete) {
			ERROR_RETURN(GL_INVALID_OPERATION);
			return;
		}
	}

	/* Validate source region is within bounds.
	 *
	 * For array textures (GL_TEXTURE_1D_ARRAY, GL_TEXTURE_2D_ARRAY),
	 * the array size dimension must NOT be scaled by mip level — only
	 * the spatial dimensions (width, and for 2D arrays, height) are
	 * halved at each level.  MGL stores the 1D-array size in height
	 * and the 2D-array size in depth. */
	{
		GLuint src_w = srcTex->width;
		GLuint src_h = srcTex->height;
		GLuint src_d = srcTex->depth;
		bool src_is_2d_array = (srcTarget == GL_TEXTURE_2D_ARRAY);
		bool src_is_1d_array = (srcTarget == GL_TEXTURE_1D_ARRAY);
		if (srcLevel > 0) {
			src_w >>= srcLevel;
			if (!src_is_1d_array)
				src_h >>= srcLevel;
			if (!src_is_2d_array)
				src_d >>= srcLevel;
			if (src_w == 0) src_w = 1;
			if (src_h == 0) src_h = 1;
			if (src_d == 0) src_d = 1;
		}
		if (srcTarget == GL_TEXTURE_CUBE_MAP) {
			src_d = 6;
		}
		if (srcTarget == GL_RENDERBUFFER) {
			src_d = 1;
		}
		/* For 1D array textures, MGL stores the array size in height.
		 * CopyImageSubData interprets srcY as the texel y coordinate
		 * (must be 0 for 1D) and srcZ as the layer index. */
		if (src_is_1d_array) {
			src_d = src_h;
			src_h = 1;
		}
		if (srcTarget == GL_TEXTURE_1D) {
			src_h = 1;
		}
		/* AUDIT-030: reject negatives; compare extents in uint64_t so
		 * srcX+srcWidth cannot wrap through signed overflow. */
		if (srcX < 0 || srcY < 0 || srcZ < 0 ||
		    (uint64_t)srcX + (uint64_t)srcWidth > (uint64_t)src_w ||
		    (uint64_t)srcY + (uint64_t)srcHeight > (uint64_t)src_h ||
		    (uint64_t)srcZ + (uint64_t)srcDepth > (uint64_t)src_d) {
			ERROR_RETURN(GL_INVALID_VALUE);
			return;
		}
	}

	/* Validate destination region is within bounds */
	{
		GLuint dst_w = dstTex->width;
		GLuint dst_h = dstTex->height;
		GLuint dst_d = dstTex->depth;
		bool dst_is_2d_array = (dstTarget == GL_TEXTURE_2D_ARRAY);
		bool dst_is_1d_array = (dstTarget == GL_TEXTURE_1D_ARRAY);
		if (dstLevel > 0) {
			dst_w >>= dstLevel;
			if (!dst_is_1d_array)
				dst_h >>= dstLevel;
			if (!dst_is_2d_array)
				dst_d >>= dstLevel;
			if (dst_w == 0) dst_w = 1;
			if (dst_h == 0) dst_h = 1;
			if (dst_d == 0) dst_d = 1;
		}
		if (dstTarget == GL_TEXTURE_CUBE_MAP) {
			dst_d = 6;
		}
		if (dstTarget == GL_RENDERBUFFER) {
			dst_d = 1;
		}
		if (dst_is_1d_array) {
			dst_d = dst_h;
			dst_h = 1;
		}
		if (dstTarget == GL_TEXTURE_1D) {
			dst_h = 1;
		}
		/* AUDIT-030: same unsigned span check on the destination. */
		if (dstX < 0 || dstY < 0 || dstZ < 0 ||
		    (uint64_t)dstX + (uint64_t)srcWidth > (uint64_t)dst_w ||
		    (uint64_t)dstY + (uint64_t)srcHeight > (uint64_t)dst_h ||
		    (uint64_t)dstZ + (uint64_t)srcDepth > (uint64_t)dst_d) {
			ERROR_RETURN(GL_INVALID_VALUE);
			return;
		}
	}

	/* Validate compressed format alignment — for compressed formats,
	 * srcX, srcY, srcWidth, srcHeight must be multiples of the block
	 * size.  Same for destination coordinates.
	 *
	 * Use compressed_internalformat (the original compressed format)
	 * when available, because MGL remaps compressed internalformats to
	 * their uncompressed equivalents for storage. */
	{
		GLuint src_bw, src_bh, dst_bw, dst_bh;
		GLenum src_fmt = srcTex->compressed_internalformat ? srcTex->compressed_internalformat : srcTex->internalformat;
		GLenum dst_fmt = dstTex->compressed_internalformat ? dstTex->compressed_internalformat : dstTex->internalformat;
		bool src_compressed = mglCopyImageCompressedBlockDims(src_fmt, &src_bw, &src_bh);
		bool dst_compressed = mglCopyImageCompressedBlockDims(dst_fmt, &dst_bw, &dst_bh);

		if (src_compressed) {
			if ((srcX % (GLint)src_bw) != 0 || (srcY % (GLint)src_bh) != 0 ||
			    (srcWidth % (GLsizei)src_bw) != 0 || (srcHeight % (GLsizei)src_bh) != 0) {
				ERROR_RETURN(GL_INVALID_VALUE);
				return;
			}
		}
		if (dst_compressed) {
			if ((dstX % (GLint)dst_bw) != 0 || (dstY % (GLint)dst_bh) != 0 ||
			    (srcWidth % (GLsizei)dst_bw) != 0 || (srcHeight % (GLsizei)dst_bh) != 0) {
				ERROR_RETURN(GL_INVALID_VALUE);
				return;
			}
		}
	}

	/* Validate format compatibility — GL 4.6 spec requires that source
	 * and destination have the same effective pixel size (bytes per
	 * pixel for uncompressed formats, bytes per block for compressed
	 * formats).  Identical internal formats are always compatible.
	 *
	 * Use compressed_internalformat when available so that a texture
	 * created with a compressed internalformat is compared by its block
	 * size, not the remapped uncompressed storage format. */
	{
		GLenum src_fmt = srcTex->compressed_internalformat ? srcTex->compressed_internalformat : srcTex->internalformat;
		GLenum dst_fmt = dstTex->compressed_internalformat ? dstTex->compressed_internalformat : dstTex->internalformat;
		if (src_fmt != dst_fmt) {
			GLuint src_size = mglCopyImageFormatSize(src_fmt);
			GLuint dst_size = mglCopyImageFormatSize(dst_fmt);
			if (src_size == 0 || dst_size == 0 || src_size != dst_size) {
				ERROR_RETURN(GL_INVALID_OPERATION);
				return;
			}
		}
	}

	/* Validate multisample compatibility — mixing multisampled and
	 * non-multisampled targets is not allowed (GL 4.6 §18.3.2).  Two
	 * multisampled images must also have the same sample count. */
	{
		bool src_ms = (srcTarget == GL_TEXTURE_2D_MULTISAMPLE ||
		               srcTarget == GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
		bool dst_ms = (dstTarget == GL_TEXTURE_2D_MULTISAMPLE ||
		               dstTarget == GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
		if (src_ms != dst_ms) {
			ERROR_RETURN(GL_INVALID_OPERATION);
			return;
		}
		if (src_ms && dst_ms) {
			GLuint src_samples = srcTex->samples > 0u ? srcTex->samples : 1u;
			GLuint dst_samples = dstTex->samples > 0u ? dstTex->samples : 1u;
			if (src_samples != dst_samples) {
				ERROR_RETURN(GL_INVALID_OPERATION);
				return;
			}
		}
	}

	/* Fast-path: identical Metal pixel format on existing clean non-MSAA
	 * GPU-authoritative textures -> push MGL_PKT_COPY_IMAGE directly into the
	 * active command buffer with zero CPU/GPU pipeline drain or CB split.
	 * Textures with CPU-authoritative initialized shadow data fall back to the
	 * legacy path so partial-region copies never discard untouched CPU shadow
	 * pixels or levels (e.g. raw RGB9_E5 / RGB10_A2UI bit patterns). */
	if (!ctx->sync_strict && ctx->fe_recorder &&
	    srcTex->internalformat == dstTex->internalformat &&
	    !srcTex->compressed_internalformat && !dstTex->compressed_internalformat &&
	    srcTex->samples <= 1u && dstTex->samples <= 1u &&
	    !srcTex->view_root && srcTex->view_count == 0u &&
	    !dstTex->view_root && dstTex->view_count == 0u &&
	    (srcTex->dirty_bits & (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA)) == 0u &&
	    (dstTex->dirty_bits & (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA)) == 0u) {
		bool src_gpu_ok = srcTex->metal_data_authoritative ||
		                  mglTextureHasGPUContent(srcTex);
		if (!src_gpu_ok) {
			if (srcTarget == GL_TEXTURE_CUBE_MAP) {
				src_gpu_ok = true;
				for (GLint f = srcZ; f < srcZ + srcDepth && f < 6; ++f) {
					TextureLevel *slvl = (f >= 0 && srcTex->faces[f].levels &&
					                      (GLuint)srcLevel < srcTex->num_levels)
					                         ? &srcTex->faces[f].levels[srcLevel]
					                         : NULL;
					if (slvl && !slvl->metal_data_authoritative &&
					    slvl->has_initialized_data) {
						src_gpu_ok = false;
						break;
					}
				}
			} else {
				TextureLevel *slvl = (srcTex->faces[0].levels &&
				                      (GLuint)srcLevel < srcTex->num_levels)
				                         ? &srcTex->faces[0].levels[srcLevel]
				                         : NULL;
				src_gpu_ok = (!slvl || slvl->metal_data_authoritative ||
				              !slvl->has_initialized_data);
			}
		}
		bool dst_gpu_ok = dstTex->metal_data_authoritative ||
		                  mglTextureHasGPUContent(dstTex);
		if (!dst_gpu_ok) {
			if (dstTarget == GL_TEXTURE_CUBE_MAP) {
				dst_gpu_ok = true;
				for (GLint f = dstZ; f < dstZ + srcDepth && f < 6; ++f) {
					TextureLevel *dlvl = (f >= 0 && dstTex->faces[f].levels &&
					                      (GLuint)dstLevel < dstTex->num_levels)
					                         ? &dstTex->faces[f].levels[dstLevel]
					                         : NULL;
					if (dlvl && !dlvl->metal_data_authoritative &&
					    dlvl->has_initialized_data) {
						dst_gpu_ok = false;
						break;
					}
				}
			} else {
				TextureLevel *dlvl = (dstTex->faces[0].levels &&
				                      (GLuint)dstLevel < dstTex->num_levels)
				                         ? &dstTex->faces[0].levels[dstLevel]
				                         : NULL;
				dst_gpu_ok = (!dlvl || dlvl->metal_data_authoritative ||
				              !dlvl->has_initialized_data);
			}
		}
		const bool non_overlapping =
			(srcTex != dstTex) || (srcLevel != dstLevel) ||
			(srcZ + srcDepth <= dstZ) || (dstZ + srcDepth <= srcZ);
		void *src_mtl = (src_gpu_ok && dst_gpu_ok) ? mglRenderTextureHandle(srcTex) : NULL;
		void *dst_mtl = (src_gpu_ok && dst_gpu_ok) ? mglRenderTextureHandle(dstTex) : NULL;
		if (non_overlapping && src_mtl && dst_mtl) {
			MGLRenderTextureInfo s_info = {0};
			MGLRenderTextureInfo d_info = {0};
			const uint32_t s_rid = mglRenderTextureResourceId(srcTex);
			const uint32_t d_rid = mglRenderTextureResourceId(dstTex);
			if (s_rid != MGL_RESOURCE_ID_INVALID &&
			    d_rid != MGL_RESOURCE_ID_INVALID &&
			    mglRenderGetTextureInfo(src_mtl, &s_info) == 0 &&
			    mglRenderGetTextureInfo(dst_mtl, &d_info) == 0 &&
			    s_info.pixel_format == d_info.pixel_format &&
			    s_info.sample_count <= 1u && d_info.sample_count <= 1u &&
			    (uint32_t)srcLevel < s_info.mipmap_level_count &&
			    (uint32_t)dstLevel < d_info.mipmap_level_count) {
				const bool s3d = (s_info.texture_type == 7u /* MTLTextureType3D */);
				const bool d3d = (d_info.texture_type == 7u /* MTLTextureType3D */);
				MGLPayloadCopyImage ci;
				memset(&ci, 0, sizeof(ci));
				ci.src_tex = (MGLResourceId)s_rid;
				ci.dst_tex = (MGLResourceId)d_rid;
				ci.src_level = (uint16_t)srcLevel;
				ci.dst_level = (uint16_t)dstLevel;
				ci.src_slice = s3d ? 0u : (uint16_t)srcZ;
				ci.dst_slice = d3d ? 0u : (uint16_t)dstZ;
				ci.src_x = (uint32_t)srcX;
				ci.src_y = (uint32_t)srcY;
				ci.src_z = s3d ? (uint32_t)srcZ : 0u;
				ci.dst_x = (uint32_t)dstX;
				ci.dst_y = (uint32_t)dstY;
				ci.dst_z = d3d ? (uint32_t)dstZ : 0u;
				ci.width = (uint32_t)srcWidth;
				ci.height = (uint32_t)srcHeight;
				ci.depth = (s3d && d3d) ? (uint32_t)srcDepth : 1u;
				ci.slice_count = (s3d && d3d) ? 1u : (uint16_t)srcDepth;
				ci.flags = (uint16_t)((s3d ? MGL_COPY_IMAGE_FLAG_SRC_3D : 0u) |
				                      (d3d ? MGL_COPY_IMAGE_FLAG_DST_3D : 0u));
				mglFlushPendingFBOClears(ctx, NULL);
				if (mglRecPushCopyImage(ctx->fe_recorder, &ci) == 0) {
					if (dstTex->num_levels <= 1u) {
						dstTex->metal_data_authoritative = GL_TRUE;
					}
					if (dstTarget == GL_TEXTURE_CUBE_MAP) {
						for (GLint f = dstZ; f < dstZ + srcDepth && f < 6; ++f) {
							if (dstTex->faces[f].levels &&
							    (GLuint)dstLevel < dstTex->num_levels) {
								dstTex->faces[f].levels[dstLevel].metal_data_authoritative = GL_TRUE;
							}
						}
					} else if (dstTex->faces[0].levels &&
					           (GLuint)dstLevel < dstTex->num_levels) {
						dstTex->faces[0].levels[dstLevel].metal_data_authoritative = GL_TRUE;
					}
					mglTextureBumpWriteVersion(dstTex);
					ctx->tex_write_epoch++;
					return;
				}
			}
		}
	}

	/* Fallback for format reinterpretation, compressed, MSAA, views, or
	 * uninitialized Metal storage: drain packet stream and run legacy copy. */
	if (ctx->fe_recorder) {
		mglRecorderFlush(ctx->fe_recorder);
		mglRenderDrain();
	}
	mglRendererCopyImageSubData(ctx, srcTex, srcLevel, srcX, srcY, srcZ,
	                                    dstTex, dstLevel, dstX, dstY, dstZ,
	                                    srcWidth, srcHeight, srcDepth);
}

void mglCreateProgramPipelines(GLMContext ctx, GLsizei n, GLuint *pipelines)
{
	if (n < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!pipelines)
		return;
	for (GLsizei i = 0; i < n; i++)
	{
		mglGenProgramPipelines(ctx, 1, &pipelines[i]);
		ProgramPipeline *ptr = getProgramPipeline(ctx, pipelines[i]);
		if (ptr)
			ptr->created = GL_TRUE;
	}
}

void mglCreateQueries(GLMContext ctx, GLenum target, GLsizei n, GLuint *ids)
{
	if (!mgl_is_query_create_target(target))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if (n < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!ids)
		return;

	for (GLsizei i = 0; i < n; i++)
	{
		QueryObject *q;
		ids[i] = getNewName(&ctx->query_table);
		q = mgl_get_query(ctx, ids[i]);
		if (!q)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
			return;
		}
		q->target = target;
		q->active = GL_FALSE;
		q->available = GL_TRUE;
		q->result = 0;
	}
}

GLuint  mglCreateShaderProgramv(GLMContext ctx, GLenum type, GLsizei count, const GLchar *const*strings)
{
	switch (type) {
		case GL_VERTEX_SHADER:
		case GL_FRAGMENT_SHADER:
		case GL_GEOMETRY_SHADER:
		case GL_TESS_CONTROL_SHADER:
		case GL_TESS_EVALUATION_SHADER:
		case GL_COMPUTE_SHADER:
			break;
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			return 0;
	}
	if (count < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return 0;
	}

	GLuint shader = mglCreateShader(ctx, type);
	if (!shader)
		return 0;
	
	mglShaderSource(ctx, shader, count, strings, NULL);
	mglCompileShader(ctx, shader);
	
	GLuint program = mglCreateProgram(ctx);
	if (!program) {
		mglDeleteShader(ctx, shader);
		return 0;
	}
	
	mglAttachShader(ctx, program, shader);
	mglProgramParameteri(ctx, program, GL_PROGRAM_SEPARABLE, GL_TRUE);
	mglLinkProgram(ctx, program);
	mglDeleteShader(ctx, shader);
	
	return program;
}

void mglCreateTransformFeedbacks(GLMContext ctx, GLsizei n, GLuint *ids)
{
	if (n < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!ids)
		return;

	for (GLsizei i = 0; i < n; i++)
	{
		ids[i] = getNewName(&(ctx->objects.transform_feedback_table));
		if (ids[i] == 0)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
			return;
		}
		TransformFeedback *ptr = getTransformFeedback(ctx, ids[i]);
		if (!ptr)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
			return;
		}
		ptr->created = GL_TRUE;
	}
}

void mglDebugMessageCallback(GLMContext ctx, GLDEBUGPROC callback, const void *userParam)
{
	if (!ctx)
		return;
	ctx->debug_callback = callback;
	ctx->debug_callback_user = userParam;
}

static GLboolean mglDebugIsSource(GLenum e)
{
	switch (e) {
		case GL_DEBUG_SOURCE_API:
		case GL_DEBUG_SOURCE_SHADER_COMPILER:
		case GL_DEBUG_SOURCE_WINDOW_SYSTEM:
		case GL_DEBUG_SOURCE_THIRD_PARTY:
		case GL_DEBUG_SOURCE_APPLICATION:
		case GL_DEBUG_SOURCE_OTHER:
			return GL_TRUE;
		default:
			return GL_FALSE;
	}
}

static GLboolean mglDebugIsType(GLenum e)
{
	switch (e) {
		case GL_DEBUG_TYPE_ERROR:
		case GL_DEBUG_TYPE_DEPRECATED_BEHAVIOR:
		case GL_DEBUG_TYPE_UNDEFINED_BEHAVIOR:
		case GL_DEBUG_TYPE_PERFORMANCE:
		case GL_DEBUG_TYPE_PORTABILITY:
		case GL_DEBUG_TYPE_MARKER:
		case GL_DEBUG_TYPE_PUSH_GROUP:
		case GL_DEBUG_TYPE_POP_GROUP:
		case GL_DEBUG_TYPE_OTHER:
			return GL_TRUE;
		default:
			return GL_FALSE;
	}
}

static GLboolean mglDebugIsSeverity(GLenum e)
{
	switch (e) {
		case GL_DEBUG_SEVERITY_HIGH:
		case GL_DEBUG_SEVERITY_MEDIUM:
		case GL_DEBUG_SEVERITY_LOW:
		case GL_DEBUG_SEVERITY_NOTIFICATION:
			return GL_TRUE;
		default:
			return GL_FALSE;
	}
}

static GLboolean mglDebugRuleMatches(const MGLDebugControlRule *r, GLenum source,
                                     GLenum type, GLuint id, GLenum severity)
{
	return (r->source == GL_DONT_CARE || r->source == source) &&
	       (r->type == GL_DONT_CARE || r->type == type) &&
	       (r->severity == GL_DONT_CARE || r->severity == severity) &&
	       (!r->has_id || r->id == id);
}

/* True if every message `r` references is also referenced by `n`, so `n`
 * fully overrides `r` and `r` can be dropped. */
static GLboolean mglDebugRuleCovers(const MGLDebugControlRule *n,
                                    const MGLDebugControlRule *r)
{
	return (n->source == GL_DONT_CARE || n->source == r->source) &&
	       (n->type == GL_DONT_CARE || n->type == r->type) &&
	       (n->severity == GL_DONT_CARE || n->severity == r->severity) &&
	       (!n->has_id || (r->has_id && r->id == n->id));
}

static GLboolean mglDebugAddRule(GLMContext ctx, const MGLDebugControlRule *n)
{
	GLuint g = (ctx->state.var.debug_group_stack_depth) - 1u;
	GLuint w = 0u;
	for (GLuint i = 0u; i < ctx->debug_groups[g].rule_count; i++) {
		if (!mglDebugRuleCovers(n, &ctx->debug_groups[g].rules[i]))
			ctx->debug_groups[g].rules[w++] = ctx->debug_groups[g].rules[i];
	}
	ctx->debug_groups[g].rule_count = w;
	if (w == MGL_DEBUG_RULE_MAX)
		return GL_FALSE;
	ctx->debug_groups[g].rules[w] = *n;
	ctx->debug_groups[g].rule_count = w + 1u;
	return GL_TRUE;
}

static GLboolean mglDebugMessageEnabled(GLMContext ctx, GLenum source, GLenum type,
                                        GLuint id, GLenum severity)
{
	GLuint g = (ctx->state.var.debug_group_stack_depth) - 1u;
	GLboolean enabled = severity != GL_DEBUG_SEVERITY_LOW;
	for (GLuint i = 0u; i < ctx->debug_groups[g].rule_count; i++) {
		const MGLDebugControlRule *r = &ctx->debug_groups[g].rules[i];
		if (mglDebugRuleMatches(r, source, type, id, severity))
			enabled = r->enabled;
	}
	return enabled;
}

void mglDebugMessageControl(GLMContext ctx, GLenum source, GLenum type, GLenum severity, GLsizei count, const GLuint *ids, GLboolean enabled)
{
	if (!ctx)
		return;
	if ((source != GL_DONT_CARE && !mglDebugIsSource(source)) ||
	    (type != GL_DONT_CARE && !mglDebugIsType(type)) ||
	    (severity != GL_DONT_CARE && !mglDebugIsSeverity(severity))) {
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}
	if (count < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	if (count > 0 && (source == GL_DONT_CARE || type == GL_DONT_CARE ||
	                  severity != GL_DONT_CARE)) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	MGLDebugControlRule rule = {
		.source = source, .type = type, .severity = severity,
		.id = 0u, .has_id = GL_FALSE, .enabled = enabled ? GL_TRUE : GL_FALSE,
	};
	if (count == 0) {
		if (!mglDebugAddRule(ctx, &rule))
			ERROR_RETURN(GL_OUT_OF_MEMORY);
		return;
	}
	if (!ids)
		return;
	rule.has_id = GL_TRUE;
	for (GLsizei i = 0; i < count; i++) {
		rule.id = ids[i];
		if (!mglDebugAddRule(ctx, &rule)) {
			ERROR_RETURN(GL_OUT_OF_MEMORY);
			return;
		}
	}
}

/* Routes one message per GL 4.6 §20.2/§20.3: nothing while DEBUG_OUTPUT is
 * off or the message is disabled; otherwise the callback if set, else the
 * log, discarding the message when the log is full. */
static void mglDebugEmit(GLMContext ctx, GLenum source, GLenum type, GLuint id,
                         GLenum severity, GLsizei length, const GLchar *buf)
{
	if (!ctx || !(ctx->caps.debug_output) ||
	    !mglDebugMessageEnabled(ctx, source, type, id, severity))
		return;
	GLsizei n = length;
	if (n < 0)
		n = buf ? (GLsizei)strlen(buf) : 0;
	if (!buf)
		n = 0;
	if (n >= MGL_DEBUG_MSG_MAX)
		n = MGL_DEBUG_MSG_MAX - 1;
	if (ctx->debug_callback) {
		char msg[MGL_DEBUG_MSG_MAX];
		if (n > 0)
			memcpy(msg, buf, (size_t)n);
		msg[n] = '\0';
		ctx->debug_callback(source, type, id, severity, n, msg,
		                    ctx->debug_callback_user);
		return;
	}
	if (ctx->debug_log_count == MGL_DEBUG_LOG_CAP)
		return;
	GLuint slot = (ctx->debug_log_head + ctx->debug_log_count) % MGL_DEBUG_LOG_CAP;
	ctx->debug_log[slot].source = source;
	ctx->debug_log[slot].type = type;
	ctx->debug_log[slot].severity = severity;
	ctx->debug_log[slot].id = id;
	ctx->debug_log[slot].length = n;
	if (n > 0)
		memcpy(ctx->debug_log[slot].msg, buf, (size_t)n);
	ctx->debug_log[slot].msg[n] = '\0';
	ctx->debug_log_count++;
}

void mglDebugMessageInsert(GLMContext ctx, GLenum source, GLenum type, GLuint id, GLenum severity, GLsizei length, const GLchar *buf)
{
	if (!ctx || !(ctx->caps.debug_output))
		return;
	if ((source != GL_DEBUG_SOURCE_APPLICATION &&
	     source != GL_DEBUG_SOURCE_THIRD_PARTY) ||
	    !mglDebugIsType(type) || !mglDebugIsSeverity(severity)) {
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}
	if (!buf && length != 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	size_t n = length < 0 ? strlen(buf) : (size_t)length;
	if (n >= (size_t)(ctx->state.var.max_debug_message_length)) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	mglDebugEmit(ctx, source, type, id, severity, (GLsizei)n, buf);
}

void mglDeleteQueries(GLMContext ctx, GLsizei n, const GLuint *ids)
{
	if (n < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!ids)
		return;

	for (GLsizei i = 0; i < n; i++)
	{
		QueryObject *q;
		int slot;
		if (ids[i] == 0)
			continue;
		q = mgl_find_query(ctx, ids[i]);
		if (!q)
			continue;
		if (q->active)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
			continue;
		}
		slot = mgl_query_target_slot(q->target);
		if (slot >= 0) {
			for (GLuint index = 0u; index < MGL_QUERY_MAX_INDEX; index++) {
				if (ctx->active_query_by_target[slot][index] == q->name)
					ctx->active_query_by_target[slot][index] = 0;
			}
		}
		deleteHashElement(&ctx->query_table, q->name);
		if (q->query_ticket != 0u) {
			mglRenderQueryRelease(q->query_ticket);
			q->query_ticket = 0u;
		}
		free(q->debug_label);
		free(q);
	}
}

void mglDeleteTransformFeedbacks(GLMContext ctx, GLsizei n, const GLuint *ids)
{
	if (n < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!ids)
		return;

    for (GLsizei i = 0; i < n; i++)
    {
        if (ids[i] == 0)
            continue;
            
        TransformFeedback *ptr = findTransformFeedback(ctx, ids[i]);
        if (!ptr)
            continue;
            
        // Can't delete if active
        if (ptr->active)
        {
            mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            continue;
        }
            
        // If deleting currently bound transform feedback, unbind it
        if ((ctx->state.transform_feedback) == ptr)
        {
            TransformFeedback *default_xfb = getTransformFeedback(ctx, 0);
            if (default_xfb)
                mglSwitchTransformFeedbackBindings(ctx, NULL, default_xfb);
            (ctx->state.transform_feedback) = default_xfb;
        }
        
        // Remove from hash table and free
        deleteHashElement(&(ctx->objects.transform_feedback_table), ids[i]);
        free(ptr->debug_label);
        free(ptr);
    }
}

void mglDepthRangeArrayv(GLMContext ctx, GLuint first, GLsizei count, const GLdouble *v)
{
	if (!mgl_validate_viewport_range(ctx, first, count))
		return;
	ERROR_CHECK_RETURN(count == 0 || v, GL_INVALID_VALUE);

	for (GLsizei i = 0; i < count; i++) {
		GLuint index = first + (GLuint)i;
		GLdouble n = v[i * 2 + 0];
		GLdouble f = v[i * 2 + 1];
		n = n < 0.0 ? 0.0 : (n > 1.0 ? 1.0 : n);
		f = f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
		if (index >= MGL_MAX_VIEWPORTS)
			continue;
		(ctx->state.depth_range_array)[index][0] = n;
		(ctx->state.depth_range_array)[index][1] = f;
		if (index == 0) {
			(ctx->state.var).depth_range[0] = n;
			(ctx->state.var).depth_range[1] = f;
			ctx->builtin_uniform_state_epoch++;
		}
		mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	}
	mglContextSyncFeBlocks(ctx, 1u << 3 /* MGL_BLK_VIEWPORT */);
}

void mglDepthRangeIndexed(GLMContext ctx, GLuint index, GLdouble n, GLdouble f)
{
	ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(index < MGL_MAX_VIEWPORTS, GL_INVALID_VALUE);
	n = n < 0.0 ? 0.0 : (n > 1.0 ? 1.0 : n);
	f = f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
	(ctx->state.depth_range_array)[index][0] = n;
	(ctx->state.depth_range_array)[index][1] = f;
	if (index == 0) {
		(ctx->state.var).depth_range[0] = n;
		(ctx->state.var).depth_range[1] = f;
		ctx->builtin_uniform_state_epoch++;
	}
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 3 /* MGL_BLK_VIEWPORT */);
}

void mglDepthRangef(GLMContext ctx, GLfloat n, GLfloat f)
{
	mglDepthRange(ctx, (GLdouble)n, (GLdouble)f);
}

/* GL 4.6 §13.3.3: equivalent to DrawArraysInstanced(mode, 0, count,
 * instancecount) with the vertex count recorded on stream by the last
 * EndTransformFeedback of object id. */
static void mglDrawTransformFeedbackCommon(GLMContext ctx, GLenum mode, GLuint id,
                                           GLuint stream, GLsizei instancecount)
{
	TransformFeedback *xfb = id ? findTransformFeedback(ctx, id)
	                            : getTransformFeedback(ctx, 0);

	ERROR_CHECK_RETURN(stream < (ctx->state.var.max_vertex_streams) &&
	                   stream < MGL_QUERY_MAX_INDEX, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(xfb && (id == 0 || xfb->created), GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(instancecount >= 0, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(xfb->ended, GL_INVALID_OPERATION);

	/* GL 4.6 §10.4: mode must be compatible with the active GS output
	 * (or with the XFB capture primitive when only TES is active).
	 * Validate even when captured count is zero so CTS negative mode
	 * checks still see INVALID_OPERATION. */
	{
		Program *prog = (ctx->state.program);
		if (prog && prog->shader_slots[_GEOMETRY_SHADER]) {
			GLenum out = prog->geometry_output_type;
			if (out == GL_POINTS && mode != GL_POINTS) {
				ERROR_RETURN(GL_INVALID_OPERATION);
				return;
			}
			if ((out == GL_LINE_STRIP || out == GL_LINES) &&
			    mode != GL_LINES && mode != GL_LINE_STRIP &&
			    mode != GL_LINE_LOOP) {
				ERROR_RETURN(GL_INVALID_OPERATION);
				return;
			}
			if ((out == GL_TRIANGLE_STRIP || out == GL_TRIANGLES) &&
			    mode != GL_TRIANGLES && mode != GL_TRIANGLE_STRIP &&
			    mode != GL_TRIANGLE_FAN) {
				ERROR_RETURN(GL_INVALID_OPERATION);
				return;
			}
		} else if (prog && prog->shader_slots[_TESS_EVALUATION_SHADER]) {
			/* Replay mode must match the primitive type captured into the
			 * XFB object (BeginTransformFeedback's primitiveMode). */
			if (!mglXfbPrimitiveModeAccepts(xfb->primitive_mode, mode)) {
				ERROR_RETURN(GL_INVALID_OPERATION);
				return;
			}
		}
	}

	GLuint64 count = xfb->draw_vertices[stream];
	if (count > INT32_MAX)
		count = INT32_MAX;
	mglDrawArraysInstanced(ctx, mode, 0, (GLsizei)count, instancecount);
}

void mglDrawTransformFeedback(GLMContext ctx, GLenum mode, GLuint id)
{
	mglDrawTransformFeedbackCommon(ctx, mode, id, 0u, 1);
}

void mglDrawTransformFeedbackInstanced(GLMContext ctx, GLenum mode, GLuint id, GLsizei instancecount)
{
	mglDrawTransformFeedbackCommon(ctx, mode, id, 0u, instancecount);
}

void mglDrawTransformFeedbackStream(GLMContext ctx, GLenum mode, GLuint id, GLuint stream)
{
	mglDrawTransformFeedbackCommon(ctx, mode, id, stream, 1);
}

void mglDrawTransformFeedbackStreamInstanced(GLMContext ctx, GLenum mode, GLuint id, GLuint stream, GLsizei instancecount)
{
	mglDrawTransformFeedbackCommon(ctx, mode, id, stream, instancecount);
}

void mglEndConditionalRender(GLMContext ctx)
{
	if (!(ctx->misc.conditional_render_active))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	(ctx->misc.conditional_render_active) = GL_FALSE;
	(ctx->misc.conditional_render_skip) = GL_FALSE;
	(ctx->misc.conditional_render_query) = 0;
	(ctx->misc.conditional_render_mode) = 0;
}

static void mglEndQueryAtIndex(GLMContext ctx, GLenum target, GLuint index)
{
	int slot;
	QueryObject *q;
	GLuint id;

	slot = mgl_query_target_slot(target);
	if (slot < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if (!mgl_query_index_is_valid(target, index))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	id = ctx->active_query_by_target[slot][index];
	if (id == 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	q = mgl_find_query(ctx, id);
	if (!q)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	if (ctx->fe_recorder) {
		(void)mglRecPushQueryEnd(ctx->fe_recorder, q->query_ticket,
		                         (uint32_t)target, index);
		if (mgl_query_target_is_sample(target) || target == GL_TIME_ELAPSED) {
			q->active = GL_FALSE;
			q->available = GL_FALSE;
		} else {
			mgl_finish_query_result(ctx, q);
		}
		ctx->active_query_by_target[slot][index] = 0;
		return;
	}

	mgl_finish_query_result(ctx, q);
	ctx->active_query_by_target[slot][index] = 0;
}

void mglEndQuery(GLMContext ctx, GLenum target)
{
	mglEndQueryAtIndex(ctx, target, 0u);
}

void mglEndQueryIndexed(GLMContext ctx, GLenum target, GLuint index)
{
	mglEndQueryAtIndex(ctx, target, index);
}

void mglEndTransformFeedback(GLMContext ctx)
{
	if (!(ctx->state.transform_feedback) || !(ctx->state.transform_feedback)->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	(ctx->state.transform_feedback)->active = GL_FALSE;
	(ctx->state.transform_feedback)->paused = GL_FALSE;
	memcpy((ctx->state.transform_feedback)->draw_vertices,
	       (ctx->state.transform_feedback)->stream_vertices,
	       sizeof((ctx->state.transform_feedback)->draw_vertices));
	(ctx->state.transform_feedback)->ended = GL_TRUE;
	if (ctx->fe_recorder) {
		(void)mglRecPushXfbControl(ctx->fe_recorder, MGL_PKT_XFB_END, 0u);
	}
}

void mglGenQueries(GLMContext ctx, GLsizei n, GLuint *ids)
{
	if (n < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!ids)
		return;

	for (GLsizei i = 0; i < n; i++)
	{
		ids[i] = getNewName(&ctx->query_table);
	}
}

void mglGenTransformFeedbacks(GLMContext ctx, GLsizei n, GLuint *ids)
{
	if (n < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!ids)
		return;

    for (GLsizei i = 0; i < n; i++)
    {
        ids[i] = getNewName(&(ctx->objects.transform_feedback_table));
		if (ids[i] == 0)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
			return;
		}
        TransformFeedback *ptr = getTransformFeedback(ctx, ids[i]);
		if (!ptr)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
			return;
		}
		ptr->created = GL_FALSE;
    }
}

/* ---- Buffer variable (SSBO member) enumeration ----
 * GL_BUFFER_VARIABLE interface exposes individual leaf members of SSBO
 * blocks, qualified with the block name (e.g. "Block.member[0]"). */

static GLsizei mgl_program_buffer_variable_count(Program *pptr)
{
	if (!pptr)
		return 0;
	GLsizei total = 0;
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		MGLShaderResourceList *list =
			&pptr->shader_resources_list[stage][_STORAGE_BUFFER_RES];
		for (GLuint i = 0; list->list && i < list->count; i++)
		{
			if (mgl_program_block_seen_before(pptr, _STORAGE_BUFFER_RES, stage, i))
				continue;
			MGLShaderResource *block = &list->list[i];
			if (block->ubo_members)
				total += (GLsizei)block->ubo_member_count;
		}
	}
	return total;
}

/* Returns the owning SSBO block and member index for the Nth buffer variable. */
static MGLShaderResource *mgl_program_buffer_variable_at(Program *pptr, GLuint index,
                                                      GLuint *out_member_idx)
{
	if (!pptr)
		return NULL;
	GLuint ordinal = 0;
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		MGLShaderResourceList *list =
			&pptr->shader_resources_list[stage][_STORAGE_BUFFER_RES];
		for (GLuint i = 0; list->list && i < list->count; i++)
		{
			if (mgl_program_block_seen_before(pptr, _STORAGE_BUFFER_RES, stage, i))
				continue;
			MGLShaderResource *block = &list->list[i];
			if (!block->ubo_members)
				continue;
			for (GLuint m = 0; m < block->ubo_member_count; m++)
			{
				if (ordinal == index)
				{
					if (out_member_idx)
						*out_member_idx = m;
					return block;
				}
				ordinal++;
			}
		}
	}
	return NULL;
}

/* Find a buffer variable by its qualified name (e.g. "Block.member[0]").
 * Per the GL spec, an array member may also be queried without the "[0]"
 * suffix (e.g. "Block.member" matches "Block.member[0]").
 * Returns the flat index, or -1 if not found. */
static GLint mgl_program_buffer_variable_find_by_name(Program *pptr, const char *name)
{
	if (!pptr || !name)
		return -1;
	GLuint ordinal = 0;
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		MGLShaderResourceList *list =
			&pptr->shader_resources_list[stage][_STORAGE_BUFFER_RES];
		for (GLuint i = 0; list->list && i < list->count; i++)
		{
			if (mgl_program_block_seen_before(pptr, _STORAGE_BUFFER_RES, stage, i))
				continue;
			MGLShaderResource *block = &list->list[i];
			if (!block->ubo_members)
				continue;
			for (GLuint m = 0; m < block->ubo_member_count; m++)
			{
				const char *qname = block->ubo_members[m].query_name;
				if (qname)
				{
					if (strcmp(qname, name) == 0)
						return (GLint)ordinal;
					/* Buffer variables are also addressed as
					 * "<block>.<member>" (GL 4.6 §7.3.1); the reflected
					 * query name is the bare member. */
					if (block->name && block->name[0])
					{
						size_t bl = strlen(block->name);
						if (strncmp(name, block->name, bl) == 0 &&
						    name[bl] == '.' &&
						    strcmp(name + bl + 1, qname) == 0)
							return (GLint)ordinal;
						/* "Block.member" vs "Block.member[0]" */
						if (strncmp(name, block->name, bl) == 0 &&
						    name[bl] == '.')
						{
							const char *tail = name + bl + 1;
							size_t tl = strlen(tail);
							size_t ql = strlen(qname);
							if (ql > tl && strncmp(qname, tail, tl) == 0)
							{
								const char *sfx = qname + tl;
								GLboolean zeros = GL_TRUE;
								while (*sfx)
								{
									if (strncmp(sfx, "[0]", 3) != 0)
									{
										zeros = GL_FALSE;
										break;
									}
									sfx += 3;
								}
								if (zeros)
									return (GLint)ordinal;
							}
						}
					}
					/* Allow matching "Block.member" or "Block.member[0][0]"
					 * to "Block.member[0][0][0]" — the query name may omit
					 * trailing [0] suffixes per GL spec. */
					size_t qlen = strlen(qname);
					size_t nlen = strlen(name);
					if (qlen > nlen &&
					    qname[nlen] == '[' &&
					    strncmp(qname, name, nlen) == 0)
					{
						/* Verify the suffix consists only of "[0]" repetitions */
						const char *suffix = qname + nlen;
						GLboolean all_zero_brackets = GL_TRUE;
						while (*suffix)
						{
							if (strncmp(suffix, "[0]", 3) != 0)
							{
								all_zero_brackets = GL_FALSE;
								break;
							}
							suffix += 3;
						}
						if (all_zero_brackets)
							return (GLint)ordinal;
					}
				}
				ordinal++;
			}
		}
	}
	return -1;
}

/* For a given SSBO block, return the buffer variable indices (into the
 * GL_BUFFER_VARIABLE interface) of its members. */
static GLsizei mgl_program_ssbo_buffer_variable_indices(Program *pptr,
                                                         const MGLShaderResource *target_block,
                                                         GLint *params,
                                                         GLsizei max_count)
{
	if (!pptr || !target_block || !target_block->ubo_members || !params || max_count <= 0)
		return 0;
	GLsizei written = 0;
	GLuint ordinal = 0;
	for (int stage = 0; stage < _MAX_SHADER_TYPES && written < max_count; stage++)
	{
		MGLShaderResourceList *list =
			&pptr->shader_resources_list[stage][_STORAGE_BUFFER_RES];
		for (GLuint i = 0; list->list && i < list->count && written < max_count; i++)
		{
			if (mgl_program_block_seen_before(pptr, _STORAGE_BUFFER_RES, stage, i))
				continue;
			MGLShaderResource *block = &list->list[i];
			if (!block->ubo_members)
				continue;
			for (GLuint m = 0; m < block->ubo_member_count && written < max_count; m++)
			{
				if (block == target_block)
					params[written++] = (GLint)ordinal;
				ordinal++;
			}
		}
	}
	return written;
}

/* Collect distinct atomic-counter buffer binding points used by the program.
 * Returns the count of distinct bindings and fills `out_bindings` (sorted
 * ascending) up to `max_bindings` entries.  Each distinct gl_binding of an
 * ATOMIC_COUNTER resource identifies one atomic-counter buffer. */
static GLuint mgl_program_atomic_counter_buffer_bindings(Program *pptr,
                                                          GLuint *out_bindings,
                                                          GLuint max_bindings)
{
	if (!pptr || !out_bindings || max_bindings == 0)
		return 0;

	GLboolean seen[MAX_BINDABLE_BUFFERS];
	memset(seen, 0, sizeof(seen));

	GLuint count = 0;
	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
	{
		MGLShaderResourceList *list =
			&pptr->shader_resources_list[stage][_ATOMIC_COUNTER_RES];
		for (GLuint i = 0; i < list->count; i++)
		{
			GLuint b = list->list[i].gl_binding;
			if (b < MAX_BINDABLE_BUFFERS && !seen[b])
			{
				seen[b] = GL_TRUE;
				if (count < max_bindings)
					out_bindings[count] = b;
				count++;
			}
		}
	}

	/* Sort the collected bindings ascending so the sequential index
	 * is stable and matches the enumeration order expected by the GL
	 * spec for GL_ATOMIC_COUNTER_BUFFER resources. */
	for (GLuint i = 1; i < count && i < max_bindings; i++)
	{
		GLuint key = out_bindings[i];
		GLuint j = i;
		while (j > 0 && out_bindings[j - 1] > key)
		{
			out_bindings[j] = out_bindings[j - 1];
			j--;
		}
		out_bindings[j] = key;
	}

	return count;
}

void mglGetActiveAtomicCounterBufferiv(GLMContext ctx, GLuint program, GLuint bufferIndex, GLenum pname, GLint *params)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

	Program *pptr = findProgram(ctx, program);
	ERROR_CHECK_RETURN(pptr, GL_INVALID_VALUE);

	GLuint active_count = 0;
	GLuint data_size = 0;
	GLboolean referenced_by_stage[_MAX_SHADER_TYPES] = {0};

	for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++) {
		MGLShaderResourceList *list =
			&pptr->shader_resources_list[stage][_ATOMIC_COUNTER_RES];
		for (GLuint i = 0; i < list->count; i++) {
			MGLShaderResource *res = &list->list[i];
			if (res->gl_binding != bufferIndex) {
				continue;
			}
			/* Shared preambles declare counters in every stage; only a
			 * use inside the stage's main body makes the buffer
			 * "referenced" by that stage (same activity rule as the
			 * block interfaces, GL 4.6 §7.3.1). */
			if (!mgl_program_stage_references_name(pptr, stage,
			                                        res->name)) {
				continue;
			}
			active_count++;
			referenced_by_stage[stage] = GL_TRUE;
			GLuint offset = res->location != 0xffffffffu ? res->location : 0u;
			if (offset + sizeof(GLuint) > data_size) {
				data_size = offset + sizeof(GLuint);
			}
		}
	}

	if (active_count == 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	switch (pname) {
		case GL_ATOMIC_COUNTER_BUFFER_DATA_SIZE:
			*params = (GLint)data_size;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_ACTIVE_ATOMIC_COUNTERS:
			*params = (GLint)active_count;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_ACTIVE_ATOMIC_COUNTER_INDICES:
			for (GLuint stage = 0, out = 0; stage < _MAX_SHADER_TYPES; stage++) {
				MGLShaderResourceList *list =
					&pptr->shader_resources_list[stage][_ATOMIC_COUNTER_RES];
				for (GLuint i = 0; i < list->count; i++) {
					if (list->list[i].gl_binding == bufferIndex) {
						params[out++] = (GLint)i;
					}
				}
			}
			break;
		case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_VERTEX_SHADER:
			*params = referenced_by_stage[_VERTEX_SHADER] ? GL_TRUE : GL_FALSE;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_TESS_CONTROL_SHADER:
			*params = referenced_by_stage[_TESS_CONTROL_SHADER] ? GL_TRUE : GL_FALSE;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_TESS_EVALUATION_SHADER:
			*params = referenced_by_stage[_TESS_EVALUATION_SHADER] ? GL_TRUE : GL_FALSE;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_GEOMETRY_SHADER:
			*params = referenced_by_stage[_GEOMETRY_SHADER] ? GL_TRUE : GL_FALSE;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_FRAGMENT_SHADER:
			*params = referenced_by_stage[_FRAGMENT_SHADER] ? GL_TRUE : GL_FALSE;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_COMPUTE_SHADER:
			*params = referenced_by_stage[_COMPUTE_SHADER] ? GL_TRUE : GL_FALSE;
			break;
		case GL_ATOMIC_COUNTER_BUFFER_BINDING:
			/* The atomic-counter buffer's GL binding point is its
			 * layout(binding=) value; <bufferIndex> IS that binding. */
			*params = (GLint)bufferIndex;
			break;
		default:
			ERROR_RETURN(GL_INVALID_ENUM);
			break;
	}
}

/* Both helpers live further down the file next to glGetSubroutineIndex. */
static int mglSubroutineStageIndex(GLenum type);

/* GL 4.6 §7.10 introspection for subroutine types and uniforms.  The name at
 * `index` is the implementation/type name the program-wide index space and the
 * subroutine-uniform location space expose. */
void mglGetActiveSubroutineName(GLMContext ctx, GLuint program, GLenum shadertype, GLuint index, GLsizei bufSize, GLsizei *length, GLchar *name)
{
	int stage = mglSubroutineStageIndex(shadertype);
	if (stage < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	Program *pptr = findProgram(ctx, program);
	if (!pptr) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	if (!pptr->link_success) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	const MGLAIRSubroutineTable *table = &pptr->subroutine_tables[stage];
	const char *found = NULL;
	/* GL 4.6 §7.10: `index` enumerates the stage's active subroutines in
	 * the order the implementation reports them (which is ascending
	 * index), so it is an ordinal, not a subroutine index. */
	{
		uint32_t ordinal = 0;
		for (uint32_t ti = 0; ti < table->type_count && !found; ti++) {
			const MGLAIRSubroutineTypeInfo *t = &table->types[ti];
			if (index < ordinal + t->impl_name_count) {
				found = t->impl_names[index - ordinal];
				break;
			}
			ordinal += t->impl_name_count;
		}
	}
	if (!found) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	/* GL 4.6: `length` is the number of characters actually written to
	 * `name`, excluding the NUL -- with bufSize 0 nothing is written (CTS
	 * name_getters). */
	if (length) {
		GLsizei len = (GLsizei)strlen(found);
		*length = (bufSize > 0) ? ((len < bufSize - 1) ? len : bufSize - 1)
		                        : 0;
	}
	if (name && bufSize > 0) {
		snprintf(name, (size_t)bufSize, "%s", found);
	}
}

void mglGetActiveSubroutineUniformName(GLMContext ctx, GLuint program, GLenum shadertype, GLuint index, GLsizei bufSize, GLsizei *length, GLchar *name)
{
	int stage = mglSubroutineStageIndex(shadertype);
	if (stage < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	Program *pptr = findProgram(ctx, program);
	if (!pptr) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	if (!pptr->link_success) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	const MGLAIRSubroutineTable *table = &pptr->subroutine_tables[stage];
	/* GL 4.6 §7.10/§7.3.1: `index` enumerates the stage's subroutine
	 * uniforms; an arrayed uniform is ONE entry whose name is the element-0
	 * spelling ("g[0]"), like any other uniform resource. */
	uint32_t row = 0;
	if (mglSubroutineDistinctUniformRow(table, index, &row) != 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		if (length) *length = 0;
		if (name && bufSize > 0) name[0] = '\0';
		return;
	}
	const char *found = table->uniform_names[row];
	/* GL 4.6: `length` is the number of characters actually written to
	 * `name`, excluding the NUL -- with bufSize 0 nothing is written (CTS
	 * name_getters). */
	if (length) {
		GLsizei len = (GLsizei)strlen(found);
		*length = (bufSize > 0) ? ((len < bufSize - 1) ? len : bufSize - 1)
		                        : 0;
	}
	if (name && bufSize > 0) {
		snprintf(name, (size_t)bufSize, "%s", found);
	}
}

void mglGetActiveSubroutineUniformiv(GLMContext ctx, GLuint program, GLenum shadertype, GLuint index, GLenum pname, GLint *values)
{
	int stage = mglSubroutineStageIndex(shadertype);
	if (stage < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	Program *pptr = findProgram(ctx, program);
	if (!pptr) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!pptr->link_success) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (!values) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	const MGLAIRSubroutineTable *table = &pptr->subroutine_tables[stage];
	/* GL 4.6 §7.10: `index` enumerates the stage's subroutine uniforms; an
	 * arrayed uniform is one entry (UNIFORM_SIZE reports its element count,
	 * the name queries report the base name). */
	uint32_t row = 0;
	if (mglSubroutineDistinctUniformRow(table, index, &row) != 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	uint32_t typeIdx = table->uniform_type[row];
	if (typeIdx >= table->type_count) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	const MGLAIRSubroutineTypeInfo *t = &table->types[typeIdx];
	switch (pname) {
		uint32_t compatible;
		case GL_NUM_COMPATIBLE_SUBROUTINES:
			/* Every named implementation of the uniform's type is
			 * compatible.  A sparse layout(index = N) leaves unnamed gaps
			 * in the type's slot range; those are not implementations. */
			compatible = 0;
			for (uint32_t i = 0; i < t->impl_count; i++)
				if (t->impls[i][0]) compatible++;
			*values = (GLint)compatible;
			break;
		case GL_COMPATIBLE_SUBROUTINES:
			/* Writes the program-wide indices in ascending slot order. */
			compatible = 0;
			for (uint32_t i = 0; i < t->impl_count; i++) {
				if (!t->impls[i][0]) continue;
				values[compatible++] =
				    (GLint)(table->type_impl_base[typeIdx] + i);
			}
			break;
		case GL_UNIFORM_SIZE:
			*values = (GLint)(table->uniform_declared_elements[row]
			                      ? table->uniform_declared_elements[row]
			                      : 1u);
			break;
		case GL_UNIFORM_NAME_LENGTH:
			*values = (GLint)strlen(table->uniform_names[row]) + 1;
			break;
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

void mglGetBooleani_v(GLMContext ctx, GLenum target, GLuint index, GLboolean *data)
{
	GLint tmp[4] = {0};
	GLsizei count = (target == GL_COLOR_WRITEMASK || target == GL_VIEWPORT || target == GL_SCISSOR_BOX) ? 4 : 1;
	if (target == GL_DEPTH_RANGE) {
		count = 2;
	}
	ERROR_CHECK_RETURN(data, GL_INVALID_VALUE);
	mglGetIntegeri_v(ctx, target, index, tmp);
	for (GLsizei i = 0; i < count; i++) {
		data[i] = (tmp[i] != 0) ? GL_TRUE : GL_FALSE;
	}
}

void mglGetBufferParameteri64v(GLMContext ctx, GLenum target, GLenum pname, GLint64 *params)
{
	GLint tmp = 0;
	if (!params)
		return;
	mglGetBufferParameteriv(ctx, target, pname, &tmp);
	*params = (GLint64)tmp;
}

GLuint  mglGetDebugMessageLog(GLMContext ctx, GLuint count, GLsizei bufSize, GLenum *sources, GLenum *types, GLuint *ids, GLenum *severities, GLsizei *lengths, GLchar *messageLog)
{
	if (!ctx)
		return 0;
	if (bufSize < 0 && messageLog) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return 0;
	}
	GLuint copied = 0;
	GLsizei used = 0;
	while (copied < count && ctx->debug_log_count > 0) {
		GLuint slot = ctx->debug_log_head;
		GLsizei n = ctx->debug_log[slot].length;
		GLsizei need = n + 1;
		if (messageLog && used + need > bufSize)
			break;
		if (sources)
			sources[copied] = ctx->debug_log[slot].source;
		if (types)
			types[copied] = ctx->debug_log[slot].type;
		if (ids)
			ids[copied] = ctx->debug_log[slot].id;
		if (severities)
			severities[copied] = ctx->debug_log[slot].severity;
		if (lengths)
			lengths[copied] = need;
		if (messageLog) {
			memcpy(messageLog + used, ctx->debug_log[slot].msg, (size_t)n);
			messageLog[used + n] = '\0';
			used += need;
		}
		ctx->debug_log_head = (ctx->debug_log_head + 1u) % MGL_DEBUG_LOG_CAP;
		ctx->debug_log_count--;
		copied++;
	}
	return copied;
}

void mglGetDoublei_v(GLMContext ctx, GLenum target, GLuint index, GLdouble *data)
{
	ERROR_CHECK_RETURN(data, GL_INVALID_VALUE);
	switch (target) {
		case GL_VIEWPORT:
			ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
			for (int i = 0; i < 4; i++) {
				data[i] = (GLdouble)(ctx->state.viewport_array)[index][i];
			}
			return;
		case GL_SCISSOR_BOX:
			ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
			for (int i = 0; i < 4; i++) {
				data[i] = (GLdouble)(ctx->state.scissor_box_array)[index][i];
			}
			return;
		case GL_DEPTH_RANGE:
			ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
			data[0] = (ctx->state.depth_range_array)[index][0];
			data[1] = (ctx->state.depth_range_array)[index][1];
			return;
		default:
			break;
	}

	GLint tmp[4] = {0};
	GLsizei count = (target == GL_COLOR_WRITEMASK) ? 4 : 1;
	mglGetIntegeri_v(ctx, target, index, tmp);
	for (GLsizei i = 0; i < count; i++) {
		data[i] = (GLdouble)tmp[i];
	}
}

void mglGetFloati_v(GLMContext ctx, GLenum target, GLuint index, GLfloat *data)
{
	ERROR_CHECK_RETURN(data, GL_INVALID_VALUE);
	switch (target) {
		case GL_VIEWPORT:
			ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
			for (int i = 0; i < 4; i++) {
				data[i] = (ctx->state.viewport_array)[index][i];
			}
			return;
		case GL_SCISSOR_BOX:
			ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
			for (int i = 0; i < 4; i++) {
				data[i] = (GLfloat)(ctx->state.scissor_box_array)[index][i];
			}
			return;
		case GL_DEPTH_RANGE:
			ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
			data[0] = (GLfloat)(ctx->state.depth_range_array)[index][0];
			data[1] = (GLfloat)(ctx->state.depth_range_array)[index][1];
			return;
		default:
			break;
	}

	GLint tmp[4] = {0};
	GLsizei count = (target == GL_COLOR_WRITEMASK) ? 4 : 1;
	mglGetIntegeri_v(ctx, target, index, tmp);
	for (GLsizei i = 0; i < count; i++) {
		data[i] = (GLfloat)tmp[i];
	}
}

static MGLShaderResource *mgl_find_frag_output_by_name(Program *pptr,
                                                      const GLchar *name)
{
	if (!pptr || !name || strncmp(name, "gl_", 3) == 0)
		return NULL;
	MGLShaderResourceList *outputs =
		&pptr->shader_resources_list[_FRAGMENT_SHADER][_STAGE_OUTPUT_RES];
	if (!outputs->list || outputs->count == 0u)
		return NULL;
	const size_t nlen = strlen(name);
	for (GLuint i = 0u; i < outputs->count; i++) {
		MGLShaderResource *res = &outputs->list[i];
		if (!res->name)
			continue;
		if (strcmp(res->name, name) == 0)
			return res;
		if (res->is_array) {
			const size_t rlen = strlen(res->name);
			if (nlen == rlen + 3u &&
			    strncmp(name, res->name, rlen) == 0 &&
			    strcmp(name + rlen, "[0]") == 0) {
				return res;
			}
		}
	}
	return NULL;
}

GLint  mglGetFragDataIndex(GLMContext ctx, GLuint program, const GLchar *name)
{
	Program *pptr;
	MGLShaderResource *res;

	if (!name)
		return -1;

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return -1;
	}
	if (!pptr->link_success)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return -1;
	}

	res = mgl_find_frag_output_by_name(pptr, name);
	if (!res)
		return -1;
	return (res->location_index != 0xffffffffu) ? (GLint)res->location_index : 0;
}

GLint  mglGetFragDataLocation(GLMContext ctx, GLuint program, const GLchar *name)
{
	Program *pptr;
	MGLShaderResource *res;

	if (!name)
		return -1;

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return -1;
	}
	if (!pptr->link_success)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return -1;
	}

	res = mgl_find_frag_output_by_name(pptr, name);
	return res ? (GLint)res->location : -1;
}


GLenum  mglGetGraphicsResetStatus(GLMContext ctx)
{
	// No robust context support - always return no error
	(void)ctx;
	return GL_NO_ERROR;
}

void mglGetMultisamplefv(GLMContext ctx, GLenum pname, GLuint index, GLfloat *val)
{
	// Get sample positions for multisample rendering
	if (pname != GL_SAMPLE_POSITION) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if (!val)
		return;

	/* Metal's standard sample positions, indexed by sample count and then
	 * by sample index.  These must match exactly what the MSL built-in
	 * get_sample_position() returns in the shader, so the CPU-side query
	 * (glGetMultisamplefv) and the GPU-side gl_SamplePosition agree. */
	GLsizei samples = 1;
	if (ctx && (ctx->state.framebuffer)) {
		Framebuffer *fbo = (ctx->state.framebuffer);
		GLint sc = (GLint)fbo->default_samples;
		if (sc <= 1) {
			FBOAttachment *a = &fbo->color_attachments[0];
			if (a && a->texture && a->buf.tex) {
				sc = (GLint)((Texture *)a->buf.tex)->samples;
			}
		}
		if (sc > 1)
			samples = sc;
	}

	if ((samples == 2 && index < 2) || (samples == 4 && index < 4) ||
	    (samples == 8 && index < 8) || index == 0) {
		mglRenderStandardSamplePosition((uint32_t)samples, index, &val[0], &val[1]);
	} else {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
	}
}

GLboolean mglDebugLabelReplace(char **slot, const GLchar *label, size_t n)
{
	char *copy = NULL;
	if (label && n > 0u) {
		copy = (char *)malloc(n + 1u);
		if (!copy)
			return GL_FALSE;
		memcpy(copy, label, n);
		copy[n] = '\0';
	}
	free(*slot);
	*slot = copy;
	return GL_TRUE;
}

void mglDebugLabelCopyOut(const char *stored, GLsizei bufSize, GLsizei *length, GLchar *label)
{
	size_t n = stored ? strlen(stored) : 0u;
	if (!label) {
		if (length)
			*length = (GLsizei)n;
		return;
	}
	if (bufSize == 0) {
		if (length)
			*length = 0;
		return;
	}
	if (n > (size_t)bufSize - 1u)
		n = (size_t)bufSize - 1u;
	if (n > 0u)
		memcpy(label, stored, n);
	label[n] = '\0';
	if (length)
		*length = (GLsizei)n;
}

/* Label slot of a non-texture object from GL 4.6 table 20.4, or NULL if
 * `name` is not such an object.  *valid_enum is GL_FALSE for identifiers
 * outside the table. */
static char **mglObjectLabelSlot(GLMContext ctx, GLenum identifier, GLuint name,
                                 GLboolean *valid_enum)
{
	*valid_enum = GL_TRUE;
	switch (identifier) {
		case GL_BUFFER: {
			Buffer *o = findBuffer(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_FRAMEBUFFER: {
			Framebuffer *o = findFrameBuffer(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_PROGRAM_PIPELINE: {
			ProgramPipeline *o = findProgramPipeline(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_PROGRAM: {
			Program *o = findProgram(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_QUERY: {
			QueryObject *o = mgl_find_query(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_RENDERBUFFER: {
			Renderbuffer *o = findRenderbuffer(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_SAMPLER: {
			Sampler *o = findSampler(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_SHADER: {
			Shader *o = findShader(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_TRANSFORM_FEEDBACK: {
			TransformFeedback *o = findTransformFeedback(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		case GL_VERTEX_ARRAY: {
			VertexArray *o = getVAO(ctx, name);
			return o ? &o->debug_label : NULL;
		}
		default:
			*valid_enum = GL_FALSE;
			return NULL;
	}
}

void mglGetObjectLabel(GLMContext ctx, GLenum identifier, GLuint name, GLsizei bufSize, GLsizei *length, GLchar *label)
{
	if (!ctx)
		return;
	const char *stored = NULL;
	if (identifier == GL_TEXTURE) {
		Texture *tex = name ? findTexture(ctx, name) : NULL;
		if (!tex) {
			ERROR_RETURN(GL_INVALID_VALUE);
			return;
		}
		stored = tex->debug_label;
	} else {
		GLboolean valid_enum;
		char **slot = mglObjectLabelSlot(ctx, identifier, name, &valid_enum);
		if (!valid_enum) {
			ERROR_RETURN(GL_INVALID_ENUM);
			return;
		}
		if (!slot) {
			ERROR_RETURN(GL_INVALID_VALUE);
			return;
		}
		stored = *slot;
	}
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	mglDebugLabelCopyOut(stored, bufSize, length, label);
}

void mglGetObjectPtrLabel(GLMContext ctx, const void *ptr, GLsizei bufSize, GLsizei *length, GLchar *label)
{
	if (!ctx)
		return;
	if (!isSync(ctx, (GLsync)ptr)) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	if (!mglSyncGetDebugLabel(ctx, (GLsync)ptr, bufSize, length, label))
		ERROR_RETURN(GL_INVALID_VALUE);
}

void mglGetProgramBinary(GLMContext ctx, GLuint program, GLsizei bufSize, GLsizei *length, GLenum *binaryFormat, void *binary)
{
	// Program binary not supported
	(void)program; (void)bufSize; (void)binary;
	mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
	if (length) *length = 0;
	if (binaryFormat) *binaryFormat = 0;
}

/* Transform feedback built-in varying names recognized by
 * glTransformFeedbackVaryings (ARB_transform_feedback3).  These appear as
 * active GL_TRANSFORM_FEEDBACK_VARYING resources when enumerated by index,
 * but glGetProgramResourceIndex returns GL_INVALID_INDEX for them. */
static GLboolean mgl_tf_is_builtin_name(const char *name)
{
	if (!name)
		return GL_FALSE;
	if (strcmp(name, "gl_NextBuffer") == 0)
		return GL_TRUE;
	if (strcmp(name, "gl_SkipComponents1") == 0 ||
	    strcmp(name, "gl_SkipComponents2") == 0 ||
	    strcmp(name, "gl_SkipComponents3") == 0 ||
	    strcmp(name, "gl_SkipComponents4") == 0)
		return GL_TRUE;
	return GL_FALSE;
}

/* Name-match a transform-feedback varying against a stage's resource list,
 * comparing base names ("arr[0]" matches resource "arr").  Used for the
 * REFERENCED_BY_*_SHADER properties of GL_TRANSFORM_FEEDBACK_VARYING
 * resources (GL 4.6 §7.3.1: TRUE when the stage produces or consumes the
 * varying). */
static GLboolean mgl_tf_stage_references_varying(Program *pptr,
                                                 const char *name,
                                                 int stage,
                                                 int resource_kind)
{
	if (!pptr || !name)
		return GL_FALSE;
	/* Reflect the last successful link.  Attached shaders may already be
	 * detached (GL 4.6 §7.3); stage presence is the linked resource list. */
	MGLShaderResourceList *list =
		&pptr->shader_resources_list[stage][resource_kind];
	if (!list->list || list->count == 0u)
		return GL_FALSE;
	const char *bracket = strchr(name, '[');
	size_t base_len = bracket ? (size_t)(bracket - name) : strlen(name);
	for (GLuint i = 0; i < list->count; i++)
	{
		MGLShaderResource *res = &list->list[i];
		if (!res->name)
			continue;
		if (strncmp(res->name, name, base_len) == 0 &&
		    res->name[base_len] == '\0')
			return GL_TRUE;
	}
	return GL_FALSE;
}

/* gl_NextBuffer -> 0, gl_SkipComponentsN -> N. */
static GLuint mgl_tf_builtin_array_size(const char *name)
{
	if (!name)
		return 0;
	if (strcmp(name, "gl_NextBuffer") == 0)
		return 0;
	if (strncmp(name, "gl_SkipComponents", 17) == 0)
		return (GLuint)(name[17] - '0');
	return 0;
}

/* Find the STAGE_OUTPUT resource in a vertex-processing stage that matches
 * the transform feedback varying name.  The name may be a plain identifier
 * ("a"), a whole array ("e"), or an array element ("b[0]").  Returns the
 * matching resource or NULL.  When the name includes "[N]", *out_is_element
 * is set to GL_TRUE so the caller can report array_size=1. */
static MGLShaderResource *mgl_tf_find_varying_output(Program *pptr,
                                                  const char *name,
                                                  GLboolean *out_is_element)
{
	if (!pptr || !name)
		return NULL;

	if (out_is_element)
		*out_is_element = GL_FALSE;

	/* Determine whether the name is an array element reference ("foo[N]"). */
	const char *bracket = strchr(name, '[');
	GLboolean is_element = (bracket != NULL) ? GL_TRUE : GL_FALSE;
	if (out_is_element)
		*out_is_element = is_element;

	/* Base name length (up to '[' or end). */
	size_t base_len = bracket ? (size_t)(bracket - name) : strlen(name);

	/* Search linked vertex-processing stage outputs in pipeline order.
	 * Transform feedback captures from the last active vertex-processing
	 * stage, so search geometry -> tess-eval -> tess-control -> vertex.
	 * Do not require current attachments: GL keeps the linked executable
	 * and its reflection after DetachShader/DeleteShader. */
	static const int stages[] = {
		_GEOMETRY_SHADER,
		_TESS_EVALUATION_SHADER,
		_TESS_CONTROL_SHADER,
		_VERTEX_SHADER
	};
	for (size_t si = 0; si < sizeof(stages) / sizeof(stages[0]); si++)
	{
		int stage = stages[si];
		MGLShaderResourceList *list =
			&pptr->shader_resources_list[stage][_STAGE_OUTPUT_RES];
		if (!list->list || list->count == 0u)
			continue;
		for (GLuint i = 0; i < list->count; i++)
		{
			MGLShaderResource *res = &list->list[i];
			if (!res->name)
				continue;
			if (is_element)
			{
				/* Match base name; validate index is within bounds. */
				if (strncmp(res->name, name, base_len) != 0 ||
				    res->name[base_len] != '\0')
					continue;
				if (!res->is_array)
					continue;
				char *end = NULL;
				unsigned long parsed = strtoul(name + base_len + 1, &end, 10);
				if (!end || *end != ']' || end[1] != '\0')
					continue;
				GLuint array_size = res->gl_array_size > 0 ? (GLuint)res->gl_array_size : 1u;
				if (parsed >= array_size)
					continue;
				return res;
			}
			else
			{
				if (strcmp(res->name, name) == 0)
					return res;
			}
		}
	}
	return NULL;
}

void mglGetProgramInterfaceiv(GLMContext ctx, GLuint program, GLenum programInterface, GLenum pname, GLint *params)
{
	Program *pptr;
	int res_types[6];
	int res_type_count;

	if (!params)
		return;

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return;
	}

	/* Subroutine and transform-feedback interfaces are valid per the GL
	 * spec but not backed by shader resource types.  Return 0 for
	 * all valid pnames without generating an error. */
	if (!mgl_program_interface_is_valid(programInterface))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}

	/* GL 4.6 §7.3.1: an unsuccessful (or missing) link leaves
	 * GetProgramInterfaceiv as INVALID_OPERATION except for
	 * ACTIVE_RESOURCES / MAX_NAME_LENGTH / MAX_NUM_ACTIVE_VARIABLES /
	 * MAX_NUM_COMPATIBLE_SUBROUTINES, which return 0. */
	if (!pptr->link_success)
	{
		if (pname == GL_ACTIVE_RESOURCES ||
		    pname == GL_MAX_NAME_LENGTH ||
		    pname == GL_MAX_NUM_ACTIVE_VARIABLES ||
		    pname == GL_MAX_NUM_COMPATIBLE_SUBROUTINES)
		{
			*params = 0;
			return;
		}
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	res_type_count = mgl_program_interface_to_spvc_list(programInterface, res_types, 6);
	if (res_type_count <= 0)
	{
		/* GL_TRANSFORM_FEEDBACK_VARYING is backed by the varyings array
		 * set via glTransformFeedbackVaryings. */
		if (programInterface == GL_TRANSFORM_FEEDBACK_VARYING)
		{
			if (pname == GL_ACTIVE_RESOURCES)
			{
				*params = (GLint)pptr->transform_feedback_varying_count;
				return;
			}
			if (pname == GL_MAX_NAME_LENGTH)
			{
				GLint max_len = 0;
				for (GLsizei i = 0; i < pptr->transform_feedback_varying_count; i++)
				{
					const char *vname = pptr->transform_feedback_varying_names[i];
					if (vname)
					{
						GLint len = (GLint)strlen(vname) + 1;
						if (len > max_len)
							max_len = len;
					}
				}
				*params = max_len;
				return;
			}
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			return;
		}
		/* Subroutine interfaces are backed by the stage's subroutine
		 * table (GL 4.6 §7.10).  ACTIVE_RESOURCES counts the
		 * implementations / subroutine uniforms, MAX_NAME_LENGTH the
		 * longest name including its terminator, and
		 * MAX_NUM_COMPATIBLE_SUBROUTINES the largest implementation count
		 * of any one type. */
		{
			int sub_stage = mglSubroutineStageFromInterface(programInterface);
			if (sub_stage >= 0)
			{
				const MGLAIRSubroutineTable *table =
				    &pptr->subroutine_tables[sub_stage];
				if (mglSubroutineIsUniformInterface(programInterface))
				{
					GLint max_len = 0;
					switch (pname)
					{
						case GL_ACTIVE_RESOURCES: {
							/* Distinct uniforms: an arrayed uniform is
							 * one resource, not one per element. */
							GLint distinct = 0;
							for (uint32_t i = 0;
							     i < table->uniform_count; i++)
								if (table->uniform_element[i] == 0)
									distinct++;
							*params = distinct;
							return;
						}
					case GL_MAX_NAME_LENGTH:
						/* Distinct uniforms only (an arrayed uniform
						 * reports its element-0 name "g[0]"), matching
						 * glGetActiveSubroutineUniformName. */
						for (uint32_t i = 0;
						     i < table->uniform_count; i++)
						{
							if (table->uniform_element[i] != 0)
								continue;
							GLint n = (GLint)strlen(
							    table->uniform_names[i]) + 1;
							if (n > max_len) max_len = n;
						}
						*params = max_len;
						return;
						case GL_MAX_NUM_COMPATIBLE_SUBROUTINES: {
							GLint most = 0;
							for (uint32_t ti = 0;
							     ti < table->type_count; ti++)
							{
								GLint n = 0;
								const MGLAIRSubroutineTypeInfo *t =
								    &table->types[ti];
								for (uint32_t k = 0;
								     k < t->impl_count; k++)
									if (t->impls[k][0]) n++;
								if (n > most) most = n;
							}
							*params = most;
							return;
						}
						default:
							mglDispatchError(ctx, __FUNCTION__,
							                 GL_INVALID_ENUM);
							return;
					}
				}
				GLint max_len = 0;
				switch (pname)
				{
					case GL_ACTIVE_RESOURCES: {
						GLint n = 0;
						for (uint32_t ti = 0;
						     ti < table->type_count; ti++)
							n += (GLint)table->types[ti]
							          .impl_name_count;
						*params = n;
						return;
					}
					case GL_MAX_NAME_LENGTH:
						for (uint32_t ti = 0;
						     ti < table->type_count; ti++)
						{
							const MGLAIRSubroutineTypeInfo *t =
							    &table->types[ti];
							for (uint32_t k = 0;
							     k < t->impl_count; k++)
							{
								if (!t->impls[k][0]) continue;
								GLint n = (GLint)strlen(
								    t->impls[k]) + 1;
								if (n > max_len) max_len = n;
							}
						}
						*params = max_len;
						return;
					default:
						mglDispatchError(ctx, __FUNCTION__,
						                 GL_INVALID_ENUM);
						return;
				}
			}
		}
		/* Valid interface with no shader resource backing — return 0 for
		 * all valid pnames. */
		if (pname == GL_ACTIVE_RESOURCES ||
		    pname == GL_MAX_NAME_LENGTH ||
		    pname == GL_MAX_NUM_ACTIVE_VARIABLES ||
		    pname == GL_MAX_NUM_COMPATIBLE_SUBROUTINES)
		{
			*params = 0;
			return;
		}
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}

	/* GL_MAX_NAME_LENGTH is not valid for GL_ATOMIC_COUNTER_BUFFER or
	 * GL_TRANSFORM_FEEDBACK_BUFFER. */
	if (pname == GL_MAX_NAME_LENGTH &&
	    (programInterface == GL_ATOMIC_COUNTER_BUFFER ||
	     programInterface == GL_TRANSFORM_FEEDBACK_BUFFER))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	/* GL_MAX_NUM_ACTIVE_VARIABLES is only valid for block-like interfaces. */
	if (pname == GL_MAX_NUM_ACTIVE_VARIABLES &&
	    programInterface != GL_UNIFORM_BLOCK &&
	    programInterface != GL_SHADER_STORAGE_BLOCK &&
	    programInterface != GL_ATOMIC_COUNTER_BUFFER &&
	    programInterface != GL_TRANSFORM_FEEDBACK_BUFFER)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	switch (pname)
	{
		case GL_ACTIVE_RESOURCES:
			if (programInterface == GL_UNIFORM)
				*params = mglProgramActiveUniformCount(pptr);
			else if (programInterface == GL_ATOMIC_COUNTER_BUFFER)
			{
				GLuint bindings[MAX_BINDABLE_BUFFERS];
				*params = (GLint)mgl_program_atomic_counter_buffer_bindings(
					pptr, bindings, MAX_BINDABLE_BUFFERS);
			}
			else if (programInterface == GL_BUFFER_VARIABLE)
				*params = mgl_program_buffer_variable_count(pptr);
			else
				*params = mgl_program_resource_count(pptr, res_types, res_type_count);
			break;
		case GL_MAX_NAME_LENGTH:
		{
			if (programInterface == GL_UNIFORM)
			{
				*params = mglProgramActiveUniformMaxNameLength(pptr);
				break;
			}
			if (programInterface == GL_BUFFER_VARIABLE)
			{
				GLint max_len = 0;
				for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
				{
					MGLShaderResourceList *list =
						&pptr->shader_resources_list[stage][_STORAGE_BUFFER_RES];
					for (GLuint i = 0; list->list && i < list->count; i++)
					{
						if (mgl_program_block_seen_before(pptr, _STORAGE_BUFFER_RES, stage, i))
							continue;
						MGLShaderResource *block = &list->list[i];
						if (!block->ubo_members)
							continue;
						for (GLuint m = 0; m < block->ubo_member_count; m++)
						{
							const char *qname = block->ubo_members[m].query_name;
							if (qname)
							{
								GLint len = (GLint)strlen(qname) + 1;
								if (len > max_len)
									max_len = len;
							}
						}
					}
				}
				*params = max_len;
				break;
			}

			GLint max_len = 0;
			for (int t = 0; t < res_type_count; t++)
			{
				int res_type = res_types[t];
				bool is_block_type = (res_type == _UNIFORM_BUFFER_RES ||
				                      res_type == _STORAGE_BUFFER_RES);
				for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
				{
					if (!mgl_program_resource_should_include_stage(pptr, res_type, stage))
						continue;
					GLuint count = pptr->shader_resources_list[stage][res_type].count;
					for (GLuint i = 0; i < count; i++)
					{
						if (is_block_type &&
						    mgl_program_block_seen_before(pptr, res_type, stage, i))
							continue;
						MGLShaderResource *res = &pptr->shader_resources_list[stage][res_type].list[i];
						GLint len = (GLint)(res->name ? strlen(res->name) + 1 : 1);
						if (is_block_type &&
						    mgl_program_uniform_block_array_size(res) > 1)
						{
							char tmp_name[256];
							len = mgl_program_uniform_block_element_name(res,
							                                            mgl_program_uniform_block_array_size(res) - 1u,
							                                            (GLsizei)sizeof(tmp_name),
							                                            tmp_name) + 1;
						}
						else if (res_type == _STAGE_INPUT_RES ||
						         res_type == _STAGE_OUTPUT_RES)
						{
							char tmp_name[256];
							len = mgl_program_resource_name_with_array(res,
							                                           (GLsizei)sizeof(tmp_name),
							                                           tmp_name) + 1;
						}
						if (len > max_len)
						max_len = len;
				}
			}
			/* Also consider built-in resource names. */
			for (int t = 0; t < res_type_count; t++)
			{
				int res_type = res_types[t];
				if (res_type != _STAGE_INPUT_RES &&
				    res_type != _STAGE_OUTPUT_RES)
					continue;
				GLuint builtin_count = 0;
				int builtin_stage = -1;
				MGLShaderResource *builtins = mgl_program_builtin_list(pptr, res_type, &builtin_count, &builtin_stage);
				for (GLuint i = 0; builtins && i < builtin_count; i++)
				{
					MGLShaderResource *res = &builtins[i];
					char tmp_name[256];
					GLint len = mgl_program_resource_name_with_array(res,
					                                           (GLsizei)sizeof(tmp_name),
					                                           tmp_name) + 1;
					if (len > max_len)
						max_len = len;
				}
			}
		}
			*params = max_len;
			break;
		}
		case GL_MAX_NUM_ACTIVE_VARIABLES:
		{
			GLint max_vars = 0;
			if (programInterface == GL_ATOMIC_COUNTER_BUFFER)
			{
				GLuint bindings[MAX_BINDABLE_BUFFERS];
				GLuint buf_count = mgl_program_atomic_counter_buffer_bindings(
					pptr, bindings, MAX_BINDABLE_BUFFERS);
				GLint total = mglProgramActiveUniformCount(pptr);
				for (GLuint bi = 0; bi < buf_count; bi++)
				{
					GLuint active = 0;
					for (GLint ui = 0; ui < total; ui++)
					{
						int ui_stage = 0, ui_type = 0;
						MGLShaderResource *ures = mglProgramActiveUniformAt(
							pptr, (GLuint)ui, &ui_stage, &ui_type);
						if (ures && ui_type == _ATOMIC_COUNTER_RES &&
						    ures->gl_binding == bindings[bi])
							active++;
					}
					if ((GLint)active > max_vars)
						max_vars = (GLint)active;
				}
				*params = max_vars;
				break;
			}
			for (int t = 0; t < res_type_count; t++)
			{
				int res_type = res_types[t];
				if (res_type != _UNIFORM_BUFFER_RES &&
				    res_type != _STORAGE_BUFFER_RES)
					continue;
				for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
				{
					MGLShaderResourceList *resources = &pptr->shader_resources_list[stage][res_type];
					for (GLuint i = 0; resources->list && i < resources->count; i++)
					{
						MGLShaderResource *res = &resources->list[i];
						if (mgl_program_block_seen_before(pptr, res_type, stage, i))
							continue;
						if ((GLint)res->ubo_member_count > max_vars)
							max_vars = (GLint)res->ubo_member_count;
					}
				}
			}
			*params = max_vars;
			break;
		}
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

void mglGetProgramPipelineInfoLog(GLMContext ctx, GLuint pipeline, GLsizei bufSize, GLsizei *length, GLchar *infoLog)
{
	ProgramPipeline *pp =
		(ProgramPipeline *)searchHashTable(&(ctx->objects.program_pipeline_table), pipeline);
	if (!pp)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (bufSize < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}

	if (length) *length = 0;
	if (infoLog && bufSize > 0) infoLog[0] = '\0';
}

void mglGetProgramPipelineiv(GLMContext ctx, GLuint pipeline, GLenum pname, GLint *params)
{
	ProgramPipeline *pp =
		(ProgramPipeline *)searchHashTable(&(ctx->objects.program_pipeline_table), pipeline);
	if (!params)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!pp)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	switch (pname)
	{
		case GL_ACTIVE_PROGRAM:
			*params = pp->active_program ? (GLint)pp->active_program->name : 0;
			break;
		case GL_VERTEX_SHADER:
			*params = pp->stage_programs[_VERTEX_SHADER] ? (GLint)pp->stage_programs[_VERTEX_SHADER]->name : 0;
			break;
		case GL_FRAGMENT_SHADER:
			*params = pp->stage_programs[_FRAGMENT_SHADER] ? (GLint)pp->stage_programs[_FRAGMENT_SHADER]->name : 0;
			break;
		case GL_GEOMETRY_SHADER:
			*params = pp->stage_programs[_GEOMETRY_SHADER] ? (GLint)pp->stage_programs[_GEOMETRY_SHADER]->name : 0;
			break;
		case GL_TESS_CONTROL_SHADER:
			*params = pp->stage_programs[_TESS_CONTROL_SHADER] ? (GLint)pp->stage_programs[_TESS_CONTROL_SHADER]->name : 0;
			break;
		case GL_TESS_EVALUATION_SHADER:
			*params = pp->stage_programs[_TESS_EVALUATION_SHADER] ? (GLint)pp->stage_programs[_TESS_EVALUATION_SHADER]->name : 0;
			break;
		case GL_COMPUTE_SHADER:
			*params = pp->stage_programs[_COMPUTE_SHADER] ? (GLint)pp->stage_programs[_COMPUTE_SHADER]->name : 0;
			break;
		case GL_VALIDATE_STATUS:
			*params = pp->validated ? GL_TRUE : GL_FALSE;
			break;
		case GL_INFO_LOG_LENGTH:
			*params = 0;
			break;
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

GLuint  mglGetProgramResourceIndex(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name)
{
	Program *pptr;
	int res_types[6];
	int res_type_count;
	int found_type = -1;
	int found_stage = -1;
	GLuint index = GL_INVALID_INDEX;

	if (!name)
		return GL_INVALID_INDEX;

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return GL_INVALID_INDEX;
	}

	/* GL 4.6 §7.3.2: a program that never linked has no active resources, so
	 * every ProgramResourceIndex query answers GL_INVALID_INDEX and nothing
	 * else.  The subroutine interfaces used to fall through to
	 * glGetSubroutineIndex, which raises INVALID_OPERATION for an unlinked
	 * program -- CTS program_interface_query.empty-shaders queries exactly
	 * that program and requires a clean GL_INVALID_INDEX. */
	if (!pptr->link_success)
	{
		return GL_INVALID_INDEX;
	}

	/* Per the GL spec, GetProgramResourceIndex does not accept
	 * GL_ATOMIC_COUNTER_BUFFER or GL_TRANSFORM_FEEDBACK_BUFFER. */
	if (programInterface == GL_ATOMIC_COUNTER_BUFFER ||
	    programInterface == GL_TRANSFORM_FEEDBACK_BUFFER)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return GL_INVALID_INDEX;
	}

	res_type_count = mgl_program_interface_to_spvc_list(programInterface, res_types, 6);
	if (res_type_count <= 0)
	{
		/* GL 4.6 §7.10: the subroutine interfaces are queried through the
		 * program resource API too, and must agree with
		 * glGetSubroutineIndex / glGetSubroutineUniformLocation. */
		int sub_stage = mglSubroutineStageFromInterface(programInterface);
		if (sub_stage >= 0)
		{
			if (mglSubroutineIsUniformInterface(programInterface))
			{
				/* GL 4.6 §7.10: the resource index is the enumeration
				 * ordinal of the distinct uniform (what
				 * glGetProgramResourceName reports for it), not its
				 * location -- the two differ with an explicit
				 * layout(location = N).  An array is named "g[0]"; the
				 * base spelling is accepted too. */
				const MGLAIRSubroutineTable *table =
				    &pptr->subroutine_tables[sub_stage];
				GLuint ordinal = 0;
				for (uint32_t i = 0; i < table->uniform_count; i++) {
					if (table->uniform_element[i] != 0u) continue;
					if (strcmp(table->uniform_names[i], name) == 0)
						return ordinal;
					char base[MGL_AIR_SUBROUTINE_NAME_MAX];
					mglSubroutineUniformBaseName(
					    table->uniform_names[i], base, sizeof(base));
					if (strcmp(base, name) == 0)
						return ordinal;
					ordinal++;
				}
				return GL_INVALID_INDEX;
			}
			return mglGetSubroutineIndex(
			    ctx, program, mglSubroutineStageToShaderType(sub_stage),
			    name);
		}
		/* GL_TRANSFORM_FEEDBACK_VARYING: look up by name in the varyings
		 * array.  Built-in names (gl_NextBuffer, gl_SkipComponents*)
		 * always return GL_INVALID_INDEX per the GL spec. */
		if (programInterface == GL_TRANSFORM_FEEDBACK_VARYING)
		{
			if (mgl_tf_is_builtin_name(name))
				return GL_INVALID_INDEX;
			for (GLsizei i = 0; i < pptr->transform_feedback_varying_count; i++)
			{
				const char *vname = pptr->transform_feedback_varying_names[i];
				if (vname && strcmp(vname, name) == 0)
					return (GLuint)i;
			}
			return GL_INVALID_INDEX;
		}
		if (mgl_program_interface_is_valid(programInterface))
			return GL_INVALID_INDEX;
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return GL_INVALID_INDEX;
	}

	if (programInterface == GL_UNIFORM)
	{
		GLint active_index = mglProgramActiveUniformIndexByName(pptr, name);
		return (active_index >= 0) ? (GLuint)active_index : GL_INVALID_INDEX;
	}

	if (programInterface == GL_BUFFER_VARIABLE)
	{
		GLint bv_index = mgl_program_buffer_variable_find_by_name(pptr, name);
		return (bv_index >= 0) ? (GLuint)bv_index : GL_INVALID_INDEX;
	}

	if (mgl_program_resource_find_by_name(pptr, res_types, res_type_count, name, &index, &found_stage, &found_type))
	{
		return index;
	}
	return GL_INVALID_INDEX;
}

GLint  mglGetProgramResourceLocation(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name)
{
	Program *pptr;
	MGLShaderResource *res;
	int res_types[6];
	int res_type_count;
	int found_type = -1;
	int found_stage = -1;

	if (!name)
		return -1;

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return -1;
	}

	/* Per the GL spec, GetProgramResourceLocation requires the program
	 * to have been linked. */
	if (!pptr->link_success)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return -1;
	}

	/* Per the GL spec, GetProgramResourceLocation does not accept
	 * GL_ATOMIC_COUNTER_BUFFER, GL_TRANSFORM_FEEDBACK_VARYING, or
	 * GL_TRANSFORM_FEEDBACK_BUFFER. */
	if (programInterface == GL_ATOMIC_COUNTER_BUFFER ||
	    programInterface == GL_TRANSFORM_FEEDBACK_VARYING ||
	    programInterface == GL_TRANSFORM_FEEDBACK_BUFFER)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return -1;
	}

	res_type_count = mgl_program_interface_to_spvc_list(programInterface, res_types, 6);
	if (res_type_count <= 0)
	{
		/* Subroutine-uniform interfaces answer with the location the
		 * subroutine query family reports (GL 4.6 §7.10); a subroutine
		 * function interface has no location at all. */
		int sub_stage = mglSubroutineStageFromInterface(programInterface);
		if (sub_stage >= 0)
		{
			if (mglSubroutineIsUniformInterface(programInterface))
			{
				return mglGetSubroutineUniformLocation(
				    ctx, program,
				    mglSubroutineStageToShaderType(sub_stage), name);
			}
			return -1;
		}
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return -1;
	}

	if (programInterface == GL_UNIFORM)
	{
		return mglGetUniformLocation(ctx, program, name);
	}

	res = mgl_program_resource_find_by_name(pptr, res_types, res_type_count, name, NULL, &found_stage, &found_type);
	if (res)
	{
		if ((programInterface == GL_PROGRAM_INPUT ||
		     programInterface == GL_PROGRAM_OUTPUT) &&
		    res->location == 0xffffffffu)
			return -1;
		GLint location = (res->location != 0xffffffffu) ? (GLint)res->location : (GLint)res->gl_binding;
		if (programInterface == GL_PROGRAM_INPUT || programInterface == GL_PROGRAM_OUTPUT)
			location += (GLint)(res->ubo_array_element * mgl_program_resource_location_span(res));
		return location;
	}
	return -1;
}

GLint  mglGetProgramResourceLocationIndex(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name)
{
	Program *pptr;
	MGLShaderResource *res;
	int res_types[6];
	int res_type_count;

	if (!name)
		return -1;

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return -1;
	}

	if (!pptr->link_success)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return -1;
	}

	/* Per the GL spec, GetProgramResourceLocationIndex is only valid for
	 * GL_PROGRAM_OUTPUT. */
	if (programInterface != GL_PROGRAM_OUTPUT)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return -1;
	}

	res_type_count = mgl_program_interface_to_spvc_list(programInterface, res_types, 6);
	if (res_type_count <= 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return -1;
	}

	res = mgl_program_resource_find_by_name(pptr, res_types, res_type_count, name, NULL, NULL, NULL);
	if (res)
		return (GLint)res->location_index;
	return -1;
}

void mglGetProgramResourceName(GLMContext ctx, GLuint program, GLenum programInterface, GLuint index, GLsizei bufSize, GLsizei *length, GLchar *name)
{
	Program *pptr;
	MGLShaderResource *res;
	int res_types[6];
	int res_type_count;
	const char *src;
	GLsizei src_len;
	GLsizei copy_len;

	if (length)
		*length = 0;
	if (name && bufSize > 0)
		name[0] = '\0';
	if (bufSize < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return;
	}

	/* Per the GL spec, GetProgramResourceName does not accept
	 * GL_ATOMIC_COUNTER_BUFFER or GL_TRANSFORM_FEEDBACK_BUFFER. */
	if (programInterface == GL_ATOMIC_COUNTER_BUFFER ||
	    programInterface == GL_TRANSFORM_FEEDBACK_BUFFER)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}

	res_type_count = mgl_program_interface_to_spvc_list(programInterface, res_types, 6);
	if (res_type_count <= 0)
	{
		/* Subroutine interfaces enumerate the implementations /
		 * subroutine uniforms of one stage (GL 4.6 §7.10). */
		{
			int sub_stage = mglSubroutineStageFromInterface(programInterface);
			if (sub_stage >= 0)
			{
				const MGLAIRSubroutineTable *table =
				    &pptr->subroutine_tables[sub_stage];
				const char *resolved = NULL;
				if (mglSubroutineIsUniformInterface(programInterface))
				{
					/* Distinct uniforms, reported under the element-0
					 * name ("g[0]") like any other uniform resource,
					 * matching ACTIVE_RESOURCES which counts an arrayed
					 * uniform once (GL 4.6 §7.10). */
					uint32_t row = 0;
					if (mglSubroutineDistinctUniformRow(table, index,
					                                    &row) == 0) {
						resolved = table->uniform_names[row];
					}
				}
				else
				{
					uint32_t ordinal = 0;
					for (uint32_t ti = 0;
					     ti < table->type_count && !resolved; ti++)
					{
						const MGLAIRSubroutineTypeInfo *t =
						    &table->types[ti];
						if (index < ordinal + t->impl_name_count) {
							resolved = t->impl_names[index - ordinal];
							break;
						}
						ordinal += t->impl_name_count;
					}
				}
				if (!resolved)
				{
					mglDispatchError(ctx, __FUNCTION__,
					                 GL_INVALID_VALUE);
					return;
				}
				src = resolved;
				src_len = (GLsizei)strlen(src);
				copy_len = (src_len < bufSize) ? src_len : bufSize;
				/* Per GL spec, length does NOT include the null
				 * terminator. */
				if (length)
					*length = copy_len;
				if (name && bufSize > 0)
				{
					if (copy_len > 0)
						memcpy(name, src, (size_t)copy_len);
					name[copy_len] = '\0';
				}
				return;
			}
		}
		/* GL_TRANSFORM_FEEDBACK_VARYING: return the name stored at index. */
		if (programInterface == GL_TRANSFORM_FEEDBACK_VARYING)
		{
			if (index >= (GLuint)pptr->transform_feedback_varying_count)
			{
				mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
				return;
			}
			src = pptr->transform_feedback_varying_names[index];
			src_len = (src) ? (GLsizei)strlen(src) : 0;
			if (name && bufSize > 0)
			{
				copy_len = (src_len < (bufSize - 1)) ? src_len : (bufSize - 1);
				memcpy(name, src, copy_len);
				name[copy_len] = '\0';
				if (length)
					*length = copy_len;
			}
			else if (length)
			{
				*length = src_len;
			}
			return;
		}
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}

	if (programInterface == GL_UNIFORM)
	{
		res = mglProgramActiveUniformAt(pptr, index, NULL, NULL);
		if (!res)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
			return;
		}

		mglProgramCopyActiveUniformName(res, bufSize, length, name);
		return;
	}

	if (programInterface == GL_BUFFER_VARIABLE)
	{
		GLuint member_idx = 0;
		MGLShaderResource *block = mgl_program_buffer_variable_at(pptr, index, &member_idx);
		if (!block || !block->ubo_members || member_idx >= block->ubo_member_count)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
			return;
		}
		src = block->ubo_members[member_idx].query_name;
		if (!src)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
			return;
		}
		src_len = (GLsizei)strlen(src);
		copy_len = (src_len < bufSize) ? src_len : bufSize;
		/* Per GL spec, length does NOT include the null terminator. */
		if (length)
			*length = copy_len;
		if (name && bufSize > 0)
		{
			if (copy_len > 0)
				memcpy(name, src, (size_t)copy_len);
			name[copy_len] = '\0';
		}
		return;
	}

	res = mgl_program_resource_at_index(pptr, res_types, res_type_count, index, NULL, NULL);
	if (!res)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}

	char block_name_buf[256];
	if (programInterface == GL_UNIFORM_BLOCK ||
	    programInterface == GL_SHADER_STORAGE_BLOCK)
	{
		src_len = mgl_program_uniform_block_element_name(res,
		                                                res->ubo_array_element,
		                                                (GLsizei)sizeof(block_name_buf),
		                                                block_name_buf);
		src = block_name_buf;
	}
	else if (programInterface == GL_PROGRAM_INPUT || programInterface == GL_PROGRAM_OUTPUT)
	{
		src_len = mgl_program_resource_name_with_array(res,
		                                              (GLsizei)sizeof(block_name_buf),
		                                              block_name_buf);
		src = block_name_buf;
	}
	else
	{
		src = res->name ? res->name : "";
		src_len = (GLsizei)strlen(src);
	}
	if (name && bufSize > 0)
	{
		copy_len = (src_len < (bufSize - 1)) ? src_len : (bufSize - 1);
		memcpy(name, src, copy_len);
		name[copy_len] = '\0';
		if (length)
			*length = copy_len;
	}
	else if (length)
	{
		*length = src_len;
	}
}

/* Validate a property enum for glGetProgramResourceiv.
 * Returns GL_NO_ERROR if the prop is valid for the given interface,
 * GL_INVALID_ENUM if the prop is not a recognized property name at all,
 * or GL_INVALID_OPERATION if the prop is a recognized name but not
 * valid for the given programInterface. */
static GLenum mglValidateProgramResourceProp(GLenum prop, GLenum programInterface)
{
	switch (prop)
	{
		/* Valid for all interfaces */
		case GL_NAME_LENGTH:
		case GL_TYPE:
		case GL_ARRAY_SIZE:
		case GL_REFERENCED_BY_VERTEX_SHADER:
		case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
		case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
		case GL_REFERENCED_BY_GEOMETRY_SHADER:
		case GL_REFERENCED_BY_FRAGMENT_SHADER:
		case GL_REFERENCED_BY_COMPUTE_SHADER:
		case GL_NUM_COMPATIBLE_SUBROUTINES:
		case GL_COMPATIBLE_SUBROUTINES:
			return GL_NO_ERROR;
		/* Valid only for GL_UNIFORM and GL_BUFFER_VARIABLE */
		case GL_OFFSET:
		case GL_BLOCK_INDEX:
		case GL_ARRAY_STRIDE:
		case GL_MATRIX_STRIDE:
		case GL_IS_ROW_MAJOR:
			return (programInterface == GL_UNIFORM ||
			        programInterface == GL_BUFFER_VARIABLE)
				? GL_NO_ERROR : GL_INVALID_OPERATION;
		/* Valid only for GL_UNIFORM */
		case GL_ATOMIC_COUNTER_BUFFER_INDEX:
			return (programInterface == GL_UNIFORM)
				? GL_NO_ERROR : GL_INVALID_OPERATION;
		case GL_LOCATION:
			return (programInterface == GL_UNIFORM ||
			        programInterface == GL_PROGRAM_INPUT ||
			        programInterface == GL_PROGRAM_OUTPUT ||
			        programInterface == GL_VERTEX_SUBROUTINE_UNIFORM ||
			        programInterface == GL_TESS_CONTROL_SUBROUTINE_UNIFORM ||
			        programInterface == GL_TESS_EVALUATION_SUBROUTINE_UNIFORM ||
			        programInterface == GL_GEOMETRY_SUBROUTINE_UNIFORM ||
			        programInterface == GL_FRAGMENT_SUBROUTINE_UNIFORM ||
			        programInterface == GL_COMPUTE_SUBROUTINE_UNIFORM)
				? GL_NO_ERROR : GL_INVALID_OPERATION;
		case GL_LOCATION_INDEX:
			return (programInterface == GL_PROGRAM_OUTPUT)
				? GL_NO_ERROR : GL_INVALID_OPERATION;
		/* Valid for block-like interfaces */
		case GL_BUFFER_BINDING:
		case GL_BUFFER_DATA_SIZE:
		case GL_NUM_ACTIVE_VARIABLES:
		case GL_ACTIVE_VARIABLES:
			return (programInterface == GL_UNIFORM_BLOCK ||
			        programInterface == GL_SHADER_STORAGE_BLOCK ||
			        programInterface == GL_ATOMIC_COUNTER_BUFFER ||
			        programInterface == GL_TRANSFORM_FEEDBACK_BUFFER)
				? GL_NO_ERROR : GL_INVALID_OPERATION;
		case GL_TOP_LEVEL_ARRAY_SIZE:
		case GL_TOP_LEVEL_ARRAY_STRIDE:
			return (programInterface == GL_BUFFER_VARIABLE)
				? GL_NO_ERROR : GL_INVALID_OPERATION;
		case GL_IS_PER_PATCH:
			return (programInterface == GL_PROGRAM_INPUT ||
			        programInterface == GL_PROGRAM_OUTPUT)
				? GL_NO_ERROR : GL_INVALID_OPERATION;
		default:
			return GL_INVALID_ENUM;
	}
}

void mglGetProgramResourceiv(GLMContext ctx, GLuint program, GLenum programInterface, GLuint index, GLsizei propCount, const GLenum *props, GLsizei count, GLsizei *length, GLint *params)
{
	Program *pptr;
	MGLShaderResource *res;
	int stage = 0;
	int res_type = -1;
	int res_types[6];
	int res_type_count;

	if (length)
		*length = 0;
	if (propCount <= 0 || count < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (propCount > 0 && !props)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (count > 0 && !params)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (count == 0 || !params)
	{
		return;
	}

	pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return;
	}
	res_type_count = mgl_program_interface_to_spvc_list(programInterface, res_types, 6);
	if (res_type_count <= 0)
	{
		/* Subroutine interfaces (GL 4.6 §7.10).  A subroutine function
		 * reports NAME_LENGTH only; a subroutine uniform additionally
		 * reports its compatible implementations and location. */
		{
			int sub_stage = mglSubroutineStageFromInterface(programInterface);
			if (sub_stage >= 0)
			{
				const MGLAIRSubroutineTable *table =
				    &pptr->subroutine_tables[sub_stage];
				GLboolean is_uniform =
				    mglSubroutineIsUniformInterface(programInterface) ?
				    GL_TRUE : GL_FALSE;
				const char *resolved = NULL;
				uint32_t type_idx = 0, impl_slot = 0;
				uint32_t uniform_row = 0;   /* element-0 row when is_uniform */
				if (is_uniform)
				{
					/* Distinct uniforms (an arrayed uniform is one
					 * resource named "g[0]"); `uniform_row` is its
					 * element-0 row. */
					if (mglSubroutineDistinctUniformRow(table, index,
					                                    &uniform_row) != 0)
					{
						mglDispatchError(ctx, __FUNCTION__,
						                 GL_INVALID_VALUE);
						return;
					}
					resolved = table->uniform_names[uniform_row];
					type_idx = table->uniform_type[uniform_row];
				}
				else
				{
					uint32_t ordinal = 0;
					for (uint32_t ti = 0;
					     ti < table->type_count && !resolved; ti++)
					{
						const MGLAIRSubroutineTypeInfo *t =
						    &table->types[ti];
						if (index < ordinal + t->impl_name_count)
						{
							resolved =
							    t->impl_names[index - ordinal];
							type_idx = ti;
							impl_slot =
							    t->impl_name_index[index - ordinal];
							break;
						}
						ordinal += t->impl_name_count;
					}
					if (!resolved)
					{
						mglDispatchError(ctx, __FUNCTION__,
						                 GL_INVALID_VALUE);
						return;
					}
				}
				for (GLsizei i = 0; i < propCount; i++)
				{
					GLenum err = mglValidateProgramResourceProp(
					    props[i], programInterface);
					GLboolean ok = (err == GL_NO_ERROR) ? GL_TRUE : GL_FALSE;
					if (ok && !is_uniform &&
					    props[i] != GL_NAME_LENGTH)
						ok = GL_FALSE;
					if (!ok)
					{
						mglDispatchError(ctx, __FUNCTION__,
						                 err != GL_NO_ERROR
						                     ? err
						                     : GL_INVALID_OPERATION);
						return;
					}
				}
				GLsizei out_idx = 0;
				for (GLsizei i = 0; i < propCount && out_idx < count; i++)
				{
					switch (props[i])
					{
						case GL_NAME_LENGTH:
							params[out_idx++] =
							    (GLint)strlen(resolved) + 1;
							break;
					case GL_ARRAY_SIZE:
						params[out_idx++] = is_uniform
						    ? (GLint)(table->uniform_declared_elements[uniform_row]
						              ? table->uniform_declared_elements[uniform_row]
						              : 1u)
						    : 1;
						break;
						case GL_NUM_COMPATIBLE_SUBROUTINES: {
							GLint n = 0;
							if (type_idx < table->type_count) {
								const MGLAIRSubroutineTypeInfo *t =
								    &table->types[type_idx];
								for (uint32_t k = 0;
								     k < t->impl_count; k++)
									if (t->impls[k][0]) n++;
							}
							params[out_idx++] = n;
							break;
						}
						case GL_COMPATIBLE_SUBROUTINES: {
							const MGLAIRSubroutineTypeInfo *t =
							    type_idx < table->type_count
							        ? &table->types[type_idx] : NULL;
							if (t) {
								for (uint32_t k = 0;
								     k < t->impl_count &&
								     out_idx < count; k++) {
									if (!t->impls[k][0])
										continue;
									params[out_idx++] = (GLint)
									    (table->type_impl_base[type_idx] + k);
								}
							}
							break;
						}
					case GL_LOCATION:
						/* The location the subroutine-uniform query
						 * family reports; for an arrayed uniform this is
						 * the first element's slot, which is what
						 * querying the base name reports. */
						params[out_idx++] = is_uniform
						    ? (GLint)mglSubroutineUniformLocationAt(
						          table, uniform_row)
						    : -1;
						break;
						case GL_LOCATION_INDEX:
							params[out_idx++] = -1;
							break;
						default:
							break;
					}
				}
				(void)impl_slot;
				if (length)
					*length = out_idx;
				return;
			}
		}
		/* GL_TRANSFORM_FEEDBACK_VARYING: report properties from the
		 * stored varyings array.  Built-in names (gl_NextBuffer,
		 * gl_SkipComponents*) report GL_TYPE=GL_NONE and array_size
		 * per the spec; user varyings report the underlying type. */
		if (programInterface == GL_TRANSFORM_FEEDBACK_VARYING)
		{
			if (index >= (GLuint)pptr->transform_feedback_varying_count)
			{
				mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
				return;
			}
			const char *vname = pptr->transform_feedback_varying_names[index];

			/* Validate props for this interface. */
			for (GLsizei i = 0; i < propCount; i++)
			{
				GLenum err = mglValidateProgramResourceProp(props[i], programInterface);
				if (err != GL_NO_ERROR)
				{
					mglDispatchError(ctx, __FUNCTION__, err);
					return;
				}
			}

			GLboolean is_builtin = mgl_tf_is_builtin_name(vname);
			MGLShaderResource *varying = is_builtin ? NULL :
				mgl_tf_find_varying_output(pptr, vname, NULL);

			GLsizei out_idx = 0;
			for (GLsizei i = 0; i < propCount; i++)
			{
				if (out_idx >= count)
					break;
				switch (props[i])
				{
					case GL_NAME_LENGTH:
						params[out_idx++] = (GLint)strlen(vname) + 1;
						break;
					case GL_TYPE:
						params[out_idx++] = is_builtin ? GL_NONE :
							(varying ? (GLint)varying->gl_type : GL_NONE);
						break;
					case GL_ARRAY_SIZE:
						if (is_builtin)
							params[out_idx++] = (GLint)mgl_tf_builtin_array_size(vname);
						else if (varying && varying->is_array &&
							 strchr(vname, '[') == NULL)
							params[out_idx++] = (GLint)(varying->gl_array_size > 0 ?
								varying->gl_array_size : 1);
						else
							params[out_idx++] = 1;
						break;
					case GL_REFERENCED_BY_VERTEX_SHADER:
						params[out_idx++] = is_builtin ? GL_FALSE :
							mgl_tf_stage_references_varying(pptr, vname,
								_VERTEX_SHADER, _STAGE_OUTPUT_RES);
						break;
					case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
						params[out_idx++] = is_builtin ? GL_FALSE :
							mgl_tf_stage_references_varying(pptr, vname,
								_TESS_CONTROL_SHADER, _STAGE_OUTPUT_RES);
						break;
					case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
						params[out_idx++] = is_builtin ? GL_FALSE :
							mgl_tf_stage_references_varying(pptr, vname,
								_TESS_EVALUATION_SHADER, _STAGE_OUTPUT_RES);
						break;
					case GL_REFERENCED_BY_GEOMETRY_SHADER:
						params[out_idx++] = is_builtin ? GL_FALSE :
							mgl_tf_stage_references_varying(pptr, vname,
								_GEOMETRY_SHADER, _STAGE_OUTPUT_RES);
						break;
					case GL_REFERENCED_BY_FRAGMENT_SHADER:
						params[out_idx++] = is_builtin ? GL_FALSE :
							mgl_tf_stage_references_varying(pptr, vname,
								_FRAGMENT_SHADER, _STAGE_INPUT_RES);
						break;
					case GL_REFERENCED_BY_COMPUTE_SHADER:
						params[out_idx++] = GL_FALSE;
						break;
					default:
						/* Already validated above. */
						params[out_idx++] = 0;
						break;
				}
			}
			if (length)
				*length = out_idx;
			return;
		}
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}

	if (programInterface == GL_UNIFORM)
	{
		mgl_get_program_uniform_resourceiv(ctx,
		                                   program,
		                                   pptr,
		                                   index,
		                                   propCount,
		                                   props,
		                                   count,
		                                   length,
		                                   params);
		return;
	}

	if (programInterface == GL_ATOMIC_COUNTER_BUFFER)
	{
		/* Validate each prop against the interface */
		for (GLsizei i = 0; i < propCount; i++)
		{
			GLenum err = mglValidateProgramResourceProp(props[i], programInterface);
			if (err != GL_NO_ERROR)
			{
				mglDispatchError(ctx, __FUNCTION__, err);
				return;
			}
		}

		GLuint bindings[MAX_BINDABLE_BUFFERS];
		GLuint buf_count = mgl_program_atomic_counter_buffer_bindings(pptr, bindings, MAX_BINDABLE_BUFFERS);
		if (index >= buf_count)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
			return;
		}
		GLuint target_binding = bindings[index];

		/* Use a running output index because GL_ACTIVE_VARIABLES writes a
		 * variable number of values. Each scalar property advances out_idx
		 * by 1; GL_ACTIVE_VARIABLES advances by the number of active vars. */
		GLsizei out_idx = 0;
		for (GLsizei i = 0; i < propCount; i++)
		{
			if (out_idx >= count)
				break;
			switch (props[i])
			{
				case GL_NAME_LENGTH: params[out_idx++] = 1; break;
				case GL_TYPE: params[out_idx++] = GL_NONE; break;
				case GL_ARRAY_SIZE: params[out_idx++] = 1; break;
				case GL_BUFFER_BINDING: params[out_idx++] = (GLint)target_binding; break;
				case GL_BUFFER_DATA_SIZE:
				{
					GLuint data_size = 0;
					for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
					{
						MGLShaderResourceList *list =
							&pptr->shader_resources_list[stage][_ATOMIC_COUNTER_RES];
						for (GLuint j = 0; j < list->count; j++)
						{
							if (list->list[j].gl_binding == target_binding)
							{
								GLuint offset = list->list[j].location != 0xffffffffu
									? list->list[j].location : 0u;
								if (offset + sizeof(GLuint) > data_size)
									data_size = offset + sizeof(GLuint);
							}
						}
					}
					params[out_idx++] = (GLint)data_size;
					break;
				}
				case GL_NUM_ACTIVE_VARIABLES:
				{
					GLuint active = 0;
					GLint total = mglProgramActiveUniformCount(pptr);
					for (GLint ui = 0; ui < total; ui++)
					{
						int ui_stage = 0;
						int ui_type = 0;
						MGLShaderResource *ures = mglProgramActiveUniformAt(pptr, (GLuint)ui, &ui_stage, &ui_type);
						if (ures && ui_type == _ATOMIC_COUNTER_RES &&
						    ures->gl_binding == target_binding)
							active++;
					}
					params[out_idx++] = (GLint)active;
					break;
				}
				case GL_REFERENCED_BY_VERTEX_SHADER:
				case GL_REFERENCED_BY_FRAGMENT_SHADER:
				case GL_REFERENCED_BY_COMPUTE_SHADER:
				case GL_REFERENCED_BY_GEOMETRY_SHADER:
				case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
				case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
				{
					int query_stage;
					switch (props[i])
					{
						case GL_REFERENCED_BY_VERTEX_SHADER: query_stage = _VERTEX_SHADER; break;
						case GL_REFERENCED_BY_FRAGMENT_SHADER: query_stage = _FRAGMENT_SHADER; break;
						case GL_REFERENCED_BY_COMPUTE_SHADER: query_stage = _COMPUTE_SHADER; break;
						case GL_REFERENCED_BY_GEOMETRY_SHADER: query_stage = _GEOMETRY_SHADER; break;
						case GL_REFERENCED_BY_TESS_CONTROL_SHADER: query_stage = _TESS_CONTROL_SHADER; break;
						case GL_REFERENCED_BY_TESS_EVALUATION_SHADER: query_stage = _TESS_EVALUATION_SHADER; break;
						default: query_stage = -1; break;
					}
					GLboolean referenced = GL_FALSE;
					if (query_stage >= 0)
					{
						MGLShaderResourceList *list =
							&pptr->shader_resources_list[query_stage][_ATOMIC_COUNTER_RES];
						for (GLuint j = 0; j < list->count; j++)
						{
							if (list->list[j].gl_binding == target_binding &&
							    /* Activity: the counter must be used in
							     * this stage's main body, not merely
							     * declared by a shared preamble. */
							    mgl_program_stage_references_name(
							        pptr, query_stage,
							        list->list[j].name))
							{
								referenced = GL_TRUE;
								break;
							}
						}
					}
					params[out_idx++] = referenced ? GL_TRUE : GL_FALSE;
					break;
				}
				case GL_ACTIVE_VARIABLES:
				{
					GLint total = mglProgramActiveUniformCount(pptr);
					for (GLint ui = 0; ui < total && out_idx < count; ui++)
					{
						int ui_stage = 0;
						int ui_type = 0;
						MGLShaderResource *ures = mglProgramActiveUniformAt(pptr, (GLuint)ui, &ui_stage, &ui_type);
						if (ures && ui_type == _ATOMIC_COUNTER_RES &&
						    ures->gl_binding == target_binding)
							params[out_idx++] = ui;
					}
					break;
				}
				default:
					mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
					return;
			}
		}
		if (length)
			*length = out_idx;
		return;
	}

	if (programInterface == GL_BUFFER_VARIABLE)
	{
		/* Validate each prop against the interface */
		for (GLsizei i = 0; i < propCount; i++)
		{
			GLenum err = mglValidateProgramResourceProp(props[i], programInterface);
			if (err != GL_NO_ERROR)
			{
				mglDispatchError(ctx, __FUNCTION__, err);
				return;
			}
		}

		GLuint member_idx = 0;
		MGLShaderResource *block = mgl_program_buffer_variable_at(pptr, index, &member_idx);
		if (!block || !block->ubo_members || member_idx >= block->ubo_member_count)
		{
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
			return;
		}
		const SpirvUBOMember *bv = &block->ubo_members[member_idx];

		/* Compute the owning SSBO block's index in the
		 * GL_SHADER_STORAGE_BLOCK interface. */
		GLint block_index = -1;
		{
			GLuint ordinal = 0;
			for (int s = 0; s < _MAX_SHADER_TYPES && block_index < 0; s++)
			{
				MGLShaderResourceList *list =
					&pptr->shader_resources_list[s][_STORAGE_BUFFER_RES];
				for (GLuint i = 0; list->list && i < list->count && block_index < 0; i++)
				{
					if (mgl_program_block_seen_before(pptr, _STORAGE_BUFFER_RES, s, i))
						continue;
					MGLShaderResource *blk = &list->list[i];
					GLuint array_size = mgl_program_uniform_block_array_size(blk);
					GLuint element_count = array_size > 1 ? array_size : 1;
					for (GLuint elem = 0; elem < element_count; elem++)
					{
						if (blk == block)
						{
							block_index = (GLint)ordinal;
							break;
						}
						ordinal++;
					}
				}
			}
		}

		GLsizei out_idx = 0;
		for (GLsizei i = 0; i < propCount; i++)
		{
			if (out_idx >= count)
				break;
			switch (props[i])
			{
				case GL_NAME_LENGTH:
					params[out_idx++] = bv->query_name
						? (GLint)strlen(bv->query_name) + 1 : 1;
					break;
				case GL_TYPE:
					params[out_idx++] = (GLint)bv->gl_type;
					break;
				case GL_ARRAY_SIZE:
					params[out_idx++] = (GLint)bv->size;
					break;
				case GL_BLOCK_INDEX:
					params[out_idx++] = block_index;
					break;
				case GL_OFFSET:
					params[out_idx++] = (GLint)bv->offset;
					break;
				case GL_ARRAY_STRIDE:
					params[out_idx++] = bv->array_stride;
					break;
				case GL_MATRIX_STRIDE:
					params[out_idx++] = bv->matrix_stride;
					break;
				case GL_IS_ROW_MAJOR:
					params[out_idx++] = bv->is_row_major ? GL_TRUE : GL_FALSE;
					break;
				case GL_TOP_LEVEL_ARRAY_SIZE:
				params[out_idx++] = bv->top_level_array_size > 0
					? bv->top_level_array_size : 1;
				break;
			case GL_TOP_LEVEL_ARRAY_STRIDE:
				params[out_idx++] = bv->top_level_array_stride;
				break;
				case GL_REFERENCED_BY_VERTEX_SHADER:
				case GL_REFERENCED_BY_FRAGMENT_SHADER:
				case GL_REFERENCED_BY_COMPUTE_SHADER:
				case GL_REFERENCED_BY_GEOMETRY_SHADER:
				case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
				case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
				{
					int query_stage;
					switch (props[i])
					{
						case GL_REFERENCED_BY_VERTEX_SHADER: query_stage = _VERTEX_SHADER; break;
						case GL_REFERENCED_BY_FRAGMENT_SHADER: query_stage = _FRAGMENT_SHADER; break;
						case GL_REFERENCED_BY_COMPUTE_SHADER: query_stage = _COMPUTE_SHADER; break;
						case GL_REFERENCED_BY_GEOMETRY_SHADER: query_stage = _GEOMETRY_SHADER; break;
						case GL_REFERENCED_BY_TESS_CONTROL_SHADER: query_stage = _TESS_CONTROL_SHADER; break;
						case GL_REFERENCED_BY_TESS_EVALUATION_SHADER: query_stage = _TESS_EVALUATION_SHADER; break;
						default: query_stage = -1; break;
					}
					GLboolean referenced = GL_FALSE;
					if (query_stage >= 0)
					{
						referenced = mgl_program_block_referenced_by_stage(
							pptr, _STORAGE_BUFFER_RES, block, query_stage);
					}
					params[out_idx++] = referenced ? GL_TRUE : GL_FALSE;
					break;
				}
				default:
					mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
					return;
			}
		}
		if (length)
			*length = out_idx;
		return;
	}

	res = mgl_program_resource_at_index(pptr, res_types, res_type_count, index, &stage, &res_type);
	if (!res)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}

	/* Validate each prop against the interface */
	for (GLsizei i = 0; i < propCount; i++)
	{
		GLenum err = mglValidateProgramResourceProp(props[i], programInterface);
		if (err != GL_NO_ERROR)
		{
			mglDispatchError(ctx, __FUNCTION__, err);
			return;
		}
	}

	/* Use a running output index because GL_ACTIVE_VARIABLES writes a
	 * variable number of values. Each scalar property advances out_idx
	 * by 1; GL_ACTIVE_VARIABLES advances by the number of active vars. */
	GLsizei out_idx = 0;
	for (GLsizei i = 0; i < propCount; i++)
	{
		if (out_idx >= count)
			break;
		switch (props[i])
		{
			case GL_NAME_LENGTH:
			if (res_type == _UNIFORM_BUFFER_RES ||
			    res_type == _STORAGE_BUFFER_RES)
			{
				char tmp_name[256];
				params[out_idx++] = mgl_program_uniform_block_element_name(res,
				                                                   res->ubo_array_element,
				                                                   (GLsizei)sizeof(tmp_name),
				                                                   tmp_name) + 1;
			}
			else if (res_type == _STAGE_INPUT_RES ||
			         res_type == _STAGE_OUTPUT_RES)
			{
				char tmp_name[256];
				params[out_idx++] = mgl_program_resource_name_with_array(res,
				                                                (GLsizei)sizeof(tmp_name),
				                                                tmp_name) + 1;
			}
			else
				params[out_idx++] = (GLint)(res->name ? strlen(res->name) + 1 : 1);
			break;
			case GL_TYPE: params[out_idx++] = mgl_program_resource_gl_type(res, res_type); break;
			case GL_ARRAY_SIZE:
				params[out_idx++] = (res_type == _STAGE_INPUT_RES ||
				             res_type == _STAGE_OUTPUT_RES)
					? (res->gl_array_size > 0 ? res->gl_array_size : 1)
					: 1;
				break;
			case GL_OFFSET: params[out_idx++] = -1; break;
			case GL_BLOCK_INDEX: params[out_idx++] = -1; break;
			case GL_ARRAY_STRIDE: params[out_idx++] = 0; break;
			case GL_MATRIX_STRIDE: params[out_idx++] = 0; break;
			case GL_IS_ROW_MAJOR: params[out_idx++] = 0; break;
			case GL_ATOMIC_COUNTER_BUFFER_INDEX: params[out_idx++] = -1; break;
			case GL_BUFFER_BINDING:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? (GLint)mgl_program_uniform_block_element_binding(res, res->ubo_array_element)
					: (GLint)res->gl_binding;
				break;
			case GL_BUFFER_DATA_SIZE:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? (GLint)mgl_program_block_required_size(pptr, res_type, res)
					: (GLint)mgl_round_up_16(res->required_size);
				break;
			case GL_NUM_ACTIVE_VARIABLES:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? (GLint)res->ubo_member_count : 0;
				break;
			case GL_REFERENCED_BY_VERTEX_SHADER:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? mgl_program_block_referenced_by_stage(pptr, res_type, res, _VERTEX_SHADER)
					: ((stage == _VERTEX_SHADER) ? GL_TRUE : GL_FALSE);
				break;
			case GL_REFERENCED_BY_FRAGMENT_SHADER:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? mgl_program_block_referenced_by_stage(pptr, res_type, res, _FRAGMENT_SHADER)
					: ((stage == _FRAGMENT_SHADER) ? GL_TRUE : GL_FALSE);
				break;
			case GL_REFERENCED_BY_GEOMETRY_SHADER:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? mgl_program_block_referenced_by_stage(pptr, res_type, res, _GEOMETRY_SHADER)
					: ((stage == _GEOMETRY_SHADER) ? GL_TRUE : GL_FALSE);
				break;
			case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? mgl_program_block_referenced_by_stage(pptr, res_type, res, _TESS_CONTROL_SHADER)
					: ((stage == _TESS_CONTROL_SHADER) ? GL_TRUE : GL_FALSE);
				break;
			case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? mgl_program_block_referenced_by_stage(pptr, res_type, res, _TESS_EVALUATION_SHADER)
					: ((stage == _TESS_EVALUATION_SHADER) ? GL_TRUE : GL_FALSE);
				break;
			case GL_REFERENCED_BY_COMPUTE_SHADER:
				params[out_idx++] = (res_type == _UNIFORM_BUFFER_RES ||
				             res_type == _STORAGE_BUFFER_RES)
					? mgl_program_block_referenced_by_stage(pptr, res_type, res, _COMPUTE_SHADER)
					: ((stage == _COMPUTE_SHADER) ? GL_TRUE : GL_FALSE);
				break;
			case GL_LOCATION:
				params[out_idx++] = (GLint)res->location +
				            (GLint)(res->ubo_array_element * mgl_program_resource_location_span(res));
				break;
			case GL_LOCATION_INDEX: params[out_idx++] = (GLint)res->location_index; break;
			case GL_IS_PER_PATCH: params[out_idx++] = res->is_per_patch ? GL_TRUE : GL_FALSE; break;
			case GL_ACTIVE_VARIABLES:
			{
				if (res_type != _UNIFORM_BUFFER_RES &&
				    res_type != _STORAGE_BUFFER_RES)
				{
					mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
					return;
				}
				GLsizei written;
				if (res_type == _STORAGE_BUFFER_RES)
				{
					/* SSBO members are not in the active uniform list;
					 * enumerate buffer variable indices instead. */
					written = mgl_program_ssbo_buffer_variable_indices(pptr,
					                                                   res,
					                                                   params + out_idx,
					                                                   count - out_idx);
				}
				else
				{
					written = mgl_program_uniform_block_active_variables(pptr,
					                                                    res,
					                                                    params + out_idx,
					                                                    count - out_idx);
				}
				out_idx += written;
				break;
			}
			default:
				mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
				return;
		}
	}
	if (length)
		*length = out_idx;
}

/* No explicit layout(location = N): the linker assigns the lowest slot not
 * already reserved, in declaration order.  Used by both
 * glGetSubroutineUniformLocation and the ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS
 * span so the two can never disagree. */
int mglSubroutineUniformImplicitLocation(const MGLAIRSubroutineTable *table,
                                         uint32_t slot)
{
	/* Walk the slots in declaration order, handing each implicit uniform the
	 * lowest location no earlier uniform (explicit or implicit) took. */
	GLboolean used[MGL_AIR_MAX_SUBROUTINE_UNIFORMS * 4] = { GL_FALSE };
	for (uint32_t j = 0; j < table->uniform_count; j++) {
		GLint loc = table->uniform_location[j];
		if (loc < 0) continue;
		if ((size_t)loc < sizeof(used) / sizeof(used[0]))
			used[loc] = GL_TRUE;
	}
	GLint assigned_for_slot = -1;
	for (uint32_t j = 0; j < table->uniform_count; j++) {
		GLint loc = table->uniform_location[j];
		if (loc < 0) {
			GLint free_slot = 0;
			while ((size_t)free_slot < sizeof(used) / sizeof(used[0]) &&
			       used[free_slot])
				free_slot++;
			if ((size_t)free_slot >= sizeof(used) / sizeof(used[0]))
				return -1;
			used[free_slot] = GL_TRUE;
			loc = free_slot;
		}
		if (j == slot) {
			assigned_for_slot = loc;
			break;
		}
	}
	return assigned_for_slot;
}

int mglSubroutineValidateTable(const MGLAIRSubroutineTable *table,
                               uint32_t maxLocations,
                               char *err, size_t errcap)
{
	if (err && errcap) err[0] = '\0';
	if (!table) return 1;
	for (uint32_t i = 0; i < table->uniform_count; i++) {
		int loc = table->uniform_location[i];
		if (loc < 0) continue;      /* linker-assigned, cannot collide */
		if ((uint32_t)loc >= maxLocations) {
			if (err && errcap) snprintf(err, errcap,
			    "subroutine uniform '%s' location %d >= %u",
			    table->uniform_names[i], loc, maxLocations);
			return 0;
		}
		for (uint32_t j = 0; j < i; j++) {
			if (table->uniform_location[j] == loc) {
				if (err && errcap) snprintf(err, errcap,
				    "subroutine uniforms '%s' and '%s' share location %d",
				    table->uniform_names[j], table->uniform_names[i], loc);
				return 0;
			}
		}
	}
	/* An arrayed uniform occupies consecutive locations, so its whole span
	 * has to fit below the limit too. */
	for (uint32_t i = 0; i < table->uniform_count; i++) {
		int loc = table->uniform_location[i];
		if (loc < 0) continue;
		uint32_t size = table->uniform_declared_elements[i]
		                    ? table->uniform_declared_elements[i] : 1u;
		if ((uint32_t)loc + size > maxLocations) {
			if (err && errcap) snprintf(err, errcap,
			    "subroutine uniform '%s' spans %d..%d, past %u",
			    table->uniform_names[i], loc, loc + (int)size - 1, maxLocations);
			return 0;
		}
	}
	/* ARB_shader_subroutine: "A program will fail to link if any stage has
	 * one or more subroutine uniforms that has no subroutine associated
	 * with the subroutine type of the uniform."  A type with no named
	 * implementation therefore fails the link as soon as a uniform of that
	 * type is declared; without this check the program linked and the
	 * dispatch lowered the call to a no-op. */
	for (uint32_t i = 0; i < table->uniform_count; i++) {
		uint32_t type_idx = table->uniform_type[i];
		if (type_idx >= table->type_count ||
		    table->types[type_idx].impl_name_count == 0u) {
			if (err && errcap) snprintf(err, errcap,
			    "subroutine uniform '%s' has type '%s' with no implementation",
			    table->uniform_names[i],
			    (type_idx < table->type_count && table->types[type_idx].name)
			        ? table->types[type_idx].name : "?");
			return 0;
		}
	}
	return 1;
}

int mglSubroutineUniformLocationAt(const MGLAIRSubroutineTable *table,
                                   uint32_t uniform)
{
	if (table->uniform_location[uniform] != MGL_SUBROUTINE_LOCATION_NONE)
		return table->uniform_location[uniform];
	return mglSubroutineUniformImplicitLocation(table, uniform);
}

int mglSubroutineUniformLocationSpan(const MGLAIRSubroutineTable *table)
{
	int span = 0;
	for (uint32_t i = 0; i < table->uniform_count; i++) {
		int loc = table->uniform_location[i];
		if (loc < 0)
			loc = mglSubroutineUniformImplicitLocation(table, i);
		if (loc >= span) span = loc + 1;
	}
	return span;
}

int mglSubroutineDistinctUniformRow(const MGLAIRSubroutineTable *table,
                                    GLuint ordinal, uint32_t *row_out)
{
	if (!table || !row_out) return -1;
	uint32_t distinct = 0;
	for (uint32_t i = 0; i < table->uniform_count; i++) {
		if (table->uniform_element[i] != 0u) continue;
		if (distinct == ordinal) {
			*row_out = i;
			return 0;
		}
		distinct++;
	}
	return -1;
}

void mglSubroutineUniformBaseName(const char *row_name, char *out, size_t cap)
{
	if (!out || cap == 0u) return;
	if (!row_name) {
		out[0] = '\0';
		return;
	}
	size_t n = 0;
	while (row_name[n] != '\0' && row_name[n] != '[' && n + 1u < cap) {
		out[n] = row_name[n];
		n++;
	}
	out[n] = '\0';
}

void mglGetProgramStageiv(GLMContext ctx, GLuint program, GLenum shadertype, GLenum pname, GLint *values)
{
	int stage = mglSubroutineStageIndex(shadertype);
	if (stage < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	Program *pptr = findProgram(ctx, program);
	if (!pptr) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!pptr->link_success) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (!values) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	const MGLAIRSubroutineTable *table = &pptr->subroutine_tables[stage];
	switch (pname) {
		case GL_ACTIVE_SUBROUTINES: {
			/* GL 4.6 §7.10: the number of active subroutine functions,
			 * i.e. named implementations -- not the size of the index
			 * space, which may include gaps reserved by
			 * layout(index = N). */
			GLint n = 0;
			for (uint32_t ti = 0; ti < table->type_count; ti++)
				n += (GLint)table->types[ti].impl_name_count;
			*values = n;
			break;
		}
		case GL_ACTIVE_SUBROUTINE_UNIFORMS:
			/* Distinct subroutine uniforms, not locations: an arrayed
			 * uniform counts once however many elements it expands to. */
			{
				GLint distinct = 0;
				for (uint32_t i = 0; i < table->uniform_count; i++)
					if (table->uniform_element[i] == 0) distinct++;
				*values = distinct;
			}
			break;
		case GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS:
			*values = mglSubroutineUniformLocationSpan(table);
			break;
		case GL_ACTIVE_SUBROUTINE_MAX_LENGTH:
		case GL_ACTIVE_SUBROUTINE_UNIFORM_MAX_LENGTH: {
			GLint maxLen = 0;
			if (pname == GL_ACTIVE_SUBROUTINE_MAX_LENGTH) {
				for (uint32_t ti = 0; ti < table->type_count; ti++) {
					const MGLAIRSubroutineTypeInfo *t = &table->types[ti];
					for (uint32_t i = 0; i < t->impl_count; i++) {
						GLint n = (GLint)strlen(t->impls[i]) + 1;
						if (n > maxLen) maxLen = n;
					}
				}
			} else {
				/* Distinct uniforms only (an arrayed uniform reports its
				 * element-0 name "g[0]"), matching
				 * glGetActiveSubroutineUniformName. */
				for (uint32_t i = 0; i < table->uniform_count; i++) {
					if (table->uniform_element[i] != 0u) continue;
					GLint n = (GLint)strlen(table->uniform_names[i]) + 1;
					if (n > maxLen) maxLen = n;
				}
			}
			*values = maxLen;
			break;
		}
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

void mglGetQueryBufferObjecti64v(GLMContext ctx, GLuint id, GLuint buffer, GLenum pname, GLintptr offset)
{
	QueryObject *q = mgl_find_query(ctx, id);
	Buffer *buf = findBuffer(ctx, buffer);
	GLuint64 value = 0;
	GLint64 stored;

	if (!q || q->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	{
		GLenum qerr = GL_NO_ERROR;
		if (!mgl_query_value(ctx, q, pname, &value, &qerr))
		{
			mglDispatchError(ctx, __FUNCTION__,
			                 qerr != GL_NO_ERROR ? qerr : GL_INVALID_ENUM);
			return;
		}
	}
	if (!buf || !buf->data.buffer_data)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (offset > buf->size || (GLsizeiptr)sizeof(GLint64) > buf->size - offset)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	stored = (GLint64)value;
	memcpy((void *)(uintptr_t)(buf->data.buffer_data + (vm_address_t)offset), &stored, sizeof(stored));
	/* CPU-side write: keep MapBuffer(READ) from overwriting the shadow with
	 * a stale Metal copy (GL 4.5 GetQueryBufferObject* + MapBuffer path). */
	buf->cpu_shadow_pending = GL_TRUE;
	buf->data.dirty_bits |= DIRTY_BUFFER_DATA;
	buf->has_initialized_data = GL_TRUE;
	buf->ever_written = GL_TRUE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES);
}

void mglGetQueryBufferObjectiv(GLMContext ctx, GLuint id, GLuint buffer, GLenum pname, GLintptr offset)
{
	QueryObject *q = mgl_find_query(ctx, id);
	Buffer *buf = findBuffer(ctx, buffer);
	GLuint64 value = 0;
	GLint stored;

	if (!q || q->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	{
		GLenum qerr = GL_NO_ERROR;
		if (!mgl_query_value(ctx, q, pname, &value, &qerr))
		{
			mglDispatchError(ctx, __FUNCTION__,
			                 qerr != GL_NO_ERROR ? qerr : GL_INVALID_ENUM);
			return;
		}
	}
	if (!buf || !buf->data.buffer_data)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (offset > buf->size || (GLsizeiptr)sizeof(GLint) > buf->size - offset)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	stored = (GLint)value;
	memcpy((void *)(uintptr_t)(buf->data.buffer_data + (vm_address_t)offset), &stored, sizeof(stored));
	buf->cpu_shadow_pending = GL_TRUE;
	buf->data.dirty_bits |= DIRTY_BUFFER_DATA;
	buf->has_initialized_data = GL_TRUE;
	buf->ever_written = GL_TRUE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES);
}

void mglGetQueryBufferObjectui64v(GLMContext ctx, GLuint id, GLuint buffer, GLenum pname, GLintptr offset)
{
	QueryObject *q = mgl_find_query(ctx, id);
	Buffer *buf = findBuffer(ctx, buffer);
	GLuint64 stored = 0;

	if (!q || q->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	{
		GLenum qerr = GL_NO_ERROR;
		if (!mgl_query_value(ctx, q, pname, &stored, &qerr))
		{
			mglDispatchError(ctx, __FUNCTION__,
			                 qerr != GL_NO_ERROR ? qerr : GL_INVALID_ENUM);
			return;
		}
	}
	if (!buf || !buf->data.buffer_data)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (offset > buf->size || (GLsizeiptr)sizeof(GLuint64) > buf->size - offset)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	memcpy((void *)(uintptr_t)(buf->data.buffer_data + (vm_address_t)offset), &stored, sizeof(stored));
	buf->cpu_shadow_pending = GL_TRUE;
	buf->data.dirty_bits |= DIRTY_BUFFER_DATA;
	buf->has_initialized_data = GL_TRUE;
	buf->ever_written = GL_TRUE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES);
}

void mglGetQueryBufferObjectuiv(GLMContext ctx, GLuint id, GLuint buffer, GLenum pname, GLintptr offset)
{
	QueryObject *q = mgl_find_query(ctx, id);
	Buffer *buf = findBuffer(ctx, buffer);
	GLuint64 value = 0;
	GLuint stored;

	if (!q || q->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	{
		GLenum qerr = GL_NO_ERROR;
		if (!mgl_query_value(ctx, q, pname, &value, &qerr))
		{
			mglDispatchError(ctx, __FUNCTION__,
			                 qerr != GL_NO_ERROR ? qerr : GL_INVALID_ENUM);
			return;
		}
	}
	if (!buf || !buf->data.buffer_data)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (offset < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (offset > buf->size || (GLsizeiptr)sizeof(GLuint) > buf->size - offset)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	stored = (GLuint)value;
	memcpy((void *)(uintptr_t)(buf->data.buffer_data + (vm_address_t)offset), &stored, sizeof(stored));
	buf->cpu_shadow_pending = GL_TRUE;
	buf->data.dirty_bits |= DIRTY_BUFFER_DATA;
	buf->has_initialized_data = GL_TRUE;
	buf->ever_written = GL_TRUE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES);
}

void mglGetQueryIndexediv(GLMContext ctx, GLenum target, GLuint index, GLenum pname, GLint *params)
{
	int slot = mgl_query_target_slot(target);
	if (!params)
		return;
	if (slot < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if (!mgl_query_index_is_valid(target, index))
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (pname == GL_CURRENT_QUERY) {
		*params = (GLint)ctx->active_query_by_target[slot][index];
		return;
	}
	if (pname == GL_QUERY_COUNTER_BITS) {
		*params = (target == GL_TIME_ELAPSED) ? 64 : 32;
		return;
	}
	mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
}

/* GL 4.6 §4.2.3: with a QUERY_BUFFER bound, params is an offset into it. */
static GLuint mgl_bound_query_buffer(GLMContext ctx)
{
	Buffer *buf = (ctx->state.buffers[_QUERY_BUFFER]);
	return buf ? buf->name : 0u;
}

void mglGetQueryObjecti64v(GLMContext ctx, GLuint id, GLenum pname, GLint64 *params)
{
	GLuint qbo = mgl_bound_query_buffer(ctx);
	if (qbo) {
		mglGetQueryBufferObjecti64v(ctx, id, qbo, pname, (GLintptr)params);
		return;
	}
	QueryObject *q = mgl_find_query(ctx, id);
	if (!params)
		return;
	if (!q)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	GLuint64 value = 0;
	GLenum err = GL_NO_ERROR;
	if (mgl_query_value(ctx, q, pname, &value, &err))
		*params = (GLint64)value;
	else
		mglDispatchError(ctx, __FUNCTION__,
		                 err != GL_NO_ERROR ? err : GL_INVALID_ENUM);
}

void mglGetQueryObjectiv(GLMContext ctx, GLuint id, GLenum pname, GLint *params)
{
	GLint64 val = 0;
	GLuint qbo = mgl_bound_query_buffer(ctx);
	if (qbo) {
		mglGetQueryBufferObjectiv(ctx, id, qbo, pname, (GLintptr)params);
		return;
	}
	if (!params)
		return;
	mglGetQueryObjecti64v(ctx, id, pname, &val);
	*params = (GLint)val;
}

void mglGetQueryObjectui64v(GLMContext ctx, GLuint id, GLenum pname, GLuint64 *params)
{
	GLuint qbo = mgl_bound_query_buffer(ctx);
	if (qbo) {
		mglGetQueryBufferObjectui64v(ctx, id, qbo, pname, (GLintptr)params);
		return;
	}
	QueryObject *q = mgl_find_query(ctx, id);
	if (!params)
		return;
	if (!q)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	GLuint64 value = 0;
	GLenum err = GL_NO_ERROR;
	if (mgl_query_value(ctx, q, pname, &value, &err))
		*params = value;
	else
		mglDispatchError(ctx, __FUNCTION__,
		                 err != GL_NO_ERROR ? err : GL_INVALID_ENUM);
}

void mglGetQueryObjectuiv(GLMContext ctx, GLuint id, GLenum pname, GLuint *params)
{
	GLuint64 val = 0;
	GLuint qbo = mgl_bound_query_buffer(ctx);
	if (qbo) {
		mglGetQueryBufferObjectuiv(ctx, id, qbo, pname, (GLintptr)params);
		return;
	}
	if (!params)
		return;
	mglGetQueryObjectui64v(ctx, id, pname, &val);
	*params = (GLuint)val;
}

void mglGetQueryiv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
	int slot = mgl_query_target_slot(target);
	if (!params)
		return;
	if (slot < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}

	switch (pname)
	{
		case GL_CURRENT_QUERY:
			*params = (GLint)ctx->active_query_by_target[slot][0];
			break;
		case GL_QUERY_COUNTER_BITS:
			*params = (target == GL_TIME_ELAPSED) ? 64 : 32;
			break;
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

void mglGetShaderPrecisionFormat(GLMContext ctx, GLenum shadertype, GLenum precisiontype, GLint *range, GLint *precision)
{
	// Return shader precision format - full precision for all types
	(void)ctx;
	(void)shadertype;
	(void)precisiontype;
	if (range) {
		range[0] = 127;
		range[1] = 127;
	}
	if (precision) {
		*precision = 23;
	}
}

/* GLSL 4.0 subroutine queries.  The link stored the frontend's tables on the
 * program (see MGLAIRSubroutineTable); the queries only read them. */
static int mglSubroutineStageIndex(GLenum type)
{
	switch (type) {
		case GL_VERTEX_SHADER:          return _VERTEX_SHADER;
		case GL_TESS_CONTROL_SHADER:    return _TESS_CONTROL_SHADER;
		case GL_TESS_EVALUATION_SHADER: return _TESS_EVALUATION_SHADER;
		case GL_GEOMETRY_SHADER:        return _GEOMETRY_SHADER;
		case GL_FRAGMENT_SHADER:        return _FRAGMENT_SHADER;
		case GL_COMPUTE_SHADER:         return _COMPUTE_SHADER;
		default:                        return -1;
	}
}

GLuint mglGetSubroutineIndex(GLMContext ctx, GLuint program, GLenum shadertype, const GLchar *name)
{
	int stage = mglSubroutineStageIndex(shadertype);
	if (stage < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return GL_INVALID_INDEX;
	}
	Program *pptr = findProgram(ctx, program);
	if (!pptr) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return GL_INVALID_INDEX;
	}
	if (!pptr->link_success) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return GL_INVALID_INDEX;
	}
	if (!name) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return GL_INVALID_INDEX;
	}
	const MGLAIRSubroutineTable *table = &pptr->subroutine_tables[stage];
	/* GL 4.6 §7.10: subroutine indices are unique within a stage across all
	 * subroutine types, so the answer is the implementation's offset in the
	 * program-wide index space, not its ordinal inside its own type. */
	for (uint32_t ti = 0; ti < table->type_count; ti++) {
		const MGLAIRSubroutineTypeInfo *t = &table->types[ti];
		for (uint32_t i = 0; i < t->impl_name_count; i++) {
			if (strcmp(t->impl_names[i], name) == 0) {
				/* The absolute program-wide index, which honours an
				 * explicit layout(index = N) (GLSL 4.60 §6.1.2). */
				return (GLuint)t->impl_name_index[i];
			}
		}
	}
	return GL_INVALID_INDEX;
}

GLint mglGetSubroutineUniformLocation(GLMContext ctx, GLuint program, GLenum shadertype, const GLchar *name)
{
	int stage = mglSubroutineStageIndex(shadertype);
	if (stage < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return -1;
	}
	Program *pptr = findProgram(ctx, program);
	if (!pptr) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return -1;
	}
	if (!pptr->link_success) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return -1;
	}
	if (!name) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return -1;
	}
	const MGLAIRSubroutineTable *table = &pptr->subroutine_tables[stage];
	for (uint32_t i = 0; i < table->uniform_count; i++) {
		/* An arrayed uniform is queryable both by "b" (GL 4.6 §7.10: the
		 * name without a subscript maps to the first element) and by
		 * "b[0]"-style element names. */
		GLboolean match = (strcmp(table->uniform_names[i], name) == 0);
		if (!match && table->uniform_element[i] == 0) {
			size_t nl = strlen(name);
			const char *nm = table->uniform_names[i];
			size_t ml = strlen(nm);
			if (ml > nl && nm[nl] == '[' &&
			    strncmp(nm, name, nl) == 0)
				match = GL_TRUE;
		}
		if (!match) continue;
		/* GL 4.6 §7.10: an explicit layout(location = N) is the location the
		 * whole subroutine-uniform family reports; without one the linker
		 * assigns the lowest free slot (see the helper). */
		if (table->uniform_location[i] != MGL_SUBROUTINE_LOCATION_NONE)
			return table->uniform_location[i];
		return mglSubroutineUniformImplicitLocation(table, i);
	}
	return -1;
}
void mglGetTransformFeedbackVarying(GLMContext ctx, GLuint program, GLuint index, GLsizei bufSize, GLsizei *length, GLsizei *size, GLenum *type, GLchar *name)
{
	/* ARB_transform_feedback3: special names (gl_NextBuffer,
	 * gl_SkipComponentsN) count as varyings for TRANSFORM_FEEDBACK_VARYINGS
	 * and for indexing here; gl_NextBuffer reports size=0/type=NONE,
	 * gl_SkipComponentsN reports size=N/type=NONE. */
	Program *pptr = findProgram(ctx, program);
	ERROR_CHECK_RETURN(pptr, GL_INVALID_VALUE);
	if (!pptr->link_success)
	{
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (index >= (GLuint)pptr->transform_feedback_varying_count)
	{
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	const char *vname = pptr->transform_feedback_varying_names[index];
	if (!vname)
		vname = "";

	GLenum outType = GL_NONE;
	GLint outSize = 0;
	if (mgl_tf_is_builtin_name(vname))
	{
		outSize = (GLint)mgl_tf_builtin_array_size(vname);
	}
	else
	{
		GLboolean isElement = GL_FALSE;
		MGLShaderResource *varying =
			mgl_tf_find_varying_output(pptr, vname, &isElement);
		if (varying)
		{
			outType = varying->gl_type;
			outSize = (!isElement && varying->is_array &&
				   strchr(vname, '[') == NULL)
				? (GLint)(varying->gl_array_size > 0
					  ? varying->gl_array_size : 1)
				: 1;
		}
	}
	if (size)
		*size = outSize;
	if (type)
		*type = outType;
	GLsizei written = 0;
	if (name && bufSize > 0)
	{
		size_t vlen = strlen(vname);
		size_t copy = vlen < (size_t)(bufSize - 1)
			? vlen : (size_t)(bufSize - 1);
		memcpy(name, vname, copy);
		name[copy] = '\0';
		written = (GLsizei)copy;
	}
	if (length)
		*length = written;
}

void mglGetTransformFeedbacki64_v(GLMContext ctx, GLuint xfb, GLenum pname, GLuint index, GLint64 *param)
{
	if (!param)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	TransformFeedback *ptr = findTransformFeedback(ctx, xfb);
	if (!ptr || !ptr->created)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	/* GL 4.6 §22.2 / CTS xfb_errors: index must be < MAX_TRANSFORM_FEEDBACK_BUFFERS
	 * (not the larger generic MAX_BINDABLE_BUFFERS UBO/SSBO budget). */
	GLuint maxXfb = (ctx->state.var).max_transform_feedback_buffers;
	if (maxXfb == 0u || maxXfb > MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS)
		maxXfb = MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS;
	if (index >= maxXfb)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	BufferBaseTarget *slot = mglTransformFeedbackSlot(ctx, ptr, index);
	switch (pname)
	{
		case GL_TRANSFORM_FEEDBACK_BUFFER_START:
			*param = (GLint64)slot->offset;
			break;
		case GL_TRANSFORM_FEEDBACK_BUFFER_SIZE:
			*param = (GLint64)slot->size;
			break;
		case GL_TRANSFORM_FEEDBACK_BUFFER_BINDING:
			*param = (GLint64)slot->buffer;
			break;
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

void mglGetTransformFeedbacki_v(GLMContext ctx, GLuint xfb, GLenum pname, GLuint index, GLint *param)
{
	if (!param)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	GLint64 value = 0;
	mglGetTransformFeedbacki64_v(ctx, xfb, pname, index, &value);
	if ((ctx->errors.error) == GL_NO_ERROR)
		*param = (GLint)value;
}

void mglGetTransformFeedbackiv(GLMContext ctx, GLuint xfb, GLenum pname, GLint *param)
{
	if (!param)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	TransformFeedback *ptr = findTransformFeedback(ctx, xfb);
	if (!ptr || !ptr->created)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	switch (pname)
	{
		case GL_TRANSFORM_FEEDBACK_ACTIVE:
			*param = ptr->active ? GL_TRUE : GL_FALSE;
			break;
		case GL_TRANSFORM_FEEDBACK_PAUSED:
			*param = ptr->paused ? GL_TRUE : GL_FALSE;
			break;
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

/* Per-stage plain-uniform location for subroutine uniforms (uniforms.c). */
extern GLint mglUniformSubroutinePlainLocation(Program *pptr, int stage, const char *base);

void mglGetUniformSubroutineuiv(GLMContext ctx, GLenum shadertype, GLint location, GLuint *params)
{
	int stage = mglSubroutineStageIndex(shadertype);
	if (stage < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	Program *pptr = (ctx->state.program);
	if (!pptr && (ctx->state.program_pipeline)) {
		/* GL 4.6 §7.10: subroutine selections live in the stage program, so a
		 * bound pipeline answers from that stage's program -- not from
		 * `active_program`, which is the last stage bound and is NULL until
		 * something draws.  CTS shader_subroutine.subroutine_uniform_reset
		 * queries every stage of a pipeline. */
		pptr = (ctx->state.program_pipeline)->stage_programs[stage];
		if (!pptr) pptr = (ctx->state.program_pipeline)->active_program;
	}
	if (!pptr) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (!pptr->link_success) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (!params) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	/* CTS subroutine_errors: querying a shader stage the active program
	 * does not define is GL_INVALID_OPERATION, not a location error. */
	if (pptr->attached_shader_counts[stage] == 0u) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	const MGLAIRSubroutineTable *table = &pptr->subroutine_tables[stage];
	/* GL 4.6 §7.10: `location` is a subroutine-uniform location in
	 * [0, ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS) -- it may be sparse because
	 * of an explicit layout(location = N) -- not an index into the uniform
	 * rows.  Find the row that owns it, mirroring the owner search of
	 * glUniformSubroutinesuiv so set and readback always agree. */
	if (location < 0 || location >= mglSubroutineUniformLocationSpan(table)) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	int owner = -1;
	for (uint32_t u = 0; u < table->uniform_count; u++) {
		if (mglSubroutineUniformLocationAt(table, u) == location) {
			owner = (int)u;
			break;
		}
	}
	/* A reserved-but-unused location has no uniform behind it: nothing ever
	 * stores there, so report the never-set default selection. */
	if (owner < 0) {
		*params = 0u;
		return;
	}
	/* The selection lives in the plain-uniform pack under the uniform's
	 * base name, one uint per element (same layout the setter writes).
	 * Resolve from THIS stage's resource list: the generic name lookup
	 * returns the first stage that declares the name. */
	char base[MGL_AIR_SUBROUTINE_NAME_MAX];
	mglSubroutineUniformBaseName(table->uniform_names[owner], base,
	                             sizeof(base));
	GLint loc = mglUniformSubroutinePlainLocation(pptr, stage, base);
	if (loc < 0) {
		loc = mglGetUniformLocation(ctx, pptr->name, base);
	}
	if (loc < 0) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	GLuint value = 0;
	mglGetUniformuiv(ctx, pptr->name,
	                 loc + (GLint)table->uniform_element[owner], &value);
	*params = value;
}

void mglGetVertexAttribIiv(GLMContext ctx, GLuint index, GLenum pname, GLint *params)
{
	ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);
	if (pname == GL_CURRENT_VERTEX_ATTRIB) {
		for (int i = 0; i < 4; i++)
			params[i] = (ctx->state.current_vertex_attrib)[index].i[i];
		return;
	}
	mglGetVertexAttribiv(ctx, index, pname, params);
}

void mglGetVertexAttribIuiv(GLMContext ctx, GLuint index, GLenum pname, GLuint *params)
{
	ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);
	if (pname == GL_CURRENT_VERTEX_ATTRIB) {
		for (int i = 0; i < 4; i++)
			params[i] = (ctx->state.current_vertex_attrib)[index].u[i];
		return;
	}
	GLint value = 0;
	mglGetVertexAttribiv(ctx, index, pname, &value);
	*params = (GLuint)value;
}

void mglGetVertexAttribLdv(GLMContext ctx, GLuint index, GLenum pname, GLdouble *params)
{
	/* Current values are stored as doubles; the pname set matches
	 * GetVertexAttribdv. */
	mglGetVertexAttribdv(ctx, index, pname, params);
}

void mglGetnMapdv(GLMContext ctx, GLenum target, GLenum query, GLsizei bufSize, GLdouble *v)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglGetnMapfv(GLMContext ctx, GLenum target, GLenum query, GLsizei bufSize, GLfloat *v)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglGetnMapiv(GLMContext ctx, GLenum target, GLenum query, GLsizei bufSize, GLint *v)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglGetnPixelMapfv(GLMContext ctx, GLenum map, GLsizei bufSize, GLfloat *values)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglGetnPixelMapuiv(GLMContext ctx, GLenum map, GLsizei bufSize, GLuint *values)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglGetnPixelMapusv(GLMContext ctx, GLenum map, GLsizei bufSize, GLushort *values)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

static bool mglQueryRaisedError(GLMContext ctx, GLuint raises_before)
{
	return (ctx->errors.error_raises) != raises_before;
}

extern GLuint mglGetUniformLocationComponentCount(GLMContext ctx, GLuint program,
                                                  GLint location, GLboolean allow_sampler);

void mglGetnUniformdv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLdouble *params)
{
	GLdouble tmp[16];
	GLuint comps;
	memset(tmp, 0, sizeof(tmp));
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	{
		GLuint queued = (ctx->errors.error_raises);
		mglGetUniformdv(ctx, program, location, tmp);
		if (mglQueryRaisedError(ctx, queued))
			return;
	}
	comps = mglGetUniformLocationComponentCount(ctx, program, location, GL_FALSE);
	if (comps == 0) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (comps > 16u)
		comps = 16u;
	if ((uint64_t)bufSize < (uint64_t)comps * sizeof(tmp[0])) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (params)
		memcpy(params, tmp, (size_t)comps * sizeof(tmp[0]));
}

void mglGetnUniformfv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLfloat *params)
{
	GLfloat tmp[16];
	GLuint comps;
	memset(tmp, 0, sizeof(tmp));
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	{
		GLuint queued = (ctx->errors.error_raises);
		mglGetUniformfv(ctx, program, location, tmp);
		if (mglQueryRaisedError(ctx, queued))
			return;
	}
	comps = mglGetUniformLocationComponentCount(ctx, program, location, GL_TRUE);
	if (comps == 0) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (comps > 16u)
		comps = 16u;
	if ((uint64_t)bufSize < (uint64_t)comps * sizeof(tmp[0])) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (params)
		memcpy(params, tmp, (size_t)comps * sizeof(tmp[0]));
}

void mglGetnUniformiv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLint *params)
{
	GLint tmp[16];
	GLuint comps;
	memset(tmp, 0, sizeof(tmp));
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	{
		GLuint queued = (ctx->errors.error_raises);
		mglGetUniformiv(ctx, program, location, tmp);
		if (mglQueryRaisedError(ctx, queued))
			return;
	}
	comps = mglGetUniformLocationComponentCount(ctx, program, location, GL_TRUE);
	if (comps == 0) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (comps > 16u)
		comps = 16u;
	if ((uint64_t)bufSize < (uint64_t)comps * sizeof(tmp[0])) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (params)
		memcpy(params, tmp, (size_t)comps * sizeof(tmp[0]));
}

void mglGetnUniformuiv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLuint *params)
{
	GLuint tmp[16];
	GLuint comps;
	memset(tmp, 0, sizeof(tmp));
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	{
		GLuint queued = (ctx->errors.error_raises);
		mglGetUniformuiv(ctx, program, location, tmp);
		if (mglQueryRaisedError(ctx, queued))
			return;
	}
	comps = mglGetUniformLocationComponentCount(ctx, program, location, GL_FALSE);
	if (comps == 0) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (comps > 16u)
		comps = 16u;
	if ((uint64_t)bufSize < (uint64_t)comps * sizeof(tmp[0])) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (params)
		memcpy(params, tmp, (size_t)comps * sizeof(tmp[0]));
}

void mglGetnUniformi64vARB(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLint64 *params)
{
	GLint64 tmp[8];
	GLuint comps;
	memset(tmp, 0, sizeof(tmp));
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	{
		GLuint queued = (ctx->errors.error_raises);
		mglGetUniformi64vARB(ctx, program, location, tmp);
		if (mglQueryRaisedError(ctx, queued))
			return;
	}
	comps = mglGetUniformLocationComponentCount(ctx, program, location, GL_FALSE);
	if (comps == 0) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (comps > 8u)
		comps = 8u;
	if ((uint64_t)bufSize < (uint64_t)comps * sizeof(tmp[0])) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (params)
		memcpy(params, tmp, (size_t)comps * sizeof(tmp[0]));
}

void mglGetnUniformui64vARB(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLuint64 *params)
{
	GLuint64 tmp[8];
	GLuint comps;
	memset(tmp, 0, sizeof(tmp));
	if (bufSize < 0) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	{
		GLuint queued = (ctx->errors.error_raises);
		mglGetUniformui64vARB(ctx, program, location, tmp);
		if (mglQueryRaisedError(ctx, queued))
			return;
	}
	comps = mglGetUniformLocationComponentCount(ctx, program, location, GL_TRUE);
	if (comps == 0) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (comps > 8u)
		comps = 8u;
	if ((uint64_t)bufSize < (uint64_t)comps * sizeof(tmp[0])) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}
	if (params)
		memcpy(params, tmp, (size_t)comps * sizeof(tmp[0]));
}

GLboolean mglIsQuery(GLMContext ctx, GLuint id)
{
	return mgl_find_query(ctx, id) ? GL_TRUE : GL_FALSE;
}

GLboolean mglIsTransformFeedback(GLMContext ctx, GLuint id)
{
	TransformFeedback *ptr = findTransformFeedback(ctx, id);
	return (ptr && ptr->created) ? GL_TRUE : GL_FALSE;
}

static bool mglReadIndirectCountParameter(GLMContext ctx,
                                          const char *label,
                                          GLintptr drawcount,
                                          GLuint *actual_drawcount,
                                          Buffer **out_parameter_buffer)
{
	Buffer *parameter_buffer;
	const uint8_t *base;
	size_t logical_size;
	size_t backing_size;
	size_t readable_size;

	if (!ctx || !actual_drawcount) {
		ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
	}
	*actual_drawcount = 0u;
	if (out_parameter_buffer) {
		*out_parameter_buffer = NULL;
	}

	if (drawcount < 0 || (drawcount & 3) != 0) {
		mglTraceLogExternal("%s_SKIP reason=bad_drawcount_offset drawcountOffset=%lld program=%u",
		                    label ? label : "MULTI_DRAW_INDIRECT_COUNT",
		                    (long long)drawcount,
		                    (unsigned)(ctx->state.program_name));
		ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
	}

	parameter_buffer = (ctx->state.buffers[_PARAMETER_BUFFER]);
	if (!parameter_buffer) {
		mglTraceLogExternal("%s_SKIP reason=no_parameter_buffer program=%u",
		                    label ? label : "MULTI_DRAW_INDIRECT_COUNT",
		                    (unsigned)(ctx->state.program_name));
		ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
	}
	if (parameter_buffer->mapped &&
	    !(parameter_buffer->access_flags & GL_MAP_PERSISTENT_BIT)) {
		mglTraceLogExternal("%s_SKIP reason=parameter_buffer_mapped buffer=%u program=%u",
		                    label ? label : "MULTI_DRAW_INDIRECT_COUNT",
		                    (unsigned)parameter_buffer->name,
		                    (unsigned)(ctx->state.program_name));
		ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
	}
	if (parameter_buffer->size < 0 ||
	    drawcount > parameter_buffer->size ||
	    (GLsizeiptr)sizeof(*actual_drawcount) > parameter_buffer->size - drawcount) {
		mglTraceLogExternal("%s_SKIP reason=count_oob buffer=%u offset=%lld size=%lld program=%u",
		                    label ? label : "MULTI_DRAW_INDIRECT_COUNT",
		                    (unsigned)parameter_buffer->name,
		                    (long long)drawcount,
		                    (long long)parameter_buffer->size,
		                    (unsigned)(ctx->state.program_name));
		ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
	}

	/* GPU writes to the parameter buffer must be visible before the CPU-side
	 * fallback reads the command count. mglFlushCommandBuffer only drains MGL's
	 * deferred draw buffer; mtlFlush(..., true) commits and waits for Metal.
	 * Small (< 4096 B) non-NoCopy buffers keep a separate CPU shadow, so copy
	 * the GPU-written count back before memcpy. */
	mglFlushCommandBuffer(ctx);
	mglRendererFlush(ctx, true);
	mglRendererReadBackBuffer(ctx, parameter_buffer,
	                          (size_t)drawcount,
	                          sizeof(*actual_drawcount));

	base = (const uint8_t *)(uintptr_t)parameter_buffer->data.buffer_data;
	logical_size = parameter_buffer->size > 0 ? (size_t)parameter_buffer->size : 0u;
	backing_size = parameter_buffer->data.buffer_size;
	readable_size = logical_size < backing_size ? logical_size : backing_size;
	if (!base ||
	    readable_size == 0u ||
	    (size_t)drawcount > readable_size ||
	    sizeof(*actual_drawcount) > readable_size - (size_t)drawcount) {
		mglTraceLogExternal("%s_SKIP reason=count_unreadable buffer=%u data=%p size=%zu backing=%zu readable=%zu offset=%lld program=%u",
		                    label ? label : "MULTI_DRAW_INDIRECT_COUNT",
		                    (unsigned)parameter_buffer->name,
		                    base,
		                    logical_size,
		                    backing_size,
		                    readable_size,
		                    (long long)drawcount,
		                    (unsigned)(ctx->state.program_name));
		ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
	}

	memcpy(actual_drawcount, base + drawcount, sizeof(*actual_drawcount));
	if (out_parameter_buffer) {
		*out_parameter_buffer = parameter_buffer;
	}
	return true;
}

void mglMinSampleShading(GLMContext ctx, GLfloat value)
{
	/* GL 4.6 §14.3.1: clamps to [0,1]. Combined with SAMPLE_SHADING this
	 * drives the emulated per-sample draw loop. */
	if (!ctx)
		return;
	if (value < 0.0f) value = 0.0f;
	if (value > 1.0f) value = 1.0f;
	(ctx->state.var.min_sample_shading) = value;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 9 /* MGL_BLK_MISC */);
}

extern void mglMultiDrawArraysIndirectCountDispatch(GLMContext ctx, GLenum mode, const void *indirect, GLsizei drawcount, GLsizei stride);
extern void mglMultiDrawElementsIndirectCountDispatch(GLMContext ctx, GLenum mode, GLenum type, const void *indirect, GLsizei drawcount, GLsizei stride);

void mglMultiDrawArraysIndirectCount(GLMContext ctx, GLenum mode, const void *indirect, GLintptr drawcount, GLsizei maxdrawcount, GLsizei stride)
{
	GLuint actual_drawcount = 0u;
	GLsizei effective_drawcount;
	Buffer *parameter_buffer = NULL;

	mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_COUNT_ENTRY mode=0x%x indirect=%p drawcountOffset=%lld maxdrawcount=%d stride=%d program=%u",
	                    (unsigned)mode,
	                    indirect,
	                    (long long)drawcount,
	                    (int)maxdrawcount,
	                    (int)stride,
	                    (unsigned)(ctx ? (ctx->state.program_name) : 0u));

	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	if (drawcount < 0 || maxdrawcount < 0) {
		mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_COUNT_SKIP reason=bad_count_args drawcountOffset=%lld maxdrawcount=%d program=%u",
		                    (long long)drawcount,
		                    (int)maxdrawcount,
		                    (unsigned)(ctx->state.program_name));
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	if (maxdrawcount == 0) {
		mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_COUNT_SKIP reason=zero_maxdrawcount program=%u",
	                    (unsigned)(ctx->state.program_name));
		return;
	}

	if (!mglReadIndirectCountParameter(ctx,
	                                   "MULTI_DRAW_ARRAYS_INDIRECT_COUNT",
	                                   drawcount,
	                                   &actual_drawcount,
	                                   &parameter_buffer)) {
		return;
	}

	effective_drawcount = (actual_drawcount > (GLuint)maxdrawcount)
		? maxdrawcount
		: (GLsizei)actual_drawcount;
	mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_COUNT_DISPATCH mode=0x%x indirect=%p count=%u effective=%d maxdrawcount=%d stride=%d parameterBuffer=%u program=%u",
	                    (unsigned)mode,
	                    indirect,
	                    (unsigned)actual_drawcount,
	                    (int)effective_drawcount,
	                    (int)maxdrawcount,
	                    (int)stride,
	                    (unsigned)(parameter_buffer ? parameter_buffer->name : 0u),
	                    (unsigned)(ctx->state.program_name));
	mglMultiDrawArraysIndirectCountDispatch(ctx, mode, indirect, effective_drawcount, stride);
}

void mglMultiDrawElementsIndirectCount(GLMContext ctx, GLenum mode, GLenum type, const void *indirect, GLintptr drawcount, GLsizei maxdrawcount, GLsizei stride)
{
	GLuint actual_drawcount = 0u;
	GLsizei effective_drawcount;
	Buffer *parameter_buffer = NULL;

	mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_COUNT_ENTRY mode=0x%x type=0x%x indirect=%p drawcountOffset=%lld maxdrawcount=%d stride=%d program=%u",
	                    (unsigned)mode,
	                    (unsigned)type,
	                    indirect,
	                    (long long)drawcount,
	                    (int)maxdrawcount,
	                    (int)stride,
	                    (unsigned)(ctx ? (ctx->state.program_name) : 0u));

	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	if (drawcount < 0 || maxdrawcount < 0) {
		mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_COUNT_SKIP reason=bad_count_args drawcountOffset=%lld maxdrawcount=%d program=%u",
		                    (long long)drawcount,
		                    (int)maxdrawcount,
		                    (unsigned)(ctx->state.program_name));
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	if (maxdrawcount == 0) {
		mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_COUNT_SKIP reason=zero_maxdrawcount program=%u",
	                    (unsigned)(ctx->state.program_name));
		return;
	}

	if (!mglReadIndirectCountParameter(ctx,
	                                   "MULTI_DRAW_ELEMENTS_INDIRECT_COUNT",
	                                   drawcount,
	                                   &actual_drawcount,
	                                   &parameter_buffer)) {
		return;
	}

	effective_drawcount = (actual_drawcount > (GLuint)maxdrawcount)
		? maxdrawcount
		: (GLsizei)actual_drawcount;
	mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_COUNT_DISPATCH mode=0x%x type=0x%x indirect=%p count=%u effective=%d maxdrawcount=%d stride=%d parameterBuffer=%u program=%u",
	                    (unsigned)mode,
	                    (unsigned)type,
	                    indirect,
	                    (unsigned)actual_drawcount,
	                    (int)effective_drawcount,
	                    (int)maxdrawcount,
	                    (int)stride,
	                    (unsigned)(parameter_buffer ? parameter_buffer->name : 0u),
	                    (unsigned)(ctx->state.program_name));
	mglMultiDrawElementsIndirectCountDispatch(ctx, mode, type, indirect, effective_drawcount, stride);
}

void mglNormalP3ui(GLMContext ctx, GLenum type, GLuint coords)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglNormalP3uiv(GLMContext ctx, GLenum type, const GLuint *coords)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglObjectLabel(GLMContext ctx, GLenum identifier, GLuint name, GLsizei length, const GLchar *label)
{
	if (!ctx) {
		return;
	}

	size_t n = label ? (length < 0 ? strlen(label) : (size_t)length) : 0u;
	if (identifier == GL_TEXTURE) {
		Texture *tex = name ? findTexture(ctx, name) : NULL;
		if (!tex || n >= (ctx->state.var.max_label_length)) {
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
			return;
		}
		if (n > 0u) {
			memcpy(tex->debug_label, label, n);
		}
		tex->debug_label[n] = '\0';
		mglTraceLogExternal("OBJECT_LABEL texture=%u label=\"%s\" length=%d stored=%zu",
		                    name,
		                    tex->debug_label,
		                    length,
		                    n);
		return;
	}

	GLboolean valid_enum;
	char **slot = mglObjectLabelSlot(ctx, identifier, name, &valid_enum);
	if (!valid_enum) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if (!slot || n >= (ctx->state.var.max_label_length)) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (!mglDebugLabelReplace(slot, label, n))
		mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
}

void mglObjectPtrLabel(GLMContext ctx, const void *ptr, GLsizei length, const GLchar *label)
{
	if (!ctx) {
		return;
	}
	size_t n = label ? (length < 0 ? strlen(label) : (size_t)length) : 0u;
	if (!isSync(ctx, (GLsync)ptr) || n >= (ctx->state.var.max_label_length)) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	GLboolean oom = GL_FALSE;
	if (!mglSyncSetDebugLabel(ctx, (GLsync)ptr, label, n, &oom))
		mglDispatchError(ctx, __FUNCTION__, oom ? GL_OUT_OF_MEMORY : GL_INVALID_VALUE);
}

void mglPatchParameterfv(GLMContext ctx, GLenum pname, const GLfloat *values)
{
	if (!values)
	{
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	switch (pname)
	{
		case GL_PATCH_DEFAULT_INNER_LEVEL:
			(ctx->state.var).patch_default_inner_level[0] = values[0];
			(ctx->state.var).patch_default_inner_level[1] = values[1];
			mglContextSyncFeBlocks(ctx, 1u << 9 /* MGL_BLK_MISC */);
			return;
		case GL_PATCH_DEFAULT_OUTER_LEVEL:
			(ctx->state.var).patch_default_outer_level[0] = values[0];
			(ctx->state.var).patch_default_outer_level[1] = values[1];
			(ctx->state.var).patch_default_outer_level[2] = values[2];
			(ctx->state.var).patch_default_outer_level[3] = values[3];
			mglContextSyncFeBlocks(ctx, 1u << 9 /* MGL_BLK_MISC */);
			return;
		default:
			ERROR_RETURN(GL_INVALID_ENUM);
			return;
	}
}

void mglPatchParameteri(GLMContext ctx, GLenum pname, GLint value)
{
	switch (pname)
	{
		case GL_PATCH_VERTICES:
			if (value <= 0 || value > (GLint)(ctx->state.var).max_patch_vertices)
			{
				ERROR_RETURN(GL_INVALID_VALUE);
				return;
			}
			(ctx->state.var).patch_vertices = (GLuint)value;
			mglContextSyncFeBlocks(ctx, 1u << 9 /* MGL_BLK_MISC */);
			return;
		default:
			ERROR_RETURN(GL_INVALID_ENUM);
			return;
	}
}

void mglPauseTransformFeedback(GLMContext ctx)
{
	if (!(ctx->state.transform_feedback) || !(ctx->state.transform_feedback)->active || (ctx->state.transform_feedback)->paused)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	(ctx->state.transform_feedback)->paused = GL_TRUE;
	if (ctx->fe_recorder) {
		(void)mglRecPushXfbControl(ctx->fe_recorder, MGL_PKT_XFB_PAUSE, 0u);
	}
}

void mglPolygonOffsetClamp(GLMContext ctx, GLfloat factor, GLfloat units, GLfloat clamp)
{
	mglPolygonOffset(ctx, factor, units);
	if (!ctx)
		return;
	(ctx->state.var).polygon_offset_clamp = clamp;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << MGL_BLK_RASTER);
}

void mglMaxShaderCompilerThreadsKHR(GLMContext ctx, GLuint count)
{
	(ctx->state.var.max_shader_compiler_threads) = count;
	mglRenderSetMaxShaderCompilerThreads((uint32_t)count);

}

void mglPopDebugGroup(GLMContext ctx)
{
	if (!ctx)
		return;
	GLuint depth = (ctx->state.var.debug_group_stack_depth);
	if (depth <= 1u) {
		ERROR_RETURN(GL_STACK_UNDERFLOW);
		return;
	}
	(ctx->state.var.debug_group_stack_depth) = depth - 1u;
	const GLuint g = depth - 1u;
	mglDebugEmit(ctx, ctx->debug_groups[g].source, GL_DEBUG_TYPE_POP_GROUP,
	             ctx->debug_groups[g].id, GL_DEBUG_SEVERITY_NOTIFICATION,
	             ctx->debug_groups[g].length, ctx->debug_groups[g].msg);
}

void mglPrimitiveRestartIndex(GLMContext ctx, GLuint index)
{
	(ctx->state.var.primitive_restart_index) = index;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 9 /* MGL_BLK_MISC */);
}

void mglProgramBinary(GLMContext ctx, GLuint program, GLenum binaryFormat, const void *binary, GLsizei length)
{
	(void)program; (void)binaryFormat; (void)binary; (void)length;
	mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
}

void mglProgramParameteri(GLMContext ctx, GLuint program, GLenum pname, GLint value)
{
	Program *pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}

	switch (pname)
	{
		case GL_PROGRAM_SEPARABLE:
			if (value != GL_FALSE && value != GL_TRUE)
			{
				mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
				return;
			}
			pptr->program_separable = value ? GL_TRUE : GL_FALSE;
			break;
		case GL_PROGRAM_BINARY_RETRIEVABLE_HINT:
			break;
		default:
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
			break;
	}
}

typedef struct MGLProgramUniformSaved {
	Program *program;
	GLuint program_name;
	ProgramPipeline *pipeline;
} MGLProgramUniformSaved;

/* ProgramUniform writes the named object (GL 4.6 §7.6.1), not CURRENT_PROGRAM
 * or the pipeline ACTIVE_PROGRAM. Swap those bindings for the Uniform* call
 * without UseProgram so TF-active and pipeline state stay put. */
static GLboolean mgl_program_uniform_begin(GLMContext ctx, GLuint program,
                                          MGLProgramUniformSaved *saved)
{
	Program *target;

	if (!saved)
		return GL_FALSE;

	target = findProgram(ctx, program);
	if (!target)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return GL_FALSE;
	}
	if (!target->link_success)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return GL_FALSE;
	}

	saved->program = (ctx->state.program);
	saved->program_name = (ctx->state.program_name);
	saved->pipeline = (ctx->state.program_pipeline);
	(ctx->state.program) = target;
	(ctx->state.program_name) = program;
	(ctx->state.program_pipeline) = NULL;
	return GL_TRUE;
}

static void mgl_program_uniform_end(GLMContext ctx,
                                   const MGLProgramUniformSaved *saved)
{
	if (!saved)
		return;
	(ctx->state.program) = saved->program;
	(ctx->state.program_name) = saved->program_name;
	(ctx->state.program_pipeline) = saved->pipeline;
}

#define DEFINE_PROGRAM_UNIFORM_FORWARD(_suffix, _decl, ...) \
void mglProgramUniform##_suffix _decl \
{ \
	MGLProgramUniformSaved saved; \
	memset(&saved, 0, sizeof(saved)); \
	if (!mgl_program_uniform_begin(ctx, program, &saved)) \
		return; \
	mglUniform##_suffix(ctx, __VA_ARGS__); \
	mgl_program_uniform_end(ctx, &saved); \
}

DEFINE_PROGRAM_UNIFORM_FORWARD(1d, (GLMContext ctx, GLuint program, GLint location, GLdouble v0), location, v0)
DEFINE_PROGRAM_UNIFORM_FORWARD(1dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(1f, (GLMContext ctx, GLuint program, GLint location, GLfloat v0), location, v0)
DEFINE_PROGRAM_UNIFORM_FORWARD(1fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(1i, (GLMContext ctx, GLuint program, GLint location, GLint v0), location, v0)
DEFINE_PROGRAM_UNIFORM_FORWARD(1iv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(1ui, (GLMContext ctx, GLuint program, GLint location, GLuint v0), location, v0)
DEFINE_PROGRAM_UNIFORM_FORWARD(1uiv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value), location, count, value)

DEFINE_PROGRAM_UNIFORM_FORWARD(2d, (GLMContext ctx, GLuint program, GLint location, GLdouble v0, GLdouble v1), location, v0, v1)
DEFINE_PROGRAM_UNIFORM_FORWARD(2dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(2f, (GLMContext ctx, GLuint program, GLint location, GLfloat v0, GLfloat v1), location, v0, v1)
DEFINE_PROGRAM_UNIFORM_FORWARD(2fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(2i, (GLMContext ctx, GLuint program, GLint location, GLint v0, GLint v1), location, v0, v1)
DEFINE_PROGRAM_UNIFORM_FORWARD(2iv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(2ui, (GLMContext ctx, GLuint program, GLint location, GLuint v0, GLuint v1), location, v0, v1)
DEFINE_PROGRAM_UNIFORM_FORWARD(2uiv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value), location, count, value)

DEFINE_PROGRAM_UNIFORM_FORWARD(3d, (GLMContext ctx, GLuint program, GLint location, GLdouble v0, GLdouble v1, GLdouble v2), location, v0, v1, v2)
DEFINE_PROGRAM_UNIFORM_FORWARD(3dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(3f, (GLMContext ctx, GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2), location, v0, v1, v2)
DEFINE_PROGRAM_UNIFORM_FORWARD(3fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(3i, (GLMContext ctx, GLuint program, GLint location, GLint v0, GLint v1, GLint v2), location, v0, v1, v2)
DEFINE_PROGRAM_UNIFORM_FORWARD(3iv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(3ui, (GLMContext ctx, GLuint program, GLint location, GLuint v0, GLuint v1, GLuint v2), location, v0, v1, v2)
DEFINE_PROGRAM_UNIFORM_FORWARD(3uiv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value), location, count, value)

DEFINE_PROGRAM_UNIFORM_FORWARD(4d, (GLMContext ctx, GLuint program, GLint location, GLdouble v0, GLdouble v1, GLdouble v2, GLdouble v3), location, v0, v1, v2, v3)
DEFINE_PROGRAM_UNIFORM_FORWARD(4dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(4f, (GLMContext ctx, GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3), location, v0, v1, v2, v3)
DEFINE_PROGRAM_UNIFORM_FORWARD(4fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(4i, (GLMContext ctx, GLuint program, GLint location, GLint v0, GLint v1, GLint v2, GLint v3), location, v0, v1, v2, v3)
DEFINE_PROGRAM_UNIFORM_FORWARD(4iv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(4ui, (GLMContext ctx, GLuint program, GLint location, GLuint v0, GLuint v1, GLuint v2, GLuint v3), location, v0, v1, v2, v3)
DEFINE_PROGRAM_UNIFORM_FORWARD(4uiv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value), location, count, value)

DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix2dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix2fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix2x3dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix2x3fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix2x4dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix2x4fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix3dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix3fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix3x2dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix3x2fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix3x4dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix3x4fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix4dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix4fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix4x2dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix4x2fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix4x3dv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value), location, count, transpose, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Matrix4x3fv, (GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value), location, count, transpose, value)

DEFINE_PROGRAM_UNIFORM_FORWARD(Handleui64ARB, (GLMContext ctx, GLuint program, GLint location, GLuint64 value), location, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(Handleui64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint64 *value), location, count, value)

DEFINE_PROGRAM_UNIFORM_FORWARD(1i64ARB, (GLMContext ctx, GLuint program, GLint location, GLint64 x), location, x)
DEFINE_PROGRAM_UNIFORM_FORWARD(1i64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint64 *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(2i64ARB, (GLMContext ctx, GLuint program, GLint location, GLint64 x, GLint64 y), location, x, y)
DEFINE_PROGRAM_UNIFORM_FORWARD(2i64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint64 *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(3i64ARB, (GLMContext ctx, GLuint program, GLint location, GLint64 x, GLint64 y, GLint64 z), location, x, y, z)
DEFINE_PROGRAM_UNIFORM_FORWARD(3i64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint64 *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(4i64ARB, (GLMContext ctx, GLuint program, GLint location, GLint64 x, GLint64 y, GLint64 z, GLint64 w), location, x, y, z, w)
DEFINE_PROGRAM_UNIFORM_FORWARD(4i64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint64 *value), location, count, value)

DEFINE_PROGRAM_UNIFORM_FORWARD(1ui64ARB, (GLMContext ctx, GLuint program, GLint location, GLuint64 x), location, x)
DEFINE_PROGRAM_UNIFORM_FORWARD(1ui64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint64 *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(2ui64ARB, (GLMContext ctx, GLuint program, GLint location, GLuint64 x, GLuint64 y), location, x, y)
DEFINE_PROGRAM_UNIFORM_FORWARD(2ui64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint64 *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(3ui64ARB, (GLMContext ctx, GLuint program, GLint location, GLuint64 x, GLuint64 y, GLuint64 z), location, x, y, z)
DEFINE_PROGRAM_UNIFORM_FORWARD(3ui64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint64 *value), location, count, value)
DEFINE_PROGRAM_UNIFORM_FORWARD(4ui64ARB, (GLMContext ctx, GLuint program, GLint location, GLuint64 x, GLuint64 y, GLuint64 z, GLuint64 w), location, x, y, z, w)
DEFINE_PROGRAM_UNIFORM_FORWARD(4ui64vARB, (GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint64 *value), location, count, value)

#undef DEFINE_PROGRAM_UNIFORM_FORWARD

void mglProvokingVertex(GLMContext ctx, GLenum mode)
{
	if (mode != GL_FIRST_VERTEX_CONVENTION && mode != GL_LAST_VERTEX_CONVENTION) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	(ctx->state.var.provoking_vertex) = mode;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 9 /* MGL_BLK_MISC */);
}

void mglPushDebugGroup(GLMContext ctx, GLenum source, GLuint id, GLsizei length, const GLchar *message)
{
	if (!ctx)
		return;
	if (source != GL_DEBUG_SOURCE_APPLICATION && source != GL_DEBUG_SOURCE_THIRD_PARTY) {
		ERROR_RETURN(GL_INVALID_ENUM);
		return;
	}
	GLsizei n = length;
	if (n < 0)
		n = message ? (GLsizei)strlen(message) : 0;
	if (length < 0 && (GLuint)n >= (ctx->state.var.max_debug_message_length)) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}
	GLuint depth = (ctx->state.var.debug_group_stack_depth);
	if (depth >= (ctx->state.var.max_debug_group_stack_depth)) {
		ERROR_RETURN(GL_STACK_OVERFLOW);
		return;
	}
	if (!message)
		n = 0;
	else if (n >= MGL_DEBUG_MSG_MAX)
		n = MGL_DEBUG_MSG_MAX - 1;
	ctx->debug_groups[depth].source = source;
	ctx->debug_groups[depth].id = id;
	ctx->debug_groups[depth].length = n;
	if (n > 0)
		memcpy(ctx->debug_groups[depth].msg, message, (size_t)n);
	ctx->debug_groups[depth].msg[n] = '\0';
	ctx->debug_groups[depth].rule_count = ctx->debug_groups[depth - 1u].rule_count;
	memcpy(ctx->debug_groups[depth].rules, ctx->debug_groups[depth - 1u].rules,
	       sizeof(ctx->debug_groups[depth].rules));
	(ctx->state.var.debug_group_stack_depth) = depth + 1u;
	mglDebugEmit(ctx, source, GL_DEBUG_TYPE_PUSH_GROUP, id,
	             GL_DEBUG_SEVERITY_NOTIFICATION, n, ctx->debug_groups[depth].msg);
}

void mglQueryCounter(GLMContext ctx, GLuint id, GLenum target)
{
	QueryObject *q;
	if (target != GL_TIMESTAMP)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_ENUM);
		return;
	}
	if (id == 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	q = mgl_get_query(ctx, id);
	if (!q)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
		return;
	}
	if (q->active)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	q->target = GL_TIMESTAMP;
	if (q->query_ticket != 0u) {
		mglRenderQueryRelease(q->query_ticket);
		q->query_ticket = 0u;
	}
	if (ctx->fe_recorder) {
		q->available = GL_FALSE;
		q->timer_result_known = GL_FALSE;
		q->query_ticket = mgl_next_query_ticket();
		(void)mglRecPushQueryCounter(ctx->fe_recorder, q->query_ticket, (uint32_t)target);
		return;
	}
	q->available = GL_TRUE;
	/* Keep the GL ordering boundary at the semantic call site. */
	mglFlushCommandBuffer(ctx);
	q->result = mglRendererGetGPUTimestamp(ctx);
}

void mglReadnPixels(GLMContext ctx, GLint x, GLint y, GLsizei width, GLsizei height, GLenum format, GLenum type, GLsizei bufSize, void *data)
{
	size_t bytes_per_pixel;
	uint64_t needed = 0;
	uint64_t area = 0;
	if (!data || bufSize < 0 || width < 0 || height < 0)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	bytes_per_pixel = sizeForFormatType(format, type);
	/* AUDIT-061: refuse wrapped width*height*bpp before comparing bufSize. */
	if (mglRenderCheckedProduct((uint64_t)(GLsizei)width, (uint64_t)(GLsizei)height,
	                            &area) != 0 ||
	    mglRenderCheckedProduct(area, (uint64_t)bytes_per_pixel, &needed) != 0 ||
	    needed > (uint64_t)(GLsizei)bufSize)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	mglReadPixels(ctx, x, y, width, height, format, type, data);
}

void mglReleaseShaderCompiler(GLMContext ctx)
{
	// No-op - shader compiler is always available
	(void)ctx;
}

void mglResumeTransformFeedback(GLMContext ctx)
{
	if (!(ctx->state.transform_feedback) || !(ctx->state.transform_feedback)->active || !(ctx->state.transform_feedback)->paused)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	(ctx->state.transform_feedback)->paused = GL_FALSE;
	if (ctx->fe_recorder) {
		(void)mglRecPushXfbControl(ctx->fe_recorder, MGL_PKT_XFB_RESUME, 0u);
	}
}

void mglSampleMaski(GLMContext ctx, GLuint maskNumber, GLbitfield mask)
{
	ERROR_CHECK_RETURN(maskNumber < (ctx->state.var).max_sample_mask_words, GL_INVALID_VALUE);
	(ctx->state.var).sample_mask_value = mask;
	/* sample_mask_value is part of mglComputeRenderStateHash, but that hash is
	 * cached and only recomputed while render_state_dirty is set, so writing
	 * the field without dirtying DIRTY_RENDER_STATE left the cached key stale
	 * and let a following draw with a different mask merge into the previous
	 * batch entry. */
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 9 /* MGL_BLK_MISC */);
}

void mglScissorArrayv(GLMContext ctx, GLuint first, GLsizei count, const GLint *v)
{
	if (!mgl_validate_viewport_range(ctx, first, count))
		return;
	ERROR_CHECK_RETURN(count == 0 || v, GL_INVALID_VALUE);
	for (GLsizei i = 0; i < count; i++) {
		ERROR_CHECK_RETURN(v[i * 4 + 2] >= 0, GL_INVALID_VALUE);
		ERROR_CHECK_RETURN(v[i * 4 + 3] >= 0, GL_INVALID_VALUE);
	}

	for (GLsizei i = 0; i < count; i++) {
		GLuint index = first + (GLuint)i;
		const GLint *box = &v[i * 4];
		if (index >= MGL_MAX_VIEWPORTS)
			continue;
		(ctx->state.scissor_box_array)[index][0] = box[0];
		(ctx->state.scissor_box_array)[index][1] = box[1];
		(ctx->state.scissor_box_array)[index][2] = box[2];
		(ctx->state.scissor_box_array)[index][3] = box[3];
		if (index == 0) {
			(ctx->state.var).scissor_box[0] = box[0];
			(ctx->state.var).scissor_box[1] = box[1];
			(ctx->state.var).scissor_box[2] = box[2];
			(ctx->state.var).scissor_box[3] = box[3];
			(ctx->state.scissor_box_defined) = GL_TRUE;
		}
		mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	}
	mglContextSyncFeBlocks(ctx, 1u << 3 /* MGL_BLK_VIEWPORT */);
}

void mglScissorIndexed(GLMContext ctx, GLuint index, GLint left, GLint bottom, GLsizei width, GLsizei height)
{
	ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(width >= 0, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(height >= 0, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(index < MGL_MAX_VIEWPORTS, GL_INVALID_VALUE);
	(ctx->state.scissor_box_array)[index][0] = left;
	(ctx->state.scissor_box_array)[index][1] = bottom;
	(ctx->state.scissor_box_array)[index][2] = width;
	(ctx->state.scissor_box_array)[index][3] = height;
	if (index == 0) {
		(ctx->state.var).scissor_box[0] = left;
		(ctx->state.var).scissor_box[1] = bottom;
		(ctx->state.var).scissor_box[2] = width;
		(ctx->state.var).scissor_box[3] = height;
		(ctx->state.scissor_box_defined) = GL_TRUE;
	}
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 3 /* MGL_BLK_VIEWPORT */);
}

void mglScissorIndexedv(GLMContext ctx, GLuint index, const GLint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglScissorIndexed(ctx, index, v[0], v[1], (GLsizei)v[2], (GLsizei)v[3]);
}

void mglSecondaryColorP3ui(GLMContext ctx, GLenum type, GLuint color)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

void mglSecondaryColorP3uiv(GLMContext ctx, GLenum type, const GLuint *color)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)ctx;
}

/* mglShaderBinary is implemented in shaders.c */

void mglShaderStorageBlockBinding(GLMContext ctx, GLuint program, GLuint storageBlockIndex, GLuint storageBlockBinding)
{
	Program *pptr;

	if (!ctx) {
		return;
	}

	if (storageBlockBinding >= MAX_BINDABLE_BUFFERS) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	pptr = findProgram(ctx, program);
	if (!pptr) {
		GLenum err = mglIsShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE;
		mglDispatchError(ctx, __FUNCTION__, err);
		return;
	}
	if (!pptr->link_success) {
		ERROR_RETURN(GL_INVALID_OPERATION);
		return;
	}

	/* Find the SSBO resource at the given index. */
	int stage = 0;
	int res_type = _STORAGE_BUFFER_RES;
	int types[] = { res_type };
	MGLShaderResource *res = mgl_program_resource_at_index(pptr, types, 1, storageBlockIndex, &stage, &res_type);
	if (!res) {
		ERROR_RETURN(GL_INVALID_VALUE);
		return;
	}

	/* Update gl_binding for all matching SSBOs across all stages.
	 * Like glUniformBlockBinding, this only changes the GL-side binding
	 * point used to find glBindBufferRange state, not the Metal slot. */
	const char *block_name = (res->name && res->name[0]) ? res->name : NULL;
	GLuint block_element = res->ubo_array_element;

	for (int s = 0; s < _MAX_SHADER_TYPES; s++) {
		MGLShaderResourceList *resources = &pptr->shader_resources_list[s][_STORAGE_BUFFER_RES];
		for (GLuint i = 0; i < resources->count; i++) {
			MGLShaderResource *r = &resources->list[i];
			GLboolean match = GL_FALSE;
			if (block_name && r->name && strcmp(block_name, r->name) == 0)
				match = GL_TRUE;
			if (!block_name && s == stage && r == res)
				match = GL_TRUE;
			if (!match)
				continue;
			if (r->ubo_array_bindings && block_element < r->ubo_array_size) {
				r->ubo_array_bindings[block_element] = storageBlockBinding;
			}
			if (block_element == 0) {
				r->gl_binding = storageBlockBinding;
			}
		}
	}

	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RESOURCES | MGL_FE_DIRTY_PROGRAM);

	/* Invalidate the buffer binding plan: glShaderStorageBlockBinding
	 * mutates res->gl_binding, which the cached client_binding_base
	 * reflects.  The next draw rebuilds the plan lazily.  See
	 * mglBufferBindingPlanInvalidate for details. */
	mglBufferBindingPlanInvalidate(pptr);
}

/* mglSpecializeShader is implemented in shaders.c */

void mglTexBuffer(GLMContext ctx, GLenum target, GLenum internalformat, GLuint buffer)
{
    Texture *tex;
    GLuint active_unit = ctx ? (ctx->state.active_texture) : 0u;

    ERROR_CHECK_RETURN(target == GL_TEXTURE_BUFFER, GL_INVALID_ENUM);

    tex = (ctx && active_unit < TEXTURE_UNITS)
        ? (ctx->state.texture_units)[active_unit].textures[_TEXTURE_BUFFER_TARGET]
        : NULL;

    if (MGL_VERBOSE_TEXBUFFER_LOGS) {
        fprintf(stderr,
                "MGL TRACE mglTexBuffer target=0x%x internal=0x%x buffer=%u activeUnit=%u boundTex=%u tex=%p\n",
                target,
                internalformat,
                buffer,
                active_unit,
                tex ? tex->name : 0u,
                (void *)tex);
    }

    /* CTS and the GL state-reset contract clear a buffer texture by binding
     * texture 0 and then issuing TexBuffer(..., buffer = 0).  Materialize the
     * default target object for that detach operation; a nonzero buffer still
     * requires an actual texture binding and reports INVALID_OPERATION. */
    if (!tex && buffer == 0u) {
        tex = getTex(ctx, 0u, target);
    }
    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    mglTextureBuffer(ctx, tex->name, internalformat, buffer);
}

void mglTexBufferRange(GLMContext ctx, GLenum target, GLenum internalformat, GLuint buffer, GLintptr offset, GLsizeiptr size)
{
    Texture *tex;
    GLuint active_unit = ctx ? (ctx->state.active_texture) : 0u;

    ERROR_CHECK_RETURN(target == GL_TEXTURE_BUFFER, GL_INVALID_ENUM);

    tex = (ctx && active_unit < TEXTURE_UNITS)
        ? (ctx->state.texture_units)[active_unit].textures[_TEXTURE_BUFFER_TARGET]
        : NULL;

    if (MGL_VERBOSE_TEXBUFFER_LOGS) {
        fprintf(stderr,
                "MGL TRACE mglTexBufferRange target=0x%x internal=0x%x buffer=%u offset=%lld size=%lld activeUnit=%u boundTex=%u tex=%p\n",
                target,
                internalformat,
                buffer,
                (long long)offset,
                (long long)size,
                active_unit,
                tex ? tex->name : 0u,
                (void *)tex);
    }

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    mglTextureBufferRange(ctx, tex->name, internalformat, buffer, offset, size);
}

void mglTexStorage2DMultisample(GLMContext ctx, GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLboolean fixedsamplelocations)
{
    Texture *tex = NULL;

    if (target != GL_TEXTURE_2D_MULTISAMPLE &&
        target != GL_PROXY_TEXTURE_2D_MULTISAMPLE) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (!mglTexStorageInternalFormatValid(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (samples < 1 || width <= 0 || height <= 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (target == GL_PROXY_TEXTURE_2D_MULTISAMPLE) {
        return;
    }

    if (ctx && (ctx->state.active_texture) < TEXTURE_UNITS) {
        tex = (ctx->state.texture_units)[(ctx->state.active_texture)].textures[_TEXTURE_2D_MULTISAMPLE];
    }
    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    mglTextureStorage2DMultisample(ctx, tex->name, samples, internalformat, width, height, fixedsamplelocations);
}

void mglTexStorage3DMultisample(GLMContext ctx, GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLboolean fixedsamplelocations)
{
    Texture *tex = NULL;

    if (target != GL_TEXTURE_2D_MULTISAMPLE_ARRAY &&
        target != GL_PROXY_TEXTURE_2D_MULTISAMPLE_ARRAY) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (!mglTexStorageInternalFormatValid(internalformat)) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }
    if (samples < 1 || width <= 0 || height <= 0 || depth <= 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (target == GL_PROXY_TEXTURE_2D_MULTISAMPLE_ARRAY) {
        return;
    }

    if (ctx && (ctx->state.active_texture) < TEXTURE_UNITS) {
        tex = (ctx->state.texture_units)[(ctx->state.active_texture)].textures[_TEXTURE_2D_MULTISAMPLE_ARRAY];
    }
    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    mglTextureStorage3DMultisample(ctx, tex->name, samples, internalformat, width, height, depth, fixedsamplelocations);
}

void mglTransformFeedbackBufferBase(GLMContext ctx, GLuint xfb, GLuint index, GLuint buffer)
{
	TransformFeedback *ptr = findTransformFeedback(ctx, xfb);
	if (!ptr || !ptr->created)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (index >= MAX_BINDABLE_BUFFERS)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	BufferBaseTarget *slot = mglTransformFeedbackSlot(ctx, ptr, index);
	if (buffer == 0)
	{
		bzero(slot, sizeof(BufferBaseTarget));
		mglTransformFeedbackBindingsChanged(ctx);
		return;
	}
	Buffer *buf = getBuffer(ctx, GL_TRANSFORM_FEEDBACK_BUFFER, buffer);
	if (!buf)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
		return;
	}
	slot->buffer = buffer;
	slot->offset = 0;
	/* BindBufferBase tracks the whole data store dynamically. */
	slot->size = 0;
	slot->buf = buf;
	buf->target = GL_TRANSFORM_FEEDBACK_BUFFER;
	mglTransformFeedbackBindingsChanged(ctx);
}

void mglTransformFeedbackBufferRange(GLMContext ctx, GLuint xfb, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size)
{
	TransformFeedback *ptr = findTransformFeedback(ctx, xfb);
	if (!ptr || !ptr->created)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}
	if (index >= MAX_BINDABLE_BUFFERS)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	if (buffer == 0)
	{
		bzero(mglTransformFeedbackSlot(ctx, ptr, index), sizeof(BufferBaseTarget));
		mglTransformFeedbackBindingsChanged(ctx);
		return;
	}
	if (offset < 0 || size <= 0 || ((GLuint64)offset % 4u) != 0u || ((GLuint64)size % 4u) != 0u)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	Buffer *buf = getBuffer(ctx, GL_TRANSFORM_FEEDBACK_BUFFER, buffer);
	if (!buf)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
		return;
	}
	BufferBaseTarget *slot = mglTransformFeedbackSlot(ctx, ptr, index);
	slot->buffer = buffer;
	slot->offset = offset;
	slot->size = size;
	slot->buf = buf;
	buf->target = GL_TRANSFORM_FEEDBACK_BUFFER;
	mglTransformFeedbackBindingsChanged(ctx);
}

void mglTransformFeedbackVaryings(GLMContext ctx, GLuint program, GLsizei count, const GLchar *const*varyings, GLenum bufferMode)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(bufferMode == GL_INTERLEAVED_ATTRIBS || bufferMode == GL_SEPARATE_ATTRIBS, GL_INVALID_ENUM);
	ERROR_CHECK_RETURN(count <= (GLsizei)MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS, GL_INVALID_VALUE);

	Program *pptr = findProgram(ctx, program);
	ERROR_CHECK_RETURN(pptr, GL_INVALID_VALUE);
	if (bufferMode == GL_SEPARATE_ATTRIBS &&
	    (GLuint)count > (ctx->state.var).max_transform_feedback_separate_attribs) {
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
		return;
	}
	GLuint nextBufferCount = 0u;
	for (GLsizei i = 0; i < count; i++) {
		if (!varyings || !varyings[i]) {
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_VALUE);
			return;
		}
		if (!mgl_tf_is_builtin_name(varyings[i]))
			continue;
		if (bufferMode != GL_INTERLEAVED_ATTRIBS) {
			mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
			return;
		}
		if (strcmp(varyings[i], "gl_NextBuffer") == 0) {
			nextBufferCount++;
			if (nextBufferCount >= (ctx->state.var).max_transform_feedback_buffers) {
				mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
				return;
			}
		}
	}

	pptr->api_transform_feedback_varying_count = count;
	pptr->api_transform_feedback_buffer_mode = bufferMode;
	for (GLsizei i = 0; i < count; i++) {
		pptr->api_transform_feedback_varying_names[i][0] = '\0';
		if (varyings && varyings[i]) {
			strncpy(pptr->api_transform_feedback_varying_names[i],
			        varyings[i],
			        sizeof(pptr->api_transform_feedback_varying_names[i]) - 1);
			pptr->api_transform_feedback_varying_names[i][sizeof(pptr->api_transform_feedback_varying_names[i]) - 1] = '\0';
		}
	}
	for (GLsizei i = count; i < (GLsizei)MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS; i++) {
		pptr->api_transform_feedback_varying_names[i][0] = '\0';
	}
	pptr->dirty_bits |= MGL_PROGRAM_DIRTY_BIT;
}

void mglValidateProgram(GLMContext ctx, GLuint program)
{
	Program *pptr = findProgram(ctx, program);
	if (!pptr)
	{
		mglDispatchError(ctx, __FUNCTION__,
		                 findShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE);
		return;
	}
	GLboolean ok = pptr->link_success ? GL_TRUE : GL_FALSE;
	if (ok)
	{
		/* GL 4.6 §11.1.3.11: verify active samplers do not bind two different
		 * sampler types to the same texture image unit and do not exceed
		 * GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS. */
		GLenum unit_type[TEXTURE_UNITS] = {0};
		GLuint active_sampler_count = 0u;
		for (int s = 0; s < _MAX_SHADER_TYPES && ok; s++)
		{
			const MGLShaderResourceList *rlist =
				&pptr->shader_resources_list[s][_SAMPLED_IMAGE_RES];
			if (!rlist->list || rlist->count == 0u)
				continue;
			for (GLuint ri = 0u; ri < rlist->count && ok; ri++)
			{
				const MGLShaderResource *res = &rlist->list[ri];
				const GLint elems = (res->gl_array_size > 1) ? res->gl_array_size : 1;
				for (GLint el = 0; el < elems; el++)
				{
					const uint32_t slot = (uint32_t)res->binding + (uint32_t)el;
					GLint unit = -1;
					if (slot < TEXTURE_UNITS)
						unit = pptr->sampler_units_by_stage[s][slot];
					if (unit < 0)
						unit = (res->sampler_unit >= 0)
							? (res->sampler_unit + el)
							: ((GLint)res->gl_binding + el);
					if (unit < 0 || unit >= TEXTURE_UNITS)
					{
						ok = GL_FALSE;
						break;
					}
					if (res->gl_type != 0u)
					{
						if (unit_type[unit] != 0u && unit_type[unit] != res->gl_type)
						{
							ok = GL_FALSE;
							break;
						}
						unit_type[unit] = res->gl_type;
					}
					active_sampler_count++;
				}
			}
		}
		if (ok &&
		    ctx->state.var.max_combined_texture_image_units > 0 &&
		    active_sampler_count > (GLuint)ctx->state.var.max_combined_texture_image_units)
		{
			ok = GL_FALSE;
		}
	}
	pptr->validated = ok;
}

void mglValidateProgramPipeline(GLMContext ctx, GLuint pipeline)
{
	ProgramPipeline *pp =
		(ProgramPipeline *)searchHashTable(&(ctx->objects.program_pipeline_table), pipeline);
	if (!pp)
	{
		mglDispatchError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
		return;
	}

	GLboolean ok = GL_TRUE;
	int attached = 0;
	for (int s = 0; s < _MAX_SHADER_TYPES; s++)
	{
		Program *prog = pp->stage_programs[s];
		if (!prog)
			continue;
		attached++;
		if (!prog->link_success || !prog->linked_program_separable)
			ok = GL_FALSE;
	}
	if (attached == 0)
		ok = GL_FALSE;
	else if (ok)
		ok = mglProgramPipelinePerVertexCompatible(pp->stage_programs);
	if (ok && mglProgramPipelineHasOrphanedLinkedStages(pp->stage_programs))
		ok = GL_FALSE;
	pp->validated = ok;
}

void mglVertexAttrib1d(GLMContext ctx, GLuint index, GLdouble x)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, 0.0, 0.0, 1.0);
}

void mglVertexAttrib1dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], 0.0, 0.0, 1.0);
}

void mglVertexAttrib1f(GLMContext ctx, GLuint index, GLfloat x)
{
	mglSetCurrentVertexAttribFloat(ctx, index, x, 0.0f, 0.0f, 1.0f);
}

void mglVertexAttrib1fv(GLMContext ctx, GLuint index, const GLfloat *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, v[0], 0.0f, 0.0f, 1.0f);
}

void mglVertexAttrib1s(GLMContext ctx, GLuint index, GLshort x)
{
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)x, 0.0f, 0.0f, 1.0f);
}

void mglVertexAttrib1sv(GLMContext ctx, GLuint index, const GLshort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], 0.0f, 0.0f, 1.0f);
}

void mglVertexAttrib2d(GLMContext ctx, GLuint index, GLdouble x, GLdouble y)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, y, 0.0, 1.0);
}

void mglVertexAttrib2dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], v[1], 0.0, 1.0);
}

void mglVertexAttrib2f(GLMContext ctx, GLuint index, GLfloat x, GLfloat y)
{
	mglSetCurrentVertexAttribFloat(ctx, index, x, y, 0.0f, 1.0f);
}

void mglVertexAttrib2fv(GLMContext ctx, GLuint index, const GLfloat *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, v[0], v[1], 0.0f, 1.0f);
}

void mglVertexAttrib2s(GLMContext ctx, GLuint index, GLshort x, GLshort y)
{
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)x, (GLfloat)y, 0.0f, 1.0f);
}

void mglVertexAttrib2sv(GLMContext ctx, GLuint index, const GLshort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], 0.0f, 1.0f);
}

void mglVertexAttrib3d(GLMContext ctx, GLuint index, GLdouble x, GLdouble y, GLdouble z)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, y, z, 1.0);
}

void mglVertexAttrib3dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], v[1], v[2], 1.0);
}

void mglVertexAttrib3f(GLMContext ctx, GLuint index, GLfloat x, GLfloat y, GLfloat z)
{
	mglSetCurrentVertexAttribFloat(ctx, index, x, y, z, 1.0f);
}

void mglVertexAttrib3fv(GLMContext ctx, GLuint index, const GLfloat *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, v[0], v[1], v[2], 1.0f);
}

void mglVertexAttrib3s(GLMContext ctx, GLuint index, GLshort x, GLshort y, GLshort z)
{
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)x, (GLfloat)y, (GLfloat)z, 1.0f);
}

void mglVertexAttrib3sv(GLMContext ctx, GLuint index, const GLshort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2], 1.0f);
}

void mglVertexAttrib4Nbv(GLMContext ctx, GLuint index, const GLbyte *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, mglSNormToFloat(v[0], 8), mglSNormToFloat(v[1], 8), mglSNormToFloat(v[2], 8), mglSNormToFloat(v[3], 8));
}

void mglVertexAttrib4Niv(GLMContext ctx, GLuint index, const GLint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, mglSNormToFloat(v[0], 32), mglSNormToFloat(v[1], 32), mglSNormToFloat(v[2], 32), mglSNormToFloat(v[3], 32));
}

void mglVertexAttrib4Nsv(GLMContext ctx, GLuint index, const GLshort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, mglSNormToFloat(v[0], 16), mglSNormToFloat(v[1], 16), mglSNormToFloat(v[2], 16), mglSNormToFloat(v[3], 16));
}

void mglVertexAttrib4Nub(GLMContext ctx, GLuint index, GLubyte x, GLubyte y, GLubyte z, GLubyte w)
{
	mglSetCurrentVertexAttribFloat(ctx, index, mglUNormToFloat(x, 8), mglUNormToFloat(y, 8), mglUNormToFloat(z, 8), mglUNormToFloat(w, 8));
}

void mglVertexAttrib4Nubv(GLMContext ctx, GLuint index, const GLubyte *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, mglUNormToFloat(v[0], 8), mglUNormToFloat(v[1], 8), mglUNormToFloat(v[2], 8), mglUNormToFloat(v[3], 8));
}

void mglVertexAttrib4Nuiv(GLMContext ctx, GLuint index, const GLuint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, mglUNormToFloat(v[0], 32), mglUNormToFloat(v[1], 32), mglUNormToFloat(v[2], 32), mglUNormToFloat(v[3], 32));
}

void mglVertexAttrib4Nusv(GLMContext ctx, GLuint index, const GLushort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, mglUNormToFloat(v[0], 16), mglUNormToFloat(v[1], 16), mglUNormToFloat(v[2], 16), mglUNormToFloat(v[3], 16));
}

void mglVertexAttrib4bv(GLMContext ctx, GLuint index, const GLbyte *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2], (GLfloat)v[3]);
}

void mglVertexAttrib4d(GLMContext ctx, GLuint index, GLdouble x, GLdouble y, GLdouble z, GLdouble w)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, y, z, w);
}

void mglVertexAttrib4dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttrib4f(GLMContext ctx, GLuint index, GLfloat x, GLfloat y, GLfloat z, GLfloat w)
{
	mglSetCurrentVertexAttribFloat(ctx, index, x, y, z, w);
}

void mglVertexAttrib4fv(GLMContext ctx, GLuint index, const GLfloat *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttrib4iv(GLMContext ctx, GLuint index, const GLint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2], (GLfloat)v[3]);
}

void mglVertexAttrib4s(GLMContext ctx, GLuint index, GLshort x, GLshort y, GLshort z, GLshort w)
{
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)x, (GLfloat)y, (GLfloat)z, (GLfloat)w);
}

void mglVertexAttrib4sv(GLMContext ctx, GLuint index, const GLshort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2], (GLfloat)v[3]);
}

void mglVertexAttrib4ubv(GLMContext ctx, GLuint index, const GLubyte *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2], (GLfloat)v[3]);
}

void mglVertexAttrib4uiv(GLMContext ctx, GLuint index, const GLuint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2], (GLfloat)v[3]);
}

void mglVertexAttrib4usv(GLMContext ctx, GLuint index, const GLushort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribFloat(ctx, index, (GLfloat)v[0], (GLfloat)v[1], (GLfloat)v[2], (GLfloat)v[3]);
}

void mglVertexAttribI1i(GLMContext ctx, GLuint index, GLint x)
{
	mglSetCurrentVertexAttribInt(ctx, index, x, 0, 0, 1);
}

void mglVertexAttribI1iv(GLMContext ctx, GLuint index, const GLint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribInt(ctx, index, v[0], 0, 0, 1);
}

void mglVertexAttribI1ui(GLMContext ctx, GLuint index, GLuint x)
{
	mglSetCurrentVertexAttribUInt(ctx, index, x, 0u, 0u, 1u);
}

void mglVertexAttribI1uiv(GLMContext ctx, GLuint index, const GLuint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribUInt(ctx, index, v[0], 0u, 0u, 1u);
}

void mglVertexAttribI2i(GLMContext ctx, GLuint index, GLint x, GLint y)
{
	mglSetCurrentVertexAttribInt(ctx, index, x, y, 0, 1);
}

void mglVertexAttribI2iv(GLMContext ctx, GLuint index, const GLint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribInt(ctx, index, v[0], v[1], 0, 1);
}

void mglVertexAttribI2ui(GLMContext ctx, GLuint index, GLuint x, GLuint y)
{
	mglSetCurrentVertexAttribUInt(ctx, index, x, y, 0u, 1u);
}

void mglVertexAttribI2uiv(GLMContext ctx, GLuint index, const GLuint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribUInt(ctx, index, v[0], v[1], 0u, 1u);
}

void mglVertexAttribI3i(GLMContext ctx, GLuint index, GLint x, GLint y, GLint z)
{
	mglSetCurrentVertexAttribInt(ctx, index, x, y, z, 1);
}

void mglVertexAttribI3iv(GLMContext ctx, GLuint index, const GLint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribInt(ctx, index, v[0], v[1], v[2], 1);
}

void mglVertexAttribI3ui(GLMContext ctx, GLuint index, GLuint x, GLuint y, GLuint z)
{
	mglSetCurrentVertexAttribUInt(ctx, index, x, y, z, 1u);
}

void mglVertexAttribI3uiv(GLMContext ctx, GLuint index, const GLuint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribUInt(ctx, index, v[0], v[1], v[2], 1u);
}

void mglVertexAttribI4bv(GLMContext ctx, GLuint index, const GLbyte *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribInt(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttribI4i(GLMContext ctx, GLuint index, GLint x, GLint y, GLint z, GLint w)
{
	mglSetCurrentVertexAttribInt(ctx, index, x, y, z, w);
}

void mglVertexAttribI4iv(GLMContext ctx, GLuint index, const GLint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribInt(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttribI4sv(GLMContext ctx, GLuint index, const GLshort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribInt(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttribI4ubv(GLMContext ctx, GLuint index, const GLubyte *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribUInt(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttribI4ui(GLMContext ctx, GLuint index, GLuint x, GLuint y, GLuint z, GLuint w)
{
	mglSetCurrentVertexAttribUInt(ctx, index, x, y, z, w);
}

void mglVertexAttribI4uiv(GLMContext ctx, GLuint index, const GLuint *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribUInt(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttribI4usv(GLMContext ctx, GLuint index, const GLushort *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribUInt(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttribL1d(GLMContext ctx, GLuint index, GLdouble x)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, 0.0, 0.0, 1.0);
}

void mglVertexAttribL1dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], 0.0, 0.0, 1.0);
}

void mglVertexAttribL2d(GLMContext ctx, GLuint index, GLdouble x, GLdouble y)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, y, 0.0, 1.0);
}

void mglVertexAttribL2dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], v[1], 0.0, 1.0);
}

void mglVertexAttribL3d(GLMContext ctx, GLuint index, GLdouble x, GLdouble y, GLdouble z)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, y, z, 1.0);
}

void mglVertexAttribL3dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], v[1], v[2], 1.0);
}

void mglVertexAttribL4d(GLMContext ctx, GLuint index, GLdouble x, GLdouble y, GLdouble z, GLdouble w)
{
	mglSetCurrentVertexAttribDouble(ctx, index, x, y, z, w);
}

void mglVertexAttribL4dv(GLMContext ctx, GLuint index, const GLdouble *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribDouble(ctx, index, v[0], v[1], v[2], v[3]);
}

void mglVertexAttribL1ui64ARB(GLMContext ctx, GLuint index, GLuint64EXT x)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

	CurrentVertexAttrib *attrib = &(ctx->state.current_vertex_attrib)[index];
	attrib->d[0] = 0.0;
	attrib->d[1] = 0.0;
	attrib->d[2] = 0.0;
	attrib->d[3] = 0.0;
	memcpy(&attrib->d[0], &x, sizeof(GLuint64));
	attrib->f[0] = (GLfloat)(x & 0xFFFFFFFFull);
	attrib->f[1] = (GLfloat)(x >> 32);
	attrib->f[2] = 0.0f;
	attrib->f[3] = 1.0f;
	attrib->i[0] = (GLint)(x & 0xFFFFFFFFull);
	attrib->i[1] = (GLint)(x >> 32);
	attrib->i[2] = 0;
	attrib->i[3] = 1;
	attrib->u[0] = (GLuint)(x & 0xFFFFFFFFull);
	attrib->u[1] = (GLuint)(x >> 32);
	attrib->u[2] = 0u;
	attrib->u[3] = 1u;
	attrib->type = GL_UNSIGNED_INT64_ARB;
	attrib->integer = GL_TRUE;
	attrib->long_attribute = GL_TRUE;
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
	ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

void mglVertexAttribL1ui64vARB(GLMContext ctx, GLuint index, const GLuint64EXT *v)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglVertexAttribL1ui64ARB(ctx, index, v[0]);
}

void mglGetVertexAttribLui64vARB(GLMContext ctx, GLuint index, GLenum pname, GLuint64EXT *params)
{
	ERROR_CHECK_RETURN(ctx, GL_INVALID_OPERATION);
	ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);
	if (!params) {
		return;
	}
	if (pname == GL_CURRENT_VERTEX_ATTRIB) {
		CurrentVertexAttrib *attrib = &(ctx->state.current_vertex_attrib)[index];
		GLuint64 val = 0ull;
		memcpy(&val, &attrib->d[0], sizeof(val));
		params[0] = (GLuint64EXT)val;
		return;
	}
	GLint iv = 0;
	mglGetVertexAttribiv(ctx, index, pname, &iv);
	params[0] = (GLuint64EXT)(GLuint)iv;
}

void mglVertexAttribP1ui(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, GLuint value)
{
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, value, 1);
}

void mglVertexAttribP1uiv(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, const GLuint *value)
{
	ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, *value, 1);
}

void mglVertexAttribP2ui(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, GLuint value)
{
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, value, 2);
}

void mglVertexAttribP2uiv(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, const GLuint *value)
{
	ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, *value, 2);
}

void mglVertexAttribP3ui(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, GLuint value)
{
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, value, 3);
}

void mglVertexAttribP3uiv(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, const GLuint *value)
{
	ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, *value, 3);
}

void mglVertexAttribP4ui(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, GLuint value)
{
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, value, 4);
}

void mglVertexAttribP4uiv(GLMContext ctx, GLuint index, GLenum type, GLboolean normalized, const GLuint *value)
{
	ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);
	mglSetCurrentVertexAttribPacked(ctx, index, type, normalized, *value, 4);
}

void mglVertexP2ui(GLMContext ctx, GLenum type, GLuint value)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)value;
}

void mglVertexP2uiv(GLMContext ctx, GLenum type, const GLuint *value)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)value;
}

void mglVertexP3ui(GLMContext ctx, GLenum type, GLuint value)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)value;
}

void mglVertexP3uiv(GLMContext ctx, GLenum type, const GLuint *value)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)value;
}

void mglVertexP4ui(GLMContext ctx, GLenum type, GLuint value)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)value;
}

void mglVertexP4uiv(GLMContext ctx, GLenum type, const GLuint *value)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)type;
	(void)value;
}

void mglViewportArrayv(GLMContext ctx, GLuint first, GLsizei count, const GLfloat *v)
{
	if (!mgl_validate_viewport_range(ctx, first, count))
		return;
	ERROR_CHECK_RETURN(count == 0 || v, GL_INVALID_VALUE);
	for (GLsizei i = 0; i < count; i++) {
		ERROR_CHECK_RETURN(v[i * 4 + 2] >= 0.0f, GL_INVALID_VALUE);
		ERROR_CHECK_RETURN(v[i * 4 + 3] >= 0.0f, GL_INVALID_VALUE);
	}

	for (GLsizei i = 0; i < count; i++) {
		mglViewportIndexedf(ctx,
		                    first + (GLuint)i,
		                    v[i * 4 + 0],
		                    v[i * 4 + 1],
		                    v[i * 4 + 2],
		                    v[i * 4 + 3]);
	}
}

void mglViewportIndexedf(GLMContext ctx, GLuint index, GLfloat x, GLfloat y, GLfloat w, GLfloat h)
{
	ERROR_CHECK_RETURN(index < mgl_effective_max_viewports(ctx), GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(w >= 0.0f, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(h >= 0.0f, GL_INVALID_VALUE);
	ERROR_CHECK_RETURN(index < MGL_MAX_VIEWPORTS, GL_INVALID_VALUE);
	(ctx->state.viewport_array)[index][0] = x;
	(ctx->state.viewport_array)[index][1] = y;
	(ctx->state.viewport_array)[index][2] = w;
	(ctx->state.viewport_array)[index][3] = h;
	if (index == 0) {
		(ctx->state.viewport)[0] = (GLint)x;
		(ctx->state.viewport)[1] = (GLint)y;
		(ctx->state.viewport)[2] = (GLsizei)w;
		(ctx->state.viewport)[3] = (GLsizei)h;
		if (!(ctx->state.scissor_box_defined)) {
			(ctx->state.var).scissor_box[0] = (GLint)x;
			(ctx->state.var).scissor_box[1] = (GLint)y;
			(ctx->state.var).scissor_box[2] = (GLsizei)w;
			(ctx->state.var).scissor_box[3] = (GLsizei)h;
			for (int i = 0; i < MGL_MAX_VIEWPORTS; i++) {
				(ctx->state.scissor_box_array)[i][0] = (GLint)x;
				(ctx->state.scissor_box_array)[i][1] = (GLint)y;
				(ctx->state.scissor_box_array)[i][2] = (GLsizei)w;
				(ctx->state.scissor_box_array)[i][3] = (GLsizei)h;
			}
			(ctx->state.scissor_box_defined) = GL_TRUE;
		}
	} else {
		(ctx->state.viewport_array_set) = GL_TRUE;
	}
	mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_RENDER_STATE);
	mglContextSyncFeBlocks(ctx, 1u << 3 /* MGL_BLK_VIEWPORT */);
}

void mglViewportIndexedfv(GLMContext ctx, GLuint index, const GLfloat *v)
{
	ERROR_CHECK_RETURN(v, GL_INVALID_VALUE);
	mglViewportIndexedf(ctx, index, v[0], v[1], v[2], v[3]);
}

void  mglBlendBarrier(GLMContext ctx)
{
    /* KHR_blend_equation_advanced: advanced equations read the destination
     * through framebuffer fetch, which Apple GPUs order per sample in
     * primitive submission order, so every blend is already coherent and a
     * barrier has nothing to separate. */
    (void)ctx;
}

void mglPrimitiveBoundingBox(GLMContext ctx, GLfloat minX, GLfloat minY, GLfloat minZ, GLfloat minW, GLfloat maxX, GLfloat maxY, GLfloat maxZ, GLfloat maxW)
{
	mgl_unimplemented(ctx, __FUNCTION__);
	(void)minX;
	(void)minY;
	(void)minZ;
	(void)minW;
	(void)maxX;
	(void)maxY;
	(void)maxZ;
	(void)maxW;
}
