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
 * draw_buffers.c
 * MGL
 *
 */

#include <mach/mach_vm.h>
#include <mach/mach_init.h>
#include <mach/vm_map.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h> /* calloc / getenv: include what this unit uses, not what
                     * mgl_trace_log.h happens to pull in through objc.h */
#include <string.h>

#include "glm_context.h"
#include "mgl_env_flags.h"
#include "draw_command.h"
#include "mgl.h"
#include "mgl_draw_tess.h"
#include "mgl_safety.h"
#include "mgl_program_reflection.h"
#include "vertex_arrays.h"
#include "mgl_render_api_query.h" /* mglRenderIsEmulatedMSPlaneTarget */
#include "mgl_render_api_draw.h"  /* mglRenderCheckedProduct (AUDIT-059) */
#include "mgl_render_api_binding.h" /* mglResolveProgramForStageFromState */
#include "mgl_shader_abi.h"         /* mglAdvancedBlendEquationIndex */
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_program.h"
#include "mgl_render_api_texture.h"
#include "mgl_render_api_v2.h"
#include "mgl_draw_issue.h"
#include "mgl_render_pass_sync_ops.h"
#include "mgl_renderer_backend.h"
#include "mgl_renderer_attachment.h"
#include "mgl_ports_batch_flush.h"
#include "fe_validate.h"
#include "recorder.h"

static void mglDrawFeErrorSink(void *user, uint32_t gl_error, const char *func)
{
    mglDispatchError((GLMContext)user, func, (GLenum)gl_error);
}

extern void mglInvalidateColorShadowsForDraw(GLMContext ctx);
extern Program *mglResolveProgramForStageFromState(GLMContext ctx, int stage);
#include "mgl_trace_log.h"

static bool mglDrawGsInputModeAccepts(GLenum gsMode, GLenum drawMode)
{
    switch (gsMode) {
        case GL_POINTS:
            return drawMode == GL_POINTS;
        case GL_LINES:
            return drawMode == GL_LINES || drawMode == GL_LINE_STRIP ||
                   drawMode == GL_LINE_LOOP;
        case GL_LINES_ADJACENCY:
            return drawMode == GL_LINES_ADJACENCY ||
                   drawMode == GL_LINE_STRIP_ADJACENCY;
        case GL_TRIANGLES:
            return drawMode == GL_TRIANGLES || drawMode == GL_TRIANGLE_STRIP ||
                   drawMode == GL_TRIANGLE_FAN;
        case GL_TRIANGLES_ADJACENCY:
            return drawMode == GL_TRIANGLES_ADJACENCY ||
                   drawMode == GL_TRIANGLE_STRIP_ADJACENCY;
        default:
            return false;
    }
}

static bool mglV2UsesCullDistance(GLMContext ctx)
{
    Program *vs = mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    return vs != NULL && vs->uses_cull_distance;
}

static bool mglSkipOrRecordConditionalDraw(GLMContext ctx)
{
    if (mglShouldSkipConditionalRender(ctx))
        return true;
    mglRecordActiveSampleQueryDraw(ctx);
    return false;
}

/* Read DRAW_INDIRECT_BUFFER command(s) and accumulate pipeline-stat counters.
 * arrays=true → DrawArraysIndirectCommand; false → DrawElementsIndirectCommand. */
static void mglRecordPipelineStatsFromIndirect(GLMContext ctx, GLenum mode,
                                               const void *indirect,
                                               GLsizei drawcount,
                                               GLsizei stride, bool arrays)
{
    Buffer *buf;
    const uint8_t *base;
    GLsizeiptr commandSize;
    GLsizeiptr commandStride;
    GLsizei i;

    if (!ctx || drawcount <= 0)
        return;
    buf = (ctx->state.buffers[_DRAW_INDIRECT_BUFFER]);
    if (!buf || !buf->data.buffer_data || buf->size <= 0)
        return;
    commandSize = arrays ? (GLsizeiptr)sizeof(DrawArraysIndirectCommand)
                         : (GLsizeiptr)sizeof(DrawElementsIndirectCommand);
    commandStride = stride ? (GLsizeiptr)stride : commandSize;
    base = (const uint8_t *)buf->data.buffer_data + (intptr_t)indirect;
    for (i = 0; i < drawcount; i++) {
        const uint8_t *cmd = base + (GLsizeiptr)i * commandStride;
        GLuint count;
        GLuint instanceCount;
        if (arrays) {
            const DrawArraysIndirectCommand *c =
                (const DrawArraysIndirectCommand *)(const void *)cmd;
            count = c->count;
            instanceCount = c->instanceCount;
        } else {
            const DrawElementsIndirectCommand *c =
                (const DrawElementsIndirectCommand *)(const void *)cmd;
            count = c->count;
            instanceCount = c->instanceCount;
        }
        if (count == 0u || instanceCount == 0u)
            continue;
        mglRecordActivePipelineStatisticsQueryDraw(
            ctx, mode, (GLsizei)count, (GLsizei)instanceCount,
            arrays ? GL_FALSE : GL_TRUE);
    }
}

static GLuint mglTraceDrawProgram(GLMContext ctx)
{
    return ctx ? (ctx->state.program_name) : 0u;
}

static bool mglValidateDrawIndirectCommands(GLMContext ctx,
                                            const char *label,
                                            const void *indirect,
                                            GLsizei drawcount,
                                            GLsizei stride,
                                            GLsizeiptr commandSize)
{
    Buffer *buf = ctx ? (ctx->state.buffers[_DRAW_INDIRECT_BUFFER]) : NULL;
    int non_persistent_mapped =
        (buf && buf->mapped && !(buf->access_flags & GL_MAP_PERSISTENT_BIT)) ? 1 : 0;
    if (!mglFeValidateIndirectBufferRange(ctx ? ctx->fe_state : NULL,
                                          buf != NULL ? 1 : 0,
                                          non_persistent_mapped,
                                          (int64_t)(intptr_t)indirect,
                                          (int32_t)drawcount,
                                          (int32_t)stride,
                                          (int64_t)commandSize,
                                          buf ? (int64_t)buf->size : -1,
                                          mglDrawFeErrorSink, ctx)) {
        mglTraceLogExternal("%s_SKIP reason=fe_validate_indirect offset=%lld drawcount=%d stride=%d program=%u",
                            label ? label : "DRAW_INDIRECT",
                            (long long)(intptr_t)indirect,
                            (int)drawcount,
                            (int)stride,
                            (unsigned)mglTraceDrawProgram(ctx));
        return false;
    }
    return true;
}

static Buffer *mglResolveVertexAttribBufferForDraw(VertexArray *vao, GLuint attrib)
{
    if (!vao || attrib >= MAX_ATTRIBS)
        return NULL;

    VertexAttrib *a = &vao->attrib[attrib];
    if (a->buffer_bindingindex < MGL_MAX_VERTEX_ATTRIB_BINDINGS &&
        vao->bindings[a->buffer_bindingindex].buffer) {
        return vao->bindings[a->buffer_bindingindex].buffer;
    }

    return a->buffer;
}

static bool should_log_throttled(uint64_t *counter, uint64_t burst_limit, uint64_t every_n)
{
    (*counter)++;
    return (*counter <= burst_limit) || ((*counter % every_n) == 0);
}

static bool should_skip_indexed_draw_no_element_buffer(GLMContext ctx, const char *caller)
{
    static uint64_t missing_element_buffer_count = 0;
    VertexArray *vao = mglGetSafeCurrentVAO(ctx, caller);

    if (!vao || vao->element_array.buffer) {
        return false;
    }

    if (should_log_throttled(&missing_element_buffer_count, 8, 1000)) {
        fprintf(stderr,
                "MGL Warning: %s: missing element buffer, skipping indexed draw (occurrence=%llu)\n",
                caller,
                (unsigned long long)missing_element_buffer_count);
    }

    return true;
}

/* Upload DrawElements client-memory indices into a context scratch EBO and
 * bind it to the current VAO.  Call before building MGLDrawCommand so the
 * full 64-bit client pointer is not truncated into indexBufferOffset. */
static bool mglUploadClientElementIndices(GLMContext ctx, GLsizei count,
                                          GLenum type, const void *indices)
{
    VertexArray *vao;
    GLuint elem_size;
    GLsizeiptr bytes;

    if (!ctx || !indices || count <= 0) {
        return false;
    }
    vao = mglGetSafeCurrentVAO(ctx, "mglUploadClientElementIndices");
    if (!vao) {
        return false;
    }
    switch (type) {
        case GL_UNSIGNED_BYTE: elem_size = 1u; break;
        case GL_UNSIGNED_SHORT: elem_size = 2u; break;
        case GL_UNSIGNED_INT: elem_size = 4u; break;
        default: return false;
    }
    bytes = (GLsizeiptr)count * (GLsizeiptr)elem_size;
    if (bytes <= 0) {
        return false;
    }
    if (ctx->client_element_array_buffer == 0u) {
        mglGenBuffers(ctx, 1, &ctx->client_element_array_buffer);
        if (ctx->client_element_array_buffer == 0u) {
            return false;
        }
    }
    mglBindBuffer(ctx, GL_ELEMENT_ARRAY_BUFFER, ctx->client_element_array_buffer);
    if ((ctx->errors.error) != GL_NO_ERROR) {
        return false;
    }
    mglBufferData(ctx, GL_ELEMENT_ARRAY_BUFFER, bytes, indices, GL_STREAM_DRAW);
    if ((ctx->errors.error) != GL_NO_ERROR) {
        return false;
    }
    return vao->element_array.buffer != NULL;
}

/* If no user EBO is bound, treat indices as a client pointer and stage it.
 * Our scratch EBO left bound from a prior client-memory draw must not be
 * treated as a user ELEMENT_ARRAY_BUFFER — otherwise the next client pointer
 * is misread as a byte offset (CTS XFB DrawElements does this repeatedly). */
static bool mglEnsureElementBufferForDraw(GLMContext ctx, GLsizei count,
                                          GLenum type, const void **indices_io)
{
    VertexArray *vao;
    Buffer *ebo;

    if (!ctx || !indices_io) {
        return false;
    }
    vao = mglGetSafeCurrentVAO(ctx, "mglEnsureElementBufferForDraw");
    if (!vao) {
        return false;
    }
    ebo = vao->element_array.buffer;
    if (ebo &&
        (ctx->client_element_array_buffer == 0u ||
         ebo->name != ctx->client_element_array_buffer)) {
        return true; /* user EBO: indices is a buffer offset */
    }
    if (!*indices_io) {
        return false;
    }
    if (!mglUploadClientElementIndices(ctx, count, type, *indices_io)) {
        return false;
    }
    *indices_io = NULL; /* bound scratch EBO; draw uses offset 0 */
    return true;
}

static Buffer *mglCurrentElementBuffer(GLMContext ctx, const char *caller)
{
    VertexArray *vao = mglGetSafeCurrentVAO(ctx, caller);
    return vao ? vao->element_array.buffer : NULL;
}

static GLuint mglCurrentElementBufferName(GLMContext ctx, const char *caller)
{
    Buffer *buf = mglCurrentElementBuffer(ctx, caller);
    return buf ? buf->name : 0u;
}

/* --- GL_QUADS compatibility quirk (MGL_COMPAT_QUADS=1) -------------------
 * GL_QUADS is a compatibility-profile primitive: the GL 3.2+ core profile
 * removes it, and MGL advertises GL_CONTEXT_CORE_PROFILE_BIT (glm_params.c),
 * so a spec-faithful core context must raise GL_INVALID_ENUM.  Applications
 * written against desktop GL still emit it, because a desktop driver handed
 * no profile hint defaults to compatibility — IDKEngine's sky box and its
 * debug box renderer both draw 24 quads.
 *
 * The quirk is OFF by default so CTS and core-profile correctness are
 * untouched.  Enabled, each quad becomes the two triangles (v0,v1,v2) and
 * (v0,v2,v3) through the same scratch-EBO path that glDrawElements client
 * pointers already use; gl_VertexID stays correct because the generated
 * indices carry the source `first` offset and baseVertex is unchanged.
 *
 * Indexed GL_QUADS stays unsupported: expanding it would mean rewriting the
 * application's index stream, which lives in GPU memory by then. */
static int mglCompatQuadsEnabled(void)
{
    return mglEnvFlagIsEnabled(MGL_ENV_COMPAT_QUADS) != 0;
}

bool check_draw_modes(GLenum mode)
{
    switch(mode)
    {
        case GL_POINTS:
        case GL_LINE_STRIP:
        case GL_LINE_LOOP:
        case GL_LINES:
        case GL_LINE_STRIP_ADJACENCY:
        case GL_LINES_ADJACENCY:
        case GL_TRIANGLE_STRIP:
        case GL_TRIANGLE_FAN:
        case GL_TRIANGLES:
        case GL_TRIANGLE_STRIP_ADJACENCY:
        case GL_TRIANGLES_ADJACENCY:
        case GL_PATCHES:
            return true;
    }

    // need to verify against geometry shaders when I get there

    return false;
}

bool check_element_type(GLenum mode)
{
    switch(mode)
    {
        case GL_UNSIGNED_BYTE:
        case GL_UNSIGNED_SHORT:
        case GL_UNSIGNED_INT:
            return true;
    }

    return false;
}

bool processVAO(GLMContext ctx)
{
    VertexArray *vao;

    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    if (vao->dirty_bits & DIRTY_VAO_BUFFER_BASE)
    {
        // map buffer bindings to vertex array
        for(int i=0; i<(ctx->state.max_vertex_attribs); i++)
        {
            if (vao->enabled_attribs & (0x1 << i))
            {
                if (mglResolveVertexAttribBufferForDraw(vao, (GLuint)i) == NULL)
                {
                    // no buffer bound to active attrib...
                    return false;
                }
            }

            // early out
            if ((vao->enabled_attribs >> (i+1)) == 0)
                break;
        }

        // clear buffer base dirty bits as we have mapped buffers to attribs
        vao->dirty_bits &= ~DIRTY_VAO_BUFFER_BASE;
    }

    return true;
}

bool validate_vao(GLMContext ctx, bool uses_elements)
{
    VertexArray *vao;

    if (!ctx)
        return false;

    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES 3.2 §2.10 keeps a default vertex array object alive, so a draw
         * with nothing explicitly bound is legal there; GL 4.6 Core §10.3.1
         * requires one.  (The ES smoke test draws exactly this way.) */
        return ctx->is_es ? true : false;
    }
    /* Context-private attrib default is not a user-bound VAO; draws must
     * fail with INVALID_OPERATION (KHR-GL46.draw_indirect.negative-noVAO-*).
     * ES keeps the default VAO usable instead. */
    if (ctx->core_attrib_default_vao != 0u &&
        vao->name == ctx->core_attrib_default_vao) {
        /* Context-private attrib default: desktop core rejects the draw, ES
         * keeps the default VAO usable. */
        return ctx->is_es ? true : false;
    }

    // no attribs enabled..
    // if ((ctx->state.vao->enabled_attribs) == 0)
    //    return false;

    if (vao->dirty_bits)
    {
        if (!processVAO(ctx)) {
            fprintf(stderr, "MGL Error: validate_vao: processVAO failed\n");
            return false;
        }
    }

    unsigned int enabled_attribs;

    enabled_attribs = vao->enabled_attribs;

    int i=0;
    do
    {
        if (enabled_attribs & 0x1)
        {
            // Mapped buffers cannot be used during draw calls unless
            // mapped persistently (GL_MAP_PERSISTENT_BIT), which GL 4.5
            // explicitly allows for simultaneous mapping and rendering.
            Buffer *attrib_buffer = mglResolveVertexAttribBufferForDraw(vao, (GLuint)i);
            if (!attrib_buffer || (attrib_buffer->mapped &&
                !(attrib_buffer->access_flags & GL_MAP_PERSISTENT_BIT))) {
                fprintf(stderr, "MGL Error: validate_vao: attrib %d buffer mapped (non-persistent)\n", i);
                return false;
            }
        }

        i++;
        enabled_attribs >>= 1;
    } while(enabled_attribs);

    if (uses_elements)
    {
        if (!vao->element_array.buffer) {
            return false;
        }
    }

    return true;
}

/* GL 4.6 §11.2: a program object linking both a tessellation control and a
 * tessellation evaluation shader is required before GL_PATCHES may be used,
 * and a program object carrying a tessellation control shader without a
 * tessellation evaluation shader cannot be used to draw at all.  A
 * GL_PATCHES draw whose bound program or pipeline supplies TCS but no TES
 * therefore generates INVALID_OPERATION (KHR-GL46.tessellation_shader.single.
 * xfb_captures_data_from_correct_stage, negative {VS,TCS,FS} pipeline case). */
static bool program_missing_tes_for_patches(GLMContext ctx, GLenum mode)
{
    MGLFrontendGlState *st = ctx ? &ctx->state : NULL;
    if (!st || mode != GL_PATCHES) return false;

    Program *program = st->program;
    if (program && program->shader_slots[_TESS_CONTROL_SHADER])
        return program->shader_slots[_TESS_EVALUATION_SHADER] == NULL;

    ProgramPipeline *pipeline = st->program_pipeline;
    if (pipeline && pipeline->stage_programs[_TESS_CONTROL_SHADER])
        return pipeline->stage_programs[_TESS_EVALUATION_SHADER] == NULL;

    return false;
}

/* KHR_blend_equation_advanced draw-time rules.  When a non-NONE draw buffer
 * with blending enabled uses an advanced equation, the draw is
 * INVALID_OPERATION if draw buffer 0 selects several color buffers
 * (FRONT_AND_BACK) or any other draw buffer is not NONE, or if the fragment
 * shader lacks the matching blend_support_* qualifier. */
static bool mglAdvancedBlendDrawAllowed(GLMContext ctx)
{
    MGLFrontendGlState *st = ctx ? &ctx->state : NULL;
    if (!st || !ctx->caps.blend)
        return true;
    const GLsizei count = mglMetalDrawBufferCount(ctx);
    int equation = -1;
    for (GLsizei i = 0; i < count && equation < 0; i++) {
        if (ctx->caps.blendi[i] &&
            !mglDrawBufferIsNone((uint32_t)mglMetalDrawBufferAt(ctx, (GLuint)i)))
            equation = mglAdvancedBlendEquationIndex(st->var.blend_equation_rgb[i]);
    }
    if (equation < 0)
        return true;
    if (count > 0 &&
        mglDrawBufferIsFrontAndBack((uint32_t)mglMetalDrawBufferAt(ctx, 0u)))
        return false;
    for (GLsizei i = 1; i < count; i++) {
        if (!mglDrawBufferIsNone((uint32_t)mglMetalDrawBufferAt(ctx, (GLuint)i)))
            return false;
    }
    Program *fs = mglResolveProgramForStageFromState(ctx, _FRAGMENT_SHADER);
    return fs && (fs->fragment_blend_support & (1u << equation)) != 0u;
}

bool validate_program(GLMContext ctx, GLenum mode)
{
    MGLFrontendGlState *st = ctx ? &ctx->state : NULL;
    Program *program = st ? st->program : NULL;

    if (program) {
        /* st->program_name is the known name for the state's program pointer
         * (kept in sync by mglUseProgram); name==0 with a non-NULL pointer is
         * an inconsistent state — fail closed, no probe (decision D6). */
        if (st->program_name == 0u ||
            !mglProgramPointerUsableForName(ctx, program, st->program_name)) {
            fprintf(stderr, "MGL WARNING: validate_program dropping invalid cached program pointer %p\n",
                    (void *)program);
            st->program = NULL;
            st->program_name = 0;
            program = NULL;
        }
    }

    /* GL 4.6 §7.4: missing pipeline stages are undefined, no error.
     * A program linked with extra stages that are not all bound to that
     * same program is INVALID_OPERATION on a vertex-transferring command. */
    if (!program && st && !st->program_name) {
        ProgramPipeline *pipeline = st->program_pipeline;
        if (pipeline &&
            mglProgramPipelineHasOrphanedLinkedStages(
                pipeline->stage_programs)) {
            return false;
        }
    }

    if (!mglAdvancedBlendDrawAllowed(ctx)) {
        return false;
    }

    if (program_missing_tes_for_patches(ctx, mode)) {
        fprintf(stderr,
                "MGL WARNING: draw rejected: GL_PATCHES draw has a tessellation "
                "control shader but no tessellation evaluation shader\n");
        return false;
    }

    if (program) {
        if (program->shader_slots[_GEOMETRY_SHADER]) {
            static uint64_t s_geometryShaderProgramNoticeCount = 0;
            uint64_t hit = ++s_geometryShaderProgramNoticeCount;
            if (hit <= 16ull || (hit % 512ull) == 0ull) {
                fprintf(stderr,
                        "MGL WARNING: validate_program allowing geometry shader program=%u hit=%llu\n",
                        program->name,
                        (unsigned long long)hit);
            }
        }
    }

    // Allow NULL program (MGLRenderer handles it by using cached pipeline or program pipeline)
    return true;
}



static bool mglResolveVertexAttribForCPUFeedback(VertexArray *vao,
                                                 GLuint attribIndex,
                                                 Buffer **bufferOut,
                                                 GLintptr *bindingOffsetOut,
                                                 GLuint *strideOut,
                                                 GLuint *divisorOut,
                                                 GLintptr *relativeOffsetOut)
{
    if (!vao || attribIndex >= MAX_ATTRIBS) {
        return false;
    }

    VertexAttrib *attrib = &vao->attrib[attribIndex];
    Buffer *buffer = attrib->buffer;
    GLintptr bindingOffset = attrib->binding_offset;
    GLuint stride = attrib->stride;
    GLuint divisor = attrib->divisor;

    if (attrib->buffer_bindingindex < MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
        BufferBinding *binding = &vao->bindings[attrib->buffer_bindingindex];
        if (binding->buffer) {
            buffer = binding->buffer;
            bindingOffset = binding->offset;
            stride = binding->stride > 0 ? binding->stride : attrib->stride;
            divisor = binding->divisor;
        }
    }

    if (!buffer || !buffer->data.buffer_data || buffer->size <= 0) {
        return false;
    }

    if (bufferOut) *bufferOut = buffer;
    if (bindingOffsetOut) *bindingOffsetOut = bindingOffset;
    if (strideOut) *strideOut = stride;
    if (divisorOut) *divisorOut = divisor;
    if (relativeOffsetOut) *relativeOffsetOut = attrib->relativeoffset;
    return true;
}

static size_t mglCPUAttribComponentSize(GLenum type)
{
    switch (type) {
        case GL_BYTE:
        case GL_UNSIGNED_BYTE:
            return 1;
        case GL_SHORT:
        case GL_UNSIGNED_SHORT:
        case GL_HALF_FLOAT:
            return 2;
        case GL_INT:
        case GL_UNSIGNED_INT:
        case GL_FLOAT:
        case GL_FIXED:
            return 4;
        case GL_DOUBLE:
            return 8;
        default:
            return 0;
    }
}

static float mglCPUAttribReadComponent(const void *src, GLenum type, GLboolean normalized)
{
    switch (type) {
        case GL_BYTE: {
            int v = *(const GLbyte *)src;
            return normalized ? fmaxf((float)v / 127.0f, -1.0f) : (float)v;
        }
        case GL_UNSIGNED_BYTE: {
            unsigned int v = *(const GLubyte *)src;
            return normalized ? (float)v / 255.0f : (float)v;
        }
        case GL_SHORT: {
            int v = *(const GLshort *)src;
            return normalized ? fmaxf((float)v / 32767.0f, -1.0f) : (float)v;
        }
        case GL_UNSIGNED_SHORT: {
            unsigned int v = *(const GLushort *)src;
            return normalized ? (float)v / 65535.0f : (float)v;
        }
        case GL_INT: {
            GLint v = *(const GLint *)src;
            return normalized ? fmaxf((float)v / 2147483647.0f, -1.0f) : (float)v;
        }
        case GL_UNSIGNED_INT: {
            GLuint v = *(const GLuint *)src;
            return normalized ? (float)((double)v / 4294967295.0) : (float)v;
        }
        case GL_FLOAT:
            return *(const GLfloat *)src;
        case GL_DOUBLE:
            return (float)*(const GLdouble *)src;
        case GL_FIXED: {
            GLint v = *(const GLint *)src;
            return (float)v / 65536.0f;
        }
        default:
            return 0.0f;
    }
}

static void mglCPUFeedbackReadAttrib(GLMContext ctx,
                                     VertexArray *vao,
                                     GLuint attribIndex,
                                     GLint first,
                                     GLuint vertexInDraw,
                                     GLuint instance,
                                     GLuint baseInstance,
                                     float out[4])
{
    out[0] = 0.0f;
    out[1] = 0.0f;
    out[2] = 0.0f;
    out[3] = 1.0f;

    if (!vao || attribIndex >= MAX_ATTRIBS) {
        return;
    }

    VertexAttrib *attrib = &vao->attrib[attribIndex];
    if (((vao->enabled_attribs >> attribIndex) & 1u) == 0u) {
        CurrentVertexAttrib *current = &(ctx->state.current_vertex_attrib)[attribIndex];
        out[0] = current->f[0];
        out[1] = current->f[1];
        out[2] = current->f[2];
        out[3] = current->f[3];
        return;
    }

    Buffer *buffer = NULL;
    GLintptr bindingOffset = 0;
    GLintptr relativeOffset = 0;
    GLuint stride = 0;
    GLuint divisor = 0;
    if (!mglResolveVertexAttribForCPUFeedback(vao,
                                              attribIndex,
                                              &buffer,
                                              &bindingOffset,
                                              &stride,
                                              &divisor,
                                              &relativeOffset)) {
        return;
    }

    size_t compSize = mglCPUAttribComponentSize(attrib->type);
    if (compSize == 0 || attrib->size == 0 || attrib->size > 4) {
        return;
    }
    if (stride == 0) {
        stride = (GLuint)(compSize * attrib->size);
    }

    GLuint element = (GLuint)(first + (GLint)vertexInDraw);
    if (divisor > 0) {
        element = (instance + baseInstance) / divisor;
    }

    GLintptr byteOffset = bindingOffset + relativeOffset + (GLintptr)((uint64_t)element * stride);
    size_t readBytes = compSize * attrib->size;
    if (byteOffset < 0 ||
        (uint64_t)byteOffset + readBytes > (uint64_t)buffer->size) {
        return;
    }

    const uint8_t *src = (const uint8_t *)(uintptr_t)buffer->data.buffer_data + byteOffset;
    for (GLuint c = 0; c < attrib->size; c++) {
        out[c] = mglCPUAttribReadComponent(src + c * compSize,
                                           attrib->type,
                                           attrib->normalized ? GL_TRUE : GL_FALSE);
    }
}

static MGLShaderResource *mglCPUFeedbackFindVertexOutput(Program *program, const char *name)
{
    if (!program || !name) {
        return NULL;
    }

    MGLShaderResourceList *outputs =
        &program->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES];
    for (GLuint i = 0; outputs->list && i < outputs->count; i++) {
        MGLShaderResource *output = &outputs->list[i];
        if (output->name && strcmp(output->name, name) == 0) {
            return output;
        }
    }
    return NULL;
}

static MGLShaderResource *mglCPUFeedbackFindVertexInputByName(Program *program, const char *name)
{
    if (!program || !name) {
        return NULL;
    }

    MGLShaderResourceList *inputs =
        &program->shader_resources_list[_VERTEX_SHADER][_STAGE_INPUT_RES];
    for (GLuint i = 0; inputs->list && i < inputs->count; i++) {
        if (inputs->list[i].name && strcmp(inputs->list[i].name, name) == 0) {
            return &inputs->list[i];
        }
    }
    return NULL;
}

/* (deleted mglCPUFeedbackReadPositionBlock — test-specific: hardcoded UBO
 * names "index" / "PositionBlock". Removed as part of the CTS-cheat cleanup.) */

static GLuint mglCPUFeedbackGLTypeComponents(GLenum type)
{
    switch (type) {
        case GL_FLOAT_VEC2:
        case GL_INT_VEC2:
        case GL_UNSIGNED_INT_VEC2:
        case GL_DOUBLE_VEC2:
            return 2;
        case GL_FLOAT_VEC3:
        case GL_INT_VEC3:
        case GL_UNSIGNED_INT_VEC3:
        case GL_DOUBLE_VEC3:
            return 3;
        case GL_FLOAT_VEC4:
        case GL_INT_VEC4:
        case GL_UNSIGNED_INT_VEC4:
        case GL_DOUBLE_VEC4:
            return 4;
        default:
            return 1;
    }
}

static size_t mglCPUFeedbackGLTypeComponentBytes(GLenum type)
{
    switch (type) {
        case GL_DOUBLE:
        case GL_DOUBLE_VEC2:
        case GL_DOUBLE_VEC3:
        case GL_DOUBLE_VEC4:
            return sizeof(GLdouble);
        default:
            return sizeof(GLint);
    }
}

static void mglCPUFeedbackWriteValues(uint8_t *dst, GLenum type, GLuint components, const float values[4])
{
    switch (type) {
        case GL_INT:
        case GL_INT_VEC2:
        case GL_INT_VEC3:
        case GL_INT_VEC4:
            for (GLuint c = 0; c < components; c++) {
                ((GLint *)(void *)dst)[c] = (GLint)lrintf(values[c]);
            }
            break;
        case GL_UNSIGNED_INT:
        case GL_UNSIGNED_INT_VEC2:
        case GL_UNSIGNED_INT_VEC3:
        case GL_UNSIGNED_INT_VEC4:
            for (GLuint c = 0; c < components; c++) {
                ((GLuint *)(void *)dst)[c] = (GLuint)llrintf(values[c]);
            }
            break;
        case GL_DOUBLE:
        case GL_DOUBLE_VEC2:
        case GL_DOUBLE_VEC3:
        case GL_DOUBLE_VEC4:
            for (GLuint c = 0; c < components; c++) {
                ((GLdouble *)(void *)dst)[c] = (GLdouble)values[c];
            }
            break;
        default:
            for (GLuint c = 0; c < components; c++) {
                ((GLfloat *)(void *)dst)[c] = values[c];
            }
            break;
    }
}

extern void mglRecordActivePrimitiveQueryDraw(GLMContext ctx, GLuint64 generated, GLuint64 written);
extern void mglRecordActiveGeometryShaderQueryDraw(GLMContext ctx,
                                                    GLuint64 invocations,
                                                    GLuint64 primitives);
extern void mglRecordActivePrimitiveQueryDrawIndexed(GLMContext ctx,
                                                     GLuint index,
                                                     GLuint64 generated,
                                                     GLuint64 written);
extern void mglRecordActivePrimitivesGeneratedVsOnly(GLMContext ctx, GLenum mode,
                                                     GLsizei count,
                                                     GLsizei instanceCount);

static bool mglCPUReadIndexValue(const uint8_t *src, GLenum type, GLuint index, GLuint *value)
{
    if (!src || !value) {
        return false;
    }
    switch (type) {
        case GL_UNSIGNED_BYTE:
            *value = src[index];
            return true;
        case GL_UNSIGNED_SHORT:
            *value = ((const GLushort *)(const void *)src)[index];
            return true;
        case GL_UNSIGNED_INT:
            *value = ((const GLuint *)(const void *)src)[index];
            return true;
        default:
            return false;
    }
}

/* (deleted mglCPUFeedbackEvaluateCTSGeometryVarying,                *
 *          mglCPUFeedbackInputVerticesPerPrimitive,                   *
 *          mglCPUFeedbackOutputVerticesPerInputPrimitive — all were   *
 *          test-specific: substring-matched GS source and hardcoded   *
 *          varying names / magic values like 256.0f / 1024.0f.        *
 *          Removed as part of the CTS-cheat cleanup. A general VS-    *
 *          passthrough path replaces them; GS XFB is honestly not      *
 *          supported on Metal (no geometry-shader stage).)            */

/* Forward declarations — definitions live further down in this file. */
static bool mglCPUFeedbackResolveXFBSlot(GLMContext ctx,
                                         GLuint varying,
                                         Buffer **bufferOut,
                                         GLintptr *offsetOut,
                                         GLsizeiptr *sizeOut);
static GLuint64 mglCPUFeedbackPrimitiveCount(GLenum mode, GLuint64 vertices);
static bool mglCPUFeedbackIsPassthroughProgram(Program *program);

/* (deleted mglCPUFeedbackEvaluateSimpleVarying and                 *
 *  mglCPUFeedbackCanEvaluateProgram — test-specific substring/name *
 *  gates. Replaced by mglCPUFeedbackIsPassthroughProgram above.)   */

static GLuint64 mglCPUFeedbackPrimitiveCount(GLenum mode, GLuint64 vertices)
{
    switch (mode) {
        case GL_POINTS: return vertices;
        case GL_LINES: return vertices / 2u;
        case GL_LINE_STRIP: return vertices > 1u ? vertices - 1u : 0u;
        case GL_LINE_LOOP: return vertices > 1u ? vertices : 0u;
        case GL_TRIANGLES: return vertices / 3u;
        case GL_TRIANGLE_STRIP:
        case GL_TRIANGLE_FAN: return vertices > 2u ? vertices - 2u : 0u;
        default: return vertices;
    }
}

static bool mglCPUFeedbackResolveXFBSlot(GLMContext ctx,
                                         GLuint varying,
                                         Buffer **bufferOut,
                                         GLintptr *offsetOut,
                                         GLsizeiptr *sizeOut)
{
    GLuint slotIndex = 0;
    if ((ctx->state.program) &&
        (ctx->state.program)->transform_feedback_buffer_mode == GL_SEPARATE_ATTRIBS) {
        slotIndex = varying;
    }
    if (slotIndex >= MAX_BINDABLE_BUFFERS) {
        return false;
    }
    BufferBaseTarget *slot = &(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER].buffers[slotIndex];
    Buffer *buffer = slot->buf;
    if (!buffer || !buffer->data.buffer_data || buffer->size <= 0) {
        return false;
    }
    GLintptr offset = slot->offset;
    GLsizeiptr size = slot->size;
    if (offset < 0 || offset > buffer->size) {
        return false;
    }
    if (size <= 0 || size > buffer->size - offset) {
        size = buffer->size - offset;
    }
    if (size <= 0) {
        return false;
    }
    if (bufferOut) *bufferOut = buffer;
    if (offsetOut) *offsetOut = offset;
    if (sizeOut) *sizeOut = size;
    return true;
}

/* Determine whether a program's transform-feedback varyings can be captured
 * by the CPU passthrough path.
 *
 * A program is passthrough-capturable when EVERY captured varying is provably
 * a 1:1 copy of a vertex-shader INPUT attribute: the VS must declare an output
 * with the same name (or base name, for "foo[0]") at some location L and type
 * T, AND must declare a stage INPUT at the same location L with the same type
 * T. Under that assumption the captured value equals the input attribute value
 * for that vertex, which the CPU can read directly from the VAO without
 * interpreting the shader body.
 *
 * Limitations (honest, not cheated):
 *  - Only vertex-shader programs. Geometry/tessellation XFB is not capturable
 *    on the CPU (Metal has no geometry stage; tess-factor evaluation isn't
 *    reproducible on the CPU). The TES GPU path in MGLRenderer.m handles TES
 *    XFB independently. GS XFB is simply unsupported.
 *  - A VS that transforms an input but keeps the location would satisfy this
 *    check yet capture the wrong value; we accept that risk rather than parse
 *    GLSL. Non-passthrough XFB requires the GPU capture path (follow-up).
 */
static bool mglCPUFeedbackIsPassthroughProgram(Program *program)
{
    if (!program ||
        program->transform_feedback_varying_count <= 0 ||
        program->transform_feedback_varying_count >
            (GLsizei)MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS) {
        return false;
    }

    /* Reject any program with a pre-fragment stage other than the vertex
     * shader (GS / TCS / TES). Those need a real geometry/tessellation
     * path, which the CPU cannot provide. */
    if (program->attached_shader_mask &
        (GEOMETRY_SHADER_MASK_BIT |
         TESS_CONTROL_SHADER_MASK_BIT |
         TESS_EVALUATION_SHADER_MASK_BIT)) {
        return false;
    }

    for (GLsizei i = 0; i < program->transform_feedback_varying_count; i++) {
        const char *name = program->transform_feedback_varying_names[i];
        if (!name || name[0] == '\0') {
            return false;
        }

        /* Strip "[N]" subscript -> base name (mirrors
         * mglValidateTransformFeedbackVaryings in program.c). */
        char base_name[96];
        strncpy(base_name, name, sizeof(base_name) - 1);
        base_name[sizeof(base_name) - 1] = '\0';
        char *bracket = strchr(base_name, '[');
        if (bracket) {
            *bracket = '\0';
        }

        MGLShaderResource *output = mglCPUFeedbackFindVertexOutput(program, base_name);
        if (!output) {
            return false;
        }

        /* True passthrough only: an input with the same name as the captured
         * output.  Matching by location is wrong — VS in/out location spaces
         * are independent, so out "result" @0 must not bind to in "a_0" @0. */
        MGLShaderResource *input =
            mglCPUFeedbackFindVertexInputByName(program, base_name);
        if (!input || input->gl_type != output->gl_type) {
            return false;
        }
    }

    return true;
}

/* Resolve the XFB slot for a given varying index and record it in the
 * touched-buffer list (used to flush + dirty-track after the capture loop). */
static bool mglCPUFeedbackNoteXFBSlot(GLMContext ctx,
                                      GLuint varying,
                                      Buffer *touchedBuffers[],
                                      GLintptr touchedOffsets[],
                                      GLsizeiptr touchedSizes[],
                                      GLuint *touchedCountInOut,
                                      Buffer **xfbOut,
                                      GLintptr *offsetOut,
                                      GLsizeiptr *sizeOut)
{
    Buffer *xfb = NULL;
    GLintptr offset = 0;
    GLsizeiptr size = 0;
    if (!mglCPUFeedbackResolveXFBSlot(ctx, varying, &xfb, &offset, &size)) {
        return false;
    }
    GLuint touchedCount = *touchedCountInOut;
    bool alreadyTouched = false;
    for (GLuint t = 0; t < touchedCount; t++) {
        if (touchedBuffers[t] == xfb) {
            alreadyTouched = true;
            break;
        }
    }
    if (!alreadyTouched && touchedCount < MAX_ATTRIBS) {
        touchedBuffers[touchedCount] = xfb;
        touchedOffsets[touchedCount] = offset;
        touchedSizes[touchedCount] = size;
        *touchedCountInOut = touchedCount + 1;
    }
    *xfbOut = xfb;
    *offsetOut = offset;
    *sizeOut = size;
    return true;
}

/* Flush captured XFB buffers back to the Metal buffer and update dirty
 * tracking + query counters. Shared by the arrays and elements paths. */
static void mglCPUFeedbackFlushAndCount(GLMContext ctx,
                                        Buffer *touchedBuffers[],
                                        GLintptr touchedOffsets[],
                                        GLsizeiptr touchedSizes[],
                                        GLuint touchedCount,
                                        GLuint64 totalVertices,
                                        GLuint64 capturedVertices)
{
    for (GLuint t = 0; t < touchedCount; t++) {
        Buffer *xfb = touchedBuffers[t];
        GLintptr dstOffset = touchedOffsets[t];
        GLsizeiptr writeSize = touchedSizes[t];
        if (!xfb) {
            continue;
        }
        mglRendererBufferSubData(ctx,
                                 xfb,
                                 (size_t)dstOffset,
                                 (size_t)writeSize,
                                 (uint8_t *)(uintptr_t)xfb->data.buffer_data + dstOffset);
        xfb->cpu_shadow_pending = GL_TRUE;
        xfb->data.dirty_bits |= DIRTY_BUFFER_DATA;
        xfb->ever_written = GL_TRUE;
        xfb->has_initialized_data = GL_TRUE;
        if (xfb->written_min < 0 || dstOffset < xfb->written_min) {
            xfb->written_min = dstOffset;
        }
        GLintptr writeEnd = dstOffset + writeSize;
        if (xfb->written_max < 0 || writeEnd > xfb->written_max) {
            xfb->written_max = writeEnd;
        }
        xfb->last_init_source = kInitMapWrite;
        xfb->last_write_offset = dstOffset;
        xfb->last_write_size = writeSize;
        xfb->last_write_src_ptr = NULL;
        xfb->last_write_src_hash = 0;
    }

    GLuint64 generated = mglCPUFeedbackPrimitiveCount(
        (ctx->state.transform_feedback)->primitive_mode, totalVertices);
    GLuint64 written = mglCPUFeedbackPrimitiveCount(
        (ctx->state.transform_feedback)->primitive_mode, capturedVertices);
    (ctx->state.transform_feedback)->primitives_generated = generated;
    (ctx->state.transform_feedback)->primitives_written = written;
    mglRecordActivePrimitiveQueryDraw(ctx, generated, written);
}

/* Compute the per-varying layout (type, components, byte offset within an
 * interleaved vertex) for a passthrough program. Returns false if any varying
 * cannot be laid out (unknown type). */
static bool mglCPUFeedbackLayoutVaryings(Program *program,
                                         GLenum varyingTypes[MAX_ATTRIBS],
                                         GLuint varyingComponents[MAX_ATTRIBS],
                                         size_t varyingOffsets[MAX_ATTRIBS],
                                         size_t *vertexBytesOut)
{
    GLsizei varyingCount = program->transform_feedback_varying_count;
    size_t vertexBytes = 0;
    for (GLsizei varying = 0; varying < varyingCount; varying++) {
        const char *name = program->transform_feedback_varying_names[varying];
        char base_name[96];
        strncpy(base_name, name ? name : "", sizeof(base_name) - 1);
        base_name[sizeof(base_name) - 1] = '\0';
        char *bracket = strchr(base_name, '[');
        if (bracket) {
            *bracket = '\0';
        }

        MGLShaderResource *output = mglCPUFeedbackFindVertexOutput(program, base_name);
        GLenum type = output ? output->gl_type : GL_FLOAT_VEC4;
        GLuint components = mglCPUFeedbackGLTypeComponents(type);

        /* TODO(xfb-layout): this naive packed layout matches the TES GPU path
         * (program.c mglFixMSLTesAsComputeKernel Step 6). It does NOT apply
         * GL's std140 vec3->vec4 padding, matrix strides, or double alignment.
         * Programs using those will lay out incorrectly; the honest outcome
         * is a wrong-data failure rather than a silent cheat. */
        varyingOffsets[varying] = vertexBytes;
        varyingTypes[varying] = type;
        varyingComponents[varying] = components;
        vertexBytes += (size_t)components * mglCPUFeedbackGLTypeComponentBytes(type);
    }
    *vertexBytesOut = vertexBytes;
    return true;
}

/* Resolve + bounds-clamp the XFB slot capacity for every varying, returning
 * the minimum vertex capacity across all slots (the number of vertices that
 * actually fit). */
static bool mglCPUFeedbackClampCapacity(GLMContext ctx,
                                        Program *program,
                                        const GLenum varyingTypes[MAX_ATTRIBS],
                                        const GLuint varyingComponents[MAX_ATTRIBS],
                                        size_t vertexBytes,
                                        GLuint64 totalVertices,
                                        GLuint64 *capturedVerticesOut)
{
    GLsizei varyingCount = program->transform_feedback_varying_count;
    GLuint64 capturedVertices = totalVertices;
    for (GLsizei varying = 0; varying < varyingCount; varying++) {
        Buffer *xfb = NULL;
        GLintptr dstOffset = 0;
        GLsizeiptr dstSize = 0;
        if (!mglCPUFeedbackResolveXFBSlot(ctx, (GLuint)varying, &xfb, &dstOffset, &dstSize)) {
            return false;
        }
        size_t bytesPerVertex =
            program->transform_feedback_buffer_mode == GL_INTERLEAVED_ATTRIBS
                ? vertexBytes
                : (size_t)varyingComponents[varying] *
                      mglCPUFeedbackGLTypeComponentBytes(varyingTypes[varying]);
        if (bytesPerVertex == 0) {
            return false;
        }
        uint64_t slotVertices = (uint64_t)dstSize / (uint64_t)bytesPerVertex;
        if (slotVertices < capturedVertices) {
            capturedVertices = slotVertices;
        }
        if (program->transform_feedback_buffer_mode == GL_INTERLEAVED_ATTRIBS) {
            break;
        }
    }
    *capturedVerticesOut = capturedVertices;
    return true;
}

/* Capture one output vertex's varyings into the resolved XFB buffers. */
static void mglCPUFeedbackCaptureVertex(GLMContext ctx,
                                        Program *program,
                                        VertexArray *vao,
                                        GLuint linearVertex,
                                        GLuint attribVertex,
                                        GLuint instance,
                                        GLuint baseInstance,
                                        GLint first,
                                        const GLenum varyingTypes[MAX_ATTRIBS],
                                        const GLuint varyingComponents[MAX_ATTRIBS],
                                        const size_t varyingOffsets[MAX_ATTRIBS],
                                        size_t vertexBytes)
{
    GLsizei varyingCount = program->transform_feedback_varying_count;
    for (GLsizei varying = 0; varying < varyingCount; varying++) {
        const char *name = program->transform_feedback_varying_names[varying];
        char base_name[96];
        strncpy(base_name, name ? name : "", sizeof(base_name) - 1);
        base_name[sizeof(base_name) - 1] = '\0';
        char *bracket = strchr(base_name, '[');
        if (bracket) {
            *bracket = '\0';
        }

        MGLShaderResource *output = mglCPUFeedbackFindVertexOutput(program, base_name);
        MGLShaderResource *input =
            output ? mglCPUFeedbackFindVertexInputByName(program, base_name) : NULL;
        if (!input) {
            continue;
        }

        float values[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        mglCPUFeedbackReadAttrib(ctx,
                                 vao,
                                 input->location,
                                 first,
                                 attribVertex,
                                 instance,
                                 baseInstance,
                                 values);

        GLenum writeType = varyingTypes[varying];
        GLuint writeComponents = varyingComponents[varying];

        Buffer *xfb = NULL;
        GLintptr dstOffset = 0;
        GLsizeiptr dstSize = 0;
        if (!mglCPUFeedbackResolveXFBSlot(ctx, (GLuint)varying, &xfb, &dstOffset, &dstSize)) {
            continue;
        }

        size_t dstOffsetBytes;
        uint64_t span = 0;
        if (program->transform_feedback_buffer_mode == GL_INTERLEAVED_ATTRIBS) {
            /* AUDIT-059: linearVertex * vertexBytes must not wrap. */
            if (mglRenderCheckedProduct((uint64_t)linearVertex, (uint64_t)vertexBytes,
                                        &span) != 0 ||
                span > UINT64_MAX - (uint64_t)dstOffset ||
                span + (uint64_t)dstOffset > UINT64_MAX - (uint64_t)varyingOffsets[varying]) {
                continue;
            }
            dstOffsetBytes = (size_t)dstOffset + (size_t)span + varyingOffsets[varying];
        } else {
            size_t bytesPerVertex =
                (size_t)writeComponents * mglCPUFeedbackGLTypeComponentBytes(writeType);
            if (mglRenderCheckedProduct((uint64_t)linearVertex, (uint64_t)bytesPerVertex,
                                        &span) != 0 ||
                span > UINT64_MAX - (uint64_t)dstOffset) {
                continue;
            }
            dstOffsetBytes = (size_t)dstOffset + (size_t)span;
        }
        {
            size_t writeBytes =
                (size_t)writeComponents * mglCPUFeedbackGLTypeComponentBytes(writeType);
            if (writeBytes > SIZE_MAX - dstOffsetBytes ||
                dstOffsetBytes + writeBytes > (size_t)dstOffset + (size_t)dstSize) {
                continue;
            }
        }
        mglCPUFeedbackWriteValues(
            (uint8_t *)(uintptr_t)xfb->data.buffer_data + dstOffsetBytes,
            writeType,
            writeComponents,
            values);
    }
}

/* Common gate for both arrays and elements CPU capture paths. */
/* F27/P41: every rejection in this gate used to be a bare `return false`, so
 * "the CPU capture was skipped" and "the capture ran but produced zeros" were
 * indistinguishable from outside -- the caller only ever saw a zeroed XFB
 * buffer.  Counting by reason makes the family triageable in one run instead
 * of by elimination.  Rate-limited so it is useful without flooding. */
static const char *const kMglXfbGateReasons[] = {
    "transform feedback not active",
    "pipeline carries GS/TCS/TES",
    "no program / varying count / buffer mode / not passthrough",
    "draw primitive mode != XFB primitive mode",
    "no vertex array object",
};
static uint64_t s_mglXfbGateRejects[5];

static void mglCPUFeedbackGateReject(unsigned reason)
{
    uint64_t n;
    if (reason >= (unsigned)(sizeof(s_mglXfbGateRejects) / sizeof(s_mglXfbGateRejects[0]))) {
        reason = 2u;
    }
    n = ++s_mglXfbGateRejects[reason];
    /* Log the first few rejections per reason only: vanilla workloads reject
     * every frame, and the periodic every-512 pulse spammed megabytes of
     * stderr per session.  The counters stay queryable for diagnostics. */
    if (n <= 4u) {
        fprintf(stderr, "MGL XFB GATE: capture skipped (%s) count=%llu\n",
                kMglXfbGateReasons[reason], (unsigned long long)n);
    }
}

static bool mglCPUFeedbackCaptureGate(GLMContext ctx,
                                      GLenum mode,
                                      Program **programOut,
                                      VertexArray **vaoOut)
{
    if (!ctx ||
        !(ctx->state.transform_feedback) ||
        !(ctx->state.transform_feedback)->active ||
        (ctx->state.transform_feedback)->paused) {
        mglCPUFeedbackGateReject(0u);
        return false;
    }

    /* A bound program pipeline supersedes the program object binding, so
     * resolve the vertex-stage program from the pipeline when one is active
     * (GL spec §2.11.1: useProgram(0) + bindProgramPipeline keeps draws
     * valid).  A pipeline carrying GS/tessellation stages needs those
     * stages executed on the GPU path, so CPU passthrough capture must not
     * swallow such draws. */
    Program *program = NULL;
    if ((ctx->state.program_pipeline)) {
        ProgramPipeline *pipeline = (ctx->state.program_pipeline);
        if (pipeline->stage_programs[_GEOMETRY_SHADER] ||
            pipeline->stage_programs[_TESS_CONTROL_SHADER] ||
            pipeline->stage_programs[_TESS_EVALUATION_SHADER]) {
            mglCPUFeedbackGateReject(1u);
            return false;
        }
        program = pipeline->stage_programs[_VERTEX_SHADER];
    } else {
        program = (ctx->state.program);
    }
    if (!program ||
        program->transform_feedback_varying_count <= 0 ||
        (program->transform_feedback_buffer_mode != GL_INTERLEAVED_ATTRIBS &&
         program->transform_feedback_buffer_mode != GL_SEPARATE_ATTRIBS) ||
        !mglCPUFeedbackIsPassthroughProgram(program)) {
        mglCPUFeedbackGateReject(2u);
        return false;
    }
    /* GL spec: for a program without a geometry shader, the draw primitive
     * mode must match the transform-feedback primitive mode. */
    if (!program->shader_slots[_GEOMETRY_SHADER] &&
        mode != (ctx->state.transform_feedback)->primitive_mode) {
        mglCPUFeedbackGateReject(3u);
        return false;
    }

    VertexArray *vao = (ctx->state.vao);
    if (!vao) {
        /* Core profile: no VAO bound ⇒ fail the XFB capture gate
         * (draw path already rejects via validate_vao). */
        mglCPUFeedbackGateReject(4u);
        return false;
    }

    *programOut = program;
    *vaoOut = vao;
    return true;
}

bool mglTryCPUTransformFeedbackCapture(GLMContext ctx,
                                       GLenum mode,
                                       GLint first,
                                       GLsizei count,
                                       GLsizei instancecount,
                                       GLuint baseInstance)
{
    Program *program = NULL;
    VertexArray *vao = NULL;
    if (!mglCPUFeedbackCaptureGate(ctx, mode, &program, &vao)) {
        return false;
    }
    if (count <= 0) {
        /* Nothing to capture, but XFB is active: record zero primitives. */
        (ctx->state.transform_feedback)->primitives_generated = 0;
        (ctx->state.transform_feedback)->primitives_written = 0;
        mglRecordActivePrimitiveQueryDraw(ctx, 0, 0);
        return true;
    }
    if (instancecount <= 0) {
        instancecount = 1;
    }

    GLenum varyingTypes[MAX_ATTRIBS] = {0};
    GLuint varyingComponents[MAX_ATTRIBS] = {0};
    size_t varyingOffsets[MAX_ATTRIBS] = {0};
    size_t vertexBytes = 0;
    if (!mglCPUFeedbackLayoutVaryings(program, varyingTypes, varyingComponents,
                                      varyingOffsets, &vertexBytes)) {
        return false;
    }

    /* VS-only passthrough: one output vertex per input vertex. */
    uint64_t totalVertices = (uint64_t)count * (uint64_t)instancecount;
    uint64_t capturedVertices = 0;
    if (!mglCPUFeedbackClampCapacity(ctx, program, varyingTypes, varyingComponents,
                                     vertexBytes, totalVertices, &capturedVertices)) {
        return false;
    }

    Buffer *touchedBuffers[MAX_ATTRIBS] = {0};
    GLintptr touchedOffsets[MAX_ATTRIBS] = {0};
    GLsizeiptr touchedSizes[MAX_ATTRIBS] = {0};
    GLuint touchedCount = 0;
    /* Pre-resolve every slot once so the per-vertex loop only does lookups,
     * and so the flush tail knows the full dirty range. */
    for (GLsizei varying = 0; varying < program->transform_feedback_varying_count; varying++) {
        Buffer *xfb = NULL;
        GLintptr offset = 0;
        GLsizeiptr size = 0;
        if (!mglCPUFeedbackNoteXFBSlot(ctx, (GLuint)varying, touchedBuffers,
                                       touchedOffsets, touchedSizes, &touchedCount,
                                       &xfb, &offset, &size)) {
            return false;
        }
        if (program->transform_feedback_buffer_mode == GL_INTERLEAVED_ATTRIBS) {
            break;
        }
    }

    GLuint64 linearVertex = 0;
    for (GLsizei inst = 0; inst < instancecount; inst++) {
        for (GLint v = 0; v < count; v++) {
            if (linearVertex >= capturedVertices) {
                break;
            }
            GLuint attribVertex = (GLuint)((GLint)v + first);
            mglCPUFeedbackCaptureVertex(ctx, program, vao, (GLuint)linearVertex,
                                        attribVertex, (GLuint)inst, baseInstance,
                                        first, varyingTypes, varyingComponents,
                                        varyingOffsets, vertexBytes);
            linearVertex++;
        }
        if (linearVertex >= capturedVertices) {
            break;
        }
    }

    mglCPUFeedbackFlushAndCount(ctx, touchedBuffers, touchedOffsets, touchedSizes,
                                touchedCount, totalVertices, capturedVertices);
    return true;
}

/* General indexed-draw CPU transform-feedback capture. Handles every element
 * type and draw mode; resolves the index buffer from the VAO element_array.
 * Honors basevertex (added to each index) and baseinstance (for instanced
 * attribute divisor math, applied inside mglCPUFeedbackReadAttrib). */
bool mglTryCPUTransformFeedbackCaptureElements(GLMContext ctx,
                                               GLenum mode,
                                               GLsizei count,
                                               GLenum type,
                                               const void *indices,
                                               GLsizei instancecount,
                                               GLint basevertex,
                                               GLuint baseinstance)
{
    Program *program = NULL;
    VertexArray *vao = NULL;
    if (!mglCPUFeedbackCaptureGate(ctx, mode, &program, &vao)) {
        return false;
    }
    if (count <= 0) {
        (ctx->state.transform_feedback)->primitives_generated = 0;
        (ctx->state.transform_feedback)->primitives_written = 0;
        mglRecordActivePrimitiveQueryDraw(ctx, 0, 0);
        return true;
    }
    if (instancecount <= 0) {
        instancecount = 1;
    }

    if (!vao->element_array.buffer ||
        !vao->element_array.buffer->data.buffer_data) {
        return false;
    }
    Buffer *indexBuffer = vao->element_array.buffer;
    uintptr_t indexOffset = (uintptr_t)indices;
    size_t indexTypeSize =
        (type == GL_UNSIGNED_BYTE) ? 1u :
        (type == GL_UNSIGNED_SHORT) ? 2u :
        (type == GL_UNSIGNED_INT) ? 4u : 0u;
    if (indexTypeSize == 0) {
        return false;
    }
    size_t indexBytes = (size_t)count * indexTypeSize;
    if ((uint64_t)indexOffset + indexBytes > (uint64_t)indexBuffer->size) {
        return false;
    }
    const uint8_t *indexData =
        (const uint8_t *)(uintptr_t)indexBuffer->data.buffer_data + indexOffset;

    GLenum varyingTypes[MAX_ATTRIBS] = {0};
    GLuint varyingComponents[MAX_ATTRIBS] = {0};
    size_t varyingOffsets[MAX_ATTRIBS] = {0};
    size_t vertexBytes = 0;
    if (!mglCPUFeedbackLayoutVaryings(program, varyingTypes, varyingComponents,
                                      varyingOffsets, &vertexBytes)) {
        return false;
    }

    uint64_t totalVertices = (uint64_t)count * (uint64_t)instancecount;
    uint64_t capturedVertices = 0;
    if (!mglCPUFeedbackClampCapacity(ctx, program, varyingTypes, varyingComponents,
                                     vertexBytes, totalVertices, &capturedVertices)) {
        return false;
    }

    Buffer *touchedBuffers[MAX_ATTRIBS] = {0};
    GLintptr touchedOffsets[MAX_ATTRIBS] = {0};
    GLsizeiptr touchedSizes[MAX_ATTRIBS] = {0};
    GLuint touchedCount = 0;
    for (GLsizei varying = 0; varying < program->transform_feedback_varying_count; varying++) {
        Buffer *xfb = NULL;
        GLintptr offset = 0;
        GLsizeiptr size = 0;
        if (!mglCPUFeedbackNoteXFBSlot(ctx, (GLuint)varying, touchedBuffers,
                                       touchedOffsets, touchedSizes, &touchedCount,
                                       &xfb, &offset, &size)) {
            return false;
        }
        if (program->transform_feedback_buffer_mode == GL_INTERLEAVED_ATTRIBS) {
            break;
        }
    }

    GLuint64 linearVertex = 0;
    for (GLsizei inst = 0; inst < instancecount; inst++) {
        for (GLsizei i = 0; i < count; i++) {
            if (linearVertex >= capturedVertices) {
                break;
            }
            GLuint idx = 0;
            if (!mglCPUReadIndexValue(indexData, type, (GLuint)i, &idx)) {
                return false;
            }
            GLuint attribVertex = (GLuint)((GLint)idx + basevertex);
            mglCPUFeedbackCaptureVertex(ctx, program, vao, (GLuint)linearVertex,
                                        attribVertex, (GLuint)inst, baseinstance,
                                        /*first=*/0, varyingTypes, varyingComponents,
                                        varyingOffsets, vertexBytes);
            linearVertex++;
        }
        if (linearVertex >= capturedVertices) {
            break;
        }
    }

    mglCPUFeedbackFlushAndCount(ctx, touchedBuffers, touchedOffsets, touchedSizes,
                                touchedCount, totalVertices, capturedVertices);
    return true;
}


/* ================================================================== */
/* Unified Draw Frontend: mglDrawDispatch                  */
/* ================================================================== */
/* All "normal" draw entries (arrays / elements / instanced /         */
/* basevertex / baseinstance / range) funnel through this single     */
/* function.  Indirect and multidraw entries are NOT unified (see     */
/* docs/stage1_entry_step_matrix.md §B).                              */
/*                                                                    */
/* Design rules:                                                      */
/*  - Pure C, no Metal calls (core principle 1)                       */
/*  - Behaviour aligns with the original mglDrawArrays reference     */
/*    (conditional check BEFORE program validation, per GL spec)      */

/* True for element-indexed draw command types. */
static inline bool mglCmdIsIndexed(MGLDrawCommandType t)
{
    return t == MGL_CMD_DRAW_ELEMENTS                       ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED             ||
           t == MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX           ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE         ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE;
}

/* True for instanced draw command types (instanceCount > 1 expected). */
static inline bool mglCmdIsInstanced(MGLDrawCommandType t)
{
    return t == MGL_CMD_DRAW_ARRAYS_INSTANCED                        ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED                      ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX          ||
           t == MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE          ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE        ||
           t == MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE;
}

static Program *mglCurrentGeometryDrawProgram(GLMContext ctx)
{
    if (!ctx) {
        return NULL;
    }
    if ((ctx->state.program_name) != 0u) {
        Program *program = (ctx->state.program);
        return program && program->shader_slots[_GEOMETRY_SHADER]
            ? program : NULL;
    }
    ProgramPipeline *pipeline = (ctx->state.program_pipeline);
    return pipeline ? pipeline->stage_programs[_GEOMETRY_SHADER] : NULL;
}

static Program *mglCurrentExpandedGeometryDrawProgram(GLMContext ctx)
{
    return mglCurrentGeometryDrawProgram(ctx);
}

/* The 8-step unified draw frontend (S1-S11 + S14/S15). */
/* Build the triangle-list equivalent of a non-indexed GL_QUADS command and
 * stage its indices in the context scratch EBO.  Returns 1 when *dst is ready,
 * 0 when the draw should be dropped.
 *
 * The scratch EBO is deliberately left bound afterwards: the renderer
 * resolves an indexed draw's element buffer from the live VAO on the
 * immediate path, exactly as the glDrawElements client-pointer path does, and
 * mglEnsureElementBufferForDraw already tells that scratch buffer apart from
 * an application-owned EBO. */
static int mglExpandQuadsCommand(GLMContext ctx, const MGLDrawCommand *src,
                                 MGLDrawCommand *dst)
{
    static uint64_t s_indexed_quads_rejected = 0;
    static uint64_t s_quads_expanded = 0;
    Buffer *scratch;
    GLuint *idx;
    GLsizei quads, nidx, k;

    if (mglCmdIsIndexed(src->type)) {
        if (should_log_throttled(&s_indexed_quads_rejected, 1, 1000)) {
            fprintf(stderr,
                    "MGL WARNING: indexed GL_QUADS is not emulated even with "
                    "MGL_COMPAT_QUADS=1; the draw is dropped "
                    "(occurrence=%llu)\n",
                    (unsigned long long)s_indexed_quads_rejected);
        }
        ERROR_RETURN(GL_INVALID_ENUM);
        return 0;
    }
    /* An incomplete trailing quad is ignored, matching compatibility-profile
     * behaviour for a vertex count that is not a multiple of four. */
    switch (src->type) {
        case MGL_CMD_DRAW_ARRAYS:
        case MGL_CMD_DRAW_ARRAYS_INSTANCED:
        case MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE:
            break;
        default:
            return 0;
    }
    quads = src->count / 4;
    if (quads <= 0 || src->first < 0) {
        return 0;
    }
    if (quads > (GLsizei)(INT32_MAX / 6)) {
        return 0;
    }
    nidx = quads * 6;
    idx = (GLuint *)malloc((size_t)nidx * sizeof(GLuint));
    if (!idx) {
        return 0;
    }
    for (k = 0; k < quads; k++) {
        const GLuint base = (GLuint)(src->first + (GLint)k * 4);
        idx[6 * k + 0] = base;
        idx[6 * k + 1] = base + 1u;
        idx[6 * k + 2] = base + 2u;
        idx[6 * k + 3] = base;
        idx[6 * k + 4] = base + 2u;
        idx[6 * k + 5] = base + 3u;
    }

    if (!mglUploadClientElementIndices(ctx, nidx, GL_UNSIGNED_INT, idx)) {
        free(idx);
        return 0;
    }
    free(idx);
    scratch = mglCurrentElementBuffer(ctx, "mglExpandQuadsCommand");
    if (!scratch) {
        return 0;
    }

    *dst = *src;
    /* The command-type enum pairs every DRAW_ARRAYS_* with its indexed
     * counterpart at the next value (draw_command.h). */
    dst->type = (MGLDrawCommandType)(src->type + 1);
    dst->mode = GL_TRIANGLES;
    dst->first = 0;
    dst->count = nidx;
    dst->indexType = GL_UNSIGNED_INT;
    dst->indexBufferOffset = 0u;
    dst->element_buffer_name = scratch->name;

    if (should_log_throttled(&s_quads_expanded, 1, 1000)) {
        fprintf(stderr,
                "MGL NOTE: MGL_COMPAT_QUADS=1 emulates GL_QUADS: %d quad(s) "
                "expanded to %d triangles (first=%d)\n",
                (int)quads, (int)nidx / 3, (int)src->first);
    }
    return 1;
}

/* A deferred glClearBuffer* stays on the FBO until the next legacy pass
 * uses it as a load action. v2-only draws never open that pass, so the
 * clear was replayed on the legacy queue at ReadPixels and could land
 * after the v2 draw. Fold it into the packet and drop the pending entry. */
static void mglV2TakePendingClear(GLMContext ctx)
{
    Framebuffer *fbo = (ctx->state.framebuffer);
    if (!ctx || !fbo || !ctx->fe_recorder || !ctx->fe_state ||
        ctx->pending_clear_fbo_count == 0u)
        return;
    uint32_t slot = ctx->pending_clear_fbo_count;
    for (uint32_t i = 0; i < ctx->pending_clear_fbo_count; ++i) {
        if (ctx->pending_clear_fbos[i] == fbo) {
            slot = i;
            break;
        }
    }
    if (slot == ctx->pending_clear_fbo_count)
        return;

    MGLPayloadClear clr;
    memset(&clr, 0, sizeof(clr));
    for (GLuint ai = 0; ai < MAX_COLOR_ATTACHMENTS; ++ai) {
        FBOAttachment *att = &fbo->color_attachments[ai];
        if ((att->clear_bitmask & GL_COLOR_BUFFER_BIT) == 0)
            continue;
        clr.clear_mask |= GL_COLOR_BUFFER_BIT;
        clr.color_buf_mask |= (1u << ai);
        for (int c = 0; c < 4; ++c)
            clr.color[ai][c] = (float)att->clear_color[c];
        att->clear_bitmask &= ~(GLbitfield)GL_COLOR_BUFFER_BIT;
    }
    if (fbo->depth.clear_bitmask & GL_DEPTH_BUFFER_BIT) {
        clr.clear_mask |= GL_DEPTH_BUFFER_BIT;
        clr.depth = fbo->depth.clear_color[0];
        fbo->depth.clear_bitmask &= ~(GLbitfield)GL_DEPTH_BUFFER_BIT;
    }
    if (fbo->stencil.clear_bitmask & GL_STENCIL_BUFFER_BIT) {
        clr.clear_mask |= GL_STENCIL_BUFFER_BIT;
        clr.stencil = (int32_t)fbo->stencil.clear_color[0];
        fbo->stencil.clear_bitmask &= ~(GLbitfield)GL_STENCIL_BUFFER_BIT;
    }
    ctx->pending_clear_fbos[slot] =
        ctx->pending_clear_fbos[ctx->pending_clear_fbo_count - 1u];
    ctx->pending_clear_fbos[ctx->pending_clear_fbo_count - 1u] = NULL;
    ctx->pending_clear_fbo_count--;
    if (clr.clear_mask != 0u)
        (void)mglRecPushClear(ctx->fe_recorder, ctx->fe_state, &clr);
}

static int __attribute__((unused)) mglMeshCopyPlainUniform(GLMContext ctx, Program *prog, int32_t out[4])
{
    unsigned n;
    GLint loc;
    Buffer *buf;
    if (!ctx || !prog || !out || prog->mesh_gs_plain_comps == 0 ||
        prog->mesh_gs_plain_name[0] == '\0')
        return 0;
    n = prog->mesh_gs_plain_comps;
    if (n > 4u)
        n = 4u;
    loc = mglGetUniformLocation(ctx, prog->name, prog->mesh_gs_plain_name);
    if (loc < 0 || loc >= MAX_PLAIN_UNIFORM_LOCATIONS)
        return 0;
    buf = prog->plain_uniform_buffers[loc].buf;
    if (!buf || !buf->data.buffer_data ||
        buf->size < (GLsizeiptr)(n * 4u))
        return 0;
    memset(out, 0, sizeof(int32_t) * 4u);
    memcpy(out, (const void *)buf->data.buffer_data, n * 4u);
    return 1;
}

/* All tessellation stages now carry their resources through MGLBlockResources
 * (stages MGL_V2_STAGE_TCS / MGL_V2_STAGE_TES). */

/* V2 VS-only GPU Transform Feedback capture host adapter (zero legacy CB /
 * zero processGLState: captures directly via mglRenderV2RunVsCapture on v2Queue). */
typedef struct MGLV2XfbCaptureCtx {
    GLMContext ctx;
    Program   *vs;
} MGLV2XfbCaptureCtx;

static void *mglV2XfbCapturePositions(void *renderer, GLMContext ctx,
                                      GLint first, GLsizei count,
                                      GLsizei instanceCount,
                                      GLuint baseInstance,
                                      uint64_t *out_offset)
{
    MGLV2XfbCaptureCtx *xctx = (MGLV2XfbCaptureCtx *)renderer;
    if (!xctx || !ctx || !ctx->fe_state || !xctx->vs || first < 0 ||
        count <= 0 || instanceCount <= 0) {
        return NULL;
    }
    MGLTessVertexCapturePlan plan;
    memset(&plan, 0, sizeof(plan));
    if (!mglTessPlanVertexCapture(xctx->vs, (uint32_t)count,
                                  (uint32_t)instanceCount, (uint32_t)first,
                                  baseInstance, &plan)) {
        return NULL;
    }
    void *cap = mglRenderV2RunVsCapture(
        xctx->vs, (uint32_t)MGL_VARIANT_TESS_CAPTURE,
        &ctx->fe_state->vertex_input, &ctx->fe_state->resources,
        &ctx->fe_state->uniforms, &ctx->fe_state->program,
        plan.capture_size, plan.params, (uint32_t)sizeof(plan.params),
        0u, (uint32_t)first, (uint32_t)count, 0u, 0u, 0,
        (uint32_t)instanceCount, baseInstance, 1u);
    if (cap && out_offset) *out_offset = plan.capture_offset;
    return cap;
}

static void *mglV2XfbCaptureIndexed(void *renderer, GLMContext ctx,
                                    void *index_mtl, GLenum indexType,
                                    uint64_t index_offset, GLsizei count,
                                    GLint baseVertex, GLsizei instanceCount,
                                    GLuint baseInstance, uint32_t maxIndex,
                                    uint64_t *out_offset)
{
    (void)index_mtl;
    MGLV2XfbCaptureCtx *xctx = (MGLV2XfbCaptureCtx *)renderer;
    if (!xctx || !ctx || !ctx->fe_state || !xctx->vs ||
        count <= 0 || instanceCount <= 0) {
        return NULL;
    }
    MGLTessVertexCapturePlan plan;
    memset(&plan, 0, sizeof(plan));
    if (!mglTessPlanVertexCapture(xctx->vs, maxIndex + 1u,
                                  (uint32_t)instanceCount, 0u,
                                  baseInstance, &plan)) {
        return NULL;
    }
    void *cap = mglRenderV2RunVsCapture(
        xctx->vs, (uint32_t)MGL_VARIANT_TESS_CAPTURE,
        &ctx->fe_state->vertex_input, &ctx->fe_state->resources,
        &ctx->fe_state->uniforms, &ctx->fe_state->program,
        plan.capture_size, plan.params, (uint32_t)sizeof(plan.params),
        1u, 0u, (uint32_t)count, (uint32_t)indexType, index_offset,
        baseVertex, (uint32_t)instanceCount, baseInstance, 1u);
    if (cap && out_offset) *out_offset = plan.capture_offset;
    return cap;
}

static void mglV2XfbMarkWorkNoop(void *renderer) { (void)renderer; }
static void mglV2XfbFlushNoop(void *renderer, int wait) { (void)renderer; (void)wait; }

static int mglTryV2VsOnlyTransformFeedback(GLMContext ctx,
                                           const MGLDrawCommand *cmd,
                                           Program *vs,
                                           bool indexed,
                                           uint32_t inst,
                                           int *out_skip_raster)
{
    if (out_skip_raster) *out_skip_raster = 0;
    if (!ctx || !cmd || !vs || !ctx->fe_state || !ctx->fe_recorder) return 0;
    if (!mglXfbVsOnlyEligible(vs)) return 0;
    /* Ensure every bound XFB destination buffer has its Shared Metal backing
     * registered on v2 before packing writes into it. */
    for (uint32_t b = 0u; b < MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS; ++b) {
        BufferBaseTarget *slot = mglContextXFBBufferBinding(ctx, b);
        if (slot && slot->buf) {
            (void)mglRenderBufferEnsureV2ResourceId(slot->buf);
        }
    }
    mglContextSyncFeBlocks(ctx,
                           (1u << MGL_BLK_VERTEX_INPUT) |
                           (1u << MGL_BLK_PROGRAM) |
                           (1u << MGL_BLK_FRAMEBUFFER) |
                           (1u << MGL_BLK_RESOURCES) |
                           (1u << MGL_BLK_UNIFORMS) |
                           (1u << MGL_BLK_MISC));
    mglRecorderFlush(ctx->fe_recorder);
    MGLV2XfbCaptureCtx xctx = { ctx, vs };
    MGLXfbVsDrawHostOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.renderer = &xctx;
    ops.capture_vs_positions = mglV2XfbCapturePositions;
    ops.capture_vs_indexed = mglV2XfbCaptureIndexed;
    ops.mark_cb_has_work = mglV2XfbMarkWorkNoop;
    ops.flush_command_buffer = mglV2XfbFlushNoop;
    ops.buffer_contents = mglRenderBufferContentsPtr;
    ops.dispatch_error = mglDispatchError;

    int rc = 0;
    if (!indexed) {
        rc = mglXfbRunVsOnlyDraw(ctx, cmd->mode, cmd->first, cmd->count,
                                 (GLsizei)inst, cmd->baseInstance, &ops);
    } else {
        void *ebo_mtl = mglRenderV2GetResourceHandle(
            ctx->fe_state->vertex_input.element_buffer_id);
        if (!ebo_mtl) return 0;
        rc = mglXfbRunVsOnlyDrawElements(
            ctx, cmd->mode, cmd->count, cmd->indexType,
            (uint64_t)cmd->indexBufferOffset, cmd->baseVertex,
            (GLsizei)inst, cmd->baseInstance, ebo_mtl, &ops);
    }
    TransformFeedback *xfb = ctx->state.transform_feedback;
    if (rc != 0) {
        if (out_skip_raster) *out_skip_raster = 1;
        return 1;
    }
    if (xfb && xfb->vs_capture_replay) {
        ctx->state.fe_res_gen++;
        if (out_skip_raster) *out_skip_raster = 0;
        return 1;
    }
    return 0;
}

static void mglDrawDispatchCore(GLMContext ctx, const MGLDrawCommand *cmd)
{
    const bool indexed   = mglCmdIsIndexed(cmd->type);
    const bool instanced = mglCmdIsInstanced(cmd->type);

    /* S1: mode validation */
    if (!mglFeValidateDrawMode(ctx ? ctx->fe_state : NULL, (uint32_t)cmd->mode,
                               mglDrawFeErrorSink, ctx)) {
        return;
    }

    /* S2: parameter validation */
    if (!indexed) {
        if (!mglFeValidateDrawArraysParams(ctx ? ctx->fe_state : NULL,
                                           cmd->first, cmd->count,
                                           instanced ? cmd->instanceCount : 1,
                                           mglDrawFeErrorSink, ctx)) {
            return;
        }
    } else {
        if (!mglFeValidateDrawElementsParams(ctx ? ctx->fe_state : NULL,
                                             cmd->count,
                                             instanced ? cmd->instanceCount : 1,
                                             (uint32_t)cmd->indexType,
                                             mglDrawFeErrorSink, ctx)) {
            return;
        }
    }
    if (cmd->count == 0) return;
    if (instanced && cmd->instanceCount == 0) return;

    /* S2.5: draw framebuffer completeness (GL 4.6 §9.4.4 / §10.4). */
    if (!mglValidateDrawFramebuffer(ctx))
        return;

    /* S3+S4: element-specific validation (indexed only) */
    if (indexed) {
        if (should_skip_indexed_draw_no_element_buffer(ctx, "mglDrawDispatch")) {
            /* Entry points should have staged client indices already. */
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
    }

    /* S5: VAO validation */
    if (!validate_vao(ctx, indexed)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    /* S6: conditional render check (BEFORE program — matches mglDrawArrays
     * reference; per GL spec, conditional skip should short-circuit). */
    if (mglShouldSkipConditionalRender(ctx))
        return;

    /* S7: program validation */
    if (!validate_program(ctx, cmd->mode)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (ctx->pending_clear_fbo_count > 0u) {
        mglFlushPendingFBOClears(ctx, (ctx->state.framebuffer));
    }

    /* S7.25: XFB active without GS/tess — draw mode must match
     * BeginTransformFeedback primitiveMode (GL 4.6 §13.2.2).  With
     * tessellation the draw mode is GL_PATCHES and the XFB mode matches
     * the TES/GS output primitive instead.  UseProgram takes precedence;
     * with UseProgram(0) inspect pipeline stage slots, not the VS program
     * (a VS-only separable object has no tess slots even when TCS/TES are
     * bound on the pipeline). */
    Program *mono = (ctx->state.program);
    ProgramPipeline *pp = (!mono && (ctx->state.program_name) == 0u)
        ? (ctx->state.program_pipeline) : NULL;
    int has_gs = 0, has_tcs = 0, has_tes = 0;
    Program *vs = NULL;
    if (mono) {
        vs = mono;
        has_gs = mono->shader_slots[_GEOMETRY_SHADER] != NULL;
        has_tcs = mono->shader_slots[_TESS_CONTROL_SHADER] != NULL;
        has_tes = mono->shader_slots[_TESS_EVALUATION_SHADER] != NULL;
    } else if (pp) {
        Program *gs = pp->stage_programs[_GEOMETRY_SHADER];
        Program *tcs = pp->stage_programs[_TESS_CONTROL_SHADER];
        Program *tes = pp->stage_programs[_TESS_EVALUATION_SHADER];
        vs = pp->stage_programs[_VERTEX_SHADER];
        has_gs = gs && gs->shader_slots[_GEOMETRY_SHADER];
        has_tcs = tcs && tcs->shader_slots[_TESS_CONTROL_SHADER];
        has_tes = tes && tes->shader_slots[_TESS_EVALUATION_SHADER];
    }
    /* GL 4.6 §10.4: a geometry shader draw whose mode is incompatible
     * with the shader's input primitive is INVALID_OPERATION.
     * Tessellation feeds the GS from the TES, so the draw mode is
     * GL_PATCHES and this check does not apply. */
    if (has_gs && !has_tcs && !has_tes) {
        Program *gsProg = mono ? mono
                               : (pp ? pp->stage_programs[_GEOMETRY_SHADER] : NULL);
        if (gsProg &&
            !mglDrawGsInputModeAccepts(gsProg->geometry_input_type, cmd->mode)) {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }
    }
    bool xfb_capturing = (ctx->state.transform_feedback) &&
        (ctx->state.transform_feedback)->active &&
        !(ctx->state.transform_feedback)->paused;
    if (!mglFeValidateTessDrawMode(ctx ? ctx->fe_state : NULL,
                                   has_tcs, has_tes, (uint32_t)cmd->mode,
                                   mglDrawFeErrorSink, ctx)) {
        return;
    }
    if (xfb_capturing && vs) {
        if (!mglFeValidateXfbDrawMode(ctx ? ctx->fe_state : NULL,
                                      1,
                                      (uint32_t)(ctx->state.transform_feedback)->primitive_mode,
                                      (has_gs || has_tcs || has_tes) ? 1 : 0,
                                      (uint32_t)cmd->mode,
                                      mglDrawFeErrorSink, ctx)) {
            return;
        }
    }

    /* S7.5: refresh state-derived uniforms (legacy clip planes) from the
     * GL state — the only GL-state → uniform mechanism in MGL. */
    mglRefreshLegacyStateUniforms(ctx);

    /* S8: active query draw recording */
    mglRecordActiveSampleQueryDraw(ctx);
    mglRecordActivePipelineStatisticsQueryDraw(
        ctx, cmd->mode, cmd->count,
        instanced ? cmd->instanceCount : 1,
        indexed ? GL_TRUE : GL_FALSE);
    if (!xfb_capturing && !has_gs && !has_tcs && !has_tes)
        mglRecordActivePrimitivesGeneratedVsOnly(
            ctx, cmd->mode, cmd->count,
            instanced ? cmd->instanceCount : 1);

    /* S9: CPU transform feedback capture */
    if (!indexed) {
        if (mglTryCPUTransformFeedbackCapture(ctx, cmd->mode, cmd->first,
                                               cmd->count, cmd->instanceCount,
                                               cmd->baseInstance))
            return;
    } else {
        if (mglTryCPUTransformFeedbackCaptureElements(ctx, cmd->mode, cmd->count,
                                                       cmd->indexType,
                                                       (const void *)(uintptr_t)cmd->indexBufferOffset,
                                                       cmd->instanceCount,
                                                       cmd->baseVertex,
                                                       cmd->baseInstance))
            return;
    }

    /* S10: color shadow invalidation (always called — no-op when no
     * rgb10a2_shadow textures exist; fixes omission in 7/11 old entries). */
    mglInvalidateColorShadowsForDraw(ctx);

    Program *mesh_prog_early = mono;
    if (!mesh_prog_early && pp)
        mesh_prog_early = pp->stage_programs[_GEOMETRY_SHADER];
    /* Unified general AIR 2.9 Metal Mesh Shader GS (mglRenderV2ExecuteGeneralGs)
     * handles all non-tessellation GS draws (including XFB, queries, layered
     * depth/stencil, adjacency, strips/loops/fans, and arbitrary resources). */
    int mesh_xfb = 0;
    uint32_t mesh_xfb_rid = 0u;
    uint32_t mesh_xfb_off = 0u;
    uint32_t mesh_xfb_rid1 = 0u;
    uint32_t mesh_xfb_off1 = 0u;
    uint64_t mesh_xfb_prims = 0u;
    uint32_t mesh_xfb_limit = 0u;
    uint32_t mesh_xfb_verts = 3u;
    if (0 && xfb_capturing && mglRenderV2OnlyEnabled() && mesh_prog_early &&
        mesh_prog_early->mesh_gs_xfb_stride != 0u &&
        mesh_prog_early->mesh_gs_out_prims != 0u &&
        has_gs && !has_tcs && !has_tes && !indexed &&
        (instanced ? cmd->instanceCount : 1) == 1) {
        const int sep = mesh_prog_early->mesh_gs_xfb_separate != 0;
        const GLenum xfb_mode = (ctx->state.transform_feedback)->primitive_mode;
        const int mode_ok =
            (!sep &&
             ((xfb_mode == GL_POINTS && cmd->mode == GL_POINTS &&
               mesh_prog_early->geometry_input_type == GL_POINTS) ||
              (xfb_mode == GL_TRIANGLES &&
               ((cmd->mode == GL_POINTS &&
                 mesh_prog_early->geometry_input_type == GL_POINTS) ||
                (cmd->mode == GL_TRIANGLES &&
                 mesh_prog_early->geometry_input_type == GL_TRIANGLES))))) ||
            (sep &&
             ((xfb_mode == GL_POINTS && cmd->mode == GL_POINTS &&
               mesh_prog_early->geometry_input_type == GL_POINTS) ||
              (xfb_mode == GL_TRIANGLES &&
               ((cmd->mode == GL_POINTS &&
                 mesh_prog_early->geometry_input_type == GL_POINTS) ||
                (cmd->mode == GL_TRIANGLES &&
                 mesh_prog_early->geometry_input_type == GL_TRIANGLES)))));
        if (mode_ok) {
            TransformFeedback *xfb = (ctx->state.transform_feedback);
            mesh_xfb_verts = xfb_mode == GL_POINTS ? 1u
                             : xfb_mode == GL_LINES ? 2u : 3u;
            BufferBaseTarget *xslot =
                &(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER].buffers[0];
            Buffer *xbuf = xslot->buf;
            uint32_t in_prims = (cmd->mode == GL_POINTS)
                                    ? (uint32_t)cmd->count
                                    : (uint32_t)cmd->count / 3u;
            uint64_t per0 = (uint64_t)mesh_xfb_verts *
                            mesh_prog_early->mesh_gs_xfb_stride;
            if (xbuf && in_prims > 0u && per0 > 0u) {
                uint64_t cap = xslot->size > 0
                                   ? (uint64_t)xslot->size
                                   : (uint64_t)xbuf->size;
                uint64_t cursor = (uint64_t)xslot->offset +
                                  xfb->buffer_write_offsets[0];
                uint32_t rid = mglRenderBufferEnsureV2ResourceId(xbuf);
                uint64_t room0 = (rid != 0u && cursor <= cap) ? cap - cursor : 0u;
                uint64_t fit = room0 / per0;
                int fit1 = 1;
                uint32_t rid1 = 0u;
                uint32_t off1 = 0u;
                if (sep) {
                    BufferBaseTarget *yslot =
                        &(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER].buffers[1];
                    Buffer *ybuf = yslot->buf;
                    uint64_t per1 = (uint64_t)mesh_xfb_verts *
                                    mesh_prog_early->mesh_gs_xfb_stride1;
                    fit1 = 0;
                    if (ybuf && per1 > 0u) {
                        uint64_t cap1 = yslot->size > 0
                                            ? (uint64_t)yslot->size
                                            : (uint64_t)ybuf->size;
                        uint64_t cursor1 = (uint64_t)yslot->offset +
                                           xfb->buffer_write_offsets[1];
                        rid1 = mglRenderBufferEnsureV2ResourceId(ybuf);
                        if (rid1 != 0u && cursor1 <= cap1) {
                            uint64_t room1 = cap1 - cursor1;
                            uint64_t n1 = room1 / per1;
                            if (n1 < fit)
                                fit = n1;
                            fit1 = 1;
                            off1 = (uint32_t)cursor1;
                        }
                    }
                }
                uint64_t generated = (uint64_t)in_prims *
                                     mesh_prog_early->mesh_gs_out_prims;
                if (fit > generated)
                    fit = generated;
                if (rid != 0u && fit1 && fit > 0u) {
                    mesh_xfb = 1;
                    mesh_xfb_rid = rid;
                    mesh_xfb_off = (uint32_t)cursor;
                    mesh_xfb_rid1 = rid1;
                    mesh_xfb_off1 = off1;
                    mesh_xfb_prims = generated;
                    mesh_xfb_limit = fit < generated ? (uint32_t)fit : 0u;
                }
            }
        }
    }

    const int tess_xfb_open =
        xfb_capturing && mglRenderV2OnlyEnabled() && mesh_prog_early &&
        mesh_prog_early->mesh_gs_level_gate == 2u && has_tes && !has_gs;
    int vs_xfb_done = 0;
    if (xfb_capturing && !has_gs && !has_tcs && !has_tes && !mesh_xfb &&
        !tess_xfb_open && ctx->fe_recorder && ctx->fe_state && vs) {
        uint32_t xfb_inst = instanced ? (uint32_t)cmd->instanceCount : 1u;
        int skip_raster = 0;
        if (mglTryV2VsOnlyTransformFeedback(ctx, cmd, vs, indexed, xfb_inst,
                                            &skip_raster)) {
            if (skip_raster) return;
            vs_xfb_done = 1;
        }
    }
    if (mglRenderV2PacketPathEnabled() && ctx->fe_recorder && ctx->fe_state &&
        !(xfb_capturing && mglRenderV2OwnsCommit() && !mesh_xfb &&
          !tess_xfb_open && !vs_xfb_done)) {
        mglContextSyncFeBlocks(ctx,
                               (1u << MGL_BLK_VERTEX_INPUT) |
                               (1u << MGL_BLK_PROGRAM) |
                               (1u << MGL_BLK_FRAMEBUFFER) |
                               (1u << MGL_BLK_RESOURCES) |
                               (1u << MGL_BLK_UNIFORMS) |
                               (1u << MGL_BLK_MISC));
        Program *mesh_prog = mono;
        if (!mesh_prog && pp)
            mesh_prog = pp->stage_programs[_GEOMETRY_SHADER];
        if (pp && pp->stage_programs[_TESS_CONTROL_SHADER] &&
            pp->stage_programs[_TESS_CONTROL_SHADER]->mesh_gs_tess &&
            (!mesh_prog || !mesh_prog->mesh_gs_tess))
            mesh_prog = pp->stage_programs[_TESS_CONTROL_SHADER];
        /* One point whose GS body was lowered into the mesh shader.
         * The launch is a single threadgroup, so larger draws stay on
         * the compute expansion. */
        uint32_t mesh_atomic_id = 0u;
        uint32_t mesh_ssbo_id = 0u;
        uint32_t mesh_ssbo_bytes = 0u;
        uint32_t mesh_ubo_id = 0u;
        uint32_t mesh_image_id = 0u;
        uint32_t mesh_tex_id = 0u;
        uint32_t mesh_smp_id = 0u;
        if (mesh_prog && mesh_prog->mesh_gs_atomic) {
            const BufferBaseTarget *ab =
                &(ctx->state.buffer_base)[_ATOMIC_COUNTER_BUFFER].buffers[0];
            if (ab->buf && ab->offset <= 0) {
                mesh_atomic_id = mglRenderBufferEnsureV2ResourceId(ab->buf);
                /* The mesh shader stores the counter. The CPU shadow is no
                 * longer the copy a later GetBufferSubData should return. */
                ab->buf->cpu_shadow_pending = GL_FALSE;
            }
        }
        if (mesh_prog && mesh_prog->mesh_gs_ssbo &&
            mesh_prog->mesh_gs_ssbo_binding < MAX_BINDABLE_BUFFERS) {
            const BufferBaseTarget *sb =
                &(ctx->state.buffer_base)[_SHADER_STORAGE_BUFFER]
                     .buffers[mesh_prog->mesh_gs_ssbo_binding];
            if (sb->buf && sb->offset <= 0) {
                GLsizeiptr nbytes = sb->size > 0 ? sb->size : sb->buf->size;
                mesh_ssbo_id = mglRenderBufferEnsureV2ResourceId(sb->buf);
                if (nbytes > 0 && nbytes <= (GLsizeiptr)0x7fffffff)
                    mesh_ssbo_bytes = (uint32_t)nbytes;
            }
        }
        if (mesh_prog && mesh_prog->mesh_gs_ubo &&
            mesh_prog->mesh_gs_ubo_binding < MAX_BINDABLE_BUFFERS) {
            const BufferBaseTarget *ub =
                &(ctx->state.buffer_base)[_UNIFORM_BUFFER]
                     .buffers[mesh_prog->mesh_gs_ubo_binding];
            if (ub->buf && ub->offset <= 0)
                mesh_ubo_id = mglRenderBufferEnsureV2ResourceId(ub->buf);
        }
        if (mesh_prog && mesh_prog->mesh_gs_image &&
            (ctx->state.image_units)[1].tex)
            mesh_image_id = mglRenderTextureV2ResourceId((ctx->state.image_units)[1].tex);
        if (mesh_prog && mesh_prog->mesh_gs_tex && (ctx->state.active_textures)[0]) {
            Texture *tx = (ctx->state.active_textures)[0];
            Sampler *sm = (ctx->state.texture_samplers)[0];
            mesh_tex_id = mglRenderTextureV2ResourceId(tx);
            mesh_smp_id = sm ? mglRenderSamplerV2ResourceId(sm)
                             : mglRenderTextureV2SamplerId(tx);
        }
        const int mesh_res_ok = !mesh_prog ||
            ((!mesh_prog->mesh_gs_ssbo || mesh_ssbo_id != 0u) &&
             (!mesh_prog->mesh_gs_ubo || mesh_ubo_id != 0u) &&
             (!mesh_prog->mesh_gs_image || mesh_image_id != 0u) &&
             (!mesh_prog->mesh_gs_tex ||
              (mesh_tex_id != 0u && mesh_smp_id != 0u)));
        const int mesh_point = 0;
        const int mesh_mode_ok = 0;
        int32_t mesh_plain_words[4] = {0};
        const int mesh_plain_ok = 0;
        const int mesh_dyn = 0;
        (void)mesh_mode_ok;
        (void)mesh_plain_ok;
        (void)mesh_plain_words;
        const GLuint patch_verts = (ctx->state.var).patch_vertices
                                       ? (ctx->state.var).patch_vertices
                                       : 3u;
        const GLuint mesh_in =
            (mesh_prog && mesh_prog->mesh_gs_patch_verts)
                ? (GLuint)mesh_prog->mesh_gs_patch_verts : 3u;
        uint32_t tess_xfb_id = 0u;
        uint32_t tess_xfb_off = 0u;
        int tess_inner_n = 0;
        int tess_iso_lines = 0;
        int tess_iso_segs = 0;
        int tess_fan_emit = 1;
        if (mesh_prog && mesh_prog->mesh_gs_level_gate == 2u && xfb_capturing) {
            TransformFeedback *txfb = (ctx->state.transform_feedback);
            BufferBaseTarget *xslot =
                &(ctx->state.buffer_base)[_TRANSFORM_FEEDBACK_BUFFER].buffers[0];
            Buffer *xbuf = xslot ? xslot->buf : NULL;
            if (txfb && xbuf) {
                uint64_t cursor = (uint64_t)xslot->offset +
                                  txfb->buffer_write_offsets[0];
                uint32_t rid = mglRenderBufferEnsureV2ResourceId(xbuf);
                if (rid != 0u && cursor <= 0xffffffffull) {
                    tess_xfb_id = rid;
                    tess_xfb_off = (uint32_t)cursor;
                    xbuf->cpu_shadow_pending = GL_FALSE;
                }
            }
        }
        int levels_ok = 1;
        if (mesh_prog && mesh_prog->mesh_gs_level_gate == 1u) {
            const GLfloat *outer = (ctx->state.var).patch_default_outer_level;
            const GLfloat *inner = (ctx->state.var).patch_default_inner_level;
            if (outer[0] == 0.f && outer[1] == 0.f && outer[2] == 0.f) {
                levels_ok = 1;
                tess_fan_emit = 0;
            } else {
                levels_ok = outer[0] == 2.f && outer[1] == 2.f && outer[2] == 2.f &&
                            inner[0] == 2.f;
            }
        } else if (mesh_prog && mesh_prog->mesh_gs_level_gate == 2u) {
            const GLfloat *outer = (ctx->state.var).patch_default_outer_level;
            levels_ok = outer[0] == 4.f && outer[1] == 2.f;
        } else if (mesh_prog && mesh_prog->mesh_gs_level_gate == 3u) {
            const GLfloat *outer = (ctx->state.var).patch_default_outer_level;
            const GLfloat *inner = (ctx->state.var).patch_default_inner_level;
            const int ni = (int)inner[0];
            levels_ok = outer[0] == 1.f && outer[1] == 1.f && outer[2] == 1.f &&
                        outer[3] == 1.f && inner[0] == inner[1] &&
                        inner[0] == (GLfloat)ni && ni >= 2 && ni <= 6;
            if (levels_ok)
                tess_inner_n = ni;
        } else if (mesh_prog && mesh_prog->mesh_gs_level_gate == 4u) {
            const GLfloat *outer = (ctx->state.var).patch_default_outer_level;
            levels_ok = outer[0] == 4.f && outer[1] == 2.f;
        } else if (mesh_prog && mesh_prog->mesh_gs_level_gate == 5u) {
            const GLfloat *outer = (ctx->state.var).patch_default_outer_level;
            const GLfloat *inner = (ctx->state.var).patch_default_inner_level;
            levels_ok = outer[0] == 1.f && outer[1] == 1.f && outer[2] == 1.f &&
                        outer[3] == 1.f && inner[0] == 3.f && inner[1] == 3.f;
        } else if (mesh_prog && mesh_prog->mesh_gs_level_gate == 6u) {
            const GLfloat *outer = (ctx->state.var).patch_default_outer_level;
            const GLfloat *inner = (ctx->state.var).patch_default_inner_level;
            levels_ok = outer[0] == 1.f && outer[1] == 1.f && outer[2] == 1.f &&
                        inner[0] == 3.f;
        } else if (mesh_prog && mesh_prog->mesh_gs_level_gate == 7u) {
            const GLfloat *outer = (ctx->state.var).patch_default_outer_level;
            const int nl = (int)outer[0];
            const int ns = (int)outer[1];
            levels_ok = outer[0] == (GLfloat)nl && outer[1] == (GLfloat)ns &&
                        nl >= 1 && nl <= 4 && ns >= 1 && ns <= 4;
            if (levels_ok) {
                tess_iso_lines = nl;
                tess_iso_segs = ns;
            }
        }
        /* Unified pure-v2 general tessellation (mglRenderV2ExecuteGeneralTess)
         * runs VS capture, TCS compute, native post-tessellation, TES render-vertex,
         * TES compute, XFB, and Tess->GS handoff for all GL_PATCHES draws. */
        const int mesh_tess = 0;
        const int native_tess = 0;
        (void)mesh_res_ok;
        (void)levels_ok;
        (void)tess_xfb_id;
        (void)tess_xfb_off;
        (void)tess_fan_emit;
        (void)tess_inner_n;
        (void)tess_iso_lines;
        (void)tess_iso_segs;
        if ((mglRenderV2OnlyEnabled() &&
             !has_gs && !has_tcs && !has_tes && (!xfb_capturing || vs_xfb_done) &&
             cmd->mode != GL_PATCHES) || mesh_point || mesh_dyn || mesh_tess ||
            native_tess)
            mglV2TakePendingClear(ctx);
        uint32_t inst = instanced ? (uint32_t)cmd->instanceCount : 1u;
        uint16_t cull_flags = 0u;
        if (mglRenderV2OnlyEnabled() &&
            !has_gs && !has_tcs && !has_tes && (!xfb_capturing || vs_xfb_done) &&
            cmd->mode != GL_PATCHES &&
            vs && vs->uses_cull_distance) {
            mglRecorderFlush(ctx->fe_recorder);
            uint32_t restart_idx = 0u;
            const uint32_t restart_on =
                ((ctx->caps).primitive_restart ||
                 (ctx->caps).primitive_restart_fixed_index) ? 1u : 0u;
            if (restart_on) {
                restart_idx = (ctx->caps).primitive_restart_fixed_index
                    ? (cmd->indexType == GL_UNSIGNED_BYTE ? 0xFFu
                       : (cmd->indexType == GL_UNSIGNED_SHORT ? 0xFFFFu : 0xFFFFFFFFu))
                    : (ctx->state.var).primitive_restart_index;
            }
            if (mglRenderV2PrepareCullCapture(
                    vs, (uint32_t)vs->cull_distance_count,
                    &ctx->fe_state->vertex_input, &ctx->fe_state->resources,
                    &ctx->fe_state->uniforms, &ctx->fe_state->program,
                    (uint32_t)cmd->mode, indexed ? 1u : 0u,
                    (uint32_t)(cmd->first > 0 ? cmd->first : 0),
                    (uint32_t)cmd->count, (uint32_t)cmd->indexType,
                    (uint64_t)cmd->indexBufferOffset, (int32_t)cmd->baseVertex,
                    inst, cmd->baseInstance, restart_on, restart_idx)) {
                cull_flags = (uint16_t)MGL_PKT_FLAG_CULL_DISTANCE;
            }
        }
        if (mesh_dyn || mesh_tess)
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_DYNAMIC);
        if (mesh_tess && tess_xfb_id != 0u) {
            mglRenderV2NoteMeshXfb(tess_xfb_id, tess_xfb_off);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_XFB |
                                    MGL_PKT_FLAG_MESH_XFB_FN);
        }
        if (mesh_tess && mesh_prog->mesh_gs_level_gate == 1u) {
            int32_t words[4] = { tess_fan_emit, 0, 0, 0 };
            mglRenderV2NoteMeshPlain(words);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_PLAIN);
        }
        if (mesh_tess && mesh_prog->mesh_gs_level_gate == 7u) {
            int32_t words[4] = { tess_iso_lines, tess_iso_segs, 0, 0 };
            mglRenderV2NoteMeshPlain(words);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_PLAIN);
        }
        if (mesh_tess && mesh_prog->mesh_gs_level_gate == 3u) {
            int32_t words[4] = { tess_inner_n, 0, 0, 0 };
            mglRenderV2NoteMeshPlain(words);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_PLAIN);
        }
        if (mesh_dyn && mesh_prog->mesh_gs_plain_comps != 0) {
            mglRenderV2NoteMeshPlain(mesh_plain_words);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_PLAIN);
        }
        if (mesh_xfb && mesh_prog->mesh_gs_atomic && mesh_atomic_id == 0u)
            mesh_xfb = 0;
        if ((mesh_dyn || mesh_point || mesh_xfb) && mesh_prog->mesh_gs_atomic &&
            mesh_atomic_id != 0u) {
            mglRenderV2NoteMeshAtomic(mesh_atomic_id);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_ATOMIC);
        }
        if ((mesh_dyn || mesh_point || mesh_tess) && mesh_prog->mesh_gs_ssbo &&
            mesh_ssbo_id != 0u) {
            mglRenderV2NoteMeshSsbo(mesh_ssbo_id, mesh_ssbo_bytes);
        }
        if ((mesh_dyn || mesh_point || mesh_tess) && mesh_prog->mesh_gs_ubo &&
            mesh_ubo_id != 0u)
            mglRenderV2NoteMeshUbo(mesh_ubo_id);
        if ((mesh_dyn || mesh_point) && mesh_prog->mesh_gs_image &&
            mesh_image_id != 0u)
            mglRenderV2NoteMeshImage(mesh_image_id);
        if ((mesh_dyn || mesh_point || mesh_tess) && mesh_prog->mesh_gs_tex &&
            mesh_tex_id != 0u && mesh_smp_id != 0u)
            mglRenderV2NoteMeshTex(mesh_tex_id, mesh_smp_id);
        if (mesh_xfb) {
            if (mesh_prog_early->mesh_gs_xfb_separate)
                mglRenderV2NoteMeshXfb2(mesh_xfb_rid, mesh_xfb_off,
                                        mesh_xfb_rid1, mesh_xfb_off1);
            else
                mglRenderV2NoteMeshXfb(mesh_xfb_rid, mesh_xfb_off);
            if (mesh_xfb_limit != 0u)
                mglRenderV2NoteMeshXfbLimit(mesh_xfb_limit);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_DYNAMIC |
                                    MGL_PKT_FLAG_MESH_XFB);
            if (mesh_prog_early->mesh_gs_xfb_cull)
                cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_XFB_CULL);
        }
        if (mesh_tess && (mesh_prog->mesh_gs_level_gate == 11u ||
                          mesh_prog->mesh_gs_level_gate == 12u)) {
            int32_t words[4] = {
                (int32_t)(ctx->state.image_units)[1].level,
                (int32_t)(ctx->state.image_units)[2].level, 0, 0};
            mglRenderV2NoteMeshPlain(words);
            cull_flags = (uint16_t)(cull_flags | MGL_PKT_FLAG_MESH_PLAIN);
            const int nimg = mesh_prog->mesh_gs_level_gate == 12u ? 8 : 3;
            for (int iu = 0; iu < nimg; ++iu) {
                Texture *it = (ctx->state.image_units)[iu].tex;
                if (it && mglRenderTextureV2ResourceId(it) == 0u)
                    mglRendererBindTexture(ctx, it);
                uint32_t iid = it ? mglRenderTextureV2ResourceId(it) : 0u;
                if (iid != 0u)
                    mglRenderV2NoteMeshImage(iid);
            }
        }
        /* Packet mode 8 is MGL_PRIM_LINES_ADJACENCY: one input per 4 vertices.
         * Mode 0 is points: one input per vertex, used for a 1-vertex patch. */
        const uint8_t tess_pkt = mesh_in == 4u ? 8u : mesh_in == 1u ? 0u
                                                                    : (uint8_t)GL_TRIANGLES;
        const int v2_owns_draw =
            (mglRenderV2OnlyEnabled() &&
             !has_gs && !has_tcs && !has_tes && (!xfb_capturing || vs_xfb_done) &&
             cmd->mode != GL_PATCHES) || mesh_point || mesh_dyn || mesh_xfb ||
            mesh_tess || native_tess;
        if (v2_owns_draw) {
            if (!indexed) {
                const uint8_t pkt_mode = mesh_tess ? tess_pkt : (uint8_t)cmd->mode;
                (void)mglRecPushDrawFlags(ctx->fe_recorder, ctx->fe_state,
                                          pkt_mode, cull_flags,
                                          (uint32_t)cmd->first,
                                          (uint32_t)cmd->count, inst,
                                          cmd->baseInstance);
            } else {
                uint16_t pkt_flags = cull_flags;
                if (cmd->indexType == GL_UNSIGNED_INT)
                    pkt_flags |= (uint16_t)MGL_PKT_FLAG_INDEX_U32;
                else if (cmd->indexType == GL_UNSIGNED_SHORT)
                    pkt_flags |= (uint16_t)MGL_PKT_FLAG_INDEX_U16;
                else if (cmd->indexType == GL_UNSIGNED_BYTE)
                    pkt_flags |= (uint16_t)MGL_PKT_FLAG_INDEX_U8;
                if ((ctx->caps).primitive_restart ||
                    (ctx->caps).primitive_restart_fixed_index)
                    pkt_flags |= (uint16_t)MGL_PKT_FLAG_PRIMITIVE_RESTART;
                if (cmd->baseInstance != 0u) {
                    mglRenderV2NoteMeshBase(cmd->baseInstance);
                    pkt_flags |= (uint16_t)MGL_PKT_FLAG_MESH_BASE;
                }
                const uint8_t pkt_mode = mesh_tess ? tess_pkt : (uint8_t)cmd->mode;
                (void)mglRecPushDrawIndexed(ctx->fe_recorder, ctx->fe_state,
                                            pkt_mode, pkt_flags,
                                            (uint32_t)cmd->count, inst,
                                            (int32_t)cmd->baseVertex,
                                            (uint32_t)cmd->indexBufferOffset);
            }
            if (vs_xfb_done && ctx->state.transform_feedback &&
                ctx->state.transform_feedback->vs_capture_replay) {
                ctx->state.transform_feedback->vs_capture_replay = GL_FALSE;
                ctx->state.fe_res_gen++;
            }
        }
        if (v2_owns_draw) {
            if ((mesh_dyn || mesh_xfb) && mesh_prog &&
                mesh_prog->mesh_gs_out_prims != 0u) {
                uint32_t ip = (uint32_t)cmd->count;
                if (cmd->mode == GL_LINES)
                    ip /= 2u;
                else if (cmd->mode == GL_LINE_STRIP)
                    ip = ip >= 2u ? ip - 1u : 0u;
                else if (cmd->mode == GL_LINE_LOOP)
                    ip = ip >= 2u ? ip : 0u;
                else if (cmd->mode == GL_TRIANGLES)
                    ip /= 3u;
                else if (cmd->mode == GL_TRIANGLE_STRIP ||
                         cmd->mode == GL_TRIANGLE_FAN)
                    ip = ip >= 3u ? ip - 2u : 0u;
                else if (cmd->mode == GL_LINES_ADJACENCY)
                    ip /= 4u;
                else if (cmd->mode == GL_LINE_STRIP_ADJACENCY)
                    ip = ip >= 4u ? ip - 3u : 0u;
                else if (cmd->mode == GL_TRIANGLES_ADJACENCY)
                    ip /= 6u;
                else if (cmd->mode == GL_TRIANGLE_STRIP_ADJACENCY)
                    ip = ip >= 6u ? (ip - 4u) / 2u : 0u;
                else if (cmd->mode != GL_POINTS)
                    ip = 0u;
                {
                    uint32_t gi = mesh_prog->geometry_invocations
                                      ? mesh_prog->geometry_invocations
                                      : 1u;
                    if (gi > 32u)
                        gi = 32u;
                    ip *= gi;
                }
                if (ip != 0u) {
                    mglRecordActiveGeometryShaderQueryDraw(
                        ctx, (GLuint64)ip * inst,
                        (GLuint64)ip * inst * mesh_prog->mesh_gs_out_prims);
                    if (mesh_dyn && !mesh_xfb)
                        mglRecordActivePrimitiveQueryDraw(
                            ctx,
                            (GLuint64)ip * inst * mesh_prog->mesh_gs_out_prims,
                            0u);
                }
            }
            if (mesh_tess && mesh_prog &&
                (mesh_prog->mesh_gs_out_prims != 0u ||
                 mesh_prog->mesh_gs_level_gate == 3u)) {
                uint32_t patches = (uint32_t)cmd->count / mesh_in;
                if (patches != 0u) {
                    GLuint64 per = mesh_prog->mesh_gs_out_prims;
                    if (mesh_prog->mesh_gs_level_gate == 1u && !tess_fan_emit)
                        per = 0u;
                    if (mesh_prog->mesh_gs_level_gate == 3u && tess_inner_n >= 2)
                        per = (GLuint64)(4 + (tess_inner_n - 1) * (tess_inner_n - 1));
                    else if (mesh_prog->mesh_gs_level_gate == 7u &&
                             tess_iso_lines > 0 && tess_iso_segs > 0)
                        per = (GLuint64)tess_iso_lines * (GLuint64)tess_iso_segs;
                    GLuint64 n = mesh_prog->mesh_gs_level_gate == 9u
                                     ? (GLuint64)inst
                                     : mesh_prog->mesh_gs_level_gate == 10u
                                           ? (GLuint64)inst * (6ull + 2ull * patches)
                                           : (GLuint64)patches * inst * per;
                    GLuint64 w = mesh_prog->mesh_gs_level_gate == 2u ? n : 0u;
                    mglRecordActivePrimitiveQueryDraw(ctx, n, w);
                    if (w != 0u && (ctx->state.transform_feedback))
                        (ctx->state.transform_feedback)->buffer_write_offsets[0] +=
                            w * 2u * 8u;
                }
            }
            if (mesh_prog && mesh_prog->mesh_gs_stream1_prims != 0u &&
                (mesh_dyn || mesh_xfb)) {
                uint32_t ip1 = (uint32_t)cmd->count;
                if (cmd->mode == GL_LINES)
                    ip1 /= 2u;
                else if (cmd->mode == GL_LINE_STRIP)
                    ip1 = ip1 >= 2u ? ip1 - 1u : 0u;
                else if (cmd->mode == GL_LINE_LOOP)
                    ip1 = ip1 >= 2u ? ip1 : 0u;
                else if (cmd->mode == GL_TRIANGLES)
                    ip1 /= 3u;
                else if (cmd->mode == GL_TRIANGLE_STRIP ||
                         cmd->mode == GL_TRIANGLE_FAN)
                    ip1 = ip1 >= 3u ? ip1 - 2u : 0u;
                else if (cmd->mode == GL_LINES_ADJACENCY)
                    ip1 /= 4u;
                else if (cmd->mode == GL_LINE_STRIP_ADJACENCY)
                    ip1 = ip1 >= 4u ? ip1 - 3u : 0u;
                else if (cmd->mode == GL_TRIANGLES_ADJACENCY)
                    ip1 /= 6u;
                else if (cmd->mode == GL_TRIANGLE_STRIP_ADJACENCY)
                    ip1 = ip1 >= 6u ? (ip1 - 4u) / 2u : 0u;
                else if (cmd->mode != GL_POINTS)
                    ip1 = 0u;
                {
                    uint32_t gi = mesh_prog->geometry_invocations
                                      ? mesh_prog->geometry_invocations
                                      : 1u;
                    if (gi > 32u)
                        gi = 32u;
                    ip1 *= gi;
                }
                if (ip1 != 0u) {
                    GLuint64 n1 = (GLuint64)ip1 * inst *
                                  mesh_prog->mesh_gs_stream1_prims;
                    mglRecordActivePrimitiveQueryDrawIndexed(
                        ctx, 1u, n1, xfb_capturing ? n1 : 0u);
                }
            }
            if (mesh_xfb) {
                uint64_t written = mesh_xfb_prims;
                if (mesh_xfb_limit != 0u && mesh_xfb_limit < written)
                    written = mesh_xfb_limit;
                if (mesh_prog_early->mesh_gs_xfb_cull) {
                    mglRenderV2ArmMeshXfbWritten();
                    mglRecorderFlush(ctx->fe_recorder);
                    mglRenderV2Drain();
                    written = mglRenderV2ReadMeshXfbWritten();
                    if (written > mesh_xfb_prims)
                        written = mesh_xfb_prims;
                }
                mglRecordActivePrimitiveQueryDraw(ctx, mesh_xfb_prims, written);
                (ctx->state.transform_feedback)->buffer_write_offsets[0] +=
                    written * mesh_xfb_verts * mesh_prog_early->mesh_gs_xfb_stride;
                if (mesh_prog_early->mesh_gs_xfb_separate)
                    (ctx->state.transform_feedback)->buffer_write_offsets[1] +=
                        written * mesh_xfb_verts * mesh_prog_early->mesh_gs_xfb_stride1;
            }
            /* Legacy batch flush is what marks the attachment GPU-authoritative.
             * GetTexImage otherwise copies the empty CPU level. */
            void *renderer = ctx->platform_renderer_shell;
            const MGLCommandState *cs =
                renderer ? mglRendererCommandStateFor(renderer) : NULL;
            if (cs)
                mglBatchRtMarkCurrentFramebufferDrawAttachments(renderer, ctx);
            return;
        }
    }

    /* Pure-v2 general Geometry Shader compute-expansion path (handles all GS
     * shaders not matched by the narrow mesh_point / mesh_dyn / mesh_xfb fast
     * paths, including XFB, adjacency, strips/loops/fans, viewport array, and
     * arbitrary GS resources). */
    if (has_gs && !has_tcs && !has_tes && mglRenderV2PacketPathEnabled() &&
        ctx->fe_state) {
        Program *gs_prog = mono ? mono : (pp ? pp->stage_programs[_GEOMETRY_SHADER] : NULL);
        Program *fs_prog = mono ? mono : (pp ? pp->stage_programs[_FRAGMENT_SHADER] : NULL);
        if (gs_prog && vs) {
            if (!ctx->caps.rasterizer_discard) {
                mglV2TakePendingClear(ctx);
            }
            mglContextSyncFeBlocks(
                ctx,
                (1u << MGL_BLK_RASTER) | (1u << MGL_BLK_DEPTH_STENCIL) |
                (1u << MGL_BLK_BLEND) | (1u << MGL_BLK_VIEWPORT) |
                (1u << MGL_BLK_VERTEX_INPUT) | (1u << MGL_BLK_PROGRAM) |
                (1u << MGL_BLK_RESOURCES) | (1u << MGL_BLK_UNIFORMS) |
                (1u << MGL_BLK_FRAMEBUFFER) | (1u << MGL_BLK_MISC));
            if (ctx->fe_recorder) mglRecorderFlush(ctx->fe_recorder);
            const MGLV2ExpansionBlocks gs_blocks = {
                .vertex_input = &ctx->fe_state->vertex_input,
                .resources = &ctx->fe_state->resources,
                .uniforms = &ctx->fe_state->uniforms,
                .program = &ctx->fe_state->program,
                .framebuffer = &ctx->fe_state->framebuffer,
                .blend = &ctx->fe_state->blend,
                .raster = &ctx->fe_state->raster,
                .depth_stencil = &ctx->fe_state->depth_stencil,
                .viewport = &ctx->fe_state->viewport,
                .misc = &ctx->fe_state->misc,
            };
            const uint32_t gs_inst = instanced ? (uint32_t)cmd->instanceCount : 1u;
            if (mglRenderV2ExecuteGeneralGs(
                    ctx, &gs_blocks, vs, gs_prog, fs_prog, NULL,
                    (uint32_t)cmd->mode, (int32_t)cmd->first, (int32_t)cmd->count,
                    indexed ? 1u : 0u, (uint32_t)cmd->indexType,
                    (uint64_t)cmd->indexBufferOffset, (int32_t)cmd->baseVertex,
                    gs_inst, cmd->baseInstance,
                    NULL, 0u, 0u, 0u)) {
                void *renderer = ctx->platform_renderer_shell;
                const MGLCommandState *cs =
                    renderer ? mglRendererCommandStateFor(renderer) : NULL;
                if (cs && !ctx->caps.rasterizer_discard)
                    mglBatchRtMarkCurrentFramebufferDrawAttachments(renderer, ctx);
                return;
            }
        }
    }

    /* Pure-v2 general Tessellation path (VS capture -> optional TCS compute ->
     * native post-tessellation / TES render-vertex / TES compute + optional
     * XFB or direct Tess -> AIR Mesh GS handoff). */
    if (has_tes && cmd->mode == GL_PATCHES && mglRenderV2PacketPathEnabled() &&
        ctx->fe_state) {
        Program *tcs_prog = mono ? mono : (pp ? pp->stage_programs[_TESS_CONTROL_SHADER] : NULL);
        Program *tes_prog = mono ? mono : (pp ? pp->stage_programs[_TESS_EVALUATION_SHADER] : NULL);
        Program *gs_prog = mono ? mono : (pp ? pp->stage_programs[_GEOMETRY_SHADER] : NULL);
        Program *fs_prog = mono ? mono : (pp ? pp->stage_programs[_FRAGMENT_SHADER] : NULL);
        if (tes_prog && vs) {
            if (!ctx->caps.rasterizer_discard) {
                mglV2TakePendingClear(ctx);
            }
            mglContextSyncFeBlocks(
                ctx,
                (1u << MGL_BLK_RASTER) | (1u << MGL_BLK_DEPTH_STENCIL) |
                (1u << MGL_BLK_BLEND) | (1u << MGL_BLK_VIEWPORT) |
                (1u << MGL_BLK_VERTEX_INPUT) | (1u << MGL_BLK_PROGRAM) |
                (1u << MGL_BLK_RESOURCES) | (1u << MGL_BLK_UNIFORMS) |
                (1u << MGL_BLK_FRAMEBUFFER) | (1u << MGL_BLK_MISC));
            if (ctx->fe_recorder) mglRecorderFlush(ctx->fe_recorder);
            const MGLV2ExpansionBlocks tess_blocks = {
                .vertex_input = &ctx->fe_state->vertex_input,
                .resources = &ctx->fe_state->resources,
                .uniforms = &ctx->fe_state->uniforms,
                .program = &ctx->fe_state->program,
                .framebuffer = &ctx->fe_state->framebuffer,
                .blend = &ctx->fe_state->blend,
                .raster = &ctx->fe_state->raster,
                .depth_stencil = &ctx->fe_state->depth_stencil,
                .viewport = &ctx->fe_state->viewport,
                .misc = &ctx->fe_state->misc,
            };
            const uint32_t tess_inst = instanced ? (uint32_t)cmd->instanceCount : 1u;
            const uint32_t pv = (ctx->state.var).patch_vertices > 0
                ? (uint32_t)(ctx->state.var).patch_vertices : 3u;
            if (mglRenderV2ExecuteGeneralTess(
                    ctx, &tess_blocks, vs,
                    has_tcs ? tcs_prog : NULL,
                    tes_prog,
                    has_gs ? gs_prog : NULL,
                    fs_prog,
                    (int32_t)cmd->first, (int32_t)cmd->count,
                    indexed ? 1u : 0u, (uint32_t)cmd->indexType,
                    (uint64_t)cmd->indexBufferOffset, (int32_t)cmd->baseVertex,
                    tess_inst, cmd->baseInstance, pv,
                    (ctx->state.var).patch_default_outer_level,
                    (ctx->state.var).patch_default_inner_level)) {
                void *renderer = ctx->platform_renderer_shell;
                const MGLCommandState *cs =
                    renderer ? mglRendererCommandStateFor(renderer) : NULL;
                if (cs && !ctx->caps.rasterizer_discard)
                    mglBatchRtMarkCurrentFramebufferDrawAttachments(renderer, ctx);
                return;
            }
        }
    }

    /* All live draw paths (standard, instanced, multi-draw, indirect,
     * cull-distance, VS-only XFB, Mesh GS, General GS, Mesh/Native Tessellation)
     * execute on the v2 packet engine above. If an unsupported combination reaches
     * here, validate vertex stage presence and drop cleanly. */
    if (has_gs || cmd->mode == GL_PATCHES) {
        const int hasProgram = (mono != NULL || pp != NULL) ? 1 : 0;
        const int hasVs = (mono && mono->shader_slots[_VERTEX_SHADER]) ||
                          (pp && pp->stage_programs[_VERTEX_SHADER]) ? 1 : 0;
        (void)mglFeValidateVertexStagePresent(ctx ? ctx->fe_state : NULL,
                                              hasProgram, hasVs,
                                              mglDrawFeErrorSink, ctx);
    }
}

/* Front door for every non-indirect draw.  GL_QUADS is a compatibility-profile
 * mode that the core profile removed; with MGL_COMPAT_QUADS=1 it is rewritten
 * into an indexed triangle list before the core validator ever sees it, so the
 * spec-faithful `check_draw_modes` path stays untouched for every other mode. */
static void mglDrawDispatch(GLMContext ctx, const MGLDrawCommand *cmd)
{
    MGLDrawCommand expanded;

    /* The entry points hand QUADS straight here, so the quirk flag has to be
     * honoured on this path: with the flag off the command falls through to
     * the core validator, which raises GL_INVALID_ENUM exactly as a
     * core-profile context must. */
    if (cmd->mode == GL_QUADS && mglCompatQuadsEnabled()) {
        if (!mglExpandQuadsCommand(ctx, cmd, &expanded)) {
            return;
        }
        mglDrawDispatchCore(ctx, &expanded);
        return;
    }
    mglDrawDispatchCore(ctx, cmd);
}


void mglDrawArrays(GLMContext ctx, GLenum mode, GLint first, GLsizei count)
{
    MGLDrawCommand cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.type          = MGL_CMD_DRAW_ARRAYS;
    cmd.mode          = mode;
    cmd.first         = first;
    cmd.count         = count;
    cmd.instanceCount = 1;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawElements(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices)
{
    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.instanceCount     = 1;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawRangeElements(GLMContext ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices)
{
    /* GL 4.6 §10.3.7: indices outside [start, end] are undefined; keep the
     * span on the command so attrib/read tracking can use it (AUDIT-034). */
    if (end < start) { ERROR_RETURN(GL_INVALID_VALUE); return; }

    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.instanceCount     = 1;
    cmd.range_start       = start;
    cmd.range_end         = end;
    cmd.has_index_range   = 1u;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawArraysInstanced(GLMContext ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount)
{
    MGLDrawCommand cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.type          = MGL_CMD_DRAW_ARRAYS_INSTANCED;
    cmd.mode          = mode;
    cmd.first         = first;
    cmd.count         = count;
    cmd.instanceCount = instancecount;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawElementsInstanced(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount)
{
    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS_INSTANCED;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.instanceCount     = instancecount;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawElementsBaseVertex(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLint basevertex)
{
    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.baseVertex        = basevertex;
    cmd.instanceCount     = 1;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawRangeElementsBaseVertex(GLMContext ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices, GLint basevertex)
{
    if (end < start) { ERROR_RETURN(GL_INVALID_VALUE); return; }

    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.baseVertex        = basevertex;
    cmd.instanceCount     = 1;
    cmd.range_start       = start;
    cmd.range_end         = end;
    cmd.has_index_range   = 1u;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawElementsInstancedBaseVertex(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex)
{
    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.instanceCount     = instancecount;
    cmd.baseVertex        = basevertex;
    mglDrawDispatch(ctx, &cmd);
}

static int mglV2OnlyExpandMeshDynIndirect(GLMContext ctx, GLenum mode, GLenum type,
                                          const void *indirect, GLsizei drawcount,
                                          GLsizei stride, int arrays);

static bool mglCanUseV2IndirectDraw(GLMContext ctx, GLenum mode, GLenum type,
                                    bool indexed, bool is_multi)
{
    if (!ctx || !ctx->fe_recorder || !ctx->fe_state) return false;
    switch (mode) {
        case GL_POINTS:
        case GL_LINES:
        case GL_LINE_STRIP:
        case GL_TRIANGLES:
        case GL_TRIANGLE_STRIP:
            break;
        default:
            return false;
    }
    if (indexed && type != GL_UNSIGNED_SHORT && type != GL_UNSIGNED_INT) {
        return false;
    }
    Program *mono = ctx->state.program;
    ProgramPipeline *pp = (!mono && ctx->state.program_name == 0u)
                              ? ctx->state.program_pipeline
                              : NULL;
    const bool has_gs = (mono && mono->shader_slots[_GEOMETRY_SHADER]) ||
                        (pp && pp->stage_programs[_GEOMETRY_SHADER]);
    const bool has_tcs = (mono && mono->shader_slots[_TESS_CONTROL_SHADER]) ||
                         (pp && pp->stage_programs[_TESS_CONTROL_SHADER]);
    const bool has_tes = (mono && mono->shader_slots[_TESS_EVALUATION_SHADER]) ||
                         (pp && pp->stage_programs[_TESS_EVALUATION_SHADER]);
    const bool xfb_capturing = (ctx->state.transform_feedback != NULL &&
                                ctx->state.transform_feedback->active &&
                                !ctx->state.transform_feedback->paused);
    if (has_gs || has_tcs || has_tes || xfb_capturing) return false;
    if (mglV2UsesCullDistance(ctx)) return false;
    Program *vs_prog = mono ? mono : (pp ? pp->stage_programs[_VERTEX_SHADER] : NULL);
    if (indexed && vs_prog && vs_prog->uses_base_vertex) return false;
    if (indexed && ((ctx->caps).primitive_restart ||
                    (ctx->caps).primitive_restart_fixed_index)) {
        return false;
    }
    (void)is_multi;
    return true;
}

static void mglV2ExpandIndirectViaCore(GLMContext ctx, GLenum mode, GLenum type,
                                       const void *indirect, GLsizei drawcount,
                                       GLsizei stride, bool indexed)
{
    if (!ctx || drawcount <= 0) return;
    if (ctx->fe_recorder) {
        mglRecorderFlush(ctx->fe_recorder);
        mglRenderV2Drain();
    }
    Buffer *buf = ctx->state.buffers[_DRAW_INDIRECT_BUFFER];
    if (!buf || !buf->data.buffer_data) return;
    const GLsizeiptr commandSize =
        indexed ? (GLsizeiptr)sizeof(DrawElementsIndirectCommand)
                : (GLsizeiptr)sizeof(DrawArraysIndirectCommand);
    const GLsizeiptr commandStride = stride ? (GLsizeiptr)stride : commandSize;
    const uint8_t *base =
        (const uint8_t *)buf->data.buffer_data + (intptr_t)indirect;
    Buffer *elementBuffer =
        indexed ? ((ctx->state.vao) ? (ctx->state.vao)->element_array.buffer : NULL)
                : NULL;
    const GLint saved_draw_id = ctx->shader_draw_id;
    for (GLsizei i = 0; i < drawcount; i++) {
        const uint8_t *raw = base + (GLsizeiptr)i * commandStride;
        MGLDrawCommand cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.mode = mode;
        if (!indexed) {
            const DrawArraysIndirectCommand *c =
                (const DrawArraysIndirectCommand *)(const void *)raw;
            if (c->count == 0u || c->instanceCount == 0u) continue;
            cmd.type = MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE;
            cmd.first = (GLint)c->first;
            cmd.count = (GLsizei)c->count;
            cmd.instanceCount = (GLsizei)c->instanceCount;
            cmd.baseInstance = c->baseInstance;
        } else {
            const DrawElementsIndirectCommand *c =
                (const DrawElementsIndirectCommand *)(const void *)raw;
            if (c->count == 0u || c->instanceCount == 0u) continue;
            GLsizei elem = 1;
            if (type == GL_UNSIGNED_INT) elem = 4;
            else if (type == GL_UNSIGNED_SHORT) elem = 2;
            cmd.type = MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE;
            cmd.count = (GLsizei)c->count;
            cmd.indexType = type;
            cmd.instanceCount = (GLsizei)c->instanceCount;
            cmd.baseVertex = c->baseVertex;
            cmd.baseInstance = c->baseInstance;
            cmd.indexBufferOffset = c->first * (GLuint)elem;
            cmd.element_buffer_name = elementBuffer ? elementBuffer->name : 0u;
        }
        ctx->shader_draw_id = (GLint)i;
        mglDrawDispatchCore(ctx, &cmd);
    }
    ctx->shader_draw_id = saved_draw_id;
}

static void mglMarkV2FramebufferDrawWritten(GLMContext ctx)
{
    void *renderer = ctx ? ctx->platform_renderer_shell : NULL;
    const MGLCommandState *cs =
        renderer ? mglRendererCommandStateFor(renderer) : NULL;
    if (cs) {
        mglBatchRtMarkCurrentFramebufferDrawAttachments(renderer, ctx);
    }
}

static const uint32_t kMglV2AllRenderBlocksMask =
    (1u << MGL_BLK_RASTER) | (1u << MGL_BLK_DEPTH_STENCIL) |
    (1u << MGL_BLK_BLEND) | (1u << MGL_BLK_VIEWPORT) |
    (1u << MGL_BLK_VERTEX_INPUT) | (1u << MGL_BLK_PROGRAM) |
    (1u << MGL_BLK_RESOURCES) | (1u << MGL_BLK_UNIFORMS) |
    (1u << MGL_BLK_FRAMEBUFFER) | (1u << MGL_BLK_MISC);

static bool mglTryV2IndirectDraw(GLMContext ctx, GLenum mode, GLenum type,
                                 const void *indirect, GLsizei drawcount,
                                 GLsizei stride, bool indexed)
{
    if (drawcount <= 0) return true;
    if (!mglCanUseV2IndirectDraw(ctx, mode, type, indexed, drawcount > 1)) {
        return false;
    }
    Buffer *ibuf = ctx->state.buffers[_DRAW_INDIRECT_BUFFER];
    const uint32_t rid = ibuf ? mglRenderBufferEnsureV2ResourceId(ibuf)
                              : MGL_RESOURCE_ID_INVALID;
    if (rid == MGL_RESOURCE_ID_INVALID) return false;

    mglContextSyncFeBlocks(ctx, kMglV2AllRenderBlocksMask);
    mglV2TakePendingClear(ctx);

    uint16_t pkt_flags = 0u;
    if (indexed) {
        pkt_flags |= (type == GL_UNSIGNED_INT) ? (uint16_t)MGL_PKT_FLAG_INDEX_U32
                                               : (uint16_t)MGL_PKT_FLAG_INDEX_U16;
        if (ctx->caps.primitive_restart || ctx->caps.primitive_restart_fixed_index) {
            pkt_flags |= (uint16_t)MGL_PKT_FLAG_PRIMITIVE_RESTART;
        }
    }
    const uintptr_t base_off = (uintptr_t)indirect;
    const uint32_t elem_stride =
        (stride > 0)
            ? (uint32_t)stride
            : (uint32_t)(indexed ? sizeof(DrawElementsIndirectCommand)
                                 : sizeof(DrawArraysIndirectCommand));
    for (GLsizei d = 0; d < drawcount; d++) {
        (void)mglRecPushDrawIndirectWithId(ctx->fe_recorder, ctx->fe_state,
                                           (uint8_t)mode, pkt_flags,
                                           (MGLResourceId)rid,
                                           (uint32_t)(base_off + (uintptr_t)d * elem_stride),
                                           indexed, (uint32_t)d);
    }
    mglMarkV2FramebufferDrawWritten(ctx);
    return true;
}

void mglDrawArraysIndirect(GLMContext ctx, GLenum mode, const void *indirect)
{
    mglTraceLogExternal("DRAW_ARRAYS_INDIRECT_FRONTEND_ENTRY mode=0x%x indirect=%p program=%u",
                        (unsigned)mode, indirect, (unsigned)mglTraceDrawProgram(ctx));

    if (!check_draw_modes(mode)) {
        mglTraceLogExternal("DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=bad_mode mode=0x%x program=%u",
                            (unsigned)mode, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    if (!mglValidateDrawIndirectCommands(ctx,
                                         "DRAW_ARRAYS_INDIRECT_FRONTEND",
                                         indirect,
                                         1,
                                         0,
                                         (GLsizeiptr)sizeof(DrawArraysIndirectCommand))) {
        return;
    }

    /* GL 4.6 §9.4.4 / §10.4: incomplete draw framebuffer. */
    if (!mglValidateDrawFramebuffer(ctx)) {
        mglTraceLogExternal("DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=incomplete_fbo program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }

    if(validate_vao(ctx, false) == false)
    {
        mglTraceLogExternal("DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=validate_vao program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (!validate_program(ctx, mode)) {
        mglTraceLogExternal("DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=validate_program program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (mglV2OnlyExpandMeshDynIndirect(ctx, mode, 0, indirect, 1, 0, 1))
        return;
    if (mglSkipOrRecordConditionalDraw(ctx)) {
        mglTraceLogExternal("DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=conditional_render program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }
    if (mglTryV2IndirectDraw(ctx, mode, 0, indirect, 1, 0, false)) {
        mglRecordPipelineStatsFromIndirect(ctx, mode, indirect, 1, 0, true);
        return;
    }
    mglV2ExpandIndirectViaCore(ctx, mode, 0, indirect, 1, 0, false);
}

void mglDrawElementsIndirect(GLMContext ctx, GLenum mode, GLenum type, const void *indirect)
{
    mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_ENTRY mode=0x%x type=0x%x indirect=%p program=%u",
                        (unsigned)mode, (unsigned)type, indirect, (unsigned)mglTraceDrawProgram(ctx));

    if (!check_draw_modes(mode)) {
        mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=bad_mode mode=0x%x program=%u",
                            (unsigned)mode, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    if (!mglValidateDrawIndirectCommands(ctx,
                                         "DRAW_ELEMENTS_INDIRECT_FRONTEND",
                                         indirect,
                                         1,
                                         0,
                                         (GLsizeiptr)sizeof(DrawElementsIndirectCommand))) {
        return;
    }

    if (!check_element_type(type)) {
        mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=bad_type type=0x%x program=%u",
                            (unsigned)type, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    if (should_skip_indexed_draw_no_element_buffer(ctx, __func__)) {
        mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=no_element_buffer program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }

    /* GL 4.6 §9.4.4 / §10.4: incomplete draw framebuffer. */
    if (!mglValidateDrawFramebuffer(ctx)) {
        mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=incomplete_fbo program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }

    if(validate_vao(ctx, true) == false)
    {
        mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=validate_vao program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (!validate_program(ctx, mode)) {
        mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=validate_program program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (mglV2OnlyExpandMeshDynIndirect(ctx, mode, type, indirect, 1, 0, 0))
        return;
    if (mglSkipOrRecordConditionalDraw(ctx)) {
        mglTraceLogExternal("DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=conditional_render program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }
    if (mglTryV2IndirectDraw(ctx, mode, type, indirect, 1, 0, true)) {
        mglRecordPipelineStatsFromIndirect(ctx, mode, indirect, 1, 0, false);
        return;
    }
    mglV2ExpandIndirectViaCore(ctx, mode, type, indirect, 1, 0, true);
}

void mglDrawArraysInstancedBaseInstance(GLMContext ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount, GLuint baseinstance)
{
    MGLDrawCommand cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.type          = MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE;
    cmd.mode          = mode;
    cmd.first         = first;
    cmd.count         = count;
    cmd.instanceCount = instancecount;
    cmd.baseInstance  = baseinstance;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawElementsInstancedBaseInstance(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLuint baseinstance)
{
    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_INSTANCE;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.instanceCount     = instancecount;
    cmd.baseInstance      = baseinstance;
    mglDrawDispatch(ctx, &cmd);
}

void mglDrawElementsInstancedBaseVertexBaseInstance(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex, GLuint baseinstance)
{
    MGLDrawCommand cmd;
    if (!mglEnsureElementBufferForDraw(ctx, count, type, &indices)) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.type              = MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE;
    cmd.mode              = mode;
    cmd.count             = count;
    cmd.indexType         = type;
    cmd.indexBufferOffset = (GLuint)(uintptr_t)indices;
    cmd.element_buffer_name = mglCurrentElementBufferName(ctx, __func__);
    cmd.instanceCount     = instancecount;
    cmd.baseVertex        = basevertex;
    cmd.baseInstance      = baseinstance;
    mglDrawDispatch(ctx, &cmd);
}

/* MultiDraw's defer path records sub-draws into a batch whose replay skips
 * VS-only XFB capture (same gate as mglDrawDispatch's xfbImmediate). */
static bool mglMultiDrawNeedsXfbImmediate(GLMContext ctx)
{
    if (!(ctx->state.transform_feedback) || !(ctx->state.transform_feedback)->active ||
        (ctx->state.transform_feedback)->paused) {
        return false;
    }
    Program *vs_prog = (ctx->state.program_pipeline)
                           ? (ctx->state.program_pipeline)->stage_programs[_VERTEX_SHADER]
                           : ((ctx->state.program_name) != 0u ? (ctx->state.program) : NULL);
    return mglXfbVsOnlyEligible(vs_prog);
}

/* v2-only has no multi-draw cull capture. Replay each sub-draw as its own
 * packet so the capture buffer matches that draw. */
static int mglV2OnlyExpandCullArrays(GLMContext ctx, GLenum mode,
                                     const GLint *first, const GLsizei *count,
                                     GLsizei drawcount)
{
    if (!mglRenderV2OnlyEnabled() || !mglV2UsesCullDistance(ctx))
        return 0;
    for (GLsizei i = 0; i < drawcount; i++) {
        if (count[i] == 0)
            continue;
        MGLDrawCommand cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.type = MGL_CMD_DRAW_ARRAYS;
        cmd.mode = mode;
        cmd.first = first[i];
        cmd.count = count[i];
        cmd.instanceCount = 1;
        mglDrawDispatchCore(ctx, &cmd);
    }
    return 1;
}

static int mglV2OnlyExpandCullIndirect(GLMContext ctx, GLenum mode, GLenum type,
                                       const void *indirect, GLsizei drawcount,
                                       GLsizei stride, int arrays)
{
    Buffer *buf;
    const uint8_t *base;
    GLsizeiptr commandSize;
    GLsizeiptr commandStride;
    GLsizei i;

    if (!mglRenderV2OnlyEnabled() || !mglV2UsesCullDistance(ctx))
        return 0;
    buf = (ctx->state.buffers[_DRAW_INDIRECT_BUFFER]);
    if (!buf || !buf->data.buffer_data)
        return 0;
    commandSize = arrays ? (GLsizeiptr)sizeof(DrawArraysIndirectCommand)
                         : (GLsizeiptr)sizeof(DrawElementsIndirectCommand);
    commandStride = stride ? (GLsizeiptr)stride : commandSize;
    base = (const uint8_t *)buf->data.buffer_data + (intptr_t)indirect;
    for (i = 0; i < drawcount; i++) {
        const uint8_t *raw = base + (GLsizeiptr)i * commandStride;
        MGLDrawCommand cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.mode = mode;
        if (arrays) {
            const DrawArraysIndirectCommand *c =
                (const DrawArraysIndirectCommand *)(const void *)raw;
            if (c->count == 0u || c->instanceCount == 0u)
                continue;
            cmd.type = MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE;
            cmd.first = (GLint)c->first;
            cmd.count = (GLsizei)c->count;
            cmd.instanceCount = (GLsizei)c->instanceCount;
            cmd.baseInstance = c->baseInstance;
        } else {
            const DrawElementsIndirectCommand *c =
                (const DrawElementsIndirectCommand *)(const void *)raw;
            GLsizei elem = 1;
            if (c->count == 0u || c->instanceCount == 0u)
                continue;
            if (type == GL_UNSIGNED_INT)
                elem = 4;
            else if (type == GL_UNSIGNED_SHORT)
                elem = 2;
            cmd.type = MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE;
            cmd.count = (GLsizei)c->count;
            cmd.indexType = type;
            cmd.instanceCount = (GLsizei)c->instanceCount;
            cmd.baseVertex = c->baseVertex;
            cmd.baseInstance = c->baseInstance;
            cmd.indexBufferOffset = c->first * (GLuint)elem;
        }
        mglDrawDispatchCore(ctx, &cmd);
    }
    return 1;
}

/* Runtime mesh GS for points, lines, or triangles in. Indirect and
 * multi-draw stay on Compute GS unless the CPU can see every command. */
static int mglMeshDynPointsDraw(GLMContext ctx, GLenum mode)
{
    Program *mono;
    ProgramPipeline *pp;
    Program *prog;
    int has_gs = 0;
    int has_tcs = 0;
    int has_tes = 0;

    if (!mglRenderV2OnlyEnabled() || !ctx)
        return 0;
    if ((ctx->state.transform_feedback) && (ctx->state.transform_feedback)->active &&
        !(ctx->state.transform_feedback)->paused)
        return 0;
    mono = (ctx->state.program);
    pp = (!mono && (ctx->state.program_name) == 0u) ? (ctx->state.program_pipeline) : NULL;
    prog = mono;
    if (mono) {
        has_gs = mono->shader_slots[_GEOMETRY_SHADER] != NULL;
        has_tcs = mono->shader_slots[_TESS_CONTROL_SHADER] != NULL;
        has_tes = mono->shader_slots[_TESS_EVALUATION_SHADER] != NULL;
    } else if (pp) {
        Program *gs = pp->stage_programs[_GEOMETRY_SHADER];
        Program *tcs = pp->stage_programs[_TESS_CONTROL_SHADER];
        Program *tes = pp->stage_programs[_TESS_EVALUATION_SHADER];
        prog = gs;
        has_gs = gs && gs->shader_slots[_GEOMETRY_SHADER];
        has_tcs = tcs && tcs->shader_slots[_TESS_CONTROL_SHADER];
        has_tes = tes && tes->shader_slots[_TESS_EVALUATION_SHADER];
    }
    return prog && prog->mesh_gs_dynamic && has_gs && !has_tcs && !has_tes &&
           mglDrawGsInputModeAccepts(prog->geometry_input_type, mode);
}

/* Closed tessellation shapes already lowered to mesh. Multi-draw and
 * indirect replay each sub-draw through the mesh gate. */
static int mglMeshTessPatchDraw(GLMContext ctx, GLenum mode)
{
    Program *mono;
    ProgramPipeline *pp;
    Program *prog;
    int has_gs = 0;
    int has_tes = 0;

    if (!mglRenderV2OnlyEnabled() || !ctx || mode != GL_PATCHES)
        return 0;
    if ((ctx->state.transform_feedback) && (ctx->state.transform_feedback)->active &&
        !(ctx->state.transform_feedback)->paused)
        return 0;
    mono = (ctx->state.program);
    pp = (!mono && (ctx->state.program_name) == 0u) ? (ctx->state.program_pipeline) : NULL;
    prog = mono;
    if (mono) {
        has_gs = mono->shader_slots[_GEOMETRY_SHADER] != NULL;
        has_tes = mono->shader_slots[_TESS_EVALUATION_SHADER] != NULL;
    } else if (pp) {
        Program *gs = pp->stage_programs[_GEOMETRY_SHADER];
        Program *tes = pp->stage_programs[_TESS_EVALUATION_SHADER];
        prog = tes ? tes : gs;
        has_gs = gs && gs->shader_slots[_GEOMETRY_SHADER];
        has_tes = tes && tes->shader_slots[_TESS_EVALUATION_SHADER];
    }
    return prog && prog->mesh_gs_tess && has_tes && !has_gs;
}

static int mglV2OnlyExpandMeshDynIndirect(GLMContext ctx, GLenum mode, GLenum type,
                                          const void *indirect, GLsizei drawcount,
                                          GLsizei stride, int arrays)
{
    Buffer *buf;
    const uint8_t *base;
    GLsizeiptr commandSize;
    GLsizeiptr commandStride;
    GLsizei i;

    if (!mglMeshDynPointsDraw(ctx, mode) && !mglMeshTessPatchDraw(ctx, mode))
        return 0;
    buf = (ctx->state.buffers[_DRAW_INDIRECT_BUFFER]);
    if (!buf || !buf->data.buffer_data)
        return 0;
    commandSize = arrays ? (GLsizeiptr)sizeof(DrawArraysIndirectCommand)
                         : (GLsizeiptr)sizeof(DrawElementsIndirectCommand);
    commandStride = stride ? (GLsizeiptr)stride : commandSize;
    base = (const uint8_t *)buf->data.buffer_data + (intptr_t)indirect;
    for (i = 0; i < drawcount; i++) {
        const uint8_t *raw = base + (GLsizeiptr)i * commandStride;
        MGLDrawCommand cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.mode = mode;
        if (arrays) {
            const DrawArraysIndirectCommand *c =
                (const DrawArraysIndirectCommand *)(const void *)raw;
            if (c->count == 0u || c->instanceCount == 0u)
                continue;
            cmd.type = MGL_CMD_DRAW_ARRAYS_INSTANCED_BASE_INSTANCE;
            cmd.first = (GLint)c->first;
            cmd.count = (GLsizei)c->count;
            cmd.instanceCount = (GLsizei)c->instanceCount;
            cmd.baseInstance = c->baseInstance;
        } else {
            const DrawElementsIndirectCommand *c =
                (const DrawElementsIndirectCommand *)(const void *)raw;
            GLsizei elem = 1;
            Buffer *elementBuffer;
            if (c->count == 0u || c->instanceCount == 0u)
                continue;
            if (type == GL_UNSIGNED_INT)
                elem = 4;
            else if (type == GL_UNSIGNED_SHORT)
                elem = 2;
            cmd.type = MGL_CMD_DRAW_ELEMENTS_INSTANCED_BASE_VERTEX_BASE_INSTANCE;
            cmd.count = (GLsizei)c->count;
            cmd.indexType = type;
            cmd.instanceCount = (GLsizei)c->instanceCount;
            cmd.baseVertex = c->baseVertex;
            cmd.baseInstance = c->baseInstance;
            cmd.indexBufferOffset = c->first * (GLuint)elem;
            elementBuffer = mglCurrentElementBuffer(ctx, "mglV2OnlyExpandMeshDynIndirect");
            cmd.element_buffer_name = elementBuffer ? elementBuffer->name : 0u;
        }
        mglDrawDispatchCore(ctx, &cmd);
    }
    return 1;
}

static int mglV2OnlyExpandMeshDynArrays(GLMContext ctx, GLenum mode,
                                        const GLint *first, const GLsizei *count,
                                        GLsizei drawcount)
{
    GLsizei i;
    if (!mglMeshDynPointsDraw(ctx, mode) && !mglMeshTessPatchDraw(ctx, mode))
        return 0;
    for (i = 0; i < drawcount; i++) {
        MGLDrawCommand cmd;
        if (count[i] == 0)
            continue;
        memset(&cmd, 0, sizeof(cmd));
        cmd.type = MGL_CMD_DRAW_ARRAYS;
        cmd.mode = mode;
        cmd.first = first[i];
        cmd.count = count[i];
        cmd.instanceCount = 1;
        mglDrawDispatchCore(ctx, &cmd);
    }
    return 1;
}

static int mglV2OnlyExpandMeshDynElements(GLMContext ctx, GLenum mode,
                                          const GLsizei *count, GLenum type,
                                          const void *const *indices,
                                          GLsizei drawcount,
                                          const GLint *basevertex)
{
    Buffer *elementBuffer;
    GLsizei i;
    if (!mglMeshDynPointsDraw(ctx, mode) && !mglMeshTessPatchDraw(ctx, mode))
        return 0;
    elementBuffer = mglCurrentElementBuffer(ctx, "mglV2OnlyExpandMeshDynElements");
    for (i = 0; i < drawcount; i++) {
        MGLDrawCommand cmd;
        GLint base = basevertex ? basevertex[i] : 0;
        if (count[i] == 0)
            continue;
        memset(&cmd, 0, sizeof(cmd));
        cmd.type = base ? MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX
                        : MGL_CMD_DRAW_ELEMENTS;
        cmd.mode = mode;
        cmd.count = count[i];
        cmd.indexType = type;
        cmd.indexBufferOffset = (GLuint)(uintptr_t)indices[i];
        cmd.element_buffer_name = elementBuffer ? elementBuffer->name : 0u;
        cmd.instanceCount = 1;
        cmd.baseVertex = base;
        mglDrawDispatchCore(ctx, &cmd);
    }
    return 1;
}

static bool mglMultiDrawNeedsImmediateHost(GLMContext ctx, GLenum mode)
{
    if (!ctx) return true;
    if (mode == GL_PATCHES || mglCurrentExpandedGeometryDrawProgram(ctx) ||
        mglMultiDrawNeedsXfbImmediate(ctx)) {
        return true;
    }
    Program *tcs = mglResolveProgramForStageFromState(ctx, _TESS_CONTROL_SHADER);
    Program *tes = mglResolveProgramForStageFromState(ctx, _TESS_EVALUATION_SHADER);
    if ((tcs && tcs->shader_slots[_TESS_CONTROL_SHADER]) ||
        (tes && tes->shader_slots[_TESS_EVALUATION_SHADER])) {
        return true;
    }
    return false;
}

void mglMultiDrawArrays(GLMContext ctx, GLenum mode, const GLint *first, const GLsizei *count, GLsizei drawcount)
{
    ERROR_CHECK_RETURN(check_draw_modes(mode), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(drawcount >= 0, GL_INVALID_VALUE);
    if (drawcount == 0) return;
    ERROR_CHECK_RETURN(first != NULL && count != NULL, GL_INVALID_VALUE);
    for (GLsizei i = 0; i < drawcount; i++)
    {
        ERROR_CHECK_RETURN(first[i] >= 0, GL_INVALID_VALUE);
        ERROR_CHECK_RETURN(count[i] >= 0, GL_INVALID_VALUE);
    }

    /* GL 4.6 §9.4.4 / §10.4: incomplete draw framebuffer. */
    if (!mglValidateDrawFramebuffer(ctx))
        return;

    if (mglV2OnlyExpandCullArrays(ctx, mode, first, count, drawcount))
        return;

    if(validate_vao(ctx, false) == false)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    ERROR_CHECK_RETURN(validate_program(ctx, mode), GL_INVALID_OPERATION);

    if (mglV2OnlyExpandMeshDynArrays(ctx, mode, first, count, drawcount))
        return;

    if (mglMultiDrawNeedsXfbImmediate(ctx)) {
        for (GLsizei i = 0; i < drawcount; i++) {
            if (count[i] <= 0) continue;
            MGLDrawCommand cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.type = MGL_CMD_DRAW_ARRAYS;
            cmd.mode = mode;
            cmd.first = first[i];
            cmd.count = count[i];
            cmd.instanceCount = 1;
            mglDrawDispatchCore(ctx, &cmd);
        }
        return;
    }

    if (!mglMultiDrawNeedsImmediateHost(ctx, mode) &&
        ctx->fe_recorder && ctx->fe_state) {
        mglContextSyncFeBlocks(ctx,
                               (1u << MGL_BLK_VERTEX_INPUT) |
                               (1u << MGL_BLK_PROGRAM) |
                               (1u << MGL_BLK_FRAMEBUFFER) |
                               (1u << MGL_BLK_RESOURCES) |
                               (1u << MGL_BLK_UNIFORMS) |
                               (1u << MGL_BLK_MISC));
        MGLPayloadMultiDraw stack_items[64];
        MGLPayloadMultiDraw *items =
            (drawcount <= 64)
                ? stack_items
                : (MGLPayloadMultiDraw *)malloc((size_t)drawcount * sizeof(MGLPayloadMultiDraw));
        if (items) {
            for (GLsizei i = 0; i < drawcount; i++) {
                items[i].first = (uint32_t)first[i];
                items[i].count = (uint32_t)count[i];
            }
            (void)mglRecPushMultiDraw(ctx->fe_recorder, ctx->fe_state,
                                      (uint8_t)mode, items, (uint32_t)drawcount, 0u);
            if (items != stack_items) {
                free(items);
            }
        }
        if (ctx->platform_renderer_shell) {
            mglBatchRtMarkCurrentFramebufferDrawAttachments(
                ctx->platform_renderer_shell, ctx);
        }
        return;
    }

    for (GLsizei i = 0; i < drawcount; i++) {
        if (count[i] <= 0) continue;
        MGLDrawCommand cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.type = MGL_CMD_DRAW_ARRAYS;
        cmd.mode = mode;
        cmd.first = first[i];
        cmd.count = count[i];
        cmd.instanceCount = 1;
        mglDrawDispatchCore(ctx, &cmd);
    }
}

void mglMultiDrawElements(GLMContext ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount)
{
    ERROR_CHECK_RETURN(check_draw_modes(mode), GL_INVALID_ENUM);
    /* GL 4.6 §10.4: bad type → INVALID_ENUM; check before pointer guards. */
    ERROR_CHECK_RETURN(check_element_type(type), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(drawcount >= 0, GL_INVALID_VALUE);
    if (drawcount == 0) return;
    ERROR_CHECK_RETURN(count != NULL && indices != NULL, GL_INVALID_VALUE);
    for (GLsizei i = 0; i < drawcount; i++)
    {
        ERROR_CHECK_RETURN(count[i] >= 0, GL_INVALID_VALUE);
    }

    /* GL 4.6 §9.4.4 / §10.4: incomplete draw framebuffer. */
    if (!mglValidateDrawFramebuffer(ctx))
        return;

    if (should_skip_indexed_draw_no_element_buffer(ctx, __func__)) {
        return;
    }

    if(validate_vao(ctx, true) == false)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    ERROR_CHECK_RETURN(validate_program(ctx, mode), GL_INVALID_OPERATION);

    if (mglV2OnlyExpandMeshDynElements(ctx, mode, count, type, indices,
                                       drawcount, NULL))
        return;

    if (mglMultiDrawNeedsXfbImmediate(ctx)) {
        Buffer *elementBuffer = (ctx->state.vao) ? (ctx->state.vao)->element_array.buffer : NULL;
        for (GLsizei i = 0; i < drawcount; i++) {
            if (count[i] <= 0) continue;
            MGLDrawCommand cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.type = MGL_CMD_DRAW_ELEMENTS;
            cmd.mode = mode;
            cmd.count = count[i];
            cmd.indexType = type;
            cmd.indexBufferOffset = (GLuint)(uintptr_t)indices[i];
            cmd.element_buffer_name = elementBuffer ? elementBuffer->name : 0u;
            cmd.instanceCount = 1;
            mglDrawDispatchCore(ctx, &cmd);
        }
        return;
    }

    if (!mglMultiDrawNeedsImmediateHost(ctx, mode) &&
        ctx->fe_recorder && ctx->fe_state) {
        mglContextSyncFeBlocks(ctx,
                               (1u << MGL_BLK_VERTEX_INPUT) |
                               (1u << MGL_BLK_PROGRAM) |
                               (1u << MGL_BLK_FRAMEBUFFER) |
                               (1u << MGL_BLK_RESOURCES) |
                               (1u << MGL_BLK_UNIFORMS) |
                               (1u << MGL_BLK_MISC));
        MGLPayloadMultiDrawIndexed stack_items[512];
        MGLPayloadMultiDrawIndexed *items =
            (drawcount <= 512)
                ? stack_items
                : (MGLPayloadMultiDrawIndexed *)malloc(
                      (size_t)drawcount * sizeof(MGLPayloadMultiDrawIndexed));
        if (items) {
            for (GLsizei i = 0; i < drawcount; i++) {
                items[i].count = (uint32_t)count[i];
                items[i].base_vertex = 0;
                items[i].index_offset = (uint32_t)(uintptr_t)indices[i];
            }
            uint16_t pkt_flags =
                (type == GL_UNSIGNED_INT)
                    ? (uint16_t)MGL_PKT_FLAG_INDEX_U32
                    : (type == GL_UNSIGNED_BYTE
                           ? (uint16_t)MGL_PKT_FLAG_INDEX_U8
                           : (uint16_t)MGL_PKT_FLAG_INDEX_U16);
            if ((ctx->caps).primitive_restart ||
                (ctx->caps).primitive_restart_fixed_index)
                pkt_flags |= (uint16_t)MGL_PKT_FLAG_PRIMITIVE_RESTART;
            (void)mglRecPushMultiDrawIndexed(ctx->fe_recorder, ctx->fe_state,
                                             (uint8_t)mode, pkt_flags,
                                             items, (uint32_t)drawcount, 0u);
            if (items != stack_items) {
                free(items);
            }
        }
        if (ctx->platform_renderer_shell) {
            mglBatchRtMarkCurrentFramebufferDrawAttachments(
                ctx->platform_renderer_shell, ctx);
        }
        return;
    }

    {
        Buffer *elementBuffer =
            (ctx->state.vao) ? (ctx->state.vao)->element_array.buffer : NULL;
        for (GLsizei i = 0; i < drawcount; i++) {
            if (count[i] <= 0) continue;
            MGLDrawCommand cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.type = MGL_CMD_DRAW_ELEMENTS;
            cmd.mode = mode;
            cmd.count = count[i];
            cmd.indexType = type;
            cmd.indexBufferOffset = (GLuint)(uintptr_t)indices[i];
            cmd.element_buffer_name = elementBuffer ? elementBuffer->name : 0u;
            cmd.instanceCount = 1;
            mglDrawDispatchCore(ctx, &cmd);
        }
    }
}

void mglMultiDrawElementsBaseVertex(GLMContext ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount, const GLint *basevertex)
{
    ERROR_CHECK_RETURN(check_draw_modes(mode), GL_INVALID_ENUM);
    /* GL 4.6 §10.4 MultiDrawElementsBaseVertex: type → INVALID_ENUM
     * (same as DrawElementsBaseVertex). Check before NULL-pointer guards. */
    ERROR_CHECK_RETURN(check_element_type(type), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(drawcount >= 0, GL_INVALID_VALUE);
    if (drawcount == 0) return;
    ERROR_CHECK_RETURN(count != NULL && indices != NULL && basevertex != NULL, GL_INVALID_VALUE);
    for (GLsizei i = 0; i < drawcount; i++)
    {
        ERROR_CHECK_RETURN(count[i] >= 0, GL_INVALID_VALUE);
    }

    /* GL 4.6 §9.4.4 / §10.4: incomplete draw framebuffer. */
    if (!mglValidateDrawFramebuffer(ctx))
        return;

    if (should_skip_indexed_draw_no_element_buffer(ctx, __func__)) {
        return;
    }

    if(validate_vao(ctx, true) == false)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    ERROR_CHECK_RETURN(validate_program(ctx, mode), GL_INVALID_OPERATION);

    if (mglV2OnlyExpandMeshDynElements(ctx, mode, count, type, indices,
                                       drawcount, basevertex))
        return;

    if (mglMultiDrawNeedsXfbImmediate(ctx)) {
        Buffer *elementBuffer = (ctx->state.vao) ? (ctx->state.vao)->element_array.buffer : NULL;
        for (GLsizei i = 0; i < drawcount; i++) {
            if (count[i] <= 0) continue;
            MGLDrawCommand cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.type = MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX;
            cmd.mode = mode;
            cmd.count = count[i];
            cmd.indexType = type;
            cmd.indexBufferOffset = (GLuint)(uintptr_t)indices[i];
            cmd.element_buffer_name = elementBuffer ? elementBuffer->name : 0u;
            cmd.instanceCount = 1;
            cmd.baseVertex = basevertex[i];
            mglDrawDispatchCore(ctx, &cmd);
        }
        return;
    }

    if (!mglMultiDrawNeedsImmediateHost(ctx, mode) &&
        ctx->fe_recorder && ctx->fe_state) {
        mglContextSyncFeBlocks(ctx,
                               (1u << MGL_BLK_VERTEX_INPUT) |
                               (1u << MGL_BLK_PROGRAM) |
                               (1u << MGL_BLK_FRAMEBUFFER) |
                               (1u << MGL_BLK_RESOURCES) |
                               (1u << MGL_BLK_UNIFORMS) |
                               (1u << MGL_BLK_MISC));
        MGLPayloadMultiDrawIndexed stack_items[512];
        MGLPayloadMultiDrawIndexed *items =
            (drawcount <= 512)
                ? stack_items
                : (MGLPayloadMultiDrawIndexed *)malloc(
                      (size_t)drawcount * sizeof(MGLPayloadMultiDrawIndexed));
        if (items) {
            for (GLsizei i = 0; i < drawcount; i++) {
                items[i].count = (uint32_t)count[i];
                items[i].base_vertex = (int32_t)basevertex[i];
                items[i].index_offset = (uint32_t)(uintptr_t)indices[i];
            }
            uint16_t pkt_flags =
                (type == GL_UNSIGNED_INT)
                    ? (uint16_t)MGL_PKT_FLAG_INDEX_U32
                    : (type == GL_UNSIGNED_BYTE
                           ? (uint16_t)MGL_PKT_FLAG_INDEX_U8
                           : (uint16_t)MGL_PKT_FLAG_INDEX_U16);
            if ((ctx->caps).primitive_restart ||
                (ctx->caps).primitive_restart_fixed_index)
                pkt_flags |= (uint16_t)MGL_PKT_FLAG_PRIMITIVE_RESTART;
            (void)mglRecPushMultiDrawIndexed(ctx->fe_recorder, ctx->fe_state,
                                             (uint8_t)mode, pkt_flags,
                                             items, (uint32_t)drawcount, 0u);
            if (items != stack_items) {
                free(items);
            }
        }
        if (ctx->platform_renderer_shell) {
            mglBatchRtMarkCurrentFramebufferDrawAttachments(
                ctx->platform_renderer_shell, ctx);
        }
        return;
    }

    {
        Buffer *elementBuffer =
            (ctx->state.vao) ? (ctx->state.vao)->element_array.buffer : NULL;
        for (GLsizei i = 0; i < drawcount; i++) {
            if (count[i] <= 0) continue;
            MGLDrawCommand cmd;
            memset(&cmd, 0, sizeof(cmd));
            cmd.type = MGL_CMD_DRAW_ELEMENTS_BASE_VERTEX;
            cmd.mode = mode;
            cmd.count = count[i];
            cmd.indexType = type;
            cmd.indexBufferOffset = (GLuint)(uintptr_t)indices[i];
            cmd.element_buffer_name = elementBuffer ? elementBuffer->name : 0u;
            cmd.instanceCount = 1;
            cmd.baseVertex = basevertex[i];
            mglDrawDispatchCore(ctx, &cmd);
        }
    }
}

void mglMultiDrawArraysIndirect(GLMContext ctx, GLenum mode, const void *indirect, GLsizei drawcount, GLsizei stride)
{
    mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_ENTRY mode=0x%x indirect=%p drawcount=%d stride=%d program=%u",
                        (unsigned)mode, indirect, (int)drawcount, (int)stride, (unsigned)mglTraceDrawProgram(ctx));

    if (!check_draw_modes(mode)) {
        mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=bad_mode mode=0x%x program=%u",
                            (unsigned)mode, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    if (drawcount < 0) {
        mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=bad_drawcount drawcount=%d program=%u",
                            (int)drawcount, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    /* GL 4.6 §10.4: INVALID_VALUE if drawcount is not positive. */
    if (drawcount == 0) {
        mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=zero_drawcount program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (stride % 4 != 0) {
        mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=bad_stride stride=%d program=%u",
                            (int)stride, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    /* GL 4.6 §9.4.4 / §10.4: incomplete draw framebuffer. */
    if (!mglValidateDrawFramebuffer(ctx)) {
        mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=incomplete_fbo program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }

    if(validate_vao(ctx, false) == false)
    {
        mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=validate_vao program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (!validate_program(ctx, mode)) {
        mglTraceLogExternal("MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND_SKIP reason=validate_program program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (!mglValidateDrawIndirectCommands(ctx,
                                         "MULTI_DRAW_ARRAYS_INDIRECT_FRONTEND",
                                         indirect,
                                         drawcount,
                                         stride,
                                         (GLsizeiptr)sizeof(DrawArraysIndirectCommand))) {
        return;
    }

    if (mglV2OnlyExpandCullIndirect(ctx, mode, 0, indirect, drawcount, stride,
                                    1))
        return;
    if (mglV2OnlyExpandMeshDynIndirect(ctx, mode, 0, indirect, drawcount,
                                       stride, 1))
        return;
    if (mglTryV2IndirectDraw(ctx, mode, 0, indirect, drawcount, stride, false)) {
        return;
    }
    mglV2ExpandIndirectViaCore(ctx, mode, 0, indirect, drawcount, stride, false);
}

void mglMultiDrawElementsIndirect(GLMContext ctx, GLenum mode, GLenum type, const void *indirect, GLsizei drawcount, GLsizei stride)
{
    mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_ENTRY mode=0x%x type=0x%x indirect=%p drawcount=%d stride=%d program=%u",
                        (unsigned)mode, (unsigned)type, indirect, (int)drawcount, (int)stride, (unsigned)mglTraceDrawProgram(ctx));

    if (!check_draw_modes(mode)) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=bad_mode mode=0x%x program=%u",
                            (unsigned)mode, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    if (drawcount < 0) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=bad_drawcount drawcount=%d program=%u",
                            (int)drawcount, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    /* GL 4.6 §10.4: INVALID_VALUE if drawcount is not positive. */
    if (drawcount == 0) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=zero_drawcount program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (stride % 4 != 0) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=bad_stride stride=%d program=%u",
                            (int)stride, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (!check_element_type(type)) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=bad_type type=0x%x program=%u",
                            (unsigned)type, (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    /* GL 4.6 §9.4.4 / §10.4: incomplete draw framebuffer. */
    if (!mglValidateDrawFramebuffer(ctx)) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=incomplete_fbo program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }

    if (should_skip_indexed_draw_no_element_buffer(ctx, __func__)) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=no_element_buffer program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        return;
    }

    if(validate_vao(ctx, true) == false)
    {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=validate_vao program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (!validate_program(ctx, mode)) {
        mglTraceLogExternal("MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND_SKIP reason=validate_program program=%u",
                            (unsigned)mglTraceDrawProgram(ctx));
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (!mglValidateDrawIndirectCommands(ctx,
                                         "MULTI_DRAW_ELEMENTS_INDIRECT_FRONTEND",
                                         indirect,
                                         drawcount,
                                         stride,
                                         (GLsizeiptr)sizeof(DrawElementsIndirectCommand))) {
        return;
    }

    if (mglV2OnlyExpandCullIndirect(ctx, mode, type, indirect, drawcount,
                                    stride, 0))
        return;
    if (mglV2OnlyExpandMeshDynIndirect(ctx, mode, type, indirect, drawcount,
                                       stride, 0))
        return;
    if (mglTryV2IndirectDraw(ctx, mode, type, indirect, drawcount, stride, true)) {
        return;
    }
    mglV2ExpandIndirectViaCore(ctx, mode, type, indirect, drawcount, stride, true);
}
