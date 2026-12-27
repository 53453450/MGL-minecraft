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
 * compute.c
 * MGL
 *
 */

#include "glm_context.h"
#include "draw_command.h"
#include "mgl_safety.h"
#include "mgl_renderer_backend.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_engine.h"
#include "../frontend/fe_validate.h"
#include "../frontend/recorder.h"
#include <string.h>

extern void mglRecordActiveComputeShaderQueryDispatch(GLMContext ctx,
                                                      GLuint64 invocations);

static void mglComputeRecordQueryInvocations(GLMContext ctx, Program *prog,
                                             GLuint gx, GLuint gy, GLuint gz)
{
    if (!ctx || !prog || gx == 0u || gy == 0u || gz == 0u) return;
    const GLuint64 lx = prog->local_workgroup_size.x > 0
        ? (GLuint64)prog->local_workgroup_size.x : 1u;
    const GLuint64 ly = prog->local_workgroup_size.y > 0
        ? (GLuint64)prog->local_workgroup_size.y : 1u;
    const GLuint64 lz = prog->local_workgroup_size.z > 0
        ? (GLuint64)prog->local_workgroup_size.z : 1u;
    const GLuint64 total =
        (GLuint64)gx * (GLuint64)gy * (GLuint64)gz * lx * ly * lz;
    mglRecordActiveComputeShaderQueryDispatch(ctx, total);
}

static void mglComputeFeErrorSink(void *user, uint32_t gl_error, const char *func)
{
    mglDispatchError((GLMContext)user, func, (GLenum)gl_error);
}

static GLboolean mglReadDispatchIndirectGroups(Buffer *buf,
                                               GLintptr indirect,
                                               GLuint groups[3])
{
    const uint8_t *base;
    size_t offset;

    if (!buf || !groups || indirect < 0) {
        return GL_FALSE;
    }

    offset = (size_t)indirect;
    if (!buf->data.buffer_data ||
        buf->data.buffer_size == 0u ||
        offset > buf->data.buffer_size ||
        (3u * sizeof(GLuint)) > buf->data.buffer_size - offset) {
        return GL_FALSE;
    }

    /* The bounds check above already proves base+offset..+12 lies inside the
     * CPU shadow whose size buffer_data carries — copy directly. */
    base = (const uint8_t *)(uintptr_t)buf->data.buffer_data;
    memcpy(groups, base + offset, 3u * sizeof(GLuint));
    return GL_TRUE;
}

static void mglComputeMarkWritableImagesAuthoritative(GLMContext ctx)
{
    if (!ctx)
        return;
    for (GLuint u = 0u; u < TEXTURE_UNITS; u++) {
        const ImageUnit *iu = &(ctx->state.image_units)[u];
        if (!iu->tex)
            continue;
        if (iu->access != GL_WRITE_ONLY && iu->access != GL_READ_WRITE)
            continue;
        Texture *tex = iu->tex;
        tex->metal_data_authoritative = GL_TRUE;
        const GLuint lvl = (GLuint)(iu->level >= 0 ? iu->level : 0);
        for (GLuint f = 0u; f < 6u; f++) {
            if (tex->faces[f].levels && lvl < tex->num_levels) {
                tex->faces[f].levels[lvl].metal_data_authoritative = GL_TRUE;
            }
        }
    }
}

static Program *mglActiveComputeProgram(GLMContext ctx)
{
    if (!ctx) {
        return NULL;
    }
    if (ctx->state.program) {
        Program *p = ctx->state.program;
        return (p->link_state == MGL_PROGRAM_LINK_OK &&
                p->shader_slots[_COMPUTE_SHADER]) ? p : NULL;
    }
    if (ctx->state.program_pipeline) {
        Program *p = ctx->state.program_pipeline->stage_programs[_COMPUTE_SHADER];
        return (p && p->link_state == MGL_PROGRAM_LINK_OK &&
                p->shader_slots[_COMPUTE_SHADER]) ? p : NULL;
    }
    return NULL;
}

void mglDispatchCompute(GLMContext ctx, GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z)
{
    if (!ctx)
        return;

    Program *cs_prog = mglActiveComputeProgram(ctx);
    if (!cs_prog) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (!mglFeValidateDispatchSize(
            ctx->fe_state,
            num_groups_x, num_groups_y, num_groups_z,
            (uint32_t)(ctx->state.var).max_compute_work_group_count[0],
            (uint32_t)(ctx->state.var).max_compute_work_group_count[1],
            (uint32_t)(ctx->state.var).max_compute_work_group_count[2],
            mglComputeFeErrorSink, ctx)) {
        return;
    }

    if (mglShouldSkipConditionalRender(ctx))
        return;

    mglComputeRecordQueryInvocations(ctx, cs_prog,
                                     num_groups_x, num_groups_y, num_groups_z);

    if (ctx->fe_recorder && ctx->fe_state) {
        mglContextSyncFeBlocks(ctx,
                               (1u << MGL_BLK_PROGRAM) |
                               (1u << MGL_BLK_RESOURCES) |
                               (1u << MGL_BLK_UNIFORMS));
        (void)mglRecPushDispatch(ctx->fe_recorder, ctx->fe_state,
                                 num_groups_x, num_groups_y, num_groups_z);
        mglComputeMarkWritableImagesAuthoritative(ctx);
        ctx->tex_write_epoch++;
        return;
    }
}

void mglDispatchComputeIndirect(GLMContext ctx, GLintptr indirect)
{
    Buffer *buf;
    GLuint groups[3] = {0u, 0u, 0u};

    if (!ctx)
        return;

    Program *cs_prog = mglActiveComputeProgram(ctx);
    if (!cs_prog) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    if (mglShouldSkipConditionalRender(ctx))
        return;

    buf = (ctx->state.buffers)[_DISPATCH_INDIRECT_BUFFER];
    {
        int has_buf = ((ctx->state.var).dispatch_indirect_buffer_binding != 0 && buf != NULL) ? 1 : 0;
        int non_persistent_mapped =
            (buf && buf->mapped && !(buf->access_flags & GL_MAP_PERSISTENT_BIT)) ? 1 : 0;
        if (!mglFeValidateIndirectBufferRange(ctx->fe_state,
                                              has_buf,
                                              non_persistent_mapped,
                                              (int64_t)indirect,
                                              1,
                                              0,
                                              (int64_t)(3u * sizeof(GLuint)),
                                              buf ? (int64_t)buf->size : -1,
                                              mglComputeFeErrorSink, ctx)) {
            return;
        }
    }

    if (!buf->gpu_write_target) {
        if (!mglReadDispatchIndirectGroups(buf, indirect, groups))
        {
            ERROR_RETURN(GL_INVALID_OPERATION);
            return;
        }

        if (!mglFeValidateDispatchSize(
                ctx->fe_state,
                groups[0], groups[1], groups[2],
                (ctx->state.var).max_compute_work_group_count[0] > 0
                    ? (uint32_t)(ctx->state.var).max_compute_work_group_count[0] : UINT32_MAX,
                (ctx->state.var).max_compute_work_group_count[1] > 0
                    ? (uint32_t)(ctx->state.var).max_compute_work_group_count[1] : UINT32_MAX,
                (ctx->state.var).max_compute_work_group_count[2] > 0
                    ? (uint32_t)(ctx->state.var).max_compute_work_group_count[2] : UINT32_MAX,
                mglComputeFeErrorSink, ctx))
        {
            return;
        }

        mglComputeRecordQueryInvocations(ctx, cs_prog, groups[0], groups[1], groups[2]);
    }

    if (ctx->fe_recorder && ctx->fe_state) {
        uint32_t rid = mglRenderBufferEnsureResourceId(buf);
        if (rid != MGL_RESOURCE_ID_INVALID) {
            mglContextSyncFeBlocks(ctx,
                                   (1u << MGL_BLK_PROGRAM) |
                                   (1u << MGL_BLK_RESOURCES) |
                                   (1u << MGL_BLK_UNIFORMS));
            (void)mglRecPushDispatchIndirect(ctx->fe_recorder, ctx->fe_state,
                                             (MGLResourceId)rid, (uint32_t)indirect);
            mglComputeMarkWritableImagesAuthoritative(ctx);
            ctx->tex_write_epoch++;
            return;
        }
    }
}
