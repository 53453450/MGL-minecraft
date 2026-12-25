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
 * vertex_arrays.c
 * MGL
 *
 */

#include <strings.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "glm_context.h"
#include "vertex_arrays.h"
#include "mgl_safety.h"

Buffer *findBuffer(GLMContext ctx, GLuint buffer);
VertexArray *getVAO(GLMContext ctx, GLuint vao);

static void mglInitVertexArrayDefaults(VertexArray *vao)
{
    if (!vao)
        return;

    for(int i=0; i<MAX_ATTRIBS; i++)
    {
        vao->attrib[i].size = 4;
        vao->attrib[i].type = GL_FLOAT;
        vao->attrib[i].integer = 0;
        vao->attrib[i].long_attribute = 0;
        vao->attrib[i].stride = 0;
        vao->attrib[i].divisor = 0;
        vao->attrib[i].relativeoffset = 0;
        vao->attrib[i].binding_offset = 0;
        vao->attrib[i].buffer_bindingindex = (i < MGL_MAX_VERTEX_ATTRIB_BINDINGS) ? (GLuint)i : 0u;
        vao->attrib[i].buffer = NULL;
    }

    for (int i = 0; i < MGL_MAX_VERTEX_ATTRIB_BINDINGS; i++)
    {
        vao->bindings[i].buffer = NULL;
        vao->bindings[i].offset = 0;
        vao->bindings[i].stride = 16;
        vao->bindings[i].divisor = 0;
    }
}

static VertexArray *mglGetESDefaultVAO(GLMContext ctx)
{
    if (!ctx || !ctx->is_es || ctx->core_attrib_default_vao == 0u)
        return NULL;
    return getVAO(ctx, ctx->core_attrib_default_vao);
}

static bool mglIsESDefaultVAO(GLMContext ctx, const VertexArray *vao)
{
    return ctx && ctx->is_es && vao &&
           ctx->core_attrib_default_vao != 0u &&
           vao->name == ctx->core_attrib_default_vao;
}

static void mglDropCurrentVAO(GLMContext ctx)
{
    VertexArray *def = mglGetESDefaultVAO(ctx);
    Buffer *ebo = def ? def->element_array.buffer
                      : (ctx->state.default_vao_element_array_buffer);
    (ctx->state.vao) = def;
    (ctx->state.buffers[_ELEMENT_ARRAY_BUFFER]) = ebo;
    (ctx->state.var.element_array_buffer_binding) = ebo ? ebo->name : 0;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

static bool mglInvalidVAOLogDue(void)
{
    static uint64_t count = 0;
    count++;
    return count <= 8u || (count % 1000u) == 0u;
}

VertexArray *mglGetSafeCurrentVAO(GLMContext ctx, const char *caller)
{
    VertexArray *vao;

    if (!ctx)
        return NULL;

    vao = (ctx->state.vao);
    if (!vao)
        return NULL;

    /* Table membership implies live memory (VAOs leave the table before
     * free), so no readability probe is needed on the hit path. */
    if (!mglObjectPointerLooksPlausible(vao) ||
        !mglHashTableContainsData(&(ctx->objects.vao_table), vao))
    {
        if (mglInvalidVAOLogDue()) {
            fprintf(stderr,
                    "MGL WARNING: %s: current VAO %p is not in the VAO table; resetting to VAO 0\n",
                    caller ? caller : "?", (void *)vao);
        }
        mglDropCurrentVAO(ctx);
        return NULL;
    }

    if (vao->magic != MGL_VAO_MAGIC)
    {
        if (mglInvalidVAOLogDue()) {
            fprintf(stderr,
                    "MGL WARNING: %s: current VAO %p has invalid magic 0x%x; resetting to VAO 0\n",
                    caller ? caller : "?", (void *)vao, vao->magic);
        }
        mglDropCurrentVAO(ctx);
        return NULL;
    }

    return vao;
}

GLsizei typeSize(GLenum type)
{
    switch(type)
    {
        case GL_BYTE:
        case GL_UNSIGNED_BYTE:
            return sizeof(char);

        case GL_SHORT:
        case GL_UNSIGNED_SHORT:
            return sizeof(short);

        case GL_INT:
        case GL_UNSIGNED_INT:
            return sizeof(int);

        case GL_FLOAT:
            return sizeof(float);

        case GL_DOUBLE:
            return sizeof(double);

        case GL_HALF_FLOAT:
            return sizeof(float) >> 1;

        case GL_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_10F_11F_11F_REV:
            return sizeof(int);

        default:
            return 0;
    }

    return 0;
}

GLsizei genStrideFromTypeSize(GLenum type, GLint size)
{
    return typeSize(type) * size;
}

GLsizei mglVertexAttribElementByteSize(GLenum type, GLint size)
{
    GLint comps = (size == GL_BGRA) ? 4 : size;
    if (comps <= 0)
        return 0;
    if (type == GL_FIXED)
        return (GLsizei)(sizeof(GLint) * (size_t)comps);
    if (type == GL_INT_2_10_10_10_REV ||
        type == GL_UNSIGNED_INT_2_10_10_10_REV ||
        type == GL_UNSIGNED_INT_10F_11F_11F_REV)
        return 4;
    return typeSize(type) * comps;
}


VertexArray *newVAO(GLMContext ctx, GLuint vao)
{
    VertexArray *ptr;

    ptr = (VertexArray *)malloc(sizeof(VertexArray));
    if (!ptr) {
        if (ctx)
            mglDispatchError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        fprintf(stderr, "MGL ERROR: failed to allocate vertex array %u\n", vao);
        return NULL;
    }

    bzero((void *)ptr, sizeof(VertexArray));

    ptr->magic = MGL_VAO_MAGIC;
    ptr->name = vao;

    mglInitVertexArrayDefaults(ptr);

    return ptr;
}

VertexArray *getVAO(GLMContext ctx, GLuint vao)
{
    return (VertexArray *)searchHashTable(&(ctx->objects.vao_table), vao);
}

int isVAO(GLMContext ctx, GLuint vao)
{
    VertexArray *ptr;

    ptr = (VertexArray *)searchHashTable(&(ctx->objects.vao_table), vao);

    if (ptr)
        return 1;

    return 0;
}

void mglGenVertexArrays(GLMContext ctx, GLsizei n, GLuint *arrays)
{
    ERROR_CHECK_RETURN(arrays, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    /* Gen only reserves names; IsVertexArray stays FALSE until Bind/Create. */
    while (n--)
    {
        *arrays++ = getNewName(&(ctx->objects.vao_table));
    }
}

GLboolean mglVertexArrayNameMayBind(GLMContext ctx, GLuint array)
{
    return ctx && array != 0u && array <= (ctx->objects.vao_table).current_name
               ? GL_TRUE
               : GL_FALSE;
}

void mglBindVertexArray(GLMContext ctx, GLuint array)
{
    VertexArray *ptr;

    if (array == 0)
    {
        ptr = mglGetESDefaultVAO(ctx);
    }
    else
    {
        ptr = getVAO(ctx, array);
        if (!ptr)
        {
            /* First bind of a GenVertexArrays name creates the object. */
            if (array <= (ctx->objects.vao_table).current_name)
            {
                ptr = newVAO(ctx, array);
                if (!ptr)
                    return;
                insertHashElement(&(ctx->objects.vao_table), array, ptr);
            }
            else
            {
                ERROR_RETURN(GL_INVALID_OPERATION);
                return;
            }
        }
    }

    if ((ctx->state.vao) != ptr)
    {
        (ctx->state.vao) = ptr;
        // GL_ELEMENT_ARRAY_BUFFER binding is VAO state; keep the mirrored
        // binding slot synchronized with the newly bound VAO.
        if (ptr)
        {
            (ctx->state.buffers[_ELEMENT_ARRAY_BUFFER]) = ptr->element_array.buffer;
            (ctx->state.var.element_array_buffer_binding) = ptr->element_array.buffer ? ptr->element_array.buffer->name : 0;
        }
        else
        {
            (ctx->state.buffers[_ELEMENT_ARRAY_BUFFER]) = (ctx->state.default_vao_element_array_buffer);
            (ctx->state.var.element_array_buffer_binding) = (ctx->state.default_vao_element_array_buffer) ? (ctx->state.default_vao_element_array_buffer)->name : 0;
        }
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglDeleteVertexArrays(GLMContext ctx, GLsizei n, const GLuint *arrays)
{
    GLuint vao;

    if (!ctx) {
        return;
    }

    if (n < 0) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    if (n > 0 && !arrays) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    while(n--)
    {
        vao = *arrays++;

        if (vao == 0 ||
            (ctx->core_attrib_default_vao != 0u &&
             vao == ctx->core_attrib_default_vao))
            continue;

        if (isVAO(ctx, vao))
        {
            VertexArray *ptr;

            ptr = (VertexArray *)searchHashTable(&(ctx->objects.vao_table), vao);

            if (ptr)
            {

                // remove current VAO if bound
                if (ptr == (ctx->state.vao))
                {
                    mglBindVertexArray(ctx, 0);
                }
                if (ctx->core_attrib_default_vao == vao) {
                    ctx->core_attrib_default_vao = 0u;
                }

                // delete any mtl_data
                ptr->magic = 0;
            }

            deleteHashElement(&(ctx->objects.vao_table), vao);
            free(ptr->debug_label);
            free(ptr);
        }
    }
}


GLboolean mglIsVertexArray(GLMContext ctx, GLuint array)
{
    if (ctx && ctx->core_attrib_default_vao != 0u &&
        array == ctx->core_attrib_default_vao)
        return GL_FALSE;
    return isVAO(ctx, array);
}

void mglGetVertexAttribdv(GLMContext ctx, GLuint index, GLenum pname, GLdouble *params)
{
    VertexArray *vao;
    Buffer *buf;

    /* GL 4.6 Core §10.2: CURRENT_VERTEX_ATTRIB is context state, not VAO
     * array state.  §10.3 VAO requirement does not apply. */
    if (pname == GL_CURRENT_VERTEX_ATTRIB) {
        ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);
        if (!params)
            return;
        for (int i = 0; i < 4; i++)
            params[i] = (ctx->state.current_vertex_attrib)[index].d[i];
        return;
    }

    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES default VAO: legal, but it has no attribute state to describe,
         * so the call is a no-op (CTS's state reset does exactly this). */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }
    (void)vao;

    /* For binding-related queries with index >= MAX_ATTRIBS, treat the index
     * as a direct binding point and return the binding's state.  This allows
     * glGetVertexAttribiv(i, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, ...) to
     * work for all binding points up to MAX_VERTEX_ATTRIB_BINDINGS. */
    if (index >= MAX_ATTRIBS)
    {
        switch(pname)
        {
            case GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING:
                buf = vao->bindings[index].buffer;
                *params = buf ? (GLdouble)buf->name : 0.0;
                break;
            case GL_VERTEX_ATTRIB_ARRAY_DIVISOR:
                *params = vao->bindings[index].divisor;
                break;
            case GL_VERTEX_ATTRIB_BINDING:
                *params = index;
                break;
            default:
                ERROR_RETURN(GL_INVALID_VALUE);
                break;
        }
        return;
    }

    buf = vao->attrib[index].buffer;
    if (pname == GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING &&
        vao->attrib[index].buffer_bindingindex < MGL_MAX_VERTEX_ATTRIB_BINDINGS &&
        vao->bindings[vao->attrib[index].buffer_bindingindex].buffer)
    {
        buf = vao->bindings[vao->attrib[index].buffer_bindingindex].buffer;
    }

    switch(pname)
    {
        case GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING:
            if (buf)
            {
                *params = buf->name;
            }
            else
            {
                *params = 0;
            }
            break;

        case GL_VERTEX_ATTRIB_ARRAY_ENABLED:
            if (vao->enabled_attribs & (0x1 << index))
            {
                *params = GL_TRUE;
            }
            else
            {
                *params = GL_FALSE;
            }
            break;

        case GL_VERTEX_ATTRIB_ARRAY_SIZE:
            *params = vao->attrib[index].size;
            break;

        case GL_VERTEX_ATTRIB_ARRAY_STRIDE:
            *params = vao->attrib[index].stride;
            break;

        case GL_VERTEX_ATTRIB_ARRAY_TYPE:
            *params = vao->attrib[index].type;
            break;

        case GL_VERTEX_ATTRIB_ARRAY_NORMALIZED:
            *params = vao->attrib[index].normalized;
            break;

        case GL_VERTEX_ATTRIB_ARRAY_INTEGER:
            *params = vao->attrib[index].integer;
            break;

        case GL_VERTEX_ATTRIB_ARRAY_LONG:
            *params = vao->attrib[index].long_attribute;
            break;

        case GL_VERTEX_ATTRIB_ARRAY_DIVISOR:
            if (vao->attrib[index].buffer_bindingindex < MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                *params = vao->bindings[vao->attrib[index].buffer_bindingindex].divisor;
            } else {
                *params = vao->attrib[index].divisor;
            }
            break;

        case GL_VERTEX_ATTRIB_BINDING:
            *params = vao->attrib[index].buffer_bindingindex;
            break;

        case GL_VERTEX_ATTRIB_RELATIVE_OFFSET:
            *params = vao->attrib[index].relativeoffset;
            break;

        case GL_CURRENT_VERTEX_ATTRIB:
            for (int i = 0; i < 4; i++)
                params[i] = (ctx->state.current_vertex_attrib)[index].d[i];
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetVertexAttribiv(GLMContext ctx, GLuint index, GLenum pname, GLint *params)
{
    double dparams[4];

    if (pname != GL_CURRENT_VERTEX_ATTRIB)
    {
        ERROR_CHECK_RETURN((ctx->state.vao), GL_INVALID_OPERATION);
    }

    /* Binding-related queries (GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING,
     * GL_VERTEX_ATTRIB_ARRAY_DIVISOR, GL_VERTEX_ATTRIB_BINDING) accept index
     * up to MAX_VERTEX_ATTRIB_BINDINGS, since binding points are independent
     * of vertex attributes.  Other queries require index < MAX_ATTRIBS. */
    if (pname == GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING ||
        pname == GL_VERTEX_ATTRIB_ARRAY_DIVISOR ||
        pname == GL_VERTEX_ATTRIB_BINDING)
    {
        ERROR_CHECK_RETURN(index < MGL_MAX_VERTEX_ATTRIB_BINDINGS, GL_INVALID_VALUE);
    }
    else
    {
        ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);
    }

    if (params == NULL)
        return;

    mglGetVertexAttribdv(ctx, index, pname, dparams);

    if (pname == GL_CURRENT_VERTEX_ATTRIB)
    {
        for(int i=0; i<4; i++)
            params[i] = (GLint)dparams[i];
    }
    else
    {
        *params = (GLint)dparams[0];
    }
}

void mglGetVertexAttribfv(GLMContext ctx, GLuint index, GLenum pname, GLfloat *params)
{
    double dparams[4];

    if (pname != GL_CURRENT_VERTEX_ATTRIB)
    {
        ERROR_CHECK_RETURN((ctx->state.vao), GL_INVALID_OPERATION);
    }

    if (pname == GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING ||
        pname == GL_VERTEX_ATTRIB_ARRAY_DIVISOR ||
        pname == GL_VERTEX_ATTRIB_BINDING)
    {
        ERROR_CHECK_RETURN(index < MGL_MAX_VERTEX_ATTRIB_BINDINGS, GL_INVALID_VALUE);
    }
    else
    {
        ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);
    }

    if (params == NULL)
        return;

    mglGetVertexAttribdv(ctx, index, pname, dparams);

    if (pname == GL_CURRENT_VERTEX_ATTRIB)
    {
        for(int i=0; i<4; i++)
            params[i] = (GLfloat)dparams[i];
    }
    else
    {
        *params = (GLfloat)dparams[0];
    }
}

void setVertexAttrib(GLMContext ctx,
                     GLuint index,
                     GLint size,
                     GLenum type,
                     GLboolean normalized,
                     GLsizei stride,
                     const void *pointer,
                     GLuint integer,
                     GLuint long_attribute)
{
    VertexArray *vao;
    Buffer *array_buffer;
    GLintptr relativeoffset;
    GLsizei api_stride = stride;
    GLsizei fetch_stride = stride;

    /* Queryable VERTEX_ATTRIB_ARRAY_STRIDE keeps the API value (including 0).
     * Binding-table stride used for fetch expands 0 to tightly-packed size. */
    if (fetch_stride == 0)
        fetch_stride = genStrideFromTypeSize(type, size);

    ERROR_CHECK_RETURN(fetch_stride, GL_INVALID_ENUM);
    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES default VAO: legal, but it has no attribute state to describe,
         * so the call is a no-op (CTS's state reset does exactly this). */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }
    array_buffer = (ctx->state.buffers[_ARRAY_BUFFER]);
    /* Desktop core needs the attribute data to live in a bound buffer; GLES
     * keeps buffer zero legal (the attribute simply has no data source), and
     * CTS's state reset calls this with nothing bound. */
    if (!ctx->is_es && pointer != NULL)
        ERROR_CHECK_RETURN(array_buffer, GL_INVALID_OPERATION);
    relativeoffset = (GLubyte *)pointer - (GLubyte *)NULL;

    VertexAttrib *attrib = &vao->attrib[index];
    if (attrib->size == (GLuint)size &&
        attrib->type == type &&
        attrib->normalized == (GLuint)normalized &&
        attrib->integer == integer &&
        attrib->long_attribute == long_attribute &&
        attrib->stride == (GLuint)api_stride &&
        attrib->binding_offset == relativeoffset &&
        attrib->buffer_bindingindex == index &&
        attrib->buffer == array_buffer &&
        (index >= MGL_MAX_VERTEX_ATTRIB_BINDINGS ||
         (vao->bindings[index].buffer == array_buffer &&
          vao->bindings[index].offset == relativeoffset &&
          vao->bindings[index].stride == fetch_stride)))
    {
        return;
    }


    attrib->size = size;
    attrib->type = type;
    attrib->normalized = normalized;
    attrib->integer = integer;
    attrib->long_attribute = long_attribute;
    attrib->stride = api_stride;
    attrib->relativeoffset = 0;
    attrib->binding_offset = relativeoffset;
    attrib->buffer_bindingindex = index;
    attrib->buffer = array_buffer;
    if (index < MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
        vao->bindings[index].buffer = array_buffer;
        vao->bindings[index].offset = relativeoffset;
        vao->bindings[index].stride = fetch_stride;
    }

    vao->dirty_bits |= DIRTY_VAO_ATTRIB;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

void mglVertexAttribPointer(GLMContext ctx, GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void *pointer)
{
    VertexArray *vao;

    if (index >= MAX_ATTRIBS) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES default VAO: legal, but it has no attribute state to describe,
         * so the call is a no-op (CTS's state reset does exactly this). */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }
    (void)vao;

    ERROR_CHECK_RETURN(stride >= 0, GL_INVALID_VALUE);

    // GL_INVALID_OPERATION is generated if zero is bound to the GL_ARRAY_BUFFER buffer object binding point and the pointer argument is not NULL.

    if (pointer != NULL && !mglIsESDefaultVAO(ctx, vao))
    {
        Buffer *ptr;

        ptr = (ctx->state.buffers[_ARRAY_BUFFER]);

        ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    }

    switch(type)
    {
        case GL_BYTE:
        case GL_UNSIGNED_BYTE:
        case GL_SHORT:
        case GL_UNSIGNED_SHORT:
        case GL_INT:
        case GL_UNSIGNED_INT:
        case GL_HALF_FLOAT:
        case GL_FLOAT:
        case GL_DOUBLE:
        case GL_FIXED:
        case GL_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_10F_11F_11F_REV:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    setVertexAttrib(ctx, index, size, type, normalized, stride, pointer, 0, 0);
}

void mglVertexAttribIPointer(GLMContext ctx, GLuint index, GLint size, GLenum type, GLsizei stride, const void *pointer)
{
    VertexArray *vao;

    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES default VAO: legal, but it has no attribute state to describe,
         * so the call is a no-op (CTS's state reset does exactly this). */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }

    ERROR_CHECK_RETURN(stride >= 0, GL_INVALID_VALUE);

    // GL_INVALID_OPERATION is generated if zero is bound to the GL_ARRAY_BUFFER buffer object binding point and the pointer argument is not NULL.

    if (pointer != NULL && !mglIsESDefaultVAO(ctx, vao))
    {
        Buffer *ptr;

        ptr = (ctx->state.buffers[_ARRAY_BUFFER]);

        ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    }

    switch(type)
    {
        case GL_BYTE:
        case GL_UNSIGNED_BYTE:
        case GL_SHORT:
        case GL_UNSIGNED_SHORT:
        case GL_INT:
        case GL_UNSIGNED_INT:
        case GL_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_2_10_10_10_REV:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    setVertexAttrib(ctx, index, size, type, 0, stride, pointer, 1, 0);
}


void mglVertexAttribLPointer(GLMContext ctx, GLuint index, GLint size, GLenum type, GLsizei stride, const void *pointer)
{
    VertexArray *vao;

    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES default VAO: legal, but it has no attribute state to describe,
         * so the call is a no-op (CTS's state reset does exactly this). */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }

    ERROR_CHECK_RETURN(stride >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(size >= 1 && size <= 4, GL_INVALID_VALUE);

    // GL_INVALID_OPERATION is generated if zero is bound to the GL_ARRAY_BUFFER buffer object binding point and the pointer argument is not NULL.

    if (pointer != NULL)
    {
        Buffer *ptr;

        ptr = (ctx->state.buffers[_ARRAY_BUFFER]);

        ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    }

    switch(type)
    {
        case GL_DOUBLE:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    setVertexAttrib(ctx, index, size, type, 0, stride, pointer, 0, 1);
}

void mglGetVertexAttribPointerv(GLMContext ctx, GLuint index, GLenum pname, void **pointer)
{
    VertexArray *vao;

    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES default VAO: legal, but it has no attribute state to describe,
         * so the call is a no-op (CTS's state reset does exactly this). */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }

    switch(pname)
    {
        case GL_VERTEX_ATTRIB_ARRAY_POINTER:
            *pointer = (void **)vao->attrib[index].binding_offset;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            break;
    }
}

/*
 glVertexAttribPointer, glVertexAttribIPointer and glVertexAttribLPointer
 specify the location and data format of the array of generic vertex attributes
 at index index to use when rendering. size specifies the number of components
 per attribute and must be 1, 2, 3, 4, or GL_BGRA. type specifies the data type
 of each component, and stride specifies the byte stride from one attribute to
 the next, allowing vertices and attributes to be packed into a single array
 or stored in separate arrays.
*/

void mglEnableVertexArrayAttrib(GLMContext ctx, GLuint vaobj, GLuint index)
{
    VertexArray *ptr;

    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    ptr = getVAO(ctx, vaobj);

    /* GL 4.6: if <vaobj> is not the name of an existing vertex-array
     * object, the error is GL_INVALID_OPERATION (not GL_INVALID_VALUE, which
     * is reserved for numeric indices like <index>). */
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    if ((ptr->enabled_attribs & (0x1 << index)) != 0)
        return;


    ptr->enabled_attribs |= (0x1 << index);

    ptr->dirty_bits |= DIRTY_VAO_ATTRIB;
    if ((ctx->state.vao) == ptr) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglDisableVertexArrayAttrib(GLMContext ctx, GLuint vaobj, GLuint index)
{
    VertexArray *ptr;

    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    ptr = getVAO(ctx, vaobj);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    if ((ptr->enabled_attribs & (0x1 << index)) == 0)
        return;


    ptr->enabled_attribs &= ~(0x1 << index);

    ptr->dirty_bits |= (DIRTY_VAO_ATTRIB | DIRTY_VAO_BUFFER_BASE);
    if ((ctx->state.vao) == ptr) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglEnableVertexAttribArray(GLMContext ctx, GLuint index)
{
    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    VertexArray *vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES keeps a default vertex array object alive; it has no attribute
         * state, so these calls are no-ops there rather than errors.  (CTS's
         * state reset runs them right after bindVertexArray(0).) */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }

    if ((vao->enabled_attribs & (0x1 << index)) != 0)
        return;


    vao->enabled_attribs |= (0x1 << index);

    vao->dirty_bits |= (DIRTY_VAO_ATTRIB | DIRTY_VAO_BUFFER_BASE);
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

void mglDisableVertexAttribArray(GLMContext ctx, GLuint index)
{
    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    VertexArray *vao = mglGetSafeCurrentVAO(ctx, __FUNCTION__);
    if (!vao) {
        /* GLES keeps a default vertex array object alive; it has no attribute
         * state, so these calls are no-ops there rather than errors.  (CTS's
         * state reset runs them right after bindVertexArray(0).) */
        if (ctx && ctx->is_es)
            return;
        ERROR_CHECK_RETURN(vao, GL_INVALID_OPERATION);
    }

    if ((vao->enabled_attribs & (0x1 << index)) == 0)
        return;


    vao->enabled_attribs &= ~(0x1 << index);
    vao->dirty_bits |= (DIRTY_VAO_ATTRIB | DIRTY_VAO_BUFFER_BASE);
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

/*
 glCreateVertexArrays returns n previously unused vertex array object
names in arrays, each representing a new vertex array object initialized to the default state.
 */
void mglCreateVertexArrays(GLMContext ctx, GLsizei n, GLuint *arrays)
{
    ERROR_CHECK_RETURN(arrays, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    while (n--)
    {
        GLuint name = getNewName(&(ctx->objects.vao_table));
        VertexArray *ptr = newVAO(ctx, name);
        if (!ptr)
            return;
        insertHashElement(&(ctx->objects.vao_table), name, ptr);
        *arrays++ = name;
    }
}

/*
 glVertexArrayElementBuffer binds a buffer object with id buffer to the
 element array buffer bind point of a vertex array object with id vaobj.
 If buffer is zero, any existing element array buffer binding to vaobj is removed.
 */
void mglVertexArrayElementBuffer(GLMContext ctx, GLuint vaobj, GLuint buffer)
{
    VertexArray *ptr;
    Buffer *buf_ptr;

    ptr = getVAO(ctx, vaobj);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    if (buffer == 0)
    {
        if (ptr->element_array.buffer != NULL) {
        }
        ptr->element_array.buffer = NULL;
        ptr->dirty_bits |= DIRTY_VAO_BUFFER_BASE;
        if ((ctx->state.vao) == ptr)
        {
            (ctx->state.buffers[_ELEMENT_ARRAY_BUFFER]) = NULL;
            (ctx->state.var.element_array_buffer_binding) = 0;
            mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
        }
        return;
    }

    buf_ptr = findBuffer(ctx, buffer);
    /* GL 4.6: INVALID_OPERATION if buffer is not zero and not an existing
     * buffer object (IsBuffer). */
    ERROR_CHECK_RETURN(buf_ptr, GL_INVALID_OPERATION);

    if (ptr->element_array.buffer != buf_ptr) {
    }
    ptr->element_array.buffer = buf_ptr;

    ptr->dirty_bits |= DIRTY_VAO_BUFFER_BASE;
    if ((ctx->state.vao) == ptr)
    {
        (ctx->state.buffers[_ELEMENT_ARRAY_BUFFER]) = buf_ptr;
        (ctx->state.var.element_array_buffer_binding) = buf_ptr->name;
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

static GLuint mglAttribBindingLimit(GLMContext ctx)
{
    GLuint limit = ctx ? (ctx->state.var).max_vertex_attrib_bindings : MAX_ATTRIBS;
    GLuint cap = MAX_ATTRIBS;
    if (cap > MGL_MAX_VERTEX_ATTRIB_BINDINGS)
        cap = MGL_MAX_VERTEX_ATTRIB_BINDINGS;
    if (limit == 0u || limit == 0x01010101u || limit > cap)
        limit = cap;
    return limit;
}

void setVertexBindingIndex(GLMContext ctx, VertexArray *vao, GLuint attribindex, GLuint bindingindex)
{
    ERROR_CHECK_RETURN(attribindex < MAX_ATTRIBS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(bindingindex < mglAttribBindingLimit(ctx), GL_INVALID_VALUE);

    VertexAttrib *attrib = &vao->attrib[attribindex];
    if (attrib->buffer_bindingindex == bindingindex)
    {
        return;
    }


    attrib->buffer_bindingindex = bindingindex;

    vao->dirty_bits |= DIRTY_VAO_ATTRIB | DIRTY_VAO_BUFFER_BASE;
    if ((ctx->state.vao) == vao) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglVertexAttribBinding(GLMContext ctx, GLuint attribindex, GLuint bindingindex)
{
    VertexArray *ptr;

    ptr = (ctx->state.vao);

    /* GL 4.6: "no vertex array object is bound" is INVALID_OPERATION, not
     * INVALID_VALUE.  The DSA (mglVertexArray*) variants below already use
     * INVALID_OPERATION; these non-DSA entry points were inconsistent. */
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setVertexBindingIndex(ctx, ptr, attribindex, bindingindex);
}

void mglVertexArrayAttribBinding(GLMContext ctx, GLuint vaobj, GLuint attribindex, GLuint bindingindex)
{
    VertexArray *ptr;

    ptr = getVAO(ctx, vaobj);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setVertexBindingIndex(ctx, ptr, attribindex, bindingindex);
}

void setAttribFormat(GLMContext ctx, VertexArray *vao, GLuint attribindex, GLint size, GLenum type, GLboolean normalized, GLuint relativeoffset)
{
    ERROR_CHECK_RETURN(attribindex < MAX_ATTRIBS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(relativeoffset <= (ctx->state.var).max_vertex_attrib_relative_offset, GL_INVALID_VALUE);

    /* GL_BGRA is an allowed size for certain packed types (INVALID_OPERATION
     * when mismatched — not INVALID_VALUE). */
    if (size == GL_BGRA) {
        ERROR_CHECK_RETURN(normalized == GL_TRUE, GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(type == GL_UNSIGNED_BYTE ||
                           type == GL_INT_2_10_10_10_REV ||
                           type == GL_UNSIGNED_INT_2_10_10_10_REV,
                           GL_INVALID_OPERATION);
    } else {
        switch (type)
        {
            case GL_INT_2_10_10_10_REV:
            case GL_UNSIGNED_INT_2_10_10_10_REV:
                ERROR_CHECK_RETURN(size == 4, GL_INVALID_OPERATION);
                break;

            case GL_UNSIGNED_INT_10F_11F_11F_REV:
                ERROR_CHECK_RETURN(size == 3, GL_INVALID_OPERATION);
                break;

            case GL_BYTE:
            case GL_UNSIGNED_BYTE:
            case GL_SHORT:
            case GL_UNSIGNED_SHORT:
            case GL_INT:
            case GL_UNSIGNED_INT:
            case GL_FIXED:
            case GL_FLOAT:
            case GL_HALF_FLOAT:
            case GL_DOUBLE:
                ERROR_CHECK_RETURN((size >= 1 && size <= 4), GL_INVALID_VALUE);
                break;

            default:
                ERROR_RETURN(GL_INVALID_ENUM);
        }
    }

    VertexAttrib *attrib = &vao->attrib[attribindex];
    if (attrib->size == (GLuint)size &&
        attrib->type == type &&
        attrib->normalized == (GLuint)normalized &&
        attrib->integer == 0 &&
        attrib->long_attribute == 0 &&
        attrib->relativeoffset == (GLintptr)relativeoffset)
    {
        return;
    }


    attrib->size = size;
    attrib->type = type;
    attrib->normalized = normalized;
    attrib->integer = 0;
    attrib->long_attribute = 0;
    attrib->relativeoffset = relativeoffset;

    vao->dirty_bits |= DIRTY_VAO_ATTRIB;
    if ((ctx->state.vao) == vao) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglVertexAttribFormat(GLMContext ctx, GLuint attribindex, GLint size, GLenum type, GLboolean normalized, GLuint relativeoffset)
{
    VertexArray *ptr;

    ptr = (ctx->state.vao);

    /* GL 4.6: "no vertex array object is bound" is INVALID_OPERATION, not
     * INVALID_VALUE.  The DSA (mglVertexArray*) variants below already use
     * INVALID_OPERATION; these non-DSA entry points were inconsistent. */
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setAttribFormat(ctx, ptr, attribindex, size, type, normalized, relativeoffset);
}

void mglVertexArrayAttribFormat(GLMContext ctx, GLuint vaobj, GLuint attribindex, GLint size, GLenum type, GLboolean normalized, GLuint relativeoffset)
{
    VertexArray *ptr;

    ptr = getVAO(ctx, vaobj);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setAttribFormat(ctx, ptr, attribindex, size, type, normalized, relativeoffset);
}

void setAttribIFormat(GLMContext ctx, VertexArray *vao, GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset)
{
    ERROR_CHECK_RETURN(attribindex < MAX_ATTRIBS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(relativeoffset <= (ctx->state.var).max_vertex_attrib_relative_offset, GL_INVALID_VALUE);

    switch(type)
    {
        case GL_BYTE:
        case GL_UNSIGNED_BYTE:
        case GL_SHORT:
        case GL_UNSIGNED_SHORT:
        case GL_INT:
        case GL_UNSIGNED_INT:
            ERROR_CHECK_RETURN((size >= 1 && size <=4), GL_INVALID_VALUE);
            break;

        case GL_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_2_10_10_10_REV:
            ERROR_CHECK_RETURN(size == 1, GL_INVALID_VALUE);
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    VertexAttrib *attrib = &vao->attrib[attribindex];
    if (attrib->size == (GLuint)size &&
        attrib->type == type &&
        attrib->normalized == 0 &&
        attrib->integer == 1 &&
        attrib->long_attribute == 0 &&
        attrib->relativeoffset == (GLintptr)relativeoffset)
    {
        return;
    }


    attrib->size = size;
    attrib->type = type;
    attrib->normalized = 0;
    attrib->integer = 1;
    attrib->long_attribute = 0;
    attrib->relativeoffset = relativeoffset;

    vao->dirty_bits |= DIRTY_VAO_ATTRIB;
    if ((ctx->state.vao) == vao) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglVertexAttribIFormat(GLMContext ctx, GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset)
{
    VertexArray *ptr;

    ptr = (ctx->state.vao);

    /* GL 4.6: "no vertex array object is bound" is INVALID_OPERATION, not
     * INVALID_VALUE.  The DSA (mglVertexArray*) variants below already use
     * INVALID_OPERATION; these non-DSA entry points were inconsistent. */
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setAttribIFormat(ctx, ptr, attribindex, size, type, relativeoffset);
}

void mglVertexArrayAttribIFormat(GLMContext ctx, GLuint vaobj, GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset)
{
    VertexArray *ptr;

    ptr = getVAO(ctx, vaobj);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setAttribIFormat(ctx, ptr, attribindex, size, type, relativeoffset);
}

void setAttribLFormat(GLMContext ctx, VertexArray *vao, GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset)
{
    ERROR_CHECK_RETURN(attribindex < MAX_ATTRIBS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(relativeoffset <= (ctx->state.var).max_vertex_attrib_relative_offset, GL_INVALID_VALUE);

    switch(type)
    {
        case GL_DOUBLE:
            ERROR_CHECK_RETURN((size >= 1 && size <=4), GL_INVALID_VALUE);
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    VertexAttrib *attrib = &vao->attrib[attribindex];
    if (attrib->size == (GLuint)size &&
        attrib->type == type &&
        attrib->normalized == 0 &&
        attrib->integer == 0 &&
        attrib->long_attribute == 1 &&
        attrib->relativeoffset == (GLintptr)relativeoffset)
    {
        return;
    }


    attrib->size = size;
    attrib->type = type;
    attrib->normalized = 0;
    attrib->integer = 0;
    attrib->long_attribute = 1;
    attrib->relativeoffset = relativeoffset;

    vao->dirty_bits |= DIRTY_VAO_ATTRIB;
    if ((ctx->state.vao) == vao) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglVertexAttribLFormat(GLMContext ctx, GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset)
{
    VertexArray *ptr;

    ptr = (ctx->state.vao);

    /* GL 4.6: "no vertex array object is bound" is INVALID_OPERATION, not
     * INVALID_VALUE.  The DSA (mglVertexArray*) variants below already use
     * INVALID_OPERATION; these non-DSA entry points were inconsistent. */
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setAttribLFormat(ctx, ptr, attribindex, size, type, relativeoffset);
}

void mglVertexArrayAttribLFormat(GLMContext ctx, GLuint vaobj, GLuint attribindex, GLint size, GLenum type, GLuint relativeoffset)
{
    VertexArray *ptr;

    ptr = getVAO(ctx, vaobj);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setAttribLFormat(ctx, ptr, attribindex, size, type, relativeoffset);
}

void mglVertexAttribDivisor(GLMContext ctx, GLuint index, GLuint divisor)
{
    VertexArray *ptr;

    ptr = (ctx->state.vao);

    /* GL 4.6: "no vertex array object is bound" is INVALID_OPERATION, not
     * INVALID_VALUE.  The DSA (mglVertexArray*) variants below already use
     * INVALID_OPERATION; these non-DSA entry points were inconsistent. */
    /* GLES has a default vertex array object, kept here as a NULL (ctx->state.vao)
     * rather than a real object.  A divisor set on it cannot do anything (no
     * attribute data), so accept and ignore it there; desktop core raises.
     * TODO: give ES a real default VAO object so this can go away. */
    if (!ptr) {
        if (ctx->is_es)
            return;
        ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    }
    ERROR_CHECK_RETURN(index < MAX_ATTRIBS, GL_INVALID_VALUE);

    if (ptr->attrib[index].divisor == divisor &&
        ptr->attrib[index].buffer_bindingindex == index &&
        ptr->bindings[index].divisor == divisor)
        return;


    ptr->attrib[index].buffer_bindingindex = index;
    ptr->attrib[index].divisor = divisor;
    ptr->bindings[index].divisor = divisor;
    ptr->dirty_bits |= DIRTY_VAO_ATTRIB | DIRTY_VAO_BUFFER_BASE;
    mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
}

void setBindingDivisor(GLMContext ctx, VertexArray *vao, GLuint bindingindex, GLuint divisor)
{
    ERROR_CHECK_RETURN(bindingindex < mglAttribBindingLimit(ctx), GL_INVALID_VALUE);

    GLboolean changed = (vao->bindings[bindingindex].divisor != divisor);
    if (!changed)
        return;


    vao->bindings[bindingindex].divisor = divisor;
    for (GLuint attrib = 0; attrib < MAX_ATTRIBS; attrib++) {
        if (vao->attrib[attrib].buffer_bindingindex == bindingindex) {
            vao->attrib[attrib].divisor = divisor;
        }
    }

    vao->dirty_bits |= DIRTY_VAO_ATTRIB | DIRTY_VAO_BUFFER_BASE;
    if ((ctx->state.vao) == vao) {
        mglFeMarkDirty(&ctx->state, MGL_FE_DIRTY_VERTEX_INPUT);
    ctx->fe_sync_dirty_mask |= (1u << 4 /* MGL_BLK_VERTEX_INPUT */);
    }
}

void mglVertexBindingDivisor(GLMContext ctx, GLuint bindingindex, GLuint divisor)
{
    VertexArray *ptr;

    ptr = (ctx->state.vao);

    /* GL 4.6: "no vertex array object is bound" is INVALID_OPERATION, not
     * INVALID_VALUE.  The DSA (mglVertexArray*) variants below already use
     * INVALID_OPERATION; these non-DSA entry points were inconsistent. */
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setBindingDivisor(ctx, ptr, bindingindex, divisor);
}

void mglVertexArrayBindingDivisor(GLMContext ctx, GLuint vaobj, GLuint bindingindex, GLuint divisor)
{
    VertexArray *ptr;

    ptr = getVAO(ctx, vaobj);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    setBindingDivisor(ctx, ptr, bindingindex, divisor);
}

void mglGetVertexArrayiv(GLMContext ctx, GLuint vaobj, GLenum pname, GLint *param)
{
    VertexArray *ptr = getVAO(ctx, vaobj);

    if (!param) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (vaobj == 0u || !ptr) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    switch (pname) {
        case GL_ELEMENT_ARRAY_BUFFER_BINDING:
            *param = ptr->element_array.buffer ? (GLint)ptr->element_array.buffer->name : 0;
            return;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }
}

void mglGetVertexArrayIndexediv(GLMContext ctx, GLuint vaobj, GLuint index, GLenum pname, GLint *param)
{
    VertexArray *ptr = getVAO(ctx, vaobj);

    if (!param) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }
    if (vaobj == 0u || !ptr) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }

    switch (pname) {
        case GL_VERTEX_ATTRIB_ARRAY_ENABLED:
        case GL_VERTEX_ATTRIB_ARRAY_SIZE:
        case GL_VERTEX_ATTRIB_ARRAY_STRIDE:
        case GL_VERTEX_ATTRIB_ARRAY_TYPE:
        case GL_VERTEX_ATTRIB_ARRAY_NORMALIZED:
        case GL_VERTEX_ATTRIB_ARRAY_INTEGER:
        case GL_VERTEX_ATTRIB_ARRAY_LONG:
        case GL_VERTEX_ATTRIB_ARRAY_DIVISOR:
        case GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING:
        case GL_VERTEX_ATTRIB_BINDING:
        case GL_VERTEX_ATTRIB_RELATIVE_OFFSET:
            if (index >= MAX_ATTRIBS) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            break;

        case GL_VERTEX_BINDING_BUFFER:
        case GL_VERTEX_BINDING_OFFSET:
        case GL_VERTEX_BINDING_STRIDE:
        case GL_VERTEX_BINDING_DIVISOR:
            if (index >= MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                ERROR_RETURN(GL_INVALID_VALUE);
                return;
            }
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            return;
    }

    VertexAttrib *attrib = &ptr->attrib[index < MAX_ATTRIBS ? index : 0];
    switch (pname) {
        case GL_VERTEX_ATTRIB_ARRAY_ENABLED:
            *param = (ptr->enabled_attribs & (1u << index)) ? GL_TRUE : GL_FALSE;
            return;
        case GL_VERTEX_ATTRIB_ARRAY_SIZE:
            *param = (GLint)attrib->size;
            return;
        case GL_VERTEX_ATTRIB_ARRAY_STRIDE:
            *param = (GLint)attrib->stride;
            return;
        case GL_VERTEX_ATTRIB_ARRAY_TYPE:
            *param = (GLint)attrib->type;
            return;
        case GL_VERTEX_ATTRIB_ARRAY_NORMALIZED:
            *param = (GLint)attrib->normalized;
            return;
        case GL_VERTEX_ATTRIB_ARRAY_INTEGER:
            *param = (GLint)attrib->integer;
            return;
        case GL_VERTEX_ATTRIB_ARRAY_LONG:
            *param = (GLint)attrib->long_attribute;
            return;
        case GL_VERTEX_ATTRIB_ARRAY_DIVISOR:
            if (attrib->buffer_bindingindex < MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
                *param = (GLint)ptr->bindings[attrib->buffer_bindingindex].divisor;
            } else {
                *param = (GLint)attrib->divisor;
            }
            return;
        case GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING:
        {
            Buffer *buffer = attrib->buffer;
            if (attrib->buffer_bindingindex < MGL_MAX_VERTEX_ATTRIB_BINDINGS &&
                ptr->bindings[attrib->buffer_bindingindex].buffer) {
                buffer = ptr->bindings[attrib->buffer_bindingindex].buffer;
            }
            *param = buffer ? (GLint)buffer->name : 0;
            return;
        }
        case GL_VERTEX_ATTRIB_BINDING:
            *param = (GLint)attrib->buffer_bindingindex;
            return;
        case GL_VERTEX_ATTRIB_RELATIVE_OFFSET:
            *param = (GLint)attrib->relativeoffset;
            return;

        case GL_VERTEX_BINDING_BUFFER:
        case GL_VERTEX_BINDING_OFFSET:
        case GL_VERTEX_BINDING_STRIDE:
        case GL_VERTEX_BINDING_DIVISOR:
        {
            BufferBinding *binding = &ptr->bindings[index];
            switch (pname) {
                case GL_VERTEX_BINDING_BUFFER:
                    *param = binding->buffer ? (GLint)binding->buffer->name : 0;
                    return;
                case GL_VERTEX_BINDING_OFFSET:
                    *param = (GLint)binding->offset;
                    return;
                case GL_VERTEX_BINDING_STRIDE:
                    *param = (GLint)binding->stride;
                    return;
                case GL_VERTEX_BINDING_DIVISOR:
                    *param = (GLint)binding->divisor;
                    return;
            }
        }
    }
}

void mglGetVertexArrayIndexed64iv(GLMContext ctx, GLuint vaobj, GLuint index, GLenum pname, GLint64 *param)
{
    if (!param) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    /* Spec: only VERTEX_BINDING_OFFSET is accepted; all other pnames are
     * INVALID_ENUM (do not forward to Indexediv — OFFSET+1 is BINDING_STRIDE). */
    if (pname != GL_VERTEX_BINDING_OFFSET) {
        ERROR_RETURN(GL_INVALID_ENUM);
        return;
    }

    VertexArray *ptr = getVAO(ctx, vaobj);
    if (vaobj == 0u || !ptr) {
        ERROR_RETURN(GL_INVALID_OPERATION);
        return;
    }
    if (index >= MGL_MAX_VERTEX_ATTRIB_BINDINGS) {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    *param = (GLint64)ptr->bindings[index].offset;
}
