/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_air_reflect.c
 * MGL
 *
 * Reflection export from the self-hosted GLSL frontend's MGLIRModule.
 * Produces the MGLShaderResource tables the GL query layer and the per-draw
 * binding paths consume, replacing the historical reflection step (which
 * delegated to the old SPIRV-Cross reflection step).
 */

#include "mgl_air_reflect.h"
#include "mgl_ir.h"
#include "mgl_buffer_layout.h"

#include <GL/glcorearb.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_program_reflection.h"
#include "glm_limits.h" /* MAX_ATTRIBS: attrib_names contract size */
#include "mgl_types_buffer.h" /* MAX_BINDABLE_BUFFERS */

static int air_u32_add(uint32_t a, uint32_t b, uint32_t *out)
{
    uint64_t value = (uint64_t)a + (uint64_t)b;
    if (!out || value > UINT32_MAX) {
        return -1;
    }
    *out = (uint32_t)value;
    return 0;
}

static int air_u32_mul(uint32_t a, uint32_t b, uint32_t *out)
{
    uint64_t value = (uint64_t)a * (uint64_t)b;
    if (!out || value > UINT32_MAX) {
        return -1;
    }
    *out = (uint32_t)value;
    return 0;
}

static int air_size_mul(size_t a, size_t b, size_t *out)
{
    if (!out || (b != 0 && a > SIZE_MAX / b)) {
        return -1;
    }
    *out = a * b;
    return 0;
}

/* GL resource names are user input and nested structs/arrays can make them
 * much longer than a convenient stack buffer.  Build names with a two-pass
 * formatter so reflection never publishes a silently truncated name. */
static char *air_format(const char *fmt, ...)
{
    if (!fmt) {
        return NULL;
    }
    va_list ap;
    va_start(ap, fmt);
    va_list copy;
    va_copy(copy, ap);
    int needed = vsnprintf(NULL, 0, fmt, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(ap);
        return NULL;
    }
    size_t bytes = (size_t)needed + 1u;
    if (bytes == 0 || bytes > SIZE_MAX) {
        va_end(ap);
        return NULL;
    }
    char *out = (char *)malloc(bytes);
    if (!out) {
        va_end(ap);
        return NULL;
    }
    if (vsnprintf(out, bytes, fmt, ap) != needed) {
        free(out);
        out = NULL;
    }
    va_end(ap);
    return out;
}

/* "path[i][j]..." for flat element `el` of array t, spelled over its first
 * `ndims` dimensions (all of them for an ordinary array). */
static char *air_element_path(const char *path, const MGLIRType *t,
                              uint32_t el, uint32_t ndims)
{
    if (t->aoa_dim_count < 2) {
        return air_format("%s[%u]", path, el);
    }
    uint32_t idx[MGLIR_MAX_ARRAY_DIMS];
    uint32_t rest = el;
    for (uint32_t d = t->aoa_dim_count; d > 0; d--) {
        idx[d - 1] = rest % t->aoa_dims[d - 1];
        rest /= t->aoa_dims[d - 1];
    }
    char *out = strdup(path);
    for (uint32_t d = 0; out && d < ndims; d++) {
        char *next = air_format("%s[%u]", out, idx[d]);
        free(out);
        out = next;
    }
    return out;
}

static SpirvUBOMember *air_leaf_alloc(SpirvUBOMember **out, uint32_t *count,
                                      uint32_t *cap)
{
    if (*count == *cap) {
        if (*cap > UINT32_MAX / 2u) {
            return NULL;
        }
        uint32_t ncap = *cap ? *cap * 2u : 8u;
        size_t bytes = 0;
        if (air_size_mul((size_t)ncap, sizeof(SpirvUBOMember), &bytes) != 0) {
            return NULL;
        }
        SpirvUBOMember *nl = (SpirvUBOMember *)realloc(*out, bytes);
        if (!nl) {
            return NULL;
        }
        *out = nl;
        *cap = ncap;
    }
    SpirvUBOMember *u = &(*out)[(*count)++];
    memset(u, 0, sizeof(*u));
    u->explicit_location = -1;
    u->location_offset = -1;
    return u;
}

static void air_set_leaf_explicit_locations(SpirvUBOMember *leaves,
                                            uint32_t start, uint32_t end,
                                            uint32_t loc)
{
    GLint next = (loc == UINT32_MAX) ? -1 : (GLint)loc;
    for (uint32_t i = start; i < end; i++) {
        leaves[i].explicit_location = next;
        if (next >= 0)
            next += mglUniformTypeLocationSpan(leaves[i].gl_type,
                                               leaves[i].size);
    }
}

static uint32_t air_named_symbol_location(const MGLIRModule *mod,
                                          const char *nm)
{
    if (!mod || !nm)
        return UINT32_MAX;
    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        const MGLIRSymbol *s = mod->symbols[i];
        if (s && s->name && strcmp(s->name, nm) == 0)
            return s->location;
    }
    return UINT32_MAX;
}

/* GL 4.6 §7.3.1.1: an array of arrays of basic types enumerates one entry
 * per innermost array, "path[i][j][0]" sized by the innermost dimension.
 * `packed`: top-level default-block arrays are stored tightly packed
 * (element size apart), not at the std140 array stride. */
static int air_push_aoa_rows(const MGLIRType *t, uint32_t off,
                             const char *path, int packed,
                             GLint inherit_top_size, GLint inherit_top_stride,
                             SpirvUBOMember **out, uint32_t *count,
                             uint32_t *cap)
{
    const MGLIRType *lt = t->elem_type;
    uint32_t inner = t->aoa_dims[t->aoa_dim_count - 1];
    uint32_t stride = t->layout.array_stride > 0
                          ? (uint32_t)t->layout.array_stride : 0u;
    uint32_t elem_bytes = packed && lt ? lt->layout.size : stride;
    for (uint32_t r = 0; r < t->array_size / inner; r++) {
        uint32_t row_off = 0;
        if (air_u32_mul(r * inner, elem_bytes, &row_off) != 0 ||
            air_u32_add(off, row_off, &row_off) != 0) {
            return -1;
        }
        char *rp = air_element_path(path, t, r * inner,
                                    t->aoa_dim_count - 1);
        char *name = rp ? air_format("%s[0]", rp) : NULL;
        free(rp);
        SpirvUBOMember *u = name ? air_leaf_alloc(out, count, cap) : NULL;
        if (!u) {
            free(name);
            return -1;
        }
        u->name = name;
        u->query_name = strdup(name);
        if (!u->query_name) {
            return -1;
        }
        u->size = (GLint)inner;
        u->array_stride = (GLint)stride;
        u->gl_type = mglAirGLTypeFromIR(lt);
        u->offset = row_off;
        u->matrix_stride = (lt && lt->kind == MGLIR_TYPE_MATRIX)
                               ? (GLint)lt->layout.matrix_stride
                               : (packed ? -1 : 0);
        u->is_row_major = (lt && lt->kind == MGLIR_TYPE_MATRIX &&
                           lt->row_major) ? GL_TRUE : GL_FALSE;
        u->location_offset = -1;
        u->explicit_location = -1;
        /* GL 4.6 Table 7.6: TOP_LEVEL_ARRAY_SIZE is the outermost declared
         * dimension of an array of arrays; ARRAY_SIZE stays the innermost.
         * TOP_LEVEL_ARRAY_STRIDE is the byte stride between a[i] and a[i+1]. */
        if (t->aoa_dim_count > 1) {
            uint32_t rest = 1u;
            uint32_t tls = 0u;
            u->top_level_array_size = (GLint)t->aoa_dims[0];
            for (uint32_t d = 1; d < t->aoa_dim_count; d++) {
                if (air_u32_mul(rest, t->aoa_dims[d], &rest) != 0) {
                    rest = 0u;
                    break;
                }
            }
            if (rest > 0u &&
                air_u32_mul(rest, elem_bytes ? elem_bytes : stride, &tls) == 0)
                u->top_level_array_stride = (GLint)tls;
            else
                u->top_level_array_stride = u->array_stride;
        } else {
            u->top_level_array_size = 1;
            u->top_level_array_stride = 0;
        }
        if (inherit_top_size > 1) {
            u->top_level_array_size = inherit_top_size;
            u->top_level_array_stride = inherit_top_stride;
        }
    }
    return 0;
}

GLuint mglAirGLTypeFromIR(const MGLIRType *t)
{
    if (!t) {
        return GL_INVALID_ENUM;
    }
    if (t->kind == MGLIR_TYPE_ARRAY) {
        return mglAirGLTypeFromIR(t->elem_type);
    }
    switch (t->kind) {
    case MGLIR_TYPE_SCALAR:
        switch (t->scalar) {
        case MGLIR_SCALAR_FLOAT:  return GL_FLOAT;
        case MGLIR_SCALAR_DOUBLE: return GL_DOUBLE;
        case MGLIR_SCALAR_INT:    return GL_INT;
        case MGLIR_SCALAR_UINT:   return GL_UNSIGNED_INT;
        case MGLIR_SCALAR_INT64:  return GL_INT64_ARB;
        case MGLIR_SCALAR_UINT64: return GL_UNSIGNED_INT64_ARB;
        case MGLIR_SCALAR_BOOL:   return GL_BOOL;
        default:                  return GL_FLOAT;
        }
    case MGLIR_TYPE_VECTOR: {
        GLuint base = (t->scalar == MGLIR_SCALAR_INT)    ? GL_INT_VEC2
                    : (t->scalar == MGLIR_SCALAR_UINT)   ? GL_UNSIGNED_INT_VEC2
                    : (t->scalar == MGLIR_SCALAR_INT64)  ? GL_INT64_VEC2_ARB
                    : (t->scalar == MGLIR_SCALAR_UINT64) ? GL_UNSIGNED_INT64_VEC2_ARB
                    : (t->scalar == MGLIR_SCALAR_BOOL)   ? GL_BOOL_VEC2
                    : (t->scalar == MGLIR_SCALAR_DOUBLE) ? GL_DOUBLE_VEC2
                                                        : GL_FLOAT_VEC2;
        return (GLuint)(base + t->cols - 2);
    }
    case MGLIR_TYPE_MATRIX: {
        /* Square matrices enumerate contiguously; matCxR non-square types
         * have their own enum block (GL 4.6 §22.4 / Table 22.2). */
        const GLboolean is_double = (t->scalar == MGLIR_SCALAR_DOUBLE);
        if (t->cols == t->rows) {
            return (GLuint)((is_double ? GL_DOUBLE_MAT2 : GL_FLOAT_MAT2) +
                            (t->cols - 2));
        }
        if (t->cols >= 2 && t->cols <= 4 && t->rows >= 2 && t->rows <= 4) {
            switch (t->cols * 10 + t->rows) {
            case 23: return is_double ? GL_DOUBLE_MAT2x3 : GL_FLOAT_MAT2x3;
            case 24: return is_double ? GL_DOUBLE_MAT2x4 : GL_FLOAT_MAT2x4;
            case 32: return is_double ? GL_DOUBLE_MAT3x2 : GL_FLOAT_MAT3x2;
            case 34: return is_double ? GL_DOUBLE_MAT3x4 : GL_FLOAT_MAT3x4;
            case 42: return is_double ? GL_DOUBLE_MAT4x2 : GL_FLOAT_MAT4x2;
            case 43: return is_double ? GL_DOUBLE_MAT4x3 : GL_FLOAT_MAT4x3;
            default: break;
            }
        }
        return (GLuint)((is_double ? GL_DOUBLE_MAT2 : GL_FLOAT_MAT2) +
                        (t->cols - 2));
    }
    case MGLIR_TYPE_ATOMIC_COUNTER:
        return GL_UNSIGNED_INT_ATOMIC_COUNTER;
    case MGLIR_TYPE_SAMPLER: {
        const GLboolean is_int = t->tex_storage == MGLIR_SCALAR_INT;
        const GLboolean is_uint = t->tex_storage == MGLIR_SCALAR_UINT;
        if (t->tex_depth && !is_int && !is_uint) {
            switch (t->tex_kind) {
            case MGLIR_TEX_1D:         return GL_SAMPLER_1D_SHADOW;
            case MGLIR_TEX_2D:         return GL_SAMPLER_2D_SHADOW;
            case MGLIR_TEX_CUBE:       return GL_SAMPLER_CUBE_SHADOW;
            case MGLIR_TEX_1D_ARRAY:   return GL_SAMPLER_1D_ARRAY_SHADOW;
            case MGLIR_TEX_2D_ARRAY:   return GL_SAMPLER_2D_ARRAY_SHADOW;
            case MGLIR_TEX_CUBE_ARRAY: return GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW;
            default:                   return GL_SAMPLER_2D_SHADOW;
            }
        }
#define MGL_SAMPLER_TYPE(_FLOAT, _INT, _UINT) \
        (is_int ? (_INT) : (is_uint ? (_UINT) : (_FLOAT)))
        switch (t->tex_kind) {
        case MGLIR_TEX_1D:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_1D, GL_INT_SAMPLER_1D,
                                    GL_UNSIGNED_INT_SAMPLER_1D);
        case MGLIR_TEX_2D:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_2D, GL_INT_SAMPLER_2D,
                                    GL_UNSIGNED_INT_SAMPLER_2D);
        case MGLIR_TEX_3D:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_3D, GL_INT_SAMPLER_3D,
                                    GL_UNSIGNED_INT_SAMPLER_3D);
        case MGLIR_TEX_CUBE:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_CUBE, GL_INT_SAMPLER_CUBE,
                                    GL_UNSIGNED_INT_SAMPLER_CUBE);
        case MGLIR_TEX_2D_RECT:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_2D_RECT,
                                    GL_INT_SAMPLER_2D_RECT,
                                    GL_UNSIGNED_INT_SAMPLER_2D_RECT);
        case MGLIR_TEX_1D_ARRAY:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_1D_ARRAY,
                                    GL_INT_SAMPLER_1D_ARRAY,
                                    GL_UNSIGNED_INT_SAMPLER_1D_ARRAY);
        case MGLIR_TEX_2D_ARRAY:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_2D_ARRAY,
                                    GL_INT_SAMPLER_2D_ARRAY,
                                    GL_UNSIGNED_INT_SAMPLER_2D_ARRAY);
        case MGLIR_TEX_CUBE_ARRAY:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_CUBE_MAP_ARRAY,
                                    GL_INT_SAMPLER_CUBE_MAP_ARRAY,
                                    GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY);
        case MGLIR_TEX_2D_MS:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_2D_MULTISAMPLE,
                                    GL_INT_SAMPLER_2D_MULTISAMPLE,
                                    GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE);
        case MGLIR_TEX_2D_MS_ARRAY:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_2D_MULTISAMPLE_ARRAY,
                                    GL_INT_SAMPLER_2D_MULTISAMPLE_ARRAY,
                                    GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY);
        case MGLIR_TEX_BUFFER:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_BUFFER, GL_INT_SAMPLER_BUFFER,
                                    GL_UNSIGNED_INT_SAMPLER_BUFFER);
        default:
            return MGL_SAMPLER_TYPE(GL_SAMPLER_2D, GL_INT_SAMPLER_2D,
                                    GL_UNSIGNED_INT_SAMPLER_2D);
        }
#undef MGL_SAMPLER_TYPE
    }
    case MGLIR_TYPE_IMAGE: {
        const GLboolean is_int = t->tex_storage == MGLIR_SCALAR_INT;
        const GLboolean is_uint = t->tex_storage == MGLIR_SCALAR_UINT;
#define MGL_IMAGE_TYPE(_FLOAT, _INT, _UINT) \
        (is_int ? (_INT) : (is_uint ? (_UINT) : (_FLOAT)))
        switch (t->tex_kind) {
        case MGLIR_TEX_1D:
            return MGL_IMAGE_TYPE(GL_IMAGE_1D, GL_INT_IMAGE_1D,
                                  GL_UNSIGNED_INT_IMAGE_1D);
        case MGLIR_TEX_2D:
            return MGL_IMAGE_TYPE(GL_IMAGE_2D, GL_INT_IMAGE_2D,
                                  GL_UNSIGNED_INT_IMAGE_2D);
        case MGLIR_TEX_3D:
            return MGL_IMAGE_TYPE(GL_IMAGE_3D, GL_INT_IMAGE_3D,
                                  GL_UNSIGNED_INT_IMAGE_3D);
        case MGLIR_TEX_CUBE:
            return MGL_IMAGE_TYPE(GL_IMAGE_CUBE, GL_INT_IMAGE_CUBE,
                                  GL_UNSIGNED_INT_IMAGE_CUBE);
        case MGLIR_TEX_2D_RECT:
            return MGL_IMAGE_TYPE(GL_IMAGE_2D_RECT, GL_INT_IMAGE_2D_RECT,
                                  GL_UNSIGNED_INT_IMAGE_2D_RECT);
        case MGLIR_TEX_1D_ARRAY:
            return MGL_IMAGE_TYPE(GL_IMAGE_1D_ARRAY, GL_INT_IMAGE_1D_ARRAY,
                                  GL_UNSIGNED_INT_IMAGE_1D_ARRAY);
        case MGLIR_TEX_2D_ARRAY:
            return MGL_IMAGE_TYPE(GL_IMAGE_2D_ARRAY, GL_INT_IMAGE_2D_ARRAY,
                                  GL_UNSIGNED_INT_IMAGE_2D_ARRAY);
        case MGLIR_TEX_CUBE_ARRAY:
            return MGL_IMAGE_TYPE(GL_IMAGE_CUBE_MAP_ARRAY,
                                  GL_INT_IMAGE_CUBE_MAP_ARRAY,
                                  GL_UNSIGNED_INT_IMAGE_CUBE_MAP_ARRAY);
        case MGLIR_TEX_2D_MS:
            return MGL_IMAGE_TYPE(GL_IMAGE_2D_MULTISAMPLE,
                                  GL_INT_IMAGE_2D_MULTISAMPLE,
                                  GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE);
        case MGLIR_TEX_2D_MS_ARRAY:
            return MGL_IMAGE_TYPE(GL_IMAGE_2D_MULTISAMPLE_ARRAY,
                                  GL_INT_IMAGE_2D_MULTISAMPLE_ARRAY,
                                  GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY);
        case MGLIR_TEX_BUFFER:
            return MGL_IMAGE_TYPE(GL_IMAGE_BUFFER, GL_INT_IMAGE_BUFFER,
                                  GL_UNSIGNED_INT_IMAGE_BUFFER);
        default:
            return MGL_IMAGE_TYPE(GL_IMAGE_2D, GL_INT_IMAGE_2D,
                                  GL_UNSIGNED_INT_IMAGE_2D);
        }
#undef MGL_IMAGE_TYPE
    }
    default:
        /* Struct-typed block members are not flattened into leaf uniforms
         * yet; report a benign valid type so the GL enumeration never
         * yields an invalid enum (CTS log printing dereferences the type
         * name table). */
        return GL_FLOAT;
    }
}

GLint mglAirGLArraySizeFromIR(const MGLIRType *t)
{
    if (!t) {
        return 0;
    }
    if (t->kind == MGLIR_TYPE_ARRAY) {
        return (GLint)t->array_size;   /* 0 = runtime array */
    }
    return 1;
}

static const MGLIRType *air_uniform_block_type(const MGLIRType *type)
{
    if (type && type->kind == MGLIR_TYPE_ARRAY) {
        type = type->elem_type;
    }
    return type && type->kind == MGLIR_TYPE_STRUCT && type->member_count > 0
        ? type : NULL;
}

/* True interface blocks (`uniform Block { ... }`) — not named struct
 * uniforms in the default block (`struct S{...}; uniform S s;`). */
static int air_symbol_is_ubo(const MGLIRSymbol *s)
{
    return s && s->is_interface_block && air_uniform_block_type(s->type);
}

static GLuint air_uniform_block_element_count(const MGLIRType *type)
{
    /* Length-1 instance arrays still need one Metal buffer slot and
     * `name[0].member` codegen against element slots. */
    return type && type->kind == MGLIR_TYPE_ARRAY && type->array_size > 0u
        ? type->array_size : 1u;
}

/* GL names interface blocks by the block name, not the instance: for
 * `uniform Colors { ... } uni_colors;` GetProgramResourceIndex(GL_UNIFORM_BLOCK)
 * must find "Colors".  The reflected symbol is named after the instance, so
 * rename the resource to the block name and keep the instance aside for
 * consumers that need to qualify member access. */
/* GL 4.6 §7.3.1.1 block-member flattening: nested struct fields become
 * dotted-path leaves (`nest.a`), arrays of structs enumerate every
 * element (`arr[0].x`, `arr[1].x`, ...), and arrays of scalars/vectors/
 * matrices stay one entry named `arr[0]` with size = element count.
 * Offsets are absolute within the block and come from the sema layout
 * pass, which caches member_offsets on every nested struct type. */
static int air_block_flatten(const MGLIRType *st, uint32_t base_off,
                             const char *prefix,
                             GLint top_size, GLint top_stride,
                             SpirvUBOMember **out, uint32_t *count,
                             uint32_t *cap)
{
    if (!st || st->kind != MGLIR_TYPE_STRUCT) {
        return -1;
    }
    for (uint32_t i = 0; i < st->member_count; i++) {
        const MGLIRType *mt = st->members[i];
        const char *mn = st->member_names[i];
        uint32_t member_offset = st->member_offsets
            ? st->member_offsets[i] : 0u;
        uint32_t off = 0;
        if (air_u32_add(base_off, member_offset, &off) != 0) {
            return -1;
        }
        char *path = air_format("%s%s%s", prefix, prefix[0] ? "." : "",
                                mn ? mn : "?");
        if (!path) {
            return -1;
        }

        if (mt->kind == MGLIR_TYPE_STRUCT) {
            if (air_block_flatten(mt, off, path, top_size, top_stride,
                                  out, count, cap) != 0) {
                free(path);
                return -1;
            }
            free(path);
            continue;
        }
        if (mt->kind == MGLIR_TYPE_ARRAY && mt->elem_type &&
            mt->elem_type->kind == MGLIR_TYPE_STRUCT) {
            uint32_t n = mt->array_size ? mt->array_size : 1u;
            uint32_t stride = mt->layout.array_stride > 0
                                  ? (uint32_t)mt->layout.array_stride
                                  : 0u;
            GLint child_size = top_size;
            GLint child_stride = top_stride;
            if (prefix[0] == '\0') {
                child_size = (GLint)n;
                child_stride = (GLint)stride;
            }
            for (uint32_t el = 0; el < n; el++) {
                char *epath = air_element_path(path, mt, el,
                                               mt->aoa_dim_count);
                if (!epath) {
                    free(path);
                    return -1;
                }
                uint32_t element_offset = 0;
                if (air_u32_mul(el, stride, &element_offset) != 0 ||
                    air_u32_add(off, element_offset, &element_offset) != 0 ||
                    air_block_flatten(mt->elem_type, element_offset, epath,
                                      child_size, child_stride,
                                      out, count, cap) != 0) {
                    free(epath);
                    free(path);
                    return -1;
                }
                free(epath);
            }
            free(path);
            continue;
        }

        /* Opaque members are separate sampler/image uniforms, not default-
         * block buffer leaves (GL 4.6 §4.1.7 / §7.6). */
        if (mt->kind == MGLIR_TYPE_SAMPLER || mt->kind == MGLIR_TYPE_IMAGE)
        {
            free(path);
            continue;
        }
        if (mt->kind == MGLIR_TYPE_ARRAY && mt->elem_type &&
            (mt->elem_type->kind == MGLIR_TYPE_SAMPLER ||
             mt->elem_type->kind == MGLIR_TYPE_IMAGE))
        {
            free(path);
            continue;
        }

        if (mt->kind == MGLIR_TYPE_ARRAY && mt->aoa_dim_count > 1) {
            int rc = air_push_aoa_rows(mt, off, path, 0, top_size, top_stride,
                                       out, count, cap);
            free(path);
            if (rc != 0) {
                return -1;
            }
            continue;
        }

        /* Leaf: scalar/vector/matrix or an array of those.  Array leaves
         * are one entry named with a "[0]" postfix at every path level
         * (GL 4.6 §7.3.1.1). */
        if (*count == *cap) {
            if (*cap > UINT32_MAX / 2u) {
                free(path);
                return -1;
            }
            uint32_t ncap = *cap ? *cap * 2u : 8u;
            size_t bytes = 0;
            if (air_size_mul((size_t)ncap, sizeof(SpirvUBOMember),
                             &bytes) != 0) {
                free(path);
                return -1;
            }
            SpirvUBOMember *nl =
                (SpirvUBOMember *)realloc(*out, bytes);
            if (!nl) {
                free(path);
                return -1;
            }
            *out = nl;
            *cap = ncap;
        }
        const MGLIRType *lt = (mt->kind == MGLIR_TYPE_ARRAY) ? mt->elem_type
                                                             : mt;
        SpirvUBOMember *u = &(*out)[(*count)++];
        memset(u, 0, sizeof(*u));
        u->explicit_location = -1;
        u->location_offset = -1;
        if (mt->kind == MGLIR_TYPE_ARRAY) {
            u->name = air_format("%s[0]", path);
            u->query_name = u->name ? strdup(u->name) : NULL;
            u->size = mglAirGLArraySizeFromIR(mt);
            u->array_stride = (GLint)mt->layout.array_stride;
        } else {
            u->name = strdup(path);
            u->query_name = u->name ? strdup(path) : NULL;
            u->size = 1;
            u->array_stride = 0;
        }
        free(path);
        if (!u->name || !u->query_name) {
            free((void *)u->name);
            free((void *)u->query_name);
            u->name = NULL;
            u->query_name = NULL;
            return -1;
        }
        u->gl_type = mglAirGLTypeFromIR(lt);
        u->offset = off;
        u->matrix_stride = (lt && lt->kind == MGLIR_TYPE_MATRIX)
                               ? (GLint)lt->layout.matrix_stride
                               : 0;
        u->is_row_major = (lt && lt->kind == MGLIR_TYPE_MATRIX && lt->row_major)
                              ? GL_TRUE
                              : GL_FALSE;
        u->location_offset = -1;
        u->explicit_location = -1;
        if (top_size > 1) {
            u->top_level_array_size = top_size;
            u->top_level_array_stride = top_stride;
        } else {
            u->top_level_array_size = 1;
            u->top_level_array_stride = 0;
        }
    }
    return 0;
}

/* Returns 0 on success, -1 on allocation failure. */
static int apply_block_interface_name(MGLShaderResource *res,
                                      const MGLIRType *type,
                                      const char *instance_name)
{
    const MGLIRType *block_type = air_uniform_block_type(type);
    if (!block_type || !block_type->name || !block_type->name[0] ||
        !res->name || strcmp(res->name, block_type->name) == 0) {
        return 0;
    }
    char *renamed = strdup(block_type->name);
    if (!renamed) {
        return -1;
    }
    free((void *)res->name);
    res->name = renamed;
    if (instance_name && instance_name[0]) {
        res->ubo_instance_name = strdup(instance_name);
        if (!res->ubo_instance_name) {
            return -1;
        }
        res->ubo_has_instance_name = GL_TRUE;
    }
    /* GL 4.6 §7.3.1.1: when a block is declared with an instance name, the
     * uniforms inside are reported as "<blockName>.<member>"; anonymous
     * blocks report the bare member name.  air_block_flatten bakes the
     * "[0]" postfix into leaf paths, so only the block prefix is added
     * here. */
    if (res->ubo_members && res->ubo_member_count > 0) {
        for (uint32_t m = 0; m < res->ubo_member_count; m++) {
            SpirvUBOMember *u = &res->ubo_members[m];
            if (!u->name) {
                continue;
            }
            char *qn = air_format("%s.%s", block_type->name, u->name);
            if (!qn) {
                return -1;
            }
            free((void *)u->query_name);
            u->query_name = qn;
        }
    }
    return 0;
}

/* GL 4.6 §7.3.1.1: named I/O interface-block members are queried as
 * "<blockType>.<member>"; anonymous blocks use the bare member name. */
static char *air_io_query_name(const MGLIRModule *mod, const MGLIRSymbol *s)
{
    const char *block_type = NULL;
    uint32_t i;

    if (!s || !s->name)
        return NULL;
    if (!s->block_name || !mod)
        return strdup(s->name);
    for (i = 0; i < mod->symbol_count; i++) {
        const MGLIRSymbol *inst = mod->symbols[i];
        const MGLIRType *bt;
        if (!inst || !inst->is_io_block || !inst->name)
            continue;
        if (strcmp(inst->name, s->block_name) != 0)
            continue;
        bt = inst->type;
        while (bt && bt->kind == MGLIR_TYPE_ARRAY)
            bt = bt->elem_type;
        if (bt && bt->name && bt->name[0])
            block_type = bt->name;
        break;
    }
    if (!block_type || strcmp(block_type, s->block_name) == 0)
        return strdup(s->name);
    return air_format("%s.%s", block_type, s->name);
}

static int air_apply_io_query_name(MGLShaderResourceList *list,
                                   const MGLIRModule *mod,
                                   const MGLIRSymbol *s)
{
    char *qn;
    MGLShaderResource *last;
    if (!s || !s->block_name)
        return 1;
    if (!list || list->count == 0)
        return 0;
    qn = air_io_query_name(mod, s);
    if (!qn)
        return 0;
    last = &list->list[list->count - 1];
    free((void *)last->name);
    last->name = qn;
    return 1;
}

/* True when a gl_* symbol is a backend builtin rather than a reflected
 * interface resource.  Flattened gl_PerVertex members keep block_name. */
static int air_skip_gl_symbol(const MGLIRSymbol *s)
{
    if (!s || !s->name || strncmp(s->name, "gl_", 3) != 0)
        return 0;
    if (s->qualifiers & MGL_AST_Q_UNIFORM)
        return 0;
    if (s->location != UINT32_MAX)
        return 0;
    if (s->block_name)
        return 0;
    return 1;
}

/* gl_PerVertex redecls flatten to members with block_name set, so they are
 * not skipped above.  They must still not consume user location slots:
 * codegen omits the same gl_* names (collectStageVarSyms) and stores
 * gl_Position at the builtin record header.  Auto-assigning them as
 * location 0 shifted TES user outputs (te_position) so XFB packed
 * te_value1 from the slot the kernel used for te_position. */
static int air_is_per_vertex_builtin_io(const MGLIRSymbol *s)
{
    if (!s || !s->name)
        return 0;
    if (s->qualifiers & MGL_AST_Q_UNIFORM)
        return 0;
    if (s->location != UINT32_MAX)
        return 0;
    return strcmp(s->name, "gl_Position") == 0 ||
           strcmp(s->name, "gl_PointSize") == 0 ||
           strcmp(s->name, "gl_ClipDistance") == 0 ||
           strcmp(s->name, "gl_CullDistance") == 0;
}

/* Location span of one stage input/output, derived from the shared rule
 * (mglVaryingLocationSpan, mgl_ir.h) so reflection cannot drift from the
 * codegen counters built on varyingLocationSpan.
 *
 * `strip_invocation` removes one array level first: the per-vertex dimension
 * of a plain (non-block) TCS/TES/GS per-vertex input, or of a plain TCS
 * output, is consumed as the per-vertex record index by collectStageVarSyms,
 * so it occupies no location.  Matches mgl_air_varsym.cpp's
 * `v.type = typeFromIR(s->type->elem_type)` stripping. */
static uint32_t air_reflect_io_span(const MGLIRType *t, int strip_invocation)
{
    if (!t)
        return 1u;
    if (strip_invocation && t->kind == MGLIR_TYPE_ARRAY && t->array_size > 0u &&
        t->elem_type) {
        t = t->elem_type;
    }
    if (t->kind == MGLIR_TYPE_STRUCT) {
        uint32_t total = 0u;
        for (uint32_t i = 0u; i < t->member_count; i++) {
            total += air_reflect_io_span(t->members[i], 0);
        }
        return total ? total : 1u;
    }
    if (t->kind == MGLIR_TYPE_ARRAY) {
        const MGLIRType *e = t->elem_type;
        if (e && e->kind == MGLIR_TYPE_STRUCT) {
            uint32_t n = t->array_size ? t->array_size : 1u;
            return n * air_reflect_io_span(e, 0);
        }
        int is_matrix = e && e->kind == MGLIR_TYPE_MATRIX;
        uint32_t cols = is_matrix ? e->cols : 0u;
        return mglVaryingLocationSpan(is_matrix, cols, 1, t->array_size);
    }
    if (t->kind == MGLIR_TYPE_MATRIX) {
        return mglVaryingLocationSpan(1, t->cols, 0, 0u);
    }
    return mglVaryingLocationSpan(0, 0u, 0, 0u);
}

/* Returns 1 on success, 0 on realloc failure (partial `r` is freed). */
static int push_resource(MGLShaderResourceList *list, const MGLIRSymbol *s,
                         const MGLIRType *type, GLuint location,
                         GLuint binding, int stage)
{
    if (!list || !s || !type) {
        return 0;
    }
    MGLShaderResource r;
    memset(&r, 0, sizeof(r));
    r.name = strdup(s->name);
    if (s->name && !r.name) {
        return 0;
    }
    r.location = location;
    r.location_explicit = (s->location != UINT32_MAX) ? GL_TRUE : GL_FALSE;
    if (s->index != UINT32_MAX)
        r.location_index = s->index;
    else if (stage == MGL_STAGE_FRAGMENT && (s->qualifiers & MGL_AST_Q_OUT))
        r.location_index = 0u; /* unspecified FS color index is 0 */
    else
        r.location_index = 0xffffffffu;
    r.gl_binding = binding;
    r.binding = binding;
    /* Resource reflection keeps the top-level array type for array size and
     * binding expansion, but sampler/image metadata must come from its
     * element type.  mglAirGLTypeFromIR(array) has no sampler case and would
     * otherwise silently report GL_FLOAT, causing integer texture arrays to
     * bind float fallback textures. */
    const MGLIRType *value_type = type;
    while (value_type && value_type->kind == MGLIR_TYPE_ARRAY)
        value_type = value_type->elem_type;
    r.gl_type = mglAirGLTypeFromIR(value_type ? value_type : type);
    r.gl_array_size = mglAirGLArraySizeFromIR(type);
    r.is_array = (type->kind == MGLIR_TYPE_ARRAY) ? GL_TRUE : GL_FALSE;
    r.is_per_patch = (s->qualifiers & MGL_AST_Q_PATCH) ? GL_TRUE : GL_FALSE;
    r.block_member = s->block_name ? GL_TRUE : GL_FALSE;
    r.stream = (s->stream >= 0) ? s->stream : 0;
    r.xfb_buffer = s->xfb_offset >= 0 ? s->xfb_buffer : -1;
    r.xfb_offset = s->xfb_offset >= 0 ? s->xfb_offset : -1;
    r.xfb_stride = s->xfb_offset >= 0 ? s->xfb_stride : -1;
    r.num_array_dims = (type->kind == MGLIR_TYPE_ARRAY) ? 1u : 0u;
    /* Per-vertex tessellation / geometry resources keep the invocation
     * dimension in gl_array_size, but codegen strips that dimension before
     * assigning record slots, so location accounting needs the shape inside
     * it.  Mirror mgl_air_varsym.cpp: TCS inputs and outputs, TES inputs and
     * GS inputs whose outermost dimension is the invocation (control point /
     * input vertex) index are the stripped ones; interface-block members and
     * patch variables keep their own array shape and stay 0 here. */
    r.gl_element_array_size = 0;
    {
        const GLuint q = s->qualifiers;
        const int perVertexInvocationDim =
            ((stage == MGL_STAGE_TESS_CONTROL && (q & (MGL_AST_Q_IN | MGL_AST_Q_OUT))) ||
             (stage == MGL_STAGE_TESS_EVALUATION && (q & MGL_AST_Q_IN)) ||
             (stage == MGL_STAGE_GEOMETRY && (q & MGL_AST_Q_IN)))
                ? 1
                : 0;
        if (perVertexInvocationDim && !(q & MGL_AST_Q_PATCH) && !s->block_name &&
            type->kind == MGLIR_TYPE_ARRAY && type->elem_type) {
            r.gl_element_array_size = mglAirGLArraySizeFromIR(type->elem_type);
        }
    }
    r.uniform_location = -1;
    r.sampler_unit = 0;
    r.sampler_unit_explicit = GL_FALSE;
    if (value_type && (value_type->kind == MGLIR_TYPE_SAMPLER ||
                       value_type->kind == MGLIR_TYPE_IMAGE)) {
        switch (value_type->tex_kind) {
        case MGLIR_TEX_1D:
        case MGLIR_TEX_1D_ARRAY:
            r.image_dim = MGL_IMAGE_DIM_1D;
            break;
        case MGLIR_TEX_3D:
            r.image_dim = MGL_IMAGE_DIM_3D;
            break;
        case MGLIR_TEX_CUBE:
        case MGLIR_TEX_CUBE_ARRAY:
            r.image_dim = MGL_IMAGE_DIM_CUBE;
            break;
        case MGLIR_TEX_2D_RECT:
            r.image_dim = MGL_IMAGE_DIM_RECT;
            break;
        case MGLIR_TEX_BUFFER:
            r.image_dim = MGL_IMAGE_DIM_BUFFER;
            break;
        case MGLIR_TEX_SUBPASS:
        case MGLIR_TEX_SUBPASS_MS:
            r.image_dim = MGL_IMAGE_DIM_SUBPASS_DATA;
            break;
        default:
            r.image_dim = MGL_IMAGE_DIM_2D;
            break;
        }
        r.image_arrayed =
            value_type->tex_kind == MGLIR_TEX_1D_ARRAY ||
            value_type->tex_kind == MGLIR_TEX_2D_ARRAY ||
            value_type->tex_kind == MGLIR_TEX_CUBE_ARRAY ||
            value_type->tex_kind == MGLIR_TEX_2D_MS_ARRAY;
        r.image_multisampled =
            value_type->tex_kind == MGLIR_TEX_2D_MS ||
            value_type->tex_kind == MGLIR_TEX_2D_MS_ARRAY ||
            value_type->tex_kind == MGLIR_TEX_SUBPASS_MS;
        r.texture_data_kind = value_type->tex_depth
            ? MGL_SHADER_TEXTURE_DATA_DEPTH
            : s->uses_float_atomic
                ? MGL_SHADER_TEXTURE_DATA_UINT
                : value_type->tex_storage == MGLIR_SCALAR_INT
                    ? MGL_SHADER_TEXTURE_DATA_SINT
                    : value_type->tex_storage == MGLIR_SCALAR_UINT
                        ? MGL_SHADER_TEXTURE_DATA_UINT
                        : MGL_SHADER_TEXTURE_DATA_FLOAT;
    }
    (void)stage;

    if (type->kind == MGLIR_TYPE_STRUCT && type->member_count > 0) {
        /* Semantic analysis computes interface-block layout before reflection.
         * Preserve the full block size so the renderer can isolate an indexed
         * range that is shorter than the shader's statically addressable data.
         * Without this, a short writable SSBO is bound directly and a later
         * CPU shadow upload can overwrite GPU-written bytes. */
        if (type->layout_valid) {
            r.required_size = type->layout.size;
        }
        r.ubo_member_count = 0;
        {
            SpirvUBOMember *leaves = NULL;
            uint32_t leaf_count = 0, leaf_cap = 0;
            int flatten_rc = air_block_flatten(type, 0u, "", 1, 0, &leaves,
                                               &leaf_count, &leaf_cap);
            if (flatten_rc == 0 && leaf_count > 0) {
                r.ubo_members = leaves;
                r.ubo_member_count = leaf_count;
            } else if (flatten_rc != 0) {
                for (uint32_t m = 0; m < leaf_count; m++) {
                    free((void *)leaves[m].name);
                    free((void *)leaves[m].query_name);
                }
                free(leaves);
                free((void *)r.name);
                free(r.ubo_array_bindings);
                /* The caller supplies the final diagnostic.  This path must
                 * still report failure so a partial block is never published
                 * as a valid resource. */
                return 0;
            }
        }
    }

    if (list->count == UINT32_MAX) {
        free((void *)r.name);
        if (r.ubo_members) {
            for (GLuint m = 0; m < r.ubo_member_count; m++) {
                free((void *)r.ubo_members[m].name);
                free(r.ubo_members[m].query_name);
            }
            free(r.ubo_members);
        }
        free(r.ubo_array_bindings);
        return 0;
    }
    size_t list_bytes = 0;
    if (air_size_mul((size_t)list->count + 1u,
                     sizeof(MGLShaderResource), &list_bytes) != 0) {
        free((void *)r.name);
        if (r.ubo_members) {
            for (GLuint m = 0; m < r.ubo_member_count; m++) {
                free((void *)r.ubo_members[m].name);
                free(r.ubo_members[m].query_name);
            }
            free(r.ubo_members);
        }
        free(r.ubo_array_bindings);
        return 0;
    }
    MGLShaderResource *nl = (MGLShaderResource *)realloc(
        list->list, list_bytes);
    if (!nl) {
        free((void *)r.name);
        if (r.ubo_members) {
            for (GLuint m = 0; m < r.ubo_member_count; m++) {
                free((void *)r.ubo_members[m].name);
                free(r.ubo_members[m].query_name);
            }
            free(r.ubo_members);
        }
        free(r.ubo_array_bindings);
        return 0;
    }
    list->list = nl;
    list->list[list->count++] = r;
    return 1;
}

/* Emit sampler/image leaves nested in a named struct uniform as standalone
 * resources (`s.c`, `s[0].c`, `s.b.a`).  Opaque types are not default-block
 * buffer members; CTS binds them via glUniform1i on the flattened path.
 * Returns 0 on allocation failure. */
static int air_push_opaque_leaves(MGLShaderResourceList *list,
                                  const MGLIRSymbol *owner,
                                  const MGLIRType *t, const char *prefix,
                                  uint32_t *texture_binding,
                                  uint32_t *sampler_binding, int stage,
                                  int want_image)
{
    if (!list || !owner || !t || !prefix || !texture_binding)
        return 1;
    if (t->kind == MGLIR_TYPE_STRUCT) {
        for (uint32_t i = 0; i < t->member_count; i++) {
            const MGLIRType *mt = t->members[i];
            const char *mn = t->member_names[i];
            char *path = air_format("%s.%s", prefix, mn ? mn : "?");
            if (!path) {
                return 0;
            }
            if (!air_push_opaque_leaves(list, owner, mt, path, texture_binding,
                                        sampler_binding, stage, want_image))
            {
                free(path);
                return 0;
            }
            free(path);
        }
        return 1;
    }
    if (t->kind == MGLIR_TYPE_ARRAY && t->elem_type &&
        t->elem_type->kind == MGLIR_TYPE_STRUCT) {
        uint32_t n = t->array_size ? t->array_size : 1u;
        for (uint32_t el = 0; el < n; el++) {
            char *epath = air_element_path(prefix, t, el, t->aoa_dim_count);
            if (!epath) {
                return 0;
            }
            if (!air_push_opaque_leaves(list, owner, t->elem_type, epath,
                                        texture_binding, sampler_binding, stage,
                                        want_image))
            {
                free(epath);
                return 0;
            }
            free(epath);
        }
        return 1;
    }
    const MGLIRType *base = t;
    while (base && base->kind == MGLIR_TYPE_ARRAY)
        base = base->elem_type;
    if (!base)
        return 1;
    if (want_image) {
        if (base->kind != MGLIR_TYPE_IMAGE)
            return 1;
    } else if (base->kind != MGLIR_TYPE_SAMPLER) {
        return 1;
    }
    if (!push_resource(list, owner, t, UINT32_MAX, *texture_binding, stage))
        return 0;
    if (list->count == 0)
        return 0;
    MGLShaderResource *last = &list->list[list->count - 1];
    char *resource_name = strdup(prefix);
    if (!resource_name) {
        return 0;
    }
    free((void *)last->name);
    last->name = resource_name;
    if (!want_image) {
        /* samplerBuffer has no Metal companion sampler (texture_buffer). */
        const int is_buf = base->tex_kind == MGLIR_TEX_BUFFER;
        last->resource_active = GL_TRUE;
        last->has_combined_sampler = is_buf ? GL_FALSE : GL_TRUE;
        last->combined_sampler_binding =
            (!is_buf && sampler_binding) ? *sampler_binding : 0u;
        last->uniform_location = mglSyntheticSamplerUniformLocation(
            stage, _SAMPLED_IMAGE_RES,
            sampler_binding ? *sampler_binding : 0u);
        if (owner->binding != UINT32_MAX) {
            last->gl_binding = owner->binding;
            last->binding_explicit = GL_TRUE;
            last->sampler_unit = (GLint)owner->binding;
        }
        GLuint elements = mglAirGLArraySizeFromIR(t);
        if (elements < 1u)
            elements = 1u;
        uint32_t next_texture = 0;
        if (air_u32_add(*texture_binding, elements, &next_texture) != 0) {
            return 0;
        }
        *texture_binding = next_texture;
        if (!is_buf && sampler_binding) {
            uint32_t next_sampler = 0;
            if (air_u32_add(*sampler_binding, elements, &next_sampler) != 0) {
                return 0;
            }
            *sampler_binding = next_sampler;
        }
    } else {
        last->sampler_unit = -1;
        if (owner->binding != UINT32_MAX) {
            last->gl_binding = owner->binding;
            last->binding_explicit = GL_TRUE;
            last->sampler_unit = (GLint)owner->binding;
        } else {
            last->gl_binding = 0;
        }
        last->uniform_location = mglSyntheticSamplerUniformLocation(
            stage, _STORAGE_IMAGE_RES, *texture_binding);
        GLuint elements = mglAirGLArraySizeFromIR(t);
        if (elements < 1u)
            elements = 1u;
        if (air_u32_add(*texture_binding, elements, texture_binding) != 0) {
            return 0;
        }
    }
    return 1;
}

static void destroy_list(MGLShaderResourceList *list)
{
    for (GLuint i = 0; i < list->count; i++) {
        MGLShaderResource *r = &list->list[i];
        free((void *)r->name);
        free(r->ubo_instance_name);
        if (r->ubo_members) {
            for (GLuint m = 0; m < r->ubo_member_count; m++) {
                free((void *)r->ubo_members[m].name);
                free(r->ubo_members[m].query_name);
            }
            free(r->ubo_members);
        }
        free(r->ubo_array_bindings);
    }
    free(list->list);
    list->list = NULL;
    list->count = 0;
}

static uint32_t air_reflect_attrib_location(const char *name,
                                             const char *const *attrib_names)
{
    if (name && attrib_names) {
        for (int i = 0; i < MAX_ATTRIBS; i++) {
            if (attrib_names[i] && strcmp(attrib_names[i], name) == 0) {
                return (uint32_t)i;
            }
        }
    }
    return UINT32_MAX;
}

/* Every failure path in the reflection body reports its reason through these
 * two helpers rather than spelling out the "err may be NULL" guard again at
 * each site (39 of them, 23 sharing the "out of memory" literal).
 * reflect_set_error is for the paths that still own scratch to free,
 * reflect_fail for the paths that report and return in one step. */
static void reflect_set_error(char *err, size_t errCap, const char *msg)
{
    if (err && errCap) {
        snprintf(err, errCap, "%s", msg);
    }
}

static int reflect_fail(char *err, size_t errCap, const char *msg)
{
    reflect_set_error(err, errCap, msg);
    return -1;
}

/* Reflection body.  Every failure path returns -1 with the reason already in
 * `err`; releasing the partially-built resource lists is the wrapper's job,
 * so no path here has to remember the teardown.  The individual paths still
 * free their own scratch (agg_types / agg_names / leaves / agg.name) first,
 * because those live in different block scopes and a single cleanup label
 * could not reach them. */
static const MGLFragDataBinding *air_reflect_find_frag_binding(
    const char *name,
    const MGLFragDataBinding *bindings,
    uint32_t binding_count)
{
    if (!name || !bindings || binding_count == 0u)
        return NULL;
    for (uint32_t i = 0u; i < binding_count; i++) {
        if (bindings[i].name && strcmp(bindings[i].name, name) == 0)
            return &bindings[i];
    }
    return NULL;
}

static int mglAirReflectModuleImpl(
    const MGLIRModule *mod, int stage, const char *const *attrib_names,
    const MGLFragDataBinding *frag_data_bindings,
    uint32_t frag_data_binding_count,
    MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES], char *err,
    size_t errCap)
{
    /* Plain (non-sampler) uniforms are packed by the AIR backend into a
     * single std140 struct buffer, so the exporter mirrors that: members
     * are collected here and emitted as one struct-packed resource the
     * renderer's STRUCT_PACKED path consumes. */
    MGLShaderResource agg;
    memset(&agg, 0, sizeof(agg));
    MGLIRType **agg_types = NULL;
    const char **agg_names = NULL;
    /* Owned qualified names for subroutine-uniform pack leaves ("op@fs");
     * agg_names only borrows them. */
    char **sub_qualified_names = NULL;
    uint32_t sub_qualified_count = 0;
    uint32_t agg_count = 0;
    uint32_t agg_size = 0;

    /* The AIR backend assigns buffer argument locations independently of
     * any legacy SPIR-V binding decoration: vertex stages start SSBOs at
     * hasBuffer + attrCount (plain-uniform pack first, then attributes),
     * UBOs after the SSBOs; fragment stages start both from 0.  The
     * exporter must mirror that so the renderer's Metal slots match the
     * air.location_index values the metallib actually declares. */
    int isVS = (stage == MGL_STAGE_VERTEX);
    uint32_t attrCount = 0, ssboCount = 0, uboSlotCount = 0, acCount = 0, hasPlain = 0;
    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        const MGLIRSymbol *s = mod->symbols[i];
        /* gl_-prefixed symbols are backend builtins (stage I/O like
         * gl_Position / gl_in) and are skipped — EXCEPT:
         *  - uniform-qualified ones: the legacy-GLSL frontend injects the
         *    fixed-function matrix uniforms (gl_ModelViewProjectionMatrix
         *    etc.) verbatim as regular uniforms, and
         *  - explicitly-located ones (location != UINT32_MAX): the legacy
         *    frontend injects gl_Vertex with layout(location = 0) so the
         *    implicit position attribute is bindable at the legacy slot.
         * Both must flow through reflection so the GL uniform/attribute
         * contract and the attrCount-driven slot math stay consistent with
         * the metallib the AIR backend emits (which counts every
         * VarSym::ATTR, gl_-prefixed or not). */
        if (s->is_function || air_skip_gl_symbol(s)) {
            continue;
        }
        uint32_t q = s->qualifiers;
        const MGLIRType *t = s->type;
        const MGLIRType *base_t = t;
        while (base_t && base_t->kind == MGLIR_TYPE_ARRAY)
            base_t = base_t->elem_type;
        if (isVS && (q & MGL_AST_Q_IN)) {
            /* One Metal/GL location per array element or matrix column, the
             * same span the codegen attrCount sums (varyingLocationSpan in
             * mgl_air_backend.cpp).  Counting 1 per symbol under-reported the
             * base for VS SSBO/UBO slots whenever an attribute was a matrix
             * or an array. */
            attrCount += air_reflect_io_span(t, 0);
        } else if ((q & MGL_AST_Q_UNIFORM) &&
                   base_t && base_t->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
            acCount++;
        } else if ((q & MGL_AST_Q_BUFFER) && !s->block_name) {
            /* Flattened anonymous SSBO members share the owning block's
             * Metal slot; only the block itself advances ssboCount.
             * Instance arrays (`buffer B {…} name[N]`) need N consecutive
             * Metal slots — match air_uniform_block_element_count used when
             * emitting the resources below (and AIR codegen). */
            if (air_u32_add(ssboCount, air_uniform_block_element_count(t),
                            &ssboCount) != 0) {
                return reflect_fail(err, errCap, "SSBO slot count overflow");
            }
        } else if ((q & MGL_AST_Q_UNIFORM) && !s->block_name &&
                   air_symbol_is_ubo(s)) {
            if (air_u32_add(uboSlotCount, air_uniform_block_element_count(t),
                            &uboSlotCount) != 0) {
                return reflect_fail(err, errCap, "UBO slot count overflow");
            }
        } else if ((q & MGL_AST_Q_UNIFORM) &&
                   base_t && base_t->kind != MGLIR_TYPE_SAMPLER &&
                   base_t && base_t->kind != MGLIR_TYPE_IMAGE &&
                   base_t->kind != MGLIR_TYPE_ATOMIC_COUNTER && !s->block_name &&
                   !air_symbol_is_ubo(s)) {
            hasPlain = 1;
        }
    }
    /* Where the stage's buffers sit in the Metal argument table: the AIR
     * backend declares the same slots from the same layout
     * (mgl_buffer_layout.h). */
    MGLBufferSlotCounts slotCounts;
    memset(&slotCounts, 0, sizeof(slotCounts));
    slotCounts.stage = stage;
    slotCounts.attr_slots = attrCount;
    slotCounts.has_plain_pack = hasPlain ? 1 : 0;
    slotCounts.ssbo_slots = ssboCount;
    slotCounts.ubo_slots = uboSlotCount;
    slotCounts.atomic_counter_slots = acCount;
    slotCounts.atomic_counter_limit = MAX_BINDABLE_BUFFERS;
    MGLBufferSlotLayout slotLayout;
    const int slotLayoutStatus =
        mglBufferSlotLayoutBuild(&slotCounts, &slotLayout);
    if (slotLayoutStatus == MGL_BUFFER_LAYOUT_ATOMIC_EXCEEDS) {
        return reflect_fail(err, errCap, "atomic counter Metal slots exceed MAX_BINDABLE_BUFFERS");
    }
    if (slotLayoutStatus != MGL_BUFFER_LAYOUT_OK) {
        return reflect_fail(err, errCap, "buffer slot count overflow");
    }
    uint32_t ssbo_binding = slotLayout.ssbo_base;
    uint32_t ubo_binding = slotLayout.ubo_base;
    uint32_t ac_binding = slotLayout.atomic_counter_base;

    /* Sampler / image Metal texture slots must match AIR metadata order
     * (sampled textures first, then storage images) — not GLSL declaration
     * order.  CTS shaders often declare `image2D` before `sampler2D`; a
     * single declaration-order walk swapped those slots and left
     * texelFetch reading the image texture (black). */
    uint32_t texture_binding = 0;
    uint32_t sampler_binding = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t i = 0; i < mod->symbol_count; i++) {
            const MGLIRSymbol *s = mod->symbols[i];
            if (!s || s->is_function || !(s->qualifiers & MGL_AST_Q_UNIFORM))
                continue;
            /* Inactive sampler: no uniform location, no Metal texture or
             * sampler slot (the backend skips the same symbols). */
            if (s->unreferenced_sampler)
                continue;
            if (s->name && strncmp(s->name, "gl_", 3) == 0 &&
                s->location == UINT32_MAX)
                continue;
            const MGLIRType *t = s->type;
            const MGLIRType *base_t = t;
            while (base_t && base_t->kind == MGLIR_TYPE_ARRAY)
                base_t = base_t->elem_type;
            if (pass == 0) {
                if (base_t && base_t->kind == MGLIR_TYPE_SAMPLER) {
                    GLuint location =
                        s->location != UINT32_MAX ? s->location : UINT32_MAX;
                    if (!push_resource(&lists[_SAMPLED_IMAGE_RES], s, t, location,
                                       texture_binding, stage)) {
                        return reflect_fail(err, errCap, "out of memory");
                    }
                    if (lists[_SAMPLED_IMAGE_RES].count == 0)
                        continue;
                    MGLShaderResource *last =
                        &lists[_SAMPLED_IMAGE_RES]
                             .list[lists[_SAMPLED_IMAGE_RES].count - 1];
                    if (s->binding != UINT32_MAX) {
                        last->gl_binding = s->binding;
                        last->binding_explicit = GL_TRUE;
                        /* layout(binding=N) sets the sampler uniform's initial
                         * texture-unit value (queried via GetUniformiv).  Array
                         * elements take N, N+1, … from sampler_unit + ordinal. */
                        last->sampler_unit = (GLint)s->binding;
                    }
                    last->resource_active = GL_TRUE;
                    {
                        const MGLIRType *leaf = base_t;
                        while (leaf && leaf->kind == MGLIR_TYPE_ARRAY)
                            leaf = leaf->elem_type;
                        const int is_buf =
                            leaf && leaf->kind == MGLIR_TYPE_SAMPLER &&
                            leaf->tex_kind == MGLIR_TEX_BUFFER;
                        const int no_smp = is_buf || (s->no_sampler_state != 0);
                        last->has_combined_sampler =
                            no_smp ? GL_FALSE : GL_TRUE;
                        last->combined_sampler_binding =
                            no_smp ? 0u : sampler_binding;
                        last->uniform_location =
                            (s->location != UINT32_MAX)
                                ? (GLint)s->location
                                : mglSyntheticSamplerUniformLocation(
                                      stage, _SAMPLED_IMAGE_RES,
                                      texture_binding);
                        GLuint elements = mglAirGLArraySizeFromIR(t);
                        if (elements < 1u) elements = 1u;
                        texture_binding += elements;
                        if (!no_smp)
                            sampler_binding += elements;
                    }
                } else if (base_t && base_t->kind == MGLIR_TYPE_STRUCT &&
                           !s->is_interface_block && !s->block_name) {
                    if (!air_push_opaque_leaves(&lists[_SAMPLED_IMAGE_RES], s, t,
                                                s->name, &texture_binding,
                                                &sampler_binding, stage, 0)) {
                        return reflect_fail(err, errCap, "out of memory");
                    }
                }
            } else {
                if (base_t && base_t->kind == MGLIR_TYPE_IMAGE) {
                    GLuint location =
                        s->location != UINT32_MAX ? s->location : UINT32_MAX;
                    if (!push_resource(&lists[_STORAGE_IMAGE_RES], s, t, location,
                                       texture_binding, stage)) {
                        return reflect_fail(err, errCap, "out of memory");
                    }
                    if (lists[_STORAGE_IMAGE_RES].count == 0)
                        continue;
                    MGLShaderResource *last =
                        &lists[_STORAGE_IMAGE_RES]
                             .list[lists[_STORAGE_IMAGE_RES].count - 1];
                    last->sampler_unit = -1;
                    if (s->binding != UINT32_MAX) {
                        last->gl_binding = s->binding;
                        last->binding_explicit = GL_TRUE;
                        /* Same as samplers: layout(binding=N) is the image-unit
                         * initial value for GetUniformiv / array expansion. */
                        last->sampler_unit = (GLint)s->binding;
                    } else {
                        /* Metal slot is texture_binding; the GL image unit
                         * defaults to 0 (GL 4.6 §7.10). Using the Metal slot
                         * here made compute shaders with an unbound
                         * samplerCubeArray + image2D write to unit 1. */
                        last->gl_binding = 0;
                    }
                    last->uniform_location =
                        (s->location != UINT32_MAX)
                            ? (GLint)s->location
                            : mglSyntheticSamplerUniformLocation(
                                  stage, _STORAGE_IMAGE_RES, texture_binding);
                    last->is_readonly =
                        ((s->qualifiers & MGL_AST_Q_READONLY) ||
                         (!(s->qualifiers & MGL_AST_Q_WRITEONLY) &&
                          !s->storage_written))
                            ? GL_TRUE : GL_FALSE;
                    GLuint elements = mglAirGLArraySizeFromIR(t);
                    if (elements < 1u) elements = 1u;
                    texture_binding += elements;
                } else if (base_t && base_t->kind == MGLIR_TYPE_STRUCT &&
                           !s->is_interface_block && !s->block_name) {
                    if (!air_push_opaque_leaves(&lists[_STORAGE_IMAGE_RES], s, t,
                                                s->name, &texture_binding,
                                                NULL, stage, 1)) {
                        return reflect_fail(err, errCap, "out of memory");
                    }
                }
            }
        }
    }
    /* Extra auto-location stride consumed by interface-block array
     * members (one location per element, see the Q_IN branch below).
     * Next user in/out slot: gl_PerVertex builtins stay in the resource
     * list at UINT32_MAX and must not advance these counters (codegen
     * skips the same names; using list.count assigned out_gs_1 to
     * location 1 while the kernel stored it at 0). */
    uint32_t next_user_in = 0;
    uint32_t next_user_out = 0;
    /* Vertex inputs with a fixed place (layout(location) or a bind) keep it;
     * the unbound ones must not land on it (see mglAttribLocReserve). */
    uint64_t reserved_in = 0;
    if (isVS) {
        for (uint32_t i = 0; i < mod->symbol_count; i++) {
            const MGLIRSymbol *s = mod->symbols[i];
            if (s->is_function || air_skip_gl_symbol(s) ||
                !(s->qualifiers & MGL_AST_Q_IN) ||
                air_is_per_vertex_builtin_io(s)) {
                continue;
            }
            uint32_t fixed = s->location != UINT32_MAX
                ? s->location
                : air_reflect_attrib_location(s->name, attrib_names);
            if (fixed != UINT32_MAX) {
                reserved_in = mglAttribLocReserve(
                    reserved_in, fixed, air_reflect_io_span(s->type, 0));
            }
        }
    }
    /* TCS/TES: patch and per-vertex I/O use separate location spaces
     * (matches assignStageVarSymLocations in mgl_air_varsym.cpp).  Reflection
     * used to share one counter, so TES←TCS name remapping picked the wrong
     * slot when a TES omitted earlier per-vertex outs or when patch outs
     * preceded them.  The same split applies to TCS/TES patch *inputs*: the
     * kernel keeps nextPatchInputLocation apart from nextInputLocation. */
    int isFS = (stage == MGL_STAGE_FRAGMENT);
    uint64_t fs_out_reserved = 0u;
    if (isFS) {
        for (uint32_t i = 0; i < mod->symbol_count; i++) {
            const MGLIRSymbol *s = mod->symbols[i];
            if (s->is_function || air_skip_gl_symbol(s) ||
                !(s->qualifiers & MGL_AST_Q_OUT) ||
                air_is_per_vertex_builtin_io(s)) {
                continue;
            }
            uint32_t span = air_reflect_io_span(s->type, 0);
            if (s->location != UINT32_MAX) {
                fs_out_reserved = mglAttribLocReserve(
                    fs_out_reserved, s->location, span);
            } else {
                const MGLFragDataBinding *fb = air_reflect_find_frag_binding(
                    s->name, frag_data_bindings, frag_data_binding_count);
                if (fb) {
                    fs_out_reserved = mglAttribLocReserve(
                        fs_out_reserved, fb->color_number, span);
                }
            }
        }
    }
    uint32_t tess_next_patch_in = 0;
    uint32_t tess_next_vertex_out = 0;
    uint32_t tess_next_patch_out = 0;
    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        const MGLIRSymbol *s = mod->symbols[i];
        /* gl_-prefixed symbols are backend builtins (stage I/O like
         * gl_Position / gl_in) and are skipped — EXCEPT:
         *  - uniform-qualified ones: the legacy-GLSL frontend injects the
         *    fixed-function matrix uniforms (gl_ModelViewProjectionMatrix
         *    etc.) verbatim as regular uniforms, and
         *  - explicitly-located ones (location != UINT32_MAX): the legacy
         *    frontend injects gl_Vertex with layout(location = 0) so the
         *    implicit position attribute is bindable at the legacy slot.
         * Both must flow through reflection so the GL uniform/attribute
         * contract and the attrCount-driven slot math stay consistent with
         * the metallib the AIR backend emits (which counts every
         * VarSym::ATTR, gl_-prefixed or not). */
        if (s->is_function || air_skip_gl_symbol(s)) {
            continue;
        }
        const MGLIRType *t = s->type;
        const MGLIRType *base_t = t;
        while (base_t && base_t->kind == MGLIR_TYPE_ARRAY)
            base_t = base_t->elem_type;
        uint32_t q = s->qualifiers;
        GLuint location = s->location != UINT32_MAX ? s->location : UINT32_MAX;

        /* Interface-block and inline-struct instances flatten into per-member
         * varying symbols (each with block_name == s->name); the struct-typed
         * instance symbol itself is not an interface resource.  Plain
         * named-struct varyings (`out S v;`) are not flattened by sema. */
        if (!s->block_name &&
            (q & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) &&
            !(q & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER)) &&
            (t->kind == MGLIR_TYPE_STRUCT ||
             (t->kind == MGLIR_TYPE_ARRAY && t->elem_type &&
              t->elem_type->kind == MGLIR_TYPE_STRUCT))) {
            int flattened = s->is_io_block != 0;
            if (!flattened && s->name) {
                for (uint32_t k = 0u; k < mod->symbol_count; k++) {
                    const MGLIRSymbol *ms = mod->symbols[k];
                    if (ms && ms->block_name &&
                        strcmp(ms->block_name, s->name) == 0) {
                        flattened = 1;
                        break;
                    }
                }
            }
            if (flattened) {
                continue;
            }
        }

        if (q & MGL_AST_Q_UNIFORM) {
            /* Samplers / images already pushed above (AIR slot order). */
            if (base_t && (base_t->kind == MGLIR_TYPE_SAMPLER ||
                           base_t->kind == MGLIR_TYPE_IMAGE))
                continue;
            if (base_t && base_t->kind == MGLIR_TYPE_ATOMIC_COUNTER) {
                if (!push_resource(&lists[_ATOMIC_COUNTER_RES], s, t, location,
                                   ac_binding++, stage)) {
                    reflect_set_error(err, errCap, "out of memory");
                    free(agg_types);
                    free(agg_names);
                    return -1;
                }
                if (lists[_ATOMIC_COUNTER_RES].count == 0)
                    continue;
                MGLShaderResource *last =
                    &lists[_ATOMIC_COUNTER_RES].list[
                        lists[_ATOMIC_COUNTER_RES].count - 1];
                if (s->binding != UINT32_MAX) {
                    last->gl_binding = s->binding;
                    last->binding_explicit = GL_TRUE;
                } else {
                    last->gl_binding = 0;
                }
                last->location = s->offset != UINT32_MAX ? s->offset : 0u;
                {
                    GLuint elements = mglAirGLArraySizeFromIR(t);
                    if (elements < 1u) elements = 1u;
                    last->required_size = elements * (GLuint)sizeof(GLuint);
                }
                continue;
            }
            if (s->block_name) {
                continue;   /* block member: covered by the block resource */
            }
            const MGLIRType *block_type = air_uniform_block_type(t);
            if (block_type && s->is_interface_block) {
                /* A block instance array is one GL block per element, backed
                 * by consecutive Metal buffer arguments.  Keep one reflected
                 * resource with per-element binding metadata so the common
                 * buffer mapper expands it at draw time. */
                GLuint block_count = air_uniform_block_element_count(t);
                if (!push_resource(&lists[_UNIFORM_BUFFER_RES], s, block_type,
                                   location, ubo_binding, stage)) {
                    reflect_set_error(err, errCap, "out of memory");
                    free(agg_types);
                    free(agg_names);
                    return -1;
                }
                if (lists[_UNIFORM_BUFFER_RES].count == 0)
                    continue;
                MGLShaderResource *last =
                    &lists[_UNIFORM_BUFFER_RES].list[
                        lists[_UNIFORM_BUFFER_RES].count - 1];
                if (apply_block_interface_name(last, t, s->name) != 0) {
                    reflect_set_error(err, errCap, "out of memory");
                    free(agg_types);
                    free(agg_names);
                    return -1;
                }
                last->ubo_array_size = block_count;
                last->ubo_is_array =
                    (t->kind == MGLIR_TYPE_ARRAY && t->array_size > 0u)
                        ? GL_TRUE : GL_FALSE;
                if (last->ubo_is_array) {
                    last->ubo_array_bindings = (GLuint *)calloc(
                        block_count, sizeof(*last->ubo_array_bindings));
                    if (!last->ubo_array_bindings) {
                        reflect_set_error(err, errCap, "out of memory");
                        free(agg_types);
                        free(agg_names);
                        return -1;
                    }
                }
                /* GL 4.6 §7.6.2: initial binding is the layout qualifier,
                 * or zero otherwise; only a qualified array advances. */
                bool has_binding = s->binding != UINT32_MAX;
                last->gl_binding = has_binding ? s->binding : 0u;
                last->binding_explicit = has_binding;
                if (last->ubo_array_bindings && has_binding) {
                    for (GLuint element = 0; element < block_count; element++) {
                        last->ubo_array_bindings[element] =
                            s->binding + element;
                    }
                }
                ubo_binding += block_count;
                continue;
            }
            /* Plain uniform (including named struct uniforms): collect into
             * the packed aggregate.  Struct/array-of-struct are expanded to
             * GL leaf names (`s.a`, `s[0].b`) below when emitting agg. */
            if (agg_count == UINT32_MAX) {
                reflect_set_error(err, errCap, "too many uniforms");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            size_t agg_type_bytes = 0;
            if (air_size_mul((size_t)agg_count + 1u,
                             sizeof(MGLIRType *), &agg_type_bytes) != 0) {
                reflect_set_error(err, errCap, "uniform metadata overflow");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            MGLIRType **nt = (MGLIRType **)realloc(agg_types,
                                                    agg_type_bytes);
            if (!nt) {
                reflect_set_error(err, errCap, "out of memory");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            agg_types = nt;
            size_t agg_name_bytes = 0;
            if (air_size_mul((size_t)agg_count + 1u,
                             sizeof(const char *), &agg_name_bytes) != 0) {
                reflect_set_error(err, errCap, "uniform metadata overflow");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            const char **nn = (const char **)realloc(agg_names,
                                                      agg_name_bytes);
            if (!nn) {
                reflect_set_error(err, errCap, "out of memory");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            agg_names = nn;
            agg_types[agg_count] = (MGLIRType *)t;
            /* Subroutine uniforms are per-stage state (GL 4.6 §7.10);
             * qualify the pack leaf name the same way the AIR codegen's
             * collectUniforms pass does ("op@fs"), so two stages declaring
             * the same uniform name keep independent pack slots and
             * locations. */
            if (s->qualifiers & MGL_AST_Q_SUBROUTINE_UNIFORM) {
                /* `stage` here is the AIR ABI stage (MGLShaderStage):
                 * VS, FS, CS, TCS, TES, GS.  The tag must match the
                 * codegen's collectUniforms qualifier, which uses the same
                 * stage numbering. */
                static const char *const kTags[] = {
                    "vs", "fs", "cs", "tc", "te", "gs"
                };
                const char *tag = (stage >= 0 && stage <= 5)
                                      ? kTags[stage] : "s";
                size_t qn_cap = strlen(s->name) + strlen(tag) + 2u;
                char *qn = (char *)malloc(qn_cap);
                if (!qn) {
                    reflect_set_error(err, errCap, "out of memory");
                    free(agg_types);
                    free(agg_names);
                    return -1;
                }
                snprintf(qn, qn_cap, "%s@%s", s->name, tag);
                char **sqn = (char **)realloc(
                    sub_qualified_names,
                    (sub_qualified_count + 1) * sizeof(char *));
                if (!sqn) {
                    free(qn);
                    reflect_set_error(err, errCap, "out of memory");
                    free(agg_types);
                    free(agg_names);
                    return -1;
                }
                sub_qualified_names = sqn;
                sub_qualified_names[sub_qualified_count++] = qn;
                agg_names[agg_count] = qn;
            } else {
                agg_names[agg_count] = s->name;
            }
            agg_count++;
            continue;
        }
        if ((q & MGL_AST_Q_BUFFER) && !s->block_name) {
            /* Mirror UBO instance arrays: one reflected resource with a
             * per-element binding table so consecutive GL binding points
             * expand to consecutive Metal buffer arguments. */
            const MGLIRType *block_type = air_uniform_block_type(t);
            GLuint block_count = air_uniform_block_element_count(t);
            const MGLIRType *res_type = block_type ? block_type : t;
            if (!push_resource(&lists[_STORAGE_BUFFER_RES], s, res_type,
                               location, ssbo_binding, stage)) {
                reflect_set_error(err, errCap, "out of memory");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            if (lists[_STORAGE_BUFFER_RES].count == 0)
                continue;
            MGLShaderResource *ssbo_last =
                &lists[_STORAGE_BUFFER_RES].list[
                    lists[_STORAGE_BUFFER_RES].count - 1];
            if (apply_block_interface_name(ssbo_last, t, s->name) != 0) {
                reflect_set_error(err, errCap, "out of memory");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            ssbo_last->ubo_array_size = block_count;
            ssbo_last->ubo_is_array =
                (t->kind == MGLIR_TYPE_ARRAY && t->array_size > 0u)
                    ? GL_TRUE : GL_FALSE;
            if (ssbo_last->ubo_is_array) {
                ssbo_last->ubo_array_bindings = (GLuint *)calloc(
                    block_count, sizeof(*ssbo_last->ubo_array_bindings));
                if (!ssbo_last->ubo_array_bindings) {
                    reflect_set_error(err, errCap, "out of memory");
                    free(agg_types);
                    free(agg_names);
                    return -1;
                }
            }
            /* GL 4.6 §7.8: reset to the layout qualifier, or zero
             * otherwise.  The Metal slot advances independently. */
            bool has_binding = s->binding != UINT32_MAX;
            ssbo_last->gl_binding = has_binding ? s->binding : 0u;
            ssbo_last->binding_explicit = has_binding;
            ssbo_last->is_readonly =
                ((s->qualifiers & MGL_AST_Q_READONLY) ||
                 (!(s->qualifiers & MGL_AST_Q_WRITEONLY) &&
                  !s->storage_written))
                    ? GL_TRUE : GL_FALSE;
            if (ssbo_last->ubo_array_bindings && has_binding) {
                for (GLuint element = 0; element < block_count; element++) {
                    ssbo_last->ubo_array_bindings[element] =
                        s->binding + element;
                }
            }
            ssbo_binding += block_count;
        } else if (q & MGL_AST_Q_IN) {
            /* GL 4.6 §11.1.1: shader-text location, then BindAttribLocation
             * (VS only, as in assignStageVarSymLocations), then declaration
             * order.  Mirror assignStageVarSymLocations exactly:
             *  - per-vertex and per-patch inputs have separate counters;
             *  - an explicitly located input still steps the counter, so a
             *    sparse bind that lands *below* the running position must not
             *    rewind it (the kernel uses std::max).  Rewinding made the
             *    next auto-assigned input take a lower location than the
             *    kernel's [[attribute(N)]], and the vertex descriptor (indexed
             *    by the GL slot the application enabled) then left that
             *    attribute undefined. */
            if (location == UINT32_MAX && isVS) {
                location = air_reflect_attrib_location(s->name,
                                                       attrib_names);
            }
            uint32_t *next_in = (q & MGL_AST_Q_PATCH) ? &tess_next_patch_in
                                                      : &next_user_in;
            if (location == UINT32_MAX && !air_is_per_vertex_builtin_io(s)) {
                location = isVS
                    ? mglAttribLocFirstFree(reserved_in, *next_in,
                                            air_reflect_io_span(t, 0))
                    : *next_in;
            }
            if (!push_resource(&lists[_STAGE_INPUT_RES], s, t, location, 0,
                               stage) ||
                !air_apply_io_query_name(&lists[_STAGE_INPUT_RES], mod, s)) {
                reflect_set_error(err, errCap, "out of memory");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            /* Array / matrix inputs occupy one location per element or column
             * so glGetAttribLocation("a[i]") == base+i stays aligned with VAO
             * binds and the AIR vertex_input location_index sequence
             * (GL 4.6 §4.4.1).  The per-vertex dimension of a plain TCS/TES/
             * GS input is the record index, not a location. */
            if (!air_is_per_vertex_builtin_io(s) && location != UINT32_MAX) {
                int strip = (stage == MGL_STAGE_TESS_CONTROL ||
                             stage == MGL_STAGE_TESS_EVALUATION ||
                             stage == MGL_STAGE_GEOMETRY) &&
                            !(q & MGL_AST_Q_PATCH) && !s->block_name;
                uint32_t end = location + air_reflect_io_span(t, strip);
                if (end > *next_in)
                    *next_in = end;
            }
        } else if (q & MGL_AST_Q_OUT) {
            bool out_builtin = air_is_per_vertex_builtin_io(s) != 0;
            bool tess_out = (stage == MGL_STAGE_TESS_CONTROL ||
                             stage == MGL_STAGE_TESS_EVALUATION);
            const MGLIRType *span_t = t;
            /* A TCS per-vertex output array *is* the invocation axis: the
             * frontend requires it to exist and to be sized by
             * layout(vertices), and codegen consumes it as the record index
             * instead of as locations.  A TES output is plain per-vertex
             * storage, so an array there is a real array -- one location per
             * element -- which is what mgl_air_varsym.cpp (its TES-output
             * branch does not strip) and gl_element_array_size below (whose
             * per-vertex list has TES inputs but no TES outputs) both assume.
             * Stripping it here made the location counter disagree with both
             * and the next output overlapped the array. */
            if (stage == MGL_STAGE_TESS_CONTROL && !(q & MGL_AST_Q_PATCH) &&
                span_t->kind == MGLIR_TYPE_ARRAY && span_t->elem_type) {
                span_t = span_t->elem_type;
            }
            uint32_t out_span = air_reflect_io_span(span_t, 0);
            uint32_t *next_out = tess_out
                ? ((q & MGL_AST_Q_PATCH) ? &tess_next_patch_out
                                         : &tess_next_vertex_out)
                : &next_user_out;
            GLuint fs_loc_index = UINT32_MAX;
            if (isFS && !out_builtin) {
                if (s->location != UINT32_MAX) {
                    location = s->location;
                    fs_loc_index = (s->index != UINT32_MAX) ? s->index : 0u;
                } else {
                    const MGLFragDataBinding *fb = air_reflect_find_frag_binding(
                        s->name, frag_data_bindings, frag_data_binding_count);
                    if (fb) {
                        location = fb->color_number;
                        fs_loc_index = fb->index;
                    } else {
                        location = mglAttribLocFirstFree(
                            fs_out_reserved, 0u, out_span);
                        fs_out_reserved = mglAttribLocReserve(
                            fs_out_reserved, location, out_span);
                        fs_loc_index = 0u;
                    }
                }
            } else if (location == UINT32_MAX && !out_builtin) {
                location = *next_out;
            }
            if (!push_resource(&lists[_STAGE_OUTPUT_RES], s, t, location, 0,
                               stage) ||
                !air_apply_io_query_name(&lists[_STAGE_OUTPUT_RES], mod, s)) {
                reflect_set_error(err, errCap, "out of memory");
                free(agg_types);
                free(agg_names);
                return -1;
            }
            if (fs_loc_index != UINT32_MAX &&
                lists[_STAGE_OUTPUT_RES].count > 0) {
                lists[_STAGE_OUTPUT_RES]
                    .list[lists[_STAGE_OUTPUT_RES].count - 1]
                    .location_index = fs_loc_index;
            }
            /* Advance exactly like the kernel: every non-builtin output steps
             * its counter with max (never backwards), including an explicitly
             * located one.  Skipping the explicit case let the next auto
             * output collide with it and disagree with air.location_index
             * (GL 4.6 §4.4.1 auto-assignment must avoid explicit slots). */
            if (!out_builtin && location != UINT32_MAX) {
                uint32_t end = location + out_span;
                if (end > *next_out)
                    *next_out = end;
            }
        }
    }

    if (agg_count > 0) {
        /* std140 layout, mirroring the AIR backend's collectUniforms.
         * Named struct uniforms expand to leaf paths (`s.a`, `s[0].b`) so
         * glGetUniformLocation / glUniform match the GL default-block
         * contract; the AIR pack still stores one contiguous region per
         * top-level symbol (codegen uses bufferOffsets[symbol]). */
        SpirvUBOMember *leaves = NULL;
        uint32_t leaf_count = 0, leaf_cap = 0;
        uint32_t off = 0;
        for (uint32_t m = 0; m < agg_count; m++) {
            MGLIRType *ty = agg_types[m];
            const char *nm = agg_names[m];
            uint32_t leaf0 = leaf_count;
            uint32_t size = 0;
            if (mglIRComputeLayout(ty, MGLIR_LAYOUT_STD140, &size) != 0 ||
                ty->layout.alignment == 0) {
                for (uint32_t i = 0; i < leaf_count; i++) {
                    free((void *)leaves[i].name);
                    free(leaves[i].query_name);
                }
                free(leaves);
                free(agg_types);
                free(agg_names);
                return reflect_fail(err, errCap, "uniform layout overflow or invalid type");
            }
            uint32_t aligned_off = 0;
            if (air_u32_add(off, ty->layout.alignment - 1u, &aligned_off) != 0) {
                for (uint32_t i = 0; i < leaf_count; i++) {
                    free((void *)leaves[i].name);
                    free(leaves[i].query_name);
                }
                free(leaves);
                free(agg_types);
                free(agg_names);
                return reflect_fail(err, errCap, "uniform aggregate size overflow");
            }
            off = aligned_off & ~(ty->layout.alignment - 1u);
            const MGLIRType *st = air_uniform_block_type(ty);
            if (st) {
                if (ty->kind == MGLIR_TYPE_ARRAY && ty->elem_type) {
                    uint32_t n = ty->array_size ? ty->array_size : 1u;
                    uint32_t stride = ty->layout.array_stride > 0
                                          ? (uint32_t)ty->layout.array_stride
                                          : size / (n ? n : 1u);
                    for (uint32_t el = 0; el < n; el++) {
                        char *epath = air_element_path(
                            nm ? nm : "?", ty, el, ty->aoa_dim_count);
                        if (!epath) {
                            for (uint32_t i = 0; i < leaf_count; i++) {
                                free((void *)leaves[i].name);
                                free(leaves[i].query_name);
                            }
                            free(leaves);
                            free(agg_types);
                            free(agg_names);
                            return reflect_fail(err, errCap, "out of memory");
                        }
                        uint32_t element_offset = 0;
                        if (air_u32_mul(el, stride, &element_offset) != 0 ||
                            air_u32_add(off, element_offset, &element_offset)) {
                            free(epath);
                            for (uint32_t i = 0; i < leaf_count; i++) {
                                free((void *)leaves[i].name);
                                free(leaves[i].query_name);
                            }
                            free(leaves);
                            free(agg_types);
                            free(agg_names);
                            return reflect_fail(err, errCap, "uniform aggregate size overflow");
                        }
                        if (air_block_flatten(ty->elem_type,
                                              element_offset, epath,
                                              1, 0,
                                              &leaves, &leaf_count,
                                              &leaf_cap) != 0) {
                            free(epath);
                            for (uint32_t i = 0; i < leaf_count; i++) {
                                free((void *)leaves[i].name);
                                free(leaves[i].query_name);
                            }
                            free(leaves);
                            free(agg_types);
                            free(agg_names);
                            return reflect_fail(err, errCap, "out of memory");
                        }
                        free(epath);
                    }
                } else if (air_block_flatten(st, off, nm ? nm : "?",
                                             1, 0,
                                             &leaves, &leaf_count,
                                             &leaf_cap) != 0) {
                    for (uint32_t i = 0; i < leaf_count; i++) {
                        free((void *)leaves[i].name);
                        free(leaves[i].query_name);
                    }
                    free(leaves);
                    free(agg_types);
                    free(agg_names);
                    return reflect_fail(err, errCap, "out of memory");
                }
            } else if (ty->kind == MGLIR_TYPE_ARRAY && ty->aoa_dim_count > 1) {
                /* Default-block AOA uses the same std140 array_stride as
                 * collectUniforms / emitSSBOAggregateLoad. */
                if (air_push_aoa_rows(ty, off, nm ? nm : "?", 0, 1, 0, &leaves,
                                      &leaf_count, &leaf_cap) != 0) {
                    for (uint32_t i = 0; i < leaf_count; i++) {
                        free((void *)leaves[i].name);
                        free(leaves[i].query_name);
                    }
                    free(leaves);
                    free(agg_types);
                    free(agg_names);
                    return reflect_fail(err, errCap, "out of memory");
                }
            } else {
                if (leaf_count == leaf_cap) {
                    if (leaf_cap > UINT32_MAX / 2u) {
                        for (uint32_t i = 0; i < leaf_count; i++) {
                            free((void *)leaves[i].name);
                            free(leaves[i].query_name);
                        }
                        free(leaves);
                        free(agg_types);
                        free(agg_names);
                        return reflect_fail(err, errCap, "too many uniform members");
                    }
                    uint32_t ncap = leaf_cap ? leaf_cap * 2u : 8u;
                    size_t leaf_bytes = 0;
                    if (air_size_mul((size_t)ncap, sizeof(SpirvUBOMember),
                                     &leaf_bytes) != 0) {
                        for (uint32_t i = 0; i < leaf_count; i++) {
                            free((void *)leaves[i].name);
                            free(leaves[i].query_name);
                        }
                        free(leaves);
                        free(agg_types);
                        free(agg_names);
                        return reflect_fail(err, errCap, "uniform metadata overflow");
                    }
                    SpirvUBOMember *nl = (SpirvUBOMember *)realloc(
                        leaves, leaf_bytes);
                    if (!nl) {
                        for (uint32_t i = 0; i < leaf_count; i++) {
                            free((void *)leaves[i].name);
                            free(leaves[i].query_name);
                        }
                        free(leaves);
                        free(agg_types);
                        free(agg_names);
                        return reflect_fail(err, errCap, "out of memory");
                    }
                    leaves = nl;
                    leaf_cap = ncap;
                }
                SpirvUBOMember *u = &leaves[leaf_count++];
                memset(u, 0, sizeof(*u));
                u->name = (ty->kind == MGLIR_TYPE_ARRAY)
                              ? air_format("%s[0]", nm)
                              : strdup(nm);
                u->query_name = u->name ? strdup(u->name) : NULL;
                if (!u->name || !u->query_name) {
                    free((void *)u->name);
                    free((void *)u->query_name);
                    leaf_count--;
                    for (uint32_t i = 0; i < leaf_count; i++) {
                        free((void *)leaves[i].name);
                        free(leaves[i].query_name);
                    }
                    free(leaves);
                    free(agg_types);
                    free(agg_names);
                    return reflect_fail(err, errCap, "out of memory");
                }
                u->gl_type = mglAirGLTypeFromIR(ty);
                u->offset = off;
                u->array_stride = (ty->kind == MGLIR_TYPE_ARRAY)
                                      ? (GLint)ty->layout.array_stride
                                      : -1;
                u->matrix_stride = (ty->kind == MGLIR_TYPE_MATRIX)
                                       ? (GLint)ty->layout.matrix_stride
                                       : -1;
                u->is_row_major = GL_FALSE;
                u->size = mglAirGLArraySizeFromIR(ty);
                u->top_level_array_size = u->size;
                u->top_level_array_stride = u->array_stride;
            }
            air_set_leaf_explicit_locations(
                leaves, leaf0, leaf_count,
                air_named_symbol_location(mod, nm));
            if (air_u32_add(off, size, &off) != 0) {
                for (uint32_t i = 0; i < leaf_count; i++) {
                    free((void *)leaves[i].name);
                    free(leaves[i].query_name);
                }
                free(leaves);
                free(agg_types);
                free(agg_names);
                return reflect_fail(err, errCap, "uniform aggregate size overflow");
            }
        }
        for (uint32_t m = 0; m < leaf_count; m++)
            leaves[m].location_offset = (GLint)m;
        agg_size = off;
        char agg_name[64];
        snprintf(agg_name, sizeof(agg_name), "air_uniforms_s%d", stage);
        agg.name = strdup(agg_name);
        if (!agg.name) {
            for (uint32_t i = 0; i < leaf_count; i++) {
                free((void *)leaves[i].name);
                free(leaves[i].query_name);
            }
            free(leaves);
            free(agg_types);
            free(agg_names);
            return reflect_fail(err, errCap, "out of memory");
        }
        agg.ubo_members = leaves;
        agg.ubo_member_count = leaf_count;
        agg.required_size = agg_size;
        agg.uniform_location = -1;   /* assigned by the link pass per stage */
        agg.location = UINT32_MAX;   /* let the link pass assign locations */
        agg.gl_binding = 0;
        agg.binding = slotLayout.plain_base;
        MGLShaderResourceList *l = &lists[_UNIFORM_CONSTANT_RES];
        if (l->count == UINT32_MAX) {
            free((void *)agg.name);
            for (uint32_t i = 0; i < leaf_count; i++) {
                free((void *)leaves[i].name);
                free(leaves[i].query_name);
            }
            free(leaves);
            free(agg_types);
            free(agg_names);
            return reflect_fail(err, errCap, "too many uniform resources");
        }
        size_t resource_bytes = 0;
        if (air_size_mul((size_t)l->count + 1u,
                         sizeof(MGLShaderResource), &resource_bytes) != 0) {
            free((void *)agg.name);
            for (uint32_t i = 0; i < leaf_count; i++) {
                free((void *)leaves[i].name);
                free(leaves[i].query_name);
            }
            free(leaves);
            free(agg_types);
            free(agg_names);
            return reflect_fail(err, errCap, "uniform metadata overflow");
        }
        MGLShaderResource *nl = (MGLShaderResource *)realloc(
            l->list, resource_bytes);
        if (!nl) {
            free((void *)agg.name);
            for (uint32_t i = 0; i < leaf_count; i++) {
                free((void *)leaves[i].name);
                free(leaves[i].query_name);
            }
            free(leaves);
            free(agg_types);
            free(agg_names);
            return reflect_fail(err, errCap, "out of memory");
        }
        l->list = nl;
        l->list[l->count++] = agg;
        free(agg_types);
        free(agg_names);
    }
    if (sub_qualified_names) {
        for (uint32_t i = 0; i < sub_qualified_count; i++)
            free(sub_qualified_names[i]);
        free(sub_qualified_names);
    }
    return 0;
}

/* Thin wrapper: one teardown site for every failure the body can report. */
int mglAirReflectModuleEx(const MGLIRModule *mod, int stage,
                          const char *const *attrib_names,
                          const MGLFragDataBinding *frag_data_bindings,
                          uint32_t frag_data_binding_count,
                          MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES],
                          char *err, size_t errCap)
{
    if (!mod || !lists) {
        return reflect_fail(err, errCap, "bad args");
    }
    int rc = mglAirReflectModuleImpl(mod, stage, attrib_names,
                                     frag_data_bindings,
                                     frag_data_binding_count,
                                     lists, err, errCap);
    if (rc != 0) mglAirReflectDestroy(lists);
    return rc;
}

int mglAirReflectModule(const MGLIRModule *mod, int stage,
                        const char *const *attrib_names,
                        MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES],
                        char *err, size_t errCap)
{
    return mglAirReflectModuleEx(mod, stage, attrib_names, NULL, 0u,
                                 lists, err, errCap);
}

void mglAirReflectDestroy(MGLShaderResourceList lists[MGL_MAX_SHADER_RESOURCES])
{
    if (!lists) {
        return;
    }
    for (int i = 0; i < MGL_MAX_SHADER_RESOURCES; i++) {
        destroy_list(&lists[i]);
    }
}
