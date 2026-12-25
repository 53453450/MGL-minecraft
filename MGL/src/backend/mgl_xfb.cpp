/* SPDX-License-Identifier: LGPL-3.0-only */
/*
 * mgl_xfb.cpp — VS-only Transform Feedback capture/packing helpers and
 * shared pure geometry/tess layout utilities retained after retiring the
 * legacy immediate tessellation & draw stack.
 */

#include "mgl_draw_tess.h"

#include "mgl_air_tess_abi.h"
#include "mgl_buffer_backend.h"
#include "mgl_program_reflection.h"
#include "mgl_render_api_buffer.h"
#include "mgl_render_api_draw.h"
#include "mgl_render_values.h"
#include "mgl_types_buffer.h"
#include "mgl_vertex_format.h"

#include <CoreFoundation/CoreFoundation.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" Program *mglResolveProgramForStageFromState(GLMContext ctx, int stage);
extern "C" void mglRecordActivePrimitiveQueryDraw(GLMContext ctx,
                                                  GLuint64 generated,
                                                  GLuint64 written);

extern "C" GLenum mglTessRasterGLMode(const Program *tes)
{
    if (!tes) return GL_TRIANGLES;
    if (tes->tess_gen_point_mode) return GL_POINTS;
    if (tes->tess_gen_mode == GL_ISOLINES) return GL_LINES;
    return GL_TRIANGLES;
}

extern "C" int mglTessPlanNativeVertexDescriptor(
    const Program *tes, uint32_t tcs_output_stride,
    MGLTessNativeVertexPlan *out)
{
    if (!out || tcs_output_stride == 0u) return 0;
    memset(out, 0, sizeof(*out));
    out->stride = tcs_output_stride;
    out->attribs[0].index = 0u;
    out->attribs[0].format = mglRenderDoubleVertexAttribFloatFormat(4u);
    out->attribs[0].offset = 0u;
    out->n_attribs = 1u;
    out->attrib_count = 1u;
    const MGLShaderResourceList *inputs =
        tes ? &tes->shader_resources_list[_TESS_EVALUATION_SHADER][_STAGE_INPUT_RES]
            : nullptr;
    if (!inputs || !inputs->list) return 1;
    for (GLuint i = 0; i < inputs->count; i++) {
        const MGLShaderResource *input = &inputs->list[i];
        if (input->is_per_patch || input->location >= 30u) continue;
        const uint32_t format =
            mglRenderTessControlPointLocationFormat((uint64_t)input->gl_type);
        if (format == 0u) return 0;
        const uint32_t span = mglAIRResourceLocationSpan(input);
        for (uint32_t element = 0u; element < span; element++) {
            const uint32_t attribute = (uint32_t)input->location + 1u + element;
            if (attribute >= 32u) break;
            if (out->n_attribs >= 32u) return 0;
            out->attribs[out->n_attribs].index = attribute;
            out->attribs[out->n_attribs].format = format;
            out->attribs[out->n_attribs].offset =
                MGL_AIR_PER_VERTEX_STRIDE +
                ((uint32_t)input->location + element) * 16u;
            out->n_attribs++;
            if (attribute + 1u > out->attrib_count) {
                out->attrib_count = attribute + 1u;
            }
        }
    }
    return 1;
}

extern "C" void mglTessFillCaptureParams(uint32_t first,
                                         uint32_t records_per_instance,
                                         uint32_t base_instance,
                                         uint32_t out[3])
{
    if (!out) return;
    out[0] = first;
    out[1] = records_per_instance;
    out[2] = base_instance;
}

extern "C" bool mglTessPlanVertexCapture(Program *vs,
                                         uint32_t records_per_instance,
                                         uint32_t instance_count, uint32_t first,
                                         uint32_t base_instance,
                                         MGLTessVertexCapturePlan *out)
{
    if (!out || records_per_instance == 0u || instance_count == 0u) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    uint32_t stride = MGL_AIR_PER_VERTEX_STRIDE;
    if (vs) {
        stride = mglAIRPerVertexStrideForResources(
            &vs->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES]);
        if (stride < MGL_AIR_PER_VERTEX_STRIDE) {
            stride = MGL_AIR_PER_VERTEX_STRIDE;
        }
    }
    uint64_t size = 0u;
    uint64_t offset = 0u;
    if (mglRenderCheckedTessCaptureSize(
            (int64_t)records_per_instance, (int64_t)instance_count,
            (uint64_t)stride, (uint64_t)MGL_AIR_PER_VERTEX_STRIDE, &size,
            &offset) != 0) {
        return false;
    }
    out->records_per_instance = records_per_instance;
    out->capture_stride = stride;
    out->capture_size = size;
    out->capture_offset = offset;
    mglTessFillCaptureParams(first, records_per_instance, base_instance,
                             out->params);
    return true;
}

extern "C" void mglTessPackXFBFieldFromCarrier(uint32_t gl_type, const void *src,
                                               void *dst, uint32_t field_bytes)
{
    if (!src || !dst || field_bytes == 0u) return;
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    const uint32_t comps = field_bytes / sizeof(uint32_t);
    if (gl_type == GL_INT || gl_type == GL_INT_VEC2 || gl_type == GL_INT_VEC3 ||
        gl_type == GL_INT_VEC4) {
        for (uint32_t c = 0u; c < comps && c < 4u; c++) {
            float f = 0.f;
            memcpy(&f, in + c * 4u, sizeof(f));
            const int32_t iv = (int32_t)f;
            memcpy(out + c * 4u, &iv, sizeof(iv));
        }
        return;
    }
    if (gl_type == GL_UNSIGNED_INT || gl_type == GL_UNSIGNED_INT_VEC2 ||
        gl_type == GL_UNSIGNED_INT_VEC3 || gl_type == GL_UNSIGNED_INT_VEC4) {
        const int bitcast = (gl_type != GL_UNSIGNED_INT);
        for (uint32_t c = 0u; c < comps && c < 4u; c++) {
            float f = 0.f;
            memcpy(&f, in + c * 4u, sizeof(f));
            uint32_t uv;
            if (bitcast)
                memcpy(&uv, &f, sizeof(uv));
            else
                uv = (uint32_t)f;
            memcpy(out + c * 4u, &uv, sizeof(uv));
        }
        return;
    }
    if (gl_type == GL_DOUBLE || gl_type == GL_DOUBLE_VEC2 ||
        gl_type == GL_DOUBLE_VEC3 || gl_type == GL_DOUBLE_VEC4) {
        const uint32_t dcomps = field_bytes / (uint32_t)sizeof(double);
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < dcomps && c < 4u; c++) {
            memcpy(&tmp[c], in + c * 4u, sizeof(float));
        }
        for (uint32_t c = 0u; c < dcomps && c < 4u; c++) {
            const double dv = (double)tmp[c];
            memcpy(out + c * sizeof(double), &dv, sizeof(dv));
        }
        return;
    }
    if (gl_type == GL_DOUBLE_MAT2 || gl_type == GL_DOUBLE_MAT3 ||
        gl_type == GL_DOUBLE_MAT4 || gl_type == GL_DOUBLE_MAT2x3 ||
        gl_type == GL_DOUBLE_MAT2x4 || gl_type == GL_DOUBLE_MAT3x2 ||
        gl_type == GL_DOUBLE_MAT3x4 || gl_type == GL_DOUBLE_MAT4x2 ||
        gl_type == GL_DOUBLE_MAT4x3) {
        uint32_t cols = 0u, rows = 0u;
        switch (gl_type) {
            case GL_DOUBLE_MAT2: cols = 2u; rows = 2u; break;
            case GL_DOUBLE_MAT3: cols = 3u; rows = 3u; break;
            case GL_DOUBLE_MAT4: cols = 4u; rows = 4u; break;
            case GL_DOUBLE_MAT2x3: cols = 2u; rows = 3u; break;
            case GL_DOUBLE_MAT2x4: cols = 2u; rows = 4u; break;
            case GL_DOUBLE_MAT3x2: cols = 3u; rows = 2u; break;
            case GL_DOUBLE_MAT3x4: cols = 3u; rows = 4u; break;
            case GL_DOUBLE_MAT4x2: cols = 4u; rows = 2u; break;
            case GL_DOUBLE_MAT4x3: cols = 4u; rows = 3u; break;
            default: return;
        }
        const uint32_t col_stride = rows * (uint32_t)sizeof(double);
        if (field_bytes < cols * col_stride) return;
        for (uint32_t c = 0u; c < cols; c++) {
            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t r = 0u; r < rows; r++) {
                memcpy(&tmp[r], in + c * col_stride + r * 4u, sizeof(float));
            }
            for (uint32_t r = 0u; r < rows; r++) {
                const double dv = (double)tmp[r];
                memcpy(out + c * col_stride + r * sizeof(double), &dv, sizeof(dv));
            }
        }
        return;
    }
    if (gl_type == GL_FLOAT_MAT2) {
        memcpy(out + 0u, in + 0u, 8u);
        memcpy(out + 8u, in + 16u, 8u);
        return;
    }
    if (gl_type == GL_FLOAT_MAT3) {
        memcpy(out + 0u, in + 0u, 12u);
        memcpy(out + 12u, in + 16u, 12u);
        memcpy(out + 24u, in + 32u, 12u);
        return;
    }
    if (gl_type == GL_FLOAT_MAT4) {
        memcpy(out + 0u, in + 0u, 16u);
        memcpy(out + 16u, in + 16u, 16u);
        memcpy(out + 32u, in + 32u, 16u);
        memcpy(out + 48u, in + 48u, 16u);
        return;
    }
    if (out != in) {
        memcpy(out, in, field_bytes);
    }
}

static bool mglXfbGlTypeNeedsCarrierDecode(GLenum gl_type)
{
    switch (gl_type) {
    case GL_INT:
    case GL_INT_VEC2:
    case GL_INT_VEC3:
    case GL_INT_VEC4:
    case GL_UNSIGNED_INT:
    case GL_UNSIGNED_INT_VEC2:
    case GL_UNSIGNED_INT_VEC3:
    case GL_UNSIGNED_INT_VEC4:
    case GL_BOOL:
    case GL_BOOL_VEC2:
    case GL_BOOL_VEC3:
    case GL_BOOL_VEC4:
    case GL_DOUBLE:
    case GL_DOUBLE_VEC2:
    case GL_DOUBLE_VEC3:
    case GL_DOUBLE_VEC4:
    case GL_DOUBLE_MAT2:
    case GL_DOUBLE_MAT3:
    case GL_DOUBLE_MAT4:
    case GL_DOUBLE_MAT2x3:
    case GL_DOUBLE_MAT2x4:
    case GL_DOUBLE_MAT3x2:
    case GL_DOUBLE_MAT3x4:
    case GL_DOUBLE_MAT4x2:
    case GL_DOUBLE_MAT4x3:
        return true;
    default:
        return false;
    }
}

extern "C" void mglXfbDecodeIntCarriersInBytes(void *bytes, uint64_t nbytes,
                                               uint32_t stride,
                                               const Program *program,
                                               uint32_t buffer_index, int stage)
{
    if (!bytes || !program || stride == 0u || nbytes < stride) return;
    uint8_t *base = (uint8_t *)bytes;
    for (uint64_t off = 0u; off + stride <= nbytes; off += stride) {
        uint8_t *record = base + off;
        for (GLsizei vi = 0; vi < program->transform_feedback_varying_count; vi++) {
            const MGLTransformFeedbackVaryingPlan *plan =
                &program->transform_feedback_layout[vi];
            if (plan->buffer_index != buffer_index || plan->component_count == 0u)
                continue;
            const char *name = program->transform_feedback_varying_names[vi];
            if (!name || !name[0]) continue;
            const MGLShaderResource *out_res =
                mglProgramFindStageOutputForXFBName(
                    const_cast<Program *>(program), stage, name);
            if (!out_res || out_res->gl_type == 0u ||
                !mglXfbGlTypeNeedsCarrierDecode(out_res->gl_type))
                continue;
            const uint32_t field_off = plan->component_offset * 4u;
            const uint32_t field_bytes = plan->component_count * 4u;
            if ((uint64_t)field_off + field_bytes > stride) continue;
            const bool is_elem = (strchr(name, '[') != nullptr);
            if (!is_elem && out_res->is_array && out_res->gl_array_size > 1) {
                const uint32_t arr_n = (uint32_t)out_res->gl_array_size;
                const uint32_t elem_bytes = field_bytes / arr_n;
                if (elem_bytes > 0u && elem_bytes * arr_n == field_bytes) {
                    for (uint32_t ae = 0u; ae < arr_n; ae++) {
                        mglTessPackXFBFieldFromCarrier(
                            out_res->gl_type,
                            record + field_off + ae * elem_bytes,
                            record + field_off + ae * elem_bytes,
                            elem_bytes);
                    }
                    continue;
                }
            }
            mglTessPackXFBFieldFromCarrier(out_res->gl_type,
                                           record + field_off,
                                           record + field_off, field_bytes);
        }
    }
}

extern "C" uint64_t mglXfbSessionOffsetOr(uint64_t write_offset,
                                          uint64_t fallback)
{
    return write_offset <= (uint64_t)UINTPTR_MAX ? write_offset : fallback;
}

extern "C" int mglXfbRecordCountFits(uint64_t records)
{
    return records <= (uint64_t)UINTPTR_MAX ? 1 : 0;
}

extern "C" uint64_t mglXfbAdvanceWriteOffset(uint64_t current, uint64_t added);

extern "C" bool mglXfbPrimitiveModeAccepts(GLenum xfb_mode, GLenum draw_mode)
{
    if (xfb_mode == GL_POINTS) return draw_mode == GL_POINTS;
    if (xfb_mode == GL_LINES) {
        return draw_mode == GL_LINES || draw_mode == GL_LINE_LOOP ||
               draw_mode == GL_LINE_STRIP;
    }
    if (xfb_mode == GL_TRIANGLES) {
        return draw_mode == GL_TRIANGLES || draw_mode == GL_TRIANGLE_STRIP ||
               draw_mode == GL_TRIANGLE_FAN;
    }
    return false;
}

static uint32_t mglXfbVerticesPerPrimitive(GLenum xfb_mode)
{
    return xfb_mode == GL_POINTS ? 1u : (xfb_mode == GL_LINES ? 2u : 3u);
}

static uint32_t mglXfbVsDecompose(GLenum mode, uint32_t count, uint32_t *order)
{
    uint32_t prims = 0u;
    switch (mode) {
        case GL_POINTS: prims = count; break;
        case GL_LINES: prims = count / 2u; break;
        case GL_LINE_STRIP: prims = count > 1u ? count - 1u : 0u; break;
        case GL_LINE_LOOP: prims = count > 1u ? count : 0u; break;
        case GL_TRIANGLES: prims = count / 3u; break;
        case GL_TRIANGLE_STRIP:
        case GL_TRIANGLE_FAN: prims = count > 2u ? count - 2u : 0u; break;
        default: return 0u;
    }
    for (uint32_t p = 0u; order && p < prims; p++) {
        switch (mode) {
            case GL_POINTS: *order++ = p; break;
            case GL_LINES: *order++ = 2u * p; *order++ = 2u * p + 1u; break;
            case GL_LINE_STRIP: *order++ = p; *order++ = p + 1u; break;
            case GL_LINE_LOOP: *order++ = p; *order++ = (p + 1u) % count; break;
            case GL_TRIANGLES:
                *order++ = 3u * p; *order++ = 3u * p + 1u; *order++ = 3u * p + 2u;
                break;
            case GL_TRIANGLE_STRIP:
                *order++ = (p & 1u) ? p + 1u : p;
                *order++ = (p & 1u) ? p : p + 1u;
                *order++ = p + 2u;
                break;
            case GL_TRIANGLE_FAN:
                *order++ = 0u; *order++ = p + 1u; *order++ = p + 2u;
                break;
        }
    }
    return prims;
}

extern "C" bool mglXfbVsOnlyEligible(const Program *program)
{
    return program && !program->shader_slots[_GEOMETRY_SHADER] &&
           !program->shader_slots[_TESS_CONTROL_SHADER] &&
           !program->shader_slots[_TESS_EVALUATION_SHADER] &&
           program->transform_feedback_layout_valid &&
           program->transform_feedback_varying_count > 0;
}

static bool mglXfbTypeIsDouble(uint32_t gl_type)
{
    switch (gl_type) {
    case GL_DOUBLE:
    case GL_DOUBLE_VEC2:
    case GL_DOUBLE_VEC3:
    case GL_DOUBLE_VEC4:
    case GL_DOUBLE_MAT2:
    case GL_DOUBLE_MAT3:
    case GL_DOUBLE_MAT4:
    case GL_DOUBLE_MAT2x3:
    case GL_DOUBLE_MAT2x4:
    case GL_DOUBLE_MAT3x2:
    case GL_DOUBLE_MAT3x4:
    case GL_DOUBLE_MAT4x2:
    case GL_DOUBLE_MAT4x3:
        return true;
    default:
        return false;
    }
}

static bool mglXfbMatrixShape(uint32_t gl_type, uint32_t *columns,
                              uint32_t *rows)
{
    switch (gl_type) {
    case GL_FLOAT_MAT2: *columns = 2; *rows = 2; return true;
    case GL_FLOAT_MAT3: *columns = 3; *rows = 3; return true;
    case GL_FLOAT_MAT4: *columns = 4; *rows = 4; return true;
    case GL_FLOAT_MAT2x3: *columns = 2; *rows = 3; return true;
    case GL_FLOAT_MAT2x4: *columns = 2; *rows = 4; return true;
    case GL_FLOAT_MAT3x2: *columns = 3; *rows = 2; return true;
    case GL_FLOAT_MAT3x4: *columns = 3; *rows = 4; return true;
    case GL_FLOAT_MAT4x2: *columns = 4; *rows = 2; return true;
    case GL_FLOAT_MAT4x3: *columns = 4; *rows = 3; return true;
    case GL_DOUBLE_MAT2: *columns = 2; *rows = 2; return true;
    case GL_DOUBLE_MAT3: *columns = 3; *rows = 3; return true;
    case GL_DOUBLE_MAT4: *columns = 4; *rows = 4; return true;
    case GL_DOUBLE_MAT2x3: *columns = 2; *rows = 3; return true;
    case GL_DOUBLE_MAT2x4: *columns = 2; *rows = 4; return true;
    case GL_DOUBLE_MAT3x2: *columns = 3; *rows = 2; return true;
    case GL_DOUBLE_MAT3x4: *columns = 3; *rows = 4; return true;
    case GL_DOUBLE_MAT4x2: *columns = 4; *rows = 2; return true;
    case GL_DOUBLE_MAT4x3: *columns = 4; *rows = 3; return true;
    default: return false;
    }
}

extern "C" bool mglXfbPlanVsCapture(const Program *program, MGLXfbVsPlan *out)
{
    if (!out || !mglXfbVsOnlyEligible(program)) return false;
    memset(out, 0, sizeof(*out));
    const uint32_t buffer_count = program->transform_feedback_layout_buffer_count;
    if (buffer_count == 0u || buffer_count > MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS) {
        return false;
    }
    out->buffer_count = buffer_count;
    out->capture_stride = mglAIRPerVertexStrideForResources(
        &program->shader_resources_list[_VERTEX_SHADER][_STAGE_OUTPUT_RES]);
    const GLsizei varying_count = program->transform_feedback_varying_count;
    if (varying_count < 0 || (uint32_t)varying_count > MGL_MAX_TRANSFORM_FEEDBACK_VARYINGS) {
        return false;
    }
    out->field_count = (uint32_t)varying_count;
    for (uint32_t b = 0u; b < buffer_count; b++) {
        if (program->transform_feedback_explicit_stride[b] > out->buffer_stride[b]) {
            out->buffer_stride[b] = program->transform_feedback_explicit_stride[b];
        }
    }
    for (GLsizei varying = 0; varying < varying_count; varying++) {
        const MGLTransformFeedbackVaryingPlan *layout =
            &program->transform_feedback_layout[varying];
        MGLXfbVsField *field = &out->fields[varying];
        field->buffer_index = layout->buffer_index;
        field->component_offset = layout->component_offset;
        field->component_count = layout->component_count;
        if (layout->buffer_index >= buffer_count || layout->stream > 0) return false;
        if (layout->component_count > 0u) {
            const uint32_t end =
                (layout->component_offset + layout->component_count) * 4u;
            if (end > out->buffer_stride[layout->buffer_index]) {
                out->buffer_stride[layout->buffer_index] = end;
            }
        }
        const char *name = program->transform_feedback_varying_names[varying];
        if (layout->component_count == 0u || layout->stream < 0) continue;
        if (!name || !name[0]) return false;
        if (strcmp(name, "gl_Position") == 0 && layout->builtin) {
            field->source_offset = MGL_AIR_PER_VERTEX_POSITION_OFFSET;
            field->gl_type = GL_FLOAT_VEC4;
            field->has_source = 1u;
        } else if (strcmp(name, "gl_PointSize") == 0 && layout->builtin) {
            field->source_offset = MGL_AIR_PER_VERTEX_POINT_SIZE_OFFSET;
            field->gl_type = GL_FLOAT;
            field->has_source = 1u;
        } else {
            const char *bracket = strchr(name, '[');
            GLuint array_element = 0u;
            if (bracket) {
                char *end = nullptr;
                const unsigned long parsed = strtoul(bracket + 1, &end, 10);
                if (!end || *end != ']' || end[1] != '\0') return false;
                array_element = (GLuint)parsed;
            }
            const MGLShaderResource *output =
                mglProgramFindStageOutputForXFBName(
                    const_cast<Program *>(program), _VERTEX_SHADER, name);
            if (!output || output->location >= 0x0fffffffu) return false;
            uint32_t record_slot = (uint32_t)output->location;
            if (bracket) {
                const GLuint array_size =
                    output->gl_array_size > 0 ? (GLuint)output->gl_array_size : 1u;
                if (!output->is_array || array_element >= array_size) return false;
                record_slot += array_element;
            } else if (output->is_array) {
                return false;
            }
            field->source_offset = MGL_AIR_PER_VERTEX_STRIDE + record_slot * 16u;
            field->gl_type = (uint32_t)output->gl_type;
            field->has_source = 1u;
        }
        const uint32_t words_per_elem =
            mglXfbTypeIsDouble(field->gl_type) ? 2u : 1u;
        uint32_t cols = 0u, rows = 0u;
        if (mglXfbMatrixShape(field->gl_type, &cols, &rows)) {
            if (cols == 0u || rows == 0u ||
                cols * rows * words_per_elem != layout->component_count) {
                return false;
            }
            field->matrix_columns = (uint8_t)cols;
            field->matrix_rows = (uint8_t)rows;
        } else if (layout->component_count > 4u * words_per_elem) {
            return false;
        }
        const uint32_t end =
            (layout->component_offset + layout->component_count) * 4u;
        if (end > out->buffer_stride[layout->buffer_index]) {
            out->buffer_stride[layout->buffer_index] = end;
        }
    }
    return true;
}

extern "C" bool mglXfbPlanVsBufferDest(uint32_t record_count, uint32_t stride,
                                       int has_buffer, int64_t slot_offset,
                                       uint64_t session_offset,
                                       uint64_t visible_bytes,
                                       MGLXfbVsBufferDest *out)
{
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!has_buffer || slot_offset < 0 || stride == 0u ||
        session_offset >= visible_bytes) {
        out->skip = 1u;
        return true;
    }
    const uint64_t capacity = (visible_bytes - session_offset) / stride;
    uint64_t written = record_count < capacity ? record_count : capacity;
    if (written == 0u || written > UINT32_MAX / stride) {
        out->skip = 1u;
        return true;
    }
    const uint64_t dest = (uint64_t)slot_offset + session_offset;
    if (dest > UINT32_MAX) {
        out->skip = 1u;
        return true;
    }
    out->written_records = (uint32_t)written;
    out->written_bytes = (uint32_t)written * stride;
    out->destination_offset = (uint32_t)dest;
    return true;
}

extern "C" uint32_t mglXfbPackVsRecords(const MGLXfbVsPlan *plan, uint32_t buffer,
                                        const void *src, uint64_t src_offset,
                                        uint32_t src_stride,
                                        uint32_t record_count, void *dst,
                                        uint32_t dst_stride)
{
    if (!plan || !src || !dst || src_stride == 0u || dst_stride == 0u ||
        buffer >= plan->buffer_count) {
        return 0u;
    }
    const uint8_t *in = (const uint8_t *)src + src_offset;
    uint8_t *out = (uint8_t *)dst;
    for (uint32_t record = 0u; record < record_count; record++) {
        const uint8_t *src_record = in + (uint64_t)record * src_stride;
        uint8_t *dst_record = out + (uint64_t)record * dst_stride;
        for (uint32_t varying = 0u; varying < plan->field_count; varying++) {
            const MGLXfbVsField *field = &plan->fields[varying];
            if (field->buffer_index != buffer || !field->has_source) continue;
            const uint32_t dst_off = field->component_offset * 4u;
            const uint32_t field_bytes = field->component_count * 4u;
            if (field->matrix_columns > 1u) {
                const bool is_double = mglXfbTypeIsDouble(field->gl_type);
                const uint32_t col_bytes =
                    (uint32_t)field->matrix_rows * (is_double ? 8u : 4u);
                for (uint32_t c = 0u; c < field->matrix_columns; c++) {
                    const uint32_t col_dst_off = dst_off + c * col_bytes;
                    const uint8_t *col_src =
                        src_record + field->source_offset + c * 16u;
                    if (col_dst_off >= dst_stride ||
                        col_bytes > dst_stride - col_dst_off)
                        continue;
                    if (is_double) {
                        for (uint32_t r = 0u; r < field->matrix_rows; r++) {
                            float fv = 0.0f;
                            memcpy(&fv, col_src + r * 4u, sizeof(fv));
                            const double dv = (double)fv;
                            memcpy(dst_record + col_dst_off + r * 8u, &dv,
                                   sizeof(dv));
                        }
                    } else {
                        memcpy(dst_record + col_dst_off, col_src, col_bytes);
                    }
                }
                continue;
            }
            if (dst_off >= dst_stride || field_bytes > dst_stride - dst_off) continue;
            mglTessPackXFBFieldFromCarrier(
                field->gl_type, src_record + field->source_offset,
                dst_record + dst_off, field_bytes);
        }
    }
    return record_count;
}

extern "C" bool mglGeometryGatherIndices(const uint8_t *indexBytes,
                                         GLenum indexType, GLsizei count,
                                         int32_t baseVertex, bool restartEnabled,
                                         uint32_t restartIndex,
                                         uint32_t inputVertices,
                                         uint32_t **outGather,
                                         uint32_t *outGatherCount,
                                         uint32_t *outPrimitiveCount,
                                         uint32_t *outMaxIndex)
{
    if (!outGather || !outGatherCount || !outPrimitiveCount || !outMaxIndex) {
        return false;
    }
    const uint32_t elemBytes = mglRenderGLIndexElementSize((uint64_t)indexType);
    if (elemBytes == 0u || count <= 0 ||
        (uint64_t)elemBytes > UINT64_MAX / (uint64_t)(uint32_t)count) {
        return false;
    }
    const uint64_t bytesLen = (uint64_t)elemBytes * (uint64_t)(uint32_t)count;
    MGLRenderGeometryGatherResult result = {0};
    if (mglRenderGeometryGatherIndices(
            indexBytes, elemBytes, (uint32_t)count, bytesLen,
            restartEnabled ? 1 : 0, restartIndex, inputVertices, &result) != 0) {
        return false;
    }
    if (baseVertex != 0 && result.gather && result.gather_count > 0u) {
        uint32_t newMax = 0u;
        for (uint32_t i = 0u; i < result.gather_count; i++) {
            const int64_t v = (int64_t)result.gather[i] + (int64_t)baseVertex;
            if (v < 0) {
                free(result.gather);
                return false;
            }
            result.gather[i] = (uint32_t)v;
            if ((uint32_t)v > newMax) newMax = (uint32_t)v;
        }
        result.max_index = newMax;
    }
    *outGather = result.gather;
    *outGatherCount = result.gather_count;
    *outPrimitiveCount = result.primitive_count;
    *outMaxIndex = result.max_index;
    return true;
}

static int mglXfbFinishVsOnlyCapture(GLMContext ctx, GLenum mode, GLsizei count,
                                     GLsizei instanceCount,
                                     const MGLXfbVsPlan *plan, void *capture,
                                     uint64_t captureOffset,
                                     uint32_t capture_pitch,
                                     const uint32_t *draw_to_record,
                                     const uint32_t *expanded_records,
                                     uint32_t expanded_prim_count,
                                     void *(*buffer_contents)(void *buffer),
                                     void (*dispatch_error)(GLMContext ctx,
                                                            const char *where,
                                                            GLenum err))
{
    TransformFeedback *xfb = mglContextTransformFeedback(ctx);
    const uint8_t *captureBytes = (const uint8_t *)buffer_contents(capture);
    const uint32_t vpp = mglXfbVerticesPerPrimitive(xfb->primitive_mode);
    const uint32_t primsPerInstance = expanded_records
        ? expanded_prim_count
        : mglXfbVsDecompose(mode, (uint32_t)count, nullptr);
    const uint64_t primsTotal64 =
        (uint64_t)primsPerInstance * (uint64_t)(uint32_t)instanceCount;
    if (!captureBytes || capture_pitch == 0u ||
        !mglXfbRecordCountFits(primsTotal64 * vpp)) {
        CFRelease(capture);
        return 1;
    }
    const uint32_t primsTotal = (uint32_t)primsTotal64;

    MGLXfbVsBufferDest dests[MGL_MAX_TRANSFORM_FEEDBACK_BUFFERS] = {};
    uint32_t primsWritten = primsTotal;
    for (GLuint buffer = 0u; buffer < plan->buffer_count; buffer++) {
        if (plan->buffer_stride[buffer] == 0u) continue;
        BufferBaseTarget *slot = mglContextXFBBufferBinding(ctx, buffer);
        if (!slot) continue;
        BufferMap map = {0};
        map.buf = slot->buf;
        map.offset = slot->offset;
        map.size = slot->size;
        uint64_t visible =
            slot->buf ? mglBufferMapVisibleBackingBytes(
                            &map, slot->buf->size > 0 ? (size_t)slot->buf->size : 0u)
                      : 0u;
        uint64_t sessionOffset = mglXfbSessionOffsetOr(
            (uint64_t)xfb->buffer_write_offsets[buffer], visible);
        MGLXfbVsBufferDest *dest = &dests[buffer];
        if (!mglXfbPlanVsBufferDest(primsTotal * vpp,
                                    plan->buffer_stride[buffer],
                                    slot->buf != nullptr, slot->offset,
                                    sessionOffset, visible, dest) ||
            dest->skip) {
            primsWritten = 0u;
        } else if (dest->written_records / vpp < primsWritten) {
            primsWritten = dest->written_records / vpp;
        }
    }

    const uint32_t recordsWritten = primsWritten * vpp;
    uint8_t *gathered = nullptr;
    uint32_t *order = nullptr;
    if (recordsWritten > 0u) {
        gathered = (uint8_t *)malloc((size_t)recordsWritten * plan->capture_stride);
        order = (uint32_t *)malloc((size_t)primsPerInstance * vpp * sizeof(uint32_t));
        if (!gathered || !order) {
            free(gathered);
            free(order);
            if (dispatch_error) {
                dispatch_error(ctx, "vertexTransformFeedback",
                               GL_OUT_OF_MEMORY);
            }
            CFRelease(capture);
            return 1;
        }
        if (!expanded_records) {
            mglXfbVsDecompose(mode, (uint32_t)count, order);
        }
        const uint32_t perInstance = primsPerInstance * vpp;
        for (uint32_t r = 0u; r < recordsWritten; r++) {
            const uint32_t recordIdx = expanded_records
                ? expanded_records[r % perInstance]
                : (draw_to_record ? draw_to_record[order[r % perInstance]]
                                  : order[r % perInstance]);
            const uint64_t src =
                (uint64_t)(r / perInstance) * (uint64_t)capture_pitch +
                (uint64_t)recordIdx;
            memcpy(gathered + (size_t)r * plan->capture_stride,
                   captureBytes + captureOffset + src * plan->capture_stride,
                   plan->capture_stride);
        }
        free(order);
    }

    for (GLuint buffer = 0u; recordsWritten > 0u && buffer < plan->buffer_count; buffer++) {
        if (plan->buffer_stride[buffer] == 0u) continue;
        BufferBaseTarget *slot = mglContextXFBBufferBinding(ctx, buffer);
        if (!slot) continue;
        const uint32_t writtenBytes = recordsWritten * plan->buffer_stride[buffer];
        uint8_t *packed = (uint8_t *)calloc(1u, writtenBytes);
        if (!packed) {
            free(gathered);
            if (dispatch_error) {
                dispatch_error(ctx, "vertexTransformFeedback",
                               GL_OUT_OF_MEMORY);
            }
            CFRelease(capture);
            return 1;
        }
        const uint32_t destinationOffset = dests[buffer].destination_offset;
        {
            const uint8_t *existing = nullptr;
            MGLRenderBufferInfo existingInfo = {0};
            const bool shadowNewer = slot->buf->cpu_shadow_pending ||
                (slot->buf->data.dirty_bits & DIRTY_BUFFER_DATA);
            if (!shadowNewer && mglBufferMtl(slot->buf) &&
                mglRenderGetBufferInfo(mglBufferMtl(slot->buf), &existingInfo) == 0 &&
                destinationOffset + writtenBytes <= existingInfo.length) {
                existing = (const uint8_t *)buffer_contents(mglBufferMtl(slot->buf));
            }
            if (existing) {
                memcpy(packed, existing + destinationOffset, writtenBytes);
            } else if (slot->buf->data.buffer_data &&
                       (size_t)slot->buf->size >= destinationOffset + writtenBytes) {
                memcpy(packed,
                       (const uint8_t *)slot->buf->data.buffer_data + destinationOffset,
                       writtenBytes);
            }
        }
        mglXfbPackVsRecords(plan, buffer, gathered, 0u, plan->capture_stride,
                            recordsWritten, packed, plan->buffer_stride[buffer]);
        mglRendererBufferSubData(ctx, slot->buf, destinationOffset, writtenBytes, packed);
        if (mglBufferMtl(slot->buf)) {
            MGLRenderBufferInfo liveInfo = {0};
            if (mglRenderGetBufferInfo(mglBufferMtl(slot->buf), &liveInfo) == 0 &&
                destinationOffset + writtenBytes <= liveInfo.length) {
                uint8_t *liveBase = (uint8_t *)buffer_contents(mglBufferMtl(slot->buf));
                if (liveBase) memcpy(liveBase + destinationOffset, packed, writtenBytes);
            }
        }
        if (slot->buf->data.buffer_data &&
            (size_t)slot->buf->size >= destinationOffset + writtenBytes) {
            memcpy((uint8_t *)slot->buf->data.buffer_data + destinationOffset,
                   packed, writtenBytes);
        }
        mglRenderMarkBufferCPUWrite(slot->buf, (int64_t)destinationOffset, (int64_t)writtenBytes);
        free(packed);
        xfb->buffer_write_offsets[buffer] = mglXfbAdvanceWriteOffset(
            xfb->buffer_write_offsets[buffer], (uint64_t)writtenBytes);
    }
    free(gathered);

    xfb->primitives_generated += (GLuint64)primsTotal;
    xfb->primitives_written += (GLuint64)primsWritten;
    mglRecordActivePrimitiveQueryDraw(ctx, (GLuint64)primsTotal, (GLuint64)primsWritten);
    mglContextMarkFeDirty(ctx, MGL_FE_DIRTY_ALL);
    CFRelease(capture);
    if (mglContextRasterizerDiscardEnabled(ctx)) return 1;
    xfb->vs_capture_replay = GL_TRUE;
    return 0;
}

static bool mglXfbVsOnlyDrawPrelude(GLMContext ctx, GLenum mode, GLsizei count,
                                    GLsizei instanceCount,
                                    const MGLXfbVsDrawHostOps *ops,
                                    MGLXfbVsPlan *planOut)
{
    if (!ops || !ops->renderer || !ops->flush_command_buffer ||
        !ops->buffer_contents || !ops->mark_cb_has_work || !planOut) {
        return false;
    }
    if (!ctx || count <= 0 || instanceCount <= 0) return false;
    TransformFeedback *xfb = mglContextTransformFeedback(ctx);
    if (!xfb || !xfb->active || xfb->paused) return false;
    if (!mglXfbPrimitiveModeAccepts(xfb->primitive_mode, mode)) return false;
    Program *program = mglResolveProgramForStageFromState(ctx, _VERTEX_SHADER);
    memset(planOut, 0, sizeof(*planOut));
    return mglXfbPlanVsCapture(program, planOut);
}

extern "C" int mglXfbRunVsOnlyDraw(GLMContext ctx, GLenum mode, GLint first,
                                   GLsizei count, GLsizei instanceCount,
                                   GLuint baseInstance,
                                   const MGLXfbVsDrawHostOps *ops)
{
    if (!ops || !ops->capture_vs_positions || first < 0) return 0;
    MGLXfbVsPlan plan = {0};
    if (!mglXfbVsOnlyDrawPrelude(ctx, mode, count, instanceCount, ops, &plan)) {
        return 0;
    }
    uint64_t captureOffset = 0u;
    void *capture = ops->capture_vs_positions(ops->renderer, ctx, first, count,
                                              instanceCount, baseInstance,
                                              &captureOffset);
    if (!capture) return 0;
    ops->mark_cb_has_work(ops->renderer);
    ops->flush_command_buffer(ops->renderer, 1);
    return mglXfbFinishVsOnlyCapture(ctx, mode, count, instanceCount, &plan,
                                     capture, captureOffset, (uint32_t)count,
                                     nullptr, nullptr, 0u,
                                     ops->buffer_contents,
                                     ops->dispatch_error);
}

static bool mglXfbReadDrawIndex(const uint8_t *bytes, GLenum indexType,
                                uint32_t drawIdx, uint32_t *outIndex)
{
    if (!bytes || !outIndex) return false;
    switch (indexType) {
        case GL_UNSIGNED_BYTE:
            *outIndex = bytes[drawIdx];
            return true;
        case GL_UNSIGNED_SHORT:
            *outIndex = ((const uint16_t *)(const void *)bytes)[drawIdx];
            return true;
        case GL_UNSIGNED_INT:
            *outIndex = ((const uint32_t *)(const void *)bytes)[drawIdx];
            return true;
        default:
            return false;
    }
}

extern "C" int mglXfbRunVsOnlyDrawElements(GLMContext ctx, GLenum mode,
                                           GLsizei count, GLenum indexType,
                                           uint64_t index_offset,
                                           GLint baseVertex,
                                           GLsizei instanceCount,
                                           GLuint baseInstance, void *index_mtl,
                                           const MGLXfbVsDrawHostOps *ops)
{
    if (!ops || !ops->capture_vs_indexed || !index_mtl) return 0;
    MGLXfbVsPlan plan = {0};
    if (!mglXfbVsOnlyDrawPrelude(ctx, mode, count, instanceCount, ops, &plan)) {
        return 0;
    }
    const uint8_t *indexBytes = (const uint8_t *)ops->buffer_contents(index_mtl);
    if (!indexBytes) return 0;
    indexBytes += index_offset;
    const bool restartFixed = ctx->caps.primitive_restart_fixed_index != 0;
    const bool restartCustom = ctx->caps.primitive_restart != 0;
    const bool restartEnabled = restartFixed || restartCustom;
    uint32_t restartIndex = 0u;
    if (restartFixed) {
        if (indexType == GL_UNSIGNED_BYTE) restartIndex = 0xFFu;
        else if (indexType == GL_UNSIGNED_SHORT) restartIndex = 0xFFFFu;
        else restartIndex = 0xFFFFFFFFu;
    } else if (restartCustom) {
        restartIndex = ctx->state.var.primitive_restart_index;
    }

    uint32_t *draw_to_record = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    if (!draw_to_record) {
        if (ops->dispatch_error) {
            ops->dispatch_error(ctx, "vertexTransformFeedback",
                                GL_OUT_OF_MEMORY);
        }
        return 1;
    }
    uint32_t maxIndex = 0u;
    bool sawAnyVertex = false;
    bool sawRestart = false;
    std::vector<uint32_t> live_indices;
    live_indices.reserve((size_t)count);
    for (GLsizei i = 0; i < count; i++) {
        uint32_t idx = 0u;
        if (!mglXfbReadDrawIndex(indexBytes, indexType, (uint32_t)i, &idx)) {
            free(draw_to_record);
            return 0;
        }
        if (restartEnabled && idx == restartIndex) {
            sawRestart = true;
            draw_to_record[i] = UINT32_MAX;
            continue;
        }
        const int64_t attrib = (int64_t)idx + (int64_t)baseVertex;
        if (attrib < 0) {
            free(draw_to_record);
            return 0;
        }
        live_indices.push_back(idx);
        draw_to_record[i] = (uint32_t)attrib;
        if (!sawAnyVertex || (uint32_t)attrib > maxIndex) {
            maxIndex = (uint32_t)attrib;
            sawAnyVertex = true;
        }
    }

    if (sawRestart) {
        const uint32_t vpp = mglXfbVerticesPerPrimitive(
            mglContextTransformFeedback(ctx)->primitive_mode);
        std::vector<uint32_t> expanded;
        uint32_t totalPrims = 0u;
        GLsizei runStart = 0;
        while (runStart < count) {
            while (runStart < count && draw_to_record[runStart] == UINT32_MAX)
                runStart++;
            GLsizei runEnd = runStart;
            while (runEnd < count && draw_to_record[runEnd] != UINT32_MAX)
                runEnd++;
            const uint32_t runLen = (uint32_t)(runEnd - runStart);
            if (runLen > 0u) {
                const uint32_t runPrims = mglXfbVsDecompose(mode, runLen, nullptr);
                if (runPrims > 0u) {
                    std::vector<uint32_t> runOrder((size_t)runPrims * vpp);
                    mglXfbVsDecompose(mode, runLen, runOrder.data());
                    for (uint32_t k = 0u; k < runPrims * vpp; k++) {
                        expanded.push_back(draw_to_record[runStart + runOrder[k]]);
                    }
                    totalPrims += runPrims;
                }
            }
            runStart = runEnd;
        }
        if (totalPrims == 0u || !sawAnyVertex || live_indices.empty()) {
            free(draw_to_record);
            return 1;
        }
        uint64_t captureOffset = 0u;
        void *capture = nullptr;
        if (baseVertex == 0 && ops->capture_vs_positions) {
            capture = ops->capture_vs_positions(
                ops->renderer, ctx, 0, (GLsizei)(maxIndex + 1u),
                instanceCount, baseInstance, &captureOffset);
        } else if (ops->capture_vs_filtered_indices) {
            capture = ops->capture_vs_filtered_indices(
                ops->renderer, ctx, live_indices.data(),
                (uint32_t)live_indices.size(), baseVertex,
                instanceCount, baseInstance, maxIndex, &captureOffset);
        }
        if (!capture) {
            free(draw_to_record);
            return 0;
        }
        ops->mark_cb_has_work(ops->renderer);
        ops->flush_command_buffer(ops->renderer, 1);
        const int result = mglXfbFinishVsOnlyCapture(
            ctx, mode, count, instanceCount, &plan, capture, captureOffset,
            maxIndex + 1u, nullptr, expanded.data(), totalPrims,
            ops->buffer_contents, ops->dispatch_error);
        free(draw_to_record);
        return result;
    }

    uint64_t captureOffset = 0u;
    void *capture = ops->capture_vs_indexed(
        ops->renderer, ctx, index_mtl, indexType, index_offset, count,
        baseVertex, instanceCount, baseInstance, maxIndex, &captureOffset);
    if (!capture) {
        free(draw_to_record);
        return 0;
    }
    ops->mark_cb_has_work(ops->renderer);
    ops->flush_command_buffer(ops->renderer, 1);
    const int result = mglXfbFinishVsOnlyCapture(
        ctx, mode, count, instanceCount, &plan, capture, captureOffset,
        maxIndex + 1u, draw_to_record, nullptr, 0u, ops->buffer_contents,
        ops->dispatch_error);
    free(draw_to_record);
    return result;
}
