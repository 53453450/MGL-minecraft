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
 * AIR-backed program reflection helpers.
 *
 * The legacy implementation mixed GL-facing reflection with backend
 * type handles and raw bytecode analysis.  AIR reflection now populates the
 * program resource tables directly, so this interface only exposes the
 * runtime queries and location reconciliation used by the GL API.
 */

#ifndef MGL_UNIFORM_REFLECTION_H
#define MGL_UNIFORM_REFLECTION_H

#include "glm_context.h"
#include "mgl_shader_abi.h"   /* mglAIRVaryingLocationSpan (location span rule) */

#ifdef __cplusplus
extern "C" {
#endif

GLint mglActiveUniformBlockCount(Program *program);
GLint mglActiveAtomicCounterBufferCount(Program *program);
GLint mglActiveUniformBlockMaxNameLength(Program *program);
GLint mglProgramActiveAttribCount(Program *program);
MGLShaderResource *mglProgramActiveAttribAt(Program *program, GLuint index);
GLint mglProgramActiveAttribMaxNameLength(Program *program);
GLenum mglProgramActiveAttribType(const MGLShaderResource *res);

GLint mglSyntheticSamplerUniformLocation(int stage, int resource_type,
                                         GLuint index);
void mglUnifySamplerUniformLocations(Program *program);
/* Map sampler/image uniforms into free GL locations shared with plain
 * uniforms (0..).  Reflection may temporarily use synthetic high ids. */
void mglAssignSamplerUniformLocations(Program *program);

void mglAssignPlainUniformLocations(Program *program);
int mglAssignAggregateMemberLocations(Program *program);

/* Locations occupied by one uniform.  GL 4.6 §7.6 gives a matrix one location
 * per column (mat2/3/4 -> 2/3/4, matCxR -> C) and every array one location per
 * element, so `mat4 m[2]` takes eight.  Reporting one location per uniform
 * made the next uniform share slots with the matrix: uploading the matrix then
 * overwrote that neighbour, which is how a default-block sampler lost its
 * texture unit.  The rule itself lives in mglAIRVaryingLocationSpan so
 * varyings, attributes and uniforms cannot drift apart. */
static inline GLint mglUniformTypeLocationSpan(GLuint gl_type, GLint array_size)
{
    GLint elements = array_size > 0 ? array_size : 1;
    return (GLint)mglAIRVaryingLocationSpan(gl_type, elements);
}
void mglFreeMGLShaderResourceOwnedFields(MGLShaderResource *res);

#ifdef __cplusplus
}
#endif

#endif /* MGL_UNIFORM_REFLECTION_H */
