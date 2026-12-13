/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

#ifndef MGL_PROGRAM_REFLECTION_H
#define MGL_PROGRAM_REFLECTION_H

#include <string.h>

#include "glm_context.h"
#include "mgl_shader_abi.h"   /* mglAIRVaryingLocationSpan (location span rule) */


#ifdef __cplusplus
extern "C" {
#endif

void clearStageCompileState(Program *program, int stage);

GLboolean mglProgramPerVertexSignature(Program *program, int stage,
                                       unsigned *signature);
GLboolean mglProgramPipelinePerVertexCompatible(
    Program *const *stage_programs);
/* GL 4.6 §7.4: a program used by a pipeline must have every linked
 * graphics/compute stage also bound to that same program. */
GLboolean mglProgramPipelineHasOrphanedLinkedStages(
    Program *const *stage_programs);
GLboolean mglLinkedProgramPerVertexCompatible(Program *program);

void applyFragmentOutputLocationIndices(Program *program);
void alignFragmentInputLocationsToVertexOutputs(Program *program);

GLboolean mglProgramVaryingTypesCompatible(const MGLShaderResource *a,
                                           const MGLShaderResource *b);
MGLShaderResource *mglFindVaryingByName(MGLShaderResourceList *list,
                                    const char *name,
                                    const MGLShaderResource *type_peer);
MGLShaderResource *mglFindVaryingByLocation(MGLShaderResourceList *list,
                                        GLuint location,
                                        const MGLShaderResource *type_peer);
void mglBridgeSkippedGeometryShaderVaryings(Program *program);

/* Apply GLSL uniform default initializers after link (ARCH-008). */
void mglSeedUniformInitializers(GLMContext ctx, Program *pptr);

/* Geometry shaders always use the compute expansion path. */
static inline GLboolean mglProgramHasPassthroughGeometryShader(
    Program *program)
{
    (void)program;
    return GL_FALSE;
}


/* --- Merged from mgl_program_resource.h --- */
/* Exact per-stage builtin usage (MGL_AIR_BUILTIN_* mask) as reflected by the
 * IR/TU at link.  This is the replacement for scanning shader->src for "gl_X":
 * the reflected resource lists filter builtins out, so the frontend publishes
 * the fact instead.  Returns 0 for an unknown stage or a program that predates
 * the flag. */
uint32_t mglProgramStageBuiltinMask(const Program *program, int stage);

/* Convenience predicate: does `stage` reference any of `mask`'s builtins? */
static inline int mglProgramStageUsesBuiltin(const Program *program, int stage,
                                             uint32_t mask)
{
    return (mglProgramStageBuiltinMask(program, stage) & mask) != 0u ? 1 : 0;
}

const char *mglShaderStageName(int stage);

/* --- Merged from mgl_shader_resource.h --- */
/* Resolve the GL client buffer binding (UBO/SSBO/plain-uniform index) for
 * a reflected resource.  For plain uniforms (resource type
 * UNIFORM_CONSTANT) this consults the Minecraft plain-uniform binding
 * table (ModelViewMat=0, ProjMat=1, ...) and falls back to
 * uniform_location / location / gl_binding.  For UBOs/SSBOs this returns
 * res->gl_binding. */
GLuint mglClientBufferBindingForResource(int resourceType,
                                         const MGLShaderResource *res);

/* Returns the Metal argument slot assigned to `res` (res->binding), or 0
 * if res is NULL. */
GLuint mglMetalResourceSlot(const MGLShaderResource *res);

/* Number of Metal buffer elements occupied by this resource.  UBOs with
 * ubo_array_size > 1 expand to that many elements; plain uniforms and
 * SSBOs with gl_array_size > 1 expand to gl_array_size elements.
 * Otherwise 1. */
GLuint mglStageBufferResourceElementCount(int resourceType,
                                          const MGLShaderResource *res);

/* Resolve the GL client buffer binding for a specific element of an
 * arrayed UBO.  For UBOs with ubo_array_bindings, returns the per-element
 * binding; otherwise returns base + element. */
GLuint mglClientBufferBindingForResourceElement(int resourceType,
                                                const MGLShaderResource *res,
                                                GLuint element);

/* Returns the Metal argument slot for `element` of `res`
 * (mglMetalResourceSlot(res) + element). */
GLuint mglMetalResourceSlotForElement(const MGLShaderResource *res,
                                      GLuint element);

/* Returns the independently allocated Metal sampler slot for a combined
 * sampled image. Metal texture and sampler argument namespaces can diverge
 * (for example when a samplerBuffer consumes a texture slot only). */
GLuint mglMetalCombinedSamplerSlot(const MGLShaderResource *res);
GLuint mglMetalCombinedSamplerSlotForElement(const MGLShaderResource *res,
                                             GLuint element);

/* Human-readable name for a MGL resource type constant, or "resource"
 * for unknown types.  Used by diagnostic/logging paths. */
const char *mglMGLShaderResourceTypeName(int type);

/* --- Merged from mgl_uniform_reflection.h --- */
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
/* GL 4.6 §7.6: arrays occupy one location per element; a matrix occupies one location. */
static inline GLint mglUniformTypeLocationSpan(GLuint gl_type, GLint array_size)
{
    (void)gl_type;
    return array_size > 1 ? array_size : 1;
}
void mglFreeMGLShaderResourceOwnedFields(MGLShaderResource *res);

#ifdef __cplusplus
}
#endif

#endif
