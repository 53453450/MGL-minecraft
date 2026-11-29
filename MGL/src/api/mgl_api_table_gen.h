/* SPDX-License-Identifier: LGPL-3.0-only */
/* Auto-generated from external/OpenGL-Registry/xml/gl.xml (sha256=5dd1a3bcf16a9ec7). */
/* Do not edit by hand; regenerate via scripts/gen_gl_api_v2.py --write */
#ifndef MGL_API_TABLE_GEN_H
#define MGL_API_TABLE_GEN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    MGL_API_FLAG_GL46_CORE = 1u << 0,
    MGL_API_FLAG_GLES32    = 1u << 1,
    MGL_API_FLAG_NO_ERROR_FASTPATH = 1u << 2,
};

typedef struct MGLApiCommandMeta {
    const char *name;
    uint32_t    flags;
    uint16_t    index;
    uint16_t    reserved;
} MGLApiCommandMeta;

#define MGL_API_GL46_CORE_COUNT 698u
#define MGL_API_GLES32_COUNT    358u
#define MGL_API_TOTAL_COUNT     701u

/* Hot commands eligible for GLFW_CONTEXT_NO_ERROR fast-path dispatch. */
#define MGL_API_COMMAND_TABLE_ENTRIES \
    { "glActiveShaderProgram", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 0u, 0u }, \
    { "glActiveTexture", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 1u, 0u }, \
    { "glAttachShader", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 2u, 0u }, \
    { "glBeginConditionalRender", MGL_API_FLAG_GL46_CORE, 3u, 0u }, \
    { "glBeginQuery", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 4u, 0u }, \
    { "glBeginQueryIndexed", MGL_API_FLAG_GL46_CORE, 5u, 0u }, \
    { "glBeginTransformFeedback", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 6u, 0u }, \
    { "glBindAttribLocation", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 7u, 0u }, \
    { "glBindBuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 8u, 0u }, \
    { "glBindBufferBase", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 9u, 0u }, \
    { "glBindBufferRange", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 10u, 0u }, \
    { "glBindBuffersBase", MGL_API_FLAG_GL46_CORE, 11u, 0u }, \
    { "glBindBuffersRange", MGL_API_FLAG_GL46_CORE, 12u, 0u }, \
    { "glBindFragDataLocation", MGL_API_FLAG_GL46_CORE, 13u, 0u }, \
    { "glBindFragDataLocationIndexed", MGL_API_FLAG_GL46_CORE, 14u, 0u }, \
    { "glBindFramebuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 15u, 0u }, \
    { "glBindImageTexture", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 16u, 0u }, \
    { "glBindImageTextures", MGL_API_FLAG_GL46_CORE, 17u, 0u }, \
    { "glBindProgramPipeline", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 18u, 0u }, \
    { "glBindRenderbuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 19u, 0u }, \
    { "glBindSampler", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 20u, 0u }, \
    { "glBindSamplers", MGL_API_FLAG_GL46_CORE, 21u, 0u }, \
    { "glBindTexture", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 22u, 0u }, \
    { "glBindTextureUnit", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 23u, 0u }, \
    { "glBindTextures", MGL_API_FLAG_GL46_CORE, 24u, 0u }, \
    { "glBindTransformFeedback", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 25u, 0u }, \
    { "glBindVertexArray", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 26u, 0u }, \
    { "glBindVertexBuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 27u, 0u }, \
    { "glBindVertexBuffers", MGL_API_FLAG_GL46_CORE, 28u, 0u }, \
    { "glBlendBarrier", MGL_API_FLAG_GLES32, 29u, 0u }, \
    { "glBlendColor", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 30u, 0u }, \
    { "glBlendEquation", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 31u, 0u }, \
    { "glBlendEquationSeparate", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 32u, 0u }, \
    { "glBlendEquationSeparatei", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 33u, 0u }, \
    { "glBlendEquationi", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 34u, 0u }, \
    { "glBlendFunc", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 35u, 0u }, \
    { "glBlendFuncSeparate", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 36u, 0u }, \
    { "glBlendFuncSeparatei", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 37u, 0u }, \
    { "glBlendFunci", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 38u, 0u }, \
    { "glBlitFramebuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 39u, 0u }, \
    { "glBlitNamedFramebuffer", MGL_API_FLAG_GL46_CORE, 40u, 0u }, \
    { "glBufferData", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 41u, 0u }, \
    { "glBufferStorage", MGL_API_FLAG_GL46_CORE, 42u, 0u }, \
    { "glBufferSubData", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 43u, 0u }, \
    { "glCheckFramebufferStatus", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 44u, 0u }, \
    { "glCheckNamedFramebufferStatus", MGL_API_FLAG_GL46_CORE, 45u, 0u }, \
    { "glClampColor", MGL_API_FLAG_GL46_CORE, 46u, 0u }, \
    { "glClear", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 47u, 0u }, \
    { "glClearBufferData", MGL_API_FLAG_GL46_CORE, 48u, 0u }, \
    { "glClearBufferSubData", MGL_API_FLAG_GL46_CORE, 49u, 0u }, \
    { "glClearBufferfi", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 50u, 0u }, \
    { "glClearBufferfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 51u, 0u }, \
    { "glClearBufferiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 52u, 0u }, \
    { "glClearBufferuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 53u, 0u }, \
    { "glClearColor", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 54u, 0u }, \
    { "glClearDepth", MGL_API_FLAG_GL46_CORE, 55u, 0u }, \
    { "glClearDepthf", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 56u, 0u }, \
    { "glClearNamedBufferData", MGL_API_FLAG_GL46_CORE, 57u, 0u }, \
    { "glClearNamedBufferSubData", MGL_API_FLAG_GL46_CORE, 58u, 0u }, \
    { "glClearNamedFramebufferfi", MGL_API_FLAG_GL46_CORE, 59u, 0u }, \
    { "glClearNamedFramebufferfv", MGL_API_FLAG_GL46_CORE, 60u, 0u }, \
    { "glClearNamedFramebufferiv", MGL_API_FLAG_GL46_CORE, 61u, 0u }, \
    { "glClearNamedFramebufferuiv", MGL_API_FLAG_GL46_CORE, 62u, 0u }, \
    { "glClearStencil", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 63u, 0u }, \
    { "glClearTexImage", MGL_API_FLAG_GL46_CORE, 64u, 0u }, \
    { "glClearTexSubImage", MGL_API_FLAG_GL46_CORE, 65u, 0u }, \
    { "glClientWaitSync", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 66u, 0u }, \
    { "glClipControl", MGL_API_FLAG_GL46_CORE, 67u, 0u }, \
    { "glColorMask", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 68u, 0u }, \
    { "glColorMaski", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 69u, 0u }, \
    { "glColorP3ui", MGL_API_FLAG_GL46_CORE, 70u, 0u }, \
    { "glColorP3uiv", MGL_API_FLAG_GL46_CORE, 71u, 0u }, \
    { "glColorP4ui", MGL_API_FLAG_GL46_CORE, 72u, 0u }, \
    { "glColorP4uiv", MGL_API_FLAG_GL46_CORE, 73u, 0u }, \
    { "glCompileShader", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 74u, 0u }, \
    { "glCompressedTexImage1D", MGL_API_FLAG_GL46_CORE, 75u, 0u }, \
    { "glCompressedTexImage2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 76u, 0u }, \
    { "glCompressedTexImage3D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 77u, 0u }, \
    { "glCompressedTexSubImage1D", MGL_API_FLAG_GL46_CORE, 78u, 0u }, \
    { "glCompressedTexSubImage2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 79u, 0u }, \
    { "glCompressedTexSubImage3D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 80u, 0u }, \
    { "glCompressedTextureSubImage1D", MGL_API_FLAG_GL46_CORE, 81u, 0u }, \
    { "glCompressedTextureSubImage2D", MGL_API_FLAG_GL46_CORE, 82u, 0u }, \
    { "glCompressedTextureSubImage3D", MGL_API_FLAG_GL46_CORE, 83u, 0u }, \
    { "glCopyBufferSubData", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 84u, 0u }, \
    { "glCopyImageSubData", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 85u, 0u }, \
    { "glCopyNamedBufferSubData", MGL_API_FLAG_GL46_CORE, 86u, 0u }, \
    { "glCopyTexImage1D", MGL_API_FLAG_GL46_CORE, 87u, 0u }, \
    { "glCopyTexImage2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 88u, 0u }, \
    { "glCopyTexSubImage1D", MGL_API_FLAG_GL46_CORE, 89u, 0u }, \
    { "glCopyTexSubImage2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 90u, 0u }, \
    { "glCopyTexSubImage3D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 91u, 0u }, \
    { "glCopyTextureSubImage1D", MGL_API_FLAG_GL46_CORE, 92u, 0u }, \
    { "glCopyTextureSubImage2D", MGL_API_FLAG_GL46_CORE, 93u, 0u }, \
    { "glCopyTextureSubImage3D", MGL_API_FLAG_GL46_CORE, 94u, 0u }, \
    { "glCreateBuffers", MGL_API_FLAG_GL46_CORE, 95u, 0u }, \
    { "glCreateFramebuffers", MGL_API_FLAG_GL46_CORE, 96u, 0u }, \
    { "glCreateProgram", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 97u, 0u }, \
    { "glCreateProgramPipelines", MGL_API_FLAG_GL46_CORE, 98u, 0u }, \
    { "glCreateQueries", MGL_API_FLAG_GL46_CORE, 99u, 0u }, \
    { "glCreateRenderbuffers", MGL_API_FLAG_GL46_CORE, 100u, 0u }, \
    { "glCreateSamplers", MGL_API_FLAG_GL46_CORE, 101u, 0u }, \
    { "glCreateShader", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 102u, 0u }, \
    { "glCreateShaderProgramv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 103u, 0u }, \
    { "glCreateTextures", MGL_API_FLAG_GL46_CORE, 104u, 0u }, \
    { "glCreateTransformFeedbacks", MGL_API_FLAG_GL46_CORE, 105u, 0u }, \
    { "glCreateVertexArrays", MGL_API_FLAG_GL46_CORE, 106u, 0u }, \
    { "glCullFace", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 107u, 0u }, \
    { "glDebugMessageCallback", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 108u, 0u }, \
    { "glDebugMessageControl", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 109u, 0u }, \
    { "glDebugMessageInsert", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 110u, 0u }, \
    { "glDeleteBuffers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 111u, 0u }, \
    { "glDeleteFramebuffers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 112u, 0u }, \
    { "glDeleteProgram", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 113u, 0u }, \
    { "glDeleteProgramPipelines", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 114u, 0u }, \
    { "glDeleteQueries", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 115u, 0u }, \
    { "glDeleteRenderbuffers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 116u, 0u }, \
    { "glDeleteSamplers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 117u, 0u }, \
    { "glDeleteShader", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 118u, 0u }, \
    { "glDeleteSync", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 119u, 0u }, \
    { "glDeleteTextures", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 120u, 0u }, \
    { "glDeleteTransformFeedbacks", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 121u, 0u }, \
    { "glDeleteVertexArrays", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 122u, 0u }, \
    { "glDepthFunc", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 123u, 0u }, \
    { "glDepthMask", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 124u, 0u }, \
    { "glDepthRange", MGL_API_FLAG_GL46_CORE, 125u, 0u }, \
    { "glDepthRangeArrayv", MGL_API_FLAG_GL46_CORE, 126u, 0u }, \
    { "glDepthRangeIndexed", MGL_API_FLAG_GL46_CORE, 127u, 0u }, \
    { "glDepthRangef", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 128u, 0u }, \
    { "glDetachShader", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 129u, 0u }, \
    { "glDisable", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 130u, 0u }, \
    { "glDisableVertexArrayAttrib", MGL_API_FLAG_GL46_CORE, 131u, 0u }, \
    { "glDisableVertexAttribArray", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 132u, 0u }, \
    { "glDisablei", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 133u, 0u }, \
    { "glDispatchCompute", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 134u, 0u }, \
    { "glDispatchComputeIndirect", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 135u, 0u }, \
    { "glDrawArrays", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 136u, 0u }, \
    { "glDrawArraysIndirect", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 137u, 0u }, \
    { "glDrawArraysInstanced", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 138u, 0u }, \
    { "glDrawArraysInstancedBaseInstance", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 139u, 0u }, \
    { "glDrawBuffer", MGL_API_FLAG_GL46_CORE, 140u, 0u }, \
    { "glDrawBuffers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 141u, 0u }, \
    { "glDrawElements", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 142u, 0u }, \
    { "glDrawElementsBaseVertex", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 143u, 0u }, \
    { "glDrawElementsIndirect", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 144u, 0u }, \
    { "glDrawElementsInstanced", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 145u, 0u }, \
    { "glDrawElementsInstancedBaseInstance", MGL_API_FLAG_GL46_CORE, 146u, 0u }, \
    { "glDrawElementsInstancedBaseVertex", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 147u, 0u }, \
    { "glDrawElementsInstancedBaseVertexBaseInstance", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 148u, 0u }, \
    { "glDrawRangeElements", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 149u, 0u }, \
    { "glDrawRangeElementsBaseVertex", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 150u, 0u }, \
    { "glDrawTransformFeedback", MGL_API_FLAG_GL46_CORE, 151u, 0u }, \
    { "glDrawTransformFeedbackInstanced", MGL_API_FLAG_GL46_CORE, 152u, 0u }, \
    { "glDrawTransformFeedbackStream", MGL_API_FLAG_GL46_CORE, 153u, 0u }, \
    { "glDrawTransformFeedbackStreamInstanced", MGL_API_FLAG_GL46_CORE, 154u, 0u }, \
    { "glEnable", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 155u, 0u }, \
    { "glEnableVertexArrayAttrib", MGL_API_FLAG_GL46_CORE, 156u, 0u }, \
    { "glEnableVertexAttribArray", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 157u, 0u }, \
    { "glEnablei", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 158u, 0u }, \
    { "glEndConditionalRender", MGL_API_FLAG_GL46_CORE, 159u, 0u }, \
    { "glEndQuery", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 160u, 0u }, \
    { "glEndQueryIndexed", MGL_API_FLAG_GL46_CORE, 161u, 0u }, \
    { "glEndTransformFeedback", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 162u, 0u }, \
    { "glFenceSync", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 163u, 0u }, \
    { "glFinish", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 164u, 0u }, \
    { "glFlush", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 165u, 0u }, \
    { "glFlushMappedBufferRange", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 166u, 0u }, \
    { "glFlushMappedNamedBufferRange", MGL_API_FLAG_GL46_CORE, 167u, 0u }, \
    { "glFramebufferParameteri", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 168u, 0u }, \
    { "glFramebufferRenderbuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 169u, 0u }, \
    { "glFramebufferTexture", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 170u, 0u }, \
    { "glFramebufferTexture1D", MGL_API_FLAG_GL46_CORE, 171u, 0u }, \
    { "glFramebufferTexture2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 172u, 0u }, \
    { "glFramebufferTexture3D", MGL_API_FLAG_GL46_CORE, 173u, 0u }, \
    { "glFramebufferTextureLayer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 174u, 0u }, \
    { "glFrontFace", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 175u, 0u }, \
    { "glGenBuffers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 176u, 0u }, \
    { "glGenFramebuffers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 177u, 0u }, \
    { "glGenProgramPipelines", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 178u, 0u }, \
    { "glGenQueries", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 179u, 0u }, \
    { "glGenRenderbuffers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 180u, 0u }, \
    { "glGenSamplers", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 181u, 0u }, \
    { "glGenTextures", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 182u, 0u }, \
    { "glGenTransformFeedbacks", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 183u, 0u }, \
    { "glGenVertexArrays", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 184u, 0u }, \
    { "glGenerateMipmap", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 185u, 0u }, \
    { "glGenerateTextureMipmap", MGL_API_FLAG_GL46_CORE, 186u, 0u }, \
    { "glGetActiveAtomicCounterBufferiv", MGL_API_FLAG_GL46_CORE, 187u, 0u }, \
    { "glGetActiveAttrib", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 188u, 0u }, \
    { "glGetActiveSubroutineName", MGL_API_FLAG_GL46_CORE, 189u, 0u }, \
    { "glGetActiveSubroutineUniformName", MGL_API_FLAG_GL46_CORE, 190u, 0u }, \
    { "glGetActiveSubroutineUniformiv", MGL_API_FLAG_GL46_CORE, 191u, 0u }, \
    { "glGetActiveUniform", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 192u, 0u }, \
    { "glGetActiveUniformBlockName", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 193u, 0u }, \
    { "glGetActiveUniformBlockiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 194u, 0u }, \
    { "glGetActiveUniformName", MGL_API_FLAG_GL46_CORE, 195u, 0u }, \
    { "glGetActiveUniformsiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 196u, 0u }, \
    { "glGetAttachedShaders", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 197u, 0u }, \
    { "glGetAttribLocation", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 198u, 0u }, \
    { "glGetBooleani_v", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 199u, 0u }, \
    { "glGetBooleanv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 200u, 0u }, \
    { "glGetBufferParameteri64v", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 201u, 0u }, \
    { "glGetBufferParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 202u, 0u }, \
    { "glGetBufferPointerv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 203u, 0u }, \
    { "glGetBufferSubData", MGL_API_FLAG_GL46_CORE, 204u, 0u }, \
    { "glGetCompressedTexImage", MGL_API_FLAG_GL46_CORE, 205u, 0u }, \
    { "glGetCompressedTextureImage", MGL_API_FLAG_GL46_CORE, 206u, 0u }, \
    { "glGetCompressedTextureSubImage", MGL_API_FLAG_GL46_CORE, 207u, 0u }, \
    { "glGetDebugMessageLog", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 208u, 0u }, \
    { "glGetDoublei_v", MGL_API_FLAG_GL46_CORE, 209u, 0u }, \
    { "glGetDoublev", MGL_API_FLAG_GL46_CORE, 210u, 0u }, \
    { "glGetError", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 211u, 0u }, \
    { "glGetFloati_v", MGL_API_FLAG_GL46_CORE, 212u, 0u }, \
    { "glGetFloatv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 213u, 0u }, \
    { "glGetFragDataIndex", MGL_API_FLAG_GL46_CORE, 214u, 0u }, \
    { "glGetFragDataLocation", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 215u, 0u }, \
    { "glGetFramebufferAttachmentParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 216u, 0u }, \
    { "glGetFramebufferParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 217u, 0u }, \
    { "glGetGraphicsResetStatus", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 218u, 0u }, \
    { "glGetInteger64i_v", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 219u, 0u }, \
    { "glGetInteger64v", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 220u, 0u }, \
    { "glGetIntegeri_v", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 221u, 0u }, \
    { "glGetIntegerv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 222u, 0u }, \
    { "glGetInternalformati64v", MGL_API_FLAG_GL46_CORE, 223u, 0u }, \
    { "glGetInternalformativ", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 224u, 0u }, \
    { "glGetMultisamplefv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 225u, 0u }, \
    { "glGetNamedBufferParameteri64v", MGL_API_FLAG_GL46_CORE, 226u, 0u }, \
    { "glGetNamedBufferParameteriv", MGL_API_FLAG_GL46_CORE, 227u, 0u }, \
    { "glGetNamedBufferPointerv", MGL_API_FLAG_GL46_CORE, 228u, 0u }, \
    { "glGetNamedBufferSubData", MGL_API_FLAG_GL46_CORE, 229u, 0u }, \
    { "glGetNamedFramebufferAttachmentParameteriv", MGL_API_FLAG_GL46_CORE, 230u, 0u }, \
    { "glGetNamedFramebufferParameteriv", MGL_API_FLAG_GL46_CORE, 231u, 0u }, \
    { "glGetNamedRenderbufferParameteriv", MGL_API_FLAG_GL46_CORE, 232u, 0u }, \
    { "glGetObjectLabel", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 233u, 0u }, \
    { "glGetObjectPtrLabel", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 234u, 0u }, \
    { "glGetPointerv", MGL_API_FLAG_GLES32, 235u, 0u }, \
    { "glGetProgramBinary", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 236u, 0u }, \
    { "glGetProgramInfoLog", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 237u, 0u }, \
    { "glGetProgramInterfaceiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 238u, 0u }, \
    { "glGetProgramPipelineInfoLog", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 239u, 0u }, \
    { "glGetProgramPipelineiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 240u, 0u }, \
    { "glGetProgramResourceIndex", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 241u, 0u }, \
    { "glGetProgramResourceLocation", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 242u, 0u }, \
    { "glGetProgramResourceLocationIndex", MGL_API_FLAG_GL46_CORE, 243u, 0u }, \
    { "glGetProgramResourceName", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 244u, 0u }, \
    { "glGetProgramResourceiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 245u, 0u }, \
    { "glGetProgramStageiv", MGL_API_FLAG_GL46_CORE, 246u, 0u }, \
    { "glGetProgramiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 247u, 0u }, \
    { "glGetQueryBufferObjecti64v", MGL_API_FLAG_GL46_CORE, 248u, 0u }, \
    { "glGetQueryBufferObjectiv", MGL_API_FLAG_GL46_CORE, 249u, 0u }, \
    { "glGetQueryBufferObjectui64v", MGL_API_FLAG_GL46_CORE, 250u, 0u }, \
    { "glGetQueryBufferObjectuiv", MGL_API_FLAG_GL46_CORE, 251u, 0u }, \
    { "glGetQueryIndexediv", MGL_API_FLAG_GL46_CORE, 252u, 0u }, \
    { "glGetQueryObjecti64v", MGL_API_FLAG_GL46_CORE, 253u, 0u }, \
    { "glGetQueryObjectiv", MGL_API_FLAG_GL46_CORE, 254u, 0u }, \
    { "glGetQueryObjectui64v", MGL_API_FLAG_GL46_CORE, 255u, 0u }, \
    { "glGetQueryObjectuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 256u, 0u }, \
    { "glGetQueryiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 257u, 0u }, \
    { "glGetRenderbufferParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 258u, 0u }, \
    { "glGetSamplerParameterIiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 259u, 0u }, \
    { "glGetSamplerParameterIuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 260u, 0u }, \
    { "glGetSamplerParameterfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 261u, 0u }, \
    { "glGetSamplerParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 262u, 0u }, \
    { "glGetShaderInfoLog", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 263u, 0u }, \
    { "glGetShaderPrecisionFormat", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 264u, 0u }, \
    { "glGetShaderSource", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 265u, 0u }, \
    { "glGetShaderiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 266u, 0u }, \
    { "glGetString", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 267u, 0u }, \
    { "glGetStringi", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 268u, 0u }, \
    { "glGetSubroutineIndex", MGL_API_FLAG_GL46_CORE, 269u, 0u }, \
    { "glGetSubroutineUniformLocation", MGL_API_FLAG_GL46_CORE, 270u, 0u }, \
    { "glGetSynciv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 271u, 0u }, \
    { "glGetTexImage", MGL_API_FLAG_GL46_CORE, 272u, 0u }, \
    { "glGetTexLevelParameterfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 273u, 0u }, \
    { "glGetTexLevelParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 274u, 0u }, \
    { "glGetTexParameterIiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 275u, 0u }, \
    { "glGetTexParameterIuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 276u, 0u }, \
    { "glGetTexParameterfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 277u, 0u }, \
    { "glGetTexParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 278u, 0u }, \
    { "glGetTextureImage", MGL_API_FLAG_GL46_CORE, 279u, 0u }, \
    { "glGetTextureLevelParameterfv", MGL_API_FLAG_GL46_CORE, 280u, 0u }, \
    { "glGetTextureLevelParameteriv", MGL_API_FLAG_GL46_CORE, 281u, 0u }, \
    { "glGetTextureParameterIiv", MGL_API_FLAG_GL46_CORE, 282u, 0u }, \
    { "glGetTextureParameterIuiv", MGL_API_FLAG_GL46_CORE, 283u, 0u }, \
    { "glGetTextureParameterfv", MGL_API_FLAG_GL46_CORE, 284u, 0u }, \
    { "glGetTextureParameteriv", MGL_API_FLAG_GL46_CORE, 285u, 0u }, \
    { "glGetTextureSubImage", MGL_API_FLAG_GL46_CORE, 286u, 0u }, \
    { "glGetTransformFeedbackVarying", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 287u, 0u }, \
    { "glGetTransformFeedbacki64_v", MGL_API_FLAG_GL46_CORE, 288u, 0u }, \
    { "glGetTransformFeedbacki_v", MGL_API_FLAG_GL46_CORE, 289u, 0u }, \
    { "glGetTransformFeedbackiv", MGL_API_FLAG_GL46_CORE, 290u, 0u }, \
    { "glGetUniformBlockIndex", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 291u, 0u }, \
    { "glGetUniformIndices", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 292u, 0u }, \
    { "glGetUniformLocation", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 293u, 0u }, \
    { "glGetUniformSubroutineuiv", MGL_API_FLAG_GL46_CORE, 294u, 0u }, \
    { "glGetUniformdv", MGL_API_FLAG_GL46_CORE, 295u, 0u }, \
    { "glGetUniformfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 296u, 0u }, \
    { "glGetUniformiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 297u, 0u }, \
    { "glGetUniformuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 298u, 0u }, \
    { "glGetVertexArrayIndexed64iv", MGL_API_FLAG_GL46_CORE, 299u, 0u }, \
    { "glGetVertexArrayIndexediv", MGL_API_FLAG_GL46_CORE, 300u, 0u }, \
    { "glGetVertexArrayiv", MGL_API_FLAG_GL46_CORE, 301u, 0u }, \
    { "glGetVertexAttribIiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 302u, 0u }, \
    { "glGetVertexAttribIuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 303u, 0u }, \
    { "glGetVertexAttribLdv", MGL_API_FLAG_GL46_CORE, 304u, 0u }, \
    { "glGetVertexAttribPointerv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 305u, 0u }, \
    { "glGetVertexAttribdv", MGL_API_FLAG_GL46_CORE, 306u, 0u }, \
    { "glGetVertexAttribfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 307u, 0u }, \
    { "glGetVertexAttribiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 308u, 0u }, \
    { "glGetnColorTable", MGL_API_FLAG_GL46_CORE, 309u, 0u }, \
    { "glGetnCompressedTexImage", MGL_API_FLAG_GL46_CORE, 310u, 0u }, \
    { "glGetnConvolutionFilter", MGL_API_FLAG_GL46_CORE, 311u, 0u }, \
    { "glGetnHistogram", MGL_API_FLAG_GL46_CORE, 312u, 0u }, \
    { "glGetnMapdv", MGL_API_FLAG_GL46_CORE, 313u, 0u }, \
    { "glGetnMapfv", MGL_API_FLAG_GL46_CORE, 314u, 0u }, \
    { "glGetnMapiv", MGL_API_FLAG_GL46_CORE, 315u, 0u }, \
    { "glGetnMinmax", MGL_API_FLAG_GL46_CORE, 316u, 0u }, \
    { "glGetnPixelMapfv", MGL_API_FLAG_GL46_CORE, 317u, 0u }, \
    { "glGetnPixelMapuiv", MGL_API_FLAG_GL46_CORE, 318u, 0u }, \
    { "glGetnPixelMapusv", MGL_API_FLAG_GL46_CORE, 319u, 0u }, \
    { "glGetnPolygonStipple", MGL_API_FLAG_GL46_CORE, 320u, 0u }, \
    { "glGetnSeparableFilter", MGL_API_FLAG_GL46_CORE, 321u, 0u }, \
    { "glGetnTexImage", MGL_API_FLAG_GL46_CORE, 322u, 0u }, \
    { "glGetnUniformdv", MGL_API_FLAG_GL46_CORE, 323u, 0u }, \
    { "glGetnUniformfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 324u, 0u }, \
    { "glGetnUniformiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 325u, 0u }, \
    { "glGetnUniformuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 326u, 0u }, \
    { "glHint", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 327u, 0u }, \
    { "glInvalidateBufferData", MGL_API_FLAG_GL46_CORE, 328u, 0u }, \
    { "glInvalidateBufferSubData", MGL_API_FLAG_GL46_CORE, 329u, 0u }, \
    { "glInvalidateFramebuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 330u, 0u }, \
    { "glInvalidateNamedFramebufferData", MGL_API_FLAG_GL46_CORE, 331u, 0u }, \
    { "glInvalidateNamedFramebufferSubData", MGL_API_FLAG_GL46_CORE, 332u, 0u }, \
    { "glInvalidateSubFramebuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 333u, 0u }, \
    { "glInvalidateTexImage", MGL_API_FLAG_GL46_CORE, 334u, 0u }, \
    { "glInvalidateTexSubImage", MGL_API_FLAG_GL46_CORE, 335u, 0u }, \
    { "glIsBuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 336u, 0u }, \
    { "glIsEnabled", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 337u, 0u }, \
    { "glIsEnabledi", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 338u, 0u }, \
    { "glIsFramebuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 339u, 0u }, \
    { "glIsProgram", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 340u, 0u }, \
    { "glIsProgramPipeline", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 341u, 0u }, \
    { "glIsQuery", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 342u, 0u }, \
    { "glIsRenderbuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 343u, 0u }, \
    { "glIsSampler", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 344u, 0u }, \
    { "glIsShader", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 345u, 0u }, \
    { "glIsSync", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 346u, 0u }, \
    { "glIsTexture", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 347u, 0u }, \
    { "glIsTransformFeedback", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 348u, 0u }, \
    { "glIsVertexArray", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 349u, 0u }, \
    { "glLineWidth", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 350u, 0u }, \
    { "glLinkProgram", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 351u, 0u }, \
    { "glLogicOp", MGL_API_FLAG_GL46_CORE, 352u, 0u }, \
    { "glMapBuffer", MGL_API_FLAG_GL46_CORE, 353u, 0u }, \
    { "glMapBufferRange", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 354u, 0u }, \
    { "glMapNamedBuffer", MGL_API_FLAG_GL46_CORE, 355u, 0u }, \
    { "glMapNamedBufferRange", MGL_API_FLAG_GL46_CORE, 356u, 0u }, \
    { "glMemoryBarrier", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 357u, 0u }, \
    { "glMemoryBarrierByRegion", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 358u, 0u }, \
    { "glMinSampleShading", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 359u, 0u }, \
    { "glMultiDrawArrays", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 360u, 0u }, \
    { "glMultiDrawArraysIndirect", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 361u, 0u }, \
    { "glMultiDrawArraysIndirectCount", MGL_API_FLAG_GL46_CORE, 362u, 0u }, \
    { "glMultiDrawElements", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 363u, 0u }, \
    { "glMultiDrawElementsBaseVertex", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 364u, 0u }, \
    { "glMultiDrawElementsIndirect", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_NO_ERROR_FASTPATH, 365u, 0u }, \
    { "glMultiDrawElementsIndirectCount", MGL_API_FLAG_GL46_CORE, 366u, 0u }, \
    { "glMultiTexCoordP1ui", MGL_API_FLAG_GL46_CORE, 367u, 0u }, \
    { "glMultiTexCoordP1uiv", MGL_API_FLAG_GL46_CORE, 368u, 0u }, \
    { "glMultiTexCoordP2ui", MGL_API_FLAG_GL46_CORE, 369u, 0u }, \
    { "glMultiTexCoordP2uiv", MGL_API_FLAG_GL46_CORE, 370u, 0u }, \
    { "glMultiTexCoordP3ui", MGL_API_FLAG_GL46_CORE, 371u, 0u }, \
    { "glMultiTexCoordP3uiv", MGL_API_FLAG_GL46_CORE, 372u, 0u }, \
    { "glMultiTexCoordP4ui", MGL_API_FLAG_GL46_CORE, 373u, 0u }, \
    { "glMultiTexCoordP4uiv", MGL_API_FLAG_GL46_CORE, 374u, 0u }, \
    { "glNamedBufferData", MGL_API_FLAG_GL46_CORE, 375u, 0u }, \
    { "glNamedBufferStorage", MGL_API_FLAG_GL46_CORE, 376u, 0u }, \
    { "glNamedBufferSubData", MGL_API_FLAG_GL46_CORE, 377u, 0u }, \
    { "glNamedFramebufferDrawBuffer", MGL_API_FLAG_GL46_CORE, 378u, 0u }, \
    { "glNamedFramebufferDrawBuffers", MGL_API_FLAG_GL46_CORE, 379u, 0u }, \
    { "glNamedFramebufferParameteri", MGL_API_FLAG_GL46_CORE, 380u, 0u }, \
    { "glNamedFramebufferReadBuffer", MGL_API_FLAG_GL46_CORE, 381u, 0u }, \
    { "glNamedFramebufferRenderbuffer", MGL_API_FLAG_GL46_CORE, 382u, 0u }, \
    { "glNamedFramebufferTexture", MGL_API_FLAG_GL46_CORE, 383u, 0u }, \
    { "glNamedFramebufferTextureLayer", MGL_API_FLAG_GL46_CORE, 384u, 0u }, \
    { "glNamedRenderbufferStorage", MGL_API_FLAG_GL46_CORE, 385u, 0u }, \
    { "glNamedRenderbufferStorageMultisample", MGL_API_FLAG_GL46_CORE, 386u, 0u }, \
    { "glNormalP3ui", MGL_API_FLAG_GL46_CORE, 387u, 0u }, \
    { "glNormalP3uiv", MGL_API_FLAG_GL46_CORE, 388u, 0u }, \
    { "glObjectLabel", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 389u, 0u }, \
    { "glObjectPtrLabel", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 390u, 0u }, \
    { "glPatchParameterfv", MGL_API_FLAG_GL46_CORE, 391u, 0u }, \
    { "glPatchParameteri", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 392u, 0u }, \
    { "glPauseTransformFeedback", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 393u, 0u }, \
    { "glPixelStoref", MGL_API_FLAG_GL46_CORE, 394u, 0u }, \
    { "glPixelStorei", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 395u, 0u }, \
    { "glPointParameterf", MGL_API_FLAG_GL46_CORE, 396u, 0u }, \
    { "glPointParameterfv", MGL_API_FLAG_GL46_CORE, 397u, 0u }, \
    { "glPointParameteri", MGL_API_FLAG_GL46_CORE, 398u, 0u }, \
    { "glPointParameteriv", MGL_API_FLAG_GL46_CORE, 399u, 0u }, \
    { "glPointSize", MGL_API_FLAG_GL46_CORE, 400u, 0u }, \
    { "glPolygonMode", MGL_API_FLAG_GL46_CORE, 401u, 0u }, \
    { "glPolygonOffset", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 402u, 0u }, \
    { "glPolygonOffsetClamp", MGL_API_FLAG_GL46_CORE, 403u, 0u }, \
    { "glPopDebugGroup", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 404u, 0u }, \
    { "glPrimitiveBoundingBox", MGL_API_FLAG_GLES32, 405u, 0u }, \
    { "glPrimitiveRestartIndex", MGL_API_FLAG_GL46_CORE, 406u, 0u }, \
    { "glProgramBinary", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 407u, 0u }, \
    { "glProgramParameteri", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 408u, 0u }, \
    { "glProgramUniform1d", MGL_API_FLAG_GL46_CORE, 409u, 0u }, \
    { "glProgramUniform1dv", MGL_API_FLAG_GL46_CORE, 410u, 0u }, \
    { "glProgramUniform1f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 411u, 0u }, \
    { "glProgramUniform1fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 412u, 0u }, \
    { "glProgramUniform1i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 413u, 0u }, \
    { "glProgramUniform1iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 414u, 0u }, \
    { "glProgramUniform1ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 415u, 0u }, \
    { "glProgramUniform1uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 416u, 0u }, \
    { "glProgramUniform2d", MGL_API_FLAG_GL46_CORE, 417u, 0u }, \
    { "glProgramUniform2dv", MGL_API_FLAG_GL46_CORE, 418u, 0u }, \
    { "glProgramUniform2f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 419u, 0u }, \
    { "glProgramUniform2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 420u, 0u }, \
    { "glProgramUniform2i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 421u, 0u }, \
    { "glProgramUniform2iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 422u, 0u }, \
    { "glProgramUniform2ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 423u, 0u }, \
    { "glProgramUniform2uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 424u, 0u }, \
    { "glProgramUniform3d", MGL_API_FLAG_GL46_CORE, 425u, 0u }, \
    { "glProgramUniform3dv", MGL_API_FLAG_GL46_CORE, 426u, 0u }, \
    { "glProgramUniform3f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 427u, 0u }, \
    { "glProgramUniform3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 428u, 0u }, \
    { "glProgramUniform3i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 429u, 0u }, \
    { "glProgramUniform3iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 430u, 0u }, \
    { "glProgramUniform3ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 431u, 0u }, \
    { "glProgramUniform3uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 432u, 0u }, \
    { "glProgramUniform4d", MGL_API_FLAG_GL46_CORE, 433u, 0u }, \
    { "glProgramUniform4dv", MGL_API_FLAG_GL46_CORE, 434u, 0u }, \
    { "glProgramUniform4f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 435u, 0u }, \
    { "glProgramUniform4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 436u, 0u }, \
    { "glProgramUniform4i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 437u, 0u }, \
    { "glProgramUniform4iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 438u, 0u }, \
    { "glProgramUniform4ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 439u, 0u }, \
    { "glProgramUniform4uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 440u, 0u }, \
    { "glProgramUniformMatrix2dv", MGL_API_FLAG_GL46_CORE, 441u, 0u }, \
    { "glProgramUniformMatrix2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 442u, 0u }, \
    { "glProgramUniformMatrix2x3dv", MGL_API_FLAG_GL46_CORE, 443u, 0u }, \
    { "glProgramUniformMatrix2x3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 444u, 0u }, \
    { "glProgramUniformMatrix2x4dv", MGL_API_FLAG_GL46_CORE, 445u, 0u }, \
    { "glProgramUniformMatrix2x4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 446u, 0u }, \
    { "glProgramUniformMatrix3dv", MGL_API_FLAG_GL46_CORE, 447u, 0u }, \
    { "glProgramUniformMatrix3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 448u, 0u }, \
    { "glProgramUniformMatrix3x2dv", MGL_API_FLAG_GL46_CORE, 449u, 0u }, \
    { "glProgramUniformMatrix3x2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 450u, 0u }, \
    { "glProgramUniformMatrix3x4dv", MGL_API_FLAG_GL46_CORE, 451u, 0u }, \
    { "glProgramUniformMatrix3x4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 452u, 0u }, \
    { "glProgramUniformMatrix4dv", MGL_API_FLAG_GL46_CORE, 453u, 0u }, \
    { "glProgramUniformMatrix4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 454u, 0u }, \
    { "glProgramUniformMatrix4x2dv", MGL_API_FLAG_GL46_CORE, 455u, 0u }, \
    { "glProgramUniformMatrix4x2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 456u, 0u }, \
    { "glProgramUniformMatrix4x3dv", MGL_API_FLAG_GL46_CORE, 457u, 0u }, \
    { "glProgramUniformMatrix4x3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 458u, 0u }, \
    { "glProvokingVertex", MGL_API_FLAG_GL46_CORE, 459u, 0u }, \
    { "glPushDebugGroup", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 460u, 0u }, \
    { "glQueryCounter", MGL_API_FLAG_GL46_CORE, 461u, 0u }, \
    { "glReadBuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 462u, 0u }, \
    { "glReadPixels", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 463u, 0u }, \
    { "glReadnPixels", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 464u, 0u }, \
    { "glReleaseShaderCompiler", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 465u, 0u }, \
    { "glRenderbufferStorage", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 466u, 0u }, \
    { "glRenderbufferStorageMultisample", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 467u, 0u }, \
    { "glResumeTransformFeedback", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 468u, 0u }, \
    { "glSampleCoverage", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 469u, 0u }, \
    { "glSampleMaski", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 470u, 0u }, \
    { "glSamplerParameterIiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 471u, 0u }, \
    { "glSamplerParameterIuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 472u, 0u }, \
    { "glSamplerParameterf", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 473u, 0u }, \
    { "glSamplerParameterfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 474u, 0u }, \
    { "glSamplerParameteri", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 475u, 0u }, \
    { "glSamplerParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 476u, 0u }, \
    { "glScissor", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 477u, 0u }, \
    { "glScissorArrayv", MGL_API_FLAG_GL46_CORE, 478u, 0u }, \
    { "glScissorIndexed", MGL_API_FLAG_GL46_CORE, 479u, 0u }, \
    { "glScissorIndexedv", MGL_API_FLAG_GL46_CORE, 480u, 0u }, \
    { "glSecondaryColorP3ui", MGL_API_FLAG_GL46_CORE, 481u, 0u }, \
    { "glSecondaryColorP3uiv", MGL_API_FLAG_GL46_CORE, 482u, 0u }, \
    { "glShaderBinary", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 483u, 0u }, \
    { "glShaderSource", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 484u, 0u }, \
    { "glShaderStorageBlockBinding", MGL_API_FLAG_GL46_CORE, 485u, 0u }, \
    { "glSpecializeShader", MGL_API_FLAG_GL46_CORE, 486u, 0u }, \
    { "glStencilFunc", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 487u, 0u }, \
    { "glStencilFuncSeparate", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 488u, 0u }, \
    { "glStencilMask", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 489u, 0u }, \
    { "glStencilMaskSeparate", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 490u, 0u }, \
    { "glStencilOp", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 491u, 0u }, \
    { "glStencilOpSeparate", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 492u, 0u }, \
    { "glTexBuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 493u, 0u }, \
    { "glTexBufferRange", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 494u, 0u }, \
    { "glTexCoordP1ui", MGL_API_FLAG_GL46_CORE, 495u, 0u }, \
    { "glTexCoordP1uiv", MGL_API_FLAG_GL46_CORE, 496u, 0u }, \
    { "glTexCoordP2ui", MGL_API_FLAG_GL46_CORE, 497u, 0u }, \
    { "glTexCoordP2uiv", MGL_API_FLAG_GL46_CORE, 498u, 0u }, \
    { "glTexCoordP3ui", MGL_API_FLAG_GL46_CORE, 499u, 0u }, \
    { "glTexCoordP3uiv", MGL_API_FLAG_GL46_CORE, 500u, 0u }, \
    { "glTexCoordP4ui", MGL_API_FLAG_GL46_CORE, 501u, 0u }, \
    { "glTexCoordP4uiv", MGL_API_FLAG_GL46_CORE, 502u, 0u }, \
    { "glTexImage1D", MGL_API_FLAG_GL46_CORE, 503u, 0u }, \
    { "glTexImage2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 504u, 0u }, \
    { "glTexImage2DMultisample", MGL_API_FLAG_GL46_CORE, 505u, 0u }, \
    { "glTexImage3D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 506u, 0u }, \
    { "glTexImage3DMultisample", MGL_API_FLAG_GL46_CORE, 507u, 0u }, \
    { "glTexParameterIiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 508u, 0u }, \
    { "glTexParameterIuiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 509u, 0u }, \
    { "glTexParameterf", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 510u, 0u }, \
    { "glTexParameterfv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 511u, 0u }, \
    { "glTexParameteri", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 512u, 0u }, \
    { "glTexParameteriv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 513u, 0u }, \
    { "glTexStorage1D", MGL_API_FLAG_GL46_CORE, 514u, 0u }, \
    { "glTexStorage2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 515u, 0u }, \
    { "glTexStorage2DMultisample", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 516u, 0u }, \
    { "glTexStorage3D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 517u, 0u }, \
    { "glTexStorage3DMultisample", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 518u, 0u }, \
    { "glTexSubImage1D", MGL_API_FLAG_GL46_CORE, 519u, 0u }, \
    { "glTexSubImage2D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 520u, 0u }, \
    { "glTexSubImage3D", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 521u, 0u }, \
    { "glTextureBarrier", MGL_API_FLAG_GL46_CORE, 522u, 0u }, \
    { "glTextureBuffer", MGL_API_FLAG_GL46_CORE, 523u, 0u }, \
    { "glTextureBufferRange", MGL_API_FLAG_GL46_CORE, 524u, 0u }, \
    { "glTextureParameterIiv", MGL_API_FLAG_GL46_CORE, 525u, 0u }, \
    { "glTextureParameterIuiv", MGL_API_FLAG_GL46_CORE, 526u, 0u }, \
    { "glTextureParameterf", MGL_API_FLAG_GL46_CORE, 527u, 0u }, \
    { "glTextureParameterfv", MGL_API_FLAG_GL46_CORE, 528u, 0u }, \
    { "glTextureParameteri", MGL_API_FLAG_GL46_CORE, 529u, 0u }, \
    { "glTextureParameteriv", MGL_API_FLAG_GL46_CORE, 530u, 0u }, \
    { "glTextureStorage1D", MGL_API_FLAG_GL46_CORE, 531u, 0u }, \
    { "glTextureStorage2D", MGL_API_FLAG_GL46_CORE, 532u, 0u }, \
    { "glTextureStorage2DMultisample", MGL_API_FLAG_GL46_CORE, 533u, 0u }, \
    { "glTextureStorage3D", MGL_API_FLAG_GL46_CORE, 534u, 0u }, \
    { "glTextureStorage3DMultisample", MGL_API_FLAG_GL46_CORE, 535u, 0u }, \
    { "glTextureSubImage1D", MGL_API_FLAG_GL46_CORE, 536u, 0u }, \
    { "glTextureSubImage2D", MGL_API_FLAG_GL46_CORE, 537u, 0u }, \
    { "glTextureSubImage3D", MGL_API_FLAG_GL46_CORE, 538u, 0u }, \
    { "glTextureView", MGL_API_FLAG_GL46_CORE, 539u, 0u }, \
    { "glTransformFeedbackBufferBase", MGL_API_FLAG_GL46_CORE, 540u, 0u }, \
    { "glTransformFeedbackBufferRange", MGL_API_FLAG_GL46_CORE, 541u, 0u }, \
    { "glTransformFeedbackVaryings", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 542u, 0u }, \
    { "glUniform1d", MGL_API_FLAG_GL46_CORE, 543u, 0u }, \
    { "glUniform1dv", MGL_API_FLAG_GL46_CORE, 544u, 0u }, \
    { "glUniform1f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 545u, 0u }, \
    { "glUniform1fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 546u, 0u }, \
    { "glUniform1i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 547u, 0u }, \
    { "glUniform1iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 548u, 0u }, \
    { "glUniform1ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 549u, 0u }, \
    { "glUniform1uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 550u, 0u }, \
    { "glUniform2d", MGL_API_FLAG_GL46_CORE, 551u, 0u }, \
    { "glUniform2dv", MGL_API_FLAG_GL46_CORE, 552u, 0u }, \
    { "glUniform2f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 553u, 0u }, \
    { "glUniform2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 554u, 0u }, \
    { "glUniform2i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 555u, 0u }, \
    { "glUniform2iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 556u, 0u }, \
    { "glUniform2ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 557u, 0u }, \
    { "glUniform2uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 558u, 0u }, \
    { "glUniform3d", MGL_API_FLAG_GL46_CORE, 559u, 0u }, \
    { "glUniform3dv", MGL_API_FLAG_GL46_CORE, 560u, 0u }, \
    { "glUniform3f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 561u, 0u }, \
    { "glUniform3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 562u, 0u }, \
    { "glUniform3i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 563u, 0u }, \
    { "glUniform3iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 564u, 0u }, \
    { "glUniform3ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 565u, 0u }, \
    { "glUniform3uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 566u, 0u }, \
    { "glUniform4d", MGL_API_FLAG_GL46_CORE, 567u, 0u }, \
    { "glUniform4dv", MGL_API_FLAG_GL46_CORE, 568u, 0u }, \
    { "glUniform4f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 569u, 0u }, \
    { "glUniform4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 570u, 0u }, \
    { "glUniform4i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 571u, 0u }, \
    { "glUniform4iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 572u, 0u }, \
    { "glUniform4ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 573u, 0u }, \
    { "glUniform4uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 574u, 0u }, \
    { "glUniformBlockBinding", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 575u, 0u }, \
    { "glUniformMatrix2dv", MGL_API_FLAG_GL46_CORE, 576u, 0u }, \
    { "glUniformMatrix2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 577u, 0u }, \
    { "glUniformMatrix2x3dv", MGL_API_FLAG_GL46_CORE, 578u, 0u }, \
    { "glUniformMatrix2x3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 579u, 0u }, \
    { "glUniformMatrix2x4dv", MGL_API_FLAG_GL46_CORE, 580u, 0u }, \
    { "glUniformMatrix2x4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 581u, 0u }, \
    { "glUniformMatrix3dv", MGL_API_FLAG_GL46_CORE, 582u, 0u }, \
    { "glUniformMatrix3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 583u, 0u }, \
    { "glUniformMatrix3x2dv", MGL_API_FLAG_GL46_CORE, 584u, 0u }, \
    { "glUniformMatrix3x2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 585u, 0u }, \
    { "glUniformMatrix3x4dv", MGL_API_FLAG_GL46_CORE, 586u, 0u }, \
    { "glUniformMatrix3x4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 587u, 0u }, \
    { "glUniformMatrix4dv", MGL_API_FLAG_GL46_CORE, 588u, 0u }, \
    { "glUniformMatrix4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 589u, 0u }, \
    { "glUniformMatrix4x2dv", MGL_API_FLAG_GL46_CORE, 590u, 0u }, \
    { "glUniformMatrix4x2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 591u, 0u }, \
    { "glUniformMatrix4x3dv", MGL_API_FLAG_GL46_CORE, 592u, 0u }, \
    { "glUniformMatrix4x3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 593u, 0u }, \
    { "glUniformSubroutinesuiv", MGL_API_FLAG_GL46_CORE, 594u, 0u }, \
    { "glUnmapBuffer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 595u, 0u }, \
    { "glUnmapNamedBuffer", MGL_API_FLAG_GL46_CORE, 596u, 0u }, \
    { "glUseProgram", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 597u, 0u }, \
    { "glUseProgramStages", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 598u, 0u }, \
    { "glValidateProgram", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 599u, 0u }, \
    { "glValidateProgramPipeline", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 600u, 0u }, \
    { "glVertexArrayAttribBinding", MGL_API_FLAG_GL46_CORE, 601u, 0u }, \
    { "glVertexArrayAttribFormat", MGL_API_FLAG_GL46_CORE, 602u, 0u }, \
    { "glVertexArrayAttribIFormat", MGL_API_FLAG_GL46_CORE, 603u, 0u }, \
    { "glVertexArrayAttribLFormat", MGL_API_FLAG_GL46_CORE, 604u, 0u }, \
    { "glVertexArrayBindingDivisor", MGL_API_FLAG_GL46_CORE, 605u, 0u }, \
    { "glVertexArrayElementBuffer", MGL_API_FLAG_GL46_CORE, 606u, 0u }, \
    { "glVertexArrayVertexBuffer", MGL_API_FLAG_GL46_CORE, 607u, 0u }, \
    { "glVertexArrayVertexBuffers", MGL_API_FLAG_GL46_CORE, 608u, 0u }, \
    { "glVertexAttrib1d", MGL_API_FLAG_GL46_CORE, 609u, 0u }, \
    { "glVertexAttrib1dv", MGL_API_FLAG_GL46_CORE, 610u, 0u }, \
    { "glVertexAttrib1f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 611u, 0u }, \
    { "glVertexAttrib1fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 612u, 0u }, \
    { "glVertexAttrib1s", MGL_API_FLAG_GL46_CORE, 613u, 0u }, \
    { "glVertexAttrib1sv", MGL_API_FLAG_GL46_CORE, 614u, 0u }, \
    { "glVertexAttrib2d", MGL_API_FLAG_GL46_CORE, 615u, 0u }, \
    { "glVertexAttrib2dv", MGL_API_FLAG_GL46_CORE, 616u, 0u }, \
    { "glVertexAttrib2f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 617u, 0u }, \
    { "glVertexAttrib2fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 618u, 0u }, \
    { "glVertexAttrib2s", MGL_API_FLAG_GL46_CORE, 619u, 0u }, \
    { "glVertexAttrib2sv", MGL_API_FLAG_GL46_CORE, 620u, 0u }, \
    { "glVertexAttrib3d", MGL_API_FLAG_GL46_CORE, 621u, 0u }, \
    { "glVertexAttrib3dv", MGL_API_FLAG_GL46_CORE, 622u, 0u }, \
    { "glVertexAttrib3f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 623u, 0u }, \
    { "glVertexAttrib3fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 624u, 0u }, \
    { "glVertexAttrib3s", MGL_API_FLAG_GL46_CORE, 625u, 0u }, \
    { "glVertexAttrib3sv", MGL_API_FLAG_GL46_CORE, 626u, 0u }, \
    { "glVertexAttrib4Nbv", MGL_API_FLAG_GL46_CORE, 627u, 0u }, \
    { "glVertexAttrib4Niv", MGL_API_FLAG_GL46_CORE, 628u, 0u }, \
    { "glVertexAttrib4Nsv", MGL_API_FLAG_GL46_CORE, 629u, 0u }, \
    { "glVertexAttrib4Nub", MGL_API_FLAG_GL46_CORE, 630u, 0u }, \
    { "glVertexAttrib4Nubv", MGL_API_FLAG_GL46_CORE, 631u, 0u }, \
    { "glVertexAttrib4Nuiv", MGL_API_FLAG_GL46_CORE, 632u, 0u }, \
    { "glVertexAttrib4Nusv", MGL_API_FLAG_GL46_CORE, 633u, 0u }, \
    { "glVertexAttrib4bv", MGL_API_FLAG_GL46_CORE, 634u, 0u }, \
    { "glVertexAttrib4d", MGL_API_FLAG_GL46_CORE, 635u, 0u }, \
    { "glVertexAttrib4dv", MGL_API_FLAG_GL46_CORE, 636u, 0u }, \
    { "glVertexAttrib4f", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 637u, 0u }, \
    { "glVertexAttrib4fv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 638u, 0u }, \
    { "glVertexAttrib4iv", MGL_API_FLAG_GL46_CORE, 639u, 0u }, \
    { "glVertexAttrib4s", MGL_API_FLAG_GL46_CORE, 640u, 0u }, \
    { "glVertexAttrib4sv", MGL_API_FLAG_GL46_CORE, 641u, 0u }, \
    { "glVertexAttrib4ubv", MGL_API_FLAG_GL46_CORE, 642u, 0u }, \
    { "glVertexAttrib4uiv", MGL_API_FLAG_GL46_CORE, 643u, 0u }, \
    { "glVertexAttrib4usv", MGL_API_FLAG_GL46_CORE, 644u, 0u }, \
    { "glVertexAttribBinding", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 645u, 0u }, \
    { "glVertexAttribDivisor", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 646u, 0u }, \
    { "glVertexAttribFormat", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 647u, 0u }, \
    { "glVertexAttribI1i", MGL_API_FLAG_GL46_CORE, 648u, 0u }, \
    { "glVertexAttribI1iv", MGL_API_FLAG_GL46_CORE, 649u, 0u }, \
    { "glVertexAttribI1ui", MGL_API_FLAG_GL46_CORE, 650u, 0u }, \
    { "glVertexAttribI1uiv", MGL_API_FLAG_GL46_CORE, 651u, 0u }, \
    { "glVertexAttribI2i", MGL_API_FLAG_GL46_CORE, 652u, 0u }, \
    { "glVertexAttribI2iv", MGL_API_FLAG_GL46_CORE, 653u, 0u }, \
    { "glVertexAttribI2ui", MGL_API_FLAG_GL46_CORE, 654u, 0u }, \
    { "glVertexAttribI2uiv", MGL_API_FLAG_GL46_CORE, 655u, 0u }, \
    { "glVertexAttribI3i", MGL_API_FLAG_GL46_CORE, 656u, 0u }, \
    { "glVertexAttribI3iv", MGL_API_FLAG_GL46_CORE, 657u, 0u }, \
    { "glVertexAttribI3ui", MGL_API_FLAG_GL46_CORE, 658u, 0u }, \
    { "glVertexAttribI3uiv", MGL_API_FLAG_GL46_CORE, 659u, 0u }, \
    { "glVertexAttribI4bv", MGL_API_FLAG_GL46_CORE, 660u, 0u }, \
    { "glVertexAttribI4i", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 661u, 0u }, \
    { "glVertexAttribI4iv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 662u, 0u }, \
    { "glVertexAttribI4sv", MGL_API_FLAG_GL46_CORE, 663u, 0u }, \
    { "glVertexAttribI4ubv", MGL_API_FLAG_GL46_CORE, 664u, 0u }, \
    { "glVertexAttribI4ui", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 665u, 0u }, \
    { "glVertexAttribI4uiv", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 666u, 0u }, \
    { "glVertexAttribI4usv", MGL_API_FLAG_GL46_CORE, 667u, 0u }, \
    { "glVertexAttribIFormat", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 668u, 0u }, \
    { "glVertexAttribIPointer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 669u, 0u }, \
    { "glVertexAttribL1d", MGL_API_FLAG_GL46_CORE, 670u, 0u }, \
    { "glVertexAttribL1dv", MGL_API_FLAG_GL46_CORE, 671u, 0u }, \
    { "glVertexAttribL2d", MGL_API_FLAG_GL46_CORE, 672u, 0u }, \
    { "glVertexAttribL2dv", MGL_API_FLAG_GL46_CORE, 673u, 0u }, \
    { "glVertexAttribL3d", MGL_API_FLAG_GL46_CORE, 674u, 0u }, \
    { "glVertexAttribL3dv", MGL_API_FLAG_GL46_CORE, 675u, 0u }, \
    { "glVertexAttribL4d", MGL_API_FLAG_GL46_CORE, 676u, 0u }, \
    { "glVertexAttribL4dv", MGL_API_FLAG_GL46_CORE, 677u, 0u }, \
    { "glVertexAttribLFormat", MGL_API_FLAG_GL46_CORE, 678u, 0u }, \
    { "glVertexAttribLPointer", MGL_API_FLAG_GL46_CORE, 679u, 0u }, \
    { "glVertexAttribP1ui", MGL_API_FLAG_GL46_CORE, 680u, 0u }, \
    { "glVertexAttribP1uiv", MGL_API_FLAG_GL46_CORE, 681u, 0u }, \
    { "glVertexAttribP2ui", MGL_API_FLAG_GL46_CORE, 682u, 0u }, \
    { "glVertexAttribP2uiv", MGL_API_FLAG_GL46_CORE, 683u, 0u }, \
    { "glVertexAttribP3ui", MGL_API_FLAG_GL46_CORE, 684u, 0u }, \
    { "glVertexAttribP3uiv", MGL_API_FLAG_GL46_CORE, 685u, 0u }, \
    { "glVertexAttribP4ui", MGL_API_FLAG_GL46_CORE, 686u, 0u }, \
    { "glVertexAttribP4uiv", MGL_API_FLAG_GL46_CORE, 687u, 0u }, \
    { "glVertexAttribPointer", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 688u, 0u }, \
    { "glVertexBindingDivisor", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 689u, 0u }, \
    { "glVertexP2ui", MGL_API_FLAG_GL46_CORE, 690u, 0u }, \
    { "glVertexP2uiv", MGL_API_FLAG_GL46_CORE, 691u, 0u }, \
    { "glVertexP3ui", MGL_API_FLAG_GL46_CORE, 692u, 0u }, \
    { "glVertexP3uiv", MGL_API_FLAG_GL46_CORE, 693u, 0u }, \
    { "glVertexP4ui", MGL_API_FLAG_GL46_CORE, 694u, 0u }, \
    { "glVertexP4uiv", MGL_API_FLAG_GL46_CORE, 695u, 0u }, \
    { "glViewport", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32 | MGL_API_FLAG_NO_ERROR_FASTPATH, 696u, 0u }, \
    { "glViewportArrayv", MGL_API_FLAG_GL46_CORE, 697u, 0u }, \
    { "glViewportIndexedf", MGL_API_FLAG_GL46_CORE, 698u, 0u }, \
    { "glViewportIndexedfv", MGL_API_FLAG_GL46_CORE, 699u, 0u }, \
    { "glWaitSync", MGL_API_FLAG_GL46_CORE | MGL_API_FLAG_GLES32, 700u, 0u },

#ifdef __cplusplus
}
#endif

#endif /* MGL_API_TABLE_GEN_H */
