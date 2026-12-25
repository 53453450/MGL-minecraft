/*
  MGLContext.h
  mgl

  Created by Michael Larson on 12/17/21.
*/

#ifndef MGLContext_h
#define MGLContext_h

// probably a reason for this... can't remember
#ifndef __GLM_CONTEXT_
#define __GLM_CONTEXT_
typedef struct GLMContextRec_t *GLMContext;
#endif

// Guarded so external consumers that also pull in glm_context.h (via
// MGLRenderer.h) don't see a redefinition. Internal MGL sources include
// glm_context.h directly and never MGLContext.h, so they are unaffected.
#ifndef MGL_CONTEXT_ENUMS_DEFINED
#define MGL_CONTEXT_ENUMS_DEFINED
enum {
    MGL_PIXEL_FORMAT,
    MGL_PIXEL_TYPE,
    MGL_DEPTH_FORMAT,
    MGL_DEPTH_TYPE,
    MGL_STENCIL_FORMAT,
    MGL_STENCIL_TYPE,
    MGL_CONTEXT_FLAGS
};
#endif /* MGL_CONTEXT_ENUMS_DEFINED */

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

/* Single source of truth: MGL/include/mgl_context_config.h.
 * Keep this vendored copy identical for standalone GLFW CMake builds. */
#ifndef MGL_CONTEXT_CREATE_CONFIG_DEFINED
#define MGL_CONTEXT_CREATE_CONFIG_DEFINED
typedef struct MGLContextCreateConfig_t {
    uint32_t  size;               /* sizeof(MGLContextCreateConfig) */
    int       profile_es;         /* 0 = Desktop GL, 1 = OpenGL ES, -1 = build default */
    uint32_t  major_version;      /* 0 = highest supported (4.6 desktop / 3.2 ES) */
    uint32_t  minor_version;
    uint32_t  profile_mask;       /* 0 = default, 0x1 = core, 0x2 = compatibility */
    uint32_t  context_flags;      /* GL_CONTEXT_FLAG_* bits */
    GLenum    color_format;       /* 0 = default GL_BGRA */
    GLenum    color_type;         /* 0 = default GL_UNSIGNED_INT_8_8_8_8_REV */
    GLenum    depth_format;       /* 0 = none */
    GLenum    depth_type;
    GLenum    stencil_format;     /* 0 = none */
    GLenum    stencil_type;
    uint32_t  samples;            /* 0/1 = single-sample; >1 = MSAA */
    uint8_t   srgb_capable;       /* 1 if sRGB drawable requested */
    uint8_t   color_bits[4];      /* requested R,G,B,A bits (0 = derive from format/type unless explicit_fb_config) */
    uint8_t   depth_bits;         /* requested depth bits */
    uint8_t   stencil_bits;       /* requested stencil bits */
    uint8_t   explicit_fb_config; /* 1 = respect 0 depth/stencil/alpha as genuinely absent */
    uint8_t   reserved;
} MGLContextCreateConfig;
#endif /* MGL_CONTEXT_CREATE_CONFIG_DEFINED */

GLMContext createGLMContextWithConfig(const MGLContextCreateConfig *config);
GLMContext createGLMContext(GLenum format, GLenum type,
                            GLenum depth_format, GLenum depth_type,
                            GLenum stencil_format, GLenum stencil_type);

GLuint sizeForFormatType(GLenum format, GLenum type);
GLuint bicountForFormatType(GLenum format, GLenum type, GLenum component);

GLMContext MGLgetCurrentContext(void);
void MGLsetCurrentContext(GLMContext ctx);

/* Profile-aware creation: one image serves both.  Defined in MGL's
 * glm_context.h; redeclared here so glfw does not pull that header in. */
#define MGL_PROFILE_DEFAULT (-1)
GLMContext createGLMContextProfile(int profile_es, GLenum format, GLenum type,
                                   GLenum depth_format, GLenum depth_type,
                                   GLenum stencil_format, GLenum stencil_type);
void destroyGLMContext(GLMContext ctx);

// MGLswapBuffers can take NULL for the ctx, in this case it will use the current ctx
void MGLswapBuffers(GLMContext ctx);

// MGLget can take NULL for the ctx, in this case it will use the current ctx
void MGLget(GLMContext ctx, GLenum param, GLuint *data);

#ifdef __cplusplus
};
#endif

#endif
