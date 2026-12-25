/*
  mgl_context_config.h
  mgl

  Single source of truth for MGLContextCreateConfig, shared by
  MGLContext.h (external API), glm_context.h (internal GL layer), and
  mgl_glfw_abi.h (GLFW-facing ABI).  The vendored copy in
  external/glfw/src/MGLContext.h must match this layout verbatim.
*/

#ifndef MGL_CONTEXT_CREATE_CONFIG_DEFINED
#define MGL_CONTEXT_CREATE_CONFIG_DEFINED

#include <stdint.h>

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
