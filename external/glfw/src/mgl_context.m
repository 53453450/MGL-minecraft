/*
 * Michael Larson on 1/6/2022
 *
 * mgl_context.m
 * GLFW
 *
 */

#import <QuartzCore/QuartzCore.h>

#include "MGLContext.h"
#include "internal.h"
#include "mgl_context_host_ops.h"
#include "mgl_glfw_abi.h"

#include <unistd.h>
#include <math.h>
#include <dlfcn.h>
#include <limits.h>
#include <stddef.h>
#include <string.h>

#define GL_RGB                            0x1907
#define GL_RGBA                           0x1908
#define GL_BGRA                           0x80E1
#define GL_UNSIGNED_BYTE                  0x1401
#define GL_UNSIGNED_SHORT                 0x1403
#define GL_UNSIGNED_INT                   0x1405
#define GL_FLOAT                          0x1406
#define GL_HALF_FLOAT                     0x140B
#define GL_UNSIGNED_SHORT_5_6_5           0x8363
#define GL_UNSIGNED_INT_8_8_8_8_REV       0x8367
#define GL_UNSIGNED_INT_2_10_10_10_REV    0x8368
#define GL_DEPTH_COMPONENT                0x1902
#define GL_DEPTH_COMPONENT16              0x81A5
#define GL_DEPTH_COMPONENT24              0x81A6
#define GL_DEPTH_COMPONENT32F             0x8CAC
#define GL_STENCIL_INDEX8                 0x8D48

#define MGL_GL_CONTEXT_CORE_PROFILE_BIT          0x00000001u
#define MGL_GL_CONTEXT_COMPATIBILITY_PROFILE_BIT 0x00000002u
#define MGL_GL_CONTEXT_FLAG_FORWARD_COMPAT_BIT   0x00000001u
#define MGL_GL_CONTEXT_FLAG_DEBUG_BIT            0x00000002u
#define MGL_GL_CONTEXT_FLAG_ROBUST_ACCESS_BIT    0x00000004u
#define MGL_GL_CONTEXT_FLAG_NO_ERROR_BIT         0x00000008u

/* The desktop and ES builds of MGL export the same entry points, so a window
 * has to remember which library it came from.  Everything below goes through
 * this table instead of the link-time binding, which always points at
 * libmgl.dylib. */
typedef struct MGLContextFns
{
    GLMContext (*createWithConfig)(const MGLContextCreateConfig*);
    void       (*destroy)(GLMContext);
    void       (*makeCurrent)(GLMContext);
    void       (*swapBuffers)(GLMContext);
    void       (*setSrgb)(GLMContext, GLboolean);
    const MGLContextHostOps* (*hostOps)(void);
} MGLContextFns;

static const MGLContextFns kMGLDesktopFns =
{
    createGLMContextWithConfig,
    destroyGLMContext,
    MGLsetCurrentContext,
    MGLswapBuffers,
    MGLsetDefaultFramebufferSRGBCapable,
    mglContextHostOps
};

static MGLContextFns sMGLESFns;
static GLFWbool      sMGLESReady = GLFW_FALSE;
static void*         sMGLESHandle = NULL;

/* One image serves both profiles now: an ES context is the same library asked
 * for a different profile, so there is no second dylib to load. */
static GLMContext createESContextWithConfig(const MGLContextCreateConfig* config)
{
    if (!config)
        return NULL;
    MGLContextCreateConfig cfg = *config;
    cfg.size = sizeof(cfg);
    cfg.profile_es = 1;
    return createGLMContextWithConfig(&cfg);
}

static GLFWbool loadMGLESLibrary(void)
{
    if (sMGLESReady)
        return GLFW_TRUE;

    sMGLESFns.createWithConfig = createESContextWithConfig;
    sMGLESFns.destroy          = destroyGLMContext;
    sMGLESFns.makeCurrent      = MGLsetCurrentContext;
    sMGLESFns.swapBuffers      = MGLswapBuffers;
    sMGLESFns.setSrgb          = MGLsetDefaultFramebufferSRGBCapable;
    sMGLESFns.hostOps          = mglContextHostOps;
    sMGLESHandle               = _glfw.mgl.handle;
    sMGLESReady                = GLFW_TRUE;
    return GLFW_TRUE;
}

static const MGLContextFns* contextFns(const _GLFWwindow* window)
{
    if (window && window->context.mgl.fns)
        return (const MGLContextFns*) window->context.mgl.fns;
    return &kMGLDesktopFns;
}

/* Symbol lookups follow the context that created the window. */
static void* currentMGLHandle(void)
{
    _GLFWwindow* window = _glfwPlatformGetTls(&_glfw.contextSlot);
    if (window && window->context.mgl.libHandle)
        return window->context.mgl.libHandle;
    return _glfw.mgl.handle;
}

static void makeContextCurrentMGL(_GLFWwindow* window)
{
    @autoreleasepool {

    if (window)
    {
        contextFns(window)->makeCurrent(window->context.mgl.ctx);

        _glfwPlatformSetTls(&_glfw.contextSlot, window);
    }
    else
    {
        contextFns(NULL)->makeCurrent(NULL);
        if (sMGLESReady)
            sMGLESFns.makeCurrent(NULL);
        _glfwPlatformSetTls(&_glfw.contextSlot, NULL);
    }

    } // autoreleasepool
}

static void swapBuffersMGL(_GLFWwindow* window)
{
    contextFns(window)->swapBuffers(window->context.mgl.ctx);
}

void _glfwMGLNotifyFramebufferSize(_GLFWwindow* window, int width, int height)
{
    if (!window || !window->context.mgl.ops || !window->context.mgl.renderer)
        return;
    if (window->context.mgl.ops->version < 2u ||
        !window->context.mgl.ops->notify_framebuffer_size)
        return;
    window->context.mgl.ops->notify_framebuffer_size(window->context.mgl.renderer,
                                                     width, height);
}

static void swapIntervalMGL(int interval)
{
    /* H2: plain C call through the ops table - no objc_msgSend to MGL
     * selectors is left in this TU, so a removed MGL entry can no longer
     * surface as an unrecognized-selector crash (mglSetSwapInterval:,
     * 2026-09-13). */
    _GLFWwindow* window = _glfwPlatformGetTls(&_glfw.contextSlot);
    if (window && window->context.mgl.ops && window->context.mgl.renderer) {
        window->context.mgl.ops->set_swap_interval(window->context.mgl.renderer,
                                                   interval);
    }
}

static int extensionSupportedMGL(const char* extension)
{
    void* libHandle = currentMGLHandle();
    if (!extension || !libHandle) {
        return GLFW_FALSE;
    }

    typedef const unsigned char* (*PFNGLGETSTRINGIPROC)(unsigned int, unsigned int);
    typedef void (*PFNGLGETINTEGERVPROC)(unsigned int, int*);
    PFNGLGETSTRINGIPROC getStringi =
        (PFNGLGETSTRINGIPROC)_glfwPlatformGetModuleSymbol(libHandle, "glGetStringi");
    PFNGLGETINTEGERVPROC getIntegerv =
        (PFNGLGETINTEGERVPROC)_glfwPlatformGetModuleSymbol(libHandle, "glGetIntegerv");
    if (!getStringi || !getIntegerv) {
        return GLFW_FALSE;
    }

    int n = 0;
    getIntegerv(0x821D /* GL_NUM_EXTENSIONS */, &n);
    for (int i = 0; i < n; i++) {
        const unsigned char* ext = getStringi(0x1F03 /* GL_EXTENSIONS */, (unsigned int)i);
        if (ext && strcmp((const char*)ext, extension) == 0) {
            return GLFW_TRUE;
        }
    }
    return GLFW_FALSE;
}

static GLFWglproc getProcAddressMGL(const char* procname)
{
    GLFWproc symbol;
    void* libHandle = currentMGLHandle();
    if (!libHandle)
        return NULL;

    symbol = _glfwPlatformGetModuleSymbol(libHandle, procname);
    return symbol;
}

static void destroyContextMGL(_GLFWwindow* window)
{
    @autoreleasepool {
        if (!window)
            return;

        if (window->context.mgl.ctx)
        {
            contextFns(window)->destroy(window->context.mgl.ctx);
            window->context.mgl.ctx = NULL;
        }

        /* The renderer handle came from ops->create_and_bind holding one
         * reference; hand it back through the same ABI. */
        if (window->context.mgl.renderer) {
            if (window->context.mgl.ops)
                window->context.mgl.ops->release_owner(window->context.mgl.renderer);
            window->context.mgl.renderer = nil;
        }

    } // autoreleasepool
}


//////////////////////////////////////////////////////////////////////////
//////                       GLFW internal API                      //////
//////////////////////////////////////////////////////////////////////////

// Initialize OpenGL support
//
GLFWbool _glfwInitMGL(void)
{
    Dl_info info;
    char modulePath[PATH_MAX];
    const char* slash;

    if (_glfw.mgl.handle)
        return GLFW_TRUE;

    // Fast path: rely on platform loader search rules first.
    _glfw.mgl.handle = _glfwPlatformLoadModule("libmgl.dylib");

    // Robust fallback for Java/LWJGL launchers: load libmgl from the same
    // directory as the currently loaded libglfw.dylib.
    if (_glfw.mgl.handle == NULL &&
        dladdr((const void*) _glfwInitMGL, &info) != 0 &&
        info.dli_fname != NULL)
    {
        slash = strrchr(info.dli_fname, '/');
        if (slash)
        {
            size_t dirLen = (size_t) (slash - info.dli_fname);
            if (dirLen + 1 + strlen("libmgl.dylib") + 1 < sizeof(modulePath))
            {
                memcpy(modulePath, info.dli_fname, dirLen);
                modulePath[dirLen] = '/';
                strcpy(modulePath + dirLen + 1, "libmgl.dylib");
                modulePath[dirLen + 1 + strlen("libmgl.dylib")] = '\0';
                _glfw.mgl.handle = _glfwPlatformLoadModule(modulePath);
            }
        }
    }

    if (_glfw.mgl.handle == NULL)
    {
        _glfwInputError(GLFW_API_UNAVAILABLE,
                        "MGL: Failed to locate libmgl.dylib");
        return GLFW_FALSE;
    }

    return GLFW_TRUE;
}

// Terminate OpenGL support
//
void _glfwTerminateMGL(void)
{
}

// Create the OpenGL context
//
GLFWbool _glfwCreateContextMGL(_GLFWwindow* window,
                                const _GLFWctxconfig* ctxconfig,
                                const _GLFWfbconfig* fbconfig)
{
    /* An ES context comes from libmgl_es.dylib, a desktop one from the
     * libmgl.dylib this library is linked against.  Both are asked for the same
     * way; only the library behind them differs. */
    const MGLContextFns* fns = &kMGLDesktopFns;
    void* libHandle = _glfw.mgl.handle;
    if (ctxconfig->client == GLFW_OPENGL_ES_API)
    {
        if (!loadMGLESLibrary())
            return GLFW_FALSE;
        fns    = &sMGLESFns;
        libHandle = sMGLESHandle;
    }
    window->context.mgl.fns       = fns;
    window->context.mgl.libHandle = libHandle;

    if (ctxconfig->share)
    {
        _glfwInputError(GLFW_INVALID_VALUE,
                        "MGL: shared GL contexts are not supported");
        return GLFW_FALSE;
    }

    MGLContextCreateConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.size = sizeof(cfg);
    cfg.profile_es = (ctxconfig->client == GLFW_OPENGL_ES_API) ? 1 : 0;
    cfg.major_version = (ctxconfig->major > 0) ? (uint32_t)ctxconfig->major : 0u;
    cfg.minor_version = (ctxconfig->minor > 0) ? (uint32_t)ctxconfig->minor : 0u;

    if (ctxconfig->profile == GLFW_OPENGL_CORE_PROFILE)
        cfg.profile_mask = MGL_GL_CONTEXT_CORE_PROFILE_BIT;
    else if (ctxconfig->profile == GLFW_OPENGL_COMPAT_PROFILE)
        cfg.profile_mask = MGL_GL_CONTEXT_COMPATIBILITY_PROFILE_BIT;
    else
        cfg.profile_mask = 0u;

    if (ctxconfig->forward)
        cfg.context_flags |= MGL_GL_CONTEXT_FLAG_FORWARD_COMPAT_BIT;
    if (ctxconfig->debug)
        cfg.context_flags |= MGL_GL_CONTEXT_FLAG_DEBUG_BIT;
    if (ctxconfig->robustness != GLFW_NO_ROBUSTNESS)
        cfg.context_flags |= MGL_GL_CONTEXT_FLAG_ROBUST_ACCESS_BIT;
    if (ctxconfig->noerror)
        cfg.context_flags |= MGL_GL_CONTEXT_FLAG_NO_ERROR_BIT;

    int r = (fbconfig && fbconfig->redBits   != GLFW_DONT_CARE) ? fbconfig->redBits   : 8;
    int g = (fbconfig && fbconfig->greenBits != GLFW_DONT_CARE) ? fbconfig->greenBits : 8;
    int b = (fbconfig && fbconfig->blueBits  != GLFW_DONT_CARE) ? fbconfig->blueBits  : 8;
    int a = (fbconfig && fbconfig->alphaBits != GLFW_DONT_CARE) ? fbconfig->alphaBits : 8;
    int depthBits   = (fbconfig && fbconfig->depthBits   != GLFW_DONT_CARE) ? fbconfig->depthBits   : 24;
    int stencilBits = (fbconfig && fbconfig->stencilBits != GLFW_DONT_CARE) ? fbconfig->stencilBits : 8;

    if (r < 0) r = 0;
    if (g < 0) g = 0;
    if (b < 0) b = 0;
    if (a < 0) a = 0;
    if (depthBits < 0) depthBits = 0;
    if (stencilBits < 0) stencilBits = 0;

    if (r == 5 && g == 6 && b == 5 && a == 0)
    {
        cfg.color_format = GL_RGB;
        cfg.color_type = GL_UNSIGNED_SHORT_5_6_5;
    }
    else if (r == 10 && g == 10 && b == 10 && a == 2)
    {
        cfg.color_format = GL_RGBA;
        cfg.color_type = GL_UNSIGNED_INT_2_10_10_10_REV;
    }
    else if (r == 16 && g == 16 && b == 16)
    {
        cfg.color_format = GL_RGBA;
        cfg.color_type = GL_HALF_FLOAT;
    }
    else
    {
        cfg.color_format = GL_BGRA;
        cfg.color_type = GL_UNSIGNED_INT_8_8_8_8_REV;
    }
    cfg.color_bits[0] = (uint8_t)(r > 255 ? 255 : r);
    cfg.color_bits[1] = (uint8_t)(g > 255 ? 255 : g);
    cfg.color_bits[2] = (uint8_t)(b > 255 ? 255 : b);
    cfg.color_bits[3] = (uint8_t)(a > 255 ? 255 : a);

    if (depthBits == 0)
    {
        cfg.depth_format = 0;
        cfg.depth_type = 0;
        cfg.depth_bits = 0;
    }
    else if (depthBits <= 16)
    {
        cfg.depth_format = GL_DEPTH_COMPONENT16;
        cfg.depth_type = GL_UNSIGNED_SHORT;
        cfg.depth_bits = 16;
    }
    else if (depthBits <= 24)
    {
        cfg.depth_format = GL_DEPTH_COMPONENT24;
        cfg.depth_type = GL_UNSIGNED_INT;
        cfg.depth_bits = 24;
    }
    else
    {
        cfg.depth_format = GL_DEPTH_COMPONENT32F;
        cfg.depth_type = GL_FLOAT;
        cfg.depth_bits = 32;
    }

    if (stencilBits == 0)
    {
        cfg.stencil_format = 0;
        cfg.stencil_type = 0;
        cfg.stencil_bits = 0;
    }
    else
    {
        cfg.stencil_format = GL_STENCIL_INDEX8;
        cfg.stencil_type = GL_UNSIGNED_BYTE;
        cfg.stencil_bits = 8;
    }

    cfg.samples = (fbconfig && fbconfig->samples > 0) ? (uint32_t)fbconfig->samples : 0u;
    cfg.srgb_capable = (fbconfig && fbconfig->sRGB) ? GLFW_TRUE : GLFW_FALSE;
    cfg.explicit_fb_config = 1u;

    window->context.mgl.ctx = fns->createWithConfig(&cfg);
    if (!window->context.mgl.ctx)
    {
        _glfwInputError(GLFW_VERSION_UNAVAILABLE,
                        "MGL: Unsupported OpenGL version/profile or failed to allocate context");
        return GLFW_FALSE;
    }
    
    if (window->context.mgl.ctx == nil)
    {
        _glfwInputError(GLFW_VERSION_UNAVAILABLE,
                        "MGL: Failed to create MGL context");
        return GLFW_FALSE;
    }

    [window->ns.view setWantsLayer:YES];

    /* H2: fetch the MGL-facing C ABI once and drive the renderer through it.
     * The renderer object is allocated and bound inside libmgl
     * (ops->create_and_bind); this TU never sends an MGL selector and never
     * references the MGLRenderer class, so a removed or renamed MGL entry is
     * a compile-time event for rebuilt consumers and a NULL check for stale
     * ones - not an unrecognized-selector crash. */
    const MGLContextHostOps* ops = fns->hostOps();
    /* The ops table is append-only.  Require the complete v1 field set rather
     * than an exact version match: a v1 libmgl paired with this GLFW still
     * works because _glfwMGLNotifyFramebufferSize gates the v2 entry on
     * ops->version.  An exact match made any partial dylib upgrade fail with
     * GLFW_VERSION_UNAVAILABLE. */
    const size_t requiredOpsSize =
        offsetof(MGLContextHostOps, release_owner) +
        sizeof(((MGLContextHostOps *)0)->release_owner);
    if (!ops || ops->version < MGL_CONTEXT_HOST_OPS_MIN_VERSION ||
        ops->size < requiredOpsSize)
    {
        fns->destroy(window->context.mgl.ctx);
        window->context.mgl.ctx = NULL;
        _glfwInputError(GLFW_VERSION_UNAVAILABLE,
                        "MGL: context host ops missing or incompatible");
        return GLFW_FALSE;
    }
    window->context.mgl.ops = ops;

    window->context.mgl.renderer = ops->create_and_bind(window->context.mgl.ctx,
                                                        window->ns.view);
    if (!window->context.mgl.renderer)
    {
        fns->destroy(window->context.mgl.ctx);
        window->context.mgl.ctx = NULL;
        _glfwInputError(GLFW_VERSION_UNAVAILABLE,
                        "MGL: Failed to allocate renderer");
        return GLFW_FALSE;
    }

    if (!ops->renderer_is_ready(window->context.mgl.renderer))
    {
        /* The renderer owns the backend and platform shell through the
         * context.  Destroy it before exposing any GLFW callbacks so a
         * failed Metal device/queue/layer setup cannot become a half-live
         * context. */
        fns->destroy(window->context.mgl.ctx);
        window->context.mgl.ctx = NULL;
        ops->release_owner(window->context.mgl.renderer);
        window->context.mgl.renderer = nil;
        _glfwInputError(GLFW_VERSION_UNAVAILABLE,
                        "MGL: Failed to initialize Metal renderer");
        return GLFW_FALSE;
    }

    //[window->context.mgl.object setView: window->ns.view];

    window->context.makeCurrent = makeContextCurrentMGL;
    window->context.swapBuffers = swapBuffersMGL;
    window->context.swapInterval = swapIntervalMGL;
    window->context.extensionSupported = extensionSupportedMGL;
    window->context.getProcAddress = getProcAddressMGL;
    window->context.destroy = destroyContextMGL;

    // Standard GLFW contract: leave the newly created context unbound so
    // callers such as Forge/NeoForge earlyWindowControl can bind it on a
    // background render thread without unbinding it on the creating thread.

    return GLFW_TRUE;
}


//////////////////////////////////////////////////////////////////////////
//////                        GLFW native API                       //////
//////////////////////////////////////////////////////////////////////////

GLFWAPI void * glfwGetMGLContext(GLFWwindow* handle)
{
    _GLFWwindow* window = (_GLFWwindow*) handle;
    _GLFW_REQUIRE_INIT_OR_RETURN(nil);

    if (_glfw.platform.platformID != GLFW_PLATFORM_COCOA)
    {
        _glfwInputError(GLFW_PLATFORM_UNAVAILABLE,
                        "MGL: Platform not initialized");
        return nil;
    }

    if (window->context.source != GLFW_NATIVE_CONTEXT_API)
    {
        _glfwInputError(GLFW_NO_WINDOW_CONTEXT, NULL);
        return nil;
    }

    return window->context.mgl.ctx;
}

GLFWAPI id glfwGetNSGLContext(GLFWwindow* handle)
{
    _GLFWwindow* window = (_GLFWwindow*) handle;
    _GLFW_REQUIRE_INIT_OR_RETURN(nil);

    if (_glfw.platform.platformID != GLFW_PLATFORM_COCOA)
    {
        _glfwInputError(GLFW_PLATFORM_UNAVAILABLE,
                        "NSGL: Platform not initialized");
        return nil;
    }

    if (!window || window->context.source != GLFW_NATIVE_CONTEXT_API)
    {
        _glfwInputError(GLFW_NO_WINDOW_CONTEXT, NULL);
        return nil;
    }

    return window->context.mgl.object;
}
