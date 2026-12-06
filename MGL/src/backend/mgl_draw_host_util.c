/* SPDX-License-Identifier: LGPL-3.0-only */
/*
 * Minimal host utility helpers retained from the retired legacy draw port:
 * error dispatcher hook (used by non-draw blit/readback/context ops) and
 * renderer Metal device accessor (used by blit/sampler helpers).
 */

#include "mgl_draw_issue.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_renderer_backend.h"

#include <stddef.h>

static MGLDrawErrorDispatcher s_draw_error_dispatcher = NULL;

void mglDrawHostSetErrorDispatcher(MGLDrawErrorDispatcher fn)
{
    s_draw_error_dispatcher = fn;
}

void mglDrawHostReportError(GLMContext ctx, const char *where, GLenum err)
{
    if (s_draw_error_dispatcher) {
        s_draw_error_dispatcher(ctx, where, err);
    }
}

void *mglDrawHostDevice(void *renderer)
{
    if (!renderer) return NULL;
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    return mglRendererBackendGetDevice(areas.backend);
}
