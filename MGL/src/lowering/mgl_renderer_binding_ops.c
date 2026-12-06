/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_renderer_binding_ops.c — renderer-level binding-state invalidation.
 */

#include "mgl_renderer_binding_ops.h"
#include "mgl_renderer_state_areas.h"
#include "mgl_render_api_binding.h"

void mglRendererBindingInvalidateLastBoundState(void *renderer)
{
    MGLRendererStateView areas;
    mglRendererFillStateView(renderer, &areas);
    void *owner = areas.binding_state_owner ? *areas.binding_state_owner : NULL;
    mglRenderBindingInvalidate(owner);
}
