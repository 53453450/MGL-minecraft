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
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * mgl_types_state.h
 * MGL
 *
 * GL state (MGLGlMachineState) and dirty-bit definitions split from glm_context.h.
 */

#ifndef mgl_types_state_h
#define mgl_types_state_h

#include <string.h>
#include <stddef.h>

#include "mgl_types_buffer.h"
#include "mgl_types_texture.h"
#include "mgl_types_vertex.h"
#include "mgl_types_program.h"
#include "mgl_types_framebuffer.h"
#include "mgl_types_sync.h"
#include "hash_table.h"
#include "draw_command.h"

/* Authoritative dirty-bit masks (single source: mgl_dirty_bits.h). */
#include "mgl_dirty_bits.h"

#define MGL_VERTEX_LAYOUT_HASH_DIRTY_BITS (DIRTY_VAO)


/* D: object name tables live on GLMContextRec.objects, not in the machine-state blob. */
typedef struct MGLGlObjectTables {
    HashTable sync_table;
    HashTable vao_table;
    HashTable buffer_table;
    HashTable texture_table;
    HashTable shader_table;
    HashTable program_table;
    HashTable program_pipeline_table;
    HashTable transform_feedback_table;
    HashTable renderbuffer_table;
    HashTable framebuffer_table;
    HashTable sampler_table;
} MGLGlObjectTables;

/* D: error queue lives on GLMContextRec.errors (GL 4.6 §2.5). */
#ifndef MGL_ERROR_QUEUE_SIZE
#define MGL_ERROR_QUEUE_SIZE 16
#endif
typedef struct MGLGlErrorQueue {
    GLenum error;   /* mirrors error_queue[error_head] for legacy probes */
    GLenum error_queue[MGL_ERROR_QUEUE_SIZE];
    GLuint error_head;
    GLuint error_count;
    GLuint error_raises;
} MGLGlErrorQueue;

/* D: pixel pack/unpack live on GLMContextRec. */
typedef struct MGLGlPixelStore {
    PixelStore pack;
    PixelStore unpack;
} MGLGlPixelStore;

/* D: hints / conditional-render / sync naming live on GLMContextRec.misc. */
typedef struct MGLGlMisc {
    GLMHints hints;
    GLboolean conditional_render_active;
    GLboolean conditional_render_skip;
    GLuint conditional_render_query;
    GLenum conditional_render_mode;
    GLboolean query_depth_known;
    GLfloat query_depth_value;
    GLsizei sync_name;
} MGLGlMisc;

typedef struct {
    GLuint dirty_bits;

    // clear request clear_bitmask from glClear to Metal
    // NOTE: clear_bitmask is deprecated - clears are recorded per-FBO/attachment
    GLbitfield  clear_bitmask;

    // Default framebuffer clear state (used when framebuffer == NULL)
    GLbitfield  default_fbo_clear_bitmask;
    GLfloat     default_clear_color[4];

    // opengl state

    // keep these out of the var struct for debugging and access

    GLuint draw_buffer; // GL_DRAW_BUFFER / GL_DRAW_BUFFER0
    GLsizei draw_buffer_count;
    GLenum draw_buffers[MAX_COLOR_ATTACHMENTS];
    GLuint read_buffer; // GL_READ_BUFFER
    GLuint default_draw_buffer;
    GLsizei default_draw_buffer_count;
    GLenum default_draw_buffers[MAX_COLOR_ATTACHMENTS];
    GLuint default_read_buffer;
    GLuint max_color_attachments; // GL_MAX_COLOR_ATTACHMENTS
    GLuint max_vertex_attribs; // GL_MAX_VERTEX_ATTRIBS
    GLint viewport[4]; // GL_VIEWPORT
    GLfloat viewport_array[MGL_MAX_VIEWPORTS][4];
    GLboolean viewport_array_set; // glViewportIndexedf* set any slot > 0
    GLint scissor_box_array[MGL_MAX_VIEWPORTS][4];
    GLboolean scissor_box_defined; // set by glScissor or the first window attach
    GLdouble depth_range_array[MGL_MAX_VIEWPORTS][2];
    GLfloat color_clear_value[4]; // GL_COLOR_CLEAR_VALUE

    Buffer *buffers[MAX_BINDABLE_BUFFERS];
    // Compatibility slot for VAO 0 element-array binding.
    Buffer *default_vao_element_array_buffer;
    // Proxy texture probe state per texture target/index (capability query, no allocation).
    ProxyTextureQueryState proxy_texture_query[_MAX_TEXTURE_TYPES];

    VertexArray *vao;
    Texture     *tex;
    Renderbuffer *renderbuffer;
    Framebuffer *framebuffer;
    Framebuffer *readbuffer;

    GLuint      active_texture; // GL_ACTIVE_TEXTURE
    unsigned    active_texture_mask[4];
    Texture     *active_textures[TEXTURE_UNITS];
    TextureUnit texture_units[TEXTURE_UNITS];
    Sampler     *texture_samplers[TEXTURE_UNITS];
    ImageUnit   image_units[TEXTURE_UNITS];

    Shader      *shaders[_MAX_SHADER_TYPES];
    Program     *program;
    GLuint      program_name;
    ProgramPipeline *program_pipeline;
    TransformFeedback *transform_feedback;

    BufferBase  buffer_base[_MAX_BUFFER_TYPES];

    // metal buffer mappings
    BufferMapList vertex_buffer_map_list;

    CurrentVertexAttrib current_vertex_attrib[MAX_ATTRIBS];
    BufferMapList fragment_buffer_map_list;
    BufferMapList compute_buffer_map_list;

    /* Vertex layout invalidation latch read by mglContextSyncFeBlocks and
     * lazily-built sampled texture unit mask for unreflected fallback scans. */
    uint8_t  vertex_layout_dirty;
    uint32_t active_sampled_texture_unit_mask[4];  /* 128 bits */
    uint8_t  active_sampled_texture_unit_mask_valid;
    uint64_t fe_prog_gen;
    uint64_t fe_res_gen;
    uint64_t fe_fbo_gen;

    // put at end, big chunk of yuck
    GLMParams   var;
} MGLGlMachineState;

static inline void mglInvalidateStateHashCachesForDirtyBits(MGLGlMachineState *state,
                                                            GLuint dirty_bits)
{
    if (!state || dirty_bits == 0u) return;

    if ((dirty_bits & MGL_VERTEX_LAYOUT_HASH_DIRTY_BITS) != 0u)
        state->vertex_layout_dirty = 1;
    if ((dirty_bits & DIRTY_PROGRAM) != 0u) {
        state->active_sampled_texture_unit_mask_valid = 0u;
    }
}

static inline void mglMarkRendererDirtyBits(MGLGlMachineState *state, GLuint dirty_bits)
{
    if (!state || dirty_bits == 0u) return;
    state->dirty_bits |= dirty_bits;
    if ((dirty_bits & DIRTY_PROGRAM) != 0u) {
        state->fe_prog_gen++;
    }
    if ((dirty_bits & (DIRTY_PROGRAM | DIRTY_TEX | DIRTY_TEX_PARAM |
                       DIRTY_TEX_BINDING | DIRTY_SAMPLER | DIRTY_BUFFER |
                       DIRTY_BUFFER_BASE_STATE | DIRTY_IMAGE_UNIT_STATE)) != 0u) {
        state->fe_res_gen++;
    }
    if ((dirty_bits & (DIRTY_FBO | DIRTY_DRAWABLE | DIRTY_TEX)) != 0u) {
        state->fe_fbo_gen++;
    }
}

/* The renderer has consumed `dirty_bits`; drop them. */
static inline void mglClearRendererDirtyBits(MGLGlMachineState *state, GLuint dirty_bits)
{
    if (!state) return;
    state->dirty_bits &= ~dirty_bits;
}

/* The renderer has consumed every pending change. */
static inline void mglClearAllRendererDirtyBits(MGLGlMachineState *state)
{
    if (!state) return;
    state->dirty_bits = 0;
}

static inline void mglMarkStateDirtyBits(MGLGlMachineState *state, GLuint dirty_bits)
{
    mglMarkRendererDirtyBits(state, dirty_bits);
    mglInvalidateStateHashCachesForDirtyBits(state, dirty_bits);
}

#endif /* mgl_types_state_h */
