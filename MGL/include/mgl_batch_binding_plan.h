#ifndef MGL_BATCH_BINDING_PLAN_H
#define MGL_BATCH_BINDING_PLAN_H

/* Per-batch vertex binding plan for op-stream replay.
 *
 * The recorded SET_VERTEX_BUFFER ops carry GL binding indices; the Metal
 * vertex buffer slots come from mglRenderPlanVertexAttribBuffers, which
 * groups enabled/program-used attributes by (buffer, stride, divisor) —
 * not a trivial GL-index -> slot map.  This module builds that plan once
 * per batch from the batch key's VAO/program names (object tables are
 * shared between live and replay state, so ctx->state lookups are valid
 * without a replay workspace) and answers "GL binding index -> Metal
 * slot + bind offset" queries for mglBatchOpResolveBind.
 *
 * The plan deliberately fails closed: if any mapped attribute stream is
 * not reachable through a binding-table index (the non-table compat path
 * leaves attrib->buffer set while vao->bindings[i] is empty, and the op
 * stream only records binding points), the whole plan is marked failed so
 * the caller falls back to the legacy restore+issue path rather than
 * silently dropping vertex data. */

#include "glm_context.h"
#include "draw_command.h"         /* MGLDrawBatch, MGLStateKey */
#include "mgl_types_buffer.h"   /* BufferMapList */
#include "mgl_types_vertex.h"   /* MGL_MAX_VERTEX_ATTRIB_BINDINGS */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLBatchVertexBindingPlan {
    int      state;          /* 0 = unbuilt, 1 = built, -1 = failed */
    uint32_t vao_name;       /* key identity the plan was built for */
    uint32_t program_name;   /* vertex-stage program name used */
    BufferMapList map;       /* attrib-stream entries; buffer_base_index
                              * is the Metal vertex buffer slot */
    struct {
        uint32_t metal_slot;
        int64_t  offset;     /* plan entry offset — authoritative for
                              * descriptor-relative addressing, may differ
                              * from the recorded binding offset when
                              * streams share a buffer */
        uint8_t  valid;
    } binding[MGL_MAX_VERTEX_ATTRIB_BINDINGS];
} MGLBatchVertexBindingPlan;

void mglBatchVertexBindingPlanInit(MGLBatchVertexBindingPlan *plan);

/* Build the plan for `batch` (uses batch->key.vao_name and the
 * vertex-stage program name).  Returns 1 when the plan is usable
 * (plan->state == 1, possibly with zero entries — a program with no
 * stage inputs legitimately maps nothing), 0 on failure
 * (plan->state == -1). */
int mglBatchBuildVertexBindingPlan(GLMContext ctx,
                                   const MGLDrawBatch *batch,
                                   MGLBatchVertexBindingPlan *plan);

/* Resolve one recorded GL binding index.  Returns 1 and fills
 * *metal_slot / *offset on success; 0 when the index has no mapped
 * stream (caller falls back to legacy). */
int mglBatchVertexPlanLookup(const MGLBatchVertexBindingPlan *plan,
                             uint32_t gl_binding_index,
                             uint32_t *metal_slot,
                             int64_t *offset);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BATCH_BINDING_PLAN_H */
