/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_air_varsym.cpp
 * C1e — module-assembly VarSym classify / location assign extracted from
 * mgl_air_backend.cpp.  Backend keeps thin using-declarations + call site.
 */

#include "mgl_ir.h"
#include "mgl_air_codegen.h"
#include "mgl_shader_abi.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace mgl {
namespace air {

/* Keep aligned with MGL_AIR_GS_MAX_STREAMS in mgl_air_gs_abi.h (avoid that
 * header — it pulls mgl_shader_abi → Mach/GL). */
static constexpr uint32_t kGsMaxStreams = 4u;

uint32_t varyingLocationSpan(const MType &t)
{
    /* GL 4.6 §4.4.1: a matrix consumes one location per column; an array
     * of matrices consumes cols*N.  Non-matrix arrays consume one per
     * element (each element is one location / record slot).  The rule lives
     * in mglVaryingLocationSpan (mgl_ir.h) so reflection derives the same
     * span from the same place. */
    return mglVaryingLocationSpan(t.isMatrix(), t.cols, t.isArray(), t.arr);
}

static uint32_t varyingLocationSpanIR(const MGLIRType *ir, const MType &fallback)
{
    if (!ir) return varyingLocationSpan(fallback);
    if (ir->kind == MGLIR_TYPE_STRUCT) {
        uint32_t total = 0;
        for (uint32_t i = 0; i < ir->member_count; i++)
            total += varyingLocationSpanIR(ir->members[i],
                                           typeFromIR(ir->members[i]));
        return total ? total : 1u;
    }
    if (ir->kind == MGLIR_TYPE_ARRAY && ir->elem_type &&
        ir->elem_type->kind == MGLIR_TYPE_STRUCT) {
        uint32_t n = ir->array_size ? ir->array_size : 1u;
        return n * varyingLocationSpanIR(ir->elem_type, MType{});
    }
    return varyingLocationSpan(fallback);
}

uint32_t airAttribLocation(const char *name, const char *const *attrib_names,
                           int maxAttribs)
{
    if (name && attrib_names && maxAttribs > 0) {
        for (int i = 0; i < maxAttribs; i++) {
            if (attrib_names[i] && strcmp(attrib_names[i], name) == 0) {
                return (uint32_t)i;
            }
        }
    }
    return UINT32_MAX;
}

std::vector<uint32_t> vsAttribLocations(const std::vector<VarSym> &syms,
                                        const char *const *attrib_names,
                                        int maxAttribs)
{
    std::vector<uint32_t> loc(syms.size(), UINT32_MAX);
    std::vector<uint32_t> fixed(syms.size(), UINT32_MAX);
    uint64_t reserved = 0;
    for (size_t i = 0; i < syms.size(); i++) {
        const VarSym &v = syms[i];
        if (v.kind != VarSym::ATTR) continue;
        uint32_t f = v.locationExplicit
            ? v.location
            : airAttribLocation(v.name.c_str(), attrib_names, maxAttribs);
        fixed[i] = f;
        if (f != UINT32_MAX)
            reserved = mglAttribLocReserve(reserved, f,
                                           varyingLocationSpan(v.type));
    }
    uint32_t next = 0;
    for (size_t i = 0; i < syms.size(); i++) {
        const VarSym &v = syms[i];
        if (v.kind != VarSym::ATTR) continue;
        const uint32_t span = varyingLocationSpan(v.type);
        uint32_t at = fixed[i];
        if (at == UINT32_MAX && !v.locationExplicit && v.location != UINT32_MAX)
            at = v.location;
        if (at == UINT32_MAX)
            at = mglAttribLocFirstFree(reserved, next, span);
        loc[i] = at;
        next = std::max(next, at + span);
    }
    return loc;
}

void collectStageVarSyms(const MGLIRModule *mod, const MGLTranslationUnit *tu,
                         int stage, std::vector<VarSym> *out)
{
    if (!out) return;
    out->clear();
    if (!mod) return;

    const bool isVS = (stage == AIR_STAGE_VERTEX);
    const bool isTCS = (stage == AIR_STAGE_TESS_CONTROL);
    const bool isTES = (stage == AIR_STAGE_TESS_EVALUATION);
    const bool isGS = (stage == AIR_STAGE_GEOMETRY);

    for (uint32_t i = 0; i < mod->symbol_count; i++) {
        MGLIRSymbol *s = mod->symbols[i];
        if (s->is_function) {
            continue;
        }
        /* Builtin interface-block shells/members are lowered through the
         * dedicated gl_Position/gl_PointSize/gl_CullDistance paths below,
         * never as user varyings.  EXCEPTIONS (must become real kernel
         * parameters, mirroring mgl_air_reflect.c's refined skip):
         * uniform-qualified gl_ symbols (legacy fixed-function matrix
         * uniforms injected verbatim) and explicitly-located gl_ symbols
         * (legacy gl_Vertex injected with layout(location = 0)). */
        if (s->name && strncmp(s->name, "gl_", 3) == 0 &&
            !(s->qualifiers & MGL_AST_Q_UNIFORM) &&
            s->location == UINT32_MAX) {
            continue;
        }
        /* Interface-block and inline-struct instances flatten into per-member
         * VARYING symbols (block_name == s->name); the struct-typed instance
         * symbol itself carries no interface storage.  Plain named-struct
         * varyings (`out S v;`) are not flattened by sema and stay in syms so
         * the backend expands their leaves across the stage boundary. */
        {
            const MGLIRType *it = s->type;
            bool structShaped =
                it->kind == MGLIR_TYPE_STRUCT ||
                (it->kind == MGLIR_TYPE_ARRAY && it->elem_type &&
                 it->elem_type->kind == MGLIR_TYPE_STRUCT);
            if (!s->block_name && structShaped &&
                (s->qualifiers & (MGL_AST_Q_IN | MGL_AST_Q_OUT)) &&
                !(s->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER))) {
                bool flattened = s->is_io_block != 0;
                if (!flattened && s->name) {
                    for (uint32_t k = 0; k < mod->symbol_count; k++) {
                        const MGLIRSymbol *ms = mod->symbols[k];
                        if (ms && ms->block_name &&
                            strcmp(ms->block_name, s->name) == 0) {
                            flattened = true;
                            break;
                        }
                    }
                }
                if (flattened) {
                    continue;
                }
            }
        }
        /* Flattened anonymous UBO/SSBO members (block_name set) are not
         * Metal buffer arguments — only the owning block instance is.
         * Emitting a slot per member shifts bindings and leaves the
         * member buffers unbound (CTS unnamed `buffer Data {…};`). */
        if (s->block_name &&
            (s->qualifiers & (MGL_AST_Q_UNIFORM | MGL_AST_Q_BUFFER))) {
            continue;
        }
        /* An inactive sampler takes no Metal texture/sampler argument; the
         * reflection pass skips the same symbols so the slot numbers match. */
        if (s->unreferenced_sampler) {
            continue;
        }
        VarSym v;
        v.name = s->name;
        v.type = typeFromIR(s->type);
        v.irType = s->type;
        v.location = s->location;
        v.locationExplicit = (s->location != UINT32_MAX);
        v.component = s->component;
        v.blendIndex = s->index != UINT32_MAX ? s->index : 0u;
        v.stream = s->stream;
        v.blockName = s->block_name ? s->block_name : "";
        v.isAnonBlock = (s->is_anon_block_member != 0);
        uint32_t q = s->qualifiers;
        v.isPatch = (q & MGL_AST_Q_PATCH) != 0;
        v.isSample = (q & MGL_AST_Q_SAMPLE) != 0;
        v.isFlat = (q & MGL_AST_Q_FLAT) != 0;
        v.isNoPerspective = (q & MGL_AST_Q_NOPERSPECTIVE) != 0;
        v.noSamplerState = (s->no_sampler_state != 0);
        if (q & MGL_AST_Q_UNIFORM) {
            const MGLIRType *ut = s->type;
            if (ut->kind == MGLIR_TYPE_ARRAY && ut->elem_type)
                ut = ut->elem_type; /* UBO instance array */
            if (ut->kind == MGLIR_TYPE_SAMPLER) {
                v.kind = VarSym::TEXTURE;
            } else if (ut->kind == MGLIR_TYPE_IMAGE) {
                v.kind = VarSym::IMAGE;
            } else if (ut->kind == MGLIR_TYPE_ATOMIC_COUNTER ||
                       (ut->kind == MGLIR_TYPE_ARRAY && ut->elem_type &&
                        ut->elem_type->kind == MGLIR_TYPE_ATOMIC_COUNTER)) {
                v.kind = VarSym::ATOMIC_COUNTER;
            } else if (ut->kind == MGLIR_TYPE_STRUCT &&
                       ut->member_count > 0 &&
                       s->is_interface_block) {
                v.kind = VarSym::UBO;
            } else {
                v.kind = VarSym::BUFFER;
            }
        } else if (q & MGL_AST_Q_BUFFER) {
            v.kind = VarSym::SSBO;
        } else if (isTCS && (q & MGL_AST_Q_IN)) {
            v.kind = VarSym::VARYING;
            /* A plain per-vertex input array is indexed by the invocation, so
             * the per-vertex dimension is consumed by the record index and
             * the element type is what the shader reads.  Interface-block
             * members (block_name set) are different: the *instance* array
             * carries the invocation dimension, so an array-typed member
             * (e.g. `vec4 value[31];`) must keep its array shape -- its
             * elements occupy consecutive record slots and a trailing index
             * selects among them (see emitTessBlockArrayLoad). */
            if (!s->block_name && !v.isPatch &&
                s->type->kind == MGLIR_TYPE_ARRAY && s->type->elem_type) {
                v.type = typeFromIR(s->type->elem_type);
            }
        } else if (isTCS && (q & MGL_AST_Q_OUT)) {
            v.kind = VarSym::OUTPUT;
            if (!s->block_name && !v.isPatch &&
                s->type->kind == MGLIR_TYPE_ARRAY && s->type->elem_type) {
                v.type = typeFromIR(s->type->elem_type);
            }
        } else if (isGS && (q & MGL_AST_Q_IN)) {
            v.kind = VarSym::VARYING;
            /* Plain gl_in-style input arrays index by input vertex; keep
             * the element type.  Interface-block members (block_name set)
             * keep their array shape: indexing selects the element slot
             * at base location + index. */
            if (!s->block_name &&
                s->type->kind == MGLIR_TYPE_ARRAY && s->type->elem_type) {
                v.type = typeFromIR(s->type->elem_type);
            }
        } else if (isGS && (q & MGL_AST_Q_OUT)) {
            v.kind = VarSym::OUTPUT;
            if (v.stream < 0) {
                v.stream = (tu && tu->layout_stream >= 0)
                    ? tu->layout_stream : 0;
            }
            if (v.stream < 0 || v.stream >= (int32_t)kGsMaxStreams) {
                v.stream = 0;
            }
        } else if (isTES && (q & MGL_AST_Q_IN)) {
            v.kind = VarSym::CONTROL_POINT_INPUT;
            /* Same distinction as the TCS branches above: for a plain
             * per-vertex input array the invocation dimension is the array,
             * but an interface-block member array keeps its own shape. */
            if (!s->block_name && !v.isPatch &&
                s->type->kind == MGLIR_TYPE_ARRAY && s->type->elem_type) {
                v.type = typeFromIR(s->type->elem_type);
            }
        } else if (isVS && (q & MGL_AST_Q_IN)) {
            v.kind = VarSym::ATTR;
        } else if ((isVS || isTES) && (q & MGL_AST_Q_OUT)) {
            v.kind = VarSym::VARYING;
        } else if (!isVS && (q & MGL_AST_Q_IN)) {
            v.kind = VarSym::VARYING;
        } else if (!isVS && (q & MGL_AST_Q_OUT)) {
            v.kind = VarSym::OUTPUT;
        }
        out->push_back(v);
        if (v.kind == VarSym::BUFFER && (q & MGL_AST_Q_UNIFORM)) {
            const MGLIRType *bt = s->type;
            const MGLIRType *base = bt;
            while (base && base->kind == MGLIR_TYPE_ARRAY)
                base = base->elem_type;
            if (base && base->kind == MGLIR_TYPE_STRUCT)
                appendOpaqueUniformLeaves(*out, bt, s->name);
        }
    }
}

void assignStageVarSymLocations(std::vector<VarSym> &syms, int stage,
                                bool isKernel, bool has_gs,
                                const char *const *attrib_names,
                                int maxAttribs,
                                const AirIfaceLocationPeer *peers,
                                uint32_t peerCount,
                                const ::MGLFragDataBinding *fragDataBindings,
                                uint32_t fragDataBindingCount)
{
    const bool isVS = (stage == AIR_STAGE_VERTEX);
    const bool isTCS = (stage == AIR_STAGE_TESS_CONTROL);
    const bool isTES = (stage == AIR_STAGE_TESS_EVALUATION);
    const bool isGS = (stage == AIR_STAGE_GEOMETRY);
    const bool isFS = (!isVS && !isTCS && !isTES && !isGS && !isKernel);

    uint32_t nextInputLocation = 0;
    uint32_t nextOutputLocation = 0;
    uint32_t nextPatchInputLocation = 0;
    uint32_t nextPatchOutputLocation = 0;
    uint64_t fsOutputReserved = 0;
    if (isFS) {
        for (VarSym &v : syms) {
            if (v.kind != VarSym::OUTPUT) continue;
            if (!v.locationExplicit && fragDataBindings &&
                fragDataBindingCount > 0u) {
                for (uint32_t bi = 0u; bi < fragDataBindingCount; bi++) {
                    const ::MGLFragDataBinding &bind = fragDataBindings[bi];
                    if (bind.name && strcmp(bind.name, v.name.c_str()) == 0) {
                        v.location = bind.color_number;
                        v.blendIndex = bind.index;
                        break;
                    }
                }
            }
            if (v.location != UINT32_MAX) {
                fsOutputReserved = mglAttribLocReserve(
                    fsOutputReserved, v.location,
                    varyingLocationSpanIR(v.irType, v.type));
            }
        }
    }
    for (VarSym &v : syms) {
        bool input = ((isTCS || isGS) && v.kind == VarSym::VARYING) ||
                     (isTES && v.kind == VarSym::CONTROL_POINT_INPUT) ||
                     /* Fragment inputs are VARYING on the FS; assign
                      * locations so has_gs location tags (mgl_loc_N)
                      * can pair with the GS passthrough VS. */
                     (!isVS && !isTES && !isTCS && !isGS && !isKernel &&
                      v.kind == VarSym::VARYING);
        bool output = ((isVS || isTES) && v.kind == VarSym::VARYING) ||
                      ((isTCS || isGS) && v.kind == VarSym::OUTPUT) ||
                      (!isVS && !isTES && !isKernel &&
                       v.kind == VarSym::OUTPUT);
        if (input) {
            uint32_t &next = v.isPatch
                ? nextPatchInputLocation : nextInputLocation;
            /* VS ATTR: prefer glBindAttribLocation (attrib_names) over
             * declaration-order auto-assign, matching mgl_air_reflect.c.
             * Sparse binds (CTS enable_disable even/odd locations) must
             * put [[attribute(N)]] at the bound N; the vertex descriptor
             * is driven by reflection of those same binds. */
            if (isVS && v.kind == VarSym::ATTR && !v.locationExplicit &&
                attrib_names) {
                uint32_t want =
                    airAttribLocation(v.name.c_str(), attrib_names,
                                      maxAttribs);
                if (want != UINT32_MAX)
                    v.location = want;
            }
            if (v.location == UINT32_MAX) v.location = next;
            next = std::max(next, v.location + varyingLocationSpanIR(v.irType, v.type));
        }
        if (output) {
            uint32_t &next = v.isPatch
                ? nextPatchOutputLocation : nextOutputLocation;
            const uint32_t span = varyingLocationSpanIR(v.irType, v.type);
            if (v.location == UINT32_MAX) {
                v.location = isFS
                    ? mglAttribLocFirstFree(fsOutputReserved, 0u, span)
                    : next;
            }
            if (isFS) {
                fsOutputReserved =
                    mglAttribLocReserve(fsOutputReserved, v.location, span);
            }
            next = std::max(next, v.location + span);
        }
    }
    /* GS-expansion passthrough VS tags outputs as mgl_loc_N using the
     * GS reflection locations.  FS with has_gs must use the same N for
     * each varying; declaration-order auto-assign can disagree when GS
     * and FS list the same names in different order (CTS utf8_characters
     * gs_fs_tex_coord before/after gs_fs_result).  Remap by name.
     * TES←TCS uses the same peer list: a TES that omits some TCS outs
     * (e.g. only `test_vector2`) must still read the producer location.
     * TCS←VS: same when TCS declares inputs in a different order than VS
     * outs (shader_atomic_counter_ops: vsColor before vsPosition). */
    if (peers && peerCount > 0 &&
        ((has_gs && stage == AIR_STAGE_FRAGMENT) ||
         stage == AIR_STAGE_TESS_EVALUATION ||
         stage == AIR_STAGE_TESS_CONTROL)) {
        for (VarSym &v : syms) {
            const bool fsVarying =
                stage == AIR_STAGE_FRAGMENT && v.kind == VarSym::VARYING;
            const bool tesCpIn =
                stage == AIR_STAGE_TESS_EVALUATION &&
                v.kind == VarSym::CONTROL_POINT_INPUT;
            const bool tcsIn =
                stage == AIR_STAGE_TESS_CONTROL &&
                v.kind == VarSym::VARYING;
            if ((!fsVarying && !tesCpIn && !tcsIn) || v.locationExplicit)
                continue;
            for (uint32_t i = 0; i < peerCount; i++) {
                const AirIfaceLocationPeer &peer = peers[i];
                if (!peer.name)
                    continue;
                if (peer.isPerPatch != v.isPatch)
                    continue;
                if (strcmp(peer.name, v.name.c_str()) != 0)
                    continue;
                if (peer.location != UINT32_MAX)
                    v.location = peer.location;
                break;
            }
        }
    }
}

uint32_t stageRecordStride(const std::vector<VarSym> &syms, VarSym::Kind kind,
                           bool patch, uint32_t baseStride)
{
    uint32_t stride = baseStride;
    for (const VarSym &v : syms) {
        if (v.kind != kind || v.isPatch != patch ||
            v.location == UINT32_MAX) continue;
        uint64_t end = patch
            ? ((uint64_t)v.location + varyingLocationSpanIR(v.irType, v.type)) * 16u
            : (uint64_t)baseStride +
              ((uint64_t)v.location + varyingLocationSpanIR(v.irType, v.type)) * 16u;
        if (end > UINT32_MAX) return 0u;
        stride = std::max(stride, (uint32_t)end);
    }
    return stride;
}

} /* namespace air */
} /* namespace mgl */
