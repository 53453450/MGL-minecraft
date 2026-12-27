/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_shader_variant_key.h -- FE-safe value types identifying compiled
 * shader stage variants in MGLShaderModuleBackend.
 */

#ifndef MGL_SHADER_VARIANT_KEY_H
#define MGL_SHADER_VARIANT_KEY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MGLShaderVariantKind {
    MGL_VARIANT_MAIN                 = 0, /* Primary stage entry (VS/TCS/TES/GS/FS/CS) */
    MGL_VARIANT_TESS_CAPTURE         = 1, /* VS tessellation / XFB capture */
    MGL_VARIANT_CULL_CAPTURE         = 2, /* VS gl_CullDistance capture */
    MGL_VARIANT_TES_COMPUTE          = 3, /* TES isolines / point_mode compute fallback */
    MGL_VARIANT_PRIMITIVE_ID_CARRIER = 4, /* Separable FS gl_PrimitiveID location-32 carrier */
    MGL_VARIANT_SAMPLER_REDUCTION    = 5, /* VS/FS ARB_texture_filter_minmax software reduction */
    MGL_VARIANT_ADVANCED_BLEND       = 6, /* FS KHR_blend_equation_advanced (param = eq 0..14) */
    MGL_VARIANT_LOGIC_OP             = 7, /* FS GL_COLOR_LOGIC_OP (param = op + target classes) */
    MGL_VARIANT_LOD_BIAS             = 8, /* VS/FS non-zero GL_TEXTURE_LOD_BIAS pack at slot 14 */
    MGL_VARIANT_NO_FRAG_DEPTH        = 9, /* FS color-only FBO: omit air.depth return field */
    MGL_VARIANT_ALPHA_TO_COVERAGE    = 10, /* FS emulated MSAA alpha-to-coverage */
    MGL_VARIANT_POINT_SIZE           = 11, /* VS GL_POINTS / polygon_mode=GL_POINT: emit [[point_size]] + params */
    MGL_VARIANT_FP16_COLOR_OUT       = 12, /* FS 8-bit RT half4 color output (param bits: lod|red|no_depth) */
} MGLShaderVariantKind;

typedef enum MGLShaderVariantState {
    MGL_VARIANT_STATE_EMPTY     = 0,
    MGL_VARIANT_STATE_HAS_BYTES = 1, /* Serialized metallib ready to load */
    MGL_VARIANT_STATE_LOADED    = 2, /* MTL::Function loaded; source metallib freed */
    MGL_VARIANT_STATE_FAILED    = 3, /* Compile/load failed; do not retry per draw */
} MGLShaderVariantState;

typedef struct MGLShaderVariantKey {
    uint8_t  kind;        /* MGLShaderVariantKind */
    uint8_t  reserved[7];
    uint64_t param;       /* ADVANCED_BLEND eq index, LOGIC_OP packed key, or 0 */
} MGLShaderVariantKey;

static inline MGLShaderVariantKey mglShaderVariantKeyMake(uint8_t kind,
                                                          uint64_t param)
{
    MGLShaderVariantKey key;
    key.kind = kind;
    key.reserved[0] = 0;
    key.reserved[1] = 0;
    key.reserved[2] = 0;
    key.reserved[3] = 0;
    key.reserved[4] = 0;
    key.reserved[5] = 0;
    key.reserved[6] = 0;
    key.param = param;
    return key;
}

static inline int mglShaderVariantKeyEqual(MGLShaderVariantKey a,
                                           MGLShaderVariantKey b)
{
    return a.kind == b.kind && a.param == b.param;
}

#define MGL_LOGIC_OP_KEY_FLAG_A2C           (1ull << 61)
#define MGL_LOGIC_OP_KEY_FLAG_NO_FRAG_DEPTH (1ull << 62)

static inline uint64_t mglShaderVariantKeyPackLogicOp(
    uint32_t op, const uint32_t *target_class, uint32_t max_targets)
{
    uint64_t packed = (1ull << 63) | (uint64_t)(op & 0xfu);
    if (target_class) {
        for (uint32_t i = 0u; i < max_targets && i < 15u; i++) {
            packed |= (uint64_t)(target_class[i] & 0xfu) << (4u + 4u * i);
        }
    }
    return packed;
}

#ifdef __cplusplus
}
#endif

#endif /* MGL_SHADER_VARIANT_KEY_H */
