/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_BACKEND_V2_TESS_H
#define MGL_BACKEND_V2_TESS_H

#include "../lowering/lower_packet.h"
#include "encoder_shadow.h"
#include "memory_pool.h"
#include "resource_table.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Scratch buffers produced by the TCS compute pass and consumed by the
 * subsequent native drawPatches encode. Caller must Release after the draw. */
typedef struct MGLV2TessScratch {
    void *cp_mtl;     /* MTL::Buffer* control points (TCS out or VS pack) */
    void *factor_mtl; /* MTL::Buffer* native half factors */
    void *patch_mtl;  /* MTL::Buffer* TCS patch-out (may be NULL) */
    uint32_t control_point_count;
    uint32_t patch_count;
    uint32_t instances;
    uint32_t base_instance;
    uint64_t factor_instance_stride;
    uint8_t domain;
    uint8_t spacing;
    uint8_t winding;
    uint8_t pad;
    uint32_t max_factor;
    uint64_t prog_key;
    uint64_t fs_key;
} MGLV2TessScratch;

void mglV2TessScratchRelease(MGLV2TessScratch *scratch);

/* 1 if the program needs a TCS compute pass before drawPatches. */
int mglV2NativeTessNeedsTcs(const MGLLoweredOp *op,
                            MGLBlockLookupFn lookup,
                            const void *block_store);

/* Encode the TCS compute dispatch. Fills scratch with retained Metal buffers. */
int mglV2DispatchNativeTCS(void *mtl_compute_encoder,
                           MGLResourceTable *resources,
                           const MGLLoweredOp *op,
                           MGLBlockLookupFn lookup,
                           const void *block_store,
                           void *mtl_device,
                           MGLV2TessScratch *out_scratch);

/* Encode drawPatches. If scratch is NULL, packs TES-only control points from
 * the VAO and default factors; otherwise consumes a prior TCS scratch. */
int mglV2EncodeNativeTessDraw(MGLEncoderShadow *shadow,
                              MGLResourceTable *resources,
                              MGLMemoryPool *pool,
                              const MGLLoweredOp *op,
                              MGLBlockLookupFn lookup,
                              const void *block_store,
                              void *mtl_device,
                              const MGLV2TessScratch *scratch);

/* TES-only convenience wrapper (scratch=NULL). Kept for unit-test stubs. */
int mglV2ExecuteNativeTess(MGLEncoderShadow *shadow,
                           MGLResourceTable *resources,
                           MGLMemoryPool *pool,
                           const MGLLoweredOp *op,
                           MGLBlockLookupFn lookup,
                           const void *block_store,
                           void *mtl_device);

#ifdef __cplusplus
}
#endif

#endif /* MGL_BACKEND_V2_TESS_H */
