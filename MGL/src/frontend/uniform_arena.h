/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_FRONTEND_UNIFORM_ARENA_H
#define MGL_FRONTEND_UNIFORM_ARENA_H

#include "../abi/mgl_handles.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLUniformSlice {
    MGLResourceId arena_buffer_id;
    uint32_t      offset;
    uint32_t      size;
} MGLUniformSlice;

typedef struct MGLUniformArena {
    MGLResourceId current_buffer_id;
    uint8_t      *cpu_base;
    uint32_t      capacity;
    uint32_t      cursor;
    uint32_t      alignment;
} MGLUniformArena;

void mglUniformArenaInit(MGLUniformArena *arena,
                         MGLResourceId buffer_id,
                         void *cpu_base,
                         uint32_t capacity,
                         uint32_t alignment);

void mglUniformArenaReset(MGLUniformArena *arena);

/* Bump-allocate and copy `size` bytes into the per-frame Shared uniform arena.
 * Returns 0 on success, -1 if arena lacks space (caller rotates/grows arena). */
int mglUniformArenaPush(MGLUniformArena *arena,
                        const void *data,
                        uint32_t size,
                        MGLUniformSlice *out_slice);

#ifdef __cplusplus
}
#endif

#endif /* MGL_FRONTEND_UNIFORM_ARENA_H */
