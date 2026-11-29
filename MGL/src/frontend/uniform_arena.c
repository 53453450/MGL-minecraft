/* SPDX-License-Identifier: LGPL-3.0-only */
#include "uniform_arena.h"

#include <string.h>

void mglUniformArenaInit(MGLUniformArena *arena,
                         MGLResourceId buffer_id,
                         void *cpu_base,
                         uint32_t capacity,
                         uint32_t alignment)
{
    if (!arena) {
        return;
    }
    memset(arena, 0, sizeof(*arena));
    arena->current_buffer_id = buffer_id;
    arena->cpu_base = (uint8_t *)cpu_base;
    arena->capacity = capacity;
    arena->alignment = alignment ? alignment : 16u;
}

void mglUniformArenaReset(MGLUniformArena *arena)
{
    if (arena) {
        arena->cursor = 0u;
    }
}

int mglUniformArenaPush(MGLUniformArena *arena,
                        const void *data,
                        uint32_t size,
                        MGLUniformSlice *out_slice)
{
    if (!arena || !data || size == 0u || !out_slice) {
        return -1;
    }
    uint32_t align = arena->alignment ? arena->alignment : 16u;
    uint32_t aligned_off = (arena->cursor + (align - 1u)) & ~(align - 1u);
    if (aligned_off > arena->capacity || size > arena->capacity - aligned_off) {
        return -1;
    }
    if (arena->cpu_base) {
        memcpy(arena->cpu_base + aligned_off, data, size);
    }
    arena->cursor = aligned_off + size;
    out_slice->arena_buffer_id = arena->current_buffer_id;
    out_slice->offset = aligned_off;
    out_slice->size = size;
    return 0;
}
