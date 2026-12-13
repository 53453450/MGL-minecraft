/* SPDX-License-Identifier: LGPL-3.0-only */
#include "block_pool.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

enum {
    MGL_HASH_EMPTY = 0u,
    MGL_HASH_TOMBSTONE = 0xFFFFFFFFu,
    MGL_INITIAL_HASH_CAP = 128u,
    MGL_POOL_PAGE_SHIFT = 8u,
    MGL_POOL_PAGE_SIZE = 1u << MGL_POOL_PAGE_SHIFT, /* 256 slots per page */
    MGL_POOL_PAGE_MASK = MGL_POOL_PAGE_SIZE - 1u,
    MGL_POOL_MAX_PAGES = 1024u, /* up to 262,144 live blocks per kind */
};

typedef struct MGLBlockSlot {
    uint64_t          content_hash;
    _Atomic uint32_t  refcount;
    uint8_t           in_use;
    uint8_t           in_cache;
    uint8_t           pad[2];
    uint32_t          cache_prev;
    uint32_t          cache_next;
    uint8_t          *data; /* immutable slab slice; valid for pool lifetime */
} MGLBlockSlot;

typedef struct MGLKindPool {
    pthread_mutex_t          lock;
    size_t                   block_size;
    _Atomic(MGLBlockSlot *)  pages[MGL_POOL_MAX_PAGES];
    uint8_t                 *data_slabs[MGL_POOL_MAX_PAGES];
    uint32_t                 page_count;
    _Atomic uint32_t         slot_used; /* 1-based high-water mark (slot 0 invalid) */
    uint32_t                *free_list;
    uint32_t                 free_count;
    uint32_t                 free_cap;
    uint32_t                *hash_table; /* slot index, 0=empty, 0xFFFFFFFF=tombstone */
    uint32_t                 hash_cap;
    uint32_t                 live_count;
    uint32_t                 cached_count;
    uint32_t                 max_cached;
    uint32_t                 cache_head;
    uint32_t                 cache_tail;
    uint32_t                 tombstone_count;
    uint8_t                  use_hash;
    _Atomic uint64_t         hits;
    _Atomic uint64_t         misses;
} MGLKindPool;

struct MGLBlockPool {
    MGLKindPool       kinds[MGL_BLK_COUNT];
    _Atomic uint64_t  hits;
    _Atomic uint64_t  misses;
};

static size_t mglBlockKindSize(MGLBlockKind kind)
{
    switch (kind) {
    case MGL_BLK_RASTER:        return sizeof(MGLBlockRaster);
    case MGL_BLK_DEPTH_STENCIL: return sizeof(MGLBlockDepthStencil);
    case MGL_BLK_BLEND:         return sizeof(MGLBlockBlend);
    case MGL_BLK_VIEWPORT:      return sizeof(MGLBlockViewport);
    case MGL_BLK_VERTEX_INPUT:  return sizeof(MGLBlockVertexInput);
    case MGL_BLK_PROGRAM:       return sizeof(MGLBlockProgram);
    case MGL_BLK_RESOURCES:     return sizeof(MGLBlockResources);
    case MGL_BLK_UNIFORMS:      return sizeof(MGLBlockUniforms);
    case MGL_BLK_FRAMEBUFFER:   return sizeof(MGLBlockFramebuffer);
    case MGL_BLK_MISC:          return sizeof(MGLBlockMisc);
    default:                    return 0u;
    }
}

static inline MGLBlockSlot *mglKindPoolSlotLocked(const MGLKindPool *kp, uint32_t id)
{
    MGLBlockSlot *page = atomic_load_explicit(&kp->pages[id >> MGL_POOL_PAGE_SHIFT],
                                              memory_order_relaxed);
    return page ? &page[id & MGL_POOL_PAGE_MASK] : NULL;
}

static inline MGLBlockSlot *mglKindPoolSlotLockFree(const MGLKindPool *kp, uint32_t id)
{
    uint32_t used = atomic_load_explicit(&kp->slot_used, memory_order_acquire);
    if (id == 0u || id >= used) {
        return NULL;
    }
    uint32_t p = id >> MGL_POOL_PAGE_SHIFT;
    if (p >= MGL_POOL_MAX_PAGES) {
        return NULL;
    }
    MGLBlockSlot *page = atomic_load_explicit(&kp->pages[p], memory_order_acquire);
    return page ? &page[id & MGL_POOL_PAGE_MASK] : NULL;
}

static int mglKindPoolAllocPageLocked(MGLKindPool *kp)
{
    if (kp->page_count >= MGL_POOL_MAX_PAGES || kp->block_size == 0u) {
        return -1;
    }
    MGLBlockSlot *page = (MGLBlockSlot *)calloc(MGL_POOL_PAGE_SIZE, sizeof(MGLBlockSlot));
    uint8_t *slab = (uint8_t *)calloc(MGL_POOL_PAGE_SIZE, kp->block_size);
    if (!page || !slab) {
        free(page);
        free(slab);
        return -1;
    }
    for (uint32_t i = 0u; i < MGL_POOL_PAGE_SIZE; i++) {
        atomic_init(&page[i].refcount, 0u);
        page[i].data = slab + (size_t)i * kp->block_size;
    }
    uint32_t pidx = kp->page_count++;
    kp->data_slabs[pidx] = slab;
    atomic_store_explicit(&kp->pages[pidx], page, memory_order_release);
    return 0;
}

static inline uint64_t mglHashSpan(const uint8_t *bytes, size_t len, uint64_t seed)
{
    uint64_t h1 = seed ^ (uint64_t)len;
    uint64_t h2 = 0x9e3779b97f4a7c15ull ^ seed;
    uint64_t h3 = 0xbf58476d1ce4e5b9ull + (uint64_t)len;
    uint64_t h4 = 0x94d049bb133111ebull - seed;
    size_t i = 0;
    for (; i + 32u <= len; i += 32u) {
        uint64_t w1, w2, w3, w4;
        memcpy(&w1, bytes + i, sizeof(w1));
        memcpy(&w2, bytes + i + 8u, sizeof(w2));
        memcpy(&w3, bytes + i + 16u, sizeof(w3));
        memcpy(&w4, bytes + i + 24u, sizeof(w4));
        h1 = (h1 ^ (w1 * 0xbf58476d1ce4e5b9ull));
        h1 = ((h1 << 31) | (h1 >> 33)) * 0x94d049bb133111ebull;
        h2 = (h2 ^ (w2 * 0x94d049bb133111ebull));
        h2 = ((h2 << 27) | (h2 >> 37)) * 0xbf58476d1ce4e5b9ull;
        h3 = (h3 ^ (w3 * 0xff51afd7ed558ccdull));
        h3 = ((h3 << 29) | (h3 >> 35)) * 0xc4ceb9fe1a85ec53ull;
        h4 = (h4 ^ (w4 * 0xc4ceb9fe1a85ec53ull));
        h4 = ((h4 << 33) | (h4 >> 31)) * 0xff51afd7ed558ccdull;
    }
    for (; i + 8u <= len; i += 8u) {
        uint64_t w;
        memcpy(&w, bytes + i, sizeof(w));
        h1 ^= w * 0xbf58476d1ce4e5b9ull;
        h1 = ((h1 << 31) | (h1 >> 33)) * 0x94d049bb133111ebull;
    }
    for (; i < len; i++) {
        h1 ^= (uint64_t)bytes[i];
        h1 *= 1099511628211ull;
    }
    uint64_t h = (h1 ^ (h2 * 0xff51afd7ed558ccdull)) ^
                 ((h3 * 0xc4ceb9fe1a85ec53ull) ^ (h4 >> 17));
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h ? h : 1ull;
}

uint64_t mglBlockHashBytes(const void *block_data, size_t size)
{
    if (!block_data || size <= sizeof(uint64_t)) {
        return 0u;
    }
    return mglHashSpan((const uint8_t *)block_data + sizeof(uint64_t),
                       size - sizeof(uint64_t),
                       14695981039346656037ull);
}

static uint64_t mglBlockHashForKind(MGLBlockKind kind, const void *block_data, size_t size)
{
    if (kind == MGL_BLK_RESOURCES && size == sizeof(MGLBlockResources)) {
        const MGLBlockResources *rb = (const MGLBlockResources *)block_data;
        const uint32_t tcount = rb->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
            ? rb->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
        const uint32_t bcount = rb->buffer_slot_count <= MGL_ABI_MAX_STAGE_BUFFERS
            ? rb->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
        uint64_t h = 14695981039346656037ull ^
                     (((uint64_t)tcount << 32) | (uint64_t)bcount);
        if (tcount > 0u) {
            h = mglHashSpan((const uint8_t *)rb->texture_slots,
                            (size_t)tcount * sizeof(MGLTextureBindingSlot), h);
            uint32_t wrap_mask = 0u;
            for (uint32_t i = 0u; i < tcount; i++) {
                if (rb->texture_slots[i].flags & 1u) {
                    wrap_mask |= (rb->texture_slots[i].stage == 0u) ? 1u : 2u;
                }
            }
            if (wrap_mask & 1u) {
                h = mglHashSpan((const uint8_t *)rb->sampler_wrap_vs,
                                sizeof(rb->sampler_wrap_vs), h);
            }
            if (wrap_mask & 2u) {
                h = mglHashSpan((const uint8_t *)rb->sampler_wrap_fs,
                                sizeof(rb->sampler_wrap_fs), h);
            }
        }
        if (bcount > 0u) {
            h = mglHashSpan((const uint8_t *)rb->buffer_slots,
                            (size_t)bcount * sizeof(MGLBufferBindingSlot), h);
        }
        return h ? h : 1ull;
    }
    return mglBlockHashBytes(block_data, size);
}

static int mglBlockEqualForKind(MGLBlockKind kind, const void *a, const void *b, size_t size)
{
    if (size <= sizeof(uint64_t)) {
        return 1;
    }
    if (kind == MGL_BLK_RESOURCES && size == sizeof(MGLBlockResources)) {
        const MGLBlockResources *ra = (const MGLBlockResources *)a;
        const MGLBlockResources *rb = (const MGLBlockResources *)b;
        if (ra->texture_slot_count != rb->texture_slot_count ||
            ra->buffer_slot_count != rb->buffer_slot_count) {
            return 0;
        }
        const uint32_t tcount = ra->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
            ? ra->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
        const uint32_t bcount = ra->buffer_slot_count <= MGL_ABI_MAX_STAGE_BUFFERS
            ? ra->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
        if (tcount > 0u &&
            memcmp(ra->texture_slots, rb->texture_slots,
                   (size_t)tcount * sizeof(MGLTextureBindingSlot)) != 0) {
            return 0;
        }
        if (bcount > 0u &&
            memcmp(ra->buffer_slots, rb->buffer_slots,
                   (size_t)bcount * sizeof(MGLBufferBindingSlot)) != 0) {
            return 0;
        }
        uint32_t wrap_mask = 0u;
        for (uint32_t i = 0u; i < tcount; i++) {
            if (ra->texture_slots[i].flags & 1u) {
                wrap_mask |= (ra->texture_slots[i].stage == 0u) ? 1u : 2u;
            }
        }
        if ((wrap_mask & 1u) &&
            memcmp(ra->sampler_wrap_vs, rb->sampler_wrap_vs,
                   sizeof(ra->sampler_wrap_vs)) != 0) {
            return 0;
        }
        if ((wrap_mask & 2u) &&
            memcmp(ra->sampler_wrap_fs, rb->sampler_wrap_fs,
                   sizeof(ra->sampler_wrap_fs)) != 0) {
            return 0;
        }
        return 1;
    }
    return memcmp((const uint8_t *)a + sizeof(uint64_t),
                  (const uint8_t *)b + sizeof(uint64_t),
                  size - sizeof(uint64_t)) == 0;
}

static void mglBlockCopyForKind(MGLBlockKind kind, void *dst_ptr, const void *src_ptr, size_t size)
{
    if (kind == MGL_BLK_RESOURCES && size == sizeof(MGLBlockResources)) {
        MGLBlockResources *d = (MGLBlockResources *)dst_ptr;
        const MGLBlockResources *s = (const MGLBlockResources *)src_ptr;
        const uint32_t tcount = s->texture_slot_count <= MGL_ABI_MAX_STAGE_TEXTURES
            ? s->texture_slot_count : MGL_ABI_MAX_STAGE_TEXTURES;
        const uint32_t bcount = s->buffer_slot_count <= MGL_ABI_MAX_STAGE_BUFFERS
            ? s->buffer_slot_count : MGL_ABI_MAX_STAGE_BUFFERS;
        d->texture_slot_count = s->texture_slot_count;
        d->buffer_slot_count = s->buffer_slot_count;
        if (tcount > 0u) {
            memcpy(d->texture_slots, s->texture_slots,
                   (size_t)tcount * sizeof(MGLTextureBindingSlot));
        }
        if (bcount > 0u) {
            memcpy(d->buffer_slots, s->buffer_slots,
                   (size_t)bcount * sizeof(MGLBufferBindingSlot));
        }
        uint32_t wrap_mask = 0u;
        for (uint32_t i = 0u; i < tcount; i++) {
            if (s->texture_slots[i].flags & 1u) {
                wrap_mask |= (s->texture_slots[i].stage == 0u) ? 1u : 2u;
            }
        }
        if (wrap_mask & 1u) {
            memcpy(d->sampler_wrap_vs, s->sampler_wrap_vs, sizeof(d->sampler_wrap_vs));
        }
        if (wrap_mask & 2u) {
            memcpy(d->sampler_wrap_fs, s->sampler_wrap_fs, sizeof(d->sampler_wrap_fs));
        }
        return;
    }
    memcpy(dst_ptr, src_ptr, size);
}

static int mglKindPoolRehashLocked(MGLKindPool *kp, uint32_t new_cap)
{
    if (new_cap == kp->hash_cap && kp->live_count == 0u && kp->cached_count == 0u && kp->hash_table) {
        memset(kp->hash_table, 0, (size_t)new_cap * sizeof(uint32_t));
        kp->tombstone_count = 0u;
        return 0;
    }
    uint32_t *nt = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    if (!nt) {
        return -1;
    }
    uint32_t mask = new_cap - 1u;
    uint32_t used = atomic_load_explicit(&kp->slot_used, memory_order_relaxed);
    for (uint32_t s = 1u; s < used; s++) {
        MGLBlockSlot *slot = mglKindPoolSlotLocked(kp, s);
        if (!slot || !slot->in_use) {
            continue;
        }
        uint32_t pos = (uint32_t)(slot->content_hash) & mask;
        while (nt[pos] != MGL_HASH_EMPTY) {
            pos = (pos + 1u) & mask;
        }
        nt[pos] = s;
    }
    free(kp->hash_table);
    kp->hash_table = nt;
    kp->hash_cap = new_cap;
    kp->tombstone_count = 0u;
    return 0;
}

static void mglKindPoolRemoveHashLocked(MGLKindPool *kp, uint64_t hash, uint32_t slot_idx)
{
    if (!kp->hash_table || kp->hash_cap == 0u) {
        return;
    }
    uint32_t mask = kp->hash_cap - 1u;
    uint32_t pos = (uint32_t)hash & mask;
    for (uint32_t probe = 0u; probe < kp->hash_cap; probe++) {
        uint32_t entry = kp->hash_table[pos];
        if (entry == MGL_HASH_EMPTY) {
            return;
        }
        if (entry == slot_idx) {
            kp->hash_table[pos] = MGL_HASH_TOMBSTONE;
            kp->tombstone_count++;
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

static void mglKindPoolCacheUnlinkLocked(MGLKindPool *kp, uint32_t id, MGLBlockSlot *slot)
{
    if (!slot || !slot->in_cache) return;
    if (slot->cache_prev != 0u) {
        MGLBlockSlot *prev = mglKindPoolSlotLocked(kp, slot->cache_prev);
        if (prev) prev->cache_next = slot->cache_next;
    } else {
        kp->cache_head = slot->cache_next;
    }
    if (slot->cache_next != 0u) {
        MGLBlockSlot *next = mglKindPoolSlotLocked(kp, slot->cache_next);
        if (next) next->cache_prev = slot->cache_prev;
    } else {
        kp->cache_tail = slot->cache_prev;
    }
    slot->cache_prev = 0u;
    slot->cache_next = 0u;
    slot->in_cache = 0u;
    if (kp->cached_count > 0u) kp->cached_count--;
    (void)id;
}

static void mglKindPoolPushFreeLocked(MGLKindPool *kp, uint32_t id)
{
    if (kp->free_count >= kp->free_cap) {
        uint32_t ncap = kp->free_cap ? kp->free_cap * 2u : 64u;
        uint32_t *nfl = (uint32_t *)realloc(kp->free_list, (size_t)ncap * sizeof(uint32_t));
        if (nfl) {
            kp->free_list = nfl;
            kp->free_cap = ncap;
        }
    }
    if (kp->free_count < kp->free_cap) {
        kp->free_list[kp->free_count++] = id;
    }
}

MGLBlockPool *mglBlockPoolCreate(void)
{
    MGLBlockPool *pool = (MGLBlockPool *)calloc(1, sizeof(*pool));
    if (!pool) {
        return NULL;
    }
    atomic_init(&pool->hits, 0ull);
    atomic_init(&pool->misses, 0ull);
    for (int k = 0; k < MGL_BLK_COUNT; k++) {
        MGLKindPool *kp = &pool->kinds[k];
        if (pthread_mutex_init(&kp->lock, NULL) != 0) {
            for (int j = 0; j < k; j++) {
                pthread_mutex_destroy(&pool->kinds[j].lock);
            }
            free(pool);
            return NULL;
        }
        kp->block_size = mglBlockKindSize((MGLBlockKind)k);
        kp->use_hash = (k != MGL_BLK_UNIFORMS);
        /* Per-chunk scenes (e.g. Minecraft 1.21.11) bind ~1,600+ distinct VBO
         * and UBO-offset states per frame. A 16/64-entry grace cache thrashes
         * 100% every frame; 4096 slots cover a full frame working set cleanly. */
        kp->max_cached = (k == MGL_BLK_UNIFORMS) ? 0u
                       : ((k == MGL_BLK_VERTEX_INPUT || k == MGL_BLK_RESOURCES)
                              ? 4096u
                              : 256u);
        atomic_init(&kp->hits, 0ull);
        atomic_init(&kp->misses, 0ull);
        atomic_init(&kp->slot_used, 1u); /* slot 0 reserved as invalid */
        for (uint32_t p = 0u; p < MGL_POOL_MAX_PAGES; p++) {
            atomic_init(&kp->pages[p], NULL);
        }
        if (kp->use_hash) {
            kp->hash_cap = MGL_INITIAL_HASH_CAP;
            kp->hash_table = (uint32_t *)calloc(kp->hash_cap, sizeof(uint32_t));
            if (!kp->hash_table) {
                mglBlockPoolDestroy(pool);
                return NULL;
            }
        }
        if (mglKindPoolAllocPageLocked(kp) != 0) {
            mglBlockPoolDestroy(pool);
            return NULL;
        }
    }
    return pool;
}

void mglBlockPoolDestroy(MGLBlockPool *pool)
{
    if (!pool) {
        return;
    }
    for (int k = 0; k < MGL_BLK_COUNT; k++) {
        MGLKindPool *kp = &pool->kinds[k];
        for (uint32_t p = 0u; p < kp->page_count; p++) {
            MGLBlockSlot *page = atomic_load_explicit(&kp->pages[p], memory_order_relaxed);
            free(page);
            free(kp->data_slabs[p]);
        }
        free(kp->free_list);
        free(kp->hash_table);
        pthread_mutex_destroy(&kp->lock);
    }
    free(pool);
}

MGLBlockId mglBlockPoolIntern(MGLBlockPool *pool,
                              MGLBlockKind kind,
                              const void *block_data,
                              size_t size)
{
    if (!pool || !block_data || (int)kind < 0 || kind >= MGL_BLK_COUNT) {
        return MGL_BLOCK_ID_INVALID;
    }
    MGLKindPool *kp = &pool->kinds[kind];
    uint64_t hash = 0u;
    uint32_t pos = 0u;
    uint32_t first_tombstone = UINT32_MAX;

    if (kp->use_hash) {
        hash = mglBlockHashForKind(kind, block_data, size);
    }

    pthread_mutex_lock(&kp->lock);
    if (size != kp->block_size || kp->block_size == 0u) {
        pthread_mutex_unlock(&kp->lock);
        return MGL_BLOCK_ID_INVALID;
    }

    if (kp->use_hash) {
        const uint32_t active_entries = kp->live_count + kp->cached_count;
        if ((active_entries + kp->tombstone_count + 1u) * 10u >= kp->hash_cap * 6u) {
            uint32_t new_cap = ((active_entries + 1u) * 10u >= kp->hash_cap * 6u)
                ? (kp->hash_cap * 2u) : kp->hash_cap;
            if (mglKindPoolRehashLocked(kp, new_cap) != 0) {
                pthread_mutex_unlock(&kp->lock);
                return MGL_BLOCK_ID_INVALID;
            }
        }

        uint32_t mask = kp->hash_cap - 1u;
        pos = (uint32_t)hash & mask;

        for (uint32_t probe = 0u; probe < kp->hash_cap; probe++) {
            uint32_t entry = kp->hash_table[pos];
            if (entry == MGL_HASH_EMPTY) {
                break;
            }
            if (entry == MGL_HASH_TOMBSTONE) {
                if (first_tombstone == UINT32_MAX) {
                    first_tombstone = pos;
                }
            } else {
                MGLBlockSlot *slot = mglKindPoolSlotLocked(kp, entry);
                if (slot && slot->in_use && slot->content_hash == hash &&
                    mglBlockEqualForKind(kind, slot->data, block_data, size)) {
                    if (slot->in_cache) {
                        /* Revive zero-ref cached block back to live. */
                        mglKindPoolCacheUnlinkLocked(kp, entry, slot);
                        atomic_store_explicit(&slot->refcount, 1u, memory_order_release);
                        kp->live_count++;
                    } else {
                        atomic_fetch_add_explicit(&slot->refcount, 1u, memory_order_relaxed);
                    }
                    atomic_fetch_add_explicit(&kp->hits, 1ull, memory_order_relaxed);
                    atomic_fetch_add_explicit(&pool->hits, 1ull, memory_order_relaxed);
                    pthread_mutex_unlock(&kp->lock);
                    return (MGLBlockId)entry;
                }
            }
            pos = (pos + 1u) & mask;
        }
    }

    uint32_t slot_idx = 0u;
    if (kp->free_count > 0u) {
        slot_idx = kp->free_list[--kp->free_count];
    } else {
        uint32_t used = atomic_load_explicit(&kp->slot_used, memory_order_relaxed);
        uint32_t cap = kp->page_count * MGL_POOL_PAGE_SIZE;
        if (used >= cap) {
            if (mglKindPoolAllocPageLocked(kp) != 0) {
                pthread_mutex_unlock(&kp->lock);
                return MGL_BLOCK_ID_INVALID;
            }
        }
        slot_idx = used;
        atomic_store_explicit(&kp->slot_used, used + 1u, memory_order_release);
    }

    MGLBlockSlot *dst = mglKindPoolSlotLocked(kp, slot_idx);
    if (!dst || !dst->data) {
        pthread_mutex_unlock(&kp->lock);
        return MGL_BLOCK_ID_INVALID;
    }
    mglBlockCopyForKind(kind, dst->data, block_data, size);
    if (kp->use_hash) {
        memcpy(dst->data, &hash, sizeof(hash));
    }
    dst->content_hash = hash;
    dst->in_use = 1u;
    atomic_store_explicit(&dst->refcount, 1u, memory_order_release);
    kp->live_count++;
    atomic_fetch_add_explicit(&kp->misses, 1ull, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->misses, 1ull, memory_order_relaxed);

    if (kp->use_hash) {
        uint32_t insert_pos;
        if (first_tombstone != UINT32_MAX) {
            insert_pos = first_tombstone;
            if (kp->tombstone_count > 0u) {
                kp->tombstone_count--;
            }
        } else {
            insert_pos = pos;
        }
        kp->hash_table[insert_pos] = slot_idx;
    }
    pthread_mutex_unlock(&kp->lock);
    return (MGLBlockId)slot_idx;
}

void mglBlockPoolRetain(MGLBlockPool *pool, MGLBlockKind kind, MGLBlockId id)
{
    if (!pool || (int)kind < 0 || kind >= MGL_BLK_COUNT || id == MGL_BLOCK_ID_INVALID) {
        return;
    }
    MGLKindPool *kp = &pool->kinds[kind];
    MGLBlockSlot *slot = mglKindPoolSlotLockFree(kp, id);
    if (!slot) {
        return;
    }
    /* Caller already holds a live reference (refcount >= 1), so a single
     * relaxed atomic fetch_add avoids a CAS loop on the hot draw path. */
    atomic_fetch_add_explicit(&slot->refcount, 1u, memory_order_relaxed);
}

void mglBlockPoolRelease(MGLBlockPool *pool, MGLBlockKind kind, MGLBlockId id)
{
    if (!pool || (int)kind < 0 || kind >= MGL_BLK_COUNT || id == MGL_BLOCK_ID_INVALID) {
        return;
    }
    MGLKindPool *kp = &pool->kinds[kind];
    MGLBlockSlot *slot = mglKindPoolSlotLockFree(kp, id);
    if (!slot) {
        return;
    }

    /* Lock-free fast path when another owner still holds a reference (refcount > 1).
     * Never transitions 1 -> 0 without holding kp->lock. */
    uint32_t cur = atomic_load_explicit(&slot->refcount, memory_order_acquire);
    while (cur > 1u) {
        if (atomic_compare_exchange_weak_explicit(&slot->refcount, &cur, cur - 1u,
                                                  memory_order_acq_rel,
                                                  memory_order_acquire)) {
            return;
        }
    }
    if (cur == 0u) {
        return;
    }

    pthread_mutex_lock(&kp->lock);
    cur = atomic_load_explicit(&slot->refcount, memory_order_acquire);
    while (cur > 1u) {
        if (atomic_compare_exchange_weak_explicit(&slot->refcount, &cur, cur - 1u,
                                                  memory_order_acq_rel,
                                                  memory_order_acquire)) {
            pthread_mutex_unlock(&kp->lock);
            return;
        }
    }
    if (cur == 0u || !slot->in_use) {
        pthread_mutex_unlock(&kp->lock);
        return;
    }

    atomic_store_explicit(&slot->refcount, 0u, memory_order_release);
    kp->live_count--;

    if (kp->use_hash && kp->max_cached > 0u) {
        /* Retain zero-ref block in hash_table with an LRU grace window so
         * recurring passes across chunks/frames hit without rehashing. */
        slot->in_cache = 1u;
        slot->cache_prev = kp->cache_tail;
        slot->cache_next = 0u;
        if (kp->cache_tail != 0u) {
            MGLBlockSlot *tail = mglKindPoolSlotLocked(kp, kp->cache_tail);
            if (tail) tail->cache_next = id;
        } else {
            kp->cache_head = id;
        }
        kp->cache_tail = id;
        kp->cached_count++;

        while (kp->cached_count > kp->max_cached && kp->cache_head != 0u) {
            uint32_t victim_id = kp->cache_head;
            MGLBlockSlot *victim = mglKindPoolSlotLocked(kp, victim_id);
            if (!victim) break;
            mglKindPoolCacheUnlinkLocked(kp, victim_id, victim);
            mglKindPoolRemoveHashLocked(kp, victim->content_hash, victim_id);
            victim->in_use = 0u;
            mglKindPoolPushFreeLocked(kp, victim_id);
        }
    } else {
        if (kp->use_hash) {
            mglKindPoolRemoveHashLocked(kp, slot->content_hash, id);
        }
        slot->in_use = 0u;
        mglKindPoolPushFreeLocked(kp, id);
    }
    pthread_mutex_unlock(&kp->lock);
}

const void *mglBlockPoolGet(const MGLBlockPool *pool,
                            MGLBlockKind kind,
                            MGLBlockId id)
{
    if (!pool || (int)kind < 0 || kind >= MGL_BLK_COUNT || id == MGL_BLOCK_ID_INVALID) {
        return NULL;
    }
    const MGLKindPool *kp = &pool->kinds[kind];
    MGLBlockSlot *slot = mglKindPoolSlotLockFree(kp, id);
    if (!slot || atomic_load_explicit(&slot->refcount, memory_order_acquire) == 0u) {
        return NULL;
    }
    return slot->data;
}

void mglBlockPoolStats(const MGLBlockPool *pool,
                       uint64_t *hits_out,
                       uint64_t *misses_out,
                       uint32_t *live_blocks_out)
{
    if (!pool) {
        if (hits_out) *hits_out = 0u;
        if (misses_out) *misses_out = 0u;
        if (live_blocks_out) *live_blocks_out = 0u;
        return;
    }
    if (hits_out) *hits_out = atomic_load_explicit(&pool->hits, memory_order_relaxed);
    if (misses_out) *misses_out = atomic_load_explicit(&pool->misses, memory_order_relaxed);
    if (live_blocks_out) {
        uint32_t live = 0u;
        for (int k = 0; k < MGL_BLK_COUNT; k++) {
            MGLKindPool *kp = &((MGLBlockPool *)pool)->kinds[k];
            pthread_mutex_lock(&kp->lock);
            live += kp->live_count;
            pthread_mutex_unlock(&kp->lock);
        }
        *live_blocks_out = live;
    }
}

void mglBlockPoolKindStats(const MGLBlockPool *pool,
                           MGLBlockKind kind,
                           uint64_t *hits_out,
                           uint64_t *misses_out,
                           uint32_t *live_blocks_out)
{
    if (!pool || (int)kind < 0 || kind >= MGL_BLK_COUNT) {
        if (hits_out) *hits_out = 0u;
        if (misses_out) *misses_out = 0u;
        if (live_blocks_out) *live_blocks_out = 0u;
        return;
    }
    MGLKindPool *kp = &((MGLBlockPool *)pool)->kinds[kind];
    if (hits_out) *hits_out = atomic_load_explicit(&kp->hits, memory_order_relaxed);
    if (misses_out) *misses_out = atomic_load_explicit(&kp->misses, memory_order_relaxed);
    if (live_blocks_out) {
        pthread_mutex_lock(&kp->lock);
        *live_blocks_out = kp->live_count;
        pthread_mutex_unlock(&kp->lock);
    }
}

const char *mglBlockKindName(MGLBlockKind kind)
{
    switch (kind) {
    case MGL_BLK_RASTER:        return "RASTER";
    case MGL_BLK_DEPTH_STENCIL: return "DEPTH_STENCIL";
    case MGL_BLK_BLEND:         return "BLEND";
    case MGL_BLK_VIEWPORT:      return "VIEWPORT";
    case MGL_BLK_VERTEX_INPUT:  return "VERTEX_INPUT";
    case MGL_BLK_PROGRAM:       return "PROGRAM";
    case MGL_BLK_RESOURCES:     return "RESOURCES";
    case MGL_BLK_UNIFORMS:      return "UNIFORMS";
    case MGL_BLK_FRAMEBUFFER:   return "FRAMEBUFFER";
    case MGL_BLK_MISC:          return "MISC";
    default:                    return "UNKNOWN";
    }
}

double mglBlockPoolHitRate(const MGLBlockPool *pool)
{
    uint64_t hits = 0u, misses = 0u;
    mglBlockPoolStats(pool, &hits, &misses, NULL);
    uint64_t total = hits + misses;
    return total ? ((double)hits / (double)total) : 0.0;
}
