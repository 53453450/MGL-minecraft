/* SPDX-License-Identifier: LGPL-3.0-only */
#include "block_pool.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

enum {
    MGL_HASH_EMPTY = 0u,
    MGL_HASH_TOMBSTONE = 0xFFFFFFFFu,
    MGL_INITIAL_SLOTS = 64u,
    MGL_INITIAL_HASH_CAP = 128u,
};

typedef struct MGLBlockSlot {
    uint64_t content_hash;
    uint32_t refcount;
    uint8_t  in_use;
    uint8_t  pad[3];
    uint8_t *data;
} MGLBlockSlot;

typedef struct MGLKindPool {
    size_t        block_size;
    MGLBlockSlot *slots;     /* 1-based indexing: slots[1..slot_cap-1] */
    uint32_t      slot_cap;
    uint32_t      slot_used; /* high-water mark */
    uint32_t     *free_list;
    uint32_t      free_count;
    uint32_t      free_cap;
    uint32_t     *hash_table; /* stores slot index, 0=empty, 0xFFFFFFFF=tombstone */
    uint32_t      hash_cap;
    uint32_t      live_count;
} MGLKindPool;

struct MGLBlockPool {
    pthread_mutex_t lock;
    MGLKindPool     kinds[MGL_BLK_COUNT];
    uint64_t        hits;
    uint64_t        misses;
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

uint64_t mglBlockHashBytes(const void *block_data, size_t size)
{
    if (!block_data || size <= sizeof(uint64_t)) {
        return 0u;
    }
    const uint8_t *bytes = (const uint8_t *)block_data + sizeof(uint64_t);
    size_t len = size - sizeof(uint64_t);
    uint64_t h1 = 14695981039346656037ull ^ (uint64_t)len;
    uint64_t h2 = 0x9e3779b97f4a7c15ull;
    size_t i = 0;
    for (; i + 16u <= len; i += 16u) {
        uint64_t w1, w2;
        memcpy(&w1, bytes + i, sizeof(w1));
        memcpy(&w2, bytes + i + 8u, sizeof(w2));
        h1 ^= w1 * 0xbf58476d1ce4e5b9ull;
        h1 = (h1 << 31) | (h1 >> 33);
        h1 *= 0x94d049bb133111ebull;
        h2 ^= w2 * 0x94d049bb133111ebull;
        h2 = (h2 << 27) | (h2 >> 37);
        h2 *= 0xbf58476d1ce4e5b9ull;
    }
    for (; i + 8u <= len; i += 8u) {
        uint64_t w;
        memcpy(&w, bytes + i, sizeof(w));
        h1 ^= w * 0xbf58476d1ce4e5b9ull;
        h1 = (h1 << 31) | (h1 >> 33);
        h1 *= 0x94d049bb133111ebull;
    }
    for (; i < len; i++) {
        h1 ^= (uint64_t)bytes[i];
        h1 *= 1099511628211ull;
    }
    uint64_t h = h1 ^ (h2 * 0xff51afd7ed558ccdull);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h ? h : 1ull;
}

static int mglBlockEqualPayload(const void *a, const void *b, size_t size)
{
    if (size <= sizeof(uint64_t)) {
        return 1;
    }
    return memcmp((const uint8_t *)a + sizeof(uint64_t),
                  (const uint8_t *)b + sizeof(uint64_t),
                  size - sizeof(uint64_t)) == 0;
}

static int mglKindPoolRehash(MGLKindPool *kp, uint32_t new_cap)
{
    uint32_t *nt = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    if (!nt) {
        return -1;
    }
    uint32_t mask = new_cap - 1u;
    for (uint32_t s = 1u; s < kp->slot_used; s++) {
        if (!kp->slots[s].in_use) {
            continue;
        }
        uint32_t pos = (uint32_t)(kp->slots[s].content_hash) & mask;
        while (nt[pos] != MGL_HASH_EMPTY) {
            pos = (pos + 1u) & mask;
        }
        nt[pos] = s;
    }
    free(kp->hash_table);
    kp->hash_table = nt;
    kp->hash_cap = new_cap;
    return 0;
}

static void mglKindPoolRemoveHash(MGLKindPool *kp, uint64_t hash, uint32_t slot_idx)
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
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

MGLBlockPool *mglBlockPoolCreate(void)
{
    MGLBlockPool *pool = (MGLBlockPool *)calloc(1, sizeof(*pool));
    if (!pool) {
        return NULL;
    }
    if (pthread_mutex_init(&pool->lock, NULL) != 0) {
        free(pool);
        return NULL;
    }
    for (int k = 0; k < MGL_BLK_COUNT; k++) {
        MGLKindPool *kp = &pool->kinds[k];
        kp->block_size = mglBlockKindSize((MGLBlockKind)k);
        kp->slot_cap = MGL_INITIAL_SLOTS;
        kp->slot_used = 1u; /* slot 0 reserved as invalid */
        kp->slots = (MGLBlockSlot *)calloc(kp->slot_cap, sizeof(MGLBlockSlot));
        kp->hash_cap = MGL_INITIAL_HASH_CAP;
        kp->hash_table = (uint32_t *)calloc(kp->hash_cap, sizeof(uint32_t));
        if (!kp->slots || !kp->hash_table) {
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
        if (kp->slots) {
            for (uint32_t i = 1u; i < kp->slot_used; i++) {
                free(kp->slots[i].data);
            }
            free(kp->slots);
        }
        free(kp->free_list);
        free(kp->hash_table);
    }
    pthread_mutex_destroy(&pool->lock);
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
    /* Compute content hash before acquiring pool->lock so hashing never
     * serializes the app thread against encode-thread releases. */
    uint64_t hash = mglBlockHashBytes(block_data, size);
    pthread_mutex_lock(&pool->lock);
    MGLKindPool *kp = &pool->kinds[kind];
    if (size != kp->block_size || kp->block_size == 0u) {
        pthread_mutex_unlock(&pool->lock);
        return MGL_BLOCK_ID_INVALID;
    }

    if ((kp->live_count + 1u) * 10u >= kp->hash_cap * 6u) {
        if (mglKindPoolRehash(kp, kp->hash_cap * 2u) != 0) {
            pthread_mutex_unlock(&pool->lock);
            return MGL_BLOCK_ID_INVALID;
        }
    }

    uint32_t mask = kp->hash_cap - 1u;
    uint32_t pos = (uint32_t)hash & mask;
    uint32_t first_tombstone = UINT32_MAX;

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
            MGLBlockSlot *slot = &kp->slots[entry];
            if (slot->in_use && slot->content_hash == hash &&
                mglBlockEqualPayload(slot->data, block_data, size)) {
                slot->refcount++;
                pool->hits++;
                pthread_mutex_unlock(&pool->lock);
                return (MGLBlockId)entry;
            }
        }
        pos = (pos + 1u) & mask;
    }

    uint32_t slot_idx = 0u;
    if (kp->free_count > 0u) {
        slot_idx = kp->free_list[--kp->free_count];
    } else {
        if (kp->slot_used >= kp->slot_cap) {
            uint32_t new_cap = kp->slot_cap * 2u;
            MGLBlockSlot *ns = (MGLBlockSlot *)realloc(
                kp->slots, (size_t)new_cap * sizeof(MGLBlockSlot));
            if (!ns) {
                pthread_mutex_unlock(&pool->lock);
                return MGL_BLOCK_ID_INVALID;
            }
            memset(ns + kp->slot_cap, 0,
                   (size_t)(new_cap - kp->slot_cap) * sizeof(MGLBlockSlot));
            kp->slots = ns;
            kp->slot_cap = new_cap;
        }
        slot_idx = kp->slot_used++;
    }

    MGLBlockSlot *dst = &kp->slots[slot_idx];
    if (!dst->data) {
        dst->data = (uint8_t *)malloc(size);
        if (!dst->data) {
            pthread_mutex_unlock(&pool->lock);
            return MGL_BLOCK_ID_INVALID;
        }
    }
    memcpy(dst->data, block_data, size);
    memcpy(dst->data, &hash, sizeof(hash));
    dst->content_hash = hash;
    dst->refcount = 1u;
    dst->in_use = 1u;
    kp->live_count++;
    pool->misses++;

    uint32_t insert_pos = (first_tombstone != UINT32_MAX) ? first_tombstone : pos;
    kp->hash_table[insert_pos] = slot_idx;
    pthread_mutex_unlock(&pool->lock);
    return (MGLBlockId)slot_idx;
}

void mglBlockPoolRetain(MGLBlockPool *pool, MGLBlockKind kind, MGLBlockId id)
{
    if (!pool || (int)kind < 0 || kind >= MGL_BLK_COUNT || id == MGL_BLOCK_ID_INVALID) {
        return;
    }
    pthread_mutex_lock(&pool->lock);
    MGLKindPool *kp = &pool->kinds[kind];
    if (id < kp->slot_used && kp->slots[id].in_use) {
        kp->slots[id].refcount++;
    }
    pthread_mutex_unlock(&pool->lock);
}

void mglBlockPoolRelease(MGLBlockPool *pool, MGLBlockKind kind, MGLBlockId id)
{
    if (!pool || (int)kind < 0 || kind >= MGL_BLK_COUNT || id == MGL_BLOCK_ID_INVALID) {
        return;
    }
    pthread_mutex_lock(&pool->lock);
    MGLKindPool *kp = &pool->kinds[kind];
    if (id >= kp->slot_used || !kp->slots[id].in_use) {
        pthread_mutex_unlock(&pool->lock);
        return;
    }
    MGLBlockSlot *slot = &kp->slots[id];
    if (slot->refcount > 1u) {
        slot->refcount--;
        pthread_mutex_unlock(&pool->lock);
        return;
    }
    mglKindPoolRemoveHash(kp, slot->content_hash, id);
    slot->refcount = 0u;
    slot->in_use = 0u;
    kp->live_count--;

    if (kp->free_count >= kp->free_cap) {
        uint32_t ncap = kp->free_cap ? kp->free_cap * 2u : 32u;
        uint32_t *nfl = (uint32_t *)realloc(kp->free_list, (size_t)ncap * sizeof(uint32_t));
        if (nfl) {
            kp->free_list = nfl;
            kp->free_cap = ncap;
        }
    }
    if (kp->free_count < kp->free_cap) {
        kp->free_list[kp->free_count++] = id;
    }
    pthread_mutex_unlock(&pool->lock);
}

const void *mglBlockPoolGet(const MGLBlockPool *pool,
                            MGLBlockKind kind,
                            MGLBlockId id)
{
    if (!pool || (int)kind < 0 || kind >= MGL_BLK_COUNT || id == MGL_BLOCK_ID_INVALID) {
        return NULL;
    }
    pthread_mutex_t *mtx = &((MGLBlockPool *)pool)->lock;
    pthread_mutex_lock(mtx);
    const MGLKindPool *kp = &pool->kinds[kind];
    const void *data = NULL;
    if (id < kp->slot_used && kp->slots[id].in_use) {
        data = kp->slots[id].data;
    }
    pthread_mutex_unlock(mtx);
    return data;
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
    pthread_mutex_t *mtx = &((MGLBlockPool *)pool)->lock;
    pthread_mutex_lock(mtx);
    if (hits_out) *hits_out = pool->hits;
    if (misses_out) *misses_out = pool->misses;
    if (live_blocks_out) {
        uint32_t total = 0u;
        for (int k = 0; k < MGL_BLK_COUNT; k++) {
            total += pool->kinds[k].live_count;
        }
        *live_blocks_out = total;
    }
    pthread_mutex_unlock(mtx);
}

double mglBlockPoolHitRate(const MGLBlockPool *pool)
{
    if (!pool) {
        return 0.0;
    }
    pthread_mutex_t *mtx = &((MGLBlockPool *)pool)->lock;
    pthread_mutex_lock(mtx);
    uint64_t total = pool->hits + pool->misses;
    double rate = total ? ((double)pool->hits / (double)total) : 0.0;
    pthread_mutex_unlock(mtx);
    return rate;
}
