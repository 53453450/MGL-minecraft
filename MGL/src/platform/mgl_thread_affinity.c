#include "mgl_thread_affinity.h"

#include <pthread.h>

uint64_t mglCurrentThreadID(void)
{
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    return tid;
}

#if !defined(MGL_DISABLE_THREAD_CHECKS)
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

_Atomic uint64_t g_mglGLThreadID = 0;

void mglClaimGLThread(void)
{
    uint64_t expected = 0;
    uint64_t self = mglCurrentThreadID();
    /* First arrival claims; later calls are idempotent. */
    atomic_compare_exchange_strong_explicit(&g_mglGLThreadID, &expected, self,
                                            memory_order_acq_rel,
                                            memory_order_acquire);
}

void mglAcquireGLThread(void)
{
    uint64_t self = mglCurrentThreadID();
    uint64_t prev = atomic_exchange_explicit(&g_mglGLThreadID, self,
                                             memory_order_acq_rel);
    if (prev != 0 && prev != self) {
        fprintf(stderr,
                "MGL WARNING: GL thread ownership transferred from %llu to %llu without prior release\n",
                (unsigned long long)prev, (unsigned long long)self);
    }
}

void mglReleaseGLThread(void)
{
    uint64_t expected = mglCurrentThreadID();
    atomic_compare_exchange_strong_explicit(&g_mglGLThreadID, &expected, 0,
                                            memory_order_release,
                                            memory_order_relaxed);
}

void mglAssertGLThreadImpl(const char *fn, const char *file, int line)
{
    uint64_t owner = atomic_load_explicit(&g_mglGLThreadID, memory_order_acquire);
    uint64_t self  = mglCurrentThreadID();
    if (owner != 0 && owner != self) {
        fprintf(stderr,
                "MGL FATAL: thread affinity violation in %s (%s:%d)\n"
                "  GL thread = %llu, calling thread = %llu\n",
                fn, file, line,
                (unsigned long long)owner, (unsigned long long)self);
        abort();    /* fail at the first violation, not in later heap corruption */
    }
}
#endif /* !MGL_DISABLE_THREAD_CHECKS */
