/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_COMPILER_COMPILE_SERVICE_H
#define MGL_COMPILER_COMPILE_SERVICE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t MGLCompileTicket;

typedef struct MGLCompileJobDesc {
    const char *source;
    size_t      source_len;
    uint32_t    stage;
    uint32_t    flags;
    uint32_t    abi_version;
} MGLCompileJobDesc;

typedef struct MGLCompileResult {
    bool     success;
    bool     from_mem_cache;
    bool     from_disk_cache;
    uint8_t *metallib_bytes; /* owned by caller if mglCompileResultFree called */
    size_t   metallib_size;
    char    *error_log;
} MGLCompileResult;

/* Pluggable compiler backend callback (GLSL -> AIR metallib bytes).
 * Returns 0 on success and populates *out_bytes / *out_size (malloc'd). */
typedef int (*MGLCompileBackendFn)(void *user,
                                   const MGLCompileJobDesc *desc,
                                   uint8_t **out_bytes,
                                   size_t *out_size,
                                   char **out_error_log);

typedef struct MGLCompileServiceStats {
    uint64_t jobs_submitted;
    uint64_t jobs_compiled;
    uint64_t mem_cache_hits;
    uint64_t disk_cache_hits;
    uint64_t disk_cache_writes;
    uint64_t compile_failures;
} MGLCompileServiceStats;

typedef struct MGLCompileService MGLCompileService;

/* Create an asynchronous shader compile service with `worker_count` threads
 * and optional content-addressed disk cache directory (`cache_dir` may be NULL). */
MGLCompileService *mglCompileServiceCreate(uint32_t worker_count,
                                           const char *cache_dir,
                                           MGLCompileBackendFn backend_fn,
                                           void *backend_user);

void mglCompileServiceDestroy(MGLCompileService *svc);

/* Compute deterministic 64-bit content cache key for a compile job. */
uint64_t mglCompileServiceComputeKey(const MGLCompileJobDesc *desc);

/* Submit an async compilation job. Returns a non-zero ticket immediately. */
MGLCompileTicket mglCompileServiceSubmit(MGLCompileService *svc,
                                         const MGLCompileJobDesc *desc);

/* Non-blocking completion poll (for GL_COMPLETION_STATUS_KHR). */
bool mglCompileServicePoll(MGLCompileService *svc, MGLCompileTicket ticket);

/* Wait for completion and retrieve a copy of the compile result.
 * Consumes the ticket; caller must call mglCompileResultFree(&out). */
bool mglCompileServiceWait(MGLCompileService *svc,
                           MGLCompileTicket ticket,
                           MGLCompileResult *out);

void mglCompileResultFree(MGLCompileResult *res);

/* Adjust active compile worker concurrency limit (for glMaxShaderCompilerThreadsKHR).
 * Passing 0 restores the service's worker pool size; values > pool size are clamped. */
void mglCompileServiceSetMaxThreads(MGLCompileService *svc, uint32_t max_threads);
uint32_t mglCompileServiceGetMaxThreads(const MGLCompileService *svc);

/* Set maximum disk cache budget in bytes (default 256 MB; 0 disables eviction). */
void mglCompileServiceSetDiskCacheLimit(MGLCompileService *svc, uint64_t max_bytes);

MGLCompileServiceStats mglCompileServiceGetStats(const MGLCompileService *svc);

#ifdef __cplusplus
}
#endif

#endif /* MGL_COMPILER_COMPILE_SERVICE_H */
