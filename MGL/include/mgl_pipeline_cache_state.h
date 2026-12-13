/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * This file was added after baseline commit
 * 79d38f666336141d962109a864a6744bf66e438c and is licensed under
 * LGPL-3.0-only by its respective copyright holder.
 * See LICENSE and LICENSING.md.
 */

/*
 * mgl_pipeline_cache_state.h — platform-neutral binary archive path helpers.
 */

#ifndef MGL_PIPELINE_CACHE_STATE_H
#define MGL_PIPELINE_CACHE_STATE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fills `out` with the archive path for `device`. Returns 0 on success. */
int mglPipelineCacheArchiveKey(const void *device, const char *schema,
                               char *out, size_t cap);
int mglPipelineCacheArchiveRemove(const char *path);

#ifdef __cplusplus
}
#endif

#endif /* MGL_PIPELINE_CACHE_STATE_H */
