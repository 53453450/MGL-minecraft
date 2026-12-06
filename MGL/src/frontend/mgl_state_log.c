/*
 * mgl_state_log.m
 * MGL
 *
 * Implementation of the GL State Logging Subsystem.
 * See mgl_state_log.h for the API contract.
 */

#include "mgl_trace_strategy.h"

#include "mgl_env_flags.h"

#include <dispatch/dispatch.h>
#include <stdio.h>
#include <string.h>

void mglAppendFlagName(char *dst, size_t dstSize, size_t *used,
                       const char *name, bool *first)
{
    if (!dst || !name || !used || dstSize == 0) {
        return;
    }

    /* Use caller-tracked *used instead of strlen(dst) to avoid O(n^2)
     * accumulation across repeated appends.  *used includes the NUL
     * terminator (1 for an empty string). */
    size_t pos = (*used > 0) ? *used - 1 : 0;
    if (pos >= dstSize - 1) {
        return;
    }

    int written = snprintf(dst + pos,
                           dstSize - pos,
                           "%s%s",
                           (*first ? "" : "|"),
                           name);
    if (written > 0) {
        *first = false;
        *used = pos + (size_t)written + 1;
    }
}

void mglFormatDirtyBits(uint32_t bits, char *dst, size_t dstSize)
{
    if (!dst || dstSize == 0) {
        return;
    }
    if (bits == 0) {
        snprintf(dst, dstSize, "none");
        return;
    }
    snprintf(dst, dstSize, "0x%x", bits);
}

/* === MIP diagnostic gate / transition latch ===
 * Moved here from the ObjC static inlines in MGLRenderer_Private.h so C and
 * ObjC callers share one implementation; the env var is parsed by the
 * single-source mgl_env_flag.h parser, as before. */
int mglMipDiagEnabled(void)
{
    static int enabled = 0;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        enabled = mgl_env_flag_enabled("MGL_MIP_DIAG") ? 1 : 0;
    });
    return enabled;
}

int mglMipDiagStateChanged(uint64_t *cache, uint64_t signature)
{
    if (!cache || *cache == signature) {
        return 0;
    }
    *cache = signature;
    return 1;
}
