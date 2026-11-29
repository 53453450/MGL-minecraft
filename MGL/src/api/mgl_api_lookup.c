/* SPDX-License-Identifier: LGPL-3.0-only */
#include "mgl_api_lookup.h"

#include <string.h>

static const MGLApiCommandMeta kMGLApiCommands[MGL_API_TOTAL_COUNT] = {
    MGL_API_COMMAND_TABLE_ENTRIES
};

const MGLApiCommandMeta *mglApiLookupCommand(const char *name)
{
    if (!name || !name[0]) {
        return NULL;
    }
    size_t lo = 0u;
    size_t hi = (size_t)MGL_API_TOTAL_COUNT;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        int cmp = strcmp(kMGLApiCommands[mid].name, name);
        if (cmp == 0) {
            return &kMGLApiCommands[mid];
        }
        if (cmp < 0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return NULL;
}

bool mglApiIsGL46Core(const char *name)
{
    const MGLApiCommandMeta *m = mglApiLookupCommand(name);
    return m && ((m->flags & MGL_API_FLAG_GL46_CORE) != 0u);
}

bool mglApiIsGLES32(const char *name)
{
    const MGLApiCommandMeta *m = mglApiLookupCommand(name);
    return m && ((m->flags & MGL_API_FLAG_GLES32) != 0u);
}

bool mglApiHasNoErrorFastPath(const char *name)
{
    const MGLApiCommandMeta *m = mglApiLookupCommand(name);
    return m && ((m->flags & MGL_API_FLAG_NO_ERROR_FASTPATH) != 0u);
}

uint32_t mglApiTotalCommandCount(void)
{
    return MGL_API_TOTAL_COUNT;
}

const MGLApiCommandMeta *mglApiCommandAt(uint32_t index)
{
    if (index >= MGL_API_TOTAL_COUNT) {
        return NULL;
    }
    return &kMGLApiCommands[index];
}
