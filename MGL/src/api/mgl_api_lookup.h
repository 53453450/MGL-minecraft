/* SPDX-License-Identifier: LGPL-3.0-only */
#ifndef MGL_API_LOOKUP_H
#define MGL_API_LOOKUP_H

#include "mgl_api_table_gen.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* O(log N) binary-search lookup in the generated GL 4.6 Core + ES 3.2 table. */
const MGLApiCommandMeta *mglApiLookupCommand(const char *name);

bool mglApiIsGL46Core(const char *name);
bool mglApiIsGLES32(const char *name);
bool mglApiHasNoErrorFastPath(const char *name);
uint32_t mglApiTotalCommandCount(void);
const MGLApiCommandMeta *mglApiCommandAt(uint32_t index);

#ifdef __cplusplus
}
#endif

#endif /* MGL_API_LOOKUP_H */
