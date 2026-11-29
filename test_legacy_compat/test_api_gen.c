/* SPDX-License-Identifier: LGPL-3.0-only
 * Unit test for Phase 7 gl.xml generated API metadata & O(log N) lookup table.
 */
#include "mgl_api_lookup.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    printf("=== test_api_gen ===\n");

    const uint32_t total = mglApiTotalCommandCount();
    assert(total >= 600u);
    assert(MGL_API_GL46_CORE_COUNT >= 600u);
    assert(MGL_API_GLES32_COUNT >= 300u);

    /* Verify strict lexicographical sorting & round-trip lookup for every entry. */
    for (uint32_t i = 0; i < total; ++i) {
        const MGLApiCommandMeta *cur = mglApiCommandAt(i);
        assert(cur != NULL && cur->name != NULL && cur->index == i);
        if (i > 0) {
            const MGLApiCommandMeta *prev = mglApiCommandAt(i - 1u);
            assert(strcmp(prev->name, cur->name) < 0);
        }
        const MGLApiCommandMeta *found = mglApiLookupCommand(cur->name);
        assert(found == cur);
    }

    /* Verify key GL 4.6 Core / Sodium / ES 3.2 commands. */
    assert(mglApiIsGL46Core("glMultiDrawElementsBaseVertex"));
    assert(mglApiHasNoErrorFastPath("glMultiDrawElementsBaseVertex"));
    assert(mglApiIsGL46Core("glBufferStorage"));
    assert(mglApiIsGL46Core("glClientWaitSync"));
    assert(mglApiIsGLES32("glDrawArrays"));
    assert(mglApiIsGLES32("glUseProgram"));
    assert(!mglApiIsGL46Core("glBegin")); /* removed in Core profile */
    assert(mglApiLookupCommand("glNonExistentFunctionXYZ") == NULL);

    printf("  [PASS] api_gen (total=%u, gl46_core=%u, gles32=%u, binary_search=100%%)\n",
           total, MGL_API_GL46_CORE_COUNT, MGL_API_GLES32_COUNT);
    printf("ALL API GEN TESTS PASSED.\n");
    return 0;
}
