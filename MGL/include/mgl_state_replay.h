/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_state_replay.h — explicit owner of the batch-replay GL state workspace.
 *
 * The deferred-draw flush needs a scratch GLMState that mirrors the live
 * state, becomes ctx->active_state while batches replay, and is torn back
 * down to the live state afterwards.  That lifecycle used to be spread across
 * MGLBatchFlushPass fields and the flush/restore encode file.  This session
 * object is the single place that owns the workspace storage, the saved/live
 * state relationship, replay error slots, and the activate/teardown steps.
 * Batch code keeps draw scheduling; state replay keeps GLMState ownership.
 */

#ifndef MGL_STATE_REPLAY_H
#define MGL_STATE_REPLAY_H

#include "glm_context_fwd.h" /* opaque GLMContext — G5 */
#include "glm_state.h"       /* GLMState workspace layout */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MGLStateReplaySession {
    GLMContext ctx;
    /* Pre-flush active state object.  During replay ctx->active_state points
     * at `workspace`, so this pointer stays on the untouched live state and
     * supplies the cold hash tables snapshot restores need. */
    const GLMState *saved_state;
    /* Replay workspace storage (was MGLBatchFlushPass.saved). */
    GLMState workspace;
    GLenum saved_error;
    GLenum replay_error;
    uint8_t used_workspace;
    /* ctx->active_state currently points at `workspace` (Begin → PrepareTeardown). */
    uint8_t active;
    /* PrepareTeardown saw live state already active (no replay workspace in
     * play); FinishTeardown copies `workspace` back over live in that case. */
    uint8_t restore_saved;
} MGLStateReplaySession;

/* Copy the current active state into the session workspace and switch
 * ctx->active_state to it.  Returns 0 when ctx/active_state is unusable. */
int mglStateReplayBegin(MGLStateReplaySession *session, GLMContext ctx);

/* The replay workspace GLMState (must be ctx->active_state during replay). */
GLMState *mglStateReplayWorkspace(MGLStateReplaySession *session);

/* The untouched pre-flush live state (cold hash-table source). */
const GLMState *mglStateReplaySavedState(MGLStateReplaySession *session);

/* Ensure ctx->active_state is the session workspace (same-key skip path). */
void mglStateReplayEnsureActive(MGLStateReplaySession *session);

/* Clear every pending dirty bit on the workspace. */
void mglStateReplayClearDirty(MGLStateReplaySession *session);

/* OR renderer dirty bits onto the workspace. */
void mglStateReplayMarkDirty(MGLStateReplaySession *session, GLuint dirty_bits);

/* Apply one batch state snapshot to the workspace: selective hot-field copy,
 * cold object hash tables from the saved live state, and program/pipeline
 * pointer restore.  Returns the bytes actually written by the hot copy. */
size_t mglStateReplayApplySnapshot(MGLStateReplaySession *session,
                                   const GLMState *snapshot,
                                   int skip_volatile_tail);

/* Teardown phase 1 (before command-buffer reset): sync hash tables that may
 * have grown through the workspace back onto the live state and point
 * ctx->active_state at &ctx->state again. */
void mglStateReplayPrepareTeardown(MGLStateReplaySession *session);

/* Teardown phase 2 (after command-buffer reset): restore the saved state when
 * the workspace was never activated, clear dirty bits preserving hash-cache
 * invalidation, restore the program/pipeline pair, and propagate a replay
 * error onto the live state when the flush began clean. */
void mglStateReplayFinishTeardown(MGLStateReplaySession *session);

/* The replay error slot (GL_NO_ERROR when clean). */
GLenum mglStateReplayReplayError(const MGLStateReplaySession *session);

/* Mutable access to the replay-error slot for the flush check path: it
 * mirrors live-state errors here during replay, and FinishTeardown
 * propagates a nonzero value onto the live state. */
GLenum *mglStateReplayReplayErrorSlot(MGLStateReplaySession *session);

#ifdef __cplusplus
}
#endif

#endif /* MGL_STATE_REPLAY_H */
