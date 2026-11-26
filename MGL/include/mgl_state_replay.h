/*
 * SPDX-License-Identifier: LGPL-3.0-only
 *
 * mgl_state_replay.h — explicit owner of the batch-replay GL state workspace.
 *
 * The deferred-draw flush needs a scratch GLMState that mirrors the live
 * state, becomes ctx->active_state while batches replay, and is torn back
 * down to the live state afterwards.  That lifecycle used to be spread across
 * MGLBatchFlushPass fields and the flush/restore encode file.  This session
 * object is the single place that owns the workspace storage, the live-state
 * recovery relationship, replay error slots, and the activate/teardown steps.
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
    /* Replay workspace storage (was MGLBatchFlushPass.saved).  Begun as a
     * full copy of the pre-flush live state, hash tables included. */
    GLMState workspace;
    GLenum saved_error;
    GLenum replay_error;
    /* PrepareTeardown saw live state already active (no replay workspace in
     * play); FinishTeardown copies `workspace` back over live in that case. */
    uint8_t restore_saved;
} MGLStateReplaySession;

/* Copy the current active state into the session workspace and switch
 * ctx->active_state to it.  Returns 0 when ctx/active_state is unusable. */
int mglStateReplayBegin(MGLStateReplaySession *session, GLMContext ctx);

/* The replay workspace GLMState (must be ctx->active_state during replay). */
GLMState *mglStateReplayWorkspace(MGLStateReplaySession *session);

/* Ensure ctx->active_state is the session workspace (same-key skip path). */
void mglStateReplayEnsureActive(MGLStateReplaySession *session);

/* Clear every pending dirty bit on the workspace. */
void mglStateReplayClearDirty(MGLStateReplaySession *session);

/* OR renderer dirty bits onto the workspace. */
void mglStateReplayMarkDirty(MGLStateReplaySession *session, GLuint dirty_bits);

/* Apply one batch state snapshot to the workspace: selective hot-field copy
 * and program/pipeline pointer restore.  The workspace hash tables are the
 * shallow copy Begin made and are deliberately left alone — replay-time
 * inserts may have grown (and rehashed) them, so re-basing them on the live
 * struct would drop those names and resurrect freed storage.  Returns the
 * bytes actually written by the hot copy. */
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

/* Record a nonzero error observed while batches replay.  FinishTeardown
 * propagates it onto the live state when the flush began clean. */
void mglStateReplayNoteError(MGLStateReplaySession *session, GLenum error);

#ifdef __cplusplus
}
#endif

#endif /* MGL_STATE_REPLAY_H */
