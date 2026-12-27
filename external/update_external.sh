#!/bin/bash
# Update an independently cloned Apple metal-cpp checkout.  GLFW is the
# repository-local modified checkout and must not be pulled from, or compared
# with, upstream.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -d metal-cpp ]]; then
    bash ./clone_external.sh
elif [[ -e metal-cpp/.git ]]; then
    git -C metal-cpp pull --ff-only
else
    printf 'external/metal-cpp has no .git directory; skipping pull\n'
fi

if [[ ! -d glfw ]]; then
    printf 'error: external/glfw is missing; the local modified checkout is required\n' >&2
    exit 1
fi
printf 'leaving local glfw checkout unchanged (no remote pull)\n'
