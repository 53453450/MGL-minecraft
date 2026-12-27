#!/bin/bash
# Fetch missing external build dependencies (pinned Apple metal-cpp and
# modified SPIRV-Cross by default).  external/glfw is the repository-local
# modified checkout and is never replaced by an upstream clone.  Dev/spec
# repositories (OpenGL-Registry, ezxml) are opt-in.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

clone_if_missing() {
    local name="$1"
    local url="$2"
    local commit="${3:-}"

    if [[ -e "$name" ]]; then
        [[ -d "$name" ]] || {
            printf 'error: %s exists but is not a directory\n' "$name" >&2
            return 1
        }
        printf 'using existing %s\n' "$name"
        return 0
    fi

    git clone --depth 1 "$url" "$name"
    if [[ -n "$commit" ]]; then
        git -C "$name" fetch --depth 1 origin "$commit"
        git -C "$name" checkout --detach "$commit"
    fi
}

# Pinned header-only Apple metal-cpp bindings.
clone_if_missing metal-cpp https://github.com/apple/metal-cpp.git 8cdde68ae36a636c84cbb48ebcbc8f3b60251ea0

# Core SPIR-V dependency (ARB_gl_spirv).
clone_if_missing SPIRV-Cross https://github.com/53453450/SPIRV-Cross.git fa222de165eea928b5e124c2bab1830341db9bc5

# OpenGL-Registry is dev/spec-only (used by scripts/gen_gl_api.py,
# scripts/verify_gl_api.py, and spec-claim scripts). Opt in with
# MGL_CLONE_OPENGL_REGISTRY=1 or run `make fetch-opengl-registry`.
if [[ "${MGL_CLONE_OPENGL_REGISTRY:-0}" == "1" ]]; then
    bash "$SCRIPT_DIR/../scripts/fetch_opengl_registry.sh"
fi

# ezxml is only needed by the legacy C spec_parser tool (modern API generation
# uses Python scripts/gen_gl_api.py). Opt in with MGL_CLONE_EZXML=1.
if [[ "${MGL_CLONE_EZXML:-0}" == "1" ]]; then
    clone_if_missing ezxml https://github.com/lxfontes/ezxml.git dcb17484da2591e42c739598729fe5bdf687cca6
fi

if [[ ! -d glfw ]]; then
    printf 'error: external/glfw is missing; it is a required local modified checkout and is not cloned from upstream\n' >&2
    exit 1
fi
printf 'using local glfw checkout (no remote fetch)\n'
