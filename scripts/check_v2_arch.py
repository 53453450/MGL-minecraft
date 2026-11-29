#!/usr/bin/env python3
"""Architecture gates for MGL v2 packet engine (G-dep, G-uma, G-sync, G-err, G-abi)."""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "MGL", "src")
TEST_DIR = os.path.join(ROOT, "test_legacy_compat")

V2_LAYERS = ("api", "frontend", "abi", "lowering", "backend", "platform")

SYNC_WAIT_WHITELIST = {
    os.path.join(SRC_DIR, "backend", "timeline.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_render.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_render_command.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_render_buffer.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_render_texture.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_render_lifecycle.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_render_readback.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_renderer_backend.cpp"),
    os.path.join(SRC_DIR, "L1_backend", "mgl_air_loader.cpp"),
}


def iter_files(base_dir):
    if not os.path.isdir(base_dir):
        return
    for root, _, files in os.walk(base_dir):
        for fn in sorted(files):
            if fn.endswith((".c", ".cpp", ".h", ".hpp", ".mm", ".m")):
                yield os.path.join(root, fn)


def check_g_uma():
    violations = []
    pat = re.compile(r"\b(StorageModeManaged|didModifyRange|synchronizeResource)\b")
    for base in (os.path.join(ROOT, "MGL"), TEST_DIR):
        for path in iter_files(base):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for lineno, line in enumerate(f, 1):
                    if pat.search(line):
                        violations.append(f"{os.path.relpath(path, ROOT)}:{lineno}: {line.strip()}")
    return violations


def check_g_dep():
    violations = []
    inc_re = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]')
    for layer in V2_LAYERS:
        layer_dir = os.path.join(SRC_DIR, layer)
        for path in iter_files(layer_dir):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for lineno, line in enumerate(f, 1):
                    m = inc_re.match(line)
                    if not m:
                        continue
                    inc = m.group(1)
                    if layer == "abi":
                        if not (inc.startswith("mgl_") or inc in ("stdint.h", "stddef.h", "stdbool.h")):
                            violations.append(f"G-dep(abi) {os.path.relpath(path, ROOT)}:{lineno}: {inc}")
                    elif layer == "frontend":
                        if any(bad in inc for bad in ("backend/", "lowering/", "Metal/", "mgl_metal", "mgl_backend")):
                            violations.append(f"G-dep(frontend) {os.path.relpath(path, ROOT)}:{lineno}: {inc}")
                    elif layer == "lowering":
                        if any(bad in inc for bad in ("frontend/", "backend/", "Metal/", "mgl_metal", "glm_context")):
                            violations.append(f"G-dep(lowering) {os.path.relpath(path, ROOT)}:{lineno}: {inc}")
    return violations


def check_g_err():
    violations = []
    err_pat = re.compile(r"\b(ERROR_RETURN|mglDispatchError|setError)\b")
    for layer in ("lowering", "backend"):
        for path in iter_files(os.path.join(SRC_DIR, layer)):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for lineno, line in enumerate(f, 1):
                    if err_pat.search(line):
                        violations.append(f"G-err({layer}) {os.path.relpath(path, ROOT)}:{lineno}: {line.strip()}")
    return violations


def strip_comments_and_strings(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    return text


def check_g_sync():
    violations = []
    pat = re.compile(r"\b(waitUntilCompleted|mglTimelineWait)\b\s*\(")
    whitelist = SYNC_WAIT_WHITELIST | {
        os.path.join(SRC_DIR, "backend", "timeline.h"),
    }
    for path in iter_files(SRC_DIR):
        if path in whitelist:
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            cleaned = strip_comments_and_strings(f.read())
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if pat.search(line):
                violations.append(f"G-sync {os.path.relpath(path, ROOT)}:{lineno}: {line.strip()}")
    return violations


def check_g_abi():
    violations = []
    required = {
        "mgl_handles.h": ["sizeof(MGLStateVector) == 40"],
        "mgl_packet.h": ["sizeof(MGLPacket) == 64"],
        "mgl_air_mesh_gs_abi.h": ["sizeof(MGLMeshVertexAttribPull) == 32"],
    }
    abi_dir = os.path.join(SRC_DIR, "abi")
    for fname, checks in required.items():
        fpath = os.path.join(abi_dir, fname)
        if not os.path.isfile(fpath):
            violations.append(f"G-abi missing {fname}")
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()
        for chk in checks:
            if chk not in content:
                violations.append(f"G-abi {fname} missing static assert: {chk}")
    return violations


def main():
    all_errors = []
    for name, fn in (
        ("G-uma", check_g_uma),
        ("G-dep", check_g_dep),
        ("G-err", check_g_err),
        ("G-sync", check_g_sync),
        ("G-abi", check_g_abi),
    ):
        errs = fn()
        if errs:
            all_errors.extend(f"[{name}] {e}" for e in errs)
    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        return 1
    print("v2 architecture gates ok: G-uma, G-dep, G-err, G-sync, G-abi passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
