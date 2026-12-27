#!/usr/bin/env python3
"""Forbidden-shortcut checks for MGL (docs/ARCHITECTURE.md).

Checks:
  no-root-sources  no implementation TUs (.c/.cpp/.m/.mm) directly in MGL/src/
  G-err            lowering/ and backend/ never write GL errors
  G-sync           waitUntilCompleted / mglTimelineWait only in whitelisted files
  G-compat         golden images stay byte-identical to scripts/golden_manifest.txt

Run with `--update-golden` after an intentional reference-image change.
"""

import argparse
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "MGL", "src")
GOLDEN_MANIFEST = os.path.join(ROOT, "scripts", "golden_manifest.txt")
GOLDEN_DIR = os.path.join(ROOT, "MGL_Golden_Images")

SYNC_WAIT_WHITELIST = {
    os.path.join(SRC_DIR, "backend", "timeline.cpp"),
    os.path.join(SRC_DIR, "backend", "timeline.h"),
    os.path.join(SRC_DIR, "backend", "mgl_render.cpp"),
    os.path.join(SRC_DIR, "backend", "mgl_render_command.cpp"),
    os.path.join(SRC_DIR, "backend", "mgl_render_buffer.cpp"),
    os.path.join(SRC_DIR, "backend", "mgl_render_texture.cpp"),
    os.path.join(SRC_DIR, "backend", "mgl_render_lifecycle.cpp"),
    os.path.join(SRC_DIR, "backend", "mgl_render_readback.cpp"),
    os.path.join(SRC_DIR, "backend", "mgl_renderer_backend.cpp"),
}


def iter_files(base_dir):
    if not os.path.isdir(base_dir):
        return
    for root, _, files in os.walk(base_dir):
        for fn in sorted(files):
            if fn.endswith((".c", ".cpp", ".h", ".hpp", ".mm", ".m")):
                yield os.path.join(root, fn)


def strip_comments_and_strings(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    return text


def check_no_root_sources():
    violations = []
    if not os.path.isdir(SRC_DIR):
        return violations
    for fn in sorted(os.listdir(SRC_DIR)):
        path = os.path.join(SRC_DIR, fn)
        if os.path.isfile(path) and fn.endswith((".c", ".cpp", ".m", ".mm")):
            violations.append(os.path.relpath(path, ROOT))
    return violations


def check_g_err():
    violations = []
    err_pat = re.compile(r"\b(ERROR_RETURN|mglDispatchError|setError)\b")
    for layer in ("lowering", "backend"):
        for path in iter_files(os.path.join(SRC_DIR, layer)):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for lineno, line in enumerate(f, 1):
                    if err_pat.search(line):
                        violations.append(
                            f"{os.path.relpath(path, ROOT)}:{lineno}: {line.strip()}"
                        )
    return violations


def check_g_sync():
    violations = []
    pat = re.compile(r"\b(waitUntilCompleted|mglTimelineWait)\b\s*\(")
    for path in iter_files(SRC_DIR):
        if path in SYNC_WAIT_WHITELIST:
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            cleaned = strip_comments_and_strings(f.read())
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if pat.search(line):
                violations.append(
                    f"{os.path.relpath(path, ROOT)}:{lineno}: {line.strip()}"
                )
    return violations


def golden_entries():
    entries = {}
    if not os.path.isdir(GOLDEN_DIR):
        return entries
    for base, _, files in os.walk(GOLDEN_DIR):
        for fn in sorted(files):
            if fn == ".DS_Store":
                continue
            path = os.path.join(base, fn)
            rel = os.path.relpath(path, GOLDEN_DIR)
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
            entries[rel] = digest.hexdigest()
    return entries


def write_golden_manifest():
    lines = [
        "# Pinned reference images.  Change them only on purpose:",
        "# regenerate with --update-golden and review the diff as a test change.",
        "# Format: sha256  relative path.",
        "",
    ]
    for name, digest in sorted(golden_entries().items()):
        lines.append(f"{digest}  {name}")
    with open(GOLDEN_MANIFEST, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def check_g_compat():
    violations = []
    if not os.path.isfile(GOLDEN_MANIFEST):
        return ["missing scripts/golden_manifest.txt (run --update-golden)"]
    pinned = {}
    with open(GOLDEN_MANIFEST, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.split("#", 1)[0].strip()
            if raw:
                digest, name = raw.split(None, 1)
                pinned[name.strip()] = digest
    have = golden_entries()
    for name in sorted(set(have) | set(pinned)):
        if name not in have:
            violations.append("golden image removed: " + name)
        elif name not in pinned:
            violations.append(f"unpinned golden image: {name} (run --update-golden)")
        elif have[name] != pinned[name]:
            violations.append("golden image modified: " + name)
    return violations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--update-golden",
        action="store_true",
        help="repin the golden image manifest",
    )
    args = ap.parse_args()

    if args.update_golden:
        write_golden_manifest()
        print(
            "wrote %s: %d pins"
            % (os.path.relpath(GOLDEN_MANIFEST, ROOT), len(golden_entries()))
        )
        return 0

    all_errors = []
    for name, fn in (
        ("no-root-sources", check_no_root_sources),
        ("G-err", check_g_err),
        ("G-sync", check_g_sync),
        ("G-compat", check_g_compat),
    ):
        errs = fn()
        if errs:
            all_errors.extend(f"[{name}] {e}" for e in errs)

    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        return 1

    print("shortcut checks ok: no-root-sources, G-err, G-sync, G-compat passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
