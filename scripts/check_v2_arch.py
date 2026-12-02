#!/usr/bin/env python3
"""Architecture gates for MGL v2 packet engine.

Absolute gates (must stay at zero violations):
  G-uma    no StorageModeManaged / didModifyRange / synchronizeResource
  G-dep    the six v2 layers only include what the layer matrix allows
  G-err    lowering/ and backend/ never write GL errors
  G-sync   waitUntilCompleted / mglTimelineWait only in whitelisted files
  G-abi    the shared ABI structs keep their static asserts
  G-pure   the lowering test binary links no Metal framework

Ratchet gates (baselined; counts may only go down):
  G-path              only backend/encoder_shadow.cpp may encode draw commands
  G-no-glmstate-backend  backend/lowering/platform must stop touching MGLGlMachineState /
                         active_state (debt ratchets down as files migrate)

Pin gate:
  G-compat the golden images stay byte-identical to their pinned digests

`--update` rewrites the ratchet baselines after paying debt down, `--update-golden`
repins the golden manifest after an intentional reference-image change, and
`--report` prints every offending G-path line.
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "MGL", "src")
TEST_DIR = os.path.join(ROOT, "test_legacy_compat")
BASELINE = os.path.join(ROOT, "scripts", "v2_gate_baseline.txt")
GOLDEN_MANIFEST = os.path.join(ROOT, "scripts", "golden_manifest.txt")
GOLDEN_DIR = os.path.join(ROOT, "MGL_Golden_Images")

V2_LAYERS = ("api", "frontend", "abi", "lowering", "backend", "platform")

# The single file allowed to talk to MTLRenderCommandEncoder draw entry points.
DRAW_OWNER = os.path.join(SRC_DIR, "backend", "encoder_shadow.cpp")
DRAW_PAT = re.compile(
    r"\b(drawPrimitives|drawIndexedPrimitives|drawMeshThreadgroups"
    r"|drawPrimitivesIndirect|drawIndexedPrimitivesIndirect"
    r"|drawMeshThreadgroupsWithIndirectBuffer"
    r"|drawPatches|drawIndexedPatches)\s*[:(]"
)

SYNC_WAIT_WHITELIST = {
    os.path.join(SRC_DIR, "backend", "timeline.cpp"),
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


def collect_g_path():
    """{relative path: [(lineno, text)]} of draw encodes outside the owner."""
    hits = {}
    for path in iter_files(SRC_DIR):
        if os.path.abspath(path) == os.path.abspath(DRAW_OWNER):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            cleaned = strip_comments_and_strings(f.read())
        found = [(lineno, line.strip())
                 for lineno, line in enumerate(cleaned.splitlines(), 1)
                 if DRAW_PAT.search(line)]
        if found:
            hits[os.path.relpath(path, ROOT)] = found
    return hits


GLMSTATE_PAT = re.compile(
    r"\b(MGLGlMachineState|active_state|glm_state\.h|mgl_types_state\.h)\b"
)


def collect_g_no_glmstate_backend():
    """{relative path: [(lineno, text)]} MGLGlMachineState touches outside frontend/api."""
    hits = {}
    for layer in ("backend", "lowering", "platform"):
        for path in iter_files(os.path.join(SRC_DIR, layer)):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                cleaned = strip_comments_and_strings(f.read())
            found = [(lineno, line.strip())
                     for lineno, line in enumerate(cleaned.splitlines(), 1)
                     if GLMSTATE_PAT.search(line)]
            if found:
                hits[os.path.relpath(path, ROOT)] = found
    return hits


def read_gate_baseline():
    base = {}
    if not os.path.isfile(BASELINE):
        return base
    with open(BASELINE, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.split("#", 1)[0].strip()
            if raw:
                rule, path, count = raw.split()
                base[(rule, path)] = int(count)
    return base


def write_gate_baseline(path_hits, glmstate_hits):
    lines = [
        "# Architecture-gate debt. Format: rule path count.",
        "# Counts may only go down; see scripts/check_v2_arch.py.",
        "",
    ]
    for path, found in sorted(path_hits.items()):
        lines.append(f"G-path {path} {len(found)}")
    if path_hits and glmstate_hits:
        lines.append("")
    for path, found in sorted(glmstate_hits.items()):
        lines.append(f"G-no-glmstate-backend {path} {len(found)}")
    with open(BASELINE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def check_g_pure():
    """The lowering test binary must stay free of Metal."""
    violations = []
    makefile = os.path.join(ROOT, "Makefile")
    target_line = "$(build_dir)/test_lowering:"
    with open(makefile, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(target_line)), None)
    if start is None:
        violations.append("G-pure missing Makefile target " + target_line.rstrip(":"))
    else:
        recipe = []
        for line in lines[start + 1:]:
            if line.startswith("\t"):
                recipe.append(line)
            elif not line.strip():
                continue
            else:
                break
        blob = "\n".join(recipe)
        for needle in ("-framework Metal", "Metal.framework", "-lMTL"):
            if needle in blob:
                violations.append("G-pure test_lowering links Metal (%s)" % needle)
    binary = os.path.join(ROOT, "build", "test_lowering")
    if os.path.isfile(binary):
        try:
            linked = subprocess.run(["otool", "-L", binary], capture_output=True,
                                    text=True, check=False).stdout
        except OSError:
            linked = ""
        if "Metal.framework" in linked:
            violations.append("G-pure build/test_lowering links Metal.framework")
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
        return ["G-compat missing scripts/golden_manifest.txt (run --update-golden)"]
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
            violations.append("G-compat golden image removed: " + name)
        elif name not in pinned:
            violations.append("G-compat unpinned golden image: %s (run --update-golden)" % name)
        elif have[name] != pinned[name]:
            violations.append("G-compat golden image modified: " + name)
    return violations


def check_g_no_compute_gs():
    """Geometry Shaders must use Metal Mesh Shaders only — no Compute GS or GS passthrough VS."""
    violations = []
    banned = (
        "MGL_GS_ROUTE_COMPUTE",
        "mglRenderPassEnsureAIRGeometryPassthroughFunctionForProgram",
        "MGL_RENDERER_BACKEND_PASSTHROUGH_GEOMETRY",
        "mglDrawGsEncodePassthrough",
    )
    mgl_root = os.path.join(ROOT, "MGL")
    for base, _, files in os.walk(mgl_root):
        for fn in sorted(files):
            if not fn.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm")):
                continue
            path = os.path.join(base, fn)
            rel = os.path.relpath(path, ROOT)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    for tok in banned:
                        if tok in line:
                            violations.append(
                                f"G-no-compute-gs {rel}:{lineno}: forbidden Compute GS token '{tok}'"
                            )
    return violations


def check_g_no_legacy_batch():
    """Legacy deferred batch / replay / ICB / state-key files must stay deleted."""
    violations = []
    banned_exact = {
        "mgl_draw_state_key.c",
        "mgl_draw_stream_merge.c",
        "mgl_draw_batch_hazard_track.c",
        "mgl_draw_command_shared.h",
    }
    mgl_root = os.path.join(ROOT, "MGL")
    for base, _, files in os.walk(mgl_root):
        for fn in sorted(files):
            if fn.startswith("mgl_batch_") or fn in banned_exact:
                rel = os.path.relpath(os.path.join(base, fn), ROOT)
                violations.append(f"G-no-legacy-batch forbidden legacy file: {rel}")
    return violations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true",
                    help="rewrite the G-path baseline from the current tree")
    ap.add_argument("--update-golden", action="store_true",
                    help="repin the golden image manifest")
    ap.add_argument("--report", action="store_true",
                    help="print every offending G-path line")
    args = ap.parse_args()

    path_hits = collect_g_path()
    glmstate_hits = collect_g_no_glmstate_backend()
    if args.update:
        write_gate_baseline(path_hits, glmstate_hits)
        print("wrote %s: G-path %d file(s)/%d hit(s); G-no-glmstate-backend %d file(s)/%d hit(s)" % (
            os.path.relpath(BASELINE, ROOT),
            len(path_hits), sum(len(v) for v in path_hits.values()),
            len(glmstate_hits), sum(len(v) for v in glmstate_hits.values())))
    if args.update_golden:
        write_golden_manifest()
        print("wrote %s: %d pins" % (
            os.path.relpath(GOLDEN_MANIFEST, ROOT), len(golden_entries())))
    if args.update or args.update_golden:
        return 0
    if args.report:
        for name, found in sorted(path_hits.items()):
            for lineno, text in found:
                print(f"G-path {name}:{lineno}: {text}")
        return 0

    all_errors = []
    for name, fn in (
        ("G-uma", check_g_uma),
        ("G-dep", check_g_dep),
        ("G-err", check_g_err),
        ("G-sync", check_g_sync),
        ("G-abi", check_g_abi),
        ("G-pure", check_g_pure),
        ("G-compat", check_g_compat),
        ("G-no-compute-gs", check_g_no_compute_gs),
        ("G-no-legacy-batch", check_g_no_legacy_batch),
    ):
        errs = fn()
        if errs:
            all_errors.extend(f"[{name}] {e}" for e in errs)

    base = read_gate_baseline()
    ratchet_bad = 0

    def check_ratchet(rule, hits):
        nonlocal ratchet_bad
        paths = set(hits) | {p for r, p in base if r == rule}
        for path in sorted(paths):
            have = len(hits.get(path, ()))
            want = base.get((rule, path), 0)
            if have > want:
                ratchet_bad += 1
                print(f"{rule} {path}: {have} violations, baseline {want}",
                      file=sys.stderr)
                for lineno, text in hits.get(path, ()):
                    print(f"    {path}:{lineno}: {text}", file=sys.stderr)
            elif have < want:
                ratchet_bad += 1
                print(f"{rule} {path}: stale baseline {want}, now {have} (run --update)",
                      file=sys.stderr)

    check_ratchet("G-path", path_hits)
    check_ratchet("G-no-glmstate-backend", glmstate_hits)

    if all_errors or ratchet_bad:
        for err in all_errors:
            print(err, file=sys.stderr)
        return 1
    path_pinned = sum(v for (r, _), v in base.items() if r == "G-path")
    glm_pinned = sum(v for (r, _), v in base.items() if r == "G-no-glmstate-backend")
    print("v2 architecture gates ok: G-uma, G-dep, G-err, G-sync, G-abi, G-pure, "
          "G-compat, G-no-compute-gs, G-no-legacy-batch passed; "
          "G-path %d baselined; G-no-glmstate-backend %d baselined in %d file(s)"
          % (path_pinned, glm_pinned,
             sum(1 for r, _ in base if r == "G-no-glmstate-backend")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
