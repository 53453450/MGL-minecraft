#!/usr/bin/env python3
"""Summarize a mc_prism_capture.sh run: steady-state MGL PERF medians,
PERF7 tallies, and main-thread `sample` attribution.

usage: scripts/mc_capture_report.py <out_dir> [steady_snapshots=20]
"""
import collections
import re
import statistics
import sys

out = sys.argv[1]
steady_n = int(sys.argv[2]) if len(sys.argv) > 2 else 20

text = open(f"{out}/perf.log", errors="replace").read()
# PERF lines are emitted without newlines; split on the markers.
chunks = re.split(r"(?=MGL PERF(?:\d)?: )", text)
frames = [c for c in chunks if c.startswith("MGL PERF: ")]
perf7 = [c for c in chunks if c.startswith("MGL PERF7: ")]
blocks = []
for c in chunks:
    if c.startswith("MGL PERF: "):
        blocks.append(c)
    elif re.match(r"MGL PERF\d: ", c) and blocks:
        blocks[-1] += " " + c
steady = blocks[-steady_n:]

METRICS = [
    ("frame_ms", r"frame=([\d.]+)ms"),
    ("bufCow_n", r"bufCow: n=(\d+)"),
    ("bufCow_KB", r"bufCow: n=\d+ bytes=(\d+)"),
    ("snap_KB", r"snap: bytes=(\d+)"),
    ("replay_memcpy_KB", r"replay: memcpy=(\d+)"),
    ("batches", r"batchesReplayed=(\d+)"),
    ("flush", r"flush: total=(\d+)"),
    ("flush_bufR", r"bufR=(\d+)"),
    ("hazard_ranges", r"hazard: active=\d+ ranges=(\d+)"),
    ("smPrep_calls", r"smPrep=\d+/(\d+)"),
    ("elScan_miss", r"elScan=\d+/\d+/(\d+)"),
    ("ops_recorded", r"ops: recorded=(\d+)"),
    ("opStreamBatch", r"opStreamBatch=(\d+)"),
]
print(f"== steady-state: last {len(steady)} of {len(blocks)} PERF snapshots ==")
for name, pat in METRICS:
    vals = []
    for b in steady:
        m = re.search(pat, b)
        if m:
            v = float(m.group(1))
            vals.append(v / 1024.0 if name.endswith("_KB") else v)
    if vals:
        print(f"  {name:18s} median={statistics.median(vals):10.1f} "
              f"mean={statistics.mean(vals):10.1f} min={min(vals):9.1f} max={max(vals):9.1f}")

if perf7:
    rej = collections.Counter()
    cow = collections.Counter()
    cow_n = collections.Counter()
    cow_attr = {}
    for p in perf7[-steady_n:]:
        head = p.split("| cowTop:")[0]
        for k, v in re.findall(r" ([\w:]+)=(\d+)", head.split("frames:", 1)[-1]):
            rej[k] += int(v)
        for m in re.finditer(r"\[buf=(\d+) (\S+) n=(\d+) bytes=(\d+) (size=\S+ tgt=\S+ usage=\S+ sf=\S+ af=\S+ attr=\S+)\]", p):
            key = (m.group(1), m.group(2))
            cow[key] += int(m.group(4))
            cow_n[key] += int(m.group(3))
            cow_attr[key] = m.group(5)
    tot = sum(rej.values()) or 1
    print(f"\n== op-stream reject reasons (last {min(len(perf7), steady_n)} PERF7 windows) ==")
    for k, v in rej.most_common(20):
        print(f"  {v:8d} ({100.0 * v / tot:5.1f}%)  {k}")
    print("\n== CoW top buffers by bytes ==")
    for key, b in cow.most_common(12):
        print(f"  buf={key[0]:>6s} {key[1]:10s} n={cow_n[key]:7d} MB={b / 1048576.0:9.1f}  {cow_attr[key]}")

# ---- sample attribution ----
try:
    lines = open(f"{out}/sample.txt", errors="replace").readlines()
except OSError:
    sys.exit(0)
in_cg = in_main = False
main = []
for line in lines:
    if line.startswith("Call graph:"):
        in_cg = True
        continue
    if not in_cg:
        continue
    if line.startswith("Total number in stack"):
        break
    if re.match(r"^    \d+ Thread_", line):
        if "com.apple.main-thread" in line:
            in_main = True
            main.append(line)
        elif in_main:
            break
        continue
    if in_main:
        main.append(line)
if not main:
    sys.exit(0)
total = int(re.match(r"^\s+(\d+)", main[0]).group(1))
node_re = re.compile(r"^([ +!:|]*?)(\d+)\s+(.+?)\s+\(in\s+([^)]+)\)")
nodes = []
for line in main[1:]:
    m = node_re.match(line)
    if not m:
        continue
    sym = re.sub(r"\s+\+\s+\d+.*$", "", m.group(3)).strip()
    nodes.append((len(m.group(1)), int(m.group(2)), sym, m.group(4)))
n = len(nodes)
parent = [-1] * n
csum = [0] * n
st = []
for i, (d, c, s, mod) in enumerate(nodes):
    while st and nodes[st[-1]][0] >= d:
        st.pop()
    if st:
        parent[i] = st[-1]
        csum[st[-1]] += c
    st.append(i)
top = collections.Counter()
mm = collections.Counter()
mgl_total = 0
for i, (d, c, s, mod) in enumerate(nodes):
    self_c = c - csum[i]
    if self_c <= 0:
        continue
    chain = []
    j = i
    while j != -1:
        if nodes[j][3] == "libmgl.dylib":
            chain.append(nodes[j][2])
        j = parent[j]
    if chain:
        mgl_total += self_c
        top[chain[-1]] += self_c
        if "memmove" in s or "memcpy" in s:
            mm[" <- ".join(chain[:3])] += self_c
print(f"\n== main thread: {total} samples, libmgl {mgl_total} ({100.0 * mgl_total / total:.1f}%) ==")
for k, v in top.most_common(14):
    print(f"  {v:5d} ({100.0 * v / total:5.2f}%)  {k}")
print(f"\n== memmove/memcpy under libmgl: {sum(mm.values())} ({100.0 * sum(mm.values()) / total:.1f}%) ==")
for k, v in mm.most_common(8):
    print(f"  {v:5d} ({100.0 * v / total:5.2f}%)  {k}")
