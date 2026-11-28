#!/bin/zsh
# Real-Minecraft capture via Prism Launcher CLI.
#   scripts/mc_prism_capture.sh <out_dir> [instance] [world] [warm_s] [sample_s]
# Copies build/lib{mgl,glfw}.dylib into Prism's mgl dir, launches the
# instance straight into the world, waits for the join line, warms up,
# samples the java process with `sample`, copies the MGL stderr log
# (written by scripts/mgl_stderr_tee.sh), then terminates the game.
set -u
OUT=${1:?out dir}
INST=${2:-"1.21.11(2)"}
WORLD=${3:-"新的世界"}
WARM=${4:-15}
SAMPLE=${5:-10}
REPO=${0:A:h:h}
PRISM_DIR="$HOME/Library/Application Support/PrismLauncher"
PRISM_BIN="/Applications/Prism Launcher.app/Contents/MacOS/prismlauncher"
MGL_LOG="$HOME/mgl_iris_perf/mgl_stderr.log"
mkdir -p "$OUT"

find_mc_pid() {
  pgrep -f "org\.prismlauncher\.EntryPoint" | head -1
}

if [[ -n "$(find_mc_pid)" ]]; then
  echo "minecraft already running; aborting" >&2; exit 2
fi
cp "$REPO/build/libmgl.dylib" "$REPO/build/libglfw.dylib" "$PRISM_DIR/mgl/" || exit 3

GAME_LOG=""
for d in "$PRISM_DIR/instances/$INST/minecraft" "$PRISM_DIR/instances/$INST/.minecraft"; do
  [[ -d "$d" ]] && GAME_LOG="$d/logs/latest.log"
done
[[ -n "$GAME_LOG" ]] && : > "$GAME_LOG" 2>/dev/null

"$PRISM_BIN" -l "$INST" -w "$WORLD" > "$OUT/prism_cli.out" 2>&1 &

pid=""
for i in {1..120}; do
  pid=$(find_mc_pid)
  [[ -n "$pid" ]] && break
  sleep 1
done
[[ -n "$pid" ]] || { echo "java did not start" >&2; exit 4; }
echo "java pid=$pid"

joined=0
for i in {1..240}; do
  if [[ -n "$GAME_LOG" ]] && grep -qE "加入了游戏|joined the game" "$GAME_LOG" 2>/dev/null; then
    joined=1; break
  fi
  kill -0 "$pid" 2>/dev/null || { echo "java exited early" >&2; exit 5; }
  sleep 1
done
echo "joined=$joined after ${i}s; warming ${WARM}s"
sleep "$WARM"
sample "$pid" "$SAMPLE" -file "$OUT/sample.txt" >/dev/null 2>&1
sleep 2
cp "$MGL_LOG" "$OUT/perf.log"
kill -TERM "$pid" 2>/dev/null
for i in {1..30}; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
kill -0 "$pid" 2>/dev/null && kill -KILL "$pid"
echo "done: $OUT"
