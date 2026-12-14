#!/usr/bin/env bash
# ws87 board-gated leg runner: polls for GPU0 clear, then runs cap3, native4,
# (tg128 if budget). 3h GPU self-budget from first launch. Writes markers for
# the Mac-side board lines; never touches foreign procs.
set -uo pipefail
RES=$HOME/llm-benchmarks/results/ws87
SLOG="$RES/watcher.log"
BUDGET_END=0
mkdir -p "$RES"
echo "watcher started $(date -u +%FT%TZ)" >> "$SLOG"
gate_clear() {
  pgrep -x llama-server >/dev/null && return 1
  pgrep -f "^./build/bin/test-dspark" >/dev/null && return 1
  pgrep -f "bin/test-dspark-real-eval " >/dev/null | grep -vq "^$$" && return 1
  pgrep -f gh26-parallel-lane.sh >/dev/null && return 1
  [ "$(awk "{print int(\$1)}" /proc/loadavg)" -lt 12 ] || return 1
  return 0
}
run_leg() { # tag n_predict n_max
  local tag=$1 np=$2 nm=$3
  local gate_ts; gate_ts=$(date -u +%FT%TZ)
  echo "$(date -u +%FT%TZ) | socrates | GPU0 | looping-ws87 (lane) | dspark $tag leg | IN" >> "$RES/board-lines.txt"
  echo "LEG-START $tag $gate_ts" >> "$SLOG"
  cd ~/git/posmask-eval
  CUDA_VISIBLE_DEVICES=0 DSPARK_EVAL_CONTEXT=8192 DSPARK_EVAL_BATCH=2048 DSPARK_PARITY_CONTINUE=1 \
  nice -n 10 ./build/bin/test-dspark-real-eval \
    ~/models/looped-omega0-vendorhead.gguf ~/models/Ternary-Bonsai-27B-dspark-Q4_1.gguf \
    "$np" 999 ~/llm-benchmarks/data/lcb_medium40.jsonl 40 "$nm" \
    > "$RES/ws87-dspark-$tag.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) | socrates | GPU0 | looping-ws87 (lane) | dspark $tag rc=$rc | OUT" >> "$RES/board-lines.txt"
  echo "LEG-DONE $tag rc=$rc $(date -u +%FT%TZ)" >> "$SLOG"
  [ "$BUDGET_END" -eq 0 ] && BUDGET_END=$(( $(date +%s) + 3*3600 ))
}
while :; do
  gate_clear && break
  sleep 60
done
run_leg cap3-tg256 256 3
gate_clear || { echo "WATCHER ABORT: board dirty after leg, not forcing" >> "$SLOG"; exit 2; }
run_leg native4-tg256 256 4
if [ "$(date +%s)" -lt "$BUDGET_END" ] && gate_clear; then
  run_leg cap3-tg128 128 3
fi
echo "ALL_LEGS_DONE $(date -u +%FT%TZ)" >> "$SLOG"
