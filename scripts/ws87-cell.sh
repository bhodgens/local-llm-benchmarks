#!/usr/bin/env bash
# ws87 dspark zero-shot A/B cell (lane script; idempotent board gate)
set -uo pipefail
LEG=$1; NPRE=$2; NMAX=$3   # leg tag, n_predict, n_max_override (0=native block)
LOG=$HOME/llm-benchmarks/GPU-own.log
RES=$HOME/llm-benchmarks/results/ws87
BOARD=/Users/caimlas-side-none  # mac board handled separately; socrates board line below
# gate: no foreign llama/test-dspark procs, load<12, gh26 lane dead
[ -z "$(pgrep -f 'llama-server|test-dspark' | grep -v "^$$")" ] || { echo "ws87-$LEG: foreign procs, board not clear"; exit 1; }
[ "$(awk "{print int(\$1)}" /proc/loadavg)" -lt 12 ] || { echo "ws87-$LEG: load high"; exit 1; }
if pgrep -f gh26-parallel-lane.sh >/dev/null; then echo "ws87-$LEG: gh26 lane alive, not clear"; exit 1; fi
echo "$(date -u +%FT%TZ) | socrates | GPU0 | looping-ws87 (lane) | dspark $LEG leg | IN" >> "$LOG"
cd ~/git/posmask-eval
CUDA_VISIBLE_DEVICES=0 DSPARK_EVAL_CONTEXT=8192 DSPARK_EVAL_BATCH=2048 \
nice -n 10 ./build/bin/test-dspark-real-eval \
  ~/models/looped-omega0-vendorhead.gguf ~/models/Ternary-Bonsai-27B-dspark-Q4_1.gguf \
  "$NPRE" 999 ~/llm-benchmarks/data/lcb_medium40.jsonl 40 "$NMAX" \
  > "$RES/ws87-dspark-$LEG.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) | socrates | GPU0 | looping-ws87 (lane) | dspark $LEG rc=$rc | OUT" >> "$LOG"
echo "CELL $LEG rc=$rc $(date -Is)" >> "$RES/STATUS"
