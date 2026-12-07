#!/bin/bash
# WS9 draft-cost probe: measures host-side MTP draft() phase cost per drafted
# group with the in-tree instrument (LLAMA_MTP_DRAFT_TIMING=1), which prints
# averaged pre/batch/decode/wait ms every 64 draft calls.
# Diagnostic only: the instrument adds host-side timing, so these numbers are
# NOT the timed cells in ws9-perf.csv.
set -u
export CUDA_VISIBLE_DEVICES=0
export LLAMA_MTP_DRAFT_TIMING=1
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-cli
RES=/home/caimlas/llm-benchmarks/results
P="def quicksort(a):"
run() { # tag model passes
  LLAMA_LOOPED_PASSES=$3 "$BIN" -m "/home/caimlas/models/$2" -ngl 999 -fa on \
    -c 8192 --temp 0 -n 320 -st -p "$P" \
    --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1 \
    > "$RES/ws9-draftcost-$1.log" 2>&1
  echo "== $1"
  grep -E "mtp-draft-timing" "$RES/ws9-draftcost-$1.log" | tail -6
  grep -oE "eval time =.*tokens per second" "$RES/ws9-draftcost-$1.log" | tail -1
}
run T1-ourhead       looped-omega0.gguf          1
run T1-vendorhead    looped-plus-vendorhead2.gguf 1
run T3-ourhead       looped-omega0.gguf          3
