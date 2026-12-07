#!/bin/bash
# WS53 remainder of gate2 matrix: T3mtp p3, T1mtp p1-3, T2mtp (was 4/4 ok), plus repeats for determinism.
set -u
RES=/home/caimlas/llm-benchmarks/results
# serialize after driver2 (avoid double-llama launches)
while pgrep -f ws53_driver2.sh >/dev/null; do sleep 60; done
BUILD=/home/caimlas/git/posmask-eval/build
SHIP=/home/caimlas/models/looped-omega0-vendorhead.gguf
CLI="$BUILD/bin/llama-cli"
PROMPTS=("The quick brown fox jumps" "Explain KV cache batching in one paragraph." "def solve(n):" "Q: capital of France?")
run_one() {
  local side="$1" T="$2" pi="$3" tag="$4"
  local D; [[ $side == off ]] && D=(LLAMA_ATTN_POS_MASK_DISABLE=1) || D=(-u LLAMA_ATTN_POS_MASK_DISABLE)
  while pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null; do sleep 45; done
  env "${D[@]}" LLAMA_LOOPED_PASSES="$T" GGML_CUDA_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 \
    "$CLI" -m "$SHIP" -p "${PROMPTS[$pi]}" -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 \
    -fa on --single-turn --no-display-prompt --no-context-shift -v --spec-type draft-mtp \
    > "$RES/ws53-$tag.$side.txt" 2> "$RES/ws53-$tag.$side.log"
  local rc=$?
  grep -o "posmask o[nf]*" "$RES/ws53-$tag.$side.log" | tail -1 > "$RES/ws53-$tag.$side.path"
  echo "$tag side=$side T=$T p$pi rc=$rc path=$(cat "$RES/ws53-$tag.$side.path")"
}
# T3mtp p3 + T1mtp p1,p2,p3 (scripted runs crashed out before these)
run_one off 3 3 ws53x-T3mtp-p3; run_one on 3 3 ws53x-T3mtp-p3
cmp -s "$RES/ws53x-T3mtp-p3.off.txt" "$RES/ws53x-T3mtp-p3.on.txt" && echo "T3mtp-p3 off==on" || echo "T3mtp-p3 DIFFER bytes=$(cmp "$RES/ws53x-T3mtp-p3.off.txt" "$RES/ws53x-T3mtp-p3.on.txt" 2>&1 | grep -o 'byte [0-9]*')"
for pi in 1 2 3; do
  run_one off 1 $pi ws53x-T1mtp-p$pi; run_one on 1 $pi ws53x-T1mtp-p$pi
  cmp -s "$RES/ws53x-T1mtp-p$pi.off.txt" "$RES/ws53x-T1mtp-p$pi.on.txt" && echo "T1mtp-p$pi off==on" || echo "T1mtp-p$pi DIFFER bytes=$(cmp "$RES/ws53x-T1mtp-p$pi.off.txt" "$RES/ws53x-T1mtp-p$pi.on.txt" 2>&1 | grep -o 'byte [0-9]*')"
done
# determinism repeat: one identical fa-on cell run twice on-side
run_one on 2 1 ws53x-det-A; run_one on 2 1 ws53x-det-B
cmp -s "$RES/ws53x-det-A.on.txt" "$RES/ws53x-det-B.on.txt" && echo "det: identical across repeats" || echo "det: DIFFER across repeats"
echo "WS53-MATRIX-REST DONE"
