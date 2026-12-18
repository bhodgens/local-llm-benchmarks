#!/bin/bash
# WS53 gate4: LLAMA_MTP_CHAIN=1 cells (exercises qwen35.cpp pm_chain n_pos>=3 views).
set -u
RES=/home/caimlas/llm-benchmarks/results
BUILD=/home/caimlas/git/posmask-eval/build
SHIP=/home/caimlas/models/looped-omega0-vendorhead.gguf
CLI="$BUILD/bin/llama-cli"
PROMPTS=("The quick brown fox jumps" "def solve(n):" "Q: capital of France?")
run_one() {
  local side="$1" T="$2" pi="$3" tag="$4"
  local D; [[ $side == off ]] && D=(LLAMA_ATTN_POS_MASK_DISABLE=1) || D=(-u LLAMA_ATTN_POS_MASK_DISABLE)
  while pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null; do sleep 45; done
  env "${D[@]}" LLAMA_LOOPED_PASSES="$T" LLAMA_MTP_CHAIN=1 GGML_CUDA_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 \
    "$CLI" -m "$SHIP" -p "${PROMPTS[$pi]}" -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 \
    -fa on --single-turn --no-display-prompt --no-context-shift -v --spec-type draft-mtp \
    > "$RES/ws53-$tag.$side.txt" 2> "$RES/ws53-$tag.$side.log"
  local rc=$?
  grep -o "posmask o[nf]*" "$RES/ws53-$tag.$side.log" | tail -1 > "$RES/ws53-$tag.$side.path"
  echo "$tag side=$side T=$T p$pi rc=$rc path=$(cat "$RES/ws53-$tag.$side.path")"
}
for pi in 0 1 2; do
  run_one off 3 $pi ch-T3-p$pi
  run_one on  3 $pi ch-T3-p$pi
  if cmp -s "$RES/ws53-ch-T3-p$pi.off.txt" "$RES/ws53-ch-T3-p$pi.on.txt"; then
    echo "chain-T3-p$pi off==on"
  else
    echo "chain-T3-p$pi DIFFER $(cmp "$RES/ws53-ch-T3-p$pi.off.txt" "$RES/ws53-ch-T3-p$pi.on.txt" 2>&1 | grep -o 'byte [0-9]*')"
  fi
done
echo "WS53-CHAIN DONE"
