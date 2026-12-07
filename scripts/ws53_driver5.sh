#!/bin/bash
set -u
RES=/home/caimlas/llm-benchmarks/results
BUILD=/home/caimlas/git/posmask-eval/build
STOCK=/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf
CLI="$BUILD/bin/llama-cli"
while pgrep -f "ws53-floor-driver.s[h]" >/dev/null || pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null; do sleep 45; done
for side in off on; do
  [[ $side == off ]] && D=(LLAMA_ATTN_POS_MASK_DISABLE=1) || D=(-u LLAMA_ATTN_POS_MASK_DISABLE)
  env "${D[@]}" GGML_CUDA_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 \
    "$CLI" -m "$STOCK" -p "Q: capital of France?" -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 \
    -fa on --single-turn --no-display-prompt --no-context-shift -v \
    > "$RES/ws53-stockfix2.$side.txt" 2> "$RES/ws53-stockfix2.$side.log"
  echo "stock-plain p3 $side rc=$? path=$(grep -o 'posmask o[nf]*' "$RES/ws53-stockfix2.$side.log" | tail -1)"
done
cmp -s "$RES/ws53-stockfix2.off.txt" "$RES/ws53-stockfix2.on.txt" && echo "stock-p3 off==on" || echo "stock-p3 DIFFER $(cmp "$RES/ws53-stockfix2.off.txt" "$RES/ws53-stockfix2.on.txt" 2>&1 | grep -o 'byte [0-9]*')"
echo WS53-STOCKFIX2 DONE
