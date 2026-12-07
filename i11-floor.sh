#!/usr/bin/env bash
set -uo pipefail
cd ~/git/posmask-eval
MODEL=/home/files/llms/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
OUT=~/llm-benchmarks/results/i11-probs
# dense fa-on vs dense fa-off vs dense bi vs posmask: logit deltas at TF prompt
for side in dense_nofa dense_nobi_fa; do
  port=46480; [[ $side == dense_nobi_fa ]] && port=46481
  BIENV=env
  [[ $side == dense_nobi_fa ]] && BIENV="env -u GGML_CUDA_BATCH_INVARIANT"
  FA=on; [[ $side == dense_nofa ]] && FA=off
  $BIENV LLAMA_ATTN_POS_MASK_DISABLE=1 build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa $FA -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.$side.log 2>&1 &
  sp=$!
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok && break; sleep 1; done
  python3 $OUT/tf16.py $port $OUT/tf16.$side.json
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  echo "$side done"
done
