#!/usr/bin/env bash
set -uo pipefail
cd ~/git/posmask-eval
MODEL=/home/files/llms/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
OUT=~/llm-benchmarks/results/i11-probs
for side in off on; do
  port=46460; [[ $side == on ]] && port=46461
  if [[ $side == off ]]; then
    env GGML_CUDA_BATCH_INVARIANT=1 LLAMA_ATTN_POS_MASK_DISABLE=1 build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.tf.$side.log 2>&1 &
  else
    env -u LLAMA_ATTN_POS_MASK_DISABLE GGML_CUDA_BATCH_INVARIANT=1 build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.tf.$side.log 2>&1 &
  fi
  sp=$!
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok && break; sleep 1; done
  echo "$side: $(grep -o 'posmask o[nf]*' $OUT/server.tf.$side.log | tail -1)"
  python3 $OUT/tf_next.py $port $OUT/tf.$side.json
  python3 $OUT/lenprobe.py $port $OUT/bisect.$side
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
done
