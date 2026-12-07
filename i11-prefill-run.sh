#!/usr/bin/env bash
# issue #11: long-prompt prefill probe dense vs posmask
set -uo pipefail
cd ~/git/posmask-eval
MODEL=/home/files/llms/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
OUT=~/llm-benchmarks/results/i11-probs
export GGML_CUDA_BATCH_INVARIANT=1
for side in off on; do
  port=46420; [[ $side == on ]] && port=46421
  if [[ $side == off ]]; then
    env LLAMA_ATTN_POS_MASK_DISABLE=1 build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.pf.$side.log 2>&1 &
  else
    env -u LLAMA_ATTN_POS_MASK_DISABLE build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.pf.$side.log 2>&1 &
  fi
  spid=$!
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok && break; sleep 1; done
  python3 ~/llm-benchmarks/i11-prefill-probe.py $port $OUT/prefill.$side.json
  kill $spid 2>/dev/null; wait $spid 2>/dev/null
  echo "prefill $side: $(grep -o 'posmask o[nf]*' $OUT/server.pf.$side.log | tail -1)"
done
