#!/usr/bin/env bash
# issue #11 A/A controls: dense BI vs dense non-BI vs posmask BI
set -uo pipefail
cd ~/git/posmask-eval
MODEL=/home/files/llms/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
OUT=~/llm-benchmarks/results/i11-probs
export POSMASK_NO_BI=1

run_server() { # $1 = port, $2 = extra env prefix cmd
  local port=$1; shift
  "$@" build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.ctl.$port.log 2>&1 &
  echo $!
}

for MODE in dense_bi dense_nobi pm_bi; do
  case $MODE in
    dense_bi)  port=46440; envbin=(env GGML_CUDA_BATCH_INVARIANT=1 LLAMA_ATTN_POS_MASK_DISABLE=1) ;;
    dense_nobi) port=46441; envbin=(env -u GGML_CUDA_BATCH_INVARIANT LLAMA_ATTN_POS_MASK_DISABLE=1) ;;
    pm_bi)     port=46442; envbin=(env GGML_CUDA_BATCH_INVARIANT=1 -u LLAMA_ATTN_POS_MASK_DISABLE) ;;
  esac
  "${envbin[@]}" build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.$MODE.log 2>&1 &
  spid=$!
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok && break; sleep 1; done
  curl -s -m 2 http://127.0.0.1:$port/health | grep -q ok || { echo "$MODE boot fail"; tail -3 $OUT/server.$MODE.log; kill $spid; continue; }
  python3 $OUT/getctl.py $port $OUT/$MODE.p1.json p1
  python3 $OUT/getctl.py $port $OUT/$MODE.long.json long
  kill $spid 2>/dev/null; wait $spid 2>/dev/null
  echo "$MODE: $(grep -o 'posmask o[nf]*' $OUT/server.$MODE.log | tail -1)"
done
