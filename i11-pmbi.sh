#!/usr/bin/env bash
set -uo pipefail
cd ~/git/posmask-eval
MODEL=/home/files/llms/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
OUT=~/llm-benchmarks/results/i11-probs
env GGML_CUDA_BATCH_INVARIANT=1 build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port 46442 --host 127.0.0.1 -v > $OUT/server.pm_bi.log 2>&1 &
spid=$!
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:46442/health | grep -q ok && break; sleep 1; done
python3 $OUT/getctl.py 46442 $OUT/pm_bi.p1.json p1
python3 $OUT/getctl.py 46442 $OUT/pm_bi.long.json long
kill $spid 2>/dev/null; wait $spid 2>/dev/null
echo "pm_bi: $(grep -o 'posmask o[nf]*' $OUT/server.pm_bi.log | tail -1)"
