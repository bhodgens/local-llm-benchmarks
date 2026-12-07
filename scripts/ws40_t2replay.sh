#!/bin/bash
# WS40 T=2 prefix replay: reproduce gate-T2n20 order through the 2756 row.
set -u
export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=2
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
RES=/home/caimlas/llm-benchmarks/results
$BIN -m /home/caimlas/models/looped-omega0-vendorhead.gguf -ngl 999 -fa off -c 8192 \
  --parallel 1 --temp 0 --jinja --reasoning-format deepseek -lv 5 \
  --host 127.0.0.1 --port 18119 > "$RES/ws40-t2replay-server.log" 2>&1 &
SRV=$!
for i in $(seq 1 140); do
  curl -s -m 3 http://127.0.0.1:18119/health 2>/dev/null | grep -q ok && break
  sleep 3
done
for q in 1873_A 1873_B 1873_D 1883_B 1883_C 1899_A 2727 2756 2777; do
  python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18119 $q cache t2replay 2 MTPON
done
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo T2REPLAY DONE
