#!/bin/bash
# WS40 T=2 provenance probe: does 2756 self-wall cold at T=2 (checkpoints disabled by fix)?
set -u
export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=2
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
RES=/home/caimlas/llm-benchmarks/results
$BIN -m /home/caimlas/models/looped-omega0-vendorhead.gguf -ngl 999 -fa off -c 8192 \
  --parallel 1 --temp 0 --jinja --reasoning-format deepseek -lv 5 \
  --host 127.0.0.1 --port 18117 > "$RES/ws40-t2prov-server.log" 2>&1 &
SRV=$!
for i in $(seq 1 140); do
  curl -s -m 3 http://127.0.0.1:18117/health 2>/dev/null | grep -q ok && break
  sleep 3
done
echo "COLD-2756:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18117 2756 cache t2prov 2 MTPON
echo "THEN-1873D:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18117 1873_D cache t2prov 2 MTPON
echo "POST-2756-nocache:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18117 2756 nocache t2prov 2 MTPON
echo "POST-2727-nocache:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18117 2727 nocache t2prov 2 MTPON
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo T2PROV DONE
