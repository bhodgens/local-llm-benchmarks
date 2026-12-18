#!/bin/bash
# WS40 T=2 provenance: cold single-request walls vs in-session, fresh server, fix6 binary.
set -u
export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=2
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
RES=/home/caimlas/llm-benchmarks/results
$BIN -m /home/caimlas/models/looped-omega0-vendorhead.gguf -ngl 999 -fa off -c 8192 \
  --parallel 1 --temp 0 --jinja --reasoning-format deepseek -lv 5 \
  --host 127.0.0.1 --port 18118 > "$RES/ws40-t2cold-server.log" 2>&1 &
SRV=$!
for i in $(seq 1 140); do
  curl -s -m 3 http://127.0.0.1:18118/health 2>/dev/null | grep -q ok && break
  sleep 3
done
echo "COLD-2816:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18118 2816 cache t2cold 2 MTPON
echo "COLD-2777:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18118 2777 cache t2cold 2 MTPON
echo "COLD-2727:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18118 2727 cache t2cold 2 MTPON
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
sleep 5
$BIN -m /home/caimlas/models/looped-omega0-vendorhead.gguf -ngl 999 -fa off -c 8192 \
  --parallel 1 --temp 0 --jinja --reasoning-format deepseek -lv 5 \
  --host 127.0.0.1 --port 18118 > "$RES/ws40-t2chain-server.log" 2>&1 &
SRV=$!
for i in $(seq 1 140); do
  curl -s -m 3 http://127.0.0.1:18118/health 2>/dev/null | grep -q ok && break
  sleep 3
done
echo "CHAIN-2727:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18118 2727 cache t2chain 2 MTPON
echo "CHAIN-2756:"; python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py 18118 2756 cache t2chain 2 MTPON
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo T2COLD DONE
