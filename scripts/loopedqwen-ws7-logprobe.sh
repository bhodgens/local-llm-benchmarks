#!/bin/bash
# WS7 step 0: find a logging configuration that surfaces the LoopCD override proof
# (plan: the 'override: Using metadata override' line + the omega= value in
# build_loopcd_hidden). ws6 server logs contained no llama-core lines at all.
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
CLI=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-cli
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
RES=/home/caimlas/llm-benchmarks/results
PORT=18179

echo "########## A: llama-cli, T=2, override 0.10 ##########"
LLAMA_LOOPED_PASSES=2 "$CLI" -m "$MODEL" -ngl 999 -fa on -c 8192 --temp 0 \
   -n 24 --single-turn --jinja --reasoning-format deepseek \
   --override-kv qwen35_looped.loop.think_omega_t2=float:0.10 \
   -p "Write a Python function that returns the sum of a list." \
   > /tmp/ws7-cli.log 2>&1
echo "cli lines: $(wc -l < /tmp/ws7-cli.log)"
grep -n "omega\|override\|passes\|loopcd" /tmp/ws7-cli.log | head -10

echo "########## B: llama-server -lv 4, T=2, override 0.10 ##########"
LLAMA_LOOPED_PASSES=2 "$BIN" -m "$MODEL" -ngl 999 -fa on -c 8192 --parallel 1 --temp 0 \
   --jinja --reasoning-format deepseek -lv 4 \
   --override-kv qwen35_looped.loop.think_omega_t2=float:0.10 \
   --host 127.0.0.1 --port $PORT > /tmp/ws7-lv4.log 2>&1 &
SP=$!
for i in $(seq 1 40); do sleep 1; curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break; done
curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a Python function that returns the sum of a list."}],"max_tokens":16,"temperature":0}' > /tmp/ws7-lv4-resp.json
sleep 1
kill $SP 2>/dev/null; wait 2>/dev/null
echo "server lines: $(wc -l < /tmp/ws7-lv4.log)"
grep -n "omega\|override: Using\|looped graph passes" /tmp/ws7-lv4.log | head -10
echo "########## C: llama-server default -lv 3, same override ##########"
LLAMA_LOOPED_PASSES=2 "$BIN" -m "$MODEL" -ngl 999 -fa on -c 8192 --parallel 1 --temp 0 \
   --jinja --reasoning-format deepseek \
   --override-kv qwen35_looped.loop.think_omega_t2=float:0.10 \
   --host 127.0.0.1 --port $PORT > /tmp/ws7-lv3.log 2>&1 &
SP=$!
for i in $(seq 1 40); do sleep 1; curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break; done
curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a Python function that returns the sum of a list."}],"max_tokens":16,"temperature":0}' > /tmp/ws7-lv3-resp.json
sleep 1
kill $SP 2>/dev/null; wait 2>/dev/null
echo "server lines: $(wc -l < /tmp/ws7-lv3.log)"
grep -n "omega\|override: Using\|looped graph passes" /tmp/ws7-lv3.log | head -10
echo "DONE"
