#!/bin/bash
# WS2b raw-capture: one exact LCB prompt (1873_A, generic template) per (T, omega),
# greedy, max_tokens 2048 -- records finish_reason, token usage, and a tail of the
# thinking stream so the failure mode is visible. Separate from the graded matrix.
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
PORT=18078
RES=/home/caimlas/llm-benchmarks/results

CFG="T1_base 1 -
T2_om000 2 qwen35_looped.loop.think_omega_t2=float:0.0
T2_om015 2 qwen35_looped.loop.think_omega_t2=float:0.15
T2_om025 2 -
T3_om000 3 qwen35_looped.loop.think_omega_t3=float:0.0
T3_om015 3 -"

while read -r TAG T KV; do
  [ -z "$TAG" ] && continue
  OVR=""
  if [ "$KV" != "-" ]; then OVR="--override-kv $KV"; fi
  echo "=== $TAG (T=$T) $OVR ==="
  # shellcheck disable=SC2086
  LLAMA_LOOPED_PASSES=$T setsid "$BIN" -m "$MODEL" -ngl 999 -fa on -c 8192 --parallel 1 \
     --temp 0 --jinja --reasoning-format deepseek $OVR \
     --host 127.0.0.1 --port $PORT > "$RES/ws2b-raw-$TAG-server.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 60); do sleep 2; curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break; done
  ( cd /home/caimlas/git/LiveCodeBench && ~/bench-venv/bin/python \
      "$HOME/llm-benchmarks/scripts/loopedqwen-ws2b-raw-probe.py" "$TAG" "$PORT" ) \
     > "$RES/ws2b-raw-$TAG.json" 2> "$RES/ws2b-raw-$TAG.err"
  echo "  -> $(head -c 300 "$RES/ws2b-raw-$TAG.json")"
  PGID=$(ps -o pgid= -p $SRV 2>/dev/null | tr -d ' ')
  [ -n "$PGID" ] && kill -TERM -- -"$PGID" 2>/dev/null
  sleep 6
done <<< "$CFG"
echo "RAW PROBE DONE"
