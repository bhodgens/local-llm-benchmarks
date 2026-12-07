#!/bin/bash
# WS2b: LoopCD (omega) ablation on the LCB 5-problem Codeforces spot check.
# Same prompts / harness / greedy decode as the WS quality run (lcb_spotcheck_looped_v3.sh).
# Only the omega GGUF KV changes, via --override-kv (proven equivalent to the in-graph
# LLAMA_LOOPED_THINKING=0 short-circuit in step 0; see ws2b-omega-check.sh).
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
PORT=18077
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
KEEP="$RES/ws2b-out"
CTX=${CTX:-8192}
mkdir -p "$KEEP"

# tag  T  override-args
RUNS=$(cat <<'EOF'
T2_om000 2 --override-kv qwen35_looped.loop.think_omega_t2=float:0.0
T2_om015 2 --override-kv qwen35_looped.loop.think_omega_t2=float:0.15
T2_om025 2
T3_om000 3 --override-kv qwen35_looped.loop.think_omega_t3=float:0.0
T3_om015 3
EOF
)

while read -r TAG T OVR; do
  [ -z "$TAG" ] && continue
  echo "=================== RUN $TAG (T=$T) $OVR  $(date -u +%H:%M:%S) ==================="
  if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws2b-prevcopy-$TAG-$(date +%s)"; fi

  # shellcheck disable=SC2086
  LLAMA_LOOPED_PASSES=$T setsid "$BIN" -m "$MODEL" -ngl 999 -fa on \
      -c $CTX --parallel 1 --temp 0 \
      --jinja --reasoning-format deepseek $OVR \
      --host 127.0.0.1 --port $PORT \
      > "$RES/ws2b-$TAG-server.log" 2>&1 &
  SRV_PID=$!
  ok=0
  for i in $(seq 1 120); do
    sleep 3
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 $SRV_PID 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "RUN $TAG: SERVER FAILED TO START"; tail -20 "$RES/ws2b-$TAG-server.log"
    kill $SRV_PID 2>/dev/null; continue
  fi
  echo "server up: n_ctx=$(grep -o 'n_ctx_slot = [0-9]*' "$RES/ws2b-$TAG-server.log" | tail -1)"

  export OPENAI_KEY=none
  export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
  export HF_ALLOW_CODE_EVAL=1
  (cd "$LCB_DIR" && "$BENCH_PY" -m lcb_runner.runner.main \
     --model "local/bonsai25-ptq1-v100" \
     --scenario codegeneration \
     --release_version release_latest --n 1 \
     --temperature 0.0 --max_tokens 2048 \
     --num_problems 5 --openai_timeout 900 \
     --evaluate \
     > "$RES/ws2b-$TAG-lcb.log" 2>&1)
  echo "RUN $TAG runner rc=$? -> $(tail -2 "$RES/ws2b-$TAG-lcb.log" | tr '\n' ' ')"
  [ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"

  PGID=$(ps -o pgid= -p $SRV_PID 2>/dev/null | tr -d ' ')
  if [ -n "$PGID" ]; then kill -TERM -- -"$PGID" 2>/dev/null; fi
  kill $SRV_PID 2>/dev/null
  sleep 8
done <<< "$RUNS"
echo "WS2B MATRIX DONE $(date -u)"
