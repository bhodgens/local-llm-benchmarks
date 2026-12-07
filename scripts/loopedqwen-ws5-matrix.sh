#!/bin/bash
# WS5: cross-pass mixer fix decision run. Full 5-problem LCB spot check, greedy,
# 2048 max tokens, shipped v3.1 adapter (baked into bonsai-looped-f32.gguf), at T=1/2/3.
# Same harness/flags as the proven ws2b T1_control. WS5 only swaps T.
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
PORT=18079
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
KEEP="$RES/ws5-out"
CTX=${CTX:-8192}
mkdir -p "$KEEP"

RUNS=$(cat <<'EOF'
T1 1
T2 2
T3 3
EOF
)

while read -r TAG T; do
  [ -z "$TAG" ] && continue
  echo "=================== RUN $TAG (T=$T)  $(date -u +%H:%M:%S) ===================="
  if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws5-prevcopy-$TAG-$(date +%s)"; fi

  LLAMA_LOOPED_PASSES=$T setsid "$BIN" -m "$MODEL" -ngl 999 -fa on \
      -c $CTX --parallel 1 --temp 0 \
      --jinja --reasoning-format deepseek \
      --host 127.0.0.1 --port $PORT \
      > "$RES/ws5-$TAG-server.log" 2>&1 &
  SRV_PID=$!
  ok=0
  for i in $(seq 1 160); do
    sleep 3
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "RUN $TAG: SERVER FAILED TO START"; tail -25 "$RES/ws5-$TAG-server.log"
    kill "$SRV_PID" 2>/dev/null; continue
  fi
  echo "server up: $(grep -o 'graph: looped graph passes = [0-9]*' "$RES/ws5-$TAG-server.log" | tail -1)"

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
     > "$RES/ws5-$TAG-lcb.log" 2>&1)
  echo "RUN $TAG runner rc=$? -> $(tail -1 "$RES/ws5-$TAG-lcb.log" | tr '\n' ' ')"
  [ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"

  PGID=$(ps -o pgid= -p "$SRV_PID" 2>/dev/null | tr -d ' ')
  if [ -n "$PGID" ]; then kill -TERM -- -"$PGID" 2>/dev/null; fi
  kill "$SRV_PID" 2>/dev/null
  sleep 8
done <<< "$RUNS"
echo "WS5 MATRIX DONE $(date -u)"
