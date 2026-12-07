#!/bin/bash
# LCB quality spot check v3: per-T output preservation. Reruns the 15-run matrix,
# copies each T's results to a per-T dir so nothing is overwritten.
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
PORT=18077
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
LOGS=/home/caimlas/llm-benchmarks/results/looped-cuda-quality-logs
OUT_ROOT="$LCB_DIR/output"
SRC_DIR="$OUT_ROOT/Bonsai-2.5-27B PTQ1_0 (V100)"
KEEP_ROOT="$LOGS/per-T-output"
mkdir -p "$LOGS" "$KEEP_ROOT"

for T in 1 2 3; do
  rm -rf "$SRC_DIR"

  LLAMA_LOOPED_PASSES=$T setsid "$BIN" -m "$MODEL" -ngl 999 \
    --host 127.0.0.1 --port $PORT -c 16384 --temp 0 \
    --jinja --reasoning-format deepseek \
    > "$LOGS/server3_T$T.log" 2>&1 &
  SRV_PID=$!

  ok=0
  for i in $(seq 1 120); do
    sleep 3
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 $SRV_PID 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "T=$T: SERVER FAILED TO START"
    tail -20 "$LOGS/server3_T$T.log"
    kill $SRV_PID 2>/dev/null
    continue
  fi

  export OPENAI_KEY=none
  export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
  export HF_ALLOW_CODE_EVAL=1
  unset LCB_DISABLE_THINKING
  (cd "$LCB_DIR" && "$BENCH_PY" -m lcb_runner.runner.main \
    --model "local/bonsai25-ptq1-v100" \
    --scenario codegeneration \
    --release_version release_latest --n 1 \
    --temperature 0.0 --max_tokens 2048 \
    --num_problems 5 --openai_timeout 900 \
    --evaluate \
    > "$LOGS/lcb3_T$T.log" 2>&1)
  echo "T=$T runner rc=$? pass@1=$(tail -1 "$LOGS/lcb3_T$T.log")"

  cp -r "$SRC_DIR" "$KEEP_ROOT/T$T"
  PGID=$(ps -o pgid= -p $SRV_PID 2>/dev/null | tr -d " ")
  if [ -n "$PGID" ]; then kill -TERM -- -$PGID 2>/dev/null; fi
  kill $SRV_PID 2>/dev/null
  sleep 8
done
echo "MATRIX V3 DONE"
