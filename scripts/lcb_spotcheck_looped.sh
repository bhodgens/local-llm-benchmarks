#!/bin/bash
# LCB quality spot check: Bonsai looped GGUF at T=1/2/3 on V100, 5 problems, greedy.
# Runs llama-server for each T, calls the house lcb_runner (OpenAI backend) on
# the same first-5 release_latest problems, evaluates, writes per-problem table.
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
PORT=18077
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
LOGS=/home/caimlas/llm-benchmarks/results/looped-cuda-quality-logs
OUT_ROOT=/home/caimlas/git/LiveCodeBench/output
ENTRY_BASE="Bonsai2.5-Looped-f32 (V100)"
mkdir -p "$LOGS"

for T in 1 2 3; do
  ENTRY_NAME="$ENTRY_BASE T=$T"
  OUT_DIR="$OUT_ROOT/$ENTRY_NAME"
  rm -rf "$OUT_DIR"

  # server up
  LLAMA_LOOPED_PASSES=$T nohup "$BIN" -m "$MODEL" -ngl 999 \
    --host 127.0.0.1 --port $PORT -c 16384 --temp 0 \
    > "$LOGS/server_T$T.log" 2>&1 &
  SRV_PID=$!

  ok=0
  for i in $(seq 1 120); do
    sleep 3
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 $SRV_PID 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "T=$T: SERVER FAILED TO START"
    tail -20 "$LOGS/server_T$T.log"
    kill $SRV_PID 2>/dev/null
    continue
  fi
  grep -E "looped graph passes" "$LOGS/server_T$T.log"

  # generation + eval via house runner
  export OPENAI_KEY=none
  export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
  export HF_ALLOW_CODE_EVAL=1
  export LCB_DISABLE_THINKING=0
  (cd "$LCB_DIR" && "$BENCH_PY" -m lcb_runner.runner.main \
    --model "local/bonsai25-ptq1-v100" \
    --scenario codegeneration \
    --release_version release_latest --n 1 \
    --temperature 0.0 --max_tokens 2048 \
    --num_problems 5 --openai_timeout 900 \
    --evaluate \
    > "$LOGS/lcb_T$T.log" 2>&1)
  echo "T=$T runner rc=$?"
  grep -E "pass@1|Loaded" "$LOGS/lcb_T$T.log" | tail -5

  # stop server (also children)
  pkill -f "port $PORT" 2>/dev/null
  kill $SRV_PID 2>/dev/null
  sleep 5
done
echo "MATRIX DONE"
