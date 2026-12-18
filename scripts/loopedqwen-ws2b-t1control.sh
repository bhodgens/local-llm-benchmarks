#!/bin/bash
# WS2b control: T=1 under the exact WS2b server flags (-c 8192 -fa on --parallel 1),
# to prove the flag changes did not themselves break decoding. Expect ~2/5 like the
# earlier quality run (T=1 is byte-identical to stock by design).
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
TAG=T1_control

if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws2b-prevcopy-$TAG-$(date +%s)"; fi
LLAMA_LOOPED_PASSES=1 setsid "$BIN" -m "$MODEL" -ngl 999 -fa on \
    -c 8192 --parallel 1 --temp 0 --jinja --reasoning-format deepseek \
    --host 127.0.0.1 --port $PORT > "$RES/ws2b-$TAG-server.log" 2>&1 &
SRV_PID=$!
for i in $(seq 1 120); do
  sleep 3; curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break
done
export OPENAI_KEY=none
export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
export HF_ALLOW_CODE_EVAL=1
(cd "$LCB_DIR" && "$BENCH_PY" -m lcb_runner.runner.main \
   --model "local/bonsai25-ptq1-v100" --scenario codegeneration \
   --release_version release_latest --n 1 --temperature 0.0 --max_tokens 2048 \
   --num_problems 5 --openai_timeout 900 --evaluate \
   > "$RES/ws2b-$TAG-lcb.log" 2>&1)
echo "T1 control rc=$? -> $(tail -2 "$RES/ws2b-$TAG-lcb.log" | tr '\n' ' ')"
[ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"
PGID=$(ps -o pgid= -p $SRV_PID 2>/dev/null | tr -d ' ')
[ -n "$PGID" ] && kill -TERM -- -"$PGID" 2>/dev/null
echo "T1 CONTROL DONE $(date -u)"
