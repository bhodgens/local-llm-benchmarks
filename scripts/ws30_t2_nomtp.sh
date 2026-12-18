#!/bin/bash
# WS30 JOB1: CUDA T=2, exact ws25 harness minus the MTP flags (Metal-style test).
# Everything else identical to ws25_matrix.sh (vendorhead model, 20 qids, greedy,
# 4096 cap, ctx 8192, --jinja --reasoning-format deepseek).
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
PORT=18081
PROXY_PORT=18082
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SCRIPTS=/home/caimlas/llm-benchmarks/scripts
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
TAG="T2-nomtp"
KEEP="$RES/ws30-out"
CTX=8192
NTOK=4096
mkdir -p "$KEEP"
if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws30-prevcopy-$(date +%s)"; fi
: > "$RES/ws30-$TAG-proxy.jsonl"
LLAMA_LOOPED_PASSES=2 "$BIN" -m "$MODEL" -ngl 999 -fa on \
    -c $CTX --parallel 1 --temp 0 -lv 4 \
    --jinja --reasoning-format deepseek \
    --host 127.0.0.1 --port $PORT \
    > "$RES/ws30-$TAG-server.log" 2>&1 &
SRV_PID=$!
WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG="$RES/ws30-$TAG-proxy.jsonl" \
    WS6_PROXY_PORT=$PROXY_PORT "$BENCH_PY" "$SCRIPTS/loopedqwen-ws6-proxy.py" \
    > "$RES/ws30-$TAG-proxy.log" 2>&1 &
PROXY_PID=$!
ok=0
for i in $(seq 1 160); do
  sleep 3
  if curl -s "http://127.0.0.1:$PROXY_PORT/health" | grep -q '"ok"'; then ok=1; break; fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
done
if [ "$ok" != 1 ]; then
  echo "WS30 $TAG: SERVER/PROXY FAILED"; tail -25 "$RES/ws30-$TAG-server.log"
  kill "$SRV_PID" 2>/dev/null; kill "$PROXY_PID" 2>/dev/null; exit 1
fi
echo "WS30 $TAG up srv=$SRV_PID proxy=$PROXY_PID"
export OPENAI_KEY=none
export OPENAI_BASE_URL="http://127.0.0.1:$PROXY_PORT/v1"
export HF_ALLOW_CODE_EVAL=1
(cd "$LCB_DIR" && "$BENCH_PY" "$HOME/ws25_run.py" \
   --model "local/bonsai25-ptq1-v100" \
   --scenario codegeneration \
   --release_version release_latest --n 1 \
   --temperature 0.0 --max_tokens "$NTOK" \
   --openai_timeout 1800 \
   --evaluate \
   > "$RES/ws30-$TAG-lcb.log" 2>&1)
echo "WS30 $TAG lcb rc=$? -> $(tail -1 "$RES/ws30-$TAG-lcb.log" | tr '\n' ' ')"
[ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"
kill "$PROXY_PID" 2>/dev/null
kill "$SRV_PID" 2>/dev/null
for i in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
echo "WS30 CELL DONE $(date -u)"
