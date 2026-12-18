#!/bin/bash
# WS32: CUDA T=2 FA ON + GGML_CUDA_BATCH_INVARIANT=1 (+/- MTP), LCB n=20.
set -u
export CUDA_VISIBLE_DEVICES=0
export GGML_CUDA_BATCH_INVARIANT=1
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
PORT=18083
PROXY_PORT=18084
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SCRIPTS=/home/caimlas/llm-benchmarks/scripts
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
TAG="${1:-T2-faBI-mtp}"
T="${2:-2}"
MTP="${3:-on}"
KEEP="$RES/ws32-out"
CTX=8192
NTOK=4096
mkdir -p "$KEEP"
if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws32-prevcopy-$(date +%s)"; fi
: > "$RES/ws32-$TAG-proxy.jsonl"
SPEC=()
if [ "$MTP" = "on" ]; then SPEC=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1); fi
LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa on "${SPEC[@]}" \
    -c $CTX --parallel 1 --temp 0 -lv 4 \
    --jinja --reasoning-format deepseek \
    --host 127.0.0.1 --port $PORT \
    > "$RES/ws32-$TAG-server.log" 2>&1 &
SRV_PID=$!
WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG="$RES/ws32-$TAG-proxy.jsonl" \
    WS6_PROXY_PORT=$PROXY_PORT "$BENCH_PY" "$SCRIPTS/loopedqwen-ws6-proxy.py" \
    > "$RES/ws32-$TAG-proxy.log" 2>&1 &
PROXY_PID=$!
ok=0
for i in $(seq 1 160); do
  sleep 3
  if curl -s "http://127.0.0.1:$PROXY_PORT/health" | grep -q '"ok"'; then ok=1; break; fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
done
if [ "$ok" != 1 ]; then
  echo "WS32 $TAG: SERVER/PROXY FAILED"; tail -25 "$RES/ws32-$TAG-server.log"
  kill "$PROXY_PID" 2>/dev/null; kill "$SRV_PID" 2>/dev/null; exit 1
fi
echo "WS32 $TAG up srv=$SRV_PID proxy=$PROXY_PID"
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
   > "$RES/ws32-$TAG-lcb.log" 2>&1)
echo "WS32 $TAG lcb rc=$? -> $(tail -1 "$RES/ws32-$TAG-lcb.log" | tr '\n' ' ')"
[ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"
kill "$PROXY_PID" 2>/dev/null
kill "$SRV_PID" 2>/dev/null
for i in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
echo "WS32 CELL $TAG DONE $(date -u)"
