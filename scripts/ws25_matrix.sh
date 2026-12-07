#!/bin/bash
# WS25: 20-problem quality + token-efficiency matrix, transplanted (vendor) head,
# MTP ON, greedy, 4096 cap, T=1/2/3. Harness = ws6/ws7 pattern (LCB runner +
# passive proxy) with an explicit 20-qid selection (~/ws25_run.py filter).
# No src changes, no rebuild. Tags: ws25-T{n}-n4096
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
PORT=18079
PROXY_PORT=18080
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SCRIPTS=/home/caimlas/llm-benchmarks/scripts
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
KEEP="$RES/ws25-out"
CTX=8192
NTOK=4096
RUNS=${RUNS:-"1 2 3"}
RESUME=${RESUME:-0}
mkdir -p "$KEEP"

SRV_PID=""; PROXY_PID=""
cleanup() {
  [ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null
  [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT

for T in $RUNS; do
  TAG="T${T}-n${NTOK}"
  if [ "$RESUME" = "1" ] && [ -f "$RES/ws25-$TAG-lcb.log" ] && [ -d "$KEEP/$TAG" ]; then
    echo "SKIP $TAG (complete)"; continue
  fi
  echo "=================== WS25 RUN $TAG $(date -u +%H:%M:%S) ==================="
  if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws25-prevcopy-$TAG-$(date +%s)"; fi

  : > "$RES/ws25-$TAG-proxy.jsonl"

  LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa on \
      -c $CTX --parallel 1 --temp 0 -lv 4 \
      --jinja --reasoning-format deepseek \
      --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1 \
      --host 127.0.0.1 --port $PORT \
      > "$RES/ws25-$TAG-server.log" 2>&1 &
  SRV_PID=$!

  WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG="$RES/ws25-$TAG-proxy.jsonl" \
      WS6_PROXY_PORT=$PROXY_PORT "$BENCH_PY" "$SCRIPTS/loopedqwen-ws6-proxy.py" \
      > "$RES/ws25-$TAG-proxy.log" 2>&1 &
  PROXY_PID=$!

  ok=0
  for i in $(seq 1 160); do
    sleep 3
    if curl -s "http://127.0.0.1:$PROXY_PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "RUN $TAG: SERVER/PROXY FAILED"; tail -25 "$RES/ws25-$TAG-server.log"
    kill "$SRV_PID" 2>/dev/null; kill "$PROXY_PID" 2>/dev/null; sleep 8
    SRV_PID=""; PROXY_PID=""; continue
  fi
  echo "up | $(grep -o 'looped graph passes = [0-9]*' "$RES/ws25-$TAG-server.log" | tail -1) | spec: $(grep -c 'speculative decoding enabled: draft-mtp' "$RES/ws25-$TAG-server.log")"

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
     > "$RES/ws25-$TAG-lcb.log" 2>&1)
  echo "RUN $TAG rc=$? -> $(tail -1 "$RES/ws25-$TAG-lcb.log" | tr '\n' ' ') proxy_recs=$(wc -l < "$RES/ws25-$TAG-proxy.jsonl")"
  echo "   ckpt_lines=$(grep -c 'created speculative checkpoint' "$RES/ws25-$TAG-server.log")"
  [ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"

  kill "$PROXY_PID" 2>/dev/null
  kill "$SRV_PID" 2>/dev/null
  for i in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
  SRV_PID=""; PROXY_PID=""
  sleep 6
done
echo "WS25 MATRIX DONE $(date -u)"
