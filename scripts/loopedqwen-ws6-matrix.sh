#!/bin/bash
# WS6: budget sweep. Same proven WS5 harness (LCB runner, greedy, shipped v3.1
# adapter, -ngl 999 -fa on -c 8192), sweeping max_tokens x T.
# Adds a passive recording proxy (loopedqwen-ws6-proxy.py) so reasoning tokens
# can be counted exactly; the LCB harness itself is unmodified.
#   RUNS="T1:1:4096 T2:2:4096"  EXTRA_ARGS="--override-kv ..."  TAGSUF="_om0"
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
PORT=18079
PROXY_PORT=18080
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SCRIPTS=/home/caimlas/llm-benchmarks/scripts
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
KEEP="$RES/ws6-out"
CTX=${CTX:-8192}
TAGSUF=${TAGSUF:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
mkdir -p "$KEEP"

SRV_PID=""
PROXY_PID=""
cleanup() {
  [ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null
  [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT

RUNS=${RUNS:-"T1:1:4096 T2:2:4096 T3:3:4096 T1:1:2048 T2:2:2048 T3:3:2048 T1:1:1024 T2:2:1024 T3:3:1024"}

for spec in $RUNS; do
  T_RAW=${spec%%:*}; rest=${spec#*:}; T=${rest%%:*}; N=${rest##*:}
  TAG="${T_RAW}-n${N}${TAGSUF}"
  echo "=================== RUN $TAG (T=$T, max_tokens=$N)  $(date -u +%H:%M:%S) ===================="
  if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws6-prevcopy-$TAG-$(date +%s)"; fi

  : > "$RES/ws6-$TAG-proxy.jsonl"

  LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa on \
      -c $CTX --parallel 1 --temp 0 \
      --jinja --reasoning-format deepseek $EXTRA_ARGS \
      --host 127.0.0.1 --port $PORT \
      > "$RES/ws6-$TAG-server.log" 2>&1 &
  SRV_PID=$!

  WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG="$RES/ws6-$TAG-proxy.jsonl" \
      WS6_PROXY_PORT=$PROXY_PORT "$BENCH_PY" "$SCRIPTS/loopedqwen-ws6-proxy.py" \
      > "$RES/ws6-$TAG-proxy.log" 2>&1 &
  PROXY_PID=$!

  ok=0
  for i in $(seq 1 160); do
    sleep 3
    if curl -s "http://127.0.0.1:$PROXY_PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "RUN $TAG: SERVER/PROXY FAILED TO START"; tail -25 "$RES/ws6-$TAG-server.log"
    kill "$SRV_PID" 2>/dev/null; kill "$PROXY_PID" 2>/dev/null; sleep 8
    SRV_PID=""; PROXY_PID=""
    continue
  fi
  echo "up. passes-marker: $(grep -o 'looped graph passes = [0-9]*' "$RES/ws6-$TAG-server.log" | tail -1) | omega-marker: $(grep -o 'omega=[0-9.]*' "$RES/ws6-$TAG-server.log" | tail -1) | $(grep -o 'n_ctx_slot = [0-9]*' "$RES/ws6-$TAG-server.log" | head -1)"

  export OPENAI_KEY=none
  export OPENAI_BASE_URL="http://127.0.0.1:$PROXY_PORT/v1"
  export HF_ALLOW_CODE_EVAL=1
  (cd "$LCB_DIR" && "$BENCH_PY" -m lcb_runner.runner.main \
     --model "local/bonsai25-ptq1-v100" \
     --scenario codegeneration \
     --release_version release_latest --n 1 \
     --temperature 0.0 --max_tokens "$N" \
     --num_problems 5 --openai_timeout 1800 \
     --evaluate \
     > "$RES/ws6-$TAG-lcb.log" 2>&1)
  echo "RUN $TAG runner rc=$? -> $(tail -1 "$RES/ws6-$TAG-lcb.log" | tr '\n' ' ') proxy_recs=$(wc -l < "$RES/ws6-$TAG-proxy.jsonl")"
  [ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"

  kill "$PROXY_PID" 2>/dev/null
  kill "$SRV_PID" 2>/dev/null
  for i in $(seq 1 20); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
  SRV_PID=""; PROXY_PID=""
  sleep 6
done
echo "WS6 MATRIX DONE $(date -u)"
