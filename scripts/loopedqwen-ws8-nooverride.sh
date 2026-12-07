#!/bin/bash
# WS8: prove omega 0.0 is read from the GGUF with NO --override-kv.
# Same harness as WS7 (LCB runner + passive proxy, greedy, 5 Codeforces,
# 4096 cap, shipped v3.1 adapter, -lv 4), but the only difference is that
# the model file itself carries think_omega_t2/t3 = 0.0.
# The server is started with no --override-kv at all; the script aborts a
# cell if an override line ever appears in the log.
#   RUNS="T2:2:0.00 T3:3:0.00"   TAGSUF=""  RESUME=1
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=${MODEL:-/home/caimlas/models/looped-omega0.gguf}
PORT=18181
PROXY_PORT=18182
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SCRIPTS=/home/caimlas/llm-benchmarks/scripts
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
KEEP=${KEEP:-"$RES/ws8-out"}
CTX=${CTX:-8192}
NTOK=${NTOK:-4096}
NPROB=${NPROB:-5}
TAGSUF=${TAGSUF:-}
RESUME=${RESUME:-0}
mkdir -p "$KEEP"

SRV_PID=""; PROXY_PID=""
cleanup() {
  [ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null
  [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT

RUNS=${RUNS:-"T2:2:0.00 T3:3:0.00"}

for spec in $RUNS; do
  T_RAW=${spec%%:*}; rest=${spec#*:}; T=${rest%%:*}; OM=${rest##*:}
  OMC=$(printf '%03d' "$(python3 -c "print(round(float('$OM')*100))")")
  TAG="T${T_RAW#T}-o${OMC}-n${NTOK}${TAGSUF}"
  if [ "$RESUME" = "1" ] && [ -f "$RES/$TAG-lcb.log" ] && [ -d "$KEEP/$TAG" ]; then
    echo "SKIP $TAG (already complete)"; continue
  fi
  echo "=================== RUN $TAG (T=$T, omega=$OM from GGUF, max_tokens=$NTOK)  $(date -u +%H:%M:%S) ===================="
  if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws8-prevcopy-$TAG-$(date +%s)"; fi

  : > "$RES/ws8-$TAG-proxy.jsonl"

  LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa on \
      -c $CTX --parallel 1 --temp 0 -lv 4 \
      --jinja --reasoning-format deepseek \
      --host 127.0.0.1 --port $PORT \
      > "$RES/ws8-$TAG-server.log" 2>&1 &
  SRV_PID=$!

  WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG="$RES/ws8-$TAG-proxy.jsonl" \
      WS6_PROXY_PORT=$PROXY_PORT "$BENCH_PY" "$SCRIPTS/loopedqwen-ws6-proxy.py" \
      > "$RES/ws8-$TAG-proxy.log" 2>&1 &
  PROXY_PID=$!

  ok=0
  for i in $(seq 1 160); do
    sleep 3
    if curl -s "http://127.0.0.1:$PROXY_PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "RUN $TAG: SERVER/PROXY FAILED TO START"; tail -25 "$RES/ws8-$TAG-server.log"
    kill "$SRV_PID" 2>/dev/null; kill "$PROXY_PID" 2>/dev/null; sleep 8
    SRV_PID=""; PROXY_PID=""; continue
  fi
  # no-override proof: no override line may exist, and the model KV must be 0
  NOVR=$(grep -c "Using metadata override" "$RES/ws8-$TAG-server.log" || true)
  echo "up | $(grep -o 'looped graph passes = [0-9]*' "$RES/ws8-$TAG-server.log" | tail -1) | $(grep -o 'omega=[0-9.]*' "$RES/ws8-$TAG-server.log" | tail -1) | override_lines=$NOVR"
  if [ "$NOVR" != "0" ]; then
    echo "RUN $TAG: ABORT - override line present, this is not a no-override run"
    kill "$SRV_PID" 2>/dev/null; kill "$PROXY_PID" 2>/dev/null; sleep 8
    SRV_PID=""; PROXY_PID=""; continue
  fi

  export OPENAI_KEY=none
  export OPENAI_BASE_URL="http://127.0.0.1:$PROXY_PORT/v1"
  export HF_ALLOW_CODE_EVAL=1
  (cd "$LCB_DIR" && "$BENCH_PY" -m lcb_runner.runner.main \
     --model "local/bonsai25-ptq1-v100" \
     --scenario codegeneration \
     --release_version release_latest --n 1 \
     --temperature 0.0 --max_tokens "$NTOK" \
     --num_problems "$NPROB" --openai_timeout 1800 \
     --evaluate \
     > "$RES/ws8-$TAG-lcb.log" 2>&1)
  echo "RUN $TAG rc=$? -> $(tail -1 "$RES/ws8-$TAG-lcb.log" | tr '\n' ' ') proxy_recs=$(wc -l < "$RES/ws8-$TAG-proxy.jsonl")"
  echo "   t/s fingerprint: $(grep -o 'tg = *[0-9.]* t/s' "$RES/ws8-$TAG-server.log" | tail -1)"
  [ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"

  kill "$PROXY_PID" 2>/dev/null
  kill "$SRV_PID" 2>/dev/null
  for i in $(seq 1 20); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
  SRV_PID=""; PROXY_PID=""
  sleep 6
done
echo "WS8 NO-OVERRIDE DONE $(date -u)"
