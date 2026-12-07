#!/bin/bash
# WS7: LoopCD omega sweep. T=2 and T=3 at a 4096-token cap, omega in
# {0.00,0.05,0.10,0.15,0.20,0.25}, greedy, 5 Codeforces problems, shipped v3.1
# adapter. Same proven WS6 harness (LCB runner + passive proxy recorder), with
# -lv 4 added so every run logs the override proof and the graph's omega value:
#   'validate_override: Using metadata override (float) ... ' and
#   'build_loopcd_hidden: ... omega=0.xxxxxx passes=N'
# No src changes, no rebuild. Results namespace: ws7-*
#   RUNS="T2:2:0.10 T3:3:0.15"   TAGSUF=""  RESUME=1 (skip cells already done)
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/bonsai-looped-f32.gguf
PORT=18179
PROXY_PORT=18180
LCB_DIR=/home/caimlas/git/LiveCodeBench
BENCH_PY=/home/caimlas/bench-venv/bin/python
RES=/home/caimlas/llm-benchmarks/results
SCRIPTS=/home/caimlas/llm-benchmarks/scripts
SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
KEEP=${KEEP:-"$RES/ws7-out"}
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

# default: 12 cells
RUNS=${RUNS:-""}
if [ -z "$RUNS" ]; then
  for T in 2 3; do
    for OM in 0.00 0.05 0.10 0.15 0.20 0.25; do RUNS="$RUNS T${T}:${T}:${OM}"; done
  done
fi

for spec in $RUNS; do
  T_RAW=${spec%%:*}; rest=${spec#*:}; T=${rest%%:*}; OM=${rest##*:}
  OMC=$(printf '%03d' "$(python3 -c "print(round(float('$OM')*100))")")
  TAG="T${T_RAW#T}-o${OMC}-n${NTOK}${TAGSUF}"
  if [ "$RESUME" = "1" ] && [ -f "$RES/$TAG-lcb.log" ] && [ -d "$KEEP/$TAG" ]; then
    echo "SKIP $TAG (already complete)"; continue
  fi
  echo "=================== RUN $TAG (T=$T, omega=$OM, max_tokens=$NTOK)  $(date -u +%H:%M:%S) ===================="
  if [ -d "$SRC_DIR" ]; then mv "$SRC_DIR" "$RES/ws7-prevcopy-$TAG-$(date +%s)"; fi

  : > "$RES/ws7-$TAG-proxy.jsonl"

  LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa on \
      -c $CTX --parallel 1 --temp 0 -lv 4 \
      --jinja --reasoning-format deepseek \
      --override-kv "qwen35_looped.loop.think_omega_t${T}=float:${OM}" \
      --host 127.0.0.1 --port $PORT \
      > "$RES/ws7-$TAG-server.log" 2>&1 &
  SRV_PID=$!

  WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG="$RES/ws7-$TAG-proxy.jsonl" \
      WS6_PROXY_PORT=$PROXY_PORT "$BENCH_PY" "$SCRIPTS/loopedqwen-ws6-proxy.py" \
      > "$RES/ws7-$TAG-proxy.log" 2>&1 &
  PROXY_PID=$!

  ok=0
  for i in $(seq 1 160); do
    sleep 3
    if curl -s "http://127.0.0.1:$PROXY_PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "RUN $TAG: SERVER/PROXY FAILED TO START"; tail -25 "$RES/ws7-$TAG-server.log"
    kill "$SRV_PID" 2>/dev/null; kill "$PROXY_PID" 2>/dev/null; sleep 8
    SRV_PID=""; PROXY_PID=""; continue
  fi
  echo "up | $(grep -o 'looped graph passes = [0-9]*' "$RES/ws7-$TAG-server.log" | tail -1) | $(grep -o 'omega=[0-9.]*' "$RES/ws7-$TAG-server.log" | tail -1) | override: $(grep -o "Using metadata override (float) 'qwen35_looped.loop.think_omega_t[0-9]'" "$RES/ws7-$TAG-server.log" | tail -1)"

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
     > "$RES/ws7-$TAG-lcb.log" 2>&1)
  echo "RUN $TAG rc=$? -> $(tail -1 "$RES/ws7-$TAG-lcb.log" | tr '\n' ' ') proxy_recs=$(wc -l < "$RES/ws7-$TAG-proxy.jsonl")"
  echo "   t/s fingerprint: $(grep -o 'tg = *[0-9.]* t/s' "$RES/ws7-$TAG-server.log" | tail -1)"
  [ -d "$SRC_DIR" ] && cp -r "$SRC_DIR" "$KEEP/$TAG"

  kill "$PROXY_PID" 2>/dev/null
  kill "$SRV_PID" 2>/dev/null
  for i in $(seq 1 20); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
  SRV_PID=""; PROXY_PID=""
  sleep 6
done
echo "WS7 MATRIX DONE $(date -u)"
