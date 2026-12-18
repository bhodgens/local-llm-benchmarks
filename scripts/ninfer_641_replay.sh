#!/bin/bash
# Replay-only v3: spec ON vs OFF raw replay of divergent LCB questions.
set -u
SHIM=/home/caimlas/llm-benchmarks/scripts/shim_ninfer_serve.sh
PY=/home/caimlas/bench-venv/bin/python
LOGD=/tmp/coding-bench/logs

wait_ready() {
  for _ in $(seq 1 240); do
    S=$(curl -s --max-time 3 "http://127.0.0.1:18150/health" 2>/dev/null | $PY -c 'import sys,json;print(json.load(sys.stdin).get("status",""))' 2>/dev/null)
    [ "$S" = "ok" ] && return 0
    sleep 3
  done
  return 1
}

for MODE in on off; do
  echo "[probe] starting server spec=$MODE"
  env NINFER_SPEC=$MODE bash "$SHIM" --port 18150 --ctx-size 32768 --model x >"$LOGD/ninfer_641_probe_server_$MODE.log" 2>&1 &
  PID=$!
  wait_ready || { echo "[probe] FATAL: spec-$MODE server not ready"; kill $PID 2>/dev/null; exit 1; }
  echo "[probe] === spec $(echo $MODE | tr a-z A-Z) replay ==="
  (cd /home/caimlas/git/LiveCodeBench && $PY /home/caimlas/llm-benchmarks/scripts/ninfer_641_probe.py spec_$MODE 18150)
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 5
done
echo "[probe] done"
