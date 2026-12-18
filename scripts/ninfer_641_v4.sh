#!/bin/bash
# Job-641 root-cause v4: single spec-ON server; probe v4 matrix
# (effort=none @16384 vs server-default @16384) on the 4 LCB loop-questions + 1 control.
# Decides: none-budget-exhaustion (fix = bigger budget / effort=low) vs hard loop (engine quirk).
set -u
SHIM=/home/caimlas/llm-benchmarks/scripts/shim_ninfer_serve.sh
PY=/home/caimlas/bench-venv/bin/python
LOGD=/tmp/coding-bench/logs
LCB=/home/caimlas/git/LiveCodeBench

wait_ready() {
  for _ in $(seq 1 240); do
    S=$(curl -s --max-time 3 "http://127.0.0.1:18150/health" 2>/dev/null | $PY -c 'import sys,json;print(json.load(sys.stdin).get("status",""))' 2>/dev/null)
    [ "$S" = "ok" ] && return 0
    sleep 3
  done
  return 1
}

echo "[v4] starting spec-on server"
env NINFER_SPEC=on bash "$SHIM" --port 18150 --ctx-size 32768 --model x >"$LOGD/ninfer_641_v4_server.log" 2>&1 &
PID=$!
wait_ready || { echo "[v4] FATAL server not ready"; tail -5 "$LOGD/ninfer_641_v4_server.log"; kill $PID 2>/dev/null; exit 1; }
(cd "$LCB" && $PY /home/caimlas/llm-benchmarks/scripts/ninfer_641_probe_v4.py v4 18150)
kill $PID 2>/dev/null; wait $PID 2>/dev/null
echo "[v4] done"
