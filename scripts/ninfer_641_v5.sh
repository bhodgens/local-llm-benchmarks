#!/bin/bash
# Job-641 v5: validate reasoning_effort=low @4096 (exact LCB call shape) on the 8
# divergent questions, spec ON. If all non-empty -> harness fix proven for full rerun.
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

echo "[v5] starting spec-on server"
env NINFER_SPEC=on bash "$SHIM" --port 18150 --ctx-size 32768 --model x >"$LOGD/ninfer_641_v5_server.log" 2>&1 &
PID=$!
wait_ready || { echo "[v5] FATAL server not ready"; tail -5 "$LOGD/ninfer_641_v5_server.log"; kill $PID 2>/dev/null; exit 1; }
(cd "$LCB" && $PY /home/caimlas/llm-benchmarks/scripts/ninfer_641_probe_v5.py v5 18150)
kill $PID 2>/dev/null; wait $PID 2>/dev/null
echo "[v5] done"
