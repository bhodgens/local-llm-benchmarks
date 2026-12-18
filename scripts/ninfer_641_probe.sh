#!/bin/bash
# Job-641 root-cause probe: (A) spec ON vs OFF replay of the divergent LCB
# questions, (B) tau2 leg rerun with server-side --reasoning-effort none.
# Runs under a jobd V100 lease on socrates.
set -u
LANE=/home/caimlas/llm-benchmarks/lanes/ninfer-inkling-v100.json
SHIM=/home/caimlas/llm-benchmarks/scripts/shim_ninfer_serve.sh
PY=/home/caimlas/bench-venv/bin/python
LOGD=/tmp/coding-bench/logs
mkdir -p "$LOGD"

wait_health() {
  for _ in $(seq 1 240); do
    [ "$(curl -s --max-time 3 "http://127.0.0.1:$1/health" 2>/dev/null | /home/caimlas/bench-venv/bin/python -c 'import sys,json;print(json.load(sys.stdin).get("status",""))' 2>/dev/null)" = "ok" ] && return 0
    sleep 2
  done
  return 1
}

start_server() { # $1=env-assignments, $2=logfile ; echoes only the PID
  echo "[probe] starting server: $1" >&2
  env $1 bash "$SHIM" --port 18150 --ctx-size 32768 --model x >"$2" 2>&1 &
  echo $!
}

SERVER_LOG="$LOGD/ninfer_641_probe_server_on.log"
PID=$(start_server "NINFER_SPEC=on" "$SERVER_LOG") || true
PID=${PID##* }
wait_health 18150 || { echo "[probe] FATAL: spec-on server did not come up"; tail -5 "$SERVER_LOG"; exit 1; }
echo "[probe] === spec ON (DSpark) replay ==="
(cd /home/caimlas/git/LiveCodeBench && $PY /home/caimlas/llm-benchmarks/scripts/ninfer_641_probe.py spec_on 18150)
kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null
sleep 5

SERVER_LOG="$LOGD/ninfer_641_probe_server_off.log"
PID=$(start_server "NINFER_SPEC=off" "$SERVER_LOG") || true
PID=${PID##* }
wait_health 18150 || { echo "[probe] FATAL: spec-off server did not come up"; tail -5 "$SERVER_LOG"; exit 1; }
echo "[probe] === spec OFF (plain) replay ==="
(cd /home/caimlas/git/LiveCodeBench && $PY /home/caimlas/llm-benchmarks/scripts/ninfer_641_probe.py spec_off 18150)
kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null
sleep 5

echo "[probe] === tau2 leg with NINFER_REASONING=none (spec ON, harness fix) ==="
SAFE='Inkling-2-Mini-Q8-NInfer-0.19-DSpark-V100'
SIMROOT=/home/caimlas/git/tau2-bench/data/simulations
if [ -d "$SIMROOT/tau2_${SAFE}_s42" ] && [ ! -d "$SIMROOT/tau2_${SAFE}_s42-job641-default-thinking" ]; then
  mv "$SIMROOT/tau2_${SAFE}_s42" "$SIMROOT/tau2_${SAFE}_s42-job641-default-thinking"
  echo "[probe] preserved job641 sims under ${SAFE}_s42-job641-default-thinking"
fi
export NINFER_REASONING=none
$PY /home/caimlas/llm-benchmarks/scripts/lane_generic.py "$LANE" tau2
echo "[probe] tau2 exit: $?"
[ -d "$SIMROOT/tau2_${SAFE}_s42" ] && mv "$SIMROOT/tau2_${SAFE}_s42" "$SIMROOT/tau2_${SAFE}_s42-reasoning-none" && echo "[probe] rerun saved as ${SAFE}_s42-reasoning-none"
