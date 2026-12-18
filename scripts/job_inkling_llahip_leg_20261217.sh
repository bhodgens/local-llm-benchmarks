#!/usr/bin/env bash
# jobd wrapper (execs ON borg): re-run the llama.cpp-HIP server leg (decode_short +
# decode-at-depth + engine prefill timings) with a body-checked health wait.
set -uo pipefail
cd /home/caimlas
RUN=/home/caimlas/inkling_remeasure_20261217
GGUF=/home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf
BENCHDIR=/home/caimlas/lcpp-build
PY=/home/caimlas/photon/venv/bin/python
[ -x "$PY" ] || PY=python3

cleanup() { [ -n "${LCP_PID:-}" ] && kill $LCP_PID 2>/dev/null; pkill -f "lcpp-build/bin/llama-serv[e]r" 2>/dev/null; sleep 2; echo CLEANUP_DONE; }
trap cleanup EXIT

echo "=== LEG A2b: llama.cpp-HIP server on R9700 $(date -u +%FT%TZ)"
HIP_VISIBLE_DEVICES=0 $BENCHDIR/bin/llama-server -m $GGUF --port 8091 --host 127.0.0.1 -ngl 99 -fa on -c 20480 > $RUN/llahip_server2.log 2>&1 &
LCP_PID=$!
READY=0
for i in $(seq 1 200); do
  curl -s -m 3 http://127.0.0.1:8091/health 2>/dev/null | grep -q '"ok"' && { READY=1; break; }
  sleep 3
done
echo "READY=$READY after ${i} polls"
[ $READY -eq 1 ] || { echo SERVER_NOT_UP; tail -20 $RUN/llahip_server2.log; exit 4; }
$PY /home/caimlas/inkling_borg_probe.py 8091 llahip $RUN/llahip_probe.json
echo "VERSION: $($BENCHDIR/bin/llama-bench --version 2>&1 | head -1)"
grep -E "version" $RUN/llahip_server2.log | head -2
tail -25 $RUN/llahip_server2.log | grep -E "prompt eval|eval time|slot" | head -8
echo "JOB_A2B_DONE $(date -u +%FT%TZ)"
