#!/usr/bin/env bash
# jobd wrapper (execs ON borg, card0): A3 — even-sizing cold prefill+decode probes
# for BOTH R9700 engines (Lucebox HIP + llama.cpp-HIP) using the fixed probe
# (~1.4K pp rung + ~16K pp rung, identical prompt sizes on both legs).
set -uo pipefail
cd /home/caimlas
RUN=/home/caimlas/inkling_remeasure_20261217
GGUF=/home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf
LUCE=/home/caimlas/git/lucebox/server/build-hip/luce_server
BENCHDIR=/home/caimlas/lcpp-build
PY=/home/caimlas/photon/venv/bin/python
[ -x "$PY" ] || PY=python3

cleanup() {
  [ -n "${L1:-}" ] && kill $L1 2>/dev/null
  [ -n "${L2:-}" ] && kill $L2 2>/dev/null
  pkill -f "build-hip/luce_serv[e]r" 2>/dev/null
  pkill -f "lcpp-build/bin/llama-serv[e]r" 2>/dev/null
  sleep 3; echo CLEANUP_DONE
}
trap cleanup EXIT

echo "=== A3-L1 Lucebox $(date -u +%FT%TZ)"
pgrep -f "build-gohip/bin/llama-cl[i]" && { echo FOREIGN; exit 3; }
HIP_VISIBLE_DEVICES=0 $LUCE $GGUF --profile inkling2-r9700 --port 8090 --host 127.0.0.1 > $RUN/luce_server3.log 2>&1 &
L1=$!
R=0; for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:8090/health 2>/dev/null | grep -qE '"ok|"status"|model' && { R=1; break; }; sleep 3; done
echo "LUCE_UP=$R after ${i} polls"
[ $R -eq 1 ] || { tail -20 $RUN/luce_server3.log; exit 4; }
$PY /home/caimlas/inkling_borg_probe.py 8090 lucebox2 $RUN/luce_probe2.json
grep -E "dspark steps" $RUN/luce_server3.log | tail -6 > $RUN/luce_accept2.txt
kill $L1 2>/dev/null; wait $L1 2>/dev/null; L1=""; sleep 5

echo "=== A3-L2 llama.cpp-HIP server $(date -u +%FT%TZ)"
HIP_VISIBLE_DEVICES=0 $BENCHDIR/bin/llama-server -m $GGUF --port 8091 --host 127.0.0.1 -ngl 99 -fa on -c 20480 > $RUN/llahip_server3.log 2>&1 &
L2=$!
R=0; for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:8091/health 2>/dev/null | grep -q '"ok"' && { R=1; break; }; sleep 3; done
echo "LLA_UP=$R after ${i} polls"
[ $R -eq 1 ] || { tail -20 $RUN/llahip_server3.log; exit 5; }
$PY /home/caimlas/inkling_borg_probe.py 8091 llahip2 $RUN/llahip_probe2.json
echo "JOB_A3_DONE $(date -u +%FT%TZ)"
