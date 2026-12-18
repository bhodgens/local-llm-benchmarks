#!/usr/bin/env bash
# jobd GPU job (execs on borg) v2: Hy4-flash depth ladder WITH MTP head vs head-off control.
# Strix iGPU gfx1151 UMA (~64GB device window, 124GB RAM), llama.cpp PR#32517 build.
# v2 fixes: health gate waits for '"status":"ok"'; --n-cpu-moe to fit trunk; P131 default.
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/hy4-strix-head
BIN=/home/caimlas/lcpp-hy4-build/bin
M=/home/caimlas/hy4-models/angelslim/Hy4-flash-IQ2_AH-00001-of-00002.gguf
NCPU=${NCPU:-40}          # v2 finding: ncpu=28 OOMs at 34GB buf; 40 loads (mmap+lazy)
PY=python3
[ -x /home/caimlas/photon/venv/bin/python ] && PY=/home/caimlas/photon/venv/bin/python
mkdir -p $RUN
echo "=== PREFLIGHT $(date -u +%FT%TZ) host=$(hostname -s) ngl99-with-n-cpu-moe=$NCPU"
free -g | head -2
$BIN/llama-server --version 2>&1 | head -1
pgrep -f "lcpp-hy4-build/bin/llama-serv[e]r" && { echo "FOREIGN_SERVER - abort"; exit 3; }

SVPID=""
cleanup() { [ -n "${SVPID:-}" ] && kill $SVPID 2>/dev/null; sleep 2; pkill -f "lcpp-hy4-build/bin/llama-serv[e]r" 2>/dev/null; echo CLEANUP_DONE; }
trap cleanup EXIT

serve() { # $1 = port, rest = extra args
  local port=$1; shift
  local ncpu=$NCPU
  for attempt in 1 2; do
    HIP_VISIBLE_DEVICES=1 $BIN/llama-server -m $M \
      --host 127.0.0.1 --port $port -ngl 99 --n-cpu-moe $ncpu -fa on -c 140000 -np 1 --fit off \
      --jinja --no-webui --metrics \
      --load-mode mmap --lazy-mode on \
      "$@" > $RUN/server_$port.log 2>&1 &
    SVPID=$!
    for i in $(seq 1 450); do
      kill -0 $SVPID 2>/dev/null || break
      H=$(curl -s -m 3 http://127.0.0.1:$port/health 2>/dev/null)
      echo "$H" | grep -q '"ok"' && { echo "SERVER_READY $port pid=$SVPID ngl99 ncpu=$ncpu polls=$i"; return 0; }
      sleep 4
    done
    echo "SERVER_FAIL attempt=$attempt ncpu=$ncpu"; tail -8 $RUN/server_$port.log
    kill $SVPID 2>/dev/null; wait $SVPID 2>/dev/null; SVPID=""
    grep -qiE "alloc|out of memory" $RUN/server_$port.log || return 1
    ncpu=40
  done
  return 1
}
stop() { kill $SVPID 2>/dev/null; wait $SVPID 2>/dev/null; SVPID=""; sleep 8; }

# ---------- Leg 0: short smoke both arms ----------
echo "=== SMOKE head-off"
serve 8094 || { echo SMOKE_OFF_FAIL; exit 5; }
curl -s -m 300 http://127.0.0.1:8094/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"temperature":0}' | head -c 500; echo; stop

echo "=== SMOKE head-on (draft-mtp n=3)"
serve 8094 --spec-type draft-mtp --spec-draft-n-max 3 || { echo SMOKE_ON_FAIL; exit 6; }
curl -s -m 300 http://127.0.0.1:8094/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count from 1 to 30, one per line."}],"max_tokens":64,"temperature":0}' | head -c 700
grep -a "draft acceptance" $RUN/server_8094.log | tail -3; echo; stop

# ---------- Leg 1: head-ON ladder ----------
echo "=== LEG1 head-on ladder $(date -u +%FT%TZ)"
serve 8094 --spec-type draft-mtp --spec-draft-n-max 3 || exit 7
$PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py 8094 head-on 2048,16384 $RUN/ladder_headon_early.json --reps 2 || echo "PROBE_PARTIAL"
P131=99999
if [ -f $RUN/ladder_headon_early.json ]; then
P131=$($PY - <<EOF
import json
d=json.load(open("$RUN/ladder_headon_early.json"))
t=[r["ttft_s"] for r in d["runs"] if r.get("ctx")==16384 and r.get("ttft_s")]
print(int((sum(t)/len(t))*8*1.15) if t else 99999)
EOF
) || P131=99999
fi
echo "PROJ_131K_prefill_s=$P131"
if [ "$P131" -lt 2400 ]; then
  $PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py 8094 head-on 131072 $RUN/ladder_headon_131k.json --reps 1 || echo "PROBE131_PARTIAL"
else
  echo "SKIP_131K projection ${P131}s > 2400s/leg"
fi
grep -a "draft acceptance" $RUN/server_8094.log | tail -10 > $RUN/accept_headon.log
cp $RUN/ladder_headon_early.json $RUN/ladder_headon.json 2>/dev/null
[ -f $RUN/ladder_headon_131k.json ] && $PY - <<EOF
import json
a=json.load(open("$RUN/ladder_headon.json")); b=json.load(open("$RUN/ladder_headon_131k.json"))
a["runs"] += b["runs"]; json.dump(a,open("$RUN/ladder_headon.json","w"),indent=1)
EOF
stop

# ---------- Leg 2: head-OFF control ladder ----------
echo "=== LEG2 head-off control $(date -u +%FT%TZ)"
serve 8094 || exit 8
$PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py 8094 head-off 2048,16384 $RUN/ladder_headoff.json --reps 2 || echo "PROBE_PARTIAL"
if [ "$P131" -lt 2400 ]; then
  $PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py 8094 head-off 131072 $RUN/ladder_headoff_131k.json --reps 1 || echo "PROBE131_PARTIAL"
  [ -f $RUN/ladder_headoff_131k.json ] && $PY - <<EOF
import json
a=json.load(open("$RUN/ladder_headoff.json")); b=json.load(open("$RUN/ladder_headoff_131k.json"))
a["runs"] += b["runs"]; json.dump(a,open("$RUN/ladder_headoff.json","w"),indent=1)
EOF
fi
stop

free -g | head -2
echo "JOB_HY4V2_DONE $(date -u +%FT%TZ)"
ls -la $RUN
