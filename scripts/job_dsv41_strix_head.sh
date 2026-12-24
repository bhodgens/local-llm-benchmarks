#!/usr/bin/env bash
# jobd GPU job (execs on borg): DeepSeek-V4.1-Flash-1214-Uncensored IQ2_XXS-Engram-Q3_K
# on Strix iGPU gfx1151 UMA, llama.cpp hy4 build (deepseek41 + draft-dspark).
# House regimen: canonical pp512/tg128 + streamed depth ladder, DSpark head on/off,
# accept proof. Quality legs gate on decode>10 t/s @2K (house rule).
# Args: $1=mode(headon|headoff) $2=port
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/dsv41-strix-head
BIN=/home/caimlas/lcpp-hy4-build/bin
MDIR=/home/caimlas/models/dsv41-flash
M="$MDIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf"
DRAFT="$MDIR/DeepSeek-V4.1-Flash-1214-DSpark.gguf"
MODE="${1:-headon}"; PORT="${2:-18281}"
NCPU=${NCPU:-40}
PY=python3
[ -x /home/caimlas/photon/venv/bin/python ] && PY=/home/caimlas/photon/venv/bin/python
mkdir -p $RUN
echo "=== PREFLIGHT $(date -u +%FT%TZ) host=$(hostname -s) mode=$MODE port=$PORT ncpu=$NCPU"
free -g | head -2

# ---- gate: download lane finished (all shards sha-ok) ----
for i in $(seq 1 480); do
  [ -f "$MDIR/.lane-ready" ] && break
  pgrep -f 'dsv41_dl_bor[g]' >/dev/null || setsid nohup bash /home/caimlas/dsv41_dl_borg.sh >/dev/null 2>&1 &
  echo "GATE_WAIT $i $(date -u +%FT%TZ) $(du -sh $MDIR 2>/dev/null | cut -f1)"
  sleep 60
done
[ -f "$MDIR/.lane-ready" ] || { echo DOWNLOAD_TIMEOUT; tail -5 "$MDIR/dl.log"; exit 1; }
grep -q ALL_SHA_OK "$MDIR/dl.log" || { echo NO_SHA_OK; exit 1; }
echo GATE_OK $(date -u +%FT%TZ)

pgrep -f "lcpp-hy4-build/bin/llama-serv[e]r" && { echo FOREIGN_SERVER - abort; exit 3; }
SVPID=""
cleanup() { [ -n "${SVPID:-}" ] && kill $SVPID 2>/dev/null; sleep 2; pkill -f "lcpp-hy4-build/bin/llama-serv[e]r" 2>/dev/null; echo CLEANUP_DONE; }
trap cleanup EXIT

serve() { # $1=port, rest=extra args
  local port=$1; shift
  local ncpu=$NCPU
  for attempt in 1 2 3; do
    HIP_VISIBLE_DEVICES=1 $BIN/llama-server -m $M \
      --host 127.0.0.1 --port $port -ngl 99 --n-cpu-moe $ncpu -fa on -c 140000 -np 1 --fit off \
      --jinja --no-webui --metrics \
      --load-mode mmap --lazy-mode on \
      "$@" > $RUN/server_${port}_$MODE.log 2>&1 &
    SVPID=$!
    for i in $(seq 1 600); do
      kill -0 $SVPID 2>/dev/null || break
      H=$(curl -s -m 3 http://127.0.0.1:$port/health 2>/dev/null)
      echo "$H" | grep -q '"ok"' && { echo "SERVER_READY $port pid=$SVPID polls=$i"; return 0; }
      sleep 4
    done
    echo "SERVER_FAIL attempt=$attempt ncpu=$ncpu"; tail -12 $RUN/server_${port}_$MODE.log
    kill $SVPID 2>/dev/null; wait $SVPID 2>/dev/null; SVPID=""
    if grep -qiE "alloc|out of memory" $RUN/server_${port}_$MODE.log; then
      # higher n-cpu-moe = more expert layers stay in evictable mmap RAM (page-cache
      # streamed from SSD) instead of pinned GPU buffers; hy4 finding was 40 fits at
      # 135GB, this build is 223GB so push toward all-layers-CPU on OOM.
      [ "$ncpu" -lt 64 ] && ncpu=$((ncpu+8)) || return 1
    else
      return 1
    fi
  done
  return 1
}
stop() { kill $SVPID 2>/dev/null; wait $SVPID 2>/dev/null; SVPID=""; sleep 8; }

HEADARGS=()
[ "$MODE" = headon ] && HEADARGS=(--spec-type draft-dspark --spec-draft-model "$DRAFT" --spec-draft-n-max 4)

# ---------- Leg 0: smoke ----------
echo "=== SMOKE $MODE"
serve $PORT "${HEADARGS[@]}" || { echo SMOKE_FAIL; exit 5; }
curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count from 1 to 30, one per line."}],"max_tokens":64,"temperature":0}' | head -c 700; echo
[ "$MODE" = headon ] && grep -a "draft acceptance" $RUN/server_${PORT}_$MODE.log | tail -3
# gate: canonical decode must clear 10 t/s for quality legs later; measured below regardless
stop

# ---------- Leg 1: streamed ladder ----------
echo "=== LEG1 ladder $MODE $(date -u +%FT%TZ)"
serve $PORT "${HEADARGS[@]}" || exit 7
$PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe_v2.py $PORT "dsv41-$MODE" 2048,16384 $RUN/ladder_${MODE}_early.json --reps 2 || echo PROBE_PARTIAL
  LEG_FAILED=1
P131=99999
if [ -f $RUN/ladder_${MODE}_early.json ]; then
P131=$($PY - <<EOF
import json
d=json.load(open("$RUN/ladder_${MODE}_early.json"))
t=[r["ttft_s"] for r in d["runs"] if r.get("ctx")==16384 and r.get("ttft_s")]
print(int((sum(t)/len(t))*8*1.15) if t else 99999)
EOF
) || P131=99999
fi
echo "PROJ_131K_prefill_s=$P131"
if [ "$P131" -lt 2400 ]; then
  $PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe_v2.py $PORT "dsv41-$MODE" 131072 $RUN/ladder_${MODE}_131k.json --reps 1 || echo PROBE131_PARTIAL
else
  echo "SKIP_131K projection ${P131}s > 2400s/leg"
fi
[ "$MODE" = headon ] && grep -a "draft acceptance" $RUN/server_${PORT}_$MODE.log | tail -20 > $RUN/accept_headon.log
cp $RUN/ladder_${MODE}_early.json $RUN/ladder_$MODE.json 2>/dev/null
[ -f $RUN/ladder_${MODE}_131k.json ] && $PY - <<EOF
import json
a=json.load(open("$RUN/ladder_$MODE.json")); b=json.load(open("$RUN/ladder_${MODE}_131k.json"))
a["runs"] += b["runs"]; json.dump(a,open("$RUN/ladder_$MODE.json","w"),indent=1)
EOF
DECODE2K=$($PY - <<EOF
import json
d=json.load(open("$RUN/ladder_$MODE.json"))
v=[r["decode_tok_s"] for r in d["runs"] if r.get("ctx")==2048 and r.get("decode_tok_s")]
print(round(max(v),2) if v else 0)
EOF
)
echo "DECODE_2K=$DECODE2K"
stop

# ---------- Leg 2: canonical llama-bench (head-off semantics; no spec flags) ----------
if [ "$MODE" = headoff ]; then
  echo "=== LEG2 canonical llama-bench $(date -u +%FT%TZ)"
  NCPU_CANON=$NCPU $BIN/llama-bench -m $M -ngl 99 --n-cpu-moe $NCPU -fa on -p 512 -n 128 -r 2 \
    -o json -o - > $RUN/llama_bench_ctl.json 2> $RUN/llama_bench_ctl.err || echo BENCH_FAIL
  tail -2 $RUN/llama_bench_ctl.err
  # ---------- Leg 3: q8_0 KV + FA probe (brief: try -cache-type-k q8_0, FA on) ----------
  echo "=== LEG3 q8kv probe $(date -u +%FT%TZ)"
  serve $PORT -cache-type-k q8_0 || echo Q8KV_SERVE_FAIL
  $PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe_v2.py $PORT "dsv41-q8kv" 2048,16384 $RUN/ladder_q8kv.json --reps 1 || echo PROBE_PARTIAL
  LEG_FAILED=1
  stop
fi

free -g | head -2
echo "JOB_DSV41_${MODE}_DONE $(date -u +%FT%TZ) DECODE_2K=$DECODE2K"
ls -la $RUN

[ -n "$LEG_FAILED" ] && { echo LANE_ABORT_PARTIAL; exit 4; }
exit 0
