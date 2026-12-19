#!/usr/bin/env bash
# jobd iGPU (gfx1151) job on borg: Muse Glimmer 1.5-30B llama.cpp HIP master lane.
# Arms: head-OFF control + DFlash-2 head-ON; streamed cold ladder 512/2K/16K/64K/131K(+262K attempt).
# Prefill at depth = priority: never cut prefill rungs, cut decode reps.
set -uo pipefail
B=/home/caimlas/builds/glimmer-strix-hip/bin
M=/home/caimlas/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
D=/home/caimlas/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
PY=/home/caimlas/photon/venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
OUT=/home/caimlas/glimmer-igpu-out
PORT=18275
mkdir -p $OUT
NO_PROXY="127.0.0.1,localhost"; export NO_PROXY no_proxy=127.0.0.1,localhost
export HIP_VISIBLE_DEVICES=1
IGPU_OK=0
for i in 1 2 3; do rocminfo 2>/dev/null | grep -q gfx1151 && { IGPU_OK=1; break; }; sleep 5; done
[ "$IGPU_OK" = 1 ] || echo "IGPU_PROBE_WARN: gfx1151 not listed by rocminfo x3 (jobd leased card1 anyway)"
# iGPU exclusivity: clear any leftover lane containers/processes
sudo -n podman rm -f ernie55_qlane ernie55_lane 2>/dev/null || true
pgrep -f "builds/glimmer-strix-hip/bin/llama-serv[e]r" >/dev/null && { echo STRAY_SERVER; exit 2; }
[ -x "$B/llama-server" ] || { echo "WAIT_BUILD $(date -u +%T)"; for i in $(seq 1 60); do sleep 60; [ -x "$B/llama-server" ] && break; done; }
[ -x "$B/llama-server" ] || { echo NO_BUILD; exit 3; }
[ -s "$M" ] || { echo "WAIT_PACK $(date -u +%T)"; for i in $(seq 1 60); do sleep 60; [ -f /home/caimlas/glimmer_stage_done.txt ] && break; done; }
[ -s "$M" ] || { echo NO_PACK; exit 3; }
cleanup() { [ -n "${SRV:-}" ] && kill $SRV 2>/dev/null; sleep 3; pkill -9 -f "builds/glimmer-strix-hip/bin/llama-serv[e]r" 2>/dev/null; echo CLEANUP_DONE; }
trap cleanup EXIT

BASE=(-m "$M" -ngl 99 -fa on --jinja -c 270336 --port $PORT --host 127.0.0.1 \
  --cache-type-k f16 --cache-type-v f16 --fit off \
  --chat-template-kwargs '{"reasoning_effort":"low"}')
run_ladder() { # $1 tag
  local tag=$1
  "$B/llama-server" "${BASE[@]}" $2 > "$OUT/server_$tag.log" 2>&1 &
  SRV=$!
  local READY=0
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"' && { READY=1; break; }; sleep 3; done
  [ $READY -eq 1 ] || { echo "SERVER_NOT_UP $tag"; tail -25 "$OUT/server_$tag.log"; kill $SRV; SRV=""; return 1; }
  # KV allocation evidence (report datum)
  grep -iE "KV|cache.*size|buffer" "$OUT/server_$tag.log" | head -8 > "$OUT/kv_alloc_$tag.txt" || true
  free -g | awk 'NR==2{print "MEMAVAIL_after_load="$7"G"}' | tee -a "$OUT/kv_alloc_$tag.txt"
  $PY $PROBE $PORT "glimmer-igpu-$tag" 512,2048,16384 "$OUT/ladder_${tag}_short.json" --reps 2 2>&1 | tee "$OUT/ladder_${tag}_short.out"
  $PY $PROBE $PORT "glimmer-igpu-$tag-64k" 65536 "$OUT/ladder_${tag}_64k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_64k.out"
  $PY $PROBE $PORT "glimmer-igpu-$tag-131k" 131072 "$OUT/ladder_${tag}_131k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_131k.out"
  # 262K attempt: projection guard <=3600s expected prefill
  $PY $PROBE $PORT "glimmer-igpu-$tag-262k" 261120 "$OUT/ladder_${tag}_262k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_262k.out"
  # canonical pp512/tg128
  "$B/llama-bench" -m "$M" -ngl 99 -fa 1 $3 -p 512 -n 128 -r 2 -o json > "$OUT/llama_bench_$tag.json" 2> "$OUT/llama_bench_$tag.err" || echo "BENCH_$tag rc=$?"
  grep -iE "accept|draft" "$OUT/server_$tag.log" | tail -12 > "$OUT/accept_$tag.log" || true
  kill $SRV 2>/dev/null; SRV=""; sleep 5
}
echo "=== ARM head-off $(date -u +%FT%TZ)"
run_ladder headoff "" "" || echo HEADOFF_FAIL
echo "=== ARM head-on $(date -u +%FT%TZ)"
run_ladder headon "--model-draft $D --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999" "--model-draft $D --spec-type draft-dflash --spec-draft-n-max 15" || echo HEADON_FAIL
$PY - <<'EOF'
import json, glob
for f in sorted(glob.glob("/home/caimlas/glimmer-igpu-out/ladder_*.json")):
    try:
        d = json.load(open(f))
        for r in d.get("runs", []):
            print(f.split('/')[-1], r.get("ctx"), "pp", r.get("prefill_tps"), "dec", r.get("decode_tps"), "ttft", r.get("ttft_s"))
    except Exception as e:
        print(f, "ERR", e)
EOF
echo GLIMMER_IGPU_DONE $(date -u +%FT%TZ)
