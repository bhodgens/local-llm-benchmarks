#!/usr/bin/env bash
# jobd R9700 (gfx1201) job on borg: Muse Glimmer 1.5 llama.cpp SWA-KV build
# (llama.cpp PR #35154 head e09483c). Stops prod (flashnext/paiton), restores at end.
# Arms: head-OFF + DFlash head-ON; canonical + streamed ladder; SWA-KV variant arms.
set -uo pipefail
B=/home/caimlas/builds/glimmer-swa-hip/bin
M=/home/caimlas/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
D=/home/caimlas/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
PY=/home/caimlas/photon/venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
OUT=/home/caimlas/glimmer-r9700-out
PORT=18276
mkdir -p $OUT
NO_PROXY="127.0.0.1,localhost"; export NO_PROXY no_proxy=127.0.0.1,localhost
export HIP_VISIBLE_DEVICES=0
[ -x "$B/llama-server" ] || { echo "WAIT_SWA_BUILD $(date -u +%T)"; for i in $(seq 1 90); do sleep 60; [ -x "$B/llama-server" ] && break; done; }
[ -x "$B/llama-server" ] || { echo NO_BUILD; exit 3; }
[ -s "$M" ] || { echo NO_PACK; exit 3; }
# prod stop (authorized by parent queue). flashnext unit is BROKEN (references missing
# /root/strata-0211 path, crash-loops) -> do NOT start it on restore; paiton-qwen4 only.
sudo -n systemctl stop flashnext paiton-qwen4 2>/dev/null || true
sudo -n podman stop paiton 2>/dev/null || true
sleep 5
restore_prod() {
  pkill -9 -f "builds/glimmer-swa-hip/bin/llama-serv[e]r" 2>/dev/null
  sudo -n systemctl restart paiton-qwen4 2>/dev/null || sudo -n systemctl start paiton-qwen4 2>/dev/null || true
  for i in $(seq 1 40); do
    sleep 30
    curl -s -m 15 http://127.0.0.1:8090/v1/models 2>/dev/null | grep -q qwen4 && { echo PAITON_RESTORED polls=$i; return 0; }
  done
  echo PAITON_RESTORE_FAIL
}
trap restore_prod EXIT
cleanup_srv() { [ -n "${SRV:-}" ] && kill $SRV 2>/dev/null; sleep 3; }

$B/llama-server --help 2>&1 | grep -q cache-type-k-swa && SWA=1 || SWA=0
echo "PR35154_FLAGS_PRESENT=$SWA"

run_arm() { # $1 tag  $2 extra-server-flags  $3 extra-bench-flags
  local tag="$1" extra="${2:-}" benchx="${3:-}"
  "$B/llama-server" -m "$M" -ngl 99 -fa on --jinja -c 135168 --port $PORT --host 127.0.0.1 \
    --cache-type-k f16 --cache-type-v f16 $extra > "$OUT/server_$tag.log" 2>&1 &
  SRV=$!
  local READY=0
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"' && { READY=1; break; }; sleep 3; done
  [ $READY -eq 1 ] || { echo "SERVER_NOT_UP $tag"; tail -25 "$OUT/server_$tag.log"; cleanup_srv; SRV=""; return 1; }
  grep -iE "KV|cache.*size|buffer" "$OUT/server_$tag.log" | head -8 > "$OUT/kv_alloc_$tag.txt" || true
  sudo -n amd-smi metric --usage 2>/dev/null | grep -iE "vram" | head -3 >> "$OUT/kv_alloc_$tag.txt" || true
  $PY $PROBE $PORT "glimmer-r9700-$tag" 512,2048,16384 "$OUT/ladder_${tag}_short.json" --reps 2 2>&1 | tee "$OUT/ladder_${tag}_short.out"
  $PY $PROBE $PORT "glimmer-r9700-$tag-64k" 65536 "$OUT/ladder_${tag}_64k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_64k.out"
  $PY $PROBE $PORT "glimmer-r9700-$tag-131k" 131072 "$OUT/ladder_${tag}_131k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_131k.out"
  $PY $PROBE $PORT "glimmer-r9700-$tag-262k" 261120 "$OUT/ladder_${tag}_262k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_262k.out"
  $B/llama-bench -m "$M" -ngl 99 -fa 1 $3 -p 512 -n 128 -r 2 -o json > "$OUT/llama_bench_$tag.json" 2> "$OUT/llama_bench_$tag.err" || echo "BENCH_$tag rc=$?"
  grep -iE "accept|draft" "$OUT/server_$tag.log" | tail -12 > "$OUT/accept_$tag.log" || true
  cleanup_srv; SRV=""
}
DRAFT="--model-draft $D --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999"
echo "=== head-off $(date -u +%FT%TZ)";  run_arm headoff "" "" || echo HEADOFF_FAIL
echo "=== head-on $(date -u +%FT%TZ)";   run_arm headon "$DRAFT" "--model-draft $D --spec-type draft-dflash --spec-draft-n-max 15" || echo HEADON_FAIL
if [ "$SWA" = 1 ]; then
  echo "=== head-off swa-kv q8 $(date -u +%FT%TZ)"
  run_arm headoff-swa "--cache-type-k-swa q8_0 --cache-type-v-swa q8_0" "" || echo SWA_HEADOFF_FAIL
  echo "=== head-on swa-kv q8 $(date -u +%FT%TZ)"
  run_arm headon-swa "--cache-type-k-swa q8_0 --cache-type-v-swa q8_0 $DRAFT" "" || echo SWA_HEADON_FAIL
fi
echo GLIMMER_R9700_DONE $(date -u +%FT%TZ)
