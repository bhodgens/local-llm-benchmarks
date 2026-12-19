#!/bin/bash
# jobd wrapper: Muse Glimmer 1.5-30B house speed regimen on socrates RTX 3090.
# Lanes: glimmer-3090-headon / glimmer-3090-headoff (hy4_depth_probe ladder),
# plus canonical llama-bench pp512/tg128 leg.
# Run INSIDE a jobd lease on tag model:3090 (CUDA_VISIBLE_DEVICES set by broker).
set -uo pipefail
N="${1:?lane: glimmer-3090-headon|glimmer-3090-headoff|glimmer-3090-bench}"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
B=/ssd/builds/glimmer-src/build/bin
M=/ssd/llms/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
D=/ssd/llms/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
PY=/home/caimlas/bench-venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
OUT=/home/caimlas/llm-benchmarks/results/muse-glimmer-15-3090
mkdir -p "$OUT"
cleanup() { [ -n "${SRV:-}" ] && kill $SRV 2>/dev/null; sleep 2; pkill -f "glimmer-src/build/bin/llama-serv[e]r" 2>/dev/null; echo CLEANUP_DONE; }
trap cleanup EXIT

IDX=$(gpu_index "RTX 3090"); GOT="${CUDA_VISIBLE_DEVICES:-}"
if [ -n "$GOT" ] && [ "$GOT" != "$IDX" ]; then echo "LEASE_MISMATCH: jobd gave $GOT want 3090 idx $IDX" >&2; exit 1; fi
export CUDA_VISIBLE_DEVICES="$IDX"; echo "[pin] 3090 -> idx $IDX"

BASE_ARGS=(-m "$M" -ngl 99 -fa on --jinja -c 135168 --port 18330 --host 127.0.0.1 \
  --cache-type-k f16 --cache-type-v f16 \
  --chat-template-kwargs '{"reasoning_effort":"low"}')
case "$N" in
  glimmer-3090-headon)
    "$B/llama-server" "${BASE_ARGS[@]}" --model-draft "$D" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 > "$OUT/server_headon.log" 2>&1 &
    ;;
  glimmer-3090-headoff)
    "$B/llama-server" "${BASE_ARGS[@]}" > "$OUT/server_headoff.log" 2>&1 &
    ;;
  glimmer-3090-bench)
    "$B/llama-bench" -m "$M" -ngl 99 -fa 1 -p 512 -n 128 -r 2 -o json > "$OUT/llama_bench_nohdr.json" 2> "$OUT/llama_bench.err"
    echo "PP512_TG128_BENCH rc=$?"
    "$B/llama-bench" -m "$M" -ngl 99 -fa 1 --model-draft "$D" --spec-type draft-dflash --spec-draft-n-max 15 -p 512 -n 128 -r 2 -o json > "$OUT/llama_bench_draft.json" 2> "$OUT/llama_bench_draft.err"
    echo "PP512_TG128_BENCH_DRAFT rc=$?"
    exit 0
    ;;
  *) echo unknown lane; exit 1;;
esac
SRV=$!
READY=0
for i in $(seq 1 240); do
  curl -s -m 3 http://127.0.0.1:18330/health 2>/dev/null | grep -q '"ok"' && { READY=1; break; }
  sleep 3
done
echo "READY=$READY after ${i} polls"
[ $READY -eq 1 ] || { echo SERVER_NOT_UP; tail -30 "$OUT/server_${N#glimmer-3090-}.log"; exit 4; }
"$PY" "$PROBE" 18330 "$N" 512,2048,16384,131072 "$OUT/${N}_ladder.json" --reps 2
RC=$?
echo "LADDER rc=$RC"
# capture spec/accept evidence from server log
grep -i -E "spec|accept|draft" "$OUT/server_${N#glimmer-3090-}.log" | tail -25
exit $RC
