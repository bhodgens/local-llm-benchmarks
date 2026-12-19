#!/bin/bash
# jobd wrapper: Muse Glimmer 1.5-30B V100 (sm_70) speed-ladder secondary leg.
# Lanes: glimmer-v100-headon | glimmer-v100-headoff
set -uo pipefail
N="${1:?lane}"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
B=/ssd/builds/glimmer-src/build/bin
M=/ssd/llms/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
D=/ssd/llms/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
PY=/home/caimlas/bench-venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
OUT=/home/caimlas/llm-benchmarks/results/muse-glimmer-15-v100
mkdir -p "$OUT"
cleanup() { [ -n "${SRV:-}" ] && kill $SRV 2>/dev/null; sleep 2; pkill -f "glimmer-src/build/bin/llama-serv[e]r" 2>/dev/null; echo CLEANUP_DONE; }
trap cleanup EXIT
IDX=$(gpu_index "Tesla"); GOT="${CUDA_VISIBLE_DEVICES:-}"
[ -n "$GOT" ] && [ "$GOT" != "$IDX" ] && { echo "LEASE_MISMATCH got=$GOT want=$IDX"; exit 1; }
export CUDA_VISIBLE_DEVICES="$IDX"; echo "[pin] V100 idx $IDX"
TAG="${N#glimmer-v100-}"
BASE_ARGS=(-m "$M" -ngl 99 -fa on --jinja -c 33792 --port 18340 --host 127.0.0.1 \
  --chat-template-kwargs '{"reasoning_effort":"low"}')
case "$TAG" in
  headon)  "$B/llama-server" "${BASE_ARGS[@]}" --model-draft "$D" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 > "$OUT/server_headon.log" 2>&1 & ;;
  headoff) "$B/llama-server" "${BASE_ARGS[@]}" > "$OUT/server_headoff.log" 2>&1 & ;;
  *) echo unknown; exit 1;;
esac
SRV=$!
READY=0
for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:18340/health 2>/dev/null | grep -q '"ok"' && { READY=1; break; }; sleep 3; done
echo "READY=$READY after $i polls"
[ $READY -eq 1 ] || { echo SERVER_NOT_UP; tail -30 "$OUT/server_$TAG.log"; exit 4; }
"$PY" "$PROBE" 18340 "$N" 512,2048,16384 "$OUT/${N}_ladder.json" --reps 2
echo "LADDER rc=$?"
grep -i -E "accept|spec|draft" "$OUT/server_$TAG.log" | tail -12
exit 0
