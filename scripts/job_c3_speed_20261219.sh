#!/bin/bash
# jobd wrapper: Nemotron-Labs-Cascade-3-30B-A3B house speed regimen on socrates.
# Lanes: c3-<card>-ladder | c3-<card>-bench. No native head exists (verified 2026-12-19:
# zero head tensors in index, no nvidia Eagle3/DFlash/MTP companion in org listing) —
# head-ON leg documented-skipped, head-OFF control = the only lane.
# Run INSIDE a jobd lease (model:3090 or model:v100; CUDA_VISIBLE_DEVICES set by broker).
set -uo pipefail
N="${1:?lane: c3-3090-ladder|c3-3090-bench|c3-v100-ladder|c3-v100-bench}"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
B=/home/caimlas/git/llama.cpp-c3/build/bin
M=/ssd/llms/cascade-3/gguf/cascade-3-q4_k_m.gguf
[ "${C3_PACK:-}" = "q8" ] && M=/ssd/llms/cascade-3/gguf/cascade-3-q8_0.gguf
PY=/home/caimlas/bench-venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
OUT=/home/caimlas/llm-benchmarks/results/cascade-3
mkdir -p "$OUT"
PORT=18340
CARD="RTX 3090"; case "$N" in *v100*) CARD="Tesla PG500-216"; PORT=18341;; esac
SPILL=(); [ "$CARD" = "RTX 3090" ] && SPILL=(--n-cpu-moe 45)  # 24.5GB Q4_K_M > 24GB: MoE expert spill
if curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "PORT_BUSY $PORT (another lane's server)"; exit 5; fi
cleanup() { [ -n "${SRV:-}" ] && kill $SRV 2>/dev/null; sleep 2; if kill -0 ${SRV:-0} 2>/dev/null; then kill -9 $SRV 2>/dev/null; fi; echo CLEANUP_DONE; }
trap cleanup EXIT

IDX=$(gpu_index "$CARD"); GOT="${CUDA_VISIBLE_DEVICES:-}"
if [ -n "$GOT" ] && [ "$GOT" != "$IDX" ]; then echo "LEASE_MISMATCH: jobd gave $GOT want $CARD idx $IDX" >&2; exit 1; fi
export CUDA_VISIBLE_DEVICES="$IDX"; echo "[pin] $CARD -> idx $IDX"

if [[ "$N" == *-bench ]]; then
  # canonical pp512/tg128, house shape
  "$B/llama-bench" -m "$M" -ngl 99 -fa 1 "${SPILL[@]}" -p 512 -n 128 -r 2 -o json > "$OUT/${N}_bench.json" 2> "$OUT/${N}_bench.err"
  echo "PP512_TG128_BENCH rc=$?"
  exit 0
fi

# ladder lane: server cold-unique-filler depth probe 512/2K/16K (131K projected >40min on
# Volta for a 30B MoE dequant path -> documented skip unless 3090 headroom allows)
LADDER="512,2048,16384"
[ "${C3_FULL_CTX:-0}" = "1" ] && LADDER="512,2048,16384,131072"
CTX=16384; [ "${C3_FULL_CTX:-0}" = "1" ] && CTX=135168
"$B/llama-server" -m "$M" -ngl 99 -fa on --jinja -c $CTX --port $PORT --host 127.0.0.1 \
  "${SPILL[@]}" \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --reasoning off \
  > "$OUT/server_${N}.log" 2>&1 &
SRV=$!
READY=0
for i in $(seq 1 240); do
  curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"' && { READY=1; break; }
  sleep 3
done
echo "READY=$READY after ${i} polls"
[ $READY -eq 1 ] || { echo SERVER_NOT_UP; tail -30 "$OUT/server_${N}.log"; exit 4; }
"$PY" "$PROBE" $PORT "$N" "$LADDER" "$OUT/${N}_ladder.json" --reps 2
RC=$?
echo "LADDER rc=$RC"
exit $RC
