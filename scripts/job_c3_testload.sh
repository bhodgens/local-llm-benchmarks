#!/bin/bash
# jobd GPU test-load probe: does cascade-3 pack load + emit 1 token on this card?
# Usage: job_c3_testload.sh <pack: q4km|q8>   (run under lease; CUDA_VISIBLE_DEVICES from broker)
set -uo pipefail
PACK="${1:?q4km|q8}"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
B=/home/caimlas/git/llama.cpp-c3/build/bin
G=/ssd/llms/cascade-3/gguf
PY=/home/caimlas/bench-venv/bin/python
[ "$PACK" = q4km ] && M=$G/cascade-3-q4_k_m.gguf || M=$G/cascade-3-q8_0.gguf
CARD="unknown"; case "${CUDA_VISIBLE_DEVICES:-unset}" in 0) CARD="RTX 3090";; 1) CARD="Tesla PG500-216";; 2) CARD="RTX 3060";; esac
echo "[env] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-UNSET} nvidia=$(nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader 2>/dev/null | tr '\n' ';')"
NCPUMOE=0
CARDNAME="${2:-}"
if [ "$CARD" = "unknown" ]; then
  IDX=$(gpu_index "$CARDNAME"); [ -n "$IDX" ] && export CUDA_VISIBLE_DEVICES="$IDX" && CARD="$CARDNAME"
fi
if [ "$CARD" = "RTX 3090" ]; then NCPUMOE=45; fi   # 24GB: offload ~45 MoE layers regardless of pack
[ "$PACK" = q8 ] && NCPUMOE=70                      # 33.6GB pack needs deep expert spill
echo "[testload] card=$CARD idx=${CUDA_VISIBLE_DEVICES:-?} pack=$PACK n-cpu-moe=$NCPUMOE"
EXTRA=(); [ $NCPUMOE -gt 0 ] && EXTRA=(--n-cpu-moe $NCPUMOE)
timeout 900 "$B/llama-cli" -m "$M" -ngl 99 -fa on -c 8192 "${EXTRA[@]}" \
  -p "Reply with exactly: OK" -n 4 -st 2>&1 | tail -25
echo "TESTLOAD_RC=${PIPESTATUS[0]}"
