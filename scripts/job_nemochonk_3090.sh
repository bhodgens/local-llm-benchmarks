#!/bin/bash
# NemoChonk-Nano-95B-A7B day-0 lane: 3090 24GB, strata-nemochonk sm_86 build.
# House protocol: MTP on/off canonical + streamed ladder; LCB/tau2 later if decode sane.
# Args: $1=mode(mtp|plain)  $2=port
set -uo pipefail
export PATH="/home/caimlas/.local/bin:$PATH"
NO_PROXY_ALL="127.0.0.1,localhost,::1"
export NO_PROXY="$NO_PROXY_ALL" no_proxy="$NO_PROXY_ALL"

MODEL=/ssd/llms/nemochonk-nano
BIN=/ssd/builds/nemo-build/strata-nemochonk
RUN=/home/caimlas/llm-benchmarks/results/nemochonk-3090
PORT="${2:-18310}"
MODE="${1:-mtp}"
LOGS=/tmp/coding-bench/logs
mkdir -p "$RUN" "$LOGS"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
IDX=$(gpu_index "RTX 3090"); GOT="${CUDA_VISIBLE_DEVICES:-}"
[ -n "$GOT" ] && [ "$GOT" != "$IDX" ] && { echo "LEASE_MISMATCH got=$GOT want=$IDX"; exit 1; }
export CUDA_VISIBLE_DEVICES="$IDX"
echo "[pin] 3090 idx $IDX mode=$MODE port=$PORT"
nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$IDX"

echo "=== BENCH $MODE $(date -u +%FT%TZ)"
BARGS=(--model "$MODEL" --gpus 1 --promote 3 --ctx 8192 --bench --pp 512,2048,4096 --tg 128 --repeats 2)
[ "$MODE" = mtp ] && BARGS+=(--mtp 1 --mtp-depth 3)
"$BIN" "${BARGS[@]}" < /dev/null > "$RUN/bench_${MODE}.out" 2> "$RUN/bench_${MODE}.log" || echo BENCH_FAIL
grep -aE "^\||tok/s" "$RUN/bench_${MODE}.out" | head -8
cat "$RUN/bench_${MODE}.out" >> "$RUN/bench_${MODE}.json" 2>/dev/null
mv "$RUN/bench_${MODE}.out" "$RUN/bench_${MODE}.md" 2>/dev/null
tail -6 "$RUN/bench_${MODE}.log"
echo "NEMO_${MODE}_DONE $(date -u +%FT%TZ)"
