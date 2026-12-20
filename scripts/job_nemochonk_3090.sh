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

ARGS=(--model "$MODEL" --gpus 1 --promote 3 --serve)
[ "$MODE" = mtp ] && ARGS+=(--mtp 1 --mtp-depth 3)
echo "=== BOOT $MODE $(date -u +%FT%TZ)"
"$BIN" "${ARGS[@]}" > "$LOGS/nemo_${MODE}_serve.log" 2>&1 &
SPID=$!
for i in $(seq 1 120); do
  kill -0 $SPID 2>/dev/null || { echo SERVE_DIED; tail -30 "$LOGS/nemo_${MODE}_serve.log"; exit 3; }
  sleep 5
done
READY=$(grep -a "^READY" "$LOGS/nemo_${MODE}_serve.log" | tail -1)
[ -n "$READY" ] || { echo NO_READY; tail -20 "$LOGS/nemo_${MODE}_serve.log"; kill $SPID; exit 4; }
echo "$READY"
grep -a "INFO" "$LOGS/nemo_${MODE}_serve.log" | tail -5

# ---- canonical bench (built-in): --bench --pp 512,2048,4096 --tg 128 --repeats 2 ----
# serve mode uses stdin/stdout protocol; bench requires dedicated run. Do a separate bench exec:
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; sleep 5

BARGS=(--model "$MODEL" --gpus 1 --promote 3 --ctx 8192 --bench --pp 512,2048,4096 --tg 128 --repeats 2)
[ "$MODE" = mtp ] && BARGS+=(--mtp 1 --mtp-depth 3)
echo "=== BENCH $MODE $(date -u +%FT%TZ)"
"$BIN" "${BARGS[@]}" > "$RUN/bench_${MODE}.json" 2> "$RUN/bench_${MODE}.log" || echo BENCH_FAIL
tail -20 "$RUN/bench_${MODE}.log"
ls -la "$RUN"
echo "NEMO_${MODE}_DONE $(date -u +%FT%TZ)"
