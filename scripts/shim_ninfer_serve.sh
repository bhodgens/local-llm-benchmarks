#!/bin/bash
# shim: lane_generic llama-server argv -> NInfer 0.19.0 build-v100 (positional .ninfer artifact).
# Head policy: DSpark ON (lossless — Nov-26 greedy byte-equality gate PASS). NINFER_SPEC=off -> plain.
set -e
PORT=18150
CTX=32768
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2;;
    --ctx-size) CTX="$2"; shift 2;;
    *) shift;;
  esac
done
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
export CUDA_VISIBLE_DEVICES=$(gpu_index "Tesla")
SERVE=/home/caimlas/ninfer-3090/build-v100/apps/ninfer-serve
MODEL=/home/caimlas/ninfer-3090/scripts/models/inkling2-mini-q8.ninfer
ARGS=("$SERVE" "$MODEL" --model-id "${NINFER_MODELID:-local/ninfer-inkling-v100}" \
      --port "$PORT" --host 127.0.0.1 --max-context "$CTX")
if [ "${NINFER_SPEC:-on}" != "off" ]; then
  ARGS+=(--spec dspark --draft-tokens 4)
fi
# Anti-ramble (model-dependent): --reasoning-loop stops thinking runaways via loop
# detection. NOT available on Inkling-2 (warmup FATAL: "Inkling-2 has no reasoning-loop
# guard" — job 716); leave unset there and fix on the request side (effort=low).
if [ -n "${NINFER_REASONING_LOOP:-}" ]; then
  ARGS+=(--reasoning-loop "$NINFER_REASONING_LOOP")
fi
# Server-side thinking default for requests that state no reasoning_effort.
# Quality/agent legs want NINFER_REASONING=none (Inkling defaults to xhigh ->
# 24K-token thinking runaways; see 2026-12-18 job 641 forensics).
# This build spells "none" as --no-thinking; --reasoning-effort takes
# minimal..max only.
if [ "${NINFER_REASONING:-}" = "none" ]; then
  ARGS+=(--no-thinking)
elif [ -n "${NINFER_REASONING:-}" ]; then
  ARGS+=(--reasoning-effort "$NINFER_REASONING")
fi
exec "${ARGS[@]}" </dev/null
