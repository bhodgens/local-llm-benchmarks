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
exec "${ARGS[@]}" </dev/null
