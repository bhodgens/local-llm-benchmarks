#!/bin/bash
# shim: lane_generic llama-server argv -> qwengine-serve (strict model-id engine).
PORT=18160
CTX=32768
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2;;
    --ctx-size) CTX="$2"; shift 2;;
    *) shift;;
  esac
done
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
export CUDA_VISIBLE_DEVICES=$(gpu_index "RTX 3090")
MD=/ssd/llms/qwen4-nvfp4-abliterated
exec /ssd/builds/qwengine/build-install/apps/qwengine-serve \
  --model-dir "$MD" --dflash-dir "$MD/dflash2" --ctx "$CTX" \
  --model-id "local/qwengine-qwen4-3090" \
  --prefill-chunk 2048 --kv k8v8 --no-vision --port "$PORT" --host 127.0.0.1
