#!/bin/bash
# shim: accept llama-server-style argv from lane_generic, launch qwen4_fast serve.py.
# real config comes from Q4F_ARGS env (JSON array).
PORT=18120
CTX=32768
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2;;
    --ctx-size) CTX="$2"; shift 2;;
    *) shift;;
  esac
done
MODE=${Q4F_MODE:-nospec}
# MUST use bench-venv python: system python3 (hermes toolchain) lacks `tokenizers`,
# and serve.py dies at load_qwen4_tokenizer (jobs 332/339 "engine rc=-9" signature).
exec /home/caimlas/bench-venv/bin/python /ssd/builds/qwen4_fast/tools/serve.py \
  --models-dir /ssd/llms/qwen4-fast --track iq3_xxs \
  --iq-model /ssd/llms/qwen4-fast/iq3_xxs/qwen4_iq.q4iq \
  --max-seq "$CTX" --kv int4 --mode "$MODE" \
  --port "$PORT" --host 127.0.0.1
