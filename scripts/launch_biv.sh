#!/bin/bash
# launch_biv.sh <BIN> <PASSES> <GPU> <PORT>
# sets GGML_CUDA_BATCH_INVARIANT=1 (forces one-col -> PT on NVIDIA)
BIN=$1; PASSES=$2; GPU=$3; PORT=$4
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
LOG=/home/caimlas/llm-benchmarks/results/loopmatrix/biv-T${PASSES}-g${GPU}-p${PORT}.log
mkdir -p /home/caimlas/llm-benchmarks/results/loopmatrix && rm -f "$LOG"
env CUDA_VISIBLE_DEVICES=$GPU LLAMA_LOOPED_PASSES=$PASSES LLAMA_LOOPED_DISABLE_LORA=1 \
  GGML_CUDA_BATCH_INVARIANT=1 \
  $BIN -m $MODEL -ngl 999 -fa on -c 16384 --parallel 1 --jinja -lv 4 --metrics \
  --host 127.0.0.1 --port $PORT >"$LOG" 2>&1
