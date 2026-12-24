#!/bin/bash
# usage: launch.sh <BIN> <PASSES> <GPU> <PORT> [extra-env as trailing CMD]
BIN=$1
PASSES=$2
GPU=$3
PORT=$4
shift 4
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
LOG=/home/caimlas/llm-benchmarks/results/loopmatrix/repro-T${PASSES}-g${GPU}-p${PORT}.log
mkdir -p /home/caimlas/llm-benchmarks/results/loopmatrix
rm -f "$LOG"
env CUDA_VISIBLE_DEVICES=$GPU LLAMA_LOOPED_PASSES=$PASSES LLAMA_LOOPED_DISABLE_LORA=1 \
  "$@" \
  $BIN -m $MODEL -ngl 999 -fa on -c 16384 --parallel 1 --jinja -lv 5 --metrics \
  --host 127.0.0.1 --port $PORT >"$LOG" 2>&1
