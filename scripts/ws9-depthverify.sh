#!/bin/bash
# WS9 depth/omega proof. llama-server at default verbosity emits no llama-core
# INFO lines, so `looped graph passes = N` and `build_loopcd_hidden ... omega=`
# are proven here with llama-cli + -lv 4 on the SAME model binary and env var.
# Not a timed run: -lv 4 would skew timing, so these logs are proof only.
set -u
export CUDA_VISIBLE_DEVICES=0
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-cli
MODEL=/home/caimlas/models/looped-omega0.gguf
RES=/home/caimlas/llm-benchmarks/results
for T in 1 2 3; do
  LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa on -c 8192 \
      --temp 0 -n 8 -lv 4 -st \
      -p "def add(a, b):" \
      > "$RES/ws9-depthverify-T$T.log" 2>&1
  echo "T=$T passes: $(grep -o 'looped graph passes = [0-9]*' "$RES/ws9-depthverify-T$T.log" | tail -1)" \
       "| omega: $(grep -o 'omega=[0-9.]*' "$RES/ws9-depthverify-T$T.log" | tail -1)" \
       "| tg: $(grep -o 'eval time.*tokens per second' "$RES/ws9-depthverify-T$T.log" | tail -1)"
done
