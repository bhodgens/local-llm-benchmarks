#!/usr/bin/env bash
# jobd 3060 lane (socrates): NVIDIA Nemotron-Labs Dory2.0-4B BF16 (looped GDP, 256K ctx,
# released 12-22) on llama.cpp PR #32766 build. Tweet-origin request (KamaleshAI 2136743443863081050).
# Legs: boot check + k-arms speed ladder (k = inference loop count, the compute knob).
# Quality (LCB+tau2) chained separately once serve is proven.
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/dory2-3060
BIN=/home/caimlas/git/lcpp-dory-wt/build128/bin
M=/home/caimlas/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
P=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe_v2.py
PY=/home/caimlas/bench-venv/bin/python
[ -x "$PY" ] || PY=python3
PORT=8178
mkdir -p "$RUN"
[ -x "$BIN/llama-server" ] || { echo ENGINE_MISSING; exit 4; }
[ -f "$M" ] || { echo MODEL_MISSING; exit 4; }
free -g | sed -n 2p
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed -n 3p

for K in 1 2 4; do
  CUDA_VISIBLE_DEVICES=2 $BIN/llama-server -m $M -ngl 99 -c 24576 --host 127.0.0.1 --port $PORT -fa on --temp 0 \
    --override-kv "dory2.num_loops=int:$K" >$RUN/serve_k$K.log 2>&1 &
  local_pid=$!
  ok=0
  for i in $(seq 1 90); do
    curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && { ok=1; break; }
    sleep 4
  done
  if [ $ok = 0 ]; then echo BOOT_FAIL k=$K; kill $local_pid 2>/dev/null; continue; fi
  echo READY k=$K
  timeout 3000 $PY $P $PORT k$K 512,2048,16384 $RUN/ladder_k$K.json 2>&1 | tee $RUN/ladder_k$K.txt | tail -5
  kill $local_pid 2>/dev/null; sleep 8
done
echo LANE_DONE $(date -u +%FT%TZ)
