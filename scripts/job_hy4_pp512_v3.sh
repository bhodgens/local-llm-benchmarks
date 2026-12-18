#!/usr/bin/env bash
# jobd GPU (borg gfx1151): canonical llama-bench pp512/tg128 head-off for Hy4 IQ2_AH.
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/hy4-strix-head
BIN=/home/caimlas/lcpp-hy4-build/bin
M=/home/caimlas/hy4-models/angelslim/Hy4-flash-IQ2_AH-00001-of-00002.gguf
mkdir -p $RUN
HIP_VISIBLE_DEVICES=1 $BIN/llama-bench -m $M -ngl 99 --n-cpu-moe 40 -fa 1 -p 512 -n 128 -r 2 -o json \
  --load-mode mmap --lazy-mode on > $RUN/llama_bench_ctl.json 2> $RUN/llama_bench_ctl.err
echo "RC=$?"
head -c 800 $RUN/llama_bench_ctl.json; echo
tail -3 $RUN/llama_bench_ctl.err
