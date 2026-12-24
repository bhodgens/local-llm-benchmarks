#!/usr/bin/env bash
# gh33 chain: wait for GPU2 clear before each cell
set -u
for arm in A-base:1:-1:0 B-budget1024:1:1024:0 D-budget256:1:256:0 C-bias:1:-1:-4.0 C2-budget1024-bias:1:1024:-4.0; do
  IFS=: read -r tag p b bias <<< "$arm"
  # wait up to 90 min for GPU2 to be free
  for i in $(seq 1 180); do
    used=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    if [ "${used:-99999}" -lt 500 ]; then break; fi
    echo "$(date +%T) GPU2 busy (${used}MiB) - waiting"
    sleep 30
  done
  echo "$(date +%T) launching $tag (gpu used=${used}MiB)"
  python3 ~/llm-benchmarks/scripts/gh33_cell.py "$tag" "$p" "$b" "$bias" 2 || echo "CELL $tag FAILED rc=$?"
done
echo ALL-DONE
