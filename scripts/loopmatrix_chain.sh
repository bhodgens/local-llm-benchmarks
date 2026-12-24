#!/usr/bin/env bash
# loopmatrix chain: loop-on/off (T1/T2/T3) x MTP off, loop-lora disabled.
# Two-stream GPU0+GPU1. Self-contained driver at loopmatrix_cell.py.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/loopmatrix
G=~/bench-venv/bin/python
mkdir -p "$R"
QIDS=$S/lcb-harness/medium40.json

used1=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null)
echo "$(date "+%F %T") launch GPU0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null)MiB GPU1=${used1}MiB" >> "$R/chain.out"

grade () {
  local t=$1
  [ -f "$R/lm-$t-v2.json" ] && { echo "SKIP grade $t" >> "$R/chain.out"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/lm-$t-raw.jsonl" \
     --qids $QIDS --tag "lm-$t" --out "$R/lm-$t-v2.json" >> "$R/chain.out" 2>&1 \
     && echo "$(date "+%F %T") GRADED $t" >> "$R/chain.out"
}

arm () {
  local t=$1 passes=$2 port=$3 gpu=$4
  [ -f "$R/lm-$t-v2.json" ] && { echo "SKIP $t" >> "$R/chain.out"; return; }
  echo "$(date "+%F %T") ARM $t T=$passes mtp=off port=$port gpu=$gpu" >> "$R/chain.out"
  python3 $S/loopmatrix_cell.py "$port" "$t" "$passes" off "$gpu" >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date "+%F %T") ARM FAILED $t rc=$rc" >> "$R/chain.out"
    return 1
  fi
  grade "$t"
}

if [ "${used1:-999}" -lt 500 ]; then
  echo "$(date "+%F %T") TWO-STREAM" >> "$R/chain.out"
  ( arm T1-loraoff 1 46501 0 ) &
  P0=$!
  ( arm T2-loraoff 2 46511 1 ) &
  P1=$!
  wait $P0; wait $P1
  arm T3-loraoff 3 46502 0
else
  echo "$(date "+%F %T") SERIAL GPU0" >> "$R/chain.out"
  arm T1-loraoff 1 46501 0
  arm T2-loraoff 2 46502 0
  arm T3-loraoff 3 46503 0
fi
echo "$(date "+%F %T") CHAIN DONE" >> "$R/chain.out"
