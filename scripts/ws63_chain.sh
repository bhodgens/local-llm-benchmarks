#!/usr/bin/env bash
# WS63 medium-40 decisive ladder. Idempotent: skips arms whose -v2.json exists.
# GPU choice re-checked at launch: GPU1 usable only if used < 500 MiB.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/ws63
G=~/bench-venv/bin/python
mkdir -p "$R"
QIDS=$S/lcb-harness/medium40.json

used1=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
echo "$(date "+%F %T") launch probe: GPU0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)MiB GPU1=${used1}MiB load=$(cut -d" " -f1 /proc/loadavg)" >> "$R/chain.out"

grade () { # $1=tag
  [ -f "$R/ws63-$1-v2.json" ] && { echo "SKIP graded $1" >> "$R/chain.out"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/ws63-$1-raw.jsonl" \
     --qids $QIDS --tag "ws63-$1" \
     --out "$R/ws63-$1-v2.json" >> "$R/chain.out" 2>&1 \
     && echo "$(date "+%F %T") GRADED $1" >> "$R/chain.out"
}

arm () { # $1=tag $2=passes $3=lora $4=port $5=gpu
  local t=$1
  [ -f "$R/ws63-$t-v2.json" ] && { echo "$(date "+%F %T") SKIP $t" >> "$R/chain.out"; return; }
  echo "$(date "+%F %T") ARM START $t ship T=$2 lora=$3 port=$4 gpu=$5" >> "$R/chain.out"
  python3 $S/ws63_cell.py "$4" "$t" ship "$2" off 42 "$5" "$3" >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date "+%F %T") ARM FAILED $t rc=$rc (VOID if proof missing) - continuing" >> "$R/chain.out"
    return 1
  fi
  echo "$(date "+%F %T") ARM DONE $t" >> "$R/chain.out"
  grade "$t"
}

if [ "$used1" -lt 500 ]; then
  echo "$(date "+%F %T") TWO-STREAM: X1/X2 GPU0, X3/X4 GPU1" >> "$R/chain.out"
  ( arm X1-T1-loraoff 1 off 46401 0; arm X2-T3-lora 3 on 46402 0 ) &
  P0=$!
  ( arm X3-T2-lora 2 on 46411 1; arm X4-T3-loraoff 3 off 46412 1 ) &
  P1=$!
  wait $P0; wait $P1
else
  echo "$(date "+%F %T") SERIAL GPU0 (GPU1 busy ${used1}MiB)" >> "$R/chain.out"
  arm X1-T1-loraoff 1 off 46401 0
  arm X2-T3-lora 3 on 46402 0
  arm X3-T2-lora 2 on 46403 0
  arm X4-T3-loraoff 3 off 46404 0
fi
echo "$(date "+%F %T") CHAIN DONE" >> "$R/chain.out"
