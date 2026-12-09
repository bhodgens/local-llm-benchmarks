#!/usr/bin/env bash
# WS62 chain - PRE-STAGED, do not launch until protocol step 1-2 are done
# (fix/loop-lora merged, socrates binaries rebuilt + smoke shows 'loop lora:' line).
# Arms per ws62-reladder-protocol.md. Idempotent: skips arms whose -v2.json exists.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/ws62
G=~/bench-venv/bin/python
mkdir -p "$R"
PORT=46301

grade () { # $1=tag
  [ -f "$R/ws62-$1-v2.json" ] && { echo "SKIP graded $1"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/ws62-$1-raw.jsonl" \
     --qids $S/lcb-harness/easy75.json --tag "ws62-$1" \
     --out "$R/ws62-$1-v2.json" >> "$R/chain.out" 2>&1 \
     && echo "$(date '+%F %T') GRADED $1" >> "$R/chain.out"
}

arm () { # $1=tag $2=model $3=passes $4=mtp $5=seed $6=lora
  local t=$1
  [ -f "$R/ws62-$t-v2.json" ] && { echo "SKIP $t"; return; }
  echo "$(date '+%F %T') ARM START $t $2 T=$3 mtp=$4 seed=$5 lora=$6" >> "$R/chain.out"
  python3 $S/ws62_cell.py "$PORT" "$t" "$2" "$3" "$4" "$5" 0 "$6" >> "$R/chain.out" 2>&1
  local rc=$?
  PORT=$((PORT+1))
  if [ $rc -ne 0 ]; then
    echo "$(date '+%F %T') ARM FAILED $t rc=$rc (VOID if proof missing) - continuing" >> "$R/chain.out"
    return 1
  fi
  grade "$t"
}

arm W1-van-s42-off     ship 1 off 42 off   # LoRA-off control at T=1 (reproduces ws59 domain)
arm W2-T1-lora         ship 1 off 42 on
arm W3-T2-lora         ship 2 off 42 on
arm W4-T3-lora         ship 3 off 42 on
arm W5-T3mtp-lora      ship 3 on  42 on
arm W6-T3-lora-s43     ship 3 off 43 on    # seed noise, LoRA-on
arm W7-T3-loraoff      ship 3 off 42 off   # same-run A/B anchor vs W4
arm W8-T2-loraoff      ship 2 off 42 off   # anchor vs W3
echo "$(date '+%F %T') CHAIN DONE" >> "$R/chain.out"
