#!/usr/bin/env bash
# WS72+WS75 combined quality chain on cb8e20715. Idempotent: skips arms whose -v2.json exists.
# SET A ws72: {T1,T3} x {think-on, think-off} medium-40.
# SET B ws75: {T1,T3} x budget{2048,4096} medium-40 (think-on, hard cap server-side).
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/ws72
G=~/bench-venv/bin/python
BIN=/home/caimlas/git/posmask-eval/build/bin/llama-cli
QIDS=$S/lcb-harness/medium40.json
mkdir -p "$R"

co () { echo "$(date "+%F %T") $*" >> "$R/chain.out"; }

co "CHAIN START pid=$$ owner=looping-ws72 binary-commit-target=cb8e20715"

# ---- build-done wait: binary must report cb8e20715 ----
for i in $(seq 1 360); do
  v=$($BIN --version 2>&1 | grep -o "commit [0-9a-f]*" | awk '{print $2}')
  case "$v" in cb8e20715*) co "BUILD OK version line: $($BIN --version 2>&1 | head -1)"; break;; esac
  co "build wait $i: commit=$v"; sleep 10
done
v=$($BIN --version 2>&1 | grep -o "commit [0-9a-f]*" | awk '{print $2}')
[ "${v:0:9}" = "cb8e20715" ] || { co "CHAIN ABORT: binary not cb8e20715 (got $v)"; exit 1; }

# ---- GPU0 free gate: foreign MiB < 9000 (standing tenants qtts+rumble ~6.2G), load < 12 ----
for i in $(seq 1 72); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  load=$(cut -d" " -f1 /proc/loadavg)
  ok=$(awk -v u="$used" -v l="$load" 'BEGIN{print (u<9000 && l<12) ? 1 : 0}')
  [ "$ok" = "1" ] && { co "GPU GATE OK used=${used}MiB load=$load"; break; }
  co "GPU gate wait $i: used=${used}MiB load=$load"; sleep 300
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
load=$(cut -d" " -f1 /proc/loadavg)
ok=$(awk -v u="$used" -v l="$load" 'BEGIN{print (u<9000 && l<12) ? 1 : 0}')
[ "$ok" = "1" ] || { co "CHAIN ABORT: GPU gate never cleared used=${used}MiB load=$load"; exit 1; }

grade () { # $1=tag
  [ -f "$R/ws72-$1-v2.json" ] && { co "SKIP graded $1"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/ws72-$1-raw.jsonl" \
     --qids $QIDS --tag "ws72-$1" \
     --out "$R/ws72-$1-v2.json" >> "$R/chain.out" 2>&1 \
     && co "GRADED $1 pass=$(grep -o '"pass": *[0-9]*' "$R/ws72-$1-v2.json" | head -1)"
}

arm () { # $1=tag $2=passes $3=think $4=budget $5=port
  local t=$1
  [ -f "$R/ws72-$t-v2.json" ] && { co "SKIP $t (graded)"; return; }
  co "ARM START $t T=$2 think=$3 budget=$4 port=$5"
  python3 $S/ws72_cell.py "$5" "$t" "$2" "$3" "$4" 0 >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    co "ARM VOID/FAILED $t rc=$rc - stopping THIS arm only, chain continues"
    return 1
  fi
  co "ARM DONE $t"
  grade "$t"
}

# T1 arms first (fast), then T3.
arm A1-T1-thinkon   1 on  -1 46801
arm A2-T1-thinkoff  1 off -1 46802
arm B1-T1-b2048     1 on  2048 46803
arm B2-T1-b4096     1 on  4096 46804
arm A3-T3-thinkon   3 on  -1 46805
arm A4-T3-thinkoff  3 off -1 46806
arm B3-T3-b2048     3 on  2048 46807
arm B4-T3-b4096     3 on  4096 46808

co "CHAIN DONE"
echo "$(date +%s) CHAIN_EXIT_OK" >> "$R/chain.out"
