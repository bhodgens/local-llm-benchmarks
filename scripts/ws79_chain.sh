#!/usr/bin/env bash
# WS79 thinking-budget sweep on cb8e20715. Clone of ws72_chain.sh + ws79h fix
# (max_tokens 24576 / -c 32768 so budgets >=6144 actually bind; the ws72
# 8192-wall made high budgets silent no-ops vs free arm).
# Arms (T=1, think-on, medium-40 unless noted), HIGH END FIRST per owner:
#   C8192  budget 8192  s42   (24576-wall)
#   C12288 budget 12288 s42
#   C10240 budget 10240 s42
#   C3072  budget 3072  s42   (8192-wall ok, below binding)
#   C1024  budget 1024  s42
#   E1     budget 4096  s43   (winner seed-replicate)
#   E2     easy75 budget 4096 s42 (vs ws62 T1 baseline 70/75)
# b6144 covered by ws79h H1 arm (owner). Existing: b2048=30, b4096=37, free=28, off=33.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/ws79
G=~/bench-venv/bin/python
BIN=/home/caimlas/git/posmask-eval/build/bin/llama-cli
QM=$S/lcb-harness/medium40.json
QE=$S/lcb-harness/easy75.json
mkdir -p "$R"

co () { echo "$(date "+%F %T") $*" >> "$R/chain.out"; }

co "CHAIN START pid=$$ owner=looping-ws79 binary-commit-target=cb8e20715"

for i in $(seq 1 60); do
  v=$($BIN --version 2>&1 | grep -o "commit [0-9a-f]*" | awk "{print \$2}")
  case "$v" in cb8e20715*) co "BUILD OK version line: $($BIN --version 2>&1 | head -1)"; break;; esac
  co "build wait $i: commit=$v"; sleep 10
done
v=$($BIN --version 2>&1 | grep -o "commit [0-9a-f]*" | awk "{print \$2}")
[ "${v:0:9}" = "cb8e20715" ] || { co "CHAIN ABORT: binary not cb8e20715 (got $v)"; exit 1; }

# GPU gate: standing tenants <9000MiB + load <12 + looping-ws79h H1 arm finished
for i in $(seq 1 96); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  load=$(cut -d" " -f1 /proc/loadavg)
  h1=$(pgrep -f ws79h_cell | head -1)
  ok=$(awk -v u="$used" -v l="$load" -v h="$h1" "BEGIN{print (u<9000 && l<12 && h==\"\") ? 1 : 0}")
  [ "$ok" = "1" ] && { co "GPU GATE OK used=${used}MiB load=$load H1-clear"; break; }
  co "GPU gate wait $i: used=${used}MiB load=$load h1pid=${h1:-none}"; sleep 300
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
load=$(cut -d" " -f1 /proc/loadavg)
h1=$(pgrep -f ws79h_cell | head -1)
ok=$(awk -v u="$used" -v l="$load" -v h="$h1" "BEGIN{print (u<9000 && l<12 && h==\"\") ? 1 : 0}")
[ "$ok" = "1" ] || { co "CHAIN ABORT: GPU gate never cleared used=${used}MiB load=$load h1=${h1:-none}"; exit 1; }

grade () { # $1=tag $2=qids-file
  [ -f "$R/ws79-$1-v2.json" ] && { co "SKIP graded $1"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/ws79-$1-raw.jsonl" \
     --qids "$2" --tag "ws79-$1" \
     --out "$R/ws79-$1-v2.json" >> "$R/chain.out" 2>&1 \
     && co "GRADED $1 pass=$(grep -o '\"pass\": *[0-9]*' "$R/ws79-$1-v2.json" | head -1)"
}

arm () { # $1=tag $2=budget $3=seed $4=port $5=dataset
  local t=$1 qf=$QE
  [ "$5" = "medium40" ] && qf=$QM
  [ -f "$R/ws79-$t-v2.json" ] && { co "SKIP $t (graded)"; return; }
  co "ARM START $t budget=$2 seed=$3 port=$4 dataset=$5"
  python3 $S/ws79_cell.py "$4" "$t" 1 on "$2" "$3" "$5" 0 >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    co "ARM VOID/FAILED $t rc=$rc - stopping THIS arm only, chain continues"
    return 1
  fi
  co "ARM DONE $t"
  grade "$t" "$qf"
}

arm C8192-b8192      8192  42 46810 medium40
arm C12288-b12288    12288 42 46818 medium40
arm C10240-b10240    10240 42 46819 medium40
arm C3072-b3072      3072  42 46814 medium40
arm C1024-b1024      1024  42 46815 medium40
arm E1-b4096-s43     4096  43 46816 medium40
arm E2-easy75-b4096  4096  42 46817 easy75

co "CHAIN DONE"
echo "$(date +%s) CHAIN_EXIT_OK" >> "$R/chain.out"
