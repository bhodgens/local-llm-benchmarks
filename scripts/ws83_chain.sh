#!/usr/bin/env bash
# WS83 adaptive-stop calibration pilot (issue #42 v0 @c09e31ea2).
# 3 arms, medium40 T=1 s42, ceiling --reasoning-budget 8192, thresholds 0.5/0.7/0.3
# (minrun 256 / run 3 = code defaults). QUEUES BEHIND the ws79 chain: hard gate =
# ws79_chain.sh gone + no build/bin/llama-server procs + GPU0 <9000MiB, then each
# cell still does the foreign-llama pause-15min-x4 etiquette.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/ws83
G=~/bench-venv/bin/python
BIN=/home/caimlas/git/posmask-eval/build/bin/llama-server
QM=$S/lcb-harness/medium40.json
mkdir -p "$R"
co () { echo "$(date "+%F %T") $*" >> "$R/chain.out"; }

co "WS83 CHAIN START pid=$$ owner=looping-ws83 (subagent lane)"

# wait for ws79 chain to exit (max 12h)
for i in $(seq 1 144); do
  pgrep -f "ws79_chain.sh" >/dev/null || { co "ws79 chain gone (poll $i)"; break; }
  sleep 300
done
pgrep -f "ws79_chain.sh" >/dev/null && { co "WS83 ABORT: ws79 chain still alive after 12h"; exit 1; }

# binary must be c09e31ea2
for i in $(seq 1 60); do
  v=$($BIN --version 2>&1 | grep -o "commit [0-9a-f]*" | awk "{print \$2}")
  case "$v" in c09e31ea2*) co "BUILD OK $($BIN --version 2>&1 | head -1)"; break;; esac
  co "build wait $i: commit=$v"; sleep 60
done
v=$($BIN --version 2>&1 | grep -o "commit [0-9a-f]*" | awk "{print \$2}")
[ "${v:0:9}" = "c09e31ea2" ] || { co "WS83 ABORT: binary not c09e31ea2 (got $v)"; exit 1; }

# GPU gate
for i in $(seq 1 96); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  other=$(pgrep -f "build/bin/llama-server" | head -1)
  ok=$(awk -v u="$used" -v o="$other" "BEGIN{print (u<9000 && o==\"\") ? 1 : 0}")
  [ "$ok" = "1" ] && { co "GPU GATE OK used=${used}MiB"; break; }
  co "GPU gate wait $i: used=${used}MiB other=${other:-none}"; sleep 300
done

grade () {
  [ -f "$R/ws83-$1-v2.json" ] && { co "SKIP graded $1"; return; }
  $G $S/lcb-harness/lcb_grade.py --raw "$R/ws83-$1-raw.jsonl" \
     --qids "$QM" --tag "ws83-$1" \
     --out "$R/ws83-$1-v2.json" >> "$R/chain.out" 2>&1 \
     && co "GRADED $1 pass=$(grep -o '\"pass\": *[0-9]*' "$R/ws83-$1-v2.json" | head -1)"
}

arm () { # $1=tag $2=threshold $3=port
  [ -f "$R/ws83-$1-v2.json" ] && { co "SKIP $1 (graded)"; return; }
  co "ARM START $1 adaptive=$2 port=$3"
  python3 $S/ws83_cell.py "$3" "$1" "$2" 42 >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then co "ARM VOID/FAILED $1 rc=$rc - stopping THIS arm only"; return 1; fi
  # early-fire sweep: any cell tok<256 => suspect adaptive fired pre-minrun
  local early=$(python3 -c "
import json
rows=[json.loads(l) for l in open('$R/ws83-$1.jsonl')]
print(sum(1 for r in rows if r['tok']<256))")
  co "ARM DONE $1 early_fire_cells_lt256tok=$early"
  grade "$1"
}

arm A51-adapt05 0.5 46831
arm A52-adapt07 0.7 46832
arm A53-adapt03 0.3 46833

co "CHAIN DONE"
echo "$(date +%s) WS83_CHAIN_EXIT_OK" >> "$R/chain.out"
