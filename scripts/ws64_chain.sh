#!/usr/bin/env bash
# WS64 chain: wait for ws63 to finish (GPU0 serial owner), then
# staged-MTP smoke + T=2/T=3 MTP tg + acceptance, LLAMA_MTP_STAGED on-vs-off.
# Idempotent: skips cells whose jsonl line exists. Serial GPU0 only.
set -uo pipefail
S=~/llm-benchmarks/scripts
R=~/llm-benchmarks/results/ws64
mkdir -p "$R"
G=~/bench-venv/bin/python

wait_ws63 () { # block until ws63 chain is done AND GPU0 free of foreign looped servers
  while pgrep -f 'ws63_chain.sh|ws63_cell.py' >/dev/null; do
    echo "$(date '+%F %T') ws63 still running, sleeping 300" >> "$R/chain.out"
    sleep 300
  done
  # guard: ws63 may have died mid-arm; require CHAIN DONE or give up wait after 24h
  if ! grep -q 'CHAIN DONE' ~/llm-benchmarks/results/ws63/chain.out 2>/dev/null; then
    echo "$(date '+%F %T') WARNING ws63 proc gone but no CHAIN DONE line - proceeding anyway" >> "$R/chain.out"
  fi
}

cell_done () { grep -q "\"tag\": \"$1\"" "$R/ws64-speed.jsonl" 2>/dev/null; }

cell () { # $1=tag $2=T $3=mtp $4=staged $5=port
  cell_done "$1" && { echo "$(date '+%F %T') SKIP $1" >> "$R/chain.out"; return; }
  echo "$(date '+%F %T') CELL START $1 T=$2 mtp=$3 staged=$4" >> "$R/chain.out"
  python3 $S/ws64_cell.py "$5" "$1" "$2" "$3" "$4" >> "$R/chain.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date '+%F %T') CELL FAILED $1 rc=$rc - continuing" >> "$R/chain.out"
    return 1
  fi
  $G $S/ws35_curve.py --json "$R/ws64-$1-curve.json" \
     "$R/ws64-$1-server.log" > "$R/ws64-$1-curve.out" 2>&1 \
    && echo "$(date '+%F %T') CURVE OK $1" >> "$R/chain.out"
  echo "$(date '+%F %T') CELL DONE $1" >> "$R/chain.out"
  sleep 6
}

echo "$(date '+%F %T') ws64 chain launched; GPU0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)MiB" >> "$R/chain.out"
wait_ws63
echo "$(date '+%F %T') ws63 done, starting smoke" >> "$R/chain.out"

# S0 smoke: staged route must work end-to-end (short, doubles as warm proof)
cell_done S0-smoke || {
  cell S0-smoke 3 on on 46501
}

# MTP arms: staged on-vs-off at T=2/T=3
cell T2-staged 2 on on 46502
cell T2-legacy 2 on off 46503
cell T3-staged 3 on on 46504
cell T3-legacy 3 on off 46505
# MTP-off baselines (tg denominator; curve leg is no-op without drafts)
cell T2-nomtp 2 off na 46506
cell T3-nomtp 3 off na 46507

echo "$(date '+%F %T') WS64 CHAIN DONE" >> "$R/chain.out"
