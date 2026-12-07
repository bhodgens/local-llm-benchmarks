#!/bin/bash
# ws58 A2-A5 sequential chain: wait for each prior arm, then run the next
R=$HOME/llm-benchmarks/results/ws58
P=$HOME/llm-benchmarks/scripts/ws58_cell.py
PY=$HOME/bench-venv/bin/python
wait_done () { # $1=driver.out name stem
  while true; do
    if grep -q "WS58-DONE $1" $R/ws58-$1-driver.out 2>/dev/null; then echo "chain: $1 done $(date +%H:%M)"; return 0; fi
    if ! pgrep -f "ws58_cell.py" >/dev/null 2>&1; then
      sleep 10
      grep -q "WS58-DONE $1" $R/ws58-$1-driver.out 2>/dev/null && return 0
      echo "chain: $1 process gone without DONE marker $(date +%H:%M)"; return 1
    fi
    sleep 15
  done
}
wait_done A1-van-s42
$PY $P 4612 A2-T3mtp-s42 ship 3 on 42 > $R/ws58-A2-driver.out 2>&1
wait_done A2-T3mtp-s42
$PY $P 4613 A3-T2-s42 ship 2 off 42 > $R/ws58-A3-driver.out 2>&1
wait_done A3-T2-s42
$PY $P 4614 A4-van-s43 van 1 off 43 > $R/ws58-A4-driver.out 2>&1
wait_done A4-van-s43
$PY $P 4615 A5-T3mtp-s43 ship 3 on 43 > $R/ws58-A5-driver.out 2>&1
echo "chain: ALL DONE $(date)"
