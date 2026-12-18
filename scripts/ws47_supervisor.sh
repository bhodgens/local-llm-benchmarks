#!/bin/bash
# WS47 supervisor: run ws47 cells strictly in llama-idle GPU windows on socrates GPU0.
# Protocol: before EVERY launch check pgrep -x llama-cli / llama-server; busy -> sleep 240.
# Each server run <= 14 min then yield (cells are resumable). Preempt if another
# llama process appears. Kills ONLY its own driver pid + /tmp/ws47-<tag>.pid server.
set -u
SC=/home/caimlas/llm-benchmarks/scripts
RES=/home/caimlas/llm-benchmarks/results
BV=/home/caimlas/bench-venv/bin/python
SUP="$RES/ws47-supervisor.log"
END=$(( $(date +%s) + 4800 ))
CELLS=("T2faBI 2 18231" "T3faBI 3 18232")

log() { echo "[$(date -u +%H:%M:%S)] $*" >> "$SUP"; }

for spec in "${CELLS[@]}"; do
  set -- $spec; TAG=$1; T=$2; PORT=$3
  while :; do
    [ "$(date +%s)" -gt "$END" ] && { log "DEADLINE reached, aborting"; exit 2; }
    grep -q "WS47-DONE $TAG" "$RES/ws47-$TAG-driver.out" 2>/dev/null && break
    if pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null; then
      sleep 240; continue
    fi
    log "window open -> launch $TAG"
    rm -f "/tmp/ws47-$TAG.pid"
    setsid nohup python3 "$SC/ws47_cell.py" "$T" "$PORT" "$TAG" --curve \
        > "$RES/ws47-$TAG-driver.out" 2>&1 < /dev/null &
    CPID=$!
    START=$(date +%s)
    while :; do
      sleep 30
      grep -q "WS47-DONE $TAG" "$RES/ws47-$TAG-driver.out" 2>/dev/null && break
      kill -0 "$CPID" 2>/dev/null || { log "driver $TAG exited (crash?) - will resume next window"; break; }
      EL=$(( $(date +%s) - START ))
      if [ "$EL" -gt 840 ]; then
        log "yield $TAG at ${EL}s (14-min cap)"
        break
      fi
      MYPID=$(cat "/tmp/ws47-$TAG.pid" 2>/dev/null || true)
      if [ -n "$MYPID" ]; then
        for p in $(pgrep -x llama-server) $(pgrep -x llama-cli); do
          [ "$p" != "$MYPID" ] && { log "preempt $TAG by foreign pid $p"; break 2; }
        done
      fi
    done
    MYPID=$(cat "/tmp/ws47-$TAG.pid" 2>/dev/null || true)
    [ -n "$MYPID" ] && kill -TERM "$MYPID" 2>/dev/null
    kill -TERM "$CPID" 2>/dev/null
    sleep 10
  done
  if grep -q "WS47-DONE $TAG" "$RES/ws47-$TAG-driver.out" 2>/dev/null; then
    log "$TAG matrix done -> grading (CPU-only)"
    setsid nohup "$BV" "$SC/ws47_grade.py" "$TAG" > "$RES/ws47-$TAG-grade.log" 2>&1 < /dev/null &
    GPID=$!
    while kill -0 "$GPID" 2>/dev/null; do sleep 20; done
    log "grade $TAG finished: $(tail -1 "$RES/ws47-$TAG-grade.log" | tr -d "\n")"
  fi
done
log "SUPERVISOR ALLDONE"
# acceptance curves after both cells done
python3 "$SC/ws35_curve.py" "$RES/ws47-T2faBI-server.log" --json "$RES/ws47-T2faBI-curve.json" > "$RES/ws47-T2faBI-curve.out" 2>&1
python3 "$SC/ws35_curve.py" "$RES/ws47-T3faBI-server.log" --json "$RES/ws47-T3faBI-curve.json" > "$RES/ws47-T3faBI-curve.out" 2>&1
log "CURVES DONE"
