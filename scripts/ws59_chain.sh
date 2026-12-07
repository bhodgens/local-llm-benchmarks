#!/bin/bash
# WS59: 8-arm n=75 easy quality ladder on socrates.
# Self-logging, idempotent (skips already-graded arms, resumes partial arms),
# survives session death (run via nohup setsid). Re-launch to resume.
set -u
RES=/home/caimlas/llm-benchmarks/results/ws59
HV=/home/caimlas/llm-benchmarks/scripts/lcb-harness
PY=/home/caimlas/bench-venv/bin/python
DRIVER=/home/caimlas/llm-benchmarks/scripts/ws59_cell.py
OUT=$RES/chain.out
mkdir -p $RES

log(){ echo "[$(date '+%F %T')] $*" >> $OUT; }

wait_load(){
  # GPU etiquette: the 46-day host + a concurrent kvq-eval CUDA build keeps
  # 1-min load ~10; strict <2 would starve the chain forever. Gate at <8
  # (arm start only; generation itself is GPU-bound, not CPU-bound).
  while true; do
    L=$(awk '{print $1}' /proc/loadavg)
    if awk "BEGIN{exit !($L < 8.0)}"; then break; fi
    log "load $L >= 8, waiting 300s"
    sleep 300
  done
}

gpu_free(){ # $1=gpu index  $2=min MiB free
  local F
  F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null)
  [ -n "$F" ] && [ "$F" -ge "$2" ]
}

graded(){ [ -s "$RES/ws59-$1-v2.json" ]; }
complete(){ # jsonl has >=75 non-err cells
  local n m
  n=$(grep -c '"q"' "$RES/ws59-$1.jsonl" 2>/dev/null); n=${n:-0}
  m=$(grep -c '"err"' "$RES/ws59-$1.jsonl" 2>/dev/null); m=${m:-0}
  [ $((n - m)) -ge 75 ]
}

run_arm(){
  local TAG=$1 MODEL=$2 T=$3 MTP=$4 SEED=$5 PORT=$6 GPU=$7
  if graded "$TAG"; then log "$TAG already graded, skip"; return 0; fi
  wait_load
  if ! gpu_free "$GPU" 8000; then
    if [ "$GPU" = "1" ]; then
      log "$TAG: GPU1 lost headroom (foreign proc?) -> routing to GPU0"
      GPU=0
    fi
    while ! gpu_free 0 8000; do log "  waiting GPU0 headroom (need 8000MiB)"; sleep 300; done
  fi
  log "ARM START $TAG model=$MODEL T=$T mtp=$MTP seed=$SEED port=$PORT gpu=$GPU"
  # scrub partial-error cells so the driver regenerates only those
  if [ -f "$RES/ws59-$TAG.jsonl" ] && ! complete "$TAG"; then
    grep -v '"err"' "$RES/ws59-$TAG.jsonl" > "$RES/ws59-$TAG.jsonl.tmp" || true
    mv "$RES/ws59-$TAG.jsonl.tmp" "$RES/ws59-$TAG.jsonl"
    if [ -f "$RES/ws59-$TAG-raw.jsonl" ]; then
      grep -v '"err"' "$RES/ws59-$TAG-raw.jsonl" > "$RES/ws59-$TAG-raw.jsonl.tmp" || true
      mv "$RES/ws59-$TAG-raw.jsonl.tmp" "$RES/ws59-$TAG-raw.jsonl"
    fi
  fi
  $DRIVER $PORT $TAG $MODEL $T $MTP $SEED $GPU >> "$RES/ws59-$TAG-driver.out" 2>&1
  local rc=$?
  log "ARM END $TAG rc=$rc"
  if complete "$TAG"; then
    # lcb imports use relative file opens -> grader must run with cwd=LCB root
    ( cd ~/git/LiveCodeBench && $PY $HV/lcb_grade.py --tag "ws59-$TAG" \
      --raw "$RES/ws59-$TAG-raw.jsonl" --jsonl "$RES/ws59-$TAG.jsonl" \
      --qids $HV/easy75.json --out "$RES/ws59-$TAG-v2.json" ) >> $OUT 2>&1
    log "GRADED $TAG -> ws59-$TAG-v2.json (rc=$?)"
  else
    log "ARM $TAG INCOMPLETE (rc=$rc) - not graded; re-launch chain to resume"
  fi
}

log "=== CHAIN START (pid $$) ==="
# Concurrency decision at chain start: GPU1 needs >7.5GB free (6GB model + KV).
# Per-arm re-check at each launch protects against foreign servers appearing.
if gpu_free 1 7500; then
  log "GPU1 headroom OK at start -> interleaved 2-stream mode"
  ( for spec in "L1-van-s42 van 1 off 42 4621" "L3-T2-s42 ship 2 off 42 4623" \
                "L5-T2mtp-s42 ship 2 on 42 4625" "L7-van-s43 van 1 off 43 4627"; do
      run_arm $spec 0
    done ) >> $OUT 2>&1 &
  PA=$!
  ( for spec in "L2-T1-s42 ship 1 off 42 4622" "L4-T3-s42 ship 3 off 42 4624" \
                "L6-T3mtp-s42 ship 3 on 42 4626" "L8-T3mtp-s43 ship 3 on 43 4628"; do
      run_arm $spec 1
    done ) >> $OUT 2>&1 &
  PB=$!
  wait $PA $PB
else
  log "GPU1 tight at start -> serial mode on GPU0"
  for spec in "L1-van-s42 van 1 off 42 4621" "L2-T1-s42 ship 1 off 42 4622" \
              "L3-T2-s42 ship 2 off 42 4623" "L4-T3-s42 ship 3 off 42 4624" \
              "L5-T2mtp-s42 ship 2 on 42 4625" "L6-T3mtp-s42 ship 3 on 42 4626" \
              "L7-van-s43 van 1 off 43 4627" "L8-T3mtp-s43 ship 3 on 43 4628"; do
    run_arm $spec 0
  done
fi
log "CHAIN COMPLETE (8 arms attempted)"
touch $RES/CHAIN_DONE
