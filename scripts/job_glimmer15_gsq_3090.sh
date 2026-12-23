#!/bin/bash
# Glimmer-1.5-30B GSQ-RCO IQ3_XXS, native sm_86 Strata engine (alesha-pro muse-glimmer15-sm86 fork) on 3090.
# Vendor README: 260,656-token prefill @ 11760 MiB no-draft; DFlash-2 Q4_K draft @ 14104 MiB.
# v2: SEQUENTIAL arms (24GB card cannot hold 12G nospec + 16G draft simultaneously);
#     probe argv fixed: <port> <tag> <ladder> <out>
set -x
SRCDIR=/home/caimlas/builds/glimmer15-sm86/engine/src/glimmer15
RUNNER=$SRCDIR/build/glimmer_runner
SERVE=$SRCDIR/glimmer_serve.py
M=/home/caimlas/models/glimmer15-gsq/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
D=/home/caimlas/models/glimmer15-gsq/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
MD=$SRCDIR
OUT=/home/caimlas/llm-benchmarks/results/glimmer15-gsq-3090
mkdir -p $OUT
cd $SRCDIR

cleanup() {
  pkill -f "glimmer_serve.py" 2>/dev/null
  pkill -f "glimmer_runner" 2>/dev/null
  sleep 2
  echo CLEANUP_DONE
}
trap cleanup EXIT

PY=/home/caimlas/bench-venv/bin/python
P=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py

wait_ready() { # port tries
  local port=$1
  for i in $(seq 1 120); do
    curl -s -m 3 http://127.0.0.1:$port/v1/models 2>/dev/null | grep -q id && return 0
    sleep 5
  done
  return 1
}

# ---- Pass 1: no-draft (vram 12G), ctx 262144 ----
$PY $SERVE serve --model-dir $MD --gguf $M --no-draft --max-ctx 262144 --vram-budget 12G \
  --runner $RUNNER --host 127.0.0.1 --port 18001 > $OUT/serve_nodraft.log 2>&1 &
S1=$!
wait_ready 18001 || { echo NODRAFT_BOOT_FAIL; exit 3; }
echo READY_NODRAFT
$PY $P 18001 glimmer15-gsq-nodraft 12288,131072,262144 $OUT/probe_nodraft.json 2>&1 | tee $OUT/probe_nodraft.txt
kill $S1 2>/dev/null; wait $S1 2>/dev/null
pkill -f "glimmer_runner" 2>/dev/null
sleep 5

# ---- Pass 2: DFlash-2 draft (vram 16G), ctx 262144 ----
$PY $SERVE serve --model-dir $MD --gguf $M --draft-gguf $D --max-ctx 262144 --vram-budget 16G \
  --runner $RUNNER --host 127.0.0.1 --port 18002 > $OUT/serve_draft.log 2>&1 &
S2=$!
wait_ready 18002 || { echo DRAFT_BOOT_FAIL; exit 3; }
echo READY_DRAFT
$PY $P 18002 glimmer15-gsq-draft 12288,131072,262144 $OUT/probe_draft.json 2>&1 | tee $OUT/probe_draft.txt

echo LANE_DONE
