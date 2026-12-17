#!/bin/bash
# jobd wrapper: Strata PR#9651 PHOTON tok/s probes under a GPU lease.
# Usage: job_photon_strata.sh <stock|armed> [ctxs]   (ctxs default full ladder;
# "2048" = decode-only rerun: SPEED leg runs regardless of ctx list.
# NOTE: never "VAR=x script" prefix form in jobd commands — jobd splits argv and
# executes only the first token (silent exit-0 no-op, jobs 299-301 evidence).
set -e
N="${1:-stock}"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
CFG=/home/caimlas/llm-benchmarks/lanes/strata-photon-$N.json
# armed leg: wait for the .hfp adapter download to finish (jobd has no file gate)
case "$N" in *armed*) ARMED=1 ;; *) ARMED=0 ;; esac
if [ "$ARMED" = "1" ]; then
  A=/ssd/llms/photon-inkling/photon_qwen4_adapter_v3.hfp
  while [ ! -f "$A" ]; do echo "[wait] adapter $A"; sleep 30; done
  sleep 5
fi
PORT=$(/home/caimlas/bench-venv/bin/python -c "import json;print(json.load(open('$CFG'))['port'])")
# card target: lanes ending -3090 pin the 3090 by NAME, else V100. Fail fast if
# jobd leased a different card (349 lesson: silent override collides w/ holder).
case "$N" in
  *-3090) WANTGPU="RTX 3090" ;;
  *)      WANTGPU="Tesla" ;;
esac
WANT=$(gpu_index "$WANTGPU")
GOT="${CUDA_VISIBLE_DEVICES:-}"
if [ -n "$GOT" ] && [ "$GOT" != "$WANT" ]; then
  echo "LEASE_MISMATCH: jobd gave idx $GOT but lane needs $WANTGPU (idx $WANT)" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$WANT"
# jobd exec env has bare python3 WITHOUT jinja2 (428/429 SERVER_DIED; the harness
# imports serve.frontend->jinja2 at module load). bench-venv has it.
export PHOTON_ENGINE="/home/caimlas/bench-venv/bin/python -m serve.server"
export PHOTON_ARGS="$(/home/caimlas/bench-venv/bin/python -c "import json;print(json.dumps(['--engine','strata','--config','$CFG']))")"
export PHOTON_PORT=$PORT
export PHOTON_CWD=/ssd/builds/photon/strata-pr/terminal
export PHOTON_CTXS=${2:-12288,131072,262144}
# unique per-run engine log: shared names got overwritten and destroyed the
# armed-arm proof for job 253 (adapter load line lost).
RUNLOG=/tmp/photon_strata_${N}_$(date +%s).log
export PHOTON_LOG=$RUNLOG
export PYTHONPATH=/ssd/builds/photon/strata-pr/terminal
cd /ssd/builds/photon/strata-pr/terminal
export PHOTON_HEALTH_OUT=$RUNLOG.health.json
python3 /home/caimlas/llm-benchmarks/scripts/photon_probe.py
# gate: armed runs MUST show photon.enabled in THIS run's /health capture
# (serve.server reads it back from the engine's spawn args; the harness prints
# no adapter line at INFO level, so log-grep gates false-fail — 331 evidence).
if [ "$ARMED" = "1" ]; then
  if ! grep -q '"enabled": true' "$RUNLOG.health.json" 2>/dev/null; then
    echo "ARM_GATE_FAIL: photon not enabled in $RUNLOG.health.json — numbers invalid"
    exit 1
  fi
  echo "ARM_GATE_OK $(head -c 200 "$RUNLOG.health.json" | tr '\n' ' ')"
fi
