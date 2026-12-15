#!/bin/bash
# jobd wrapper: Strata PR#9651 PHOTON tok/s probes under a GPU lease.
# Usage: job_photon_strata.sh <stock|armed> [ctxs]   (ctxs default full ladder;
# "2048" = decode-only rerun: SPEED leg runs regardless of ctx list.
# NOTE: never "VAR=x script" prefix form in jobd commands — jobd splits argv and
# executes only the first token (silent exit-0 no-op, jobs 299-301 evidence).
set -e
N="${1:-stock}"
CFG=/home/caimlas/llm-benchmarks/lanes/strata-photon-$N.json
# armed leg: wait for the .hfp adapter download to finish (jobd has no file gate)
if [ "$N" = "armed" ]; then
  A=/ssd/llms/photon-inkling/photon_qwen4_adapter_v3.hfp
  while [ ! -f "$A" ]; do echo "[wait] adapter $A"; sleep 30; done
  sleep 5
fi
PORT=$(python3 -c "import json;print(json.load(open('$CFG'))['port'])")
export PHOTON_ENGINE="python3 -m serve.server"
export PHOTON_ARGS="$(python3 -c "import json;print(json.dumps(['--engine','strata','--config','$CFG']))")"
export PHOTON_PORT=$PORT
export PHOTON_CWD=/ssd/builds/photon/strata-pr/terminal
export PHOTON_CTXS=${2:-12288,131072,262144}
export PHOTON_LOG=/tmp/photon_strata_$N.log
export PYTHONPATH=/ssd/builds/photon/strata-pr/terminal
cd /ssd/builds/photon/strata-pr/terminal
exec python3 /home/caimlas/llm-benchmarks/scripts/photon_probe.py
