#!/bin/bash
# jobd wrapper: qwen4_fast native CUDA engine (serve.py) tok/s probe under a 3060 lease.
# Usage: job_q4f.sh <nospec|hybrid>
set -e
N="${1:-hybrid}"
REPO=/ssd/builds/qwen4_fast
MODE=nospec; [ "$N" = "hybrid" ] && MODE=hybrid
export PHOTON_ENGINE="python3 $REPO/tools/serve.py"
export PHOTON_ARGS="[\"--models-dir\",\"/ssd/llms/qwen4-fast\",\"--track\",\"iq3_xxs\",\"--max-seq\",\"270336\",\"--kv\",\"int4\",\"--mode\",\"$MODE\"]"
export PHOTON_PORT=18120
export PHOTON_CTXS=${2:-12288,131072,262144}
export PHOTON_LOG=/tmp/q4f_${N}_serve.log
export PHOTON_CWD=$REPO
export Q4F_PATH=$REPO
export PATH=$REPO:$PATH
exec /home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/photon_probe.py
