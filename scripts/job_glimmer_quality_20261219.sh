#!/bin/bash
# jobd wrapper: Muse Glimmer 1.5 quality legs (LCB 75 + tau2 airline/15/seed42) on the 3090 lane.
set -u
export PATH="/home/caimlas/.local/bin:$PATH"
LOGS=/tmp/coding-bench/logs; mkdir -p $LOGS
/home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/lane_generic.py \
  /home/caimlas/llm-benchmarks/lanes/glimmer15-3090.json lcb,tau2
RC=$?
echo "QUALITY rc=$RC"
ls /tmp/coding-bench/logs | grep glimmer
exit $RC
