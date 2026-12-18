#!/bin/bash
# Job641 v7: tau2 leg rerun on the fixed recipe — server-side --reasoning-effort low
# (tau2 harness sends NO reasoning_effort; 641 ran template-default xhigh), DSpark ON.
set -u
export NINFER_SPEC=on
export NINFER_REASONING=low
exec /home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/lane_generic.py \
  /home/caimlas/llm-benchmarks/lanes/ninfer-inkling-v100.json tau2
