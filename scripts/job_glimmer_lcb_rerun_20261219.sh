#!/bin/bash
# jobd wrapper: LCB-only rerun for glimmer15-3090 (alias registered after job 807's lcb leg).
set -u
exec /home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/lane_generic.py \
  /home/caimlas/llm-benchmarks/lanes/glimmer15-3090.json lcb
