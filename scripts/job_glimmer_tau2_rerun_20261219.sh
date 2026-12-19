#!/bin/bash
# jobd wrapper: tau2 leg rerun for glimmer15-3090 (job 807 tau2 = 15/15 infrastructure_error;
# agent llama-server died silently under dflash + --parallel 2. Retry single-slot).
set -u
exec /home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/lane_generic.py \
  /home/caimlas/llm-benchmarks/lanes/glimmer15-3090.json tau2
