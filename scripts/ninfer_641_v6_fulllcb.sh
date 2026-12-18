#!/bin/bash
# Job641 fix validation: full 75q LCB rerun on the fixed lane — server flag
# --reasoning-loop conclude (anti-ramble) + harness reasoning_effort=low
# (lane_generic LCB_INKLING_EFFORT_LOW + oai_runner patch). Spec ON (DSpark) as headline head.
set -u
# NOTE: do NOT pass NINFER_REASONING_LOOP on this artifact — ninfer-serve FATALs at
# warmup: "Inkling-2 has no reasoning-loop guard: run without --reasoning-loop" (job 716).
export NINFER_SPEC=on
exec /home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/lane_generic.py \
  /home/caimlas/llm-benchmarks/lanes/ninfer-inkling-v100.json lcb
