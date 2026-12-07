#!/bin/bash
# WS11 phase A driver: control pair, T=3 baselines (incl. 6-request acceptance
# series for both heads), and the draft-cost instrument. GPU 0 only.
set -u
cd /home/caimlas/llm-benchmarks/scripts
echo "### phaseA start $(date -u +%H:%M:%S)"
python3 ws11.py bench ctl
python3 ws11.py bench base
python3 ws11.py bench draft
echo "### phaseA done $(date -u +%H:%M:%S)"
