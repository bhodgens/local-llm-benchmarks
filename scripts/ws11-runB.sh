#!/bin/bash
# WS11 phase B: n_max sweep at T=1 (MTP on) to separate per-step from per-row cost.
set -u
cd /home/caimlas/llm-benchmarks/scripts
echo "### phaseB start $(date -u +%H:%M:%S)"
WS11_NMAX=1 python3 ws11.py bench nmax > /home/caimlas/llm-benchmarks/results/ws11-nm1.out 2>&1
WS11_NMAX=2 python3 ws11.py bench nmax > /home/caimlas/llm-benchmarks/results/ws11-nm2.out 2>&1
WS11_NMAX=3 python3 ws11.py bench nmax > /home/caimlas/llm-benchmarks/results/ws11-nm3.out 2>&1
echo "### phaseB done $(date -u +%H:%M:%S)"
