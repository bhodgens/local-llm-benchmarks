#!/bin/bash
# serial chain: stock p3 rerun (no MTP) -> C5 floor probes
set -u
bash /home/caimlas/llm-benchmarks/scripts/ws53_driver5.sh >> /home/caimlas/llm-benchmarks/results/ws53-driver5.out 2>&1
python3 /home/caimlas/llm-benchmarks/scripts/ws53_floor.py >> /home/caimlas/llm-benchmarks/results/ws53-floor-driver.out 2>&1
echo CHAIN-DONE
