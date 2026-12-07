#!/bin/bash
while pgrep -f "ws53-floor-driver.s[h]" >/dev/null; do sleep 30; done
setsid nohup bash /home/caimlas/llm-benchmarks/scripts/ws53_floor_wait.sh > /home/caimlas/llm-benchmarks/results/ws53-floor-driver.out 2>&1 < /dev/null &
echo floor-started $!
