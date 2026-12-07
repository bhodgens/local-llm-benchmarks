#!/bin/bash
# wait until driver4 and all its llamas are gone, then run floor
while pgrep -f "ws53_driver4.s[h]" >/dev/null || pgrep -f "ws53-floor-driver.s[h]" >/dev/null || pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null; do sleep 60; done
python3 /home/caimlas/llm-benchmarks/scripts/ws53_floor.py
