#!/bin/bash
# Resolve a CUDA index from a name substring (reboots shuffle indices:
# 2026-12-16 boot put a 3090 at 0 -> V100=1, 3060=2). Echoes index; falls
# back to the input unchanged if it's already a digit.
gpu_index() {
  local want="$1"
  [[ "$want" =~ ^[0-9]+$ ]] && { echo "$want"; return; }
  nvidia-smi --query-gpu=index,name --format=csv,noheader \
    | grep -i "$want" | head -1 | cut -d, -f1 | tr -d ' '
}
# Direct execution (not sourced) = resolve CLI (standalone callers: job_pp_probe).
# MUST be an if-block: `[ cond ] && fn` returns 1 when sourced, and wrappers that
# source this under `set -e` die silently (522/523, empty logs).
if [ "${BASH_SOURCE[0]}" = "$0" ]; then gpu_index "$1"; fi
