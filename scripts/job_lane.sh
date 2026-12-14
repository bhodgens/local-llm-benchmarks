#!/bin/bash
# jobd lane wrapper: waits for its model file(s) to finish staging, then runs legs.
set -e
CFG="$1"; LEGS="${2:-all}"
# wait for every /home/files path referenced in the config (model shards, drafts)
python3 - "$CFG" <<'EOF'
import json, sys, time, os
c = json.load(open(sys.argv[1]))
paths = [v for v in _flatten(c) if isinstance(v, str) and v.startswith("/home/files/")]
def _flatten(x):
    if isinstance(x, dict): 
        for v in x.values(): yield from _flatten(v)
    elif isinstance(x, list):
        for v in x: yield from _flatten(v)
    else: yield x
EOF
MODEL=$(python3 -c "import json;print(json.load(open('$CFG'))['model'])")
until [ -f "$MODEL" ]; do
  echo "[wait] model not staged yet: $MODEL ($(date -u +%H:%M))"
  sleep 30
done
sleep 3  # let hf CLI finish writing sibling shards
exec python3 /home/caimlas/llm-benchmarks/scripts/lane_generic.py "$CFG" "$LEGS"
