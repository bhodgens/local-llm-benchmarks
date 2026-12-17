#!/bin/bash
# jobd lane wrapper (v2): waits for all /home/files model paths in the lane
# config to finish staging, then runs the legs. Dispatched under a jobd lease.
set -e
CFG="$1"; LEGS="${2:-all}"
PATHS=$(/home/caimlas/bench-venv/bin/python - "$CFG" <<'EOF'
import json, sys
def flat(x):
    if isinstance(x, dict):
        for v in x.values(): yield from flat(v)
    elif isinstance(x, list):
        for v in x: yield from flat(v)
    elif isinstance(x, str): yield x
seen = set()
for v in flat(json.load(open(sys.argv[1]))):
    if v.startswith("/home/files/") and v not in seen:
        seen.add(v); print(v)
EOF
)
while :; do
  MISSING=0
  for P in $PATHS; do [ -f "$P" ] || { MISSING=1; break; }; done
  [ "$MISSING" = "0" ] && break
  echo "[wait] staging incomplete ($(date -u +%H:%M))"
  sleep 30
done
sleep 3  # let hf CLI finish sibling files
exec /home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/lane_generic.py "$CFG" "$LEGS"
