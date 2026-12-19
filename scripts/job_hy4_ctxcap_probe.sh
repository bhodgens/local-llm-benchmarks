#!/bin/bash
# hy4 SQ iGPU: find the real deep-chat ctx ceiling via ladder rungs under max-context.
# Args: $1=port. Boots head-on cfg, probes descending rungs, tears down. No prod touch (iGPU).
set -uo pipefail
APP=/home/caimlas/strata-hy4/app
PORT="${1:-18279}"
OUT=/home/caimlas/strata-hy4-out/ctxcap; mkdir -p "$OUT"
SD=/home/caimlas/.local/share/strata
CFGW="$OUT/cfg.json"
python3 - "$SD/install/strata-hy4-flash-sq-64.json" "$CFGW" "$PORT" <<'PY'
import json, sys
src, dst, port = sys.argv[1:4]
c = json.load(open(src))
c['gpu'] = [1]
c['drafting'] = 'dfly2'
c['port'] = int(port)
json.dump(c, open(dst, 'w'), indent=1)
PY
cd "$APP"
STALE=$(ss -tlnp 2>/dev/null | grep ":$PORT " | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
[ -n "$STALE" ] && { echo "clearing stale port pids: $STALE"; kill $STALE 2>/dev/null; sleep 3; kill -9 $STALE 2>/dev/null; }
./bin/strata serve --profile "$CFGW" --port "$PORT" --quiet >"$OUT/serve.log" 2>&1 &
SVPID=$!
for i in $(seq 1 60); do curl -s --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 5; done
curl -s --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo NO_HEALTH; kill $SVPID; exit 1; }
python3 /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py "$PORT" ctxcap 126000,100000,80000,60000 "$OUT/rungs.json" --reps 1
kill $SVPID 2>/dev/null
echo CTXCAP_DONE
