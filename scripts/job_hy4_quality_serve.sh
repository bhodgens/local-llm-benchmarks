#!/usr/bin/env bash
# hy4 quality leg PART A: hold strata-hy4 SQ-64 serve (iGPU card1, drafting ON = dfly2)
# until the socrates-side quality job (PART B) writes DONE marker back over ssh.
# Runs ON BORG under jobd lease card1. Port 18271.
set -uo pipefail
APP=/home/caimlas/strata-hy4/app
PORT=18271
SD=/home/caimlas/.local/share/strata
DATA="$SD/Strata-data/models/hy4-flash"
SQ="$DATA/Hy4-Flash-SQ-64.strata"
OUT=/home/caimlas/strata-hy4-out/quality
MARKER=/home/caimlas/hy4_quality_done.txt
mkdir -p "$OUT"
NO_PROXY_ALL="127.0.0.1,localhost,::1"
export NO_PROXY="$NO_PROXY_ALL" no_proxy="$NO_PROXY_ALL"

[ -f "$SQ" ] || { echo NO_PACK; exit 1; }

# run-config copy: head-ON (dfly2), card 1, our exe, our port
CFGW="$OUT/cfg_q_headon.json"
BASE="$SD/install/strata-hy4-flash-sq-64.json"
python3 - "$BASE" "$CFGW" <<'PY'
import json, sys
src, dst = sys.argv[1:3]
c = json.load(open(src))
c["gpu"] = [1]; c["port"] = 18271; c["drafting"] = "dfly2"
c["exe"] = "/home/caimlas/strata-hy4/app/strata-hy4"
json.dump(c, open(dst, "w"), indent=1)
print("CFGW_OK", c["drafting"], c["port"])
PY

cd "$APP"
STALE=$(ss -tlnp 2>/dev/null | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | sort -u)
[ -n "$STALE" ] && { kill $STALE 2>/dev/null; sleep 4; kill -9 $STALE 2>/dev/null || true; }
rm -f "$MARKER"
./bin/strata serve --profile "$CFGW" --port "$PORT" --quiet > "$OUT/serve_q.log" 2>&1 &
SPID=$!
echo "SERVE_PID=$SPID"
READY=0
for i in $(seq 1 480); do
  curl -s -m 3 http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { READY=1; echo "READY polls=$i"; break; }
  kill -0 $SPID 2>/dev/null || { echo SERVE_DIED; tail -20 "$OUT/serve_q.log"; exit 3; }
  sleep 5
done
[ "$READY" = 1 ] || { echo BOOT_TIMEOUT; tail -30 "$OUT/serve_q.log"; kill $SPID 2>/dev/null; exit 4; }

# hold serve until PART B finishes (up to 10h)
for i in $(seq 1 120); do
  [ -f "$MARKER" ] && { echo "MARKER_SEEN $i"; break; }
  kill -0 $SPID 2>/dev/null || { echo SERVE_DIED_HOLD; tail -20 "$OUT/serve_q.log"; exit 5; }
  sleep 300
done
# accept-rate proof harvest from serve log
grep -iE "accept|draft" "$OUT/serve_q.log" | tail -40 > "$OUT/accept_q_tail.txt" || true
cp "$OUT/serve_q.log" /home/caimlas/strata-hy4-out/quality/serve_q_full.log 2>/dev/null
kill $SPID 2>/dev/null; sleep 5; kill -9 $SPID 2>/dev/null || true
echo HY4_SERVE_LEG_DONE $(date -u +%FT%TZ)
