#!/usr/bin/env bash
# strata-hy4 SQ-64 via the CANONICAL install->serve route (v2; v1 failed: `strata launch`
# gates hy4 options behind is_hy4_gguf which only matches .gguf model-paths, not .strata packs).
# R9700 variant: stops prod (podman paiton + systemd flashnext), restores on exit (trap).  Args: $1=mode(headon|headoff) $2=port $3=card(1=iGPU Strix, 0=R9700)
set -uo pipefail
APP=/home/caimlas/strata-hy4/app
MODE="${1:-headon}"; PORT="${2:-18271}"; CARD="${3:-1}"
OUT="${JOB_LOG_DIR:-$HOME/strata-hy4-out}/r9700"; mkdir -p "$OUT"
SD=/home/caimlas/.local/share/strata
DATA="$SD/Strata-data/models/hy4-flash"
CFG="$SD/install/strata-hy4-flash-sq-64.json"
SQ="$DATA/Hy4-Flash-SQ-64.strata"; SQ_EXPECT=62030467072
NO_PROXY_ALL="127.0.0.1,localhost,::1"
export NO_PROXY="$NO_PROXY_ALL" no_proxy="$NO_PROXY_ALL"


# ---- prod guard (R9700): stop services, restore on exit ----
restore() { sudo -n systemctl restart flashnext 2>>"$OUT/prod.log" || true; sudo -n podman start paiton-qwen4-35b-prod 2>>"$OUT/prod.log" || true; for i in $(seq 1 24); do curl -s --max-time 3 localhost:8080/health >/dev/null 2>&1 && { echo PROD_OK; break; }; sleep 5; done; }
trap restore EXIT
sudo -n systemctl stop flashnext 2>>"$OUT/prod.log" || true
sudo -n podman stop -t 15 paiton-qwen4-35b-prod 2>>"$OUT/prod.log" || true
sleep 5
# ---- gate: finished SQ-64 (exact size), engram present, run config exists ----
for i in $(seq 1 240); do
  [ -f "$SQ" ] && [ "$(stat -c %s "$SQ" 2>/dev/null || echo 0)" -eq "$SQ_EXPECT" ] && [ -f "$CFG" ] && break
  # if the detached setup.py died mid-download, re-run install (idempotent, resumes .part chunks)
  pgrep -f 'setup.py --setup --family hy4-flash' >/dev/null 2>&1 || \
    (cd "$APP" && ./bin/strata install --family hy4-flash --model SQ-64 --yes --gpu "$CARD" \
       --context 131072 --kv int8 --vision no --port "$PORT" >>"$OUT/install.log" 2>&1 &)
  sleep 60
done
[ -f "$SQ" ] || { echo PACK_TIMEOUT; exit 1; }
[ -f "$CFG" ] || { echo NO_RUN_CONFIG; head -40 "$OUT/install.log" 2>/dev/null; exit 1; }
sha256=$(sha256sum "$SQ" | cut -d' ' -f1)
[ "$sha256" = "b2cc38fe4bded35df82a701f9e868ea09c6fcd9be52c8446289e394f804417b2" ] || { echo "SHA_MISMATCH $sha256"; exit 1; }
echo "PACK_OK sha=$sha256"

# ---- per-mode run-config COPY (never edit the installed config in place) ----
CFGW="$OUT/cfg_$MODE.json"
python3 - "$CFG" "$CFGW" "$CARD" "$PORT" "$MODE" <<'PY'
import json, sys
src, dst, card, port, mode = sys.argv[1:6]
c = json.load(open(src))
c["gpu"] = [int(card)]
c["port"] = int(port)
c["drafting"] = "dfly2" if mode == "headon" else "off"
if int(card) == 1:  # iGPU: force gfx1151 halo engine, not the rx9070 component
    c["exe"] = "/home/caimlas/strata-hy4/app/strata-hy4"
json.dump(c, open(dst, "w"), indent=1)
print("CFGW_OK", c["exe"], c["gpu"], c["drafting"])
PY

# ---- serve (foreground binary backgrounded here); strata serve uses the installed run config ----
cd "$APP"
STALE=$(ss -tlnp 2>/dev/null | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | sort -u)
[ -n "$STALE" ] && { echo "clearing stale port pids: $STALE"; kill $STALE 2>/dev/null; sleep 4; kill -9 $STALE 2>/dev/null || true; }
# NO device env from us: server.py sets the engine's HIP_VISIBLE_DEVICES from cfg["gpu"]
# (serve/server.py:4452 hip_visible()); adding an outer ROCR/HIP filter double-masks -> HIP error 100.
./bin/strata serve --profile "$CFGW" --port "$PORT" --quiet >"$OUT/serve_$MODE.log" 2>&1 &
SPID=$!
echo "SERVE_PID=$SPID"

for i in $(seq 1 480); do
  curl -s --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $SPID 2>/dev/null || { echo SERVE_DIED; tail -25 "$OUT/serve_$MODE.log"; exit 1; }
  sleep 5
done
curl -s --max-time 5 "http://127.0.0.1:$PORT/health" || { echo HEALTH_FAIL; tail -25 "$OUT/serve_$MODE.log"; exit 1; }
echo READY mode=$MODE port=$PORT card=$CARD

# ---- accept-rate proof source (before teardown): engine drafting lines ----
grep -iE 'draft|mtp|dfly|accept|spec' "$OUT/serve_$MODE.log" | head -40 >"$OUT/accept_$MODE.log" || true
grep -iE 'ctx|context|kv|expert|resident' "$OUT/serve_$MODE.log" | head -20 >>"$OUT/accept_$MODE.log" || true

# ---- streamed ladder: short rungs x2, then deep rungs (prefill priority) ----
python3 /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py "$PORT" "strata-$MODE" 512,2048,16384 "$OUT/ladder_$MODE.json" || echo LADDER_SHORT_FAIL
python3 /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py "$PORT" "strata-$MODE" 131072 "$OUT/ladder_${MODE}_131k.json" || echo LADDER_131K_FAIL

# ---- canonical llama-bench-style leg via the same endpoint ----
python3 /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py "$PORT" "strata-canon-$MODE" 512 "$OUT/canon_$MODE.json" || true

kill $SPID 2>/dev/null; sleep 3; pkill -f "strata serve --port $PORT" 2>/dev/null || true
echo DONE mode=$MODE out=$OUT
