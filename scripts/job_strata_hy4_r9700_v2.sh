#!/usr/bin/env bash
# strata-hy4 SQ-64 via the CANONICAL install->serve route (v2; v1 failed: `strata launch`
# gates hy4 options behind is_hy4_gguf which only matches .gguf model-paths, not .strata packs).
# R9700 variant: stops prod flashnext+paiton, restores+verifies at exit (trap).  Args: $1=mode(headon|headoff) $2=port $3=card(1=iGPU Strix, 0=R9700)
set -uo pipefail
APP=/home/caimlas/strata-hy4/app
MODE="${1:-headon}"; PORT="${2:-18271}"; CARD="${3:-1}"
OUT="${JOB_LOG_DIR:-$HOME/strata-hy4-out}"; mkdir -p "$OUT"
SD=/home/caimlas/.local/share/strata
DATA="$SD/Strata-data/models/hy4-flash"
CFG="$SD/install/strata-hy4-flash-sq-64.json"
SQ="$DATA/Hy4-Flash-SQ-64.strata"; SQ_EXPECT=62030467072
export NO_PROXY=127.0.0.1,localhost,::1 no_proxy="$NO_PROXY"


# ---- prod guard (R9700): stop services, restore on exit ----
restore() { sudo -n systemctl restart flashnext paiton 2>>"$OUT/prod.log" || true; for i in $(seq 1 24); do curl -s --max-time 3 localhost:8080/health >/dev/null 2>&1 && { echo PROD_OK; break; }; sleep 5; done; }
trap restore EXIT
sudo -n systemctl stop flashnext paiton 2>>"$OUT/prod.log" || true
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

# ---- per-card engine: iGPU must use the halo (gfx1151) build, not the rx9070 component ----
python3 - "$CFG" "$CARD" "$PORT" "$MODE" <<'PY'
import json, sys
cfg_path, card, port, mode = sys.argv[1:5]
c = json.load(open(cfg_path))
c["gpu"] = [int(card)]
c["port"] = int(port)
eng = c.get("exe") or c.get("engine") or ""
if int(card) == 1 and "rx9070" in str(eng):
    c["exe"] = "/home/caimlas/strata-hy4/app/strata-hy4"   # halo build from the hip-halo bundle
# drafting arms: head-on = engine default drafter (dfly2/mtp per --info), head-off = off
try:
    args = c.get("args", [])
    if mode == "headoff":
        args = [a for a in args if a not in ("--mtp", "--dfly-alloc-only")]
        # remove any --draft ... pair and --draft-model/--draft-max values conservatively
        out, skip = [], 0
        for a in args:
            if skip: skip -= 1; continue
            if a in ("--draft", "--draft-model", "--draft-tokens", "--draft-max"): skip = 1 if a == "--draft" else 0; continue
            out.append(a)
        c["args"] = out
    json.dump(c, open(cfg_path, "w"), indent=1)
    print("CFG_PATCHED", c.get("exe"), c.get("gpu"), c.get("port"), mode)
except Exception as e:
    print("CFG_PATCH_WARN", e)
PY

# ---- serve (foreground binary backgrounded here); strata serve uses the installed run config ----
cd "$APP"
HIP_VISIBLE_DEVICES="$CARD" ROCR_VISIBLE_DEVICES="$CARD" ./bin/strata serve --port "$PORT" --no-api-key >"$OUT/serve_$MODE.log" 2>&1 &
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
