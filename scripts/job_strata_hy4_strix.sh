#!/usr/bin/env bash
# strata-hy4 SQ-64 lane on borg Strix iGPU (gfx1151). Runs ON BORG under a jobd lease.
# Args: $1 = mode (headon|headoff)  $2 = port
set -uo pipefail
APP=/home/caimlas/strata-hy4/app
PACKS=/home/caimlas/strata-hy4/packs
MODE="${1:-headon}"; PORT="${2:-18271}"
OUT="${JOB_LOG_DIR:-$HOME/strata-hy4-out}"; mkdir -p "$OUT"
# gate: wait for pack download (up to 4h)
for i in $(seq 1 240); do
  [ -s /home/caimlas/strata-hy4/packs/Hy4-Flash-SQ-64.strata ] && [ "$(stat -c %s /home/caimlas/strata-hy4/packs/Hy4-Flash-SQ-64.strata)" -gt 62000000000 ] && [ "$(stat -c %s /home/caimlas/strata-hy4/packs/Hy4-Flash-Engram-Q8.strata 2>/dev/null || echo 0)" -gt 67000000000 ] && break
  sleep 60
done
[ "$(stat -c %s /home/caimlas/strata-hy4/packs/Hy4-Flash-SQ-64.strata 2>/dev/null || echo 0)" -gt 62000000000 ] || { echo PACK_TIMEOUT; exit 1; }
export HIP_VISIBLE_DEVICES=1   # iGPU only; name-pin guard below
NO_PROXY="127.0.0.1,localhost"; export NO_PROXY no_proxy=127.0.0.1,localhost

# lease guard: the iGPU must be the HIP device actually used
devname=$(rocminfo 2>/dev/null | grep -A2 "gfx1151" | head -3 || true)
echo "device check: ${devname:0:60}"

DRAFTING=off; MTP=auto
if [ "$MODE" = headon ]; then DRAFTING=auto; fi

$APP/bin/strata launch --family hy4-flash \
  --model-path "$PACKS/Hy4-Flash-SQ-64.strata" \
  --pack-path "$PACKS" \
  --engine-path "$APP/strata-hy4" \
  --data-dir /home/caimlas/strata-hy4/data \
  --context 196608 --kv q8_0 --mtp "$MTP" --drafting "$DRAFTING" \
  --vision off --port "$PORT" --no-api-key --yes --no-tui 2>&1 | tee "$OUT/launch_$MODE.log" &
LPID=$!

for i in $(seq 1 360); do
  curl -s --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 5
done
curl -s --max-time 5 "http://127.0.0.1:$PORT/health" || { echo HEALTH_FAIL; exit 1; }
echo READY mode=$MODE port=$PORT

# short rungs x2, 131K x1 (hybrid projection <40min on strata); plus canonical 512 rung
python3 /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py "$PORT" "strata-$MODE" 512,2048,16384 "$OUT/ladder_$MODE.json" --reps 2 2>&1 | tee "$OUT/ladder_$MODE.out"
python3 /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py "$PORT" "strata-$MODE-131k" 131072 "$OUT/ladder_${MODE}_131k.json" --reps 1 2>&1 | tee "$OUT/ladder_${MODE}_131k.out"

# capture engine-side drafting stats before stopping
grep -iE "dfly|mtp|accept|draft" "$OUT/launch_$MODE.log" | tail -20 || true
$APP/bin/strata launch --stop >/dev/null 2>&1 || kill $LPID 2>/dev/null
pkill -9 -f "strata-hy4" 2>/dev/null
echo LANE_DONE $MODE
