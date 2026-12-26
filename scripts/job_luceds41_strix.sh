#!/usr/bin/env bash
# jobd GPU job (execs on borg): LuceDS41-128G (DeepSeek-V4.1-Flash-1214, zero-pruned
# LuceQuant experts, 126.5 GiB resident) on luce_server HIP ds41-lucebox profile.
# This is the "better DS41 combo" replacing the regime-limited 222GB IQ2_XXS row.
# Args: $1=arm(headon|headoff) $2=port
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/luceds41-strix
BIN=/home/caimlas/git/lucebox/server/build-hip/luce_server
M=/home/caimlas/models/luceds41/LuceDS41-128G.gguf
DRAFT=/home/caimlas/models/luceds41/DSpark-draft-Q2K-Q4K.gguf
ARM="${1:-headon}"; PORT="${2:-18284}"
PY=/home/caimlas/bench-venv/bin/python
mkdir -p "$RUN"
echo "=== PREFLIGHT $(date -u +%FT%TZ) arm=$ARM port=$PORT"

# gate: sha verified + rebuild landed
[ "$(cat /home/caimlas/luceds41.sha256)" = "f2bb9889cbc62cf144d7a0a9ed0f479c8f4cbac77b43a097dd00492e21bd077f" ] || { echo SHA_MISMATCH; exit 1; }
[ -x "$BIN" ] || { echo ENGINE_MISSING; exit 4; }
CARD=/home/caimlas/git/lucebox/share/model_cards/deepseek-v4.1-flash.json
[ -f "$CARD" ] || { echo MODEL_CARD_MISSING; exit 4; }
export LUCE_SHARE_DIR=/home/caimlas/git/lucebox/share
free -g | sed -n 2p

# prod guards (same pattern as job_ernie_qprep): free UMA + R9700
sudo -n podman stop ernie55_qlane 2>/dev/null || true
sudo -n systemctl stop paiton 2>/dev/null || true
sudo -n podman stop paiton-qwen4-35b-prod 2>/dev/null || true
restore() {
  sudo -n podman start paiton-qwen4-35b-prod 2>/dev/null || true
  sudo -n systemctl start paiton 2>/dev/null || true
  sudo -n podman start ernie55_qlane 2>/dev/null || true
  echo PROD_RESTORED
}
trap restore EXIT

ulimit -l unlimited 2>/dev/null || echo ULIMIT_MLOCK_WARN
# doc layout: R9700=hip:0 target, Strix=hip:1 expert-device. jobd card0=hip:0 (R9700), card1=hip:1 (Strix).
ARGS=("$M" --host 127.0.0.1 --port "$PORT" --profile luceds41-128g --target-device hip:0 --expert-device hip:1)
[ "$ARM" = "headon" ] && ARGS+=(--draft "$DRAFT") || ARGS+=(--no-draft)

SPID=""
for attempt in 1 2; do
  nice -n 5 "$BIN" "${ARGS[@]}" > "$RUN/server_${ARM}_$attempt.log" 2>&1 &
  SPID=$!
  ok=""
  for i in $(seq 1 150); do
    kill -0 $SPID 2>/dev/null || break
    curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -qiE "deepseek|model" && { ok=1; echo "SERVER_READY $ARM polls=$i"; break; }
    sleep 8
  done
  [ -n "$ok" ] && break
  echo "SERVER_FAIL attempt=$attempt"; tail -15 "$RUN/server_${ARM}_$attempt.log"
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; SPID=""; sleep 30
done
[ -n "$ok" ] || { echo BOOT_TIMEOUT; exit 2; }

# house ladder via existing streaming probe (client-side decode, wall-guarded)
timeout 5400 $PY /home/caimlas/llm-benchmarks/scripts/hy4_depth_probe_v2.py \
  "$PORT" luceds41-"$ARM" 512,2048,16384,131072 "$RUN/ladder_$ARM.json" 2>&1 | tail -8 | tee "$RUN/ladder_$ARM.txt"

# accept proof from engine log (diagnostic only; house rule: decode is client-measured)
grep -iE "accept|draft" "$RUN/server_${ARM}_1.log" | tail -4 >> "$RUN/accept_${ARM}.txt" 2>/dev/null || true

kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "LANE_DONE $ARM $(date -u +%FT%TZ)"
