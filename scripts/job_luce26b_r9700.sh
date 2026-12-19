#!/usr/bin/env bash
# jobd R9700 (gfx1201) job on borg: LuceLoop-26B-Fast IQ4_NL via native luce_server,
# DSpark head-ON (auto-discovered mtp.safetensors sidecar) vs head-OFF control.
# Compares vs Dec-7 plain llama.cpp-HIP row (74.5 decode / 3,143 pp). Prod stop/restore.
set -uo pipefail
LUCE=/home/caimlas/git/lucebox/server/build-hip/luce_server
M=/home/caimlas/models/LuceLoop-26B-Fast-IQ4_NL.gguf
SIDECAR=/home/caimlas/models/mtp.safetensors
PORT=18277
PY=/home/caimlas/photon/venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
OUT=/home/caimlas/luce-26b-r9700-out
mkdir -p $OUT
NO_PROXY="127.0.0.1,localhost"; export NO_PROXY no_proxy=127.0.0.1,localhost
export HIP_VISIBLE_DEVICES=0
[ -f /home/caimlas/luce_build_done.txt ] || { echo "WAIT_LUCE_BUILD $(date -u +%T)"; for i in $(seq 1 90); do sleep 60; [ -f /home/caimlas/luce_build_done.txt ] && break; done; }
[ -x "$LUCE" ] || { echo NO_LUCE_BUILD; exit 3; }
[ -s "$M" ] || { echo NO_PACK; exit 3; }
[ "$(stat -c %s $SIDECAR 2>/dev/null || echo 0)" = "635801416" ] && SIDECAR_OK=1 || SIDECAR_OK=0
echo "SIDECAR_OK=$SIDECAR_OK"
# sidecar must sit BESIDE the gguf for auto-discovery; model lives in ~/models already
ls -la "$(dirname $M)/mtp.safetensors" 2>/dev/null || true

# flashnext unit is BROKEN (missing /root/strata-0211 path, crash-loops) -> stop only,
# restore paiton-qwen4 (boot prod). Do NOT start flashnext.
sudo -n systemctl stop flashnext paiton-qwen4 2>/dev/null || true
sudo -n podman stop paiton 2>/dev/null || true
sleep 5
restore_prod() {
  pkill -9 -f "build-hip/luce_serv[e]r" 2>/dev/null
  sudo -n systemctl restart paiton-qwen4 2>/dev/null || sudo -n systemctl start paiton-qwen4 2>/dev/null || true
  for i in $(seq 1 40); do
    sleep 30
    curl -s -m 15 http://127.0.0.1:8090/v1/models 2>/dev/null | grep -q qwen4 && { echo PAITON_RESTORED polls=$i; return 0; }
  done
  echo PAITON_RESTORE_FAIL
}
trap restore_prod EXIT
# probe head-off flag name
$LUCE --help 2>&1 | grep -iE "draft|mtp|spec" | head -8 > $OUT/help_flags.txt || true
cat $OUT/help_flags.txt

run_arm() { # $1 tag $2 extra flags
  local tag="$1" extra="${2:-}"
  "$LUCE" "$M" --port $PORT $extra > "$OUT/server_$tag.log" 2>&1 &
  SRV=$!
  local READY=0
  for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -qiE "ok|true|alive" && { READY=1; break; }; sleep 3; done
  [ $READY -eq 1 ] || { echo "SERVER_NOT_UP $tag"; tail -25 "$OUT/server_$tag.log"; kill $SRV; SRV=""; return 1; }
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models | head -c 300 > "$OUT/models_$tag.txt" || true
  $PY $PROBE $PORT "luce26b-$tag" 512,2048,16384 "$OUT/ladder_${tag}_short.json" --reps 2 2>&1 | tee "$OUT/ladder_${tag}_short.out"
  $PY $PROBE $PORT "luce26b-$tag-64k" 65536 "$OUT/ladder_${tag}_64k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_64k.out"
  $PY $PROBE $PORT "luce26b-$tag-131k" 131072 "$OUT/ladder_${tag}_131k.json" --reps 1 2>&1 | tee "$OUT/ladder_${tag}_131k.out"
  grep -iE "accept|dspark|draft" "$OUT/server_$tag.log" | tail -12 > "$OUT/accept_$tag.log" || true
  kill $SRV 2>/dev/null; SRV=""; sleep 5
}
# head-ON first (sidecar auto-discovery); head-OFF via explicit draft=none if flag exists,
# else rename the sidecar aside (same dir) for a true control.
echo "=== head-on $(date -u +%FT%TZ)"
run_arm headon "--draft $SIDECAR" || { echo "EXPLICIT_DRAFT_FAIL -> auto-discovery retry"; run_arm headon-auto "" || echo HEADON_FAIL; }
echo "=== head-off $(date -u +%FT%TZ)"
# rebuilt f31770f exposes --no-draft (true target-only control). Fallback: sidecar aside.
run_arm headoff "--no-draft" || { echo "HEADOFF_FLAG_FAIL -> sidecar-aside fallback"; mv "$SIDECAR" "$SIDECAR.aside"; run_arm headoff-nocfg "" ; mv "$SIDECAR.aside" "$SIDECAR" 2>/dev/null || true; }
echo LUCE26B_R9700_DONE $(date -u +%FT%TZ)
