#!/usr/bin/env bash
# WS40 decisive experiment: reproduce cross-request poison with the current
# (post pending_h-fix) binary, and dump the recurrent state after each request.
# Usage: ws40_state_probe.sh TAG MTPON|MTPOFF CACHE T PORT
set -u
TAG="$1"; MTP="$2"; CACHE="$3"; T="$4"; PORT="$5"
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
RES=/home/caimlas/llm-benchmarks/results
SLOTDIR=/home/caimlas/ws40-slots
mkdir -p "$SLOTDIR"
export CUDA_VISIBLE_DEVICES=0
export LLAMA_LOOPED_PASSES="$T"

ARGS=(-m "$MODEL" -ngl 999 -fa off -c 8192 --parallel 1 --temp 0 -ctxcp 0 --jinja
      --reasoning-format deepseek -lv 6 --host 127.0.0.1 --port "$PORT"
      --slot-save-path "$SLOTDIR/")
if [ "$MTP" = "MTPON" ]; then
  ARGS+=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1)
fi

"$BIN" "${ARGS[@]}" > "$RES/ws40-$TAG-server.log" 2>&1 &
SRV=$!
echo "server pid $SRV tag $TAG"

for i in $(seq 1 140); do
  if ! kill -0 $SRV 2>/dev/null; then echo "server died"; exit 1; fi
  s=$(curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null)
  case "$s" in *ok*) echo "healthy after ${i}"; break;; esac
  sleep 3
done

ORDER="1873_A 1873_B 1873_D 1883_B 2727"
for q in $ORDER; do
  python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py "$PORT" "$q" "$CACHE" "$TAG" "$T" "$MTP"
  curl -s -m 120 -X POST "http://127.0.0.1:$PORT/slots/0?action=save" \
    -H 'Content-Type: application/json' \
    -d "{\"filename\": \"ws40-${TAG}-after-${q}.bin\"}" ; echo " <- save $q"
done

kill $SRV 2>/dev/null
wait $SRV 2>/dev/null
echo "WS40 PROBE $TAG DONE"
