#!/bin/bash
# On borg: nefon-serve (HIP, gfx1151) PHOTON tok/s probe under jobd lease.
# usage: job_nefon.sh <stock|armed>
set -e
N="${1:-stock}"
MODEL=/home/caimlas/photon/models/qwen4-exl3
ADAPTER=/home/caimlas/photon/adapters/dfly2_qwen4_130m.hfd
BIN=/home/caimlas/photon/nefon/nefon/build-hip1151/nefon-serve
PORT=18310
LOG=/tmp/nefon_$N.log
EXTRA=()
if [ "$N" = "armed" ]; then
  EXTRA=(--photon /home/caimlas/photon/photon_qwen4_adapter_v3.hfp
         --prefill-profile photon-dsa --photon-dsa)
fi
pkill -f "nefon-serve --model $MODEL" 2>/dev/null || true
sleep 2
$BIN --model "$MODEL" --host 127.0.0.1 --port $PORT \
  --max-context 280000 --vram-arena-mib 24256 --mtp "${EXTRA[@]}" \
  > "$LOG" 2>&1 &
SRV=$!
echo "pid $SRV"
for i in $(seq 1 400); do
  curl -s --max-time 3 http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break
  sleep 3
done
if ! curl -s --max-time 3 http://127.0.0.1:$PORT/health >/dev/null 2>&1; then
  echo "SERVER_DIED see $LOG"; tail -5 "$LOG"; kill $SRV 2>/dev/null; exit 1
fi
echo "UP after ${i} polls"
/home/caimlas/photon/venv/bin/python /home/caimlas/photon/nefon_probe.py $PORT || true
kill $SRV 2>/dev/null || true
echo NEFON_LANE_DONE
