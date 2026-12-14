#!/bin/bash
# jobd wrapper: Shino Engine (PHOTON Rebuilt) Inkling-2-Mini tok/s probe under a GPU lease.
# Waits for the Kiyo bundle to finish downloading, then runs shino_probe.py.
set -e
BUNDLE=/ssd/llms/photon-inkling/kiyo/Inkling2-mini-unlock-PHOTON.photon
while [ ! -f "$BUNDLE" ]; do echo "[wait] bundle $BUNDLE $(date -u +%H:%M)"; sleep 60; done
sleep 5
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
exec /home/caimlas/git/photon-rebuilt/.venv/bin/python \
  /home/caimlas/llm-benchmarks/scripts/shino_probe.py "$BUNDLE" \
  --device cuda --ctxs 16384,131072,262144 --max-new 64 \
  --cache-dir /ssd/llms/shino-cache
