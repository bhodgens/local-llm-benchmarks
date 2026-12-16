#!/bin/bash
# qwengine 2.1 lane on socrates RTX 3090 (sm_86 detected, driver 580.178).
# phase install: private CUDA 13.4 + build + pinned NVFP4-Abliterated model ~46.1 GB
# phase speed: photon_probe launches build-install/qwengine-serve, streamed pp/decode ladder
set -e
PH="${1:?install|speed}"
ROOT=/ssd/builds/qwengine
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
export QWENGINE_CUDA_ARCH=86
export QWENGINE_VRAM_TIER=24g
export QWENGINE_MODEL_DIR=/ssd/llms/qwen4-nvfp4-abliterated
export QWENGINE_GPU_PROFILE=0
export CUDAHOSTCXX=g++-13
JOBD_CVD="${CUDA_VISIBLE_DEVICES:-}"   # jobd's lease, before we re-pin by name
export CUDA_VISIBLE_DEVICES=$(gpu_index "RTX 3090")
echo "QWE card idx=$CUDA_VISIBLE_DEVICES name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i $CUDA_VISIBLE_DEVICES) jobd_gave=$JOBD_CVD"
cd "$ROOT"
if [ "$PH" = "install" ]; then
  bash scripts/install.sh
  echo INSTALL_DONE
  exit 0
fi
# lease guard: this lane is the 3090; jobd may hand another index
GOT="${CUDA_VISIBLE_DEVICES:-}"
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${GOT%%,*}" 2>/dev/null)
case "$CARD" in *"RTX 3090"*) : ;; *) echo "LEASE_MISMATCH: idx $GOT = '$CARD', lane needs 3090" >&2; exit 1 ;; esac
BIN=$(find "$ROOT/build-install" -maxdepth 3 -name "qwengine-serve" -type f | head -1)
[ -x "$BIN" ] || { echo "serve binary missing"; exit 1; }
export PHOTON_ENGINE="$BIN"
# documented 24g profile: --ctx 65536 --prefill-chunk 2048 --kv k8v8; DFlash2 drafter auto-dir
export PHOTON_ARGS="[\"--model-dir\",\"$QWENGINE_MODEL_DIR\",\"--dflash-dir\",\"$QWENGINE_MODEL_DIR/dflash2\",\"--ctx\",\"65536\",\"--prefill-chunk\",\"2048\",\"--kv\",\"k8v8\",\"--no-vision\",\"--host\",\"127.0.0.1\",\"--port\",\"18160\"]"
export PHOTON_PORT=18160 PHOTON_CTXS=2048,16384,62000
export PHOTON_LOG=/tmp/qwe_serve.log PHOTON_HEALTH_OUT=/tmp/qwe_health.json
export PHOTON_MODEL=local/qwengine-qwen4-3090
export PHOTON_MODELID=qwen4-35b-a3b
/home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/photon_probe.py
