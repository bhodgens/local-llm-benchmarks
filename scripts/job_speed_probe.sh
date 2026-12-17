#!/bin/bash
# jobd wrapper: house speed regime (short decode + long-ctx pp + decode-at-depth)
# for any OpenAI-compatible engine, via photon_probe.py env interface.
# usage: job_speed_probe.sh <lane-name>   (see LANES map below)
set -e
N="${1:?lane name}"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
PP=/home/caimlas/llm-benchmarks/scripts/photon_probe.py
S=/var/tmp/llms/rel-b13171/llama-b13171   # b13171 CUDA rel (sm_70+sm_86)
case "$N" in
  swift-v100)
    export PHOTON_ENGINE="$S/llama-server"
    export PHOTON_ARGS='["-m","/home/files/llms/swift-qwen4/Q4_K_M/Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf","--n-cpu-moe","12","--fit","on","-c","65536","--cache-type-k","q8_0","--cache-type-v","q8_0","--parallel","1","--jinja","--chat-template-kwargs","{\"enable_thinking\": false}"]'
    export PHOTON_PORT=18120 PHOTON_CTXS=16384,62000 PHOTON_LOG=/tmp/speed_swift_engine.log
    export LD_LIBRARY_PATH="$S"; WANT_GPU="Tesla"
    ;;
  q4fast-3060)
    export PHOTON_ENGINE="python3 tools/serve.py"
    export PHOTON_ARGS='["--models-dir","/ssd/llms/qwen4-fast","--track","iq3_xxs","--iq-model","/ssd/llms/qwen4-fast/iq3_xxs/qwen4_iq.q4iq","--max-seq","262144"]'
    export PHOTON_PORT=18121 PHOTON_CTXS=16384,131072,262144 PHOTON_LOG=/tmp/speed_q4f_engine.log
    export PHOTON_CWD=/ssd/builds/qwen4_fast; WANT_GPU="RTX 3060"
    cd /ssd/builds/qwen4_fast
    ;;
  luce-v100)
    export PHOTON_ENGINE="$S/llama-server"
    export PHOTON_ARGS='["-m","/ssd/llms/luceqwen4-fast/UD-Q4_K_XL/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf","--n-cpu-moe","12","--fit","on","-c","65536","--cache-type-k","q8_0","--cache-type-v","q8_0","--parallel","1","--jinja"]'
    export PHOTON_PORT=18122 PHOTON_CTXS=16384,62000 PHOTON_LOG=/tmp/speed_luce_engine.log
    export LD_LIBRARY_PATH="$S"
    ;;
  ninfer-inkling-v100)
    # DSpark ON (lossless byte-equal, Nov-26 gate). NINFER_SPEC handled inside shim.
    export PHOTON_ENGINE="bash /home/caimlas/llm-benchmarks/scripts/shim_ninfer_serve.sh"
    export PHOTON_ARGS='["--port","18150","--ctx-size","32768"]'
    export PHOTON_PORT=18150 PHOTON_CTXS=2048,16384 PHOTON_LOG=/tmp/speed_ninfer_engine.log
    export PHOTON_MODELID=local/ninfer-inkling-v100
    WANT_GPU="Tesla"
    ;;
  *) echo "unknown lane $N"; exit 1;;
esac
# resolve by NAME (post-reboot 2026-12-16: 3090@0, V100@1, 3060@2); fail fast on lease mismatch
IDX=$(gpu_index "${WANT_GPU:-Tesla}")
[ -n "$IDX" ] || { echo "GPU match failed for '${WANT_GPU}'"; exit 1; }
GOT="${CUDA_VISIBLE_DEVICES:-}"
if [ -n "$GOT" ] && [ "$GOT" != "$IDX" ]; then
  echo "LEASE_MISMATCH: jobd gave idx $GOT but lane wants '${WANT_GPU}' (idx $IDX)" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$IDX"
echo "[pin] want='${WANT_GPU}' -> CUDA_VISIBLE_DEVICES=$IDX"
/home/caimlas/bench-venv/bin/python "$PP"
