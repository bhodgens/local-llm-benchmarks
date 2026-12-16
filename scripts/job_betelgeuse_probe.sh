#!/bin/bash
# jobd wrapper: Betelgeuse bel-server prefill+decode probe (photon_probe legs) on 3060 lease.
# Usage: job_betelgeuse_probe.sh <fast|plain>
set -e
N="${1:-fast}"
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
BEL=$HOME/.local/opt/betelgeuse
MODEL=/home/files/llms/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
PLE=/home/files/llms/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
DRAFT=/home/files/llms/betelgeuse/sagittarius-a.gguf
ARGS="[\"-m\",\"$MODEL\",\"--ple\",\"$PLE\",\"-b\",\"512\",\"-ub\",\"512\",\"--moe-cache-mib\",\"2048\",\"--moe-cache-cpu-share\",\"0\",\"--prefill-min-tokens\",\"4096\",\"--prefill-ubatch\",\"2048\",\"--n-cpu-moe\",\"25\",\"-ot\",\"blk.25.ffn_(up|down)_exps.weight=CPU,per_layer_token_embd.weight=CPU\",\"--load-mode\",\"none\",\"--lazy-mode\",\"on\",\"--cache-ram\",\"0\",\"--no-warmup\",\"--fit\",\"off\",\"-t\",\"6\",\"-fa\",\"on\",\"-ctk\",\"q4_0\",\"-ctv\",\"q4_0\",\"-ngl\",\"99\",\"-np\",\"1\",\"--temp\",\"0.0\",\"--host\",\"127.0.0.1\",\"--port\",\"18147\",\"-c\",\"32768\",\"--alias\",\"bel-probe\"]"
if [ "$N" = "fast" ] && [ -f "$DRAFT" ]; then
  ARGS="${ARGS%]},\"--spec-type\",\"draft-dflash2\",\"--spec-draft-model\",\"$DRAFT\",\"--spec-draft-n-max\",\"7\"]"
fi
export PHOTON_ENGINE="$BEL/bin/bel-server"
export PHOTON_ARGS="$ARGS"
export PHOTON_PORT=18147
export PHOTON_CTXS=${2:-2048,16384,30720}
export PHOTON_LOG=/tmp/bel_probe_$N.log
export LD_LIBRARY_PATH=$BEL/lib:$LD_LIBRARY_PATH
# bel-server prebuilt is sm_86-only (build-info; V100 = "no kernel image", job 344).
# Accept whatever card jobd leased IF it's sm_86 class (3060 or 3090) and record the
# real card; refuse a V100 lease (349-class silent-override OOM guard).
GOT="${CUDA_VISIBLE_DEVICES:-}"
if [ -z "$GOT" ]; then GOT=$(gpu_index "RTX 3060"); fi
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${GOT%%,*}" 2>/dev/null)
case "$CARD" in
  *"RTX 3060"*|*"RTX 3090"*) : ;;
  *) echo "WRONG_CARD: lease idx $GOT = '$CARD', bel-server needs sm_86 (3060/3090)" >&2; exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES="$GOT"
echo "BEL_CARD=$CARD idx=$GOT"
exec /home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/photon_probe.py
