#!/bin/bash
# jobd wrapper: Betelgeuse Qwen4-35B lane on socrates (3060 agent + V100 user sim).
set -e
export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"

# 1) unpack engine (tarball staged at /tmp/belge.tar.gz; skip if bin exists)
if [ ! -x "$HOME/.local/opt/betelgeuse/bin/bel-server" ]; then
  mkdir -p "$HOME/.local/opt"
  TMPX=$(mktemp -d)
  tar xzf /tmp/belge.tar.gz -C "$TMPX"
  # archive root dir name unknown a priori -> find the bin/ dir
  BINROOT=$(find "$TMPX" -maxdepth 3 -type d -name bin | head -1)
  ROOT=$(dirname "$BINROOT")
  mv "$ROOT" "$HOME/.local/opt/betelgeuse"
  rm -rf "$TMPX"
fi
"$HOME/.local/opt/betelgeuse/bin/bel-server" --version || true

# 2) user sim: LFM2.5-8B on V100 :18095 (this job holds socrates:0 via jobd)
# (lane_minicpm5-era build-v100 pruned; gh80-pinned b12543 ABORTS in CUDA init
#  on sm_70 (2026-12-12). Using PrismML prebuilt: lfm2 arch present + sm_70 PTX,
#  proven on this V100.)
SIMBIN=/var/tmp/llms/bench-0918/prismml-bin/llama-prism-b10685-7dffb15
LD_LIBRARY_PATH=$SIMBIN nohup $SIMBIN/llama-server \
  -m /home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf \
  --device CUDA0 --gpu-layers 99 -c 8192 -np 2 --port 18095 --host 127.0.0.1 \
  > /tmp/coding-bench/logs/betelgeuse_sim.log 2>&1 &
SIM_PID=$!
trap 'kill $SIM_PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  curl -s --max-time 2 http://127.0.0.1:18095/health | grep -q '"status":"ok"' && break
  sleep 2
done
curl -s http://127.0.0.1:18095/health | grep '"status":"ok"'
echo "[sim up]"

# 3) lane (CUDA_VISIBLE_DEVICES=1 -> 3060 inside the script)
mkdir -p /tmp/coding-bench/logs
python3 /home/caimlas/llm-benchmarks/scripts/lane_betelgeuse_qwen4_3060.py all
echo "[lane complete]"
