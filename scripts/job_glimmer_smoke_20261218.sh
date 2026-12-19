#!/bin/bash
# jobd leg: Muse Glimmer 1.5 smoke on 3090 — load both GGUFs + drafter, 1 short chat, print accept stats.
set -uo pipefail
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
B=/ssd/builds/glimmer-src/build/bin
M=/ssd/llms/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
D=/ssd/llms/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-INT4-Q4_K.gguf
D=/ssd/llms/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
LOG=/var/tmp/glimmer_smoke.log
cleanup(){ [ -n "${SRV:-}" ] && kill $SRV 2>/dev/null; sleep 2; echo CLEANUP_DONE; }
trap cleanup EXIT
IDX=$(gpu_index "RTX 3090"); GOT="${CUDA_VISIBLE_DEVICES:-}"
[ -n "$GOT" ] && [ "$GOT" != "$IDX" ] && { echo "LEASE_MISMATCH got=$GOT want=$IDX"; exit 1; }
export CUDA_VISIBLE_DEVICES="$IDX"; echo "[pin] 3090 idx $IDX"
"$B/llama-server" -m "$M" --model-draft "$D" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  -ngl 99 -fa on --jinja -c 32768 --port 18331 --host 127.0.0.1 > "$LOG" 2>&1 &
SRV=$!
READY=0
for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:18331/health | grep -q '"ok"' && { READY=1; break; }; sleep 3; done
echo "READY=$READY"
[ $READY -eq 1 ] || { tail -40 "$LOG"; exit 4; }
curl -s http://127.0.0.1:18331/health; echo
curl -s http://127.0.0.1:18331/v1/models | head -c 400; echo
R=$(curl -s -m 300 http://127.0.0.1:18331/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"x","messages":[{"role":"user","content":"Write a Python function that returns the nth Fibonacci number. Answer with code only, no explanation."}],"max_tokens":300,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"low"}}')
echo "RESP:"; echo "$R" | head -c 900
echo; echo "--- server spec lines:"; grep -i -E "accept|spec|draft" "$LOG" | tail -10
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo SMOKE_DONE
