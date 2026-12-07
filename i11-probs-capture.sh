#!/usr/bin/env bash
# issue #11: capture completion_probabilities for dense vs posmask on prompts
set -uo pipefail
cd ~/git/posmask-eval
MODEL=/home/files/llms/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
OUT=~/llm-benchmarks/results/i11-probs
mkdir -p $OUT

cat > $OUT/get.py <<'PYEOF'
import json,sys,urllib.request
prompt, port, out = sys.argv[1], sys.argv[2], sys.argv[3]
body = {"prompt": prompt, "n_predict": 512, "temperature": 0.0, "seed": 42,
        "n_probs": 5}
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
    data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
json.dump(r, open(out, "w"))
print(out, "keys:", sorted(r.keys()))
PYEOF

PROMPTS=("Explain KV cache batching in one paragraph." "def solve(n):")

for pi in 0 1; do
  p="${PROMPTS[$pi]}"
  for side in off on; do
    port=$((46380 + pi*2)); [[ $side == on ]] && port=$((port + 1))
    if [[ $side == off ]]; then
      env LLAMA_ATTN_POS_MASK_DISABLE=1 build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.p$pi.$side.log 2>&1 &
    else
      env -u LLAMA_ATTN_POS_MASK_DISABLE build/bin/llama-server -m "$MODEL" -ngl 999 -c 8192 -fa on -np 1 --port $port --host 127.0.0.1 -v > $OUT/server.p$pi.$side.log 2>&1 &
    fi
    spid=$!
    ok=0
    for i in $(seq 1 120); do
      curl -s -m 2 http://127.0.0.1:$port/health 2>/dev/null | grep -q ok && { ok=1; break; }
      sleep 1
    done
    if [[ $ok == 0 ]]; then
      echo "server p$pi $side failed to boot"; tail -5 $OUT/server.p$pi.$side.log; kill $spid 2>/dev/null; continue
    fi
    python3 $OUT/get.py "$p" "$port" "$OUT/p$pi.$side.json"
    kill $spid 2>/dev/null; wait $spid 2>/dev/null
    grep -o "posmask o[nf]*" $OUT/server.p$pi.$side.log | tail -1 > $OUT/p$pi.$side.path
    echo "p$pi $side: $(cat $OUT/p$pi.$side.path)"
  done
done
