#!/usr/bin/env bash
# ws64 manual smoke (launcher-independent proof the fixed cell path works):
# boot staged T=3+MTP server, WAIT for 'model loaded', one 256-tok gen,
# require choices + staged proof + acceptance line. Does NOT touch the queue.
set -uo pipefail
R=~/llm-benchmarks/results/ws64
export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=3 GGML_CUDA_BATCH_INVARIANT=1
~/git/ws64-eval/build/bin/llama-server -m ~/models/looped-omega0-vendorhead.gguf \
  -ngl 999 -fa off -c 8192 --parallel 1 --temp 0 --jinja --reasoning-format deepseek \
  -lv 5 --no-warmup --host 127.0.0.1 --port 46510 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1 \
  > "$R/smoke2-server.log" 2>&1 &
SPID=$!
ok=0
for i in $(seq 1 200); do
  sleep 3
  grep -q 'model loaded' "$R/smoke2-server.log" && { ok=1; break; }
  kill -0 $SPID 2>/dev/null || break
done
[ $ok -eq 1 ] || { echo 'FAIL: never loaded'; tail -5 "$R/smoke2-server.log"; kill $SPID 2>/dev/null; exit 1; }
cat > /tmp/ws64-smoke-body.json <<'EOF'
{"messages":[{"role":"user","content":"Write a Python function fizzbuzz(n) returning a list of strings for 1..n, Fizz on multiples of 3, Buzz on 5, FizzBuzz on both."}],"max_tokens":256,"temperature":0,"cache_prompt":false}
EOF
curl -s -m 600 http://127.0.0.1:46510/v1/chat/completions \
  -H 'Content-Type: application/json' -d @/tmp/ws64-smoke-body.json > "$R/smoke2.json"
sleep 2
kill $SPID 2>/dev/null
echo "staged_proof=$(grep -c 'mtp draft: staged looped hidden' "$R/smoke2-server.log")"
grep -m1 'loop lora:' "$R/smoke2-server.log"
grep 'draft acceptance' "$R/smoke2-server.log" | tail -2
python3 - "$R/smoke2.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("has_choices:", "choices" in d, "usage:", d.get("usage"))
if "choices" in d:
    m = d["choices"][0]["message"]
    print("head:", ((m.get("reasoning_content") or "") + (m.get("content") or ""))[:100].replace(chr(10), " "))
PYEOF
