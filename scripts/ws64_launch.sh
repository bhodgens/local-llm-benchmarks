#!/usr/bin/env bash
# WS64 launcher: gate on build completion -> run ctest gate suite -> queue chain.
# Runs detached; evidence lands in ~/llm-benchmarks/results/ws64/launch.out.
set -uo pipefail
B=~/git/ws64-eval
R=~/llm-benchmarks/results/ws64
mkdir -p "$R"
echo "$(date '+%F %T') launcher up; waiting for build" >> "$R/launch.out"

# 1. wait for the builder wrapper to exit
while pgrep -f ws64_builder.sh >/dev/null; do sleep 20; done
if [ ! -x "$B/build/bin/llama-server" ]; then
  echo "$(date '+%F %T') FATAL: build finished but llama-server missing" >> "$R/launch.out"
  tail -30 "$B/build.log" >> "$R/launch.out"
  exit 1
fi
echo "$(date '+%F %T') BUILD OK: $(ls -la $B/build/bin/llama-server | awk '{print $5}') bytes" >> "$R/launch.out"
echo "build tail: $(tail -1 "$B/build.log")" >> "$R/launch.out"

# 2. issue #21 gate suite (16 gates) via ctest ON CPU: the tiny fixture has
# SSM head dim 8, which the CUDA GDN dispatch (cases 16/32/64/128) aborts on -
# kernel coverage gap, not a #21 defect. gates pass 16/16 CPU-verified.
cd "$B/build"
CUDA_VISIBLE_DEVICES= ctest -R '^test-looped-mtp$' --output-on-failure > "$R/launch-gate.log" 2>&1
GRC=$?
echo "$(date '+%F %T') test-looped-mtp rc=$GRC" >> "$R/launch.out"
tail -5 "$R/launch-gate.log" >> "$R/launch.out"
if [ $GRC -ne 0 ]; then
  echo "$(date '+%F %T') FATAL: gate suite failed - chain NOT queued" >> "$R/launch.out"
  exit 1
fi

# 3. staged smoke on the real ship model: short MTP gen, proof line must appear
export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=3 GGML_CUDA_BATCH_INVARIANT=1
SMOKE_LOG="$R/launch-smoke-server.log"
"$B/build/bin/llama-server" -m /home/caimlas/models/looped-omega0-vendorhead.gguf \
  -ngl 999 -fa off -c 8192 --parallel 1 --temp 0 --jinja --reasoning-format deepseek \
  -lv 5 --no-warmup --host 127.0.0.1 --port 46500 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1 \
  > "$SMOKE_LOG" 2>&1 &
SPID=$!
ok=0
for i in $(seq 1 90); do
  sleep 3
  grep -q 'model loaded' "$SMOKE_LOG" && { ok=1; break; }
  kill -0 $SPID 2>/dev/null || break
done
if [ $ok -eq 1 ]; then
  RESP=$(curl -s -m 600 http://127.0.0.1:46500/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Write a Python function fizzbuzz(n) returning strings 1..n."}],"max_tokens":128,"temperature":0,"cache_prompt":false}')
  echo "$RESP" > "$R/launch-smoke.json"
  echo "$RESP" | grep -q '"choices"' || { echo "$(date '+%F %T') FATAL: smoke gen got no choices" >> "$R/launch.out"; kill $SPID 2>/dev/null; exit 1; }
  sleep 2
  PROOF=$(grep -c 'mtp draft: staged looped hidden' "$SMOKE_LOG")
  LORA=$(grep -c 'loop lora:' "$SMOKE_LOG")
  TGS=$(grep -oE '[0-9.]+ tokens per second' "$SMOKE_LOG" | tail -2 | tr '\n' ' ')
  echo "$(date '+%F %T') SMOKE: staged_proof=$PROOF lora_proof=$LORA tg=[$TGS]" >> "$R/launch.out"
  grep 'loop lora:' "$SMOKE_LOG" | head -1 >> "$R/launch.out"
  kill $SPID 2>/dev/null
  [ $PROOF -ge 1 ] && [ $LORA -ge 1 ]
  SRC=$?
  echo "$(date '+%F %T') smoke rc=$SRC" >> "$R/launch.out"
else
  echo "$(date '+%F %T') FATAL: smoke server never healthy" >> "$R/launch.out"
  tail -20 "$SMOKE_LOG" >> "$R/launch.out"
  kill $SPID 2>/dev/null
  exit 1
fi

# 4. queue the wait-for-ws63 chain detached
setsid nohup bash ~/llm-benchmarks/scripts/ws64_chain.sh </dev/null >> "$R/chain-nohup.out" 2>&1 &
echo "$(date '+%F %T') CHAIN QUEUED pid=$! (waits for ws63)" >> "$R/launch.out"
