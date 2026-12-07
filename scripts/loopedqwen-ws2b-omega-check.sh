#!/bin/bash
# ws2b step 0: prove the omega override knob actually reaches the graph.
set -u
export CUDA_VISIBLE_DEVICES=0
B=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-cli
M=/home/caimlas/models/bonsai-looped-f32.gguf
P="Write a Python function that returns the sum of a list."
LOGS=/home/caimlas/llm-benchmarks/results
run(){ # tag passes extra-env... -- extra-args...
  local tag=$1 pass=$2 envs=$3 args=$4
  local out=/tmp/eq_$tag.txt
  env LLAMA_LOOPED_PASSES=$pass $envs $B -m $M -ngl 999 -c 8192 -fa on --temp 0 \
      -n 96 --single-turn --jinja --reasoning-format deepseek $args \
      -p "$P" > "$out" 2>&1
  local body
  body=$(sed -n '/^> Write/,/Prompt:/p' "$out" | tr -d '\r')
  printf '%-22s md5=%s  ntokens=%s\n' "$tag" \
     "$(printf '%s' "$body" | md5sum | cut -c1-12)" \
     "$(printf '%s' "$body" | wc -w)"
  printf '%s' "$body" > "/tmp/eq_${tag}.body"
}

run t2_om025_override 2 "" "--override-kv qwen35_looped.loop.think_omega_t2=float:0.25"
run t2_default        2 "" ""
run t2_om000_override 2 "" "--override-kv qwen35_looped.loop.think_omega_t2=float:0.0"
run t2_thinking0_env  2 "LLAMA_LOOPED_THINKING=0" ""
run t2_om015_override 2 "" "--override-kv qwen35_looped.loop.think_omega_t2=float:0.15"
run t3_default        3 "" ""
run t3_om000_override 3 "" "--override-kv qwen35_looped.loop.think_omega_t3=float:0.0"
echo "--- first 200 chars of each body ---"
for f in /tmp/eq_*.body; do echo "== $f"; head -c 200 "$f"; echo; done
