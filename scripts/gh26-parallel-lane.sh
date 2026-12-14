#!/usr/bin/env bash
# gh26-parallel lane (parent-run relaunch of the approval-blocked child).
# Ceiling protocol from the child's measured math: looped T=2 KV = 0.113 MiB/token
# (113 slots); 32GB card -> 131K f16 OOMs on KV+compute pools; P=8/16 @131K fit
# NOTHING. Cells therefore: deep P=1 f16 with reduced batches, P=8/P=16 at max
# fitting ctx, plus a ctk-q8 variant. Reports wall, per-request latency list,
# KV occupancy line. Load-stamped per ws71 rule.
set -uo pipefail
D=$HOME/llm-benchmarks/results/gh26-parallel-1210
BIN=$HOME/git/loopmax-eval/build-kvspike/bin/llama-server
MODEL=$HOME/models/looped-omega0-vendorhead.gguf
mkdir -p "$D"
ST="$D/STATUS"; : > "$ST"
mark() { echo "$1 $(date -Is)" >> "$ST"; }
port=$((46731))

# 12 prompts file (code/math/chat mix)
cat > "$D/prompts.txt" <<'EOF'
Write a Python function that parses an ISO-8601 timestamp without libraries and returns epoch seconds. Include tests.
Explain and fix: a Go program deadlocks when a buffered channel of size 10 receives from 32 goroutines that each send twice, but no reader exists until all sends complete.
Solve: 17 people sit around a round table. How many distinct seating arrangements if two particular people never sit adjacent? Reason, then give the number.
Refactor into idiomatic Rust ownership: fn concat_all(v: Vec<String>) -> String { let mut out = String::new(); for s in v.iter() { out.push_str(s); } out }
A train leaves Denver at 60 mph east; another leaves Kansas City 1.5h later at 80 mph westbound. Distance 600 miles. When do they meet?
Write a bash one-liner that deduplicates a 10M-line CSV by column 2 keeping first occurrence, streaming without sort. Explain the memory profile.
Prove the sum of two even integers is even. Then disprove the converse.
Debug: 32GB card, 6GB weights, 128K ctx KV is 14.8GB, crash is a 6.5GB cudaMalloc. Name the buffer and two launch-flag fixes.
Design a token-bucket rate limiter: 100 req/min burst 20. State machine plus refill-boundary edge cases.
Expected number of coin flips until two consecutive heads? Derive, then verify with a 10000-trial Python simulation.
Convert this SQL to window functions: SELECT id, amount, (SELECT AVG(amount) FROM orders o2 WHERE o2.cust=o1.cust) FROM orders o1. Discuss plans.
Explain looped transformer KV slots to an engineer who knows standard transformers: what changes, what costs multiply, what stays fixed.
EOF
mapfile -t PROMPTS < "$D/prompts.txt"
N=${#PROMPTS[@]}

wait_load() {
  local w=0
  while :; do
    local l; l=$(awk '{print $1}' /proc/loadavg)
    awk -v L="$l" 'BEGIN{exit !(L<9.5)}' && break
    (( w > 3600 )) && { mark "DEFERRED-load $l"; exit 3; }
    echo "waiting load=$l ${w}s" >> "$ST"; sleep 120; w=$((w+120))
  done
}

run_cell() { # tag P ctx conc gen extra...
  local tag=$1 P=$2 CTX=$3 conc=$4 GEN=$5; shift 5
  local log="$D/$tag.server.log"
  CUDA_VISIBLE_DEVICES=0 "$BIN" --model "$MODEL" -ngl 999 --flash-attn off --spec-type draft-mtp \
    --jinja -lv 4 --host 127.0.0.1 --port "$port" -c "$CTX" --parallel "$P" \
    "$@" > "$log" 2>&1 &
  local spid=$!
  local ready=0
  for _ in $(seq 1 120); do
    curl -s --max-time 3 "http://127.0.0.1:$port/health" | grep -q ok && { ready=1; break; }
    sleep 5
  done
  if (( ! ready )); then mark "FAIL boot $tag"; kill "$spid" 2>/dev/null; return 1; fi
  local l0; l0=$(awk '{print $1}' /proc/loadavg)
  local t0; t0=$(date +%s)
  : > "$D/$tag.lat.txt"
  local i=0
  while (( i < N )); do
    local jobs=()
    local j=0
    while (( j < conc && i+j < N )); do
      local idx=$((i+j))
      local body
      body=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"temperature":0,"seed":'"$((42+idx))"',"max_tokens":'"$GEN"'}))' "${PROMPTS[$idx]}")
      ( local t; t=$(date +%s.%N)
        curl -s --max-time 1200 "http://127.0.0.1:$port/v1/chat/completions" \
          -H 'Content-Type: application/json' -d "$body" -o "$D/$tag.resp.$idx.json" >/dev/null
        echo "$idx $(awk -v a="$t" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')" >> "$D/$tag.lat.txt" ) &
      jobs+=($!)
      j=$((j+1))
    done
    wait
    i=$((i+conc))
  done
  local t1; t1=$(date +%s)
  local wall=$((t1-t0))
  local done_n; done_n=$(grep -c '"content"' "$D"/$tag.resp.*.json 2>/dev/null)
  local tok; tok=$(awk '{s+=$2; n+=1} END{if(n)printf "%.1f", s/n; else print "na"}' "$D/$tag.lat.txt")
  local p95; p95=$(awk '{print $2}' "$D/$tag.lat.txt" | sort -n | awk '{a[NR]=$1} END{if(NR)printf "%.1f", a[int(NR*0.95)+1]; else print "na"}')
  grep -m1 "KV size\|cache_size\|kv_size" "$log" | tail -1 > "$D/$tag.kv.txt" || true
  mark "CELL $tag wall=${wall}s done=${done_n}/${N} meanlat=${tok}s p95=${p95}s load0=${l0}"
  kill "$spid" 2>/dev/null
  wait "$spid" 2>/dev/null
  sleep 10
  port=$((port+1))
}

wait_load
GEN=2048
run_cell p1_131k_ub2k   1 131072 1 "$GEN" -b 2048 -ub 512 || mark "deep cell failed; continue"
wait_load
run_cell p8_16k         8  16384 8 1536 || true
wait_load
run_cell p16_8k        16   8192 16 1536 || true
wait_load
run_cell p8_16k_ctk     8  16384 8 1536 -ctk q8_0 || true
mark ALL_DONE
