#!/bin/bash
# WS53 gap-fill + gate3 driver (sequential, llama-idle gated).
set -u
RES=/home/caimlas/llm-benchmarks/results
BUILD=/home/caimlas/git/posmask-eval/build
SHIP=/home/caimlas/models/looped-omega0-vendorhead.gguf
STOCK=/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf
CLI="$BUILD/bin/llama-cli"
BV=/home/caimlas/bench-venv/bin/python
PROMPTS=("The quick brown fox jumps" "Explain KV cache batching in one paragraph." "def solve(n):" "Q: capital of France?")
export CUDA_VISIBLE_DEVICES=0

run_one() { # $1=side(off|on) $2=model $3=T(empty=stock) $4=mtp(empty|draft) $5=pi $6=tag
  local side="$1" M="$2" T="$3" MT="$4" pi="$5" tag="$6"
  local D; [[ $side == off ]] && D=(LLAMA_ATTN_POS_MASK_DISABLE=1) || D=(-u LLAMA_ATTN_POS_MASK_DISABLE)
  local L=(); [[ -n "$T" ]] && L=(LLAMA_LOOPED_PASSES="$T")
  local X=(); [[ -n "$MT" ]] && X=(--spec-type draft-mtp)
  while pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null; do sleep 45; done
  env "${D[@]}" "${L[@]}" GGML_CUDA_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 \
    "$CLI" -m "$M" -p "${PROMPTS[$pi]}" -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 \
    -fa on --single-turn --no-display-prompt --no-context-shift -v "${X[@]}" \
    > "$RES/ws53-$tag.$side.p$pi.txt" 2> "$RES/ws53-$tag.$side.p$pi.log"
  local rc=$?
  grep -o "posmask o[nf]*" "$RES/ws53-$tag.$side.p$pi.log" | tail -1 > "$RES/ws53-$tag.$side.p$pi.path"
  echo "$tag $side p$pi rc=$rc bytes=$(wc -c < "$RES/ws53-$tag.$side.p$pi.txt") path=$(cat "$RES/ws53-$tag.$side.p$pi.path")"
}

# ---- GATE 3: T=3 MTP posmask-ON n=20 LCB (resumable ws53_cell.py) ----
while pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null; do sleep 45; done
for try in 1 2 3; do
  grep -q "WS53-DONE T3pm" "$RES/ws53-gate3-driver.out" 2>/dev/null && break
  python3 /home/caimlas/llm-benchmarks/scripts/ws53_cell.py 3 45811 T3pm >> "$RES/ws53-gate3-driver.out" 2>&1
done
cp "$RES/ws53-T3pm-candidates.json" "$RES/ws47-ws53-T3pm-candidates.json"
"$BV" /home/caimlas/llm-benchmarks/scripts/ws47_grade.py ws53-T3pm > "$RES/ws53-gate3-grade.log" 2>&1 || true
tail -2 "$RES/ws53-gate3-grade.log"

# ---- gate2 missing cell: stock + MTP (parity pair, off+on) ----
run_one off "$STOCK" "" draft 0 stockmtp; run_one on "$STOCK" "" draft 0 stockmtp
cmp -s "$RES/ws53-stockmtp.off.p0.txt" "$RES/ws53-stockmtp.on.p0.txt" && echo "stockmtp off==on" || echo "stockmtp off!=on"
# ---- gap cells: crashed/unvalidated parity cells, off+on rerun x2 (determinism) ----
# stock p3 (was SIGKILLed)
run_one off "$STOCK" "" draft 3 stockfix; run_one on "$STOCK" "" draft 3 stockfix
run_one on "$STOCK" "" draft 3 stockfix2
cmp -s "$RES/ws53-stockfix.on.p3.txt" "$RES/ws53-stockfix2.on.p3.txt" && echo "stockfix on-det identical" || echo "stockfix on-det DIFFER"
cmp -s "$RES/ws53-stockfix.off.p3.txt" "$RES/ws53-stockfix.on.p3.txt" && echo "stockfix off==on" || echo "stockfix off!=on"
# T3mtp p2 (was SIGSEGV on-side)
run_one off "$SHIP" 3 draft 2 t3mtpfix; run_one on "$SHIP" 3 draft 2 t3mtpfix; run_one on "$SHIP" 3 draft 2 t3mtpfix2
cmp -s "$RES/ws53-t3mtpfix.on.p2.txt" "$RES/ws53-t3mtpfix2.on.p2.txt" && echo "t3mtp on-det identical" || echo "t3mtp on-det DIFFER"
cmp -s "$RES/ws53-t3mtpfix.off.p2.txt" "$RES/ws53-t3mtpfix.on.p2.txt" && echo "t3mtp off==on" || echo "t3mtp off!=on"
# T1mtp p0 (was SIGSEGV on-side)
run_one off "$SHIP" 1 draft 0 t1mtpfix; run_one on "$SHIP" 1 draft 0 t1mtpfix; run_one on "$SHIP" 1 draft 0 t1mtpfix2
cmp -s "$RES/ws53-t1mtpfix.on.p0.txt" "$RES/ws53-t1mtpfix2.on.p0.txt" && echo "t1mtp on-det identical" || echo "t1mtp on-det DIFFER"
cmp -s "$RES/ws53-t1mtpfix.off.p0.txt" "$RES/ws53-t1mtpfix.on.p0.txt" && echo "t1mtp off==on" || echo "t1mtp off!=on"
echo "WS53-DONE gapfill"
