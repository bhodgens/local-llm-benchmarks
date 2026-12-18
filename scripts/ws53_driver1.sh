#!/bin/bash
# WS53 socrates driver: gate1 activation+buffer, gate2 parity matrix (fa-on via
# rig + T2/T3 fa-off variants), then stops for orchestration of gate3/5.
# Waits for llama-idle windows before each CLI launch (shared GPU etiquette).
set -u
RES=/home/caimlas/llm-benchmarks/results
BUILD=/home/caimlas/git/posmask-eval/build
SHIP=/home/caimlas/models/looped-omega0-vendorhead.gguf
STOCK=/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf
CLI="$BUILD/bin/llama-cli"
PROMPTS=("The quick brown fox jumps" "Explain KV cache batching in one paragraph." "def solve(n):" "Q: capital of France?")
export CUDA_VISIBLE_DEVICES=0

wait_idle() {
  while pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null; do sleep 60; done
}

# ---------- GATE 1: activation proof + buffer delta (ship T=3 +MTP) ----------
for side in off on; do
  if [[ $side == off ]]; then D=(LLAMA_ATTN_POS_MASK_DISABLE=1); else D=(-u LLAMA_ATTN_POS_MASK_DISABLE); fi
  wait_idle
  env "${D[@]}" GGML_CUDA_BATCH_INVARIANT=1 LLAMA_LOOPED_PASSES=3 \
    "$CLI" -m "$SHIP" -p "${PROMPTS[3]}" -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 \
    -fa on --single-turn --no-display-prompt --no-context-shift -lv 4 --spec-type draft-mtp \
    > "$RES/ws53-gate1-$side.txt" 2> "$RES/ws53-gate1-$side.log"
done
{
echo "== GATE1 buffer+path =="
for side in off on; do
  echo "--- $side ---"
  grep -m2 -o "posmask o[nf]*[a-z: ]*" "$RES/ws53-gate1-$side.log" | tail -1
  grep -iE "compute buffer" "$RES/ws53-gate1-$side.log" | head -8
done
} | tee "$RES/ws53-gate1.summary.txt"

# ---------- GATE 2a: parity matrix, -fa on + BI (ship combo), via rig ----------
export GGML_CUDA_BATCH_INVARIANT=1
export POSMASK_LOGDIR="$RES"
export POSMASK_PORT_BASE=45711
run_rig() {
  local tag="$1"; shift
  while pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null; do sleep 60; done
  POSMASK_N_PREDICT=256 bash /home/caimlas/git/posmask-eval/scripts/posmask-parity-gpu.sh "$BUILD" "$1" "ws53-$tag" "${@:2}" \
    >> "$RES/ws53-gate2a-driver.out" 2>&1 || true
}
run_rig stock     "$STOCK"
run_rig T1        "$SHIP" --looped 1
run_rig T2        "$SHIP" --looped 2
run_rig T3        "$SHIP" --looped 3
run_rig T3mtp     "$SHIP" --looped 3 --mtp
run_rig T1mtp     "$SHIP" --looped 1 --mtp
run_rig T2mtp     "$SHIP" --looped 2 --mtp

# ---------- GATE 2b: -fa off policy variants T=2/T=3 plain (ws32 policy) ----------
faoff_cell() {
  local T="$1" side="$2" out="$3"
  if [[ $side == off ]]; then D=(LLAMA_ATTN_POS_MASK_DISABLE=1); else D=(-u LLAMA_ATTN_POS_MASK_DISABLE); fi
  while pgrep -x llama-cli >/dev/null || pgrep -x llama-server >/dev/null; do sleep 60; done
  for i in 0 1 2 3; do
    env "${D[@]}" GGML_CUDA_BATCH_INVARIANT=1 LLAMA_LOOPED_PASSES="$T" \
      "$CLI" -m "$SHIP" -p "${PROMPTS[$i]}" -ngl 999 -c 8192 -n 256 --temp 0 --seed 42 \
      -fa off --single-turn --no-display-prompt --no-context-shift \
      2>"$out.p$i.log" | tr -d '\r\b' | sed -e 's/\x1b\[[0-9;]*[a-zA-Z]//g' -e '/Loading model\.\.\./d' -e '/\[ Prompt:.*t\/s/d' > "$out.p$i.txt"
    grep -o "posmask o[nf]*" "$out.p$i.log" | tail -1 > "$out.p$i.txt.path" || echo "no-line" > "$out.p$i.txt.path"
  done
}
for T in 2 3; do
  faoff_cell "$T" off "$RES/ws53-faoff-T$T-off"
  faoff_cell "$T" on  "$RES/ws53-faoff-T$T-on"
  for i in 0 1 2 3; do
    if cmp -s "$RES/ws53-faoff-T$T-off.p$i.txt" "$RES/ws53-faoff-T$T-on.p$i.txt"; then
      echo "faoff-T$T p$i identical on-path=$(cat "$RES/ws53-faoff-T$T-on.p$i.txt.path")"
    else
      echo "faoff-T$T p$i DIFFER on-path=$(cat "$RES/ws53-faoff-T$T-on.p$i.txt.path")"
    fi
  done
done > "$RES/ws53-gate2b.summary.txt" 2>&1

echo "WS53-DRIVER1 DONE"
