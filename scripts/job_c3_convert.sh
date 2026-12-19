#!/bin/bash
# jobd CPU job: convert Nemotron-Labs-Cascade-3-30B-A3B BF16 -> GGUF Q8_0 direct.
# Usage: job_c3_convert.sh <stage: q8|smoke>
set -uo pipefail
STAGE="${1:?q8|smoke}"
SRC=/ssd/llms/cascade-3
OUT=/ssd/llms/cascade-3/gguf
PY=/home/caimlas/bench-venv/bin/python
CONV=/home/caimlas/git/llama.cpp-c3/convert_hf_to_gguf.py
LCPP=/home/caimlas/git/llama.cpp-c3/build/bin
mkdir -p "$OUT"
case "$STAGE" in
  q8)
    if ls "$OUT"/cascade-3-q8_0*.gguf >/dev/null 2>&1; then echo ALREADY; exit 0; fi
    "$PY" "$CONV" "$SRC" --outfile "$OUT/cascade-3-q8_0.gguf" --outtype q8_0 --split-max-tensors 999 > "$OUT/conv_q8.log" 2>&1
    echo "CONV_Q8 rc=$?"; ls -la "$OUT"/cascade-3-q8_0* 2>/dev/null | tail -4
    ;;
  smoke)
    "$LCPP/llama-cli" -m "$OUT/cascade-3-q8_0.gguf" -ngl 0 -p "hello" -n 4 -no-cnv 2>&1 | tail -8
    ;;
esac
