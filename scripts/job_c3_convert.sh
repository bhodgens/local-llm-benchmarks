#!/bin/bash
# jobd CPU job: cleanup + requant for cascade-3.
# Usage: job_c3_convert.sh <stage: q8|q4km|reclaim>
set -uo pipefail
STAGE="${1:?q8|q4km|reclaim}"
SRC=/ssd/llms/cascade-3
OUT=/ssd/llms/cascade-3/gguf
PY=/home/caimlas/bench-venv/bin/python
CONV=/home/caimlas/git/llama.cpp-c3/convert_hf_to_gguf.py
LCPP=/home/caimlas/git/llama.cpp-c3/build/bin
mkdir -p "$OUT"
case "$STAGE" in
  reclaim)
    # remove corrupt partial + BF16 shards (Q8_0 is the retained base; BF16 re-downloadable)
    rm -f "$OUT/cascade-3-q4_k_m.gguf"
    rm -f "$SRC"/model-000*.safetensors
    echo "RECLAIM_DONE"; df -h /ssd | tail -1
    ;;
  q8)
    if ls "$OUT"/cascade-3-q8_0*.gguf >/dev/null 2>&1; then echo ALREADY; exit 0; fi
    "$PY" "$CONV" "$SRC" --outfile "$OUT/cascade-3-q8_0.gguf" --outtype q8_0 --split-max-tensors 999 > "$OUT/conv_q8.log" 2>&1
    echo "CONV_Q8 rc=$?"; ls -la "$OUT"/cascade-3-q8_0* 2>/dev/null | tail -4
    ;;
  q4km)
    # Q8 -> Q4_K_M requant (Volta-safe K-class); fits 3090 24GB at ngl 99
    if ls "$OUT"/cascade-3-q4_k_m.gguf >/dev/null 2>&1; then echo ALREADY; exit 0; fi
    "$LCPP/llama-quantize" --allow-requantize "$OUT/cascade-3-q8_0.gguf" "$OUT/cascade-3-q4_k_m.gguf" q4_k_m 8 > "$OUT/quant_q4km.log" 2>&1
    echo "QUANT_Q4KM rc=$?"; tail -2 "$OUT/quant_q4km.log"; ls -la "$OUT"/cascade-3-q4_k_m.gguf 2>/dev/null
    ;;
esac
