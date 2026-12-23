#!/bin/bash
# Glimmer-1.5-30B GSQ-RCO IQ3_XXS, native sm_86 Strata engine (alesha-pro muse-glimmer15-sm86 fork) on 3090.
# Vendor README: 260,656-token prefill @ 11760 MiB no-draft; DFlash-2 Q4_K draft @ 14104 MiB.
# Protocol: serve on :18001 (nospec) + :18002 (draft), client-streamed probe like the q4f 3090 lane.
set -x
SRCDIR=/home/caimlas/builds/glimmer15-sm86/engine/src/glimmer15
RUNNER=$SRCDIR/build/glimmer_runner
SERVE=$SRCDIR/glimmer_serve.py
M=/home/caimlas/models/glimmer15-gsq/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
D=/home/caimlas/models/glimmer15-gsq/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
MD=$SRCDIR
OUT=/home/caimlas/llm-benchmarks/results/glimmer15-gsq-3090
mkdir -p $OUT
cd $SRCDIR

cleanup() {
  [ -n "$S1" ] && kill $S1 2>/dev/null
  [ -n "$S2" ] && kill $S2 2>/dev/null
  pkill -f "glimmer_serve.py" 2>/dev/null
  pkill -f "glimmer_runner" 2>/dev/null
  sleep 2
  echo CLEANUP_DONE
}
trap cleanup EXIT

PY=/home/caimlas/bench-venv/bin/python

# Tokenizer source: model-dir must contain tokenizer; packed-int4 has tokenizer.json
if [ ! -f $MD/tokenizer.json ]; then
  curl -sL -o $MD/tokenizer.json "https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/resolve/main/packed-int4/tokenizer.json"
  curl -sL -o $MD/tokenizer_config.json "https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/resolve/main/packed-int4/tokenizer_config.json"
  curl -sL -o $MD/chat_template.jinja "https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/resolve/main/packed-int4/chat_template.jinja"
  curl -sL -o $MD/config.json "https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/resolve/main/packed-int4/config.json"
fi

# Arm 1: no-draft on :18001, ctx 262144, vram 12G (vendor no-draft budget)
$PY $SERVE serve --model-dir $MD --gguf $M --no-draft --max-ctx 262144 --vram-budget 12G \
  --runner $RUNNER --host 127.0.0.1 --port 18001 > $OUT/serve_nodraft.log 2>&1 &
S1=$!

# Arm 2: DFlash-2 draft on :18002, vram 16G
$PY $SERVE serve --model-dir $MD --gguf $M --draft-gguf $D --max-ctx 262144 --vram-budget 16G \
  --runner $RUNNER --host 127.0.0.1 --port 18002 > $OUT/serve_draft.log 2>&1 &
S2=$!

for i in $(seq 1 120); do
  A=$(curl -s -m 3 http://127.0.0.1:18001/v1/models 2>/dev/null | grep -c id)
  B=$(curl -s -m 3 http://127.0.0.1:18002/v1/models 2>/dev/null | grep -c id)
  [ "$A" -ge 1 ] && [ "$B" -ge 1 ] && break
  sleep 5
done
echo "READY nodraft=$A draft=$B"

P=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe.py
$PY $P 18001 12K,131K,262K $OUT/probe_nodraft.txt 2>&1 | tee $OUT/probe_nodraft.txt
$PY $P 18002 12K,131K,262K $OUT/probe_draft.txt 2>&1 | tee $OUT/probe_draft.txt

echo LANE_DONE
