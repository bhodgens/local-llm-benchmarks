#!/bin/bash
# ws35_run.sh — one-command measurement cell for WS32/WS33 CUDA validation runs.
#
# USAGE:
#   ws35_run.sh <model.gguf> <T:1|2|3> <mtp:on|off> <promptset> <outdir> [--dry-run] [--fa on|off] [--ctx N] [--ntok N]
#
# promptset: "lcb20" (ws25 LiveCodeBench 20-problem set) or a directory of
# *.txt prompts (ws28-prompts style, driven with llama-cli -s sessions).
#
# Runs the server (LLAMA_LOOPED_PASSES=$T, -lv 5 when mtp on so ws35_curve.py
# gets per-call lines), drives the workload, then calls:
#   ws35_curve.py   (acceptance decay verdict)      ws35_paired.py (vs baseline tok/s)
#   ws35_quality.py (pass matrix + walls)           and writes $OUTDIR/cell.json summary.
#
# --dry-run echoes every command without touching the GPU. THAT IS THE ONLY
# MODE WS35 tested; live cells are WS32/WS33's job when the GPU is free.
# Do not modify existing scripts; this file is new (ws35_ prefix).
set -u

BIN=${BIN:-/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server}
CLI=${CLI:-/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-cli}
SCRIPTS=${SCRIPTS:-/home/caimlas/llm-benchmarks/scripts}
BENCH_PY=${BENCH_PY:-/home/caimlas/bench-venv/bin/python}
LCB_DIR=${LCB_DIR:-/home/caimlas/git/LiveCodeBench}
PORT=${PORT:-18085}
PROXY_PORT=${PROXY_PORT:-18086}
CTX=8192
NTOK=4096
FA=on
DRY=0

[ $# -lt 5 ] && { grep '^# ' "$0" | head -8; exit 2; }
MODEL=$1; T=$2; MTP=$3; PROMPTS=$4; OUTDIR=$5; shift 5
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1;;
    --fa) shift 0;; # value consumed below via paired loop
    --ctx=*) CTX=${a#--ctx=};;
    --ntok=*) NTOK=${a#--ntok=};;
    --fa=*) FA=${a#--fa=};;
    --port=*) PORT=${a#--port=};;
    --proxy-port=*) PROXY_PORT=${a#--proxy-port=};;
    *) echo "unknown arg $a" >&2; exit 2;;
  esac
done
case "$T" in 1|2|3) ;; *) echo "T must be 1|2|3" >&2; exit 2;; esac
case "$MTP" in on|off) ;; *) echo "mtp must be on|off" >&2; exit 2;; esac
TAG="$(basename "$MODEL" .gguf)-T${T}-mtp${MTP}-fa${FA}"
LV=4; [ "$MTP" = on ] && LV=5

run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else eval "$@"; fi; }

SRV_ARGS="CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=$T \"$BIN\" -m \"$MODEL\" -ngl 999 -fa $FA \
  -c $CTX --parallel 1 --temp 0 -lv $LV --jinja --reasoning-format deepseek \
  --host 127.0.0.1 --port $PORT"
[ "$MTP" = on ] && SRV_ARGS="$SRV_ARGS --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1"

echo "WS35 CELL $TAG -> $OUTDIR (dry=$DRY)"
[ "$DRY" = 0 ] && mkdir -p "$OUTDIR"
run "$SRV_ARGS > \"$OUTDIR/$TAG-server.log\" 2>&1 &"

if [ "$DRY" = 0 ]; then
  SRV_PID=$!
  trap 'kill $SRV_PID 2>/dev/null' EXIT
  ok=0
  for i in $(seq 1 160); do sleep 3
    curl -s "http://127.0.0.1:$PORT/health" | grep -q ok && { ok=1; break; }
    kill -0 $SRV_PID 2>/dev/null || break
  done
  [ "$ok" != 1 ] && { echo "SERVER FAILED"; tail -25 "$OUTDIR/$TAG-server.log"; exit 1; }
fi

if [ "$PROMPTS" = lcb20 ]; then
  # LiveCodeBench 20-problem quality cell (ws25/ws32 pattern, via proxy for finish_reason)
  if [ "$DRY" = 0 ]; then
    WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG="$OUTDIR/$TAG-proxy.jsonl" WS6_PROXY_PORT=$PROXY_PORT \
      "$BENCH_PY" "$SCRIPTS/loopedqwen-ws6-proxy.py" > "$OUTDIR/$TAG-proxy.log" 2>&1 &
    PROXY_PID=$!
    trap 'kill $PROXY_PID $SRV_PID 2>/dev/null' EXIT
    for i in $(seq 1 60); do sleep 2
      curl -s "http://127.0.0.1:$PROXY_PORT/health" | grep -q '"ok"' && break; done
    export OPENAI_KEY=none OPENAI_BASE_URL="http://127.0.0.1:$PROXY_PORT/v1" HF_ALLOW_CODE_EVAL=1
    SRC_DIR="$LCB_DIR/output/Bonsai-2.5-27B PTQ1_0 (V100)"
    [ -d "$SRC_DIR" ] && mv "$SRC_DIR" "$OUTDIR/prevcopy-$(date +%s)"
    (cd "$LCB_DIR" && "$BENCH_PY" "$HOME/ws25_run.py" --model "local/bonsai25-ptq1-v100" \
      --scenario codegeneration --release_version release_latest --n 1 \
      --temperature 0.0 --max_tokens "$NTOK" --openai_timeout 1800 --evaluate \
      > "$OUTDIR/$TAG-lcb.log" 2>&1)
    [ -d "$SRC_DIR" ] && { mkdir -p "$OUTDIR/lcb"; cp -r "$SRC_DIR" "$OUTDIR/lcb/$TAG"; }
    kill $PROXY_PID 2>/dev/null
  else
    echo "+ WS6_BACKEND=127.0.0.1:$PORT WS6_PROXY_LOG=$OUTDIR/$TAG-proxy.jsonl WS6_PROXY_PORT=$PROXY_PORT $BENCH_PY $SCRIPTS/loopedqwen-ws6-proxy.py"
    echo "+ (cd $LCB_DIR && $BENCH_PY \$HOME/ws25_run.py --model local/bonsai25-ptq1-v100 --scenario codegeneration --release_version release_latest --n 1 --temperature 0.0 --max_tokens $NTOK --openai_timeout 1800 --evaluate > $OUTDIR/$TAG-lcb.log 2>&1)"
  fi
else
  # raw prompt-dir cell: llama-cli -s sessions (only echoed in dry-run; NEVER launched here)
  [ -d "$PROMPTS" ] || [ "$DRY" = 1 ] || { echo "promptset dir not found: $PROMPTS" >&2; exit 2; }
  for f in "$PROMPTS"/*.txt; do
    BASE=$(basename "$f" .txt)
    MTPFLAGS=""; [ "$MTP" = on ] && MTPFLAGS="--spec-type draft-mtp --spec-draft-n-max 3 -lv 5"
    run "\"$CLI\" -m \"$MODEL\" -ngl 999 -fa $FA -c $CTX --temp 0 -s 42 -n $NTOK \
      --jinja --reasoning-format deepseek $MTPFLAGS \
      -f \"$f\" --log-file \"$OUTDIR/$TAG-$BASE-cli.log\" > \"$OUTDIR/$TAG-$BASE-cli.out\" 2>&1"
  done
fi

# ---- parsers (never start the GPU; pure log analysis) ----
run "\"$BENCH_PY\" \"$SCRIPTS/ws35_curve.py\" \"$OUTDIR/$TAG-server.log\" --json \"$OUTDIR/$TAG-curve.json\" > \"$OUTDIR/$TAG-curve.txt\" 2>&1"
run "\"$BENCH_PY\" \"$SCRIPTS/ws35_paired.py\" \"$TAG=$OUTDIR/$TAG-server.log\" --json \"$OUTDIR/$TAG-speed.json\" > \"$OUTDIR/$TAG-speed.txt\" 2>&1"
[ "$PROMPTS" = lcb20 ] && run "\"$BENCH_PY\" \"$SCRIPTS/ws35_quality.py\" --from-ws25 \"$OUTDIR\" \"$TAG\" --json \"$OUTDIR/$TAG-quality.json\" > \"$OUTDIR/$TAG-quality.txt\" 2>&1 || true"
echo "WS35 CELL $TAG DONE"
