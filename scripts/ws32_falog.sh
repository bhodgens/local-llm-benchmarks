#!/bin/bash
# WS32: run ws32_probe.py against diag or main server for FA kernel selection log.
# usage: ws32_falog.sh <T> <fa on|off> <bin: main|diag> [ntok]
set -u
export CUDA_VISIBLE_DEVICES=0
T="$1"; FA="$2"; BINCHOICE="${3:-diag}"; NTOK="${4:-512}"
if [ "$BINCHOICE" = diag ]; then
  BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda-diag/bin/llama-server
else
  BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
fi
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
PORT=18097
RES=/home/caimlas/llm-benchmarks/results
TAG="falog-T${T}-${FA}-${BINCHOICE}"
export GGML_CUDA_FA_LOG=1
pkill -f "port $PORT" 2>/dev/null
sleep 2
LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa $FA -c 8192 --parallel 1 --temp 0 \
  --jinja --reasoning-format deepseek --host 127.0.0.1 --port $PORT \
  > "$RES/ws32-$TAG-server.log" 2>&1 &
SRV=$!
ok=0
for i in $(seq 1 140); do
  sleep 3
  curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok && { ok=1; break; }
  kill -0 $SRV 2>/dev/null || break
done
if [ "$ok" != 1 ]; then echo "$TAG SERVER FAILED"; tail -15 "$RES/ws32-$TAG-server.log"; kill $SRV 2>/dev/null; exit 1; fi
echo "$TAG up $SRV"
/home/caimlas/bench-venv/bin/python /home/caimlas/llm-benchmarks/scripts/ws32_probe.py $PORT "$TAG" "$NTOK" > "$RES/ws32-$TAG-probe.log" 2>&1
RC=$?
sleep 2
kill $SRV 2>/dev/null
for i in $(seq 1 20); do kill -0 $SRV 2>/dev/null || break; sleep 1; done
grep -E "ws32 " "$RES/ws32-$TAG-server.log" | sed 's/.*ws32 //' | sort | uniq -c | sort -rn > "$RES/ws32-$TAG-kernels.txt"
head -25 "$RES/ws32-$TAG-kernels.txt"
echo "FALOG $TAG rc=$RC DONE"
