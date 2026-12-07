#!/bin/bash
# WS32 isolation: probe cell with explicit KV cache types + FA setting.
# usage: ws32_iso.sh <tag> <fa on|off> <ctk> <ctv> [T] [ntok]
set -u
export CUDA_VISIBLE_DEVICES=0
TAG="$1"; FA="$2"; CTK="$3"; CTV="$4"; T="${5:-2}"; NTOK="${6:-2048}"
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
PORT=18097
RES=/home/caimlas/llm-benchmarks/results
pkill -f "port $PORT" 2>/dev/null
sleep 2
LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 -fa $FA -ctk $CTK -ctv $CTV \
  -c 8192 --parallel 1 --temp 0 --jinja --reasoning-format deepseek \
  --host 127.0.0.1 --port $PORT > "$RES/ws32-$TAG-server.log" 2>&1 &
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
kill $SRV 2>/dev/null
for i in $(seq 1 20); do kill -0 $SRV 2>/dev/null || break; sleep 1; done
grep -E "flash_attn|cache_type|kv " "$RES/ws32-$TAG-server.log" | grep -iE "flash|type" | head -4
cat "$RES/ws32-$TAG-probe.log" | /home/caimlas/bench-venv/bin/python -c "
import json,sys
for l in sys.stdin:
    try: r=json.loads(l)
    except: continue
    print(r.get('prompt'), r.get('sec'), 'WALL='+r.get('wall','') if r.get('wall') else 'clean', r.get('finish'), r.get('chars'))"
echo "ISO $TAG rc=$RC DONE"
