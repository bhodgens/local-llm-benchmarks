#!/bin/bash
# runquery.sh <BIN> <PASSES> <GPU> <PORT> <FLAGS...>   -- starts server, health-waits, queries, writes /tmp/res.bin PORT, kills server
BIN=$1; PASSES=$2; GPU=$3; PORT=$4; shift 4
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
LOG=/home/caimlas/llm-benchmarks/results/loopmatrix/rq-$PORT.log
rm -f $LOG
env CUDA_VISIBLE_DEVICES=$GPU LLAMA_LOOPED_PASSES=$PASSES LLAMA_LOOPED_DISABLE_LORA=1 \
  $BIN -m $MODEL -ngl 999 "$@" -c 16384 --parallel 1 --jinja --host 127.0.0.1 --port $PORT >$LOG 2>&1 &
SRV=$!
up=0
for i in $(seq 1 300); do
  if curl -s -m 2 http://127.0.0.1:$PORT/health >/dev/null 2>&1; then up=1; break; fi
  if ! kill -0 $SRV 2>/dev/null; then echo "SERVER_DIED" >> /tmp/res.$PORT; tail -5 $LOG >> /tmp/res.$PORT; exit 1; fi
  sleep 1
done
if [ $up = 0 ]; then echo "NO_HEALTH" > /tmp/res.$PORT; kill $SRV 2>/dev/null; exit 1; fi
BODY='{"messages":[{"role":"user","content":"Write a Python function that reverses a list"}],"max_tokens":128,"seed":42,"temperature":0.0,"stream":false,"cache_prompt":false}'
RESP=$(curl -s -m 900 -X POST http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$BODY")
echo "$RESP" > /tmp/resp.$PORT
python3 -c "
import json,sys,re
try: j=json.load(open('/tmp/resp.$PORT'))
except Exception as e: open('/tmp/res.$PORT','w').write('JSONFAIL %s\n'%e); sys.exit(0)
msg=j['choices'][0]['message']
raw=(msg.get('reasoning_content') or '')+'||'+(msg.get('content') or '')
m=re.search(r'(.)\1{40,}',raw)
open('/tmp/res.$PORT','w').write('WALL:%s@%s\nFINISH:%s\nSAMPLE:%s\n'%(
    m.group(1) if m else 'NONE', m.start() if m else -1,
    j['choices'][0].get('finish_reason'), raw[:300]))
"
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo DONE
