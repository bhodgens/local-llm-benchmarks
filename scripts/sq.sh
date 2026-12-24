#!/bin/bash
# run_server_query.sh <BIN> <PASSES> <GPU> <PORT> <FLAGS...>
BIN=$1; PASSES=$2; GPU=$3; PORT=$4; shift 4
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
LOG=/tmp/sq-$PORT.log
rm -f $LOG
env CUDA_VISIBLE_DEVICES=$GPU LLAMA_LOOPED_PASSES=$PASSES LLAMA_LOOPED_DISABLE_LORA=1 \
  $BIN -m $MODEL -ngl 999 "$@" -c 16384 --parallel 1 --jinja \
  --host 127.0.0.1 --port $PORT >$LOG 2>&1 &
SRV=$!
# health wait
for i in $(seq 1 300); do
  if curl -s -m 2 http://127.0.0.1:$PORT/health >/dev/null 2>&1; then break; fi
  if ! kill -0 $SRV 2>/dev/null; then echo "SERVER DIED"; tail -20 $LOG; exit 1; fi
  sleep 1
done
BODY="{\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python function that reverses a list\"}],\"max_tokens\":128,\"seed\":42,\"temperature\":0.0,\"stream\":false,\"cache_prompt\":false}"
RESP=$(curl -s -m 900 -X POST http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$BODY")
echo "$RESP" | python3 -c "
import sys,json,re
try:
  j=json.load(sys.stdin)
except Exception as e:
  print('JSONFAIL',e); sys.exit(0)
msg=j['choices'][0]['message']
raw=(msg.get('reasoning_content') or '')+'||'+(msg.get('content') or '')
m=re.search(r'(.)\1{40,}',raw)
print('WALL:'+(m.group(1) if m else 'NONE')+'@'+(str(m.start()) if m else '-1'))
print('FINISH:'+str(j['choices'][0].get('finish_reason')))
print('SAMPLE:'+raw[:300])
"
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
