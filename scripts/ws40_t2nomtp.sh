#!/usr/bin/env bash
# WS40 T=2 MTP-off matrix (residual-leak discriminator) on final build.
set -u
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
RES=/home/caimlas/llm-benchmarks/results
PORT=18122
export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=2
"$BIN" -m "$MODEL" -ngl 999 -fa off -c 8192 --parallel 1 --temp 0 --jinja \
  --reasoning-format deepseek -lv 4 --host 127.0.0.1 --port $PORT \
  > "$RES/ws40fin-T2nomtp-server.log" 2>&1 &
SRV=$!
echo "server pid $SRV"
for i in $(seq 1 140); do
  curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && break
  sleep 3
done
python3 - "$PORT" << "PYEOF"
import json, re, sys, time, urllib.request, hashlib
port = sys.argv[1]
msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
out = open("/home/caimlas/llm-benchmarks/results/ws40fin-T2nomtp.jsonl", "w")
for q in sorted(msgs.keys())[:20]:
    body = {"messages": msgs[q], "max_tokens": 4096, "temperature": 0,
            "cache_prompt": True, "stream": False}
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port)
    req.add_header("Content-Type", "application/json")
    t0 = time.time()
    try:
        r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(), timeout=3600).read().decode())
        ch = r["choices"][0]; msg = ch["message"]
        txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
        m = re.search(r"(.)\1{40,}", txt)
        sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
        rec = {"q": q, "T": 2, "mtp": "off", "finish": ch.get("finish_reason"),
               "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
               "pos0_poison": sha == "29067356b968f9e2" or bool(m and m.start() == 0),
               "sha16": sha, "sec": round(time.time()-t0,1),
               "tok": r.get("usage",{}).get("completion_tokens")}
    except Exception as e:
        rec = {"q": q, "T": 2, "mtp": "off", "err": str(e)[:150]}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(json.dumps(rec), flush=True)
out.close()
print("T2NOMTP DONE", flush=True)
PYEOF
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo WS40-T2NOMTP EXIT
