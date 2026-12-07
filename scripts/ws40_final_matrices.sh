#!/usr/bin/env bash
# WS40 final matrices on confirmed build (3589f9924): T=2 then T=3, n=20, fa off, MTP on, cache on.
set -u
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
RES=/home/caimlas/llm-benchmarks/results
PORT=18120

run_T () {
  local T=$1 TAG=$2
  export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=$T
  "$BIN" -m "$MODEL" -ngl 999 -fa off -c 8192 --parallel 1 --temp 0 --jinja \
    --reasoning-format deepseek -lv 5 --host 127.0.0.1 --port $PORT \
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1 \
    > "$RES/ws40fin-$TAG-server.log" 2>&1 &
  local SRV=$!
  echo "$TAG server pid $SRV"
  for i in $(seq 1 140); do
    curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && break
    sleep 3
  done
  curl -s -m 5 http://127.0.0.1:$PORT/props 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print('$TAG build:', d.get('build','?'), '| llama_version:', d.get('llama_version','?'))" 2>/dev/null
  python3 - "$PORT" "$TAG" "$T" << "PYEOF"
import json, re, sys, time, urllib.request, hashlib
port, tag, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
out = open("/home/caimlas/llm-benchmarks/results/ws40fin-%s.jsonl" % tag, "w")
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
        rec = {"q": q, "T": T, "finish": ch.get("finish_reason"),
               "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
               "poison_sha": sha == "29067356b968f9e2",
               "pos0_poison": bool((m and m.start() == 0) or sha == "29067356b968f9e2"),
               "sha16": sha, "sec": round(time.time()-t0,1),
               "tok": r.get("usage",{}).get("completion_tokens")}
    except Exception as e:
        rec = {"q": q, "T": T, "err": str(e)[:150]}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(json.dumps(rec), flush=True)
out.close()
print("FIN %s DONE" % tag, flush=True)
PYEOF
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  sleep 5
}

run_T 2 T2n20
run_T 3 T3n20
echo WS40-FINAL-Matrices DONE
