#!/usr/bin/env bash
# WS40 fix gates: n=20 lcb20 matrix T=3 then T=2 (fa off, MTP on), plus 6-req interleave.
set -u
BIN=/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server
MODEL=/home/caimlas/models/looped-omega0-vendorhead.gguf
RES=/home/caimlas/llm-benchmarks/results
PORT=18115
mkdir -p "$RES/ws40-gate"

run_T () {
  local T=$1 TAG=$2
  export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=$T
  "$BIN" -m "$MODEL" -ngl 999 -fa off -c 8192 --parallel 1 --temp 0 --jinja \
    --reasoning-format deepseek -lv 5 --host 127.0.0.1 --port $PORT \
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1 \
    > "$RES/ws40-gate-$TAG-server.log" 2>&1 &
  local SRV=$!
  for i in $(seq 1 140); do
    curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && break
    sleep 3
  done
  python3 - "$PORT" "$TAG" "$T" << "PYEOF"
import json, re, sys, time, urllib.request, hashlib
port, tag, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
out = open("/home/caimlas/llm-benchmarks/results/ws40-gate-%s.jsonl" % tag, "w")
poison = 0; clean = 0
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
        wall = m.group(1) if m else ""; pos = m.start() if m else -1
        sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
        rec = {"q": q, "T": T, "finish": ch.get("finish_reason"), "wall": wall, "pos": pos,
               "sha16": sha, "sec": round(time.time()-t0,1), "tok": r.get("usage",{}).get("completion_tokens")}
        if sha == "29067356b968f9e2" or (wall and pos == 0): poison += 1
        else: clean += 1
    except Exception as e:
        rec = {"q": q, "T": T, "err": str(e)[:120]}
        poison += 0
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(json.dumps(rec), flush=True)
out.close()
print("GATE %s clean=%d poison=%d" % (tag, clean, poison), flush=True)
PYEOF
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
}

# 6-request interleave (3 wall-capable + 3 healthy)
export CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=3
"$BIN" -m "$MODEL" -ngl 999 -fa off -c 8192 --parallel 1 --temp 0 --jinja \
  --reasoning-format deepseek -lv 5 --host 127.0.0.1 --port $PORT \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1 \
  > "$RES/ws40-gate-inter6-server.log" 2>&1 &
SRV=$!
for i in $(seq 1 140); do curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && break; sleep 3; done
for q in 1873_A 2727 1873_D 2756 1883_B 2844; do
  python3 /home/caimlas/llm-benchmarks/scripts/ws40_one.py $PORT $q cache inter6 3 MTPON
done
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null

run_T 3 T3n20
run_T 2 T2n20
echo WS40-GATES DONE
