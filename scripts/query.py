#!/usr/bin/env python3
import json, sys, time, urllib.request, re
PORT = sys.argv[1]
prompt = sys.argv[2] if len(sys.argv) > 2 else "Write a Python function that reverses a list"
mtp = len(sys.argv) > 3 and sys.argv[3] == "on"
BASE = "http://127.0.0.1:%s" % PORT
def http(path, data=None, timeout=600):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body: req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()
for _ in range(240):
    try:
        http("/health"); break
    except Exception:
        time.sleep(1)
else:
    print("SERVER NEVER UP"); sys.exit(1)
print("health OK")
body = {"messages":[{"role":"user","content":prompt}],
        "max_tokens":128,"seed":42,"temperature":0.0,"stream":False,"cache_prompt":False}
r = http("/v1/chat/completions", body)
j = json.loads(r)
msg = j["choices"][0]["message"]
raw = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
m = re.search(r"(.)\1{40,}", raw)
print("WALL:", m.group(1) if m else "NONE", "at", m.start() if m else -1, "finish:", j["choices"][0].get("finish_reason"))
print("USAGE:", j.get("usage"))
print("---SAMPLE---")
print(raw[:500])
with open("/home/caimlas/llm-benchmarks/results/loopmatrix/repro-out.txt","w") as f:
    f.write("WALL:%s@%s\n" % (m.group(1) if m else "", m.start() if m else -1))
    f.write("FINISH:%s\n" % j["choices"][0].get("finish_reason"))
    f.write("---\n" + raw + "\n")
