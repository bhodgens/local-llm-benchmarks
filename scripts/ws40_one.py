#!/usr/bin/env python3
"""WS40: one chat request against a running server, print result JSON line.
Usage: ws40_one.py PORT QID CACHE TAG T MTP
CACHE = cache|nocache
"""
import hashlib, json, re, sys, time, urllib.request

PORT, QID, CACHE, TAG, T, MTP = sys.argv[1:7]
msgs_all = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
body = {"messages": msgs_all[QID], "max_tokens": 4096, "temperature": 0,
        "cache_prompt": CACHE == "cache", "stream": False}
req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % PORT)
req.add_header("Content-Type", "application/json")
t0 = time.time()
with urllib.request.urlopen(req, json.dumps(body).encode(), timeout=3600) as r:
    resp = json.loads(r.read().decode())
ch = resp["choices"][0]; msg = ch["message"]
txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
m = re.search(r"(.)\1{40,}", txt)
print(json.dumps({"tag": TAG, "T": int(T), "fa": "off", "mtp": MTP, "cache": CACHE,
    "q": QID, "sec": round(time.time()-t0, 1),
    "tok": resp.get("usage", {}).get("completion_tokens"),
    "finish": ch.get("finish_reason"),
    "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
    "sha16": hashlib.sha256(txt.encode()).hexdigest()[:16],
    "chars": len(txt)}), flush=True)
