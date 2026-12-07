#!/usr/bin/env python3
"""WS32: cross-request contamination test. Fresh server, given FA flag + T, send:
[2727 (known-clean), 2791 (known FA-on first-waller), 2756 (known-clean), 2727 AGAIN]
If after 2791 walls, 2756/2727 wall from pos 0 with the same sha => KV contamination."""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

T   = int(sys.argv[1]); FA = sys.argv[2]; TAG = sys.argv[3]
PORT = 18096
BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES   = "/home/caimlas/llm-benchmarks/results"
BASE  = "http://127.0.0.1:%d" % PORT
def http(path, data=None, timeout=3600):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body: req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()
msgs_all = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"]="0"; env["LLAMA_LOOPED_PASSES"]=str(T)
log=open("%s/ws32-contam-%s-server.log"%(RES,TAG),"w")
proc=subprocess.Popen([BIN,"-m",MODEL,"-ngl","999","-fa",FA,"-c","8192","--parallel","1",
  "--temp","0","--jinja","--reasoning-format","deepseek","-lv","4","--host","127.0.0.1","--port",str(PORT)],
  stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    ok=0; t0=time.time()
    while time.time()-t0<420:
        if proc.poll() is not None: raise SystemExit("died")
        try:
            if json.loads(http("/health",timeout=3)): ok=1; break
        except Exception: pass
        time.sleep(3)
    if not ok: raise SystemExit("unhealthy")
    for q in ["2727","2791","2756","2727"]:
        body={"messages":msgs_all[q],"max_tokens":4096,"temperature":0,"cache_prompt":False,"stream":False}
        r=json.loads(http("/v1/chat/completions",body))
        ch=r["choices"][0]; m=ch["message"]
        txt=(m.get("reasoning_content") or "")+"||"+(m.get("content") or "")
        w=re.search(r"(.)\1{40,}",txt)
        nk=None
        try:
            slots=json.loads(http("/slots",timeout=10))
            nk=[s.get("n_cache",0) for s in slots]
        except Exception: pass
        print(json.dumps({"tag":TAG,"q":q,"tok":r.get("usage",{}).get("completion_tokens"),
            "wall":w.group(1) if w else "","pos":(w.start() if w else -1),
            "sha16":hashlib.sha256(txt.encode()).hexdigest()[:16],"n_cache":nk}),flush=True)
finally:
    proc.terminate()
    try: proc.wait(timeout=40)
    except Exception: proc.kill()
print("CONTAM", TAG, "DONE")
