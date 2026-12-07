#!/usr/bin/env python3
"""WS40: cross-request wall-contamination repro under -fa off + draft-mtp at looped T.
Order: [2791 (known waller w/ MTP), 2727 (known-clean), 2727 again].
If req2/3 wall from pos 0 with identical sha => cross-request contamination.
Usage: ws40_repro.py T FA TAG [MTPON|MTPOFF] [ENVK=V]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

T   = int(sys.argv[1])
FA  = sys.argv[2]
TAG = sys.argv[3]
MTP = sys.argv[4] if len(sys.argv) > 4 else "MTPON"
ENVEXTRA = sys.argv[5] if len(sys.argv) > 5 else ""
PORT = int(os.environ.get("WS40_PORT", "18097"))
BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES   = "/home/caimlas/llm-benchmarks/results"
BASE  = "http://127.0.0.1:%d" % PORT
ORDER = os.environ.get("WS40_ORDER", "1873_A,1873_B,1873_D,1883_B,2727").split(",")

def http(path, data=None, timeout=3600):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body: req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

msgs_all = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = str(T)
if ENVEXTRA:
    for pair in ENVEXTRA.split(","):
        k, v = pair.split("=", 1); env[k] = v

cmd = [BIN, "-m", MODEL, "-ngl", "999", "-fa", FA, "-c", "8192", "--parallel", "1",
       "--temp", "0", "--jinja", "--reasoning-format", "deepseek", "-lv", "4",
       "--host", "127.0.0.1", "--port", str(PORT)]
if MTP == "MTPON":
    cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
            "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"]

log = open("%s/ws40-%s-server.log" % (RES, TAG), "w")
proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    ok = 0; t0 = time.time()
    while time.time() - t0 < 420:
        if proc.poll() is not None: raise SystemExit("server died")
        try:
            if json.loads(http("/health", timeout=3)): ok = 1; break
        except Exception: pass
        time.sleep(3)
    if not ok: raise SystemExit("not healthy")
    for q in ORDER:
        body = {"messages": msgs_all[q], "max_tokens": 4096,
                "temperature": 0, "cache_prompt": bool(int(os.environ.get("WS40_CACHE","1"))), "stream": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]; msg = ch["message"]
        txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
        m = re.search(r"(.)\1{40,}", txt)
        nk = None
        try:
            slots = json.loads(http("/slots", timeout=10))
            nk = [s.get("n_cache", 0) for s in slots]
        except Exception: pass
        print(json.dumps({"tag": TAG, "T": T, "fa": FA, "mtp": MTP, "q": q,
            "sec": round(time.time()-t0, 1),
            "tok": r.get("usage", {}).get("completion_tokens"),
            "finish": ch.get("finish_reason"),
            "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
            "sha16": hashlib.sha256(txt.encode()).hexdigest()[:16],
            "chars": len(txt), "n_cache": nk}), flush=True)
finally:
    proc.terminate()
    try: proc.wait(timeout=40)
    except Exception: proc.kill()
print("WS40 REPRO", TAG, "DONE")
