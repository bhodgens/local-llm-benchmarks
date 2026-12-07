#!/usr/bin/env python3
"""WS32: exact repro of the ws30 FA-on walling matrix, with per-request prompt token counts,
run against one server (fresh slot per request via cache off) with given flags."""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

T   = int(sys.argv[1])
FA  = sys.argv[2]
CTK = sys.argv[3]
CTV = sys.argv[4]
TAG = sys.argv[5]
ENVEXTRA = sys.argv[6] if len(sys.argv) > 6 else ""
PORT = 18096
BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES   = "/home/caimlas/llm-benchmarks/results"
BASE  = "http://127.0.0.1:%d" % PORT
QIDS  = ["2727","2756","2777","2785","2791","2800","2812","2844"]  # 7 FA-on wallers + 1 clean control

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
    k, v = ENVEXTRA.split("=", 1); env[k] = v
log = open("%s/ws32-repro-%s-server.log" % (RES, TAG), "w")
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", FA, "-ctk", CTK, "-ctv", CTV,
    "-c", "8192", "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "4", "--host", "127.0.0.1", "--port", str(PORT)],
    stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    ok = 0; t0 = time.time()
    while time.time() - t0 < 420:
        if proc.poll() is not None: raise SystemExit("server died")
        try:
            if json.loads(http("/health", timeout=3)): ok = 1; break
        except Exception: pass
        time.sleep(3)
    if not ok: raise SystemExit("not healthy")
    rec = open("%s/ws32-repro-%s.jsonl" % (RES, TAG), "w")
    for q in QIDS:
        msgs = msgs_all[q]
        body = {"messages": msgs, "max_tokens": 4096,
                "temperature": 0, "cache_prompt": False, "stream": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]; msg = ch["message"]
        txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
        m = re.search(r"(.)\1{40,}", txt)
        out = {"tag": TAG, "T": T, "fa": FA, "ctk": CTK, "q": q, "sec": round(time.time()-t0, 1),
               "tok": r.get("usage", {}).get("completion_tokens"), "finish": ch.get("finish_reason"),
               "wall": m.group(1) if m else "", "wall_pos": (m.start() if m else -1),
               "sha16": hashlib.sha256(txt.encode()).hexdigest()[:16], "chars": len(txt)}
        print(json.dumps(out), flush=True)
        rec.write(json.dumps(out) + "\n"); rec.flush()
    rec.close()
finally:
    proc.terminate()
    try: proc.wait(timeout=40)
    except Exception: proc.kill()
print("REPROCELL", TAG, "DONE")
