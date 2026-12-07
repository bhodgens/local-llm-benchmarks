#!/usr/bin/env python3
"""WS44 gate (c): T=3 quick recheck, 5 requests, MTP on, cache on, final build."""
import json, os, re, signal, subprocess, time, urllib.request, hashlib

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PORT = 18153
POISON = "29067356b968f9e2"

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "3"

log = open(os.path.join(RES, "ws44-t3check-server.log"), "w")
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "off", "-c", "8192",
    "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "4", "--host", "127.0.0.1", "--port", str(PORT),
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
    "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"],
    stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
try:
    t0 = time.time()
    while time.time() - t0 < 420:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
    out = open(os.path.join(RES, "ws44-t3check.jsonl"), "w")
    for q in ["1873_A", "1873_D", "1883_B", "2727", "2756"]:
        body = {"messages": msgs[q], "max_tokens": 4096, "temperature": 0,
                "cache_prompt": True, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT)
        req.add_header("Content-Type", "application/json")
        ts = time.time()
        r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(), timeout=3600).read().decode())
        ch = r["choices"][0]; m = ch["message"]
        txt = (m.get("reasoning_content") or "") + "||" + (m.get("content") or "")
        mm = re.search(r"(.)\1{40,}", txt)
        sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
        rec = {"q": q, "T": 3, "finish": ch.get("finish_reason"),
               "wall": mm.group(1) if mm else "", "pos": (mm.start() if mm else -1),
               "pos0_poison": bool((mm and mm.start() == 0) or sha == POISON),
               "sha16": sha, "sec": round(time.time()-ts, 1)}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(json.dumps(rec), flush=True)
    out.close()
    print("T3CHECK DONE", flush=True)
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(timeout=90)
    except Exception:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception: pass
    log.close()
print("server killed", flush=True)
