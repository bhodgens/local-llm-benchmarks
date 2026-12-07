#!/usr/bin/env python3
"""WS45 pair/minimal-order probe runner: ordered qid subset, env LLAMA_WS44_PROBE+WS45_PROBE."""
import hashlib, json, os, re, signal, subprocess, sys, time, urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PROMPTS = "/home/caimlas/ws32-prompts/lcb_msgs.json"
POISON = "29067356b968f9e2"
PORT = int(sys.argv[1])
ORDER = sys.argv[2].split(",")  # ordered qid list
TAG = sys.argv[3]
EXTRA_ENV = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "2"
env["LLAMA_WS44_PROBE"] = "1"
env["LLAMA_WS45_PROBE"] = "1"
env.update(EXTRA_ENV)

logfile = os.path.join(RES, "ws45-%s-server.log" % TAG)
log = open(logfile, "w")
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "off", "-c", "8192",
    "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "5", "--host", "127.0.0.1", "--port", str(PORT),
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
    msgs = json.load(open(PROMPTS))
    out = open(os.path.join(RES, "ws45-%s.jsonl" % TAG), "w")
    poison = 0
    for q in ORDER:
        body = {"messages": msgs[q], "max_tokens": 4096, "temperature": 0,
                "cache_prompt": True, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT)
        req.add_header("Content-Type", "application/json")
        ts = time.time()
        try:
            r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(), timeout=3600).read().decode())
            ch = r["choices"][0]; m = ch["message"]
            txt = (m.get("reasoning_content") or "") + "||" + (m.get("content") or "")
            mm = re.search(r"(.)\1{40,}", txt)
            sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
            rec = {"q": q, "tag": TAG, "sec": round(time.time()-ts, 1),
                   "wall": mm.group(1) if mm else "", "pos": (mm.start() if mm else -1),
                   "sha16": sha, "poison": sha == POISON, "finish": ch.get("finish_reason")}
            if rec["poison"] or rec["pos"] == 0:
                poison += 1
        except Exception as e:
            rec = {"q": q, "tag": TAG, "err": str(e)[:120]}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(json.dumps(rec), flush=True)
        with open(logfile, "a") as la:
            la.write("WS45PROBE MARK after %s\n" % q); la.flush()
    out.close()
    print("WS45 %s DONE poison=%d/%d" % (TAG, poison, len(ORDER)), flush=True)
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    log.close()
    print("server killed", flush=True)
