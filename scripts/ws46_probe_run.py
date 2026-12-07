#!/usr/bin/env python3
"""WS46 h0-injection + v2-probe runner. Uses a configurable BIN.
Usage: ws46_probe_run.py PORT BIN TAG ORDER CAPS EXTRA_ENV_JSON"""
import hashlib, json, os, re, signal, subprocess, sys, time, urllib.request

PORT = int(sys.argv[1])
BIN = sys.argv[2]
TAG = sys.argv[3]
ORDER = sys.argv[4].split(",")
CAPS = [int(c) for c in sys.argv[5].split(",")]
EXTRA_ENV = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
RES = "/home/caimlas/llm-benchmarks/results"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
PROMPTS = "/home/caimlas/ws32-prompts/lcb_msgs.json"
POISON = "29067356b968f9e2"

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "2"
env.update(EXTRA_ENV)

logfile = os.path.join(RES, "ws46-%s-server.log" % TAG)
log = open(logfile, "w")
argv = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "off", "-c", "8192",
    "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "4", "--host", "127.0.0.1", "--port", str(PORT),
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
    "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"]
if EXTRA_ENV.get("NOMTP") == "1":
    argv = [a for a in argv if not a.startswith("--spec")]
    env.pop("NOMTP", None)
proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
try:
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    else:
        print("SERVER TIMEOUT", flush=True)
    msgs = json.load(open(PROMPTS))
    out = open(os.path.join(RES, "ws46-%s.jsonl" % TAG), "w")
    poison = 0
    for q, cap in zip(ORDER, CAPS):
        body = {"messages": msgs[q], "max_tokens": cap if cap > 0 else 4096,
                "temperature": 0, "cache_prompt": True, "stream": False}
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
            if rec["poison"]:
                poison += 1
        except Exception as e:
            rec = {"q": q, "tag": TAG, "err": str(e)[:120]}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(json.dumps(rec), flush=True)
        with open(logfile, "a") as la:
            la.write("WS46MARK after %s\n" % q); la.flush()
    out.close()
    print("WS46 %s DONE poison=%d/%d" % (TAG, poison, len(ORDER)), flush=True)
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
