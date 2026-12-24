#!/usr/bin/env python3
"""Stage a full single-ssh run: launch server foreground, health-wait, query, terminate."""
import json, subprocess, sys, time, urllib.request, re, os, signal

BIN = sys.argv[1]
PASSES = sys.argv[2]
GPU = sys.argv[3]
PORT = int(sys.argv[4])
QPROMPT = sys.argv[5] if len(sys.argv) > 5 else "Write a Python function that reverses a list"
MTP = len(sys.argv) > 6 and sys.argv[6] == "on"
FLAGS = sys.argv[7] if len(sys.argv) > 7 else "-fa on"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
BASE = "http://127.0.0.1:%d" % PORT

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["LLAMA_LOOPED_PASSES"] = PASSES
env["LLAMA_LOOPED_DISABLE_LORA"] = "1"

cmd = [BIN, "-m", MODEL, "-ngl", "999"] + FLAGS.split() + ["-c", "16384",
       "--parallel", "1", "--jinja", "-lv", "3", "--metrics",
       "--host", "127.0.0.1", "--port", str(PORT)]
if MTP:
    cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
            "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"]
logf = "/home/caimlas/llm-benchmarks/results/loopmatrix/stage-%s-%s-g%s.log" % (PASSES, GPU, PORT)
srv = subprocess.Popen(cmd, env=env, stdout=open(logf, "w"), stderr=subprocess.STDOUT)
try:
    for _ in range(240):
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                if r.status == 200: break
        except Exception:
            pass
        if srv.poll() is not None:
            print("SERVER EXITED rc", srv.returncode); sys.exit(1)
        time.sleep(1)
    def http(path, data=None, timeout=600):
        req = urllib.request.Request(BASE + path)
        body = json.dumps(data).encode() if data is not None else None
        if body: req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, body, timeout=timeout) as r:
            return r.read().decode()
    body = {"messages":[{"role":"user","content":QPROMPT}],
            "max_tokens":128,"seed":42,"temperature":0.0,"stream":False,"cache_prompt":False}
    r = http("/v1/chat/completions", body)
    j = json.loads(r)
    msg = j["choices"][0]["message"]
    raw = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
    m = re.search(r"(.)\1{40,}", raw)
    print("WALL:%s@%s" % (m.group(1) if m else "NONE", m.start() if m else -1))
    print("FINISH:", j["choices"][0].get("finish_reason"))
    print("USAGE:", j.get("usage"))
    print("SAMPLESTART:" + raw[:400])
    # mtp acceptance from metrics print_timing is in server log; dump last lines
finally:
    srv.terminate()
    try: srv.wait(timeout=20)
    except Exception: srv.kill()
