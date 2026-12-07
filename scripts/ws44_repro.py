#!/usr/bin/env python3
"""WS44: T=2+MTP prompt-cache contamination repro/gate runner (server owner-managed).

Usage: ws44_repro.py PHASE [NREQ]
  PHASE: cacheon | nocacheprompt | cram0
Starts its own server (own process group, killed on exit), runs the ws40 sorted
order prefix, writes jsonl rows.
  cacheon        -> stock flags (prompt cache ON)                      [repro]
  nocacheprompt  -> server --no-cache-prompt, body omits cache_prompt [workaround A]
  cram0          -> server --cache-ram 0                              [workaround B]
"""
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PROMPTS = "/home/caimlas/ws32-prompts/lcb_msgs.json"
POISON_SHA = "29067356b968f9e2"
PORTS = {"cacheon": 18141, "nocacheprompt": 18142, "cram0": 18143, "nograph": 18147, "nogreuse": 18149, "cudagraphsoff": 18150}

phase = sys.argv[1]
nreq = int(sys.argv[2]) if len(sys.argv) > 2 else 14
port = PORTS[phase]
extra = {"cacheon": [],
         "nocacheprompt": ["--no-cache-prompt"],
         "cram0": ["--cache-ram", "0"],
         "nograph": [],
         "nogreuse": [],
         "cudagraphsoff": []}[phase]

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "2"
if phase == "nogreuse":
    env["LLAMA_GRAPH_REUSE_DISABLE"] = "1"
if phase == "cudagraphsoff":
    env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

logfile = os.path.join(RES, "ws44-%s-server.log" % phase)
log = open(logfile, "w")
args = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "off", "-c", "8192",
        "--parallel", "1", "--temp", "0", "--jinja",
        "--reasoning-format", "deepseek", "-lv", "5",
        "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"] + extra
proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                        env=env, preexec_fn=os.setsid)
try:
    t0 = time.time()
    ready = False
    while time.time() - t0 < 420:
        if proc.poll() is not None:
            raise SystemExit("server died, see %s" % logfile)
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2)
    if not ready:
        raise SystemExit("server not ready")

    msgs = json.load(open(PROMPTS))
    out = open(os.path.join(RES, "ws44-%s.jsonl" % phase), "w")
    poison = 0
    clean = 0
    for q in sorted(msgs.keys())[:nreq]:
        body = {"messages": msgs[q], "max_tokens": 4096, "temperature": 0,
                "stream": False}
        if phase != "nocacheprompt":
            body["cache_prompt"] = True
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port)
        req.add_header("Content-Type", "application/json")
        ts = time.time()
        try:
            r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(),
                                                  timeout=3600).read().decode())
            ch = r["choices"][0]
            m = ch["message"]
            txt = (m.get("reasoning_content") or "") + "||" + (m.get("content") or "")
            mm = re.search(r"(.)\1{40,}", txt)
            sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
            rec = {"q": q, "T": 2, "phase": phase,
                   "finish": ch.get("finish_reason"),
                   "wall": mm.group(1) if mm else "",
                   "pos": (mm.start() if mm else -1),
                   "poison_sha": sha == POISON_SHA,
                   "pos0_poison": bool((mm and mm.start() == 0) or sha == POISON_SHA),
                   "sha16": sha, "sec": round(time.time() - ts, 1),
                   "tok": r.get("usage", {}).get("completion_tokens")}
        except Exception as e:
            rec = {"q": q, "T": 2, "phase": phase, "err": str(e)[:150]}
        if rec.get("pos0_poison"):
            poison += 1
        else:
            clean += 1
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec), flush=True)
    out.close()
    print("WS44 %s DONE clean=%d pos0poison=%d" % (phase, clean, poison), flush=True)
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    log.close()
    print("WS44 %s server pid %s killed" % (phase, proc.pid), flush=True)
