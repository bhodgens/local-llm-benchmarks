#!/usr/bin/env python3
"""WS44 gate (f): prompt-cache HIT sanity on the final ec4c88b7a build."""
import json, os, re, signal, subprocess, time, urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PORT = 18152

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "2"

log = open(os.path.join(RES, "ws44-cachehit-server.log"), "w")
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
    msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
    q = "1873_A"  # clean 2008-tok request; second call must reuse cache
    for i in range(2):
        body = {"messages": msgs[q], "max_tokens": 128, "temperature": 0,
                "cache_prompt": True, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT)
        req.add_header("Content-Type", "application/json")
        ts = time.time()
        r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(), timeout=900).read().decode())
        timings = r.get("timings", {})
        print(json.dumps({"iter": i, "prompt_n": timings.get("prompt_n"),
                          "predicted": timings.get("predicted"),
                          "sec": round(time.time()-ts, 1)}), flush=True)
    # also fire a follow-on DIFFERENT prompt to confirm restore path behavior on final build
    body = {"messages": msgs["1873_B"], "max_tokens": 128, "temperature": 0,
            "cache_prompt": True, "stream": False}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT)
    req.add_header("Content-Type", "application/json")
    r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(), timeout=900).read().decode())
    print(json.dumps({"iter": 2, "q": "1873_B", "prompt_n": r.get("timings", {}).get("prompt_n")}), flush=True)
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(timeout=90)
    except Exception:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception: pass
    log.close()
txt = open(os.path.join(RES, "ws44-cachehit-server.log")).read()
print("found-better-prompt count:", len(re.findall(r"found better prompt", txt)), flush=True)
print("saving-prompt count:", len(re.findall(r"saving prompt", txt)), flush=True)
print("scrubbed count:", len(re.findall(r"scrubbed", txt)), flush=True)
print("CACHEHIT DONE", flush=True)
