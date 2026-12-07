#!/usr/bin/env python3
"""WS45 runner: variants of the WS44 cacheon repro with env knobs.

Usage: ws45_runs.py VARIANT [NREQ]
  base       -> current build, WS44 flags (repro baseline, expect 6 pos0-poison)
  8req       -> first 8 requests only (order bisect per WS44 sec 0)
  noconvfuse -> GGML_CUDA_GDN_GATHER_FUSION=0
  nol8       -> GGML_CUDA_GDN_L8=0 GGML_CUDA_GDN_L8P=0 (stock scalar kernel)
  nogather   -> disable conv+gdn fused gather paths via env
"""
import hashlib, json, os, re, signal, subprocess, sys, time, urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PROMPTS = "/home/caimlas/ws32-prompts/lcb_msgs.json"
POISON_SHA = "29067356b968f9e2"
PORTS = {"base": 18161, "8req": 18162, "noconvfuse": 18163, "nol8": 18164,
         "fixguard": 18165, "fixguard2": 18166, "nograp": 18167, "cudagraphsoff": 18168}

variant = sys.argv[1]
nreq = int(sys.argv[2]) if len(sys.argv) > 2 else 20
port = PORTS[variant]

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "2"
if variant == "noconvfuse":
    env["GGML_CUDA_GDN_GATHER_FUSION"] = "0"
if variant == "nol8":
    env["GGML_CUDA_GDN_L8"] = "0"
    env["GGML_CUDA_GDN_L8P"] = "0"
if variant == "cudagraphsoff":
    env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

logfile = os.path.join(RES, "ws45-%s-server.log" % variant)
log = open(logfile, "w")
args = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "off", "-c", "8192",
        "--parallel", "1", "--temp", "0", "--jinja",
        "--reasoning-format", "deepseek", "-lv", "3",
        "--host", "127.0.0.1", "--port", str(port),
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"]
proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                        env=env, preexec_fn=os.setsid)
myPid = proc.pid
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
    out = open(os.path.join(RES, "ws45-%s.jsonl" % variant), "w")
    poison = 0
    for q in sorted(msgs.keys())[:nreq]:
        body = {"messages": msgs[q], "max_tokens": 4096, "temperature": 0,
                "cache_prompt": True, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port)
        req.add_header("Content-Type", "application/json")
        ts = time.time()
        try:
            r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(),
                                                  timeout=3600).read().decode())
            ch = r["choices"][0]; m = ch["message"]
            txt = (m.get("reasoning_content") or "") + "||" + (m.get("content") or "")
            mm = re.search(r"(.)\1{40,}", txt)
            sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
            rec = {"q": q, "variant": variant, "T": 2,
                   "sec": round(time.time()-ts, 1),
                   "wall": mm.group(1) if mm else "",
                   "pos": (mm.start() if mm else -1),
                   "poison_sha": sha == POISON_SHA,
                   "pos0_poison": bool((mm and mm.start() == 0) or sha == POISON_SHA),
                   "sha16": sha, "finish": ch.get("finish_reason"),
                   "tok": r.get("usage", {}).get("completion_tokens")}
            if rec["pos0_poison"]:
                poison += 1
        except Exception as e:
            rec = {"q": q, "variant": variant, "err": str(e)[:150]}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(json.dumps(rec), flush=True)
    out.close()
    print("WS45 %s DONE pos0poison=%d n=%d" % (variant, poison, nreq), flush=True)
finally:
    try:
        os.killpg(os.getpgid(myPid), signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(myPid), signal.SIGKILL)
        except Exception:
            pass
    log.close()
    print("WS45 %s server killed" % variant, flush=True)
