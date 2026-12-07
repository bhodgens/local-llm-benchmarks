#!/usr/bin/env python3
"""WS25 VRAM probe: peak GPU0 memory for stock-MTP-on and looped T=1/2/3 MTP-on
(transplanted head). Starts server at -lv 4, waits health, runs ONE 256-token
request (ignore_eos) while sampling nvidia-smi every 1s, records peak MiB,
extracts KV/RS/compute buffer sizes + depth marker from the log, shuts down.
GPU0 only. No src changes."""
import json, os, re, signal, subprocess, sys, time, urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODELS = "/home/caimlas/models"
RES = "/home/caimlas/llm-benchmarks/results"
PORT = 18355
CTX = 8192
SPEC = ["--spec-type", "draft-mtp", "--spec-draft-n-min", "0",
        "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.1"]
RE_KV = re.compile(r"KV buffer size =\s*([\d.]+) MiB")
RE_RS = re.compile(r"RS buffer size =\s*([\d.]+) MiB")
RE_CP = re.compile(r"compute buffer size =\s*([\d.]+) MiB")
PROMPT = ("Implement Dijkstra's shortest path in Python with a heapq priority queue, "
          "then explain the complexity of each step carefully.")

def gpu0_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                          "-i", "0"], capture_output=True, text=True, timeout=15).stdout.strip()
    return int(out.splitlines()[0])

def probe(tag, model, passes):
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = "0"
    if passes is not None:
        env["LLAMA_LOOPED_PASSES"] = str(passes)
    else:
        env.pop("LLAMA_LOOPED_PASSES", None)
    logp = f"{RES}/ws25mem-{tag}-server.log"
    cmd = [BIN, "-m", f"{MODELS}/{model}", "-ngl", "999", "-fa", "on", "-c", str(CTX),
           "--parallel", "1", "--temp", "0", "--host", "127.0.0.1", "--port", str(PORT),
           "--no-warmup", "-lv", "4", "--alias", "ws25mem"] + SPEC
    if "--jinja" not in cmd and passes is not None:
        cmd += ["--jinja", "--reasoning-format", "deepseek"]
    lf = open(logp, "w")
    base = gpu0_used()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    lf.close()
    res = {"tag": tag, "model": model, "passes": passes, "gpu0_before": base, "peak": base}
    try:
        ok = False
        t0 = time.time()
        while time.time() - t0 < 420 and proc.poll() is None:
            time.sleep(2)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                    if b"ok" in r.read():
                        ok = True; break
            except Exception:
                pass
            res["peak"] = max(res["peak"], gpu0_used())
        res["health"] = ok
        txt = open(logp, errors="replace").read()
        res["bufs"] = {"KV": RE_KV.findall(txt), "RS": RE_RS.findall(txt), "compute": RE_CP.findall(txt)}
        res["mtp_loaded"] = "speculative decoding enabled: draft-mtp" in txt
        res["passes_marker"] = re.findall(r"looped graph passes = (\d+)", txt)[:4]
        # one request, sampling during
        body = json.dumps({"prompt": PROMPT, "max_tokens": 256, "temperature": 0.0,
                           "top_k": 1, "ignore_eos": True, "cache_prompt": False,
                           "stream": False}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions",
                                     data=body, headers={"Content-Type": "application/json"})
        samp_stop = [False]
        def sampler():
            while not samp_stop[0]:
                try: res["peak"] = max(res["peak"], gpu0_used())
                except Exception: pass
                time.sleep(1.0)
        import threading
        th = threading.Thread(target=sampler, daemon=True); th.start()
        t1 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.loads(r.read())
            u = d.get("usage", {})
            res["req"] = {"completion": u.get("completion_tokens"), "wall_s": round(time.time() - t1, 1)}
        except Exception as e:
            res["req"] = {"error": repr(e)}
        samp_stop[0] = True; th.join(5)
        txt = open(logp, errors="replace").read()
        res["bufs"] = {"KV": RE_KV.findall(txt), "RS": RE_RS.findall(txt), "compute": RE_CP.findall(txt)}
        res["ckpt"] = len(re.findall(r"created speculative checkpoint ", txt))
        res["gpu0_after"] = gpu0_used()
        return res
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try: proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=30)
        time.sleep(5)

CELLS = [
    ("stock_mtpon", "Bonsai-PTQ1_0-stock.gguf", None),
    ("t1_mtpon", "looped-omega0-vendorhead.gguf", 1),
    ("t2_mtpon", "looped-omega0-vendorhead.gguf", 2),
    ("t3_mtpon", "looped-omega0-vendorhead.gguf", 3),
]
out = []
for tag, model, passes in CELLS:
    print(f"=== probe {tag} {model} T={passes}", flush=True)
    r = probe(tag, model, passes)
    print("RESULT " + json.dumps(r), flush=True)
    out.append(r)
json.dump(out, open(f"{RES}/ws25-mem-results.json", "w"), indent=1)
print("WS25 MEM DONE")
