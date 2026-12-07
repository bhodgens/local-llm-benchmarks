#!/usr/bin/env python3
"""WS53 C5 noise floor v2: dense fa-on vs fa-off (both DISABLE=1, BI=1, T=3) on ship model.
Server restarted per side; /completion n_probs=2 over 4 teacher-forced texts; stats top-token |dlogprob|."""
import json, os, re, subprocess, sys, time, urllib.request, math

RES = "/home/caimlas/llm-benchmarks/results"
BUILD = "/home/caimlas/git/posmask-eval/build"
SHIP = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
PROMPTS = ["The quick brown fox jumps", "Explain KV cache batching in one paragraph.",
           "def solve(n):", "Q: capital of France?"]
SRCS = ["ws53-stockfix2.off.txt", "ws53-ws53x-T1mtp-p1.off.txt",
        "ws53-t3mtpfix.off.p2.txt", "ws53-ws53x-T1mtp-p3.off.txt"]

def clean(p):
    t = open(p, errors="ignore").read()
    t = re.sub(r"[|\-\\/+]\x08", "", t).replace("Loading model...", "")
    t = re.sub(r"▄▄ ▄▄\n.*", "", t, flags=re.S)
    t = re.sub(r"\|\s*Prompt:.*?t/s\s*\|\s*Generation:.*?t/s\s*\]|\[\s*Prompt:.*?t/s\s*\]", "", t, flags=re.S)
    return re.sub(r"\s+", " ", t).strip()

def wait_idle():
    while (subprocess.run(["pgrep","-x","llama-cli"]).returncode == 0
           or subprocess.run(["pgrep","-x","llama-server"]).returncode == 0
           or subprocess.run(["pgrep","-x","llama-bench"]).returncode == 0):
        time.sleep(60)

def probe_side(fa, port, tag):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="0", GGML_CUDA_BATCH_INVARIANT="1",
               LLAMA_ATTN_POS_MASK_DISABLE="1", LLAMA_LOOPED_PASSES="3")
    wait_idle()
    log = open(f"{RES}/ws53-floor2-{tag}-server.log", "w")
    proc = subprocess.Popen([f"{BUILD}/bin/llama-server", "-m", SHIP, "-ngl", "999",
        "-fa", fa, "-c", "8192", "--parallel", "1", "--temp", "0",
        "--host", "127.0.0.1", "--port", str(port)],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(150):
            if proc.poll() is not None:
                raise SystemExit("server died: " + open(f"{RES}/ws53-floor2-{tag}-server.log").read()[-300:])
            try:
                if json.loads(urllib.request.urlopen(base + "/health", timeout=3).read()).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(2)
        res = {}
        for pi, (p, src) in enumerate(zip(PROMPTS, SRCS)):
            tf = p + " " + clean(f"{RES}/{src}")[:1500]
            body = {"prompt": tf, "temperature": 0, "n_predict": 1, "n_probs": 2,
                    "post_sampling_probs": False}
            req = urllib.request.Request(base + "/completion",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=900).read())
            rows = []
            for g in r.get("completion_probabilities", []):
                if "top_tokens" in g:
                    toks = g["top_tokens"]
                    rows.append([(t["index"], t.get("logprob", math.log(max(t["prob"],1e-9)))) for t in toks])
            res[pi] = rows
        json.dump(res, open(f"{RES}/ws53-floor2-{tag}.json", "w"))
        print(tag, "rows:", {k: len(v) for k, v in res.items()}, flush=True)
    finally:
        proc.terminate()
        for _ in range(30):
            if proc.poll() is not None:
                break
            time.sleep(1)
        if proc.poll() is None:
            proc.kill()

probe_side("on", 45911, "faon")
probe_side("off", 45913, "faoff")

A = json.load(open(f"{RES}/ws53-floor2-faon.json"))
B = json.load(open(f"{RES}/ws53-floor2-faoff.json"))
stats = []
for pi in A:
    for ra, rb in zip(A[pi], B[pi]):
        if ra and rb:
            la0 = ra[0][1]
            lb0 = rb[0][1]
            stats.append(abs(la0 - lb0))
n = len(stats)
if n == 0:
    print("NO ROWS — dumping shapes", flush=True)
    sys.exit(1)
stats.sort()
summ = {"n": n, "mean": sum(stats)/n, "p95": stats[int(n*0.95)], "max": stats[-1]}
summ["c5_bar_2x"] = 2*summ["max"]
json.dump(summ, open(f"{RES}/ws53-floor2-summary.json", "w"), indent=1)
print("FLOOR2", summ, flush=True)
print("WS53-FLOOR2 DONE")
