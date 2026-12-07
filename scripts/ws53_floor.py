#!/usr/bin/env python3
"""WS53 C5 noise floor on ship model (CUDA): dense-vs-dense (fa-on vs fa-off,
both LLAMA_ATTN_POS_MASK_DISABLE=1, BI=1) teacher-forced per-token logprob deltas.
C5 flip bar = 2x this floor. Uses llama-server /completion n_probs=2."""
import json, os, re, subprocess, sys, time, urllib.request

RES = "/home/caimlas/llm-benchmarks/results"
BUILD = "/home/caimlas/git/posmask-eval/build"
SHIP = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
PROMPTS = ["The quick brown fox jumps", "Explain KV cache batching in one paragraph.",
           "def solve(n):", "Q: capital of France?"]

def wait_idle():
    while subprocess.run(["pgrep","-x","llama-cli"]).returncode==0 or \
          subprocess.run(["pgrep","-x","llama-server"]).returncode==0 or \
          subprocess.run(["pgrep","-x","llama-bench"]).returncode==0:
        time.sleep(60)

def run_side(fa, port, tag):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="0", GGML_CUDA_BATCH_INVARIANT="1",
               LLAMA_ATTN_POS_MASK_DISABLE="1", LLAMA_LOOPED_PASSES="3")
    wait_idle()
    log = open(f"{RES}/ws53-floor-{tag}-server.log","w")
    proc = subprocess.Popen([f"{BUILD}/bin/llama-server","-m",SHIP,"-ngl","999","-fa",fa,
        "-c","8192","--parallel","1","--temp","0","--host","127.0.0.1","--port",str(port)],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        base=f"http://127.0.0.1:{port}"
        ok=False
        for _ in range(150):
            if proc.poll() is not None: raise SystemExit("server died")
            try:
                if json.loads(urllib.request.urlopen(base+"/health",timeout=3).read()).get("status")=="ok":
                    ok=True; break
            except Exception: pass
            time.sleep(2)
        if not ok: raise SystemExit("not healthy")
        # teacher-forced texts: prompt + greedy continuation from ws53 gap cells
        texts=[]
        for pi,p in enumerate(PROMPTS):
            # reuse the on-side stream body (strip chrome) as common TF prefix
            src=None
            for cand in [f"{RES}/ws53-t3mtpfix.on.p2.txt", f"{RES}/ws53-ws53x-T1mtp-p1.off.txt",
                         f"{RES}/ws53-gate1-on.txt"]:
                pass
            cont = open([f"{RES}/ws53-ws53x-T3mtp-p3.off.txt",
                         f"{RES}/ws53-ws53x-T1mtp-p1.off.txt",
                         f"{RES}/ws53-t3mtpfix.off.p2.txt",
                         f"{RES}/ws53-stockfix.off.p3.txt"][pi], errors="ignore").read()
            cont = re.sub(r"[|\-\\/+]\x08","",cont).replace("Loading model...","")
            cont = re.sub(r"▄▄ ▄▄\n.*","",cont,flags=re.S)
            cont = cont.strip()[:1200]
            texts.append(p + "\n" + cont)
        res={}
        for pi,tf in enumerate(texts):
            body={"prompt":tf,"temperature":0,"n_predict":1,"n_probs":2,"post_sampling_probs":False}
            req=urllib.request.Request(base+"/completion",
                data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
            r=json.loads(urllib.request.urlopen(req,timeout=900).read())
            rows=[]
            for g in r.get("completion_probabilities",[]):
                for ch in g.get("content",[]):
                    rows.append((ch["prob"], ch.get("top_tokens") or ch.get("tokens")))
            res[pi]=rows
        json.dump(res, open(f"{RES}/ws53-floor-{tag}.json","w"))
        print(tag,"rows per prompt:", [len(v) for v in res.values()], flush=True)
    finally:
        proc.terminate()
        for _ in range(30):
            if proc.poll() is not None: break
            time.sleep(1)
        if proc.poll() is None: proc.kill()

run_side("on", 45899, "faon")
run_side("off", 45901, "faoff")

A=json.load(open(f"{RES}/ws53-floor-faon.json"))
B=json.load(open(f"{RES}/ws53-floor-faoff.json"))
import math
stats=[]
for pi in A:
    for (pa,ta),(pb,tb) in zip(A[pi],B[pi]):
        la=math.log(max(pa,1e-9)); lb=math.log(max(pb,1e-9))
        stats.append(abs(la-lb))
stats.sort()
n=len(stats)
print(f"TF1 top-token |dlogprob| dense fa-on vs fa-off: n={n} mean={sum(stats)/n:.4f} p95={stats[int(n*0.95)]:.4f} max={stats[-1]:.4f}")
json.dump({"n":n,"mean":sum(stats)/n,"p95":stats[int(n*0.95)],"max":stats[-1]},
          open(f"{RES}/ws53-floor-summary.json","w"))
print("WS53-FLOOR DONE")
