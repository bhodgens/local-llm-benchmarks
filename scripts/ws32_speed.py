#!/usr/bin/env python3
"""WS32 speed ladder: for each (T, fa, mtp) config: fresh llama-server, fixed prompt,
256-tok greedy x3, median tok/s from print_timing + wall check. Serial, clean GPU.
usage: ws32_speed.py [port]
"""
import json, os, re, signal, statistics, subprocess, sys, time, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18093
BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES   = "/home/caimlas/llm-benchmarks/results"
BASE  = "http://127.0.0.1:%d" % PORT
PROMPT = open("/home/caimlas/ws28-prompts/long_1.txt").read()
SPEC  = ["--spec-type","draft-mtp","--spec-draft-n-max","3","--spec-draft-n-min","0","--spec-draft-p-min","0.1"]
# (T, fa, mtp): headline per new objective. T=1 stays fa on.
CONFIGS = [(1,"on","on"),(1,"on","off"),(2,"off","on"),(2,"off","off"),(3,"off","on"),(3,"off","off")]
rec = open("%s/ws32-speed-ladder.jsonl" % RES, "a")

def http(path, data=None, timeout=1800):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body: req.add_header("Content-Type","application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

for T, FA, MTP in CONFIGS:
    tag = "T%d-fa%s-%s" % (T, FA, MTP)
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"]="0"; env["LLAMA_LOOPED_PASSES"]=str(T)
    logp = "%s/ws32-speed-%s-server.log" % (RES, tag)
    log = open(logp,"w")
    args=[BIN,"-m",MODEL,"-ngl","999","-fa",FA,"-c","8192","--parallel","1","--temp","0",
          "--jinja","--reasoning-format","deepseek","-lv","4","--no-warmup",
          "--host","127.0.0.1","--port",str(PORT)]
    if MTP=="on": args+=SPEC
    proc=subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    try:
        ok=0; t0=time.time()
        while time.time()-t0<420:
            if proc.poll() is not None: raise SystemExit(tag+": server died")
            try:
                if json.loads(http("/health",timeout=3)): ok=1; break
            except Exception: pass
            time.sleep(3)
        if not ok: raise SystemExit(tag+": unhealthy")
        vals=[]; walls=0
        for rep in range(3):
            body={"messages":[{"role":"user","content":PROMPT}],"max_tokens":256,
                  "temperature":0,"cache_prompt":False,"stream":False}
            r=json.loads(http("/v1/chat/completions",body))
            m=r["choices"][0]["message"]
            txt=(m.get("reasoning_content") or "")+(m.get("content") or "")
            if re.search(r"(.)\1{40,}",txt): walls+=1
            vals.append(r.get("usage",{}).get("completion_tokens",0)/max(0.1,(r.get("timings") or {}).get("predicted_ms",float("nan"))/1000) if (r.get("timings") or {}).get("predicted_ms") else None)
        time.sleep(2)
        log.flush()
        # fallback / cross-check: print_timing lines
        pt=[float(x.group(1)) for x in re.finditer(r"\|\s+eval time =.*?([0-9.]+) tokens per second\)", open(logp,errors="ignore").read())]
        pt=[v for v in pt if v>0]
        out={"tag":tag,"T":T,"fa":FA,"mtp":MTP,"timings_tps":[round(v,1) for v in vals if v],
             "median_tps": round(statistics.median([v for v in vals if v]),2) if any(vals) else None,
             "print_timing_last3": pt[-3:], "walls": walls}
        print(json.dumps(out), flush=True)
        rec.write(json.dumps(out)+"\n"); rec.flush()
    finally:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(timeout=60)
        except Exception:
            try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception: pass
        log.close()
    time.sleep(6)
rec.close()
print("LADDER DONE")
