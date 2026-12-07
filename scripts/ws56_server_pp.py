#!/usr/bin/env python3
"""WS56 server-harness pp/tg measurement (NEVER mix with llama-bench numbers).
usage: ws56_server_pp.py <port> <tag> <T> <ub> <model> [--mtp] [--skip N] [--posmask-on] [--tg N] [--ctk-q8]
launches llama-server, warms up, measures pp512/2048/4096 via /v1/chat/completions
cache_prompt:false reading usage timings; 3 reps median each; kills server on exit.
"""
import json, os, subprocess, sys, time, urllib.request, statistics

port=int(sys.argv[1]); tag=sys.argv[2]; T=int(sys.argv[3]); ub=int(sys.argv[4]); model=sys.argv[5]
flags=sys.argv[6:]
MTP = "--mtp" in flags
POSMASK = "--posmask-on" in flags
TG = int(flags[flags.index("--tg")+1]) if "--tg" in flags else 1
SKIP = int(flags[flags.index("--skip")+1]) if "--skip" in flags else 0
Q8KV = "--ctk-q8" in flags
DEPTH = int(flags[flags.index("--depth")+1]) if "--depth" in flags else 0

BIN="/home/caimlas/git/posmask-eval/build/bin/llama-server"
RES="/home/caimlas/llm-benchmarks/results/ws56pf"
env=dict(os.environ)
env["CUDA_VISIBLE_DEVICES"]="0"
env["GGML_CUDA_BATCH_INVARIANT"]="1"
env["LLAMA_LOOPED_PASSES"]=str(T)
if not POSMASK: env["LLAMA_ATTN_POS_MASK_DISABLE"]="1"
if SKIP: env["LLAMA_MTP_PREFILL_SKIP"]=str(SKIP)

args=[BIN,"-m",model,"-ngl","999","-fa","on","-c","8192","-b","2048","-ub",str(ub),
      "--parallel","1","--temp","0","--jinja","--host","127.0.0.1","--port",str(port)]
if Q8KV: args += ["--cache-type-k","q8_0","--cache-type-v","q8_0"]
if MTP: args += ["--spec-type","draft-mtp","--spec-draft-n-max","3","--spec-draft-n-min","0","--spec-draft-p-min","0.1"]
log=open("%s/server-%s.log"%(RES,tag),"w")
proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)

def http(path,data=None,timeout=900):
    req=urllib.request.Request("http://127.0.0.1:%d%s"%(port,path))
    body=json.dumps(data).encode() if data is not None else None
    if body: req.add_header("Content-Type","application/json")
    with urllib.request.urlopen(req,body,timeout=timeout) as r:
        return json.loads(r.read().decode())

try:
    t0=time.time(); ok=False
    while time.time()-t0<300:
        if proc.poll() is not None:
            raise SystemExit("server died: "+open("%s/server-%s.log"%(RES,tag),errors="ignore").read()[-400:])
        try:
            if http("/health",timeout=3).get("status") in ("ok","no error"): ok=True; break
        except Exception: pass
        time.sleep(2)
    if not ok: raise SystemExit("not healthy in 300s")

    unit="the quick brown fox jumps over lazy dogs "
    def chat(content,max_tokens):
        return http("/v1/chat/completions",{"messages":[{"role":"user","content":content}],
                     "max_tokens":max_tokens,"temperature":0,"cache_prompt":False,"stream":False})
    # calibrate tokens-per-char
    r=chat(unit*45,1)
    tn=r["usage"]["prompt_tokens"]; tpcl=tn/(len(unit)*45)
    content=unit*45
    out=open("%s/S-%s.jsonl"%(RES,tag),"a")
    for n in (512,2048,4096):
        if DEPTH: pass
        # converge token count to n
        for _ in range(4):
            r=chat(content,1)
            got=r["usage"]["prompt_tokens"]
            if abs(got-n)<=max(8,int(0.02*n)): break
            chars=max(50,int(len(content)*n/max(got,1)))
            content=(unit*(chars//len(unit)))
        # optional depth prefill (not counted in pp timing)
        if DEPTH and n==4096:
            pass
        rates=[]; gen_rates=[]; gns=[]
        for rep in range(3):
            r=chat(content,TG)
            tm=r.get("timings") or {}
            pn=tm.get("prompt_n", r["usage"]["prompt_tokens"]); pms=tm.get("prompt_ms")
            if not pms: raise SystemExit("no timings: "+json.dumps(tm))
            rates.append(pn/(pms/1000.0))
            if TG>1 and tm.get("predicted_n"):
                gen_rates.append(tm["predicted_n"]/(tm["predicted_ms"]/1000.0)); gns.append(tm["predicted_n"])
        rec={"tag":tag,"model":os.path.basename(model),"T":T,"ub":ub,"mtp":MTP,"skip":SKIP,
             "posmask":"on" if POSMASK else "off","q8kv":Q8KV,"target_pp":n,"real_pp":pn,
             "median":round(statistics.median(rates),2),"rates":[round(x,1) for x in rates],
             "tg":round(statistics.median(gen_rates),2) if gen_rates else None,
             "tg_rates":[round(x,1) for x in gen_rates],"gen_n":gns[:1]}
        out.write(json.dumps(rec)+"\n"); out.flush()
        print(json.dumps(rec))
    out.close()
finally:
    proc.terminate()
    for _ in range(20):
        if proc.poll() is not None: break
        time.sleep(1)
    if proc.poll() is None: proc.kill()
