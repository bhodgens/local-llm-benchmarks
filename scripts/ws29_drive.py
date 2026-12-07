#!/usr/bin/env python3
"""WS29 driver: reproduce cliff + sticky contamination + T=1 long question.
Cells (each = one fresh llama-server unless stated):
  E1 rawloop T=2 MTP-on  -lv 6 : long_2 (2048) THEN short_1 (1024) in SAME server  [sticky death test]
  E2 rawloop T=2 MTP-OFF       : long_2 (2048)                                     [per-step cost baseline]
  E3 rawloop T=1 MTP-on  -lv 6 : long_1 (2048)                                     [T=1 question]
Stdlib only. Kill by PID. Port 18099.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
RES   = "/home/caimlas/llm-benchmarks/results"
PROMPTS = "/home/caimlas/ws28-prompts"
PORT  = 18099
BASE  = "http://127.0.0.1:%d" % PORT
SPEC  = ["--spec-type","draft-mtp","--spec-draft-n-max","3","--spec-draft-n-min","0","--spec-draft-p-min","0.1"]

def http(path, data=None, timeout=60):
    req = urllib.request.Request(BASE + path)
    body = None
    if data is not None:
        body = json.dumps(data).encode(); req.add_header("Content-Type","application/json")
        req.get_method = lambda: "POST"
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

def metrics():
    t = http("/metrics", timeout=10); d = {}
    for k in ("spec_decode_num_draft_tokens_total","spec_decode_num_accepted_tokens_total"):
        m = re.search(re.escape(k) + r" (\d+)", t); d[k] = int(m.group(1)) if m else 0
    return d["spec_decode_num_draft_tokens_total"], d["spec_decode_num_accepted_tokens_total"]

def slot_state():
    try: slots = json.loads(http("/slots", timeout=10))
    except Exception: return None
    for s in slots:
        nt = s.get("next_token") or []
        ng = nt[0].get("n_decoded", 0) if nt else 0
        return {"processing": s.get("is_processing", False), "n_gen": ng}
    return None

def run_request(pf, ntok, rec):
    prompt = open(os.path.join(PROMPTS, pf + ".txt")).read()
    d0, a0 = metrics()
    body = {"messages":[{"role":"user","content":prompt}], "max_tokens":ntok,
            "temperature":0, "cache_prompt":False, "stream":False}
    err=[None]
    def send():
        try:
            r = json.loads(http("/v1/chat/completions", body, timeout=3600))
            ch = r.get("choices",[{}])[0].get("message",{})
            txt = (ch.get("reasoning") or "") + (ch.get("content") or "")
            rec["content_len"]=len(txt); rec["head"]=txt[:200]; rec["tail"]=txt[-200:]
            rec["tps"]=r.get("timings",{}).get("predicted_per_second")
        except Exception as e: err[0]=repr(e)
    th=threading.Thread(target=send,daemon=True); th.start()
    t0=time.time()
    while th.is_alive():
        time.sleep(1.0)
        try:
            d,a=metrics(); st=slot_state(); ng=st["n_gen"] if st else 0
            rec.setdefault("samples",[]).append([round(time.time()-t0,1),ng,d-d0,a-a0])
        except Exception: pass
        if time.time()-t0>1200: break
    th.join(timeout=30)
    for _ in range(20):
        st=slot_state()
        if not st or not st["processing"]: break
        time.sleep(1)
    time.sleep(1)
    d1,a1=metrics(); rec["gen"]=d1-d0; rec["acc"]=a1-a0; rec["error"]=err[0]

def run_cell(name, T, spec, lv, jobs):
    out = "%s/ws29-%s.json" % (RES, name)
    logf = "%s/ws29-%s-server.log" % (RES, name)
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"]="0"; env["LLAMA_LOOPED_PASSES"]=str(T)
    args = [BIN,"-m","/home/caimlas/models/looped-rawloop.gguf","-ngl","999","-fa","on","-c","8192",
            "--parallel","1","--temp","0","-lv",str(lv),"--jinja","--reasoning-format","deepseek",
            "--metrics","--host","127.0.0.1","--port",str(PORT)] + (SPEC if spec else [])
    print("=== cell", name, "spec", bool(spec), flush=True)
    lf=open(logf,"w"); proc=subprocess.Popen(args,env=env,stdout=lf,stderr=subprocess.STDOUT)
    try:
        t0=time.time(); ok=False
        while time.time()-t0<300:
            try:
                if '"status":"ok"' in http("/health",timeout=5): ok=True; break
            except Exception: pass
            time.sleep(3)
        if not ok: print("SERVER FAILED",name,flush=True); return
        depth=None
        for line in open(logf,errors="ignore"):
            m=re.search(r"looped graph passes = (\d+)",line)
            if m: depth=int(m.group(1))
        print("depth:",depth,flush=True)
        cell={"cell":name,"T":T,"spec":bool(spec),"depth":depth,"pid":proc.pid,"requests":[]}
        for pf,ntok in jobs:
            rec={"file":pf}
            run_request(pf,ntok,rec)
            cell["requests"].append(rec)
            print("req %s: gen=%d acc=%d ratio=%.4f tps=%s err=%s"%(pf,rec["gen"],rec["acc"],
                  (rec["acc"]/rec["gen"]) if rec["gen"] else -1,rec.get("tps"),rec["error"]),flush=True)
            json.dump(cell,open(out,"w"),indent=1)
    finally:
        proc.terminate()
        try: proc.wait(timeout=30)
        except Exception: proc.kill()
        lf.close(); time.sleep(4)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv)>1 else "all"
    if which in ("all","E1"):
        run_cell("E1-rawloop-T2-sticky", 2, True, 6, [("long_2",2048),("short_1",1024)])
    if which in ("all","E2"):
        run_cell("E2-rawloop-T2-mtpoff", 2, False, 4, [("long_2",2048)])
    if which in ("all","E3"):
        run_cell("E3-rawloop-T1-long", 1, True, 6, [("long_1",2048)])
    print("ALL DONE", flush=True)
