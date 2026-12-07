#!/usr/bin/env python3
"""WS30 validation driver (runs on socrates).
Cells, one fresh server each (port 18098):
  V1 = C3b repro on the fixed build: omega0-vendorhead, T=2, MTP on (ws25 spec flags),
       requests in WS28 C3b order: long_1, long_2, long_3, long_4, long_1(repeat), short_1
       @2048 (short 1024). PASS criterion: final healthy req (short_1) acceptance > 0.3;
       and on E6-style walling, long_1-rep (the C3b exhibit) should no longer be dead-from-0
       unless IT walls on its own.
  V2 = E3 rerun with BOTH fixes: rawloop, T=1, MTP on, long_1 @2048. Expect acc ~0.45,
       ~76 t/s (no regression).
Stdlib only. Kill by PID. Mirrors ws29_drive.py mechanics.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
RES   = "/home/caimlas/llm-benchmarks/results"
PROMPTS = "/home/caimlas/ws28-prompts"
PORT  = 18098
BASE  = "http://127.0.0.1:%d" % PORT
SPEC  = ["--spec-type","draft-mtp","--spec-draft-n-min","0","--spec-draft-n-max","3","--spec-draft-p-min","0.1"]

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
        if time.time()-t0>1500: break
    th.join(timeout=30)
    for _ in range(20):
        st=slot_state()
        if not st or not st["processing"]: break
        time.sleep(1)
    time.sleep(1)
    d1,a1=metrics(); rec["gen"]=d1-d0; rec["acc"]=a1-a0; rec["error"]=err[0]

def wall_rec(text):
    m = re.search(r"(.)\1{60,}", text or "")
    return (m.group(1), len(m.group(0))) if m else None

def run_cell(name, model, T, jobs, lv=6):
    out  = "%s/ws30-%s.json" % (RES, name)
    logf = "%s/ws30-%s-server.log" % (RES, name)
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"]="0"; env["LLAMA_LOOPED_PASSES"]=str(T)
    args = [BIN,"-m",model,"-ngl","999","-fa","on","-c","8192",
            "--parallel","1","--temp","0","-lv",str(lv),"--jinja","--reasoning-format","deepseek",
            "--metrics","--host","127.0.0.1","--port",str(PORT)] + SPEC
    lf = open(logf,"w")
    proc = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    cell = {"cell":name,"model":model,"T":T,"pid":proc.pid,"requests":[]}
    print("=== cell", name, "pid", proc.pid, flush=True)
    try:
        ok=False; t0=time.time()
        while time.time()-t0 < 300:
            try:
                if '"status":"ok"' in http("/health",timeout=5): ok=True; break
            except Exception: pass
            time.sleep(3)
        if not ok:
            cell["error"]="server failed to start"; print(cell["error"], flush=True); return cell
        for pf, ntok in jobs:
            rec={"file":pf,"ntok":ntok}
            run_request(pf, ntok, rec)
            ratio = (rec["acc"]/rec["gen"]) if rec.get("gen") else -1
            w = wall_rec(rec.get("tail","") or "")
            rec["wall"]=list(w) if w else None
            cell["requests"].append(rec)
            print("%s %s gen=%d acc=%d ratio=%.3f tps=%s wall=%s" % (
                name, pf, rec.get("gen",0), rec.get("acc",0), ratio,
                rec.get("tps"), w), flush=True)
            json.dump(cell, open(out,"w"), indent=1)
    finally:
        proc.terminate()
        try: proc.wait(timeout=60)
        except Exception: proc.kill()
        lf.close()
    json.dump(cell, open(out,"w"), indent=1)
    print("CELL", name, "DONE", flush=True)
    return cell

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    OMV = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
    RAW = "/home/caimlas/models/looped-rawloop.gguf"
    if which in ("all","V1"):
        # exact C3b order (ws28 json): req5 = long_1 replay, the 15/6090 (0.002) exhibit
        run_cell("V1-C3b-postfix", OMV, 2,
                 [("long_1",2048),("long_2",2048),("long_3",2048),("long_4",2048),
                  ("long_1",2048),("long_2",2048)], lv=6)
    if which in ("all","V3"):
        # exact C1b/E6 order on rawloop (walls near-deterministic): pre-pending_h-fix long_2/3
        # were dead from step 0 via the leak; post-fix they must be healthy (>0.3)
        run_cell("V3-C1b-postfix", RAW, 2,
                 [("long_1",16),("long_1",2048),("long_2",2048),("long_3",2048)], lv=6)
    if which in ("all","V2"):
        run_cell("V2-E3-T1-postfix", RAW, 1, [("long_1",2048)], lv=6)
