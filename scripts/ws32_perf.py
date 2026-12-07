#!/usr/bin/env python3
"""WS32 validation: MTP on/off paired throughput + long-gen acceptance curves + cross-request stability.
One server per cell, fixed flags + depth + FA setting from argv. Stdlib only.
usage: ws32_perf.py <T> <fa on|off> <mtp on|off> [port]
Outputs jsonl: /home/caimlas/llm-benchmarks/results/ws32-perf-T{T}-{fa}-{mtp}.jsonl
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

T   = int(sys.argv[1])
FA  = sys.argv[2]           # on/off
MTP = sys.argv[3]           # on/off
PORT= int(sys.argv[4]) if len(sys.argv) > 4 else 18095
BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES   = "/home/caimlas/llm-benchmarks/results"
PROMPTS = "/home/caimlas/ws28-prompts"
BASE  = "http://127.0.0.1:%d" % PORT
SPEC  = ["--spec-type","draft-mtp","--spec-draft-n-max","3","--spec-draft-n-min","0","--spec-draft-p-min","0.1"] if MTP=="on" else []
TAG   = "T%d-%s-%s" % (T, FA, MTP)
OUT   = "%s/ws32-perf-%s.jsonl" % (RES, TAG)

def http(path, data=None, timeout=1800):
    req = urllib.request.Request(BASE + path)
    body = None
    if data is not None:
        body = json.dumps(data).encode(); req.add_header("Content-Type","application/json")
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
        if s.get("id") != 0: continue
        nt = s.get("next_token") or []
        ng = nt[0].get("n_decoded", 0) if nt else s.get("n_decoded", 0)
        return {"processing": s.get("is_processing", False), "n_gen": ng}
    return None

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = str(T)
log = open("%s/ws32-perf-%s-server.log" % (RES, TAG), "w")
proc = subprocess.Popen([BIN,"-m",MODEL,"-ngl","999","-fa",FA,"-c","8192","--parallel","1",
    "--temp","0","--jinja","--reasoning-format","deepseek","--metrics","-lv","5",
    "--host","127.0.0.1","--port",str(PORT)] + SPEC,
    stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    ok = 0
    t0 = time.time()
    while time.time() - t0 < 420:
        if proc.poll() is not None: raise SystemExit("server died: " + open(log.name).read()[-500:])
        try:
            if json.loads(http("/health", timeout=3)).get("status") in ("ok", "no error"): ok = 1; break
        except Exception: pass
        time.sleep(3)
    if not ok: raise SystemExit("server not healthy in time")
    rec = open(OUT, "w")

    def run(pf, ntok, kind):
        prompt = open(os.path.join(PROMPTS, pf + ".txt")).read()
        d0, a0 = metrics() if MTP == "on" else (0, 0)
        body = {"messages":[{"role":"user","content":prompt}], "max_tokens":ntok,
                "temperature":0, "cache_prompt":False, "stream":False}
        samples = []
        stop = threading.Event()
        def sampler():
            while not stop.is_set():
                time.sleep(5)
                try:
                    d, a = metrics()
                    st = slot_state()
                    samples.append([round(time.time()-t0,1), st["n_gen"] if st else 0, d-d0, a-a0])
                except Exception: pass
        t0 = time.time()
        sh = threading.Thread(target=sampler, daemon=True); sh.start()
        r = json.loads(http("/v1/chat/completions", body))
        stop.set()
        sec = time.time() - t0
        ch = r["choices"][0]; msg = ch["message"]
        txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
        m = re.search(r"(.)\1{40,}", txt)
        out = {"kind":kind,"prompt":pf,"ntok":ntok,"sec":round(sec,1),
               "completion_tokens": r.get("usage",{}).get("completion_tokens"),
               "tok_per_sec": round((r.get("usage",{}).get("completion_tokens") or 0)/sec,2),
               "wall": m.group(1) if m else "", "finish": ch.get("finish_reason")}
        if MTP == "on":
            d1, a1 = metrics()
            out["drafted"] = d1-d0; out["accepted"] = a1-a0
            out["acceptance"] = round((a1-a0)/max(1,d1-d0),4)
            out["samples"] = samples   # [t_sec, n_gen, drafted_cum, accepted_cum]
        print(json.dumps(out), flush=True)
        rec.write(json.dumps(out)+"\n"); rec.flush()
        return out

    # (1) paired 256-tok throughput: 4 prompts x 2 passes, fresh each pass
    for rep in (1,2):
        for pf in ("long_1","long_2","short_1","short_2"):
            run(pf, 256, "tp")
    # (2) long-gen acceptance curves: 4 long prompts 2048 out
    for pf in ("long_1","long_2","long_3","long_4"):
        run(pf, 2048, "curve")
    # (3) cross-request stability: 6-request series: A A A B C D (2048 out)
    for pf in ("long_2","long_2","long_2","long_1","short_1","short_2"):
        run(pf, 2048, "series")
    rec.close()
finally:
    subprocess.run(["pkill","-TERM","-P",str(proc.pid)])
    proc.terminate()
    try: proc.wait(timeout=30)
    except Exception: proc.kill()
print("PERF CELL DONE", TAG)
