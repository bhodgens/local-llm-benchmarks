#!/usr/bin/env python3
import json, os, subprocess, sys, time, urllib.request
BIN="/home/caimlas/git/llama.cpp-prismml-b25/build-v100/bin/llama-server"
M="/home/files/llms/bonsai25/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
D="/home/files/llms/bonsai25-drafter/bonsai25-adapted-Q4K-Q6K.gguf"
LOG="/tmp/bench_lanes/timing_probe_server.log"
p=subprocess.Popen([BIN,"-m",M,"--host","127.0.0.1","--port","18099","-fa","on","-ngl","99",
  "-c","8192","-np","1","--jinja","--reasoning","off","--no-webui","-ngld","999",
  "--model-draft",D,"--spec-type","draft-dflash","--spec-draft-n-max","4","--spec-draft-p-min","0",
  "--metrics"], stdout=open(LOG,"w"), stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen("http://127.0.0.1:18099/health",timeout=3); break
        except Exception: time.sleep(4)
    req=urllib.request.Request("http://127.0.0.1:18099/completion",
        data=json.dumps({"prompt":"List animals:","n_predict":200,"temperature":0.0,"cache_prompt":False}).encode(),
        headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=300) as r:
        d=json.loads(r.read())
    d.pop("tokens",None); d.pop("content",None); d.pop("generation_settings",None); d.pop("timing",None)
    print(json.dumps({k:v for k,v in d.items() if k in ("timings","slot_id","stop_type","prefix_length")}, indent=1))
    m=urllib.request.urlopen("http://127.0.0.1:18099/metrics",timeout=5).read().decode()
    print("\n".join([l for l in m.splitlines() if "draft" in l or "accept" in l][:15]))
finally:
    p.terminate(); time.sleep(5)
    if p.poll() is None: p.kill()
