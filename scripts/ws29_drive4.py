# E6: exact C1b reproduction on fixed binary (warm-up 16 tok on long_1, then long_1..3 @2048)
import json, os, sys, time, threading
sys.path.insert(0, "/home/caimlas/llm-benchmarks/scripts")
import ws29_drive as W
from ws29_drive import run_cell
# monkey: replicate ws28 C1b with warm-up by running same jobs but driver warmup missing;
# do it manually:
RES=W.RES; BIN=W.BIN; PORT=W.PORT
import subprocess
env=dict(os.environ); env["CUDA_VISIBLE_DEVICES"]="0"; env["LLAMA_LOOPED_PASSES"]="2"
logf="%s/ws29-E6-refix-C1b-repro-server.log"%(RES)
args=[BIN,"-m","/home/caimlas/models/looped-rawloop.gguf","-ngl","999","-fa","on","-c","8192",
      "--parallel","1","--temp","0","-lv","6","--jinja","--reasoning-format","deepseek","--metrics",
      "--host","127.0.0.1","--port",str(PORT)]+W.SPEC
lf=open(logf,"w"); proc=subprocess.Popen(args,env=env,stdout=lf,stderr=subprocess.STDOUT)
t0=time.time(); ok=False
while time.time()-t0<300:
    try:
        if chr(34)+"status"+chr(34)+":"+chr(34)+"ok"+chr(34) in W.http("/health",timeout=5): ok=True; break
    except Exception: pass
    time.sleep(3)
cell={"cell":"E6-refix-C1b-repro","pid":proc.pid,"requests":[]}
try:
    if ok:
        warm={}
        W.run_request("long_1",16,warm); cell["requests"].append({"warmup":1,"gen":warm.get("gen")})
        for pf in ("long_1","long_2","long_3"):
            rec={"file":pf}
            W.run_request(pf,2048,rec)
            cell["requests"].append(rec)
            print(pf,"gen=%d acc=%d ratio=%s"%(rec["gen"],rec["acc"],(rec["acc"]/rec["gen"]) if rec["gen"] else -1),flush=True)
            json.dump(cell,open("%s/ws29-E6-refix-C1b-repro.json"%(RES),"w"),indent=1)
finally:
    proc.terminate()
    try: proc.wait(timeout=30)
    except Exception: proc.kill()
    lf.close()
print("CELL DONE",flush=True)
