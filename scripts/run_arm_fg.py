#!/usr/bin/env python3
# run_arm_fg.py: forks server, waits, queries, writes /tmp/armres-<tag>.txt, terminates. Self-contained.
import json, os, subprocess, sys, time, urllib.request, re
tag=BIN=PASSES=GPU=PORT=flags=None
def main():
    tag, BIN, PASSES, GPU, PORT, prompt, flags = sys.argv[1:8]
    if len(sys.argv)>8: extra=sys.argv[8].split()
    else: extra=[]
    PORT=int(PORT)
    MODEL="/home/caimlas/models/looped-omega0-vendorhead.gguf"
    BASE="http://127.0.0.1:%d"%PORT
    out="/tmp/armres-%s.txt"%tag
    env=dict(os.environ); env["CUDA_VISIBLE_DEVICES"]=GPU; env["LLAMA_LOOPED_PASSES"]=PASSES; env["LLAMA_LOOPED_DISABLE_LORA"]="1"
    cmd=[BIN,"-m",MODEL,"-ngl","999"]+flags.split()+["-c","16384","--parallel","1","--jinja","-lv","2","--host","127.0.0.1","--port",str(PORT)]+extra
    log="/tmp/armlog-%s.log"%tag
    srv=subprocess.Popen(cmd,env=env,stdout=open(log,"w"),stderr=subprocess.STDOUT)
    def health():
        try:
            with urllib.request.urlopen(BASE+"/health",timeout=3) as r: return r.status==200
        except Exception: return False
    ok=False
    for _ in range(300):
        if srv.poll() is not None: open(out,"w").write("SERVER_EXITED rc=%s\n"%srv.returncode); return
        if health(): ok=True; break
        time.sleep(1)
    if not ok: open(out,"w").write("NO_HEALTH\n"); srv.terminate(); return
    body={"messages":[{"role":"user","content":prompt}],"max_tokens":128,"seed":42,"temperature":0.0,"stream":False,"cache_prompt":False}
    req=urllib.request.Request(BASE+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=900) as r:
            j=json.loads(r.read().decode())
        msg=j["choices"][0]["message"]
        raw=(msg.get("reasoning_content") or "")+"||"+(msg.get("content") or "")
        m=re.search(r"(.)\1{40,}",raw)
        open(out,"w").write("TAG:%s\nWALL:%s@%s\nFINISH:%s\n"%(tag,m.group(1) if m else "NONE",m.start() if m else -1,j["choices"][0].get("finish_reason")))
        open(out,"a").write("SAMPLE:%s\n"%raw[:300])
    except Exception as ex:
        open(out,"w").write("EXC:%s\n"%ex)
    finally:
        srv.terminate()
        try: srv.wait(timeout=20)
        except Exception: srv.kill()
if __name__=="__main__": main()
