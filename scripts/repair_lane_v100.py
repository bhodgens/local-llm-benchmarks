#!/usr/bin/env python3
"""Repair pass after master lane: NInfer legs (correct arg shape) + tau2 for all 3 GGUF models (uv full path)."""
import json, os, re, subprocess, time, urllib.request

RES = json.load(open("/tmp/bench_lanes/results.json"))
UV = "/home/caimlas/.local/bin/uv"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
LLAMACPP_UP = "/var/tmp/llms/ling32/llama-src/build-v100/bin"
NINFER_SERVE = "/home/caimlas/ninfer-3090/build-v100/apps/ninfer-serve"
NINFER_MODEL = "/home/caimlas/ninfer-3090/scripts/models/inkling2-mini-q8.ninfer"
LOG = open("/tmp/bench_lanes/repair.log", "a", buffering=1)
def log(m): LOG.write(f"[{time.strftime('%H:%M:%S')}] {m}\n"); print(m, flush=True)

def gpu_free():
    r = subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader","-i","0"], capture_output=True, text=True)
    return int(re.sub(r"\D","",r.stdout) or 99999)

def health(port, tries=90, proc=None):
    for _ in range(tries):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); return True
        except Exception:
            if proc is not None and proc.poll() is not None: return False
            time.sleep(5)
    return False

def stop(p):
    if p and p.poll() is None:
        p.terminate(); time.sleep(8)
        if p.poll() is None: p.kill(); time.sleep(5)

def tau2(port, alias, sim_port):
    safe = re.sub(r"[^a-zA-Z0-9.-]", "_", alias)
    save_dir = f"{TAU2_DIR}/data/simulations/repair_{safe}_{int(time.time())}"
    sim = subprocess.Popen([os.path.join(LLAMACPP_UP,"llama-server"),
        "-m","/home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf",
        "--host","127.0.0.1","--port",str(sim_port),"-fa","on","-ngl","99","-c","16384"],
        stdout=open(f"/tmp/bench_lanes/sim_{sim_port}.log","w"), stderr=subprocess.STDOUT)
    try:
        if not health(sim_port, proc=sim):
            log("  sim server failed"); return None
        env = dict(os.environ); env["OPENAI_API_KEY"] = "none"
        env["PATH"] = os.environ.get("PATH","") + ":/home/caimlas/.local/bin"
        cmd = [UV, "run", "tau2", "run", "--domain", "airline",
               "--agent-llm", f"openai/{safe}",
               "--agent-llm-args", json.dumps({"api_key":"none","api_base":f"http://127.0.0.1:{port}/v1","temperature":0.0}),
               "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
               "--user-llm-args", json.dumps({"api_key":"none","api_base":f"http://localhost:{sim_port}/v1"}),
               "--num-tasks","15","--num-trials","1","--max-concurrency","2",
               "--max-steps","30","--max-errors","5","--timeout","300","--seed","42","--save-to",save_dir]
        lf = open(f"/tmp/bench_lanes/tau2_{safe}.log","w")
        subprocess.run(cmd, cwd=TAU2_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=4*3600)
        lf.close()
        reward = None; sims = 0
        import glob
        for f in glob.glob(os.path.join(save_dir, "*.json")):
            d = json.load(open(f))
            sims = d.get("simulations", [])
            vals = [((s.get("reward_info") or {}).get("reward")) for s in sims]
            vals = [v for v in vals if v is not None]
            if vals: reward = round(sum(vals)/len(vals), 4)
        log(f"  tau2 {alias}: reward={reward} sims={len(sims)}")
        return reward
    finally:
        stop(sim)

def run_agent(model_path, binary, port, extra=None):
    args = [os.path.join(binary,"llama-server"),"-m",model_path,"--host","127.0.0.1","--port",str(port),
            "-fa","on","-ngl","99","-c","32768"] + (extra or [])
    p = subprocess.Popen(args, stdout=open(f"/tmp/bench_lanes/repair_server_{port}.log","w"), stderr=subprocess.STDOUT)
    if health(port, proc=p): return p
    log(f"  agent server on :{port} failed"); stop(p); return None

# ---- NInfer leg ----
def leg_ninfer():
    log("REPAIR NINFER")
    res = {}
    for spec in (False, True):
        args = [NINFER_SERVE, NINFER_MODEL, "--port", "18095", "--max-context", "32768", "--greedy"]
        if spec: args += ["--spec","dspark","--draft-tokens","4"]
        lf = open(f"/tmp/bench_lanes/ninfer_repair_{spec}.log","w")
        p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT)
        ok = health(18095, proc=p)
        if not ok:
            log(f"  ninfer serve failed ({'dspark' if spec else 'plain'}): {open(f'/tmp/bench_lanes/ninfer_repair_{spec}.log').read()[-300:]}")
            res["dspark" if spec else "plain"] = {"error":"serve failed"}
            stop(p); continue
        tg = []
        for _ in range(6):
            body = json.dumps({"model":"inkling","messages":[{"role":"user","content":"List 200 fruits."}],"max_tokens":600,"temperature":0.0}).encode()
            rq = urllib.request.Request("http://127.0.0.1:18095/v1/chat/completions", data=body, headers={"Content-Type":"application/json"})
            t0=time.time()
            try:
                with urllib.request.urlopen(rq, timeout=600) as r: d = json.loads(r.read())
                u = d.get("usage",{})
                if u.get("completion_tokens",0) > 200: tg.append(u["completion_tokens"]/(time.time()-t0))
            except Exception as e: log(f"  req err {e}")
        if tg: res["dspark" if spec else "plain"] = {"decode_tps": round(sum(tg)/len(tg),1), "n": len(tg)}
        else: res["dspark" if spec else "plain"] = {"error":"no valid samples"}
        stop(p)
    RES["ninfer"] = {"model":"Inkling-2-Mini Q8 (NInfer)","engine":"NInfer 0.19.0", **res}

# ---- tau2 legs ----
def leg_tau2():
    log("REPAIR TAU2")
    for key, alias, model, binary, port in [
        ("ling","local/ling32-air-iq1s-v100","/var/tmp/llms/ling32/Ling-3.2-air-IQ1_S.gguf",LLAMACPP_UP,18091),
    ]:
        bonsai = "/home/files/llms/bonsai25/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
        snova = "/home/files/llms/sensenova/SenseNova-Loop-9B-Q4_K_M.gguf"
        snova_bin = "/home/caimlas/git/llama.cpp-sensenova/build-v100/bin"
        prism_bin = "/home/caimlas/git/llama.cpp-prismml-b25/build-v100/bin"
        plan = [(key, alias, model, binary, port),
                ("bonsai","local/bonsai25-ptq1-v100",bonsai,prism_bin,18092),
                ("sensenova","local/sensenova-loop9b-q4km-v100",snova,snova_bin,18093)]
        for k, a, m, b, pt in plan:
            if k == "bonsai" and "bonsai" not in RES: continue
            if k == "sensenova" and "sensenova" not in RES: continue
            if os.path.exists("/tmp/bench_lanes/skip_"+k): continue
            if not os.path.exists(m): continue
            # skip if main lane already got a reward
            if (RES.get(k) or {}).get("tau2") is not None:
                log(f"  tau2 {k}: already have {RES[k]['tau2']}"); continue
            if k == "bonsai": extra = ["--no-webui","--jinja"]
            elif k == "sensenova": extra = ["--no-webui"]
            else: extra = []
            p = run_agent(m, b, pt, extra)
            if not p: continue
            try:
                rw = tau2(pt, a, 18097)
                RES.setdefault(k, {})["tau2"] = rw
            finally:
                stop(p)
            json.dump(RES, open("/tmp/bench_lanes/results.json","w"), indent=1)
            time.sleep(5)

def main():
    # wait for master lane completion marker (max 6h)
    t0 = time.time()
    while not os.path.exists("/tmp/bench_lanes/COMPLETE.flag"):
        if "MASTER_LANE_COMPLETE" in open("/tmp/bench_lanes/master_lane.log").read():
            open("/tmp/bench_lanes/COMPLETE.flag","w").write("1")
            break
        if time.time() - t0 > 6*3600:
            log("FATAL: master lane did not complete in 6h"); return
        time.sleep(60)
    log("master lane complete; taking V100 window")
    subprocess.run(["sudo","-n","systemctl","stop","gemma4-12b-qat.service"])
    time.sleep(6)
    for _ in range(20):
        if gpu_free() < 3000: break
        time.sleep(15)
    try:
        leg_ninfer()
        json.dump(RES, open("/tmp/bench_lanes/results.json","w"), indent=1)
        leg_tau2()
        json.dump(RES, open("/tmp/bench_lanes/results.json","w"), indent=1)
    finally:
        subprocess.run(["sudo","-n","systemctl","start","gemma4-12b-qat.service"])
        log("gemma restored")
    log("REPAIR_COMPLETE")

if __name__ == "__main__":
    main()
