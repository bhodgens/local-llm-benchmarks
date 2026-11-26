#!/usr/bin/env python3
"""Master benchmark lane: one gemma stop/restore window covering all queued legs.
Legs: (1) Ling IQ1_S quality, (2) NInfer Inkling speed+gate, (3) Bonsai 2.5 PTQ1_0 speed+quality,
(4) SenseNova-Loop-9B Q4_K_M speed+quality (needs OpenSenseNova fork build).
All GPU work serialized; results sidecar at /tmp/bench_lanes/results.json + progress.json rows.
"""
import json, os, re, subprocess, sys, time, urllib.request, shutil

RESULTS = {}
SIDECAR = "/tmp/bench_lanes/results.json"
LOGF = open("/tmp/bench_lanes/master_lane.log", "a", buffering=1)
def log(m): LOGF.write(f"[{time.strftime('%H:%M:%S')}] {m}\n"); print(m, flush=True)

BENCH_VENV = "/home/caimlas/bench-venv/bin/python"
LLAMACPP_UP = "/var/tmp/llms/ling32/llama-src/build-v100/bin"          # upstream d35dc4d (sm70)
LLAMACPP_FORK = "/home/caimlas/git/llama.cpp-prismml-b25/build-v100/bin" # PrismML 12218 (sm70+86)
LLAMACPP_SNOVA = "/home/caimlas/git/llama.cpp-sensenova/build-v100/bin"  # OpenSenseNova 24ea7bb
LING = "/home/files/llms/ling32/Ling-3.2-air-IQ1_S.gguf"  # moved? check
LING_ALT = "/var/tmp/llms/ling32/Ling-3.2-air-IQ1_S.gguf"
BONSAI = "/home/files/llms/bonsai25/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
BONSAI_MTP = "/home/files/llms/bonsai25/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
NINFER_SERVE = "/home/caimlas/ninfer-3090/build-v100/apps/ninfer-serve"
NINFER_MODEL = "/home/caimlas/ninfer-3090/scripts/models/inkling2-mini-q8.ninfer"
SNOVA = "/home/files/llms/sensenova/SenseNova-Loop-9B-Q4_K_M.gguf"
TAU2_DIR = "/home/caimlas/git/tau2-bench"

def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)

def gpu_free():
    r = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader", "-i", "0"])
    return int(re.sub(r"\D", "", r.stdout) or 99999)

def wait_gpu(threshold=2000, max_wait=600):
    t0 = time.time()
    while gpu_free() > threshold:
        if time.time() - t0 > max_wait: return False
        time.sleep(20)
    return True

def start_server(binary, model, port, extra=None, mtp=None, fa="on", ngpu=99):
    args = [os.path.join(binary, "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "-fa", fa, "-ngl", str(ngpu), "-c", "32768"]
    if "sensenova" in binary: args.append("--no-webui")
    if "prismml" in binary: args += ["--no-webui", "--jinja"]
    if extra: args += extra
    if mtp: args += ["-md", mtp, "--spec-type", "draft-mtp"]
    p = subprocess.Popen(args, stdout=open(f"/tmp/bench_lanes/server_{port}.log","w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); return p
        except Exception:
            if p.poll() is not None:
                log(f"  server died: {open(f'/tmp/bench_lanes/server_{port}.log').read()[-400:]}"); return None
            time.sleep(5)
    return None

def stop(p):
    if p and p.poll() is None:
        p.terminate(); time.sleep(8)
        if p.poll() is None: p.kill(); time.sleep(5)

def bench_speed(binary, model, fa, extra=None):
    cmd = [os.path.join(binary, "llama-bench"), "-m", model, "-dev", "CUDA0", "-fa", fa, "-ngl", "99",
           "-p", "512,2048,8192", "-n", "128,512", "-r", "3"]
    if extra: cmd += extra
    r = sh(cmd, timeout=2400)
    open(f"/tmp/bench_lanes/bench_raw_{os.path.basename(model)}_{int(time.time())}.txt","w").write(r.stdout + r.stderr)
    rows = []
    # llama-bench table: ... | pp512 | 33.57 ± 0.1 | 1516.38 ± 13.09 t/s |
    for line in r.stdout.splitlines():
        m = re.search(r"\|\s*(pp(\d+)|tg(\d+))\s*\|[^|]*?\|\s*([\d.]+)\s*±\s*([\d.]+)", line)
        if m:
            kind, np_, ng_, val = m.group(1), m.group(2), m.group(3), float(m.group(4))
            if kind.startswith("pp"): rows.append({"test": kind, "tps": val, "pm": float(m.group(5))})
            else: rows.append({"test": kind, "tps": val, "pm": float(m.group(5))})
    if not rows: log(f"  BENCH PARSE FAIL: {r.stdout[-400:]} {r.stderr[-200:]}")
    return rows

def lcb(port, alias, tag, n=None):
    # mirror proven intake_inkling2_v100.run_lcb exactly
    out_dir = os.path.join("/home/caimlas/git/LiveCodeBench/output", alias)
    if os.path.isdir(out_dir): shutil.rmtree(out_dir)
    lenv = dict(os.environ); lenv["LCB_DISABLE_THINKING"] = "1"; lenv["HF_ALLOW_CODE_EVAL"] = "1"
    lenv["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"; lenv["OPENAI_KEY"] = "none"
    logf = f"/tmp/bench_lanes/lcb_{tag}.log"
    cmd = [BENCH_VENV, "-m", "lcb_runner.runner.main", "--model", alias, "--scenario", "codegeneration",
           "--release_version", "release_latest", "--n", "1", "--temperature", "0.0",
           "--max_tokens", "4096", "--num_problems", str(n or 75), "--openai_timeout", "900", "--evaluate"]
    t0 = time.time()
    with open(logf, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd="/home/caimlas/git/LiveCodeBench", env=lenv, timeout=24*3600)
    import glob
    pass1 = None
    for f in glob.glob(os.path.join(out_dir, "*_eval.json")):
        if f.endswith("_all.json"): continue
        try:
            data = json.load(open(f))
            if isinstance(data, list) and data: pass1 = data[0].get("pass@1")
        except Exception: pass
    log(f"  LCB {tag}: pass@1={pass1} wall={round(time.time()-t0)}s")
    return pass1

def humaneval(port, alias, tag):
    logf = f"/tmp/bench_lanes/he_{tag}.log"
    out_jsonl = f"/home/caimlas/llm-benchmarks/results/humaneval_{tag}.jsonl"
    cmd = [BENCH_VENV, "/home/caimlas/llm-benchmarks/scripts/borg/run_humaneval_local.py",
           "--port", str(port), "--model", alias, "--label", tag.replace("/","_"), "--out", out_jsonl]
    with open(logf, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=24*3600)
    pass1 = None
    for line in open(logf).read().splitlines():
        m2 = re.search(r'"humaneval_pass@1":\s*([\d.]+)', line)
        if m2: pass1 = float(m2.group(1))
    log(f"  HE {tag}: {pass1}")
    return pass1

def tau2(port, agent_alias, sim_port):
    # sim server on V100 after agent stops -> run agent+sim: agent :18095 style; sim LFM2.5-8B :18097 (V100, after agent server stopped is impossible simultaneously) -> intake script ran both on V100 concurrently (small models)
    save_dir = f"{TAU2_DIR}/data/simulations/master_lane_{int(time.time())}"
    safe = re.sub(r"[^a-zA-Z0-9.-]", "_", agent_alias)
    sim = subprocess.Popen([os.path.join(LLAMACPP_UP, "llama-server"), "-m", "/home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf",
            "--host", "127.0.0.1", "--port", str(sim_port), "-fa", "on", "-ngl", "99", "-c", "16384", "-no-webui"],
            stdout=open(f"/tmp/bench_lanes/sim_{sim_port}.log","w"), stderr=subprocess.STDOUT)
    for _ in range(120):
        try: urllib.request.urlopen(f"http://127.0.0.1:{sim_port}/health", timeout=3); break
        except Exception: time.sleep(4)
    env = dict(os.environ); env["OPENAI_API_KEY"] = "none"
    cmd = ["uv", "run", "tau2", "run", "--domain", "airline",
           "--agent-llm", f"openai/{safe}",
           "--agent-llm-args", json.dumps({"api_key":"none","api_base":f"http://127.0.0.1:{port}/v1","temperature":0.0}),
           "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
           "--user-llm-args", json.dumps({"api_key":"none","api_base":f"http://localhost:{sim_port}/v1"}),
           "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
           "--max-steps", "30", "--max-errors", "5", "--timeout", "300", "--seed", "42", "--save-to", save_dir]
    r = sh(cmd, cwd=TAU2_DIR, env=env, timeout=5400)
    stop(sim)
    reward = None
    try:
        for f in os.listdir(save_dir):
            if f.endswith(".json"):
                d = json.load(open(os.path.join(save_dir,f)))
                sims = d.get("simulations", [])
                vals = [((s.get("reward_info") or {}).get("reward")) for s in sims]
                vals = [v for v in vals if v is not None]
                if vals: reward = sum(vals)/len(vals)
    except Exception as e:
        log(f"  tau2 parse fail {e}: {r.stdout[-200:]}")
    return reward

# ---------- gemma stop/restore ----------
def stop_gemma():
    sh(["sudo", "-n", "systemctl", "stop", "gemma4-12b-qat.service"])
    time.sleep(6)
    ok = wait_gpu(2000, 300)
    log(f"gemma stopped, V100 free={gpu_free()}MiB ok={ok}")
    return ok

def start_gemma():
    sh(["sudo", "-n", "systemctl", "start", "gemma4-12b-qat.service"])
    for _ in range(60):
        try:
            urllib.request.urlopen("http://127.0.0.1:8082/health", timeout=3); log("gemma prod restored"); return True
        except Exception: time.sleep(5)
    return False

# ================= LEGS =================
def leg_ling():
    log("LEG LING: IQ1_S speed recheck + quality (sanity25 LCB, HE164, tau2)")
    ling = LING if os.path.exists(LING) else LING_ALT
    res = {"model": "Ling-3.2-air IQ1_S", "engine": "upstream llama.cpp d35dc4d"}
    res["speed"] = bench_speed(LLAMACPP_UP, ling, "on")
    p = start_server(LLAMACPP_UP, ling, 18091, fa="on")
    if not p: RESULTS["ling"] = {**res, "error": "server failed"}; return
    try:
        res["lcb_sanity25"] = lcb(18091, "local/ling32-air-iq1s-v100", "ling32-air-iq1s-v100", n=25)
        res["lcb_full"] = lcb(18091, "local/ling32-air-iq1s-v100", "ling32-air-iq1s-v100")
        res["humaneval"] = humaneval(18091, "local/ling32-air-iq1s-v100", "ling32-iq1s")
        res["tau2"] = tau2(18091, "local/ling32-air-iq1s-v100", 18097)
    finally:
        stop(p)
    RESULTS["ling"] = res

def leg_ninfer():
    log("LEG NINFER: Inkling-2-Mini plain + dspark")
    res = {"model": "Inkling-2-Mini Q8 (NInfer)", "engine": "NInfer 0.19.0"}
    def ninfer_run(spec):
        args = [NINFER_SERVE, "--model", NINFER_MODEL, "--port", "18095", "--max-context", "32768"]
        if spec: args += ["--spec", "dspark", "--draft-tokens", "4"]
        p = subprocess.Popen(args, stdout=open(f"/tmp/bench_lanes/ninfer_{spec}.log","w"), stderr=subprocess.STDOUT)
        for _ in range(60):
            try: urllib.request.urlopen("http://127.0.0.1:18095/health", timeout=3); break
            except Exception:
                if p.poll() is not None: return None
                time.sleep(4)
        return p
    import urllib.parse
    def nbench(p, n):
        tg = []
        pp = []
        for _ in range(n):
            req = json.dumps({"model":"inkling","messages":[{"role":"user","content":"Count from 1 to 64."}],"max_tokens":256,"temperature":0.0,"stream":True}).encode()
            rq = urllib.request.Request("http://127.0.0.1:18095/v1/chat/completions", data=req, headers={"Content-Type":"application/json"})
            t0 = time.time(); tok = 0; pp_t = None
            try:
                with urllib.request.urlopen(rq, timeout=180) as r:
                    for line in r:
                        if line.startswith(b"data:"):
                            s = line[5:].strip()
                            if s == b"[DONE]": break
                            d = json.loads(s)
                            c = (d.get("usage") or {})
                            if c: pp = [c.get("prompt_eval_tokens") or c.get("prompt_tokens") or 0]
                            ch = (d.get("choices") or [{}])[0].get("delta") or {}
                            if ch.get("content"): tok += 1
            except Exception as e: log(f"  nbench err {e}")
            dt = time.time() - t0
            if tok > 10: tg.append(tok/dt)
        return round(sum(tg)/len(tg),1) if tg else None, pp[:1]
    for spec in (False, True):
        p = ninfer_run(spec)
        if p:
            tg, pp = nbench(p, 3)
            res["dspark" if spec else "plain"] = {"decode_tps_est": tg, "note": "http-stream rough estimate"}
            stop(p)
        else:
            res["dspark" if spec else "plain"] = {"error": "serve failed"}
            log(open(f"/tmp/bench_lanes/ninfer_{spec}.log").read()[-300:])
    RESULTS["ninfer"] = res

def leg_bonsai():
    log("LEG BONSAI: PTQ1_0 plain + MTP speed, quality")
    if not (os.path.exists(BONSAI) and os.path.getsize(BONSAI)==5993834848):
        RESULTS["bonsai"] = {"error": "PTQ1_0 not staged"}; return
    res = {"model": "Bonsai-2.5-27B PTQ1_0", "engine": "PrismML 12218"}
    res["speed_plain"] = bench_speed(LLAMACPP_FORK, BONSAI, "on")
    mtp_ok = os.path.exists(BONSAI_MTP) and os.path.getsize(BONSAI_MTP)==6232818944
    if mtp_ok:
        p = start_server(LLAMACPP_FORK, BONSAI, 18092, mtp=BONSAI_MTP)
        if p:
            try:
                tg = []
                for _ in range(5):
                    req = json.dumps({"model":"bonsai","messages":[{"role":"user","content":"Count from 1 to 200."}],"max_tokens":512,"temperature":0.0}).encode()
                    rq = urllib.request.Request(f"http://127.0.0.1:18092/v1/chat/completions", data=req, headers={"Content-Type":"application/json"})
                    t0=time.time()
                    with urllib.request.urlopen(rq, timeout=300) as resp:
                        d = json.loads(resp.read())
                    el = time.time()-t0
                    u = d.get("usage",{})
                    if u.get("completion_tokens",0) > 100: tg.append(u["completion_tokens"]/el)
                res["mtp_tg_est"] = round(sum(tg)/len(tg),1) if tg else None
            finally:
                stop(p)
        else:
            res["mtp_error"] = "mtp server failed"
    p = start_server(LLAMACPP_FORK, BONSAI, 18092, fa="on")
    if p:
        try:
            res["lcb_sanity25"] = lcb(18092, "local/bonsai25-ptq1-v100", "bonsai25-ptq1-v100", n=25)
            res["lcb_full"] = lcb(18092, "local/bonsai25-ptq1-v100", "bonsai25-ptq1-v100")
            res["humaneval"] = humaneval(18092, "local/bonsai25-ptq1-v100", "bonsai25-ptq1")
            res["tau2"] = tau2(18092, "local/bonsai25-ptq1-v100", 18097)
        finally:
            stop(p)
    else:
        res["error"] = "server failed"
    RESULTS["bonsai"] = res

def leg_sensenova():
    log("LEG SENSENOVA: Loop-9B Q4_K_M speed + quality")
    if not os.path.exists(SNOVA) or os.path.getsize(SNOVA) != 5818631072:
        RESULTS["sensenova"] = {"error": "model not staged (check size vs repo)"}
        actual = os.path.getsize(SNOVA) if os.path.exists(SNOVA) else None
        RESULTS["sensenova"]["actual"] = actual; return
    if not os.path.exists(os.path.join(LLAMACPP_SNOVA, "llama-server")):
        RESULTS["sensenova"] = {"error": "fork build missing"}; return
    res = {"model": "SenseNova-Loop-9B Q4_K_M", "engine": "OpenSenseNova 24ea7bb"}
    res["speed"] = bench_speed(LLAMACPP_SNOVA, SNOVA, "on")
    p = start_server(LLAMACPP_SNOVA, SNOVA, 18093)
    if p:
        try:
            res["lcb_sanity25"] = lcb(18093, "local/sensenova-loop9b-q4km-v100", "sensenova-loop9b-v100", n=25)
            res["lcb_full"] = lcb(18093, "local/sensenova-loop9b-q4km-v100", "sensenova-loop9b-v100")
            res["humaneval"] = humaneval(18093, "local/sensenova-loop9b-q4km-v100", "sensenova-loop9b")
            res["tau2"] = tau2(18093, "local/sensenova-loop9b-q4km-v100", 18097)
        finally:
            stop(p)
    else:
        res["error"] = "server failed"
    RESULTS["sensenova"] = res

def main():
    os.makedirs("/tmp/bench_lanes", exist_ok=True)
    legs = sys.argv[1:] or ["ling", "ninfer", "bonsai", "sensenova"]
    if not stop_gemma():
        log("FATAL: V100 not freed after gemma stop")
        start_gemma(); sys.exit(1)
    try:
        for name in legs:
            fn = {"ling": leg_ling, "ninfer": leg_ninfer, "bonsai": leg_bonsai, "sensenova": leg_sensenova}[name]
            try: fn()
            except Exception as e:
                log(f"LEG {name} EXC: {e}")
                RESULTS[name] = {"error": str(e)}
            json.dump(RESULTS, open(SIDECAR,"w"), indent=1)
    finally:
        start_gemma()
    json.dump(RESULTS, open(SIDECAR,"w"), indent=1)
    log("MASTER_LANE_COMPLETE")

if __name__ == "__main__":
    main()
