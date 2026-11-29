#!/usr/bin/env python3
"""GigaChat4-37B / Flint / Sage-A1.5 combined V100 lane, ONE prod window (Nov 29).
Per model: serve -> speed_probe_v3 -> llama-bench(pp512/tg128) -> LCB 75q -> HE 60q -> tau2 airline 15.
GigaChat first (best paper scores), then Flint, then Sage. Prod = bonsai25-ptq1-v100
(system unit, sudo -n). tau2 sim LFM2.5-8B on 3060 (partial offload, TTS server untouched).
Sidecar: /tmp/gfs_lane/results.json (+ progress.json rows added by ingest step).
"""
import json, os, re, shutil, subprocess, sys, time, urllib.request

LOGDIR = "/home/caimlas/llm-benchmarks/results/gfs_20261129"
os.makedirs(LOGDIR, exist_ok=True)
SIDE = "/tmp/gfs_lane"; os.makedirs(SIDE, exist_ok=True)
RF = open(f"{SIDE}/lane.log", "a", buffering=1)
def log(m): RF.write(f"[{time.strftime('%H:%M:%S')}] {m}\n"); print(m, flush=True)

BIN_M = "/home/caimlas/git/llama.cpp-master/build-flint/bin"           # flint + qwen35moe
BIN_G = "/home/caimlas/git/llama.cpp-pr32767/build-gigachat4/bin"      # gigachat4 (PR 32767)
BIN_SIM = "/var/tmp/llms/ling32/llama-src/build-v100/bin"              # 3060 sim (upstream d35dc4d)
LCB_DIR = "/home/caimlas/git/LiveCodeBench"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
BENCH_PY = "/home/caimlas/bench-venv/bin/python"
UV = "/home/caimlas/.local/bin/uv"
SIM_FILE = "/home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf"
SIM_PORT = 18099
RESULTS = json.load(open(f"{SIDE}/results.json")) if os.path.exists(f"{SIDE}/results.json") else {}

MODELS = [
    {"key": "gigachat", "alias": "local/gigachat4-37b-q4km-v100",
     "name": "GigaChat4-37B-A4B Q4_K_M (V100)", "port": 18097, "bin": BIN_G,
     "file": "/home/files/llms/gigachat4-37b/GigaChat4-37B-A4B-Q4_K_M.gguf",
     "args": ["-ngl","99","-c","65536","-fa","on","--jinja","--reasoning-format","deepseek",
              "-ctk","q8_0","-ctv","q8_0","-np","1","--no-webui","-sm","layer",
              "--spec-type","draft-mtp","--spec-draft-n-max","3","--metrics"]},
    {"key": "flint", "alias": "local/flint-398b-q4kxl-v100",
     "name": "Flint UD-Q4_K_XL (V100)", "port": 18096, "bin": BIN_M,
     "file": "/home/files/llms/flint/flint-UD-Q4_K_XL.gguf",
     "args": ["-ngl","99","-c","32768","-fa","on","--jinja","-np","1","--no-webui","--metrics"]},
    {"key": "sage", "alias": "local/sage-a15-q4km-v100",
     "name": "Sage-A1.5 Q4_K_M (V100)", "port": 18095, "bin": BIN_M,
     "file": "/home/files/llms/sage-a1.5/Sage-A1.5-Q4_K_M.gguf",
     "args": ["-ngl","99","-c","32768","-fa","on","--jinja","-np","1","--no-webui",
              "--mmproj","/home/files/llms/sage-a1.5/Sage-A1.5-mmproj.gguf",
              "--spec-type","draft-mtp","--spec-draft-n-max","3","--metrics"]},
]

def sh(cmd, **kw): return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)

def stop_prod():
    sh("sudo -n systemctl stop bonsai25-ptq1-v100"); time.sleep(5)
    log("prod stopped: " + sh("systemctl is-active bonsai25-ptq1-v100").stdout.strip())

def start_prod():
    sh("sudo -n systemctl start bonsai25-ptq1-v100")
    ok = False
    for _ in range(60):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8082/health", timeout=3) as r:
                if json.load(r).get("status") == "ok": ok = True; break
        except Exception: pass
        time.sleep(5)
    comp = None
    if ok:
        body = json.dumps({"prompt": "The capital of France is", "n_predict": 8, "temperature": 0.0}).encode()
        req = urllib.request.Request("http://127.0.0.1:8082/completion", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.load(r); comp = (d.get("content") or "").strip()[:40]
        except Exception as e: comp = f"ERR {e}"
    log(f"prod restored health={ok} completion={comp!r}")
    return ok

def serve(m):
    cmd = [f"{m['bin']}/llama-server", "-m", m["file"], "--host", "127.0.0.1",
           "--port", str(m["port"])] + m["args"]
    lf = open(f"{SIDE}/server_{m['key']}.log", "w", buffering=1); lf.write("# " + " ".join(cmd) + "\n")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{m['port']}/health", timeout=3); return p, lf
        except Exception:
            if p.poll() is not None:
                tail = open(f"{SIDE}/server_{m['key']}.log").read()
                log(f"  {m['key']} server died: " + tail[-500:])
                # retry once without spec-draft flags if MTP drafting was rejected
                if "--spec-type" in m["args"]:
                    a = m["args"]; trimmed = []
                    i = 0
                    while i < len(a):
                        if a[i] in ("--spec-type", "--spec-draft-n-max"):
                            i += 2; continue
                        trimmed.append(a[i]); i += 1
                    m["args"] = trimmed
                    m["mtp_rejected"] = tail[-300:]
                    log(f"  {m['key']} retrying without MTP flags: {' '.join(trimmed)}")
                    return serve(m)
                return None, lf
            time.sleep(5)
    return None, lf

def stop(p):
    if p is None or not hasattr(p, "poll"): return
    if p.poll() is None:
        p.terminate(); time.sleep(8)
        if p.poll() is None: p.kill(); time.sleep(4)

def speed_leg(m, p, stop_fn, serve_fn):
    """Probe with server up, then bench with server down (VRAM)."""
    out = {}
    r = subprocess.run([BENCH_PY, "/home/caimlas/llm-benchmarks/scripts/dflash_lora/speed_probe_v3.py", str(m["port"])],
                       capture_output=True, text=True, timeout=3600)
    try: out["probe"] = json.loads(r.stdout)
    except Exception: out["probe_raw"] = (r.stdout or r.stderr)[-600:]
    stop_fn(p)
    for _ in range(15):
        if int(re.sub(r"\D", "", sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 0").stdout) or 99999) < 1500: break
        time.sleep(4)
    b = sh([f"{m['bin']}/llama-bench", "-m", m["file"], "-ngl", "99", "-fa", "on",
            "-p", "512", "-n", "128", "-r", "1"], timeout=2400)
    out["llama_bench"] = b.stdout.strip()[-700:] + "||ERR||" + b.stderr.strip()[-200:]
    p2, _ = serve_fn(m)
    return out, p2

def lcb(m):
    out_dir = os.path.join(LCB_DIR, "output", m["alias"])
    if os.path.isdir(out_dir): shutil.rmtree(out_dir)
    env = dict(os.environ); env["LCB_DISABLE_THINKING"] = "1"; env["HF_ALLOW_CODE_EVAL"] = "1"
    env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{m['port']}/v1"; env["OPENAI_KEY"] = "none"
    logf = f"{SIDE}/lcb_{m['key']}.log"
    t0 = time.time()
    with open(logf, "w") as lf:
        subprocess.run([BENCH_PY, "-m", "lcb_runner.runner.main", "--model", m["alias"],
                        "--scenario", "codegeneration", "--release_version", "release_latest",
                        "--n", "1", "--temperature", "0.0", "--max_tokens", "4096",
                        "--num_problems", "75", "--openai_timeout", "900", "--evaluate"],
                       stdout=lf, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=env, timeout=24*3600)
    pass1 = None
    for f in glob_eval(out_dir):
        try:
            data = json.load(open(f))
            if isinstance(data, list) and data: pass1 = data[0].get("pass@1")
        except Exception: pass
    if pass1 is None:
        # LCB prints the score as a bare float line on stdout; also try display-name dir
        alt = os.path.join(LCB_DIR, "output", m["name"])
        for f in glob_eval(alt):
            try:
                data = json.load(open(f))
                if isinstance(data, list) and data: pass1 = data[0].get("pass@1")
            except Exception: pass
    if pass1 is None:
        txt = open(logf).read()
        g2 = [ln for ln in re.sub(r"\r", "\n", txt).splitlines() if re.fullmatch(r"0?\.\d+", ln.strip())]
        if g2: pass1 = float(g2[-1])
    empt = None
    try:
        txt = open(logf).read()
        g = re.findall(r"(\d+)/75 problems", txt)
        empt = g[-1] if g else None
    except Exception: pass
    log(f"LCB {m['key']}: {pass1} wall={round(time.time()-t0)}s")
    return {"pass1": pass1, "wall_s": round(time.time()-t0)}

def glob_eval(out_dir):
    return [f for f in __import__("glob").glob(os.path.join(out_dir, "*_eval.json")) if not f.endswith("_all.json")]

def humaneval(m):
    logf = f"{SIDE}/he_{m['key']}.log"
    out_jsonl = f"/home/caimlas/llm-benchmarks/results/humaneval_{m['key']}_20261129.jsonl"
    t0 = time.time()
    with open(logf, "w") as lf:
        subprocess.run([BENCH_PY, "/home/caimlas/llm-benchmarks/scripts/borg/run_humaneval_local.py",
                        "--port", str(m["port"]), "--model", m["alias"], "--label", m["key"],
                        "--out", out_jsonl], stdout=lf, stderr=subprocess.STDOUT, timeout=24*3600)
    pass1 = None
    for line in open(logf).read().splitlines():
        mm = re.search(r'"humaneval_pass@1":\s*([\d.]+)', line)
        if mm: pass1 = float(mm.group(1))
    log(f"HE {m['key']}: {pass1} wall={round(time.time()-t0)}s")
    return pass1

def start_sim():
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{SIM_PORT}/health", timeout=3)
        log("reusing existing sim server on " + str(SIM_PORT))
        return "external"  # externally managed; don't stop it
    except Exception: pass
    for ngl in ("8", "0"):
        cmd = [f"{BIN_SIM}/llama-server", "-m", SIM_FILE, "--host", "127.0.0.1", "--port", str(SIM_PORT),
               "-fa", "on", "-ngl", ngl, "-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0", "--no-webui"]
        env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = "1"
        p = subprocess.Popen(cmd, stdout=open(f"{SIDE}/sim.log", "a"), stderr=subprocess.STDOUT, env=env)
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{SIM_PORT}/health", timeout=3)
                log(f"sim up with -ngl {ngl}"); return p
            except Exception:
                if p.poll() is not None: break
                time.sleep(4)
        stop(p)
    return None

def tau2(m):
    safe = m["key"]
    save_dir = os.path.join(TAU2_DIR, "data", "simulations", f"gfs_{safe}_{int(time.time())}")
    env = dict(os.environ); env["OPENAI_API_KEY"] = "none"; env["PATH"] = f"/home/caimlas/.local/bin:{env['PATH']}"
    cmd = [UV, "run", "tau2", "run", "--domain", "airline",
           "--agent-llm", f"openai/{m['alias']}",
           "--agent-llm-args", json.dumps({"api_key": "none", "api_base": f"http://127.0.0.1:{m['port']}/v1", "temperature": 0.0}),
           "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
           "--user-llm-args", json.dumps({"api_key": "none", "api_base": f"http://localhost:{SIM_PORT}/v1"}),
           "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
           "--max-steps", "30", "--max-errors", "5", "--timeout", "300", "--seed", "42", "--save-to", save_dir]
    t0 = time.time()
    r = sh(cmd, cwd=TAU2_DIR, env=env, timeout=5400)
    open(f"{SIDE}/tau2_{safe}.log", "w").write(r.stdout + r.stderr)
    reward = None; sims = 0; infra = 0; passes = 0
    rj = os.path.join(save_dir, "results.json")
    if os.path.exists(rj):
        try:
            data = json.load(open(rj))
            sl = data.get("simulations", [])
            sims = len(sl)
            vals = [(s.get("reward_info") or {}).get("reward") for s in sl]
            reward = round(sum(v for v in vals if v is not None) / 15.0, 4)
            passes = sum(1 for v in vals if v and v > 0.999)
            infra = sum(1 for s in sl if s.get("termination_reason") == "infrastructure_error")
        except Exception as e: log(f"tau2 parse {safe}: {e}")
    log(f"tau2 {safe}: reward={reward} pass={passes}/{sims} infra={infra} wall={round(time.time()-t0)}s")
    return {"reward": reward, "passes": passes, "sims": sims, "infra": infra, "save_dir": save_dir}

def main():
    only = sys.argv[1:] or [m["key"] for m in MODELS]
    stop_prod()
    sim = None
    try:
        for m in MODELS:
            if m["key"] not in only: continue
            log(f"=== {m['name']} ===")
            res = RESULTS.setdefault(m["key"], {})
            p, lf = serve(m)
            if not p:
                res["error"] = "server failed to start — see server log"
                continue
            try:
                done = res
                if not (done.get("sanity") and not str(done["sanity"]).startswith("ERR")):
                    try:
                        req = urllib.request.Request(f"http://127.0.0.1:{m['port']}/v1/chat/completions",
                              data=json.dumps({"messages": [{"role": "user", "content": "Reply with exactly: OK"}],
                                               "max_tokens": 8, "temperature": 0}).encode(),
                              headers={"Content-Type": "application/json"})
                        with urllib.request.urlopen(req, timeout=120) as r:
                            res["sanity"] = (json.load(r)["choices"][0]["message"].get("content") or "")[:40]
                    except Exception as e: res["sanity"] = f"ERR {e}"
                need_bench = not (done.get("speed", {}).get("llama_bench", "").strip().split("||ERR||")[0].count("|") > 6)
                if need_bench:
                    res["speed"], p2 = speed_leg(m, p, stop, serve)
                    p = p2 if p2 is not None else serve(m)[0]
                    if p is None:
                        res["server_restart_failed"] = True
                else:
                    res["speed"] = done.get("speed")
                if (done.get("lcb") or {}).get("pass1") is None:
                    res["lcb"] = lcb(m)
                if done.get("humaneval") is None:
                    res["humaneval"] = humaneval(m)
                if sim is None or (hasattr(sim, "poll") and sim.poll() is not None):
                    sim = start_sim()
                if sim is None:
                    res["tau2"] = {"error": "sim server on 3060 failed"}
                else:
                    res["tau2"] = tau2(m)
            finally:
                stop(p); time.sleep(3)
            RESULTS[m["key"]] = res
            json.dump(RESULTS, open(f"{SIDE}/results.json", "w"), indent=1)
    finally:
        if sim: stop(sim)
        start_prod()
        json.dump(RESULTS, open(f"{SIDE}/results.json", "w"), indent=1)
        log("lane complete")

if __name__ == "__main__":
    main()
