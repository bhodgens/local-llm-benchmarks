#!/usr/bin/env python3
"""Inkling-2-Mini (thinkingmachines) V100 intake lane, Nov 2026.

Model: 26.4B MoE / 3.4B active (5.4B effective w/ 3x looped middle layers),
1M ctx native, hybrid local/global attention + shortconv, multimodal (text-only
bench here). Engine: build-bench @ 29b52d398 (inkling2_loop arch support).
Quant decision: Q8_0 (27.8GB, primary) + IQ4_NL (17.6GB, secondary) — both
ggml-org, imatrix-based.

Stages per quant: speed probe, llama-bench pp512, sanity:25, HumanEval, LCB 75,
tau2 (agent V100, user-sim LFM2.5-8B on... 3060? NO — 3060 hosts prod bonsai/
gemma co-tenant; sim runs on V100 AFTER agent server is stopped, same card,
sequentially — V100-only maintenance window).

Prod handling: btl4-q4km.service (V100, 28.7GB) stopped ONCE at start,
restored in finally (lifecycle rule 2). 3060 prod untouched.
Bench ports: 18095 (agent), 18097 (sim). Results: results/intake_inkling2_<ts>.json
"""
import subprocess, json, time, os, re, glob, urllib.request, shutil, sys, http.client
from datetime import datetime, timezone

BIN = "/home/caimlas/git/llama.cpp/build-bench/bin"
LCB_DIR = "/home/caimlas/git/LiveCodeBench"
BENCH_PY = "/home/caimlas/bench-venv/bin/python"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
LLMS = "/home/files/llms"
HE_PROXY = "/home/caimlas/llm-benchmarks/scripts/borg/run_humaneval_local.py"
SIM_FILE = "LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf"
AGENT_PORT = 18095
SIM_PORT = 18097
TS = datetime.now().strftime("%Y%m%d-%H%M%S")
OUT_FILE = f"/home/caimlas/llm-benchmarks/results/intake_inkling2_{TS}.json"
OUT = {}

MODELS = [
    {
        "name": "Inkling-2-Mini Q8_0 (V100)",
        "key": "local/inkling2-mini-q8-v100",
        "file": f"{LLMS}/inkling2-mini/Inkling-2-Mini-Q8_0.gguf",
        "port": AGENT_PORT, "gpu": "0",
        # Q8 27.8GB on 32GB card -> ctx 32768, parallel 1. Hybrid attention + SWA keeps KV small.
        "args": ["-ngl", "99", "-c", "32768", "-fa", "1", "--jinja", "-sm", "none",
                 "--parallel", "1", "--temp", "0.0"],
    },
    {
        "name": "Inkling-2-Mini IQ4_NL (V100)",
        "key": "local/inkling2-mini-iq4nl-v100",
        "file": f"{LLMS}/inkling2-mini/Inkling-2-Mini-IQ4_NL.gguf",
        "port": AGENT_PORT, "gpu": "0",
        "args": ["-ngl", "99", "-c", "65536", "-fa", "1", "--jinja", "-sm", "none",
                 "--parallel", "1", "--temp", "0.0"],
    },
]

class L:
    def __init__(self): self.buf = []
    def p(self, s=""):
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{ts}] {s}"
        self.buf.append(line); print(line, flush=True)

log = L()

def sh(cmd, timeout=3600, cwd=None):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd)

# Snapshot whichever subagent-leg service was running on :8082 at lane start
# (btl4-q4km OR gemma4-12b-qat OR ...) and restore THAT, not a hardcoded unit.
# Lesson 2026-11-21: hardcoded btl4 restore reverted the user's requested gemma-4
# prod state after the swap. Never assume the old model is still prod.
import subprocess as _sp
def _active_v100_subagent_unit():
    for u in ("gemma4-12b-qat", "btl4-q4km"):
        r = _sp.run(f"systemctl is-active {u}.service", shell=True, capture_output=True, text=True)
        if r.stdout.strip() == "active":
            return u
    return None

PROD_UNIT = _active_v100_subagent_unit()

def stop_prod():
    if PROD_UNIT:
        sh(f"sudo -n systemctl stop {PROD_UNIT}.service")
        time.sleep(5)
        log.p(f"[prod] stopped {PROD_UNIT} (V100 freed)")
    else:
        log.p("[prod] no V100 subagent unit active at start; nothing to stop")

def start_prod():
    if PROD_UNIT:
        sh(f"sudo -n systemctl start {PROD_UNIT}.service")
        time.sleep(5)
        log.p(f"[prod] restart issued {PROD_UNIT}")
    else:
        log.p("[prod] nothing was running at lane start; not starting anything")

def wait_health(port, tries=240):
    for _ in range(tries):
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2) as r:
                if json.load(r).get("status") == "ok": return True
        except Exception: time.sleep(5)
    return False

def props(port):
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/props", timeout=3) as r:
            return json.load(r).get("model_path", "")
    except Exception: return ""

def start_srv(m):
    env = {"CUDA_VISIBLE_DEVICES": m["gpu"], "PATH": "/usr/bin:/bin"}
    cmd = [f"{BIN}/llama-server", "-m", m["file"], "--port", str(m["port"])] + m["args"]
    safe = re.sub(r'[^A-Za-z0-9]+', '_', m["name"])[:60]
    p = subprocess.Popen(cmd, stdout=open(f"/tmp/agent_{safe}.log", "w"),
                         stderr=subprocess.STDOUT, env=env)
    if not wait_health(m["port"]):
        log.p(f"  agent {m['name']} FAILED to start"); p.terminate(); return None
    log.p(f"  agent up on :{m['port']} props={props(m['port'])}")
    return p

def start_sim(gpu="0"):
    env = {"CUDA_VISIBLE_DEVICES": gpu, "PATH": "/usr/bin:/bin"}
    cmd = [f"{BIN}/llama-server", "-m", os.path.join(LLMS, SIM_FILE), "--port", str(SIM_PORT),
           "-ngl", "99", "-c", "32768", "-fa", "1", "--jinja", "-sm", "none", "--parallel", "1"]
    p = subprocess.Popen(cmd, stdout=open("/tmp/user_sim_inkling.log", "w"), stderr=subprocess.STDOUT, env=env)
    if not wait_health(SIM_PORT):
        log.p("  sim FAILED to start"); p.terminate(); return None
    log.p(f"  sim up on :{SIM_PORT} (gpu {gpu})")
    return p

def speed_probe(port):
    best = 0.0; last = None
    for _ in range(2):
        try:
            body = json.dumps({"messages": [{"role": "user", "content":
                "Write a detailed essay about the history of computing, from Babbage to modern GPUs."}],
                "max_tokens": 256, "temperature": 0.0, "stream": False})
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
            t0 = time.time()
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            d = json.loads(conn.getresponse().read())
            dt = time.time() - t0
            toks = (d.get("usage") or {}).get("completion_tokens")
            conn.close()
            if toks: best = max(best, toks / dt)
        except Exception as e:
            last = str(e)
    return {"decode_tps": round(best, 2)} if best else {"error": last or "no tokens"}

def prefill_probe(m):
    cmd = f"CUDA_VISIBLE_DEVICES={m['gpu']} {BIN}/llama-bench -m {m['file']} -p 512 -n 1 -fa 1 -t 8 -o json 2>/dev/null"
    r = sh(cmd, timeout=1800)
    try:
        data = json.loads(r.stdout)
        if isinstance(data, list):
            for row in data:
                if row.get("n_prompt") == 512:
                    return {"prompt_tps": round(row.get("avg_ts", 0), 2)}
    except Exception:
        pass
    return {"prompt_tps": None, "raw": r.stdout[-200:]}

def run_sanity(m):
    gate = "/home/caimlas/llm-benchmarks/scripts/run_benchkit_gate.py"
    safe = re.sub(r'[^A-Za-z0-9]+', '_', m["name"]).strip('_')
    cmd = [BENCH_PY, gate, "--model-file", m["file"], "--name", m["name"],
           "--gpu", str(m["gpu"]), "--benchmarks", "sanity:25", "--binary",
           f"{BIN}/llama-server"]
    r = sh(" ".join(["'" + x.replace("'", "'\\''") + "'" for x in cmd]), timeout=7200)
    out = r.stdout + r.stderr
    m2 = re.search(r'([\d.]+)%\s*\((\d+)/(\d+)\)', out)
    if m2:
        return {"sanity_pct": float(m2.group(1)), "passed": int(m2.group(2)), "total": int(m2.group(3))}
    return {"error": out[-300:] if out else "empty"}

def run_lcb(m):
    out_dir = os.path.join(LCB_DIR, "output", m["name"])
    if os.path.isdir(out_dir): shutil.rmtree(out_dir)
    lenv = dict(os.environ); lenv["LCB_DISABLE_THINKING"] = "1"; lenv["HF_ALLOW_CODE_EVAL"] = "1"
    lenv["OPENAI_BASE_URL"] = f"http://127.0.0.1:{m['port']}/v1"; lenv["OPENAI_KEY"] = "none"
    logf = f"/tmp/lcb_{m['key'].split('/')[-1]}.log"
    t0 = time.time()
    with open(logf, "w") as lf:
        subprocess.run([BENCH_PY, "-m", "lcb_runner.runner.main",
                        "--model", m["key"], "--scenario", "codegeneration",
                        "--release_version", "release_latest", "--n", "1",
                        "--temperature", "0.0", "--max_tokens", "4096",
                        "--num_problems", "75", "--openai_timeout", "900",
                        "--evaluate"],
                       stdout=lf, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=lenv,
                       timeout=24*3600)
    wall = round(time.time()-t0, 1)
    pass1 = None
    for f in glob.glob(os.path.join(out_dir, "*_eval.json")):
        if f.endswith("_all.json"): continue
        try:
            data = json.load(open(f))
            if isinstance(data, list) and data:
                pass1 = data[0].get("pass@1")
        except Exception: pass
    if pass1 is None:
        txt = open(logf).read().strip()
        m2 = re.search(r"^([\d.]+)$", txt.splitlines()[-1].strip())
        if m2: pass1 = float(m2.group(1))
    return {"pass_at_1": pass1, "wall_s": wall, "log": logf}

def run_humaneval(m):
    logf = f"/tmp/he_{m['key'].split('/')[-1]}.log"
    out_jsonl = f"/home/caimlas/llm-benchmarks/results/humaneval_{m['key'].split('/')[-1]}.jsonl"
    safe = re.sub(r'[^A-Za-z0-9]+', '_', m["name"]).strip('_')
    t0 = time.time()
    with open(logf, "w") as lf:
        subprocess.run([BENCH_PY, HE_PROXY, "--port", str(m["port"]),
                        "--model", m["name"], "--label", safe, "--out", out_jsonl],
                       stdout=lf, stderr=subprocess.STDOUT, timeout=24*3600)
    wall = round(time.time()-t0, 1)
    pass1 = None
    txt = open(logf).read()
    for line in txt.splitlines():
        m2 = re.search(r'"humaneval_pass@1":\s*([\d.]+)', line)
        if m2: pass1 = float(m2.group(1))
    return {"pass_at_1": pass1, "wall_s": wall, "log": logf}

def run_tau2(m, sim_port):
    safe = re.sub(r'[^A-Za-z0-9]+', '_', m["name"]).strip('_')
    save_dir = os.path.join(TAU2_DIR, "data", "simulations", f"tau2_{safe}")
    if os.path.isdir(save_dir): shutil.rmtree(save_dir)
    agent_model = f"openai/{safe}"
    user_model = "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2"
    cmd = ["uv", "run", "tau2", "run", "--domain", "airline",
           "--agent-llm", agent_model,
           "--agent-llm-args", json.dumps({"api_key": "none", "api_base": f"http://127.0.0.1:{m['port']}/v1", "temperature": 0.0}),
           "--user-llm", user_model,
           "--user-llm-args", json.dumps({"api_key": "none", "api_base": f"http://localhost:{sim_port}/v1"}),
           "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
           "--max-steps", "30", "--max-errors", "5", "--timeout", "300", "--seed", "42",
           "--save-to", save_dir]
    env = dict(os.environ); env["OPENAI_API_KEY"] = "none"
    logf = f"/tmp/tau2_{safe}.log"
    t0 = time.time()
    with open(logf, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=TAU2_DIR, env=env, timeout=24*3600)
    wall = round(time.time()-t0, 1)
    reward = None; sims = 0; scored = 0; infra = 0
    rj = os.path.join(save_dir, "results.json")
    if os.path.exists(rj):
        try:
            data = json.load(open(rj))
            sims = data.get("simulations", [])
            vals = [(s.get("reward_info") or {}).get("reward") for s in sims]
            scored = sum(1 for v in vals if v is not None)
            infra = sum(1 for s in sims if s.get("termination_reason") == "infrastructure_error")
            reward = round(sum(v for v in vals if v is not None) / 15.0, 4) if len(vals) == 15 else None
        except Exception as e:
            log.p("  tau2 parse err: " + str(e))
    return {"tau2_reward": reward, "sims": len(sims) if isinstance(sims, list) else 0,
            "scored": scored, "infra": infra, "wall_s": wall, "log": logf}

def full_lane(m, sim_gpu="0"):
    log.p(f"=== FULL LANE {m['name']} ===")
    res = {}
    ap = start_srv(m)
    if not ap: return {"error": "agent failed"}
    try:
        res["speed"] = speed_probe(m["port"])
        res["prefill"] = prefill_probe(m)
        log.p(f"  speed={res['speed'].get('decode_tps')} prefill={res['prefill'].get('prompt_tps')}")
        res["sanity"] = run_sanity(m)
        log.p(f"  sanity={res['sanity']}")
        res["lcb"] = run_lcb(m)
        log.p(f"  lcb={res['lcb'].get('pass_at_1')}")
        res["humaneval"] = run_humaneval(m)
        log.p(f"  humaneval={res['humaneval'].get('pass_at_1')}")
        # tau2: stop agent, start sim on the freed V100, restart agent (both fit: Q8 27.8+8B sim? NO —
        # Q8 alone eats the card. Sim runs while agent is DOWN is useless; so for Q8 lane run tau2 with
        # sim on CPU (-ngl 0, slow but functional); for IQ4_NL (17.6GB) sim fits on GPU alongside.
        ap.terminate(); ap.wait(timeout=15); time.sleep(3)
        ngl = "99" if "IQ4" in m["name"] else "0"
        env = {"CUDA_VISIBLE_DEVICES": sim_gpu, "PATH": "/usr/bin:/bin"}
        cmd = [f"{BIN}/llama-server", "-m", os.path.join(LLMS, SIM_FILE), "--port", str(SIM_PORT),
               "-ngl", ngl, "-c", "32768", "-fa", "1", "--jinja", "-sm", "none", "--parallel", "1"]
        sp = subprocess.Popen(cmd, stdout=open("/tmp/user_sim_inkling.log", "w"), stderr=subprocess.STDOUT, env=env)
        if wait_health(SIM_PORT):
            log.p(f"  sim up on :{SIM_PORT} (ngl={ngl})")
            ap = start_srv(m)
            if ap:
                res["tau2"] = run_tau2(m, SIM_PORT)
                log.p(f"  tau2={res['tau2'].get('tau2_reward')}")
                ap.terminate(); ap.wait(timeout=15)
        else:
            log.p("  sim FAILED; tau2 skipped")
        sp.terminate(); sp.wait(timeout=15)
        time.sleep(3)
    except Exception as e:
        log.p(f"  ERROR in {m['name']}: {e}")
    finally:
        try: ap.terminate(); ap.wait(timeout=10)
        except Exception: pass
    OUT[m["name"]] = res
    json.dump(OUT, open(OUT_FILE, "w"), indent=1, default=str)
    log.p(f"  saved -> {OUT_FILE}")
    return res

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "full"
    only = sys.argv[2] if len(sys.argv) > 2 else None
    models = [m for m in MODELS if (only is None or only in m["file"])]
    missing = [m["file"] for m in models if not os.path.exists(m["file"])]
    if missing:
        log.p(f"[abort] missing files: {missing}"); sys.exit(2)
    log.p(f"== INTAKE START (stage={stage}) ==")
    if stage == "full":
        stop_prod()
        try:
            for m in models:
                full_lane(m)
        finally:
            start_prod()
            json.dump(OUT, open(OUT_FILE, "w"), indent=1, default=str)
            log.p(f"[done] -> {OUT_FILE}")
    elif stage == "smoke":
        # no prod stop; tiny load probe only (requires <28GB free -> only IQ4 while prod up? no; smoke = load+1 gen)
        m = models[0]
        res = {}
        ap = start_srv(m)
        if ap:
            res["speed"] = speed_probe(m["port"])
            log.p(f"  smoke speed={res['speed']}")
            ap.terminate(); ap.wait(timeout=10)
        OUT[m["name"]] = res
        json.dump(OUT, open(OUT_FILE, "w"), indent=1, default=str)
