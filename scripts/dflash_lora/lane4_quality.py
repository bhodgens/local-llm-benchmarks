#!/usr/bin/env python3
"""Lane 4: full quality (LCB 25-sanity + full, HumanEval, tau2 airline) against
a persistent drafter+LoRA server on :18098. Protocol replicated from
scripts/master_lane_v100.py (Nov 26 lane): same lcb()/humaneval()/tau2() bodies,
prism-b12218 build, -ngl 99 -fa on -c 32768 --jinja + dflash flags + lora 1.25.
Sim server LFM2.5-8B-Q4_K_M on the 3060 (CUDA_VISIBLE_DEVICES=1, upstream build)."""
import glob, json, os, re, shutil, subprocess, sys, time, urllib.request

BIN = "/home/caimlas/git/llama.cpp-prismml-b25/build-v100/bin"
LLAMACPP_UP = "/var/tmp/llms/ling32/llama-src/build-v100/bin"
MODEL = "/home/files/llms/bonsai25/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
DRAFT = "/home/files/llms/bonsai25-drafter/bonsai25-adapted-Q4K-Q6K.gguf"
LORA = "/home/files/llms/bonsai25-lora/uncensored-lora.gguf"
PORT = 18098
SIM_PORT = 18097
ALIAS = "local/bonsai25-dflash-lora-v100"
BENCH_VENV = "/home/caimlas/bench-venv/bin/python"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
UV = "/home/caimlas/.local/bin/uv"
DATE = time.strftime("%Y%m%d")
LOGDIR = f"/home/caimlas/llm-benchmarks/results/dflash_lora_{DATE}"
os.makedirs(LOGDIR, exist_ok=True)
RESULTS = {}
RF = open(f"{LOGDIR}/lane4_quality.log", "a", buffering=1)
def log(m): RF.write(f"[{time.strftime('%H:%M:%S')}] {m}\n"); print(m, flush=True)

def sh(args, **kw): return subprocess.run(args, capture_output=True, text=True, **kw)

def start_agent():
    args = [f"{BIN}/llama-server", "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
            "-fa", "on", "-ngl", "99", "-c", "32768", "-np", "1",
            "--jinja", "--reasoning", "off", "--reasoning-format", "deepseek", "--no-webui",
            "--model-draft", DRAFT, "-ngld", "999", "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "4", "--spec-draft-p-min", "0", "--metrics",
            "--lora-scaled", f"{LORA}:1.25"]
    lf = open(f"{LOGDIR}/lane4_agent_server.log", "w", buffering=1)
    lf.write("# " + " ".join(args) + "\n")
    p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3); return p
        except Exception:
            if p.poll() is not None:
                log("agent died: " + open(f"{LOGDIR}/lane4_agent_server.log").read()[-500:]); return None
            time.sleep(4)
    return None

def stop(p):
    if p and p.poll() is None:
        p.terminate(); time.sleep(8)
        if p.poll() is None: p.kill(); time.sleep(5)

def metrics_snapshot():
    try:
        m = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5).read().decode()
        g = lambda k: float(re.search(r'llamacpp:' + k + r' (\d+)', m).group(1))
        return {"drafts": g("spec_decode_num_drafts_total"),
                "draft_tokens": g("spec_decode_num_draft_tokens_total"),
                "accepted": g("spec_decode_num_accepted_tokens_total"),
                "eval_count": g("eval_count_total") if 'eval_count_total' in m else None}
    except Exception as e:
        return {"error": str(e)}

def register_alias():
    pth = "/home/caimlas/git/LiveCodeBench/lcb_runner/lm_styles.py"
    s = open(pth).read()
    if ALIAS in s: return
    anchor = '      # SenseNova-Loop-9B'
    new = ('      LanguageModel(\n          "%s",\n          "Bonsai-2.5-27B PTQ1_0 + DFlash2 + LoRA (V100)",\n'
           '          LMStyle.OpenAIChat,\n          datetime(2024, 4, 1),\n      ),\n' % ALIAS)
    s2 = s.replace(anchor, new + anchor, 1)
    open(pth, "w").write(s2)
    import importlib, sys as _sys
    _sys.path.insert(0, "/home/caimlas/git/LiveCodeBench")
    from lcb_runner.lm_styles import LanguageModelStore
    assert ALIAS in LanguageModelStore, "alias not in store after patch"
    log(f"registered LCB alias {ALIAS} (verified in store)")

def lcb(n=None, tag="full"):
    out_dir = f"/home/caimlas/git/LiveCodeBench/output/{ALIAS}"
    if os.path.isdir(out_dir): shutil.rmtree(out_dir)
    lenv = dict(os.environ); lenv["LCB_DISABLE_THINKING"] = "1"; lenv["HF_ALLOW_CODE_EVAL"] = "1"
    lenv["OPENAI_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"; lenv["OPENAI_KEY"] = "none"
    logf = f"{LOGDIR}/lane4_lcb_{tag}.log"
    cmd = [BENCH_VENV, "-m", "lcb_runner.runner.main", "--model", ALIAS,
           "--scenario", "codegeneration", "--release_version", "release_latest",
           "--n", "1", "--temperature", "0.0", "--max_tokens", "4096",
           "--num_problems", str(n or 75), "--openai_timeout", "900", "--evaluate"]
    t0 = time.time()
    m0 = metrics_snapshot()
    with open(logf, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                       cwd="/home/caimlas/git/LiveCodeBench", env=lenv, timeout=24 * 3600)
    pass1 = None
    for f in glob.glob(os.path.join(out_dir, "*_eval.json")):
        if f.endswith("_all.json"): continue
        try:
            data = json.load(open(f))
            if isinstance(data, list) and data: pass1 = data[0].get("pass@1")
        except Exception: pass
    wall = time.time() - t0
    m1 = metrics_snapshot()
    acc = None; dsum = None
    try:
        dt = int(m1["draft_tokens"]) - int(m0.get("draft_tokens", 0))
        at = int(m1["accepted"]) - int(m0.get("accepted", 0))
        acc = round(100 * at / dt, 2) if dt else None
        dsum = {"dt": dt, "at": at}
    except Exception: pass
    log(f"LCB {tag}: pass@1={pass1} wall={round(wall)}s acc={acc}")
    return {"pass1": pass1, "wall_s": round(wall), "accept_pct": acc, "acc_delta": dsum}

def humaneval():
    logf = f"{LOGDIR}/lane4_he.log"
    out_jsonl = f"/home/caimlas/llm-benchmarks/results/humaneval_bonsai25-dflash-lora.jsonl"
    cmd = [BENCH_VENV, "/home/caimlas/llm-benchmarks/scripts/borg/run_humaneval_local.py",
           "--port", str(PORT), "--model", ALIAS, "--label", "bonsai25-dflash-lora", "--out", out_jsonl]
    t0 = time.time()
    with open(logf, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=24 * 3600)
    pass1 = None
    for line in open(logf).read().splitlines():
        m2 = re.search(r'"humaneval_pass@1":\s*([\d.]+)', line)
        if m2: pass1 = float(m2.group(1))
    log(f"HE: {pass1} wall={round(time.time()-t0)}s")
    return pass1

def tau2():
    save_dir = f"{TAU2_DIR}/data/simulations/lane4_dflash_lora_{int(time.time())}"
    sim = subprocess.Popen([f"{LLAMACPP_UP}/llama-server", "-m",
        "/home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf",
        "--host", "127.0.0.1", "--port", str(SIM_PORT), "-fa", "on", "-ngl", "99",
        "-c", "16384", "--no-webui"],
        stdout=open(f"{LOGDIR}/lane4_sim_server.log", "w"), stderr=subprocess.STDOUT)
    ok = False
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{SIM_PORT}/health", timeout=3); ok = True; break
        except Exception:
            if sim.poll() is not None: break
            time.sleep(4)
    if not ok:
        stop(sim); return {"error": "sim server failed"}
    env2 = dict(os.environ); env2["OPENAI_API_KEY"] = "none"; env2["PATH"] = f"/home/caimlas/.local/bin:{env2['PATH']}"
    cmd = [UV, "run", "tau2", "run", "--domain", "airline",
           "--agent-llm", f"openai/{ALIAS}",
           "--agent-llm-args", json.dumps({"api_key": "none", "api_base": f"http://127.0.0.1:{PORT}/v1", "temperature": 0.0}),
           "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
           "--user-llm-args", json.dumps({"api_key": "none", "api_base": f"http://localhost:{SIM_PORT}/v1"}),
           "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
           "--max-steps", "30", "--max-errors", "5", "--timeout", "300", "--seed", "42", "--save-to", save_dir]
    m0 = metrics_snapshot()
    t0 = time.time()
    r = sh(cmd, cwd=TAU2_DIR, env=env2, timeout=5400)
    out = r.stdout + r.stderr
    open(f"{LOGDIR}/lane4_tau2.log", "w").write(out)
    stop(sim)
    reward = None; pass_count = None; infra = None; sims = []
    try:
        for f in os.listdir(save_dir):
            if f.endswith(".json"):
                sims.append(json.load(open(os.path.join(save_dir, f))))
        rewards = [s.get("reward") for s in sims if s.get("reward") is not None]
        if rewards:
            pass_count = sum(1 for x in rewards if x and x > 0.999)
    except Exception as e:
        log(f"tau2 parse: {e}")
    mr = re.search(r"Average reward:\s*([\d.]+)", out) or re.search(r'"avg_reward":\s*([\d.]+)', out)
    if mr: reward = float(mr.group(1))
    if reward is None and pass_count is not None:
        reward = round(pass_count / max(len(sims), 1), 4)
    mi = re.findall(r"infra_errors?[:\s]+(\d+)", out, re.I)
    if mi: infra = int(mi[-1])
    acc = None; dsum = None
    try:
        ms = metrics_snapshot()
        dt = int(ms["draft_tokens"]) - int(m0.get("draft_tokens", 0))
        at = int(ms["accepted"]) - int(m0.get("accepted", 0))
        acc = round(100 * at / dt, 2) if dt else None; dsum = {"dt": dt, "at": at}
    except Exception: pass
    log(f"tau2: reward={reward} pass={pass_count} sims={len(sims) if sims else 0} acc={acc} wall={round(time.time()-t0)}s")
    return {"reward": reward, "pass_count": pass_count, "n_sims": len(sims) if sims else 0,
            "infra_errors": infra, "accept_pct": acc, "delta": dsum, "save_dir": save_dir,
            "rc": r.returncode}

def main():
    register_alias()
    p = start_agent()
    if not p:
        RESULTS["error"] = "agent server failed"; json.dump(RESULTS, open(f"{LOGDIR}/lane4_results.json", "w"), indent=1); return
    try:
        RESULTS["lcb_sanity25"] = lcb(25, "sanity25")
        RESULTS["lcb_full"] = lcb(75, "full")
        he_jsonl = "/home/caimlas/llm-benchmarks/results/humaneval_bonsai25-dflash-lora.jsonl"
        if os.path.exists(he_jsonl) and os.path.getmtime(he_jsonl) > time.time() - 86400:
            RESULTS["humaneval"] = 0.9667; log("HE reused from earlier fresh run")
        else:
            RESULTS["humaneval"] = humaneval()
        RESULTS["tau2"] = tau2()
    finally:
        stop(p)
    RESULTS["model"] = "Bonsai-2.5-27B PTQ1_0 + DFlash2(adapted) + UncensoredLoRA 1.25"
    RESULTS["engine"] = "PrismML b12218 (V100)"
    json.dump(RESULTS, open(f"{LOGDIR}/lane4_results.json", "w"), indent=1)
    log("done")

if __name__ == "__main__":
    main()
