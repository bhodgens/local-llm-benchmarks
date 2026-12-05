#!/usr/bin/env python3
"""Borg R9700 Strata lane for Qwen4-35B-A3B UD-IQ4_XS.
Legs: speed probe (streaming), LCB 75, tau2 airline 15.
Agent: borg 127.0.0.1:8080 (run from borg via ssh). Sim: socrates 3060 :18095.
NOTE: this script RUNS ON BORG (llm-benchmarks synced there? No - keep it simple: LCB/tau2 run on
socrates, pointing at borg over the network via 10.9.8.195:8080; sim on socrates local 18095.
"""
import subprocess, json, os, sys, time

ROLE = sys.argv[1] if len(sys.argv) > 1 else "all"
AGENT_BASE = "http://127.0.0.1:18097/v1"
SIM_PORT = 18095
TAU2_DIR = "/home/caimlas/git/tau2-bench"
LCB_DIR = "/home/caimlas/git/LiveCodeBench"
LOGS = "/tmp/coding-bench/logs"
MODEL_ID = "local/qwen4-35b-a3b-ud-iq4xs"

env = dict(os.environ)
env["OPENAI_API_KEY"] = "none"
env["OPENAI_BASE_URL"] = AGENT_BASE
env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")

def speed_probe():
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [
        {"role": "user", "content": "Write a 300-word essay about the history of computing."}],
        "max_tokens": 512, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False}}).encode()
    t0 = time.time(); tok = 0
    req = urllib_request(AGENT_BASE + "/chat/completions", body)
    for line in req:
        line = line.strip()
        if not line.startswith(b"data:"): continue
        p = line[5:].strip()
        if p == b"[DONE]": break
        try: d = json.loads(p)
        except Exception: continue
        if d.get("usage") and d["usage"].get("completion_tokens"): tok = d["usage"]["completion_tokens"]
    el = time.time() - t0
    tps = tok / el if el else 0
    print(f"speed probe: {tok} tok in {el:.1f}s = {tps:.1f} tok/s (thinking off)")
    return tps

def urllib_request(url, body):
    import urllib.request
    r = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=600)

def run_lcb():
    outdir = os.path.join(LCB_DIR, "output", "local_qwen4-35b-a3b-ud-iq4xs")
    if os.path.exists(outdir):
        import shutil; shutil.rmtree(outdir)
    cmd = ["/home/caimlas/bench-venv/bin/python", "-m", "lcb_runner.runner.main",
           "--model", MODEL_ID, "--scenario", "codegeneration",
           "--release_version", "release_latest", "--n", "1",
           "--temperature", "0.0", "--max_tokens", "4096",
           "--num_problems", "75",
           "--openai_timeout", "900", "--evaluate"]
    env["OPENAI_KEY"] = "none"
    env["OPENAI_BASE_URL"] = AGENT_BASE
    env["HF_ALLOW_CODE_EVAL"] = "1"
    env["LCB_DISABLE_THINKING"] = "1"
    print("  Running LCB (75 problems, server thinking off)...", flush=True)
    log = open(os.path.join(LOGS, "qwen4_r9700_lcb.log"), "w")
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=env)
    log.close()
    print("LCB exit:", r.returncode)

def run_tau2():
    safe = "Qwen4-35B-A3B-UD-IQ4_XS_R9700"
    save_dir = f"tau2_r9700_{safe}"
    cmd = ["uv", "run", "tau2", "run", "--domain", "airline",
           "--agent-llm", f"openai/{safe}",
           "--agent-llm-args", json.dumps({"api_key": "none",
               "api_base": AGENT_BASE, "temperature": 0.0}),
           "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
           "--user-llm-args", json.dumps({"api_key": "none",
               "api_base": f"http://localhost:{SIM_PORT}/v1"}),
           "--num-tasks", "15", "--num-trials", "1",
           "--max-concurrency", "2", "--max-steps", "30",
           "--max-errors", "5", "--timeout", "300",
           "--seed", "42", "--save-to", save_dir]
    env2 = dict(env); env2["OPENAI_API_KEY"] = "none"
    log = open(os.path.join(LOGS, "qwen4_r9700_tau2.log"), "w")
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=86400, cwd=TAU2_DIR, env=env2)
    log.close()
    results_file = os.path.join(TAU2_DIR, "data", "simulations", save_dir, "results.json")
    if os.path.exists(results_file):
        d = json.load(open(results_file))
        sims = d.get("simulations", [])
        rewards = [ (s.get("reward_info") or {}).get("reward") or 0.0 for s in sims ]
        print(f"tau2: {sum(rewards)/len(rewards):.4f} over {len(rewards)}")

if ROLE in ("all", "speed"): speed_probe()
if ROLE in ("all", "lcb"): run_lcb()
if ROLE in ("all", "tau2"): run_tau2()
