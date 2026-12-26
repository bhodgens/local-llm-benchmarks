#!/usr/bin/env python3
"""Inkling 2 Mini (IQ4_NL + DSpark) via native Lucebox on borg R9700.
Server: borg:8090 (tunnel from socrates :18098). Sim: LFM2.5 on 3060 :18095.
Usage: lane_inkling_lucebox_borg.py [speed|lcb|tau2|all]"""
import subprocess, json, os, re, sys, time, urllib.request as ur

AGENT_BASE = os.environ.get("AGENT_BASE_OVERRIDE", "http://127.0.0.1:18098/v1")
LANE_NAME = os.environ.get("LANE_NAME", "inkling-2-mini-iq4nl-lucebox")
DISPLAY = os.environ.get("LANE_DISPLAY", "Inkling-2-Mini IQ4_NL (R9700 Lucebox)")
MODEL_Q = os.environ.get("LANE_MODEL", "inkling")
LOGS = "/tmp/coding-bench/logs"
LCB_DIR = "/home/caimlas/git/LiveCodeBench"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
os.makedirs(LOGS, exist_ok=True)

def post(url, body, timeout=600):
    req = ur.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(ur.urlopen(req, timeout=timeout))

def speed():
    out = []
    for rep in range(2):
        d, t0 = None, time.time()
        r = ur.Request(AGENT_BASE.replace("/v1", "") + "/v1/chat/completions",
            json.dumps({"model": MODEL_Q, "temperature": 0.7, "max_tokens": 512,
                        "messages": [{"role": "user", "content": "Write a haiku about GPUs. Be concise."}]}).encode(),
            {"Content-Type": "application/json"})
        t0 = time.time()
        raw = ur.urlopen(r, timeout=600).read().decode("utf-8", "replace")
        if raw.lstrip().startswith("data:"):  # SSE-shaped engines (ZINC)
            d = {}
            for line in raw.splitlines():
                if line.startswith("data:") and "[DONE]" not in line:
                    try: d = json.loads(line[5:])
                    except Exception: pass
        else:
            d = json.loads(raw)
        el = time.time() - t0
        nt = d["usage"]["completion_tokens"]
        out.append(f"run{rep}: {nt} tok / {el:.1f}s = {nt/el:.1f} t/s")
    print("SPEED " + " | ".join(out), flush=True)

def lcb():
    outdir = os.path.join(LCB_DIR, "output", DISPLAY)
    if os.path.exists(outdir):
        import shutil; shutil.rmtree(outdir)
    env = dict(os.environ)
    env.update({"OPENAI_KEY": "none", "OPENAI_BASE_URL": AGENT_BASE, "HF_ALLOW_CODE_EVAL": "1"})
    cmd = ["/home/caimlas/bench-venv/bin/python", "-m", "lcb_runner.runner.main",
           "--model", f"local/{LANE_NAME}", "--scenario", "codegeneration",
           "--release_version", "release_latest", "--n", "1", "--temperature", "0.0",
           "--max_tokens", "4096", "--num_problems", "75", "--openai_timeout", "900", "--evaluate"]
    # v3: think-ON must set LCB_ENABLE_THINKING=1 (lm_styles flag gates chat template thinking);
    # v4: robust LCB extract handles reasoning_content-only / None outputs instead of crashing
    if os.environ.get("LCB_ENABLE_THINKING"):
        env.setdefault("LCB_ENABLE_THINKING", "1")
        env["LCB_ENABLE_THINKING"] = "1"
    log = open(os.path.join(LOGS, f"{LANE_NAME}_lcb.log"), "w")
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=env)
    log.close()
    print("LCB exit:", r.returncode, flush=True)
    p = os.path.join(outdir, "Scenario.codegeneration_1_0.0_eval.json")
    if os.path.exists(p):
        d = json.load(open(p))
        rates = [float(x["pass@1"]) for x in d if isinstance(x, dict) and isinstance(x.get("pass@1"), (int, float))]
        if rates:
            print(f"LCB pass@1: {sum(rates)/len(rates):.4f} ({int(sum(rates))}/{len(rates)})", flush=True)
            json.dump({"pass_at_1": sum(rates)/len(rates), "problems": len(rates)},
                      open(f"/tmp/coding-bench/{LANE_NAME}_lcb.json", "w"))

def tau2():
    safe = DISPLAY.replace(" ", "-").replace("(", "").replace(")", "")
    save_dir = f"tau2_borg_{safe}"
    # stale results.json from a prior attempt makes the tau2 CLI prompt for resume
    # -> EOFError in a non-interactive job. Fresh run each time.
    stale = os.path.join(TAU2_DIR, "data", "simulations", save_dir)
    if os.path.exists(stale):
        import shutil; shutil.rmtree(stale)
        print("TAU2_STALE_DIR_CLEARED", save_dir, flush=True)
    cmd = ["uv", "run", "tau2", "run", "--domain", "airline",
           "--agent-llm", f"openai/{safe}",
           "--agent-llm-args", json.dumps({"api_key": "none", "api_base": AGENT_BASE, "temperature": 0.0}),
           "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
           "--user-llm-args", json.dumps({"api_key": "none", "api_base": "http://localhost:18095/v1"}),
           "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
           "--max-steps", "30", "--max-errors", "5", "--timeout", "600", "--seed", "42",
           "--save-to", save_dir]
    env2 = dict(os.environ); env2["OPENAI_API_KEY"] = "none"
    env2["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env2.get("PATH", "")
    lf = open(os.path.join(LOGS, f"{LANE_NAME}_tau2.log"), "w")
    r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=86400, cwd=TAU2_DIR, env=env2)
    lf.close()
    rf = os.path.join(TAU2_DIR, "data", "simulations", save_dir, "results.json")
    rewards, terms = [], {}
    if os.path.exists(rf):
        sims = json.load(open(rf)).get("simulations", [])
        for s in sims:
            rev = (s.get("reward_info") or {}).get("reward")
            if rev is not None: rewards.append(float(rev))
            at = (s.get("termination_reason") or "unknown").lower()
            terms[at] = terms.get(at, 0) + 1
    mean = sum(rewards)/15 if rewards else None
    print(f"tau2: {mean} over 15, terms={terms}, exit={r.returncode}", flush=True)
    json.dump({"reward": mean, "tasks": len(rewards), "terms": terms},
              open(f"/tmp/coding-bench/{LANE_NAME}_tau2.json", "w"))

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("speed", "all"): speed()
    if what in ("lcb", "all"): lcb()
    if what in ("tau2", "all"): tau2()
