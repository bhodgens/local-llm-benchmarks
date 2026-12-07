#!/usr/bin/env python3
"""tau2 rerun for Qwen4-35B thinking-off tool-refusal verification.
Reuses the lane's proven tau2 invocation verbatim. Sim on 18095, agent on 18096."""
import subprocess, json, os, re, time

TAU2_DIR = "/home/caimlas/git/tau2-bench"
PORT = 18096
USER_PORT = 18095
safe = "Qwen4-35B-A3B-UD-Q4_K_M_V100-thinkoff-t600"
save_dir = f"tau2_v100_{safe}"
LOGS = "/tmp/coding-bench/logs"
logpath = os.path.join(LOGS, "qwen4_v100_tau2_thinkoff.log")

cmd = ["uv", "run", "tau2", "run",
       "--domain", "airline",
       "--agent-llm", f"openai/{safe}",
       "--agent-llm-args", json.dumps({"api_key": "none",
           "api_base": f"http://127.0.0.1:{PORT}/v1", "temperature": 0.0}),
       "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
       "--user-llm-args", json.dumps({"api_key": "none",
           "api_base": f"http://localhost:{USER_PORT}/v1"}),
       "--num-tasks", "15", "--num-trials", "1",
       "--max-concurrency", "2", "--max-steps", "30",
       "--max-errors", "5", "--timeout", "600",
       "--seed", "42", "--save-to", save_dir]
env = dict(os.environ)
env["OPENAI_API_KEY"] = "none"
env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")
print("Running tau2 rerun (thinking off, 15 airline tasks)...")
start = time.time()
try:
    with open(logpath, "w") as lf:
        result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=86400, env=env, cwd=TAU2_DIR)
    elapsed = time.time() - start
except subprocess.TimeoutExpired:
    print("timeout")
    raise SystemExit(1)

results_file = os.path.join(TAU2_DIR, "data", "simulations", save_dir, "results.json")
reward = None
terms = {}
if os.path.exists(results_file):
    with open(results_file) as rf:
        results = json.load(rf)
    sims = results.get("simulations", [])
    rewards = []
    for s in sims:
        ri = s.get("reward_info", {}) or {}
        rewards.append(ri.get("reward") or 0.0)
        terms[s.get("termination_reason")] = terms.get(s.get("termination_reason"), 0) + 1
        # tool-call census per sim
    tc_sims = sum(1 for s in sims if any(m.get("role") == "assistant" and m.get("tool_calls") for m in (s.get("messages") or [])))
    reward = round(sum(rewards) / len(rewards), 4) if rewards else None
    print(f"sims: {len(sims)}, reward(all-15): {reward}, terms: {terms}, sims-with-tool-calls: {tc_sims}")
content = open(logpath).read()
n_empty = content.count("must have either content or tool_calls")
print(f"wall: {elapsed/60:.0f} min, empty-msg retries: {n_empty}, exit: {result.returncode}")
