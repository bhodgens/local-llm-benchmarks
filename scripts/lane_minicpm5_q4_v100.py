#!/usr/bin/env python3
"""MiniCPM5-15B-A2.5B Q4_K_M on socrates V100 (upstream llama.cpp master build).
Full-residency lane (9.1GB weights + q8_0 KV fits 32GB easily; 128K ctx OK).
Run when V100 is free: lane_minicpm5_q4_v100.py [speed|lcb|tau2|all]
Prod snapshot rule: stop qwen3-tts only if VRAM pressure; restore in finally."""
import subprocess, json, os, sys, time, urllib.request as ur

MODEL = "/home/files/llms/minicpm5-15b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
DSPARK = "/home/files/llms/minicpm5-15b/MiniCPM5-15B-A2.5B-DSpark.gguf"
BIN = "/var/tmp/llms/llama-qwen4-master/build-v100/bin/llama-server"
PORT = 18096
SIM_PORT = 18095
LANE_NAME = os.environ.get("LANE_NAME", "minicpm5-15b-q4km-v100")
DISPLAY = os.environ.get("LANE_DISPLAY", "MiniCPM5-15B-A2.5B Q4_K_M (V100)")
LOGS = "/tmp/coding-bench/logs"
LCB_DIR = "/home/caimlas/git/LiveCodeBench"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
BASE = f"http://127.0.0.1:{PORT}/v1"

srv = None
def launch(dspark=False, ctx=131072, no_think=False):
    global srv
    cmd = [BIN, "--model", MODEL, "--device", "CUDA0", "--gpu-layers", "99",
           "--flash-attn", "on", "--ctx-size", str(ctx),
           "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
           "--batch-size", "2048", "--ubatch-size", "512",
           "--threads", "10", "--threads-batch", "10",
           "--parallel", "2", "--temp", "0.0",
           "--host", "0.0.0.0", "--port", str(PORT)]
    if no_think:
        # 2026-12-10 fix: original run had 25/75 LCB empties + tau2 0.0
        # (14/15 empty_response). Cause: thinking never suppressed -> model
        # burned the 4096-token budget mid-<think> and returned content="".
        # oai_runner allowlist has 'minicpm' but only fires with
        # LCB_DISABLE_THINKING=1; tau2 leg needs the server-level default.
        cmd += ["--chat-template-kwargs", json.dumps({"enable_thinking": False})]
    if dspark:
        cmd += ["--spec-type", "draft-dspark", "--spec-draft-model", DSPARK]
    log = open(f"{LOGS}/{LANE_NAME}_server{'_dspark' if dspark else ''}.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    for _ in range(240):
        try:
            if json.load(ur.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3))["status"] == "ok":
                return
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("server did not come up")

def stop():
    global srv
    if srv:
        srv.terminate(); srv.wait(timeout=30); srv = None

def speed():
    launch()
    out = []
    for rep in range(2):
        body = json.dumps({"model": "x", "temperature": 0.0, "max_tokens": 512,
                           "messages": [{"role": "user", "content": "Write a haiku about GPUs. Be concise."}]}).encode()
        req = ur.Request(BASE + "/chat/completions", body, {"Content-Type": "application/json"})
        t0 = time.time()
        d = json.load(ur.urlopen(req, timeout=600))
        el = time.time() - t0
        out.append(f"plain run{rep}: {d['usage']['completion_tokens']} tok / {el:.1f}s = {d['usage']['completion_tokens']/el:.1f} t/s")
    stop()
    if os.path.exists(DSPARK):
        launch(dspark=True)
        for rep in range(2):
            body = json.dumps({"model": "x", "temperature": 0.0, "max_tokens": 512,
                               "messages": [{"role": "user", "content": "Write a haiku about GPUs. Be concise."}]}).encode()
            req = ur.Request(BASE + "/chat/completions", body, {"Content-Type": "application/json"})
            t0 = time.time()
            d = json.load(ur.urlopen(req, timeout=600))
            el = time.time() - t0
            out.append(f"dspark run{rep}: {d['usage']['completion_tokens']} tok / {el:.1f}s = {d['usage']['completion_tokens']/el:.1f} t/s")
        stop()
    print("SPEED " + " | ".join(out), flush=True)

def lcb():
    launch()
    try:
        outdir = os.path.join(LCB_DIR, "output", DISPLAY)
        if os.path.exists(outdir):
            import shutil; shutil.rmtree(outdir)
        env = dict(os.environ)
        # 'minicpm' is in oai_runner.py's allowlist, but the enable_thinking:false
        # kwarg only fires when LCB_DISABLE_THINKING=1 — the original Dec-8 run
        # omitted it -> 25/75 empty outputs (score 0.64 is a floor).
        env.update({"OPENAI_KEY": "none", "OPENAI_BASE_URL": BASE, "HF_ALLOW_CODE_EVAL": "1",
                    "LCB_DISABLE_THINKING": "1"})
        cmd = ["/home/caimlas/bench-venv/bin/python", "-m", "lcb_runner.runner.main",
               "--model", f"local/{LANE_NAME}", "--scenario", "codegeneration",
               "--release_version", "release_latest", "--n", "1", "--temperature", "0.0",
               "--max_tokens", "4096", "--num_problems", "75", "--openai_timeout", "900", "--evaluate"]
        lf = open(f"{LOGS}/{LANE_NAME}_lcb.log", "w")
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=env)
        lf.close()
        print("LCB exit:", r.returncode, flush=True)
        p = os.path.join(outdir, "Scenario.codegeneration_1_0.0_eval.json")
        if os.path.exists(p):
            d = json.load(open(p))
            rates = [float(x["pass@1"]) for x in d if isinstance(x, dict) and isinstance(x.get("pass@1"), (int, float))]
            if rates:
                print(f"LCB pass@1: {sum(rates)/len(rates):.4f} ({int(sum(rates))}/{len(rates)})", flush=True)
    finally:
        stop()

def tau2():
    launch(ctx=32768, no_think=True)
    try:
        safe = DISPLAY.replace(" ", "-").replace("(", "").replace(")", "")
        save_dir = f"tau2_v100_{safe}"
        sim = ur.urlopen(f"http://127.0.0.1:{SIM_PORT}/health", timeout=3)
        assert json.load(sim)["status"] == "ok", "user-sim not up on 18095"
        cmd = ["uv", "run", "tau2", "run", "--domain", "airline",
               "--agent-llm", f"openai/{safe}",
               "--agent-llm-args", json.dumps({"api_key": "none", "api_base": BASE, "temperature": 0.0}),
               "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
               "--user-llm-args", json.dumps({"api_key": "none", "api_base": f"http://localhost:{SIM_PORT}/v1"}),
               "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
               "--max-steps", "30", "--max-errors", "5", "--timeout", "600", "--seed", "42",
               "--save-to", save_dir]
        env2 = dict(os.environ); env2["OPENAI_API_KEY"] = "none"
        env2["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env2.get("PATH", "")
        lf = open(f"{LOGS}/{LANE_NAME}_tau2.log", "w")
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=86400, cwd=TAU2_DIR, env=env2)
        lf.close()
        rf = os.path.join(TAU2_DIR, "data", "simulations", save_dir, "results.json")
        rewards, terms = [], {}
        if os.path.exists(rf):
            for s in json.load(open(rf)).get("simulations", []):
                rev = (s.get("reward_info") or {}).get("reward")
                if rev is not None: rewards.append(float(rev))
                at = (s.get("termination_reason") or "unknown").lower()
                terms[at] = terms.get(at, 0) + 1
        mean = sum(rewards)/15 if rewards else None
        print(f"tau2: {mean} over 15, terms={terms}, exit={r.returncode}", flush=True)
        json.dump({"reward": mean, "tasks": len(rewards), "terms": terms},
                  open(f"/tmp/coding-bench/{LANE_NAME}_tau2.json", "w"))
    finally:
        stop()

if __name__ == "__main__":
    os.makedirs(LOGS, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("speed", "all"): speed()
    if what in ("lcb", "all"): lcb()
    if what in ("tau2", "all"): tau2()
