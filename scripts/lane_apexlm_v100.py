#!/usr/bin/env python3
"""ApexLM (gemini-4-neon-5b) LCB bench via :18093 transformers server."""
import os, subprocess, shutil, json, sys, time, urllib.request

LCB_DIR = "/home/caimlas/git/LiveCodeBench"
LOGS = "/tmp/coding-bench/logs"
MODEL = "local/gemini4-neon-5b-apexlm"
BASE = "http://127.0.0.1:18093/v1"

def wait_health():
    for _ in range(60):
        try:
            if json.load(urllib.request.urlopen(BASE + "/../health", timeout=5)).get("status"): return True
        except Exception:
            pass
        # health at root
        try:
            urllib.request.urlopen("http://127.0.0.1:18093/health", timeout=5).read(); return True
        except Exception: pass
        time.sleep(15)
    return False

def run_lcb():
    outdir = os.path.join(LCB_DIR, "output", "local_gemini4-neon-5b-apexlm")
    if os.path.exists(outdir): shutil.rmtree(outdir)
    env = dict(os.environ)
    env["OPENAI_KEY"] = "none"
    env["OPENAI_BASE_URL"] = BASE
    env["HF_ALLOW_CODE_EVAL"] = "1"
    cmd = ["/home/caimlas/bench-venv/bin/python", "-m", "lcb_runner.runner.main",
           "--model", MODEL, "--scenario", "codegeneration",
           "--release_version", "release_latest", "--n", "1",
           "--temperature", "0.0", "--max_tokens", "2048",
           "--num_problems", "75", "--openai_timeout", "900", "--evaluate"]
    log = open(os.path.join(LOGS, "apexlm_lcb.log"), "w")
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=env)
    log.close()
    print("LCB exit:", r.returncode, flush=True)
    # parse
    for root, _, files in os.walk(os.path.join(LCB_DIR, "output")):
        for f in files:
            if "gemini4" in root and f.endswith(".json"):
                p = os.path.join(root, f)
                try:
                    d = json.load(open(p))
                    if isinstance(d, list) and d and isinstance(d[0], dict) and "pass@1" in d[0]:
                        print("RESULT file:", p, "pass@1:", d[0]["pass@1"], flush=True)
                except Exception: pass

if __name__ == "__main__":
    if not wait_health():
        sys.exit("server never healthy")
    run_lcb()
