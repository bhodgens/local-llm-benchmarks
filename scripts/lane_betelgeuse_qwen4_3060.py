#!/usr/bin/env python3
"""Betelgeuse v0.10.0 lane: Qwen4-35B-A3B UD-IQ4_XS on the RTX 3060 (socrates:1).

Dispatched via jobd (device lease socrates:1; this script assumes it holds the card).
Engine: ~/.local/opt/betelgeuse/bin/bel-server (OpenAI-compatible).
Model: /home/files/llms/qwen4-35b/UD-IQ4_XS/ (20.5 GB + 11.5 GB shards, ALREADY on disk).
Draft: Betelgeuse-AI/sagittarius-a DFlash2 MXFP4 (212 MB) — per vendor card this is
the paired drafter; the tweet's 195 t/s claim is batched-DFlash2 coding decode.

Legs (house rules): speed probe (legacy plain + DFlash2 arms) -> LCB 75
(thinking-off via LCB_DISABLE_THINKING allowlist; 'qwen4' token already whitelisted)
-> tau2 airline/15/seed42/conc2 (agent on 3060, LFM user sim on V100:18095).
Vendor configs transcribed from docs/models.md (validated RTX 3060 12GB):
  legacy:  -c 4096-ish profile, expert cache 4096 MiB, phase ubatch 4096
  basin512: -c 524288 -ctk nvfp4 -ctv nvfp4 --kv-host-mib 3072 --kv-hot-mib 64, cache 2560 MiB
Bench ctx: use 131072 BasinKV profile for agent legs (tau2 loops need >=32K).
NOTE (vendor caveat, recorded per intake): spec decode not bitwise-identical to
greedy in batched-verifier mode -> speed rows are speed arms, quality legs run
DFlash2 ON (their recommended serve config) but note it in the row.
"""
import subprocess, json, os, sys, time, shutil, urllib.request as ur

HOME = os.path.expanduser("~")
BEL_BIN = f"{HOME}/.local/opt/betelgeuse/bin"
MODEL = "/home/files/llms/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = "/home/files/llms/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = "/home/files/llms/betelgeuse/sagittarius-a.gguf"
PORT = 18096
SIM_PORT = 18095
LANE = "betelgeuse-qwen4-iq4xs-3060"
DISPLAY = "Qwen4-35B-A3B UD-IQ4_XS (Betelgeuse, 3060)"
LOGS = "/tmp/coding-bench/logs"
LCB_DIR = f"{HOME}/git/LiveCodeBench"
TAU2_DIR = f"{HOME}/git/tau2-bench"
BASE = f"http://127.0.0.1:{PORT}/v1"
BENCH_PY = f"{HOME}/bench-venv/bin/python"

srv = None

def launch(mode="fast", draft=True):
    """fast = vendor 'best measured legacy profile' (betelgeuse.py cmd_serve_gguf),
    SMOKE-VERIFIED live 2026-12-12: 3060, 10560 MiB, coherent + reasoning_content.
    basin = host-backed NVFP4 BasinKV 131K — NOT WORKING with the v0.10.0 prebuilt
    ('BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support' even though
    build-info claims sm_86; flagged upstream, do not use)."""
    global srv
    cmd = [f"{BEL_BIN}/bel-server", "-m", MODEL, "--ple", PLE,
           "-b", "512", "-ub", "512",
           "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0",
           "--prefill-min-tokens", "4096", "--prefill-ubatch", "2048",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0",
           "--no-warmup", "--fit", "off", "-t", "6",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "99", "-np", "1",
           "--temp", "0.0", "--host", "127.0.0.1", "--port", str(PORT), "--alias", LANE]
    if mode == "fast":
        cmd += ["-c", "16384"]
    elif mode == "draft8k":
        cmd += ["-c", "8192"]
    else:  # basin: kept for a future engine build; currently fails (see docstring)
        cmd += ["-c", "131072", "-ctk", "nvfp4", "-ctv", "nvfp4",
                "--kv-host-mib", "3072", "--kv-hot-mib", "64",
                "--prefill-min-tokens", "32768", "-kvu"]
    if draft and os.path.exists(DRAFT):
        cmd += ["--spec-type", "draft-dflash2", "--spec-draft-model", DRAFT,
                "--spec-draft-n-max", "7"]
    log = open(f"{LOGS}/{LANE}_server_{mode}{'_d' if draft else ''}.log", "w")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1",
               LD_LIBRARY_PATH=f"{BEL_BIN}:" + os.environ.get("LD_LIBRARY_PATH", ""),
               PATH=f"{BEL_BIN}:" + os.environ.get("PATH", ""))
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(300):
        try:
            st = json.load(ur.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3))
            if st.get("status") == "ok":
                return
        except Exception:
            pass
        if srv.poll() is not None:
            raise SystemExit(f"bel-server died; see {log.name}")
        time.sleep(2)
    raise SystemExit("bel-server did not come up")

def stop():
    global srv
    if srv:
        srv.terminate()
        try: srv.wait(timeout=30)
        except Exception: srv.kill()
        srv = None

def speed():
    rows = []
    for mode, draft in (("fast", False), ("fast", True)):
        launch(mode, draft)
        try:
            body = json.dumps({"model": LANE, "temperature": 0.0, "max_tokens": 512,
                               "messages": [{"role": "user",
                                             "content": "Write a haiku about GPUs. Be concise."}]}).encode()
            req = ur.Request(BASE + "/chat/completions", body, {"Content-Type": "application/json"})
            t0 = time.time()
            d = json.load(ur.urlopen(req, timeout=300))
            el = time.time() - t0
            tps = d["usage"]["completion_tokens"] / el
            rows.append(f"{mode} draft={int(draft)}: {tps:.1f} t/s")
            print("SPEED", rows[-1], flush=True)
        finally:
            stop()
    return rows

def lcb():
    launch("fast", draft=True)
    try:
        outdir = os.path.join(LCB_DIR, "output", DISPLAY)
        if os.path.exists(outdir):
            shutil.rmtree(outdir)
        env = dict(os.environ, OPENAI_KEY="none", OPENAI_BASE_URL=BASE,
                   HF_ALLOW_CODE_EVAL="1", LCB_DISABLE_THINKING="1")
        cmd = [BENCH_PY, "-m", "lcb_runner.runner.main",
               "--model", f"local/{LANE}", "--scenario", "codegeneration",
               "--release_version", "release_latest", "--n", "1",
               "--temperature", "0.0", "--max_tokens", "4096",
               "--num_problems", "75", "--openai_timeout", "900", "--evaluate"]
        lf = open(f"{LOGS}/{LANE}_lcb.log", "w")
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=env)
        lf.close()
        print("LCB exit:", r.returncode, flush=True)
    finally:
        stop()

def tau2():
    launch("fast", draft=True)
    try:
        sim = ur.urlopen(f"http://127.0.0.1:{SIM_PORT}/health", timeout=3)
        assert json.load(sim)["status"] == "ok", "user sim not up on 18095 (V100)"
        safe = DISPLAY.replace(" ", "-").replace("(", "").replace(")", "").replace(",", "")
        cmd = ["uv", "run", "tau2", "run", "--domain", "airline",
               "--agent-llm", f"openai/{safe}",
               "--agent-llm-args", json.dumps({"api_key": "none", "api_base": BASE, "temperature": 0.0}),
               "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
               "--user-llm-args", json.dumps({"api_key": "none",
                                              "api_base": f"http://127.0.0.1:{SIM_PORT}/v1"}),
               "--num-trials", "1", "--seed", "42", "--max-concurrency", "2",
               "--save-to", f"tau2_3060_{safe}"]
        env2 = dict(os.environ, PATH=f"{HOME}/.local/bin:" + os.environ.get("PATH", ""))
        lf = open(f"{LOGS}/{LANE}_tau2.log", "w")
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           timeout=14400, cwd=TAU2_DIR, env=env2)
        lf.close()
        print("tau2 exit:", r.returncode, flush=True)
    finally:
        stop()

if __name__ == "__main__":
    os.makedirs(LOGS, exist_ok=True)
    leg = sys.argv[1] if len(sys.argv) > 1 else "all"
    {"speed": speed, "lcb": lcb, "tau2": tau2,
     "all": lambda: (speed(), lcb(), tau2())}[leg]()
