#!/usr/bin/env python3
"""
Qwen4-35B-A3B UD-Q4_K_M benchmark lane on the V100 (2026-12-04).
Engine: upstream llama.cpp master 8b8de44c2, build-v100 (sm_70+sm_86).
Model:  unsloth UD-Q4_K_M 2-shard GGUF (35.2 GB) -> n-cpu-moe partial residency.
Lifecycle: record resident units -> user sim on 3060 -> model on V100 ->
speed probe -> LCB 75 -> tau2 airline/15 -> teardown -> restore recorded units.
"""
import subprocess, json, time, os, urllib.request, shutil, re
from datetime import datetime, timezone

BINARY = "/var/tmp/llms/llama-qwen4-master/build-v100/bin/llama-server"
MODEL_PATH = "/home/files/llms/qwen4-35b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
USER_SIM_PATH = "/home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf"
PORT = 18096          # benchmark model on V100
USER_PORT = 18095     # LFM user sim on 3060
SCRATCH = "/tmp/coding-bench"
LOGS = os.path.join(SCRATCH, "logs")
PROGRESS_FILE = os.path.join(SCRATCH, "progress.json")
BENCH_PY = "/home/caimlas/bench-venv/bin/python"
LCB_DIR = "/home/caimlas/git/LiveCodeBench"
TAU2_DIR = "/home/caimlas/git/tau2-bench"

MODEL_NAME = "Qwen4-35B-A3B UD-Q4_K_M (V100)"
MODEL_FILE = "Qwen4-35B-A3B-UD-Q4_K_M.gguf"
LCB_MODEL = "local/qwen4-35b-a3b-ud-q4km"
CATEGORY = "35B-A3B"

MODEL_ARGS = [
    "--gpu-layers", "99", "--fit", "on", "--n-cpu-moe", "12",
    "--ctx-size", "65536",
    "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
    "--batch-size", "2048", "--ubatch-size", "512",
    "--threads", "10", "--threads-batch", "10",
    "--reasoning", "off",
    "--parallel", "2", "--temp", "0.0",
]

os.makedirs(LOGS, exist_ok=True)

def sh(cmd, timeout=20):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

def resident_units():
    """Return the systemd units (user or system) that currently hold GPU memory."""
    units = set()
    out = sh(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).stdout
    pids = [p.strip() for p in out.split() if p.strip()]
    for pid in pids:
        cg = f"/proc/{pid}/cgroup"
        try:
            with open(cg) as f:
                c = f.read().strip()
            m = re.search(r"/system\.slice/([\w\-.@]+\.service)", c)
            if m:
                units.add(("system", m.group(1)))
                continue
            m = re.search(r"/user\.slice", c)
            if m:
                # user-scope unit or scope; try to find a .service in the unit line
                m2 = re.search(r"(app[\w\-.@]*\.service|[\w\-.]+\.service)", c)
                if m2 and "session" not in m2.group(1):
                    units.add(("user", m2.group(1)))
                else:
                    units.add(("session", c.split("/")[-1]))
        except Exception:
            pass
    return units, pids

def restore_units(units):
    for scope, name in units:
        if scope == "system":
            sh(["sudo", "systemctl", "start", name])
            print(f"  restored system unit {name}")
        elif scope == "user":
            sh(["systemctl", "--user", "start", name])
            print(f"  restored user unit {name}")
        # bare session scopes: cannot be restarted; report only
        elif scope == "session":
            print(f"  NOTE: V100 was also held by non-unit {name}; cannot auto-restore")

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"start_time": datetime.now(timezone.utc).isoformat(), "models": []}

def save_progress(p):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(p, f, indent=2)

def wait_health(port, timeout, label):
    for i in range(timeout // 3):
        time.sleep(3)
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
            if json.loads(r.read()).get("status") == "ok":
                print(f"  {label} ready after ~{i*3}s")
                return True
        except Exception:
            pass
    return False

def start_user_sim():
    print("Starting LFM2.5 user sim on 3060 (:18095)...")
    cmd = [BINARY, "--model", USER_SIM_PATH, "--device", "CUDA0",
           "--gpu-layers", "99", "--flash-attn", "on",
           "--ctx-size", "32768", "--batch-size", "2048", "--ubatch-size", "512",
           "--threads", "4", "--threads-batch", "4",
           "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
           "--host", "0.0.0.0", "--port", str(USER_PORT),
           "--parallel", "4", "--temp", "0.0", "-n", "2048"]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "1"
    logf = open(os.path.join(LOGS, "qwen4_user_sim.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, text=True)
    if not wait_health(USER_PORT, 150, "User sim"):
        proc.kill()
        return None, None
    return proc, logf

def start_model():
    print(f"Starting Qwen4-35B-A3B on V100 (:18096), n-cpu-moe 12 + fit...")
    cmd = [BINARY, "--model", MODEL_PATH, "--device", "CUDA0",
           "--flash-attn", "on", "--host", "0.0.0.0", "--port", str(PORT)]
    cmd.extend(MODEL_ARGS)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    logf = open(os.path.join(LOGS, "qwen4_v100_server.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, text=True)
    if not wait_health(PORT, 900, "Model"):
        logf.close()
        proc.kill()
        return None, None
    return proc, logf

def probe_tps():
    import http.client
    print("  Probing decode tok/s (best of 2)...")
    best = 0.0
    try:
        for run in range(2):
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
            payload = json.dumps({"messages": [{"role": "user", "content": "Write a detailed essay about computing history."}],
                                  "max_tokens": 256, "temperature": 0.0, "stream": False})
            start = time.time()
            conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
            data = json.loads(conn.getresponse().read())
            elapsed = time.time() - start
            tokens = data.get("usage", {}).get("completion_tokens", 0)
            tps = tokens / elapsed if elapsed > 0 else 0
            print(f"    run {run+1}: {tokens} tok in {elapsed:.1f}s = {tps:.1f} t/s")
            best = max(best or 0.0, tps)
        return round(best, 1)
    except Exception as e:
        print(f"  TPS probe failed: {e}")
        return None

def run_lcb():
    logpath = os.path.join(LOGS, "qwen4_v100_lcb.log")
    output_dir = os.path.join(LCB_DIR, "output", LCB_MODEL.replace("/", "_"))
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    cmd = [BENCH_PY, "-m", "lcb_runner.runner.main",
           "--model", LCB_MODEL, "--scenario", "codegeneration",
           "--release_version", "release_latest", "--n", "1",
           "--temperature", "0.0", "--max_tokens", "4096",
           "--num_problems", "75",
           "--openai_timeout", "900", "--evaluate"]
    env = dict(os.environ)
    env["OPENAI_KEY"] = "none"
    env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"
    env["HF_ALLOW_CODE_EVAL"] = "1"
    env["LCB_DISABLE_THINKING"] = "1"
    print("  Running LCB (75 problems, thinking off)...")
    start = time.time()
    try:
        with open(logpath, "w") as lf:
            result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=50400, env=env, cwd=LCB_DIR)
        elapsed = time.time() - start
    except subprocess.TimeoutExpired:
        return {"pass_at_1": None, "wall_time_s": 50400, "error": "timeout"}
    pass1 = None
    for root, dirs, files in os.walk(output_dir):
        for f in files:
            if f.endswith("_eval.json"):
                with open(os.path.join(root, f)) as rf:
                    try:
                        data = json.load(rf)
                        if isinstance(data, list) and len(data) >= 1:
                            pass1 = data[0].get("pass@1")
                    except Exception:
                        pass
    print(f"  LCB pass@1: {pass1}  ({elapsed/60:.0f} min)")
    return {"pass_at_1": pass1, "wall_time_s": round(elapsed, 1), "exit_code": result.returncode}

def run_tau2():
    logpath = os.path.join(LOGS, "qwen4_v100_tau2.log")
    safe = "Qwen4-35B-A3B-UD-Q4_K_M_V100"
    save_dir = f"tau2_v100_{safe}"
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
           "--max-errors", "5", "--timeout", "300",
           "--seed", "42", "--save-to", save_dir]
    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "none"
    env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")
    print("  Running tau2-bench (airline, 15 tasks)...")
    start = time.time()
    try:
        with open(logpath, "w") as lf:
            result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=86400, env=env, cwd=TAU2_DIR)
        elapsed = time.time() - start
    except subprocess.TimeoutExpired:
        return {"reward": None, "wall_time_s": 86400, "error": "timeout"}
    reward, task_pass = None, None
    # authoritative score: all-15 mean of reward_info.reward from results.json (errors=0)
    results_file = os.path.join(TAU2_DIR, "data", "simulations", save_dir, "results.json")
    if os.path.exists(results_file):
        try:
            with open(results_file) as rf:
                results = json.load(rf)
            rewards = []
            for r in results if isinstance(results, list) else results.get("results", []):
                ri = r.get("reward_info", {}) if isinstance(r, dict) else {}
                rewards.append(ri.get("reward") or 0.0)
            if rewards:
                reward = round(sum(rewards) / len(rewards), 4)
        except Exception as e:
            print(f"  results.json parse failed: {e}")
    content = open(logpath).read()
    pm = re.search(r'Task Pass Rate\s+([\d.]+)', content)
    if pm: task_pass = float(pm.group(1))
    n_empty = content.count("must have either content or tool_calls")
    print(f"  tau2 reward: {reward}  ({elapsed/60:.0f} min, empty-msg retries: {n_empty})")
    return {"reward": reward, "task_pass_rate": task_pass,
            "empty_message_retries": n_empty,
            "wall_time_s": round(elapsed, 1), "exit_code": result.returncode}

def main():
    progress = load_progress()
    progress["models"] = [m for m in progress["models"] if m["name"] != MODEL_NAME]
    units, pids = resident_units()
    print(f"GPU residents at lane start: {pids}")
    print(f"Units to restore at end: {units}")
    # lane needs both cards clear: haru (3060) blocks the user sim, not just V100 residents
    sh(["sudo", "systemctl", "stop", "haru.service"])
    time.sleep(4)
    if "haru.service" not in {u[1] for u in units}:
        units.add(("system", "haru.service"))
    mr = {"name": MODEL_NAME, "file": MODEL_FILE, "category": CATEGORY,
          "gpu": "V100", "engine": "llama.cpp upstream 8b8de44c2 build-v100 (sm_70)",
          "quant": "unsloth UD-Q4_K_M (Dynamic v3.1), partial offload n-cpu-moe 12 + fit",
          "start_time": datetime.now(timezone.utc).isoformat()}
    progress["models"].append(mr)
    save_progress(progress)

    user_proc = user_logf = None
    proc = logf = None
    try:
        user_proc, user_logf = start_user_sim()
        if user_proc is None:
            print("FATAL: user sim failed")
            mr["error"] = "user_sim_failed"
            save_progress(progress)
            return
        proc, logf = start_model()
        if proc is None:
            print("FATAL: model server failed to load")
            mr["error"] = "server_failed"
            save_progress(progress)
            return
        # /props identity check: expected model path must appear
        try:
            props = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=5))
            mp = props.get("model_path", "")
            ok = "UD-Q4_K_M" in mp
            print(f"  /props identity: {mp} -> {'OK' if ok else 'MISMATCH'}")
            mr["server_identity_ok"] = ok
        except Exception as e:
            print(f"  /props check failed: {e}")
        tps = probe_tps()
        mr["decode_tps"] = tps
        save_progress(progress)
        lcb = run_lcb()
        mr["livecodebench"] = lcb
        save_progress(progress)
        tau2 = run_tau2()
        mr["tau2"] = tau2
        mr["status"] = "completed"
        mr["end_time"] = datetime.now(timezone.utc).isoformat()
        save_progress(progress)
    except Exception as e:
        import traceback
        traceback.print_exc()
        mr["error"] = str(e)
        save_progress(progress)
    finally:
        if proc:
            proc.terminate()
            try: proc.wait(timeout=15)
            except Exception: proc.kill()
        if logf: logf.close()
        if user_proc:
            user_proc.terminate()
            try: user_proc.wait(timeout=10)
            except Exception: user_proc.kill()
        if user_logf: user_logf.close()
        restore_units(units)
        time.sleep(5)

    print(f"\n{'='*70}\n  RESULTS: {MODEL_NAME}\n{'='*70}")
    print(f"  tok/s:      {mr.get('decode_tps', '?')}")
    print(f"  LCB pass@1: {mr.get('livecodebench', {}).get('pass_at_1', '?')}")
    print(f"  tau2 reward: {mr.get('tau2', {}).get('reward', '?')}")

if __name__ == "__main__":
    main()
