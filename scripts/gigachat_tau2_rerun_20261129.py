#!/usr/bin/env python3
"""Clean tau2 rerun for GigaChat4-37B-A4B (Nov 29) — removes CPU-sim confound.
Single variable vs confounded intake lane: user-sim GPU placement (V100 fallback;
3060 has only ~3.3GB free beside TTS, LFM2.5 weights are 5.15GB).
Agent serving config replicated EXACTLY from gfs_lane_v100.py (MTP-3, -c 65536).
Sidecar: /tmp/gigachat_rerun/{lane.log,results.json,server_gigachat.log,sim.log,sim3060_attempt.log,tau2.log}
"""
import json, os, subprocess, sys, time, urllib.request

SIDE = "/tmp/gigachat_rerun"; os.makedirs(SIDE, exist_ok=True)
RF = open(f"{SIDE}/lane.log", "a", buffering=1)
def log(m): RF.write(f"[{time.strftime('%H:%M:%S')}] {m}\n"); print(m, flush=True)

BIN_G = "/home/caimlas/git/llama.cpp-pr32767/build-gigachat4/bin"
BIN_SIM = "/var/tmp/llms/ling32/llama-src/build-v100/bin"
SIM_FILE = "/home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf"
AGENT_FILE = "/home/files/llms/gigachat4-37b/GigaChat4-37B-A4B-Q4_K_M.gguf"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
UV = "/home/caimlas/.local/bin/uv"
AGENT_PORT, SIM_PORT = 18097, 18099
AGENT_ALIAS = "local/gigachat4-37b-q4km-v100"
SIM_NAME = "LFM2.5-8B-A1B-Clean-RealWorld-v2"
SAVE_DIR = os.path.join(TAU2_DIR, "data", "simulations", f"gigachat_rerun_{int(time.time())}")
AG_ARGS = ["-ngl","99","-c","65536","-fa","on","--jinja","--reasoning-format","deepseek",
           "-ctk","q8_0","-ctv","q8_0","-np","1","--no-webui","-sm","layer",
           "--spec-type","draft-mtp","--spec-draft-n-max","3","--metrics"]

def sh(cmd): return subprocess.run(cmd, shell=True, capture_output=True, text=True)
def free_gib(i):
    out = sh(f"nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i {i}").stdout.strip()
    return int(out)/1024.0 if out.isdigit() else -1

def health(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); return True
    except Exception: return False

def wait_health(port, tries, sleep=4, proc=None):
    for _ in range(tries):
        if proc is not None and hasattr(proc, "poll") and proc.poll() is not None: return False
        if health(port): return True
        time.sleep(sleep)
    return False

def stop(p):
    if p is None or not hasattr(p, "poll"): return
    if p.poll() is None:
        p.terminate(); time.sleep(8)
        if p.poll() is None: p.kill(); time.sleep(4)

def chat(port, model, msgs, max_tokens=64, timeout=180):
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return (m.get("content") or "").strip() or (m.get("reasoning_content") or "").strip()

def completion(port, prompt, n_predict=16, timeout=120):
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def sim_cmd(dev, ngl, ctx):
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = str(dev)
    return ([f"{BIN_SIM}/llama-server", "-m", SIM_FILE, "--host", "127.0.0.1",
             "--port", str(SIM_PORT), "-fa", "on", "-ngl", str(ngl), "-c", str(ctx),
             "-ctk", "q8_0", "-ctv", "q8_0", "-np", "2", "--no-webui", "-n", "4096"], env)

def start_sim_on(dev, ngl, ctx, logfile, label):
    cmd, env = sim_cmd(dev, ngl, ctx)
    lf = open(logfile, "w", buffering=1); lf.write(f"# {label}: " + " ".join(cmd) + "\n")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    if wait_health(SIM_PORT, 90, 4, p):
        log(f"sim UP ({label}, dev={dev}, ngl={ngl}, ctx={ctx})")
        return p, lf
    log(f"sim FAILED ({label}, dev={dev}, ngl={ngl}) -> {tail(logfile)}")
    stop(p); return None, None

def tail(path, n=300):
    try: return open(path).read()[-n:]
    except Exception: return "?"

def prod_running():
    return sh("systemctl is-active bonsai25-ptq1-v100").stdout.strip() == "active"

def main():
    res = {"started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
           "save_dir": SAVE_DIR, "deviations": []}

    # 0) Evidence attempt: sim on 3060 full-GPU (would-be canonical placement)
    log(f"3060 free before sim attempt: {free_gib(1):.2f} GiB (weights need ~5.15 GiB)")
    p3060, _ = start_sim_on(1, 99, 8192, f"{SIDE}/sim3060_attempt.log", "3060 GPU attempt")
    if p3060:
        res["sim_placement"] = "3060 GPU"
        sim = p3060
    else:
        log("3060 cannot host sim beside TTS -> V100 fallback inside prod window (documented deviation)")
        res["sim_placement"] = "V100 GPU (fallback; 3060 lacks VRAM beside TTS)"
        res["deviations"].append("user-sim on V100 instead of 3060: 3060 free ~3.3GiB < 5.15GiB LFM weights; load attempt OOMed (sim3060_attempt.log)")

    prod_was = prod_running()
    res["prod_active_at_start"] = prod_was
    sim = None
    agent = None
    try:
        assert prod_was, "bonsai prod not active at start — snapshot/restore would be wrong"
        log("stopping prod bonsai25-ptq1-v100 (system unit)")
        sh("sudo -n systemctl stop bonsai25-ptq1-v100"); time.sleep(6)
        log(f"prod now: {sh('systemctl is-active bonsai25-ptq1-v100').stdout.strip()}; V100 free {free_gib(0):.2f} GiB")

        # 1) sim on V100 if fallback
        if p3060 is None:
            sim, _ = start_sim_on(0, 99, 16384, f"{SIDE}/sim.log", "V100 GPU")
            if sim is None:
                sim, _ = start_sim_on(0, 32, 8192, f"{SIDE}/sim_partial.log", "V100 partial")
            if sim is None:
                res["fatal"] = "sim could not start on V100 either"; return

        # 2) agent server (exact intake config)
        cmd = [f"{BIN_G}/llama-server", "-m", AGENT_FILE, "--host", "127.0.0.1",
               "--port", str(AGENT_PORT)] + AG_ARGS
        lf = open(f"{SIDE}/server_gigachat.log", "w", buffering=1); lf.write("# " + " ".join(cmd) + "\n")
        agent = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if not wait_health(AGENT_PORT, 240, 5, agent):
            res["fatal"] = "agent server failed: " + tail(f"{SIDE}/server_gigachat.log", 800); return
        log("agent server healthy on 18097")

        # sanity: 17*23=391 (content channel first, reasoning fallback per intake note 5)
        try:
            d = completion(AGENT_PORT, "What is 17*23? Answer with just the number.", 24)
            txt = (d.get("content") or "") + " " + (d.get("reasoning_content") or "")
            res["sanity"] = txt.strip()[:80]
            log(f"agent sanity: {txt.strip()[:80]!r}")
        except Exception as e:
            res["sanity"] = f"ERR {e}"; log(f"agent sanity ERR: {e}")
        res["v100_free_after_load"] = round(free_gib(0), 2)

        # sim sanity chat
        try:
            sc = chat(SIM_PORT, SIM_NAME, [{"role": "user", "content": "Say OK."}], 16)
            res["sim_sanity"] = sc[:80]; log(f"sim sanity: {sc[:80]!r}")
        except Exception as e:
            res["sim_sanity"] = f"ERR {e}"; log(f"sim sanity ERR: {e}")

        # 3) tau2 canonical leg (verbatim CLI shape from gfs_lane)
        env = dict(os.environ); env["OPENAI_API_KEY"] = "none"
        env["PATH"] = f"/home/caimlas/.local/bin:{env['PATH']}"
        tcmd = [UV, "run", "tau2", "run", "--domain", "airline",
                "--agent-llm", f"openai/{AGENT_ALIAS}",
                "--agent-llm-args", json.dumps({"api_key": "none", "api_base": f"http://127.0.0.1:{AGENT_PORT}/v1", "temperature": 0.0}),
                "--user-llm", f"openai/{SIM_NAME}",
                "--user-llm-args", json.dumps({"api_key": "none", "api_base": f"http://localhost:{SIM_PORT}/v1"}),
                "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
                "--max-steps", "30", "--max-errors", "5", "--timeout", "300",
                "--seed", "42", "--save-to", SAVE_DIR]
        log("tau2 starting: " + " ".join(tcmd))
        t0 = time.time()
        r = subprocess.run(tcmd, cwd=TAU2_DIR, env=env, timeout=5400,
                           stdout=open(f"{SIDE}/tau2.log", "w"), stderr=subprocess.STDOUT)
        res["tau2_rc"] = r.returncode; res["tau2_wall_s"] = round(time.time() - t0)
        log(f"tau2 done rc={r.returncode} wall={res['tau2_wall_s']}s")
        rj = os.path.join(SAVE_DIR, "results.json")
        if os.path.exists(rj):
            data = json.load(open(rj)); sl = data.get("simulations", [])
            vals = [(s.get("reward_info") or {}).get("reward") for s in sl]
            res["reward"] = round(sum(v for v in vals if v is not None) / 15.0, 4)
            res["passes"] = sum(1 for v in vals if v and v > 0.999)
            res["sims"] = len(sl)
            res["per_task"] = [[s.get("task_id"), (s.get("reward_info") or {}).get("reward"),
                                s.get("termination_reason")] for s in sl]
            from collections import Counter
            res["termination_breakdown"] = dict(Counter(s.get("termination_reason") for s in sl))
            res["empty_retry_markers"] = sum(
                1 for line in open(f"{SIDE}/tau2.log", errors="replace")
                if "must have either content or tool_calls" in line)
            log(f"RESULT reward={res['reward']} passes={res['passes']}/{len(sl)} term={res['termination_breakdown']}")
        else:
            res["fatal"] = "tau2 results.json missing"; log(res["fatal"])
    finally:
        # 4) teardown: kill agent + sim, restore prod (snapshot = bonsai25-ptq1-v100)
        try: stop(agent)
        except Exception: pass
        stop(sim)
        if p3060: stop(p3060)
        time.sleep(5)
        if prod_was:
            log("restarting prod bonsai25-ptq1-v100")
            sh("sudo -n systemctl start bonsai25-ptq1-v100")
            ok = False; comp = None
            for _ in range(60):
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8082/health", timeout=3) as h:
                        if json.load(h).get("status") == "ok": ok = True; break
                except Exception: pass
                time.sleep(5)
            if ok:
                try:
                    d = completion(8082, "The capital of France is", 8, 60)
                    comp = (d.get("content") or "").strip()[:40]
                except Exception as e: comp = f"ERR {e}"
            res["prod_restored"] = {"health_ok": ok, "completion_8tok": comp}
            log(f"prod restored health={ok} completion={comp!r}")
        else:
            res["prod_restored"] = {"skipped": "no prod unit active at lane start"}
        json.dump(res, open(f"{SIDE}/results.json", "w"), indent=2)
        log("sidecar written: " + f"{SIDE}/results.json")

if __name__ == "__main__":
    main()
