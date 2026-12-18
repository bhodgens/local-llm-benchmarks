#!/usr/bin/env python3
"""Generic house benchmark lane for llama.cpp-family engines (jobd-dispatched).

Usage: lane_generic.py <lane.json>
lane.json keys:
  name, display, alias       - ids
  bin, lib                   - engine binary + LD_LIBRARY_PATH dir
  model                      - primary GGUF
  ctx, dev                   - context size, llama --device (CUDA0/CUDA1)
  cva                        - visible devices env (e.g. "1" for 3060, "0" for V100)
  extra                      - extra server flags (list)
  speed_extra                - optional (list) extra flags for the speed arm
  sim_bin, sim_lib, sim_model, sim_dev, sim_cva - user-sim config (port 18095)
  port                       - agent port (default 18096)
Legs: speed -> LCB 75 (LCB_DISABLE_THINKING=1) -> tau2 airline/15/seed42/conc2.
"""
import subprocess, json, os, sys, time, shutil, urllib.request as ur

CFG = json.load(open(sys.argv[1]))
PORT = CFG.get("port", 18096)
SIM_PORT = CFG.get("sim_port", 18095)
LOGS = "/tmp/coding-bench/logs"
LCB_DIR = "/home/caimlas/git/LiveCodeBench"
TAU2_DIR = "/home/caimlas/git/tau2-bench"
BASE = f"http://127.0.0.1:{PORT}/v1"
BENCH_PY = "/home/caimlas/bench-venv/bin/python"
LANE = CFG["name"]; DISPLAY = CFG["display"]

def env_for(lib, cva):
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = lib + ":" + e.get("LD_LIBRARY_PATH", "")
    e["CUDA_VISIBLE_DEVICES"] = str(resolve_cva(cva))
    return e

def resolve_cva(v):
    """Reboots shuffle CUDA indices (2026-12-16 boot added a 3090 at 0: V100 0->1,
    3060 1->2). Accept a name substring ('Tesla', 'RTX 3060') and resolve live;
    integers pass through unchanged for old lanes.
    Lease guard: when jobd already exported CUDA_VISIBLE_DEVICES and it points at
    a DIFFERENT physical card than the name match, FAIL LOUD (349 class: silent
    override leased the V100 but pinned onto a busy 3060 -> load-time OOM on the
    co-tenant). Same-card-different-order is fine: use the jobd value."""
    s = str(v)
    if s.isdigit():
        return s
    want_idx = None
    try:
        import subprocess as _sp
        out = _sp.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                      capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            idx, _, name = line.partition(", ")
            if s.lower() in name.lower():
                want_idx = idx.strip()
                break
    except Exception:
        pass
    if want_idx is None:
        raise SystemExit(f"no GPU matches name pattern '{s}'")
    got = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if got:
        got_first = got.split(",")[0].strip()
        if got_first.isdigit() and got_first != want_idx:
            # is the jobd idx actually the SAME card (probe name agrees)?
            try:
                import subprocess as _sp
                nm = _sp.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
                same = any(l.startswith(got_first + ",") and s.lower() in l.lower()
                           for l in nm.splitlines())
            except Exception:
                same = False
            if not same:
                raise SystemExit(
                    f"LEASE_MISMATCH: jobd leased idx {got_first}, name-pin '{s}' "
                    f"resolves to idx {want_idx} — refusing to override the lease")
    return want_idx

srv = None; sim = None

def serve(binp, lib, cva, model, ctx, extra, port, log):
    cmd = [binp, "--model", model, "--port", str(port), "--host", "127.0.0.1",
           "--ctx-size", str(ctx), "--flash-attn", "on", "--temp", "0.0",
           "--gpu-layers", "99"] + extra
    lf = open(log, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env_for(lib, cva))
    try:
        # 1800s: multi-shard + PLE cold loads (Swift 35GB) blew the old 800s cap
        for _ in range(900):
            try:
                if json.load(ur.urlopen(f"http://127.0.0.1:{port}/health", timeout=3))["status"] == "ok":
                    return p, lf
            except Exception:
                if p.poll() is not None:
                    raise SystemExit(f"server died on port {port}; log {log}")
            time.sleep(2)
        raise SystemExit(f"server {port} did not come up; log {log}")
    except SystemExit:
        # Give-up path: the caller never learns the PID (serve raised
        # before returning), so reap here or the server is reparented to
        # init and squats the GPU (seen 2026-12-13, job 137 leg-3).
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=15)
            except Exception:
                p.kill()
                p.wait()
        lf.close()
        raise

def up_agent(extra=None, ctx=None):
    global srv
    srv, _ = serve(CFG["bin"], CFG["lib"], CFG["cva"], CFG["model"],
                   ctx or CFG["ctx"], extra if extra is not None else CFG.get("extra", []),
                   PORT, f"{LOGS}/{LANE}_server.log")

def down(proc):
    if proc:
        try:
            proc.terminate()
        except Exception:
            pass  # already reaped (e.g. serve() give-up path)
        try:
            proc.wait(timeout=30)
        except Exception:
            try:
                proc.kill(); proc.wait()
            except Exception:
                pass

def sim_up():
    global sim
    sim, _ = serve(CFG["sim_bin"], CFG["sim_lib"], CFG["sim_cva"], CFG["sim_model"],
                   8192, ["--parallel", "2", "--n-gpu-layers", "99"],
                   SIM_PORT, f"{LOGS}/{LANE}_sim.log")

def speed():
    up_agent(CFG.get("speed_extra", CFG.get("extra")))
    try:
        for rep in range(2):
            body = json.dumps({"model": "x", "temperature": 0.0, "max_tokens": 512,
                               "messages": [{"role": "user",
                                             "content": "Write a haiku about GPUs. Be concise."}]}).encode()
            req = ur.Request(BASE + "/chat/completions", body, {"Content-Type": "application/json"})
            t0 = time.time()
            d = json.load(ur.urlopen(req, timeout=600))
            el = time.time() - t0
            print(f"SPEED run{rep}: {d['usage']['completion_tokens']/el:.1f} t/s", flush=True)
    finally:
        down(srv); globals()["srv"] = None

def lcb():
    up_agent()
    try:
        outdir = os.path.join(LCB_DIR, "output", DISPLAY)
        if os.path.exists(outdir): shutil.rmtree(outdir)
        # Inkling-family local lanes: the harness's reasoning_effort="none" maps to the
        # template's NONE scale on NInfer/llama.cpp servers -> model rambles in the
        # reasoning channel until max_tokens (finish=length, content empty). Effort LOW
        # keeps thinking short and still yields clean code content (job 641/712/714 forensics).
        alias = CFG["alias"]
        ink_low = "inkling" in alias.lower() and "ninfer" in alias.lower()
        env = dict(os.environ, OPENAI_KEY="none", OPENAI_BASE_URL=BASE,
                   HF_ALLOW_CODE_EVAL="1", LCB_DISABLE_THINKING="1",
                   LCB_INKLING_EFFORT_LOW="1" if ink_low else "0")
        cmd = [BENCH_PY, "-m", "lcb_runner.runner.main",
               "--model", CFG["alias"], "--scenario", "codegeneration",
               "--release_version", "release_latest", "--n", "1",
               "--temperature", "0.0", "--max_tokens", "4096",
               "--num_problems", "75", "--openai_timeout", "900", "--evaluate"]
        lf = open(f"{LOGS}/{LANE}_lcb.log", "w")
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=LCB_DIR, env=env)
        lf.close()
        print("LCB exit:", r.returncode, flush=True)
        p = os.path.join(outdir, "Scenario.codegeneration_1_0.0_eval.json")
        if os.path.exists(p):
            ev = json.load(open(p))
            row = [e for e in ev if isinstance(e, dict) and e.get("pass@1") is not None]
            if row: print(f"LCB pass@1: {row[0]['pass@1']:.4f}", flush=True)
        o = os.path.join(outdir, "Scenario.codegeneration_1_0.0.json")
        if os.path.exists(o):
            outs = json.load(open(o))
            empt = sum(1 for x in outs for g in (x.get("output_list") or []) if not (g or "").strip())
            print(f"LCB empty outputs: {empt}/75", flush=True)
    finally:
        down(srv)

def tau2():
    up_agent()
    sim_up()
    try:
        safe = DISPLAY.replace(" ", "-").replace("(", "").replace(")", "").replace(",", "")
        # strict engines (qwengine 404 unknown ids) need the served id, not the
        # display-derived name: lane may set "tau2_modelid"
        mid = CFG.get("tau2_modelid", safe)
        cmd = ["uv", "run", "tau2", "run", "--domain", "airline",
               "--agent-llm", f"openai/{mid}",
               "--agent-llm-args", json.dumps({"api_key": "none", "api_base": BASE, "temperature": 0.0}),
               "--user-llm", "openai/LFM2.5-8B-A1B-Clean-RealWorld-v2",
               "--user-llm-args", json.dumps({"api_key": "none",
                                              "api_base": f"http://127.0.0.1:{SIM_PORT}/v1"}),
               "--num-tasks", "15", "--num-trials", "1", "--max-concurrency", "2",
               "--max-steps", "30", "--max-errors", "5", "--timeout", "300",
               "--seed", str(CFG.get("seed", 42)),
               "--save-to", f"tau2_{safe}_s{CFG.get('seed', 42)}"]
        env2 = dict(os.environ, PATH=os.path.expanduser("~/.local/bin") + ":" + os.environ.get("PATH", ""))
        lf = open(f"{LOGS}/{LANE}_tau2_s{CFG.get('seed',42)}.log", "w")
        t0 = time.time()
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           timeout=14400, cwd=TAU2_DIR, env=env2)
        lf.close()
        print(f"tau2 seed{CFG.get('seed',42)} exit: {r.returncode} in {time.time()-t0:.0f}s", flush=True)
    finally:
        down(srv); down(sim)

if __name__ == "__main__":
    os.makedirs(LOGS, exist_ok=True)
    legs = sys.argv[2] if len(sys.argv) > 2 else "all"
    if legs == "all": legs = "speed,lcb,tau2"
    for leg in legs.split(","):
        {"speed": speed, "lcb": lcb, "tau2": tau2}[leg]()
