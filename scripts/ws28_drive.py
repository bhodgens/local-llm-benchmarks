#!/usr/bin/env python3
"""WS28 driver: does long-gen MTP acceptance collapse at T>=2 disappear with zeroed mixer?
One llama-server per cell, kill by exact PID. Polls /metrics + /slot during generation
to build position-resolved acceptance buckets. Stdlib only."""
import json, os, re, subprocess, sys, threading, time, urllib.request

BIN   = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
RES   = "/home/caimlas/llm-benchmarks/results"
PORT  = 18099
BASE  = "http://127.0.0.1:%d" % PORT
PASS_ENV = {"1": 1, "2": 2, "3": 3}
SPEC = ["--spec-type","draft-mtp","--spec-draft-n-max","3","--spec-draft-n-min","0","--spec-draft-p-min","0.1"]

def http(path, data=None, timeout=60):
    req = urllib.request.Request(BASE + path)
    body = None
    if data is not None:
        body = json.dumps(data).encode()
        req.add_header("Content-Type", "application/json")
        req.get_method = lambda: "POST"
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

def metrics():
    t = http("/metrics", timeout=10)
    d = {}
    for k in ("spec_decode_num_draft_tokens_total","spec_decode_num_accepted_tokens_total"):
        m = re.search(re.escape(k) + r" (\d+)", t)
        d[k] = int(m.group(1)) if m else 0
    return d["spec_decode_num_draft_tokens_total"], d["spec_decode_num_accepted_tokens_total"]

def slot_state():
    try:
        slots = json.loads(http("/slots", timeout=10))
    except Exception:
        return None
    for s in slots:
        nt = s.get("next_token") or []
        ng = nt[0].get("n_decoded", 0) if nt else 0
        return {"processing": s.get("is_processing", False), "n_gen": ng, "id_task": s.get("id_task", -1)}
    return None

GPU_RE = re.compile(r"^iLab|GPU 0")
def gpu_mib_for(pids):
    try:
        out = subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return 0
    tot = 0
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in pids:
            tot += int(float(parts[1]))
    return tot

def wait_server(logf, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if '"status":"ok"' in http("/health", timeout=5):
                return True
        except Exception:
            pass
        time.sleep(3)
    return False

def run_request(prompt_path, ntok, rec, save_content=False):
    prompt = open(prompt_path).read()
    d0, a0 = metrics()
    body = {"messages": [{"role": "user", "content": prompt}],
            "max_tokens": ntok, "temperature": 0,
            "cache_prompt": False, "stream": False}
    err = [None]
    def send():
        try:
            r = json.loads(http("/v1/chat/completions", body, timeout=3600))
            rec["usage"] = r.get("usage", {})
            if True:
                ch = r.get("choices", [{}])[0]
                msg = ch.get("message", {})
                txt = (msg.get("reasoning") or "") + (msg.get("content") or "")
                rec["content_head"] = txt[:400]
                rec["content_tail"] = txt[-200:]
                rec["content_len"] = len(txt)
        except Exception as e:
            err[0] = repr(e)
    th = threading.Thread(target=send, daemon=True)
    th.start()
    # wait for slot to start processing
    started = time.time(); ok = False
    while time.time() - started < 60:
        st = slot_state()
        if st and st["processing"]:
            ok = True; break
        time.sleep(0.5)
    samples = []
    t0 = time.time()
    while th.is_alive():
        time.sleep(1.0)
        try:
            d, a = metrics()
            st = slot_state()
            ng = st["n_gen"] if st else 0
            samples.append([round(time.time()-t0,1), ng, d-d0, a-a0])
        except Exception:
            pass
        if time.time() - t0 > 3600:
            break
    th.join(timeout=30)
    # wait for the slot to release so final counters flush
    for _ in range(30):
        st = slot_state()
        if not st or not st["processing"]:
            break
        time.sleep(1)
    time.sleep(1)
    d1, a1 = metrics()
    rec["gen"] = d1 - d0
    rec["acc"] = a1 - a0
    rec["samples"] = samples
    rec["error"] = err[0]
    return rec

def run_cell(name, model, T, prompts_file, ntok, npolls_dir=None):
    out_path = "%s/ws28-%s.json" % (RES, name)
    if os.path.exists(out_path):
        print("skip %s (exists)" % name, flush=True); return
    logf = "%s/ws28-%s-server.log" % (RES, name)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["LLAMA_LOOPED_PASSES"] = str(T)
    args = [BIN, "-m", model, "-ngl", "999", "-fa", "on", "-c", "8192",
            "--parallel", "1", "--temp", "0", "-lv", os.environ.get("WS28_LV","4"), "--jinja",
            "--reasoning-format", "deepseek", "--metrics",
            "--host", "127.0.0.1", "--port", str(PORT)] + SPEC
    print("=== cell %s model=%s T=%d" % (name, os.path.basename(model), T), flush=True)
    lf = open(logf, "w")
    proc = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        if not wait_server(logf):
            print("SERVER FAILED %s" % name, flush=True)
            proc.kill(); return
        # depth proof
        depth = None
        for line in open(logf, errors="ignore"):
            m = re.search(r"looped graph passes = (\d+)", line)
            if m: depth = int(m.group(1))
        print("depth verified: passes =", depth, flush=True)
        # warm-up (discarded)
        warm = {"cell": name, "warmup": True}
        run_request(prompts_file[0], 16, warm)
        pids = {proc.pid}
        peak = 0
        stop = threading.Event()
        def sampler():
            nonlocal peak
            while not stop.is_set():
                peak = max(peak, gpu_mib_for(pids))
                time.sleep(1)
        sh = threading.Thread(target=sampler, daemon=True); sh.start()
        cell = {"cell": name, "model": model, "T": T, "depth_logged": depth,
                "server_pid": proc.pid, "requests": []}
        for pf in prompts_file:
            rec = {"file": pf}
            run_request(pf, ntok, rec)
            cell["requests"].append(rec)
            json.dump(cell, open(out_path + ".partial", "w"), indent=1)
            print("req %s: gen=%d acc=%d ratio=%.4f err=%s" %
                  (os.path.basename(pf), rec["gen"], rec["acc"],
                   (rec["acc"]/rec["gen"]) if rec["gen"] else -1, rec["error"]), flush=True)
        stop.set(); sh.join(timeout=5)
        cell["peak_gpu_mib"] = peak
        json.dump(cell, open(out_path, "w"), indent=1)
        os.remove(out_path + ".partial")
        print("cell %s done, peak %d MiB -> %s" % (name, peak, out_path), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        lf.close()
        time.sleep(5)

def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    RAW = "/home/caimlas/models/looped-rawloop.gguf"
    OMV = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
    P = lambda f: "/home/caimlas/ws28-prompts/%s.txt" % f
    LONG = [P("long_%d" % i) for i in (1, 2, 3, 4)]
    SHORT = [P("short_%d" % i) for i in (1, 2, 3)]
    cells = {
        "C1-rawloop-T2-long": (RAW, 2, LONG, 2048),
        "C2-rawloop-T3-long": (RAW, 3, LONG, 2048),
        "C3-omega0v-T2-long": (OMV, 2, LONG[:2], 2048),
        "C4-rawloop-T1-short": (RAW, 1, SHORT, 96),
        "C5-rawloop-T2-short": (RAW, 2, SHORT, 96),
        "C6-rawloop-T3-short": (RAW, 3, SHORT, 96),
        "C1b-rawloop-T2-trace": (RAW, 2, LONG[:3], 2048),
        "C3b-omega0v-T2-long6": (OMV, 2, LONG + LONG[:2], 2048),
        "C7-omega0v-T3-long4": (OMV, 3, LONG, 2048),
    }
    for name, (model, T, pf, ntok) in cells.items():
        if which != "all" and which not in name:
            continue
        run_cell(name, model, T, pf, ntok)

if __name__ == "__main__":
    main()
