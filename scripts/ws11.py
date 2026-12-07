#!/usr/bin/env python3
"""WS11: paired before/after MTP measurements on the looped qwen35 arch (GPU0 V100).

Modes:
  bench <phase>   run timed cells (server + N requests)
  probe <phase>   start server at -lv 4, capture buffer sizes, kill (memory accounting)
Phases: ctl, base, draft, mem

Acceptance comes ONLY from the server's `draft acceptance =` line (the spec
`statistics` line overcounts on this arch and is never read). Depth is set with
LLAMA_LOOPED_PASSES. GPU 0 only. Model weights are identical within a trunk; only
--spec-type changes between an on/off pair, so an on/off pair is a clean comparison.
"""
import json, os, re, signal, subprocess, sys, time, urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODELS = "/home/caimlas/models"
RES = "/home/caimlas/llm-benchmarks/results"
NPRED = 256
CTX = 8192

PROMPTS = [
    ("p32", "Write a Python function that takes a list of integers and returns the two "
            "elements that sum closest to zero. Explain the time complexity of your "
            "approach in two sentences."),
    ("p71", "A train leaves a station at 9:15 travelling at 64 km/h. A second train "
            "leaves the same station 40 minutes later at 88 km/h on the same track. "
            "At what clock time does the second train catch the first, and how far from "
            "the station does that happen? Show your working step by step."),
    ("p127","Summarise the following incident in three bullet points for a postmortem: "
            "at 03:12 UTC the ingest workers on node-4 began returning 503 after the "
            "shared Postgres primary hit max_connections; the connection pooler had "
            "been configured with 400 client slots against a server limit of 100; the "
            "on-call engineer restarted the pooler with 80 slots at 03:41 and traffic "
            "recovered by 03:47; no data was lost, but 35 minutes of events were "
            "delayed and replayed from the WAL once the backlog drained."),
]

# 6 distinct prompts for the "is the T=3 collapse prompt-reuse or request-count?" test
PROMPTS6 = [
    ("d1", "Write a Python function that reverses a singly linked list iteratively and explain its space complexity."),
    ("d2", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show your reasoning."),
    ("d3", "Summarise the causes of the 2008 financial crisis in three bullet points."),
    ("d4", "Implement binary search in Python and state its time complexity."),
    ("d5", "Explain in two sentences why the sky is blue."),
    ("d6", "Write a regex that matches a valid IPv4 address and explain each component."),
]

SPEC = ["--spec-type", "draft-mtp", "--spec-draft-n-min", "0",
        "--spec-draft-n-max", os.environ.get("WS11_NMAX", "3"), "--spec-draft-p-min", "0.1"]

RE_PE = re.compile(r"prompt eval time\s*=\s*([\d.]+) ms / \s*(\d+) tokens")
RE_EV = re.compile(r"(?<!prompt )\beval time\s*=\s*([\d.]+) ms / \s*(\d+) tokens")
RE_ACC = re.compile(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted / \s*(\d+) generated\),\s*mean len =\s*([\d.]+)")
RE_KV = re.compile(r"KV buffer size =\s*([\d.]+) MiB")
RE_RS = re.compile(r"RS buffer size =\s*([\d.]+) MiB")
RE_CP = re.compile(r"compute buffer size =\s*([\d.]+) MiB")


def sh(cmd):
    return subprocess.check_output(cmd, shell=True).decode()


def nvapps():
    return sh("nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader").strip()


def nvmem():
    return sh("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader").strip()


def parse_records(text):
    recs, cur = [], None
    for line in text.splitlines():
        m = RE_PE.search(line)
        if m:
            if cur:
                recs.append(cur)
            cur = {"pe_ms": float(m.group(1)), "pe_tok": int(m.group(2))}
            continue
        if cur is None:
            continue
        m = RE_EV.search(line)
        if m and "ev_ms" not in cur:
            cur["ev_ms"] = float(m.group(1)); cur["ev_tok"] = int(m.group(2)); continue
        m = RE_ACC.search(line)
        if m:
            cur.update(acc=float(m.group(1)), acc_n=int(m.group(2)),
                       acc_gen=int(m.group(3)), meanlen=float(m.group(4)))
    if cur:
        recs.append(cur)
    return recs


def bufs_from(txt):
    return {"KV": RE_KV.findall(txt), "RS": RE_RS.findall(txt), "compute": RE_CP.findall(txt)}


def start(model, passes, mtp, port, lv=None, extra=None, tag="cell"):
    logp = f"{RES}/ws11-{tag}-server.log"
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = "0"
    if passes is not None:
        env["LLAMA_LOOPED_PASSES"] = str(passes)
    else:
        env.pop("LLAMA_LOOPED_PASSES", None)
    if extra:
        env.update(extra)
    cmd = [BIN, "-m", f"{MODELS}/{model}", "-ngl", "999", "-fa", "on", "-c", str(CTX),
           "--parallel", "1", "--temp", "0", "--host", "127.0.0.1", "--port", str(port),
           "-n", str(NPRED), "--metrics"]
    if lv:
        cmd += ["-lv", str(lv)]
    if mtp:
        cmd += SPEC
    lf = open(logp, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    lf.close()
    return proc, logp


def wait_health(port, proc, timeout=420):
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(timeout // 2):
        time.sleep(2)
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if b"ok" in r.read():
                    return True
        except Exception:
            pass
    return False


def post(port, prompt, maxtok):
    body = json.dumps({"prompt": prompt, "max_tokens": maxtok, "temperature": 0.0,
                       "top_k": 1, "ignore_eos": True, "cache_prompt": False,
                       "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(timeout=30)
    time.sleep(3)


def bench(tag, model, passes, mtp, nreq, lv=None, extra=None, port=18311, maxtok=NPRED, prompts=None):
    prompts = prompts or PROMPTS
    res = {"tag": tag, "model": model, "passes": passes, "mtp": mtp, "nreq": nreq,
           "gpu_mem_start": nvmem(), "gpu_apps_before": nvapps()}
    proc, logp = start(model, passes, mtp, port, lv, extra, tag)
    try:
        if not wait_health(port, proc):
            res["error"] = "no health"; return res
        txt = open(logp, errors="replace").read()
        res["mtp_loaded"] = "speculative decoding enabled: draft-mtp" in txt
        res["bufs"] = bufs_from(txt)
        off = len(txt)
        rows = []
        for i in range(nreq):
            pn, p = prompts[i % len(prompts)]
            t0 = time.time(); post(port, p, maxtok); w = time.time() - t0
            time.sleep(0.7)
            txt = open(logp, errors="replace").read()
            recs = parse_records(txt[off:]); off = len(txt)
            rec = recs[-1] if recs else {}
            rec.update(req=i, prompt=pn, wall_s=round(w, 2))
            rows.append(rec)
            print(f"  [{tag}] req{i} {pn} w={w:.1f}s ev={rec.get('ev_ms')}ms/{rec.get('ev_tok')}tok "
                  f"acc={rec.get('acc')} mean={rec.get('meanlen')}", flush=True)
        res["rows"] = rows
        res["timing_lines"] = [l for l in open(logp, errors="replace").read().splitlines()
                               if "mtp-draft-timing" in l]
        res["checkpoint_lines"] = [l for l in open(logp, errors="replace").read().splitlines()
                                   if ("speculative checkpoint" in l or "ws11-ckpt-timing" in l)]
        res["gpu_apps_after"] = nvapps()
        res["gpu_mem_end"] = nvmem()
        return res
    finally:
        stop(proc)


def probe(tag, model, passes, mtp, port=18321, lv=4, extra=None):
    res = {"tag": tag, "model": model, "passes": passes, "mtp": mtp,
           "gpu_apps_before": nvapps()}
    proc, logp = start(model, passes, mtp, port, lv, extra, tag)
    try:
        ok = wait_health(port, proc)
        txt = open(logp, errors="replace").read()
        res.update({
            "health": ok,
            "mtp_loaded": "speculative decoding enabled: draft-mtp" in txt,
            "bufs": bufs_from(txt),
            "draft_sized": [l.split("I ")[-1] for l in txt.splitlines() if "draft context sized" in l],
            "layer_lines": [l.split("I ")[-1] for l in txt.splitlines()
                            if "n_layer_all" in l or "pin n_layer_all" in l],
            "gpu_apps_after": nvapps(),
        })
        return res
    finally:
        stop(proc)


TRUNK = "looped-omega0.gguf"
VENDOR = "looped-plus-vendorhead2.gguf"

BENCH_PHASES = {
    # control: T=1 off/on pair twice back-to-back in one session
    "ctl": [("t1off_a", TRUNK, 1, False, 6), ("t1on_a", TRUNK, 1, True, 6),
            ("t1off_b", TRUNK, 1, False, 6), ("t1on_b", TRUNK, 1, True, 6)],
    # baselines incl. worst cell
    "base": [("t3off", TRUNK, 3, False, 6), ("t3on", TRUNK, 3, True, 6),
             ("t3on_vendor", VENDOR, 3, True, 6)],
    # draft-cost instrument (separate; adds host timing)
    "draft": [("dt1on", TRUNK, 1, True, 4), ("dt3on", TRUNK, 3, True, 4)],
    # checkpoint-size diagnostic at debug verbosity (measures the per-step state serialization)
    "ckpt": [("ckt5on", TRUNK, 1, True, 1), ("ckt5off", TRUNK, 1, False, 1)],
    # per-step vs per-row attribution: n_max from WS11_NMAX (1,2,3), A/B same session
    "nmax": [("nmXon", TRUNK, 1, True, 6)],
    # stock (non-looped) trunk MTP cell: does it also take a per-step checkpoint?
    "stock": [("stk_on", "stock-ws1c.gguf", None, True, 4), ("stk_off", "stock-ws1c.gguf", None, False, 4)],
    # T=3 our head, 6 DISTINCT prompts: reuse-triggered or request-count collapse?
    "six": [("t3on_distinct", TRUNK, 3, True, 6)],
}

PROBE_PHASES = {
    "mem": [("mt1off", TRUNK, 1, False), ("mt1on", TRUNK, 1, True),
            ("mt3off", TRUNK, 3, False), ("mt3on", TRUNK, 3, True),
            ("mt3on_vendor", VENDOR, 3, True)],
}


def main():
    mode = sys.argv[1]
    phase = sys.argv[2]
    if mode == "bench":
        jobs = BENCH_PHASES[phase]
        for tag, model, passes, mtp, nreq in jobs:
            extra = {"LLAMA_MTP_DRAFT_TIMING": "1"} if phase == "draft" else None
            lv = 5 if phase == "ckpt" else (4 if phase == "stock" else None)
            pr = PROMPTS6 if phase == "six" else None
            print(f"=== bench {tag} {model} T={passes} mtp={mtp}", flush=True)
            r = bench(tag, model, passes, mtp, nreq, lv=lv, extra=extra, prompts=pr)
            print("RESULT " + json.dumps(r), flush=True)
    elif mode == "probe":
        jobs = PROBE_PHASES[phase]
        for tag, model, passes, mtp in jobs:
            print(f"=== probe {tag} {model} T={passes} mtp={mtp}", flush=True)
            r = probe(tag, model, passes, mtp)
            print("RESULT " + json.dumps(r), flush=True)
    else:
        raise SystemExit("unknown mode")


if __name__ == "__main__":
    main()
