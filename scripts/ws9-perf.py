#!/usr/bin/env python3
"""WS9: MTP-on vs MTP-off decode throughput on the same trunk, at every loop depth.

One binary, one host, three fixed prompts, greedy, 256-token decode, -c 8192,
-fa on, -ngl 999. 1 warm-up pass discarded, 3 repeats per cell, median + spread.

Acceptance comes ONLY from the server's `draft acceptance = ...` line; the spec
`statistics ... #acc tokens` line overcounts on the looped arch and is never read.
Depth is set with LLAMA_LOOPED_PASSES. At default log verbosity llama-server emits
no llama-core INFO lines, so the `looped graph passes = N` marker is NOT in the
server log; depth is proven out-of-band by ws9-depthverify.sh (llama-cli, -lv 4)
and in-band by the depth-specific decode fingerprint.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODELS = "/home/caimlas/models"
RES = "/home/caimlas/llm-benchmarks/results"
NPRED = 256
CTX = 8192
REPEATS = 4          # repeat 0 is the discarded warm-up
PORT0 = 18290

PROMPTS = [
    "Write a Python function that takes a list of integers and returns the two "
    "elements that sum closest to zero. Explain the time complexity of your "
    "approach in two sentences.",
    "A train leaves a station at 9:15 travelling at 64 km/h. A second train "
    "leaves the same station 40 minutes later at 88 km/h on the same track. "
    "At what clock time does the second train catch the first, and how far from "
    "the station does that happen? Show your working step by step.",
    "Summarise the following incident in three bullet points for a postmortem: "
    "at 03:12 UTC the ingest workers on node-4 began returning 503 after the "
    "shared Postgres primary hit max_connections; the connection pooler had "
    "been configured with 400 client slots against a server limit of 100; the "
    "on-call engineer restarted the pooler with 80 slots at 03:41 and traffic "
    "recovered by 03:47; no data was lost, but 35 minutes of events were "
    "delayed and replayed from the WAL once the backlog drained.",
]

NMAX = os.environ.get("WS9_NMAX", "3")

SPEC_ARGS = [
    "--spec-type", "draft-mtp",
    "--spec-draft-n-min", "0",
    "--spec-draft-n-max", NMAX,
    "--spec-draft-p-min", "0.1",
]

CELLS = [
    ("c01", "Bonsai-PTQ1_0-stock.gguf",               None, False, "vanilla stock, no MTP"),
    ("c02", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", None, True,  "vendor trunk+vendor head, MTP on"),
    ("c03", "stock-ws1c.gguf",                        None, True,  "stock trunk+our head, MTP on"),
    ("c04", "looped-omega0.gguf",                     1,    False, "looped T=1, no MTP"),
    ("c05", "looped-omega0.gguf",                     1,    True,  "looped T=1 + our head, MTP on"),
    ("c06", "looped-plus-vendorhead2.gguf",           1,    True,  "looped T=1 + vendor head, MTP on"),
    ("c07", "looped-omega0.gguf",                     2,    False, "looped T=2, no MTP"),
    ("c08", "looped-omega0.gguf",                     2,    True,  "looped T=2 + our head, MTP on"),
    ("c09", "looped-omega0.gguf",                     3,    False, "looped T=3, no MTP"),
    ("c10", "looped-omega0.gguf",                     3,    True,  "looped T=3 + our head, MTP on"),
    # diagnostic only (not one of the 10 cells): same vendor head at T=3, to tell
    # a depth-specific arch/draft-graph failure apart from a head-weights failure
    ("c11", "looped-plus-vendorhead2.gguf",           3,    True,  "DIAG looped T=3 + vendor head, MTP on"),
    # DIAG: draft-count scaling at T=1 (run with WS9_NMAX=1 / 2 / 3)
    ("c12", "looped-omega0.gguf",                     1,    True,  "DIAG looped T=1 + our head, n_max from WS9_NMAX"),
]

RE_PE = re.compile(r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")
RE_EV = re.compile(r"(?<!prompt )\beval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")
RE_TG = re.compile(r"n_gen =\s*(\d+), tg =\s*([\d.]+) t/s")
RE_ACC = re.compile(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\),\s*mean len =\s*([\d.]+)")
RE_PASSES = re.compile(r"looped graph passes = (\d+)")


def log(msg):
    print(f"[ws9] {msg}", flush=True)


def wait_health(port, proc, timeout=300):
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


def post(port, prompt):
    body = json.dumps({
        "prompt": prompt,
        "max_tokens": NPRED,
        "temperature": 0.0,
        "top_k": 1,
        "ignore_eos": True,
        "cache_prompt": False,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def parse_new(logpath, offset):
    """Split new log text into per-request blocks. A block starts at a
    'prompt eval time' line and carries every timing line up to the next one."""
    with open(logpath, "r", errors="replace") as f:
        f.seek(offset)
        chunk = f.read()
        offset = f.tell()
    recs, cur = [], None
    for line in chunk.splitlines():
        m_pe = RE_PE.search(line)
        if m_pe:
            if cur:
                recs.append(cur)
            cur = {"pe_ms": float(m_pe.group(1)), "pe_tok": int(m_pe.group(2))}
            continue
        if cur is None:
            continue
        m = RE_EV.search(line)
        if m:
            cur["ev_ms"] = float(m.group(1)); cur["ev_tok"] = int(m.group(2)); continue
        m = RE_TG.search(line)
        if m and "tg" not in cur:
            cur["n_gen"] = int(m.group(1)); cur["tg_log"] = float(m.group(2)); continue
        m = RE_ACC.search(line)
        if m:
            cur.update({"acc": float(m.group(1)), "acc_n": int(m.group(2)),
                        "acc_gen": int(m.group(3)), "acc_mean": float(m.group(4))})
    if cur:
        recs.append(cur)
    return recs, offset


def run_cell(cid, model, passes, mtp, label):
    port = PORT0 + int(cid[1:])
    logpath = f"{RES}/ws9-{cid}-server.log"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    if passes is not None:
        env["LLAMA_LOOPED_PASSES"] = str(passes)
    else:
        env.pop("LLAMA_LOOPED_PASSES", None)

    cmd = [BIN, "-m", f"{MODELS}/{model}", "-ngl", "999", "-fa", "on",
           "-c", str(CTX), "--parallel", "1", "--temp", "0",
           "--host", "127.0.0.1", "--port", str(port), "-n", str(NPRED)]
    if mtp:
        cmd += SPEC_ARGS

    with open(logpath, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        if not wait_health(port, proc):
            tail = open(logpath, errors="replace").read()[-2500:]
            log(f"{cid} FAILED TO START\n{tail}")
            return None
        txt = open(logpath, errors="replace").read()
        m = RE_PASSES.search(txt)
        passes_log = int(m.group(1)) if m else None
        if "speculative decoding enabled: draft-mtp" in txt:
            mtp_loaded = True
        else:
            mtp_loaded = False
        if mtp and not mtp_loaded:
            log(f"{cid} MTP REQUESTED BUT NOT ENABLED")
            return None

        off = os.path.getsize(logpath)
        rows = []
        for rep in range(REPEATS):
            for pi, p in enumerate(PROMPTS):
                t0 = time.time()
                post(port, p)
                wall = time.time() - t0
                recs, off = parse_new(logpath, off)
                if not recs:
                    log(f"{cid} rep{rep} p{pi}: no timing record")
                    continue
                r = recs[-1]
                r.update({"rep": rep, "prompt_idx": pi, "wall_s": wall})
                rows.append(r)
                log(f"{cid} rep{rep} p{pi} pe={r.get('pe_tok')}tok/{r['pe_ms']/1000:.2f}s "
                    f"ev={r.get('ev_tok')}tok/{r.get('ev_ms',0)/1000:.2f}s "
                    f"acc={r.get('acc')} meanlen={r.get('acc_mean')}")
        return {"cell": cid, "model": model, "passes": passes, "passes_log": passes_log,
                "mtp": mtp, "mtp_loaded": mtp_loaded, "label": label, "rows": rows}
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
        time.sleep(3)


def main():
    only = sys.argv[1:] or None
    for cid, model, passes, mtp, label in CELLS:
        if only and cid not in only:
            continue
        log(f"=== {cid} {label} ({model}, passes={passes}, mtp={mtp})")
        r = run_cell(cid, model, passes, mtp, label)
        if r:
            with open(f"{RES}/ws9-raw.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    log("DONE")


if __name__ == "__main__":
    main()
